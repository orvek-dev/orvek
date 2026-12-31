//! Find References (Stage 1 3-dim `world.ridx` pruning + Stage 2 on-demand `pread` & Tier 2
//! receiver verification), `documentHighlight`, and `callHierarchy` (`prepare`/`incoming`/`outgoing`).

mod call_hierarchy;
mod highlights;
mod scan;
mod stage2;
mod verify;

pub(crate) use highlights::{
    NestedFnLookup, collect_nested_macro_local_static_occurrences, lookup_nested_fn_at_cursor,
};
pub use highlights::{
    collect_impl_self_ty_refs_at_cursor, collect_impl_self_ty_tokens_for_header_hit,
    collect_impl_self_ty_tokens_for_header_hits,
};
pub use scan::{
    find_def_name_byte_span, find_fn_param_name_byte_span, find_impl_self_ty_byte_span,
    is_path_invoked_as_call,
};

use std::fs;
use std::io;
use std::path::Path;
use std::sync::atomic::AtomicBool;

use rsym_store::{DefKind, LineIndex};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::cursor::{CursorAnalysis, CursorTarget, analyze_cursor_in_tree};
use crate::engine::{EphemeralLineCache, NavEngine};
use crate::locals::{
    HighlightKind, local_audit_blocker_for_explain, resolve_generic_type_param_in_tree,
    resolve_local_in_tree_with_cfg,
};
use crate::overlay::DirtyOverlay;
use crate::sig::{parse_impl_header, strip_raw_ident};
use crate::syntax_tree::SyntaxTree;
use crate::types::{
    GlobalDefId, IncomingCall, IncomingCallsReport, Location, PositionTargetResolution, RefHit,
    RefsReport, ResolutionConfidence, ResolvedDef, SearchEvidence, UnverifiedSite,
};

use self::call_hierarchy::{
    ExpandedTok, expanded_expr_unconditionally_diverges, extract_macro_call_from_node,
};
use self::highlights::{
    AdtCtorFilter, collect_branch_tail_exprs, collect_fn_exits_recursive,
    collect_format_arg_captures_for_local, collect_nested_fn_occurrences,
    collect_nested_local_item_occurrences, collect_single_file_lexical_refs,
    detect_adt_ctor_brace_cursor, effective_refs_cursor_offset, find_direct_tok, is_async_block,
    ref_hit_matches_adt_ctor_filter, resolve_format_arg_local_at_cursor,
};
use self::scan::{RefMeta, extract_qualifier_before};

enum RefsCursorOutcome {
    Resolved {
        target_id: GlobalDefId,
        target_def: ResolvedDef,
        confidence: ResolutionConfidence,
        extra_target_ids: Vec<GlobalDefId>,
    },
    Unresolved(RefsReport),
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum OutgoingCallSiteKind {
    MethodCall,
    DirectCall,
    KnownExprMacroToken,
    UnexpandedMacroToken,
    NonCall,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ReceiverVerify {
    Matched,
    Mismatched,
    Unresolved,
}

enum Stage2Sink {
    Refs {
        hits: Vec<RefHit>,
        limit: usize,
        include_snippets: bool,
    },
    IncomingCalls {
        by_caller: FxHashMap<GlobalDefId, (ResolvedDef, Vec<Location>)>,
        extra_callers: Vec<IncomingCall>,
    },
}

impl Stage2Sink {
    #[inline]
    fn at_limit(&self) -> bool {
        match self {
            Self::Refs { hits, limit, .. } => *limit > 0 && hits.len() >= *limit,
            Self::IncomingCalls { .. } => false,
        }
    }

    /// Output-formatting boundary: record a verified reference hit and return `true` if `limit`
    /// was reached (signaling truncation to Stage 2).
    fn push_ref_hit(&mut self, hit: RefHit, dedup_existing: bool) -> bool {
        if let Self::Refs { hits, limit, .. } = self {
            if dedup_existing
                && hits
                    .iter()
                    .any(|h| h.file == hit.file && h.byte_start == hit.byte_start)
            {
                return false;
            }
            hits.push(hit);
            return *limit > 0 && hits.len() >= *limit;
        }
        false
    }
}

const MAX_EXPLAIN_UNVERIFIED_SITES: usize = 64;

#[derive(Default)]
pub(super) struct Stage2EvidenceTrack {
    pub(super) collect_sites: bool,
    pub(super) rejected_mismatches: usize,
    pub(super) unresolved_sites: usize,
    pub(super) skipped_candidates: usize,
    pub(super) item_scopes_checked: usize,
    pub(super) unverified_sites: Vec<UnverifiedSite>,
    pub(super) unverified_sites_truncated: bool,
}

impl Stage2EvidenceTrack {
    pub(super) fn record_unverified(
        &mut self,
        file: &str,
        line: u32,
        col: u32,
        enclosing_fn: String,
        reason: &str,
    ) {
        self.unresolved_sites += 1;
        if !self.collect_sites {
            return;
        }
        if self.unverified_sites.len() >= MAX_EXPLAIN_UNVERIFIED_SITES {
            self.unverified_sites_truncated = true;
            return;
        }
        if self
            .unverified_sites
            .iter()
            .any(|s| s.file == file && s.line == line && s.col == col && s.reason == reason)
        {
            return;
        }
        self.unverified_sites.push(UnverifiedSite {
            file: file.to_owned(),
            line,
            col,
            enclosing_fn,
            reason: reason.to_owned(),
        });
    }
}

/// Resumable, zero-resident-arena Stage 2 cursor for cooperative chunked preemption.
///
/// Heavy transient state (`Tier2Session` arena, open `File` handles, read buffers) lives strictly
/// on the stack of `step_stage2_cursor` and drops 100% on every yield.
struct Stage2Cursor {
    meta: RefMeta,
    target_id: Option<GlobalDefId>,
    target_def: Option<ResolvedDef>,
    candidates: Vec<(u32, u16)>,
    module_super_files: FxHashSet<u32>,
    next_idx: usize,
    fns_parsed: usize,
    truncated: bool,
    incomplete_set: FxHashSet<&'static str>,
    dirty_paths: FxHashSet<String>,
    dirty_crate_files: FxHashSet<(u16, String)>,
    scanned_item_files: FxHashSet<u32>,
    macro_scan_done: bool,
    overlay_done: bool,
    sink: Stage2Sink,
    evidence: Stage2EvidenceTrack,
    deadline: Option<std::time::Instant>,
    max_candidates: Option<usize>,
}

impl Stage2Cursor {
    fn new(
        meta: RefMeta,
        target_id: Option<GlobalDefId>,
        target_def: Option<ResolvedDef>,
        candidates: Vec<(u32, u16)>,
        module_super_files: FxHashSet<u32>,
        overlay: Option<&DirtyOverlay>,
        sink: Stage2Sink,
    ) -> Self {
        let mut incomplete_set: FxHashSet<&'static str> = FxHashSet::default();
        if !meta.has_resolved_target {
            incomplete_set.insert("ambiguous_dispatch");
        }
        if meta.alias_depth_exceeded {
            incomplete_set.insert("alias_coverage");
        }
        if meta.is_proc_macro_attr || meta.is_proc_macro_derive {
            incomplete_set.insert("proc_macro");
        }
        if meta.target_inactive_cfg {
            incomplete_set.insert("inactive_cfg");
        }
        if meta.target_macro_expanded {
            incomplete_set.insert("macro_unexpanded");
        }
        let mut dirty_paths: FxHashSet<String> = FxHashSet::default();
        let mut dirty_crate_files: FxHashSet<(u16, String)> = FxHashSet::default();
        if let Some(ov) = overlay {
            for of in ov.all_files() {
                let raw_p = of.path.to_string_lossy().into_owned();
                dirty_paths.insert(raw_p);
                if let Ok(canon) =
                    fs::canonicalize(&of.path).map(rsym_store::strip_windows_verbatim)
                {
                    dirty_paths.insert(canon.to_string_lossy().into_owned());
                }
                if let Some(fname) = of.path.file_name().and_then(|s| s.to_str()) {
                    dirty_crate_files.insert((of.crate_id, fname.to_owned()));
                }
            }
        }
        Self {
            meta,
            target_id,
            target_def,
            candidates,
            module_super_files,
            next_idx: 0,
            fns_parsed: 0,
            truncated: false,
            incomplete_set,
            dirty_paths,
            dirty_crate_files,
            scanned_item_files: FxHashSet::default(),
            macro_scan_done: false,
            overlay_done: false,
            sink,
            evidence: Stage2EvidenceTrack::default(),
            deadline: None,
            max_candidates: None,
        }
    }

    fn incomplete_sorted(&self) -> Vec<String> {
        let mut incomplete: Vec<String> = self
            .incomplete_set
            .iter()
            .copied()
            .map(str::to_owned)
            .collect();
        incomplete.sort_unstable();
        incomplete
    }
}

/// Preemptible incremental `textDocument/references` job for single-worker cooperative scheduling.
pub struct ResumableRefsJob {
    inner: ResumableRefsInner,
}

enum ResumableRefsInner {
    Ready(Box<RefsReport>),
    Running {
        cursor: Box<Stage2Cursor>,
        candidates_pruned: usize,
        confidence: Option<ResolutionConfidence>,
    },
}

impl ResumableRefsJob {
    /// Advance Stage 2 verification until completion, cancellation, or `preempt` signal.
    /// Returns `true` when finished (ready for [`Self::finish`]), `false` if yielded cleanly.
    pub fn step(
        &mut self,
        engine: &NavEngine,
        overlay: Option<&DirtyOverlay>,
        loc_cache: &mut EphemeralLineCache,
        cancel: Option<&AtomicBool>,
        preempt: Option<&AtomicBool>,
    ) -> bool {
        match &mut self.inner {
            ResumableRefsInner::Ready(_) => true,
            ResumableRefsInner::Running { cursor, .. } => {
                engine.step_stage2_cursor(cursor, overlay, loc_cache, cancel, preempt)
            }
        }
    }

    pub fn finish(self) -> RefsReport {
        match self.inner {
            ResumableRefsInner::Ready(rep) => *rep,
            ResumableRefsInner::Running {
                cursor,
                candidates_pruned,
                confidence,
            } => {
                let incomplete = cursor.incomplete_sorted();
                let hits = match cursor.sink {
                    Stage2Sink::Refs { hits, .. } => hits,
                    Stage2Sink::IncomingCalls { .. } => Vec::new(),
                };
                RefsReport {
                    target: cursor.target_def,
                    confidence,
                    candidates: Vec::new(),
                    candidates_pruned,
                    fns_parsed: cursor.fns_parsed,
                    hits,
                    truncated: cursor.truncated,
                    incomplete,
                    evidence: None,
                }
            }
        }
    }
}

/// Preemptible incremental `callHierarchy/incomingCalls` job for single-worker cooperative scheduling.
pub struct ResumableIncomingCallsJob {
    cursor: Option<Box<Stage2Cursor>>,
    ready: Option<Vec<IncomingCall>>,
    limit: usize,
}

impl ResumableIncomingCallsJob {
    /// Advance Stage 2 caller discovery until completion, cancellation, or `preempt` signal.
    /// Returns `true` when finished (ready for [`Self::finish`]), `false` if yielded cleanly.
    pub fn step(
        &mut self,
        engine: &NavEngine,
        overlay: Option<&DirtyOverlay>,
        loc_cache: &mut EphemeralLineCache,
        cancel: Option<&AtomicBool>,
        preempt: Option<&AtomicBool>,
    ) -> bool {
        if self.ready.is_some() {
            return true;
        }
        let Some(ref mut cursor) = self.cursor else {
            return true;
        };
        engine.step_stage2_cursor(cursor, overlay, loc_cache, cancel, preempt)
    }

    pub fn finish(self) -> IncomingCallsReport {
        if let Some(mut calls) = self.ready {
            let mut truncated = false;
            if self.limit > 0 && calls.len() > self.limit {
                calls.truncate(self.limit);
                truncated = true;
            }
            return IncomingCallsReport {
                calls,
                truncated,
                incomplete: Vec::new(),
            };
        }
        let Some(cursor) = self.cursor else {
            return IncomingCallsReport {
                calls: Vec::new(),
                truncated: false,
                incomplete: Vec::new(),
            };
        };
        let incomplete = cursor.incomplete_sorted();
        let stage2_truncated = cursor.truncated;
        let (by_caller, extra_callers) = match cursor.sink {
            Stage2Sink::IncomingCalls {
                by_caller,
                extra_callers,
            } => (by_caller, extra_callers),
            Stage2Sink::Refs { .. } => (FxHashMap::default(), Vec::new()),
        };
        let mut out: Vec<IncomingCall> = by_caller
            .into_values()
            .map(|(caller, call_sites)| IncomingCall { caller, call_sites })
            .collect();
        for ec in extra_callers {
            if let Some(existing) = out.iter_mut().find(|c| {
                c.caller.name == ec.caller.name
                    && c.caller.location.file == ec.caller.location.file
                    && c.caller.location.byte_start == ec.caller.location.byte_start
                    && c.caller.location.byte_len == ec.caller.location.byte_len
            }) {
                for s in ec.call_sites {
                    if !existing
                        .call_sites
                        .iter()
                        .any(|es| es.file == s.file && es.byte_start == s.byte_start)
                    {
                        existing.call_sites.push(s);
                    }
                }
            } else {
                out.push(ec);
            }
        }
        rsym_store::sort_unstable_by_cmp(&mut out, |a, b| {
            a.caller
                .location
                .file
                .cmp(&b.caller.location.file)
                .then_with(|| a.caller.location.line.cmp(&b.caller.location.line))
                .then_with(|| {
                    a.caller
                        .location
                        .byte_start
                        .cmp(&b.caller.location.byte_start)
                })
                .then_with(|| a.caller.name.cmp(&b.caller.name))
        });
        let mut truncated = stage2_truncated;
        if self.limit > 0 && out.len() > self.limit {
            out.truncate(self.limit);
            truncated = true;
        }
        IncomingCallsReport {
            calls: out,
            truncated,
            incomplete,
        }
    }
}

impl NavEngine {
    // ========================================================================
    // 6. Find References (Stage 1 4-Dim Pruning + Stage 2 On-Demand Re-parse)
    // ========================================================================

    pub fn find_refs(
        &self,
        file: &Path,
        line: u32,
        col: u32,
        limit: usize,
    ) -> io::Result<RefsReport> {
        let (crate_id, file_id, resolved_path) = self.locate_file(file)?;
        let src = fs::read_to_string(&resolved_path)?;
        let line_idx = LineIndex::new(&src);
        let byte_offset = line_idx.offset(line, col).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("invalid position {line}:{col}"),
            )
        })?;
        self.find_refs_in_source(
            (crate_id, file_id, &resolved_path, &src, byte_offset),
            (limit, None, None, true),
            &mut EphemeralLineCache::default(),
        )
    }

    /// Find references at an exact byte offset, optionally using an unsaved buffer `src_override`.
    pub fn find_refs_at_offset(
        &self,
        file: &Path,
        byte_offset: u32,
        src_override: Option<&str>,
        limit: usize,
    ) -> io::Result<RefsReport> {
        self.find_refs_with_overlay(file, byte_offset, src_override, None, limit)
    }

    pub fn find_refs_with_overlay(
        &self,
        file: &Path,
        byte_offset: u32,
        src_override: Option<&str>,
        overlay: Option<&DirtyOverlay>,
        limit: usize,
    ) -> io::Result<RefsReport> {
        self.find_refs_with_overlay_cancel(file, byte_offset, src_override, overlay, limit, None)
    }

    pub fn find_refs_with_overlay_cancel(
        &self,
        file: &Path,
        byte_offset: u32,
        src_override: Option<&str>,
        overlay: Option<&DirtyOverlay>,
        limit: usize,
        cancel: Option<&AtomicBool>,
    ) -> io::Result<RefsReport> {
        let mut loc_cache = EphemeralLineCache::default();
        self.find_refs_with_overlay_cancel_opts(
            file,
            byte_offset,
            src_override,
            overlay,
            limit,
            cancel,
            true,
            &mut loc_cache,
        )
    }

    /// Find references reusing a caller-owned `EphemeralLineCache` and optional snippet elision
    /// (`include_snippets = false` skips per-hit `String` snippet allocations for LSP / compact CLI).
    #[allow(clippy::too_many_arguments)]
    pub fn find_refs_with_overlay_cancel_opts(
        &self,
        file: &Path,
        byte_offset: u32,
        src_override: Option<&str>,
        overlay: Option<&DirtyOverlay>,
        limit: usize,
        cancel: Option<&AtomicBool>,
        include_snippets: bool,
        loc_cache: &mut EphemeralLineCache,
    ) -> io::Result<RefsReport> {
        let loaded = self.resolve_file_overlay(file, src_override, overlay)?;
        self.find_refs_in_source(
            (
                loaded.crate_id,
                loaded.file_id,
                &loaded.resolved_path,
                &loaded.src,
                byte_offset,
            ),
            (limit, loaded.overlay(), cancel, include_snippets),
            loc_cache,
        )
    }

    /// Start a cooperatively preemptible `textDocument/references` job (Stage 1 runs immediately;
    /// Stage 2 advances incrementally via [`ResumableRefsJob::step`]).
    #[allow(clippy::too_many_arguments)]
    pub fn start_refs_job(
        &self,
        file: &Path,
        byte_offset: u32,
        src_override: Option<&str>,
        overlay: Option<&DirtyOverlay>,
        limit: usize,
        include_snippets: bool,
        loc_cache: &mut EphemeralLineCache,
    ) -> io::Result<ResumableRefsJob> {
        let loaded = self.resolve_file_overlay(file, src_override, overlay)?;
        let (crate_id, file_id, resolved_path, src, eff_overlay) = (
            loaded.crate_id,
            loaded.file_id,
            &loaded.resolved_path,
            &*loaded.src,
            loaded.overlay(),
        );
        let tree = self.resolver.build_syntax_tree_for_offset(
            crate_id,
            file_id,
            src,
            byte_offset,
            eff_overlay,
        );
        if let Some((decl_name_off, ctor_filter)) = detect_adt_ctor_brace_cursor(&tree, byte_offset)
        {
            let mut report = self.find_refs_in_source(
                (crate_id, file_id, resolved_path, src, decl_name_off),
                (limit, eff_overlay, None, include_snippets),
                loc_cache,
            )?;
            self.filter_refs_report_for_adt_ctor(&mut report, ctor_filter, loc_cache);
            return Ok(ResumableRefsJob {
                inner: ResumableRefsInner::Ready(Box::new(report)),
            });
        }
        let eff_offset = effective_refs_cursor_offset(&tree, byte_offset);
        if let Some(fast_report) = self.try_fast_lexical_refs(
            &tree,
            (crate_id, file_id, resolved_path, src, eff_offset),
            (eff_overlay, limit, include_snippets),
            loc_cache,
        ) {
            return Ok(ResumableRefsJob {
                inner: ResumableRefsInner::Ready(Box::new(fast_report)),
            });
        }

        let analysis = analyze_cursor_in_tree(&tree, src, eff_offset);
        let (target_id, target_def, confidence, extra_target_ids) = match self
            .resolve_refs_cursor_target(
                &tree,
                (crate_id, file_id, src, eff_offset),
                &analysis,
                eff_overlay,
                loc_cache,
            ) {
            RefsCursorOutcome::Resolved {
                target_id,
                target_def,
                confidence,
                extra_target_ids,
            } => (target_id, target_def, confidence, extra_target_ids),
            RefsCursorOutcome::Unresolved(report) => {
                return Ok(ResumableRefsJob {
                    inner: ResumableRefsInner::Ready(Box::new(report)),
                });
            }
        };
        if !extra_target_ids.is_empty() {
            let report = self.find_refs_for_multi_targets(
                (target_id, target_def, confidence, &extra_target_ids),
                (limit, eff_overlay, None, include_snippets),
                false,
                loc_cache,
            );
            return Ok(ResumableRefsJob {
                inner: ResumableRefsInner::Ready(Box::new(report)),
            });
        }
        let (eff_target_id, eff_target_def, extra_trait_decl_hit) = self
            .maybe_lift_trait_impl_assoc_type(
                target_id,
                target_def,
                eff_overlay,
                include_snippets,
                loc_cache,
            );
        let ident = eff_target_def.name.clone();
        let meta = self.extract_ref_meta(Some(eff_target_id), &ident, eff_overlay);
        let candidates = self.run_stage1_prune(&meta);
        let module_super_files = self.module_super_ws_files(&meta);
        let candidates_pruned = candidates.len();
        let mut initial_hits = Vec::new();
        if let Some(th) = extra_trait_decl_hit {
            initial_hits.push(th);
        }
        let cursor = Stage2Cursor::new(
            meta,
            Some(eff_target_id),
            Some(eff_target_def),
            candidates,
            module_super_files,
            eff_overlay,
            Stage2Sink::Refs {
                hits: initial_hits,
                limit,
                include_snippets,
            },
        );
        Ok(ResumableRefsJob {
            inner: ResumableRefsInner::Running {
                cursor: Box::new(cursor),
                candidates_pruned,
                confidence: Some(confidence),
            },
        })
    }

    /// Filter a `RefsReport` to only ADT constructor/literal expressions when the cursor was
    /// placed on the opening `{` or `(` of a `struct`/`union`/`enum`/`variant` definition.
    fn filter_refs_report_for_adt_ctor(
        &self,
        report: &mut RefsReport,
        filter: AdtCtorFilter,
        loc_cache: &mut EphemeralLineCache,
    ) {
        report.hits.retain(|hit| {
            let Some((fsrc, _)) = loc_cache.get_or_load(&hit.file) else {
                return false;
            };
            ref_hit_matches_adt_ctor_filter(fsrc, hit.byte_start, filter)
        });
    }

    /// For an associated `type Assoc = ...;` inside `impl Trait for T`, lift the search to the
    /// trait's `type Assoc;` declaration (matching rust-analyzer's semantics where associated type
    /// impls and trait decls are unified), keeping the cursor's own impl def as `target_def` so
    /// `is_same_as_def` excludes the cursor's own declaration and includes the trait's declaration!
    fn maybe_lift_trait_impl_assoc_type(
        &self,
        target_id: GlobalDefId,
        target_def: ResolvedDef,
        overlay: Option<&DirtyOverlay>,
        include_snippets: bool,
        loc_cache: &mut EphemeralLineCache,
    ) -> (GlobalDefId, ResolvedDef, Option<RefHit>) {
        let Some(info) = self.resolver.def_info(target_id, overlay) else {
            return (target_id, target_def, None);
        };
        if info.kind != DefKind::TypeAlias {
            return (target_id, target_def, None);
        }
        let Some(pid) = info.parent_def else {
            return (target_id, target_def, None);
        };
        if self.resolver.def_kind(pid, overlay) != Some(DefKind::Impl) {
            return (target_id, target_def, None);
        }
        let Some(tr_item) = self
            .resolver
            .resolve_trait_item_for_impl_item(target_id, overlay)
        else {
            return (target_id, target_def, None);
        };
        let extra_hit = self
            .format_resolved_def(tr_item, overlay, loc_cache)
            .map(|rd| {
                let (byte_start, byte_len, line, col, snippet) =
                    if let Some((text, idx)) = loc_cache.get_or_load(&rd.location.file) {
                        let (ns, ne) = find_def_name_byte_span(
                            text,
                            rd.location.byte_start,
                            rd.location.byte_len,
                            &rd.name,
                        )
                        .unwrap_or((
                            rd.location.byte_start,
                            rd.location.byte_start.saturating_add(rd.name.len() as u32),
                        ));
                        let (ln, cl) = idx.line_col(ns);
                        let snip = if include_snippets {
                            idx.line_slice(text, ln).trim().to_owned()
                        } else {
                            String::new()
                        };
                        (ns, ne.saturating_sub(ns), ln, cl, snip)
                    } else {
                        (
                            rd.location.byte_start,
                            rd.name.len() as u32,
                            rd.location.line,
                            rd.location.col,
                            String::new(),
                        )
                    };
                RefHit {
                    file: rd.location.file,
                    line,
                    col,
                    byte_start,
                    byte_len,
                    enclosing_fn: String::new(),
                    context: "trait_decl".to_owned(),
                    snippet,
                }
            });
        // Keep `target_def` pointing at the original impl item so `is_same_as_def` filters out
        // the cursor's own impl item while `eff_target_id = tr_item` finds all trait/impl refs!
        (tr_item, target_def, extra_hit)
    }

    /// Unified single-file lexical references fast-path shared by BOTH `start_refs_job` (LSP)
    /// and `find_refs_in_source` (CLI): locals, generic type params, nested fns (and local-impl
    /// methods), lifetimes/labels, control-flow branch/exit/yield/jump highlights, trait `Self`,
    /// primitives, and `use self;`.
    fn try_fast_lexical_refs(
        &self,
        tree: &SyntaxTree,
        pos: (u16, u16, &Path, &str, u32),
        opts: (Option<&DirtyOverlay>, usize, bool),
        loc_cache: &mut EphemeralLineCache,
    ) -> Option<RefsReport> {
        let (crate_id, _file_id, resolved_path, src, byte_offset) = pos;
        let (_overlay, limit, include_snippets) = opts;
        let fallback_cfg = rsym_cfg::CfgOptions::host_fallback();
        let cfg_eval =
            |expr: &str| self.is_cfg_expr_active_for_crate(crate_id, expr, &fallback_cfg);
        let local_opt =
            resolve_local_in_tree_with_cfg(tree, src, byte_offset, None, Some(&cfg_eval)).or_else(
                || resolve_format_arg_local_at_cursor(tree, src, byte_offset, Some(&cfg_eval)),
            );
        if let Some(local) = local_opt {
            let line_idx = LineIndex::new(src);
            let file_str = resolved_path.to_string_lossy().into_owned();
            let target_def = self.format_local_def(
                crate_id,
                resolved_path,
                src,
                &local.name,
                local.decl_start,
                local.decl_len,
                None,
            );
            let mut all_occs: Vec<(u32, u32, &'static str)> = Vec::new();
            let mut seen_starts: FxHashSet<u32> = FxHashSet::default();
            for occ in &local.occurrences {
                if occ.is_decl {
                    continue;
                }
                if seen_starts.insert(occ.byte_start) {
                    let ctx = match occ.kind {
                        HighlightKind::Write => "local_write",
                        _ => "local_read",
                    };
                    all_occs.push((occ.byte_start, occ.byte_len, ctx));
                }
            }
            if !local.cursor_decl_inactive_cfg {
                for (cs, ce) in
                    collect_format_arg_captures_for_local(tree, src, &local, Some(&cfg_eval))
                {
                    if seen_starts.insert(cs) {
                        all_occs.push((cs, ce.saturating_sub(cs), "local_read"));
                    }
                }
            }
            rsym_store::sort_unstable_by_cmp(&mut all_occs, |a, b| a.0.cmp(&b.0));
            let mut hits = Vec::new();
            let mut truncated = false;
            for (bs, bl, ctx) in all_occs {
                let (line, col) = line_idx.line_col(bs);
                let snippet = if include_snippets {
                    line_idx.line_slice(src, line).trim().to_owned()
                } else {
                    String::new()
                };
                hits.push(RefHit {
                    file: file_str.clone(),
                    line,
                    col,
                    byte_start: bs,
                    byte_len: bl,
                    enclosing_fn: String::new(),
                    context: ctx.to_owned(),
                    snippet,
                });
                if limit > 0 && hits.len() >= limit {
                    truncated = true;
                    break;
                }
            }
            let incomplete = if local.cursor_decl_inactive_cfg {
                vec!["inactive_cfg".to_owned()]
            } else {
                Vec::new()
            };
            return Some(RefsReport {
                target: Some(target_def),
                confidence: Some(ResolutionConfidence::Exact),
                candidates: Vec::new(),
                candidates_pruned: 1,
                fns_parsed: 1,
                hits,
                truncated,
                incomplete,
                evidence: None,
            });
        }

        if let Some(gp) = resolve_generic_type_param_in_tree(tree, src, byte_offset) {
            let line_idx = LineIndex::new(src);
            let file_str = resolved_path.to_string_lossy().into_owned();
            let target_def = self.format_generic_param_def(crate_id, resolved_path, src, &gp);
            let mut hits = Vec::new();
            let mut truncated = false;
            for occ in &gp.occurrences {
                if occ.is_decl {
                    continue;
                }
                let (line, col) = line_idx.line_col(occ.byte_start);
                let snippet = if include_snippets {
                    line_idx.line_slice(src, line).trim().to_owned()
                } else {
                    String::new()
                };
                hits.push(RefHit {
                    file: file_str.clone(),
                    line,
                    col,
                    byte_start: occ.byte_start,
                    byte_len: occ.byte_len,
                    enclosing_fn: gp.owner_name.clone(),
                    context: "type_param".to_owned(),
                    snippet,
                });
                if limit > 0 && hits.len() >= limit {
                    truncated = true;
                    break;
                }
            }
            return Some(RefsReport {
                target: Some(target_def),
                confidence: Some(ResolutionConfidence::Exact),
                candidates: Vec::new(),
                candidates_pruned: 1,
                fns_parsed: 1,
                hits,
                truncated,
                incomplete: Vec::new(),
                evidence: None,
            });
        }

        if let NestedFnLookup::Ambiguous(candidates) = lookup_nested_fn_at_cursor(
            tree,
            src,
            byte_offset,
            crate_id,
            self.world.crate_name(crate_id),
            resolved_path,
        ) {
            return Some(RefsReport {
                target: None,
                confidence: Some(ResolutionConfidence::Ambiguous),
                candidates,
                candidates_pruned: 0,
                fns_parsed: 1,
                hits: Vec::new(),
                truncated: false,
                incomplete: Vec::new(),
                evidence: None,
            });
        }

        if let Some((nested_def, occs, owner_name)) = collect_nested_fn_occurrences(
            tree,
            src,
            byte_offset,
            crate_id,
            self.world.crate_name(crate_id),
            resolved_path,
        )
        .or_else(|| {
            collect_nested_local_item_occurrences(
                tree,
                src,
                byte_offset,
                crate_id,
                self.world.crate_name(crate_id),
                resolved_path,
            )
        }) {
            let line_idx = LineIndex::new(src);
            let file_str = resolved_path.to_string_lossy().into_owned();
            let mut hits = Vec::new();
            let mut truncated = false;
            for (bs, bl, is_decl) in occs {
                if is_decl {
                    continue;
                }
                let (line, col) = line_idx.line_col(bs);
                let snippet = if include_snippets {
                    line_idx.line_slice(src, line).trim().to_owned()
                } else {
                    String::new()
                };
                hits.push(RefHit {
                    file: file_str.clone(),
                    line,
                    col,
                    byte_start: bs,
                    byte_len: bl,
                    enclosing_fn: owner_name.clone(),
                    context: "nested_fn".to_owned(),
                    snippet,
                });
                if limit > 0 && hits.len() >= limit {
                    truncated = true;
                    break;
                }
            }
            return Some(RefsReport {
                target: Some(nested_def),
                confidence: Some(ResolutionConfidence::Exact),
                candidates: Vec::new(),
                candidates_pruned: 1,
                fns_parsed: 1,
                hits,
                truncated,
                incomplete: Vec::new(),
                evidence: None,
            });
        }

        if let Some(report) = self.try_macro_aware_exit_point_refs(tree, pos, opts, loc_cache) {
            return Some(report);
        }

        if let Some(spans) = collect_single_file_lexical_refs(tree, src, byte_offset) {
            let line_idx = LineIndex::new(src);
            let file_str = resolved_path.to_string_lossy().into_owned();
            let mut hits = Vec::new();
            let mut truncated = false;
            for (bs, be, ctx) in spans {
                let (line, col) = line_idx.line_col(bs);
                let snippet = if include_snippets {
                    line_idx.line_slice(src, line).trim().to_owned()
                } else {
                    String::new()
                };
                hits.push(RefHit {
                    file: file_str.clone(),
                    line,
                    col,
                    byte_start: bs,
                    byte_len: be.saturating_sub(bs),
                    enclosing_fn: String::new(),
                    context: ctx.to_owned(),
                    snippet,
                });
                if limit > 0 && hits.len() >= limit {
                    truncated = true;
                    break;
                }
            }
            return Some(RefsReport {
                target: None,
                confidence: Some(ResolutionConfidence::Exact),
                candidates: Vec::new(),
                candidates_pruned: 1,
                fns_parsed: 1,
                hits,
                truncated,
                incomplete: Vec::new(),
                evidence: None,
            });
        }

        None
    }

    /// Macro- and `include!`-aware exit-point (`fn` / `return`) reference collection.
    /// Handles `return` inside `macro_rules!` invocations (including when the macro splices `$blk`
    /// into both a macro-defined nested `fn` and the enclosing `fn`, plus diverging `macro!()` and
    /// `include!("rel.rs")` expressions). Returns `None` when the cursor is not on an exit-point
    /// keyword or when no macro/`include!` participates in the enclosing callable body.
    fn try_macro_aware_exit_point_refs(
        &self,
        tree: &SyntaxTree,
        pos: (u16, u16, &Path, &str, u32),
        opts: (Option<&DirtyOverlay>, usize, bool),
        loc_cache: &mut EphemeralLineCache,
    ) -> Option<RefsReport> {
        let (crate_id, file_id, resolved_path, src, byte_offset) = pos;
        let (overlay, limit, include_snippets) = opts;
        use rsym_parser::{Edition, LexedStr, SyntaxKind};

        let tok_id = tree.find_token_at(byte_offset).or_else(|| {
            byte_offset
                .checked_sub(1)
                .and_then(|o| tree.find_token_at(o))
        })?;
        let tok = tree.tokens[tok_id as usize];
        if !matches!(tok.kind, SyntaxKind::FN_KW | SyntaxKind::RETURN_KW) {
            return None;
        }
        let on_fn_kw = tok.kind == SyntaxKind::FN_KW;
        if on_fn_kw
            && (tok.parent == u32::MAX || tree.nodes[tok.parent as usize].kind != SyntaxKind::FN)
        {
            return None;
        }
        let ancs = tree.ancestors(tok.parent);
        let owner = ancs.iter().copied().find(|&a| {
            matches!(
                tree.nodes[a as usize].kind,
                SyntaxKind::FN | SyntaxKind::CLOSURE_EXPR
            ) || is_async_block(tree, a)
        })?;
        if tree.nodes[owner as usize].kind != SyntaxKind::FN {
            return None;
        }
        let body = tree.find_child(owner, SyntaxKind::BLOCK_EXPR)?;
        let cursor_mc = ancs
            .iter()
            .copied()
            .take_while(|&a| a != owner)
            .find(|&a| tree.nodes[a as usize].kind == SyntaxKind::MACRO_CALL);

        // Collect all `MACRO_CALL` nodes directly belonging to `owner` (not inside nested fns/closures/async).
        fn collect_direct_macro_calls(
            tree: &SyntaxTree,
            nid: u32,
            root_nid: u32,
            out: &mut Vec<u32>,
        ) {
            let node = &tree.nodes[nid as usize];
            if nid != root_nid
                && (matches!(node.kind, SyntaxKind::FN | SyntaxKind::CLOSURE_EXPR)
                    || is_async_block(tree, nid))
            {
                return;
            }
            if node.kind == SyntaxKind::MACRO_CALL {
                out.push(nid);
                return;
            }
            for child in tree.child_nodes(nid) {
                collect_direct_macro_calls(tree, child, root_nid, out);
            }
        }
        let mut body_mcs = Vec::new();
        collect_direct_macro_calls(tree, body, owner, &mut body_mcs);
        if cursor_mc.is_none() && body_mcs.is_empty() {
            return None;
        }

        let cur_file_str = resolved_path.to_string_lossy().into_owned();
        let mut raw_hits: Vec<(String, u32, u32)> = Vec::new();
        let mut exits_enclosing = true;
        let mut saw_macro_activity = false;

        // 1. If cursor sits on `return` inside a `macro_rules!` invocation, inspect where the
        //    macro splices it (nested `fn` inside macro def AND/OR enclosing `fn`).
        if !on_fn_kw
            && let Some(mc_nid) = cursor_mc
            && let Some(ma) = self.analyze_macro_call_exit_points(
                (crate_id, file_id, src),
                tree,
                (mc_nid, Some(tok.byte_start)),
                overlay,
                loc_cache,
            )
        {
            if !ma.nested_fn_kws.is_empty() {
                saw_macro_activity = true;
                raw_hits.extend(ma.nested_fn_kws.into_iter().map(|(f, s, e)| {
                    (
                        rsym_store::canonicalize_clean(Path::new(&f))
                            .to_string_lossy()
                            .into_owned(),
                        s,
                        e,
                    )
                }));
            }
            exits_enclosing = ma.exits_enclosing;
            if !exits_enclosing {
                saw_macro_activity = true;
                raw_hits.push((cur_file_str.clone(), tok.byte_start, tok.byte_end));
            }
        }

        // 2. Collect enclosing `fn` exit points, including diverging macro calls and `include!`.
        if exits_enclosing {
            let mut local_spans = Vec::new();
            if let Some(fk) = find_direct_tok(tree, owner, SyntaxKind::FN_KW) {
                let t = tree.tokens[fk as usize];
                local_spans.push((t.byte_start, t.byte_end));
            }
            collect_fn_exits_recursive(tree, body, owner, on_fn_kw, false, &mut local_spans);
            if on_fn_kw && tree.find_child(owner, SyntaxKind::RET_TYPE).is_some() {
                collect_branch_tail_exprs(tree, body, &mut local_spans);
            }
            for (s, e) in local_spans {
                raw_hits.push((cur_file_str.clone(), s, e));
            }

            for mc_nid in body_mcs {
                let Some(mc_info) = extract_macro_call_from_node(tree, src, mc_nid) else {
                    continue;
                };
                if mc_info.mac_segs.last().map(String::as_str) == Some("include") {
                    if let Some(str_tok) = mc_info
                        .arg_toks
                        .iter()
                        .find(|t| t.kind == SyntaxKind::STRING)
                    {
                        let rel = str_tok.text.trim_matches('"');
                        if let Some(parent_dir) = resolved_path.parent() {
                            let inc_path = rsym_store::canonicalize_clean(&parent_dir.join(rel));
                            let inc_path_str = inc_path.to_string_lossy().into_owned();
                            let inc_src_opt = overlay
                                .and_then(|ov| {
                                    ov.find_by_path(&inc_path).map(|of| of.src.to_string())
                                })
                                .or_else(|| {
                                    loc_cache
                                        .get_or_load(&inc_path_str)
                                        .map(|(s, _)| s.to_string())
                                });
                            if let Some(inc_src) = inc_src_opt {
                                // Lex included file tokens and collect top-level `return` exits
                                // (outside nested `fn`/closures/`async` blocks) + divergence check.
                                let lexed = LexedStr::new(Edition::Edition2024, &inc_src);
                                let mut inc_toks: Vec<ExpandedTok> = Vec::new();
                                for i in 0..lexed.len() {
                                    let k = lexed.kind(i);
                                    if k.is_trivia() || k == SyntaxKind::EOF {
                                        continue;
                                    }
                                    let r = lexed.text_range(i);
                                    inc_toks.push(ExpandedTok {
                                        kind: k,
                                        text: inc_src[r.start..r.end].to_owned(),
                                        from_call_site: false,
                                        byte_start: r.start as u32,
                                        byte_end: r.end as u32,
                                    });
                                }
                                let mut inc_rets = Vec::new();
                                // Collect top-level `return` tokens in `inc_src` via wrapped parse.
                                let wrapped = format!("fn __rsym_inc__() {{\n{inc_src}\n}}");
                                let prefix_len = "fn __rsym_inc__() {\n".len() as u32;
                                let inc_tree = SyntaxTree::build_for_offset(&wrapped, prefix_len);
                                if let Some(wfn) =
                                    inc_tree.nodes.iter().position(|n| n.kind == SyntaxKind::FN)
                                    && let Some(wbody) =
                                        inc_tree.find_child(wfn as u32, SyntaxKind::BLOCK_EXPR)
                                {
                                    collect_fn_exits_recursive(
                                        &inc_tree,
                                        wbody,
                                        wfn as u32,
                                        on_fn_kw,
                                        false,
                                        &mut inc_rets,
                                    );
                                }
                                for (rs, re) in &inc_rets {
                                    if *rs >= prefix_len {
                                        let adj_s = rs - prefix_len;
                                        let adj_e = re.saturating_sub(prefix_len);
                                        if (adj_e as usize) <= inc_src.len() {
                                            saw_macro_activity = true;
                                            raw_hits.push((inc_path_str.clone(), adj_s, adj_e));
                                        }
                                    }
                                }
                                if expanded_expr_unconditionally_diverges(&inc_toks) {
                                    saw_macro_activity = true;
                                    raw_hits.push((
                                        cur_file_str.clone(),
                                        mc_info.mc_start,
                                        mc_info.mc_end,
                                    ));
                                }
                            }
                        }
                    }
                    continue;
                }
                if let Some(ma) = self.analyze_macro_call_exit_points(
                    (crate_id, file_id, src),
                    tree,
                    (mc_nid, None),
                    overlay,
                    loc_cache,
                ) && ma.diverges
                {
                    saw_macro_activity = true;
                    raw_hits.push((cur_file_str.clone(), mc_info.mc_start, mc_info.mc_end));
                }
            }
        }

        if !saw_macro_activity {
            return None;
        }

        raw_hits.sort();
        raw_hits.dedup();
        let cur_line_idx = LineIndex::new(src);
        let mut hits = Vec::new();
        let mut truncated = false;
        for (fpath, bs, be) in raw_hits {
            let (line, col, snippet) = if fpath == cur_file_str {
                let (ln, cl) = cur_line_idx.line_col(bs);
                let snip = if include_snippets {
                    cur_line_idx.line_slice(src, ln).trim().to_owned()
                } else {
                    String::new()
                };
                (ln, cl, snip)
            } else if let Some((fsrc, fidx)) = loc_cache.get_or_load(&fpath) {
                let (ln, cl) = fidx.line_col(bs);
                let snip = if include_snippets {
                    fidx.line_slice(fsrc, ln).trim().to_owned()
                } else {
                    String::new()
                };
                (ln, cl, snip)
            } else {
                (1, 1, String::new())
            };
            hits.push(RefHit {
                file: fpath,
                line,
                col,
                byte_start: bs,
                byte_len: be.saturating_sub(bs),
                enclosing_fn: String::new(),
                context: "exit".to_owned(),
                snippet,
            });
            if limit > 0 && hits.len() >= limit {
                truncated = true;
                break;
            }
        }
        Some(RefsReport {
            target: None,
            confidence: Some(ResolutionConfidence::Exact),
            candidates: Vec::new(),
            candidates_pruned: 1,
            fns_parsed: 1,
            hits,
            truncated,
            incomplete: Vec::new(),
            evidence: None,
        })
    }

    /// Find references at 1-based `(line, col)` with optional snippet elision.
    pub fn find_refs_opts(
        &self,
        file: &Path,
        line: u32,
        col: u32,
        limit: usize,
        include_snippets: bool,
    ) -> io::Result<RefsReport> {
        self.find_refs_opts_explain(file, line, col, limit, include_snippets, false)
    }

    /// Find references at 1-based `(line, col)` with optional snippet elision and structured
    /// [`SearchEvidence`] collection (`explain = true`).
    pub fn find_refs_opts_explain(
        &self,
        file: &Path,
        line: u32,
        col: u32,
        limit: usize,
        include_snippets: bool,
        explain: bool,
    ) -> io::Result<RefsReport> {
        let (crate_id, file_id, resolved_path) = self.locate_file(file)?;
        let src = fs::read_to_string(&resolved_path)?;
        let line_idx = LineIndex::new(&src);
        let byte_offset = line_idx.offset(line, col).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("invalid position {line}:{col}"),
            )
        })?;
        let mut loc_cache = EphemeralLineCache::default();
        self.find_refs_in_source_explain(
            (crate_id, file_id, &resolved_path, &src, byte_offset),
            (limit, None, None, include_snippets),
            explain,
            &mut loc_cache,
        )
    }

    fn find_refs_in_source(
        &self,
        pos: (u16, u16, &Path, &str, u32),
        opts: (usize, Option<&DirtyOverlay>, Option<&AtomicBool>, bool),
        loc_cache: &mut EphemeralLineCache,
    ) -> io::Result<RefsReport> {
        self.find_refs_in_source_explain(pos, opts, false, loc_cache)
    }

    fn find_refs_in_source_explain(
        &self,
        pos: (u16, u16, &Path, &str, u32),
        opts: (usize, Option<&DirtyOverlay>, Option<&AtomicBool>, bool),
        explain: bool,
        loc_cache: &mut EphemeralLineCache,
    ) -> io::Result<RefsReport> {
        let (crate_id, file_id, resolved_path, src, byte_offset) = pos;
        let (limit, overlay, cancel, include_snippets) = opts;
        // Lexical-scope local variable & single-file references (respecting Rust shadowing!).
        let tree = self.resolver.build_syntax_tree_for_offset(
            crate_id,
            file_id,
            src,
            byte_offset,
            overlay,
        );
        if let Some((decl_name_off, ctor_filter)) = detect_adt_ctor_brace_cursor(&tree, byte_offset)
        {
            let mut report = self.find_refs_in_source_explain(
                (crate_id, file_id, resolved_path, src, decl_name_off),
                opts,
                explain,
                loc_cache,
            )?;
            // Preserve pre-filter `ev.verified_hits` so constructor-filtered searches NEVER
            // misrepresent a used type as unused, and explicitly record `constructor_filtered`.
            self.filter_refs_report_for_adt_ctor(&mut report, ctor_filter, loc_cache);
            if let Some(ref mut ev) = report.evidence {
                push_unique_blocker(&mut ev.audit_blockers, "constructor_filtered");
            }
            return Ok(report);
        }
        let eff_offset = effective_refs_cursor_offset(&tree, byte_offset);
        if let Some(mut fast_report) = self.try_fast_lexical_refs(
            &tree,
            (crate_id, file_id, resolved_path, src, eff_offset),
            (overlay, limit, include_snippets),
            loc_cache,
        ) {
            if explain {
                let verified_hits = fast_report.hits.len();
                let mut blockers = Vec::new();
                let is_local_target = fast_report
                    .target
                    .as_ref()
                    .is_some_and(|t| t.kind == "local");
                if is_local_target {
                    let lname = fast_report
                        .target
                        .as_ref()
                        .map(|t| t.name.as_str())
                        .unwrap_or("");
                    let fallback_cfg = rsym_cfg::CfgOptions::host_fallback();
                    let cfg_eval = |expr: &str| {
                        self.is_cfg_expr_active_for_crate(crate_id, expr, &fallback_cfg)
                    };
                    if let Some(code) = local_audit_blocker_for_explain(
                        &tree,
                        src,
                        eff_offset,
                        lname,
                        verified_hits,
                        Some(&cfg_eval),
                    ) {
                        blockers.push(code.to_owned());
                    }
                } else {
                    blockers.push("lexical_fast_path_unverified".to_owned());
                }
                fast_report.evidence = Some(SearchEvidence {
                    postings_seen: 1,
                    context_candidates: 1,
                    reachable_candidates: 1,
                    bodies_checked: 1,
                    verified_hits,
                    audit_blockers: blockers,
                    ..SearchEvidence::default()
                });
            }
            return Ok(fast_report);
        }

        let analysis = analyze_cursor_in_tree(&tree, src, eff_offset);
        let (target_id, target_def, confidence, extra_target_ids) = match self
            .resolve_refs_cursor_target(
                &tree,
                (crate_id, file_id, src, eff_offset),
                &analysis,
                overlay,
                loc_cache,
            ) {
            RefsCursorOutcome::Resolved {
                target_id,
                target_def,
                confidence,
                extra_target_ids,
            } => (target_id, target_def, confidence, extra_target_ids),
            RefsCursorOutcome::Unresolved(report) => return Ok(report),
        };
        if !extra_target_ids.is_empty() {
            return Ok(self.find_refs_for_multi_targets(
                (target_id, target_def, confidence, &extra_target_ids),
                opts,
                explain,
                loc_cache,
            ));
        }

        let (eff_target_id, eff_target_def, extra_trait_decl_hit) = self
            .maybe_lift_trait_impl_assoc_type(
                target_id,
                target_def,
                overlay,
                include_snippets,
                loc_cache,
            );
        let ident = eff_target_def.name.clone();

        // Derive Stage 1 pruning metadata from the resolved definition.
        let meta = self.extract_ref_meta(Some(eff_target_id), &ident, overlay);

        // Stage 1: Function-level identifier + context + reachability pruning on `world.ridx`.
        let (candidates, s1_stats) = self.run_stage1_prune_with_stats(&meta);
        let candidates_pruned = candidates.len();

        // Stage 2: On-demand `pread` single-fn body re-parse + Tier 2 receiver verification + live overlay scan!
        let (fns_parsed, mut hits, truncated, incomplete, mut evidence) = self
            .run_stage2_verify_with_evidence(
                stage2::Stage2VerifyReq {
                    meta: &meta,
                    target_id: Some(eff_target_id),
                    target_def: Some(&eff_target_def),
                    candidates: &candidates,
                    limit,
                    overlay,
                    cancel,
                    include_snippets,
                    deadline: None,
                    max_candidates: None,
                },
                s1_stats,
                explain,
                loc_cache,
            );
        if let Some(th) = extra_trait_decl_hit
            && !hits
                .iter()
                .any(|h| h.file == th.file && h.byte_start == th.byte_start)
        {
            hits.insert(0, th);
        }
        if let Some(ref mut ev) = evidence {
            ev.verified_hits = ev.verified_hits.max(hits.len());
            for b in self.collect_target_audit_blockers(target_id, overlay, loc_cache) {
                push_unique_blocker(&mut ev.audit_blockers, &b);
            }
            if eff_target_id != target_id {
                for b in self.collect_target_audit_blockers(eff_target_id, overlay, loc_cache) {
                    push_unique_blocker(&mut ev.audit_blockers, &b);
                }
            }
        }

        Ok(RefsReport {
            target: Some(eff_target_def),
            confidence: Some(confidence),
            candidates: Vec::new(),
            candidates_pruned,
            fns_parsed,
            hits,
            truncated,
            incomplete,
            evidence,
        })
    }

    fn resolve_refs_cursor_target(
        &self,
        tree: &SyntaxTree,
        pos: (u16, u16, &str, u32),
        analysis: &CursorAnalysis,
        overlay: Option<&DirtyOverlay>,
        loc_cache: &mut EphemeralLineCache,
    ) -> RefsCursorOutcome {
        let (crate_id, file_id, src, byte_offset) = pos;
        let resolution = self.resolve_cursor_target_with_confidence(
            tree,
            crate_id,
            file_id,
            src,
            byte_offset,
            analysis,
            overlay,
            None,
        );
        let format_sorted_candidates =
            |ids: &[GlobalDefId], loc_cache: &mut EphemeralLineCache| -> Vec<ResolvedDef> {
                let mut cands: Vec<ResolvedDef> = ids
                    .iter()
                    .filter_map(|&id| self.format_resolved_def(id, overlay, loc_cache))
                    .collect();
                rsym_store::sort_unstable_by_cmp(&mut cands, |a, b| {
                    a.crate_name
                        .cmp(&b.crate_name)
                        .then_with(|| a.module_path.cmp(&b.module_path))
                        .then_with(|| a.name.cmp(&b.name))
                        .then_with(|| a.location.file.cmp(&b.location.file))
                        .then_with(|| a.location.line.cmp(&b.location.line))
                        .then_with(|| a.location.col.cmp(&b.location.col))
                });
                cands.dedup_by(|a, b| a.crate_id == b.crate_id && a.local_def == b.local_def);
                cands
            };

        match resolution.confidence {
            ResolutionConfidence::Exact | ResolutionConfidence::Inferred => {
                if let Some(target_id) = resolution.defs.first().copied()
                    && let Some(target_def) =
                        self.format_resolved_def(target_id, overlay, loc_cache)
                {
                    let mut extra_target_ids = self.collect_same_macro_span_sibling_defs(
                        crate_id,
                        file_id,
                        byte_offset,
                        target_id,
                        overlay,
                    );
                    self.collect_shared_file_crate_sibling_defs(
                        target_id,
                        &target_def,
                        overlay,
                        &mut extra_target_ids,
                    );
                    return RefsCursorOutcome::Resolved {
                        target_id,
                        target_def,
                        confidence: resolution.confidence,
                        extra_target_ids,
                    };
                }
                if let Some((uid, udef)) =
                    self.try_resolve_ufcs_cursor_target(tree, pos, overlay, loc_cache)
                {
                    return RefsCursorOutcome::Resolved {
                        target_id: uid,
                        target_def: udef,
                        confidence: ResolutionConfidence::Exact,
                        extra_target_ids: Vec::new(),
                    };
                }
                if let Some((uid, udef)) = self.try_resolve_inactive_def_cursor_target(
                    crate_id,
                    file_id,
                    byte_offset,
                    analysis,
                    overlay,
                    loc_cache,
                ) {
                    return RefsCursorOutcome::Resolved {
                        target_id: uid,
                        target_def: udef,
                        confidence: ResolutionConfidence::Exact,
                        extra_target_ids: Vec::new(),
                    };
                }
                RefsCursorOutcome::Unresolved(RefsReport {
                    target: None,
                    confidence: None,
                    candidates: Vec::new(),
                    candidates_pruned: 0,
                    fns_parsed: 0,
                    hits: Vec::new(),
                    truncated: false,
                    incomplete: Vec::new(),
                    evidence: None,
                })
            }
            ResolutionConfidence::Ambiguous => {
                // Multi-def macro expansion (`m!(func)` expanding to both `func` and `module::func`
                // at the exact same macro call span): union references for all sibling defs!
                if let Some(first) = resolution.defs.first().copied()
                    && resolution.defs.len() >= 2
                    && self.all_defs_share_macro_call_span(
                        &resolution.defs,
                        crate_id,
                        file_id,
                        byte_offset,
                        overlay,
                    )
                    && let Some(target_def) = self.format_resolved_def(first, overlay, loc_cache)
                {
                    return RefsCursorOutcome::Resolved {
                        target_id: first,
                        target_def,
                        confidence: ResolutionConfidence::Exact,
                        extra_target_ids: resolution.defs[1..].to_vec(),
                    };
                }
                // Consistent with `hover`: for non-macro paths where a macro shares the same name,
                // disambiguate to the unique non-macro definition.
                if matches!(
                    analysis.target,
                    Some(CursorTarget::Path { .. } | CursorTarget::UsePath { .. })
                ) {
                    let non_macros: Vec<GlobalDefId> = resolution
                        .defs
                        .iter()
                        .copied()
                        .filter(|&gid| {
                            self.resolver.def_kind(gid, overlay).is_some_and(|kind| {
                                !matches!(kind, DefKind::MacroRules | DefKind::MacroDef)
                            })
                        })
                        .collect();
                    if non_macros.len() == 1
                        && let Some(target_def) =
                            self.format_resolved_def(non_macros[0], overlay, loc_cache)
                    {
                        return RefsCursorOutcome::Resolved {
                            target_id: non_macros[0],
                            target_def,
                            confidence: ResolutionConfidence::Exact,
                            extra_target_ids: Vec::new(),
                        };
                    }
                }
                if let Some((uid, udef)) =
                    self.try_resolve_ufcs_cursor_target(tree, pos, overlay, loc_cache)
                {
                    return RefsCursorOutcome::Resolved {
                        target_id: uid,
                        target_def: udef,
                        confidence: ResolutionConfidence::Exact,
                        extra_target_ids: Vec::new(),
                    };
                }
                let candidates = format_sorted_candidates(&resolution.defs, loc_cache);
                RefsCursorOutcome::Unresolved(RefsReport {
                    target: None,
                    confidence: Some(ResolutionConfidence::Ambiguous),
                    candidates,
                    candidates_pruned: 0,
                    fns_parsed: 0,
                    hits: Vec::new(),
                    truncated: false,
                    incomplete: Vec::new(),
                    evidence: None,
                })
            }
            ResolutionConfidence::Fallback => {
                if let Some((uid, udef)) =
                    self.try_resolve_ufcs_cursor_target(tree, pos, overlay, loc_cache)
                {
                    return RefsCursorOutcome::Resolved {
                        target_id: uid,
                        target_def: udef,
                        confidence: ResolutionConfidence::Exact,
                        extra_target_ids: Vec::new(),
                    };
                }
                if resolution.defs.is_empty()
                    && let Some((uid, udef)) = self.try_resolve_inactive_def_cursor_target(
                        crate_id,
                        file_id,
                        byte_offset,
                        analysis,
                        overlay,
                        loc_cache,
                    )
                {
                    return RefsCursorOutcome::Resolved {
                        target_id: uid,
                        target_def: udef,
                        confidence: ResolutionConfidence::Exact,
                        extra_target_ids: Vec::new(),
                    };
                }
                let mut incomplete = Vec::new();
                if matches!(
                    analysis.target,
                    Some(CursorTarget::MethodCall { .. } | CursorTarget::FieldAccess { .. })
                ) {
                    incomplete.push("receiver_type_unresolved".to_owned());
                }
                let candidates = format_sorted_candidates(&resolution.defs, loc_cache);
                RefsCursorOutcome::Unresolved(RefsReport {
                    target: None,
                    confidence: Some(ResolutionConfidence::Fallback),
                    candidates,
                    candidates_pruned: 0,
                    fns_parsed: 0,
                    hits: Vec::new(),
                    truncated: false,
                    incomplete,
                    evidence: None,
                })
            }
        }
    }

    /// Fallback for `find_refs` when the cursor sits directly on a `DefName` inside a
    /// `#[cfg]`-inactive file or `#[cfg]`-inactive item: resolves the exact `DefRecord` from the
    /// shard or overlay so explicit dead-code reference queries still work (and mark `inactive_cfg`).
    fn try_resolve_inactive_def_cursor_target(
        &self,
        crate_id: u16,
        file_id: u16,
        byte_offset: u32,
        analysis: &CursorAnalysis,
        overlay: Option<&DirtyOverlay>,
        loc_cache: &mut EphemeralLineCache,
    ) -> Option<(GlobalDefId, ResolvedDef)> {
        let Some(CursorTarget::DefName {
            byte_start: name_off,
            ref name,
        }) = analysis.target
        else {
            return None;
        };
        let target_name = crate::sig::strip_raw_ident(name);
        let probe = name_off.max(byte_offset);
        if let Some(ov) = overlay
            && let Some(of) = ov.get(crate_id, file_id)
        {
            let mut best: Option<(u32, u32)> = None;
            for od in &of.defs {
                if od.span_len == 0
                    || od.span_start > probe
                    || probe >= od.span_start.saturating_add(od.span_len)
                {
                    continue;
                }
                if crate::sig::strip_raw_ident(&od.name) == target_name
                    && best.is_none_or(|(_, bl)| od.span_len < bl)
                {
                    best = Some((od.idx, od.span_len));
                }
            }
            if let Some((idx, _)) = best {
                let gid = of.global_def_id(idx);
                if let Some(rdef) = self.format_resolved_def(gid, overlay, loc_cache) {
                    return Some((gid, rdef));
                }
            }
        }
        let shard = self.cache.get_shard(crate_id)?;
        let view = shard.view();
        let mut best: Option<(u32, u32)> = None;
        for (did, d) in view.defs().iter().enumerate() {
            if d.file_id != file_id
                || d.span_len == 0
                || d.span_start > probe
                || probe >= d.span_start.saturating_add(d.span_len)
            {
                continue;
            }
            if crate::sig::strip_raw_ident(view.def_name(d)) == target_name
                && best.is_none_or(|(_, bl)| d.span_len < bl)
            {
                best = Some((did as u32, d.span_len));
            }
        }
        let (local_def, _) = best?;
        let gid = GlobalDefId {
            crate_id,
            local_def,
        };
        let rdef = self.format_resolved_def(gid, overlay, loc_cache)?;
        Some((gid, rdef))
    }

    /// Run Stage 1 + Stage 2 for a macro-expanded multi-def cursor (`m!(func)` defining both
    /// `func` and `module::func`) and union all verified references cleanly.
    fn find_refs_for_multi_targets(
        &self,
        targets: (
            GlobalDefId,
            ResolvedDef,
            ResolutionConfidence,
            &[GlobalDefId],
        ),
        opts: (usize, Option<&DirtyOverlay>, Option<&AtomicBool>, bool),
        explain: bool,
        loc_cache: &mut EphemeralLineCache,
    ) -> RefsReport {
        let (primary_id, primary_def, confidence, extra_ids) = targets;
        let (limit, overlay, cancel, include_snippets) = opts;
        let mut all_ids = Vec::with_capacity(1 + extra_ids.len());
        all_ids.push(primary_id);
        for &eid in extra_ids {
            if !all_ids.contains(&eid) {
                all_ids.push(eid);
            }
        }
        let mut total_candidates_pruned = 0usize;
        let mut total_fns_parsed = 0usize;
        let mut combined_hits: Vec<RefHit> = Vec::new();
        let mut seen_hits: FxHashSet<(String, u32)> = FxHashSet::default();
        let mut any_truncated = false;
        let mut inc_set: FxHashSet<String> = FxHashSet::default();
        let mut merged_ev = explain.then(SearchEvidence::default);

        for tid in all_ids {
            let Some(tdef) = self.format_resolved_def(tid, overlay, loc_cache) else {
                inc_set.insert("multi_target_skipped".to_owned());
                if let Some(ref mut acc) = merged_ev {
                    push_unique_blocker(&mut acc.audit_blockers, "multi_target_skipped");
                }
                continue;
            };
            if let Some(ref mut acc) = merged_ev {
                for b in self.collect_target_audit_blockers(tid, overlay, loc_cache) {
                    push_unique_blocker(&mut acc.audit_blockers, &b);
                }
            }
            let (eff_tid, eff_tdef, extra_trait_hit) = self.maybe_lift_trait_impl_assoc_type(
                tid,
                tdef,
                overlay,
                include_snippets,
                loc_cache,
            );
            let ident = eff_tdef.name.clone();
            let meta = self.extract_ref_meta(Some(eff_tid), &ident, overlay);
            let (candidates, s1_stats) = self.run_stage1_prune_with_stats(&meta);
            total_candidates_pruned += candidates.len();
            let (fns_parsed, hits, truncated, incomplete, ev_opt) = self
                .run_stage2_verify_with_evidence(
                    stage2::Stage2VerifyReq {
                        meta: &meta,
                        target_id: Some(eff_tid),
                        target_def: Some(&eff_tdef),
                        candidates: &candidates,
                        limit,
                        overlay,
                        cancel,
                        include_snippets,
                        deadline: None,
                        max_candidates: None,
                    },
                    s1_stats,
                    explain,
                    loc_cache,
                );
            total_fns_parsed += fns_parsed;
            any_truncated |= truncated;
            for r in incomplete {
                inc_set.insert(r);
            }
            if let (Some(acc), Some(ev)) = (merged_ev.as_mut(), ev_opt) {
                acc.postings_seen += ev.postings_seen;
                acc.context_candidates += ev.context_candidates;
                acc.reachable_candidates += ev.reachable_candidates;
                acc.bodies_checked += ev.bodies_checked;
                acc.rejected_mismatches += ev.rejected_mismatches;
                acc.unresolved_sites += ev.unresolved_sites;
                acc.skipped_candidates += ev.skipped_candidates;
                acc.unverified_sites_truncated |= ev.unverified_sites_truncated;
                for site in ev.unverified_sites {
                    if acc.unverified_sites.len() >= MAX_EXPLAIN_UNVERIFIED_SITES {
                        acc.unverified_sites_truncated = true;
                        break;
                    }
                    if !acc.unverified_sites.iter().any(|s| {
                        s.file == site.file
                            && s.line == site.line
                            && s.col == site.col
                            && s.reason == site.reason
                    }) {
                        acc.unverified_sites.push(site);
                    }
                }
            }
            if let Some(th) = extra_trait_hit
                && seen_hits.insert((th.file.clone(), th.byte_start))
            {
                combined_hits.push(th);
            }
            for h in hits {
                if seen_hits.insert((h.file.clone(), h.byte_start)) {
                    combined_hits.push(h);
                }
            }
        }
        rsym_store::sort_unstable_by_cmp(&mut combined_hits, |a, b| {
            a.file
                .cmp(&b.file)
                .then_with(|| a.byte_start.cmp(&b.byte_start))
        });
        let pre_trunc_verified = combined_hits.len();
        if limit > 0 && combined_hits.len() > limit {
            combined_hits.truncate(limit);
            any_truncated = true;
        }
        if let Some(ref mut acc) = merged_ev {
            acc.verified_hits = acc.verified_hits.max(pre_trunc_verified);
        }
        let mut incomplete: Vec<String> = inc_set.into_iter().collect();
        incomplete.sort();
        RefsReport {
            target: Some(primary_def),
            confidence: Some(confidence),
            candidates: Vec::new(),
            candidates_pruned: total_candidates_pruned,
            fns_parsed: total_fns_parsed,
            hits: combined_hits,
            truncated: any_truncated,
            incomplete,
            evidence: merged_ev,
        }
    }

    pub(crate) fn def_file_and_span(
        &self,
        gid: GlobalDefId,
        overlay: Option<&DirtyOverlay>,
    ) -> Option<(u16, u32, u32, u32)> {
        if crate::overlay::is_overlay_def(gid.local_def) {
            let ov = overlay?;
            for of in ov.all_files() {
                if of.crate_id != gid.crate_id {
                    continue;
                }
                for od in &of.defs {
                    if of.global_def_id(od.idx) == gid {
                        return Some((
                            of.file_id,
                            od.span_start,
                            od.span_len,
                            od.parent_overlay.unwrap_or(u32::MAX),
                        ));
                    }
                }
            }
            return None;
        }
        let shard = self.cache.get_shard(gid.crate_id)?;
        let view = shard.view();
        let d = view.defs().get(gid.local_def as usize)?;
        Some((d.file_id, d.span_start, d.span_len, d.parent_def))
    }

    fn all_defs_share_macro_call_span(
        &self,
        defs: &[GlobalDefId],
        crate_id: u16,
        file_id: u16,
        byte_offset: u32,
        overlay: Option<&DirtyOverlay>,
    ) -> bool {
        let Some(first) = defs.first().copied() else {
            return false;
        };
        let Some(fi) = self.resolver.def_info(first, overlay) else {
            return false;
        };
        let Some((f_file, f_start, f_len, _)) = self.def_file_and_span(first, overlay) else {
            return false;
        };
        if first.crate_id != crate_id
            || f_file != file_id
            || f_len == 0
            || byte_offset < f_start
            || byte_offset >= f_start.saturating_add(f_len)
        {
            return false;
        }
        defs[1..].iter().all(|&d| {
            d.crate_id == crate_id
                && self
                    .def_file_and_span(d, overlay)
                    .is_some_and(|(df, ds, dl, _)| df == file_id && ds == f_start && dl == f_len)
                && self.resolver.def_info(d, overlay).is_some_and(|di| {
                    crate::sig::strip_raw_ident(&di.name) == crate::sig::strip_raw_ident(&fi.name)
                })
        })
    }

    /// Find sibling definitions expanded from the exact same macro call span (e.g. `m!(func)`
    /// expanding to both `pub fn func()` and `mod module { pub fn func() }`).
    fn collect_same_macro_span_sibling_defs(
        &self,
        crate_id: u16,
        file_id: u16,
        byte_offset: u32,
        target_id: GlobalDefId,
        overlay: Option<&DirtyOverlay>,
    ) -> Vec<GlobalDefId> {
        let mut siblings = Vec::new();
        if target_id.crate_id != crate_id {
            return siblings;
        }
        let Some(ti) = self.resolver.def_info(target_id, overlay) else {
            return siblings;
        };
        let Some((t_file, t_start, t_len, t_parent)) = self.def_file_and_span(target_id, overlay)
        else {
            return siblings;
        };
        if t_file != file_id
            || t_len == 0
            || byte_offset < t_start
            || byte_offset >= t_start.saturating_add(t_len)
        {
            return siblings;
        }
        let target_name = crate::sig::strip_raw_ident(&ti.name);
        if let Some(shard) = self.cache.get_shard(crate_id) {
            let view = shard.view();
            for (idx, d) in view.defs().iter().enumerate() {
                let ldef = idx as u32;
                if ldef == target_id.local_def {
                    continue;
                }
                if d.file_id == file_id
                    && d.span_start == t_start
                    && d.span_len == t_len
                    && rsym_store::unpack_kind(d.kind_flags) == ti.kind
                    && crate::sig::strip_raw_ident(view.str_at(d.name_off)) == target_name
                    && d.parent_def != t_parent
                {
                    let (cfg_id, _) = view.def_sig(d);
                    if self.world.is_cfg_active(crate_id, cfg_id) {
                        siblings.push(GlobalDefId {
                            crate_id,
                            local_def: ldef,
                        });
                    }
                }
            }
        }
        siblings
    }

    /// When a workspace source file is compiled into multiple Cargo crate targets (for example
    /// `tests/support/mod.rs` or `tests/common/mod.rs` included via `mod support;` across several
    /// integration test binaries), `locate_file` picks a single crate. Discover all sibling crate
    /// `GlobalDefId`s at the exact same `(file, span, kind, name)` so references across every
    /// sibling target are included with zero overhead for single-crate files.
    fn collect_shared_file_crate_sibling_defs(
        &self,
        target_id: GlobalDefId,
        target_def: &ResolvedDef,
        overlay: Option<&DirtyOverlay>,
        out: &mut Vec<GlobalDefId>,
    ) {
        let Some(ti) = self.resolver.def_info(target_id, overlay) else {
            return;
        };
        let Some((_, t_start, t_len, _)) = self.def_file_and_span(target_id, overlay) else {
            return;
        };
        let target_path_str = target_def.location.file.as_str();
        let target_path = Path::new(target_path_str);
        let target_file_name = target_path.file_name();
        let ws_root = self.world.workspace_root();
        let mut sibling_crates: Vec<(u16, &str)> = Vec::new();
        for wf in self.world.ws_files() {
            if wf.crate_id == target_id.crate_id {
                continue;
            }
            let stored = self.world.str_at(wf.path_off);
            let same_file = stored == target_path_str || {
                let sp = Path::new(stored);
                sp.file_name() == target_file_name
                    && (sp == target_path
                        || (!ws_root.is_empty()
                            && sp.is_relative()
                            && Path::new(ws_root).join(sp) == target_path))
            };
            if same_file && !sibling_crates.iter().any(|(c, _)| *c == wf.crate_id) {
                sibling_crates.push((wf.crate_id, stored));
            }
        }
        if sibling_crates.is_empty() {
            return;
        }
        let target_name = crate::sig::strip_raw_ident(&ti.name);
        for (sib_cid, stored) in sibling_crates {
            let Some(shard) = self.cache.get_shard(sib_cid) else {
                continue;
            };
            let view = shard.view();
            let Some(sib_fid) = view.files().iter().enumerate().find_map(|(fid, sf)| {
                let sfp = view.str_at(sf.path_off);
                (sfp == stored || sfp == target_path_str).then_some(fid as u16)
            }) else {
                continue;
            };
            for (idx, d) in view.defs().iter().enumerate() {
                if d.file_id == sib_fid
                    && d.span_start == t_start
                    && d.span_len == t_len
                    && rsym_store::unpack_kind(d.kind_flags) == ti.kind
                    && crate::sig::strip_raw_ident(view.str_at(d.name_off)) == target_name
                {
                    let (cfg_id, _) = view.def_sig(d);
                    if self.world.is_cfg_active(sib_cid, cfg_id) {
                        let gid = GlobalDefId {
                            crate_id: sib_cid,
                            local_def: idx as u32,
                        };
                        if !out.contains(&gid) {
                            out.push(gid);
                        }
                    }
                }
            }
        }
    }

    /// Fallback cursor-target resolution for UFCS associated item paths (`<()>::CONST`,
    /// `<()>::function`, `<() as Trait>::TypeAlias`) when standard cursor resolution does not
    /// uniquely identify the concrete impl or trait item.
    fn try_resolve_ufcs_cursor_target(
        &self,
        tree: &SyntaxTree,
        pos: (u16, u16, &str, u32),
        overlay: Option<&DirtyOverlay>,
        loc_cache: &mut EphemeralLineCache,
    ) -> Option<(GlobalDefId, ResolvedDef)> {
        let (crate_id, file_id, src, byte_offset) = pos;
        let tid = tree.find_token_at(byte_offset)?;
        let tok = tree.tokens[tid as usize];
        if tok.kind != rsym_parser::SyntaxKind::IDENT {
            return None;
        }
        let ident = crate::sig::strip_raw_ident(tree.raw_tok_text(src, tid));
        let qual = extract_qualifier_before(src, tok.byte_start as usize)?;
        if !qual.ufcs_proj_tail.is_empty() {
            return None;
        }
        let raw_self = qual.ufcs_self_raw?;
        let norm_self: String = raw_self.chars().filter(|c| !c.is_whitespace()).collect();
        if norm_self.is_empty() {
            return None;
        }
        let (from_mod, inline_path, enclosing_item) = self
            .scope_context_at(crate_id, file_id, tok.byte_start, overlay)
            .unwrap_or((crate::module_tree::MOD_ROOT, Vec::new(), None));

        // 1. `<SelfTy as Trait>::Item`
        if let Some((trait_segs, trait_is_global)) = qual.ufcs_trait {
            let resolved_traits = self.resolver.resolve_path_with_overlay(
                crate_id,
                from_mod,
                &inline_path,
                enclosing_item,
                &trait_segs,
                trait_is_global,
                0,
                overlay,
            );
            for td in resolved_traits {
                let concrete_tr = self.resolver.unwrap_type_alias_with_overlay(td, 0, overlay);
                if self.resolver.def_kind(concrete_tr, overlay) != Some(DefKind::Trait) {
                    continue;
                }
                for kind in [DefKind::TypeAlias, DefKind::Const, DefKind::Fn] {
                    if let Some(tr_item) =
                        self.find_child_def_by_name(concrete_tr, kind, ident, overlay)
                    {
                        // Associated types always unify at the trait declaration; for const/fn,
                        // prefer matching concrete `impl Trait for SelfTy` if found.
                        if kind != DefKind::TypeAlias
                            && let Some(imp_item) = self.find_matching_raw_self_impl_item(
                                crate_id,
                                &norm_self,
                                Some(concrete_tr),
                                ident,
                                overlay,
                            )
                            && let Some(rd) = self.format_resolved_def(imp_item, overlay, loc_cache)
                        {
                            return Some((imp_item, rd));
                        }
                        if let Some(rd) = self.format_resolved_def(tr_item, overlay, loc_cache) {
                            return Some((tr_item, rd));
                        }
                    }
                }
            }
            return None;
        }

        // 2. `<SelfTy>::Item` (e.g. `<()>::CONST`, `<()>::function`)
        let imp_item =
            self.find_matching_raw_self_impl_item(crate_id, &norm_self, None, ident, overlay)?;
        let rd = self.format_resolved_def(imp_item, overlay, loc_cache)?;
        Some((imp_item, rd))
    }

    fn find_matching_raw_self_impl_item(
        &self,
        crate_id: u16,
        norm_self: &str,
        required_trait: Option<GlobalDefId>,
        ident: &str,
        overlay: Option<&DirtyOverlay>,
    ) -> Option<GlobalDefId> {
        let mut cand_impls: Vec<GlobalDefId> = Vec::new();
        if let Some(ov) = overlay {
            for of in ov.all_files() {
                if of.crate_id == crate_id || self.world.crate_reaches(of.crate_id, crate_id) {
                    for imp in &of.impls {
                        cand_impls.push(of.global_def_id(imp.overlay_def_idx));
                    }
                }
            }
        }
        if let Some(shard) = self.cache.get_shard(crate_id) {
            let view = shard.view();
            for (idx, d) in view.defs().iter().enumerate() {
                if rsym_store::unpack_kind(d.kind_flags) == DefKind::Impl {
                    let (cfg_id, _) = view.def_sig(d);
                    if self.world.is_cfg_active(crate_id, cfg_id) {
                        cand_impls.push(GlobalDefId {
                            crate_id,
                            local_def: idx as u32,
                        });
                    }
                }
            }
        }
        for imp_gid in cand_impls {
            let Some(iinfo) = self.resolver.def_info(imp_gid, overlay) else {
                continue;
            };
            let hdr = crate::sig::parse_impl_header(&iinfo.signature);
            let impl_self_raw = if hdr.self_type_head.is_empty() {
                &hdr.self_type_display
            } else {
                &hdr.self_type_head
            };
            let norm_impl: String = impl_self_raw
                .chars()
                .filter(|c| !c.is_whitespace())
                .collect();
            if norm_impl != norm_self {
                continue;
            }
            if let Some(req_tr) = required_trait {
                let tr_match = self.resolver.def_info(req_tr, overlay).is_some_and(|ti| {
                    hdr.trait_head.as_deref() == Some(crate::sig::strip_raw_ident(&ti.name))
                });
                if !tr_match {
                    continue;
                }
            }
            for kind in [DefKind::Const, DefKind::Fn, DefKind::TypeAlias] {
                if let Some(child) = self.find_child_def_by_name(imp_gid, kind, ident, overlay) {
                    return Some(child);
                }
            }
        }
        None
    }

    /// Resolve a 1-based `(line, col)` cursor position to a semantic definition while preserving
    /// `ResolutionConfidence` (`Exact`, `Inferred`, `Ambiguous`, `Fallback`), sorted disambiguation
    /// candidates, and incompleteness tags (e.g. `receiver_type_unresolved`), without executing a
    /// reference search.
    pub fn resolve_position_target(
        &self,
        file: &Path,
        line: u32,
        col: u32,
    ) -> io::Result<PositionTargetResolution> {
        let (crate_id, file_id, resolved_path) = self.locate_file(file)?;
        let src = fs::read_to_string(&resolved_path)?;
        let line_idx = LineIndex::new(&src);
        let byte_offset = line_idx.offset(line, col).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("invalid position {line}:{col}"),
            )
        })?;
        let tree =
            self.resolver
                .build_syntax_tree_for_offset(crate_id, file_id, &src, byte_offset, None);
        let analysis = analyze_cursor_in_tree(&tree, &src, byte_offset);

        // Local variables and generic type parameters have no `GlobalDefId` and must never
        // fall back to an unrelated global definition by name.
        let eligible_for_local = analysis.target.is_none()
            || matches!(
                analysis.target,
                Some(CursorTarget::Path { ref segments, is_global: false }) if segments.len() == 1
            );
        let fallback_cfg = rsym_cfg::CfgOptions::host_fallback();
        let cfg_eval =
            |expr: &str| self.is_cfg_expr_active_for_crate(crate_id, expr, &fallback_cfg);
        if eligible_for_local
            && (resolve_local_in_tree_with_cfg(&tree, &src, byte_offset, None, Some(&cfg_eval))
                .is_some()
                || resolve_generic_type_param_in_tree(&tree, &src, byte_offset).is_some())
        {
            return Ok(PositionTargetResolution {
                target: None,
                confidence: None,
                candidates: Vec::new(),
                incomplete: Vec::new(),
            });
        }

        // Lexically scoped nested `fn` declarations inside function bodies take precedence over
        // same-named global items (unified with `refs` / `prepareCallHierarchy` / `goto_def` / `hover`).
        match lookup_nested_fn_at_cursor(
            &tree,
            &src,
            byte_offset,
            crate_id,
            self.world.crate_name(crate_id),
            &resolved_path,
        ) {
            NestedFnLookup::Unique(nested_def) => {
                return Ok(PositionTargetResolution {
                    target: Some(nested_def),
                    confidence: Some(ResolutionConfidence::Exact),
                    candidates: Vec::new(),
                    incomplete: Vec::new(),
                });
            }
            NestedFnLookup::Ambiguous(candidates) => {
                return Ok(PositionTargetResolution {
                    target: None,
                    confidence: Some(ResolutionConfidence::Ambiguous),
                    candidates,
                    incomplete: Vec::new(),
                });
            }
            NestedFnLookup::NotFound => {}
        }

        let mut loc_cache = EphemeralLineCache::default();
        match self.resolve_refs_cursor_target(
            &tree,
            (crate_id, file_id, &src, byte_offset),
            &analysis,
            None,
            &mut loc_cache,
        ) {
            RefsCursorOutcome::Resolved {
                target_def,
                confidence,
                ..
            } => Ok(PositionTargetResolution {
                target: Some(target_def),
                confidence: Some(confidence),
                candidates: Vec::new(),
                incomplete: Vec::new(),
            }),
            RefsCursorOutcome::Unresolved(rep) => Ok(PositionTargetResolution {
                target: None,
                confidence: rep.confidence,
                candidates: rep.candidates,
                incomplete: rep.incomplete,
            }),
        }
    }

    /// Find all semantic workspace references for a `GlobalDefId` with optional snippet elision.
    pub fn find_refs_for_def_opts(
        &self,
        target_id: GlobalDefId,
        limit: usize,
        include_snippets: bool,
    ) -> io::Result<RefsReport> {
        self.find_refs_for_def_opts_explain(target_id, limit, include_snippets, false)
    }

    /// Find all semantic workspace references for a `GlobalDefId` with optional snippet elision
    /// and structured [`SearchEvidence`] collection (`explain = true`).
    pub fn find_refs_for_def_opts_explain(
        &self,
        target_id: GlobalDefId,
        limit: usize,
        include_snippets: bool,
        explain: bool,
    ) -> io::Result<RefsReport> {
        let mut loc_cache = EphemeralLineCache::default();
        self.find_refs_for_def_with_overlay_cancel_explain(
            target_id,
            None,
            limit,
            None,
            include_snippets,
            explain,
            &mut loc_cache,
        )
    }

    /// Find all semantic workspace references for a `GlobalDefId`, honoring live dirty overlays
    /// and cooperative cancellation.
    pub(crate) fn find_refs_for_def_with_overlay_cancel(
        &self,
        target_id: GlobalDefId,
        overlay: Option<&DirtyOverlay>,
        limit: usize,
        cancel: Option<&AtomicBool>,
        include_snippets: bool,
        loc_cache: &mut EphemeralLineCache,
    ) -> io::Result<RefsReport> {
        self.find_refs_for_def_with_overlay_cancel_explain(
            target_id,
            overlay,
            limit,
            cancel,
            include_snippets,
            false,
            loc_cache,
        )
    }

    /// Find semantic workspace references for a `GlobalDefId` under an explicit wall-time
    /// deadline and optional candidate-body cap (used by budgeted `compute_semantic_diff`).
    /// Runs with `explain: true` so empty-hit defs still trigger attribute/format-string and
    /// target-intrinsic blocker auditing instead of reporting unknown coverage as numeric zero.
    pub(crate) fn find_refs_for_def_with_budget(
        &self,
        target_id: GlobalDefId,
        limit: usize,
        include_snippets: bool,
        deadline: Option<std::time::Instant>,
        max_candidates: Option<usize>,
        loc_cache: &mut EphemeralLineCache,
    ) -> io::Result<RefsReport> {
        self.find_refs_for_def_with_overlay_cancel_explain_budget(
            target_id,
            None,
            limit,
            None,
            include_snippets,
            true,
            deadline,
            max_candidates,
            loc_cache,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn find_refs_for_def_with_overlay_cancel_explain(
        &self,
        target_id: GlobalDefId,
        overlay: Option<&DirtyOverlay>,
        limit: usize,
        cancel: Option<&AtomicBool>,
        include_snippets: bool,
        explain: bool,
        loc_cache: &mut EphemeralLineCache,
    ) -> io::Result<RefsReport> {
        self.find_refs_for_def_with_overlay_cancel_explain_budget(
            target_id,
            overlay,
            limit,
            cancel,
            include_snippets,
            explain,
            None,
            None,
            loc_cache,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn find_refs_for_def_with_overlay_cancel_explain_budget(
        &self,
        target_id: GlobalDefId,
        overlay: Option<&DirtyOverlay>,
        limit: usize,
        cancel: Option<&AtomicBool>,
        include_snippets: bool,
        explain: bool,
        deadline: Option<std::time::Instant>,
        max_candidates: Option<usize>,
        loc_cache: &mut EphemeralLineCache,
    ) -> io::Result<RefsReport> {
        let Some(target_def) = self.format_resolved_def(target_id, overlay, loc_cache) else {
            return Ok(RefsReport {
                target: None,
                confidence: None,
                candidates: Vec::new(),
                candidates_pruned: 0,
                fns_parsed: 0,
                hits: Vec::new(),
                truncated: false,
                incomplete: Vec::new(),
                evidence: None,
            });
        };
        let meta = self.extract_ref_meta(Some(target_id), &target_def.name, overlay);
        let (candidates, s1_stats) = self.run_stage1_prune_with_stats(&meta);
        let candidates_pruned = candidates.len();
        let (fns_parsed, hits, truncated, incomplete, mut evidence) = self
            .run_stage2_verify_with_evidence(
                stage2::Stage2VerifyReq {
                    meta: &meta,
                    target_id: Some(target_id),
                    target_def: Some(&target_def),
                    candidates: &candidates,
                    limit,
                    overlay,
                    cancel,
                    include_snippets,
                    deadline,
                    max_candidates,
                },
                s1_stats,
                explain,
                loc_cache,
            );
        if let Some(ref mut ev) = evidence {
            for b in self.collect_target_audit_blockers(target_id, overlay, loc_cache) {
                push_unique_blocker(&mut ev.audit_blockers, &b);
            }
        }
        Ok(RefsReport {
            target: Some(target_def),
            confidence: Some(ResolutionConfidence::Exact),
            candidates: Vec::new(),
            candidates_pruned,
            fns_parsed,
            hits,
            truncated,
            incomplete,
            evidence,
        })
    }
}

fn push_unique_blocker(blockers: &mut Vec<String>, code: &str) {
    if !blockers.iter().any(|existing| existing == code) {
        blockers.push(code.to_owned());
    }
}

fn is_implicit_dispatch_trait_name(name: &str) -> bool {
    matches!(
        strip_raw_ident(name),
        "Drop"
            | "From"
            | "Into"
            | "TryFrom"
            | "TryInto"
            | "Deref"
            | "DerefMut"
            | "Index"
            | "IndexMut"
            | "Iterator"
            | "IntoIterator"
            | "Future"
            | "IntoFuture"
            | "Fn"
            | "FnMut"
            | "FnOnce"
            | "Display"
            | "Debug"
            | "LowerHex"
            | "UpperHex"
            | "Octal"
            | "Binary"
            | "Pointer"
            | "LowerExp"
            | "UpperExp"
            | "Default"
            | "Clone"
            | "Copy"
            | "PartialEq"
            | "Eq"
            | "PartialOrd"
            | "Ord"
            | "Hash"
            | "Add"
            | "Sub"
            | "Mul"
            | "Div"
            | "Rem"
            | "Neg"
            | "Not"
            | "BitAnd"
            | "BitOr"
            | "BitXor"
            | "Shl"
            | "Shr"
            | "AddAssign"
            | "SubAssign"
            | "MulAssign"
            | "DivAssign"
            | "RemAssign"
            | "BitAndAssign"
            | "BitOrAssign"
            | "BitXorAssign"
            | "ShlAssign"
            | "ShrAssign"
            | "Try"
            | "FromResidual"
            | "Termination"
            | "Error"
            | "AsRef"
            | "AsMut"
            | "Borrow"
            | "BorrowMut"
            | "ToOwned"
            | "ToString"
            | "FromStr"
            | "Send"
            | "Sync"
            | "Unpin"
            | "Sized"
            | "CoerceUnsized"
            | "DispatchFromDyn"
            | "Receiver"
            | "Serialize"
            | "Deserialize"
    )
}

/// Scan preceding outer attributes directly above `span_start` using the full Rust lexer
/// (`rsym_parser::LexedStr`), accurately handling arbitrary nested `/* ... /* ... */ ... */`
/// block comments (including URLs like `https://example.org` inside block comments), raw/byte
/// strings, char literals, whitespace/comments between `#` and `[`, and arbitrarily long
/// comment/doc blocks with zero line-cap heuristics.
///
/// Returns `(compact_attrs, unverified)` where `unverified = true` whenever preceding trivia or
/// tokens contain a lexer error (e.g., an unclosed block comment), unmatched brackets, or a
/// non-boundary token (e.g., an unclosed multi-line attribute `#[test\nfn foo() {}`) — enforcing
/// fail-closed auditing.
fn extract_preceding_attrs_compact(
    src: &str,
    span_start: u32,
    allow_comma_boundary: bool,
) -> (String, bool) {
    use rsym_parser::{Edition, LexedStr, SyntaxKind};

    let mut end = (span_start as usize).min(src.len());
    while end > 0 && !src.is_char_boundary(end) {
        end -= 1;
    }
    let prefix = &src[..end];
    if prefix.is_empty() {
        return (String::new(), false);
    }

    let lexed = LexedStr::new(Edition::Edition2024, prefix);
    let mut i = lexed.len();
    let mut attr_ranges: Vec<(usize, usize)> = Vec::new();
    let mut unverified = false;

    let is_trivia_or_eof = |k: SyntaxKind| {
        k.is_trivia() || matches!(k, SyntaxKind::OUTER_DOC_COMMENT | SyntaxKind::EOF)
    };

    loop {
        while i > 0 && is_trivia_or_eof(lexed.kind(i - 1)) {
            i -= 1;
            if lexed.error(i).is_some() {
                unverified = true;
                break;
            }
        }
        if unverified || i == 0 {
            break;
        }

        let end_idx = i - 1;
        let kind = lexed.kind(end_idx);
        if lexed.error(end_idx).is_some() {
            unverified = true;
            break;
        }

        if kind == SyntaxKind::R_BRACK {
            let mut depth = 1usize;
            let mut j = end_idx;
            while j > 0 && depth > 0 {
                j -= 1;
                if lexed.error(j).is_some() {
                    unverified = true;
                    break;
                }
                match lexed.kind(j) {
                    SyntaxKind::R_BRACK => depth += 1,
                    SyntaxKind::L_BRACK => depth -= 1,
                    _ => {}
                }
            }
            if unverified || depth != 0 {
                unverified = true;
                break;
            }
            let mut k = j;
            while k > 0 && is_trivia_or_eof(lexed.kind(k - 1)) {
                k -= 1;
                if lexed.error(k).is_some() {
                    unverified = true;
                    break;
                }
            }
            if unverified || k == 0 {
                unverified = true;
                break;
            }
            let prev_tok = k - 1;
            match lexed.kind(prev_tok) {
                SyntaxKind::POUND => {
                    attr_ranges.push((prev_tok, end_idx));
                    i = prev_tok;
                    continue;
                }
                SyntaxKind::BANG => {
                    let mut m = prev_tok;
                    while m > 0 && is_trivia_or_eof(lexed.kind(m - 1)) {
                        m -= 1;
                        if lexed.error(m).is_some() {
                            unverified = true;
                            break;
                        }
                    }
                    if !unverified && m > 0 && lexed.kind(m - 1) == SyntaxKind::POUND {
                        // Inner attribute `#![...]` belonging to enclosing item/file: clean boundary.
                        break;
                    }
                    unverified = true;
                    break;
                }
                _ => {
                    unverified = true;
                    break;
                }
            }
        }

        let is_clean_boundary = matches!(
            kind,
            SyntaxKind::R_CURLY
                | SyntaxKind::L_CURLY
                | SyntaxKind::SEMICOLON
                | SyntaxKind::INNER_DOC_COMMENT
        ) || (allow_comma_boundary && kind == SyntaxKind::COMMA);
        if is_clean_boundary {
            break;
        }
        unverified = true;
        break;
    }

    if attr_ranges.is_empty() {
        return (String::new(), unverified);
    }
    attr_ranges.reverse();
    let mut compact = String::new();
    for (start_idx, end_idx) in attr_ranges {
        for idx in start_idx..=end_idx {
            let k = lexed.kind(idx);
            if is_trivia_or_eof(k) || k == SyntaxKind::INNER_DOC_COMMENT {
                continue;
            }
            let txt = lexed.text(idx);
            if matches!(
                k,
                SyntaxKind::STRING | SyntaxKind::BYTE_STRING | SyntaxKind::C_STRING
            ) {
                compact.push_str(txt);
            } else {
                for ch in txt.chars() {
                    for lc in ch.to_lowercase() {
                        compact.push(lc);
                    }
                }
            }
        }
    }
    (compact, unverified)
}

/// Returns `true` if `compact` contains a `cfg_attr(<cond>, ...)` mentioning any attribute
/// token in `names` (handling `#[cfg_attr(all(), test)]`, `#[cfg_attr(feat, no_mangle)]`, etc.).
fn cfg_attr_contains_any_ident(compact: &str, names: &[&str]) -> bool {
    let mut pos = 0usize;
    while let Some(rel) = compact[pos..].find("cfg_attr(") {
        let start = pos + rel + "cfg_attr(".len();
        let bytes = compact.as_bytes();
        let mut depth = 1usize;
        let mut i = start;
        while i < bytes.len() && depth > 0 {
            match bytes[i] {
                b'(' => depth += 1,
                b')' => depth -= 1,
                _ => {}
            }
            i += 1;
        }
        let body = &compact[start..i.saturating_sub(1)];
        for &name in names {
            let mut p = 0usize;
            while let Some(r) = body[p..].find(name) {
                let idx = p + r;
                let end = idx + name.len();
                let prev = idx
                    .checked_sub(1)
                    .and_then(|k| body.as_bytes().get(k))
                    .copied();
                let next = body.as_bytes().get(end).copied();
                let prev_ok = matches!(prev, Some(b',' | b':' | b'('));
                let next_ok = next.is_none() || matches!(next, Some(b')' | b',' | b'(' | b'='));
                if prev_ok && next_ok {
                    return true;
                }
                p = end;
            }
        }
        pos = i;
    }
    false
}

fn preceding_attrs_indicate_entry_point(src: &str, span_start: u32) -> (bool, bool) {
    let (compact, unverified) = extract_preceding_attrs_compact(src, span_start, false);
    if compact.is_empty() {
        return (false, unverified);
    }
    for needle in [
        "#[test]",
        "::test]",
        "::test(",
        "#[bench]",
        "::bench]",
        "#[rstest",
        "#[test_case",
        "#[no_mangle]",
        "unsafe(no_mangle)",
        "export_name",
        "#[used",
        "global_allocator",
        "panic_handler",
        "#[lang",
        "#[proc_macro",
        "#[ctor",
        "#[dtor",
        "wasm_bindgen",
        "pyfunction",
        "pymethods",
        "#[napi",
        "::main]",
        "::main(",
        "link_section",
    ] {
        if compact.contains(needle) {
            return (true, unverified);
        }
    }
    let matched = cfg_attr_contains_any_ident(
        &compact,
        &[
            "test",
            "bench",
            "rstest",
            "test_case",
            "no_mangle",
            "export_name",
            "used",
            "global_allocator",
            "panic_handler",
            "lang",
            "proc_macro",
            "ctor",
            "dtor",
            "wasm_bindgen",
            "pyfunction",
            "pymethods",
            "napi",
            "main",
            "link_section",
        ],
    );
    (matched, unverified)
}

fn preceding_attrs_indicate_implicit_variant(src: &str, span_start: u32) -> (bool, bool) {
    let (compact, unverified) = extract_preceding_attrs_compact(src, span_start, true);
    if compact.is_empty() {
        return (false, unverified);
    }
    for needle in ["#[default]", "::default]", "#[serde("] {
        if compact.contains(needle) {
            return (true, unverified);
        }
    }
    (
        cfg_attr_contains_any_ident(&compact, &["default", "serde"]),
        unverified,
    )
}

fn preceding_attrs_indicate_serde_derive(src: &str, span_start: u32) -> (bool, bool) {
    let (compact, unverified) = extract_preceding_attrs_compact(src, span_start, false);
    if compact.is_empty() {
        return (false, unverified);
    }
    if compact.contains("#[serde(") || cfg_attr_contains_any_ident(&compact, &["serde"]) {
        return (true, unverified);
    }
    // Check `#[derive(... Serialize / Deserialize ...)]` or `#[cfg_attr(..., derive(...))]`.
    let mut pos = 0usize;
    while let Some(rel) = compact[pos..].find("derive(") {
        let start = pos + rel + "derive(".len();
        let bytes = compact.as_bytes();
        let mut depth = 1usize;
        let mut i = start;
        while i < bytes.len() && depth > 0 {
            match bytes[i] {
                b'(' => depth += 1,
                b')' => depth -= 1,
                _ => {}
            }
            i += 1;
        }
        let body = &compact[start..i.saturating_sub(1)];
        for trait_name in ["serialize", "deserialize"] {
            let mut p = 0usize;
            while let Some(r) = body[p..].find(trait_name) {
                let idx = p + r;
                let end = idx + trait_name.len();
                let prev = idx
                    .checked_sub(1)
                    .and_then(|k| body.as_bytes().get(k))
                    .copied();
                let next = body.as_bytes().get(end).copied();
                let prev_ok = prev.is_none() || matches!(prev, Some(b',' | b':'));
                let next_ok = next.is_none() || matches!(next, Some(b',' | b')'));
                if prev_ok && next_ok {
                    return (true, unverified);
                }
                p = end;
            }
        }
        pos = i;
    }
    (false, unverified)
}

fn sig_has_extern_abi(sig: &str) -> bool {
    let bytes = sig.as_bytes();
    let needle = b"extern";
    let is_ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b >= 0x80;
    let mut i = 0usize;
    while i + needle.len() <= bytes.len() {
        if &bytes[i..i + needle.len()] == needle {
            let prev_ok = i == 0 || !is_ident(bytes[i - 1]);
            let end = i + needle.len();
            let next_ok = end == bytes.len() || !is_ident(bytes[end]);
            if prev_ok && next_ok {
                return true;
            }
            i = end;
        } else {
            i += 1;
        }
    }
    false
}

impl NavEngine {
    /// Collect conservative engine-level audit blockers for a target definition so
    /// `rsym refs --explain` NEVER certifies implicit Rust dispatch targets, trait impl members,
    /// compiler/FFI entry points (`fn main`, `#[test]`, `#[no_mangle]`, `extern "C"`), or
    /// unsupported audit kinds (`impl`, `mod`, macros) as `safe_to_assume_unused: true`.
    fn collect_target_audit_blockers(
        &self,
        gid: GlobalDefId,
        overlay: Option<&DirtyOverlay>,
        loc_cache: &mut EphemeralLineCache,
    ) -> Vec<String> {
        let mut blockers = Vec::new();
        let Some(info) = self.resolver.def_info(gid, overlay) else {
            push_unique_blocker(&mut blockers, "target_metadata_unavailable");
            return blockers;
        };
        match info.kind {
            DefKind::Impl | DefKind::Module => {
                push_unique_blocker(&mut blockers, "unsupported_audit_kind");
            }
            DefKind::MacroRules | DefKind::MacroDef => {
                push_unique_blocker(&mut blockers, "macro_audit_incomplete");
            }
            DefKind::Trait if is_implicit_dispatch_trait_name(&info.name) => {
                push_unique_blocker(&mut blockers, "implicit_dispatch_trait");
            }
            _ => {}
        }

        let mut parent_is_impl_or_trait = false;
        if let Some(pid) = info.parent_def
            && let Some(pinfo) = self.resolver.def_info(pid, overlay)
        {
            match pinfo.kind {
                DefKind::Impl => {
                    parent_is_impl_or_trait = true;
                    let hdr = parse_impl_header(&pinfo.signature);
                    if hdr.trait_display.is_some() {
                        push_unique_blocker(&mut blockers, "trait_impl_member");
                    }
                }
                DefKind::Trait => {
                    parent_is_impl_or_trait = true;
                    if is_implicit_dispatch_trait_name(&pinfo.name) {
                        push_unique_blocker(&mut blockers, "implicit_dispatch_trait");
                    }
                }
                _ => {}
            }
        }

        if info.kind == DefKind::Fn {
            if !parent_is_impl_or_trait && strip_raw_ident(&info.name) == "main" {
                push_unique_blocker(&mut blockers, "entry_point_target");
            }
            if sig_has_extern_abi(&info.signature) {
                push_unique_blocker(&mut blockers, "ffi_or_abi_entry_point");
            }
        }

        if matches!(
            info.kind,
            DefKind::Fn | DefKind::Static | DefKind::Const | DefKind::Variant
        ) && let Some((file_id, span_start, _, _)) = self.def_file_and_span(gid, overlay)
        {
            let check_src = |src: &str, blockers: &mut Vec<String>| {
                if info.kind == DefKind::Variant {
                    let (matched, unverified) =
                        preceding_attrs_indicate_implicit_variant(src, span_start);
                    if matched {
                        push_unique_blocker(blockers, "implicit_derive_variant");
                    } else if unverified {
                        push_unique_blocker(blockers, "preceding_attrs_unverified");
                    }
                } else {
                    let (matched, unverified) =
                        preceding_attrs_indicate_entry_point(src, span_start);
                    if matched {
                        push_unique_blocker(blockers, "compiler_or_ffi_entry_point");
                    } else if unverified {
                        push_unique_blocker(blockers, "preceding_attrs_unverified");
                    }
                }
            };
            if let Some(ov) = overlay
                && let Some(of) = ov.get(gid.crate_id, file_id)
            {
                check_src(&of.src, &mut blockers);
            } else if let Some(shard) = self.cache.get_shard(gid.crate_id) {
                let fpath = shard.view().file_path(file_id).to_owned();
                if let Some((src, _)) = loc_cache.get_or_load(&fpath) {
                    check_src(src, &mut blockers);
                }
            }
        }

        // Fields and enum variants belonging to a `#[derive(Serialize / Deserialize)]` container
        // participate in generated Serde wire codecs even when never referenced directly by Rust
        // code (`Response::SetConfig`, `ExpandMacroExtended::span_data_table`, etc.).
        if matches!(info.kind, DefKind::Field | DefKind::Variant) {
            let mut container_opt = info.parent_def;
            if let Some(pid) = container_opt
                && let Some(pinfo) = self.resolver.def_info(pid, overlay)
                && pinfo.kind == DefKind::Variant
            {
                container_opt = pinfo.parent_def;
            }
            if let Some(cid_def) = container_opt
                && let Some((c_fid, c_span_start, _, _)) = self.def_file_and_span(cid_def, overlay)
            {
                let (has_serde, unverified) = if let Some(ov) = overlay
                    && let Some(of) = ov.get(cid_def.crate_id, c_fid)
                {
                    preceding_attrs_indicate_serde_derive(&of.src, c_span_start)
                } else if let Some(shard) = self.cache.get_shard(cid_def.crate_id) {
                    let fpath = shard.view().file_path(c_fid).to_owned();
                    loc_cache
                        .get_or_load(&fpath)
                        .map_or((false, false), |(src, _)| {
                            preceding_attrs_indicate_serde_derive(src, c_span_start)
                        })
                } else {
                    (false, false)
                };
                if has_serde {
                    push_unique_blocker(&mut blockers, "serde_derived_member");
                } else if unverified {
                    push_unique_blocker(&mut blockers, "preceding_attrs_unverified");
                }
            }
        }

        blockers
    }

    /// Return verified `use ... as Alias` local alias names bound to `target_id` across reachable
    /// workspace crates so cross-file rename preserves alias usages cleanly while still failing
    /// closed on unverified span mismatches.
    pub(crate) fn target_import_alias_names(
        &self,
        target_id: GlobalDefId,
        ident: &str,
        overlay: Option<&DirtyOverlay>,
    ) -> FxHashSet<String> {
        let meta = self.extract_ref_meta(Some(target_id), ident, overlay);
        meta.aliases
            .into_iter()
            .map(|a| crate::sig::strip_raw_ident(&a.name).to_owned())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use rsym_index::{IndexOptions, index_workspace};

    static REFS_TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TestWs {
        root: PathBuf,
        engine: NavEngine,
    }

    impl Drop for TestWs {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    fn build_ws(tag: &str, files: &[(&str, &str)]) -> TestWs {
        let id = REFS_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let root =
            std::env::temp_dir().join(format!("rsym_refs_unit_{tag}_{}_{id}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("src")).expect("mkdir src");
        let root = rsym_store::canonicalize_clean(&root);
        fs::write(
            root.join("Cargo.toml"),
            "[package]\nname = \"refs_demo\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
        )
        .expect("write Cargo.toml");
        for (rel, body) in files {
            let p = root.join(rel);
            if let Some(par) = p.parent() {
                fs::create_dir_all(par).expect("mkdir parent");
            }
            fs::write(&p, body).expect("write source");
        }
        let world_path = root.join("world.ridx");
        index_workspace(&IndexOptions {
            manifest_path: root.join("Cargo.toml"),
            world_path: world_path.clone(),
            shards_dir: root.join("shards"),
            include_std: false,
            threads: 2,
            allow_proc_macros: false,
            ..IndexOptions::default()
        })
        .expect("index test workspace");
        let engine = NavEngine::open(&world_path).expect("open NavEngine");
        TestWs { root, engine }
    }

    fn offset_of(src: &str, needle: &str) -> u32 {
        src.find(needle)
            .unwrap_or_else(|| panic!("needle `{needle}` not found")) as u32
    }

    fn hit_lines(rep: &RefsReport) -> Vec<(String, u32)> {
        let mut out: Vec<(String, u32)> = rep
            .hits
            .iter()
            .map(|h| {
                let fname = Path::new(&h.file)
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or(&h.file)
                    .to_owned();
                (fname, h.line)
            })
            .collect();
        out.sort();
        out
    }

    #[test]
    fn assoc_type_precision_eliminates_cross_trait_and_unrelated_type_fps() {
        let lib = r#"
pub struct Error;

pub trait Matcher {
    type Error;
    fn check(&self) -> Result<(), Self::Error>;
}

pub trait OtherTrait {
    type Error;
    fn other(&self) -> Result<(), Self::Error>;
}

pub struct MyMatcher;
impl Matcher for MyMatcher {
    type Error = Error;
    fn check(&self) -> Result<(), Self::Error> { Ok(()) }
}

pub struct MyOther;
impl OtherTrait for MyOther {
    type Error = std::io::Error;
    fn other(&self) -> Result<(), Self::Error> { Ok(()) }
}

pub enum Resettable<T> {
    Error(T),
    Reset,
}

impl<T> Resettable<T> {
    pub fn wrap(v: T) -> Self {
        Self::Error(v)
    }
}

pub fn use_matcher<M: Matcher<Error = Error>>(m: &M) -> Result<(), M::Error> {
    m.check()
}

pub fn use_other<D: OtherTrait>(d: &D) -> Result<(), D::Error> {
    d.other()
}

pub fn unrelated() -> Result<(), std::io::Error> {
    let _e: Error = Error;
    let _r = Resettable::Error(1);
    Ok(())
}
"#;
        let ws = build_ws("assoc_type_fp", &[("src/lib.rs", lib)]);
        let lib_p = ws.root.join("src/lib.rs");
        let off = offset_of(lib, "type Error;") + 5;
        let rep = ws
            .engine
            .find_refs_at_offset(&lib_p, off, None, 0)
            .expect("find_refs");
        assert!(
            rep.incomplete.is_empty(),
            "clean assoc type query should not be marked incomplete: {:?}",
            rep.incomplete
        );
        let snippets: Vec<&str> = rep.hits.iter().map(|h| h.snippet.as_str()).collect();
        // Genuine hits: Self::Error in trait & impl Matcher, trait_impl override, Matcher<Error = Error>, M::Error.
        assert!(
            snippets
                .iter()
                .any(|s| s.contains("fn check(&self) -> Result<(), Self::Error>;")),
            "missing trait Self::Error: {snippets:?}"
        );
        assert!(
            snippets.iter().any(|s| s.contains("type Error = Error;")),
            "missing impl Matcher override: {snippets:?}"
        );
        assert!(
            snippets
                .iter()
                .any(|s| s.contains("Matcher<Error = Error>")),
            "missing assoc type binding & M::Error: {snippets:?}"
        );
        // Must NOT match OtherTrait::Error, D::Error, std::io::Error, bare Error, or Resettable::Error!
        assert!(
            !snippets.iter().any(|s| s.contains("fn other(&self)")),
            "FP on OtherTrait::Error: {snippets:?}"
        );
        assert!(
            !snippets.iter().any(|s| s.contains("D::Error")),
            "FP on cross-trait generic D::Error: {snippets:?}"
        );
        assert!(
            !snippets.iter().any(|s| s.contains("std::io::Error")),
            "FP on std::io::Error: {snippets:?}"
        );
        assert!(
            !snippets
                .iter()
                .any(|s| s.contains("Self::Error(v)") || s.contains("Resettable::Error")),
            "FP on enum variant Error: {snippets:?}"
        );
        assert!(
            !snippets.iter().any(|s| s.contains("let _e: Error")),
            "FP on unrelated struct Error: {snippets:?}"
        );
    }

    #[test]
    fn namespace_visibility_patterns_macros_and_honest_incomplete() {
        let lib = r#"
#[macro_use]
mod macros;
pub mod inner;
mod sub_vis;

pub enum Style {
    Struct,
    Unit,
}

pub const MAGIC: i32 = 7;

pub struct Widget {
    pub secret: i32,
}

impl Widget {
    pub fn make() -> Self {
        Self { secret: 1 }
    }
    pub fn inspect(&self) -> i32 {
        debug_assert!(self.secret > 0);
        self.secret
    }
}

pub fn usize(v: i32) -> usize {
    v as usize
}

#[test]
fn test() {
    test();
}

pub fn use_all(w: Widget) {
    let _m = usize::MAX;
    let _u = usize(1);
    assert_eq!(Widget::make().secret, 1);
    let _i = w.inspect();
    match Style::Struct {
        Struct => {}
        Unit => {}
    }
    match MAGIC {
        MAGIC => {}
        _ => {}
    }
    if let MAGIC = MAGIC {}
    let inner = 42;
    let _x = Some(inner);
}

pub fn generic_holder<T>() {}
pub fn call_generic_struct() {
    struct Struct;
    generic_holder::<Struct>();
}

pub fn unverified_macro_call(w: Widget) {
    assert_eq!(w.inspect(), 1);
    assert_eq!(Widget::make().inspect(), 1);
}

my_item_mac!(GeneratedA);
"#;
        let macros = r#"
macro_rules! my_item_mac {
    ($name:ident) => {
        pub struct $name;
    };
}
"#;
        let inner = r#"
pub struct Item;
pub mod child {
    use super::*;
    pub fn f() -> Item { Item }
}
"#;
        let sub_vis = r#"
pub(super) enum Context {
    Local,
}
pub fn use_ctx() -> Context {
    Context::Local
}
"#;
        let other = r#"
use crate::inner::Item;
use std::task::Context;

pub fn external_ctx(_cx: &mut Context<'_>) -> Item {
    Item
}
"#;
        let ws = build_ws(
            "ns_macros_honesty",
            &[
                ("src/lib.rs", lib),
                ("src/macros.rs", macros),
                ("src/inner.rs", inner),
                ("src/sub_vis.rs", sub_vis),
                ("src/other.rs", other),
            ],
        );
        let lib_p = ws.root.join("src/lib.rs");
        let macros_p = ws.root.join("src/macros.rs");
        let sub_vis_p = ws.root.join("src/sub_vis.rs");

        // 1. `fn usize` must NOT match `usize::MAX` or return type `usize`.
        let usize_off = offset_of(lib, "pub fn usize") + 7;
        let usize_rep = ws
            .engine
            .find_refs_at_offset(&lib_p, usize_off, None, 0)
            .expect("refs usize");
        assert!(
            usize_rep
                .hits
                .iter()
                .all(|h| !h.snippet.contains("usize::MAX")),
            "fn usize falsely matched usize::MAX: {:?}",
            usize_rep.hits
        );
        assert!(
            usize_rep
                .hits
                .iter()
                .any(|h| h.snippet.contains("usize(1)")),
            "fn usize missed real call: {:?}",
            usize_rep.hits
        );
        assert!(usize_rep.incomplete.is_empty());

        // 2. `fn test` must NOT match `#[test]` attribute.
        let test_off = offset_of(lib, "fn test()") + 3;
        let test_rep = ws
            .engine
            .find_refs_at_offset(&lib_p, test_off, None, 0)
            .expect("refs test");
        assert_eq!(
            test_rep.hits.len(),
            1,
            "expected only `test();`, got {:?}",
            test_rep.hits
        );
        assert!(test_rep.hits[0].snippet.contains("test();"));

        // 3. `Style::Struct` variant must NOT match type arg `generic_holder::<Struct>()`,
        //    and MUST match bare pattern `Struct => {}` when imported/in-scope.
        let struct_var_off = offset_of(lib, "    Struct,") + 4;
        let struct_var_rep = ws
            .engine
            .find_refs_at_offset(&lib_p, struct_var_off, None, 0)
            .expect("refs Style::Struct");
        assert!(
            struct_var_rep
                .hits
                .iter()
                .all(|h| !h.snippet.contains("generic_holder::<Struct>")),
            "variant Struct falsely matched type arg: {:?}",
            struct_var_rep.hits
        );

        // 4. `const MAGIC` MUST match bare match-arm and `if let` patterns (`IDENT_PAT`).
        let magic_off = offset_of(lib, "pub const MAGIC") + 10;
        let magic_rep = ws
            .engine
            .find_refs_at_offset(&lib_p, magic_off, None, 0)
            .expect("refs MAGIC");
        assert_eq!(
            magic_rep.hits.len(),
            4,
            "expected all 4 MAGIC refs (match scrutinee, arm pat, if let pat & expr), got {:?}",
            magic_rep.hits
        );
        assert!(magic_rep.incomplete.is_empty());

        // 5. `pub mod inner` must NOT match local `Some(inner)`, MUST match `use super::*;`
        //    inside child mod and intermediate segment in `use crate::inner::Item;`.
        let inner_off = offset_of(lib, "pub mod inner;") + 8;
        let inner_rep = ws
            .engine
            .find_refs_at_offset(&lib_p, inner_off, None, 0)
            .expect("refs mod inner");
        assert!(
            inner_rep
                .hits
                .iter()
                .all(|h| !h.snippet.contains("Some(inner)")),
            "mod inner falsely matched local var: {:?}",
            inner_rep.hits
        );
        assert!(
            inner_rep
                .hits
                .iter()
                .any(|h| h.snippet.contains("use super::*;")),
            "mod inner missed `use super::*;`: {:?}",
            inner_rep.hits
        );

        // 6. Crate-wide item-level `macro_rules! my_item_mac` MUST find `my_item_mac!(GeneratedA);`.
        let mac_off = offset_of(macros, "macro_rules! my_item_mac") + 13;
        let mac_rep = ws
            .engine
            .find_refs_at_offset(&macros_p, mac_off, None, 0)
            .expect("refs my_item_mac");
        assert_eq!(
            hit_lines(&mac_rep).len(),
            1,
            "expected item-level macro invocation hit: {:?}",
            mac_rep.hits
        );
        assert!(mac_rep.incomplete.is_empty());

        // 7. `Widget::make` inside `assert_eq!(Widget::make().secret, 1)` MUST be recovered cleanly.
        let make_off = offset_of(lib, "pub fn make()") + 7;
        let make_rep = ws
            .engine
            .find_refs_at_offset(&lib_p, make_off, None, 0)
            .expect("refs Widget::make");
        assert!(
            make_rep
                .hits
                .iter()
                .any(|h| h.snippet.contains("Widget::make()")),
            "missed static assoc call inside assert_eq!: {:?}",
            make_rep.hits
        );
        assert!(make_rep.incomplete.is_empty());

        // 8. `Widget::secret` inside `debug_assert!(self.secret > 0)` MUST be recovered via `self.`
        //    AND `assert_eq!(Widget::make().secret, 1)` honestly records `macro_unexpanded`.
        let secret_off = offset_of(lib, "pub secret: i32") + 4;
        let secret_rep = ws
            .engine
            .find_refs_at_offset(&lib_p, secret_off, None, 0)
            .expect("refs Widget::secret");
        assert!(
            secret_rep
                .hits
                .iter()
                .any(|h| h.snippet.contains("debug_assert!(self.secret > 0)")),
            "missed self.secret inside debug_assert!: {:?}",
            secret_rep.hits
        );
        assert!(
            secret_rep
                .incomplete
                .iter()
                .any(|s| s == "macro_unexpanded"),
            "expected honest macro_unexpanded for unverified macro field access: {:?}",
            secret_rep.incomplete
        );

        // 9. `Widget::inspect` inside `assert_eq!(w.inspect(), 1)` is now recovered via Tier 2
        //    parameter typing, while complex `assert_eq!(Widget::make().inspect(), 1)` honestly
        //    records `macro_unexpanded` without emitting an unverified FP.
        let inspect_off = offset_of(lib, "pub fn inspect") + 7;
        let inspect_rep = ws
            .engine
            .find_refs_at_offset(&lib_p, inspect_off, None, 0)
            .expect("refs Widget::inspect");
        assert!(
            inspect_rep
                .hits
                .iter()
                .any(|h| h.snippet.contains("w.inspect();")),
            "missed verified w.inspect() call: {:?}",
            inspect_rep.hits
        );
        assert!(
            inspect_rep
                .hits
                .iter()
                .any(|h| h.snippet.contains("assert_eq!(w.inspect(), 1);")),
            "expected typed local w.inspect() inside assert_eq! to be recovered: {:?}",
            inspect_rep.hits
        );
        assert!(
            inspect_rep
                .incomplete
                .iter()
                .any(|s| s == "macro_unexpanded"),
            "expected honest macro_unexpanded for Widget::make().inspect() inside assert_eq!: {:?}",
            inspect_rep.incomplete
        );

        // 10. `pub(super) enum Context` in `sub_vis.rs` must NOT match `std::task::Context` in `other.rs`.
        let ctx_off = offset_of(sub_vis, "enum Context") + 5;
        let ctx_rep = ws
            .engine
            .find_refs_at_offset(&sub_vis_p, ctx_off, None, 0)
            .expect("refs Context");
        assert!(
            ctx_rep.hits.iter().all(|h| !h.file.ends_with("other.rs")),
            "pub(super) Context falsely matched std::task::Context: {:?}",
            ctx_rep.hits
        );
    }

    #[test]
    fn phase2_precision_recall_honesty_and_lexical_conformance_regressions() {
        let lib = r#"
pub mod task {
    pub fn spawn() {}
}
pub mod loom {
    pub mod thread {
        pub use std::thread::*;
    }
}
pub mod other_trait {
    pub trait AsyncWrite {
        fn poll_flush(&self);
    }
}
pub trait AsyncWrite {
    fn poll_flush(&self);
}
pub trait DeserializeSeed {
    fn deserialize(self, d: u32);
}
pub trait Deserialize {
    fn deserialize(d: u32);
}
pub struct Foo {
    pub x: u32,
}
impl Deserialize for Foo {
    fn deserialize(_d: u32) {}
}
pub struct TupleFoo(pub u32);
pub enum Color {
    Red { a: u32 },
    Blue,
}
pub const BLOCK_CAP: usize = 32;

macro_rules! wrap_items {
    ($($t:tt)*) => { $($t)* };
}
macro_rules! quote {
    ($($t:tt)*) => {};
}
macro_rules! pass_method {
    ($m:ident) => {};
}

pub trait Ser {
    fn serialize_u8(&self);
}
pass_method!(serialize_u8);

wrap_items! {
    pub fn item_macro_user() {
        crate::task::spawn();
    }
}

pub fn test_precision_and_recall() {
    use crate::loom::thread;
    let _ = thread::spawn(|| {});
    crate::task::spawn();
    Foo::deserialize(1);
    quote! { crate::task::spawn(); Foo::deserialize(1); };

    for _i in 0..BLOCK_CAP {}

    struct LocalSub;
    impl LocalSub {
        fn wait(&self) {}
    }
    let sub = LocalSub;
    sub.wait();

    let _t: Foo = Foo { x: 1 };
    let _u: TupleFoo = TupleFoo(2);
    let _c: Color = Color::Red { a: 3 };
    let _b: Color = Color::Blue;

    let _ = <Foo as other_trait::AsyncWrite>::poll_flush;
}

impl other_trait::AsyncWrite for Foo {
    fn poll_flush(&self) {}
}

pub fn lexical_features<'r#fn>(s: &'r#fn str) -> u32 {
    let _a: &'r#fn str = s;
    let _flag: bool = true;
    'r#break: loop {
        break 'r#break;
    }
    if _flag {
        1
    } else {
        2
    }
}

pub async fn yield_demo() {
    let _ = async { 1u32 }.await;
}

pub trait TraitSelf where Self: Sized {
    fn make() -> Self;
}

pub trait AssocLift {
    type Item;
}
impl AssocLift for () {
    type Item = u8;
}
"#;
        let ws = build_ws("phase2", &[("src/lib.rs", lib)]);
        let lib_p = ws.root.join("src/lib.rs");

        // 1. `task::spawn`: finds real `crate::task::spawn()` inside both normal fn AND `wrap_items!`
        //    item-level macro, while rejecting `thread::spawn` (`loom::thread`) AND `quote! { ... }`.
        let spawn_off = offset_of(lib, "pub fn spawn()") + 7;
        let spawn_rep = ws
            .engine
            .find_refs_at_offset(&lib_p, spawn_off, None, 0)
            .expect("refs spawn");
        assert!(
            spawn_rep
                .hits
                .iter()
                .all(|h| !h.snippet.contains("thread::spawn") && !h.snippet.contains("quote!")),
            "spawn must reject thread::spawn and quote! template: {:?}",
            spawn_rep.hits
        );
        assert_eq!(
            spawn_rep.hits.len(),
            2,
            "spawn must find both direct and wrap_items! calls: {:?}",
            spawn_rep.hits
        );

        // 2. `DeserializeSeed::deserialize(self, d)` (2 UFCS args) must reject 1-arg `Foo::deserialize(1)`.
        let ds_off = offset_of(lib, "fn deserialize(self, d: u32)") + 3;
        let ds_rep = ws
            .engine
            .find_refs_at_offset(&lib_p, ds_off, None, 0)
            .expect("refs DeserializeSeed::deserialize");
        assert!(
            ds_rep.hits.is_empty(),
            "DeserializeSeed::deserialize must reject 1-arg Foo::deserialize(1): {:?}",
            ds_rep.hits
        );

        // 3. `AsyncWrite::poll_flush` must NOT treat `other_trait::AsyncWrite` as a subtrait.
        let aw_off = offset_of(lib, "pub trait AsyncWrite {\n    fn poll_flush")
            + "pub trait AsyncWrite {\n    fn ".len() as u32;
        let aw_rep = ws
            .engine
            .find_refs_at_offset(&lib_p, aw_off, None, 0)
            .expect("refs AsyncWrite::poll_flush");
        assert!(
            aw_rep.hits.is_empty(),
            "same-name trait in other_trait must not match: {:?}",
            aw_rep.hits
        );

        // 4. `0..BLOCK_CAP` must be recovered via CTX_FIELD + CTX_PATH_SEG.
        let cap_off = offset_of(lib, "const BLOCK_CAP") + 6;
        let cap_rep = ws
            .engine
            .find_refs_at_offset(&lib_p, cap_off, None, 0)
            .expect("refs BLOCK_CAP");
        assert!(
            cap_rep
                .hits
                .iter()
                .any(|h| h.snippet.contains("0..BLOCK_CAP")),
            "missed 0..BLOCK_CAP range bound: {:?}",
            cap_rep.hits
        );

        // 5. Local `impl LocalSub { fn wait(&self) }` inside a fn body must find `sub.wait()`.
        let wait_off = offset_of(lib, "fn wait(&self)") + 3;
        let wait_rep = ws
            .engine
            .find_refs_at_offset(&lib_p, wait_off, None, 0)
            .expect("refs LocalSub::wait");
        assert!(
            wait_rep
                .hits
                .iter()
                .any(|h| h.snippet.contains("sub.wait()")),
            "missed local impl method call sub.wait(): {:?}",
            wait_rep.hits
        );

        // 6. Bare method ident in item-level macro `pass_method!(serialize_u8)` honestly sets `macro_unexpanded`.
        let ser_off = offset_of(lib, "fn serialize_u8") + 3;
        let ser_rep = ws
            .engine
            .find_refs_at_offset(&lib_p, ser_off, None, 0)
            .expect("refs serialize_u8");
        assert!(
            ser_rep.incomplete.iter().any(|s| s == "macro_unexpanded"),
            "expected honest macro_unexpanded for pass_method!(serialize_u8): {:?}",
            ser_rep.incomplete
        );

        // 7. ADT `{` / `(` constructor-literal filtering (`struct Foo {`, `struct TupleFoo(`, `enum Color {`).
        let foo_brace = offset_of(lib, "pub struct Foo {") + "pub struct Foo ".len() as u32;
        let foo_ctor = ws
            .engine
            .find_refs_at_offset(&lib_p, foo_brace, None, 0)
            .expect("refs Foo {");
        assert_eq!(
            foo_ctor.hits.len(),
            1,
            "Foo {{ only matches record literal: {:?}",
            foo_ctor.hits
        );
        let tfoo_paren =
            offset_of(lib, "pub struct TupleFoo(") + "pub struct TupleFoo".len() as u32;
        let tfoo_ctor = ws
            .engine
            .find_refs_at_offset(&lib_p, tfoo_paren, None, 0)
            .expect("refs TupleFoo(");
        assert_eq!(
            tfoo_ctor.hits.len(),
            1,
            "TupleFoo( only matches tuple call: {:?}",
            tfoo_ctor.hits
        );
        let color_brace = offset_of(lib, "pub enum Color {") + "pub enum Color ".len() as u32;
        let color_ctor = ws
            .engine
            .find_refs_at_offset(&lib_p, color_brace, None, 0)
            .expect("refs Color {");
        assert_eq!(
            color_ctor.hits.len(),
            2,
            "Color {{ matches Color::Red and Color::Blue only: {:?}",
            color_ctor.hits
        );

        // 8. Raw lifetimes & labels (`'r#fn`, `'r#break`), control-flow (`if`, `async`), trait `Self`, and assoc-type lifting.
        let lt_off = offset_of(lib, "'r#fn>(s:");
        let lt_rep = ws
            .engine
            .find_refs_at_offset(&lib_p, lt_off, None, 0)
            .expect("refs 'r#fn");
        assert_eq!(
            lt_rep.hits.len(),
            2,
            "expected 2 uses of 'r#fn: {:?}",
            lt_rep.hits
        );

        let lbl_off = offset_of(lib, "'r#break: loop");
        let lbl_rep = ws
            .engine
            .find_refs_at_offset(&lib_p, lbl_off, None, 0)
            .expect("refs 'r#break");
        assert_eq!(
            lbl_rep.hits.len(),
            1,
            "expected 1 break 'r#break: {:?}",
            lbl_rep.hits
        );

        let if_off = offset_of(lib, "if _flag {");
        let if_rep = ws
            .engine
            .find_refs_at_offset(&lib_p, if_off, None, 0)
            .expect("refs if");
        assert_eq!(
            if_rep.hits.len(),
            3,
            "expected if + 1 + 2: {:?}",
            if_rep.hits
        );

        let async_off = offset_of(lib, "async fn yield_demo");
        let async_rep = ws
            .engine
            .find_refs_at_offset(&lib_p, async_off, None, 0)
            .expect("refs async");
        assert_eq!(
            async_rep.hits.len(),
            2,
            "expected async + .await: {:?}",
            async_rep.hits
        );

        let tself_off = offset_of(lib, "where Self: Sized") + 6;
        let tself_rep = ws
            .engine
            .find_refs_at_offset(&lib_p, tself_off, None, 0)
            .expect("refs trait Self");
        assert_eq!(
            tself_rep.hits.len(),
            2,
            "expected 2 Self occurrences in TraitSelf: {:?}",
            tself_rep.hits
        );

        let impl_item_off = offset_of(lib, "type Item = u8;") + 5;
        let impl_item_rep = ws
            .engine
            .find_refs_at_offset(&lib_p, impl_item_off, None, 0)
            .expect("refs impl type Item");
        assert_eq!(
            impl_item_rep.hits.len(),
            1,
            "expected lifted trait decl Item only: {:?}",
            impl_item_rep.hits
        );
    }

    #[test]
    fn phase3_short_assoc_proj_format_args_include_multidef_and_fp_guards() {
        let lib = r#"
mod a;
mod b;
include!("inc_const.rs");

pub struct Foo;
impl Foo {
    pub fn new() {}
}

type IgnoreFirst<A, B> = B;

trait PairTrait {
    type Assoc;
}
impl<A, B> PairTrait for (A, B) {
    type Assoc = B;
}
impl PairTrait for Foo {
    type Assoc = Self;
}

impl Foo {
    fn check_all() {
        b::c::Baz::new();
        <((), Foo) as PairTrait>::Assoc::new();
        <((), Self) as PairTrait>::Assoc::new();
        <Foo as PairTrait>::Assoc::new();
        <IgnoreFirst<Foo, Self>>::new();
    }
}

pub fn use_included() -> i32 {
    INC_CONST
}

pub fn fmt_demo() {
    let val = "hello";
    let _ = format_args!("hi {val} {val} {}", val);
}

macro_rules! multi_m {
    ($name:ident) => {
        mod sub_m {
            pub fn $name() {}
        }
        pub fn $name() {}
    };
}
multi_m!(gen_fn);

pub fn call_multi() {
    gen_fn();
    sub_m::gen_fn();
}

trait UnitTrait {
    const CONST: usize;
    type Ty;
    fn function() {}
}
impl UnitTrait for () {
    const CONST: usize = 0;
    type Ty = ();
    fn function() {}
}
impl UnitTrait for ((),) {
    const CONST: usize = 0;
    type Ty = ();
    fn function() {}
}
fn use_unit<T: UnitTrait>() {
    let _ = <()>::CONST;
    let _ = T::CONST;
    let _: <() as UnitTrait>::Ty;
    let _: T::Ty;
    let _ = <()>::function;
    let _ = T::function;
}

pub trait SerSeq {
    type Error;
}
pub trait OtherDe {
    type Error;
}
#[cfg(feature = "never_enabled_p3")]
fn inactive_fn<D>(_d: D) -> Result<(), D::Error>
where
    D: OtherDe,
{
    Ok(())
}
"#;
        let a_rs = r#"
use crate::Foo as Bar;
pub fn baz() { Bar::new(); }
pub fn quux() { <super::b::Other as super::b::Trait>::Assoc::new(); }
"#;
        let b_rs = r#"
pub(crate) mod c;
pub(crate) struct Other;
pub(crate) trait Trait {
    type Assoc;
}
impl Trait for Other {
    type Assoc = super::Foo;
}
"#;
        let bc_rs = r#"
type Itself<T> = T;
pub(in super::super) type Baz = Itself<crate::Foo>;
"#;
        let inc_rs = "const INC_CONST: i32 = 42;\n";

        let ws = build_ws(
            "p3_refs_conformance",
            &[
                ("src/lib.rs", lib),
                ("src/a.rs", a_rs),
                ("src/b.rs", b_rs),
                ("src/b/c.rs", bc_rs),
                ("src/inc_const.rs", inc_rs),
            ],
        );
        let lib_p = ws.root.join("src/lib.rs");
        let inc_p = ws.root.join("src/inc_const.rs");

        // 1. Short associated function through generic type aliases (`Baz = Itself<Foo>`, `IgnoreFirst<Foo, Self>`)
        //    and trait associated type projections (`<Other as Trait>::Assoc`, `<((), Self) as PairTrait>::Assoc`).
        let new_off = offset_of(lib, "pub fn new()") + 7;
        let new_rep = ws
            .engine
            .find_refs_at_offset(&lib_p, new_off, None, 0)
            .expect("refs Foo::new");
        assert_eq!(
            new_rep.hits.len(),
            7,
            "expected all 7 Foo::new calls (Baz, ((),Foo), ((),Self), Foo::Assoc, IgnoreFirst, Bar, Other::Assoc), got {:?}",
            new_rep.hits
        );

        // 2. Private const inside `include!("inc_const.rs")` finds use in `lib.rs`.
        let inc_off = offset_of(inc_rs, "INC_CONST");
        let inc_rep = ws
            .engine
            .find_refs_at_offset(&inc_p, inc_off, None, 0)
            .expect("refs INC_CONST");
        assert_eq!(
            inc_rep.hits.len(),
            1,
            "expected 1 ref to included INC_CONST: {:?}",
            inc_rep.hits
        );

        // 3. Implicit `format_args!("hi {val} {val} {}", val)` captures from cursor inside format string.
        let fmt_off = offset_of(lib, "{val} {}") + 1;
        let fmt_rep = ws
            .engine
            .find_refs_at_offset(&lib_p, fmt_off, None, 0)
            .expect("refs format_args {val}");
        assert_eq!(
            fmt_rep.hits.len(),
            3,
            "expected 3 refs for val ({{val}}, {{val}}, val): {:?}",
            fmt_rep.hits
        );

        // 4. Multi-def macro expansion (`multi_m!(gen_fn)`) finds both `gen_fn()` and `sub_m::gen_fn()`.
        let multi_off = offset_of(lib, "multi_m!(gen_fn)") + 9;
        let multi_rep = ws
            .engine
            .find_refs_at_offset(&lib_p, multi_off, None, 0)
            .expect("refs multi_m!(gen_fn)");
        assert_eq!(
            multi_rep.hits.len(),
            2,
            "expected both gen_fn() and sub_m::gen_fn(): {:?}",
            multi_rep.hits
        );

        // 5. UFCS `<()>::CONST`, `<() as UnitTrait>::Ty`, `<()>::function`.
        let uconst_off = offset_of(lib, "<()>::CONST") + 6;
        let uconst_rep = ws
            .engine
            .find_refs_at_offset(&lib_p, uconst_off, None, 0)
            .expect("refs <()>::CONST");
        assert_eq!(
            uconst_rep.hits.len(),
            1,
            "expected only <()>::CONST: {:?}",
            uconst_rep.hits
        );
        let uty_off = offset_of(lib, "<() as UnitTrait>::Ty") + 19;
        let uty_rep = ws
            .engine
            .find_refs_at_offset(&lib_p, uty_off, None, 0)
            .expect("refs <() as UnitTrait>::Ty");
        assert_eq!(
            uty_rep.hits.len(),
            4,
            "expected both impl TypeAliases + both uses: {:?}",
            uty_rep.hits
        );
        let ufn_off = offset_of(lib, "<()>::function") + 6;
        let ufn_rep = ws
            .engine
            .find_refs_at_offset(&lib_p, ufn_off, None, 0)
            .expect("refs <()>::function");
        assert_eq!(
            ufn_rep.hits.len(),
            1,
            "expected only <()>::function: {:?}",
            ufn_rep.hits
        );

        // 6. Inactive `#[cfg]` function `where D: OtherDe` rejects cross-trait `D::Error` for `SerSeq::Error`.
        let err_off = offset_of(lib, "pub trait SerSeq {\n    type Error;") + 28;
        let err_rep = ws
            .engine
            .find_refs_at_offset(&lib_p, err_off, None, 0)
            .expect("refs SerSeq::Error");
        assert!(
            err_rep.hits.is_empty(),
            "inactive-cfg `where D: OtherDe` must reject `D::Error` for SerSeq::Error: {:?}",
            err_rep.hits
        );
    }

    #[test]
    fn phase3_macro_tt_chains_trait_bounds_self_shadowing_and_concrete_ufcs_guards() {
        let lib = r#"
macro_rules! tri {
    ($e:expr) => { match $e { Ok(v) => v, Err(e) => return Err(e) } };
}
macro_rules! wrap_mod {
    ($($it:item)*) => { $($it)* };
}

pub struct World;
impl World {
    pub fn crate_name(&self) -> &'static str { "demo" }
}
pub struct Resolver {
    pub inner: World,
}
impl Resolver {
    pub fn world(&self) -> &World { &self.inner }
    pub fn check_self_chain(&self) -> bool {
        matches!(self.world().crate_name(), "demo")
    }
}

pub trait Ser {
    fn ser_val(&self) -> Result<u32, ()>;
}
pub fn serialize_field<T>(value: &T) -> Result<u32, ()>
where
    T: ?Sized + Ser,
{
    let value = tri!(value.ser_val());
    Ok(value)
}

pub trait Flag {
    fn name_long(&self) -> &'static str;
}
pub fn format_flag(flag: &dyn Flag) -> String {
    format!("--{}", flag.name_long())
}

pub trait Decoder {
    fn decode_buf(&mut self) -> u32;
}
pub struct BytesCodec;
impl Decoder for BytesCodec {
    fn decode_buf(&mut self) -> u32 { 7 }
}
pub fn test_concrete_codec() {
    let mut codec = BytesCodec;
    assert_eq!(codec.decode_buf(), 7);
}

pub trait ValEnum: Sized {
    fn value_variants() -> &'static [Self];
    fn default_check() -> usize {
        Self::value_variants().len()
    }
}
pub enum ColorChoice { Auto }
impl ValEnum for ColorChoice {
    fn value_variants() -> &'static [Self] { &[] }
}
pub fn test_local_ufcs() {
    enum LocalChoice { Foo }
    impl ValEnum for LocalChoice {
        fn value_variants() -> &'static [Self] { &[] }
    }
    let _ = <LocalChoice as ValEnum>::value_variants();
    let _ = <ColorChoice as ValEnum>::value_variants();
}

wrap_mod! {
    pub mod gen_mod {}
}
"#;
        let ws = build_ws("p3_macro_tt_guards", &[("src/lib.rs", lib)]);
        let lib_p = ws.root.join("src/lib.rs");

        // 1. Zero-arg `.method()` chain `self.world().crate_name()` inside `matches!`.
        let cn_off = offset_of(lib, "pub fn crate_name") + 7;
        let cn_rep = ws
            .engine
            .find_refs_at_offset(&lib_p, cn_off, None, 0)
            .expect("refs World::crate_name");
        assert_eq!(
            cn_rep.hits.len(),
            1,
            "self.world().crate_name() inside matches! must match: {:?}",
            cn_rep.hits
        );
        assert!(cn_rep.incomplete.is_empty(), "{:?}", cn_rep.incomplete);

        // 2. Generic-bounded `T: ?Sized + Ser` inside `tri!` with `let value = tri!(value.ser_val());`
        // self-shadowing must fall back to fn param `value: &T` and recover the call!
        let ser_off = offset_of(lib, "fn ser_val(&self)") + 3;
        let ser_rep = ws
            .engine
            .find_refs_at_offset(&lib_p, ser_off, None, 0)
            .expect("refs Ser::ser_val");
        assert_eq!(
            ser_rep.hits.len(),
            1,
            "let value = tri!(value.ser_val()) must resolve via fn param T: Ser: {:?}",
            ser_rep.hits
        );

        // 3. Trait-object receiver `flag: &dyn Flag` inside `format!`.
        let flag_off = offset_of(lib, "fn name_long(&self)") + 3;
        let flag_rep = ws
            .engine
            .find_refs_at_offset(&lib_p, flag_off, None, 0)
            .expect("refs Flag::name_long");
        assert_eq!(
            flag_rep.hits.len(),
            1,
            "flag.name_long() on &dyn Flag inside format! must match: {:?}",
            flag_rep.hits
        );

        // 4. Concrete ADT receiver `codec: BytesCodec` inside `assert_eq!(codec.decode_buf(), 7)`
        // must NOT falsely match trait decl `Decoder::decode_buf` (only impl override, plus honest
        // `macro_unexpanded` flag).
        let dec_off = offset_of(lib, "pub trait Decoder {\n    fn decode_buf") + 27;
        let dec_rep = ws
            .engine
            .find_refs_at_offset(&lib_p, dec_off, None, 0)
            .expect("refs Decoder::decode_buf");
        assert!(
            !dec_rep.hits.iter().any(|h| h.context == "method_call"),
            "concrete codec.decode_buf() inside assert_eq! must not match trait decl: {:?}",
            dec_rep.hits
        );
        assert!(
            dec_rep.incomplete.iter().any(|r| r == "macro_unexpanded"),
            "unverified concrete macro TT call must record macro_unexpanded: {:?}",
            dec_rep.incomplete
        );

        // 5. Concrete trait-impl `impl ValEnum for ColorChoice { fn value_variants }` must reject
        // trait-body `Self::value_variants()` and `<LocalChoice as ValEnum>::value_variants()`,
        // matching ONLY `<ColorChoice as ValEnum>::value_variants()`.
        let cc_off = offset_of(lib, "impl ValEnum for ColorChoice {\n    fn value_variants") + 38;
        let cc_rep = ws
            .engine
            .find_refs_at_offset(&lib_p, cc_off, None, 0)
            .expect("refs ColorChoice::value_variants");
        assert_eq!(
            cc_rep.hits.len(),
            1,
            "ColorChoice::value_variants must match ONLY <ColorChoice as ValEnum>::value_variants(): {:?}",
            cc_rep.hits
        );
        assert!(
            cc_rep.hits[0].snippet.contains("ColorChoice"),
            "expected ColorChoice hit, got: {:?}",
            cc_rep.hits
        );

        // 6. Macro-generated target `wrap_mod! { pub mod gen_mod {} }` records honest `macro_unexpanded`.
        let gm_off = offset_of(lib, "pub mod gen_mod") + 8;
        let gm_rep = ws
            .engine
            .find_refs_at_offset(&lib_p, gm_off, None, 0)
            .expect("refs wrap_mod! gen_mod");
        assert!(
            gm_rep.incomplete.iter().any(|r| r == "macro_unexpanded"),
            "macro-generated target definition must honestly record macro_unexpanded: {:?}",
            gm_rep.incomplete
        );
    }

    #[test]
    fn wave1_macro_call_hierarchy_exits_broken_macro_and_scip_precision() {
        // 1. Macro-incoming call hierarchy: same-file, cross-file `#[macro_use]`, item-level
        //    macro-generated callers, AND honest `discard!` non-call rejection.
        let foo_rs = r#"macro_rules! define {
    ($ident:ident) => {
        fn $ident() {}
    }
}
macro_rules! call {
    ($ident:ident) => {
        $ident()
    }
}
macro_rules! gen_callers {
    ($ident:ident) => {
        fn generated_caller() {
            $ident()
        }
        fn $ident() {
            $ident()
        }
    }
}
macro_rules! discard {
    ($ident:ident) => {}
}
"#;
        let lib_rs = r#"#[macro_use]
mod foo;
pub mod a_inc;

define!(callee);
define!(discarded_callee);

fn body_caller() {
    call!(callee);
    discard!(discarded_callee);
}

gen_callers!(callee);

#[macro_export]
macro_rules! m1 { () => (()) }

fn broken_macro_user() {
    m1();
    m1();
}

fn shadowed_macro_user() {
    let m1 = || ();
    m1();
}

macro_rules! M {
    ($blk:expr) => {
        fn inner_f() {
            $blk
        }
        $blk
    };
}

macro_rules! N {
    ($i:ident, $x:expr, $blk:expr) => {
        for $i in 0..$x {
            $blk
        }
    };
}

fn exit_main() {
    M!({
        return;
    });
    inner_f();
    include!("a_inc.rs")
}

fn loop_exit_fn() {
    N!(i, 5, {
        return;
    });
}

pub struct ParsedImp {
    pub alias: &'static str,
}
pub fn check_alias_neq(imp: &ParsedImp) -> bool {
    imp.alias != "_"
}

pub trait Relate {
    fn relate(rel: u32, a: Self, b: Self) -> Self;
}
pub struct GenericArgs;
pub struct ExprConst {
    pub args: GenericArgs,
}
impl Relate for GenericArgs {
    fn relate(_rel: u32, a: Self, _b: Self) -> Self { a }
}
pub fn relate_expr(rel: u32, a: ExprConst, b: ExprConst) -> GenericArgs {
    Relate::relate(rel, a.args, b.args)
}

pub struct StyledStr;
impl From<&'static str> for StyledStr {
    fn from(_s: &'static str) -> Self { StyledStr }
}
impl From<String> for StyledStr {
    fn from(_s: String) -> Self { StyledStr }
}
impl From<std::borrow::Cow<'static, str>> for StyledStr {
    fn from(_s: std::borrow::Cow<'static, str>) -> Self { StyledStr }
}
pub fn test_styled_from(owned: String, cow: std::borrow::Cow<'static, str>) {
    let _a = StyledStr::from("literal");
    let _b = StyledStr::from(owned);
    let _c = StyledStr::from(cow);
}

macro_rules! tri {
    ($e:expr) => { match $e { Ok(v) => v, Err(e) => return Err(e) } };
}
pub trait SerStruct {
    fn ser_field(&mut self, k: &'static str) -> std::result::Result<(), ()>;
}
pub trait SerRoot {
    type SerializeStruct: SerStruct;
    fn ser_struct(self, name: &'static str) -> std::result::Result<Self::SerializeStruct, ()>;
}
pub fn use_tri_ser_struct<S: SerRoot>(s: S) -> std::result::Result<(), ()> {
    let mut state = tri!(s.ser_struct("Demo"));
    tri!(state.ser_field("a"));
    Ok(())
}

pub mod err_mod {
    pub type Result<T> = std::result::Result<T, ()>;
}
"#;
        let a_inc_rs = "{\n    return;\n}\n";
        let other_rs = r#"pub fn uses_std_result() -> Result<u32, u32> {
    Ok(1)
}
"#;
        let ws = build_ws(
            "w1_refs_precision",
            &[
                ("src/lib.rs", lib_rs),
                ("src/foo.rs", foo_rs),
                ("src/a_inc.rs", a_inc_rs),
                ("src/other.rs", other_rs),
            ],
        );
        let lib_p = ws.root.join("src/lib.rs");
        let foo_p = ws.root.join("src/foo.rs");
        let inc_p = ws.root.join("src/a_inc.rs");

        // 1a. `callee`: body_caller (via `call!(callee)`), generated_caller (in lib.rs & foo.rs),
        //     and `callee` (self-calling `fn $ident()` in `gen_callers!(callee)`).
        let callee_off = offset_of(lib_rs, "define!(callee)") + 8;
        let callee_def = ws
            .engine
            .prepare_call_hierarchy(&lib_p, callee_off, None)
            .expect("prepare callee")
            .expect("callee def");
        let inc_rep = ws
            .engine
            .incoming_calls_report_for_def_with_overlay(
                GlobalDefId {
                    crate_id: callee_def.crate_id,
                    local_def: callee_def.local_def,
                },
                None,
                0,
            )
            .expect("incoming callee");
        let names: Vec<(&str, &str)> = inc_rep
            .calls
            .iter()
            .map(|c| (c.caller.name.as_str(), c.caller.location.file.as_str()))
            .collect();
        assert!(
            names.iter().any(|&(n, _)| n == "body_caller"),
            "call!(callee) must discover body_caller: {names:?}"
        );
        assert!(
            names
                .iter()
                .any(|&(n, f)| n == "generated_caller" && f.ends_with("lib.rs")),
            "item-level macro caller must include call-site entry: {names:?}"
        );
        assert!(
            names
                .iter()
                .any(|&(n, f)| n == "generated_caller" && f.ends_with("foo.rs")),
            "item-level macro caller must include macro-def entry in foo.rs: {names:?}"
        );
        assert!(
            names
                .iter()
                .any(|&(n, f)| n == "callee" && f.ends_with("lib.rs")),
            "item-level fn $ident() caller must include callee entry: {names:?}"
        );
        let _ = foo_p;

        // 1b. `discard!(discarded_callee)` expands to `{}` -> 0 callers + honest `macro_unexpanded`.
        let disc_off = offset_of(lib_rs, "define!(discarded_callee)") + 8;
        let disc_def = ws
            .engine
            .prepare_call_hierarchy(&lib_p, disc_off, None)
            .expect("prepare discarded")
            .expect("discarded def");
        let disc_rep = ws
            .engine
            .incoming_calls_report_for_def_with_overlay(
                GlobalDefId {
                    crate_id: disc_def.crate_id,
                    local_def: disc_def.local_def,
                },
                None,
                0,
            )
            .expect("incoming discarded");
        assert!(
            disc_rep.calls.is_empty(),
            "discard!(discarded_callee) must not report false caller: {:?}",
            disc_rep.calls
        );
        assert!(
            disc_rep.incomplete.iter().any(|r| r == "macro_unexpanded"),
            "discard! must honestly report macro_unexpanded: {:?}",
            disc_rep.incomplete
        );

        // 2. Broken-code macro calls `m1(); m1();` match ONLY unshadowed sites (not `let m1 = || ()`).
        let m1_off = offset_of(lib_rs, "macro_rules! m1") + 13;
        let m1_rep = ws
            .engine
            .find_refs_at_offset(&lib_p, m1_off, None, 0)
            .expect("refs m1");
        assert_eq!(
            m1_rep.hits.len(),
            2,
            "m1() broken calls must match 2 unshadowed sites and skip local closure: {:?}",
            m1_rep.hits
        );

        // 3a. Exit points on `return` inside `M!({ return; })` + `include!("a_inc.rs")` return all 6 spans!
        let ret_off = offset_of(lib_rs, "M!({\n        return;") + 13;
        let exit_rep = ws
            .engine
            .find_refs_at_offset(&lib_p, ret_off, None, 0)
            .expect("refs exit return");
        assert_eq!(
            exit_rep.hits.len(),
            6,
            "return inside M! + include! must emit 6 exit spans (fn inner_f, fn exit_main, M!(...), return, include!, a_inc return): {:?}",
            exit_rep.hits
        );
        assert!(
            exit_rep
                .hits
                .iter()
                .any(|h| Path::new(&h.file) == inc_p.as_path()),
            "exit refs must include return inside included file a_inc.rs: {:?}",
            exit_rep.hits
        );

        // 3b. Non-diverging `N!(i, 5, { return; })` (`for` loop) must NOT emit the `N!(...)` span.
        let loop_fn_off = offset_of(lib_rs, "fn loop_exit_fn");
        let loop_rep = ws
            .engine
            .find_refs_at_offset(&lib_p, loop_fn_off, None, 0)
            .expect("refs loop_exit_fn");
        assert_eq!(
            loop_rep.hits.len(),
            2,
            "non-diverging for-loop macro N! must emit only `fn` and `return` (not N!(...)): {:?}",
            loop_rep.hits
        );

        // 4. `imp.alias != "_"` (`!=` starts with `BANG`) must be recovered with 0 silent misses!
        let alias_off = offset_of(lib_rs, "pub alias: &'static str") + 4;
        let alias_rep = ws
            .engine
            .find_refs_at_offset(&lib_p, alias_off, None, 0)
            .expect("refs ParsedImp::alias");
        assert_eq!(
            alias_rep.hits.len(),
            1,
            "imp.alias != \"_\" must be found via CTX_MACRO recovery: {:?}",
            alias_rep.hits
        );
        assert!(
            alias_rep.incomplete.is_empty(),
            "{:?}",
            alias_rep.incomplete
        );

        // 5. Static trait impl UFCS `Relate::relate(rel, a.args, b.args)` must match `impl Relate for GenericArgs`.
        let rel_off = offset_of(lib_rs, "impl Relate for GenericArgs {\n    fn relate") + 37;
        let rel_rep = ws
            .engine
            .find_refs_at_offset(&lib_p, rel_off, None, 0)
            .expect("refs GenericArgs::relate");
        assert_eq!(
            rel_rep.hits.len(),
            1,
            "Relate::relate(rel, a.args, b.args) must match GenericArgs impl: {:?}",
            rel_rep.hits
        );

        // 6. Multi-impl `From<&'static str> for StyledStr` matches `"literal"` and rejects `String` & `Cow`.
        let from_str_off = offset_of(
            lib_rs,
            "impl From<&'static str> for StyledStr {\n    fn from",
        ) + 47;
        let from_str_rep = ws
            .engine
            .find_refs_at_offset(&lib_p, from_str_off, None, 0)
            .expect("refs StyledStr::from(&str)");
        assert_eq!(
            from_str_rep.hits.len(),
            1,
            "From<&str> for StyledStr must match literal and reject String/Cow: {:?}",
            from_str_rep.hits
        );
        assert!(
            from_str_rep.hits[0].snippet.contains("\"literal\""),
            "expected literal hit, got: {:?}",
            from_str_rep.hits
        );

        // 6b. `let mut state = tri!(s.ser_struct("Demo")); tri!(state.ser_field("a"));`
        //     must recover `SerStruct::ser_field` via `SerRoot::SerializeStruct: SerStruct`.
        let sf_off = offset_of(lib_rs, "fn ser_field(&mut self") + 3;
        let sf_rep = ws
            .engine
            .find_refs_at_offset(&lib_p, sf_off, None, 0)
            .expect("refs SerStruct::ser_field");
        assert_eq!(
            sf_rep.hits.len(),
            1,
            "tri!(state.ser_field(...)) must resolve via S::SerializeStruct bound: {:?}",
            sf_rep.hits
        );

        // 7. Prelude-shadowing `err_mod::Result` must NOT claim std prelude `Result<u32, u32>` in other.rs.
        let res_off = offset_of(lib_rs, "pub type Result<T>") + 9;
        let res_rep = ws
            .engine
            .find_refs_at_offset(&lib_p, res_off, None, 0)
            .expect("refs err_mod::Result");
        assert!(
            res_rep.hits.is_empty(),
            "err_mod::Result must not falsely match prelude Result in other.rs: {:?}",
            res_rep.hits
        );
    }

    #[test]
    fn w2_refs_cfg_inactive_trait_vs_assoc_and_concat_macro() {
        let lib_rs = r#"#[cfg(feature = "off")]
pub mod gated;

#[cfg(miri)]
pub mod miri_only;

pub struct ActiveSvc;

pub trait ActiveTrait {
    fn run(&self);
}

pub struct LiveImpl;
impl ActiveTrait for LiveImpl {
    fn run(&self) {}
}

pub fn active_user(s: ActiveSvc, t: &dyn ActiveTrait) -> ActiveSvc {
    t.run();
    s
}

pub trait Service<Req> {
    type Response;
}

pub trait Layer<S> {
    type Service;
}

pub struct Stack<Inner, Outer> {
    inner: Inner,
    outer: Outer,
}

impl<S, Inner, Outer> Layer<S> for Stack<Inner, Outer>
where
    Inner: Layer<S>,
    Outer: Layer<Inner::Service>,
{
    type Service = Outer::Service;
}

impl<S, L1, L2> Layer<S> for (L1, L2)
where
    L1: Layer<L2::Service>,
    L2: Layer<S>,
{
    type Service = L1::Service;
}

pub mod svc_mod {
    pub use crate::Service;
}

pub fn real_service_users<L, S>(
    _a: <L::Service as Service<u8>>::Response,
    _b: &dyn svc_mod::Service<u8, Response = ()>,
) where
    L: Layer<S>,
    L::Service: Service<u8>,
{
}

#[cfg(test)]
mod tests {
    macro_rules! simple_macro {
        () => {
            "hello"
        };
    }

    #[test]
    fn uses_concat_macro() {
        let _a = concat!(simple_macro!(), " world");
        let _b = concat!(simple_macro!(), "!", stringify!(simple_macro!()));
    }
}
"#;
        let gated_mod_rs = "pub mod deep;\n";
        let gated_deep_mod_rs = "pub mod leaf;\n";
        let gated_unattached_rs =
            "use crate::ActiveSvc;\npub fn unattached_dead(_: ActiveSvc) {}\n";
        let miri_only_rs =
            "use crate::ActiveSvc;\npub fn miri_use(s: ActiveSvc) -> ActiveSvc { s }\n";
        let gated_leaf_rs = r#"use crate::{ActiveSvc, ActiveTrait};

pub struct DeadHelper;

impl ActiveTrait for DeadHelper {
    fn run(&self) {}
}

pub fn use_in_dead_leaf(h: DeadHelper) -> (ActiveSvc, DeadHelper) {
    (ActiveSvc, h)
}
"#;
        let ws = build_ws(
            "w2_refs_holdout_precision",
            &[
                ("src/lib.rs", lib_rs),
                ("src/gated/mod.rs", gated_mod_rs),
                ("src/gated/deep/mod.rs", gated_deep_mod_rs),
                ("src/gated/deep/leaf.rs", gated_leaf_rs),
                ("src/gated/deep/unattached_sub.rs", gated_unattached_rs),
                ("src/miri_only.rs", miri_only_rs),
            ],
        );
        let lib_p = ws.root.join("src/lib.rs");
        let leaf_p = ws.root.join("src/gated/deep/leaf.rs");
        let miri_p = ws.root.join("src/miri_only.rs");

        // 1a. Active struct `ActiveSvc` must skip depth-3 `#[cfg(feature = "off")]` submodule
        //     `src/gated/deep/leaf.rs`, while preserving active `lib.rs` AND custom tool-cfg
        //     `#[cfg(miri)] mod miri_only;` refs (2 in lib.rs + 3 in miri_only.rs = 5).
        let svc_off = offset_of(lib_rs, "pub struct ActiveSvc;") + 11;
        let svc_rep = ws
            .engine
            .find_refs_at_offset(&lib_p, svc_off, None, 0)
            .expect("refs ActiveSvc");
        assert!(
            svc_rep
                .hits
                .iter()
                .all(|h| Path::new(&h.file) != leaf_p.as_path()),
            "ActiveSvc must skip depth-3 feature-gated inactive file leaf.rs: {:?}",
            svc_rep.hits
        );
        assert!(
            svc_rep
                .hits
                .iter()
                .any(|h| Path::new(&h.file) == miri_p.as_path()),
            "ActiveSvc must preserve custom tool-cfg #[cfg(miri)] submodule refs: {:?}",
            svc_rep.hits
        );
        assert_eq!(
            svc_rep.hits.len(),
            5,
            "ActiveSvc must find 2 active lib.rs refs + 3 miri_only.rs refs and 0 gated leaf.rs refs: {:?}",
            svc_rep.hits
        );
        assert!(
            svc_rep.incomplete.is_empty(),
            "active query should not mark incomplete: {:?}",
            svc_rep.incomplete
        );

        // 1b. Active trait method `ActiveTrait::run` must include `LiveImpl::run` + `t.run()`,
        //     and skip inactive `impl ActiveTrait for DeadHelper` override in `src/gated/deep/leaf.rs`.
        let run_off = offset_of(lib_rs, "fn run(&self);") + 3;
        let run_rep = ws
            .engine
            .find_refs_at_offset(&lib_p, run_off, None, 0)
            .expect("refs ActiveTrait::run");
        assert!(
            run_rep
                .hits
                .iter()
                .all(|h| Path::new(&h.file) != leaf_p.as_path()),
            "ActiveTrait::run must skip inactive impl override in leaf.rs: {:?}",
            run_rep.hits
        );
        assert_eq!(
            run_rep.hits.len(),
            2,
            "ActiveTrait::run must find LiveImpl::run override and t.run(): {:?}",
            run_rep.hits
        );

        // 1c. Explicit query on a symbol defined INSIDE depth-3 inactive `leaf.rs` (`DeadHelper`)
        //     must still find its dead-code references in `leaf.rs` and honestly mark `inactive_cfg`.
        let dead_off = offset_of(gated_leaf_rs, "pub struct DeadHelper;") + 11;
        let dead_rep = ws
            .engine
            .find_refs_at_offset(&leaf_p, dead_off, None, 0)
            .expect("refs DeadHelper");
        assert!(
            dead_rep.hits.len() >= 3,
            "explicit query on inactive DeadHelper must preserve dead-code refs: {:?}",
            dead_rep.hits
        );
        assert!(
            dead_rep.incomplete.iter().any(|r| r == "inactive_cfg"),
            "explicit inactive target must record inactive_cfg: {:?}",
            dead_rep.incomplete
        );

        // 2a. `trait Service` must NOT match `Layer::Service` associated-type projections
        //     (`Inner::Service`, `Outer::Service`, `L1::Service`, `L2::Service`, `L::Service`)
        //     or `type Service = ...`, while keeping `pub use crate::Service`, `as Service<u8>`,
        //     `svc_mod::Service<u8>`, and `L::Service: Service<u8>` (4 hits).
        let tr_svc_off = offset_of(lib_rs, "pub trait Service<Req>") + 10;
        let tr_svc_rep = ws
            .engine
            .find_refs_at_offset(&lib_p, tr_svc_off, None, 0)
            .expect("refs trait Service");
        assert_eq!(
            tr_svc_rep.hits.len(),
            4,
            "trait Service must match only real trait uses (no Inner::Service / L1::Service / L::Service FPs): {:?}",
            tr_svc_rep.hits
        );
        for h in &tr_svc_rep.hits {
            assert!(
                !h.snippet.contains("Inner::Service")
                    && !h.snippet.contains("Outer::Service")
                    && !h.snippet.contains("L1::Service")
                    && !h.snippet.contains("L2::Service"),
                "associated type projection leaked into trait Service refs: {h:?}"
            );
        }

        // 2b. `Layer::Service` associated type still finds its projections (`Inner::Service`,
        //     `Outer::Service`, `L1::Service`, `L2::Service`, `L::Service` x2) + `type Service` overrides.
        let assoc_svc_off = offset_of(lib_rs, "pub trait Layer<S> {\n    type Service;") + 30;
        let assoc_svc_rep = ws
            .engine
            .find_refs_at_offset(&lib_p, assoc_svc_off, None, 0)
            .expect("refs Layer::Service");
        assert!(
            assoc_svc_rep
                .hits
                .iter()
                .any(|h| h.snippet.contains("Inner::Service"))
                && assoc_svc_rep
                    .hits
                    .iter()
                    .any(|h| h.snippet.contains("L2::Service")),
            "Layer::Service must keep Inner::Service and L2::Service projections: {:?}",
            assoc_svc_rep.hits
        );

        // 3. Inline `mod tests` local `macro_rules! simple_macro` invoked inside `concat!(...)`
        //    must find both real invocations while still skipping `stringify!(simple_macro!())`.
        let mac_off = offset_of(lib_rs, "macro_rules! simple_macro") + 13;
        let mac_rep = ws
            .engine
            .find_refs_at_offset(&lib_p, mac_off, None, 0)
            .expect("refs simple_macro");
        assert_eq!(
            mac_rep.hits.len(),
            2,
            "concat!(simple_macro!(), ...) must find 2 real invocations and skip stringify!: {:?}",
            mac_rep.hits
        );
        assert!(
            mac_rep.incomplete.is_empty(),
            "simple_macro inside concat! should not be incomplete: {:?}",
            mac_rep.incomplete
        );
    }

    #[test]
    fn lexer_backed_preceding_attrs_and_inactive_cfg_highlights() {
        // 1. URL inside multiline block comment (`https://example.org */ // detail`) must NOT
        //    conceal preceding `#[test]` or `#[derive(Serialize)]`.
        let url_src = "#[test]\n/* note\n   See https://example.org */ // detail\nfn f() {}\n";
        let f_pos = url_src.find("fn f").unwrap() as u32;
        assert_eq!(
            preceding_attrs_indicate_entry_point(url_src, f_pos),
            (true, false)
        );

        let serde_url =
            "#[derive(serde::Serialize)]\n/* see https://serde.rs */ // detail\npub struct S {}\n";
        let s_pos = serde_url.find("pub struct").unwrap() as u32;
        assert_eq!(
            preceding_attrs_indicate_serde_derive(serde_url, s_pos),
            (true, false)
        );

        // 2. Unclosed multiline attributes & unclosed block comments fail closed (`unverified=true`).
        for malformed in [
            "#[test\nfn broken() {}\n",
            "#[test(\nfn broken() {}\n",
            "#[cfg_attr(all(),\nfn broken() {}\n",
            "#[test]\n/* unclosed block\nfn broken() {}\n",
        ] {
            let pos = malformed.find("fn broken").unwrap() as u32;
            let (matched, unverified) = preceding_attrs_indicate_entry_point(malformed, pos);
            assert!(
                matched || unverified,
                "malformed preceding attrs must fail closed: {malformed:?} -> ({matched}, {unverified})"
            );
        }
        let unclosed_above = "#[derive(Serialize,\n#[allow(dead_code)]\npub struct S {}\n";
        let spos2 = unclosed_above.find("pub struct").unwrap() as u32;
        assert_eq!(
            preceding_attrs_indicate_serde_derive(unclosed_above, spos2),
            (false, true)
        );

        // 3. Variant comma boundary + clean inner-attr `#![...]` boundary stay verified (`unverified=false`).
        let var_src = "enum E { A, #[default] B }\n";
        let b_pos = var_src.find(" B").unwrap() as u32 + 1;
        assert_eq!(
            preceding_attrs_indicate_implicit_variant(var_src, b_pos),
            (true, false)
        );

        let inner_src = "#![allow(dead_code)]\n//! module doc\npub fn clean() {}\n";
        let c_pos = inner_src.find("pub fn").unwrap() as u32;
        assert_eq!(
            preceding_attrs_indicate_entry_point(inner_src, c_pos),
            (false, false)
        );
        let doc_test_src =
            "#[test]\n/// doc line\n/** block doc https://example.org */\nfn dt() {}\n";
        let dt_pos = doc_test_src.find("fn dt").unwrap() as u32;
        assert_eq!(
            preceding_attrs_indicate_entry_point(doc_test_src, dt_pos),
            (true, false)
        );

        // 4. `document_highlights_with_overlay` must honor `#[cfg]` so an inactive `let` binding
        //    NEVER highlights subsequent active uses.
        let lib_rs = r#"pub fn cfg_hl() -> u32 {
    #[cfg(all())]
    let chosen = 1u32;
    # [cfg(any())]
    let chosen = 2u32;
    chosen + 1
}
"#;
        let ws = build_ws("r6_cfg_highlights", &[("src/lib.rs", lib_rs)]);
        let lib_p = ws.root.join("src/lib.rs");
        let inactive_off = offset_of(lib_rs, "let chosen = 2u32;") + 4;
        let active_off = offset_of(lib_rs, "let chosen = 1u32;") + 4;
        let hl_inactive = ws
            .engine
            .document_highlights_with_overlay(&lib_p, inactive_off, None, None)
            .expect("hl inactive");
        assert_eq!(
            hl_inactive.len(),
            1,
            "inactive #[cfg] local highlight must contain only its own decl: {hl_inactive:?}"
        );
        assert_eq!(hl_inactive[0].byte_start, inactive_off);
        let hl_active = ws
            .engine
            .document_highlights_with_overlay(&lib_p, active_off, None, None)
            .expect("hl active");
        assert_eq!(
            hl_active.len(),
            2,
            "active #[cfg] local highlight must contain decl + active use: {hl_active:?}"
        );
    }
}
