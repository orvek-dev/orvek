//! Call Hierarchy (`prepareCallHierarchy`, `incomingCalls`, `outgoingCalls`) and call-site classifiers.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use rsym_parser::{Edition, LexedStr, SyntaxKind};
use rsym_store::{DefKind, LineIndex};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::cursor::{CursorTarget, analyze_cursor_in_tree};
use crate::engine::{EphemeralLineCache, NavEngine};
use crate::locals::{collect_local_token_ids_in_fn, resolve_local_in_tree};
use crate::overlay::{DirtyOverlay, is_overlay_def};
use crate::sig::strip_raw_ident;
use crate::syntax_tree::SyntaxTree;
use crate::tier2;
use crate::types::{
    GlobalDefId, IncomingCall, IncomingCallsReport, Location, NESTED_FN_LOCAL_DEF, OutgoingCall,
    OutgoingCallsReport, ResolutionConfidence, ResolvedDef,
};

use super::highlights::{NestedFnLookup, find_nested_fn_def_at_cursor, lookup_nested_fn_at_cursor};
use super::{OutgoingCallSiteKind, ResumableIncomingCallsJob, Stage2Cursor, Stage2Sink};

pub(super) fn is_non_eval_macro_name(name: &str) -> bool {
    crate::std_tables::is_non_eval_builtin_macro(name)
}

pub(super) fn is_known_expr_macro_name(name: &str) -> bool {
    crate::std_tables::std_format_macro_fmt_arg_index(name).is_some()
        || matches!(name, "dbg" | "vec" | "matches")
}

pub(super) fn enclosing_macro_call_name(
    tree: &SyntaxTree,
    src: &str,
    ancestors: &[u32],
) -> Option<String> {
    let mc = ancestors
        .iter()
        .copied()
        .find(|&a| tree.nodes[a as usize].kind == SyntaxKind::MACRO_CALL)?;
    let path = tree.find_child(mc, SyntaxKind::PATH)?;
    let mut last_ident: Option<String> = None;
    fn walk_path(tree: &SyntaxTree, src: &str, nid: u32, last: &mut Option<String>) {
        for &ch in &tree.nodes[nid as usize].children {
            match ch {
                crate::syntax_tree::Child::Tok(tid)
                    if tree.tokens[tid as usize].kind == SyntaxKind::IDENT =>
                {
                    *last = Some(tree.tok_text(src, tid).to_owned());
                }
                crate::syntax_tree::Child::Node(cid) => walk_path(tree, src, cid, last),
                _ => {}
            }
        }
    }
    walk_path(tree, src, path, &mut last_ident);
    last_ident
}

pub(super) fn extract_cfg_expr_from_attr(attr_text: &str) -> Option<&str> {
    let s = attr_text.trim().strip_prefix('#')?;
    let s = s.strip_prefix('!').unwrap_or(s).trim_start();
    let inner_brack = s.strip_prefix('[')?.strip_suffix(']')?.trim();
    let inner_brack = inner_brack
        .strip_prefix("::")
        .unwrap_or(inner_brack)
        .trim_start();
    let rest = inner_brack.strip_prefix("cfg")?.trim_start();
    let args = rest.strip_prefix('(')?.strip_suffix(')')?;
    Some(args.trim())
}

/// Pre-collect parent AST node IDs carrying an inactive `#[cfg(...)]` attribute once per tree.
/// Allocates zero heap memory when no inactive `#[cfg]` exists in the function (common case).
pub(super) fn collect_inactive_cfg_parents<F: Fn(&str) -> bool>(
    tree: &SyntaxTree,
    src: &str,
    is_cfg_active: &F,
) -> FxHashSet<u32> {
    let mut inactive = FxHashSet::default();
    for (nid, nd) in tree.nodes.iter().enumerate() {
        if nd.kind == SyntaxKind::ATTR
            && let Some(cfg_expr) = extract_cfg_expr_from_attr(tree.node_text(src, nid as u32))
            && !is_cfg_active(cfg_expr)
            && nd.parent != u32::MAX
        {
            inactive.insert(nd.parent);
        }
    }
    inactive
}

pub(super) fn ancestor_has_inactive_cfg<F: Fn(&str) -> bool>(
    tree: &SyntaxTree,
    src: &str,
    ancestors: &[u32],
    inactive_cfg_parents: Option<&FxHashSet<u32>>,
    is_cfg_active: &F,
) -> bool {
    if let Some(set) = inactive_cfg_parents {
        return !set.is_empty() && ancestors.iter().any(|a| set.contains(a));
    }
    for &a in ancestors {
        for child in tree.child_nodes(a) {
            if tree.nodes[child as usize].kind == SyntaxKind::ATTR {
                let attr_text = tree.node_text(src, child);
                if let Some(cfg_expr) = extract_cfg_expr_from_attr(attr_text)
                    && !is_cfg_active(cfg_expr)
                {
                    return true;
                }
            }
        }
    }
    false
}

pub(super) fn classify_call_site_in_tree<F: Fn(&str) -> bool>(
    tree: &SyntaxTree,
    src: &str,
    abs_off: u32,
    outer_body_start: Option<u32>,
    inactive_cfg_parents: Option<&FxHashSet<u32>>,
    is_cfg_active: &F,
) -> OutgoingCallSiteKind {
    let Some(tok_id) = tree.find_token_at(abs_off) else {
        return OutgoingCallSiteKind::NonCall;
    };
    let ancestors = tree.ancestors(tree.tokens[tok_id as usize].parent);
    if ancestors.is_empty() {
        return OutgoingCallSiteKind::NonCall;
    }
    if matches!(tree.nodes[ancestors[0] as usize].kind, SyntaxKind::NAME) {
        return OutgoingCallSiteKind::NonCall;
    }
    // Skip calls inside nested `fn inner() { ... }` items belonging to a different callable body!
    if let Some(body_s) = outer_body_start
        && ancestors.iter().any(|&a| {
            let n = &tree.nodes[a as usize];
            n.kind == SyntaxKind::FN && n.byte_start != u32::MAX && n.byte_start >= body_s
        })
    {
        return OutgoingCallSiteKind::NonCall;
    }
    let mut site_kind = OutgoingCallSiteKind::NonCall;
    for &a in &ancestors {
        let k = tree.nodes[a as usize].kind;
        if matches!(
            k,
            SyntaxKind::ATTR
                | SyntaxKind::USE_TREE
                | SyntaxKind::EXTERN_CRATE
                | SyntaxKind::TUPLE_STRUCT_PAT
                | SyntaxKind::RECORD_PAT
                | SyntaxKind::IDENT_PAT
                | SyntaxKind::PATH_TYPE
                | SyntaxKind::FN_PTR_TYPE
                | SyntaxKind::TYPE_BOUND
                | SyntaxKind::PARAM
        ) {
            return OutgoingCallSiteKind::NonCall;
        }
        if matches!(k, SyntaxKind::TOKEN_TREE | SyntaxKind::MACRO_CALL) {
            let mac_name = enclosing_macro_call_name(tree, src, &ancestors).unwrap_or_default();
            if is_non_eval_macro_name(&mac_name) {
                return OutgoingCallSiteKind::NonCall;
            }
            site_kind = if is_known_expr_macro_name(&mac_name) {
                OutgoingCallSiteKind::KnownExprMacroToken
            } else {
                OutgoingCallSiteKind::UnexpandedMacroToken
            };
            break;
        }
        if k == SyntaxKind::METHOD_CALL_EXPR
            && ancestors[0] != a
            && tree.nodes[ancestors[0] as usize].kind == SyntaxKind::NAME_REF
            && ancestors.get(1) == Some(&a)
        {
            site_kind = OutgoingCallSiteKind::MethodCall;
            break;
        }
        if k == SyntaxKind::ARG_LIST {
            return OutgoingCallSiteKind::NonCall;
        }
        if k == SyntaxKind::CALL_EXPR {
            if let Some(callee) = tree.first_non_attr_child(a)
                && ancestors.contains(&callee)
            {
                site_kind = OutgoingCallSiteKind::DirectCall;
                break;
            }
            return OutgoingCallSiteKind::NonCall;
        }
    }
    if matches!(site_kind, OutgoingCallSiteKind::NonCall) {
        return OutgoingCallSiteKind::NonCall;
    }
    if ancestor_has_inactive_cfg(tree, src, &ancestors, inactive_cfg_parents, is_cfg_active) {
        return OutgoingCallSiteKind::NonCall;
    }
    site_kind
}

impl NavEngine {
    /// Resolve the callable (`fn`) item at `byte_offset` for LSP `textDocument/prepareCallHierarchy`.
    pub fn prepare_call_hierarchy(
        &self,
        file: &Path,
        byte_offset: u32,
        src_override: Option<&str>,
    ) -> io::Result<Option<ResolvedDef>> {
        self.prepare_call_hierarchy_with_overlay(file, byte_offset, src_override, None)
    }

    pub fn prepare_call_hierarchy_with_overlay(
        &self,
        file: &Path,
        byte_offset: u32,
        src_override: Option<&str>,
        overlay: Option<&DirtyOverlay>,
    ) -> io::Result<Option<ResolvedDef>> {
        let loaded = self.resolve_file_overlay(file, src_override, overlay)?;
        let (crate_id, file_id, resolved_path, src, eff_overlay) = (
            loaded.crate_id,
            loaded.file_id,
            &loaded.resolved_path,
            &*loaded.src,
            loaded.overlay(),
        );
        let tree = SyntaxTree::build_for_offset(src, byte_offset);
        let analysis = analyze_cursor_in_tree(&tree, src, byte_offset);
        // Never bind a local variable or closure binding/call (e.g. `let f = |...|`, `f()`,
        // `let inner = || ...; inner()`) to an enclosing or same-named global function!
        if resolve_local_in_tree(&tree, src, byte_offset).is_some() {
            return Ok(None);
        }
        // Support nested `fn` declarations inside function bodies (`fn nested(n: i32) -> i32`)
        // as standalone call-hierarchy items, and refuse to fall through to global fns when ambiguous.
        match lookup_nested_fn_at_cursor(
            &tree,
            src,
            byte_offset,
            crate_id,
            self.world.crate_name(crate_id),
            resolved_path,
        ) {
            NestedFnLookup::Unique(nested_rd) => return Ok(Some(nested_rd)),
            NestedFnLookup::Ambiguous(_) => return Ok(None),
            NestedFnLookup::NotFound => {}
        }
        if analysis.target.is_some() {
            let resolution = self.resolve_cursor_target_with_confidence(
                &tree,
                crate_id,
                file_id,
                src,
                byte_offset,
                &analysis,
                eff_overlay,
                None,
            );
            // Refuse Fallback / Ambiguous guesses (e.g. `pending.measure()`, E0034 `a.same()`).
            if !matches!(
                resolution.confidence,
                ResolutionConfidence::Exact | ResolutionConfidence::Inferred
            ) {
                return Ok(None);
            }
            let mut loc_cache = EphemeralLineCache::default();
            let mut fn_defs = Vec::new();
            for id in resolution.defs {
                if let Some(rd) = self.format_resolved_def(id, eff_overlay, &mut loc_cache)
                    && rd.kind == "fn"
                {
                    fn_defs.push(rd);
                }
            }
            if fn_defs.len() == 1 {
                return Ok(fn_defs.into_iter().next());
            }
            return Ok(None);
        }
        // Fallback ONLY when cursor does not sit on an explicit symbol/call target: enclosing function.
        let mut loc_cache = EphemeralLineCache::default();
        if let Some(shard) = self.cache.get_shard(crate_id)
            && let Some(tree) = self.resolver.get_mod_tree(crate_id)
            && let Some(fn_def_idx) =
                tree.enclosing_fn_for_offset(&shard.view(), file_id, byte_offset)
        {
            return Ok(self.format_resolved_def(
                GlobalDefId {
                    crate_id,
                    local_def: fn_def_idx,
                },
                eff_overlay,
                &mut loc_cache,
            ));
        }
        Ok(None)
    }

    pub fn incoming_calls_for_def_with_overlay(
        &self,
        target_id: GlobalDefId,
        overlay: Option<&DirtyOverlay>,
        limit: usize,
    ) -> io::Result<Vec<IncomingCall>> {
        self.incoming_calls_report_for_def_with_overlay(target_id, overlay, limit)
            .map(|r| r.calls)
    }

    /// Compute incoming callers along with exact truncation & incompleteness metadata.
    pub fn incoming_calls_report_for_def_with_overlay(
        &self,
        target_id: GlobalDefId,
        overlay: Option<&DirtyOverlay>,
        limit: usize,
    ) -> io::Result<IncomingCallsReport> {
        let mut loc_cache = EphemeralLineCache::default();
        self.incoming_calls_report_for_def_with_overlay_cancel_cache(
            target_id,
            overlay,
            limit,
            None,
            &mut loc_cache,
        )
    }

    /// Start a cooperatively preemptible `callHierarchy/incomingCalls` job for a `GlobalDefId`.
    pub fn start_incoming_calls_job_for_def(
        &self,
        target_id: GlobalDefId,
        overlay: Option<&DirtyOverlay>,
        limit: usize,
        loc_cache: &mut EphemeralLineCache,
    ) -> io::Result<ResumableIncomingCallsJob> {
        let Some(target_def) = self.format_resolved_def(target_id, overlay, loc_cache) else {
            return Ok(ResumableIncomingCallsJob {
                cursor: None,
                ready: None,
                limit,
            });
        };
        let meta = self.extract_ref_meta(Some(target_id), &target_def.name, overlay);
        let candidates = self.run_stage1_prune(&meta);
        let module_super_files = self.module_super_ws_files(&meta);
        let cursor = Stage2Cursor::new(
            meta,
            Some(target_id),
            Some(target_def),
            candidates,
            module_super_files,
            overlay,
            Stage2Sink::IncomingCalls {
                by_caller: FxHashMap::default(),
                extra_callers: Vec::new(),
            },
        );
        Ok(ResumableIncomingCallsJob {
            cursor: Some(Box::new(cursor)),
            ready: None,
            limit,
        })
    }

    /// Start a cooperatively preemptible `callHierarchy/incomingCalls` job at `(file, byte_offset)`.
    pub fn start_incoming_calls_job(
        &self,
        file: &Path,
        byte_offset: u32,
        src_override: Option<&str>,
        overlay: Option<&DirtyOverlay>,
        limit: usize,
        loc_cache: &mut EphemeralLineCache,
    ) -> io::Result<ResumableIncomingCallsJob> {
        let Some(def) =
            self.prepare_call_hierarchy_with_overlay(file, byte_offset, src_override, overlay)?
        else {
            return Ok(ResumableIncomingCallsJob {
                cursor: None,
                ready: None,
                limit,
            });
        };
        if def.local_def == NESTED_FN_LOCAL_DEF {
            let calls = self.incoming_calls_for_nested_fn(
                file,
                byte_offset,
                src_override,
                overlay,
                &def,
                loc_cache,
            )?;
            return Ok(ResumableIncomingCallsJob {
                cursor: None,
                ready: Some(calls),
                limit,
            });
        }
        self.start_incoming_calls_job_for_def(
            GlobalDefId {
                crate_id: def.crate_id,
                local_def: def.local_def,
            },
            overlay,
            limit,
            loc_cache,
        )
    }

    /// Compute incoming callers streaming directly into caller buckets with cooperative cancellation
    /// and a caller-owned `EphemeralLineCache` (zero intermediate `RefHit` buffer or double reads).
    pub fn incoming_calls_report_for_def_with_overlay_cancel_cache(
        &self,
        target_id: GlobalDefId,
        overlay: Option<&DirtyOverlay>,
        limit: usize,
        cancel: Option<&AtomicBool>,
        loc_cache: &mut EphemeralLineCache,
    ) -> io::Result<IncomingCallsReport> {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Ok(IncomingCallsReport {
                calls: Vec::new(),
                truncated: true,
                incomplete: Vec::new(),
            });
        }
        let mut job =
            self.start_incoming_calls_job_for_def(target_id, overlay, limit, loc_cache)?;
        job.step(self, overlay, loc_cache, cancel, None);
        Ok(job.finish())
    }

    /// Compute incoming callers (`callHierarchy/incomingCalls`) for the function at `(file, byte_offset)`.
    pub fn incoming_calls(
        &self,
        file: &Path,
        byte_offset: u32,
        limit: usize,
    ) -> io::Result<Vec<IncomingCall>> {
        let mut loc_cache = EphemeralLineCache::default();
        self.incoming_calls_with_overlay_cancel_cache(
            file,
            byte_offset,
            None,
            None,
            limit,
            None,
            &mut loc_cache,
        )
    }

    /// Compute incoming callers for `(file, byte_offset)` with cooperative cancellation and shared line cache.
    #[allow(clippy::too_many_arguments)]
    pub fn incoming_calls_with_overlay_cancel_cache(
        &self,
        file: &Path,
        byte_offset: u32,
        src_override: Option<&str>,
        overlay: Option<&DirtyOverlay>,
        limit: usize,
        cancel: Option<&AtomicBool>,
        loc_cache: &mut EphemeralLineCache,
    ) -> io::Result<Vec<IncomingCall>> {
        let Some(def) =
            self.prepare_call_hierarchy_with_overlay(file, byte_offset, src_override, overlay)?
        else {
            return Ok(Vec::new());
        };
        if def.local_def == NESTED_FN_LOCAL_DEF {
            return self.incoming_calls_for_nested_fn(
                file,
                byte_offset,
                src_override,
                overlay,
                &def,
                loc_cache,
            );
        }
        self.incoming_calls_report_for_def_with_overlay_cancel_cache(
            GlobalDefId {
                crate_id: def.crate_id,
                local_def: def.local_def,
            },
            overlay,
            limit,
            cancel,
            loc_cache,
        )
        .map(|r| r.calls)
    }

    /// Compute incoming callers report for a nested `fn` resolved at 1-based `(line, col)`.
    pub fn incoming_calls_report_for_nested_at_position(
        &self,
        file: &Path,
        line: u32,
        col: u32,
        nested_def: &ResolvedDef,
        limit: usize,
    ) -> io::Result<IncomingCallsReport> {
        let (_, _, resolved_path) = self.locate_file(file)?;
        let src = fs::read_to_string(&resolved_path)?;
        let line_idx = LineIndex::new(&src);
        let byte_offset = line_idx.offset(line, col).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("invalid position {line}:{col}"),
            )
        })?;
        let mut loc_cache = EphemeralLineCache::default();
        let mut calls = self.incoming_calls_for_nested_fn(
            &resolved_path,
            byte_offset,
            Some(&src),
            None,
            nested_def,
            &mut loc_cache,
        )?;
        let truncated = limit > 0 && calls.len() > limit;
        if truncated {
            calls.truncate(limit);
        }
        Ok(IncomingCallsReport {
            calls,
            truncated,
            incomplete: Vec::new(),
        })
    }

    /// Compute outgoing callees report directly for a nested `fn`'s exact source span.
    pub fn outgoing_calls_report_for_nested_def(
        &self,
        nested_def: &ResolvedDef,
        limit: usize,
    ) -> io::Result<OutgoingCallsReport> {
        let (crate_id, file_id, resolved_path) =
            self.locate_file(Path::new(&nested_def.location.file))?;
        let src = fs::read_to_string(&resolved_path)?;
        let mut loc_cache = EphemeralLineCache::default();
        self.collect_outgoing_calls_in_span(
            (crate_id, file_id, &resolved_path, &src),
            (nested_def.location.byte_start, nested_def.location.byte_len),
            (None, limit, None),
            &mut loc_cache,
        )
    }

    /// Compute outgoing callees along with truncation, incompleteness, and unresolved call-site telemetry.
    pub fn outgoing_calls_report_for_def_with_overlay(
        &self,
        fn_gid: GlobalDefId,
        src_override: Option<&str>,
        overlay: Option<&DirtyOverlay>,
        limit: usize,
    ) -> io::Result<OutgoingCallsReport> {
        let mut loc_cache = EphemeralLineCache::default();
        self.outgoing_calls_report_for_def_with_overlay_cancel_cache(
            fn_gid,
            src_override,
            overlay,
            limit,
            None,
            &mut loc_cache,
        )
    }

    pub fn outgoing_calls_for_def_with_overlay(
        &self,
        fn_gid: GlobalDefId,
        src_override: Option<&str>,
        overlay: Option<&DirtyOverlay>,
        limit: usize,
    ) -> io::Result<Vec<OutgoingCall>> {
        self.outgoing_calls_report_for_def_with_overlay(fn_gid, src_override, overlay, limit)
            .map(|r| r.calls)
    }

    pub fn outgoing_calls_for_def_with_overlay_cancel_cache(
        &self,
        fn_gid: GlobalDefId,
        src_override: Option<&str>,
        overlay: Option<&DirtyOverlay>,
        limit: usize,
        cancel: Option<&AtomicBool>,
        loc_cache: &mut EphemeralLineCache,
    ) -> io::Result<Vec<OutgoingCall>> {
        self.outgoing_calls_report_for_def_with_overlay_cancel_cache(
            fn_gid,
            src_override,
            overlay,
            limit,
            cancel,
            loc_cache,
        )
        .map(|r| r.calls)
    }

    pub fn outgoing_calls_report_for_def_with_overlay_cancel_cache(
        &self,
        fn_gid: GlobalDefId,
        src_override: Option<&str>,
        overlay: Option<&DirtyOverlay>,
        limit: usize,
        cancel: Option<&AtomicBool>,
        loc_cache: &mut EphemeralLineCache,
    ) -> io::Result<OutgoingCallsReport> {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Ok(OutgoingCallsReport {
                calls: Vec::new(),
                truncated: true,
                incomplete: vec!["analysis_budget_exceeded".to_owned()],
                unresolved_count: 0,
            });
        }
        if is_overlay_def(fn_gid.local_def) {
            let Some(ov) = overlay else {
                return Ok(OutgoingCallsReport::default());
            };
            let Some((of, odef)) = ov.get_def(fn_gid) else {
                return Ok(OutgoingCallsReport::default());
            };
            let src = src_override.unwrap_or(&of.src);
            return self.collect_outgoing_calls_in_span(
                (of.crate_id, of.file_id, &of.path, src),
                (odef.span_start, odef.span_len),
                (overlay, limit, cancel),
                loc_cache,
            );
        }
        let Some(shard) = self.cache.get_shard(fn_gid.crate_id) else {
            return Ok(OutgoingCallsReport::default());
        };
        let view = shard.view();
        let Some(fn_rec) = view.defs().get(fn_gid.local_def as usize) else {
            return Ok(OutgoingCallsReport::default());
        };
        let file_id = fn_rec.file_id;
        let file_path = PathBuf::from(view.file_path(file_id));
        let owned;
        let src = match src_override {
            Some(s) => s,
            None => {
                owned = fs::read_to_string(&file_path)?;
                &owned
            }
        };
        self.collect_outgoing_calls_in_span(
            (fn_gid.crate_id, file_id, &file_path, src),
            (fn_rec.span_start, fn_rec.span_len),
            (overlay, limit, cancel),
            loc_cache,
        )
    }

    /// Compute outgoing callees (`callHierarchy/outgoingCalls`) by parsing ONLY the target fn body.
    pub fn outgoing_calls(
        &self,
        file: &Path,
        byte_offset: u32,
        src_override: Option<&str>,
        limit: usize,
    ) -> io::Result<Vec<OutgoingCall>> {
        let mut loc_cache = EphemeralLineCache::default();
        self.outgoing_calls_with_overlay_cancel_cache(
            file,
            byte_offset,
            src_override,
            None,
            limit,
            None,
            &mut loc_cache,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn outgoing_calls_with_overlay_cancel_cache(
        &self,
        file: &Path,
        byte_offset: u32,
        src_override: Option<&str>,
        overlay: Option<&DirtyOverlay>,
        limit: usize,
        cancel: Option<&AtomicBool>,
        loc_cache: &mut EphemeralLineCache,
    ) -> io::Result<Vec<OutgoingCall>> {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Ok(Vec::new());
        }
        let (crate_id, file_id, resolved_path) = self.locate_file(file)?;
        let owned;
        let src = match src_override {
            Some(s) => s,
            None => {
                owned = fs::read_to_string(&resolved_path)?;
                &owned
            }
        };
        let Some(shard) = self.cache.get_shard(crate_id) else {
            return Ok(Vec::new());
        };
        let Some(tree) = self.resolver.get_mod_tree(crate_id) else {
            return Ok(Vec::new());
        };
        let view = shard.view();
        let enclosing_fn_idx = tree.enclosing_fn_for_offset(&view, file_id, byte_offset);
        // If cursor sits on a nested `fn` inside a function body, scan ONLY that nested `fn`'s
        // own span instead of the outer enclosing function's body! Skip the extra file parse when
        // the enclosing function body cannot possibly contain a nested `fn` item.
        let maybe_nested_fn = match enclosing_fn_idx {
            Some(fn_idx) => {
                let fn_rec = &view.defs()[fn_idx as usize];
                let s = (fn_rec.span_start as usize).min(src.len());
                let e = fn_rec
                    .span_start
                    .saturating_add(fn_rec.span_len)
                    .min(src.len() as u32) as usize;
                src.get(s..e)
                    .and_then(|sl| sl.find('{').map(|b| &sl[b..]))
                    .is_some_and(|body| body.contains("fn"))
            }
            None => true,
        };
        if maybe_nested_fn {
            let stree = SyntaxTree::build_for_offset(src, byte_offset);
            if let Some(nested) = find_nested_fn_def_at_cursor(
                &stree,
                src,
                byte_offset,
                crate_id,
                self.world.crate_name(crate_id),
                &resolved_path,
            ) {
                return self
                    .collect_outgoing_calls_in_span(
                        (crate_id, file_id, &resolved_path, src),
                        (nested.location.byte_start, nested.location.byte_len),
                        (overlay, limit, cancel),
                        loc_cache,
                    )
                    .map(|r| r.calls);
            }
        }
        let Some(fn_idx) = enclosing_fn_idx else {
            return Ok(Vec::new());
        };
        let fn_rec = &view.defs()[fn_idx as usize];
        self.collect_outgoing_calls_in_span(
            (crate_id, file_id, &resolved_path, src),
            (fn_rec.span_start, fn_rec.span_len),
            (overlay, limit, cancel),
            loc_cache,
        )
        .map(|r| r.calls)
    }

    pub(super) fn collect_outgoing_calls_in_span(
        &self,
        file: (u16, u16, &Path, &str),
        span: (u32, u32),
        opts: (Option<&DirtyOverlay>, usize, Option<&AtomicBool>),
        loc_cache: &mut EphemeralLineCache,
    ) -> io::Result<OutgoingCallsReport> {
        let (crate_id, file_id, resolved_path, src) = file;
        let (span_start, span_len) = span;
        let (overlay, limit, cancel) = opts;
        let start = (span_start as usize).min(src.len());
        let end = span_start.saturating_add(span_len).min(src.len() as u32) as usize;
        if start >= end {
            return Ok(OutgoingCallsReport::default());
        }
        let slice = &src[start..end];
        let Some(brace_rel) = slice.find('{') else {
            return Ok(OutgoingCallsReport::default());
        };
        let body_start = start + brace_rel;
        let body_src = &src[body_start..end];
        let lexed = LexedStr::new(Edition::Edition2024, body_src);
        let tree = self.resolver.build_syntax_tree_for_range(
            crate_id,
            file_id,
            src,
            body_start as u32,
            end as u32,
            4,
            false,
            overlay,
        );

        // Run Tier 2 ONCE for the entire function body so every `.method(...)` call inside this
        // function resolves in O(1) from `t2_once.method_calls` instead of re-inferring per call!
        let t2_once = self
            .scope_context_at(crate_id, file_id, body_start as u32, overlay)
            .and_then(|(from_mod, inline_path, enclosing_item)| {
                tier2::analyze_fn_range_in_tree(
                    &tree,
                    &self.resolver,
                    overlay,
                    tier2::Tier2Scope {
                        crate_id,
                        from_mod,
                        inline_path: &inline_path,
                        enclosing_item,
                        src,
                    },
                    body_start as u32,
                    (body_start as u32, end as u32),
                )
            });

        // Scan tokens for `ident(` and `.method(` call sites inside this single function body!
        let mut by_callee: FxHashMap<GlobalDefId, (ResolvedDef, Vec<Location>)> =
            FxHashMap::default();
        let mut by_nested_callee: FxHashMap<u32, (ResolvedDef, Vec<Location>)> =
            FxHashMap::default();
        let mut incomplete_set: FxHashSet<&'static str> = FxHashSet::default();
        let host_cfg = rsym_cfg::CfgOptions::host_fallback();
        let inactive_cfg_parents = collect_inactive_cfg_parents(&tree, src, &|expr| {
            self.is_cfg_expr_active_for_crate(crate_id, expr, &host_cfg)
        });
        let mut fn_local_toks_cache: Option<(u32, Vec<u64>)> = None;
        let mut is_local_at_offset = |abs_off: u32| -> bool {
            let Some(tid) = tree.find_token_at(abs_off) else {
                return false;
            };
            let tok = tree.tokens[tid as usize];
            if !matches!(tok.kind, SyntaxKind::IDENT | SyntaxKind::SELF_KW) {
                return false;
            }
            let Some(fn_node) = tree.enclosing_fn(tok.parent) else {
                return false;
            };
            if let Some(fn_name_node) = tree.find_child(fn_node, SyntaxKind::NAME)
                && tok.parent == fn_name_node
            {
                return false;
            }
            let bits = match &mut fn_local_toks_cache {
                Some((cached_fn, b)) if *cached_fn == fn_node => b.as_slice(),
                slot => {
                    let built = collect_local_token_ids_in_fn(&tree, src, fn_node);
                    slot.insert((fn_node, built)).1.as_slice()
                }
            };
            bits.get((tid as usize) >> 6)
                .is_some_and(|&w| (w & (1u64 << (tid & 63))) != 0)
        };
        let mut unresolved_count = 0usize;
        let mut truncated = false;
        let n = lexed.len();
        let body_has_nested_fn = (0..n).any(|idx| lexed.kind(idx) == SyntaxKind::FN_KW);
        let self_is_nested_fn = tree.find_token_at(body_start as u32).is_some_and(|tid| {
            tree.ancestors(tree.tokens[tid as usize].parent)
                .iter()
                .filter(|&&a| tree.nodes[a as usize].kind == SyntaxKind::FN)
                .count()
                >= 2
        });
        let can_resolve_nested_fn = body_has_nested_fn || self_is_nested_fn;
        let nested_fn_body_start = body_has_nested_fn.then_some(body_start as u32);
        for i in 0..n {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                truncated = true;
                incomplete_set.insert("analysis_budget_exceeded");
                break;
            }
            if lexed.kind(i) != SyntaxKind::IDENT {
                continue;
            }
            // Look ahead skipping whitespace/comments/turbofish `::<...>`/closing `)` for `(`.
            let mut j = i + 1;
            while j < n && matches!(lexed.kind(j), SyntaxKind::WHITESPACE | SyntaxKind::COMMENT) {
                j += 1;
            }
            // Detect unexpanded user macro invocations `my_macro!(...)` inside this function body!
            if j < n && lexed.kind(j) == SyntaxKind::BANG {
                let mac_tok_range = lexed.text_range(i);
                let mac_abs_off = (body_start + mac_tok_range.start) as u32;
                let mac_name = strip_raw_ident(lexed.text(i));
                if !is_non_eval_macro_name(mac_name) && !is_known_expr_macro_name(mac_name) {
                    let is_active_here = tree.find_token_at(mac_abs_off).is_some_and(|tid| {
                        let ancs = tree.ancestors(tree.tokens[tid as usize].parent);
                        let in_nested_fn = body_has_nested_fn
                            && ancs.iter().any(|&a| {
                                let nd = &tree.nodes[a as usize];
                                nd.kind == SyntaxKind::FN
                                    && nd.byte_start != u32::MAX
                                    && nd.byte_start >= body_start as u32
                            });
                        let in_macro_rules = ancs.iter().any(|&a| {
                            matches!(
                                tree.nodes[a as usize].kind,
                                SyntaxKind::MACRO_RULES | SyntaxKind::ATTR | SyntaxKind::TOKEN_TREE
                            )
                        });
                        !in_nested_fn
                            && !in_macro_rules
                            && !ancestor_has_inactive_cfg(
                                &tree,
                                src,
                                &ancs,
                                Some(&inactive_cfg_parents),
                                &|expr| {
                                    self.is_cfg_expr_active_for_crate(crate_id, expr, &host_cfg)
                                },
                            )
                    });
                    if is_active_here {
                        unresolved_count += 1;
                        incomplete_set.insert("macro_unexpanded");
                    }
                }
                continue;
            }
            let is_call = if j < n && lexed.kind(j) == SyntaxKind::L_PAREN {
                true
            } else if j < n && lexed.kind(j) == SyntaxKind::R_PAREN {
                // Parenthesized callee: `(helper)()`, `(f)()`, `((helper))()`
                let mut m = j;
                while m < n
                    && matches!(
                        lexed.kind(m),
                        SyntaxKind::R_PAREN | SyntaxKind::WHITESPACE | SyntaxKind::COMMENT
                    )
                {
                    m += 1;
                }
                m < n && lexed.kind(m) == SyntaxKind::L_PAREN
            } else if j + 1 < n
                && lexed.kind(j) == SyntaxKind::COLON
                && lexed.kind(j + 1) == SyntaxKind::COLON
            {
                // Turbofish `foo::<T>(`
                let mut k = j + 2;
                let mut depth = 0i32;
                let mut found_paren = false;
                while k < n {
                    match lexed.kind(k) {
                        SyntaxKind::L_ANGLE => depth += 1,
                        SyntaxKind::R_ANGLE => {
                            depth -= 1;
                            if depth == 0 {
                                let mut m = k + 1;
                                while m < n
                                    && matches!(
                                        lexed.kind(m),
                                        SyntaxKind::WHITESPACE
                                            | SyntaxKind::COMMENT
                                            | SyntaxKind::R_PAREN
                                    )
                                {
                                    m += 1;
                                }
                                found_paren = m < n && lexed.kind(m) == SyntaxKind::L_PAREN;
                                break;
                            }
                        }
                        SyntaxKind::SEMICOLON | SyntaxKind::L_CURLY | SyntaxKind::R_CURLY => break,
                        _ => {}
                    }
                    k += 1;
                }
                found_paren
            } else {
                false
            };
            if !is_call {
                continue;
            }

            let tok_range = lexed.text_range(i);
            let abs_off = (body_start + tok_range.start) as u32;
            let tok_len = (tok_range.end - tok_range.start) as u32;

            // Classify call-site AST shape so attributes (`#[cfg(...)]`), inactive cfg blocks,
            // nested `fn inner() {}`, patterns (`Some(x)`), non-eval/unknown macros, and types
            // (`Fn(u32)`) are skipped in one pass.
            let site_kind = classify_call_site_in_tree(
                &tree,
                src,
                abs_off,
                nested_fn_body_start,
                Some(&inactive_cfg_parents),
                &|expr| self.is_cfg_expr_active_for_crate(crate_id, expr, &host_cfg),
            );
            if matches!(
                site_kind,
                OutgoingCallSiteKind::NonCall | OutgoingCallSiteKind::UnexpandedMacroToken
            ) {
                continue;
            }

            let mut resolved_fn: Option<GlobalDefId> = None;
            let mut resolved_fn_is_verified = false;
            let mut resolved_nested: Option<ResolvedDef> = None;
            if let Some(ref t2) = t2_once
                && let Some((rty, hit_opt)) = t2.method_calls.get(&abs_off)
            {
                if let Some(hit) = hit_opt {
                    if hit.ambiguous_defs.len() >= 2 {
                        unresolved_count += 1;
                        incomplete_set.insert("ambiguous_target");
                    } else {
                        resolved_fn = Some(hit.method_def);
                    }
                } else {
                    unresolved_count += 1;
                    let rty_unknown = rty.head_name().is_none_or(|h| h.is_empty() || h == "_");
                    if rty_unknown {
                        incomplete_set.insert("receiver_type_unresolved");
                    } else if rty.is_dyn_trait {
                        incomplete_set.insert("dynamic_dispatch");
                    } else {
                        incomplete_set.insert("unresolved_method_call");
                    }
                }
            } else {
                let analysis = analyze_cursor_in_tree(&tree, src, abs_off);
                match analysis.target {
                    Some(CursorTarget::DefName { .. }) => continue,
                    Some(CursorTarget::MethodCall { .. }) => {
                        unresolved_count += 1;
                        incomplete_set.insert("receiver_type_unresolved");
                    }
                    _ => {
                        // Check local fn-ptr / closure bindings BEFORE global functions so
                        // `fn param(helper: fn()) { helper(); }` and `let helper = || ...; helper();`
                        // report `dynamic_dispatch` instead of a false edge to global `fn helper()`!
                        let is_unqualified_path = matches!(
                            analysis.target,
                            Some(CursorTarget::Path {
                                ref segments,
                                is_global: false,
                            }) if segments.len() == 1
                        );
                        let mut local_checked = false;
                        if is_unqualified_path
                            && matches!(site_kind, OutgoingCallSiteKind::DirectCall)
                        {
                            local_checked = true;
                            if is_local_at_offset(abs_off) {
                                unresolved_count += 1;
                                incomplete_set.insert("dynamic_dispatch");
                                continue;
                            }
                        }
                        let nested_lookup = if can_resolve_nested_fn && is_unqualified_path {
                            lookup_nested_fn_at_cursor(
                                &tree,
                                src,
                                abs_off,
                                crate_id,
                                self.world.crate_name(crate_id),
                                resolved_path,
                            )
                        } else {
                            NestedFnLookup::NotFound
                        };
                        match nested_lookup {
                            NestedFnLookup::Unique(nested_rd) => {
                                resolved_nested = Some(nested_rd);
                            }
                            NestedFnLookup::Ambiguous(_) => {
                                unresolved_count += 1;
                                incomplete_set.insert("ambiguous_target");
                            }
                            NestedFnLookup::NotFound => {
                                let resolution = self.resolve_cursor_target_with_confidence(
                                    &tree,
                                    crate_id,
                                    file_id,
                                    src,
                                    abs_off,
                                    &analysis,
                                    overlay,
                                    t2_once.as_ref(),
                                );
                                let mut first_fn: Option<GlobalDefId> = None;
                                let mut fn_count = 0usize;
                                let mut first_ctor: Option<GlobalDefId> = None;
                                let mut ctor_count = 0usize;
                                let mut has_ctor = false;
                                for &gid in &resolution.defs {
                                    match self.resolver.def_kind(gid, overlay) {
                                        Some(DefKind::Fn) => {
                                            if first_fn.is_none() {
                                                first_fn = Some(gid);
                                            }
                                            fn_count += 1;
                                        }
                                        Some(DefKind::Struct | DefKind::Variant) => {
                                            has_ctor = true;
                                            if matches!(site_kind, OutgoingCallSiteKind::DirectCall)
                                                && self.resolver.def_info(gid, overlay).is_some_and(
                                                    |info| info.signature.contains('('),
                                                )
                                            {
                                                if first_ctor.is_none() {
                                                    first_ctor = Some(gid);
                                                }
                                                ctor_count += 1;
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                                match resolution.confidence {
                                    ResolutionConfidence::Exact
                                    | ResolutionConfidence::Inferred => {
                                        if let Some(gid) = first_fn {
                                            resolved_fn = Some(gid);
                                            resolved_fn_is_verified = true;
                                        } else if ctor_count == 1
                                            && let Some(gid) = first_ctor
                                        {
                                            // Verified callable tuple constructor (`Ok`, `Some`, `Err`, tuple struct).
                                            resolved_fn = Some(gid);
                                            resolved_fn_is_verified = true;
                                        } else if !has_ctor
                                            && matches!(site_kind, OutgoingCallSiteKind::DirectCall)
                                        {
                                            unresolved_count += 1;
                                            if !local_checked && is_local_at_offset(abs_off) {
                                                incomplete_set.insert("dynamic_dispatch");
                                            } else {
                                                incomplete_set.insert("unresolved_call");
                                            }
                                        }
                                    }
                                    ResolutionConfidence::Ambiguous => {
                                        if fn_count == 1
                                            && let Some(gid) = first_fn
                                        {
                                            resolved_fn = Some(gid);
                                            resolved_fn_is_verified = true;
                                        } else if !has_ctor
                                            && matches!(site_kind, OutgoingCallSiteKind::DirectCall)
                                        {
                                            unresolved_count += 1;
                                            incomplete_set.insert("ambiguous_target");
                                        }
                                    }
                                    ResolutionConfidence::Fallback => {
                                        if matches!(site_kind, OutgoingCallSiteKind::DirectCall) {
                                            unresolved_count += 1;
                                            if !local_checked && is_local_at_offset(abs_off) {
                                                incomplete_set.insert("dynamic_dispatch");
                                            } else {
                                                incomplete_set.insert("unresolved_call");
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if let Some(nested_def) = resolved_nested {
                let site =
                    loc_cache.format_location(&resolved_path.to_string_lossy(), abs_off, tok_len);
                let key = nested_def.location.byte_start;
                if let Some((_, sites)) = by_nested_callee.get_mut(&key) {
                    sites.push(site);
                } else if limit == 0 || by_callee.len() + by_nested_callee.len() < limit {
                    by_nested_callee.insert(key, (nested_def, vec![site]));
                } else {
                    truncated = true;
                    break;
                }
            } else if let Some(gid) = resolved_fn
                && (resolved_fn_is_verified
                    || self.resolver.def_kind(gid, overlay) == Some(DefKind::Fn))
            {
                let site =
                    loc_cache.format_location(&resolved_path.to_string_lossy(), abs_off, tok_len);
                if let Some((_, sites)) = by_callee.get_mut(&gid) {
                    sites.push(site);
                } else {
                    if limit > 0 && by_callee.len() + by_nested_callee.len() >= limit {
                        truncated = true;
                        break;
                    }
                    if let Some(callee_def) = self.format_resolved_def(gid, overlay, loc_cache) {
                        by_callee.insert(gid, (callee_def, vec![site]));
                    }
                }
            }
        }

        let mut out: Vec<OutgoingCall> = by_callee
            .into_values()
            .chain(by_nested_callee.into_values())
            .map(|(callee, call_sites)| OutgoingCall { callee, call_sites })
            .collect();
        rsym_store::sort_unstable_by_cmp(&mut out, |a, b| {
            a.callee
                .location
                .file
                .cmp(&b.callee.location.file)
                .then_with(|| a.callee.location.line.cmp(&b.callee.location.line))
        });
        let mut incomplete: Vec<String> = incomplete_set.into_iter().map(str::to_owned).collect();
        incomplete.sort();
        Ok(OutgoingCallsReport {
            calls: out,
            truncated,
            incomplete,
            unresolved_count,
        })
    }

    /// Resolve a `macro_rules!` definition by path at `byte_off` and return its
    /// `(file_path, full_src, def_byte_start, def_byte_len)`.
    pub(super) fn resolve_macro_rules_def_src(
        &self,
        loc: (u16, u16, u32),
        mac: (&[String], bool),
        overlay: Option<&DirtyOverlay>,
        loc_cache: &mut EphemeralLineCache,
    ) -> Option<(String, String, u32, u32)> {
        let (crate_id, file_id, byte_off) = loc;
        let (mac_segs, is_global) = mac;
        if mac_segs.is_empty() {
            return None;
        }
        let (from_mod, inline_path, enclosing_item) =
            self.scope_context_at(crate_id, file_id, byte_off, overlay)?;
        let seg_refs: Vec<&str> = mac_segs.iter().map(String::as_str).collect();
        let defs = self.resolver.resolve_path_with_overlay(
            crate_id,
            from_mod,
            &inline_path,
            enclosing_item,
            &seg_refs,
            is_global,
            0,
            overlay,
        );
        for d in defs {
            let Some(info) = self.resolver.def_info(d, overlay) else {
                continue;
            };
            if info.kind != DefKind::MacroRules {
                continue;
            }
            if is_overlay_def(d.local_def) {
                if let Some(ov) = overlay
                    && let Some((of, od)) = ov.get_def(d)
                {
                    return Some((
                        of.path.to_string_lossy().into_owned(),
                        of.src.to_string(),
                        od.span_start,
                        od.span_len,
                    ));
                }
                continue;
            }
            let shard = self.cache.get_shard(d.crate_id)?;
            let view = shard.view();
            let drec = view.defs().get(d.local_def as usize)?;
            let fpath = view.file_path(drec.file_id).to_owned();
            if let Some(ov) = overlay
                && let Some(of) = ov
                    .all_files()
                    .find(|of| of.crate_id == d.crate_id && of.file_id == drec.file_id)
            {
                return Some((fpath, of.src.to_string(), drec.span_start, drec.span_len));
            }
            let src = loc_cache.get_or_load(&fpath).map(|(s, _)| s.to_string())?;
            return Some((fpath, src, drec.span_start, drec.span_len));
        }
        None
    }

    /// Expand the enclosing `macro_rules!` invocation at `call_off` and check whether it expands
    /// into a genuine direct/UFCS call to `target_ident` (outside nested `fn` items).
    pub(super) fn macro_call_invokes_target_ident(
        &self,
        loc: (u16, u16, &str),
        tree: &SyntaxTree,
        call: (u32, &str),
        overlay: Option<&DirtyOverlay>,
        loc_cache: &mut EphemeralLineCache,
    ) -> bool {
        let (crate_id, file_id, src) = loc;
        let (call_off, target_ident) = call;
        let Some(mc_info) = extract_macro_call_at_offset(tree, src, call_off) else {
            return false;
        };
        let Some((_, def_src, def_start, def_len)) = self.resolve_macro_rules_def_src(
            (crate_id, file_id, mc_info.mc_start),
            (&mc_info.mac_segs, mc_info.is_global),
            overlay,
            loc_cache,
        ) else {
            return false;
        };
        let Some(expanded) =
            parse_and_expand_macro_rules_call(&def_src, def_start, def_len, &mc_info.arg_toks)
        else {
            return false;
        };
        expanded_toks_contain_top_level_call(&expanded, target_ident)
    }

    /// Scan item-level `macro_rules!` invocations in `file_src` mentioning `target_ident` and
    /// return any macro-generated caller functions (`fn caller() { callee() }`, `fn $id() { $id() }`)
    /// as [`IncomingCall`] entries.
    pub(super) fn collect_item_macro_incoming_callers(
        &self,
        file: (u16, u16, &str, &str),
        target: (&str, Option<&ResolvedDef>),
        overlay: Option<&DirtyOverlay>,
        loc_cache: &mut EphemeralLineCache,
    ) -> Vec<IncomingCall> {
        let (crate_id, file_id, file_path, file_src) = file;
        let (target_ident, target_def) = target;
        let mut out = Vec::new();
        if !file_src.contains('!') || !file_src.contains(target_ident) {
            return out;
        }
        let tree = SyntaxTree::build_for_range(file_src, 0, 0, 0);
        let call_lidx = LineIndex::new(file_src);
        let crate_name = self.world.crate_name(crate_id).to_owned();
        let target_norm = strip_raw_ident(target_ident);

        for (nid, node) in tree.nodes.iter().enumerate() {
            if node.kind != SyntaxKind::MACRO_CALL
                || node.byte_start == u32::MAX
                || node.byte_end <= node.byte_start
            {
                continue;
            }
            // Only top-level / module-level macro calls (not inside a fn body).
            if tree.ancestors(node.parent).iter().any(|&a| {
                matches!(
                    tree.nodes[a as usize].kind,
                    SyntaxKind::FN | SyntaxKind::BLOCK_EXPR
                )
            }) {
                continue;
            }
            let Some(mc_slice) = file_src.get(node.byte_start as usize..node.byte_end as usize)
            else {
                continue;
            };
            if !mc_slice.contains(target_norm) {
                continue;
            }
            // Skip the macro call that defines the target itself (e.g. `define!(callee)`).
            if let Some(td) = target_def
                && td.location.file == file_path
                && td.location.byte_start == node.byte_start
            {
                continue;
            }
            let Some(mc_info) = extract_macro_call_from_node(&tree, file_src, nid as u32) else {
                continue;
            };
            let Some((def_file, def_src, def_start, def_len)) = self.resolve_macro_rules_def_src(
                (crate_id, file_id, mc_info.mc_start),
                (&mc_info.mac_segs, mc_info.is_global),
                overlay,
                loc_cache,
            ) else {
                continue;
            };
            let Some(expanded) =
                parse_and_expand_macro_rules_call(&def_src, def_start, def_len, &mc_info.arg_toks)
            else {
                continue;
            };
            let def_lidx = LineIndex::new(&def_src);
            for gen_fn in extract_expanded_fn_callers(&expanded, target_norm) {
                let (site_s, site_e) = gen_fn
                    .call_site_in_call_file
                    .unwrap_or((mc_info.mc_start, mc_info.mc_end));
                let (sl, sc) = call_lidx.line_col(site_s);
                let (el, ec) = call_lidx.line_col(site_e);
                let call_loc = Location {
                    file: file_path.to_owned(),
                    line: sl,
                    col: sc,
                    end_line: el,
                    end_col: ec,
                    byte_start: site_s,
                    byte_len: site_e.saturating_sub(site_s),
                };

                if gen_fn.name_from_call_site {
                    let (fl, fc) = call_lidx.line_col(mc_info.mc_start);
                    let (fel, fec) = call_lidx.line_col(mc_info.mc_end);
                    let caller_def = ResolvedDef {
                        crate_name: crate_name.clone(),
                        crate_id,
                        local_def: NESTED_FN_LOCAL_DEF,
                        name: gen_fn.name.clone(),
                        kind: "fn".to_owned(),
                        visibility: String::new(),
                        signature: format!("fn {}()", gen_fn.name),
                        module_path: "crate".to_owned(),
                        location: Location {
                            file: file_path.to_owned(),
                            line: fl,
                            col: fc,
                            end_line: fel,
                            end_col: fec,
                            byte_start: mc_info.mc_start,
                            byte_len: mc_info.mc_end.saturating_sub(mc_info.mc_start),
                        },
                    };
                    out.push(IncomingCall {
                        caller: caller_def,
                        call_sites: vec![call_loc],
                    });
                } else {
                    // Macro-defined literal function name (`fn caller()`): emit BOTH the call-site
                    // macro prefix (`call!`) AND the macro definition name token (`caller` in `foo.rs`).
                    let (pl, pc) = call_lidx.line_col(mc_info.mc_start);
                    let (pel, pec) = call_lidx.line_col(mc_info.bang_end);
                    let call_site_def = ResolvedDef {
                        crate_name: crate_name.clone(),
                        crate_id,
                        local_def: NESTED_FN_LOCAL_DEF,
                        name: gen_fn.name.clone(),
                        kind: "fn".to_owned(),
                        visibility: String::new(),
                        signature: format!("fn {}()", gen_fn.name),
                        module_path: "crate".to_owned(),
                        location: Location {
                            file: file_path.to_owned(),
                            line: pl,
                            col: pc,
                            end_line: pel,
                            end_col: pec,
                            byte_start: mc_info.mc_start,
                            byte_len: mc_info.bang_end.saturating_sub(mc_info.mc_start),
                        },
                    };
                    out.push(IncomingCall {
                        caller: call_site_def,
                        call_sites: vec![call_loc.clone()],
                    });

                    let (dl, dc) = def_lidx.line_col(gen_fn.name_start);
                    let (del, dec) = def_lidx.line_col(gen_fn.name_end);
                    let def_site_def = ResolvedDef {
                        crate_name: crate_name.clone(),
                        crate_id,
                        local_def: NESTED_FN_LOCAL_DEF,
                        name: gen_fn.name.clone(),
                        kind: "fn".to_owned(),
                        visibility: String::new(),
                        signature: format!("fn {}()", gen_fn.name),
                        module_path: "crate".to_owned(),
                        location: Location {
                            file: def_file.clone(),
                            line: dl,
                            col: dc,
                            end_line: del,
                            end_col: dec,
                            byte_start: gen_fn.name_start,
                            byte_len: gen_fn.name_end.saturating_sub(gen_fn.name_start),
                        },
                    };
                    out.push(IncomingCall {
                        caller: def_site_def,
                        call_sites: vec![call_loc],
                    });
                }
            }
        }
        out
    }

    /// Analyze a `MACRO_CALL` inside a function body for exit-point (`return` / `fn`) references.
    pub(super) fn analyze_macro_call_exit_points(
        &self,
        loc: (u16, u16, &str),
        tree: &SyntaxTree,
        mc: (u32, Option<u32>),
        overlay: Option<&DirtyOverlay>,
        loc_cache: &mut EphemeralLineCache,
    ) -> Option<MacroExitAnalysis> {
        let (crate_id, file_id, src) = loc;
        let (mc_nid, cursor_ret_start) = mc;
        let mc_info = extract_macro_call_from_node(tree, src, mc_nid)?;
        let (def_file, def_src, def_start, def_len) = self.resolve_macro_rules_def_src(
            (crate_id, file_id, mc_info.mc_start),
            (&mc_info.mac_segs, mc_info.is_global),
            overlay,
            loc_cache,
        )?;
        let expanded =
            parse_and_expand_macro_rules_call(&def_src, def_start, def_len, &mc_info.arg_toks)?;
        let (fn_kws, exits_enclosing, diverges) =
            analyze_expanded_exit_points(&expanded, cursor_ret_start);
        let nested_fn_kws = fn_kws
            .into_iter()
            .map(|(s, e)| (def_file.clone(), s, e))
            .collect();
        Some(MacroExitAnalysis {
            nested_fn_kws,
            exits_enclosing,
            diverges,
        })
    }
}

pub(super) struct MacroExitAnalysis {
    pub(super) nested_fn_kws: Vec<(String, u32, u32)>,
    pub(super) exits_enclosing: bool,
    pub(super) diverges: bool,
}

#[derive(Clone, Debug)]
pub(super) struct RawTok {
    pub(super) kind: SyntaxKind,
    pub(super) text: String,
    pub(super) byte_start: u32,
    pub(super) byte_end: u32,
}

#[derive(Clone, Debug)]
pub(super) struct ExpandedTok {
    pub(super) kind: SyntaxKind,
    pub(super) text: String,
    pub(super) from_call_site: bool,
    pub(super) byte_start: u32,
    pub(super) byte_end: u32,
}

pub(super) struct MacroCallInfo {
    pub(super) mac_segs: Vec<String>,
    pub(super) is_global: bool,
    pub(super) mc_start: u32,
    pub(super) mc_end: u32,
    pub(super) bang_end: u32,
    pub(super) arg_toks: Vec<RawTok>,
}

fn lex_non_trivia_toks(slice: &str, base_offset: u32) -> Vec<RawTok> {
    let lexed = LexedStr::new(Edition::Edition2024, slice);
    let mut out = Vec::new();
    for i in 0..lexed.len() {
        let k = lexed.kind(i);
        if k.is_trivia() || k == SyntaxKind::EOF {
            continue;
        }
        let r = lexed.text_range(i);
        out.push(RawTok {
            kind: k,
            text: slice[r.start..r.end].to_owned(),
            byte_start: base_offset + r.start as u32,
            byte_end: base_offset + r.end as u32,
        });
    }
    out
}

pub(super) fn extract_macro_call_at_offset(
    tree: &SyntaxTree,
    src: &str,
    byte_off: u32,
) -> Option<MacroCallInfo> {
    let tok_id = tree.find_token_at(byte_off)?;
    let ancs = tree.ancestors(tree.tokens[tok_id as usize].parent);
    let mc_nid = ancs
        .iter()
        .copied()
        .find(|&a| tree.nodes[a as usize].kind == SyntaxKind::MACRO_CALL)?;
    extract_macro_call_from_node(tree, src, mc_nid)
}

pub(super) fn extract_macro_call_from_node(
    tree: &SyntaxTree,
    src: &str,
    mc_nid: u32,
) -> Option<MacroCallInfo> {
    let mc = &tree.nodes[mc_nid as usize];
    if mc.kind != SyntaxKind::MACRO_CALL
        || mc.byte_start == u32::MAX
        || mc.byte_end <= mc.byte_start
    {
        return None;
    }
    let path_nid = tree.find_child(mc_nid, SyntaxKind::PATH)?;
    let tt_nid = tree.find_child(mc_nid, SyntaxKind::TOKEN_TREE)?;
    let path_node = &tree.nodes[path_nid as usize];
    let path_slice = src.get(path_node.byte_start as usize..path_node.byte_end as usize)?;
    let path_toks = lex_non_trivia_toks(path_slice, path_node.byte_start);
    let is_global = path_toks
        .first()
        .is_some_and(|t| t.kind == SyntaxKind::COLON2);
    let mac_segs: Vec<String> = path_toks
        .iter()
        .filter(|t| {
            matches!(
                t.kind,
                SyntaxKind::IDENT
                    | SyntaxKind::CRATE_KW
                    | SyntaxKind::SELF_KW
                    | SyntaxKind::SUPER_KW
            )
        })
        .map(|t| strip_raw_ident(&t.text).to_owned())
        .collect();
    if mac_segs.is_empty() {
        return None;
    }
    let mut bang_end = path_node.byte_end;
    for &ch in &mc.children {
        if let crate::syntax_tree::Child::Tok(tid) = ch
            && tree.tokens[tid as usize].kind == SyntaxKind::BANG
        {
            bang_end = tree.tokens[tid as usize].byte_end;
            break;
        }
    }
    let tt_node = &tree.nodes[tt_nid as usize];
    let tt_slice = src.get(tt_node.byte_start as usize..tt_node.byte_end as usize)?;
    let mut raw_tt = lex_non_trivia_toks(tt_slice, tt_node.byte_start);
    // Strip outer delimiter pair `(...)` / `[...]` / `{...}`.
    if raw_tt.len() >= 2
        && matches!(
            (
                raw_tt.first().map(|t| t.kind),
                raw_tt.last().map(|t| t.kind)
            ),
            (Some(SyntaxKind::L_PAREN), Some(SyntaxKind::R_PAREN))
                | (Some(SyntaxKind::L_BRACK), Some(SyntaxKind::R_BRACK))
                | (Some(SyntaxKind::L_CURLY), Some(SyntaxKind::R_CURLY))
        )
    {
        raw_tt.pop();
        raw_tt.remove(0);
    }
    Some(MacroCallInfo {
        mac_segs,
        is_global,
        mc_start: mc.byte_start,
        mc_end: mc.byte_end,
        bang_end,
        arg_toks: raw_tt,
    })
}

fn find_matching_delim(toks: &[RawTok], open_idx: usize) -> Option<usize> {
    crate::text_scan::find_matching_bracket_tok_idx(toks, open_idx, |t| t.kind)
}

fn find_matching_delim_expanded(toks: &[ExpandedTok], open_idx: usize) -> Option<usize> {
    crate::text_scan::find_matching_bracket_tok_idx(toks, open_idx, |t| t.kind)
}

pub(super) fn parse_and_expand_macro_rules_call(
    def_src: &str,
    def_start: u32,
    def_len: u32,
    call_args: &[RawTok],
) -> Option<Vec<ExpandedTok>> {
    let s = (def_start as usize).min(def_src.len());
    let e = def_start.saturating_add(def_len).min(def_src.len() as u32) as usize;
    if e <= s {
        return None;
    }
    let slice = def_src.get(s..e)?;
    let toks = lex_non_trivia_toks(slice, def_start);
    // Find `macro_rules` `!` `<name>` `<body_delim>`
    let mut i = 0usize;
    while i < toks.len() {
        if toks[i].kind == SyntaxKind::IDENT && toks[i].text == "macro_rules" {
            break;
        }
        i += 1;
    }
    // Advance to the outer body delimiter `{` / `(` / `[`.
    while i < toks.len()
        && !matches!(
            toks[i].kind,
            SyntaxKind::L_CURLY | SyntaxKind::L_PAREN | SyntaxKind::L_BRACK
        )
    {
        i += 1;
    }
    let body_close = find_matching_delim(&toks, i)?;
    let body = &toks[i + 1..body_close];

    let mut pos = 0usize;
    while pos < body.len() {
        let pat_close = find_matching_delim(body, pos)?;
        let pat = &body[pos + 1..pat_close];
        let mut arrow_i = pat_close + 1;
        // Expect `=>` (`FAT_ARROW` or `EQ` + `R_ANGLE`).
        if arrow_i < body.len() && body[arrow_i].kind == SyntaxKind::FAT_ARROW {
            arrow_i += 1;
        } else if arrow_i + 1 < body.len()
            && body[arrow_i].kind == SyntaxKind::EQ
            && body[arrow_i + 1].kind == SyntaxKind::R_ANGLE
        {
            arrow_i += 2;
        } else {
            return None;
        }
        let tmpl_close = find_matching_delim(body, arrow_i)?;
        let tmpl = &body[arrow_i + 1..tmpl_close];

        if let Some(bindings) = match_macro_rules_arm(pat, call_args) {
            return Some(expand_macro_rules_template(tmpl, &bindings));
        }

        pos = tmpl_close + 1;
        while pos < body.len() && body[pos].kind == SyntaxKind::SEMICOLON {
            pos += 1;
        }
    }
    None
}

fn match_macro_rules_arm(
    pat: &[RawTok],
    args: &[RawTok],
) -> Option<FxHashMap<String, Vec<ExpandedTok>>> {
    let mut bindings: FxHashMap<String, Vec<ExpandedTok>> = FxHashMap::default();
    let mut pi = 0usize;
    let mut ai = 0usize;

    while pi < pat.len() {
        if pat[pi].kind == SyntaxKind::DOLLAR
            && pi + 3 < pat.len()
            && pat[pi + 1].kind == SyntaxKind::IDENT
            && pat[pi + 2].kind == SyntaxKind::COLON
            && pat[pi + 3].kind == SyntaxKind::IDENT
        {
            let var = pat[pi + 1].text.clone();
            let spec = pat[pi + 3].text.as_str();
            pi += 4;
            if ai >= args.len() {
                return None;
            }
            let start_ai = ai;
            match spec {
                "ident" => {
                    if args[ai].kind != SyntaxKind::IDENT
                        && !args[ai].kind.is_keyword(Edition::Edition2024)
                    {
                        return None;
                    }
                    ai += 1;
                }
                "tt" => {
                    if matches!(
                        args[ai].kind,
                        SyntaxKind::L_PAREN | SyntaxKind::L_BRACK | SyntaxKind::L_CURLY
                    ) {
                        ai = find_matching_delim(args, ai)? + 1;
                    } else {
                        ai += 1;
                    }
                }
                _ => {
                    let stop_tok = pat.get(pi);
                    let mut depth = 0i32;
                    while ai < args.len() {
                        if depth == 0
                            && let Some(st) = stop_tok
                            && st.kind != SyntaxKind::DOLLAR
                            && args[ai].kind == st.kind
                            && args[ai].text == st.text
                        {
                            break;
                        }
                        match args[ai].kind {
                            SyntaxKind::L_PAREN | SyntaxKind::L_BRACK | SyntaxKind::L_CURLY => {
                                depth += 1;
                            }
                            SyntaxKind::R_PAREN | SyntaxKind::R_BRACK | SyntaxKind::R_CURLY => {
                                depth -= 1;
                            }
                            _ => {}
                        }
                        ai += 1;
                    }
                    if ai == start_ai || depth != 0 {
                        return None;
                    }
                }
            }
            let bound: Vec<ExpandedTok> = args[start_ai..ai]
                .iter()
                .map(|t| ExpandedTok {
                    kind: t.kind,
                    text: t.text.clone(),
                    from_call_site: true,
                    byte_start: t.byte_start,
                    byte_end: t.byte_end,
                })
                .collect();
            bindings.insert(var, bound);
            continue;
        }
        if ai >= args.len() || args[ai].kind != pat[pi].kind || args[ai].text != pat[pi].text {
            return None;
        }
        pi += 1;
        ai += 1;
    }

    if ai == args.len() {
        Some(bindings)
    } else {
        None
    }
}

fn expand_macro_rules_template(
    tmpl: &[RawTok],
    bindings: &FxHashMap<String, Vec<ExpandedTok>>,
) -> Vec<ExpandedTok> {
    let mut out = Vec::with_capacity(tmpl.len() + 8);
    let mut i = 0usize;
    while i < tmpl.len() {
        if tmpl[i].kind == SyntaxKind::DOLLAR
            && i + 1 < tmpl.len()
            && tmpl[i + 1].kind == SyntaxKind::IDENT
            && let Some(bound) = bindings.get(&tmpl[i + 1].text)
        {
            out.extend(bound.iter().cloned());
            i += 2;
            continue;
        }
        out.push(ExpandedTok {
            kind: tmpl[i].kind,
            text: tmpl[i].text.clone(),
            from_call_site: false,
            byte_start: tmpl[i].byte_start,
            byte_end: tmpl[i].byte_end,
        });
        i += 1;
    }
    out
}

fn is_direct_call_at(toks: &[ExpandedTok], i: usize, target_norm: &str) -> bool {
    if toks[i].kind != SyntaxKind::IDENT || strip_raw_ident(&toks[i].text) != target_norm {
        return false;
    }
    if i > 0
        && matches!(
            toks[i - 1].kind,
            SyntaxKind::FN_KW
                | SyntaxKind::STRUCT_KW
                | SyntaxKind::ENUM_KW
                | SyntaxKind::TRAIT_KW
                | SyntaxKind::MOD_KW
                | SyntaxKind::LET_KW
                | SyntaxKind::DOT
        )
    {
        return false;
    }
    let next = toks.get(i + 1).map(|t| t.kind);
    if next == Some(SyntaxKind::L_PAREN) {
        return true;
    }
    // Handle turbofish `callee::<T>(...)`.
    if next == Some(SyntaxKind::COLON2)
        && toks.get(i + 2).map(|t| t.kind) == Some(SyntaxKind::L_ANGLE)
    {
        let mut j = i + 3;
        let mut ang = 1i32;
        while j < toks.len() && ang > 0 {
            match toks[j].kind {
                SyntaxKind::L_ANGLE => ang += 1,
                SyntaxKind::R_ANGLE => ang -= 1,
                _ => {}
            }
            j += 1;
        }
        return toks.get(j).map(|t| t.kind) == Some(SyntaxKind::L_PAREN);
    }
    false
}

fn expanded_toks_contain_top_level_call(toks: &[ExpandedTok], target_ident: &str) -> bool {
    let target_norm = strip_raw_ident(target_ident);
    let mut i = 0usize;
    while i < toks.len() {
        // Skip nested `fn ... { ... }` items in fn-body expansions.
        if toks[i].kind == SyntaxKind::FN_KW {
            let mut j = i + 1;
            while j < toks.len()
                && toks[j].kind != SyntaxKind::L_CURLY
                && toks[j].kind != SyntaxKind::SEMICOLON
            {
                j += 1;
            }
            if j < toks.len()
                && toks[j].kind == SyntaxKind::L_CURLY
                && let Some(close) = find_matching_delim_expanded(toks, j)
            {
                i = close + 1;
                continue;
            }
        }
        if is_direct_call_at(toks, i, target_norm) {
            return true;
        }
        i += 1;
    }
    false
}

struct ExpandedFnCaller {
    name: String,
    name_from_call_site: bool,
    name_start: u32,
    name_end: u32,
    call_site_in_call_file: Option<(u32, u32)>,
}

fn extract_expanded_fn_callers(toks: &[ExpandedTok], target_norm: &str) -> Vec<ExpandedFnCaller> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < toks.len() {
        if toks[i].kind == SyntaxKind::FN_KW
            && i + 1 < toks.len()
            && toks[i + 1].kind == SyntaxKind::IDENT
        {
            let name_tok = &toks[i + 1];
            let mut j = i + 2;
            while j < toks.len()
                && toks[j].kind != SyntaxKind::L_CURLY
                && toks[j].kind != SyntaxKind::SEMICOLON
            {
                j += 1;
            }
            if j < toks.len()
                && toks[j].kind == SyntaxKind::L_CURLY
                && let Some(close) = find_matching_delim_expanded(toks, j)
            {
                let body = &toks[j + 1..close];
                let mut found_call = false;
                let mut call_site = None;
                for k in 0..body.len() {
                    if is_direct_call_at(body, k, target_norm) {
                        found_call = true;
                        if body[k].from_call_site {
                            call_site = Some((body[k].byte_start, body[k].byte_end));
                        }
                        break;
                    }
                }
                if found_call {
                    out.push(ExpandedFnCaller {
                        name: strip_raw_ident(&name_tok.text).to_owned(),
                        name_from_call_site: name_tok.from_call_site,
                        name_start: name_tok.byte_start,
                        name_end: name_tok.byte_end,
                        call_site_in_call_file: call_site,
                    });
                }
                i = close + 1;
                continue;
            }
        }
        i += 1;
    }
    out
}

/// Inspect expanded tokens of a macro invocation for `return` exit points:
/// returns `(macro_def_fn_kw_spans, exits_enclosing_fn, top_level_diverges)`.
fn analyze_expanded_exit_points(
    toks: &[ExpandedTok],
    cursor_ret_start: Option<u32>,
) -> (Vec<(u32, u32)>, bool, bool) {
    let mut fn_kws = Vec::new();
    let mut exits_enclosing = false;
    let mut top_level_stmts: Vec<&[ExpandedTok]> = Vec::new();

    let mut i = 0usize;
    let mut seg_start = 0usize;
    while i < toks.len() {
        if toks[i].kind == SyntaxKind::FN_KW {
            if i > seg_start {
                top_level_stmts.push(&toks[seg_start..i]);
            }
            let fn_kw = &toks[i];
            let mut j = i + 1;
            while j < toks.len()
                && toks[j].kind != SyntaxKind::L_CURLY
                && toks[j].kind != SyntaxKind::SEMICOLON
            {
                j += 1;
            }
            if j < toks.len()
                && toks[j].kind == SyntaxKind::L_CURLY
                && let Some(close) = find_matching_delim_expanded(toks, j)
            {
                let body = &toks[j + 1..close];
                let body_has_cursor_ret = body.iter().any(|t| {
                    t.kind == SyntaxKind::RETURN_KW
                        && cursor_ret_start.is_none_or(|cs| t.from_call_site && t.byte_start == cs)
                });
                if body_has_cursor_ret && !fn_kw.from_call_site {
                    fn_kws.push((fn_kw.byte_start, fn_kw.byte_end));
                }
                i = close + 1;
                seg_start = i;
                continue;
            }
        }
        i += 1;
    }
    if seg_start < toks.len() {
        top_level_stmts.push(&toks[seg_start..]);
    }

    let mut diverges = false;
    for stmt in &top_level_stmts {
        if stmt.iter().any(|t| {
            t.kind == SyntaxKind::RETURN_KW
                && cursor_ret_start.is_none_or(|cs| t.from_call_site && t.byte_start == cs)
        }) {
            exits_enclosing = true;
        }
        if expanded_expr_unconditionally_diverges(stmt) {
            diverges = true;
        }
    }
    (fn_kws, exits_enclosing, diverges)
}

/// Conservatively check whether an expanded token slice (outside any nested `fn`) unconditionally
/// diverges (type `!`), e.g. `return ...`, `{ return; }`, NOT `for ... { return; }` or `if ...`.
pub(super) fn expanded_expr_unconditionally_diverges(mut slice: &[ExpandedTok]) -> bool {
    while slice
        .last()
        .is_some_and(|t| t.kind == SyntaxKind::SEMICOLON)
    {
        slice = &slice[..slice.len() - 1];
    }
    if slice.is_empty() {
        return false;
    }
    if slice[0].kind == SyntaxKind::RETURN_KW {
        return true;
    }
    if slice[0].kind == SyntaxKind::L_CURLY
        && find_matching_delim_expanded(slice, 0) == Some(slice.len() - 1)
    {
        let inner = &slice[1..slice.len() - 1];
        return expanded_block_body_diverges(inner);
    }
    false
}

fn expanded_block_body_diverges(body: &[ExpandedTok]) -> bool {
    let mut i = 0usize;
    while i < body.len() {
        match body[i].kind {
            SyntaxKind::RETURN_KW => return true,
            SyntaxKind::FN_KW
            | SyntaxKind::FOR_KW
            | SyntaxKind::WHILE_KW
            | SyntaxKind::IF_KW
            | SyntaxKind::MATCH_KW
            | SyntaxKind::ASYNC_KW => {
                // Conditional / loop / nested-fn constructs: skip their `{ ... }` body.
                let mut j = i + 1;
                while j < body.len() && body[j].kind != SyntaxKind::L_CURLY {
                    j += 1;
                }
                if j < body.len()
                    && let Some(close) = find_matching_delim_expanded(body, j)
                {
                    i = close + 1;
                    continue;
                }
                return false;
            }
            SyntaxKind::L_CURLY => {
                if let Some(close) = find_matching_delim_expanded(body, i) {
                    if expanded_block_body_diverges(&body[i + 1..close]) {
                        return true;
                    }
                    i = close + 1;
                    continue;
                }
            }
            SyntaxKind::L_PAREN | SyntaxKind::L_BRACK => {
                if let Some(close) = find_matching_delim_expanded(body, i) {
                    i = close + 1;
                    continue;
                }
            }
            _ => {}
        }
        i += 1;
    }
    false
}
