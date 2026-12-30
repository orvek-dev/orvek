//! Ephemeral workspace self-introspection (`rsym stats`).
//!
//! Walks indexed workspace crates, `.rs` files, and function bodies using rsym's real Tier 1
//! (lexical/module/path resolver) and Tier 2 (ephemeral `FnInferCtx` + `Tier2Session` +
//! `ra-ap-rustc_next_trait_solver`) engines, measuring real type/call/path/field coverage and
//! producing a ranked Pareto breakdown of code-grounded [`FailureReason`]s with concrete
//! `file:line:snippet` samples.
//!
//! Memory invariant: every function's `Tier2Session`, `QueryArena`, and `FnStatsSnapshot` are
//! created inside a per-function scope and dropped immediately after classifying that function,
//! keeping peak RSS tightly bounded.

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::io;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use rsym_parser::{Edition, SyntaxKind};
use rsym_store::{DefKind, FILE_FLAG_UNATTACHED, LineIndex, mem};
use rustc_hash::{FxHashMap, FxHashSet};
use serde::Serialize;

use crate::cursor::analyze_cursor_in_tree;
use crate::engine::NavEngine;
use crate::locals::{resolve_generic_type_param_in_tree, resolve_local_in_tree};
use crate::module_tree::CrateModTree;
use crate::sig::{TypeExpr, parse_fn_sig, strip_raw_ident};
use crate::syntax_tree::{Child, FileSkeletonParse, SyntaxTree, is_ident_like};
use crate::tier2::{
    self, FnStatsSnapshot, InScopeTraitsList, ModScope, Tier2Scope, Tier2Session,
    analyze_fn_for_stats, solver_arena_invocations, solver_panic_count,
};
use crate::types::{GlobalDefId, ResolutionConfidence};

/// Default maximum function body byte size before skipping as oversized (128 KiB).
pub const DEFAULT_MAX_BODY_BYTES: usize = 128 * 1024;
/// Number of function bodies spliced per ephemeral `SyntaxTree` batch inside a file.
const FN_SPLICE_BATCH_SIZE: usize = 16;
/// Maximum UTF-8 byte length of a captured source snippet.
const MAX_SNIPPET_BYTES: usize = 120;

// ============================================================================
// Public Configuration & Serializable Report Types
// ============================================================================

/// Options controlling an `rsym stats` workspace self-introspection run.
#[derive(Clone, Debug)]
pub struct AnalysisStatsOptions {
    /// Optional workspace crate name filter (matches either `foo_bar` or `foo-bar`).
    pub crate_filter: Option<String>,
    /// Maximum number of ranked failure reasons to return (`0` = all).
    pub top: usize,
    /// Optional cap on number of workspace `.rs` files analyzed.
    pub limit_files: Option<usize>,
    /// Maximum number of concrete `file:line:snippet` samples collected per failure reason.
    pub samples_per_reason: usize,
    /// Maximum function body size in bytes; larger bodies are counted as skipped/oversized.
    pub max_body_bytes: usize,
    /// Whether proc-macro dylib expansion was enabled when the workspace index was built.
    pub proc_macros_enabled: bool,
}

impl Default for AnalysisStatsOptions {
    fn default() -> Self {
        Self {
            crate_filter: None,
            top: 20,
            limit_files: None,
            samples_per_reason: 3,
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            proc_macros_enabled: false,
        }
    }
}

/// World-level index metadata captured alongside semantic stats.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct WorldStatsSummary {
    pub workspace_root: String,
    pub snapshot: String,
    pub world_bytes: usize,
    pub total_crates: u32,
    pub ws_crates: u32,
    pub ws_files: u32,
    pub ws_fns: u32,
    pub global_impls: u32,
    pub proc_macros_enabled: bool,
    pub sysroot_indexed: bool,
}

/// Scope of crates, files, and function bodies walked during the analysis run.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct ScopeStats {
    pub crate_filter: Option<String>,
    pub limit_files: Option<usize>,
    pub max_body_bytes: usize,
    pub crates_analyzed: usize,
    pub files_total: usize,
    pub files_analyzed: usize,
    pub files_skipped: usize,
    pub files_skipped_cfg_inactive: usize,
    pub functions_total: usize,
    pub functions_analyzed: usize,
    pub functions_skipped_oversized: usize,
    pub functions_with_parse_errors: usize,
}

impl fmt::Display for ScopeStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} ws crate(s), {}/{} files (",
            self.crates_analyzed, self.files_analyzed, self.files_total
        )?;
        if self.files_skipped_cfg_inactive > 0 {
            write!(
                f,
                "{} skipped, {} cfg-inactive",
                self.files_skipped, self.files_skipped_cfg_inactive
            )?;
        } else {
            write!(f, "{} skipped", self.files_skipped)?;
        }
        write!(
            f,
            "), {}/{} fns ({} oversized, {} parse_err)",
            self.functions_analyzed,
            self.functions_total,
            self.functions_skipped_oversized,
            self.functions_with_parse_errors
        )
    }
}

/// Type knowledge distribution (`known + partially_unknown + unknown == total`).
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct TypeBreakdown {
    pub total: u64,
    pub known: u64,
    pub partially_unknown: u64,
    pub unknown: u64,
    pub known_pct: f64,
    pub partially_unknown_pct: f64,
    pub unknown_pct: f64,
}

impl TypeBreakdown {
    fn finalize(&mut self) {
        self.total = self.known + self.partially_unknown + self.unknown;
        self.known_pct = pct(self.known, self.total);
        self.partially_unknown_pct = pct(self.partially_unknown, self.total);
        self.unknown_pct = pct(self.unknown, self.total);
    }
}

/// Combined expression + local binding type inference coverage.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct TypeCoverage {
    pub total: u64,
    pub known: u64,
    pub partially_unknown: u64,
    pub unknown: u64,
    pub known_pct: f64,
    pub partially_unknown_pct: f64,
    pub unknown_pct: f64,
    pub expressions: TypeBreakdown,
    pub bindings: TypeBreakdown,
}

impl TypeCoverage {
    fn finalize(&mut self) {
        self.expressions.finalize();
        self.bindings.finalize();
        self.known = self.expressions.known + self.bindings.known;
        self.partially_unknown =
            self.expressions.partially_unknown + self.bindings.partially_unknown;
        self.unknown = self.expressions.unknown + self.bindings.unknown;
        self.total = self.known + self.partially_unknown + self.unknown;
        self.known_pct = pct(self.known, self.total);
        self.partially_unknown_pct = pct(self.partially_unknown, self.total);
        self.unknown_pct = pct(self.unknown, self.total);
    }
}

/// Binary resolution coverage (`resolved + unresolved == total`).
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct ResolutionCoverage {
    pub total: u64,
    pub resolved: u64,
    pub unresolved: u64,
    pub resolved_pct: f64,
}

impl ResolutionCoverage {
    fn finalize(&mut self) {
        self.total = self.resolved + self.unresolved;
        self.resolved_pct = pct(self.resolved, self.total);
    }
}

/// Call & method resolution coverage (`method_calls + call_exprs`).
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct CallCoverage {
    pub total: u64,
    pub resolved: u64,
    pub unresolved: u64,
    pub resolved_pct: f64,
    pub method_calls: ResolutionCoverage,
    pub call_exprs: ResolutionCoverage,
}

impl CallCoverage {
    fn finalize(&mut self) {
        self.method_calls.finalize();
        self.call_exprs.finalize();
        self.resolved = self.method_calls.resolved + self.call_exprs.resolved;
        self.unresolved = self.method_calls.unresolved + self.call_exprs.unresolved;
        self.total = self.resolved + self.unresolved;
        self.resolved_pct = pct(self.resolved, self.total);
    }
}

/// Path/identifier and field-access resolution coverage.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct PathCoverage {
    pub total: u64,
    pub resolved: u64,
    pub unresolved: u64,
    pub resolved_pct: f64,
    pub field_accesses: ResolutionCoverage,
}

impl PathCoverage {
    fn finalize(&mut self) {
        self.total = self.resolved + self.unresolved;
        self.resolved_pct = pct(self.resolved, self.total);
        self.field_accesses.finalize();
    }
}

/// Engine invocation counts, wall time, and real OS memory telemetry.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct EngineTelemetry {
    pub elapsed_ms: f64,
    pub tier1_invocations: u64,
    pub tier2_invocations: u64,
    pub tier2_method_probes: u64,
    pub tier2_field_probes: u64,
    pub tier2_solver_queries: u64,
    pub solver_panics: u64,
    pub deep_retry_attempts: u64,
    pub deep_retry_successes: u64,
    pub loaded_shards: usize,
    pub rss_mb: f64,
    pub phys_mb: f64,
    pub peak_rss_mb: f64,
    pub peak_phys_mb: f64,
    pub maxrss_mb: f64,
}

/// Code-grounded classification of why a type, call, method, field, or path site failed.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FailureReason {
    /// Expression or binding originates from an unexpanded macro (`json!`, `matches!`, custom `macro_rules!`).
    MacroUnexpanded,
    /// Proc-macro expansion is disabled (`--proc-macros` off) and target depends on a non-builtin derive/proc-macro.
    ProcMacroDisabled,
    /// Closure parameter had no explicit type annotation and expected-type propagation did not supply one.
    ClosureParamUntyped,
    /// Receiver or expression has an opaque `impl Trait` or `dyn Trait` type whose item/projection could not be resolved.
    ImplTraitReturn,
    /// Unbound callee/impl generic placeholder (e.g. `Vec::new()`, `.collect()`) or generic type param bound/supertrait gap.
    GenericParamUnresolved,
    /// Method or field lookup failed on a type with a `Deref` impl whose deref chain did not normalize `Target`.
    DerefChainUnresolved,
    /// Method call on a known, resolved concrete receiver type had no matching inherent or in-scope trait impl.
    TraitBoundOrImplMissing,
    /// Multiple in-scope traits matched the same method on the same receiver step (`rustc E0034`).
    TraitMethodAmbiguous,
    /// Type, path, or callee refers to an external dependency or sysroot symbol that failed to resolve.
    ExternalTypeUnresolved,
    /// Associated type projection (`Self::Item`, `T::Output`) or type alias was not normalized/expanded.
    AssocProjectionUnresolved,
    /// Method call, field access, or sub-expression cascaded from a receiver/operand whose own type was unknown.
    ChainedReceiverUnknown,
    /// Named or tuple field access on a known concrete receiver type failed to find a matching field definition.
    FieldUnresolved,
    /// `for` loop iterable failed `IntoIterator::Item` resolution.
    ForLoopIterUnresolved,
    /// Pattern destructuring binding (`match`, `if let`, `let` destructuring) was not typed.
    PatternBindingUntyped,
    /// Resolved callee function had an explicit return type that failed to infer, or indirect callable lacked a signature.
    FnReturnTypeUnresolved,
    /// Expression kind not yet typed by Tier 2 `infer_expr` (e.g. `loop` value, diverging expr, fn-item value, unhandled op).
    UnsupportedExprKind,
    /// Partially known type containing `_` wildcard (e.g. `Result<T, _>` from `Ok(x)` without expected return type).
    PartiallyUnknownWildcard,
    /// Function body or expression subtree contained a syntax parse error (`Step::Error` / `SyntaxKind::ERROR`).
    BodyParseError,
    /// Workspace-local path, import, or callee could not be resolved by Tier 1 lexical/module resolution.
    UnresolvedPathOrImport,
}

impl FailureReason {
    /// Stable snake_case identifier matching JSON serialization.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MacroUnexpanded => "macro_unexpanded",
            Self::ProcMacroDisabled => "proc_macro_disabled",
            Self::ClosureParamUntyped => "closure_param_untyped",
            Self::ImplTraitReturn => "impl_trait_return",
            Self::GenericParamUnresolved => "generic_param_unresolved",
            Self::DerefChainUnresolved => "deref_chain_unresolved",
            Self::TraitBoundOrImplMissing => "trait_bound_or_impl_missing",
            Self::TraitMethodAmbiguous => "trait_method_ambiguous",
            Self::ExternalTypeUnresolved => "external_type_unresolved",
            Self::AssocProjectionUnresolved => "assoc_projection_unresolved",
            Self::ChainedReceiverUnknown => "chained_receiver_unknown",
            Self::FieldUnresolved => "field_unresolved",
            Self::ForLoopIterUnresolved => "for_loop_iter_unresolved",
            Self::PatternBindingUntyped => "pattern_binding_untyped",
            Self::FnReturnTypeUnresolved => "fn_return_type_unresolved",
            Self::UnsupportedExprKind => "unsupported_expr_kind",
            Self::PartiallyUnknownWildcard => "partially_unknown_wildcard",
            Self::BodyParseError => "body_parse_error",
            Self::UnresolvedPathOrImport => "unresolved_path_or_import",
        }
    }
}

/// Site-kind breakdown for a single [`FailureReason`] bucket.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct FailureSiteCounts {
    pub expr: u64,
    pub binding: u64,
    pub method_call: u64,
    pub call: u64,
    pub path: u64,
    pub field: u64,
}

/// Concrete source location sample for an actionable Pareto failure bucket.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct FailureSample {
    pub file: String,
    pub line: u32,
    pub col: u32,
    pub site: &'static str,
    pub snippet: String,
    pub detail: String,
}

/// Single ranked entry in the `FailureReason` Pareto breakdown.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct FailureBucket {
    pub reason: FailureReason,
    pub count: u64,
    pub pct_of_failures: f64,
    pub by_site: FailureSiteCounts,
    pub samples: Vec<FailureSample>,
}

/// Per-crate compact coverage summary.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct CrateStatsSummary {
    pub crate_name: String,
    pub files_analyzed: usize,
    pub functions_analyzed: usize,
    pub type_total: u64,
    pub type_known_pct: f64,
    pub call_total: u64,
    pub call_resolved_pct: f64,
    pub path_total: u64,
    pub path_resolved_pct: f64,
}

/// Complete self-introspection report returned by [`NavEngine::analysis_stats`].
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct AnalysisStatsReport {
    pub schema_version: u32,
    pub world: WorldStatsSummary,
    pub scope: ScopeStats,
    pub types: TypeCoverage,
    pub calls: CallCoverage,
    pub paths: PathCoverage,
    pub telemetry: EngineTelemetry,
    pub failures_total: u64,
    pub failures: Vec<FailureBucket>,
    pub per_crate: Vec<CrateStatsSummary>,
}

// ============================================================================
// Internal Accumulators & Classification Helpers
// ============================================================================

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum TypeKnowledge {
    Known,
    PartiallyUnknown,
    Unknown,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum SiteKind {
    Expr,
    Binding,
    MethodCall,
    Call,
    Path,
    Field,
}

impl SiteKind {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Expr => "expr",
            Self::Binding => "binding",
            Self::MethodCall => "method_call",
            Self::Call => "call",
            Self::Path => "path",
            Self::Field => "field",
        }
    }
}

#[derive(Default)]
struct FailureAcc {
    count: u64,
    by_site: FailureSiteCounts,
    samples: Vec<FailureSample>,
}

impl FailureAcc {
    fn record(&mut self, site: SiteKind, sample: Option<FailureSample>, max_samples: usize) {
        self.count += 1;
        match site {
            SiteKind::Expr => self.by_site.expr += 1,
            SiteKind::Binding => self.by_site.binding += 1,
            SiteKind::MethodCall => self.by_site.method_call += 1,
            SiteKind::Call => self.by_site.call += 1,
            SiteKind::Path => self.by_site.path += 1,
            SiteKind::Field => self.by_site.field += 1,
        }
        if max_samples == 0 {
            return;
        }
        let Some(s) = sample else {
            return;
        };
        if self
            .samples
            .iter()
            .any(|e| e.file == s.file && e.line == s.line && e.site == s.site)
        {
            return;
        }
        if self.samples.len() < max_samples {
            self.samples.push(s);
            return;
        }
        // Deterministically prefer file diversity: if `s.file` is unseen and some existing file
        // appears >= 2 times in `self.samples`, replace the last duplicate-file sample.
        if !self.samples.iter().any(|e| e.file == s.file) {
            for idx in (0..self.samples.len()).rev() {
                let f = &self.samples[idx].file;
                if self.samples.iter().filter(|e| &e.file == f).count() >= 2 {
                    self.samples[idx] = s;
                    return;
                }
            }
        }
    }
}

#[derive(Default)]
struct CrateAcc {
    crate_name: String,
    files_analyzed: usize,
    functions_analyzed: usize,
    type_known: u64,
    type_total: u64,
    call_resolved: u64,
    call_total: u64,
    path_resolved: u64,
    path_total: u64,
}

struct StatsCollector {
    max_samples: usize,
    proc_macros_enabled: bool,
    ws_root: String,
    scope: ScopeStats,
    types: TypeCoverage,
    calls: CallCoverage,
    paths: PathCoverage,
    tier1_invocations: u64,
    tier2_invocations: u64,
    tier2_method_probes: u64,
    tier2_field_probes: u64,
    failures: BTreeMap<FailureReason, FailureAcc>,
    per_crate: BTreeMap<u16, CrateAcc>,
}

impl StatsCollector {
    #[allow(clippy::too_many_arguments)]
    fn record_failure(
        &mut self,
        reason: FailureReason,
        site: SiteKind,
        rel_file: &str,
        line_idx: &LineIndex,
        src: &str,
        byte_offset: u32,
        detail: String,
    ) {
        let acc = self.failures.entry(reason).or_default();
        let need_sample = self.max_samples > 0
            && (acc.samples.len() < self.max_samples
                || (!acc.samples.iter().any(|e| e.file == rel_file)
                    && acc
                        .samples
                        .iter()
                        .any(|e| acc.samples.iter().filter(|x| x.file == e.file).count() >= 2)));
        let sample = if need_sample {
            let (line, col) = line_idx.line_col(byte_offset);
            let snippet = truncate_snippet(line_idx.line_slice(src, line).trim());
            Some(FailureSample {
                file: rel_file.to_owned(),
                line,
                col,
                site: site.as_str(),
                snippet,
                detail,
            })
        } else {
            None
        };
        acc.record(site, sample, self.max_samples);
    }
}

// ============================================================================
// NavEngine Entrypoint
// ============================================================================

impl NavEngine {
    /// Run full or filtered workspace self-introspection (`rsym stats`), measuring real Tier 1 &
    /// Tier 2 semantic coverage and ranked `FailureReason` Pareto bottlenecks.
    pub fn analysis_stats(&self, opts: &AnalysisStatsOptions) -> io::Result<AnalysisStatsReport> {
        let t0 = Instant::now();
        let solver_before = solver_arena_invocations();
        let panics_before = solver_panic_count();
        let retry_before = self.deep_retry_stats();
        let mem_start = mem::snapshot();
        let mut peak_rss_mb = mem_start.rss_mb();
        let mut peak_phys_mb = mem_start.peak_phys_mb().max(mem_start.phys_mb());

        let hdr = self.world.header();
        let ws_root = self.world.workspace_root().to_owned();
        let has_sysroot = self.world.crates().iter().enumerate().any(|(i, c)| {
            c.shard_kind == rsym_store::SHARD_KIND_SYSROOT
                && self.world.crate_name(i as u16) == "core"
        });

        let norm_filter = opts.crate_filter.as_deref().map(normalize_crate_name);
        if let Some(ref want) = norm_filter {
            let exists = self.world.crates().iter().any(|c| {
                c.is_workspace != 0
                    && normalize_crate_name(self.world.crate_name(c.crate_id)) == *want
            });
            if !exists {
                let avail: Vec<&str> = self
                    .world
                    .crates()
                    .iter()
                    .filter(|c| c.is_workspace != 0)
                    .map(|c| self.world.crate_name(c.crate_id))
                    .collect();
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "workspace crate `{}` not found (available: {})",
                        opts.crate_filter.as_deref().unwrap_or(""),
                        avail.join(", ")
                    ),
                ));
            }
        }

        let mut matching_files: Vec<(u16, String)> = Vec::new();
        for wf in self.world.ws_files() {
            let cname = self.world.crate_name(wf.crate_id);
            if let Some(ref want) = norm_filter
                && normalize_crate_name(cname) != *want
            {
                continue;
            }
            let path = self.world.str_at(wf.path_off).to_owned();
            matching_files.push((wf.crate_id, path));
        }

        let mut collector = StatsCollector {
            max_samples: opts.samples_per_reason,
            proc_macros_enabled: opts.proc_macros_enabled,
            ws_root: ws_root.clone(),
            scope: ScopeStats {
                crate_filter: opts.crate_filter.clone(),
                limit_files: opts.limit_files,
                max_body_bytes: opts.max_body_bytes,
                files_total: matching_files.len(),
                ..Default::default()
            },
            types: TypeCoverage::default(),
            calls: CallCoverage::default(),
            paths: PathCoverage::default(),
            tier1_invocations: 0,
            tier2_invocations: 0,
            tier2_method_probes: 0,
            tier2_field_probes: 0,
            failures: BTreeMap::new(),
            per_crate: BTreeMap::new(),
        };

        let file_limit = opts.limit_files.unwrap_or(matching_files.len());
        let mut crates_analyzed: FxHashSet<u16> = FxHashSet::default();
        let mut prev_crate: Option<u16> = None;
        let mut current_mod_tree: Option<Arc<CrateModTree>> = None;
        let mut files_since_reclaim = 0usize;

        for (crate_id, file_path) in matching_files.into_iter().take(file_limit) {
            if prev_crate != Some(crate_id) {
                if prev_crate.is_some() {
                    drop(current_mod_tree.take());
                    self.resolver.evict_huge_external_mod_trees();
                    rsym_parser::release_thread_scratch();
                    self.cache.advise_external_cold();
                    mem::mimalloc_collect();
                    files_since_reclaim = 0;
                }
                prev_crate = Some(crate_id);
                current_mod_tree = self.resolver.get_mod_tree(crate_id);
            }

            let Some(shard) = self.cache.get_shard(crate_id) else {
                collector.scope.files_skipped += 1;
                continue;
            };
            let file_lookup = {
                let view = shard.view();
                let mut found = None;
                for (fid, fe) in view.files().iter().enumerate() {
                    if view.file_path(fid as u16) == file_path {
                        let unattached = (fe.file_flags & FILE_FLAG_UNATTACHED) != 0;
                        let cfg_id = (fe.file_flags >> 16) as u16;
                        found = Some((fid as u16, unattached, cfg_id));
                        break;
                    }
                }
                found
            };
            drop(shard);
            let Some((file_id, unattached, file_cfg_id)) = file_lookup else {
                collector.scope.files_skipped += 1;
                continue;
            };
            if unattached {
                collector.scope.files_skipped += 1;
                continue;
            }
            // Transitive `#[cfg]` activity check via `CrateModTree::is_file_active`:
            // skips depth >= 2 submodules under inactive `#[cfg(feature = "...")] mod ...`
            // declarations AND children of crate roots with inactive inner `#![cfg(...)]`.
            let cfg_active = match current_mod_tree.as_deref() {
                Some(tree) => tree.is_file_active(0) && tree.is_file_active(file_id),
                None => self.world.is_cfg_active(crate_id, file_cfg_id),
            };
            if !cfg_active {
                collector.scope.files_skipped += 1;
                collector.scope.files_skipped_cfg_inactive += 1;
                continue;
            }

            let Ok(src) = fs::read_to_string(&file_path) else {
                collector.scope.files_skipped += 1;
                continue;
            };

            crates_analyzed.insert(crate_id);
            collector.scope.files_analyzed += 1;
            let crate_name = self.world.crate_name(crate_id).to_owned();
            let crate_entry = collector
                .per_crate
                .entry(crate_id)
                .or_insert_with(|| CrateAcc {
                    crate_name,
                    ..Default::default()
                });
            crate_entry.files_analyzed += 1;

            let src_len = src.len();
            self.analyze_file_for_stats(crate_id, file_id, &file_path, &src, opts, &mut collector);

            // Drop file source and reclaim transient heap/mmap pages frequently so `rsym stats`
            // stays strictly within the <= 10.0 MiB peak physical footprint guardrail even on
            // crates with dense macro-expanded traits (`serde`, `tokio`, `rust-analyzer`).
            drop(src);
            rsym_parser::release_thread_scratch();
            files_since_reclaim += 1;
            if files_since_reclaim >= 8 || src_len >= 32 * 1024 {
                self.cache.advise_external_cold();
                mem::mimalloc_collect();
                files_since_reclaim = 0;
            }
            let snap = mem::snapshot();
            peak_rss_mb = peak_rss_mb.max(snap.rss_mb());
            peak_phys_mb = peak_phys_mb.max(snap.peak_phys_mb()).max(snap.phys_mb());
        }

        mem::mimalloc_collect();
        let mem_end = mem::snapshot();
        peak_rss_mb = peak_rss_mb.max(mem_end.rss_mb());
        peak_phys_mb = peak_phys_mb
            .max(mem_end.peak_phys_mb())
            .max(mem_end.phys_mb());

        collector.scope.crates_analyzed = crates_analyzed.len();
        collector.types.finalize();
        collector.calls.finalize();
        collector.paths.finalize();

        let failures_total: u64 = collector.failures.values().map(|a| a.count).sum();
        let mut failures: Vec<FailureBucket> = collector
            .failures
            .into_iter()
            .filter(|(_, acc)| acc.count > 0)
            .map(|(reason, acc)| FailureBucket {
                reason,
                count: acc.count,
                pct_of_failures: pct(acc.count, failures_total),
                by_site: acc.by_site,
                samples: acc.samples,
            })
            .collect();
        rsym_store::sort_unstable_by_cmp(&mut failures, |a, b| {
            b.count.cmp(&a.count).then_with(|| a.reason.cmp(&b.reason))
        });
        if opts.top > 0 && failures.len() > opts.top {
            failures.truncate(opts.top);
        }

        let mut per_crate: Vec<CrateStatsSummary> = collector
            .per_crate
            .into_values()
            .map(|c| CrateStatsSummary {
                crate_name: c.crate_name,
                files_analyzed: c.files_analyzed,
                functions_analyzed: c.functions_analyzed,
                type_total: c.type_total,
                type_known_pct: pct(c.type_known, c.type_total),
                call_total: c.call_total,
                call_resolved_pct: pct(c.call_resolved, c.call_total),
                path_total: c.path_total,
                path_resolved_pct: pct(c.path_resolved, c.path_total),
            })
            .collect();
        rsym_store::sort_unstable_by_cmp(&mut per_crate, |a, b| a.crate_name.cmp(&b.crate_name));

        let retry_after = self.deep_retry_stats();
        let elapsed_ms = round2(t0.elapsed().as_secs_f64() * 1000.0);

        Ok(AnalysisStatsReport {
            schema_version: 1,
            world: WorldStatsSummary {
                workspace_root: ws_root,
                snapshot: self.snapshot_id(),
                world_bytes: self.world.byte_len(),
                total_crates: hdr.num_crates,
                ws_crates: hdr.num_ws_crates,
                ws_files: hdr.num_ws_files,
                ws_fns: hdr.num_ws_fns,
                global_impls: hdr.num_global_impls,
                proc_macros_enabled: opts.proc_macros_enabled,
                sysroot_indexed: has_sysroot,
            },
            scope: collector.scope,
            types: collector.types,
            calls: collector.calls,
            paths: collector.paths,
            telemetry: EngineTelemetry {
                elapsed_ms,
                tier1_invocations: collector.tier1_invocations,
                tier2_invocations: collector.tier2_invocations,
                tier2_method_probes: collector.tier2_method_probes,
                tier2_field_probes: collector.tier2_field_probes,
                tier2_solver_queries: solver_arena_invocations().saturating_sub(solver_before),
                solver_panics: solver_panic_count().saturating_sub(panics_before),
                deep_retry_attempts: retry_after.attempts.saturating_sub(retry_before.attempts),
                deep_retry_successes: retry_after.successes.saturating_sub(retry_before.successes),
                loaded_shards: self.cache.loaded_shard_count(),
                rss_mb: round2(mem_end.rss_mb()),
                phys_mb: round2(mem_end.phys_mb()),
                peak_rss_mb: round2(peak_rss_mb),
                peak_phys_mb: round2(peak_phys_mb),
                maxrss_mb: round2(mem_end.maxrss_mb()),
            },
            failures_total,
            failures,
            per_crate,
        })
    }

    fn analyze_file_for_stats(
        &self,
        crate_id: u16,
        file_id: u16,
        file_path: &str,
        src: &str,
        opts: &AnalysisStatsOptions,
        col: &mut StatsCollector,
    ) {
        let edition = Edition::from_number(self.resolver.crate_edition(crate_id));
        let line_idx = LineIndex::new(src);
        let rel_file = make_rel_path(&col.ws_root, file_path);
        let skel = FileSkeletonParse::parse(src, edition);

        let mut eligible_indices: Vec<usize> = Vec::with_capacity(skel.fn_body_spans.len());
        for (idx, &(bs, be)) in skel.fn_body_spans.iter().enumerate() {
            let body_len = be.saturating_sub(bs) as usize;
            if body_len > opts.max_body_bytes {
                col.scope.functions_total += 1;
                col.scope.functions_skipped_oversized += 1;
            } else {
                eligible_indices.push(idx);
            }
        }

        // Tiny per-file in-scope trait cache (keyed by `(from_mod, inline_path)`) dropped at end of file.
        let mut traits_by_scope: FxHashMap<(u32, Vec<String>), Option<InScopeTraitsList>> =
            FxHashMap::default();
        // Per-file Tier 1 simple-path cache (keyed by `(from_mod, inline_path, enclosing_item, is_global, segs)`).
        let mut path_cache: FilePathCache = FxHashMap::default();

        for chunk in eligible_indices.chunks(FN_SPLICE_BATCH_SIZE) {
            let tree = skel.build_tree_for_body_indices(src, chunk);
            if tree.nodes.is_empty() {
                continue;
            }

            // Collect all spliced `FN` nodes in this batch (including any nested `fn` inside spliced bodies).
            let mut fn_nodes: Vec<u32> = Vec::new();
            for (nid, node) in tree.nodes.iter().enumerate() {
                if node.kind != SyntaxKind::FN {
                    continue;
                }
                let Some(body_id) = tree.find_child(nid as u32, SyntaxKind::BLOCK_EXPR) else {
                    continue;
                };
                let body = &tree.nodes[body_id as usize];
                if body.byte_start == u32::MAX || body.byte_end <= body.byte_start {
                    continue;
                }
                if self.node_or_ancestors_cfg_inactive(&tree, crate_id, src, nid as u32) {
                    continue;
                }
                fn_nodes.push(nid as u32);
            }

            for fn_nid in fn_nodes {
                col.scope.functions_total += 1;
                let Some(body_nid) = tree.find_child(fn_nid, SyntaxKind::BLOCK_EXPR) else {
                    continue;
                };
                let body_node = &tree.nodes[body_nid as usize];
                let body_len = body_node.byte_end.saturating_sub(body_node.byte_start) as usize;
                if body_len > opts.max_body_bytes {
                    col.scope.functions_skipped_oversized += 1;
                    continue;
                }

                let fn_start = tree.nodes[fn_nid as usize].byte_start;
                let Some((from_mod, inline_path, enclosing_item)) =
                    self.scope_context_at(crate_id, file_id, fn_start, None)
                else {
                    continue;
                };

                let has_parse_error = body_has_parse_error(&tree, body_nid);
                if has_parse_error {
                    col.scope.functions_with_parse_errors += 1;
                }

                col.scope.functions_analyzed += 1;
                if let Some(ce) = col.per_crate.get_mut(&crate_id) {
                    ce.functions_analyzed += 1;
                }

                // Strictly per-function ephemeral `Tier2Session` + `FnStatsSnapshot` scope:
                // drops 100% of `SolverWorld`, `QueryArena`, and inference maps on scope exit!
                {
                    let mut session = Tier2Session::new(&self.resolver, None);
                    let scope_key = (from_mod, inline_path.clone());
                    let trait_slot = traits_by_scope.entry(scope_key).or_insert(None);
                    let t2_scope = Tier2Scope {
                        crate_id,
                        from_mod,
                        inline_path: &inline_path,
                        enclosing_item,
                        src,
                    };
                    col.tier2_invocations += 1;
                    let snap =
                        analyze_fn_for_stats(&tree, &mut session, trait_slot, t2_scope, fn_nid);
                    col.tier2_method_probes += snap.method_probe_count;
                    col.tier2_field_probes += snap.field_probe_count;

                    let eval_ctx = FnEvalCtx {
                        engine: self,
                        tree: &tree,
                        src,
                        line_idx: &line_idx,
                        rel_file: &rel_file,
                        crate_id,
                        file_id,
                        from_mod,
                        inline_path: &inline_path,
                        enclosing_item,
                        fn_nid,
                        body_nid,
                        has_fn_local_uses: !tier2::collect_fn_local_use_texts(&tree, src, fn_nid)
                            .is_empty(),
                    };
                    eval_ctx.evaluate_fn(&snap, &mut session, &mut path_cache, col);
                }
            }
            drop(tree);
            if eligible_indices.len() > FN_SPLICE_BATCH_SIZE {
                rsym_parser::release_thread_scratch();
                self.cache.advise_external_cold();
                mem::mimalloc_collect();
            }
        }
    }

    fn node_or_ancestors_cfg_inactive(
        &self,
        tree: &SyntaxTree,
        crate_id: u16,
        src: &str,
        start_nid: u32,
    ) -> bool {
        let mut cur = start_nid;
        while cur != u32::MAX && (cur as usize) < tree.nodes.len() {
            if self.direct_node_cfg_inactive(tree, crate_id, src, cur) {
                return true;
            }
            cur = tree.nodes[cur as usize].parent;
        }
        false
    }

    fn direct_node_cfg_inactive(
        &self,
        tree: &SyntaxTree,
        crate_id: u16,
        src: &str,
        nid: u32,
    ) -> bool {
        for child in tree.child_nodes(nid) {
            if tree.nodes[child as usize].kind == SyntaxKind::ATTR
                && let Some(cfg_expr) = extract_cfg_expr_from_attr(tree.node_text(src, child))
                && !self.resolver.is_overlay_cfg_active(crate_id, cfg_expr)
            {
                return true;
            }
        }
        false
    }
}

// ============================================================================
// Per-Function AST Walker & Grounded Failure Classifier
// ============================================================================

struct FnEvalCtx<'a> {
    engine: &'a NavEngine,
    tree: &'a SyntaxTree,
    src: &'a str,
    line_idx: &'a LineIndex,
    rel_file: &'a str,
    crate_id: u16,
    file_id: u16,
    from_mod: u32,
    inline_path: &'a [String],
    enclosing_item: Option<u32>,
    fn_nid: u32,
    body_nid: u32,
    has_fn_local_uses: bool,
}

type FilePathCache =
    FxHashMap<(u32, Vec<String>, Option<u32>, bool, Vec<String>), Vec<GlobalDefId>>;

#[derive(Default)]
struct CollectedSites {
    exprs: Vec<u32>,
    bindings: Vec<(u32, u32)>, // (ident_pat_nid, name_tok_id)
    method_calls: Vec<u32>,
    call_exprs: Vec<u32>,
    field_exprs: Vec<u32>,
    paths: Vec<u32>,
    untyped_closure_param_names: FxHashSet<String>,
}

impl<'a> FnEvalCtx<'a> {
    fn mod_scope(&self) -> ModScope<'a> {
        ModScope {
            crate_id: self.crate_id,
            from_mod: self.from_mod,
            inline_path: self.inline_path,
            enclosing_item: self.enclosing_item,
        }
    }

    fn evaluate_fn(
        &self,
        snap: &FnStatsSnapshot,
        session: &mut Tier2Session<'_>,
        path_cache: &mut FilePathCache,
        col: &mut StatsCollector,
    ) {
        let mut sites = CollectedSites::default();
        self.collect_sites_in_subtree(self.body_nid, snap, &mut sites);

        let before_type_known = col.types.expressions.known + col.types.bindings.known;
        let before_type_total = col.types.expressions.known
            + col.types.expressions.partially_unknown
            + col.types.expressions.unknown
            + col.types.bindings.known
            + col.types.bindings.partially_unknown
            + col.types.bindings.unknown;
        let before_call_res = col.calls.method_calls.resolved + col.calls.call_exprs.resolved;
        let before_call_tot =
            before_call_res + col.calls.method_calls.unresolved + col.calls.call_exprs.unresolved;
        let before_path_res = col.paths.resolved;
        let before_path_tot = col.paths.resolved + col.paths.unresolved;

        // 1. Evaluate direct `CALL_EXPR` resolution first (reused by expression typing to recognize
        //    resolved implicit-`()` callees without re-resolving!).
        let mut call_resolved_defs: FxHashMap<u32, Option<GlobalDefId>> = FxHashMap::default();
        for &call_nid in &sites.call_exprs {
            self.eval_call_expr(
                call_nid,
                snap,
                session,
                path_cache,
                &mut call_resolved_defs,
                col,
            );
        }

        // 2. Evaluate `METHOD_CALL_EXPR` resolution.
        for &mc_nid in &sites.method_calls {
            self.eval_method_call(mc_nid, &sites, snap, session, col);
        }

        // 3. Evaluate `FIELD_EXPR` resolution.
        for &fe_nid in &sites.field_exprs {
            self.eval_field_expr(fe_nid, &sites, snap, session, col);
        }

        // 4. Evaluate `PATH` resolution.
        for &path_nid in &sites.paths {
            self.eval_path(path_nid, snap, session, path_cache, col);
        }

        // 5. Evaluate local binding (`bindings`) type coverage.
        for &(pat_nid, name_tid) in &sites.bindings {
            self.eval_binding(pat_nid, name_tid, &sites, snap, session, col);
        }

        // 6. Evaluate value expression (`expressions`) type coverage.
        for &expr_nid in &sites.exprs {
            self.eval_expr(expr_nid, &sites, &call_resolved_defs, snap, session, col);
        }

        let after_type_known = col.types.expressions.known + col.types.bindings.known;
        let after_type_total = col.types.expressions.known
            + col.types.expressions.partially_unknown
            + col.types.expressions.unknown
            + col.types.bindings.known
            + col.types.bindings.partially_unknown
            + col.types.bindings.unknown;
        let after_call_res = col.calls.method_calls.resolved + col.calls.call_exprs.resolved;
        let after_call_tot =
            after_call_res + col.calls.method_calls.unresolved + col.calls.call_exprs.unresolved;
        let after_path_res = col.paths.resolved;
        let after_path_tot = col.paths.resolved + col.paths.unresolved;

        if let Some(ce) = col.per_crate.get_mut(&self.crate_id) {
            ce.type_known += after_type_known.saturating_sub(before_type_known);
            ce.type_total += after_type_total.saturating_sub(before_type_total);
            ce.call_resolved += after_call_res.saturating_sub(before_call_res);
            ce.call_total += after_call_tot.saturating_sub(before_call_tot);
            ce.path_resolved += after_path_res.saturating_sub(before_path_res);
            ce.path_total += after_path_tot.saturating_sub(before_path_tot);
        }
    }

    fn collect_sites_in_subtree(&self, nid: u32, snap: &FnStatsSnapshot, out: &mut CollectedSites) {
        let node = &self.tree.nodes[nid as usize];
        let kind = node.kind;

        // Skip inactive `#[cfg(...)]` subtrees and nested items (nested `fn`s get their own pass).
        if nid != self.body_nid {
            if self
                .engine
                .direct_node_cfg_inactive(self.tree, self.crate_id, self.src, nid)
            {
                return;
            }
            if matches!(
                kind,
                SyntaxKind::FN
                    | SyntaxKind::STRUCT
                    | SyntaxKind::ENUM
                    | SyntaxKind::UNION
                    | SyntaxKind::IMPL
                    | SyntaxKind::TRAIT
                    | SyntaxKind::MODULE
                    | SyntaxKind::TYPE_ALIAS
                    | SyntaxKind::CONST
                    | SyntaxKind::STATIC
                    | SyntaxKind::MACRO_RULES
                    | SyntaxKind::MACRO_DEF
                    | SyntaxKind::USE
                    | SyntaxKind::ATTR
                    | SyntaxKind::TOKEN_TREE
            ) {
                return;
            }
        }

        // Record sites at `nid`.
        match kind {
            SyntaxKind::METHOD_CALL_EXPR => {
                out.method_calls.push(nid);
                out.exprs.push(nid);
            }
            SyntaxKind::CALL_EXPR => {
                out.call_exprs.push(nid);
                out.exprs.push(nid);
            }
            SyntaxKind::FIELD_EXPR => {
                out.field_exprs.push(nid);
                out.exprs.push(nid);
            }
            SyntaxKind::PATH_EXPR => {
                if !self.is_direct_call_callee(nid) {
                    out.exprs.push(nid);
                }
            }
            SyntaxKind::LITERAL
            | SyntaxKind::INDEX_EXPR
            | SyntaxKind::RECORD_EXPR
            | SyntaxKind::TUPLE_EXPR
            | SyntaxKind::ARRAY_EXPR
            | SyntaxKind::RANGE_EXPR
            | SyntaxKind::REF_EXPR
            | SyntaxKind::PREFIX_EXPR
            | SyntaxKind::TRY_EXPR
            | SyntaxKind::AWAIT_EXPR
            | SyntaxKind::CLOSURE_EXPR
            | SyntaxKind::CAST_EXPR
            | SyntaxKind::BIN_EXPR
            | SyntaxKind::LET_EXPR
            | SyntaxKind::ASM_EXPR
            | SyntaxKind::OFFSET_OF_EXPR
            | SyntaxKind::FORMAT_ARGS_EXPR
            | SyntaxKind::INCLUDE_BYTES_EXPR
            | SyntaxKind::YEET_EXPR
            | SyntaxKind::YIELD_EXPR
            | SyntaxKind::BECOME_EXPR
            | SyntaxKind::UNDERSCORE_EXPR => {
                out.exprs.push(nid);
            }
            SyntaxKind::MACRO_CALL => {
                // Only count expression-position macros (parent is `MACRO_EXPR`) as expressions.
                if node.parent != u32::MAX
                    && self.tree.nodes[node.parent as usize].kind == SyntaxKind::MACRO_EXPR
                {
                    out.exprs.push(nid);
                }
            }
            SyntaxKind::IF_EXPR => {
                if self.is_value_position_control_flow(nid, true) {
                    out.exprs.push(nid);
                }
            }
            SyntaxKind::MATCH_EXPR | SyntaxKind::LOOP_EXPR => {
                if self.is_value_position_control_flow(nid, false) {
                    out.exprs.push(nid);
                }
            }
            SyntaxKind::PATH => {
                // Only inspect outermost full `PATH` (skip inner prefix `PATH` segments).
                let parent_kind =
                    (node.parent != u32::MAX).then(|| self.tree.nodes[node.parent as usize].kind);
                if !matches!(
                    parent_kind,
                    Some(SyntaxKind::PATH | SyntaxKind::USE_TREE | SyntaxKind::ATTR)
                ) {
                    out.paths.push(nid);
                }
            }
            SyntaxKind::IDENT_PAT => {
                if let Some((tid, name)) = self.extract_local_binding_ident(nid) {
                    out.bindings.push((nid, tid));
                    if self.is_closure_param_pat(nid) {
                        let known_ty = snap
                            .tok_locals
                            .get(&tid)
                            .is_some_and(|(_, ty, _, _)| ty.head_name() != Some("_"));
                        if !known_ty {
                            out.untyped_closure_param_names.insert(name);
                        }
                    }
                }
            }
            _ => {}
        }

        // Recurse into children (`MACRO_CALL` recurses into `PATH` for macro path resolution,
        // while `TOKEN_TREE` is skipped above).
        for child in self.tree.child_nodes(nid) {
            self.collect_sites_in_subtree(child, snap, out);
        }
    }

    fn is_direct_call_callee(&self, path_expr_nid: u32) -> bool {
        let parent = self.tree.nodes[path_expr_nid as usize].parent;
        if parent == u32::MAX || self.tree.nodes[parent as usize].kind != SyntaxKind::CALL_EXPR {
            return false;
        }
        self.tree.first_non_attr_child(parent) == Some(path_expr_nid)
    }

    fn is_value_position_control_flow(&self, nid: u32, is_if: bool) -> bool {
        let mut root = nid;
        if is_if {
            // Walk up to the outermost `IF_EXPR` in an `if ... else if ...` chain so inner
            // `else if` branches inherit the chain's statement vs value position.
            while let Some(p) = (self.tree.nodes[root as usize].parent != u32::MAX)
                .then_some(self.tree.nodes[root as usize].parent)
                && self.tree.nodes[p as usize].kind == SyntaxKind::IF_EXPR
            {
                root = p;
            }
            // An `if ... [else if ...]` chain without a terminal `else { ... }` always evaluates
            // to `()` (statement control flow).
            if !if_chain_has_terminal_else(self.tree, root) {
                return false;
            }
            // Do not double-count nested `else if` arms when the outer `IF_EXPR` is already
            // evaluated as a value expression.
            if root != nid {
                return false;
            }
        }
        let parent = self.tree.nodes[root as usize].parent;
        if parent == u32::MAX {
            return false;
        }
        match self.tree.nodes[parent as usize].kind {
            SyntaxKind::EXPR_STMT => {
                // `if ... { } else { };` or non-tail statement in `STMT_LIST` -> statement.
                let has_semi = self.tree.nodes[parent as usize].children.iter().any(|ch| {
                    matches!(*ch, Child::Tok(tid) if self.tree.tokens[tid as usize].kind == SyntaxKind::SEMICOLON)
                });
                if has_semi {
                    return false;
                }
                let gp = self.tree.nodes[parent as usize].parent;
                if gp != u32::MAX && self.tree.nodes[gp as usize].kind == SyntaxKind::STMT_LIST {
                    let is_last = self.tree.child_nodes(gp).last() == Some(parent);
                    if !is_last {
                        return false;
                    }
                    // Tail of a void function body doesn't produce a value.
                    let ggp = self.tree.nodes[gp as usize].parent;
                    if ggp == self.body_nid {
                        return !self.enclosing_fn_returns_unit();
                    }
                }
                true
            }
            SyntaxKind::STMT_LIST => {
                let is_last = self.tree.child_nodes(parent).last() == Some(root);
                if !is_last {
                    return false;
                }
                let gp = self.tree.nodes[parent as usize].parent;
                if gp == self.body_nid {
                    return !self.enclosing_fn_returns_unit();
                }
                true
            }
            _ => true,
        }
    }

    fn enclosing_fn_returns_unit(&self) -> bool {
        let start = self.tree.nodes[self.fn_nid as usize].byte_start;
        let end = self.tree.nodes[self.body_nid as usize].byte_start;
        if start == u32::MAX || start >= end {
            return true;
        }
        let hdr = self
            .src
            .get((start as usize).min(self.src.len())..(end as usize).min(self.src.len()))
            .unwrap_or("");
        sig_has_implicit_unit_return(hdr)
    }

    fn extract_local_binding_ident(&self, ident_pat_nid: u32) -> Option<(u32, String)> {
        let name_node = self.tree.find_child(ident_pat_nid, SyntaxKind::NAME)?;
        let tid = self.tree.first_ident_tok(name_node)?;
        let name = self.tree.tok_text(self.src, tid);
        if name.is_empty() || name == "_" {
            return None;
        }
        let has_binding_kw = self.tree.nodes[ident_pat_nid as usize]
            .children
            .iter()
            .any(|c| {
                matches!(
                    *c,
                    Child::Tok(t)
                        if matches!(
                            self.tree.tokens[t as usize].kind,
                            SyntaxKind::MUT_KW | SyntaxKind::REF_KW
                        )
                )
            });
        // Match `tier2/infer.rs:514`: bare uppercase idents without `mut`/`ref` in patterns
        // (e.g. `None`, `MAX_LEN`) are unit enum variants or constants, NOT local bindings.
        if !has_binding_kw && name.starts_with(|c: char| c.is_ascii_uppercase()) {
            return None;
        }
        Some((tid, name.to_owned()))
    }

    fn is_closure_param_pat(&self, pat_nid: u32) -> bool {
        let mut cur = self.tree.nodes[pat_nid as usize].parent;
        while cur != u32::MAX && cur != self.body_nid {
            match self.tree.nodes[cur as usize].kind {
                SyntaxKind::PARAM_LIST => {
                    let p = self.tree.nodes[cur as usize].parent;
                    return p != u32::MAX
                        && self.tree.nodes[p as usize].kind == SyntaxKind::CLOSURE_EXPR;
                }
                SyntaxKind::LET_STMT
                | SyntaxKind::LET_EXPR
                | SyntaxKind::MATCH_ARM
                | SyntaxKind::FOR_EXPR
                | SyntaxKind::BLOCK_EXPR => return false,
                _ => cur = self.tree.nodes[cur as usize].parent,
            }
        }
        false
    }

    // ========================================================================
    // 1. Direct Call Expressions (`CALL_EXPR`)
    // ========================================================================

    fn eval_call_expr(
        &self,
        call_nid: u32,
        snap: &FnStatsSnapshot,
        session: &mut Tier2Session<'_>,
        path_cache: &mut FilePathCache,
        resolved_defs: &mut FxHashMap<u32, Option<GlobalDefId>>,
        col: &mut StatsCollector,
    ) {
        let Some(callee_nid) = self.tree.first_non_attr_child(call_nid) else {
            col.calls.call_exprs.unresolved += 1;
            let off = self.tree.nodes[call_nid as usize].byte_start;
            col.record_failure(
                FailureReason::BodyParseError,
                SiteKind::Call,
                self.rel_file,
                self.line_idx,
                self.src,
                off,
                "call expression missing callee node".to_owned(),
            );
            return;
        };

        if self.tree.nodes[callee_nid as usize].kind != SyntaxKind::PATH_EXPR {
            // Indirect call `(f)(args)` / `get_cb()(args)`: resolved iff callee has known callable type.
            let is_callable = snap.expr_types.get(&callee_nid).is_some_and(|ty| {
                ty.is_closure()
                    || ty.is_fn_ptr()
                    || ty.is_callable_sig()
                    || (ty.path.len() == 1
                        && snap
                            .param_env
                            .bounds_by_param
                            .get(&ty.path[0])
                            .is_some_and(|bs| bs.iter().any(|b| b.fn_inputs.is_some())))
            });
            if is_callable {
                col.calls.call_exprs.resolved += 1;
                resolved_defs.insert(call_nid, None);
            } else {
                col.calls.call_exprs.unresolved += 1;
                let off = self.tree.nodes[callee_nid as usize].byte_start;
                let reason = if node_contains_error(self.tree, call_nid) {
                    FailureReason::BodyParseError
                } else if snap.expr_types.contains_key(&callee_nid) {
                    FailureReason::FnReturnTypeUnresolved
                } else {
                    FailureReason::ChainedReceiverUnknown
                };
                col.record_failure(
                    reason,
                    SiteKind::Call,
                    self.rel_file,
                    self.line_idx,
                    self.src,
                    off,
                    "indirect call target lacks known callable signature".to_owned(),
                );
            }
            return;
        }

        let Some(path_nid) = self.tree.find_child(callee_nid, SyntaxKind::PATH) else {
            col.calls.call_exprs.unresolved += 1;
            let off = self.tree.nodes[callee_nid as usize].byte_start;
            col.record_failure(
                FailureReason::BodyParseError,
                SiteKind::Call,
                self.rel_file,
                self.line_idx,
                self.src,
                off,
                "path callee missing PATH node".to_owned(),
            );
            return;
        };

        let (resolved, first_def, detail) =
            self.resolve_path_node(path_nid, true, snap, path_cache, col);
        if resolved {
            col.calls.call_exprs.resolved += 1;
            resolved_defs.insert(call_nid, first_def);
        } else {
            col.calls.call_exprs.unresolved += 1;
            let off = self.tree.nodes[callee_nid as usize].byte_start;
            let reason = self.classify_unresolved_path(path_nid, snap, session, col);
            col.record_failure(
                reason,
                SiteKind::Call,
                self.rel_file,
                self.line_idx,
                self.src,
                off,
                detail,
            );
        }
    }

    // ========================================================================
    // 2. Method Call Expressions (`METHOD_CALL_EXPR`)
    // ========================================================================

    fn eval_method_call(
        &self,
        mc_nid: u32,
        sites: &CollectedSites,
        snap: &FnStatsSnapshot,
        session: &mut Tier2Session<'_>,
        col: &mut StatsCollector,
    ) {
        let Some(nr) = self.tree.find_child(mc_nid, SyntaxKind::NAME_REF) else {
            col.calls.method_calls.unresolved += 1;
            let off = self.tree.nodes[mc_nid as usize].byte_start;
            col.record_failure(
                FailureReason::BodyParseError,
                SiteKind::MethodCall,
                self.rel_file,
                self.line_idx,
                self.src,
                off,
                "method call missing method name".to_owned(),
            );
            return;
        };
        let Some(method_tok) = self.tree.first_ident_tok(nr) else {
            col.calls.method_calls.unresolved += 1;
            let off = self.tree.nodes[mc_nid as usize].byte_start;
            col.record_failure(
                FailureReason::BodyParseError,
                SiteKind::MethodCall,
                self.rel_file,
                self.line_idx,
                self.src,
                off,
                "method call missing identifier token".to_owned(),
            );
            return;
        };
        let method_start = self.tree.tokens[method_tok as usize].byte_start;
        let method_name = self.tree.tok_text(self.src, method_tok);

        match snap.method_hits.get(&method_start) {
            Some((_, Some(hit), _)) if hit.ambiguous_defs.len() < 2 => {
                col.calls.method_calls.resolved += 1;
            }
            Some((_, Some(hit), _)) => {
                col.calls.method_calls.unresolved += 1;
                col.record_failure(
                    FailureReason::TraitMethodAmbiguous,
                    SiteKind::MethodCall,
                    self.rel_file,
                    self.line_idx,
                    self.src,
                    method_start,
                    format!(
                        "ambiguous trait method `.{method_name}()` ({} candidates)",
                        hit.ambiguous_defs.len()
                    ),
                );
            }
            Some((recv_ty, None, _)) => {
                col.calls.method_calls.unresolved += 1;
                let (reason, detail) = self.classify_failed_method_on_known_receiver(
                    mc_nid,
                    method_name,
                    recv_ty,
                    sites,
                    snap,
                    session,
                    col,
                );
                col.record_failure(
                    reason,
                    SiteKind::MethodCall,
                    self.rel_file,
                    self.line_idx,
                    self.src,
                    method_start,
                    detail,
                );
            }
            None => {
                col.calls.method_calls.unresolved += 1;
                let recv_node = self.tree.first_non_attr_child(mc_nid);
                let (reason, detail) =
                    self.classify_unknown_receiver(mc_nid, recv_node, method_name, sites, snap);
                col.record_failure(
                    reason,
                    SiteKind::MethodCall,
                    self.rel_file,
                    self.line_idx,
                    self.src,
                    method_start,
                    detail,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn classify_failed_method_on_known_receiver(
        &self,
        mc_nid: u32,
        method_name: &str,
        recv_ty: &TypeExpr,
        sites: &CollectedSites,
        snap: &FnStatsSnapshot,
        session: &mut Tier2Session<'_>,
        col: &StatsCollector,
    ) -> (FailureReason, String) {
        if node_contains_error(self.tree, mc_nid) {
            return (
                FailureReason::BodyParseError,
                format!("parse error around `.{method_name}()`"),
            );
        }
        let disp = recv_ty.display_string();
        if recv_ty.head_name() == Some("_") {
            if let Some(recv_node) = self.tree.first_non_attr_child(mc_nid)
                && self.is_untyped_closure_param_expr(recv_node, sites)
            {
                return (
                    FailureReason::ClosureParamUntyped,
                    format!("`.{method_name}()` on untyped closure parameter"),
                );
            }
            return (
                FailureReason::PartiallyUnknownWildcard,
                format!("`.{method_name}()` on wildcard receiver `{disp}`"),
            );
        }
        if recv_ty.is_impl_trait || recv_ty.is_dyn_trait {
            return (
                FailureReason::ImplTraitReturn,
                format!("`.{method_name}()` unresolved on opaque receiver `{disp}`"),
            );
        }
        let unref = unref_ty_shallow(recv_ty);
        if unref.path.len() == 2
            && !unref.is_global
            && (unref.path[0] == "Self" || snap.param_env.is_type_param(&unref.path[0]))
        {
            return (
                FailureReason::AssocProjectionUnresolved,
                format!("`.{method_name}()` on unnormalized projection `{disp}`"),
            );
        }
        if unref.path.len() == 1 && !unref.is_global && snap.param_env.is_type_param(&unref.path[0])
        {
            return (
                FailureReason::GenericParamUnresolved,
                format!("`.{method_name}()` unresolved on generic param `{disp}`"),
            );
        }
        if let Some(recv_node) = self.tree.first_non_attr_child(mc_nid)
            && snap.expr_unresolved_params.contains_key(&recv_node)
        {
            return (
                FailureReason::GenericParamUnresolved,
                format!("`.{method_name}()` on receiver `{disp}` with unbound generics"),
            );
        }

        if let Some(adt_gid) = session.resolve_type_for_stats(self.mod_scope(), &unref) {
            let head = self
                .engine
                .resolver
                .def_info(adt_gid, None)
                .map(|i| i.name)
                .unwrap_or_else(|| unref.head_name().unwrap_or("").to_owned());
            if !col.proc_macros_enabled && session.adt_has_non_builtin_derive(adt_gid, &head) {
                return (
                    FailureReason::ProcMacroDisabled,
                    format!(
                        "`.{method_name}()` unresolved on `{disp}` (proc-macro derive disabled)"
                    ),
                );
            }
            if session.ty_has_deref_impl_in_world(&unref) {
                let ladder = session.deref_chain(
                    self.crate_id,
                    self.from_mod,
                    self.inline_path,
                    self.enclosing_item,
                    &snap.param_env,
                    recv_ty,
                );
                let stepped_past_unref = ladder
                    .iter()
                    .any(|s| unref_ty_shallow(s).head_name() != unref.head_name());
                if !stepped_past_unref {
                    return (
                        FailureReason::DerefChainUnresolved,
                        format!(
                            "`.{method_name}()` failed; `Deref::Target` for `{disp}` did not normalize"
                        ),
                    );
                }
            }
            return (
                FailureReason::TraitBoundOrImplMissing,
                format!(
                    "`.{method_name}()` not found in inherent or in-scope trait impls for `{disp}`"
                ),
            );
        }

        if is_builtin_or_structural_ty(&unref) {
            if !session.has_sysroot_core() {
                return (
                    FailureReason::ExternalTypeUnresolved,
                    format!("`.{method_name}()` on `{disp}` (sysroot std/core not indexed)"),
                );
            }
            return (
                FailureReason::TraitBoundOrImplMissing,
                format!("`.{method_name}()` not proved on builtin/structural receiver `{disp}`"),
            );
        }

        (
            FailureReason::ExternalTypeUnresolved,
            format!(
                "`.{method_name}()` receiver type `{disp}` could not be resolved to a definition"
            ),
        )
    }

    fn classify_unknown_receiver(
        &self,
        parent_nid: u32,
        recv_node: Option<u32>,
        member_name: &str,
        sites: &CollectedSites,
        snap: &FnStatsSnapshot,
    ) -> (FailureReason, String) {
        if node_contains_error(self.tree, parent_nid) {
            return (
                FailureReason::BodyParseError,
                format!("parse error around `.{member_name}`"),
            );
        }
        let Some(rn) = recv_node else {
            return (
                FailureReason::BodyParseError,
                format!("missing receiver before `.{member_name}`"),
            );
        };
        let rk = self.tree.nodes[rn as usize].kind;
        if matches!(rk, SyntaxKind::MACRO_EXPR | SyntaxKind::MACRO_CALL) {
            return (
                FailureReason::MacroUnexpanded,
                format!("`.{member_name}` receiver is unexpanded macro"),
            );
        }
        if self.is_untyped_closure_param_expr(rn, sites) {
            return (
                FailureReason::ClosureParamUntyped,
                format!("`.{member_name}` on untyped closure parameter"),
            );
        }
        if rk == SyntaxKind::PATH_EXPR
            && let Some(txt) = self.simple_path_ident(rn)
            && snap.param_env.is_type_param(txt)
        {
            return (
                FailureReason::GenericParamUnresolved,
                format!("`.{member_name}` on generic param `{txt}`"),
            );
        }
        let (root_nid, root_desc) = self.trace_unknown_root_cause(rn, snap);
        let root_k = self.tree.nodes[root_nid as usize].kind;
        // If tracing backward along the receiver/binding chain terminates directly at an unexpanded
        // or feature-disabled macro (`command!().arg(...).get_matches()`), attribute the failure
        // honestly to `MacroUnexpanded` while preserving the exact root-cause location in `detail`.
        let root_is_macro = matches!(root_k, SyntaxKind::MACRO_EXPR | SyntaxKind::MACRO_CALL)
            || (root_k == SyntaxKind::METHOD_CALL_EXPR
                && self
                    .tree
                    .first_non_attr_child(root_nid)
                    .is_some_and(|mc_r| {
                        matches!(
                            self.tree.nodes[mc_r as usize].kind,
                            SyntaxKind::MACRO_EXPR | SyntaxKind::MACRO_CALL
                        ) && snap
                            .expr_types
                            .get(&mc_r)
                            .is_none_or(|t| matches!(t.head_name(), Some("!" | "_")))
                    }));
        if root_is_macro {
            return (
                FailureReason::MacroUnexpanded,
                format!("`.{member_name}` chained on macro result; root-cause: {root_desc}"),
            );
        }
        (
            FailureReason::ChainedReceiverUnknown,
            format!("`.{member_name}` receiver ({rk:?}) has unknown type; root-cause: {root_desc}"),
        )
    }

    /// Walk backward along a receiver chain and local `let` initializers (up to 12 hops)
    /// to identify the originating AST node where Tier 2 type inference first became unknown.
    fn trace_unknown_root_cause(&self, start_nid: u32, snap: &FnStatsSnapshot) -> (u32, String) {
        let mut cur = start_nid;
        let mut visited_locals: FxHashSet<&str> = FxHashSet::default();
        for _ in 0..12 {
            let k = self.tree.nodes[cur as usize].kind;
            match k {
                SyntaxKind::METHOD_CALL_EXPR
                | SyntaxKind::FIELD_EXPR
                | SyntaxKind::TRY_EXPR
                | SyntaxKind::AWAIT_EXPR
                | SyntaxKind::INDEX_EXPR
                | SyntaxKind::PAREN_EXPR
                | SyntaxKind::REF_EXPR
                | SyntaxKind::PREFIX_EXPR => {
                    if let Some(child) = self.tree.first_non_attr_child(cur)
                        && snap
                            .expr_types
                            .get(&child)
                            .is_none_or(|t| t.head_name() == Some("_"))
                    {
                        cur = child;
                        continue;
                    }
                    break;
                }
                SyntaxKind::PATH_EXPR => {
                    if let Some(vname) = self.simple_path_ident(cur)
                        && visited_locals.insert(vname)
                        && let Some(init_nid) = self.find_local_let_init_in_tree(cur, vname)
                    {
                        cur = init_nid;
                        continue;
                    }
                    break;
                }
                _ => break,
            }
        }
        let rk = self.tree.nodes[cur as usize].kind;
        let off = self.tree.nodes[cur as usize].byte_start;
        let (line, _) = self.line_idx.line_col(off);
        let snippet = truncate_snippet(self.tree.node_text(self.src, cur).trim());
        (cur, format!("{rk:?} at L{line} `{snippet}`"))
    }

    fn find_local_let_init_in_tree(&self, from_nid: u32, var_name: &str) -> Option<u32> {
        let target_off = self.tree.nodes[from_nid as usize].byte_start;
        let mut anc = self.tree.nodes[from_nid as usize].parent;
        for _ in 0..16 {
            if anc == u32::MAX || (anc as usize) >= self.tree.nodes.len() {
                break;
            }
            let ak = self.tree.nodes[anc as usize].kind;
            if ak == SyntaxKind::STMT_LIST {
                let mut best: Option<u32> = None;
                for ch in self.tree.child_nodes(anc) {
                    let cn = &self.tree.nodes[ch as usize];
                    if cn.kind != SyntaxKind::LET_STMT || cn.byte_start >= target_off {
                        continue;
                    }
                    let mut seen_eq = false;
                    let mut pat_nid = None;
                    let mut init_nid = None;
                    for &c in &cn.children {
                        match c {
                            Child::Tok(tid)
                                if self.tree.tokens[tid as usize].kind == SyntaxKind::EQ =>
                            {
                                seen_eq = true;
                            }
                            Child::Node(cid) => {
                                if !seen_eq && pat_nid.is_none() {
                                    pat_nid = Some(cid);
                                } else if seen_eq && init_nid.is_none() {
                                    init_nid = Some(cid);
                                }
                            }
                            _ => {}
                        }
                    }
                    if let (Some(pn), Some(inid)) = (pat_nid, init_nid)
                        && self
                            .tree
                            .node_text(self.src, pn)
                            .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                            .any(|tok| tok == var_name)
                    {
                        best = Some(inid);
                    }
                }
                if best.is_some() {
                    return best;
                }
            }
            if ak == SyntaxKind::FN {
                break;
            }
            anc = self.tree.nodes[anc as usize].parent;
        }
        None
    }

    // ========================================================================
    // 3. Field Access Expressions (`FIELD_EXPR`)
    // ========================================================================

    fn eval_field_expr(
        &self,
        fe_nid: u32,
        sites: &CollectedSites,
        snap: &FnStatsSnapshot,
        session: &mut Tier2Session<'_>,
        col: &mut StatsCollector,
    ) {
        let Some(nr) = self.tree.find_child(fe_nid, SyntaxKind::NAME_REF) else {
            col.paths.field_accesses.unresolved += 1;
            let off = self.tree.nodes[fe_nid as usize].byte_start;
            col.record_failure(
                FailureReason::BodyParseError,
                SiteKind::Field,
                self.rel_file,
                self.line_idx,
                self.src,
                off,
                "field access missing field name".to_owned(),
            );
            return;
        };
        let Some(field_tok) = self.tree.first_ident_tok(nr) else {
            col.paths.field_accesses.unresolved += 1;
            let off = self.tree.nodes[fe_nid as usize].byte_start;
            col.record_failure(
                FailureReason::BodyParseError,
                SiteKind::Field,
                self.rel_file,
                self.line_idx,
                self.src,
                off,
                "field access missing identifier/index token".to_owned(),
            );
            return;
        };
        let field_start = self.tree.tokens[field_tok as usize].byte_start;
        let field_name = self.tree.tok_text(self.src, field_tok);

        if snap.tuple_field_hits.contains_key(&field_start)
            || snap
                .field_hits
                .get(&field_start)
                .is_some_and(|(_, fdef, fty)| fdef.is_some() || fty.is_some())
        {
            col.paths.field_accesses.resolved += 1;
            return;
        }

        col.paths.field_accesses.unresolved += 1;
        let recv_node = self.tree.first_non_attr_child(fe_nid);
        let recv_ty_opt = snap
            .field_hits
            .get(&field_start)
            .map(|(r, _, _)| r)
            .or_else(|| recv_node.and_then(|rn| snap.expr_types.get(&rn)));

        let (reason, detail) = if let Some(recv_ty) = recv_ty_opt {
            self.classify_failed_field_on_known_receiver(
                fe_nid, field_name, recv_ty, sites, snap, session, col,
            )
        } else {
            self.classify_unknown_receiver(fe_nid, recv_node, field_name, sites, snap)
        };
        col.record_failure(
            reason,
            SiteKind::Field,
            self.rel_file,
            self.line_idx,
            self.src,
            field_start,
            detail,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn classify_failed_field_on_known_receiver(
        &self,
        fe_nid: u32,
        field_name: &str,
        recv_ty: &TypeExpr,
        sites: &CollectedSites,
        snap: &FnStatsSnapshot,
        session: &mut Tier2Session<'_>,
        col: &StatsCollector,
    ) -> (FailureReason, String) {
        if node_contains_error(self.tree, fe_nid) {
            return (
                FailureReason::BodyParseError,
                format!("parse error around `.{field_name}`"),
            );
        }
        let disp = recv_ty.display_string();
        if recv_ty.head_name() == Some("_") {
            if let Some(rn) = self.tree.first_non_attr_child(fe_nid)
                && self.is_untyped_closure_param_expr(rn, sites)
            {
                return (
                    FailureReason::ClosureParamUntyped,
                    format!("`.{field_name}` on untyped closure parameter"),
                );
            }
            return (
                FailureReason::PartiallyUnknownWildcard,
                format!("`.{field_name}` on wildcard type `{disp}`"),
            );
        }
        if recv_ty.is_impl_trait || recv_ty.is_dyn_trait {
            return (
                FailureReason::ImplTraitReturn,
                format!("`.{field_name}` on opaque type `{disp}`"),
            );
        }
        let unref = unref_ty_shallow(recv_ty);
        if unref.path.len() == 1 && !unref.is_global && snap.param_env.is_type_param(&unref.path[0])
        {
            return (
                FailureReason::GenericParamUnresolved,
                format!("`.{field_name}` on generic parameter `{disp}`"),
            );
        }
        if let Some(adt_gid) = session.resolve_type_for_stats(self.mod_scope(), &unref) {
            let head = self
                .engine
                .resolver
                .def_info(adt_gid, None)
                .map(|i| i.name)
                .unwrap_or_else(|| unref.head_name().unwrap_or("").to_owned());
            if !col.proc_macros_enabled && session.adt_has_non_builtin_derive(adt_gid, &head) {
                return (
                    FailureReason::ProcMacroDisabled,
                    format!("`.{field_name}` unresolved on `{disp}` (proc-macro disabled)"),
                );
            }
            if session.ty_has_deref_impl_in_world(&unref) {
                let ladder = session.deref_chain(
                    self.crate_id,
                    self.from_mod,
                    self.inline_path,
                    self.enclosing_item,
                    &snap.param_env,
                    recv_ty,
                );
                let stepped = ladder
                    .iter()
                    .any(|s| unref_ty_shallow(s).head_name() != unref.head_name());
                if !stepped {
                    return (
                        FailureReason::DerefChainUnresolved,
                        format!(
                            "`.{field_name}` failed; `Deref::Target` for `{disp}` did not normalize"
                        ),
                    );
                }
            }
            return (
                FailureReason::FieldUnresolved,
                format!("field `.{field_name}` not found on resolved type `{disp}`"),
            );
        }
        if is_builtin_or_structural_ty(&unref) {
            return (
                FailureReason::FieldUnresolved,
                format!("field `.{field_name}` not found on `{disp}`"),
            );
        }
        (
            FailureReason::ExternalTypeUnresolved,
            format!("`.{field_name}` receiver type `{disp}` could not be resolved"),
        )
    }

    // ========================================================================
    // 4. Path & Identifier Resolution (`PATH`)
    // ========================================================================

    fn eval_path(
        &self,
        path_nid: u32,
        snap: &FnStatsSnapshot,
        session: &mut Tier2Session<'_>,
        path_cache: &mut FilePathCache,
        col: &mut StatsCollector,
    ) {
        let (resolved, _, detail) = self.resolve_path_node(path_nid, false, snap, path_cache, col);
        if resolved {
            col.paths.resolved += 1;
        } else {
            col.paths.unresolved += 1;
            let off = self.tree.nodes[path_nid as usize].byte_start;
            let reason = self.classify_unresolved_path(path_nid, snap, session, col);
            col.record_failure(
                reason,
                SiteKind::Path,
                self.rel_file,
                self.line_idx,
                self.src,
                off,
                detail,
            );
        }
    }

    fn resolve_path_node(
        &self,
        path_nid: u32,
        is_call_callee: bool,
        snap: &FnStatsSnapshot,
        path_cache: &mut FilePathCache,
        col: &mut StatsCollector,
    ) -> (bool, Option<GlobalDefId>, String) {
        col.tier1_invocations += 1;
        let (segs, is_global, last_tok_opt) =
            extract_path_segs_and_last_tok(self.tree, self.src, path_nid);
        let raw_path = self.tree.node_text(self.src, path_nid).trim();
        let Some(last_tok) = last_tok_opt else {
            return (false, None, format!("empty or malformed path `{raw_path}`"));
        };
        if segs.is_empty() {
            return (false, None, format!("empty path `{raw_path}`"));
        }
        let last_start = self.tree.tokens[last_tok as usize].byte_start;
        let parent_kind = {
            let p = self.tree.nodes[path_nid as usize].parent;
            (p != u32::MAX).then(|| self.tree.nodes[p as usize].kind)
        };

        // Fast Tier 1 lexical/builtin checks (1:1 with `goto_def_in_source`).
        if !is_global && segs.len() == 1 {
            let name = segs[0].as_str();
            if parent_kind == Some(SyntaxKind::PATH_TYPE) && is_primitive_type_name(name) {
                return (true, None, String::new());
            }
            if name == "Self" && self.enclosing_item.is_some() {
                return (true, None, String::new());
            }
            if name == "crate" || name == "super" {
                return (true, None, String::new());
            }
            // Local variable (including untyped closure params via `resolve_local_in_tree`).
            if matches!(parent_kind, Some(SyntaxKind::PATH_EXPR))
                && (snap.tok_locals.contains_key(&last_tok)
                    || resolve_local_in_tree(self.tree, self.src, last_start).is_some())
            {
                return (true, None, String::new());
            }
            // Generic type/const parameter in scope.
            if snap.param_env.is_type_param(name)
                || resolve_generic_type_param_in_tree(self.tree, self.src, last_start).is_some()
            {
                return (true, None, String::new());
            }
            // Nested local `fn` inside this function body.
            if (is_call_callee || parent_kind == Some(SyntaxKind::PATH_EXPR))
                && snap.local_fn_names.contains(name)
            {
                return (true, None, String::new());
            }
            // Block-local `const` / `static` or `struct` / `enum` / `trait` / `type` / `mod`.
            if self
                .engine
                .lookup_lexical_value_item(self.tree, self.crate_id, self.src, last_start, name)
                .is_some()
                || matches!(
                    self.engine.lookup_lexical_type_binding(
                        self.tree,
                        self.crate_id,
                        self.src,
                        last_start,
                        name
                    ),
                    Some(crate::engine::LexicalTypeBinding::LocalItem { .. })
                )
            {
                return (true, None, String::new());
            }
        }
        // Block-local `Enum::Variant` or `LocalStruct::assoc` (e.g. `State::Verbatim`, `Tok::Int`).
        if !is_global
            && segs.len() == 2
            && let Some(crate::engine::LexicalTypeBinding::LocalItem { item_nid, kind, .. }) =
                self.engine.lookup_lexical_type_binding(
                    self.tree,
                    self.crate_id,
                    self.src,
                    last_start,
                    &segs[0],
                )
            && self
                .engine
                .resolve_local_type_member_nid(
                    self.tree, self.src, last_start, item_nid, kind, &segs[0], &segs[1],
                )
                .is_some()
        {
            return (true, None, String::new());
        }

        // Per-file memoized fast path for ordinary non-macro, non-fn-local-use module paths.
        let is_macro_path = parent_kind == Some(SyntaxKind::MACRO_CALL);
        let has_type_anchor = path_has_type_anchor(self.tree, path_nid);
        let can_use_file_cache = !is_macro_path
            && !has_type_anchor
            && !self.has_fn_local_uses
            && !(!is_global && segs.len() >= 2 && snap.param_env.is_type_param(&segs[0]))
            && !(!is_global && segs[0] == "Self");

        if can_use_file_cache {
            let cache_key = (
                self.from_mod,
                self.inline_path.to_vec(),
                self.enclosing_item,
                is_global,
                segs.clone(),
            );
            if let Some(cached) = path_cache.get(&cache_key) {
                if !cached.is_empty() {
                    return (true, cached.first().copied(), String::new());
                }
                return (
                    false,
                    None,
                    format!("unresolved path `{}`", truncate_snippet(raw_path)),
                );
            }
            let seg_refs: Vec<&str> = segs.iter().map(String::as_str).collect();
            let direct = self.engine.resolver.resolve_path_with_overlay(
                self.crate_id,
                self.from_mod,
                self.inline_path,
                self.enclosing_item,
                &seg_refs,
                is_global,
                0,
                None,
            );
            if !direct.is_empty() {
                let first = direct.first().copied();
                path_cache.insert(cache_key, direct);
                return (true, first, String::new());
            }
            // Fall through to full `resolve_cursor_target_with_confidence` (handles primitive
            // associated paths like `u8::MAX`, extern crates, etc.), then cache result!
            let analysis = analyze_cursor_in_tree(self.tree, self.src, last_start);
            let res = self.engine.resolve_cursor_target_with_confidence(
                self.tree,
                self.crate_id,
                self.file_id,
                self.src,
                last_start,
                &analysis,
                None,
                None,
            );
            if !res.defs.is_empty() && res.confidence != ResolutionConfidence::Fallback {
                let first = res.defs.first().copied();
                path_cache.insert(cache_key, res.defs);
                return (true, first, String::new());
            }
            path_cache.insert(cache_key, Vec::new());
            return (
                false,
                None,
                format!("unresolved path `{}`", truncate_snippet(raw_path)),
            );
        }

        // Full Tier 1 cursor target resolution (handles macros, `Self::...`, `T::Assoc`, fn-local `use`).
        let analysis = analyze_cursor_in_tree(self.tree, self.src, last_start);
        let res = self.engine.resolve_cursor_target_with_confidence(
            self.tree,
            self.crate_id,
            self.file_id,
            self.src,
            last_start,
            &analysis,
            None,
            None,
        );
        if !res.defs.is_empty() && res.confidence != ResolutionConfidence::Fallback {
            return (true, res.defs.first().copied(), String::new());
        }
        // Fallback check for `CursorTarget::MacroCall` or qualified path where `analyze_cursor_in_tree`
        // might sit on a turbofish segment: re-try direct `resolve_path_with_overlay`.
        if !is_macro_path {
            let seg_refs: Vec<&str> = segs.iter().map(String::as_str).collect();
            let direct = self.engine.resolver.resolve_path_with_overlay(
                self.crate_id,
                self.from_mod,
                self.inline_path,
                self.enclosing_item,
                &seg_refs,
                is_global,
                0,
                None,
            );
            if !direct.is_empty() {
                return (true, direct.first().copied(), String::new());
            }
        }
        let kind_lbl = if is_macro_path { "macro" } else { "path" };
        (
            false,
            None,
            format!("unresolved {kind_lbl} `{}`", truncate_snippet(raw_path)),
        )
    }

    fn classify_unresolved_path(
        &self,
        path_nid: u32,
        snap: &FnStatsSnapshot,
        session: &mut Tier2Session<'_>,
        col: &StatsCollector,
    ) -> FailureReason {
        if node_contains_error(self.tree, path_nid) {
            return FailureReason::BodyParseError;
        }
        let (segs, is_global, _) = extract_path_segs_and_last_tok(self.tree, self.src, path_nid);
        if segs.is_empty() {
            return FailureReason::BodyParseError;
        }
        let parent_kind = {
            let p = self.tree.nodes[path_nid as usize].parent;
            (p != u32::MAX).then(|| self.tree.nodes[p as usize].kind)
        };

        // 1. Generic parameter or `Self` associated path (`T::Assoc`, `Self::Output`).
        if !is_global && segs.len() >= 2 {
            if snap.param_env.is_type_param(&segs[0]) {
                return if parent_kind == Some(SyntaxKind::PATH_TYPE) {
                    FailureReason::AssocProjectionUnresolved
                } else {
                    FailureReason::GenericParamUnresolved
                };
            }
            if segs[0] == "Self" {
                return if parent_kind == Some(SyntaxKind::PATH_TYPE) {
                    FailureReason::AssocProjectionUnresolved
                } else {
                    FailureReason::UnresolvedPathOrImport
                };
            }
        }

        // 2. Associated item on a resolved prefix type (e.g. `Cli::try_parse()` with `#[derive(Parser)]`
        //    or `ext::Type::missing()`).
        if segs.len() >= 2 {
            let prefix_refs: Vec<&str> =
                segs[..segs.len() - 1].iter().map(String::as_str).collect();
            let prefix_defs = self.engine.resolver.resolve_path_with_overlay(
                self.crate_id,
                self.from_mod,
                self.inline_path,
                self.enclosing_item,
                &prefix_refs,
                is_global,
                0,
                None,
            );
            if let Some(&pdef) = prefix_defs.first() {
                let unwrapped = self
                    .engine
                    .resolver
                    .unwrap_type_alias_with_overlay(pdef, 0, None);
                if let Some(pinfo) = self.engine.resolver.def_info(unwrapped, None) {
                    if !col.proc_macros_enabled
                        && matches!(pinfo.kind, DefKind::Struct | DefKind::Enum | DefKind::Union)
                        && session.adt_has_non_builtin_derive(unwrapped, &pinfo.name)
                    {
                        return FailureReason::ProcMacroDisabled;
                    }
                    let is_ext = self
                        .engine
                        .world
                        .crates()
                        .get(unwrapped.crate_id as usize)
                        .is_some_and(|c| c.is_workspace == 0);
                    if is_ext {
                        return FailureReason::ExternalTypeUnresolved;
                    }
                }
            }
        }

        // 3. Path rooted in an external / sysroot crate (or builtin std prelude when `--no-std`).
        let first = segs[0].as_str();
        if matches!(first, "std" | "core" | "alloc" | "proc_macro")
            || self
                .engine
                .world
                .resolve_extern_crate(self.crate_id, first)
                .is_some()
        {
            if !col.proc_macros_enabled && parent_kind == Some(SyntaxKind::MACRO_CALL) {
                return FailureReason::ProcMacroDisabled;
            }
            return FailureReason::ExternalTypeUnresolved;
        }
        if segs.len() == 1 && !session.has_sysroot_core() && is_std_prelude_name(first) {
            return FailureReason::ExternalTypeUnresolved;
        }

        // 4. Unresolved macro invocation path.
        if parent_kind == Some(SyntaxKind::MACRO_CALL) {
            if !col.proc_macros_enabled && is_common_proc_macro_name(first) {
                return FailureReason::ProcMacroDisabled;
            }
            return FailureReason::MacroUnexpanded;
        }

        FailureReason::UnresolvedPathOrImport
    }

    // ========================================================================
    // 5. Local Bindings (`types.bindings`)
    // ========================================================================

    fn eval_binding(
        &self,
        pat_nid: u32,
        name_tid: u32,
        sites: &CollectedSites,
        snap: &FnStatsSnapshot,
        session: &mut Tier2Session<'_>,
        col: &mut StatsCollector,
    ) {
        let name = self.tree.tok_text(self.src, name_tid);
        let tok_start = self.tree.tokens[name_tid as usize].byte_start;
        let ty_opt = snap.tok_locals.get(&name_tid).map(|(_, ty, _, _)| ty);
        let unres = snap
            .decl_unresolved_params
            .get(&name_tid)
            .map(Vec::as_slice)
            .unwrap_or(&[]);

        match classify_type(ty_opt, unres) {
            TypeKnowledge::Known => {
                col.types.bindings.known += 1;
            }
            TypeKnowledge::PartiallyUnknown => {
                col.types.bindings.partially_unknown += 1;
                let ty = ty_opt.expect("partially unknown requires Some(ty)");
                let disp = ty.display_string();
                let (reason, detail) = if !unres.is_empty() {
                    (
                        FailureReason::GenericParamUnresolved,
                        format!(
                            "binding `{name}: {disp}` has unbound generic param(s): {}",
                            unres.join(", ")
                        ),
                    )
                } else if ty.is_closure() || self.is_closure_param_pat(pat_nid) {
                    (
                        FailureReason::ClosureParamUntyped,
                        format!("closure binding `{name}: {disp}` has untyped param/output"),
                    )
                } else {
                    (
                        FailureReason::PartiallyUnknownWildcard,
                        format!("binding `{name}: {disp}` contains unresolved `_`"),
                    )
                };
                col.record_failure(
                    reason,
                    SiteKind::Binding,
                    self.rel_file,
                    self.line_idx,
                    self.src,
                    tok_start,
                    detail,
                );
            }
            TypeKnowledge::Unknown => {
                col.types.bindings.unknown += 1;
                let (reason, detail) =
                    self.classify_unknown_binding(pat_nid, name, sites, snap, session, col);
                col.record_failure(
                    reason,
                    SiteKind::Binding,
                    self.rel_file,
                    self.line_idx,
                    self.src,
                    tok_start,
                    detail,
                );
            }
        }
    }

    fn classify_unknown_binding(
        &self,
        pat_nid: u32,
        name: &str,
        sites: &CollectedSites,
        snap: &FnStatsSnapshot,
        session: &mut Tier2Session<'_>,
        col: &StatsCollector,
    ) -> (FailureReason, String) {
        if self.is_closure_param_pat(pat_nid) {
            return (
                FailureReason::ClosureParamUntyped,
                format!("closure parameter `{name}` has no explicit or propagated type"),
            );
        }
        // Walk ancestors to find the owning construct (`LET_STMT`, `FOR_EXPR`, `MATCH_ARM`, `LET_EXPR`).
        let mut cur = self.tree.nodes[pat_nid as usize].parent;
        while cur != u32::MAX && cur != self.body_nid {
            match self.tree.nodes[cur as usize].kind {
                SyntaxKind::FOR_EXPR => {
                    return (
                        FailureReason::ForLoopIterUnresolved,
                        format!("`for {name} in ...` failed `IntoIterator::Item` inference"),
                    );
                }
                SyntaxKind::LET_STMT => {
                    if node_contains_error(self.tree, cur) {
                        return (
                            FailureReason::BodyParseError,
                            format!("parse error in `let {name}` statement"),
                        );
                    }
                    let rhs_opt = find_let_stmt_rhs(self.tree, cur);
                    let Some(rhs) = rhs_opt else {
                        return (
                            FailureReason::PatternBindingUntyped,
                            format!("uninitialized `let {name};` without type annotation"),
                        );
                    };
                    if snap.expr_types.contains_key(&rhs) {
                        return (
                            FailureReason::PatternBindingUntyped,
                            format!("pattern destructuring for `{name}` failed despite typed RHS"),
                        );
                    }
                    let (r, d) = self.classify_unknown_expr(rhs, sites, None, snap, session, col);
                    return (r, format!("binding `{name}` <- {d}"));
                }
                SyntaxKind::MATCH_ARM => {
                    let match_nid = self.tree.nodes[cur as usize].parent;
                    let match_expr = (match_nid != u32::MAX)
                        .then(|| self.tree.nodes[match_nid as usize].parent)
                        .filter(|&p| {
                            p != u32::MAX
                                && self.tree.nodes[p as usize].kind == SyntaxKind::MATCH_EXPR
                        });
                    if let Some(me) = match_expr
                        && let Some(scrut) = self.tree.first_non_attr_child(me)
                        && !snap.expr_types.contains_key(&scrut)
                    {
                        let (r, d) =
                            self.classify_unknown_expr(scrut, sites, None, snap, session, col);
                        return (r, format!("match binding `{name}` <- scrutinee: {d}"));
                    }
                    return (
                        FailureReason::PatternBindingUntyped,
                        format!("match pattern binding `{name}` was not typed"),
                    );
                }
                SyntaxKind::LET_EXPR => {
                    if let Some(rhs) = find_let_expr_rhs(self.tree, cur)
                        && !snap.expr_types.contains_key(&rhs)
                    {
                        let (r, d) =
                            self.classify_unknown_expr(rhs, sites, None, snap, session, col);
                        return (r, format!("`if/while let` binding `{name}` <- {d}"));
                    }
                    return (
                        FailureReason::PatternBindingUntyped,
                        format!("`if/while let` pattern binding `{name}` was not typed"),
                    );
                }
                SyntaxKind::BLOCK_EXPR => break,
                _ => cur = self.tree.nodes[cur as usize].parent,
            }
        }
        (
            FailureReason::PatternBindingUntyped,
            format!("local binding `{name}` was not typed"),
        )
    }

    // ========================================================================
    // 6. Value Expressions (`types.expressions`)
    // ========================================================================

    fn eval_expr(
        &self,
        expr_nid: u32,
        sites: &CollectedSites,
        call_resolved_defs: &FxHashMap<u32, Option<GlobalDefId>>,
        snap: &FnStatsSnapshot,
        session: &mut Tier2Session<'_>,
        col: &mut StatsCollector,
    ) {
        let mut ty_opt = snap.expr_types.get(&expr_nid);
        let unres = snap
            .expr_unresolved_params
            .get(&expr_nid)
            .map(Vec::as_slice)
            .unwrap_or(&[]);

        // A resolved `CALL_EXPR` or `METHOD_CALL_EXPR` targeting a `fn` with NO `-> RetTy`
        // (implicit unit `()`) is genuinely known to have type `()`; `parse_fn_sig` simply stores
        // `ret_ty: None` when `->` is omitted.
        let unit_fallback = TypeExpr::simple("()");
        if ty_opt.is_none()
            && self.is_resolved_implicit_unit_call(expr_nid, call_resolved_defs, snap)
        {
            ty_opt = Some(&unit_fallback);
        }

        let off = self.tree.nodes[expr_nid as usize].byte_start;
        match classify_type(ty_opt, unres) {
            TypeKnowledge::Known => {
                col.types.expressions.known += 1;
            }
            TypeKnowledge::PartiallyUnknown => {
                col.types.expressions.partially_unknown += 1;
                let ty = ty_opt.expect("partially unknown requires Some(ty)");
                let disp = ty.display_string();
                let (reason, detail) = if !unres.is_empty() {
                    (
                        FailureReason::GenericParamUnresolved,
                        format!(
                            "expr `{disp}` has unbound generic param(s): {}",
                            unres.join(", ")
                        ),
                    )
                } else if ty.is_closure() {
                    (
                        FailureReason::ClosureParamUntyped,
                        format!("closure `{disp}` has untyped parameter(s) or return"),
                    )
                } else {
                    (
                        FailureReason::PartiallyUnknownWildcard,
                        format!("expr `{disp}` contains unresolved `_`"),
                    )
                };
                col.record_failure(
                    reason,
                    SiteKind::Expr,
                    self.rel_file,
                    self.line_idx,
                    self.src,
                    off,
                    detail,
                );
            }
            TypeKnowledge::Unknown => {
                col.types.expressions.unknown += 1;
                let (reason, detail) = self.classify_unknown_expr(
                    expr_nid,
                    sites,
                    Some(call_resolved_defs),
                    snap,
                    session,
                    col,
                );
                col.record_failure(
                    reason,
                    SiteKind::Expr,
                    self.rel_file,
                    self.line_idx,
                    self.src,
                    off,
                    detail,
                );
            }
        }
    }

    fn is_resolved_implicit_unit_call(
        &self,
        expr_nid: u32,
        call_resolved_defs: &FxHashMap<u32, Option<GlobalDefId>>,
        snap: &FnStatsSnapshot,
    ) -> bool {
        match self.tree.nodes[expr_nid as usize].kind {
            SyntaxKind::METHOD_CALL_EXPR => {
                let Some(nr) = self.tree.find_child(expr_nid, SyntaxKind::NAME_REF) else {
                    return false;
                };
                let Some(mtok) = self.tree.first_ident_tok(nr) else {
                    return false;
                };
                let mstart = self.tree.tokens[mtok as usize].byte_start;
                let Some((_, Some(hit), _)) = snap.method_hits.get(&mstart) else {
                    return false;
                };
                if hit.ambiguous_defs.len() >= 2 {
                    return false;
                }
                self.engine
                    .resolver
                    .def_info(hit.method_def, None)
                    .is_some_and(|info| {
                        info.kind == DefKind::Fn && sig_has_implicit_unit_return(&info.signature)
                    })
            }
            SyntaxKind::CALL_EXPR => {
                let Some(def_opt) = call_resolved_defs.get(&expr_nid) else {
                    return false;
                };
                if let Some(def_id) = *def_opt {
                    return self
                        .engine
                        .resolver
                        .def_info(def_id, None)
                        .is_some_and(|info| {
                            info.kind == DefKind::Fn
                                && sig_has_implicit_unit_return(&info.signature)
                        });
                }
                // Local nested `fn` or local closure returning implicit `()`.
                if let Some(callee) = self.tree.first_non_attr_child(expr_nid)
                    && let Some(ident) = self.simple_path_ident(callee)
                    && snap.local_fn_names.contains(ident)
                {
                    return true;
                }
                false
            }
            _ => false,
        }
    }

    fn classify_unknown_expr(
        &self,
        expr_nid: u32,
        sites: &CollectedSites,
        call_resolved_defs: Option<&FxHashMap<u32, Option<GlobalDefId>>>,
        snap: &FnStatsSnapshot,
        session: &mut Tier2Session<'_>,
        col: &StatsCollector,
    ) -> (FailureReason, String) {
        if node_contains_error(self.tree, expr_nid) {
            return (
                FailureReason::BodyParseError,
                "expression contains syntax parse error".to_owned(),
            );
        }
        let kind = self.tree.nodes[expr_nid as usize].kind;
        match kind {
            SyntaxKind::MACRO_CALL | SyntaxKind::MACRO_EXPR => {
                let mnode = if kind == SyntaxKind::MACRO_EXPR {
                    self.tree.first_non_attr_child(expr_nid).unwrap_or(expr_nid)
                } else {
                    expr_nid
                };
                let mname = self
                    .tree
                    .find_child(mnode, SyntaxKind::PATH)
                    .map(|p| self.tree.node_text(self.src, p).trim())
                    .unwrap_or("macro");
                (
                    FailureReason::MacroUnexpanded,
                    format!("macro `{mname}!` is not expanded during expression inference"),
                )
            }
            SyntaxKind::METHOD_CALL_EXPR => {
                let mtok = self
                    .tree
                    .find_child(expr_nid, SyntaxKind::NAME_REF)
                    .and_then(|nr| self.tree.first_ident_tok(nr));
                if let Some(tid) = mtok {
                    let mstart = self.tree.tokens[tid as usize].byte_start;
                    let mname = self.tree.tok_text(self.src, tid);
                    match snap.method_hits.get(&mstart) {
                        Some((_, Some(hit), None)) => {
                            if hit.ambiguous_defs.len() >= 2 {
                                return (
                                    FailureReason::TraitMethodAmbiguous,
                                    format!("ambiguous trait method `.{mname}()`"),
                                );
                            }
                            if let Some(minfo) = self.engine.resolver.def_info(hit.method_def, None)
                            {
                                return classify_resolved_fn_missing_ret(
                                    &format!(".{mname}()"),
                                    &minfo.signature,
                                );
                            }
                            return (
                                FailureReason::FnReturnTypeUnresolved,
                                format!("resolved `.{mname}()` return type not inferred"),
                            );
                        }
                        Some((recv_ty, None, _)) => {
                            return self.classify_failed_method_on_known_receiver(
                                expr_nid, mname, recv_ty, sites, snap, session, col,
                            );
                        }
                        _ => {
                            let rn = self.tree.first_non_attr_child(expr_nid);
                            return self
                                .classify_unknown_receiver(expr_nid, rn, mname, sites, snap);
                        }
                    }
                }
                (
                    FailureReason::BodyParseError,
                    "malformed method call expression".to_owned(),
                )
            }
            SyntaxKind::CALL_EXPR => {
                if let Some(map) = call_resolved_defs
                    && let Some(def_opt) = map.get(&expr_nid)
                {
                    if let Some(def_id) = *def_opt
                        && let Some(info) = self.engine.resolver.def_info(def_id, None)
                    {
                        return classify_resolved_fn_missing_ret(&info.name, &info.signature);
                    }
                    return (
                        FailureReason::FnReturnTypeUnresolved,
                        "resolved call return type was not inferred".to_owned(),
                    );
                }
                if let Some(callee) = self.tree.first_non_attr_child(expr_nid)
                    && let Some(path_nid) = self.tree.find_child(callee, SyntaxKind::PATH)
                {
                    let reason = self.classify_unresolved_path(path_nid, snap, session, col);
                    let raw = truncate_snippet(self.tree.node_text(self.src, path_nid).trim());
                    return (reason, format!("callee `{raw}` unresolved"));
                }
                (
                    FailureReason::FnReturnTypeUnresolved,
                    "call expression return type unknown".to_owned(),
                )
            }
            SyntaxKind::FIELD_EXPR => {
                let ftok = self
                    .tree
                    .find_child(expr_nid, SyntaxKind::NAME_REF)
                    .and_then(|nr| self.tree.first_ident_tok(nr));
                if let Some(tid) = ftok {
                    let fstart = self.tree.tokens[tid as usize].byte_start;
                    let fname = self.tree.tok_text(self.src, tid);
                    let rn = self.tree.first_non_attr_child(expr_nid);
                    let rty_opt = snap
                        .field_hits
                        .get(&fstart)
                        .map(|(r, _, _)| r)
                        .or_else(|| rn.and_then(|r| snap.expr_types.get(&r)));
                    if let Some(rty) = rty_opt {
                        return self.classify_failed_field_on_known_receiver(
                            expr_nid, fname, rty, sites, snap, session, col,
                        );
                    }
                    return self.classify_unknown_receiver(expr_nid, rn, fname, sites, snap);
                }
                (
                    FailureReason::BodyParseError,
                    "malformed field expression".to_owned(),
                )
            }
            SyntaxKind::PATH_EXPR => {
                if self.is_untyped_closure_param_expr(expr_nid, sites) {
                    let ident = self.simple_path_ident(expr_nid).unwrap_or("_");
                    return (
                        FailureReason::ClosureParamUntyped,
                        format!("reference to untyped closure parameter `{ident}`"),
                    );
                }
                if let Some(path_nid) = self.tree.find_child(expr_nid, SyntaxKind::PATH) {
                    let (_, _, last_tok) =
                        extract_path_segs_and_last_tok(self.tree, self.src, path_nid);
                    if let Some(tid) = last_tok {
                        let tstart = self.tree.tokens[tid as usize].byte_start;
                        let name = self.tree.tok_text(self.src, tid);
                        if resolve_local_in_tree(self.tree, self.src, tstart).is_some() {
                            return (
                                FailureReason::PatternBindingUntyped,
                                format!("local variable `{name}` has unknown type"),
                            );
                        }
                        if snap.local_fn_names.contains(name) {
                            return (
                                FailureReason::UnsupportedExprKind,
                                format!("local fn-item `{name}` used as value expression"),
                            );
                        }
                        let (segs, is_global, _) =
                            extract_path_segs_and_last_tok(self.tree, self.src, path_nid);
                        let seg_refs: Vec<&str> = segs.iter().map(String::as_str).collect();
                        let defs = self.engine.resolver.resolve_path_with_overlay(
                            self.crate_id,
                            self.from_mod,
                            self.inline_path,
                            self.enclosing_item,
                            &seg_refs,
                            is_global,
                            0,
                            None,
                        );
                        if let Some(&first) = defs.first()
                            && let Some(info) = self.engine.resolver.def_info(first, None)
                        {
                            if info.kind == DefKind::Fn {
                                return (
                                    FailureReason::UnsupportedExprKind,
                                    format!("fn-item `{}` used as value expression", info.name),
                                );
                            }
                            return (
                                FailureReason::FnReturnTypeUnresolved,
                                format!(
                                    "resolved {} `{}` signature type not parsed",
                                    info.kind.as_str(),
                                    info.name
                                ),
                            );
                        }
                    }
                    let reason = self.classify_unresolved_path(path_nid, snap, session, col);
                    let raw = truncate_snippet(self.tree.node_text(self.src, path_nid).trim());
                    return (reason, format!("path expression `{raw}` unresolved"));
                }
                (
                    FailureReason::UnresolvedPathOrImport,
                    "path expression unresolved".to_owned(),
                )
            }
            SyntaxKind::INDEX_EXPR => {
                let base = self.tree.first_non_attr_child(expr_nid);
                if let Some(bn) = base
                    && let Some(bty) = snap.expr_types.get(&bn)
                {
                    return (
                        FailureReason::TraitBoundOrImplMissing,
                        format!("`Index::Output` not proved for `{}`", bty.display_string()),
                    );
                }
                (
                    FailureReason::ChainedReceiverUnknown,
                    "index expression base has unknown type".to_owned(),
                )
            }
            SyntaxKind::AWAIT_EXPR => {
                let base = self.tree.first_non_attr_child(expr_nid);
                if let Some(bn) = base
                    && let Some(bty) = snap.expr_types.get(&bn)
                {
                    if bty.is_impl_trait || bty.is_dyn_trait {
                        return (
                            FailureReason::ImplTraitReturn,
                            format!(
                                "`.await` on opaque `{}` without `Output` binding",
                                bty.display_string()
                            ),
                        );
                    }
                    return (
                        FailureReason::TraitBoundOrImplMissing,
                        format!(
                            "`Future::Output` not normalized for `{}`",
                            bty.display_string()
                        ),
                    );
                }
                (
                    FailureReason::ChainedReceiverUnknown,
                    "`.await` receiver has unknown type".to_owned(),
                )
            }
            SyntaxKind::TRY_EXPR | SyntaxKind::REF_EXPR => {
                let inner = self.tree.first_non_attr_child(expr_nid);
                if let Some(inn) = inner
                    && let Some(ity) = snap.expr_types.get(&inn)
                {
                    return (
                        FailureReason::TraitBoundOrImplMissing,
                        format!("`?` / `&` expression failed on `{}`", ity.display_string()),
                    );
                }
                (
                    FailureReason::ChainedReceiverUnknown,
                    format!("{kind:?} operand has unknown type"),
                )
            }
            SyntaxKind::PREFIX_EXPR => {
                let is_star = self.tree.nodes[expr_nid as usize].children.iter().any(|c| {
                    matches!(*c, Child::Tok(tid) if self.tree.tokens[tid as usize].kind == SyntaxKind::STAR)
                });
                let inner = self.tree.first_non_attr_child(expr_nid);
                if let Some(inn) = inner
                    && let Some(ity) = snap.expr_types.get(&inn)
                    && ity.head_name() != Some("_")
                {
                    if is_star {
                        return (
                            FailureReason::DerefChainUnresolved,
                            format!("dereference `*x` failed on `{}`", ity.display_string()),
                        );
                    }
                    return (
                        FailureReason::UnsupportedExprKind,
                        format!("prefix operator failed on `{}`", ity.display_string()),
                    );
                }
                (
                    FailureReason::ChainedReceiverUnknown,
                    "prefix operator operand has unknown type".to_owned(),
                )
            }
            SyntaxKind::CLOSURE_EXPR => (
                FailureReason::ClosureParamUntyped,
                "closure expression has untyped parameters and return".to_owned(),
            ),
            SyntaxKind::ARRAY_EXPR => {
                if self.tree.non_attr_child_nodes(expr_nid).next().is_none() {
                    return (
                        FailureReason::PartiallyUnknownWildcard,
                        "empty array literal `[]` without expected element type".to_owned(),
                    );
                }
                (
                    FailureReason::ChainedReceiverUnknown,
                    "array element expression has unknown type".to_owned(),
                )
            }
            SyntaxKind::BIN_EXPR => (
                FailureReason::ChainedReceiverUnknown,
                "binary expression operands have unknown type".to_owned(),
            ),
            SyntaxKind::IF_EXPR | SyntaxKind::MATCH_EXPR | SyntaxKind::LOOP_EXPR => (
                FailureReason::UnsupportedExprKind,
                format!("value-position `{kind:?}` branches did not infer a concrete type"),
            ),
            _ => (
                FailureReason::UnsupportedExprKind,
                format!("expression kind `{kind:?}` not typed by Tier 2 `infer_expr`"),
            ),
        }
    }

    fn is_untyped_closure_param_expr(&self, nid: u32, sites: &CollectedSites) -> bool {
        if sites.untyped_closure_param_names.is_empty() {
            return false;
        }
        self.simple_path_ident(nid)
            .is_some_and(|id| sites.untyped_closure_param_names.contains(id))
    }

    fn simple_path_ident(&self, nid: u32) -> Option<&'a str> {
        if self.tree.nodes[nid as usize].kind != SyntaxKind::PATH_EXPR {
            return None;
        }
        let p = self.tree.find_child(nid, SyntaxKind::PATH)?;
        if self.tree.find_child(p, SyntaxKind::PATH).is_some() {
            return None;
        }
        let seg = self.tree.find_child(p, SyntaxKind::PATH_SEGMENT)?;
        let tid = self.tree.first_ident_tok(seg)?;
        Some(self.tree.tok_text(self.src, tid))
    }
}

// ============================================================================
// Pure Classification & Utility Helpers
// ============================================================================

fn classify_type(ty: Option<&TypeExpr>, unresolved_params: &[String]) -> TypeKnowledge {
    let Some(ty) = ty else {
        return TypeKnowledge::Unknown;
    };
    if is_completely_unknown_type(ty, unresolved_params) {
        return TypeKnowledge::Unknown;
    }
    if has_unknown_part(ty, unresolved_params) {
        return TypeKnowledge::PartiallyUnknown;
    }
    TypeKnowledge::Known
}

fn is_completely_unknown_type(ty: &TypeExpr, unresolved_params: &[String]) -> bool {
    if ty.is_closure() {
        let all_params_unknown = ty
            .args
            .iter()
            .all(|p| is_completely_unknown_type(p, unresolved_params));
        let ret_unknown = ty
            .callable_output()
            .is_none_or(|r| is_completely_unknown_type(r, unresolved_params));
        return !ty.args.is_empty() && all_params_unknown && ret_unknown;
    }
    if !ty.is_tuple() && !ty.is_slice() && ty.args.is_empty() {
        if ty.head_name() == Some("_") {
            return true;
        }
        if ty.path.len() == 1 && !ty.is_global && unresolved_params.iter().any(|u| u == &ty.path[0])
        {
            return true;
        }
    }
    false
}

fn has_unknown_part(ty: &TypeExpr, unresolved_params: &[String]) -> bool {
    if ty.head_name() == Some("_") {
        return true;
    }
    if ty.path.len() == 1 && !ty.is_global && unresolved_params.iter().any(|u| u == &ty.path[0]) {
        return true;
    }
    if ty.is_closure()
        && ty
            .callable_output()
            .is_some_and(|r| has_unknown_part(r, unresolved_params))
    {
        return true;
    }
    ty.args
        .iter()
        .any(|a| has_unknown_part(a, unresolved_params))
        || ty
            .assoc_bindings
            .iter()
            .any(|(_, v)| has_unknown_part(v, unresolved_params))
}

fn classify_resolved_fn_missing_ret(callee_label: &str, sig: &str) -> (FailureReason, String) {
    if let Some(arrow_rhs) = extract_top_level_return_slice(sig) {
        let trimmed = arrow_rhs.trim();
        if trimmed.contains("impl ") || trimmed.contains("dyn ") {
            return (
                FailureReason::ImplTraitReturn,
                format!(
                    "`{callee_label}` returns opaque `{}`",
                    truncate_snippet(trimmed)
                ),
            );
        }
        if trimmed.contains("::Item")
            || trimmed.contains("::Output")
            || trimmed.contains("Self::")
            || trimmed.contains(" as ")
        {
            return (
                FailureReason::AssocProjectionUnresolved,
                format!(
                    "`{callee_label}` return projection `{}` not normalized",
                    truncate_snippet(trimmed)
                ),
            );
        }
        return (
            FailureReason::FnReturnTypeUnresolved,
            format!(
                "`{callee_label}` explicit return type `{}` failed to instantiate",
                truncate_snippet(trimmed)
            ),
        );
    }
    (
        FailureReason::FnReturnTypeUnresolved,
        format!("`{callee_label}` return type was not inferred"),
    )
}

/// Return `true` iff a Rust `fn` signature has NO top-level `-> RetTy` (i.e. implicit `()`).
fn sig_has_implicit_unit_return(sig: &str) -> bool {
    if parse_fn_sig(sig).ret_ty.is_some() {
        return false;
    }
    extract_top_level_return_slice(sig).is_none()
}

fn extract_top_level_return_slice(sig: &str) -> Option<&str> {
    let bytes = sig.as_bytes();
    let mut paren = 0i32;
    let mut angle = 0i32;
    let mut brack = 0i32;
    let mut brace = 0i32;
    let mut seen_param_close = false;
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'(' => paren += 1,
            b')' => {
                paren = (paren - 1).max(0);
                if paren == 0 && angle == 0 && brack == 0 && brace == 0 {
                    seen_param_close = true;
                }
            }
            b'<' if paren == 0 && brack == 0 && brace == 0 => angle += 1,
            b'>' if paren == 0 && brack == 0 && brace == 0 => {
                if i > 0 && bytes[i - 1] == b'-' {
                    if seen_param_close && angle == 0 {
                        let rest = &sig[i + 1..];
                        let end = rest
                            .find(" where ")
                            .or_else(|| rest.find('{'))
                            .or_else(|| rest.find(';'))
                            .unwrap_or(rest.len());
                        return Some(rest[..end].trim());
                    }
                } else {
                    angle = (angle - 1).max(0);
                }
            }
            b'[' => brack += 1,
            b']' => brack = (brack - 1).max(0),
            b'{' => {
                if paren == 0 && angle == 0 && brack == 0 && brace == 0 && seen_param_close {
                    break;
                }
                brace += 1;
            }
            b'}' => brace = (brace - 1).max(0),
            _ => {}
        }
        i += 1;
    }
    None
}

fn find_let_stmt_rhs(tree: &SyntaxTree, let_nid: u32) -> Option<u32> {
    let mut seen_eq = false;
    for &ch in &tree.nodes[let_nid as usize].children {
        match ch {
            Child::Tok(tid) if tree.tokens[tid as usize].kind == SyntaxKind::EQ => {
                seen_eq = true;
            }
            Child::Node(cid) if seen_eq => {
                let ck = tree.nodes[cid as usize].kind;
                if ck != SyntaxKind::ATTR && ck != SyntaxKind::LET_ELSE {
                    return Some(cid);
                }
            }
            _ => {}
        }
    }
    None
}

fn find_let_expr_rhs(tree: &SyntaxTree, let_nid: u32) -> Option<u32> {
    let mut seen_eq = false;
    for &ch in &tree.nodes[let_nid as usize].children {
        match ch {
            Child::Tok(tid) if tree.tokens[tid as usize].kind == SyntaxKind::EQ => {
                seen_eq = true;
            }
            Child::Node(cid) if seen_eq && tree.nodes[cid as usize].kind != SyntaxKind::ATTR => {
                return Some(cid);
            }
            _ => {}
        }
    }
    None
}

fn path_has_type_anchor(tree: &SyntaxTree, path_nid: u32) -> bool {
    let mut cur = path_nid;
    for _ in 0..16 {
        if let Some(seg) = tree.find_child(cur, SyntaxKind::PATH_SEGMENT)
            && tree.find_child(seg, SyntaxKind::TYPE_ANCHOR).is_some()
        {
            return true;
        }
        let Some(prev) = tree.find_child(cur, SyntaxKind::PATH) else {
            break;
        };
        cur = prev;
    }
    false
}

fn extract_path_segs_and_last_tok(
    tree: &SyntaxTree,
    src: &str,
    path_nid: u32,
) -> (Vec<String>, bool, Option<u32>) {
    let (mut segs, mut is_global) = crate::cursor::extract_path_segments(tree, src, path_nid);
    let mut last_tok = None;
    if let Some(seg) = tree.find_child(path_nid, SyntaxKind::PATH_SEGMENT) {
        if let Some(nr) = tree.find_child(seg, SyntaxKind::NAME_REF) {
            last_tok = first_ident_like_tok(tree, nr);
        } else {
            for &sch in &tree.nodes[seg as usize].children {
                if let Child::Tok(tid) = sch
                    && matches!(
                        tree.tokens[tid as usize].kind,
                        SyntaxKind::IDENT
                            | SyntaxKind::SELF_KW
                            | SyntaxKind::SELF_TYPE_KW
                            | SyntaxKind::SUPER_KW
                            | SyntaxKind::CRATE_KW
                    )
                {
                    last_tok = Some(tid);
                    break;
                }
            }
        }
    }
    if !segs.is_empty() && last_tok.is_some() {
        return (segs, is_global, last_tok);
    }
    segs.clear();
    is_global = false;
    last_tok = None;

    fn walk(
        tree: &SyntaxTree,
        src: &str,
        nid: u32,
        segs: &mut Vec<String>,
        is_global: &mut bool,
        last_tok: &mut Option<u32>,
    ) {
        let mut saw_prefix_path = false;
        for &ch in &tree.nodes[nid as usize].children {
            match ch {
                Child::Node(cid) => match tree.nodes[cid as usize].kind {
                    SyntaxKind::PATH => {
                        saw_prefix_path = true;
                        walk(tree, src, cid, segs, is_global, last_tok);
                    }
                    SyntaxKind::PATH_SEGMENT => {
                        for &sch in &tree.nodes[cid as usize].children {
                            match sch {
                                Child::Tok(tid) => {
                                    let k = tree.tokens[tid as usize].kind;
                                    if matches!(
                                        k,
                                        SyntaxKind::IDENT
                                            | SyntaxKind::SELF_KW
                                            | SyntaxKind::SELF_TYPE_KW
                                            | SyntaxKind::SUPER_KW
                                            | SyntaxKind::CRATE_KW
                                    ) {
                                        segs.push(
                                            strip_raw_ident(tree.tok_text(src, tid)).to_owned(),
                                        );
                                        *last_tok = Some(tid);
                                    }
                                }
                                Child::Node(sn)
                                    if tree.nodes[sn as usize].kind == SyntaxKind::NAME_REF =>
                                {
                                    if let Some(tid) = first_ident_like_tok(tree, sn) {
                                        segs.push(
                                            strip_raw_ident(tree.tok_text(src, tid)).to_owned(),
                                        );
                                        *last_tok = Some(tid);
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    _ => {}
                },
                Child::Tok(tid) => {
                    if !saw_prefix_path
                        && segs.is_empty()
                        && tree.tokens[tid as usize].kind == SyntaxKind::COLON2
                    {
                        *is_global = true;
                    }
                }
            }
        }
    }

    walk(
        tree,
        src,
        path_nid,
        &mut segs,
        &mut is_global,
        &mut last_tok,
    );
    (segs, is_global, last_tok)
}

fn first_ident_like_tok(tree: &SyntaxTree, nid: u32) -> Option<u32> {
    for &c in &tree.nodes[nid as usize].children {
        match c {
            Child::Tok(tid) if is_ident_like(tree.tokens[tid as usize].kind) => return Some(tid),
            Child::Node(cid) => {
                if let Some(t) = first_ident_like_tok(tree, cid) {
                    return Some(t);
                }
            }
            _ => {}
        }
    }
    None
}

fn if_chain_has_terminal_else(tree: &SyntaxTree, mut nid: u32) -> bool {
    for _ in 0..64 {
        let mut seen_else = false;
        let mut else_branch = None;
        for &ch in &tree.nodes[nid as usize].children {
            match ch {
                Child::Tok(tid) if tree.tokens[tid as usize].kind == SyntaxKind::ELSE_KW => {
                    seen_else = true;
                }
                Child::Node(cid)
                    if seen_else && tree.nodes[cid as usize].kind != SyntaxKind::ATTR =>
                {
                    else_branch = Some(cid);
                    break;
                }
                _ => {}
            }
        }
        let Some(eb) = else_branch else {
            return false;
        };
        if tree.nodes[eb as usize].kind == SyntaxKind::IF_EXPR {
            nid = eb;
        } else {
            return true;
        }
    }
    false
}

fn body_has_parse_error(tree: &SyntaxTree, body_nid: u32) -> bool {
    let body = &tree.nodes[body_nid as usize];
    if body.byte_start != u32::MAX
        && tree
            .parse_error_offsets
            .iter()
            .any(|&off| off >= body.byte_start && off <= body.byte_end)
    {
        return true;
    }
    node_contains_error(tree, body_nid)
}

fn node_contains_error(tree: &SyntaxTree, nid: u32) -> bool {
    let n = &tree.nodes[nid as usize];
    if n.kind == SyntaxKind::ERROR {
        return true;
    }
    if n.byte_start != u32::MAX
        && tree
            .parse_error_offsets
            .iter()
            .any(|&off| off >= n.byte_start && off <= n.byte_end)
    {
        return true;
    }
    for child in tree.child_nodes(nid) {
        if node_contains_error(tree, child) {
            return true;
        }
    }
    false
}

fn extract_cfg_expr_from_attr(attr_text: &str) -> Option<&str> {
    let s = attr_text.trim().strip_prefix('#')?;
    let s = s.strip_prefix('!').unwrap_or(s).trim_start();
    let inner = s.strip_prefix('[')?.strip_suffix(']')?.trim();
    let inner = inner.strip_prefix("::").unwrap_or(inner).trim_start();
    let rest = inner.strip_prefix("cfg")?.trim_start();
    let args = rest.strip_prefix('(')?.strip_suffix(')')?;
    Some(args.trim())
}

fn unref_ty_shallow(ty: &TypeExpr) -> TypeExpr {
    let mut out = ty.clone();
    out.is_ref = false;
    out.is_mut_ref = false;
    out.is_raw_ptr = false;
    out.outer_wrapper = crate::sig::OuterWrapper::None;
    out.wrapper_layers = 0;
    out.ref_depth = 0;
    out
}

fn is_primitive_type_name(name: &str) -> bool {
    crate::std_tables::is_named_prim(name)
}

fn is_builtin_or_structural_ty(ty: &TypeExpr) -> bool {
    ty.is_tuple()
        || ty.is_slice()
        || ty.is_closure()
        || ty.is_fn_ptr()
        || ty
            .head_name()
            .is_some_and(|h| h == "()" || h == "!" || is_primitive_type_name(h))
}

fn is_std_prelude_name(name: &str) -> bool {
    crate::std_tables::is_std_prelude_name(name, false)
}

fn is_common_proc_macro_name(name: &str) -> bool {
    matches!(
        name,
        "serde_json"
            | "quote"
            | "sqlx"
            | "tokio"
            | "async_trait"
            | "tracing"
            | "clap"
            | "thiserror"
            | "derive_more"
            | "strum"
    )
}

fn normalize_crate_name(name: &str) -> String {
    name.replace('-', "_")
}

fn make_rel_path(ws_root: &str, full_path: &str) -> String {
    let raw = if ws_root.is_empty() {
        full_path.to_owned()
    } else {
        Path::new(full_path)
            .strip_prefix(Path::new(ws_root))
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|_| full_path.to_owned())
    };
    #[cfg(windows)]
    {
        raw.replace('\\', "/")
    }
    #[cfg(not(windows))]
    {
        raw
    }
}

fn truncate_snippet(s: &str) -> String {
    let single_line: String = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if single_line.len() <= MAX_SNIPPET_BYTES {
        return single_line;
    }
    let cut = single_line.floor_char_boundary(MAX_SNIPPET_BYTES.saturating_sub(3));
    format!("{}...", &single_line[..cut])
}

#[inline]
fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

#[inline]
fn pct(part: u64, total: u64) -> f64 {
    if total == 0 {
        0.0
    } else {
        round2((part as f64 / total as f64) * 100.0)
    }
}

// ============================================================================
// Unit & Integration Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use rsym_index::{CargoConfig, IndexOptions, index_workspace};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static TEMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

    fn make_temp_ws(prefix: &str, lib_rs: &str) -> (PathBuf, NavEngine) {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "rsym-stats-test-{prefix}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::write(
            dir.join("Cargo.toml"),
            r#"[package]
name = "stats_fixture"
version = "0.1.0"
edition = "2024"
"#,
        )
        .unwrap();
        fs::write(dir.join("src/lib.rs"), lib_rs).unwrap();
        let world_path = dir.join(".rsym/world.ridx");
        let shards_dir = dir.join(".rsym/global_shards");
        index_workspace(&IndexOptions {
            manifest_path: dir.join("Cargo.toml"),
            world_path: world_path.clone(),
            shards_dir,
            include_std: false,
            threads: 1,
            allow_proc_macros: false,
            cargo_cfg: CargoConfig::default(),
        })
        .expect("index_workspace");
        let engine = NavEngine::open(&world_path).expect("open NavEngine");
        (dir, engine)
    }

    #[test]
    fn analysis_stats_reconciles_all_counters_and_classifies_real_failures() {
        let src = r#"
pub struct User {
    pub id: u64,
}

impl User {
    pub fn new(id: u64) -> Self {
        Self { id }
    }

    pub fn get_id(&self) -> u64 {
        self.id
    }

    pub fn touch(&mut self) {
        let _ = self.id;
    }
}

#[derive(MyCustomProcMacro)]
pub struct DerivedCfg {
    pub name: u32,
}

macro_rules! custom_expr {
    () => { 42u32 };
}

pub trait Greeter {
    fn greet(&self) -> u64;
}

pub fn make_opaque() -> impl Greeter {
    User::new(1)
}

pub fn happy_path(u: &mut User) -> u64 {
    let created = User::new(7);
    let val = created.get_id();
    let f = created.id;
    u.touch();
    val + f
}

pub fn failure_showcase(u: &User, d: &DerivedCfg) {
    // 1. workspace macro_rules! expands cleanly; genuinely unexpanded bang macro hits `macro_unexpanded`
    let from_mac = custom_expr!();
    let _ = from_mac;
    let from_unexp = unknown_external_bang!();
    let _ = from_unexp;

    // 2. trait_bound_or_impl_missing on known resolved type `User`
    let _ = u.nonexistent_method();

    // 3. proc_macro_disabled on ADT carrying non-builtin derive
    let _ = d.generated_by_derive();

    // 4. closure_param_untyped
    let cl = |untyped_x| untyped_x.do_stuff();
    let _ = cl;

    // 5. impl_trait_return (calling missing method on `impl Greeter`)
    let g = make_opaque();
    let _ = g.missing_on_opaque();

    // 6. field_unresolved on known resolved type `User`
    let _ = u.no_such_field;

    // 7. unresolved_path_or_import
    let _ = missing_workspace_fn();
}
"#;
        let (dir, engine) = make_temp_ws("full", src);
        let report = engine
            .analysis_stats(&AnalysisStatsOptions {
                crate_filter: None,
                top: 20,
                limit_files: None,
                samples_per_reason: 3,
                max_body_bytes: DEFAULT_MAX_BODY_BYTES,
                proc_macros_enabled: false,
            })
            .expect("analysis_stats");

        // Scope invariants
        assert_eq!(report.scope.crates_analyzed, 1);
        assert_eq!(report.scope.files_analyzed, 1);
        assert!(report.scope.functions_analyzed >= 5);
        assert_eq!(report.scope.functions_skipped_oversized, 0);

        // Exact reconciliation invariants
        assert_eq!(
            report.types.expressions.known
                + report.types.expressions.partially_unknown
                + report.types.expressions.unknown,
            report.types.expressions.total
        );
        assert_eq!(
            report.types.bindings.known
                + report.types.bindings.partially_unknown
                + report.types.bindings.unknown,
            report.types.bindings.total
        );
        assert_eq!(
            report.types.total,
            report.types.expressions.total + report.types.bindings.total
        );
        assert_eq!(
            report.calls.method_calls.resolved + report.calls.method_calls.unresolved,
            report.calls.method_calls.total
        );
        assert_eq!(
            report.calls.call_exprs.resolved + report.calls.call_exprs.unresolved,
            report.calls.call_exprs.total
        );
        assert_eq!(
            report.calls.total,
            report.calls.method_calls.total + report.calls.call_exprs.total
        );
        assert_eq!(
            report.paths.resolved + report.paths.unresolved,
            report.paths.total
        );
        assert_eq!(
            report.paths.field_accesses.resolved + report.paths.field_accesses.unresolved,
            report.paths.field_accesses.total
        );

        let expected_failures_total = report.types.partially_unknown
            + report.types.unknown
            + report.calls.unresolved
            + report.paths.unresolved
            + report.paths.field_accesses.unresolved;
        assert_eq!(report.failures_total, expected_failures_total);
        let bucket_sum: u64 = report.failures.iter().map(|b| b.count).sum();
        assert_eq!(bucket_sum, report.failures_total);

        // Positive resolution & inference happened (real engine, not stubbed!)
        assert!(
            report.types.known > 0,
            "expected real known types: {report:#?}"
        );
        assert!(
            report.calls.method_calls.resolved >= 2,
            "expected `created.get_id()` and `u.touch()` to resolve: {report:#?}"
        );
        assert!(
            report.calls.call_exprs.resolved >= 2,
            "expected `User::new` and `make_opaque` to resolve: {report:#?}"
        );
        assert!(
            report.paths.field_accesses.resolved >= 2,
            "expected `self.id` and `created.id` to resolve: {report:#?}"
        );
        assert!(report.telemetry.tier1_invocations > 0);
        assert!(report.telemetry.tier2_invocations >= 5);

        // Specific grounded failure buckets detected with concrete file:line:snippet samples!
        let reasons: FxHashSet<FailureReason> = report.failures.iter().map(|b| b.reason).collect();
        for expected_reason in [
            FailureReason::MacroUnexpanded,
            FailureReason::TraitBoundOrImplMissing,
            FailureReason::ProcMacroDisabled,
            FailureReason::ClosureParamUntyped,
            FailureReason::ImplTraitReturn,
            FailureReason::FieldUnresolved,
            FailureReason::UnresolvedPathOrImport,
        ] {
            assert!(
                reasons.contains(&expected_reason),
                "expected failure bucket `{}` in {reasons:?}",
                expected_reason.as_str()
            );
        }
        for bucket in &report.failures {
            assert!(
                !bucket.samples.is_empty(),
                "bucket `{}` must carry concrete samples",
                bucket.reason.as_str()
            );
            for s in &bucket.samples {
                assert!(s.file.ends_with("src/lib.rs"));
                assert!(s.line >= 1);
                assert!(!s.snippet.is_empty());
            }
        }

        // Pareto ordering strictly descending by count
        for w in report.failures.windows(2) {
            assert!(w[0].count >= w[1].count);
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn analysis_stats_respects_crate_filter_limit_files_and_oversized_skip() {
        let src = r#"
pub fn small() -> u32 {
    1u32
}

pub fn big() -> u32 {
    let a = 1u32;
    let b = a + 2u32;
    let c = b + 3u32;
    let d = c + 4u32;
    d
}
"#;
        let (dir, engine) = make_temp_ws("filters", src);

        // Dash vs underscore crate filter normalization works.
        let r_ok = engine
            .analysis_stats(&AnalysisStatsOptions {
                crate_filter: Some("stats-fixture".to_owned()),
                top: 5,
                limit_files: Some(1),
                samples_per_reason: 2,
                max_body_bytes: 32,
                proc_macros_enabled: false,
            })
            .expect("stats with dash crate filter");
        assert_eq!(r_ok.scope.crates_analyzed, 1);
        assert_eq!(r_ok.scope.files_analyzed, 1);
        assert_eq!(r_ok.scope.functions_analyzed, 1);
        assert_eq!(r_ok.scope.functions_skipped_oversized, 1);

        // Unknown crate filter returns clean InvalidInput error.
        let err = engine
            .analysis_stats(&AnalysisStatsOptions {
                crate_filter: Some("no_such_crate".to_owned()),
                ..Default::default()
            })
            .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn analysis_stats_detects_body_parse_errors() {
        let src = r#"
pub fn broken_fn() {
    let x = ( + );
    let _ = x;
}
"#;
        let (dir, engine) = make_temp_ws("parse_err", src);
        let report = engine
            .analysis_stats(&AnalysisStatsOptions::default())
            .expect("analysis_stats on broken body");
        assert_eq!(report.scope.functions_analyzed, 1);
        assert_eq!(report.scope.functions_with_parse_errors, 1);
        assert!(
            report
                .failures
                .iter()
                .any(|b| b.reason == FailureReason::BodyParseError),
            "expected BodyParseError bucket: {:#?}",
            report.failures
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn analysis_stats_skips_transitive_depth_ge_2_and_inner_crate_root_cfg_inactive_files() {
        let dir = std::env::temp_dir().join(format!(
            "rsym-stats-transitive-cfg-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("src/a/b")).unwrap();
        fs::create_dir_all(dir.join("tests/off_suite")).unwrap();

        fs::write(
            dir.join("Cargo.toml"),
            r#"[package]
name = "stats_cfg_fixture"
version = "0.1.0"
edition = "2024"

[features]
default = []
off = []
"#,
        )
        .unwrap();

        // Active crate root declaring a `#[cfg(feature = "off")]` depth-3 submodule tree
        // (`src/a/mod.rs -> src/a/b/mod.rs -> src/a/b/leaf.rs`).
        fs::write(
            dir.join("src/lib.rs"),
            r#"#[cfg(feature = "off")]
pub mod a;

pub fn active_root_fn(x: u32) -> u32 {
    x + 1u32
}
"#,
        )
        .unwrap();
        fs::write(
            dir.join("src/a/mod.rs"),
            r#"pub mod b;

pub fn depth1_inactive() {
    let _ = missing_depth1_symbol();
}
"#,
        )
        .unwrap();
        fs::write(
            dir.join("src/a/b/mod.rs"),
            r#"pub mod leaf;

pub fn depth2_inactive() {
    let _ = missing_depth2_symbol();
}
"#,
        )
        .unwrap();
        fs::write(
            dir.join("src/a/b/leaf.rs"),
            r#"pub fn depth3_inactive_leaf() {
    let _ = missing_depth3_symbol();
}
"#,
        )
        .unwrap();

        // Integration test crate whose root has inner `#![cfg(feature = "off")]` and a child module.
        fs::write(
            dir.join("tests/off_suite/main.rs"),
            r#"#![cfg(feature = "off")]
mod child;

#[test]
fn off_root_test() {
    let _ = missing_off_root_symbol();
}
"#,
        )
        .unwrap();
        fs::write(
            dir.join("tests/off_suite/child.rs"),
            r#"pub fn off_child_fn() {
    let _ = missing_off_child_symbol();
}
"#,
        )
        .unwrap();

        let world_path = dir.join(".rsym/world.ridx");
        let shards_dir = dir.join(".rsym/global_shards");
        index_workspace(&IndexOptions {
            manifest_path: dir.join("Cargo.toml"),
            world_path: world_path.clone(),
            shards_dir: shards_dir.clone(),
            include_std: false,
            threads: 1,
            allow_proc_macros: false,
            cargo_cfg: CargoConfig::default(),
        })
        .expect("index default features");

        let engine = NavEngine::open(&world_path).expect("open NavEngine");
        let report = engine
            .analysis_stats(&AnalysisStatsOptions::default())
            .expect("analysis_stats default features");

        // Only `src/lib.rs` is active; all 5 inactive files (`a/mod.rs`, `a/b/mod.rs`,
        // `a/b/leaf.rs`, `tests/off_suite/main.rs`, `tests/off_suite/child.rs`) MUST be skipped
        // as `cfg`-inactive (zero leaked unresolved failures from depth >= 2 or inner `#![cfg]`)!
        assert_eq!(
            report.scope.files_analyzed, 1,
            "only src/lib.rs should be analyzed: {:#?}",
            report.scope
        );
        assert_eq!(
            report.scope.files_skipped_cfg_inactive, 5,
            "all 5 depth-1..3 + inner #![cfg] files must be counted cfg-inactive: {:#?}",
            report.scope
        );
        assert_eq!(report.scope.files_skipped, 5);
        assert_eq!(report.scope.functions_analyzed, 1);
        assert_eq!(
            report.failures_total, 0,
            "inactive depth>=2 / inner #![cfg] files must not leak failures: {:#?}",
            report.failures
        );
        let summary_text = report.scope.to_string();
        assert!(
            summary_text.contains("5 cfg-inactive"),
            "ScopeStats Display must surface cfg-inactive count when > 0: {summary_text}"
        );

        // Positive control: enabling `--features off` activates all 6 files!
        let world_on = dir.join(".rsym/world_on.ridx");
        index_workspace(&IndexOptions {
            manifest_path: dir.join("Cargo.toml"),
            world_path: world_on.clone(),
            shards_dir,
            include_std: false,
            threads: 1,
            allow_proc_macros: false,
            cargo_cfg: CargoConfig {
                features: vec!["off".to_owned()],
                ..Default::default()
            }
            .normalized(),
        })
        .expect("index with feature off");
        let engine_on = NavEngine::open(&world_on).expect("open NavEngine with feature off");
        let report_on = engine_on
            .analysis_stats(&AnalysisStatsOptions::default())
            .expect("analysis_stats with feature off");
        assert_eq!(report_on.scope.files_analyzed, 6);
        assert_eq!(report_on.scope.files_skipped_cfg_inactive, 0);
        assert_eq!(report_on.scope.functions_analyzed, 6);
        assert!(
            !report_on.scope.to_string().contains("cfg-inactive"),
            "ScopeStats Display omits cfg-inactive when 0: {}",
            report_on.scope
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
