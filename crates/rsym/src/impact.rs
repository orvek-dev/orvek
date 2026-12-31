//! `rsym impact` — semantic change-impact analysis built purely on existing `NavEngine` APIs
//! (`find_refs*`, `incoming_calls_report_*`, `outline_file`, `resolve_position_target`, and
//! `runnables_in_source` for `#[test]` / `#[bench]` detection).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use rsym_resolve::{
    GlobalDefId, IncomingCallsReport, NESTED_FN_LOCAL_DEF, NavEngine, OutlineNode, RefHit,
    ResolutionConfidence, ResolvedDef, RunnableItem, RunnableKind, SemanticDiffReport,
    is_synthetic_local_def, runnables_in_source,
};
use rsym_store::{LineIndex, mem};
use serde::Serialize;
use serde_json::{Map, Value, json};

use crate::agent::{
    AgentCtx, TargetSpec, confidence_label, def_full_path, enforce_max_bytes, insert_req_id,
    make_handle, merge_incomplete, rel_path, target_ref_json,
};

/// Upper bound on BFS traversal depth so cycles / deep hubs stay bounded.
pub const MAX_IMPACT_DEPTH: usize = 6;
/// Maximum number of caller nodes expanded across transitive hops (bounds wall time).
const MAX_BFS_EXPANSIONS: usize = 64;
/// Maximum number of enclosing workspace functions resolved as hop-1 seeds for non-fn targets.
const MAX_NON_FN_SEEDS: usize = 16;
/// Default cap on modified symbols analyzed in a single `--diff` / `--changed-files` run.
const DEFAULT_MAX_DIFF_SYMBOLS: usize = 48;

/// Compute-time / candidate-verification budget separated from output `--max-bytes` trimming.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ImpactBudget {
    /// Optional wall-time budget in milliseconds (`--max-ms`).
    pub max_ms: Option<u64>,
    /// Optional cap on verified candidates / symbol expansions (`--max-candidates`).
    pub max_candidates: Option<usize>,
}

struct BudgetTracker {
    deadline: Option<Instant>,
    max_candidates: Option<usize>,
    candidates_used: usize,
    stop_reason: Option<&'static str>,
}

impl BudgetTracker {
    fn new(budget: ImpactBudget) -> Self {
        let deadline = budget
            .max_ms
            .map(|ms| Instant::now() + Duration::from_millis(ms));
        Self {
            deadline,
            max_candidates: budget.max_candidates,
            candidates_used: 0,
            stop_reason: None,
        }
    }

    fn time_exceeded(&mut self) -> bool {
        if self.stop_reason.is_some() {
            return true;
        }
        if let Some(dl) = self.deadline
            && Instant::now() >= dl
        {
            self.stop_reason = Some("compute_budget_time_exceeded");
            return true;
        }
        false
    }

    fn try_consume_candidate(&mut self) -> bool {
        if self.time_exceeded() {
            return false;
        }
        if let Some(cap) = self.max_candidates
            && self.candidates_used >= cap
        {
            self.stop_reason = Some("compute_budget_candidates_exceeded");
            return false;
        }
        self.candidates_used += 1;
        true
    }

    fn remaining_candidates(&self) -> Option<usize> {
        self.max_candidates
            .map(|cap| cap.saturating_sub(self.candidates_used))
    }

    fn record_verified(&mut self, n: usize) {
        self.candidates_used = self.candidates_used.saturating_add(n);
        if let Some(cap) = self.max_candidates
            && self.candidates_used >= cap
            && self.stop_reason.is_none()
        {
            self.stop_reason = Some("compute_budget_candidates_exceeded");
        }
    }

    fn exhausted(&self) -> bool {
        self.stop_reason.is_some()
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct ImpactCaller {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    pub path: String,
    pub file: String,
    pub line: u32,
    pub hop: usize,
    pub sites: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct ImpactFileRefs {
    pub file: String,
    pub count: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct ImpactFileSites {
    pub file: String,
    pub lines: Vec<u32>,
}

#[derive(Clone, Debug, Serialize)]
pub struct ImpactedTest {
    pub name: String,
    pub file: String,
    pub line: u32,
    pub kind: String,
    pub hop: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct ImpactReport {
    pub target: ResolvedDef,
    pub confidence: ResolutionConfidence,
    pub depth: usize,
    pub direct_callers: Vec<ImpactCaller>,
    pub transitive_callers: Vec<ImpactCaller>,
    pub refs_files: Vec<ImpactFileRefs>,
    pub ref_sites: Vec<ImpactFileSites>,
    pub impacted_tests: Vec<ImpactedTest>,
    pub truncated: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub truncation_reason: Option<String>,
    pub incomplete: Vec<String>,
}

struct FileRunnableCache {
    files: BTreeMap<String, Option<(Vec<RunnableItem>, LineIndex)>>,
}

impl FileRunnableCache {
    fn new() -> Self {
        Self {
            files: BTreeMap::new(),
        }
    }

    fn get(&mut self, abs_path: &str) -> Option<&(Vec<RunnableItem>, LineIndex)> {
        self.files
            .entry(abs_path.to_owned())
            .or_insert_with(|| {
                let src = fs::read_to_string(abs_path).ok()?;
                let runnables = runnables_in_source(&src);
                let line_index = LineIndex::new(&src);
                Some((runnables, line_index))
            })
            .as_ref()
    }

    /// If `def` is a `#[test]` or `#[bench]` function, return its `(qualified_test_name, line, kind)`.
    fn test_info_for_def(&mut self, def: &ResolvedDef) -> Option<(String, u32, &'static str)> {
        let (runnables, line_idx) = self.get(&def.location.file)?;
        let off = line_idx.offset(def.location.line, def.location.col);
        for r in runnables {
            let kind = match r.kind {
                RunnableKind::TestFn => "test",
                RunnableKind::BenchFn => "bench",
                _ => continue,
            };
            let (name_line, _) = line_idx.line_col(r.name_start);
            let span_match = off.is_some_and(|o| o >= r.item_start && o <= r.item_end);
            let line_match = name_line == def.location.line && r.name == def.name;
            if span_match || line_match {
                let test_name = format_runnable_name(r);
                return Some((test_name, name_line, kind));
            }
        }
        None
    }

    /// If a reference hit lies inside a `#[test]` or `#[bench]` function, return its `(test_name, line, kind)`.
    fn test_info_for_ref(&mut self, hit: &RefHit) -> Option<(String, u32, &'static str)> {
        let (runnables, line_idx) = self.get(&hit.file)?;
        let off = if hit.byte_len > 0 {
            Some(hit.byte_start)
        } else {
            line_idx.offset(hit.line, hit.col)
        }?;
        for r in runnables {
            let kind = match r.kind {
                RunnableKind::TestFn => "test",
                RunnableKind::BenchFn => "bench",
                _ => continue,
            };
            if off >= r.item_start && off <= r.item_end {
                let (name_line, _) = line_idx.line_col(r.name_start);
                return Some((format_runnable_name(r), name_line, kind));
            }
        }
        None
    }
}

fn format_runnable_name(r: &RunnableItem) -> String {
    if r.module_path.is_empty() {
        r.name.clone()
    } else {
        format!("{}::{}", r.module_path.join("::"), r.name)
    }
}

fn find_innermost_enclosing_fn(nodes: &[OutlineNode], line: u32) -> Option<&OutlineNode> {
    for n in nodes {
        if line < n.line || line > n.end_line {
            continue;
        }
        if let Some(deeper) = find_innermost_enclosing_fn(&n.children, line) {
            return Some(deeper);
        }
        if n.kind == "fn" {
            return Some(n);
        }
    }
    None
}

/// Compute semantic change-impact radius for `target_def` using ONLY public `NavEngine` APIs.
#[allow(dead_code)]
pub fn compute_impact(
    engine: &NavEngine,
    spec: &TargetSpec,
    target_def: &ResolvedDef,
    confidence: ResolutionConfidence,
    depth: usize,
    eff_limit: usize,
) -> io::Result<ImpactReport> {
    compute_impact_with_budget(
        engine,
        spec,
        target_def,
        confidence,
        depth,
        eff_limit,
        ImpactBudget::default(),
    )
}

/// Compute semantic change-impact radius with an explicit compute budget (`--max-ms` /
/// `--max-candidates`) separated from JSON output trimming (`--max-bytes`).
pub fn compute_impact_with_budget(
    engine: &NavEngine,
    spec: &TargetSpec,
    target_def: &ResolvedDef,
    confidence: ResolutionConfidence,
    depth: usize,
    eff_limit: usize,
    budget: ImpactBudget,
) -> io::Result<ImpactReport> {
    let eff_depth = depth.min(MAX_IMPACT_DEPTH);
    let snap = engine.snapshot_id();
    let ws_root = engine.workspace_root();
    let mut incomplete_set: BTreeSet<String> = BTreeSet::new();
    let mut truncated = depth > MAX_IMPACT_DEPTH;
    let mut truncation_reason: Option<String> =
        (depth > MAX_IMPACT_DEPTH).then(|| "depth_capped".to_owned());
    let mut tracker = BudgetTracker::new(budget);

    let mut file_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut file_lines: BTreeMap<String, BTreeSet<u32>> = BTreeMap::new();
    let mut runnable_cache = FileRunnableCache::new();
    // Keyed by `(rel_file, line, name)` -> `(kind, min_hop)` so tests are deduplicated cleanly.
    let mut tests_map: BTreeMap<(String, u32, String), (&'static str, usize)> = BTreeMap::new();

    // Check if the target itself is a test function (hop 0).
    if let Some((tname, tline, tkind)) = runnable_cache.test_info_for_def(target_def) {
        let rf = rel_path(ws_root, &target_def.location.file);
        tests_map.insert((rf, tline, tname), (tkind, 0));
    }

    // 1. Workspace references (`refs_files` + direct test-site detection), bounded by compute budget!
    let mut refs_hits: Vec<RefHit> = Vec::new();
    if !tracker.time_exceeded() && tracker.remaining_candidates().is_none_or(|rem| rem > 0) {
        let refs_search_limit = tracker.remaining_candidates().unwrap_or(0);
        let refs_report = match spec {
            TargetSpec::Position { file, line, col } => {
                engine.find_refs_opts(file, *line, *col, refs_search_limit, false)?
            }
            _ => {
                let gid = GlobalDefId {
                    crate_id: target_def.crate_id,
                    local_def: target_def.local_def,
                };
                engine.find_refs_for_def_opts(gid, refs_search_limit, false)?
            }
        };
        if refs_report.truncated {
            truncated = true;
            if tracker.max_candidates.is_some()
                && refs_report.hits.len() >= refs_search_limit
                && refs_search_limit > 0
            {
                tracker.stop_reason = Some("compute_budget_candidates_exceeded");
            } else if truncation_reason.is_none() {
                truncation_reason = Some("refs_truncated".to_owned());
            }
        }
        for r in &refs_report.incomplete {
            incomplete_set.insert(r.clone());
        }
        tracker.record_verified(refs_report.hits.len().max(refs_report.fns_parsed));
        refs_hits = refs_report.hits;
        for h in &refs_hits {
            let rf = rel_path(ws_root, &h.file);
            *file_counts.entry(rf.clone()).or_insert(0) += 1;
            file_lines.entry(rf.clone()).or_default().insert(h.line);
            if let Some((tname, tline, tkind)) = runnable_cache.test_info_for_ref(h) {
                tests_map
                    .entry((rf, tline, tname))
                    .and_modify(|e| e.1 = e.1.min(1))
                    .or_insert((tkind, 1));
            }
        }
    } else if tracker.remaining_candidates() == Some(0) && tracker.stop_reason.is_none() {
        tracker.stop_reason = Some("compute_budget_candidates_exceeded");
    }

    // 2. Multi-hop incoming caller traversal (`1..=eff_depth`).
    let mut direct_callers: Vec<ImpactCaller> = Vec::new();
    let mut transitive_callers: Vec<ImpactCaller> = Vec::new();
    let mut visited: BTreeSet<(u16, u32)> = BTreeSet::new();
    if !is_synthetic_local_def(target_def.local_def) {
        visited.insert((target_def.crate_id, target_def.local_def));
    }

    let base_per_hop_limit = if eff_limit == 0 {
        0
    } else {
        eff_limit.saturating_mul(2).max(40)
    };
    let effective_hop_limit = |tracker: &BudgetTracker| -> usize {
        match (base_per_hop_limit, tracker.remaining_candidates()) {
            (0, Some(rem)) => rem.max(1),
            (lim, Some(rem)) => lim.min(rem.max(1)),
            (lim, None) => lim,
        }
    };

    let mut frontier: Vec<ResolvedDef> = Vec::new();

    if eff_depth >= 1 && !tracker.time_exceeded() && !tracker.exhausted() {
        let hop1_limit = effective_hop_limit(&tracker);
        let hop1_report: IncomingCallsReport = if target_def.local_def == NESTED_FN_LOCAL_DEF {
            match spec {
                TargetSpec::Position { file, line, col } => engine
                    .incoming_calls_report_for_nested_at_position(
                        file, *line, *col, target_def, hop1_limit,
                    )?,
                _ => IncomingCallsReport {
                    calls: Vec::new(),
                    truncated: false,
                    incomplete: Vec::new(),
                },
            }
        } else {
            let gid = GlobalDefId {
                crate_id: target_def.crate_id,
                local_def: target_def.local_def,
            };
            engine.incoming_calls_report_for_def_with_overlay(gid, None, hop1_limit)?
        };
        if hop1_report.truncated {
            truncated = true;
            if truncation_reason.is_none() {
                truncation_reason = Some("callers_limit_reached".to_owned());
            }
        }
        for r in hop1_report.incomplete {
            incomplete_set.insert(r);
        }

        for c in hop1_report.calls {
            if !tracker.try_consume_candidate() {
                break;
            }
            let is_syn = is_synthetic_local_def(c.caller.local_def);
            if !is_syn && !visited.insert((c.caller.crate_id, c.caller.local_def)) {
                continue;
            }
            let rf = rel_path(ws_root, &c.caller.location.file);
            let is_test =
                if let Some((tname, tline, tkind)) = runnable_cache.test_info_for_def(&c.caller) {
                    tests_map
                        .entry((rf.clone(), tline, tname))
                        .and_modify(|e| e.1 = e.1.min(1))
                        .or_insert((tkind, 1));
                    true
                } else {
                    false
                };
            let id = (!is_syn && c.caller.kind != "local")
                .then(|| make_handle(&snap, c.caller.crate_id, c.caller.local_def));
            direct_callers.push(ImpactCaller {
                id,
                path: def_full_path(&c.caller),
                file: rf,
                line: c.caller.location.line,
                hop: 1,
                sites: c.call_sites.len().max(1),
            });
            if !is_syn && !is_test {
                frontier.push(c.caller);
            }
        }

        // For non-fn targets (structs, enums, fields, traits, consts), also resolve enclosing
        // workspace functions of direct reference hits so hop 2..=N discovers transitive callers
        // & tests that exercise functions using the modified type/field!
        if target_def.kind != "fn"
            && eff_depth >= 2
            && !refs_hits.is_empty()
            && !tracker.exhausted()
        {
            let mut outline_cache: BTreeMap<String, Option<Vec<OutlineNode>>> = BTreeMap::new();
            let mut resolved_seeds = 0usize;
            for h in &refs_hits {
                if tracker.time_exceeded() || tracker.exhausted() {
                    break;
                }
                if h.enclosing_fn.is_empty() {
                    continue;
                }
                if resolved_seeds >= MAX_NON_FN_SEEDS {
                    truncated = true;
                    if truncation_reason.is_none() {
                        truncation_reason = Some("non_fn_seed_cap".to_owned());
                    }
                    break;
                }
                let nodes_opt = outline_cache
                    .entry(h.file.clone())
                    .or_insert_with(|| engine.outline_file(Path::new(&h.file), false).ok());
                let Some(nodes) = nodes_opt.as_deref() else {
                    continue;
                };
                let Some(enclosing) = find_innermost_enclosing_fn(nodes, h.line) else {
                    continue;
                };
                let Some((_, line_idx)) = runnable_cache.get(&h.file) else {
                    continue;
                };
                let (fn_line, fn_col) = line_idx.line_col(enclosing.name_start);
                if let Ok(pos_res) =
                    engine.resolve_position_target(Path::new(&h.file), fn_line, fn_col)
                    && let Some(fn_def) = pos_res.target
                    && !is_synthetic_local_def(fn_def.local_def)
                    && visited.insert((fn_def.crate_id, fn_def.local_def))
                {
                    let rf = rel_path(ws_root, &fn_def.location.file);
                    let is_test = if let Some((tname, tline, tkind)) =
                        runnable_cache.test_info_for_def(&fn_def)
                    {
                        tests_map
                            .entry((rf, tline, tname))
                            .and_modify(|e| e.1 = e.1.min(1))
                            .or_insert((tkind, 1));
                        true
                    } else {
                        false
                    };
                    if !is_test {
                        frontier.push(fn_def);
                        resolved_seeds += 1;
                    }
                }
            }
        }
    }

    // BFS hops 2..=eff_depth.
    let mut expansions = 0usize;
    for hop in 2..=eff_depth {
        if frontier.is_empty() || tracker.time_exceeded() || tracker.exhausted() {
            break;
        }
        let mut next_frontier: Vec<ResolvedDef> = Vec::new();
        for caller_def in frontier {
            if tracker.time_exceeded() || tracker.exhausted() {
                break;
            }
            if expansions >= MAX_BFS_EXPANSIONS {
                truncated = true;
                if truncation_reason.is_none() {
                    truncation_reason = Some("bfs_expansion_cap".to_owned());
                }
                break;
            }
            expansions += 1;
            let gid = GlobalDefId {
                crate_id: caller_def.crate_id,
                local_def: caller_def.local_def,
            };
            let per_hop_limit = effective_hop_limit(&tracker);
            let rep =
                engine.incoming_calls_report_for_def_with_overlay(gid, None, per_hop_limit)?;
            if rep.truncated {
                truncated = true;
                if truncation_reason.is_none() {
                    truncation_reason = Some("callers_limit_reached".to_owned());
                }
            }
            for r in rep.incomplete {
                incomplete_set.insert(r);
            }
            for c in rep.calls {
                if !tracker.try_consume_candidate() {
                    break;
                }
                let is_syn = is_synthetic_local_def(c.caller.local_def);
                if !is_syn && !visited.insert((c.caller.crate_id, c.caller.local_def)) {
                    continue;
                }
                let rf = rel_path(ws_root, &c.caller.location.file);
                let is_test = if let Some((tname, tline, tkind)) =
                    runnable_cache.test_info_for_def(&c.caller)
                {
                    tests_map
                        .entry((rf.clone(), tline, tname))
                        .and_modify(|e| e.1 = e.1.min(hop))
                        .or_insert((tkind, hop));
                    true
                } else {
                    false
                };
                let id = (!is_syn && c.caller.kind != "local")
                    .then(|| make_handle(&snap, c.caller.crate_id, c.caller.local_def));
                transitive_callers.push(ImpactCaller {
                    id,
                    path: def_full_path(&c.caller),
                    file: rf,
                    line: c.caller.location.line,
                    hop,
                    sites: c.call_sites.len().max(1),
                });
                if !is_syn && !is_test && hop < eff_depth {
                    next_frontier.push(c.caller);
                }
            }
        }
        frontier = next_frontier;
    }

    if let Some(stop) = tracker.stop_reason {
        truncated = true;
        truncation_reason = Some(stop.to_owned());
        incomplete_set.insert("compute_budget_exceeded".to_owned());
    }

    // Deterministic ordering across every section.
    rsym_store::sort_unstable_by_cmp(&mut direct_callers, |a, b| {
        (&a.file, a.line, &a.path).cmp(&(&b.file, b.line, &b.path))
    });
    rsym_store::sort_unstable_by_cmp(&mut transitive_callers, |a, b| {
        (a.hop, &a.file, a.line, &a.path).cmp(&(b.hop, &b.file, b.line, &b.path))
    });
    let mut refs_files: Vec<ImpactFileRefs> = file_counts
        .into_iter()
        .map(|(file, count)| ImpactFileRefs { file, count })
        .collect();
    let mut ref_sites: Vec<ImpactFileSites> = file_lines
        .into_iter()
        .map(|(file, lines)| ImpactFileSites {
            file,
            lines: lines.into_iter().collect(),
        })
        .collect();
    let mut impacted_tests: Vec<ImpactedTest> = tests_map
        .into_iter()
        .map(|((file, line, name), (kind, hop))| ImpactedTest {
            name,
            file,
            line,
            kind: kind.to_owned(),
            hop,
        })
        .collect();
    rsym_store::sort_unstable_by_cmp(&mut impacted_tests, |a, b| {
        (a.hop, &a.file, a.line, &a.name).cmp(&(b.hop, &b.file, b.line, &b.name))
    });

    if eff_limit > 0 {
        let mut hit_limit = false;
        if direct_callers.len() > eff_limit {
            direct_callers.truncate(eff_limit);
            hit_limit = true;
        }
        if transitive_callers.len() > eff_limit {
            transitive_callers.truncate(eff_limit);
            hit_limit = true;
        }
        if refs_files.len() > eff_limit {
            refs_files.truncate(eff_limit);
            hit_limit = true;
        }
        if ref_sites.len() > eff_limit {
            ref_sites.truncate(eff_limit);
            hit_limit = true;
        }
        if impacted_tests.len() > eff_limit {
            impacted_tests.truncate(eff_limit);
            hit_limit = true;
        }
        if hit_limit {
            truncated = true;
            if truncation_reason.is_none() {
                truncation_reason = Some("limit_reached".to_owned());
            }
        }
    }

    Ok(ImpactReport {
        target: target_def.clone(),
        confidence,
        depth: eff_depth,
        direct_callers,
        transitive_callers,
        refs_files,
        ref_sites,
        impacted_tests,
        truncated,
        truncation_reason,
        incomplete: incomplete_set.into_iter().collect(),
    })
}

fn caller_to_json(c: &ImpactCaller, include_hop: bool) -> Value {
    let mut m = Map::new();
    if let Some(ref id) = c.id {
        m.insert("id".to_owned(), json!(id));
    }
    m.insert("path".to_owned(), json!(c.path));
    m.insert("file".to_owned(), json!(c.file));
    m.insert("line".to_owned(), json!(c.line));
    if include_hop {
        m.insert("hop".to_owned(), json!(c.hop));
    }
    if c.sites > 1 {
        m.insert("sites".to_owned(), json!(c.sites));
    }
    Value::Object(m)
}

fn test_to_json(t: &ImpactedTest) -> Value {
    let mut m = Map::new();
    m.insert("name".to_owned(), json!(t.name));
    m.insert("file".to_owned(), json!(t.file));
    m.insert("line".to_owned(), json!(t.line));
    if t.kind != "test" {
        m.insert("kind".to_owned(), json!(t.kind));
    }
    m.insert("hop".to_owned(), json!(t.hop));
    Value::Object(m)
}

#[cold]
pub fn build_impact_agent_json(ctx: &AgentCtx<'_>, report: &ImpactReport) -> String {
    let mut direct: Vec<Value> = report
        .direct_callers
        .iter()
        .map(|c| caller_to_json(c, false))
        .collect();
    let mut transitive: Vec<Value> = report
        .transitive_callers
        .iter()
        .map(|c| caller_to_json(c, true))
        .collect();
    let mut rfiles: Vec<Value> = report
        .refs_files
        .iter()
        .map(|f| json!([f.file, f.count]))
        .collect();
    let mut rsites: Vec<Value> = report
        .ref_sites
        .iter()
        .map(|s| json!([s.file, s.lines]))
        .collect();
    let mut tests: Vec<Value> = report.impacted_tests.iter().map(test_to_json).collect();

    let target_val = target_ref_json(&report.target, ctx.snap, ctx.ws_root);
    let conf_str = confidence_label(report.confidence);
    let merged_incomplete = merge_incomplete(&report.incomplete, ctx.extra_incomplete);
    let incomplete_val = json!(merged_incomplete);

    let build = |d: &[Value],
                 tr: &[Value],
                 rf: &[Value],
                 rs: &[Value],
                 ts: &[Value],
                 trunc: bool|
     -> Value {
        let is_complete = !trunc && merged_incomplete.is_empty();
        let mut m = Map::new();
        m.insert("v".to_owned(), json!(1));
        insert_req_id(&mut m, &ctx.req_id);
        m.insert("snapshot".to_owned(), json!(ctx.snap));
        m.insert("resolution".to_owned(), json!("unique"));
        m.insert("confidence".to_owned(), json!(conf_str));
        m.insert("fresh".to_owned(), json!(ctx.fresh));
        m.insert("target".to_owned(), target_val.clone());
        m.insert("depth".to_owned(), json!(report.depth));
        m.insert("direct_callers".to_owned(), Value::Array(d.to_vec()));
        if !tr.is_empty() {
            m.insert("transitive_callers".to_owned(), Value::Array(tr.to_vec()));
        }
        m.insert("refs_files".to_owned(), Value::Array(rf.to_vec()));
        m.insert("ref_sites".to_owned(), Value::Array(rs.to_vec()));
        m.insert("impacted_tests".to_owned(), Value::Array(ts.to_vec()));
        m.insert("complete".to_owned(), json!(is_complete));
        m.insert("truncated".to_owned(), json!(trunc));
        if trunc {
            let reason = report
                .truncation_reason
                .as_deref()
                .unwrap_or("output_max_bytes");
            m.insert("truncation_reason".to_owned(), json!(reason));
        }
        m.insert("incomplete".to_owned(), incomplete_val.clone());
        if let Some(ref st) = ctx.stats {
            m.insert("stats".to_owned(), st.clone());
        }
        Value::Object(m)
    };

    let initial = serde_json::to_string(&build(
        &direct,
        &transitive,
        &rfiles,
        &rsites,
        &tests,
        report.truncated,
    ))
    .unwrap_or_default();
    if ctx.max_bytes == 0 || initial.len() <= ctx.max_bytes {
        return initial;
    }

    // Progressively shrink lowest-priority arrays first while preserving `impacted_tests`!
    fn shrink_vec<F>(arr: &mut Vec<Value>, max_bytes: usize, render: F) -> Option<String>
    where
        F: Fn(&[Value]) -> String,
    {
        if arr.is_empty() {
            return None;
        }
        let empty = render(&[]);
        if empty.len() > max_bytes {
            arr.clear();
            return None;
        }
        // Upper bound `arr.len() - 1` guarantees `truncated: true` reflects at least one omitted
        // element even when `initial.len() == max_bytes + 1`.
        let mut lo = 0usize;
        let mut hi = arr.len() - 1;
        let mut best = empty;
        while lo < hi {
            let mid = (lo + hi).div_ceil(2);
            let cand = render(&arr[..mid]);
            if cand.len() <= max_bytes {
                best = cand;
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        arr.truncate(lo);
        Some(best)
    }

    // Shrink grouped `ref_sites: [[file, [line, ...]], ...]`, also preserving a partial line
    // prefix for the boundary file when a single file holds many reference sites.
    fn shrink_ref_sites<F>(
        raw: &[ImpactFileSites],
        arr: &mut Vec<Value>,
        max_bytes: usize,
        render: F,
    ) -> Option<String>
    where
        F: Fn(&[Value]) -> String,
    {
        if arr.is_empty() {
            return None;
        }
        let empty = render(&[]);
        if empty.len() > max_bytes {
            arr.clear();
            return None;
        }
        let mut lo = 0usize;
        let mut hi = arr.len() - 1;
        let mut best = empty;
        while lo < hi {
            let mid = (lo + hi).div_ceil(2);
            let cand = render(&arr[..mid]);
            if cand.len() <= max_bytes {
                best = cand;
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }

        // Try to keep a non-empty prefix of line numbers from the boundary file `raw[lo]`.
        if let Some(boundary) = raw.get(lo)
            && boundary.lines.len() > 1
        {
            let mut probe = Vec::with_capacity(lo + 1);
            probe.extend_from_slice(&arr[..lo]);
            probe.push(Value::Null);
            let mut l_lo = 0usize;
            let mut l_hi = boundary.lines.len() - 1;
            let mut best_boundary: Option<(Value, String)> = None;
            while l_lo < l_hi {
                let l_mid = (l_lo + l_hi).div_ceil(2);
                let val = json!([boundary.file, &boundary.lines[..l_mid]]);
                probe[lo] = val.clone();
                let cand = render(&probe);
                if cand.len() <= max_bytes {
                    best_boundary = Some((val, cand));
                    l_lo = l_mid;
                } else {
                    l_hi = l_mid - 1;
                }
            }
            if let Some((b_val, b_ser)) = best_boundary {
                arr.truncate(lo);
                arr.push(b_val);
                return Some(b_ser);
            }
        }

        arr.truncate(lo);
        Some(best)
    }

    // Trim whichever of `ref_sites` vs `transitive_callers` consumes more bytes first so neither
    // a huge ref-site list wipes out callers nor a large hop-2 caller fanout wipes out small
    // `ref_sites`.
    let rs_bytes = if rsites.is_empty() {
        0
    } else {
        let without_rs = serde_json::to_string(&build(
            &direct,
            &transitive,
            &rfiles,
            &[],
            &tests,
            report.truncated,
        ))
        .unwrap_or_default();
        initial.len().saturating_sub(without_rs.len())
    };
    let tr_bytes = if transitive.is_empty() {
        0
    } else {
        let without_tr = serde_json::to_string(&build(
            &direct,
            &[],
            &rfiles,
            &rsites,
            &tests,
            report.truncated,
        ))
        .unwrap_or_default();
        initial.len().saturating_sub(without_tr.len())
    };

    if rs_bytes > tr_bytes {
        if let Some(s) = shrink_ref_sites(&report.ref_sites, &mut rsites, ctx.max_bytes, |rs| {
            serde_json::to_string(&build(&direct, &transitive, &rfiles, rs, &tests, true))
                .unwrap_or_default()
        }) {
            return s;
        }
        if let Some(s) = shrink_vec(&mut transitive, ctx.max_bytes, |tr| {
            serde_json::to_string(&build(&direct, tr, &rfiles, &rsites, &tests, true))
                .unwrap_or_default()
        }) {
            return s;
        }
    } else {
        if let Some(s) = shrink_vec(&mut transitive, ctx.max_bytes, |tr| {
            serde_json::to_string(&build(&direct, tr, &rfiles, &rsites, &tests, true))
                .unwrap_or_default()
        }) {
            return s;
        }
        if let Some(s) = shrink_ref_sites(&report.ref_sites, &mut rsites, ctx.max_bytes, |rs| {
            serde_json::to_string(&build(&direct, &transitive, &rfiles, rs, &tests, true))
                .unwrap_or_default()
        }) {
            return s;
        }
    }
    if let Some(s) = shrink_vec(&mut direct, ctx.max_bytes, |d| {
        serde_json::to_string(&build(d, &transitive, &rfiles, &rsites, &tests, true))
            .unwrap_or_default()
    }) {
        return s;
    }
    if let Some(s) = shrink_vec(&mut rfiles, ctx.max_bytes, |rf| {
        serde_json::to_string(&build(&direct, &transitive, rf, &rsites, &tests, true))
            .unwrap_or_default()
    }) {
        return s;
    }
    if let Some(s) = shrink_vec(&mut tests, ctx.max_bytes, |ts| {
        serde_json::to_string(&build(&direct, &transitive, &rfiles, &rsites, ts, true))
            .unwrap_or_default()
    }) {
        return s;
    }

    enforce_max_bytes(build(&[], &[], &[], &[], &[], true), ctx.max_bytes)
}

#[cold]
pub fn print_impact_text(ws_root: &str, snap: &str, report: &ImpactReport, elapsed_ms: f64) {
    let tgt_handle = if is_synthetic_local_def(report.target.local_def) {
        "local".to_owned()
    } else {
        make_handle(snap, report.target.crate_id, report.target.local_def)
    };
    println!(
        "Impact for {} ({}  {}:{}, depth={}, confidence={}):",
        def_full_path(&report.target),
        tgt_handle,
        rel_path(ws_root, &report.target.location.file),
        report.target.location.line,
        report.depth,
        confidence_label(report.confidence),
    );
    println!("  Direct callers ({}):", report.direct_callers.len());
    for c in &report.direct_callers {
        println!(
            "    {}  {}:{} ({} site(s))",
            c.path, c.file, c.line, c.sites
        );
    }
    if !report.transitive_callers.is_empty() {
        println!(
            "  Transitive callers ({}):",
            report.transitive_callers.len()
        );
        for c in &report.transitive_callers {
            println!("    [hop {}] {}  {}:{}", c.hop, c.path, c.file, c.line);
        }
    }
    println!("  Referencing files ({}):", report.refs_files.len());
    for f in &report.refs_files {
        println!("    {} ({} ref(s))", f.file, f.count);
    }
    println!("  Impacted tests ({}):", report.impacted_tests.len());
    for t in &report.impacted_tests {
        println!(
            "    [hop {} {}] {}  {}:{}",
            t.hop, t.kind, t.name, t.file, t.line
        );
    }
    let msnap = mem::snapshot();
    let trunc_label = if report.truncated {
        match report.truncation_reason.as_deref() {
            Some(r) => format!(" (truncated: {r})"),
            None => " (truncated)".to_owned(),
        }
    } else {
        String::new()
    };
    eprintln!(
        "(impact{trunc_label} in {elapsed_ms:.2} ms | rss={:.2} MB, phys={:.2} MB)",
        msnap.rss_mb(),
        msnap.phys_mb()
    );
}

// ============================================================================
// Diff / Changed-Files Impact Analysis (`impact --diff <rev>` / `--changed-files`)
// ============================================================================

#[derive(Clone, Debug)]
pub enum DiffImpactSource {
    GitDiff { rev: String },
    ChangedFiles(Vec<PathBuf>),
}

#[derive(Clone, Debug, Serialize)]
pub struct ModifiedSymbol {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    pub path: String,
    pub kind: String,
    pub visibility: String,
    pub crate_name: String,
    pub file: String,
    pub line: u32,
}

#[derive(Clone, Debug, Serialize)]
pub struct AffectedPublicApi {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    pub path: String,
    pub kind: String,
    pub crate_name: String,
    pub file: String,
    pub line: u32,
    /// `"modified"` when directly edited, or `"caller"` when reached via callers.
    pub via: String,
    pub hop: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct CrateBlastRadius {
    pub crate_name: String,
    pub is_source_crate: bool,
    pub modified_symbols: usize,
    pub affected_public_apis: usize,
    pub direct_callers: usize,
    pub transitive_callers: usize,
    pub refs_files: usize,
    pub impacted_tests: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct DiffImpactReport {
    pub mode: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub diff_rev: Option<String>,
    pub depth: usize,
    pub changed_files: Vec<String>,
    pub modified_symbols: Vec<ModifiedSymbol>,
    pub affected_public_apis: Vec<AffectedPublicApi>,
    pub direct_callers: Vec<ImpactCaller>,
    pub transitive_callers: Vec<ImpactCaller>,
    pub refs_files: Vec<ImpactFileRefs>,
    pub impacted_tests: Vec<ImpactedTest>,
    pub cross_crate_blast_radius: Vec<CrateBlastRadius>,
    pub truncated: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub truncation_reason: Option<String>,
    pub incomplete: Vec<String>,
}

#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct ParsedGitDiff {
    pub rs_hunks: BTreeMap<String, Vec<(u32, u32)>>,
    pub deleted_rs_files: Vec<String>,
    pub non_rs_files: Vec<String>,
}

fn strip_git_diff_prefix(p: &str) -> &str {
    let trimmed = p.trim().trim_matches('"');
    trimmed
        .strip_prefix("a/")
        .or_else(|| trimmed.strip_prefix("b/"))
        .unwrap_or(trimmed)
}

fn parse_hunk_new_range(header: &str) -> Option<(u32, u32)> {
    // Format: `@@ -a[,b] +c[,d] @@ ...`
    let after_plus = header.split('+').nth(1)?;
    let span_part = after_plus.split_whitespace().next()?;
    let (start_s, count_s) = match span_part.split_once(',') {
        Some((s, c)) => (s, Some(c)),
        None => (span_part, None),
    };
    let start: u32 = start_s.parse().ok()?;
    let count: u32 = match count_s {
        Some(c) => c.parse().ok()?,
        None => 1,
    };
    if count == 0 {
        // Pure deletion hunk: anchor at surrounding line so enclosing symbol is still detected.
        let anchor = start.max(1);
        Some((anchor, anchor))
    } else {
        let s = start.max(1);
        Some((s, s.saturating_add(count - 1)))
    }
}

pub(crate) fn parse_unified_diff(diff_text: &str) -> ParsedGitDiff {
    let mut parsed = ParsedGitDiff::default();
    let mut cur_old: Option<String> = None;
    let mut cur_new: Option<String> = None;

    for line in diff_text.lines() {
        if let Some(rest) = line.strip_prefix("diff --git ") {
            let _ = rest;
            cur_old = None;
            cur_new = None;
        } else if let Some(rest) = line.strip_prefix("--- ") {
            let p = rest.trim();
            cur_old = if p == "/dev/null" {
                None
            } else {
                Some(strip_git_diff_prefix(p).to_owned())
            };
        } else if let Some(rest) = line.strip_prefix("+++ ") {
            let p = rest.trim();
            if p == "/dev/null" {
                if let Some(ref old_p) = cur_old {
                    if old_p.ends_with(".rs") {
                        if !parsed.deleted_rs_files.contains(old_p) {
                            parsed.deleted_rs_files.push(old_p.clone());
                        }
                    } else if !parsed.non_rs_files.contains(old_p) {
                        parsed.non_rs_files.push(old_p.clone());
                    }
                }
                cur_new = None;
            } else {
                let rel = strip_git_diff_prefix(p).to_owned();
                if rel.ends_with(".rs") {
                    parsed.rs_hunks.entry(rel.clone()).or_default();
                } else if !parsed.non_rs_files.contains(&rel) {
                    parsed.non_rs_files.push(rel.clone());
                }
                cur_new = Some(rel);
            }
        } else if line.starts_with("@@ ")
            && let Some(ref file) = cur_new
            && file.ends_with(".rs")
            && let Some(range) = parse_hunk_new_range(line)
        {
            parsed.rs_hunks.entry(file.clone()).or_default().push(range);
        }
    }

    parsed
}

fn ranges_overlap(a_start: u32, a_end: u32, ranges: &[(u32, u32)]) -> bool {
    ranges.iter().any(|&(s, e)| a_start <= e && s <= a_end)
}

fn is_leaf_impact_kind(kind: &str) -> bool {
    matches!(
        kind,
        "fn" | "struct"
            | "enum"
            | "union"
            | "trait"
            | "type"
            | "const"
            | "static"
            | "macro_rules"
            | "macro"
    )
}

/// Collect outline nodes overlapping `hunk_ranges` (or all concrete definitions when
/// `hunk_ranges` is `None`, i.e. `--changed-files`), preferring innermost concrete items inside
/// `mod` / `impl` blocks.
fn collect_matching_outline_nodes<'a>(
    nodes: &'a [OutlineNode],
    hunk_ranges: Option<&[(u32, u32)]>,
    out: &mut Vec<&'a OutlineNode>,
) {
    for n in nodes {
        if let Some(ranges) = hunk_ranges
            && !ranges_overlap(n.line, n.end_line, ranges)
        {
            continue;
        }
        let before = out.len();
        if !n.children.is_empty() {
            collect_matching_outline_nodes(&n.children, hunk_ranges, out);
        }
        let child_matched = out.len() > before;
        if is_leaf_impact_kind(&n.kind) {
            if !child_matched {
                out.push(n);
            } else if let Some(ranges) = hunk_ranges
                && ranges_overlap(n.line, n.line, ranges)
            {
                // Header line of struct/enum/trait itself changed as well as a nested item.
                out.push(n);
            }
        }
    }
}

fn crate_name_for_rel_file(engine: &NavEngine, ws_root: &str, rel_file: &str) -> String {
    let abs = if Path::new(rel_file).is_absolute() {
        PathBuf::from(rel_file)
    } else if !ws_root.is_empty() {
        Path::new(ws_root).join(rel_file)
    } else {
        PathBuf::from(rel_file)
    };
    let world = engine.world();
    let mut best: Option<(usize, &str)> = None;
    for c in world.crates() {
        if c.is_workspace == 0 {
            continue;
        }
        let root = world.str_at(c.root_path_off);
        if root.is_empty() {
            continue;
        }
        if abs.starts_with(Path::new(root)) && best.is_none_or(|(bl, _)| root.len() > bl) {
            best = Some((root.len(), world.str_at(c.name_off)));
        }
    }
    best.map(|(_, n)| n.to_owned()).unwrap_or_default()
}

/// Compute multi-symbol semantic blast radius from `git diff <rev>` or `--changed-files <paths...>`.
pub fn compute_diff_impact(
    engine: &NavEngine,
    source: &DiffImpactSource,
    depth: usize,
    eff_limit: usize,
    budget: ImpactBudget,
) -> io::Result<DiffImpactReport> {
    let eff_depth = depth.min(MAX_IMPACT_DEPTH);
    let snap = engine.snapshot_id();
    let ws_root = engine.workspace_root();
    let mut incomplete_set: BTreeSet<String> = BTreeSet::new();
    let mut truncated = depth > MAX_IMPACT_DEPTH;
    let mut truncation_reason: Option<String> =
        (depth > MAX_IMPACT_DEPTH).then(|| "depth_capped".to_owned());
    let mut tracker = BudgetTracker::new(budget);

    // 1. Gather changed `.rs` files + optional per-file changed line ranges.
    type FileHunkMap = BTreeMap<PathBuf, Option<Vec<(u32, u32)>>>;
    let (mode, diff_rev, file_hunks): (String, Option<String>, FileHunkMap) = match source {
        DiffImpactSource::GitDiff { rev } => {
            let git_dir = if ws_root.is_empty() {
                Path::new(".")
            } else {
                Path::new(ws_root)
            };
            // Pass `--relative` and `-c diff.noprefix=false` so workspaces nested inside a
            // subdirectory of a parent git repository (e.g. `repo/services/api/`) emit paths
            // relative to `ws_root` without double-prefixing `services/api/services/api/...`
            // and without pulling unrelated sibling directories into `changed_files`.
            let out = Command::new("git")
                .args([
                    "-c",
                    "diff.noprefix=false",
                    "-c",
                    "diff.mnemonicPrefix=false",
                ])
                .arg("-C")
                .arg(git_dir)
                .args([
                    "diff",
                    "--relative",
                    "--src-prefix=a/",
                    "--dst-prefix=b/",
                    "--unified=0",
                    "--no-color",
                    "--no-ext-diff",
                    rev,
                ])
                .output()
                .map_err(|e| {
                    io::Error::other(format!("failed to execute `git diff {rev}`: {e}"))
                })?;
            if !out.status.success() {
                let stderr = String::from_utf8_lossy(&out.stderr).trim().to_owned();
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "git diff `{rev}` failed: {}",
                        if stderr.is_empty() {
                            out.status.to_string()
                        } else {
                            stderr
                        }
                    ),
                ));
            }
            let diff_text = String::from_utf8_lossy(&out.stdout);
            let parsed = parse_unified_diff(&diff_text);
            if !parsed.deleted_rs_files.is_empty() {
                incomplete_set.insert("deleted_rs_files_skipped".to_owned());
            }
            if !parsed.non_rs_files.is_empty() {
                incomplete_set.insert("non_rs_files_skipped".to_owned());
            }
            let mut map = BTreeMap::new();
            for (rel, ranges) in parsed.rs_hunks {
                let abs = git_dir.join(&rel);
                map.insert(abs, Some(ranges));
            }
            ("diff".to_owned(), Some(rev.clone()), map)
        }
        DiffImpactSource::ChangedFiles(paths) => {
            let mut map = BTreeMap::new();
            for raw in paths {
                let resolved = if raw.is_absolute() || raw.exists() {
                    raw.clone()
                } else if !ws_root.is_empty() {
                    Path::new(ws_root).join(raw)
                } else {
                    raw.clone()
                };
                if resolved.extension().and_then(|e| e.to_str()) != Some("rs") {
                    incomplete_set.insert("non_rs_files_skipped".to_owned());
                    continue;
                }
                map.insert(resolved, None);
            }
            ("changed_files".to_owned(), None, map)
        }
    };

    // 2. Extract modified Rust definitions via `outline_file` + `resolve_position_target`.
    let mut changed_files_rel: Vec<String> = Vec::new();
    let mut seed_defs: Vec<ResolvedDef> = Vec::new();
    let mut seen_seeds: BTreeSet<(u16, u32)> = BTreeSet::new();
    let max_symbols = budget
        .max_candidates
        .unwrap_or(DEFAULT_MAX_DIFF_SYMBOLS)
        .min(DEFAULT_MAX_DIFF_SYMBOLS);

    for (abs_path, hunks_opt) in &file_hunks {
        if tracker.time_exceeded() {
            break;
        }
        let rf = rel_path(ws_root, &abs_path.to_string_lossy());
        changed_files_rel.push(rf);
        if !abs_path.is_file() {
            incomplete_set.insert("changed_file_missing_on_disk".to_owned());
            continue;
        }
        let Ok(src) = fs::read_to_string(abs_path) else {
            incomplete_set.insert("changed_file_unreadable".to_owned());
            continue;
        };
        let Ok(outline) = engine.outline_file(abs_path, false) else {
            incomplete_set.insert("unindexed_changed_file".to_owned());
            continue;
        };
        let line_idx = LineIndex::new(&src);
        let mut matched_nodes = Vec::new();
        collect_matching_outline_nodes(&outline, hunks_opt.as_deref(), &mut matched_nodes);
        if matched_nodes.is_empty() && hunks_opt.as_ref().is_some_and(|h| !h.is_empty()) {
            incomplete_set.insert("diff_outside_indexed_items".to_owned());
        }
        for node in matched_nodes {
            if tracker.time_exceeded() {
                break;
            }
            if seed_defs.len() >= max_symbols {
                truncated = true;
                if budget.max_candidates.is_some() {
                    tracker.stop_reason = Some("compute_budget_candidates_exceeded");
                } else if truncation_reason.is_none() {
                    truncation_reason = Some("diff_symbol_cap".to_owned());
                }
                break;
            }
            let (name_line, name_col) = line_idx.line_col(node.name_start);
            if let Ok(pos_res) = engine.resolve_position_target(abs_path, name_line, name_col)
                && let Some(def) = pos_res.target
                && !is_synthetic_local_def(def.local_def)
                && seen_seeds.insert((def.crate_id, def.local_def))
            {
                seed_defs.push(def);
            }
        }
    }

    // 3. Aggregate per-symbol semantic impact respecting the shared compute budget.
    let mut modified_symbols: Vec<ModifiedSymbol> = Vec::new();
    let mut pub_apis_map: BTreeMap<(String, String, u32, Option<String>), AffectedPublicApi> =
        BTreeMap::new();
    let mut direct_map: BTreeMap<(String, String, u32, Option<String>), ImpactCaller> =
        BTreeMap::new();
    let mut transitive_map: BTreeMap<(String, String, u32, Option<String>), ImpactCaller> =
        BTreeMap::new();
    let mut refs_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut tests_map: BTreeMap<(String, u32, String), ImpactedTest> = BTreeMap::new();
    let mut source_crates: BTreeSet<String> = BTreeSet::new();

    for def in &seed_defs {
        let rf = rel_path(ws_root, &def.location.file);
        source_crates.insert(def.crate_name.clone());
        let id = Some(make_handle(&snap, def.crate_id, def.local_def));
        let path = def_full_path(def);
        modified_symbols.push(ModifiedSymbol {
            id: id.clone(),
            path: path.clone(),
            kind: def.kind.clone(),
            visibility: def.visibility.clone(),
            crate_name: def.crate_name.clone(),
            file: rf.clone(),
            line: def.location.line,
        });
        if def.visibility == "pub" {
            pub_apis_map.insert(
                (path.clone(), rf.clone(), def.location.line, id.clone()),
                AffectedPublicApi {
                    id,
                    path,
                    kind: def.kind.clone(),
                    crate_name: def.crate_name.clone(),
                    file: rf,
                    line: def.location.line,
                    via: "modified".to_owned(),
                    hop: 0,
                },
            );
        }
    }

    // Track modified seed definitions strictly by `GlobalDefId` (never by string `def_full_path`,
    // which omits impl receiver types and would falsely exclude same-module callers like `B::new`
    // calling `A::new`!).
    let seed_ids: BTreeSet<GlobalDefId> = seed_defs
        .iter()
        .map(|d| GlobalDefId {
            crate_id: d.crate_id,
            local_def: d.local_def,
        })
        .collect();

    for def in &seed_defs {
        if tracker.time_exceeded() || tracker.exhausted() {
            break;
        }
        let rem_ms = tracker
            .deadline
            .map(|dl| dl.saturating_duration_since(Instant::now()).as_millis() as u64);
        let sym_budget = ImpactBudget {
            max_ms: rem_ms,
            max_candidates: tracker.remaining_candidates(),
        };
        let spec = TargetSpec::Handle {
            snap: snap.clone(),
            id: GlobalDefId {
                crate_id: def.crate_id,
                local_def: def.local_def,
            },
        };
        let sym_rep = compute_impact_with_budget(
            engine,
            &spec,
            def,
            ResolutionConfidence::Exact,
            eff_depth,
            0, // Aggregate fully before applying top-level `eff_limit`.
            sym_budget,
        )?;
        if sym_rep.truncated {
            truncated = true;
            if let Some(ref r) = sym_rep.truncation_reason {
                if r.starts_with("compute_budget_") {
                    tracker.stop_reason = Some(if r.contains("time") {
                        "compute_budget_time_exceeded"
                    } else {
                        "compute_budget_candidates_exceeded"
                    });
                } else if truncation_reason.is_none() {
                    truncation_reason = Some(r.clone());
                }
            }
        }
        for inc in sym_rep.incomplete {
            incomplete_set.insert(inc);
        }
        tracker
            .record_verified(sym_rep.direct_callers.len() + sym_rep.transitive_callers.len() + 1);

        for c in sym_rep.direct_callers {
            let caller_gid =
                c.id.as_deref()
                    .and_then(|hid| match crate::agent::parse_target_spec(hid) {
                        Ok(TargetSpec::Handle { id: gid, .. }) => Some(gid),
                        _ => None,
                    });
            if caller_gid.is_some_and(|gid| seed_ids.contains(&gid)) {
                continue;
            }
            let key = (c.path.clone(), c.file.clone(), c.line, c.id.clone());
            if let Some(gid) = caller_gid
                && let Some(cdef) = engine.resolve_def_by_id(gid)
                && cdef.visibility == "pub"
            {
                pub_apis_map
                    .entry(key.clone())
                    .and_modify(|e| {
                        if 1 < e.hop {
                            e.hop = 1;
                            e.via = "caller".to_owned();
                        }
                    })
                    .or_insert_with(|| AffectedPublicApi {
                        id: c.id.clone(),
                        path: c.path.clone(),
                        kind: cdef.kind,
                        crate_name: cdef.crate_name,
                        file: c.file.clone(),
                        line: c.line,
                        via: "caller".to_owned(),
                        hop: 1,
                    });
            }
            transitive_map.remove(&key);
            direct_map
                .entry(key)
                .and_modify(|e| e.sites = e.sites.saturating_add(c.sites))
                .or_insert(c);
        }

        for c in sym_rep.transitive_callers {
            let caller_gid =
                c.id.as_deref()
                    .and_then(|hid| match crate::agent::parse_target_spec(hid) {
                        Ok(TargetSpec::Handle { id: gid, .. }) => Some(gid),
                        _ => None,
                    });
            if caller_gid.is_some_and(|gid| seed_ids.contains(&gid)) {
                continue;
            }
            let key = (c.path.clone(), c.file.clone(), c.line, c.id.clone());
            if direct_map.contains_key(&key) {
                continue;
            }
            if let Some(gid) = caller_gid
                && let Some(cdef) = engine.resolve_def_by_id(gid)
                && cdef.visibility == "pub"
            {
                pub_apis_map
                    .entry(key.clone())
                    .and_modify(|e| e.hop = e.hop.min(c.hop))
                    .or_insert_with(|| AffectedPublicApi {
                        id: c.id.clone(),
                        path: c.path.clone(),
                        kind: cdef.kind,
                        crate_name: cdef.crate_name,
                        file: c.file.clone(),
                        line: c.line,
                        via: "caller".to_owned(),
                        hop: c.hop,
                    });
            }
            transitive_map
                .entry(key)
                .and_modify(|e| {
                    e.hop = e.hop.min(c.hop);
                    e.sites = e.sites.saturating_add(c.sites);
                })
                .or_insert(c);
        }

        for f in sym_rep.refs_files {
            *refs_counts.entry(f.file).or_insert(0) += f.count;
        }
        for t in sym_rep.impacted_tests {
            let key = (t.file.clone(), t.line, t.name.clone());
            tests_map
                .entry(key)
                .and_modify(|e| e.hop = e.hop.min(t.hop))
                .or_insert(t);
        }
    }

    if let Some(stop) = tracker.stop_reason {
        truncated = true;
        truncation_reason = Some(stop.to_owned());
        incomplete_set.insert("compute_budget_exceeded".to_owned());
    }

    // 4. Compute cross-crate blast radius before applying per-section `eff_limit`.
    let mut crate_map: BTreeMap<String, CrateBlastRadius> = BTreeMap::new();
    fn ensure_crate_entry(
        crate_map: &mut BTreeMap<String, CrateBlastRadius>,
        name: String,
        is_src: bool,
    ) -> &mut CrateBlastRadius {
        let entry = crate_map
            .entry(name.clone())
            .or_insert_with(|| CrateBlastRadius {
                crate_name: name,
                is_source_crate: is_src,
                modified_symbols: 0,
                affected_public_apis: 0,
                direct_callers: 0,
                transitive_callers: 0,
                refs_files: 0,
                impacted_tests: 0,
            });
        if is_src {
            entry.is_source_crate = true;
        }
        entry
    }
    for m in &modified_symbols {
        ensure_crate_entry(&mut crate_map, m.crate_name.clone(), true).modified_symbols += 1;
    }
    for api in pub_apis_map.values() {
        let is_src = source_crates.contains(&api.crate_name);
        ensure_crate_entry(&mut crate_map, api.crate_name.clone(), is_src).affected_public_apis +=
            1;
    }
    for c in direct_map.values() {
        let cname = c.path.split("::").next().unwrap_or("").to_owned();
        if !cname.is_empty() {
            let is_src = source_crates.contains(&cname);
            ensure_crate_entry(&mut crate_map, cname, is_src).direct_callers += 1;
        }
    }
    for c in transitive_map.values() {
        let cname = c.path.split("::").next().unwrap_or("").to_owned();
        if !cname.is_empty() {
            let is_src = source_crates.contains(&cname);
            ensure_crate_entry(&mut crate_map, cname, is_src).transitive_callers += 1;
        }
    }
    for rf in refs_counts.keys() {
        let cname = crate_name_for_rel_file(engine, ws_root, rf);
        if !cname.is_empty() {
            let is_src = source_crates.contains(&cname);
            ensure_crate_entry(&mut crate_map, cname, is_src).refs_files += 1;
        }
    }
    for t in tests_map.values() {
        let cname = crate_name_for_rel_file(engine, ws_root, &t.file);
        if !cname.is_empty() {
            let is_src = source_crates.contains(&cname);
            ensure_crate_entry(&mut crate_map, cname, is_src).impacted_tests += 1;
        }
    }

    let mut affected_public_apis: Vec<AffectedPublicApi> = pub_apis_map.into_values().collect();
    rsym_store::sort_unstable_by_cmp(&mut affected_public_apis, |a, b| {
        (a.hop, &a.crate_name, &a.path).cmp(&(b.hop, &b.crate_name, &b.path))
    });
    let mut direct_callers: Vec<ImpactCaller> = direct_map.into_values().collect();
    rsym_store::sort_unstable_by_cmp(&mut direct_callers, |a, b| {
        (&a.file, a.line, &a.path).cmp(&(&b.file, b.line, &b.path))
    });
    let mut transitive_callers: Vec<ImpactCaller> = transitive_map.into_values().collect();
    rsym_store::sort_unstable_by_cmp(&mut transitive_callers, |a, b| {
        (a.hop, &a.file, a.line, &a.path).cmp(&(b.hop, &b.file, b.line, &b.path))
    });
    let mut refs_files: Vec<ImpactFileRefs> = refs_counts
        .into_iter()
        .map(|(file, count)| ImpactFileRefs { file, count })
        .collect();
    let mut impacted_tests: Vec<ImpactedTest> = tests_map.into_values().collect();
    rsym_store::sort_unstable_by_cmp(&mut impacted_tests, |a, b| {
        (a.hop, &a.file, a.line, &a.name).cmp(&(b.hop, &b.file, b.line, &b.name))
    });
    let mut cross_crate_blast_radius: Vec<CrateBlastRadius> = crate_map.into_values().collect();
    rsym_store::sort_unstable_by_cmp(&mut cross_crate_blast_radius, |a, b| {
        (b.is_source_crate, &a.crate_name).cmp(&(a.is_source_crate, &b.crate_name))
    });

    if eff_limit > 0 {
        let mut hit_limit = false;
        for len_exceeded in [
            {
                let x = modified_symbols.len() > eff_limit;
                modified_symbols.truncate(eff_limit);
                x
            },
            {
                let x = affected_public_apis.len() > eff_limit;
                affected_public_apis.truncate(eff_limit);
                x
            },
            {
                let x = direct_callers.len() > eff_limit;
                direct_callers.truncate(eff_limit);
                x
            },
            {
                let x = transitive_callers.len() > eff_limit;
                transitive_callers.truncate(eff_limit);
                x
            },
            {
                let x = refs_files.len() > eff_limit;
                refs_files.truncate(eff_limit);
                x
            },
            {
                let x = impacted_tests.len() > eff_limit;
                impacted_tests.truncate(eff_limit);
                x
            },
        ] {
            hit_limit |= len_exceeded;
        }
        if hit_limit {
            truncated = true;
            if truncation_reason.is_none() {
                truncation_reason = Some("limit_reached".to_owned());
            }
        }
    }

    Ok(DiffImpactReport {
        mode,
        diff_rev,
        depth: eff_depth,
        changed_files: changed_files_rel,
        modified_symbols,
        affected_public_apis,
        direct_callers,
        transitive_callers,
        refs_files,
        impacted_tests,
        cross_crate_blast_radius,
        truncated,
        truncation_reason,
        incomplete: incomplete_set.into_iter().collect(),
    })
}

#[cold]
pub fn build_diff_impact_agent_json(ctx: &AgentCtx<'_>, report: &DiffImpactReport) -> String {
    let mut mod_syms: Vec<Value> = report
        .modified_symbols
        .iter()
        .map(|s| {
            let mut m = Map::new();
            if let Some(ref id) = s.id {
                m.insert("id".to_owned(), json!(id));
            }
            m.insert("path".to_owned(), json!(s.path));
            m.insert("kind".to_owned(), json!(s.kind));
            m.insert("vis".to_owned(), json!(s.visibility));
            m.insert("file".to_owned(), json!(s.file));
            m.insert("line".to_owned(), json!(s.line));
            Value::Object(m)
        })
        .collect();
    let mut pub_apis: Vec<Value> = report
        .affected_public_apis
        .iter()
        .map(|a| {
            let mut m = Map::new();
            if let Some(ref id) = a.id {
                m.insert("id".to_owned(), json!(id));
            }
            m.insert("path".to_owned(), json!(a.path));
            m.insert("kind".to_owned(), json!(a.kind));
            m.insert("crate".to_owned(), json!(a.crate_name));
            m.insert("file".to_owned(), json!(a.file));
            m.insert("line".to_owned(), json!(a.line));
            m.insert("via".to_owned(), json!(a.via));
            m.insert("hop".to_owned(), json!(a.hop));
            Value::Object(m)
        })
        .collect();
    let mut direct: Vec<Value> = report
        .direct_callers
        .iter()
        .map(|c| caller_to_json(c, false))
        .collect();
    let mut transitive: Vec<Value> = report
        .transitive_callers
        .iter()
        .map(|c| caller_to_json(c, true))
        .collect();
    let mut rfiles: Vec<Value> = report
        .refs_files
        .iter()
        .map(|f| json!([f.file, f.count]))
        .collect();
    let mut tests: Vec<Value> = report.impacted_tests.iter().map(test_to_json).collect();
    let mut crates: Vec<Value> = report
        .cross_crate_blast_radius
        .iter()
        .map(|c| serde_json::to_value(c).unwrap_or(Value::Null))
        .collect();

    let merged_incomplete = merge_incomplete(&report.incomplete, ctx.extra_incomplete);
    let incomplete_val = json!(merged_incomplete);

    #[allow(clippy::too_many_arguments)]
    let build = |ms: &[Value],
                 pa: &[Value],
                 d: &[Value],
                 tr: &[Value],
                 rf: &[Value],
                 ts: &[Value],
                 cr: &[Value],
                 trunc: bool,
                 reason_override: Option<&str>|
     -> Value {
        let is_complete = !trunc && merged_incomplete.is_empty();
        let mut m = Map::new();
        m.insert("v".to_owned(), json!(1));
        insert_req_id(&mut m, &ctx.req_id);
        m.insert("snapshot".to_owned(), json!(ctx.snap));
        m.insert("mode".to_owned(), json!(report.mode));
        if let Some(ref rev) = report.diff_rev {
            m.insert("diff_rev".to_owned(), json!(rev));
        }
        m.insert("fresh".to_owned(), json!(ctx.fresh));
        m.insert("depth".to_owned(), json!(report.depth));
        m.insert("changed_files".to_owned(), json!(report.changed_files));
        m.insert("modified_symbols".to_owned(), Value::Array(ms.to_vec()));
        m.insert("affected_public_apis".to_owned(), Value::Array(pa.to_vec()));
        m.insert("direct_callers".to_owned(), Value::Array(d.to_vec()));
        if !tr.is_empty() {
            m.insert("transitive_callers".to_owned(), Value::Array(tr.to_vec()));
        }
        m.insert("refs_files".to_owned(), Value::Array(rf.to_vec()));
        m.insert("impacted_tests".to_owned(), Value::Array(ts.to_vec()));
        m.insert(
            "cross_crate_blast_radius".to_owned(),
            Value::Array(cr.to_vec()),
        );
        m.insert("complete".to_owned(), json!(is_complete));
        m.insert("truncated".to_owned(), json!(trunc));
        if trunc {
            let r = reason_override
                .or(report.truncation_reason.as_deref())
                .unwrap_or("output_max_bytes");
            m.insert("truncation_reason".to_owned(), json!(r));
        }
        m.insert("incomplete".to_owned(), incomplete_val.clone());
        if let Some(ref st) = ctx.stats {
            m.insert("stats".to_owned(), st.clone());
        }
        Value::Object(m)
    };

    let initial = serde_json::to_string(&build(
        &mod_syms,
        &pub_apis,
        &direct,
        &transitive,
        &rfiles,
        &tests,
        &crates,
        report.truncated,
        None,
    ))
    .unwrap_or_default();
    if ctx.max_bytes == 0 || initial.len() <= ctx.max_bytes {
        return initial;
    }

    let reason_out = report
        .truncation_reason
        .as_deref()
        .unwrap_or("output_max_bytes");
    if let Some(s) = shrink_arr(&mut transitive, ctx.max_bytes, |tr| {
        serde_json::to_string(&build(
            &mod_syms,
            &pub_apis,
            &direct,
            tr,
            &rfiles,
            &tests,
            &crates,
            true,
            Some(reason_out),
        ))
        .unwrap_or_default()
    }) {
        return s;
    }
    if let Some(s) = shrink_arr(&mut rfiles, ctx.max_bytes, |rf| {
        serde_json::to_string(&build(
            &mod_syms,
            &pub_apis,
            &direct,
            &transitive,
            rf,
            &tests,
            &crates,
            true,
            Some(reason_out),
        ))
        .unwrap_or_default()
    }) {
        return s;
    }
    if let Some(s) = shrink_arr(&mut direct, ctx.max_bytes, |d| {
        serde_json::to_string(&build(
            &mod_syms,
            &pub_apis,
            d,
            &transitive,
            &rfiles,
            &tests,
            &crates,
            true,
            Some(reason_out),
        ))
        .unwrap_or_default()
    }) {
        return s;
    }
    if let Some(s) = shrink_arr(&mut mod_syms, ctx.max_bytes, |ms| {
        serde_json::to_string(&build(
            ms,
            &pub_apis,
            &direct,
            &transitive,
            &rfiles,
            &tests,
            &crates,
            true,
            Some(reason_out),
        ))
        .unwrap_or_default()
    }) {
        return s;
    }
    if let Some(s) = shrink_arr(&mut pub_apis, ctx.max_bytes, |pa| {
        serde_json::to_string(&build(
            &mod_syms,
            pa,
            &direct,
            &transitive,
            &rfiles,
            &tests,
            &crates,
            true,
            Some(reason_out),
        ))
        .unwrap_or_default()
    }) {
        return s;
    }
    if let Some(s) = shrink_arr(&mut tests, ctx.max_bytes, |ts| {
        serde_json::to_string(&build(
            &mod_syms,
            &pub_apis,
            &direct,
            &transitive,
            &rfiles,
            ts,
            &crates,
            true,
            Some(reason_out),
        ))
        .unwrap_or_default()
    }) {
        return s;
    }
    if let Some(s) = shrink_arr(&mut crates, ctx.max_bytes, |cr| {
        serde_json::to_string(&build(
            &mod_syms,
            &pub_apis,
            &direct,
            &transitive,
            &rfiles,
            &tests,
            cr,
            true,
            Some(reason_out),
        ))
        .unwrap_or_default()
    }) {
        return s;
    }

    enforce_max_bytes(
        build(&[], &[], &[], &[], &[], &[], &[], true, Some(reason_out)),
        ctx.max_bytes,
    )
}

#[cold]
pub fn print_diff_impact_text(report: &DiffImpactReport, elapsed_ms: f64) {
    let hdr = match &report.diff_rev {
        Some(rev) => format!("diff {rev}"),
        None => format!("{} changed file(s)", report.changed_files.len()),
    };
    println!(
        "Diff impact ({hdr}, depth={}, modified_symbols={}):",
        report.depth,
        report.modified_symbols.len()
    );
    println!(
        "  Affected public APIs ({}):",
        report.affected_public_apis.len()
    );
    for a in &report.affected_public_apis {
        println!(
            "    [{} hop {}] {}  {}:{}",
            a.via, a.hop, a.path, a.file, a.line
        );
    }
    println!(
        "  Cross-crate blast radius ({}):",
        report.cross_crate_blast_radius.len()
    );
    for c in &report.cross_crate_blast_radius {
        println!(
            "    {}{}  mod={} pub_api={} direct={} transitive={} files={} tests={}",
            c.crate_name,
            if c.is_source_crate { " (source)" } else { "" },
            c.modified_symbols,
            c.affected_public_apis,
            c.direct_callers,
            c.transitive_callers,
            c.refs_files,
            c.impacted_tests
        );
    }
    println!("  Direct callers ({}):", report.direct_callers.len());
    for c in &report.direct_callers {
        println!(
            "    {}  {}:{} ({} site(s))",
            c.path, c.file, c.line, c.sites
        );
    }
    if !report.transitive_callers.is_empty() {
        println!(
            "  Transitive callers ({}):",
            report.transitive_callers.len()
        );
        for c in &report.transitive_callers {
            println!("    [hop {}] {}  {}:{}", c.hop, c.path, c.file, c.line);
        }
    }
    println!("  Impacted tests ({}):", report.impacted_tests.len());
    for t in &report.impacted_tests {
        println!(
            "    [hop {} {}] {}  {}:{}",
            t.hop, t.kind, t.name, t.file, t.line
        );
    }
    if !report.incomplete.is_empty() {
        println!("  Incomplete: {}", report.incomplete.join(", "));
    }
    let msnap = mem::snapshot();
    let trunc_label = if report.truncated {
        match report.truncation_reason.as_deref() {
            Some(r) => format!(" (truncated: {r})"),
            None => " (truncated)".to_owned(),
        }
    } else {
        String::new()
    };
    eprintln!(
        "(diff-impact{trunc_label} in {elapsed_ms:.2} ms | rss={:.2} MB, phys={:.2} MB)",
        msnap.rss_mb(),
        msnap.phys_mb()
    );
}

fn shrink_arr<F>(arr: &mut Vec<Value>, max_bytes: usize, render: F) -> Option<String>
where
    F: Fn(&[Value]) -> String,
{
    if arr.is_empty() {
        return None;
    }
    let empty = render(&[]);
    if empty.len() > max_bytes {
        arr.clear();
        return None;
    }
    let mut lo = 0usize;
    let mut hi = arr.len() - 1;
    let mut best = empty;
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        let cand = render(&arr[..mid]);
        if cand.len() <= max_bytes {
            best = cand;
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    arr.truncate(lo);
    Some(best)
}

/// Compact single-line `--format agent` JSON serialization for dual-snapshot semantic diff
/// (`rsym impact --between <BASE> <HEAD>`), strictly honoring `--max-bytes`.
pub fn build_semantic_diff_agent_json(
    max_bytes: usize,
    stats: Option<&Value>,
    base_fresh: bool,
    head_fresh: bool,
    extra_incomplete: &[String],
    report: &SemanticDiffReport,
) -> String {
    let mut removed: Vec<Value> = report
        .removed_defs
        .iter()
        .map(|d| {
            let mut m = Map::new();
            m.insert("path".to_owned(), json!(d.logical_path));
            m.insert("kind".to_owned(), json!(d.kind));
            m.insert("vis".to_owned(), json!(d.visibility));
            m.insert("file".to_owned(), json!(d.base_file));
            m.insert("line".to_owned(), json!(d.base_line));
            if d.absent_from_head_index {
                m.insert("absent_from_head_index".to_owned(), json!(true));
            }
            if d.file_deleted {
                m.insert("file_deleted".to_owned(), json!(true));
            }
            if let Some(rc) = d.original_ref_count {
                m.insert("orig_refs".to_owned(), json!(rc));
            }
            if !d.original_callers.is_empty() {
                let cs: Vec<Value> = d
                    .original_callers
                    .iter()
                    .map(|c| {
                        if c.enclosing_fn.is_empty() {
                            json!([c.file, c.line, c.col, c.context])
                        } else {
                            json!([c.file, c.line, c.col, c.context, c.enclosing_fn])
                        }
                    })
                    .collect();
                m.insert("orig_callers".to_owned(), Value::Array(cs));
            }
            if d.callers_truncated {
                m.insert("callers_truncated".to_owned(), json!(true));
            }
            Value::Object(m)
        })
        .collect();
    let mut added: Vec<Value> = report
        .added_defs
        .iter()
        .map(|d| {
            json!({
                "path": d.logical_path,
                "kind": d.kind,
                "vis": d.visibility,
                "file": d.head_file,
                "line": d.head_line,
            })
        })
        .collect();
    let mut sig_changed: Vec<Value> = report
        .signature_changed
        .iter()
        .map(|d| {
            let mut m = Map::new();
            m.insert("path".to_owned(), json!(d.logical_path));
            m.insert("kind".to_owned(), json!(d.kind));
            m.insert("base_vis".to_owned(), json!(d.base_visibility));
            m.insert("head_vis".to_owned(), json!(d.head_visibility));
            m.insert("base_sig".to_owned(), json!(d.base_signature));
            m.insert("head_sig".to_owned(), json!(d.head_signature));
            m.insert("file".to_owned(), json!(d.head_file));
            m.insert("line".to_owned(), json!(d.head_line));
            if let Some(rc) = d.head_ref_count {
                m.insert("head_refs".to_owned(), json!(rc));
            }
            if !d.affected_files.is_empty() {
                m.insert("affected_files".to_owned(), json!(d.affected_files));
            }
            if d.affected_files_truncated {
                m.insert("affected_files_truncated".to_owned(), json!(true));
            }
            Value::Object(m)
        })
        .collect();
    let mut impl_changes: Vec<Value> = report
        .impl_changes
        .iter()
        .map(|ic| {
            let mut m = Map::new();
            m.insert("change".to_owned(), json!(ic.change));
            m.insert("crate".to_owned(), json!(ic.crate_name));
            m.insert("module".to_owned(), json!(ic.module_path));
            if let Some(ref tr) = ic.trait_name {
                m.insert("trait".to_owned(), json!(tr));
            }
            m.insert("self_type".to_owned(), json!(ic.self_type));
            m.insert("sig".to_owned(), json!(ic.signature));
            m.insert("file".to_owned(), json!(ic.file));
            m.insert("line".to_owned(), json!(ic.line));
            if ic.derived {
                m.insert("derived".to_owned(), json!(true));
            }
            Value::Object(m)
        })
        .collect();
    let mut rebound: Vec<Value> = report
        .rebound_calls
        .iter()
        .map(|rc| {
            json!({
                "file": rc.file,
                "line": rc.line,
                "col": rc.col,
                "ident": rc.ident,
                "text_unchanged": rc.text_unchanged,
                "base_target": rc.base_target,
                "head_target": rc.head_target,
                "reason": rc.reason,
            })
        })
        .collect();
    let mut ambiguous: Vec<Value> = report
        .ambiguous_mappings
        .iter()
        .map(|a| {
            json!({
                "path": a.logical_path,
                "kind": a.kind,
                "base_count": a.base_count,
                "head_count": a.head_count,
            })
        })
        .collect();

    let merged_incomplete = merge_incomplete(&report.incomplete, extra_incomplete);
    let any_item_truncated = report.removed_defs.iter().any(|r| r.callers_truncated)
        || report
            .signature_changed
            .iter()
            .any(|s| s.affected_files_truncated);
    let build = |rem: &[Value],
                 add: &[Value],
                 sig: &[Value],
                 imps: &[Value],
                 reb: &[Value],
                 amb: &[Value],
                 trunc: bool,
                 reason: Option<&str>|
     -> Value {
        let is_complete = !trunc
            && !any_item_truncated
            && merged_incomplete.is_empty()
            && base_fresh
            && head_fresh;
        let mut m = Map::new();
        m.insert("v".to_owned(), json!(1));
        m.insert("mode".to_owned(), json!("semantic_diff"));
        m.insert("base_snapshot".to_owned(), json!(report.base_snapshot));
        m.insert("head_snapshot".to_owned(), json!(report.head_snapshot));
        m.insert("base_fresh".to_owned(), json!(base_fresh));
        m.insert("head_fresh".to_owned(), json!(head_fresh));
        m.insert("removed_defs".to_owned(), Value::Array(rem.to_vec()));
        m.insert("added_defs".to_owned(), Value::Array(add.to_vec()));
        m.insert("signature_changed".to_owned(), Value::Array(sig.to_vec()));
        m.insert("impl_changes".to_owned(), Value::Array(imps.to_vec()));
        m.insert("rebound_calls".to_owned(), Value::Array(reb.to_vec()));
        if !amb.is_empty() {
            m.insert("ambiguous_mappings".to_owned(), Value::Array(amb.to_vec()));
        }
        m.insert("complete".to_owned(), json!(is_complete));
        m.insert("truncated".to_owned(), json!(trunc));
        if let Some(r) = reason {
            m.insert("truncation_reason".to_owned(), json!(r));
        }
        m.insert("incomplete".to_owned(), json!(merged_incomplete));
        if let Some(st) = stats {
            m.insert("stats".to_owned(), st.clone());
        }
        Value::Object(m)
    };

    let full = serde_json::to_string(&build(
        &removed,
        &added,
        &sig_changed,
        &impl_changes,
        &rebound,
        &ambiguous,
        report.truncated,
        report.truncation_reason.as_deref(),
    ))
    .unwrap_or_default();
    if max_bytes == 0 || full.len() <= max_bytes {
        return full;
    }

    let reason_out = report
        .truncation_reason
        .as_deref()
        .unwrap_or("output_max_bytes");
    // Trim lowest-priority sections first so rebound_calls & removed_defs stay visible longest.
    if let Some(s) = shrink_arr(&mut ambiguous, max_bytes, |a| {
        serde_json::to_string(&build(
            &removed,
            &added,
            &sig_changed,
            &impl_changes,
            &rebound,
            a,
            true,
            Some(reason_out),
        ))
        .unwrap_or_default()
    }) {
        return s;
    }
    if let Some(s) = shrink_arr(&mut added, max_bytes, |ad| {
        serde_json::to_string(&build(
            &removed,
            ad,
            &sig_changed,
            &impl_changes,
            &rebound,
            &ambiguous,
            true,
            Some(reason_out),
        ))
        .unwrap_or_default()
    }) {
        return s;
    }
    if let Some(s) = shrink_arr(&mut impl_changes, max_bytes, |ic| {
        serde_json::to_string(&build(
            &removed,
            &added,
            &sig_changed,
            ic,
            &rebound,
            &ambiguous,
            true,
            Some(reason_out),
        ))
        .unwrap_or_default()
    }) {
        return s;
    }
    if let Some(s) = shrink_arr(&mut sig_changed, max_bytes, |sc| {
        serde_json::to_string(&build(
            &removed,
            &added,
            sc,
            &impl_changes,
            &rebound,
            &ambiguous,
            true,
            Some(reason_out),
        ))
        .unwrap_or_default()
    }) {
        return s;
    }
    if let Some(s) = shrink_arr(&mut removed, max_bytes, |rm| {
        serde_json::to_string(&build(
            rm,
            &added,
            &sig_changed,
            &impl_changes,
            &rebound,
            &ambiguous,
            true,
            Some(reason_out),
        ))
        .unwrap_or_default()
    }) {
        return s;
    }
    if let Some(s) = shrink_arr(&mut rebound, max_bytes, |rb| {
        serde_json::to_string(&build(
            &removed,
            &added,
            &sig_changed,
            &impl_changes,
            rb,
            &ambiguous,
            true,
            Some(reason_out),
        ))
        .unwrap_or_default()
    }) {
        return s;
    }
    enforce_max_bytes(
        build(&[], &[], &[], &[], &[], &[], true, Some(reason_out)),
        max_bytes,
    )
}

#[cold]
pub fn print_semantic_diff_text(
    report: &SemanticDiffReport,
    base_fresh: bool,
    head_fresh: bool,
    extra_incomplete: &[String],
    elapsed_ms: f64,
) {
    println!(
        "Semantic diff ({} [fresh={}] -> {} [fresh={}]):",
        report.base_snapshot, base_fresh, report.head_snapshot, head_fresh
    );
    println!("  Removed definitions ({}):", report.removed_defs.len());
    for d in &report.removed_defs {
        let del = if d.file_deleted {
            " [file deleted]"
        } else if d.absent_from_head_index {
            " [absent from head index]"
        } else {
            ""
        };
        let refs_str = d
            .original_ref_count
            .map(|n| n.to_string())
            .unwrap_or_else(|| "unknown".to_owned());
        println!(
            "    - [{} {}] {}  {}:{}{}  (orig_refs={}{})",
            d.visibility,
            d.kind,
            d.logical_path,
            d.base_file,
            d.base_line,
            del,
            refs_str,
            if d.callers_truncated {
                ", truncated"
            } else {
                ""
            }
        );
        for c in d.original_callers.iter().take(5) {
            let fn_ctx = if c.enclosing_fn.is_empty() {
                String::new()
            } else {
                format!(" (in fn {})", c.enclosing_fn)
            };
            println!(
                "        orig ref: {}:{}:{} [{}]{}",
                c.file, c.line, c.col, c.context, fn_ctx
            );
        }
    }
    println!("  Added definitions ({}):", report.added_defs.len());
    for d in &report.added_defs {
        println!(
            "    + [{} {}] {}  {}:{}",
            d.visibility, d.kind, d.logical_path, d.head_file, d.head_line
        );
    }
    println!(
        "  Signature / visibility changes ({}):",
        report.signature_changed.len()
    );
    for d in &report.signature_changed {
        let refs_str = d
            .head_ref_count
            .map(|n| n.to_string())
            .unwrap_or_else(|| "unknown".to_owned());
        println!(
            "    ~ [{}] {}  {}:{}  (head_refs={})",
            d.kind, d.logical_path, d.head_file, d.head_line, refs_str
        );
        println!("        base ({}): {}", d.base_visibility, d.base_signature);
        println!("        head ({}): {}", d.head_visibility, d.head_signature);
    }
    println!("  Impl changes ({}):", report.impl_changes.len());
    for ic in &report.impl_changes {
        let sym = if ic.change == "added" { "+" } else { "-" };
        println!("    {sym} {}  {}:{}", ic.signature, ic.file, ic.line);
    }
    println!("  Rebound call sites ({}):", report.rebound_calls.len());
    for rc in &report.rebound_calls {
        println!(
            "    ! {}:{}:{} `{}` [{}]: {} -> {}",
            rc.file, rc.line, rc.col, rc.ident, rc.reason, rc.base_target, rc.head_target
        );
    }
    if !report.ambiguous_mappings.is_empty() {
        println!(
            "  Ambiguous logical mappings ({}):",
            report.ambiguous_mappings.len()
        );
        for a in &report.ambiguous_mappings {
            println!(
                "    ? [{}] {} (base={}, head={})",
                a.kind, a.logical_path, a.base_count, a.head_count
            );
        }
    }
    let merged_inc = merge_incomplete(&report.incomplete, extra_incomplete);
    if !merged_inc.is_empty() {
        println!("  Incomplete: {}", merged_inc.join(", "));
    }
    let msnap = mem::snapshot();
    let trunc_label = if report.truncated {
        match report.truncation_reason.as_deref() {
            Some(r) => format!(" (truncated: {r})"),
            None => " (truncated)".to_owned(),
        }
    } else {
        String::new()
    };
    eprintln!(
        "(semantic-diff{trunc_label} in {elapsed_ms:.2} ms | rss={:.2} MB, phys={:.2} MB)",
        msnap.rss_mb(),
        msnap.phys_mb()
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use rsym_resolve::Location;

    fn sample_def() -> ResolvedDef {
        ResolvedDef {
            crate_id: 0,
            local_def: 1,
            crate_name: "core_a".to_owned(),
            module_path: "crate".to_owned(),
            name: "leaf_compute".to_owned(),
            kind: "fn".to_owned(),
            visibility: "pub".to_owned(),
            signature: "pub fn leaf_compute(x: u32) -> u32".to_owned(),
            location: Location {
                file: "/ws/core_a/src/lib.rs".to_owned(),
                line: 10,
                col: 8,
                end_line: 12,
                end_col: 1,
                byte_start: 0,
                byte_len: 0,
            },
        }
    }

    fn sample_ctx(max_bytes: usize) -> AgentCtx<'static> {
        AgentCtx {
            snap: "1234abcd",
            fresh: true,
            ws_root: "/ws",
            max_bytes,
            stats: None,
            req_id: None,
            extra_incomplete: &[],
        }
    }

    #[test]
    fn impact_json_includes_full_ref_sites_and_complete_when_within_budget() {
        let report = ImpactReport {
            target: sample_def(),
            confidence: ResolutionConfidence::Exact,
            depth: 2,
            direct_callers: vec![ImpactCaller {
                id: Some("@1234abcd.1.2".to_owned()),
                path: "app_b::mid_layer".to_owned(),
                file: "app_b/src/lib.rs".to_owned(),
                line: 5,
                hop: 1,
                sites: 2,
            }],
            transitive_callers: Vec::new(),
            refs_files: vec![ImpactFileRefs {
                file: "app_b/src/lib.rs".to_owned(),
                count: 3,
            }],
            ref_sites: vec![ImpactFileSites {
                file: "app_b/src/lib.rs".to_owned(),
                lines: vec![1, 6, 19],
            }],
            impacted_tests: vec![ImpactedTest {
                name: "tests::test_leaf".to_owned(),
                file: "app_b/src/lib.rs".to_owned(),
                line: 18,
                kind: "test".to_owned(),
                hop: 1,
            }],
            truncated: false,
            truncation_reason: None,
            incomplete: Vec::new(),
        };

        let out = build_impact_agent_json(&sample_ctx(8192), &report);
        let v: Value = serde_json::from_str(&out).expect("valid JSON");
        assert_eq!(v["complete"], true);
        assert_eq!(v["truncated"], false);
        assert_eq!(v["ref_sites"], json!([["app_b/src/lib.rs", [1, 6, 19]]]));
        assert_eq!(v["refs_files"], json!([["app_b/src/lib.rs", 3]]));
    }

    #[test]
    fn impact_json_trims_large_ref_sites_partially_and_respects_tight_budgets() {
        let report = ImpactReport {
            target: sample_def(),
            confidence: ResolutionConfidence::Exact,
            depth: 2,
            direct_callers: vec![ImpactCaller {
                id: Some("@1234abcd.1.2".to_owned()),
                path: "app_b::mid_layer".to_owned(),
                file: "app_b/src/lib.rs".to_owned(),
                line: 5,
                hop: 1,
                sites: 1,
            }],
            transitive_callers: vec![ImpactCaller {
                id: Some("@1234abcd.1.3".to_owned()),
                path: "app_b::top_layer".to_owned(),
                file: "app_b/src/lib.rs".to_owned(),
                line: 12,
                hop: 2,
                sites: 1,
            }],
            refs_files: vec![
                ImpactFileRefs {
                    file: "app_b/src/alpha.rs".to_owned(),
                    count: 80,
                },
                ImpactFileRefs {
                    file: "app_b/src/beta.rs".to_owned(),
                    count: 40,
                },
            ],
            ref_sites: vec![
                ImpactFileSites {
                    file: "app_b/src/alpha.rs".to_owned(),
                    lines: (10..90).map(|n| n * 5).collect(),
                },
                ImpactFileSites {
                    file: "app_b/src/beta.rs".to_owned(),
                    lines: (10..50).map(|n| n * 5).collect(),
                },
            ],
            impacted_tests: vec![ImpactedTest {
                name: "tests::test_leaf".to_owned(),
                file: "app_b/src/lib.rs".to_owned(),
                line: 18,
                kind: "test".to_owned(),
                hop: 1,
            }],
            truncated: false,
            truncation_reason: None,
            incomplete: Vec::new(),
        };

        let full = build_impact_agent_json(&sample_ctx(0), &report);
        assert!(
            full.len() > 900,
            "fixture should be sizeable: {}",
            full.len()
        );

        // Medium budget keeps callers + tests intact and trims `ref_sites` cleanly (partial lines
        // preserved on the boundary file).
        let mid_budget = full.len() - 250;
        let out_mid = build_impact_agent_json(&sample_ctx(mid_budget), &report);
        assert!(
            out_mid.len() <= mid_budget,
            "exceeded {mid_budget}: {}",
            out_mid.len()
        );
        let vm: Value = serde_json::from_str(&out_mid).expect("valid JSON");
        assert_eq!(vm["truncated"], true);
        assert_eq!(vm["complete"], false);
        assert_eq!(vm["direct_callers"].as_array().unwrap().len(), 1);
        assert_eq!(vm["transitive_callers"].as_array().unwrap().len(), 1);
        assert_eq!(vm["impacted_tests"].as_array().unwrap().len(), 1);
        let rs = vm["ref_sites"].as_array().unwrap();
        assert!(!rs.is_empty(), "must retain partial ref_sites: {out_mid}");
        let kept_lines: usize = rs.iter().map(|e| e[1].as_array().unwrap().len()).sum();
        assert!(
            kept_lines > 0 && kept_lines < 120,
            "expected partial ref_sites line count, got {kept_lines}: {out_mid}"
        );

        // Tight and boundary budgets never exceed max_bytes and never emit complete=true when truncated.
        for budget in [24, 48, 220, 420, full.len() - 1] {
            let out = build_impact_agent_json(&sample_ctx(budget), &report);
            assert!(
                out.len() <= budget,
                "budget={budget} exceeded with {}B: {out}",
                out.len()
            );
            assert_eq!(out.lines().count(), 1);
            let v: Value = serde_json::from_str(&out).expect("valid single-line JSON");
            assert_eq!(v["truncated"], true);
            assert_ne!(
                v.get("complete"),
                Some(&json!(true)),
                "truncated payload must never claim complete=true: {out}"
            );
        }
    }

    #[test]
    fn impact_json_preserves_small_ref_sites_when_transitive_callers_overflow_budget() {
        let report = ImpactReport {
            target: sample_def(),
            confidence: ResolutionConfidence::Exact,
            depth: 2,
            direct_callers: vec![ImpactCaller {
                id: Some("@1234abcd.1.2".to_owned()),
                path: "app_b::mid_layer".to_owned(),
                file: "app_b/src/lib.rs".to_owned(),
                line: 5,
                hop: 1,
                sites: 1,
            }],
            transitive_callers: (0..20)
                .map(|i| ImpactCaller {
                    id: Some(format!("@1234abcd.1.{}", 10 + i)),
                    path: format!("app_b::deep_module::caller_handler_{i:02}"),
                    file: format!("app_b/src/handlers/h_{i:02}.rs"),
                    line: (i as u32) * 10 + 1,
                    hop: 2,
                    sites: 1,
                })
                .collect(),
            refs_files: vec![ImpactFileRefs {
                file: "app_b/src/lib.rs".to_owned(),
                count: 2,
            }],
            ref_sites: vec![ImpactFileSites {
                file: "app_b/src/lib.rs".to_owned(),
                lines: vec![6, 19],
            }],
            impacted_tests: vec![ImpactedTest {
                name: "tests::test_leaf".to_owned(),
                file: "app_b/src/lib.rs".to_owned(),
                line: 18,
                kind: "test".to_owned(),
                hop: 1,
            }],
            truncated: false,
            truncation_reason: None,
            incomplete: Vec::new(),
        };

        let full = build_impact_agent_json(&sample_ctx(0), &report);
        let budget = full.len() - 400;
        let out = build_impact_agent_json(&sample_ctx(budget), &report);
        assert!(out.len() <= budget);
        let v: Value = serde_json::from_str(&out).expect("valid JSON");
        assert_eq!(v["truncated"], true);
        assert_eq!(v["complete"], false);
        assert_eq!(
            v["ref_sites"],
            json!([["app_b/src/lib.rs", [6, 19]]]),
            "small ref_sites must be preserved when transitive_callers caused overflow: {out}"
        );
        assert!(v["transitive_callers"].as_array().unwrap().len() < 20);
    }

    #[test]
    fn parse_unified_diff_extracts_rs_hunks_deletions_and_non_rs_files() {
        let diff = "\
diff --git a/crates/a/src/lib.rs b/crates/a/src/lib.rs
index 1111111..2222222 100644
--- a/crates/a/src/lib.rs
+++ b/crates/a/src/lib.rs
@@ -10,2 +10,4 @@ pub fn alpha() {
+    let x = 1;
+    let y = 2;
@@ -42,3 +44,0 @@ pub fn beta() {
-    old_line();
diff --git a/crates/a/src/removed.rs b/crates/a/src/removed.rs
deleted file mode 100644
--- a/crates/a/src/removed.rs
+++ /dev/null
@@ -1,5 +0,0 @@
diff --git a/README.md b/README.md
--- a/README.md
+++ b/README.md
@@ -1 +1 @@
-old
+new
";
        let parsed = parse_unified_diff(diff);
        assert_eq!(
            parsed.rs_hunks.get("crates/a/src/lib.rs"),
            Some(&vec![(10, 13), (44, 44)])
        );
        assert_eq!(parsed.deleted_rs_files, vec!["crates/a/src/removed.rs"]);
        assert_eq!(parsed.non_rs_files, vec!["README.md"]);
    }
}
