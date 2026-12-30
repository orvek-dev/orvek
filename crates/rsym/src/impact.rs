//! `rsym impact` — semantic change-impact analysis built purely on existing `NavEngine` APIs
//! (`find_refs*`, `incoming_calls_report_*`, `outline_file`, `resolve_position_target`, and
//! `runnables_in_source` for `#[test]` / `#[bench]` detection).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io;
use std::path::Path;

use rsym_resolve::{
    GlobalDefId, IncomingCallsReport, NESTED_FN_LOCAL_DEF, NavEngine, OutlineNode, RefHit,
    ResolutionConfidence, ResolvedDef, RunnableItem, RunnableKind, is_synthetic_local_def,
    runnables_in_source,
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
pub fn compute_impact(
    engine: &NavEngine,
    spec: &TargetSpec,
    target_def: &ResolvedDef,
    confidence: ResolutionConfidence,
    depth: usize,
    eff_limit: usize,
) -> io::Result<ImpactReport> {
    let eff_depth = depth.min(MAX_IMPACT_DEPTH);
    let snap = engine.snapshot_id();
    let ws_root = engine.workspace_root();
    let mut incomplete_set: BTreeSet<String> = BTreeSet::new();
    let mut truncated = depth > MAX_IMPACT_DEPTH;

    // 1. Workspace references (`refs_files` + direct test-site detection).
    let refs_report = match spec {
        TargetSpec::Position { file, line, col } => {
            engine.find_refs_opts(file, *line, *col, 0, false)?
        }
        _ => {
            let gid = GlobalDefId {
                crate_id: target_def.crate_id,
                local_def: target_def.local_def,
            };
            engine.find_refs_for_def_opts(gid, 0, false)?
        }
    };
    if refs_report.truncated {
        truncated = true;
    }
    for r in &refs_report.incomplete {
        incomplete_set.insert(r.clone());
    }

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

    for h in &refs_report.hits {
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

    // 2. Multi-hop incoming caller traversal (`1..=eff_depth`).
    let mut direct_callers: Vec<ImpactCaller> = Vec::new();
    let mut transitive_callers: Vec<ImpactCaller> = Vec::new();
    let mut visited: BTreeSet<(u16, u32)> = BTreeSet::new();
    if !is_synthetic_local_def(target_def.local_def) {
        visited.insert((target_def.crate_id, target_def.local_def));
    }

    let per_hop_limit = if eff_limit == 0 {
        0
    } else {
        eff_limit.saturating_mul(2).max(40)
    };

    let mut frontier: Vec<ResolvedDef> = Vec::new();

    if eff_depth >= 1 {
        let hop1_report: IncomingCallsReport = if target_def.local_def == NESTED_FN_LOCAL_DEF {
            match spec {
                TargetSpec::Position { file, line, col } => engine
                    .incoming_calls_report_for_nested_at_position(
                        file,
                        *line,
                        *col,
                        target_def,
                        per_hop_limit,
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
            engine.incoming_calls_report_for_def_with_overlay(gid, None, per_hop_limit)?
        };
        if hop1_report.truncated {
            truncated = true;
        }
        for r in hop1_report.incomplete {
            incomplete_set.insert(r);
        }

        for c in hop1_report.calls {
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
        if target_def.kind != "fn" && eff_depth >= 2 && !refs_report.hits.is_empty() {
            let mut outline_cache: BTreeMap<String, Option<Vec<OutlineNode>>> = BTreeMap::new();
            let mut resolved_seeds = 0usize;
            for h in &refs_report.hits {
                if h.enclosing_fn.is_empty() {
                    continue;
                }
                if resolved_seeds >= MAX_NON_FN_SEEDS {
                    truncated = true;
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
        if frontier.is_empty() {
            break;
        }
        let mut next_frontier: Vec<ResolvedDef> = Vec::new();
        for caller_def in frontier {
            if expansions >= MAX_BFS_EXPANSIONS {
                truncated = true;
                break;
            }
            expansions += 1;
            let gid = GlobalDefId {
                crate_id: caller_def.crate_id,
                local_def: caller_def.local_def,
            };
            let rep =
                engine.incoming_calls_report_for_def_with_overlay(gid, None, per_hop_limit)?;
            if rep.truncated {
                truncated = true;
            }
            for r in rep.incomplete {
                incomplete_set.insert(r);
            }
            for c in rep.calls {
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
        if direct_callers.len() > eff_limit {
            direct_callers.truncate(eff_limit);
            truncated = true;
        }
        if transitive_callers.len() > eff_limit {
            transitive_callers.truncate(eff_limit);
            truncated = true;
        }
        if refs_files.len() > eff_limit {
            refs_files.truncate(eff_limit);
            truncated = true;
        }
        if ref_sites.len() > eff_limit {
            ref_sites.truncate(eff_limit);
            truncated = true;
        }
        if impacted_tests.len() > eff_limit {
            impacted_tests.truncate(eff_limit);
            truncated = true;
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
    eprintln!(
        "(impact{} in {elapsed_ms:.2} ms | rss={:.2} MB, phys={:.2} MB)",
        if report.truncated { " (truncated)" } else { "" },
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
}
