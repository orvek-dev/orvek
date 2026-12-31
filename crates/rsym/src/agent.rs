//! AI-Agent-first CLI query contract:
//! - 4 addressing modes (`@<snap8>.<crate_id>.<def_id>`, `<file>:<line>:<col>`, qualified path, bare exact name)
//! - Compact single-line JSON (`--format agent`) with strict `--max-bytes` valid-JSON budgeting
//! - 4-dimensional honesty metadata (`resolution`, `fresh`, `truncated`, `incomplete`)
//! - Strict exit codes (`0` ok, `2` usage, `3` ambiguous/unresolved, `4` stale snapshot/handle, `5` lock error, `6` runtime/IO error)

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use rsym_resolve::{
    GlobalDefId, HoverInfo, ImplFilter, ImplInfo, IncomingCall, NavEngine, OutgoingCall,
    OutlineNode, RefHit, RefsReport, ResolutionConfidence, ResolvedDef, SymbolHit,
    is_synthetic_local_def,
};
use serde_json::{Map, Value, json};

pub const EXIT_OK: u8 = 0;
pub const EXIT_USAGE: u8 = 2;
pub const EXIT_AMBIGUOUS_OR_UNRESOLVED: u8 = 3;
pub const EXIT_STALE_SNAPSHOT: u8 = 4;
pub const EXIT_LOCK_ERROR: u8 = 5;
pub const EXIT_IO_ERROR: u8 = 6;
/// Minimum valid `--max-bytes` budget (`{"v":1,"truncated":true}` is 24 bytes).
pub const MIN_AGENT_MAX_BYTES: usize = 24;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputFormat {
    Text,
    Json,
    Agent,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FreshMode {
    Auto,
    Check,
    Allow,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TargetSpec {
    /// Snapshot-bound handle: `@<snap8>.<crate_id>.<def_id>`
    Handle { snap: String, id: GlobalDefId },
    /// Exact source position: `<file>:<line>:<col>` (1-based line, 1-based UTF-8 byte col)
    Position { file: PathBuf, line: u32, col: u32 },
    /// Qualified path (`a::b::c`, `NavEngine::goto_def`)
    Qualified(String),
    /// Exact bare symbol name (`NavEngine`)
    Bare(String),
}

pub fn confidence_label(c: ResolutionConfidence) -> &'static str {
    match c {
        ResolutionConfidence::Exact => "exact",
        ResolutionConfidence::Inferred => "inferred",
        ResolutionConfidence::Ambiguous => "ambiguous",
        ResolutionConfidence::Fallback => "fallback",
    }
}

pub enum ResolvedTarget {
    Unique {
        def: ResolvedDef,
        resolution: &'static str, // "unique" or "heuristic"
        confidence: ResolutionConfidence,
    },
    Ambiguous {
        candidates: Vec<ResolvedDef>,
    },
    Unresolved {
        reason: String,
        confidence: Option<ResolutionConfidence>,
        candidates: Vec<ResolvedDef>,
        incomplete: Vec<String>,
    },
    StaleHandle {
        expected: String,
        actual: String,
    },
}

/// Parse one of the 4 addressing modes cleanly (distinguishing `a::b` from `file.rs:10:5` and `@snap.1.2`).
pub fn parse_target_spec(raw: &str) -> Result<TargetSpec, String> {
    let s = raw.trim();
    if s.is_empty() {
        return Err("empty target specification".to_owned());
    }
    if let Some(rest) = s.strip_prefix('@') {
        let mut parts = rest.split('.');
        let (Some(snap), Some(cid_s), Some(did_s), None) =
            (parts.next(), parts.next(), parts.next(), parts.next())
        else {
            return Err(format!(
                "invalid handle `{s}` (expected @<snap8>.<crate_id>.<def_id>)"
            ));
        };
        if snap.len() != 8 || !snap.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(format!(
                "invalid snapshot prefix in handle `{s}` (expected 8 hex chars)"
            ));
        }
        let crate_id: u16 = cid_s
            .parse()
            .map_err(|_| format!("invalid crate_id `{cid_s}` in handle `{s}`"))?;
        let local_def: u32 = did_s
            .parse()
            .map_err(|_| format!("invalid def_id `{did_s}` in handle `{s}`"))?;
        return Ok(TargetSpec::Handle {
            snap: snap.to_ascii_lowercase(),
            id: GlobalDefId {
                crate_id,
                local_def,
            },
        });
    }

    // Check `<file>:<line>:<col>` from the right (numeric line & col, non-empty file not ending in ':').
    let mut parts = s.rsplitn(3, ':');
    if let (Some(col_s), Some(line_s), Some(file_s)) = (parts.next(), parts.next(), parts.next())
        && !file_s.is_empty()
        && !file_s.ends_with(':')
        && let (Ok(line), Ok(col)) = (line_s.parse::<u32>(), col_s.parse::<u32>())
        && line >= 1
        && col >= 1
    {
        return Ok(TargetSpec::Position {
            file: PathBuf::from(file_s),
            line,
            col,
        });
    }

    if s.contains("::") {
        Ok(TargetSpec::Qualified(s.to_owned()))
    } else {
        Ok(TargetSpec::Bare(s.to_owned()))
    }
}

/// Return `true` when `abs_path` lies inside `ws_root`.
pub fn is_workspace_path(ws_root: &str, abs_path: &str) -> bool {
    if ws_root.is_empty() {
        return false;
    }
    let root = Path::new(ws_root);
    let p = Path::new(abs_path);
    if p.strip_prefix(root).is_ok() {
        return true;
    }
    if let (Ok(cr), Ok(cp)) = (
        std::fs::canonicalize(root).map(rsym_store::strip_windows_verbatim),
        std::fs::canonicalize(p).map(rsym_store::strip_windows_verbatim),
    ) {
        return cp.strip_prefix(&cr).is_ok();
    }
    false
}

/// Format a workspace-relative path using `/` separators (falling back to original string for
/// external/sysroot files).
pub fn rel_path(ws_root: &str, abs_path: &str) -> String {
    fn format_rel(p: &Path) -> String {
        #[cfg(windows)]
        {
            p.to_string_lossy().replace('\\', "/")
        }
        #[cfg(not(windows))]
        {
            p.to_string_lossy().into_owned()
        }
    }
    if ws_root.is_empty() {
        return abs_path.to_owned();
    }
    let root = Path::new(ws_root);
    let p = Path::new(abs_path);
    if let Ok(stripped) = p.strip_prefix(root) {
        return format_rel(stripped);
    }
    if let (Ok(cr), Ok(cp)) = (
        std::fs::canonicalize(root).map(rsym_store::strip_windows_verbatim),
        std::fs::canonicalize(p).map(rsym_store::strip_windows_verbatim),
    ) && let Ok(stripped) = cp.strip_prefix(&cr)
    {
        return format_rel(stripped);
    }
    abs_path.to_owned()
}

pub fn make_handle(snap: &str, crate_id: u16, local_def: u32) -> String {
    format!("@{snap}.{crate_id}.{local_def}")
}

pub fn def_full_path(def: &ResolvedDef) -> String {
    if def.module_path == "crate" || def.module_path.is_empty() {
        format!("{}::{}", def.crate_name, def.name)
    } else if let Some(rest) = def.module_path.strip_prefix("crate::") {
        format!("{}::{rest}::{}", def.crate_name, def.name)
    } else if def.module_path == "local" {
        def.name.clone()
    } else {
        format!("{}::{}::{}", def.crate_name, def.module_path, def.name)
    }
}

/// Resolve any of the 4 addressing modes into `ResolvedTarget` (zero silent disambiguation!).
pub fn resolve_target(
    engine: &NavEngine,
    spec: &TargetSpec,
) -> Result<ResolvedTarget, std::io::Error> {
    let snap = engine.snapshot_id();
    match spec {
        TargetSpec::Handle {
            snap: want_snap,
            id,
        } => {
            if want_snap != &snap {
                return Ok(ResolvedTarget::StaleHandle {
                    expected: want_snap.clone(),
                    actual: snap,
                });
            }
            match engine.resolve_def_by_id(*id) {
                Some(def) => Ok(ResolvedTarget::Unique {
                    def,
                    resolution: "unique",
                    confidence: ResolutionConfidence::Exact,
                }),
                None => Ok(ResolvedTarget::Unresolved {
                    reason: format!(
                        "handle @{want_snap}.{}.{} not found in snapshot",
                        id.crate_id, id.local_def
                    ),
                    confidence: None,
                    candidates: Vec::new(),
                    incomplete: Vec::new(),
                }),
            }
        }
        TargetSpec::Position { file, line, col } => {
            let res = engine.resolve_position_target(file, *line, *col)?;
            if let Some(def) = res.target {
                return Ok(ResolvedTarget::Unique {
                    def,
                    resolution: "unique",
                    confidence: res.confidence.unwrap_or(ResolutionConfidence::Exact),
                });
            }
            if res.confidence == Some(ResolutionConfidence::Ambiguous) {
                return Ok(ResolvedTarget::Ambiguous {
                    candidates: res.candidates,
                });
            }
            let reason = if res.confidence == Some(ResolutionConfidence::Fallback) {
                format!(
                    "target at {}:{}:{} resolved only via name fallback",
                    file.display(),
                    line,
                    col
                )
            } else {
                format!(
                    "no definition resolved at {}:{}:{}",
                    file.display(),
                    line,
                    col
                )
            };
            Ok(ResolvedTarget::Unresolved {
                reason,
                confidence: res.confidence,
                candidates: res.candidates,
                incomplete: res.incomplete,
            })
        }
        TargetSpec::Qualified(q) | TargetSpec::Bare(q) => {
            let defs = engine.resolve_symbol_target(q);
            match defs.len() {
                0 => Ok(ResolvedTarget::Unresolved {
                    reason: format!("symbol `{q}` not found"),
                    confidence: None,
                    candidates: Vec::new(),
                    incomplete: Vec::new(),
                }),
                1 => Ok(ResolvedTarget::Unique {
                    def: defs.into_iter().next().unwrap(),
                    resolution: "unique",
                    confidence: ResolutionConfidence::Exact,
                }),
                _ => Ok(ResolvedTarget::Ambiguous { candidates: defs }),
            }
        }
    }
}

/// Partition & sort `impls` so workspace impls always appear first.
///
/// In `--format agent` without `--all-crates`, when the target is a workspace symbol (or
/// `--for-trait` finds workspace impls), external/sysroot impls are omitted to avoid flooding
/// the agent budget with `~/.cargo/registry` noise, and their count is returned honestly as
/// `ext_omitted`. When querying an external/sysroot type with zero workspace impls (e.g.
/// `String`), external impls are retained automatically.
pub fn filter_and_sort_impls(
    impls: Vec<ImplInfo>,
    ws_root: &str,
    target: Option<&ResolvedDef>,
    filter: ImplFilter,
    format: OutputFormat,
    all_crates: bool,
) -> (Vec<ImplInfo>, usize) {
    let mut ws = Vec::new();
    let mut ext = Vec::new();
    for imp in impls {
        if is_workspace_path(ws_root, &imp.location.file) {
            ws.push(imp);
        } else {
            ext.push(imp);
        }
    }
    if format == OutputFormat::Agent && !all_crates {
        let target_in_ws = target.is_some_and(|t| is_workspace_path(ws_root, &t.location.file));
        let keep_ws_only = target_in_ws || (!ws.is_empty() && filter == ImplFilter::ForTrait);
        if keep_ws_only {
            let ext_omitted = ext.len();
            return (ws, ext_omitted);
        }
    }
    ws.extend(ext);
    (ws, 0)
}

fn sig_already_has_vis(sig: &str, vis: &str) -> bool {
    if vis.is_empty() || vis == "private" {
        return true;
    }
    // Check either the full signature or the item declaration line after an optional `impl ...` header.
    let decl_line = sig.lines().last().unwrap_or(sig).trim_start();
    if vis == "pub" {
        decl_line.starts_with("pub ") || decl_line.starts_with("pub(")
    } else {
        decl_line.starts_with(vis)
    }
}

fn def_base_map(def: &ResolvedDef, snap: &str, ws_root: &str) -> Map<String, Value> {
    let mut m = Map::new();
    if def.kind != "local" && !is_synthetic_local_def(def.local_def) {
        m.insert(
            "id".to_owned(),
            json!(make_handle(snap, def.crate_id, def.local_def)),
        );
    }
    m.insert("path".to_owned(), json!(def_full_path(def)));
    m.insert("kind".to_owned(), json!(def.kind));
    m.insert(
        "file".to_owned(),
        json!(rel_path(ws_root, &def.location.file)),
    );
    m.insert("line".to_owned(), json!(def.location.line));
    m
}

/// Compact target anchor for relational queries (`refs`, `impls`, `calls`, `impact`) —
/// omits verbose signature/visibility/col/end_line already available via `rsym def`.
pub fn target_ref_json(def: &ResolvedDef, snap: &str, ws_root: &str) -> Value {
    Value::Object(def_base_map(def, snap, ws_root))
}

pub fn def_summary_json(def: &ResolvedDef, snap: &str, ws_root: &str) -> Value {
    let mut m = def_base_map(def, snap, ws_root);
    if !sig_already_has_vis(&def.signature, &def.visibility) {
        m.insert("vis".to_owned(), json!(def.visibility));
    }
    if def.location.end_line > def.location.line {
        m.insert("end_line".to_owned(), json!(def.location.end_line));
    }
    if !def.signature.is_empty() {
        m.insert("sig".to_owned(), json!(def.signature));
    }
    Value::Object(m)
}

pub fn candidate_json(def: &ResolvedDef, snap: &str, ws_root: &str) -> Value {
    target_ref_json(def, snap, ws_root)
}

pub fn merge_incomplete(base: &[String], extra: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(base.len() + extra.len());
    for item in base.iter().chain(extra.iter()) {
        if !item.is_empty() && !out.iter().any(|existing| existing == item) {
            out.push(item.clone());
        }
    }
    out
}

fn revoke_audit_verdict_in_obj(m: &mut Map<String, Value>, extra_blockers: &[&str]) {
    if !m.contains_key("safe_to_assume_unused") {
        return;
    }
    m.insert("safe_to_assume_unused".to_owned(), json!(false));
    let blockers = m
        .entry("audit_blockers".to_owned())
        .or_insert_with(|| Value::Array(Vec::new()));
    if let Value::Array(arr) = blockers {
        for &b in extra_blockers {
            if !arr.iter().any(|v| v.as_str() == Some(b)) {
                arr.push(Value::String(b.to_owned()));
            }
        }
    }
}

pub fn mark_agent_json_missing_shard(json_str: String, max_bytes: usize) -> String {
    let Ok(mut val) = serde_json::from_str::<Value>(&json_str) else {
        return json_str;
    };
    if let Value::Object(ref mut m) = val {
        m.insert("fresh".to_owned(), json!(false));
        if m.contains_key("complete") {
            m.insert("complete".to_owned(), json!(false));
        }
        let arr = m
            .entry("incomplete".to_owned())
            .or_insert_with(|| Value::Array(Vec::new()));
        if let Value::Array(items) = arr
            && !items.iter().any(|v| v.as_str() == Some("missing_shard"))
        {
            items.push(Value::String("missing_shard".to_owned()));
        }
        revoke_audit_verdict_in_obj(m, &["stale_index", "incomplete:missing_shard"]);
    }
    enforce_max_bytes(val, max_bytes)
}

pub fn build_ambiguous_json(
    snap: &str,
    fresh: bool,
    ws_root: &str,
    candidates: &[ResolvedDef],
    incomplete: &[String],
    max_bytes: usize,
) -> String {
    let items: Vec<Value> = candidates
        .iter()
        .take(20)
        .map(|d| candidate_json(d, snap, ws_root))
        .collect();
    let truncated = candidates.len() > items.len();
    let incomplete_val = json!(incomplete);
    fit_array_budget(
        &|arr, trunc| {
            json!({
                "v": 1,
                "snapshot": snap,
                "resolution": "ambiguous",
                "confidence": "ambiguous",
                "fresh": fresh,
                "candidates": arr,
                "truncated": trunc,
                "incomplete": incomplete_val.clone(),
            })
        },
        &items,
        truncated,
        max_bytes,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn build_unresolved_detail_json(
    snap: &str,
    fresh: bool,
    ws_root: &str,
    reason: &str,
    confidence: Option<ResolutionConfidence>,
    candidates: &[ResolvedDef],
    incomplete: &[String],
    max_bytes: usize,
) -> String {
    let items: Vec<Value> = candidates
        .iter()
        .take(20)
        .map(|d| candidate_json(d, snap, ws_root))
        .collect();
    let truncated = candidates.len() > items.len();
    let conf_str = confidence.map(confidence_label);
    let incomplete_val = json!(incomplete);
    if items.is_empty() {
        let mut m = Map::new();
        m.insert("v".to_owned(), json!(1));
        m.insert("snapshot".to_owned(), json!(snap));
        m.insert("resolution".to_owned(), json!("unresolved"));
        if let Some(conf) = conf_str {
            m.insert("confidence".to_owned(), json!(conf));
        }
        m.insert("fresh".to_owned(), json!(fresh));
        m.insert("error".to_owned(), json!(reason));
        m.insert("truncated".to_owned(), json!(false));
        m.insert("incomplete".to_owned(), incomplete_val);
        return enforce_max_bytes(Value::Object(m), max_bytes);
    }
    fit_array_budget(
        &|arr, trunc| {
            let mut m = Map::new();
            m.insert("v".to_owned(), json!(1));
            m.insert("snapshot".to_owned(), json!(snap));
            m.insert("resolution".to_owned(), json!("unresolved"));
            if let Some(conf) = conf_str {
                m.insert("confidence".to_owned(), json!(conf));
            }
            m.insert("fresh".to_owned(), json!(fresh));
            m.insert("error".to_owned(), json!(reason));
            m.insert("candidates".to_owned(), Value::Array(arr.to_vec()));
            m.insert("truncated".to_owned(), json!(trunc));
            m.insert("incomplete".to_owned(), incomplete_val.clone());
            Value::Object(m)
        },
        &items,
        truncated,
        max_bytes,
    )
}

pub fn build_unresolved_json(
    snap: &str,
    fresh: bool,
    reason: &str,
    incomplete: &[String],
    max_bytes: usize,
) -> String {
    build_unresolved_detail_json(snap, fresh, "", reason, None, &[], incomplete, max_bytes)
}

pub fn build_stale_json_with_reason(
    expected: &str,
    actual: &str,
    reason: &str,
    reason_code: &str,
    max_bytes: usize,
) -> String {
    enforce_max_bytes(
        json!({
            "v": 1,
            "snapshot": actual,
            "expected_snapshot": expected,
            "resolution": "unresolved",
            "fresh": false,
            "reason": reason_code,
            "error": reason,
            "exit_code": EXIT_STALE_SNAPSHOT,
            "truncated": false,
            "incomplete": [reason_code],
        }),
        max_bytes,
    )
}

pub fn build_stale_json(expected: &str, actual: &str, reason: &str, max_bytes: usize) -> String {
    build_stale_json_with_reason(expected, actual, reason, "stale_source", max_bytes)
}

pub fn build_error_agent_json(msg: &str, exit_code: u8, max_bytes: usize) -> String {
    enforce_max_bytes(
        json!({
            "v": 1,
            "error": msg,
            "exit_code": exit_code,
        }),
        max_bytes,
    )
}

pub struct AgentCtx<'a> {
    pub snap: &'a str,
    pub fresh: bool,
    pub ws_root: &'a str,
    pub max_bytes: usize,
    pub stats: Option<Value>,
    pub req_id: Option<Value>,
    pub extra_incomplete: &'a [String],
}

pub fn attach_req_id(json_str: String, req_id: Option<&Value>, max_bytes: usize) -> String {
    let Some(id) = req_id else {
        return json_str;
    };
    let Ok(mut val) = serde_json::from_str::<Value>(&json_str) else {
        return json_str;
    };
    if let Value::Object(ref mut m) = val {
        m.insert("id".to_owned(), id.clone());
    }
    enforce_max_bytes(val, max_bytes)
}

/// Mark a batch response whose execution triggered a mid-stream index repair / snapshot
/// generation transition so multi-step agents never silently mix handles across generations.
pub fn attach_snapshot_changed(json_str: String, prev_snapshot: &str, max_bytes: usize) -> String {
    let Ok(mut val) = serde_json::from_str::<Value>(&json_str) else {
        return json_str;
    };
    if let Value::Object(ref mut m) = val {
        m.insert("snapshot_changed".to_owned(), json!(true));
        m.insert("prev_snapshot".to_owned(), json!(prev_snapshot));
    }
    enforce_max_bytes(val, max_bytes)
}

pub fn insert_req_id(m: &mut Map<String, Value>, req_id: &Option<Value>) {
    if let Some(id) = req_id {
        m.insert("id".to_owned(), id.clone());
    }
}

pub fn build_def_agent_json(
    ctx: &AgentCtx<'_>,
    resolution: &str,
    info: &HoverInfo,
    include_docs: bool,
) -> String {
    let mut target = def_summary_json(&info.def, ctx.snap, ctx.ws_root);
    if let Some(obj) = target.as_object_mut() {
        if let Some(ref c) = info.container {
            // Avoid duplicating `impl Foo` when `sig` already starts with `impl Foo\n...`.
            let already_in_sig = info
                .def
                .signature
                .strip_prefix(c.as_str())
                .is_some_and(|rest| rest.is_empty() || rest.starts_with('\n'));
            if !already_in_sig {
                obj.insert("container".to_owned(), Value::String(c.clone()));
            }
        }
        if let Some(ref inst) = info.instantiated_type {
            obj.insert("instantiated".to_owned(), Value::String(inst.clone()));
        }
        if include_docs && let Some(ref doc) = info.doc {
            obj.insert("docs".to_owned(), Value::String(doc.clone()));
        }
    }

    let mut root = Map::new();
    root.insert("v".to_owned(), json!(1));
    insert_req_id(&mut root, &ctx.req_id);
    root.insert("snapshot".to_owned(), json!(ctx.snap));
    root.insert("resolution".to_owned(), json!(resolution));
    root.insert("fresh".to_owned(), json!(ctx.fresh));
    root.insert("target".to_owned(), target);
    root.insert("truncated".to_owned(), json!(false));
    root.insert("incomplete".to_owned(), json!(ctx.extra_incomplete));
    if let Some(ref st) = ctx.stats {
        root.insert("stats".to_owned(), st.clone());
    }

    enforce_max_bytes(Value::Object(root), ctx.max_bytes)
}

pub fn filter_refs_report_in_place(
    report: &mut RefsReport,
    kind_filter: Option<&str>,
    eff_limit: usize,
) {
    let Some(kf) = kind_filter else {
        return;
    };
    let mut file_cache: BTreeMap<String, Option<(String, rsym_store::LineIndex)>> = BTreeMap::new();
    let ident_len = report.target.as_ref().map_or(0, |t| t.name.len());
    report
        .hits
        .retain(|h| matches_ref_kind(h, ident_len, kf, &mut file_cache));
    if eff_limit > 0 && report.hits.len() > eff_limit {
        report.hits.truncate(eff_limit);
        report.truncated = true;
    }
}

fn matches_ref_kind(
    hit: &RefHit,
    ident_len: usize,
    filter: &str,
    file_cache: &mut BTreeMap<String, Option<(String, rsym_store::LineIndex)>>,
) -> bool {
    let ctx = hit.context.as_str();
    match filter {
        "call" => match ctx {
            "method_call" | "call" | "macro" => true,
            "path" => {
                if ident_len == 0 {
                    return false;
                }
                let entry = file_cache.entry(hit.file.clone()).or_insert_with(|| {
                    let src = std::fs::read_to_string(&hit.file).ok()?;
                    let idx = rsym_store::LineIndex::new(&src);
                    Some((src, idx))
                });
                if let Some((src, idx)) = entry {
                    let off_opt = if hit.byte_len > 0 {
                        Some(hit.byte_start)
                    } else {
                        idx.offset(hit.line, hit.col)
                    };
                    if let Some(off) = off_opt {
                        let len = if hit.byte_len > 0 {
                            hit.byte_len as usize
                        } else {
                            ident_len
                        };
                        return rsym_resolve::is_path_invoked_as_call(src, off as usize, len);
                    }
                }
                false
            }
            _ => false,
        },
        "type" => matches!(ctx, "type"),
        "import" => matches!(ctx, "import"),
        "read" => matches!(ctx, "local_read" | "field" | "path" | "method_call"),
        "write" => matches!(ctx, "local_write"),
        other => ctx == other,
    }
}

pub fn compute_refs_audit_blockers(
    resolution: &str,
    fresh: bool,
    truncated: bool,
    kind_filtered: bool,
    hits_len: usize,
    incomplete: &[String],
    evidence: Option<&rsym_resolve::SearchEvidence>,
) -> Vec<String> {
    let mut blockers = Vec::new();
    if resolution != "unique" {
        blockers.push("target_not_unique".to_owned());
    }
    if !fresh {
        blockers.push("stale_index".to_owned());
    }
    if truncated {
        blockers.push("truncated".to_owned());
    }
    if kind_filtered {
        blockers.push("kind_filtered".to_owned());
    }
    if hits_len > 0 || evidence.is_some_and(|ev| ev.verified_hits > 0) {
        blockers.push("has_verified_hits".to_owned());
    }
    if let Some(ev) = evidence {
        if ev.unresolved_sites > 0 {
            blockers.push("unresolved_sites".to_owned());
        }
        if ev.skipped_candidates > 0 {
            blockers.push("skipped_candidates".to_owned());
        }
        for b in &ev.audit_blockers {
            if !blockers.iter().any(|existing| existing == b) {
                blockers.push(b.clone());
            }
        }
    } else {
        blockers.push("no_coverage_evidence".to_owned());
    }
    for inc in incomplete {
        blockers.push(format!("incomplete:{inc}"));
    }
    blockers
}

#[cfg(test)]
pub fn build_refs_agent_json(
    ctx: &AgentCtx<'_>,
    resolution: &str,
    report: &RefsReport,
    hits: &[RefHit],
) -> String {
    build_refs_agent_json_opts(ctx, resolution, report, hits, false, false)
}

pub fn build_refs_agent_json_opts(
    ctx: &AgentCtx<'_>,
    resolution: &str,
    report: &RefsReport,
    hits: &[RefHit],
    kind_filtered: bool,
    explain: bool,
) -> String {
    // Group hits by workspace-relative file path for minimal token footprint:
    // [["crates/foo/src/lib.rs", [[line, col, kind] | [line, col, kind, enclosing_fn]]]]
    let mut by_file: BTreeMap<String, Vec<Value>> = BTreeMap::new();
    for h in hits {
        let rf = rel_path(ctx.ws_root, &h.file);
        let entry = if h.enclosing_fn.is_empty() {
            json!([h.line, h.col, h.context])
        } else {
            json!([h.line, h.col, h.context, h.enclosing_fn])
        };
        by_file.entry(rf).or_default().push(entry);
    }
    let truncated = report.truncated;
    let target_val = report
        .target
        .as_ref()
        .map(|t| target_ref_json(t, ctx.snap, ctx.ws_root))
        .unwrap_or(Value::Null);
    let confidence_str = report.confidence.map(confidence_label);
    let candidates_val: Option<Vec<Value>> =
        if report.target.is_none() && !report.candidates.is_empty() {
            Some(
                report
                    .candidates
                    .iter()
                    .take(20)
                    .map(|d| candidate_json(d, ctx.snap, ctx.ws_root))
                    .collect(),
            )
        } else {
            None
        };
    let incomplete = merge_incomplete(&report.incomplete, ctx.extra_incomplete);
    let explain_unverified_sites: Vec<Value> = if explain {
        report
            .evidence
            .as_ref()
            .map(|ev| {
                ev.unverified_sites
                    .iter()
                    .map(|s| {
                        let mut obj = Map::new();
                        obj.insert("file".to_owned(), json!(rel_path(ctx.ws_root, &s.file)));
                        if s.line > 0 {
                            obj.insert("line".to_owned(), json!(s.line));
                        }
                        if s.col > 0 {
                            obj.insert("col".to_owned(), json!(s.col));
                        }
                        if !s.enclosing_fn.is_empty() {
                            obj.insert("fn".to_owned(), json!(s.enclosing_fn));
                        }
                        obj.insert("reason".to_owned(), json!(s.reason));
                        Value::Object(obj)
                    })
                    .collect()
            })
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    let public_visibility = report
        .target
        .as_ref()
        .is_some_and(|t| t.visibility == "pub");

    let build_with_sites =
        |arr: &[Value], trunc: bool, sites: &[Value], sites_trunc: bool| -> Value {
            let is_complete = resolution == "unique" && !trunc && incomplete.is_empty();
            let mut m = Map::new();
            m.insert("v".to_owned(), json!(1));
            insert_req_id(&mut m, &ctx.req_id);
            m.insert("snapshot".to_owned(), json!(ctx.snap));
            m.insert("resolution".to_owned(), json!(resolution));
            if let Some(conf) = confidence_str {
                m.insert("confidence".to_owned(), json!(conf));
            }
            m.insert("fresh".to_owned(), json!(ctx.fresh));
            m.insert("scope".to_owned(), json!("workspace"));
            m.insert("target".to_owned(), target_val.clone());
            if let Some(ref cands) = candidates_val {
                m.insert("candidates".to_owned(), Value::Array(cands.clone()));
            }
            m.insert("files".to_owned(), Value::Array(arr.to_vec()));
            m.insert("complete".to_owned(), json!(is_complete));
            m.insert("truncated".to_owned(), json!(trunc));
            m.insert("incomplete".to_owned(), json!(incomplete));
            if explain {
                if let Some(ref ev) = report.evidence {
                    m.insert(
                        "coverage".to_owned(),
                        json!({
                            "postings": ev.postings_seen,
                            "context_candidates": ev.context_candidates,
                            "reachable": ev.reachable_candidates,
                            "checked": ev.bodies_checked,
                            "verified": ev.verified_hits,
                            "rejected": ev.rejected_mismatches,
                            "unverified": ev.unresolved_sites,
                            "skipped": ev.skipped_candidates,
                        }),
                    );
                    if !sites.is_empty() {
                        m.insert("unverified_sites".to_owned(), Value::Array(sites.to_vec()));
                    }
                    if ev.unverified_sites_truncated || sites_trunc {
                        m.insert("unverified_sites_truncated".to_owned(), json!(true));
                    }
                }
                let blockers = compute_refs_audit_blockers(
                    resolution,
                    ctx.fresh,
                    trunc,
                    kind_filtered,
                    hits.len(),
                    &incomplete,
                    report.evidence.as_ref(),
                );
                m.insert(
                    "safe_to_assume_unused".to_owned(),
                    json!(blockers.is_empty()),
                );
                if !blockers.is_empty() {
                    m.insert("audit_blockers".to_owned(), json!(blockers));
                }
                if public_visibility {
                    m.insert("public_visibility".to_owned(), json!(true));
                }
            }
            if let Some(ref st) = ctx.stats {
                m.insert("stats".to_owned(), st.clone());
            }
            Value::Object(m)
        };

    // Budget `unverified_sites` separately first so large sample arrays never blow `--max-bytes`
    // and wipe out `id`, `target`, `coverage`, `safe_to_assume_unused`, and `audit_blockers`.
    let mut kept_sites = explain_unverified_sites;
    let mut sites_truncated = false;
    if explain && ctx.max_bytes > 0 && !kept_sites.is_empty() {
        let base_only =
            serde_json::to_string(&build_with_sites(&[], truncated, &kept_sites, false))
                .unwrap_or_default();
        let reserve = if by_file.is_empty() {
            0
        } else {
            512.min(ctx.max_bytes / 3)
        };
        let site_budget = ctx.max_bytes.saturating_sub(reserve);
        if base_only.len() > site_budget {
            let mut lo = 0usize;
            let mut hi = kept_sites.len();
            while lo < hi {
                let mid = (lo + hi).div_ceil(2);
                let s =
                    serde_json::to_string(&build_with_sites(&[], true, &kept_sites[..mid], true))
                        .unwrap_or_default();
                if s.len() <= site_budget {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            if lo < kept_sites.len() {
                kept_sites.truncate(lo);
                sites_truncated = true;
            }
        }
    }

    fit_refs_file_groups_budget(
        &|arr, trunc| build_with_sites(arr, trunc || sites_truncated, &kept_sites, sites_truncated),
        by_file,
        truncated || sites_truncated,
        ctx.max_bytes,
    )
}

pub fn build_symbols_agent_json(
    ctx: &AgentCtx<'_>,
    hits: &[SymbolHit],
    was_limited: bool,
) -> String {
    let items: Vec<Value> = hits
        .iter()
        .map(|h| {
            let mut item = Map::new();
            item.insert(
                "id".to_owned(),
                json!(make_handle(ctx.snap, h.crate_id, h.local_def)),
            );
            item.insert("name".to_owned(), json!(h.name));
            item.insert("kind".to_owned(), json!(h.kind));
            item.insert("crate".to_owned(), json!(h.crate_name));
            if !h.is_workspace {
                item.insert("ws".to_owned(), json!(false));
            }
            item.insert(
                "file".to_owned(),
                json!(rel_path(ctx.ws_root, &h.location.file)),
            );
            item.insert("line".to_owned(), json!(h.location.line));
            if !h.signature.is_empty() && h.signature != h.name {
                item.insert("sig".to_owned(), json!(h.signature));
            }
            Value::Object(item)
        })
        .collect();
    let resolution = if items.is_empty() {
        "unresolved"
    } else {
        "unique"
    };
    fit_array_budget(
        &|arr, trunc| {
            let mut m = Map::new();
            m.insert("v".to_owned(), json!(1));
            insert_req_id(&mut m, &ctx.req_id);
            m.insert("snapshot".to_owned(), json!(ctx.snap));
            m.insert("resolution".to_owned(), json!(resolution));
            m.insert("fresh".to_owned(), json!(ctx.fresh));
            m.insert("items".to_owned(), Value::Array(arr.to_vec()));
            m.insert("truncated".to_owned(), json!(trunc));
            m.insert("incomplete".to_owned(), json!(ctx.extra_incomplete));
            if let Some(ref st) = ctx.stats {
                m.insert("stats".to_owned(), st.clone());
            }
            Value::Object(m)
        },
        &items,
        was_limited,
        ctx.max_bytes,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn build_impls_agent_json(
    ctx: &AgentCtx<'_>,
    resolution: &str,
    confidence: Option<ResolutionConfidence>,
    target: Option<&ResolvedDef>,
    filter: ImplFilter,
    impls: &[ImplInfo],
    was_limited: bool,
    ext_omitted: usize,
) -> String {
    let is_trait_query =
        filter == ImplFilter::ForTrait || target.is_some_and(|t| t.kind == "trait");
    let is_type_query = filter == ImplFilter::ForType
        || (!is_trait_query
            && target
                .is_some_and(|t| matches!(t.kind.as_str(), "struct" | "enum" | "union" | "type")));

    let items: Vec<Value> = impls
        .iter()
        .map(|i| {
            let mut item = Map::new();
            let rf = rel_path(ctx.ws_root, &i.location.file);
            let is_ws = is_workspace_path(ctx.ws_root, &i.location.file);
            if !is_ws {
                item.insert("crate".to_owned(), json!(i.crate_name));
            }
            item.insert("file".to_owned(), json!(rf));
            item.insert("line".to_owned(), json!(i.location.line));
            if is_trait_query {
                if !i.self_type.is_empty() {
                    item.insert("for".to_owned(), json!(i.self_type));
                }
            } else if is_type_query {
                if i.is_inherent {
                    item.insert("inherent".to_owned(), json!(true));
                } else if let Some(ref tr) = i.trait_name {
                    item.insert("trait".to_owned(), json!(tr));
                }
            } else if i.is_inherent {
                item.insert("inherent".to_owned(), json!(true));
                if !i.self_type.is_empty() {
                    item.insert("for".to_owned(), json!(i.self_type));
                }
            } else {
                if let Some(ref tr) = i.trait_name {
                    item.insert("trait".to_owned(), json!(tr));
                }
                if !i.self_type.is_empty() {
                    item.insert("for".to_owned(), json!(i.self_type));
                }
            }
            Value::Object(item)
        })
        .collect();
    let target_val = target.map(|t| target_ref_json(t, ctx.snap, ctx.ws_root));
    let conf_str = confidence.map(confidence_label);
    fit_array_budget(
        &|arr, trunc| {
            let mut m = Map::new();
            m.insert("v".to_owned(), json!(1));
            insert_req_id(&mut m, &ctx.req_id);
            m.insert("snapshot".to_owned(), json!(ctx.snap));
            m.insert("resolution".to_owned(), json!(resolution));
            if let Some(conf) = conf_str {
                m.insert("confidence".to_owned(), json!(conf));
            }
            m.insert("fresh".to_owned(), json!(ctx.fresh));
            if let Some(ref tv) = target_val {
                m.insert("target".to_owned(), tv.clone());
            }
            m.insert("items".to_owned(), Value::Array(arr.to_vec()));
            if ext_omitted > 0 {
                m.insert("ext_omitted".to_owned(), json!(ext_omitted));
            }
            m.insert("truncated".to_owned(), json!(trunc));
            m.insert("incomplete".to_owned(), json!(ctx.extra_incomplete));
            if let Some(ref st) = ctx.stats {
                m.insert("stats".to_owned(), st.clone());
            }
            Value::Object(m)
        },
        &items,
        was_limited,
        ctx.max_bytes,
    )
}

fn call_entry_json(
    ctx: &AgentCtx<'_>,
    def: &ResolvedDef,
    call_sites: &[rsym_resolve::Location],
) -> Value {
    let def_file = rel_path(ctx.ws_root, &def.location.file);
    let mut all_sites_same_file = !call_sites.is_empty();
    let sites: Vec<Value> = call_sites
        .iter()
        .map(|s| {
            let sf = rel_path(ctx.ws_root, &s.file);
            if sf != def_file {
                all_sites_same_file = false;
            }
            json!([sf, s.line, s.col])
        })
        .collect();
    let mut item = Map::new();
    if def.kind != "local" && !is_synthetic_local_def(def.local_def) {
        item.insert(
            "id".to_owned(),
            json!(make_handle(ctx.snap, def.crate_id, def.local_def)),
        );
    }
    item.insert("path".to_owned(), json!(def_full_path(def)));
    if def.kind != "fn" {
        item.insert("kind".to_owned(), json!(def.kind));
    }
    if !all_sites_same_file {
        item.insert("file".to_owned(), json!(def_file));
    }
    item.insert("line".to_owned(), json!(def.location.line));
    item.insert("sites".to_owned(), Value::Array(sites));
    Value::Object(item)
}

enum CallsDirection {
    In,
    Out { unresolved_count: usize },
}

fn build_calls_agent_json(
    ctx: &AgentCtx<'_>,
    direction: CallsDirection,
    confidence: ResolutionConfidence,
    target: &ResolvedDef,
    items: &[Value],
    was_limited: bool,
    incomplete: &[String],
) -> String {
    let (dir_str, unresolved_count) = match direction {
        CallsDirection::In => ("in", None),
        CallsDirection::Out { unresolved_count } => ("out", Some(unresolved_count)),
    };
    let target_val = target_ref_json(target, ctx.snap, ctx.ws_root);
    let merged_incomplete = merge_incomplete(incomplete, ctx.extra_incomplete);
    let incomplete_val = json!(merged_incomplete);
    let conf_str = confidence_label(confidence);
    fit_array_budget(
        &|arr, trunc| {
            let mut m = Map::new();
            m.insert("v".to_owned(), json!(1));
            insert_req_id(&mut m, &ctx.req_id);
            m.insert("snapshot".to_owned(), json!(ctx.snap));
            m.insert("direction".to_owned(), json!(dir_str));
            m.insert("resolution".to_owned(), json!("unique"));
            m.insert("confidence".to_owned(), json!(conf_str));
            m.insert("fresh".to_owned(), json!(ctx.fresh));
            m.insert("target".to_owned(), target_val.clone());
            m.insert("items".to_owned(), Value::Array(arr.to_vec()));
            m.insert("truncated".to_owned(), json!(trunc));
            m.insert("incomplete".to_owned(), incomplete_val.clone());
            if let Some(unres) = unresolved_count {
                m.insert("unresolved_count".to_owned(), json!(unres));
            }
            if let Some(ref st) = ctx.stats {
                m.insert("stats".to_owned(), st.clone());
            }
            Value::Object(m)
        },
        items,
        was_limited,
        ctx.max_bytes,
    )
}

pub fn build_calls_in_agent_json(
    ctx: &AgentCtx<'_>,
    confidence: ResolutionConfidence,
    target: &ResolvedDef,
    calls: &[IncomingCall],
    was_limited: bool,
    incomplete: &[String],
) -> String {
    let items: Vec<Value> = calls
        .iter()
        .map(|c| call_entry_json(ctx, &c.caller, &c.call_sites))
        .collect();
    build_calls_agent_json(
        ctx,
        CallsDirection::In,
        confidence,
        target,
        &items,
        was_limited,
        incomplete,
    )
}

pub fn build_calls_out_agent_json(
    ctx: &AgentCtx<'_>,
    confidence: ResolutionConfidence,
    target: &ResolvedDef,
    calls: &[OutgoingCall],
    was_limited: bool,
    incomplete: &[String],
    unresolved_count: usize,
) -> String {
    let items: Vec<Value> = calls
        .iter()
        .map(|c| call_entry_json(ctx, &c.callee, &c.call_sites))
        .collect();
    build_calls_agent_json(
        ctx,
        CallsDirection::Out { unresolved_count },
        confidence,
        target,
        &items,
        was_limited,
        incomplete,
    )
}

pub fn build_outline_agent_json(
    ctx: &AgentCtx<'_>,
    target_label: &str,
    nodes: &[OutlineNode],
) -> String {
    fn node_to_json(n: &OutlineNode) -> Value {
        let mut m = Map::new();
        m.insert("kind".to_owned(), json!(n.kind));
        m.insert("name".to_owned(), json!(n.name));
        if !sig_already_has_vis(&n.signature, &n.visibility) {
            m.insert("vis".to_owned(), json!(n.visibility));
        }
        if !n.signature.is_empty() {
            m.insert("sig".to_owned(), json!(n.signature));
        }
        m.insert("lines".to_owned(), json!([n.line, n.end_line]));
        if !n.children.is_empty() {
            m.insert(
                "children".to_owned(),
                Value::Array(n.children.iter().map(node_to_json).collect()),
            );
        }
        Value::Object(m)
    }

    let items: Vec<Value> = nodes.iter().map(node_to_json).collect();
    let build = |arr: &[Value], trunc: bool| {
        let mut m = Map::new();
        m.insert("v".to_owned(), json!(1));
        insert_req_id(&mut m, &ctx.req_id);
        m.insert("snapshot".to_owned(), json!(ctx.snap));
        m.insert("resolution".to_owned(), json!("unique"));
        m.insert("fresh".to_owned(), json!(ctx.fresh));
        m.insert("target".to_owned(), json!(target_label));
        m.insert("items".to_owned(), Value::Array(arr.to_vec()));
        m.insert("truncated".to_owned(), json!(trunc));
        m.insert("incomplete".to_owned(), json!(ctx.extra_incomplete));
        if let Some(ref st) = ctx.stats {
            m.insert("stats".to_owned(), st.clone());
        }
        Value::Object(m)
    };
    fit_outline_budget(&build, &items, ctx.max_bytes)
}

/// Strictly enforce `max_bytes` on outline items while preserving partial nested `children`
/// of the boundary container item (e.g. a large `impl`, `trait`, or `mod` block) instead of
/// dropping the entire parent item to produce `"items": []`.
fn fit_outline_budget(
    build: &dyn Fn(&[Value], bool) -> Value,
    items: &[Value],
    max_bytes: usize,
) -> String {
    let initial = serde_json::to_string(&build(items, false)).unwrap_or_default();
    if max_bytes == 0 || initial.len() <= max_bytes {
        return initial;
    }

    let empty_ser = serde_json::to_string(&build(&[], true)).unwrap_or_default();
    if empty_ser.len() > max_bytes {
        return enforce_max_bytes(build(&[], true), max_bytes);
    }

    if items.is_empty() {
        return empty_ser;
    }

    // Binary search largest prefix `0..items.len()` of complete top-level items that fit.
    // Upper bound is `items.len() - 1` so `truncated: true` always corresponds to at least one
    // omitted or trimmed item (even if `initial.len() == max_bytes + 1` where `"true"` is 1 byte
    // shorter than `"false"`).
    let mut lo = 0usize;
    let mut hi = items.len() - 1;
    let mut best = empty_ser;
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        let cand = serde_json::to_string(&build(&items[..mid], true)).unwrap_or_default();
        if cand.len() <= max_bytes {
            best = cand;
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }

    // Try to fit the boundary item `items[lo]` by progressively trimming its nested `children`.
    if let Some((_, ser)) = fit_trimmed_outline_node(build, &items[..lo], &items[lo], max_bytes) {
        return ser;
    }

    best
}

fn fit_trimmed_outline_node(
    build: &dyn Fn(&[Value], bool) -> Value,
    prefix: &[Value],
    node: &Value,
    max_bytes: usize,
) -> Option<(Value, String)> {
    let obj = node.as_object()?;
    let children = obj.get("children")?.as_array()?;
    if children.is_empty() {
        return None;
    }

    let mut header_obj = obj.clone();
    header_obj.remove("children");
    let header_val = Value::Object(header_obj.clone());

    let mut test_items = Vec::with_capacity(prefix.len() + 1);
    test_items.extend_from_slice(prefix);
    test_items.push(header_val.clone());

    let header_ser = serde_json::to_string(&build(&test_items, true)).unwrap_or_default();
    if header_ser.len() > max_bytes {
        return None;
    }

    let last_idx = test_items.len() - 1;
    // Binary search largest prefix `0..children.len()` of complete children that fit inside `node`.
    let mut lo = 0usize;
    let mut hi = children.len() - 1;
    let mut best_val = header_val;
    let mut best_ser = header_ser;
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        let mut cand_obj = header_obj.clone();
        cand_obj.insert(
            "children".to_owned(),
            Value::Array(children[..mid].to_vec()),
        );
        let cand_val = Value::Object(cand_obj);
        test_items[last_idx] = cand_val.clone();
        let cand_ser = serde_json::to_string(&build(&test_items, true)).unwrap_or_default();
        if cand_ser.len() <= max_bytes {
            best_val = cand_val;
            best_ser = cand_ser;
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }

    // Recurse into the boundary child `children[lo]` if it also has nested `children`
    // (e.g. crate outlines with `mod` -> `impl` -> methods).
    let build_with_parent = |child_arr: &[Value], trunc: bool| {
        let mut parent_obj = header_obj.clone();
        if !child_arr.is_empty() {
            parent_obj.insert("children".to_owned(), Value::Array(child_arr.to_vec()));
        }
        let mut full_items = Vec::with_capacity(prefix.len() + 1);
        full_items.extend_from_slice(prefix);
        full_items.push(Value::Object(parent_obj));
        build(&full_items, trunc)
    };
    if let Some((trimmed_child, ser)) = fit_trimmed_outline_node(
        &build_with_parent,
        &children[..lo],
        &children[lo],
        max_bytes,
    ) {
        let mut final_children = Vec::with_capacity(lo + 1);
        final_children.extend_from_slice(&children[..lo]);
        final_children.push(trimmed_child);
        let mut final_obj = header_obj;
        final_obj.insert("children".to_owned(), Value::Array(final_children));
        return Some((Value::Object(final_obj), ser));
    }

    Some((best_val, best_ser))
}

struct JsonByteCounter(usize);

impl std::io::Write for JsonByteCounter {
    #[inline]
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0 += buf.len();
        Ok(buf.len())
    }

    #[inline]
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[inline]
fn json_encoded_len<T: serde::Serialize + ?Sized>(val: &T) -> usize {
    let mut counter = JsonByteCounter(0);
    let _ = serde_json::to_writer(&mut counter, val);
    counter.0
}

/// Strictly enforce `max_bytes` on grouped reference output (`files: [[path, [hits...]], ...]`)
/// using exact incremental byte-budget accounting, trimming hits inside the first/boundary file
/// group whenever a single file group exceeds the remaining budget so we never drop all hits
/// when individual hits fit.
fn fit_refs_file_groups_budget(
    build: &dyn Fn(&[Value], bool) -> Value,
    by_file: BTreeMap<String, Vec<Value>>,
    truncated: bool,
    max_bytes: usize,
) -> String {
    if max_bytes == 0 {
        let groups: Vec<Value> = by_file
            .into_iter()
            .map(|(f, list)| json!([f, list]))
            .collect();
        return serde_json::to_string(&build(&groups, truncated)).unwrap_or_default();
    }

    let base_orig = json_encoded_len(&build(&[], truncated));
    let base_trunc = if truncated {
        base_orig
    } else {
        json_encoded_len(&build(&[], true))
    };

    if by_file.is_empty() {
        return if base_orig <= max_bytes {
            serde_json::to_string(&build(&[], truncated)).unwrap_or_default()
        } else {
            enforce_max_bytes(build(&[], true), max_bytes)
        };
    }

    if base_trunc > max_bytes {
        return enforce_max_bytes(build(&[], true), max_bytes);
    }

    let budget_trunc = max_bytes - base_trunc;
    let mut kept_groups: Vec<Value> = Vec::with_capacity(by_file.len());
    let mut used_inner = 0usize;
    let mut was_trimmed = false;

    for (file_path, file_hits) in by_file {
        let group_sep = usize::from(!kept_groups.is_empty());
        // Exact compact JSON shell length for `["<file_path>",[]]`: 5 structural bytes + encoded string.
        let group_shell = 5 + json_encoded_len(file_path.as_str());
        if used_inner + group_sep + group_shell > budget_trunc {
            was_trimmed = true;
            break;
        }
        let mut kept_hits: Vec<Value> = Vec::new();
        let mut hits_used = 0usize;
        for hit in file_hits {
            let hit_sep = usize::from(!kept_hits.is_empty());
            let hit_len = json_encoded_len(&hit);
            if used_inner + group_sep + group_shell + hits_used + hit_sep + hit_len <= budget_trunc
            {
                hits_used += hit_sep + hit_len;
                kept_hits.push(hit);
            } else {
                was_trimmed = true;
                break;
            }
        }
        if kept_hits.is_empty() {
            // Do not emit an empty `["path", []]` group when not even one hit fits.
            was_trimmed = true;
            break;
        }
        used_inner += group_sep + group_shell + hits_used;
        kept_groups.push(json!([file_path, kept_hits]));
        if was_trimmed {
            break;
        }
    }

    if !was_trimmed && base_orig + used_inner <= max_bytes {
        let out = serde_json::to_string(&build(&kept_groups, truncated)).unwrap_or_default();
        if out.len() <= max_bytes {
            return out;
        }
    }

    if !was_trimmed {
        // Exact 1-byte boundary case (`base_orig + used_inner == max_bytes + 1` where
        // `"truncated":true` is 1 byte shorter than `"truncated":false`): drop one trailing hit
        // so `truncated: true` honestly reflects at least one omitted hit.
        if let Some(Value::Array(last_group)) = kept_groups.last_mut()
            && let Some(Value::Array(hits_arr)) = last_group.get_mut(1)
        {
            hits_arr.pop();
            if hits_arr.is_empty() {
                kept_groups.pop();
            }
        }
    }

    let out = serde_json::to_string(&build(&kept_groups, true)).unwrap_or_default();
    if out.len() <= max_bytes {
        out
    } else {
        enforce_max_bytes(build(&[], true), max_bytes)
    }
}

/// Strictly enforce `max_bytes` without ever producing invalid JSON using exact single-pass
/// incremental byte-budget accounting (no repeated binary-search full-envelope serialization).
fn fit_array_budget(
    build: &dyn Fn(&[Value], bool) -> Value,
    items: &[Value],
    truncated: bool,
    max_bytes: usize,
) -> String {
    if max_bytes == 0 {
        return serde_json::to_string(&build(items, truncated)).unwrap_or_default();
    }

    let base_orig = json_encoded_len(&build(&[], truncated));
    let base_trunc = if truncated {
        base_orig
    } else {
        json_encoded_len(&build(&[], true))
    };

    if items.is_empty() {
        return if base_orig <= max_bytes {
            serde_json::to_string(&build(&[], truncated)).unwrap_or_default()
        } else {
            enforce_max_bytes(build(&[], true), max_bytes)
        };
    }

    let mut used_inner = 0usize;
    let mut fit_trunc = 0usize;
    let mut all_fit_orig = base_orig <= max_bytes;

    for (i, item) in items.iter().enumerate() {
        let next_inner = used_inner + usize::from(i > 0) + json_encoded_len(item);
        let fits_trunc = base_trunc + next_inner <= max_bytes;
        let fits_orig = base_orig + next_inner <= max_bytes;
        if fits_trunc {
            fit_trunc = i + 1;
        }
        if !fits_orig {
            all_fit_orig = false;
        }
        used_inner = next_inner;
        if !all_fit_orig && !fits_trunc {
            break;
        }
    }

    if all_fit_orig {
        let out = serde_json::to_string(&build(items, truncated)).unwrap_or_default();
        if out.len() <= max_bytes {
            return out;
        }
    }

    if base_trunc > max_bytes {
        return enforce_max_bytes(build(&[], true), max_bytes);
    }

    // Upper bound `items.len().saturating_sub(1)` guarantees `truncated: true` reflects at least
    // one dropped element even when `initial.len() == max_bytes + 1`.
    let keep = fit_trunc.min(items.len().saturating_sub(1));
    let out = serde_json::to_string(&build(&items[..keep], true)).unwrap_or_default();
    if out.len() <= max_bytes {
        out
    } else {
        enforce_max_bytes(build(&[], true), max_bytes)
    }
}

/// Universally enforce `--max-bytes` on any agent JSON envelope while guaranteeing valid single-line JSON.
pub fn enforce_max_bytes(mut val: Value, max_bytes: usize) -> String {
    let mut s = serde_json::to_string(&val).unwrap_or_default();
    if max_bytes == 0 || s.len() <= max_bytes {
        return s;
    }

    if let Value::Object(ref mut root) = val {
        root.insert("truncated".to_owned(), json!(true));
        if root.contains_key("complete") {
            root.insert("complete".to_owned(), json!(false));
        }
        revoke_audit_verdict_in_obj(root, &["truncated"]);

        // 0. Trim `unverified_sites` array first so audit verdict, coverage, target & id survive.
        if let Some(Value::Array(sites)) = root.get("unverified_sites").cloned()
            && !sites.is_empty()
        {
            let mut lo = 0usize;
            let mut hi = sites.len();
            while lo < hi {
                let mid = (lo + hi).div_ceil(2);
                root.insert(
                    "unverified_sites".to_owned(),
                    Value::Array(sites[..mid].to_vec()),
                );
                root.insert("unverified_sites_truncated".to_owned(), json!(true));
                s = serde_json::to_string(&Value::Object(root.clone())).unwrap_or_default();
                if s.len() <= max_bytes {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            if lo == 0 {
                root.remove("unverified_sites");
            } else {
                root.insert(
                    "unverified_sites".to_owned(),
                    Value::Array(sites[..lo].to_vec()),
                );
            }
            root.insert("unverified_sites_truncated".to_owned(), json!(true));
            s = serde_json::to_string(&Value::Object(root.clone())).unwrap_or_default();
            if s.len() <= max_bytes {
                return s;
            }
        }

        // 1. Trim or remove `target.docs` first (largest optional field).
        if let Some(Value::Object(tobj)) = root.get_mut("target")
            && let Some(Value::String(docs)) = tobj.get_mut("docs")
        {
            let over = s.len().saturating_sub(max_bytes) + 32;
            if docs.len() > over {
                let cut = docs.floor_char_boundary(docs.len() - over);
                docs.truncate(cut);
                docs.push_str("...");
            } else {
                tobj.remove("docs");
            }
            s = serde_json::to_string(&Value::Object(root.clone())).unwrap_or_default();
            if s.len() <= max_bytes {
                return s;
            }
        }

        // 2. Trim optional fields inside `target` (`docs`, `instantiated`, `container`, `sig`).
        for field in ["docs", "instantiated", "container", "sig"] {
            if let Some(Value::Object(tobj)) = root.get_mut("target")
                && tobj.remove(field).is_some()
            {
                s = serde_json::to_string(&Value::Object(root.clone())).unwrap_or_default();
                if s.len() <= max_bytes {
                    return s;
                }
            }
        }

        // 3. Trim long `error` strings if present.
        if let Some(Value::String(err_s)) = root.get_mut("error") {
            let over = s.len().saturating_sub(max_bytes) + 16;
            if err_s.len() > over {
                let cut = err_s.floor_char_boundary(err_s.len() - over);
                err_s.truncate(cut);
                err_s.push_str("...");
            } else {
                err_s.clear();
            }
            s = serde_json::to_string(&Value::Object(root.clone())).unwrap_or_default();
            if s.len() <= max_bytes {
                return s;
            }
        }

        // 4. Drop non-essential top-level fields progressively under extreme small budgets.
        for key in [
            "unverified_sites",
            "unverified_sites_truncated",
            "stats",
            "data",
            "ref_sites",
            "transitive_callers",
            "direct_callers",
            "refs_files",
            "cross_crate_blast_radius",
            "affected_public_apis",
            "modified_symbols",
            "changed_files",
            "impacted_tests",
            "added_defs",
            "impl_changes",
            "signature_changed",
            "ambiguous_mappings",
            "removed_defs",
            "rebound_calls",
            "ext_omitted",
            "unresolved_count",
            "depth",
            "direction",
            "target",
            "expected_snapshot",
            "candidates",
            "files",
            "items",
            "scope",
            "public_visibility",
            "coverage",
            "complete",
            "incomplete",
            "audit_blockers",
            "safe_to_assume_unused",
            "reason",
            "confidence",
            "error",
            "world_bytes",
            "crates",
            "ws_crates",
            "ws_files",
            "ws_fns",
            "global_impls",
            "elapsed_ms",
            "rss_mb",
            "phys_mb",
            "fresh",
            "resolution",
            "snapshot",
            "id",
        ] {
            if root.remove(key).is_some() {
                s = serde_json::to_string(&Value::Object(root.clone())).unwrap_or_default();
                if s.len() <= max_bytes {
                    return s;
                }
            }
        }
    }

    r#"{"v":1,"truncated":true}"#.to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_method(idx: usize) -> OutlineNode {
        OutlineNode {
            name: format!("method_{idx:02}"),
            kind: "fn".to_owned(),
            visibility: "pub".to_owned(),
            signature: format!(
                "pub fn method_{idx:02}(&self, input: &[u8], limit: usize) -> Result<usize, std::io::Error>"
            ),
            line: (idx as u32) * 3 + 10,
            end_line: (idx as u32) * 3 + 12,
            children: Vec::new(),
            ..Default::default()
        }
    }

    fn make_ctx(max_bytes: usize) -> AgentCtx<'static> {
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
    fn outline_trims_children_of_large_first_impl_instead_of_empty_items() {
        let large_impl = OutlineNode {
            name: "TcpStream".to_owned(),
            kind: "impl".to_owned(),
            visibility: String::new(),
            signature: "impl TcpStream".to_owned(),
            line: 10,
            end_line: 300,
            children: (0..60).map(make_method).collect(),
            ..Default::default()
        };
        let nodes = vec![large_impl];

        // Confirm full output exceeds 4096 bytes.
        let full = build_outline_agent_json(&make_ctx(0), "src/stream.rs", &nodes);
        assert!(
            full.len() > 4096,
            "fixture must exceed 4 KiB: {}",
            full.len()
        );

        // Default 4096-byte budget keeps enclosing `impl` header + partial children.
        let out = build_outline_agent_json(&make_ctx(4096), "src/stream.rs", &nodes);
        assert!(out.len() <= 4096, "exceeded 4096 bytes: {}", out.len());
        let v: Value = serde_json::from_str(&out).expect("valid JSON");
        assert_eq!(v["truncated"], true);
        let items = v["items"].as_array().expect("items array");
        assert_eq!(items.len(), 1, "must retain enclosing impl item: {out}");
        assert_eq!(items[0]["name"], "TcpStream");
        let children = items[0]["children"].as_array().expect("partial children");
        assert!(!children.is_empty(), "must retain partial methods: {out}");
        assert!(children.len() < 60, "must trim methods to fit budget");
        assert_eq!(children[0]["name"], "method_00");
    }

    #[test]
    fn outline_keeps_prefix_and_trims_boundary_trait_and_nested_mod() {
        let small_trait = OutlineNode {
            name: "Serialize".to_owned(),
            kind: "trait".to_owned(),
            visibility: "pub".to_owned(),
            signature: "pub trait Serialize".to_owned(),
            line: 1,
            end_line: 10,
            children: vec![make_method(0)],
            ..Default::default()
        };
        let huge_trait = OutlineNode {
            name: "Serializer".to_owned(),
            kind: "trait".to_owned(),
            visibility: "pub".to_owned(),
            signature: "pub trait Serializer".to_owned(),
            line: 12,
            end_line: 400,
            children: (0..50).map(make_method).collect(),
            ..Default::default()
        };
        let out = build_outline_agent_json(
            &make_ctx(4096),
            "src/ser.rs",
            &[small_trait, huge_trait.clone()],
        );
        assert!(out.len() <= 4096);
        let v: Value = serde_json::from_str(&out).expect("valid JSON");
        assert_eq!(v["truncated"], true);
        let items = v["items"].as_array().unwrap();
        assert_eq!(items.len(), 2, "must retain Serialize + partial Serializer");
        assert_eq!(items[0]["name"], "Serialize");
        assert_eq!(items[1]["name"], "Serializer");
        let kids = items[1]["children"].as_array().unwrap();
        assert!(!kids.is_empty() && kids.len() < 50);

        // Nested mod -> trait -> methods (crate outline shape).
        let nested_mod = OutlineNode {
            name: "ser".to_owned(),
            kind: "mod".to_owned(),
            visibility: "pub".to_owned(),
            signature: "pub mod ser".to_owned(),
            line: 1,
            end_line: 500,
            children: vec![huge_trait],
            ..Default::default()
        };
        let out_nested = build_outline_agent_json(&make_ctx(4096), "serde_core", &[nested_mod]);
        assert!(out_nested.len() <= 4096);
        let vn: Value = serde_json::from_str(&out_nested).expect("valid nested JSON");
        assert_eq!(vn["truncated"], true);
        let mod_children = vn["items"][0]["children"].as_array().unwrap();
        assert_eq!(mod_children[0]["name"], "Serializer");
        let trait_children = mod_children[0]["children"].as_array().unwrap();
        assert!(!trait_children.is_empty() && trait_children.len() < 50);
    }

    #[test]
    fn outline_strictly_obeys_tiny_and_boundary_budgets() {
        let large_impl = OutlineNode {
            name: "ÜberStream".to_owned(),
            kind: "impl".to_owned(),
            visibility: String::new(),
            signature: "impl ÜberStream".to_owned(),
            line: 1,
            end_line: 200,
            children: (0..20).map(make_method).collect(),
            ..Default::default()
        };
        let nodes = vec![large_impl];
        let full = build_outline_agent_json(&make_ctx(0), "src/lib.rs", &nodes);

        for budget in [24, 32, 48, 128, 220, full.len() - 1] {
            let out = build_outline_agent_json(&make_ctx(budget), "src/lib.rs", &nodes);
            assert!(
                out.len() <= budget,
                "budget={budget} exceeded with {} bytes: {out}",
                out.len()
            );
            assert_eq!(out.lines().count(), 1, "must remain single-line JSON");
            let v: Value = serde_json::from_str(&out).expect("must remain valid UTF-8 JSON");
            assert_eq!(v["truncated"], true, "budget={budget} must set truncated");
        }
    }

    #[test]
    fn filter_refs_report_in_place_filters_and_truncates_in_order() {
        let mk_hit = |line: u32, ctx: &str| RefHit {
            file: "src/lib.rs".to_owned(),
            line,
            col: 1,
            byte_start: 0,
            byte_len: 0,
            enclosing_fn: String::new(),
            context: ctx.to_owned(),
            snippet: String::new(),
        };
        let mut report = RefsReport {
            target: None,
            confidence: None,
            candidates: Vec::new(),
            candidates_pruned: 0,
            fns_parsed: 0,
            hits: vec![
                mk_hit(1, "import"),
                mk_hit(2, "call"),
                mk_hit(3, "method_call"),
                mk_hit(4, "type"),
                mk_hit(5, "macro"),
            ],
            truncated: false,
            incomplete: Vec::new(),
            evidence: None,
        };

        // `None` kind filter leaves report untouched.
        filter_refs_report_in_place(&mut report, None, 1);
        assert_eq!(report.hits.len(), 5);
        assert!(!report.truncated);

        // `call` filter keeps `call`, `method_call`, `macro` in original order and truncates to 2.
        filter_refs_report_in_place(&mut report, Some("call"), 2);
        let kept_lines: Vec<u32> = report.hits.iter().map(|h| h.line).collect();
        assert_eq!(kept_lines, vec![2, 3]);
        assert!(report.truncated);
    }

    #[test]
    fn refs_agent_json_trims_inside_first_and_boundary_file_group_with_exact_budget() {
        let mk_hit = |file: &str, line: u32| RefHit {
            file: format!("/ws/{file}"),
            line,
            col: 5,
            byte_start: 0,
            byte_len: 0,
            enclosing_fn: format!("fn_{line:02}"),
            context: "call".to_owned(),
            snippet: String::new(),
        };
        let target = ResolvedDef {
            crate_name: "demo".to_owned(),
            crate_id: 0,
            local_def: 1,
            name: "work".to_owned(),
            kind: "fn".to_owned(),
            visibility: "pub".to_owned(),
            signature: "pub fn work()".to_owned(),
            module_path: "crate".to_owned(),
            location: rsym_resolve::Location {
                file: "/ws/src/lib.rs".to_owned(),
                line: 1,
                col: 1,
                end_line: 1,
                end_col: 14,
                byte_start: 0,
                byte_len: 13,
            },
        };

        // Case 1: Single huge file group exceeding `--max-bytes 512` MUST trim hits inside the
        // first file group rather than returning `"files": []`.
        let single_file_hits: Vec<RefHit> = (1..=60).map(|i| mk_hit("src/big.rs", i)).collect();
        let report_single = RefsReport {
            target: Some(target.clone()),
            confidence: Some(ResolutionConfidence::Exact),
            candidates: Vec::new(),
            candidates_pruned: 0,
            fns_parsed: 60,
            hits: single_file_hits.clone(),
            truncated: false,
            incomplete: Vec::new(),
            evidence: None,
        };
        let full_single =
            build_refs_agent_json(&make_ctx(0), "unique", &report_single, &single_file_hits);
        assert!(full_single.len() > 1000);

        let trimmed =
            build_refs_agent_json(&make_ctx(512), "unique", &report_single, &single_file_hits);
        assert!(trimmed.len() <= 512, "exceeded 512B: {}", trimmed.len());
        let v: Value = serde_json::from_str(&trimmed).expect("valid JSON");
        assert_eq!(v["snapshot"], "1234abcd");
        assert_eq!(v["truncated"], true);
        assert_eq!(v["complete"], false);
        assert_eq!(v["incomplete"], json!([]));
        let files = v["files"].as_array().expect("files array");
        assert_eq!(
            files.len(),
            1,
            "first file group must not be dropped: {trimmed}"
        );
        assert_eq!(files[0][0], "src/big.rs");
        let kept_hits = files[0][1].as_array().expect("trimmed hits array");
        assert!(
            !kept_hits.is_empty() && kept_hits.len() < 60,
            "must retain partial hits inside first file group: {kept_hits:?}"
        );

        // Case 2: Small first file group + large second file group -> keeps all hits of file 0
        // and trims inside file 1!
        let mut two_file_hits: Vec<RefHit> = vec![mk_hit("src/a.rs", 10), mk_hit("src/a.rs", 12)];
        two_file_hits.extend((1..=40).map(|i| mk_hit("src/b.rs", i)));
        let report_two = RefsReport {
            hits: two_file_hits.clone(),
            ..report_single.clone()
        };
        let out_two = build_refs_agent_json(&make_ctx(600), "unique", &report_two, &two_file_hits);
        assert!(out_two.len() <= 600, "exceeded 600B: {}", out_two.len());
        let v2: Value = serde_json::from_str(&out_two).expect("valid JSON");
        assert_eq!(v2["truncated"], true);
        assert_eq!(v2["complete"], false);
        let f2 = v2["files"].as_array().unwrap();
        assert_eq!(
            f2.len(),
            2,
            "must keep file a and trimmed file b: {out_two}"
        );
        assert_eq!(f2[0][1].as_array().unwrap().len(), 2);
        let b_hits = f2[1][1].as_array().unwrap();
        assert!(!b_hits.is_empty() && b_hits.len() < 40);

        // Case 3: Exact boundary budgets (tiny, full - 1, full).
        for budget in [24, 48, 128, 256, full_single.len() - 1, full_single.len()] {
            let out = build_refs_agent_json(
                &make_ctx(budget),
                "unique",
                &report_single,
                &single_file_hits,
            );
            assert!(
                out.len() <= budget,
                "budget={budget} exceeded with {}B: {out}",
                out.len()
            );
            assert_eq!(out.lines().count(), 1);
            let parsed: Value = serde_json::from_str(&out).expect("valid JSON");
            if budget == full_single.len() {
                assert_eq!(parsed["truncated"], false);
                assert_eq!(parsed["complete"], true);
            } else {
                assert_eq!(parsed["truncated"], true);
                if budget >= 256 {
                    assert_eq!(parsed["complete"], false);
                } else if let Some(c) = parsed.get("complete") {
                    assert_eq!(c, &json!(false));
                }
            }
        }
    }

    #[test]
    fn fit_array_budget_exact_incremental_accounting_respects_all_boundaries() {
        let items: Vec<Value> = (0..25)
            .map(|i| json!({ "id": format!("sym_{i:02}"), "line": i + 1 }))
            .collect();
        let build = |arr: &[Value], trunc: bool| {
            json!({
                "v": 1,
                "snapshot": "1234abcd",
                "items": arr,
                "truncated": trunc,
            })
        };
        let full = fit_array_budget(&build, &items, false, 0);
        for budget in [24, 48, 96, 180, 300, full.len() - 1, full.len()] {
            let out = fit_array_budget(&build, &items, false, budget);
            assert!(
                out.len() <= budget,
                "fit_array_budget exceeded budget={budget} with {}B: {out}",
                out.len()
            );
            let v: Value = serde_json::from_str(&out).expect("valid JSON");
            if budget == full.len() {
                assert_eq!(v["truncated"], false);
                assert_eq!(v["items"].as_array().unwrap().len(), 25);
            } else {
                assert_eq!(v["truncated"], true);
                if let Some(arr) = v.get("items").and_then(Value::as_array) {
                    assert!(arr.len() < 25, "budget={budget} must drop at least 1 item");
                }
            }
        }
    }
}
