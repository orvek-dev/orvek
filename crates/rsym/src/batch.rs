//! `rsym batch` — stdin JSONL / CLI-line multi-query runner.
//!
//! Opens `.rsym/f1-s1/world.ridx` ONCE, reads one request per non-empty line from stdin
//! (JSON object, JSON string array, or CLI-style command line), and writes exactly one
//! valid single-line compact agent JSON response per line to stdout, strictly honoring
//! `--max-bytes` per line.

use std::io::{self, BufRead, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use rsym_resolve::{
    GlobalDefId, ImplFilter, NESTED_FN_LOCAL_DEF, NavEngine, ResolutionConfidence,
    is_synthetic_local_def,
};
use rsym_store::mem;
use serde_json::{Value, json};

use crate::OpenedWorld;
use crate::agent::{
    AgentCtx, EXIT_IO_ERROR, EXIT_USAGE, FreshMode, MIN_AGENT_MAX_BYTES, OutputFormat,
    ResolvedTarget, TargetSpec, attach_req_id, build_ambiguous_json, build_calls_in_agent_json,
    build_calls_out_agent_json, build_def_agent_json, build_error_agent_json,
    build_impls_agent_json, build_outline_agent_json, build_refs_agent_json, build_stale_json,
    build_stale_json_with_reason, build_symbols_agent_json, build_unresolved_detail_json,
    build_unresolved_json, filter_and_sort_impls, filter_refs_report_in_place,
    mark_agent_json_missing_shard, merge_incomplete, parse_target_spec, rel_path, resolve_target,
};
use crate::impact::{build_impact_agent_json, compute_impact};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BatchCallDir {
    In,
    Out,
}

#[derive(Debug)]
enum BatchOp {
    Symbols {
        query: String,
        workspace_only: bool,
        limit: usize,
    },
    Def {
        target: String,
        docs: bool,
    },
    Refs {
        target: String,
        kind: Option<String>,
        limit: usize,
    },
    Impls {
        target: String,
        filter: ImplFilter,
        blanket: bool,
        all_crates: bool,
        limit: usize,
    },
    Calls {
        dir: BatchCallDir,
        target: String,
        limit: usize,
    },
    Outline {
        target: String,
        pub_only: bool,
    },
    Impact {
        target: String,
        depth: usize,
        limit: usize,
    },
}

struct BatchReq {
    id: Option<Value>,
    max_bytes: usize,
    op: BatchOp,
}

pub(crate) fn run_batch(
    opened: &mut OpenedWorld,
    fresh_mode: FreshMode,
    default_max_bytes: usize,
    show_stats: bool,
) -> io::Result<()> {
    let mut snap = opened.engine.snapshot_id();
    let mut ws_root = opened.engine.workspace_root().to_owned();
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());

    for line_res in stdin.lock().lines() {
        let raw = line_res?;
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let line_t0 = Instant::now();
        let response = match parse_batch_line(trimmed, default_max_bytes) {
            Ok(req) => execute_batch_req(
                opened,
                &mut snap,
                &mut ws_root,
                fresh_mode,
                &req,
                show_stats,
                line_t0,
            ),
            Err((msg, req_id, budget)) => {
                let err_budget = if budget > 0 && budget < MIN_AGENT_MAX_BYTES {
                    0
                } else {
                    budget
                };
                attach_req_id(
                    build_error_agent_json(&msg, EXIT_USAGE, err_budget),
                    req_id.as_ref(),
                    err_budget,
                )
            }
        };
        writeln!(out, "{response}")?;
        out.flush()?;
    }

    Ok(())
}

fn batch_stats(t0: Instant, include: bool, engine: &NavEngine) -> Option<Value> {
    if !include {
        return None;
    }
    let snap = mem::snapshot();
    Some(json!({
        "elapsed_ms": (t0.elapsed().as_secs_f64() * 10000.0).round() / 10.0,
        "rss_mb": (snap.rss_mb() * 100.0).round() / 100.0,
        "phys_mb": (snap.phys_mb() * 100.0).round() / 100.0,
        "deep_retry": engine.deep_retry_stats(),
    }))
}

#[allow(clippy::too_many_arguments)]
fn execute_batch_req(
    opened: &mut OpenedWorld,
    snap: &mut String,
    ws_root: &mut String,
    fresh_mode: FreshMode,
    req: &BatchReq,
    show_stats: bool,
    t0: Instant,
) -> String {
    if req.max_bytes > 0 && req.max_bytes < MIN_AGENT_MAX_BYTES {
        return attach_req_id(
            build_error_agent_json(
                &format!("--max-bytes must be 0 (unlimited) or >= {MIN_AGENT_MAX_BYTES}"),
                EXIT_USAGE,
                0,
            ),
            req.id.as_ref(),
            0,
        );
    }

    opened.engine.reset_missing_shard_count();
    let mut res = execute_batch_op(
        &opened.engine,
        snap,
        ws_root,
        opened.is_fresh,
        &opened.compat_incomplete,
        req,
        show_stats,
        t0,
    );
    let mut saw_missing_shard = opened.engine.missing_shard_count() > 0;
    if saw_missing_shard {
        if fresh_mode == FreshMode::Check {
            opened.mark_missing_shard();
            let detail = match opened.engine.last_missing_shard() {
                Some((_, path)) => format!("missing shard at {}", path.display()),
                None => "one or more required crate shards could not be mapped".to_owned(),
            };
            return attach_req_id(
                build_stale_json_with_reason(snap, snap, &detail, "missing_shard", req.max_bytes),
                req.id.as_ref(),
                req.max_bytes,
            );
        }
        if fresh_mode == FreshMode::Auto && opened.try_repair_once() {
            *snap = opened.engine.snapshot_id();
            *ws_root = opened.engine.workspace_root().to_owned();
            opened.engine.reset_missing_shard_count();
            res = execute_batch_op(
                &opened.engine,
                snap,
                ws_root,
                opened.is_fresh,
                &opened.compat_incomplete,
                req,
                show_stats,
                t0,
            );
            saw_missing_shard = opened.engine.missing_shard_count() > 0;
            if saw_missing_shard {
                opened.mark_missing_shard();
            }
        } else {
            opened.mark_missing_shard();
        }
    }
    match res {
        Ok(s) if saw_missing_shard => mark_agent_json_missing_shard(s, req.max_bytes),
        Ok(s) => s,
        Err((code, msg)) => attach_req_id(
            build_error_agent_json(&msg, code, req.max_bytes),
            req.id.as_ref(),
            req.max_bytes,
        ),
    }
}

fn normalize_rel_to_ws(path: PathBuf, ws_root: &str) -> PathBuf {
    if path.is_relative() && !path.exists() && !ws_root.is_empty() {
        let cand = Path::new(ws_root).join(&path);
        if cand.exists() {
            return cand;
        }
    }
    path
}

fn normalize_spec_path(spec: TargetSpec, ws_root: &str) -> TargetSpec {
    match spec {
        TargetSpec::Position { file, line, col } => TargetSpec::Position {
            file: normalize_rel_to_ws(file, ws_root),
            line,
            col,
        },
        other => other,
    }
}

#[allow(clippy::too_many_arguments)]
fn execute_batch_op(
    engine: &NavEngine,
    snap: &str,
    ws_root: &str,
    is_fresh: bool,
    base_incomplete: &[String],
    req: &BatchReq,
    show_stats: bool,
    t0: Instant,
) -> Result<String, (u8, String)> {
    let mb = req.max_bytes;
    let id = req.id.as_ref();
    let make_ctx = || AgentCtx {
        snap,
        fresh: is_fresh,
        ws_root,
        max_bytes: mb,
        stats: batch_stats(t0, show_stats, engine),
        req_id: req.id.clone(),
        extra_incomplete: base_incomplete,
    };

    match &req.op {
        BatchOp::Symbols {
            query,
            workspace_only,
            limit,
        } => {
            let eff_limit = *limit;
            let mut hits = engine.search_symbols(
                query,
                *workspace_only,
                if eff_limit == 0 {
                    0
                } else {
                    eff_limit.saturating_add(1)
                },
            );
            let was_limited = eff_limit > 0 && hits.len() > eff_limit;
            if was_limited {
                hits.truncate(eff_limit);
            }
            let ctx = make_ctx();
            Ok(build_symbols_agent_json(&ctx, &hits, was_limited))
        }

        BatchOp::Def { target, docs } => {
            let spec = normalize_spec_path(
                parse_target_spec(target).map_err(|e| (EXIT_USAGE, e))?,
                ws_root,
            );
            if let TargetSpec::Position {
                ref file,
                line,
                col,
            } = spec
            {
                let info_opt = engine
                    .hover(file, line, col)
                    .map_err(|e| (EXIT_IO_ERROR, e.to_string()))?;
                let Some(info) = info_opt else {
                    let msg = format!("no definition found at {}:{}:{}", file.display(), line, col);
                    return Ok(attach_req_id(
                        build_unresolved_json(snap, is_fresh, &msg, base_incomplete, mb),
                        id,
                        mb,
                    ));
                };
                let ctx = make_ctx();
                return Ok(build_def_agent_json(&ctx, "unique", &info, *docs));
            }
            match resolve_target(engine, &spec).map_err(|e| (EXIT_IO_ERROR, e.to_string()))? {
                ResolvedTarget::Unique {
                    def, resolution, ..
                } => {
                    let gid = GlobalDefId {
                        crate_id: def.crate_id,
                        local_def: def.local_def,
                    };
                    let info =
                        engine
                            .hover_for_def(gid, *docs)
                            .unwrap_or(rsym_resolve::HoverInfo {
                                def,
                                doc: None,
                                container: None,
                                instantiated_type: None,
                                span: None,
                            });
                    let ctx = make_ctx();
                    Ok(build_def_agent_json(&ctx, resolution, &info, *docs))
                }
                other => Ok(batch_non_unique_target_json(
                    other,
                    snap,
                    is_fresh,
                    ws_root,
                    base_incomplete,
                    id,
                    mb,
                )),
            }
        }

        BatchOp::Refs {
            target,
            kind,
            limit,
        } => {
            if let Some(k) = kind
                && !matches!(k.as_str(), "call" | "type" | "import" | "read" | "write")
            {
                return Err((
                    EXIT_USAGE,
                    format!(
                        "invalid --kind `{k}` (expected one of: call, type, import, read, write)"
                    ),
                ));
            }
            let spec = normalize_spec_path(
                parse_target_spec(target).map_err(|e| (EXIT_USAGE, e))?,
                ws_root,
            );
            let eff_limit = *limit;
            let search_limit = if kind.is_some() { 0 } else { eff_limit };
            let mut report = match &spec {
                TargetSpec::Position { file, line, col } => engine
                    .find_refs_opts(file, *line, *col, search_limit, false)
                    .map_err(|e| (EXIT_IO_ERROR, e.to_string()))?,
                _ => match resolve_target(engine, &spec)
                    .map_err(|e| (EXIT_IO_ERROR, e.to_string()))?
                {
                    ResolvedTarget::Unique { def, .. } => {
                        let gid = GlobalDefId {
                            crate_id: def.crate_id,
                            local_def: def.local_def,
                        };
                        engine
                            .find_refs_for_def_opts(gid, search_limit, false)
                            .map_err(|e| (EXIT_IO_ERROR, e.to_string()))?
                    }
                    other => {
                        return Ok(batch_non_unique_target_json(
                            other,
                            snap,
                            is_fresh,
                            ws_root,
                            base_incomplete,
                            id,
                            mb,
                        ));
                    }
                },
            };
            filter_refs_report_in_place(&mut report, kind.as_deref(), eff_limit);
            let res_str = if report.target.is_some() {
                "unique"
            } else if report.confidence == Some(ResolutionConfidence::Ambiguous) {
                "ambiguous"
            } else {
                "unresolved"
            };
            let ctx = make_ctx();
            Ok(build_refs_agent_json(&ctx, res_str, &report, &report.hits))
        }

        BatchOp::Impls {
            target,
            filter,
            blanket,
            all_crates,
            limit,
        } => {
            let spec = normalize_spec_path(
                parse_target_spec(target).map_err(|e| (EXIT_USAGE, e))?,
                ws_root,
            );
            let eff_limit = *limit;
            match resolve_target(engine, &spec).map_err(|e| (EXIT_IO_ERROR, e.to_string()))? {
                ResolvedTarget::Unique {
                    def,
                    resolution,
                    confidence,
                } => {
                    let raw_list = if is_synthetic_local_def(def.local_def) {
                        Vec::new()
                    } else {
                        let gid = GlobalDefId {
                            crate_id: def.crate_id,
                            local_def: def.local_def,
                        };
                        engine.find_impls_for_def(gid, *filter, *blanket, 0)
                    };
                    let (mut impls, ext_omitted) = filter_and_sort_impls(
                        raw_list,
                        ws_root,
                        Some(&def),
                        *filter,
                        OutputFormat::Agent,
                        *all_crates,
                    );
                    let was_limited = eff_limit > 0 && impls.len() > eff_limit;
                    if was_limited {
                        impls.truncate(eff_limit);
                    }
                    let ctx = make_ctx();
                    Ok(build_impls_agent_json(
                        &ctx,
                        resolution,
                        Some(confidence),
                        Some(&def),
                        *filter,
                        &impls,
                        was_limited,
                        ext_omitted,
                    ))
                }
                other => Ok(batch_non_unique_target_json(
                    other,
                    snap,
                    is_fresh,
                    ws_root,
                    base_incomplete,
                    id,
                    mb,
                )),
            }
        }

        BatchOp::Calls { dir, target, limit } => {
            let spec = normalize_spec_path(
                parse_target_spec(target).map_err(|e| (EXIT_USAGE, e))?,
                ws_root,
            );
            let eff_limit = *limit;
            let fetch_lim = if eff_limit == 0 {
                0
            } else {
                eff_limit.saturating_add(1)
            };
            let (target_def, target_conf) =
                match resolve_target(engine, &spec).map_err(|e| (EXIT_IO_ERROR, e.to_string()))? {
                    ResolvedTarget::Unique {
                        def, confidence, ..
                    } => (def, confidence),
                    other => {
                        return Ok(batch_non_unique_target_json(
                            other,
                            snap,
                            is_fresh,
                            ws_root,
                            base_incomplete,
                            id,
                            mb,
                        ));
                    }
                };
            let gid = GlobalDefId {
                crate_id: target_def.crate_id,
                local_def: target_def.local_def,
            };
            let ctx = make_ctx();
            match dir {
                BatchCallDir::In => {
                    let report = if target_def.local_def == NESTED_FN_LOCAL_DEF {
                        match &spec {
                            TargetSpec::Position { file, line, col } => engine
                                .incoming_calls_report_for_nested_at_position(
                                    file,
                                    *line,
                                    *col,
                                    &target_def,
                                    eff_limit,
                                )
                                .map_err(|e| (EXIT_IO_ERROR, e.to_string()))?,
                            _ => rsym_resolve::IncomingCallsReport {
                                calls: Vec::new(),
                                truncated: false,
                                incomplete: Vec::new(),
                            },
                        }
                    } else {
                        engine
                            .incoming_calls_report_for_def_with_overlay(gid, None, eff_limit)
                            .map_err(|e| (EXIT_IO_ERROR, e.to_string()))?
                    };
                    Ok(build_calls_in_agent_json(
                        &ctx,
                        target_conf,
                        &target_def,
                        &report.calls,
                        report.truncated,
                        &report.incomplete,
                    ))
                }
                BatchCallDir::Out => {
                    let mut report = if target_def.local_def == NESTED_FN_LOCAL_DEF {
                        engine
                            .outgoing_calls_report_for_nested_def(&target_def, fetch_lim)
                            .map_err(|e| (EXIT_IO_ERROR, e.to_string()))?
                    } else {
                        engine
                            .outgoing_calls_report_for_def_with_overlay(gid, None, None, fetch_lim)
                            .map_err(|e| (EXIT_IO_ERROR, e.to_string()))?
                    };
                    let was_limited =
                        report.truncated || (eff_limit > 0 && report.calls.len() > eff_limit);
                    if eff_limit > 0 && report.calls.len() > eff_limit {
                        report.calls.truncate(eff_limit);
                    }
                    Ok(build_calls_out_agent_json(
                        &ctx,
                        target_conf,
                        &target_def,
                        &report.calls,
                        was_limited,
                        &report.incomplete,
                        report.unresolved_count,
                    ))
                }
            }
        }

        BatchOp::Outline { target, pub_only } => {
            let target_path = normalize_rel_to_ws(PathBuf::from(target), ws_root);
            let is_file = target.ends_with(".rs") || target_path.is_file();
            let nodes = if is_file {
                engine
                    .outline_file(&target_path, *pub_only)
                    .map_err(|e| (EXIT_IO_ERROR, e.to_string()))?
            } else {
                engine
                    .outline_crate(target, *pub_only)
                    .map_err(|e| (EXIT_IO_ERROR, e.to_string()))?
            };
            let label = if is_file {
                rel_path(ws_root, &target_path.to_string_lossy())
            } else {
                target.clone()
            };
            let ctx = make_ctx();
            Ok(build_outline_agent_json(&ctx, &label, &nodes))
        }

        BatchOp::Impact {
            target,
            depth,
            limit,
        } => {
            let spec = normalize_spec_path(
                parse_target_spec(target).map_err(|e| (EXIT_USAGE, e))?,
                ws_root,
            );
            let (target_def, target_conf) =
                match resolve_target(engine, &spec).map_err(|e| (EXIT_IO_ERROR, e.to_string()))? {
                    ResolvedTarget::Unique {
                        def, confidence, ..
                    } => (def, confidence),
                    other => {
                        return Ok(batch_non_unique_target_json(
                            other,
                            snap,
                            is_fresh,
                            ws_root,
                            base_incomplete,
                            id,
                            mb,
                        ));
                    }
                };
            let report = compute_impact(engine, &spec, &target_def, target_conf, *depth, *limit)
                .map_err(|e| (EXIT_IO_ERROR, e.to_string()))?;
            let ctx = make_ctx();
            Ok(build_impact_agent_json(&ctx, &report))
        }
    }
}

#[cold]
fn batch_non_unique_target_json(
    non_unique: ResolvedTarget,
    snap: &str,
    is_fresh: bool,
    ws_root: &str,
    base_incomplete: &[String],
    id: Option<&Value>,
    mb: usize,
) -> String {
    match non_unique {
        ResolvedTarget::StaleHandle { expected, actual } => attach_req_id(
            build_stale_json(&expected, &actual, "snapshot handle mismatch", mb),
            id,
            mb,
        ),
        ResolvedTarget::Ambiguous { candidates, .. } => attach_req_id(
            build_ambiguous_json(snap, is_fresh, ws_root, &candidates, base_incomplete, mb),
            id,
            mb,
        ),
        ResolvedTarget::Unresolved {
            reason,
            confidence,
            candidates,
            incomplete,
        } => {
            let merged = merge_incomplete(&incomplete, base_incomplete);
            attach_req_id(
                build_unresolved_detail_json(
                    snap,
                    is_fresh,
                    ws_root,
                    &reason,
                    confidence,
                    &candidates,
                    &merged,
                    mb,
                ),
                id,
                mb,
            )
        }
        ResolvedTarget::Unique { .. } => unreachable!(),
    }
}

fn parse_batch_line(
    line: &str,
    default_max_bytes: usize,
) -> Result<BatchReq, (String, Option<Value>, usize)> {
    if line.starts_with('{') {
        let val: Value = serde_json::from_str(line).map_err(|e| {
            (
                format!("invalid JSON request: {e}"),
                None,
                default_max_bytes,
            )
        })?;
        return parse_json_object_req(&val, default_max_bytes);
    }
    if line.starts_with('[') {
        let arr: Vec<String> = serde_json::from_str(line).map_err(|e| {
            (
                format!("invalid JSON array request: {e}"),
                None,
                default_max_bytes,
            )
        })?;
        return parse_cli_tokens(&arr, None, default_max_bytes);
    }
    let tokens = split_cli_line(line).map_err(|e| (e, None, default_max_bytes))?;
    parse_cli_tokens(&tokens, None, default_max_bytes)
}

fn parse_json_object_req(
    val: &Value,
    default_max_bytes: usize,
) -> Result<BatchReq, (String, Option<Value>, usize)> {
    let Some(obj) = val.as_object() else {
        return Err((
            "batch JSON request must be an object".to_owned(),
            None,
            default_max_bytes,
        ));
    };
    let req_id = obj.get("id").cloned();
    let max_bytes = match obj.get("max_bytes") {
        Some(v) => match v.as_u64() {
            Some(n) => n as usize,
            None => {
                return Err((
                    "`max_bytes` must be a non-negative integer".to_owned(),
                    req_id,
                    default_max_bytes,
                ));
            }
        },
        None => default_max_bytes,
    };

    let err = |m: String| (m, req_id.clone(), max_bytes);

    let cmd_raw = obj
        .get("cmd")
        .or_else(|| obj.get("op"))
        .and_then(Value::as_str)
        .ok_or_else(|| err("missing string field `cmd` (or `op`)".to_owned()))?;
    let cmd_lc = cmd_raw.trim().to_ascii_lowercase();
    let cmd = cmd_lc.strip_prefix("rsym_").unwrap_or(&cmd_lc);

    let get_str =
        |key: &str| -> Option<String> { obj.get(key).and_then(Value::as_str).map(str::to_owned) };
    let get_bool = |key: &str| -> bool { obj.get(key).and_then(Value::as_bool).unwrap_or(false) };
    let get_usize = |key: &str| -> Result<Option<usize>, (String, Option<Value>, usize)> {
        match obj.get(key) {
            None | Some(Value::Null) => Ok(None),
            Some(v) => v
                .as_u64()
                .map(|n| Some(n as usize))
                .ok_or_else(|| err(format!("`{key}` must be a non-negative integer"))),
        }
    };

    let op = match cmd {
        "symbols" => {
            let query = get_str("query")
                .or_else(|| get_str("target"))
                .ok_or_else(|| err("`symbols` requires `query`".to_owned()))?;
            let workspace_only = get_bool("workspace_only");
            let limit = get_usize("limit")?.unwrap_or(20);
            BatchOp::Symbols {
                query,
                workspace_only,
                limit,
            }
        }
        "def" => {
            let target =
                get_str("target").ok_or_else(|| err("`def` requires `target`".to_owned()))?;
            let docs = get_bool("docs");
            BatchOp::Def { target, docs }
        }
        "hover" => {
            let target =
                get_str("target").ok_or_else(|| err("`hover` requires `target`".to_owned()))?;
            BatchOp::Def { target, docs: true }
        }
        "refs" => {
            let target =
                get_str("target").ok_or_else(|| err("`refs` requires `target`".to_owned()))?;
            let kind = get_str("kind");
            let limit = get_usize("limit")?.unwrap_or(20);
            BatchOp::Refs {
                target,
                kind,
                limit,
            }
        }
        "impls" => {
            let target =
                get_str("target").ok_or_else(|| err("`impls` requires `target`".to_owned()))?;
            let mut for_trait = get_bool("for_trait");
            let mut for_type = get_bool("for_type");
            if let Some(f) = get_str("filter") {
                match f.trim().to_ascii_lowercase().as_str() {
                    "all" => {}
                    "for_trait" | "trait" => for_trait = true,
                    "for_type" | "type" => for_type = true,
                    other => {
                        return Err(err(format!(
                            "invalid `filter` `{other}` (expected `all`, `for_trait`, or `for_type`)"
                        )));
                    }
                }
            }
            if for_trait && for_type {
                return Err(err(
                    "`impls` cannot set both `for_trait` and `for_type`".to_owned()
                ));
            }
            let filter = if for_trait {
                ImplFilter::ForTrait
            } else if for_type {
                ImplFilter::ForType
            } else {
                ImplFilter::All
            };
            let blanket = get_bool("blanket");
            let all_crates = get_bool("all_crates");
            let limit = get_usize("limit")?.unwrap_or(20);
            BatchOp::Impls {
                target,
                filter,
                blanket,
                all_crates,
                limit,
            }
        }
        "calls" | "calls in" | "calls_in" | "calls-in" | "calls out" | "calls_out"
        | "calls-out" | "callers" | "callees" => {
            let dir = match cmd {
                "calls in" | "calls_in" | "calls-in" => BatchCallDir::In,
                "calls out" | "calls_out" | "calls-out" | "callees" => BatchCallDir::Out,
                "callers" => match get_str("dir").or_else(|| get_str("direction")) {
                    None => BatchCallDir::In,
                    Some(d) => match d.trim().to_ascii_lowercase().as_str() {
                        "in" => BatchCallDir::In,
                        "out" => BatchCallDir::Out,
                        other => {
                            return Err(err(format!(
                                "invalid calls direction `{other}` (expected `in` or `out`)"
                            )));
                        }
                    },
                },
                _ => {
                    let d = get_str("dir")
                        .or_else(|| get_str("direction"))
                        .ok_or_else(|| {
                            err("`calls` requires `dir` (`\"in\"` or `\"out\"`)".to_owned())
                        })?;
                    match d.trim().to_ascii_lowercase().as_str() {
                        "in" => BatchCallDir::In,
                        "out" => BatchCallDir::Out,
                        other => {
                            return Err(err(format!(
                                "invalid calls direction `{other}` (expected `in` or `out`)"
                            )));
                        }
                    }
                }
            };
            let target =
                get_str("target").ok_or_else(|| err("`calls` requires `target`".to_owned()))?;
            let limit = get_usize("limit")?.unwrap_or(20);
            BatchOp::Calls { dir, target, limit }
        }
        "outline" => {
            let target = get_str("target")
                .or_else(|| get_str("file"))
                .ok_or_else(|| err("`outline` requires `target`".to_owned()))?;
            let pub_only = get_bool("pub_only");
            BatchOp::Outline { target, pub_only }
        }
        "impact" => {
            let target =
                get_str("target").ok_or_else(|| err("`impact` requires `target`".to_owned()))?;
            let depth = get_usize("depth")?.unwrap_or(2);
            let limit = get_usize("limit")?.unwrap_or(20);
            BatchOp::Impact {
                target,
                depth,
                limit,
            }
        }
        other => {
            return Err(err(format!(
                "unsupported batch command `{other}` (expected one of: symbols, def, hover, refs, impls, calls, outline, impact)"
            )));
        }
    };

    Ok(BatchReq {
        id: req_id,
        max_bytes,
        op,
    })
}

fn split_cli_line(line: &str) -> Result<Vec<String>, String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    let mut token_started = false;

    for ch in line.chars() {
        if escaped {
            cur.push(ch);
            escaped = false;
            token_started = true;
            continue;
        }
        if in_single {
            if ch == '\'' {
                in_single = false;
            } else {
                cur.push(ch);
            }
            continue;
        }
        if in_double {
            match ch {
                '\\' => escaped = true,
                '"' => in_double = false,
                _ => cur.push(ch),
            }
            continue;
        }
        match ch {
            '\\' => {
                escaped = true;
                token_started = true;
            }
            '\'' => {
                in_single = true;
                token_started = true;
            }
            '"' => {
                in_double = true;
                token_started = true;
            }
            c if c.is_whitespace() => {
                if token_started {
                    out.push(std::mem::take(&mut cur));
                    token_started = false;
                }
            }
            c => {
                cur.push(c);
                token_started = true;
            }
        }
    }
    if in_single || in_double {
        return Err("unterminated quote in batch command".to_owned());
    }
    if escaped {
        return Err("trailing backslash in batch command".to_owned());
    }
    if token_started {
        out.push(cur);
    }
    Ok(out)
}

fn parse_cli_tokens(
    tokens: &[String],
    req_id: Option<Value>,
    default_max_bytes: usize,
) -> Result<BatchReq, (String, Option<Value>, usize)> {
    let mut max_bytes = default_max_bytes;
    let err = |m: String, mb: usize| (m, req_id.clone(), mb);
    if tokens.is_empty() {
        return Err(err("empty batch command".to_owned(), max_bytes));
    }

    // Allow optional leading `--max-bytes <N>` before the subcommand.
    let mut idx = 0usize;
    while idx < tokens.len() {
        if tokens[idx] == "--max-bytes" {
            let v = tokens
                .get(idx + 1)
                .ok_or_else(|| err("missing value for --max-bytes".to_owned(), max_bytes))?;
            max_bytes = v
                .parse()
                .map_err(|_| err(format!("invalid --max-bytes `{v}`"), max_bytes))?;
            idx += 2;
        } else if let Some(v) = tokens[idx].strip_prefix("--max-bytes=") {
            max_bytes = v
                .parse()
                .map_err(|_| err(format!("invalid --max-bytes `{v}`"), max_bytes))?;
            idx += 1;
        } else {
            break;
        }
    }
    if idx >= tokens.len() {
        return Err(err("missing batch subcommand".to_owned(), max_bytes));
    }

    let cmd = tokens[idx].to_ascii_lowercase();
    let rest = &tokens[idx + 1..];

    let mut pos: Vec<String> = Vec::new();
    let mut docs = false;
    let mut workspace_only = false;
    let mut for_trait = false;
    let mut for_type = false;
    let mut blanket = false;
    let mut all_crates = false;
    let mut pub_only = false;
    let mut kind: Option<String> = None;
    let mut limit: Option<usize> = None;
    let mut depth: Option<usize> = None;

    let mut i = 0usize;
    while i < rest.len() {
        let tok = rest[i].as_str();
        match tok {
            "--docs" => docs = true,
            "--workspace-only" => workspace_only = true,
            "--for-trait" => for_trait = true,
            "--for-type" => for_type = true,
            "--blanket" => blanket = true,
            "--all-crates" => all_crates = true,
            "--pub-only" => pub_only = true,
            "--kind" => {
                let v = rest
                    .get(i + 1)
                    .ok_or_else(|| err("missing value for --kind".to_owned(), max_bytes))?;
                kind = Some(v.clone());
                i += 1;
            }
            "--limit" => {
                let v = rest
                    .get(i + 1)
                    .ok_or_else(|| err("missing value for --limit".to_owned(), max_bytes))?;
                limit = Some(
                    v.parse()
                        .map_err(|_| err(format!("invalid --limit `{v}`"), max_bytes))?,
                );
                i += 1;
            }
            "--depth" => {
                let v = rest
                    .get(i + 1)
                    .ok_or_else(|| err("missing value for --depth".to_owned(), max_bytes))?;
                depth = Some(
                    v.parse()
                        .map_err(|_| err(format!("invalid --depth `{v}`"), max_bytes))?,
                );
                i += 1;
            }
            "--max-bytes" => {
                let v = rest
                    .get(i + 1)
                    .ok_or_else(|| err("missing value for --max-bytes".to_owned(), max_bytes))?;
                max_bytes = v
                    .parse()
                    .map_err(|_| err(format!("invalid --max-bytes `{v}`"), max_bytes))?;
                i += 1;
            }
            other if other.starts_with("--kind=") => {
                kind = Some(other["--kind=".len()..].to_owned());
            }
            other if other.starts_with("--limit=") => {
                let v = &other["--limit=".len()..];
                limit = Some(
                    v.parse()
                        .map_err(|_| err(format!("invalid --limit `{v}`"), max_bytes))?,
                );
            }
            other if other.starts_with("--depth=") => {
                let v = &other["--depth=".len()..];
                depth = Some(
                    v.parse()
                        .map_err(|_| err(format!("invalid --depth `{v}`"), max_bytes))?,
                );
            }
            other if other.starts_with("--max-bytes=") => {
                let v = &other["--max-bytes=".len()..];
                max_bytes = v
                    .parse()
                    .map_err(|_| err(format!("invalid --max-bytes `{v}`"), max_bytes))?;
            }
            other if other.starts_with('-') => {
                return Err(err(format!("unknown flag `{other}`"), max_bytes));
            }
            other => pos.push(other.to_owned()),
        }
        i += 1;
    }

    let op = match cmd.as_str() {
        "symbols" => {
            if pos.len() != 1 {
                return Err(err(
                    "`symbols` expects exactly 1 positional argument: <query>".to_owned(),
                    max_bytes,
                ));
            }
            BatchOp::Symbols {
                query: pos.remove(0),
                workspace_only,
                limit: limit.unwrap_or(20),
            }
        }
        "def" => {
            if pos.len() != 1 {
                return Err(err(
                    "`def` expects exactly 1 positional argument: <target>".to_owned(),
                    max_bytes,
                ));
            }
            BatchOp::Def {
                target: pos.remove(0),
                docs,
            }
        }
        "hover" => {
            if pos.len() != 1 {
                return Err(err(
                    "`hover` expects exactly 1 positional argument: <target>".to_owned(),
                    max_bytes,
                ));
            }
            BatchOp::Def {
                target: pos.remove(0),
                docs: true,
            }
        }
        "refs" => {
            if pos.len() != 1 {
                return Err(err(
                    "`refs` expects exactly 1 positional argument: <target>".to_owned(),
                    max_bytes,
                ));
            }
            BatchOp::Refs {
                target: pos.remove(0),
                kind,
                limit: limit.unwrap_or(20),
            }
        }
        "impls" => {
            if pos.len() != 1 {
                return Err(err(
                    "`impls` expects exactly 1 positional argument: <target>".to_owned(),
                    max_bytes,
                ));
            }
            if for_trait && for_type {
                return Err(err(
                    "`impls` cannot pass both --for-trait and --for-type".to_owned(),
                    max_bytes,
                ));
            }
            let filter = if for_trait {
                ImplFilter::ForTrait
            } else if for_type {
                ImplFilter::ForType
            } else {
                ImplFilter::All
            };
            BatchOp::Impls {
                target: pos.remove(0),
                filter,
                blanket,
                all_crates,
                limit: limit.unwrap_or(20),
            }
        }
        "calls" => {
            if pos.len() != 2 {
                return Err(err(
                    "`calls` expects 2 positional arguments: <in|out> <target>".to_owned(),
                    max_bytes,
                ));
            }
            let dir = match pos[0].to_ascii_lowercase().as_str() {
                "in" => BatchCallDir::In,
                "out" => BatchCallDir::Out,
                other => {
                    return Err(err(
                        format!("invalid calls direction `{other}` (expected `in` or `out`)"),
                        max_bytes,
                    ));
                }
            };
            BatchOp::Calls {
                dir,
                target: pos.remove(1),
                limit: limit.unwrap_or(20),
            }
        }
        "outline" => {
            if pos.len() != 1 {
                return Err(err(
                    "`outline` expects exactly 1 positional argument: <target>".to_owned(),
                    max_bytes,
                ));
            }
            BatchOp::Outline {
                target: pos.remove(0),
                pub_only,
            }
        }
        "impact" => {
            if pos.len() != 1 {
                return Err(err(
                    "`impact` expects exactly 1 positional argument: <target>".to_owned(),
                    max_bytes,
                ));
            }
            BatchOp::Impact {
                target: pos.remove(0),
                depth: depth.unwrap_or(2),
                limit: limit.unwrap_or(20),
            }
        }
        other => {
            return Err(err(
                format!(
                    "unsupported batch command `{other}` (expected one of: symbols, def, hover, refs, impls, calls, outline, impact)"
                ),
                max_bytes,
            ));
        }
    };

    Ok(BatchReq {
        id: req_id,
        max_bytes,
        op,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_batch_json_and_cli_lines() {
        let r1 = parse_batch_line(
            r#"{"id":"q1","cmd":"impact","target":"helper_fn","depth":3,"limit":10}"#,
            4096,
        )
        .unwrap();
        assert_eq!(r1.id, Some(json!("q1")));
        assert_eq!(r1.max_bytes, 4096);
        assert!(matches!(
            r1.op,
            BatchOp::Impact {
                depth: 3,
                limit: 10,
                ..
            }
        ));

        let r2 = parse_batch_line("calls in core_a::helper_fn --limit 5", 4096).unwrap();
        assert!(matches!(
            r2.op,
            BatchOp::Calls {
                dir: BatchCallDir::In,
                limit: 5,
                ..
            }
        ));

        let r3 = parse_batch_line(r#"["def","core_a::Robot","--docs"]"#, 4096).unwrap();
        assert!(matches!(r3.op, BatchOp::Def { docs: true, .. }));

        assert!(parse_batch_line("{not valid json", 4096).is_err());
        assert!(parse_batch_line("unknown_cmd foo", 4096).is_err());

        // `op` alias + compact parameter aliases (`filter`, `callers`, `callees`, `rsym_*`).
        let r_op_imp = parse_batch_line(
            r#"{"id":"op1","op":"impact","target":"helper_fn","depth":3,"limit":15}"#,
            8192,
        )
        .unwrap();
        assert_eq!(r_op_imp.id, Some(json!("op1")));
        assert!(matches!(
            r_op_imp.op,
            BatchOp::Impact {
                depth: 3,
                limit: 15,
                ..
            }
        ));

        let r_op_def =
            parse_batch_line(r#"{"op":"def","target":"core_a::Robot","docs":true}"#, 8192).unwrap();
        assert!(matches!(r_op_def.op, BatchOp::Def { docs: true, .. }));

        let r_op_refs = parse_batch_line(
            r#"{"op":"refs","target":"helper_fn","kind":"call","limit":25}"#,
            8192,
        )
        .unwrap();
        assert!(matches!(
            r_op_refs.op,
            BatchOp::Refs {
                kind: Some(ref k),
                limit: 25,
                ..
            } if k == "call"
        ));

        let r_op_impls = parse_batch_line(
            r#"{"op":"impls","target":"Speak","for_trait":true,"blanket":true,"all_crates":true,"limit":12}"#,
            8192,
        )
        .unwrap();
        assert!(matches!(
            r_op_impls.op,
            BatchOp::Impls {
                filter: ImplFilter::ForTrait,
                blanket: true,
                all_crates: true,
                limit: 12,
                ..
            }
        ));

        let r_op_filter = parse_batch_line(
            r#"{"op":"rsym_impls","target":"Robot","filter":"for_type"}"#,
            8192,
        )
        .unwrap();
        assert!(matches!(
            r_op_filter.op,
            BatchOp::Impls {
                filter: ImplFilter::ForType,
                ..
            }
        ));

        let r_op_callers =
            parse_batch_line(r#"{"op":"callers","target":"helper_fn","limit":7}"#, 8192).unwrap();
        assert!(matches!(
            r_op_callers.op,
            BatchOp::Calls {
                dir: BatchCallDir::In,
                limit: 7,
                ..
            }
        ));

        let r_op_callees = parse_batch_line(
            r#"{"op":"callers","direction":"out","target":"helper_fn"}"#,
            8192,
        )
        .unwrap();
        assert!(matches!(
            r_op_callees.op,
            BatchOp::Calls {
                dir: BatchCallDir::Out,
                ..
            }
        ));

        let r_op_outline = parse_batch_line(
            r#"{"op":"outline","target":"src/lib.rs","pub_only":true}"#,
            8192,
        )
        .unwrap();
        assert!(matches!(
            r_op_outline.op,
            BatchOp::Outline { pub_only: true, .. }
        ));

        assert!(parse_batch_line(r#"{"target":"foo"}"#, 4096).is_err());
        assert!(
            parse_batch_line(
                r#"{"op":"impls","target":"Foo","for_trait":true,"for_type":true}"#,
                4096
            )
            .is_err()
        );
        assert!(
            parse_batch_line(r#"{"op":"impls","target":"Foo","filter":"bogus"}"#, 4096).is_err()
        );
    }
}
