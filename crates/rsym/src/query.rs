//! Shared semantic query execution, input validation, and error/non-unique helpers unified
//! across single-shot CLI commands (`main.rs`) and stdin multi-query `batch.rs`.

use std::io;
use std::path::{Path, PathBuf};

use rsym_resolve::{
    GlobalDefId, HoverInfo, ImplFilter, ImplInfo, IncomingCallsReport, NESTED_FN_LOCAL_DEF,
    NavEngine, OutgoingCallsReport, OutlineNode, RefsReport, ResolutionConfidence, ResolvedDef,
    SymbolHit, is_synthetic_local_def,
};
use serde_json::Value;

use crate::agent::{
    MIN_AGENT_MAX_BYTES, OutputFormat, ResolvedTarget, TargetSpec, attach_req_id,
    build_ambiguous_json, build_stale_json, build_unresolved_detail_json, filter_and_sort_impls,
    filter_refs_report_in_place, merge_incomplete, rel_path, resolve_target,
};
use crate::impact::{ImpactBudget, ImpactReport, compute_impact_with_budget};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CallDir {
    In,
    Out,
}

/// Validate `--max-bytes` consistently across `main.rs` and `batch.rs`.
pub fn validate_max_bytes(max_bytes: usize) -> Result<(), String> {
    if max_bytes > 0 && max_bytes < MIN_AGENT_MAX_BYTES {
        return Err(format!(
            "--max-bytes must be 0 (unlimited) or >= {MIN_AGENT_MAX_BYTES}"
        ));
    }
    Ok(())
}

/// Validate `--kind` filter for `rsym refs` consistently across `main.rs` and `batch.rs`.
pub fn validate_refs_kind(kind: Option<&str>) -> Result<(), String> {
    if let Some(k) = kind
        && !matches!(k, "call" | "type" | "import" | "read" | "write")
    {
        return Err(format!(
            "invalid --kind `{k}` (expected one of: call, type, import, read, write)"
        ));
    }
    Ok(())
}

/// Human-readable diagnostic detail when lazy `mmap` shard lookup fails.
pub fn missing_shard_detail(engine: &NavEngine) -> String {
    match engine.last_missing_shard() {
        Some((_, path)) => format!("missing shard at {}", path.display()),
        None => "one or more required crate shards could not be mapped".to_owned(),
    }
}

/// Format a non-unique [`ResolvedTarget`] into a compact single-line agent JSON envelope.
#[cold]
pub fn format_non_unique_agent_json(
    non_unique: ResolvedTarget,
    snap: &str,
    is_fresh: bool,
    ws_root: &str,
    base_incomplete: &[String],
    req_id: Option<&Value>,
    max_bytes: usize,
) -> String {
    match non_unique {
        ResolvedTarget::StaleHandle { expected, actual } => attach_req_id(
            build_stale_json(&expected, &actual, "snapshot handle mismatch", max_bytes),
            req_id,
            max_bytes,
        ),
        ResolvedTarget::Ambiguous { candidates, .. } => attach_req_id(
            build_ambiguous_json(
                snap,
                is_fresh,
                ws_root,
                &candidates,
                base_incomplete,
                max_bytes,
            ),
            req_id,
            max_bytes,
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
                    max_bytes,
                ),
                req_id,
                max_bytes,
            )
        }
        ResolvedTarget::Unique { .. } => unreachable!(),
    }
}

/// Shared `symbols` execution returning `(hits, was_limited)`.
pub fn exec_symbols(
    engine: &NavEngine,
    query: &str,
    workspace_only: bool,
    eff_limit: usize,
) -> (Vec<SymbolHit>, bool) {
    let req_limit = if eff_limit == 0 {
        0
    } else {
        eff_limit.saturating_add(1)
    };
    let mut hits = engine.search_symbols(query, workspace_only, req_limit);
    let was_limited = eff_limit > 0 && hits.len() > eff_limit;
    if was_limited {
        hits.truncate(eff_limit);
    }
    (hits, was_limited)
}

pub enum DefQueryOutcome {
    Found {
        resolution: &'static str,
        info: HoverInfo,
    },
    PositionNotFound {
        msg: String,
    },
    NonUnique(ResolvedTarget),
}

/// Shared `def` / `hover` execution for all 4 addressing modes.
pub fn exec_def(
    engine: &NavEngine,
    spec: &TargetSpec,
    include_docs: bool,
) -> io::Result<DefQueryOutcome> {
    if let TargetSpec::Position {
        ref file,
        line,
        col,
    } = *spec
    {
        return match engine.hover(file, line, col)? {
            Some(info) => Ok(DefQueryOutcome::Found {
                resolution: "unique",
                info,
            }),
            None => Ok(DefQueryOutcome::PositionNotFound {
                msg: format!("no definition found at {}:{}:{}", file.display(), line, col),
            }),
        };
    }
    match resolve_target(engine, spec)? {
        ResolvedTarget::Unique {
            def, resolution, ..
        } => {
            let gid = GlobalDefId {
                crate_id: def.crate_id,
                local_def: def.local_def,
            };
            let info = engine
                .hover_for_def(gid, include_docs)
                .unwrap_or(HoverInfo {
                    def,
                    doc: None,
                    container: None,
                    instantiated_type: None,
                    span: None,
                });
            Ok(DefQueryOutcome::Found { resolution, info })
        }
        other => Ok(DefQueryOutcome::NonUnique(other)),
    }
}

pub enum RefsQueryOutcome {
    Report(RefsReport),
    NonUnique(ResolvedTarget),
}

/// Shared `refs` execution with pre-filter limit handling, `--kind` filtering, and optional
/// structured [`rsym_resolve::SearchEvidence`] collection (`explain = true`).
pub fn exec_refs(
    engine: &NavEngine,
    spec: &TargetSpec,
    kind: Option<&str>,
    eff_limit: usize,
    include_snippets: bool,
    explain: bool,
) -> io::Result<RefsQueryOutcome> {
    let search_limit = if kind.is_some() { 0 } else { eff_limit };
    let mut report = match spec {
        TargetSpec::Position { file, line, col } => engine.find_refs_opts_explain(
            file,
            *line,
            *col,
            search_limit,
            include_snippets,
            explain,
        )?,
        _ => match resolve_target(engine, spec)? {
            ResolvedTarget::Unique { def, .. } => {
                let gid = GlobalDefId {
                    crate_id: def.crate_id,
                    local_def: def.local_def,
                };
                engine.find_refs_for_def_opts_explain(
                    gid,
                    search_limit,
                    include_snippets,
                    explain,
                )?
            }
            other => return Ok(RefsQueryOutcome::NonUnique(other)),
        },
    };
    filter_refs_report_in_place(&mut report, kind, eff_limit);
    Ok(RefsQueryOutcome::Report(report))
}

pub enum ImplsQueryOutcome {
    Resolved {
        target: Option<ResolvedDef>,
        impls: Vec<ImplInfo>,
        resolution: &'static str,
        confidence: Option<ResolutionConfidence>,
        was_limited: bool,
        ext_omitted: usize,
    },
    NonUnique(ResolvedTarget),
}

/// Shared `impls` execution with workspace-first sorting, blanket/ext filtering, and limit enforcement.
#[allow(clippy::too_many_arguments)]
pub fn exec_impls(
    engine: &NavEngine,
    spec: &TargetSpec,
    filter: ImplFilter,
    include_blanket: bool,
    all_crates: bool,
    eff_limit: usize,
    format: OutputFormat,
    ws_root: &str,
) -> io::Result<ImplsQueryOutcome> {
    let (resolved_target, raw_list, resolution, confidence) = match spec {
        TargetSpec::Bare(sym) if format != OutputFormat::Agent => {
            (None, engine.find_impls(sym, filter, 0), "unique", None)
        }
        _ => match resolve_target(engine, spec)? {
            ResolvedTarget::Unique {
                def,
                resolution,
                confidence,
            } => {
                let list = if is_synthetic_local_def(def.local_def) {
                    Vec::new()
                } else {
                    let gid = GlobalDefId {
                        crate_id: def.crate_id,
                        local_def: def.local_def,
                    };
                    engine.find_impls_for_def(gid, filter, include_blanket, 0)
                };
                (Some(def), list, resolution, Some(confidence))
            }
            other => return Ok(ImplsQueryOutcome::NonUnique(other)),
        },
    };

    let (mut impls, ext_omitted) = filter_and_sort_impls(
        raw_list,
        ws_root,
        resolved_target.as_ref(),
        filter,
        format,
        all_crates,
    );
    let was_limited = eff_limit > 0 && impls.len() > eff_limit;
    if was_limited {
        impls.truncate(eff_limit);
    }
    Ok(ImplsQueryOutcome::Resolved {
        target: resolved_target,
        impls,
        resolution,
        confidence,
        was_limited,
        ext_omitted,
    })
}

pub enum CallsQueryOutcome {
    In {
        target_def: ResolvedDef,
        target_conf: ResolutionConfidence,
        report: IncomingCallsReport,
    },
    Out {
        target_def: ResolvedDef,
        target_conf: ResolutionConfidence,
        report: OutgoingCallsReport,
        was_limited: bool,
    },
    NonUnique(ResolvedTarget),
}

/// Shared `calls in` / `calls out` execution (handling nested functions uniformly).
pub fn exec_calls(
    engine: &NavEngine,
    dir: CallDir,
    spec: &TargetSpec,
    eff_limit: usize,
) -> io::Result<CallsQueryOutcome> {
    let fetch_lim = if eff_limit == 0 {
        0
    } else {
        eff_limit.saturating_add(1)
    };
    let (target_def, target_conf) = match resolve_target(engine, spec)? {
        ResolvedTarget::Unique {
            def, confidence, ..
        } => (def, confidence),
        other => return Ok(CallsQueryOutcome::NonUnique(other)),
    };
    let gid = GlobalDefId {
        crate_id: target_def.crate_id,
        local_def: target_def.local_def,
    };
    match dir {
        CallDir::In => {
            let report = if target_def.local_def == NESTED_FN_LOCAL_DEF {
                match spec {
                    TargetSpec::Position { file, line, col } => engine
                        .incoming_calls_report_for_nested_at_position(
                            file,
                            *line,
                            *col,
                            &target_def,
                            eff_limit,
                        )?,
                    _ => IncomingCallsReport {
                        calls: Vec::new(),
                        truncated: false,
                        incomplete: Vec::new(),
                    },
                }
            } else {
                engine.incoming_calls_report_for_def_with_overlay(gid, None, eff_limit)?
            };
            Ok(CallsQueryOutcome::In {
                target_def,
                target_conf,
                report,
            })
        }
        CallDir::Out => {
            let mut report = if target_def.local_def == NESTED_FN_LOCAL_DEF {
                engine.outgoing_calls_report_for_nested_def(&target_def, fetch_lim)?
            } else {
                engine.outgoing_calls_report_for_def_with_overlay(gid, None, None, fetch_lim)?
            };
            let was_limited = report.truncated || (eff_limit > 0 && report.calls.len() > eff_limit);
            if eff_limit > 0 && report.calls.len() > eff_limit {
                report.calls.truncate(eff_limit);
            }
            Ok(CallsQueryOutcome::Out {
                target_def,
                target_conf,
                report,
                was_limited,
            })
        }
    }
}

/// Shared `outline` execution returning `(label, nodes)`.
pub fn exec_outline(
    engine: &NavEngine,
    target: &str,
    resolved_path: &Path,
    pub_only: bool,
    ws_root: &str,
) -> io::Result<(String, Vec<OutlineNode>)> {
    let is_file = target.ends_with(".rs") || resolved_path.is_file();
    let nodes = if is_file {
        engine.outline_file(resolved_path, pub_only)?
    } else {
        engine.outline_crate(target, pub_only)?
    };
    let label = if is_file {
        rel_path(ws_root, &resolved_path.to_string_lossy())
    } else {
        target.to_owned()
    };
    Ok((label, nodes))
}

pub enum ImpactQueryOutcome {
    Report(ImpactReport),
    NonUnique(ResolvedTarget),
}

/// Shared single-target `impact` execution with compute budget support.
pub fn exec_impact(
    engine: &NavEngine,
    spec: &TargetSpec,
    depth: usize,
    eff_limit: usize,
    budget: ImpactBudget,
) -> io::Result<ImpactQueryOutcome> {
    let (target_def, target_conf) = match resolve_target(engine, spec)? {
        ResolvedTarget::Unique {
            def, confidence, ..
        } => (def, confidence),
        other => return Ok(ImpactQueryOutcome::NonUnique(other)),
    };
    let report = compute_impact_with_budget(
        engine,
        spec,
        &target_def,
        target_conf,
        depth,
        eff_limit,
        budget,
    )?;
    Ok(ImpactQueryOutcome::Report(report))
}

/// Resolve a relative file path against `ws_root` when not found relative to CWD.
pub fn normalize_rel_to_ws(path: PathBuf, ws_root: &str) -> PathBuf {
    if path.is_relative() && !path.exists() && !ws_root.is_empty() {
        let cand = Path::new(ws_root).join(&path);
        if cand.exists() {
            return cand;
        }
    }
    path
}
