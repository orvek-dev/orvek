#!/usr/bin/env python3
"""
Unified Scorecard v2 Generator for rsym.

Aggregates JSON outputs from all 6 quantitative yardsticks:
  1. `bench/conformance/results.json`             (rust-analyzer `$0` Conformance Suite)
  2. `bench/results/corpus_scip_parity.json`      (SCIP Differential Oracle: Go-to-Def + Find-Refs)
  3. `bench/results/corpus_masked_completion.json` (Zero-Oracle Masked Completion)
  4. `bench/results/stats_*.json`                 (`rsym --json stats` Self-Introspection)
  5. `bench/results/git_replay.json`              (Incremental Git Replay Stability, optional)
  6. `bench/results/agent_nav_bench.json`         (AI Coding Agent CLI `rsym` vs `rg`, optional)

Outputs:
  - `bench/results/scorecard.json` (machine-readable unified snapshot + Before -> After deltas)
  - `docs/SCORECARD.md`            (auto-generated Markdown dashboard with Unicode progress bars,
                                    guardrail status badges, per-repo tables, Top-10 Pareto,
                                    and apples-to-apples agent/corpus summaries)
"""

from __future__ import annotations

import argparse
import glob
import html as html_lib
import json
import os
import platform
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BENCH_DIR = str(Path(__file__).resolve().parent)
REPO_ROOT = str(Path(__file__).resolve().parent.parent)
RESULTS_DIR = os.path.join(REPO_ROOT, "bench", "results")
DEFAULT_CONFORMANCE_PATH = os.path.join(REPO_ROOT, "bench", "conformance", "results.json")
DEFAULT_SCIP_PATH = os.path.join(RESULTS_DIR, "corpus_scip_parity.json")
DEFAULT_COMPLETION_PATH = os.path.join(RESULTS_DIR, "corpus_masked_completion.json")
DEFAULT_STATS_GLOB = os.path.join(RESULTS_DIR, "stats_*.json")
DEFAULT_GIT_REPLAY_PATH = os.path.join(RESULTS_DIR, "git_replay.json")
DEFAULT_AGENT_NAV_PATH = os.path.join(RESULTS_DIR, "agent_nav_bench.json")
DEFAULT_AGENT_E2E_PATH = os.path.join(RESULTS_DIR, "agent_e2e_ab.json")
DEFAULT_RA_REF_PATH = os.path.join(RESULTS_DIR, "parity_macos_arm64.json")
DEFAULT_HOLDOUT_SCIP_PATH = os.path.join(RESULTS_DIR, "holdout_scip_parity.json")
DEFAULT_HOLDOUT_COMPLETION_PATH = os.path.join(RESULTS_DIR, "holdout_masked_completion.json")
DEFAULT_HOLDOUT_STATS_GLOB = os.path.join(RESULTS_DIR, "holdout_stats_*.json")
DEFAULT_APPSTACK_SCIP_PATH = os.path.join(RESULTS_DIR, "appstack_scip_parity.json")
DEFAULT_APPSTACK_COMPLETION_PATH = os.path.join(RESULTS_DIR, "appstack_masked_completion.json")
DEFAULT_APPSTACK_STATS_GLOB = os.path.join(RESULTS_DIR, "appstack_stats_*.json")
DEFAULT_ALL_FEATURES_SCIP_PATH = os.path.join(RESULTS_DIR, "all_features_scip_parity.json")
DEFAULT_ALL_FEATURES_COMPLETION_PATH = os.path.join(RESULTS_DIR, "all_features_masked_completion.json")
DEFAULT_ALL_FEATURES_STATS_GLOB = os.path.join(RESULTS_DIR, "all_features_stats_*.json")
DEFAULT_REFACTOR_BENCH_PATH = os.path.join(RESULTS_DIR, "refactor_compile_bench.json")
DEFAULT_BROKEN_SYNTAX_BENCH_PATH = os.path.join(RESULTS_DIR, "broken_syntax_bench.json")
DEFAULT_PROC_MACRO_COMPARE_PATH = os.path.join(RESULTS_DIR, "proc_macro_compare.json")
DEFAULT_BIN_DIR = os.path.join(REPO_ROOT, "target", "release")
DEFAULT_SCORECARD_JSON = os.path.join(RESULTS_DIR, "scorecard.json")
DEFAULT_SCORECARD_MD = os.path.join(REPO_ROOT, "docs", "SCORECARD.md")
DEFAULT_PAGES_DIR = os.path.join(REPO_ROOT, "docs", "scorecard")
DEFAULT_CORPORA_DIR = os.environ.get("RSYM_CORPORA_DIR") or str(Path(REPO_ROOT).parent / "rsym-corpora")
DEFAULT_RA_ROOT = (
    os.environ.get("RSYM_RA_ROOT")
    or os.environ.get("RSYM_BENCH_RA_ROOT")
    or str(Path(REPO_ROOT).parent / "rust-analyzer")
)
DEFAULT_HISTORY_CANDIDATES: list[tuple[str, str]] = []

_LOCAL_ABS_PATH_RE = re.compile(
    r"(?:file://)?/(?:Users|Volumes|home)/[^\s\"'`,;)\]}>]+|[A-Za-z]:\\Users\\[^\s\"'`,;)\]}>]+"
)
_PATH_LIKE_KEYS = frozenset(
    {
        "rsym_bin",
        "rsym_lsp_bin",
        "lsp_bin",
        "ra_bin",
        "ra_source_root",
        "workspace_root",
        "ws_root",
        "world_path",
        "shards_dir",
        "project_root",
        "proc_macro_target_dir",
        "repo_path",
        "scip_file",
        "bin_dir",
        "baseline",
        "baseline_path",
        "source_file",
    }
)


def sanitize_output_path(
    value: str | None,
    *,
    repo_root: str = REPO_ROOT,
    corpora_dir: str = DEFAULT_CORPORA_DIR,
    ra_root: str = DEFAULT_RA_ROOT,
) -> str | None:
    """Convert local filesystem paths or file:// URIs into portable relative/logical labels."""
    if value is None:
        return None
    s = str(value)
    if not s:
        return s
    if s.startswith("catalog:"):
        rest = sanitize_output_path(
            s[len("catalog:") :], repo_root=repo_root, corpora_dir=corpora_dir, ra_root=ra_root
        )
        return f"catalog:{rest}"
    if s.startswith("file://"):
        rest = sanitize_output_path(
            s[len("file://") :], repo_root=repo_root, corpora_dir=corpora_dir, ra_root=ra_root
        )
        return f"file://{rest}"
    if not os.path.isabs(s) and not s.startswith("/") and not re.match(r"^[A-Za-z]:[\\/]", s):
        return s.replace("\\", "/")

    def _rel_under(path_str: str, root_str: str) -> str | None:
        if not root_str:
            return None
        for p_c, r_c in (
            (os.path.abspath(path_str), os.path.abspath(root_str)),
            (os.path.realpath(path_str), os.path.realpath(root_str)),
        ):
            try:
                if os.path.commonpath([p_c, r_c]) == r_c:
                    rel = os.path.relpath(p_c, r_c).replace(os.sep, "/")
                    return "." if rel == "." else rel
            except ValueError:
                continue
        return None

    rel_repo = _rel_under(s, repo_root)
    if rel_repo is not None:
        return rel_repo
    rel_corp = _rel_under(s, corpora_dir)
    if rel_corp is not None:
        return "<corpora>" if rel_corp == "." else f"<corpora>/{rel_corp}"
    rel_ra = _rel_under(s, ra_root)
    if rel_ra is not None:
        return "<rust-analyzer>" if rel_ra == "." else f"<rust-analyzer>/{rel_ra}"
    if "/.cache/rsym/" in s:
        return "<cache>/rsym/" + s.split("/.cache/rsym/", 1)[1].replace(os.sep, "/")
    # Recognize sibling external corpora layouts even if serialized on another machine
    for marker, prefix in (("/holdout/", "<corpora>/holdout/"), ("/appstack/", "<corpora>/appstack/"), ("/.cargo-targets/", "<corpora>/.cargo-targets/"), ("/.scip-cache/", "<corpora>/.scip-cache/"), ("/.rsym-worlds/", "<corpora>/.rsym-worlds/")):
        if marker in s:
            return prefix + s.split(marker, 1)[1].replace(os.sep, "/")
    base = os.path.basename(s.replace("\\", "/").rstrip("/"))
    return base or "<path>"


def sanitize_output_tree(obj: Any) -> Any:
    """Recursively scrub local machine absolute paths before writing JSON/HTML outputs."""
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if isinstance(v, str) and (
                k in _PATH_LIKE_KEYS
                or (k == "path" and (os.path.isabs(v) or v.startswith("/") or bool(re.match(r"^[A-Za-z]:[\\/]", v))))
            ):
                out[k] = sanitize_output_path(v)
            else:
                out[k] = sanitize_output_tree(v)
        return out
    if isinstance(obj, list):
        return [sanitize_output_tree(x) for x in obj]
    if isinstance(obj, str) and _LOCAL_ABS_PATH_RE.search(obj):
        return _LOCAL_ABS_PATH_RE.sub(lambda m: sanitize_output_path(m.group(0)) or "<path>", obj)
    return obj
CORE_GUARDRAIL_IDS = frozenset(
    {
        "goto_def_wrong_target",
        "find_refs_silent_miss",
        "goto_def_p95_latency",
        "scip_zero_oob",
        "masked_completion_p95_latency",
        "disk_immutability",
        "lsp_peak_phys_footprint",
        "conformance_accounting",
    }
)

# Guardrail targets (engineering soundness, honesty, latency & memory bars)
GUARDRAIL_MAX_WRONG_TARGET_RATE = 0.01       # <= 1.0% wrong Go-to-Def targets
GUARDRAIL_MAX_SILENT_MISS_SYM_RATE = 0.05    # <= 5.0% symbols with silent ref misses
GUARDRAIL_MAX_PHYS_FOOTPRINT_MB = 35.0       # <= 35 MiB LSP physical footprint (tightened from 100 MiB)
GUARDRAIL_MAX_BIN_SIZE_MB = 12.0             # <= 12 MiB release binary size (rsym & rsym-lsp)
GUARDRAIL_MAX_DEF_P95_MS = 50.0              # <= 50 ms Go-to-Def P95
GUARDRAIL_MAX_COMP_P95_MS = 100.0            # <= 100 ms Masked Completion P95
GUARDRAIL_MIN_REPLAY_CONSISTENCY_PCT = 98.0  # >= 98.0% incremental-vs-cold consistency
GUARDRAIL_MAX_REPLAY_DIDSAVE_P95_MS = 40.0   # <= 40 ms .rs-only didSave P95
GUARDRAIL_MAX_REPLAY_IDLE_PHYS_MB = 15.0     # <= 15 MiB 30s post-idle phys reclaim
GUARDRAIL_MIN_AGENT_MICRO_F1 = 0.90          # >= 90.0% AI agent CLI micro F1
GUARDRAIL_MIN_AGENT_TOKEN_RED = 0.50         # >= 50.0% token reduction vs fair rg


def render_bar(rate: float, width: int = 10) -> str:
    clamped = max(0.0, min(1.0, float(rate)))
    filled = int(round(clamped * width))
    return "[" + ("█" * filled) + ("░" * (width - filled)) + "]"


def fmt_pct(rate: float, decimals: int = 1) -> str:
    return f"{float(rate) * 100.0:.{decimals}f}%"


def load_json_opt(path: str) -> dict[str, Any] | None:
    if not path or not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Flexible Adapter for `rsym --json stats` (`bench/results/stats_*.json`)
# ---------------------------------------------------------------------------


def _first_present(d: dict[str, Any], *keys: str, default: Any = None) -> Any:
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def normalize_stats_artifact(path: str, raw: dict[str, Any]) -> dict[str, Any]:
    """
    Normalize `rsym --json stats` output (schema_version 1 from stats-dev #11)
    into a consistent record, computing all rates directly from exact counts.
    """
    fname = os.path.basename(path)
    repo_label = (
        fname.removeprefix("all_features_stats_")
        .removeprefix("appstack_stats_")
        .removeprefix("holdout_stats_")
        .removeprefix("corpus_stats_")
        .removeprefix("stats_")
        .removesuffix(".json")
    )
    data = raw.get("data") if isinstance(raw.get("data"), dict) else raw

    world = data.get("world") if isinstance(data.get("world"), dict) else {}
    scope = data.get("scope") if isinstance(data.get("scope"), dict) else data
    types = data.get("types") or {}
    calls = data.get("calls") or {}
    paths = data.get("paths") or {}
    telemetry = data.get("telemetry") if isinstance(data.get("telemetry"), dict) else raw

    t_total = int(types.get("total", 0) or 0)
    t_known = int(types.get("known", 0) or 0)
    t_partial = int(types.get("partially_unknown", 0) or 0)
    t_unknown = int(types.get("unknown", max(0, t_total - t_known - t_partial)) or 0)
    if t_total == 0 and (t_known + t_partial + t_unknown) > 0:
        t_total = t_known + t_partial + t_unknown
    t_known_rate = round(t_known / t_total, 6) if t_total > 0 else round(float(types.get("known_pct", 0.0)) / 100.0, 6)

    c_tot = int(calls.get("total", 0) or 0)
    c_res = int(calls.get("resolved", 0) or 0)
    c_rate = round(c_res / c_tot, 6) if c_tot > 0 else round(float(calls.get("resolved_pct", 0.0)) / 100.0, 6)

    p_tot = int(paths.get("total", 0) or 0)
    p_res = int(paths.get("resolved", 0) or 0)
    p_rate = round(p_res / p_tot, 6) if p_tot > 0 else round(float(paths.get("resolved_pct", 0.0)) / 100.0, 6)

    fields_obj = paths.get("field_accesses") or {}
    f_tot = int(fields_obj.get("total", 0) or 0)
    f_res = int(fields_obj.get("resolved", 0) or 0)
    f_rate = round(f_res / f_tot, 6) if f_tot > 0 else round(float(fields_obj.get("resolved_pct", 0.0)) / 100.0, 6)

    raw_failures = data.get("failures") or []
    failures: list[dict[str, Any]] = []
    for item in raw_failures:
        if not isinstance(item, dict):
            continue
        reason = str(item.get("reason", "unknown"))
        count = int(item.get("count", 0) or 0)
        samps: list[str] = []
        for s in item.get("samples") or []:
            if isinstance(s, str):
                samps.append(s)
            elif isinstance(s, dict):
                f_s = s.get("file", "")
                l_s = s.get("line", "")
                sn_s = str(s.get("snippet") or "").strip().replace("|", "\\|").replace("`", "'")[:64]
                loc = f"{repo_label}/{f_s}:{l_s}"
                samps.append(f"`{loc}` — `{sn_s}`" if sn_s else f"`{loc}`")
        failures.append({"reason": reason, "count": count, "samples": samps})

    elapsed_ms = float(
        _first_present(telemetry, "elapsed_ms", default=raw.get("elapsed_ms", 0.0)) or 0.0
    )
    peak_rss_mb = float(
        _first_present(telemetry, "peak_rss_mb", "rss_mb", "maxrss_mb", default=raw.get("rss_mb", 0.0))
        or 0.0
    )
    phys_mb = float(
        _first_present(telemetry, "peak_phys_mb", "phys_mb", default=raw.get("phys_mb", 0.0))
        or 0.0
    )

    return {
        "repo": repo_label,
        "source_file": sanitize_output_path(path),
        "workspace_root": sanitize_output_path(str(world.get("workspace_root") or data.get("workspace_root") or "")) or repo_label,
        "crates": int(_first_present(scope, "crates_analyzed", "ws_crates", default=world.get("ws_crates", 0)) or 0),
        "files": int(_first_present(scope, "files_analyzed", "ws_files", default=world.get("ws_files", 0)) or 0),
        "functions": int(_first_present(scope, "functions_analyzed", "ws_fns", default=world.get("ws_fns", 0)) or 0),
        "skipped_bodies": int(scope.get("functions_skipped_oversized", 0) or 0),
        "tier1_invocations": int(telemetry.get("tier1_invocations", 0) or 0),
        "tier2_invocations": int(telemetry.get("tier2_invocations", 0) or 0),
        "types": {
            "total": t_total,
            "known": t_known,
            "partially_unknown": t_partial,
            "unknown": t_unknown,
            "known_rate": t_known_rate,
        },
        "calls": {"resolved": c_res, "total": c_tot, "resolved_rate": c_rate},
        "paths": {"resolved": p_res, "total": p_tot, "resolved_rate": p_rate},
        "fields": {"resolved": f_res, "total": f_tot, "resolved_rate": f_rate},
        "elapsed_ms": round(elapsed_ms, 2),
        "peak_rss_mb": round(peak_rss_mb, 2),
        "phys_mb": round(phys_mb, 2),
        "failures_total": int(data.get("failures_total", sum(f["count"] for f in failures)) or 0),
        "failures": failures,
    }


def aggregate_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {"repos_count": 0, "repos": [], "pareto": []}
    tot_crates = sum(r["crates"] for r in records)
    tot_files = sum(r["files"] for r in records)
    tot_fns = sum(r["functions"] for r in records)
    t_tot = sum(r["types"]["total"] for r in records)
    t_known = sum(r["types"]["known"] for r in records)
    t_part = sum(r["types"]["partially_unknown"] for r in records)
    t_unk = sum(r["types"]["unknown"] for r in records)
    c_res = sum(r["calls"]["resolved"] for r in records)
    c_tot = sum(r["calls"]["total"] for r in records)
    p_res = sum(r["paths"]["resolved"] for r in records)
    p_tot = sum(r["paths"]["total"] for r in records)
    f_res = sum(r["fields"]["resolved"] for r in records)
    f_tot = sum(r["fields"]["total"] for r in records)

    fail_counts: Counter[str] = Counter()
    fail_samples: dict[str, list[str]] = defaultdict(list)
    for r in records:
        for f in r["failures"]:
            reason = f["reason"]
            fail_counts[reason] += f["count"]
            for s in f["samples"]:
                if len(fail_samples[reason]) < 3 and s not in fail_samples[reason]:
                    fail_samples[reason].append(s)

    total_fail_events = sum(r.get("failures_total", 0) for r in records) or sum(fail_counts.values())
    pareto = []
    for reason, cnt in fail_counts.most_common(20):
        pareto.append(
            {
                "reason": reason,
                "count": cnt,
                "share": round(cnt / total_fail_events, 6) if total_fail_events else 0.0,
                "samples": fail_samples[reason],
            }
        )

    return {
        "repos_count": len(records),
        "crates": tot_crates,
        "files": tot_files,
        "functions": tot_fns,
        "types": {
            "total": t_tot,
            "known": t_known,
            "partially_unknown": t_part,
            "unknown": t_unk,
            "known_rate": round(t_known / t_tot, 6) if t_tot else 0.0,
        },
        "calls": {
            "resolved": c_res,
            "total": c_tot,
            "resolved_rate": round(c_res / c_tot, 6) if c_tot else 0.0,
        },
        "paths": {
            "resolved": p_res,
            "total": p_tot,
            "resolved_rate": round(p_res / p_tot, 6) if p_tot else 0.0,
        },
        "fields": {
            "resolved": f_res,
            "total": f_tot,
            "resolved_rate": round(f_res / f_tot, 6) if f_tot else 0.0,
        },
        "max_peak_rss_mb": max((r["peak_rss_mb"] for r in records), default=0.0),
        "max_peak_phys_mb": max((r["phys_mb"] for r in records), default=0.0),
        "total_failure_events": total_fail_events,
        "pareto": pareto,
        "repos": records,
    }


# ---------------------------------------------------------------------------
# Guardrails & Cross-Yardstick Pareto
# ---------------------------------------------------------------------------


def measure_binary_sizes(bin_dir: str | None) -> dict[str, Any] | None:
    """Measure release binary sizes (`rsym` and `rsym-lsp`) in MiB when present."""
    if not bin_dir or not os.path.isdir(bin_dir):
        return None
    sizes: dict[str, float] = {}
    for name in ("rsym", "rsym-lsp"):
        p = os.path.join(bin_dir, name)
        if os.path.isfile(p):
            sizes[name] = round(os.path.getsize(p) / (1024.0 * 1024.0), 2)
    if not sizes:
        return None
    return {
        "bin_dir": sanitize_output_path(bin_dir),
        "rsym_mb": sizes.get("rsym"),
        "rsym_lsp_mb": sizes.get("rsym-lsp"),
        "max_mb": round(max(sizes.values()), 2),
    }


def evaluate_guardrails(
    conformance: dict[str, Any] | None,
    scip: dict[str, Any] | None,
    completion: dict[str, Any] | None,
    git_replay: dict[str, Any] | None = None,
    agent_nav: dict[str, Any] | None = None,
    binary_sizes: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    guardrails: list[dict[str, Any]] = []

    if scip:
        gd = scip["summary"]["goto_def"]
        fr = scip["summary"]["find_refs"]
        wt_rate = float(gd["wrong_target_rate"])
        guardrails.append(
            {
                "id": "goto_def_wrong_target",
                "name": "Go-to-Def Wrong-Target Rate (Soundness)",
                "threshold": f"<= {fmt_pct(GUARDRAIL_MAX_WRONG_TARGET_RATE, 1)}",
                "measured": f"{fmt_pct(wt_rate, 2)} ({gd['wrong_target_count']}/{gd['total_sampled']})",
                "value": wt_rate,
                "status": "PASS" if wt_rate <= GUARDRAIL_MAX_WRONG_TARGET_RATE else "FAIL",
            }
        )
        sm_rate = float(fr["silent_miss_symbol_rate"])
        guardrails.append(
            {
                "id": "find_refs_silent_miss",
                "name": "Find-Refs Silent Miss Rate (Honesty)",
                "threshold": f"<= {fmt_pct(GUARDRAIL_MAX_SILENT_MISS_SYM_RATE, 1)} symbols",
                "measured": (
                    f"{fmt_pct(sm_rate, 1)} syms ({fr['silent_miss_symbols']}/{fr['total_sampled']}), "
                    f"{fmt_pct(fr['silent_miss_occ_rate'], 1)} occs ({fr['silent_miss_fn_count']}/{fr['total_gt_refs']})"
                ),
                "value": sm_rate,
                "status": "PASS" if sm_rate <= GUARDRAIL_MAX_SILENT_MISS_SYM_RATE else "FAIL",
            }
        )
        def_p95 = float(gd["max_p95_ms"])
        guardrails.append(
            {
                "id": "goto_def_p95_latency",
                "name": "Go-to-Def Max P95 Latency",
                "threshold": f"<= {GUARDRAIL_MAX_DEF_P95_MS:.0f} ms",
                "measured": f"{def_p95:.1f} ms",
                "value": def_p95,
                "status": "PASS" if def_p95 <= GUARDRAIL_MAX_DEF_P95_MS else "FAIL",
            }
        )
        total_oob = sum(int(r.get("corpus_stats", {}).get("oob_occurrences_skipped", 0)) for r in scip.get("repos", []))
        total_raw = sum(int(r.get("corpus_stats", {}).get("total_raw_occurrences", 0)) for r in scip.get("repos", []))
        guardrails.append(
            {
                "id": "scip_zero_oob",
                "name": "SCIP Coordinate Freshness / Zero OOB",
                "threshold": "0 OOB occurrences",
                "measured": f"{total_oob} OOB of {total_raw:,} occurrences",
                "value": total_oob,
                "status": "PASS" if total_oob == 0 else "FAIL",
            }
        )

    if completion:
        comp_p95 = float(completion["summary"]["overall"]["max_p95_ms"])
        guardrails.append(
            {
                "id": "masked_completion_p95_latency",
                "name": "Masked Completion Max P95 Latency",
                "threshold": f"<= {GUARDRAIL_MAX_COMP_P95_MS:.0f} ms",
                "measured": f"{comp_p95:.1f} ms",
                "value": comp_p95,
                "status": "PASS" if comp_p95 <= GUARDRAIL_MAX_COMP_P95_MS else "FAIL",
            }
        )
        all_verified = all(
            r["metrics"].get("disk_hashes_verified", 0) == r["metrics"].get("files_touched", -1)
            for r in completion.get("repos", [])
        )
        total_files_checked = sum(r["metrics"].get("disk_hashes_verified", 0) for r in completion.get("repos", []))
        guardrails.append(
            {
                "id": "disk_immutability",
                "name": "Masked Completion Disk Immutability",
                "threshold": "0 files mutated",
                "measured": f"0 mutated ({total_files_checked} files SHA-256 verified)",
                "value": 0 if all_verified else 1,
                "status": "PASS" if all_verified else "FAIL",
            }
        )

    # Combined peak LSP physical footprint
    phys_vals = []
    if scip:
        phys_vals.append(float(scip["summary"]["goto_def"].get("max_server_phys_mb", 0.0)))
    if completion:
        phys_vals.append(float(completion["summary"].get("max_server_phys_mb", 0.0)))
    if phys_vals:
        max_phys = max(phys_vals)
        guardrails.append(
            {
                "id": "lsp_peak_phys_footprint",
                "name": "LSP Max Physical Footprint (Memory)",
                "threshold": f"<= {GUARDRAIL_MAX_PHYS_FOOTPRINT_MB:.0f} MiB",
                "measured": f"{max_phys:.1f} MiB",
                "value": max_phys,
                "status": "PASS" if max_phys <= GUARDRAIL_MAX_PHYS_FOOTPRINT_MB else "FAIL",
            }
        )

    if conformance:
        s = conformance.get("summary") or {}
        u_tot = int(s.get("upstream_total", 0))
        in_sc = int(s.get("in_scope", 0))
        passed = int(s.get("passed", 0))
        failed = int(s.get("failed", 0))
        oos = int(s.get("out_of_scope", 0))
        skip = int(s.get("skipped_harness", 0))
        acct_ok = (passed + failed == in_sc) and (in_sc + oos + skip == u_tot) and u_tot > 0
        guardrails.append(
            {
                "id": "conformance_accounting",
                "name": "Conformance Honest Accounting Invariant",
                "threshold": "pass+fail==in_scope && in+oos+skip==upstream",
                "measured": f"{passed}+{failed}=={in_sc}; {in_sc}+{oos}+{skip}=={u_tot}",
                "value": 1 if acct_ok else 0,
                "status": "PASS" if acct_ok else "FAIL",
            }
        )

    if git_replay:
        crashes = int(git_replay.get("crashes", 0) or 0)
        lsp_errs = int(git_replay.get("lsp_errors", 0) or 0)
        guardrails.append(
            {
                "id": "git_replay_stability",
                "name": "Incremental Git Replay Stability",
                "threshold": "0 crashes, 0 LSP errors",
                "measured": f"{crashes} crashes, {lsp_errs} LSP errors ({git_replay.get('commits_replayed', 0)} commits)",
                "value": crashes + lsp_errs,
                "status": "PASS" if (crashes == 0 and lsp_errs == 0) else "FAIL",
            }
        )
        cons_pct_raw = git_replay.get("consistency_pct")
        cons_m = int(git_replay.get("consistency_matched", 0) or 0)
        cons_c = int(git_replay.get("consistency_checked", 0) or 0)
        if cons_pct_raw is None or cons_c == 0:
            guardrails.append(
                {
                    "id": "git_replay_consistency",
                    "name": "Incremental vs Cold Parity Consistency",
                    "threshold": f">= {GUARDRAIL_MIN_REPLAY_CONSISTENCY_PCT:.1f}%",
                    "measured": "N/A (0 probes)",
                    "value": None,
                    "status": "N/A",
                }
            )
        else:
            cons_pct = float(cons_pct_raw)
            guardrails.append(
                {
                    "id": "git_replay_consistency",
                    "name": "Incremental vs Cold Parity Consistency",
                    "threshold": f">= {GUARDRAIL_MIN_REPLAY_CONSISTENCY_PCT:.1f}%",
                    "measured": f"{cons_pct:.1f}% ({cons_m}/{cons_c})",
                    "value": round(cons_pct / 100.0, 6),
                    "status": "PASS" if cons_pct >= GUARDRAIL_MIN_REPLAY_CONSISTENCY_PCT else "FAIL",
                }
            )
        has_split_schema = isinstance(git_replay.get("real_rs_only_didsave_ms"), dict)
        legacy_blended = (not has_split_schema) and int(
            git_replay.get("body_edit_replay_count", 0) or 0
        ) > 0
        real_ds = git_replay.get("real_rs_only_didsave_ms") or {}
        soak_ds = git_replay.get("synthetic_body_edit_didsave_ms") or {}
        soak_n = int(soak_ds.get("count", git_replay.get("body_edit_replay_count", 0)) or 0)
        soak_p95_raw = soak_ds.get("p95", git_replay.get("body_edit_didsave_p95_ms"))
        real_n = int(real_ds.get("count", git_replay.get("rs_only_commits", 0)) or 0)
        real_p95_raw = (
            real_ds.get("p95")
            if has_split_schema
            else (None if legacy_blended else git_replay.get("rs_only_didsave_p95_ms"))
        )
        if soak_n > 0 and soak_p95_raw is not None:
            soak_p95 = float(soak_p95_raw)
            real_note = (
                f"; real `.rs`-only commits P95 {float(real_p95_raw):.1f} ms ({real_n} commits)"
                if real_n > 0 and real_p95_raw is not None
                else ""
            )
            guardrails.append(
                {
                    "id": "git_replay_didsave_p95",
                    "name": "Incremental Body-Edit Soak `didSave` P95 Latency",
                    "threshold": f"<= {GUARDRAIL_MAX_REPLAY_DIDSAVE_P95_MS:.0f} ms",
                    "measured": f"{soak_p95:.1f} ms ({soak_n} synthetic body edits{real_note})",
                    "value": soak_p95,
                    "status": "PASS" if soak_p95 <= GUARDRAIL_MAX_REPLAY_DIDSAVE_P95_MS else "FAIL",
                }
            )
        elif legacy_blended and git_replay.get("rs_only_didsave_p95_ms") is not None:
            blended_p95 = float(git_replay["rs_only_didsave_p95_ms"])
            guardrails.append(
                {
                    "id": "git_replay_didsave_p95",
                    "name": "Incremental Blended `didSave` P95 Latency (Legacy Schema)",
                    "threshold": f"<= {GUARDRAIL_MAX_REPLAY_DIDSAVE_P95_MS:.0f} ms",
                    "measured": f"{blended_p95:.1f} ms (legacy blended: {real_n} real + {soak_n} synthetic edits)",
                    "value": blended_p95,
                    "status": "PASS" if blended_p95 <= GUARDRAIL_MAX_REPLAY_DIDSAVE_P95_MS else "FAIL",
                }
            )
        elif real_p95_raw is None or real_n == 0:
            guardrails.append(
                {
                    "id": "git_replay_didsave_p95",
                    "name": "Incremental `.rs`-Only `didSave` P95 Latency (Real Commits)",
                    "threshold": f"<= {GUARDRAIL_MAX_REPLAY_DIDSAVE_P95_MS:.0f} ms",
                    "measured": "N/A (0 `.rs`-only commits)",
                    "value": None,
                    "status": "N/A",
                }
            )
        else:
            ds_p95 = float(real_p95_raw)
            guardrails.append(
                {
                    "id": "git_replay_didsave_p95",
                    "name": "Incremental `.rs`-Only `didSave` P95 Latency (Real Commits)",
                    "threshold": f"<= {GUARDRAIL_MAX_REPLAY_DIDSAVE_P95_MS:.0f} ms",
                    "measured": f"{ds_p95:.1f} ms ({real_n} real commits)",
                    "value": ds_p95,
                    "status": "PASS" if ds_p95 <= GUARDRAIL_MAX_REPLAY_DIDSAVE_P95_MS else "FAIL",
                }
            )
        idle_phys = git_replay.get("idle_phys_mb")
        if idle_phys is not None:
            idle_val = float(idle_phys)
            guardrails.append(
                {
                    "id": "git_replay_idle_phys",
                    "name": "Incremental Replay Post-Idle Phys Reclaim (30s)",
                    "threshold": f"<= {GUARDRAIL_MAX_REPLAY_IDLE_PHYS_MB:.0f} MiB",
                    "measured": f"{idle_val:.1f} MiB",
                    "value": idle_val,
                    "status": "PASS" if idle_val <= GUARDRAIL_MAX_REPLAY_IDLE_PHYS_MB else "FAIL",
                }
            )

    if agent_nav:
        an_sum = agent_nav.get("summary") or {}
        rsym_an = an_sum.get("rsym") or {}
        rg = an_sum.get("rg") or {}
        f1_v = float(rsym_an.get("micro_f1", 0.0) or 0.0)
        guardrails.append(
            {
                "id": "agent_nav_micro_f1",
                "name": "AI Agent CLI Micro F1 (`rsym --format agent`)",
                "threshold": f">= {fmt_pct(GUARDRAIL_MIN_AGENT_MICRO_F1, 0)}",
                "measured": f"{fmt_pct(f1_v)} vs rg {fmt_pct(float(rg.get('micro_f1', 0.0) or 0.0))} ({an_sum.get('tasks', 0)} tasks)",
                "value": f1_v,
                "status": "PASS" if f1_v >= GUARDRAIL_MIN_AGENT_MICRO_F1 else "FAIL",
            }
        )
        tok_red = float(an_sum.get("token_reduction_pct", 0.0) or 0.0)
        guardrails.append(
            {
                "id": "agent_nav_token_reduction",
                "name": "AI Agent CLI Token Reduction vs Fair `rg`",
                "threshold": f">= {fmt_pct(GUARDRAIL_MIN_AGENT_TOKEN_RED, 0)}",
                "measured": f"{fmt_pct(tok_red)} ({rsym_an.get('total_tokens', 0):,} vs {rg.get('total_tokens', 0):,} tok, {an_sum.get('snr_multiplier_vs_rg', 0.0):.2f}x SNR)",
                "value": tok_red,
                "status": "PASS" if tok_red >= GUARDRAIL_MIN_AGENT_TOKEN_RED else "FAIL",
            }
        )
        ac = an_sum.get("agent_contract") or {}
        ac_p = int(ac.get("passed", 0) or 0)
        ac_t = int(ac.get("total", 0) or 0)
        guardrails.append(
            {
                "id": "agent_nav_contract",
                "name": "AI Agent Contract Honesty (JSON / Budget / Fields)",
                "threshold": "100.0%",
                "measured": f"{ac_p}/{ac_t} ({fmt_pct(ac_p / ac_t if ac_t else 0.0)})",
                "value": round(ac_p / ac_t, 6) if ac_t else 0.0,
                "status": "PASS" if (ac_t > 0 and ac_p == ac_t) else "FAIL",
            }
        )

    if binary_sizes and binary_sizes.get("max_mb") is not None:
        max_bin = float(binary_sizes["max_mb"])
        parts_bin = []
        if binary_sizes.get("rsym_mb") is not None:
            parts_bin.append(f"rsym {binary_sizes['rsym_mb']:.2f} MiB")
        if binary_sizes.get("rsym_lsp_mb") is not None:
            parts_bin.append(f"rsym-lsp {binary_sizes['rsym_lsp_mb']:.2f} MiB")
        guardrails.append(
            {
                "id": "release_binary_size",
                "name": "Release Binary Size (`rsym` & `rsym-lsp`)",
                "threshold": f"<= {GUARDRAIL_MAX_BIN_SIZE_MB:.1f} MiB",
                "measured": f"{', '.join(parts_bin)} (max {max_bin:.2f} MiB)",
                "value": max_bin,
                "status": "PASS" if max_bin <= GUARDRAIL_MAX_BIN_SIZE_MB else "FAIL",
            }
        )

    return guardrails


def build_top10_pareto(
    stats_agg: dict[str, Any],
    conformance: dict[str, Any] | None,
    scip: dict[str, Any] | None,
    completion: dict[str, Any] | None,
) -> dict[str, Any]:
    """
    Build primary Top-10 Pareto from `rsym stats` FailureReasons (when available),
    plus a cross-yardstick bottleneck list from conformance + SCIP + completion failures.
    """
    stats_top10 = stats_agg.get("pareto", [])[:10]

    cross_items: list[dict[str, Any]] = []

    # Conformance failure reasons
    if conformance:
        conf_reasons: Counter[str] = Counter()
        for feat, fdata in (conformance.get("features") or {}).items():
            for tag, cnt in (fdata.get("failure_reasons") or {}).items():
                conf_reasons[f"conformance:{feat}:{tag}"] += int(cnt)
        for k, cnt in conf_reasons.most_common(10):
            cross_items.append({"source": "conformance", "bucket": k, "count": cnt, "sample": ""})

    # SCIP Go-to-Def & Find-Refs top failure categories by kind
    if scip:
        def_unres_by_kind: Counter[str] = Counter()
        def_wrong_by_kind: Counter[str] = Counter()
        def_samples: dict[str, str] = {}
        ref_silent_by_kind: Counter[str] = Counter()
        ref_fp_by_kind: Counter[str] = Counter()
        ref_samples: dict[str, str] = {}

        for r in scip.get("repos", []):
            rname = r["name"]
            for k, kd in (r["goto_def"].get("by_kind") or {}).items():
                def_unres_by_kind[k] += int(kd.get("honest_unresolved", 0))
                def_wrong_by_kind[k] += int(kd.get("wrong_target", 0))
            for ex in r["goto_def"].get("top_failures", {}).get("honest_unresolved", []):
                key = f"scip_def_unresolved:{ex.get('kind', 'Other')}"
                if key not in def_samples:
                    def_samples[key] = f"{rname}/{ex['file']}:{ex['line']} `{ex['token']}`"
            for ex in r["goto_def"].get("top_failures", {}).get("wrong_target", []):
                key = f"scip_def_wrong_target:{ex.get('kind', 'Other')}"
                if key not in def_samples:
                    def_samples[key] = f"{rname}/{ex['file']}:{ex['line']} `{ex['token']}`"

            for k, kd in (r["find_refs"].get("by_kind") or {}).items():
                ref_silent_by_kind[k] += int(kd.get("silent_miss_symbols", 0))
                ref_fp_by_kind[k] += int(kd.get("fp", 0))
            for ex in r["find_refs"].get("top_failures", {}).get("silent_miss", []):
                key = f"scip_refs_silent_miss:{ex.get('kind', 'Other')}"
                if key not in ref_samples:
                    ref_samples[key] = f"{rname}/{ex['file']}:{ex['line']} `{ex['token']}` (missed {ex['fn']})"
            for ex in r["find_refs"].get("top_failures", {}).get("false_positive", []):
                key = f"scip_refs_fp:{ex.get('kind', 'Other')}"
                if key not in ref_samples:
                    ref_samples[key] = f"{rname}/{ex['file']}:{ex['line']} `{ex['token']}` (+{ex['fp_count']} FP)"

        for k, cnt in def_unres_by_kind.most_common(5):
            if cnt > 0:
                bk = f"scip_def_unresolved:{k}"
                cross_items.append({"source": "scip_def", "bucket": bk, "count": cnt, "sample": def_samples.get(bk, "")})
        for k, cnt in def_wrong_by_kind.most_common(3):
            if cnt > 0:
                bk = f"scip_def_wrong_target:{k}"
                cross_items.append({"source": "scip_def", "bucket": bk, "count": cnt, "sample": def_samples.get(bk, "")})
        for k, cnt in ref_silent_by_kind.most_common(5):
            if cnt > 0:
                bk = f"scip_refs_silent_miss:{k}"
                cross_items.append({"source": "scip_refs", "bucket": bk, "count": cnt, "sample": ref_samples.get(bk, "")})
        for k, cnt in ref_fp_by_kind.most_common(3):
            if cnt > 0:
                bk = f"scip_refs_fp:{k}"
                cross_items.append({"source": "scip_refs", "bucket": bk, "count": cnt, "sample": ref_samples.get(bk, "")})

    if completion:
        for mode in ("dot", "path"):
            s = completion["summary"][mode]
            misses = int(s["total"]) - int(s["hit_all"])
            if misses > 0:
                sample = ""
                for r in completion.get("repos", []):
                    ms = r["metrics"].get("top_misses", {}).get(mode, [])
                    if ms:
                        ex = ms[0]
                        sample = f"{r['name']}/{ex['file']}:{ex['line']} `{ex['target']}` (ret={ex['returned_count']})"
                        break
                cross_items.append(
                    {
                        "source": "masked_completion",
                        "bucket": f"completion_{mode}_miss",
                        "count": misses,
                        "sample": sample,
                    }
                )

    cross_items.sort(key=lambda x: (-x["count"], x["bucket"]))
    return {
        "stats_failure_reasons_top10": stats_top10,
        "cross_yardstick_top10": cross_items[:10],
    }


# ---------------------------------------------------------------------------
# Baseline Delta Computation (`--baseline <old_scorecard.json>`)
# ---------------------------------------------------------------------------


def fmt_delta_pp(cur_rate: float, base_rate: float, decimals: int = 1) -> str:
    diff = (float(cur_rate) - float(base_rate)) * 100.0
    if abs(diff) < (0.5 * (10 ** (-decimals))):
        return f"0.{'0' * decimals}pp"
    sign = "+" if diff > 0 else ""
    return f"{sign}{diff:.{decimals}f}pp"


def fmt_delta_float(cur: float, base: float, decimals: int = 3) -> str:
    diff = float(cur) - float(base)
    if abs(diff) < (0.5 * (10 ** (-decimals))):
        return f"0.{'0' * decimals}"
    sign = "+" if diff > 0 else ""
    return f"{sign}{diff:.{decimals}f}"


def fmt_delta_int(cur: int, base: int) -> str:
    diff = int(cur) - int(base)
    if diff == 0:
        return "0"
    return f"+{diff:,}" if diff > 0 else f"{diff:,}"


def fmt_delta_count_pct(cur: int, base: int | None) -> str:
    if base is None:
        return "—"
    diff = int(cur) - int(base)
    if base == 0:
        return "0" if cur == 0 else f"+{cur:,} (new)"
    pct = (diff / base) * 100.0
    sign = "+" if diff > 0 else ""
    return f"{sign}{diff:,} ({sign}{pct:.1f}%)"


def fmt_guardrail_transition(before_status: str | None, after_status: str) -> str:
    if not before_status:
        return f"— → {badge(after_status)}"
    trans = f"{badge(before_status)} → {badge(after_status)}"
    if before_status != after_status:
        return f"**{trans}**"
    return trans


def compute_deltas(sc: dict[str, Any], baseline: dict[str, Any], baseline_path: str) -> dict[str, Any]:
    """Compute exact machine-readable deltas between `sc` (after) and `baseline` (before)."""
    out: dict[str, Any] = {
        "baseline_path": sanitize_output_path(baseline_path),
        "baseline_generated_at": baseline.get("generated_at", "unknown"),
        "baseline_rsym_version": baseline.get("rsym_version", "unknown"),
    }

    # Guardrail transitions
    base_guards = {g["id"]: g for g in (baseline.get("guardrails") or []) if isinstance(g, dict) and "id" in g}
    transitions = []
    for g in sc.get("guardrails") or []:
        bg = base_guards.get(g["id"])
        transitions.append(
            {
                "id": g["id"],
                "name": g["name"],
                "before_status": bg["status"] if bg else None,
                "after_status": g["status"],
                "before_measured": bg["measured"] if bg else None,
                "after_measured": g["measured"],
                "before_value": bg["value"] if bg else None,
                "after_value": g["value"],
            }
        )
    out["guardrail_transitions"] = transitions

    # Conformance deltas
    cur_conf = sc.get("conformance")
    base_conf = baseline.get("conformance")
    if cur_conf and base_conf:
        cs, bs = cur_conf["summary"], base_conf["summary"]
        by_feat = {}
        b_feats = base_conf.get("features") or {}
        for feat, fd in (cur_conf.get("features") or {}).items():
            bfd = b_feats.get(feat)
            if bfd:
                by_feat[feat] = {
                    "pass_rate_delta": round(float(fd["pass_rate"]) - float(bfd["pass_rate"]), 6),
                    "passed_delta": int(fd["passed"]) - int(bfd["passed"]),
                    "in_scope_delta": int(fd["in_scope"]) - int(bfd["in_scope"]),
                }
        out["conformance"] = {
            "pass_rate_delta": round(float(cs["pass_rate"]) - float(bs["pass_rate"]), 6),
            "passed_delta": int(cs["passed"]) - int(bs["passed"]),
            "in_scope_delta": int(cs["in_scope"]) - int(bs["in_scope"]),
            "by_feature": by_feat,
        }

    # SCIP parity deltas
    cur_scip = sc.get("scip_parity")
    base_scip = baseline.get("scip_parity")
    if cur_scip and base_scip:
        cgd, bgd = cur_scip["summary"]["goto_def"], base_scip["summary"]["goto_def"]
        cfr, bfr = cur_scip["summary"]["find_refs"], base_scip["summary"]["find_refs"]
        b_repos = {r["name"]: r for r in (base_scip.get("repos") or [])}
        def_by_repo = {}
        ref_by_repo = {}
        for r in cur_scip.get("repos") or []:
            br = b_repos.get(r["name"])
            if not br:
                continue
            cg, bg = r["goto_def"], br["goto_def"]
            def_by_repo[r["name"]] = {
                "exact_match_rate_delta": round(float(cg["exact_match_rate"]) - float(bg["exact_match_rate"]), 6),
                "wrong_target_rate_delta": round(float(cg["wrong_target_rate"]) - float(bg["wrong_target_rate"]), 6),
                "wrong_target_count_delta": int(cg["wrong_target_count"]) - int(bg["wrong_target_count"]),
                "honest_unresolved_rate_delta": round(float(cg["honest_unresolved_rate"]) - float(bg["honest_unresolved_rate"]), 6),
            }
            cf, bf = r["find_refs"], br["find_refs"]
            ref_by_repo[r["name"]] = {
                "micro_precision_delta": round(float(cf["micro_precision"]) - float(bf["micro_precision"]), 6),
                "micro_recall_delta": round(float(cf["micro_recall"]) - float(bf["micro_recall"]), 6),
                "micro_f1_delta": round(float(cf["micro_f1"]) - float(bf["micro_f1"]), 6),
                "macro_f1_delta": round(float(cf["macro_f1"]) - float(bf["macro_f1"]), 6),
                "silent_miss_symbols_delta": int(cf["silent_miss_symbols"]) - int(bf["silent_miss_symbols"]),
                "silent_miss_symbol_rate_delta": round(float(cf["silent_miss_symbol_rate"]) - float(bf["silent_miss_symbol_rate"]), 6),
            }
        out["scip_parity"] = {
            "goto_def": {
                "exact_match_rate_delta": round(float(cgd["exact_match_rate"]) - float(bgd["exact_match_rate"]), 6),
                "wrong_target_rate_delta": round(float(cgd["wrong_target_rate"]) - float(bgd["wrong_target_rate"]), 6),
                "wrong_target_count_delta": int(cgd["wrong_target_count"]) - int(bgd["wrong_target_count"]),
                "honest_unresolved_rate_delta": round(float(cgd["honest_unresolved_rate"]) - float(bgd["honest_unresolved_rate"]), 6),
                "by_repo": def_by_repo,
            },
            "find_refs": {
                "micro_precision_delta": round(float(cfr["micro_precision"]) - float(bfr["micro_precision"]), 6),
                "micro_recall_delta": round(float(cfr["micro_recall"]) - float(bfr["micro_recall"]), 6),
                "micro_f1_delta": round(float(cfr["micro_f1"]) - float(bfr["micro_f1"]), 6),
                "macro_f1_mean_delta": round(float(cfr["macro_f1_mean"]) - float(bfr["macro_f1_mean"]), 6),
                "silent_miss_symbols_delta": int(cfr["silent_miss_symbols"]) - int(bfr["silent_miss_symbols"]),
                "silent_miss_symbol_rate_delta": round(float(cfr["silent_miss_symbol_rate"]) - float(bfr["silent_miss_symbol_rate"]), 6),
                "silent_miss_fn_count_delta": int(cfr["silent_miss_fn_count"]) - int(bfr["silent_miss_fn_count"]),
                "by_repo": ref_by_repo,
            },
        }

    # Masked completion deltas
    cur_comp = sc.get("masked_completion")
    base_comp = baseline.get("masked_completion")
    if cur_comp and base_comp:
        def _comp_slice_delta(cs_: dict[str, Any], bs_: dict[str, Any]) -> dict[str, float]:
            return {
                "recall_at_all_delta": round(float(cs_["recall_at_all"]) - float(bs_["recall_at_all"]), 6),
                "recall_at_5_delta": round(float(cs_["recall_at_5"]) - float(bs_["recall_at_5"]), 6),
                "recall_at_1_delta": round(float(cs_["recall_at_1"]) - float(bs_["recall_at_1"]), 6),
                "mrr_delta": round(float(cs_["mrr"]) - float(bs_["mrr"]), 6),
            }

        b_repos = {r["name"]: r for r in (base_comp.get("repos") or [])}
        comp_by_repo = {}
        for r in cur_comp.get("repos") or []:
            br = b_repos.get(r["name"])
            if br:
                comp_by_repo[r["name"]] = {
                    "overall": _comp_slice_delta(r["metrics"]["overall"], br["metrics"]["overall"]),
                    "dot": _comp_slice_delta(r["metrics"]["dot"], br["metrics"]["dot"]),
                    "path": _comp_slice_delta(r["metrics"]["path"], br["metrics"]["path"]),
                }
        out["masked_completion"] = {
            "overall": _comp_slice_delta(cur_comp["summary"]["overall"], base_comp["summary"]["overall"]),
            "dot": _comp_slice_delta(cur_comp["summary"]["dot"], base_comp["summary"]["dot"]),
            "path": _comp_slice_delta(cur_comp["summary"]["path"], base_comp["summary"]["path"]),
            "by_repo": comp_by_repo,
        }

    # `rsym stats` deltas + FailureReason Pareto reductions
    cur_st = sc.get("analysis_stats")
    base_st = baseline.get("analysis_stats")
    if cur_st and base_st and cur_st.get("repos_count", 0) > 0 and base_st.get("repos_count", 0) > 0:
        b_repos = {r["repo"]: r for r in (base_st.get("repos") or [])}
        st_by_repo = {}
        for r in cur_st.get("repos") or []:
            br = b_repos.get(r["repo"])
            if br:
                st_by_repo[r["repo"]] = {
                    "types_known_rate_delta": round(float(r["types"]["known_rate"]) - float(br["types"]["known_rate"]), 6),
                    "calls_resolved_rate_delta": round(float(r["calls"]["resolved_rate"]) - float(br["calls"]["resolved_rate"]), 6),
                    "paths_resolved_rate_delta": round(float(r["paths"]["resolved_rate"]) - float(br["paths"]["resolved_rate"]), 6),
                    "fields_resolved_rate_delta": round(float(r["fields"]["resolved_rate"]) - float(br["fields"]["resolved_rate"]), 6),
                }
        base_pareto_map = {p["reason"]: int(p["count"]) for p in (base_st.get("pareto") or [])}
        pareto_deltas = {}
        for p in cur_st.get("pareto") or []:
            reason = p["reason"]
            bc = base_pareto_map.get(reason)
            if bc is not None:
                diff = int(p["count"]) - bc
                pareto_deltas[reason] = {
                    "before_count": bc,
                    "after_count": int(p["count"]),
                    "delta": diff,
                    "pct_change": round((diff / bc) * 100.0, 2) if bc > 0 else None,
                }
        c_fail_tot = int(cur_st.get("total_failure_events", 0))
        b_fail_tot = int(base_st.get("total_failure_events", 0))
        out["analysis_stats"] = {
            "types_known_rate_delta": round(float(cur_st["types"]["known_rate"]) - float(base_st["types"]["known_rate"]), 6),
            "calls_resolved_rate_delta": round(float(cur_st["calls"]["resolved_rate"]) - float(base_st["calls"]["resolved_rate"]), 6),
            "paths_resolved_rate_delta": round(float(cur_st["paths"]["resolved_rate"]) - float(base_st["paths"]["resolved_rate"]), 6),
            "fields_resolved_rate_delta": round(float(cur_st["fields"]["resolved_rate"]) - float(base_st["fields"]["resolved_rate"]), 6),
            "total_failure_events_before": b_fail_tot,
            "total_failure_events_after": c_fail_tot,
            "total_failure_events_delta": c_fail_tot - b_fail_tot,
            "by_repo": st_by_repo,
            "pareto_deltas": pareto_deltas,
        }

    # Incremental Git Replay deltas (when present in both)
    cur_gr = sc.get("git_replay")
    base_gr = baseline.get("git_replay")
    if cur_gr and base_gr:
        cur_cons = cur_gr.get("consistency_pct")
        base_cons = base_gr.get("consistency_pct")
        cur_ds = cur_gr.get("rs_only_didsave_p95_ms")
        base_ds = base_gr.get("rs_only_didsave_p95_ms")
        out["git_replay"] = {
            "consistency_pct_delta": (
                round(float(cur_cons) - float(base_cons), 2)
                if cur_cons is not None and base_cons is not None
                else None
            ),
            "rs_only_didsave_p95_ms_delta": (
                round(float(cur_ds) - float(base_ds), 2)
                if cur_ds is not None and base_ds is not None
                else None
            ),
            "crashes_delta": int(cur_gr.get("crashes", 0)) - int(base_gr.get("crashes", 0)),
        }

    # AI Agent CLI deltas (when present in both)
    cur_an = sc.get("agent_nav")
    base_an = baseline.get("agent_nav")
    if cur_an and base_an:
        cs_an, bs_an = cur_an["summary"], base_an["summary"]
        out["agent_nav"] = {
            "rsym_micro_f1_delta": round(
                float(cs_an["rsym"]["micro_f1"]) - float(bs_an["rsym"]["micro_f1"]), 6
            ),
            "token_reduction_pct_delta": round(
                float(cs_an["token_reduction_pct"]) - float(bs_an["token_reduction_pct"]), 6
            ),
            "snr_multiplier_delta": round(
                float(cs_an["snr_multiplier_vs_rg"]) - float(bs_an["snr_multiplier_vs_rg"]), 2
            ),
        }

    return out


# ---------------------------------------------------------------------------
# Markdown Renderer (`docs/SCORECARD.md`)
# ---------------------------------------------------------------------------


def badge(status: str) -> str:
    if status == "PASS":
        return "✅ PASS"
    if status == "WARN":
        return "⚠️ WARN"
    if status == "N/A":
        return "⚪ N/A"
    return "❌ FAIL"


def fmt_opt_ms(val: Any) -> str:
    if val is None:
        return "N/A"
    return f"{float(val):.1f} ms"


def fmt_wrong_with_collisions(gd: dict[str, Any]) -> str:
    raw_cnt = int(gd.get("wrong_target_count", 0) or 0)
    tot = int(gd.get("total_sampled", 0) or 0)
    raw_rate = float(gd.get("wrong_target_rate", 0.0) or 0.0)
    coll = int(gd.get("scip_ws_registry_collision_count", 0) or 0)
    base = f"**{fmt_pct(raw_rate, 2)}** ({raw_cnt}/{tot})"
    if coll > 0:
        adj_cnt = int(gd.get("wrong_target_excl_scip_collisions_count", max(0, raw_cnt - coll)))
        adj_rate = float(
            gd.get(
                "wrong_target_excl_scip_collisions_rate",
                (adj_cnt / tot) if tot else 0.0,
            )
        )
        return f"{base} [excl. {coll} SCIP ws/reg collisions: {adj_cnt}/{tot} = {fmt_pct(adj_rate, 2)}]"
    return base


def render_markdown(
    sc: dict[str, Any],
    baseline: dict[str, Any] | None = None,
    title: str | None = None,
) -> str:
    has_base = baseline is not None
    deltas = sc.get("deltas") or {}
    lines: list[str] = []
    lines.append("<!-- AUTO-GENERATED by bench/scorecard.py — DO NOT HAND-EDIT -->")
    heading = title or ("rsym Semantic Scorecard (Before → After Delta)" if has_base else "rsym Semantic Scorecard")
    lines.append(f"# {heading}")
    lines.append("")
    meta_line = (
        f"> **Generated**: `{sc['generated_at']}` | **rsym**: `{sc['rsym_version']}` | "
        f"**RA Oracle**: `{sc['ra_version']}` | **Platform**: `{sc['platform']}`"
    )
    if has_base:
        meta_line += f" | **Baseline**: `{deltas.get('baseline_generated_at', 'unknown')}`"
    lines.append(meta_line)
    prov = sc.get("run_provenance")
    if isinstance(prov, dict) and prov.get("allow_partial"):
        measured = prov.get("measured_in_this_run") or []
        not_meas = prov.get("not_measured_in_this_run") or []
        m_str = ", ".join(f"`{x}`" for x in measured) if measured else "none"
        nm_str = ", ".join(f"`{x}`" for x in not_meas) if not_meas else "none"
        lines.append(
            f"> **Partial Run (`--allow-partial`)** — **Measured in this run**: {m_str} | **Not measured in this run**: {nm_str}"
        )
    lines.append("")

    # 1. Executive Summary
    lines.append("## Executive Summary")
    lines.append("")
    if has_base:
        lines.append("| Yardstick | Progress | Score | Delta (vs Baseline) | Detail |")
        lines.append("| :--- | :---: | :---: | :---: | :--- |")
    else:
        lines.append("| Yardstick | Progress | Score | Detail |")
        lines.append("| :--- | :---: | :---: | :--- |")

    conf = sc.get("conformance")
    b_conf = (baseline or {}).get("conformance")
    if conf:
        cs = conf["summary"]
        if has_base:
            bcs = (b_conf or {}).get("summary")
            d_col = (
                f"**{fmt_delta_pp(cs['pass_rate'], bcs['pass_rate'])}** ({fmt_delta_int(cs['passed'], bcs['passed'])} pass)"
                if bcs
                else "—"
            )
            lines.append(
                f"| **RA `$0` Conformance (Overall)** | `{render_bar(cs['pass_rate'])}` | **{fmt_pct(cs['pass_rate'])}** | {d_col} | "
                f"{cs['passed']}/{cs['in_scope']} in-scope passed ({cs['out_of_scope']} out-of-scope, {cs['skipped_harness']} harness-skipped of {cs['upstream_total']} upstream) |"
            )
        else:
            lines.append(
                f"| **RA `$0` Conformance (Overall)** | `{render_bar(cs['pass_rate'])}` | **{fmt_pct(cs['pass_rate'])}** | "
                f"{cs['passed']}/{cs['in_scope']} in-scope passed ({cs['out_of_scope']} out-of-scope, {cs['skipped_harness']} harness-skipped of {cs['upstream_total']} upstream) |"
            )
    else:
        if has_base:
            lines.append("| **RA `$0` Conformance (Overall)** | `[░░░░░░░░░░]` | *pending* | — | `bench/conformance/results.json` not yet present |")
        else:
            lines.append("| **RA `$0` Conformance (Overall)** | `[░░░░░░░░░░]` | *pending* | `bench/conformance/results.json` not yet present |")

    scip = sc.get("scip_parity")
    b_scip = (baseline or {}).get("scip_parity")
    if scip:
        gd = scip["summary"]["goto_def"]
        fr = scip["summary"]["find_refs"]
        if has_base:
            bgd = ((b_scip or {}).get("summary") or {}).get("goto_def")
            bfr = ((b_scip or {}).get("summary") or {}).get("find_refs")
            d_def = (
                f"**{fmt_delta_pp(gd['exact_match_rate'], bgd['exact_match_rate'])}** (wrong **{fmt_delta_pp(gd['wrong_target_rate'], bgd['wrong_target_rate'], 2)}**)"
                if bgd
                else "—"
            )
            d_ref = (
                f"**{fmt_delta_pp(fr['micro_f1'], bfr['micro_f1'])}** (P {fmt_delta_pp(fr['micro_precision'], bfr['micro_precision'])}, silent **{fmt_delta_int(fr['silent_miss_symbols'], bfr['silent_miss_symbols'])}**)"
                if bfr
                else "—"
            )
            lines.append(
                f"| **SCIP Go-to-Def (Exact Match)** | `{render_bar(gd['exact_match_rate'])}` | **{fmt_pct(gd['exact_match_rate'])}** | {d_def} | "
                f"{gd['exact_match_count']}/{gd['total_sampled']} exact, {fmt_pct(gd['honest_unresolved_rate'])} honest-unresolved, **{fmt_pct(gd['wrong_target_rate'], 2)} wrong-target** ({scip['summary']['repos_count']} repos) |"
            )
            lines.append(
                f"| **SCIP Find-Refs (Micro F1)** | `{render_bar(fr['micro_f1'])}` | **{fmt_pct(fr['micro_f1'])}** | {d_ref} | "
                f"P={fmt_pct(fr['micro_precision'])}, R={fmt_pct(fr['micro_recall'])}, Macro F1={fmt_pct(fr['macro_f1_mean'])}; **{fr['silent_miss_symbols']}/{fr['total_sampled']}** silent-miss syms |"
            )
        else:
            lines.append(
                f"| **SCIP Go-to-Def (Exact Match)** | `{render_bar(gd['exact_match_rate'])}` | **{fmt_pct(gd['exact_match_rate'])}** | "
                f"{gd['exact_match_count']}/{gd['total_sampled']} exact, {fmt_pct(gd['honest_unresolved_rate'])} honest-unresolved, **{fmt_pct(gd['wrong_target_rate'], 2)} wrong-target** ({scip['summary']['repos_count']} repos) |"
            )
            lines.append(
                f"| **SCIP Find-Refs (Micro F1)** | `{render_bar(fr['micro_f1'])}` | **{fmt_pct(fr['micro_f1'])}** | "
                f"P={fmt_pct(fr['micro_precision'])}, R={fmt_pct(fr['micro_recall'])}, Macro F1={fmt_pct(fr['macro_f1_mean'])}; **{fr['silent_miss_symbols']}/{fr['total_sampled']}** silent-miss syms |"
            )

    comp = sc.get("masked_completion")
    b_comp = (baseline or {}).get("masked_completion")
    if comp:
        ov = comp["summary"]["overall"]
        dt = comp["summary"]["dot"]
        pt = comp["summary"]["path"]
        if has_base:
            bov = ((b_comp or {}).get("summary") or {}).get("overall")
            d_comp = (
                f"**{fmt_delta_pp(ov['recall_at_all'], bov['recall_at_all'])}** (R@5 **{fmt_delta_pp(ov['recall_at_5'], bov['recall_at_5'])}**, MRR **{fmt_delta_float(ov['mrr'], bov['mrr'])}**)"
                if bov
                else "—"
            )
            lines.append(
                f"| **Masked Completion (Recall@All)** | `{render_bar(ov['recall_at_all'])}` | **{fmt_pct(ov['recall_at_all'])}** | {d_comp} | "
                f"R@5={fmt_pct(ov['recall_at_5'])}, R@1={fmt_pct(ov['recall_at_1'])}, MRR={ov['mrr']:.3f} (dot={fmt_pct(dt['recall_at_all'])}, path={fmt_pct(pt['recall_at_all'])}) |"
            )
        else:
            lines.append(
                f"| **Masked Completion (Recall@All)** | `{render_bar(ov['recall_at_all'])}` | **{fmt_pct(ov['recall_at_all'])}** | "
                f"R@5={fmt_pct(ov['recall_at_5'])}, R@1={fmt_pct(ov['recall_at_1'])}, MRR={ov['mrr']:.3f} (dot={fmt_pct(dt['recall_at_all'])}, path={fmt_pct(pt['recall_at_all'])}) |"
            )

    st = sc.get("analysis_stats")
    b_st = (baseline or {}).get("analysis_stats")
    if st and st.get("repos_count", 0) > 0:
        if has_base:
            has_bst = b_st and b_st.get("repos_count", 0) > 0
            d_ty = f"**{fmt_delta_pp(st['types']['known_rate'], b_st['types']['known_rate'])}**" if has_bst else "—"
            d_ca = f"**{fmt_delta_pp(st['calls']['resolved_rate'], b_st['calls']['resolved_rate'])}**" if has_bst else "—"
            d_pa = f"**{fmt_delta_pp(st['paths']['resolved_rate'], b_st['paths']['resolved_rate'])}**" if has_bst else "—"
            lines.append(
                f"| **`rsym stats` Type Coverage** | `{render_bar(st['types']['known_rate'])}` | **{fmt_pct(st['types']['known_rate'])}** | {d_ty} | "
                f"{st['types']['known']:,}/{st['types']['total']:,} known ({st['types']['partially_unknown']:,} partial, {st['types']['unknown']:,} unknown across {st['functions']:,} fns) |"
            )
            lines.append(
                f"| **`rsym stats` Call/Method Resolution** | `{render_bar(st['calls']['resolved_rate'])}` | **{fmt_pct(st['calls']['resolved_rate'])}** | {d_ca} | "
                f"{st['calls']['resolved']:,}/{st['calls']['total']:,} calls resolved |"
            )
            lines.append(
                f"| **`rsym stats` Path Resolution** | `{render_bar(st['paths']['resolved_rate'])}` | **{fmt_pct(st['paths']['resolved_rate'])}** | {d_pa} | "
                f"{st['paths']['resolved']:,}/{st['paths']['total']:,} paths resolved |"
            )
        else:
            lines.append(
                f"| **`rsym stats` Type Coverage** | `{render_bar(st['types']['known_rate'])}` | **{fmt_pct(st['types']['known_rate'])}** | "
                f"{st['types']['known']:,}/{st['types']['total']:,} known ({st['types']['partially_unknown']:,} partial, {st['types']['unknown']:,} unknown across {st['functions']:,} fns) |"
            )
            lines.append(
                f"| **`rsym stats` Call/Method Resolution** | `{render_bar(st['calls']['resolved_rate'])}` | **{fmt_pct(st['calls']['resolved_rate'])}** | "
                f"{st['calls']['resolved']:,}/{st['calls']['total']:,} calls resolved |"
            )
            lines.append(
                f"| **`rsym stats` Path Resolution** | `{render_bar(st['paths']['resolved_rate'])}` | **{fmt_pct(st['paths']['resolved_rate'])}** | "
                f"{st['paths']['resolved']:,}/{st['paths']['total']:,} paths resolved |"
            )
    else:
        if has_base:
            lines.append("| **`rsym stats` Self-Introspection** | `[░░░░░░░░░░]` | *pending* | — | `bench/results/stats_*.json` not yet present |")
        else:
            lines.append("| **`rsym stats` Self-Introspection** | `[░░░░░░░░░░]` | *pending* | `bench/results/stats_*.json` not yet present |")

    gr = sc.get("git_replay")
    b_gr = (baseline or {}).get("git_replay")
    if gr:
        cons_pct_raw = gr.get("consistency_pct")
        cons_rate = (float(cons_pct_raw) / 100.0) if cons_pct_raw is not None else None
        has_split_schema = isinstance(gr.get("real_rs_only_didsave_ms"), dict)
        legacy_blended = (not has_split_schema) and int(gr.get("body_edit_replay_count", 0) or 0) > 0
        real_ds = gr.get("real_rs_only_didsave_ms") or {}
        soak_ds = gr.get("synthetic_body_edit_didsave_ms") or {}
        real_n = int(real_ds.get("count", gr.get("rs_only_commits", 0)) or 0)
        real_p95_raw = (
            real_ds.get("p95")
            if has_split_schema
            else (None if legacy_blended else gr.get("rs_only_didsave_p95_ms"))
        )
        soak_n = int(soak_ds.get("count", gr.get("body_edit_replay_count", 0)) or 0)
        soak_p95_raw = soak_ds.get("p95", gr.get("body_edit_didsave_p95_ms"))
        ds_parts: list[str] = []
        if legacy_blended and gr.get("rs_only_didsave_p95_ms") is not None:
            ds_parts.append(
                f"legacy blended didSave P95 {float(gr['rs_only_didsave_p95_ms']):.1f}ms ({real_n} real + {soak_n} synthetic)"
            )
        else:
            if real_p95_raw is not None and real_n > 0:
                ds_parts.append(f"real rs-only P95 {float(real_p95_raw):.1f}ms ({real_n} commits)")
            if soak_p95_raw is not None and soak_n > 0:
                ds_parts.append(f"body-edit soak P95 {float(soak_p95_raw):.1f}ms ({soak_n} synthetic edits)")
        ds_p95_s = ", ".join(ds_parts) if ds_parts else "didSave P95 N/A"
        idle_s = f", idle {float(gr['idle_phys_mb']):.1f} MiB" if gr.get("idle_phys_mb") is not None else ""
        max_phys_s = f"{float(gr['max_phys_mb']):.1f} MiB" if gr.get("max_phys_mb") is not None else "N/A"
        real_cc = gr.get("real_consistency_checked")
        soak_cc = gr.get("body_edit_consistency_checked")
        parity_split = (
            f" ({gr.get('real_consistency_matched', 0)}/{real_cc} real + {gr.get('body_edit_consistency_matched', 0)}/{soak_cc} soak)"
            if real_cc and soak_cc
            else ""
        )
        detail_gr = (
            f"{gr.get('consistency_matched', 0)}/{gr.get('consistency_checked', 0)} cold parity{parity_split} across "
            f"{gr.get('commits_replayed', 0)} commits ({gr.get('crashes', 0)} crashes, "
            f"{ds_p95_s}, "
            f"max phys {max_phys_s}{idle_s})"
        )
        bar_gr = render_bar(cons_rate) if cons_rate is not None else "[░░░░░░░░░░]"
        score_gr = f"**{fmt_pct(cons_rate)}**" if cons_rate is not None else "**N/A**"
        if has_base:
            b_cons_raw = (b_gr or {}).get("consistency_pct") if b_gr else None
            if cons_rate is not None and b_cons_raw is not None:
                d_gr = f"**{fmt_delta_pp(cons_rate, float(b_cons_raw) / 100.0)}**"
            else:
                d_gr = "—"
            lines.append(
                f"| **Incremental Git Replay (Consistency)** | `{bar_gr}` | {score_gr} | {d_gr} | {detail_gr} |"
            )
        else:
            lines.append(
                f"| **Incremental Git Replay (Consistency)** | `{bar_gr}` | {score_gr} | {detail_gr} |"
            )

    an = sc.get("agent_nav")
    b_an = (baseline or {}).get("agent_nav")
    if an:
        an_s = an["summary"]
        an_o = an_s["rsym"]
        an_r = an_s["rg"]
        ac = an_s["agent_contract"]
        detail_an = (
            f"vs fair `rg` {fmt_pct(an_r['micro_f1'])} (**+{an_s['f1_gain_pp']:.1f}pp**); "
            f"**{fmt_pct(an_s['token_reduction_pct'])} fewer tokens** ({an_o['total_tokens']:,} vs {an_r['total_tokens']:,}), "
            f"**{an_s['snr_multiplier_vs_rg']:.2f}x SNR**, P95 {an_o['latency_ms']['p95']:.1f}ms, "
            f"contract {ac['passed']}/{ac['total']}"
        )
        if has_base:
            if b_an:
                b_o = b_an["summary"]["rsym"]
                d_an = f"**{fmt_delta_pp(an_o['micro_f1'], b_o['micro_f1'])}**"
            else:
                d_an = "*new in Phase 2*"
            lines.append(
                f"| **AI Agent CLI (`rsym` vs `rg` Micro F1)** | `{render_bar(an_o['micro_f1'])}` | **{fmt_pct(an_o['micro_f1'])}** | {d_an} | {detail_an} |"
            )
        else:
            lines.append(
                f"| **AI Agent CLI (`rsym` vs `rg` Micro F1)** | `{render_bar(an_o['micro_f1'])}` | **{fmt_pct(an_o['micro_f1'])}** | {detail_an} |"
            )

    lines.append("")

    # 2. Guardrails
    lines.append("## Soundness, Honesty & Resource Guardrails")
    lines.append("")
    if has_base:
        base_guards = {g["id"]: g for g in ((baseline or {}).get("guardrails") or []) if isinstance(g, dict) and "id" in g}
        lines.append("| Guardrail | Target | Baseline | Measured (Now) | Transition |")
        lines.append("| :--- | :--- | :--- | :--- | :---: |")
        for g in sc.get("guardrails", []):
            bg = base_guards.get(g["id"])
            b_meas = bg["measured"] if bg else "—"
            trans = fmt_guardrail_transition(bg["status"] if bg else None, g["status"])
            lines.append(f"| {g['name']} | `{g['threshold']}` | {b_meas} | {g['measured']} | {trans} |")
    else:
        lines.append("| Guardrail | Target | Measured | Status |")
        lines.append("| :--- | :--- | :--- | :---: |")
        for g in sc.get("guardrails", []):
            lines.append(f"| {g['name']} | `{g['threshold']}` | {g['measured']} | {badge(g['status'])} |")
    lines.append("")

    # 3. Yardstick 1: Conformance Suite
    if conf:
        lines.append("## 1. `rust-analyzer` `$0` Conformance Suite")
        lines.append("")
        b_feats = (b_conf or {}).get("features") or {}
        if has_base:
            lines.append("| Capability | Progress | Pass Rate | Delta | Passed / In-Scope | Out-of-Scope | Harness Skipped | Upstream Total |")
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        else:
            lines.append("| Capability | Progress | Pass Rate | Passed / In-Scope | Out-of-Scope | Harness Skipped | Upstream Total |")
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for feat, fd in conf.get("features", {}).items():
            pr = float(fd.get("pass_rate", 0.0))
            if has_base:
                bfd = b_feats.get(feat)
                d_str = (
                    f"{fmt_delta_pp(pr, bfd['pass_rate'])} ({fmt_delta_int(fd['passed'], bfd['passed'])})"
                    if bfd
                    else "—"
                )
                lines.append(
                    f"| `{feat}` | `{render_bar(pr)}` | {fmt_pct(pr)} | {d_str} | "
                    f"{fd['passed']}/{fd['in_scope']} | {fd['out_of_scope']} | {fd['skipped_harness']} | {fd['upstream_total']} |"
                )
            else:
                lines.append(
                    f"| `{feat}` | `{render_bar(pr)}` | {fmt_pct(pr)} | "
                    f"{fd['passed']}/{fd['in_scope']} | {fd['out_of_scope']} | {fd['skipped_harness']} | {fd['upstream_total']} |"
                )
        cs = conf["summary"]
        if has_base:
            bcs = (b_conf or {}).get("summary")
            d_tot = (
                f"**{fmt_delta_pp(cs['pass_rate'], bcs['pass_rate'])}** ({fmt_delta_int(cs['passed'], bcs['passed'])})"
                if bcs
                else "—"
            )
            lines.append(
                f"| **TOTAL** | `{render_bar(cs['pass_rate'])}` | **{fmt_pct(cs['pass_rate'])}** | {d_tot} | "
                f"**{cs['passed']}/{cs['in_scope']}** | **{cs['out_of_scope']}** | **{cs['skipped_harness']}** | **{cs['upstream_total']}** |"
            )
        else:
            lines.append(
                f"| **TOTAL** | `{render_bar(cs['pass_rate'])}` | **{fmt_pct(cs['pass_rate'])}** | "
                f"**{cs['passed']}/{cs['in_scope']}** | **{cs['out_of_scope']}** | **{cs['skipped_harness']}** | **{cs['upstream_total']}** |"
            )
        lines.append("")

    # 4. Yardstick 2: SCIP Corpus Parity
    if scip:
        b_scip_repos = {r["name"]: r for r in ((b_scip or {}).get("repos") or [])}
        lines.append("## 2. Real-World Corpus SCIP Differential Parity")
        lines.append("")
        lines.append("### 2a. Go-to-Definition (`textDocument/definition` vs `rust-analyzer scip`)")
        lines.append("")
        if has_base:
            lines.append("| Repo | Tier | Sampled | Progress | Exact | Same-File | Honest Unres | **Wrong Target** | Delta (Exact / Wrong) | P50 / P95 ms | Phys / RSS MB |")
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        else:
            lines.append("| Repo | Tier | Sampled | Progress | Exact | Same-File | Honest Unres | **Wrong Target** | P50 / P95 ms | Phys / RSS MB |")
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for r in scip["repos"]:
            g = r["goto_def"]
            mem = g["server_memory_post_soak"]
            phys = mem.get("phys_footprint_mb", 0.0)
            rss = mem.get("ps_rss_mb", 0.0)
            if has_base:
                br = b_scip_repos.get(r["name"])
                d_str = (
                    f"{fmt_delta_pp(g['exact_match_rate'], br['goto_def']['exact_match_rate'])} / "
                    f"{fmt_delta_pp(g['wrong_target_rate'], br['goto_def']['wrong_target_rate'], 2)}"
                    if br
                    else "—"
                )
                lines.append(
                    f"| `{r['name']}` | {r['tier']} | {g['total_sampled']} | `{render_bar(g['exact_match_rate'])}` | "
                    f"{fmt_pct(g['exact_match_rate'])} | {fmt_pct(g['same_file_diff_line_rate'])} | "
                    f"{fmt_pct(g['honest_unresolved_rate'])} | {fmt_wrong_with_collisions(g)} | "
                    f"{d_str} | {g['latency_ms']['p50']:.1f} / {g['latency_ms']['p95']:.1f} | {phys:.1f} / {rss:.1f} |"
                )
            else:
                lines.append(
                    f"| `{r['name']}` | {r['tier']} | {g['total_sampled']} | `{render_bar(g['exact_match_rate'])}` | "
                    f"{fmt_pct(g['exact_match_rate'])} | {fmt_pct(g['same_file_diff_line_rate'])} | "
                    f"{fmt_pct(g['honest_unresolved_rate'])} | {fmt_wrong_with_collisions(g)} | "
                    f"{g['latency_ms']['p50']:.1f} / {g['latency_ms']['p95']:.1f} | {phys:.1f} / {rss:.1f} |"
                )
        gd = scip["summary"]["goto_def"]
        if has_base:
            bgd = ((b_scip or {}).get("summary") or {}).get("goto_def")
            d_agg = (
                f"**{fmt_delta_pp(gd['exact_match_rate'], bgd['exact_match_rate'])} / "
                f"{fmt_delta_pp(gd['wrong_target_rate'], bgd['wrong_target_rate'], 2)}**"
                if bgd
                else "—"
            )
            lines.append(
                f"| **AGGREGATE** | — | **{gd['total_sampled']}** | `{render_bar(gd['exact_match_rate'])}` | "
                f"**{fmt_pct(gd['exact_match_rate'])}** | **{fmt_pct(gd['same_file_diff_line_rate'])}** | "
                f"**{fmt_pct(gd['honest_unresolved_rate'])}** | {fmt_wrong_with_collisions(gd)} | "
                f"{d_agg} | max P95 {gd['max_p95_ms']:.1f} | max {gd['max_server_phys_mb']:.1f} / {gd['max_server_rss_mb']:.1f} |"
            )
        else:
            lines.append(
                f"| **AGGREGATE** | — | **{gd['total_sampled']}** | `{render_bar(gd['exact_match_rate'])}` | "
                f"**{fmt_pct(gd['exact_match_rate'])}** | **{fmt_pct(gd['same_file_diff_line_rate'])}** | "
                f"**{fmt_pct(gd['honest_unresolved_rate'])}** | {fmt_wrong_with_collisions(gd)} | "
                f"max P95 {gd['max_p95_ms']:.1f} | max {gd['max_server_phys_mb']:.1f} / {gd['max_server_rss_mb']:.1f} |"
            )
        lines.append("")

        lines.append("### 2b. Find References (`rsym refs --limit 0` vs `rust-analyzer scip`)")
        lines.append("")
        if has_base:
            lines.append("| Repo | Tier | Syms (GT Refs) | Progress | Micro P | Micro R | Micro F1 | Macro F1 | Honest Inc Syms | Target Unres | **Silent Miss Syms (Occs)** | Delta (F1 / Silent) | P95 ms |")
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        else:
            lines.append("| Repo | Tier | Syms (GT Refs) | Progress | Micro P | Micro R | Micro F1 | Macro F1 | Honest Inc Syms | Target Unres | **Silent Miss Syms (Occs)** | P95 ms |")
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for r in scip["repos"]:
            fr = r["find_refs"]
            if has_base:
                br = b_scip_repos.get(r["name"])
                d_str = (
                    f"{fmt_delta_pp(fr['micro_f1'], br['find_refs']['micro_f1'])} / "
                    f"{fmt_delta_int(fr['silent_miss_symbols'], br['find_refs']['silent_miss_symbols'])} syms"
                    if br
                    else "—"
                )
                lines.append(
                    f"| `{r['name']}` | {r['tier']} | {fr['total_sampled']} ({fr['total_gt_refs']:,}) | "
                    f"`{render_bar(fr['micro_f1'])}` | {fmt_pct(fr['micro_precision'])} | {fmt_pct(fr['micro_recall'])} | "
                    f"{fmt_pct(fr['micro_f1'])} | {fmt_pct(fr['macro_f1'])} | "
                    f"{fr['honest_incomplete_miss_symbols']} | {fr['target_unresolved_symbols']} | "
                    f"**{fr['silent_miss_symbols']}** ({fr['silent_miss_fn_count']:,}) | {d_str} | {fr['latency_ms']['p95']:.1f} |"
                )
            else:
                lines.append(
                    f"| `{r['name']}` | {r['tier']} | {fr['total_sampled']} ({fr['total_gt_refs']:,}) | "
                    f"`{render_bar(fr['micro_f1'])}` | {fmt_pct(fr['micro_precision'])} | {fmt_pct(fr['micro_recall'])} | "
                    f"{fmt_pct(fr['micro_f1'])} | {fmt_pct(fr['macro_f1'])} | "
                    f"{fr['honest_incomplete_miss_symbols']} | {fr['target_unresolved_symbols']} | "
                    f"**{fr['silent_miss_symbols']}** ({fr['silent_miss_fn_count']:,}) | {fr['latency_ms']['p95']:.1f} |"
                )
        fr_agg = scip["summary"]["find_refs"]
        if has_base:
            bfr = ((b_scip or {}).get("summary") or {}).get("find_refs")
            d_agg = (
                f"**{fmt_delta_pp(fr_agg['micro_f1'], bfr['micro_f1'])} / "
                f"{fmt_delta_int(fr_agg['silent_miss_symbols'], bfr['silent_miss_symbols'])} syms**"
                if bfr
                else "—"
            )
            lines.append(
                f"| **AGGREGATE** | — | **{fr_agg['total_sampled']} ({fr_agg['total_gt_refs']:,})** | "
                f"`{render_bar(fr_agg['micro_f1'])}` | **{fmt_pct(fr_agg['micro_precision'])}** | **{fmt_pct(fr_agg['micro_recall'])}** | "
                f"**{fmt_pct(fr_agg['micro_f1'])}** | **{fmt_pct(fr_agg['macro_f1_mean'])}** | "
                f"**{fr_agg['honest_incomplete_miss_symbols']}** | **{fr_agg['target_unresolved_symbols']}** | "
                f"**{fr_agg['silent_miss_symbols']}** ({fr_agg['silent_miss_fn_count']:,}) | {d_agg} | max {fr_agg['max_p95_ms']:.1f} |"
            )
        else:
            lines.append(
                f"| **AGGREGATE** | — | **{fr_agg['total_sampled']} ({fr_agg['total_gt_refs']:,})** | "
                f"`{render_bar(fr_agg['micro_f1'])}` | **{fmt_pct(fr_agg['micro_precision'])}** | **{fmt_pct(fr_agg['micro_recall'])}** | "
                f"**{fmt_pct(fr_agg['micro_f1'])}** | **{fmt_pct(fr_agg['macro_f1_mean'])}** | "
                f"**{fr_agg['honest_incomplete_miss_symbols']}** | **{fr_agg['target_unresolved_symbols']}** | "
                f"**{fr_agg['silent_miss_symbols']}** ({fr_agg['silent_miss_fn_count']:,}) | max {fr_agg['max_p95_ms']:.1f} |"
            )
        lines.append("")

    # 5. Yardstick 3: Masked Completion
    if comp:
        b_comp_repos = {r["name"]: r for r in ((b_comp or {}).get("repos") or [])}
        lines.append("## 3. Zero-Oracle Real-Code Masked Completion (`rsym-lsp`, 0-Prefix)")
        lines.append("")
        if has_base:
            lines.append("| Repo | Tier | Sites | Progress (R@All) | R@All | R@5 | R@1 | MRR | Delta (R@All / R@5 / MRR) | Dot R@All / MRR | Path R@All / MRR | P50 / P95 ms | Phys / RSS MB |")
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        else:
            lines.append("| Repo | Tier | Sites | Progress (R@All) | R@All | R@5 | R@1 | MRR | Dot R@All / MRR | Path R@All / MRR | P50 / P95 ms | Phys / RSS MB |")
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for r in comp["repos"]:
            m = r["metrics"]
            ov, dt, pt = m["overall"], m["dot"], m["path"]
            mem = m["server_memory_post_soak"]
            if has_base:
                br = b_comp_repos.get(r["name"])
                bov = br["metrics"]["overall"] if br else None
                d_str = (
                    f"{fmt_delta_pp(ov['recall_at_all'], bov['recall_at_all'])} / "
                    f"{fmt_delta_pp(ov['recall_at_5'], bov['recall_at_5'])} / "
                    f"{fmt_delta_float(ov['mrr'], bov['mrr'])}"
                    if bov
                    else "—"
                )
                lines.append(
                    f"| `{r['name']}` | {r['tier']} | {ov['total']} | `{render_bar(ov['recall_at_all'])}` | "
                    f"{fmt_pct(ov['recall_at_all'])} | {fmt_pct(ov['recall_at_5'])} | {fmt_pct(ov['recall_at_1'])} | "
                    f"{ov['mrr']:.3f} | {d_str} | {fmt_pct(dt['recall_at_all'])} / {dt['mrr']:.3f} | "
                    f"{fmt_pct(pt['recall_at_all'])} / {pt['mrr']:.3f} | "
                    f"{ov['latency_ms']['p50']:.1f} / {ov['latency_ms']['p95']:.1f} | "
                    f"{mem.get('phys_footprint_mb', 0.0):.1f} / {mem.get('ps_rss_mb', 0.0):.1f} |"
                )
            else:
                lines.append(
                    f"| `{r['name']}` | {r['tier']} | {ov['total']} | `{render_bar(ov['recall_at_all'])}` | "
                    f"{fmt_pct(ov['recall_at_all'])} | {fmt_pct(ov['recall_at_5'])} | {fmt_pct(ov['recall_at_1'])} | "
                    f"{ov['mrr']:.3f} | {fmt_pct(dt['recall_at_all'])} / {dt['mrr']:.3f} | "
                    f"{fmt_pct(pt['recall_at_all'])} / {pt['mrr']:.3f} | "
                    f"{ov['latency_ms']['p50']:.1f} / {ov['latency_ms']['p95']:.1f} | "
                    f"{mem.get('phys_footprint_mb', 0.0):.1f} / {mem.get('ps_rss_mb', 0.0):.1f} |"
                )
        ov_a = comp["summary"]["overall"]
        dt_a = comp["summary"]["dot"]
        pt_a = comp["summary"]["path"]
        if has_base:
            bov_a = ((b_comp or {}).get("summary") or {}).get("overall")
            d_agg = (
                f"**{fmt_delta_pp(ov_a['recall_at_all'], bov_a['recall_at_all'])} / "
                f"{fmt_delta_pp(ov_a['recall_at_5'], bov_a['recall_at_5'])} / "
                f"{fmt_delta_float(ov_a['mrr'], bov_a['mrr'])}**"
                if bov_a
                else "—"
            )
            lines.append(
                f"| **AGGREGATE** | — | **{ov_a['total']}** | `{render_bar(ov_a['recall_at_all'])}` | "
                f"**{fmt_pct(ov_a['recall_at_all'])}** | **{fmt_pct(ov_a['recall_at_5'])}** | **{fmt_pct(ov_a['recall_at_1'])}** | "
                f"**{ov_a['mrr']:.3f}** | {d_agg} | **{fmt_pct(dt_a['recall_at_all'])} / {dt_a['mrr']:.3f}** | "
                f"**{fmt_pct(pt_a['recall_at_all'])} / {pt_a['mrr']:.3f}** | "
                f"max P95 {ov_a['max_p95_ms']:.1f} | max {comp['summary']['max_server_phys_mb']:.1f} / {comp['summary']['max_server_rss_mb']:.1f} |"
            )
        else:
            lines.append(
                f"| **AGGREGATE** | — | **{ov_a['total']}** | `{render_bar(ov_a['recall_at_all'])}` | "
                f"**{fmt_pct(ov_a['recall_at_all'])}** | **{fmt_pct(ov_a['recall_at_5'])}** | **{fmt_pct(ov_a['recall_at_1'])}** | "
                f"**{ov_a['mrr']:.3f}** | **{fmt_pct(dt_a['recall_at_all'])} / {dt_a['mrr']:.3f}** | "
                f"**{fmt_pct(pt_a['recall_at_all'])} / {pt_a['mrr']:.3f}** | "
                f"max P95 {ov_a['max_p95_ms']:.1f} | max {comp['summary']['max_server_phys_mb']:.1f} / {comp['summary']['max_server_rss_mb']:.1f} |"
            )
        lines.append("")

    # 6. Yardstick 4: rsym stats
    if st and st.get("repos_count", 0) > 0:
        b_st_repos = {r["repo"]: r for r in ((b_st or {}).get("repos") or [])}
        lines.append("## 4. `rsym stats` Self-Introspection Coverage")
        lines.append("")
        if has_base:
            lines.append("| Repo | Crates / Files / Fns | Type Coverage (Known) | Partial / Unknown | Call Res % | Path Res % | Field Res % | Delta (Type / Call / Path) | Wall ms | Peak Phys / RSS MB |")
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        else:
            lines.append("| Repo | Crates / Files / Fns | Type Coverage (Known) | Partial / Unknown | Call Res % | Path Res % | Field Res % | Wall ms | Peak Phys / RSS MB |")
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for r in st["repos"]:
            t = r["types"]
            if has_base:
                br = b_st_repos.get(r["repo"])
                d_str = (
                    f"{fmt_delta_pp(t['known_rate'], br['types']['known_rate'])} / "
                    f"{fmt_delta_pp(r['calls']['resolved_rate'], br['calls']['resolved_rate'])} / "
                    f"{fmt_delta_pp(r['paths']['resolved_rate'], br['paths']['resolved_rate'])}"
                    if br
                    else "—"
                )
                lines.append(
                    f"| `{r['repo']}` | {r['crates']} / {r['files']} / {r['functions']:,} | "
                    f"`{render_bar(t['known_rate'])}` {fmt_pct(t['known_rate'])} | "
                    f"{t['partially_unknown']:,} / {t['unknown']:,} | "
                    f"{fmt_pct(r['calls']['resolved_rate'])} | {fmt_pct(r['paths']['resolved_rate'])} | "
                    f"{fmt_pct(r['fields']['resolved_rate'])} | {d_str} | "
                    f"{r['elapsed_ms']:.1f} | {r['phys_mb']:.1f} / {r['peak_rss_mb']:.1f} |"
                )
            else:
                lines.append(
                    f"| `{r['repo']}` | {r['crates']} / {r['files']} / {r['functions']:,} | "
                    f"`{render_bar(t['known_rate'])}` {fmt_pct(t['known_rate'])} | "
                    f"{t['partially_unknown']:,} / {t['unknown']:,} | "
                    f"{fmt_pct(r['calls']['resolved_rate'])} | {fmt_pct(r['paths']['resolved_rate'])} | "
                    f"{fmt_pct(r['fields']['resolved_rate'])} | "
                    f"{r['elapsed_ms']:.1f} | {r['phys_mb']:.1f} / {r['peak_rss_mb']:.1f} |"
                )
        if st["repos_count"] > 1:
            t_a = st["types"]
            if has_base:
                has_bst = b_st and b_st.get("repos_count", 0) > 0
                d_agg = (
                    f"**{fmt_delta_pp(t_a['known_rate'], b_st['types']['known_rate'])} / "
                    f"{fmt_delta_pp(st['calls']['resolved_rate'], b_st['calls']['resolved_rate'])} / "
                    f"{fmt_delta_pp(st['paths']['resolved_rate'], b_st['paths']['resolved_rate'])}**"
                    if has_bst
                    else "—"
                )
                lines.append(
                    f"| **AGGREGATE** | **{st['crates']} / {st['files']} / {st['functions']:,}** | "
                    f"`{render_bar(t_a['known_rate'])}` **{fmt_pct(t_a['known_rate'])}** | "
                    f"**{t_a['partially_unknown']:,} / {t_a['unknown']:,}** | "
                    f"**{fmt_pct(st['calls']['resolved_rate'])}** | **{fmt_pct(st['paths']['resolved_rate'])}** | "
                    f"**{fmt_pct(st['fields']['resolved_rate'])}** | {d_agg} | "
                    f"— | max {st['max_peak_phys_mb']:.1f} / {st['max_peak_rss_mb']:.1f} |"
                )
            else:
                lines.append(
                    f"| **AGGREGATE** | **{st['crates']} / {st['files']} / {st['functions']:,}** | "
                    f"`{render_bar(t_a['known_rate'])}` **{fmt_pct(t_a['known_rate'])}** | "
                    f"**{t_a['partially_unknown']:,} / {t_a['unknown']:,}** | "
                    f"**{fmt_pct(st['calls']['resolved_rate'])}** | **{fmt_pct(st['paths']['resolved_rate'])}** | "
                    f"**{fmt_pct(st['fields']['resolved_rate'])}** | "
                    f"— | max {st['max_peak_phys_mb']:.1f} / {st['max_peak_rss_mb']:.1f} |"
                )
        lines.append("")

    # 7. Top-10 Pareto Bottlenecks
    pareto = sc.get("pareto_top10") or {}
    lines.append("## 5. Top-10 Pareto Failure Bottlenecks")
    lines.append("")
    stats_p = pareto.get("stats_failure_reasons_top10") or []
    if stats_p:
        lines.append("### 5a. `rsym stats` `FailureReason` Pareto (Ranked by Impact)")
        lines.append("")
        if has_base:
            b_st_tot = (b_st or {}).get("total_failure_events")
            c_st_tot = (st or {}).get("total_failure_events", 0)
            if b_st_tot is not None:
                lines.append(
                    f"> Total failure events across corpus: **{b_st_tot:,} → {c_st_tot:,}** ({fmt_delta_count_pct(c_st_tot, b_st_tot)})"
                )
                lines.append("")
            base_pareto_map = {p["reason"]: int(p["count"]) for p in ((b_st or {}).get("pareto") or [])}
            lines.append("| Rank | Failure Reason | Share | Count | Delta (vs Baseline) | Sample Site |")
            lines.append("| :---: | :--- | :---: | :---: | :---: | :--- |")
            for idx, item in enumerate(stats_p, 1):
                samp = item["samples"][0] if item.get("samples") else "—"
                d_cnt = fmt_delta_count_pct(item["count"], base_pareto_map.get(item["reason"]))
                lines.append(
                    f"| {idx} | `{item['reason']}` | `{render_bar(item['share'])}` {fmt_pct(item['share'])} | "
                    f"{item['count']:,} | {d_cnt} | {samp} |"
                )
        else:
            lines.append("| Rank | Failure Reason | Share | Count | Sample Site |")
            lines.append("| :---: | :--- | :---: | :---: | :--- |")
            for idx, item in enumerate(stats_p, 1):
                samp = item["samples"][0] if item.get("samples") else "—"
                lines.append(
                    f"| {idx} | `{item['reason']}` | `{render_bar(item['share'])}` {fmt_pct(item['share'])} | "
                    f"{item['count']:,} | {samp} |"
                )
        lines.append("")

    cross_p = pareto.get("cross_yardstick_top10") or []
    if cross_p:
        lines.append("### 5b. Cross-Yardstick Failure Buckets (Conformance + SCIP + Completion)")
        lines.append("")
        lines.append("| Rank | Source | Failure Bucket | Count | Concrete Example |")
        lines.append("| :---: | :--- | :--- | :---: | :--- |")
        for idx, item in enumerate(cross_p, 1):
            samp = item.get("sample") or "—"
            lines.append(
                f"| {idx} | `{item['source']}` | `{item['bucket']}` | {item['count']:,} | {samp} |"
            )
        lines.append("")

    # 8. Section 6: Incremental Git Replay Stability
    if gr:
        has_split_schema = isinstance(gr.get("real_rs_only_didsave_ms"), dict)
        legacy_blended = (not has_split_schema) and int(gr.get("body_edit_replay_count", 0) or 0) > 0
        real_ds = gr.get("real_rs_only_didsave_ms") or {}
        soak_ds = gr.get("synthetic_body_edit_didsave_ms") or {}
        soak_n = int(soak_ds.get("count", gr.get("body_edit_replay_count", 0)) or 0)
        real_fp = real_ds.get("fast_path_count", gr.get("rs_only_fast_path_count", gr.get("incremental_fast_path_count", 0)))
        real_fb = real_ds.get("full_fallback_count", gr.get("rs_only_full_fallback_count", gr.get("full_fallback_count", 0)))
        struct_fb = gr.get("structural_full_fallback_count")
        soak_fp = soak_ds.get("fast_path_count", gr.get("body_edit_fast_path_count", 0))
        soak_fb = soak_ds.get("full_fallback_count", gr.get("body_edit_full_fallback_count", 0))
        soak_hdr = (
            f" | synthetic body-edit soak `{soak_n}` (`{soak_fp}` fast-path, `{soak_fb}` fallback)"
            if soak_n > 0
            else ""
        )
        struct_hdr = (
            f"; structural full-fallback `{struct_fb}`"
            if struct_fb is not None
            else ""
        )
        lines.append("## 6. Incremental Editing Stability & Consistency (`bench/git_replay.py`)")
        lines.append("")
        if legacy_blended:
            lines.append(
                f"> Replayed **{gr.get('commits_replayed', 0)}** sequential commits on `{gr.get('repo', 'rsym')}` "
                f"(`{str(gr.get('base_commit', ''))[:8]}..{str(gr.get('head_commit', ''))[:8]}`): "
                f"**{gr.get('rs_body_only_commits', 0)}** body-only, **{gr.get('rs_sig_edit_commits', 0)}** sig-edit, "
                f"**{gr.get('structural_commits', 0)}** structural, **{gr.get('non_rs_commits', 0)}** non-`.rs` "
                f"(legacy blended schema: combined fast-path `{gr.get('incremental_fast_path_count', 0)}`, combined fallback `{gr.get('full_fallback_count', 0)}`){soak_hdr}."
            )
        else:
            lines.append(
                f"> Replayed **{gr.get('commits_replayed', 0)}** sequential commits on `{gr.get('repo', 'rsym')}` "
                f"(`{str(gr.get('base_commit', ''))[:8]}..{str(gr.get('head_commit', ''))[:8]}`): "
                f"**{gr.get('rs_body_only_commits', 0)}** body-only, **{gr.get('rs_sig_edit_commits', 0)}** sig-edit, "
                f"**{gr.get('structural_commits', 0)}** structural, **{gr.get('non_rs_commits', 0)}** non-`.rs` "
                f"(real `.rs`-only commits: fast-path `{real_fp}`, fallback `{real_fb}`{struct_hdr}){soak_hdr}."
            )
        lines.append("")
        lines.append("| Metric | Value | Notes |")
        lines.append("| :--- | :---: | :--- |")
        lines.append(
            f"| **Crashes / LSP Errors / Failed Refreshes** | **{gr.get('crashes', 0)} / {gr.get('lsp_errors', 0)} / {gr.get('degraded_or_failed_refreshes', 0)}** | Zero-crash incremental soak |"
        )
        cons_pct_raw = gr.get("consistency_pct")
        real_cc = gr.get("real_consistency_checked")
        soak_cc = gr.get("body_edit_consistency_checked")
        cons_split_note = (
            f"; {gr.get('real_consistency_matched', 0)}/{real_cc} real commits + {gr.get('body_edit_consistency_matched', 0)}/{soak_cc} soak"
            if real_cc and soak_cc
            else ""
        )
        if cons_pct_raw is None:
            lines.append(
                f"| **Incremental vs Cold Parity** | `[░░░░░░░░░░]` **N/A** | "
                f"{gr.get('consistency_matched', 0)}/{gr.get('consistency_checked', 0)} matched across {gr.get('checkpoints_count', 0)} checkpoints |"
            )
        else:
            cons_r = float(cons_pct_raw) / 100.0
            lines.append(
                f"| **Incremental vs Cold Parity** | `{render_bar(cons_r)}` **{float(cons_pct_raw):.1f}%** | "
                f"{gr.get('consistency_matched', 0)}/{gr.get('consistency_checked', 0)} matched across {gr.get('checkpoints_count', 0)} checkpoints "
                f"(non-empty: {gr.get('consistency_non_empty_matched', 0)}/{gr.get('consistency_non_empty_checked', 0)}{cons_split_note}) |"
            )
        body_p95_raw = real_ds.get("body_only_p95", None if legacy_blended else gr.get("rs_body_only_didsave_p95_ms"))
        sig_p95_raw = real_ds.get("sig_edit_p95", None if legacy_blended else gr.get("rs_sig_edit_didsave_p95_ms"))
        body_p95_s = f"{float(body_p95_raw):.1f}ms" if body_p95_raw is not None else "N/A"
        sig_p95_s = f"{float(sig_p95_raw):.1f}ms" if sig_p95_raw is not None else "N/A"
        real_n = int(real_ds.get("count", gr.get("rs_only_commits", 0)) or 0)
        if legacy_blended:
            bl_p50 = gr.get("rs_only_didsave_p50_ms")
            bl_p95 = gr.get("rs_only_didsave_p95_ms")
            bl_max = gr.get("rs_only_didsave_max_ms")
            lines.append(
                f"| **Legacy Blended `didSave` Latency (P50 / P95 / Max)** | "
                f"**{fmt_opt_ms(bl_p50)} / {fmt_opt_ms(bl_p95)} / {fmt_opt_ms(bl_max)}** | "
                f"legacy blended schema ({real_n} real commits + {soak_n} synthetic edits) |"
            )
        else:
            rs_p50_raw = real_ds.get("p50", gr.get("rs_only_didsave_p50_ms"))
            rs_p95_raw = real_ds.get("p95", gr.get("rs_only_didsave_p95_ms"))
            rs_max_raw = real_ds.get("max", gr.get("rs_only_didsave_max_ms"))
            if rs_p95_raw is None or real_n == 0:
                rs_lat_s = "**N/A** (0 `.rs`-only commits)"
            else:
                rs_lat_s = f"**{fmt_opt_ms(rs_p50_raw)} / {fmt_opt_ms(rs_p95_raw)} / {fmt_opt_ms(rs_max_raw)}**"
            lines.append(
                f"| **Real-Commit `.rs`-Only `didSave` Latency (P50 / P95 / Max)** | {rs_lat_s} | "
                f"{real_n} real commits (fast-path {real_fp}/{real_n}; body-only P95 {body_p95_s}, sig-edit P95 {sig_p95_s}) |"
            )
            if soak_n > 0:
                soak_p50_raw = soak_ds.get("p50", gr.get("body_edit_didsave_p50_ms"))
                soak_p95_raw = soak_ds.get("p95", gr.get("body_edit_didsave_p95_ms"))
                soak_max_raw = soak_ds.get("max", gr.get("body_edit_didsave_max_ms"))
                lines.append(
                    f"| **Synthetic Body-Edit Soak `didSave` Latency (P50 / P95 / Max)** | "
                    f"**{fmt_opt_ms(soak_p50_raw)} / {fmt_opt_ms(soak_p95_raw)} / {fmt_opt_ms(soak_max_raw)}** | "
                    f"{soak_n} synthetic body-only edits (fast-path {soak_fp}/{soak_n}) |"
                )
        q_p50_s = fmt_opt_ms(gr.get("query_p50_ms"))
        q_p95_s = fmt_opt_ms(gr.get("query_p95_ms"))
        do_p95_s = fmt_opt_ms(gr.get("dirty_overlay_p95_ms"))
        lines.append(
            f"| **Live Query & DirtyOverlay Latency (P50 / P95)** | {q_p50_s} / {q_p95_s} | "
            f"{gr.get('query_count', 0)} queries; DirtyOverlay: {gr.get('dirty_overlay_probes', 0)} probes, {gr.get('dirty_overlay_errors', 0)} errors, P95 {do_p95_s} |"
        )
        idle_s = f", 30s idle **{float(gr['idle_phys_mb']):.1f} MiB**" if gr.get("idle_phys_mb") is not None else " (`--include-idle` off)"
        init_m = f"{float(gr['init_phys_mb']):.1f}" if gr.get("init_phys_mb") is not None else "N/A"
        max_m = f"{float(gr['max_phys_mb']):.1f}" if gr.get("max_phys_mb") is not None else "N/A"
        fin_m = f"{float(gr['final_phys_mb']):.1f}" if gr.get("final_phys_mb") is not None else "N/A"
        rss_m = f"{float(gr['max_rss_mb']):.1f} MiB" if gr.get("max_rss_mb") is not None else "N/A"
        lines.append(
            f"| **Memory Footprint (Init / Max / Final Phys)** | **{init_m} / {max_m} / {fin_m} MiB** | "
            f"max RSS {rss_m}{idle_s} |"
        )
        lines.append("")
        by_m = gr.get("consistency_by_method") or {}
        if by_m:
            lines.append("| LSP Method | Progress | Parity % | Matched / Checked | Non-Empty |")
            lines.append("| :--- | :---: | :---: | :---: | :---: |")
            for meth, md_obj in by_m.items():
                mpct_raw = md_obj.get("pct")
                if mpct_raw is None:
                    lines.append(
                        f"| `{meth}` | `[░░░░░░░░░░]` | N/A | "
                        f"{md_obj.get('matched', 0)}/{md_obj.get('checked', 0)} | {md_obj.get('non_empty', 0)} |"
                    )
                else:
                    mpct = float(mpct_raw)
                    lines.append(
                        f"| `{meth}` | `{render_bar(mpct / 100.0)}` | {mpct:.1f}% | "
                        f"{md_obj.get('matched', 0)}/{md_obj.get('checked', 0)} | {md_obj.get('non_empty', 0)} |"
                    )
            lines.append("")

    # 9. Section 7: AI Coding Agent CLI (`rsym --format agent`) vs Fair `rg`
    if an:
        an_s = an["summary"]
        lines.append("## 7. AI Coding Agent CLI (`rsym --format agent`) vs Fair `rg` Benchmark")
        lines.append("")
        lines.append(
            f"> **{an_s['tasks']} deterministic SCIP-grounded coding-agent tasks** across 5 repos (`--max-bytes {an.get('config', {}).get('max_bytes', 4096)}`, "
            f"cold process spawn for both tools; fair workflow-tailored Rust regexes & def-line exclusion for `{an.get('rg_version', 'rg')}`)."
        )
        lines.append("")
        lines.append("### 7a. By Agent Workflow")
        lines.append("")
        lines.append("| Workflow | Tasks | rsym P / R / **F1** | Fair `rg` P / R / **F1** | F1 Gain | rsym vs `rg` Tokens | **Token Reduction** | SNR (TP/1K tok) | Cold P50 / P95 ms (rsym vs `rg`) |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for wf in ("def_lookup", "refs_impact", "trait_impls", "callers_trace"):
            wd = (an.get("by_workflow") or {}).get(wf)
            if not wd:
                continue
            wo, wr = wd["rsym"], wd["rg"]
            lines.append(
                f"| `{wf}` | {wd['tasks']} | "
                f"{fmt_pct(wo['micro_precision'])} / {fmt_pct(wo['micro_recall'])} / **{fmt_pct(wo['micro_f1'])}** | "
                f"{fmt_pct(wr['micro_precision'])} / {fmt_pct(wr['micro_recall'])} / **{fmt_pct(wr['micro_f1'])}** | "
                f"**{wd['f1_gain_pp']:+.1f}pp** | {wo['total_tokens']:,} vs {wr['total_tokens']:,} | "
                f"**{fmt_pct(wd['token_reduction_pct'])}** | {wo['signal_to_noise_tp_per_1k_tok']:.1f} vs {wr['signal_to_noise_tp_per_1k_tok']:.1f} ({wd['snr_multiplier_vs_rg']:.2f}x) | "
                f"{wo['latency_ms']['p50']:.1f}/{wo['latency_ms']['p95']:.1f} vs {wr['latency_ms']['p50']:.1f}/{wr['latency_ms']['p95']:.1f} |"
            )
        ao, ar = an_s["rsym"], an_s["rg"]
        lines.append(
            f"| **OVERALL** | **{an_s['tasks']}** | "
            f"**{fmt_pct(ao['micro_precision'])} / {fmt_pct(ao['micro_recall'])} / {fmt_pct(ao['micro_f1'])}** | "
            f"**{fmt_pct(ar['micro_precision'])} / {fmt_pct(ar['micro_recall'])} / {fmt_pct(ar['micro_f1'])}** | "
            f"**{an_s['f1_gain_pp']:+.1f}pp** | **{ao['total_tokens']:,} vs {ar['total_tokens']:,}** | "
            f"**{fmt_pct(an_s['token_reduction_pct'])}** | **{ao['signal_to_noise_tp_per_1k_tok']:.1f} vs {ar['signal_to_noise_tp_per_1k_tok']:.1f} ({an_s['snr_multiplier_vs_rg']:.2f}x)** | "
            f"**{ao['latency_ms']['p50']:.1f}/{ao['latency_ms']['p95']:.1f} vs {ar['latency_ms']['p50']:.1f}/{ar['latency_ms']['p95']:.1f}** |"
        )
        lines.append("")

        by_repo_an = an.get("by_repo") or {}
        if by_repo_an:
            lines.append("### 7b. By Repository")
            lines.append("")
            lines.append("| Repo | Tasks | rsym Micro F1 | Fair `rg` Micro F1 | rsym vs `rg` Tokens | Token Reduction | SNR Multiplier | Agent Contract |")
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
            for rname, rd in by_repo_an.items():
                ro, rr, rc = rd["rsym"], rd["rg"], rd["agent_contract"]
                lines.append(
                    f"| `{rname}` | {rd['tasks']} | `{render_bar(ro['micro_f1'])}` **{fmt_pct(ro['micro_f1'])}** | "
                    f"{fmt_pct(rr['micro_f1'])} | {ro['total_tokens']:,} vs {rr['total_tokens']:,} | "
                    f"**{fmt_pct(rd['token_reduction_pct'])}** | {rd['snr_multiplier_vs_rg']:.2f}x | {rc['passed']}/{rc['total']} |"
                )
            lines.append("")

    # 10. Section 8: Extended Regression Corpus (Dev vs Extended Regression Corpus)
    holdout = sc.get("holdout")
    if holdout:
        h_scip = holdout.get("scip_parity")
        h_comp = holdout.get("masked_completion")
        h_st = holdout.get("analysis_stats")
        h_repos_list = []
        if h_scip:
            h_repos_list = [r["name"] for r in h_scip.get("repos") or []]
        elif h_comp:
            h_repos_list = [r["name"] for r in h_comp.get("repos") or []]
        elif h_st:
            h_repos_list = [r["repo"] for r in h_st.get("repos") or []]

        lines.append("## 8. Extended Regression Corpus (`Dev` vs `Extended Regression`)")
        lines.append("")
        h_oob = holdout.get("oob_total", 0)
        h_raw = holdout.get("total_raw_occurrences", 0)
        h_mut = holdout.get("mutated_files", 0)
        lines.append(
            f"> Extended regression corpus repositories ({', '.join(f'`{rn}`' for rn in h_repos_list)}; tracked separately from the 5-repo Dev aggregate). "
            f"SCIP freshness: **{h_oob} OOB** of {h_raw:,} occurrences | Masked completion disk mutations: **{h_mut}**."
        )
        lines.append("")
        lines.append("### 8a. Dev (5 Repos) vs Extended Regression Corpus Summary")
        lines.append("")
        lines.append("| Yardstick | Dev Corpus (5 Repos) | Extended Regression Corpus | Gap (Extended - Dev) |")
        lines.append("| :--- | :---: | :---: | :---: |")
        if scip and h_scip:
            d_gd, h_gd = scip["summary"]["goto_def"], h_scip["summary"]["goto_def"]
            d_fr, h_fr = scip["summary"]["find_refs"], h_scip["summary"]["find_refs"]
            lines.append(
                f"| **SCIP Go-to-Def (Exact / Raw Wrong)** | {fmt_pct(d_gd['exact_match_rate'])} / {fmt_wrong_with_collisions(d_gd)} | "
                f"{fmt_pct(h_gd['exact_match_rate'])} / {fmt_wrong_with_collisions(h_gd)} | "
                f"{fmt_delta_pp(h_gd['exact_match_rate'], d_gd['exact_match_rate'])} / {fmt_delta_pp(h_gd['wrong_target_rate'], d_gd['wrong_target_rate'], 2)} |"
            )
            lines.append(
                f"| **SCIP Go-to-Def Max P95 / Phys** | {d_gd['max_p95_ms']:.1f} ms / {d_gd['max_server_phys_mb']:.1f} MiB | "
                f"{h_gd['max_p95_ms']:.1f} ms / {h_gd['max_server_phys_mb']:.1f} MiB | "
                f"{h_gd['max_p95_ms'] - d_gd['max_p95_ms']:+.1f} ms / {h_gd['max_server_phys_mb'] - d_gd['max_server_phys_mb']:+.1f} MiB |"
            )
            lines.append(
                f"| **SCIP Find-Refs (Micro F1 / Silent)** | {fmt_pct(d_fr['micro_f1'])} / {fmt_pct(d_fr['silent_miss_symbol_rate'])} ({d_fr['silent_miss_symbols']}/{d_fr['total_sampled']}) | "
                f"{fmt_pct(h_fr['micro_f1'])} / {fmt_pct(h_fr['silent_miss_symbol_rate'])} ({h_fr['silent_miss_symbols']}/{h_fr['total_sampled']}) | "
                f"{fmt_delta_pp(h_fr['micro_f1'], d_fr['micro_f1'])} / {fmt_delta_pp(h_fr['silent_miss_symbol_rate'], d_fr['silent_miss_symbol_rate'])} |"
            )
        if comp and h_comp:
            d_co, h_co = comp["summary"]["overall"], h_comp["summary"]["overall"]
            lines.append(
                f"| **Masked Completion (R@All / R@5 / MRR)** | {fmt_pct(d_co['recall_at_all'])} / {fmt_pct(d_co['recall_at_5'])} / {d_co['mrr']:.3f} | "
                f"{fmt_pct(h_co['recall_at_all'])} / {fmt_pct(h_co['recall_at_5'])} / {h_co['mrr']:.3f} | "
                f"{fmt_delta_pp(h_co['recall_at_all'], d_co['recall_at_all'])} / {fmt_delta_pp(h_co['recall_at_5'], d_co['recall_at_5'])} / {fmt_delta_float(h_co['mrr'], d_co['mrr'])} |"
            )
        if st and h_st and st.get("repos_count", 0) > 0 and h_st.get("repos_count", 0) > 0:
            lines.append(
                f"| **`rsym stats` (Types / Calls / Paths)** | {fmt_pct(st['types']['known_rate'])} / {fmt_pct(st['calls']['resolved_rate'])} / {fmt_pct(st['paths']['resolved_rate'])} | "
                f"{fmt_pct(h_st['types']['known_rate'])} / {fmt_pct(h_st['calls']['resolved_rate'])} / {fmt_pct(h_st['paths']['resolved_rate'])} | "
                f"{fmt_delta_pp(h_st['types']['known_rate'], st['types']['known_rate'])} / {fmt_delta_pp(h_st['calls']['resolved_rate'], st['calls']['resolved_rate'])} / {fmt_delta_pp(h_st['paths']['resolved_rate'], st['paths']['resolved_rate'])} |"
            )
        lines.append("")

        lines.append("### 8b. Per-Repository Breakdown (Extended Regression Corpus)")
        lines.append("")
        lines.append("| Repository | Tier | Def Exact / Raw Wrong (P95) | Refs Micro F1 (Silent) | Comp R@All / R@5 / MRR | `rsym stats` Types / Calls | LSP Phys MB |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        h_scip_map = {r["name"]: r for r in ((h_scip or {}).get("repos") or [])}
        h_comp_map = {r["name"]: r for r in ((h_comp or {}).get("repos") or [])}
        h_st_map = {r["repo"]: r for r in ((h_st or {}).get("repos") or [])}
        for rname in h_repos_list:
            rs = h_scip_map.get(rname)
            rc = h_comp_map.get(rname)
            rst = h_st_map.get(rname)
            tier = (rs or rc or {}).get("tier", "H")
            def_s = (
                f"{fmt_pct(rs['goto_def']['exact_match_rate'])} / {fmt_wrong_with_collisions(rs['goto_def'])} ({rs['goto_def']['latency_ms']['p95']:.1f}ms)"
                if rs
                else "—"
            )
            ref_s = (
                f"{fmt_pct(rs['find_refs']['micro_f1'])} ({rs['find_refs']['silent_miss_symbols']}/{rs['find_refs']['total_sampled']})"
                if rs
                else "—"
            )
            cmp_s = (
                f"{fmt_pct(rc['metrics']['overall']['recall_at_all'])} / {fmt_pct(rc['metrics']['overall']['recall_at_5'])} / {rc['metrics']['overall']['mrr']:.3f}"
                if rc
                else "—"
            )
            st_s = (
                f"{fmt_pct(rst['types']['known_rate'])} / {fmt_pct(rst['calls']['resolved_rate'])}"
                if rst
                else "—"
            )
            phys_cands = []
            if rs:
                phys_cands.append(float(rs["goto_def"]["server_memory_post_soak"].get("phys_footprint_mb", 0.0)))
            if rc:
                phys_cands.append(float(rc["metrics"]["server_memory_post_soak"].get("phys_footprint_mb", 0.0)))
            phys_s = f"{max(phys_cands):.1f}" if phys_cands else "—"
            lines.append(f"| `{rname}` | {tier} | {def_s} | {ref_s} | {cmp_s} | {st_s} | {phys_s} |")
        lines.append("")

    # 11. Section 9: Untrusted Default vs Opt-In `--proc-macros` Comparison
    pm_cmp = sc.get("proc_macro_compare")
    if pm_cmp and pm_cmp.get("repos"):
        lines.append("## 9. Untrusted Default vs Opt-In `--proc-macros` Comparison")
        lines.append("")
        lines.append(
            "> rsym keeps compiled procedural macros **disabled by default** for untrusted workspaces (`rsym index` / `rsym lsp`). "
            "Trusted workspaces can opt in via `--proc-macros` (or `--trust-workspace`) to expand already-compiled proc-macro dylibs via sysroot `rust-analyzer-proc-macro-srv`."
        )
        lines.append("")
        lines.append("| Repo | `rsym stats` Types (Off → On) | `proc_macro_disabled` Fails | Total Fails Delta | SCIP Def Exact (Off → On) | SCIP Refs F1 (Off → On) | Index ms (Off → On) | LSP Phys MB (Off → On) |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for r in pm_cmp["repos"]:
            u, p, d = r["untrusted_default"], r["opt_in_proc_macros"], r["deltas"]
            lines.append(
                f"| `{r['name']}` | {fmt_pct(u['stats']['types_known_rate'])} → **{fmt_pct(p['stats']['types_known_rate'])}** ({d['types_known_pp']:+.2f}pp) | "
                f"{u['stats']['proc_macro_disabled_failures']:,} → **{p['stats']['proc_macro_disabled_failures']:,}** | "
                f"{d['failures_delta']:+,} | "
                f"{fmt_pct(u['goto_def']['exact_match_rate'])} → {fmt_pct(p['goto_def']['exact_match_rate'])} ({d['goto_def_exact_pp']:+.2f}pp) | "
                f"{fmt_pct(u['find_refs']['micro_f1'])} → {fmt_pct(p['find_refs']['micro_f1'])} ({d['find_refs_f1_pp']:+.2f}pp) | "
                f"{u['index']['wall_ms']} → {p['index']['wall_ms']} | "
                f"{u['goto_def']['phys_mb']:.1f} → {p['goto_def']['phys_mb']:.1f} |"
            )
        su = (pm_cmp.get("summary") or {}).get("untrusted_default")
        sp = (pm_cmp.get("summary") or {}).get("opt_in_proc_macros")
        if su and sp:
            lines.append(
                f"| **AGGREGATE** | **{fmt_pct(su['types_known_rate'])} → {fmt_pct(sp['types_known_rate'])}** ({fmt_delta_pp(sp['types_known_rate'], su['types_known_rate'], 2)}) | "
                f"**{su['proc_macro_disabled_failures']:,} → {sp['proc_macro_disabled_failures']:,}** | "
                f"**{sp['failures_total'] - su['failures_total']:+,}** | "
                f"**{fmt_pct(su['goto_def_exact_rate'])} → {fmt_pct(sp['goto_def_exact_rate'])}** | "
                f"— | — | max {su['max_lsp_phys_mb']:.1f} → {sp['max_lsp_phys_mb']:.1f} |"
            )
        lines.append("")

    # 12. Section 10: Real Coding Agent End-to-End A/B Evaluation (`bench/agent_e2e_ab.py`)
    e2e = sc.get("agent_e2e")
    if isinstance(e2e, dict) and (e2e.get("protocol_replay") or e2e.get("live_llm")):
        lines.append("## 10. Real Coding Agent End-to-End A/B Evaluation (`rg` + Read vs `rsym` Agent CLI)")
        lines.append("")
        lines.append(
            "> End-to-end multi-step Rust engineering benchmark (`sig_blast_radius`, `trait_refactor`, "
            "`two_hop_impact`, `multi_symbol_triage`) comparing **Arm A** (fair scoped `rg` + bounded file reads) "
            "against **Arm B** (`rsym --format agent` CLI `impact`/`batch`), "
            "graded strictly against cached `rust-analyzer scip` call graphs and definitions."
        )
        lines.append("")
        pr = (e2e.get("protocol_replay") or {}).get("summary")
        if isinstance(pr, dict) and pr.get("tasks"):
            lines.append(f"### 10a. Deterministic Multi-Step Protocol Replay ({pr['tasks']} Tasks, Offline CI Baseline)")
            lines.append("")
            lines.append("| Arm | Combined Micro F1 | File Micro F1 | Tool Calls | Context Tokens | Token Delta | SNR (TP / 1K tok) | Mean Wall (ms) |")
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
            if pr.get("rg_read"):
                pa = pr["rg_read"]
                lines.append(
                    f"| **Arm A (`rg` + bounded read)** | {fmt_pct(pa['combined_micro_f1'])} | {fmt_pct(pa['file_micro_f1'])} | "
                    f"{pa['total_tool_calls']} ({pa['mean_tool_calls']:.1f}/task) | {pa['total_context_tokens']:,} | baseline | "
                    f"{pa['snr_tp_per_1k_tok']:.2f} | {pa['wall_ms']['mean']:.1f} |"
                )
            if pr.get("rsym_agent"):
                pb = pr["rsym_agent"]
                lines.append(
                    f"| **Arm B (`rsym` CLI `impact`/`batch`)** | **{fmt_pct(pb['combined_micro_f1'])}** ({pr['combined_f1_delta_pp']:+.1f}pp) | "
                    f"**{fmt_pct(pb['file_micro_f1'])}** ({pr['file_f1_delta_pp']:+.1f}pp) | "
                    f"**{pb['total_tool_calls']}** ({pb['mean_tool_calls']:.1f}/task, {pr['tool_call_reduction_pct']*100:+.1f}% fewer) | "
                    f"**{pb['total_context_tokens']:,}** | **{pr['token_reduction_pct']*100:+.1f}% fewer** | "
                    f"**{pb['snr_tp_per_1k_tok']:.2f}** ({pr['snr_multiplier_vs_rg']:.2f}×) | **{pb['wall_ms']['mean']:.1f}** |"
                )
            lines.append("")
            by_wf = (pr or {}).get("by_workflow") or {}
            if by_wf:
                lines.append("| Workflow | Tasks | Arm A F1 (`rg`) | Arm B F1 (`rsym`) | Arm A Calls → Arm B | Arm A Tok → Arm B | Token Reduction |")
                lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
                for wf_name, wd in by_wf.items():
                    wa, wb = wd["rg_read"], wd["rsym_agent"]
                    lines.append(
                        f"| `{wf_name}` | {wd['tasks']} | {fmt_pct(wa['combined_micro_f1'])} | **{fmt_pct(wb['combined_micro_f1'])}** | "
                        f"{wa['total_tool_calls']} → **{wb['total_tool_calls']}** | "
                        f"{wa['total_context_tokens']:,} → **{wb['total_context_tokens']:,}** | "
                        f"**{wd['token_reduction_pct']*100:+.1f}%** |"
                    )
                lines.append("")

        ll = (e2e.get("live_llm") or {}).get("summary")
        if isinstance(ll, dict) and ll.get("tasks"):
            lines.append(
                f"### 10b. Live LLM Coding Agent A/B ({ll['tasks']} Stratified Tasks, "
                f"Driver: `{ll.get('driver', 'codex')}`, Model: `{ll.get('model', 'default')}`)"
            )
            lines.append("")
            lines.append("| Arm | Combined Micro F1 | File Micro F1 | Valid JSON | LLM Turns | Tool Calls | Tool Stdout (B) | Real LLM Tokens (In / Cached / Out) | Total Wall (s) |")
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
            if ll.get("rg_read"):
                la = ll["rg_read"]
                lines.append(
                    f"| **Arm A (`rg` + read)** | {fmt_pct(la['combined_micro_f1'])} | {fmt_pct(la['file_micro_f1'])} | "
                    f"{la['valid_outputs']}/{la['tasks']} | {la['total_llm_turns']} | "
                    f"{la['total_shim_tool_calls']} (rg={la['rg_calls']}, rd={la['read_calls']}) | "
                    f"{la['total_tool_stdout_bytes']:,} | {la['total_llm_tokens']:,} ({la['total_input_tokens']:,} / {la['total_cached_input_tokens']:,} / {la['total_output_tokens']:,}) | "
                    f"{la['wall_ms']['total']/1000.0:.1f}s |"
                )
            if ll.get("rsym_agent"):
                lb = ll["rsym_agent"]
                fd = f" ({ll['combined_f1_delta_pp']:+.1f}pp)" if "combined_f1_delta_pp" in ll else ""
                ffd = f" ({ll['file_f1_delta_pp']:+.1f}pp)" if "file_f1_delta_pp" in ll else ""
                tb_d = f" ({ll['tool_stdout_reduction_pct']*100:+.1f}%)" if "tool_stdout_reduction_pct" in ll else ""
                tk_d = f"{ll['llm_token_reduction_pct']*100:+.1f}%, " if "llm_token_reduction_pct" in ll else ""
                wl_d = f" ({ll['wall_time_reduction_pct']*100:+.1f}%)" if "wall_time_reduction_pct" in ll else ""
                lines.append(
                    f"| **Arm B (`rsym` CLI + read)** | **{fmt_pct(lb['combined_micro_f1'])}**{fd} | "
                    f"**{fmt_pct(lb['file_micro_f1'])}**{ffd} | "
                    f"{lb['valid_outputs']}/{lb['tasks']} | **{lb['total_llm_turns']}** | "
                    f"**{lb['total_shim_tool_calls']}** (rsym={lb['rsym_calls']}, rg={lb['rg_calls']}, rd={lb['read_calls']}) | "
                    f"**{lb['total_tool_stdout_bytes']:,}**{tb_d} | "
                    f"**{lb['total_llm_tokens']:,}** ({tk_d}{lb['total_input_tokens']:,} / {lb['total_cached_input_tokens']:,} / {lb['total_output_tokens']:,}) | "
                    f"**{lb['wall_ms']['total']/1000.0:.1f}s**{wl_d} |"
                )
            lines.append("")

    # 12b. Section 11: Application-Stack Corpus & `--all-features` Dual-Perspective
    appstack = sc.get("appstack")
    all_feat = sc.get("all_features")
    if (isinstance(appstack, dict) and (appstack.get("scip_parity") or appstack.get("masked_completion") or appstack.get("analysis_stats"))) or (
        isinstance(all_feat, dict) and (all_feat.get("scip_parity") or all_feat.get("masked_completion") or all_feat.get("analysis_stats"))
    ):
        lines.append("## 11. Application-Stack Corpus & `--all-features` Dual-Perspective Evaluation")
        lines.append("")
        lines.append(
            "> Extends evaluation beyond low-level libraries and default features: **11a** tests modern Rust web/RPC/SQL application stacks "
            "(`axum-0.7.9`, `tonic-0.12.3`, `sqlx-0.8.3`, stored externally outside git), and **11b** measures feature-gated workspaces "
            "(`tower-0.5.3`, `hyper-1.9.0`, `tokio-1.54.2`) under `--all-features` alongside default features so `cfg`-skipped files are evaluated honestly."
        )
        lines.append("")
        if isinstance(appstack, dict):
            a_scip = appstack.get("scip_parity")
            a_comp = appstack.get("masked_completion")
            a_st = appstack.get("analysis_stats")
            lines.append("### 11a. Application-Stack Corpus (`axum`, `tonic`, `sqlx` — Default Features)")
            lines.append("")
            lines.append("| App-Stack Repo | Tier | Def Exact / Raw Wrong (P95) | Refs Micro F1 (Silent) | Comp R@All / R@5 / MRR | `rsym stats` Types / Calls / Fails | LSP Phys MB |")
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
            a_scip_map = {r["name"]: r for r in ((a_scip or {}).get("repos") or [])}
            a_comp_map = {r["name"]: r for r in ((a_comp or {}).get("repos") or [])}
            a_st_map = {r["repo"]: r for r in ((a_st or {}).get("repos") or [])}
            a_repos = sorted(
                set(a_scip_map) | set(a_comp_map) | set(a_st_map),
                key=lambda n: ({"axum-0.7.9": 0, "tonic-0.12.3": 1, "sqlx-0.8.3": 2}.get(n, 99), n),
            )
            for rname in a_repos:
                rs = a_scip_map.get(rname)
                rc = a_comp_map.get(rname)
                rst = a_st_map.get(rname)
                tier = (rs or rc or {}).get("tier", "A")
                def_s = (
                    f"{fmt_pct(rs['goto_def']['exact_match_rate'])} / {fmt_wrong_with_collisions(rs['goto_def'])} ({rs['goto_def']['latency_ms']['p95']:.1f}ms)"
                    if rs
                    else "—"
                )
                ref_s = (
                    f"{fmt_pct(rs['find_refs']['micro_f1'])} ({rs['find_refs']['silent_miss_symbols']}/{rs['find_refs']['total_sampled']})"
                    if rs
                    else "—"
                )
                cmp_s = (
                    f"{fmt_pct(rc['metrics']['overall']['recall_at_all'])} / {fmt_pct(rc['metrics']['overall']['recall_at_5'])} / {rc['metrics']['overall']['mrr']:.3f}"
                    if rc
                    else "—"
                )
                st_s = (
                    f"{fmt_pct(rst['types']['known_rate'])} / {fmt_pct(rst['calls']['resolved_rate'])} / {rst['failures_total']:,}"
                    if rst
                    else "—"
                )
                phys_cands = []
                if rs:
                    phys_cands.append(float(rs["goto_def"]["server_memory_post_soak"].get("phys_footprint_mb", 0.0)))
                if rc:
                    phys_cands.append(float(rc["metrics"]["server_memory_post_soak"].get("phys_footprint_mb", 0.0)))
                phys_s = f"{max(phys_cands):.2f}" if phys_cands else "—"
                lines.append(f"| `{rname}` | {tier} | {def_s} | {ref_s} | {cmp_s} | {st_s} | {phys_s} |")
            if a_scip or a_comp or a_st:
                gd_s = (a_scip or {}).get("summary", {}).get("goto_def") or {}
                fr_s = (a_scip or {}).get("summary", {}).get("find_refs") or {}
                co_s = (a_comp or {}).get("summary", {}).get("overall") or {}
                def_agg = (
                    f"**{fmt_pct(gd_s['exact_match_rate'])}** / {fmt_wrong_with_collisions(gd_s)} (max {gd_s['max_p95_ms']:.1f}ms)"
                    if gd_s
                    else "—"
                )
                ref_agg = (
                    f"**{fmt_pct(fr_s['micro_f1'])}** ({fr_s['silent_miss_symbols']}/{fr_s['total_sampled']})"
                    if fr_s
                    else "—"
                )
                cmp_agg = (
                    f"**{fmt_pct(co_s['recall_at_all'])}** / {fmt_pct(co_s['recall_at_5'])} / {co_s['mrr']:.3f}"
                    if co_s
                    else "—"
                )
                a_fails = a_st.get("total_failures", sum(r.get("failures_total", 0) for r in a_st.get("repos", []))) if a_st else 0
                st_agg = (
                    f"**{fmt_pct(a_st['types']['known_rate'])}** / {fmt_pct(a_st['calls']['resolved_rate'])} / {a_fails:,}"
                    if a_st and a_st.get("repos_count", 0) > 0
                    else "—"
                )
                mp_cands = [
                    float(v)
                    for v in (
                        gd_s.get("max_server_phys_mb"),
                        ((a_comp or {}).get("summary") or {}).get("max_server_phys_mb"),
                    )
                    if v is not None
                ]
                mp_s = f"max **{max(mp_cands):.2f}**" if mp_cands else "—"
                lines.append(f"| **APP-STACK AGGREGATE** | — | {def_agg} | {ref_agg} | {cmp_agg} | {st_agg} | {mp_s} |")
            lines.append("")

        if isinstance(all_feat, dict):
            af_scip = all_feat.get("scip_parity")
            af_comp = all_feat.get("masked_completion")
            af_st = all_feat.get("analysis_stats")
            lines.append("### 11b. Default vs `--all-features` Dual-Perspective (`tower`, `hyper`, `tokio`)")
            lines.append("")
            lines.append("| Repo | Mode | Fns Analyzed | Def Exact / Raw Wrong (P95) | Refs Micro F1 (Silent) | Comp R@All / R@5 / MRR | `rsym stats` Types / Calls | LSP Phys MB |")
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
            # Pull default-feature baselines from Dev + Extended Regression for direct side-by-side comparison.
            def_scip_map = {r["name"]: r for r in ((sc.get("scip_parity") or {}).get("repos") or [])}
            def_scip_map.update({r["name"]: r for r in (((sc.get("holdout") or {}).get("scip_parity") or {}).get("repos") or [])})
            def_comp_map = {r["name"]: r for r in ((sc.get("masked_completion") or {}).get("repos") or [])}
            def_comp_map.update({r["name"]: r for r in (((sc.get("holdout") or {}).get("masked_completion") or {}).get("repos") or [])})
            def_st_map = {r["repo"]: r for r in ((sc.get("analysis_stats") or {}).get("repos") or [])}
            def_st_map.update({r["repo"]: r for r in (((sc.get("holdout") or {}).get("analysis_stats") or {}).get("repos") or [])})

            af_scip_map = {r["name"]: r for r in ((af_scip or {}).get("repos") or [])}
            af_comp_map = {r["name"]: r for r in ((af_comp or {}).get("repos") or [])}
            af_st_map = {r["repo"]: r for r in ((af_st or {}).get("repos") or [])}
            af_repos = sorted(
                set(af_scip_map) | set(af_comp_map) | set(af_st_map),
                key=lambda n: ({"tower-0.5.3": 0, "hyper-1.9.0": 1, "tokio-1.54.2": 2}.get(n, 99), n),
            )
            for rname in af_repos:
                for mode_lbl, smap, cmap, stmap in (
                    ("default", def_scip_map, def_comp_map, def_st_map),
                    ("`--all-features`", af_scip_map, af_comp_map, af_st_map),
                ):
                    rs = smap.get(rname)
                    rc = cmap.get(rname)
                    rst = stmap.get(rname)
                    fns_s = f"{rst['functions']:,}" if rst else "—"
                    def_s = (
                        f"{fmt_pct(rs['goto_def']['exact_match_rate'])} / {fmt_wrong_with_collisions(rs['goto_def'])} ({rs['goto_def']['latency_ms']['p95']:.1f}ms)"
                        if rs
                        else "—"
                    )
                    ref_s = (
                        f"{fmt_pct(rs['find_refs']['micro_f1'])} ({rs['find_refs']['silent_miss_symbols']}/{rs['find_refs']['total_sampled']})"
                        if rs
                        else "—"
                    )
                    cmp_s = (
                        f"{fmt_pct(rc['metrics']['overall']['recall_at_all'])} / {fmt_pct(rc['metrics']['overall']['recall_at_5'])} / {rc['metrics']['overall']['mrr']:.3f}"
                        if rc
                        else "—"
                    )
                    st_s = (
                        f"{fmt_pct(rst['types']['known_rate'])} / {fmt_pct(rst['calls']['resolved_rate'])}"
                        if rst
                        else "—"
                    )
                    phys_cands = []
                    if rs:
                        phys_cands.append(float(rs["goto_def"]["server_memory_post_soak"].get("phys_footprint_mb", 0.0)))
                    if rc:
                        phys_cands.append(float(rc["metrics"]["server_memory_post_soak"].get("phys_footprint_mb", 0.0)))
                    phys_s = f"{max(phys_cands):.2f}" if phys_cands else "—"
                    lines.append(f"| `{rname}` | {mode_lbl} | {fns_s} | {def_s} | {ref_s} | {cmp_s} | {st_s} | {phys_s} |")
            if af_scip or af_comp or af_st:
                gd_s = (af_scip or {}).get("summary", {}).get("goto_def") or {}
                fr_s = (af_scip or {}).get("summary", {}).get("find_refs") or {}
                co_s = (af_comp or {}).get("summary", {}).get("overall") or {}
                fns_agg = f"**{af_st['functions']:,}**" if af_st and af_st.get("repos_count", 0) > 0 else "—"
                def_agg = (
                    f"**{fmt_pct(gd_s['exact_match_rate'])}** / {fmt_wrong_with_collisions(gd_s)} (max {gd_s['max_p95_ms']:.1f}ms)"
                    if gd_s
                    else "—"
                )
                ref_agg = (
                    f"**{fmt_pct(fr_s['micro_f1'])}** ({fr_s['silent_miss_symbols']}/{fr_s['total_sampled']})"
                    if fr_s
                    else "—"
                )
                cmp_agg = (
                    f"**{fmt_pct(co_s['recall_at_all'])}** / {fmt_pct(co_s['recall_at_5'])} / {co_s['mrr']:.3f}"
                    if co_s
                    else "—"
                )
                st_agg = (
                    f"**{fmt_pct(af_st['types']['known_rate'])}** / {fmt_pct(af_st['calls']['resolved_rate'])}"
                    if af_st and af_st.get("repos_count", 0) > 0
                    else "—"
                )
                mp_cands = [
                    float(v)
                    for v in (
                        gd_s.get("max_server_phys_mb"),
                        ((af_comp or {}).get("summary") or {}).get("max_server_phys_mb"),
                    )
                    if v is not None
                ]
                mp_s = f"max **{max(mp_cands):.2f}**" if mp_cands else "—"
                lines.append(f"| **ALL-FEATURES AGGREGATE** | `--all-features` | {fns_agg} | {def_agg} | {ref_agg} | {cmp_agg} | {st_agg} | {mp_s} |")
            lines.append("")

    # 12c. Section 12: Compile-Verified Refactoring & Code-Action Soundness
    rcb = sc.get("refactor_compile_bench")
    if isinstance(rcb, dict) and rcb.get("aggregate"):
        agg = rcb["aggregate"]
        lines.append("## 12. Compile-Verified Refactoring & Code-Action Soundness (`bench/refactor_compile_bench.py`)")
        lines.append("")
        repo_list = ", ".join(f"`{r['repo']}`" for r in (rcb.get("repos") or []))
        lines.append(
            f"> Closed-loop compiler verification on isolated temporary workspace copies ({repo_list}): "
            "every applied cross-file `textDocument/rename` `WorkspaceEdit` and every structural `textDocument/codeAction` edit "
            "is applied via strict UTF-16 validation and verified by `cargo check` (source repos untouched)."
        )
        lines.append("")
        lines.append("### 12a. Cross-File `textDocument/rename` & Adversarial Fail-Closed Refusal")
        lines.append("")
        lines.append("| Repo | Rename Applied (Multi-File) | `cargo check` Pass | Broken Builds | Clean Refused | Adversarial Refused | Rename P50 / P95 (ms) | LSP Phys MB |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for r in rcb.get("repos") or []:
            rn = r["rename"]
            adv = r["adversarial_refusal"]
            lines.append(
                f"| `{r['repo']}` | {rn['applied']}/{rn['sampled']} ({rn['multi_file_applied']} multi-file) | "
                f"**{rn['applied_compile_pass']}/{rn['applied']} ({fmt_pct(rn['compile_soundness_rate'])})** | "
                f"**{rn['applied_compile_fail']}** | {rn['clean_refused']} | "
                f"**{adv['refused_safely']}/{adv['total']}** | "
                f"{rn['p50_ms']:.1f} / {rn['p95_ms']:.1f} | {r['phys_mb']:.2f} |"
            )
        lines.append(
            f"| **AGGREGATE** | **{agg['rename_applied']}/{agg['rename_sampled']}** ({agg['rename_multi_file_applied']} multi-file) | "
            f"**{agg['rename_compile_pass']}/{agg['rename_applied']} ({fmt_pct(agg['rename_soundness_rate'])})** | "
            f"**{agg['rename_compile_fail']}** | {agg['rename_clean_refused']} | "
            f"**{agg['adversarial_refused']}/{agg['adversarial_total']} ({fmt_pct(agg['adversarial_refusal_rate'])})** | "
            f"— | max **{agg['max_phys_mb']:.2f}** |"
        )
        lines.append("")
        lines.append("### 12b. Structural Code Actions (`cargo check` Closed-Loop Soundness)")
        lines.append("")
        lines.append("| Code Action | Verified Broken Sites | Offered (Rate) | `cargo check` Pass (Soundness) | Broken Builds | Max P95 (ms) |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        for act_name, ad in (agg.get("by_action") or {}).items():
            lines.append(
                f"| `{act_name}` | {ad['verified_broken_sites']} | "
                f"{ad['offered']}/{ad['verified_broken_sites']} ({fmt_pct(ad['offer_rate'])}) | "
                f"**{ad['compile_pass']}/{ad['offered']} ({fmt_pct(ad['soundness_rate'])})** | "
                f"{ad['compile_fail']} | {ad['max_p95_ms']:.1f} |"
            )
        lines.append(
            f"| **ALL CODE ACTIONS** | **{agg['actions_verified_broken']}** | "
            f"**{agg['actions_offered']}/{agg['actions_verified_broken']} ({fmt_pct(agg['actions_offer_rate'])})** | "
            f"**{agg['actions_compile_pass']}/{agg['actions_offered']} ({fmt_pct(agg['actions_soundness_rate'])})** | "
            f"**{agg['actions_compile_fail']}** | — |"
        )
        lines.append("")

    # 12d. Section 13: Incomplete / Broken Syntax-Tree & Live `DirtyOverlay` Typing
    bsb = sc.get("broken_syntax_bench")
    if isinstance(bsb, dict) and bsb.get("aggregate"):
        bagg = bsb["aggregate"]
        lines.append("## 13. Incomplete / Broken Syntax-Tree & Live `DirtyOverlay` Typing (`bench/broken_syntax_bench.py`)")
        lines.append("")
        lines.append(
            "> Evaluates `completion`, `signatureHelp`, `hover`, and `definition` across 8 realistic mid-typing broken-syntax & unsaved "
            "`DirtyOverlay` scenarios (`didChange` only, strictly read-only on disk with SHA-256 verification)."
        )
        lines.append("")
        lines.append("| Repo | Total Probes | Clean Hits | Broken Hits | Recovery Rate | Retention vs Clean | Crashes / RPC Errs / Disk Mutated | P50 / P95 (ms) | LSP Phys MB |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for r in bsb.get("repos") or []:
            lines.append(
                f"| `{r['repo']}` | {r['total_probes']} | {r['clean_hits']} | **{r['broken_hits']}** | "
                f"**{fmt_pct(r['overall_recovery_rate'])}** | **{fmt_pct(r['overall_retention_vs_clean'])}** | "
                f"**{r['crashes']} / {r['rpc_errors']} / {r['disk_files_mutated']}** | "
                f"{r['p50_ms']:.1f} / {r['p95_ms']:.1f} | {r['phys_mb']:.2f} |"
            )
        lines.append(
            f"| **AGGREGATE** | **{bagg['total_probes']}** | {bagg['clean_hits']} | **{bagg['broken_hits']}** | "
            f"**{fmt_pct(bagg['overall_recovery_rate'])}** | **{fmt_pct(bagg['overall_retention_vs_clean'])}** | "
            f"**{bagg['total_crashes']} / {bagg['total_rpc_errors']} / {bagg['total_disk_mutated']}** | "
            f"max P95 **{bagg['max_p95_ms']:.1f}** | max **{bagg['max_phys_mb']:.2f}** |"
        )
        lines.append("")
        by_sc = bagg.get("by_scenario") or {}
        if by_sc:
            lines.append("| Scenario | Probes | Clean Hits | Broken Hits | Recovery Rate | Retention vs Clean | Max P95 (ms) |")
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
            for sc_name, sd in by_sc.items():
                lines.append(
                    f"| `{sc_name}` | {sd['samples']} | {sd['clean_hits']} | {sd['broken_hits']} | "
                    f"**{fmt_pct(sd['recovery_rate'])}** | {fmt_pct(sd['retention_vs_clean'])} | {sd['max_p95_ms']:.1f} |"
                )
            lines.append("")

    # 14. Reproducibility
    lines.append("## Reproducibility")
    lines.append("")
    lines.append("```bash")
    lines.append("# 1. Self-introspection stats")
    lines.append("target/release/rsym --json stats --top 20 > bench/results/stats_rsym.json")
    lines.append("")
    lines.append("# 2. SCIP differential parity (pass --generate-scip on a fresh checkout; honors RSYM_CORPORA_DIR)")
    lines.append("python3 bench/scip_parity.py --bin-dir target/release --def-samples 500 --ref-samples 100")
    lines.append("")
    lines.append("# 3. Zero-oracle real-code masked completion")
    lines.append("python3 bench/masked_completion.py --bin-dir target/release --samples 400")
    lines.append("")
    lines.append("# 4. rust-analyzer $0 Conformance Suite + ratchet (1.100.1 sysroot matching CI)")
    lines.append("RUSTUP_TOOLCHAIN=1.100.1 python3 bench/ra_conformance.py --bin-dir target/release --from-catalog --ratchet")
    lines.append("")
    lines.append("# 5. Incremental git replay stability, cold parity & 30s idle memory reclaim")
    lines.append("python3 bench/git_replay.py --bin-dir target/release --include-idle")
    lines.append("")
    lines.append("# 6. AI Coding Agent CLI (`rsym --format agent`) vs fair `rg` benchmark")
    lines.append("python3 bench/agent_nav_bench.py --bin-dir target/release")
    lines.append("")
    lines.append("# 7. Extended Regression, Application-Stack & `--all-features` SCIP/Completion/Stats (pinned in bench/corpora.toml)")
    lines.append("RUSTUP_TOOLCHAIN=1.100.1 python3 bench/scip_parity.py --corpus appstack --bin-dir target/release --def-samples 500 --ref-samples 100")
    lines.append("RUSTUP_TOOLCHAIN=1.100.1 python3 bench/scip_parity.py --corpus all-features --all-features --bin-dir target/release --def-samples 500 --ref-samples 100")
    lines.append("python3 bench/masked_completion.py --corpus appstack --bin-dir target/release --samples 400")
    lines.append("python3 bench/masked_completion.py --corpus all-features --all-features --bin-dir target/release --samples 400")
    lines.append("")
    lines.append("# 8. Compile-verified cross-file rename & structural code actions (`cargo check` closed loop)")
    lines.append("RUSTUP_TOOLCHAIN=1.100.1 python3 bench/refactor_compile_bench.py --bin-dir target/release")
    lines.append("")
    lines.append("# 9. Incomplete / broken syntax-tree & live DirtyOverlay typing benchmark")
    lines.append("RUSTUP_TOOLCHAIN=1.100.1 python3 bench/broken_syntax_bench.py --bin-dir target/release")
    lines.append("")
    lines.append("# 10. Regenerate unified scorecard + GitHub Pages trend dashboard (add --baseline <prev.json> for deltas)")
    lines.append("python3 bench/scorecard.py --pages-dir docs/scorecard --strict-guardrails")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Historical Trend & Self-Contained GitHub Pages Generator (`docs/scorecard/`)
# ---------------------------------------------------------------------------


def _strip_legacy_e2e(obj: Any) -> Any:
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if k == "rsym_mcp" or "mcp" in k.lower():
                continue
            out[k] = _strip_legacy_e2e(v)
        return out
    if isinstance(obj, list):
        return [_strip_legacy_e2e(x) for x in obj if x != "rsym_mcp"]
    return obj


def extract_phase_snapshot(label: str, sc: dict[str, Any]) -> dict[str, Any]:
    """Extract a normalized historical snapshot from a schema v1 or v2 scorecard dict."""
    guards = sc.get("guardrails") or []
    eval_guards = [g for g in guards if g.get("status") != "N/A"]
    g_pass = sum(1 for g in eval_guards if g.get("status") == "PASS")
    g_tot = len(eval_guards)
    g_na = sum(1 for g in guards if g.get("status") == "N/A")
    core_guards = [g for g in eval_guards if g.get("id") in CORE_GUARDRAIL_IDS]
    core_pass = sum(1 for g in core_guards if g.get("status") == "PASS")
    core_tot = len(core_guards)

    conf = sc.get("conformance") or {}
    cs = conf.get("summary") or {}
    conf_by_feat: dict[str, Any] = {}
    for feat, fd in (conf.get("features") or {}).items():
        conf_by_feat[feat] = {
            "passed": int(fd.get("passed", 0) or 0),
            "in_scope": int(fd.get("in_scope", 0) or 0),
            "failed": int(fd.get("failed", 0) or 0),
            "out_of_scope": int(fd.get("out_of_scope", 0) or 0),
            "skipped_harness": int(fd.get("skipped_harness", 0) or 0),
            "upstream_total": int(fd.get("upstream_total", 0) or 0),
            "pass_rate": round(float(fd.get("pass_rate", 0.0) or 0.0), 6),
        }

    scip = sc.get("scip_parity") or {}
    scip_sum = scip.get("summary") or {}
    gd = scip_sum.get("goto_def") or {}
    fr = scip_sum.get("find_refs") or {}

    comp = sc.get("masked_completion") or {}
    comp_sum = comp.get("summary") or {}
    comp_ov = comp_sum.get("overall") or {}
    comp_dot = comp_sum.get("dot") or {}
    comp_path = comp_sum.get("path") or {}

    st = sc.get("analysis_stats") or {}
    st_ty = st.get("types") or {}
    st_ca = st.get("calls") or {}
    st_pa = st.get("paths") or {}
    st_fi = st.get("fields") or {}

    phys_candidates = [
        float(v)
        for v in (
            gd.get("max_server_phys_mb"),
            comp_sum.get("max_server_phys_mb"),
        )
        if v is not None
    ]
    lsp_max_phys = round(max(phys_candidates), 2) if phys_candidates else None

    gr = sc.get("git_replay") or None
    an = sc.get("agent_nav") or None
    an_sum = (an.get("summary") or {}) if isinstance(an, dict) else {}
    an_rsym = an_sum.get("rsym") or {}
    an_rg = an_sum.get("rg") or {}
    an_ac = an_sum.get("agent_contract") or {}

    metrics: dict[str, Any] = {
        "conformance_pass_rate": round(float(cs["pass_rate"]), 6) if "pass_rate" in cs else None,
        "conformance_passed": int(cs["passed"]) if "passed" in cs else None,
        "conformance_in_scope": int(cs["in_scope"]) if "in_scope" in cs else None,
        "conformance_out_of_scope": int(cs["out_of_scope"]) if "out_of_scope" in cs else None,
        "conformance_skipped_harness": int(cs["skipped_harness"]) if "skipped_harness" in cs else None,
        "conformance_upstream_total": int(cs["upstream_total"]) if "upstream_total" in cs else None,
        "scip_def_exact_rate": round(float(gd["exact_match_rate"]), 6) if "exact_match_rate" in gd else None,
        "scip_def_exact_count": int(gd["exact_match_count"]) if "exact_match_count" in gd else None,
        "scip_def_sampled": int(gd["total_sampled"]) if "total_sampled" in gd else None,
        "scip_def_honest_unres_rate": round(float(gd["honest_unresolved_rate"]), 6) if "honest_unresolved_rate" in gd else None,
        "scip_def_wrong_rate": round(float(gd["wrong_target_rate"]), 6) if "wrong_target_rate" in gd else None,
        "scip_def_wrong_count": int(gd["wrong_target_count"]) if "wrong_target_count" in gd else None,
        "scip_def_max_p95_ms": round(float(gd["max_p95_ms"]), 3) if "max_p95_ms" in gd else None,
        "scip_def_max_phys_mb": round(float(gd["max_server_phys_mb"]), 2) if "max_server_phys_mb" in gd else None,
        "scip_refs_micro_f1": round(float(fr["micro_f1"]), 6) if "micro_f1" in fr else None,
        "scip_refs_micro_precision": round(float(fr["micro_precision"]), 6) if "micro_precision" in fr else None,
        "scip_refs_micro_recall": round(float(fr["micro_recall"]), 6) if "micro_recall" in fr else None,
        "scip_refs_macro_f1": round(float(fr["macro_f1_mean"]), 6) if "macro_f1_mean" in fr else None,
        "scip_refs_silent_miss_syms": int(fr["silent_miss_symbols"]) if "silent_miss_symbols" in fr else None,
        "scip_refs_sampled": int(fr["total_sampled"]) if "total_sampled" in fr else None,
        "scip_refs_silent_miss_sym_rate": round(float(fr["silent_miss_symbol_rate"]), 6) if "silent_miss_symbol_rate" in fr else None,
        "scip_refs_silent_miss_fn_count": int(fr["silent_miss_fn_count"]) if "silent_miss_fn_count" in fr else None,
        "scip_refs_total_gt_refs": int(fr["total_gt_refs"]) if "total_gt_refs" in fr else None,
        "scip_refs_max_p95_ms": round(float(fr["max_p95_ms"]), 3) if "max_p95_ms" in fr else None,
        "comp_recall_at_all": round(float(comp_ov["recall_at_all"]), 6) if "recall_at_all" in comp_ov else None,
        "comp_recall_at_5": round(float(comp_ov["recall_at_5"]), 6) if "recall_at_5" in comp_ov else None,
        "comp_recall_at_1": round(float(comp_ov["recall_at_1"]), 6) if "recall_at_1" in comp_ov else None,
        "comp_mrr": round(float(comp_ov["mrr"]), 6) if "mrr" in comp_ov else None,
        "comp_hit_all": int(comp_ov["hit_all"]) if "hit_all" in comp_ov else None,
        "comp_total": int(comp_ov["total"]) if "total" in comp_ov else None,
        "comp_dot_recall_at_all": round(float(comp_dot["recall_at_all"]), 6) if "recall_at_all" in comp_dot else None,
        "comp_path_recall_at_all": round(float(comp_path["recall_at_all"]), 6) if "recall_at_all" in comp_path else None,
        "comp_max_p95_ms": round(float(comp_ov["max_p95_ms"]), 3) if "max_p95_ms" in comp_ov else None,
        "stats_type_coverage_rate": round(float(st_ty["known_rate"]), 6) if "known_rate" in st_ty else None,
        "stats_types_known": int(st_ty["known"]) if "known" in st_ty else None,
        "stats_types_total": int(st_ty["total"]) if "total" in st_ty else None,
        "stats_types_partial": int(st_ty["partially_unknown"]) if "partially_unknown" in st_ty else None,
        "stats_types_unknown": int(st_ty["unknown"]) if "unknown" in st_ty else None,
        "stats_functions": int(st["functions"]) if "functions" in st else None,
        "stats_call_resolution_rate": round(float(st_ca["resolved_rate"]), 6) if "resolved_rate" in st_ca else None,
        "stats_calls_resolved": int(st_ca["resolved"]) if "resolved" in st_ca else None,
        "stats_calls_total": int(st_ca["total"]) if "total" in st_ca else None,
        "stats_path_resolution_rate": round(float(st_pa["resolved_rate"]), 6) if "resolved_rate" in st_pa else None,
        "stats_paths_resolved": int(st_pa["resolved"]) if "resolved" in st_pa else None,
        "stats_paths_total": int(st_pa["total"]) if "total" in st_pa else None,
        "stats_field_resolution_rate": round(float(st_fi["resolved_rate"]), 6) if "resolved_rate" in st_fi else None,
        "stats_total_failures": int(st["total_failure_events"]) if "total_failure_events" in st else None,
        "stats_max_peak_phys_mb": round(float(st["max_peak_phys_mb"]), 2) if "max_peak_phys_mb" in st else None,
        "lsp_max_phys_mb": lsp_max_phys,
        "git_replay_consistency_pct": round(float(gr["consistency_pct"]), 2) if gr and gr.get("consistency_pct") is not None else None,
        "git_replay_matched": int(gr["consistency_matched"]) if gr and gr.get("consistency_matched") is not None else None,
        "git_replay_checked": int(gr["consistency_checked"]) if gr and gr.get("consistency_checked") is not None else None,
        "git_replay_commits": int(gr["commits_replayed"]) if gr and gr.get("commits_replayed") is not None else None,
        "git_replay_crashes": int(gr["crashes"]) if gr and gr.get("crashes") is not None else None,
        "git_replay_lsp_errors": int(gr["lsp_errors"]) if gr and gr.get("lsp_errors") is not None else None,
        "git_replay_didsave_p50_ms": (
            round(float(gr["body_edit_didsave_p50_ms"]), 2)
            if gr
            and int(gr.get("body_edit_replay_count") or 0) > 0
            and gr.get("body_edit_didsave_p50_ms") is not None
            else (
                round(float(gr["rs_only_didsave_p50_ms"]), 2)
                if gr
                and gr.get("rs_only_didsave_p50_ms") is not None
                and not (gr.get("rs_only_commits") is not None and int(gr.get("rs_only_commits") or 0) == 0)
                else None
            )
        ),
        "git_replay_didsave_p95_ms": (
            round(float(gr["body_edit_didsave_p95_ms"]), 2)
            if gr
            and int(gr.get("body_edit_replay_count") or 0) > 0
            and gr.get("body_edit_didsave_p95_ms") is not None
            else (
                round(float(gr["rs_only_didsave_p95_ms"]), 2)
                if gr
                and gr.get("rs_only_didsave_p95_ms") is not None
                and not (gr.get("rs_only_commits") is not None and int(gr.get("rs_only_commits") or 0) == 0)
                else None
            )
        ),
        "git_replay_real_didsave_p95_ms": (
            round(float((gr.get("real_rs_only_didsave_ms") or {}).get("p95")), 2)
            if gr and isinstance(gr.get("real_rs_only_didsave_ms"), dict) and (gr.get("real_rs_only_didsave_ms") or {}).get("p95") is not None
            else (
                round(float(gr["rs_only_didsave_p95_ms"]), 2)
                if gr
                and not isinstance(gr.get("real_rs_only_didsave_ms"), dict)
                and int(gr.get("body_edit_replay_count") or 0) == 0
                and gr.get("rs_only_didsave_p95_ms") is not None
                and int(gr.get("rs_only_commits") or 0) > 0
                else None
            )
        ),
        "git_replay_body_edit_soak_p95_ms": (
            round(float((gr.get("synthetic_body_edit_didsave_ms") or {}).get("p95")), 2)
            if gr and isinstance(gr.get("synthetic_body_edit_didsave_ms"), dict) and (gr.get("synthetic_body_edit_didsave_ms") or {}).get("p95") is not None
            else (
                round(float(gr["body_edit_didsave_p95_ms"]), 2)
                if gr
                and int(gr.get("body_edit_replay_count") or 0) > 0
                and gr.get("body_edit_didsave_p95_ms") is not None
                else None
            )
        ),
        "git_replay_max_phys_mb": round(float(gr["max_phys_mb"]), 2) if gr and gr.get("max_phys_mb") is not None else None,
        "git_replay_idle_phys_mb": round(float(gr["idle_phys_mb"]), 2) if gr and gr.get("idle_phys_mb") is not None else None,
        "agent_tasks": int(an_sum["tasks"]) if "tasks" in an_sum else None,
        "agent_rsym_micro_f1": round(float(an_rsym["micro_f1"]), 6) if "micro_f1" in an_rsym else None,
        "agent_rsym_micro_precision": round(float(an_rsym["micro_precision"]), 6) if "micro_precision" in an_rsym else None,
        "agent_rsym_micro_recall": round(float(an_rsym["micro_recall"]), 6) if "micro_recall" in an_rsym else None,
        "agent_rg_micro_f1": round(float(an_rg["micro_f1"]), 6) if "micro_f1" in an_rg else None,
        "agent_rg_micro_precision": round(float(an_rg["micro_precision"]), 6) if "micro_precision" in an_rg else None,
        "agent_f1_gain_pp": round(float(an_sum["f1_gain_pp"]), 2) if "f1_gain_pp" in an_sum else None,
        "agent_token_reduction_pct": round(float(an_sum["token_reduction_pct"]), 6) if "token_reduction_pct" in an_sum else None,
        "agent_snr_multiplier": round(float(an_sum["snr_multiplier_vs_rg"]), 2) if "snr_multiplier_vs_rg" in an_sum else None,
        "agent_rsym_tokens": int(an_rsym["total_tokens"]) if "total_tokens" in an_rsym else None,
        "agent_rg_tokens": int(an_rg["total_tokens"]) if "total_tokens" in an_rg else None,
        "agent_rsym_p50_ms": round(float((an_rsym.get("latency_ms") or {}).get("p50", 0.0)), 2) if an_rsym else None,
        "agent_rsym_p95_ms": round(float((an_rsym.get("latency_ms") or {}).get("p95", 0.0)), 2) if an_rsym else None,
        "agent_rg_p50_ms": round(float((an_rg.get("latency_ms") or {}).get("p50", 0.0)), 2) if an_rg else None,
        "agent_rg_p95_ms": round(float((an_rg.get("latency_ms") or {}).get("p95", 0.0)), 2) if an_rg else None,
        "agent_contract_passed": int(an_ac["passed"]) if "passed" in an_ac else None,
        "agent_contract_total": int(an_ac["total"]) if "total" in an_ac else None,
    }

    # Per-repo structured summary
    repos: dict[str, dict[str, Any]] = {}
    for r in scip.get("repos") or []:
        name = r["name"]
        ent = repos.setdefault(name, {"name": name, "tier": r.get("tier", "—")})
        g = r.get("goto_def") or {}
        f = r.get("find_refs") or {}
        mem = g.get("server_memory_post_soak") or {}
        ent["goto_def"] = {
            "sampled": int(g.get("total_sampled", 0) or 0),
            "exact_rate": round(float(g.get("exact_match_rate", 0.0) or 0.0), 6),
            "same_file_rate": round(float(g.get("same_file_diff_line_rate", 0.0) or 0.0), 6),
            "honest_unres_rate": round(float(g.get("honest_unresolved_rate", 0.0) or 0.0), 6),
            "wrong_rate": round(float(g.get("wrong_target_rate", 0.0) or 0.0), 6),
            "wrong_count": int(g.get("wrong_target_count", 0) or 0),
            "p50_ms": round(float((g.get("latency_ms") or {}).get("p50", 0.0) or 0.0), 3),
            "p95_ms": round(float((g.get("latency_ms") or {}).get("p95", 0.0) or 0.0), 3),
            "phys_mb": round(float(mem.get("phys_footprint_mb", 0.0) or 0.0), 2),
            "rss_mb": round(float(mem.get("ps_rss_mb", 0.0) or 0.0), 2),
        }
        ent["find_refs"] = {
            "sampled": int(f.get("total_sampled", 0) or 0),
            "gt_refs": int(f.get("total_gt_refs", 0) or 0),
            "micro_p": round(float(f.get("micro_precision", 0.0) or 0.0), 6),
            "micro_r": round(float(f.get("micro_recall", 0.0) or 0.0), 6),
            "micro_f1": round(float(f.get("micro_f1", 0.0) or 0.0), 6),
            "macro_f1": round(float(f.get("macro_f1", 0.0) or 0.0), 6),
            "honest_inc_syms": int(f.get("honest_incomplete_miss_symbols", 0) or 0),
            "target_unres_syms": int(f.get("target_unresolved_symbols", 0) or 0),
            "silent_miss_syms": int(f.get("silent_miss_symbols", 0) or 0),
            "silent_miss_occs": int(f.get("silent_miss_fn_count", 0) or 0),
            "p95_ms": round(float((f.get("latency_ms") or {}).get("p95", 0.0) or 0.0), 3),
        }

    for r in comp.get("repos") or []:
        name = r["name"]
        ent = repos.setdefault(name, {"name": name, "tier": r.get("tier", "—")})
        m = r.get("metrics") or {}
        ov = m.get("overall") or {}
        dt = m.get("dot") or {}
        pt = m.get("path") or {}
        mem = m.get("server_memory_post_soak") or {}
        ent["completion"] = {
            "sites": int(ov.get("total", 0) or 0),
            "r_all": round(float(ov.get("recall_at_all", 0.0) or 0.0), 6),
            "r_5": round(float(ov.get("recall_at_5", 0.0) or 0.0), 6),
            "r_1": round(float(ov.get("recall_at_1", 0.0) or 0.0), 6),
            "mrr": round(float(ov.get("mrr", 0.0) or 0.0), 6),
            "dot_r_all": round(float(dt.get("recall_at_all", 0.0) or 0.0), 6),
            "dot_mrr": round(float(dt.get("mrr", 0.0) or 0.0), 6),
            "path_r_all": round(float(pt.get("recall_at_all", 0.0) or 0.0), 6),
            "path_mrr": round(float(pt.get("mrr", 0.0) or 0.0), 6),
            "p50_ms": round(float((ov.get("latency_ms") or {}).get("p50", 0.0) or 0.0), 3),
            "p95_ms": round(float((ov.get("latency_ms") or {}).get("p95", 0.0) or 0.0), 3),
            "phys_mb": round(float(mem.get("phys_footprint_mb", 0.0) or 0.0), 2),
            "rss_mb": round(float(mem.get("ps_rss_mb", 0.0) or 0.0), 2),
        }

    for r in st.get("repos") or []:
        name = r["repo"]
        ent = repos.setdefault(name, {"name": name, "tier": "—"})
        ent["stats"] = {
            "crates": int(r.get("crates", 0) or 0),
            "files": int(r.get("files", 0) or 0),
            "functions": int(r.get("functions", 0) or 0),
            "types_known_rate": round(float((r.get("types") or {}).get("known_rate", 0.0) or 0.0), 6),
            "types_partial": int((r.get("types") or {}).get("partially_unknown", 0) or 0),
            "types_unknown": int((r.get("types") or {}).get("unknown", 0) or 0),
            "calls_rate": round(float((r.get("calls") or {}).get("resolved_rate", 0.0) or 0.0), 6),
            "paths_rate": round(float((r.get("paths") or {}).get("resolved_rate", 0.0) or 0.0), 6),
            "fields_rate": round(float((r.get("fields") or {}).get("resolved_rate", 0.0) or 0.0), 6),
            "failures_total": int(r.get("failures_total", 0) or 0),
            "elapsed_ms": round(float(r.get("elapsed_ms", 0.0) or 0.0), 2),
            "phys_mb": round(float(r.get("phys_mb", 0.0) or 0.0), 2),
            "peak_rss_mb": round(float(r.get("peak_rss_mb", 0.0) or 0.0), 2),
        }

    if isinstance(an, dict):
        for rname, rd in (an.get("by_repo") or {}).items():
            ent = repos.setdefault(rname, {"name": rname, "tier": "—"})
            ro = rd.get("rsym") or {}
            rr = rd.get("rg") or {}
            rc = rd.get("agent_contract") or {}
            ent["agent_nav"] = {
                "tasks": int(rd.get("tasks", 0) or 0),
                "rsym_f1": round(float(ro.get("micro_f1", 0.0) or 0.0), 6),
                "rg_f1": round(float(rr.get("micro_f1", 0.0) or 0.0), 6),
                "rsym_tokens": int(ro.get("total_tokens", 0) or 0),
                "rg_tokens": int(rr.get("total_tokens", 0) or 0),
                "token_reduction_pct": round(float(rd.get("token_reduction_pct", 0.0) or 0.0), 6),
                "snr_multiplier": round(float(rd.get("snr_multiplier_vs_rg", 0.0) or 0.0), 2),
                "contract_passed": int(rc.get("passed", 0) or 0),
                "contract_total": int(rc.get("total", 0) or 0),
            }

    return {
        "label": label,
        "generated_at": sc.get("generated_at", ""),
        "rsym_version": sc.get("rsym_version", "unknown"),
        "ra_version": sc.get("ra_version", "unknown"),
        "platform": sc.get("platform", "unknown"),
        "guardrails_passed": g_pass,
        "guardrails_total": g_tot,
        "guardrails_na": g_na,
        "core_guardrails_passed": core_pass,
        "core_guardrails_total": core_tot,
        "metrics": metrics,
        "conformance_by_feature": conf_by_feat,
        "guardrails": guards,
        "repos": repos,
    }


def _snapshots_same_metrics(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Return True when two extracted phase snapshots represent the exact same measured run."""
    am, bm = a.get("metrics") or {}, b.get("metrics") or {}
    keys = (
        "conformance_passed",
        "conformance_in_scope",
        "scip_def_exact_count",
        "scip_def_wrong_count",
        "scip_refs_silent_miss_syms",
        "scip_refs_micro_f1",
        "comp_hit_all",
        "comp_total",
        "stats_total_failures",
        "git_replay_didsave_p95_ms",
        "agent_rsym_micro_f1",
    )
    return all(am.get(k) == bm.get(k) for k in keys)


def parse_history_specs(specs: list[str] | None) -> list[tuple[str, str]]:
    """Parse CLI --history Label=path entries (or empty list when none are supplied)."""
    if specs is None:
        return [(lbl, p) for lbl, p in DEFAULT_HISTORY_CANDIDATES if os.path.isfile(p)]
    out: list[tuple[str, str]] = []
    for raw in specs:
        if "=" in raw:
            lbl, path = raw.split("=", 1)
            lbl = lbl.strip()
            path = path.strip()
        else:
            path = raw.strip()
            lbl = os.path.splitext(os.path.basename(path))[0]
        if not os.path.isfile(path):
            sys.exit(f"History snapshot file not found: {path}")
        out.append((lbl, path))
    return out


def build_history_payload(
    current_sc: dict[str, Any],
    history_specs: list[str] | None = None,
    current_label: str | None = None,
    existing_history: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Assemble machine-extracted multi-phase progression (`docs/scorecard/history.json`).

    When `existing_history` is supplied (via `--merge-existing-history`), all previously
    recorded historical phases are preserved even on CI runners without local baseline files,
    and any multi-repo sections omitted in a partial CI run (`--allow-partial`) are carried
    forward transparently rather than wiped out.
    """
    loaded: list[dict[str, Any]] = []
    if isinstance(existing_history, dict) and isinstance(existing_history.get("phases"), list):
        for prev_p in existing_history["phases"]:
            if isinstance(prev_p, dict) and prev_p.get("label"):
                loaded.append(json.loads(json.dumps(prev_p)))

    for lbl, path in parse_history_specs(history_specs):
        raw = load_json_opt(path)
        if raw is not None:
            snap = extract_phase_snapshot(lbl, raw)
            replaced_h = False
            for idx, ex in enumerate(loaded):
                if ex.get("label") == lbl:
                    loaded[idx] = snap
                    replaced_h = True
                    break
            if not replaced_h:
                loaded.append(snap)

    inferred_label = current_label
    if inferred_label is None:
        if loaded:
            # Check if current run matches the latest discovered baseline (avoid duplicate point)
            probe = extract_phase_snapshot("Current", current_sc)
            if _snapshots_same_metrics(loaded[-1], probe):
                inferred_label = loaded[-1]["label"]
            else:
                # Infer next Phase N / Wave N label when prior labels follow "Phase K" or "Wave K"
                last_lbl = loaded[-1]["label"]
                if last_lbl.startswith("Phase ") and last_lbl[6:].isdigit():
                    inferred_label = f"Phase {int(last_lbl[6:]) + 1}"
                elif last_lbl.startswith("Wave ") and last_lbl[5:].isdigit():
                    inferred_label = f"Wave {int(last_lbl[5:]) + 1}"
                else:
                    inferred_label = "Current"
        else:
            inferred_label = "Current"

    cur_snap = extract_phase_snapshot(inferred_label, current_sc)

    # Carry forward multi-repo data on partial CI refreshes so committed dashboard data is never wiped
    carried_forward: list[str] = []
    carried_guard_ids: set[str] = set()
    ex_latest = (existing_history or {}).get("latest") if isinstance(existing_history, dict) else None
    ex_prev_snap = loaded[-1] if loaded else None
    carried_forward_from: str | None = None
    if isinstance(existing_history, dict) and isinstance(ex_prev_snap, dict):
        ex_m = ex_prev_snap.get("metrics") or {}
        cur_m = cur_snap.get("metrics") or {}
        if current_sc.get("scip_parity") is None and ex_m.get("scip_def_exact_rate") is not None:
            carried_forward.append("scip_parity")
            for k, v in ex_m.items():
                if k.startswith("scip_") and cur_m.get(k) is None:
                    cur_m[k] = v
            if cur_m.get("lsp_max_phys_mb") is None and ex_m.get("lsp_max_phys_mb") is not None:
                cur_m["lsp_max_phys_mb"] = ex_m["lsp_max_phys_mb"]
        if current_sc.get("masked_completion") is None and ex_m.get("comp_recall_at_all") is not None:
            carried_forward.append("masked_completion")
            for k, v in ex_m.items():
                if k.startswith("comp_") and cur_m.get(k) is None:
                    cur_m[k] = v
        if current_sc.get("agent_nav") is None and ex_m.get("agent_rsym_micro_f1") is not None:
            carried_forward.append("agent_nav")
            for k, v in ex_m.items():
                if k.startswith("agent_") and cur_m.get(k) is None:
                    cur_m[k] = v
        # If partial CI only ran `rsym` stats (1 repo) while existing snapshot had multi-repo stats (>1 repos),
        # preserve multi-repo repo tabs while keeping `rsym`'s freshly measured CI stats.
        ex_repos = ex_prev_snap.get("repos") or {}
        cur_repos = cur_snap.get("repos") or {}
        for rname, rdata in ex_repos.items():
            if rname not in cur_repos:
                cur_repos[rname] = json.loads(json.dumps(rdata))
            else:
                for sec_k in ("goto_def", "find_refs", "completion", "agent_nav", "stats"):
                    if sec_k not in cur_repos[rname] and sec_k in rdata:
                        cur_repos[rname][sec_k] = json.loads(json.dumps(rdata[sec_k]))
        cur_snap["repos"] = cur_repos
        if len((current_sc.get("analysis_stats") or {}).get("repos") or []) < len(ex_repos) and ex_m.get("stats_type_coverage_rate") is not None:
            carried_forward.append("multi_repo_stats_aggregate")
            for k, v in ex_m.items():
                if k.startswith("stats_") and v is not None:
                    cur_m[k] = v
        # Carry forward non-evaluated guardrails from prior full snapshot while keeping live CI guardrails fresh
        cur_g_by_id = {g["id"]: g for g in (cur_snap.get("guardrails") or []) if isinstance(g, dict) and "id" in g}
        merged_guards = list(cur_snap.get("guardrails") or [])
        for eg in ex_prev_snap.get("guardrails") or []:
            if isinstance(eg, dict) and eg.get("id") and eg["id"] not in cur_g_by_id:
                carried_guard_ids.add(str(eg["id"]))
                merged_guards.append(json.loads(json.dumps(eg)))
        cur_snap["guardrails"] = merged_guards
        eval_mg = [g for g in merged_guards if g.get("status") != "N/A"]
        cur_snap["guardrails_passed"] = sum(1 for g in eval_mg if g.get("status") == "PASS")
        cur_snap["guardrails_total"] = len(eval_mg)
        cur_snap["guardrails_na"] = sum(1 for g in merged_guards if g.get("status") == "N/A")
        core_mg = [g for g in eval_mg if g.get("id") in CORE_GUARDRAIL_IDS]
        cur_snap["core_guardrails_passed"] = sum(1 for g in core_mg if g.get("status") == "PASS")
        cur_snap["core_guardrails_total"] = len(core_mg)
        if carried_forward or carried_guard_ids:
            carried_forward_from = str(ex_prev_snap.get("label") or "previous")

    replaced = False
    for idx, existing in enumerate(loaded):
        if existing["label"] == inferred_label:
            loaded[idx] = cur_snap
            replaced = True
            break
    if not replaced:
        loaded.append(cur_snap)

    # Guardrail transitions vs previous phase (if any)
    prev_snap = loaded[-2] if len(loaded) >= 2 else None
    prev_guards = {g["id"]: g for g in (prev_snap.get("guardrails") or [])} if prev_snap else {}
    transitions = []
    for g in cur_snap.get("guardrails") or []:
        pg = prev_guards.get(g["id"])
        transitions.append(
            {
                "id": g["id"],
                "name": g["name"],
                "threshold": g["threshold"],
                "core": g["id"] in CORE_GUARDRAIL_IDS,
                "provenance": "carried_forward" if g["id"] in carried_guard_ids else "measured",
                "before_status": pg["status"] if pg else None,
                "before_measured": pg["measured"] if pg else None,
                "after_status": g["status"],
                "after_measured": g["measured"],
                "value": g.get("value"),
            }
        )

    # Stats FailureReason deltas vs previous phase (if baseline was passed or prev exists)
    cur_pareto = (current_sc.get("pareto_top10") or {}).get("stats_failure_reasons_top10") or []
    base_pareto_deltas = ((current_sc.get("deltas") or {}).get("analysis_stats") or {}).get("pareto_deltas") or {}
    enriched_stats_pareto = []
    for item in cur_pareto:
        entry = dict(item)
        pd = base_pareto_deltas.get(item["reason"])
        if pd:
            entry["before_count"] = pd.get("before_count")
            entry["delta"] = pd.get("delta")
            entry["pct_change"] = pd.get("pct_change")
        enriched_stats_pareto.append(entry)

    def _carry(key: str, cur_val: Any) -> Any:
        if cur_val is not None:
            return cur_val
        if isinstance(ex_latest, dict) and ex_latest.get(key) is not None:
            if key not in carried_forward:
                carried_forward.append(key)
            return json.loads(json.dumps(ex_latest[key]))
        return None

    cross_pareto = (current_sc.get("pareto_top10") or {}).get("cross_yardstick_top10") or []
    if not cross_pareto and isinstance(ex_latest, dict) and ex_latest.get("pareto_cross_top10"):
        cross_pareto = json.loads(json.dumps(ex_latest["pareto_cross_top10"]))
    if not enriched_stats_pareto and isinstance(ex_latest, dict) and ex_latest.get("pareto_stats_top10"):
        enriched_stats_pareto = json.loads(json.dumps(ex_latest["pareto_stats_top10"]))

    measured_in_this_run = list((current_sc.get("run_provenance") or {}).get("measured_in_this_run") or [])
    if not measured_in_this_run:
        for sec_name in (
            "conformance",
            "scip_parity",
            "masked_completion",
            "git_replay",
            "agent_nav",
            "agent_e2e",
            "holdout",
            "appstack",
            "all_features",
            "refactor_compile_bench",
            "broken_syntax_bench",
            "proc_macro_compare",
            "binary_sizes",
        ):
            if current_sc.get(sec_name) is not None:
                measured_in_this_run.append(sec_name)
        if (current_sc.get("analysis_stats") or {}).get("repos_count", 0) > 0:
            measured_in_this_run.append("analysis_stats")

    latest_git_replay = _carry("git_replay", current_sc.get("git_replay"))
    latest_agent_nav = _carry("agent_nav", current_sc.get("agent_nav"))
    latest_agent_e2e = _strip_legacy_e2e(_carry("agent_e2e", current_sc.get("agent_e2e")))
    latest_ra_reference = _carry("ra_reference", current_sc.get("ra_reference"))
    latest_binary_sizes = _carry("binary_sizes", current_sc.get("binary_sizes"))
    latest_holdout = _carry("holdout", current_sc.get("holdout"))
    latest_appstack = _carry("appstack", current_sc.get("appstack"))
    latest_all_features = _carry("all_features", current_sc.get("all_features"))
    latest_refactor = _carry("refactor_compile_bench", current_sc.get("refactor_compile_bench"))
    latest_broken_syntax = _carry("broken_syntax_bench", current_sc.get("broken_syntax_bench"))
    latest_proc_macro = _carry("proc_macro_compare", current_sc.get("proc_macro_compare"))

    if (carried_forward or carried_guard_ids) and carried_forward_from is None and isinstance(ex_prev_snap, dict):
        carried_forward_from = str(ex_prev_snap.get("label") or "previous")

    history_doc = {
        "schema_version": 1,
        "generated_at": current_sc.get("generated_at", ""),
        "rsym_version": current_sc.get("rsym_version", "unknown"),
        "ra_version": (
            current_sc.get("ra_version")
            if current_sc.get("ra_version") and current_sc.get("ra_version") != "unknown"
            else (existing_history or {}).get("ra_version", "unknown")
        ),
        "platform": current_sc.get("platform", "unknown"),
        "latest_label": inferred_label,
        "previous_label": prev_snap["label"] if prev_snap else None,
        "phases": loaded,
        "latest": {
            "label": inferred_label,
            "guardrail_transitions": transitions,
            "git_replay": latest_git_replay,
            "agent_nav": latest_agent_nav,
            "agent_e2e": latest_agent_e2e,
            "ra_reference": latest_ra_reference,
            "binary_sizes": latest_binary_sizes,
            "holdout": latest_holdout,
            "appstack": latest_appstack,
            "all_features": latest_all_features,
            "refactor_compile_bench": latest_refactor,
            "broken_syntax_bench": latest_broken_syntax,
            "proc_macro_compare": latest_proc_macro,
            "pareto_stats_top10": enriched_stats_pareto,
            "pareto_cross_top10": cross_pareto,
            "measured_in_this_run": measured_in_this_run,
            "carried_forward_from": carried_forward_from if (carried_forward or carried_guard_ids) else None,
            "partial_refresh_carried_forward": carried_forward,
        },
    }
    return sanitize_output_tree(history_doc)


def render_pages_html(history: dict[str, Any]) -> str:
    """
    Render a 100% self-contained, zero-external-CDN static GitHub Pages dashboard
    (`docs/scorecard/index.html`) that embeds `history.json` inline so opening via
    `file://` or GitHub Pages works cleanly with zero network requests and zero CORS errors.
    """
    embedded_json = json.dumps(history, separators=(",", ":")).replace("</", "<\\/")
    page_title = html_lib.escape(f"rsym Semantic Scorecard — {history.get('latest_label', 'Latest')}")
    rsym_ver = html_lib.escape(str(history.get("rsym_version", "rsym 0.1.0")))
    ra_ver = html_lib.escape(str(history.get("ra_version", "rust-analyzer")))
    plat = html_lib.escape(str(history.get("platform", "")))
    gen_at = html_lib.escape(str(history.get("generated_at", ""))[:19].replace("T", " ") + " UTC")

    template = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg%20xmlns%3D'http://www.w3.org/2000/svg'%20viewBox%3D'0%200%20128%20128'%3E%3Cstyle%3E@media%20(prefers-color-scheme:dark)%7Bpath%7Bfill:%23FFA34D%7D%7D%3C/style%3E%3Cpath%20fill%3D'%23BD470C'%20d%3D'M8%2036%2064%204%20120%2036%2092%2052%2064%2036%208%2068ZM8%2080%2036%2064V108L8%20124ZM46.5%2058%2064%2048%2081.5%2058%2064%2068ZM46.5%2090%20120%2048V80L95.5%2094%20120%20108%2092%20124%2046.5%2098Z'/%3E%3C/svg%3E" />
  <title>__PAGE_TITLE__</title>
  <style>
    :root {
      --bg: #F6F8FA;
      --surface: #FFFFFF;
      --surface-2: #F0F3F6;
      --border: #D8DEE4;
      --border-subtle: #E5E9EF;
      --text: #161C24;
      --muted: #536171;
      --accent: #C2651A;
      --accent-soft: rgba(194, 101, 26, 0.12);
      --green: #1A7F37;
      --green-soft: rgba(26, 127, 55, 0.12);
      --red: #CF222E;
      --red-soft: rgba(207, 34, 46, 0.12);
      --blue: #0969DA;
      --violet: #8250DF;
      --teal: #0E7490;
      --amber: #B45309;
      --track: #E6EBF1;
      --shadow: 0 1px 3px rgba(22, 28, 36, 0.06), 0 4px 14px rgba(22, 28, 36, 0.04);
      --mono: ui-monospace, "SFMono-Regular", Menlo, Consolas, "Liberation Mono", monospace;
      --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
    }
    [data-theme="dark"] {
      --bg: #0D1117;
      --surface: #161B22;
      --surface-2: #1C232C;
      --border: #30363D;
      --border-subtle: #21262D;
      --text: #F0F4F8;
      --muted: #9BA7B6;
      --accent: #F39A4A;
      --accent-soft: rgba(243, 154, 74, 0.14);
      --green: #3FB950;
      --green-soft: rgba(63, 185, 80, 0.15);
      --red: #F85149;
      --red-soft: rgba(248, 81, 73, 0.16);
      --blue: #58A6FF;
      --violet: #BC8CFF;
      --teal: #39C5CF;
      --amber: #E3B341;
      --track: #232B35;
      --shadow: 0 1px 2px rgba(0, 0, 0, 0.35), 0 6px 20px rgba(0, 0, 0, 0.25);
    }
    * { box-sizing: border-box; }
    html, body {
      margin: 0;
      padding: 0;
      background: var(--bg);
      color: var(--text);
      font-family: var(--sans);
      font-size: 14px;
      line-height: 1.5;
      -webkit-font-smoothing: antialiased;
    }
    a { color: var(--accent); text-decoration: none; }
    a:hover { text-decoration: underline; }
    .container {
      max-width: 1280px;
      margin: 0 auto;
      padding: 20px 20px 56px;
    }
    .topbar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 18px 22px;
      box-shadow: var(--shadow);
      margin-bottom: 22px;
    }
    .brand-block {
      display: flex;
      align-items: center;
      gap: 14px;
      min-width: 240px;
    }
    .brand-title {
      font-size: 20px;
      font-weight: 700;
      letter-spacing: -0.02em;
      margin: 0;
    }
    .brand-sub {
      color: var(--muted);
      font-size: 12.5px;
      margin-top: 2px;
    }
    .meta-row {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
    }
    .pill {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 4px 10px;
      border-radius: 999px;
      border: 1px solid var(--border);
      background: var(--surface-2);
      color: var(--text);
      font-size: 12px;
      font-weight: 500;
      font-family: var(--mono);
    }
    .pill.pass { border-color: var(--green); background: var(--green-soft); color: var(--green); font-weight: 600; }
    .pill.accent { border-color: var(--accent); background: var(--accent-soft); color: var(--accent); font-weight: 600; }
    .btn {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 6px 12px;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: var(--surface-2);
      color: var(--text);
      font-size: 12.5px;
      font-weight: 600;
      cursor: pointer;
      transition: border-color 0.15s, background 0.15s;
    }
    .btn:hover { border-color: var(--accent); }
    .btn.active {
      background: var(--accent);
      border-color: var(--accent);
      color: #FFFFFF;
    }
    [data-theme="dark"] .btn.active { color: #0D1117; }
    .section {
      margin-top: 26px;
    }
    .section-head {
      display: flex;
      flex-wrap: wrap;
      align-items: baseline;
      justify-content: space-between;
      gap: 10px;
      margin-bottom: 12px;
    }
    .section-title {
      font-size: 17px;
      font-weight: 700;
      letter-spacing: -0.015em;
      margin: 0;
    }
    .section-desc {
      color: var(--muted);
      font-size: 12.5px;
      margin: 0;
    }
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 14px;
    }
    @media (max-width: 980px) { .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
    @media (max-width: 640px) { .kpi-grid { grid-template-columns: 1fr; } }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px 18px;
      box-shadow: var(--shadow);
    }
    .kpi-top {
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 8px;
    }
    .kpi-label {
      font-size: 12.5px;
      font-weight: 600;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.03em;
    }
    .kpi-val-row {
      display: flex;
      align-items: baseline;
      gap: 10px;
      margin: 6px 0 8px;
    }
    .kpi-val {
      font-size: 28px;
      font-weight: 750;
      font-variant-numeric: tabular-nums;
      letter-spacing: -0.02em;
    }
    .delta {
      display: inline-flex;
      align-items: center;
      padding: 2px 7px;
      border-radius: 6px;
      font-size: 11.5px;
      font-weight: 600;
      font-family: var(--mono);
      font-variant-numeric: tabular-nums;
    }
    .delta.pos { background: var(--green-soft); color: var(--green); }
    .delta.neg { background: var(--red-soft); color: var(--red); }
    .delta.neu { background: var(--surface-2); color: var(--muted); }
    .kpi-detail {
      color: var(--muted);
      font-size: 12px;
      margin-top: 8px;
    }
    .progress-svg {
      display: block;
      width: 100%;
      height: 8px;
    }
    .two-col {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 16px;
    }
    @media (max-width: 960px) { .two-col { grid-template-columns: 1fr; } }
    .chart-controls {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin-bottom: 10px;
    }
    .series-pill {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 3px 9px;
      border-radius: 999px;
      border: 1px solid var(--border);
      background: var(--surface-2);
      color: var(--text);
      font-size: 11.5px;
      font-weight: 600;
      cursor: pointer;
      user-select: none;
      opacity: 0.45;
      transition: opacity 0.15s, border-color 0.15s;
    }
    .series-pill.on { opacity: 1; }
    .dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      display: inline-block;
    }
    .chart-wrap {
      position: relative;
      width: 100%;
    }
    .chart-wrap svg {
      width: 100%;
      height: auto;
      display: block;
    }
    .tooltip {
      position: absolute;
      pointer-events: none;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px 12px;
      box-shadow: var(--shadow);
      font-size: 12px;
      z-index: 20;
      min-width: 185px;
      display: none;
    }
    .tooltip-title {
      font-weight: 700;
      margin-bottom: 6px;
      border-bottom: 1px solid var(--border-subtle);
      padding-bottom: 4px;
    }
    .tooltip-row {
      display: flex;
      justify-content: space-between;
      gap: 12px;
      font-family: var(--mono);
      font-variant-numeric: tabular-nums;
      margin: 2px 0;
    }
    .table-wrap {
      overflow-x: auto;
      width: 100%;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }
    th, td {
      padding: 9px 10px;
      border-bottom: 1px solid var(--border-subtle);
      text-align: left;
      white-space: nowrap;
    }
    th {
      font-size: 11.5px;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--muted);
      font-weight: 700;
      background: var(--surface-2);
    }
    td.num, th.num {
      text-align: right;
      font-family: var(--mono);
      font-variant-numeric: tabular-nums;
    }
    td.wrap { white-space: normal; max-width: 380px; }
    tr.agg-row td {
      font-weight: 700;
      background: var(--surface-2);
      border-top: 1px solid var(--border);
    }
    .badge {
      display: inline-flex;
      align-items: center;
      gap: 4px;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 700;
      font-family: var(--mono);
    }
    .badge.pass { background: var(--green-soft); color: var(--green); }
    .badge.fail { background: var(--red-soft); color: var(--red); }
    .badge.na { background: var(--surface-2); color: var(--muted); border: 1px solid var(--border); }
    .badge.carried { background: var(--surface-2); color: var(--amber); border: 1px solid var(--border); }
    .provenance-bar {
      display: none;
      margin-bottom: 18px;
      padding: 10px 14px;
      border-radius: 10px;
      background: var(--surface);
      border: 1px solid var(--border);
      font-size: 12.5px;
      color: var(--muted);
      line-height: 1.5;
    }
    .provenance-bar strong { color: var(--text); }
    .badge.flip {
      background: var(--green);
      color: #FFFFFF;
    }
    [data-theme="dark"] .badge.flip { color: #0D1117; }
    .cap-row {
      display: grid;
      grid-template-columns: 180px 1fr 215px;
      align-items: center;
      gap: 12px;
      padding: 7px 0;
      border-bottom: 1px solid var(--border-subtle);
    }
    @media (max-width: 680px) {
      .cap-row { grid-template-columns: 1fr; gap: 4px; }
    }
    .cap-name {
      font-family: var(--mono);
      font-size: 12.5px;
      font-weight: 600;
    }
    .cap-bar-track {
      position: relative;
      height: 14px;
      background: var(--track);
      border-radius: 6px;
      overflow: visible;
    }
    .cap-bar-fill {
      height: 100%;
      border-radius: 6px;
      background: linear-gradient(90deg, var(--accent), var(--green));
      transition: width 0.35s ease;
    }
    .cap-bar-marker {
      position: absolute;
      top: -3px;
      bottom: -3px;
      width: 2.5px;
      background: var(--text);
      opacity: 0.55;
      border-radius: 2px;
    }
    .cap-meta {
      text-align: right;
      font-family: var(--mono);
      font-size: 12px;
      font-variant-numeric: tabular-nums;
    }
    .tabs {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin-bottom: 14px;
    }
    .code-box {
      position: relative;
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px 16px;
      font-family: var(--mono);
      font-size: 12px;
      overflow-x: auto;
      white-space: pre;
      line-height: 1.55;
    }
    .copy-btn {
      position: absolute;
      top: 10px;
      right: 10px;
    }
    .sub-grid-4 {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 10px;
      margin-bottom: 14px;
    }
    @media (max-width: 820px) { .sub-grid-4 { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
    .mini-stat {
      background: var(--surface-2);
      border: 1px solid var(--border-subtle);
      border-radius: 10px;
      padding: 10px 12px;
    }
    .mini-stat-label {
      font-size: 11px;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.04em;
      font-weight: 600;
    }
    .mini-stat-val {
      font-size: 19px;
      font-weight: 700;
      font-family: var(--mono);
      font-variant-numeric: tabular-nums;
      margin-top: 2px;
    }
    .mini-stat-sub {
      font-size: 11.5px;
      color: var(--muted);
      margin-top: 2px;
    }
    .footer {
      margin-top: 36px;
      padding-top: 16px;
      border-top: 1px solid var(--border);
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      gap: 10px;
      color: var(--muted);
      font-size: 12px;
    }
    code {
      font-family: var(--mono);
      font-size: 12px;
      background: var(--surface-2);
      padding: 1px 5px;
      border-radius: 5px;
    }
  </style>
</head>
<body>
  <div class="container">
    <header class="topbar">
      <div class="brand-block">
        <svg width="42" height="42" viewBox="0 0 128 128" role="img" aria-label="rsym logo">
          <style>[data-theme="dark"] .rsym-mark { fill: #FFA34D }</style>
          <path class="rsym-mark" fill="#BD470C" d="M8 36 64 4 120 36 92 52 64 36 8 68ZM8 80 36 64V108L8 124ZM46.5 58 64 48 81.5 58 64 68ZM46.5 90 120 48V80L95.5 94 120 108 92 124 46.5 98Z"/>
        </svg>
        <div>
          <h1 class="brand-title">rsym Semantic Scorecard</h1>
          <div class="brand-sub">Zero-Salsa CAS + Ephemeral Tier 2 &middot; Real-World 5-Repo Progress Dashboard</div>
        </div>
      </div>
      <div class="meta-row">
        <span class="pill accent" id="phase-pill">__RSYM_VER__</span>
        <span class="pill pass" id="guard-pill">Guardrails</span>
        <span class="pill" title="Reference SCIP Oracle">__RA_VER__</span>
        <span class="pill">__PLATFORM__</span>
        <a class="btn" href="https://github.com/rsym-dev/rsym/blob/main/docs/SCORECARD.md">SCORECARD.md</a>
        <a class="btn" href="./history.json">history.json</a>
        <button class="btn" id="theme-toggle" type="button" aria-label="Toggle color theme">Theme</button>
      </div>
    </header>

    <div class="provenance-bar" id="provenance-bar"></div>

    <section class="section">
      <div class="section-head">
        <h2 class="section-title">Executive Summary</h2>
        <p class="section-desc" id="exec-subtitle">Auto-generated from machine-measured benchmark artifacts &middot; __GEN_AT__</p>
      </div>
      <div class="kpi-grid" id="kpi-grid"></div>
    </section>

    <section class="section">
      <div class="section-head">
        <h2 class="section-title">Historical Progression</h2>
        <p class="section-desc">Interactive SVG trend charts extracted verbatim from recorded baselines (zero hand-edited numbers)</p>
      </div>
      <div class="two-col">
        <div class="card">
          <div class="section-head" style="margin-bottom:8px;">
            <h3 class="section-title" style="font-size:15px;">Semantic Accuracy Across Phases (%)</h3>
          </div>
          <div class="chart-controls" id="trend-toggles"></div>
          <div class="chart-wrap" id="trend-chart-wrap">
            <svg id="trend-svg" viewBox="0 0 600 290"></svg>
            <div class="tooltip" id="trend-tooltip"></div>
          </div>
        </div>
        <div class="card">
          <div class="section-head" style="margin-bottom:8px;">
            <h3 class="section-title" style="font-size:15px;">Failure Burn-Down &amp; Soundness Guardrails</h3>
            <div class="chart-controls" style="margin-bottom:0;">
              <button class="btn active" type="button" data-burn="failures">Failures Burn-Down</button>
              <button class="btn" type="button" data-burn="errors">Soundness / Honesty %</button>
            </div>
          </div>
          <div class="chart-wrap" id="burn-chart-wrap">
            <svg id="burn-svg" viewBox="0 0 600 290"></svg>
            <div class="tooltip" id="burn-tooltip"></div>
          </div>
        </div>
      </div>
    </section>

    <section class="section">
      <div class="section-head">
        <h2 class="section-title">Soundness, Honesty &amp; Resource Guardrails</h2>
        <div class="chart-controls" id="guard-filters" style="margin-bottom:0;">
          <button class="btn active" type="button" data-gfilter="all">All</button>
          <button class="btn" type="button" data-gfilter="PASS">PASS</button>
          <button class="btn" type="button" data-gfilter="FAIL">FAIL</button>
          <button class="btn" type="button" data-gfilter="NA">N/A</button>
          <button class="btn" type="button" data-gfilter="core">Core 8</button>
        </div>
      </div>
      <div class="card">
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Guardrail</th>
                <th>Target</th>
                <th id="guard-prev-hdr">Previous</th>
                <th>Measured (Now)</th>
                <th>Status / Transition</th>
              </tr>
            </thead>
            <tbody id="guard-tbody"></tbody>
          </table>
        </div>
      </div>
    </section>

    <section class="section">
      <div class="section-head">
        <h2 class="section-title">rust-analyzer <code>$0</code> Conformance Suite (11 Capabilities)</h2>
        <div class="chart-controls" style="margin-bottom:0;">
          <button class="btn active" type="button" data-capbase="prev" id="cap-vs-prev">vs Previous</button>
          <button class="btn" type="button" data-capbase="first" id="cap-vs-first">vs First Baseline</button>
          <button class="btn" type="button" data-capsort="rate" id="cap-sort-btn">Sort by Rate</button>
        </div>
      </div>
      <div class="card" id="cap-container"></div>
    </section>

    <section class="section">
      <div class="section-head">
        <h2 class="section-title">5-Repository Corpus Breakdown</h2>
        <p class="section-desc">Stratified across L1 (<code>rsym</code>), L2 (<code>ripgrep</code>, <code>serde</code>, <code>clap</code>), and L3 (<code>tokio</code>)</p>
      </div>
      <div class="card">
        <div class="tabs" id="repo-tabs"></div>
        <div id="repo-panel"></div>
      </div>
    </section>

    <section class="section" id="pareto-frontier-section">
      <div class="section-head">
        <h2 class="section-title">AI Agent Workflows &amp; Measured Resource Summary</h2>
        <p class="section-desc">Apples-to-apples <code>rsym</code> vs fair <code>rg</code> agent workflows and measured daemon memory/latency (missing metrics shown as N/A)</p>
      </div>
      <div class="two-col">
        <div class="card">
          <h3 class="section-title" style="font-size:15px; margin-bottom:10px;">AI Agent Workflows: rsym vs Fair <code>rg</code></h3>
          <div class="chart-wrap">
            <svg id="agent-wf-svg" viewBox="0 0 600 300"></svg>
          </div>
        </div>
        <div class="card">
          <h3 class="section-title" style="font-size:15px; margin-bottom:10px;">Measured Memory &amp; Latency (Exact Metric Units)</h3>
          <div class="table-wrap" id="frontier-table-wrap"></div>
        </div>
      </div>
    </section>

    <section class="section" id="git-replay-section" style="display:none;">
      <div class="section-head">
        <h2 class="section-title">Incremental Editing Stability &amp; Cold Parity (<code>bench/git_replay.py</code>)</h2>
        <p class="section-desc" id="replay-subtitle"></p>
      </div>
      <div class="card" id="replay-card"></div>
    </section>

    <section class="section" id="holdout-section" style="display:none;">
      <div class="section-head">
        <h2 class="section-title">Extended Regression Corpus (<code>Dev</code> vs <code>Extended Regression</code>)</h2>
        <p class="section-desc" id="holdout-subtitle"></p>
      </div>
      <div class="card" id="holdout-card"></div>
    </section>

    <section class="section" id="proc-macro-section" style="display:none;">
      <div class="section-head">
        <h2 class="section-title">Untrusted Default vs Opt-In <code>--proc-macros</code> Comparison</h2>
        <p class="section-desc">Security-first default (proc-macro execution disabled) vs opt-in pre-compiled dylib expansion</p>
      </div>
      <div class="card" id="proc-macro-card"></div>
    </section>

    <section class="section" id="agent-e2e-section" style="display:none;">
      <div class="section-head">
        <h2 class="section-title">Real Coding Agent End-to-End A/B Evaluation (<code>rg</code> + Read vs <code>rsym</code> CLI)</h2>
        <p class="section-desc" id="agent-e2e-subtitle"></p>
      </div>
      <div class="card" id="agent-e2e-card"></div>
    </section>

    <section class="section" id="appstack-section" style="display:none;">
      <div class="section-head">
        <h2 class="section-title">Application-Stack Corpus &amp; <code>--all-features</code> Dual-Perspective</h2>
        <p class="section-desc" id="appstack-subtitle"></p>
      </div>
      <div class="card" id="appstack-card"></div>
    </section>

    <section class="section" id="refactor-section" style="display:none;">
      <div class="section-head">
        <h2 class="section-title">Compile-Verified Refactoring &amp; Code-Action Soundness (<code>bench/refactor_compile_bench.py</code>)</h2>
        <p class="section-desc" id="refactor-subtitle"></p>
      </div>
      <div class="card" id="refactor-card"></div>
    </section>

    <section class="section" id="broken-syntax-section" style="display:none;">
      <div class="section-head">
        <h2 class="section-title">Incomplete / Broken Syntax-Tree &amp; Live <code>DirtyOverlay</code> Typing (<code>bench/broken_syntax_bench.py</code>)</h2>
        <p class="section-desc" id="broken-syntax-subtitle"></p>
      </div>
      <div class="card" id="broken-syntax-card"></div>
    </section>

    <section class="section">
      <div class="section-head">
        <h2 class="section-title">Top-10 Pareto Failure Bottlenecks</h2>
        <div class="chart-controls" style="margin-bottom:0;">
          <button class="btn active" type="button" data-ptab="stats"><code>rsym stats</code> Top-10</button>
          <button class="btn" type="button" data-ptab="cross">Cross-Yardstick Top-10</button>
        </div>
      </div>
      <div class="card">
        <div class="table-wrap" id="pareto-table-wrap"></div>
      </div>
    </section>

    <section class="section">
      <div class="section-head">
        <h2 class="section-title">Reproducibility</h2>
        <p class="section-desc">All numbers above are regenerated from raw JSON outputs via <code>bench/scorecard.py</code></p>
      </div>
      <div class="code-box" id="repro-box"><button class="btn copy-btn" id="copy-repro" type="button">Copy</button># 1. Self-introspection stats (rsym + external corpora)
target/release/rsym --json stats --top 20 &gt; bench/results/stats_rsym.json

# 2. SCIP differential parity (pass --generate-scip on a fresh checkout; honors RSYM_CORPORA_DIR)
RUSTUP_TOOLCHAIN=1.100.1 python3 bench/scip_parity.py --bin-dir target/release --def-samples 500 --ref-samples 100

# 3. Zero-oracle real-code masked completion (in-memory only, SHA-256 disk-verified)
python3 bench/masked_completion.py --bin-dir target/release --samples 400

# 4. rust-analyzer $0 Conformance Suite + ratchet (1.100.1 sysroot)
RUSTUP_TOOLCHAIN=1.100.1 python3 bench/ra_conformance.py --bin-dir target/release --from-catalog --ratchet

# 5. Incremental git replay stability, cold parity &amp; 30s idle memory reclaim
python3 bench/git_replay.py --bin-dir target/release --include-idle

# 6. AI Coding Agent CLI (rsym --format agent) vs fair rg (30 SCIP tasks)
python3 bench/agent_nav_bench.py --bin-dir target/release

# 7. Regenerate unified Scorecard + GitHub Pages trend dashboard
python3 bench/scorecard.py --pages-dir docs/scorecard --strict-guardrails</div>
    </section>

    <footer class="footer">
      <div>Auto-generated by <code>bench/scorecard.py</code> &middot; Zero external CDNs &middot; Offline <code>file://</code> &amp; GitHub Pages ready</div>
      <div>__RSYM_VER__ &middot; __PLATFORM__ &middot; __GEN_AT__</div>
    </footer>
  </div>

  <script id="rsym-scorecard-data" type="application/json">__EMBEDDED_JSON__</script>
  <script>
  (function () {
    "use strict";
    var rawEl = document.getElementById("rsym-scorecard-data");
    var DATA = JSON.parse(rawEl ? rawEl.textContent : "{}");
    var phases = DATA.phases || [];
    var latest = phases.length ? phases[phases.length - 1] : null;
    var prev = phases.length >= 2 ? phases[phases.length - 2] : null;
    var first = phases.length ? phases[0] : null;
    var latestDetail = DATA.latest || {};

    function esc(s) {
      return String(s == null ? "" : s)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
    }
    function roundHalfEven(val, dec) {
      var d = dec == null ? 1 : dec;
      var x = Number(val);
      if (!isFinite(x)) return "—";
      var sign = x < 0 ? -1 : 1;
      var abs = Math.abs(x);
      var factor = Math.pow(10, d);
      var scaled = abs * factor;
      var fl = Math.floor(scaled);
      var frac = scaled - fl;
      var rounded = (Math.abs(frac - 0.5) < 1e-9)
        ? ((fl % 2 === 0) ? fl : (fl + 1))
        : Math.round(scaled);
      var out = rounded === 0 ? 0 : (sign * rounded / factor);
      return out.toFixed(d);
    }
    function fmtDec(v, d) {
      if (v == null || isNaN(v)) return "—";
      return roundHalfEven(Number(v), d == null ? 1 : d);
    }
    function pct(v, d) {
      if (v == null || isNaN(v)) return "—";
      return roundHalfEven(Number(v) * 100, d == null ? 1 : d) + "%";
    }
    function num(v) {
      if (v == null || isNaN(v)) return "—";
      return Number(v).toLocaleString("en-US");
    }
    function ppDelta(cur, base, d) {
      if (cur == null || base == null) return null;
      var diff = (Number(cur) - Number(base)) * 100;
      var dec = d == null ? 1 : d;
      var sign = diff > 0.0001 ? "+" : "";
      return { val: diff, text: sign + diff.toFixed(dec) + "pp" };
    }
    function svgBar(rate, color) {
      var r = Math.max(0, Math.min(1, Number(rate || 0)));
      var w = (r * 100).toFixed(2);
      var fill = color || "var(--accent)";
      return '<svg class="progress-svg" viewBox="0 0 100 8" preserveAspectRatio="none" aria-hidden="true">' +
        '<rect x="0" y="0" width="100" height="8" rx="4" fill="var(--track)"/>' +
        '<rect x="0" y="0" width="' + w + '" height="8" rx="4" fill="' + fill + '"/>' +
        '</svg>';
    }

    // Theme management (file://-safe localStorage)
    function applyTheme(t) {
      document.documentElement.setAttribute("data-theme", t);
      var btn = document.getElementById("theme-toggle");
      if (btn) btn.textContent = t === "dark" ? "Light Mode" : "Dark Mode";
      try { window.localStorage.setItem("rsym-scorecard-theme", t); } catch (_) {}
    }
    (function initTheme() {
      var saved = null;
      try { saved = window.localStorage.getItem("rsym-scorecard-theme"); } catch (_) {}
      if (!saved) {
        saved = (window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches) ? "dark" : "light";
      }
      applyTheme(saved);
      var btn = document.getElementById("theme-toggle");
      if (btn) {
        btn.addEventListener("click", function () {
          var cur = document.documentElement.getAttribute("data-theme") || "dark";
          applyTheme(cur === "dark" ? "light" : "dark");
        });
      }
    })();

    if (!latest) return;
    var M = latest.metrics || {};
    var PM = prev ? (prev.metrics || {}) : {};
    var FM = first ? (first.metrics || {}) : {};

    // Top pills
    var phasePill = document.getElementById("phase-pill");
    if (phasePill) phasePill.textContent = (latest.label || "Latest") + " · " + (DATA.rsym_version || "rsym 0.1.0");
    var guardPill = document.getElementById("guard-pill");
    if (guardPill) {
      var naSuffix = (latest.guardrails_na && latest.guardrails_na > 0) ? (" · " + latest.guardrails_na + " N/A") : "";
      guardPill.textContent = latest.guardrails_passed + "/" + latest.guardrails_total +
        " Guardrails (" + latest.core_guardrails_passed + "/" + latest.core_guardrails_total + " Core)" + naSuffix;
      if (latest.guardrails_passed < latest.guardrails_total) {
        guardPill.className = "pill accent";
      }
    }
    var provBar = document.getElementById("provenance-bar");
    if (provBar) {
      var measuredList = latestDetail.measured_in_this_run || [];
      var carriedList = latestDetail.partial_refresh_carried_forward || [];
      var carriedFrom = latestDetail.carried_forward_from || DATA.previous_label || "prior snapshot";
      if (carriedList.length > 0) {
        provBar.style.display = "block";
        provBar.innerHTML =
          '<strong>Partial Refresh Provenance</strong> &mdash; ' +
          '<strong>Measured in this run:</strong> ' + (measuredList.length ? measuredList.map(function (x) { return '<code>' + esc(x) + '</code>'; }).join(", ") : "none") +
          ' &nbsp;&middot;&nbsp; <strong>Carried forward from ' + esc(carriedFrom) + ':</strong> ' +
          carriedList.map(function (x) { return '<code>' + esc(x) + '</code>'; }).join(", ");
      } else if (measuredList.length > 0) {
        provBar.style.display = "block";
        provBar.innerHTML =
          '<strong>Measured in this run:</strong> ' +
          measuredList.map(function (x) { return '<code>' + esc(x) + '</code>'; }).join(", ") +
          ' &nbsp;&middot;&nbsp; <strong>Carried forward:</strong> none';
      }
    }
    var guardPrevHdr = document.getElementById("guard-prev-hdr");
    if (guardPrevHdr) guardPrevHdr.textContent = prev ? prev.label : "Baseline";

    // 1. Executive KPI Grid (9 cards)
    function renderKPIs() {
      var grid = document.getElementById("kpi-grid");
      if (!grid) return;
      var raRef = latestDetail.ra_reference;
      var memRatio = (raRef && raRef.phys_footprint_mb && M.lsp_max_phys_mb)
        ? (raRef.phys_footprint_mb / M.lsp_max_phys_mb).toFixed(0) + "x less phys than RA"
        : "Zero-Salsa mmap";
      var failDropPrev = (prev && prev !== latest && M.stats_total_failures != null && PM.stats_total_failures)
        ? (((M.stats_total_failures - PM.stats_total_failures) / PM.stats_total_failures) * 100).toFixed(1) + "%"
        : null;
      var failDropFirst = (phases.length > 1 && first && first !== latest && M.stats_total_failures != null && FM.stats_total_failures)
        ? (((M.stats_total_failures - FM.stats_total_failures) / FM.stats_total_failures) * 100).toFixed(1) + "%"
        : null;

      var cards = [
        {
          label: "RA $0 Conformance",
          val: pct(M.conformance_pass_rate),
          rate: M.conformance_pass_rate,
          color: "var(--accent)",
          delta: ppDelta(M.conformance_pass_rate, PM.conformance_pass_rate),
          since0: ppDelta(M.conformance_pass_rate, FM.conformance_pass_rate),
          detail: num(M.conformance_passed) + "/" + num(M.conformance_in_scope) + " in-scope (" + num(M.conformance_upstream_total) + " upstream)"
        },
        {
          label: "SCIP Go-to-Def Exact",
          val: pct(M.scip_def_exact_rate),
          rate: M.scip_def_exact_rate,
          color: "var(--green)",
          delta: ppDelta(M.scip_def_exact_rate, PM.scip_def_exact_rate),
          since0: ppDelta(M.scip_def_exact_rate, FM.scip_def_exact_rate),
          detail: num(M.scip_def_exact_count) + "/" + num(M.scip_def_sampled) + " exact · " + pct(M.scip_def_wrong_rate, 2) + " wrong · P95 " + (M.scip_def_max_p95_ms != null ? M.scip_def_max_p95_ms.toFixed(1) + "ms" : "N/A")
        },
        {
          label: "SCIP Find-Refs Micro F1",
          val: pct(M.scip_refs_micro_f1),
          rate: M.scip_refs_micro_f1,
          color: "var(--blue)",
          delta: ppDelta(M.scip_refs_micro_f1, PM.scip_refs_micro_f1),
          since0: ppDelta(M.scip_refs_micro_f1, FM.scip_refs_micro_f1),
          detail: "P " + pct(M.scip_refs_micro_precision) + " · R " + pct(M.scip_refs_micro_recall) + " · Silent miss " + num(M.scip_refs_silent_miss_syms) + "/" + num(M.scip_refs_sampled)
        },
        {
          label: "Masked Completion R@All",
          val: pct(M.comp_recall_at_all),
          rate: M.comp_recall_at_all,
          color: "var(--violet)",
          delta: ppDelta(M.comp_recall_at_all, PM.comp_recall_at_all),
          since0: ppDelta(M.comp_recall_at_all, FM.comp_recall_at_all),
          detail: "R@5 " + pct(M.comp_recall_at_5) + " · R@1 " + pct(M.comp_recall_at_1) + " · MRR " + (M.comp_mrr != null ? M.comp_mrr.toFixed(3) : "—")
        },
        {
          label: "rsym stats Type Coverage",
          val: pct(M.stats_type_coverage_rate),
          rate: M.stats_type_coverage_rate,
          color: "var(--teal)",
          delta: ppDelta(M.stats_type_coverage_rate, PM.stats_type_coverage_rate),
          since0: ppDelta(M.stats_type_coverage_rate, FM.stats_type_coverage_rate),
          detail: num(M.stats_types_known) + "/" + num(M.stats_types_total) + " known · " + num(M.stats_total_failures) + " failures" + (failDropFirst ? " (" + failDropFirst + " vs " + first.label + ")" : "")
        },
        {
          label: "Call & Path Resolution",
          val: pct(M.stats_call_resolution_rate),
          rate: M.stats_call_resolution_rate,
          color: "var(--amber)",
          delta: ppDelta(M.stats_call_resolution_rate, PM.stats_call_resolution_rate),
          since0: ppDelta(M.stats_call_resolution_rate, FM.stats_call_resolution_rate),
          detail: "Paths " + pct(M.stats_path_resolution_rate) + " · Fields " + pct(M.stats_field_resolution_rate) + (failDropPrev ? " · Fails " + failDropPrev : "")
        },
        {
          label: "Incremental Git Replay",
          val: M.git_replay_consistency_pct != null ? M.git_replay_consistency_pct.toFixed(1) + "%" : (latestDetail.git_replay ? "N/A" : "—"),
          rate: M.git_replay_consistency_pct != null ? M.git_replay_consistency_pct / 100 : 0,
          color: M.git_replay_consistency_pct != null ? "var(--green)" : "var(--muted)",
          delta: M.git_replay_consistency_pct != null && PM.git_replay_consistency_pct != null
            ? ppDelta(M.git_replay_consistency_pct / 100, PM.git_replay_consistency_pct / 100)
            : { val: 0, text: M.git_replay_consistency_pct != null ? "Measured" : "—", neutral: true },
          since0: null,
          detail: (M.git_replay_consistency_pct != null || latestDetail.git_replay != null)
            ? (function () {
                var grD = latestDetail.git_replay || {};
                var legBlended = !grD.real_rs_only_didsave_ms && Number(grD.body_edit_replay_count || 0) > 0;
                var latTxt;
                if (M.git_replay_body_edit_soak_p95_ms != null) {
                  latTxt = "soak P95 " + M.git_replay_body_edit_soak_p95_ms.toFixed(1) + "ms" +
                    (M.git_replay_real_didsave_p95_ms != null
                      ? " · real P95 " + M.git_replay_real_didsave_p95_ms.toFixed(1) + "ms"
                      : " · real P95 N/A");
                } else if (legBlended && M.git_replay_didsave_p95_ms != null) {
                  latTxt = "legacy blended P95 " + M.git_replay_didsave_p95_ms.toFixed(1) + "ms";
                } else if (M.git_replay_real_didsave_p95_ms != null) {
                  latTxt = "real didSave P95 " + M.git_replay_real_didsave_p95_ms.toFixed(1) + "ms";
                } else {
                  latTxt = "didSave P95 N/A";
                }
                return num(M.git_replay_matched != null ? M.git_replay_matched : 0) + "/" +
                  num(M.git_replay_checked != null ? M.git_replay_checked : 0) + " cold parity · " +
                  num(M.git_replay_crashes != null ? M.git_replay_crashes : 0) + " crashes · " + latTxt;
              })()
            : "Not measured in this run"
        },
        {
          label: "AI Agent CLI vs Fair rg",
          val: M.agent_rsym_micro_f1 != null ? pct(M.agent_rsym_micro_f1) : "—",
          rate: M.agent_rsym_micro_f1 || 0,
          color: "var(--accent)",
          delta: M.agent_f1_gain_pp != null ? { val: M.agent_f1_gain_pp, text: "+" + M.agent_f1_gain_pp.toFixed(1) + "pp vs rg" } : null,
          since0: null,
          detail: M.agent_rsym_micro_f1 != null
            ? pct(M.agent_token_reduction_pct) + " fewer tokens (" + (M.agent_snr_multiplier != null ? M.agent_snr_multiplier.toFixed(2) + "x" : "N/A") + " SNR) · contract " + M.agent_contract_passed + "/" + M.agent_contract_total
            : "Not measured in this run"
        },
        {
          label: "LSP Max Physical Memory",
          val: M.lsp_max_phys_mb != null ? M.lsp_max_phys_mb.toFixed(1) + " MiB" : "—",
          rate: M.lsp_max_phys_mb != null ? Math.min(1, M.lsp_max_phys_mb / 35.0) : 0,
          color: M.lsp_max_phys_mb == null ? "var(--muted)" : (M.lsp_max_phys_mb <= 35.0 ? "var(--green)" : "var(--red)"),
          delta: { val: 1, text: memRatio },
          since0: null,
          detail: "Budget <= 35 MiB across all 5 Dev repos (incl. tokio) · 30s idle " + (M.git_replay_idle_phys_mb != null ? M.git_replay_idle_phys_mb.toFixed(1) + " MiB" : "—")
        }
      ];

      grid.innerHTML = cards.map(function (c) {
        var dHtml = "";
        if (c.delta) {
          var cls = c.delta.neutral ? "neu" : (c.delta.val > 0 ? "pos" : (c.delta.val < 0 ? "neg" : "neu"));
          dHtml = '<span class="delta ' + cls + '">' + esc(c.delta.text) + '</span>';
        }
        var s0Html = (c.since0 && prev && first && prev.label !== first.label)
          ? '<span class="delta neu" title="Cumulative change since ' + esc(first.label) + '">' + esc(c.since0.text) + ' vs ' + esc(first.label) + '</span>'
          : "";
        return '<div class="card">' +
          '<div class="kpi-top"><span class="kpi-label">' + esc(c.label) + '</span>' + s0Html + '</div>' +
          '<div class="kpi-val-row"><span class="kpi-val">' + esc(c.val) + '</span>' + dHtml + '</div>' +
          svgBar(c.rate, c.color) +
          '<div class="kpi-detail">' + esc(c.detail) + '</div>' +
          '</div>';
      }).join("");
    }

    // 2. Interactive SVG Historical Trend Chart
    var TREND_SERIES = [
      { key: "conformance_pass_rate", label: "RA Conformance", color: "#F39A4A", on: true },
      { key: "scip_def_exact_rate", label: "SCIP Go-to-Def", color: "#3FB950", on: true },
      { key: "scip_refs_micro_f1", label: "SCIP Refs F1", color: "#58A6FF", on: true },
      { key: "comp_recall_at_all", label: "Comp R@All", color: "#BC8CFF", on: true },
      { key: "comp_recall_at_5", label: "Comp R@5", color: "#E3B341", on: true },
      { key: "stats_type_coverage_rate", label: "Stats Types", color: "#39C5CF", on: true }
    ];

    function renderTrendControls() {
      var el = document.getElementById("trend-toggles");
      if (!el) return;
      el.innerHTML = TREND_SERIES.map(function (s, idx) {
        return '<button type="button" class="series-pill ' + (s.on ? "on" : "") + '" data-sidx="' + idx + '">' +
          '<span class="dot" style="background:' + s.color + '"></span>' + esc(s.label) + '</button>';
      }).join("");
      el.querySelectorAll(".series-pill").forEach(function (btn) {
        btn.addEventListener("click", function () {
          var i = Number(btn.getAttribute("data-sidx"));
          TREND_SERIES[i].on = !TREND_SERIES[i].on;
          btn.classList.toggle("on", TREND_SERIES[i].on);
          renderTrendChart();
        });
      });
    }

    function renderTrendChart() {
      var svg = document.getElementById("trend-svg");
      var tip = document.getElementById("trend-tooltip");
      if (!svg) return;
      var W = 600, H = 290, padL = 48, padR = 26, padT = 18, padB = 40;
      var pw = W - padL - padR, ph = H - padT - padB;
      var yMin = 30, yMax = 100;
      function xPos(i) {
        if (phases.length <= 1) return padL + pw / 2;
        return padL + (i / (phases.length - 1)) * pw;
      }
      function yPos(valPct) {
        var clamped = Math.max(yMin, Math.min(yMax, valPct));
        return padT + ph - ((clamped - yMin) / (yMax - yMin)) * ph;
      }

      var parts = [];
      [40, 50, 60, 70, 80, 90, 100].forEach(function (yv) {
        var y = yPos(yv);
        parts.push('<line x1="' + padL + '" y1="' + y.toFixed(1) + '" x2="' + (W - padR) + '" y2="' + y.toFixed(1) + '" stroke="var(--border-subtle)" stroke-dasharray="' + (yv === 100 ? "none" : "3,3") + '"/>');
        parts.push('<text x="' + (padL - 8) + '" y="' + (y + 4).toFixed(1) + '" text-anchor="end" fill="var(--muted)" font-size="11" font-family="var(--mono)">' + yv + '%</text>');
      });

      phases.forEach(function (p, i) {
        var x = xPos(i);
        parts.push('<line x1="' + x.toFixed(1) + '" y1="' + padT + '" x2="' + x.toFixed(1) + '" y2="' + (padT + ph) + '" stroke="var(--border-subtle)" opacity="0.5"/>');
        parts.push('<text x="' + x.toFixed(1) + '" y="' + (H - 14) + '" text-anchor="middle" fill="var(--text)" font-size="12" font-weight="600">' + esc(p.label) + '</text>');
      });

      TREND_SERIES.forEach(function (s) {
        if (!s.on) return;
        var pts = [];
        phases.forEach(function (p, i) {
          var v = (p.metrics || {})[s.key];
          if (v != null) pts.push({ i: i, x: xPos(i), y: yPos(v * 100), v: v * 100 });
        });
        if (!pts.length) return;
        var d = pts.map(function (pt, idx) {
          return (idx === 0 ? "M" : "L") + pt.x.toFixed(1) + " " + pt.y.toFixed(1);
        }).join(" ");
        parts.push('<path d="' + d + '" fill="none" stroke="' + s.color + '" stroke-width="2.6" stroke-linejoin="round" stroke-linecap="round"/>');
        pts.forEach(function (pt) {
          parts.push('<circle cx="' + pt.x.toFixed(1) + '" cy="' + pt.y.toFixed(1) + '" r="4.3" fill="var(--surface)" stroke="' + s.color + '" stroke-width="2.4"/>');
        });
      });

      // Interactive hover columns
      phases.forEach(function (p, i) {
        var x = xPos(i);
        var colW = phases.length > 1 ? pw / (phases.length - 1) : pw;
        var rx = Math.max(padL, x - colW / 2);
        var rw = Math.min(W - padR - rx, colW);
        parts.push('<rect class="hover-col" data-pidx="' + i + '" x="' + rx.toFixed(1) + '" y="' + padT + '" width="' + rw.toFixed(1) + '" height="' + ph + '" fill="transparent" style="cursor:crosshair"/>');
      });

      svg.innerHTML = parts.join("");
      svg.querySelectorAll(".hover-col").forEach(function (rect) {
        rect.addEventListener("mouseenter", function () {
          var idx = Number(rect.getAttribute("data-pidx"));
          var p = phases[idx];
          if (!p || !tip) return;
          var rows = TREND_SERIES.filter(function (s) { return s.on; }).map(function (s) {
            var v = (p.metrics || {})[s.key];
            var f0 = (FM || {})[s.key];
            var diff = (idx > 0 && v != null && f0 != null) ? " (" + ((v - f0) >= 0 ? "+" : "") + ((v - f0) * 100).toFixed(1) + "pp)" : "";
            return '<div class="tooltip-row"><span><span class="dot" style="background:' + s.color + ';margin-right:6px;"></span>' + esc(s.label) + '</span><strong>' + pct(v) + diff + '</strong></div>';
          }).join("");
          tip.innerHTML = '<div class="tooltip-title">' + esc(p.label) + ' (' + p.guardrails_passed + '/' + p.guardrails_total + ' Guardrails)</div>' + rows;
          tip.style.display = "block";
          var leftPct = phases.length > 1 ? (idx / (phases.length - 1)) : 0.5;
          tip.style.top = "12px";
          if (leftPct > 0.55) {
            tip.style.left = "14px";
            tip.style.right = "auto";
          } else {
            tip.style.right = "14px";
            tip.style.left = "auto";
          }
        });
        rect.addEventListener("mouseleave", function () {
          if (tip) tip.style.display = "none";
        });
      });
    }

    // 2b. Failure Burn-Down & Error Rate Chart
    var burnMode = "failures";
    function renderBurnChart() {
      var svg = document.getElementById("burn-svg");
      if (!svg) return;
      var W = 600, H = 290, padL = 58, padR = 26, padT = 22, padB = 40;
      var pw = W - padL - padR, ph = H - padT - padB;
      var parts = [];

      if (burnMode === "failures") {
        var vals = phases.map(function (p) { return Number((p.metrics || {}).stats_total_failures || 0); });
        var maxV = Math.max.apply(null, vals.concat([10000]));
        var ceilV = Math.ceil(maxV / 25000) * 25000;
        function yPos(v) { return padT + ph - (v / ceilV) * ph; }
        for (var k = 0; k <= 4; k++) {
          var gv = (ceilV * k) / 4;
          var y = yPos(gv);
          parts.push('<line x1="' + padL + '" y1="' + y.toFixed(1) + '" x2="' + (W - padR) + '" y2="' + y.toFixed(1) + '" stroke="var(--border-subtle)" stroke-dasharray="3,3"/>');
          parts.push('<text x="' + (padL - 8) + '" y="' + (y + 4).toFixed(1) + '" text-anchor="end" fill="var(--muted)" font-size="11" font-family="var(--mono)">' + Math.round(gv / 1000) + 'k</text>');
        }
        var slot = pw / Math.max(1, phases.length);
        var bw = Math.min(76, slot * 0.48);
        var linePts = [];
        phases.forEach(function (p, i) {
          var v = vals[i];
          var cx = padL + slot * (i + 0.5);
          var y = yPos(v);
          var bh = padT + ph - y;
          linePts.push(cx.toFixed(1) + "," + y.toFixed(1));
          var barColor = i === phases.length - 1 ? "var(--green)" : "var(--accent)";
          parts.push('<rect x="' + (cx - bw / 2).toFixed(1) + '" y="' + y.toFixed(1) + '" width="' + bw.toFixed(1) + '" height="' + Math.max(2, bh).toFixed(1) + '" rx="6" fill="' + barColor + '" opacity="0.82"/>');
          var dropLbl = (i > 0 && vals[0] > 0) ? " (" + (((v - vals[0]) / vals[0]) * 100).toFixed(0) + "%)" : "";
          parts.push('<text x="' + cx.toFixed(1) + '" y="' + (y - 7).toFixed(1) + '" text-anchor="middle" fill="var(--text)" font-size="11.5" font-weight="700" font-family="var(--mono)">' + num(v) + dropLbl + '</text>');
          parts.push('<text x="' + cx.toFixed(1) + '" y="' + (H - 14) + '" text-anchor="middle" fill="var(--text)" font-size="12" font-weight="600">' + esc(p.label) + '</text>');
        });
        if (linePts.length > 1) {
          parts.push('<polyline points="' + linePts.join(" ") + '" fill="none" stroke="var(--text)" stroke-width="1.8" stroke-dasharray="4,3" opacity="0.55"/>');
        }
      } else {
        var maxErr = 18;
        phases.forEach(function (p) {
          var m = p.metrics || {};
          maxErr = Math.max(maxErr, (m.scip_def_wrong_rate || 0) * 100 + 2, (m.scip_refs_silent_miss_sym_rate || 0) * 100 + 2);
        });
        var yMax = Math.ceil(maxErr / 5) * 5;
        function xPos(i) { return phases.length <= 1 ? padL + pw / 2 : padL + (i / (phases.length - 1)) * pw; }
        function yPosE(v) { return padT + ph - (v / yMax) * ph; }

        [0, 5, 10, 15, 20].filter(function (v) { return v <= yMax; }).forEach(function (gv) {
          var y = yPosE(gv);
          parts.push('<line x1="' + padL + '" y1="' + y.toFixed(1) + '" x2="' + (W - padR) + '" y2="' + y.toFixed(1) + '" stroke="var(--border-subtle)" stroke-dasharray="3,3"/>');
          parts.push('<text x="' + (padL - 8) + '" y="' + (y + 4).toFixed(1) + '" text-anchor="end" fill="var(--muted)" font-size="11" font-family="var(--mono)">' + gv + '%</text>');
        });
        // Guardrail threshold lines (5.0% silent miss, 1.0% wrong target)
        var y5 = yPosE(5.0);
        parts.push('<line x1="' + padL + '" y1="' + y5.toFixed(1) + '" x2="' + (W - padR) + '" y2="' + y5.toFixed(1) + '" stroke="#58A6FF" stroke-width="1.4" stroke-dasharray="5,4"/>');
        parts.push('<text x="' + (W - padR - 4) + '" y="' + (y5 - 5).toFixed(1) + '" text-anchor="end" fill="#58A6FF" font-size="10.5" font-family="var(--mono)">Silent-Miss Bar &lt;= 5.0%</text>');
        var y1 = yPosE(1.0);
        parts.push('<line x1="' + padL + '" y1="' + y1.toFixed(1) + '" x2="' + (W - padR) + '" y2="' + y1.toFixed(1) + '" stroke="#F85149" stroke-width="1.4" stroke-dasharray="5,4"/>');
        parts.push('<text x="' + (W - padR - 4) + '" y="' + (y1 - 5).toFixed(1) + '" text-anchor="end" fill="#F85149" font-size="10.5" font-family="var(--mono)">Wrong-Target Bar &lt;= 1.0%</text>');

        var errSeries = [
          { key: "scip_refs_silent_miss_sym_rate", label: "Refs Silent-Miss %", color: "#58A6FF", dy: -10 },
          { key: "scip_def_wrong_rate", label: "Def Wrong-Target %", color: "#F85149", dy: 16 }
        ];
        errSeries.forEach(function (es) {
          var pts = [];
          phases.forEach(function (p, i) {
            var v = (p.metrics || {})[es.key];
            if (v != null) pts.push({ x: xPos(i), y: yPosE(v * 100), v: v * 100 });
          });
          var d = pts.map(function (pt, idx) { return (idx === 0 ? "M" : "L") + pt.x.toFixed(1) + " " + pt.y.toFixed(1); }).join(" ");
          parts.push('<path d="' + d + '" fill="none" stroke="' + es.color + '" stroke-width="2.6"/>');
          pts.forEach(function (pt) {
            parts.push('<circle cx="' + pt.x.toFixed(1) + '" cy="' + pt.y.toFixed(1) + '" r="4.5" fill="var(--surface)" stroke="' + es.color + '" stroke-width="2.4"/>');
            var lblY = Math.min(padT + ph - 4, Math.max(padT + 11, pt.y + es.dy));
            parts.push('<text x="' + pt.x.toFixed(1) + '" y="' + lblY.toFixed(1) + '" text-anchor="middle" fill="' + es.color + '" font-size="11" font-weight="700" font-family="var(--mono)">' + pt.v.toFixed(2) + '%</text>');
          });
        });
        phases.forEach(function (p, i) {
          parts.push('<text x="' + xPos(i).toFixed(1) + '" y="' + (H - 14) + '" text-anchor="middle" fill="var(--text)" font-size="12" font-weight="600">' + esc(p.label) + '</text>');
        });
      }
      svg.innerHTML = parts.join("");
    }
    document.querySelectorAll("[data-burn]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        burnMode = btn.getAttribute("data-burn");
        document.querySelectorAll("[data-burn]").forEach(function (b) { b.classList.toggle("active", b === btn); });
        renderBurnChart();
      });
    });

    // 3. Guardrails Matrix
    var guardFilter = "all";
    function renderGuardrails() {
      var tbody = document.getElementById("guard-tbody");
      if (!tbody) return;
      var items = (latestDetail.guardrail_transitions || []).filter(function (g) {
        if (guardFilter === "PASS") return g.after_status === "PASS";
        if (guardFilter === "FAIL") return g.after_status === "FAIL";
        if (guardFilter === "NA") return g.after_status === "N/A";
        if (guardFilter === "core") return !!g.core;
        return true;
      });
      function statusCls(st) {
        if (st === "PASS") return "pass";
        if (st === "N/A") return "na";
        return "fail";
      }
      tbody.innerHTML = items.map(function (g) {
        var isFlip = g.before_status && g.before_status !== g.after_status && g.after_status === "PASS";
        var statusHtml;
        if (isFlip) {
          statusHtml = '<span class="badge flip">' + esc(g.before_status) + ' &rarr; ' + esc(g.after_status) + '</span>';
        } else if (g.before_status) {
          statusHtml = '<span class="badge ' + statusCls(g.after_status) + '">' + esc(g.before_status) + ' &rarr; ' + esc(g.after_status) + '</span>';
        } else {
          statusHtml = '<span class="badge ' + statusCls(g.after_status) + '">NEW &middot; ' + esc(g.after_status) + '</span>';
        }
        var provBadge = g.provenance === "carried_forward"
          ? ' <span class="badge carried" title="Carried forward from prior snapshot">CARRIED</span>'
          : '';
        return '<tr>' +
          '<td class="wrap"><strong>' + esc(g.name) + '</strong>' + (g.core ? ' <span class="badge" style="background:var(--surface-2);color:var(--muted);">CORE</span>' : '') + provBadge + '</td>' +
          '<td><code>' + esc(g.threshold) + '</code></td>' +
          '<td class="wrap" style="color:var(--muted);">' + esc(g.before_measured || "—") + '</td>' +
          '<td class="wrap"><strong>' + esc(g.after_measured) + '</strong></td>' +
          '<td>' + statusHtml + '</td>' +
          '</tr>';
      }).join("");
    }
    document.querySelectorAll("[data-gfilter]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        guardFilter = btn.getAttribute("data-gfilter");
        document.querySelectorAll("[data-gfilter]").forEach(function (b) { b.classList.toggle("active", b === btn); });
        renderGuardrails();
      });
    });

    // 4. 11-Capability Conformance Bars
    var capBaseMode = "prev";
    var capSortRate = false;
    (function syncCapBaseButtons() {
      var btnPrev = document.getElementById("cap-vs-prev");
      var btnFirst = document.getElementById("cap-vs-first");
      if (phases.length <= 1) {
        if (btnPrev) btnPrev.style.display = "none";
        if (btnFirst) btnFirst.style.display = "none";
      } else {
        if (btnPrev && prev) btnPrev.textContent = "vs " + prev.label;
        if (btnFirst && first) {
          btnFirst.textContent = "vs " + first.label;
          if (prev && prev.label === first.label) btnFirst.style.display = "none";
        }
      }
    })();
    function renderCapabilities() {
      var box = document.getElementById("cap-container");
      if (!box) return;
      var curFeats = latest.conformance_by_feature || {};
      var basePhase = phases.length <= 1 ? null : ((capBaseMode === "first" || !prev) ? first : prev);
      var baseFeats = basePhase ? (basePhase.conformance_by_feature || {}) : {};
      var keys = Object.keys(curFeats);
      if (capSortRate) {
        keys.sort(function (a, b) { return (curFeats[b].pass_rate || 0) - (curFeats[a].pass_rate || 0); });
      }
      var legend = '<div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;margin-bottom:10px;font-size:12px;color:var(--muted);">' +
        '<span>Total: <strong>' + num(M.conformance_passed) + '/' + num(M.conformance_in_scope) + ' (' + pct(M.conformance_pass_rate) + ')</strong> in-scope &middot; ' + num(M.conformance_out_of_scope) + ' out-of-scope &middot; ' + num(M.conformance_skipped_harness) + ' harness-skipped</span>' +
        (basePhase ? '<span>Vertical tick marks <strong>' + esc(basePhase.label) + '</strong> pass rate</span>' : '') +
        '</div>';
      var rows = keys.map(function (k) {
        var f = curFeats[k];
        var bf = baseFeats[k];
        var wCur = Math.max(0, Math.min(100, (f.pass_rate || 0) * 100));
        var wBase = bf ? Math.max(0, Math.min(100, (bf.pass_rate || 0) * 100)) : null;
        var dObj = bf ? ppDelta(f.pass_rate, bf.pass_rate) : null;
        var dSpan = dObj
          ? ' <span class="delta ' + (dObj.val > 0.05 ? "pos" : (dObj.val < -0.05 ? "neg" : "neu")) + '">' + esc(dObj.text) + '</span>'
          : "";
        return '<div class="cap-row">' +
          '<div class="cap-name">' + esc(k) + '</div>' +
          '<div class="cap-bar-track">' +
            '<div class="cap-bar-fill" style="width:' + wCur.toFixed(1) + '%"></div>' +
            (wBase != null ? '<div class="cap-bar-marker" style="left:' + wBase.toFixed(1) + '%" title="' + esc(basePhase.label) + ': ' + wBase.toFixed(1) + '%"></div>' : '') +
          '</div>' +
          '<div class="cap-meta"><strong>' + pct(f.pass_rate) + '</strong> (' + f.passed + '/' + f.in_scope + ')' + dSpan + '</div>' +
          '</div>';
      }).join("");
      box.innerHTML = legend + rows;
    }
    document.querySelectorAll("[data-capbase]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        capBaseMode = btn.getAttribute("data-capbase");
        document.querySelectorAll("[data-capbase]").forEach(function (b) { b.classList.toggle("active", b === btn); });
        renderCapabilities();
      });
    });
    var capSortBtn = document.getElementById("cap-sort-btn");
    if (capSortBtn) {
      capSortBtn.addEventListener("click", function () {
        capSortRate = !capSortRate;
        capSortBtn.classList.toggle("active", capSortRate);
        renderCapabilities();
      });
    }

    // 5. 5-Repo Interactive Tabs
    var activeRepo = "__all__";
    var repoOrder = Object.keys(latest.repos || {});
    function renderRepoTabs() {
      var tabsEl = document.getElementById("repo-tabs");
      if (!tabsEl) return;
      var allBtns = ['<button type="button" class="btn ' + (activeRepo === "__all__" ? "active" : "") + '" data-repo="__all__">Overview (' + repoOrder.length + ' Repos)</button>'];
      repoOrder.forEach(function (rn) {
        allBtns.push('<button type="button" class="btn ' + (activeRepo === rn ? "active" : "") + '" data-repo="' + esc(rn) + '">' + esc(rn) + '</button>');
      });
      tabsEl.innerHTML = allBtns.join("");
      tabsEl.querySelectorAll("[data-repo]").forEach(function (btn) {
        btn.addEventListener("click", function () {
          activeRepo = btn.getAttribute("data-repo");
          renderRepoTabs();
          renderRepoPanel();
        });
      });
    }

    function renderRepoSparkline(rname) {
      var W = 560, H = 190, padL = 44, padR = 20, padT = 16, padB = 34;
      var pw = W - padL - padR, ph = H - padT - padB;
      var yMin = 40, yMax = 100;
      function xP(i) { return phases.length <= 1 ? padL + pw / 2 : padL + (i / (phases.length - 1)) * pw; }
      function yP(v) { return padT + ph - ((Math.max(yMin, Math.min(yMax, v)) - yMin) / (yMax - yMin)) * ph; }
      var parts = [];
      [50, 75, 100].forEach(function (yv) {
        var y = yP(yv);
        parts.push('<line x1="' + padL + '" y1="' + y.toFixed(1) + '" x2="' + (W - padR) + '" y2="' + y.toFixed(1) + '" stroke="var(--border-subtle)" stroke-dasharray="3,3"/>');
        parts.push('<text x="' + (padL - 7) + '" y="' + (y + 4).toFixed(1) + '" text-anchor="end" fill="var(--muted)" font-size="10.5" font-family="var(--mono)">' + yv + '%</text>');
      });
      phases.forEach(function (p, i) {
        parts.push('<text x="' + xP(i).toFixed(1) + '" y="' + (H - 12) + '" text-anchor="middle" fill="var(--text)" font-size="11.5" font-weight="600">' + esc(p.label) + '</text>');
      });
      var series = [
        { name: "Def Exact", color: "#3FB950", get: function (r) { return r && r.goto_def ? r.goto_def.exact_rate : null; } },
        { name: "Refs F1", color: "#58A6FF", get: function (r) { return r && r.find_refs ? r.find_refs.micro_f1 : null; } },
        { name: "Comp R@All", color: "#BC8CFF", get: function (r) { return r && r.completion ? r.completion.r_all : null; } },
        { name: "Stats Types", color: "#F39A4A", get: function (r) { return r && r.stats ? r.stats.types_known_rate : null; } }
      ];
      series.forEach(function (s) {
        var pts = [];
        phases.forEach(function (p, i) {
          var v = s.get((p.repos || {})[rname]);
          if (v != null) pts.push({ x: xP(i), y: yP(v * 100), v: v * 100 });
        });
        if (!pts.length) return;
        var d = pts.map(function (pt, idx) { return (idx === 0 ? "M" : "L") + pt.x.toFixed(1) + " " + pt.y.toFixed(1); }).join(" ");
        parts.push('<path d="' + d + '" fill="none" stroke="' + s.color + '" stroke-width="2.4"/>');
        pts.forEach(function (pt) {
          parts.push('<circle cx="' + pt.x.toFixed(1) + '" cy="' + pt.y.toFixed(1) + '" r="3.8" fill="var(--surface)" stroke="' + s.color + '" stroke-width="2.2"/>');
        });
      });
      var leg = series.map(function (s) {
        return '<span style="display:inline-flex;align-items:center;gap:5px;margin-right:12px;font-size:11.5px;"><span class="dot" style="background:' + s.color + '"></span>' + s.name + '</span>';
      }).join("");
      return '<div style="margin-bottom:6px;">' + leg + '</div><svg viewBox="0 0 560 190" style="width:100%;height:auto;display:block;">' + parts.join("") + '</svg>';
    }

    function renderRepoPanel() {
      var panel = document.getElementById("repo-panel");
      if (!panel) return;
      if (activeRepo === "__all__") {
        var rows = repoOrder.map(function (rn) {
          var r = latest.repos[rn] || {};
          var g = r.goto_def || {}, f = r.find_refs || {}, c = r.completion || {}, s = r.stats || {}, a = r.agent_nav || {};
          return '<tr>' +
            '<td><strong><code>' + esc(rn) + '</code></strong></td>' +
            '<td>' + esc(r.tier || "—") + '</td>' +
            '<td class="num">' + pct(g.exact_rate) + '</td>' +
            '<td class="num">' + pct(g.wrong_rate, 2) + ' (' + num(g.wrong_count) + ')</td>' +
            '<td class="num">' + pct(f.micro_f1) + '</td>' +
            '<td class="num">' + num(f.silent_miss_syms) + '/' + num(f.sampled) + '</td>' +
            '<td class="num">' + pct(c.r_all) + ' / ' + pct(c.r_5) + '</td>' +
            '<td class="num">' + pct(s.types_known_rate) + '</td>' +
            '<td class="num">' + (a.rsym_f1 != null ? pct(a.rsym_f1) + ' (-' + pct(a.token_reduction_pct, 0) + ' tok)' : "—") + '</td>' +
            '<td class="num">' + (g.phys_mb != null ? fmtDec(g.phys_mb, 1) + ' MiB' : "—") + '</td>' +
            '</tr>';
        }).join("");
        rows += '<tr class="agg-row">' +
          '<td>AGGREGATE</td><td>—</td>' +
          '<td class="num">' + pct(M.scip_def_exact_rate) + '</td>' +
          '<td class="num">' + pct(M.scip_def_wrong_rate, 2) + ' (' + num(M.scip_def_wrong_count) + ')</td>' +
          '<td class="num">' + pct(M.scip_refs_micro_f1) + '</td>' +
          '<td class="num">' + num(M.scip_refs_silent_miss_syms) + '/' + num(M.scip_refs_sampled) + '</td>' +
          '<td class="num">' + pct(M.comp_recall_at_all) + ' / ' + pct(M.comp_recall_at_5) + '</td>' +
          '<td class="num">' + pct(M.stats_type_coverage_rate) + '</td>' +
          '<td class="num">' + (M.agent_rsym_micro_f1 != null ? pct(M.agent_rsym_micro_f1) + ' (-' + pct(M.agent_token_reduction_pct, 0) + ' tok)' : "—") + '</td>' +
          '<td class="num">max ' + (M.lsp_max_phys_mb != null ? fmtDec(M.lsp_max_phys_mb, 1) + ' MiB' : "—") + '</td>' +
          '</tr>';
        panel.innerHTML = '<div class="table-wrap"><table><thead><tr>' +
          '<th>Repo</th><th>Tier</th><th class="num">Def Exact</th><th class="num">Def Wrong</th>' +
          '<th class="num">Refs F1</th><th class="num">Silent Miss</th><th class="num">Comp R@All / R@5</th>' +
          '<th class="num">Stats Types</th><th class="num">Agent CLI</th><th class="num">LSP Phys</th>' +
          '</tr></thead><tbody>' + rows + '</tbody></table></div>';
      } else {
        var r = latest.repos[activeRepo] || {};
        var g = r.goto_def || {}, f = r.find_refs || {}, c = r.completion || {}, s = r.stats || {}, a = r.agent_nav || {};
        panel.innerHTML =
          '<div class="sub-grid-4">' +
            '<div class="mini-stat"><div class="mini-stat-label">SCIP Go-to-Def (' + esc(r.tier || "") + ')</div>' +
              '<div class="mini-stat-val">' + pct(g.exact_rate) + '</div>' +
              '<div class="mini-stat-sub">Wrong ' + pct(g.wrong_rate, 2) + ' (' + num(g.wrong_count) + ') &middot; P95 ' + fmtDec(g.p95_ms || 0, 1) + 'ms &middot; ' + fmtDec(g.phys_mb || 0, 1) + ' MiB</div></div>' +
            '<div class="mini-stat"><div class="mini-stat-label">SCIP Find-Refs</div>' +
              '<div class="mini-stat-val">' + pct(f.micro_f1) + '</div>' +
              '<div class="mini-stat-sub">P ' + pct(f.micro_p) + ' &middot; R ' + pct(f.micro_r) + ' &middot; Silent ' + num(f.silent_miss_syms) + '/' + num(f.sampled) + '</div></div>' +
            '<div class="mini-stat"><div class="mini-stat-label">Masked Completion</div>' +
              '<div class="mini-stat-val">' + pct(c.r_all) + '</div>' +
              '<div class="mini-stat-sub">R@5 ' + pct(c.r_5) + ' &middot; MRR ' + (c.mrr != null ? c.mrr.toFixed(3) : "—") + ' &middot; dot ' + pct(c.dot_r_all) + ' / path ' + pct(c.path_r_all) + '</div></div>' +
            '<div class="mini-stat"><div class="mini-stat-label">rsym stats &amp; Agent CLI</div>' +
              '<div class="mini-stat-val">' + pct(s.types_known_rate) + '</div>' +
              '<div class="mini-stat-sub">Calls ' + pct(s.calls_rate) + ' &middot; Fails ' + num(s.failures_total) + (a.rsym_f1 != null ? ' &middot; Agent ' + pct(a.rsym_f1) : '') + '</div></div>' +
          '</div>' +
          '<div class="two-col">' +
            '<div><h4 style="margin:0 0 8px;font-size:13.5px;">Phase-by-Phase Progression (' + esc(activeRepo) + ')</h4>' + renderRepoSparkline(activeRepo) + '</div>' +
            '<div class="table-wrap"><table><thead><tr><th>Metric</th><th class="num">Value</th></tr></thead><tbody>' +
              '<tr><td>Workspace Scope</td><td class="num">' + num(s.crates) + ' crates / ' + num(s.files) + ' files / ' + num(s.functions) + ' fns</td></tr>' +
              '<tr><td>Go-to-Def Latency (P50 / P95)</td><td class="num">' + fmtDec(g.p50_ms || 0, 1) + ' / ' + fmtDec(g.p95_ms || 0, 1) + ' ms</td></tr>' +
              '<tr><td>Find-Refs Ground Truth / P95</td><td class="num">' + num(f.gt_refs) + ' refs / ' + fmtDec(f.p95_ms || 0, 1) + ' ms</td></tr>' +
              '<tr><td>Completion Dot vs Path MRR</td><td class="num">' + (c.dot_mrr != null ? fmtDec(c.dot_mrr, 3) : "—") + ' / ' + (c.path_mrr != null ? fmtDec(c.path_mrr, 3) : "—") + '</td></tr>' +
              '<tr><td>Agent CLI vs Fair rg</td><td class="num">' + (a.rsym_f1 != null ? pct(a.rsym_f1) + ' vs ' + pct(a.rg_f1) + ' (' + num(a.rsym_tokens) + ' vs ' + num(a.rg_tokens) + ' tok)' : "—") + '</td></tr>' +
            '</tbody></table></div>' +
          '</div>';
      }
    }

    // 6. AI Agent Workflow Bars + Measured Resource Summary Table (no fabricated fallback constants)
    function renderParetoFrontier() {
      var wSvg = document.getElementById("agent-wf-svg");
      var tWrap = document.getElementById("frontier-table-wrap");
      var ra = latestDetail.ra_reference || null;
      var an = latestDetail.agent_nav || null;

      if (wSvg) {
        if (an && an.by_workflow) {
          var W2 = 600, H2 = 300, padL2 = 108, padR2 = 152, padT2 = 28, padB2 = 30;
          var pw2 = W2 - padL2 - padR2;
          var wfs = ["def_lookup", "refs_impact", "trait_impls", "callers_trace"].filter(function (k) { return !!an.by_workflow[k]; });
          var parts2 = [
            '<text x="' + padL2 + '" y="16" fill="var(--accent)" font-size="11.5" font-weight="700">&#9632; rsym F1 (%)</text>',
            '<text x="' + (padL2 + 118) + '" y="16" fill="#8894A4" font-size="11.5" font-weight="700">&#9632; Fair rg F1 (%)</text>',
            '<text x="' + (W2 - 6) + '" y="16" text-anchor="end" fill="var(--muted)" font-size="11" font-family="var(--mono)">Est. Tokens (rsym / rg)</text>'
          ];
          var rowH = (H2 - padT2 - padB2) / Math.max(1, wfs.length);
          wfs.forEach(function (wf, idx) {
            var wd = an.by_workflow[wf];
            var y0 = padT2 + idx * rowH + 8;
            var oF1 = (wd.rsym.micro_f1 || 0) * 100;
            var rF1 = (wd.rg.micro_f1 || 0) * 100;
            parts2.push('<text x="' + (padL2 - 10) + '" y="' + (y0 + 21).toFixed(1) + '" text-anchor="end" fill="var(--text)" font-size="12" font-family="var(--mono)" font-weight="600">' + esc(wf) + '</text>');
            parts2.push('<rect x="' + padL2 + '" y="' + y0.toFixed(1) + '" width="' + pw2 + '" height="13" rx="3" fill="var(--track)"/>');
            parts2.push('<rect x="' + padL2 + '" y="' + y0.toFixed(1) + '" width="' + ((oF1 / 100) * pw2).toFixed(1) + '" height="13" rx="3" fill="var(--accent)"/>');
            parts2.push('<text x="' + (padL2 + ((oF1 / 100) * pw2) + 6).toFixed(1) + '" y="' + (y0 + 10.5).toFixed(1) + '" fill="var(--accent)" font-size="10.5" font-family="var(--mono)" font-weight="700">' + oF1.toFixed(1) + '%</text>');
            var y1 = y0 + 17;
            parts2.push('<rect x="' + padL2 + '" y="' + y1.toFixed(1) + '" width="' + pw2 + '" height="13" rx="3" fill="var(--track)"/>');
            parts2.push('<rect x="' + padL2 + '" y="' + y1.toFixed(1) + '" width="' + ((rF1 / 100) * pw2).toFixed(1) + '" height="13" rx="3" fill="#8894A4"/>');
            parts2.push('<text x="' + (padL2 + ((rF1 / 100) * pw2) + 6).toFixed(1) + '" y="' + (y1 + 10.5).toFixed(1) + '" fill="var(--muted)" font-size="10.5" font-family="var(--mono)" font-weight="600">' + rF1.toFixed(1) + '%</text>');
            parts2.push('<text x="' + (W2 - 6) + '" y="' + (y0 + 20).toFixed(1) + '" text-anchor="end" fill="var(--muted)" font-size="10.5" font-family="var(--mono)">' + num(wd.rsym.total_tokens) + ' / ' + num(wd.rg.total_tokens) + '</text>');
          });
          wSvg.innerHTML = parts2.join("");
        } else {
          wSvg.innerHTML = '<text x="300" y="150" text-anchor="middle" fill="var(--muted)" font-size="13">N/A — AI Agent CLI benchmark not measured in this run</text>';
        }
      }

      if (tWrap) {
        function fmtMsOpt(v) { return v != null ? fmtDec(v, 1) + " ms" : "N/A"; }
        function fmtMbOpt(v) { return v != null ? fmtDec(v, 1) + " MiB" : "N/A"; }
        function fmtCommaDec(v, d) {
          var s = fmtDec(v, d);
          var parts = s.split(".");
          parts[0] = parts[0].replace(/\\B(?=(\\d{3})+(?!\\d))/g, ",");
          return parts.join(".");
        }
        var raMem = (ra && ra.phys_footprint_mb != null)
          ? fmtMbOpt(ra.phys_footprint_mb) + " phys" + (ra.ps_rss_mb != null ? " / " + fmtCommaDec(ra.ps_rss_mb, 1) + " MiB RSS" : "")
          : "N/A";
        var raLat = (ra && (ra.ready_ms != null || ra.p95_ms != null))
          ? "ready " + (ra.ready_ms != null ? fmtCommaDec(ra.ready_ms, 1) + " ms" : "N/A") + " · mixed-query P95 " + fmtMsOpt(ra.p95_ms)
          : "N/A";
        var agentSummary = (M.agent_rsym_micro_f1 != null && M.agent_rg_micro_f1 != null)
          ? "rsym " + pct(M.agent_rsym_micro_f1) + " vs fair rg " + pct(M.agent_rg_micro_f1) +
            " (" + (M.agent_token_reduction_pct != null ? pct(M.agent_token_reduction_pct) + " fewer est. tokens" : "N/A") + ")"
          : "N/A";
        var agentLat = (M.agent_rsym_p50_ms != null && M.agent_rg_p50_ms != null)
          ? "rsym P50/P95 " + fmtMsOpt(M.agent_rsym_p50_ms) + " / " + fmtMsOpt(M.agent_rsym_p95_ms) +
            " vs rg " + fmtMsOpt(M.agent_rg_p50_ms) + " / " + fmtMsOpt(M.agent_rg_p95_ms)
          : "N/A";
        tWrap.innerHTML = '<table><thead><tr><th>Metric (Exact Scope &amp; Unit)</th><th>Measured Value</th></tr></thead><tbody>' +
          '<tr><td><strong>AI Agent CLI Micro F1 (30 tasks)</strong></td><td class="wrap">' + esc(agentSummary) + '</td></tr>' +
          '<tr><td><strong>Cold CLI Latency (rsym vs rg)</strong></td><td class="wrap">' + esc(agentLat) + '</td></tr>' +
          '<tr><td><strong>rsym LSP Max Physical Footprint (5 Dev repos)</strong></td><td>' + esc(fmtMbOpt(M.lsp_max_phys_mb)) + '</td></tr>' +
          '<tr><td><strong>rsym LSP Go-to-Def Max P95 (5 Dev repos)</strong></td><td>' + esc(fmtMsOpt(M.scip_def_max_p95_ms)) + '</td></tr>' +
          '<tr><td><strong>rsym 30s Post-Idle Physical Footprint</strong></td><td>' + esc(fmtMbOpt(M.git_replay_idle_phys_mb)) + '</td></tr>' +
          '<tr><td><strong>rust-analyzer Reference Snapshot (rsym ws)</strong></td><td class="wrap">' + esc(raMem) + ' &middot; ' + esc(raLat) + '</td></tr>' +
          '</tbody></table>';
      }
    }

    // 7. Incremental Git Replay Panel
    function renderGitReplay() {
      var sec = document.getElementById("git-replay-section");
      var card = document.getElementById("replay-card");
      var sub = document.getElementById("replay-subtitle");
      var gr = latestDetail.git_replay;
      if (!sec || !card || !gr) return;
      sec.style.display = "block";
      var isLegacyBlended = !gr.real_rs_only_didsave_ms && Number(gr.body_edit_replay_count || 0) > 0;
      if (sub) {
        var realDsHdr = gr.real_rs_only_didsave_ms || {};
        var soakDsHdr = gr.synthetic_body_edit_didsave_ms || {};
        var realFpHdr = realDsHdr.fast_path_count != null ? realDsHdr.fast_path_count : (gr.rs_only_fast_path_count != null ? gr.rs_only_fast_path_count : gr.incremental_fast_path_count);
        var realFbHdr = realDsHdr.full_fallback_count != null ? realDsHdr.full_fallback_count : (gr.rs_only_full_fallback_count != null ? gr.rs_only_full_fallback_count : gr.full_fallback_count);
        var soakNHdr = Number(soakDsHdr.count != null ? soakDsHdr.count : (gr.body_edit_replay_count || 0));
        var soakFpHdr = soakDsHdr.fast_path_count != null ? soakDsHdr.fast_path_count : (gr.body_edit_fast_path_count || 0);
        if (isLegacyBlended) {
          sub.textContent = "Replayed " + gr.commits_replayed + " sequential commits on " + (gr.repo || "rsym") +
            " (" + String(gr.base_commit || "").slice(0, 8) + ".." + String(gr.head_commit || "").slice(0, 8) +
            ") · legacy blended schema: combined fast-path " + (gr.incremental_fast_path_count != null ? gr.incremental_fast_path_count : "N/A") +
            ", fallback " + (gr.full_fallback_count != null ? gr.full_fallback_count : "N/A") +
            (soakNHdr > 0 ? " · synthetic body-edit soak: " + soakFpHdr + "/" + soakNHdr + " fast-path" : "");
        } else {
          sub.textContent = "Replayed " + gr.commits_replayed + " sequential commits on " + (gr.repo || "rsym") +
            " (" + String(gr.base_commit || "").slice(0, 8) + ".." + String(gr.head_commit || "").slice(0, 8) +
            ") · real .rs-only commits: fast-path " + realFpHdr + ", fallback " + realFbHdr +
            (gr.structural_full_fallback_count != null ? " (structural fallback " + gr.structural_full_fallback_count + ")" : "") +
            (soakNHdr > 0 ? " · synthetic body-edit soak: " + soakFpHdr + "/" + soakNHdr + " fast-path" : "");
        }
      }
      var byM = gr.consistency_by_method || {};
      var mRows = Object.keys(byM).map(function (mk) {
        var mv = byM[mk];
        var pctHtml = mv.pct != null ? '<strong>' + Number(mv.pct).toFixed(1) + '%</strong>' : 'N/A';
        var barHtml = mv.pct != null ? svgBar(mv.pct / 100, "var(--green)") : svgBar(0, "var(--muted)");
        return '<tr><td><code>' + esc(mk) + '</code></td><td style="width:36%;">' + barHtml + '</td>' +
          '<td class="num">' + pctHtml + '</td>' +
          '<td class="num">' + num(mv.matched) + '/' + num(mv.checked) + '</td><td class="num">' + num(mv.non_empty) + '</td></tr>';
      }).join("");
      var realDs = gr.real_rs_only_didsave_ms || {};
      var soakDs = gr.synthetic_body_edit_didsave_ms || {};
      var soakN = Number(soakDs.count != null ? soakDs.count : (gr.body_edit_replay_count || 0));
      var soakP50 = soakDs.p50 != null ? soakDs.p50 : gr.body_edit_didsave_p50_ms;
      var soakP95 = soakDs.p95 != null ? soakDs.p95 : gr.body_edit_didsave_p95_ms;
      var realN = Number(realDs.count != null ? realDs.count : (gr.rs_only_commits || 0));
      var realP50 = isLegacyBlended ? null : (realDs.p50 != null ? realDs.p50 : gr.rs_only_didsave_p50_ms);
      var realP95 = isLegacyBlended ? null : (realDs.p95 != null ? realDs.p95 : gr.rs_only_didsave_p95_ms);
      var hasSoak = soakN > 0 && soakP95 != null;
      var hasReal = realN > 0 && realP95 != null;
      var activeP50 = hasSoak ? soakP50 : (isLegacyBlended ? gr.rs_only_didsave_p50_ms : realP50);
      var activeP95 = hasSoak ? soakP95 : (isLegacyBlended ? gr.rs_only_didsave_p95_ms : realP95);
      var hasRsSamples = hasSoak || hasReal || (isLegacyBlended && activeP95 != null);
      var dsColor = !hasRsSamples ? 'var(--muted)' : (Number(activeP95) <= 40.0 ? 'var(--green)' : 'var(--red)');
      var dsLabel = hasSoak ? 'Body-Edit Soak didSave P50 / P95' : (isLegacyBlended ? 'Legacy Blended didSave P50 / P95' : 'Real .rs-Only didSave P50 / P95');
      var dsVal = hasRsSamples
        ? (activeP50 != null ? Number(activeP50).toFixed(1) : "N/A") + ' / ' + Number(activeP95).toFixed(1) + ' ms'
        : 'N/A';
      var dsSub = hasSoak
        ? (soakN + ' synthetic body edits &middot; real commits P95 ' + (hasReal ? Number(realP95).toFixed(1) + 'ms' : 'N/A'))
        : (isLegacyBlended ? ('legacy blended (' + realN + ' real + ' + soakN + ' synthetic)') : (hasReal ? (realN + ' real commits &middot; target &lt;= 40ms') : '0 .rs-only commits (N/A) &middot; target &lt;= 40ms'));
      var consVal = gr.consistency_pct != null ? Number(gr.consistency_pct).toFixed(1) + '%' : 'N/A';
      var consColor = gr.consistency_pct == null ? 'var(--muted)' : (Number(gr.consistency_pct) >= 98.0 ? 'var(--green)' : 'var(--red)');
      var crashColor = (Number(gr.crashes || 0) === 0 && Number(gr.lsp_errors || 0) === 0) ? 'var(--green)' : 'var(--red)';
      card.innerHTML =
        '<div class="sub-grid-4">' +
          '<div class="mini-stat"><div class="mini-stat-label">Crashes / Errors</div><div class="mini-stat-val" style="color:' + crashColor + ';">' + gr.crashes + ' / ' + gr.lsp_errors + '</div><div class="mini-stat-sub">Failed refreshes: ' + (gr.degraded_or_failed_refreshes || 0) + '</div></div>' +
          '<div class="mini-stat"><div class="mini-stat-label">Incremental = Cold Parity</div><div class="mini-stat-val" style="color:' + consColor + ';">' + consVal + '</div><div class="mini-stat-sub">' + gr.consistency_matched + '/' + gr.consistency_checked + ' (' + gr.consistency_non_empty_matched + ' non-empty)</div></div>' +
          '<div class="mini-stat"><div class="mini-stat-label">' + dsLabel + '</div><div class="mini-stat-val" style="color:' + dsColor + ';">' + dsVal + '</div><div class="mini-stat-sub">' + dsSub + '</div></div>' +
          '<div class="mini-stat"><div class="mini-stat-label">Memory (Max / 30s Idle Phys)</div><div class="mini-stat-val" style="color:var(--green);">' + (gr.max_phys_mb != null ? Number(gr.max_phys_mb).toFixed(1) : "N/A") + ' / ' + (gr.idle_phys_mb != null ? Number(gr.idle_phys_mb).toFixed(1) : "N/A") + ' MiB</div><div class="mini-stat-sub">Init ' + (gr.init_phys_mb != null ? Number(gr.init_phys_mb).toFixed(1) : "N/A") + ' MiB &middot; target idle &lt;= 15 MiB</div></div>' +
        '</div>' +
        '<div class="table-wrap"><table><thead><tr><th>LSP Method</th><th>Parity</th><th class="num">Rate</th><th class="num">Matched / Checked</th><th class="num">Non-Empty</th></tr></thead><tbody>' + mRows + '</tbody></table></div>';
    }

    // 8. Top-10 Pareto Bottlenecks
    var paretoTab = "stats";
    function renderParetoTable() {
      var wrap = document.getElementById("pareto-table-wrap");
      if (!wrap) return;
      if (paretoTab === "stats") {
        var rows = (latestDetail.pareto_stats_top10 || []).map(function (it, idx) {
          var samp = (it.samples && it.samples.length) ? it.samples[0].replace(/`/g, "").split("\\\\|").join("|") : "—";
          var dTxt = (it.delta != null)
            ? (it.delta > 0 ? "+" : "") + num(it.delta) + (it.pct_change != null ? " (" + (it.pct_change > 0 ? "+" : "") + it.pct_change.toFixed(1) + "%)" : "")
            : "—";
          var dCls = it.delta != null ? (it.delta < 0 ? "pos" : (it.delta > 0 ? "neg" : "neu")) : "neu";
          return '<tr><td class="num">' + (idx + 1) + '</td><td><code>' + esc(it.reason) + '</code></td>' +
            '<td style="width:140px;">' + svgBar(it.share, "var(--accent)") + '</td>' +
            '<td class="num">' + pct(it.share) + '</td><td class="num"><strong>' + num(it.count) + '</strong></td>' +
            '<td class="num"><span class="delta ' + dCls + '">' + esc(dTxt) + '</span></td>' +
            '<td class="wrap" style="font-family:var(--mono);font-size:11.5px;color:var(--muted);">' + esc(samp) + '</td></tr>';
        }).join("");
        wrap.innerHTML = '<table><thead><tr><th class="num">#</th><th>Failure Reason</th><th>Share Bar</th><th class="num">Share</th><th class="num">Count</th><th class="num">Delta</th><th>Sample Site</th></tr></thead><tbody>' + rows + '</tbody></table>';
      } else {
        var rows2 = (latestDetail.pareto_cross_top10 || []).map(function (it, idx) {
          return '<tr><td class="num">' + (idx + 1) + '</td><td><code>' + esc(it.source) + '</code></td>' +
            '<td><code>' + esc(it.bucket) + '</code></td><td class="num"><strong>' + num(it.count) + '</strong></td>' +
            '<td class="wrap" style="font-family:var(--mono);font-size:11.5px;color:var(--muted);">' + esc((it.sample || "—").replace(/`/g, "").split("\\\\|").join("|")) + '</td></tr>';
        }).join("");
        wrap.innerHTML = '<table><thead><tr><th class="num">#</th><th>Source</th><th>Failure Bucket</th><th class="num">Count</th><th>Concrete Example</th></tr></thead><tbody>' + rows2 + '</tbody></table>';
      }
    }
    document.querySelectorAll("[data-ptab]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        paretoTab = btn.getAttribute("data-ptab");
        document.querySelectorAll("[data-ptab]").forEach(function (b) { b.classList.toggle("active", b === btn); });
        renderParetoTable();
      });
    });

    // Copy reproducibility commands
    var copyBtn = document.getElementById("copy-repro");
    if (copyBtn) {
      copyBtn.addEventListener("click", function () {
        var box = document.getElementById("repro-box");
        var txt = box ? box.textContent.replace(/^Copy/, "").trim() : "";
        if (navigator.clipboard && navigator.clipboard.writeText) {
          navigator.clipboard.writeText(txt).then(function () {
            copyBtn.textContent = "Copied!";
            setTimeout(function () { copyBtn.textContent = "Copy"; }, 1600);
          }).catch(function () {});
        }
      });
    }

    function fmtWrongJs(gdObj) {
      if (!gdObj) return "—";
      var raw = pct(gdObj.wrong_target_rate, 2) + " (" + num(gdObj.wrong_target_count) + "/" + num(gdObj.total_sampled) + ")";
      var coll = Number(gdObj.scip_ws_registry_collision_count || 0);
      if (coll > 0) {
        var adjCnt = gdObj.wrong_target_excl_scip_collisions_count != null
          ? gdObj.wrong_target_excl_scip_collisions_count
          : Math.max(0, Number(gdObj.wrong_target_count || 0) - coll);
        var adjRate = gdObj.wrong_target_excl_scip_collisions_rate != null
          ? gdObj.wrong_target_excl_scip_collisions_rate
          : (gdObj.total_sampled ? adjCnt / gdObj.total_sampled : 0);
        return raw + " [excl. " + coll + " SCIP coll.: " + adjCnt + "/" + num(gdObj.total_sampled) + " = " + pct(adjRate, 2) + "]";
      }
      return raw;
    }

    // 8b. Extended Regression Corpus
    function renderHoldout() {
      var sec = document.getElementById("holdout-section");
      var card = document.getElementById("holdout-card");
      var sub = document.getElementById("holdout-subtitle");
      var ho = latestDetail.holdout;
      if (!sec || !card || !ho) return;
      var hScip = ho.scip_parity || null;
      var hComp = ho.masked_completion || null;
      var hSt = ho.analysis_stats || null;
      if (!hScip && !hComp && !(hSt && hSt.repos_count > 0)) return;
      sec.style.display = "block";
      var hRepos = hScip ? (hScip.repos || []).map(function (r) { return r.name; })
        : (hComp ? (hComp.repos || []).map(function (r) { return r.name; })
        : (hSt ? (hSt.repos || []).map(function (r) { return r.repo; }) : []));
      if (sub) {
        sub.textContent = "Extended regression corpus (" + hRepos.join(", ") + ") · " +
          num(ho.oob_total || 0) + " OOB of " + num(ho.total_raw_occurrences || 0) + " SCIP occs · " +
          num(ho.mutated_files || 0) + " files mutated";
      }
      var cmpRows = [];
      if (hScip) {
        var hgd = hScip.summary.goto_def, hfr = hScip.summary.find_refs;
        var gDef = ppDelta(hgd.exact_match_rate, M.scip_def_exact_rate);
        var gRef = ppDelta(hfr.micro_f1, M.scip_refs_micro_f1);
        cmpRows.push('<tr><td><strong>SCIP Go-to-Def (Exact / Raw Wrong)</strong></td><td class="num">' + pct(M.scip_def_exact_rate) + ' / ' + pct(M.scip_def_wrong_rate, 2) + '</td><td class="num wrap"><strong>' + pct(hgd.exact_match_rate) + '</strong> / ' + esc(fmtWrongJs(hgd)) + '</td><td class="num">' + (gDef ? esc(gDef.text) : "—") + '</td></tr>');
        cmpRows.push('<tr><td><strong>SCIP Find-Refs (Micro F1 / Silent)</strong></td><td class="num">' + pct(M.scip_refs_micro_f1) + ' / ' + pct(M.scip_refs_silent_miss_sym_rate) + '</td><td class="num"><strong>' + pct(hfr.micro_f1) + '</strong> / ' + pct(hfr.silent_miss_symbol_rate) + '</td><td class="num">' + (gRef ? esc(gRef.text) : "—") + '</td></tr>');
      }
      if (hComp) {
        var hco = hComp.summary.overall;
        var gCo = ppDelta(hco.recall_at_all, M.comp_recall_at_all);
        cmpRows.push('<tr><td><strong>Masked Completion (R@All / R@5 / MRR)</strong></td><td class="num">' + pct(M.comp_recall_at_all) + ' / ' + pct(M.comp_recall_at_5) + ' / ' + (M.comp_mrr != null ? M.comp_mrr.toFixed(3) : "—") + '</td><td class="num"><strong>' + pct(hco.recall_at_all) + '</strong> / ' + pct(hco.recall_at_5) + ' / ' + Number(hco.mrr || 0).toFixed(3) + '</td><td class="num">' + (gCo ? esc(gCo.text) : "—") + '</td></tr>');
      }
      if (hSt && hSt.repos_count > 0) {
        var gTy = ppDelta(hSt.types.known_rate, M.stats_type_coverage_rate);
        cmpRows.push('<tr><td><strong>rsym stats (Types / Calls / Paths)</strong></td><td class="num">' + pct(M.stats_type_coverage_rate) + ' / ' + pct(M.stats_call_resolution_rate) + ' / ' + pct(M.stats_path_resolution_rate) + '</td><td class="num"><strong>' + pct(hSt.types.known_rate) + '</strong> / ' + pct(hSt.calls.resolved_rate) + ' / ' + pct(hSt.paths.resolved_rate) + '</td><td class="num">' + (gTy ? esc(gTy.text) : "—") + '</td></tr>');
      }
      var sMap = {}, cMap = {}, stMap = {};
      if (hScip) (hScip.repos || []).forEach(function (r) { sMap[r.name] = r; });
      if (hComp) (hComp.repos || []).forEach(function (r) { cMap[r.name] = r; });
      if (hSt) (hSt.repos || []).forEach(function (r) { stMap[r.repo] = r; });
      var rRows = hRepos.map(function (rn) {
        var rs = sMap[rn], rc = cMap[rn], rst = stMap[rn];
        var phys = Math.max(
          rs ? Number((rs.goto_def.server_memory_post_soak || {}).phys_footprint_mb || 0) : 0,
          rc ? Number((rc.metrics.server_memory_post_soak || {}).phys_footprint_mb || 0) : 0
        );
        return '<tr><td><strong><code>' + esc(rn) + '</code></strong></td><td>' + esc((rs || rc || {}).tier || "H") + '</td>' +
          '<td class="num wrap">' + (rs ? pct(rs.goto_def.exact_match_rate) + ' / ' + esc(fmtWrongJs(rs.goto_def)) + ' (' + Number(rs.goto_def.latency_ms.p95 || 0).toFixed(1) + 'ms)' : "—") + '</td>' +
          '<td class="num">' + (rs ? pct(rs.find_refs.micro_f1) + ' (' + rs.find_refs.silent_miss_symbols + '/' + rs.find_refs.total_sampled + ')' : "—") + '</td>' +
          '<td class="num">' + (rc ? pct(rc.metrics.overall.recall_at_all) + ' / ' + pct(rc.metrics.overall.recall_at_5) + ' / ' + Number(rc.metrics.overall.mrr || 0).toFixed(3) : "—") + '</td>' +
          '<td class="num">' + (rst ? pct(rst.types.known_rate) + ' / ' + pct(rst.calls.resolved_rate) : "—") + '</td>' +
          '<td class="num">' + (phys > 0 ? phys.toFixed(1) + ' MiB' : "—") + '</td></tr>';
      }).join("");
      card.innerHTML =
        '<div class="table-wrap" style="margin-bottom:14px;"><table><thead><tr><th>Yardstick</th><th class="num">Dev (5 Repos)</th><th class="num">Extended Regression Corpus</th><th class="num">Gap (Extended - Dev)</th></tr></thead><tbody>' + cmpRows.join("") + '</tbody></table></div>' +
        '<div class="table-wrap"><table><thead><tr><th>Repository</th><th>Tier</th><th class="num">Def Exact / Raw Wrong (P95)</th><th class="num">Refs F1 (Silent)</th><th class="num">Comp R@All / R@5 / MRR</th><th class="num">Stats Types / Calls</th><th class="num">LSP Phys</th></tr></thead><tbody>' + rRows + '</tbody></table></div>';
    }

    // 8c. Untrusted Default vs Opt-In --proc-macros
    function renderProcMacros() {
      var sec = document.getElementById("proc-macro-section");
      var card = document.getElementById("proc-macro-card");
      var pm = latestDetail.proc_macro_compare;
      if (!sec || !card || !pm || !(pm.repos || []).length) return;
      sec.style.display = "block";
      var rows = (pm.repos || []).map(function (r) {
        var u = r.untrusted_default, p = r.opt_in_proc_macros, d = r.deltas;
        return '<tr><td><strong><code>' + esc(r.name) + '</code></strong></td>' +
          '<td class="num">' + pct(u.stats.types_known_rate) + ' &rarr; <strong>' + pct(p.stats.types_known_rate) + '</strong> (' + (d.types_known_pp >= 0 ? "+" : "") + Number(d.types_known_pp).toFixed(2) + 'pp)</td>' +
          '<td class="num">' + num(u.stats.proc_macro_disabled_failures) + ' &rarr; <strong>' + num(p.stats.proc_macro_disabled_failures) + '</strong></td>' +
          '<td class="num">' + (d.failures_delta > 0 ? "+" : "") + num(d.failures_delta) + '</td>' +
          '<td class="num">' + pct(u.goto_def.exact_match_rate) + ' &rarr; ' + pct(p.goto_def.exact_match_rate) + '</td>' +
          '<td class="num">' + pct(u.find_refs.micro_f1) + ' &rarr; ' + pct(p.find_refs.micro_f1) + '</td>' +
          '<td class="num">' + fmtDec(u.goto_def.phys_mb || 0, 1) + ' &rarr; ' + fmtDec(p.goto_def.phys_mb || 0, 1) + ' MiB</td></tr>';
      }).join("");
      var su = (pm.summary || {}).untrusted_default, sp = (pm.summary || {}).opt_in_proc_macros;
      if (su && sp) {
        rows += '<tr class="agg-row"><td>AGGREGATE</td>' +
          '<td class="num">' + pct(su.types_known_rate) + ' &rarr; ' + pct(sp.types_known_rate) + '</td>' +
          '<td class="num">' + num(su.proc_macro_disabled_failures) + ' &rarr; ' + num(sp.proc_macro_disabled_failures) + '</td>' +
          '<td class="num">' + (sp.failures_total - su.failures_total > 0 ? "+" : "") + num(sp.failures_total - su.failures_total) + '</td>' +
          '<td class="num">' + pct(su.goto_def_exact_rate) + ' &rarr; ' + pct(sp.goto_def_exact_rate) + '</td>' +
          '<td class="num">—</td><td class="num">max ' + fmtDec(su.max_lsp_phys_mb || 0, 1) + ' &rarr; ' + fmtDec(sp.max_lsp_phys_mb || 0, 1) + ' MiB</td></tr>';
      }
      card.innerHTML = '<div class="table-wrap"><table><thead><tr><th>Repo</th><th class="num">Stats Types (Off &rarr; On)</th><th class="num">proc_macro_disabled</th><th class="num">Total Fails &Delta;</th><th class="num">SCIP Def (Off &rarr; On)</th><th class="num">SCIP Refs F1 (Off &rarr; On)</th><th class="num">LSP Phys</th></tr></thead><tbody>' + rows + '</tbody></table></div>';
    }

    // 8d. Real Coding Agent End-to-End A/B Evaluation
    function renderAgentE2E() {
      var sec = document.getElementById("agent-e2e-section");
      var card = document.getElementById("agent-e2e-card");
      var sub = document.getElementById("agent-e2e-subtitle");
      var e2e = latestDetail.agent_e2e;
      if (!sec || !card || !e2e) return;
      var pr = e2e.protocol_replay && e2e.protocol_replay.summary;
      var ll = e2e.live_llm && e2e.live_llm.summary;
      if (!pr && !ll) return;
      sec.style.display = "block";
      if (sub) {
        var parts = [];
        if (pr) parts.push("Protocol Replay (" + num(pr.tasks) + " multi-step tasks)");
        if (ll) parts.push("Live LLM (" + num(ll.tasks) + " tasks, " + esc(ll.driver || "codex") + "/" + esc(ll.model || "default") + ")");
        sub.textContent = parts.join(" · ") + " — SCIP-graded Arm A (rg + read) vs Arm B (rsym CLI)";
      }
      var html = "";
      if (pr && (pr.rg_read || pr.rsym_agent)) {
        var pRows = "";
        if (pr.rg_read) {
          var pa = pr.rg_read;
          pRows += '<tr><td><strong>Arm A (<code>rg</code> + bounded read)</strong></td><td class="num">' + pct(pa.combined_micro_f1) + '</td><td class="num">' + pct(pa.file_micro_f1) + '</td><td class="num">' + num(pa.total_tool_calls) + ' (' + Number(pa.mean_tool_calls || 0).toFixed(1) + '/task)</td><td class="num">' + num(pa.total_context_tokens) + '</td><td class="num">' + Number(pa.snr_tp_per_1k_tok || 0).toFixed(2) + '</td><td class="num">' + Number((pa.wall_ms || {}).mean || 0).toFixed(1) + ' ms</td></tr>';
        }
        if (pr.rsym_agent) {
          var pb = pr.rsym_agent;
          pRows += '<tr class="agg-row"><td><strong>Arm B (<code>rsym</code> CLI <code>impact</code>/<code>batch</code>)</strong></td><td class="num">' + pct(pb.combined_micro_f1) + ' (' + (pr.combined_f1_delta_pp >= 0 ? "+" : "") + Number(pr.combined_f1_delta_pp || 0).toFixed(1) + 'pp)</td><td class="num">' + pct(pb.file_micro_f1) + ' (' + (pr.file_f1_delta_pp >= 0 ? "+" : "") + Number(pr.file_f1_delta_pp || 0).toFixed(1) + 'pp)</td><td class="num">' + num(pb.total_tool_calls) + ' (' + (pr.tool_call_reduction_pct * 100).toFixed(1) + '% fewer)</td><td class="num">' + num(pb.total_context_tokens) + ' (' + (pr.token_reduction_pct * 100).toFixed(1) + '% fewer)</td><td class="num">' + Number(pb.snr_tp_per_1k_tok || 0).toFixed(2) + ' (' + Number(pr.snr_multiplier_vs_rg || 0).toFixed(2) + 'x)</td><td class="num">' + Number((pb.wall_ms || {}).mean || 0).toFixed(1) + ' ms</td></tr>';
        }
        html += '<div style="font-weight:700;margin-bottom:8px;">Deterministic Multi-Step Protocol Replay (' + num(pr.tasks) + ' Tasks)</div>';
        html += '<div class="table-wrap" style="margin-bottom:14px;"><table><thead><tr><th>Arm</th><th class="num">Combined F1</th><th class="num">File F1</th><th class="num">Tool Calls</th><th class="num">Context Tokens</th><th class="num">SNR (TP/1K)</th><th class="num">Mean Wall</th></tr></thead><tbody>' + pRows + '</tbody></table></div>';
        var byWf = pr.by_workflow || {};
        var wfKeys = Object.keys(byWf);
        if (wfKeys.length) {
          var wfRows = wfKeys.map(function (wk) {
            var wd = byWf[wk], wa = wd.rg_read, wb = wd.rsym_agent;
            return '<tr><td><code>' + esc(wk) + '</code></td><td class="num">' + num(wd.tasks) + '</td><td class="num">' + pct(wa.combined_micro_f1) + '</td><td class="num"><strong>' + pct(wb.combined_micro_f1) + '</strong></td><td class="num">' + num(wa.total_tool_calls) + ' &rarr; <strong>' + num(wb.total_tool_calls) + '</strong></td><td class="num">' + num(wa.total_context_tokens) + ' &rarr; <strong>' + num(wb.total_context_tokens) + '</strong></td><td class="num"><strong>' + (wd.token_reduction_pct >= 0 ? "+" : "") + (wd.token_reduction_pct * 100).toFixed(1) + '%</strong></td></tr>';
          }).join("");
          html += '<div class="table-wrap" style="margin-bottom:14px;"><table><thead><tr><th>Workflow</th><th class="num">Tasks</th><th class="num">Arm A F1</th><th class="num">Arm B F1</th><th class="num">Calls (A &rarr; B)</th><th class="num">Tokens (A &rarr; B)</th><th class="num">Token Red.</th></tr></thead><tbody>' + wfRows + '</tbody></table></div>';
        }
      }
      if (ll && (ll.rg_read || ll.rsym_agent)) {
        var lRows = "";
        if (ll.rg_read) {
          var la = ll.rg_read;
          lRows += '<tr><td><strong>Arm A (<code>rg</code> + read)</strong></td><td class="num">' + pct(la.combined_micro_f1) + '</td><td class="num">' + pct(la.file_micro_f1) + '</td><td class="num">' + num(la.total_llm_turns) + '</td><td class="num">' + num(la.total_shim_tool_calls) + ' (rg=' + num(la.rg_calls) + ', rd=' + num(la.read_calls) + ')</td><td class="num">' + num(la.total_tool_stdout_bytes) + ' B</td><td class="num">' + num(la.total_llm_tokens) + '</td><td class="num">' + (Number((la.wall_ms || {}).total || 0) / 1000).toFixed(1) + 's</td></tr>';
        }
        if (ll.rsym_agent) {
          var lb = ll.rsym_agent;
          var bF1d = ll.combined_f1_delta_pp != null ? ' (' + (ll.combined_f1_delta_pp >= 0 ? "+" : "") + Number(ll.combined_f1_delta_pp).toFixed(1) + 'pp)' : "";
          var bFF1d = ll.file_f1_delta_pp != null ? ' (' + (ll.file_f1_delta_pp >= 0 ? "+" : "") + Number(ll.file_f1_delta_pp).toFixed(1) + 'pp)' : "";
          var bTBd = ll.tool_stdout_reduction_pct != null ? ' (' + (ll.tool_stdout_reduction_pct * 100).toFixed(1) + '%)' : "";
          var bTKd = ll.llm_token_reduction_pct != null ? ' (' + (ll.llm_token_reduction_pct * 100).toFixed(1) + '%)' : "";
          var bWLd = ll.wall_time_reduction_pct != null ? ' (' + (ll.wall_time_reduction_pct * 100).toFixed(1) + '%)' : "";
          lRows += '<tr class="agg-row"><td><strong>Arm B (<code>rsym</code> CLI + read)</strong></td><td class="num">' + pct(lb.combined_micro_f1) + bF1d + '</td><td class="num">' + pct(lb.file_micro_f1) + bFF1d + '</td><td class="num">' + num(lb.total_llm_turns) + '</td><td class="num">' + num(lb.total_shim_tool_calls) + ' (rsym=' + num(lb.rsym_calls) + ', rg=' + num(lb.rg_calls) + ', rd=' + num(lb.read_calls) + ')</td><td class="num">' + num(lb.total_tool_stdout_bytes) + ' B' + bTBd + '</td><td class="num">' + num(lb.total_llm_tokens) + bTKd + '</td><td class="num">' + (Number((lb.wall_ms || {}).total || 0) / 1000).toFixed(1) + 's' + bWLd + '</td></tr>';
        }
        html += '<div style="font-weight:700;margin:8px 0;">Live LLM Coding Agent A/B (' + num(ll.tasks) + ' Tasks · <code>' + esc(ll.driver || "codex") + '</code> / <code>' + esc(ll.model || "default") + '</code>)</div>';
        html += '<div class="table-wrap"><table><thead><tr><th>Arm</th><th class="num">Combined F1</th><th class="num">File F1</th><th class="num">Turns</th><th class="num">Tool Calls</th><th class="num">Tool Stdout</th><th class="num">Real LLM Tokens</th><th class="num">Total Wall</th></tr></thead><tbody>' + lRows + '</tbody></table></div>';
      }
      card.innerHTML = html;
    }

    // 8e. Exam 1: Application-Stack Corpus & --all-features Dual-Perspective
    function renderAppstackAndAllFeatures() {
      var sec = document.getElementById("appstack-section");
      var card = document.getElementById("appstack-card");
      var sub = document.getElementById("appstack-subtitle");
      var ap = latestDetail.appstack;
      var af = latestDetail.all_features;
      if (!sec || !card || (!ap && !af)) return;
      sec.style.display = "block";
      if (sub) sub.textContent = "Modern web/RPC/SQL app stacks (axum, tonic, sqlx) & full --all-features cfg evaluation (tower, hyper, tokio)";
      var html = "";
      function buildCorpusTable(title, blk) {
        if (!blk) return "";
        var scip = blk.scip_parity || {}, comp = blk.masked_completion || {}, st = blk.analysis_stats || {};
        var sMap = {}, cMap = {}, stMap = {};
        (scip.repos || []).forEach(function (r) { sMap[r.name] = r; });
        (comp.repos || []).forEach(function (r) { cMap[r.name] = r; });
        (st.repos || []).forEach(function (r) { stMap[r.repo] = r; });
        var names = Object.keys(sMap).concat(Object.keys(cMap)).concat(Object.keys(stMap)).filter(function (v, i, a) { return a.indexOf(v) === i; });
        if (!names.length) return "";
        var rows = names.map(function (rn) {
          var rs = sMap[rn], rc = cMap[rn], rst = stMap[rn];
          var phys = Math.max(
            rs && rs.goto_def && rs.goto_def.server_memory_post_soak ? Number(rs.goto_def.server_memory_post_soak.phys_footprint_mb || 0) : 0,
            rc && rc.metrics && rc.metrics.server_memory_post_soak ? Number(rc.metrics.server_memory_post_soak.phys_footprint_mb || 0) : 0
          );
          return '<tr><td><strong><code>' + esc(rn) + '</code></strong></td>' +
            '<td class="num wrap">' + (rs ? pct(rs.goto_def.exact_match_rate) + ' / ' + esc(fmtWrongJs(rs.goto_def)) + ' (' + Number((rs.goto_def.latency_ms || {}).p95 || 0).toFixed(1) + 'ms)' : "—") + '</td>' +
            '<td class="num">' + (rs ? pct(rs.find_refs.micro_f1) + ' (' + num(rs.find_refs.silent_miss_symbols) + '/' + num(rs.find_refs.total_sampled) + ')' : "—") + '</td>' +
            '<td class="num">' + (rc ? pct(rc.metrics.overall.recall_at_all) + ' / ' + pct(rc.metrics.overall.recall_at_5) + ' / ' + Number(rc.metrics.overall.mrr || 0).toFixed(3) : "—") + '</td>' +
            '<td class="num">' + (rst ? pct(rst.types.known_rate) + ' / ' + pct(rst.calls.resolved_rate) : "—") + '</td>' +
            '<td class="num">' + (phys > 0 ? phys.toFixed(2) + ' MiB' : "—") + '</td></tr>';
        }).join("");
        var sa = scip.summary || scip.aggregate, ca = comp.summary || comp.aggregate, sta = st.aggregate || (st.repos_count ? st : null);
        if (sa || ca || sta) {
          rows += '<tr class="agg-row"><td>AGGREGATE</td>' +
            '<td class="num wrap">' + (sa && sa.goto_def ? pct(sa.goto_def.exact_match_rate) + ' / ' + esc(fmtWrongJs(sa.goto_def)) : "—") + '</td>' +
            '<td class="num">' + (sa && sa.find_refs ? pct(sa.find_refs.micro_f1) + ' (' + num(sa.find_refs.silent_miss_symbols) + '/' + num(sa.find_refs.total_sampled) + ')' : "—") + '</td>' +
            '<td class="num">' + (ca && ca.overall ? pct(ca.overall.recall_at_all) + ' / ' + pct(ca.overall.recall_at_5) + ' / ' + Number(ca.overall.mrr || 0).toFixed(3) : "—") + '</td>' +
            '<td class="num">' + (sta && sta.types && sta.calls ? pct(sta.types.known_rate) + ' / ' + pct(sta.calls.resolved_rate) : "—") + '</td>' +
            '<td class="num">—</td></tr>';
        }
        return '<div style="font-weight:700;margin:4px 0 8px;">' + esc(title) + '</div>' +
          '<div class="table-wrap" style="margin-bottom:14px;"><table><thead><tr><th>Repo</th><th class="num">Def Exact / Raw Wrong (P95)</th><th class="num">Refs F1 (Silent)</th><th class="num">Comp R@All / R@5 / MRR</th><th class="num">Stats Types / Calls</th><th class="num">LSP Phys</th></tr></thead><tbody>' + rows + '</tbody></table></div>';
      }
      html += buildCorpusTable("Application-Stack Corpus (axum, tonic, sqlx — Default Features)", ap);
      html += buildCorpusTable("--all-features Full-Cfg Evaluation (tower, hyper, tokio)", af);
      card.innerHTML = html;
    }

    // 8f. Exam 2: Compile-Verified Refactoring & Code-Action Soundness
    function renderRefactorBench() {
      var sec = document.getElementById("refactor-section");
      var card = document.getElementById("refactor-card");
      var sub = document.getElementById("refactor-subtitle");
      var rb = latestDetail.refactor_compile_bench;
      if (!sec || !card || !rb || !rb.aggregate) return;
      sec.style.display = "block";
      var agg = rb.aggregate;
      if (sub) {
        sub.textContent = "Closed-loop cargo check on isolated copies · Rename " +
          num(agg.rename_compile_pass) + "/" + num(agg.rename_applied) + " (" + pct(agg.rename_soundness_rate) + ") · " +
          "Code Actions " + num(agg.actions_compile_pass) + "/" + num(agg.actions_offered) + " (" + pct(agg.actions_soundness_rate) + ") · " +
          "Adversarial Refused " + num(agg.adversarial_refused) + "/" + num(agg.adversarial_total) + " · Max Phys " + Number(agg.max_phys_mb || 0).toFixed(2) + " MiB";
      }
      var rRows = (rb.repos || []).map(function (r) {
        var rn = r.rename || {}, adv = r.adversarial_refusal || {};
        return '<tr><td><strong><code>' + esc(r.repo) + '</code></strong></td>' +
          '<td class="num">' + num(rn.applied) + '/' + num(rn.sampled) + ' (' + num(rn.multi_file_applied) + ' multi-file)</td>' +
          '<td class="num"><strong>' + num(rn.applied_compile_pass) + '/' + num(rn.applied) + ' (' + pct(rn.compile_soundness_rate) + ')</strong></td>' +
          '<td class="num">' + num(rn.applied_compile_fail) + '</td>' +
          '<td class="num">' + num(rn.clean_refused) + '</td>' +
          '<td class="num"><strong>' + num(adv.refused_safely) + '/' + num(adv.total) + '</strong></td>' +
          '<td class="num">' + Number(rn.p50_ms || 0).toFixed(1) + ' / ' + Number(rn.p95_ms || 0).toFixed(1) + ' ms</td>' +
          '<td class="num">' + Number(r.phys_mb || 0).toFixed(2) + ' MiB</td></tr>';
      }).join("");
      var aOrder = ["fill_struct_fields", "fill_match_arms", "implement_missing_members", "auto_import"];
      var aRows = aOrder.map(function (k) {
        var av = (agg.by_action || {})[k];
        if (!av) return "";
        return '<tr><td><code>' + esc(k) + '</code></td>' +
          '<td class="num">' + num(av.verified_broken_sites) + '</td>' +
          '<td class="num">' + num(av.offered) + '/' + num(av.verified_broken_sites) + ' (' + pct(av.offer_rate) + ')</td>' +
          '<td class="num"><strong>' + num(av.compile_pass) + '/' + num(av.offered) + ' (' + pct(av.soundness_rate) + ')</strong></td>' +
          '<td class="num">' + num(av.compile_fail) + '</td>' +
          '<td class="num">' + Number(av.max_p95_ms || 0).toFixed(1) + ' ms</td></tr>';
      }).join("");
      aRows += '<tr class="agg-row"><td>ALL CODE ACTIONS</td><td class="num">' + num(agg.actions_verified_broken) + '</td><td class="num">' + num(agg.actions_offered) + '/' + num(agg.actions_verified_broken) + ' (' + pct(agg.actions_offer_rate) + ')</td><td class="num">' + num(agg.actions_compile_pass) + '/' + num(agg.actions_offered) + ' (' + pct(agg.actions_soundness_rate) + ')</td><td class="num">' + num(agg.actions_compile_fail) + '</td><td class="num">—</td></tr>';
      card.innerHTML =
        '<div style="font-weight:700;margin-bottom:8px;">Cross-File <code>textDocument/rename</code> &amp; Adversarial Fail-Closed Probes</div>' +
        '<div class="table-wrap" style="margin-bottom:14px;"><table><thead><tr><th>Repo</th><th class="num">Applied</th><th class="num">cargo check Pass</th><th class="num">Broken</th><th class="num">Refused</th><th class="num">Adversarial</th><th class="num">P50 / P95</th><th class="num">Phys</th></tr></thead><tbody>' + rRows + '</tbody></table></div>' +
        '<div style="font-weight:700;margin-bottom:8px;">Structural Code Actions (<code>cargo check</code> Closed-Loop Soundness)</div>' +
        '<div class="table-wrap"><table><thead><tr><th>Code Action</th><th class="num">Broken Sites</th><th class="num">Offered</th><th class="num">cargo check Pass</th><th class="num">Broken</th><th class="num">Max P95</th></tr></thead><tbody>' + aRows + '</tbody></table></div>';
    }

    // 8g. Exam 3: Broken Syntax-Tree & Live DirtyOverlay Typing
    function renderBrokenSyntaxBench() {
      var sec = document.getElementById("broken-syntax-section");
      var card = document.getElementById("broken-syntax-card");
      var sub = document.getElementById("broken-syntax-subtitle");
      var bs = latestDetail.broken_syntax_bench;
      if (!sec || !card || !bs || !bs.aggregate) return;
      sec.style.display = "block";
      var agg = bs.aggregate;
      if (sub) {
        sub.textContent = num(agg.broken_hits) + "/" + num(agg.total_probes) + " (" + pct(agg.overall_recovery_rate) + ") recovery · " +
          pct(agg.overall_retention_vs_clean) + " retention vs clean · " +
          num(agg.total_crashes) + " crashes · " + num(agg.total_rpc_errors) + " RPC errors · " +
          num(agg.total_disk_mutated) + " disk mutations · Max P95 " + Number(agg.max_p95_ms || 0).toFixed(1) + " ms";
      }
      var bySc = agg.by_scenario || {};
      var sRows = Object.keys(bySc).map(function (sk) {
        var sv = bySc[sk];
        return '<tr><td><code>' + esc(sk) + '</code></td>' +
          '<td class="num">' + num(sv.samples) + '</td>' +
          '<td class="num">' + num(sv.clean_hits) + '</td>' +
          '<td class="num"><strong>' + num(sv.broken_hits) + '</strong></td>' +
          '<td class="num"><strong>' + pct(sv.recovery_rate) + '</strong></td>' +
          '<td class="num">' + pct(sv.retention_vs_clean) + '</td>' +
          '<td class="num">' + Number(sv.max_p95_ms || 0).toFixed(1) + ' ms</td></tr>';
      }).join("");
      sRows += '<tr class="agg-row"><td>AGGREGATE (' + num(agg.repos) + ' Repos)</td><td class="num">' + num(agg.total_probes) + '</td><td class="num">' + num(agg.clean_hits) + '</td><td class="num">' + num(agg.broken_hits) + '</td><td class="num">' + pct(agg.overall_recovery_rate) + '</td><td class="num">' + pct(agg.overall_retention_vs_clean) + '</td><td class="num">max ' + Number(agg.max_p95_ms || 0).toFixed(1) + ' ms</td></tr>';
      card.innerHTML = '<div class="table-wrap"><table><thead><tr><th>Scenario</th><th class="num">Probes</th><th class="num">Clean Hits</th><th class="num">Broken Hits</th><th class="num">Recovery</th><th class="num">Retention vs Clean</th><th class="num">Max P95</th></tr></thead><tbody>' + sRows + '</tbody></table></div>';
    }

    // Initial render
    renderKPIs();
    renderTrendControls();
    renderTrendChart();
    renderBurnChart();
    renderGuardrails();
    renderCapabilities();
    renderRepoTabs();
    renderRepoPanel();
    renderParetoFrontier();
    renderGitReplay();
    renderHoldout();
    renderProcMacros();
    renderAgentE2E();
    renderAppstackAndAllFeatures();
    renderRefactorBench();
    renderBrokenSyntaxBench();
    renderParetoTable();
  })();
  </script>
</body>
</html>
"""
    return (
        template.replace("__PAGE_TITLE__", page_title)
        .replace("__RSYM_VER__", rsym_ver)
        .replace("__RA_VER__", ra_ver)
        .replace("__PLATFORM__", plat)
        .replace("__GEN_AT__", gen_at)
        .replace("__EMBEDDED_JSON__", embedded_json)
    )


def write_pages_bundle(
    pages_dir: str,
    current_sc: dict[str, Any],
    history_specs: list[str] | None = None,
    current_label: str | None = None,
    merge_existing_history_path: str | None = None,
) -> tuple[str, str]:
    """Write `history.json`, `index.html`, and `.nojekyll` into `pages_dir`."""
    existing_history = load_json_opt(merge_existing_history_path) if merge_existing_history_path else None
    history = build_history_payload(
        current_sc,
        history_specs=history_specs,
        current_label=current_label,
        existing_history=existing_history,
    )
    os.makedirs(pages_dir, exist_ok=True)
    history_path = os.path.join(pages_dir, "history.json")
    index_path = os.path.join(pages_dir, "index.html")
    nojekyll_path = os.path.join(pages_dir, ".nojekyll")
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    with open(index_path, "w", encoding="utf-8") as f:
        f.write(render_pages_html(history))
    with open(nojekyll_path, "w", encoding="utf-8") as f:
        f.write("")
    return history_path, index_path


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Aggregate rsym benchmarks into scorecard.json, docs/SCORECARD.md, and docs/scorecard/")
    ap.add_argument("--conformance", default=DEFAULT_CONFORMANCE_PATH)
    ap.add_argument("--scip", default=DEFAULT_SCIP_PATH)
    ap.add_argument("--completion", default=DEFAULT_COMPLETION_PATH)
    ap.add_argument("--stats-glob", default=DEFAULT_STATS_GLOB)
    ap.add_argument("--git-replay", default=DEFAULT_GIT_REPLAY_PATH)
    ap.add_argument("--agent-nav", default=DEFAULT_AGENT_NAV_PATH)
    ap.add_argument("--agent-e2e", default=DEFAULT_AGENT_E2E_PATH, help="Optional E2E coding agent A/B JSON (`bench/agent_e2e_ab.py`)")
    ap.add_argument("--ra-ref", default=DEFAULT_RA_REF_PATH)
    ap.add_argument("--bin-dir", default=DEFAULT_BIN_DIR, help="Directory with release `rsym`/`rsym-lsp` for binary-size guardrail")
    ap.add_argument("--holdout-scip", default=DEFAULT_HOLDOUT_SCIP_PATH)
    ap.add_argument("--holdout-completion", default=DEFAULT_HOLDOUT_COMPLETION_PATH)
    ap.add_argument("--holdout-stats-glob", default=DEFAULT_HOLDOUT_STATS_GLOB)
    ap.add_argument("--appstack-scip", default=DEFAULT_APPSTACK_SCIP_PATH)
    ap.add_argument("--appstack-completion", default=DEFAULT_APPSTACK_COMPLETION_PATH)
    ap.add_argument("--appstack-stats-glob", default=DEFAULT_APPSTACK_STATS_GLOB)
    ap.add_argument("--all-features-scip", default=DEFAULT_ALL_FEATURES_SCIP_PATH)
    ap.add_argument("--all-features-completion", default=DEFAULT_ALL_FEATURES_COMPLETION_PATH)
    ap.add_argument("--all-features-stats-glob", default=DEFAULT_ALL_FEATURES_STATS_GLOB)
    ap.add_argument("--refactor-bench", default=DEFAULT_REFACTOR_BENCH_PATH)
    ap.add_argument("--broken-syntax-bench", default=DEFAULT_BROKEN_SYNTAX_BENCH_PATH)
    ap.add_argument("--proc-macro-compare", default=DEFAULT_PROC_MACRO_COMPARE_PATH)
    ap.add_argument("--baseline", default=None, help="Optional prior scorecard.json path to compute Before -> After deltas")
    ap.add_argument("--title", default=None, help="Optional custom Markdown heading for docs/SCORECARD.md")
    ap.add_argument("--json-out", default=DEFAULT_SCORECARD_JSON)
    ap.add_argument("--md-out", default=DEFAULT_SCORECARD_MD)
    ap.add_argument(
        "--history",
        nargs="*",
        default=None,
        help="Optional historical scorecard snapshots as Label=path.json (omit for a clean single-phase baseline)",
    )
    ap.add_argument(
        "--current-label",
        default=None,
        help="Optional label for the current run in history.json (e.g. 'Public baseline' or 'v0.1.0')",
    )
    ap.add_argument(
        "--pages-dir",
        default=None,
        help="Output directory for self-contained GitHub Pages dashboard (defaults to docs/scorecard when --md-out is docs/SCORECARD.md)",
    )
    ap.add_argument(
        "--merge-existing-history",
        default=None,
        help="Path to an existing `history.json` (e.g. `docs/scorecard/history.json`) to preserve historical phases and multi-repo sections during `--allow-partial` CI refreshes",
    )
    ap.add_argument("--no-pages", action="store_true", help="Skip generating docs/scorecard/ GitHub Pages bundle")
    ap.add_argument("--allow-partial", action="store_true", help="Allow generating scorecard if some inputs are missing")
    ap.add_argument(
        "--strict-guardrails",
        action="store_true",
        help="Exit non-zero if any evaluated guardrail has status FAIL (N/A guardrails do not fail)",
    )
    return ap.parse_args()


def main() -> int:
    args = parse_args()

    conformance = load_json_opt(args.conformance)
    scip = load_json_opt(args.scip)
    completion = load_json_opt(args.completion)
    git_replay = load_json_opt(args.git_replay)
    agent_nav = load_json_opt(args.agent_nav)
    agent_e2e_raw = load_json_opt(args.agent_e2e)
    agent_e2e = None
    if isinstance(agent_e2e_raw, dict):
        agent_e2e = {
            "corpus": agent_e2e_raw.get("corpus"),
            "config": _strip_legacy_e2e(agent_e2e_raw.get("config")),
            "protocol_replay": (
                {"summary": _strip_legacy_e2e(agent_e2e_raw["protocol_replay"].get("summary"))}
                if isinstance(agent_e2e_raw.get("protocol_replay"), dict)
                else None
            ),
            "live_llm": (
                {"summary": _strip_legacy_e2e(agent_e2e_raw["live_llm"].get("summary"))}
                if isinstance(agent_e2e_raw.get("live_llm"), dict)
                else None
            ),
        }
    ra_ref_raw = load_json_opt(args.ra_ref)
    binary_sizes = measure_binary_sizes(args.bin_dir)
    holdout_scip = load_json_opt(args.holdout_scip)
    holdout_completion = load_json_opt(args.holdout_completion)
    appstack_scip = load_json_opt(args.appstack_scip)
    appstack_completion = load_json_opt(args.appstack_completion)
    all_features_scip = load_json_opt(args.all_features_scip)
    all_features_completion = load_json_opt(args.all_features_completion)
    refactor_bench = load_json_opt(args.refactor_bench)
    broken_syntax_bench = load_json_opt(args.broken_syntax_bench)
    proc_macro_compare = load_json_opt(args.proc_macro_compare)
    ra_ref = None
    if isinstance(ra_ref_raw, dict):
        ra_ws = (ra_ref_raw.get("rsym_workspace") or {}).get("rust_analyzer")
        if isinstance(ra_ws, dict) and isinstance(ra_ws.get("mem"), dict):
            ra_ref = {
                "source": os.path.relpath(args.ra_ref, REPO_ROOT),
                "ready_ms": ra_ws.get("ready_ms"),
                "p50_ms": ra_ws.get("p50_ms"),
                "p95_ms": ra_ws.get("p95_ms"),
                "phys_footprint_mb": ra_ws["mem"].get("phys_footprint_mb"),
                "phys_peak_mb": ra_ws["mem"].get("phys_peak_mb"),
                "ps_rss_mb": ra_ws["mem"].get("ps_rss_mb"),
            }
    baseline = load_json_opt(args.baseline) if args.baseline else None
    if args.baseline and baseline is None:
        sys.exit(f"Baseline scorecard file not found: {args.baseline}")
    stats_paths = sorted(
        p
        for p in (
            set(glob.glob(args.stats_glob))
            | set(glob.glob(os.path.join(RESULTS_DIR, "corpus_stats_*.json")))
        )
        if not os.path.basename(p).startswith("holdout_stats_")
    )
    preferred_order = {
        "rsym": 0,
        "ripgrep-14.1.1": 1,
        "serde-1.0.228": 2,
        "clap-4.5.60": 3,
        "tokio-1.54.2": 4,
    }
    def _stats_sort_key(p: str) -> tuple[int, str]:
        nm = os.path.basename(p).removeprefix("corpus_stats_").removeprefix("stats_").removesuffix(".json")
        return (preferred_order.get(nm, 99), nm)
    stats_paths.sort(key=_stats_sort_key)
    stats_records = []
    for sp in stats_paths:
        raw = load_json_opt(sp)
        if raw is not None:
            stats_records.append(normalize_stats_artifact(sp, raw))

    holdout_stats_paths = sorted(glob.glob(args.holdout_stats_glob))
    holdout_order = {"tower-0.5.3": 0, "hyper-1.9.0": 1, "rust-analyzer": 2}
    holdout_stats_paths.sort(
        key=lambda p: (
            holdout_order.get(os.path.basename(p).removeprefix("holdout_stats_").removesuffix(".json"), 99),
            os.path.basename(p),
        )
    )
    holdout_stats_records = []
    for hsp in holdout_stats_paths:
        raw = load_json_opt(hsp)
        if raw is not None:
            holdout_stats_records.append(normalize_stats_artifact(hsp, raw))
    holdout_stats_agg = aggregate_stats(holdout_stats_records) if holdout_stats_records else None

    def _build_corpus_block(
        scip_obj: dict[str, Any] | None,
        comp_obj: dict[str, Any] | None,
        stats_agg_obj: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        if not (scip_obj or comp_obj or stats_agg_obj):
            return None
        return {
            "scip_parity": (
                {
                    "summary": scip_obj.get("summary"),
                    "repos": [
                        {
                            "name": r["name"],
                            "tier": r["tier"],
                            "ref": r["ref"],
                            "corpus_stats": r["corpus_stats"],
                            "goto_def": {k: v for k, v in r["goto_def"].items() if k != "top_failures"},
                            "find_refs": {k: v for k, v in r["find_refs"].items() if k != "top_failures"},
                        }
                        for r in scip_obj.get("repos", [])
                    ],
                }
                if scip_obj
                else None
            ),
            "masked_completion": (
                {
                    "summary": comp_obj.get("summary"),
                    "repos": [
                        {
                            "name": r["name"],
                            "tier": r["tier"],
                            "ref": r["ref"],
                            "scan_stats": r["scan_stats"],
                            "metrics": {k: v for k, v in r["metrics"].items() if k != "top_misses"},
                        }
                        for r in comp_obj.get("repos", [])
                    ],
                }
                if comp_obj
                else None
            ),
            "analysis_stats": stats_agg_obj,
        }

    appstack_stats_paths = sorted(glob.glob(args.appstack_stats_glob))
    appstack_order = {"axum-0.7.9": 0, "tonic-0.12.3": 1, "sqlx-0.8.3": 2}
    appstack_stats_paths.sort(
        key=lambda p: (
            appstack_order.get(os.path.basename(p).removeprefix("appstack_stats_").removesuffix(".json"), 99),
            os.path.basename(p),
        )
    )
    appstack_stats_records = [
        normalize_stats_artifact(p, raw)
        for p in appstack_stats_paths
        if (raw := load_json_opt(p)) is not None
    ]
    appstack_stats_agg = aggregate_stats(appstack_stats_records) if appstack_stats_records else None
    appstack_block = _build_corpus_block(appstack_scip, appstack_completion, appstack_stats_agg)

    all_features_stats_paths = sorted(glob.glob(args.all_features_stats_glob))
    af_order = {"tower-0.5.3": 0, "hyper-1.9.0": 1, "tokio-1.54.2": 2}
    all_features_stats_paths.sort(
        key=lambda p: (
            af_order.get(os.path.basename(p).removeprefix("all_features_stats_").removesuffix(".json"), 99),
            os.path.basename(p),
        )
    )
    all_features_stats_records = [
        normalize_stats_artifact(p, raw)
        for p in all_features_stats_paths
        if (raw := load_json_opt(p)) is not None
    ]
    all_features_stats_agg = aggregate_stats(all_features_stats_records) if all_features_stats_records else None
    all_features_block = _build_corpus_block(all_features_scip, all_features_completion, all_features_stats_agg)

    holdout_block: dict[str, Any] | None = None
    if holdout_scip or holdout_completion or holdout_stats_agg:
        h_oob = (
            sum(int(r.get("corpus_stats", {}).get("oob_occurrences_skipped", 0)) for r in holdout_scip.get("repos", []))
            if holdout_scip
            else 0
        )
        h_raw_occ = (
            sum(int(r.get("corpus_stats", {}).get("total_raw_occurrences", 0)) for r in holdout_scip.get("repos", []))
            if holdout_scip
            else 0
        )
        h_mut = (
            sum(
                0 if r["metrics"].get("disk_hashes_verified", 0) == r["metrics"].get("files_touched", -1) else 1
                for r in holdout_completion.get("repos", [])
            )
            if holdout_completion
            else 0
        )
        holdout_block = {
            "oob_total": h_oob,
            "total_raw_occurrences": h_raw_occ,
            "mutated_files": h_mut,
            "scip_parity": (
                {
                    "summary": holdout_scip.get("summary"),
                    "repos": [
                        {
                            "name": r["name"],
                            "tier": r["tier"],
                            "ref": r["ref"],
                            "corpus_stats": r["corpus_stats"],
                            "goto_def": {k: v for k, v in r["goto_def"].items() if k != "top_failures"},
                            "find_refs": {k: v for k, v in r["find_refs"].items() if k != "top_failures"},
                        }
                        for r in holdout_scip.get("repos", [])
                    ],
                }
                if holdout_scip
                else None
            ),
            "masked_completion": (
                {
                    "summary": holdout_completion.get("summary"),
                    "repos": [
                        {
                            "name": r["name"],
                            "tier": r["tier"],
                            "ref": r["ref"],
                            "scan_stats": r["scan_stats"],
                            "metrics": {k: v for k, v in r["metrics"].items() if k != "top_misses"},
                        }
                        for r in holdout_completion.get("repos", [])
                    ],
                }
                if holdout_completion
                else None
            ),
            "analysis_stats": holdout_stats_agg,
        }

    missing = []
    if conformance is None:
        missing.append(args.conformance)
    if scip is None:
        missing.append(args.scip)
    if completion is None:
        missing.append(args.completion)
    if not stats_records:
        missing.append(args.stats_glob)

    if missing and not args.allow_partial:
        sys.exit(f"Missing required benchmark artifacts (pass --allow-partial to override): {missing}")

    stats_agg = aggregate_stats(stats_records)
    guardrails = evaluate_guardrails(
        conformance,
        scip,
        completion,
        git_replay=git_replay,
        agent_nav=agent_nav,
        binary_sizes=binary_sizes,
    )
    pareto_top10 = build_top10_pareto(stats_agg, conformance, scip, completion)

    rsym_ver = (
        (scip or {}).get("rsym_version")
        or (completion or {}).get("rsym_version")
        or (conformance or {}).get("rsym_version")
        or (agent_nav or {}).get("rsym_version")
        or "unknown"
    )
    ra_ver = (
        (scip or {}).get("ra_version")
        or (conformance or {}).get("ra_git_rev")
        or "unknown"
    )

    measured_sections: list[str] = []
    not_measured_sections: list[str] = []
    for sec_name, present in (
        ("conformance", conformance is not None),
        ("scip_parity", scip is not None),
        ("masked_completion", completion is not None),
        ("analysis_stats", bool(stats_records)),
        ("git_replay", git_replay is not None),
        ("agent_nav", agent_nav is not None),
        ("agent_e2e", agent_e2e is not None),
        ("holdout", holdout_block is not None),
        ("appstack", appstack_block is not None),
        ("all_features", all_features_block is not None),
        ("refactor_compile_bench", isinstance(refactor_bench, dict)),
        ("broken_syntax_bench", isinstance(broken_syntax_bench, dict)),
        ("proc_macro_compare", proc_macro_compare is not None),
        ("binary_sizes", binary_sizes is not None),
    ):
        if present:
            measured_sections.append(sec_name)
        else:
            not_measured_sections.append(sec_name)

    scorecard: dict[str, Any] = {
        "schema_version": 2,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "platform": f"{platform.system().lower()}_{platform.machine().lower()}",
        "rsym_version": rsym_ver,
        "ra_version": ra_ver,
        "run_provenance": {
            "allow_partial": bool(args.allow_partial),
            "measured_in_this_run": measured_sections,
            "not_measured_in_this_run": not_measured_sections,
        },
        "sources": {
            "conformance": sanitize_output_path(args.conformance) if conformance else None,
            "scip_parity": sanitize_output_path(args.scip) if scip else None,
            "masked_completion": sanitize_output_path(args.completion) if completion else None,
            "stats": [sanitize_output_path(p) for p in stats_paths],
            "git_replay": sanitize_output_path(args.git_replay) if git_replay else None,
            "agent_nav": sanitize_output_path(args.agent_nav) if agent_nav else None,
            "agent_e2e": sanitize_output_path(args.agent_e2e) if agent_e2e else None,
            "ra_ref": sanitize_output_path(args.ra_ref) if ra_ref else None,
            "holdout_scip": sanitize_output_path(args.holdout_scip) if holdout_scip else None,
            "holdout_completion": sanitize_output_path(args.holdout_completion) if holdout_completion else None,
            "holdout_stats": [sanitize_output_path(p) for p in holdout_stats_paths],
            "appstack_scip": sanitize_output_path(args.appstack_scip) if appstack_scip else None,
            "appstack_completion": sanitize_output_path(args.appstack_completion) if appstack_completion else None,
            "appstack_stats": [sanitize_output_path(p) for p in appstack_stats_paths],
            "all_features_scip": sanitize_output_path(args.all_features_scip) if all_features_scip else None,
            "all_features_completion": sanitize_output_path(args.all_features_completion) if all_features_completion else None,
            "all_features_stats": [sanitize_output_path(p) for p in all_features_stats_paths],
            "refactor_bench": sanitize_output_path(args.refactor_bench) if refactor_bench else None,
            "broken_syntax_bench": sanitize_output_path(args.broken_syntax_bench) if broken_syntax_bench else None,
            "proc_macro_compare": sanitize_output_path(args.proc_macro_compare) if proc_macro_compare else None,
            "baseline": sanitize_output_path(args.baseline) if args.baseline else None,
        },
        "binary_sizes": binary_sizes,
        "guardrails": guardrails,
        "conformance": (
            {
                "summary": conformance.get("summary"),
                "features": conformance.get("features"),
            }
            if conformance
            else None
        ),
        "scip_parity": (
            {
                "summary": scip.get("summary"),
                "repos": [
                    {
                        "name": r["name"],
                        "tier": r["tier"],
                        "ref": r["ref"],
                        "corpus_stats": r["corpus_stats"],
                        "goto_def": {
                            k: v for k, v in r["goto_def"].items() if k != "top_failures"
                        },
                        "find_refs": {
                            k: v for k, v in r["find_refs"].items() if k != "top_failures"
                        },
                    }
                    for r in scip.get("repos", [])
                ],
            }
            if scip
            else None
        ),
        "masked_completion": (
            {
                "summary": completion.get("summary"),
                "repos": [
                    {
                        "name": r["name"],
                        "tier": r["tier"],
                        "ref": r["ref"],
                        "scan_stats": r["scan_stats"],
                        "metrics": {
                            k: v for k, v in r["metrics"].items() if k != "top_misses"
                        },
                    }
                    for r in completion.get("repos", [])
                ],
            }
            if completion
            else None
        ),
        "analysis_stats": stats_agg,
        "git_replay": (
            {k: v for k, v in git_replay.items() if k not in ("per_commit", "checkpoints")}
            if git_replay
            else None
        ),
        "agent_nav": (
            {
                "config": agent_nav.get("config"),
                "rg_version": agent_nav.get("rg_version"),
                "summary": agent_nav.get("summary"),
                "by_workflow": agent_nav.get("by_workflow"),
                "by_repo": agent_nav.get("by_repo"),
            }
            if agent_nav
            else None
        ),
        "agent_e2e": agent_e2e,
        "ra_reference": ra_ref,
        "holdout": holdout_block,
        "appstack": appstack_block,
        "all_features": all_features_block,
        "refactor_compile_bench": (
            {
                "aggregate": refactor_bench.get("aggregate"),
                "repos": [
                    {
                        "repo": r["repo"],
                        "warm_cargo_check_ms": r.get("warm_cargo_check_ms"),
                        "phys_mb": r.get("phys_mb"),
                        "rss_mb": r.get("rss_mb"),
                        "rename": {k: v for k, v in r["rename"].items() if k != "cases"},
                        "adversarial_refusal": {k: v for k, v in r["adversarial_refusal"].items() if k != "cases"},
                        "code_actions": {
                            an: {k: v for k, v in av.items() if k != "cases"}
                            for an, av in (r.get("code_actions") or {}).items()
                        },
                    }
                    for r in refactor_bench.get("repos", [])
                ],
            }
            if isinstance(refactor_bench, dict)
            else None
        ),
        "broken_syntax_bench": (
            {
                "aggregate": broken_syntax_bench.get("aggregate"),
                "repos": [
                    {k: v for k, v in r.items() if k != "scenarios"}
                    for r in broken_syntax_bench.get("repos", [])
                ],
            }
            if isinstance(broken_syntax_bench, dict)
            else None
        ),
        "proc_macro_compare": proc_macro_compare,
        "pareto_top10": pareto_top10,
    }
    if baseline is not None:
        scorecard["deltas"] = compute_deltas(scorecard, baseline, args.baseline)

    scorecard = sanitize_output_tree(scorecard)

    os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
    with open(args.json_out, "w", encoding="utf-8") as f:
        json.dump(scorecard, f, indent=2)

    md_text = render_markdown(scorecard, baseline=baseline, title=args.title)
    os.makedirs(os.path.dirname(os.path.abspath(args.md_out)), exist_ok=True)
    with open(args.md_out, "w", encoding="utf-8") as f:
        f.write(md_text)

    pages_target = args.pages_dir
    if pages_target is None and not args.no_pages:
        if os.path.abspath(args.md_out) == os.path.abspath(DEFAULT_SCORECARD_MD):
            pages_target = DEFAULT_PAGES_DIR

    pages_msg = ""
    if pages_target and not args.no_pages:
        h_path, i_path = write_pages_bundle(
            pages_target,
            scorecard,
            history_specs=args.history,
            current_label=args.current_label,
            merge_existing_history_path=args.merge_existing_history,
        )
        pages_msg = f" + Pages ({h_path}, {i_path})"

    print(f"Wrote {args.json_out} and {args.md_out}{pages_msg}")
    base_guards = {g["id"]: g for g in ((baseline or {}).get("guardrails") or []) if isinstance(g, dict) and "id" in g}
    for g in guardrails:
        if baseline is not None and g["id"] in base_guards:
            bs = base_guards[g["id"]]["status"]
            print(f"  [{bs:4s} -> {g['status']:4s}] {g['name']}: {g['measured']} (target {g['threshold']})")
        else:
            print(f"  [{g['status']:4s}] {g['name']}: {g['measured']} (target {g['threshold']})")

    if args.strict_guardrails:
        failed_guardrails = [g for g in guardrails if g.get("status") == "FAIL"]
        if failed_guardrails:
            print(
                f"ERROR: --strict-guardrails failed ({len(failed_guardrails)} failing guardrail(s)): "
                + ", ".join(g["id"] for g in failed_guardrails),
                file=sys.stderr,
            )
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
