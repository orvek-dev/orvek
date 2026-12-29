#!/usr/bin/env python3
"""
SCIP-Grounded AI Coding Agent Navigation Benchmark:
  `rsym --format agent` vs fair `rg` (ripgrep) text-search baseline.

Deterministically curates 30 real coding-agent tasks (6 per repo across 5 corpora:
`rsym`, `ripgrep-14.1.1`, `serde-1.0.228`, `clap-4.5.60`, `tokio-1.54.2`) derived
strictly from cached `rust-analyzer scip` ground truth, covering 4 core workflows:
  1. `def_lookup`    (2/repo = 10): cross-file symbol definition + signature lookup
  2. `refs_impact`   (2/repo = 10): workspace-wide semantic reference impact analysis
  3. `trait_impls`   (1/repo =  5): trait implementor discovery (`impls --for-trait --blanket`)
  4. `callers_trace` (1/repo =  5): 1-hop incoming caller tracing (`calls in`)

Fairness & anti-strawman principles for `rg`:
  - Always passes `-n --no-heading --color=never --type rust` plus exclusions matching
    rsym's indexed target scope (`!target/**`, `!examples/**`, `!benches/**`, `!**/build.rs`).
  - Uses strong, workflow-tailored Rust regexes (item-definition regex for `def_lookup`,
    `-w` for `refs_impact`, multiline `-U` angle-bracket-aware `impl...Trait...for` regex
    for `trait_impls`, and turbofish-aware `name(?:::<...>)?(` regex for `callers_trace`).
  - Excludes the query symbol's own definition line from `rg` hits on `refs_impact` and
    `callers_trace` so `rg` is never penalized for matching the declaration itself.

Measures apples-to-apples for BOTH `rsym --format agent` (default `--max-bytes 4096`) and `rg`:
  - Micro & Macro Precision, Recall, F1 against SCIP ground truth
  - Raw payload bytes & estimated LLM tokens (`ceil(bytes / 4)`) + Token Reduction %
  - Signal-to-Noise Ratio (true semantic hits per 1K tokens)
  - Cold process spawn wall-clock latency (P50 / P95 / mean ms)
  - Agent Contract Honesty (100% valid single-line JSON, <= max-bytes, honesty fields)

Usage:
  python3 bench/agent_nav_bench.py --bin-dir target/release
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BENCH_DIR = str(Path(__file__).resolve().parent)
REPO_ROOT = str(Path(__file__).resolve().parent.parent)
sys.path.insert(0, BENCH_DIR)

from parity_vs_ra import percentile  # noqa: E402
from scip_parity import (  # noqa: E402
    DEFAULT_RA_BIN,
    DEFAULT_REPOS,
    DEFAULT_SCIP_CACHE,
    DEFAULT_WORLDS_DIR,
    RepoGroundTruth,
    ResolvedOcc,
    SCIP_KIND_NAMES,
    _build_trait_impl_lookup,
    _trait_impl_defs_for_symbol,
    build_ground_truth,
    ensure_rsym_world,
    ensure_scip_index,
    infer_symbol_kind_from_scip,
    is_non_indexed_target_relpath,
    make_repo_rng,
    sanitize_json_payload,
    sanitize_output_path,
    toolchain_env,
)

DEFAULT_RSYM_BIN = os.path.join(REPO_ROOT, "target", "release", "rsym")
DEFAULT_OUT_PATH = os.path.join(REPO_ROOT, "bench", "results", "agent_nav_bench.json")
DEFAULT_MAX_BYTES = 4096

RG_COMMON_FLAGS = [
    "-n",
    "--no-heading",
    "--color=never",
    "--type",
    "rust",
    "--glob",
    "!target/**",
    "--glob",
    "!examples/**",
    "--glob",
    "!benches/**",
    "--glob",
    "!fuzz/**",
    "--glob",
    "!**/build.rs",
]

DEF_ITEM_KINDS = frozenset(
    {"Function", "Method", "StaticMethod", "TraitMethod", "Struct", "Enum", "Trait", "TypeAlias", "Constant", "StaticVariable"}
)
FN_KINDS = frozenset({"Function", "Method", "StaticMethod", "TraitMethod"})
TYPE_KINDS = frozenset({"Struct", "Enum", "Trait", "TypeAlias"})


@dataclass
class AgentTask:
    task_id: str
    repo_name: str
    repo_tier: str
    repo_path: str
    workflow: str  # def_lookup | refs_impact | trait_impls | callers_trace
    symbol: str
    symbol_kind: str
    token_name: str
    query_rel_path: str
    query_realpath: str
    query_line_0: int
    query_byte_col_0: int
    gt_sites: set[tuple[str, int]]  # canonical (realpath, line_0)
    def_site_to_exclude: tuple[str, int] | None = None
    gt_enclosing_range: tuple[int, int] = (-1, -1)
    impl_mode: str = "for_trait"  # "for_trait" or "for_type" (when repo has no workspace traits)


# ---------------------------------------------------------------------------
# SCIP Ground-Truth Helpers for Trait Impls & Direct Call Sites
# ---------------------------------------------------------------------------


def _strip_leading_generics(s: str) -> str:
    s = s.lstrip()
    if not s.startswith("<"):
        return s
    depth = 0
    for i, ch in enumerate(s):
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth -= 1
            if depth == 0:
                return s[i + 1 :]
    return s


def extract_scip_trait_impl_sites(gt: RepoGroundTruth, trait_sym: str) -> set[tuple[str, int]]:
    """Extract canonical `(realpath, impl_line_0)` of every indexed workspace `impl ... Trait for ...`."""
    sites: set[tuple[str, int]] = set()
    for r in gt.refs_by_symbol.get(trait_sym, []):
        if is_non_indexed_target_relpath(r.rel_path):
            continue
        lines = gt.line_table.get_lines(r.realpath)
        lo = max(0, r.line_0 - 4)
        win_before = "\n".join(lines[i].decode("utf-8", errors="replace") for i in range(lo, r.line_0))
        cur_line = lines[r.line_0].decode("utf-8", errors="replace")
        before_tok = (win_before + "\n" + cur_line[: r.byte_col_0]) if lo < r.line_0 else cur_line[: r.byte_col_0]
        after_lines = [cur_line[r.byte_end_col_0 :]]
        for j in range(r.line_0 + 1, min(len(lines), r.line_0 + 4)):
            after_lines.append(lines[j].decode("utf-8", errors="replace"))
        after_tok = "\n".join(after_lines)

        m_impls = list(re.finditer(r"\bimpl\b", before_tok))
        if not m_impls:
            continue
        m_impl = m_impls[-1]
        between = re.sub(r"//[^\n]*", "", before_tok[m_impl.end() :])
        between_after_gen = _strip_leading_generics(between)
        if not re.fullmatch(
            r"[\s!]*(?:const\s+)?(?:(?:[A-Za-z_][A-Za-z0-9_]*|crate|self|super)\s*::\s*)*",
            between_after_gen,
        ):
            continue
        rest = _strip_leading_generics(re.sub(r"//[^\n]*", "", after_tok)).lstrip()
        if not re.match(r"^for\b", rest):
            continue
        impl_line_0 = lo + before_tok[: m_impl.start()].count("\n")
        sites.add((r.realpath, impl_line_0))
    return sites


def extract_scip_type_impl_sites(gt: RepoGroundTruth, type_sym: str) -> set[tuple[str, int]]:
    """Extract canonical `(realpath, impl_line_0)` of every indexed workspace `impl [Trait for] Type`."""
    sites: set[tuple[str, int]] = set()
    for r in gt.refs_by_symbol.get(type_sym, []):
        if is_non_indexed_target_relpath(r.rel_path):
            continue
        lines = gt.line_table.get_lines(r.realpath)
        lo = max(0, r.line_0 - 3)
        win_before = "\n".join(lines[i].decode("utf-8", errors="replace") for i in range(lo, r.line_0))
        cur_line = lines[r.line_0].decode("utf-8", errors="replace")
        before_tok = (win_before + "\n" + cur_line[: r.byte_col_0]) if lo < r.line_0 else cur_line[: r.byte_col_0]
        after_tok = cur_line[r.byte_end_col_0 :] + (
            "\n" + lines[r.line_0 + 1].decode("utf-8", errors="replace") if r.line_0 + 1 < len(lines) else ""
        )
        m_impls = list(re.finditer(r"\bimpl\b", before_tok))
        if not m_impls:
            continue
        m_impl = m_impls[-1]
        between = re.sub(r"//[^\n]*", "", before_tok[m_impl.end() :])
        if any(ch in between for ch in ";{}"):
            continue
        between_ag = _strip_leading_generics(between).strip()
        is_inherent = bool(
            re.fullmatch(r"(?:(?:[A-Za-z_][A-Za-z0-9_]*|crate|self|super)\s*::\s*)*", between_ag)
        )
        is_for_self = bool(
            re.search(
                r"\bfor\s+(?:&\s*(?:'[A-Za-z_][A-Za-z0-9_]*\s+)?(?:mut\s+)?)?"
                r"(?:(?:[A-Za-z_][A-Za-z0-9_]*|crate|self|super)\s*::\s*)*$",
                between_ag,
            )
        )
        if not (is_inherent or is_for_self):
            continue
        rest = _strip_leading_generics(re.sub(r"//[^\n]*", "", after_tok)).lstrip()
        if re.match(r"^for\b", rest):
            continue
        impl_line_0 = lo + before_tok[: m_impl.start()].count("\n")
        sites.add((r.realpath, impl_line_0))
    return sites


def extract_scip_direct_call_sites(
    gt: RepoGroundTruth,
    fn_sym: str,
    def_occ: ResolvedOcc,
) -> set[tuple[str, int]]:
    """Extract canonical `(realpath, line_0)` of direct call sites `fn_name(...)` / `fn_name::<...>(...)`."""
    sites: set[tuple[str, int]] = set()
    def_exact = (def_occ.realpath, def_occ.line_0, def_occ.byte_col_0)
    for r in gt.refs_by_symbol.get(fn_sym, []):
        if is_non_indexed_target_relpath(r.rel_path):
            continue
        if (r.realpath, r.line_0, r.byte_col_0) == def_exact:
            continue
        lines = gt.line_table.get_lines(r.realpath)
        cur_line = lines[r.line_0].decode("utf-8", errors="replace")
        after = cur_line[r.byte_end_col_0 :]
        if r.line_0 + 1 < len(lines):
            after += "\n" + lines[r.line_0 + 1].decode("utf-8", errors="replace")
        rest = after.lstrip()
        if rest.startswith("::"):
            rest = _strip_leading_generics(rest[2:].lstrip()).lstrip()
        if rest.startswith("("):
            # Exclude `fn foo(` declarations inside trait impls or nested fns
            before = cur_line[: r.byte_col_0].rstrip()
            if re.search(r"\bfn$", before):
                continue
            sites.add((r.realpath, r.line_0))
    return sites


# ---------------------------------------------------------------------------
# Deterministic Task Curation (6 tasks/repo x 5 repos = 30 tasks)
# ---------------------------------------------------------------------------


def curate_repo_tasks(
    gt: RepoGroundTruth,
    tier: str,
    seed: int,
) -> list[AgentTask]:
    rng = make_repo_rng(seed, gt.repo_name, "agent_nav_bench")
    impl_lookup, unique_trait_names = _build_trait_impl_lookup(gt)
    tasks: list[AgentTask] = []

    # --- 1. def_lookup (2 per repo: 1 fn/method + 1 type/trait, cross-file) ---
    def_fn_cands: list[tuple[ResolvedOcc, ResolvedOcc, str]] = []
    def_ty_cands: list[tuple[ResolvedOcc, ResolvedOcc, str]] = []

    for sym in sorted(gt.defs_by_symbol.keys()):
        defs = [d for d in gt.defs_by_symbol[sym] if not is_non_indexed_target_relpath(d.rel_path)]
        if len(defs) != 1:
            continue
        d = defs[0]
        if len(d.token_text) < 3:
            continue
        kind = infer_symbol_kind_from_scip(sym, gt.sym_info.get(sym))
        if kind not in DEF_ITEM_KINDS:
            continue
        # Verify the definition line actually matches Rust item declaration syntax (fair for `rg`)
        def_line = gt.line_table.decode_line(d.realpath, d.line_0)
        if not re.search(
            r"\b(?:fn|struct|enum|trait|type|const|static|mod)\s+" + re.escape(d.token_text) + r"\b",
            def_line,
        ):
            continue
        cross_refs = [
            r
            for r in gt.refs_by_symbol.get(sym, [])
            if not is_non_indexed_target_relpath(r.rel_path)
            and r.realpath != d.realpath
            and r.token_text == d.token_text
        ]
        if not cross_refs:
            continue
        cross_refs.sort(key=lambda r: (r.rel_path, r.line_0, r.byte_col_0))
        picked_ref = cross_refs[rng.randrange(len(cross_refs))]
        if kind in FN_KINDS:
            def_fn_cands.append((picked_ref, d, kind))
        elif kind in TYPE_KINDS:
            def_ty_cands.append((picked_ref, d, kind))

    rng.shuffle(def_fn_cands)
    rng.shuffle(def_ty_cands)
    chosen_defs: list[tuple[ResolvedOcc, ResolvedOcc, str]] = []
    if def_fn_cands:
        chosen_defs.append(def_fn_cands[0])
    if def_ty_cands:
        chosen_defs.append(def_ty_cands[0])
    for idx, (ref_occ, def_occ, kind) in enumerate(chosen_defs, 1):
        tasks.append(
            AgentTask(
                task_id=f"{gt.repo_name}:def_{idx}:{def_occ.token_text}",
                repo_name=gt.repo_name,
                repo_tier=tier,
                repo_path=gt.repo_path,
                workflow="def_lookup",
                symbol=def_occ.symbol,
                symbol_kind=kind,
                token_name=def_occ.token_text,
                query_rel_path=ref_occ.rel_path,
                query_realpath=ref_occ.realpath,
                query_line_0=ref_occ.line_0,
                query_byte_col_0=ref_occ.byte_col_0,
                gt_sites={(def_occ.realpath, def_occ.line_0)},
                gt_enclosing_range=(def_occ.encl_start_line, def_occ.encl_end_line),
            )
        )

    # --- 2. refs_impact (2 per repo: 1 type/trait + 1 fn/method/field, 4..35 workspace refs) ---
    refs_ty_cands: list[tuple[str, ResolvedOcc, set[tuple[str, int]], str]] = []
    refs_val_cands: list[tuple[str, ResolvedOcc, set[tuple[str, int]], str]] = []

    for sym in sorted(gt.defs_by_symbol.keys()):
        defs = [d for d in gt.defs_by_symbol[sym] if not is_non_indexed_target_relpath(d.rel_path)]
        if len(defs) != 1:
            continue
        d = defs[0]
        if len(d.token_text) < 3:
            continue
        kind = infer_symbol_kind_from_scip(sym, gt.sym_info.get(sym))
        if kind not in (DEF_ITEM_KINDS | {"Field", "EnumMember"}):
            continue
        def_exact = (d.realpath, d.line_0, d.byte_col_0)
        gt_sites: set[tuple[str, int]] = set()
        for r in gt.refs_by_symbol.get(sym, []):
            if is_non_indexed_target_relpath(r.rel_path):
                continue
            if (r.realpath, r.line_0, r.byte_col_0) == def_exact:
                continue
            gt_sites.add((r.realpath, r.line_0))
        # Include verified SCIP trait impl defs for trait members (same as scip_parity.py)
        ti = _trait_impl_defs_for_symbol(sym, gt, impl_lookup, unique_trait_names)
        for rp, l0 in ti:
            if not is_non_indexed_target_relpath(os.path.relpath(rp, gt.repo_path)):
                gt_sites.add((rp, l0))
        gt_sites.discard((d.realpath, d.line_0))
        if not (4 <= len(gt_sites) <= 35):
            continue
        if kind in TYPE_KINDS:
            refs_ty_cands.append((sym, d, gt_sites, kind))
        else:
            refs_val_cands.append((sym, d, gt_sites, kind))

    rng.shuffle(refs_ty_cands)
    rng.shuffle(refs_val_cands)
    chosen_refs = []
    if refs_ty_cands:
        chosen_refs.append(refs_ty_cands[0])
    if refs_val_cands:
        chosen_refs.append(refs_val_cands[0])
    for idx, (sym, d, gt_sites, kind) in enumerate(chosen_refs, 1):
        tasks.append(
            AgentTask(
                task_id=f"{gt.repo_name}:refs_{idx}:{d.token_text}",
                repo_name=gt.repo_name,
                repo_tier=tier,
                repo_path=gt.repo_path,
                workflow="refs_impact",
                symbol=sym,
                symbol_kind=kind,
                token_name=d.token_text,
                query_rel_path=d.rel_path,
                query_realpath=d.realpath,
                query_line_0=d.line_0,
                query_byte_col_0=d.byte_col_0,
                gt_sites=gt_sites,
                def_site_to_exclude=(d.realpath, d.line_0),
            )
        )

    # --- 3. trait_impls (1 per repo: workspace Trait with 2..30 workspace impls) ---
    trait_cands: list[tuple[str, ResolvedOcc, set[tuple[str, int]]]] = []
    for sym in sorted(gt.defs_by_symbol.keys()):
        info = gt.sym_info.get(sym)
        if not info or SCIP_KIND_NAMES.get(info.kind) != "Trait":
            continue
        defs = [d for d in gt.defs_by_symbol[sym] if not is_non_indexed_target_relpath(d.rel_path)]
        if len(defs) != 1:
            continue
        d = defs[0]
        if len(d.token_text) < 3:
            continue
        impl_sites = extract_scip_trait_impl_sites(gt, sym)
        if 2 <= len(impl_sites) <= 30:
            trait_cands.append((sym, d, impl_sites))

    rng.shuffle(trait_cands)
    if trait_cands:
        sym, d, impl_sites = trait_cands[0]
        tasks.append(
            AgentTask(
                task_id=f"{gt.repo_name}:impls_1:{d.token_text}",
                repo_name=gt.repo_name,
                repo_tier=tier,
                repo_path=gt.repo_path,
                workflow="trait_impls",
                symbol=sym,
                symbol_kind="Trait",
                token_name=d.token_text,
                query_rel_path=d.rel_path,
                query_realpath=d.realpath,
                query_line_0=d.line_0,
                query_byte_col_0=d.byte_col_0,
                gt_sites=impl_sites,
                impl_mode="for_trait",
            )
        )
    else:
        # Fallback when a workspace defines 0 production traits (e.g. `rsym`):
        # discover all inherent + trait impl blocks for a core workspace Struct/Enum via `impls --for-type`.
        type_cands: list[tuple[str, ResolvedOcc, set[tuple[str, int]], str]] = []
        for sym in sorted(gt.defs_by_symbol.keys()):
            defs = [d for d in gt.defs_by_symbol[sym] if not is_non_indexed_target_relpath(d.rel_path)]
            if len(defs) != 1:
                continue
            d = defs[0]
            kind = infer_symbol_kind_from_scip(sym, gt.sym_info.get(sym))
            if kind not in ("Struct", "Enum") or len(d.token_text) < 3:
                continue
            impl_sites = extract_scip_type_impl_sites(gt, sym)
            if 3 <= len(impl_sites) <= 20:
                type_cands.append((sym, d, impl_sites, kind))
        rng.shuffle(type_cands)
        if type_cands:
            sym, d, impl_sites, kind = type_cands[0]
            tasks.append(
                AgentTask(
                    task_id=f"{gt.repo_name}:impls_1:{d.token_text}",
                    repo_name=gt.repo_name,
                    repo_tier=tier,
                    repo_path=gt.repo_path,
                    workflow="trait_impls",
                    symbol=sym,
                    symbol_kind=kind,
                    token_name=d.token_text,
                    query_rel_path=d.rel_path,
                    query_realpath=d.realpath,
                    query_line_0=d.line_0,
                    query_byte_col_0=d.byte_col_0,
                    gt_sites=impl_sites,
                    impl_mode="for_type",
                )
            )

    # --- 4. callers_trace (1 per repo: workspace Function/Method with 2..25 direct call sites) ---
    caller_cands: list[tuple[str, ResolvedOcc, set[tuple[str, int]], str]] = []
    for sym in sorted(gt.defs_by_symbol.keys()):
        defs = [d for d in gt.defs_by_symbol[sym] if not is_non_indexed_target_relpath(d.rel_path)]
        if len(defs) != 1:
            continue
        d = defs[0]
        if len(d.token_text) < 3:
            continue
        kind = infer_symbol_kind_from_scip(sym, gt.sym_info.get(sym))
        if kind not in FN_KINDS:
            continue
        call_sites = extract_scip_direct_call_sites(gt, sym, d)
        if 2 <= len(call_sites) <= 25:
            caller_cands.append((sym, d, call_sites, kind))

    rng.shuffle(caller_cands)
    if caller_cands:
        sym, d, call_sites, kind = caller_cands[0]
        tasks.append(
            AgentTask(
                task_id=f"{gt.repo_name}:calls_1:{d.token_text}",
                repo_name=gt.repo_name,
                repo_tier=tier,
                repo_path=gt.repo_path,
                workflow="callers_trace",
                symbol=sym,
                symbol_kind=kind,
                token_name=d.token_text,
                query_rel_path=d.rel_path,
                query_realpath=d.realpath,
                query_line_0=d.line_0,
                query_byte_col_0=d.byte_col_0,
                gt_sites=call_sites,
                def_site_to_exclude=(d.realpath, d.line_0),
            )
        )

    return tasks


# ---------------------------------------------------------------------------
# Command Execution & Output Parsing (`rsym --format agent` vs `rg`)
# ---------------------------------------------------------------------------


def est_tokens(byte_len: int) -> int:
    return math.ceil(byte_len / 4.0) if byte_len > 0 else 0


def run_rsym_agent_task(
    task: AgentTask,
    world_path: str,
    rsym_bin: str,
    max_bytes: int,
) -> dict[str, Any]:
    target = f"{task.query_realpath}:{task.query_line_0 + 1}:{task.query_byte_col_0 + 1}"
    base = [
        rsym_bin,
        "--format",
        "agent",
        "--fresh",
        "allow",
        "--max-bytes",
        str(max_bytes),
        "--world",
        world_path,
    ]
    if task.workflow == "def_lookup":
        cmd = base + ["def", target]
    elif task.workflow == "refs_impact":
        cmd = base + ["refs", "--limit", "100", target]
    elif task.workflow == "trait_impls":
        flag = "--for-trait" if task.impl_mode == "for_trait" else "--for-type"
        cmd = base + ["impls", flag, "--blanket", "--limit", "100", target]
    elif task.workflow == "callers_trace":
        cmd = base + ["calls", "in", "--limit", "100", target]
    else:
        raise ValueError(f"Unknown workflow {task.workflow}")

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=toolchain_env(), capture_output=True)
    wall_ms = (time.perf_counter() - t0) * 1000.0

    raw_bytes = proc.stdout
    raw_stripped = raw_bytes.strip()
    payload_bytes = len(raw_stripped)
    tokens = est_tokens(payload_bytes)
    lines = [ln for ln in raw_bytes.decode("utf-8", errors="replace").splitlines() if ln.strip()]

    valid_single_line = len(lines) == 1
    parsed: dict[str, Any] | None = None
    if valid_single_line:
        try:
            obj = json.loads(lines[0])
            if isinstance(obj, dict):
                parsed = obj
            else:
                valid_single_line = False
        except json.JSONDecodeError:
            valid_single_line = False

    within_budget = payload_bytes <= max_bytes if max_bytes > 0 else True
    honesty_fields_ok = False
    truncated = False
    incomplete: list[str] = []
    resolution = ""
    confidence = None

    if parsed is not None:
        has_core = (
            parsed.get("v") == 1
            and isinstance(parsed.get("fresh"), bool)
            and isinstance(parsed.get("truncated"), bool)
            and isinstance(parsed.get("incomplete"), list)
            and isinstance(parsed.get("resolution"), str)
        )
        is_error_envelope = (
            parsed.get("v") == 1
            and isinstance(parsed.get("error"), str)
            and isinstance(parsed.get("exit_code"), int)
        )
        # `refs`, `impls`, `calls in` also emit `confidence` when resolved
        needs_conf = task.workflow in ("refs_impact", "trait_impls", "callers_trace") and parsed.get("resolution") == "unique"
        has_conf = (not needs_conf) or isinstance(parsed.get("confidence"), str)
        honesty_fields_ok = (has_core and has_conf) or is_error_envelope
        truncated = bool(parsed.get("truncated", False))
        incomplete = list(parsed.get("incomplete") or [])
        resolution = str(parsed.get("resolution") or ("error" if is_error_envelope else ""))
        confidence = parsed.get("confidence")

    repo_real = os.path.realpath(task.repo_path)
    pred_sites: set[tuple[str, int]] = set()
    if parsed is not None:
        if task.workflow == "def_lookup":
            tgt = parsed.get("target")
            if isinstance(tgt, dict) and tgt.get("file") and tgt.get("line"):
                f_abs = tgt["file"] if os.path.isabs(tgt["file"]) else os.path.join(task.repo_path, tgt["file"])
                pred_sites.add((os.path.realpath(f_abs), int(tgt["line"]) - 1))
        elif task.workflow == "refs_impact":
            for fg in parsed.get("files") or []:
                if not isinstance(fg, list) or len(fg) != 2:
                    continue
                rf, entries = fg
                f_abs = rf if os.path.isabs(rf) else os.path.join(task.repo_path, rf)
                rp = os.path.realpath(f_abs)
                for ent in entries or []:
                    if isinstance(ent, list) and len(ent) >= 1:
                        pred_sites.add((rp, int(ent[0]) - 1))
        elif task.workflow == "trait_impls":
            # Filter to workspace files for apples-to-apples comparison against SCIP & `rg`
            # (full stdout bytes/tokens including external-crate impls remain counted honestly!).
            for it in parsed.get("items") or []:
                if isinstance(it, dict) and it.get("file") and it.get("line"):
                    f_abs = it["file"] if os.path.isabs(it["file"]) else os.path.join(task.repo_path, it["file"])
                    rp = os.path.realpath(f_abs)
                    if rp == repo_real or rp.startswith(repo_real + os.sep):
                        pred_sites.add((rp, int(it["line"]) - 1))
        elif task.workflow == "callers_trace":
            for it in parsed.get("items") or []:
                if not isinstance(it, dict):
                    continue
                for site in it.get("sites") or []:
                    if isinstance(site, list) and len(site) >= 2:
                        sf = site[0]
                        f_abs = sf if os.path.isabs(sf) else os.path.join(task.repo_path, sf)
                        pred_sites.add((os.path.realpath(f_abs), int(site[1]) - 1))

    if task.def_site_to_exclude:
        pred_sites.discard(task.def_site_to_exclude)

    return {
        "cmd": " ".join(cmd),
        "exit_code": proc.returncode,
        "wall_ms": round(wall_ms, 3),
        "payload_bytes": payload_bytes,
        "est_tokens": tokens,
        "pred_sites": pred_sites,
        "contract": {
            "valid_single_line_json": valid_single_line,
            "within_max_bytes": within_budget,
            "honesty_fields_present": honesty_fields_ok,
            "all_ok": valid_single_line and within_budget and honesty_fields_ok,
            "resolution": resolution,
            "confidence": confidence,
            "truncated": truncated,
            "incomplete": incomplete,
        },
    }


def run_rg_baseline_task(task: AgentTask, rg_bin: str) -> dict[str, Any]:
    name_esc = re.escape(task.token_name)
    if task.workflow == "def_lookup":
        pattern = (
            r"\b(?:pub(?:\([^)]*\))?\s+)?(?:(?:async|unsafe|const)\s+)*"
            r"(?:fn|struct|enum|trait|type|const|static|mod)\s+" + name_esc + r"\b"
        )
        cmd = [rg_bin] + RG_COMMON_FLAGS + ["-e", pattern]
    elif task.workflow == "refs_impact":
        cmd = [rg_bin] + RG_COMMON_FLAGS + ["-w", "--", task.token_name]
    elif task.workflow == "trait_impls":
        if task.impl_mode == "for_trait":
            pattern = (
                r"\bimpl\b(?:<[^>{};]*>)?\s*(?:!\s*)?"
                r"(?:(?:[A-Za-z_][A-Za-z0-9_]*|crate|self|super)::\s*)*"
                r"\b" + name_esc + r"\b(?:<[^>{};]*>)?\s+for\b"
            )
        else:
            pattern = (
                r"\bimpl\b(?:<[^>{};]*>)?\s*"
                r"(?:[^;{]*\bfor\s+(?:&\s*(?:'[A-Za-z_][A-Za-z0-9_]*\s+)?(?:mut\s+)?)?)?"
                r"(?:(?:[A-Za-z_][A-Za-z0-9_]*|crate|self|super)::\s*)*"
                r"\b" + name_esc + r"\b"
            )
        cmd = [rg_bin] + RG_COMMON_FLAGS + ["-U", "-e", pattern]
    elif task.workflow == "callers_trace":
        pattern = r"\b" + name_esc + r"\s*(?:::\s*<[^>\n]*>\s*)?\("
        cmd = [rg_bin] + RG_COMMON_FLAGS + ["-e", pattern]
    else:
        raise ValueError(f"Unknown workflow {task.workflow}")

    # Run `rg` with cwd=repo_path and stdin=DEVNULL so it searches cwd reliably even under
    # piped stdin (CI/subshells) and emits compact workspace-relative paths without `./`.
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=task.repo_path, stdin=subprocess.DEVNULL, capture_output=True)
    wall_ms = (time.perf_counter() - t0) * 1000.0

    raw_bytes = proc.stdout
    payload_bytes = len(raw_bytes)
    tokens = est_tokens(payload_bytes)

    pred_sites: set[tuple[str, int]] = set()
    # Parse `rel_path:line:text` (for `-U` multiline matches, only record the starting line of each match).
    last_file_line: tuple[str, int] | None = None
    for raw_line in raw_bytes.decode("utf-8", errors="replace").splitlines():
        m = re.match(r"^([^:]+):(\d+):(.*)$", raw_line)
        if not m:
            continue
        fp, ln_s, txt = m.group(1), m.group(2), m.group(3)
        fp_abs = fp if os.path.isabs(fp) else os.path.join(task.repo_path, fp)
        rp = os.path.realpath(fp_abs)
        l0 = int(ln_s) - 1
        if task.workflow == "trait_impls":
            # In `rg -U`, a multiline match prints every line of the match as `file:line:...`.
            # Only emit the starting line containing `\bimpl\b` so multiline matches aren't counted
            # as extra false positives on continuation lines!
            if not re.search(r"\bimpl\b", txt):
                continue
        if (rp, l0) == last_file_line:
            continue
        last_file_line = (rp, l0)
        pred_sites.add((rp, l0))

    if task.def_site_to_exclude:
        pred_sites.discard(task.def_site_to_exclude)

    return {
        "cmd": " ".join(cmd),
        "exit_code": proc.returncode,
        "wall_ms": round(wall_ms, 3),
        "payload_bytes": payload_bytes,
        "est_tokens": tokens,
        "pred_sites": pred_sites,
    }


def score_prediction(
    workflow: str,
    pred_sites: set[tuple[str, int]],
    gt_sites: set[tuple[str, int]],
    encl_range: tuple[int, int] = (-1, -1),
) -> tuple[int, int, int, float, float, float]:
    """
    Compute `(tp, fp, fn, precision, recall, f1)`.
    For `def_lookup` and `trait_impls`, allow a hit within +/-2 lines (or enclosing header)
    in the exact same file symmetrically for BOTH `rsym` and `rg` (e.g., attribute/impl header line).
    """
    matched_gt: set[tuple[str, int]] = set()
    matched_pred: set[tuple[str, int]] = set()

    if workflow in ("def_lookup", "trait_impls"):
        tol = 2
        for prp, pl0 in pred_sites:
            for grp, gl0 in gt_sites:
                if prp != grp:
                    continue
                if pl0 == gl0 or abs(pl0 - gl0) <= tol or (encl_range[0] >= 0 and encl_range[0] <= pl0 <= encl_range[1]):
                    if (grp, gl0) not in matched_gt:
                        matched_gt.add((grp, gl0))
                        matched_pred.add((prp, pl0))
                        break
        tp = len(matched_gt)
        fp = len(pred_sites) - len(matched_pred)
        fn = len(gt_sites) - len(matched_gt)
    else:
        tp = len(pred_sites & gt_sites)
        fp = len(pred_sites - gt_sites)
        fn = len(gt_sites - pred_sites)

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return tp, fp, fn, round(prec, 6), round(rec, 6), round(f1, 6)


def summarize_tool(records: list[dict[str, Any]], key: str) -> dict[str, Any]:
    tp = sum(r[key]["tp"] for r in records)
    fp = sum(r[key]["fp"] for r in records)
    fn = sum(r[key]["fn"] for r in records)
    p = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * p * rec / (p + rec)) if (p + rec) else 0.0
    n = len(records)
    macro_p = sum(r[key]["precision"] for r in records) / n if n else 0.0
    macro_r = sum(r[key]["recall"] for r in records) / n if n else 0.0
    macro_f1 = sum(r[key]["f1"] for r in records) / n if n else 0.0
    tot_bytes = sum(r[key]["payload_bytes"] for r in records)
    tot_tokens = sum(r[key]["est_tokens"] for r in records)
    snr = (tp / (tot_tokens / 1000.0)) if tot_tokens > 0 else 0.0
    lats = [r[key]["wall_ms"] for r in records]
    return {
        "tasks": n,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "micro_precision": round(p, 6),
        "micro_recall": round(rec, 6),
        "micro_f1": round(f1, 6),
        "macro_precision": round(macro_p, 6),
        "macro_recall": round(macro_r, 6),
        "macro_f1": round(macro_f1, 6),
        "total_bytes": tot_bytes,
        "total_tokens": tot_tokens,
        "mean_tokens_per_task": round(tot_tokens / n, 1) if n else 0.0,
        "signal_to_noise_tp_per_1k_tok": round(snr, 2),
        "latency_ms": {
            "p50": percentile(lats, 50),
            "p95": percentile(lats, 95),
            "mean": round(sum(lats) / n, 3) if n else 0.0,
            "max": round(max(lats), 3) if n else 0.0,
        },
    }


def summarize_group(records: list[dict[str, Any]]) -> dict[str, Any]:
    rsym_sum = summarize_tool(records, "rsym")
    rg = summarize_tool(records, "rg")
    tok_red = (1.0 - (rsym_sum["total_tokens"] / rg["total_tokens"])) if rg["total_tokens"] > 0 else 0.0
    task_reds = sorted(
        (1.0 - (r["rsym"]["est_tokens"] / r["rg"]["est_tokens"]))
        for r in records
        if r["rg"]["est_tokens"] > 0
    )
    med_red = task_reds[len(task_reds) // 2] if task_reds else 0.0
    snr_ratio = (
        round(rsym_sum["signal_to_noise_tp_per_1k_tok"] / rg["signal_to_noise_tp_per_1k_tok"], 2)
        if rg["signal_to_noise_tp_per_1k_tok"] > 0
        else 0.0
    )
    contract_ok = sum(1 for r in records if r["rsym"]["contract"]["all_ok"])
    trunc_cnt = sum(1 for r in records if r["rsym"]["contract"]["truncated"])
    inc_cnt = sum(1 for r in records if r["rsym"]["contract"]["incomplete"])
    return {
        "tasks": len(records),
        "rsym": rsym_sum,
        "rg": rg,
        "token_reduction_pct": round(tok_red, 6),
        "median_task_token_reduction_pct": round(med_red, 6),
        "snr_multiplier_vs_rg": snr_ratio,
        "f1_gain_pp": round((rsym_sum["micro_f1"] - rg["micro_f1"]) * 100.0, 2),
        "precision_gain_pp": round((rsym_sum["micro_precision"] - rg["micro_precision"]) * 100.0, 2),
        "agent_contract": {
            "passed": contract_ok,
            "total": len(records),
            "pass_rate": round(contract_ok / len(records), 6) if records else 0.0,
            "truncated_tasks": trunc_cnt,
            "incomplete_tasks": inc_cnt,
        },
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="SCIP-grounded AI Coding Agent CLI benchmark: rsym --format agent vs rg")
    ap.add_argument("--repos", nargs="*", help="Filter repo names (default: all 5 corpora)")
    ap.add_argument("--scip-cache", default=DEFAULT_SCIP_CACHE)
    ap.add_argument("--worlds-dir", default=DEFAULT_WORLDS_DIR)
    ap.add_argument("--ra-bin", default=DEFAULT_RA_BIN)
    ap.add_argument("--bin-dir", default=None, help="Directory containing `rsym` binary (overrides --rsym-bin)")
    ap.add_argument("--rsym-bin", default=DEFAULT_RSYM_BIN)
    ap.add_argument("--rg-bin", default=shutil.which("rg") or "/opt/homebrew/bin/rg")
    ap.add_argument("--max-bytes", type=int, default=DEFAULT_MAX_BYTES)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", default=DEFAULT_OUT_PATH)
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    if args.bin_dir:
        args.rsym_bin = os.path.join(os.path.abspath(args.bin_dir), "rsym")
    if not os.path.isfile(args.rsym_bin):
        sys.exit(f"rsym binary not found: {args.rsym_bin}")
    if not os.path.isfile(args.rg_bin):
        sys.exit(f"rg binary not found: {args.rg_bin}")

    repo_specs = list(DEFAULT_REPOS)
    if args.repos:
        want = set(args.repos)
        repo_specs = [r for r in repo_specs if r["name"] in want]
    else:
        repo_specs = [r for r in repo_specs if os.path.isdir(r["path"])]

    rsym_ver = subprocess.check_output([args.rsym_bin, "--version"], text=True).strip()
    rg_ver = subprocess.check_output([args.rg_bin, "--version"], text=True).splitlines()[0].strip()

    t_all = time.perf_counter()
    task_records: list[dict[str, Any]] = []

    for spec in repo_specs:
        name = spec["name"]
        path = os.path.realpath(spec["path"])
        scip_path = ensure_scip_index(name, path, args.scip_cache, args.ra_bin, generate_missing=False)
        gt = build_ground_truth(name, path, scip_path)
        world_path, _ = ensure_rsym_world(name, path, args.worlds_dir, args.rsym_bin, force_reindex=False)

        tasks = curate_repo_tasks(gt, spec["tier"], args.seed)
        print(f"\n=== [{name}] ({spec['tier']}) curated {len(tasks)} SCIP-grounded agent tasks ===", flush=True)

        for task in tasks:
            rsym_raw = run_rsym_agent_task(task, world_path, args.rsym_bin, args.max_bytes)
            rg_raw = run_rg_baseline_task(task, args.rg_bin)

            o_tp, o_fp, o_fn, o_p, o_r, o_f1 = score_prediction(
                task.workflow, rsym_raw["pred_sites"], task.gt_sites, task.gt_enclosing_range
            )
            r_tp, r_fp, r_fn, r_p, r_r, r_f1 = score_prediction(
                task.workflow, rg_raw["pred_sites"], task.gt_sites, task.gt_enclosing_range
            )
            tok_red = (
                round(1.0 - (rsym_raw["est_tokens"] / rg_raw["est_tokens"]), 6)
                if rg_raw["est_tokens"] > 0
                else 0.0
            )

            print(
                f"  {task.workflow:13s} {task.token_name:24s} (gt={len(task.gt_sites):2d}) | "
                f"rsym: F1={o_f1*100:5.1f}% (P={o_p*100:5.1f}% R={o_r*100:5.1f}%) {rsym_raw['est_tokens']:4d} tok {rsym_raw['wall_ms']:5.1f}ms | "
                f"rg: F1={r_f1*100:5.1f}% (P={r_p*100:5.1f}% R={r_r*100:5.1f}%) {rg_raw['est_tokens']:5d} tok {rg_raw['wall_ms']:5.1f}ms | "
                f"tok_red={tok_red*100:+6.1f}%",
                flush=True,
            )

            task_records.append(
                {
                    "task_id": task.task_id,
                    "repo": task.repo_name,
                    "tier": task.repo_tier,
                    "workflow": task.workflow,
                    "symbol": task.symbol,
                    "symbol_kind": task.symbol_kind,
                    "token_name": task.token_name,
                    "query": f"{task.query_rel_path}:{task.query_line_0 + 1}:{task.query_byte_col_0 + 1}",
                    "gt_count": len(task.gt_sites),
                    "token_reduction_pct": tok_red,
                    "rsym": {
                        "tp": o_tp,
                        "fp": o_fp,
                        "fn": o_fn,
                        "precision": o_p,
                        "recall": o_r,
                        "f1": o_f1,
                        "pred_count": len(rsym_raw["pred_sites"]),
                        "payload_bytes": rsym_raw["payload_bytes"],
                        "est_tokens": rsym_raw["est_tokens"],
                        "wall_ms": rsym_raw["wall_ms"],
                        "exit_code": rsym_raw["exit_code"],
                        "contract": rsym_raw["contract"],
                    },
                    "rg": {
                        "tp": r_tp,
                        "fp": r_fp,
                        "fn": r_fn,
                        "precision": r_p,
                        "recall": r_r,
                        "f1": r_f1,
                        "pred_count": len(rg_raw["pred_sites"]),
                        "payload_bytes": rg_raw["payload_bytes"],
                        "est_tokens": rg_raw["est_tokens"],
                        "wall_ms": rg_raw["wall_ms"],
                        "exit_code": rg_raw["exit_code"],
                        "cmd": rg_raw["cmd"],
                    },
                }
            )

    by_workflow = {}
    for wf in ("def_lookup", "refs_impact", "trait_impls", "callers_trace"):
        sub = [r for r in task_records if r["workflow"] == wf]
        if sub:
            by_workflow[wf] = summarize_group(sub)

    by_repo = {}
    for spec in repo_specs:
        sub = [r for r in task_records if r["repo"] == spec["name"]]
        if sub:
            by_repo[spec["name"]] = summarize_group(sub)

    overall = summarize_group(task_records)
    payload = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "platform": f"{platform.system().lower()}_{platform.machine().lower()}",
        "rsym_version": rsym_ver,
        "rsym_bin": sanitize_output_path(args.rsym_bin),
        "rg_version": rg_ver,
        "config": {
            "seed": args.seed,
            "max_bytes": args.max_bytes,
            "tasks_total": len(task_records),
            "workflows": ["def_lookup", "refs_impact", "trait_impls", "callers_trace"],
        },
        "elapsed_sec": round(time.perf_counter() - t_all, 2),
        "summary": overall,
        "by_workflow": by_workflow,
        "by_repo": by_repo,
        "tasks": task_records,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(sanitize_json_payload(payload), f, indent=2)

    print(
        f"\n=== OVERALL ({overall['tasks']} tasks across {len(by_repo)} repos) ===\n"
        f"  rsym --format agent: Micro P={overall['rsym']['micro_precision']*100:.1f}% "
        f"R={overall['rsym']['micro_recall']*100:.1f}% F1={overall['rsym']['micro_f1']*100:.1f}% "
        f"(Macro F1={overall['rsym']['macro_f1']*100:.1f}%) | "
        f"{overall['rsym']['total_tokens']:,} tok | SNR={overall['rsym']['signal_to_noise_tp_per_1k_tok']} TP/1K tok | "
        f"P50={overall['rsym']['latency_ms']['p50']:.1f}ms P95={overall['rsym']['latency_ms']['p95']:.1f}ms | "
        f"contract={overall['agent_contract']['passed']}/{overall['agent_contract']['total']}\n"
        f"  rg fair baseline    : Micro P={overall['rg']['micro_precision']*100:.1f}% "
        f"R={overall['rg']['micro_recall']*100:.1f}% F1={overall['rg']['micro_f1']*100:.1f}% "
        f"(Macro F1={overall['rg']['macro_f1']*100:.1f}%) | "
        f"{overall['rg']['total_tokens']:,} tok | SNR={overall['rg']['signal_to_noise_tp_per_1k_tok']} TP/1K tok | "
        f"P50={overall['rg']['latency_ms']['p50']:.1f}ms P95={overall['rg']['latency_ms']['p95']:.1f}ms\n"
        f"  Token Reduction vs rg: {overall['token_reduction_pct']*100:.1f}% aggregate "
        f"(median task {overall['median_task_token_reduction_pct']*100:.1f}%) | "
        f"SNR gain: {overall['snr_multiplier_vs_rg']}x | F1 gain: {overall['f1_gain_pp']:+.1f}pp\n"
        f"Wrote {args.output} ({payload['elapsed_sec']}s)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
