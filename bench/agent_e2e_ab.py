#!/usr/bin/env python3
"""
Real Coding Agent End-to-End A/B Evaluation Harness (`bench/agent_e2e_ab.py`).

Compares two honest, non-strawman coding-agent tool configurations on real multi-step
Rust engineering tasks grounded in cached `rust-analyzer scip` call graphs & definitions:

  - Arm A (`rg_read`): Fair scoped `rg` (ripgrep) + targeted bounded file reads (NO `rsym`)
  - Arm B (`rsym_agent`): `rsym --format agent` (`impact`, `batch`, `impls`, `refs`, `def`)
                           + bounded file reads / `rg` fallback when `truncated` or `incomplete`

Supports TWO execution modes in a single harness:
  1. `--mode protocol-replay` (default): Zero-API-cost, 100% deterministic offline CI baseline
     executing exact multi-step exploration workflows (`rsym batch` + `rsym impact` vs
     multi-round fair `rg` + deduplicated bounded snippet reads).
  2. `--mode live-llm` (`--driver codex|gemini`): Drives a real LLM coding agent CLI in an
     isolated read-only sandbox with identical task prompts & `--output-schema` JSON contract,
     strict per-arm `PATH` tool shims logging every tool call & stdout byte, real LLM turns,
     real input/cached/output tokens, wall clock time, and automated SCIP ground-truth grading.
  3. `--mode both`: Runs deterministic protocol-replay on the full suite AND live-llm A/B
     on the requested task slice, writing both results into one unified JSON artifact.

Task Suite:
  - Dev corpus (`--corpus dev`, 12 tasks across `rsym`, `ripgrep-14.1.1`, `clap-4.5.60`,
    `tokio-1.54.2`, 3 tasks per workflow category):
      1. `sig_blast_radius`   (3): def + all workspace callsites + impacted `#[test]`s
      2. `trait_refactor`     (3): trait & method def + all workspace impl blocks + method sites
      3. `two_hop_impact`     (3): 1-hop direct callers + 2-hop transitive callers + tests
      4. `multi_symbol_triage`(3): 4 related symbols (def + ref files + 1-hop callers via `batch`)
  - Holdout corpus (`--corpus holdout`, 3 isolated tasks on `tower-0.5.3`).

Usage:
  python3 bench/agent_e2e_ab.py --mode protocol-replay --bin-dir target/release
  python3 bench/agent_e2e_ab.py --mode live-llm --driver codex --max-tasks 4 --bin-dir target/release
  python3 bench/agent_e2e_ab.py --mode both --driver codex --max-tasks 4 --bin-dir target/release
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import os
import platform
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BENCH_DIR = str(Path(__file__).resolve().parent)
REPO_ROOT = str(Path(__file__).resolve().parent.parent)
sys.path.insert(0, BENCH_DIR)

from agent_nav_bench import (  # noqa: E402
    FN_KINDS,
    RG_COMMON_FLAGS,
    TYPE_KINDS,
    extract_scip_trait_impl_sites,
)
from parity_vs_ra import measure_pid_memory, percentile  # noqa: E402
from scip_parity import (  # noqa: E402
    DEFAULT_CORPORA_DIR,
    DEFAULT_RA_BIN,
    DEFAULT_REPOS,
    DEFAULT_SCIP_CACHE,
    DEFAULT_TOOLCHAIN_BIN,
    DEFAULT_WORLDS_DIR,
    HOLDOUT_REPOS,
    HOLDOUT_SCIP_CACHE,
    HOLDOUT_WORLDS_DIR,
    ROLE_TEST,
    RepoGroundTruth,
    ResolvedOcc,
    SCIP_KIND_NAMES,
    _build_trait_impl_members_lookup,
    _trait_impl_sites_for_symbol,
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

DEFAULT_OUT_PATH = os.path.join(REPO_ROOT, "bench", "results", "agent_e2e_ab.json")
DEFAULT_RSYM_BIN = os.path.join(REPO_ROOT, "target", "release", "rsym")
DEFAULT_MAX_BYTES = 4096

# 12 Dev tasks: 3 per workflow, 3 per repo across 4 diverse Rust repos
DEV_TASK_PLAN: list[tuple[str, str]] = [
    ("sig_blast_radius", "rsym"),
    ("sig_blast_radius", "ripgrep-14.1.1"),
    ("sig_blast_radius", "clap-4.5.60"),
    ("trait_refactor", "ripgrep-14.1.1"),
    ("trait_refactor", "clap-4.5.60"),
    ("trait_refactor", "tokio-1.54.2"),
    ("two_hop_impact", "rsym"),
    ("two_hop_impact", "ripgrep-14.1.1"),
    ("two_hop_impact", "tokio-1.54.2"),
    ("multi_symbol_triage", "rsym"),
    ("multi_symbol_triage", "clap-4.5.60"),
    ("multi_symbol_triage", "tokio-1.54.2"),
]

# 3 Isolated Holdout tasks on unseen tower-0.5.3
HOLDOUT_TASK_PLAN: list[tuple[str, str]] = [
    ("sig_blast_radius", "tower-0.5.3"),
    ("trait_refactor", "tower-0.5.3"),
    ("multi_symbol_triage", "tower-0.5.3"),
]

WORKFLOW_ORDER = (
    "sig_blast_radius",
    "trait_refactor",
    "two_hop_impact",
    "multi_symbol_triage",
)

TEST_ATTR_RE = re.compile(r"#\[\s*(?:[A-Za-z0-9_:]+::)?(?:test|bench)\b")
FN_HEADER_RE = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:default\s+)?(?:const\s+)?(?:async\s+)?(?:unsafe\s+)?"
    r"(?:extern\s+(?:\"[^\"]+\"\s+)?)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\b"
)
ITEM_DEF_RE_TMPL = (
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:default\s+)?(?:const\s+)?(?:async\s+)?(?:unsafe\s+)?"
    r"(?:extern\s+(?:\"[^\"]+\"\s+)?)?(?:fn|struct|enum|trait|type|const|static)\s+{name}\b"
)

LIVE_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "def_sites": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Definition locations as 'relative/path.rs:1based_line'",
        },
        "affected_files": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Affected workspace relative file paths ('relative/path.rs')",
        },
        "target_sites": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Target callsites, impl blocks, or caller fn locations as 'relative/path.rs:1based_line'",
        },
        "impacted_tests": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Impacted #[test] / #[bench] fn locations as 'relative/path.rs:1based_line'",
        },
        "notes": {
            "type": "string",
            "description": "Brief factual note on confidence/truncation or edge cases",
        },
    },
    "required": ["def_sites", "affected_files", "target_sites", "impacted_tests", "notes"],
    "additionalProperties": False,
}


def est_tokens(n_bytes: int) -> int:
    return math.ceil(n_bytes / 4) if n_bytes > 0 else 0


def _norm_rel(path: str, repo_real: str) -> str:
    p = path.strip().replace("\\", "/")
    if p.startswith("./"):
        p = p[2:]
    if os.path.isabs(p):
        rp = os.path.realpath(p)
        prefix = repo_real.rstrip(os.sep) + os.sep
        if rp.startswith(prefix):
            return rp[len(prefix) :].replace("\\", "/")
        return rp
    return p


def _parse_site_str(raw: str, repo_real: str) -> tuple[str, int] | None:
    """Parse 'path/to/file.rs:123' or 'path/to/file.rs:123:4' into (rel_path, line_1)."""
    s = raw.strip().strip("`\"'")
    if not s:
        return None
    m = re.match(r"^(.+?\.rs):(\d+)(?::\d+)?$", s)
    if not m:
        return None
    rel = _norm_rel(m.group(1), repo_real)
    ln = int(m.group(2))
    if ln <= 0:
        return None
    return (rel, ln)


# ---------------------------------------------------------------------------
# SCIP Enclosing Function & Reverse Call Graph Index
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FnSpan:
    symbol: str
    name: str
    rel_path: str
    realpath: str
    def_line_0: int
    start_line_0: int
    end_line_0: int
    is_test: bool


class EnclosingFnIndex:
    """Maps any `(realpath, line_0)` to its innermost enclosing workspace function/method."""

    def __init__(self, gt: RepoGroundTruth) -> None:
        self.gt = gt
        self.by_file: dict[str, list[FnSpan]] = defaultdict(list)
        self.starts_by_file: dict[str, list[int]] = {}
        self.fn_by_sym: dict[str, FnSpan] = {}

        for sym, defs in gt.defs_by_symbol.items():
            if len(defs) != 1:
                continue
            d = defs[0]
            if is_non_indexed_target_relpath(d.rel_path):
                continue
            kind = infer_symbol_kind_from_scip(sym, gt.sym_info.get(sym))
            if kind not in FN_KINDS and not sym.endswith("()."):
                continue
            lines = gt.line_table.get_lines(d.realpath)
            start_l = d.encl_start_line if 0 <= d.encl_start_line <= d.line_0 else d.line_0
            end_l = d.encl_end_line if d.encl_end_line >= d.line_0 else self._estimate_fn_end(lines, d.line_0)
            is_test = bool(d.symbol_roles & ROLE_TEST) or self._has_test_attr(lines, d.line_0, d.rel_path)
            span = FnSpan(
                symbol=sym,
                name=d.token_text,
                rel_path=d.rel_path,
                realpath=d.realpath,
                def_line_0=d.line_0,
                start_line_0=start_l,
                end_line_0=end_l,
                is_test=is_test,
            )
            self.by_file[d.realpath].append(span)
            self.fn_by_sym[sym] = span

        for rp, spans in self.by_file.items():
            spans.sort(key=lambda s: (s.start_line_0, -(s.end_line_0 - s.start_line_0)))
            self.starts_by_file[rp] = [s.start_line_0 for s in spans]

    @staticmethod
    def _has_test_attr(lines: list[bytes], line_0: int, rel_path: str) -> bool:
        lo = max(0, line_0 - 6)
        for i in range(lo, line_0 + 1):
            if i < len(lines):
                txt = lines[i].decode("utf-8", errors="replace")
                if TEST_ATTR_RE.search(txt):
                    return True
        return False

    @staticmethod
    def _estimate_fn_end(lines: list[bytes], line_0: int) -> int:
        depth = 0
        seen_open = False
        limit = min(len(lines), line_0 + 250)
        for i in range(line_0, limit):
            txt = lines[i].decode("utf-8", errors="replace")
            # Strip simple line comment
            cidx = txt.find("//")
            if cidx >= 0:
                txt = txt[:cidx]
            for ch in txt:
                if ch == "{":
                    depth += 1
                    seen_open = True
                elif ch == "}":
                    depth -= 1
                    if seen_open and depth <= 0:
                        return i
                elif ch == ";" and not seen_open:
                    return i
        return min(len(lines) - 1, line_0 + 20)

    def lookup(self, realpath: str, line_0: int) -> FnSpan | None:
        spans = self.by_file.get(realpath)
        if not spans:
            return None
        starts = self.starts_by_file[realpath]
        idx = bisect.bisect_right(starts, line_0)
        best: FnSpan | None = None
        # Scan backward through spans starting at or before line_0
        for j in range(idx - 1, max(-1, idx - 40), -1):
            sp = spans[j]
            if sp.start_line_0 <= line_0 <= sp.end_line_0:
                if best is None or (sp.end_line_0 - sp.start_line_0) < (best.end_line_0 - best.start_line_0):
                    best = sp
        return best


def compute_scip_impact(
    gt: RepoGroundTruth,
    fn_idx: EnclosingFnIndex,
    sym: str,
    impl_lookup_tuple: tuple[
        dict[tuple[str, str], tuple[set[tuple[str, int]], set[tuple[str, int]], set[str]]],
        dict[str, set[str]],
        dict[str, int],
    ],
    depth: int = 2,
) -> dict[str, Any]:
    """Compute SCIP 1-hop & 2-hop reverse callers, indexed refs, and impacted #[test]s."""
    defs = gt.defs_by_symbol.get(sym, [])
    def_occ = defs[0] if defs else None
    def_site = (def_occ.rel_path, def_occ.line_0 + 1) if def_occ else None

    def _indexed_refs_for(s: str) -> list[ResolvedOcc]:
        out = [r for r in gt.refs_by_symbol.get(s, []) if not is_non_indexed_target_relpath(r.rel_path)]
        impl_by_full_trait, impl_by_tsym, _ = impl_lookup_tuple
        _, impl_defs_idx, _, impl_calls_idx = _trait_impl_sites_for_symbol(
            s, gt, impl_by_full_trait, impl_by_tsym
        )
        if impl_calls_idx:
            seen = {(r.realpath, r.line_0) for r in out}
            for isym in impl_by_tsym.get(s, set()):
                for r in gt.refs_by_symbol.get(isym, []):
                    if not is_non_indexed_target_relpath(r.rel_path) and (r.realpath, r.line_0) not in seen:
                        seen.add((r.realpath, r.line_0))
                        out.append(r)
            # Also include call sites matched via full trait identity when SCIP omitted is_implementation
            for rp, l0 in impl_calls_idx:
                if (rp, l0) not in seen:
                    seen.add((rp, l0))
                    rel = gt.preferred_relpath_by_realpath.get(rp, os.path.relpath(rp, gt.repo_path))
                    out.append(
                        ResolvedOcc(
                            realpath=rp,
                            rel_path=rel,
                            line_0=l0,
                            end_line_0=l0,
                            byte_col_0=0,
                            byte_end_col_0=0,
                            utf16_col_0=0,
                            token_text="",
                            symbol=s,
                            symbol_roles=0,
                            encl_start_line=-1,
                            encl_end_line=-1,
                        )
                    )
        return out

    refs = _indexed_refs_for(sym)
    ref_sites: set[tuple[str, int]] = set()
    ref_files: set[str] = set()
    direct_callers: dict[str, FnSpan] = {}

    for r in refs:
        site = (r.rel_path, r.line_0 + 1)
        if site == def_site:
            continue
        ref_sites.add(site)
        ref_files.add(r.rel_path)
        enc = fn_idx.lookup(r.realpath, r.line_0)
        if enc is not None and enc.symbol != sym:
            direct_callers[enc.symbol] = enc

    transitive_callers: dict[str, FnSpan] = {}
    if depth >= 2:
        for c1_sym in list(direct_callers.keys()):
            for r2 in _indexed_refs_for(c1_sym):
                enc2 = fn_idx.lookup(r2.realpath, r2.line_0)
                if (
                    enc2 is not None
                    and enc2.symbol != sym
                    and enc2.symbol not in direct_callers
                ):
                    transitive_callers[enc2.symbol] = enc2

    impacted_tests: set[tuple[str, int]] = set()
    for sp in list(direct_callers.values()) + list(transitive_callers.values()):
        if sp.is_test:
            impacted_tests.add((sp.rel_path, sp.def_line_0 + 1))

    return {
        "def_site": def_site,
        "ref_sites": ref_sites,
        "ref_files": ref_files,
        "direct_callers": direct_callers,
        "transitive_callers": transitive_callers,
        "impacted_tests": impacted_tests,
    }


# ---------------------------------------------------------------------------
# Multi-Step Task Definition & Deterministic Curation
# ---------------------------------------------------------------------------


@dataclass
class SymbolSpec:
    symbol: str
    name: str
    kind: str
    rel_path: str
    realpath: str
    line_1: int
    col_byte_1: int


@dataclass
class MultiStepTask:
    task_id: str
    workflow: str  # sig_blast_radius | trait_refactor | two_hop_impact | multi_symbol_triage
    repo_name: str
    repo_tier: str
    repo_path: str
    prompt_summary: str
    primary_symbols: list[SymbolSpec]
    # Ground truth sets (all 1-based lines, repo-relative forward-slash paths)
    gt_def_sites: set[tuple[str, int]]
    gt_affected_files: set[str]
    gt_target_sites: set[tuple[str, int]]
    gt_impacted_tests: set[tuple[str, int]]
    # Extra metadata for transparent inspection
    metadata: dict[str, Any] = field(default_factory=dict)


def _occ_to_spec(gt: RepoGroundTruth, sym: str, occ: ResolvedOcc) -> SymbolSpec:
    kind = infer_symbol_kind_from_scip(sym, gt.sym_info.get(sym))
    return SymbolSpec(
        symbol=sym,
        name=occ.token_text,
        kind=kind,
        rel_path=occ.rel_path,
        realpath=occ.realpath,
        line_1=occ.line_0 + 1,
        col_byte_1=occ.byte_col_0 + 1,
    )


def curate_tasks_for_repo(
    repo_spec: dict[str, str],
    workflows_needed: list[str],
    gt: RepoGroundTruth,
    seed: int,
) -> list[MultiStepTask]:
    """Deterministically curate SCIP-grounded multi-step engineering tasks for `repo_spec`."""
    fn_idx = EnclosingFnIndex(gt)
    impl_lookup_tuple = _build_trait_impl_members_lookup(gt)
    rng = make_repo_rng(seed, repo_spec["name"], "agent_e2e_ab")
    tasks: list[MultiStepTask] = []
    used_syms: set[str] = set()

    # Pre-scan workspace fn/method candidates
    fn_cands: list[tuple[str, ResolvedOcc, dict[str, Any]]] = []
    type_cands: list[tuple[str, ResolvedOcc, set[str], set[tuple[str, int]]]] = []
    for sym in sorted(gt.defs_by_symbol.keys()):
        defs = gt.defs_by_symbol[sym]
        if len(defs) != 1:
            continue
        d = defs[0]
        if is_non_indexed_target_relpath(d.rel_path) or len(d.token_text) < 4:
            continue
        if d.token_text in ("main", "new", "default", "from", "into", "clone", "fmt", "drop", "deref", "next"):
            continue
        kind = infer_symbol_kind_from_scip(sym, gt.sym_info.get(sym))
        if kind in FN_KINDS and "impl#[" not in sym:
            imp = compute_scip_impact(gt, fn_idx, sym, impl_lookup_tuple, depth=2)
            n_refs = len(imp["ref_sites"])
            n_files = len(imp["ref_files"] | {d.rel_path})
            if 3 <= n_refs <= 28 and n_files >= 2 and len(imp["direct_callers"]) >= 1:
                fn_cands.append((sym, d, imp))
        elif kind in TYPE_KINDS:
            refs = [r for r in gt.refs_by_symbol.get(sym, []) if not is_non_indexed_target_relpath(r.rel_path)]
            rsites = {(r.rel_path, r.line_0 + 1) for r in refs if (r.rel_path, r.line_0 + 1) != (d.rel_path, d.line_0 + 1)}
            rfiles = {r[0] for r in rsites} | {d.rel_path}
            if 3 <= len(rsites) <= 25 and len(rfiles) >= 2:
                type_cands.append((sym, d, rfiles, rsites))

    # 1. sig_blast_radius
    if "sig_blast_radius" in workflows_needed:
        pool = [c for c in fn_cands if c[0] not in used_syms and len(c[2]["ref_sites"]) >= 4]
        # Prefer functions with impacted tests and multi-file callsites
        pool.sort(
            key=lambda c: (
                0 if len(c[2]["impacted_tests"]) >= 1 else 1,
                abs(len(c[2]["ref_sites"]) - 10),
                c[0],
            )
        )
        top_slice = pool[: min(12, len(pool))]
        rng.shuffle(top_slice)
        if top_slice:
            sym, d, imp = top_slice[0]
            used_syms.add(sym)
            spec = _occ_to_spec(gt, sym, d)
            gt_defs = {(d.rel_path, d.line_0 + 1)}
            gt_sites = set(imp["ref_sites"])
            gt_files = set(imp["ref_files"]) | {d.rel_path}
            gt_tests = set(imp["impacted_tests"])
            tasks.append(
                MultiStepTask(
                    task_id=f"{repo_spec['name']}:sig_blast_radius:{d.token_text}",
                    workflow="sig_blast_radius",
                    repo_name=repo_spec["name"],
                    repo_tier=repo_spec["tier"],
                    repo_path=repo_spec["path"],
                    prompt_summary=(
                        f"Signature-change blast radius for `{d.token_text}` "
                        f"(defined in `{d.rel_path}:{d.line_0 + 1}`). Find its definition location "
                        f"(`def_sites`), EVERY workspace callsite/reference line (`target_sites`) that "
                        f"would need updating if we add a required parameter, all affected workspace "
                        f"files (`affected_files`), and every impacted `#[test]`/`#[bench]` function "
                        f"within 2 caller hops (`impacted_tests`)."
                    ),
                    primary_symbols=[spec],
                    gt_def_sites=gt_defs,
                    gt_affected_files=gt_files,
                    gt_target_sites=gt_sites,
                    gt_impacted_tests=gt_tests,
                    metadata={
                        "direct_callers": len(imp["direct_callers"]),
                        "transitive_callers": len(imp["transitive_callers"]),
                        "gt_ref_sites": len(gt_sites),
                        "gt_tests": len(gt_tests),
                    },
                )
            )

    # 2. trait_refactor
    if "trait_refactor" in workflows_needed:
        trait_cands: list[tuple[str, ResolvedOcc, str, ResolvedOcc, set[tuple[str, int]], set[tuple[str, int]], set[tuple[str, int]]]] = []
        # Map trait symbol -> trait methods
        methods_by_trait: dict[str, list[tuple[str, ResolvedOcc]]] = defaultdict(list)
        for msym, mdefs in gt.defs_by_symbol.items():
            if len(mdefs) != 1 or "impl#[" in msym:
                continue
            md = mdefs[0]
            if is_non_indexed_target_relpath(md.rel_path) or len(md.token_text) < 3:
                continue
            si = gt.sym_info.get(msym)
            encl = si.enclosing_symbol if (si and si.enclosing_symbol) else ""
            if not encl and "#" in msym and msym.endswith("()."):
                encl = msym.rsplit("#", 1)[0] + "#"
            if encl and encl in gt.defs_by_symbol:
                methods_by_trait[encl].append((msym, md))

        for tsym in sorted(gt.defs_by_symbol.keys()):
            si = gt.sym_info.get(tsym)
            if not si or SCIP_KIND_NAMES.get(si.kind) != "Trait":
                continue
            tdefs = gt.defs_by_symbol[tsym]
            if len(tdefs) != 1 or is_non_indexed_target_relpath(tdefs[0].rel_path):
                continue
            td = tdefs[0]
            if len(td.token_text) < 4:
                continue
            raw_impls = extract_scip_trait_impl_sites(gt, tsym)
            impl_sites = {
                (gt.preferred_relpath_by_realpath.get(rp, os.path.relpath(rp, gt.repo_path)), l0 + 1)
                for rp, l0 in raw_impls
            }
            if not (2 <= len(impl_sites) <= 22):
                continue
            for msym, md in methods_by_trait.get(tsym, []):
                if msym in used_syms:
                    continue
                imp = compute_scip_impact(gt, fn_idx, msym, impl_lookup_tuple, depth=1)
                msites = set(imp["ref_sites"])
                # Also include impl method defs as refactor sites
                impl_by_full_trait, impl_by_tsym, _ = impl_lookup_tuple
                _, idefs_idx, _, _ = _trait_impl_sites_for_symbol(
                    msym, gt, impl_by_full_trait, impl_by_tsym
                )
                for rp, l0 in idefs_idx:
                    rel = gt.preferred_relpath_by_realpath.get(rp, os.path.relpath(rp, gt.repo_path))
                    msites.add((rel, l0 + 1))
                msites.discard((md.rel_path, md.line_0 + 1))
                gt_files_cand = {td.rel_path, md.rel_path} | {s[0] for s in impl_sites | msites}
                if 2 <= len(msites) <= 35 and len(gt_files_cand) >= 2:
                    trait_cands.append((tsym, td, msym, md, impl_sites, msites, set(imp["impacted_tests"])))

        trait_cands.sort(key=lambda x: (abs(len(x[4]) + len(x[5]) - 14), x[0], x[2]))
        top_t = trait_cands[: min(10, len(trait_cands))]
        rng.shuffle(top_t)
        if top_t:
            tsym, td, msym, md, impl_sites, msites, mtests = top_t[0]
            used_syms.update({tsym, msym})
            tspec = _occ_to_spec(gt, tsym, td)
            mspec = _occ_to_spec(gt, msym, md)
            gt_defs = {(td.rel_path, td.line_0 + 1), (md.rel_path, md.line_0 + 1)}
            gt_sites = impl_sites | msites
            gt_files = {s[0] for s in gt_defs | gt_sites}
            tasks.append(
                MultiStepTask(
                    task_id=f"{repo_spec['name']}:trait_refactor:{td.token_text}.{md.token_text}",
                    workflow="trait_refactor",
                    repo_name=repo_spec["name"],
                    repo_tier=repo_spec["tier"],
                    repo_path=repo_spec["path"],
                    prompt_summary=(
                        f"Trait-method refactor localization for trait `{td.token_text}` "
                        f"(`{td.rel_path}:{td.line_0 + 1}`) and its method `{md.token_text}` "
                        f"(`{md.rel_path}:{md.line_0 + 1}`). Find both declaration lines (`def_sites`), "
                        f"EVERY workspace `impl ... {td.token_text} for ...` block AND every workspace "
                        f"callsite/impl-override of `{md.token_text}` (`target_sites`), all affected "
                        f"workspace files (`affected_files`), and any impacted `#[test]`s (`impacted_tests`)."
                    ),
                    primary_symbols=[tspec, mspec],
                    gt_def_sites=gt_defs,
                    gt_affected_files=gt_files,
                    gt_target_sites=gt_sites,
                    gt_impacted_tests=mtests,
                    metadata={
                        "trait_impl_blocks": len(impl_sites),
                        "method_sites": len(msites),
                    },
                )
            )

    # 3. two_hop_impact
    if "two_hop_impact" in workflows_needed:
        pool2 = [
            c
            for c in fn_cands
            if c[0] not in used_syms
            and 2 <= len(c[2]["direct_callers"]) <= 12
            and 1 <= len(c[2]["transitive_callers"]) <= 25
        ]
        pool2.sort(
            key=lambda c: (
                0 if len(c[2]["impacted_tests"]) >= 1 else 1,
                abs((len(c[2]["direct_callers"]) + len(c[2]["transitive_callers"])) - 10),
                c[0],
            )
        )
        top2 = pool2[: min(12, len(pool2))]
        rng.shuffle(top2)
        if top2:
            sym, d, imp = top2[0]
            used_syms.add(sym)
            spec = _occ_to_spec(gt, sym, d)
            c1_sites = {(sp.rel_path, sp.def_line_0 + 1) for sp in imp["direct_callers"].values()}
            c2_sites = {(sp.rel_path, sp.def_line_0 + 1) for sp in imp["transitive_callers"].values()}
            gt_defs = {(d.rel_path, d.line_0 + 1)}
            gt_sites = c1_sites | c2_sites
            gt_files = set(imp["ref_files"]) | {s[0] for s in gt_defs | gt_sites}
            gt_tests = set(imp["impacted_tests"])
            tasks.append(
                MultiStepTask(
                    task_id=f"{repo_spec['name']}:two_hop_impact:{d.token_text}",
                    workflow="two_hop_impact",
                    repo_name=repo_spec["name"],
                    repo_tier=repo_spec["tier"],
                    repo_path=repo_spec["path"],
                    prompt_summary=(
                        f"2-hop cross-file change-impact & caller trace for `{d.token_text}` "
                        f"(defined at `{d.rel_path}:{d.line_0 + 1}`). Return its definition location "
                        f"(`def_sites`), EVERY direct (1-hop) and transitive (2-hop) incoming caller "
                        f"function definition location (`target_sites`), all affected/referencing "
                        f"workspace files (`affected_files`), and all impacted `#[test]`/`#[bench]` "
                        f"functions within 2 hops (`impacted_tests`)."
                    ),
                    primary_symbols=[spec],
                    gt_def_sites=gt_defs,
                    gt_affected_files=gt_files,
                    gt_target_sites=gt_sites,
                    gt_impacted_tests=gt_tests,
                    metadata={
                        "direct_callers": len(c1_sites),
                        "transitive_callers": len(c2_sites),
                        "gt_tests": len(gt_tests),
                    },
                )
            )

    # 4. multi_symbol_triage (4 related symbols in 1 task -> tests `rsym batch`)
    if "multi_symbol_triage" in workflows_needed:
        f_pool = [c for c in fn_cands if c[0] not in used_syms and 2 <= len(c[2]["direct_callers"]) <= 12]
        t_pool = [c for c in type_cands if c[0] not in used_syms]
        rng.shuffle(f_pool)
        rng.shuffle(t_pool)
        picked_specs: list[SymbolSpec] = []
        gt_defs: set[tuple[str, int]] = set()
        gt_sites: set[tuple[str, int]] = set()
        gt_files: set[str] = set()
        gt_tests: set[tuple[str, int]] = set()

        # Pick 2 functions + 2 types (or top up from functions if fewer types)
        for sym, d, imp in f_pool[:2]:
            used_syms.add(sym)
            picked_specs.append(_occ_to_spec(gt, sym, d))
            gt_defs.add((d.rel_path, d.line_0 + 1))
            gt_files.update(imp["ref_files"] | {d.rel_path})
            for sp in imp["direct_callers"].values():
                gt_sites.add((sp.rel_path, sp.def_line_0 + 1))
                gt_files.add(sp.rel_path)
                if sp.is_test:
                    gt_tests.add((sp.rel_path, sp.def_line_0 + 1))
        for sym, d, rfiles, rsites in t_pool[:2]:
            used_syms.add(sym)
            picked_specs.append(_occ_to_spec(gt, sym, d))
            gt_defs.add((d.rel_path, d.line_0 + 1))
            gt_files.update(rfiles)
            gt_sites.update(rsites)
        if len(picked_specs) < 4:
            for sym, d, imp in f_pool[2:]:
                if len(picked_specs) >= 4:
                    break
                used_syms.add(sym)
                picked_specs.append(_occ_to_spec(gt, sym, d))
                gt_defs.add((d.rel_path, d.line_0 + 1))
                gt_files.update(imp["ref_files"] | {d.rel_path})
                for sp in imp["direct_callers"].values():
                    gt_sites.add((sp.rel_path, sp.def_line_0 + 1))
                    gt_files.add(sp.rel_path)
                    if sp.is_test:
                        gt_tests.add((sp.rel_path, sp.def_line_0 + 1))

        if len(picked_specs) == 4:
            sym_desc = ", ".join(f"`{s.name}` ({s.kind} at `{s.rel_path}:{s.line_1}`)" for s in picked_specs)
            tasks.append(
                MultiStepTask(
                    task_id=f"{repo_spec['name']}:multi_symbol_triage:{picked_specs[0].name}",
                    workflow="multi_symbol_triage",
                    repo_name=repo_spec["name"],
                    repo_tier=repo_spec["tier"],
                    repo_path=repo_spec["path"],
                    prompt_summary=(
                        f"Multi-symbol architecture triage for 4 workspace symbols: {sym_desc}. "
                        f"Return all 4 definition locations (`def_sites`), the union of all workspace "
                        f"referencing files (`affected_files`), the union of 1-hop direct caller "
                        f"function definitions (for the functions) plus reference lines (for the "
                        f"types) in `target_sites`, and any 1-hop impacted `#[test]` functions (`impacted_tests`)."
                    ),
                    primary_symbols=picked_specs,
                    gt_def_sites=gt_defs,
                    gt_affected_files=gt_files,
                    gt_target_sites=gt_sites,
                    gt_impacted_tests=gt_tests,
                    metadata={"symbols": [s.name for s in picked_specs]},
                )
            )

    return tasks


# ---------------------------------------------------------------------------
# Grading Against SCIP Ground Truth
# ---------------------------------------------------------------------------


def _match_sites_with_tolerance(
    pred: set[tuple[str, int]],
    gt: set[tuple[str, int]],
    line_tol: int = 2,
) -> tuple[int, int, int]:
    """
    Greedy 1-to-1 site matching allowing `<= line_tol` line offset in the same file
    (e.g. attribute line vs `fn`/`impl` header line). Returns `(tp, fp, fn)`.
    """
    if line_tol <= 0:
        tp = len(pred & gt)
        return tp, len(pred - gt), len(gt - pred)

    # First exact matches
    exact = pred & gt
    rem_pred = sorted(pred - exact)
    rem_gt_by_file: dict[str, list[int]] = defaultdict(list)
    for f, ln in sorted(gt - exact):
        rem_gt_by_file[f].append(ln)

    matched_extra = 0
    for f, pln in rem_pred:
        cands = rem_gt_by_file.get(f)
        if not cands:
            continue
        best_i = -1
        best_d = line_tol + 1
        for i, gln in enumerate(cands):
            d = abs(pln - gln)
            if d <= line_tol and d < best_d:
                best_d = d
                best_i = i
        if best_i >= 0:
            cands.pop(best_i)
            matched_extra += 1

    tp = len(exact) + matched_extra
    fp = len(pred) - tp
    fn = len(gt) - tp
    return tp, fp, fn


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    r = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return round(p, 6), round(r, 6), round(f1, 6)


def grade_prediction(
    task: MultiStepTask,
    pred_def_sites: set[tuple[str, int]],
    pred_affected_files: set[str],
    pred_target_sites: set[tuple[str, int]],
    pred_impacted_tests: set[tuple[str, int]],
) -> dict[str, Any]:
    # Filter predictions to indexed workspace scope cleanly (same scope as SCIP GT)
    p_defs = {(f, l) for f, l in pred_def_sites if not is_non_indexed_target_relpath(f)}
    p_files = {f for f in pred_affected_files if not is_non_indexed_target_relpath(f)}
    p_sites = {(f, l) for f, l in pred_target_sites if not is_non_indexed_target_relpath(f)}
    p_tests = {(f, l) for f, l in pred_impacted_tests if not is_non_indexed_target_relpath(f)}
    # Include files implied by predicted def/target/test sites in affected_files
    p_files |= {f for f, _ in p_defs} | {f for f, _ in p_sites} | {f for f, _ in p_tests}

    def_tp, def_fp, def_fn = _match_sites_with_tolerance(p_defs, task.gt_def_sites, line_tol=2)
    file_tp = len(p_files & task.gt_affected_files)
    file_fp = len(p_files - task.gt_affected_files)
    file_fn = len(task.gt_affected_files - p_files)
    # Exact line match + +/-2 tolerance for multi-line impl/fn headers
    exact_tp, exact_fp, exact_fn = _match_sites_with_tolerance(p_sites, task.gt_target_sites, line_tol=0)
    site_tp, site_fp, site_fn = _match_sites_with_tolerance(p_sites, task.gt_target_sites, line_tol=2)
    test_tp, test_fp, test_fn = _match_sites_with_tolerance(p_tests, task.gt_impacted_tests, line_tol=3)

    comb_tp = def_tp + site_tp + test_tp
    comb_fp = def_fp + site_fp + test_fp
    comb_fn = def_fn + site_fn + test_fn

    def_p, def_r, def_f1 = _prf(def_tp, def_fp, def_fn)
    file_p, file_r, file_f1 = _prf(file_tp, file_fp, file_fn)
    site_p, site_r, site_f1 = _prf(site_tp, site_fp, site_fn)
    exact_p, exact_r, exact_f1 = _prf(exact_tp, exact_fp, exact_fn)
    comb_p, comb_r, comb_f1 = _prf(comb_tp, comb_fp, comb_fn)
    test_rec = round(test_tp / len(task.gt_impacted_tests), 6) if task.gt_impacted_tests else None

    return {
        "def_tp": def_tp,
        "def_fp": def_fp,
        "def_fn": def_fn,
        "def_f1": def_f1,
        "file_tp": file_tp,
        "file_fp": file_fp,
        "file_fn": file_fn,
        "file_precision": file_p,
        "file_recall": file_r,
        "file_f1": file_f1,
        "site_tp": site_tp,
        "site_fp": site_fp,
        "site_fn": site_fn,
        "site_precision": site_p,
        "site_recall": site_r,
        "site_f1": site_f1,
        "site_exact_line_f1": exact_f1,
        "test_tp": test_tp,
        "test_gt": len(task.gt_impacted_tests),
        "test_recall": test_rec,
        "combined_tp": comb_tp,
        "combined_fp": comb_fp,
        "combined_fn": comb_fn,
        "combined_precision": comb_p,
        "combined_recall": comb_r,
        "combined_f1": comb_f1,
    }


# ---------------------------------------------------------------------------
# Mode 1: Deterministic Multi-Step Protocol Replay (Arm A vs Arm B)
# ---------------------------------------------------------------------------


class SnippetReader:
    """Bounded, interval-deduplicated file snippet reader mimicking real coding agent reads."""

    def __init__(self, repo_path: str) -> None:
        self.repo_path = repo_path
        self.read_calls = 0
        self.read_bytes = 0
        self.read_ms = 0.0
        self._file_lines: dict[str, list[str]] = {}
        self._read_intervals: dict[str, list[tuple[int, int]]] = defaultdict(list)

    def _load(self, rel: str) -> list[str]:
        if rel not in self._file_lines:
            p = os.path.join(self.repo_path, rel)
            try:
                with open(p, "r", encoding="utf-8", errors="replace") as fh:
                    self._file_lines[rel] = fh.read().splitlines()
            except OSError:
                self._file_lines[rel] = []
        return self._file_lines[rel]

    def read_window(self, rel: str, lo_1: int, hi_1: int) -> list[tuple[int, str]]:
        """Read 1-based inclusive window `[lo_1, hi_1]`, billing only non-overlapping bytes."""
        t0 = time.perf_counter()
        lines = self._load(rel)
        if not lines:
            return []
        lo = max(1, lo_1)
        hi = min(len(lines), hi_1)
        if hi < lo:
            return []

        # Dedup against previously read windows in this file so we never double-bill Arm A
        uncovered: list[tuple[int, int]] = [(lo, hi)]
        for a, b in self._read_intervals[rel]:
            next_unc: list[tuple[int, int]] = []
            for u0, u1 in uncovered:
                if b < u0 or a > u1:
                    next_unc.append((u0, u1))
                else:
                    if u0 < a:
                        next_unc.append((u0, a - 1))
                    if b < u1:
                        next_unc.append((b + 1, u1))
            uncovered = next_unc

        if uncovered:
            self.read_calls += 1
            for u0, u1 in uncovered:
                chunk = "\n".join(f"{ln}:{lines[ln - 1]}" for ln in range(u0, u1 + 1)) + "\n"
                self.read_bytes += len(chunk.encode("utf-8"))
                self._read_intervals[rel].append((u0, u1))
        self.read_ms += (time.perf_counter() - t0) * 1000.0
        return [(ln, lines[ln - 1]) for ln in range(lo, hi + 1)]

    def find_enclosing_fn(self, rel: str, hit_line_1: int, max_up: int = 35) -> tuple[str, int, bool] | None:
        """Read bounded window above `hit_line_1` to locate enclosing `fn` name, line, and `#[test]`."""
        lo = max(1, hit_line_1 - max_up)
        window = self.read_window(rel, lo, min(hit_line_1 + 2, lo + max_up + 5))
        if not window:
            return None
        by_ln = {ln: txt for ln, txt in window}
        # Walk upward tracking brace depth to find innermost enclosing `fn`
        depth = 0
        for ln in range(hit_line_1, lo - 1, -1):
            txt = by_ln.get(ln, "")
            code = txt.split("//", 1)[0]
            if ln < hit_line_1:
                depth += code.count("}") - code.count("{")
            m = FN_HEADER_RE.match(txt)
            if m and depth <= 0:
                is_test = any(
                    TEST_ATTR_RE.search(by_ln.get(k, ""))
                    for k in range(max(lo, ln - 5), ln + 1)
                )
                return (m.group(1), ln, is_test)
        return None


def _run_rg(repo_path: str, args: list[str]) -> tuple[list[tuple[str, int, str]], int, float]:
    """Run fair scoped relative-path `rg` with `stdin=DEVNULL`. Returns `(hits, stdout_bytes, wall_ms)`."""
    cmd = ["rg"] + RG_COMMON_FLAGS + args + ["."]
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=repo_path,
        stdin=subprocess.DEVNULL,
        capture_output=True,
    )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    raw = proc.stdout
    hits: list[tuple[str, int, str]] = []
    for line in raw.decode("utf-8", errors="replace").splitlines():
        parts = line.split(":", 2)
        if len(parts) < 3:
            continue
        rel = parts[0].lstrip("./").replace("\\", "/")
        if not parts[1].isdigit():
            continue
        hits.append((rel, int(parts[1]), parts[2]))
    return hits, len(raw), wall_ms


def run_protocol_arm_a(task: MultiStepTask) -> dict[str, Any]:
    """Arm A: Fair multi-step `rg` + deduplicated bounded snippet reads."""
    reader = SnippetReader(task.repo_path)
    rg_calls = 0
    rg_bytes = 0
    rg_ms = 0.0

    pred_defs: set[tuple[str, int]] = set()
    pred_files: set[str] = set()
    pred_sites: set[tuple[str, int]] = set()
    pred_tests: set[tuple[str, int]] = set()

    def do_rg(extra: list[str]) -> list[tuple[str, int, str]]:
        nonlocal rg_calls, rg_bytes, rg_ms
        hits, nbytes, ms = _run_rg(task.repo_path, extra)
        rg_calls += 1
        rg_bytes += nbytes
        rg_ms += ms
        return hits

    if task.workflow == "sig_blast_radius":
        s = task.primary_symbols[0]
        # Step 1: locate definition
        def_hits = do_rg([ITEM_DEF_RE_TMPL.format(name=re.escape(s.name))])
        for rel, ln, _ in def_hits:
            if rel == s.rel_path and abs(ln - s.line_1) <= 2:
                pred_defs.add((rel, ln))
        if not pred_defs and def_hits:
            pred_defs.add((def_hits[0][0], def_hits[0][1]))
        # Step 2: find callsites/references
        ref_hits = do_rg(["-w", s.name])
        caller_names: list[str] = []
        seen_cnames: set[str] = set()
        for rel, ln, txt in ref_hits:
            if (rel, ln) in pred_defs or (rel == s.rel_path and ln == s.line_1):
                continue
            if txt.lstrip().startswith("//"):
                continue
            pred_sites.add((rel, ln))
            pred_files.add(rel)
            if len(caller_names) < 16:
                enc = reader.find_enclosing_fn(rel, ln, max_up=28)
                if enc:
                    cname, cln, is_t = enc
                    if is_t:
                        pred_tests.add((rel, cln))
                    elif cname not in seen_cnames and cname != s.name:
                        seen_cnames.add(cname)
                        caller_names.append(cname)
        # Step 3: 2nd-hop check for tests calling direct callers (bounded to top 6 callers)
        for cname in caller_names[:6]:
            h2 = do_rg(["-w", cname])
            for rel, ln, txt in h2[:20]:
                if txt.lstrip().startswith("//"):
                    continue
                enc2 = reader.find_enclosing_fn(rel, ln, max_up=20)
                if enc2 and enc2[2]:
                    pred_tests.add((rel, enc2[1]))

    elif task.workflow == "trait_refactor":
        tspec, mspec = task.primary_symbols[0], task.primary_symbols[1]
        # Step 1: trait & method defs
        for sp in (tspec, mspec):
            dh = do_rg([ITEM_DEF_RE_TMPL.format(name=re.escape(sp.name))])
            for rel, ln, _ in dh:
                if rel == sp.rel_path and abs(ln - sp.line_1) <= 2:
                    pred_defs.add((rel, ln))
        # Step 2: multiline impl ... Trait for ...
        t_esc = re.escape(tspec.name)
        impl_re = rf"\bimpl\b(?:<[^;{{}}]*>)?\s+(?:[A-Za-z0-9_]+::)*{t_esc}(?:<[^;{{}}]*>)?\s+for\b"
        ih = do_rg(["-U", impl_re])
        for rel, ln, _ in ih:
            pred_sites.add((rel, ln))
            pred_files.add(rel)
        # Step 3: method callsites / overrides
        mh = do_rg(["-w", mspec.name])
        for rel, ln, txt in mh:
            if (rel, ln) in pred_defs or (rel == mspec.rel_path and ln == mspec.line_1):
                continue
            if txt.lstrip().startswith("//"):
                continue
            pred_sites.add((rel, ln))
            pred_files.add(rel)
            if len(pred_tests) < 10:
                enc = reader.find_enclosing_fn(rel, ln, max_up=20)
                if enc and enc[2]:
                    pred_tests.add((rel, enc[1]))

    elif task.workflow == "two_hop_impact":
        s = task.primary_symbols[0]
        pred_defs.add((s.rel_path, s.line_1))
        pred_files.add(s.rel_path)
        # Round 1: rg refs + enclosing fn reads for direct callers
        h1 = do_rg(["-w", s.name])
        c1_names: list[str] = []
        seen_c1: set[str] = set()
        for rel, ln, txt in h1:
            if rel == s.rel_path and ln == s.line_1:
                continue
            if txt.lstrip().startswith("//"):
                continue
            pred_files.add(rel)
            enc = reader.find_enclosing_fn(rel, ln, max_up=32)
            if enc:
                cname, cln, is_t = enc
                if cname != s.name:
                    pred_sites.add((rel, cln))
                    if is_t:
                        pred_tests.add((rel, cln))
                    if cname not in seen_c1:
                        seen_c1.add(cname)
                        c1_names.append(cname)
        # Round 2: rg refs for each direct caller (bounded to 8) + enclosing fn reads
        for cname in c1_names[:8]:
            h2 = do_rg(["-w", cname])
            for rel, ln, txt in h2[:30]:
                if txt.lstrip().startswith("//"):
                    continue
                enc2 = reader.find_enclosing_fn(rel, ln, max_up=28)
                if enc2:
                    c2name, c2ln, is_t2 = enc2
                    if c2name != cname and c2name != s.name:
                        pred_sites.add((rel, c2ln))
                        pred_files.add(rel)
                        if is_t2:
                            pred_tests.add((rel, c2ln))

    elif task.workflow == "multi_symbol_triage":
        for sp in task.primary_symbols:
            dh = do_rg([ITEM_DEF_RE_TMPL.format(name=re.escape(sp.name))])
            for rel, ln, _ in dh:
                if rel == sp.rel_path and abs(ln - sp.line_1) <= 2:
                    pred_defs.add((rel, ln))
            pred_files.add(sp.rel_path)
            rh = do_rg(["-w", sp.name])
            is_fn = sp.kind in FN_KINDS
            for rel, ln, txt in rh:
                if rel == sp.rel_path and ln == sp.line_1:
                    continue
                if txt.lstrip().startswith("//"):
                    continue
                pred_files.add(rel)
                if is_fn:
                    enc = reader.find_enclosing_fn(rel, ln, max_up=28)
                    if enc and enc[0] != sp.name:
                        pred_sites.add((rel, enc[1]))
                        if enc[2]:
                            pred_tests.add((rel, enc[1]))
                else:
                    pred_sites.add((rel, ln))

    total_bytes = rg_bytes + reader.read_bytes
    total_tokens = est_tokens(total_bytes)
    grade = grade_prediction(task, pred_defs, pred_files, pred_sites, pred_tests)
    snr = round(grade["combined_tp"] / (total_tokens / 1000.0), 2) if total_tokens > 0 else 0.0

    return {
        "tool_calls": rg_calls + reader.read_calls,
        "rg_calls": rg_calls,
        "read_calls": reader.read_calls,
        "rsym_calls": 0,
        "stdout_bytes": total_bytes,
        "rg_bytes": rg_bytes,
        "read_bytes": reader.read_bytes,
        "context_tokens": total_tokens,
        "wall_ms": round(rg_ms + reader.read_ms, 2),
        "snr_tp_per_1k_tok": snr,
        "grade": grade,
    }


def _run_rsym_cmd(
    rsym_bin: str,
    world_path: str,
    args: list[str],
    stdin_text: str | None = None,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> tuple[list[dict[str, Any]], int, float, bool]:
    """Run `rsym --format agent` (or `batch`) and parse JSONL lines. Returns `(objs, bytes, wall_ms, valid_json)`."""
    cmd = [
        rsym_bin,
        "--format",
        "agent",
        "--max-bytes",
        str(max_bytes),
        "--world",
        world_path,
        "--fresh",
        "allow",
    ] + args
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        input=stdin_text.encode("utf-8") if stdin_text is not None else None,
        env=toolchain_env(),
        capture_output=True,
    )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    raw = proc.stdout
    lines = [ln for ln in raw.decode("utf-8", errors="replace").splitlines() if ln.strip()]
    objs: list[dict[str, Any]] = []
    valid = len(lines) > 0
    for ln in lines:
        try:
            obj = json.loads(ln)
            if isinstance(obj, dict):
                objs.append(obj)
            else:
                valid = False
        except json.JSONDecodeError:
            valid = False
    return objs, len(raw), wall_ms, valid


def run_protocol_arm_b(
    task: MultiStepTask,
    rsym_bin: str,
    world_path: str,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> dict[str, Any]:
    """Arm B: `rsym --format agent` (`batch` + `impact` + `impls` + `refs`) + honest truncation follow-up."""
    rsym_calls = 0
    total_bytes = 0
    total_ms = 0.0
    all_valid = True
    fallback_calls = 0

    pred_defs: set[tuple[str, int]] = set()
    pred_files: set[str] = set()
    pred_sites: set[tuple[str, int]] = set()
    pred_tests: set[tuple[str, int]] = set()

    def run_batch(reqs: list[dict[str, Any]], mb: int = max_bytes) -> dict[str, dict[str, Any]]:
        nonlocal rsym_calls, total_bytes, total_ms, all_valid
        stdin_txt = "\n".join(json.dumps(r, separators=(",", ":")) for r in reqs) + "\n"
        objs, nb, ms, ok = _run_rsym_cmd(rsym_bin, world_path, ["batch"], stdin_text=stdin_txt, max_bytes=mb)
        rsym_calls += 1
        total_bytes += nb
        total_ms += ms
        all_valid = all_valid and ok
        by_id: dict[str, dict[str, Any]] = {}
        for i, obj in enumerate(objs):
            rid = str(obj.get("id") or f"idx_{i}")
            by_id[rid] = obj
        return by_id

    def target_pos(sp: SymbolSpec) -> str:
        return f"{sp.realpath}:{sp.line_1}:{sp.col_byte_1}"

    def ingest_def(obj: dict[str, Any]) -> None:
        t = obj.get("target")
        if isinstance(t, dict) and t.get("file") and t.get("line"):
            rel = _norm_rel(str(t["file"]), os.path.realpath(task.repo_path))
            pred_defs.add((rel, int(t["line"])))
            pred_files.add(rel)

    def ingest_refs(obj: dict[str, Any], exclude_defs: set[tuple[str, int]]) -> None:
        repo_real = os.path.realpath(task.repo_path)
        for entry in obj.get("files") or []:
            if not (isinstance(entry, list) and len(entry) >= 2):
                continue
            rel = _norm_rel(str(entry[0]), repo_real)
            pred_files.add(rel)
            for hit in entry[1]:
                if isinstance(hit, list) and hit:
                    site = (rel, int(hit[0]))
                    if site not in exclude_defs:
                        pred_sites.add(site)

    def ingest_impact(
        obj: dict[str, Any],
        add_callers_to_sites: bool = True,
        add_ref_sites: bool = False,
        exclude_defs: set[tuple[str, int]] | None = None,
    ) -> bool:
        repo_real = os.path.realpath(task.repo_path)
        for rf in obj.get("refs_files") or []:
            if isinstance(rf, list) and rf:
                pred_files.add(_norm_rel(str(rf[0]), repo_real))
        has_ref_sites = False
        if add_ref_sites and isinstance(obj.get("ref_sites"), list):
            has_ref_sites = True
            ex = exclude_defs or set()
            for entry in obj.get("ref_sites") or []:
                if not (isinstance(entry, list) and len(entry) >= 2):
                    continue
                rel = _norm_rel(str(entry[0]), repo_real)
                pred_files.add(rel)
                for ln in entry[1]:
                    site = (rel, int(ln))
                    if site not in ex:
                        pred_sites.add(site)
        for key in ("direct_callers", "transitive_callers"):
            for c in obj.get(key) or []:
                if isinstance(c, dict) and c.get("file") and c.get("line"):
                    rel = _norm_rel(str(c["file"]), repo_real)
                    pred_files.add(rel)
                    if add_callers_to_sites:
                        pred_sites.add((rel, int(c["line"])))
        for t in obj.get("impacted_tests") or []:
            if isinstance(t, dict) and t.get("file") and t.get("line"):
                rel = _norm_rel(str(t["file"]), repo_real)
                pred_tests.add((rel, int(t["line"])))
                pred_files.add(rel)
        return has_ref_sites

    def ingest_impls(obj: dict[str, Any]) -> None:
        repo_real = os.path.realpath(task.repo_path)
        for it in obj.get("items") or []:
            if isinstance(it, dict) and it.get("file") and it.get("line"):
                rel = _norm_rel(str(it["file"]), repo_real)
                pred_sites.add((rel, int(it["line"])))
                pred_files.add(rel)

    if task.workflow == "sig_blast_radius":
        s = task.primary_symbols[0]
        pos = target_pos(s)
        res = run_batch(
            [
                {"id": "def", "cmd": "def", "target": pos},
                {"id": "refs", "cmd": "refs", "target": pos},
                {"id": "impact", "cmd": "impact", "target": pos, "depth": 2},
            ]
        )
        ingest_def(res.get("def", {}))
        ingest_refs(res.get("refs", {}), pred_defs)
        ingest_impact(res.get("impact", {}), add_callers_to_sites=False)
        # Honest follow-up if refs truncated under 4KiB budget
        if res.get("refs", {}).get("truncated"):
            fallback_calls += 1
            objs, nb, ms, ok = _run_rsym_cmd(rsym_bin, world_path, ["refs", pos], max_bytes=16384)
            rsym_calls += 1
            total_bytes += nb
            total_ms += ms
            all_valid = all_valid and ok
            if objs:
                ingest_refs(objs[0], pred_defs)

    elif task.workflow == "trait_refactor":
        tspec, mspec = task.primary_symbols[0], task.primary_symbols[1]
        tpos, mpos = target_pos(tspec), target_pos(mspec)
        res = run_batch(
            [
                {"id": "tdef", "cmd": "def", "target": tpos},
                {"id": "impls", "cmd": "impls", "target": tpos, "for_trait": True, "blanket": True},
                {"id": "mdef", "cmd": "def", "target": mpos},
                {"id": "mrefs", "cmd": "refs", "target": mpos},
                {"id": "mimp", "cmd": "impact", "target": mpos, "depth": 1},
            ]
        )
        ingest_def(res.get("tdef", {}))
        ingest_def(res.get("mdef", {}))
        ingest_impls(res.get("impls", {}))
        ingest_refs(res.get("mrefs", {}), pred_defs)
        ingest_impact(res.get("mimp", {}), add_callers_to_sites=False)
        if res.get("mrefs", {}).get("truncated"):
            fallback_calls += 1
            objs, nb, ms, ok = _run_rsym_cmd(rsym_bin, world_path, ["refs", mpos], max_bytes=16384)
            rsym_calls += 1
            total_bytes += nb
            total_ms += ms
            all_valid = all_valid and ok
            if objs:
                ingest_refs(objs[0], pred_defs)

    elif task.workflow == "two_hop_impact":
        s = task.primary_symbols[0]
        pos = target_pos(s)
        objs, nb, ms, ok = _run_rsym_cmd(rsym_bin, world_path, ["impact", pos, "--depth", "2"], max_bytes=max_bytes)
        rsym_calls += 1
        total_bytes += nb
        total_ms += ms
        all_valid = all_valid and ok
        if objs:
            ingest_def(objs[0])
            ingest_impact(objs[0], add_callers_to_sites=True)
            if objs[0].get("truncated"):
                fallback_calls += 1
                objs2, nb2, ms2, ok2 = _run_rsym_cmd(
                    rsym_bin, world_path, ["impact", pos, "--depth", "2", "--limit", "50"], max_bytes=16384
                )
                rsym_calls += 1
                total_bytes += nb2
                total_ms += ms2
                all_valid = all_valid and ok2
                if objs2:
                    ingest_impact(objs2[0], add_callers_to_sites=True)

    elif task.workflow == "multi_symbol_triage":
        reqs: list[dict[str, Any]] = []
        for idx, sp in enumerate(task.primary_symbols):
            pos = target_pos(sp)
            reqs.append({"id": f"def_{idx}", "cmd": "def", "target": pos})
            if sp.kind in FN_KINDS:
                reqs.append({"id": f"imp_{idx}", "cmd": "impact", "target": pos, "depth": 1})
            else:
                reqs.append({"id": f"refs_{idx}", "cmd": "refs", "target": pos})
        res = run_batch(reqs)
        for idx, sp in enumerate(task.primary_symbols):
            ingest_def(res.get(f"def_{idx}", {}))
        for idx, sp in enumerate(task.primary_symbols):
            if sp.kind in FN_KINDS:
                ingest_impact(res.get(f"imp_{idx}", {}), add_callers_to_sites=True)
            else:
                ingest_refs(res.get(f"refs_{idx}", {}), pred_defs)

    total_tokens = est_tokens(total_bytes)
    grade = grade_prediction(task, pred_defs, pred_files, pred_sites, pred_tests)
    snr = round(grade["combined_tp"] / (total_tokens / 1000.0), 2) if total_tokens > 0 else 0.0

    return {
        "tool_calls": rsym_calls,
        "rg_calls": 0,
        "read_calls": 0,
        "rsym_calls": rsym_calls,
        "fallback_calls": fallback_calls,
        "stdout_bytes": total_bytes,
        "context_tokens": total_tokens,
        "wall_ms": round(total_ms, 2),
        "snr_tp_per_1k_tok": snr,
        "contract_valid": all_valid,
        "grade": grade,
    }


# ---------------------------------------------------------------------------
# Mode 2: Live LLM Coding Agent End-to-End A/B (rg + Read vs rsym CLI)
# ---------------------------------------------------------------------------


def _create_shim_bin_dir(
    shim_dir: str,
    arm: str,
    log_path: str,
    rsym_bin: str | None = None,
    world_path: str | None = None,
    cache_dir: str | None = None,
) -> str:
    """
    Create an isolated executable shim `bin/` directory logging every command invocation
    (`cmd`, `argv`, `exit_code`, `stdout_bytes`, `wall_ms`) to `log_path`.
    Arm A (`rg_read`) strictly omits shell `rsym`;
    Arm B (`rsym_agent`) adds `rsym` pre-wired to `world_path` (+ optional `cache_dir`).
    """
    bin_dir = os.path.join(shim_dir, "bin")
    os.makedirs(bin_dir, exist_ok=True)
    py_exe = sys.executable

    def write_shim(
        cmd_name: str,
        real_bin: str,
        inject_rsym_world: str | None = None,
        inject_cache_dir: str | None = None,
    ) -> None:
        shim_path = os.path.join(bin_dir, cmd_name)
        script = f"""#!{py_exe}
import json, os, subprocess, sys, time
REAL = {real_bin!r}
LOG = {log_path!r}
ARM = {arm!r}
CMD_NAME = {cmd_name!r}
WORLD = {inject_rsym_world!r}
CACHE_DIR = {inject_cache_dir!r}
argv = sys.argv[1:]
if WORLD and CMD_NAME == "rsym":
    has_world = any(a == "--world" or a.startswith("--world=") for a in argv)
    has_fresh = any(a == "--fresh" or a.startswith("--fresh=") for a in argv)
    has_cache = any(a == "--cache-dir" or a.startswith("--cache-dir=") for a in argv)
    prefix = []
    if not has_world:
        prefix += ["--world", WORLD]
    if CACHE_DIR and not has_cache:
        prefix += ["--cache-dir", CACHE_DIR]
    if not has_fresh and "index" not in argv:
        prefix += ["--fresh", "allow"]
    # Insert global flags right after `rsym` (before subcommand)
    argv = prefix + argv
stdin_data = None
if not sys.stdin.isatty():
    try:
        stdin_data = sys.stdin.buffer.read()
    except Exception:
        stdin_data = None
t0 = time.perf_counter()
proc = subprocess.run([REAL] + argv, input=stdin_data, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
sys.stdout.buffer.write(proc.stdout)
sys.stdout.buffer.flush()
sys.stderr.buffer.write(proc.stderr)
sys.stderr.buffer.flush()
try:
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({{
            "ts": round(time.time(), 3),
            "arm": ARM,
            "cmd": CMD_NAME,
            "argv": argv[:20],
            "exit_code": proc.returncode,
            "stdout_bytes": len(proc.stdout),
            "stderr_bytes": len(proc.stderr),
            "wall_ms": wall_ms,
        }}, separators=(",", ":")) + "\\n")
except Exception:
    pass
sys.exit(proc.returncode)
"""
        with open(shim_path, "w", encoding="utf-8") as f:
            f.write(script)
        os.chmod(shim_path, os.stat(shim_path).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    base_cmds = ("rg", "sed", "nl", "head", "tail", "cat", "wc", "ls", "find", "grep", "awk", "cut", "sort", "uniq")
    for cname in base_cmds:
        real = shutil.which(cname)
        if real:
            write_shim(cname, real)
    if arm == "rsym_agent" and rsym_bin and world_path:
        write_shim(
            "rsym",
            os.path.abspath(rsym_bin),
            inject_rsym_world=os.path.abspath(world_path),
            inject_cache_dir=os.path.abspath(cache_dir) if cache_dir else None,
        )
    return bin_dir


def _setup_isolated_zdotdir(tmp_dir: str, clean_path: str, cache_dir: str | None = None) -> str:
    """
    Create an isolated ZDOTDIR whose `.zshenv`/`.zprofile`/`.zshrc` re-export `clean_path`
    AFTER macOS `/etc/zprofile` (`path_helper`) runs. This prevents `/bin/zsh -lc` inside
    `codex exec` from prepending `~/.cargo/bin/rsym` ahead of our tested shim binary
    (or leaking `rsym` into Arm A).
    """
    zdot = os.path.join(tmp_dir, "zdot")
    os.makedirs(zdot, exist_ok=True)
    lines = [
        f"export PATH={shlex.quote(clean_path)}",
        'export RUSTUP_TOOLCHAIN="1.100.1"',
        'export RSYM_NO_AUTO_INDEX="1"',
    ]
    if cache_dir:
        lines.append(f"export RSYM_CACHE_DIR={shlex.quote(cache_dir)}")
    body = "\n".join(lines) + "\n"
    for fn in (".zshenv", ".zprofile", ".zshrc"):
        with open(os.path.join(zdot, fn), "w", encoding="utf-8") as fh:
            fh.write(body)
    return zdot


def _verify_arm_shell_env(arm: str, env: dict[str, str], shim_bin: str) -> None:
    """Pre-flight check inside `/bin/zsh -lc` confirming zero login-shell PATH shadowing."""
    probe = subprocess.run(
        ["/bin/zsh", "-lc", "command -v rsym || true; rustc --version || true"],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    out_lines = [ln.strip() for ln in probe.stdout.splitlines() if ln.strip()]
    found_rsym = out_lines[0] if out_lines and not out_lines[0].startswith("rustc ") else ""
    if arm == "rg_read":
        if found_rsym:
            raise RuntimeError(f"Arm {arm} login-shell PATH leak: found unexpected `rsym` at {found_rsym}")
    elif arm == "rsym_agent":
        expected = os.path.join(shim_bin, "rsym")
        if os.path.abspath(found_rsym) != os.path.abspath(expected):
            raise RuntimeError(
                f"Arm B login-shell PATH shadowing detected: `which rsym` -> {found_rsym!r}, expected {expected!r}"
            )
        bchk = subprocess.run(
            ["/bin/zsh", "-lc", "rsym batch --help >/dev/null && rsym impact --help >/dev/null"],
            env=env,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if bchk.returncode != 0:
            raise RuntimeError(
                f"Arm B tested `rsym` missing `batch`/`impact` subcommands: {bchk.stderr.strip()}"
            )


def _build_live_prompt(task: MultiStepTask, arm: str) -> str:
    if arm == "rg_read":
        tool_guide = (
            "AVAILABLE TOOLS (Arm A — Ripgrep + File Read):\n"
            "- Use `rg` (e.g., `rg -n --no-heading --type rust --glob '!target/**' --glob '!examples/**' "
            "--glob '!benches/**' --glob '!fuzz/**' --glob '!**/build.rs'`) and POSIX read utilities "
            "(`nl -ba`, `sed -n 'A,Bp'`, `head`, `tail`) to inspect files.\n"
            "- Do NOT invoke `rsym` (it is unavailable in this arm).\n"
            "- Ignore matches inside `target/`, `examples/`, `benches/`, `fuzz/`, `build.rs`, or comments."
        )
    else:
        tool_guide = (
            "AVAILABLE TOOLS (Arm B — rsym Semantic CLI + Optional File Read):\n"
            "- Prefer `rsym --format agent` for Rust semantic navigation (`--world` is pre-configured):\n"
            "  * `rsym --format agent def <path:line:col>` — exact definition location & signature\n"
            "  * `rsym --format agent refs <path:line:col>` — workspace references grouped by file (`[line, col, kind, enclosing_fn]`)\n"
            "  * `rsym --format agent impls <path:line:col> --for-trait --blanket` — workspace trait impl blocks\n"
            "  * `rsym --format agent impact <path:line:col> --depth 2` — direct callers, transitive callers, `refs_files`, `ref_sites`, `impacted_tests`\n"
            "  * `rsym --format agent batch` — pipe JSONL queries (`{\"id\":\"q1\",\"cmd\":\"def\",\"target\":\"path:line:col\"}`, "
            "`{\"id\":\"q2\",\"cmd\":\"impact\",\"target\":\"...\",\"depth\":2}`, `{\"id\":\"q3\",\"cmd\":\"refs\",\"target\":\"...\"}`, "
            "`{\"id\":\"q4\",\"cmd\":\"impls\",\"target\":\"...\",\"for_trait\":true,\"blanket\":true}`) to run multiple queries in 1 call!\n"
            "- Note: `<path:line:col>` uses 1-based line and 1-based UTF-8 byte column; if you only know `path:line`, check the column or use qualified path / `symbols`.\n"
            "- Always check `fresh`, `truncated`, and `incomplete`: when `fresh: true`, `truncated: false`, and `incomplete: []`, "
            "trust `rsym`'s semantic results directly without redundant `rg` re-scans. Only re-run with `--max-bytes 16384` if `truncated: true`, "
            "or verify with `rg` if `fresh: false` or `incomplete` is non-empty.\n"
            "- Ignore matches inside `target/`, `examples/`, `benches/`, `fuzz/`, `build.rs`."
        )

    sym_coords = "\n".join(
        f"  - `{s.name}` ({s.kind}): `{s.rel_path}:{s.line_1}:{s.col_byte_1}`"
        for s in task.primary_symbols
    )
    return (
        f"You are performing a read-only Rust codebase analysis in repository `{task.repo_name}` (current working directory).\n\n"
        f"TASK ({task.workflow}):\n{task.prompt_summary}\n\n"
        f"EXACT STARTING COORDINATES (1-based line:byte_col):\n{sym_coords}\n\n"
        f"{tool_guide}\n\n"
        "OUTPUT REQUIREMENTS:\n"
        "- Return ONLY valid JSON matching the required output schema.\n"
        "- Every entry in `def_sites`, `target_sites`, and `impacted_tests` MUST be `'relative/path.rs:1based_line'`.\n"
        "- Every entry in `affected_files` MUST be `'relative/path.rs'` (workspace-relative, forward slashes).\n"
        "- Be thorough and exact — do not fabricate files or line numbers, and do not include non-indexed targets (`examples/`, `benches/`, `fuzz/`, `build.rs`)."
    )


def run_live_llm_arm(
    task: MultiStepTask,
    arm: str,
    driver: str,
    model: str | None,
    rsym_bin: str,
    world_path: str,
    timeout_sec: int = 180,
    reasoning_effort: str | None = None,
    cache_dir: str | None = None,
    verify_env: bool = True,
) -> dict[str, Any]:
    """Execute one real LLM coding agent arm (`rg_read` or `rsym_agent`) in an isolated read-only sandbox."""
    tmp_dir = tempfile.mkdtemp(prefix=f"rsym_ab_{arm}_")
    try:
        log_path = os.path.join(tmp_dir, "tool_log.jsonl")
        schema_path = os.path.join(tmp_dir, "schema.json")
        out_path = os.path.join(tmp_dir, "out.json")
        with open(schema_path, "w", encoding="utf-8") as fh:
            json.dump(LIVE_OUTPUT_SCHEMA, fh, indent=2)

        effective_cache_dir = cache_dir or os.environ.get("RSYM_CACHE_DIR") or None
        shim_bin = _create_shim_bin_dir(
            tmp_dir,
            arm=arm,
            log_path=log_path,
            rsym_bin=rsym_bin if arm == "rsym_agent" else None,
            world_path=world_path if arm == "rsym_agent" else None,
            cache_dir=effective_cache_dir if arm == "rsym_agent" else None,
        )

        # Build clean PATH: shims first, 1.100.1 toolchain, driver & node dirs, standard OS dirs;
        # strip any dir containing `rsym` for Arm A (`rg_read`).
        driver_bin = shutil.which(driver)
        if not driver_bin:
            raise FileNotFoundError(f"Live LLM driver CLI not found in PATH: {driver}")
        node_bin = shutil.which("node")
        base_dirs = [
            shim_bin,
            DEFAULT_TOOLCHAIN_BIN,
            os.path.dirname(os.path.abspath(driver_bin)),
            os.path.dirname(os.path.realpath(driver_bin)),
            os.path.dirname(os.path.abspath(node_bin)) if node_bin else "",
            "/opt/homebrew/bin",
            "/usr/local/bin",
            "/usr/bin",
            "/bin",
        ]
        clean_dirs: list[str] = []
        for d in base_dirs:
            if not d or not os.path.isdir(d) or d in clean_dirs:
                continue
            if arm == "rg_read" and d != shim_bin and os.path.isfile(os.path.join(d, "rsym")):
                continue
            clean_dirs.append(d)

        clean_path = os.pathsep.join(clean_dirs)
        zdot_dir = _setup_isolated_zdotdir(tmp_dir, clean_path, cache_dir=effective_cache_dir)

        env = os.environ.copy()
        env["PATH"] = clean_path
        env["ZDOTDIR"] = zdot_dir
        env["RUSTUP_TOOLCHAIN"] = "1.100.1"
        env["RSYM_NO_AUTO_INDEX"] = "1"
        if effective_cache_dir:
            env["RSYM_CACHE_DIR"] = effective_cache_dir

        if verify_env:
            _verify_arm_shell_env(arm, env, shim_bin)

        prompt = _build_live_prompt(task, arm)

        if driver == "codex":
            cmd = [
                driver_bin,
                "exec",
                "--json",
                "-s",
                "read-only",
                "-c",
                'approval_policy="never"',
                "-C",
                task.repo_path,
                "--skip-git-repo-check",
                "--ephemeral",
                "--ignore-user-config",
                "--output-schema",
                schema_path,
                "-o",
                out_path,
            ]
            if model:
                cmd += ["-m", model]
            if reasoning_effort:
                cmd += ["-c", f'model_reasoning_effort="{reasoning_effort}"']
            cmd.append(prompt)
        elif driver == "gemini":
            cmd = [
                driver_bin,
                "-o",
                "stream-json",
                "--sandbox",
                "--approval-mode",
                "yolo",
            ]
            if model:
                cmd += ["-m", model]
            cmd.append(prompt)
        else:
            raise ValueError(f"Unsupported live-llm driver: {driver}")

        t0 = time.perf_counter()
        timed_out = False
        try:
            proc = subprocess.run(
                cmd,
                cwd=task.repo_path,
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            rc = proc.returncode
            stdout_txt = proc.stdout
            stderr_txt = proc.stderr
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            rc = -1
            stdout_txt = (exc.stdout or "") if isinstance(exc.stdout, str) else (exc.stdout or b"").decode("utf-8", errors="replace")
            stderr_txt = (exc.stderr or "") if isinstance(exc.stderr, str) else (exc.stderr or b"").decode("utf-8", errors="replace")
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        # Parse JSONL event stream for turns, real tokens, and shell commands
        llm_turns = 0
        input_tokens = 0
        cached_input_tokens = 0
        output_tokens = 0
        reasoning_output_tokens = 0
        cli_cmd_events = 0
        cli_cmd_records: list[dict[str, Any]] = []
        detected_model = model or "codex-default"
        last_agent_text = ""

        for raw_ln in stdout_txt.splitlines():
            ln = raw_ln.strip()
            if not ln or not ln.startswith("{"):
                continue
            try:
                ev = json.loads(ln)
            except json.JSONDecodeError:
                continue
            etype = ev.get("type")
            if etype == "turn.completed":
                llm_turns += 1
                usage = ev.get("usage") or {}
                input_tokens += int(usage.get("input_tokens", 0) or 0)
                cached_input_tokens += int(usage.get("cached_input_tokens", 0) or 0)
                output_tokens += int(usage.get("output_tokens", 0) or 0)
                reasoning_output_tokens += int(usage.get("reasoning_output_tokens", 0) or 0)
            elif etype == "item.completed":
                item = ev.get("item") or {}
                itype = item.get("type")
                if itype in ("command_execution", "shell_call", "local_shell_call"):
                    cli_cmd_events += 1
                    cmd_str = str(item.get("command") or "")
                    agg_out = str(item.get("aggregated_output") or "")
                    cli_cmd_records.append(
                        {
                            "command": cmd_str,
                            "stdout_bytes": len(agg_out.encode("utf-8")),
                            "exit_code": item.get("exit_code"),
                        }
                    )
                elif itype == "agent_message" and item.get("text"):
                    last_agent_text = str(item["text"])
            elif etype == "result":  # gemini stream-json summary event
                stats = ev.get("stats") or {}
                input_tokens += int(stats.get("input_tokens", 0) or 0)
                output_tokens += int(stats.get("output_tokens", 0) or 0)
                if ev.get("response"):
                    last_agent_text = str(ev["response"])
            if isinstance(ev.get("model"), str) and ev["model"]:
                detected_model = ev["model"]

        # Parse shim tool_log.jsonl for exact shell command audit; fallback to Codex command_execution stream
        shim_events: list[dict[str, Any]] = []
        if os.path.isfile(log_path):
            with open(log_path, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        try:
                            shim_events.append(json.loads(line))
                        except json.JSONDecodeError:
                            pass
        rsym_cmd_re = re.compile(r"(?:^|[;&|(\s`'\"])(?:\S*/)?rsym(?:\s|$|[;&|)`'\"])")
        rg_cmd_re = re.compile(r"(?:^|[;&|(\s`'\"])(?:\S*/)?(?:rg|grep)(?:\s|$)")
        read_cmd_re = re.compile(r"(?:^|[;&|(\s`'\"])(?:\S*/)?(?:sed|nl|head|tail|cat|awk)(?:\s|$)")
        shim_rsym = sum(1 for e in shim_events if e.get("cmd") == "rsym")
        shim_rg = sum(1 for e in shim_events if e.get("cmd") in ("rg", "grep"))
        shim_read = sum(1 for e in shim_events if e.get("cmd") in ("sed", "nl", "head", "tail", "cat", "awk"))
        shim_stdout_b = sum(int(e.get("stdout_bytes", 0) or 0) for e in shim_events)

        cli_rsym = sum(1 for c in cli_cmd_records if rsym_cmd_re.search(c["command"]))
        cli_rg = sum(1 for c in cli_cmd_records if rg_cmd_re.search(c["command"]))
        cli_read = sum(
            1
            for c in cli_cmd_records
            if read_cmd_re.search(c["command"])
            and not rsym_cmd_re.search(c["command"])
            and not rg_cmd_re.search(c["command"])
        )
        cli_stdout_b = sum(int(c.get("stdout_bytes", 0) or 0) for c in cli_cmd_records)

        # Codex's `command_execution` stream captures exact bytes fed back into the LLM context
        # (including python3/piped commands); combine with shim counts when shims recorded more granular calls.
        rsym_calls = max(shim_rsym, cli_rsym)
        rg_calls = max(shim_rg, cli_rg)
        read_calls = max(shim_read, cli_read)
        shell_tool_calls = cli_cmd_events if cli_cmd_events > 0 else len(shim_events)
        other_calls = max(0, shell_tool_calls - rsym_calls - rg_calls - read_calls)
        shell_stdout_bytes = cli_stdout_b if cli_cmd_records else shim_stdout_b

        total_tool_calls = shell_tool_calls
        tool_stdout_bytes = shell_stdout_bytes
        leakage_detected = (
            arm == "rg_read"
            and (rsym_calls > 0 or any(rsym_cmd_re.search(c["command"]) for c in cli_cmd_records))
        )

        # Parse final structured answer JSON
        answer_obj: dict[str, Any] | None = None
        if os.path.isfile(out_path):
            try:
                answer_obj = json.loads(open(out_path, "r", encoding="utf-8").read())
            except Exception:
                answer_obj = None
        if answer_obj is None and last_agent_text:
            m_js = re.search(r"\{.*\}", last_agent_text, re.S)
            if m_js:
                try:
                    answer_obj = json.loads(m_js.group(0))
                except Exception:
                    answer_obj = None

        repo_real = os.path.realpath(task.repo_path)
        pred_defs: set[tuple[str, int]] = set()
        pred_files: set[str] = set()
        pred_sites: set[tuple[str, int]] = set()
        pred_tests: set[tuple[str, int]] = set()
        valid_output = isinstance(answer_obj, dict)
        if valid_output:
            for s in answer_obj.get("def_sites") or []:
                ps = _parse_site_str(str(s), repo_real)
                if ps:
                    pred_defs.add(ps)
            for f in answer_obj.get("affected_files") or []:
                nf = _norm_rel(str(f), repo_real)
                if nf.endswith(".rs"):
                    pred_files.add(nf)
            for s in answer_obj.get("target_sites") or []:
                ps = _parse_site_str(str(s), repo_real)
                if ps:
                    pred_sites.add(ps)
            for s in answer_obj.get("impacted_tests") or []:
                ps = _parse_site_str(str(s), repo_real)
                if ps:
                    pred_tests.add(ps)

        grade = grade_prediction(task, pred_defs, pred_files, pred_sites, pred_tests)
        total_llm_tokens = input_tokens + output_tokens
        uncached_input_tokens = max(0, input_tokens - cached_input_tokens)

        return {
            "driver": driver,
            "model": detected_model,
            "exit_code": rc,
            "timed_out": timed_out,
            "valid_output": valid_output,
            "leakage_detected": leakage_detected,
            "llm_turns": llm_turns,
            "cli_cmd_events": cli_cmd_events,
            "shell_calls": shell_tool_calls,
            "shell_stdout_bytes": shell_stdout_bytes,
            "shim_tool_calls": total_tool_calls,
            "rsym_calls": rsym_calls,
            "rg_calls": rg_calls,
            "read_calls": read_calls,
            "other_calls": other_calls,
            "tool_stdout_bytes": tool_stdout_bytes,
            "tool_stdout_est_tokens": est_tokens(tool_stdout_bytes),
            "input_tokens": input_tokens,
            "cached_input_tokens": cached_input_tokens,
            "uncached_input_tokens": uncached_input_tokens,
            "output_tokens": output_tokens,
            "reasoning_output_tokens": reasoning_output_tokens,
            "total_llm_tokens": total_llm_tokens,
            "wall_ms": wall_ms,
            "grade": grade,
            "stderr_tail": stderr_txt.strip()[-240:] if (rc != 0 or timed_out) else "",
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Aggregation & Summary Statistics
# ---------------------------------------------------------------------------


def _aggregate_protocol_runs(task_records: list[dict[str, Any]]) -> dict[str, Any]:
    def agg_arm(arm_key: str) -> dict[str, Any]:
        n = len(task_records)
        comb_tp = sum(r[arm_key]["grade"]["combined_tp"] for r in task_records)
        comb_fp = sum(r[arm_key]["grade"]["combined_fp"] for r in task_records)
        comb_fn = sum(r[arm_key]["grade"]["combined_fn"] for r in task_records)
        file_tp = sum(r[arm_key]["grade"]["file_tp"] for r in task_records)
        file_fp = sum(r[arm_key]["grade"]["file_fp"] for r in task_records)
        file_fn = sum(r[arm_key]["grade"]["file_fn"] for r in task_records)
        site_tp = sum(r[arm_key]["grade"]["site_tp"] for r in task_records)
        site_fp = sum(r[arm_key]["grade"]["site_fp"] for r in task_records)
        site_fn = sum(r[arm_key]["grade"]["site_fn"] for r in task_records)
        test_tp = sum(r[arm_key]["grade"]["test_tp"] for r in task_records)
        test_gt = sum(r[arm_key]["grade"]["test_gt"] for r in task_records)

        cp, cr, cf1 = _prf(comb_tp, comb_fp, comb_fn)
        fp_, fr_, ff1 = _prf(file_tp, file_fp, file_fn)
        sp, sr, sf1 = _prf(site_tp, site_fp, site_fn)
        macro_comb_f1 = round(sum(r[arm_key]["grade"]["combined_f1"] for r in task_records) / n, 6) if n else 0.0
        macro_file_f1 = round(sum(r[arm_key]["grade"]["file_f1"] for r in task_records) / n, 6) if n else 0.0

        tot_calls = sum(r[arm_key]["tool_calls"] for r in task_records)
        tot_bytes = sum(r[arm_key]["stdout_bytes"] for r in task_records)
        tot_toks = sum(r[arm_key]["context_tokens"] for r in task_records)
        lats = [float(r[arm_key]["wall_ms"]) for r in task_records]
        snr = round(comb_tp / (tot_toks / 1000.0), 2) if tot_toks > 0 else 0.0

        out: dict[str, Any] = {
            "tasks": n,
            "combined_tp": comb_tp,
            "combined_fp": comb_fp,
            "combined_fn": comb_fn,
            "combined_micro_precision": cp,
            "combined_micro_recall": cr,
            "combined_micro_f1": cf1,
            "combined_macro_f1": macro_comb_f1,
            "file_micro_precision": fp_,
            "file_micro_recall": fr_,
            "file_micro_f1": ff1,
            "file_macro_f1": macro_file_f1,
            "site_micro_precision": sp,
            "site_micro_recall": sr,
            "site_micro_f1": sf1,
            "test_recall": round(test_tp / test_gt, 6) if test_gt > 0 else None,
            "test_tp": test_tp,
            "test_gt": test_gt,
            "total_tool_calls": tot_calls,
            "mean_tool_calls": round(tot_calls / n, 2) if n else 0.0,
            "total_stdout_bytes": tot_bytes,
            "total_context_tokens": tot_toks,
            "mean_context_tokens": round(tot_toks / n, 1) if n else 0.0,
            "snr_tp_per_1k_tok": snr,
            "wall_ms": {
                "p50": percentile(lats, 50),
                "p95": percentile(lats, 95),
                "mean": round(sum(lats) / n, 2) if n else 0.0,
                "total": round(sum(lats), 2),
            },
        }
        if arm_key == "rsym_agent":
            out["contract_valid_tasks"] = sum(1 for r in task_records if r[arm_key].get("contract_valid"))
            out["fallback_calls"] = sum(int(r[arm_key].get("fallback_calls", 0)) for r in task_records)
        return out

    arm_a = agg_arm("rg_read")
    arm_b = agg_arm("rsym_agent")
    tok_red = (
        round((arm_a["total_context_tokens"] - arm_b["total_context_tokens"]) / arm_a["total_context_tokens"], 6)
        if arm_a["total_context_tokens"] > 0
        else 0.0
    )
    call_red = (
        round((arm_a["total_tool_calls"] - arm_b["total_tool_calls"]) / arm_a["total_tool_calls"], 6)
        if arm_a["total_tool_calls"] > 0
        else 0.0
    )
    snr_mult = round(arm_b["snr_tp_per_1k_tok"] / arm_a["snr_tp_per_1k_tok"], 2) if arm_a["snr_tp_per_1k_tok"] > 0 else 0.0

    by_workflow: dict[str, Any] = {}
    for wf in WORKFLOW_ORDER:
        sub = [r for r in task_records if r["workflow"] == wf]
        if sub:
            sa = _aggregate_protocol_runs_flat(sub, "rg_read")
            sb = _aggregate_protocol_runs_flat(sub, "rsym_agent")
            by_workflow[wf] = {
                "tasks": len(sub),
                "rg_read": sa,
                "rsym_agent": sb,
                "token_reduction_pct": (
                    round((sa["total_context_tokens"] - sb["total_context_tokens"]) / sa["total_context_tokens"], 6)
                    if sa["total_context_tokens"] > 0
                    else 0.0
                ),
                "tool_call_reduction_pct": (
                    round((sa["total_tool_calls"] - sb["total_tool_calls"]) / sa["total_tool_calls"], 6)
                    if sa["total_tool_calls"] > 0
                    else 0.0
                ),
                "f1_delta_pp": round((sb["combined_micro_f1"] - sa["combined_micro_f1"]) * 100.0, 2),
                "file_f1_delta_pp": round((sb["file_micro_f1"] - sa["file_micro_f1"]) * 100.0, 2),
            }

    return {
        "tasks": len(task_records),
        "rg_read": arm_a,
        "rsym_agent": arm_b,
        "token_reduction_pct": tok_red,
        "tool_call_reduction_pct": call_red,
        "snr_multiplier_vs_rg": snr_mult,
        "combined_f1_delta_pp": round((arm_b["combined_micro_f1"] - arm_a["combined_micro_f1"]) * 100.0, 2),
        "file_f1_delta_pp": round((arm_b["file_micro_f1"] - arm_a["file_micro_f1"]) * 100.0, 2),
        "by_workflow": by_workflow,
    }


def _aggregate_protocol_runs_flat(sub: list[dict[str, Any]], arm_key: str) -> dict[str, Any]:
    n = len(sub)
    ctp = sum(r[arm_key]["grade"]["combined_tp"] for r in sub)
    cfp = sum(r[arm_key]["grade"]["combined_fp"] for r in sub)
    cfn = sum(r[arm_key]["grade"]["combined_fn"] for r in sub)
    ftp = sum(r[arm_key]["grade"]["file_tp"] for r in sub)
    ffp = sum(r[arm_key]["grade"]["file_fp"] for r in sub)
    ffn = sum(r[arm_key]["grade"]["file_fn"] for r in sub)
    _, _, cf1 = _prf(ctp, cfp, cfn)
    _, _, ff1 = _prf(ftp, ffp, ffn)
    toks = sum(r[arm_key]["context_tokens"] for r in sub)
    calls = sum(r[arm_key]["tool_calls"] for r in sub)
    wall = round(sum(r[arm_key]["wall_ms"] for r in sub) / n, 2) if n else 0.0
    return {
        "combined_micro_f1": cf1,
        "file_micro_f1": ff1,
        "total_tool_calls": calls,
        "mean_tool_calls": round(calls / n, 2) if n else 0.0,
        "total_context_tokens": toks,
        "mean_context_tokens": round(toks / n, 1) if n else 0.0,
        "mean_wall_ms": wall,
    }


def _aggregate_live_runs(task_records: list[dict[str, Any]], active_arms: list[str]) -> dict[str, Any]:
    def agg_arm(arm_key: str) -> dict[str, Any]:
        n = len(task_records)
        ctp = sum(r[arm_key]["grade"]["combined_tp"] for r in task_records)
        cfp = sum(r[arm_key]["grade"]["combined_fp"] for r in task_records)
        cfn = sum(r[arm_key]["grade"]["combined_fn"] for r in task_records)
        ftp = sum(r[arm_key]["grade"]["file_tp"] for r in task_records)
        ffp = sum(r[arm_key]["grade"]["file_fp"] for r in task_records)
        ffn = sum(r[arm_key]["grade"]["file_fn"] for r in task_records)
        ttp = sum(r[arm_key]["grade"]["test_tp"] for r in task_records)
        tgt = sum(r[arm_key]["grade"]["test_gt"] for r in task_records)
        cp, cr, cf1 = _prf(ctp, cfp, cfn)
        fp_, fr_, ff1 = _prf(ftp, ffp, ffn)
        macro_cf1 = round(sum(r[arm_key]["grade"]["combined_f1"] for r in task_records) / n, 6) if n else 0.0
        macro_ff1 = round(sum(r[arm_key]["grade"]["file_f1"] for r in task_records) / n, 6) if n else 0.0

        turns = sum(int(r[arm_key]["llm_turns"]) for r in task_records)
        cmd_ev = sum(int(r[arm_key]["cli_cmd_events"]) for r in task_records)
        shell_c = sum(int(r[arm_key].get("shell_calls", r[arm_key]["shim_tool_calls"])) for r in task_records)
        shim_calls = sum(int(r[arm_key]["shim_tool_calls"]) for r in task_records)
        rsym_c = sum(int(r[arm_key]["rsym_calls"]) for r in task_records)
        rg_c = sum(int(r[arm_key]["rg_calls"]) for r in task_records)
        read_c = sum(int(r[arm_key]["read_calls"]) for r in task_records)
        in_tok = sum(int(r[arm_key]["input_tokens"]) for r in task_records)
        cached_tok = sum(int(r[arm_key]["cached_input_tokens"]) for r in task_records)
        uncached_tok = sum(int(r[arm_key]["uncached_input_tokens"]) for r in task_records)
        out_tok = sum(int(r[arm_key]["output_tokens"]) for r in task_records)
        tot_tok = sum(int(r[arm_key]["total_llm_tokens"]) for r in task_records)
        tool_bytes = sum(int(r[arm_key]["tool_stdout_bytes"]) for r in task_records)
        walls = [float(r[arm_key]["wall_ms"]) for r in task_records]
        valid_n = sum(1 for r in task_records if r[arm_key].get("valid_output"))
        leaks = sum(1 for r in task_records if r[arm_key].get("leakage_detected"))

        return {
            "tasks": n,
            "valid_outputs": valid_n,
            "leakage_count": leaks,
            "combined_tp": ctp,
            "combined_fp": cfp,
            "combined_fn": cfn,
            "combined_micro_precision": cp,
            "combined_micro_recall": cr,
            "combined_micro_f1": cf1,
            "combined_macro_f1": macro_cf1,
            "file_micro_precision": fp_,
            "file_micro_recall": fr_,
            "file_micro_f1": ff1,
            "file_macro_f1": macro_ff1,
            "test_recall": round(ttp / tgt, 6) if tgt > 0 else None,
            "total_llm_turns": turns,
            "mean_llm_turns": round(turns / n, 2) if n else 0.0,
            "total_cli_cmd_events": cmd_ev,
            "total_shell_calls": shell_c,
            "total_shim_tool_calls": shim_calls,
            "rsym_calls": rsym_c,
            "rg_calls": rg_c,
            "read_calls": read_c,
            "total_tool_stdout_bytes": tool_bytes,
            "total_input_tokens": in_tok,
            "total_cached_input_tokens": cached_tok,
            "total_uncached_input_tokens": uncached_tok,
            "total_output_tokens": out_tok,
            "total_llm_tokens": tot_tok,
            "mean_llm_tokens": round(tot_tok / n, 1) if n else 0.0,
            "wall_ms": {
                "p50": percentile(walls, 50),
                "p95": percentile(walls, 95),
                "mean": round(sum(walls) / n, 2) if n else 0.0,
                "total": round(sum(walls), 2),
            },
        }

    first_arm = active_arms[0] if active_arms else "rg_read"
    summary: dict[str, Any] = {
        "tasks": len(task_records),
        "arms": list(active_arms),
        "driver": task_records[0][first_arm]["driver"] if task_records else "none",
        "model": task_records[0][first_arm]["model"] if task_records else "unknown",
    }
    for ak in active_arms:
        summary[ak] = agg_arm(ak)

    def _rel_red(base: float, cand: float) -> float:
        return round((base - cand) / base, 6) if base > 0 else 0.0

    arm_a = summary.get("rg_read")
    arm_b = summary.get("rsym_agent")
    if arm_a and arm_b:
        summary["llm_token_reduction_pct"] = _rel_red(arm_a["total_llm_tokens"], arm_b["total_llm_tokens"])
        summary["uncached_input_reduction_pct"] = _rel_red(
            arm_a["total_uncached_input_tokens"], arm_b["total_uncached_input_tokens"]
        )
        summary["tool_stdout_reduction_pct"] = _rel_red(
            arm_a["total_tool_stdout_bytes"], arm_b["total_tool_stdout_bytes"]
        )
        summary["wall_time_reduction_pct"] = _rel_red(arm_a["wall_ms"]["total"], arm_b["wall_ms"]["total"])
        summary["combined_f1_delta_pp"] = round((arm_b["combined_micro_f1"] - arm_a["combined_micro_f1"]) * 100.0, 2)
        summary["file_f1_delta_pp"] = round((arm_b["file_micro_f1"] - arm_a["file_micro_f1"]) * 100.0, 2)
    return summary


def _select_stratified_slice(tasks: list[MultiStepTask], max_tasks: int) -> list[MultiStepTask]:
    """
    Select an even stratified subset across BOTH workflow categories AND repositories
    when `max_tasks > 0`, so e.g. `--max-tasks 4` covers all 4 workflows and all 4 repos.
    """
    if max_tasks <= 0 or max_tasks >= len(tasks):
        return list(tasks)
    by_wf: dict[str, list[MultiStepTask]] = defaultdict(list)
    for t in tasks:
        by_wf[t.workflow].append(t)
    picked: list[MultiStepTask] = []
    picked_ids: set[str] = set()
    repo_counts: dict[str, int] = defaultdict(int)
    while len(picked) < max_tasks:
        added = False
        for wf in WORKFLOW_ORDER:
            if len(picked) >= max_tasks:
                break
            rem = [t for t in by_wf.get(wf, []) if t.task_id not in picked_ids]
            if not rem:
                continue
            # Prefer a repo with the fewest already-picked tasks (deterministic tie-break by task_id)
            rem.sort(key=lambda t: (repo_counts[t.repo_name], t.task_id))
            chosen = rem[0]
            picked.append(chosen)
            picked_ids.add(chosen.task_id)
            repo_counts[chosen.repo_name] += 1
            added = True
        if not added:
            break
    return picked


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _parse_arms_arg(raw: str) -> list[str]:
    aliases = {
        "rg": "rg_read",
        "rg_read": "rg_read",
        "rsym_cli": "rsym_agent",
        "rsym_agent": "rsym_agent",
        "cli": "rsym_agent",
    }
    out: list[str] = []
    for tok in raw.split(","):
        k = tok.strip().lower()
        if not k:
            continue
        if k not in aliases:
            sys.exit(f"Invalid arm {tok!r} in --arms (expected rg, rsym_cli)")
        canon = aliases[k]
        if canon not in out:
            out.append(canon)
    if not out:
        sys.exit("--arms must specify at least one arm")
    return out


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="End-to-End Coding Agent A/B Evaluation (`rg` + Read vs `rsym` CLI)"
    )
    ap.add_argument(
        "--mode",
        choices=["protocol-replay", "live-llm", "both"],
        default="protocol-replay",
        help="Execution mode: protocol-replay, live-llm, or both (protocol+live)",
    )
    ap.add_argument(
        "--arms",
        default="rg,rsym_cli",
        help="Comma-separated live-llm arms to run (subset of rg,rsym_cli; default: rg,rsym_cli)",
    )
    ap.add_argument(
        "--corpus",
        choices=["dev", "holdout"],
        default="dev",
        help="Task corpus: 12-task Dev suite (default) or isolated 3-task Holdout suite (`tower-0.5.3`)",
    )
    ap.add_argument(
        "--driver",
        choices=["codex", "gemini"],
        default="codex",
        help="Live LLM CLI driver for `--mode live-llm` / `--mode both` (default: codex)",
    )
    ap.add_argument("--model", default=None, help="Optional pinned model name passed to live LLM CLI")
    ap.add_argument(
        "--reasoning-effort",
        default=None,
        help="Optional reasoning effort passed identically to all arms (codex: low|medium|high|max)",
    )
    ap.add_argument(
        "--max-tasks",
        type=int,
        default=0,
        help="Optional stratified task cap for `--mode live-llm` (0 = all tasks; e.g. 4 covers all 4 workflows & 4 repos)",
    )
    ap.add_argument(
        "--max-wall-sec",
        type=int,
        default=180,
        help="Per-task wall-clock timeout in seconds for each live LLM arm (default: 180)",
    )
    ap.add_argument("--bin-dir", default=None, help="Directory containing `rsym` release binary")
    ap.add_argument("--rsym-bin", default=DEFAULT_RSYM_BIN)
    ap.add_argument("--ra-bin", default=DEFAULT_RA_BIN)
    ap.add_argument("--scip-cache", default=None)
    ap.add_argument("--worlds-dir", default=None)
    ap.add_argument("--cache-dir", default=None, help="Optional CAS shards cache dir (defaults to $RSYM_CACHE_DIR)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-bytes", type=int, default=DEFAULT_MAX_BYTES)
    ap.add_argument("--no-refresh-stale", action="store_true", help="Do not regenerate stale .scip caches")
    ap.add_argument("--force-reindex", action="store_true", help="Force re-indexing rsym worlds")
    ap.add_argument("--output", default=DEFAULT_OUT_PATH)
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    is_holdout = args.corpus == "holdout"
    if args.scip_cache is None:
        args.scip_cache = HOLDOUT_SCIP_CACHE if is_holdout else DEFAULT_SCIP_CACHE
    if args.worlds_dir is None:
        args.worlds_dir = HOLDOUT_WORLDS_DIR if is_holdout else DEFAULT_WORLDS_DIR
    if args.bin_dir:
        args.rsym_bin = os.path.join(os.path.abspath(args.bin_dir), "rsym")
    if not os.path.isfile(args.rsym_bin):
        sys.exit(f"rsym binary not found: {args.rsym_bin}")

    rsym_ver = subprocess.check_output([args.rsym_bin, "--version"], text=True).strip()
    rg_ver = subprocess.check_output(["rg", "--version"], text=True).splitlines()[0].strip()

    plan = HOLDOUT_TASK_PLAN if is_holdout else DEV_TASK_PLAN
    repo_lookup = {r["name"]: r for r in (HOLDOUT_REPOS if is_holdout else DEFAULT_REPOS)}
    workflows_by_repo: dict[str, list[str]] = defaultdict(list)
    for wf, rname in plan:
        workflows_by_repo[rname].append(wf)

    t_start = time.perf_counter()
    all_tasks: list[MultiStepTask] = []
    worlds_by_repo: dict[str, str] = {}

    for rname, wfs in workflows_by_repo.items():
        spec = repo_lookup.get(rname)
        if not spec or not os.path.isdir(spec["path"]):
            print(f"[warn] skipping missing repo {rname}", flush=True)
            continue
        scip_path = ensure_scip_index(
            rname,
            spec["path"],
            args.scip_cache,
            args.ra_bin,
            generate_missing=False,
            refresh_stale=not args.no_refresh_stale,
        )
        gt = build_ground_truth(rname, spec["path"], scip_path)
        wpath, _ = ensure_rsym_world(
            rname,
            spec["path"],
            args.worlds_dir,
            args.rsym_bin,
            force_reindex=args.force_reindex,
        )
        worlds_by_repo[rname] = wpath
        curated = curate_tasks_for_repo(spec, wfs, gt, seed=args.seed)
        all_tasks.extend(curated)
        print(
            f"[curate] {rname}: curated {len(curated)}/{len(wfs)} tasks ({', '.join(t.workflow for t in curated)})",
            flush=True,
        )

    # Stable ordering by workflow then repo
    wf_rank = {wf: i for i, wf in enumerate(WORKFLOW_ORDER)}
    all_tasks.sort(key=lambda t: (wf_rank.get(t.workflow, 99), t.repo_name, t.task_id))

    if not all_tasks:
        sys.exit("No tasks curated; check corpus paths and .scip cache.")

    protocol_block: dict[str, Any] | None = None
    live_block: dict[str, Any] | None = None
    active_arms = _parse_arms_arg(args.arms)
    effective_cache_dir = args.cache_dir or os.environ.get("RSYM_CACHE_DIR") or None

    # --- Mode 1: Protocol Replay ---
    if args.mode in ("protocol-replay", "both"):
        print(f"\n=== Running Protocol-Replay A/B ({len(all_tasks)} tasks) ===", flush=True)
        pr_records: list[dict[str, Any]] = []
        for task in all_tasks:
            arm_a = run_protocol_arm_a(task)
            arm_b = run_protocol_arm_b(task, args.rsym_bin, worlds_by_repo[task.repo_name], max_bytes=args.max_bytes)
            tok_red = (
                round((arm_a["context_tokens"] - arm_b["context_tokens"]) / arm_a["context_tokens"], 4)
                if arm_a["context_tokens"] > 0
                else 0.0
            )
            print(
                f"  [{task.workflow:19s}] {task.task_id:45s} | "
                f"A(rg): F1={arm_a['grade']['combined_f1']*100:5.1f}% FileF1={arm_a['grade']['file_f1']*100:5.1f}% "
                f"calls={arm_a['tool_calls']:2d} tok={arm_a['context_tokens']:6d} | "
                f"B(rsym): F1={arm_b['grade']['combined_f1']*100:5.1f}% FileF1={arm_b['grade']['file_f1']*100:5.1f}% "
                f"calls={arm_b['tool_calls']:2d} tok={arm_b['context_tokens']:5d} (red={tok_red*100:+5.1f}%)",
                flush=True,
            )
            pr_records.append(
                {
                    "task_id": task.task_id,
                    "workflow": task.workflow,
                    "repo": task.repo_name,
                    "tier": task.repo_tier,
                    "gt_counts": {
                        "def_sites": len(task.gt_def_sites),
                        "affected_files": len(task.gt_affected_files),
                        "target_sites": len(task.gt_target_sites),
                        "impacted_tests": len(task.gt_impacted_tests),
                    },
                    "metadata": task.metadata,
                    "rg_read": arm_a,
                    "rsym_agent": arm_b,
                }
            )
        pr_summary = _aggregate_protocol_runs(pr_records)
        print(
            f"\n[Protocol-Replay Summary ({pr_summary['tasks']} tasks)]: "
            f"Arm A(rg+read) F1={pr_summary['rg_read']['combined_micro_f1']*100:.1f}% "
            f"(FileF1={pr_summary['rg_read']['file_micro_f1']*100:.1f}%, calls={pr_summary['rg_read']['total_tool_calls']}, "
            f"tok={pr_summary['rg_read']['total_context_tokens']:,}) vs "
            f"Arm B(rsym) F1={pr_summary['rsym_agent']['combined_micro_f1']*100:.1f}% "
            f"(FileF1={pr_summary['rsym_agent']['file_micro_f1']*100:.1f}%, calls={pr_summary['rsym_agent']['total_tool_calls']}, "
            f"tok={pr_summary['rsym_agent']['total_context_tokens']:,}) | "
            f"Token Red={pr_summary['token_reduction_pct']*100:+.1f}%, "
            f"Call Red={pr_summary['tool_call_reduction_pct']*100:+.1f}%, "
            f"SNR={pr_summary['snr_multiplier_vs_rg']:.2f}x",
            flush=True,
        )
        protocol_block = {
            "summary": pr_summary,
            "tasks": pr_records,
        }

    # --- Mode 2: Live LLM A/B ---
    if args.mode in ("live-llm", "both"):
        live_tasks = _select_stratified_slice(all_tasks, args.max_tasks)
        print(
            f"\n=== Running Live-LLM A/B ({len(live_tasks)}/{len(all_tasks)} tasks, "
            f"arms={','.join(active_arms)}, driver={args.driver}, model={args.model or 'default'}) ===",
            flush=True,
        )
        live_records: list[dict[str, Any]] = []
        verified_arms: set[str] = set()
        for task in live_tasks:
            print(f"  -> Task {task.task_id} ({task.workflow})", flush=True)
            rec: dict[str, Any] = {
                "task_id": task.task_id,
                "workflow": task.workflow,
                "repo": task.repo_name,
                "tier": task.repo_tier,
                "gt_counts": {
                    "def_sites": len(task.gt_def_sites),
                    "affected_files": len(task.gt_affected_files),
                    "target_sites": len(task.gt_target_sites),
                    "impacted_tests": len(task.gt_impacted_tests),
                },
            }
            for arm in active_arms:
                res = run_live_llm_arm(
                    task,
                    arm=arm,
                    driver=args.driver,
                    model=args.model,
                    rsym_bin=args.rsym_bin,
                    world_path=worlds_by_repo[task.repo_name],
                    timeout_sec=args.max_wall_sec,
                    reasoning_effort=args.reasoning_effort,
                    cache_dir=effective_cache_dir,
                    verify_env=(arm not in verified_arms),
                )
                verified_arms.add(arm)
                rec[arm] = res
                lbl = {"rg_read": "A(rg)   ", "rsym_agent": "B(cli)  "}[arm]
                if arm == "rsym_agent":
                    call_desc = f"cmds={res['shell_calls']}(rsym={res['rsym_calls']},rg={res['rg_calls']},rd={res['read_calls']})"
                else:
                    call_desc = f"cmds={res['shell_calls']}(rg={res['rg_calls']},rd={res['read_calls']})"
                print(
                    f"     {lbl}: F1={res['grade']['combined_f1']*100:5.1f}% FileF1={res['grade']['file_f1']*100:5.1f}% "
                    f"turns={res['llm_turns']:2d} {call_desc} "
                    f"tok={res['total_llm_tokens']:7d} toolB={res['tool_stdout_bytes']:6d} wall={res['wall_ms']/1000:.1f}s",
                    flush=True,
                )
            live_records.append(rec)

        live_summary = _aggregate_live_runs(live_records, active_arms)
        parts = []
        for ak, short in (("rg_read", "A(rg)"), ("rsym_agent", "B(cli)")):
            if ak in live_summary:
                a = live_summary[ak]
                parts.append(
                    f"{short} F1={a['combined_micro_f1']*100:.1f}% (FileF1={a['file_micro_f1']*100:.1f}%, "
                    f"tok={a['total_llm_tokens']:,}, toolB={a['total_tool_stdout_bytes']:,}, wall={a['wall_ms']['total']/1000:.1f}s)"
                )
        print(
            f"\n[Live-LLM Summary ({live_summary['tasks']} tasks, {live_summary['driver']}/{live_summary['model']})]: "
            + " | ".join(parts),
            flush=True,
        )
        live_block = {
            "summary": live_summary,
            "tasks": live_records,
        }

    if live_block is None and args.mode == "protocol-replay" and os.path.isfile(args.output):
        try:
            with open(args.output, "r", encoding="utf-8") as prev_fh:
                prev_payload = json.load(prev_fh)
            prev_live = prev_payload.get("live_llm") if isinstance(prev_payload, dict) else None
            if isinstance(prev_live, dict) and prev_live.get("summary"):
                def _strip_legacy_arms(obj: Any) -> Any:
                    if isinstance(obj, dict):
                        return {
                            k: _strip_legacy_arms(v)
                            for k, v in obj.items()
                            if k != "rsym_mcp" and "mcp" not in k.lower()
                        }
                    if isinstance(obj, list):
                        return [_strip_legacy_arms(x) for x in obj if x != "rsym_mcp"]
                    return obj

                live_block = _strip_legacy_arms(prev_live)
        except (OSError, ValueError):
            pass

    payload = {
        "schema_version": 2,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "platform": f"{platform.system().lower()}_{platform.machine().lower()}",
        "corpus": args.corpus,
        "rsym_version": rsym_ver,
        "rsym_bin": sanitize_output_path(args.rsym_bin),
        "rg_version": rg_ver,
        "config": {
            "mode": args.mode,
            "arms": active_arms if args.mode in ("live-llm", "both") else None,
            "corpus": args.corpus,
            "driver": args.driver if args.mode in ("live-llm", "both") else None,
            "model": args.model,
            "reasoning_effort": args.reasoning_effort,
            "seed": args.seed,
            "max_bytes": args.max_bytes,
            "max_tasks": args.max_tasks,
            "max_wall_sec": args.max_wall_sec,
        },
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "protocol_replay": protocol_block,
        "live_llm": live_block,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(sanitize_json_payload(payload), fh, indent=2)
    print(f"\nWrote E2E Agent A/B report to {args.output} ({payload['elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
