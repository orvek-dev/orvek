#!/usr/bin/env python3
"""
Exam 3: Incomplete / Broken Syntax-Tree & Live `DirtyOverlay` Typing Benchmark.

Evaluates `rsym-lsp` interactive capabilities (`completion`, `signatureHelp`, `hover`,
`definition`) on real production Rust repositories under 8 realistic mid-typing
broken-syntax and unsaved `DirtyOverlay` scenarios (strictly read-only on disk;
SHA-256 verified before and after):

  1. `unclosed_brace_dot`        — unclosed `if true {` + trailing `expr.` -> completion
  2. `unclosed_paren_dot`        — unclosed `let __rsym_wip = (` + trailing `expr.` -> completion
  3. `incomplete_path_unclosed`  — unclosed `if true {` + trailing `Type::` -> completion
  4. `incomplete_call_sighelp`   — truncated multi-arg call `callee(arg0, ` (unclosed `(`) -> signatureHelp
  5. `incomplete_match_hover_def`— unclosed `match scrutinee {` -> hover & definition on scrutinee
  6. `preceding_syntax_error`    — broken statement `let __rsym_broken = foo(1 + ;` directly above cursor -> def / hover / completion
  7. `dirty_overlay_unsaved_live`— unsaved `DirtyOverlay` new struct/impl/fn + broken mid-typing -> completion / sigHelp / hover / def
  8. `broken_closure_and_if_let` — unclosed closure `.iter().map(|s| s.`, unclosed `if let`, and preceding type error + chained dot -> completion

Measures:
  - Zero crashes / panics / JSON-RPC errors
  - Absolute recovery rate AND retention vs clean-buffer baseline
  - Latency P50 / P95 (ms) & peak LSP Physical / RSS memory (MiB)
  - Top concrete failure diagnostics per scenario for targeted optimization.

Usage:
  RUSTUP_TOOLCHAIN=1.100.1 python3 bench/broken_syntax_bench.py --bin-dir target/release
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BENCH_DIR = str(Path(__file__).resolve().parent)
REPO_ROOT = str(Path(__file__).resolve().parent.parent)
sys.path.insert(0, BENCH_DIR)

from masked_completion import (  # noqa: E402
    CompletionSite,
    discover_workspace_rs_files,
    rank_completion_items,
    scan_file_completion_sites,
)
from parity_vs_ra import (  # noqa: E402
    GenericLspClient,
    file_uri,
    measure_pid_memory,
    percentile,
    uri_to_realpath,
)
from scip_parity import (  # noqa: E402
    DEFAULT_CORPORA_DIR,
    DEFAULT_WORLDS_DIR,
    ensure_rsym_world,
    make_repo_rng,
    sanitize_json_payload,
    toolchain_env,
)

DEFAULT_OUT_PATH = os.path.join(REPO_ROOT, "bench", "results", "broken_syntax_bench.json")

DEFAULT_BENCH_REPOS = [
    {"name": "rsym", "path": REPO_ROOT, "tier": "L1"},
    {"name": "ripgrep-14.1.1", "path": os.path.join(DEFAULT_CORPORA_DIR, "ripgrep-14.1.1"), "tier": "L2"},
]

IDENT_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\b")
CALL_RE = re.compile(r"(?:^|[^A-Za-z0-9_])([a-z_][A-Za-z0-9_]{2,})\s*\(([^()\[\]{}!\"'\n]{1,60}),\s*([^()\[\]{}!\"'\n]{1,60})\)")
MATCH_RE = re.compile(r"^(\s*(?:let\s+[A-Za-z0-9_]+\s*=\s*|return\s+)?)match\s+(&?(?:mut\s+)?)([a-z_][A-Za-z0-9_]*)\s*\{")
FN_HEADER_RE = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?fn\s+[a-z_][A-Za-z0-9_]*")

RUST_KW = frozenset({
    "as", "async", "await", "break", "const", "continue", "crate", "dyn", "else", "enum",
    "extern", "false", "fn", "for", "if", "impl", "in", "let", "loop", "match", "mod",
    "move", "mut", "pub", "ref", "return", "self", "Self", "static", "struct", "super",
    "trait", "true", "type", "unsafe", "use", "where", "while",
})


def utf16_col(line: str, char_idx: int) -> int:
    return len(line[:char_idx].encode("utf-16-le")) // 2


def full_doc_change(client: GenericLspClient, uri: str, ver: int, text: str) -> int:
    ver += 1
    client.notify(
        "textDocument/didChange",
        {
            "textDocument": {"uri": uri, "version": ver},
            "contentChanges": [{"text": text}],
        },
    )
    return ver


def is_stmt_line(line: str) -> bool:
    """Heuristic for an inner-function statement line safe for inserting a broken prefix line."""
    s = line.lstrip()
    indent = len(line) - len(s)
    if indent < 4 or not s:
        return False
    if s.startswith(("//", "/*", "*", "#", "pub ", "fn ", "struct ", "enum ", "trait ", "impl ", "use ", "mod ", "where ", ".", "}", ")", "]")):
        return False
    return s.startswith(("let ", "if ", "return ", "self.", "match ", "for ", "while ")) or (
        re.match(r"^[a-z_][A-Za-z0-9_]*\.", s) is not None
    )


def find_enclosing_fn_line(lines: list[str], line_idx: int) -> int | None:
    """Walk upward to check we are likely inside a function body (not at module top-level)."""
    for i in range(line_idx, max(-1, line_idx - 120), -1):
        if FN_HEADER_RE.match(lines[i]):
            return i
    return None


def hover_non_empty(resp: dict[str, Any]) -> bool:
    res = resp.get("result")
    if not isinstance(res, dict):
        return False
    contents = res.get("contents")
    if isinstance(contents, dict):
        return bool(str(contents.get("value", "")).strip())
    if isinstance(contents, str):
        return bool(contents.strip())
    if isinstance(contents, list):
        return any(bool(str(x).strip()) for x in contents)
    return False


def def_targets(resp: dict[str, Any]) -> list[tuple[str, int]]:
    res = resp.get("result")
    if res is None:
        return []
    items = res if isinstance(res, list) else [res]
    out: list[tuple[str, int]] = []
    for it in items:
        if not isinstance(it, dict):
            continue
        uri = it.get("targetUri") or it.get("uri")
        rng = it.get("targetSelectionRange") or it.get("targetRange") or it.get("range")
        if uri and isinstance(rng, dict):
            st = rng.get("start") or {}
            out.append((uri_to_realpath(uri), int(st.get("line", -1))))
    return out


def sighelp_ok(resp: dict[str, Any], callee: str, expected_param: int) -> tuple[bool, bool, str]:
    """Return (has_sig, param_matched, label)."""
    res = resp.get("result")
    if not isinstance(res, dict):
        return False, False, ""
    sigs = res.get("signatures") or []
    if not sigs or not isinstance(sigs[0], dict):
        return False, False, ""
    active_sig = int(res.get("activeSignature") or 0)
    if 0 <= active_sig < len(sigs) and isinstance(sigs[active_sig], dict):
        sig = sigs[active_sig]
    else:
        sig = sigs[0]
    label = str(sig.get("label", ""))
    active_param = res.get("activeParameter")
    if active_param is None:
        active_param = sig.get("activeParameter")
    callee_ok = callee in label
    param_ok = (active_param == expected_param)
    return callee_ok, (callee_ok and param_ok), label


def collect_call_sites(rs_files: list[tuple[str, str]], rng, limit: int) -> list[dict[str, Any]]:
    """Sample real multi-argument function/method call sites inside function bodies."""
    cands: list[dict[str, Any]] = []
    for rp, rel in rs_files:
        try:
            src = open(rp, "r", encoding="utf-8", errors="replace").read()
        except OSError:
            continue
        lines = src.splitlines()
        for ln, line in enumerate(lines):
            s = line.lstrip()
            if len(line) - len(s) < 4 or s.startswith(("//", "/*", "*", "#", "fn ", "pub ", "struct ", "enum ", "impl ", "use ")):
                continue
            if "macro_rules!" in line or "!" in line.split("(")[0]:
                continue
            m = CALL_RE.search(line)
            if not m:
                continue
            callee = m.group(1)
            if callee in RUST_KW or callee in ("Some", "Ok", "Err", "vec", "format", "println", "eprintln", "assert", "assert_eq", "matches"):
                continue
            if find_enclosing_fn_line(lines, ln) is None:
                continue
            # Ensure this isn't a fn definition or closure header
            prefix = line[: m.start(1)]
            if re.search(r"\b(fn|struct|enum|trait|type)\s+$", prefix):
                continue
            # Offset right after first comma
            open_paren = line.find("(", m.end(1))
            comma_pos = line.find(",", open_paren + 1)
            if open_paren < 0 or comma_pos < 0:
                continue
            cands.append({
                "realpath": rp,
                "rel_path": rel,
                "line_0": ln,
                "callee": callee,
                "open_paren_char": open_paren,
                "comma_char": comma_pos,
                "line_text": line,
            })
    rng.shuffle(cands)
    # Cap per file and per callee for diversity
    picked: list[dict[str, Any]] = []
    per_file: dict[str, int] = defaultdict(int)
    per_callee: dict[str, int] = defaultdict(int)
    for c in cands:
        if len(picked) >= limit:
            break
        if per_file[c["rel_path"]] >= 3 or per_callee[c["callee"]] >= 3:
            continue
        per_file[c["rel_path"]] += 1
        per_callee[c["callee"]] += 1
        picked.append(c)
    return picked


def collect_match_sites(rs_files: list[tuple[str, str]], rng, limit: int) -> list[dict[str, Any]]:
    """Sample real `match ident { ... }` blocks inside function bodies."""
    cands: list[dict[str, Any]] = []
    for rp, rel in rs_files:
        try:
            src = open(rp, "r", encoding="utf-8", errors="replace").read()
        except OSError:
            continue
        lines = src.splitlines()
        for ln, line in enumerate(lines):
            m = MATCH_RE.match(line)
            if not m:
                continue
            scrut = m.group(3)
            if scrut in RUST_KW:
                continue
            if find_enclosing_fn_line(lines, ln) is None:
                continue
            # Find matching closing brace within 80 lines so we can cleanly corrupt/remove it
            depth = 0
            close_ln = None
            for j in range(ln, min(len(lines), ln + 80)):
                for ch in lines[j]:
                    if ch == "{":
                        depth += 1
                    elif ch == "}":
                        depth -= 1
                        if depth == 0:
                            close_ln = j
                            break
                if close_ln is not None:
                    break
            if close_ln is None or close_ln == ln:
                continue
            cands.append({
                "realpath": rp,
                "rel_path": rel,
                "line_0": ln,
                "close_line_0": close_ln,
                "scrutinee": scrut,
                "scrut_char": m.start(3),
                "brace_char": line.rfind("{"),
                "line_text": line,
            })
    rng.shuffle(cands)
    picked: list[dict[str, Any]] = []
    per_file: dict[str, int] = defaultdict(int)
    for c in cands:
        if len(picked) >= limit:
            break
        if per_file[c["rel_path"]] >= 3:
            continue
        per_file[c["rel_path"]] += 1
        picked.append(c)
    return picked


def run_repo_broken_syntax(
    repo_name: str,
    repo_path: str,
    world_path: str,
    lsp_bin: str,
    per_scenario: int,
    seed: int,
) -> dict[str, Any]:
    rng = make_repo_rng(seed, repo_name, "broken_syntax_exam3")
    rs_files = discover_workspace_rs_files(repo_path, include_examples=False)

    # Scan completion sites and filter to inner-function statement lines for realistic edits
    dot_stmt_sites: list[CompletionSite] = []
    path_stmt_sites: list[CompletionSite] = []
    file_lines_cache: dict[str, list[str]] = {}
    for rp, rel in rs_files:
        try:
            src = open(rp, "r", encoding="utf-8", errors="replace").read()
        except OSError:
            continue
        lines = src.splitlines()
        file_lines_cache[rp] = lines
        for site in scan_file_completion_sites(rp, rel):
            if site.line_0 >= len(lines):
                continue
            line = lines[site.line_0]
            if not is_stmt_line(line):
                continue
            if find_enclosing_fn_line(lines, site.line_0) is None:
                continue
            if site.kind == "dot":
                dot_stmt_sites.append(site)
            else:
                path_stmt_sites.append(site)

    rng.shuffle(dot_stmt_sites)
    rng.shuffle(path_stmt_sites)

    def diverse_pick(sites: list[CompletionSite], n: int) -> list[CompletionSite]:
        out: list[CompletionSite] = []
        pf: dict[str, int] = defaultdict(int)
        pi: dict[str, int] = defaultdict(int)
        for s in sites:
            if len(out) >= n:
                break
            if pf[s.rel_path] >= 3 or pi[s.ident] >= 4:
                continue
            pf[s.rel_path] += 1
            pi[s.ident] += 1
            out.append(s)
        return out

    s1_sites = diverse_pick(dot_stmt_sites, per_scenario)
    s2_sites = diverse_pick(dot_stmt_sites[len(s1_sites):] or dot_stmt_sites, per_scenario)
    s3_sites = diverse_pick(path_stmt_sites, per_scenario)
    s4_sites = collect_call_sites(rs_files, rng, per_scenario)
    s5_sites = collect_match_sites(rs_files, rng, per_scenario)
    s6_sites = diverse_pick(dot_stmt_sites[len(s1_sites) + len(s2_sites):] or dot_stmt_sites, per_scenario)

    # Pick 6 real files with clean `fn ` bodies for Scenario 7 (live DirtyOverlay unsaved defs + broken typing)
    s7_files: list[tuple[str, str]] = []
    for rp, rel in rs_files:
        if len(s7_files) >= min(8, max(4, per_scenario // 4)):
            break
        lines = file_lines_cache.get(rp) or []
        if 40 <= len(lines) <= 400:
            s7_files.append((rp, rel))

    # Hash every file we will open (verify 0 disk mutations afterward)
    touched_files = sorted(
        {s.realpath for s in s1_sites + s2_sites + s3_sites + s6_sites}
        | {c["realpath"] for c in s4_sites + s5_sites}
        | {rp for rp, _ in s7_files}
    )
    hashes_before = {
        rp: hashlib.sha256(open(rp, "rb").read()).hexdigest() for rp in touched_files
    }
    raw_texts = {
        rp: open(rp, "rb").read().decode("utf-8", errors="replace") for rp in touched_files
    }

    manifest_path = os.path.join(repo_path, "Cargo.toml")
    client = GenericLspClient(
        [lsp_bin, "--manifest-path", manifest_path, "--world", world_path, "--no-diagnostics"],
        env=toolchain_env(),
    )
    t_init0 = time.perf_counter()
    client.request("initialize", {"rootUri": file_uri(repo_path), "capabilities": {}})
    client.notify("initialized", {})
    client.wait_rsym_ready(timeout=60.0)
    init_ms = round((time.perf_counter() - t_init0) * 1000.0, 2)

    opened_ver: dict[str, int] = {}

    def ensure_open(rp: str) -> tuple[str, int]:
        uri = file_uri(rp)
        if rp not in opened_ver:
            opened_ver[rp] = 1
            client.notify(
                "textDocument/didOpen",
                {
                    "textDocument": {
                        "uri": uri,
                        "languageId": "rust",
                        "version": 1,
                        "text": raw_texts[rp],
                    }
                },
            )
        return uri, opened_ver[rp]

    def set_text(rp: str, text: str) -> str:
        uri, ver = ensure_open(rp)
        opened_ver[rp] = full_doc_change(client, uri, ver, text)
        return uri

    def restore_text(rp: str) -> None:
        if rp in opened_ver:
            set_text(rp, raw_texts[rp])

    all_latencies: list[float] = []
    rpc_errors = 0
    crashes = 0
    scenarios: dict[str, dict[str, Any]] = {}

    def record_resp(resp: dict[str, Any], dt_ms: float):
        nonlocal rpc_errors
        all_latencies.append(dt_ms)
        if "error" in resp and resp["error"] is not None:
            rpc_errors += 1

    def eval_completion_scenario(
        name: str,
        sites: list[CompletionSite],
        mutator,
        trigger_char: str,
    ) -> dict[str, Any]:
        clean_hits = 0
        broken_hits = 0
        broken_r5 = 0
        retained_hits = 0
        mrr_sum = 0.0
        lats: list[float] = []
        failures: list[dict[str, Any]] = []

        for s in sites:
            orig = raw_texts[s.realpath]
            lines = orig.splitlines(keepends=True)
            # 1. Clean masked baseline (exact same 0-prefix mask without surrounding syntax corruption)
            ln = s.line_0
            line = lines[ln]
            pad = " " if s.next_char in (".", ":") else ""
            clean_lines = list(lines)
            clean_lines[ln] = line[: s.start_char_0] + pad + line[s.end_char_0 :]
            uri = set_text(s.realpath, "".join(clean_lines))
            c_resp, _ = client.request(
                "textDocument/completion",
                {
                    "textDocument": {"uri": uri},
                    "position": {"line": ln, "character": s.start_u16_0},
                    "context": {"triggerKind": 2, "triggerCharacter": trigger_char},
                },
            )
            c_rank, _, _ = rank_completion_items(c_resp.get("result"), s.ident)
            c_ok = c_rank is not None
            if c_ok:
                clean_hits += 1

            # 2. Broken syntax mutation
            mut_text, q_line, q_col_u16 = mutator(lines, s)
            uri = set_text(s.realpath, mut_text)
            b_resp, dt = client.request(
                "textDocument/completion",
                {
                    "textDocument": {"uri": uri},
                    "position": {"line": q_line, "character": q_col_u16},
                    "context": {"triggerKind": 2, "triggerCharacter": trigger_char},
                },
            )
            record_resp(b_resp, dt)
            lats.append(dt)
            b_rank, b_tot, b_top5 = rank_completion_items(b_resp.get("result"), s.ident)
            b_ok = b_rank is not None
            if b_ok:
                broken_hits += 1
                if b_rank <= 5:
                    broken_r5 += 1
                mrr_sum += 1.0 / b_rank
                if c_ok:
                    retained_hits += 1
            elif c_ok:
                failures.append({
                    "file": s.rel_path,
                    "line": s.line_0 + 1,
                    "target": s.ident,
                    "returned": b_tot,
                    "top5": b_top5,
                    "snippet": s.line_text.strip()[:100],
                })
            restore_text(s.realpath)

        n = len(sites)
        return {
            "scenario": name,
            "capability": "completion",
            "samples": n,
            "clean_hits": clean_hits,
            "broken_hits": broken_hits,
            "recovery_rate": round(broken_hits / n, 4) if n else 0.0,
            "retention_vs_clean": round(retained_hits / clean_hits, 4) if clean_hits else 0.0,
            "r5_rate": round(broken_r5 / n, 4) if n else 0.0,
            "mrr": round(mrr_sum / n, 4) if n else 0.0,
            "p50_ms": round(percentile(lats, 50), 2),
            "p95_ms": round(percentile(lats, 95), 2),
            "sample_failures": failures[:8],
        }

    try:
        # Scenario 1: Unclosed `{` block right above + truncated `expr.`
        def mut_unclosed_brace_dot(lines: list[str], s: CompletionSite):
            ln = s.line_0
            line = lines[ln]
            indent = line[: len(line) - len(line.lstrip())]
            mut = list(lines)
            # Truncate the line right after `.` (deleting target ident and rest of line!)
            mut[ln] = f"{indent}if true {{\n{line[: s.start_char_0]}\n"
            return "".join(mut), ln + 1, s.start_u16_0

        scenarios["unclosed_brace_dot"] = eval_completion_scenario(
            "unclosed_brace_dot", s1_sites, mut_unclosed_brace_dot, "."
        )

        # Scenario 2: Unclosed `(` before receiver + truncated `expr.`
        def mut_unclosed_paren_dot(lines: list[str], s: CompletionSite):
            ln = s.line_0
            line = lines[ln]
            indent = line[: len(line) - len(line.lstrip())]
            stripped_prefix = line[: s.start_char_0].lstrip()
            # Keep the expression up to `.` inside an unclosed `(`
            # If the line starts with `let x = expr.`, replace `let x = ` with `let __rsym_wip = (`
            m_let = re.match(r"^let\s+(?:mut\s+)?[A-Za-z0-9_]+(?:\s*:\s*[^=]+)?\s*=\s*", stripped_prefix)
            if m_let:
                new_line = f"{indent}let __rsym_wip = ({stripped_prefix[m_let.end():]}\n"
            elif stripped_prefix.startswith("return "):
                new_line = f"{indent}let __rsym_wip = ({stripped_prefix[7:]}\n"
            else:
                new_line = f"{indent}let __rsym_wip = ({stripped_prefix}\n"
            mut = list(lines)
            mut[ln] = new_line
            q_col = utf16_col(new_line.rstrip("\n"), len(new_line.rstrip("\n")))
            return "".join(mut), ln, q_col

        scenarios["unclosed_paren_dot"] = eval_completion_scenario(
            "unclosed_paren_dot", s2_sites, mut_unclosed_paren_dot, "."
        )

        # Scenario 3: Unclosed `{` + trailing `Type::` path completion
        def mut_incomplete_path_unclosed(lines: list[str], s: CompletionSite):
            ln = s.line_0
            line = lines[ln]
            indent = line[: len(line) - len(line.lstrip())]
            mut = list(lines)
            mut[ln] = f"{indent}if true {{\n{line[: s.start_char_0]}\n"
            return "".join(mut), ln + 1, s.start_u16_0

        scenarios["incomplete_path_unclosed"] = eval_completion_scenario(
            "incomplete_path_unclosed", s3_sites, mut_incomplete_path_unclosed, ":"
        )

        # Scenario 4: Incomplete call args `callee(arg0, ` (unclosed `(`) -> signatureHelp
        s4_clean_ok = 0
        s4_broken_ok = 0
        s4_param_ok = 0
        s4_retained = 0
        s4_lats: list[float] = []
        s4_fails: list[dict[str, Any]] = []
        for c in s4_sites:
            rp = c["realpath"]
            ln = c["line_0"]
            lines = raw_texts[rp].splitlines(keepends=True)
            line = lines[ln]
            # Clean baseline: cursor right after `, ` in original intact call
            uri = set_text(rp, raw_texts[rp])
            c_col = utf16_col(line, c["comma_char"] + 1)
            c_resp, _ = client.request(
                "textDocument/signatureHelp",
                {"textDocument": {"uri": uri}, "position": {"line": ln, "character": c_col}},
            )
            _, c_ok, _ = sighelp_ok(c_resp, c["callee"], 1)
            if c_ok:
                s4_clean_ok += 1

            # Broken: truncate call right after `, ` leaving `(` unclosed!
            mut = list(lines)
            prefix = line[: c["comma_char"] + 1] + " "
            mut[ln] = prefix + "\n"
            uri = set_text(rp, "".join(mut))
            b_col = utf16_col(prefix, len(prefix))
            b_resp, dt = client.request(
                "textDocument/signatureHelp",
                {"textDocument": {"uri": uri}, "position": {"line": ln, "character": b_col}},
            )
            record_resp(b_resp, dt)
            s4_lats.append(dt)
            b_sig, b_param, b_lbl = sighelp_ok(b_resp, c["callee"], 1)
            if b_sig:
                s4_broken_ok += 1
            if b_param:
                s4_param_ok += 1
                if c_ok:
                    s4_retained += 1
            elif c_ok:
                s4_fails.append({
                    "file": c["rel_path"],
                    "line": ln + 1,
                    "callee": c["callee"],
                    "got_label": b_lbl[:80],
                    "snippet": prefix.strip()[:100],
                })
            restore_text(rp)

        n4 = len(s4_sites)
        scenarios["incomplete_call_sighelp"] = {
            "scenario": "incomplete_call_sighelp",
            "capability": "signatureHelp",
            "samples": n4,
            "clean_hits": s4_clean_ok,
            "broken_hits": s4_param_ok,
            "sig_found": s4_broken_ok,
            "recovery_rate": round(s4_param_ok / n4, 4) if n4 else 0.0,
            "retention_vs_clean": round(s4_retained / s4_clean_ok, 4) if s4_clean_ok else 0.0,
            "p50_ms": round(percentile(s4_lats, 50), 2),
            "p95_ms": round(percentile(s4_lats, 95), 2),
            "sample_failures": s4_fails[:8],
        }

        # Scenario 5: Incomplete `match scrutinee {` (unclosed `{`) -> hover & definition
        s5_clean_hover = 0
        s5_broken_hover = 0
        s5_ret_hover = 0
        s5_clean_def = 0
        s5_broken_def = 0
        s5_ret_def = 0
        s5_lats: list[float] = []
        s5_fails: list[dict[str, Any]] = []
        for c in s5_sites:
            rp = c["realpath"]
            ln = c["line_0"]
            close_ln = c["close_line_0"]
            lines = raw_texts[rp].splitlines(keepends=True)
            col_u16 = utf16_col(lines[ln], c["scrut_char"] + 1)

            uri = set_text(rp, raw_texts[rp])
            ch_resp, _ = client.request(
                "textDocument/hover",
                {"textDocument": {"uri": uri}, "position": {"line": ln, "character": col_u16}},
            )
            cd_resp, _ = client.request(
                "textDocument/definition",
                {"textDocument": {"uri": uri}, "position": {"line": ln, "character": col_u16}},
            )
            ch_ok = hover_non_empty(ch_resp)
            cd_tgts = def_targets(cd_resp)
            cd_ok = len(cd_tgts) > 0
            if ch_ok:
                s5_clean_hover += 1
            if cd_ok:
                s5_clean_def += 1

            # Corrupt the match: delete everything inside match arms + closing `}`, leaving `match scrutinee {\n    `
            mut = list(lines)
            mut[ln] = lines[ln][: c["brace_char"] + 1] + "\n    \n"
            for j in range(ln + 1, close_ln + 1):
                mut[j] = ""
            uri = set_text(rp, "".join(mut))

            bh_resp, dt1 = client.request(
                "textDocument/hover",
                {"textDocument": {"uri": uri}, "position": {"line": ln, "character": col_u16}},
            )
            record_resp(bh_resp, dt1)
            s5_lats.append(dt1)
            bd_resp, dt2 = client.request(
                "textDocument/definition",
                {"textDocument": {"uri": uri}, "position": {"line": ln, "character": col_u16}},
            )
            record_resp(bd_resp, dt2)
            s5_lats.append(dt2)

            bh_ok = hover_non_empty(bh_resp)
            bd_tgts = def_targets(bd_resp)
            bd_ok = (len(bd_tgts) > 0) and (not cd_ok or any(t in cd_tgts for t in bd_tgts))
            if bh_ok:
                s5_broken_hover += 1
                if ch_ok:
                    s5_ret_hover += 1
            if bd_ok:
                s5_broken_def += 1
                if cd_ok:
                    s5_ret_def += 1
            if (ch_ok and not bh_ok) or (cd_ok and not bd_ok):
                s5_fails.append({
                    "file": c["rel_path"],
                    "line": ln + 1,
                    "scrutinee": c["scrutinee"],
                    "hover_lost": ch_ok and not bh_ok,
                    "def_lost": cd_ok and not bd_ok,
                    "snippet": c["line_text"].strip()[:100],
                })
            restore_text(rp)

        n5 = len(s5_sites)
        s5_clean_tot = s5_clean_hover + s5_clean_def
        s5_ret_tot = s5_ret_hover + s5_ret_def
        scenarios["incomplete_match_hover_def"] = {
            "scenario": "incomplete_match_hover_def",
            "capability": "hover+definition",
            "samples": 2 * n5,
            "clean_hits": s5_clean_tot,
            "broken_hits": s5_broken_hover + s5_broken_def,
            "hover_clean": s5_clean_hover,
            "hover_broken": s5_broken_hover,
            "def_clean": s5_clean_def,
            "def_broken": s5_broken_def,
            "recovery_rate": round((s5_broken_hover + s5_broken_def) / (2 * n5), 4) if n5 else 0.0,
            "retention_vs_clean": round(s5_ret_tot / s5_clean_tot, 4) if s5_clean_tot else 0.0,
            "p50_ms": round(percentile(s5_lats, 50), 2),
            "p95_ms": round(percentile(s5_lats, 95), 2),
            "sample_failures": s5_fails[:8],
        }

        # Scenario 6: Preceding syntax error (`let __rsym_broken = foo(1 + ;`) directly above cursor
        # Probe: definition + hover on the target ident AND completion after `.`!
        s6_clean_tot = 0
        s6_broken_tot = 0
        s6_ret_tot = 0
        s6_breakdown = {"def": [0, 0, 0], "hover": [0, 0, 0], "comp": [0, 0, 0]}  # clean, broken, ret
        s6_lats: list[float] = []
        s6_fails: list[dict[str, Any]] = []
        for s in s6_sites:
            rp = s.realpath
            ln = s.line_0
            lines = raw_texts[rp].splitlines(keepends=True)
            line = lines[ln]
            indent = line[: len(line) - len(line.lstrip())]
            pos_ident_u16 = s.start_u16_0

            # Clean baseline: def + hover on ident, completion after `.`
            uri = set_text(rp, raw_texts[rp])
            cd_resp, _ = client.request(
                "textDocument/definition",
                {"textDocument": {"uri": uri}, "position": {"line": ln, "character": pos_ident_u16}},
            )
            ch_resp, _ = client.request(
                "textDocument/hover",
                {"textDocument": {"uri": uri}, "position": {"line": ln, "character": pos_ident_u16}},
            )
            cd_tgts = def_targets(cd_resp)
            cd_ok = len(cd_tgts) > 0
            ch_ok = hover_non_empty(ch_resp)

            pad = " " if s.next_char in (".", ":") else ""
            c_mask = list(lines)
            c_mask[ln] = line[: s.start_char_0] + pad + line[s.end_char_0 :]
            uri = set_text(rp, "".join(c_mask))
            cc_resp, _ = client.request(
                "textDocument/completion",
                {
                    "textDocument": {"uri": uri},
                    "position": {"line": ln, "character": s.start_u16_0},
                    "context": {"triggerKind": 2, "triggerCharacter": "."},
                },
            )
            cc_rank, _, _ = rank_completion_items(cc_resp.get("result"), s.ident)
            cc_ok = cc_rank is not None

            # Inject broken preceding line (`let __rsym_broken = foo(1 + ;`) right before `ln`
            broken_prefix = f"{indent}let __rsym_broken = foo(1 + ;\n"
            mut = list(lines)
            mut[ln] = broken_prefix + line
            uri = set_text(rp, "".join(mut))
            bd_resp, dt1 = client.request(
                "textDocument/definition",
                {"textDocument": {"uri": uri}, "position": {"line": ln + 1, "character": pos_ident_u16}},
            )
            record_resp(bd_resp, dt1)
            s6_lats.append(dt1)
            bh_resp, dt2 = client.request(
                "textDocument/hover",
                {"textDocument": {"uri": uri}, "position": {"line": ln + 1, "character": pos_ident_u16}},
            )
            record_resp(bh_resp, dt2)
            s6_lats.append(dt2)

            bd_tgts = def_targets(bd_resp)
            # Note: same-file defs after `ln` shifted by +1 line!
            def shifted_match(t):
                if t in cd_tgts:
                    return True
                return (t[0] == rp and (t[0], t[1] - 1) in cd_tgts)

            bd_ok = len(bd_tgts) > 0 and (not cd_ok or any(shifted_match(t) for t in bd_tgts))
            bh_ok = hover_non_empty(bh_resp)

            # Now also mask `.ident` after the preceding broken line for completion
            mut_c = list(lines)
            mut_c[ln] = broken_prefix + line[: s.start_char_0] + pad + line[s.end_char_0 :]
            uri = set_text(rp, "".join(mut_c))
            bc_resp, dt3 = client.request(
                "textDocument/completion",
                {
                    "textDocument": {"uri": uri},
                    "position": {"line": ln + 1, "character": s.start_u16_0},
                    "context": {"triggerKind": 2, "triggerCharacter": "."},
                },
            )
            record_resp(bc_resp, dt3)
            s6_lats.append(dt3)
            bc_rank, _, bc_top5 = rank_completion_items(bc_resp.get("result"), s.ident)
            bc_ok = bc_rank is not None

            for key, cok, bok in [("def", cd_ok, bd_ok), ("hover", ch_ok, bh_ok), ("comp", cc_ok, bc_ok)]:
                if cok:
                    s6_clean_tot += 1
                    s6_breakdown[key][0] += 1
                if bok:
                    s6_broken_tot += 1
                    s6_breakdown[key][1] += 1
                    if cok:
                        s6_ret_tot += 1
                        s6_breakdown[key][2] += 1
            if (cd_ok and not bd_ok) or (ch_ok and not bh_ok) or (cc_ok and not bc_ok):
                s6_fails.append({
                    "file": s.rel_path,
                    "line": ln + 1,
                    "ident": s.ident,
                    "lost": [k for k, c_, b_ in [("def", cd_ok, bd_ok), ("hover", ch_ok, bh_ok), ("comp", cc_ok, bc_ok)] if c_ and not b_],
                    "comp_top5": bc_top5,
                    "snippet": s.line_text.strip()[:95],
                })
            restore_text(rp)

        n6 = len(s6_sites)
        scenarios["preceding_syntax_error"] = {
            "scenario": "preceding_syntax_error",
            "capability": "def+hover+completion",
            "samples": n6 * 3,
            "clean_hits": s6_clean_tot,
            "broken_hits": s6_broken_tot,
            "recovery_rate": round(s6_broken_tot / (n6 * 3), 4) if n6 else 0.0,
            "retention_vs_clean": round(s6_ret_tot / s6_clean_tot, 4) if s6_clean_tot else 0.0,
            "breakdown": {
                k: {"clean": v[0], "broken": v[1], "retained": v[2], "retention": round(v[2] / v[0], 4) if v[0] else 0.0}
                for k, v in s6_breakdown.items()
            },
            "p50_ms": round(percentile(s6_lats, 50), 2),
            "p95_ms": round(percentile(s6_lats, 95), 2),
            "sample_failures": s6_fails[:8],
        }

        # Scenario 7: Live unsaved `DirtyOverlay` new struct/impl/method + broken mid-typing
        # Injects brand-new items at EOF of real workspace files (never saved to disk!) with
        # unclosed `{` / `(` and probes: dot-field completion, dot-method completion,
        # incomplete-call signatureHelp, hover, and definition jumping to the unsaved line!
        s7_checks = 0
        s7_passed = 0
        s7_lats: list[float] = []
        s7_fails: list[dict[str, Any]] = []
        for rp, rel in s7_files:
            base = raw_texts[rp]
            if not base.endswith("\n"):
                base += "\n"
            base_lines = base.count("\n")

            # 7a: Unsaved struct + impl + unclosed block trailing `probe.` -> completion (field + method)
            live_comp_block = (
                "#[allow(dead_code)]\n"
                "struct __RsymLiveProbe {\n"
                "    live_field: usize,\n"
                "}\n"
                "#[allow(dead_code)]\n"
                "impl __RsymLiveProbe {\n"
                "    fn live_method(&self, alpha: i32, beta: &str) -> usize { self.live_field }\n"
                "}\n"
                "#[allow(dead_code)]\n"
                "fn __rsym_live_driver(probe: &__RsymLiveProbe) {\n"
                "    if true {\n"
                "        probe.\n"
            )
            uri = set_text(rp, base + live_comp_block)
            dot_line = base_lines + 11
            dot_col = len("        probe.")
            r_comp, dt = client.request(
                "textDocument/completion",
                {
                    "textDocument": {"uri": uri},
                    "position": {"line": dot_line, "character": dot_col},
                    "context": {"triggerKind": 2, "triggerCharacter": "."},
                },
            )
            record_resp(r_comp, dt)
            s7_lats.append(dt)
            rk_f, _, top5_c = rank_completion_items(r_comp.get("result"), "live_field")
            rk_m, _, _ = rank_completion_items(r_comp.get("result"), "live_method")
            for label_chk, ok_chk in [("dirty_dot_field", rk_f is not None), ("dirty_dot_method", rk_m is not None)]:
                s7_checks += 1
                if ok_chk:
                    s7_passed += 1
                else:
                    s7_fails.append({"file": rel, "check": label_chk, "top5": top5_c})

            # 7b: Unsaved incomplete call `probe.live_method(1, ` (unclosed `(` + `{`) -> sigHelp + def + hover
            live_sig_block = (
                "#[allow(dead_code)]\n"
                "struct __RsymLiveProbe {\n"
                "    live_field: usize,\n"
                "}\n"
                "#[allow(dead_code)]\n"
                "impl __RsymLiveProbe {\n"
                "    fn live_method(&self, alpha: i32, beta: &str) -> usize { self.live_field }\n"
                "}\n"
                "#[allow(dead_code)]\n"
                "fn __rsym_live_driver(probe: &__RsymLiveProbe) {\n"
                "    if true {\n"
                "        let _ = probe.live_method(1, \n"
            )
            uri = set_text(rp, base + live_sig_block)
            sig_line = base_lines + 11
            sig_col = len("        let _ = probe.live_method(1, ")
            r_sig, dt = client.request(
                "textDocument/signatureHelp",
                {"textDocument": {"uri": uri}, "position": {"line": sig_line, "character": sig_col}},
            )
            record_resp(r_sig, dt)
            s7_lats.append(dt)
            _, sig_ok, sig_lbl = sighelp_ok(r_sig, "live_method", 1)
            s7_checks += 1
            if sig_ok:
                s7_passed += 1
            else:
                s7_fails.append({"file": rel, "check": "dirty_incomplete_sighelp", "got": sig_lbl})

            # Def & hover on `live_method` inside the unclosed broken call
            meth_col = len("        let _ = probe.") + 2
            r_def, dt = client.request(
                "textDocument/definition",
                {"textDocument": {"uri": uri}, "position": {"line": sig_line, "character": meth_col}},
            )
            record_resp(r_def, dt)
            s7_lats.append(dt)
            tgts = def_targets(r_def)
            expected_def_line = base_lines + 6
            def_ok = any(t[0] == rp and abs(t[1] - expected_def_line) <= 1 for t in tgts)
            s7_checks += 1
            if def_ok:
                s7_passed += 1
            else:
                s7_fails.append({"file": rel, "check": "dirty_broken_def", "got": tgts, "expected_line": expected_def_line})

            r_hov, dt = client.request(
                "textDocument/hover",
                {"textDocument": {"uri": uri}, "position": {"line": sig_line, "character": meth_col}},
            )
            record_resp(r_hov, dt)
            s7_lats.append(dt)
            hov_ok = hover_non_empty(r_hov)
            s7_checks += 1
            if hov_ok:
                s7_passed += 1
            else:
                s7_fails.append({"file": rel, "check": "dirty_broken_hover"})

            restore_text(rp)

        scenarios["dirty_overlay_unsaved_live"] = {
            "scenario": "dirty_overlay_unsaved_live",
            "capability": "completion+sigHelp+def+hover",
            "samples": s7_checks,
            "clean_hits": s7_checks,
            "broken_hits": s7_passed,
            "recovery_rate": round(s7_passed / s7_checks, 4) if s7_checks else 0.0,
            "retention_vs_clean": round(s7_passed / s7_checks, 4) if s7_checks else 0.0,
            "p50_ms": round(percentile(s7_lats, 50), 2),
            "p95_ms": round(percentile(s7_lats, 95), 2),
            "sample_failures": s7_fails[:8],
        }

        # Scenario 8: Unclosed closure & `if let` chain mid-typing (`items.iter().map(|x| x.` & `if let Some(v) = opt { v.`)
        s8_checks = 0
        s8_passed = 0
        s8_lats: list[float] = []
        s8_fails: list[dict[str, Any]] = []
        for rp, rel in s7_files:
            base = raw_texts[rp]
            if not base.endswith("\n"):
                base += "\n"
            base_lines = base.count("\n")

            # 8a: Unclosed closure inside chained iterator `.iter().map(|s| s.`
            clos_block = (
                "#[allow(dead_code)]\n"
                "fn __rsym_broken_closure(items: &[String]) {\n"
                "    let _ = items.iter().map(|s| s.\n"
            )
            uri = set_text(rp, base + clos_block)
            r_c1, dt = client.request(
                "textDocument/completion",
                {
                    "textDocument": {"uri": uri},
                    "position": {"line": base_lines + 2, "character": len("    let _ = items.iter().map(|s| s.")},
                    "context": {"triggerKind": 2, "triggerCharacter": "."},
                },
            )
            record_resp(r_c1, dt)
            s8_lats.append(dt)
            rk_len, _, top5_c1 = rank_completion_items(r_c1.get("result"), "as_str")
            s8_checks += 1
            if rk_len is not None:
                s8_passed += 1
            else:
                s8_fails.append({"file": rel, "check": "unclosed_closure_dot", "top5": top5_c1})

            # 8b: Unclosed `if let Some(v) = opt {` with trailing `v.`
            iflet_block = (
                "#[allow(dead_code)]\n"
                "fn __rsym_broken_iflet(opt: Option<Vec<u8>>) {\n"
                "    if let Some(v) = opt {\n"
                "        v.\n"
            )
            uri = set_text(rp, base + iflet_block)
            r_c2, dt = client.request(
                "textDocument/completion",
                {
                    "textDocument": {"uri": uri},
                    "position": {"line": base_lines + 3, "character": len("        v.")},
                    "context": {"triggerKind": 2, "triggerCharacter": "."},
                },
            )
            record_resp(r_c2, dt)
            s8_lats.append(dt)
            rk_push, _, top5_c2 = rank_completion_items(r_c2.get("result"), "push")
            s8_checks += 1
            if rk_push is not None:
                s8_passed += 1
            else:
                s8_fails.append({"file": rel, "check": "unclosed_iflet_dot", "top5": top5_c2})

            # 8c: Preceding type error + unclosed block + chained dot `vec_of_str.first().`
            chain_block = (
                "#[allow(dead_code)]\n"
                "fn __rsym_broken_chain(xs: Vec<String>) {\n"
                "    let __bad: i32 = \"wrong_type\";\n"
                "    if true {\n"
                "        xs.first().\n"
            )
            uri = set_text(rp, base + chain_block)
            r_c3, dt = client.request(
                "textDocument/completion",
                {
                    "textDocument": {"uri": uri},
                    "position": {"line": base_lines + 4, "character": len("        xs.first().")},
                    "context": {"triggerKind": 2, "triggerCharacter": "."},
                },
            )
            record_resp(r_c3, dt)
            s8_lats.append(dt)
            rk_map, _, top5_c3 = rank_completion_items(r_c3.get("result"), "map")
            s8_checks += 1
            if rk_map is not None:
                s8_passed += 1
            else:
                s8_fails.append({"file": rel, "check": "preceding_type_err_chain_dot", "top5": top5_c3})

            restore_text(rp)

        scenarios["broken_closure_and_if_let"] = {
            "scenario": "broken_closure_and_if_let",
            "capability": "completion",
            "samples": s8_checks,
            "clean_hits": s8_checks,
            "broken_hits": s8_passed,
            "recovery_rate": round(s8_passed / s8_checks, 4) if s8_checks else 0.0,
            "retention_vs_clean": round(s8_passed / s8_checks, 4) if s8_checks else 0.0,
            "p50_ms": round(percentile(s8_lats, 50), 2),
            "p95_ms": round(percentile(s8_lats, 95), 2),
            "sample_failures": s8_fails[:8],
        }

        mem_peak = measure_pid_memory(client.proc.pid)
    except Exception as exc:
        crashes += 1
        mem_peak = {"ps_rss_mb": 0.0, "phys_footprint_mb": 0.0}
        scenarios["_crash"] = {"error": repr(exc)}
    finally:
        try:
            client.request("shutdown", None, timeout=10.0)
            client.notify("exit", None)
        except Exception:
            pass
        try:
            client.proc.wait(timeout=5.0)
        except Exception:
            client.proc.kill()

    # Verify strict 0 disk mutations
    mutated = 0
    for rp, h0 in hashes_before.items():
        if hashlib.sha256(open(rp, "rb").read()).hexdigest() != h0:
            mutated += 1

    # Aggregate across all 8 scenarios
    tot_samples = sum(v.get("samples", 0) for k, v in scenarios.items() if not k.startswith("_"))
    tot_clean = sum(v.get("clean_hits", 0) for k, v in scenarios.items() if not k.startswith("_"))
    tot_broken = sum(v.get("broken_hits", 0) for k, v in scenarios.items() if not k.startswith("_"))
    # True retention across scenarios that report clean_hits
    ret_num = 0.0
    for k, v in scenarios.items():
        if k.startswith("_"):
            continue
        ret_num += v.get("retention_vs_clean", 0.0) * v.get("clean_hits", 0)

    return {
        "repo": repo_name,
        "init_ms": init_ms,
        "crashes": crashes,
        "rpc_errors": rpc_errors,
        "disk_files_checked": len(hashes_before),
        "disk_files_mutated": mutated,
        "total_probes": tot_samples,
        "clean_hits": tot_clean,
        "broken_hits": tot_broken,
        "overall_recovery_rate": round(tot_broken / tot_samples, 4) if tot_samples else 0.0,
        "overall_retention_vs_clean": round(ret_num / tot_clean, 4) if tot_clean else 0.0,
        "p50_ms": round(percentile(all_latencies, 50), 2),
        "p95_ms": round(percentile(all_latencies, 95), 2),
        "phys_mb": round(mem_peak.get("phys_footprint_mb", 0.0), 2),
        "phys_peak_mb": round(mem_peak.get("phys_peak_mb", mem_peak.get("phys_footprint_mb", 0.0)), 2),
        "rss_mb": round(mem_peak.get("ps_rss_mb", 0.0), 2),
        "scenarios": scenarios,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Exam 3: Broken-syntax & live DirtyOverlay typing benchmark")
    ap.add_argument("--bin-dir", default=os.path.join(REPO_ROOT, "target", "release"))
    ap.add_argument("--per-scenario", type=int, default=30, help="Sampled sites per scenario per repo")
    ap.add_argument("--seed", type=int, default=20261228)
    ap.add_argument("--repos", nargs="*", help="Filter repo names")
    ap.add_argument("--out", default=DEFAULT_OUT_PATH)
    args = ap.parse_args()

    rsym_bin = os.path.join(args.bin_dir, "rsym")
    lsp_bin = os.path.join(args.bin_dir, "rsym-lsp")
    repos = DEFAULT_BENCH_REPOS
    if args.repos:
        want = set(args.repos)
        repos = [r for r in repos if r["name"] in want]

    repo_results: list[dict[str, Any]] = []
    for r in repos:
        print(f"[broken-syntax] indexing/checking world for {r['name']} ...", flush=True)
        world_path, _ = ensure_rsym_world(r["name"], r["path"], DEFAULT_WORLDS_DIR, rsym_bin)
        res = run_repo_broken_syntax(r["name"], r["path"], world_path, lsp_bin, args.per_scenario, args.seed)
        repo_results.append(res)
        print(
            f"[broken-syntax] {r['name']}: recovery={res['overall_recovery_rate']*100:.1f}% "
            f"retention={res['overall_retention_vs_clean']*100:.1f}% "
            f"crashes={res['crashes']} rpc_err={res['rpc_errors']} "
            f"P50/P95={res['p50_ms']}/{res['p95_ms']}ms phys={res['phys_mb']}MiB",
            flush=True,
        )
        for sname, sv in res["scenarios"].items():
            if sname.startswith("_"):
                continue
            print(
                f"    {sname:28s} | rec={sv['recovery_rate']*100:5.1f}% "
                f"ret={sv['retention_vs_clean']*100:5.1f}% "
                f"({sv['broken_hits']}/{sv['samples']}, clean={sv['clean_hits']}) "
                f"P95={sv['p95_ms']:5.1f}ms",
                flush=True,
            )

    # Aggregate across repos
    agg_scenarios: dict[str, dict[str, Any]] = {}
    scenario_names = [
        "unclosed_brace_dot",
        "unclosed_paren_dot",
        "incomplete_path_unclosed",
        "incomplete_call_sighelp",
        "incomplete_match_hover_def",
        "preceding_syntax_error",
        "dirty_overlay_unsaved_live",
        "broken_closure_and_if_let",
    ]
    for sname in scenario_names:
        tot_s = sum(rr["scenarios"].get(sname, {}).get("samples", 0) for rr in repo_results)
        tot_c = sum(rr["scenarios"].get(sname, {}).get("clean_hits", 0) for rr in repo_results)
        tot_b = sum(rr["scenarios"].get(sname, {}).get("broken_hits", 0) for rr in repo_results)
        ret_n = sum(
            rr["scenarios"].get(sname, {}).get("retention_vs_clean", 0.0)
            * rr["scenarios"].get(sname, {}).get("clean_hits", 0)
            for rr in repo_results
        )
        max_p95 = max((rr["scenarios"].get(sname, {}).get("p95_ms", 0.0) for rr in repo_results), default=0.0)
        agg_scenarios[sname] = {
            "samples": tot_s,
            "clean_hits": tot_c,
            "broken_hits": tot_b,
            "recovery_rate": round(tot_b / tot_s, 4) if tot_s else 0.0,
            "retention_vs_clean": round(ret_n / tot_c, 4) if tot_c else 0.0,
            "max_p95_ms": round(max_p95, 2),
        }

    tot_probes = sum(r["total_probes"] for r in repo_results)
    tot_clean = sum(r["clean_hits"] for r in repo_results)
    tot_broken = sum(r["broken_hits"] for r in repo_results)
    tot_ret = sum(r["overall_retention_vs_clean"] * r["clean_hits"] for r in repo_results)

    payload = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "platform": f"{platform.system().lower()}_{platform.machine().lower()}",
        "seed": args.seed,
        "per_scenario": args.per_scenario,
        "aggregate": {
            "repos": len(repo_results),
            "total_probes": tot_probes,
            "clean_hits": tot_clean,
            "broken_hits": tot_broken,
            "overall_recovery_rate": round(tot_broken / tot_probes, 4) if tot_probes else 0.0,
            "overall_retention_vs_clean": round(tot_ret / tot_clean, 4) if tot_clean else 0.0,
            "total_crashes": sum(r["crashes"] for r in repo_results),
            "total_rpc_errors": sum(r["rpc_errors"] for r in repo_results),
            "total_disk_mutated": sum(r["disk_files_mutated"] for r in repo_results),
            "max_p95_ms": round(max((r["p95_ms"] for r in repo_results), default=0.0), 2),
            "max_phys_mb": round(max((r["phys_mb"] for r in repo_results), default=0.0), 2),
            "by_scenario": agg_scenarios,
        },
        "repos": repo_results,
    }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(sanitize_json_payload(payload), f, indent=2)
    print(f"[broken-syntax] wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
