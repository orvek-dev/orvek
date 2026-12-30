#!/usr/bin/env python3
"""
Exam 2: Real-Repo Compile-Verified Refactoring & Code-Action Benchmark
(`textDocument/rename` + structural `textDocument/codeAction` -> `cargo check` closed loop).

Operates strictly on isolated temporary copies of real Rust workspaces (never mutates
the source repository; source SHA-256 verified before/after) with a persistent warm
`CARGO_TARGET_DIR` for sub-second incremental `cargo check` verification.

Evaluates two closed-loop suites per repository:
  A. Cross-File `textDocument/rename`:
     - Deterministically samples real workspace definitions across diverse symbol kinds
       (`struct`, `enum`, `trait`, `fn`, `method`, `field`, `variant`, `const`/`type`).
     - Calls `textDocument/prepareRename` + `textDocument/rename` with a fresh identifier.
     - Applies returned LSP `WorkspaceEdit`s (UTF-16 range verified, non-overlapping) and
       runs `cargo check --workspace` to grade true compiler soundness:
         * `applied_compile_pass`  — edits applied cleanly and `cargo check` exits 0!
         * `applied_compile_fail`  — CRITICAL SOUNDNESS BUG: edits broke compilation!
         * `clean_refused`         — rsym fail-closed refused (null / JSON-RPC error)
         * `invalid_edit_error`    — OOB / overlapping / malformed edit
     - Plus adversarial fail-closed tests (keyword, external std symbol, sibling collision)
       verifying 100% safe refusal.

  B. Structural `textDocument/codeAction` (4 real refactoring/quickfix actions):
     1. `fill_struct_fields`       — delete a field from a real struct literal -> apply action -> `cargo check`
     2. `fill_match_arms`          — delete an arm from an exhaustive real `match` -> apply action -> `cargo check`
     3. `implement_missing_members`— delete a required item from a real `impl Trait for T` -> apply action -> `cargo check`
     4. `auto_import`              — delete a real `use path::Sym;` -> cursor on `Sym` -> apply action -> `cargo check`

Usage:
  RUSTUP_TOOLCHAIN=1.100.1 python3 bench/refactor_compile_bench.py --bin-dir target/release
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BENCH_DIR = str(Path(__file__).resolve().parent)
REPO_ROOT = str(Path(__file__).resolve().parent.parent)
sys.path.insert(0, BENCH_DIR)

from parity_vs_ra import (  # noqa: E402
    GenericLspClient,
    file_uri,
    measure_pid_memory,
    percentile,
    uri_to_realpath,
)
from scip_parity import (  # noqa: E402
    DEFAULT_CORPORA_DIR,
    make_repo_rng,
    sanitize_json_payload,
    toolchain_env,
)

DEFAULT_OUT_PATH = os.path.join(REPO_ROOT, "bench", "results", "refactor_compile_bench.json")
TMP_WORKSPACES_ROOT = "/tmp/rsym-refactor-bench"
TMP_CARGO_TARGETS_ROOT = "/tmp/rsym-refactor-cargo-targets"

DEFAULT_BENCH_REPOS = [
    {
        "name": "ripgrep-14.1.1",
        "path": os.path.join(DEFAULT_CORPORA_DIR, "ripgrep-14.1.1"),
        "tier": "L2",
        "check_args": ["check", "--workspace", "--lib", "--bins"],
    },
    {
        "name": "rsym",
        "path": REPO_ROOT,
        "tier": "L1",
        "check_args": ["check", "--workspace", "--lib", "--bins"],
    },
    {
        "name": "axum-0.7.9",
        "path": os.path.join(DEFAULT_CORPORA_DIR, "appstack", "axum-0.7.9"),
        "tier": "L2",
        "check_args": ["check", "--lib"],
    },
]

# Simple structural matchers for discovering real candidate sites
TOP_DECL_RE = re.compile(
    r"^(\s*)(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?(?:const\s+)?"
    r"(struct|enum|trait|fn|type|const)\s+([A-Za-z_][A-Za-z0-9_]*)\b"
)
FIELD_DECL_RE = re.compile(r"^(\s+)(?:pub(?:\([^)]*\))?\s+)?([a-z_][A-Za-z0-9_]*)\s*:\s*[^=,\n]+,?\s*$")
USE_SINGLE_RE = re.compile(r"^(\s*)use\s+((?:crate|super|self|[a-z_][a-z0-9_]*)(?:::[A-Za-z_][A-Za-z0-9_]*)+)\s*;\s*$")
TRAIT_IMPL_RE = re.compile(r"^(\s*)(?:unsafe\s+)?impl(?:<[^>{]*>)?\s+([A-Za-z_][A-Za-z0-9_:<> ,']+?)\s+for\s+([A-Za-z_][A-Za-z0-9_:<> ,'&\[\]\(\)]+?)\s*(?:where[^{]*)?\{\s*$")
MATCH_HDR_RE = re.compile(r"^(\s*(?:let\s+[A-Za-z0-9_]+\s*=\s*|return\s+)?)match\s+([^{;\n]{1,60})\{\s*$")
STRUCT_LIT_RE = re.compile(r"^(\s*(?:let\s+(?:mut\s+)?[A-Za-z0-9_]+(?:\s*:\s*[^=]+)?\s*=\s*|return\s+|Ok\(|Some\()?)([A-Z][A-Za-z0-9_]*(?:::[A-Z][A-Za-z0-9_]*)*)\s*\{\s*$")

RUST_KW = frozenset({
    "as", "async", "await", "break", "const", "continue", "crate", "dyn", "else", "enum",
    "extern", "false", "fn", "for", "if", "impl", "in", "let", "loop", "match", "mod",
    "move", "mut", "pub", "ref", "return", "self", "Self", "static", "struct", "super",
    "trait", "true", "type", "unsafe", "use", "where", "while",
})


def utf16_col(line: str, char_idx: int) -> int:
    return len(line[:char_idx].encode("utf-16-le")) // 2


def utf16_to_char_idx(line: str, u16_col: int) -> int | None:
    """Convert a 0-based UTF-16 code-unit column in `line` (without trailing newline) to char idx."""
    acc = 0
    for idx, ch in enumerate(line):
        if acc == u16_col:
            return idx
        acc += 2 if ord(ch) > 0xFFFF else 1
        if acc > u16_col:
            return None
    if acc == u16_col:
        return len(line)
    return None


def compute_line_starts(src: str) -> tuple[list[int], list[str]]:
    lines = src.splitlines(keepends=True)
    starts = []
    pos = 0
    for ln in lines:
        starts.append(pos)
        pos += len(ln)
    starts.append(pos)
    return starts, lines


def pos_to_offset(src: str, starts: list[int], lines: list[str], line: int, u16_col: int) -> int | None:
    if line < 0 or line > len(lines):
        return None
    if line == len(lines):
        return len(src) if u16_col == 0 else None
    raw_line = lines[line].rstrip("\r\n")
    cidx = utf16_to_char_idx(raw_line, u16_col)
    if cidx is None:
        return None
    return starts[line] + cidx


def extract_workspace_edit_map(edit_obj: Any) -> dict[str, list[dict[str, Any]]] | None:
    """Parse an LSP `WorkspaceEdit` into `{realpath: [TextEdit, ...]}`."""
    if not isinstance(edit_obj, dict):
        return None
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    changes = edit_obj.get("changes")
    if isinstance(changes, dict):
        for uri, edits in changes.items():
            if isinstance(edits, list):
                out[uri_to_realpath(uri)].extend(edits)
    doc_changes = edit_obj.get("documentChanges")
    if isinstance(doc_changes, list):
        for item in doc_changes:
            if not isinstance(item, dict):
                continue
            td = item.get("textDocument")
            edits = item.get("edits")
            if isinstance(td, dict) and td.get("uri") and isinstance(edits, list):
                out[uri_to_realpath(td["uri"])].extend(edits)
    return dict(out) if out else None


def apply_text_edits_checked(src: str, edits: list[dict[str, Any]]) -> tuple[str | None, str | None]:
    """Validate and apply LSP UTF-16 `TextEdit`s to `src`. Returns `(new_src, error_reason)`."""
    starts, lines = compute_line_starts(src)
    spans: list[tuple[int, int, str]] = []
    for e in edits:
        if not isinstance(e, dict) or "range" not in e or "newText" not in e:
            return None, "malformed TextEdit"
        r = e["range"]
        st = r.get("start") or {}
        en = r.get("end") or {}
        s_off = pos_to_offset(src, starts, lines, int(st.get("line", -1)), int(st.get("character", -1)))
        e_off = pos_to_offset(src, starts, lines, int(en.get("line", -1)), int(en.get("character", -1)))
        if s_off is None or e_off is None or s_off > e_off:
            return None, f"invalid/OOB UTF-16 range: {r}"
        spans.append((s_off, e_off, str(e["newText"])))
    spans.sort(key=lambda t: (t[0], t[1]))
    for a, b in zip(spans, spans[1:]):
        if a[1] > b[0]:
            return None, f"overlapping TextEdits: {a[:2]} vs {b[:2]}"
    # Apply in reverse order
    buf = src
    for s_off, e_off, new_text in reversed(spans):
        buf = buf[:s_off] + new_text + buf[e_off:]
    return buf, None


def prepare_isolated_copy(repo_name: str, src_repo: str) -> str:
    dst = os.path.join(TMP_WORKSPACES_ROOT, repo_name)
    if os.path.exists(dst):
        shutil.rmtree(dst)
    os.makedirs(TMP_WORKSPACES_ROOT, exist_ok=True)
    skip = {".git", "target", ".rsym", "node_modules", "__pycache__"}

    def _ignore(_dir: str, names: list[str]) -> set[str]:
        return {n for n in names if n in skip}

    shutil.copytree(src_repo, dst, ignore=_ignore, symlinks=True)
    return os.path.realpath(dst)


def run_cargo_check(ws_dir: str, target_dir: str, check_args: list[str]) -> tuple[bool, float, list[str]]:
    env = toolchain_env()
    env["CARGO_TARGET_DIR"] = target_dir
    t0 = time.perf_counter()
    proc = subprocess.run(
        ["cargo"] + check_args + ["--message-format=short", "--quiet"],
        cwd=ws_dir,
        env=env,
        capture_output=True,
        text=True,
    )
    dt = (time.perf_counter() - t0) * 1000.0
    if proc.returncode == 0:
        return True, dt, []
    errs = [
        ln.strip()
        for ln in (proc.stderr + "\n" + proc.stdout).splitlines()
        if ": error" in ln or ln.strip().startswith("error")
    ]
    return False, dt, errs[:6]


def list_ws_rs_files(ws_dir: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    skip = {".git", "target", ".rsym", "tests", "benches", "examples"}
    for root, dirs, files in os.walk(ws_dir):
        dirs[:] = sorted(d for d in dirs if d not in skip and not d.startswith("."))
        for fn in sorted(files):
            if not fn.endswith(".rs"):
                continue
            rp = os.path.realpath(os.path.join(root, fn))
            rel = os.path.relpath(rp, ws_dir).replace("\\", "/")
            if "/tests/" in rel or "/benches/" in rel or "/examples/" in rel or rel.endswith("build.rs"):
                continue
            out.append((rp, rel))
    return out


def discover_rename_candidates(ws_dir: str, rs_files: list[tuple[str, str]], rng, total_target: int) -> list[dict[str, Any]]:
    """Deterministically discover real workspace declarations stratified by symbol kind."""
    by_kind: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rp, rel in rs_files:
        try:
            lines = open(rp, "r", encoding="utf-8", errors="replace").read().splitlines()
        except OSError:
            continue
        in_struct = False
        in_enum = False
        in_trait = False
        in_impl = False
        in_trait_impl = False
        brace_depth = 0
        block_start_depth = 0

        for ln, line in enumerate(lines):
            stripped = line.strip()
            if not stripped or stripped.startswith(("//", "/*", "*", "#")):
                continue
            # Check if previous line has #[cfg(test)] or #[test] or #[derive] — skip test-only & main
            prev = lines[ln - 1].strip() if ln > 0 else ""
            if "#[test]" in prev or "cfg(test)" in prev or "no_mangle" in prev or "export_name" in prev:
                continue

            # Track simple brace depth
            if brace_depth == 0:
                in_struct = in_enum = in_trait = in_impl = in_trait_impl = False

            m_decl = TOP_DECL_RE.match(line)
            if m_decl:
                indent_len = len(m_decl.group(1))
                kw = m_decl.group(2)
                name = m_decl.group(3)
                if name not in RUST_KW and name not in ("main", "new", "default", "fmt", "from", "into", "drop", "clone", "eq", "cmp", "hash", "deref", "next", "poll") and len(name) >= 3:
                    col = m_decl.start(3)
                    if indent_len == 0:
                        by_kind[kw].append({
                            "realpath": rp, "rel_path": rel, "line_0": ln,
                            "char_col": col, "u16_col": utf16_col(line, col),
                            "name": name, "kind": kw, "line_text": stripped[:100],
                        })
                    elif kw == "fn" and in_trait and brace_depth == block_start_depth + 1:
                        by_kind["trait_method"].append({
                            "realpath": rp, "rel_path": rel, "line_0": ln,
                            "char_col": col, "u16_col": utf16_col(line, col),
                            "name": name, "kind": "trait_method", "line_text": stripped[:100],
                        })
                    elif kw == "fn" and in_impl and not in_trait_impl and brace_depth == block_start_depth + 1:
                        by_kind["method"].append({
                            "realpath": rp, "rel_path": rel, "line_0": ln,
                            "char_col": col, "u16_col": utf16_col(line, col),
                            "name": name, "kind": "method", "line_text": stripped[:100],
                        })
                if indent_len == 0 and "{" in line and "}" not in line:
                    if kw == "struct":
                        in_struct = True
                        block_start_depth = brace_depth
                    elif kw == "enum":
                        in_enum = True
                        block_start_depth = brace_depth
                    elif kw == "trait":
                        in_trait = True
                        block_start_depth = brace_depth
            elif stripped.startswith(("impl ", "impl<", "unsafe impl")) and "{" in line and "}" not in line and len(line) - len(line.lstrip()) == 0:
                in_impl = True
                in_trait_impl = " for " in line
                block_start_depth = brace_depth
            elif in_struct and brace_depth == block_start_depth + 1:
                mf = FIELD_DECL_RE.match(line)
                if mf and not stripped.startswith(("fn ", "let ", "pub fn", "const ", "type ")):
                    fname = mf.group(2)
                    if fname not in RUST_KW and len(fname) >= 3:
                        col = mf.start(2)
                        by_kind["field"].append({
                            "realpath": rp, "rel_path": rel, "line_0": ln,
                            "char_col": col, "u16_col": utf16_col(line, col),
                            "name": fname, "kind": "field", "line_text": stripped[:100],
                        })
            elif in_enum and brace_depth == block_start_depth + 1:
                mv = re.match(r"^\s+([A-Z][A-Za-z0-9_]{2,})\s*(?:\(|\{|,|$)", line)
                if mv:
                    vname = mv.group(1)
                    if vname not in ("Some", "None", "Ok", "Err"):
                        col = mv.start(1)
                        by_kind["variant"].append({
                            "realpath": rp, "rel_path": rel, "line_0": ln,
                            "char_col": col, "u16_col": utf16_col(line, col),
                            "name": vname, "kind": "variant", "line_text": stripped[:100],
                        })

            # Update brace depth (coarse, skips comments/strings)
            clean_ln = re.sub(r'"(?:\\.|[^"\\])*"', '""', line.split("//", 1)[0])
            brace_depth += clean_ln.count("{") - clean_ln.count("}")
            if brace_depth < 0:
                brace_depth = 0

    # Stratified round-robin pick across symbol kinds
    kinds_order = ["struct", "enum", "trait", "fn", "method", "trait_method", "field", "variant", "type", "const"]
    for k in kinds_order:
        rng.shuffle(by_kind[k])
    picked: list[dict[str, Any]] = []
    per_file: dict[str, int] = defaultdict(int)
    per_name: set[str] = set()
    active = [k for k in kinds_order if by_kind[k]]
    while active and len(picked) < total_target:
        next_active = []
        for k in active:
            if len(picked) >= total_target:
                break
            chosen = None
            while by_kind[k]:
                cand = by_kind[k].pop()
                if per_file[cand["rel_path"]] >= 3 or cand["name"] in per_name:
                    continue
                chosen = cand
                break
            if chosen is not None:
                per_file[chosen["rel_path"]] += 1
                per_name.add(chosen["name"])
                picked.append(chosen)
                if by_kind[k]:
                    next_active.append(k)
        active = next_active
    return picked


def find_block_close_line(lines: list[str], start_ln: int, max_span: int = 80) -> int | None:
    depth = 0
    for j in range(start_ln, min(len(lines), start_ln + max_span)):
        clean = re.sub(r'"(?:\\.|[^"\\])*"', '""', lines[j].split("//", 1)[0])
        depth += clean.count("{") - clean.count("}")
        if depth == 0 and j > start_ln:
            return j
    return None


def compute_line_masks(plain_lines: list[str]) -> tuple[set[int], set[int]]:
    """Return `(non_code_lines, enum_body_lines)` so site discovery skips string/comment interiors and enum defs."""
    non_code: set[int] = set()
    enum_body: set[int] = set()
    in_str = False
    raw_hashes: int | None = None
    in_block_comment = 0

    for ln, line in enumerate(plain_lines):
        if in_str or raw_hashes is not None or in_block_comment > 0:
            non_code.add(ln)
        i = 0
        n = len(line)
        while i < n:
            if in_block_comment > 0:
                if line[i : i + 2] == "/*":
                    in_block_comment += 1
                    i += 2
                elif line[i : i + 2] == "*/":
                    in_block_comment -= 1
                    i += 2
                else:
                    i += 1
            elif raw_hashes is not None:
                if line[i] == '"' and line[i + 1 : i + 1 + raw_hashes] == "#" * raw_hashes:
                    i += 1 + raw_hashes
                    raw_hashes = None
                else:
                    i += 1
            elif in_str:
                if line[i] == "\\":
                    i += 2
                elif line[i] == '"':
                    in_str = False
                    i += 1
                else:
                    i += 1
            else:
                if line[i : i + 2] == "//":
                    break
                if line[i : i + 2] == "/*":
                    in_block_comment += 1
                    i += 2
                elif (line[i] == "r" or line[i : i + 2] == "br") and (
                    i == 0 or not (line[i - 1].isalnum() or line[i - 1] == "_")
                ):
                    j = i + (2 if line[i : i + 2] == "br" else 1)
                    h = 0
                    while j < n and line[j] == "#":
                        h += 1
                        j += 1
                    if j < n and line[j] == '"':
                        raw_hashes = h
                        i = j + 1
                    else:
                        i += 1
                elif line[i] == '"':
                    in_str = True
                    i += 1
                else:
                    i += 1

    # Mark line ranges strictly inside `enum Name { ... }` definitions.
    enum_re = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?enum\s+[A-Za-z_][A-Za-z0-9_]*\b")
    for ln, line in enumerate(plain_lines):
        if ln in non_code:
            continue
        if enum_re.match(line) and "{" in line and "}" not in line:
            close_ln = find_block_close_line(plain_lines, ln, max_span=250)
            if close_ln:
                for j in range(ln + 1, close_ln):
                    enum_body.add(j)
    return non_code, enum_body


def hash_repo_rs_files(src_repo: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for rp, rel in list_ws_rs_files(os.path.realpath(src_repo)):
        try:
            out[rel] = hashlib.sha256(open(rp, "rb").read()).hexdigest()
        except OSError:
            pass
    return out


def discover_code_action_sites(ws_dir: str, rs_files: list[tuple[str, str]], rng, per_action: int) -> dict[str, list[dict[str, Any]]]:
    """Discover real in-situ mutation sites for all 4 structural code actions."""
    struct_lits: list[dict[str, Any]] = []
    match_blocks: list[dict[str, Any]] = []
    trait_impls: list[dict[str, Any]] = []
    use_imports: list[dict[str, Any]] = []

    for rp, rel in rs_files:
        try:
            src = open(rp, "r", encoding="utf-8", errors="replace").read()
        except OSError:
            continue
        lines = src.splitlines(keepends=True)
        plain_lines = [l.rstrip("\r\n") for l in lines]
        non_code_lines, enum_body_lines = compute_line_masks(plain_lines)

        # 1. Auto-import sites: single-item `use path::to::Sym;` where `Sym` appears later in file
        for ln, line in enumerate(plain_lines[:120]):
            if ln in non_code_lines:
                continue
            m = USE_SINGLE_RE.match(line)
            if not m or line.lstrip().startswith("pub "):
                continue
            path = m.group(2)
            sym = path.rsplit("::", 1)[-1]
            if sym in RUST_KW or sym in ("self", "super", "crate", "Result", "Option", "Error", "Vec", "String", "Box", "Arc", "Rc", "HashMap", "HashSet", "Path", "PathBuf", "fmt", "io"):
                continue
            # Ensure no `#[cfg(...)]` right above the use
            if ln > 0 and plain_lines[ln - 1].lstrip().startswith("#["):
                continue
            # Find a clean usage of `sym` in code body (not in comments/strings/use/mod)
            usage_re = re.compile(rf"\b{re.escape(sym)}\b")
            for uln in range(ln + 1, len(plain_lines)):
                if uln in non_code_lines:
                    continue
                ul = plain_lines[uln]
                us = ul.lstrip()
                if not us or us.startswith(("//", "/*", "*", "#", "use ", "pub use ", "mod ")):
                    continue
                code_part = re.sub(r'"(?:\\.|[^"\\])*"', '""', ul.split("//", 1)[0])
                um = usage_re.search(code_part)
                if um:
                    # Skip if preceded by `::` or `.` (already qualified or method)
                    before = code_part[: um.start()].rstrip()
                    if before.endswith(("::", ".", "fn", "struct", "enum", "trait", "type")):
                        continue
                    # Locate exact column in original line (safe when no string preceded match)
                    um_orig = usage_re.search(ul.split("//", 1)[0])
                    if not um_orig or '"' in ul[: um_orig.start()]:
                        continue
                    use_imports.append({
                        "realpath": rp, "rel_path": rel,
                        "use_line": ln, "use_path": path, "sym": sym,
                        "usage_line": uln, "usage_char": um_orig.start(),
                        "line_text": us[:95],
                    })
                    break

        # 2. Structural blocks: struct literals, match arms, trait impls
        for ln, line in enumerate(plain_lines):
            if ln in non_code_lines:
                continue
            # Struct literals (multi-line, >= 2 fields, no `..`; never enum variant declarations!)
            ms = STRUCT_LIT_RE.match(line)
            if ms and ln not in enum_body_lines:
                close_ln = find_block_close_line(plain_lines, ln, max_span=35)
                if close_ln and close_ln - ln >= 3:
                    body_lines = plain_lines[ln + 1 : close_ln]
                    if not any(".." in bl for bl in body_lines) and not any("#[" in bl for bl in body_lines):
                        # Find a simple single-line `field: expr,` line at depth 1 inside the literal
                        field_lns = []
                        d = 0
                        for off, bl in enumerate(body_lines):
                            bs = bl.strip()
                            if d == 0 and re.match(r"^[a-z_][a-z0-9_]*\s*(?::\s*[^,\n]+)?,\s*$", bs):
                                field_lns.append(ln + 1 + off)
                            clean = re.sub(r'"(?:\\.|[^"\\])*"', '""', bl.split("//", 1)[0])
                            d += clean.count("{") + clean.count("(") + clean.count("[") - clean.count("}") - clean.count(")") - clean.count("]")
                        if len(field_lns) >= 2:
                            struct_lits.append({
                                "realpath": rp, "rel_path": rel,
                                "open_line": ln, "close_line": close_ln,
                                "delete_line": field_lns[-1],
                                "struct_name": ms.group(2),
                                "line_text": line.strip()[:95],
                            })

            # Match blocks (multi-line, >= 2 arms, no wildcard `_ =>`, no `if` guard)
            mm = MATCH_HDR_RE.match(line)
            if mm and len(line) - len(line.lstrip()) >= 4:
                close_ln = find_block_close_line(plain_lines, ln, max_span=45)
                if close_ln and close_ln - ln >= 3:
                    body_lines = plain_lines[ln + 1 : close_ln]
                    body_join = "\n".join(body_lines)
                    if not re.search(r"^\s*_\s*=>", body_join, re.M) and "#[" not in body_join:
                        # Find single-line arm lines `Enum::Var... => ...` at depth 0 inside match
                        arm_lns = []
                        d = 0
                        for off, bl in enumerate(body_lines):
                            bs = bl.strip()
                            if d == 0 and "=>" in bs and re.match(r"^[A-Z][A-Za-z0-9_:]*", bs) and bs.endswith(","):
                                arm_lns.append(ln + 1 + off)
                            clean = re.sub(r'"(?:\\.|[^"\\])*"', '""', bl.split("//", 1)[0])
                            d += clean.count("{") + clean.count("(") + clean.count("[") - clean.count("}") - clean.count(")") - clean.count("]")
                        if len(arm_lns) >= 2:
                            match_blocks.append({
                                "realpath": rp, "rel_path": rel,
                                "open_line": ln, "close_line": close_ln,
                                "delete_line": arm_lns[-1],
                                "line_text": line.strip()[:95],
                            })

            # Trait impl blocks (`impl Trait for Type { ... }`)
            mi = TRAIT_IMPL_RE.match(line)
            if mi and len(mi.group(1)) == 0:
                close_ln = find_block_close_line(plain_lines, ln, max_span=80)
                if close_ln and close_ln - ln >= 3:
                    body_lines = plain_lines[ln + 1 : close_ln]
                    if any(re.match(r"^\s+(?:unsafe\s+)?(?:async\s+)?fn\s+", bl) for bl in body_lines):
                        trait_impls.append({
                            "realpath": rp, "rel_path": rel,
                            "open_line": ln, "close_line": close_ln,
                            "trait_name": mi.group(2).strip(),
                            "self_ty": mi.group(3).strip(),
                            "line_text": line.strip()[:95],
                        })

    def pick_diverse(items: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
        rng.shuffle(items)
        out: list[dict[str, Any]] = []
        pf: dict[str, int] = defaultdict(int)
        for it in items:
            if len(out) >= n:
                break
            if pf[it["rel_path"]] >= 2:
                continue
            pf[it["rel_path"]] += 1
            out.append(it)
        return out

    return {
        "fill_struct_fields": pick_diverse(struct_lits, per_action),
        "fill_match_arms": pick_diverse(match_blocks, per_action),
        "implement_missing_members": pick_diverse(trait_impls, per_action),
        "auto_import": pick_diverse(use_imports, per_action),
    }


def run_repo_refactor_bench(
    repo_cfg: dict[str, Any],
    rsym_bin: str,
    lsp_bin: str,
    rename_samples: int,
    action_samples: int,
    seed: int,
) -> dict[str, Any]:
    repo_name = repo_cfg["name"]
    src_repo = repo_cfg["path"]
    check_args = repo_cfg["check_args"]
    rng = make_repo_rng(seed, repo_name, "refactor_compile_exam2")

    # 1. Snapshot source-repo SHA-256, create isolated copy & warm cargo check baseline
    src_hashes_before = hash_repo_rs_files(src_repo)
    print(f"[refactor] preparing isolated copy for {repo_name} ...", flush=True)
    ws_dir = prepare_isolated_copy(repo_name, src_repo)
    target_dir = os.path.join(TMP_CARGO_TARGETS_ROOT, repo_name)
    os.makedirs(target_dir, exist_ok=True)

    base_ok, base_check_ms, base_errs = run_cargo_check(ws_dir, target_dir, check_args)
    if not base_ok:
        raise RuntimeError(f"Baseline cargo check failed on {repo_name}: {base_errs}")
    # Second check measures warm incremental baseline
    base_ok2, warm_check_ms, _ = run_cargo_check(ws_dir, target_dir, check_args)
    assert base_ok2
    print(f"[refactor] {repo_name}: baseline cargo check PASS (cold={base_check_ms:.0f}ms, warm={warm_check_ms:.0f}ms)", flush=True)

    # 2. Index isolated copy with rsym
    world_path = os.path.join(ws_dir, ".rsym", "world.ridx")
    os.makedirs(os.path.dirname(world_path), exist_ok=True)
    env = toolchain_env()
    subprocess.run(
        [rsym_bin, "--json", "index", "--force", "--manifest-path", os.path.join(ws_dir, "Cargo.toml"), "--world", world_path],
        env=env,
        check=True,
        capture_output=True,
    )

    rs_files = list_ws_rs_files(ws_dir)
    rename_cands = discover_rename_candidates(ws_dir, rs_files, rng, rename_samples)
    action_sites = discover_code_action_sites(ws_dir, rs_files, rng, action_samples)

    # Start persistent rsym-lsp on the isolated workspace copy.
    # Disable fallback disk-polling because this harness mutates & restores disk files
    # externally during `cargo check` while testing against the initial static snapshot.
    lsp_env = dict(env)
    lsp_env["RSYM_FALLBACK_POLL_MS"] = "0"
    client = GenericLspClient(
        [lsp_bin, "--manifest-path", os.path.join(ws_dir, "Cargo.toml"), "--world", world_path, "--no-diagnostics"],
        env=lsp_env,
    )
    client.request("initialize", {"rootUri": file_uri(ws_dir), "capabilities": {}})
    client.notify("initialized", {})
    client.wait_rsym_ready(timeout=60.0)

    rename_stats = {
        "sampled": len(rename_cands),
        "prepare_eligible": 0,
        "applied_compile_pass": 0,
        "applied_compile_fail": 0,
        "clean_refused": 0,
        "invalid_edit_error": 0,
        "multi_file_applied": 0,
        "total_edits_applied": 0,
        "by_kind": defaultdict(lambda: {"sampled": 0, "pass": 0, "fail": 0, "refused": 0}),
        "latencies_ms": [],
        "compile_failures": [],
        "refusal_reasons": defaultdict(int),
    }

    adversarial_stats = {
        "total": 0,
        "refused_safely": 0,
        "unsafely_applied": 0,
        "failures": [],
    }

    action_results: dict[str, dict[str, Any]] = {}

    try:
        # -----------------------------------------------------------------
        # PART A: Cross-file `textDocument/rename` -> `cargo check`
        # -----------------------------------------------------------------
        for c in rename_cands:
            rp = c["realpath"]
            uri = file_uri(rp)
            pos = {"line": c["line_0"], "character": c["u16_col"]}
            kind = c["kind"]
            rename_stats["by_kind"][kind]["sampled"] += 1

            prep_resp, _ = client.request("textDocument/prepareRename", {"textDocument": {"uri": uri}, "position": pos})
            if prep_resp.get("result") is not None:
                rename_stats["prepare_eligible"] += 1

            new_name = f"rsym_rn_{c['name']}"
            rn_resp, dt = client.request(
                "textDocument/rename",
                {"textDocument": {"uri": uri}, "position": pos, "newName": new_name},
            )
            rename_stats["latencies_ms"].append(dt)

            if rn_resp.get("error") is not None or rn_resp.get("result") is None:
                rename_stats["clean_refused"] += 1
                rename_stats["by_kind"][kind]["refused"] += 1
                reason = str((rn_resp.get("error") or {}).get("message", "null"))[:80]
                rename_stats["refusal_reasons"][reason] += 1
                continue

            edit_map = extract_workspace_edit_map(rn_resp.get("result"))
            if not edit_map:
                rename_stats["clean_refused"] += 1
                rename_stats["by_kind"][kind]["refused"] += 1
                rename_stats["refusal_reasons"]["empty_workspace_edit"] += 1
                continue

            # Validate & apply all edits atomically in memory first, then write & cargo check
            originals: dict[str, str] = {}
            patched: dict[str, str] = {}
            bad_err: str | None = None
            tot_edits = 0
            for fpath, edits in edit_map.items():
                if os.path.commonpath([ws_dir, fpath]) != ws_dir:
                    bad_err = f"edit escapes workspace: {fpath}"
                    break
                orig = open(fpath, "r", encoding="utf-8").read()
                originals[fpath] = orig
                new_src, err = apply_text_edits_checked(orig, edits)
                if err is not None or new_src is None:
                    bad_err = f"{os.path.relpath(fpath, ws_dir)}: {err}"
                    break
                patched[fpath] = new_src
                tot_edits += len(edits)

            if bad_err is not None:
                rename_stats["invalid_edit_error"] += 1
                rename_stats["compile_failures"].append({
                    "symbol": c["name"], "kind": kind, "file": c["rel_path"], "line": c["line_0"] + 1,
                    "error_kind": "invalid_edit", "errors": [bad_err],
                })
                continue

            try:
                for fpath, new_src in patched.items():
                    with open(fpath, "w", encoding="utf-8") as wf:
                        wf.write(new_src)
                ok, _, errs = run_cargo_check(ws_dir, target_dir, check_args)
            finally:
                for fpath, orig in originals.items():
                    with open(fpath, "w", encoding="utf-8") as wf:
                        wf.write(orig)

            rename_stats["total_edits_applied"] += tot_edits
            if len(patched) > 1:
                rename_stats["multi_file_applied"] += 1
            if ok:
                rename_stats["applied_compile_pass"] += 1
                rename_stats["by_kind"][kind]["pass"] += 1
            else:
                rename_stats["applied_compile_fail"] += 1
                rename_stats["by_kind"][kind]["fail"] += 1
                rename_stats["compile_failures"].append({
                    "symbol": c["name"],
                    "kind": kind,
                    "file": c["rel_path"],
                    "line": c["line_0"] + 1,
                    "files_edited": len(patched),
                    "edits_count": tot_edits,
                    "error_kind": "cargo_check_fail",
                    "errors": errs[:4],
                })

        # Adversarial fail-closed rename probes
        # 1. Keyword rename on first 3 sampled workspace defs
        for c in rename_cands[:3]:
            adversarial_stats["total"] += 1
            resp, _ = client.request(
                "textDocument/rename",
                {"textDocument": {"uri": file_uri(c["realpath"])}, "position": {"line": c["line_0"], "character": c["u16_col"]}, "newName": "match"},
            )
            if resp.get("error") is not None or resp.get("result") is None:
                adversarial_stats["refused_safely"] += 1
            else:
                adversarial_stats["unsafely_applied"] += 1
                adversarial_stats["failures"].append({"case": "keyword_match", "symbol": c["name"]})

        # 2. External std symbol rename (`String` / `Vec` / `Option` in workspace files)
        ext_found = 0
        for rp, rel in rs_files:
            if ext_found >= 3:
                break
            lines = open(rp, "r", encoding="utf-8", errors="replace").read().splitlines()
            for ln, line in enumerate(lines):
                m = re.search(r"\b(String|Vec|Option)\b", line.split("//", 1)[0])
                if m and not line.lstrip().startswith(("use ", "pub use ")):
                    adversarial_stats["total"] += 1
                    resp, _ = client.request(
                        "textDocument/rename",
                        {"textDocument": {"uri": file_uri(rp)}, "position": {"line": ln, "character": utf16_col(line, m.start(1))}, "newName": "RsymBadExt"},
                    )
                    if resp.get("error") is not None or resp.get("result") is None:
                        adversarial_stats["refused_safely"] += 1
                    else:
                        adversarial_stats["unsafely_applied"] += 1
                        adversarial_stats["failures"].append({"case": f"external_{m.group(1)}", "file": rel, "line": ln + 1})
                    ext_found += 1
                    break

        # 3. Sibling collision rename: find two defs in the same file at indent 0 of same kind
        for rp, rel in rs_files:
            lines = open(rp, "r", encoding="utf-8", errors="replace").read().splitlines()
            top_fns = []
            for ln, line in enumerate(lines):
                m = TOP_DECL_RE.match(line)
                if m and len(m.group(1)) == 0 and m.group(2) == "fn" and m.group(3) not in RUST_KW:
                    top_fns.append((ln, utf16_col(line, m.start(3)), m.group(3)))
            if len(top_fns) >= 2:
                adversarial_stats["total"] += 1
                ln0, col0, n0 = top_fns[0]
                _, _, n1 = top_fns[1]
                resp, _ = client.request(
                    "textDocument/rename",
                    {"textDocument": {"uri": file_uri(rp)}, "position": {"line": ln0, "character": col0}, "newName": n1},
                )
                if resp.get("error") is not None or resp.get("result") is None:
                    adversarial_stats["refused_safely"] += 1
                else:
                    adversarial_stats["unsafely_applied"] += 1
                    adversarial_stats["failures"].append({"case": "sibling_collision", "file": rel, "from": n0, "to": n1})
                break

        # -----------------------------------------------------------------
        # PART B: Structural Code Actions -> `cargo check` closed loop
        # -----------------------------------------------------------------
        opened_ver: dict[str, int] = {}

        def sync_doc(rp: str, text: str) -> str:
            uri = file_uri(rp)
            if rp not in opened_ver:
                opened_ver[rp] = 1
                client.notify("textDocument/didOpen", {"textDocument": {"uri": uri, "languageId": "rust", "version": 1, "text": text}})
            else:
                opened_ver[rp] += 1
                client.notify("textDocument/didChange", {"textDocument": {"uri": uri, "version": opened_ver[rp]}, "contentChanges": [{"text": text}]})
            return uri

        def eval_action_kind(kind_name: str, sites: list[dict[str, Any]], build_mutation, match_title):
            verified_broken = 0
            offered = 0
            compile_pass = 0
            compile_fail = 0
            invalid_edit = 0
            lats: list[float] = []
            fails: list[dict[str, Any]] = []
            missed_offers: list[dict[str, Any]] = []

            for s in sites:
                rp = s["realpath"]
                orig = open(rp, "r", encoding="utf-8").read()
                mut_text, q_line, q_col_u16 = build_mutation(orig, s)
                if mut_text is None:
                    continue

                # Confirm the mutated buffer genuinely fails `cargo check` (so passing afterwards is real!)
                try:
                    with open(rp, "w", encoding="utf-8") as wf:
                        wf.write(mut_text)
                    still_ok, _, _ = run_cargo_check(ws_dir, target_dir, check_args)
                finally:
                    with open(rp, "w", encoding="utf-8") as wf:
                        wf.write(orig)

                if still_ok:
                    # Mutation didn't break compilation (e.g. cfg-inactive or redundant import); skip!
                    continue
                verified_broken += 1

                uri = sync_doc(rp, mut_text)
                resp, dt = client.request(
                    "textDocument/codeAction",
                    {
                        "textDocument": {"uri": uri},
                        "range": {"start": {"line": q_line, "character": q_col_u16}, "end": {"line": q_line, "character": q_col_u16}},
                        "context": {"diagnostics": []},
                    },
                )
                lats.append(dt)
                actions = resp.get("result") or []
                chosen = None
                if isinstance(actions, list):
                    for act in actions:
                        if isinstance(act, dict) and match_title(str(act.get("title", "")), s):
                            chosen = act
                            break

                if chosen is None:
                    missed_offers.append({
                        "file": s["rel_path"],
                        "line": q_line + 1,
                        "returned_titles": [str(a.get("title", "")) for a in (actions if isinstance(actions, list) else [])][:5],
                        "snippet": s.get("line_text", ""),
                    })
                    sync_doc(rp, orig)
                    continue

                offered += 1
                edit_map = extract_workspace_edit_map(chosen.get("edit"))
                if not edit_map or rp not in edit_map:
                    invalid_edit += 1
                    fails.append({"file": s["rel_path"], "line": q_line + 1, "title": chosen.get("title"), "errors": ["missing edit for file"]})
                    sync_doc(rp, orig)
                    continue

                patched_src, err = apply_text_edits_checked(mut_text, edit_map[rp])
                if err is not None or patched_src is None:
                    invalid_edit += 1
                    fails.append({"file": s["rel_path"], "line": q_line + 1, "title": chosen.get("title"), "errors": [err]})
                    sync_doc(rp, orig)
                    continue

                try:
                    with open(rp, "w", encoding="utf-8") as wf:
                        wf.write(patched_src)
                    ok, _, errs = run_cargo_check(ws_dir, target_dir, check_args)
                finally:
                    with open(rp, "w", encoding="utf-8") as wf:
                        wf.write(orig)
                    sync_doc(rp, orig)

                if ok:
                    compile_pass += 1
                else:
                    compile_fail += 1
                    fails.append({
                        "file": s["rel_path"],
                        "line": q_line + 1,
                        "title": chosen.get("title"),
                        "snippet": s.get("line_text", ""),
                        "errors": errs[:4],
                    })

            return {
                "action": kind_name,
                "verified_broken_sites": verified_broken,
                "offered": offered,
                "offer_rate": round(offered / verified_broken, 4) if verified_broken else 0.0,
                "compile_pass": compile_pass,
                "compile_fail": compile_fail,
                "invalid_edit": invalid_edit,
                "soundness_rate": round(compile_pass / offered, 4) if offered else 1.0,
                "p50_ms": round(percentile(lats, 50), 2),
                "p95_ms": round(percentile(lats, 95), 2),
                "compile_failures": fails[:8],
                "missed_offers": missed_offers[:6],
            }

        # Action 1: Fill missing struct fields
        def mut_struct_field(orig: str, s: dict[str, Any]):
            lines = orig.splitlines(keepends=True)
            del_ln = s["delete_line"]
            if del_ln >= len(lines):
                return None, 0, 0
            mut = list(lines)
            mut[del_ln] = ""
            # Place cursor right inside the `{` of the struct literal
            open_ln = s["open_line"]
            brace_pos = lines[open_ln].rfind("{")
            return "".join(mut), open_ln, utf16_col(lines[open_ln], brace_pos + 1)

        action_results["fill_struct_fields"] = eval_action_kind(
            "fill_struct_fields",
            action_sites["fill_struct_fields"],
            mut_struct_field,
            lambda title, _s: title.startswith("Fill missing fields"),
        )

        # Action 2: Fill match arms
        def mut_match_arm(orig: str, s: dict[str, Any]):
            lines = orig.splitlines(keepends=True)
            del_ln = s["delete_line"]
            if del_ln >= len(lines):
                return None, 0, 0
            mut = list(lines)
            mut[del_ln] = ""
            open_ln = s["open_line"]
            brace_pos = lines[open_ln].rfind("{")
            return "".join(mut), open_ln, utf16_col(lines[open_ln], brace_pos)

        action_results["fill_match_arms"] = eval_action_kind(
            "fill_match_arms",
            action_sites["fill_match_arms"],
            mut_match_arm,
            lambda title, _s: title == "Fill match arms",
        )

        # Action 3: Implement missing trait members
        def mut_trait_impl(orig: str, s: dict[str, Any]):
            lines = orig.splitlines(keepends=True)
            open_ln = s["open_line"]
            close_ln = s["close_line"]
            if close_ln >= len(lines):
                return None, 0, 0
            mut = list(lines)
            # Clear everything inside `impl Trait for Type { ... }`
            for j in range(open_ln + 1, close_ln):
                mut[j] = ""
            brace_pos = lines[open_ln].rfind("{")
            return "".join(mut), open_ln, utf16_col(lines[open_ln], brace_pos + 1)

        action_results["implement_missing_members"] = eval_action_kind(
            "implement_missing_members",
            action_sites["implement_missing_members"],
            mut_trait_impl,
            lambda title, _s: title == "Implement missing members",
        )

        # Action 4: Auto-import unresolved symbol
        def mut_auto_import(orig: str, s: dict[str, Any]):
            lines = orig.splitlines(keepends=True)
            use_ln = s["use_line"]
            usage_ln = s["usage_line"]
            if usage_ln >= len(lines):
                return None, 0, 0
            mut = list(lines)
            mut[use_ln] = "// removed import\n"
            col_u16 = utf16_col(lines[usage_ln], s["usage_char"])
            return "".join(mut), usage_ln, col_u16

        def match_auto_import(title: str, s: dict[str, Any]) -> bool:
            if not (title.startswith("Import `") or title.startswith("Qualify as `")):
                return False
            # Match both direct imports (`Import `std::fs``) and merged braced imports
            # (`Import `std::{collections::BTreeMap, fs}``)!
            sym = s["sym"]
            return bool(re.search(rf"(?:^|::|\{{|,\s*){re.escape(sym)}(?:\}}|`|,)", title))

        action_results["auto_import"] = eval_action_kind(
            "auto_import",
            action_sites["auto_import"],
            mut_auto_import,
            match_auto_import,
        )

        mem_peak = measure_pid_memory(client.proc.pid)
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
        shutil.rmtree(ws_dir, ignore_errors=True)
        src_hashes_after = hash_repo_rs_files(src_repo)
        if src_hashes_before != src_hashes_after:
            raise RuntimeError(f"Source repository {src_repo} was mutated during isolated refactor benchmark!")

    rn_applied = rename_stats["applied_compile_pass"] + rename_stats["applied_compile_fail"]
    rn_summary = {
        "sampled": rename_stats["sampled"],
        "prepare_eligible": rename_stats["prepare_eligible"],
        "applied": rn_applied,
        "applied_compile_pass": rename_stats["applied_compile_pass"],
        "applied_compile_fail": rename_stats["applied_compile_fail"],
        "clean_refused": rename_stats["clean_refused"],
        "invalid_edit_error": rename_stats["invalid_edit_error"],
        "multi_file_applied": rename_stats["multi_file_applied"],
        "total_edits_applied": rename_stats["total_edits_applied"],
        "compile_soundness_rate": round(rename_stats["applied_compile_pass"] / rn_applied, 4) if rn_applied else 1.0,
        "p50_ms": round(percentile(rename_stats["latencies_ms"], 50), 2),
        "p95_ms": round(percentile(rename_stats["latencies_ms"], 95), 2),
        "by_kind": dict(rename_stats["by_kind"]),
        "top_refusals": sorted(rename_stats["refusal_reasons"].items(), key=lambda kv: -kv[1])[:8],
        "compile_failures": rename_stats["compile_failures"][:10],
    }

    return {
        "repo": repo_name,
        "warm_cargo_check_ms": round(warm_check_ms, 1),
        "phys_mb": round(mem_peak.get("phys_footprint_mb", 0.0), 2),
        "rss_mb": round(mem_peak.get("ps_rss_mb", 0.0), 2),
        "rename": rn_summary,
        "adversarial_refusal": adversarial_stats,
        "code_actions": action_results,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Exam 2: Compile-verified refactoring & code-action benchmark")
    ap.add_argument("--bin-dir", default=os.path.join(REPO_ROOT, "target", "release"))
    ap.add_argument("--rename-samples", type=int, default=24)
    ap.add_argument("--action-samples", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261228)
    ap.add_argument("--repos", nargs="*")
    ap.add_argument("--out", default=DEFAULT_OUT_PATH)
    args = ap.parse_args()

    rsym_bin = os.path.join(args.bin_dir, "rsym")
    lsp_bin = os.path.join(args.bin_dir, "rsym-lsp")
    repos = DEFAULT_BENCH_REPOS
    if args.repos:
        want = set(args.repos)
        repos = [r for r in repos if r["name"] in want]

    repo_results: list[dict[str, Any]] = []
    for cfg in repos:
        res = run_repo_refactor_bench(cfg, rsym_bin, lsp_bin, args.rename_samples, args.action_samples, args.seed)
        repo_results.append(res)
        rn = res["rename"]
        adv = res["adversarial_refusal"]
        print(
            f"[refactor] {res['repo']}: RENAME pass={rn['applied_compile_pass']}/{rn['applied']} "
            f"(fail={rn['applied_compile_fail']}, refused={rn['clean_refused']}, multi_file={rn['multi_file_applied']}, "
            f"P95={rn['p95_ms']}ms) | ADV refused={adv['refused_safely']}/{adv['total']} | phys={res['phys_mb']}MiB",
            flush=True,
        )
        for aname, av in res["code_actions"].items():
            print(
                f"    action:{aname:26s} | offered={av['offered']:2d}/{av['verified_broken_sites']:2d} ({av['offer_rate']*100:5.1f}%) "
                f"| compile_pass={av['compile_pass']:2d}/{av['offered']:2d} (fail={av['compile_fail']}) "
                f"| P95={av['p95_ms']:5.1f}ms",
                flush=True,
            )

    # Aggregate
    tot_rn_sampled = sum(r["rename"]["sampled"] for r in repo_results)
    tot_rn_applied = sum(r["rename"]["applied"] for r in repo_results)
    tot_rn_pass = sum(r["rename"]["applied_compile_pass"] for r in repo_results)
    tot_rn_fail = sum(r["rename"]["applied_compile_fail"] for r in repo_results)
    tot_rn_refused = sum(r["rename"]["clean_refused"] for r in repo_results)
    tot_rn_invalid = sum(r["rename"]["invalid_edit_error"] for r in repo_results)
    tot_rn_multi = sum(r["rename"]["multi_file_applied"] for r in repo_results)
    tot_adv = sum(r["adversarial_refusal"]["total"] for r in repo_results)
    tot_adv_ref = sum(r["adversarial_refusal"]["refused_safely"] for r in repo_results)

    agg_actions: dict[str, dict[str, Any]] = {}
    for aname in ["fill_struct_fields", "fill_match_arms", "implement_missing_members", "auto_import"]:
        vb = sum(r["code_actions"][aname]["verified_broken_sites"] for r in repo_results)
        of = sum(r["code_actions"][aname]["offered"] for r in repo_results)
        cp = sum(r["code_actions"][aname]["compile_pass"] for r in repo_results)
        cf = sum(r["code_actions"][aname]["compile_fail"] for r in repo_results)
        ie = sum(r["code_actions"][aname]["invalid_edit"] for r in repo_results)
        agg_actions[aname] = {
            "verified_broken_sites": vb,
            "offered": of,
            "offer_rate": round(of / vb, 4) if vb else 0.0,
            "compile_pass": cp,
            "compile_fail": cf,
            "invalid_edit": ie,
            "soundness_rate": round(cp / of, 4) if of else 1.0,
            "max_p95_ms": round(max((r["code_actions"][aname]["p95_ms"] for r in repo_results), default=0.0), 2),
        }

    tot_act_vb = sum(v["verified_broken_sites"] for v in agg_actions.values())
    tot_act_of = sum(v["offered"] for v in agg_actions.values())
    tot_act_cp = sum(v["compile_pass"] for v in agg_actions.values())
    tot_act_cf = sum(v["compile_fail"] for v in agg_actions.values())

    payload = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "platform": f"{platform.system().lower()}_{platform.machine().lower()}",
        "seed": args.seed,
        "aggregate": {
            "repos": len(repo_results),
            "rename_sampled": tot_rn_sampled,
            "rename_applied": tot_rn_applied,
            "rename_compile_pass": tot_rn_pass,
            "rename_compile_fail": tot_rn_fail,
            "rename_clean_refused": tot_rn_refused,
            "rename_invalid_edit": tot_rn_invalid,
            "rename_multi_file_applied": tot_rn_multi,
            "rename_soundness_rate": round(tot_rn_pass / tot_rn_applied, 4) if tot_rn_applied else 1.0,
            "adversarial_total": tot_adv,
            "adversarial_refused": tot_adv_ref,
            "adversarial_refusal_rate": round(tot_adv_ref / tot_adv, 4) if tot_adv else 1.0,
            "actions_verified_broken": tot_act_vb,
            "actions_offered": tot_act_of,
            "actions_offer_rate": round(tot_act_of / tot_act_vb, 4) if tot_act_vb else 0.0,
            "actions_compile_pass": tot_act_cp,
            "actions_compile_fail": tot_act_cf,
            "actions_soundness_rate": round(tot_act_cp / tot_act_of, 4) if tot_act_of else 1.0,
            "total_broken_builds": tot_rn_fail + tot_act_cf + tot_rn_invalid,
            "max_phys_mb": round(max((r["phys_mb"] for r in repo_results), default=0.0), 2),
            "by_action": agg_actions,
        },
        "repos": repo_results,
    }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(sanitize_json_payload(payload), f, indent=2)
    print(f"[refactor] wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
