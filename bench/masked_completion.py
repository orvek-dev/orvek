#!/usr/bin/env python3
"""
Zero-oracle real-code Masked Completion benchmark for `rsym-lsp`.

Scans workspace `.rs` files using a clean Rust lexical scanner (skipping line/nested-block
comments, normal/byte/c/raw strings, char literals, attributes, macro invocations, and
`use` statements) for real:
  - `.ident`  (dot member access: method / field)
  - `::ident` (associated item / qualified path)

Evaluates 3 honest completion tiers in-memory (never mutating any file on disk):
  - Tier 1 (`masked_replacement`): masks only the target identifier (0 prefix chars leaked;
    inserts a single space ONLY when immediately followed by `.` or `:` to prevent token fusion).
    Preserves exact historical apples-to-apples comparisons & `scorecard.py` schema.
  - Tier 2 (`realistic_typing`): strips trailing `(args...)`, chained `.method()` / `::seg` /
    `?` / binary-op tail after the cursor on the edited line (preserving outer closing delimiters
    and multiline block `{` so file structure stays balanced while eliminating future lookahead).
  - Tier 3 (`prefix_tiers`): evaluates 0-char, 1-char, 2-char, and 3-char prefixes on the
    realistic truncated buffer (measuring how many keystrokes until the target reaches #1).

Scores Recall@All, Recall@5, Recall@1, MRR (overall + `dot` vs `path`), P50/P95 ms,
and server RSS / Physical footprint.

Usage:
  python3 bench/masked_completion.py --samples 400
  python3 bench/masked_completion.py --repos ripgrep-14.1.1 --samples 300
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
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

from parity_vs_ra import (  # noqa: E402
    GenericLspClient,
    file_uri,
    measure_pid_memory,
    percentile,
)
from scip_parity import (  # noqa: E402
    ALL_FEATURES_REPOS,
    ALL_FEATURES_WORLDS_DIR,
    APPSTACK_REPOS,
    APPSTACK_WORLDS_DIR,
    DEFAULT_LSP_BIN,
    DEFAULT_RSYM_BIN,
    DEFAULT_REPOS,
    DEFAULT_WORLDS_DIR,
    HOLDOUT_REPOS,
    HOLDOUT_WORLDS_DIR,
    ensure_rsym_world,
    is_non_indexed_target_relpath,
    make_repo_rng,
    sanitize_json_payload,
    sanitize_output_path,
    toolchain_env,
)

DEFAULT_OUT_PATH = os.path.join(REPO_ROOT, "bench", "results", "corpus_masked_completion.json")
HOLDOUT_OUT_PATH = os.path.join(REPO_ROOT, "bench", "results", "holdout_masked_completion.json")
APPSTACK_OUT_PATH = os.path.join(REPO_ROOT, "bench", "results", "appstack_masked_completion.json")
ALL_FEATURES_OUT_PATH = os.path.join(REPO_ROOT, "bench", "results", "all_features_masked_completion.json")

RUST_KEYWORDS = frozenset(
    {
        "as", "async", "await", "break", "const", "continue", "crate", "dyn",
        "else", "enum", "extern", "false", "fn", "for", "if", "impl", "in",
        "let", "loop", "match", "mod", "move", "mut", "pub", "ref", "return",
        "self", "Self", "static", "struct", "super", "trait", "true", "type",
        "unsafe", "use", "where", "while", "abstract", "become", "box", "do",
        "final", "macro", "override", "priv", "try", "typeof", "unsized",
        "virtual", "yield", "gen",
    }
)


@dataclass(frozen=True)
class CompletionSite:
    realpath: str
    rel_path: str
    kind: str  # "dot" or "path"
    line_0: int
    start_char_0: int  # Python str offset within line
    end_char_0: int
    start_u16_0: int
    end_u16_0: int
    ident: str
    next_char: str
    line_text: str


# ---------------------------------------------------------------------------
# Clean Pure-Python Rust Lexical Scanner
# ---------------------------------------------------------------------------


def _is_ident_start(ch: str) -> bool:
    return ch == "_" or ("a" <= ch <= "z") or ("A" <= ch <= "Z")


def _is_ident_cont(ch: str) -> bool:
    return _is_ident_start(ch) or ("0" <= ch <= "9")


def _build_line_offsets(src: str) -> list[int]:
    """Return char offset of the start of each `\n`-delimited line."""
    starts = [0]
    idx = 0
    while True:
        nl = src.find("\n", idx)
        if nl < 0:
            break
        starts.append(nl + 1)
        idx = nl + 1
    return starts


def _offset_to_line_col(line_starts: list[int], lines: list[str], offset: int) -> tuple[int, int, int]:
    """Binary-search char offset -> (line_0, char_col_0, utf16_col_0)."""
    lo, hi = 0, len(line_starts) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if line_starts[mid] <= offset:
            lo = mid
        else:
            hi = mid - 1
    col_char = offset - line_starts[lo]
    col_u16 = len(lines[lo][:col_char].encode("utf-16-le")) // 2
    return lo, col_char, col_u16


def _skip_string_literal(src: str, pos: int) -> int:
    """Given `pos` pointing at opening `"`, return index right after closing `"`."""
    n = len(src)
    pos += 1
    while pos < n:
        c = src[pos]
        if c == "\\":
            pos += 2
            continue
        if c == '"':
            return pos + 1
        pos += 1
    return n


def _skip_raw_string(src: str, pos: int) -> int | None:
    """If `pos` starts `r#*\"`, `br#*\"`, or `cr#*\"`, skip to after closing `\"#*`."""
    n = len(src)
    p = pos
    if p < n and src[p] in ("b", "c"):
        p += 1
    if p >= n or src[p] != "r":
        return None
    p += 1
    hashes = 0
    while p < n and src[p] == "#":
        hashes += 1
        p += 1
    if p >= n or src[p] != '"':
        return None
    p += 1
    closing = '"' + ("#" * hashes)
    end_idx = src.find(closing, p)
    if end_idx < 0:
        return n
    return end_idx + len(closing)


def _skip_block_comment(src: str, pos: int) -> int:
    """Skip nested Rust `/* ... */` comment starting at `pos`."""
    n = len(src)
    depth = 1
    pos += 2
    while pos < n and depth > 0:
        if pos + 1 < n and src[pos] == "/" and src[pos + 1] == "*":
            depth += 1
            pos += 2
        elif pos + 1 < n and src[pos] == "*" and src[pos + 1] == "/":
            depth -= 1
            pos += 2
        else:
            pos += 1
    return pos


def _skip_char_literal(src: str, pos: int) -> int | None:
    """If `pos` starts a char literal (NOT a lifetime `'a`), return index after closing `'`."""
    n = len(src)
    if pos >= n or src[pos] != "'":
        return None
    if pos + 1 >= n:
        return None
    if src[pos + 1] == "\\":
        # Escaped char literal: '\n', '\'', '\x7f', '\u{1234}'
        p = pos + 2
        while p < n and src[p] != "'" and src[p] != "\n":
            p += 1
        if p < n and src[p] == "'":
            return p + 1
        return None
    if pos + 2 < n and src[pos + 2] == "'" and src[pos + 1] != "\n":
        return pos + 3
    return None


def _tokenize_rust_clean(src: str) -> list[tuple[str, str, int, int]]:
    """
    Tokenize Rust source into `(kind, text, start_offset, end_offset)` while cleanly
    skipping comments, string/char literals, attributes (`#[...]`), macro invocations
    (`ident!(...)`), `macro_rules!`, and `use ...;` statements.
    """
    n = len(src)
    tokens: list[tuple[str, str, int, int]] = []
    pos = 0

    def skip_balanced_delim(start_pos: int, open_ch: str, close_ch: str) -> int:
        p = start_pos + 1
        depth = 1
        while p < n and depth > 0:
            ch = src[p]
            if ch == "/" and p + 1 < n and src[p + 1] == "/":
                nl = src.find("\n", p + 2)
                p = n if nl < 0 else nl + 1
                continue
            if ch == "/" and p + 1 < n and src[p + 1] == "*":
                p = _skip_block_comment(src, p)
                continue
            if ch in ("r", "b", "c"):
                rs = _skip_raw_string(src, p)
                if rs is not None:
                    p = rs
                    continue
                if ch in ("b", "c") and p + 1 < n and src[p + 1] == '"':
                    p = _skip_string_literal(src, p + 1)
                    continue
                if ch == "b" and p + 1 < n and src[p + 1] == "'":
                    cl = _skip_char_literal(src, p + 1)
                    if cl is not None:
                        p = cl
                        continue
            if ch == '"':
                p = _skip_string_literal(src, p)
                continue
            if ch == "'":
                cl = _skip_char_literal(src, p)
                if cl is not None:
                    p = cl
                    continue
            if ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
            p += 1
        return p

    def skip_ws_and_comments(p: int) -> int:
        while p < n:
            ch = src[p]
            if ch in " \t\r\n":
                p += 1
            elif ch == "/" and p + 1 < n and src[p + 1] == "/":
                nl = src.find("\n", p + 2)
                p = n if nl < 0 else nl + 1
            elif ch == "/" and p + 1 < n and src[p + 1] == "*":
                p = _skip_block_comment(src, p)
            else:
                break
        return p

    while pos < n:
        ch = src[pos]

        # Whitespace
        if ch in " \t\r\n":
            pos += 1
            continue

        # Comments
        if ch == "/" and pos + 1 < n and src[pos + 1] == "/":
            nl = src.find("\n", pos + 2)
            pos = n if nl < 0 else nl + 1
            continue
        if ch == "/" and pos + 1 < n and src[pos + 1] == "*":
            pos = _skip_block_comment(src, pos)
            continue

        # Attributes #[...] and #![...]
        if ch == "#":
            p2 = pos + 1
            if p2 < n and src[p2] == "!":
                p2 += 1
            p2 = skip_ws_and_comments(p2)
            if p2 < n and src[p2] == "[":
                pos = skip_balanced_delim(p2, "[", "]")
                continue
            pos += 1
            continue

        # Raw strings / byte strings / c-strings
        if ch in ("r", "b", "c"):
            rs = _skip_raw_string(src, pos)
            if rs is not None:
                tokens.append(("LIT", '""', pos, rs))
                pos = rs
                continue
            if ch in ("b", "c") and pos + 1 < n and src[pos + 1] == '"':
                end_p = _skip_string_literal(src, pos + 1)
                tokens.append(("LIT", '""', pos, end_p))
                pos = end_p
                continue
            if ch == "b" and pos + 1 < n and src[pos + 1] == "'":
                cl = _skip_char_literal(src, pos + 1)
                if cl is not None:
                    tokens.append(("LIT", "''", pos, cl))
                    pos = cl
                    continue

        # Normal string
        if ch == '"':
            end_p = _skip_string_literal(src, pos)
            tokens.append(("LIT", '""', pos, end_p))
            pos = end_p
            continue

        # Char literal or lifetime
        if ch == "'":
            cl = _skip_char_literal(src, pos)
            if cl is not None:
                tokens.append(("LIT", "''", pos, cl))
                pos = cl
                continue
            # Lifetime 'a
            p2 = pos + 1
            while p2 < n and _is_ident_cont(src[p2]):
                p2 += 1
            tokens.append(("LIFETIME", src[pos:p2], pos, p2))
            pos = p2
            continue

        # Numeric literals (consume floats/exponents so `.` inside `1.0` is never mistaken for dot-access)
        if "0" <= ch <= "9":
            p2 = pos + 1
            while p2 < n and (_is_ident_cont(src[p2]) or src[p2] == "_"):
                p2 += 1
            # Check float decimal part (e.g. 1.0, 1.5e-3) — NOT method call like `1.to_string()`
            if p2 < n and src[p2] == "." and p2 + 1 < n and "0" <= src[p2 + 1] <= "9":
                p2 += 2
                while p2 < n and (_is_ident_cont(src[p2]) or src[p2] == "_"):
                    p2 += 1
                if p2 < n and src[p2] in ("+", "-") and src[p2 - 1] in ("e", "E"):
                    p2 += 1
                    while p2 < n and ("0" <= src[p2] <= "9" or src[p2] == "_"):
                        p2 += 1
            tokens.append(("NUM", src[pos:p2], pos, p2))
            pos = p2
            continue

        # Identifiers, keywords, raw identifiers (`r#ident`), and macro invocations
        if _is_ident_start(ch):
            start = pos
            if ch == "r" and pos + 2 < n and src[pos + 1] == "#" and _is_ident_start(src[pos + 2]):
                p2 = pos + 3
                while p2 < n and _is_ident_cont(src[p2]):
                    p2 += 1
                text = src[start:p2]
                tokens.append(("IDENT", text, start, p2))
                pos = p2
                continue

            p2 = pos + 1
            while p2 < n and _is_ident_cont(src[p2]):
                p2 += 1
            text = src[start:p2]

            # Skip `macro_rules! name { ... }` cleanly
            if text == "macro_rules":
                p_bang = skip_ws_and_comments(p2)
                if p_bang < n and src[p_bang] == "!":
                    p_nm = skip_ws_and_comments(p_bang + 1)
                    while p_nm < n and _is_ident_cont(src[p_nm]):
                        p_nm += 1
                    p_dl = skip_ws_and_comments(p_nm)
                    if p_dl < n and src[p_dl] in ("{", "(", "["):
                        close = {"{": "}", "(": ")", "[": "]"}[src[p_dl]]
                        pos = skip_balanced_delim(p_dl, src[p_dl], close)
                        tokens.append(("MACRO_SKIP", "", start, pos))
                        continue

            # Skip `use ...;` statements cleanly so `::ident` measures real code paths/assoc items
            if text == "use" and (not tokens or tokens[-1][1] in (";", "{", "}", "pub", ")")):
                p_u = p2
                brace_depth = 0
                while p_u < n:
                    cu = src[p_u]
                    if cu == "/" and p_u + 1 < n and src[p_u + 1] == "/":
                        nl = src.find("\n", p_u + 2)
                        p_u = n if nl < 0 else nl + 1
                        continue
                    if cu == "/" and p_u + 1 < n and src[p_u + 1] == "*":
                        p_u = _skip_block_comment(src, p_u)
                        continue
                    if cu == "{":
                        brace_depth += 1
                    elif cu == "}":
                        brace_depth = max(0, brace_depth - 1)
                    elif cu == ";" and brace_depth == 0:
                        p_u += 1
                        break
                    p_u += 1
                tokens.append(("USE_SKIP", ";", start, p_u))
                pos = p_u
                continue

            # Skip macro invocations `ident!(...)` / `ident![...]` / `ident!{...}`
            p_bang = skip_ws_and_comments(p2)
            if p_bang < n and src[p_bang] == "!" and (p_bang + 1 >= n or src[p_bang + 1] != "="):
                p_dl = skip_ws_and_comments(p_bang + 1)
                if p_dl < n and src[p_dl] in ("(", "[", "{"):
                    close = {"(": ")", "[": "]", "{": "}"}[src[p_dl]]
                    pos = skip_balanced_delim(p_dl, src[p_dl], close)
                    tokens.append(("MACRO_SKIP", "", start, pos))
                    continue

            kind = "KW" if text in RUST_KEYWORDS else "IDENT"
            tokens.append((kind, text, start, p2))
            pos = p2
            continue

        # Multi-char punctuation relevant to `.` and `::`
        if ch == ":" and pos + 1 < n and src[pos + 1] == ":":
            tokens.append(("PUNCT", "::", pos, pos + 2))
            pos += 2
            continue
        if ch == ".":
            if pos + 2 < n and src[pos + 1] == "." and src[pos + 2] == "=":
                tokens.append(("PUNCT", "..=", pos, pos + 3))
                pos += 3
                continue
            if pos + 1 < n and src[pos + 1] == ".":
                tokens.append(("PUNCT", "..", pos, pos + 2))
                pos += 2
                continue
            tokens.append(("PUNCT", ".", pos, pos + 1))
            pos += 1
            continue

        tokens.append(("PUNCT", ch, pos, pos + 1))
        pos += 1

    return tokens


def scan_file_completion_sites(realpath: str, rel_path: str) -> list[CompletionSite]:
    src = open(realpath, "r", encoding="utf-8", errors="replace").read()
    lines = src.split("\n")
    line_starts = _build_line_offsets(src)
    tokens = _tokenize_rust_clean(src)

    sites: list[CompletionSite] = []
    ntok = len(tokens)

    for i in range(1, ntok - 1):
        pk, pt, _, _ = tokens[i]
        prev_k, prev_t, _, _ = tokens[i - 1]
        next_k, next_t, next_s, next_e = tokens[i + 1]

        if pk != "PUNCT" or next_k != "IDENT":
            continue
        if next_t in RUST_KEYWORDS or len(next_t) < 2:
            continue

        if pt == ".":
            # Must follow a plausible receiver expression token
            valid_prev = (
                prev_k in ("IDENT", "LIT", "NUM")
                or prev_t in (")", "]", "}", "?", "self")
            )
            if not valid_prev:
                continue
            site_kind = "dot"
        elif pt == "::":
            # Must follow a path prefix (ident, Self, crate, super, or closing turbofish `>`)
            valid_prev = (
                prev_k == "IDENT"
                or prev_t in ("Self", "crate", "super", "self", ">")
            )
            if not valid_prev:
                continue
            # Skip `extern crate` / module-header edge cases; keep real path/assoc usages
            site_kind = "path"
        else:
            continue

        ln, sc_char, sc_u16 = _offset_to_line_col(line_starts, lines, next_s)
        ln_e, ec_char, ec_u16 = _offset_to_line_col(line_starts, lines, next_e)
        if ln != ln_e:
            continue
        line_text = lines[ln].rstrip("\r")
        if line_text[sc_char:ec_char] != next_t:
            continue
        next_ch = src[next_e : next_e + 1]
        sites.append(
            CompletionSite(
                realpath=realpath,
                rel_path=rel_path,
                kind=site_kind,
                line_0=ln,
                start_char_0=sc_char,
                end_char_0=ec_char,
                start_u16_0=sc_u16,
                end_u16_0=ec_u16,
                ident=next_t,
                next_char=next_ch,
                line_text=line_text,
            )
        )

    return sites


# ---------------------------------------------------------------------------
# Workspace Discovery & Stratified Sampling
# ---------------------------------------------------------------------------


def discover_workspace_rs_files(repo_path: str, include_examples: bool = False) -> list[tuple[str, str]]:
    repo_real = os.path.realpath(repo_path)
    out: list[tuple[str, str]] = []
    skip_dirs = {".git", "target", ".rsym", "vendor", "node_modules"}
    for root, dirs, files in os.walk(repo_real):
        dirs[:] = sorted(d for d in dirs if d not in skip_dirs and not d.startswith("."))
        for fn in sorted(files):
            if not fn.endswith(".rs"):
                continue
            full = os.path.join(root, fn)
            rel = os.path.relpath(full, repo_real).replace("\\", "/")
            if not include_examples and is_non_indexed_target_relpath(rel):
                continue
            out.append((os.path.realpath(full), rel))
    return out


def sample_completion_sites(
    repo_name: str,
    repo_path: str,
    n_samples: int,
    seed: int,
    include_examples: bool = False,
) -> tuple[list[CompletionSite], dict[str, int]]:
    rng = make_repo_rng(seed, repo_name, "masked_completion")
    rs_files = discover_workspace_rs_files(repo_path, include_examples)

    dot_by_file: dict[str, list[CompletionSite]] = defaultdict(list)
    path_by_file: dict[str, list[CompletionSite]] = defaultdict(list)
    total_dot = 0
    total_path = 0

    for rp, rel in rs_files:
        for site in scan_file_completion_sites(rp, rel):
            if site.kind == "dot":
                dot_by_file[rel].append(site)
                total_dot += 1
            else:
                path_by_file[rel].append(site)
                total_path += 1

    def round_robin_sample(
        by_file: dict[str, list[CompletionSite]],
        quota: int,
        max_per_ident: int = 8,
    ) -> list[CompletionSite]:
        files = sorted(by_file.keys())
        rng.shuffle(files)
        buckets: dict[str, list[CompletionSite]] = {}
        for f in files:
            items = list(by_file[f])
            rng.shuffle(items)
            buckets[f] = items
        picked: list[CompletionSite] = []
        ident_counts: dict[str, int] = defaultdict(int)
        active = list(files)
        while active and len(picked) < quota:
            next_active = []
            for f in active:
                if len(picked) >= quota:
                    break
                b = buckets[f]
                chosen = None
                while b:
                    cand = b.pop()
                    if ident_counts[cand.ident] < max_per_ident:
                        chosen = cand
                        break
                if chosen is not None:
                    ident_counts[chosen.ident] += 1
                    picked.append(chosen)
                    if b:
                        next_active.append(f)
            active = next_active
        return picked

    dot_quota = n_samples // 2
    path_quota = n_samples - dot_quota
    dot_picked = round_robin_sample(dot_by_file, dot_quota)
    path_picked = round_robin_sample(path_by_file, path_quota)

    shortfall = n_samples - (len(dot_picked) + len(path_picked))
    if shortfall > 0:
        if len(dot_picked) < dot_quota:
            path_picked = round_robin_sample(path_by_file, path_quota + shortfall)
        else:
            dot_picked = round_robin_sample(dot_by_file, dot_quota + shortfall)

    combined = dot_picked + path_picked
    combined.sort(key=lambda s: (s.rel_path, s.line_0, s.start_char_0))
    scan_stats = {
        "rs_files_scanned": len(rs_files),
        "total_dot_sites": total_dot,
        "total_path_sites": total_path,
    }
    return combined[:n_samples], scan_stats


# ---------------------------------------------------------------------------
# LSP Masked Completion Execution & Scoring
# ---------------------------------------------------------------------------


def rank_completion_items(res: Any, target_ident: str) -> tuple[int | None, int, list[str]]:
    """
    Order LSP completion items by editor display order (`sortText`, fallback `label`),
    deduplicate labels keeping highest rank, and return `(1-based rank or None, total_items, top5_labels)`.
    """
    if isinstance(res, dict):
        raw_items = res.get("items") or []
    elif isinstance(res, list):
        raw_items = res
    else:
        raw_items = []

    indexed = list(enumerate(raw_items))
    indexed.sort(
        key=lambda pair: (
            pair[1].get("sortText")
            if isinstance(pair[1], dict) and pair[1].get("sortText") is not None
            else (pair[1].get("label", "") if isinstance(pair[1], dict) else ""),
            pair[0],
        )
    )

    seen_labels: set[str] = set()
    ordered_labels: list[str] = []
    for _, it in indexed:
        if not isinstance(it, dict):
            continue
        lbl = str(it.get("label", ""))
        if lbl and lbl not in seen_labels:
            seen_labels.add(lbl)
            ordered_labels.append(lbl)

    rank: int | None = None
    target_bare = target_ident[2:] if target_ident.startswith("r#") else target_ident
    for idx, lbl in enumerate(ordered_labels):
        if lbl == target_ident or lbl == target_bare:
            rank = idx + 1
            break
    return rank, len(ordered_labels), ordered_labels[:5]


PREFIX_TIER_LENGTHS = (0, 1, 2, 3)


def _utf16_len(s: str) -> int:
    return len(s.encode("utf-16-le")) // 2


def _has_matching_brace_on_line(line: str, open_pos: int) -> bool:
    """Return True iff `{` at `open_pos` has a matching `}` on the same line."""
    n = len(line)
    p = open_pos + 1
    depth = 1
    while p < n and depth > 0:
        ch = line[p]
        if ch == "/" and p + 1 < n and line[p + 1] == "/":
            break
        if ch == "/" and p + 1 < n and line[p + 1] == "*":
            p = _skip_block_comment(line, p)
            continue
        if ch in ("r", "b", "c"):
            rs = _skip_raw_string(line, p)
            if rs is not None:
                p = rs
                continue
            if ch in ("b", "c") and p + 1 < n and line[p + 1] == '"':
                p = _skip_string_literal(line, p + 1)
                continue
            if ch == "b" and p + 1 < n and line[p + 1] == "'":
                cl = _skip_char_literal(line, p + 1)
                if cl is not None:
                    p = cl
                    continue
        if ch == '"':
            p = _skip_string_literal(line, p)
            continue
        if ch == "'":
            cl = _skip_char_literal(line, p)
            if cl is not None:
                p = cl
                continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        p += 1
    return depth == 0


def compute_realistic_strip_span(site: CompletionSite) -> tuple[int, int, str, str]:
    """
    Compute the realistic-typing truncation span `[site.start_char_0 .. strip_end_char]`
    on `site.line_text`. Strips `site.ident`, any trailing turbofish `::<...>`, `(args...)`,
    chained `.method()` / `::seg` / `?` / `[idx]` / single-line `{...}`, and trailing
    same-line binary/comparison operators, while preserving outer closing delimiters
    (`)`, `]`, `}`, `,`, `;`, `=>`, closing generic `>`, closing closure `|`) and
    unclosed block-opening `{` so enclosing syntax remains balanced.

    Returns `(strip_end_char_0, strip_end_u16_0, orig_span_text, rem_next_char)`.
    """
    line = site.line_text
    n = len(line)
    p = site.end_char_0
    paren = 0
    brack = 0
    brace = 0
    angle = 0

    while p < n:
        ch = line[p]
        if ch == "/" and p + 1 < n and line[p + 1] == "/":
            if paren == 0 and brack == 0 and brace == 0 and angle == 0:
                break
            p = n
            break
        if ch == "/" and p + 1 < n and line[p + 1] == "*":
            p = _skip_block_comment(line, p)
            continue
        if ch in ("r", "b", "c"):
            rs = _skip_raw_string(line, p)
            if rs is not None:
                p = rs
                continue
            if ch in ("b", "c") and p + 1 < n and line[p + 1] == '"':
                p = _skip_string_literal(line, p + 1)
                continue
            if ch == "b" and p + 1 < n and line[p + 1] == "'":
                cl = _skip_char_literal(line, p + 1)
                if cl is not None:
                    p = cl
                    continue
        if ch == '"':
            p = _skip_string_literal(line, p)
            continue
        if ch == "'":
            cl = _skip_char_literal(line, p)
            if cl is not None:
                p = cl
                continue

        if paren == 0 and brack == 0 and brace == 0 and angle == 0:
            if ch in (")", "]", "}", ",", ";"):
                break
            if ch == "=" and p + 1 < n and line[p + 1] == ">":
                break
            if (
                ch == ">"
                and (p == 0 or line[p - 1] not in ("-", "=", " ", "\t"))
                and (p + 1 >= n or line[p + 1] not in ("=", ">"))
            ):
                break
            if (
                ch == "|"
                and (p == 0 or line[p - 1] not in (" ", "\t", "|"))
                and (p + 1 >= n or line[p + 1] not in ("|", "="))
            ):
                break
            if ch == "{":
                if _has_matching_brace_on_line(line, p):
                    brace += 1
                    p += 1
                    continue
                break
            if ch == "(":
                paren += 1
            elif ch == "[":
                brack += 1
            elif ch == "<":
                if (
                    p > 0
                    and line[p - 1] not in (" ", "\t")
                    and (p + 1 >= n or line[p + 1] not in ("=", "<"))
                ):
                    angle += 1
        else:
            if ch == "(":
                paren += 1
            elif ch == ")":
                paren = max(0, paren - 1)
            elif ch == "[":
                brack += 1
            elif ch == "]":
                brack = max(0, brack - 1)
            elif ch == "{":
                brace += 1
            elif ch == "}":
                brace = max(0, brace - 1)
            elif ch == "<" and angle > 0:
                angle += 1
            elif ch == ">" and angle > 0:
                angle -= 1
        p += 1

    # Preserve spacing before kept `{` or trailing `//` comment.
    while p > site.end_char_0 and p < n and line[p] in ("{", "/") and line[p - 1] in (" ", "\t"):
        p -= 1

    strip_end_char_0 = max(site.end_char_0, p)
    orig_span = line[site.start_char_0:strip_end_char_0]
    strip_end_u16_0 = site.start_u16_0 + _utf16_len(orig_span)
    rem_next_char = line[strip_end_char_0 : strip_end_char_0 + 1]
    return strip_end_char_0, strip_end_u16_0, orig_span, rem_next_char


def _summarize_records(recs: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(recs)
    if n == 0:
        return {
            "total": 0,
            "hit_all": 0,
            "hit_5": 0,
            "hit_1": 0,
            "recall_at_all": 0.0,
            "recall_at_5": 0.0,
            "recall_at_1": 0.0,
            "mrr": 0.0,
            "empty_response_rate": 0.0,
            "mean_items": 0.0,
            "latency_ms": {"p50": 0.0, "p95": 0.0, "mean": 0.0, "max": 0.0},
        }
    hit_all = sum(1 for r in recs if r["rank"] is not None)
    hit_5 = sum(1 for r in recs if r["rank"] is not None and r["rank"] <= 5)
    hit_1 = sum(1 for r in recs if r["rank"] == 1)
    mrr = sum((1.0 / r["rank"]) for r in recs if r["rank"] is not None) / n
    empty = sum(1 for r in recs if r["n_items"] == 0)
    lats = [r["ms"] for r in recs]
    return {
        "total": n,
        "hit_all": hit_all,
        "hit_5": hit_5,
        "hit_1": hit_1,
        "recall_at_all": round(hit_all / n, 6),
        "recall_at_5": round(hit_5 / n, 6),
        "recall_at_1": round(hit_1 / n, 6),
        "mrr": round(mrr, 6),
        "empty_response_rate": round(empty / n, 6),
        "mean_items": round(sum(r["n_items"] for r in recs) / n, 2),
        "latency_ms": {
            "p50": percentile(lats, 50),
            "p95": percentile(lats, 95),
            "mean": round(sum(lats) / n, 3),
            "max": round(max(lats), 3),
        },
    }


def _summarize_tier_bucket(recs: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "overall": _summarize_records(recs),
        "dot": _summarize_records([r for r in recs if r["kind"] == "dot"]),
        "path": _summarize_records([r for r in recs if r["kind"] == "path"]),
    }


def run_masked_completion_for_repo(
    repo_name: str,
    repo_path: str,
    sites: list[CompletionSite],
    world_path: str,
    lsp_bin: str,
    all_features: bool = False,
    enabled_tiers: frozenset[str] = frozenset({"masked", "realistic", "prefix"}),
    site_dump_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    manifest_path = os.path.join(repo_path, "Cargo.toml")
    cmd = [
        lsp_bin,
        "--manifest-path",
        manifest_path,
        "--world",
        world_path,
        "--no-diagnostics",
    ]
    if all_features:
        cmd.append("--all-features")
    client = GenericLspClient(
        cmd,
        env=toolchain_env(),
    )

    t_init0 = time.perf_counter()
    client.request("initialize", {"rootUri": file_uri(repo_path), "capabilities": {}})
    client.notify("initialized", {})
    client.wait_rsym_ready(timeout=60.0)
    init_ms = round((time.perf_counter() - t_init0) * 1000.0, 2)
    mem_post_init = measure_pid_memory(client.proc.pid)

    by_file: dict[str, list[CompletionSite]] = defaultdict(list)
    for s in sites:
        by_file[s.realpath].append(s)

    run_realistic = "realistic" in enabled_tiers or "prefix" in enabled_tiers
    run_prefix = "prefix" in enabled_tiers

    records: list[dict[str, Any]] = []
    realistic_records: list[dict[str, Any]] = []
    prefix_records: dict[str, list[dict[str, Any]]] = {str(k): [] for k in PREFIX_TIER_LENGTHS}
    misses: dict[str, list[dict[str, Any]]] = {"dot": [], "path": []}
    realistic_misses: dict[str, list[dict[str, Any]]] = {"dot": [], "path": []}
    file_hashes_before: dict[str, str] = {}

    try:
        for realpath in sorted(by_file.keys()):
            raw_bytes = open(realpath, "rb").read()
            file_hashes_before[realpath] = hashlib.sha256(raw_bytes).hexdigest()
            src_text = raw_bytes.decode("utf-8", errors="replace")
            uri = file_uri(realpath)
            ver = 1
            client.notify(
                "textDocument/didOpen",
                {
                    "textDocument": {
                        "uri": uri,
                        "languageId": "rust",
                        "version": ver,
                        "text": src_text,
                    }
                },
            )

            for site in by_file[realpath]:
                # --- Tier 1: masked_replacement (exact historical zero-prefix full mask) ---
                mask_text = " " if site.next_char in (".", ":") else ""
                ver += 1
                client.notify(
                    "textDocument/didChange",
                    {
                        "textDocument": {"uri": uri, "version": ver},
                        "contentChanges": [
                            {
                                "range": {
                                    "start": {"line": site.line_0, "character": site.start_u16_0},
                                    "end": {"line": site.line_0, "character": site.end_u16_0},
                                },
                                "text": mask_text,
                            }
                        ],
                    },
                )

                resp, ms = client.request(
                    "textDocument/completion",
                    {
                        "textDocument": {"uri": uri},
                        "position": {"line": site.line_0, "character": site.start_u16_0},
                    },
                    timeout=30.0,
                )
                rank, n_items, top5 = rank_completion_items(resp.get("result"), site.ident)

                # Immediately restore exact original in-memory buffer
                ver += 1
                client.notify(
                    "textDocument/didChange",
                    {
                        "textDocument": {"uri": uri, "version": ver},
                        "contentChanges": [
                            {
                                "range": {
                                    "start": {"line": site.line_0, "character": site.start_u16_0},
                                    "end": {
                                        "line": site.line_0,
                                        "character": site.start_u16_0 + _utf16_len(mask_text),
                                    },
                                },
                                "text": site.ident,
                            }
                        ],
                    },
                )

                records.append(
                    {
                        "kind": site.kind,
                        "rank": rank,
                        "n_items": n_items,
                        "ms": ms,
                    }
                )
                if rank is None and len(misses[site.kind]) < 20:
                    misses[site.kind].append(
                        {
                            "file": site.rel_path,
                            "line": site.line_0 + 1,
                            "col_u16": site.start_u16_0,
                            "kind": site.kind,
                            "target": site.ident,
                            "returned_count": n_items,
                            "top5": top5,
                            "snippet": site.line_text.strip()[:140],
                        }
                    )

                dump_row: dict[str, Any] | None = None
                if site_dump_rows is not None:
                    dump_row = {
                        "repo": repo_name,
                        "file": site.rel_path,
                        "line": site.line_0 + 1,
                        "kind": site.kind,
                        "target": site.ident,
                        "tier1_rank": rank,
                        "tier1_n_items": n_items,
                        "tier1_top5": top5,
                        "snippet": site.line_text.strip()[:140],
                    }

                # --- Tier 2 (realistic_typing) & Tier 3 (prefix_tiers: 0, 1, 2, 3) ---
                if run_realistic:
                    _, strip_end_u16_0, orig_span, rem_next = compute_realistic_strip_span(site)
                    r_mask_text = " " if rem_next in (".", ":") else ""
                    ver += 1
                    client.notify(
                        "textDocument/didChange",
                        {
                            "textDocument": {"uri": uri, "version": ver},
                            "contentChanges": [
                                {
                                    "range": {
                                        "start": {"line": site.line_0, "character": site.start_u16_0},
                                        "end": {"line": site.line_0, "character": strip_end_u16_0},
                                    },
                                    "text": r_mask_text,
                                }
                            ],
                        },
                    )
                    cur_span_u16 = _utf16_len(r_mask_text)

                    r_resp, r_ms = client.request(
                        "textDocument/completion",
                        {
                            "textDocument": {"uri": uri},
                            "position": {"line": site.line_0, "character": site.start_u16_0},
                        },
                        timeout=30.0,
                    )
                    r_rank, r_n_items, r_top5 = rank_completion_items(r_resp.get("result"), site.ident)
                    r_rec = {
                        "kind": site.kind,
                        "rank": r_rank,
                        "n_items": r_n_items,
                        "ms": r_ms,
                    }
                    realistic_records.append(r_rec)
                    if r_rank is None and len(realistic_misses[site.kind]) < 20:
                        realistic_misses[site.kind].append(
                            {
                                "file": site.rel_path,
                                "line": site.line_0 + 1,
                                "col_u16": site.start_u16_0,
                                "kind": site.kind,
                                "target": site.ident,
                                "returned_count": r_n_items,
                                "top5": r_top5,
                                "snippet": site.line_text.strip()[:140],
                            }
                        )
                    if dump_row is not None:
                        dump_row["tier2_rank"] = r_rank
                        dump_row["tier2_n_items"] = r_n_items
                        dump_row["tier2_top5"] = r_top5

                    if run_prefix:
                        prefix_records["0"].append(r_rec)
                        prev_pref = ""
                        prev_rec = r_rec
                        for k in PREFIX_TIER_LENGTHS[1:]:
                            pref = site.ident[:k]
                            if pref == prev_pref:
                                prefix_records[str(k)].append(prev_rec)
                                if dump_row is not None:
                                    dump_row[f"p{k}_rank"] = prev_rec["rank"]
                                continue
                            new_text = pref + r_mask_text
                            ver += 1
                            client.notify(
                                "textDocument/didChange",
                                {
                                    "textDocument": {"uri": uri, "version": ver},
                                    "contentChanges": [
                                        {
                                            "range": {
                                                "start": {"line": site.line_0, "character": site.start_u16_0},
                                                "end": {
                                                    "line": site.line_0,
                                                    "character": site.start_u16_0 + cur_span_u16,
                                                },
                                            },
                                            "text": new_text,
                                        }
                                    ],
                                },
                            )
                            cur_span_u16 = _utf16_len(new_text)
                            p_resp, p_ms = client.request(
                                "textDocument/completion",
                                {
                                    "textDocument": {"uri": uri},
                                    "position": {
                                        "line": site.line_0,
                                        "character": site.start_u16_0 + _utf16_len(pref),
                                    },
                                },
                                timeout=30.0,
                            )
                            p_rank, p_n_items, _ = rank_completion_items(p_resp.get("result"), site.ident)
                            p_rec = {
                                "kind": site.kind,
                                "rank": p_rank,
                                "n_items": p_n_items,
                                "ms": p_ms,
                            }
                            prefix_records[str(k)].append(p_rec)
                            prev_pref = pref
                            prev_rec = p_rec
                            if dump_row is not None:
                                dump_row[f"p{k}_rank"] = p_rank

                    # Restore exact original span on the line
                    ver += 1
                    client.notify(
                        "textDocument/didChange",
                        {
                            "textDocument": {"uri": uri, "version": ver},
                            "contentChanges": [
                                {
                                    "range": {
                                        "start": {"line": site.line_0, "character": site.start_u16_0},
                                        "end": {
                                            "line": site.line_0,
                                            "character": site.start_u16_0 + cur_span_u16,
                                        },
                                    },
                                    "text": orig_span,
                                }
                            ],
                        },
                    )

                if dump_row is not None and site_dump_rows is not None:
                    site_dump_rows.append(dump_row)

            client.notify("textDocument/didClose", {"textDocument": {"uri": uri}})

        mem_post_soak = measure_pid_memory(client.proc.pid)
    finally:
        client.close()

    # Paranoia invariant: confirm zero files on disk were mutated
    for rp, h_before in file_hashes_before.items():
        h_after = hashlib.sha256(open(rp, "rb").read()).hexdigest()
        if h_after != h_before:
            raise RuntimeError(f"Disk immutability check failed for {rp}!")

    masked_bucket = _summarize_tier_bucket(records)
    tiers_payload: dict[str, Any] = {
        "masked_replacement": masked_bucket,
    }
    if run_realistic:
        tiers_payload["realistic_typing"] = _summarize_tier_bucket(realistic_records)
    if run_prefix:
        tiers_payload["prefix_tiers"] = {
            str(k): _summarize_tier_bucket(prefix_records[str(k)]) for k in PREFIX_TIER_LENGTHS
        }

    out = {
        "files_touched": len(by_file),
        "disk_hashes_verified": len(file_hashes_before),
        "init_ms": init_ms,
        "overall": masked_bucket["overall"],
        "dot": masked_bucket["dot"],
        "path": masked_bucket["path"],
        "tiers": tiers_payload,
        "server_memory_post_init": mem_post_init,
        "server_memory_post_soak": mem_post_soak,
        "top_misses": misses,
    }
    if run_realistic:
        out["realistic_top_misses"] = realistic_misses
    return out


def _aggregate_bucket_list(buckets: list[dict[str, Any]]) -> dict[str, Any]:
    def agg_slice(key: str) -> dict[str, Any]:
        total = sum(b[key]["total"] for b in buckets)
        hit_all = sum(b[key].get("hit_all", 0) for b in buckets)
        hit_5 = sum(b[key].get("hit_5", 0) for b in buckets)
        hit_1 = sum(b[key].get("hit_1", 0) for b in buckets)
        mrr_num = sum(b[key]["mrr"] * b[key]["total"] for b in buckets)
        empty_num = sum(b[key]["empty_response_rate"] * b[key]["total"] for b in buckets)
        return {
            "total": total,
            "hit_all": hit_all,
            "hit_5": hit_5,
            "hit_1": hit_1,
            "recall_at_all": round(hit_all / total, 6) if total else 0.0,
            "recall_at_5": round(hit_5 / total, 6) if total else 0.0,
            "recall_at_1": round(hit_1 / total, 6) if total else 0.0,
            "mrr": round(mrr_num / total, 6) if total else 0.0,
            "empty_response_rate": round(empty_num / total, 6) if total else 0.0,
            "max_p95_ms": max((b[key]["latency_ms"]["p95"] for b in buckets), default=0.0),
        }

    return {
        "overall": agg_slice("overall"),
        "dot": agg_slice("dot"),
        "path": agg_slice("path"),
    }


def aggregate_completion(repo_results: list[dict[str, Any]]) -> dict[str, Any]:
    masked_agg = _aggregate_bucket_list([r["metrics"] for r in repo_results])
    tiers_agg: dict[str, Any] = {
        "masked_replacement": masked_agg,
    }
    if repo_results and "realistic_typing" in repo_results[0]["metrics"].get("tiers", {}):
        tiers_agg["realistic_typing"] = _aggregate_bucket_list(
            [r["metrics"]["tiers"]["realistic_typing"] for r in repo_results]
        )
    if repo_results and "prefix_tiers" in repo_results[0]["metrics"].get("tiers", {}):
        tiers_agg["prefix_tiers"] = {
            str(k): _aggregate_bucket_list(
                [r["metrics"]["tiers"]["prefix_tiers"][str(k)] for r in repo_results]
            )
            for k in PREFIX_TIER_LENGTHS
        }

    return {
        "repos_count": len(repo_results),
        "overall": masked_agg["overall"],
        "dot": masked_agg["dot"],
        "path": masked_agg["path"],
        "tiers": tiers_agg,
        "max_server_rss_mb": max(
            (r["metrics"]["server_memory_post_soak"].get("ps_rss_mb", 0.0) for r in repo_results),
            default=0.0,
        ),
        "max_server_phys_mb": max(
            (r["metrics"]["server_memory_post_soak"].get("phys_footprint_mb", 0.0) for r in repo_results),
            default=0.0,
        ),
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Zero-oracle masked completion benchmark for rsym-lsp")
    ap.add_argument(
        "--corpus",
        choices=["dev", "holdout", "appstack", "all-features"],
        default="dev",
        help="Select Dev, Holdout, Application-Stack (`appstack`), or `--all-features` corpus",
    )
    ap.add_argument("--all-features", action="store_true", help="Index and query with --all-features")
    ap.add_argument("--repos", nargs="*", help="Filter repo names (default: all available corpora in selected set)")
    ap.add_argument("--repo", action="append", default=[], help="Extra repo spec name=path")
    ap.add_argument("--worlds-dir", default=None)
    ap.add_argument("--bin-dir", default=None, help="Directory containing `rsym` and `rsym-lsp` binaries (overrides --rsym-bin/--lsp-bin)")
    ap.add_argument("--rsym-bin", default=DEFAULT_RSYM_BIN)
    ap.add_argument("--lsp-bin", default=DEFAULT_LSP_BIN)
    ap.add_argument("--samples", type=int, default=400, help="Total sites sampled per repo (50%% dot, 50%% path)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force-reindex", action="store_true")
    ap.add_argument("--include-examples", action="store_true")
    ap.add_argument(
        "--tiers",
        default="all",
        help="Evaluation tiers: `all` (default) or comma-separated subset of `masked,realistic,prefix`",
    )
    ap.add_argument(
        "--dump-sites",
        default=None,
        help="Optional JSONL path to write per-site rank diagnostics for offline ablation",
    )
    ap.add_argument("--output", default=None)
    return ap.parse_args()


def _parse_tiers_arg(raw: str) -> frozenset[str]:
    val = (raw or "all").strip().lower()
    if val == "all":
        return frozenset({"masked", "realistic", "prefix"})
    parts = {p.strip() for p in val.split(",") if p.strip()}
    valid = {"masked", "realistic", "prefix"}
    bad = parts - valid
    if bad:
        sys.exit(f"Invalid --tiers value(s): {sorted(bad)} (expected subset of {sorted(valid)} or `all`)")
    parts.add("masked")
    if "prefix" in parts:
        parts.add("realistic")
    return frozenset(parts)


def main() -> int:
    args = parse_args()
    is_holdout = args.corpus == "holdout"
    is_appstack = args.corpus == "appstack"
    is_all_features = args.corpus == "all-features"
    if is_all_features:
        args.all_features = True
    if args.worlds_dir is None:
        if is_holdout:
            args.worlds_dir = HOLDOUT_WORLDS_DIR
        elif is_appstack:
            args.worlds_dir = APPSTACK_WORLDS_DIR
        elif is_all_features:
            args.worlds_dir = ALL_FEATURES_WORLDS_DIR
        else:
            args.worlds_dir = DEFAULT_WORLDS_DIR
    if args.output is None:
        if is_holdout:
            args.output = HOLDOUT_OUT_PATH
        elif is_appstack:
            args.output = APPSTACK_OUT_PATH
        elif is_all_features:
            args.output = ALL_FEATURES_OUT_PATH
        else:
            args.output = DEFAULT_OUT_PATH

    if args.bin_dir:
        args.rsym_bin = os.path.join(os.path.abspath(args.bin_dir), "rsym")
        args.lsp_bin = os.path.join(os.path.abspath(args.bin_dir), "rsym-lsp")
        for b in (args.rsym_bin, args.lsp_bin):
            if not os.path.isfile(b):
                sys.exit(f"Binary not found in --bin-dir: {b}")

    if is_holdout:
        repo_specs = list(HOLDOUT_REPOS)
    elif is_appstack:
        repo_specs = list(APPSTACK_REPOS)
    elif is_all_features:
        repo_specs = list(ALL_FEATURES_REPOS)
    else:
        repo_specs = list(DEFAULT_REPOS)
    for spec in args.repo:
        if "=" not in spec:
            sys.exit(f"Invalid --repo {spec!r}, expected name=path")
        nm, p = spec.split("=", 1)
        repo_specs.append({"name": nm, "path": os.path.abspath(p), "tier": "custom", "ref": "local"})

    if args.repos:
        want = set(args.repos)
        repo_specs = [r for r in repo_specs if r["name"] in want]
    else:
        repo_specs = [r for r in repo_specs if os.path.isdir(r["path"])]

    if not repo_specs:
        sys.exit("No matching corpus repositories found")

    enabled_tiers = _parse_tiers_arg(args.tiers)
    rsym_ver = subprocess.check_output([args.rsym_bin, "--version"], text=True).strip()
    t_all = time.perf_counter()
    repo_results: list[dict[str, Any]] = []
    site_dump_rows: list[dict[str, Any]] | None = [] if args.dump_sites else None

    for spec in repo_specs:
        name = spec["name"]
        path = os.path.realpath(spec["path"])
        print(f"\n=== [{name}] ({spec['tier']}) {path} ===", flush=True)
        world_path, _ = ensure_rsym_world(
            name, path, args.worlds_dir, args.rsym_bin, force_reindex=args.force_reindex, all_features=args.all_features
        )
        sites, scan_stats = sample_completion_sites(
            name, path, args.samples, args.seed, include_examples=args.include_examples
        )
        print(
            f"  Scanned {scan_stats['rs_files_scanned']} .rs files "
            f"(dot={scan_stats['total_dot_sites']}, path={scan_stats['total_path_sites']}); "
            f"sampled {len(sites)} sites...",
            flush=True,
        )
        metrics = run_masked_completion_for_repo(
            name,
            path,
            sites,
            world_path,
            args.lsp_bin,
            all_features=args.all_features,
            enabled_tiers=enabled_tiers,
            site_dump_rows=site_dump_rows,
        )
        ov = metrics["overall"]
        dt = metrics["dot"]
        pt = metrics["path"]
        print(
            f"    Tier1 (masked)   : R@All={ov['recall_at_all']*100:.1f}% R@5={ov['recall_at_5']*100:.1f}% "
            f"R@1={ov['recall_at_1']*100:.1f}% MRR={ov['mrr']:.3f} P95={ov['latency_ms']['p95']:.1f}ms "
            f"RSS={metrics['server_memory_post_soak'].get('ps_rss_mb', 0):.1f}MB "
            f"Phys={metrics['server_memory_post_soak'].get('phys_footprint_mb', 0):.1f}MB",
            flush=True,
        )
        print(
            f"      dot : R@All={dt['recall_at_all']*100:.1f}% R@5={dt['recall_at_5']*100:.1f}% "
            f"R@1={dt['recall_at_1']*100:.1f}% MRR={dt['mrr']:.3f} (n={dt['total']})",
            flush=True,
        )
        print(
            f"      path: R@All={pt['recall_at_all']*100:.1f}% R@5={pt['recall_at_5']*100:.1f}% "
            f"R@1={pt['recall_at_1']*100:.1f}% MRR={pt['mrr']:.3f} (n={pt['total']})",
            flush=True,
        )
        tiers_m = metrics.get("tiers") or {}
        if "realistic_typing" in tiers_m:
            rov = tiers_m["realistic_typing"]["overall"]
            rdt = tiers_m["realistic_typing"]["dot"]
            rpt = tiers_m["realistic_typing"]["path"]
            print(
                f"    Tier2 (realistic): R@All={rov['recall_at_all']*100:.1f}% R@5={rov['recall_at_5']*100:.1f}% "
                f"R@1={rov['recall_at_1']*100:.1f}% MRR={rov['mrr']:.3f} P95={rov['latency_ms']['p95']:.1f}ms "
                f"(dot R@1={rdt['recall_at_1']*100:.1f}% MRR={rdt['mrr']:.3f}, "
                f"path R@1={rpt['recall_at_1']*100:.1f}% MRR={rpt['mrr']:.3f})",
                flush=True,
            )
        if "prefix_tiers" in tiers_m:
            p_summary = " | ".join(
                f"p{k}: R@1={tiers_m['prefix_tiers'][str(k)]['overall']['recall_at_1']*100:.1f}% "
                f"R@5={tiers_m['prefix_tiers'][str(k)]['overall']['recall_at_5']*100:.1f}% "
                f"MRR={tiers_m['prefix_tiers'][str(k)]['overall']['mrr']:.3f}"
                for k in PREFIX_TIER_LENGTHS
            )
            print(f"    Tier3 (prefix)   : {p_summary}", flush=True)
        repo_results.append(
            {
                "name": name,
                "tier": spec["tier"],
                "ref": spec["ref"],
                "path": sanitize_output_path(path),
                "scan_stats": scan_stats,
                "metrics": metrics,
            }
        )

    summary = aggregate_completion(repo_results)
    payload = {
        "schema_version": 1,
        "corpus": args.corpus,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "platform": f"{platform.system().lower()}_{platform.machine().lower()}",
        "rsym_version": rsym_ver,
        "rsym_bin": sanitize_output_path(args.rsym_bin),
        "lsp_bin": sanitize_output_path(args.lsp_bin),
        "config": {
            "corpus": args.corpus,
            "seed": args.seed,
            "samples_per_repo": args.samples,
            "mask_mode": "zero_prefix_full_mask",
            "tiers": sorted(enabled_tiers),
            "include_examples": args.include_examples,
        },
        "elapsed_sec": round(time.perf_counter() - t_all, 2),
        "summary": summary,
        "repos": repo_results,
    }

    print("\n=== Aggregate Summary ===", flush=True)
    t1 = summary["tiers"]["masked_replacement"]
    print(
        f"  Tier 1 (masked_replacement): Overall R@All={t1['overall']['recall_at_all']*100:.1f}% "
        f"R@5={t1['overall']['recall_at_5']*100:.1f}% R@1={t1['overall']['recall_at_1']*100:.1f}% "
        f"MRR={t1['overall']['mrr']:.3f} maxP95={t1['overall']['max_p95_ms']:.1f}ms "
        f"(dot R@1={t1['dot']['recall_at_1']*100:.1f}% MRR={t1['dot']['mrr']:.3f}, "
        f"path R@1={t1['path']['recall_at_1']*100:.1f}% MRR={t1['path']['mrr']:.3f})",
        flush=True,
    )
    if "realistic_typing" in summary["tiers"]:
        t2 = summary["tiers"]["realistic_typing"]
        print(
            f"  Tier 2 (realistic_typing)  : Overall R@All={t2['overall']['recall_at_all']*100:.1f}% "
            f"R@5={t2['overall']['recall_at_5']*100:.1f}% R@1={t2['overall']['recall_at_1']*100:.1f}% "
            f"MRR={t2['overall']['mrr']:.3f} maxP95={t2['overall']['max_p95_ms']:.1f}ms "
            f"(dot R@1={t2['dot']['recall_at_1']*100:.1f}% MRR={t2['dot']['mrr']:.3f}, "
            f"path R@1={t2['path']['recall_at_1']*100:.1f}% MRR={t2['path']['mrr']:.3f})",
            flush=True,
        )
    if "prefix_tiers" in summary["tiers"]:
        for k in PREFIX_TIER_LENGTHS:
            pk = summary["tiers"]["prefix_tiers"][str(k)]
            print(
                f"  Tier 3 (prefix={k})          : Overall R@1={pk['overall']['recall_at_1']*100:.1f}% "
                f"R@5={pk['overall']['recall_at_5']*100:.1f}% MRR={pk['overall']['mrr']:.3f} "
                f"(dot R@1={pk['dot']['recall_at_1']*100:.1f}% MRR={pk['dot']['mrr']:.3f}, "
                f"path R@1={pk['path']['recall_at_1']*100:.1f}% MRR={pk['path']['mrr']:.3f})",
                flush=True,
            )

    if args.dump_sites and site_dump_rows is not None:
        os.makedirs(os.path.dirname(os.path.abspath(args.dump_sites)), exist_ok=True)
        with open(args.dump_sites, "w", encoding="utf-8") as df:
            for row in site_dump_rows:
                df.write(json.dumps(row) + "\n")
        print(f"Wrote {len(site_dump_rows)} per-site diagnostic rows to {args.dump_sites}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(sanitize_json_payload(payload), f, indent=2)
    print(f"\nWrote masked completion report to {args.output} ({payload['elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
