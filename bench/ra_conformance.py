#!/usr/bin/env python3
"""
rust-analyzer `$0` Conformance Suite & CI Ratchet for rsym.

Extracts upstream MIT/Apache-2.0 `$0` IDE test fixtures directly from a local
`rust-analyzer` checkout across rsym's 11 core LSP capability families,
executes them against `rsym` + `rsym-lsp` via batched synthetic Cargo
workspaces and a persistent LSP stdio session, and enforces a strict `xfail`
ratchet so passing tests can never regress.

Accounting Invariant (strictly enforced per feature and globally):
    in_scope_pass + in_scope_fail + out_of_scope + skipped_harness == upstream_total
    in_scope == in_scope_pass + in_scope_fail

Usage:
  # Extract and audit catalog counts without running LSP:
  python3 bench/ra_conformance.py --extract-only

  # Run full conformance suite and capture baseline results.json + xfail.json:
  python3 bench/ra_conformance.py --update-baseline

  # Run CI ratchet check against bench/conformance/xfail.json (non-zero on regression):
  python3 bench/ra_conformance.py --ratchet

  # Verify fixture converter & grader fidelity on N stratified cases using real rust-analyzer:
  python3 bench/ra_conformance.py --verify-sample 33
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = str(Path(__file__).resolve().parent.parent)


def _discover_ra_bin() -> str:
    env_bin = os.environ.get("RSYM_RA_BIN")
    if env_bin and os.path.isfile(env_bin):
        return env_bin
    for cmd in (["rustup", "which", "rust-analyzer"], ["rustup", "+1.100.1", "which", "rust-analyzer"]):
        try:
            out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
            if out and os.path.isfile(out):
                return out
        except Exception:
            continue
    return shutil.which("rust-analyzer") or "rust-analyzer"


_LOCAL_ABS_PATH_RE = re.compile(
    r"(?:file://)?/(?:Users|Volumes|home)/[^\s\"'`,;)\]}>]+|[A-Za-z]:\\Users\\[^\s\"'`,;)\]}>]+"
)


def _sanitize_output_path(value: str, ra_root: str = "") -> str:
    if not value:
        return value
    if value.startswith("catalog:"):
        return "catalog:" + _sanitize_output_path(value[len("catalog:") :], ra_root=ra_root)
    if value.startswith("file://"):
        return "file://" + _sanitize_output_path(value[len("file://") :], ra_root=ra_root)
    if not os.path.isabs(value) and not value.startswith("/") and not re.match(r"^[A-Za-z]:[\\/]", value):
        return value.replace("\\", "/")
    for root, prefix in ((REPO_ROOT, ""), (ra_root, "<rust-analyzer>")):
        if not root:
            continue
        for p_c, r_c in (
            (os.path.abspath(value), os.path.abspath(root)),
            (os.path.realpath(value), os.path.realpath(root)),
        ):
            try:
                if os.path.commonpath([p_c, r_c]) == r_c:
                    rel = os.path.relpath(p_c, r_c).replace(os.sep, "/")
                    if not prefix:
                        return rel
                    return prefix if rel == "." else f"{prefix}/{rel}"
            except ValueError:
                continue
    return os.path.basename(value.replace("\\", "/").rstrip("/")) or "<path>"


def _sanitize_payload(obj: Any, ra_root: str = "") -> Any:
    if isinstance(obj, dict):
        return {k: _sanitize_payload(v, ra_root=ra_root) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_payload(x, ra_root=ra_root) for x in obj]
    if isinstance(obj, str) and _LOCAL_ABS_PATH_RE.search(obj):
        return _LOCAL_ABS_PATH_RE.sub(
            lambda m: _sanitize_output_path(m.group(0), ra_root=ra_root) or "<path>",
            obj,
        )
    return obj


DEFAULT_RA_ROOT = (
    os.environ.get("RSYM_RA_ROOT")
    or os.environ.get("RSYM_BENCH_RA_ROOT")
    or str(Path(REPO_ROOT).parent / "rust-analyzer")
)
DEFAULT_RSYM_BIN = os.path.join(REPO_ROOT, "target", "release", "rsym")
DEFAULT_RSYM_LSP_BIN = os.path.join(REPO_ROOT, "target", "release", "rsym-lsp")
DEFAULT_RA_BIN = _discover_ra_bin()
DEFAULT_OUT_DIR = os.path.join(REPO_ROOT, "bench", "conformance")

sys.path.insert(0, os.path.dirname(__file__))
from parity_vs_ra import (  # noqa: E402
    GenericLspClient,
    extract_hover_text,
    file_uri,
    uri_to_realpath,
)

# Exact copy of BASE_ITEMS_FIXTURE from rust-analyzer/crates/ide-completion/src/tests.rs
BASE_ITEMS_FIXTURE = r"""
enum Enum { TupleV(u32), RecordV { field: u32 }, UnitV }
use self::Enum::TupleV;
mod module {}

trait Trait {}
static STATIC: Unit = Unit;
const CONST: Unit = Unit;
struct Record { field: u32 }
struct Tuple(u32);
struct Unit;
#[macro_export]
macro_rules! makro {}
#[rustc_builtin_macro]
pub macro Clone {}
fn function() {}
union Union { field: i32 }
"""

# Core completion modules (prioritizing dot, postfix, expression/scope/path, record, type, use, pattern, flyimport)
COMPLETION_REL_FILES = [
    "ide-completion/src/completions/dot.rs",
    "ide-completion/src/completions/postfix.rs",
    "ide-completion/src/tests/expression.rs",
    "ide-completion/src/tests/record.rs",
    "ide-completion/src/completions/record.rs",
    "ide-completion/src/tests/type_pos.rs",
    "ide-completion/src/tests/use_tree.rs",
    "ide-completion/src/tests/pattern.rs",
    "ide-completion/src/tests/flyimport.rs",
]

# Inlay hints submodules within rsym's documented LSP scope (type, parameter, chaining, closure return, core)
INLAY_IN_SCOPE_MODULES = {
    "bind_pat",
    "param_name",
    "chaining",
    "closure_ret",
    "inlay_hints",
}

# RA-proprietary inlay hint submodules that require non-standard RA-specific InlayHintsConfig toggles
INLAY_PROPRIETARY_MODULES = {
    "adjustment",
    "binding_mode",
    "bounds",
    "closing_brace",
    "closure_captures",
    "discriminant",
    "extern_block",
    "generic_param",
    "implicit_drop",
    "implicit_static",
    "implied_dyn_trait",
    "lifetime",
    "placeholders",
    "range_exclusive",
}

ALL_FEATURES = [
    "goto_definition",
    "goto_type_definition",
    "goto_implementation",
    "references",
    "hover",
    "inlay_hints",
    "signature_help",
    "call_hierarchy",
    "folding_ranges",
    "extend_selection",
    "completion",
]

# =============================================================================
# 1. LineMap: Exact UTF-8 Byte Offset <-> LSP UTF-16 (line, character)
# =============================================================================


class LineMap:
    """Exact UTF-8 byte offset <-> LSP 0-based (line, UTF-16 code unit) mapper."""

    def __init__(self, text: str):
        self.text = text
        self.lines: list[str] = text.splitlines(keepends=True)
        if not self.lines:
            self.lines = [""]
        elif text.endswith("\n"):
            self.lines.append("")
        self.line_starts: list[int] = []
        off = 0
        for ln in self.lines:
            self.line_starts.append(off)
            off += len(ln.encode("utf-8"))
        self.total_bytes = off

    def byte_to_utf16(self, byte_off: int) -> tuple[int, int]:
        byte_off = max(0, min(byte_off, self.total_bytes))
        # Binary search line_starts
        lo, hi = 0, len(self.line_starts) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self.line_starts[mid] <= byte_off:
                lo = mid
            else:
                hi = mid - 1
        line_idx = lo
        rel = byte_off - self.line_starts[line_idx]
        line_str = self.lines[line_idx]
        prefix = line_str.encode("utf-8")[:rel].decode("utf-8", errors="ignore")
        utf16_col = len(prefix.encode("utf-16-le")) // 2
        return line_idx, utf16_col

    def utf16_to_byte(self, line: int, character: int) -> int:
        if line < 0:
            return 0
        if line >= len(self.lines):
            return self.total_bytes
        line_str = self.lines[line]
        cur_u16 = 0
        byte_rel = 0
        for ch in line_str:
            if ch in ("\n", "\r"):
                break
            if cur_u16 >= character:
                break
            cur_u16 += 2 if ord(ch) > 0xFFFF else 1
            byte_rel += len(ch.encode("utf-8"))
        return self.line_starts[line] + byte_rel


# =============================================================================
# 2. Rust Lexer & Argument / Literal Parser
# =============================================================================


def skip_ws_and_comments(s: str, i: int) -> int:
    n = len(s)
    while i < n:
        c = s[i]
        if c.isspace():
            i += 1
        elif s[i : i + 2] == "//":
            nl = s.find("\n", i)
            i = n if nl == -1 else nl + 1
        elif s[i : i + 2] == "/*":
            depth = 1
            i += 2
            while i < n and depth > 0:
                if s[i : i + 2] == "/*":
                    depth += 1
                    i += 2
                elif s[i : i + 2] == "*/":
                    depth -= 1
                    i += 2
                else:
                    i += 1
        else:
            break
    return i


def parse_rust_string_at(s: str, i: int) -> tuple[str | None, int]:
    """Parse a Rust string literal (raw or regular) starting at index i."""
    n = len(s)
    if i >= n:
        return None, i
    # Raw string: r#"..."# or br#"..."#
    if s[i] == "r" or (s[i] == "b" and i + 1 < n and s[i + 1] == "r"):
        k = i + (2 if s[i] == "b" else 1)
        hashes = 0
        while k < n and s[k] == "#":
            hashes += 1
            k += 1
        if k < n and s[k] == '"':
            start = k + 1
            end_tok = '"' + "#" * hashes
            pos = s.find(end_tok, start)
            if pos == -1:
                return None, i
            return s[start:pos], pos + len(end_tok)
    # Normal string "..."
    if s[i] == '"':
        j = i + 1
        out: list[str] = []
        while j < n:
            ch = s[j]
            if ch == '"':
                return "".join(out), j + 1
            if ch == "\\":
                j += 1
                if j >= n:
                    break
                esc = s[j]
                if esc == "n":
                    out.append("\n")
                    j += 1
                elif esc == "r":
                    out.append("\r")
                    j += 1
                elif esc == "t":
                    out.append("\t")
                    j += 1
                elif esc == "\\":
                    out.append("\\")
                    j += 1
                elif esc == '"':
                    out.append('"')
                    j += 1
                elif esc == "'":
                    out.append("'")
                    j += 1
                elif esc == "0":
                    out.append("\0")
                    j += 1
                elif esc == "\n":
                    j += 1
                    while j < n and s[j] in (" ", "\t", "\r", "\n"):
                        j += 1
                elif esc == "x" and j + 2 < n:
                    try:
                        out.append(chr(int(s[j + 1 : j + 3], 16)))
                        j += 3
                    except ValueError:
                        out.append(esc)
                        j += 1
                elif esc == "u" and j + 1 < n and s[j + 1] == "{":
                    end_u = s.find("}", j + 2)
                    if end_u != -1:
                        try:
                            out.append(chr(int(s[j + 2 : end_u], 16)))
                            j = end_u + 1
                        except ValueError:
                            out.append(esc)
                            j += 1
                    else:
                        j += 1
                else:
                    out.append(esc)
                    j += 1
            else:
                out.append(ch)
                j += 1
    return None, i


def advance_rust_token_or_string(s: str, i: int) -> int:
    """Advance past string/char/comment starting at i, or return i+1."""
    n = len(s)
    if s[i : i + 2] == "//":
        nl = s.find("\n", i)
        return n if nl == -1 else nl + 1
    if s[i : i + 2] == "/*":
        depth = 1
        i += 2
        while i < n and depth > 0:
            if s[i : i + 2] == "/*":
                depth += 1
                i += 2
            elif s[i : i + 2] == "*/":
                depth -= 1
                i += 2
            else:
                i += 1
        return i
    if s[i] == "r" or (s[i] == "b" and i + 1 < n and s[i + 1] == "r"):
        val, nxt = parse_rust_string_at(s, i)
        if val is not None:
            return nxt
    if s[i] == '"':
        val, nxt = parse_rust_string_at(s, i)
        if val is not None:
            return nxt
    if s[i] == "'":
        if i + 2 < n and s[i + 1] == "\\":
            ec = s.find("'", i + 2)
            if ec != -1 and ec - i <= 10:
                return ec + 1
        elif i + 2 < n and s[i + 2] == "'":
            return i + 3
    return i + 1


def extract_rust_tests(path: str) -> list[tuple[str, bool, str]]:
    """Lexer-aware extractor of all real `#[test] fn name() { ... }` in a Rust file."""
    with open(path, encoding="utf-8") as f:
        txt = f.read()
    n = len(txt)
    i = 0
    tests: list[tuple[str, bool, str]] = []
    pending_test = False
    pending_ignored = False

    while i < n:
        c = txt[i]
        if txt[i : i + 2] in ("//", "/*") or c in ('"', "'") or c == "r" or (c == "b" and i + 1 < n and txt[i + 1] == "r"):
            nxt = advance_rust_token_or_string(txt, i)
            if nxt > i + 1 or txt[i : i + 2] in ("//", "/*") or c == '"':
                # Note: comments between #[test] and fn do NOT clear pending_test!
                if txt[i : i + 2] not in ("//", "/*"):
                    pending_test = False
                    pending_ignored = False
                i = nxt
                continue
        if txt[i : i + 2] == "#[":
            j = i + 2
            depth = 1
            while j < n and depth > 0:
                if txt[j] == "[":
                    depth += 1
                    j += 1
                elif txt[j] == "]":
                    depth -= 1
                    j += 1
                else:
                    j = advance_rust_token_or_string(txt, j)
            attr = txt[i:j]
            if re.match(r"^#\[\s*test\s*\]$", attr):
                pending_test = True
            elif attr.startswith("#[ignore"):
                pending_ignored = True
            i = j
            continue
        if pending_test:
            if c.isspace():
                i += 1
                continue
            m = re.match(r"(?:pub(?:\([^)]*\))?\s+)?fn\s+(\w+)\s*\(\s*\)\s*\{", txt[i:])
            if m:
                name = m.group(1)
                body_start = i + m.end() - 1
                depth = 0
                j = body_start
                while j < n:
                    ch = txt[j]
                    if ch in ("{", "}"):
                        depth += 1 if ch == "{" else -1
                        j += 1
                        if depth == 0:
                            tests.append((name, pending_ignored, txt[body_start:j]))
                            i = j
                            break
                    else:
                        j = advance_rust_token_or_string(txt, j)
                pending_test = False
                pending_ignored = False
                continue
            else:
                pending_test = False
                pending_ignored = False
        i += 1
    return tests


def find_helper_calls(body: str, names: set[str]) -> list[tuple[str, list[str]]]:
    """Find top-level/statement calls to any helper in `names` inside a test function body."""
    calls: list[tuple[str, list[str]]] = []
    n = len(body)
    i = 0
    last_code_char = ""
    while i < n:
        c = body[i]
        if c.isspace():
            i += 1
            continue
        if body[i : i + 2] in ("//", "/*"):
            i = advance_rust_token_or_string(body, i)
            continue
        if c == '"':
            i = advance_rust_token_or_string(body, i)
            last_code_char = '"'
            continue
        if c == "r" or (c == "b" and i + 1 < n and body[i + 1] == "r"):
            val, nxt = parse_rust_string_at(body, i)
            if val is not None:
                i = nxt
                last_code_char = '"'
                continue
        if c.isalpha() or c == "_":
            j = i
            while j < n and (body[j].isalnum() or body[j] == "_"):
                j += 1
            ident = body[i:j]
            is_method = last_code_char == "."
            k = skip_ws_and_comments(body, j)
            if ident in names and not is_method and k < n and body[k] == "(":
                args, end_pos = parse_paren_args(body, k)
                calls.append((ident, args))
                last_code_char = ")"
                i = end_pos
                continue
            last_code_char = ident[-1]
            i = j
            continue
        last_code_char = c
        i += 1
    return calls


def extract_local_str_vars(body: str) -> dict[str, str]:
    """Extract simple `let <var> = r#"..."#;` local string bindings inside a test function body."""
    out: dict[str, str] = {}
    n = len(body)
    i = 0
    while i < n:
        if body[i : i + 2] in ("//", "/*") or body[i] == '"':
            i = advance_rust_token_or_string(body, i)
            continue
        if body[i] == "r" or (body[i] == "b" and i + 1 < n and body[i + 1] == "r"):
            val, nxt = parse_rust_string_at(body, i)
            if val is not None:
                i = nxt
                continue
        if body.startswith("let", i) and (i == 0 or not (body[i - 1].isalnum() or body[i - 1] == "_")):
            j = i + 3
            if j < n and body[j].isspace():
                j = skip_ws_and_comments(body, j)
                m = re.match(r"(?:mut\s+)?(\w+)\s*(?::[^=]+)?=\s*", body[j:])
                if m:
                    var_name = m.group(1)
                    val_start = skip_ws_and_comments(body, j + m.end())
                    val, nxt = parse_rust_string_at(body, val_start)
                    if val is not None:
                        out[var_name] = val
                        i = nxt
                        continue
        i += 1
    return out


def parse_paren_args(s: str, open_paren: int) -> tuple[list[str], int]:
    """Parse comma-separated raw argument expressions inside `(...)`."""
    assert s[open_paren] == "("
    n = len(s)
    i = open_paren + 1
    args: list[str] = []
    cur_start = i
    depth_p = 1
    depth_b = 0
    depth_c = 0
    while i < n:
        ch = s[i]
        if s[i : i + 2] in ("//", "/*") or ch == '"':
            i = advance_rust_token_or_string(s, i)
            continue
        if ch == "r" or (ch == "b" and i + 1 < n and s[i + 1] == "r"):
            val, nxt = parse_rust_string_at(s, i)
            if val is not None:
                i = nxt
                continue
        if ch == "'":
            nxt = advance_rust_token_or_string(s, i)
            if nxt > i + 1:
                i = nxt
                continue
        if ch == "(":
            depth_p += 1
        elif ch == ")":
            depth_p -= 1
            if depth_p == 0:
                seg = s[cur_start:i].strip()
                if seg:
                    args.append(seg)
                return args, i + 1
        elif ch == "[":
            depth_b += 1
        elif ch == "]":
            depth_b -= 1
        elif ch == "{":
            depth_c += 1
        elif ch == "}":
            depth_c -= 1
        elif ch == "," and depth_p == 1 and depth_b == 0 and depth_c == 0:
            seg = s[cur_start:i].strip()
            if seg:
                args.append(seg)
            cur_start = i + 1
        i += 1
    return args, n


def eval_rust_str_expr(expr: str, local_vars: dict[str, str] | None = None) -> str | None:
    """Evaluate a literal Rust string expression (`r#"..."#`, `"..."`, `concat!(...)`, or local `let` var)."""
    s = expr.strip()
    s = s[skip_ws_and_comments(s, 0) :]
    if local_vars and re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", s) and s in local_vars:
        return local_vars[s]
    # Strip trailing comments
    val, nxt = parse_rust_string_at(s, 0)
    if val is not None:
        rest = s[skip_ws_and_comments(s, nxt) :]
        if not rest:
            return val
    # Handle `concat!(...)`
    if s.startswith("concat!"):
        lp = s.find("(")
        if lp != -1:
            parts, _ = parse_paren_args(s, lp)
            out = []
            for p in parts:
                pv = eval_rust_str_expr(p, local_vars)
                if pv is None:
                    return None
                out.append(pv)
            return "".join(out)
    return None


def unindent_expect(s: str) -> str:
    """Replicate `expect_test::expect!` exact unindent semantics."""
    if "\n" not in s:
        return s
    if s.startswith("\n"):
        s = s[1:]
    lines = s.splitlines(keepends=True)
    if lines and lines[-1].strip() == "":
        lines.pop()
    if not lines:
        return ""
    indents = [len(ln) - len(ln.lstrip(" ")) for ln in lines if ln.strip() != ""]
    min_indent = min(indents) if indents else 0
    out = []
    for ln in lines:
        if ln.strip() == "":
            out.append("\n" if ln.endswith("\n") else "")
        else:
            out.append(ln[min_indent:])
    return "".join(out)


def parse_expect_expr(expr: str) -> str | None:
    """Parse `expect![[r#"..."#]]`, `expect![["..."]]`, `expect!["..."]`, `expect![[]]`."""
    s = expr.strip()
    s = s[skip_ws_and_comments(s, 0) :]
    m = re.match(r"expect!\s*(\[\[|\[|\()", s)
    if not m:
        return None
    open_d = m.group(1)
    close_d = "]]" if open_d == "[[" else ("]" if open_d == "[" else ")")
    inner = s[m.end() :]
    end_idx = inner.rfind(close_d)
    if end_idx == -1:
        return None
    inner = inner[:end_idx].strip()
    if inner == "":
        return ""
    val = eval_rust_str_expr(inner)
    if val is None:
        return None
    return unindent_expect(val)


def parse_str_slice_expr(expr: str) -> list[str] | None:
    """Parse `&["a", "b", r#"c"#]` for extend_selection `do_check`."""
    s = expr.strip()
    s = s[skip_ws_and_comments(s, 0) :]
    if s.startswith("&"):
        s = s[1:].strip()
    if not (s.startswith("[") and s.endswith("]")):
        return None
    inner = s[1:-1]
    items: list[str] = []
    i = 0
    n = len(inner)
    while i < n:
        i = skip_ws_and_comments(inner, i)
        if i >= n:
            break
        val, nxt = parse_rust_string_at(inner, i)
        if val is None:
            return None
        items.append(val)
        i = skip_ws_and_comments(inner, nxt)
        if i < n and inner[i] == ",":
            i += 1
    return items


# =============================================================================
# 3. Exact rust-analyzer Fixture, Cursor ($0), Annotation (//^^^), Tag (<fold>) Parsers
# =============================================================================


def trim_indent(text: str) -> str:
    """Exact port of `stdx::trim_indent`."""
    if text.startswith("\n"):
        text = text[1:]
    lines_no_end = text.splitlines()
    non_empty = [ln for ln in lines_no_end if ln.strip() != ""]
    indent = min((len(ln) - len(ln.lstrip()) for ln in non_empty), default=0)
    out = []
    for ln in text.splitlines(keepends=True):
        if len(ln) <= indent:
            out.append(ln.lstrip(" "))
        else:
            out.append(ln[indent:])
    return "".join(out)


def concat_fixture(prefix: str, ra_fixture: str) -> str:
    """Exact port of `ide_completion::tests::concat_fixture`."""
    buf: list[str] = []
    pos = 0
    for line in ra_fixture.splitlines(keepends=True):
        if line.strip() == "" or line.startswith("//-"):
            buf.append(line)
            pos += len(line)
            continue
        rest = ra_fixture[pos:]
        buf.append(prefix)
        buf.append(rest)
        return "".join(buf)
    buf.append(prefix)
    return "".join(buf)


@dataclass
class FixtureFile:
    path: str
    text: str
    krate: str | None = None
    deps: list[str] = field(default_factory=list)
    edition: str | None = None
    cfgs: list[tuple[str, str | None]] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    crate_attrs: list[str] = field(default_factory=list)
    new_source_root: str | None = None
    library: bool = False


@dataclass
class ParsedFixture:
    files: list[FixtureFile]
    minicore_flags: list[str]
    proc_macros: list[str]
    toolchain: str | None
    target_arch: str | None
    target_data_layout: str | None
    cursor_file_idx: int | None = None
    cursor_offset: int | None = None
    cursor_range: tuple[int, int] | None = None
    annotations: list[tuple[int, int, int, str]] = field(default_factory=list)  # (file_idx, start_byte, end_byte, content)


def parse_meta_line(meta: str) -> FixtureFile:
    parts = meta.strip().split()
    path = parts[0]
    ff = FixtureFile(path=path, text="")
    for comp in parts[1:]:
        if comp == "library":
            ff.library = True
            continue
        if ":" not in comp:
            continue
        k, v = comp.split(":", 1)
        if k == "crate":
            ff.krate = v
        elif k == "deps":
            ff.deps = [d for d in v.split(",") if d]
        elif k == "edition":
            ff.edition = v
        elif k == "crate-attr":
            ff.crate_attrs.append(v)
        elif k == "cfg":
            for entry in v.split(","):
                if "=" in entry:
                    ck, cv = entry.split("=", 1)
                    ff.cfgs.append((ck, cv))
                elif entry:
                    ff.cfgs.append((entry, None))
        elif k == "env":
            for entry in v.split(","):
                if "=" in entry:
                    ek, ev = entry.split("=", 1)
                    ff.env[ek] = ev
        elif k == "new_source_root":
            ff.new_source_root = v
    return ff


def extract_line_annotations(line: str) -> list[dict[str, Any]]:
    """Exact port of `test_utils::extract_line_annotations` (UTF-8 byte offsets)."""
    res: list[dict[str, Any]] = []
    offset = 0
    marker = "^" if "^" in line else "|"
    while True:
        idx = line.find(marker)
        if idx == -1:
            break
        offset += len(line[:idx].encode("utf-8"))
        line = line[idx:]
        caret_len = 0
        while caret_len < len(line) and line[caret_len] == "^":
            caret_len += 1
        continuation = False
        if caret_len == 0:
            continuation = True
            caret_len = 1
        start_b = offset
        end_b = offset + caret_len  # '^' and '|' are 1-byte ASCII
        line_no_caret = line[caret_len:]
        end_marker = line_no_caret.find("$")
        nxt_idx = line_no_caret.find(marker)
        nxt = len(line) if nxt_idx == -1 else nxt_idx + caret_len

        cond = (
            end_marker != -1
            and end_marker < nxt
            and (
                end_marker + 1 == len(line_no_caret)
                or line_no_caret[end_marker + 1].isspace()
                or line_no_caret[end_marker + 1] == "^"
            )
        )
        if cond:
            content = line_no_caret[:end_marker]
        else:
            content = line_no_caret[: nxt - caret_len].rstrip()

        is_file = False
        if not continuation and content.startswith("file"):
            is_file = True
            content = content[4:]
        content = content.lstrip()
        if continuation:
            res.append({"kind": "cont", "offset": end_b, "content": content})
        else:
            res.append({"kind": "ann", "start": start_b, "end": end_b, "content": content, "file": is_file})
        offset += len(line[:nxt].encode("utf-8"))
        line = line[nxt:]
    return res


def extract_annotations(text: str) -> list[tuple[int, int, str]]:
    """Exact port of `test_utils::extract_annotations` returning (start_byte, end_byte, content)."""
    res: list[list[Any]] = []
    # Map line_len (UTF-8 bytes) -> line_start (UTF-8 byte offset), kept sorted by key
    line_start_map: dict[int, int] = {}
    line_start = 0
    prev_line_anns: list[tuple[int, int]] = []
    total_bytes = len(text.encode("utf-8"))

    for line in text.splitlines(keepends=True):
        this_line_anns: list[tuple[int, int]] = []
        if "//" in line:
            prefix, suffix = line.split("//", 1)
            ann_offset = len(prefix.encode("utf-8")) + 2
            for ann in extract_line_annotations(suffix.rstrip("\r\n")):
                if ann["kind"] == "ann":
                    rs = ann["start"] + ann_offset
                    re_ = ann["end"] + ann_offset
                    this_line_anns.append((re_, len(res)))
                    if ann["file"]:
                        res.append([0, total_bytes, ann["content"]])
                    else:
                        # Smallest key >= re_ in line_start_map
                        cands = [k for k in line_start_map if k >= re_]
                        if not cands:
                            # Fallback to largest previous line if CRLF/edge
                            prev_start = line_start_map[max(line_start_map)] if line_start_map else 0
                        else:
                            prev_start = line_start_map[min(cands)]
                        res.append([rs + prev_start, re_ + prev_start, ann["content"]])
                else:
                    off = ann["offset"] + ann_offset
                    match_idx = None
                    for poff, idx in prev_line_anns:
                        if poff == off:
                            match_idx = idx
                            break
                    if match_idx is not None:
                        if not res[match_idx][2].endswith("\n"):
                            res[match_idx][2] += "\n"
                        res[match_idx][2] += ann["content"] + "\n"
                        this_line_anns.append((off, match_idx))
            line_len = ann_offset
        else:
            line_len = len(line.encode("utf-8"))

        # line_start_map = line_start_map.split_off(&line_length) -> keep keys >= line_len
        line_start_map = {k: v for k, v in line_start_map.items() if k >= line_len}
        line_start_map[line_len] = line_start
        line_start += len(line.encode("utf-8"))
        prev_line_anns = this_line_anns

    return [(int(a), int(b), str(c)) for a, b, c in res]


def extract_tags(text: str, tag: str) -> tuple[list[tuple[int, int, str | None]], str]:
    """Exact port of `test_utils::extract_tags` returning UTF-8 byte ranges + stripped text."""
    open_tok = f"<{tag}"
    close_tok = f"</{tag}>"
    ranges: list[tuple[int, int, str | None]] = []
    res_parts: list[str] = []
    res_bytes = 0
    stack: list[tuple[int, str | None]] = []
    pos = 0
    n = len(text)
    while pos < n:
        lt = text.find("<", pos)
        if lt == -1:
            chunk = text[pos:]
            res_parts.append(chunk)
            res_bytes += len(chunk.encode("utf-8"))
            break
        chunk = text[pos:lt]
        res_parts.append(chunk)
        res_bytes += len(chunk.encode("utf-8"))
        pos = lt
        if text.startswith(open_tok, pos):
            gt = text.find(">", pos + len(open_tok))
            if gt == -1:
                raise ValueError("unclosed <tag")
            attr = text[pos + len(open_tok) : gt].strip() or None
            pos = gt + 1
            stack.append((res_bytes, attr))
        elif text.startswith(close_tok, pos):
            pos += len(close_tok)
            from_b, attr = stack.pop()
            ranges.append((from_b, res_bytes, attr))
        else:
            res_parts.append("<")
            res_bytes += 1
            pos += 1
    ranges.sort(key=lambda r: (r[0], r[1]))
    return ranges, "".join(res_parts)


def parse_ra_fixture(ra_fixture: str, want_annotations: bool = False) -> ParsedFixture:
    """Exact port of `FixtureWithProjectMeta::parse` + `ChangeFixture` cursor stripping."""
    fixture = trim_indent(ra_fixture)
    toolchain = None
    target_data_layout = None
    target_arch = None
    proc_macros: list[str] = []
    minicore_flags: list[str] = []

    while True:
        if fixture.startswith("//- toolchain:"):
            meta, _, fixture = fixture[len("//- toolchain:") :].partition("\n")
            toolchain = meta.strip()
        elif fixture.startswith("//- target_data_layout:"):
            meta, _, fixture = fixture[len("//- target_data_layout:") :].partition("\n")
            target_data_layout = meta.strip()
        elif fixture.startswith("//- target_arch:"):
            meta, _, fixture = fixture[len("//- target_arch:") :].partition("\n")
            target_arch = meta.strip()
        elif fixture.startswith("//- proc_macros:"):
            meta, _, fixture = fixture[len("//- proc_macros:") :].partition("\n")
            proc_macros = [x.strip() for x in meta.split(",") if x.strip()]
        elif fixture.startswith("//- minicore:"):
            meta, _, fixture = fixture[len("//- minicore:") :].partition("\n")
            minicore_flags = [x.strip() for x in meta.split(",") if x.strip()]
        else:
            break

    files: list[FixtureFile] = []
    if "//- /" not in fixture:
        files.append(FixtureFile(path="/main.rs", text=fixture))
    else:
        for line in fixture.splitlines(keepends=True):
            if line.startswith("//-"):
                files.append(parse_meta_line(line[3:]))
            elif files:
                files[-1].text += line

    cursor_file_idx = None
    cursor_offset = None
    cursor_range = None
    for idx, ff in enumerate(files):
        txt = ff.text
        if "$0" in txt:
            if "\\$0" in txt:
                ff.text = txt.replace("\\$0", "$0")
            else:
                p1 = txt.find("$0")
                b1 = len(txt[:p1].encode("utf-8"))
                stripped1 = txt[:p1] + txt[p1 + 2 :]
                p2 = stripped1.find("$0")
                if p2 != -1:
                    b2 = len(stripped1[:p2].encode("utf-8"))
                    ff.text = stripped1[:p2] + stripped1[p2 + 2 :]
                    cursor_file_idx = idx
                    cursor_range = (b1, b2)
                else:
                    ff.text = stripped1
                    cursor_file_idx = idx
                    cursor_offset = b1

    annotations: list[tuple[int, int, int, str]] = []
    if want_annotations:
        for idx, ff in enumerate(files):
            for sb, eb, content in extract_annotations(ff.text):
                annotations.append((idx, sb, eb, content))

    return ParsedFixture(
        files=files,
        minicore_flags=minicore_flags,
        proc_macros=proc_macros,
        toolchain=toolchain,
        target_arch=target_arch,
        target_data_layout=target_data_layout,
        cursor_file_idx=cursor_file_idx,
        cursor_offset=cursor_offset,
        cursor_range=cursor_range,
        annotations=annotations,
    )


# =============================================================================
# 4. Test Case Representation & Per-Feature Extraction + Honest Bucketing
# =============================================================================


@dataclass
class SubCheck:
    kind: str  # feature-specific check kind
    fixture: ParsedFixture
    expected: Any = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class TestCase:
    id: str
    feature: str
    source_file: str
    test_fn: str
    bucket: str  # "in_scope" | "out_of_scope" | "skipped_harness"
    bucket_reason: str | None = None
    subchecks: list[SubCheck] = field(default_factory=list)
    uses_minicore: bool = False
    multi_file: bool = False
    multi_crate: bool = False


def check_fixture_scope(pf: ParsedFixture) -> tuple[str | None, str | None]:
    """Return `(bucket, reason)` if a fixture is genuinely out-of-scope or harness-skipped, else `(None, None)`."""
    if pf.proc_macros:
        return "out_of_scope", "proc_macro_fixture"
    if pf.toolchain is not None:
        return "out_of_scope", "nightly_or_custom_toolchain"
    if pf.target_arch is not None or pf.target_data_layout is not None:
        return "out_of_scope", "target_layout_or_arch_fixture"
    for ff in pf.files:
        if "#[rust_analyzer::rust_fixture]" in ff.text:
            return "out_of_scope", "ra_fixture_in_string"
        if ff.env:
            return "skipped_harness", "fixture_env_vars"
        if ff.crate_attrs:
            return "skipped_harness", "fixture_crate_attrs"
        # Allow `cfg:test` (rsym enables test cfg on workspace crates); custom `--cfg k=v` needs rustflags
        non_test_cfgs = [(k, v) for k, v in ff.cfgs if k != "test" or v is not None]
        if non_test_cfgs:
            return "skipped_harness", "fixture_custom_cfg"
        # Check for proc-macro crate targets
        if ff.krate and ff.krate.startswith("proc-macro:"):
            return "out_of_scope", "proc_macro_fixture"
    return None, None


def finalize_case(
    tc_id: str,
    feature: str,
    rel_file: str,
    fn_name: str,
    subchecks: list[SubCheck],
    bucket_override: tuple[str, str] | None = None,
) -> TestCase:
    if bucket_override is not None:
        return TestCase(
            id=tc_id,
            feature=feature,
            source_file=rel_file,
            test_fn=fn_name,
            bucket=bucket_override[0],
            bucket_reason=bucket_override[1],
        )
    if not subchecks:
        return TestCase(
            id=tc_id,
            feature=feature,
            source_file=rel_file,
            test_fn=fn_name,
            bucket="skipped_harness",
            bucket_reason="unparsed_test_body",
        )
    for sc in subchecks:
        b, r = check_fixture_scope(sc.fixture)
        if b is not None:
            return TestCase(
                id=tc_id,
                feature=feature,
                source_file=rel_file,
                test_fn=fn_name,
                bucket=b,
                bucket_reason=r,
            )
    uses_mc = any(bool(sc.fixture.minicore_flags) for sc in subchecks)
    multi_file = any(len(sc.fixture.files) > 1 for sc in subchecks)
    multi_crate = any(sum(1 for ff in sc.fixture.files if ff.krate) > 1 for sc in subchecks)
    return TestCase(
        id=tc_id,
        feature=feature,
        source_file=rel_file,
        test_fn=fn_name,
        bucket="in_scope",
        subchecks=subchecks,
        uses_minicore=uses_mc,
        multi_file=multi_file,
        multi_crate=multi_crate,
    )


def extract_goto_definition_cases(ra_root: str) -> list[TestCase]:
    rel = "crates/ide/src/goto_definition.rs"
    cases = []
    for name, _ign, body in extract_rust_tests(os.path.join(ra_root, rel)):
        tc_id = f"goto_definition::{name}"
        if "ra_fixture" in name and "#[rust_analyzer::rust_fixture]" in body:
            cases.append(finalize_case(tc_id, "goto_definition", rel, name, [], ("out_of_scope", "ra_fixture_in_string")))
            continue
        calls = find_helper_calls(body, {"check", "check_name", "check_unresolved", "check_no_definition"})
        scs: list[SubCheck] = []
        failed_parse = False
        for hname, args in calls:
            if hname == "check" and len(args) >= 1:
                raw = eval_rust_str_expr(args[0])
                if raw is None:
                    failed_parse = True
                    continue
                pf = parse_ra_fixture(raw, want_annotations=True)
                scs.append(SubCheck(kind="def_annotations", fixture=pf))
            elif hname == "check_name" and len(args) >= 2:
                exp_name = eval_rust_str_expr(args[0])
                raw = eval_rust_str_expr(args[1])
                if exp_name is None or raw is None:
                    failed_parse = True
                    continue
                pf = parse_ra_fixture(raw, want_annotations=False)
                scs.append(SubCheck(kind="def_name", fixture=pf, expected=exp_name))
            elif hname in ("check_unresolved", "check_no_definition") and len(args) >= 1:
                raw = eval_rust_str_expr(args[0])
                if raw is None:
                    failed_parse = True
                    continue
                pf = parse_ra_fixture(raw, want_annotations=False)
                scs.append(SubCheck(kind="def_empty", fixture=pf))
        if failed_parse and not scs:
            cases.append(finalize_case(tc_id, "goto_definition", rel, name, [], ("skipped_harness", "unparsed_fixture_expr")))
        else:
            cases.append(finalize_case(tc_id, "goto_definition", rel, name, scs))
    return cases


def extract_goto_type_definition_cases(ra_root: str) -> list[TestCase]:
    rel = "crates/ide/src/goto_type_definition.rs"
    cases = []
    for name, _ign, body in extract_rust_tests(os.path.join(ra_root, rel)):
        tc_id = f"goto_type_definition::{name}"
        calls = find_helper_calls(body, {"check"})
        scs = []
        for _h, args in calls:
            if len(args) >= 1:
                raw = eval_rust_str_expr(args[0])
                if raw is not None:
                    scs.append(SubCheck(kind="typedef_annotations", fixture=parse_ra_fixture(raw, want_annotations=True)))
        cases.append(finalize_case(tc_id, "goto_type_definition", rel, name, scs))
    return cases


def extract_goto_implementation_cases(ra_root: str) -> list[TestCase]:
    rel = "crates/ide/src/goto_implementation.rs"
    cases = []
    for name, _ign, body in extract_rust_tests(os.path.join(ra_root, rel)):
        tc_id = f"goto_implementation::{name}"
        calls = find_helper_calls(body, {"check", "check_with_config"})
        if any(h == "check_with_config" for h, _ in calls):
            cases.append(finalize_case(tc_id, "goto_implementation", rel, name, [], ("out_of_scope", "ra_custom_search_scope_or_filter")))
            continue
        scs = []
        for _h, args in calls:
            if len(args) >= 1:
                raw = eval_rust_str_expr(args[0])
                if raw is not None:
                    scs.append(SubCheck(kind="impl_annotations", fixture=parse_ra_fixture(raw, want_annotations=True)))
        cases.append(finalize_case(tc_id, "goto_implementation", rel, name, scs))
    return cases


def parse_references_expect(exp_text: str) -> tuple[list[tuple[int, int, int]], list[tuple[int, int, int, str]]]:
    """
    Parse RA `references.rs` expect block into:
      (declarations: [(file_id, start, end)], refs: [(file_id, start, end, tag)])
    """
    decls: list[tuple[int, int, int]] = []
    refs: list[tuple[int, int, int, str]] = []
    lines = [ln.strip() for ln in exp_text.splitlines()]
    # Format A: declaration header(s), blank line, then `FileId(k) s..e [tag]`
    # Format B (highlights/control-flow): only `FileId(k) s..e [tag]` lines with no decl header
    in_refs = False
    has_blank = any(ln == "" for ln in lines if lines)
    for ln in lines:
        if ln == "":
            in_refs = True
            continue
        m_ref = re.match(r"^FileId\((\d+)\)\s+(\d+)\.\.(\d+)(?:\s+(.*))?$", ln)
        if m_ref and (in_refs or not has_blank):
            refs.append((int(m_ref.group(1)), int(m_ref.group(2)), int(m_ref.group(3)), (m_ref.group(4) or "").strip()))
        elif not in_refs:
            # e.g. `foo Function FileId(0) 0..15 3..6`
            m_decl = re.search(r"FileId\((\d+)\)\s+(\d+)\.\.(\d+)(?:\s+(\d+)\.\.(\d+))?", ln)
            if m_decl:
                fid = int(m_decl.group(1))
                sb = int(m_decl.group(4) or m_decl.group(2))
                eb = int(m_decl.group(5) or m_decl.group(3))
                decls.append((fid, sb, eb))
    return decls, refs


def extract_references_cases(ra_root: str) -> list[TestCase]:
    rel = "crates/ide/src/references.rs"
    cases = []
    for name, _ign, body in extract_rust_tests(os.path.join(ra_root, rel)):
        tc_id = f"references::{name}"
        calls = find_helper_calls(body, {"check", "check_with_filters", "check_with_scope", "check_with_scope_and_filters"})
        if any(h in ("check_with_scope", "check_with_scope_and_filters") for h, _ in calls):
            cases.append(finalize_case(tc_id, "references", rel, name, [], ("out_of_scope", "ra_custom_search_scope_or_filter")))
            continue
        # If check_with_filters has non-false exclude_imports/exclude_tests, that's an RA-only filter
        has_custom_filter = False
        scs = []
        for hname, args in calls:
            if hname == "check" and len(args) >= 2:
                raw = eval_rust_str_expr(args[0])
                exp = parse_expect_expr(args[1])
                if raw is not None and exp is not None:
                    pf = parse_ra_fixture(raw, want_annotations=False)
                    decls, refs = parse_references_expect(exp)
                    scs.append(SubCheck(kind="references", fixture=pf, expected={"decls": decls, "refs": refs, "raw_expect": exp}))
            elif hname == "check_with_filters" and len(args) >= 4:
                excl_imp = args[1].strip()
                excl_tst = args[2].strip()
                if excl_imp != "false" or excl_tst != "false":
                    has_custom_filter = True
                    continue
                raw = eval_rust_str_expr(args[0])
                exp = parse_expect_expr(args[3])
                if raw is not None and exp is not None:
                    pf = parse_ra_fixture(raw, want_annotations=False)
                    # Note: `new_source_root:library` tests RA's SourceRoot::is_library filtering
                    if any(ff.new_source_root == "library" or ff.library for ff in pf.files):
                        has_custom_filter = True
                        continue
                    decls, refs = parse_references_expect(exp)
                    scs.append(SubCheck(kind="references", fixture=pf, expected={"decls": decls, "refs": refs, "raw_expect": exp}))
        if has_custom_filter:
            cases.append(finalize_case(tc_id, "references", rel, name, [], ("out_of_scope", "ra_custom_search_scope_or_filter")))
        else:
            cases.append(finalize_case(tc_id, "references", rel, name, scs))
    return cases


def extract_hover_cases(ra_root: str) -> list[TestCase]:
    rel = "crates/ide/src/hover/tests.rs"
    cases = []
    oos_helpers = {
        "check_actions": "ra_internal_hover_actions",
        "check_hover_range_actions": "ra_internal_hover_actions",
        "check_hover_fields_limit": "ra_internal_hover_config",
        "check_hover_enum_variants_limit": "ra_internal_hover_config",
        "check_assoc_count": "ra_internal_hover_config",
        "check_hover_no_links": "ra_internal_hover_config",
        "check_hover_no_memory_layout": "ra_internal_hover_config",
        "check_hover_no_markdown": "ra_internal_hover_config",
        "check_with_config": "ra_internal_hover_config",
    }
    in_helpers = {"check", "check_hover_no_result", "check_hover_range", "check_hover_range_no_results"}
    all_helpers = set(oos_helpers.keys()) | in_helpers

    for name, _ign, body in extract_rust_tests(os.path.join(ra_root, rel)):
        tc_id = f"hover::{name}"
        if name in ("hover_feature", "resolve_array_type_with_anon_const_panic"):
            cases.append(finalize_case(tc_id, "hover", rel, name, [], ("out_of_scope", "ra_internal_hover_config")))
            continue
        calls = find_helper_calls(body, all_helpers)
        oos_hit = next((oos_helpers[h] for h, _ in calls if h in oos_helpers), None)
        if oos_hit is not None:
            cases.append(finalize_case(tc_id, "hover", rel, name, [], ("out_of_scope", oos_hit)))
            continue
        scs = []
        for hname, args in calls:
            if hname in ("check", "check_hover_range") and len(args) >= 2:
                raw = eval_rust_str_expr(args[0])
                exp = parse_expect_expr(args[1])
                if raw is not None and exp is not None:
                    pf = parse_ra_fixture(raw, want_annotations=False)
                    kind = "hover_range" if hname == "check_hover_range" else "hover"
                    scs.append(SubCheck(kind=kind, fixture=pf, expected=exp))
            elif hname in ("check_hover_no_result", "check_hover_range_no_results") and len(args) >= 1:
                raw = eval_rust_str_expr(args[0])
                if raw is not None:
                    pf = parse_ra_fixture(raw, want_annotations=False)
                    kind = "hover_range_none" if hname == "check_hover_range_no_results" else "hover_none"
                    scs.append(SubCheck(kind=kind, fixture=pf, expected=None))
        cases.append(finalize_case(tc_id, "hover", rel, name, scs))
    return cases


def parse_inlay_expect_debug(exp_text: str) -> list[tuple[int, int, str]] | None:
    """
    Parse RA `check_expect` / `check_expect_clear_loc` Debug output into `[(start_byte, end_byte, label)]`.
    Preserves exact order of bare string literals (`"impl "`, `"<"`, `" = ()>"`) AND `InlayHintLabelPart { text: "..." }`.
    """
    if not exp_text.strip() or exp_text.strip() == "[]":
        return []
    out: list[tuple[int, int, str]] = []
    for m in re.finditer(r"\(\s*(\d+)\.\.(\d+),\s*\[", exp_text):
        sb, eb = int(m.group(1)), int(m.group(2))
        pos = m.end()
        depth = 1
        while pos < len(exp_text) and depth > 0:
            ch = exp_text[pos]
            if ch == '"':
                pos = advance_rust_token_or_string(exp_text, pos)
                continue
            if ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
            pos += 1
        inner = exp_text[m.end() : pos - 1]
        parts: list[str] = []
        i = 0
        n = len(inner)
        while i < n:
            i = skip_ws_and_comments(inner, i)
            if i >= n:
                break
            if inner[i] == ",":
                i += 1
                continue
            if inner[i] == '"':
                val, nxt = parse_rust_string_at(inner, i)
                if val is not None:
                    parts.append(val)
                    i = nxt
                    continue
            if inner.startswith("InlayHintLabelPart", i):
                lb = inner.find("{", i)
                if lb == -1:
                    break
                bd = 1
                j = lb + 1
                while j < n and bd > 0:
                    if inner[j] == '"':
                        j = advance_rust_token_or_string(inner, j)
                        continue
                    if inner[j] == "{":
                        bd += 1
                    elif inner[j] == "}":
                        bd -= 1
                    j += 1
                struct_txt = inner[lb:j]
                tm = re.search(r'text:\s*"((?:[^"\\]|\\.)*)"', struct_txt)
                if tm:
                    val, _ = parse_rust_string_at('"' + tm.group(1) + '"', 0)
                    if val is not None:
                        parts.append(val)
                i = j
                continue
            i += 1
        out.append((sb, eb, "".join(parts)))
    return out


def extract_inlay_hints_cases(ra_root: str) -> list[TestCase]:
    files = sorted(glob.glob(os.path.join(ra_root, "crates/ide/src/inlay_hints/*.rs"))) + [
        os.path.join(ra_root, "crates/ide/src/inlay_hints.rs")
    ]
    cases = []
    for path in files:
        rel = os.path.relpath(path, ra_root)
        submod = os.path.splitext(os.path.basename(path))[0]
        for name, _ign, body in extract_rust_tests(path):
            tc_id = f"inlay_hints::{submod}::{name}"
            if submod in INLAY_PROPRIETARY_MODULES:
                cases.append(finalize_case(tc_id, "inlay_hints", rel, name, [], ("out_of_scope", f"ra_proprietary_inlay_kind:{submod}")))
                continue
            if submod == "ra_fixture":
                cases.append(finalize_case(tc_id, "inlay_hints", rel, name, [], ("out_of_scope", "ra_fixture_in_string")))
                continue
            if "//- proc_macros:" in body:
                cases.append(finalize_case(tc_id, "inlay_hints", rel, name, [], ("out_of_scope", "proc_macro_fixture")))
                continue
            lvars = extract_local_str_vars(body)
            calls = find_helper_calls(
                body,
                {
                    "check",
                    "check_types",
                    "check_params",
                    "check_chains",
                    "check_missing_params",
                    "check_with_config",
                    "check_expect",
                    "check_expect_clear_loc",
                    "check_edit",
                    "check_no_edit",
                },
            )
            if any(h in ("check_edit", "check_no_edit", "check_missing_params") for h, _ in calls):
                cases.append(finalize_case(tc_id, "inlay_hints", rel, name, [], ("out_of_scope", "ra_custom_inlay_config")))
                continue
            if submod == "inlay_hints" and name == "hints_disabled":
                cases.append(finalize_case(tc_id, "inlay_hints", rel, name, [], ("out_of_scope", "ra_custom_inlay_config")))
                continue

            custom_toggle_re = re.compile(
                r"\b(EndOfLine|max_length\s*:\s*Some|hide_named_constructor_hints\s*:\s*true|"
                r"hide_closure_initialization_hints\s*:\s*true|hide_closure_parameter_hints\s*:\s*true|"
                r"hide_inferred_type_hints\s*:\s*true|ClosureStyle::|fields_to_resolve|"
                r"closure_return_type_hints\s*:\s*ClosureReturnTypeHints::Always)\b"
            )
            if custom_toggle_re.search(body):
                cases.append(finalize_case(tc_id, "inlay_hints", rel, name, [], ("out_of_scope", "ra_custom_inlay_config")))
                continue

            scs = []
            for hname, args in calls:
                if hname in ("check", "check_types", "check_params", "check_chains") and len(args) >= 1:
                    raw = eval_rust_str_expr(args[0], lvars)
                    if raw is not None:
                        pf = parse_ra_fixture(raw, want_annotations=True)
                        mode = "chaining" if hname == "check_chains" else ("type" if hname == "check_types" else ("param" if hname == "check_params" else "all"))
                        scs.append(SubCheck(kind="inlay_annotations", fixture=pf, extra={"mode": mode}))
                elif hname == "check_with_config" and len(args) >= 2:
                    cfg_expr = args[0]
                    raw = eval_rust_str_expr(args[1], lvars)
                    if raw is not None:
                        pf = parse_ra_fixture(raw, want_annotations=True)
                        has_type = "type_hints: true" in cfg_expr or "chaining_hints: true" in cfg_expr or "closure_return_type_hints" in cfg_expr or "TEST_CONFIG" in cfg_expr
                        has_param = "parameter_hints: true" in cfg_expr or "TEST_CONFIG" in cfg_expr
                        if has_type and not has_param:
                            mode = "type"
                        elif has_param and not has_type:
                            mode = "param"
                        else:
                            mode = "all"
                        scs.append(SubCheck(kind="inlay_annotations", fixture=pf, extra={"mode": mode}))
                elif hname in ("check_expect", "check_expect_clear_loc") and len(args) >= 3:
                    cfg_expr = args[0]
                    raw = eval_rust_str_expr(args[1], lvars)
                    exp = parse_expect_expr(args[2])
                    if raw is not None and exp is not None:
                        parsed_anns = parse_inlay_expect_debug(exp)
                        if parsed_anns is not None:
                            pf = parse_ra_fixture(raw, want_annotations=False)
                            pf.annotations = [(0, sb, eb, lbl) for sb, eb, lbl in parsed_anns]
                            is_chaining_only = "chaining_hints: true" in cfg_expr and "type_hints: true" not in cfg_expr and "TEST_CONFIG" not in cfg_expr
                            mode = "chaining" if is_chaining_only else ("type" if "type_hints: true" in cfg_expr and "parameter_hints: true" not in cfg_expr else "all")
                            scs.append(SubCheck(kind="inlay_annotations", fixture=pf, extra={"mode": mode}))
            cases.append(finalize_case(tc_id, "inlay_hints", rel, name, scs))
    return cases


def extract_signature_help_cases(ra_root: str) -> list[TestCase]:
    rel = "crates/ide/src/signature_help.rs"
    cases = []
    for name, _ign, body in extract_rust_tests(os.path.join(ra_root, rel)):
        tc_id = f"signature_help::{name}"
        calls = find_helper_calls(body, {"check"})
        scs = []
        for _h, args in calls:
            if len(args) >= 2:
                raw = eval_rust_str_expr(args[0])
                exp = parse_expect_expr(args[1])
                if raw is not None and exp is not None:
                    pf = parse_ra_fixture(raw, want_annotations=False)
                    scs.append(SubCheck(kind="sig_help", fixture=pf, expected=exp))
        cases.append(finalize_case(tc_id, "signature_help", rel, name, scs))
    return cases


def parse_call_item_line(line: str) -> dict[str, Any] | None:
    """Parse `caller Function FileId(0) 15..44 18..24 : FileId(0):33..39, FileId(0):47..53`."""
    line = line.strip()
    if not line:
        return None
    left, _, right = line.partition(" : ")
    m = re.match(r"^(\S+)\s+(\S+)\s+FileId\((\d+)\)\s+(\d+)\.\.(\d+)(?:\s+(\d+)\.\.(\d+))?", left.strip())
    if not m:
        return None
    name = m.group(1)
    fid = int(m.group(3))
    full_s, full_e = int(m.group(4)), int(m.group(5))
    foc_s = int(m.group(6)) if m.group(6) else full_s
    foc_e = int(m.group(7)) if m.group(7) else full_e
    sites = []
    if right.strip():
        for part in right.split(","):
            ms = re.search(r"FileId\((\d+)\):(\d+)\.\.(\d+)", part.strip())
            if ms:
                sites.append((int(ms.group(1)), int(ms.group(2)), int(ms.group(3))))
    return {"name": name, "file_id": fid, "full": (full_s, full_e), "focus": (foc_s, foc_e), "sites": sites}


def extract_call_hierarchy_cases(ra_root: str) -> list[TestCase]:
    rel = "crates/ide/src/call_hierarchy.rs"
    cases = []
    for name, _ign, body in extract_rust_tests(os.path.join(ra_root, rel)):
        tc_id = f"call_hierarchy::{name}"
        calls = find_helper_calls(body, {"check_hierarchy"})
        has_excl_tests = False
        scs = []
        for _h, args in calls:
            if len(args) >= 5:
                if args[0].strip() == "true":
                    has_excl_tests = True
                    continue
                raw = eval_rust_str_expr(args[1])
                exp_nav = parse_expect_expr(args[2])
                exp_inc = parse_expect_expr(args[3])
                exp_out = parse_expect_expr(args[4])
                if raw is not None and exp_nav is not None and exp_inc is not None and exp_out is not None:
                    pf = parse_ra_fixture(raw, want_annotations=False)
                    nav_item = parse_call_item_line(exp_nav.strip())
                    inc_items = [x for ln in exp_inc.splitlines() if (x := parse_call_item_line(ln))]
                    out_items = [x for ln in exp_out.splitlines() if (x := parse_call_item_line(ln))]
                    scs.append(
                        SubCheck(
                            kind="call_hierarchy",
                            fixture=pf,
                            expected={"nav": nav_item, "incoming": inc_items, "outgoing": out_items},
                        )
                    )
        if has_excl_tests:
            cases.append(finalize_case(tc_id, "call_hierarchy", rel, name, [], ("out_of_scope", "ra_custom_search_scope_or_filter")))
        else:
            cases.append(finalize_case(tc_id, "call_hierarchy", rel, name, scs))
    return cases


def extract_folding_ranges_cases(ra_root: str) -> list[TestCase]:
    rel = "crates/ide/src/folding_ranges.rs"
    cases = []
    for name, _ign, body in extract_rust_tests(os.path.join(ra_root, rel)):
        tc_id = f"folding_ranges::{name}"
        calls = find_helper_calls(body, {"check", "check_without_collapsed_text"})
        scs = []
        for _h, args in calls:
            if len(args) >= 1:
                raw = eval_rust_str_expr(args[0])
                if raw is not None:
                    ranges, stripped = extract_tags(raw, "fold")
                    # Folding tests pass raw text directly (no trim_indent in RA's folding_ranges.rs!)
                    pf = ParsedFixture(
                        files=[FixtureFile(path="/lib.rs", text=stripped)],
                        minicore_flags=[],
                        proc_macros=[],
                        toolchain=None,
                        target_arch=None,
                        target_data_layout=None,
                    )
                    parsed_ranges = []
                    for sb, eb, attr in ranges:
                        kind_str = attr.split(":", 1)[0] if attr else None
                        parsed_ranges.append((sb, eb, kind_str))
                    scs.append(SubCheck(kind="folding_ranges", fixture=pf, expected=parsed_ranges))
        cases.append(finalize_case(tc_id, "folding_ranges", rel, name, scs))
    return cases


def extract_extend_selection_cases(ra_root: str) -> list[TestCase]:
    rel = "crates/ide/src/extend_selection.rs"
    cases = []
    for name, _ign, body in extract_rust_tests(os.path.join(ra_root, rel)):
        tc_id = f"extend_selection::{name}"
        calls = find_helper_calls(body, {"do_check"})
        scs = []
        for _h, args in calls:
            if len(args) >= 2:
                raw = eval_rust_str_expr(args[0])
                afters = parse_str_slice_expr(args[1])
                if raw is not None and afters is not None:
                    pf = parse_ra_fixture(raw, want_annotations=False)
                    scs.append(SubCheck(kind="extend_selection", fixture=pf, expected=afters))
        cases.append(finalize_case(tc_id, "extend_selection", rel, name, scs))
    return cases


def parse_completion_expect_lines(exp_text: str) -> list[tuple[str, str, str]]:
    """Parse RA completion expect lines into [(tag2, label, full_line)]."""
    out = []
    for ln in exp_text.splitlines():
        s = ln.strip()
        if not s:
            continue
        m = re.match(r"^([a-z?]{2})\s+(\S+)(.*)$", s)
        if m:
            out.append((m.group(1), m.group(2), s))
    return out


def extract_completion_cases(ra_root: str) -> list[TestCase]:
    cases = []
    for rel_sub in COMPLETION_REL_FILES:
        rel = f"crates/{rel_sub}"
        path = os.path.join(ra_root, rel)
        if not os.path.isfile(path):
            continue
        # Disambiguate completions/record.rs vs tests/record.rs
        submod = os.path.splitext(os.path.basename(path))[0]
        if "completions/record.rs" in rel_sub:
            submod = "completions_record"
        for name, _ign, body in extract_rust_tests(path):
            tc_id = f"completion::{submod}::{name}"
            calls = find_helper_calls(
                body,
                {
                    "check",
                    "check_no_kw",
                    "check_with_base_items",
                    "check_edit",
                    "check_with_config",
                    "check_edit_with_config",
                    "check_with_private_editable",
                    "check_with_trigger_character",
                },
            )
            if not calls:
                # Handle helper-dispatched postfix_completion_for_block("unsafe"|"const")
                m_blk = re.search(r'postfix_completion_for_block\("(\w+)"\)', body)
                if m_blk:
                    kw = m_blk.group(1)
                    before = f"fn main() {{ let bar = true; bar.{kw}$0 }}"
                    after = f"fn main() {{ let bar = true; {kw} {{ bar }}$0 }}"
                    scs = [SubCheck(kind="comp_edit", fixture=parse_ra_fixture(before), expected={"what": kw, "after": after})]
                    cases.append(finalize_case(tc_id, "completion", rel, name, scs))
                    continue
                cases.append(finalize_case(tc_id, "completion", rel, name, [], ("skipped_harness", "dynamic_test_helper")))
                continue
            if any(h in ("check_with_private_editable", "check_with_config", "check_edit_with_config", "check_with_trigger_character") for h, _ in calls):
                cases.append(finalize_case(tc_id, "completion", rel, name, [], ("out_of_scope", "ra_custom_completion_config")))
                continue
            lvars = extract_local_str_vars(body)
            scs = []
            for hname, args in calls:
                if hname in ("check", "check_no_kw", "check_with_base_items") and len(args) >= 2:
                    raw = eval_rust_str_expr(args[0], lvars)
                    exp = parse_expect_expr(args[1])
                    if raw is not None and exp is not None:
                        if hname == "check_with_base_items":
                            raw = concat_fixture(BASE_ITEMS_FIXTURE, raw)
                        pf = parse_ra_fixture(raw, want_annotations=False)
                        scs.append(
                            SubCheck(
                                kind="comp_list",
                                fixture=pf,
                                expected={
                                    "items": parse_completion_expect_lines(exp),
                                    "raw_expect": exp,
                                    "no_kw": hname == "check_no_kw",
                                    "submod": submod,
                                },
                            )
                        )
                elif hname == "check_edit" and len(args) >= 3:
                    what = eval_rust_str_expr(args[0], lvars)
                    before = eval_rust_str_expr(args[1], lvars)
                    after = eval_rust_str_expr(args[2], lvars)
                    if what is not None and before is not None and after is not None:
                        pf = parse_ra_fixture(before, want_annotations=False)
                        scs.append(
                            SubCheck(
                                kind="comp_edit",
                                fixture=pf,
                                expected={"what": what, "after": trim_indent(after), "submod": submod},
                            )
                        )
            cases.append(finalize_case(tc_id, "completion", rel, name, scs))
    return cases


EXTRACTORS = {
    "goto_definition": extract_goto_definition_cases,
    "goto_type_definition": extract_goto_type_definition_cases,
    "goto_implementation": extract_goto_implementation_cases,
    "references": extract_references_cases,
    "hover": extract_hover_cases,
    "inlay_hints": extract_inlay_hints_cases,
    "signature_help": extract_signature_help_cases,
    "call_hierarchy": extract_call_hierarchy_cases,
    "folding_ranges": extract_folding_ranges_cases,
    "extend_selection": extract_extend_selection_cases,
    "completion": extract_completion_cases,
}


# =============================================================================
# 5. Synthetic Cargo Workspace Materializer (Batched Multi-Crate Architecture)
# =============================================================================


def clean_crate_name(raw_krate: str) -> str:
    """Normalize RA `crate:[kind:]name[@ver,url]` to a valid Rust crate name."""
    name = raw_krate.split("@", 1)[0]
    if ":" in name:
        _kind, name = name.split(":", 1)
    return name


def rust_lib_ident(name: str) -> str:
    return name.replace("-", "_")


@dataclass
class MaterializedSubCheck:
    case_id: str
    feature: str
    sub_idx: int
    subcheck: SubCheck
    file_paths: list[str]  # realpath for each FixtureFile index
    line_maps: list[LineMap]
    pkg_names: list[str]


def materialize_subcheck_into_workspace(
    ws_root: str,
    prefix: str,
    sc: SubCheck,
    with_std: bool,
) -> tuple[list[str], list[str], list[LineMap]]:
    """
    Materialize a ParsedFixture's crate(s) and file(s) as Cargo member package(s) inside `ws_root`.
    Returns `(member_dirs, file_paths_by_idx, line_maps_by_idx)`.
    """
    pf = sc.fixture
    # Group FixtureFiles into crates
    has_explicit_crates = any(ff.krate is not None for ff in pf.files)
    crates: list[dict[str, Any]] = []

    if not has_explicit_crates:
        # Single crate `ra_test_fixture`
        root_idx = 0
        for idx, ff in enumerate(pf.files):
            if ff.path in ("/lib.rs", "/src/lib.rs"):
                root_idx = idx
                break
            if ff.path in ("/main.rs", "/src/main.rs"):
                root_idx = idx
        edition = next((ff.edition for ff in pf.files if ff.edition), "2024")
        crates.append(
            {
                "ra_name": "ra_test_fixture",
                "deps": [],
                "edition": edition,
                "root_file_idx": root_idx,
                "file_indices": list(range(len(pf.files))),
                "root_dir": os.path.dirname(pf.files[root_idx].path) if pf.files else "/",
            }
        )
    else:
        for idx, ff in enumerate(pf.files):
            if ff.krate is not None:
                crates.append(
                    {
                        "ra_name": clean_crate_name(ff.krate),
                        "deps": list(ff.deps),
                        "edition": ff.edition or "2024",
                        "root_file_idx": idx,
                        "file_indices": [idx],
                        "root_dir": os.path.dirname(ff.path),
                    }
                )
            else:
                if not crates:
                    crates.append(
                        {
                            "ra_name": "ra_test_fixture",
                            "deps": [],
                            "edition": ff.edition or "2024",
                            "root_file_idx": idx,
                            "file_indices": [idx],
                            "root_dir": os.path.dirname(ff.path),
                        }
                    )
                else:
                    crates[-1]["file_indices"].append(idx)

    # Map ra_name -> unique package name in this workspace
    ra_to_pkg: dict[str, str] = {}
    for ci, cr in enumerate(crates):
        pkg = f"{prefix}_c{ci}"
        cr["pkg"] = pkg
        ra_to_pkg[cr["ra_name"]] = pkg
        ra_to_pkg[rust_lib_ident(cr["ra_name"])] = pkg

    member_dirs: list[str] = []
    file_paths: list[str] = [""] * len(pf.files)
    line_maps: list[LineMap] = [LineMap("")] * len(pf.files)

    for ci, cr in enumerate(crates):
        pkg = cr["pkg"]
        cdir = os.path.join(ws_root, pkg)
        src_dir = os.path.join(cdir, "src")
        os.makedirs(src_dir, exist_ok=True)
        member_dirs.append(pkg)

        root_dir = cr["root_dir"].rstrip("/")
        root_rel = None

        for fidx in cr["file_indices"]:
            ff = pf.files[fidx]
            p = ff.path
            if root_dir and p.startswith(root_dir + "/"):
                rel_p = p[len(root_dir) + 1 :]
            else:
                rel_p = p.lstrip("/")
            if not rel_p:
                rel_p = "lib.rs"
            # Avoid escaping src_dir
            rel_p = os.path.normpath(rel_p).lstrip("/")
            full_p = os.path.join(src_dir, rel_p)
            os.makedirs(os.path.dirname(full_p), exist_ok=True)
            with open(full_p, "w", encoding="utf-8") as fh:
                fh.write(ff.text)
            file_paths[fidx] = os.path.realpath(full_p)
            line_maps[fidx] = LineMap(ff.text)
            if fidx == cr["root_file_idx"]:
                root_rel = os.path.join("src", rel_p).replace(os.sep, "/")

        lib_name = rust_lib_ident(cr["ra_name"])
        # Cargo rejects `edition` values outside known Rust editions
        ed = cr["edition"] if cr["edition"] in ("2015", "2018", "2021", "2024") else "2024"
        toml_lines = [
            "[package]",
            f'name = "{pkg}"',
            'version = "0.1.0"',
            f'edition = "{ed}"',
            "",
            "[lib]",
            f'name = "{lib_name}"',
            f'path = "{root_rel or "src/lib.rs"}"',
            "",
        ]
        deps_lines = []
        seen_deps = set()
        for dep in cr["deps"]:
            if with_std and dep in ("core", "std", "alloc", "proc_macro"):
                continue
            dep_pkg = ra_to_pkg.get(dep) or ra_to_pkg.get(rust_lib_ident(dep))
            if dep_pkg and dep_pkg != pkg and dep not in seen_deps:
                seen_deps.add(dep)
                deps_lines.append(f'{dep} = {{ package = "{dep_pkg}", path = "../{dep_pkg}" }}')
        if deps_lines:
            toml_lines.append("[dependencies]")
            toml_lines.extend(deps_lines)
            toml_lines.append("")
        with open(os.path.join(cdir, "Cargo.toml"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(toml_lines))

    return member_dirs, file_paths, line_maps


# =============================================================================
# 6. Per-Feature Honest Graders (All 11 Capabilities)
# =============================================================================


def lsp_locations_to_file_spans(
    res: Any,
    path_to_fidx: dict[str, int],
    line_maps: list[LineMap],
    dedup: bool = True,
) -> list[tuple[int | None, str, int, int, int]]:
    """
    Convert LSP Location / Location[] / LocationLink[] into
    `[(file_idx_or_None, realpath, start_line, start_byte, end_byte)]`.
    """
    if not res:
        return []
    items = res if isinstance(res, list) else [res]
    seen = set()
    out = []
    for it in items:
        if not isinstance(it, dict):
            continue
        if "targetUri" in it:
            uri = it["targetUri"]
            rng = it.get("targetSelectionRange") or it.get("targetRange") or {}
        else:
            uri = it.get("uri")
            rng = it.get("range") or {}
        if not uri:
            continue
        rp = uri_to_realpath(uri)
        fidx = path_to_fidx.get(rp)
        st = rng.get("start") or {}
        en = rng.get("end") or {}
        sl, sc = int(st.get("line", 0)), int(st.get("character", 0))
        el, ec = int(en.get("line", sl)), int(en.get("character", sc))
        if fidx is not None:
            lm = line_maps[fidx]
            sb = lm.utf16_to_byte(sl, sc)
            eb = lm.utf16_to_byte(el, ec)
        else:
            sb, eb = 0, 0
        key = (fidx, rp, sl, sb, eb)
        if not dedup or key not in seen:
            seen.add(key)
            out.append(key)
    return out


def spans_match_strict(
    exp_fidx: int,
    exp_sb: int,
    exp_eb: int,
    act_fidx: int | None,
    act_sl: int,
    act_sb: int,
    act_eb: int,
    line_maps: list[LineMap],
    line_level_ok: bool = False,
) -> bool:
    if act_fidx != exp_fidx:
        return False
    exp_sl, _ = line_maps[exp_fidx].byte_to_utf16(exp_sb)
    if act_sl != exp_sl:
        return False
    if line_level_ok:
        return True
    # Exact or overlapping token range on the same line, rejecting huge whole-line/item spans
    exp_len = max(1, exp_eb - exp_sb)
    act_len = max(0, act_eb - act_sb)
    if act_sb == exp_sb and act_eb == exp_eb:
        return True
    if max(act_sb, exp_sb) < min(act_eb, exp_eb) and act_len <= max(exp_len * 3 + 24, 80):
        return True
    if act_len == 0 and exp_sb <= act_sb <= exp_eb:
        return True
    return False


def match_target_sets(
    expected_spans: list[tuple[int, int, int]],
    actual_spans: list[tuple[int | None, str, int, int, int]],
    line_maps: list[LineMap],
    line_level_ok: bool = False,
) -> tuple[bool, str, str]:
    """Strict 1-to-1 matching between expected and actual target spans."""
    if not expected_spans and not actual_spans:
        return True, "ok", ""
    if not expected_spans and actual_spans:
        return False, "unexpected_target", f"expected 0 targets, got {len(actual_spans)}"
    if expected_spans and not actual_spans:
        return False, "empty_result", f"expected {len(expected_spans)} target(s), got 0"

    used_act = set()
    matched = 0
    for ef, esb, eeb in expected_spans:
        found = None
        for ai, (af, _rp, asl, asb, aeb) in enumerate(actual_spans):
            if ai in used_act:
                continue
            if spans_match_strict(ef, esb, eeb, af, asl, asb, aeb, line_maps, line_level_ok=line_level_ok):
                found = ai
                break
        if found is not None:
            used_act.add(found)
            matched += 1
    if matched == len(expected_spans) and len(actual_spans) == len(expected_spans):
        return True, "ok", ""
    if matched == 0:
        return False, "wrong_target", f"expected {len(expected_spans)} target(s), got {len(actual_spans)} non-matching"
    if matched < len(expected_spans):
        return False, "missing_target", f"matched {matched}/{len(expected_spans)} expected targets (got {len(actual_spans)})"
    return False, "extra_target", f"matched all {matched} expected but got {len(actual_spans) - matched} extra target(s)"


def normalize_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def normalize_type_compact(s: str) -> str:
    s = re.sub(r"\s+", "", s)
    # Strip module paths before Capitalized type names (e.g. core::option::Option -> Option)
    s = re.sub(r"\b(?:[a-z_][a-z0-9_]*::)+([A-Z][A-Za-z0-9_]*)", r"\1", s)
    return s


RUST_PRIMITIVE_TYPES = {
    "bool", "char", "str", "i8", "i16", "i32", "i64", "i128", "isize",
    "u8", "u16", "u32", "u64", "u128", "usize", "f16", "f32", "f64", "f128",
}


def extract_fenced_blocks(md: str) -> list[tuple[str, str]]:
    """Return `[(lang, body)]` for all fenced code blocks in markdown."""
    blocks: list[tuple[str, str]] = []
    for m in re.finditer(r"```([A-Za-z0-9_-]*)\n(.*?)```", md, re.S):
        blocks.append((m.group(1).strip().lower(), m.group(2).strip()))
    return blocks


def extract_code_blocks(md: str) -> list[str]:
    return [body for lang, body in extract_fenced_blocks(md) if lang in ("", "rust")]


def is_module_path_block(blk: str) -> bool:
    """True if a single-line fenced block is a crate/module path header (e.g. `ra_test_fixture`, `dep`, `main::foo`)."""
    if "\n" in blk or not blk:
        return False
    if any(
        blk.startswith(kw)
        for kw in (
            "fn ", "pub ", "struct ", "enum ", "trait ", "const ", "static ", "type ",
            "mod ", "union ", "let ", "impl ", "macro ", "macro_rules!", "async ",
            "unsafe ", "extern ", "crate ", "self ", "mut ",
        )
    ):
        return False
    return bool(re.match(r"^[A-Za-z_][A-Za-z0-9_:-]*(?:::[A-Za-z0-9_<>:-]+)*$", blk))


def parse_ra_hover_expect(exp: str) -> dict[str, Any]:
    """Parse RA hover expect string into hovered token, primary rust sig/type, text blocks, and plain doc lines."""
    lines = exp.splitlines()
    hovered_tok = ""
    if lines and lines[0].startswith("*") and lines[0].endswith("*") and len(lines[0]) >= 2:
        hovered_tok = lines[0][1:-1]
        body = "\n".join(lines[1:]).strip()
    else:
        body = exp.strip()

    # Split on horizontal rule `---`
    parts = re.split(r"\n---\n", body, maxsplit=1)
    top = parts[0]
    bottom = parts[1].strip() if len(parts) > 1 else ""

    fenced = extract_fenced_blocks(top)
    rust_blocks = [b for lang, b in fenced if lang in ("", "rust")]
    text_blocks = [b for lang, b in fenced if lang == "text"]

    primary_sig = ""
    if len(rust_blocks) >= 2 and is_module_path_block(rust_blocks[0]):
        primary_sig = rust_blocks[1]
    elif rust_blocks:
        primary_sig = rust_blocks[0]

    # Extract actual user doc lines (ignore RA memory layout, captures, literal value notes)
    doc_lines: list[str] = []
    in_code = False
    in_captures = False
    for ln in bottom.splitlines():
        s = ln.strip()
        if s.startswith("```"):
            in_code = not in_code
            continue
        if in_code or not s:
            continue
        if s.startswith("## Captures") or s.startswith("## "):
            in_captures = True
            continue
        if in_captures:
            continue
        if s == "---" or s.startswith("---"):
            continue
        if re.match(r"^(size\s*=|align\s*=|offset\s*=|padding\s*=|niches\s*=|value of literal:|//|Implements|no Drop|has Drop|Drop\b|Notable traits)", s):
            continue
        # Strip markdown links `[text](url)` -> `text`
        plain = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
        plain = plain.replace("`", "").strip()
        if plain and len(plain) >= 3:
            doc_lines.append(plain)

    return {
        "hovered": hovered_tok,
        "primary_sig": primary_sig,
        "text_blocks": text_blocks,
        "doc_lines": doc_lines,
        "raw_body": body,
    }


def grade_hover(exp_text: str, actual_res: Any, fixture_has_docs: bool) -> tuple[bool, str, str]:
    if not actual_res:
        return False, "empty_result", "expected hover, got null"
    act_md = extract_hover_text(actual_res)
    if not act_md.strip():
        return False, "empty_result", "expected hover markdown, got empty"

    parsed = parse_ra_hover_expect(exp_text)
    exp_sig = parsed["primary_sig"]
    text_blocks: list[str] = parsed["text_blocks"]
    # Only extract signature code blocks from BEFORE the doc separator `---`
    act_top = re.split(r"\n---\n", act_md, maxsplit=1)[0]
    act_blocks = extract_code_blocks(act_top)
    act_sig = "\n".join(act_blocks) if act_blocks else act_top

    if "{unknown}" in act_sig and "{unknown}" not in exp_sig:
        return False, "unknown_type", f"hover contains {{unknown}} (expected: {exp_sig[:80]!r})"

    # Never auto-pass when expected hover has non-empty content but we extracted nothing to verify
    if not exp_sig and not text_blocks and not parsed["doc_lines"]:
        raw_body = normalize_ws(parsed["raw_body"])
        if raw_body and normalize_type_compact(raw_body) not in normalize_type_compact(act_md):
            return False, "hover_mismatch", f"expected {raw_body[:80]!r}, got {normalize_ws(act_md)[:80]!r}"

    # Verify any ```text blocks (coercion, try-expr, deref-expr range hovers)
    if text_blocks:
        act_md_c = normalize_type_compact(act_md)
        for tb in text_blocks:
            for ln in tb.splitlines():
                ln_s = ln.strip()
                if not ln_s:
                    continue
                if ":" in ln_s:
                    lbl, val = ln_s.split(":", 1)
                    lbl_c = normalize_type_compact(lbl)
                    val_c = normalize_type_compact(val)
                    if lbl_c not in act_md_c or val_c not in act_md_c:
                        return False, "range_hover_mismatch", f"expected {ln_s!r}, got {normalize_ws(act_md)[:100]!r}"
                else:
                    if normalize_type_compact(ln_s) not in act_md_c:
                        return False, "range_hover_mismatch", f"expected {ln_s!r}, got {normalize_ws(act_md)[:100]!r}"

    if exp_sig:
        # Stop before a multi-line `where` clause so predicate lines do not bleed onto return types
        exp_lines: list[str] = []
        for raw_l in exp_sig.splitlines():
            nl = normalize_ws(raw_l)
            if not nl:
                continue
            if nl == "where" or nl.startswith("where "):
                break
            exp_lines.append(nl)
        # Drop `impl ...` container prefix line if multiple lines (rsym puts impl header in container markdown!)
        core_exp_lines = [l for l in exp_lines if not (len(exp_lines) > 1 and l.startswith("impl "))]
        core_exp = normalize_ws(" ".join(core_exp_lines)) if core_exp_lines else normalize_ws(exp_sig)
        act_full_norm = normalize_ws(act_md)
        act_sig_norm = normalize_ws(act_sig)

        # Case 1: local binding `let [mut] x: T`
        m_let = re.match(r"^let\s+(?:mut\s+)?(\S+?):\s*(.+)$", core_exp)
        if m_let:
            exp_ty = m_let.group(2).strip()
            exp_ty_c = normalize_type_compact(exp_ty)
            act_sig_c = normalize_type_compact(act_sig_norm)
            if exp_ty_c not in act_sig_c:
                return False, "type_mismatch", f"expected type {exp_ty!r}, got {act_sig_norm[:100]!r}"
        # Case 2: field / param `name: T` (not a fn/struct/etc.)
        elif re.match(r"^(?:pub(?:\([^)]*\))?\s+)?([A-Za-z_0-9]+):\s*(.+)$", core_exp) and not re.match(
            r"^(?:pub(?:\([^)]*\))?\s+)?(?:fn|struct|enum|trait|const|static|type|mod|union|macro|async|unsafe|extern)\b",
            core_exp,
        ):
            m_fld = re.match(r"^(?:pub(?:\([^)]*\))?\s+)?([A-Za-z_0-9]+):\s*(.+)$", core_exp)
            fname, fty = m_fld.group(1), m_fld.group(2).strip()
            if fname not in act_sig_norm or normalize_type_compact(fty) not in normalize_type_compact(act_sig_norm):
                return False, "signature_mismatch", f"expected field {fname}: {fty}, got {act_sig_norm[:100]!r}"
        # Case 3: item declaration (`fn`, `struct`, `enum`, `trait`, `const`, `static`, `type`, `mod`, `union`, `macro`)
        elif re.match(
            r"^(?:pub(?:\([^)]*\))?\s+)?(?:default\s+)?(?:const\s+)?(?:async\s+)?(?:unsafe\s+)?(?:extern(?:\s+\"[^\"]+\")?\s+)?"
            r"(fn|struct|enum|trait|const|static|type|mod|union|macro_rules!|macro)\s+([A-Za-z_#][A-Za-z0-9_#]*)",
            core_exp,
        ):
            m_it = re.match(
                r"^(?:pub(?:\([^)]*\))?\s+)?(?:default\s+)?(?:const\s+)?(?:async\s+)?(?:unsafe\s+)?(?:extern(?:\s+\"[^\"]+\")?\s+)?"
                r"(fn|struct|enum|trait|const|static|type|mod|union|macro_rules!|macro)\s+([A-Za-z_#][A-Za-z0-9_#]*)(.*)$",
                core_exp,
            )
            ikind, iname, irest = m_it.group(1), m_it.group(2), m_it.group(3)
            if iname not in act_sig_norm:
                return False, "wrong_symbol", f"expected {ikind} {iname}, got {act_sig_norm[:100]!r}"
            # Verify item kind keyword matches (e.g. fn vs struct)
            if ikind not in act_sig_norm and not (ikind == "macro" and "macro" in act_sig_norm):
                return False, "wrong_kind", f"expected kind {ikind!r} for {iname!r}, got {act_sig_norm[:100]!r}"
            # If struct/union hover elides private fields (`/* … */` or `/* private`), ensure actual does NOT leak them
            if ikind in ("struct", "union") and ("/* … */" in exp_sig or "/* private" in exp_sig):
                if "/* … */" not in act_sig and "/* private" not in act_sig and ".." not in act_sig:
                    return False, "private_field_leak", f"expected private fields elided, got {act_sig_norm[:120]!r}"
            # If type alias has `= RHS`, verify RHS type appears in act_sig
            if ikind == "type" and "=" in irest:
                rhs = irest.split("=", 1)[1].strip().rstrip(";")
                if rhs and normalize_type_compact(rhs) not in normalize_type_compact(act_sig_norm):
                    return False, "type_mismatch", f"expected type alias RHS {rhs!r}, got {act_sig_norm[:100]!r}"
            # If fn has return type `-> R`, verify return type appears in act_sig
            if ikind == "fn" and "->" in irest:
                ret_ty = irest.split("->", 1)[1].split("where", 1)[0].strip().rstrip("{; ")
                if ret_ty and normalize_type_compact(ret_ty) not in normalize_type_compact(act_sig_norm):
                    return False, "return_type_mismatch", f"expected return {ret_ty!r}, got {act_sig_norm[:100]!r}"
            # If const/static has `: T`, verify type appears
            if ikind in ("const", "static") and ":" in irest:
                ty_part = irest.split(":", 1)[1].split("=", 1)[0].strip().rstrip(";")
                if ty_part and normalize_type_compact(ty_part) not in normalize_type_compact(act_sig_norm):
                    return False, "type_mismatch", f"expected {ikind} type {ty_part!r}, got {act_sig_norm[:100]!r}"
        else:
            # Bare type or expression hover (e.g. `i32`, `char`, `impl Fn(i32) -> i32`, `Enum::Variant`)
            exp_c = normalize_type_compact(core_exp.rstrip(";"))
            act_c = normalize_type_compact(act_full_norm)
            if exp_c and exp_c not in act_c:
                return False, "type_mismatch", f"expected {core_exp[:80]!r}, got {act_sig_norm[:100]!r}"

    # If the fixture had doc comments and RA rendered doc lines, require doc content in hover
    if fixture_has_docs and parsed["doc_lines"]:
        act_plain = normalize_ws(re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", act_md).replace("`", ""))
        # Require at least the first meaningful doc line from the fixture
        first_doc = parsed["doc_lines"][0]
        # Skip rustc/std-book prose not in the fixture if fixture didn't contain it
        if first_doc not in act_plain:
            return False, "missing_docs", f"expected doc {first_doc[:60]!r} in hover"

    return True, "ok", ""


def grade_inlay_hints(
    sc: SubCheck,
    actual_by_file: dict[int, Any],
    line_maps: list[LineMap],
) -> tuple[bool, str, str]:
    mode = sc.extra.get("mode", "all")

    # Filter actual hints across all queried files to match the RA test helper's enabled kinds
    act_hints: list[tuple[int, int, str, int]] = []  # (fidx, byte_off, clean_label, kind)
    for fidx, actual_res in sorted(actual_by_file.items()):
        raw_hints = actual_res if isinstance(actual_res, list) else []
        lm = line_maps[fidx]
        for h in raw_hints:
            if not isinstance(h, dict):
                continue
            kind = h.get("kind")  # 1 = Type, 2 = Parameter
            if mode in ("type", "chaining") and kind != 1:
                continue
            if mode == "param" and kind != 2:
                continue
            pos = h.get("position") or {}
            boff = lm.utf16_to_byte(int(pos.get("line", 0)), int(pos.get("character", 0)))
            lbl = h.get("label", "")
            if isinstance(lbl, list):
                lbl = "".join(p.get("value", "") for p in lbl if isinstance(p, dict))
            lbl = str(lbl).strip()
            # For `chaining_hints: true, type_hints: false` fixtures, ignore binding / closure-param
            # type hints (prefixed with `:`, or right before `=`) since LSP does not expose separate
            # type vs chaining hint toggles.
            if mode == "chaining":
                if lbl.startswith(":"):
                    continue
                tail = lm.text.encode("utf-8")[boff : boff + 16].decode("utf-8", errors="ignore")
                if re.match(r"^\s*=", tail):
                    continue
            if kind == 1 and lbl.startswith(":"):
                lbl = lbl[1:].strip()
            elif kind == 2 and lbl.endswith(":"):
                lbl = lbl[:-1].strip()
            act_hints.append((fidx, boff, lbl, int(kind or 0)))

    exp_anns = [(fidx, sb, eb, content.strip()) for fidx, sb, eb, content in sc.fixture.annotations]
    # Match narrowest / earliest-ending expected spans first so nested chaining expressions
    # (e.g. `a.b()` inside `a.b().c()`) cannot have their inner hint stolen by the outer span.
    exp_anns.sort(key=lambda x: (x[0], x[2], x[2] - x[1]))

    if not exp_anns and not act_hints:
        return True, "ok", ""
    if not exp_anns and act_hints:
        return False, "spurious_hint", f"expected 0 hints, got {len(act_hints)} ({act_hints[:3]})"
    if exp_anns and not act_hints:
        return False, "missing_hint", f"expected {len(exp_anns)} hint(s), got 0"

    used = set()
    matched = 0
    for efidx, esb, eeb, elbl in exp_anns:
        elbl_clean = elbl.lstrip(":").rstrip(":").strip()
        elbl_c = normalize_type_compact(elbl_clean)
        lm = line_maps[efidx]
        exp_sl, _ = lm.byte_to_utf16(esb)
        exp_el, _ = lm.byte_to_utf16(eeb)
        found = None
        for ai, (afidx, aboff, albl, _ak) in enumerate(act_hints):
            if ai in used or afidx != efidx:
                continue
            al, _ = lm.byte_to_utf16(aboff)
            # Position must fall within [esb, eeb] (or same line within 2 bytes for `;`/`,` adjacency)
            pos_ok = (esb <= aboff <= eeb) or (exp_sl <= al <= exp_el and abs(aboff - eeb) <= 2)
            if pos_ok and normalize_type_compact(albl) == elbl_c:
                found = ai
                break
        if found is not None:
            used.add(found)
            matched += 1

    if matched == len(exp_anns) and len(act_hints) == len(exp_anns):
        return True, "ok", ""
    if matched == 0:
        return False, "hint_mismatch", f"0/{len(exp_anns)} hints matched (actual={[(f, b, l) for f, b, l, _ in act_hints[:4]]})"
    if matched < len(exp_anns):
        return False, "missing_hint", f"matched {matched}/{len(exp_anns)} hints (actual count={len(act_hints)})"
    return False, "spurious_hint", f"matched all {matched} but got {len(act_hints) - matched} extra hint(s)"


def parse_sig_help_expect(exp: str) -> dict[str, Any] | None:
    if not exp.strip():
        return None
    if "\n------\n" in exp:
        _doc, _, rest = exp.partition("\n------\n")
    else:
        rest = exp
    lines = rest.splitlines()
    if not lines:
        return None
    sig_line = lines[0].strip()
    marker_line = lines[1] if len(lines) > 1 else ""
    runs = list(re.finditer(r"(\^+|-+)", marker_line))
    param_count = len(runs)
    active_param = None
    for idx, rm in enumerate(runs):
        if rm.group(0).startswith("^"):
            active_param = idx
            break
    return {"signature": sig_line, "param_count": param_count, "active_param": active_param}


def grade_signature_help(exp_text: str, actual_res: Any) -> tuple[bool, str, str]:
    exp = parse_sig_help_expect(exp_text)
    if exp is None:
        if not actual_res or not (actual_res.get("signatures") or []):
            return True, "ok", ""
        return False, "unexpected_sig_help", f"expected null, got {actual_res.get('signatures', [{}])[0].get('label')!r}"

    if not actual_res or not (actual_res.get("signatures") or []):
        return False, "empty_result", f"expected signature {exp['signature']!r}, got null"

    sig0 = actual_res["signatures"][0]
    act_label = sig0.get("label", "")
    act_params = sig0.get("parameters") or []
    act_active = sig0.get("activeParameter")
    if act_active is None:
        act_active = actual_res.get("activeParameter")

    # 1. Verify active parameter index strictly
    if exp["active_param"] is not None and act_active != exp["active_param"]:
        return False, "wrong_active_param", f"expected activeParameter={exp['active_param']}, got {act_active} (label={act_label!r})"

    # 2. Verify parameter count strictly
    if len(act_params) != exp["param_count"]:
        return False, "param_count_mismatch", f"expected {exp['param_count']} params, got {len(act_params)} (label={act_label!r})"

    # 3. Verify callable name / signature core matches
    exp_sig = exp["signature"]
    # Extract callable name (e.g. `fn foo<...>(...)` -> `foo`, `struct Bar(...)` -> `Bar`, `|...|` -> closure)
    m_fn = re.match(r"^(?:pub(?:\([^)]*\))?\s+)?(?:const\s+)?(?:async\s+)?(?:unsafe\s+)?(?:fn|struct|enum|trait|type)\s+([A-Za-z_][A-Za-z0-9_:]*)", exp_sig)
    if m_fn:
        cname = m_fn.group(1).split("::")[-1]
        if cname not in act_label:
            return False, "wrong_signature", f"expected callable {cname!r}, got {act_label!r}"

    # Verify parameter list content inside `(...)` or `<...>` (normalized)
    if "(" in exp_sig and ")" in exp_sig and "(" in act_label and ")" in act_label:
        exp_p = exp_sig[exp_sig.find("(") + 1 : exp_sig.rfind(")")]
        act_p = act_label[act_label.find("(") + 1 : act_label.rfind(")")]
        # Compare parameter types/names compactly (strip lifetimes & module paths)
        ep_c = re.sub(r"'[a-zA-Z_][a-zA-Z0-9_]*\s*", "", normalize_type_compact(exp_p))
        ap_c = re.sub(r"'[a-zA-Z_][a-zA-Z0-9_]*\s*", "", normalize_type_compact(act_p))
        # Allow `self` / `&self` matching; verify parameter types match
        if ep_c != ap_c:
            # Also check if generic param wasn't instantiated (e.g. `x: T` vs `x: i32`) -> real failure!
            return False, "signature_mismatch", f"expected params ({exp_p}), got ({act_p})"

    return True, "ok", ""


def grade_call_hierarchy(
    exp: dict[str, Any],
    prep_res: Any,
    inc_res: Any,
    out_res: Any,
    path_to_fidx: dict[str, int],
    line_maps: list[LineMap],
) -> tuple[bool, str, str]:
    exp_nav = exp["nav"]
    if not prep_res or not isinstance(prep_res, list):
        return False, "prepare_empty", f"prepareCallHierarchy returned empty (expected {exp_nav['name'] if exp_nav else '?'})"
    item0 = prep_res[0]
    if exp_nav:
        if item0.get("name") != exp_nav["name"]:
            return False, "prepare_wrong_name", f"expected {exp_nav['name']!r}, got {item0.get('name')!r}"
        rp = uri_to_realpath(item0.get("uri", ""))
        if path_to_fidx.get(rp) != exp_nav["file_id"]:
            return False, "prepare_wrong_file", f"wrong file for prepareCallHierarchy"

    def check_direction(direction: str, exp_items: list[dict[str, Any]], act_raw: Any) -> tuple[bool, str, str]:
        act_list = act_raw if isinstance(act_raw, list) else []
        key_item = "from" if direction == "incoming" else "to"
        if len(act_list) != len(exp_items):
            return False, f"{direction}_count_mismatch", f"expected {len(exp_items)} {direction}, got {len(act_list)}"
        used = set()
        for ei in exp_items:
            efid = ei["file_id"]
            efoc_s, efoc_e = ei["focus"]
            found = None
            for ai, ac in enumerate(act_list):
                if ai in used:
                    continue
                target = ac.get(key_item) or {}
                if target.get("name") != ei["name"]:
                    continue
                arp = uri_to_realpath(target.get("uri", ""))
                afid = path_to_fidx.get(arp)
                if afid != efid:
                    continue
                sel = target.get("selectionRange") or target.get("range") or {}
                st = sel.get("start") or {}
                en = sel.get("end") or {}
                asb = line_maps[afid].utf16_to_byte(int(st.get("line", 0)), int(st.get("character", 0)))
                aeb = line_maps[afid].utf16_to_byte(int(en.get("line", 0)), int(en.get("character", 0)))
                if not spans_match_strict(efid, efoc_s, efoc_e, afid, int(st.get("line", 0)), asb, aeb, line_maps, line_level_ok=True):
                    continue
                # Also verify call-site count in `fromRanges`
                act_ranges = ac.get("fromRanges") or []
                if len(act_ranges) != len(ei["sites"]):
                    continue
                found = ai
                break
            if found is None:
                return False, f"{direction}_mismatch", f"missing expected {direction} call {ei['name']!r}"
            used.add(found)
        return True, "ok", ""

    ok_i, r_i, d_i = check_direction("incoming", exp["incoming"], inc_res)
    if not ok_i:
        return False, r_i, d_i
    ok_o, r_o, d_o = check_direction("outgoing", exp["outgoing"], out_res)
    if not ok_o:
        return False, r_o, d_o
    return True, "ok", ""


def grade_folding_ranges(
    expected: list[tuple[int, int, str | None]],
    actual_res: Any,
    lm: LineMap,
) -> tuple[bool, str, str]:
    raw = actual_res if isinstance(actual_res, list) else []
    act: list[tuple[int, int, str | None]] = []
    for f in raw:
        if not isinstance(f, dict):
            continue
        sl = int(f.get("startLine", 0))
        sc = int(f.get("startCharacter", 0))
        el = int(f.get("endLine", sl))
        ec = f.get("endCharacter")
        sb = lm.utf16_to_byte(sl, sc)
        if ec is None:
            # end of endLine
            eb = lm.line_starts[el] + len(lm.lines[el].rstrip("\r\n").encode("utf-8")) if el < len(lm.lines) else lm.total_bytes
        else:
            eb = lm.utf16_to_byte(el, int(ec))
        act.append((sb, eb, f.get("kind")))
    act.sort(key=lambda x: (x[0], x[1]))
    exp_sorted = sorted(expected, key=lambda x: (x[0], x[1]))

    if len(act) != len(exp_sorted):
        return False, "fold_count_mismatch", f"expected {len(exp_sorted)} folds, got {len(act)}"
    lsp_kinds = {"comment", "imports", "region"}
    for (esb, eeb, ekind), (asb, aeb, akind) in zip(exp_sorted, act):
        if esb != asb or eeb != aeb:
            return False, "fold_range_mismatch", f"expected {esb}..{eeb}, got {asb}..{aeb}"
        if ekind in lsp_kinds and akind != ekind:
            return False, "fold_kind_mismatch", f"expected kind={ekind!r}, got {akind!r}"
    return True, "ok", ""


def grade_extend_selection(
    expected_afters: list[str],
    actual_res: Any,
    src_text: str,
    lm: LineMap,
) -> tuple[bool, str, str]:
    if not actual_res or not isinstance(actual_res, list) or not isinstance(actual_res[0], dict):
        return False, "empty_result", "selectionRange returned empty"
    src_bytes = src_text.encode("utf-8")
    chain: list[str] = []
    cur = actual_res[0]
    first = True
    while isinstance(cur, dict):
        rng = cur.get("range") or {}
        st = rng.get("start") or {}
        en = rng.get("end") or {}
        sb = lm.utf16_to_byte(int(st.get("line", 0)), int(st.get("character", 0)))
        eb = lm.utf16_to_byte(int(en.get("line", 0)), int(en.get("character", 0)))
        # Skip initial empty cursor range `(pos..pos)` emitted by both RA and rsym LSP
        if first and sb == eb:
            first = False
            cur = cur.get("parent")
            continue
        first = False
        chain.append(src_bytes[sb:eb].decode("utf-8", errors="replace"))
        cur = cur.get("parent")

    if len(chain) < len(expected_afters):
        return False, "short_chain", f"expected {len(expected_afters)} steps, got {len(chain)}: {chain[:4]!r}"
    for i, exp_s in enumerate(expected_afters):
        if chain[i] != exp_s:
            return False, "selection_mismatch", f"step {i}: expected {exp_s!r}, got {chain[i]!r}"
    return True, "ok", ""


def canonical_comp_name(label: str) -> str:
    """Extract canonical symbol/keyword/snippet name from RA or LSP completion label."""
    s = label.strip()
    # Strip trailing RA / rsym display decorators: `(…)`, `()`, `!(…)`, `::`, `{…}`, ` = ...`, ` (use ...)`
    s = re.sub(r"\s+\(use\s+[^)]+\)$", "", s)
    s = re.sub(r"\s+\(as\s+[^)]+\)$", "", s)
    for suf in ("(…)", "()", "!(…)", "!()", "!{}", "![]", "{…}", "::", "!", "?"):
        if s.endswith(suf) and len(s) > len(suf):
            s = s[: -len(suf)]
            break
    # Handle `fn foo` or `r#foo`
    if s.startswith("r#"):
        s = s[2:]
    return s.strip()


def apply_lsp_edits_to_text(text: str, edits: list[dict[str, Any]]) -> str:
    lm = LineMap(text)
    byte_edits = []
    for e in edits:
        rng = e.get("range") or e.get("replace") or e.get("insert") or {}
        st = rng.get("start") or {}
        en = rng.get("end") or {}
        sb = lm.utf16_to_byte(int(st.get("line", 0)), int(st.get("character", 0)))
        eb = lm.utf16_to_byte(int(en.get("line", 0)), int(en.get("character", 0)))
        byte_edits.append((sb, eb, str(e.get("newText", ""))))
    # Apply from end to start
    byte_edits.sort(key=lambda x: (x[0], x[1]), reverse=True)
    b = text.encode("utf-8")
    for sb, eb, nt in byte_edits:
        b = b[:sb] + nt.encode("utf-8") + b[eb:]
    return b.decode("utf-8", errors="replace")


def strip_snippet_markers(s: str) -> str:
    """Normalize LSP snippet placeholders `${1:foo}` -> `foo`, `$0`/`$1` -> ``."""
    s = re.sub(r"\$\{\d+:([^}]*)\}", r"\1", s)
    s = re.sub(r"\$\d+", "", s)
    return s


def grade_completion_list(
    sc: SubCheck,
    actual_res: Any,
) -> tuple[bool, str, str]:
    exp_items: list[tuple[str, str, str]] = sc.expected["items"]
    no_kw: bool = sc.expected["no_kw"]
    raw_items = actual_res.get("items", []) if isinstance(actual_res, dict) else (actual_res if isinstance(actual_res, list) else [])

    # Upstream `crates/ide-completion/src/tests/flyimport.rs::check` exclusively invokes
    # `import_on_the_fly_*` (never normal in-scope / keyword / postfix / inherent completions).
    # Filter the full LSP completion response to flyimport candidates when grading `flyimport`
    # list tests so normal in-scope items do not cause false negatives.
    if sc.expected.get("submod") == "flyimport":
        def _is_flyimport_item(it: Any) -> bool:
            if not isinstance(it, dict):
                return False
            data = it.get("data")
            if isinstance(data, dict) and data.get("needsImport") is True:
                return True
            if it.get("additionalTextEdits"):
                return True
            ld = it.get("labelDetails")
            if isinstance(ld, dict):
                ld_det = str(ld.get("detail") or "")
                if "(use " in ld_det or ld_det.strip().startswith(("use ", "alias ")):
                    return True
            det = str(it.get("detail") or "")
            if "(use " in det:
                return True
            return False

        raw_items = [it for it in raw_items if _is_flyimport_item(it)]

    # Partition actual items by LSP CompletionItemKind
    # 14 = Keyword, 15 = Snippet
    act_all_names: set[str] = set()
    act_non_kw_names: set[str] = set()
    for it in raw_items:
        if not isinstance(it, dict):
            continue
        lbl = str(it.get("label", ""))
        filt = str(it.get("filterText") or "")
        kind = it.get("kind")
        c_lbl = canonical_comp_name(lbl)
        act_all_names.add(c_lbl)
        if filt:
            act_all_names.add(canonical_comp_name(filt))
        if kind != 14:  # not keyword
            act_non_kw_names.add(c_lbl)
            if filt:
                act_non_kw_names.add(canonical_comp_name(filt))

    # Separate expected semantic/symbol/postfix items from generic keywords/builtins
    exp_sem_names: list[str] = []
    exp_kw_names: list[str] = []
    for tag, lbl, _full in exp_items:
        cname = canonical_comp_name(lbl)
        if tag in ("kw", "bt"):
            exp_kw_names.append(cname)
        else:
            exp_sem_names.append(cname)

    # Case A: negative test expecting empty completion list
    if not exp_items:
        if no_kw:
            # Dot / private-filtering test expecting NO non-keyword, non-postfix-snippet symbols
            act_sym = {
                canonical_comp_name(str(it.get("label", "")))
                for it in raw_items
                if isinstance(it, dict) and it.get("kind") not in (14, 15)
            }
            if act_sym:
                return False, "unexpected_completions", f"expected empty, got {sorted(act_sym)[:6]}"
            return True, "ok", ""
        else:
            if raw_items:
                return False, "unexpected_completions", f"expected empty, got {len(raw_items)} items ({sorted(act_all_names)[:5]})"
            return True, "ok", ""

    # Case B: positive test — EVERY expected semantic/symbol/snippet item MUST be present!
    missing = [n for n in exp_sem_names if n not in act_all_names]
    if missing:
        return False, "missing_completions", f"missing {missing[:6]} (got {sorted(act_all_names)[:8]})"

    # If the test ONLY expects keywords/builtins (no semantic items), require those keywords!
    if not exp_sem_names and exp_kw_names:
        missing_kw = [n for n in exp_kw_names if n not in act_all_names]
        if missing_kw:
            return False, "missing_keywords", f"missing keywords {missing_kw[:6]}"

    # Anti-leakage check on ALL non-minicore completion list tests:
    # ensure NO private, `#[doc(hidden)]`, or wrong-kind symbol leaks into completions!
    # Note: RA's unit-test renderer strips primitive builtin types except `u32`, so when
    # expected items include any `bt` builtin type, standard Rust primitive types are allowed.
    if not sc.fixture.minicore_flags:
        allowed = set(exp_sem_names) | set(exp_kw_names)
        if any(tag == "bt" for tag, _lbl, _full in exp_items):
            allowed |= RUST_PRIMITIVE_TYPES
        leaked = sorted(
            {
                canonical_comp_name(str(it.get("label", "")))
                for it in raw_items
                if isinstance(it, dict)
                and it.get("kind") not in (14, 15)
                and canonical_comp_name(str(it.get("label", ""))) not in allowed
                and (
                    not it.get("filterText")
                    or canonical_comp_name(str(it.get("filterText"))) not in allowed
                )
            }
        )
        if leaked:
            return False, "leaked_completions", f"unexpected extra items {leaked[:6]} (expected only {sorted(exp_sem_names)[:6]})"

    return True, "ok", ""


def grade_completion_edit(
    sc: SubCheck,
    actual_res: Any,
    lsp: GenericLspClient,
    cur_text: str,
    cursor_byte: int,
) -> tuple[bool, str, str]:
    what: str = sc.expected["what"]
    exp_after: str = sc.expected["after"]
    raw_items = actual_res.get("items", []) if isinstance(actual_res, dict) else (actual_res if isinstance(actual_res, list) else [])

    c_what = canonical_comp_name(what)
    matched_item = None
    for it in raw_items:
        if not isinstance(it, dict):
            continue
        lbl = str(it.get("label", ""))
        filt = str(it.get("filterText") or "")
        if lbl == what or filt == what or canonical_comp_name(lbl) == c_what or (filt and canonical_comp_name(filt) == c_what):
            matched_item = it
            break

    if matched_item is None:
        labels = [str(it.get("label", "")) for it in raw_items[:8] if isinstance(it, dict)]
        return False, "missing_edit_item", f"item {what!r} not found in completions {labels}"

    # Resolve lazy auto-import / additionalTextEdits if `data` is present
    if matched_item.get("data") is not None:
        try:
            res_msg, _ = lsp.request("completionItem/resolve", matched_item, timeout=10.0)
            if isinstance(res_msg.get("result"), dict):
                matched_item = res_msg["result"]
        except Exception:
            pass

    edits: list[dict[str, Any]] = []
    if isinstance(matched_item.get("textEdit"), dict):
        edits.append(matched_item["textEdit"])
    else:
        # Synthesize edit replacing identifier prefix up to cursor
        insert_txt = str(matched_item.get("insertText") or matched_item.get("label") or "")
        b = cur_text.encode("utf-8")
        st = cursor_byte
        while st > 0 and (chr(b[st - 1]).isalnum() or b[st - 1] == ord("_")):
            st -= 1
        lm = LineMap(cur_text)
        sl, sc_col = lm.byte_to_utf16(st)
        el, ec_col = lm.byte_to_utf16(cursor_byte)
        edits.append(
            {
                "range": {"start": {"line": sl, "character": sc_col}, "end": {"line": el, "character": ec_col}},
                "newText": insert_txt,
            }
        )
    if isinstance(matched_item.get("additionalTextEdits"), list):
        edits.extend(matched_item["additionalTextEdits"])

    actual_after = apply_lsp_edits_to_text(cur_text, edits)
    norm_exp = normalize_ws(strip_snippet_markers(exp_after.replace("$0", "")))
    norm_act = normalize_ws(strip_snippet_markers(actual_after))
    if norm_act == norm_exp:
        return True, "ok", ""
    return False, "edit_mismatch", f"expected {norm_exp[:90]!r}, got {norm_act[:90]!r}"


# =============================================================================
# 7. LSP Query Execution for a Single Materialized SubCheck
# =============================================================================


def execute_subcheck_on_lsp(
    lsp: GenericLspClient,
    msc: MaterializedSubCheck,
) -> tuple[bool, str, str]:
    sc = msc.subcheck
    pf = sc.fixture
    file_paths = msc.file_paths
    line_maps = msc.line_maps
    path_to_fidx = {p: i for i, p in enumerate(file_paths)}

    def cursor_pos_params() -> tuple[str, dict[str, int]]:
        fidx = pf.cursor_file_idx if pf.cursor_file_idx is not None else 0
        off = pf.cursor_offset if pf.cursor_offset is not None else 0
        ln, ch = line_maps[fidx].byte_to_utf16(off)
        return file_uri(file_paths[fidx]), {"line": ln, "character": ch}

    def checked_req(method: str, params: Any, timeout: float = 15.0) -> Any:
        msg, _ = lsp.request(method, params, timeout=timeout)
        if isinstance(msg, dict) and "error" in msg and msg["error"] is not None:
            raise RuntimeError(f"JSON-RPC error on {method}: {msg['error']}")
        return msg.get("result")

    try:
        if sc.kind in ("def_annotations", "def_name", "def_empty"):
            uri, pos = cursor_pos_params()
            res = checked_req("textDocument/definition", {"textDocument": {"uri": uri}, "position": pos})
            if sc.kind == "def_empty":
                if not res:
                    return True, "ok", ""
                return False, "unexpected_target", f"expected empty, got {res}"
            if sc.kind == "def_name":
                exp_name: str = sc.expected
                locs = lsp_locations_to_file_spans(res, path_to_fidx, line_maps)
                if not locs:
                    return False, "empty_result", f"expected definition named {exp_name!r}, got empty"
                # Read the target line from disk to verify the symbol name
                for _fidx, rp, sl, _sb, _eb in locs:
                    try:
                        with open(rp, encoding="utf-8", errors="replace") as fh:
                            tlines = fh.readlines()
                        line_txt = tlines[sl] if 0 <= sl < len(tlines) else ""
                        if re.search(rf"\b{re.escape(exp_name)}\b", line_txt):
                            return True, "ok", ""
                    except OSError:
                        pass
                return False, "wrong_target", f"target line did not contain {exp_name!r}"
            # def_annotations
            exp_spans = [(f, s, e) for f, s, e, _ in pf.annotations]
            dedup = len(set(exp_spans)) == len(exp_spans)
            act_spans = lsp_locations_to_file_spans(res, path_to_fidx, line_maps, dedup=dedup)
            return match_target_sets(exp_spans, act_spans, line_maps)

        if sc.kind == "typedef_annotations":
            uri, pos = cursor_pos_params()
            res = checked_req("textDocument/typeDefinition", {"textDocument": {"uri": uri}, "position": pos})
            exp_spans = [(f, s, e) for f, s, e, _ in pf.annotations]
            act_spans = lsp_locations_to_file_spans(res, path_to_fidx, line_maps)
            return match_target_sets(exp_spans, act_spans, line_maps)

        if sc.kind == "impl_annotations":
            uri, pos = cursor_pos_params()
            res = checked_req("textDocument/implementation", {"textDocument": {"uri": uri}, "position": pos})
            exp_spans = [(f, s, e) for f, s, e, _ in pf.annotations]
            act_spans = lsp_locations_to_file_spans(res, path_to_fidx, line_maps)
            return match_target_sets(exp_spans, act_spans, line_maps, line_level_ok=True)

        if sc.kind == "references":
            uri, pos = cursor_pos_params()
            res = checked_req(
                "textDocument/references",
                {"textDocument": {"uri": uri}, "position": pos, "context": {"includeDeclaration": False}},
            )
            # Only compare references within the fixture's files (exclude sysroot FileIds if any)
            exp_refs = [(f, s, e) for f, s, e, _tag in sc.expected["refs"] if f < len(file_paths)]
            act_spans = lsp_locations_to_file_spans(res, path_to_fidx, line_maps)
            return match_target_sets(exp_refs, act_spans, line_maps)

        if sc.kind in ("hover", "hover_none", "hover_range", "hover_range_none"):
            fidx = pf.cursor_file_idx if pf.cursor_file_idx is not None else 0
            uri = file_uri(file_paths[fidx])
            if sc.kind in ("hover_range", "hover_range_none") and pf.cursor_range is not None:
                sl, sc_col = line_maps[fidx].byte_to_utf16(pf.cursor_range[0])
                el, ec_col = line_maps[fidx].byte_to_utf16(pf.cursor_range[1])
                pos_param: Any = {"start": {"line": sl, "character": sc_col}, "end": {"line": el, "character": ec_col}}
            else:
                off = pf.cursor_offset if pf.cursor_offset is not None else 0
                ln, ch = line_maps[fidx].byte_to_utf16(off)
                pos_param = {"line": ln, "character": ch}
            res = checked_req("textDocument/hover", {"textDocument": {"uri": uri}, "position": pos_param})
            if sc.kind in ("hover_none", "hover_range_none"):
                if not res:
                    return True, "ok", ""
                return False, "unexpected_hover", f"expected null, got {extract_hover_text(res)[:80]!r}"
            has_docs = any(("/// " in ff.text or "//! " in ff.text or "/**" in ff.text or "#[doc" in ff.text) for ff in pf.files)
            return grade_hover(sc.expected, res, has_docs)

        if sc.kind == "inlay_annotations":
            actual_by_file: dict[int, Any] = {}
            for fidx, fpath in enumerate(file_paths):
                uri = file_uri(fpath)
                end_l, end_c = line_maps[fidx].byte_to_utf16(line_maps[fidx].total_bytes)
                actual_by_file[fidx] = checked_req(
                    "textDocument/inlayHint",
                    {"textDocument": {"uri": uri}, "range": {"start": {"line": 0, "character": 0}, "end": {"line": end_l, "character": end_c}}},
                )
            return grade_inlay_hints(sc, actual_by_file, line_maps)

        if sc.kind == "sig_help":
            uri, pos = cursor_pos_params()
            res = checked_req("textDocument/signatureHelp", {"textDocument": {"uri": uri}, "position": pos})
            return grade_signature_help(sc.expected, res)

        if sc.kind == "call_hierarchy":
            uri, pos = cursor_pos_params()
            prep_res = checked_req("textDocument/prepareCallHierarchy", {"textDocument": {"uri": uri}, "position": pos})
            if not prep_res or not isinstance(prep_res, list):
                return False, "prepare_empty", "prepareCallHierarchy returned empty"
            inc_res = checked_req("callHierarchy/incomingCalls", {"item": prep_res[0]})
            out_res = checked_req("callHierarchy/outgoingCalls", {"item": prep_res[0]})
            return grade_call_hierarchy(sc.expected, prep_res, inc_res, out_res, path_to_fidx, line_maps)

        if sc.kind == "folding_ranges":
            uri = file_uri(file_paths[0])
            res = checked_req("textDocument/foldingRange", {"textDocument": {"uri": uri}})
            return grade_folding_ranges(sc.expected, res, line_maps[0])

        if sc.kind == "extend_selection":
            uri, pos = cursor_pos_params()
            fidx = pf.cursor_file_idx if pf.cursor_file_idx is not None else 0
            res = checked_req("textDocument/selectionRange", {"textDocument": {"uri": uri}, "positions": [pos]})
            return grade_extend_selection(sc.expected, res, pf.files[fidx].text, line_maps[fidx])

        if sc.kind == "comp_list":
            uri, pos = cursor_pos_params()
            res = checked_req("textDocument/completion", {"textDocument": {"uri": uri}, "position": pos})
            return grade_completion_list(sc, res)

        if sc.kind == "comp_edit":
            uri, pos = cursor_pos_params()
            fidx = pf.cursor_file_idx if pf.cursor_file_idx is not None else 0
            off = pf.cursor_offset if pf.cursor_offset is not None else 0
            res = checked_req("textDocument/completion", {"textDocument": {"uri": uri}, "position": pos})
            return grade_completion_edit(sc, res, lsp, pf.files[fidx].text, off)

        return False, "unknown_check_kind", f"unsupported kind {sc.kind}"
    except Exception as exc:
        return False, "lsp_error", f"{type(exc).__name__}: {str(exc)[:120]}"


# =============================================================================
# 8. Batched Execution Engine (rsym & Optional Reference rust-analyzer)
# =============================================================================


def run_batch_on_rsym(
    batch_items: list[tuple[TestCase, int, SubCheck]],
    with_std: bool,
    rsym_bin: str,
    rsym_lsp_bin: str,
) -> dict[tuple[str, int], tuple[bool, str, str, float]]:
    """
    Build one synthetic Cargo workspace for `batch_items`, index ONCE with `rsym index`,
    open ONE persistent `rsym-lsp` session, and execute every subcheck in the batch.
    """
    results: dict[tuple[str, int], tuple[bool, str, str, float]] = {}
    if not batch_items:
        return results

    with tempfile.TemporaryDirectory(prefix=f"rsym_conf_{'std' if with_std else 'nostd'}_") as raw_ws_root:
        ws_root = os.path.realpath(raw_ws_root)
        members: list[str] = []
        materialized: list[MaterializedSubCheck] = []
        for idx, (tc, sidx, sc) in enumerate(batch_items):
            prefix = f"t{idx:04d}"
            m_dirs, fpaths, lmaps = materialize_subcheck_into_workspace(ws_root, prefix, sc, with_std=with_std)
            members.extend(m_dirs)
            materialized.append(
                MaterializedSubCheck(
                    case_id=tc.id,
                    feature=tc.feature,
                    sub_idx=sidx,
                    subcheck=sc,
                    file_paths=fpaths,
                    line_maps=lmaps,
                    pkg_names=m_dirs,
                )
            )

        with open(os.path.join(ws_root, "Cargo.toml"), "w", encoding="utf-8") as fh:
            mem_list = ", ".join(f'"{m}"' for m in members)
            fh.write(f'[workspace]\nmembers = [{mem_list}]\nresolver = "2"\n')

        idx_cmd = [rsym_bin, "index", "--manifest-path", ws_root]
        if not with_std:
            idx_cmd.append("--no-std")
        idx_res = subprocess.run(idx_cmd, capture_output=True, text=True)
        if idx_res.returncode != 0:
            # Fallback: isolate each subcheck individually if a malformed fixture broke workspace Cargo.toml
            if len(batch_items) > 1:
                mid = len(batch_items) // 2
                results.update(run_batch_on_rsym(batch_items[:mid], with_std, rsym_bin, rsym_lsp_bin))
                results.update(run_batch_on_rsym(batch_items[mid:], with_std, rsym_bin, rsym_lsp_bin))
                return results
            err_msg = (idx_res.stderr or idx_res.stdout).strip()[:160]
            for tc, sidx, _sc in batch_items:
                results[(tc.id, sidx)] = (False, "index_failed", err_msg, 0.0)
            return results

        lsp_cmd = [rsym_lsp_bin, "--no-diagnostics", "--no-syntax-diagnostics", "--manifest-path", ws_root]
        if not with_std:
            lsp_cmd.append("--no-std")
        lsp = GenericLspClient(lsp_cmd, cwd=ws_root)
        try:
            lsp.request(
                "initialize",
                {
                    "processId": None,
                    "rootUri": file_uri(ws_root),
                    "capabilities": {
                        "textDocument": {
                            "foldingRange": {"lineFoldingOnly": False},
                            "completion": {"completionItem": {"snippetSupport": True}},
                        }
                    },
                    "initializationOptions": {
                        "inlayHints": {"enabled": True, "parameterNames": True},
                    },
                },
                timeout=30.0,
            )
            lsp.notify("initialized", {})
            lsp.wait_rsym_ready(timeout=30.0)

            for msc in materialized:
                t0 = time.perf_counter()
                ok, reason, detail = execute_subcheck_on_lsp(lsp, msc)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                results[(msc.case_id, msc.sub_idx)] = (ok, reason, detail, dt_ms)
        finally:
            lsp.close()
    return results


def verify_sample_against_ra(
    all_cases: list[TestCase],
    sample_n: int,
    ra_bin: str,
) -> dict[str, Any]:
    """
    Stratified deterministic spot-verification against reference `rust-analyzer` binary
    to prove fixture extraction, coordinate conversion, and graders match upstream RA.
    """
    by_feat: dict[str, list[TestCase]] = defaultdict(list)
    for tc in all_cases:
        if tc.bucket == "in_scope" and tc.subchecks:
            by_feat[tc.feature].append(tc)

    # Pick stratified deterministic sample across all features (preferring clean single-subcheck & non-minicore first, plus minicore)
    chosen: list[TestCase] = []
    feats = [f for f in ALL_FEATURES if by_feat.get(f)]
    per_feat = max(1, (sample_n + len(feats) - 1) // max(1, len(feats)))
    for f in feats:
        pool = by_feat[f]
        # Deterministic even stride across the feature's in-scope cases
        step = max(1, len(pool) // per_feat)
        picks = [pool[i] for i in range(0, len(pool), step)][:per_feat]
        chosen.extend(picks)
    chosen = chosen[:sample_n]

    print(f"\n[verify-sample] Running {len(chosen)} stratified fixtures against reference rust-analyzer...")
    passed = 0
    details = []
    # Split into nostd vs std batches for RA
    for with_std in (False, True):
        group = [tc for tc in chosen if tc.uses_minicore == with_std]
        if not group:
            continue
        with tempfile.TemporaryDirectory(prefix=f"ra_verify_{'std' if with_std else 'nostd'}_") as raw_ws_root:
            ws_root = os.path.realpath(raw_ws_root)
            members = []
            mat_by_case: dict[str, list[MaterializedSubCheck]] = defaultdict(list)
            idx = 0
            for tc in group:
                for sidx, sc in enumerate(tc.subchecks):
                    prefix = f"v{idx:04d}"
                    idx += 1
                    m_dirs, fpaths, lmaps = materialize_subcheck_into_workspace(ws_root, prefix, sc, with_std=with_std)
                    members.extend(m_dirs)
                    mat_by_case[tc.id].append(
                        MaterializedSubCheck(tc.id, tc.feature, sidx, sc, fpaths, lmaps, m_dirs)
                    )
            with open(os.path.join(ws_root, "Cargo.toml"), "w", encoding="utf-8") as fh:
                fh.write(f'[workspace]\nmembers = [{", ".join(f"{m!r}" for m in members)}]\nresolver = "2"\n'.replace("'", '"'))

            lsp = GenericLspClient([ra_bin], cwd=ws_root)
            try:
                init_opts: dict[str, Any] = {
                    "checkOnSave": False,
                    "inlayHints": {
                        "typeHints": {"enable": True},
                        "parameterHints": {"enable": True},
                        "chainingHints": {"enable": True},
                        "closingBraceHints": {"enable": False},
                    },
                }
                if not with_std:
                    init_opts["cargo"] = {"sysroot": None}
                lsp.request(
                    "initialize",
                    {
                        "processId": None,
                        "rootUri": file_uri(ws_root),
                        "capabilities": {
                            "textDocument": {
                                "foldingRange": {"lineFoldingOnly": False},
                                "completion": {"completionItem": {"snippetSupport": True}},
                            },
                            "experimental": {"serverStatusNotification": True},
                        },
                        "initializationOptions": init_opts,
                    },
                    timeout=60.0,
                )
                lsp.notify("initialized", {})
                lsp.wait_ra_quiescent(timeout=120.0)

                for tc in group:
                    case_ok = True
                    fail_r = "ok"
                    fail_d = ""
                    for msc in mat_by_case[tc.id]:
                        ok, r, d = execute_subcheck_on_lsp(lsp, msc)
                        if not ok:
                            case_ok = False
                            fail_r, fail_d = r, d
                            break
                    if case_ok:
                        passed += 1
                    details.append({"id": tc.id, "feature": tc.feature, "passed": case_ok, "reason": fail_r, "detail": fail_d})
                    status_tag = "PASS" if case_ok else f"FAIL ({fail_r}: {fail_d[:80]})"
                    print(f"  [RA] {tc.id:52s} -> {status_tag}")
            finally:
                lsp.close()

    print(f"[verify-sample] Reference rust-analyzer result: {passed}/{len(chosen)} ({(passed/max(1,len(chosen)))*100:.1f}%)")
    return {"tested": len(chosen), "passed": passed, "details": details}


# =============================================================================
# 9. Orchestration, Output Writers & CI Ratchet
# =============================================================================


def get_cmd_version(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT, timeout=5).strip()
    except Exception:
        return "unknown"


def get_git_rev(path: str) -> str:
    try:
        return subprocess.check_output(["git", "-C", path, "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL, timeout=5).strip()
    except Exception:
        return "unknown"


def resolve_binary(preferred: str, fallback_rel: str) -> str:
    if os.path.isfile(preferred) and os.access(preferred, os.X_OK):
        return preferred
    fb = os.path.join(REPO_ROOT, fallback_rel)
    if os.path.isfile(fb) and os.access(fb, os.X_OK):
        return fb
    sys.exit(f"Binary not found at {preferred} or {fb}")


def serialize_fixture(pf: ParsedFixture) -> dict[str, Any]:
    files_out = []
    for ff in pf.files:
        d: dict[str, Any] = {"path": ff.path, "text": ff.text}
        if ff.krate is not None:
            d["krate"] = ff.krate
        if ff.deps:
            d["deps"] = ff.deps
        if ff.edition is not None:
            d["edition"] = ff.edition
        if ff.cfgs:
            d["cfgs"] = [[k, v] for k, v in ff.cfgs]
        if ff.env:
            d["env"] = ff.env
        if ff.crate_attrs:
            d["crate_attrs"] = ff.crate_attrs
        if ff.new_source_root is not None:
            d["new_source_root"] = ff.new_source_root
        if ff.library:
            d["library"] = True
        files_out.append(d)
    out: dict[str, Any] = {"files": files_out}
    if pf.minicore_flags:
        out["minicore_flags"] = pf.minicore_flags
    if pf.proc_macros:
        out["proc_macros"] = pf.proc_macros
    if pf.toolchain is not None:
        out["toolchain"] = pf.toolchain
    if pf.target_arch is not None:
        out["target_arch"] = pf.target_arch
    if pf.target_data_layout is not None:
        out["target_data_layout"] = pf.target_data_layout
    if pf.cursor_file_idx is not None:
        out["cursor_file_idx"] = pf.cursor_file_idx
    if pf.cursor_offset is not None:
        out["cursor_offset"] = pf.cursor_offset
    if pf.cursor_range is not None:
        out["cursor_range"] = [pf.cursor_range[0], pf.cursor_range[1]]
    if pf.annotations:
        out["annotations"] = [[a, b, c, t] for a, b, c, t in pf.annotations]
    return out


def deserialize_fixture(obj: dict[str, Any]) -> ParsedFixture:
    files: list[FixtureFile] = []
    for fd in obj.get("files", []):
        files.append(
            FixtureFile(
                path=fd["path"],
                text=fd["text"],
                krate=fd.get("krate"),
                deps=list(fd.get("deps") or []),
                edition=fd.get("edition"),
                cfgs=[(k, v) for k, v in (fd.get("cfgs") or [])],
                env=dict(fd.get("env") or {}),
                crate_attrs=list(fd.get("crate_attrs") or []),
                new_source_root=fd.get("new_source_root"),
                library=bool(fd.get("library", False)),
            )
        )
    cr = obj.get("cursor_range")
    return ParsedFixture(
        files=files,
        minicore_flags=list(obj.get("minicore_flags") or []),
        proc_macros=list(obj.get("proc_macros") or []),
        toolchain=obj.get("toolchain"),
        target_arch=obj.get("target_arch"),
        target_data_layout=obj.get("target_data_layout"),
        cursor_file_idx=obj.get("cursor_file_idx"),
        cursor_offset=obj.get("cursor_offset"),
        cursor_range=(int(cr[0]), int(cr[1])) if cr is not None else None,
        annotations=[(int(a), int(b), int(c), str(t)) for a, b, c, t in (obj.get("annotations") or [])],
    )


def serialize_subcheck(sc: SubCheck) -> dict[str, Any]:
    out: dict[str, Any] = {"kind": sc.kind, "fixture": serialize_fixture(sc.fixture)}
    if sc.expected is not None:
        out["expected"] = sc.expected
    if sc.extra:
        out["extra"] = sc.extra
    return out


def deserialize_subcheck(obj: dict[str, Any]) -> SubCheck:
    kind = obj["kind"]
    exp = obj.get("expected")
    if kind == "folding_ranges" and isinstance(exp, list):
        exp = [(int(a), int(b), c) for a, b, c in exp]
    elif kind == "comp_list" and isinstance(exp, dict) and isinstance(exp.get("items"), list):
        exp = dict(exp)
        exp["items"] = [(str(a), str(b), str(c)) for a, b, c in exp["items"]]
    elif kind == "references" and isinstance(exp, dict):
        exp = dict(exp)
        exp["decls"] = [(int(a), int(b), int(c)) for a, b, c in exp.get("decls", [])]
        exp["refs"] = [(int(a), int(b), int(c), str(d)) for a, b, c, d in exp.get("refs", [])]
    return SubCheck(
        kind=kind,
        fixture=deserialize_fixture(obj["fixture"]),
        expected=exp,
        extra=dict(obj.get("extra") or {}),
    )


def load_cases_from_catalog(catalog_path: str, features: list[str]) -> tuple[list[TestCase], str]:
    if not os.path.isfile(catalog_path):
        sys.exit(f"Catalog file not found at {catalog_path}. Run --update-baseline with --ra-root first.")
    with open(catalog_path, encoding="utf-8") as fh:
        doc = json.load(fh)
    want_feats = set(features)
    cases: list[TestCase] = []
    for entry in doc.get("cases", []):
        if entry.get("feature") not in want_feats:
            continue
        bucket = entry["bucket"]
        raw_scs = entry.get("subcheck_specs") or []
        if bucket == "in_scope" and not raw_scs:
            sys.exit(
                f"Catalog at {catalog_path} is missing `subcheck_specs` for {entry['id']}. "
                "Re-run --update-baseline to regenerate self-contained catalog.json."
            )
        scs = [deserialize_subcheck(s) for s in raw_scs] if bucket == "in_scope" else []
        cases.append(
            TestCase(
                id=entry["id"],
                feature=entry["feature"],
                source_file=entry["source_file"],
                test_fn=entry["test_fn"],
                bucket=bucket,
                bucket_reason=entry.get("reason"),
                subchecks=scs,
                uses_minicore=bool(entry.get("uses_minicore", False)),
                multi_file=bool(entry.get("multi_file", False)),
                multi_crate=bool(entry.get("multi_crate", False)),
            )
        )
    return cases, str(doc.get("ra_git_rev") or "unknown")


def run_suite(
    features: list[str],
    ra_root: str,
    rsym_bin: str,
    rsym_lsp_bin: str,
    batch_size: int,
    extract_only: bool = False,
    from_catalog: str | None = None,
) -> tuple[list[TestCase], dict[str, Any]]:
    t_start = time.perf_counter()
    if from_catalog is not None:
        all_cases, ra_git_rev = load_cases_from_catalog(from_catalog, features)
        source_label = f"catalog:{_sanitize_output_path(from_catalog, ra_root=ra_root)}"
    else:
        all_cases = []
        for feat in features:
            all_cases.extend(EXTRACTORS[feat](ra_root))
        ra_git_rev = get_git_rev(ra_root)
        source_label = _sanitize_output_path(ra_root, ra_root=ra_root)

    if extract_only:
        return all_cases, {"ra_git_rev": ra_git_rev}

    # Collect all in-scope subchecks split into (with_std=False) and (with_std=True)
    nostd_items: list[tuple[TestCase, int, SubCheck]] = []
    std_items: list[tuple[TestCase, int, SubCheck]] = []
    for tc in all_cases:
        if tc.bucket != "in_scope":
            continue
        for sidx, sc in enumerate(tc.subchecks):
            if sc.fixture.minicore_flags:
                std_items.append((tc, sidx, sc))
            else:
                nostd_items.append((tc, sidx, sc))

    sub_results: dict[tuple[str, int], tuple[bool, str, str, float]] = {}

    for label, pool, with_std in [("no-std", nostd_items, False), ("with-std", std_items, True)]:
        if not pool:
            continue
        n_batches = (len(pool) + batch_size - 1) // batch_size
        print(f"Running {len(pool)} {label} subchecks in {n_batches} batched workspace(s)...", flush=True)
        for bi in range(n_batches):
            chunk = pool[bi * batch_size : (bi + 1) * batch_size]
            t_b = time.perf_counter()
            res = run_batch_on_rsym(chunk, with_std=with_std, rsym_bin=rsym_bin, rsym_lsp_bin=rsym_lsp_bin)
            sub_results.update(res)
            b_pass = sum(1 for v in res.values() if v[0])
            print(f"  batch {bi+1}/{n_batches} ({label}, {len(chunk)} subchecks): {b_pass}/{len(chunk)} passed in {time.perf_counter()-t_b:.2f}s", flush=True)

    # Aggregate results per TestCase & per feature
    case_records: list[dict[str, Any]] = []
    feat_stats: dict[str, dict[str, Any]] = {}
    for feat in features:
        feat_cases = [tc for tc in all_cases if tc.feature == feat]
        oos_reasons: Counter[str] = Counter()
        skip_reasons: Counter[str] = Counter()
        fail_reasons: Counter[str] = Counter()
        passed = 0
        failed = 0
        oos = 0
        skipped = 0
        feat_ms = 0.0

        for tc in feat_cases:
            if tc.bucket == "out_of_scope":
                oos += 1
                oos_reasons[tc.bucket_reason or "unknown"] += 1
                case_records.append(
                    {
                        "id": tc.id,
                        "feature": tc.feature,
                        "source_file": tc.source_file,
                        "test_fn": tc.test_fn,
                        "bucket": "out_of_scope",
                        "status": "out_of_scope",
                        "reason": tc.bucket_reason,
                        "detail": None,
                        "subchecks": 0,
                        "subchecks_passed": 0,
                        "uses_minicore": False,
                        "multi_file": False,
                        "multi_crate": False,
                        "elapsed_ms": 0.0,
                    }
                )
            elif tc.bucket == "skipped_harness":
                skipped += 1
                skip_reasons[tc.bucket_reason or "unknown"] += 1
                case_records.append(
                    {
                        "id": tc.id,
                        "feature": tc.feature,
                        "source_file": tc.source_file,
                        "test_fn": tc.test_fn,
                        "bucket": "skipped_harness",
                        "status": "skipped_harness",
                        "reason": tc.bucket_reason,
                        "detail": None,
                        "subchecks": 0,
                        "subchecks_passed": 0,
                        "uses_minicore": False,
                        "multi_file": False,
                        "multi_crate": False,
                        "elapsed_ms": 0.0,
                    }
                )
            else:
                sc_total = len(tc.subchecks)
                sc_pass = 0
                first_fail_reason = None
                first_fail_detail = None
                tc_ms = 0.0
                for sidx in range(sc_total):
                    ok, r, d, dt = sub_results.get((tc.id, sidx), (False, "missing_result", "not executed", 0.0))
                    tc_ms += dt
                    if ok:
                        sc_pass += 1
                    elif first_fail_reason is None:
                        first_fail_reason = r
                        first_fail_detail = d
                feat_ms += tc_ms
                if sc_pass == sc_total:
                    passed += 1
                    status = "pass"
                    reason = None
                    detail = None
                else:
                    failed += 1
                    status = "fail"
                    reason = first_fail_reason or "failed"
                    detail = first_fail_detail
                    fail_reasons[reason] += 1
                case_records.append(
                    {
                        "id": tc.id,
                        "feature": tc.feature,
                        "source_file": tc.source_file,
                        "test_fn": tc.test_fn,
                        "bucket": "in_scope",
                        "status": status,
                        "reason": reason,
                        "detail": detail,
                        "subchecks": sc_total,
                        "subchecks_passed": sc_pass,
                        "uses_minicore": tc.uses_minicore,
                        "multi_file": tc.multi_file,
                        "multi_crate": tc.multi_crate,
                        "elapsed_ms": round(tc_ms, 2),
                    }
                )

        upstream_total = len(feat_cases)
        in_scope = passed + failed
        assert in_scope + oos + skipped == upstream_total, f"Accounting mismatch for {feat}"
        feat_stats[feat] = {
            "upstream_total": upstream_total,
            "in_scope": in_scope,
            "passed": passed,
            "failed": failed,
            "pass_rate": round(passed / in_scope, 4) if in_scope else 0.0,
            "out_of_scope": oos,
            "skipped_harness": skipped,
            "out_of_scope_reasons": dict(sorted(oos_reasons.items())),
            "skipped_reasons": dict(sorted(skip_reasons.items())),
            "failure_reasons": dict(sorted(fail_reasons.items(), key=lambda kv: (-kv[1], kv[0]))),
            "elapsed_sec": round(feat_ms / 1000.0, 3),
        }

    tot_up = sum(v["upstream_total"] for v in feat_stats.values())
    tot_in = sum(v["in_scope"] for v in feat_stats.values())
    tot_pass = sum(v["passed"] for v in feat_stats.values())
    tot_fail = sum(v["failed"] for v in feat_stats.values())
    tot_oos = sum(v["out_of_scope"] for v in feat_stats.values())
    tot_skip = sum(v["skipped_harness"] for v in feat_stats.values())
    assert tot_pass + tot_fail == tot_in
    assert tot_in + tot_oos + tot_skip == tot_up

    payload = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "rsym_bin": _sanitize_output_path(rsym_bin, ra_root=ra_root),
        "rsym_lsp_bin": _sanitize_output_path(rsym_lsp_bin, ra_root=ra_root),
        "rsym_version": get_cmd_version([rsym_bin, "--version"]),
        "ra_source_root": source_label,
        "ra_git_rev": ra_git_rev,
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "summary": {
            "upstream_total": tot_up,
            "in_scope": tot_in,
            "passed": tot_pass,
            "failed": tot_fail,
            "pass_rate": round(tot_pass / tot_in, 4) if tot_in else 0.0,
            "out_of_scope": tot_oos,
            "skipped_harness": tot_skip,
        },
        "features": feat_stats,
        "cases": case_records,
    }
    return all_cases, _sanitize_payload(payload, ra_root=ra_root)


def print_summary_table(payload: dict[str, Any]):
    print("\n" + "=" * 96)
    print(f"{'Feature':22s} | {'Upstr':>5s} | {'InScp':>5s} | {'Pass':>5s} | {'Fail':>5s} | {'Rate':>7s} | {'OOS':>4s} | {'Skip':>4s}")
    print("-" * 96)
    for feat, st in payload["features"].items():
        print(
            f"{feat:22s} | {st['upstream_total']:5d} | {st['in_scope']:5d} | "
            f"{st['passed']:5d} | {st['failed']:5d} | {st['pass_rate']*100:6.1f}% | "
            f"{st['out_of_scope']:4d} | {st['skipped_harness']:4d}"
        )
    print("-" * 96)
    s = payload["summary"]
    print(
        f"{'TOTAL':22s} | {s['upstream_total']:5d} | {s['in_scope']:5d} | "
        f"{s['passed']:5d} | {s['failed']:5d} | {s['pass_rate']*100:6.1f}% | "
        f"{s['out_of_scope']:4d} | {s['skipped_harness']:4d}"
    )
    print("=" * 96)
    print(f"Elapsed: {payload['elapsed_sec']:.2f}s | rsym: {payload['rsym_version']}")


def write_catalog(all_cases: list[TestCase], out_path: str, ra_git_rev: str = "unknown"):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    by_feat: dict[str, dict[str, Any]] = {}
    for tc in all_cases:
        f = by_feat.setdefault(
            tc.feature,
            {"upstream_total": 0, "in_scope": 0, "out_of_scope": 0, "skipped_harness": 0, "out_of_scope_reasons": Counter(), "skipped_reasons": Counter()},
        )
        f["upstream_total"] += 1
        f[tc.bucket] += 1
        if tc.bucket == "out_of_scope":
            f["out_of_scope_reasons"][tc.bucket_reason or "unknown"] += 1
        elif tc.bucket == "skipped_harness":
            f["skipped_reasons"][tc.bucket_reason or "unknown"] += 1
    for f in by_feat.values():
        f["out_of_scope_reasons"] = dict(sorted(f["out_of_scope_reasons"].items()))
        f["skipped_reasons"] = dict(sorted(f["skipped_reasons"].items()))
    doc = {
        "schema_version": 2,
        "license": "MIT OR Apache-2.0 (extracted from rust-analyzer)",
        "ra_git_rev": ra_git_rev,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_upstream": len(all_cases),
        "features": by_feat,
        "cases": [
            {
                "id": tc.id,
                "feature": tc.feature,
                "source_file": tc.source_file,
                "test_fn": tc.test_fn,
                "bucket": tc.bucket,
                "reason": tc.bucket_reason,
                "subchecks": len(tc.subchecks),
                "uses_minicore": tc.uses_minicore,
                "multi_file": tc.multi_file,
                "multi_crate": tc.multi_crate,
                **(
                    {"subcheck_specs": [serialize_subcheck(sc) for sc in tc.subchecks]}
                    if tc.bucket == "in_scope"
                    else {}
                ),
            }
            for tc in all_cases
        ],
    }
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, separators=(",", ":"))
        fh.write("\n")


def write_baseline(all_cases: list[TestCase], payload: dict[str, Any], out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    res_path = os.path.join(out_dir, "results.json")
    xfail_path = os.path.join(out_dir, "xfail.json")
    cat_path = os.path.join(out_dir, "catalog.json")

    with open(res_path, "w", encoding="utf-8") as fh:
        json.dump(_sanitize_payload(payload), fh, indent=2)
        fh.write("\n")

    xfail_entries: dict[str, dict[str, Any]] = {}
    for c in payload["cases"]:
        if c["bucket"] == "in_scope" and c["status"] == "fail":
            xfail_entries[c["id"]] = {
                "feature": c["feature"],
                "reason": c["reason"] or "failed",
                "detail": (c["detail"] or "")[:200],
            }
    xfail_doc = {
        "schema_version": 1,
        "generated_at": payload["generated_at"],
        "rsym_version": payload["rsym_version"],
        "total_xfail": len(xfail_entries),
        "xfail": dict(sorted(xfail_entries.items())),
    }
    with open(xfail_path, "w", encoding="utf-8") as fh:
        json.dump(_sanitize_payload(xfail_doc), fh, indent=2)
        fh.write("\n")

    write_catalog(all_cases, cat_path, ra_git_rev=str(payload.get("ra_git_rev") or "unknown"))
    print(f"Wrote baseline: {res_path}, {xfail_path} ({len(xfail_entries)} xfails), {cat_path}")


def check_ratchet(payload: dict[str, Any], xfail_path: str) -> int:
    if not os.path.isfile(xfail_path):
        print(f"ERROR: xfail baseline not found at {xfail_path}. Run --update-baseline first.", file=sys.stderr)
        return 2
    with open(xfail_path, encoding="utf-8") as fh:
        xfail_doc = json.load(fh)
    known_xfail: dict[str, Any] = xfail_doc.get("xfail", {})

    regressions = []
    newly_fixed = []
    still_xfail = 0
    still_pass = 0
    ran_features = set(payload["features"].keys())

    for c in payload["cases"]:
        if c["bucket"] != "in_scope":
            continue
        cid = c["id"]
        in_xfail = cid in known_xfail
        if c["status"] == "fail":
            if in_xfail:
                still_xfail += 1
            else:
                regressions.append(c)
        elif c["status"] == "pass":
            if in_xfail:
                newly_fixed.append(c)
            else:
                still_pass += 1

    print(f"\n[RATCHET] vs {xfail_path} (features={len(ran_features)})")
    print(f"  Still passing : {still_pass}")
    print(f"  Still xfail   : {still_xfail}")
    print(f"  Newly FIXED   : {len(newly_fixed)}")
    print(f"  REGRESSIONS   : {len(regressions)}")

    if newly_fixed:
        print("\nNewly fixed tests (xfail -> pass) — run --update-baseline to lock in:")
        for c in newly_fixed[:40]:
            print(f"  [FIXED] {c['id']}")
        if len(newly_fixed) > 40:
            print(f"  ... and {len(newly_fixed) - 40} more")

    if regressions:
        print("\nREGRESSIONS DETECTED (pass -> fail):", file=sys.stderr)
        for c in regressions[:40]:
            print(f"  [REGRESSION] {c['id']} ({c['reason']}: {c['detail']})", file=sys.stderr)
        if len(regressions) > 40:
            print(f"  ... and {len(regressions) - 40} more", file=sys.stderr)
        return 1

    print("[RATCHET] OK: 0 regressions.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="rust-analyzer $0 Conformance Suite & CI Ratchet for rsym")
    ap.add_argument("--ra-root", default=DEFAULT_RA_ROOT, help="Path to local rust-analyzer checkout")
    ap.add_argument("--bin-dir", default="", help="Directory containing `rsym` and `rsym-lsp` binaries (overrides --rsym-bin / --rsym-lsp-bin)")
    ap.add_argument("--rsym-bin", default=DEFAULT_RSYM_BIN, help="Path to rsym CLI binary")
    ap.add_argument("--rsym-lsp-bin", default=DEFAULT_RSYM_LSP_BIN, help="Path to rsym-lsp binary")
    ap.add_argument("--ra-bin", default=DEFAULT_RA_BIN, help="Path to reference rust-analyzer binary")
    ap.add_argument("--features", default="", help="Comma-separated feature subset (default: all 11)")
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="Output directory for results.json/xfail.json/catalog.json")
    ap.add_argument("--results-out", default="", help="Optional path to write results.json only without touching xfail.json/catalog.json")
    ap.add_argument("--catalog", default="", help="Explicit catalog.json path for --from-catalog (defaults to <out-dir>/catalog.json)")
    ap.add_argument("--from-catalog", action="store_true", help="Load self-contained fixtures from catalog.json without requiring a rust-analyzer source checkout")
    ap.add_argument("--xfail", default="", help="Explicit xfail.json path for --ratchet")
    ap.add_argument("--batch-size", type=int, default=150, help="Subchecks per batched synthetic Cargo workspace")
    ap.add_argument("--extract-only", action="store_true", help="Only extract & print bucket catalog without running LSP")
    ap.add_argument("--update-baseline", action="store_true", help="Write results.json, xfail.json, and catalog.json")
    ap.add_argument("--ratchet", action="store_true", help="Compare run against xfail.json; exit 1 on any regression")
    ap.add_argument("--verify-sample", type=int, default=0, help="Spot-verify N stratified cases against reference rust-analyzer")
    args = ap.parse_args()

    features = [f.strip() for f in args.features.split(",") if f.strip()] if args.features else list(ALL_FEATURES)
    for f in features:
        if f not in EXTRACTORS:
            sys.exit(f"Unknown feature {f!r}; valid: {', '.join(ALL_FEATURES)}")

    catalog_path = args.catalog or os.path.join(args.out_dir, "catalog.json")
    from_catalog_arg = catalog_path if args.from_catalog else None

    if args.extract_only:
        all_cases, meta = run_suite(
            features, args.ra_root, args.rsym_bin, args.rsym_lsp_bin, args.batch_size, extract_only=True, from_catalog=from_catalog_arg
        )
        if not args.from_catalog:
            write_catalog(all_cases, catalog_path, ra_git_rev=str(meta.get("ra_git_rev") or "unknown"))
        # Print extraction breakdown
        print(f"\nExtracted {len(all_cases)} upstream #[test] functions across {len(features)} features:")
        for feat in features:
            fc = [c for c in all_cases if c.feature == feat]
            in_s = sum(1 for c in fc if c.bucket == "in_scope")
            oos = Counter(c.bucket_reason for c in fc if c.bucket == "out_of_scope")
            sk = Counter(c.bucket_reason for c in fc if c.bucket == "skipped_harness")
            mc = sum(1 for c in fc if c.bucket == "in_scope" and c.uses_minicore)
            print(f"  {feat:22s}: total={len(fc):3d} in_scope={in_s:3d} (minicore={mc:3d}) oos={sum(oos.values()):3d} {dict(oos)} skip={sum(sk.values()):2d} {dict(sk)}")
        if args.verify_sample > 0:
            verify_sample_against_ra(all_cases, args.verify_sample, args.ra_bin)
        return 0

    if args.bin_dir:
        bin_dir = os.path.abspath(args.bin_dir)
        rsym_bin = os.path.join(bin_dir, "rsym")
        rsym_lsp_bin = os.path.join(bin_dir, "rsym-lsp")
        if not (os.path.isfile(rsym_bin) and os.access(rsym_bin, os.X_OK)):
            sys.exit(f"rsym binary not found or not executable: {rsym_bin}")
        if not (os.path.isfile(rsym_lsp_bin) and os.access(rsym_lsp_bin, os.X_OK)):
            sys.exit(f"rsym-lsp binary not found or not executable: {rsym_lsp_bin}")
    else:
        rsym_bin = resolve_binary(args.rsym_bin, "target/release/rsym")
        rsym_lsp_bin = resolve_binary(args.rsym_lsp_bin, "target/release/rsym-lsp")

    all_cases, payload = run_suite(
        features, args.ra_root, rsym_bin, rsym_lsp_bin, args.batch_size, from_catalog=from_catalog_arg
    )
    print_summary_table(payload)

    if args.verify_sample > 0:
        verify_sample_against_ra(all_cases, args.verify_sample, args.ra_bin)

    if args.results_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.results_out)), exist_ok=True)
        with open(args.results_out, "w", encoding="utf-8") as fh:
            json.dump(_sanitize_payload(payload, ra_root=args.ra_root), fh, indent=2)
            fh.write("\n")

    if args.update_baseline:
        write_baseline(all_cases, payload, args.out_dir)

    if args.ratchet:
        xfail_path = args.xfail or os.path.join(args.out_dir, "xfail.json")
        return check_ratchet(payload, xfail_path)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
