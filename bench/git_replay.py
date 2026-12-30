#!/usr/bin/env python3
"""
Real-World Incremental Editing Stability & Consistency Benchmark (`bench/git_replay.py`).

Replays real sequential git commits from a Rust repository (default: `rsym` itself,
last 30 first-parent commits) through a single persistent `rsym-lsp` session inside a
100% disposable temporary clone (`/tmp/rsym_git_replay_*`), NEVER mutating the source repo.

For every commit step:
  1. Classifies the git diff honestly (`rs_body_only`, `rs_sig_edit`, `file_structural`,
     `manifest_structural`, `non_rs`).
  2. Exercises `DirtyOverlay` on live unsaved edits (`didOpen` -> `didChange` -> probe
     BEFORE writing to disk).
  3. Applies the real git commit to disk (`git checkout --detach --force <sha>`), closes
     deleted/renamed buffers (`didClose`), and triggers `didSave` (for `.rs`-only edits)
     or `workspace/didChangeWatchedFiles` (for file add/delete/rename or `Cargo.*` edits).
  4. Times incremental/structural refresh latency to `$/progress` `end`, parses the exact
     server mode (`incremental` vs `full` vs `degraded`/`error`), samples process physical
     footprint (`vmmap` on macOS / `/proc/<pid>/smaps_rollup` on Linux) and RSS, and tracks
     crashes, panics, and LSP JSON-RPC errors.
  5. At periodic checkpoints (every N commits + final commit), runs deterministic semantic
     probes (`textDocument/definition`, `textDocument/hover`, `textDocument/documentSymbol`,
     `textDocument/references`) on the live incrementally updated `rsym-lsp` FIRST, then
     compares strictly against an isolated fresh cold-indexed `rsym-lsp` (separate world
     dir & CAS dir so the live server cannot observe or reload the cold index) on the exact
     same commit snapshot to compute Incremental vs Cold Parity %.
  6. Optionally (`--include-idle`) waits for the 30s idle memory reclaim timer and records
     post-idle physical footprint (`<= 15 MiB` guardrail).

Usage:
  RUSTUP_TOOLCHAIN=1.100.1 python3 bench/git_replay.py --include-idle
  python3 bench/git_replay.py --repo /path/to/rust-repo --commits 25 --checkpoint-every 5
"""

from __future__ import annotations

import argparse
from collections import OrderedDict, defaultdict
from datetime import datetime, timezone
import json
import os
import platform
import re
import select
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any

BENCH_DIR = str(Path(__file__).resolve().parent)
REPO_ROOT = str(Path(__file__).resolve().parent.parent)
DEFAULT_BIN_DIR = os.path.join(REPO_ROOT, "target", "release")
DEFAULT_OUTPUT = os.path.join(REPO_ROOT, "bench", "results", "git_replay.json")

_LOCAL_ABS_PATH_RE = re.compile(
    r"(?:file://)?/(?:Users|Volumes|home)/[^\s\"'`,;)\]}>]+|[A-Za-z]:\\Users\\[^\s\"'`,;)\]}>]+"
)


def _sanitize_output_path(value: str, repo_root: str = REPO_ROOT) -> str:
    if not value:
        return value
    if not os.path.isabs(value) and not value.startswith("/") and not re.match(r"^[A-Za-z]:[\\/]", value):
        return value.replace("\\", "/")
    for p_c, r_c in (
        (os.path.abspath(value), os.path.abspath(repo_root)),
        (os.path.realpath(value), os.path.realpath(repo_root)),
    ):
        try:
            if os.path.commonpath([p_c, r_c]) == r_c:
                rel = os.path.relpath(p_c, r_c).replace(os.sep, "/")
                return rel
        except ValueError:
            continue
    return os.path.basename(value.replace("\\", "/").rstrip("/")) or "<path>"


def _sanitize_payload(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _sanitize_payload(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_payload(x) for x in obj]
    if isinstance(obj, str) and _LOCAL_ABS_PATH_RE.search(obj):
        return _LOCAL_ABS_PATH_RE.sub(lambda m: _sanitize_output_path(m.group(0)), obj)
    return obj

SCHEMA_VERSION = 1

# Guardrail thresholds (matching docs/SCORECARD.md Phase 2 targets)
GUARDRAIL_MIN_CONSISTENCY_PCT = 98.0
GUARDRAIL_MAX_RS_DIDSAVE_P95_MS = 40.0
GUARDRAIL_MAX_IDLE_PHYS_MB = 15.0

MANIFEST_NAMES = frozenset(
    {"Cargo.toml", "Cargo.lock", "rust-toolchain", "rust-toolchain.toml"}
)

RUST_KEYWORDS = frozenset(
    {
        "as", "async", "await", "break", "const", "continue", "crate", "dyn",
        "else", "enum", "extern", "false", "fn", "for", "if", "impl", "in",
        "let", "loop", "match", "mod", "move", "mut", "pub", "ref", "return",
        "self", "Self", "static", "struct", "super", "trait", "true", "type",
        "unsafe", "use", "where", "while", "abstract", "become", "box", "do",
        "final", "macro", "override", "priv", "try", "typeof", "unsized",
        "virtual", "yield",
    }
)

COMMON_REF_SKIP = frozenset(
    {
        "main", "new", "default", "fmt", "from", "into", "clone", "drop",
        "deref", "eq", "ne", "cmp", "partial_cmp", "hash", "next", "len",
        "is_empty", "get", "set", "push", "pop", "insert", "remove", "clear",
        "iter", "as_ref", "as_str", "to_string", "try_from", "try_into",
        "index", "read", "write", "run", "test", "tests",
    }
)

SIG_DIFF_RE = re.compile(
    r"^[+-]\s*(?:#\[macro_export\]|(?:pub(?:\([^)]*\))?\s+)?"
    r"(?:async\s+|unsafe\s+|const\s+|extern\s+\"[^\"]+\"\s+)?"
    r"(?:fn|struct|enum|trait|type|const|static|mod|use|impl|macro_rules!)\b)"
)

DEF_DECL_RE = re.compile(
    r"^[ \t]*(?:(pub(?:\([^)]*\))?)[ \t]+)?"
    r"(?:async[ \t]+|unsafe[ \t]+|const[ \t]+)?"
    r"(fn|struct|enum|trait|type)[ \t]+([A-Za-z_][A-Za-z0-9_]*)\b"
)

QUAL_PATH_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)::([A-Za-z_][A-Za-z0-9_]*)\b")
METHOD_CALL_RE = re.compile(r"\.([a-z_][a-z0-9_]{2,})\s*\(")
TYPE_ANNOT_RE = re.compile(
    r":\s*(?:&(?:'[a-z_]+\s+)?(?:mut\s+)?)?([A-Z][A-Za-z0-9_]{2,})\b"
)

HUNK_HEADER_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


def file_uri(path: str) -> str:
    return "file://" + urllib.parse.quote(os.path.realpath(path))


def uri_to_realpath(uri: str) -> str:
    parsed = urllib.parse.urlparse(uri)
    return os.path.realpath(urllib.parse.unquote(parsed.path))


def rel_path_for_uri(uri: str, ws_real: str) -> str:
    p = uri_to_realpath(uri)
    prefix = ws_real.rstrip(os.sep) + os.sep
    if p.startswith(prefix):
        return p[len(prefix) :].replace(os.sep, "/")
    if "/library/" in p:
        return "sysroot:" + p.split("/library/", 1)[1].replace(os.sep, "/")
    if "/.cargo/registry/src/" in p:
        parts = p.split("/.cargo/registry/src/", 1)[1].split(os.sep, 1)
        return "crates.io:" + (parts[1] if len(parts) > 1 else parts[0]).replace(os.sep, "/")
    return p.replace(os.sep, "/")


def percentile(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    k = (len(s) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    if f == c:
        return round(s[f], 2)
    return round(s[f] + (s[c] - s[f]) * (k - f), 2)


def _to_mb(val: float, unit: str) -> float:
    if unit == "K":
        return val / 1024.0
    if unit == "M":
        return val
    if unit == "G":
        return val * 1024.0
    return val / (1024.0 * 1024.0)


def measure_pid_memory(pid: int) -> dict[str, float]:
    out: dict[str, float] = {}
    try:
        rss_kb = int(
            subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip()
        )
        out["ps_rss_mb"] = round(rss_kb / 1024.0, 2)
    except Exception:
        return out

    if sys.platform == "darwin":
        try:
            vm = subprocess.check_output(
                ["vmmap", "--summary", str(pid)],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            m_phys = re.search(r"Physical footprint:\s+([0-9.]+)([BKMG])", vm)
            if m_phys:
                out["phys_footprint_mb"] = round(
                    _to_mb(float(m_phys.group(1)), m_phys.group(2)), 2
                )
            m_peak = re.search(r"Physical footprint \(peak\):\s+([0-9.]+)([BKMG])", vm)
            if m_peak:
                out["phys_peak_mb"] = round(
                    _to_mb(float(m_peak.group(1)), m_peak.group(2)), 2
                )
        except Exception:
            pass
    elif sys.platform.startswith("linux"):
        try:
            with open(f"/proc/{pid}/smaps_rollup", "r", encoding="utf-8") as f:
                smaps = f.read()
            kv: dict[str, int] = {}
            for line in smaps.splitlines():
                m = re.match(r"^(\w+):\s+(\d+)\s+kB", line)
                if m:
                    kv[m.group(1)] = int(m.group(2))
            if "Private_Dirty" in kv:
                out["phys_footprint_mb"] = round(kv["Private_Dirty"] / 1024.0, 2)
            elif "Rss" in kv:
                out["phys_footprint_mb"] = round(kv["Rss"] / 1024.0, 2)
        except Exception:
            pass

    if "phys_footprint_mb" not in out and "ps_rss_mb" in out:
        out["phys_footprint_mb"] = out["ps_rss_mb"]
    return out


def utf16_col(line_text: str, char_idx: int) -> int:
    return len(line_text[:char_idx].encode("utf-16-le")) // 2


def mask_rust_comments_and_strings(src: str) -> str:
    """
    Replace Rust comments, strings, raw strings, byte strings, and char literals with spaces
    while preserving exact line/column offsets (newlines untouched).
    """
    n = len(src)
    out = list(src)
    i = 0
    while i < n:
        ch = src[i]
        # Line comment
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            out[i] = " "
            out[i + 1] = " "
            i += 2
            while i < n and src[i] != "\n":
                out[i] = " "
                i += 1
            continue
        # Block comment (nested)
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            depth = 1
            out[i] = " "
            out[i + 1] = " "
            i += 2
            while i < n and depth > 0:
                if src[i] == "/" and i + 1 < n and src[i + 1] == "*":
                    depth += 1
                    out[i] = " "
                    out[i + 1] = " "
                    i += 2
                elif src[i] == "*" and i + 1 < n and src[i + 1] == "/":
                    depth -= 1
                    out[i] = " "
                    out[i + 1] = " "
                    i += 2
                else:
                    if src[i] != "\n":
                        out[i] = " "
                    i += 1
            continue
        # Raw string r#"..."#, br#"..."#, cr#"..."#
        raw_start = -1
        if ch == "r" and i + 1 < n and src[i + 1] in ('"', "#"):
            if i == 0 or not (src[i - 1].isalnum() or src[i - 1] == "_"):
                raw_start = i + 1
        elif ch in ("b", "c") and i + 2 < n and src[i + 1] == "r" and src[i + 2] in ('"', "#"):
            if i == 0 or not (src[i - 1].isalnum() or src[i - 1] == "_"):
                raw_start = i + 2
        if raw_start >= 0:
            j = raw_start
            hashes = 0
            while j < n and src[j] == "#":
                hashes += 1
                j += 1
            if j < n and src[j] == '"':
                for k in range(i, j + 1):
                    out[k] = " "
                i = j + 1
                close_seq = '"' + ("#" * hashes)
                end_idx = src.find(close_seq, i)
                if end_idx < 0:
                    end_idx = n
                else:
                    end_idx += len(close_seq)
                for k in range(i, end_idx):
                    if out[k] != "\n":
                        out[k] = " "
                i = end_idx
                continue
        # Normal / byte / c string literal
        if ch == '"' or (
            ch in ("b", "c")
            and i + 1 < n
            and src[i + 1] == '"'
            and (i == 0 or not (src[i - 1].isalnum() or src[i - 1] == "_"))
        ):
            if ch != '"':
                out[i] = " "
                i += 1
            out[i] = " "
            i += 1
            while i < n:
                c = src[i]
                if c == "\\":
                    out[i] = " "
                    i += 1
                    if i < n:
                        if out[i] != "\n":
                            out[i] = " "
                        i += 1
                    continue
                if c == '"':
                    out[i] = " "
                    i += 1
                    break
                if c != "\n":
                    out[i] = " "
                i += 1
            continue
        # Char literal (avoid lifetimes like 'a / 'static)
        if ch == "'":
            if i + 2 < n and src[i + 1] == "\\":
                end = src.find("'", i + 2)
                if end > i and end - i <= 12 and "\n" not in src[i:end]:
                    for k in range(i, end + 1):
                        out[k] = " "
                    i = end + 1
                    continue
            elif i + 2 < n and src[i + 2] == "'" and src[i + 1] != "\n":
                out[i] = " "
                out[i + 1] = " "
                out[i + 2] = " "
                i += 3
                continue
        i += 1
    return "".join(out)


def parse_changed_lines(diff_text: str) -> dict[str, set[int]]:
    """Return 0-indexed added/modified line numbers per workspace-relative file from `git diff -U0`."""
    res: dict[str, set[int]] = defaultdict(set)
    cur_file: str | None = None
    for line in diff_text.splitlines():
        if line.startswith("+++ b/"):
            cur_file = line[6:].strip()
        elif line.startswith("+++ "):
            cur_file = None
        elif cur_file and line.startswith("@@"):
            m = HUNK_HEADER_RE.match(line)
            if m:
                start_1 = int(m.group(1))
                count = int(m.group(2)) if m.group(2) is not None else 1
                if count > 0:
                    for ln in range(start_1 - 1, start_1 - 1 + count):
                        res[cur_file].add(ln)
    return res


def extract_file_probes(
    rel_path: str,
    src: str,
    changed_lines: set[int] | None = None,
    max_defs: int = 2,
    max_refs: int = 2,
) -> dict[str, list[dict[str, Any]]]:
    """
    Deterministically extract semantic probe positions purely from Rust source syntax
    (never peeking at LSP responses). Prioritizes recently changed lines and public items.
    """
    masked = mask_rust_comments_and_strings(src)
    raw_lines = src.splitlines()
    masked_lines = masked.splitlines()
    changed = changed_lines or set()

    def_candidates: list[tuple[int, int, int, str]] = []
    ref_candidates: list[tuple[int, int, int, str]] = []

    in_test_mod = False
    for ln, mline in enumerate(masked_lines):
        if re.search(r"\bmod\s+tests\b", mline):
            in_test_mod = True
        raw_line = raw_lines[ln] if ln < len(raw_lines) else ""
        near_changed = any((ln + d) in changed for d in range(-4, 5))
        in_changed = ln in changed

        m_def = DEF_DECL_RE.match(mline)
        if m_def:
            vis, kind, name = m_def.group(1), m_def.group(2), m_def.group(3)
            if name not in RUST_KEYWORDS and len(name) >= 3:
                score = 0
                if not in_test_mod:
                    score += 40
                if vis:
                    score += 20
                if kind in ("struct", "enum", "trait", "fn"):
                    score += 10
                if in_changed:
                    score += 50
                elif near_changed:
                    score += 25
                if name in COMMON_REF_SKIP:
                    score -= 60
                if name.startswith("test_"):
                    score -= 35
                col = utf16_col(raw_line, m_def.start(3))
                def_candidates.append((-score, ln, col, f"{kind} {name}"))

        # Skip `mod` / `use` lines for method calls, but qualified paths on non-declaration lines are great
        stripped = mline.lstrip()
        if stripped.startswith(("use ", "pub use ", "mod ", "pub mod ")):
            continue

        for m_q in QUAL_PATH_RE.finditer(mline):
            lhs, rhs = m_q.group(1), m_q.group(2)
            if rhs in RUST_KEYWORDS or lhs in ("self", "super") or len(rhs) < 2:
                continue
            score = 35
            if not in_test_mod:
                score += 25
            if in_changed:
                score += 50
            elif near_changed:
                score += 20
            if lhs[0].isupper():
                score += 15
            col = utf16_col(raw_line, m_q.start(2))
            ref_candidates.append((-score, ln, col, f"{lhs}::{rhs}"))

        for m_m in METHOD_CALL_RE.finditer(mline):
            mname = m_m.group(1)
            if mname in RUST_KEYWORDS or mname in ("unwrap", "expect", "clone", "to_string", "into"):
                continue
            score = 30
            if not in_test_mod:
                score += 25
            if in_changed:
                score += 45
            elif near_changed:
                score += 20
            col = utf16_col(raw_line, m_m.start(1))
            ref_candidates.append((-score, ln, col, f".{mname}()"))

        for m_t in TYPE_ANNOT_RE.finditer(mline):
            tname = m_t.group(1)
            if tname in ("Self", "Option", "Result", "Vec", "String", "Box", "Arc", "Some", "None", "Ok", "Err"):
                continue
            score = 25
            if not in_test_mod:
                score += 25
            if in_changed:
                score += 40
            elif near_changed:
                score += 15
            col = utf16_col(raw_line, m_t.start(1))
            ref_candidates.append((-score, ln, col, f"type {tname}"))

    def pick_spread(
        cands: list[tuple[int, int, int, str]], limit: int, exclude_lines: set[int] | None = None
    ) -> list[dict[str, Any]]:
        cands.sort(key=lambda x: (x[0], x[1], x[2]))
        chosen: list[dict[str, Any]] = []
        used_lines = set(exclude_lines or ())
        used_labels: set[str] = set()
        for _, ln, col, lbl in cands:
            if ln in used_lines or lbl in used_labels:
                continue
            used_lines.add(ln)
            used_labels.add(lbl)
            chosen.append({"rel_path": rel_path, "line": ln, "character": col, "label": lbl})
            if len(chosen) >= limit:
                break
        return chosen

    defs = pick_spread(def_candidates, max_defs)
    refs = pick_spread(ref_candidates, max_refs, exclude_lines={d["line"] for d in defs})
    return {"defs": defs, "refs": refs}


class ReplayLspClient:
    """Persistent unbuffered JSON-RPC / LSP 3.17 client with async stderr drain & panic detection."""

    def __init__(self, cmd: list[str], cwd: str, env: dict[str, str] | None = None):
        self.cmd = cmd
        self.proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        self.req_id = 0
        self._buf = bytearray()
        self.notifications: list[dict[str, Any]] = []
        self.stderr_lines: list[str] = []
        self._stderr_lock = threading.Lock()
        self._stderr_thread = threading.Thread(target=self._drain_stderr, daemon=True)
        self._stderr_thread.start()

    def _drain_stderr(self) -> None:
        assert self.proc.stderr is not None
        try:
            for raw in iter(self.proc.stderr.readline, b""):
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                with self._stderr_lock:
                    self.stderr_lines.append(line)
        except Exception:
            pass

    def get_stderr_lines(self) -> list[str]:
        with self._stderr_lock:
            return list(self.stderr_lines)

    def panic_count(self) -> int:
        lines = self.get_stderr_lines()
        return sum(
            1
            for ln in lines
            if "panicked at" in ln or "recovered from panic" in ln
        )

    def is_alive(self) -> bool:
        return self.proc.poll() is None

    def send(self, obj: dict[str, Any]) -> None:
        assert self.proc.stdin is not None
        body = json.dumps(obj).encode("utf-8")
        self.proc.stdin.write(f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body)
        self.proc.stdin.flush()

    def _fill(self, deadline: float) -> None:
        assert self.proc.stdout is not None
        fd = self.proc.stdout.fileno()
        rem = max(0.02, deadline - time.time())
        r, _, _ = select.select([fd], [], [], rem)
        if not r:
            raise TimeoutError(f"LSP recv timed out ({self.cmd[0]})")
        chunk = os.read(fd, 65536)
        if not chunk:
            err_tail = "\n".join(self.get_stderr_lines()[-10:])
            raise EOFError(f"LSP stdout closed (rc={self.proc.poll()}): {err_tail}")
        self._buf.extend(chunk)

    def recv(self, timeout: float = 60.0) -> dict[str, Any]:
        deadline = time.time() + timeout
        while True:
            sep = self._buf.find(b"\r\n\r\n")
            if sep >= 0:
                break
            self._fill(deadline)
        hdr_raw = bytes(self._buf[:sep]).decode("ascii")
        del self._buf[: sep + 4]
        headers: dict[str, str] = {}
        for line in hdr_raw.split("\r\n"):
            if ":" in line:
                k, v = line.split(":", 1)
                headers[k.lower().strip()] = v.strip()
        need = int(headers["content-length"])
        while len(self._buf) < need:
            self._fill(deadline)
        body = bytes(self._buf[:need])
        del self._buf[:need]
        return json.loads(body.decode("utf-8"))

    def _try_recv_nonblocking(self, wait_s: float = 0.0) -> dict[str, Any] | None:
        assert self.proc.stdout is not None
        if b"\r\n\r\n" in self._buf:
            return self.recv(timeout=1.0)
        fd = self.proc.stdout.fileno()
        r, _, _ = select.select([fd], [], [], wait_s)
        if not r:
            return None
        return self.recv(timeout=5.0)

    def _handle_incoming(self, msg: dict[str, Any]) -> None:
        if "method" in msg and "id" in msg:
            # Respond to server-initiated requests (workDoneProgress/create, registerCapability)
            self.send({"jsonrpc": "2.0", "id": msg["id"], "result": None})
            return
        self.notifications.append(msg)

    def drain_notifications(self, wait_s: float = 0.01) -> None:
        """Consume any already-buffered notifications so subsequent progress waits stay synchronized."""
        self.notifications.clear()
        while True:
            msg = self._try_recv_nonblocking(wait_s=wait_s)
            if msg is None:
                break
            self._handle_incoming(msg)
            wait_s = 0.0
        self.notifications.clear()

    def request(self, method: str, params: Any, timeout: float = 60.0) -> tuple[dict[str, Any], float]:
        self.req_id += 1
        my_id = self.req_id
        t0 = time.perf_counter()
        self.send({"jsonrpc": "2.0", "id": my_id, "method": method, "params": params})
        while True:
            msg = self.recv(timeout=timeout)
            if msg.get("id") == my_id and "method" not in msg:
                return msg, (time.perf_counter() - t0) * 1000.0
            self._handle_incoming(msg)

    def notify(self, method: str, params: Any) -> None:
        self.send({"jsonrpc": "2.0", "method": method, "params": params})

    def wait_progress_end(self, timeout: float = 60.0) -> tuple[bool, str]:
        """Wait for a `$/progress` `kind == 'end'` notification and return `(ok, message)`."""
        for i, n in enumerate(self.notifications):
            if (
                n.get("method") == "$/progress"
                and n.get("params", {}).get("value", {}).get("kind") == "end"
            ):
                val = self.notifications.pop(i).get("params", {}).get("value", {})
                return True, str(val.get("message", ""))
        deadline = time.time() + timeout
        while time.time() < deadline:
            msg = self.recv(timeout=max(0.1, deadline - time.time()))
            if "method" in msg and "id" in msg:
                self.send({"jsonrpc": "2.0", "id": msg["id"], "result": None})
                continue
            if (
                msg.get("method") == "$/progress"
                and msg.get("params", {}).get("value", {}).get("kind") == "end"
            ):
                val = msg.get("params", {}).get("value", {})
                return True, str(val.get("message", ""))
            self.notifications.append(msg)
        return False, "timeout"

    def close(self) -> int:
        try:
            if self.is_alive():
                self.request("shutdown", None, timeout=5.0)
                self.notify("exit", None)
                assert self.proc.stdin is not None
                self.proc.stdin.close()
        except Exception:
            pass
        try:
            rc = self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()
            rc = self.proc.wait()
        self._stderr_thread.join(timeout=1.0)
        return rc


def build_init_params(ws_real: str) -> dict[str, Any]:
    return {
        "processId": os.getpid(),
        "rootUri": file_uri(ws_real),
        "capabilities": {
            "workspace": {
                "didChangeWatchedFiles": {"dynamicRegistration": True},
            },
            "textDocument": {
                "definition": {"linkSupport": True},
                "hover": {"contentFormat": ["markdown", "plaintext"]},
                "documentSymbol": {"hierarchicalDocumentSymbolSupport": True},
            },
            "window": {
                "workDoneProgress": True,
            },
        },
    }


def classify_refresh_message(msg: str) -> str:
    if msg.startswith(("Refreshed ", "Ready ")):
        return "incremental"
    if msg.startswith("Indexed "):
        return "full"
    if msg.startswith(("Workspace-only", "Stale index")):
        return "degraded"
    if msg.startswith("Index error") or msg == "timeout":
        return "error"
    return "unknown"


# ---------------------------------------------------------------------------
# Strict Response Normalizers (Incremental vs Cold Parity)
# ---------------------------------------------------------------------------


def normalize_locations_strict(res: Any, ws_real: str) -> list[tuple[str, int, int]]:
    if not res:
        return []
    items = res if isinstance(res, list) else [res]
    out: set[tuple[str, int, int]] = set()
    for it in items:
        if not isinstance(it, dict):
            continue
        if "targetUri" in it:
            uri = it["targetUri"]
            rng = it.get("targetSelectionRange") or it.get("targetRange") or {}
        else:
            uri = it.get("uri")
            rng = it.get("range") or {}
        if uri:
            start = rng.get("start") or {}
            out.add(
                (
                    rel_path_for_uri(uri, ws_real),
                    int(start.get("line", -1)),
                    int(start.get("character", -1)),
                )
            )
    return sorted(out)


def normalize_hover_strict(res: Any, ws_real: str) -> tuple[tuple[int, int, int, int] | None, str] | None:
    if not res or not isinstance(res, dict):
        return None
    contents = res.get("contents")
    if isinstance(contents, str):
        text = contents
    elif isinstance(contents, dict):
        text = str(contents.get("value", ""))
    elif isinstance(contents, list):
        parts = []
        for x in contents:
            if isinstance(x, str):
                parts.append(x)
            elif isinstance(x, dict):
                parts.append(str(x.get("value", "")))
        text = "\n".join(parts)
    else:
        text = ""
    text = text.replace(ws_real, "<WS>")
    text = "\n".join(line.rstrip() for line in text.strip().splitlines())
    if not text:
        return None
    rng = res.get("range")
    rng_tup = None
    if isinstance(rng, dict):
        s = rng.get("start") or {}
        e = rng.get("end") or {}
        rng_tup = (
            int(s.get("line", -1)),
            int(s.get("character", -1)),
            int(e.get("line", -1)),
            int(e.get("character", -1)),
        )
    return (rng_tup, text)


def normalize_doc_symbols_strict(res: Any) -> list[tuple[str, str, int, int, int, int, int, int]]:
    if not isinstance(res, list):
        return []
    out: list[tuple[str, str, int, int, int, int, int, int]] = []

    def walk(nodes: list[Any], parent: str) -> None:
        for n in nodes:
            if not isinstance(n, dict):
                continue
            name = str(n.get("name", ""))
            kind = int(n.get("kind", 0))
            if "range" in n:
                rng = n.get("range") or {}
                sel = n.get("selectionRange") or rng
            elif "location" in n and isinstance(n["location"], dict):
                rng = n["location"].get("range") or {}
                sel = rng
            else:
                rng = {}
                sel = {}
            rs = rng.get("start") or {}
            re_ = rng.get("end") or {}
            ss = sel.get("start") or {}
            out.append(
                (
                    parent,
                    name,
                    kind,
                    int(rs.get("line", -1)),
                    int(rs.get("character", -1)),
                    int(re_.get("line", -1)),
                    int(ss.get("line", -1)),
                    int(ss.get("character", -1)),
                )
            )
            children = n.get("children")
            if isinstance(children, list):
                next_parent = f"{parent}::{name}" if parent else name
                walk(children, next_parent)

    walk(res, "")
    out.sort()
    return out


def normalize_response(method: str, msg: dict[str, Any], ws_real: str) -> tuple[bool, Any, bool]:
    """
    Returns `(is_error, normalized_value, is_non_empty)`.
    """
    if "error" in msg and msg["error"] is not None:
        return True, {"error": msg["error"]}, True
    res = msg.get("result")
    if method in ("textDocument/definition", "textDocument/references"):
        norm = normalize_locations_strict(res, ws_real)
        return False, norm, bool(norm)
    if method == "textDocument/hover":
        norm = normalize_hover_strict(res, ws_real)
        return False, norm, norm is not None
    if method == "textDocument/documentSymbol":
        norm = normalize_doc_symbols_strict(res)
        return False, norm, bool(norm)
    return False, res, bool(res)


# ---------------------------------------------------------------------------
# Git Helpers (strictly operating on disposable clone or read-only inspection)
# ---------------------------------------------------------------------------


def git_out(cwd: str, args: list[str]) -> str:
    return subprocess.check_output(
        ["git"] + args, cwd=cwd, stdin=subprocess.DEVNULL, text=True, errors="replace"
    )


def git_blob_bytes(cwd: str, sha: str, rel_path: str) -> bytes:
    return subprocess.check_output(
        ["git", "cat-file", "blob", f"{sha}:{rel_path}"], cwd=cwd, stdin=subprocess.DEVNULL
    )


def apply_commit_diff_inplace(
    ws_real: str, prev_sha: str, next_sha: str
) -> list[tuple[str, str, str | None]]:
    """
    Apply the exact git diff `prev_sha..next_sha` to `ws_real` the way a real editor saves files:
      - Modified (`M`) files are overwritten in-place (`open(..., "wb")`) so parent directory
        mtime is preserved (just like VS Code/Neovim saving an existing file), allowing rsym's
        `<40 ms` `.rsym/plan.json` incremental publisher to run on `.rs`-only edits!
      - Added (`A`), Deleted (`D`), and Renamed (`R*`) files legitimately create/unlink
        directory entries, naturally triggering structural reindexing.
      - File modes (`100755` / `100644` / `120000` symlinks) are preserved accurately.
    """
    raw = subprocess.check_output(
        ["git", "diff", "--raw", "-M", "-z", prev_sha, next_sha],
        cwd=ws_real,
    )
    tokens = raw.split(b"\x00")
    i = 0
    applied: list[tuple[str, str, str | None]] = []

    def write_blob(rel: str, mode: str, create_parent: bool) -> None:
        abs_p = os.path.join(ws_real, rel)
        if create_parent:
            os.makedirs(os.path.dirname(abs_p), exist_ok=True)
        data = git_blob_bytes(ws_real, next_sha, rel)
        if mode == "120000":
            if os.path.lexists(abs_p):
                os.unlink(abs_p)
            os.symlink(data.decode("utf-8", errors="replace"), abs_p)
            return
        if os.path.islink(abs_p):
            os.unlink(abs_p)
        with open(abs_p, "wb") as f:
            f.write(data)
        if mode == "100755":
            os.chmod(abs_p, 0o755)
        elif mode == "100644" and os.access(abs_p, os.X_OK):
            os.chmod(abs_p, 0o644)

    while i < len(tokens) and tokens[i]:
        meta = tokens[i].decode("utf-8", errors="replace")
        i += 1
        # Format: ":old_mode new_mode old_sha new_sha status"
        parts = meta.lstrip(":").split()
        if len(parts) < 5:
            break
        new_mode = parts[1]
        st = parts[4]
        if st.startswith(("R", "C")):
            old_p = tokens[i].decode("utf-8", errors="replace")
            new_p = tokens[i + 1].decode("utf-8", errors="replace")
            i += 2
            if st.startswith("R"):
                old_abs = os.path.join(ws_real, old_p)
                if os.path.lexists(old_abs):
                    os.unlink(old_abs)
            write_blob(new_p, new_mode, create_parent=True)
            applied.append((st, old_p, new_p))
        else:
            p = tokens[i].decode("utf-8", errors="replace")
            i += 1
            abs_p = os.path.join(ws_real, p)
            if st == "D":
                if os.path.lexists(abs_p):
                    os.unlink(abs_p)
            elif st in ("A", "M", "T"):
                write_blob(p, new_mode, create_parent=(st == "A"))
            applied.append((st, p, None))
    return applied


def analyze_commit_diff(repo_dir: str, prev_sha: str, next_sha: str) -> dict[str, Any]:
    ns_lines = git_out(repo_dir, ["diff", "--name-status", "-M", prev_sha, next_sha]).splitlines()
    rs_modified: list[str] = []
    rs_added: list[str] = []
    rs_deleted: list[str] = []
    rs_renamed: list[tuple[str, str]] = []
    manifest_events: list[tuple[str, int]] = []  # (path, LSP FileChangeType: 1=Create, 2=Change, 3=Delete)
    other_events: list[tuple[str, int]] = []

    for line in ns_lines:
        if not line.strip():
            continue
        parts = line.split("\t")
        st = parts[0]
        if st.startswith("R") and len(parts) >= 3:
            old_p, new_p = parts[1], parts[2]
            if old_p.endswith(".rs") or new_p.endswith(".rs"):
                rs_renamed.append((old_p, new_p))
            elif os.path.basename(old_p) in MANIFEST_NAMES or os.path.basename(new_p) in MANIFEST_NAMES:
                manifest_events.append((old_p, 3))
                manifest_events.append((new_p, 1))
            else:
                other_events.append((new_p, 2))
            continue

        p = parts[-1]
        base = os.path.basename(p)
        if p.endswith(".rs"):
            if st == "A":
                rs_added.append(p)
            elif st == "D":
                rs_deleted.append(p)
            else:
                rs_modified.append(p)
        elif base in MANIFEST_NAMES:
            ev_type = 1 if st == "A" else (3 if st == "D" else 2)
            manifest_events.append((p, ev_type))
        else:
            ev_type = 1 if st == "A" else (3 if st == "D" else 2)
            other_events.append((p, ev_type))

    rs_diff_text = ""
    if rs_modified or rs_added or rs_renamed:
        rs_diff_text = git_out(repo_dir, ["diff", "-U0", prev_sha, next_sha, "--", "*.rs"])
    changed_lines = parse_changed_lines(rs_diff_text)

    if manifest_events:
        category = "manifest_structural"
    elif rs_added or rs_deleted or rs_renamed:
        category = "file_structural"
    elif not rs_modified:
        category = "non_rs"
    else:
        has_sig = any(
            SIG_DIFF_RE.match(ln)
            for ln in rs_diff_text.splitlines()
            if not ln.startswith(("+++", "---"))
        )
        category = "rs_sig_edit" if has_sig else "rs_body_only"

    return {
        "category": category,
        "rs_modified": rs_modified,
        "rs_added": rs_added,
        "rs_deleted": rs_deleted,
        "rs_renamed": rs_renamed,
        "manifest_events": manifest_events,
        "other_events": other_events,
        "changed_lines": changed_lines,
    }


def run_rsym_index(
    rsym_bin: str,
    manifest_path: str,
    world_path: str,
    cache_dir: str,
    cwd: str,
) -> tuple[float, dict[str, Any]]:
    os.makedirs(os.path.dirname(world_path), exist_ok=True)
    os.makedirs(cache_dir, exist_ok=True)
    t0 = time.perf_counter()
    p = subprocess.run(
        [
            rsym_bin,
            "--json",
            "index",
            "--manifest-path",
            manifest_path,
            "--world",
            world_path,
            "--cache-dir",
            cache_dir,
        ],
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
    )
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    if p.returncode != 0:
        raise RuntimeError(
            f"rsym index failed (rc={p.returncode}): stdout={p.stdout[:300]!r} stderr={p.stderr[:400]!r}"
        )
    data = json.loads(p.stdout).get("data", {})
    return wall_ms, data


def build_checkpoint_probes(
    ws_real: str,
    commit_sha: str,
    recent_rs_files: list[str],
    recent_changed_lines: dict[str, set[int]],
    max_files: int = 4,
) -> list[dict[str, Any]]:
    """
    Build deterministic semantic probes across up to `max_files` workspace `.rs` files
    (prioritizing files modified/added since the previous checkpoint, plus 1 cross-crate file).
    """
    existing_recent: list[str] = []
    seen: set[str] = set()
    for rel in recent_rs_files:
        if rel in seen or not rel.endswith(".rs"):
            continue
        abs_p = os.path.join(ws_real, rel)
        if os.path.isfile(abs_p):
            seen.add(rel)
            existing_recent.append(rel)

    # Prefer non-test src/ files first so probes test real library/binary crates + cross-crate callers
    def file_rank(rel: str) -> tuple[int, str]:
        is_src = 0 if ("/src/" in f"/{rel}" and "/tests/" not in f"/{rel}") else 1
        return (is_src, rel)

    existing_recent.sort(key=file_rank)
    selected = existing_recent[: max(1, max_files - 1)]

    # Discover all tracked workspace .rs files at `commit_sha` to add a cross-crate file
    all_rs = [
        p
        for p in git_out(ws_real, ["ls-tree", "-r", "--name-only", commit_sha]).splitlines()
        if p.endswith(".rs") and os.path.isfile(os.path.join(ws_real, p))
    ]
    selected_prefixes = {
        "/".join(p.split("/")[:2]) for p in selected if "/" in p
    }
    cross_crate_candidates = [
        p
        for p in all_rs
        if p not in selected
        and "/src/" in f"/{p}"
        and "/tests/" not in f"/{p}"
        and ("/".join(p.split("/")[:2]) not in selected_prefixes)
    ]
    cross_crate_candidates.sort(key=lambda p: (0 if p.endswith(("main.rs", "lib.rs")) else 1, p))
    for p in cross_crate_candidates:
        if len(selected) >= max_files:
            break
        selected.append(p)
        selected_prefixes.add("/".join(p.split("/")[:2]))

    if len(selected) < max_files:
        for p in sorted(all_rs, key=file_rank):
            if p not in selected:
                selected.append(p)
            if len(selected) >= max_files:
                break

    probes: list[dict[str, Any]] = []
    for rel in selected:
        abs_p = os.path.join(ws_real, rel)
        try:
            with open(abs_p, "r", encoding="utf-8", errors="replace") as f:
                src = f.read()
        except OSError:
            continue
        uri = file_uri(abs_p)
        probes.append(
            {
                "method": "textDocument/documentSymbol",
                "params": {"textDocument": {"uri": uri}},
                "rel_path": rel,
                "line": 0,
                "character": 0,
                "label": f"documentSymbol {rel}",
            }
        )
        extracted = extract_file_probes(
            rel,
            src,
            changed_lines=recent_changed_lines.get(rel),
            max_defs=2,
            max_refs=2,
        )
        for site in extracted["refs"]:
            probes.append(
                {
                    "method": "textDocument/definition",
                    "params": {
                        "textDocument": {"uri": uri},
                        "position": {"line": site["line"], "character": site["character"]},
                    },
                    "rel_path": rel,
                    "line": site["line"],
                    "character": site["character"],
                    "label": f"def {rel}:{site['line']+1} ({site['label']})",
                }
            )
        hover_sites = extracted["defs"][:1] + extracted["refs"][:1]
        for site in hover_sites:
            probes.append(
                {
                    "method": "textDocument/hover",
                    "params": {
                        "textDocument": {"uri": uri},
                        "position": {"line": site["line"], "character": site["character"]},
                    },
                    "rel_path": rel,
                    "line": site["line"],
                    "character": site["character"],
                    "label": f"hover {rel}:{site['line']+1} ({site['label']})",
                }
            )
        for site in extracted["defs"][:2]:
            probes.append(
                {
                    "method": "textDocument/references",
                    "params": {
                        "textDocument": {"uri": uri},
                        "position": {"line": site["line"], "character": site["character"]},
                        "context": {"includeDeclaration": True},
                    },
                    "rel_path": rel,
                    "line": site["line"],
                    "character": site["character"],
                    "label": f"refs {rel}:{site['line']+1} ({site['label']})",
                }
            )
    return probes


def run_checkpoint_parity(
    step: int,
    commit_short: str,
    subject: str,
    ws_real: str,
    inc_client: ReplayLspClient,
    probes: list[dict[str, Any]],
    rsym_bin: str,
    lsp_bin: str,
    cold_root_dir: str,
    cold_cas_dir: str,
    query_latencies: list[float],
) -> tuple[dict[str, Any], int]:
    """
    Execute `probes` on the live incremental `rsym-lsp` FIRST, then build a completely
    isolated fresh cold index in `cold_root_dir` (never touching `<ws>/.rsym/`) and run
    the exact same probes on a fresh cold `rsym-lsp`. Returns `(checkpoint_dict, lsp_errors_delta)`.
    """
    lsp_errors = 0

    # 1. Query live incremental LSP FIRST (before cold index even exists!)
    inc_results: list[tuple[bool, Any, bool]] = []
    for pr in probes:
        msg, ms = inc_client.request(pr["method"], pr["params"], timeout=60.0)
        query_latencies.append(ms)
        is_err, norm, non_empty = normalize_response(pr["method"], msg, ws_real)
        if is_err:
            lsp_errors += 1
        inc_results.append((is_err, norm, non_empty))

    # 2. Fresh isolated cold index + fresh cold LSP on the exact same disk snapshot
    step_cold_dir = os.path.join(cold_root_dir, f"step_{step}_{commit_short}")
    cold_world_path = os.path.join(step_cold_dir, "world.ridx")
    manifest_path = os.path.join(ws_real, "Cargo.toml")
    cold_index_ms, _ = run_rsym_index(
        rsym_bin, manifest_path, cold_world_path, cold_cas_dir, cwd=ws_real
    )

    cold_client = ReplayLspClient(
        [
            lsp_bin,
            "--manifest-path",
            manifest_path,
            "--world",
            cold_world_path,
            "--cache-dir",
            cold_cas_dir,
            "--no-diagnostics",
        ],
        cwd=ws_real,
    )
    cold_results: list[tuple[bool, Any, bool]] = []
    try:
        cold_client.request("initialize", build_init_params(ws_real), timeout=60.0)
        cold_client.notify("initialized", {})
        ok_ready, ready_msg = cold_client.wait_progress_end(timeout=60.0)
        if not ok_ready:
            raise RuntimeError(f"cold LSP did not reach ready: {ready_msg}")

        for pr in probes:
            msg, _ = cold_client.request(pr["method"], pr["params"], timeout=60.0)
            is_err, norm, non_empty = normalize_response(pr["method"], msg, ws_real)
            if is_err:
                lsp_errors += 1
            cold_results.append((is_err, norm, non_empty))
    finally:
        cold_client.close()
        shutil.rmtree(step_cold_dir, ignore_errors=True)

    # 3. Strict comparison
    by_method: dict[str, dict[str, int]] = defaultdict(
        lambda: {"checked": 0, "matched": 0, "non_empty": 0, "non_empty_matched": 0}
    )
    checked = 0
    matched = 0
    non_empty_checked = 0
    non_empty_matched = 0
    mismatches: list[dict[str, Any]] = []

    for pr, (i_err, i_val, i_ne), (c_err, c_val, c_ne) in zip(
        probes, inc_results, cold_results
    ):
        m = pr["method"]
        checked += 1
        by_method[m]["checked"] += 1
        any_ne = i_ne or c_ne
        if any_ne:
            non_empty_checked += 1
            by_method[m]["non_empty"] += 1
        same = (not i_err) and (not c_err) and (i_val == c_val)
        if same:
            matched += 1
            by_method[m]["matched"] += 1
            if any_ne:
                non_empty_matched += 1
                by_method[m]["non_empty_matched"] += 1
        else:
            mismatches.append(
                {
                    "step": step,
                    "commit": commit_short,
                    "method": m,
                    "label": pr["label"],
                    "rel_path": pr["rel_path"],
                    "line": pr["line"],
                    "character": pr["character"],
                    "inc_err": i_err,
                    "cold_err": c_err,
                    "inc_preview": repr(i_val)[:260],
                    "cold_preview": repr(c_val)[:260],
                }
            )

    pct = round((100.0 * matched / checked), 2) if checked else 0.0
    by_method_out = {}
    for m, d in sorted(by_method.items()):
        by_method_out[m] = {
            "checked": d["checked"],
            "matched": d["matched"],
            "pct": round(100.0 * d["matched"] / d["checked"], 2) if d["checked"] else 0.0,
            "non_empty": d["non_empty"],
        }

    return (
        {
            "step": step,
            "commit": commit_short,
            "subject": subject,
            "cold_index_ms": cold_index_ms,
            "checked": checked,
            "matched": matched,
            "pct": pct,
            "non_empty_checked": non_empty_checked,
            "non_empty_matched": non_empty_matched,
            "by_method": by_method_out,
            "mismatches": mismatches,
        },
        lsp_errors,
    )


def run_rs_body_edit_replay(
    ws_real: str,
    inc_client: ReplayLspClient,
    ensure_open: Any,
    send_change: Any,
    num_edits: int,
    rsym_bin: str,
    lsp_bin: str,
    cold_root_dir: str,
    cold_cas_dir: str,
    query_latencies: list[float],
    verbose: bool = False,
) -> dict[str, Any]:
    """
    Execute `num_edits` real in-place `.rs`-only function-body edits across workspace `.rs` files
    through the live `rsym-lsp` session (`didOpen`/`didChange` -> in-place write -> `didSave` ->
    `$/progress` end), measuring real `.rs`-only `didSave` P50/P95/max latency, incremental fast-path
    rate, and end-of-phase incremental-vs-cold semantic parity.
    """
    if num_edits <= 0:
        return {
            "count": 0,
            "latencies": [],
            "fast_path_count": 0,
            "full_fallback_count": 0,
            "degraded_or_failed": 0,
            "lsp_errors": 0,
            "checkpoint": None,
        }

    # Discover candidate non-#[macro_export] workspace .rs files with a clean function body anchor.
    fn_anchor_re = re.compile(
        r"^(?P<indent>[ \t]*)(?:pub(?:\([^)]*\))?[ \t]+)?(?:async[ \t]+)?fn[ \t]+([a-z_][a-z0-9_]*)\([^)]*\)[^{;\n]*\{\s*$"
    )
    targets: list[dict[str, Any]] = []
    for dirpath, dirnames, filenames in os.walk(ws_real):
        dirnames[:] = sorted(
            d for d in dirnames if d not in (".git", ".rsym", "target", "node_modules")
        )
        for fn in sorted(filenames):
            if not fn.endswith(".rs"):
                continue
            abs_p = os.path.join(dirpath, fn)
            rel_p = os.path.relpath(abs_p, ws_real).replace(os.sep, "/")
            try:
                src = open(abs_p, "r", encoding="utf-8", errors="replace").read()
            except OSError:
                continue
            # Skip files defining #[macro_export] (which intentionally trigger full rebuilds).
            if "macro_export" in src and "macro_rules!" in src:
                continue
            lines = src.splitlines(keepends=True)
            anchor_idx = None
            indent = "    "
            for idx, ln in enumerate(lines):
                m = fn_anchor_re.match(ln)
                if m:
                    # Avoid tiny 1-line or empty files; pick a real function header ending with `{`.
                    anchor_idx = idx
                    indent = m.group("indent") + "    "
                    break
            if anchor_idx is not None:
                targets.append(
                    {
                        "rel": rel_p,
                        "abs": abs_p,
                        "orig_lines": lines,
                        "anchor_idx": anchor_idx,
                        "indent": indent,
                    }
                )
            if len(targets) >= 16:
                break
        if len(targets) >= 16:
            break

    if not targets:
        return {
            "count": 0,
            "latencies": [],
            "fast_path_count": 0,
            "full_fallback_count": 0,
            "degraded_or_failed": 0,
            "lsp_errors": 0,
            "checkpoint": None,
        }

    latencies: list[float] = []
    fast_path_count = 0
    full_fallback_count = 0
    degraded_or_failed = 0
    lsp_errors = 0
    touched_rels: list[str] = []
    changed_lines_map: dict[str, set[int]] = defaultdict(set)

    print(
        f"  Running {num_edits} real .rs-only body-edit didSave cycles across "
        f"{len(targets)} workspace files..."
    )

    for i in range(1, num_edits + 1):
        tgt = targets[(i - 1) % len(targets)]
        rel = tgt["rel"]
        abs_p = tgt["abs"]
        orig_lines = tgt["orig_lines"]
        anchor_idx = tgt["anchor_idx"]
        indent = tgt["indent"]

        marker = f"{indent}let _rsym_body_edit_tick: usize = {i}; let _ = _rsym_body_edit_tick;\n"
        new_lines = orig_lines[: anchor_idx + 1] + [marker] + orig_lines[anchor_idx + 1 :]
        new_src = "".join(new_lines)

        ensure_open(rel, "".join(orig_lines))
        send_change(rel, new_src)

        st_before = os.stat(abs_p)
        with open(abs_p, "wb") as f:
            f.write(new_src.encode("utf-8"))
        st_after = os.stat(abs_p)
        if (st_after.st_size, st_after.st_mtime_ns) == (st_before.st_size, st_before.st_mtime_ns):
            os.utime(abs_p, ns=(st_after.st_atime_ns, st_before.st_mtime_ns + 1_000_000))

        inc_client.drain_notifications(wait_s=0.0)
        t0 = time.perf_counter()
        inc_client.notify(
            "textDocument/didSave",
            {"textDocument": {"uri": file_uri(abs_p)}},
        )
        ok_end, refresh_msg = inc_client.wait_progress_end(timeout=60.0)
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        mode = classify_refresh_message(refresh_msg)
        latencies.append(ms)
        if mode == "incremental":
            fast_path_count += 1
        elif mode == "full":
            full_fallback_count += 1
        if not ok_end or mode in ("degraded", "error"):
            degraded_or_failed += 1
        if rel not in touched_rels:
            touched_rels.append(rel)
        changed_lines_map[rel].add(anchor_idx + 2)

        if verbose and (i % 50 == 0 or i == num_edits):
            print(f"    [body-edit {i:3d}/{num_edits}] {rel} -> {ms:.2f}ms ({mode})")

    # Verify incremental == cold semantic parity on the body-edited files!
    probes = build_checkpoint_probes(
        ws_real, "HEAD", touched_rels[:4], changed_lines_map, max_files=4
    )
    cp, cp_err = run_checkpoint_parity(
        step=9000,
        commit_short="bodyedit",
        subject=f"{num_edits}x .rs-only body edits",
        ws_real=ws_real,
        inc_client=inc_client,
        probes=probes,
        rsym_bin=rsym_bin,
        lsp_bin=lsp_bin,
        cold_root_dir=cold_root_dir,
        cold_cas_dir=cold_cas_dir,
        query_latencies=query_latencies,
    )
    lsp_errors += cp_err
    print(
        f"  Body-edit replay ({num_edits} edits): P50={percentile(latencies, 50)}ms | "
        f"P95={percentile(latencies, 95)}ms | max={max(latencies):.2f}ms | "
        f"fast_path={fast_path_count}/{num_edits} | parity={cp['pct']:.1f}% ({cp['matched']}/{cp['checked']})"
    )
    return {
        "count": len(latencies),
        "latencies": latencies,
        "fast_path_count": fast_path_count,
        "full_fallback_count": full_fallback_count,
        "degraded_or_failed": degraded_or_failed,
        "lsp_errors": lsp_errors,
        "checkpoint": cp,
    }


def run_replay(args: argparse.Namespace) -> dict[str, Any]:
    t_all = time.perf_counter()
    bin_dir = os.path.abspath(args.bin_dir)
    rsym_bin = os.path.join(bin_dir, "rsym")
    lsp_bin = os.path.join(bin_dir, "rsym-lsp")
    if not os.path.isfile(rsym_bin) or not os.path.isfile(lsp_bin):
        sys.exit(f"Missing rsym / rsym-lsp binaries in {bin_dir}")

    repo_real = os.path.realpath(args.repo)
    if not os.path.isdir(os.path.join(repo_real, ".git")) and not os.path.isfile(
        os.path.join(repo_real, ".git")
    ):
        sys.exit(f"--repo is not a git repository: {repo_real}")

    repo_name = os.path.basename(repo_real)
    head_sha = git_out(repo_real, ["rev-parse", args.head]).strip()
    all_first_parent = git_out(
        repo_real, ["rev-list", "--first-parent", "--reverse", head_sha]
    ).splitlines()
    if len(all_first_parent) < 2:
        sys.exit(f"Repository {repo_real} needs at least 2 commits for git replay")

    commits_to_replay = min(args.commits, len(all_first_parent) - 1)
    start_idx = len(all_first_parent) - 1 - commits_to_replay
    base_sha = all_first_parent[start_idx]
    replay_shas = all_first_parent[start_idx + 1 :]

    rsym_git_rev = "unknown"
    try:
        rsym_git_rev = git_out(REPO_ROOT, ["rev-parse", "--short", "HEAD"]).strip()
    except Exception:
        pass

    tmp_root = os.path.realpath(tempfile.mkdtemp(prefix="rsym_git_replay_", dir="/tmp"))
    ws_dir = os.path.join(tmp_root, "repo")
    inc_cas_dir = os.path.join(tmp_root, "inc_cas_shards")
    cold_cas_dir = os.path.join(tmp_root, "cold_cas_shards")
    cold_root_dir = os.path.join(tmp_root, "cold_checkpoints")
    os.makedirs(inc_cas_dir, exist_ok=True)
    os.makedirs(cold_cas_dir, exist_ok=True)
    os.makedirs(cold_root_dir, exist_ok=True)

    inc_client: ReplayLspClient | None = None

    try:
        print(
            f"=== rsym Git Replay ({repo_name}: {base_sha[:7]}..{head_sha[:7]}, "
            f"{commits_to_replay} commits, checkpoint every {args.checkpoint_every}) ==="
        )
        # 1. Disposable isolated clone (never touches source repo, no hardlinks)
        subprocess.check_call(
            ["git", "clone", "--no-hardlinks", "--quiet", repo_real, ws_dir]
        )
        subprocess.check_call(
            ["git", "checkout", "--detach", "--force", "--quiet", base_sha],
            cwd=ws_dir,
        )
        ws_real = os.path.realpath(ws_dir)
        manifest_path = os.path.join(ws_real, "Cargo.toml")
        world_path = os.path.join(ws_real, ".rsym", "world.ridx")

        # 2. Cold initial index at base_sha
        cold_initial_ms, init_idx_data = run_rsym_index(
            rsym_bin, manifest_path, world_path, inc_cas_dir, cwd=ws_real
        )
        print(
            f"  base {base_sha[:7]} cold index: {cold_initial_ms:.1f} ms "
            f"({init_idx_data.get('crates_total', '?')} crates, {init_idx_data.get('defs', '?')} defs)"
        )

        # 3. Launch single persistent rsym-lsp session
        inc_client = ReplayLspClient(
            [
                lsp_bin,
                "--manifest-path",
                manifest_path,
                "--world",
                world_path,
                "--cache-dir",
                inc_cas_dir,
                "--no-diagnostics",
            ],
            cwd=ws_real,
        )
        init_resp, init_ms = inc_client.request(
            "initialize", build_init_params(ws_real), timeout=60.0
        )
        inc_client.notify("initialized", {})
        ok_ready, ready_msg = inc_client.wait_progress_end(timeout=60.0)
        if not ok_ready:
            raise RuntimeError(f"incremental LSP failed to become ready: {ready_msg}")

        mem_init = measure_pid_memory(inc_client.proc.pid)
        init_phys_mb = mem_init.get("phys_footprint_mb", 0.0)
        max_phys_mb = init_phys_mb
        max_rss_mb = mem_init.get("ps_rss_mb", 0.0)
        print(
            f"  LSP ready in {init_ms:.1f} ms ({ready_msg}) | "
            f"init phys={init_phys_mb:.2f} MiB, rss={max_rss_mb:.2f} MiB"
        )

        # Track open editor buffers (LRU bounded to 16 open docs like a real IDE)
        open_docs: OrderedDict[str, int] = OrderedDict()
        MAX_OPEN_DOCS = 16

        def ensure_open(rel: str, text: str) -> int:
            assert inc_client is not None
            abs_p = os.path.join(ws_real, rel)
            if rel in open_docs:
                open_docs.move_to_end(rel)
                return open_docs[rel]
            while len(open_docs) >= MAX_OPEN_DOCS:
                evict_rel, _ = open_docs.popitem(last=False)
                evict_abs = os.path.join(ws_real, evict_rel)
                inc_client.notify(
                    "textDocument/didClose",
                    {"textDocument": {"uri": file_uri(evict_abs)}},
                )
            open_docs[rel] = 1
            inc_client.notify(
                "textDocument/didOpen",
                {
                    "textDocument": {
                        "uri": file_uri(abs_p),
                        "languageId": "rust",
                        "version": 1,
                        "text": text,
                    }
                },
            )
            return 1

        def send_change(rel: str, new_text: str) -> None:
            assert inc_client is not None
            abs_p = os.path.join(ws_real, rel)
            ver = open_docs.get(rel, 1) + 1
            open_docs[rel] = ver
            open_docs.move_to_end(rel)
            inc_client.notify(
                "textDocument/didChange",
                {
                    "textDocument": {"uri": file_uri(abs_p), "version": ver},
                    "contentChanges": [{"text": new_text}],
                },
            )

        def close_if_open(rel: str) -> None:
            assert inc_client is not None
            if rel in open_docs:
                open_docs.pop(rel, None)
                abs_p = os.path.join(ws_real, rel)
                inc_client.notify(
                    "textDocument/didClose",
                    {"textDocument": {"uri": file_uri(abs_p)}},
                )

        # Metrics accumulators
        crashes = 0
        lsp_errors = 0
        degraded_or_failed = 0
        if "error" in init_resp and init_resp["error"] is not None:
            lsp_errors += 1

        rs_only_latencies: list[float] = []
        rs_body_latencies: list[float] = []
        rs_sig_latencies: list[float] = []
        incremental_fast_path_latencies: list[float] = []
        structural_latencies: list[float] = []
        query_latencies: list[float] = []
        dirty_overlay_latencies: list[float] = []

        dirty_overlay_probes = 0
        dirty_overlay_errors = 0
        incremental_fast_path_count = 0
        full_fallback_count = 0
        rs_only_fast_path_count = 0
        rs_only_full_fallback_count = 0
        structural_fast_path_count = 0
        structural_full_fallback_count = 0
        rs_only_full_fallback_macro_heuristic = 0

        cat_counts: dict[str, int] = defaultdict(int)
        per_commit: list[dict[str, Any]] = []
        checkpoints: list[dict[str, Any]] = []
        all_mismatches: list[dict[str, Any]] = []
        agg_by_method: dict[str, dict[str, int]] = defaultdict(
            lambda: {"checked": 0, "matched": 0, "non_empty": 0}
        )
        total_cons_checked = 0
        total_cons_matched = 0
        total_cons_ne_checked = 0
        total_cons_ne_matched = 0

        recent_rs_files: list[str] = []
        recent_changed_lines: dict[str, set[int]] = defaultdict(set)

        prev_sha = base_sha

        for step, sha in enumerate(replay_shas, start=1):
            commit_short = sha[:7]
            subject = git_out(ws_real, ["show", "-s", "--format=%s", sha]).strip()
            diff_info = analyze_commit_diff(ws_real, prev_sha, sha)
            category = diff_info["category"]
            cat_counts[category] += 1

            rs_mod: list[str] = diff_info["rs_modified"]
            rs_add: list[str] = diff_info["rs_added"]
            rs_del: list[str] = diff_info["rs_deleted"]
            rs_ren: list[tuple[str, str]] = diff_info["rs_renamed"]
            manifest_evs: list[tuple[str, int]] = diff_info["manifest_events"]
            other_evs: list[tuple[str, int]] = diff_info["other_events"]
            changed_lines_map: dict[str, set[int]] = diff_info["changed_lines"]

            for rel in rs_mod + rs_add + [new_p for _, new_p in rs_ren if new_p.endswith(".rs")]:
                recent_rs_files.append(rel)
            for rel, lns in changed_lines_map.items():
                recent_changed_lines[rel].update(lns)

            # --- Phase A: Live unsaved edits (`didOpen` -> `didChange` -> `DirtyOverlay` probe) ---
            step_dirty_probes = 0
            step_dirty_errors = 0
            if rs_mod:
                for rel in rs_mod:
                    abs_p = os.path.join(ws_real, rel)
                    if os.path.isfile(abs_p):
                        with open(abs_p, "rb") as f:
                            old_text = f.read().decode("utf-8", errors="replace")
                        ensure_open(rel, old_text)
                        new_text = git_blob_bytes(ws_real, sha, rel).decode(
                            "utf-8", errors="replace"
                        )
                        send_change(rel, new_text)

                # Probe DirtyOverlay on the first modified .rs file BEFORE saving to disk!
                probe_rel = rs_mod[0]
                probe_abs = os.path.join(ws_real, probe_rel)
                probe_uri = file_uri(probe_abs)
                new_src = git_blob_bytes(ws_real, sha, probe_rel).decode(
                    "utf-8", errors="replace"
                )
                msg, ms = inc_client.request(
                    "textDocument/documentSymbol",
                    {"textDocument": {"uri": probe_uri}},
                    timeout=30.0,
                )
                dirty_overlay_latencies.append(ms)
                dirty_overlay_probes += 1
                step_dirty_probes += 1
                if "error" in msg and msg["error"] is not None:
                    dirty_overlay_errors += 1
                    step_dirty_errors += 1
                    lsp_errors += 1

                ext = extract_file_probes(
                    probe_rel,
                    new_src,
                    changed_lines=changed_lines_map.get(probe_rel),
                    max_defs=1,
                    max_refs=1,
                )
                h_site = (ext["refs"] or ext["defs"])[:1]
                if h_site:
                    s = h_site[0]
                    msg_h, ms_h = inc_client.request(
                        "textDocument/hover",
                        {
                            "textDocument": {"uri": probe_uri},
                            "position": {"line": s["line"], "character": s["character"]},
                        },
                        timeout=30.0,
                    )
                    dirty_overlay_latencies.append(ms_h)
                    dirty_overlay_probes += 1
                    step_dirty_probes += 1
                    if "error" in msg_h and msg_h["error"] is not None:
                        dirty_overlay_errors += 1
                        step_dirty_errors += 1
                        lsp_errors += 1

            # --- Phase B: Write commit to disk & trigger incremental/structural refresh ---
            time.sleep(0.025)
            prev_stats: dict[str, tuple[int, int]] = {}
            for rel in rs_mod:
                abs_p = os.path.join(ws_real, rel)
                if os.path.isfile(abs_p):
                    st = os.stat(abs_p)
                    prev_stats[rel] = (st.st_size, st.st_mtime_ns)

            apply_commit_diff_inplace(ws_real, prev_sha, sha)

            # Ensure distinct mtime on coarse filesystems if byte length happened to stay identical
            for rel, old_sig in prev_stats.items():
                abs_p = os.path.join(ws_real, rel)
                if os.path.isfile(abs_p):
                    st = os.stat(abs_p)
                    if (st.st_size, st.st_mtime_ns) == old_sig:
                        os.utime(abs_p, None)

            for rel in rs_del:
                close_if_open(rel)
            for old_p, _ in rs_ren:
                if old_p.endswith(".rs"):
                    close_if_open(old_p)

            # Drain any stray prior notifications before firing save/watch trigger
            inc_client.drain_notifications(wait_s=0.005)

            trigger_kind = "none"
            refresh_ms: float | None = None
            refresh_mode = "none"
            refresh_msg = ""

            if category in ("rs_body_only", "rs_sig_edit"):
                trigger_kind = "didSave"
                primary_abs = os.path.join(ws_real, rs_mod[0])
                t0 = time.perf_counter()
                inc_client.notify(
                    "textDocument/didSave",
                    {"textDocument": {"uri": file_uri(primary_abs)}},
                )
                ok_end, refresh_msg = inc_client.wait_progress_end(timeout=60.0)
                refresh_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                refresh_mode = classify_refresh_message(refresh_msg)
                rs_only_latencies.append(refresh_ms)
                if category == "rs_body_only":
                    rs_body_latencies.append(refresh_ms)
                else:
                    rs_sig_latencies.append(refresh_ms)
                if refresh_mode == "incremental":
                    incremental_fast_path_count += 1
                    rs_only_fast_path_count += 1
                    incremental_fast_path_latencies.append(refresh_ms)
                elif refresh_mode == "full":
                    full_fallback_count += 1
                    rs_only_full_fallback_count += 1
                    # Detect whether any modified .rs file tripped `plan.rs`'s substring heuristic
                    # (`src.contains("macro_export") && src.contains("macro_rules!")`).
                    for rel in rs_mod:
                        abs_m = os.path.join(ws_real, rel)
                        try:
                            txt = open(abs_m, "r", encoding="utf-8", errors="replace").read()
                            if "macro_export" in txt and "macro_rules!" in txt:
                                rs_only_full_fallback_macro_heuristic += 1
                                break
                        except OSError:
                            pass
                if not ok_end or refresh_mode in ("degraded", "error"):
                    degraded_or_failed += 1

            elif category in ("file_structural", "manifest_structural"):
                trigger_kind = "didChangeWatchedFiles"
                changes: list[dict[str, Any]] = []
                for rel in rs_mod:
                    changes.append({"uri": file_uri(os.path.join(ws_real, rel)), "type": 2})
                for rel in rs_add:
                    changes.append({"uri": file_uri(os.path.join(ws_real, rel)), "type": 1})
                for rel in rs_del:
                    changes.append({"uri": file_uri(os.path.join(ws_real, rel)), "type": 3})
                for old_p, new_p in rs_ren:
                    if old_p.endswith(".rs"):
                        changes.append({"uri": file_uri(os.path.join(ws_real, old_p)), "type": 3})
                    if new_p.endswith(".rs"):
                        changes.append({"uri": file_uri(os.path.join(ws_real, new_p)), "type": 1})
                for rel, ev_type in manifest_evs:
                    changes.append({"uri": file_uri(os.path.join(ws_real, rel)), "type": ev_type})

                t0 = time.perf_counter()
                inc_client.notify("workspace/didChangeWatchedFiles", {"changes": changes})
                ok_end, refresh_msg = inc_client.wait_progress_end(timeout=90.0)
                refresh_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                refresh_mode = classify_refresh_message(refresh_msg)
                structural_latencies.append(refresh_ms)
                if refresh_mode == "incremental":
                    incremental_fast_path_count += 1
                    structural_fast_path_count += 1
                elif refresh_mode == "full":
                    full_fallback_count += 1
                    structural_full_fallback_count += 1
                if not ok_end or refresh_mode in ("degraded", "error"):
                    degraded_or_failed += 1

            else:
                # Non-.rs commit: send watched-files notification; server must cleanly ignore it
                trigger_kind = "didChangeWatchedFiles_noop"
                if other_evs:
                    inc_client.notify(
                        "workspace/didChangeWatchedFiles",
                        {
                            "changes": [
                                {"uri": file_uri(os.path.join(ws_real, rel)), "type": ev_type}
                                for rel, ev_type in other_evs[:8]
                            ]
                        },
                    )
                refresh_mode = "none"
                refresh_msg = "non-rs ignored"

            # --- Phase C: Post-save live sanity query + memory sample ---
            step_post_queries = 0
            step_query_errors = 0
            touched_existing = [
                rel
                for rel in (rs_mod + rs_add + [np for _, np in rs_ren if np.endswith(".rs")])
                if os.path.isfile(os.path.join(ws_real, rel))
            ]
            if touched_existing:
                q_rel = touched_existing[0]
                q_abs = os.path.join(ws_real, q_rel)
                q_uri = file_uri(q_abs)
                msg_ds, ms_ds = inc_client.request(
                    "textDocument/documentSymbol",
                    {"textDocument": {"uri": q_uri}},
                    timeout=30.0,
                )
                query_latencies.append(ms_ds)
                step_post_queries += 1
                if "error" in msg_ds and msg_ds["error"] is not None:
                    step_query_errors += 1
                    lsp_errors += 1
            else:
                msg_ws, ms_ws = inc_client.request(
                    "workspace/symbol", {"query": "NavEngine"}, timeout=30.0
                )
                query_latencies.append(ms_ws)
                step_post_queries += 1
                if "error" in msg_ws and msg_ws["error"] is not None:
                    step_query_errors += 1
                    lsp_errors += 1

            if not inc_client.is_alive():
                crashes += 1
                raise RuntimeError(f"rsym-lsp crashed on step {step} ({commit_short})")

            mem_step = measure_pid_memory(inc_client.proc.pid)
            phys_mb = mem_step.get("phys_footprint_mb", 0.0)
            rss_mb = mem_step.get("ps_rss_mb", 0.0)
            max_phys_mb = max(max_phys_mb, phys_mb)
            max_rss_mb = max(max_rss_mb, rss_mb)

            # --- Phase D: Periodic Incremental vs Cold Parity Checkpoint ---
            is_checkpoint = (step % args.checkpoint_every == 0) or (step == commits_to_replay)
            checkpoint_pct: float | None = None
            if is_checkpoint:
                # Sync `.git/index` only (never touches working-tree files/dir mtimes)
                # and assert 100% byte-for-byte fidelity with real git commit `sha`.
                subprocess.check_call(["git", "read-tree", sha], cwd=ws_real)
                subprocess.check_call(["git", "diff", "--quiet", sha], cwd=ws_real)
                probes = build_checkpoint_probes(
                    ws_real, sha, recent_rs_files, recent_changed_lines, max_files=4
                )
                cp, cp_err = run_checkpoint_parity(
                    step=step,
                    commit_short=commit_short,
                    subject=subject,
                    ws_real=ws_real,
                    inc_client=inc_client,
                    probes=probes,
                    rsym_bin=rsym_bin,
                    lsp_bin=lsp_bin,
                    cold_root_dir=cold_root_dir,
                    cold_cas_dir=cold_cas_dir,
                    query_latencies=query_latencies,
                )
                lsp_errors += cp_err
                checkpoints.append(cp)
                checkpoint_pct = cp["pct"]
                total_cons_checked += cp["checked"]
                total_cons_matched += cp["matched"]
                total_cons_ne_checked += cp["non_empty_checked"]
                total_cons_ne_matched += cp["non_empty_matched"]
                all_mismatches.extend(cp["mismatches"])
                for m, d in cp["by_method"].items():
                    agg_by_method[m]["checked"] += d["checked"]
                    agg_by_method[m]["matched"] += d["matched"]
                    agg_by_method[m]["non_empty"] += d["non_empty"]

                recent_rs_files.clear()
                recent_changed_lines.clear()

                mem_post_cp = measure_pid_memory(inc_client.proc.pid)
                phys_mb = mem_post_cp.get("phys_footprint_mb", phys_mb)
                rss_mb = mem_post_cp.get("ps_rss_mb", rss_mb)
                max_phys_mb = max(max_phys_mb, phys_mb)
                max_rss_mb = max(max_rss_mb, rss_mb)

            per_commit.append(
                {
                    "step": step,
                    "commit": commit_short,
                    "subject": subject[:100],
                    "category": category,
                    "rs_modified": len(rs_mod),
                    "rs_added": len(rs_add),
                    "rs_deleted": len(rs_del),
                    "rs_renamed": len(rs_ren),
                    "manifest_changed": len(manifest_evs),
                    "trigger": trigger_kind,
                    "refresh_ms": refresh_ms,
                    "refresh_mode": refresh_mode,
                    "refresh_message": refresh_msg,
                    "dirty_probes": step_dirty_probes,
                    "dirty_errors": step_dirty_errors,
                    "post_queries": step_post_queries,
                    "query_errors": step_query_errors,
                    "phys_mb": phys_mb,
                    "rss_mb": rss_mb,
                    "checkpoint_pct": checkpoint_pct,
                }
            )

            if args.verbose or is_checkpoint or category in ("file_structural", "manifest_structural"):
                cp_str = f" | CP parity={checkpoint_pct:.1f}% ({checkpoints[-1]['matched']}/{checkpoints[-1]['checked']})" if checkpoint_pct is not None else ""
                ms_str = f"{refresh_ms:.1f}ms ({refresh_mode})" if refresh_ms is not None else "noop"
                print(
                    f"  [{step:2d}/{commits_to_replay}] {commit_short} {category:19s} "
                    f"refresh={ms_str:24s} phys={phys_mb:5.1f}MiB{cp_str}"
                )

            prev_sha = sha

        # --- Phase E: Synthetic `.rs`-only body-edit soak (tracked strictly separately from real commits!) ---
        real_cons_checked = total_cons_checked
        real_cons_matched = total_cons_matched
        body_edit_res = run_rs_body_edit_replay(
            ws_real=ws_real,
            inc_client=inc_client,
            ensure_open=ensure_open,
            send_change=send_change,
            num_edits=args.body_edits,
            rsym_bin=rsym_bin,
            lsp_bin=lsp_bin,
            cold_root_dir=cold_root_dir,
            cold_cas_dir=cold_cas_dir,
            query_latencies=query_latencies,
            verbose=args.verbose,
        )
        body_edit_latencies: list[float] = body_edit_res["latencies"]
        body_edit_cons_checked = 0
        body_edit_cons_matched = 0
        if body_edit_latencies:
            # Never blend synthetic `--body-edits` into real-commit `rs_only_latencies`,
            # `rs_body_latencies`, or real-commit fast-path/fallback counters!
            degraded_or_failed += body_edit_res["degraded_or_failed"]
            lsp_errors += body_edit_res["lsp_errors"]
            if body_edit_res["checkpoint"] is not None:
                cp = body_edit_res["checkpoint"]
                checkpoints.append(cp)
                body_edit_cons_checked = cp["checked"]
                body_edit_cons_matched = cp["matched"]
                total_cons_checked += cp["checked"]
                total_cons_matched += cp["matched"]
                total_cons_ne_checked += cp["non_empty_checked"]
                total_cons_ne_matched += cp["non_empty_matched"]
                all_mismatches.extend(cp["mismatches"])
                for m, d in cp["by_method"].items():
                    agg_by_method[m]["checked"] += d["checked"]
                    agg_by_method[m]["matched"] += d["matched"]
                    agg_by_method[m]["non_empty"] += d["non_empty"]

        # Count any caught panics reported to stderr as crashes
        crashes += inc_client.panic_count()

        final_mem = measure_pid_memory(inc_client.proc.pid)
        final_phys_mb = final_mem.get("phys_footprint_mb", 0.0)
        max_phys_mb = max(max_phys_mb, final_phys_mb)
        max_rss_mb = max(max_rss_mb, final_mem.get("ps_rss_mb", 0.0))

        # --- Optional 30s Idle Memory Reclaim Verification ---
        idle_phys_mb: float | None = None
        idle_rss_mb: float | None = None
        if args.include_idle:
            print(f"  Waiting {args.idle_wait:.1f}s for 30s idle memory reclaim...")
            inc_client.drain_notifications(wait_s=0.1)
            time.sleep(args.idle_wait)
            mem_idle = measure_pid_memory(inc_client.proc.pid)
            idle_phys_mb = mem_idle.get("phys_footprint_mb")
            idle_rss_mb = mem_idle.get("ps_rss_mb")
            print(
                f"  Post-idle memory: phys={idle_phys_mb} MiB, rss={idle_rss_mb} MiB"
            )

        rc = inc_client.close()
        if rc != 0:
            crashes += 1
        inc_client = None

        consistency_pct = (
            round(100.0 * total_cons_matched / total_cons_checked, 2)
            if total_cons_checked
            else None
        )
        real_consistency_pct = (
            round(100.0 * real_cons_matched / real_cons_checked, 2)
            if real_cons_checked
            else None
        )
        consistency_by_method = {
            m: {
                "checked": d["checked"],
                "matched": d["matched"],
                "pct": round(100.0 * d["matched"] / d["checked"], 2) if d["checked"] else None,
                "non_empty": d["non_empty"],
            }
            for m, d in sorted(agg_by_method.items())
        }

        # Strictly real-commit `.rs`-only `didSave` latency (never blended with synthetic edits)
        real_rs_p50 = percentile(rs_only_latencies, 50)
        real_rs_p95 = percentile(rs_only_latencies, 95)
        real_rs_max = round(max(rs_only_latencies), 2) if rs_only_latencies else None
        real_body_p50 = percentile(rs_body_latencies, 50)
        real_body_p95 = percentile(rs_body_latencies, 95)
        real_sig_p50 = percentile(rs_sig_latencies, 50)
        real_sig_p95 = percentile(rs_sig_latencies, 95)

        # Strictly synthetic `--body-edits` soak `didSave` latency
        soak_p50 = percentile(body_edit_latencies, 50)
        soak_p95 = percentile(body_edit_latencies, 95)
        soak_max = round(max(body_edit_latencies), 2) if body_edit_latencies else None

        real_rs_only_didsave_ms = {
            "count": len(rs_only_latencies),
            "p50": real_rs_p50,
            "p95": real_rs_p95,
            "max": real_rs_max,
            "body_only_count": len(rs_body_latencies),
            "body_only_p50": real_body_p50,
            "body_only_p95": real_body_p95,
            "sig_edit_count": len(rs_sig_latencies),
            "sig_edit_p50": real_sig_p50,
            "sig_edit_p95": real_sig_p95,
            "fast_path_count": rs_only_fast_path_count,
            "full_fallback_count": rs_only_full_fallback_count,
        }
        synthetic_body_edit_didsave_ms = {
            "count": len(body_edit_latencies),
            "p50": soak_p50,
            "p95": soak_p95,
            "max": soak_max,
            "fast_path_count": body_edit_res["fast_path_count"],
            "full_fallback_count": body_edit_res["full_fallback_count"],
        }

        real_rs_p95_pass = (
            None
            if real_rs_p95 is None
            else (real_rs_p95 <= GUARDRAIL_MAX_RS_DIDSAVE_P95_MS)
        )
        soak_p95_pass = (
            None
            if soak_p95 is None
            else (soak_p95 <= GUARDRAIL_MAX_RS_DIDSAVE_P95_MS)
        )
        guardrails = {
            "zero_crashes": crashes == 0,
            "zero_lsp_errors": lsp_errors == 0,
            "consistency_pass": (
                None
                if consistency_pct is None
                else (consistency_pct >= GUARDRAIL_MIN_CONSISTENCY_PCT)
            ),
            "real_rs_only_didsave_p95_pass": real_rs_p95_pass,
            "synthetic_body_edit_didsave_p95_pass": soak_p95_pass,
            # Legacy compatibility alias: strictly reflects real `.rs`-only commits (never
            # overridden by synthetic body-edit soak pass status).
            "rs_only_didsave_p95_pass": real_rs_p95_pass,
            "idle_phys_pass": (
                None if idle_phys_mb is None else (idle_phys_mb <= GUARDRAIL_MAX_IDLE_PHYS_MB)
            ),
        }

        result = {
            "schema_version": SCHEMA_VERSION,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "host": f"{platform.system()}-{platform.release()}-{platform.machine()}",
            "rsym_bin": _sanitize_output_path(rsym_bin),
            "rsym_lsp_bin": _sanitize_output_path(lsp_bin),
            "rsym_git_rev": rsym_git_rev,
            "repo": repo_name,
            "repo_path": _sanitize_output_path(repo_real),
            "base_commit": base_sha[:7],
            "head_commit": head_sha[:7],
            "commits_requested": args.commits,
            "commits_replayed": len(per_commit),
            "checkpoint_every": args.checkpoint_every,
            "include_idle": bool(args.include_idle),
            "cold_initial_index_ms": cold_initial_ms,
            "total_wall_s": round(time.perf_counter() - t_all, 2),
            "crashes": crashes,
            "lsp_errors": lsp_errors,
            "degraded_or_failed_refreshes": degraded_or_failed,
            "rs_only_commits": cat_counts["rs_body_only"] + cat_counts["rs_sig_edit"],
            "rs_body_only_commits": cat_counts["rs_body_only"],
            "rs_sig_edit_commits": cat_counts["rs_sig_edit"],
            "real_rs_only_didsave_ms": real_rs_only_didsave_ms,
            "synthetic_body_edit_didsave_ms": synthetic_body_edit_didsave_ms,
            "rs_only_didsave_source": "real_commits_only",
            "body_edit_replay_count": body_edit_res["count"],
            "body_edit_fast_path_count": body_edit_res["fast_path_count"],
            "body_edit_full_fallback_count": body_edit_res["full_fallback_count"],
            "body_edit_didsave_p50_ms": soak_p50,
            "body_edit_didsave_p95_ms": soak_p95,
            "body_edit_didsave_max_ms": soak_max,
            "structural_commits": (
                cat_counts["file_structural"] + cat_counts["manifest_structural"]
            ),
            "structural_fast_path_count": structural_fast_path_count,
            "structural_full_fallback_count": structural_full_fallback_count,
            "non_rs_commits": cat_counts["non_rs"],
            "incremental_fast_path_count": incremental_fast_path_count,
            "full_fallback_count": full_fallback_count,
            "rs_only_fast_path_count": rs_only_fast_path_count,
            "rs_only_full_fallback_count": rs_only_full_fallback_count,
            "rs_only_full_fallback_macro_heuristic_count": rs_only_full_fallback_macro_heuristic,
            "rs_only_didsave_p50_ms": real_rs_p50,
            "rs_only_didsave_p95_ms": real_rs_p95,
            "rs_only_didsave_max_ms": real_rs_max,
            "incremental_fast_path_p50_ms": percentile(incremental_fast_path_latencies, 50),
            "incremental_fast_path_p95_ms": percentile(incremental_fast_path_latencies, 95),
            "rs_body_only_didsave_p50_ms": real_body_p50,
            "rs_body_only_didsave_p95_ms": real_body_p95,
            "rs_sig_edit_didsave_p50_ms": real_sig_p50,
            "rs_sig_edit_didsave_p95_ms": real_sig_p95,
            "structural_refresh_p50_ms": percentile(structural_latencies, 50),
            "structural_refresh_p95_ms": percentile(structural_latencies, 95),
            "query_count": len(query_latencies),
            "query_p50_ms": percentile(query_latencies, 50),
            "query_p95_ms": percentile(query_latencies, 95),
            "dirty_overlay_probes": dirty_overlay_probes,
            "dirty_overlay_errors": dirty_overlay_errors,
            "dirty_overlay_p50_ms": percentile(dirty_overlay_latencies, 50),
            "dirty_overlay_p95_ms": percentile(dirty_overlay_latencies, 95),
            "checkpoints_count": len(checkpoints),
            "real_consistency_checked": real_cons_checked,
            "real_consistency_matched": real_cons_matched,
            "real_consistency_pct": real_consistency_pct,
            "body_edit_consistency_checked": body_edit_cons_checked,
            "body_edit_consistency_matched": body_edit_cons_matched,
            "consistency_checked": total_cons_checked,
            "consistency_matched": total_cons_matched,
            "consistency_pct": consistency_pct,
            "consistency_non_empty_checked": total_cons_ne_checked,
            "consistency_non_empty_matched": total_cons_ne_matched,
            "consistency_by_method": consistency_by_method,
            "consistency_mismatches": all_mismatches,
            "init_phys_mb": round(init_phys_mb, 2),
            "max_phys_mb": round(max_phys_mb, 2),
            "max_rss_mb": round(max_rss_mb, 2),
            "final_phys_mb": round(final_phys_mb, 2),
            "idle_phys_mb": idle_phys_mb,
            "idle_rss_mb": idle_rss_mb,
            "guardrails": guardrails,
            "checkpoints": checkpoints,
            "per_commit": per_commit,
        }
        return result

    finally:
        if inc_client is not None:
            inc_client.close()
        if not args.keep_tmp:
            shutil.rmtree(tmp_root, ignore_errors=True)
        else:
            print(f"  [keep-tmp] retained disposable dir: {tmp_root}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Replay real sequential git commits through live rsym-lsp and verify incremental-vs-cold parity."
    )
    parser.add_argument(
        "--repo",
        default=REPO_ROOT,
        help="Path to source Rust git repository (never mutated; cloned to /tmp).",
    )
    parser.add_argument(
        "--commits",
        type=int,
        default=30,
        help="Number of sequential first-parent commits to replay up to --head (default: 30).",
    )
    parser.add_argument(
        "--body-edits",
        type=int,
        default=200,
        help="Number of real .rs-only function-body didSave edits to replay after git commits (default: 200; 0 to disable).",
    )
    parser.add_argument(
        "--head",
        default="HEAD",
        help="Target git commit/ref to replay up to (default: HEAD).",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=5,
        help="Run incremental-vs-cold parity checkpoint every N commits (default: 5).",
    )
    parser.add_argument(
        "--bin-dir",
        default=DEFAULT_BIN_DIR,
        help="Directory containing `rsym` and `rsym-lsp` binaries (default: target/release).",
    )
    parser.add_argument(
        "--include-idle",
        action="store_true",
        help="Wait for 30s idle memory reclaim after replay and verify <= 15 MiB.",
    )
    parser.add_argument(
        "--idle-wait",
        type=float,
        default=33.0,
        help="Seconds to wait for idle reclaim when --include-idle is set (default: 33.0).",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help="Path to write JSON results (default: bench/results/git_replay.json).",
    )
    parser.add_argument(
        "--keep-tmp",
        action="store_true",
        help="Do not delete the disposable /tmp/rsym_git_replay_* directory.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print every commit step.",
    )
    args = parser.parse_args()

    result = _sanitize_payload(run_replay(args))

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")

    def _fmt_opt(v: float | None, unit: str = "") -> str:
        return "N/A" if v is None else f"{v}{unit}"

    cons_pct_str = (
        f"{result['consistency_pct']:.2f}%"
        if result["consistency_pct"] is not None
        else "N/A"
    )

    print("\n=== Git Replay Summary ===")
    print(
        f"  Commits replayed : {result['commits_replayed']} "
        f"(rs_only={result['rs_only_commits']} [body={result['rs_body_only_commits']}, "
        f"sig={result['rs_sig_edit_commits']}], structural={result['structural_commits']}, "
        f"non_rs={result['non_rs_commits']})"
    )
    print(
        f"  Stability        : crashes={result['crashes']}, lsp_errors={result['lsp_errors']}, "
        f"degraded/failed={result['degraded_or_failed_refreshes']}"
    )
    real_ds = result["real_rs_only_didsave_ms"]
    soak_ds = result["synthetic_body_edit_didsave_ms"]
    print(
        f"  didSave (real)   : P50={_fmt_opt(real_ds['p50'], ' ms')} | "
        f"P95={_fmt_opt(real_ds['p95'], ' ms')} | "
        f"max={_fmt_opt(real_ds['max'], ' ms')} "
        f"(n={real_ds['count']}, body_p95={_fmt_opt(real_ds['body_only_p95'], ' ms')}, "
        f"sig_p95={_fmt_opt(real_ds['sig_edit_p95'], ' ms')}, "
        f"fast_path={real_ds['fast_path_count']}, full_fallback={real_ds['full_fallback_count']})"
    )
    print(
        f"  didSave (soak)   : P50={_fmt_opt(soak_ds['p50'], ' ms')} | "
        f"P95={_fmt_opt(soak_ds['p95'], ' ms')} | "
        f"max={_fmt_opt(soak_ds['max'], ' ms')} "
        f"(n={soak_ds['count']} synthetic body edits, "
        f"fast_path={soak_ds['fast_path_count']}, full_fallback={soak_ds['full_fallback_count']})"
    )
    print(
        f"  Parity (Inc=Cold): {result['consistency_matched']}/{result['consistency_checked']} "
        f"({cons_pct_str}) | non-empty: "
        f"{result['consistency_non_empty_matched']}/{result['consistency_non_empty_checked']}"
    )
    print(
        f"  Memory (Phys)    : init={result['init_phys_mb']} MiB | max={result['max_phys_mb']} MiB | "
        f"final={result['final_phys_mb']} MiB | idle={_fmt_opt(result['idle_phys_mb'], ' MiB')}"
    )
    print(f"  Guardrails       : {result['guardrails']}")
    print(f"  Saved JSON       : {args.output}")


if __name__ == "__main__":
    main()
