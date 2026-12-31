#!/usr/bin/env python3
"""
Automated performance, memory, and semantic regression guard for rsym.

Covers all 8 core monitoring scenarios in a single reproducible harness:
  1. Cold indexing: wall time, CPU time, peak RSS (per-child wait4 rusage).
  2. Regular code reading (LSP): Definition, Hover, DocumentSymbol P50/P95 & RSS.
  3. Viewport Inlay Hints: first query, repeated warm median, pre/post RSS delta.
  4. Unsaved files (`didChange`): single-file & multi-file edit first queries +
     cross-file parent-module `#[cfg]` inheritance check.
  5. Agent CLI queries: `calls in`, `calls out`, `refs`, `impls` latency & nested-fn
     lexical binding correctness (zero wrong-unique bindings).
  6. Multi-client feature config isolation (concurrent default vs `--no-default-features --features`).
  7. Idle memory reclaim (`--include-idle`): post-idle RSS + before/after DocumentSymbol
     semantic equality on unchanged unsaved buffers.
  8. Deep cross-crate re-export resolution: `ArgMatches` exact hover + retry attempts,
     success rate, and extra search steps via `--stats`.

Supports both single-candidate validation and alternating A/B comparison (`--baseline-dir`
vs `--candidate-dir`) across multiple rounds (flipping execution order every round to reduce
thermal/OS cache bias).

Regression policy:
  - Latency warning: median > +10% AND absolute delta > +0.35 ms (configurable)
  - RSS warning:     median > +5%  AND absolute delta > +1.0 MiB (configurable)
  - Blocking failure (`--fail-on-regression`): repeated regression in a majority of rounds
    (and median) OR any semantic correctness failure on the candidate binary.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import pathlib
import platform
import random
import re
import select
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

_BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
if _BENCH_DIR not in sys.path:
    sys.path.insert(0, _BENCH_DIR)
from ripgrep_ra_parity import _verify_auto_import_edits  # noqa: E402


IS_DARWIN = platform.system() == "Darwin"


def rusage_maxrss_mib(ru_maxrss: int) -> float:
    # macOS reports ru_maxrss in bytes; Linux reports KiB.
    return ru_maxrss / (1024.0 * 1024.0) if IS_DARWIN else ru_maxrss / 1024.0


def proc_rss_mib(pid: int) -> float:
    out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip()
    return int(out) / 1024.0


if IS_DARWIN:
    _LIBSYSTEM = ctypes.CDLL("/usr/lib/libSystem.B.dylib")

    class _MachTimebaseInfo(ctypes.Structure):
        _fields_ = [("numer", ctypes.c_uint32), ("denom", ctypes.c_uint32)]

    _TB = _MachTimebaseInfo()
    _LIBSYSTEM.mach_timebase_info(ctypes.byref(_TB))
    _MACH_NS_PER_TICK = _TB.numer / _TB.denom

    class _RusageInfoV4(ctypes.Structure):
        _fields_ = [
            ("ri_uuid", ctypes.c_uint8 * 16),
            ("ri_user_time", ctypes.c_uint64),
            ("ri_system_time", ctypes.c_uint64),
            ("ri_pkg_idle_wkups", ctypes.c_uint64),
            ("ri_interrupt_wkups", ctypes.c_uint64),
            ("ri_pageins", ctypes.c_uint64),
            ("ri_wired_size", ctypes.c_uint64),
            ("ri_resident_size", ctypes.c_uint64),
            ("ri_phys_footprint", ctypes.c_uint64),
            ("ri_proc_start_abstime", ctypes.c_uint64),
            ("ri_proc_exit_abstime", ctypes.c_uint64),
            ("ri_child_user_time", ctypes.c_uint64),
            ("ri_child_system_time", ctypes.c_uint64),
            ("ri_child_pkg_idle_wkups", ctypes.c_uint64),
            ("ri_child_interrupt_wkups", ctypes.c_uint64),
            ("ri_child_pageins", ctypes.c_uint64),
            ("ri_child_elapsed_abstime", ctypes.c_uint64),
            ("ri_diskio_bytesread", ctypes.c_uint64),
            ("ri_diskio_byteswritten", ctypes.c_uint64),
            ("ri_cpu_time_qos_default", ctypes.c_uint64),
            ("ri_cpu_time_qos_maintenance", ctypes.c_uint64),
            ("ri_cpu_time_qos_background", ctypes.c_uint64),
            ("ri_cpu_time_qos_utility", ctypes.c_uint64),
            ("ri_cpu_time_qos_legacy", ctypes.c_uint64),
            ("ri_cpu_time_qos_user_initiated", ctypes.c_uint64),
            ("ri_cpu_time_qos_user_interactive", ctypes.c_uint64),
            ("ri_billed_system_time", ctypes.c_uint64),
            ("ri_serviced_system_time", ctypes.c_uint64),
            ("ri_logical_writes", ctypes.c_uint64),
            ("ri_lifetime_max_phys_footprint", ctypes.c_uint64),
            ("ri_instructions", ctypes.c_uint64),
            ("ri_cycles", ctypes.c_uint64),
            ("ri_billed_energy", ctypes.c_uint64),
            ("ri_serviced_energy", ctypes.c_uint64),
            ("ri_interval_max_phys_footprint", ctypes.c_uint64),
            ("ri_runnable_time", ctypes.c_uint64),
        ]

    _LIBSYSTEM.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    _LIBSYSTEM.proc_pid_rusage.restype = ctypes.c_int

    def sample_proc_metrics(pid: int) -> dict[str, float]:
        ri = _RusageInfoV4()
        rc = _LIBSYSTEM.proc_pid_rusage(pid, 4, ctypes.byref(ri))
        if rc != 0:
            rss = proc_rss_mib(pid)
            return {"cpu_ms": 0.0, "rss_mib": rss, "peak_rss_mib": rss, "anon_mib": rss}
        cpu_ms = ((ri.ri_user_time + ri.ri_system_time) * _MACH_NS_PER_TICK) / 1e6
        rss = ri.ri_resident_size / (1024.0 * 1024.0)
        anon = ri.ri_phys_footprint / (1024.0 * 1024.0)
        peak_anon = ri.ri_lifetime_max_phys_footprint / (1024.0 * 1024.0)
        return {
            "cpu_ms": cpu_ms,
            "rss_mib": rss,
            "peak_rss_mib": max(rss, peak_anon),
            "anon_mib": anon,
        }
else:
    _CLK_TCK = os.sysconf(os.sysconf_names["SC_CLK_TCK"])
    try:
        _LIBC = ctypes.CDLL("libc.so.6")

        class _Timespec(ctypes.Structure):
            _fields_ = [("tv_sec", ctypes.c_long), ("tv_nsec", ctypes.c_long)]

        _LIBC.clock_getcpuclockid.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
        _LIBC.clock_getcpuclockid.restype = ctypes.c_int
        _LIBC.clock_gettime.argtypes = [ctypes.c_int, ctypes.POINTER(_Timespec)]
        _LIBC.clock_gettime.restype = ctypes.c_int
    except Exception:
        _LIBC = None

    def sample_proc_metrics(pid: int) -> dict[str, float]:
        cpu_ms = -1.0
        if _LIBC is not None:
            try:
                cid = ctypes.c_int(0)
                if _LIBC.clock_getcpuclockid(pid, ctypes.byref(cid)) == 0:
                    ts = _Timespec()
                    if _LIBC.clock_gettime(cid.value, ctypes.byref(ts)) == 0:
                        cpu_ms = ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6
            except Exception:
                cpu_ms = -1.0
        if cpu_ms < 0.0:
            cpu_ms = 0.0
            try:
                st = pathlib.Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
                rest = st[st.rfind(")") + 2 :].split()
                cpu_ms = (int(rest[11]) + int(rest[12])) * 1000.0 / _CLK_TCK
            except Exception:
                pass
        rss_kb = hwm_kb = anon_kb = 0.0
        try:
            for line in pathlib.Path(f"/proc/{pid}/status").read_text(encoding="utf-8").splitlines():
                if line.startswith("VmRSS:"):
                    rss_kb = float(line.split()[1])
                elif line.startswith("VmHWM:"):
                    hwm_kb = float(line.split()[1])
                elif line.startswith("RssAnon:"):
                    anon_kb = float(line.split()[1])
        except Exception:
            rss_kb = proc_rss_mib(pid) * 1024.0
            hwm_kb = rss_kb
        try:
            for line in pathlib.Path(f"/proc/{pid}/smaps_rollup").read_text(encoding="utf-8").splitlines():
                if line.startswith("Anonymous:") and anon_kb == 0.0:
                    anon_kb = float(line.split()[1])
        except Exception:
            pass
        return {
            "cpu_ms": cpu_ms,
            "rss_mib": rss_kb / 1024.0,
            "peak_rss_mib": max(rss_kb, hwm_kb) / 1024.0,
            "anon_mib": anon_kb / 1024.0,
        }


def _lsp_supports_flag(lsp_bin: pathlib.Path, flag: str) -> bool:
    try:
        out = subprocess.check_output(
            [str(lsp_bin), "--help"], stderr=subprocess.STDOUT, text=True, timeout=5
        )
        return flag in out
    except Exception:
        return False


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(math.ceil(len(s) * p / 100.0)) - 1))
    return s[idx]


def run_child_measured(cmd: list[str], cwd: pathlib.Path | None = None) -> dict[str, Any]:
    """Run a subprocess and collect exact per-child wall ms, CPU ms, and peak RSS via os.wait4."""
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdout is not None and proc.stderr is not None
    out_bytes = proc.stdout.read()
    err_bytes = proc.stderr.read()
    proc.stdout.close()
    proc.stderr.close()
    _, status, rusage = os.wait4(proc.pid, 0)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if os.WIFEXITED(status):
        rc = os.WEXITSTATUS(status)
    elif os.WIFSIGNALED(status):
        rc = -os.WTERMSIG(status)
    else:
        rc = 1
    cpu_ms = (rusage.ru_utime + rusage.ru_stime) * 1000.0
    peak_rss_mib = rusage_maxrss_mib(rusage.ru_maxrss)
    return {
        "rc": rc,
        "stdout": out_bytes.decode("utf-8", errors="replace"),
        "stderr": err_bytes.decode("utf-8", errors="replace"),
        "wall_ms": wall_ms,
        "cpu_ms": cpu_ms,
        "peak_rss_mib": peak_rss_mib,
    }


class LspClient:
    """Minimal zero-dependency JSON-RPC LSP stdio client."""

    def __init__(
        self,
        lsp_bin: pathlib.Path,
        manifest_path: pathlib.Path,
        world_path: pathlib.Path,
        shards_dir: pathlib.Path,
        extra_args: list[str] | None = None,
    ) -> None:
        cmd = [
            str(lsp_bin),
            "--manifest-path",
            str(manifest_path),
            "--world",
            str(world_path),
            "--cache-dir",
            str(shards_dir),
            "--no-diagnostics",
        ]
        if extra_args:
            cmd.extend(extra_args)
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        self._next_id = 1

    @property
    def pid(self) -> int:
        return self.proc.pid

    def send(self, msg: dict[str, Any]) -> None:
        assert self.proc.stdin is not None
        body = json.dumps(msg).encode("utf-8")
        self.proc.stdin.write(f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body)
        self.proc.stdin.flush()

    def recv_with_size(self, want_id: int | None = None) -> tuple[dict[str, Any], int]:
        assert self.proc.stdout is not None
        while True:
            headers: dict[str, str] = {}
            while True:
                line = self.proc.stdout.readline()
                if not line:
                    raise RuntimeError("LSP server closed stdout unexpectedly")
                s = line.decode("ascii", errors="replace").strip()
                if not s:
                    break
                if ":" in s:
                    k, v = s.split(":", 1)
                    headers[k.strip().lower()] = v.strip()
            length = int(headers["content-length"])
            msg = json.loads(self.proc.stdout.read(length).decode("utf-8"))
            if want_id is None or msg.get("id") == want_id:
                return msg, length

    def recv(self, want_id: int | None = None) -> dict[str, Any]:
        msg, _ = self.recv_with_size(want_id)
        return msg

    def request_with_size(self, method: str, params: Any) -> tuple[Any, float, int]:
        req_id = self._next_id
        self._next_id += 1
        t0 = time.perf_counter()
        self.send({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})
        resp, nbytes = self.recv_with_size(req_id)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if "error" in resp:
            raise RuntimeError(f"LSP error on {method}: {resp['error']}")
        return resp.get("result"), dt_ms, nbytes

    def request(self, method: str, params: Any) -> tuple[Any, float]:
        res, dt_ms, _ = self.request_with_size(method, params)
        return res, dt_ms

    def notify(self, method: str, params: Any) -> None:
        self.send({"jsonrpc": "2.0", "method": method, "params": params})

    def wait_for_publish_diagnostics(
        self, uri: str, predicate: Any, timeout_s: float = 3.0
    ) -> tuple[float | None, list[dict[str, Any]]]:
        """Actively read LSP notifications until `textDocument/publishDiagnostics` for `uri`
        satisfies `predicate(diagnostics)`, returning `(elapsed_ms, diagnostics)`."""
        assert self.proc.stdout is not None
        t0 = time.perf_counter()
        deadline = t0 + timeout_s
        while True:
            rem = deadline - time.perf_counter()
            if rem <= 0:
                return None, []
            ready, _, _ = select.select([self.proc.stdout], [], [], min(rem, 0.05))
            if not ready:
                continue
            msg, _ = self.recv_with_size(None)
            if msg.get("method") == "textDocument/publishDiagnostics":
                params = msg.get("params") or {}
                if params.get("uri") == uri:
                    diags = params.get("diagnostics") or []
                    if predicate(diags):
                        return (time.perf_counter() - t0) * 1000.0, diags

    def initialize(
        self,
        root: pathlib.Path,
        init_options: dict[str, Any] | None = None,
        with_completion_caps: bool = False,
    ) -> float:
        caps: dict[str, Any] = {}
        if with_completion_caps:
            caps = {
                "general": {"positionEncodings": ["utf-16"]},
                "textDocument": {
                    "completion": {
                        "contextSupport": True,
                        "completionItem": {
                            "snippetSupport": True,
                            "labelDetailsSupport": True,
                            "insertReplaceSupport": True,
                            "resolveSupport": {
                                "properties": ["detail", "documentation", "additionalTextEdits", "command"]
                            },
                        },
                    }
                },
            }
        params: dict[str, Any] = {
            "processId": os.getpid(),
            "rootUri": root.as_uri(),
            "capabilities": caps,
        }
        if init_options is not None:
            params["initializationOptions"] = init_options
        _, dt_ms = self.request("initialize", params)
        self.notify("initialized", {})
        return dt_ms

    def did_open(self, path: pathlib.Path, text: str, version: int = 1) -> None:
        self.notify(
            "textDocument/didOpen",
            {
                "textDocument": {
                    "uri": path.as_uri(),
                    "languageId": "rust",
                    "version": version,
                    "text": text,
                }
            },
        )

    def did_change(self, path: pathlib.Path, text: str, version: int) -> None:
        self.notify(
            "textDocument/didChange",
            {
                "textDocument": {"uri": path.as_uri(), "version": version},
                "contentChanges": [{"text": text}],
            },
        )

    def did_change_range(
        self,
        path: pathlib.Path,
        version: int,
        start_line: int,
        start_char: int,
        end_line: int,
        end_char: int,
        new_text: str,
    ) -> None:
        self.notify(
            "textDocument/didChange",
            {
                "textDocument": {"uri": path.as_uri(), "version": version},
                "contentChanges": [
                    {
                        "range": {
                            "start": {"line": start_line, "character": start_char},
                            "end": {"line": end_line, "character": end_char},
                        },
                        "text": new_text,
                    }
                ],
            },
        )

    def complete(self, path: pathlib.Path, line: int, char: int) -> tuple[list[dict[str, Any]], float, int]:
        res, dt_ms, nbytes = self.request_with_size(
            "textDocument/completion",
            {
                "textDocument": {"uri": path.as_uri()},
                "position": {"line": line, "character": char},
            },
        )
        items = res.get("items", []) if isinstance(res, dict) else (res or [])
        return items, dt_ms, nbytes

    def close(self) -> None:
        try:
            self.request("shutdown", None)
            self.notify("exit", None)
            self.proc.wait(timeout=3)
        except Exception:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3)
            except Exception:
                self.proc.kill()
                self.proc.wait()


def find_line_col_0based(text: str, needle_line: str, token: str) -> tuple[int, int]:
    for idx, line in enumerate(text.splitlines()):
        if needle_line in line:
            col = line.index(token)
            return idx, col
    raise ValueError(f"Could not locate {token!r} in line containing {needle_line!r}")


def flatten_doc_symbols(result: Any) -> list[str]:
    out: list[str] = []
    if not isinstance(result, list):
        return out

    def walk(nodes: list[Any]) -> None:
        for n in nodes:
            if isinstance(n, dict):
                name = n.get("name")
                if isinstance(name, str):
                    out.append(name)
                children = n.get("children")
                if isinstance(children, list):
                    walk(children)

    walk(result)
    return out


# ---------------------------------------------------------------------------
# Scenario 1: Cold Indexing
# ---------------------------------------------------------------------------
def bench_cold_index(
    rsym_bin: pathlib.Path,
    workspace: pathlib.Path,
    no_std: bool,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="rsym-guard-cold-", ignore_cleanup_errors=True) as td:
        tdp = pathlib.Path(td)
        world = tdp / "world.ridx"
        shards = tdp / "shards"
        cmd = [
            str(rsym_bin),
            "index",
            "--manifest-path",
            str(workspace / "Cargo.toml"),
            "--world",
            str(world),
            "--cache-dir",
            str(shards),
        ]
        if no_std:
            cmd.append("--no-std")
        res = run_child_measured(cmd)
        ok = res["rc"] == 0 and world.exists()
        return {
            "ok": ok,
            "wall_ms": res["wall_ms"],
            "cpu_ms": res["cpu_ms"],
            "peak_rss_mib": res["peak_rss_mib"],
            "world_mib": (world.stat().st_size / (1024.0 * 1024.0)) if world.exists() else 0.0,
        }


# ---------------------------------------------------------------------------
# Scenarios 2, 3, 4a/b (on shared workspace index)
# ---------------------------------------------------------------------------
READING_PROBE_SPECS: tuple[tuple[str, str, str], ...] = (
    ("crates/rsym/src/main.rs", "use clap::{Args, Parser", "Parser"),
    ("crates/rsym/src/main.rs", "NavEngine::open_with_shards_dir(world_path, explicit_cache)", "open_with_shards_dir"),
    ("crates/rsym/src/main.rs", "resolve_output_format(&cli)", "resolve_output_format"),
    ("crates/rsym/src/main.rs", "open_nav_engine(world_path, explicit_cache)?", "open_nav_engine"),
    ("crates/rsym/src/main.rs", "build_error_agent_json(", "build_error_agent_json"),
    ("crates/rsym-resolve/src/engine/mod.rs", "pub struct NavEngine", "NavEngine"),
    ("crates/rsym-resolve/src/engine/mod.rs", "pub fn advise_idle_cold", "advise_idle_cold"),
    ("crates/rsym-resolve/src/resolver/mod.rs", "pub struct Resolver", "Resolver"),
    ("crates/rsym-lsp/src/server/lifecycle.rs", "fn open_verified_engine(", "open_verified_engine"),
    ("crates/rsym-lsp/src/server/lifecycle.rs", "fn build_query_snapshot(", "build_query_snapshot"),
)

MULTI_EDIT_REL_FILES: tuple[str, ...] = (
    "crates/rsym/src/main.rs",
    "crates/rsym/src/agent.rs",
    "crates/rsym-resolve/src/engine/mod.rs",
    "crates/rsym-resolve/src/resolver/mod.rs",
    "crates/rsym-lsp/src/server/lifecycle.rs",
)


def build_reading_probes(workspace: pathlib.Path) -> list[tuple[pathlib.Path, int, int, str]]:
    """Deterministic reading probes across core rsym files (fails fast on any drift)."""
    probes: list[tuple[pathlib.Path, int, int, str]] = []
    cache: dict[pathlib.Path, str] = {}
    missing_errors: list[str] = []
    for rel, needle, tok in READING_PROBE_SPECS:
        p = workspace / rel
        if not p.is_file():
            missing_errors.append(f"missing file: {rel}")
            continue
        if p not in cache:
            cache[p] = p.read_text(encoding="utf-8")
        try:
            ln, ch = find_line_col_0based(cache[p], needle, tok)
            probes.append((p, ln, ch, tok))
        except ValueError as exc:
            missing_errors.append(f"{rel}: {exc}")
    if missing_errors or len(probes) != len(READING_PROBE_SPECS):
        raise RuntimeError(
            f"Reading probe coverage drift ({len(probes)}/{len(READING_PROBE_SPECS)} resolved): "
            + "; ".join(missing_errors)
        )
    return probes


def bench_lsp_reading_inlay_and_unsaved(
    lsp_bin: pathlib.Path,
    workspace: pathlib.Path,
    world_path: pathlib.Path,
    shards_dir: pathlib.Path,
    no_std: bool,
    inlay_repeats: int,
    include_idle: bool,
    idle_wait_sec: float,
) -> dict[str, Any]:
    probes = build_reading_probes(workspace)
    main_rs = workspace / "crates/rsym/src/main.rs"
    main_src = main_rs.read_text(encoding="utf-8")
    extra_lsp = ["--no-std"] if no_std else []

    # 1) Regular reading + Inlay Hint window + optional post-soak idle RSS
    lsp = LspClient(lsp_bin, workspace / "Cargo.toml", world_path, shards_dir, extra_lsp)
    try:
        lsp.initialize(workspace)
        opened: set[pathlib.Path] = set()
        for p, _, _, _ in probes:
            if p not in opened:
                lsp.did_open(p, p.read_text(encoding="utf-8"))
                opened.add(p)

        def_times: list[float] = []
        hov_times: list[float] = []
        sym_times: list[float] = []
        def_hits = 0
        hov_hits = 0
        sym_hits = 0
        peak_rss = proc_rss_mib(lsp.pid)

        # One un-timed warmup pass to fault shared shards into memory evenly for both binaries,
        # followed by 5 timed passes (50 def, 50 hover, 20 documentSymbol samples) so P95 is
        # statistically meaningful instead of reflecting a single cold outlier.
        timed_passes = 5
        for pass_idx in range(1 + timed_passes):
            is_warm = pass_idx > 0
            for p, ln, ch, _tok in probes:
                res_d, dt_d = lsp.request(
                    "textDocument/definition",
                    {"textDocument": {"uri": p.as_uri()}, "position": {"line": ln, "character": ch}},
                )
                if is_warm:
                    def_times.append(dt_d)
                    if res_d:
                        def_hits += 1

                res_h, dt_h = lsp.request(
                    "textDocument/hover",
                    {"textDocument": {"uri": p.as_uri()}, "position": {"line": ln, "character": ch}},
                )
                if is_warm:
                    hov_times.append(dt_h)
                    if res_h:
                        hov_hits += 1

            for p in sorted(opened):
                res_s, dt_s = lsp.request(
                    "textDocument/documentSymbol",
                    {"textDocument": {"uri": p.as_uri()}},
                )
                if is_warm:
                    sym_times.append(dt_s)
                    if res_s:
                        sym_hits += 1
            peak_rss = max(peak_rss, proc_rss_mib(lsp.pid))

        # Scenario 3: Specific Inlay Hint window (`rsym/src/main.rs` line 409, 120 lines = 0-based 408..528)
        inlay_rss_pre = proc_rss_mib(lsp.pid)
        inlay_times: list[float] = []
        inlay_count = 0
        inlay_rss_post_first = inlay_rss_pre
        for i in range(1 + inlay_repeats):
            res_ih, dt_ih = lsp.request(
                "textDocument/inlayHint",
                {
                    "textDocument": {"uri": main_rs.as_uri()},
                    "range": {
                        "start": {"line": 408, "character": 0},
                        "end": {"line": 528, "character": 0},
                    },
                },
            )
            inlay_times.append(dt_ih)
            if i == 0:
                inlay_count = len(res_ih or [])
                inlay_rss_post_first = proc_rss_mib(lsp.pid)
        inlay_rss_end = proc_rss_mib(lsp.pid)
        peak_rss = max(peak_rss, inlay_rss_post_first, inlay_rss_end)

        idle_rss_workspace: float | None = None
        if include_idle:
            time.sleep(idle_wait_sec)
            idle_rss_workspace = proc_rss_mib(lsp.pid)
    finally:
        lsp.close()

    # 2) Scenario 4a/4b: Unsaved single-file & multi-file edit first queries (fresh daemon)
    lsp_ed = LspClient(lsp_bin, workspace / "Cargo.toml", world_path, shards_dir, extra_lsp)
    try:
        lsp_ed.initialize(workspace)
        lsp_ed.did_open(main_rs, main_src, version=1)
        # Warm clean outline
        lsp_ed.request("textDocument/documentSymbol", {"textDocument": {"uri": main_rs.as_uri()}})

        # Single-file unsaved edit: add helper struct + method + call
        single_snip = (
            "\nstruct GuardSingleEdit;\n"
            "impl GuardSingleEdit { fn guard_ping(&self) -> u32 { 1 } }\n"
            "fn _guard_single_probe(g: &GuardSingleEdit) -> u32 {\n"
            "    g.guard_ping()\n"
            "}\n"
        )
        edited_main = main_src + single_snip
        lsp_ed.did_change(main_rs, edited_main, version=2)
        ln_call, ch_call = find_line_col_0based(edited_main, "g.guard_ping()", "guard_ping")

        res_def1, single_first_def_ms = lsp_ed.request(
            "textDocument/definition",
            {"textDocument": {"uri": main_rs.as_uri()}, "position": {"line": ln_call, "character": ch_call}},
        )
        res_comp1, single_first_comp_ms = lsp_ed.request(
            "textDocument/completion",
            {"textDocument": {"uri": main_rs.as_uri()}, "position": {"line": ln_call, "character": ch_call + 3}},
        )
        comp1_labels = [
            it.get("label") for it in (res_comp1.get("items", []) if isinstance(res_comp1, dict) else (res_comp1 or []))
        ]
        single_ok = bool(res_def1) and ("guard_ping" in comp1_labels)

        # Multi-file unsaved edits (5 workspace files edited simultaneously; fail fast if any missing)
        multi_files = [workspace / rel for rel in MULTI_EDIT_REL_FILES]
        missing_multi = [str(f.relative_to(workspace)) for f in multi_files if not f.is_file()]
        if missing_multi or len(multi_files) != len(MULTI_EDIT_REL_FILES):
            raise FileNotFoundError(
                f"Multi-file unsaved edit coverage drift ({len(multi_files) - len(missing_multi)}/{len(MULTI_EDIT_REL_FILES)} present); "
                f"missing: {', '.join(missing_multi)}"
            )
        for idx, f in enumerate(multi_files):
            orig = f.read_text(encoding="utf-8")
            if f == main_rs:
                new_text = edited_main + f"\nfn _guard_multi_{idx}() {{}}\n"
                lsp_ed.did_change(f, new_text, version=3)
            else:
                lsp_ed.did_open(f, orig, version=1)
                lsp_ed.did_change(f, orig + f"\nfn _guard_multi_{idx}() {{}}\n", version=2)

        res_mdef, multi_first_def_ms = lsp_ed.request(
            "textDocument/definition",
            {"textDocument": {"uri": main_rs.as_uri()}, "position": {"line": ln_call, "character": ch_call}},
        )
        res_mcomp, multi_first_comp_ms = lsp_ed.request(
            "textDocument/completion",
            {"textDocument": {"uri": main_rs.as_uri()}, "position": {"line": ln_call, "character": ch_call + 3}},
        )
        mcomp_labels = [
            it.get("label") for it in (res_mcomp.get("items", []) if isinstance(res_mcomp, dict) else (res_mcomp or []))
        ]
        multi_ok = bool(res_mdef) and ("guard_ping" in mcomp_labels)
        multi_rss_mib = proc_rss_mib(lsp_ed.pid)
    finally:
        lsp_ed.close()

    total_probe_calls = len(probes) * timed_passes
    return {
        "reading": {
            "ok": def_hits == total_probe_calls and hov_hits == total_probe_calls and sym_hits == len(opened) * timed_passes,
            "def_hits": def_hits,
            "hov_hits": hov_hits,
            "total_calls": total_probe_calls,
            "def_p95_ms": percentile(def_times, 95),
            "hover_p95_ms": percentile(hov_times, 95),
            "outline_p95_ms": percentile(sym_times, 95),
            "peak_rss_mib": peak_rss,
        },
        "inlay_hint": {
            "ok": inlay_count > 0,
            "hint_count": inlay_count,
            "first_ms": inlay_times[0] if inlay_times else 0.0,
            "warm_median_ms": statistics.median(inlay_times[1:]) if len(inlay_times) > 1 else inlay_times[0],
            "rss_pre_mib": inlay_rss_pre,
            "rss_post_first_mib": inlay_rss_post_first,
            "rss_delta_mib": max(0.0, inlay_rss_post_first - inlay_rss_pre),
            "rss_end_mib": inlay_rss_end,
        },
        "unsaved": {
            "ok": single_ok and multi_ok,
            "single_ok": single_ok,
            "multi_ok": multi_ok,
            "single_first_def_ms": single_first_def_ms,
            "single_first_comp_ms": single_first_comp_ms,
            "multi_first_def_ms": multi_first_def_ms,
            "multi_first_comp_ms": multi_first_comp_ms,
            "multi_rss_mib": multi_rss_mib,
        },
        "idle_rss_workspace_mib": idle_rss_workspace,
    }


# ---------------------------------------------------------------------------
# Scenario 4c: Unsaved Parent-Module #[cfg] Inheritance Check
# ---------------------------------------------------------------------------
def check_parent_mod_cfg_inheritance(
    rsym_bin: pathlib.Path,
    lsp_bin: pathlib.Path,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="rsym-guard-pmcfg-", ignore_cleanup_errors=True) as td:
        ws = pathlib.Path(td) / "ws"
        (ws / "src").mkdir(parents=True)
        (ws / "Cargo.toml").write_text(
            '[package]\nname = "pmcfg_guard"\nversion = "0.1.0"\nedition = "2024"\n\n[features]\nextra = []\n',
            encoding="utf-8",
        )
        lib_rs = ws / "src/lib.rs"
        ext_rs = ws / "src/ext.rs"
        lib_disk = (
            '#[cfg(feature = "extra")]\nmod ext;\n\n'
            "pub struct Device;\n"
            "impl Device {\n    pub fn run(&self) {}\n}\n"
            "pub fn probe(d: &Device) {\n    d.run();\n}\n"
        )
        ext_disk = "impl crate::Device {\n    pub fn hidden_method(&self) {}\n}\n"
        lib_rs.write_text(lib_disk, encoding="utf-8")
        ext_rs.write_text(ext_disk, encoding="utf-8")

        world = ws / ".rsym/world.ridx"
        shards = pathlib.Path(td) / "shards"
        idx_res = run_child_measured(
            [
                str(rsym_bin),
                "index",
                "--no-std",
                "--manifest-path",
                str(ws / "Cargo.toml"),
                "--world",
                str(world),
                "--cache-dir",
                str(shards),
            ]
        )
        if idx_res["rc"] != 0:
            return {"ok": False, "error": idx_res["stderr"]}

        lsp = LspClient(lsp_bin, ws / "Cargo.toml", world, shards, ["--no-std"])
        try:
            lsp.initialize(ws)
            lib_dirty = lib_disk.replace("d.run();", "d.")
            ext_dirty = ext_disk + "impl crate::Device { pub fn hidden_edited(&self) {} }\n"
            lsp.did_open(lib_rs, lib_dirty, version=1)
            lsp.did_open(ext_rs, ext_dirty, version=1)
            ln, ch = find_line_col_0based(lib_dirty, "d.", "d.")
            comp, dt_ms = lsp.request(
                "textDocument/completion",
                {"textDocument": {"uri": lib_rs.as_uri()}, "position": {"line": ln, "character": ch + 2}},
            )
            labels = [
                it.get("label") for it in (comp.get("items", []) if isinstance(comp, dict) else (comp or []))
            ]
            ok = ("run" in labels) and ("hidden_method" not in labels) and ("hidden_edited" not in labels)
            return {"ok": ok, "ms": dt_ms, "labels": labels}
        finally:
            lsp.close()


# ---------------------------------------------------------------------------
# Scenario 5: Agent CLI Queries (Calls, Refs, Impls + Nested Fn Binding)
# ---------------------------------------------------------------------------
def bench_agent_cli_nested(rsym_bin: pathlib.Path) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="rsym-guard-agent-", ignore_cleanup_errors=True) as td:
        ws = pathlib.Path(td) / "ws"
        (ws / "src").mkdir(parents=True)
        (ws / "Cargo.toml").write_text(
            '[package]\nname = "agent_guard"\nversion = "0.1.0"\nedition = "2024"\n',
            encoding="utf-8",
        )
        lib_rs = ws / "src/lib.rs"
        src = (
            "fn target_a() {}\n"
            "fn target_b() {}\n\n"
            "fn outer() {\n"
            "    fn inner() {\n"
            "        target_a();\n"
            "    }\n\n"
            "    inner();\n"
            "}\n\n"
            "fn inner() {\n"
            "    target_b();\n"
            "}\n"
        )
        lib_rs.write_text(src, encoding="utf-8")
        world = ws / ".rsym/world.ridx"
        shards = pathlib.Path(td) / "shards"
        idx_res = run_child_measured(
            [
                str(rsym_bin),
                "index",
                "--no-std",
                "--manifest-path",
                str(ws / "Cargo.toml"),
                "--world",
                str(world),
                "--cache-dir",
                str(shards),
            ]
        )
        if idx_res["rc"] != 0:
            return {"ok": False, "error": idx_res["stderr"]}

        # Line 9 col 5 is `inner();` inside `outer()` (nested `fn inner()` is at line 5).
        pos = f"{lib_rs}:9:5"
        timings: dict[str, float] = {}
        checks: dict[str, bool] = {}

        for name, subargs in [
            ("refs", ["refs", pos]),
            ("calls_in", ["calls", "in", pos]),
            ("calls_out", ["calls", "out", pos]),
            ("impls", ["impls", pos]),
        ]:
            cmd = [
                str(rsym_bin),
                "--format",
                "agent",
                "--world",
                str(world),
                "--cache-dir",
                str(shards),
                "--fresh",
                "allow",
                *subargs,
            ]
            # Sample 5 fast invocations (~15 ms total) to suppress single-fork OS scheduling jitter.
            samples: list[float] = []
            first_res: dict[str, Any] | None = None
            all_zero = True
            for _ in range(5):
                r = run_child_measured(cmd)
                if first_res is None:
                    first_res = r
                if r["rc"] != 0:
                    all_zero = False
                samples.append(r["wall_ms"])
            assert first_res is not None
            timings[f"{name}_ms"] = statistics.median(samples)
            ok = False
            if all_zero and first_res["rc"] == 0:
                try:
                    data = json.loads(first_res["stdout"].strip())
                    tgt = data.get("target") or {}
                    is_local_inner = tgt.get("line") == 5 and tgt.get("path") == "inner"
                    if name == "refs":
                        ok = is_local_inner
                    elif name == "calls_in":
                        items = data.get("items") or []
                        ok = is_local_inner and len(items) == 1 and items[0].get("path") == "agent_guard::outer"
                    elif name == "calls_out":
                        items = data.get("items") or []
                        ok = is_local_inner and len(items) == 1 and items[0].get("path") == "agent_guard::target_a"
                    elif name == "impls":
                        items = data.get("items") or []
                        ok = is_local_inner and len(items) == 0
                except Exception:
                    ok = False
            checks[name] = ok

        return {
            "ok": all(checks.values()),
            "checks": checks,
            **timings,
        }


# ---------------------------------------------------------------------------
# Scenarios 6 & 7: Multi-Client Feature Isolation & Idle Reclaim Consistency
# ---------------------------------------------------------------------------
def check_multi_client_and_idle_cfg(
    rsym_bin: pathlib.Path,
    lsp_bin: pathlib.Path,
    include_idle: bool,
    idle_wait_sec: float,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="rsym-guard-multicli-", ignore_cleanup_errors=True) as td:
        ws = pathlib.Path(td) / "ws"
        (ws / "src").mkdir(parents=True)
        (ws / "Cargo.toml").write_text(
            '[package]\nname = "multi_guard"\nversion = "0.1.0"\nedition = "2024"\n\n'
            '[features]\ndefault = ["regular"]\nregular = []\nextra = []\n',
            encoding="utf-8",
        )
        lib_rs = ws / "src/lib.rs"
        disk_src = (
            '#[cfg(feature = "regular")]\npub fn regular_only() {}\n\n'
            '#[cfg(feature = "extra")]\npub fn extra_only() {}\n'
        )
        lib_rs.write_text(disk_src, encoding="utf-8")

        world = ws / ".rsym/world.ridx"
        shards = pathlib.Path(td) / "shards"
        idx_res = run_child_measured(
            [
                str(rsym_bin),
                "index",
                "--no-std",
                "--manifest-path",
                str(ws / "Cargo.toml"),
                "--world",
                str(world),
                "--cache-dir",
                str(shards),
            ]
        )
        if idx_res["rc"] != 0:
            return {"multi_client_ok": False, "idle_ok": not include_idle, "error": idx_res["stderr"]}

        client_a = LspClient(lsp_bin, ws / "Cargo.toml", world, shards, ["--no-std"])
        client_b = None
        try:
            client_a.initialize(ws)
            client_a.did_open(lib_rs, disk_src, version=1)
            syms_a_clean, _ = client_a.request(
                "textDocument/documentSymbol", {"textDocument": {"uri": lib_rs.as_uri()}}
            )
            a_clean_ok = flatten_doc_symbols(syms_a_clean) == ["regular_only"]

            # Client B starts with `--no-default-features --features extra` and overwrites shared `.rsym/world.ridx` + `plan.json`
            time.sleep(0.05)
            client_b = LspClient(
                lsp_bin,
                ws / "Cargo.toml",
                world,
                shards,
                ["--no-std", "--no-default-features", "--features", "extra"],
            )
            client_b.initialize(ws)
            b_ready = False
            for _ in range(120):
                syms_b, _ = client_b.request(
                    "textDocument/documentSymbol", {"textDocument": {"uri": lib_rs.as_uri()}}
                )
                if flatten_doc_symbols(syms_b) == ["extra_only"]:
                    b_ready = True
                    break
                time.sleep(0.05)

            edited_src = (
                disk_src
                + '\n#[cfg(all(feature = "regular", not(feature = "extra")))]\npub fn edited_here() {}\n'
                + '\n#[cfg(all(feature = "extra", not(feature = "regular")))]\npub fn edited_for_b() {}\n'
            )
            client_a.did_change(lib_rs, edited_src, version=2)
            syms_a_dirty_raw, _ = client_a.request(
                "textDocument/documentSymbol", {"textDocument": {"uri": lib_rs.as_uri()}}
            )
            syms_a_dirty = flatten_doc_symbols(syms_a_dirty_raw)

            client_b.did_open(lib_rs, edited_src, version=1)
            syms_b_dirty_raw, _ = client_b.request(
                "textDocument/documentSymbol", {"textDocument": {"uri": lib_rs.as_uri()}}
            )
            syms_b_dirty = flatten_doc_symbols(syms_b_dirty_raw)

            multi_ok = (
                a_clean_ok
                and b_ready
                and ("regular_only" in syms_a_dirty)
                and ("edited_here" in syms_a_dirty)
                and ("edited_for_b" not in syms_a_dirty)
                and ("extra_only" in syms_b_dirty)
                and ("edited_for_b" in syms_b_dirty)
                and ("edited_here" not in syms_b_dirty)
            )

            idle_ok = True
            idle_rss_before = proc_rss_mib(client_a.pid)
            idle_rss_after: float | None = None
            syms_a_after_idle: list[str] | None = None
            if include_idle:
                time.sleep(idle_wait_sec)
                idle_rss_after = proc_rss_mib(client_a.pid)
                syms_a_after_raw, _ = client_a.request(
                    "textDocument/documentSymbol", {"textDocument": {"uri": lib_rs.as_uri()}}
                )
                syms_a_after_idle = flatten_doc_symbols(syms_a_after_raw)
                idle_ok = syms_a_after_idle == syms_a_dirty

            return {
                "multi_client_ok": multi_ok,
                "a_dirty": syms_a_dirty,
                "b_dirty": syms_b_dirty,
                "idle_checked": include_idle,
                "idle_ok": idle_ok,
                "idle_rss_before_mib": idle_rss_before,
                "idle_rss_after_mib": idle_rss_after,
                "a_after_idle": syms_a_after_idle,
            }
        finally:
            if client_b is not None:
                client_b.close()
            client_a.close()


# ---------------------------------------------------------------------------
# Scenario 8: Deep Cross-Crate Re-Export Resolution + Retry Telemetry
# ---------------------------------------------------------------------------
def bench_deep_reexport(rsym_bin: pathlib.Path) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="rsym-guard-deep-", ignore_cleanup_errors=True) as td:
        ws = pathlib.Path(td) / "ws"
        builder = ws / "fake_clap_builder"
        facade = ws / "fake_clap"
        app = ws / "app"
        (builder / "src/parser/matches").mkdir(parents=True)
        (builder / "src/builder").mkdir(parents=True)
        (facade / "src").mkdir(parents=True)
        (app / "src").mkdir(parents=True)

        (ws / "Cargo.toml").write_text(
            '[workspace]\nmembers = ["fake_clap_builder", "fake_clap", "app"]\nresolver = "2"\n',
            encoding="utf-8",
        )
        (builder / "Cargo.toml").write_text(
            '[package]\nname = "fake_clap_builder"\nversion = "0.1.0"\nedition = "2024"\n',
            encoding="utf-8",
        )
        (builder / "src/lib.rs").write_text(
            "pub use crate::builder::Arg;\npub use crate::parser::ArgMatches;\npub mod builder;\npub mod parser;\n",
            encoding="utf-8",
        )
        (builder / "src/builder/mod.rs").write_text("/// Arg doc.\npub struct Arg;\n", encoding="utf-8")
        (builder / "src/parser/mod.rs").write_text(
            "mod matches;\npub use self::matches::ArgMatches;\n", encoding="utf-8"
        )
        (builder / "src/parser/matches/mod.rs").write_text(
            "mod arg_matches;\npub use arg_matches::ArgMatches;\n", encoding="utf-8"
        )
        (builder / "src/parser/matches/arg_matches.rs").write_text(
            "/// Parsed CLI argument matches.\npub struct ArgMatches;\n", encoding="utf-8"
        )
        (facade / "Cargo.toml").write_text(
            '[package]\nname = "fake_clap"\nversion = "0.1.0"\nedition = "2024"\n'
            '[dependencies]\nfake_clap_builder = { path = "../fake_clap_builder" }\n',
            encoding="utf-8",
        )
        (facade / "src/lib.rs").write_text("pub use fake_clap_builder::*;\n", encoding="utf-8")
        (app / "Cargo.toml").write_text(
            '[package]\nname = "app"\nversion = "0.1.0"\nedition = "2024"\n'
            '[dependencies]\nfake_clap = { path = "../fake_clap" }\n',
            encoding="utf-8",
        )
        app_lib = app / "src/lib.rs"
        app_src = (
            "use fake_clap::{Arg, ArgMatches};\n"
            "pub struct LocalOnly;\n"
            "pub fn parse(_a: Arg, _m: ArgMatches) { let _ = LocalOnly::no_such_assoc(); }\n"
        )
        app_lib.write_text(app_src, encoding="utf-8")

        world = pathlib.Path(td) / "world.ridx"
        shards = pathlib.Path(td) / "shards"
        idx_res = run_child_measured(
            [
                str(rsym_bin),
                "index",
                "--no-std",
                "--manifest-path",
                str(ws / "Cargo.toml"),
                "--world",
                str(world),
                "--cache-dir",
                str(shards),
            ]
        )
        if idx_res["rc"] != 0:
            return {"ok": False, "error": idx_res["stderr"]}

        def run_hover(needle: str, tok: str) -> tuple[int, dict[str, Any], float]:
            ln0, ch0 = find_line_col_0based(app_src, needle, tok)
            pos = f"{app_lib}:{ln0 + 1}:{ch0 + 1}"
            res = run_child_measured(
                [
                    str(rsym_bin),
                    "--format",
                    "agent",
                    "--stats",
                    "--world",
                    str(world),
                    "--cache-dir",
                    str(shards),
                    "--fresh",
                    "allow",
                    "hover",
                    pos,
                ]
            )
            payload = json.loads(res["stdout"].strip()) if res["stdout"].strip() else {}
            return res["rc"], payload, res["wall_ms"]

        rc_deep, deep_js, deep_ms = run_hover("_m: ArgMatches", "ArgMatches")
        rc_shallow, shallow_js, shallow_ms = run_hover("_a: Arg", "Arg")
        _, missing_js, _ = run_hover("no_such_assoc", "no_such_assoc")

        deep_target = deep_js.get("target") or {}
        deep_docs = deep_target.get("docs") or deep_js.get("docs") or ""
        deep_ok = (
            rc_deep == 0
            and deep_js.get("resolution") == "unique"
            and deep_target.get("path", "").endswith("ArgMatches")
            and "Parsed CLI argument matches." in deep_docs
        )
        shallow_ok = rc_shallow == 0 and (shallow_js.get("target") or {}).get("path", "").endswith("Arg")

        deep_retry = (deep_js.get("stats") or {}).get("deep_retry")
        shallow_retry = (shallow_js.get("stats") or {}).get("deep_retry")
        missing_retry = (missing_js.get("stats") or {}).get("deep_retry")

        telemetry_ok = True
        attempts = None
        successes = None
        success_rate = None
        extra_steps = None
        if isinstance(deep_retry, dict):
            attempts = int(deep_retry.get("attempts", 0))
            successes = int(deep_retry.get("successes", 0))
            extra_steps = int(deep_retry.get("extra_steps", 0))
            success_rate = (successes / attempts) if attempts > 0 else 0.0
            shallow_attempts = int((shallow_retry or {}).get("attempts", 0))
            missing_attempts = int((missing_retry or {}).get("attempts", 0))
            telemetry_ok = (
                attempts >= 1
                and successes >= 1
                and extra_steps <= 500
                and shallow_attempts == 0
                and missing_attempts == 0
            )

        return {
            "ok": deep_ok and shallow_ok and telemetry_ok,
            "deep_hover_ok": deep_ok,
            "shallow_hover_ok": shallow_ok,
            "telemetry_ok": telemetry_ok,
            "deep_hover_ms": deep_ms,
            "shallow_hover_ms": shallow_ms,
            "retry_attempts": attempts,
            "retry_successes": successes,
            "retry_success_rate": success_rate,
            "retry_extra_steps": extra_steps,
        }


# ---------------------------------------------------------------------------
# Scenario 9: Built-in Completion Correctness, Negative Assertions & Latency
# ---------------------------------------------------------------------------
def bench_completion_guard(rsym_bin: pathlib.Path, lsp_bin: pathlib.Path) -> dict[str, Any]:
    """Self-contained completion guard covering visibility, method shadowing, nested cfg_attr,
    lazy auto-import resolve, negative Send trait bounds, fuzzy matching, repeat, typing & miss."""
    with tempfile.TemporaryDirectory(prefix="rsym-guard-comp-", ignore_cleanup_errors=True) as td:
        ws = pathlib.Path(td) / "ws"
        (ws / "src/flags").mkdir(parents=True)
        (ws / "Cargo.toml").write_text(
            '[package]\nname = "comp_guard"\nversion = "0.1.0"\nedition = "2024"\n',
            encoding="utf-8",
        )
        (ws / "src/flags/mod.rs").write_text(
            "pub(crate) use self::hiargs::HiArgs;\nmod hiargs;\n",
            encoding="utf-8",
        )
        (ws / "src/flags/hiargs.rs").write_text(
            "pub(crate) struct HiArgs {\n"
            "    binary: bool,\n"
            "    mode: u8,\n"
            "    stats: u8,\n"
            "    pub(super) super_only: u8,\n"
            "    pub(in crate::flags) flags_only: u8,\n"
            "    pub(crate) visible_flag: bool,\n"
            "}\n"
            "impl HiArgs {\n"
            "    fn private_helper(&self) {}\n"
            "    pub(crate) fn mode(&self) -> u8 { self.mode }\n"
            "    pub(crate) fn stats(&self) -> u8 { self.stats }\n"
            "    pub(crate) fn haystack_builder(&self) -> bool { self.visible_flag }\n"
            "}\n",
            encoding="utf-8",
        )
        (ws / "src/extra.rs").write_text("pub struct ExportedToken;\n", encoding="utf-8")
        lib_rs = ws / "src/lib.rs"
        lib_src = (
            "mod extra;\n"
            "mod flags;\n"
            "use crate::flags::HiArgs;\n"
            "pub struct NotSend;\n"
            "impl !Send for NotSend {}\n"
            "pub struct RgProbe<T>(T);\n"
            "impl<T: Send> RgProbe<T> { pub fn send_only(&self) {} }\n"
            "pub fn search_parallel(\n"
            "    #[cfg_attr(all(), cfg(any()))]\n"
            "    windows_only: bool,\n"
            "    args: &HiArgs,\n"
            "    mode: u8,\n"
            ") -> bool { let _ = (args, mode); true }\n"
            "pub fn driver(args: &HiArgs, ok: RgProbe<u32>, bad: RgProbe<NotSend>) {\n"
            "    let _ = args.haystack_builder();\n"
            "    let _ = args.mode();\n"
            "    let _ = args.stats();\n"
            "    let _ = search_parallel(args, 0);\n"
            "    ok.send_only();\n"
            "    bad.send_only();\n"
            "}\n"
        )
        lib_rs.write_text(lib_src, encoding="utf-8")

        world = pathlib.Path(td) / "world.ridx"
        shards = pathlib.Path(td) / "shards"
        idx_res = run_child_measured(
            [
                str(rsym_bin),
                "index",
                "--no-std",
                "--manifest-path",
                str(ws / "Cargo.toml"),
                "--world",
                str(world),
                "--cache-dir",
                str(shards),
            ]
        )
        if idx_res["rc"] != 0:
            return {"ok": False, "error": idx_res["stderr"]}

        lsp = LspClient(lsp_bin, ws / "Cargo.toml", world, shards, ["--no-std", "--no-proc-macros"])
        try:
            lsp.initialize(ws, with_completion_caps=True)
            ver = 1
            lsp.did_open(lib_rs, lib_src, version=ver)
            # Warmup
            ln_hay, col_hay = find_line_col_0based(lib_src, "args.haystack_builder()", "haystack_builder")
            lsp.complete(lib_rs, ln_hay, col_hay + 3)

            # 1. Visibility & negative/forbidden assertions on `args.` (non-call dot site so fields are valid)
            ver += 1
            lsp.did_change_range(lib_rs, ver, ln_hay, col_hay, ln_hay, col_hay + len("haystack_builder()"), "")
            dot_items, _, dot_bytes = lsp.complete(lib_rs, ln_hay, col_hay)
            dot_pairs = [(it.get("label"), it.get("kind")) for it in dot_items]
            forbidden_dot = [
                ("binary", 5),
                ("mode", 5),
                ("stats", 5),
                ("super_only", 5),
                ("flags_only", 5),
                ("private_helper", 2),
            ]
            hay_rank = next(
                (i + 1 for i, it in enumerate(dot_items) if it.get("label") == "haystack_builder"),
                999,
            )
            vis_ok = (
                all(f not in dot_pairs for f in forbidden_dot)
                and ("haystack_builder", 2) in dot_pairs
                and ("visible_flag", 5) in dot_pairs
                and hay_rank <= 5
            )
            ver += 1
            lsp.did_change_range(lib_rs, ver, ln_hay, col_hay, ln_hay, col_hay, "haystack_builder()")

            # 2. Method-shadowing & forbidden-field prefix checks (`args.mo`, `args.sta`, `args.bin`)
            shadow_ok = True
            for pfx, exp_lbl, exp_kind in [("mo", "mode", 2), ("sta", "stats", 2), ("bin", None, None)]:
                ver += 1
                lsp.did_change_range(lib_rs, ver, ln_hay, col_hay, ln_hay, col_hay + len("haystack_builder"), pfx)
                items, _, _ = lsp.complete(lib_rs, ln_hay, col_hay + len(pfx))
                ver += 1
                lsp.did_change_range(lib_rs, ver, ln_hay, col_hay, ln_hay, col_hay + len(pfx), "haystack_builder")
                if exp_lbl is None:
                    if any(it.get("label") == "binary" for it in items):
                        shadow_ok = False
                else:
                    if not items or items[0].get("label") != exp_lbl or items[0].get("kind") != exp_kind:
                        shadow_ok = False

            # 3. Fuzzy checks (`hsb`, `ystb`)
            fuzzy_ok = True
            for pfx in ("hsb", "ystb"):
                ver += 1
                lsp.did_change_range(lib_rs, ver, ln_hay, col_hay, ln_hay, col_hay + len("haystack_builder"), pfx)
                items, _, _ = lsp.complete(lib_rs, ln_hay, col_hay + len(pfx))
                ver += 1
                lsp.did_change_range(lib_rs, ver, ln_hay, col_hay, ln_hay, col_hay + len(pfx), "haystack_builder")
                if not any(it.get("label") == "haystack_builder" for it in items):
                    fuzzy_ok = False

            # 4. Nested cfg_attr snippet + auto-import resolve + Send bound checks
            probe_src = (
                lib_src
                + "\nfn _guard_extra(ok: RgProbe<u32>, bad: RgProbe<NotSend>) {\n"
                + "    let _ = search_pa;\n"
                + "    let _ = ExportedTok;\n"
                + "    ok.sen;\n"
                + "    bad.sen;\n"
                + "}\n"
            )
            ver += 1
            lsp.did_change(lib_rs, probe_src, version=ver)
            ln_sp, col_sp = find_line_col_0based(probe_src, "let _ = search_pa;", "search_pa")
            sp_items, _, _ = lsp.complete(lib_rs, ln_sp, col_sp + len("search_pa"))
            sp_item = next((it for it in sp_items if it.get("label") == "search_parallel"), None)
            cfg_attr_ok = bool(sp_item) and sp_item.get("insertText") == "search_parallel(${1:args}, ${2:mode})$0"

            ln_ai, col_ai = find_line_col_0based(probe_src, "let _ = ExportedTok;", "ExportedTok")
            ai_items, _, _ = lsp.complete(lib_rs, ln_ai, col_ai + len("ExportedTok"))
            ai_item = next((it for it in ai_items if it.get("label") == "ExportedToken"), None)
            resolve_times: list[float] = []
            auto_import_ok = False
            if ai_item:
                for _ in range(5):
                    resolved, r_ms = lsp.request("completionItem/resolve", ai_item)
                    resolve_times.append(r_ms)
                    edits = resolved.get("additionalTextEdits") or []
                    if _verify_auto_import_edits(
                        "crate::extra::ExportedToken",
                        edits,
                        base_text=probe_src,
                        cursor_line=ln_ai,
                        cursor_col=col_ai + len("ExportedTok"),
                    ):
                        auto_import_ok = True

            ln_ok, col_ok = find_line_col_0based(probe_src, "ok.sen;", "sen")
            ok_items, _, _ = lsp.complete(lib_rs, ln_ok, col_ok + 3)
            ln_bad, col_bad = find_line_col_0based(probe_src, "bad.sen;", "sen")
            bad_items, _, _ = lsp.complete(lib_rs, ln_bad, col_bad + 3)
            bounds_ok = any(it.get("label") == "send_only" for it in ok_items) and not any(
                it.get("label") == "send_only" for it in bad_items
            )

            # Restore clean source and measure edit, repeat, consecutive typing & miss latencies
            ver += 1
            lsp.did_change(lib_rs, lib_src, version=ver)
            edit_ms: list[float] = []
            repeat_ms: list[float] = []
            typing_ms: list[float] = []
            miss_ms: list[float] = []
            for _ in range(12):
                ver += 1
                lsp.did_change_range(lib_rs, ver, ln_hay, col_hay + 3, ln_hay, col_hay + len("haystack_builder"), "")
                _, dt1, _ = lsp.complete(lib_rs, ln_hay, col_hay + 3)
                _, dt2, _ = lsp.complete(lib_rs, ln_hay, col_hay + 3)
                ver += 1
                lsp.did_change_range(lib_rs, ver, ln_hay, col_hay + 3, ln_hay, col_hay + 3, "stack_builder")
                edit_ms.append(dt1)
                repeat_ms.append(dt2)

            for _ in range(6):
                ver += 1
                lsp.did_change_range(lib_rs, ver, ln_hay, col_hay, ln_hay, col_hay + len("haystack_builder"), "")
                _, dt0, _ = lsp.complete(lib_rs, ln_hay, col_hay)
                typing_ms.append(dt0)
                cur = col_hay
                for ch in "hays":
                    ver += 1
                    lsp.did_change_range(lib_rs, ver, ln_hay, cur, ln_hay, cur, ch)
                    cur += 1
                    _, dt, _ = lsp.complete(lib_rs, ln_hay, cur)
                    typing_ms.append(dt)
                ver += 1
                lsp.did_change_range(lib_rs, ver, ln_hay, col_hay, ln_hay, cur, "haystack_builder")

            for _ in range(10):
                ver += 1
                lsp.did_change_range(
                    lib_rs, ver, ln_hay, col_hay, ln_hay, col_hay + len("haystack_builder"), "nonexistent_method_xyz"
                )
                _, dt, _ = lsp.complete(lib_rs, ln_hay, col_hay + len("nonexistent_method_xyz"))
                miss_ms.append(dt)
                ver += 1
                lsp.did_change_range(
                    lib_rs, ver, ln_hay, col_hay, ln_hay, col_hay + len("nonexistent_method_xyz"), "haystack_builder"
                )

            return {
                "ok": vis_ok and shadow_ok and fuzzy_ok and cfg_attr_ok and auto_import_ok and bounds_ok,
                "checks": {
                    "visibility": vis_ok,
                    "method_shadowing": shadow_ok,
                    "fuzzy": fuzzy_ok,
                    "nested_cfg_attr": cfg_attr_ok,
                    "auto_import_resolve": auto_import_ok,
                    "trait_bounds": bounds_ok,
                },
                "dot_candidates": len(dot_items),
                "dot_payload_bytes": dot_bytes,
                "haystack_rank": hay_rank,
                "edit_p50_ms": percentile(edit_ms, 50),
                "repeat_p50_ms": percentile(repeat_ms, 50),
                "typing_p50_ms": percentile(typing_ms, 50),
                "typing_p95_ms": percentile(typing_ms, 95),
                "miss_p50_ms": percentile(miss_ms, 50),
                "resolve_p50_ms": percentile(resolve_times, 50),
            }
        finally:
            lsp.close()


# ---------------------------------------------------------------------------
# Scenario 10: Optional Public-Project Ripgrep Completion Replay
# ---------------------------------------------------------------------------
RIPGREP_FILES = [
    "crates/core/main.rs",
    "crates/core/flags/hiargs.rs",
    "crates/ignore/src/walk.rs",
    "crates/ignore/src/dir.rs",
    "crates/globset/src/lib.rs",
]

RIPGREP_SITES: list[tuple[str, str, str, str, str, int]] = [
    # Fixed 30 real-source ripgrep 14.1.1 completion sites (22 orig + 8 new8) matching Section 6.3.
    ("args_hay_dot", "orig", "crates/core/main.rs", "let haystack_builder = args.haystack_builder();", "haystack_builder", 0),
    ("args_hay_pfx", "orig", "crates/core/main.rs", "let haystack_builder = args.haystack_builder();", "haystack_builder", 3),
    ("args_stdout", "orig", "crates/core/main.rs", "args.printer(mode, args.stdout()),", "stdout", 3),
    ("main_hiargs", "orig", "crates/core/main.rs", "fn search(args: &HiArgs, mode: SearchMode) -> anyhow::Result<bool> {", "HiArgs", 4),
    ("walkstate_cont", "orig", "crates/core/main.rs", "None => return WalkState::Continue,", "Continue", 3),
    ("instant_now", "orig", "crates/core/main.rs", "let started_at = std::time::Instant::now();", "now", 2),
    ("args_build_par", "orig", "crates/core/main.rs", "args.walk_builder()?.build_parallel().run(|| {", "build_parallel", 8),
    ("low_column", "orig", "crates/core/flags/hiargs.rs", "let column = low.column.unwrap_or(low.vimgrep);", "column", 3),
    ("hiargs_colors", "orig", "crates/core/flags/hiargs.rs", "            colors,", "colors", 4),
    ("ignore_walkb", "orig", "crates/core/flags/hiargs.rs", "let mut builder = ignore::WalkBuilder::new(&self.paths.paths[0]);", "WalkBuilder", 5),
    ("builder_add_ig", "orig", "crates/core/flags/hiargs.rs", "if let Some(err) = builder.add_ignore(path) {", "add_ignore", 6),
    ("path_metadata", "orig", "crates/core/flags/hiargs.rs", "let time = s.path().metadata().and_then(|m| get(&m)).ok();", "metadata", 4),
    ("paths_push", "orig", "crates/ignore/src/walk.rs", "self.paths.push(path.as_ref().to_path_buf());", "push", 2),
    ("ft_is_dir", "orig", "crates/ignore/src/walk.rs", "self.file_type().map(|ft| ft.is_dir()).unwrap_or(false)", "is_dir", 4),
    ("path_to_path_buf", "orig", "crates/ignore/src/walk.rs", "self.paths.push(path.as_ref().to_path_buf());", "to_path_buf", 5),
    ("it_and_then", "orig", "crates/ignore/src/walk.rs", "let ev = match self.it.as_mut().and_then(|it| it.next()) {", "and_then", 5),
    ("it_skip_dir", "orig", "crates/ignore/src/walk.rs", "self.it.as_mut().unwrap().it.skip_current_dir();", "skip_current_dir", 8),
    ("iter_collect_tf", "orig", "crates/ignore/src/walk.rs", "deques.iter().map(Deque::stealer).collect::<Vec<_>>(),", "collect", 3),
    ("glob_is_match", "orig", "crates/globset/src/lib.rs", "self.is_match_candidate(&Candidate::new(path.as_ref()))", "is_match_candidate", 10),
    ("into_dedup", "orig", "crates/globset/src/lib.rs", "into.dedup();", "dedup", 3),
    ("ms_basename", "orig", "crates/globset/src/lib.rs", "MatchStrategy::BasenameLiteral(lit) => {", "BasenameLiteral", 4),
    ("pats_enumerate", "orig", "crates/globset/src/lib.rs", "for (i, p) in pats.iter().enumerate() {", "enumerate", 3),
    ("printer_clear", "new8", "crates/core/main.rs", "searcher.printer().get_mut().clear();", "clear", 3),
    ("md_modified", "new8", "crates/core/flags/hiargs.rs", "attach_timestamps(haystacks, |md| md.modified()).collect()", "modified", 3),
    ("steal_batch", "new8", "crates/ignore/src/walk.rs", ".map(|s| s.steal_batch_and_pop(&self.deque))", "steal_batch_and_pop", 8),
    ("md_dev", "new8", "crates/ignore/src/walk.rs", "path.as_ref().metadata().map(|md| md.dev())", "dev", 2),
    ("patset_clear", "new8", "crates/globset/src/lib.rs", "patset.clear();", "clear", 3),
    ("exts_push", "new8", "crates/globset/src/lib.rs", "exts.get_mut(&ext).unwrap().push((global_index, compiled));", "push", 2),
    ("compiled_get", "new8", "crates/ignore/src/dir.rs", "if let Some(weak) = compiled.get(parent.as_os_str()) {", "get", 2),
    ("weak_upgrade", "new8", "crates/ignore/src/dir.rs", "if let Some(prebuilt) = weak.upgrade() {", "upgrade", 3),
]


def _locate_site(text: str, needle_line: str, ident: str) -> tuple[int, int]:
    for idx, line in enumerate(text.splitlines()):
        if needle_line in line:
            for pat in ("." + ident, "::" + ident):
                if pat in line:
                    return idx, line.index(pat) + len(pat) - len(ident)
            return idx, line.index(ident)
    raise ValueError(f"Could not locate {ident!r} in {needle_line!r}")


def _expand_snippet(text: str) -> str:
    # Expand LSP snippet placeholders `${1:default}` -> `default` and strip tabstops `$0`/`$1`.
    out = re.sub(r"\$\{\d+:([^}]*)\}", r"\1", text)
    return re.sub(r"\$\d+", "", out)


def _edit_range(e: dict[str, Any], prefer_replace: bool = True) -> dict[str, Any]:
    if "range" in e:
        return e["range"]
    return e["replace"] if (prefer_replace and "replace" in e) else e["insert"]


def _apply_lsp_edits(src: str, edits: list[dict[str, Any]], prefer_replace: bool = True) -> str:
    lines = src.splitlines(keepends=True)
    def pos_to_idx(ln: int, ch: int) -> int:
        if ln >= len(lines):
            return len(src)
        base = sum(len(l) for l in lines[:ln])
        # Convert UTF-16 code units to Python str index on this line.
        line = lines[ln]
        u16 = 0
        for i, c in enumerate(line):
            if u16 >= ch:
                return base + i
            u16 += 2 if ord(c) > 0xFFFF else 1
        return base + len(line)

    indexed = []
    for e in edits:
        r = _edit_range(e, prefer_replace=prefer_replace)
        indexed.append(
            (
                pos_to_idx(r["start"]["line"], r["start"]["character"]),
                pos_to_idx(r["end"]["line"], r["end"]["character"]),
                e["newText"],
            )
        )
    out = src
    for s, e, nt in sorted(indexed, key=lambda x: (x[0], x[1]), reverse=True):
        out = out[:s] + nt + out[e:]
    return out


def _apply_completion_on_edited_src(
    edited_src: str,
    ln: int,
    prefix_start_col: int,
    cursor_col: int,
    item: dict[str, Any],
    resolved: dict[str, Any] | None = None,
    strict_resolve_support: bool = False,
    replace_end_col: int | None = None,
    prefer_replace: bool = True,
) -> str:
    edits: list[dict[str, Any]] = []
    if strict_resolve_support:
        merged_te = item.get("textEdit")
    else:
        merged_te = (resolved.get("textEdit") if resolved else None) or item.get("textEdit")
    if merged_te:
        te = dict(merged_te)
        if item.get("insertTextFormat") == 2:
            te["newText"] = _expand_snippet(te["newText"])
        edits.append(te)
    else:
        raw = item.get("insertText") if item.get("insertText") is not None else item["label"]
        if item.get("insertTextFormat") == 2:
            raw = _expand_snippet(raw)
        end_c = replace_end_col if replace_end_col is not None else cursor_col
        edits.append(
            {
                "range": {
                    "start": {"line": ln, "character": prefix_start_col},
                    "end": {"line": ln, "character": end_c},
                },
                "newText": raw,
            }
        )
    if resolved and resolved.get("additionalTextEdits"):
        edits.extend(resolved["additionalTextEdits"])
    elif item.get("additionalTextEdits"):
        edits.extend(item["additionalTextEdits"])
    return _apply_lsp_edits(edited_src, edits, prefer_replace=prefer_replace)


def _bench_ripgrep_did_change_cpu(
    lsp_bin: pathlib.Path,
    rg_root: pathlib.Path,
    world_path: pathlib.Path,
    shards_dir: pathlib.Path,
    main_text: str,
    extra_args: list[str],
) -> tuple[float, float, float, float, float, float, bool]:
    """Measure pure `didChange`-only LSP CPU (ms) at dense (12 ms), paced (155 ms),
    unique-content 155 ms (+1.5 s settle), and unique-content 450 ms (+1.5 s settle) intervals,
    plus active syntax diagnostic latency/clear time and `fn gen() {}` Rust 2021 correctness."""
    main_p = rg_root / "crates/core/main.rs"
    ln, col = _locate_site(main_text, "let haystack_builder = args.haystack_builder();", "haystack_builder")
    del_start = col + 3
    removed = "haystack_builder"[3:]
    lsp = LspClient(lsp_bin, rg_root / "Cargo.toml", world_path, shards_dir, extra_args)
    try:
        lsp.initialize(rg_root, with_completion_caps=True)
        lsp.did_open(main_p, main_text, version=1)
        lsp.complete(main_p, ln, col + 3)
        time.sleep(0.35)
        ver = 1
        results: list[float] = []
        for interval_s in (0.012, 0.155):
            c0 = sample_proc_metrics(lsp.pid)["cpu_ms"]
            for _ in range(10):
                ver += 1
                lsp.did_change_range(main_p, ver, ln, del_start, ln, col + len("haystack_builder"), "")
                time.sleep(interval_s)
                ver += 1
                lsp.did_change_range(main_p, ver, ln, del_start, ln, del_start, removed)
                time.sleep(interval_s)
            time.sleep(0.25)
            c1 = sample_proc_metrics(lsp.pid)["cpu_ms"]
            results.append(max(0.0, c1 - c0))

        # Scenario C: 10 distinct insertions at 0:0 spaced 155 ms + 1.5 s settle.
        c0_u = sample_proc_metrics(lsp.pid)["cpu_ms"]
        for _ in range(10):
            ver += 1
            lsp.did_change_range(main_p, ver, 0, 0, 0, 0, " ")
            time.sleep(0.155)
        time.sleep(1.5)
        c1_u = sample_proc_metrics(lsp.pid)["cpu_ms"]
        unique_cpu_ms = max(0.0, c1_u - c0_u)

        # Scenario D: 10 distinct insertions at 0:0 spaced 450 ms + 1.5 s settle.
        c0_d = sample_proc_metrics(lsp.pid)["cpu_ms"]
        for _ in range(10):
            ver += 1
            lsp.did_change_range(main_p, ver, 0, 0, 0, 0, " ")
            time.sleep(0.450)
        time.sleep(1.5)
        c1_d = sample_proc_metrics(lsp.pid)["cpu_ms"]
        unique_450_cpu_ms = max(0.0, c1_d - c0_d)

        # Restore original text before measuring syntax diagnostic latency & accuracy.
        ver += 1
        lsp.did_change(main_p, main_text, version=ver)
        time.sleep(0.45)

        diag_lat_ms = 0.0
        diag_clear_ms = 0.0
        diag_ok = True
        if "--no-syntax-diagnostics" not in extra_args:
            uri = main_p.as_uri()
            # 1. Inject real syntax error and measure publishDiagnostics latency.
            ver += 1
            lsp.did_change(main_p, main_text + "\nfn rg_diag() { let a = ; }\n", version=ver)
            lat, diags = lsp.wait_for_publish_diagnostics(uri, lambda ds: len(ds) > 0, timeout_s=2.5)
            if lat is None:
                diag_ok = False
            else:
                diag_lat_ms = lat
            # 2. Fix syntax error and measure clear latency.
            ver += 1
            lsp.did_change(main_p, main_text + "\nfn rg_diag() { let _a = 1; }\n", version=ver)
            clr, _ = lsp.wait_for_publish_diagnostics(uri, lambda ds: len(ds) == 0, timeout_s=2.5)
            if clr is None:
                diag_ok = False
            else:
                diag_clear_ms = clr
            # 3. Rust 2021 `fn gen() {}` must NOT emit a bogus `expected a name` diagnostic.
            ver += 1
            lsp.did_change(main_p, main_text + "\nfn gen() {}\n", version=ver)
            bad, _ = lsp.wait_for_publish_diagnostics(uri, lambda ds: len(ds) > 0, timeout_s=0.6)
            if bad is not None:
                diag_ok = False
            # 4. Combined `fn gen() {}` + real syntax error MUST still emit diagnostics.
            ver += 1
            lsp.did_change(main_p, main_text + "\nfn gen() {}\nfn rg_broken() { let a = ; }\n", version=ver)
            comb_lat, _ = lsp.wait_for_publish_diagnostics(uri, lambda ds: len(ds) > 0, timeout_s=2.5)
            if comb_lat is None:
                diag_ok = False
            ver += 1
            lsp.did_change(main_p, main_text, version=ver)

        return results[0], results[1], unique_cpu_ms, unique_450_cpu_ms, diag_lat_ms, diag_clear_ms, diag_ok
    finally:
        lsp.close()


def bench_ripgrep_completion(
    lsp_bin: pathlib.Path,
    rg_root: pathlib.Path,
    world_path: pathlib.Path,
    shards_dir: pathlib.Path,
    seed: int,
    replay_passes: int = 2,
    include_idle: bool = False,
    idle_wait_sec: float = 36.0,
) -> dict[str, Any]:
    texts = {rel: (rg_root / rel).read_text(encoding="utf-8") for rel in RIPGREP_FILES}
    versions = {rel: 1 for rel in RIPGREP_FILES}
    located = [
        (sid, grp, rel, *_locate_site(texts[rel], needle, ident), ident, keep)
        for sid, grp, rel, needle, ident, keep in RIPGREP_SITES
    ]

    lsp = LspClient(lsp_bin, rg_root / "Cargo.toml", world_path, shards_dir, ["--no-proc-macros"])
    try:
        lsp.initialize(rg_root, with_completion_caps=True)
        for rel in RIPGREP_FILES:
            lsp.did_open(rg_root / rel, texts[rel], version=versions[rel])
        main_p = rg_root / "crates/core/main.rs"
        lsp.complete(main_p, 108, 30)
        initial_ready_mem = sample_proc_metrics(lsp.pid)

        # Warm up all 30 sites once so phased memory captures post-warmup vs active replay cleanly.
        for _, _, rel, ln, col, ident, keep in located:
            lsp.complete(rg_root / rel, ln, col + keep)
        warmup_mem = sample_proc_metrics(lsp.pid)
        peak_rss_seen = max(initial_ready_mem["peak_rss_mib"], warmup_mem["peak_rss_mib"])

        orig_edit: list[float] = []
        orig_repeat: list[float] = []
        new8_edit: list[float] = []
        new8_repeat: list[float] = []
        all30_edit: list[float] = []
        all30_repeat: list[float] = []
        cand_counts: list[int] = []
        payload_bytes: list[int] = []
        site_stats: dict[str, dict[str, Any]] = {
            sid: {
                "attempts": 0,
                "hit_count": 0,
                "repeat_hit_count": 0,
                "top1_count": 0,
                "top5_count": 0,
                "correct_insert_count": 0,
                "invalid_insert_count": 0,
                "edit_ms": [],
                "repeat_ms": [],
            }
            for sid, *_ in RIPGREP_SITES
        }

        rng = random.Random(seed)
        cpu_before_replay = sample_proc_metrics(lsp.pid)["cpu_ms"]
        for _ in range(replay_passes):
            order = list(located)
            rng.shuffle(order)
            for sid, grp, rel, ln, col, ident, keep in order:
                path = rg_root / rel
                del_start = col + keep
                removed = ident[keep:]
                versions[rel] += 1
                # Measure full edit+completion latency starting BEFORE didChange (Sec 24.3).
                t_edit0 = time.perf_counter()
                lsp.did_change_range(path, versions[rel], ln, del_start, ln, col + len(ident), "")
                items1, _, b1 = lsp.complete(path, ln, del_start)
                dt1 = (time.perf_counter() - t_edit0) * 1000.0
                items2, dt2, _ = lsp.complete(path, ln, del_start)
                versions[rel] += 1
                lsp.did_change_range(path, versions[rel], ln, del_start, ln, del_start, removed)

                st = site_stats[sid]
                st["attempts"] += 1
                match_idx = next((i for i, it in enumerate(items1) if it.get("label") == ident), None)
                if any(it.get("label") == ident for it in items2):
                    st["repeat_hit_count"] += 1
                if match_idx is not None:
                    st["hit_count"] += 1
                    if match_idx == 0:
                        st["top1_count"] += 1
                    if match_idx < 5:
                        st["top5_count"] += 1
                    # Verify FULL-FILE verbatim restoration (catches spurious edits anywhere in file!).
                    full_edited = _apply_lsp_edits(
                        texts[rel],
                        [
                            {
                                "range": {
                                    "start": {"line": ln, "character": del_start},
                                    "end": {"line": ln, "character": col + len(ident)},
                                },
                                "newText": "",
                            }
                        ],
                    )
                    restored_full = _apply_completion_on_edited_src(
                        full_edited, ln, col, del_start, items1[match_idx], strict_resolve_support=True
                    )
                    if restored_full == texts[rel]:
                        st["correct_insert_count"] += 1
                    else:
                        st["invalid_insert_count"] += 1
                else:
                    st["invalid_insert_count"] += 1

                st["edit_ms"].append(dt1)
                st["repeat_ms"].append(dt2)
                cand_counts.append(len(items1))
                payload_bytes.append(b1)
                all30_edit.append(dt1)
                all30_repeat.append(dt2)
                if grp == "orig":
                    orig_edit.append(dt1)
                    orig_repeat.append(dt2)
                else:
                    new8_edit.append(dt1)
                    new8_repeat.append(dt2)
        cpu_after_replay = sample_proc_metrics(lsp.pid)["cpu_ms"]
        completion_cpu_ms_per_round = max(0.0, cpu_after_replay - cpu_before_replay) / max(1, replay_passes)
        active_mem = sample_proc_metrics(lsp.pid)
        peak_rss_seen = max(peak_rss_seen, active_mem["peak_rss_mib"])

        # Consecutive char-by-char typing on the 3 report locations (checking target survival at every keystroke!)
        typing_specs = [
            ("crates/core/main.rs", "let haystack_builder = args.haystack_builder();", "haystack_builder", "hays"),
            ("crates/core/flags/hiargs.rs", "let column = low.column.unwrap_or(low.vimgrep);", "column", "co"),
            ("crates/core/flags/hiargs.rs", "if let Some(err) = builder.add_ignore(path) {", "add_ignore", "add_"),
        ]
        typing_ms: list[float] = []
        typing_hits = 0
        typing_total = 0
        args_dot_count = 0
        args_dot_priv_fields = 0
        args_dot_hay_rank = 999
        for _ in range(3):
            for rel, needle, ident, typed in typing_specs:
                path = rg_root / rel
                ln, col = _locate_site(texts[rel], needle, ident)
                versions[rel] += 1
                lsp.did_change_range(path, versions[rel], ln, col, ln, col + len(ident), "")
                items0, dt0, _ = lsp.complete(path, ln, col)
                typing_ms.append(dt0)
                typing_total += 1
                if any(it.get("label") == ident for it in items0):
                    typing_hits += 1
                if rel == "crates/core/main.rs" and ident == "haystack_builder":
                    args_dot_count = len(items0)
                    args_dot_priv_fields = sum(1 for it in items0 if it.get("kind") == 5)
                    args_dot_hay_rank = next(
                        (i + 1 for i, it in enumerate(items0) if it.get("label") == "haystack_builder"),
                        999,
                    )
                cur = col
                for ch in typed:
                    versions[rel] += 1
                    lsp.did_change_range(path, versions[rel], ln, cur, ln, cur, ch)
                    cur += 1
                    t_items, dt, _ = lsp.complete(path, ln, cur)
                    typing_ms.append(dt)
                    typing_total += 1
                    if any(it.get("label") == ident for it in t_items):
                        typing_hits += 1
                versions[rel] += 1
                lsp.did_change_range(path, versions[rel], ln, col, ln, cur, ident)

        # Nonexistent prefix miss path
        miss_ms: list[float] = []
        main_rel = "crates/core/main.rs"
        ln_h, col_h = _locate_site(
            texts[main_rel], "let haystack_builder = args.haystack_builder();", "haystack_builder"
        )
        for _ in range(10):
            versions[main_rel] += 1
            lsp.did_change_range(
                main_p, versions[main_rel], ln_h, col_h, ln_h, col_h + len("haystack_builder"), "nonexistent_method_xyz"
            )
            _, dt, _ = lsp.complete(main_p, ln_h, col_h + len("nonexistent_method_xyz"))
            miss_ms.append(dt)
            versions[main_rel] += 1
            lsp.did_change_range(
                main_p, versions[main_rel], ln_h, col_h, ln_h, col_h + len("nonexistent_method_xyz"), "haystack_builder"
            )

        # Positive & negative semantic checks
        shadow_ok = True
        for pfx, exp_lbl, exp_kind in [("mo", "mode", 2), ("sta", "stats", 2), ("bin", None, None)]:
            versions[main_rel] += 1
            lsp.did_change_range(main_p, versions[main_rel], ln_h, col_h, ln_h, col_h + len("haystack_builder"), pfx)
            items, _, _ = lsp.complete(main_p, ln_h, col_h + len(pfx))
            versions[main_rel] += 1
            lsp.did_change_range(main_p, versions[main_rel], ln_h, col_h, ln_h, col_h + len(pfx), "haystack_builder")
            if exp_lbl is None:
                if any(it.get("label") == "binary" for it in items):
                    shadow_ok = False
            elif not items or items[0].get("label") != exp_lbl or items[0].get("kind") != exp_kind:
                shadow_ok = False

        fuzzy_ok = True
        for pfx in ("hsb", "ystb"):
            versions[main_rel] += 1
            lsp.did_change_range(main_p, versions[main_rel], ln_h, col_h, ln_h, col_h + len("haystack_builder"), pfx)
            items, _, _ = lsp.complete(main_p, ln_h, col_h + len(pfx))
            versions[main_rel] += 1
            lsp.did_change_range(main_p, versions[main_rel], ln_h, col_h, ln_h, col_h + len(pfx), "haystack_builder")
            if not any(it.get("label") == "haystack_builder" for it in items):
                fuzzy_ok = False

        mod_cfg = texts[main_rel].replace(
            "fn search_parallel(args: &HiArgs, mode: SearchMode) -> anyhow::Result<bool> {",
            "fn search_parallel(\n    #[cfg_attr(unix, cfg(windows))]\n    windows_only: bool,\n    args: &HiArgs,\n    mode: SearchMode,\n) -> anyhow::Result<bool> {",
            1,
        ).replace(
            "Mode::Search(mode) => search_parallel(&args, mode)?,",
            "Mode::Search(mode) => search_pa",
            1,
        )
        versions[main_rel] += 1
        lsp.did_change(main_p, mod_cfg, version=versions[main_rel])
        c_ln, c_col = _locate_site(mod_cfg, "Mode::Search(mode) => search_pa", "search_pa")
        c_items, _, _ = lsp.complete(main_p, c_ln, c_col + len("search_pa"))
        sp_it = next((it for it in c_items if it.get("label") == "search_parallel"), None)
        cfg_attr_ok = bool(sp_it) and sp_it.get("insertText") == "search_parallel(${1:args}, ${2:mode})$0"

        disp_src = texts[main_rel] + "\nfn rg_show<T: Displa>() {}\n"
        versions[main_rel] += 1
        lsp.did_change(main_p, disp_src, version=versions[main_rel])
        d_ln = len(disp_src.splitlines()) - 1
        d_col = disp_src.splitlines()[d_ln].index("Displa") + len("Displa")
        d_items, _, _ = lsp.complete(main_p, d_ln, d_col)
        disp_it = next((it for it in d_items if it.get("label") == "Display" and it.get("kind") == 8), None)
        resolve_ms = 0.0
        resolve_samples: list[float] = []
        display_import_ok = False
        if disp_it:
            for _ in range(10):
                res_disp, r_dt = lsp.request("completionItem/resolve", disp_it)
                resolve_samples.append(r_dt)
            resolve_ms = percentile(resolve_samples, 50)
            edits = res_disp.get("additionalTextEdits") or []
            display_import_ok = _verify_auto_import_edits(
                "std::fmt::Display",
                edits,
                base_text=disp_src,
                cursor_line=d_ln,
                cursor_col=d_col,
            )

        # Issue 2: nested inline module auto-import
        nested_src = texts[main_rel] + "\nmod rg_nested { fn show<T: Displa>() {} }\n"
        versions[main_rel] += 1
        lsp.did_change(main_p, nested_src, version=versions[main_rel])
        n_ln = len(nested_src.splitlines()) - 1
        n_start = nested_src.splitlines()[n_ln].index("Displa")
        n_items, _, _ = lsp.complete(main_p, n_ln, n_start + len("Displa"))
        n_disp = next((it for it in n_items if it.get("label") == "Display" and it.get("kind") == 8), None)
        nested_mod_import_ok = False
        if n_disp:
            res_nested, _ = lsp.request("completionItem/resolve", n_disp)
            applied_nested = _apply_completion_on_edited_src(
                nested_src, n_ln, n_start, n_start + len("Displa"), n_disp, res_nested
            )
            nested_mod_import_ok = (
                "mod rg_nested { use std::fmt::Display; fn show<T: Display>() {} }" in applied_nested
            )

        # Issue 3: Rust 2021 edition-aware prelude (`Future` requires `use std::future::Future;`)
        fut_src = texts[main_rel] + "\nfn rg_fut<T: Futu>() {}\n"
        versions[main_rel] += 1
        lsp.did_change(main_p, fut_src, version=versions[main_rel])
        f_ln = len(fut_src.splitlines()) - 1
        f_col = fut_src.splitlines()[f_ln].index("Futu") + len("Futu")
        f_items, _, _ = lsp.complete(main_p, f_ln, f_col)
        fut_it = next((it for it in f_items if it.get("label") == "Future" and it.get("kind") == 8), None)
        edition2021_future_ok = False
        if fut_it:
            res_fut, _ = lsp.request("completionItem/resolve", fut_it)
            f_edits = res_fut.get("additionalTextEdits") or []
            edition2021_future_ok = _verify_auto_import_edits(
                "std::future::Future",
                f_edits,
                base_text=fut_src,
                cursor_line=f_ln,
                cursor_col=f_col,
            )

        # Issues 4 & 5: Send bounds, custom same-name Send trait identity, Copy bounds
        bound_src = (
            texts[main_rel]
            + "\nstruct RgProbe<T>(T);\n"
            + "impl<T: Send> RgProbe<T> { fn send_only(&self) {} }\n"
            + "struct GProbe<T>(T);\n"
            + "impl<T: Copy> GProbe<T> { fn copy_only(&self) {} }\n"
            + "fn test_valid(a: RgProbe<u32>) { a.sen }\n"
            + "fn test_invalid(a: RgProbe<std::rc::Rc<u32>>) { a.sen }\n"
            + "fn test_copy_u32(v: GProbe<u32>) { v.copy_o }\n"
            + "fn test_copy_string(v: GProbe<String>) { v.copy_o }\n"
            + "fn test_copy_ref_string(v: GProbe<&String>) { v.copy_o }\n"
            + "mod rg_custom_send {\n"
            + "    trait Send {}\n"
            + "    impl Send for std::rc::Rc<u32> {}\n"
            + "    struct LocalProbe<T>(T);\n"
            + "    impl<T: Send> LocalProbe<T> { fn local_only(&self) {} }\n"
            + "    fn check(v: LocalProbe<std::rc::Rc<u32>>) { v.local_o }\n"
            + "}\n"
        )
        versions[main_rel] += 1
        lsp.did_change(main_p, bound_src, version=versions[main_rel])
        blines = bound_src.splitlines()
        def _complete_needle(needle: str) -> list[dict[str, Any]]:
            ln = next(i for i, l in enumerate(blines) if needle in l)
            col = blines[ln].index(needle) + len(needle)
            its, _, _ = lsp.complete(main_p, ln, col)
            return its

        v_items = _complete_needle("a.sen")
        inv_ln = next(i for i, l in enumerate(blines) if "test_invalid" in l)
        inv_items, _, _ = lsp.complete(main_p, inv_ln, blines[inv_ln].index("a.sen") + 5)
        bounds_ok = any(it.get("label") == "send_only" for it in v_items) and not any(
            it.get("label") == "send_only" for it in inv_items
        )

        cu_ln = next(i for i, l in enumerate(blines) if "test_copy_u32" in l)
        cs_ln = next(i for i, l in enumerate(blines) if "test_copy_string" in l)
        cr_ln = next(i for i, l in enumerate(blines) if "test_copy_ref_string" in l)
        cu_items, _, _ = lsp.complete(main_p, cu_ln, blines[cu_ln].index("v.copy_o") + 8)
        cs_items, _, _ = lsp.complete(main_p, cs_ln, blines[cs_ln].index("v.copy_o") + 8)
        cr_items, _, _ = lsp.complete(main_p, cr_ln, blines[cr_ln].index("v.copy_o") + 8)
        copy_bounds_ok = (
            any(it.get("label") == "copy_only" for it in cu_items)
            and not any(it.get("label") == "copy_only" for it in cs_items)
            and any(it.get("label") == "copy_only" for it in cr_items)
        )

        cl_items = _complete_needle("v.local_o")
        custom_send_ok = any(it.get("label") == "local_only" for it in cl_items)

        # Extended semantic regression suite (Report Sec 6, 7, 8, 10.3):
        # 1) Block comment before turbofish (`/* keep */ ::<Vec<_>>()`)
        walk_rel = "crates/ignore/src/walk.rs"
        walk_p = rg_root / walk_rel
        walk_orig = texts[walk_rel]
        walk_cmt = walk_orig.replace(
            "deques.iter().map(Deque::stealer).collect::<Vec<_>>(),",
            "deques.iter().map(Deque::stealer).col /* keep */ ::<Vec<_>>(),",
            1,
        )
        versions[walk_rel] += 1
        lsp.did_change(walk_p, walk_cmt, version=versions[walk_rel])
        wc_ln = next(i for i, l in enumerate(walk_cmt.splitlines()) if ".col /* keep */" in l)
        wc_col = walk_cmt.splitlines()[wc_ln].index(".col /* keep */") + 1
        wc_items, _, _ = lsp.complete(walk_p, wc_ln, wc_col + 3)
        wc_it = next((it for it in wc_items if it.get("label") == "collect"), None)
        comment_turbofish_ok = False
        if wc_it:
            applied_wc = _apply_completion_on_edited_src(
                walk_cmt.splitlines()[wc_ln], 0, wc_col, wc_col + 3, wc_it
            )
            comment_turbofish_ok = ".collect /* keep */ ::<Vec<_>>()" in applied_wc
        versions[walk_rel] += 1
        lsp.did_change(walk_p, walk_orig, version=versions[walk_rel])

        # 2) Range Iterator (+ positive & - negative), nested ref/ptr/plain struct Copy,
        #    [u8; 4] Sized, cross-module re-exported Send alias, Display bound,
        #    postfix type filter, existing enum brace, unsaved enum fields.
        ext_src = (
            texts[main_rel]
            + "\nfn _rg_range_pos() -> Vec<u8> { (0u8..3).col /* keep */ ::<Vec<_>>() }\n"
            + "fn _rg_range_neg() { (\"a\"..\"z\").col }\n"
            + "struct _RgVal(u32);\n"
            + "struct _RgWrap<T>(T);\n"
            + "impl<T: Copy> _RgWrap<T> { fn copy_m(&self) {} }\n"
            + "impl<T: Sized> _RgWrap<T> { fn sized_m(&self) {} }\n"
            + "impl<T: std::fmt::Display> _RgWrap<T> { fn disp_m(&self) {} }\n"
            + "mod _rg_reexp { pub use std::marker::Send as ThreadSafe; }\n"
            + "impl<T: _rg_reexp::ThreadSafe> _RgWrap<T> { fn send_m(&self) {} }\n"
            + "fn _rg_c_a(v: _RgWrap<& &mut u8>) { v.copy_m }\n"
            + "fn _rg_c_b(v: _RgWrap<&mut *const u8>) { v.copy_m }\n"
            + "fn _rg_c_c(v: _RgWrap<_RgVal>) { v.copy_m }\n"
            + "fn _rg_arr(v: _RgWrap<[u8; 4]>) { v.sized_m }\n"
            + "fn _rg_reexp_send(v: _RgWrap<std::rc::Rc<u32>>) { v.send_m }\n"
            + "fn _rg_disp_vec(v: _RgWrap<Vec<u8>>) { v.disp_m }\n"
            + "fn _rg_disp_str(v: _RgWrap<String>) { v.disp_m }\n"
            + "fn _rg_pf_u32_if(x: u32) { x.if }\n"
            + "fn _rg_pf_u32_wh(x: u32) { x.while }\n"
            + "fn _rg_pf_str_not(x: String) { let _ = x.not; }\n"
            + "fn _rg_pf_bool_if(x: bool) { x.if }\n"
            + "fn _rg_ev_brace(depth: usize, err: Box<ignore::Error>) -> ignore::Error { ignore::Error::WithDe { depth, err } }\n"
            + "enum _RgEvt { Insert { key: u32, value: u32 } }\n"
            + "fn _rg_ev_unsaved() -> _RgEvt { _RgEvt::Ins }\n"
        )
        versions[main_rel] += 1
        lsp.did_change(main_p, ext_src, version=versions[main_rel])
        elines = ext_src.splitlines()

        def _ext_comp(fn_marker: str, tok: str) -> tuple[int, int, list[dict[str, Any]]]:
            ln = next(i for i, l in enumerate(elines) if fn_marker in l)
            col = elines[ln].index(tok)
            its, _, _ = lsp.complete(main_p, ln, col + len(tok))
            return ln, col, its

        rl, rc, rpos_its = _ext_comp("_rg_range_pos", "col")
        rpos_it = next((i for i in rpos_its if i.get("label") == "collect"), None)
        _, _, rneg_its = _ext_comp("_rg_range_neg", "col")
        range_iter_ok = bool(rpos_it) and not any(i.get("label") == "collect" for i in rneg_its)
        if rpos_it:
            applied_r = _apply_completion_on_edited_src(elines[rl], 0, rc, rc + 3, rpos_it)
            range_iter_ok = range_iter_ok and "(0u8..3).collect /* keep */ ::<Vec<_>>()" in applied_r

        nested_copy_ok = (
            any(i.get("label") == "copy_m" for i in _ext_comp("_rg_c_a", "copy_m")[2])
            and not any(i.get("label") == "copy_m" for i in _ext_comp("_rg_c_b", "copy_m")[2])
            and not any(i.get("label") == "copy_m" for i in _ext_comp("_rg_c_c", "copy_m")[2])
        )
        array_sized_ok = any(i.get("label") == "sized_m" for i in _ext_comp("_rg_arr", "sized_m")[2])
        reexport_send_ok = not any(
            i.get("label") == "send_m" for i in _ext_comp("_rg_reexp_send", "send_m")[2]
        )
        display_bound_ok = (
            not any(i.get("label") == "disp_m" for i in _ext_comp("_rg_disp_vec", "disp_m")[2])
            and any(i.get("label") == "disp_m" for i in _ext_comp("_rg_disp_str", "disp_m")[2])
        )
        postfix_filter_ok = (
            not any(i.get("label") == "if" for i in _ext_comp("_rg_pf_u32_if", "x.if")[2])
            and not any(i.get("label") == "while" for i in _ext_comp("_rg_pf_u32_wh", "x.while")[2])
            and not any(i.get("label") == "not" for i in _ext_comp("_rg_pf_str_not", "x.not")[2])
            and any(i.get("label") == "if" for i in _ext_comp("_rg_pf_bool_if", "x.if")[2])
        )
        bln, bcol, eb_its = _ext_comp("_rg_ev_brace", "WithDe")
        eb_it = next((i for i in eb_its if i.get("label") == "WithDepth"), None)
        existing_enum_brace_ok = bool(eb_it) and (
            "ignore::Error::WithDepth { depth, err }"
            in _apply_completion_on_edited_src(elines[bln], 0, bcol, bcol + 6, eb_it)
            and "{ depth, err } { depth, err }"
            not in _apply_completion_on_edited_src(elines[bln], 0, bcol, bcol + 6, eb_it)
        )
        uln, ucol, ue_its = _ext_comp("_rg_ev_unsaved", "Ins")
        ue_it = next((i for i in ue_its if i.get("label") == "Insert"), None)
        unsaved_enum_fields_ok = bool(ue_it) and (
            "_RgEvt::Insert { key, value }"
            in _apply_completion_on_edited_src(elines[uln], 0, ucol, ucol + 3, ue_it)
        )

        # 3) Auto-import placement (outer doc, inner attr+doc, cfg-inactive use, no_implicit_prelude)
        auto_doc_src = (
            texts[main_rel]
            + "\nmod _rg_doc {\n    /// Must stay on show.\n    pub fn show<T: Displa>() {}\n}\n"
        )
        versions[main_rel] += 1
        lsp.did_change(main_p, auto_doc_src, version=versions[main_rel])
        al = len(auto_doc_src.splitlines()) - 2
        ac = auto_doc_src.splitlines()[al].index("Displa")
        a_its, _, _ = lsp.complete(main_p, al, ac + 6)
        a_it = next((i for i in a_its if i.get("label") == "Display" and i.get("kind") == 8), None)
        doc_import_ok = False
        if a_it:
            res_a, _ = lsp.request("completionItem/resolve", a_it)
            applied_a = _apply_completion_on_edited_src(auto_doc_src, al, ac, ac + 6, a_it, res_a)
            doc_import_ok = "use std::fmt::Display;\n    /// Must stay on show." in applied_a

        auto_cfg_src = (
            texts[main_rel]
            + "\nmod _rg_cfg {\n    #[cfg(windows)]\n    use std::fmt::Display;\n    fn show<T: Displa>() {}\n}\n"
        )
        versions[main_rel] += 1
        lsp.did_change(main_p, auto_cfg_src, version=versions[main_rel])
        cl = len(auto_cfg_src.splitlines()) - 2
        cc = auto_cfg_src.splitlines()[cl].index("Displa")
        c_its, _, _ = lsp.complete(main_p, cl, cc + 6)
        c_it = next((i for i in c_its if i.get("label") == "Display" and i.get("kind") == 8), None)
        cfg_import_ok = False
        if c_it:
            res_c, _ = lsp.request("completionItem/resolve", c_it)
            applied_c = _apply_completion_on_edited_src(auto_cfg_src, cl, cc, cc + 6, c_it, res_c)
            # Conflict-free qualified path avoids E0252 when `#[cfg(windows)]` flips active.
            has_qpath = "fn show<T: std::fmt::Display>()" in applied_c
            no_dup_use = applied_c.count("use std::fmt::Display;") == 1
            cfg_import_ok = has_qpath and no_dup_use

        # 3b) Matrix regression guards: AsRef<str>, IntoIterator Range<f32>, Debug plain vs derive,
        #     multiline call/enum suffix detection, user same-name `struct String; impl Not`.
        mat_src = (
            texts[main_rel]
            + "\nstruct _RgM<T>(T);\n"
            + "struct _RgPlain(u32);\n"
            + "#[derive(Debug)] struct _RgDbg(u32);\n"
            + "impl<T: AsRef<str>> _RgM<T> { fn asref_m(&self) {} }\n"
            + "impl<T: IntoIterator> _RgM<T> { fn into_m(&self) {} }\n"
            + "impl<T: std::fmt::Debug> _RgM<T> { fn debug_m(&self) {} }\n"
            + "fn _m_asref_neg(v: _RgM<Vec<u8>>) { v.asref_m }\n"
            + "fn _m_asref_pos(v: _RgM<String>) { v.asref_m }\n"
            + "fn _m_into_neg(v: _RgM<std::ops::Range<f32>>) { v.into_m }\n"
            + "fn _m_into_pos(v: _RgM<std::ops::Range<u8>>) { v.into_m }\n"
            + "fn _m_dbg_neg(v: _RgM<_RgPlain>) { v.debug_m }\n"
            + "fn _m_dbg_pos(v: _RgM<_RgDbg>) { v.debug_m }\n"
            + "fn _m_call_nl() -> Vec<u8> { vec![1u8,2,3].into_iter().col\n    () }\n"
            + "fn _m_enum_nl(depth: usize, err: Box<ignore::Error>) -> ignore::Error { ignore::Error::WithDe\n    { depth, err } }\n"
            + "mod _m_user_str { pub struct String; impl std::ops::Not for String { type Output=bool; fn not(self)->bool{true} } fn f(x: String) { let _: bool = x.not; } }\n"
        )
        versions[main_rel] += 1
        lsp.did_change(main_p, mat_src, version=versions[main_rel])
        mlines = mat_src.splitlines()

        def _mat_comp(fn_marker: str, tok: str) -> tuple[int, int, list[dict[str, Any]]]:
            ln = next(i for i, l in enumerate(mlines) if fn_marker in l)
            col = mlines[ln].index(tok)
            its, _, _ = lsp.complete(main_p, ln, col + len(tok))
            return ln, col, its

        asref_bound_ok = (
            not any(i.get("label") == "asref_m" for i in _mat_comp("_m_asref_neg", "asref_m")[2])
            and any(i.get("label") == "asref_m" for i in _mat_comp("_m_asref_pos", "asref_m")[2])
        )
        range_step_into_ok = (
            not any(i.get("label") == "into_m" for i in _mat_comp("_m_into_neg", "into_m")[2])
            and any(i.get("label") == "into_m" for i in _mat_comp("_m_into_pos", "into_m")[2])
        )
        debug_bound_ok = (
            not any(i.get("label") == "debug_m" for i in _mat_comp("_m_dbg_neg", "debug_m")[2])
            and any(i.get("label") == "debug_m" for i in _mat_comp("_m_dbg_pos", "debug_m")[2])
        )
        cnl_ln, cnl_col, cnl_its = _mat_comp("_m_call_nl", ".col")
        cnl_it = next((i for i in cnl_its if i.get("label") == "collect"), None)
        multiline_call_ok = bool(cnl_it) and (
            ".collect\n    ()"
            in _apply_completion_on_edited_src(mat_src, cnl_ln, cnl_col + 1, cnl_col + 4, cnl_it)
        )
        enl_ln, enl_col, enl_its = _mat_comp("_m_enum_nl", "WithDe")
        enl_it = next((i for i in enl_its if i.get("label") == "WithDepth"), None)
        multiline_enum_ok = bool(enl_it) and (
            "ignore::Error::WithDepth\n    { depth, err }"
            in _apply_completion_on_edited_src(mat_src, enl_ln, enl_col, enl_col + 6, enl_it)
        )
        user_string_not_ok = any(
            i.get("label") == "not" for i in _mat_comp("_m_user_str", "x.not")[2]
        )

        # 3c) Round-2 regression guards (Sec 24.1): mutable Range refs, AsRef element alias,
        #     local explicit AsRef impl + undo invalidation, custom String alias `.not`,
        #     IntoIterator Item binding, same-name diff-mod vs re-export, same/zero-indent parens,
        #     `letm` existing semicolon, strict resolveSupport + mid-ident + UTF-16 + CRLF + cfg flip,
        #     auto-import name conflict & alias reuse, targeted `type_id`/`fmt`/`deref`.
        r2_src = (
            texts[main_rel]
            + "\ntype _R2Byte = u8;\n"
            + "struct _R2Scr<T>(T);\n"
            + "impl<T: IntoIterator> _R2Scr<T> { fn r2_into(&self) {} }\n"
            + "impl<T: IntoIterator<Item = u8>> _R2Scr<T> { fn r2_item_u8(&self) {} }\n"
            + "impl<T: AsRef<[_R2Byte]>> _R2Scr<T> { fn r2_asref_b(&self) {} }\n"
            + "struct _R2Marker;\nstatic _R2M: _R2Marker = _R2Marker;\n"
            + "impl AsRef<_R2Marker> for String { fn as_ref(&self) -> &_R2Marker { &_R2M } }\n"
            + "impl<T: AsRef<_R2Marker>> _R2Scr<T> { fn r2_asref_m(&self) {} }\n"
            + "mod _r2_a { pub struct X; }\n"
            + "mod _r2_b { pub struct X; }\n"
            + "mod _r2_c { pub use super::_r2_a::X; }\n"
            + "impl<T: AsRef<[_r2_b::X]>> _R2Scr<T> { fn r2_bx(&self) {} }\n"
            + "impl<T: AsRef<[_r2_c::X]>> _R2Scr<T> { fn r2_cx(&self) {} }\n"
            + "mod _r2_not {\n"
            + "    struct String;\n"
            + "    impl std::ops::Not for String { type Output = bool; fn not(self) -> bool { true } }\n"
            + "    type Alias = String;\n"
            + "    type StdAlias = std::string::String;\n"
            + "    fn check(a: Alias, s: StdAlias) { let _ = a.not; let _ = s.not; }\n"
            + "}\n"
            + "fn _r2_bounds(\n"
            + "    mr: _R2Scr<&mut std::ops::Range<i32>>,\n"
            + "    sr: _R2Scr<&std::ops::Range<i32>>,\n"
            + "    mri: _R2Scr<&mut std::ops::RangeInclusive<u16>>,\n"
            + "    mrif: _R2Scr<&mut std::ops::RangeInclusive<f32>>,\n"
            + "    mrf: _R2Scr<&mut std::ops::RangeFrom<u8>>,\n"
            + "    vu8: _R2Scr<Vec<u8>>,\n"
            + "    vu16: _R2Scr<Vec<u16>>,\n"
            + "    sm: _R2Scr<String>,\n"
            + "    au8: _R2Scr<[u8; 3]>,\n"
            + "    ai8: _R2Scr<[i8; 3]>,\n"
            + "    ru16: _R2Scr<std::ops::Range<u16>>,\n"
            + "    mru8: _R2Scr<&mut std::ops::Range<u8>>,\n"
            + "    vxa: _R2Scr<Vec<_r2_a::X>>,\n"
            + ") {\n"
            + "    mr.r2_int; sr.r2_int; mri.r2_int; mrif.r2_int; mrf.r2_int;\n"
            + "    vu8.r2_asref_b; vu16.r2_asref_b; sm.r2_asref_m;\n"
            + "    au8.r2_item_; ai8.r2_item_; ru16.r2_item_; mru8.r2_item_;\n"
            + "    vxa.r2_b; vxa.r2_c;\n"
            + "}\n"
            + "fn _r2_suffix(v: Vec<u16>, s: &str, n: u32) {\n"
            + "    let _ = v.into_iter().coll\n    ();\n"
            + "    let _ = s.le\n();\n"
            + "    let _ = s.le;\n    (|| {})();\n"
            + "    n.letm;\n"
            + "}\n"
            + "mod _r2_conflict { struct Display; pub fn ex<T: Displa>() {} }\n"
            + "mod _r2_alias { use std::fmt::Display as Fmt; pub fn ex<T: Displa>() {} }\n"
            + "mod _r2_strict_cfg {\n    #[cfg(any())]\n    use std::fmt::Display;\n    /* 列🧩 */ fn show<T: Display>() {}\n}\n"
        )
        versions[main_rel] += 1
        lsp.did_change(main_p, r2_src, version=versions[main_rel])
        r2lines = r2_src.splitlines()

        def _r2_comp(needle: str, end_offset: int | None = None) -> tuple[int, int, list[dict[str, Any]]]:
            ln = next(i for i, l in enumerate(r2lines) if needle in l)
            col = r2lines[ln].index(needle)
            pos_b = col + (end_offset if end_offset is not None else len(needle))
            u16_col = len(r2lines[ln][:pos_b].encode("utf-16-le")) // 2
            its, _, _ = lsp.complete(main_p, ln, u16_col)
            return ln, u16_col, its

        mutable_range_refs_ok = (
            any(i.get("label") == "r2_into" for i in _r2_comp("mr.r2_int")[2])
            and not any(i.get("label") == "r2_into" for i in _r2_comp("sr.r2_int")[2])
            and any(i.get("label") == "r2_into" for i in _r2_comp("mri.r2_int")[2])
            and not any(i.get("label") == "r2_into" for i in _r2_comp("mrif.r2_int")[2])
            and any(i.get("label") == "r2_into" for i in _r2_comp("mrf.r2_int")[2])
        )
        asref_element_alias_ok = (
            any(i.get("label") == "r2_asref_b" for i in _r2_comp("vu8.r2_asref_b")[2])
            and not any(i.get("label") == "r2_asref_b" for i in _r2_comp("vu16.r2_asref_b")[2])
        )
        local_impl_present = any(i.get("label") == "r2_asref_m" for i in _r2_comp("sm.r2_asref_m")[2])
        custom_string_alias_not_ok = (
            any(i.get("label") == "not" for i in _r2_comp("a.not")[2])
            and not any(i.get("label") == "not" for i in _r2_comp("s.not")[2])
        )
        into_iter_item_ok = (
            any(i.get("label") == "r2_item_u8" for i in _r2_comp("au8.r2_item_")[2])
            and not any(i.get("label") == "r2_item_u8" for i in _r2_comp("ai8.r2_item_")[2])
            and not any(i.get("label") == "r2_item_u8" for i in _r2_comp("ru16.r2_item_")[2])
            and any(i.get("label") == "r2_item_u8" for i in _r2_comp("mru8.r2_item_")[2])
        )
        same_name_identity_ok = (
            not any(i.get("label") == "r2_bx" for i in _r2_comp("vxa.r2_b")[2])
            and any(i.get("label") == "r2_cx" for i in _r2_comp("vxa.r2_c")[2])
        )
        sc_ln, _, sc_its = _r2_comp("v.into_iter().coll")
        sc_it = next((i for i in sc_its if i.get("label") == "collect"), None)
        sz_ln, _, sz_its = _r2_comp("let _ = s.le", end_offset=len("let _ = s.le"))
        sz_it = next((i for i in sz_its if i.get("label") == "len"), None)
        ss_ln = next(i for i, l in enumerate(r2lines) if "let _ = s.le;" in l)
        ss_col = r2lines[ss_ln].index("s.le;") + 4
        ss_its, _, _ = lsp.complete(main_p, ss_ln, ss_col)
        ss_it = next((i for i in ss_its if i.get("label") == "len"), None)
        same_zero_indent_suffix_ok = (
            bool(sc_it) and (sc_it.get("insertText") in (None, "collect"))
            and bool(sz_it) and (sz_it.get("insertText") in (None, "len"))
            and bool(ss_it) and "()" in (ss_it.get("insertText") or "")
        )
        lm_ln, lm_u16, lm_its = _r2_comp("n.letm")
        lm_it = next((i for i in lm_its if i.get("label") == "letm"), None)
        letm_no_dup_semi_ok = False
        if lm_it:
            applied_lm = _apply_completion_on_edited_src(
                r2_src, lm_ln, lm_u16 - 4, lm_u16, lm_it, strict_resolve_support=True
            )
            lm_line = applied_lm.splitlines()[lm_ln]
            lm_raw = (lm_it.get("textEdit") or {}).get("newText") or lm_it.get("insertText") or ""
            letm_no_dup_semi_ok = (
                lm_raw in ("let mut $0 = n;", "let mut ${1:name} = n;", "let mut ${1:name} = n;$0")
                and ("let mut  = n;" in lm_line or "let mut name = n;" in lm_line)
                and (";;" not in lm_line)
            )

        cf_ln, cf_u16, cf_its = _r2_comp("mod _r2_conflict { struct Display; pub fn ex<T: Displa", end_offset=len("mod _r2_conflict { struct Display; pub fn ex<T: Displa"))
        cf_it = next((i for i in cf_its if i.get("label") == "Display" and i.get("kind") == 8), None)
        al_ln, al_u16, al_its = _r2_comp("mod _r2_alias { use std::fmt::Display as Fmt; pub fn ex<T: Displa", end_offset=len("mod _r2_alias { use std::fmt::Display as Fmt; pub fn ex<T: Displa"))
        al_it = next((i for i in al_its if i.get("label") == "Display" and i.get("kind") == 8), None)
        auto_import_conflict_alias_ok = (
            bool(cf_it)
            and isinstance(cf_it.get("textEdit"), dict)
            and cf_it["textEdit"].get("newText") == "std::fmt::Display"
            and bool(al_it)
            and isinstance(al_it.get("textEdit"), dict)
            and al_it["textEdit"].get("newText") == "Fmt"
        )

        # Strict resolveSupport + non-BMP UTF-16 + mid-ident `Displa|y` (no `Displayy`, initial textEdit)
        st_ln = next(i for i, l in enumerate(r2lines) if "/* 列🧩 */" in l)
        st_line = r2lines[st_ln]
        st_cur_b = st_line.index("Display") + 6
        st_start_u16 = len(st_line[: st_line.index("Display")].encode("utf-16-le")) // 2
        st_cur_u16 = len(st_line[:st_cur_b].encode("utf-16-le")) // 2
        st_its, _, _ = lsp.complete(main_p, st_ln, st_cur_u16)
        st_it = next((i for i in st_its if i.get("label") == "Display" and i.get("kind") == 8), None)
        strict_cond_mid_utf16_ok = False
        if st_it:
            st_res, _ = lsp.request("completionItem/resolve", st_it)
            applied_st = _apply_completion_on_edited_src(
                r2_src, st_ln, st_start_u16, st_cur_u16, st_it, st_res, strict_resolve_support=True
            )
            strict_cond_mid_utf16_ok = (
                "/* 列🧩 */ fn show<T: std::fmt::Display>() {}" in applied_st
                and "Displayy" not in applied_st
                and applied_st.count("use std::fmt::Display;") == 1
            )

        # Undo/invalidation check: remove `impl AsRef<_R2Marker> for String` via didChange -> must disappear!
        r2_undo = r2_src.replace(
            "impl AsRef<_R2Marker> for String { fn as_ref(&self) -> &_R2Marker { &_R2M } }",
            "// removed",
        )
        versions[main_rel] += 1
        lsp.did_change(main_p, r2_undo, version=versions[main_rel])
        undo_ln = next(i for i, l in enumerate(r2_undo.splitlines()) if "sm.r2_asref_m" in l)
        undo_col = r2_undo.splitlines()[undo_ln].index("sm.r2_asref_m") + len("sm.r2_asref_m")
        undo_its, _, _ = lsp.complete(main_p, undo_ln, undo_col)
        local_asref_impl_undo_ok = local_impl_present and not any(
            i.get("label") == "r2_asref_m" for i in undo_its
        )

        # CRLF auto-import preservation check
        crlf_doc = texts[main_rel].replace("\r\n", "\n").replace("\n", "\r\n") + "\r\nmod _r2_crlf {\r\n    fn show<T: Displa>() {}\r\n}\r\n"
        versions[main_rel] += 1
        lsp.did_change(main_p, crlf_doc, version=versions[main_rel])
        cl_lines = crlf_doc.split("\r\n")
        cl_ln = next(i for i, l in enumerate(cl_lines) if "fn show<T: Displa>" in l)
        cl_start = cl_lines[cl_ln].index("Displa")
        cl_its, _, _ = lsp.complete(main_p, cl_ln, cl_start + 6)
        cl_it = next((i for i in cl_its if i.get("label") == "Display" and i.get("kind") == 8), None)
        crlf_auto_import_ok = False
        if cl_it:
            cl_res, _ = lsp.request("completionItem/resolve", cl_it)
            applied_cl = _apply_completion_on_edited_src(
                crlf_doc, cl_ln, cl_start, cl_start + 6, cl_it, cl_res, strict_resolve_support=True
            )
            crlf_auto_import_ok = (
                "use std::fmt::Display;\r\n" in applied_cl
                and "\n" not in applied_cl.replace("\r\n", "")
            )

        # Targeted std extra trait discovery (`type_id`, `fmt`, `deref`) on `args.`
        versions[main_rel] += 1
        lsp.did_change(main_p, texts[main_rel], version=versions[main_rel])
        targeted_std_traits_ok = True
        for pfx, exp in [("type_i", "type_id"), ("fm", "fmt"), ("der", "deref")]:
            versions[main_rel] += 1
            lsp.did_change_range(main_p, versions[main_rel], ln_h, col_h, ln_h, col_h + len("haystack_builder"), pfx)
            t_its, _, _ = lsp.complete(main_p, ln_h, col_h + len(pfx))
            versions[main_rel] += 1
            lsp.did_change_range(main_p, versions[main_rel], ln_h, col_h, ln_h, col_h + len(pfx), "haystack_builder")
            if not any(i.get("label") == exp for i in t_its):
                targeted_std_traits_ok = False

        # 4) Inlay hints: `ref mut stats` -> `&mut Stats`, AND `search()` multi-hint line 110 + bools L116/117
        inlay_res, _ = lsp.request(
            "textDocument/inlayHint",
            {
                "textDocument": {"uri": main_p.as_uri()},
                "range": {"start": {"line": 106, "character": 0}, "end": {"line": 142, "character": 0}},
            },
        )
        def _hint_lbl(h: dict[str, Any]) -> str:
            return (
                h["label"]
                if isinstance(h.get("label"), str)
                else "".join(p.get("value", "") for p in (h.get("label") or []))
            )
        ref_mut_inlay_ok = any("&mut Stats" in _hint_lbl(h) for h in (inlay_res or []))
        l110_hints = [_hint_lbl(h) for h in (inlay_res or []) if (h.get("position") or {}).get("line") == 109]
        l116_hints = [_hint_lbl(h) for h in (inlay_res or []) if (h.get("position") or {}).get("line") == 115]
        l117_hints = [_hint_lbl(h) for h in (inlay_res or []) if (h.get("position") or {}).get("line") == 116]
        multi_hint_inlay_search_ok = (
            len(l110_hints) >= 2
            and any("HiArgs" in s for s in l110_hints)
            and any("bool" in s for s in l116_hints)
            and any("bool" in s for s in l117_hints)
        )

        # Optional idle memory sampling (matches report 36 s idle settle)
        idle_rss_mib: float | None = None
        idle_anon_mib: float | None = None
        if include_idle:
            time.sleep(idle_wait_sec)
            idle_mem = sample_proc_metrics(lsp.pid)
            idle_rss_mib = idle_mem["rss_mib"]
            idle_anon_mib = idle_mem["anon_mib"]

        orig_hits = sum(
            1 for s in RIPGREP_SITES if s[1] == "orig" and site_stats[s[0]]["hit_count"] == site_stats[s[0]]["attempts"]
        )
        new8_hits = sum(
            1 for s in RIPGREP_SITES if s[1] == "new8" and site_stats[s[0]]["hit_count"] == site_stats[s[0]]["attempts"]
        )
        repeat_hits = sum(
            1 for s in RIPGREP_SITES if site_stats[s[0]]["repeat_hit_count"] == site_stats[s[0]]["attempts"]
        )
        top1_sites = sum(
            1 for s in RIPGREP_SITES if site_stats[s[0]]["top1_count"] == site_stats[s[0]]["attempts"]
        )
        top5_sites = sum(
            1 for s in RIPGREP_SITES if site_stats[s[0]]["top5_count"] == site_stats[s[0]]["attempts"]
        )
        exact_insert_sites = sum(
            1
            for s in RIPGREP_SITES
            if site_stats[s[0]]["correct_insert_count"] == site_stats[s[0]]["attempts"]
        )
        turbofish_ok = (
            site_stats["iter_collect_tf"]["correct_insert_count"]
            == site_stats["iter_collect_tf"]["attempts"]
        )
        vis_ok = args_dot_priv_fields == 0 and args_dot_hay_rank == 1
        typing_ok = typing_hits == typing_total
        end_mem = sample_proc_metrics(lsp.pid)
        peak_rss_seen = max(peak_rss_seen, end_mem["peak_rss_mib"])
    finally:
        lsp.close()

    # Pure `didChange`-only CPU isolation (default + `--no-syntax-diagnostics` when supported)
    (
        did_dense_cpu_ms,
        did_paced_cpu_ms,
        did_unique_cpu_ms,
        did_unique_450_cpu_ms,
        syntax_diag_lat_ms,
        syntax_diag_clear_ms,
        syntax_diag_ok,
    ) = _bench_ripgrep_did_change_cpu(
        lsp_bin, rg_root, world_path, shards_dir, texts["crates/core/main.rs"], ["--no-proc-macros"]
    )
    no_syn_args = ["--no-proc-macros"]
    if _lsp_supports_flag(lsp_bin, "--no-syntax-diagnostics"):
        no_syn_args.append("--no-syntax-diagnostics")
    _, did_only_cpu_ms, _, _, _, _, _ = _bench_ripgrep_did_change_cpu(
        lsp_bin, rg_root, world_path, shards_dir, texts["crates/core/main.rs"], no_syn_args
    )

    for st in site_stats.values():
        st["edit_p50_ms"] = percentile(st["edit_ms"], 50)
        st["edit_p95_ms"] = percentile(st["edit_ms"], 95)
        st["edit_p99_ms"] = percentile(st["edit_ms"], 99)
        st["repeat_p50_ms"] = percentile(st["repeat_ms"], 50)
        st["repeat_p95_ms"] = percentile(st["repeat_ms"], 95)
        st["repeat_p99_ms"] = percentile(st["repeat_ms"], 99)

    compiled_get_edit_p50_ms = site_stats["compiled_get"]["edit_p50_ms"]
    compiled_get_repeat_p50_ms = site_stats["compiled_get"]["repeat_p50_ms"]
    weak_upgrade_edit_p50_ms = site_stats["weak_upgrade"]["edit_p50_ms"]
    weak_upgrade_repeat_p50_ms = site_stats["weak_upgrade"]["repeat_p50_ms"]

    out: dict[str, Any] = {
        "ok": (
            orig_hits == 22
            and new8_hits == 8
            and repeat_hits == 30
            and top5_sites == 30
            and top1_sites >= 29
            and exact_insert_sites == 30
            and typing_ok
            and vis_ok
            and shadow_ok
            and fuzzy_ok
            and cfg_attr_ok
            and display_import_ok
            and nested_mod_import_ok
            and edition2021_future_ok
            and bounds_ok
            and copy_bounds_ok
            and custom_send_ok
            and turbofish_ok
            and comment_turbofish_ok
            and range_iter_ok
            and nested_copy_ok
            and array_sized_ok
            and reexport_send_ok
            and display_bound_ok
            and postfix_filter_ok
            and existing_enum_brace_ok
            and unsaved_enum_fields_ok
            and doc_import_ok
            and cfg_import_ok
            and ref_mut_inlay_ok
            and asref_bound_ok
            and range_step_into_ok
            and debug_bound_ok
            and multiline_call_ok
            and multiline_enum_ok
            and user_string_not_ok
            and syntax_diag_ok
            and mutable_range_refs_ok
            and asref_element_alias_ok
            and local_asref_impl_undo_ok
            and custom_string_alias_not_ok
            and into_iter_item_ok
            and same_name_identity_ok
            and same_zero_indent_suffix_ok
            and letm_no_dup_semi_ok
            and auto_import_conflict_alias_ok
            and strict_cond_mid_utf16_ok
            and crlf_auto_import_ok
            and targeted_std_traits_ok
            and multi_hint_inlay_search_ok
        ),
        "orig_hits": orig_hits,
        "new8_hits": new8_hits,
        "repeat_hits": repeat_hits,
        "top1_sites": top1_sites,
        "top5_sites": top5_sites,
        "exact_insert_sites": exact_insert_sites,
        "typing_hits": typing_hits,
        "typing_total": typing_total,
        "args_dot_count": args_dot_count,
        "args_dot_priv_fields": args_dot_priv_fields,
        "args_dot_hay_rank": args_dot_hay_rank,
        "avg_candidates": statistics.mean(cand_counts) if cand_counts else 0.0,
        "avg_payload_bytes": statistics.mean(payload_bytes) if payload_bytes else 0.0,
        "all30_edit_p50_ms": percentile(all30_edit, 50),
        "all30_edit_p95_ms": percentile(all30_edit, 95),
        "all30_edit_p99_ms": percentile(all30_edit, 99),
        "all30_repeat_p50_ms": percentile(all30_repeat, 50),
        "all30_repeat_p95_ms": percentile(all30_repeat, 95),
        "all30_repeat_p99_ms": percentile(all30_repeat, 99),
        "orig_edit_p50_ms": percentile(orig_edit, 50),
        "orig_edit_p95_ms": percentile(orig_edit, 95),
        "orig_repeat_p50_ms": percentile(orig_repeat, 50),
        "orig_repeat_p95_ms": percentile(orig_repeat, 95),
        "orig22_edit_p50_ms": percentile(orig_edit, 50),
        "orig22_edit_p95_ms": percentile(orig_edit, 95),
        "orig22_edit_p99_ms": percentile(orig_edit, 99),
        "orig22_repeat_p50_ms": percentile(orig_repeat, 50),
        "orig22_repeat_p95_ms": percentile(orig_repeat, 95),
        "new8_edit_p50_ms": percentile(new8_edit, 50),
        "new8_edit_p95_ms": percentile(new8_edit, 95),
        "new8_edit_p99_ms": percentile(new8_edit, 99),
        "new8_repeat_p50_ms": percentile(new8_repeat, 50),
        "new8_repeat_p95_ms": percentile(new8_repeat, 95),
        "compiled_get_edit_p50_ms": compiled_get_edit_p50_ms,
        "compiled_get_repeat_p50_ms": compiled_get_repeat_p50_ms,
        "weak_upgrade_edit_p50_ms": weak_upgrade_edit_p50_ms,
        "weak_upgrade_repeat_p50_ms": weak_upgrade_repeat_p50_ms,
        "typing_p50_ms": percentile(typing_ms, 50),
        "typing_p95_ms": percentile(typing_ms, 95),
        "miss_p50_ms": percentile(miss_ms, 50),
        "miss_p95_ms": percentile(miss_ms, 95),
        "missing_completion_p50_ms": percentile(miss_ms, 50),
        "missing_completion_p95_ms": percentile(miss_ms, 95),
        "resolve_ms": resolve_ms,
        "resolve_p50_ms": percentile(resolve_samples, 50),
        "resolve_p95_ms": percentile(resolve_samples, 95),
        "completion_cpu_ms_per_round": completion_cpu_ms_per_round,
        "did_change_only_cpu_ms": did_only_cpu_ms,
        "did_change_dense_cpu_ms": did_dense_cpu_ms,
        "did_change_paced_cpu_ms": did_paced_cpu_ms,
        "did_change_unique_cpu_ms": did_unique_cpu_ms,
        "did_change_unique_450_cpu_ms": did_unique_450_cpu_ms,
        "syntax_diagnostic_latency_ms": syntax_diag_lat_ms,
        "syntax_diagnostic_clear_ms": syntax_diag_clear_ms,
        "initial_ready_rss_mib": initial_ready_mem["rss_mib"],
        "warmup_rss_mib": warmup_mem["rss_mib"],
        "active_rss_mib": active_mem["rss_mib"],
        "peak_rss_mib": peak_rss_seen,
        "active_anonymous_mib": active_mem["anon_mib"],
        "rss_mib": active_mem["rss_mib"],
        "site_stats": site_stats,
        "checks": {
            "visibility": vis_ok,
            "method_shadowing": shadow_ok,
            "fuzzy": fuzzy_ok,
            "nested_cfg_attr": cfg_attr_ok,
            "display_auto_import": display_import_ok,
            "nested_mod_auto_import": nested_mod_import_ok,
            "edition2021_future_import": edition2021_future_ok,
            "send_bounds": bounds_ok,
            "copy_bounds": copy_bounds_ok,
            "custom_send_identity": custom_send_ok,
            "turbofish_insert": turbofish_ok,
            "typing_survival": typing_ok,
            "comment_turbofish": comment_turbofish_ok,
            "range_iterator": range_iter_ok,
            "nested_copy_bounds": nested_copy_ok,
            "array_sized": array_sized_ok,
            "reexport_send_alias": reexport_send_ok,
            "display_bound": display_bound_ok,
            "postfix_type_filter": postfix_filter_ok,
            "existing_enum_brace": existing_enum_brace_ok,
            "unsaved_enum_fields": unsaved_enum_fields_ok,
            "doc_comment_auto_import": doc_import_ok,
            "cfg_inactive_auto_import": cfg_import_ok,
            "ref_mut_inlay_hint": ref_mut_inlay_ok,
            "asref_target_bound": asref_bound_ok,
            "range_step_into_iterator": range_step_into_ok,
            "debug_local_adt_bound": debug_bound_ok,
            "multiline_call_suffix": multiline_call_ok,
            "multiline_enum_brace": multiline_enum_ok,
            "user_string_not_identity": user_string_not_ok,
            "syntax_diagnostics_accuracy": syntax_diag_ok,
            "mutable_range_refs": mutable_range_refs_ok,
            "asref_element_alias": asref_element_alias_ok,
            "local_asref_impl_undo": local_asref_impl_undo_ok,
            "custom_string_alias_not": custom_string_alias_not_ok,
            "into_iterator_item_bound": into_iter_item_ok,
            "same_name_diff_mod_identity": same_name_identity_ok,
            "same_zero_indent_suffix": same_zero_indent_suffix_ok,
            "letm_existing_semicolon": letm_no_dup_semi_ok,
            "auto_import_conflict_alias": auto_import_conflict_alias_ok,
            "strict_cond_mid_utf16": strict_cond_mid_utf16_ok,
            "crlf_auto_import": crlf_auto_import_ok,
            "targeted_std_traits": targeted_std_traits_ok,
            "multi_hint_inlay_search": multi_hint_inlay_search_ok,
        },
    }
    if idle_rss_mib is not None:
        out["idle_rss_mib"] = idle_rss_mib
    if idle_anon_mib is not None:
        out["idle_anonymous_mib"] = idle_anon_mib
    return out


def check_cross_crate_trait_guard(
    rsym_bin: pathlib.Path,
    lsp_bin: pathlib.Path,
) -> dict[str, Any]:
    """Verify cross-crate default trait method hover (`Self = Device`), unimported trait
    auto-import (`hidden` / `wrong`), `no_impl` negative, and `E0034` ambiguity handling."""
    with tempfile.TemporaryDirectory(prefix="rsym-guard-xcrate-", ignore_cleanup_errors=True) as td:
        ws = pathlib.Path(td) / "ws"
        for sub in ("contract/src", "model/src", "client/src"):
            (ws / sub).mkdir(parents=True)
        (ws / "Cargo.toml").write_text(
            '[workspace]\nresolver = "2"\nmembers = ["contract", "model", "client"]\n',
            encoding="utf-8",
        )
        (ws / "contract/Cargo.toml").write_text(
            '[package]\nname = "contract"\nversion = "0.1.0"\nedition = "2021"\n',
            encoding="utf-8",
        )
        (ws / "contract/src/lib.rs").write_text(
            'pub trait Pausable { fn resume(&self) -> Result<(), ()> { Ok(()) } }\n'
            'pub trait Other { fn resume(&self) -> Result<(), ()> { Err(()) } }\n',
            encoding="utf-8",
        )
        (ws / "model/Cargo.toml").write_text(
            '[package]\nname = "model"\nversion = "0.1.0"\nedition = "2021"\n'
            '[dependencies]\ncontract = { path = "../contract" }\n',
            encoding="utf-8",
        )
        (ws / "model/src/lib.rs").write_text(
            "use contract::Pausable;\n"
            "pub struct Device;\nimpl Pausable for Device {}\n"
            "pub struct Unrelated;\n"
            "pub struct Ambiguous;\nimpl contract::Other for Ambiguous {}\nimpl Pausable for Ambiguous {}\n",
            encoding="utf-8",
        )
        (ws / "client/Cargo.toml").write_text(
            '[package]\nname = "client"\nversion = "0.1.0"\nedition = "2021"\n'
            '[dependencies]\ncontract = { path = "../contract" }\nmodel = { path = "../model" }\n',
            encoding="utf-8",
        )
        client_src = (
            "use contract::Pausable;\n"
            "use model::Device;\n"
            "pub fn ok_call(d: Device) -> Result<(), ()> { d.resume() }\n"
            "pub fn gen_call<T: Pausable>(t: T) -> Result<(), ()> { t.resume() }\n"
            "mod hidden { pub fn run(x: model::Device) -> Result<(), ()> { x.res() } }\n"
            "mod wrong { use contract::Other; pub fn run(x: model::Device) -> Result<(), ()> { x.res() } }\n"
            "mod no_impl { pub fn run(x: model::Unrelated) { x.res(); } }\n"
            "mod ambig { use contract::{Other, Pausable}; pub fn run(x: model::Ambiguous) { x.resume(); } }\n"
        )
        client_lib = ws / "client/src/lib.rs"
        client_lib.write_text(client_src, encoding="utf-8")
        world = ws / ".rsym/world.ridx"
        shards = pathlib.Path(td) / "shards"
        idx_res = run_child_measured(
            [
                str(rsym_bin),
                "index",
                "--no-std",
                "--manifest-path",
                str(ws / "Cargo.toml"),
                "--world",
                str(world),
                "--cache-dir",
                str(shards),
            ]
        )
        if idx_res["rc"] != 0:
            return {"ok": False, "error": idx_res["stderr"]}

        lsp = LspClient(lsp_bin, ws / "Cargo.toml", world, shards, ["--no-std"])
        try:
            lsp.initialize(ws, with_completion_caps=True)
            lsp.did_open(client_lib, client_src, version=1)
            lines = client_src.splitlines()

            def _pos(marker: str, tok: str, end: bool = False) -> tuple[int, int]:
                ln = next(i for i, l in enumerate(lines) if marker in l)
                col = lines[ln].index(tok) + (len(tok) if end else 1)
                return ln, col

            # 1. Concrete `Self = Device` hover vs generic `T: Pausable`
            ln, col = _pos("ok_call", "resume")
            hov, _ = lsp.request(
                "textDocument/hover",
                {"textDocument": {"uri": client_lib.as_uri()}, "position": {"line": ln, "character": col}},
            )
            hov_txt = ((hov or {}).get("contents") or {}).get("value", "") if isinstance(hov, dict) else ""
            gln, gcol = _pos("gen_call", "resume")
            ghov, _ = lsp.request(
                "textDocument/hover",
                {"textDocument": {"uri": client_lib.as_uri()}, "position": {"line": gln, "character": gcol}},
            )
            ghov_txt = ((ghov or {}).get("contents") or {}).get("value", "") if isinstance(ghov, dict) else ""
            concrete_self_ok = ("Self = Device" in hov_txt) and ("Self = Device" not in ghov_txt)

            # 2. Unimported trait auto-import (`hidden` and `wrong`)
            unimported_ok = True
            for mod_name in ("mod hidden", "mod wrong"):
                hln, hcol = _pos(mod_name, "x.res", end=True)
                its, _, _ = lsp.complete(client_lib, hln, hcol)
                it = next((i for i in its if i.get("label") == "resume"), None)
                if not it:
                    unimported_ok = False
                    break
                res, _ = lsp.request("completionItem/resolve", it)
                edits = (res or {}).get("additionalTextEdits") or []
                if not any("contract::Pausable" in (e.get("newText") or "") for e in edits):
                    unimported_ok = False
                    break

            # 3. `no_impl` must NOT offer `resume`
            nln, ncol = _pos("mod no_impl", "x.res", end=True)
            n_its, _, _ = lsp.complete(client_lib, nln, ncol)
            no_impl_ok = not any(i.get("label") == "resume" for i in n_its)

            # 4. `E0034` ambiguous must NOT collapse to a single wrong definition
            aln, acol = _pos("mod ambig", "resume")
            adef, _ = lsp.request(
                "textDocument/definition",
                {"textDocument": {"uri": client_lib.as_uri()}, "position": {"line": aln, "character": acol}},
            )
            ambig_count = len(adef) if isinstance(adef, list) else (1 if adef else 0)
            ambig_ok = ambig_count != 1

            return {
                "ok": concrete_self_ok and unimported_ok and no_impl_ok and ambig_ok,
                "concrete_self_ok": concrete_self_ok,
                "unimported_ok": unimported_ok,
                "no_impl_ok": no_impl_ok,
                "ambig_ok": ambig_ok,
            }
        finally:
            lsp.close()


def run_suite_for_binary(
    bin_dir: pathlib.Path,
    workspace: pathlib.Path,
    shared_world: pathlib.Path,
    shared_shards: pathlib.Path,
    no_std_cold: bool,
    inlay_repeats: int,
    include_idle: bool,
    idle_wait_sec: float,
    ripgrep_cfg: tuple[pathlib.Path, pathlib.Path, pathlib.Path, int] | None = None,
) -> dict[str, Any]:
    rsym_bin = bin_dir / "rsym"
    lsp_bin = bin_dir / "rsym-lsp"
    if not rsym_bin.is_file() or not lsp_bin.is_file():
        raise FileNotFoundError(f"Expected both `rsym` and `rsym-lsp` in {bin_dir}")

    cold = bench_cold_index(rsym_bin, workspace, no_std=no_std_cold)
    lsp_part = bench_lsp_reading_inlay_and_unsaved(
        lsp_bin,
        workspace,
        shared_world,
        shared_shards,
        no_std=no_std_cold,
        inlay_repeats=inlay_repeats,
        include_idle=include_idle,
        idle_wait_sec=idle_wait_sec,
    )
    pm_cfg = check_parent_mod_cfg_inheritance(rsym_bin, lsp_bin)
    agent = bench_agent_cli_nested(rsym_bin)
    multi_idle = check_multi_client_and_idle_cfg(
        rsym_bin,
        lsp_bin,
        include_idle=include_idle,
        idle_wait_sec=idle_wait_sec,
    )
    deep = bench_deep_reexport(rsym_bin)
    comp_guard = bench_completion_guard(rsym_bin, lsp_bin)
    xcrate_guard = check_cross_crate_trait_guard(rsym_bin, lsp_bin)

    out: dict[str, Any] = {
        "cold_index": cold,
        **lsp_part,
        "parent_mod_cfg": pm_cfg,
        "agent_cli": agent,
        "multi_client_idle": multi_idle,
        "deep_reexport": deep,
        "completion_guard": comp_guard,
        "cross_crate_traits": xcrate_guard,
    }
    if ripgrep_cfg is not None:
        rg_root, rg_world, rg_shards, rg_seed = ripgrep_cfg
        out["ripgrep_completion"] = bench_ripgrep_completion(
            lsp_bin,
            rg_root,
            rg_world,
            rg_shards,
            seed=rg_seed,
            include_idle=include_idle,
            idle_wait_sec=idle_wait_sec,
        )
    return out


def extract_metric(run: dict[str, Any], path: tuple[str, ...]) -> float | None:
    cur: Any = run
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return float(cur) if isinstance(cur, (int, float)) else None


METRIC_SPECS: list[tuple[str, tuple[str, ...], str, str]] = [
    # (label, json_path, unit, kind: "latency" | "rss")
    ("Cold index wall time", ("cold_index", "wall_ms"), "ms", "latency"),
    ("Cold index CPU time", ("cold_index", "cpu_ms"), "ms", "latency"),
    ("Cold index peak RSS", ("cold_index", "peak_rss_mib"), "MiB", "rss"),
    ("Reading Definition P95", ("reading", "def_p95_ms"), "ms", "latency"),
    ("Reading Hover P95", ("reading", "hover_p95_ms"), "ms", "latency"),
    ("Reading DocumentSymbol P95", ("reading", "outline_p95_ms"), "ms", "latency"),
    ("Reading Peak RSS", ("reading", "peak_rss_mib"), "MiB", "rss"),
    ("Inlay Hint first query (main.rs:409)", ("inlay_hint", "first_ms"), "ms", "latency"),
    ("Inlay Hint warm median (main.rs:409)", ("inlay_hint", "warm_median_ms"), "ms", "latency"),
    ("Inlay Hint RSS delta", ("inlay_hint", "rss_delta_mib"), "MiB", "rss"),
    ("Inlay Hint end RSS", ("inlay_hint", "rss_end_mib"), "MiB", "rss"),
    ("Unsaved single-file first Definition", ("unsaved", "single_first_def_ms"), "ms", "latency"),
    ("Unsaved single-file first Completion", ("unsaved", "single_first_comp_ms"), "ms", "latency"),
    ("Unsaved multi-file first Definition", ("unsaved", "multi_first_def_ms"), "ms", "latency"),
    ("Unsaved multi-file first Completion", ("unsaved", "multi_first_comp_ms"), "ms", "latency"),
    ("Unsaved multi-file RSS", ("unsaved", "multi_rss_mib"), "MiB", "rss"),
    ("Agent CLI refs", ("agent_cli", "refs_ms"), "ms", "latency"),
    ("Agent CLI calls in", ("agent_cli", "calls_in_ms"), "ms", "latency"),
    ("Agent CLI calls out", ("agent_cli", "calls_out_ms"), "ms", "latency"),
    ("Agent CLI impls", ("agent_cli", "impls_ms"), "ms", "latency"),
    ("Completion guard edit P50", ("completion_guard", "edit_p50_ms"), "ms", "latency"),
    ("Completion guard repeat P50", ("completion_guard", "repeat_p50_ms"), "ms", "latency"),
    ("Completion guard typing P50", ("completion_guard", "typing_p50_ms"), "ms", "latency"),
    ("Completion guard typing P95", ("completion_guard", "typing_p95_ms"), "ms", "latency"),
    ("Completion guard miss P50", ("completion_guard", "miss_p50_ms"), "ms", "latency"),
    ("Completion guard resolve P50", ("completion_guard", "resolve_p50_ms"), "ms", "latency"),
    ("Ripgrep all30 edit P50", ("ripgrep_completion", "all30_edit_p50_ms"), "ms", "latency"),
    ("Ripgrep all30 edit P95", ("ripgrep_completion", "all30_edit_p95_ms"), "ms", "latency"),
    ("Ripgrep all30 edit P99", ("ripgrep_completion", "all30_edit_p99_ms"), "ms", "latency"),
    ("Ripgrep all30 repeat P50", ("ripgrep_completion", "all30_repeat_p50_ms"), "ms", "latency"),
    ("Ripgrep all30 repeat P95", ("ripgrep_completion", "all30_repeat_p95_ms"), "ms", "latency"),
    ("Ripgrep all30 repeat P99", ("ripgrep_completion", "all30_repeat_p99_ms"), "ms", "latency"),
    ("Ripgrep orig22 edit P50", ("ripgrep_completion", "orig_edit_p50_ms"), "ms", "latency"),
    ("Ripgrep orig22 edit P95", ("ripgrep_completion", "orig_edit_p95_ms"), "ms", "latency"),
    ("Ripgrep orig22 repeat P50", ("ripgrep_completion", "orig_repeat_p50_ms"), "ms", "latency"),
    ("Ripgrep orig22 repeat P95", ("ripgrep_completion", "orig_repeat_p95_ms"), "ms", "latency"),
    ("Ripgrep new8 edit P50", ("ripgrep_completion", "new8_edit_p50_ms"), "ms", "latency"),
    ("Ripgrep new8 edit P95", ("ripgrep_completion", "new8_edit_p95_ms"), "ms", "latency"),
    ("Ripgrep new8 repeat P50", ("ripgrep_completion", "new8_repeat_p50_ms"), "ms", "latency"),
    ("Ripgrep new8 repeat P95", ("ripgrep_completion", "new8_repeat_p95_ms"), "ms", "latency"),
    ("Ripgrep compiled.get edit P50", ("ripgrep_completion", "compiled_get_edit_p50_ms"), "ms", "latency"),
    ("Ripgrep compiled.get repeat P50", ("ripgrep_completion", "compiled_get_repeat_p50_ms"), "ms", "latency"),
    ("Ripgrep weak.upgrade edit P50", ("ripgrep_completion", "weak_upgrade_edit_p50_ms"), "ms", "latency"),
    ("Ripgrep weak.upgrade repeat P50", ("ripgrep_completion", "weak_upgrade_repeat_p50_ms"), "ms", "latency"),
    ("Ripgrep typing P50", ("ripgrep_completion", "typing_p50_ms"), "ms", "latency"),
    ("Ripgrep typing P95", ("ripgrep_completion", "typing_p95_ms"), "ms", "latency"),
    ("Ripgrep miss P50", ("ripgrep_completion", "miss_p50_ms"), "ms", "latency"),
    ("Ripgrep miss P95", ("ripgrep_completion", "miss_p95_ms"), "ms", "latency"),
    ("Ripgrep resolve P50", ("ripgrep_completion", "resolve_p50_ms"), "ms", "latency"),
    ("Ripgrep resolve P95", ("ripgrep_completion", "resolve_p95_ms"), "ms", "latency"),
    ("Ripgrep completion CPU / round", ("ripgrep_completion", "completion_cpu_ms_per_round"), "ms", "latency"),
    ("Ripgrep didChange dense CPU", ("ripgrep_completion", "did_change_dense_cpu_ms"), "ms", "latency"),
    ("Ripgrep didChange paced CPU", ("ripgrep_completion", "did_change_paced_cpu_ms"), "ms", "latency"),
    ("Ripgrep didChange unique CPU", ("ripgrep_completion", "did_change_unique_cpu_ms"), "ms", "latency"),
    ("Ripgrep didChange unique 450ms CPU", ("ripgrep_completion", "did_change_unique_450_cpu_ms"), "ms", "latency"),
    ("Ripgrep didChange-only CPU (no syntax diag)", ("ripgrep_completion", "did_change_only_cpu_ms"), "ms", "latency"),
    ("Ripgrep syntax diag latency", ("ripgrep_completion", "syntax_diagnostic_latency_ms"), "ms", "latency"),
    ("Ripgrep syntax diag clear", ("ripgrep_completion", "syntax_diagnostic_clear_ms"), "ms", "latency"),
    ("Ripgrep initial ready RSS", ("ripgrep_completion", "initial_ready_rss_mib"), "MiB", "rss"),
    ("Ripgrep warmup RSS", ("ripgrep_completion", "warmup_rss_mib"), "MiB", "rss"),
    ("Ripgrep active RSS", ("ripgrep_completion", "active_rss_mib"), "MiB", "rss"),
    ("Ripgrep peak RSS", ("ripgrep_completion", "peak_rss_mib"), "MiB", "rss"),
    ("Ripgrep active anonymous mem", ("ripgrep_completion", "active_anonymous_mib"), "MiB", "rss"),
    ("Ripgrep idle RSS", ("ripgrep_completion", "idle_rss_mib"), "MiB", "rss"),
    ("Ripgrep idle anonymous mem", ("ripgrep_completion", "idle_anonymous_mib"), "MiB", "rss"),
    ("Workspace post-idle RSS", ("idle_rss_workspace_mib",), "MiB", "rss"),
]


def evaluate_ab(
    base_rounds: list[dict[str, Any]],
    cand_rounds: list[dict[str, Any]],
    lat_warn_pct: float,
    lat_abs_floor_ms: float,
    rss_warn_pct: float,
    rss_abs_floor_mib: float,
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    rows: list[dict[str, Any]] = []
    warnings: list[str] = []
    blocking: list[str] = []
    n_rounds = len(cand_rounds)
    majority = (n_rounds // 2) + 1

    for label, path, unit, kind in METRIC_SPECS:
        b_vals = [v for r in base_rounds if (v := extract_metric(r, path)) is not None]
        c_vals = [v for r in cand_rounds if (v := extract_metric(r, path)) is not None]
        if not b_vals or not c_vals:
            continue
        b_med = statistics.median(b_vals)
        c_med = statistics.median(c_vals)
        abs_delta = c_med - b_med
        pct_delta = (abs_delta / b_med * 100.0) if b_med > 0 else 0.0

        pct_lim = lat_warn_pct if kind == "latency" else rss_warn_pct
        abs_lim = lat_abs_floor_ms if kind == "latency" else rss_abs_floor_mib

        regressed_rounds = 0
        for bv, cv in zip(b_vals, c_vals):
            d_abs = cv - bv
            d_pct = (d_abs / bv * 100.0) if bv > 0 else 0.0
            if d_pct > pct_lim and d_abs > abs_lim:
                regressed_rounds += 1

        status = "ok"
        if pct_delta > pct_lim and abs_delta > abs_lim:
            if regressed_rounds >= majority:
                status = "regression"
                blocking.append(
                    f"{label}: {b_med:.2f} -> {c_med:.2f} {unit} (+{abs_delta:.2f} {unit}, +{pct_delta:.1f}%, {regressed_rounds}/{n_rounds} rounds)"
                )
            else:
                status = "warn"
                warnings.append(
                    f"{label}: {b_med:.2f} -> {c_med:.2f} {unit} (+{abs_delta:.2f} {unit}, +{pct_delta:.1f}%, {regressed_rounds}/{n_rounds} rounds)"
                )
        rows.append(
            {
                "metric": label,
                "unit": unit,
                "baseline_median": b_med,
                "candidate_median": c_med,
                "abs_delta": abs_delta,
                "pct_delta": pct_delta,
                "regressed_rounds": regressed_rounds,
                "total_rounds": n_rounds,
                "status": status,
            }
        )
    return rows, warnings, blocking


def collect_correctness(run: dict[str, Any]) -> dict[str, bool]:
    out = {
        "cold_index": bool(run["cold_index"]["ok"]),
        "reading": bool(run["reading"]["ok"]),
        "inlay_hint": bool(run["inlay_hint"]["ok"]),
        "unsaved_edit": bool(run["unsaved"]["ok"]),
        "parent_mod_cfg": bool(run["parent_mod_cfg"]["ok"]),
        "agent_nested_fn": bool(run["agent_cli"]["ok"]),
        "multi_client_isolation": bool(run["multi_client_idle"]["multi_client_ok"]),
        "deep_reexport": bool(run["deep_reexport"]["ok"]),
        "completion_guard": bool(run["completion_guard"]["ok"]),
        "cross_crate_traits": bool(run["cross_crate_traits"]["ok"]),
    }
    if "ripgrep_completion" in run:
        out["ripgrep_completion"] = bool(run["ripgrep_completion"]["ok"])
    if run["multi_client_idle"].get("idle_checked"):
        out["idle_reclaim_consistency"] = bool(run["multi_client_idle"]["idle_ok"])
    return out


_LOCAL_ABS_PATH_RE = re.compile(
    r"(?:file://)?/(?:Users|Volumes|home)/[^\s\"'`,;)\]}>]+|[A-Za-z]:\\Users\\[^\s\"'`,;)\]}>]+"
)


def _sanitize_path_label(path: pathlib.Path | str | None, workspace: pathlib.Path) -> str | None:
    if path is None:
        return None
    s = str(path)
    if not s:
        return s
    if s.startswith("file://"):
        rest = _sanitize_path_label(s[len("file://") :], workspace)
        return f"file://{rest}"
    if not os.path.isabs(s) and not s.startswith("/") and not re.match(r"^[A-Za-z]:[\\/]", s):
        return s.replace("\\", "/")
    ws_str = str(workspace)
    for p_c, w_c in (
        (os.path.abspath(s), os.path.abspath(ws_str)),
        (os.path.realpath(s), os.path.realpath(ws_str)),
    ):
        try:
            if os.path.commonpath([p_c, w_c]) == w_c:
                rel = os.path.relpath(p_c, w_c).replace(os.sep, "/")
                return "." if rel == "." else rel
        except ValueError:
            continue
    return os.path.basename(s.replace("\\", "/").rstrip("/")) or "<path>"


def _sanitize_guard_payload(obj: Any, workspace: pathlib.Path) -> Any:
    if isinstance(obj, dict):
        return {k: _sanitize_guard_payload(v, workspace) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_guard_payload(x, workspace) for x in obj]
    if isinstance(obj, str) and _LOCAL_ABS_PATH_RE.search(obj):
        return _LOCAL_ABS_PATH_RE.sub(
            lambda m: _sanitize_path_label(m.group(0), workspace) or "<path>",
            obj,
        )
    return obj


def format_markdown(
    workspace: pathlib.Path,
    baseline_dir: pathlib.Path | None,
    candidate_dir: pathlib.Path,
    rounds: int,
    ab_rows: list[dict[str, Any]],
    base_rounds: list[dict[str, Any]],
    cand_rounds: list[dict[str, Any]],
    warnings: list[str],
    blocking: list[str],
    correctness_failures: list[str],
) -> str:
    ws_label = _sanitize_path_label(workspace, workspace)
    base_label = _sanitize_path_label(baseline_dir, workspace) if baseline_dir else None
    cand_label = _sanitize_path_label(candidate_dir, workspace)
    lines: list[str] = []
    lines.append("## rsym Automated Performance, Memory & Correctness Regression Guard\n")
    lines.append(f"- Workspace: `{ws_label}`")
    if base_label:
        lines.append(f"- Baseline:  `{base_label}`")
    lines.append(f"- Candidate: `{cand_label}`")
    lines.append(f"- Rounds:    `{rounds}` (alternating order)\n")

    if ab_rows:
        lines.append("### Alternating A/B Performance & Memory Comparison\n")
        lines.append("| Metric | Baseline | Candidate | Delta | Rounds Regressed | Status |")
        lines.append("| :--- | ---: | ---: | ---: | :---: | :---: |")
        for r in ab_rows:
            sign = "+" if r["abs_delta"] >= 0 else ""
            badge = {"ok": "PASS", "warn": "WARN", "regression": "FAIL"}[r["status"]]
            lines.append(
                f"| {r['metric']} | {r['baseline_median']:.2f} {r['unit']} "
                f"| {r['candidate_median']:.2f} {r['unit']} "
                f"| {sign}{r['abs_delta']:.2f} {r['unit']} ({sign}{r['pct_delta']:.1f}%) "
                f"| {r['regressed_rounds']}/{r['total_rounds']} | {badge} |"
            )
    else:
        lines.append("### Single-Candidate Metrics (Median across rounds)\n")
        lines.append("| Metric | Candidate Median |")
        lines.append("| :--- | ---: |")
        for label, path, unit, _ in METRIC_SPECS:
            vals = [v for r in cand_rounds if (v := extract_metric(r, path)) is not None]
            if vals:
                lines.append(f"| {label} | {statistics.median(vals):.2f} {unit} |")

    # Deep re-export telemetry summary
    last_deep = cand_rounds[-1]["deep_reexport"]
    lines.append("\n### Deep Re-Export Telemetry (Candidate)\n")
    lines.append(f"- `ArgMatches` exact hover: `{'PASS' if last_deep['deep_hover_ok'] else 'FAIL'}` ({last_deep['deep_hover_ms']:.2f} ms)")
    lines.append(f"- Shallow `Arg` hover: `{'PASS' if last_deep['shallow_hover_ok'] else 'FAIL'}` ({last_deep['shallow_hover_ms']:.2f} ms)")
    if last_deep["retry_attempts"] is not None:
        rate_pct = (last_deep["retry_success_rate"] or 0.0) * 100.0
        lines.append(
            f"- Retry stats: attempts=`{last_deep['retry_attempts']}`, "
            f"successes=`{last_deep['retry_successes']}` ({rate_pct:.1f}%), "
            f"extra_steps=`{last_deep['retry_extra_steps']}`, "
            f"zero-spurious-retry=`{'PASS' if last_deep['telemetry_ok'] else 'FAIL'}`"
        )

    # Completion quality & candidate payload summary
    last_cg = cand_rounds[-1]["completion_guard"]
    lines.append("\n### Completion Guard Summary (Candidate)\n")
    lines.append(
        f"- Built-in suite: `{'PASS' if last_cg['ok'] else 'FAIL'}` "
        f"(dot_candidates=`{last_cg.get('dot_candidates', 0)}`, "
        f"haystack_rank=`{last_cg.get('haystack_rank', -1)}`, "
        f"dot_payload=`{last_cg.get('dot_payload_bytes', 0)}` B)"
    )
    if "ripgrep_completion" in cand_rounds[-1]:
        rg = cand_rounds[-1]["ripgrep_completion"]
        lines.append(
            f"- Ripgrep replay: `{'PASS' if rg['ok'] else 'FAIL'}` "
            f"(orig=`{rg['orig_hits']}/22`, new8=`{rg['new8_hits']}/8`, "
            f"top1=`{rg.get('top1_sites', 0)}/30`, top5=`{rg.get('top5_sites', 0)}/30`, "
            f"exact_insert=`{rg.get('exact_insert_sites', 0)}/30`, "
            f"typing=`{rg.get('typing_hits', 0)}/{rg.get('typing_total', 0)}`, "
            f"`args.` count=`{rg['args_dot_count']}`, priv_fields=`{rg['args_dot_priv_fields']}`, "
            f"hay_rank=`{rg['args_dot_hay_rank']}`, avg_candidates=`{rg['avg_candidates']:.1f}`, "
            f"avg_payload=`{rg['avg_payload_bytes']:.0f}` B)"
        )
        checks_str = ", ".join(
            f"{k}={'PASS' if v else 'FAIL'}" for k, v in rg.get("checks", {}).items()
        )
        if checks_str:
            lines.append(f"- Ripgrep semantic checks: {checks_str}")

    # Correctness gate table
    lines.append("\n### Semantic Correctness Gates\n")
    cand_corr = collect_correctness(cand_rounds[-1])
    if base_rounds:
        base_corr = collect_correctness(base_rounds[-1])
        lines.append("| Gate | Baseline | Candidate |")
        lines.append("| :--- | :---: | :---: |")
        for k, cv in cand_corr.items():
            bv = base_corr.get(k, False)
            lines.append(f"| `{k}` | {'PASS' if bv else 'FAIL'} | {'PASS' if cv else 'FAIL'} |")
    else:
        lines.append("| Gate | Candidate |")
        lines.append("| :--- | :---: |")
        for k, cv in cand_corr.items():
            lines.append(f"| `{k}` | {'PASS' if cv else 'FAIL'} |")

    if warnings:
        lines.append("\n### Warnings\n")
        for w in warnings:
            lines.append(f"- {w}")
    if blocking or correctness_failures:
        lines.append("\n### Blocking Regressions / Failures\n")
        for b in blocking:
            lines.append(f"- [PERF/MEM] {b}")
        for f in correctness_failures:
            lines.append(f"- [CORRECTNESS] {f}")

    verdict = "FAIL" if (blocking or correctness_failures) else ("WARN" if warnings else "PASS")
    lines.append(f"\n**Verdict: {verdict}**\n")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="rsym automated perf, RSS & semantic regression guard")
    ap.add_argument(
        "--workspace",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent.parent,
        help="Target Rust workspace to benchmark (default: rsym repo root)",
    )
    ap.add_argument(
        "--baseline-dir",
        type=pathlib.Path,
        default=None,
        help="Optional baseline binary directory containing `rsym` and `rsym-lsp` for alternating A/B comparison",
    )
    ap.add_argument(
        "--candidate-dir",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent.parent / "target/release",
        help="Candidate binary directory containing `rsym` and `rsym-lsp`",
    )
    ap.add_argument("--rounds", type=int, default=3, help="Number of alternating rounds (default: 3)")
    ap.add_argument(
        "--inlay-repeats",
        type=int,
        default=30,
        help="Warm repeated inlayHint requests per round after the first query (default: 30)",
    )
    ap.add_argument(
        "--no-std-cold",
        action="store_true",
        help="Pass `--no-std` to cold indexing benchmark (faster CI runs without rust-src)",
    )
    ap.add_argument(
        "--include-idle",
        action="store_true",
        help="Run the full >30s idle memory reclaim & semantic consistency check",
    )
    ap.add_argument(
        "--idle-wait-sec",
        type=float,
        default=34.0,
        help="Seconds to sleep for idle reclaim check when `--include-idle` is set (default: 34.0)",
    )
    ap.add_argument("--latency-warn-pct", type=float, default=10.0, help="Latency warning threshold %% (default: 10)")
    ap.add_argument(
        "--latency-abs-floor-ms",
        type=float,
        default=0.35,
        help="Minimum absolute latency increase (ms) to trigger a warning/regression (default: 0.35)",
    )
    ap.add_argument("--rss-warn-pct", type=float, default=5.0, help="RSS warning threshold %% (default: 5)")
    ap.add_argument(
        "--rss-abs-floor-mib",
        type=float,
        default=1.0,
        help="Minimum absolute RSS increase (MiB) to trigger a warning/regression (default: 1.0)",
    )
    ap.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Exit non-zero on repeated perf/RSS regression or candidate correctness failure",
    )
    ap.add_argument(
        "--ripgrep-root",
        type=pathlib.Path,
        default=(
            pathlib.Path(os.environ["RSYM_BENCH_RIPGREP_ROOT"])
            if os.environ.get("RSYM_BENCH_RIPGREP_ROOT")
            else None
        ),
        help="Optional BurntSushi/ripgrep checkout for public-project completion replay (or set RSYM_BENCH_RIPGREP_ROOT)",
    )
    ap.add_argument("--json-out", type=pathlib.Path, default=None, help="Write full JSON report to this path")
    ap.add_argument("--markdown-out", type=pathlib.Path, default=None, help="Write Markdown report to this path")
    args = ap.parse_args()

    workspace = args.workspace.resolve()
    candidate_dir = args.candidate_dir.resolve()
    baseline_dir = args.baseline_dir.resolve() if args.baseline_dir else None
    ripgrep_root = args.ripgrep_root.resolve() if args.ripgrep_root else None

    def build_isolated_index(
        bdir: pathlib.Path,
        target_ws: pathlib.Path,
        out_dir: pathlib.Path,
        no_std: bool,
    ) -> tuple[pathlib.Path, pathlib.Path]:
        out_dir.mkdir(parents=True, exist_ok=True)
        wp = out_dir / "world.ridx"
        sd = out_dir / "shards"
        cmd = [
            str(bdir / "rsym"),
            "index",
            "--manifest-path",
            str(target_ws / "Cargo.toml"),
            "--world",
            str(wp),
            "--cache-dir",
            str(sd),
        ]
        if no_std:
            cmd.append("--no-std")
        res = run_child_measured(cmd)
        if res["rc"] != 0:
            raise RuntimeError(f"Indexing {target_ws} with {bdir} failed:\n{res['stderr']}")
        return wp, sd

    # Build isolated per-binary world + shard caches (also cleanly supporting index semantic version
    # upgrades such as v4 -> v5 where baseline and candidate cannot share one `.ridx` or `plan.json`).
    with tempfile.TemporaryDirectory(prefix="rsym-guard-shared-", ignore_cleanup_errors=True) as shared_td:
        shared_root = pathlib.Path(shared_td)
        try:
            cand_world, cand_shards = build_isolated_index(
                candidate_dir, workspace, shared_root / "ws_cand", args.no_std_cold
            )
            base_world = cand_world
            base_shards = cand_shards
            if baseline_dir is not None:
                base_world, base_shards = build_isolated_index(
                    baseline_dir, workspace, shared_root / "ws_base", args.no_std_cold
                )
            rg_cand_pair: tuple[pathlib.Path, pathlib.Path] | None = None
            rg_base_pair: tuple[pathlib.Path, pathlib.Path] | None = None
            if ripgrep_root is not None:
                rg_cand_pair = build_isolated_index(
                    candidate_dir, ripgrep_root, shared_root / "rg_cand", no_std=False
                )
                if baseline_dir is not None:
                    rg_base_pair = build_isolated_index(
                        baseline_dir, ripgrep_root, shared_root / "rg_base", no_std=False
                    )
        except RuntimeError as exc:
            print(str(exc), file=sys.stderr)
            return 2

        base_rounds: list[dict[str, Any]] = []
        cand_rounds: list[dict[str, Any]] = []

        for r in range(args.rounds):
            # Only run the slow 34s idle check on the final round to keep multi-round runtime practical.
            do_idle = args.include_idle and (r == args.rounds - 1)
            order = ["baseline", "candidate"] if (r % 2 == 0) else ["candidate", "baseline"]
            if baseline_dir is None:
                order = ["candidate"]
            for who in order:
                bdir = baseline_dir if who == "baseline" else candidate_dir
                assert bdir is not None
                sw, ss = (base_world, base_shards) if who == "baseline" else (cand_world, cand_shards)
                rg_pair = rg_base_pair if who == "baseline" else rg_cand_pair
                rg_cfg = (
                    (ripgrep_root, rg_pair[0], rg_pair[1], 42 + r)
                    if (ripgrep_root is not None and rg_pair is not None)
                    else None
                )
                res = run_suite_for_binary(
                    bin_dir=bdir,
                    workspace=workspace,
                    shared_world=sw,
                    shared_shards=ss,
                    no_std_cold=args.no_std_cold,
                    inlay_repeats=args.inlay_repeats,
                    include_idle=do_idle,
                    idle_wait_sec=args.idle_wait_sec,
                    ripgrep_cfg=rg_cfg,
                )
                if who == "baseline":
                    base_rounds.append(res)
                else:
                    cand_rounds.append(res)

    ab_rows: list[dict[str, Any]] = []
    warnings: list[str] = []
    blocking: list[str] = []
    if baseline_dir is not None:
        ab_rows, warnings, blocking = evaluate_ab(
            base_rounds,
            cand_rounds,
            lat_warn_pct=args.latency_warn_pct,
            lat_abs_floor_ms=args.latency_abs_floor_ms,
            rss_warn_pct=args.rss_warn_pct,
            rss_abs_floor_mib=args.rss_abs_floor_mib,
        )

    correctness_failures: list[str] = []
    for idx, cr in enumerate(cand_rounds):
        for gate, passed in collect_correctness(cr).items():
            if not passed:
                correctness_failures.append(f"round {idx + 1}: gate `{gate}` failed")

    md = format_markdown(
        workspace=workspace,
        baseline_dir=baseline_dir,
        candidate_dir=candidate_dir,
        rounds=args.rounds,
        ab_rows=ab_rows,
        base_rounds=base_rounds,
        cand_rounds=cand_rounds,
        warnings=warnings,
        blocking=blocking,
        correctness_failures=correctness_failures,
    )
    md = _sanitize_guard_payload(md, workspace)
    print(md)

    report = _sanitize_guard_payload(
        {
            "workspace": _sanitize_path_label(workspace, workspace),
            "baseline_dir": _sanitize_path_label(baseline_dir, workspace) if baseline_dir else None,
            "candidate_dir": _sanitize_path_label(candidate_dir, workspace),
            "rounds": args.rounds,
            "ab_rows": ab_rows,
            "warnings": warnings,
            "blocking": blocking,
            "correctness_failures": correctness_failures,
            "baseline_rounds": base_rounds,
            "candidate_rounds": cand_rounds,
        },
        workspace,
    )
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.markdown_out:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(md, encoding="utf-8")

    if args.fail_on_regression and (blocking or correctness_failures):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
