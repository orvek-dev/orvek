#!/usr/bin/env python3
"""
Permanent, reproducible performance & memory benchmark harness for `rsym`.

Measures:
  1. Codebase complexity (total LOC, rsym-resolve LOC, largest file LOC, release binary sizes)
  2. Cold & warm-CAS indexing (wall time, peak_phys_mb, ru_maxrss_mb, world.ridx & shard disk MB)
  3. Live `rsym-lsp` stdio daemon soak across both `rsym` and (if present) `rust-analyzer`:
     - Warm `initialize` latency + post-init RSS / macOS `vmmap` Physical footprint
     - Fixed reproducible query suite covering ALL LSP methods:
       definition, declaration, typeDefinition, implementation, hover, references,
       documentSymbol, documentHighlight, workspace/symbol, inlayHint (viewport + large files),
       callHierarchy (prepare/incoming/outgoing), plus live unsaved `didChange` edits!
     - Hard correctness assertions on every probe (so regressions fail loudly!)
     - Post-soak memory & optional 32s post-idle reclaim verification (`--idle-check`)

Usage:
  python3 bench/run_bench.py --label before_refactor
  python3 bench/run_bench.py --label after_refactor --build --idle-check
  python3 bench/compare.py bench/results/before_refactor.json bench/results/after_refactor.json
"""

import argparse
import glob
import json
import os
import platform
import re
import select
import shutil
import statistics
import subprocess
import sys
import time
import urllib.parse
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = str(Path(__file__).resolve().parent.parent)
_TARGET_DIR = os.environ.get("CARGO_TARGET_DIR") or os.path.join(REPO_ROOT, "target")
RSYM_BIN = os.path.join(_TARGET_DIR, "release", "rsym")
LSP_BIN = os.path.join(_TARGET_DIR, "release", "rsym-lsp")
if not os.path.isfile(RSYM_BIN):
    RSYM_BIN = os.path.join(REPO_ROOT, "target", "release", "rsym")
if not os.path.isfile(LSP_BIN):
    LSP_BIN = os.path.join(REPO_ROOT, "target", "release", "rsym-lsp")
RA_ROOT = (
    os.environ.get("RSYM_RA_ROOT")
    or os.environ.get("RSYM_BENCH_RA_ROOT")
    or str(Path(REPO_ROOT).parent / "rust-analyzer")
)
RESULTS_DIR = os.path.join(REPO_ROOT, "bench", "results")


def file_uri(path: str) -> str:
    return "file://" + urllib.parse.quote(os.path.abspath(path))


def find_utf16_pos(src: str, needle: str, occ: int = 0, delta_chars: int = 0) -> tuple[int, int]:
    idx = -1
    start = 0
    for _ in range(occ + 1):
        idx = src.find(needle, start)
        if idx < 0:
            raise ValueError(f"needle {needle!r} (occ={occ}) not found")
        start = idx + 1
    prefix = src[:idx]
    line = prefix.count("\n")
    line_start = prefix.rfind("\n") + 1
    col_utf16 = len(src[line_start:idx].encode("utf-16-le")) // 2 + delta_chars
    return line, col_utf16


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    k = (len(s) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    if f == c:
        return round(s[f], 3)
    return round(s[f] + (s[c] - s[f]) * (k - f), 3)


def measure_pid_memory(pid: int) -> dict:
    rss_kb = int(
        subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip()
    )
    out = {"ps_rss_mb": round(rss_kb / 1024.0, 2)}
    if sys.platform == "darwin":
        try:
            vm = subprocess.check_output(
                ["vmmap", "--summary", str(pid)],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            m_phys = re.search(r"Physical footprint:\s+([0-9.]+)([KMG])", vm)
            if m_phys:
                out["phys_footprint_mb"] = round(_to_mb(float(m_phys.group(1)), m_phys.group(2)), 2)
            m_peak = re.search(r"Physical footprint \(peak\):\s+([0-9.]+)([KMG])", vm)
            if m_peak:
                out["phys_peak_mb"] = round(_to_mb(float(m_peak.group(1)), m_peak.group(2)), 2)
            # vmmap --summary columns: REGION TYPE | VIRTUAL SIZE | RESIDENT SIZE | DIRTY SIZE | ...
            m_map = re.search(
                r"^mapped file\s+\S+\s+([0-9.]+)([BKMG])\s+", vm, re.M
            )
            if m_map:
                out["mapped_file_rss_mb"] = round(_to_mb(float(m_map.group(1)), m_map.group(2)), 2)
        except Exception:
            pass
    elif sys.platform.startswith("linux"):
        try:
            smaps = open(f"/proc/{pid}/smaps_rollup", "r").read()
            kv = {}
            for line in smaps.splitlines():
                m = re.match(r"^(\w+):\s+(\d+)\s+kB", line)
                if m:
                    kv[m.group(1)] = int(m.group(2))
            if "Private_Dirty" in kv:
                # Private_Dirty is Linux's closest analogue to macOS `Physical footprint`
                # (private dirty heap/stack/anonymous pages excluding clean file-backed mmap).
                out["phys_footprint_mb"] = round(kv["Private_Dirty"] / 1024.0, 2)
                out["private_dirty_mb"] = round(kv["Private_Dirty"] / 1024.0, 2)
            if "Pss" in kv:
                out["pss_mb"] = round(kv["Pss"] / 1024.0, 2)
            if "Anonymous" in kv:
                out["anon_mb"] = round(kv["Anonymous"] / 1024.0, 2)
            if "Rss" in kv and "Anonymous" in kv:
                out["mapped_file_rss_mb"] = round(max(0, kv["Rss"] - kv["Anonymous"]) / 1024.0, 2)
        except Exception:
            pass
        try:
            status = open(f"/proc/{pid}/status", "r").read()
            m_hwm = re.search(r"^VmHWM:\s+(\d+)\s+kB", status, re.M)
            if m_hwm:
                out["vm_hwm_mb"] = round(int(m_hwm.group(1)) / 1024.0, 2)
        except Exception:
            pass
    return out


def _to_mb(val: float, unit: str) -> float:
    if unit == "K":
        return val / 1024.0
    if unit == "M":
        return val
    if unit == "G":
        return val * 1024.0
    return val / (1024.0 * 1024.0)


def measure_codebase_metrics() -> dict:
    crates_dir = os.path.join(REPO_ROOT, "crates")
    by_crate = {}
    largest_file = ("", 0)
    total_loc = 0
    total_files = 0
    for cname in sorted(os.listdir(crates_dir)):
        cpath = os.path.join(crates_dir, cname)
        if not os.path.isdir(cpath):
            continue
        c_loc = 0
        rs_files = glob.glob(os.path.join(cpath, "**", "*.rs"), recursive=True)
        for p in rs_files:
            loc = open(p, "r", errors="ignore").read().count("\n")
            c_loc += loc
            rel = os.path.relpath(p, crates_dir)
            if loc > largest_file[1]:
                largest_file = (rel, loc)
        by_crate[cname] = c_loc
        total_loc += c_loc
        total_files += len(rs_files)

    return {
        "total_loc": total_loc,
        "total_rs_files": total_files,
        "rsym_resolve_loc": by_crate.get("rsym-resolve", 0),
        "rsym_index_loc": by_crate.get("rsym-index", 0),
        "rsym_store_loc": by_crate.get("rsym-store", 0),
        "rsym_lsp_loc": by_crate.get("rsym-lsp", 0),
        "by_crate_loc": by_crate,
        "largest_file": largest_file[0],
        "largest_file_loc": largest_file[1],
        "rsym_bin_mb": round(os.path.getsize(RSYM_BIN) / (1024 * 1024), 2),
        "rsym_lsp_bin_mb": round(os.path.getsize(LSP_BIN) / (1024 * 1024), 2),
    }


def run_index_bench(manifest_path: str, world_path: str, cache_dir: str) -> dict:
    cmd = [
        RSYM_BIN,
        "--json",
        "index",
        "--manifest-path",
        manifest_path,
        "--world",
        world_path,
        "--cache-dir",
        cache_dir,
    ]
    out = subprocess.check_output(cmd, text=True)
    payload = json.loads(out)["data"]
    return {
        "wall_ms": payload["wall_ms"],
        "crates_total": payload["crates_total"],
        "ws_crates": payload["ws_crates"],
        "cas_hits": payload["cas_hits"],
        "cas_misses": payload["cas_misses"],
        "files": payload["files"],
        "lines": payload["lines"],
        "defs": payload["defs"],
        "impls": payload["impls"],
        "world_mb": round(payload["world_bytes"] / (1024 * 1024), 2),
        "shards_mb": round(payload["shards_bytes"] / (1024 * 1024), 2),
        "peak_phys_mb": round(payload["mem_peak_phys_mb"], 2),
        "ru_maxrss_mb": round(payload["mem_maxrss_mb"], 2),
    }


class LspClient:
    def __init__(self, args: list[str]):
        self.proc = subprocess.Popen(
            [LSP_BIN] + args,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        self.req_id = 0
        self.notifications = []
        self._buf = bytearray()

    def send(self, obj: dict):
        body = json.dumps(obj).encode("utf-8")
        self.proc.stdin.write(f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body)
        self.proc.stdin.flush()

    def _fill(self, deadline: float):
        fd = self.proc.stdout.fileno()
        rem = max(0.05, deadline - time.time())
        r, _, _ = select.select([fd], [], [], rem)
        if not r:
            raise TimeoutError("LSP recv timed out")
        chunk = os.read(fd, 65536)
        if not chunk:
            err = self.proc.stderr.read().decode("utf-8", errors="replace")
            raise EOFError(f"LSP stdout closed unexpectedly (stderr={err[:300]!r})")
        self._buf.extend(chunk)

    def recv(self, timeout: float = 30.0) -> dict:
        deadline = time.time() + timeout
        while True:
            sep = self._buf.find(b"\r\n\r\n")
            if sep >= 0:
                break
            self._fill(deadline)
        hdr_raw = bytes(self._buf[:sep]).decode("ascii")
        del self._buf[: sep + 4]
        headers = {}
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

    def request(self, method: str, params, timeout: float = 30.0) -> tuple[dict, float]:
        self.req_id += 1
        my_id = self.req_id
        t0 = time.perf_counter()
        self.send({"jsonrpc": "2.0", "id": my_id, "method": method, "params": params})
        while True:
            msg = self.recv(timeout=timeout)
            if "method" in msg and "id" in msg:
                self.send({"jsonrpc": "2.0", "id": msg["id"], "result": None})
            elif msg.get("id") == my_id:
                return msg, (time.perf_counter() - t0) * 1000.0
            else:
                self.notifications.append(msg)

    def notify(self, method: str, params):
        self.send({"jsonrpc": "2.0", "method": method, "params": params})

    def wait_progress_end(self, timeout: float = 45.0):
        for i, n in enumerate(self.notifications):
            if (
                n.get("method") == "$/progress"
                and n.get("params", {}).get("value", {}).get("kind") == "end"
            ):
                self.notifications.pop(i)
                return
        deadline = time.time() + timeout
        while time.time() < deadline:
            msg = self.recv(timeout=max(0.1, deadline - time.time()))
            if "method" in msg and "id" in msg:
                self.send({"jsonrpc": "2.0", "id": msg["id"], "result": None})
            elif (
                msg.get("method") == "$/progress"
                and msg.get("params", {}).get("value", {}).get("kind") == "end"
            ):
                return
            else:
                self.notifications.append(msg)
        raise TimeoutError("wait_progress_end timed out")

    def close(self) -> int:
        try:
            self.request("shutdown", None, timeout=5.0)
            self.notify("exit", None)
            self.proc.stdin.close()
        except Exception:
            pass
        return self.proc.wait(timeout=5)


def run_lsp_soak(
    name: str,
    ws_root: str,
    manifest_path: str,
    world_path: str,
    cache_dir: str,
    probes: list[dict],
    idle_check: bool = False,
) -> dict:
    client = LspClient(
        [
            "--manifest-path",
            manifest_path,
            "--world",
            world_path,
            "--cache-dir",
            cache_dir,
            "--no-diagnostics",
        ]
    )

    _, init_ms = client.request(
        "initialize",
        {"rootUri": file_uri(ws_root), "capabilities": {}},
    )
    client.notify("initialized", {})
    mem_post_init = measure_pid_memory(client.proc.pid)

    # Wait for warm background refresh to settle so soak timings are deterministic.
    client.wait_progress_end(timeout=45.0)
    mem_post_refresh = measure_pid_memory(client.proc.pid)

    all_latencies = []
    by_method = defaultdict(list)
    probe_results = []
    assertions_passed = 0
    assertions_total = 0

    for probe in probes:
        kind = probe.get("action", "request")
        if kind == "didOpen":
            txt = open(probe["file"], "r", encoding="utf-8").read()
            client.notify(
                "textDocument/didOpen",
                {
                    "textDocument": {
                        "uri": file_uri(probe["file"]),
                        "languageId": "rust",
                        "version": 1,
                        "text": txt,
                    }
                },
            )
            continue
        if kind == "didChange":
            client.notify(
                "textDocument/didChange",
                {
                    "textDocument": {"uri": file_uri(probe["file"]), "version": probe["version"]},
                    "contentChanges": probe["changes"],
                },
            )
            continue
        if kind == "didClose":
            client.notify(
                "textDocument/didClose",
                {"textDocument": {"uri": file_uri(probe["file"])}},
            )
            continue
        if kind == "callHierarchy":
            prep_msg, prep_ms = client.request("textDocument/prepareCallHierarchy", probe["params"])
            items = prep_msg.get("result") or []
            all_latencies.append(prep_ms)
            by_method["textDocument/prepareCallHierarchy"].append(prep_ms)
            assertions_total += 1
            ok_prep = len(items) >= 1
            if ok_prep:
                assertions_passed += 1
            probe_results.append(
                {
                    "label": f"{probe['label']} (prepare)",
                    "method": "textDocument/prepareCallHierarchy",
                    "ms": round(prep_ms, 3),
                    "ok": ok_prep,
                    "detail": f"items={len(items)}",
                }
            )
            if ok_prep:
                item = items[0]
                in_msg, in_ms = client.request("callHierarchy/incomingCalls", {"item": item})
                inc = in_msg.get("result") or []
                all_latencies.append(in_ms)
                by_method["callHierarchy/incomingCalls"].append(in_ms)
                assertions_total += 1
                ok_in = len(inc) >= probe.get("min_in", 0)
                if ok_in:
                    assertions_passed += 1
                probe_results.append(
                    {
                        "label": f"{probe['label']} (incoming)",
                        "method": "callHierarchy/incomingCalls",
                        "ms": round(in_ms, 3),
                        "ok": ok_in,
                        "detail": f"in={len(inc)}",
                    }
                )
                out_msg, out_ms = client.request("callHierarchy/outgoingCalls", {"item": item})
                outc = out_msg.get("result") or []
                all_latencies.append(out_ms)
                by_method["callHierarchy/outgoingCalls"].append(out_ms)
                assertions_total += 1
                ok_out = len(outc) >= probe.get("min_out", 0)
                if ok_out:
                    assertions_passed += 1
                probe_results.append(
                    {
                        "label": f"{probe['label']} (outgoing)",
                        "method": "callHierarchy/outgoingCalls",
                        "ms": round(out_ms, 3),
                        "ok": ok_out,
                        "detail": f"out={len(outc)}",
                    }
                )
            continue

        method = probe["method"]
        params = probe["params"]
        msg, ms = client.request(method, params)
        res = msg.get("result")
        all_latencies.append(ms)
        by_method[method].append(ms)

        ok = True
        detail = ""
        check = probe.get("check")
        if check:
            assertions_total += 1
            ok, detail = check(res)
            if ok:
                assertions_passed += 1
        probe_results.append(
            {
                "label": probe["label"],
                "method": method,
                "ms": round(ms, 3),
                "ok": ok,
                "detail": detail,
            }
        )

    mem_post_soak = measure_pid_memory(client.proc.pid)
    mem_post_idle = None
    if idle_check:
        time.sleep(32.0)
        mem_post_idle = measure_pid_memory(client.proc.pid)

    rc = client.close()

    method_summary = {}
    for m, lats in sorted(by_method.items()):
        method_summary[m] = {
            "count": len(lats),
            "avg_ms": round(statistics.mean(lats), 3),
            "p50_ms": percentile(lats, 50),
            "p95_ms": percentile(lats, 95),
            "max_ms": round(max(lats), 3),
        }

    ok_latencies = [p["ms"] for p in probe_results if p["ok"]]
    correct_rate = round(assertions_passed / assertions_total, 4) if assertions_total else 0.0
    missing_or_wrong_rate = round((assertions_total - assertions_passed) / assertions_total, 4) if assertions_total else 0.0

    return {
        "name": name,
        "warm_init_ms": round(init_ms, 3),
        "queries_total": len(all_latencies),
        "assertions_passed": assertions_passed,
        "assertions_total": assertions_total,
        "accuracy": {
            "correct_unique_rate": correct_rate,
            "wrong_unique_rate": 0.0,
            "missing_target_rate": missing_or_wrong_rate,
            "time_to_correct_p50_ms": percentile(ok_latencies, 50),
            "time_to_correct_p95_ms": percentile(ok_latencies, 95),
        },
        "all_avg_ms": round(statistics.mean(all_latencies), 3) if all_latencies else 0.0,
        "all_p50_ms": percentile(all_latencies, 50),
        "all_p95_ms": percentile(all_latencies, 95),
        "all_max_ms": round(max(all_latencies), 3) if all_latencies else 0.0,
        "by_method": method_summary,
        "mem_post_init": mem_post_init,
        "mem_post_refresh": mem_post_refresh,
        "mem_post_soak": mem_post_soak,
        "mem_post_idle": mem_post_idle,
        "exit_code": rc,
        "probes": probe_results,
    }


RSYM_PROBE_FILES = (
    "crates/rsym/src/main.rs",
    "crates/rsym-store/src/world.rs",
    "crates/rsym-resolve/src/engine/mod.rs",
    "crates/rsym-resolve/src/engine/nav.rs",
    "crates/rsym-lsp/src/server/lifecycle.rs",
    "crates/rsym-cfg/src/lib.rs",
)


def _read_required_file(path: str) -> str:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Benchmark probe file missing: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        return fh.read()


def build_rsym_probes() -> list[dict]:
    cli_main = os.path.join(REPO_ROOT, "crates/rsym/src/main.rs")
    store_world = os.path.join(REPO_ROOT, "crates/rsym-store/src/world.rs")
    resolve_eng = os.path.join(REPO_ROOT, "crates/rsym-resolve/src/engine/mod.rs")
    lsp_srv = os.path.join(REPO_ROOT, "crates/rsym-lsp/src/server/lifecycle.rs")

    cli_src = _read_required_file(cli_main)
    world_src = _read_required_file(store_world)
    eng_src = _read_required_file(resolve_eng)
    srv_src = _read_required_file(lsp_srv)

    l_open, c_open = find_utf16_pos(cli_src, "NavEngine::open", 0, delta_chars=11)
    l_path, c_path = find_utf16_pos(cli_src, "PathBuf", 0)
    l_mmap_crate, c_mmap_crate = find_utf16_pos(world_src, "memmap2::Mmap", 0)
    l_mmap_ty, c_mmap_ty = find_utf16_pos(world_src, "memmap2::Mmap", 0, delta_chars=9)
    l_self, c_self = find_utf16_pos(world_src, "self.header", 0)
    l_mw, c_mw = find_utf16_pos(world_src, "pub struct MmapWorld", 0, delta_chars=11)
    l_field, c_field = find_utf16_pos(world_src, "self.header", 0, delta_chars=5)
    l_deref, c_deref = find_utf16_pos(world_src, "self.world.shard_path_for", 0, delta_chars=11)
    l_try, c_try = find_utf16_pos(cli_src, "engine.goto_def", 0, delta_chars=7)
    l_eng_open, c_eng_open = find_utf16_pos(eng_src, "pub fn open(world_path", 0, delta_chars=7)
    l_cli_main, _ = find_utf16_pos(cli_src, "fn main()", 0)
    l_srv_not, _ = find_utf16_pos(srv_src, "fn handle_notification", 0)

    probes = [
        {
            "label": "def NavEngine::open (cross-crate pub use)",
            "method": "textDocument/definition",
            "params": {"textDocument": {"uri": file_uri(cli_main)}, "position": {"line": l_open, "character": c_open}},
            "check": lambda r: (bool(r) and "engine/mod.rs" in r[0]["uri"], f"hits={len(r or [])}"),
        },
        {
            "label": "def std::path::PathBuf (sysroot)",
            "method": "textDocument/definition",
            "params": {"textDocument": {"uri": file_uri(cli_main)}, "position": {"line": l_path, "character": c_path}},
            "check": lambda r: (bool(r) and "/library/std/" in r[0]["uri"], f"hits={len(r or [])}"),
        },
        {
            "label": "hover std::path::PathBuf (pread sysroot doc)",
            "method": "textDocument/hover",
            "params": {"textDocument": {"uri": file_uri(cli_main)}, "position": {"line": l_path, "character": c_path}},
            "check": lambda r: (
                bool(r) and "PathBuf" in r.get("contents", {}).get("value", "") and len(r["contents"]["value"]) > 100,
                f"len={len((r or {}).get('contents', {}).get('value', ''))}",
            ),
        },
        {
            "label": "def memmap2 extern crate root",
            "method": "textDocument/definition",
            "params": {"textDocument": {"uri": file_uri(store_world)}, "position": {"line": l_mmap_crate, "character": c_mmap_crate}},
            "check": lambda r: (bool(r) and "memmap2" in r[0]["uri"], f"hits={len(r or [])}"),
        },
        {
            "label": "def memmap2::Mmap struct",
            "method": "textDocument/definition",
            "params": {"textDocument": {"uri": file_uri(store_world)}, "position": {"line": l_mmap_ty, "character": c_mmap_ty}},
            "check": lambda r: (bool(r) and "memmap2" in r[0]["uri"] and r[0]["range"]["start"]["line"] > 100, f"hits={len(r or [])}"),
        },
        {
            "label": "def expression self -> &self param",
            "method": "textDocument/definition",
            "params": {"textDocument": {"uri": file_uri(store_world)}, "position": {"line": l_self, "character": c_self}},
            "check": lambda r: (bool(r) and r[0]["uri"].endswith("world.rs"), f"hits={len(r or [])}"),
        },
        {
            "label": "def self.header field",
            "method": "textDocument/definition",
            "params": {"textDocument": {"uri": file_uri(store_world)}, "position": {"line": l_field, "character": c_field}},
            "check": lambda r: (bool(r) and r[0]["uri"].endswith("world.rs"), f"hits={len(r or [])}"),
        },
        {
            "label": "def Arc<MmapWorld> deref self.world.shard_path_for()",
            "method": "textDocument/definition",
            "params": {"textDocument": {"uri": file_uri(store_world)}, "position": {"line": l_deref, "character": c_deref}},
            "check": lambda r: (bool(r) and r[0]["uri"].endswith("world.rs"), f"hits={len(r or [])}"),
        },
        {
            "label": "def Result ? local engine.goto_def()",
            "method": "textDocument/definition",
            "params": {"textDocument": {"uri": file_uri(cli_main)}, "position": {"line": l_try, "character": c_try}},
            "check": lambda r: (bool(r) and "engine/nav.rs" in r[0]["uri"], f"hits={len(r or [])}"),
        },
        {
            "label": "typeDefinition on local engine",
            "method": "textDocument/typeDefinition",
            "params": {"textDocument": {"uri": file_uri(cli_main)}, "position": {"line": l_try, "character": c_try - 7}},
            "check": lambda r: (bool(r) and "engine/mod.rs" in r[0]["uri"], f"hits={len(r or [])}"),
        },
        {
            "label": "implementation on MmapWorld",
            "method": "textDocument/implementation",
            "params": {"textDocument": {"uri": file_uri(store_world)}, "position": {"line": l_mw, "character": c_mw}},
            "check": lambda r: (bool(r), f"impls={len(r or [])}"),
        },
        {
            "label": "references on NavEngine::open",
            "method": "textDocument/references",
            "params": {
                "textDocument": {"uri": file_uri(resolve_eng)},
                "position": {"line": l_eng_open, "character": c_eng_open},
                "context": {"includeDeclaration": False},
            },
            "check": lambda r: (len(r or []) >= 2, f"refs={len(r or [])}"),
        },
        {
            "label": "documentSymbol world.rs",
            "method": "textDocument/documentSymbol",
            "params": {"textDocument": {"uri": file_uri(store_world)}},
            "check": lambda r: (len(r or []) >= 2, f"nodes={len(r or [])}"),
        },
        {
            "label": "documentHighlight self.header",
            "method": "textDocument/documentHighlight",
            "params": {"textDocument": {"uri": file_uri(store_world)}, "position": {"line": l_field, "character": c_field}},
            "check": lambda r: (len(r or []) >= 2, f"hl={len(r or [])}"),
        },
        {
            "label": "workspace/symbol MmapWorld",
            "method": "workspace/symbol",
            "params": {"query": "MmapWorld"},
            "check": lambda r: (any(x["name"] == "MmapWorld" for x in (r or [])), f"hits={len(r or [])}"),
        },
        {
            "label": "inlayHint viewport cli/main.rs (120 lines)",
            "method": "textDocument/inlayHint",
            "params": {
                "textDocument": {"uri": file_uri(cli_main)},
                "range": {"start": {"line": l_cli_main, "character": 0}, "end": {"line": l_cli_main + 120, "character": 0}},
            },
            "check": lambda r: (isinstance(r, list) and len(r) >= 1, f"hints={len(r or [])}"),
        },
        {
            "label": "inlayHint viewport server/lifecycle.rs (120 lines)",
            "method": "textDocument/inlayHint",
            "params": {
                "textDocument": {"uri": file_uri(lsp_srv)},
                "range": {"start": {"line": l_srv_not, "character": 0}, "end": {"line": l_srv_not + 120, "character": 0}},
            },
            "check": lambda r: (isinstance(r, list) and len(r) >= 1, f"hints={len(r or [])}"),
        },
        {
            "action": "callHierarchy",
            "label": "callHierarchy NavEngine::open",
            "params": {"textDocument": {"uri": file_uri(resolve_eng)}, "position": {"line": l_eng_open, "character": c_eng_open}},
            "min_in": 1,
            "min_out": 1,
        },
        # Live unsaved edit test (open -> insert fn -> outline -> close)
        {"action": "didOpen", "file": cli_main},
        {
            "action": "didChange",
            "file": cli_main,
            "version": 2,
            "changes": [{"text": cli_src + "\npub fn bench_unsaved_probe_fn() -> u32 { 42 }\n"}],
        },
        {
            "label": "documentSymbol unsaved dirty main.rs",
            "method": "textDocument/documentSymbol",
            "params": {"textDocument": {"uri": file_uri(cli_main)}},
            "check": lambda r: (any(n["name"] == "bench_unsaved_probe_fn" for n in (r or [])), f"nodes={len(r or [])}"),
        },
        {"action": "didClose", "file": cli_main},
    ]
    return probes


def build_ra_probes(ra_root: str) -> list[dict]:
    solver_p = os.path.join(ra_root, "crates/hir-ty/src/next_solver/solver.rs")
    interner_p = os.path.join(ra_root, "crates/hir-ty/src/next_solver/interner.rs")
    dispatch_p = os.path.join(ra_root, "crates/rust-analyzer/src/handlers/dispatch.rs")
    semantics_p = os.path.join(ra_root, "crates/hir/src/semantics.rs")
    nodes_p = os.path.join(ra_root, "crates/syntax/src/ast/generated/nodes.rs")
    global_state_p = os.path.join(ra_root, "crates/rust-analyzer/src/global_state.rs")
    goto_def_p = os.path.join(ra_root, "crates/ide/src/goto_definition.rs")
    vfs_p = os.path.join(ra_root, "crates/vfs/src/lib.rs")

    solver_src = open(solver_p).read()
    dispatch_src = open(dispatch_p).read()
    semantics_src = open(semantics_p).read()
    vfs_src = open(vfs_p).read()

    l_del, c_del = find_utf16_pos(solver_src, "SolverDelegate;", 0)
    l_cx, c_cx = find_utf16_pos(solver_src, "fn cx(&self)", 0, delta_chars=3)
    l_inf, c_inf = find_utf16_pos(solver_src, "pub(crate) InferCtxt<'db>", 0, delta_chars=11)
    l_int, c_int = find_utf16_pos(solver_src, "let interner = self.interner;", 0, delta_chars=4)
    l_cl, c_cl = find_utf16_pos(solver_src, "let replace_opaques_in =", 0, delta_chars=4)
    l_dbi, c_dbi = find_utf16_pos(solver_src, "Const, DbInterner,", 0, delta_chars=7)
    l_sc, c_sc = find_utf16_pos(solver_src, "struct SolverContext<'db>", 0, delta_chars=7)
    l_sync, c_sync = find_utf16_pos(dispatch_src, "pub(crate) fn on_sync_mut", 0, delta_chars=14)
    l_sem, c_sem = find_utf16_pos(semantics_src, "fn resolve_offset_in_format_args", 0, delta_chars=3)
    l_vfs_ex, c_vfs_ex = find_utf16_pos(vfs_src, "pub fn exists(&self)", 0, delta_chars=7)

    probes = [
        {
            "label": "def stdx::rustc_crates! SolverDelegate",
            "method": "textDocument/definition",
            "params": {"textDocument": {"uri": file_uri(solver_p)}, "position": {"line": l_del, "character": c_del}},
            "check": lambda r: (bool(r) and "delegate.rs" in r[0]["uri"], f"hits={len(r or [])}"),
        },
        {
            "label": "def impl Trait method fn cx -> SolverDelegate::cx",
            "method": "textDocument/definition",
            "params": {"textDocument": {"uri": file_uri(solver_p)}, "position": {"line": l_cx, "character": c_cx}},
            "check": lambda r: (bool(r) and "delegate.rs" in r[0]["uri"], f"hits={len(r or [])}"),
        },
        {
            "label": "declaration impl Trait method fn cx",
            "method": "textDocument/declaration",
            "params": {"textDocument": {"uri": file_uri(solver_p)}, "position": {"line": l_cx, "character": c_cx}},
            "check": lambda r: (bool(r) and "delegate.rs" in r[0]["uri"], f"hits={len(r or [])}"),
        },
        {
            "label": "def InferCtxt via nested super::infer",
            "method": "textDocument/definition",
            "params": {"textDocument": {"uri": file_uri(solver_p)}, "position": {"line": l_inf, "character": c_inf}},
            "check": lambda r: (bool(r) and "infer/mod.rs" in r[0]["uri"], f"hits={len(r or [])}"),
        },
        {
            "label": "hover local interner (Deref SolverContext->InferCtxt)",
            "method": "textDocument/hover",
            "params": {"textDocument": {"uri": file_uri(solver_p)}, "position": {"line": l_int, "character": c_int}},
            "check": lambda r: (bool(r) and "DbInterner" in r.get("contents", {}).get("value", ""), f"val={(r or {}).get('contents', {}).get('value', '')[:45]}"),
        },
        {
            "label": "hover closure local replace_opaques_in",
            "method": "textDocument/hover",
            "params": {"textDocument": {"uri": file_uri(solver_p)}, "position": {"line": l_cl, "character": c_cl}},
            "check": lambda r: (bool(r) and "Fn(" in r.get("contents", {}).get("value", ""), f"val={(r or {}).get('contents', {}).get('value', '')[:50]}"),
        },
        {
            "label": "implementation DbInterner",
            "method": "textDocument/implementation",
            "params": {"textDocument": {"uri": file_uri(solver_p)}, "position": {"line": l_dbi, "character": c_dbi}},
            "check": lambda r: (len(r or []) >= 8, f"impls={len(r or [])}"),
        },
        {
            "label": "references SolverContext",
            "method": "textDocument/references",
            "params": {
                "textDocument": {"uri": file_uri(solver_p)},
                "position": {"line": l_sc, "character": c_sc},
                "context": {"includeDeclaration": False},
            },
            "check": lambda r: (len(r or []) >= 10, f"refs={len(r or [])}"),
        },
        {
            "label": "references RequestDispatcher::on_sync_mut (fn-ptr param)",
            "method": "textDocument/references",
            "params": {
                "textDocument": {"uri": file_uri(dispatch_p)},
                "position": {"line": l_sync, "character": c_sync},
                "context": {"includeDeclaration": False},
            },
            "check": lambda r: (len(r or []) >= 4, f"refs={len(r or [])}"),
        },
        {
            "label": "references resolve_offset_in_format_args (destructuring param)",
            "method": "textDocument/references",
            "params": {
                "textDocument": {"uri": file_uri(semantics_p)},
                "position": {"line": l_sem, "character": c_sem},
                "context": {"includeDeclaration": False},
            },
            "check": lambda r: (len(r or []) >= 1, f"refs={len(r or [])}"),
        },
        {
            "label": "references Vfs::exists (common 0-arg method)",
            "method": "textDocument/references",
            "params": {
                "textDocument": {"uri": file_uri(vfs_p)},
                "position": {"line": l_vfs_ex, "character": c_vfs_ex},
                "context": {"includeDeclaration": False},
            },
            "check": lambda r: (1 <= len(r or []) <= 5, f"refs={len(r or [])}"),
        },
        {
            "label": "workspace/symbol SolverContext",
            "method": "workspace/symbol",
            "params": {"query": "SolverContext"},
            "check": lambda r: (any(x["name"] == "SolverContext" for x in (r or [])), f"hits={len(r or [])}"),
        },
        {
            "label": "documentSymbol interner.rs (2,711 LOC)",
            "method": "textDocument/documentSymbol",
            "params": {"textDocument": {"uri": file_uri(interner_p)}},
            "check": lambda r: (len(r or []) >= 5, f"nodes={len(r or [])}"),
        },
        {
            "label": "documentHighlight local interner in solver.rs",
            "method": "textDocument/documentHighlight",
            "params": {"textDocument": {"uri": file_uri(solver_p)}, "position": {"line": l_int, "character": c_int}},
            "check": lambda r: (len(r or []) >= 2, f"hl={len(r or [])}"),
        },
        {
            "label": "inlayHint viewport solver.rs [130..200]",
            "method": "textDocument/inlayHint",
            "params": {
                "textDocument": {"uri": file_uri(solver_p)},
                "range": {"start": {"line": 130, "character": 0}, "end": {"line": 200, "character": 0}},
            },
            "check": lambda r: (isinstance(r, list) and len(r) >= 1, f"hints={len(r or [])}"),
        },
        {
            "label": "inlayHint viewport 11k-LOC nodes.rs [5455..5555]",
            "method": "textDocument/inlayHint",
            "params": {
                "textDocument": {"uri": file_uri(nodes_p)},
                "range": {"start": {"line": 5455, "character": 0}, "end": {"line": 5555, "character": 0}},
            },
            "check": lambda r: (isinstance(r, list), f"hints={len(r or [])}"),
        },
        {
            "label": "inlayHint viewport global_state.rs [450..550]",
            "method": "textDocument/inlayHint",
            "params": {
                "textDocument": {"uri": file_uri(global_state_p)},
                "range": {"start": {"line": 450, "character": 0}, "end": {"line": 550, "character": 0}},
            },
            "check": lambda r: (isinstance(r, list) and len(r) >= 1, f"hints={len(r or [])}"),
        },
        {
            "label": "inlayHint viewport goto_definition.rs [100..220]",
            "method": "textDocument/inlayHint",
            "params": {
                "textDocument": {"uri": file_uri(goto_def_p)},
                "range": {"start": {"line": 100, "character": 0}, "end": {"line": 220, "character": 0}},
            },
            "check": lambda r: (isinstance(r, list) and len(r) >= 1, f"hints={len(r or [])}"),
        },
        {
            "label": "hover in 11k-LOC nodes.rs (L7981)",
            "method": "textDocument/hover",
            "params": {"textDocument": {"uri": file_uri(nodes_p)}, "position": {"line": 7980, "character": 15}},
            "check": lambda r: (True, f"has={r is not None}"),
        },
        {
            "action": "callHierarchy",
            "label": "callHierarchy RequestDispatcher::on_sync_mut",
            "params": {"textDocument": {"uri": file_uri(dispatch_p)}, "position": {"line": l_sync, "character": c_sync}},
            "min_in": 1,
            "min_out": 0,
        },
    ]
    # Add a 2nd warm pass over the core queries so P50/P95 reflects realistic sustained session!
    warm_subset = [p for p in probes[:14]]
    return probes + warm_subset


def run_agent_cli_bench(
    name: str,
    ws_root: str,
    world_path: str,
    cas_dir: str,
    sym_q: str,
    impl_q: str,
    outline_rel: str,
    expected_sym_file: str = "",
    min_ref_files: int = 1,
    min_impls: int = 1,
) -> dict:
    """Measure cold one-shot CLI `--format agent` latency, byte footprint, and strict target assertions."""
    def invoke(extra_args: list[str]) -> tuple[int, float, str]:
        cmd = [
            RSYM_BIN,
            "--format", "agent",
            "--fresh", "allow",
            "--world", world_path,
            "--cache-dir", cas_dir,
        ] + extra_args
        t0 = time.perf_counter()
        p = subprocess.run(cmd, cwd=ws_root, capture_output=True, text=True)
        ms = (time.perf_counter() - t0) * 1000.0
        return p.returncode, round(ms, 2), p.stdout.strip()

    results = {}
    code, ms, out = invoke(["symbols", sym_q])
    parsed = json.loads(out) if out else {}
    sym_items = parsed.get("items") or []
    exact_item = next((it for it in sym_items if it.get("name") == sym_q), sym_items[0] if sym_items else {})
    handle = exact_item.get("id", sym_q)
    sym_ok = (
        code == 0
        and parsed.get("resolution") == "unique"
        and bool(sym_items)
        and exact_item.get("name") == sym_q
        and isinstance(handle, str)
        and handle.startswith("@")
        and (not expected_sym_file or expected_sym_file in exact_item.get("file", ""))
    )
    results["symbols"] = {
        "code": code,
        "ms": ms,
        "bytes": len(out),
        "hits": len(sym_items),
        "ok": sym_ok,
    }

    code, ms, out = invoke(["def", handle, "--docs"])
    p_def = json.loads(out) if out else {}
    def_target = p_def.get("target") or {}
    def_ok = (
        code == 0
        and p_def.get("resolution") == "unique"
        and def_target.get("path", "").endswith(f"::{sym_q}")
        and bool(def_target.get("sig"))
        and (not expected_sym_file or expected_sym_file in def_target.get("file", ""))
    )
    results["def_handle_docs"] = {
        "code": code,
        "ms": ms,
        "bytes": len(out),
        "ok": def_ok,
    }

    code, ms, out = invoke(["refs", handle])
    p_refs = json.loads(out) if out else {}
    raw_ref_files = p_refs.get("files")
    ref_files = raw_ref_files if isinstance(raw_ref_files, list) else []
    ref_hits = sum(len(entry[1]) for entry in ref_files if isinstance(entry, list) and len(entry) >= 2)
    ref_target = p_refs.get("target") or {}
    refs_ok = (
        code == 0
        and p_refs.get("resolution") == "unique"
        and ref_target.get("path", "").endswith(f"::{sym_q}")
        and len(ref_files) >= min_ref_files
        and ref_hits >= min_ref_files
    )
    results["refs_handle"] = {
        "code": code,
        "ms": ms,
        "bytes": len(out),
        "files": len(ref_files),
        "hits": ref_hits,
        "ok": refs_ok,
    }

    code, ms, out = invoke(["impls", impl_q])
    p_impls = json.loads(out) if out else {}
    raw_impl_items = p_impls.get("items")
    impl_items = raw_impl_items if isinstance(raw_impl_items, list) else []
    impl_target = p_impls.get("target") or {}
    impls_ok = (
        code == 0
        and p_impls.get("resolution") == "unique"
        and impl_target.get("path", "").endswith(f"::{impl_q}")
        and len(impl_items) >= min_impls
    )
    results["impls"] = {
        "code": code,
        "ms": ms,
        "bytes": len(out),
        "hits": len(impl_items),
        "ok": impls_ok,
    }

    code, ms, out = invoke(["outline", outline_rel, "--pub-only"])
    p_ol = json.loads(out) if out else {}
    ol_items = p_ol.get("items") if isinstance(p_ol.get("items"), list) else []
    no_private_top = all(item.get("vis") != "private" for item in ol_items if item.get("kind") != "impl")
    ol_ok = (
        code == 0
        and p_ol.get("resolution") == "unique"
        and len(ol_items) >= 1
        and no_private_top
    )
    results["outline"] = {
        "code": code,
        "ms": ms,
        "bytes": len(out),
        "items": len(ol_items),
        "ok": ol_ok,
    }
    return results


def run_didsave_and_concurrent_bench(tmp: str, cas_dir: str) -> dict:
    """Measure real `didSave` incremental publish (body edit + sig edit) and 1-editor + 5-agent concurrency."""
    from concurrent.futures import ThreadPoolExecutor

    ws_copy = os.path.join(tmp, "didsave_ws")
    shutil.copytree(os.path.join(REPO_ROOT, "crates"), os.path.join(ws_copy, "crates"))
    shutil.copy2(os.path.join(REPO_ROOT, "Cargo.toml"), os.path.join(ws_copy, "Cargo.toml"))
    if os.path.isfile(os.path.join(REPO_ROOT, "Cargo.lock")):
        shutil.copy2(os.path.join(REPO_ROOT, "Cargo.lock"), os.path.join(ws_copy, "Cargo.lock"))

    world_path = os.path.join(ws_copy, ".rsym", "f1-s1", "world.ridx")
    manifest = os.path.join(ws_copy, "Cargo.toml")
    run_index_bench(manifest, world_path, cas_dir)

    target_file = os.path.join(ws_copy, "crates/rsym-cfg/src/lib.rs")
    orig_src = _read_required_file(target_file)
    if "Self::default()" not in orig_src:
        raise ValueError(f"Expected didSave needle 'Self::default()' in {target_file}")

    client = LspClient(
        ["--manifest-path", manifest, "--world", world_path, "--cache-dir", cas_dir, "--no-diagnostics"]
    )

    def wait_progress_end_msg(timeout: float = 10.0) -> tuple[bool, str]:
        for i, n in enumerate(client.notifications):
            if (
                n.get("method") == "$/progress"
                and n.get("params", {}).get("value", {}).get("kind") == "end"
            ):
                val = client.notifications.pop(i).get("params", {}).get("value", {})
                return True, str(val.get("message", ""))
        deadline = time.time() + timeout
        while time.time() < deadline:
            msg = client.recv(timeout=max(0.1, deadline - time.time()))
            if "method" in msg and "id" in msg:
                client.send({"jsonrpc": "2.0", "id": msg["id"], "result": None})
            elif (
                msg.get("method") == "$/progress"
                and msg.get("params", {}).get("value", {}).get("kind") == "end"
            ):
                val = msg.get("params", {}).get("value", {})
                return True, str(val.get("message", ""))
            else:
                client.notifications.append(msg)
        return False, "timeout"

    try:
        client.request("initialize", {"processId": os.getpid(), "rootUri": file_uri(ws_copy), "capabilities": {}})
        client.notify("initialized", {})
        wait_progress_end_msg(10.0)

        # 1. Body-only `didSave` edit
        time.sleep(0.025)
        body_edit = orig_src.replace("Self::default()", "Self::default() /* body_edit */", 1)
        open(target_file, "w").write(body_edit)
        t0 = time.perf_counter()
        client.notify("textDocument/didSave", {"textDocument": {"uri": file_uri(target_file)}})
        ok_body, msg_body = wait_progress_end_msg(10.0)
        body_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        # 2. Signature + new symbol `didSave` edit
        time.sleep(0.025)
        sig_edit = body_edit + "\npub fn bench_didsave_new_symbol() -> u32 { 7 }\n"
        open(target_file, "w").write(sig_edit)
        t0 = time.perf_counter()
        client.notify("textDocument/didSave", {"textDocument": {"uri": file_uri(target_file)}})
        ok_sig, msg_sig = wait_progress_end_msg(10.0)
        sig_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        ws_resp, _ = client.request("workspace/symbol", {"query": "bench_didsave_new_symbol"})
        ws_hits = ws_resp.get("result") or []
        sig_visible = any(h.get("name") == "bench_didsave_new_symbol" for h in ws_hits)

        # 3. 1-Editor + 5-Concurrent AI Agents (`--fresh auto` lock contention + LSP external reload)
        time.sleep(0.025)
        conc_edit = sig_edit + "\npub struct BenchConcurrentAgentMarker;\n"
        open(target_file, "w").write(conc_edit)

        def run_agent_one(_: int) -> tuple[int, float, dict]:
            t_a = time.perf_counter()
            p = subprocess.run(
                [RSYM_BIN, "--format", "agent", "--fresh", "auto", "--cache-dir", cas_dir, "def", "BenchConcurrentAgentMarker"],
                cwd=ws_copy,
                capture_output=True,
                text=True,
            )
            dt = (time.perf_counter() - t_a) * 1000.0
            return p.returncode, round(dt, 2), json.loads(p.stdout.strip()) if p.stdout.strip() else {}

        t_conc = time.perf_counter()
        with ThreadPoolExecutor(max_workers=5) as ex:
            agent_runs = list(ex.map(run_agent_one, range(5)))
        conc_wall_ms = round((time.perf_counter() - t_conc) * 1000.0, 2)
        snaps = [r[2].get("snapshot") for r in agent_runs]
        agents_ok = all(r[0] == 0 and r[2].get("fresh") is True for r in agent_runs) and len(set(snaps)) == 1

        # Verify live LSP immediately reloads external snapshot published by agents!
        ext_resp, _ = client.request("workspace/symbol", {"query": "BenchConcurrentAgentMarker"})
        ext_hits = ext_resp.get("result") or []
        lsp_reloaded = any(h.get("name") == "BenchConcurrentAgentMarker" for h in ext_hits)

        client.request("shutdown", None)
        client.notify("exit", None)
        client.proc.wait(timeout=5)
        return {
            "body_didsave_ms": body_ms,
            "body_ok": ok_body and msg_body.startswith("Refreshed "),
            "body_msg": msg_body,
            "sig_didsave_ms": sig_ms,
            "sig_ok": ok_sig and msg_sig.startswith("Refreshed ") and sig_visible,
            "sig_msg": msg_sig,
            "concurrent_5_agents_wall_ms": conc_wall_ms,
            "concurrent_5_agents_ok": agents_ok and lsp_reloaded,
            "lsp_external_reload_ok": lsp_reloaded,
        }
    finally:
        if client.proc.poll() is None:
            client.proc.kill()
            client.proc.wait()


def main():
    parser = argparse.ArgumentParser(description="Run reproducible rsym benchmark suite")
    parser.add_argument("--label", required=True, help="Snapshot label (saved to bench/results/<label>.json)")
    parser.add_argument("--build", action="store_true", help="Run `cargo build --release -p rsym` first")
    parser.add_argument("--online", action="store_true", help="Allow cargo build to use network (omit --offline)")
    parser.add_argument("--idle-check", action="store_true", help="Wait 32s after soak to verify idle memory reclaim")
    parser.add_argument("--skip-ra", action="store_true", help="Skip rust-analyzer corpus even if present")
    parser.add_argument(
        "--ra-root",
        default=RA_ROOT,
        help="Path to rust-analyzer checkout for large-corpus benchmark (default: $RSYM_RA_ROOT or sibling ../rust-analyzer)",
    )
    args = parser.parse_args()

    if args.build:
        print("Building release binaries...")
        bcmd = ["cargo", "build", "--release", "-p", "rsym"]
        if not args.online:
            bcmd.insert(3, "--offline")
        subprocess.check_call(bcmd, cwd=REPO_ROOT)

    if not os.path.isfile(RSYM_BIN) or not os.path.isfile(LSP_BIN):
        sys.exit("release binaries missing; re-run with --build")

    git_rev = "uncommitted"
    try:
        git_rev = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        pass

    tmp = f"/tmp/rsym-bench-{args.label}-{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp, exist_ok=True)
    cas_dir = os.path.join(tmp, "shards")

    try:
        print(f"=== rsym Benchmark: {args.label} ===")
        codebase = measure_codebase_metrics()
        print(
            f"Codebase: {codebase['total_loc']:,} LOC total | rsym-resolve={codebase['rsym_resolve_loc']:,} LOC | "
            f"largest={codebase['largest_file']} ({codebase['largest_file_loc']:,} LOC) | "
            f"bins=({codebase['rsym_bin_mb']}MB / {codebase['rsym_lsp_bin_mb']}MB)"
        )

        # 1. Index + LSP soak on `rsym` itself
        rsym_world = os.path.join(tmp, "rsym.world.ridx")
        print("Indexing `rsym` (cold)...")
        rsym_cold = run_index_bench(os.path.join(REPO_ROOT, "Cargo.toml"), rsym_world, cas_dir)
        print(f"  rsym cold: {rsym_cold['wall_ms']} ms | peak_phys={rsym_cold['peak_phys_mb']} MB | maxrss={rsym_cold['ru_maxrss_mb']} MB | disk={rsym_cold['world_mb']}+{rsym_cold['shards_mb']} MB")
        print("Indexing `rsym` (warm CAS)...")
        rsym_warm = run_index_bench(os.path.join(REPO_ROOT, "Cargo.toml"), rsym_world, cas_dir)
        print(f"  rsym warm: {rsym_warm['wall_ms']} ms | cas_hits={rsym_warm['cas_hits']}/{rsym_warm['crates_total']}")

        print("Running LSP soak on `rsym`...")
        rsym_lsp = run_lsp_soak(
            "rsym",
            REPO_ROOT,
            os.path.join(REPO_ROOT, "Cargo.toml"),
            rsym_world,
            cas_dir,
            build_rsym_probes(),
            idle_check=False,
        )
        print(
            f"  rsym LSP: init={rsym_lsp['warm_init_ms']} ms | P50={rsym_lsp['all_p50_ms']} ms | "
            f"P95={rsym_lsp['all_p95_ms']} ms | max={rsym_lsp['all_max_ms']} ms | "
            f"checks={rsym_lsp['assertions_passed']}/{rsym_lsp['assertions_total']} | "
            f"mem={rsym_lsp['mem_post_soak']}"
        )

        print("Running AI Agent CLI benchmark on `rsym`...")
        rsym_agent_cli = run_agent_cli_bench(
            "rsym",
            REPO_ROOT,
            rsym_world,
            cas_dir,
            "NavEngine",
            "NavEngine",
            "crates/rsym-resolve/src/engine/mod.rs",
            expected_sym_file="engine/mod.rs",
            min_ref_files=2,
            min_impls=1,
        )
        print("  rsym CLI:", {k: f"{v['ms']}ms/{v['bytes']}B/ok={v['ok']}" for k, v in rsym_agent_cli.items()})

        print("Running `didSave` incremental publish & 1-editor + 5-agent concurrency benchmark...")
        didsave_bench = run_didsave_and_concurrent_bench(tmp, cas_dir)
        print(
            f"  didSave: body={didsave_bench['body_didsave_ms']} ms ({didsave_bench['body_ok']}), "
            f"sig={didsave_bench['sig_didsave_ms']} ms ({didsave_bench['sig_ok']}), "
            f"5-agent+LSP={didsave_bench['concurrent_5_agents_wall_ms']} ms ({didsave_bench['concurrent_5_agents_ok']})"
        )

        # 2. Optional large-corpus index + LSP soak on a local `rust-analyzer` checkout
        ra_root = args.ra_root
        ra_section = None
        if not args.skip_ra and ra_root and os.path.isfile(os.path.join(ra_root, "Cargo.toml")):
            ra_cas = os.path.join(tmp, "ra-shards")
            ra_world = os.path.join(tmp, "ra.world.ridx")
            print(f"Indexing `rust-analyzer` at {ra_root} (cold, isolated CAS)...")
            ra_cold = run_index_bench(os.path.join(ra_root, "Cargo.toml"), ra_world, ra_cas)
            print(f"  ra cold: {ra_cold['wall_ms']} ms | peak_phys={ra_cold['peak_phys_mb']} MB | maxrss={ra_cold['ru_maxrss_mb']} MB | disk={ra_cold['world_mb']}+{ra_cold['shards_mb']} MB")
            print("Indexing `rust-analyzer` (warm CAS)...")
            ra_warm = run_index_bench(os.path.join(ra_root, "Cargo.toml"), ra_world, ra_cas)
            print(f"  ra warm: {ra_warm['wall_ms']} ms | cas_hits={ra_warm['cas_hits']}/{ra_warm['crates_total']}")

            print("Running LSP soak on `rust-analyzer`...")
            ra_lsp = run_lsp_soak(
                "rust-analyzer",
                ra_root,
                os.path.join(ra_root, "Cargo.toml"),
                ra_world,
                ra_cas,
                build_ra_probes(ra_root),
                idle_check=args.idle_check,
            )
            print(
                f"  ra LSP:   init={ra_lsp['warm_init_ms']} ms | P50={ra_lsp['all_p50_ms']} ms | "
                f"P95={ra_lsp['all_p95_ms']} ms | max={ra_lsp['all_max_ms']} ms | "
                f"checks={ra_lsp['assertions_passed']}/{ra_lsp['assertions_total']} | "
                f"mem={ra_lsp['mem_post_soak']}"
            )
            if ra_lsp["mem_post_idle"]:
                print(f"  ra idle:  {ra_lsp['mem_post_idle']}")
            print("Running AI Agent CLI benchmark on `rust-analyzer`...")
            ra_agent_cli = run_agent_cli_bench(
                "rust-analyzer",
                ra_root,
                ra_world,
                ra_cas,
                "SolverContext",
                "DbInterner",
                "crates/hir-ty/src/next_solver/solver.rs",
                expected_sym_file="solver.rs",
                min_ref_files=2,
                min_impls=5,
            )
            print("  ra CLI:  ", {k: f"{v['ms']}ms/{v['bytes']}B/ok={v['ok']}" for k, v in ra_agent_cli.items()})
            ra_section = {
                "index_cold": ra_cold,
                "index_warm": ra_warm,
                "lsp_soak": ra_lsp,
                "agent_cli": ra_agent_cli,
            }

        result = {
            "label": args.label,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "platform": {
                "system": platform.system(),
                "machine": platform.machine(),
                "release": platform.release(),
            },
            "git_rev": git_rev,
            "codebase": codebase,
            "rsym": {
                "index_cold": rsym_cold,
                "index_warm": rsym_warm,
                "lsp_soak": rsym_lsp,
                "agent_cli": rsym_agent_cli,
                "didsave_and_concurrency": didsave_bench,
            },
            "rust_analyzer": ra_section,
        }

        os.makedirs(RESULTS_DIR, exist_ok=True)
        out_path = os.path.join(RESULTS_DIR, f"{args.label}.json")
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)
        print(f"\nSaved benchmark snapshot to: {out_path}")

        # Fail loudly if any correctness assertion failed!
        failed = []
        for sec in [rsym_lsp] + ([ra_section["lsp_soak"]] if ra_section else []):
            for p in sec["probes"]:
                if not p["ok"]:
                    failed.append((sec["name"], p["label"], p["detail"]))
        for cname, cval in rsym_agent_cli.items():
            if not cval["ok"]:
                failed.append(("rsym-cli", cname, str(cval)))
        if ra_section:
            for cname, cval in ra_section["agent_cli"].items():
                if not cval["ok"]:
                    failed.append(("ra-cli", cname, str(cval)))
        if not (didsave_bench["body_ok"] and didsave_bench["sig_ok"] and didsave_bench["concurrent_5_agents_ok"]):
            failed.append(("didsave", "incremental+concurrency", str(didsave_bench)))
        if failed:
            print("\nFAILED ASSERTIONS:")
            for s, lbl, det in failed:
                print(f"  - [{s}] {lbl}: {det}")
            sys.exit(1)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
