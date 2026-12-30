#!/usr/bin/env python3
"""
Large Monorepo Scale & Concurrent Agent Stress Benchmark (`bench/scale_bench.py`).

Generates disposable synthetic Cargo workspaces with 500, 1,000, and 2,000 workspace targets
(realistic cross-crate dependency DAG, structs, traits, impls, functions, cross-crate calls,
and tests) plus a 20-concurrent-agent stress test, measuring:
  - Cold index wall time, peak physical memory, max RSS, world/shards disk size
  - Warm open + semantic queries (`symbols`, `def`, `refs`, `impact`) latency & RSS
  - CAS-warm rebuild wall time & CAS hit rate
  - 1-crate, 8-crate, and 16-crate incremental `.rs`-only edit wall times, stat counts,
    and strict Incremental == Cold semantic parity!
  - 20-concurrent-agent query & batch stress test (P50 / P95 / max latency, 0 failures)

Usage:
  python3 bench/scale_bench.py --bin-dir .bench-bin
  python3 bench/scale_bench.py --targets 500,1000,2000 --agents 20 --bin-dir .bench-bin
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = str(Path(__file__).resolve().parent.parent)
DEFAULT_BIN_DIR = os.path.join(REPO_ROOT, "target", "release")
DEFAULT_OUTPUT = os.path.join(REPO_ROOT, "bench", "results", "scale_bench.json")
SCHEMA_VERSION = 1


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


def dir_size_bytes(path: str) -> int:
    total = 0
    if not os.path.isdir(path):
        return os.path.getsize(path) if os.path.isfile(path) else 0
    for root, _, files in os.walk(path):
        for fn in files:
            fp = os.path.join(root, fn)
            try:
                total += os.path.getsize(fp)
            except OSError:
                pass
    return total


def generate_synthetic_workspace(ws_dir: str, total_targets: int) -> dict[str, Any]:
    """
    Generate a realistic Cargo workspace with exactly `total_targets` workspace targets.

    Each workspace package contributes 4 targets (1 lib + 1 bin + 2 integration tests) and
    5 `.rs` files (`src/lib.rs`, `src/helpers.rs`, `src/bin/cli.rs`, `tests/smoke.rs`,
    `tests/flow.rs`), with realistic cross-crate dependency edges forming a DAG.
    """
    os.makedirs(ws_dir, exist_ok=True)
    # Create one shared non-workspace path dependency outside `[workspace]` so CAS-warm rebuilds
    # exercise real global CAS shard hits even under `--no-std` / offline environments.
    ext_dir = os.path.join(os.path.dirname(ws_dir), "ext_shared")
    os.makedirs(os.path.join(ext_dir, "src"), exist_ok=True)
    with open(os.path.join(ext_dir, "Cargo.toml"), "w", encoding="utf-8") as f:
        f.write(
            '[package]\nname = "ext_shared"\nversion = "0.1.0"\nedition = "2024"\n'
        )
    with open(os.path.join(ext_dir, "src", "lib.rs"), "w", encoding="utf-8") as f:
        f.write(
            "pub fn ext_mix(v: u64) -> u64 {\n    v.wrapping_mul(6364136223846793005).wrapping_add(1)\n}\n"
        )

    targets_per_pkg = 4
    num_pkgs = max(1, total_targets // targets_per_pkg)
    remainder = total_targets - (num_pkgs * targets_per_pkg)

    members: list[str] = []
    lib_files: list[str] = []

    for i in range(num_pkgs):
        pkg_name = f"svc_{i:04d}"
        pkg_rel = f"crates/{pkg_name}"
        pkg_dir = os.path.join(ws_dir, pkg_rel)
        os.makedirs(os.path.join(pkg_dir, "src", "bin"), exist_ok=True)
        os.makedirs(os.path.join(pkg_dir, "tests"), exist_ok=True)
        members.append(pkg_rel)

        deps_lines: list[str] = ['ext_shared = { path = "../../../ext_shared" }']
        dep_calls: list[str] = []
        if i == 0:
            dep_calls.append("acc = acc.wrapping_add(ext_shared::ext_mix(x));")
        if i > 0:
            prev_pkg = f"svc_{i - 1:04d}"
            deps_lines.append(f'{prev_pkg} = {{ path = "../{prev_pkg}" }}')
            dep_calls.append(f"acc = acc.wrapping_add({prev_pkg}::compute_{i - 1:04d}(x));")
        if i >= 4:
            anc = i // 2
            if anc != i - 1:
                anc_pkg = f"svc_{anc:04d}"
                deps_lines.append(f'{anc_pkg} = {{ path = "../{anc_pkg}" }}')
                dep_calls.append(f"acc = acc.wrapping_add({anc_pkg}::compute_{anc:04d}(x + 1));")

        deps_block = "\n".join(deps_lines)
        extra_tests_block = ""
        extra_test_count = 0
        if i == num_pkgs - 1 and remainder > 0:
            extra_test_count = remainder

        cargo_toml = (
            f'[package]\n'
            f'name = "{pkg_name}"\n'
            f'version = "0.1.0"\n'
            f'edition = "2024"\n\n'
            f'[dependencies]\n'
            f'{deps_block}\n'
            f'{extra_tests_block}'
        )
        with open(os.path.join(pkg_dir, "Cargo.toml"), "w", encoding="utf-8") as f:
            f.write(cargo_toml)

        helpers_rs = (
            f"pub fn mix_{i:04d}(a: u64, b: u64) -> u64 {{\n"
            f"    a.wrapping_mul(31).wrapping_add(b ^ {i + 7}u64)\n"
            f"}}\n"
        )
        with open(os.path.join(pkg_dir, "src", "helpers.rs"), "w", encoding="utf-8") as f:
            f.write(helpers_rs)

        calls_body = "\n    ".join(dep_calls) if dep_calls else f"acc = acc.wrapping_add({i + 1}u64);"
        lib_rs = (
            f"pub mod helpers;\n\n"
            f"pub trait Handler_{i:04d} {{\n"
            f"    fn handle(&self, input: u64) -> u64;\n"
            f"}}\n\n"
            f"pub struct Service_{i:04d} {{\n"
            f"    pub seed: u64,\n"
            f"}}\n\n"
            f"impl Handler_{i:04d} for Service_{i:04d} {{\n"
            f"    fn handle(&self, input: u64) -> u64 {{\n"
            f"        helpers::mix_{i:04d}(self.seed, input)\n"
            f"    }}\n"
            f"}}\n\n"
            f"pub fn compute_{i:04d}(x: u64) -> u64 {{\n"
            f"    let svc = Service_{i:04d} {{ seed: x }};\n"
            f"    let mut acc = svc.handle(x + 3);\n"
            f"    {calls_body}\n"
            f"    acc\n"
            f"}}\n"
        )
        lib_path = os.path.join(pkg_dir, "src", "lib.rs")
        with open(lib_path, "w", encoding="utf-8") as f:
            f.write(lib_rs)
        lib_files.append(lib_path)

        bin_rs = (
            f"fn main() {{\n"
            f"    let v = {pkg_name}::compute_{i:04d}(10);\n"
            f"    println!(\"{{v}}\");\n"
            f"}}\n"
        )
        with open(os.path.join(pkg_dir, "src", "bin", f"cli_{i:04d}.rs"), "w", encoding="utf-8") as f:
            f.write(bin_rs)

        for tname in ("smoke", "flow"):
            test_rs = (
                f"#[test]\n"
                f"fn test_{tname}_{i:04d}() {{\n"
                f"    let out = {pkg_name}::compute_{i:04d}(5);\n"
                f"    assert!(out > 0);\n"
                f"}}\n"
            )
            with open(os.path.join(pkg_dir, "tests", f"{tname}.rs"), "w", encoding="utf-8") as f:
                f.write(test_rs)

        for ex in range(extra_test_count):
            test_rs = (
                f"#[test]\n"
                f"fn test_extra_{ex}_{i:04d}() {{\n"
                f"    assert!({pkg_name}::compute_{i:04d}({ex + 1}) > 0);\n"
                f"}}\n"
            )
            with open(os.path.join(pkg_dir, "tests", f"extra_{ex}.rs"), "w", encoding="utf-8") as f:
                f.write(test_rs)

    members_toml = ",\n".join(f'    "{m}"' for m in members)
    root_toml = f'[workspace]\nmembers = [\n{members_toml}\n]\nresolver = "2"\n'
    with open(os.path.join(ws_dir, "Cargo.toml"), "w", encoding="utf-8") as f:
        f.write(root_toml)

    return {
        "num_packages": num_pkgs,
        "expected_targets": total_targets,
        "lib_files": lib_files,
    }


def run_json_cmd(
    cmd: list[str], cwd: str
) -> tuple[int, float, dict[str, Any] | None, str]:
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    parsed = None
    if proc.stdout.strip():
        try:
            parsed = json.loads(proc.stdout.strip().splitlines()[-1])
        except json.JSONDecodeError:
            try:
                parsed = json.loads(proc.stdout)
            except json.JSONDecodeError:
                parsed = None
    return proc.returncode, wall_ms, parsed, proc.stderr.strip()


def count_plan_stat_calls(world_path: str) -> dict[str, int]:
    """
    Compute exact deterministic `stat()` call budget executed by `plan.rs` incremental
    dirty-detection (`manifest_sigs + watched_dir_sigs + indexed_files + plan/world/stamp`).
    """
    plan_json = os.path.join(os.path.dirname(world_path), "plan.json")
    if not os.path.isfile(plan_json):
        return {"estimated_stats": 0, "manifests": 0, "watched_dirs": 0, "ws_files": 0}
    try:
        with open(plan_json, "r", encoding="utf-8") as f:
            plan = json.load(f)
    except Exception:
        return {"estimated_stats": 0, "manifests": 0, "watched_dirs": 0, "ws_files": 0}
    manifests = len(plan.get("manifest_sigs", []))
    watched_dirs = len(plan.get("watched_dir_sigs", []))
    ws_files = sum(
        len(c.get("files", []))
        for c in plan.get("crates", [])
        if c.get("is_workspace")
    )
    # 3 fixed stats: world.ridx, plan.json, plan.bin
    return {
        "estimated_stats": manifests + watched_dirs + ws_files + 3,
        "manifests": manifests,
        "watched_dirs": watched_dirs,
        "ws_files": ws_files,
    }


def strip_snapshot_for_parity(obj: Any) -> Any:
    """Normalize snapshot-specific fields (`snapshot`, `@<snap8>.` handle prefixes) for parity checks."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k in ("snapshot", "stats"):
                continue
            out[k] = strip_snapshot_for_parity(v)
        return out
    if isinstance(obj, list):
        return [strip_snapshot_for_parity(x) for x in obj]
    if isinstance(obj, str):
        return re.sub(r"@[0-9a-f]{8}\.", "@<SNAP>.", obj)
    return obj


def verify_incremental_cold_parity(
    rsym_bin: str,
    ws_dir: str,
    inc_world: str,
    cas_dir: str,
    probe_indices: list[int],
    tmp_root: str,
    tag: str,
) -> dict[str, Any]:
    cold_dir = os.path.join(tmp_root, f"cold_parity_{tag}")
    os.makedirs(cold_dir, exist_ok=True)
    cold_world = os.path.join(cold_dir, "world.ridx")
    rc, cold_ms, _, err = run_json_cmd(
        [
            rsym_bin,
            "index",
            "--no-std",
            "--force",
            "--json",
            "--world",
            cold_world,
            "--cache-dir",
            cas_dir,
        ],
        cwd=ws_dir,
    )
    if rc != 0:
        return {"ok": False, "error": f"cold parity index failed: {err}", "checked": 0, "matched": 0}

    queries: list[list[str]] = []
    for idx in probe_indices:
        pkg = f"svc_{idx:04d}"
        queries.append(["symbols", "--workspace-only", f"Service_{idx:04d}"])
        queries.append(["def", f"{pkg}::compute_{idx:04d}"])
        queries.append(["refs", f"{pkg}::compute_{idx:04d}"])
        queries.append(["impact", f"{pkg}::compute_{idx:04d}", "--depth", "2"])

    checked = 0
    matched = 0
    mismatches: list[str] = []
    for q in queries:
        checked += 1
        rc_i, _, inc_res, err_i = run_json_cmd(
            [rsym_bin, "--format", "agent", "--max-bytes", "0", "--fresh", "allow", "--world", inc_world, "--cache-dir", cas_dir] + q,
            cwd=ws_dir,
        )
        rc_c, _, cold_res, err_c = run_json_cmd(
            [rsym_bin, "--format", "agent", "--max-bytes", "0", "--fresh", "allow", "--world", cold_world, "--cache-dir", cas_dir] + q,
            cwd=ws_dir,
        )
        if rc_i == rc_c == 0 and strip_snapshot_for_parity(inc_res) == strip_snapshot_for_parity(cold_res):
            matched += 1
        else:
            mismatches.append(f"{' '.join(q)} (rc={rc_i}/{rc_c}, err={err_i or err_c})")

    shutil.rmtree(cold_dir, ignore_errors=True)
    return {
        "ok": matched == checked,
        "checked": checked,
        "matched": matched,
        "pct": round(100.0 * matched / checked, 2) if checked else 100.0,
        "cold_verify_ms": cold_ms,
        "mismatches": mismatches[:5],
    }


def edit_k_crates(lib_files: list[str], indices: list[int], salt: int) -> None:
    for idx in indices:
        p = lib_files[idx]
        with open(p, "r", encoding="utf-8") as f:
            txt = f.read()
        marker = f"    let _inc_salt = {salt}u64; acc = acc.wrapping_add(_inc_salt);\n"
        txt = re.sub(
            r"    let _inc_salt = \d+u64; acc = acc\.wrapping_add\(_inc_salt\);\n",
            "",
            txt,
        )
        txt = txt.replace("    acc\n}", f"{marker}    acc\n}}")
        st_before = os.stat(p)
        with open(p, "wb") as f:
            f.write(txt.encode("utf-8"))
        st_after = os.stat(p)
        if (st_after.st_size, st_after.st_mtime_ns) == (st_before.st_size, st_before.st_mtime_ns):
            os.utime(p, ns=(st_after.st_atime_ns, st_before.st_mtime_ns + 1_000_000))


def run_concurrent_agent_stress(
    rsym_bin: str,
    ws_dir: str,
    world_path: str,
    cas_dir: str,
    num_pkgs: int,
    num_agents: int,
) -> dict[str, Any]:
    """
    Spawn `num_agents` concurrent agent processes querying the workspace simultaneously
    (mix of `symbols`, `def`, `refs`, `impls`, `calls in`, `impact`, and `batch`).
    """
    def agent_worker(agent_id: int) -> dict[str, Any]:
        idx = (agent_id * 7) % max(1, num_pkgs)
        pkg = f"svc_{idx:04d}"
        batch_lines = [
            json.dumps({"id": f"a{agent_id}-1", "cmd": "symbols", "query": f"Service_{idx:04d}", "workspace_only": True}),
            json.dumps({"id": f"a{agent_id}-2", "cmd": "def", "target": f"{pkg}::compute_{idx:04d}"}),
            json.dumps({"id": f"a{agent_id}-3", "cmd": "refs", "target": f"{pkg}::compute_{idx:04d}"}),
            json.dumps({"id": f"a{agent_id}-4", "cmd": "impls", "target": f"{pkg}::Handler_{idx:04d}", "for_trait": True}),
            json.dumps({"id": f"a{agent_id}-5", "cmd": "impact", "target": f"{pkg}::compute_{idx:04d}", "depth": 2}),
        ]
        t0 = time.perf_counter()
        proc = subprocess.run(
            [
                rsym_bin,
                "--fresh",
                "auto",
                "--world",
                world_path,
                "--cache-dir",
                cas_dir,
                "batch",
            ],
            cwd=ws_dir,
            input="\n".join(batch_lines) + "\n",
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        valid = 0
        for ln in lines:
            try:
                v = json.loads(ln)
                if v.get("v") == 1 and "error" not in v:
                    valid += 1
            except json.JSONDecodeError:
                pass
        ok = proc.returncode == 0 and valid == len(batch_lines)
        return {
            "agent_id": agent_id,
            "ok": ok,
            "rc": proc.returncode,
            "wall_ms": wall_ms,
            "queries_ok": valid,
            "queries_total": len(batch_lines),
            "stderr": proc.stderr.strip()[:200] if not ok else "",
        }

    t_start = time.perf_counter()
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=num_agents) as pool:
        futs = [pool.submit(agent_worker, i) for i in range(num_agents)]
        for fut in as_completed(futs):
            results.append(fut.result())
    total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    latencies = [r["wall_ms"] for r in results]
    passed = sum(1 for r in results if r["ok"])
    failures = [r for r in results if not r["ok"]]
    return {
        "agents": num_agents,
        "queries_per_agent": 5,
        "total_queries": num_agents * 5,
        "agents_passed": passed,
        "agents_failed": len(failures),
        "total_wall_ms": total_ms,
        "agent_wall_p50_ms": percentile(latencies, 50),
        "agent_wall_p95_ms": percentile(latencies, 95),
        "agent_wall_max_ms": round(max(latencies), 2) if latencies else None,
        "failures": failures[:3],
    }


def benchmark_scale_tier(
    rsym_bin: str,
    total_targets: int,
    num_agents: int,
    run_stress: bool,
    keep_tmp: bool,
) -> dict[str, Any]:
    tmp_root = os.path.realpath(
        tempfile.mkdtemp(prefix=f"rsym_scale_{total_targets}_", dir="/tmp")
    )
    ws_dir = os.path.join(tmp_root, "workspace")
    cas_dir = os.path.join(tmp_root, "cas_shards")
    os.makedirs(cas_dir, exist_ok=True)
    world_path = os.path.join(ws_dir, ".rsym", "f1-s1", "world.ridx")

    try:
        t_gen = time.perf_counter()
        meta = generate_synthetic_workspace(ws_dir, total_targets)
        gen_ms = round((time.perf_counter() - t_gen) * 1000.0, 1)
        lib_files: list[str] = meta["lib_files"]
        num_pkgs: int = meta["num_packages"]
        print(
            f"\n=== Scale Tier: {total_targets} targets ({num_pkgs} packages, "
            f"generated in {gen_ms:.0f} ms) ==="
        )

        # 1. Cold index (empty .rsym/ and empty CAS)
        rc, cold_wall_ms, cold_json, err = run_json_cmd(
            [
                rsym_bin,
                "index",
                "--no-std",
                "--force",
                "--json",
                "--world",
                world_path,
                "--cache-dir",
                cas_dir,
            ],
            cwd=ws_dir,
        )
        if rc != 0 or not cold_json:
            raise RuntimeError(f"Cold index failed for {total_targets} targets: {err}")
        cold_data = cold_json["data"]
        rsym_dir_bytes = dir_size_bytes(os.path.join(ws_dir, ".rsym"))
        cas_dir_bytes = dir_size_bytes(cas_dir)
        stat_info = count_plan_stat_calls(world_path)
        print(
            f"  Cold index : {cold_data['wall_ms']} ms (proc {cold_wall_ms:.1f} ms) | "
            f"crates={cold_data['ws_crates']}, files={cold_data['files']}, defs={cold_data['defs']} | "
            f"peak_phys={cold_data['mem_peak_phys_mb']:.1f} MiB, maxrss={cold_data['mem_maxrss_mb']:.1f} MiB | "
            f"disk={rsym_dir_bytes / (1024 * 1024):.2f} MiB (world={cold_data['world_bytes'] / (1024 * 1024):.2f} MiB)"
        )

        # 2. Warm open + queries (including file-location path lookup via <file>:<line>:<col>!)
        mid_idx = num_pkgs // 2
        mid_pkg = f"svc_{mid_idx:04d}"
        mid_lib = f"crates/{mid_pkg}/src/lib.rs"
        warm_queries: dict[str, list[str]] = {
            "symbols": ["symbols", "--workspace-only", f"Service_{mid_idx:04d}"],
            "def_path": ["def", f"{mid_pkg}::compute_{mid_idx:04d}"],
            "def_pos": ["def", f"{mid_lib}:17:10"],
            "refs": ["refs", f"{mid_pkg}::compute_{mid_idx:04d}"],
            "impact": ["impact", f"{mid_pkg}::compute_{mid_idx:04d}", "--depth", "2"],
        }
        warm_metrics: dict[str, Any] = {}
        for label, qargs in warm_queries.items():
            rc_q, proc_ms, q_json, err_q = run_json_cmd(
                [
                    rsym_bin,
                    "--format",
                    "agent",
                    "--stats",
                    "--fresh",
                    "allow",
                    "--world",
                    world_path,
                    "--cache-dir",
                    cas_dir,
                ]
                + qargs,
                cwd=ws_dir,
            )
            if rc_q != 0 or not q_json:
                raise RuntimeError(f"Warm query {label} failed (rc={rc_q}): {err_q or q_json}")
            st = q_json.get("stats", {})
            warm_metrics[label] = {
                "proc_ms": proc_ms,
                "elapsed_ms": st.get("elapsed_ms"),
                "rss_mb": st.get("rss_mb"),
                "phys_mb": st.get("phys_mb"),
            }
        print(
            f"  Warm open  : def_pos={warm_metrics['def_pos']['elapsed_ms']}ms "
            f"(proc {warm_metrics['def_pos']['proc_ms']}ms, phys={warm_metrics['def_pos']['phys_mb']}MiB) | "
            f"refs={warm_metrics['refs']['elapsed_ms']}ms | impact={warm_metrics['impact']['elapsed_ms']}ms"
        )

        # 3. CAS-warm rebuild (remove world.ridx & plan, keep shards/CAS warm, rebuild)
        for fname in ("world.ridx", "world.ridx.stamp", "plan.json", "plan.bin"):
            fp = os.path.join(os.path.dirname(world_path), fname)
            if os.path.exists(fp):
                os.unlink(fp)
        rc_cas, cas_wall_ms, cas_json, err_cas = run_json_cmd(
            [
                rsym_bin,
                "index",
                "--no-std",
                "--force",
                "--json",
                "--world",
                world_path,
                "--cache-dir",
                cas_dir,
            ],
            cwd=ws_dir,
        )
        if rc_cas != 0 or not cas_json:
            raise RuntimeError(f"CAS rebuild failed: {err_cas}")
        cas_data = cas_json["data"]
        print(
            f"  CAS rebuild: {cas_data['wall_ms']} ms (proc {cas_wall_ms:.1f} ms) | "
            f"cas_hits={cas_data['cas_hits']}, cas_misses={cas_data['cas_misses']}"
        )

        # 4. Incremental edits: 1, 8, and 16 dirty crates + Incremental == Cold parity verification!
        inc_results: dict[str, Any] = {}
        for k in (1, 8, 16):
            k_eff = min(k, num_pkgs)
            # Spread edited crates across workspace so DAG + world merge are exercised cleanly.
            step = max(1, num_pkgs // k_eff)
            edit_indices = [(j * step) % num_pkgs for j in range(k_eff)]
            edit_k_crates(lib_files, edit_indices, salt=100 + k)

            rc_inc, inc_proc_ms, inc_json, err_inc = run_json_cmd(
                [
                    rsym_bin,
                    "index",
                    "--no-std",
                    "--json",
                    "--world",
                    world_path,
                    "--cache-dir",
                    cas_dir,
                ],
                cwd=ws_dir,
            )
            if rc_inc != 0 or not inc_json:
                raise RuntimeError(f"Incremental {k}-crate edit failed: {err_inc}")
            inc_data = inc_json["data"]
            probe_ids = edit_indices[:3]
            parity = verify_incremental_cold_parity(
                rsym_bin,
                ws_dir,
                world_path,
                cas_dir,
                probe_ids,
                tmp_root,
                tag=f"k{k}",
            )
            inc_results[f"{k}_crates"] = {
                "dirty_crates": k_eff,
                "wall_ms": inc_data["wall_ms"],
                "proc_ms": inc_proc_ms,
                "mem_peak_phys_mb": inc_data["mem_peak_phys_mb"],
                "mem_maxrss_mb": inc_data["mem_maxrss_mb"],
                "cas_hits": inc_data["cas_hits"],
                "cas_misses": inc_data["cas_misses"],
                "parity": parity,
            }
            print(
                f"  Inc {k:2d}-crate: {inc_data['wall_ms']} ms (proc {inc_proc_ms:.1f} ms) | "
                f"peak_phys={inc_data['mem_peak_phys_mb']:.1f} MiB | "
                f"parity={parity['matched']}/{parity['checked']} ({parity['pct']}%)"
            )
            if not parity["ok"]:
                raise RuntimeError(
                    f"Incremental != Cold parity failure on {total_targets} targets / {k}-crate edit: {parity}"
                )

        # 5. Concurrent agent stress test (20 concurrent agents!)
        stress_result = None
        if run_stress:
            stress_result = run_concurrent_agent_stress(
                rsym_bin, ws_dir, world_path, cas_dir, num_pkgs, num_agents
            )
            print(
                f"  {num_agents}-agents : passed={stress_result['agents_passed']}/{num_agents} "
                f"({stress_result['total_queries']} queries in {stress_result['total_wall_ms']} ms) | "
                f"agent P50={stress_result['agent_wall_p50_ms']}ms, P95={stress_result['agent_wall_p95_ms']}ms"
            )
            if stress_result["agents_failed"] > 0:
                raise RuntimeError(
                    f"Concurrent agent stress failures: {stress_result['failures']}"
                )

        return {
            "targets": total_targets,
            "packages": num_pkgs,
            "ws_crates": cold_data["ws_crates"],
            "files": cold_data["files"],
            "defs": cold_data["defs"],
            "impls": cold_data["impls"],
            "cold_index": {
                "wall_ms": cold_data["wall_ms"],
                "proc_ms": cold_wall_ms,
                "mem_peak_phys_mb": cold_data["mem_peak_phys_mb"],
                "mem_maxrss_mb": cold_data["mem_maxrss_mb"],
                "world_bytes": cold_data["world_bytes"],
                "shards_bytes": cold_data["shards_bytes"],
                "rsym_dir_bytes": rsym_dir_bytes,
                "cas_dir_bytes": cas_dir_bytes,
            },
            "stat_count": stat_info,
            "warm_queries": warm_metrics,
            "cas_rebuild": {
                "wall_ms": cas_data["wall_ms"],
                "proc_ms": cas_wall_ms,
                "cas_hits": cas_data["cas_hits"],
                "cas_misses": cas_data["cas_misses"],
            },
            "incremental": inc_results,
            "concurrent_agents": stress_result,
        }
    finally:
        if not keep_tmp:
            shutil.rmtree(tmp_root, ignore_errors=True)
        else:
            print(f"  [keep-tmp] retained: {tmp_root}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Synthetic large monorepo scale benchmark (500/1000/2000 targets + 20 concurrent agents)."
    )
    parser.add_argument(
        "--targets",
        default="500,1000,2000",
        help="Comma-separated workspace target counts to benchmark (default: 500,1000,2000).",
    )
    parser.add_argument(
        "--agents",
        type=int,
        default=20,
        help="Number of concurrent agent processes for the concurrency stress test (default: 20).",
    )
    parser.add_argument(
        "--bin-dir",
        default=DEFAULT_BIN_DIR,
        help="Directory containing `rsym` release binary (default: target/release).",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help="Output JSON path (default: bench/results/scale_bench.json).",
    )
    parser.add_argument(
        "--keep-tmp",
        action="store_true",
        help="Keep disposable /tmp workspaces after run.",
    )
    args = parser.parse_args()

    bin_dir = os.path.abspath(args.bin_dir)
    rsym_bin = os.path.join(bin_dir, "rsym")
    if not os.path.isfile(rsym_bin):
        sys.exit(f"Missing rsym binary at {rsym_bin}")

    tiers = [int(x.strip()) for x in args.targets.split(",") if x.strip()]
    results: list[dict[str, Any]] = []
    t_all = time.perf_counter()

    for idx, t_count in enumerate(tiers):
        # Run the 20-concurrent-agent stress test on every tier (or at least the largest tier;
        # running on all tiers gives full visibility and takes < 1s per tier!).
        res = benchmark_scale_tier(
            rsym_bin=rsym_bin,
            total_targets=t_count,
            num_agents=args.agents,
            run_stress=True,
            keep_tmp=args.keep_tmp,
        )
        results.append(res)

    payload = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "host": f"{platform.system()}-{platform.release()}-{platform.machine()}",
        "total_wall_s": round(time.perf_counter() - t_all, 2),
        "tiers": results,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")

    print("\n=== Scale Benchmark Summary ===")
    print(
        "| Targets | Files | Cold (ms) | CAS Rebuild (ms) | Inc 1cr (ms) | Inc 8cr (ms) | Inc 16cr (ms) | Warm def_pos (ms) | Peak Phys (MiB) | Disk (MiB) | Stats | 20-Agent P95 (ms) |"
    )
    print(
        "|--------:|------:|----------:|-----------------:|-------------:|-------------:|--------------:|------------------:|----------------:|-----------:|------:|------------------:|"
    )
    for r in results:
        ci = r["cold_index"]
        cr = r["cas_rebuild"]
        inc = r["incremental"]
        wq = r["warm_queries"]["def_pos"]
        ag = r["concurrent_agents"]
        disk_mb = round(ci["rsym_dir_bytes"] / (1024 * 1024), 2)
        print(
            f"| {r['ws_crates']:7d} | {r['files']:5d} | {ci['wall_ms']:9.0f} | "
            f"{cr['wall_ms']:16.0f} | {inc['1_crates']['wall_ms']:12.0f} | "
            f"{inc['8_crates']['wall_ms']:12.0f} | {inc['16_crates']['wall_ms']:13.0f} | "
            f"{str(wq['elapsed_ms']):>17s} | {ci['mem_peak_phys_mb']:15.1f} | "
            f"{disk_mb:10.2f} | {r['stat_count']['estimated_stats']:5d} | "
            f"{str(ag['agent_wall_p95_ms'] if ag else 'N/A'):>17s} |"
        )
    print(f"\nSaved JSON: {args.output}")


if __name__ == "__main__":
    main()
