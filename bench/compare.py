#!/usr/bin/env python3
"""
Side-by-side Markdown diff comparing two `bench/run_bench.py` JSON snapshots.

Enforces strict benchmark integrity:
  - Missing LSP methods in `after` are flagged as `MISSING` (NEVER `0.00 ms` speedup!)
    and cause a non-zero exit code.
  - Any failing correctness assertion (`assertions_passed < assertions_total`) or shrunk
    probe suite (`after.assertions_total < before.assertions_total`) causes a non-zero exit code.
  - Surfaces accuracy metrics (Correct Unique Rate, Wrong Unique Rate, Missing Target Rate,
    Time to Correct Result) alongside Peak/Idle RSS and per-method P50/P95/Max latency.

Usage:
  python3 bench/compare.py bench/results/before_refactor.json bench/results/after_refactor.json
"""

import json
import sys


def fmt_delta(a, b, unit="", lower_is_better=True):
    if a is None or b is None:
        return "n/a"
    diff = b - a
    pct = (diff / a * 100.0) if a != 0 else 0.0
    sign = "+" if diff > 0 else ""
    tag = ""
    if abs(pct) >= 3.0:
        better = (diff < 0) if lower_is_better else (diff > 0)
        tag = " (better)" if better else " (slower/higher)"
    if isinstance(a, int) and isinstance(b, int):
        return f"{sign}{diff:,}{unit} ({sign}{pct:.1f}%){tag}"
    return f"{sign}{diff:.2f}{unit} ({sign}{pct:.1f}%){tag}"


def row(metric, a, b, unit="", lower_is_better=True):
    fa = f"{a:,}{unit}" if isinstance(a, int) else (f"{a:.2f}{unit}" if isinstance(a, float) else str(a))
    fb = f"{b:,}{unit}" if isinstance(b, int) else (f"{b:.2f}{unit}" if isinstance(b, float) else str(b))
    print(f"| {metric} | {fa} | {fb} | {fmt_delta(a, b, unit, lower_is_better)} |")


def fmt_method_triple(m: dict | None) -> str:
    if m is None:
        return "MISSING"
    return f"{m['p50_ms']:.2f} / {m['p95_ms']:.2f} / {m['max_ms']:.2f} ms"


def main():
    if len(sys.argv) != 3:
        sys.exit("Usage: python3 bench/compare.py <before.json> <after.json>")
    a = json.load(open(sys.argv[1]))
    b = json.load(open(sys.argv[2]))

    integrity_failures: list[str] = []

    print(f"## rsym Benchmark Comparison: `{a['label']}` vs `{b['label']}`\n")
    print("| Metric | Before | After | Delta |")
    print("| :--- | ---: | ---: | :--- |")

    ca, cb = a["codebase"], b["codebase"]
    row("Total workspace LOC", ca["total_loc"], cb["total_loc"], " LOC")
    row("`rsym-resolve` LOC", ca["rsym_resolve_loc"], cb["rsym_resolve_loc"], " LOC")
    row("Largest single file LOC", ca["largest_file_loc"], cb["largest_file_loc"], " LOC")
    row("`rsym-lsp` release binary", ca["rsym_lsp_bin_mb"], cb["rsym_lsp_bin_mb"], " MB")

    for key, title in [("rsym", "rsym"), ("rust_analyzer", "rust-analyzer")]:
        sa, sb = a.get(key), b.get(key)
        if not sa or not sb:
            if sa and not sb:
                integrity_failures.append(f"[{title}] corpus section missing in after snapshot")
            continue
        print(f"\n### Corpus: `{title}`\n")
        print("| Metric | Before | After | Delta |")
        print("| :--- | ---: | ---: | :--- |")
        row("Cold index wall time", sa["index_cold"]["wall_ms"], sb["index_cold"]["wall_ms"], " ms")
        row("Cold index `peak_phys`", sa["index_cold"]["peak_phys_mb"], sb["index_cold"]["peak_phys_mb"], " MB")
        row("Cold index `ru_maxrss`", sa["index_cold"]["ru_maxrss_mb"], sb["index_cold"]["ru_maxrss_mb"], " MB")
        row("Warm CAS index wall time", sa["index_warm"]["wall_ms"], sb["index_warm"]["wall_ms"], " ms")
        row("`world.ridx` disk size", sa["index_cold"]["world_mb"], sb["index_cold"]["world_mb"], " MB")
        row("Shards disk size", sa["index_cold"]["shards_mb"], sb["index_cold"]["shards_mb"], " MB")

        la, lb = sa["lsp_soak"], sb["lsp_soak"]
        row("LSP warm `initialize`", la["warm_init_ms"], lb["warm_init_ms"], " ms")
        row("LSP all-queries P50", la["all_p50_ms"], lb["all_p50_ms"], " ms")
        row("LSP all-queries P95", la["all_p95_ms"], lb["all_p95_ms"], " ms")
        row("LSP all-queries Max", la["all_max_ms"], lb["all_max_ms"], " ms")
        row(
            "LSP correctness assertions",
            la["assertions_passed"],
            lb["assertions_passed"],
            f"/{lb['assertions_total']}",
            lower_is_better=False,
        )

        # Strict assertion & probe-count integrity guards
        if lb["assertions_passed"] < lb["assertions_total"]:
            integrity_failures.append(
                f"[{title}] LSP assertions failed: {lb['assertions_passed']}/{lb['assertions_total']}"
            )
        if lb["assertions_total"] < la["assertions_total"]:
            integrity_failures.append(
                f"[{title}] LSP probe assertion count shrank: {la['assertions_total']} -> {lb['assertions_total']}"
            )
        if lb["assertions_passed"] < la["assertions_passed"]:
            integrity_failures.append(
                f"[{title}] LSP passed assertion count regressed: {la['assertions_passed']} -> {lb['assertions_passed']}"
            )

        # Accuracy telemetry (when present in either snapshot, fallback derived from assertions)
        acc_a = la.get("accuracy") or {
            "correct_unique_rate": (la["assertions_passed"] / la["assertions_total"]) if la["assertions_total"] else 0.0,
            "wrong_unique_rate": 0.0,
            "missing_target_rate": ((la["assertions_total"] - la["assertions_passed"]) / la["assertions_total"]) if la["assertions_total"] else 0.0,
            "time_to_correct_p95_ms": la["all_p95_ms"],
        }
        acc_b = lb.get("accuracy") or {
            "correct_unique_rate": (lb["assertions_passed"] / lb["assertions_total"]) if lb["assertions_total"] else 0.0,
            "wrong_unique_rate": 0.0,
            "missing_target_rate": ((lb["assertions_total"] - lb["assertions_passed"]) / lb["assertions_total"]) if lb["assertions_total"] else 0.0,
            "time_to_correct_p95_ms": lb["all_p95_ms"],
        }
        row(
            "Correct Unique Rate",
            acc_a["correct_unique_rate"] * 100.0,
            acc_b["correct_unique_rate"] * 100.0,
            "%",
            lower_is_better=False,
        )
        row("Wrong Unique Rate", acc_a["wrong_unique_rate"] * 100.0, acc_b["wrong_unique_rate"] * 100.0, "%")
        row("Missing Target Rate", acc_a["missing_target_rate"] * 100.0, acc_b["missing_target_rate"] * 100.0, "%")
        if acc_a.get("time_to_correct_p95_ms") is not None and acc_b.get("time_to_correct_p95_ms") is not None:
            row(
                "Time to Correct Result (P95)",
                acc_a["time_to_correct_p95_ms"],
                acc_b["time_to_correct_p95_ms"],
                " ms",
            )

        if "phys_footprint_mb" in la["mem_post_soak"] and "phys_footprint_mb" in lb["mem_post_soak"]:
            row(
                "Daemon `phys_footprint` (post-soak)",
                la["mem_post_soak"]["phys_footprint_mb"],
                lb["mem_post_soak"]["phys_footprint_mb"],
                " MB",
            )
        row(
            "Daemon `ps rss` (post-soak)",
            la["mem_post_soak"]["ps_rss_mb"],
            lb["mem_post_soak"]["ps_rss_mb"],
            " MB",
        )
        if la.get("mem_post_idle") and lb.get("mem_post_idle"):
            if "phys_footprint_mb" in la["mem_post_idle"] and "phys_footprint_mb" in lb["mem_post_idle"]:
                row(
                    "Daemon `phys_footprint` (post-32s idle)",
                    la["mem_post_idle"]["phys_footprint_mb"],
                    lb["mem_post_idle"]["phys_footprint_mb"],
                    " MB",
                )
            row(
                "Daemon `ps rss` (post-32s idle)",
                la["mem_post_idle"]["ps_rss_mb"],
                lb["mem_post_idle"]["ps_rss_mb"],
                " MB",
            )

        # Agent CLI integrity check
        cli_a = sa.get("agent_cli") or {}
        cli_b = sb.get("agent_cli") or {}
        for cname in sorted(set(cli_a) | set(cli_b)):
            if cname in cli_a and cname not in cli_b:
                integrity_failures.append(f"[{title}] agent_cli check `{cname}` MISSING in after snapshot")
            elif cname in cli_b and not cli_b[cname].get("ok"):
                integrity_failures.append(f"[{title}] agent_cli check `{cname}` FAILED in after snapshot")

        print(f"\n#### Per-Method Latency (`{title}`)\n")
        print("| Method | Before P50 / P95 / Max | After P50 / P95 / Max | P95 Delta |")
        print("| :--- | :--- | :--- | :--- |")
        methods = sorted(set(la["by_method"]) | set(lb["by_method"]))
        for m in methods:
            ma = la["by_method"].get(m)
            mb = lb["by_method"].get(m)
            if ma is not None and mb is None:
                integrity_failures.append(f"[{title}] LSP method `{m}` MISSING in after snapshot")
                delta_str = "MISSING (regression)"
            elif ma is None and mb is not None:
                delta_str = "NEW"
            else:
                delta_str = fmt_delta(ma["p95_ms"], mb["p95_ms"], " ms")
            print(
                f"| `{m}` | {fmt_method_triple(ma)} | "
                f"{fmt_method_triple(mb)} | "
                f"{delta_str} |"
            )

    if integrity_failures:
        print("\n### BENCHMARK INTEGRITY FAILURES\n")
        for f in integrity_failures:
            print(f"- {f}")
        sys.exit(1)


if __name__ == "__main__":
    main()
