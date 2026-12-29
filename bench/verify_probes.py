#!/usr/bin/env python3
"""
Fast self-contained smoke-checker verifying that every hardcoded workspace probe
file, needle, and edit target in `bench/run_bench.py`, `bench/parity_vs_ra.py`,
and `bench/regression_guard.py` resolves cleanly in the current repository.

Exits non-zero on any missing file, missing needle, probe count drift, or
invalid `bench/corpora.toml` manifest.

Usage:
  python3 bench/verify_probes.py
"""

from __future__ import annotations

import os
import re
import sys
import urllib.parse
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
sys.path.insert(0, str(BENCH_DIR))

import parity_vs_ra  # noqa: E402
import regression_guard  # noqa: E402
import run_bench  # noqa: E402


def _uri_to_path(uri: str) -> Path:
    parsed = urllib.parse.urlparse(uri)
    if parsed.scheme != "file":
        raise ValueError(f"Expected file:// URI, got {uri!r}")
    return Path(urllib.parse.unquote(parsed.path))


def _check_probe_uris(name: str, probes: list[dict], errors: list[str]) -> int:
    checked = 0
    for idx, probe in enumerate(probes):
        if "file" in probe:
            p = Path(probe["file"])
            checked += 1
            if not p.is_file():
                errors.append(f"{name} probe[{idx}] missing file: {p}")
        params = probe.get("params")
        if isinstance(params, dict):
            td = params.get("textDocument")
            if isinstance(td, dict) and "uri" in td:
                p = _uri_to_path(td["uri"])
                checked += 1
                if not p.is_file():
                    errors.append(f"{name} probe[{idx}] ({probe.get('label') or probe.get('id')}) missing URI file: {p}")
                else:
                    lines = p.read_text(encoding="utf-8").splitlines()
                    pos = params.get("position")
                    if isinstance(pos, dict):
                        ln = int(pos["line"])
                        ch = int(pos["character"])
                        if not (0 <= ln < len(lines)):
                            errors.append(
                                f"{name} probe[{idx}] line {ln} out of range (0..{len(lines) - 1}) in {p.relative_to(REPO_ROOT)}"
                            )
                        else:
                            u16_len = len(lines[ln].encode("utf-16-le")) // 2
                            if not (0 <= ch <= u16_len):
                                errors.append(
                                    f"{name} probe[{idx}] utf16 col {ch} out of range (0..{u16_len}) on line {ln + 1} of {p.relative_to(REPO_ROOT)}"
                                )
                    rng = params.get("range")
                    if isinstance(rng, dict):
                        s_ln = int((rng.get("start") or {}).get("line", -1))
                        e_ln = int((rng.get("end") or {}).get("line", -1))
                        if not (0 <= s_ln < e_ln <= len(lines)):
                            errors.append(
                                f"{name} probe[{idx}] range {s_ln}..{e_ln} out of range (0..{len(lines)}) in {p.relative_to(REPO_ROOT)}"
                            )
    return checked


def verify_run_bench(errors: list[str]) -> str:
    for rel in run_bench.RSYM_PROBE_FILES:
        p = REPO_ROOT / rel
        if not p.is_file():
            errors.append(f"run_bench.py required probe file missing: {rel}")
    cfg_lib = REPO_ROOT / "crates/rsym-cfg/src/lib.rs"
    if cfg_lib.is_file() and "Self::default()" not in cfg_lib.read_text(encoding="utf-8"):
        errors.append("run_bench.py didSave needle 'Self::default()' missing in crates/rsym-cfg/src/lib.rs")

    eng_mod = REPO_ROOT / "crates/rsym-resolve/src/engine/mod.rs"
    eng_nav = REPO_ROOT / "crates/rsym-resolve/src/engine/nav.rs"
    if eng_mod.is_file():
        eng_mod_txt = eng_mod.read_text(encoding="utf-8")
        for needle in ("pub struct NavEngine", "pub fn open(world_path"):
            if needle not in eng_mod_txt:
                errors.append(f"run_bench.py expected target needle {needle!r} missing in crates/rsym-resolve/src/engine/mod.rs")
    if eng_nav.is_file():
        if "pub fn goto_def(" not in eng_nav.read_text(encoding="utf-8"):
            errors.append("run_bench.py expected target needle 'pub fn goto_def(' missing in crates/rsym-resolve/src/engine/nav.rs")

    probes = run_bench.build_rsym_probes()
    if len(probes) < 20:
        errors.append(f"run_bench.py build_rsym_probes() returned unexpectedly few probes: {len(probes)}")
    uri_checks = _check_probe_uris("run_bench.py", probes, errors)
    return f"run_bench.py: {len(probes)} probes, {uri_checks} file/position checks"


def verify_parity_vs_ra(errors: list[str]) -> str:
    probes = parity_vs_ra.build_rsym_real_probes()
    if len(probes) < 18:
        errors.append(f"parity_vs_ra.py build_rsym_real_probes() returned unexpectedly few probes: {len(probes)}")
    uri_checks = _check_probe_uris("parity_vs_ra.py", probes, errors)
    return f"parity_vs_ra.py: {len(probes)} probes, {uri_checks} file/position checks"


def verify_regression_guard(errors: list[str]) -> str:
    expected_reading = len(regression_guard.READING_PROBE_SPECS)
    if expected_reading != 10:
        errors.append(f"regression_guard.py expected 10 reading probe specs, found {expected_reading}")
    probes = regression_guard.build_reading_probes(REPO_ROOT)
    if len(probes) != expected_reading:
        errors.append(
            f"regression_guard.py resolved {len(probes)}/{expected_reading} reading probes"
        )
    for p, ln, ch, tok in probes:
        lines = p.read_text(encoding="utf-8").splitlines()
        if not (0 <= ln < len(lines)):
            errors.append(f"regression_guard.py reading probe line {ln} out of range in {p.relative_to(REPO_ROOT)}")
            continue
        if tok not in lines[ln]:
            errors.append(f"regression_guard.py token {tok!r} missing on line {ln + 1} of {p.relative_to(REPO_ROOT)}")

    expected_multi = len(regression_guard.MULTI_EDIT_REL_FILES)
    if expected_multi != 5:
        errors.append(f"regression_guard.py expected 5 multi-file edit targets, found {expected_multi}")
    present_multi = 0
    for rel in regression_guard.MULTI_EDIT_REL_FILES:
        if (REPO_ROOT / rel).is_file():
            present_multi += 1
        else:
            errors.append(f"regression_guard.py multi-file edit target missing: {rel}")

    main_rs = REPO_ROOT / "crates/rsym/src/main.rs"
    if main_rs.is_file():
        main_lines = len(main_rs.read_text(encoding="utf-8").splitlines())
        if main_lines < 528:
            errors.append(f"regression_guard.py inlayHint window 408..528 exceeds crates/rsym/src/main.rs ({main_lines} lines)")
    return f"regression_guard.py: {len(probes)}/{expected_reading} reading probes, {present_multi}/{expected_multi} multi-file edit targets"


def verify_corpora_manifest(errors: list[str]) -> str:
    manifest_path = BENCH_DIR / "corpora.toml"
    if not manifest_path.is_file():
        errors.append("bench/corpora.toml is missing")
        return "corpora.toml: MISSING"
    raw = manifest_path.read_text(encoding="utf-8")
    if re.search(r"/(?:Users|Volumes|home)/", raw):
        errors.append("bench/corpora.toml contains a forbidden local machine absolute path")
    try:
        import tomllib

        data = tomllib.loads(raw)
    except Exception as exc:
        errors.append(f"bench/corpora.toml failed to parse: {exc}")
        return "corpora.toml: PARSE ERROR"
    corpora = data.get("corpora") or {}
    for group in ("dev", "extended", "appstack", "all_features"):
        if group not in corpora:
            errors.append(f"bench/corpora.toml missing required corpus group: {group}")
    total_repos = sum(len((corpora.get(g) or {}).get("repos") or []) for g in corpora)
    return f"corpora.toml: {len(corpora)} groups, {total_repos} pinned repo entries"


def main() -> int:
    errors: list[str] = []
    summaries: list[str] = []

    for label, fn in (
        ("run_bench", verify_run_bench),
        ("parity_vs_ra", verify_parity_vs_ra),
        ("regression_guard", verify_regression_guard),
        ("corpora_manifest", verify_corpora_manifest),
    ):
        try:
            summaries.append(fn(errors))
        except Exception as exc:
            errors.append(f"{label} raised {type(exc).__name__}: {exc}")

    for s in summaries:
        print(f"  [OK] {s}")

    if errors:
        print("\nPROBE VERIFICATION FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print("\nAll workspace benchmark probes and corpora manifest checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
