# rsym Benchmark & Parity Suite

Reproducible performance, memory, and 3-way differential correctness harness (`rsym-lsp` vs `rust-analyzer` vs `rust-glancer`).

## 1. Run Performance & Memory Benchmark

```bash
# Build release binaries and capture a labeled snapshot on `rsym`
python3 bench/run_bench.py --label baseline --build --skip-ra

# Include a local `rust-analyzer` checkout + 32s idle memory reclaim verification
python3 bench/run_bench.py --label baseline --build --idle-check --ra-root /path/to/rust-analyzer

# Compare any two snapshots side by side
python3 bench/compare.py bench/results/baseline_a.json bench/results/baseline_b.json

# Run alternating A/B performance, memory, and semantic regression guard
# (covers cold indexing, reading P95, inlay hints + RSS delta, unsaved edits + parent-mod cfg,
#  Agent nested-fn queries, multi-client feature isolation, 34s idle reclaim, deep re-export
#  telemetry, built-in completion visibility/bounds/cfg_attr/typing/repeat checks, and optional
#  public-project ripgrep replay via `--ripgrep-root`)
python3 bench/regression_guard.py \
  --baseline-dir /path/to/baseline/target/release \
  --candidate-dir target/release \
  --ripgrep-root /path/to/ripgrep \
  --rounds 3 --include-idle --fail-on-regression
```

> **Environment variables, corpus manifest & probe verification:**
> - `RSYM_CORPORA_DIR` — directory containing external evaluation checkouts and cached `.scip` indexes (default: `../rsym-corpora`; pinned repository URLs, commits, feature modes, and sampling seeds are declared in [`corpora.toml`](corpora.toml)).
> - `RSYM_RA_ROOT` (also accepted as `RSYM_BENCH_RA_ROOT` in `bench/run_bench.py`, `bench/ra_conformance.py`, and `bench/scip_parity.py`) — path to a local `rust-analyzer` checkout instead of passing `--ra-root` (default: `../rust-analyzer`).
> - `RSYM_RA_BIN` — path to the `rust-analyzer` binary (falls back to `rustup which rust-analyzer` / `PATH`).
> - Run `python3 bench/verify_probes.py` ([`verify_probes.py`](verify_probes.py)) before running benchmarks or after refactoring workspace source files to verify that all hardcoded probe paths, needles, and `corpora.toml` entries match the current repository.
>
> On pull requests touching `crates/**`, `Cargo.*`, or benchmark scripts, `.github/workflows/pr-bench.yml` runs three parallel jobs on `ubuntu-latest`:
> 1. **Alternating A/B Perf, RSS & Semantic Guard**: builds both the base commit and PR head and runs `bench/regression_guard.py --ripgrep-root ripgrep --rounds 3 --include-idle --fail-on-regression` against `rsym` and pinned `BurntSushi/ripgrep 14.1.1`.
> 2. **Real-World Parity vs `rust-analyzer` (`ripgrep 14.1.1`)**: runs `bench/ripgrep_ra_parity.py --fail-on-regression` across 50 probes covering all 16 LSP capability families (`definition`, `declaration`, `typeDefinition`, `implementation`, `hover`, `references`, `documentSymbol`, `documentHighlight`, `workspace/symbol`, `inlayHint`, `signatureHelp`, `completion`/`resolve`, `prepareRename`/`rename`, `foldingRange`, `selectionRange`, `callHierarchy`, plus live unsaved `didChange` edits).
> 3. **`rust-analyzer` `$0` Conformance Ratchet**: runs `bench/ra_conformance.py --from-catalog --ratchet` against the committed conformance catalog in `bench/conformance/catalog.json` to prevent conformance regressions.

## 2. Run Differential Parity Harnesses (`rsym-lsp` vs `rust-analyzer`)

```bash
# Full-scenario ripgrep 14.1.1 parity across all 16 LSP capability families
python3 bench/ripgrep_ra_parity.py \
  --ripgrep-root /path/to/ripgrep-14.1.1 \
  --bin-dir target/release \
  --fail-on-regression

# Compare `rsym-lsp` against `rust-analyzer` on synthetic Rust 2024 + rsym workspace
# (passing `--glancer-bin` to include `rust-glancer` is optional)
python3 bench/parity_vs_ra.py --label local_run --skip-glancer
```

## 3. Committed Baseline Snapshots

> Note: In the LSP parity runs, `rsym-lsp` runs with diagnostics and proc-macros disabled while `rust-analyzer 1.100.1` runs with build scripts and proc-macros enabled. Current multi-repository baselines are maintained in [`docs/SCORECARD.md`](../docs/SCORECARD.md).

- [`bench/results/baseline_macos_arm64.json`](results/baseline_macos_arm64.json) — macOS `arm64` indexing (`2,036 / 2 ms` on `rsym`, `3,124 / 6 ms` on `rust-analyzer`), LSP soak (`21/21` & `36/36`), AI agent CLI, `didSave` (`7.7 / 9.1 ms`), and 32s idle reclaim (`27.81 MiB` RSS / `3.73 MiB` phys) (generated via `bench/run_bench.py`)
- [`bench/results/parity_macos_arm64.json`](results/parity_macos_arm64.json) — macOS `arm64` differential parity (`rsym-lsp` `25.55 MiB` RSS / `5.08 MiB` phys / `1.323 ms` P50 / `19.335 ms` P95 vs `rust-analyzer 1.100.1` `1,030.48 MiB` RSS / `800.60 MiB` phys / `6.275 ms` P50 / `436.973 ms` P95; `16` exact / `3` partial + `1/1` diagnostics) (generated via `bench/parity_vs_ra.py`)
- [`bench/results/zed-references.csv`](results/zed-references.csv) — 5-run alternating Zed interactive Find All References timings & RSS on `SourceRoot` (`61 ms` / `52 ms` / `12.0 MiB` vs `2,766 ms` / `110 ms` / `2,032.4 MiB`)

## What It Measures

1. **Codebase Metrics**: total LOC, per-crate LOC, largest `.rs` file LOC, release binary sizes.
2. **Indexing Throughput & Peak Memory**: cold (0 CAS hits) and warm (100% external+std CAS hits) wall time, `peak_phys`, `ru_maxrss`, and `.ridx` disk sizes.
3. **Live `rsym-lsp` Daemon Soak**: warm `initialize`, all LSP methods (`definition`, `declaration`, `typeDefinition`, `implementation`, `hover`, `references`, `documentSymbol`, `documentHighlight`, `workspace/symbol`, viewport `inlayHint`, `callHierarchy` prepare/incoming/outgoing, live unsaved `didChange`), per-method P50/P95/Max latency, correctness assertions, and both `ps RSS` + private dirty physical footprint (`vmmap` `Physical footprint` on macOS, `smaps_rollup` `Private_Dirty` on Linux) active and post-idle.
4. **AI Agent CLI & Concurrency**: stateless `--format agent` query timings/payload bytes, `< 40 ms` incremental `didSave` (body-only & signature edits), and 5-way concurrent `--fresh=auto` lock contention + live LSP external reload.

## Find All References in Zed

The Zed interactive measurement compares two searches for `SourceRoot` (raw per-run data in [results/zed-references.csv](results/zed-references.csv); the screen recording will be hosted as a release asset once `v0.1.0` is published). We chose this symbol because the delay on the first search is visible and we could verify each result. All 20 searches returned **the same 35 references in 10 files**.

| Median of five runs | rsym 0.1.0 | rust-analyzer 1.100.1 | Reduction with rsym |
| --- | ---: | ---: | ---: |
| First search, time to results | 61 ms | 2,766 ms | 97.8% |
| Repeat search, time to results | 52 ms | 110 ms | 52.3% |
| Server RSS after repeat search | 12.0 MiB | 2,032.4 MiB | 99.4% |

[Measurements for each run (CSV)](results/zed-references.csv) include the request-to-response times as well as the time to visible results. Each percentage uses the unrounded medians and rust-analyzer as the baseline.

### Setup and measurement

1. Open `crates/base-db/src/input.rs` in Zed and place the cursor on `SourceRoot` at line 93, column 14. The recording used a modified rust-analyzer source snapshot (`1d49649b8859`, based on `5964147a2155`).
2. Run one server at a time. rsym opened an index built with `rsym index` and ran with `rsym lsp --no-diagnostics --no-proc-macros`. For rust-analyzer, `checkOnSave`, `cargo.buildScripts.enable`, and `procMacro.enable` were all set to `false`.
3. After indexing finishes, run **Find All References** (bound to <kbd>F8</kbd> for the recording). Close the results tab and repeat at the same position without restarting the server. Restart between runs and alternate which server goes first.

**Timing** starts when Zed sends `textDocument/references` and stops on the first recorded frame showing the results tab. Capture was limited to 60 fps. The screen recording (to be hosted as a `v0.1.0` release asset) pairs two recordings from run 5, aligned at each request, playing both searches at real speed with idle time trimmed between them and showing five-run medians on the final frame. Startup and indexing are excluded.

**Memory** is the resident set size (RSS) of the main language server process, sampled roughly every 29 ms. For each run, we took the median over one second before the first request and from 0.5 to 1.5 seconds after each result appeared. This excludes Zed, child processes, and on-disk index size.

Zed requested the **declaration** too. Both servers returned 36 locations. Their selections for the declaration on line 93 differed, but the remaining 35 file paths and ranges matched exactly.
