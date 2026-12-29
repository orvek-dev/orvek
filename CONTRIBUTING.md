# Contributing to rsym

Contributions are welcome! Before opening a pull request, please read rsym's architectural invariants carefully so we keep the codebase small, fast, and low-memory.

## Architectural Guardrails

rsym exists because of disciplined subtraction. Pull requests must preserve these invariants:

1. **No forbidden dependencies**: Never introduce `salsa`, `rowan`, `chalk`, or `roaring` (enforced by CI).
2. **No resident ASTs or incremental query graphs**: Keep long-lived daemon state bounded to `mmap` snapshots, a minimal lazy `OpenDocument` text buffer map, and small metadata tables. Run type inference, trait solving, and Stage 2 reference verification ephemerally and drop allocations immediately.
3. **Preserve Workspace Trust defaults**: Execution-dependent features (`cargo check` diagnostics, proc-macro dylib loading) must stay opt-in for trusted workspaces, and AI agent read queries (`--fresh=auto`) must remain strictly offline and pure-parse.
4. **Atomic immutable `.ridx` writes**: Never mutate an existing `.ridx` file in place; always write to a temp file and atomically publish (`rename(2)` on Unix; immutable sibling snapshot + pointer flip on Windows) under `CasFileLock`.
5. **Measure memory & latency regressions**: Pull requests touching `crates/**` or `Cargo.*` automatically run the alternating A/B **PR Benchmark Guard** (`.github/workflows/pr-bench.yml`), which checks semantic correctness gates alongside latency and RSS deltas against `main`. Locally, run `python3 bench/regression_guard.py --baseline-dir <base> --candidate-dir target/release --rounds 3 --include-idle --fail-on-regression` or `bench/run_bench.py`.

## Automated PR Checks & Review

- **CI (`.github/workflows/ci.yml`)**: formatting, forbidden-dependency check, `clippy -D warnings`, full workspace tests, `rustdoc -D warnings`, MSRV verification, and install smoke tests on Linux `x86_64`, macOS `arm64`, and Windows `x86_64`.
- **PR Benchmark Guard (`.github/workflows/pr-bench.yml`)**: runs three parallel jobs on `ubuntu-latest` — (1) builds both the base branch and PR head and executes 3 alternating A/B rounds of `bench/regression_guard.py` across `rsym` and pinned `BurntSushi/ripgrep 14.1.1`, (2) runs a 50-probe, 16-capability differential parity suite (`bench/ripgrep_ra_parity.py`) comparing `rsym-lsp` directly against `rust-analyzer 1.100.1` on `ripgrep 14.1.1`, and (3) runs the `rust-analyzer` `$0` conformance ratchet (`bench/ra_conformance.py --from-catalog --ratchet`) — failing on any semantic/parity/conformance regression or repeated latency/RSS degradation.
- **Automated AI Review (`.coderabbit.yaml`)**: CodeRabbit reviews incoming PRs against rsym's crate-specific architectural guardrails.

## Development Setup

rsym requires Rust 1.96 or newer (CI verifies MSRV `1.96.0` and pins Rust `1.100.1` for deterministic `clippy -D warnings` checks; the `rust-src` component is required for stdlib navigation tests):

```bash
rustup component add rust-src
```

## Pre-PR Verification Checklist

Run the full local verification suite (matching `.github/workflows/ci.yml`):

```bash
# 1. Formatting
cargo fmt --all -- --check

# 2. Clippy (all targets, warnings denied)
cargo clippy --workspace --all-targets --locked -- -D warnings

# 3. Full test suite
cargo test --workspace --locked

# 4. Rustdoc (warnings denied)
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked

# 5. Forbidden-dependency check (must produce 0 lines)
cargo tree --workspace --locked | grep -iE 'salsa|rowan|chalk|roaring' || true

# 6. Install smoke test
cargo install --path crates/rsym --locked --root /tmp/rsym-smoke
/tmp/rsym-smoke/bin/rsym --version
/tmp/rsym-smoke/bin/rsym-lsp --help
rm -rf /tmp/rsym-smoke

# 7. Benchmark harness probe & corpora manifest integrity check
python3 bench/verify_probes.py
```

See [`bench/README.md`](bench/README.md) and [`bench/verify_probes.py`](bench/verify_probes.py) for benchmark environment variables and reproduction details.

## Code of Conduct & Licensing

Participation in this repository is governed by the [Code of Conduct](CODE_OF_CONDUCT.md).

By submitting a contribution to rsym, you agree that your contribution will be dual-licensed under the [MIT License](LICENSE-MIT) and the [Apache License, Version 2.0](LICENSE-APACHE), without any additional terms or conditions.
