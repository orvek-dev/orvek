## Summary

<!-- Briefly describe what changed and why. -->

Fixes #<!-- issue number if applicable -->

## Architectural Guardrails

Please confirm this PR preserves rsym's invariants (see `CONTRIBUTING.md`):

- [ ] No forbidden dependencies introduced (`salsa`, `rowan`, `chalk`, `roaring`)
- [ ] No resident ASTs or incremental query graphs added (query-time state stays ephemeral and bounded)
- [ ] Workspace Trust defaults preserved (diagnostics and proc-macros stay opt-in; `--format agent --fresh=auto` stays offline and pure-parse)
- [ ] `.ridx` writes remain immutable and atomic (temp file + `rename(2)` under `CasFileLock`)

## Verification

- [ ] `cargo fmt --all -- --check`
- [ ] `cargo clippy --workspace --all-targets --locked -- -D warnings`
- [ ] `cargo test --workspace --locked`
- [ ] `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked`
- [ ] Benchmark / regression check reviewed (automated via **PR Benchmark Guard** or local `python3 bench/regression_guard.py`)
