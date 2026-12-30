# Security Policy

## Workspace Trust Model

rsym treats every repository as **untrusted by default**.

- **Untrusted default (`rsym index`, `rsym lsp`, `rsym-lsp`, `rsym --format agent`)**:
  - Reads and parses Rust source files, `Cargo.toml` / `Cargo.lock`, declarative `macro_rules!`, and existing `OUT_DIR` source files purely as data.
  - Does **not** run `cargo check` / `cargo clippy` (which execute `build.rs` build scripts).
  - Does **not** load compiled procedural macro dynamic libraries (`target/**/lib*.so`, `.dylib`, `.dll`) into `rust-analyzer-proc-macro-srv`.
  - AI agent read queries (`rsym --format agent --fresh=auto`) unconditionally enforce `offline_only = true`, `allow_proc_macros = false` (including when reconstructing cached incremental plans), and `RUSTUP_AUTO_INSTALL=0` on `cargo`/`rustc` probes so neither Cargo nor rustup downloads dependencies or toolchains.
- **Trusted opt-in**:
  - Background diagnostics (`cargo check` / `cargo clippy` into `target/rsym-check`) require explicit opt-in via `--trust-workspace`, `--diagnostics`, `RSYM_TRUST_WORKSPACE=1`, `RSYM_DIAGNOSTICS=check|clippy`, or LSP `initializationOptions`.
  - Loading already-compiled proc-macro dylibs requires explicit opt-in via `--trust-workspace`, `--proc-macros`, `RSYM_TRUST_WORKSPACE=1`, `RSYM_PROC_MACROS=1`, or LSP `initializationOptions`.
  - CLI `--no-diagnostics` and `--no-proc-macros` are hard overrides that cannot be re-enabled by environment variables or editor `initializationOptions`.

## Storage & Binary Format Safety

- `.ridx` shard files and `.rsym/f<F>-s<S>/world.ridx` are validated on `open()` / `parse()` for magic, format version, semantic version, section bounds, pointer alignment, and element size divisibility (`world.ridx` additionally validates crate/file cross-table bounds and `SymbolFST` header/footer metadata via `fst::Map::new`), returning `io::ErrorKind::InvalidData` rather than panicking on truncated or malformed files. Full file integrity verification against the trailing 32-byte BLAKE3 checksum is available via `verify_checksum()`.
- **Config-state security boundary**: `<ws>/.rsym/config-state.json` persists only declarative Cargo target/feature selection and `include_std` intent across version upgrades; execution-capable settings (`allow_proc_macros`, `diagnostics`, workspace trust) are never persisted or inherited from cache files.
- **Threat boundary**: `mmap` assumes immutable local cache files owned by the current user (`~/.cache/rsym/shards/` or `%LOCALAPPDATA%\rsym\shards`, and `<ws>/.rsym/f<F>-s<S>/world.ridx`). Concurrent external truncation of an actively mapped `.ridx` file by another process violates `mmap` safety invariants (`SIGBUS` on Unix), so writers must always write to a temporary file and atomically publish (`rename(2)` on Unix; immutable sibling snapshot + validated same-directory pointer flip on Windows) under `CasFileLock`. Do not point rsym at untrusted, attacker-writable `.ridx` directories on shared filesystems.

## Reporting a Vulnerability

Please do **not** open public GitHub issues for security vulnerabilities (such as untrusted code execution bypasses, `.ridx` memory-safety issues, or path traversal bugs).

Instead, report vulnerabilities privately via GitHub Security Advisories (**Security -> Report a vulnerability**) on this repository. Include:
- Affected version / commit hash and platform (OS / architecture)
- Minimal reproduction steps or malformed input
- Expected vs actual security boundary behavior

We aim to acknowledge reports within 72 hours and coordinate a fix before public disclosure.
