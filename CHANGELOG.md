# Changelog

All notable changes to rsym are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Fixed
- Match the full normalized package name (with `>= 8`-char hex hash validation) when locating generated files in Cargo's `build/<pkg>-<hash>/out` layout, and bump `SEMANTIC_VERSION` to `14` so stale indexes rebuild cleanly instead of importing sibling packages' `OUT_DIR` files (e.g. `demo` picking up `demo-support`).

### Added
- **Immutable Memory-Mapped Index Storage (`rsym-store`, Format v4 / Semantics v14)**:
  - Zero-copy `#[repr(C)]` `bytemuck::Pod` per-crate CAS shards (`*.ridx`) and merged routing super-index (`.rsym/world.ridx`) with trailing BLAKE3 checksums (`verify_checksum()`), structural validation on `open()` / `parse()`, and automatic `.rsym/.gitignore` + `CACHEDIR.TAG` generation.
  - Separated `SEMANTIC_VERSION` (`14`) from `FORMAT_VERSION` (`4`) across CAS hashes, world stamps, and incremental plans so semantic upgrades automatically invalidate stale caches without changing binary layout.
  - Private per-workspace shards (`<ws>/.rsym/shards/`) isolated from the shared per-user external/sysroot CAS (`$XDG_CACHE_HOME/rsym/shards/`, `~/.cache/rsym/shards/`, or `%LOCALAPPDATA%\rsym\shards` on Windows), with cross-platform `CasFileLock` (`File::lock()`), Windows immutable-snapshot pointer publishing for lock-free concurrent readers, and OS memory telemetry/trimming (`madvise(MADV_DONTNEED)` on Unix, `K32GetProcessMemoryInfo` / `K32EmptyWorkingSet` on Windows) + `mimalloc v2` purging.
- **Streaming Indexer & Incremental Publisher (`rsym-parser`, `rsym-cfg`, `rsym-mbe`, `rsym-index`)**:
  - Single-pass `SkeletonOnly` body-skipping Rust parser (`rsym-parser`, adapted from `rust-analyzer`), `#[cfg]` expression evaluator (`rsym-cfg`), and declarative macro/include expander (`rsym-mbe`: `macro_rules!`, `cfg_if!`, `cfg_select!`, `thread_local!`, `task_local!`, `decl_derive!`, pure-static `#[pin_project]` synthesis, `include!(OUT_DIR)`, and opt-in `rust-analyzer-proc-macro-srv` IPC client with disk skeleton cache).
  - Cargo workspace, `examples/` & `benches/`, `.rsym.toml` `[cargo]` configuration, `--target` / `--features` / `--features auto` / `--all-features` / `--no-default-features`, non-Cargo `rust-project.json`, and sysroot (`rust-src`) discovery.
  - Incremental-by-default `rsym index` using compact binary `.rsym/plan.bin` (bound to a companion `.rsym/plan.json` fallback) with single-writer `<ws>/.rsym/index.lock` serialization, lock-free readers, and `--force` clean rebuilds.
- **Ephemeral Rust 2024 Semantic & Trait Engine (`rsym-ty`, `rsym-resolve`)**:
  - Per-query `bumpalo` arena (`ArenaInterner`) bridging directly to `ra-ap-rustc_next_trait_solver` with zero Salsa/Rowan/Chalk/Roaring dependencies.
  - Module tree, cross-crate import/re-export/glob/prelude resolution, lazy `DirtyOverlay` for unsaved buffers with deletion shadowing and huge-file item slicing, two-stage Find References with arity and receiver verification, call hierarchy, two-phase completion (including postfix templates, record variant snippets, and lazy auto-import via `completionItem/resolve`), signature help, viewport-scoped inlay hints (`inlayHint/resolve`), folding/selection ranges, skeleton-based runnable lenses, fail-closed cross-file workspace rename, structural code actions (auto-import, fill missing struct fields, implement missing/default trait members, fill missing match arms), and `rsym stats` introspection.
- **Low-Memory LSP 3.17 Server (`rsym-lsp`)**:
  - Isolated out-of-process indexing (`--internal-index`), single bounded query worker with `$/cancelRequest`, 2-thread purging stdio transport, idle page reclaim + `mimalloc` purge, external `world.ridx` auto-reload, real-time pure-parser syntax diagnostics merged with opt-in lock-isolated `cargo check` / `cargo clippy` diagnostics and `MachineApplicable` quick fixes, and `experimental/*` editor extensions (`hoverRange`, `matchingBrace`, `parentModule`, `childModules`, `openCargoToml`, `externalDocs`, `runnables`).
- **Offline Coding-Agent CLI & Multi-Call Packaging (`rsym`, `SKILL.md`)**:
  - Single multi-call `rsym` binary (with `argv[0]` `rsym-lsp` dispatch and a thin `rsym-lsp` launcher) supporting human and compact single-line `--format agent` JSON output with `--max-bytes` budgeting, structured JSON errors, and honesty metadata (`fresh`, `confidence`, `truncated`, `incomplete`).
  - Eight command families (`symbols`, `def` / `hover` alias, `refs`, `impls`, `calls in|out`, `outline`, `impact`, `batch`) with four addressing modes (`@<snap8>.<c>.<d>`, `<file>:<line>:<col>`, qualified path, bare exact name) and isolated offline `--fresh=auto` refresh.
- **Workspace Trust Model (`SECURITY.md`)**:
  - Initial `rsym index` invokes `cargo metadata` (trying `--offline` first, with online fallback unless `CARGO_NET_OFFLINE=true` is set) and `rustc --print cfg`, while background `cargo check` / `cargo clippy` (which run `build.rs`) and compiled procedural macro dylib loading stay disabled by default unless explicitly opted in (`--trust-workspace`, `--diagnostics`, `--proc-macros`, environment variables, or LSP `initializationOptions`). CLI `--no-diagnostics` and `--no-proc-macros` act as hard overrides, and `--format agent` queries remain strictly offline.
- **Cross-Platform CI, Packaging & Evaluation Suite (`bench/`)**:
  - Linux `x86_64`, macOS `arm64`, and Windows `x86_64` CI + MSRV (`1.96.0`) checks, release packaging workflows and installer scripts (`scripts/install.sh`, `scripts/install.ps1` for upcoming `v0.1.0+` releases), and automated PR regression, `rust-analyzer` parity, and `$0` conformance ratchet workflows alongside the multi-repository evaluation suite in `bench/`.
