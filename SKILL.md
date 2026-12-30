---
name: rsym-rust-nav
description: Low-memory, fast Rust semantic navigation CLI (`rsym`) for AI coding agents. Use for Go-to-Def, Find References, Trait Impls, Callers/Callees, Change-Impact & Test Discovery, Batch Queries, and File Outlines on Rust workspaces.
---

# Using `rsym` for Rust Semantic Navigation

Prefer `rsym --format agent` over `rg` whenever you need **semantic** Rust structure (resolving types, methods, trait impls, re-exports, callers, or change impact). Every query is stateless, enforces offline-only pure parsing (`cargo metadata --offline` + `RUSTUP_AUTO_INSTALL=0`, never runs `build.rs`, and never loads proc-macro dylibs), and returns compact single-line JSON (`<= 4 KiB` by default, capped by `--max-bytes` for any budget `>= 24` or `0` for unlimited).

## Commands (8 Families)

1. `rsym --format agent symbols <prefix>` — find candidate definitions and copy their snapshot-bound handle `@<snap8>.<crate_id>.<def_id>`.
2. `rsym --format agent def <target> [--docs]` (alias: `hover <target>`, equivalent to `def --docs`) — definition location, signature, container (when not in `sig`), and optional on-demand doc comments.
3. `rsym --format agent refs <target> [--kind call|type|import|read|write]` — workspace references grouped by relative file path (`[line, col, kind]` or `[line, col, kind, enclosing_fn]`).
4. `rsym --format agent impls <target> [--for-trait|--for-type] [--blanket] [--all-crates]` — compact trait/inherent implementations (workspace-scoped by default in `--format agent`, reporting `ext_omitted` when external impls exist; blanket impls omitted unless `--blanket`).
5. `rsym --format agent calls in|out <target>` — strict 1-hop callers (`in`) or callees (`out`).
6. `rsym --format agent outline <file.rs|crate> [--pub-only]` — zero-body structural outline.
7. `rsym --format agent impact <target> [--depth <N, default 2>] [--limit <N>] [--max-ms <MS>] [--max-candidates <N>]` — semantic change-impact radius: direct & transitive incoming callers (`1..=N` hops), workspace referencing files (`refs_files`), and impacted `#[test]`/`#[bench]` functions (`impacted_tests`).
   - Diff / changed-files mode: `rsym --format agent impact --diff <rev>` or `rsym --format agent impact --changed-files <paths...>` extracts modified Rust symbols and reports `modified_symbols`, `affected_public_apis`, `direct_callers`, `transitive_callers`, `impacted_tests`, `cross_crate_blast_radius`, and honest `incomplete` reasons.
   - Compute budget (`--max-ms`, `--max-candidates`) is separated from output trimming (`--max-bytes`), stopping early with an explicit `truncation_reason` (`compute_budget_time_exceeded`, `compute_budget_candidates_exceeded`, `limit_reached`, `output_max_bytes`).
8. `rsym batch [--max-bytes <N>]` — open `.rsym/f1-s1/world.ridx` once and stream multi-query requests from stdin (one JSON object like `{"id":"q1","cmd":"impact","target":"foo","depth":2}` or CLI-style line like `def foo --docs` per line), emitting one valid single-line agent JSON response per line. If mid-stream shard repair opens a new snapshot generation, that response explicitly emits `"snapshot_changed": true` and `"prev_snapshot"` so you never mix handles across generations.

### Diagnostics, Index & Cache Maintenance

- `rsym --version --verbose` (or `-V -v`) — print build target, git commit, and all index format/semantic/plan/stamp/proc-macro versions (`FORMAT_VERSION=1`, `SEMANTIC_VERSION=1`, `compat dir: f1-s1`).
- `rsym doctor [--json]` — run local diagnostics for Rust toolchain & `rust-src`, workspace manifest, active Cargo features / `.rsym.toml` / `config-state.json`, index compatibility, missing `OUT_DIR` generated sources, cache budget (`ws_cache_warn_mb`), and editor/LSP setup.
- `rsym bugreport --redact [--json] [--output <path>]` — generate a local, zero-telemetry, path/username-redacted diagnostic bundle for GitHub issues.
- `rsym index status [--json]` — inspect active index version, compatibility status/reason, last build timestamp, and workspace/global cache sizes + over-budget warnings.
- `rsym cache info [--json]` / `rsym cache gc [--dry-run] [--global] [--max-mb <N>] [--older-than <DAYS>]` — inspect and safely reclaim unreferenced workspace shards, unheld locks, and inactive version directories (see `docs/upgrading.md`).

## Addressing, Coordinates & Honesty Rules

- `<target>` accepts 4 forms:
  1. `@<snap8>.<crate_id>.<def_id>` (preferred after `symbols`)
  2. `<path>:<line>:<col>` (**1-based line, 1-based UTF-8 byte column**; note LSP uses 0-based UTF-16)
  3. Qualified path (`crate::Mod::Type::method`)
  4. Exact bare name (returns `resolution: "ambiguous"` + candidate handles on collision; exit code `3`)
- Always inspect `confidence` (when present, e.g. on `refs`, `calls in|out`, `impls`, `impact`, and ambiguous/fallback lookups), `fresh`, `truncated`, and `incomplete` before deleting or refactoring a symbol. Fallback-only or ambiguous positions exit with code `3` and may return candidate handles; positional `def` can return `unresolved` without candidates. If `fresh == false`, `truncated == true`, or `incomplete` is non-empty, verify edge cases with `rg`.
- Keep using `rg` for string literals, comments, and macro text, and `cargo check` / `cargo test` to verify compilation after edits.
- Exit codes (all errors under `--format agent` emit valid single-line JSON):
  - `0` ok
  - `2` invalid CLI usage / arguments
  - `3` ambiguous or unresolved target
  - `4` stale/incompatible/unverifiable/missing-shard snapshot or stale handle (`--fresh=auto` refreshes/repairs offline automatically)
  - `5` non-blocking lock contention (`WouldBlock`; ordinary index lock contention waits)
  - `6` runtime / IO error
