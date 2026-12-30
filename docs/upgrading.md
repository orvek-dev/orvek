# Upgrading, Versioning & Cache Lifecycle

rsym isolates on-disk index formats by version so upgrading, rolling back, or running different `rsym` CLI and `rsym-lsp` versions on the same workspace never corrupts or overwrites another version's cache.

---

## 1. Version-Isolated Workspace Layout (`.rsym/f<F>-s<S>/`)

Every workspace index lives under a version-qualified subdirectory derived from `FORMAT_VERSION` and `SEMANTIC_VERSION`:

```text
<workspace>/
  .rsym/
    .gitignore              # Auto-generated (`*`)
    CACHEDIR.TAG            # Auto-generated backup exclusion tag
    config-state.json       # Cross-version declarative Cargo/std intent (never proc-macros/diagnostics)
    f1-s1/                  # Active version directory for FORMAT_VERSION=1, SEMANTIC_VERSION=1
      world.ridx            # Merged routing super-index (WorldHeader + FST + impls + ident postings)
      world.ridx.stamp      # Freshness stamp (RSYM_STAMP_V1: sources, dirs, generated/OUT_DIR, toolchain)
      plan.bin              # Compact binary incremental plan sidecar (discardable)
      plan.json             # JSON incremental plan fallback
      index.lock            # Single-writer advisory lock (readers remain 100% lock-free)
      shards/
        <blake3>.ridx       # Private per-workspace crate shards
        .locks/             # Per-hash advisory build locks
```

Shared external dependency and sysroot shards live separately in `$RSYM_CACHE_DIR` (or `$XDG_CACHE_HOME/rsym/shards/`, `~/.cache/rsym/shards/`, `%LOCALAPPDATA%\rsym\shards` on Windows), and content-addressed proc-macro expansions live in `pm-cache/` (`PM_CACHE_VERSION=1`).

Legacy `.orvek/` directories or custom `--world <path>` targets are strictly isolated and never modified by default discovery or `rsym cache gc`.

---

## 2. Inspecting Versions & Index Health

### `rsym --version --verbose` (or `-V -v`)

Plain `rsym --version` stays single-line (`rsym 0.1.0`) for scripts and CI checks. Add `--verbose` / `-v` to inspect build and storage version constants:

```sh
rsym --version --verbose
```

```text
rsym version: 0.1.0
git commit: <short-sha>
build target: <target-triple>
FORMAT_VERSION: 1
SEMANTIC_VERSION: 1
PLAN_VERSION: 1
PLAN_BIN_VERSION: 2
STAMP_VERSION: 1
PM_CACHE_VERSION: 1
compat dir: f1-s1
```

### `rsym doctor [--json]` and `rsym bugreport --redact`

Run comprehensive local diagnostics composing `--version --verbose`, `index status`, `cache info`, Rust toolchain & `rust-src` probes, `.rsym.toml` / `config-state.json` effective Cargo features, missing `OUT_DIR` / `include!()` generated-source detection, cache budget checks (`ws_cache_warn_mb`), and editor/LSP PATH checks:

```sh
rsym doctor
rsym doctor --json
```

Generate a local, zero-telemetry, path- and username-redacted Markdown or JSON bundle for GitHub issue reports:

```sh
rsym bugreport --redact
rsym bugreport --redact --json --output rsym-bugreport.json
```

### `rsym index status [--json]`

Inspect active format/semantic versions, unified compatibility status and reason code, last build timestamp, crate/file counts, and referenced vs. reclaimable shard sizes (plus over-budget warnings when workspace or global cache exceeds configured thresholds):

```sh
rsym index status
rsym index status --json
```

### `rsym cache info` and `rsym cache gc`

Inspect workspace-local, inactive version directories, legacy root artifacts, global CAS, and proc-macro disk caches, including `ws_total_bytes`, `ws_reclaimable_bytes`, and `cache_over_budget` telemetry (configurable via `[cache] ws_cache_warn_mb = 512` and `global_cache_warn_mb = 2048` in `.rsym.toml`):

```sh
rsym cache info
rsym cache info --json
```

Safely reclaim unreferenced workspace shards, unheld stale lock files, inactive `.rsym/f*-s*/` directories, and legacy pre-v1 artifacts:

```sh
# Preview what would be reclaimed without deleting anything
rsym cache gc --dry-run

# Reclaim stale workspace shards, unheld locks, and inactive version dirs
# (preserves active snapshot shards, held locks, config-state.json, and shared global CAS)
rsym cache gc

# Also prune unprotected global CAS shards & pm-cache entries
rsym cache gc --global
rsym cache gc --max-mb 512 --older-than 30
```

Safety invariants enforced by `rsym cache gc`:

- Never deletes any shard referenced by the active `world.ridx` snapshot.
- Never deletes files/directories newer than `--min-age-secs` (default `600` seconds) to protect concurrent indexing.
- Never deletes held `.lock` files, `index.lock`, `.gitignore`, `CACHEDIR.TAG`, or `config-state.json`.
- Never prunes shared global CAS or `pm-cache` unless `--global`, `--max-mb`, or `--older-than` is passed.
- Never touches unrelated directories such as `.orvek/`.

---

## 3. Upgrades, Rollbacks & Multi-Version Coexistence

- **Upgrading**: When a newer `rsym` bumps `FORMAT_VERSION` or `SEMANTIC_VERSION`, it automatically creates a new sibling directory (e.g. `.rsym/f1-s2/`) instead of overwriting `.rsym/f1-s1/`. Your declarative Cargo target/feature selection and `--no-std` intent carry over automatically via `.rsym/config-state.json` (or live `.rsym.toml`).
- **Rolling back**: Re-running the previous `rsym` binary immediately reuses its untouched `.rsym/f1-s1/` directory with zero rebuilds.
- **Concurrent mixed CLI + LSP versions**: Different `rsym` / `rsym-lsp` versions operating on the same workspace write to distinct `.rsym/f<F>-s<S>/` directories and never collide.
- **Security boundary**: Execution-capable settings (`--proc-macros`, `--diagnostics`, `--trust-workspace`) are **never** persisted to `config-state.json` and are never elevated across upgrades.

Declarative config precedence:

1. Explicit CLI flags / LSP `initializationOptions`
2. Live `<workspace>/.rsym.toml` (takes effect automatically on the next `--fresh auto`, `rsym index`, or LSP reindex)
3. Saved `explicit_cli` intent in `<workspace>/.rsym/config-state.json`
4. Legacy sibling `plan.json` declarative subset (read-only migration)
5. Defaults (`CargoConfig::default()`, `include_std = true`)

---

## 4. Compatibility & Recovery Matrix

Exit code `4` (`EXIT_STALE_SNAPSHOT`) is used consistently across `--fresh check` failures, snapshot handle mismatches, and unreadable binary format mismatches.

| Index State | `--fresh check` | `--fresh allow` | `--fresh auto` | `rsym lsp` |
| --- | --- | --- | --- | --- |
| **Fresh (`f1-s1`)** | Exit `0`, `fresh: true` | Exit `0`, `fresh: true` | Exit `0`, `fresh: true` (zero rebuild) | Instant warm start (`< 10 ms`) |
| **Source or `OUT_DIR` generated file changed** | Exit `4` (`source_changed` / `generated_file_changed`) | Exit `0`, `fresh: false` | Offline incremental refresh/rebuild -> `fresh: true` | Warm start (changed files masked) + background refresh |
| **Toolchain or Cargo config changed** | Exit `4` (`toolchain_changed` / `cargo_config_changed`) | Exit `0`, `fresh: false` | Offline rebuild -> `fresh: true` | Reject stale world + background rebuild |
| **Workspace copied to new path** | Exit `4` (`workspace_root_changed`) | Exit `0`, `fresh: false`, `incomplete: ["workspace_root_changed"]` | Rebuilds for new workspace root -> `fresh: true` | Reject wrong-root world + background rebuild |
| **Missing `Cargo.toml` / `rust-project.json`** | Exit `4` (`missing_manifest`; never `fresh: true`) | Exit `0`, `fresh: false`, `incomplete: ["missing_manifest"]` | Read-only snapshot (`fresh: false`); never rebuilds against unrelated CWD | Local-only navigation + warning |
| **Missing workspace or global CAS shard** | Exit `4` (`missing_shard`) | Exit `0` (available crates), `fresh: false`, `incomplete: ["missing_shard"]` | Repairs missing shard offline (and retries once on lazy mid-query miss) -> `fresh: true` | Reject incomplete startup / auto-repair on mid-session miss |
| **`SEMANTIC_VERSION` mismatch** | Exit `4` (`semantic_version_mismatch`) | Readable (`FORMAT_VERSION` matches): `fresh: false`, `incomplete: ["semantic_version_mismatch"]` | Offline rebuild -> `fresh: true` | Reject + background rebuild |
| **`FORMAT_VERSION` mismatch** | Exit `4` (`binary_format_mismatch`, suggests `rsym index`) | Exit `4` (`binary_format_mismatch`, suggests `rsym index`) | Offline rebuild (when workspace identity is verified) -> `fresh: true` | Reject + background rebuild |
| **Deleted `plan.bin` / `plan.json` / `.stamp`** | `plan.bin` falls back to `plan.json`; missing `.stamp` -> Exit `4` (`missing_stamp`) | Readable (`fresh: false` if `.stamp` missing) | Transparently recovers & recreates missing sidecar | Transparently recovers in background |
| **Stale `@<snap8>.<c>.<d>` handle** | Exit `4` (reports `expected_snapshot` vs `snapshot`) | Exit `4` | Exit `4` (re-query `rsym symbols` for fresh handles; in `rsym batch`, a mid-stream shard repair that opens a new snapshot generation emits `snapshot_changed: true` and `prev_snapshot`) | N/A |
