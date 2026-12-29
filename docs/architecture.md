# rsym Architecture (v0.1 / Format v4, Semantics v13)

rsym is designed around three hard constraints:

1. **Zero resident AST / query graphs** — no `salsa`, no `rowan`, no `chalk`, no `roaring` (enforced in CI).
2. **Immutable, zero-copy `mmap` storage** — per-crate CAS shards (`*.ridx`) + merged routing super-index (`.rsym/world.ridx`), published atomically via temp file + `rename(2)` on Unix or immutable sibling snapshots + pointer flip on Windows.
3. **Ephemeral per-query computation** — type inference, trait solving, and Stage 2 reference verification run in short-lived arenas and drop all allocations immediately on completion.

---

## 1. Workspace Crate Map (9 Crates)

| Crate | Role | Key Dependencies |
| --- | --- | --- |
| `rsym-parser` | Adapted from `rust-analyzer`'s parser (`MIT OR Apache-2.0`, inlined `edition.rs`) with `ParseMode::SkeletonOnly` body-skipping mode | `drop_bomb`, `ra-ap-rustc_lexer`, `rustc-literal-escaper`, `winnow` |
| `rsym-cfg` | `#[cfg(...)]` expression parser and evaluator against `rustc --print cfg` + Cargo features | `rustc-hash` |
| `rsym-mbe` | Original rsym declarative `macro_rules!`, `cfg_if!`, `cfg_select!`, `thread_local!`/`task_local!`/`decl_derive!`, static `#[pin_project]` synthesis, `include!(OUT_DIR)` resolver, and opt-in `rust-analyzer-proc-macro-srv` IPC client with disk skeleton cache | `rsym-parser`, `blake3`, `serde_json` |
| `rsym-store` | Zero-copy `bytemuck` readers/validators for `.ridx` v4 shards & `world.ridx`, `CasFileLock`, `LineIndex`, OS memory telemetry, `mimalloc v2` purge | `bytemuck`, `memmap2`, `fst`, `blake3`, `libmimalloc-sys`, `rsym-cfg` |
| `rsym-index` | Cargo workspace, `rust-project.json`, and sysroot discovery (`discovery.rs`), streaming single-pass `SkeletonOnly` extractor (`extract.rs`), CAS shard writer (`shard.rs`), `world.ridx` merger (`world.rs`), stamps (`stamp.rs`), and discardable `.rsym/plan.bin` (with `.rsym/plan.json` fallback) incremental publisher (`incremental.rs`, `plan.rs`, `plan_bin.rs`) | `rsym-parser`, `rsym-cfg`, `rsym-mbe`, `rsym-store`, `cargo_metadata`, `rayon` |
| `rsym-ty` | Ephemeral `bumpalo` arena (`ArenaInterner`) bridging directly to `ra-ap-rustc_next_trait_solver` | `ra-ap-rustc_next_trait_solver`, `ra-ap-rustc_type_ir`, `bumpalo`, `ena` |
| `rsym-resolve` | Modularized semantic engine: `resolver/` (module tree, imports/re-exports/globs/preludes), `overlay.rs` (`DirtyOverlay` with deletion shadowing), `tier2/` (`session/`, `infer/`, `calls/`, method probing), `engine/` (navigation, hover, call hierarchy, inlay hints), `refs/` (two-stage finder & `verify/`), `completion/`, `editor/` (code actions, folding, selection, runnables), `rename.rs` (fail-closed cross-file rename), and `stats.rs`, built on shared `text_scan.rs` + `std_tables.rs` utilities | `rsym-store`, `rsym-parser`, `rsym-mbe`, `rsym-ty`, `fst` |
| `rsym-lsp` | Modularized `server/` LSP 3.17 daemon (`1` bounded query worker + `$/cancelRequest`), 2-thread purging stdio transport, lazy `OpenDocument` overlay, isolated out-of-process indexer, real-time syntax diagnostics + opt-in lock-isolated `cargo check` / `cargo clippy` (`diagnostics.rs`), and idle page reclaim (`madvise(MADV_DONTNEED)` on Unix, `K32EmptyWorkingSet` on Windows) + `mimalloc` purge | `rsym-index`, `rsym-resolve`, `rsym-store`, `lsp-server`, `crossbeam-channel` |
| `rsym` | Single multi-call `rsym` binary (human + `--format agent` compact JSON CLI, `impact`, `batch`, plus `argv[0]` `rsym-lsp` dispatch and thin `rsym-lsp` launcher) | `rsym-index`, `rsym-resolve`, `rsym-lsp`, `clap`, `mimalloc` |

---

## 2. Binary Format v4 (`shard.ridx` and `world.ridx`)

Every `.ridx` file is strictly immutable, 8-byte aligned for all typed `#[repr(C)]` `bytemuck::Pod` sections, structurally validated on `open()` / `parse()` (magic/version, section bounds, pointer alignment, and element-size divisibility; `world.ridx` additionally validates crate/file cross-table bounds and `SymbolFST` header/footer metadata via `fst::Map::new`), and terminated by a trailing 32-byte BLAKE3 checksum (verified on demand via `verify_checksum()`). `FORMAT_VERSION` (`4`, binary layout) is separated from `SEMANTIC_VERSION` (`13`, extractor/index semantics) in CAS hashes, stamps, and `.rsym/plan.bin` / `.rsym/plan.json` so semantic upgrades invalidate stale shards without altering binary framing.

### Per-Crate CAS Shard (`<blake3>.ridx`)

- **Workspace crates** are stored privately under `<ws>/.rsym/shards/` so concurrent git worktrees never collide on workspace source paths. Creating `.rsym/` automatically writes `.rsym/.gitignore` (`*`) and `CACHEDIR.TAG` if absent.
- **External dependencies & sysroot crates** (`std`, `core`, `alloc`, `proc_macro`) are content-addressed in `~/.cache/rsym/shards/` (or `%LOCALAPPDATA%\rsym\shards` on Windows), shared across all projects and worktrees on the machine and protected by per-hash `CasFileLock` (`std::fs::File::lock()`).
- **Fixed-width sections** (`ShardHeader`, 128 B):
  - `ShardFileEntry` (24 B): path offset, byte length, line count, fn count, `parent_mod_def` link, file flags + inherited `cfg_id`.
  - `DefRecord` (32 B, 2 per 64B cache line): name offset, `parent_def`, `file_id`, `kind_flags`, byte span, `sig_off`, and raw `doc_ptr` (`(doc_start << 32) | doc_len` pointing directly into the `.rs` source file for zero-copy `pread` hover docs).
  - `ImplRecord` (24 B): `(trait_key, self_ty_fp, packed impl_def_id)` sorted for `O(log N)` binary search.
  - `ImportEdge` (16 B): `src_mod`, path offset, alias offset, flags (`pub`, glob, `extern crate`) + `cfg_id`.
  - `cfgs` (`u32` offsets), `str_pool` (deduplicated varint-prefixed UTF-8), `sig_pool` (`[cfg_id][param_count][sig_len][utf8]`).

### Merged Routing Super-Index (`.rsym/world.ridx`)

- `WorldHeader` (168 B) + 8-byte aligned zero-copy sections:
  - `WorldCrateEntry` (88 B) + `WorldCrateDep` (8 B) + transitive workspace reverse-dependency `u16` slices (`crate_reaches`, supporting `u16` crate IDs) + packed `cfg_bits` bitmasks.
  - `WsFileEntry` (16 B) + `WsFnSpan` (8 B) + workspace string pool.
  - Global sorted `ImplRecord` array (by `trait_key`) + `impls_by_self: &[u32]` index (by `self_ty_fp`) for `O(log N)` trait & type impl lookups.
  - `SymbolFST` (`fst::Map` prefix transducer) + `sym_multi: &[u64]` collision overflow table.
  - **Function- & item-level identifier inverted index**: sorted `ident_hashes: &[u64]`, `ident_offs: &[u32]`, and delta-varint `ident_postings` encoding `(ws_file_id, local_fn_idx, 7-bit syntax ctx_mask)` (including item-level `MACRO_CALL` tokens and `use` intermediate path segments, eliminating full-workspace Find-Refs fallback scans).

---

## 3. Incremental Publishing & Concurrency

- **Readers are 100% lock-free**: LSP servers and AI agent CLI processes `mmap` `.rsym/world.ridx` directly and close the file descriptor immediately after mapping.
- **Single-writer serialization**: Index refreshes acquire `<ws>/.rsym/index.lock` (`std::fs::File::lock()`: `flock` on Unix, `LockFileEx` on Windows) and double-check `.rsym/world.ridx.stamp` to prevent thundering herds under concurrent multi-agent refreshes. On Windows, `world.ridx` is published as an immutable sibling snapshot (`world.<pid>.<seq>.<ns>.snap.ridx`) referenced by a tiny pointer file at `world.ridx` so live `mmap` readers never block republishing.
- **Fast `< 40 ms` `.rs`-only incremental publish**: Full builds write a compact binary `.rsym/plan.bin` sidecar (bound to a companion `.rsym/plan.json` fallback, recording manifests, watched directory mtimes, `include_std`, `allow_proc_macros`, and workspace file signatures). On `.rs`-only edits:
  - Body-only edits reuse `SymbolFST`, `sym_multi`, `impls`, and `impls_by_self` as raw byte slices and re-extract only the dirty crate(s).
  - Signature/symbol edits run a streaming 2-way merge against the previous `world.ridx` without spawning `cargo metadata` or `rustc --print cfg` and without touching external/sysroot shards.
  - Manifest, lockfile, new/deleted file, `#[macro_export]`, or proc-macro dylib changes fall back transparently to a full parallel rebuild.
- **Isolated LSP indexer**: In stdio mode, `rsym-lsp` runs indexing in a short-lived child process (`--internal-index`) so 100% of `cargo_metadata`, Rayon, and extraction heap pages return to the OS upon child exit.

---

## 4. Query Execution Lifecycle

1. **Warm open (`< 2 ms`)**: `MmapWorld::open` validates header/sections/FST and maps `world.ridx` lazily. Individual crate shards are mapped on demand via `ShardCache`.
2. **Unsaved editor edits (`DirtyOverlay`)**: `didOpen` stores document text with zero parsing. `didChange` marks the buffer dirty; the file is parsed lazily only when queried, shadowing deleted items/imports cleanly while keeping surviving out-of-line submodules intact. Huge files (> 32 KiB) slice the enclosing top-level item before building a local `SyntaxTree`.
3. **Two-tier resolution**:
   - **Tier 1 (zero solver)**: Direct module tree / import / prelude / `SymbolFST` / `ImplRecord` lookup and local type propagation.
   - **Tier 2 (ephemeral solver)**: For complex generics, Deref chains, blanket impls, GAT/RPITIT/AFIT, or method disambiguation, rsym instantiates a per-query `bumpalo` arena (`rsym-ty`) wrapping `ra-ap-rustc_next_trait_solver`, resolves the expression, and drops the arena immediately.
4. **Two-stage Find References**:
   - **Stage 1 (zero file I/O)**: Prune candidate workspace functions via `world.ridx` identifier postings + 7-bit syntax context mask + transitive crate reachability (`crate_reaches`).
   - **Stage 2 (on-demand verification)**: Sequentially `pread` only the pruned candidate function body spans (`WsFnSpan`), apply arity pre-filtering and Tier 2 receiver/path verification, and record explicit `incomplete` flags (`oversized_body`, `stale_source`) rather than silently dropping sites.
5. **Idle memory reclaim**: After 25 seconds of LSP inactivity (completing within a 30-second idle window), `rsym-lsp` releases mapped pages (`madvise(MADV_DONTNEED)` on Unix; `K32EmptyWorkingSet` on Windows), clears `ShardCache`, and purges `mimalloc v2` (`mi_collect(true)`), returning daemon private dirty memory to ~3–4 MiB.
