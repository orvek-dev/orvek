//! Merged routing super-index `world.ridx` (v4) streaming writer:
//! - Streams per-crate `.ridx` shards ONE AT A TIME into a single reusable buffer (0 VMA bloat).
//! - Evaluates each crate's `#[cfg]` table against host `rustc --print cfg` + Cargo features
//!   (`test` enabled for workspace crates) into packed `cfg_bits`.
//! - Filters out inactive `#[cfg]` defs & impls (respecting file & parent-module inheritance).
//! - Builds BOTH `global_impls` (sorted by trait) AND `impls_by_self` (sorted by self type).
//! - Builds `WorldCrateDep`, `SymbolFST` + `sym_multi`, and the function-level workspace inverted index.
//! - Stream-writes `world.ridx.<pid>.<seq>.tmp` via `HashingWriter` -> atomic publish (`fs::rename` on Unix, immutable snapshot + pointer flip on Windows).

use std::fs::{self, File};
use std::io::{self, IoSlice, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use fst::raw::{CompiledAddr, Fst as RawFst};
use fst::{MapBuilder, Streamer};
use rsym_cfg::CfgOptions;
use rsym_store::{
    DefKind, DefRecord, FILE_FLAG_UNATTACHED, FORMAT_VERSION, ImplRecord, MmapShard, MmapWorld,
    SEMANTIC_VERSION, ShardFileEntry, ShardSliceView, SiblingModRebinds, StringPoolBuilder,
    WORLD_MAGIC, WorldCrateDep, WorldCrateEntry, WorldHeader, WsFileEntry, WsFnSpan, align_up,
    decode_varint, encode_varint, hash64_str, pack_sym_target, publish_world_atomic, unpack_kind,
    unpack_sym_target,
};
use rustc_hash::FxHashMap;

use crate::shard::{BuiltShardMeta, TmpFileGuard, write_all_vectored};

static WORLD_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Default, Clone)]
pub struct WorldBuildReport {
    pub world_bytes: u64,
    pub num_global_impls: usize,
    pub num_unique_fst_syms: usize,
    pub num_total_fst_defs: usize,
    pub num_ident_keys: usize,
    pub num_ident_postings: usize,
    pub total_files: u64,
    pub total_defs: u64,
    pub total_impls: u64,
}

/// Build merged `world.ridx` (v4) by streaming each shard one-by-one into a single buffer
/// and merging workspace function-level inverted indices.
/// Sort `(name_off, name_len, packed_target)` FST symbol entries by `(name_bytes, packed_target)`
/// using a single shared `core::slice::sort` monomorphization across full & incremental world builds.
#[inline(never)]
fn sort_sym_arena_entries(arena: &[u8], syms: &mut [(u32, u16, u64)]) {
    syms.sort_unstable_by(|a, b| {
        let sa = &arena[a.0 as usize..a.0 as usize + a.1 as usize];
        let sb = &arena[b.0 as usize..b.0 as usize + b.1 as usize];
        sa.cmp(sb).then_with(|| a.2.cmp(&b.2))
    });
}

#[inline(never)]
pub(crate) fn sort_impl_records(impls: &mut [ImplRecord]) {
    impls.sort_unstable_by_key(|r| (r.trait_key, r.self_ty_fp, r.impl_def_id));
}

#[inline(never)]
fn sort_impl_indices_by_self(indices: &mut [u32], impls: &[ImplRecord]) {
    indices.sort_unstable_by_key(|&idx| {
        let r = &impls[idx as usize];
        (r.self_ty_fp, r.trait_key, r.impl_def_id)
    });
}

fn checked_ws_file_index(current_len: usize, add_count: usize) -> io::Result<u32> {
    let total = current_len.checked_add(add_count).ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidInput, "workspace file count overflow")
    })?;
    if total > u32::MAX as usize {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "workspace exceeds maximum supported file count ({total} > {})",
                u32::MAX
            ),
        ));
    }
    u32::try_from(current_len).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "workspace file ID {current_len} exceeds u32::MAX ({})",
                u32::MAX
            ),
        )
    })
}

fn checked_ws_global_file_id(file_base: u32, local_f: u16, ws_files_len: usize) -> io::Result<u32> {
    let g = file_base
        .checked_add(u32::from(local_f))
        .filter(|&id| id < u32::MAX && (id as usize) < ws_files_len)
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "workspace global file ID out of bounds ({file_base} + {local_f}, limit {}, ws_files={ws_files_len})",
                    u32::MAX - 1
                ),
            )
        })?;
    Ok(g)
}

pub(crate) fn build_world_index_with_cfg(
    mut shards: Vec<BuiltShardMeta>,
    host_cfg: &CfgOptions,
    ws_root: &Path,
    shards_dir: &Path,
    world_path: &Path,
) -> io::Result<WorldBuildReport> {
    if let Some(parent) = world_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }

    shards.sort_unstable_by_key(|m| m.crate_idx);

    let mut report = WorldBuildReport::default();
    let mut ws_str_pool = StringPoolBuilder::new();
    let ws_root_off = ws_str_pool.intern(&ws_root.to_string_lossy());
    let shards_dir_off = ws_str_pool.intern(&shards_dir.to_string_lossy());

    // 1. Stream each shard ONE AT A TIME to evaluate `cfg_bits`, collect active `ImplRecord`s,
    //    and populate `SymbolFST` inputs.
    let mut crate_entries: Vec<WorldCrateEntry> = Vec::with_capacity(shards.len());
    let mut crate_deps: Vec<WorldCrateDep> = Vec::with_capacity(shards.len() * 4);
    let mut rev_deps: Vec<u16> = Vec::with_capacity(shards.len() * 4);
    let mut cfg_bits: Vec<u8> = Vec::with_capacity(shards.len() * 16);
    let mut global_impls: Vec<ImplRecord> = Vec::with_capacity(64_000);
    let mut sym_name_arena: Vec<u8> = Vec::with_capacity(2 * 1024 * 1024);
    let mut sym_entries: Vec<(u32, u16, u64)> = Vec::with_capacity(128_000);

    let mut num_ws_crates = 0u32;
    let mut shard_read_buf: Vec<u8> = Vec::with_capacity(2 * 1024 * 1024);

    for meta in &shards {
        if meta.is_workspace {
            num_ws_crates += 1;
        }
        let crate_cfg = host_cfg
            .with_crate_features(meta.features.iter().map(|s| s.as_str()), meta.is_workspace);

        let deps_start = crate_deps.len() as u32;
        for (extern_name, to_crate) in &meta.deps {
            let extern_name_off = ws_str_pool.intern(extern_name);
            crate_deps.push(WorldCrateDep {
                from_crate: meta.crate_idx,
                to_crate: *to_crate,
                extern_name_off,
            });
        }
        let deps_len = (crate_deps.len() as u32) - deps_start;
        let rev_deps_start = rev_deps.len() as u32;
        rev_deps.extend_from_slice(&meta.rev_deps);
        let rev_deps_len = (rev_deps.len() as u32) - rev_deps_start;

        let cfg_bits_off = cfg_bits.len() as u32;

        shard_read_buf.clear();
        let mut f = File::open(&meta.shard_path).map_err(|e| {
            io::Error::new(
                e.kind(),
                format!(
                    "failed to open crate shard `{}` ({}): {e}",
                    meta.crate_name,
                    meta.shard_path.display()
                ),
            )
        })?;
        f.read_to_end(&mut shard_read_buf).map_err(|e| {
            io::Error::new(
                e.kind(),
                format!(
                    "failed to read crate shard `{}` ({}): {e}",
                    meta.crate_name,
                    meta.shard_path.display()
                ),
            )
        })?;
        let view = ShardSliceView::parse(&shard_read_buf).map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "corrupt crate shard `{}` ({}): {e}",
                    meta.crate_name,
                    meta.shard_path.display()
                ),
            )
        })?;
        if view.header().crate_blake3 != meta.crate_blake3 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "crate shard `{}` ({}) content hash mismatch",
                    meta.crate_name,
                    meta.shard_path.display()
                ),
            ));
        }
        let (cfg_bits_len, cfg_active) = eval_shard_cfg_bits(&view, &crate_cfg, &mut cfg_bits);
        emit_active_shard_entries(
            &view,
            meta.crate_idx,
            &cfg_active,
            None,
            Some(&mut global_impls),
            &mut sym_name_arena,
            &mut sym_entries,
        );

        let name_off = ws_str_pool.intern(&meta.crate_name);
        let root_path_off = ws_str_pool.intern(&meta.root_dir_str);
        crate_entries.push(WorldCrateEntry {
            crate_blake3: meta.crate_blake3,
            name_off,
            root_path_off,
            crate_id: meta.crate_idx,
            is_workspace: if meta.is_workspace { 1 } else { 0 },
            edition: meta.edition,
            root_file_idx: 0,
            num_files: meta.num_files,
            num_defs: meta.num_defs,
            num_impls: meta.num_impls,
            deps_start,
            deps_len,
            rev_deps_start,
            rev_deps_len,
            cfg_bits_off,
            cfg_bits_len,
            shard_kind: meta.shard_kind,
        });
    }
    drop(shard_read_buf);

    // Sort `global_impls` by `(trait_key, self_ty_fp, impl_def_id)` and build `impls_by_self`.
    sort_impl_records(&mut global_impls);
    report.num_global_impls = global_impls.len();

    let mut impls_by_self: Vec<u32> = (0..global_impls.len() as u32).collect();
    sort_impl_indices_by_self(&mut impls_by_self, &global_impls);

    // Build Global Symbol FST + `sym_multi` side table.
    report.num_total_fst_defs = sym_entries.len();
    sort_sym_arena_entries(&sym_name_arena, &mut sym_entries);

    let mut fst_builder = MapBuilder::memory();
    let mut sym_multi: Vec<u64> = Vec::new();
    let mut unique_fst_syms = 0usize;

    let mut i = 0usize;
    while i < sym_entries.len() {
        let (off, len, first_packed) = sym_entries[i];
        let key = &sym_name_arena[off as usize..off as usize + len as usize];
        let mut j = i + 1;
        while j < sym_entries.len() {
            let (off2, len2, _) = sym_entries[j];
            if &sym_name_arena[off2 as usize..off2 as usize + len2 as usize] != key {
                break;
            }
            j += 1;
        }
        let count = j - i;
        let val = if count == 1 {
            first_packed
        } else {
            let multi_off = sym_multi.len() as u64;
            for &(_, _, p) in &sym_entries[i..j] {
                sym_multi.push(p);
            }
            (1u64 << 63) | ((multi_off & 0x7FFF_FFFF) << 24) | ((count as u64).min(0xFF_FFFF))
        };
        let _ = fst_builder.insert(key, val);
        unique_fst_syms += 1;
        i = j;
    }
    let sym_fst_bytes = fst_builder
        .into_inner()
        .map_err(|e| io::Error::other(format!("fst build: {e}")))?;
    report.num_unique_fst_syms = unique_fst_syms;

    drop(sym_entries);
    drop(sym_name_arena);
    crate::purge_allocator();

    // 2. Merge Workspace Files, FnSpans, and Function-Level Ident Inverted Index.
    let mut ws_files: Vec<WsFileEntry> = Vec::with_capacity(512);
    let mut ws_fn_spans: Vec<WsFnSpan> = Vec::with_capacity(8_192);
    let mut raw_idents: Vec<(u64, u64, u8)> = Vec::with_capacity(64_000);

    for meta in &mut shards {
        let Some(ws) = meta.ws_index.take() else {
            continue;
        };
        let file_base = checked_ws_file_index(ws_files.len(), ws.file_paths.len())?;
        let crate_id = meta.crate_idx;

        for (local_f, path) in ws.file_paths.into_iter().enumerate() {
            let path_off = ws_str_pool.intern(&path);
            let fn_count = ws.file_fn_counts[local_f];
            let byte_len = ws.file_byte_lens[local_f];
            ws_files.push(WsFileEntry {
                path_off,
                fn_base: 0,
                crate_id,
                fn_count,
                byte_len,
            });
        }
        let mut cursor = ws_fn_spans.len() as u32;
        for wf in &mut ws_files[file_base as usize..] {
            wf.fn_base = cursor;
            cursor += wf.fn_count as u32;
        }
        ws_fn_spans.extend(ws.fn_spans);

        for (ih, local_f, fn_idx, ctx_mask) in ws.ident_postings {
            let gfile = checked_ws_global_file_id(file_base, local_f, ws_files.len())?;
            let key = (u64::from(gfile) << 16) | u64::from(fn_idx);
            raw_idents.push((ih, key, ctx_mask));
        }
    }
    drop(shards);

    // Encode function-level identifier postings: `[delta: varint][ctx_mask: u8]`
    // Matches `MmapWorld::decode_ident_postings_u32` / `decode_ident_postings` in `rsym-store`!
    raw_idents.sort_unstable_by_key(|&(h, k, _)| (h, k));
    let mut ident_hashes: Vec<u64> = Vec::with_capacity(16_384);
    let mut ident_offs: Vec<u32> = Vec::with_capacity(16_385);
    let mut ident_postings: Vec<u8> = Vec::with_capacity(256_000);
    let mut total_ident_postings = 0usize;

    let mut idx = 0usize;
    while idx < raw_idents.len() {
        let cur_h = raw_idents[idx].0;
        ident_hashes.push(cur_h);
        ident_offs.push(ident_postings.len() as u32);
        let mut prev_key = 0u64;
        while idx < raw_idents.len() && raw_idents[idx].0 == cur_h {
            let key = raw_idents[idx].1;
            let mut mask = raw_idents[idx].2;
            idx += 1;
            while idx < raw_idents.len() && raw_idents[idx].0 == cur_h && raw_idents[idx].1 == key {
                mask |= raw_idents[idx].2;
                idx += 1;
            }
            let delta = key - prev_key;
            prev_key = key;
            encode_varint(delta, &mut ident_postings);
            ident_postings.push(mask);
            total_ident_postings += 1;
        }
    }
    ident_offs.push(ident_postings.len() as u32);
    drop(raw_idents);
    report.num_ident_keys = ident_hashes.len();
    report.num_ident_postings = total_ident_postings;

    let ws_str_pool_bytes = ws_str_pool.into_bytes();

    report.world_bytes = write_world_sections(
        world_path,
        WorldSections {
            num_ws_crates,
            ws_root_off,
            shards_dir_off,
            crate_entries: &crate_entries,
            crate_deps: &crate_deps,
            rev_deps: &rev_deps,
            cfg_bits: &cfg_bits,
            ws_files: &ws_files,
            ws_fn_spans: &ws_fn_spans,
            ws_str_pool_bytes: &ws_str_pool_bytes,
            global_impls: &global_impls,
            impls_by_self: &impls_by_self,
            sym_fst_bytes: &sym_fst_bytes,
            sym_multi: &sym_multi,
            ident_hashes: &ident_hashes,
            ident_offs: &ident_offs,
            ident_postings: &ident_postings,
        },
    )?;
    drop((
        crate_entries,
        crate_deps,
        rev_deps,
        cfg_bits,
        ws_files,
        ws_fn_spans,
        ws_str_pool_bytes,
        global_impls,
        impls_by_self,
        sym_fst_bytes,
        sym_multi,
        ident_hashes,
        ident_offs,
        ident_postings,
    ));
    crate::purge_allocator();

    Ok(report)
}

/// Incrementally publish a new immutable `world.ridx` reusing all untouched crate shards,
/// `cfg_bits`, `ws_files`, and (on body-only edits) raw `SymbolFST`/`ImplRecord`/posting bytes
/// directly from `old_world`, then atomically `rename(2)` into `world_path`.
pub fn build_world_index_incremental(
    old_world: &MmapWorld,
    mut dirty_shards: Vec<BuiltShardMeta>,
    host_cfg: &CfgOptions,
    ws_root: &Path,
    shards_dir: &Path,
    world_path: &Path,
) -> io::Result<WorldBuildReport> {
    if let Some(parent) = world_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }

    let mut report = WorldBuildReport::default();
    let old_crates = old_world.crates();
    let num_crates = old_crates.len();
    let num_ws_crates = old_world.header().num_ws_crates;

    dirty_shards.sort_unstable_by_key(|m| m.crate_idx);
    let mut dirty_crate_mask: Vec<bool> = vec![false; num_crates];
    let mut dirty_by_cid: FxHashMap<u16, BuiltShardMeta> = FxHashMap::default();
    for m in dirty_shards {
        if (m.crate_idx as usize) < num_crates {
            dirty_crate_mask[m.crate_idx as usize] = true;
        }
        dirty_by_cid.insert(m.crate_idx, m);
    }

    let mut ws_str_pool = StringPoolBuilder::new();
    let ws_root_off = ws_str_pool.intern(&ws_root.to_string_lossy());
    let shards_dir_off = ws_str_pool.intern(&shards_dir.to_string_lossy());

    let mut crate_entries: Vec<WorldCrateEntry> = Vec::with_capacity(num_crates);
    let mut crate_deps: Vec<WorldCrateDep> = Vec::with_capacity(old_world.all_crate_deps().len());
    let mut rev_deps: Vec<u16> = Vec::with_capacity(old_world.all_rev_deps().len());
    let mut cfg_bits: Vec<u8> = Vec::with_capacity(old_world.header().cfg_bits_len as usize + 64);

    let mut dirty_new_impls: Vec<ImplRecord> = Vec::new();
    let mut dirty_new_arena: Vec<u8> = Vec::with_capacity(64 * 1024);
    let mut dirty_new_syms: Vec<(u32, u16, u64)> = Vec::with_capacity(4096);
    let mut dirty_old_arena: Vec<u8> = Vec::with_capacity(64 * 1024);
    let mut dirty_old_syms: Vec<(u32, u16, u64)> = Vec::with_capacity(4096);
    let mut old_syms_complete = true;
    let use_dirty_file_sym_diff = !dirty_by_cid.is_empty()
        && dirty_by_cid.values().all(|m| {
            m.ws_index_patch
                .as_ref()
                .is_some_and(|p| p.unchanged_defs_slot_identical)
        })
        && can_cow_patch_sym_fst(old_world.sym_fst_bytes(), old_world.sym_multi());
    let mut fallback_dirty_crates: Vec<(u16, std::path::PathBuf, Vec<bool>)> = Vec::new();

    for (cid_usize, old_c) in old_crates.iter().enumerate() {
        let cid = cid_usize as u16;
        let deps_start = crate_deps.len() as u32;
        for dep in old_world.crate_deps(cid) {
            let extern_name_off = ws_str_pool.intern(old_world.str_at(dep.extern_name_off));
            crate_deps.push(WorldCrateDep {
                from_crate: dep.from_crate,
                to_crate: dep.to_crate,
                extern_name_off,
            });
        }
        let deps_len = (crate_deps.len() as u32) - deps_start;

        let rev_deps_start = rev_deps.len() as u32;
        rev_deps.extend_from_slice(old_world.crate_rev_deps(cid));
        let rev_deps_len = (rev_deps.len() as u32) - rev_deps_start;

        let name_off = ws_str_pool.intern(old_world.str_at(old_c.name_off));
        let root_path_off = ws_str_pool.intern(old_world.str_at(old_c.root_path_off));
        let cfg_bits_off = cfg_bits.len() as u32;

        if let Some(meta) = dirty_by_cid.get(&cid) {
            let crate_cfg = host_cfg
                .with_crate_features(meta.features.iter().map(|s| s.as_str()), meta.is_workspace);
            let old_path_opt = if old_syms_complete {
                old_world.shard_path_for(cid)
            } else {
                None
            };
            let new_shard_path = &meta.shard_path;
            let meta_crate_idx = meta.crate_idx;
            let dirty_fid_mask_opt: Option<Vec<bool>> = if use_dirty_file_sym_diff {
                meta.ws_index_patch.as_ref().map(|p| {
                    let mut mask = vec![false; p.num_crate_files as usize];
                    for df in &p.dirty_files {
                        if (df.local_file_idx as usize) < mask.len() {
                            mask[df.local_file_idx as usize] = true;
                        }
                    }
                    mask
                })
            } else {
                None
            };
            let dirty_fid_mask_ref = dirty_fid_mask_opt.as_deref();

            // Overlap old-shard active-symbol scan with new-shard mmap/cfg/impl/symbol scan.
            let meta_crate_name = &meta.crate_name;
            let meta_blake3 = meta.crate_blake3;
            let (old_ok, new_shard_res) = std::thread::scope(|s| {
                let old_handle = s.spawn(|| {
                    if !old_syms_complete {
                        return false;
                    }
                    let Some(old_path) = old_path_opt else {
                        return false;
                    };
                    let Ok(old_shard) = MmapShard::open(&old_path) else {
                        return false;
                    };
                    let oview = old_shard.view();
                    let num_cfgs = oview.cfgs().len().max(1);
                    let ocfg_active: Vec<bool> = (0..num_cfgs)
                        .map(|i| old_world.is_cfg_active(cid, i as u16))
                        .collect();
                    emit_active_shard_entries(
                        &oview,
                        cid,
                        &ocfg_active,
                        dirty_fid_mask_ref,
                        None,
                        &mut dirty_old_arena,
                        &mut dirty_old_syms,
                    );
                    true
                });

                let res = MmapShard::open(new_shard_path)
                    .map_err(|e| {
                        io::Error::new(
                            e.kind(),
                            format!(
                                "failed to open updated crate shard `{meta_crate_name}` ({}): {e}",
                                new_shard_path.display()
                            ),
                        )
                    })
                    .and_then(|new_shard| {
                        let view = new_shard.view();
                        if view.header().crate_blake3 != meta_blake3 {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                format!(
                                    "updated crate shard `{meta_crate_name}` ({}) content hash mismatch",
                                    new_shard_path.display()
                                ),
                            ));
                        }
                        let (byte_len, cfg_active) =
                            eval_shard_cfg_bits(&view, &crate_cfg, &mut cfg_bits);
                        emit_active_shard_entries(
                            &view,
                            meta_crate_idx,
                            &cfg_active,
                            dirty_fid_mask_ref,
                            Some(&mut dirty_new_impls),
                            &mut dirty_new_arena,
                            &mut dirty_new_syms,
                        );
                        Ok((byte_len, use_dirty_file_sym_diff.then_some(cfg_active)))
                    });

                let ok = old_handle.join().unwrap_or(false);
                (ok, res)
            });
            let (cfg_bits_len, new_cfg_active_opt) = new_shard_res?;
            if use_dirty_file_sym_diff && let Some(ca) = new_cfg_active_opt {
                fallback_dirty_crates.push((cid, meta.shard_path.clone(), ca));
            }
            if !old_ok {
                old_syms_complete = false;
            }

            report.total_files += meta.num_files as u64;
            report.total_defs += meta.num_defs as u64;
            report.total_impls += meta.num_impls as u64;
            crate_entries.push(WorldCrateEntry {
                crate_blake3: meta.crate_blake3,
                name_off,
                root_path_off,
                crate_id: cid,
                is_workspace: if meta.is_workspace { 1 } else { 0 },
                edition: meta.edition,
                root_file_idx: 0,
                num_files: meta.num_files,
                num_defs: meta.num_defs,
                num_impls: meta.num_impls,
                deps_start,
                deps_len,
                rev_deps_start,
                rev_deps_len,
                cfg_bits_off,
                cfg_bits_len,
                shard_kind: meta.shard_kind,
            });
        } else {
            let old_cb = old_world.cfg_bits_for(cid);
            cfg_bits.extend_from_slice(old_cb);
            let mut c = *old_c;
            c.name_off = name_off;
            c.root_path_off = root_path_off;
            c.deps_start = deps_start;
            c.deps_len = deps_len;
            c.rev_deps_start = rev_deps_start;
            c.rev_deps_len = rev_deps_len;
            c.cfg_bits_off = cfg_bits_off;
            c.cfg_bits_len = old_cb.len() as u32;
            report.total_files += c.num_files as u64;
            report.total_defs += c.num_defs as u64;
            report.total_impls += c.num_impls as u64;
            crate_entries.push(c);
        }
    }

    // Parallel section rebuilds: SymbolFST/sym_multi in parallel with global_impls + ws_files/idents.
    let dirty_crate_mask_ref = &dirty_crate_mask;

    let (
        (owned_fst, owned_sym_multi, syms_unchanged),
        (
            (owned_impls, owned_by_self, impls_unchanged),
            (ws_files, ws_fn_spans, ident_hashes, ident_offs, ident_postings, total_ident_postings),
        ),
    ) = std::thread::scope(|scope| {
        // Thread 1: SymbolFST + sym_multi (zero-copy when body-only; COW FST patch or zero-alloc 2-way merge).
        let fst_handle = scope.spawn(move || {
            let old_sort_res: io::Result<()> = std::thread::scope(|ss| {
                let da_new = dirty_new_arena.as_slice();
                let da_old = dirty_old_arena.as_slice();
                let h_old = ss.spawn(|| {
                    sort_sym_arena_entries(da_old, &mut dirty_old_syms);
                });
                sort_sym_arena_entries(da_new, &mut dirty_new_syms);
                h_old
                    .join()
                    .map_err(|_| io::Error::other("old symbol sort worker panicked"))
            });
            old_sort_res?;
            let unchanged = old_syms_complete
                && dirty_old_syms.len() == dirty_new_syms.len()
                && dirty_old_syms
                    .iter()
                    .zip(dirty_new_syms.iter())
                    .all(|(o, n)| {
                        o.2 == n.2
                            && o.1 == n.1
                            && dirty_old_arena[o.0 as usize..o.0 as usize + o.1 as usize]
                                == dirty_new_arena[n.0 as usize..n.0 as usize + n.1 as usize]
                    });
            if unchanged {
                return Ok::<_, io::Error>((Vec::new(), Vec::new(), true));
            }

            // Fast persistent Copy-on-Write (COW) FST patch:
            // When we know the exact diff (`dirty_old_syms` vs `dirty_new_syms`) and the FST has
            // not exceeded its compaction budget, rewrite ONLY the ancestor trie paths of changed
            // keys onto `old_fst_bytes`, leaving 95-99.9% of untouched external/sysroot subtrees
            // untouched in O(|changed_keys| * avg_key_len) instead of O(all_keys)!
            if old_syms_complete
                && let Some((cow_bytes, cow_multi)) = try_cow_patch_sym_fst(CowFstPatchReq {
                    old_fst_bytes: old_world.sym_fst_bytes(),
                    old_multi: old_world.sym_multi(),
                    dirty_crate_mask: dirty_crate_mask_ref,
                    exact_diff_only: use_dirty_file_sym_diff,
                    dirty_old_arena: &dirty_old_arena,
                    dirty_old_syms: &dirty_old_syms,
                    dirty_new_arena: &dirty_new_arena,
                    dirty_new_syms: &dirty_new_syms,
                })
            {
                return Ok((cow_bytes, cow_multi, false));
            }

            drop(dirty_old_syms);
            drop(dirty_old_arena);

            // If `use_dirty_file_sym_diff` skipped unchanged files' symbols and COW hit its
            // compaction budget, rebuild the full `dirty_new_syms` for dirty crates once before
            // the 2-way `MapBuilder` compaction merge so 100% cold parity is preserved.
            if use_dirty_file_sym_diff {
                dirty_new_arena.clear();
                dirty_new_syms.clear();
                for (cid, shard_path, cfg_active) in fallback_dirty_crates {
                    let new_shard = MmapShard::open(&shard_path).map_err(|e| {
                        io::Error::new(
                            e.kind(),
                            format!(
                                "failed to reopen crate shard {} during FST compaction: {e}",
                                shard_path.display()
                            ),
                        )
                    })?;
                    let view = new_shard.view();
                    emit_active_shard_entries(
                        &view,
                        cid,
                        &cfg_active,
                        None,
                        None,
                        &mut dirty_new_arena,
                        &mut dirty_new_syms,
                    );
                }
                let da_new = dirty_new_arena.as_slice();
                sort_sym_arena_entries(da_new, &mut dirty_new_syms);
            }

            let mut fst_builder =
                MapBuilder::new(Vec::with_capacity(old_world.sym_fst_bytes().len() + 4096))
                    .map_err(|e| io::Error::other(format!("incremental fst init: {e}")))?;
            let old_multi = old_world.sym_multi();
            let mut sym_multi: Vec<u64> = Vec::with_capacity(old_multi.len() + 256);
            let old_fst = old_world.sym_fst();
            let mut stream = old_fst.stream();

            let mut old_key_buf: Vec<u8> = Vec::with_capacity(128);
            let mut old_val: u64 = 0;
            let mut has_old = if let Some((k, v)) = stream.next() {
                old_key_buf.extend_from_slice(k);
                old_val = v;
                true
            } else {
                false
            };

            let mut di = 0usize;
            let mut merged_targets: Vec<u64> = Vec::with_capacity(16);

            let is_dirty_cid = |cid: u16| -> bool {
                dirty_crate_mask_ref
                    .get(cid as usize)
                    .copied()
                    .unwrap_or(false)
            };

            let emit_sym = |key: &[u8],
                            targets: &mut Vec<u64>,
                            builder: &mut MapBuilder<Vec<u8>>,
                            multi: &mut Vec<u64>| {
                if targets.is_empty() {
                    return;
                }
                targets.sort_unstable();
                targets.dedup();
                let val = if targets.len() == 1 {
                    targets[0]
                } else {
                    let multi_off = multi.len() as u64;
                    multi.extend_from_slice(targets);
                    (1u64 << 63)
                        | ((multi_off & 0x7FFF_FFFF) << 24)
                        | ((targets.len() as u64).min(0xFF_FFFF))
                };
                let _ = builder.insert(key, val);
            };

            let emit_old_only_fast = |key: &[u8],
                                      val: u64,
                                      builder: &mut MapBuilder<Vec<u8>>,
                                      multi: &mut Vec<u64>,
                                      scratch: &mut Vec<u64>| {
                if (val & (1u64 << 63)) == 0 {
                    let (cid, _, _) = unpack_sym_target(val);
                    if !is_dirty_cid(cid) {
                        let _ = builder.insert(key, val);
                    }
                    return;
                }
                let off = ((val >> 24) & 0x7FFF_FFFF) as usize;
                let count = (val & 0xFF_FFFF) as usize;
                let end = (off + count).min(old_multi.len());
                let slice = &old_multi[off..end];
                let any_dirty = slice.iter().any(|&p| {
                    let (cid, _, _) = unpack_sym_target(p);
                    is_dirty_cid(cid)
                });
                if !any_dirty {
                    if slice.len() == 1 {
                        let _ = builder.insert(key, slice[0]);
                    } else if !slice.is_empty() {
                        let multi_off = multi.len() as u64;
                        multi.extend_from_slice(slice);
                        let new_val = (1u64 << 63)
                            | ((multi_off & 0x7FFF_FFFF) << 24)
                            | ((slice.len() as u64).min(0xFF_FFFF));
                        let _ = builder.insert(key, new_val);
                    }
                    return;
                }
                scratch.clear();
                for &p in slice {
                    let (cid, _, _) = unpack_sym_target(p);
                    if !is_dirty_cid(cid) {
                        scratch.push(p);
                    }
                }
                if scratch.len() == 1 {
                    let _ = builder.insert(key, scratch[0]);
                } else if !scratch.is_empty() {
                    let multi_off = multi.len() as u64;
                    multi.extend_from_slice(scratch);
                    let new_val = (1u64 << 63)
                        | ((multi_off & 0x7FFF_FFFF) << 24)
                        | ((scratch.len() as u64).min(0xFF_FFFF));
                    let _ = builder.insert(key, new_val);
                }
            };

            let push_surviving_old = |val: u64, out: &mut Vec<u64>| {
                if (val & (1u64 << 63)) == 0 {
                    let (cid, _, _) = unpack_sym_target(val);
                    if !is_dirty_cid(cid) {
                        out.push(val);
                    }
                } else {
                    let off = ((val >> 24) & 0x7FFF_FFFF) as usize;
                    let count = (val & 0xFF_FFFF) as usize;
                    let end = (off + count).min(old_multi.len());
                    for &p in &old_multi[off..end] {
                        let (cid, _, _) = unpack_sym_target(p);
                        if !is_dirty_cid(cid) {
                            out.push(p);
                        }
                    }
                }
            };

            while has_old || di < dirty_new_syms.len() {
                if has_old && di < dirty_new_syms.len() {
                    let (noff, nlen, _) = dirty_new_syms[di];
                    let nk = &dirty_new_arena[noff as usize..noff as usize + nlen as usize];
                    match old_key_buf.as_slice().cmp(nk) {
                        std::cmp::Ordering::Less => {
                            emit_old_only_fast(
                                &old_key_buf,
                                old_val,
                                &mut fst_builder,
                                &mut sym_multi,
                                &mut merged_targets,
                            );
                            if let Some((k, v)) = stream.next() {
                                old_key_buf.clear();
                                old_key_buf.extend_from_slice(k);
                                old_val = v;
                            } else {
                                has_old = false;
                            }
                        }
                        std::cmp::Ordering::Equal => {
                            merged_targets.clear();
                            push_surviving_old(old_val, &mut merged_targets);
                            while di < dirty_new_syms.len() {
                                let (o2, l2, p2) = dirty_new_syms[di];
                                if &dirty_new_arena[o2 as usize..o2 as usize + l2 as usize] != nk {
                                    break;
                                }
                                merged_targets.push(p2);
                                di += 1;
                            }
                            emit_sym(
                                &old_key_buf,
                                &mut merged_targets,
                                &mut fst_builder,
                                &mut sym_multi,
                            );
                            if let Some((k, v)) = stream.next() {
                                old_key_buf.clear();
                                old_key_buf.extend_from_slice(k);
                                old_val = v;
                            } else {
                                has_old = false;
                            }
                        }
                        std::cmp::Ordering::Greater => {
                            merged_targets.clear();
                            while di < dirty_new_syms.len() {
                                let (o2, l2, p2) = dirty_new_syms[di];
                                if &dirty_new_arena[o2 as usize..o2 as usize + l2 as usize] != nk {
                                    break;
                                }
                                merged_targets.push(p2);
                                di += 1;
                            }
                            emit_sym(nk, &mut merged_targets, &mut fst_builder, &mut sym_multi);
                        }
                    }
                } else if has_old {
                    emit_old_only_fast(
                        &old_key_buf,
                        old_val,
                        &mut fst_builder,
                        &mut sym_multi,
                        &mut merged_targets,
                    );
                    if let Some((k, v)) = stream.next() {
                        old_key_buf.clear();
                        old_key_buf.extend_from_slice(k);
                        old_val = v;
                    } else {
                        has_old = false;
                    }
                } else {
                    let (noff, nlen, _) = dirty_new_syms[di];
                    let nk = &dirty_new_arena[noff as usize..noff as usize + nlen as usize];
                    merged_targets.clear();
                    while di < dirty_new_syms.len() {
                        let (o2, l2, p2) = dirty_new_syms[di];
                        if &dirty_new_arena[o2 as usize..o2 as usize + l2 as usize] != nk {
                            break;
                        }
                        merged_targets.push(p2);
                        di += 1;
                    }
                    emit_sym(nk, &mut merged_targets, &mut fst_builder, &mut sym_multi);
                }
            }

            let bytes = fst_builder
                .into_inner()
                .map_err(|e| io::Error::other(format!("incremental fst build: {e}")))?;
            Ok((bytes, sym_multi, false))
        });

        // Thread 2: O(N) 2-way merge for `global_impls` + `impls_by_self` in parallel with
        // `SymbolFST` and `ws_files`/`ident_postings`.
        let impls_handle = scope.spawn(move || {
            sort_impl_records(&mut dirty_new_impls);
            let old_impls_slice = old_world.impls();
            let is_dirty_cid = |cid: u16| -> bool {
                dirty_crate_mask_ref
                    .get(cid as usize)
                    .copied()
                    .unwrap_or(false)
            };
            let mut dirty_old_matches = true;
            let mut dn_i = 0usize;
            for &r in old_impls_slice {
                if is_dirty_cid(r.crate_idx()) {
                    if dirty_new_impls.get(dn_i) != Some(&r) {
                        dirty_old_matches = false;
                        break;
                    }
                    dn_i += 1;
                }
            }
            let impls_unchanged = dirty_old_matches && dn_i == dirty_new_impls.len();

            let (owned_impls, owned_by_self) = if impls_unchanged {
                (Vec::new(), Vec::new())
            } else {
                let mut gi: Vec<ImplRecord> =
                    Vec::with_capacity(old_impls_slice.len() + dirty_new_impls.len());
                let mut old_to_new_idx: Vec<u32> = vec![u32::MAX; old_impls_slice.len()];
                let mut new_dirty_indices: Vec<u32> = Vec::with_capacity(dirty_new_impls.len());

                let mut oi = 0usize;
                let mut di = 0usize;
                while oi < old_impls_slice.len() || di < dirty_new_impls.len() {
                    while oi < old_impls_slice.len()
                        && is_dirty_cid(old_impls_slice[oi].crate_idx())
                    {
                        oi += 1;
                    }
                    match (old_impls_slice.get(oi), dirty_new_impls.get(di)) {
                        (Some(&or), Some(&nr)) => {
                            let ok = (or.trait_key, or.self_ty_fp, or.impl_def_id);
                            let nk = (nr.trait_key, nr.self_ty_fp, nr.impl_def_id);
                            if ok <= nk {
                                old_to_new_idx[oi] = gi.len() as u32;
                                gi.push(or);
                                oi += 1;
                            } else {
                                new_dirty_indices.push(gi.len() as u32);
                                gi.push(nr);
                                di += 1;
                            }
                        }
                        (Some(&or), None) => {
                            old_to_new_idx[oi] = gi.len() as u32;
                            gi.push(or);
                            oi += 1;
                        }
                        (None, Some(&nr)) => {
                            new_dirty_indices.push(gi.len() as u32);
                            gi.push(nr);
                            di += 1;
                        }
                        (None, None) => break,
                    }
                }

                sort_impl_indices_by_self(&mut new_dirty_indices, &gi);
                let old_by_self = old_world.impls_by_self();
                let mut by_self: Vec<u32> = Vec::with_capacity(gi.len());
                let mut si = 0usize;
                let mut sdi = 0usize;
                let self_key = |idx: u32| -> (u64, u64, u64) {
                    let r = &gi[idx as usize];
                    (r.self_ty_fp, r.trait_key, r.impl_def_id)
                };
                while si < old_by_self.len() || sdi < new_dirty_indices.len() {
                    while si < old_by_self.len()
                        && old_to_new_idx
                            .get(old_by_self[si] as usize)
                            .copied()
                            .unwrap_or(u32::MAX)
                            == u32::MAX
                    {
                        si += 1;
                    }
                    match (old_by_self.get(si), new_dirty_indices.get(sdi)) {
                        (Some(&old_idx), Some(&new_d_idx)) => {
                            let mapped_old = old_to_new_idx[old_idx as usize];
                            if self_key(mapped_old) <= self_key(new_d_idx) {
                                by_self.push(mapped_old);
                                si += 1;
                            } else {
                                by_self.push(new_d_idx);
                                sdi += 1;
                            }
                        }
                        (Some(&old_idx), None) => {
                            by_self.push(old_to_new_idx[old_idx as usize]);
                            si += 1;
                        }
                        (None, Some(&new_d_idx)) => {
                            by_self.push(new_d_idx);
                            sdi += 1;
                        }
                        (None, None) => break,
                    }
                }
                (gi, by_self)
            };
            (owned_impls, owned_by_self, impls_unchanged)
        });

        // 4. Rebuild `ws_files`, `ws_fn_spans`, and merge `ident_postings` via streaming 2-way merge!
        //    Supports BOTH full crate updates (`ws_index`) and zero-copy per-file patches (`ws_index_patch`)!
        let old_ws_files = old_world.ws_files();
        let old_ws_fn_spans = old_world.ws_fn_spans();
        let mut old_files_by_crate: FxHashMap<u16, Vec<usize>> = FxHashMap::default();
        for (fi, wf) in old_ws_files.iter().enumerate() {
            old_files_by_crate.entry(wf.crate_id).or_default().push(fi);
        }

        let mut ws_files: Vec<WsFileEntry> = Vec::with_capacity(old_ws_files.len());
        let mut ws_fn_spans: Vec<WsFnSpan> = Vec::with_capacity(old_ws_fn_spans.len());
        let mut old_to_new_file: Vec<Option<u32>> = vec![None; old_ws_files.len()];
        let mut dirty_idents: Vec<(u64, u64, u8)> = Vec::with_capacity(4096);

        for cid in 0..num_ws_crates as u16 {
            if let Some(meta) = dirty_by_cid.get_mut(&cid) {
                if let Some(patch) = meta.ws_index_patch.take() {
                    if let Some(old_indices) = old_files_by_crate.get(&cid)
                        && old_indices.len() == patch.num_crate_files as usize
                    {
                        let _ = checked_ws_file_index(ws_files.len(), old_indices.len())?;
                        let mut dirty_by_local: Vec<Option<crate::shard::DirtyWsFile>> =
                            (0..patch.num_crate_files as usize).map(|_| None).collect();
                        for df in patch.dirty_files {
                            let local_idx = df.local_file_idx as usize;
                            if local_idx < dirty_by_local.len() {
                                dirty_by_local[local_idx] = Some(df);
                            }
                        }
                        for (local_f, &old_fi) in old_indices.iter().enumerate() {
                            let new_fi = checked_ws_file_index(ws_files.len(), 1)?;
                            if let Some(df) = dirty_by_local[local_f].take() {
                                // Dirty file: omit from `old_to_new_file` so old postings are dropped,
                                // emit new fn_spans and queue new ident_postings.
                                let path_off = ws_str_pool.intern(&df.path);
                                let fn_base = ws_fn_spans.len() as u32;
                                ws_fn_spans.extend(df.fn_spans);
                                ws_files.push(WsFileEntry {
                                    path_off,
                                    fn_base,
                                    crate_id: cid,
                                    fn_count: df.fn_count,
                                    byte_len: df.byte_len,
                                });
                                let gfile = new_fi;
                                for (ih, fn_idx, ctx_mask) in df.ident_postings {
                                    let key = (u64::from(gfile) << 16) | u64::from(fn_idx);
                                    dirty_idents.push((ih, key, ctx_mask));
                                }
                            } else {
                                // Unchanged file inside dirty crate: reuse 100% zero-copy from `old_world`!
                                let owf = &old_ws_files[old_fi];
                                old_to_new_file[old_fi] = Some(new_fi);
                                let path_off = ws_str_pool.intern(old_world.str_at(owf.path_off));
                                let fn_base = ws_fn_spans.len() as u32;
                                let s = owf.fn_base as usize;
                                let e = (s + owf.fn_count as usize).min(old_ws_fn_spans.len());
                                ws_fn_spans.extend_from_slice(&old_ws_fn_spans[s..e]);
                                ws_files.push(WsFileEntry {
                                    path_off,
                                    fn_base,
                                    crate_id: cid,
                                    fn_count: owf.fn_count,
                                    byte_len: owf.byte_len,
                                });
                            }
                        }
                    }
                } else if let Some(ws) = meta.ws_index.take() {
                    let file_base = checked_ws_file_index(ws_files.len(), ws.file_paths.len())?;
                    for (local_f, path) in ws.file_paths.into_iter().enumerate() {
                        let path_off = ws_str_pool.intern(&path);
                        let fn_count = ws.file_fn_counts[local_f];
                        let byte_len = ws.file_byte_lens[local_f];
                        ws_files.push(WsFileEntry {
                            path_off,
                            fn_base: 0,
                            crate_id: cid,
                            fn_count,
                            byte_len,
                        });
                    }
                    let mut cursor = ws_fn_spans.len() as u32;
                    for wf in &mut ws_files[file_base as usize..] {
                        wf.fn_base = cursor;
                        cursor += wf.fn_count as u32;
                    }
                    ws_fn_spans.extend(ws.fn_spans);
                    for (ih, local_f, fn_idx, ctx_mask) in ws.ident_postings {
                        let gfile = checked_ws_global_file_id(file_base, local_f, ws_files.len())?;
                        let key = (u64::from(gfile) << 16) | u64::from(fn_idx);
                        dirty_idents.push((ih, key, ctx_mask));
                    }
                }
            } else if let Some(old_indices) = old_files_by_crate.get(&cid) {
                let _ = checked_ws_file_index(ws_files.len(), old_indices.len())?;
                for &old_fi in old_indices {
                    let owf = &old_ws_files[old_fi];
                    let new_fi = checked_ws_file_index(ws_files.len(), 1)?;
                    old_to_new_file[old_fi] = Some(new_fi);
                    let path_off = ws_str_pool.intern(old_world.str_at(owf.path_off));
                    let fn_base = ws_fn_spans.len() as u32;
                    let s = owf.fn_base as usize;
                    let e = (s + owf.fn_count as usize).min(old_ws_fn_spans.len());
                    ws_fn_spans.extend_from_slice(&old_ws_fn_spans[s..e]);
                    ws_files.push(WsFileEntry {
                        path_off,
                        fn_base,
                        crate_id: cid,
                        fn_count: owf.fn_count,
                        byte_len: owf.byte_len,
                    });
                }
            }
        }

        let all_surviving_identity = old_to_new_file
            .iter()
            .enumerate()
            .all(|(i, m)| m.is_none() || *m == Some(i as u32));

        dirty_idents.sort_unstable_by_key(|&(h, k, _)| (h, k));
        let old_hashes = old_world.ident_hashes();
        let merge_res = merge_ident_postings_parallel(
            old_world,
            old_hashes,
            &dirty_idents,
            &old_to_new_file,
            all_surviving_identity,
        );

        let impls_join = impls_handle.join();
        let fst_join = fst_handle.join();
        let (ident_hashes, ident_offs, ident_postings, total_ident_postings) = merge_res?;
        let (owned_impls, owned_by_self, impls_unchanged) =
            impls_join.map_err(|_| io::Error::other("incremental impls thread panicked"))?;
        let fst_res =
            fst_join.map_err(|_| io::Error::other("incremental fst thread panicked"))??;
        Ok::<_, io::Error>((
            fst_res,
            (
                (owned_impls, owned_by_self, impls_unchanged),
                (
                    ws_files,
                    ws_fn_spans,
                    ident_hashes,
                    ident_offs,
                    ident_postings,
                    total_ident_postings,
                ),
            ),
        ))
    })?;

    let global_impls_slice: &[ImplRecord] = if impls_unchanged {
        old_world.impls()
    } else {
        &owned_impls
    };
    let impls_by_self_slice: &[u32] = if impls_unchanged {
        old_world.impls_by_self()
    } else {
        &owned_by_self
    };
    let sym_fst_slice: &[u8] = if syms_unchanged {
        old_world.sym_fst_bytes()
    } else {
        &owned_fst
    };
    let sym_multi_slice: &[u64] = if syms_unchanged {
        old_world.sym_multi()
    } else {
        &owned_sym_multi
    };
    report.num_global_impls = global_impls_slice.len();
    report.num_ident_keys = ident_hashes.len();
    report.num_ident_postings = total_ident_postings;

    let ws_str_pool_bytes = ws_str_pool.into_bytes();
    report.world_bytes = write_world_sections(
        world_path,
        WorldSections {
            num_ws_crates,
            ws_root_off,
            shards_dir_off,
            crate_entries: &crate_entries,
            crate_deps: &crate_deps,
            rev_deps: &rev_deps,
            cfg_bits: &cfg_bits,
            ws_files: &ws_files,
            ws_fn_spans: &ws_fn_spans,
            ws_str_pool_bytes: &ws_str_pool_bytes,
            global_impls: global_impls_slice,
            impls_by_self: impls_by_self_slice,
            sym_fst_bytes: sym_fst_slice,
            sym_multi: sym_multi_slice,
            ident_hashes: &ident_hashes,
            ident_offs: &ident_offs,
            ident_postings: &ident_postings,
        },
    )?;

    Ok(report)
}

#[derive(Clone, Copy)]
struct WorldSections<'a> {
    num_ws_crates: u32,
    ws_root_off: u32,
    shards_dir_off: u32,
    crate_entries: &'a [WorldCrateEntry],
    crate_deps: &'a [WorldCrateDep],
    rev_deps: &'a [u16],
    cfg_bits: &'a [u8],
    ws_files: &'a [WsFileEntry],
    ws_fn_spans: &'a [WsFnSpan],
    ws_str_pool_bytes: &'a [u8],
    global_impls: &'a [ImplRecord],
    impls_by_self: &'a [u32],
    sym_fst_bytes: &'a [u8],
    sym_multi: &'a [u64],
    ident_hashes: &'a [u64],
    ident_offs: &'a [u32],
    ident_postings: &'a [u8],
}

fn write_world_sections(world_path: &Path, sec: WorldSections<'_>) -> io::Result<u64> {
    let WorldSections {
        num_ws_crates,
        ws_root_off,
        shards_dir_off,
        crate_entries,
        crate_deps,
        rev_deps,
        cfg_bits,
        ws_files,
        ws_fn_spans,
        ws_str_pool_bytes,
        global_impls,
        impls_by_self,
        sym_fst_bytes,
        sym_multi,
        ident_hashes,
        ident_offs,
        ident_postings,
    } = sec;
    let mut off = std::mem::size_of::<WorldHeader>();

    macro_rules! plan_slice {
        ($slice:expr) => {{
            off = align_up(off, 8);
            let start = off as u32;
            let len = bytemuck::cast_slice::<_, u8>($slice).len() as u32;
            off += len as usize;
            (start, len)
        }};
    }

    let (crates_off, crates_len) = plan_slice!(crate_entries);
    let (crate_deps_off, crate_deps_len) = plan_slice!(crate_deps);
    let (rev_deps_off, rev_deps_len) = plan_slice!(rev_deps);
    let (cfg_bits_off, cfg_bits_len) = plan_slice!(cfg_bits);

    let (ws_files_off, ws_files_len) = plan_slice!(ws_files);
    let (ws_fn_spans_off, ws_fn_spans_len) = plan_slice!(ws_fn_spans);
    let (ws_str_pool_off, ws_str_pool_len) = plan_slice!(ws_str_pool_bytes);

    let (impls_off, impls_len) = plan_slice!(global_impls);
    let (impls_by_self_off, impls_by_self_len) = plan_slice!(impls_by_self);

    let (sym_fst_off, sym_fst_len) = plan_slice!(sym_fst_bytes);
    let (sym_multi_off, sym_multi_len) = plan_slice!(sym_multi);

    let (ident_hashes_off, ident_hashes_len) = plan_slice!(ident_hashes);
    let (ident_offs_off, ident_offs_len) = plan_slice!(ident_offs);
    let (ident_postings_off, ident_postings_len) = plan_slice!(ident_postings);
    let _ = off;

    let header = WorldHeader {
        magic: WORLD_MAGIC,
        version: FORMAT_VERSION,
        flags: 0,
        num_crates: crate_entries.len() as u32,
        num_ws_crates,
        num_ws_files: ws_files.len() as u32,
        num_ws_fns: ws_fn_spans.len() as u32,
        num_global_impls: global_impls.len() as u32,
        num_ident_keys: ident_hashes.len() as u32,
        num_crate_deps: crate_deps.len() as u32,
        semantic_version: SEMANTIC_VERSION,
        ws_root_off,
        shards_dir_off,
        crates_off,
        crates_len,
        crate_deps_off,
        crate_deps_len,
        rev_deps_off,
        rev_deps_len,
        cfg_bits_off,
        cfg_bits_len,
        ws_files_off,
        ws_files_len,
        ws_fn_spans_off,
        ws_fn_spans_len,
        ws_str_pool_off,
        ws_str_pool_len,
        impls_off,
        impls_len,
        impls_by_self_off,
        impls_by_self_len,
        sym_fst_off,
        sym_fst_len,
        sym_multi_off,
        sym_multi_len,
        ident_hashes_off,
        ident_hashes_len,
        ident_offs_off,
        ident_offs_len,
        ident_postings_off,
        ident_postings_len,
    };

    let seq = WORLD_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = world_path.with_extension(format!("ridx.{}.{seq}.tmp", std::process::id()));
    let mut tmp_guard = TmpFileGuard::new(&tmp_path);
    let sections: [(&[u8], u32); 14] = [
        (bytemuck::cast_slice(crate_entries), crates_off),
        (bytemuck::cast_slice(crate_deps), crate_deps_off),
        (bytemuck::cast_slice(rev_deps), rev_deps_off),
        (bytemuck::cast_slice(cfg_bits), cfg_bits_off),
        (bytemuck::cast_slice(ws_files), ws_files_off),
        (bytemuck::cast_slice(ws_fn_spans), ws_fn_spans_off),
        (ws_str_pool_bytes, ws_str_pool_off),
        (bytemuck::cast_slice(global_impls), impls_off),
        (bytemuck::cast_slice(impls_by_self), impls_by_self_off),
        (sym_fst_bytes, sym_fst_off),
        (bytemuck::cast_slice(sym_multi), sym_multi_off),
        (bytemuck::cast_slice(ident_hashes), ident_hashes_off),
        (bytemuck::cast_slice(ident_offs), ident_offs_off),
        (ident_postings, ident_postings_off),
    ];
    let hdr_bytes = bytemuck::bytes_of(&header);

    // Overlap BLAKE3 checksum computation on a scoped thread with sequential file writes
    // (zero extra allocations; bit-identical to `HashingWriter`).
    let (write_res, hash) = std::thread::scope(|s| {
        let hash_handle = s.spawn(|| {
            const ZEROS: [u8; 8] = [0u8; 8];
            let mut hasher = blake3::Hasher::new();
            hasher.update(hdr_bytes);
            let mut pos = hdr_bytes.len();
            for &(slice, expected_off) in &sections {
                let rem = pos & 7;
                if rem != 0 {
                    let pad = 8 - rem;
                    hasher.update(&ZEROS[..pad]);
                    pos += pad;
                }
                debug_assert_eq!(pos, expected_off as usize);
                hasher.update(slice);
                pos += slice.len();
            }
            hasher.finalize()
        });

        let wres: io::Result<(File, usize)> = (|| {
            const ZEROS: [u8; 8] = [0u8; 8];
            let mut file = File::create(&tmp_path)?;
            let mut iov: Vec<IoSlice<'_>> = Vec::with_capacity(sections.len() * 2 + 1);
            iov.push(IoSlice::new(hdr_bytes));
            let mut pos = hdr_bytes.len();
            for &(slice, expected_off) in &sections {
                let rem = pos & 7;
                if rem != 0 {
                    let pad = 8 - rem;
                    iov.push(IoSlice::new(&ZEROS[..pad]));
                    pos += pad;
                }
                debug_assert_eq!(pos, expected_off as usize);
                if !slice.is_empty() {
                    iov.push(IoSlice::new(slice));
                    pos += slice.len();
                }
            }
            write_all_vectored(&mut file, &mut iov)?;
            Ok((file, pos))
        })();

        let h = hash_handle
            .join()
            .map_err(|_| io::Error::other("world checksum worker panicked"));
        (wres, h)
    });

    let (mut file, pos) = write_res?;
    let hash = hash?;
    file.write_all(hash.as_bytes())?;
    drop(file);
    let world_bytes = (pos + 32) as u64;
    publish_world_atomic(&tmp_path, world_path)?;
    tmp_guard.disarm();
    Ok(world_bytes)
}

type IdentMergeChunk = (Vec<u64>, Vec<u32>, Vec<u8>, usize);

#[derive(Clone, Copy)]
struct IdentMergeCtx<'a> {
    old_world: &'a MmapWorld,
    old_hashes: &'a [u64],
    old_to_new_file: &'a [Option<u32>],
    all_surviving_identity: bool,
    min_dirty_gfile: usize,
    max_dirty_gfile: usize,
    single_dirty_gfile: Option<usize>,
}

fn merge_ident_postings_chunk(
    ctx: IdentMergeCtx<'_>,
    old_start: usize,
    old_end: usize,
    dirty_idents: &[(u64, u64, u8)],
) -> IdentMergeChunk {
    let old_world = ctx.old_world;
    let old_hashes = ctx.old_hashes;
    let old_to_new_file = ctx.old_to_new_file;
    let all_surviving_identity = ctx.all_surviving_identity;
    let min_dirty_gfile = ctx.min_dirty_gfile;
    let max_dirty_gfile = ctx.max_dirty_gfile;
    let single_dirty_gfile = ctx.single_dirty_gfile;
    let old_cnt = old_end.saturating_sub(old_start);
    let mut ident_hashes: Vec<u64> = Vec::with_capacity(old_cnt + 16);
    let mut ident_offs: Vec<u32> = Vec::with_capacity(old_cnt + 16);
    let est_bytes = if old_cnt > 0 {
        let s0 = old_world.ident_posting_slice(old_start).as_ptr() as usize;
        let last = old_world.ident_posting_slice(old_end - 1);
        let e0 = last.as_ptr() as usize + last.len();
        e0.saturating_sub(s0) + 1024
    } else {
        1024
    };
    let mut ident_postings: Vec<u8> = Vec::with_capacity(est_bytes);
    let mut total_ident_postings = 0usize;

    let mut oi = old_start;
    let mut di = 0usize;
    let mut merged_post: Vec<(u64, u8)> = Vec::with_capacity(64);

    let decode_surviving = |slice: &[u8], out: &mut Vec<(u64, u8)>| {
        let mut pos = 0usize;
        let mut prev = 0u64;
        while pos < slice.len() {
            let b0 = slice[pos];
            let (delta, n) = if b0 < 0x80 {
                (b0 as u64, 1)
            } else {
                decode_varint(&slice[pos..])
            };
            pos += n;
            if pos >= slice.len() {
                break;
            }
            let ctx = slice[pos];
            pos += 1;
            let uid = prev + delta;
            prev = uid;
            let old_gfile = (uid >> 16) as usize;
            if let Some(Some(new_gfile)) = old_to_new_file.get(old_gfile) {
                let new_key = (u64::from(*new_gfile) << 16) | (uid & 0xFFFF);
                out.push((new_key, ctx));
            }
        }
    };

    let slice_touches_dirty = |slice: &[u8]| -> bool {
        if min_dirty_gfile > max_dirty_gfile {
            return false;
        }
        let mut pos = 0usize;
        let mut prev = 0u64;
        while pos < slice.len() {
            let b0 = slice[pos];
            let (delta, n) = if b0 < 0x80 {
                (b0 as u64, 1)
            } else {
                decode_varint(&slice[pos..])
            };
            pos += n;
            if pos >= slice.len() {
                break;
            }
            pos += 1;
            let uid = prev + delta;
            prev = uid;
            let old_gfile = (uid >> 16) as usize;
            if old_gfile > max_dirty_gfile {
                return false;
            }
            if let Some(sg) = single_dirty_gfile {
                if old_gfile == sg {
                    return true;
                }
            } else if old_gfile >= min_dirty_gfile
                && old_to_new_file.get(old_gfile).copied().flatten().is_none()
            {
                return true;
            }
        }
        false
    };

    let emit_postings = |hash: u64,
                         posts: &mut Vec<(u64, u8)>,
                         hashes: &mut Vec<u64>,
                         offs: &mut Vec<u32>,
                         buf: &mut Vec<u8>,
                         total: &mut usize| {
        if posts.is_empty() {
            return;
        }
        posts.sort_unstable_by_key(|&(k, _)| k);
        hashes.push(hash);
        offs.push(buf.len() as u32);
        let mut prev_key = 0u64;
        let mut k_i = 0usize;
        while k_i < posts.len() {
            let key = posts[k_i].0;
            let mut mask = posts[k_i].1;
            k_i += 1;
            while k_i < posts.len() && posts[k_i].0 == key {
                mask |= posts[k_i].1;
                k_i += 1;
            }
            let delta = key - prev_key;
            prev_key = key;
            encode_varint(delta, buf);
            buf.push(mask);
            *total += 1;
        }
    };

    while oi < old_end || di < dirty_idents.len() {
        let old_h_opt = if oi < old_end {
            Some(old_hashes[oi])
        } else {
            None
        };
        let new_h_opt = dirty_idents.get(di).map(|t| t.0);
        match (old_h_opt, new_h_opt) {
            (Some(oh), Some(nh)) if oh < nh => {
                let slice = old_world.ident_posting_slice(oi);
                if all_surviving_identity && !slice_touches_dirty(slice) {
                    ident_hashes.push(oh);
                    ident_offs.push(ident_postings.len() as u32);
                    ident_postings.extend_from_slice(slice);
                    oi += 1;
                    continue;
                }
                merged_post.clear();
                decode_surviving(slice, &mut merged_post);
                emit_postings(
                    oh,
                    &mut merged_post,
                    &mut ident_hashes,
                    &mut ident_offs,
                    &mut ident_postings,
                    &mut total_ident_postings,
                );
                oi += 1;
            }
            (Some(oh), None) => {
                let slice = old_world.ident_posting_slice(oi);
                if all_surviving_identity && !slice_touches_dirty(slice) {
                    ident_hashes.push(oh);
                    ident_offs.push(ident_postings.len() as u32);
                    ident_postings.extend_from_slice(slice);
                    oi += 1;
                    continue;
                }
                merged_post.clear();
                decode_surviving(slice, &mut merged_post);
                emit_postings(
                    oh,
                    &mut merged_post,
                    &mut ident_hashes,
                    &mut ident_offs,
                    &mut ident_postings,
                    &mut total_ident_postings,
                );
                oi += 1;
            }
            (Some(oh), Some(nh)) if oh == nh => {
                merged_post.clear();
                decode_surviving(old_world.ident_posting_slice(oi), &mut merged_post);
                while di < dirty_idents.len() && dirty_idents[di].0 == nh {
                    merged_post.push((dirty_idents[di].1, dirty_idents[di].2));
                    di += 1;
                }
                emit_postings(
                    oh,
                    &mut merged_post,
                    &mut ident_hashes,
                    &mut ident_offs,
                    &mut ident_postings,
                    &mut total_ident_postings,
                );
                oi += 1;
            }
            (_, Some(nh)) => {
                merged_post.clear();
                while di < dirty_idents.len() && dirty_idents[di].0 == nh {
                    merged_post.push((dirty_idents[di].1, dirty_idents[di].2));
                    di += 1;
                }
                emit_postings(
                    nh,
                    &mut merged_post,
                    &mut ident_hashes,
                    &mut ident_offs,
                    &mut ident_postings,
                    &mut total_ident_postings,
                );
            }
            (None, None) => break,
        }
    }

    (
        ident_hashes,
        ident_offs,
        ident_postings,
        total_ident_postings,
    )
}

fn merge_ident_postings_parallel(
    old_world: &MmapWorld,
    old_hashes: &[u64],
    dirty_idents: &[(u64, u64, u8)],
    old_to_new_file: &[Option<u32>],
    all_surviving_identity: bool,
) -> io::Result<IdentMergeChunk> {
    let min_dirty_gfile = old_to_new_file
        .iter()
        .position(|m| m.is_none())
        .unwrap_or(usize::MAX);
    let max_dirty_gfile = old_to_new_file
        .iter()
        .rposition(|m| m.is_none())
        .unwrap_or(0);
    let single_dirty_gfile = (min_dirty_gfile == max_dirty_gfile).then_some(min_dirty_gfile);

    let ctx = IdentMergeCtx {
        old_world,
        old_hashes,
        old_to_new_file,
        all_surviving_identity,
        min_dirty_gfile,
        max_dirty_gfile,
        single_dirty_gfile,
    };

    let n_chunks = if old_hashes.len() >= 4096 {
        std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 4))
            .unwrap_or(1)
    } else {
        1
    };
    if n_chunks <= 1 {
        let (hashes, mut offs, postings, total) =
            merge_ident_postings_chunk(ctx, 0, old_hashes.len(), dirty_idents);
        offs.push(postings.len() as u32);
        return Ok((hashes, offs, postings, total));
    }

    let step = old_hashes.len().div_ceil(n_chunks);
    let mut ranges: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(n_chunks);
    let mut prev_d = 0usize;
    for c in 0..n_chunks {
        let os = (c * step).min(old_hashes.len());
        let oe = ((c + 1) * step).min(old_hashes.len());
        let de = if c + 1 == n_chunks || oe >= old_hashes.len() {
            dirty_idents.len()
        } else {
            let split_h = old_hashes[oe];
            dirty_idents.partition_point(|&(h, _, _)| h < split_h)
        };
        ranges.push((os, oe, prev_d, de));
        prev_d = de;
    }

    let parts: Vec<IdentMergeChunk> = std::thread::scope(|s| {
        let handles: Vec<_> = ranges
            .into_iter()
            .map(|(os, oe, ds, de)| {
                let dslice = &dirty_idents[ds..de];
                s.spawn(move || merge_ident_postings_chunk(ctx, os, oe, dslice))
            })
            .collect();
        let mut out = Vec::with_capacity(handles.len());
        let mut first_err: Option<io::Error> = None;
        for h in handles {
            match h.join() {
                Ok(chunk) => out.push(chunk),
                Err(_) if first_err.is_none() => {
                    first_err = Some(io::Error::other("ident postings merge worker panicked"));
                }
                Err(_) => {}
            }
        }
        match first_err {
            Some(e) => Err(e),
            None => Ok(out),
        }
    })?;

    let total_keys: usize = parts.iter().map(|p| p.0.len()).sum();
    let total_bytes: usize = parts.iter().map(|p| p.2.len()).sum();
    let mut ident_hashes = Vec::with_capacity(total_keys);
    let mut ident_offs = Vec::with_capacity(total_keys + 1);
    let mut ident_postings = Vec::with_capacity(total_bytes);
    let mut total_ident_postings = 0usize;

    for (h, o, p, t) in parts {
        let base = ident_postings.len() as u32;
        ident_hashes.extend_from_slice(&h);
        ident_offs.extend(o.into_iter().map(|off| off + base));
        ident_postings.extend_from_slice(&p);
        total_ident_postings += t;
    }
    ident_offs.push(ident_postings.len() as u32);
    Ok((
        ident_hashes,
        ident_offs,
        ident_postings,
        total_ident_postings,
    ))
}

/// Repair cached shards where `impl dyn Trait + Send + Sync + 'static` had `self_ty_fp`
/// hashed from the trailing auto-trait (`dyn Send` / `dyn Sync` / `dyn Unpin`) instead of the
/// principal trait (`dyn Trait`). Fast-path is 3 constant u64 comparisons (zero cost on 99.99% of impls).
#[inline]
fn fixup_dyn_self_ty_fp(
    fp: u64,
    view: &ShardSliceView<'_>,
    defs: &[DefRecord],
    local_def: u32,
) -> u64 {
    if fp == 0 {
        return 0;
    }
    let dyn_send = hash64_str("dyn Send");
    let dyn_sync = hash64_str("dyn Sync");
    let dyn_unpin = hash64_str("dyn Unpin");
    if fp != dyn_send && fp != dyn_sync && fp != dyn_unpin {
        return fp;
    }
    let Some(def) = defs.get(local_def as usize) else {
        return fp;
    };
    let (_, sig) = view.def_sig(def);
    let Some(after_dyn) = sig.split("dyn ").nth(1) else {
        return fp;
    };
    let before_plus = after_dyn.split('+').next().unwrap_or("").trim();
    let before_generic = before_plus.split('<').next().unwrap_or("").trim();
    let principal = before_generic
        .rsplit("::")
        .next()
        .unwrap_or("")
        .trim_end_matches(|c: char| !c.is_ascii_alphanumeric() && c != '_');
    if !principal.is_empty() && !matches!(principal, "Send" | "Sync" | "Unpin") {
        hash64_str(&format!("dyn {principal}"))
    } else {
        fp
    }
}

fn eval_shard_cfg_bits(
    view: &ShardSliceView<'_>,
    crate_cfg: &CfgOptions,
    cfg_bits: &mut Vec<u8>,
) -> (u32, Vec<bool>) {
    let cfg_bits_off = cfg_bits.len();
    let num_cfgs = view.cfgs().len().max(1);
    let byte_len = (num_cfgs + 7) >> 3;
    cfg_bits.resize(cfg_bits_off + byte_len, 0u8);
    let mut cfg_active = vec![false; num_cfgs];
    cfg_active[0] = true;
    cfg_bits[cfg_bits_off] |= 1u8;

    for (cid, active_slot) in cfg_active.iter_mut().enumerate().skip(1) {
        let expr = view.cfg_expr(cid as u16);
        if crate_cfg.eval_str(expr) {
            *active_slot = true;
            cfg_bits[cfg_bits_off + (cid >> 3)] |= 1u8 << (cid & 7);
        }
    }
    (byte_len as u32, cfg_active)
}

fn emit_active_shard_entries(
    view: &ShardSliceView<'_>,
    crate_idx: u16,
    cfg_active: &[bool],
    dirty_fid_mask: Option<&[bool]>,
    out_impls: Option<&mut Vec<ImplRecord>>,
    out_arena: &mut Vec<u8>,
    out_syms: &mut Vec<(u32, u16, u64)>,
) {
    let files = view.files();
    let defs = view.defs();
    let rebinds = SiblingModRebinds::build(view, |cid| {
        cfg_active.get(cid as usize).copied().unwrap_or(true)
    });
    let mut def_state = vec![0u8; defs.len()];
    let mut file_state = vec![0u8; files.len()];

    if let Some(impls_out) = out_impls {
        for &rec in view.impls() {
            let r_cfg = rec.cfg_id() as usize;
            if !cfg_active.get(r_cfg).copied().unwrap_or(true) {
                continue;
            }
            let local_def = rec.local_def_id();
            if (local_def as usize) < defs.len()
                && (files
                    .get(defs[local_def as usize].file_id as usize)
                    .is_some_and(|f| (f.file_flags & FILE_FLAG_UNATTACHED) != 0)
                    || !eval_def_active(
                        local_def as usize,
                        CfgEvalCtx {
                            view,
                            files,
                            defs,
                            cfg_active,
                            rebinds: &rebinds,
                        },
                        &mut file_state,
                        &mut def_state,
                    ))
            {
                continue;
            }
            // Re-stamp `crate_idx` so CAS-reused shards carry this world's crate ID!
            let self_ty_fp = fixup_dyn_self_ty_fp(rec.self_ty_fp, view, defs, local_def);
            impls_out.push(ImplRecord {
                trait_key: rec.trait_key,
                self_ty_fp,
                impl_def_id: ImplRecord::pack_impl_def_id(crate_idx, local_def, rec.cfg_id()),
            });
        }
    }

    for (local_idx, def) in defs.iter().enumerate() {
        if let Some(mask) = dirty_fid_mask
            && !mask.get(def.file_id as usize).copied().unwrap_or(false)
        {
            continue;
        }
        let kind = unpack_kind(def.kind_flags);
        if matches!(kind, DefKind::Impl) {
            continue;
        }
        if !eval_def_active(
            local_idx,
            CfgEvalCtx {
                view,
                files,
                defs,
                cfg_active,
                rebinds: &rebinds,
            },
            &mut file_state,
            &mut def_state,
        ) {
            continue;
        }
        let name = view.def_name(def);
        if name.is_empty() || name.len() > 256 {
            continue;
        }
        let off = out_arena.len() as u32;
        out_arena.extend_from_slice(name.as_bytes());
        out_syms.push((
            off,
            name.len() as u16,
            pack_sym_target(crate_idx, local_idx as u32, kind),
        ));
    }
}

/// State encoding: 0 = unknown, 1 = visiting (cycle guard), 2 = inactive,
/// 3 = active (normal), 4 = active (via sibling outline-mod rebind).
#[derive(Clone, Copy)]
struct CfgEvalCtx<'a> {
    view: &'a ShardSliceView<'a>,
    files: &'a [ShardFileEntry],
    defs: &'a [DefRecord],
    cfg_active: &'a [bool],
    rebinds: &'a SiblingModRebinds<'a>,
}

fn eval_file_state(
    fid: usize,
    ctx: CfgEvalCtx<'_>,
    file_state: &mut [u8],
    def_state: &mut [u8],
) -> u8 {
    let CfgEvalCtx {
        view,
        files,
        defs,
        cfg_active,
        rebinds,
    } = ctx;
    match file_state[fid] {
        st @ (2..=4) => return st,
        1 => return 3, // cycle guard
        _ => {}
    }
    file_state[fid] = 1;
    let f = &files[fid];
    let eff_pmod = rebinds.remap(f.parent_mod_def);
    let direct_rebind = eff_pmod != f.parent_mod_def;
    let pmod_st = if eff_pmod != u32::MAX && (eff_pmod as usize) < defs.len() {
        eval_def_state(eff_pmod as usize, ctx, file_state, def_state)
    } else {
        3
    };
    if pmod_st == 2 {
        file_state[fid] = 2;
        return 2;
    }
    let inherited_rebind = direct_rebind || pmod_st == 4;
    let f_cfg = (f.file_flags >> 16) as usize;
    let cfg_ok = cfg_active.get(f_cfg).copied().unwrap_or(true)
        || (inherited_rebind && rebinds.file_cfg_active_after_rebind(view.cfg_expr(f_cfg as u16)));
    let st = if !cfg_ok {
        2
    } else if inherited_rebind {
        4
    } else {
        3
    };
    file_state[fid] = st;
    st
}

fn eval_def_state(
    did: usize,
    ctx: CfgEvalCtx<'_>,
    file_state: &mut [u8],
    def_state: &mut [u8],
) -> u8 {
    let CfgEvalCtx {
        view,
        files,
        defs,
        cfg_active,
        rebinds,
    } = ctx;
    match def_state[did] {
        st @ (2..=4) => return st,
        1 => return 3, // cycle guard
        _ => {}
    }
    def_state[did] = 1;
    let d = &defs[did];
    let (d_cfg, _) = view.def_sig(d);
    if !cfg_active.get(d_cfg as usize).copied().unwrap_or(true) {
        def_state[did] = 2;
        return 2;
    }
    let mut inherited_rebind = false;
    if (d.file_id as usize) < files.len() {
        let fst = eval_file_state(d.file_id as usize, ctx, file_state, def_state);
        if fst == 2 {
            def_state[did] = 2;
            return 2;
        }
        inherited_rebind |= fst == 4;
    }
    let eff_parent = rebinds.remap(d.parent_def);
    if eff_parent != u32::MAX && (eff_parent as usize) < defs.len() {
        let pst = eval_def_state(eff_parent as usize, ctx, file_state, def_state);
        if pst == 2 {
            def_state[did] = 2;
            return 2;
        }
        inherited_rebind |= pst == 4 || eff_parent != d.parent_def;
    }
    let st = if inherited_rebind { 4 } else { 3 };
    def_state[did] = st;
    st
}

fn eval_def_active(
    did: usize,
    ctx: CfgEvalCtx<'_>,
    file_state: &mut [u8],
    def_state: &mut [u8],
) -> bool {
    eval_def_state(did, ctx, file_state, def_state) >= 3
}

// ============================================================================
// Persistent Copy-on-Write (COW) FST Patcher (100% compatible with `fst 0.4.7` v3)
// ============================================================================

const FST_V3_VERSION: u64 = 3;
const FST_EMPTY_ADDRESS: CompiledAddr = 0;
const FST_TRANS_INDEX_THRESHOLD: usize = 32;
/// Minimum FST key count before preferring COW patching over a full `MapBuilder` rebuild.
/// Tiny workspaces (< 4K keys) rebuild from scratch in < 0.3 ms with minimal FST byte size.
const FST_COW_MIN_KEYS: usize = 4_096;

/// Compute the exact Snappy-masked CRC32C (Castagnoli) checksum matching `fst-0.4.7`'s `Fst::verify()`.
fn fst_crc32c_masked(data: &[u8]) -> u32 {
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("crc") {
        // SAFETY: Runtime feature check confirmed ARMv8 CRC32C instructions are supported.
        let sum = unsafe { fst_crc32c_aarch64(data) };
        return sum.rotate_right(15).wrapping_add(0xA282_EAD8);
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("sse4.2") {
        // SAFETY: Runtime feature check confirmed SSE4.2 CRC32C instructions are supported.
        let sum = unsafe { fst_crc32c_x86_64(data) };
        return sum.rotate_right(15).wrapping_add(0xA282_EAD8);
    }
    fst_crc32c_masked_sw(data)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "crc")]
unsafe fn fst_crc32c_aarch64(data: &[u8]) -> u32 {
    use std::arch::aarch64::{__crc32cb, __crc32cd, __crc32cw};
    let mut crc = !0u32;
    let (chunks8, rem8) = data.as_chunks::<8>();
    for ch in chunks8 {
        crc = __crc32cd(crc, u64::from_le_bytes(*ch));
    }
    let (chunks4, rem4) = rem8.as_chunks::<4>();
    for ch in chunks4 {
        crc = __crc32cw(crc, u32::from_le_bytes(*ch));
    }
    for &b in rem4 {
        crc = __crc32cb(crc, b);
    }
    !crc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn fst_crc32c_x86_64(data: &[u8]) -> u32 {
    use std::arch::x86_64::{_mm_crc32_u8, _mm_crc32_u64};
    let mut crc = !0u64;
    let (chunks8, rem8) = data.as_chunks::<8>();
    for ch in chunks8 {
        crc = _mm_crc32_u64(crc, u64::from_le_bytes(*ch));
    }
    let mut crc32 = crc as u32;
    for &b in rem8 {
        crc32 = _mm_crc32_u8(crc32, b);
    }
    !crc32
}

fn fst_crc32c_masked_sw(data: &[u8]) -> u32 {
    const fn build_table() -> [u32; 256] {
        let mut table = [0u32; 256];
        let mut i = 0usize;
        while i < 256 {
            let mut crc = i as u32;
            let mut j = 0;
            while j < 8 {
                if (crc & 1) != 0 {
                    crc = (crc >> 1) ^ 0x82F6_3B78;
                } else {
                    crc >>= 1;
                }
                j += 1;
            }
            table[i] = crc;
            i += 1;
        }
        table
    }
    const fn build_table4(t0: &[u32; 256]) -> [[u32; 256]; 4] {
        let mut t = [[0u32; 256]; 4];
        let mut i = 0usize;
        while i < 256 {
            t[0][i] = t0[i];
            i += 1;
        }
        let mut k = 1usize;
        while k < 4 {
            let mut i = 0usize;
            while i < 256 {
                let prev = t[k - 1][i];
                t[k][i] = (prev >> 8) ^ t0[(prev & 0xFF) as usize];
                i += 1;
            }
            k += 1;
        }
        t
    }
    static T0: [u32; 256] = build_table();
    static T4: [[u32; 256]; 4] = build_table4(&T0);

    let mut crc = !0u32;
    let (chunks, rem) = data.as_chunks::<4>();
    for ch in chunks {
        crc ^= u32::from_le_bytes(*ch);
        crc = T4[3][(crc & 0xFF) as usize]
            ^ T4[2][((crc >> 8) & 0xFF) as usize]
            ^ T4[1][((crc >> 16) & 0xFF) as usize]
            ^ T4[0][((crc >> 24) & 0xFF) as usize];
    }
    for &b in rem {
        crc = T0[((crc as u8) ^ b) as usize] ^ (crc >> 8);
    }
    let sum = !crc;
    sum.rotate_right(15).wrapping_add(0xA282_EAD8)
}

#[inline]
fn fst_pack_size(n: u64) -> u8 {
    if n < (1u64 << 8) {
        1
    } else if n < (1u64 << 16) {
        2
    } else if n < (1u64 << 24) {
        3
    } else if n < (1u64 << 32) {
        4
    } else if n < (1u64 << 40) {
        5
    } else if n < (1u64 << 48) {
        6
    } else if n < (1u64 << 56) {
        7
    } else {
        8
    }
}

#[inline]
fn fst_push_packed_uint(buf: &mut Vec<u8>, mut n: u64, nbytes: u8) {
    for _ in 0..nbytes {
        buf.push(n as u8);
        n >>= 8;
    }
}

/// Compile one FST node onto `buf` (100% compatible with `fst-0.4.7` v3), selecting the compact
/// `StateOneTransNext` (2 bytes) and `StateOneTrans` encodings for single-transition chain nodes
/// and falling back to `StateAnyTrans` for branching or final states.
fn fst_compile_node(
    buf: &mut Vec<u8>,
    is_final: bool,
    final_output: u64,
    trans: &[(u8, u64, CompiledAddr)],
) -> CompiledAddr {
    debug_assert!(trans.len() <= 256);
    if is_final && trans.is_empty() && final_output == 0 {
        return FST_EMPTY_ADDRESS;
    }

    if !is_final && trans.len() == 1 {
        let (inp, out, child_addr) = trans[0];
        let start_addr = buf.len();
        // `StateOneTransNext`: 2-byte encoding when pointing directly at the immediately
        // preceding node with zero output (covers the vast majority of deep COW trie chains!).
        if out == 0 && start_addr > 0 && child_addr == start_addr - 1 {
            buf.push(inp);
            buf.push(0b1100_0000);
            return buf.len() - 1;
        }
        // `StateOneTrans`: compact 1-transition encoding for non-adjacent / non-zero output.
        let osize = if out == 0 { 0 } else { fst_pack_size(out) };
        let delta = if child_addr == FST_EMPTY_ADDRESS {
            0u64
        } else {
            (start_addr - child_addr) as u64
        };
        let tsize = fst_pack_size(delta);
        if osize > 0 {
            fst_push_packed_uint(buf, out, osize);
        }
        fst_push_packed_uint(buf, delta, tsize);
        buf.push((tsize << 4) | osize);
        buf.push(inp);
        buf.push(0b1000_0000);
        return buf.len() - 1;
    }

    fst_compile_any_trans(buf, is_final, final_output, trans)
}

/// Compile one FST node in `StateAnyTrans` format onto `buf` (100% compatible with `fst-0.4.7`).
/// Returns the `CompiledAddr` (`buf.len() - 1`) of the newly written node.
fn fst_compile_any_trans(
    buf: &mut Vec<u8>,
    is_final: bool,
    final_output: u64,
    trans: &[(u8, u64, CompiledAddr)],
) -> CompiledAddr {
    debug_assert!(trans.len() <= 256);
    if is_final && trans.is_empty() && final_output == 0 {
        return FST_EMPTY_ADDRESS;
    }

    let start_addr = buf.len();
    let mut tsize = 0u8;
    let mut osize = fst_pack_size(final_output);
    let mut any_outs = final_output != 0;
    for &(_, out, child_addr) in trans {
        let delta = if child_addr == FST_EMPTY_ADDRESS {
            0u64
        } else {
            (start_addr - child_addr) as u64
        };
        tsize = tsize.max(fst_pack_size(delta));
        osize = osize.max(fst_pack_size(out));
        any_outs |= out != 0;
    }

    let pack_sizes = (tsize << 4) | if any_outs { osize } else { 0 };
    let ntrans = trans.len();
    let mut state_byte: u8 = 0;
    if is_final {
        state_byte |= 0b0100_0000;
    }
    let inline_ntrans = ntrans > 0 && ntrans <= 63;
    if inline_ntrans {
        state_byte |= ntrans as u8;
    }

    if any_outs {
        if is_final {
            fst_push_packed_uint(buf, final_output, osize);
        }
        for &(_, out, _) in trans.iter().rev() {
            fst_push_packed_uint(buf, out, osize);
        }
    }
    for &(_, _, child_addr) in trans.iter().rev() {
        let delta = if child_addr == FST_EMPTY_ADDRESS {
            0u64
        } else {
            (start_addr - child_addr) as u64
        };
        fst_push_packed_uint(buf, delta, tsize);
    }
    for &(inp, _, _) in trans.iter().rev() {
        buf.push(inp);
    }
    if ntrans > FST_TRANS_INDEX_THRESHOLD {
        let mut index = [255u8; 256];
        for (i, &(inp, _, _)) in trans.iter().enumerate() {
            index[inp as usize] = i as u8;
        }
        buf.extend_from_slice(&index);
    }
    buf.push(pack_sizes);
    if !inline_ntrans {
        if ntrans == 256 {
            buf.push(1);
        } else {
            buf.push(ntrans as u8);
        }
    }
    buf.push(state_byte);
    buf.len() - 1
}

struct CowPatchState<'a> {
    old_raw: &'a RawFst<&'a [u8]>,
    old_multi: &'a [u64],
    dirty_crate_mask: &'a [bool],
    exact_diff_only: bool,
    buf: Vec<u8>,
    new_multi: Vec<u64>,
    multi_cloned: bool,
    scratch: Vec<u64>,
    len_delta: isize,
    trans_pool: Vec<Vec<(u8, u64, CompiledAddr)>>,
}

impl CowPatchState<'_> {
    fn merge_leaf(
        &mut self,
        old_val: Option<u64>,
        old_slice: &[(u32, u16, u64)],
        new_slice: &[(u32, u16, u64)],
    ) -> Option<u64> {
        self.scratch.clear();
        let exact_diff_only = self.exact_diff_only;
        let dirty_crate_mask = self.dirty_crate_mask;
        let keep_old = |p: u64| -> bool {
            if exact_diff_only {
                !old_slice.iter().any(|&(_, _, op)| op == p)
            } else {
                let (cid, _, _) = unpack_sym_target(p);
                !dirty_crate_mask.get(cid as usize).copied().unwrap_or(false)
            }
        };
        if let Some(v) = old_val {
            if (v & (1u64 << 63)) == 0 {
                if keep_old(v) {
                    self.scratch.push(v);
                }
            } else {
                let off = ((v >> 24) & 0x7FFF_FFFF) as usize;
                let count = (v & 0xFF_FFFF) as usize;
                let end = (off + count).min(self.old_multi.len());
                for &p in &self.old_multi[off..end] {
                    if keep_old(p) {
                        self.scratch.push(p);
                    }
                }
            }
        }
        for &(_, _, p) in new_slice {
            self.scratch.push(p);
        }
        if self.scratch.is_empty() {
            return None;
        }
        self.scratch.sort_unstable();
        self.scratch.dedup();
        if self.scratch.len() == 1 {
            return Some(self.scratch[0]);
        }
        if !self.multi_cloned {
            self.new_multi.reserve(self.old_multi.len() + 256);
            self.new_multi.extend_from_slice(self.old_multi);
            self.multi_cloned = true;
        }
        let multi_off = self.new_multi.len() as u64;
        self.new_multi.extend_from_slice(&self.scratch);
        Some(
            (1u64 << 63)
                | ((multi_off & 0x7FFF_FFFF) << 24)
                | ((self.scratch.len() as u64).min(0xFF_FFFF)),
        )
    }
}

/// Recursively patch `old_raw` by copy-on-write for sorted `updates` sharing prefix `0..depth`,
/// merging each changed key directly against its leaf value in a single trie traversal (zero
/// redundant `old_raw.get(key)` walks!).
///
/// Invariant: for every untouched key `K`, its path output sum is strictly preserved because
/// `prefix_out` accumulated along the rewritten ancestor chain is pushed onto every untouched
/// sibling transition (`prefix_out + old_t.out`), while rewritten transitions carry `out = 0`.
type CowSymUpdate<'a> = (&'a [u8], &'a [(u32, u16, u64)], &'a [(u32, u16, u64)]);

fn cow_patch_fst_node(
    st: &mut CowPatchState<'_>,
    old_addr: Option<CompiledAddr>,
    prefix_out: u64,
    depth: usize,
    updates: &[CowSymUpdate<'_>],
) -> Option<CompiledAddr> {
    let old_node = old_addr.map(|a| st.old_raw.node(a));
    let mut is_final = old_node.is_some_and(|n| n.is_final());
    let mut final_output = if is_final {
        prefix_out + old_node.unwrap().final_output().value()
    } else {
        0
    };

    let mut rest = updates;
    if let Some(&(k, old_slice, new_slice)) = rest.first()
        && k.len() == depth
    {
        let merged = st.merge_leaf(is_final.then_some(final_output), old_slice, new_slice);
        match (is_final, merged) {
            (false, Some(v)) => {
                st.len_delta += 1;
                is_final = true;
                final_output = v;
            }
            (true, Some(v)) => {
                final_output = v;
            }
            (true, None) => {
                st.len_delta -= 1;
                is_final = false;
                final_output = 0;
            }
            (false, None) => {}
        }
        rest = &rest[1..];
    }

    let mut new_trans = st.trans_pool.pop().unwrap_or_default();
    new_trans.clear();
    let old_ntrans = old_node.map_or(0, |n| n.len());
    let mut oi = 0usize;
    let mut ui = 0usize;

    while oi < old_ntrans || ui < rest.len() {
        let old_t_opt = if oi < old_ntrans {
            Some(old_node.unwrap().transition(oi))
        } else {
            None
        };
        let upd_byte_opt = rest.get(ui).map(|(k, _, _)| k[depth]);

        match (old_t_opt, upd_byte_opt) {
            (Some(ot), Some(ub)) if ot.inp < ub => {
                new_trans.push((ot.inp, prefix_out + ot.out.value(), ot.addr));
                oi += 1;
            }
            (Some(ot), None) => {
                new_trans.push((ot.inp, prefix_out + ot.out.value(), ot.addr));
                oi += 1;
            }
            (Some(ot), Some(ub)) if ot.inp == ub => {
                let start = ui;
                while ui < rest.len() && rest[ui].0[depth] == ub {
                    ui += 1;
                }
                if let Some(child_addr) = cow_patch_fst_node(
                    st,
                    Some(ot.addr),
                    prefix_out + ot.out.value(),
                    depth + 1,
                    &rest[start..ui],
                ) {
                    new_trans.push((ub, 0, child_addr));
                }
                oi += 1;
            }
            (_, Some(ub)) => {
                let start = ui;
                while ui < rest.len() && rest[ui].0[depth] == ub {
                    ui += 1;
                }
                if let Some(child_addr) =
                    cow_patch_fst_node(st, None, 0, depth + 1, &rest[start..ui])
                {
                    new_trans.push((ub, 0, child_addr));
                }
            }
            (None, None) => break,
        }
    }

    let res = if !is_final && new_trans.is_empty() {
        None
    } else {
        Some(fst_compile_node(
            &mut st.buf,
            is_final,
            final_output,
            &new_trans,
        ))
    };
    new_trans.clear();
    st.trans_pool.push(new_trans);
    res
}

fn can_cow_patch_sym_fst(old_fst_bytes: &[u8], old_multi: &[u64]) -> bool {
    if old_fst_bytes.len() < 36 {
        return false;
    }
    let Ok(ver_bytes) = old_fst_bytes[0..8].try_into() else {
        return false;
    };
    if u64::from_le_bytes(ver_bytes) != FST_V3_VERSION {
        return false;
    }
    let Ok(old_raw) = RawFst::new(old_fst_bytes) else {
        return false;
    };
    let old_key_count = old_raw.len();
    if old_key_count < FST_COW_MIN_KEYS || old_key_count == 0 {
        return false;
    }
    let max_fst_bytes = (old_key_count.saturating_mul(128)).max(1024 * 1024);
    let max_multi_len = old_key_count.saturating_mul(4).saturating_add(65_536);
    old_fst_bytes.len() <= max_fst_bytes && old_multi.len() <= max_multi_len
}

#[derive(Clone, Copy)]
struct CowFstPatchReq<'a> {
    old_fst_bytes: &'a [u8],
    old_multi: &'a [u64],
    dirty_crate_mask: &'a [bool],
    exact_diff_only: bool,
    dirty_old_arena: &'a [u8],
    dirty_old_syms: &'a [(u32, u16, u64)],
    dirty_new_arena: &'a [u8],
    dirty_new_syms: &'a [(u32, u16, u64)],
}

fn try_cow_patch_sym_fst(req: CowFstPatchReq<'_>) -> Option<(Vec<u8>, Vec<u64>)> {
    try_cow_patch_sym_fst_with_min_keys(req, FST_COW_MIN_KEYS)
}

fn try_cow_patch_sym_fst_with_min_keys(
    req: CowFstPatchReq<'_>,
    min_keys: usize,
) -> Option<(Vec<u8>, Vec<u64>)> {
    let CowFstPatchReq {
        old_fst_bytes,
        old_multi,
        dirty_crate_mask,
        exact_diff_only,
        dirty_old_arena,
        dirty_old_syms,
        dirty_new_arena,
        dirty_new_syms,
    } = req;
    if old_fst_bytes.len() < 36 {
        return None;
    }
    let ver = u64::from_le_bytes(old_fst_bytes[0..8].try_into().ok()?);
    if ver != FST_V3_VERSION {
        return None;
    }
    let old_raw = RawFst::new(old_fst_bytes).ok()?;
    let old_key_count = old_raw.len();
    if old_key_count < min_keys || old_key_count == 0 {
        return None;
    }
    // Bounded compaction policy: fall back to clean full `MapBuilder` compaction if the
    // appended COW FST or `sym_multi` has grown beyond budget (keeps disk/RAM strictly bounded;
    // untouched dead COW pages in the mmap'd FST are never faulted into physical RAM).
    let max_fst_bytes = (old_key_count.saturating_mul(128)).max(1024 * 1024);
    if old_fst_bytes.len() > max_fst_bytes {
        return None;
    }
    let max_multi_len = old_key_count.saturating_mul(4).saturating_add(65_536);
    if old_multi.len() > max_multi_len {
        return None;
    }

    // Build sorted list of ONLY genuinely changed keys (`old_dirty_targets != new_dirty_targets`).
    let mut updates: Vec<CowSymUpdate<'_>> = Vec::with_capacity(256);

    let mut oi = 0usize;
    let mut ni = 0usize;

    while oi < dirty_old_syms.len() || ni < dirty_new_syms.len() {
        let ok_opt = dirty_old_syms
            .get(oi)
            .map(|&(o, l, _)| &dirty_old_arena[o as usize..o as usize + l as usize]);
        let nk_opt = dirty_new_syms
            .get(ni)
            .map(|&(o, l, _)| &dirty_new_arena[o as usize..o as usize + l as usize]);

        match (ok_opt, nk_opt) {
            (Some(ok), Some(nk)) if ok < nk => {
                let o_start = oi;
                while oi < dirty_old_syms.len() {
                    let (o, l, _) = dirty_old_syms[oi];
                    if &dirty_old_arena[o as usize..o as usize + l as usize] != ok {
                        break;
                    }
                    oi += 1;
                }
                updates.push((ok, &dirty_old_syms[o_start..oi], &[]));
            }
            (Some(ok), None) => {
                let o_start = oi;
                while oi < dirty_old_syms.len() {
                    let (o, l, _) = dirty_old_syms[oi];
                    if &dirty_old_arena[o as usize..o as usize + l as usize] != ok {
                        break;
                    }
                    oi += 1;
                }
                updates.push((ok, &dirty_old_syms[o_start..oi], &[]));
            }
            (Some(ok), Some(nk)) if ok == nk => {
                let o_start = oi;
                while oi < dirty_old_syms.len() {
                    let (o, l, _) = dirty_old_syms[oi];
                    if &dirty_old_arena[o as usize..o as usize + l as usize] != ok {
                        break;
                    }
                    oi += 1;
                }
                let n_start = ni;
                while ni < dirty_new_syms.len() {
                    let (o, l, _) = dirty_new_syms[ni];
                    if &dirty_new_arena[o as usize..o as usize + l as usize] != nk {
                        break;
                    }
                    ni += 1;
                }
                let same = (oi - o_start) == (ni - n_start)
                    && dirty_old_syms[o_start..oi]
                        .iter()
                        .zip(&dirty_new_syms[n_start..ni])
                        .all(|(a, b)| a.2 == b.2);
                if !same {
                    updates.push((
                        nk,
                        &dirty_old_syms[o_start..oi],
                        &dirty_new_syms[n_start..ni],
                    ));
                }
            }
            (_, Some(nk)) => {
                let n_start = ni;
                while ni < dirty_new_syms.len() {
                    let (o, l, _) = dirty_new_syms[ni];
                    if &dirty_new_arena[o as usize..o as usize + l as usize] != nk {
                        break;
                    }
                    ni += 1;
                }
                updates.push((nk, &[], &dirty_new_syms[n_start..ni]));
            }
            (None, None) => break,
        }
    }

    if updates.is_empty() {
        return Some((old_fst_bytes.to_vec(), old_multi.to_vec()));
    }
    // If too many keys changed simultaneously, full `MapBuilder` compaction is cleaner.
    if updates.len() > 6_000 {
        return None;
    }

    let base_end = old_fst_bytes.len() - 20;
    let mut buf = Vec::with_capacity(base_end + updates.len() * 48 + 64);
    buf.extend_from_slice(&old_fst_bytes[..base_end]);

    let old_root_addr = old_raw.root().addr();
    let mut st = CowPatchState {
        old_raw: &old_raw,
        old_multi,
        dirty_crate_mask,
        exact_diff_only,
        buf,
        new_multi: Vec::new(),
        multi_cloned: false,
        scratch: Vec::with_capacity(16),
        len_delta: 0,
        trans_pool: Vec::with_capacity(64),
    };
    let new_root_addr = cow_patch_fst_node(&mut st, Some(old_root_addr), 0, 0, &updates)?;

    let new_len = (old_key_count as isize + st.len_delta) as u64;
    st.buf.extend_from_slice(&new_len.to_le_bytes());
    st.buf
        .extend_from_slice(&(new_root_addr as u64).to_le_bytes());
    let masked_crc = fst_crc32c_masked(&st.buf);
    st.buf.extend_from_slice(&masked_crc.to_le_bytes());

    if st.buf.len() > max_fst_bytes {
        return None;
    }
    debug_assert!(
        RawFst::new(st.buf.as_slice())
            .and_then(|f| f.verify())
            .is_ok(),
        "COW-patched SymbolFST failed fst::Fst::verify()"
    );

    let out_multi = if st.multi_cloned {
        st.new_multi
    } else {
        old_multi.to_vec()
    };
    Some((st.buf, out_multi))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn decode_targets(val: u64, multi: &[u64]) -> Vec<u64> {
        if (val & (1u64 << 63)) == 0 {
            vec![val]
        } else {
            let off = ((val >> 24) & 0x7FFF_FFFF) as usize;
            let cnt = (val & 0xFF_FFFF) as usize;
            multi[off..off + cnt].to_vec()
        }
    }

    fn build_reference_fst(model: &BTreeMap<Vec<u8>, Vec<u64>>) -> (Vec<u8>, Vec<u64>) {
        let mut builder = MapBuilder::memory();
        let mut multi = Vec::new();
        for (k, targets) in model {
            if targets.is_empty() {
                continue;
            }
            let val = if targets.len() == 1 {
                targets[0]
            } else {
                let off = multi.len() as u64;
                multi.extend_from_slice(targets);
                (1u64 << 63) | ((off & 0x7FFF_FFFF) << 24) | ((targets.len() as u64).min(0xFF_FFFF))
            };
            builder.insert(k, val).unwrap();
        }
        (builder.into_inner().unwrap(), multi)
    }

    fn pack_arena(items: &[(&str, u64)]) -> (Vec<u8>, Vec<(u32, u16, u64)>) {
        let mut arena = Vec::new();
        let mut syms = Vec::with_capacity(items.len());
        for &(name, p) in items {
            let off = arena.len() as u32;
            arena.extend_from_slice(name.as_bytes());
            syms.push((off, name.len() as u16, p));
        }
        syms.sort_unstable_by(|a, b| {
            let sa = &arena[a.0 as usize..a.0 as usize + a.1 as usize];
            let sb = &arena[b.0 as usize..b.0 as usize + b.1 as usize];
            sa.cmp(sb).then_with(|| a.2.cmp(&b.2))
        });
        (arena, syms)
    }

    #[test]
    fn fst_crc32c_hw_matches_software_for_all_lengths() {
        let mut buf = Vec::with_capacity(257);
        for len in 0..=257 {
            assert_eq!(
                fst_crc32c_masked(&buf),
                fst_crc32c_masked_sw(&buf),
                "CRC32C mismatch at len={len}"
            );
            buf.push(((len * 131 + 17) & 0xFF) as u8);
        }
    }

    #[test]
    fn cow_patch_sym_fst_matches_full_rebuild_across_16_rounds() {
        // Crate 0 = dirty workspace crate; crates 1..=3 = untouched external/sysroot crates.
        let mut model: BTreeMap<Vec<u8>, Vec<u64>> = BTreeMap::new();
        // Add > 40 single-char prefixes under "fan_" to exercise >32-transition index tables!
        for b in b'0'..=b'z' {
            let key = format!("fan_{}_ext", b as char);
            let p = pack_sym_target(1, b as u32, DefKind::Struct);
            model.entry(key.into_bytes()).or_default().push(p);
        }
        // Add 300 untouched external keys + shared keys with crate 0.
        for i in 0u32..300 {
            let k1 = format!("ext_sym_{i:04}");
            model
                .entry(k1.into_bytes())
                .or_default()
                .push(pack_sym_target(1 + (i % 3) as u16, i, DefKind::Fn));
            if i % 5 == 0 {
                let shared = format!("shared_{i:04}");
                model
                    .entry(shared.into_bytes())
                    .or_default()
                    .push(pack_sym_target(2, i, DefKind::Trait));
            }
        }
        let mut ws_syms: Vec<(String, u64)> = Vec::new();
        for i in 0u32..80 {
            let name = if i % 4 == 0 {
                format!("shared_{:04}", i * 5)
            } else {
                format!("ws_item_{i:03}")
            };
            let p = pack_sym_target(0, i, DefKind::Fn);
            ws_syms.push((name.clone(), p));
            model.entry(name.into_bytes()).or_default().push(p);
        }
        for targets in model.values_mut() {
            targets.sort_unstable();
            targets.dedup();
        }

        let (mut cur_fst, mut cur_multi) = build_reference_fst(&model);
        let dirty_mask = [true, false, false, false];

        for round in 0u32..16 {
            let old_pairs: Vec<(&str, u64)> =
                ws_syms.iter().map(|(s, p)| (s.as_str(), *p)).collect();
            let (old_arena, old_packed) = pack_arena(&old_pairs);

            // Mutate crate 0 symbols: delete some, rename/add new ones (including fan-out keys),
            // shift local_def_ids, and toggle shared multi-target <-> single-target keys!
            let mut next_ws: Vec<(String, u64)> = Vec::new();
            for i in 0u32..80 {
                if (i + round) % 7 == 0 {
                    continue; // delete
                }
                let name = if i % 4 == 0 {
                    format!("shared_{:04}", i * 5)
                } else {
                    format!("ws_item_{i:03}")
                };
                let p = pack_sym_target(0, i + round * 3, DefKind::Fn);
                next_ws.push((name, p));
            }
            // Add fresh keys & fan-out keys under "fan_"
            for j in 0u32..12 {
                next_ws.push((
                    format!("new_r{round}_{j}"),
                    pack_sym_target(0, 1000 + round * 20 + j, DefKind::Struct),
                ));
            }
            next_ws.push((
                format!("fan_!_r{round}"),
                pack_sym_target(0, 5000 + round, DefKind::Const),
            ));

            let new_pairs: Vec<(&str, u64)> =
                next_ws.iter().map(|(s, p)| (s.as_str(), *p)).collect();
            let (new_arena, new_packed) = pack_arena(&new_pairs);

            // Update ground-truth model
            for targets in model.values_mut() {
                targets.retain(|&p| unpack_sym_target(p).0 != 0);
            }
            model.retain(|_, v| !v.is_empty());
            for (name, p) in &next_ws {
                let entry = model.entry(name.as_bytes().to_vec()).or_default();
                entry.push(*p);
                entry.sort_unstable();
                entry.dedup();
            }

            let patched = try_cow_patch_sym_fst_with_min_keys(
                CowFstPatchReq {
                    old_fst_bytes: &cur_fst,
                    old_multi: &cur_multi,
                    dirty_crate_mask: &dirty_mask,
                    exact_diff_only: false,
                    dirty_old_arena: &old_arena,
                    dirty_old_syms: &old_packed,
                    dirty_new_arena: &new_arena,
                    dirty_new_syms: &new_packed,
                },
                1,
            );
            let (next_fst, next_multi) = patched.expect("COW patch should succeed within budget");

            // Verify CRC32C + structural validity via fst's own verifier
            let raw = RawFst::new(next_fst.as_slice()).expect("valid patched FST");
            raw.verify().expect("patched FST CRC32C verify");
            assert_eq!(raw.len(), model.len(), "round {round} key count mismatch");

            // Exhaustive stream comparison against ground-truth BTreeMap
            let mut stream = raw.stream();
            let mut seen = 0usize;
            for (exp_k, exp_targets) in &model {
                let (got_k, got_out) = stream.next().expect("missing key in patched FST");
                assert_eq!(got_k, exp_k.as_slice(), "round {round} key order mismatch");
                let got_targets = decode_targets(got_out.value(), &next_multi);
                assert_eq!(
                    &got_targets,
                    exp_targets,
                    "round {round} target mismatch for {:?}",
                    String::from_utf8_lossy(exp_k)
                );
                seen += 1;
            }
            assert!(stream.next().is_none(), "extra keys in patched FST");
            assert_eq!(seen, model.len());

            cur_fst = next_fst;
            cur_multi = next_multi;
            ws_syms = next_ws;
        }
    }

    #[test]
    fn cow_patch_sym_fst_exact_diff_preserves_same_crate_unchanged_file_collisions() {
        // Crate 0 has an unchanged file (def ids 0..10) and a dirty file (def ids 100..110)
        // sharing the EXACT same symbol names (`dup_fn`, `removed_from_dirty_only`, `shared_ext`).
        let mut model: BTreeMap<Vec<u8>, Vec<u64>> = BTreeMap::new();
        let unchanged_dup = pack_sym_target(0, 1, DefKind::Fn);
        let unchanged_only_keep = pack_sym_target(0, 2, DefKind::Struct);
        let dirty_old_dup = pack_sym_target(0, 101, DefKind::Fn);
        let dirty_old_rm = pack_sym_target(0, 102, DefKind::Fn);
        let ext_shared = pack_sym_target(1, 50, DefKind::Fn);

        model.insert(b"dup_fn".to_vec(), vec![unchanged_dup, dirty_old_dup]);
        model.insert(
            b"removed_from_dirty_only".to_vec(),
            vec![unchanged_only_keep, dirty_old_rm],
        );
        model.insert(
            b"shared_ext".to_vec(),
            vec![unchanged_dup, dirty_old_dup, ext_shared],
        );
        model.insert(b"dirty_sole".to_vec(), vec![dirty_old_rm]);
        for v in model.values_mut() {
            v.sort_unstable();
        }
        let (old_fst, old_multi) = build_reference_fst(&model);
        let dirty_mask = [true, false];

        // Dirty file changes: `dup_fn` shifts def id 101 -> 105; `removed_from_dirty_only` is
        // deleted from dirty file (must preserve unchanged_only_keep!); `dirty_sole` is deleted
        // completely; `brand_new` is added.
        let dirty_new_dup = pack_sym_target(0, 105, DefKind::Fn);
        let dirty_brand_new = pack_sym_target(0, 106, DefKind::Const);
        let (old_arena, old_packed) = pack_arena(&[
            ("dup_fn", dirty_old_dup),
            ("removed_from_dirty_only", dirty_old_rm),
            ("shared_ext", dirty_old_dup),
            ("dirty_sole", dirty_old_rm),
        ]);
        let (new_arena, new_packed) = pack_arena(&[
            ("dup_fn", dirty_new_dup),
            ("shared_ext", dirty_new_dup),
            ("brand_new", dirty_brand_new),
        ]);

        let (patched_fst, patched_multi) = try_cow_patch_sym_fst_with_min_keys(
            CowFstPatchReq {
                old_fst_bytes: &old_fst,
                old_multi: &old_multi,
                dirty_crate_mask: &dirty_mask,
                exact_diff_only: true,
                dirty_old_arena: &old_arena,
                dirty_old_syms: &old_packed,
                dirty_new_arena: &new_arena,
                dirty_new_syms: &new_packed,
            },
            1,
        )
        .expect("exact-diff COW patch should succeed");

        let raw = RawFst::new(patched_fst.as_slice()).expect("valid patched FST");
        raw.verify().expect("CRC32C verify");
        let get = |k: &str| {
            raw.get(k.as_bytes())
                .map(|o| decode_targets(o.value(), &patched_multi))
        };
        assert_eq!(get("dup_fn"), Some(vec![unchanged_dup, dirty_new_dup]));
        assert_eq!(
            get("removed_from_dirty_only"),
            Some(vec![unchanged_only_keep])
        );
        assert_eq!(
            get("shared_ext"),
            Some(vec![unchanged_dup, dirty_new_dup, ext_shared])
        );
        assert_eq!(get("dirty_sole"), None);
        assert_eq!(get("brand_new"), Some(vec![dirty_brand_new]));
    }

    #[test]
    fn workspace_file_id_capacity_lifts_u16_ceiling_and_guards_u32_overflow() {
        assert_eq!(checked_ws_file_index(0, 100).unwrap(), 0);
        assert_eq!(checked_ws_file_index(40_000, 30_000).unwrap(), 40_000);
        assert_eq!(checked_ws_file_index(100_000, 50_000).unwrap(), 100_000);
        assert_eq!(
            checked_ws_file_index(u32::MAX as usize - 1, 1).unwrap(),
            u32::MAX - 1
        );
        let err = checked_ws_file_index(u32::MAX as usize, 1).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        let err2 = checked_ws_file_index(usize::MAX - 10, 20).unwrap_err();
        assert_eq!(err2.kind(), io::ErrorKind::InvalidInput);

        // Global file IDs > 65,535 succeed cleanly when within `ws_files_len`.
        assert_eq!(
            checked_ws_global_file_id(40_000, 25_535, 70_000).unwrap(),
            65_535
        );
        assert_eq!(
            checked_ws_global_file_id(70_000, 500, 80_000).unwrap(),
            70_500
        );
        // Out-of-bounds (`>= ws_files_len`) or `u32::MAX` sentinel must be rejected.
        assert_eq!(
            checked_ws_global_file_id(u32::MAX - 1, 1, usize::MAX)
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidInput
        );
        assert_eq!(
            checked_ws_global_file_id(10, 5, 15).unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
    }

    #[test]
    fn world_ident_postings_roundtrip_and_merge_above_65535_files() {
        let dir = std::env::temp_dir().join(format!(
            "rsym-world-over-65k-{}-{}",
            std::process::id(),
            WORLD_TMP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).unwrap();
        let world_path = dir.join("world.ridx");

        let total_files: usize = 65_600;
        let mut ws_str_pool = StringPoolBuilder::new();
        let ws_root_off = ws_str_pool.intern("/monorepo");
        let shards_dir_off = ws_str_pool.intern("/monorepo/.rsym/f1-s1/shards");
        let mut ws_files = Vec::with_capacity(total_files);
        let shared_path_off = ws_str_pool.intern("/monorepo/crates/c/src/f.rs");
        for i in 0..total_files {
            ws_files.push(WsFileEntry {
                path_off: shared_path_off,
                fn_base: 0,
                crate_id: (i / 1000) as u16,
                fn_count: 0,
                byte_len: 16,
            });
        }

        let ident_hash = rsym_store::hash64_str("MonorepoAnchor");
        let expected_initial: Vec<(u32, u16, u8)> = vec![
            (5, 2, rsym_store::CTX_PATH_SEG),
            (65_535, 1, rsym_store::CTX_METHOD_CALL),
            (65_536, 0, rsym_store::CTX_PATH_SEG),
            (65_599, u16::MAX, rsym_store::CTX_TYPE),
        ];
        let mut ident_postings = Vec::new();
        let mut prev_key = 0u64;
        for &(gfile, fn_idx, mask) in &expected_initial {
            let key = (u64::from(gfile) << 16) | u64::from(fn_idx);
            encode_varint(key - prev_key, &mut ident_postings);
            ident_postings.push(mask);
            prev_key = key;
        }
        let ident_hashes = vec![ident_hash];
        let ident_offs = vec![0u32, ident_postings.len() as u32];
        let empty_fst = fst::MapBuilder::memory().into_inner().unwrap();
        let ws_str_pool_bytes = ws_str_pool.into_bytes();

        write_world_sections(
            &world_path,
            WorldSections {
                num_ws_crates: 0,
                ws_root_off,
                shards_dir_off,
                crate_entries: &[],
                crate_deps: &[],
                rev_deps: &[],
                cfg_bits: &[],
                ws_files: &ws_files,
                ws_fn_spans: &[],
                ws_str_pool_bytes: &ws_str_pool_bytes,
                global_impls: &[],
                impls_by_self: &[],
                sym_fst_bytes: &empty_fst,
                sym_multi: &[],
                ident_hashes: &ident_hashes,
                ident_offs: &ident_offs,
                ident_postings: &ident_postings,
            },
        )
        .expect("write >65k-file world");

        let world = MmapWorld::open(&world_path).expect("open >65k-file world");
        assert_eq!(world.ws_files().len(), total_files);
        let mut decoded = Vec::new();
        world.decode_ident_postings_u32(ident_hash, &mut decoded);
        assert_eq!(decoded, expected_initial);

        // Verify incremental posting merge preserves & remaps >65k global file IDs cleanly!
        let mut old_to_new: Vec<Option<u32>> = (0..total_files as u32).map(Some).collect();
        old_to_new[65_536] = None; // mark file 65_536 dirty (replaced by new posting)
        let dirty_key = (65_536u64 << 16) | 7u64;
        let dirty_idents = vec![(ident_hash, dirty_key, rsym_store::CTX_FIELD)];
        let (mh, mo, mp, _) = merge_ident_postings_parallel(
            &world,
            world.ident_hashes(),
            &dirty_idents,
            &old_to_new,
            true,
        )
        .expect("incremental merge >65k");

        let merged_path = dir.join("world_merged.ridx");
        write_world_sections(
            &merged_path,
            WorldSections {
                num_ws_crates: 0,
                ws_root_off,
                shards_dir_off,
                crate_entries: &[],
                crate_deps: &[],
                rev_deps: &[],
                cfg_bits: &[],
                ws_files: &ws_files,
                ws_fn_spans: &[],
                ws_str_pool_bytes: &ws_str_pool_bytes,
                global_impls: &[],
                impls_by_self: &[],
                sym_fst_bytes: &empty_fst,
                sym_multi: &[],
                ident_hashes: &mh,
                ident_offs: &mo,
                ident_postings: &mp,
            },
        )
        .expect("write merged >65k world");

        let merged = MmapWorld::open(&merged_path).expect("open merged >65k world");
        merged.decode_ident_postings_u32(ident_hash, &mut decoded);
        assert_eq!(
            decoded,
            vec![
                (5, 2, rsym_store::CTX_PATH_SEG),
                (65_535, 1, rsym_store::CTX_METHOD_CALL),
                (65_536, 7, rsym_store::CTX_FIELD),
                (65_599, u16::MAX, rsym_store::CTX_TYPE),
            ]
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn build_world_rejects_corrupt_or_missing_shard_instead_of_substituting_cfg_bits() {
        let dir = std::env::temp_dir().join(format!(
            "rsym-world-corrupt-shard-{}-{}",
            std::process::id(),
            WORLD_TMP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).unwrap();
        let corrupt_shard = dir.join("corrupt.ridx");
        fs::write(&corrupt_shard, b"NOT_A_VALID_SHARD").unwrap();
        let world_path = dir.join("world.ridx");

        let meta = BuiltShardMeta {
            crate_idx: 0,
            crate_name: "broken".to_owned(),
            shard_kind: rsym_store::SHARD_KIND_WORKSPACE,
            is_workspace: true,
            edition: 2024,
            root_dir_str: dir.to_string_lossy().into_owned(),
            crate_blake3: [0xAB; 32],
            shard_path: corrupt_shard,
            shard_bytes: 17,
            cas_hit: false,
            num_files: 1,
            num_lines: 1,
            num_defs: 0,
            num_impls: 0,
            num_imports: 0,
            features: Vec::new(),
            deps: Vec::new(),
            rev_deps: Vec::new(),
            ws_index: None,
            ws_index_patch: None,
            file_hashes: Vec::new(),
            extracted_file_sigs: Vec::new(),
            exported_macro_files: Vec::new(),
            has_unlinked_existing_outline_mod: false,
            included_files: Vec::new(),
            missing_include_files: Vec::new(),
            out_dir_watch_dirs: Vec::new(),
            missing_out_dir_roots: Vec::new(),
            include_tracking_fresh: false,
        };
        let err = build_world_index_with_cfg(
            vec![meta],
            &CfgOptions::host_fallback(),
            &dir,
            &dir,
            &world_path,
        )
        .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(
            !world_path.exists(),
            "world.ridx must not be published when a shard is corrupt"
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
