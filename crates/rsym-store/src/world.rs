//! Zero-copy `MmapWorld` reader for merged `world.ridx` (v1) + lazy `ShardCache` manager.

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use fst::Map;
use memmap2::Mmap;
use rustc_hash::FxHashMap;

use crate::format::{
    DefKind, FORMAT_VERSION, ImplRecord, SHARD_KIND_EXTERNAL, SHARD_KIND_SYSROOT, WORLD_MAGIC,
    WorldCrateDep, WorldCrateEntry, WorldHeader, WsFileEntry, WsFnSpan, decode_varint,
    read_pool_str, unpack_sym_target, validate_section,
};
use crate::shard::MmapShard;

/// Lightweight metadata extracted from `world.ridx` header + trailing checksum without `mmap`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorldHeaderInfo {
    pub format_version: u32,
    pub semantic_version: u32,
    pub byte_len: u64,
    pub checksum: [u8; 32],
}

/// Inspect a `world.ridx` file's header and trailing 32-byte checksum without memory-mapping
/// the full file. Validates `WORLD_MAGIC` and minimum file length, but does NOT fail on
/// `format_version` or `semantic_version` mismatches so callers can distinguish
/// `BinaryFormatMismatch` from `SemanticVersionMismatch`.
pub fn inspect_world_header(path: &Path) -> io::Result<WorldHeaderInfo> {
    let data_path = crate::io_util::resolve_world_data_path(path);
    let mut file = File::open(&data_path)?;
    let md = file.metadata()?;
    if !md.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "world.ridx is not a regular file",
        ));
    }
    let byte_len = md.len();
    let hdr_sz = std::mem::size_of::<WorldHeader>();
    if byte_len < (hdr_sz + 32) as u64 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "world.ridx too short",
        ));
    }
    let mut hdr_buf = [0u8; std::mem::size_of::<WorldHeader>()];
    file.read_exact(&mut hdr_buf)?;
    let header: WorldHeader = bytemuck::pod_read_unaligned(&hdr_buf);
    if header.magic != WORLD_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "bad world.ridx magic",
        ));
    }
    file.seek(SeekFrom::Start(byte_len - 32))?;
    let mut checksum = [0u8; 32];
    file.read_exact(&mut checksum)?;
    Ok(WorldHeaderInfo {
        format_version: header.version,
        semantic_version: header.semantic_version,
        byte_len,
        checksum,
    })
}

/// Owned memory-mapped `world.ridx` super-index (`fd` closed immediately after `mmap`).
pub struct MmapWorld {
    mmap: Mmap,
    header: WorldHeader,
    ws_shards_dir: PathBuf,
    shards_dir_override: Option<PathBuf>,
}

impl MmapWorld {
    pub fn open(path: &Path) -> io::Result<Self> {
        Self::open_with_shards_dir(path, None)
    }

    pub fn open_with_shards_dir(
        path: &Path,
        shards_dir_override: Option<&Path>,
    ) -> io::Result<Self> {
        let data_path = crate::io_util::resolve_world_data_path(path);
        let file = File::open(&data_path)?;
        // SAFETY: `.ridx` snapshots are strictly immutable (atomic `rename` on Unix,
        // immutable sibling snapshots + pointer file on Windows).
        let mmap = unsafe { Mmap::map(&file)? };
        drop(file);
        let hdr_sz = std::mem::size_of::<WorldHeader>();
        if mmap.len() < hdr_sz + 32 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "world.ridx too short",
            ));
        }
        let header: WorldHeader = *bytemuck::try_from_bytes(&mmap[..hdr_sz]).map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("misaligned world header: {e}"),
            )
        })?;
        if header.magic != WORLD_MAGIC || header.version != FORMAT_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("bad world.ridx magic or version {}", header.version),
            ));
        }
        let body_len = mmap.len() - 32;
        let bytes: &[u8] = &mmap;
        let n_crates = validate_section::<WorldCrateEntry>(
            bytes,
            hdr_sz,
            body_len,
            header.crates_off,
            header.crates_len,
            "world.crates",
        )?;
        let n_deps = validate_section::<WorldCrateDep>(
            bytes,
            hdr_sz,
            body_len,
            header.crate_deps_off,
            header.crate_deps_len,
            "world.crate_deps",
        )?;
        let n_rev_deps = validate_section::<u16>(
            bytes,
            hdr_sz,
            body_len,
            header.rev_deps_off,
            header.rev_deps_len,
            "world.rev_deps",
        )?;
        let _ = validate_section::<u8>(
            bytes,
            hdr_sz,
            body_len,
            header.cfg_bits_off,
            header.cfg_bits_len,
            "world.cfg_bits",
        )?;
        let n_ws_files = validate_section::<WsFileEntry>(
            bytes,
            hdr_sz,
            body_len,
            header.ws_files_off,
            header.ws_files_len,
            "world.ws_files",
        )?;
        let n_ws_fns = validate_section::<WsFnSpan>(
            bytes,
            hdr_sz,
            body_len,
            header.ws_fn_spans_off,
            header.ws_fn_spans_len,
            "world.ws_fn_spans",
        )?;
        let _ = validate_section::<u8>(
            bytes,
            hdr_sz,
            body_len,
            header.ws_str_pool_off,
            header.ws_str_pool_len,
            "world.ws_str_pool",
        )?;
        let n_impls = validate_section::<ImplRecord>(
            bytes,
            hdr_sz,
            body_len,
            header.impls_off,
            header.impls_len,
            "world.impls",
        )?;
        let n_impls_by_self = validate_section::<u32>(
            bytes,
            hdr_sz,
            body_len,
            header.impls_by_self_off,
            header.impls_by_self_len,
            "world.impls_by_self",
        )?;
        let _ = validate_section::<u8>(
            bytes,
            hdr_sz,
            body_len,
            header.sym_fst_off,
            header.sym_fst_len,
            "world.sym_fst",
        )?;
        let _ = validate_section::<u64>(
            bytes,
            hdr_sz,
            body_len,
            header.sym_multi_off,
            header.sym_multi_len,
            "world.sym_multi",
        )?;
        let n_ident_hashes = validate_section::<u64>(
            bytes,
            hdr_sz,
            body_len,
            header.ident_hashes_off,
            header.ident_hashes_len,
            "world.ident_hashes",
        )?;
        let n_ident_offs = validate_section::<u32>(
            bytes,
            hdr_sz,
            body_len,
            header.ident_offs_off,
            header.ident_offs_len,
            "world.ident_offs",
        )?;
        let _ = validate_section::<u8>(
            bytes,
            hdr_sz,
            body_len,
            header.ident_postings_off,
            header.ident_postings_len,
            "world.ident_postings",
        )?;

        if n_crates != header.num_crates as usize
            || n_deps != header.num_crate_deps as usize
            || n_ws_files != header.num_ws_files as usize
            || n_ws_fns != header.num_ws_fns as usize
            || n_impls != header.num_global_impls as usize
            || n_impls_by_self != n_impls
            || n_ident_hashes != header.num_ident_keys as usize
            || (n_ident_hashes > 0 && n_ident_offs < n_ident_hashes + 1)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "world.ridx header counts do not match section byte lengths",
            ));
        }

        // Validate FST header/footer (reads only trailing metadata bytes; keeps page faults minimal).
        let fst_start = header.sym_fst_off as usize;
        let fst_end = fst_start + header.sym_fst_len as usize;
        Map::new(&bytes[fst_start..fst_end]).map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid world.ridx FST: {e}"),
            )
        })?;

        // Validate small crate-table cross-references so accessors never slice out of bounds.
        let crates: &[WorldCrateEntry] = bytemuck::cast_slice(
            &bytes[header.crates_off as usize
                ..header.crates_off as usize + header.crates_len as usize],
        );
        for c in crates {
            if (c.deps_start as usize)
                .checked_add(c.deps_len as usize)
                .is_none_or(|e| e > n_deps)
                || (c.rev_deps_start as usize)
                    .checked_add(c.rev_deps_len as usize)
                    .is_none_or(|e| e > n_rev_deps)
                || (c.cfg_bits_off as usize)
                    .checked_add(c.cfg_bits_len as usize)
                    .is_none_or(|e| e > header.cfg_bits_len as usize)
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "world.ridx crate entry cross-reference out of bounds",
                ));
            }
        }
        let ws_files: &[WsFileEntry] = bytemuck::cast_slice(
            &bytes[header.ws_files_off as usize
                ..header.ws_files_off as usize + header.ws_files_len as usize],
        );
        for f in ws_files {
            if (f.fn_base as usize)
                .checked_add(f.fn_count as usize)
                .is_none_or(|e| e > n_ws_fns)
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "world.ridx ws_file fn span range out of bounds",
                ));
            }
        }

        let ws_shards_dir = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
            .join("shards");
        Ok(Self {
            mmap,
            header,
            ws_shards_dir,
            shards_dir_override: shards_dir_override.map(Path::to_path_buf),
        })
    }

    pub fn verify_checksum(&self) -> bool {
        if self.mmap.len() < 32 {
            return false;
        }
        let body = &self.mmap[..self.mmap.len() - 32];
        let expected = &self.mmap[self.mmap.len() - 32..];
        blake3::hash(body).as_bytes() == expected
    }

    /// Trailing 32-byte BLAKE3 checksum of this immutable `world.ridx` snapshot.
    #[inline]
    pub fn checksum(&self) -> [u8; 32] {
        let mut out = [0u8; 32];
        if self.mmap.len() >= 32 {
            out.copy_from_slice(&self.mmap[self.mmap.len() - 32..]);
        }
        out
    }

    /// Short 8-hex-char snapshot identifier derived from this `world.ridx` checksum.
    pub fn snapshot_id(&self) -> String {
        let hex = blake3::Hash::from(self.checksum()).to_hex();
        hex.as_str()[..8].to_owned()
    }

    /// Raw packed `cfg_bits` bytes evaluated for `crate_id`.
    #[inline]
    pub fn cfg_bits_for(&self, crate_id: u16) -> &[u8] {
        let Some(c) = self.crates().get(crate_id as usize) else {
            return &[];
        };
        let section_end = self.header.cfg_bits_off as usize + self.header.cfg_bits_len as usize;
        let base = (self.header.cfg_bits_off as usize).saturating_add(c.cfg_bits_off as usize);
        let end = base
            .saturating_add(c.cfg_bits_len as usize)
            .min(section_end);
        self.mmap.get(base..end).unwrap_or(&[])
    }

    /// Raw FST byte slice for zero-copy reuse during body-only incremental publish.
    #[inline]
    pub fn sym_fst_bytes(&self) -> &[u8] {
        let s = self.header.sym_fst_off as usize;
        &self.mmap[s..s + self.header.sym_fst_len as usize]
    }

    #[inline]
    pub fn ident_hashes(&self) -> &[u64] {
        let s = self.header.ident_hashes_off as usize;
        bytemuck::cast_slice(&self.mmap[s..s + self.header.ident_hashes_len as usize])
    }

    #[inline]
    pub fn ident_offs(&self) -> &[u32] {
        let s = self.header.ident_offs_off as usize;
        bytemuck::cast_slice(&self.mmap[s..s + self.header.ident_offs_len as usize])
    }

    #[inline]
    pub fn ident_postings_bytes(&self) -> &[u8] {
        let s = self.header.ident_postings_off as usize;
        &self.mmap[s..s + self.header.ident_postings_len as usize]
    }

    /// Raw posting slice for the `idx`-th identifier hash in `ident_hashes()`.
    #[inline]
    pub fn ident_posting_slice(&self, idx: usize) -> &[u8] {
        let offs = self.ident_offs();
        let (Some(&start), Some(&end)) = (offs.get(idx), offs.get(idx + 1)) else {
            return &[];
        };
        let s = start as usize;
        let e = end as usize;
        if s > e {
            return &[];
        }
        self.ident_postings_bytes().get(s..e).unwrap_or(&[])
    }

    #[inline]
    pub fn header(&self) -> &WorldHeader {
        &self.header
    }

    #[inline]
    pub fn format_version(&self) -> u32 {
        self.header.version
    }

    #[inline]
    pub fn semantic_version(&self) -> u32 {
        self.header.semantic_version
    }

    #[inline]
    pub fn byte_len(&self) -> usize {
        self.mmap.len()
    }

    /// Hint the OS to release clean resident pages of `world.ridx` on idle (`MADV_DONTNEED`).
    #[cfg(unix)]
    pub fn advise_cold(&self) {
        unsafe {
            libc::madvise(
                self.mmap.as_ptr() as *mut libc::c_void,
                self.mmap.len(),
                libc::MADV_DONTNEED,
            );
        }
    }

    /// Hint the OS to release clean resident pages of `world.ridx` on idle.
    #[cfg(target_os = "windows")]
    pub fn advise_cold(&self) {
        crate::mem::trim_windows_working_set();
    }

    /// No-op on other non-Unix platforms.
    #[cfg(not(any(unix, target_os = "windows")))]
    pub fn advise_cold(&self) {}

    #[inline]
    pub fn ws_str_pool(&self) -> &[u8] {
        let s = self.header.ws_str_pool_off as usize;
        &self.mmap[s..s + self.header.ws_str_pool_len as usize]
    }

    #[inline]
    pub fn str_at(&self, off: u32) -> &str {
        read_pool_str(self.ws_str_pool(), off)
    }

    #[inline]
    pub fn workspace_root(&self) -> &str {
        self.str_at(self.header.ws_root_off)
    }

    #[inline]
    pub fn shards_dir(&self) -> &str {
        self.str_at(self.header.shards_dir_off)
    }

    #[inline]
    pub fn crates(&self) -> &[WorldCrateEntry] {
        let s = self.header.crates_off as usize;
        bytemuck::cast_slice(&self.mmap[s..s + self.header.crates_len as usize])
    }

    #[inline]
    pub fn crate_name(&self, crate_id: u16) -> &str {
        self.crates()
            .get(crate_id as usize)
            .map(|c| self.str_at(c.name_off))
            .unwrap_or("")
    }

    #[inline]
    pub fn crate_root_path(&self, crate_id: u16) -> &str {
        self.crates()
            .get(crate_id as usize)
            .map(|c| self.str_at(c.root_path_off))
            .unwrap_or("")
    }

    #[inline]
    pub fn all_crate_deps(&self) -> &[WorldCrateDep] {
        let s = self.header.crate_deps_off as usize;
        bytemuck::cast_slice(&self.mmap[s..s + self.header.crate_deps_len as usize])
    }

    /// Direct Cargo extern-crate dependency edges for `crate_id`.
    #[inline]
    pub fn crate_deps(&self, crate_id: u16) -> &[WorldCrateDep] {
        let Some(c) = self.crates().get(crate_id as usize) else {
            return &[];
        };
        let all = self.all_crate_deps();
        let start = c.deps_start as usize;
        let end = (start + c.deps_len as usize).min(all.len());
        &all[start..end]
    }

    /// Resolve `extern_name` (e.g. `serde`, `std`, `rustc_type_ir`) from `from_crate` to target `crate_id`.
    pub fn resolve_extern_crate(&self, from_crate: u16, extern_name: &str) -> Option<u16> {
        for dep in self.crate_deps(from_crate) {
            if self.str_at(dep.extern_name_off) == extern_name {
                return Some(dep.to_crate);
            }
        }
        // Fallback: implicit sysroot crates (`std`, `core`, `alloc`, `proc_macro`) available everywhere.
        if matches!(extern_name, "std" | "core" | "alloc" | "proc_macro") {
            return self.find_crate_by_name(extern_name);
        }
        None
    }

    pub fn find_crate_by_name(&self, name: &str) -> Option<u16> {
        // Prefer workspace crate if duplicate names exist.
        for c in self.crates() {
            if c.is_workspace != 0 && self.str_at(c.name_off) == name {
                return Some(c.crate_id);
            }
        }
        for c in self.crates() {
            if self.str_at(c.name_off) == name {
                return Some(c.crate_id);
            }
        }
        None
    }

    /// Check in O(1) whether `cfg_id` is active for `crate_id` under this workspace's target+features.
    #[inline]
    pub fn is_cfg_active(&self, crate_id: u16, cfg_id: u16) -> bool {
        if cfg_id == 0 {
            return true;
        }
        let Some(c) = self.crates().get(crate_id as usize) else {
            return true;
        };
        let byte_idx = (cfg_id as usize) >> 3;
        let bit_idx = (cfg_id as usize) & 7;
        if byte_idx >= c.cfg_bits_len as usize {
            return true;
        }
        let base = self.header.cfg_bits_off as usize + c.cfg_bits_off as usize;
        let b = self.mmap[base + byte_idx];
        (b & (1u8 << bit_idx)) != 0
    }

    /// Path to a crate's `.ridx` shard on disk.
    /// Workspace crates live privately under `<world_dir>/shards/` (preventing cross-worktree
    /// path collisions in global `~/.cache/rsym/shards/`), with fallback to `shards_dir`.
    pub fn shard_path_for(&self, crate_id: u16) -> Option<PathBuf> {
        let c = self.crates().get(crate_id as usize)?;
        let hex = blake3::Hash::from(c.crate_blake3).to_hex();
        if c.is_workspace != 0 {
            let ws_path = self.ws_shards_dir.join(format!("{hex}.ridx"));
            if ws_path.is_file() {
                return Some(ws_path);
            }
        }
        let base_dir = self
            .shards_dir_override
            .as_deref()
            .unwrap_or_else(|| Path::new(self.shards_dir()));
        Some(base_dir.join(format!("{hex}.ridx")))
    }

    #[inline]
    pub fn ws_files(&self) -> &[WsFileEntry] {
        let s = self.header.ws_files_off as usize;
        bytemuck::cast_slice(&self.mmap[s..s + self.header.ws_files_len as usize])
    }

    #[inline]
    pub fn ws_file_path_u32(&self, ws_file_id: u32) -> &str {
        self.ws_files()
            .get(ws_file_id as usize)
            .map(|f| self.str_at(f.path_off))
            .unwrap_or("")
    }

    #[inline]
    pub fn ws_file_path(&self, ws_file_idx: u16) -> &str {
        self.ws_file_path_u32(u32::from(ws_file_idx))
    }

    #[inline]
    pub fn ws_fn_spans(&self) -> &[WsFnSpan] {
        let s = self.header.ws_fn_spans_off as usize;
        bytemuck::cast_slice(&self.mmap[s..s + self.header.ws_fn_spans_len as usize])
    }

    /// Globally sorted `&[ImplRecord]` ordered by `(trait_key, self_ty_fp, impl_def_id)`.
    #[inline]
    pub fn impls(&self) -> &[ImplRecord] {
        let s = self.header.impls_off as usize;
        bytemuck::cast_slice(&self.mmap[s..s + self.header.impls_len as usize])
    }

    /// Indices into `impls()` sorted by `(self_ty_fp, trait_key, impl_def_id)`.
    #[inline]
    pub fn impls_by_self(&self) -> &[u32] {
        let s = self.header.impls_by_self_off as usize;
        bytemuck::cast_slice(&self.mmap[s..s + self.header.impls_by_self_len as usize])
    }

    /// O(log N) binary search over `world.ridx` for all `ImplRecord`s implementing `trait_key`.
    #[inline]
    pub fn impls_for_trait(&self, trait_key: u64) -> &[ImplRecord] {
        let impls = self.impls();
        let lo = impls.partition_point(|r| r.trait_key < trait_key);
        let hi = impls.partition_point(|r| r.trait_key <= trait_key);
        &impls[lo..hi]
    }

    /// O(log N) binary search over `impls_by_self()` for all inherent + trait impls on `self_ty_fp`.
    pub fn impls_for_self_ty(&self, self_ty_fp: u64) -> Vec<ImplRecord> {
        let impls = self.impls();
        let idx = self.impls_by_self();
        let lo = idx.partition_point(|&i| {
            impls
                .get(i as usize)
                .is_some_and(|r| r.self_ty_fp < self_ty_fp)
        });
        let hi = idx.partition_point(|&i| {
            impls
                .get(i as usize)
                .is_some_and(|r| r.self_ty_fp <= self_ty_fp)
        });
        idx[lo..hi]
            .iter()
            .filter_map(|&i| impls.get(i as usize).copied())
            .collect()
    }

    /// Zero-copy `fst::Map` view over merged global symbols.
    #[inline]
    pub fn sym_fst(&self) -> Map<&[u8]> {
        let s = self.header.sym_fst_off as usize;
        let slice = &self.mmap[s..s + self.header.sym_fst_len as usize];
        Map::new(slice).expect("validated FST")
    }

    #[inline]
    pub fn sym_multi(&self) -> &[u64] {
        let s = self.header.sym_multi_off as usize;
        bytemuck::cast_slice(&self.mmap[s..s + self.header.sym_multi_len as usize])
    }

    /// Exact lookup of all `(crate_idx, local_def_idx, DefKind)` targets matching `name` in `SymbolFST`.
    pub fn lookup_exact_symbol(&self, name: &str) -> Vec<(u16, u32, DefKind)> {
        let Some(val) = self.sym_fst().get(name.as_bytes()) else {
            return Vec::new();
        };
        self.decode_fst_val(val)
    }

    /// Decode an FST payload value into 1 or many `(crate_idx, local_def_idx, DefKind)`.
    pub fn decode_fst_val(&self, val: u64) -> Vec<(u16, u32, DefKind)> {
        if (val & (1u64 << 63)) == 0 {
            vec![unpack_sym_target(val)]
        } else {
            let off = ((val >> 24) & 0x7FFF_FFFF) as usize;
            let count = (val & 0xFF_FFFF) as usize;
            let multi = self.sym_multi();
            if off >= multi.len() {
                return Vec::new();
            }
            let end = off.saturating_add(count).min(multi.len());
            multi[off..end]
                .iter()
                .map(|&p| unpack_sym_target(p))
                .collect()
        }
    }

    /// Decode function-level `(ws_file_id, local_fn_idx, ctx_mask)` postings for `ident_hash`
    /// with full 32-bit global workspace file IDs (supports workspaces with `> 65,535` files
    /// while remaining byte-identical on disk for `ws_file_id < 65,536`).
    pub fn decode_ident_postings_u32(&self, ident_hash: u64, out: &mut Vec<(u32, u16, u8)>) {
        out.clear();
        let hs = self.ident_hashes();
        let Ok(idx) = hs.binary_search(&ident_hash) else {
            return;
        };
        let data = self.ident_posting_slice(idx);
        let mut pos = 0usize;
        let mut prev_fn_uid = 0u64;
        while pos < data.len() {
            let (delta, n) = decode_varint(&data[pos..]);
            pos = pos.saturating_add(n);
            if pos >= data.len() {
                break;
            }
            let ctx = data[pos];
            pos += 1;
            let fn_uid = prev_fn_uid.wrapping_add(delta);
            prev_fn_uid = fn_uid;
            out.push(((fn_uid >> 16) as u32, (fn_uid & 0xFFFF) as u16, ctx));
        }
    }

    /// Decode function-level `(ws_file_id, local_fn_idx, ctx_mask)` postings for `ident_hash`.
    ///
    /// Legacy 16-bit file ID view (skips any posting whose `ws_file_id > u16::MAX` rather than
    /// truncating); prefer [`Self::decode_ident_postings_u32`] for workspaces exceeding 65,535 files.
    pub fn decode_ident_postings(&self, ident_hash: u64, out: &mut Vec<(u16, u16, u8)>) {
        out.clear();
        let hs = self.ident_hashes();
        let Ok(idx) = hs.binary_search(&ident_hash) else {
            return;
        };
        let data = self.ident_posting_slice(idx);
        let mut pos = 0usize;
        let mut prev_fn_uid = 0u64;
        while pos < data.len() {
            let (delta, n) = decode_varint(&data[pos..]);
            pos = pos.saturating_add(n);
            if pos >= data.len() {
                break;
            }
            let ctx = data[pos];
            pos += 1;
            let fn_uid = prev_fn_uid.wrapping_add(delta);
            prev_fn_uid = fn_uid;
            if let Ok(g16) = u16::try_from((fn_uid >> 16) as u32) {
                out.push((g16, (fn_uid & 0xFFFF) as u16, ctx));
            }
        }
    }

    #[inline]
    pub fn all_rev_deps(&self) -> &[u16] {
        let s = self.header.rev_deps_off as usize;
        bytemuck::cast_slice(&self.mmap[s..s + self.header.rev_deps_len as usize])
    }

    /// Sorted workspace crate IDs that equal or transitively depend on `crate_id`.
    #[inline]
    pub fn crate_rev_deps(&self, crate_id: u16) -> &[u16] {
        let Some(c) = self.crates().get(crate_id as usize) else {
            return &[];
        };
        let all = self.all_rev_deps();
        let start = c.rev_deps_start as usize;
        let end = (start + c.rev_deps_len as usize).min(all.len());
        &all[start..end]
    }

    /// True iff `target_crate` can reach `pub` items defined in `def_crate` (no crate-count ceiling).
    #[inline]
    pub fn crate_reaches(&self, def_crate: u16, target_crate: u16) -> bool {
        if def_crate == target_crate {
            return true;
        }
        let crates = self.crates();
        let Some(c) = crates.get(def_crate as usize) else {
            return true;
        };
        if c.shard_kind == SHARD_KIND_SYSROOT {
            return true;
        }
        if crates
            .get(target_crate as usize)
            .is_some_and(|tc| tc.is_workspace != 0)
        {
            return self
                .crate_rev_deps(def_crate)
                .binary_search(&target_crate)
                .is_ok();
        }
        // `rev_deps` stores workspace dependents only to keep `world.ridx` compact. For
        // non-workspace `target_crate` (e.g. `parking_lot` implementing a trait from `lock_api`),
        // walk the compact forward `crate_deps` DAG from `target_crate`.
        self.crate_depends_on_forward(target_crate, def_crate)
    }

    fn crate_depends_on_forward(&self, from_crate: u16, target_dep: u16) -> bool {
        let direct = self.crate_deps(from_crate);
        if direct.is_empty() {
            return false;
        }
        for d in direct {
            if d.to_crate == target_dep {
                return true;
            }
        }
        let n = self.crates().len();
        let mut stack: Vec<u16> = Vec::with_capacity(16);
        let mut inline_vis = [0u64; 16];
        let mut heap_vis: Vec<u64> = if n > 1024 {
            vec![0u64; n.div_ceil(64)]
        } else {
            Vec::new()
        };
        let vis: &mut [u64] = if n > 1024 {
            &mut heap_vis
        } else {
            &mut inline_vis
        };
        let mark = |vis: &mut [u64], cid: u16| -> bool {
            let idx = (cid as usize) >> 6;
            let bit = 1u64 << ((cid as usize) & 63);
            if idx >= vis.len() || (vis[idx] & bit) != 0 {
                return false;
            }
            vis[idx] |= bit;
            true
        };
        mark(vis, from_crate);
        for d in direct {
            if mark(vis, d.to_crate) {
                stack.push(d.to_crate);
            }
        }
        while let Some(u) = stack.pop() {
            for d in self.crate_deps(u) {
                if d.to_crate == target_dep {
                    return true;
                }
                if mark(vis, d.to_crate) {
                    stack.push(d.to_crate);
                }
            }
        }
        false
    }
}

/// Default cap on simultaneously mapped external (non-workspace, non-sysroot) shards.
/// Workspace and sysroot (`core`/`alloc`/`std`) shards stay pinned while active so hot
/// navigation queries never churn mappings, while cold external shards on mega-workspaces
/// (e.g. 200-300+ crate repos) are bounded via lock-free LRU + `MADV_DONTNEED`.
pub const DEFAULT_MAX_EXTERNAL_SHARDS: usize = 64;

struct CachedShard {
    shard: Arc<MmapShard>,
    last_used: AtomicU64,
}

/// Lazy on-demand `MmapShard` pool — maps ONLY the exact crate shards touched by queries.
/// Workspace and sysroot shards remain pinned during active sessions while external shards
/// are LRU-bounded (`DEFAULT_MAX_EXTERNAL_SHARDS`); idle cleanup (`advise_external_cold`)
/// advises all mappings cold and drops cached shards after inactivity.
pub struct ShardCache {
    world: Arc<MmapWorld>,
    shards: RwLock<FxHashMap<u16, CachedShard>>,
    access_clock: AtomicU64,
    /// Exact count of currently cached evictable external shards (updated strictly under `shards` write lock).
    external_count: AtomicUsize,
    max_external_shards: usize,
    missing_shard_count: AtomicU64,
    last_missing: Mutex<Option<(u16, PathBuf)>>,
}

impl ShardCache {
    pub fn new(world: Arc<MmapWorld>) -> Self {
        Self::with_max_external_shards(world, DEFAULT_MAX_EXTERNAL_SHARDS)
    }

    /// Construct a `ShardCache` with a custom cap on cached external shards (`0` = unbounded).
    pub fn with_max_external_shards(world: Arc<MmapWorld>, max_external_shards: usize) -> Self {
        Self {
            world,
            shards: RwLock::new(FxHashMap::default()),
            access_clock: AtomicU64::new(1),
            external_count: AtomicUsize::new(0),
            max_external_shards,
            missing_shard_count: AtomicU64::new(0),
            last_missing: Mutex::new(None),
        }
    }

    #[inline]
    pub fn missing_shard_count(&self) -> u64 {
        self.missing_shard_count.load(Ordering::Relaxed)
    }

    pub fn last_missing_shard(&self) -> Option<(u16, PathBuf)> {
        self.last_missing.lock().ok().and_then(|g| g.clone())
    }

    pub fn reset_missing_shard_count(&self) {
        self.missing_shard_count.store(0, Ordering::Relaxed);
        if let Ok(mut g) = self.last_missing.lock() {
            *g = None;
        }
    }

    #[inline]
    pub fn max_external_shards(&self) -> usize {
        self.max_external_shards
    }

    #[inline]
    pub fn world(&self) -> &MmapWorld {
        &self.world
    }

    #[inline]
    fn is_evictable_external(&self, crate_id: u16) -> bool {
        self.world
            .crates()
            .get(crate_id as usize)
            .is_some_and(|c| c.is_workspace == 0 && c.shard_kind == SHARD_KIND_EXTERNAL)
    }

    /// Lazily `mmap` a crate's `.ridx` shard on first access (returns `Arc<MmapShard>`).
    pub fn get_shard(&self, crate_id: u16) -> Option<Arc<MmapShard>> {
        if let Ok(guard) = self.shards.read()
            && let Some(entry) = guard.get(&crate_id)
        {
            let tick = self.access_clock.fetch_add(1, Ordering::Relaxed);
            entry.last_used.store(tick, Ordering::Relaxed);
            return Some(Arc::clone(&entry.shard));
        }
        let expected_blake3 = self.world.crates().get(crate_id as usize)?.crate_blake3;
        let path = self.world.shard_path_for(crate_id)?;
        let shard = match MmapShard::open(&path) {
            Ok(s) if s.view().header().crate_blake3 == expected_blake3 => Arc::new(s),
            Ok(_) | Err(_) => {
                self.missing_shard_count.fetch_add(1, Ordering::Relaxed);
                if let Ok(mut g) = self.last_missing.lock() {
                    *g = Some((crate_id, path));
                }
                return None;
            }
        };
        let mut evicted: Option<Arc<MmapShard>> = None;
        let ret = if let Ok(mut guard) = self.shards.write() {
            let tick = self.access_clock.fetch_add(1, Ordering::Relaxed);
            if let Some(existing) = guard.get(&crate_id) {
                existing.last_used.store(tick, Ordering::Relaxed);
                Arc::clone(&existing.shard)
            } else {
                let is_ext = self.is_evictable_external(crate_id);
                if is_ext {
                    let mut cur_ext = self.external_count.load(Ordering::Relaxed);
                    if self.max_external_shards > 0 && cur_ext >= self.max_external_shards {
                        // Single zero-allocation O(N) pass to evict the LRU external victim before
                        // inserting the new shard (avoids extra map growth at the cap).
                        let mut victim: Option<(u16, u64)> = None;
                        for (&cid, entry) in guard.iter() {
                            if !self.is_evictable_external(cid) {
                                continue;
                            }
                            let ts = entry.last_used.load(Ordering::Relaxed);
                            if victim.is_none_or(|(_, best_ts)| ts < best_ts) {
                                victim = Some((cid, ts));
                            }
                        }
                        if let Some((ev_cid, _)) = victim
                            && let Some(removed) = guard.remove(&ev_cid)
                        {
                            cur_ext = cur_ext.saturating_sub(1);
                            evicted = Some(removed.shard);
                        }
                    }
                    self.external_count.store(cur_ext + 1, Ordering::Relaxed);
                }
                guard.insert(
                    crate_id,
                    CachedShard {
                        shard: Arc::clone(&shard),
                        last_used: AtomicU64::new(tick),
                    },
                );
                Arc::clone(&shard)
            }
        } else {
            shard
        };
        // Advise evicted mapping cold outside the write lock so readers never block on `madvise`.
        if let Some(ev) = evicted {
            ev.advise_cold();
        }
        Some(ret)
    }

    pub fn loaded_shard_count(&self) -> usize {
        self.shards.read().map(|g| g.len()).unwrap_or(0)
    }

    /// Release resident pages of loaded shards and `world.ridx` on idle (`madvise` + unmap shards).
    #[cfg(unix)]
    pub fn advise_external_cold(&self) {
        let evicted: Vec<Arc<MmapShard>> = if let Ok(mut guard) = self.shards.write() {
            let drained: Vec<Arc<MmapShard>> =
                guard.drain().map(|(_, entry)| entry.shard).collect();
            guard.shrink_to_fit();
            self.external_count.store(0, Ordering::Relaxed);
            drained
        } else {
            Vec::new()
        };
        for shard in evicted {
            shard.advise_cold();
        }
        self.world.advise_cold();
    }

    /// Release cached shards and trim working set on idle (non-Unix platforms without `madvise`).
    #[cfg(not(unix))]
    pub fn advise_external_cold(&self) {
        if let Ok(mut guard) = self.shards.write() {
            guard.clear();
            guard.shrink_to_fit();
            self.external_count.store(0, Ordering::Relaxed);
        }
        self.world.advise_cold();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

    fn write_tmp(name: &str, bytes: &[u8]) -> PathBuf {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "rsym-world-test-{name}-{}-{id}.ridx",
            std::process::id()
        ));
        fs::write(&p, bytes).unwrap();
        p
    }

    fn minimal_valid_world_bytes() -> Vec<u8> {
        let empty_fst = fst::MapBuilder::memory().into_inner().unwrap();
        let hdr_sz = std::mem::size_of::<WorldHeader>() as u32;
        let fst_off = hdr_sz;
        let fst_len = empty_fst.len() as u32;
        let after_fst = crate::io_util::align_up((fst_off + fst_len) as usize, 8) as u32;
        let header = WorldHeader {
            magic: WORLD_MAGIC,
            version: FORMAT_VERSION,
            flags: 0,
            num_crates: 0,
            num_ws_crates: 0,
            num_ws_files: 0,
            num_ws_fns: 0,
            num_global_impls: 0,
            num_ident_keys: 0,
            num_crate_deps: 0,
            semantic_version: crate::format::SEMANTIC_VERSION,
            ws_root_off: 0,
            shards_dir_off: 0,
            crates_off: hdr_sz,
            crates_len: 0,
            crate_deps_off: hdr_sz,
            crate_deps_len: 0,
            rev_deps_off: hdr_sz,
            rev_deps_len: 0,
            cfg_bits_off: hdr_sz,
            cfg_bits_len: 0,
            ws_files_off: hdr_sz,
            ws_files_len: 0,
            ws_fn_spans_off: hdr_sz,
            ws_fn_spans_len: 0,
            ws_str_pool_off: hdr_sz,
            ws_str_pool_len: 0,
            impls_off: hdr_sz,
            impls_len: 0,
            impls_by_self_off: hdr_sz,
            impls_by_self_len: 0,
            sym_fst_off: fst_off,
            sym_fst_len: fst_len,
            sym_multi_off: after_fst,
            sym_multi_len: 0,
            ident_hashes_off: after_fst,
            ident_hashes_len: 0,
            ident_offs_off: after_fst,
            ident_offs_len: 4,
            ident_postings_off: after_fst + 4,
            ident_postings_len: 0,
        };
        let mut buf = Vec::new();
        buf.extend_from_slice(bytemuck::bytes_of(&header));
        buf.extend_from_slice(&empty_fst);
        while buf.len() < after_fst as usize {
            buf.push(0);
        }
        buf.extend_from_slice(&0u32.to_le_bytes());
        let hash = blake3::hash(&buf);
        buf.extend_from_slice(hash.as_bytes());
        buf
    }

    #[test]
    fn world_open_rejects_corrupt_sections_and_fst() {
        let valid = minimal_valid_world_bytes();
        let p_ok = write_tmp("ok", &valid);
        let w = MmapWorld::open(&p_ok).expect("valid minimal world");
        assert!(w.verify_checksum());
        let _ = fs::remove_file(&p_ok);

        // Corrupt FST bytes -> must return Err(InvalidData), never panic!
        let mut bad_fst = valid.clone();
        let hdr_sz = std::mem::size_of::<WorldHeader>();
        bad_fst[hdr_sz] ^= 0xFF;
        let p_fst = write_tmp("bad-fst", &bad_fst);
        assert!(MmapWorld::open(&p_fst).is_err());
        let _ = fs::remove_file(&p_fst);

        // OOB section length
        let mut oob = valid.clone();
        let hdr: &mut WorldHeader = bytemuck::from_bytes_mut(&mut oob[..hdr_sz]);
        hdr.num_crates = 5;
        hdr.crates_len = 5 * std::mem::size_of::<WorldCrateEntry>() as u32;
        let p_oob = write_tmp("oob", &oob);
        assert!(MmapWorld::open(&p_oob).is_err());
        let _ = fs::remove_file(&p_oob);

        // Misaligned ident_hashes section
        let mut mis = valid.clone();
        let hdr: &mut WorldHeader = bytemuck::from_bytes_mut(&mut mis[..hdr_sz]);
        hdr.ident_hashes_off += 1;
        let p_mis = write_tmp("mis", &mis);
        assert!(MmapWorld::open(&p_mis).is_err());
        let _ = fs::remove_file(&p_mis);

        // Truncated world
        let p_short = write_tmp("short", &valid[..32]);
        assert!(MmapWorld::open(&p_short).is_err());
        let _ = fs::remove_file(&p_short);
    }

    #[test]
    fn shard_cache_bounds_external_shards_and_pins_workspace_and_sysroot() {
        use crate::format::{
            SHARD_KIND_EXTERNAL, SHARD_KIND_SYSROOT, SHARD_KIND_WORKSPACE, SHARD_MAGIC,
            ShardHeader, StringPoolBuilder,
        };

        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("rsym-shard-cache-lru-{}-{id}", std::process::id()));
        let ext_dir = dir.join("ext_shards");
        let ws_dir = dir.join("world_dir");
        let ws_shards_dir = ws_dir.join("shards");
        fs::create_dir_all(&ext_dir).unwrap();
        fs::create_dir_all(&ws_shards_dir).unwrap();

        let make_shard = |name: &str, seed: u8, shard_kind: u32, dest_dir: &Path| -> [u8; 32] {
            let blake = [seed; 32];
            let mut sp = StringPoolBuilder::new();
            let name_off = sp.intern(name);
            let sp_bytes = sp.into_bytes();
            let hdr_sz = std::mem::size_of::<ShardHeader>() as u32;
            let header = ShardHeader {
                magic: SHARD_MAGIC,
                version: FORMAT_VERSION,
                flags: shard_kind,
                crate_blake3: blake,
                crate_name_off: name_off,
                num_files: 0,
                num_defs: 0,
                num_impls: 0,
                num_imports: 0,
                num_cfgs: 0,
                files_off: hdr_sz,
                files_len: 0,
                defs_off: hdr_sz,
                defs_len: 0,
                impls_off: hdr_sz,
                impls_len: 0,
                imports_off: hdr_sz,
                imports_len: 0,
                cfgs_off: hdr_sz,
                cfgs_len: 0,
                str_pool_off: hdr_sz,
                str_pool_len: sp_bytes.len() as u32,
                sig_pool_off: hdr_sz + sp_bytes.len() as u32,
                sig_pool_len: 0,
            };
            let mut buf = Vec::new();
            buf.extend_from_slice(bytemuck::bytes_of(&header));
            buf.extend_from_slice(&sp_bytes);
            let checksum = blake3::hash(&buf);
            buf.extend_from_slice(checksum.as_bytes());
            let hex = blake3::Hash::from(blake).to_hex();
            fs::write(dest_dir.join(format!("{hex}.ridx")), buf).unwrap();
            blake
        };

        let mut str_pool = StringPoolBuilder::new();
        let ws_root_off = str_pool.intern(dir.to_str().unwrap());
        let shards_dir_off = str_pool.intern(ext_dir.to_str().unwrap());

        // cid 0 = workspace, cid 1 = sysroot, cid 2..=7 = 6 external crates
        let specs = [
            (0u16, "ws_app", 1u8, 1u16, SHARD_KIND_WORKSPACE),
            (1u16, "core", 2u8, 0u16, SHARD_KIND_SYSROOT),
            (2u16, "ext_a", 3u8, 0u16, SHARD_KIND_EXTERNAL),
            (3u16, "ext_b", 4u8, 0u16, SHARD_KIND_EXTERNAL),
            (4u16, "ext_c", 5u8, 0u16, SHARD_KIND_EXTERNAL),
            (5u16, "ext_d", 6u8, 0u16, SHARD_KIND_EXTERNAL),
            (6u16, "ext_e", 7u8, 0u16, SHARD_KIND_EXTERNAL),
            (7u16, "ext_f", 8u8, 0u16, SHARD_KIND_EXTERNAL),
        ];
        let mut entries = Vec::with_capacity(specs.len());
        for (cid, name, seed, is_ws, kind) in specs {
            let dest = if is_ws != 0 { &ws_shards_dir } else { &ext_dir };
            let blake = make_shard(name, seed, kind, dest);
            let name_off = str_pool.intern(name);
            entries.push(WorldCrateEntry {
                crate_blake3: blake,
                name_off,
                root_path_off: ws_root_off,
                crate_id: cid,
                is_workspace: is_ws,
                edition: 2024,
                root_file_idx: 0,
                num_files: 0,
                num_defs: 0,
                num_impls: 0,
                deps_start: 0,
                deps_len: 0,
                rev_deps_start: 0,
                rev_deps_len: 0,
                cfg_bits_off: 0,
                cfg_bits_len: 0,
                shard_kind: kind,
            });
        }

        let sp_bytes = str_pool.into_bytes();
        let empty_fst = fst::MapBuilder::memory().into_inner().unwrap();
        let hdr_sz = std::mem::size_of::<WorldHeader>();
        let crates_off = crate::io_util::align_up(hdr_sz, 8);
        let crates_bytes = bytemuck::cast_slice::<WorldCrateEntry, u8>(&entries);
        let ws_str_off = crate::io_util::align_up(crates_off + crates_bytes.len(), 8);
        let fst_off = crate::io_util::align_up(ws_str_off + sp_bytes.len(), 8);
        let ident_offs_off = crate::io_util::align_up(fst_off + empty_fst.len(), 8);

        let header = WorldHeader {
            magic: WORLD_MAGIC,
            version: FORMAT_VERSION,
            flags: 0,
            num_crates: entries.len() as u32,
            num_ws_crates: 1,
            num_ws_files: 0,
            num_ws_fns: 0,
            num_global_impls: 0,
            num_ident_keys: 0,
            num_crate_deps: 0,
            semantic_version: crate::format::SEMANTIC_VERSION,
            ws_root_off,
            shards_dir_off,
            crates_off: crates_off as u32,
            crates_len: crates_bytes.len() as u32,
            crate_deps_off: crates_off as u32,
            crate_deps_len: 0,
            rev_deps_off: crates_off as u32,
            rev_deps_len: 0,
            cfg_bits_off: crates_off as u32,
            cfg_bits_len: 0,
            ws_files_off: crates_off as u32,
            ws_files_len: 0,
            ws_fn_spans_off: crates_off as u32,
            ws_fn_spans_len: 0,
            ws_str_pool_off: ws_str_off as u32,
            ws_str_pool_len: sp_bytes.len() as u32,
            impls_off: crates_off as u32,
            impls_len: 0,
            impls_by_self_off: crates_off as u32,
            impls_by_self_len: 0,
            sym_fst_off: fst_off as u32,
            sym_fst_len: empty_fst.len() as u32,
            sym_multi_off: ident_offs_off as u32,
            sym_multi_len: 0,
            ident_hashes_off: ident_offs_off as u32,
            ident_hashes_len: 0,
            ident_offs_off: ident_offs_off as u32,
            ident_offs_len: 4,
            ident_postings_off: (ident_offs_off + 4) as u32,
            ident_postings_len: 0,
        };

        let mut buf = Vec::new();
        buf.extend_from_slice(bytemuck::bytes_of(&header));
        buf.resize(crates_off, 0);
        buf.extend_from_slice(crates_bytes);
        buf.resize(ws_str_off, 0);
        buf.extend_from_slice(&sp_bytes);
        buf.resize(fst_off, 0);
        buf.extend_from_slice(&empty_fst);
        buf.resize(ident_offs_off, 0);
        buf.extend_from_slice(&0u32.to_le_bytes());
        let hash = blake3::hash(&buf);
        buf.extend_from_slice(hash.as_bytes());
        let world_path = ws_dir.join("world.ridx");
        fs::write(&world_path, buf).unwrap();

        let world = Arc::new(MmapWorld::open(&world_path).expect("valid world"));
        let cache = ShardCache::with_max_external_shards(world, 3);

        // Load workspace (0), sysroot (1), and all 6 externals (2..=7).
        for cid in 0..=7u16 {
            assert!(cache.get_shard(cid).is_some(), "shard {cid} must load");
        }
        // Workspace + sysroot (2 pinned) + at most 3 external shards => <= 5 total!
        assert!(
            cache.loaded_shard_count() <= 5,
            "external shard cap must bound total loaded shards: {}",
            cache.loaded_shard_count()
        );
        // Workspace & sysroot must still be present, and the most recent external (7) too.
        {
            let guard = cache.shards.read().unwrap();
            assert!(guard.contains_key(&0), "workspace shard must stay pinned");
            assert!(guard.contains_key(&1), "sysroot shard must stay pinned");
            assert!(
                guard.contains_key(&7),
                "newest external shard must stay hot"
            );
        }
        // Evicted cold external shards re-load seamlessly on demand.
        assert_eq!(cache.get_shard(2).unwrap().view().crate_name(), "ext_a");
        assert!(cache.loaded_shard_count() <= 5);
        assert_eq!(cache.external_count.load(Ordering::Relaxed), 3);

        // Verify exact LRU victim selection: after loading 2 (replacing 5 -> cached externals are {6, 7, 2}),
        // touch 6 so 7 becomes the true LRU, then load 3 -> 7 must be evicted while 6 and 2 stay cached!
        assert_eq!(cache.get_shard(6).unwrap().view().crate_name(), "ext_e");
        assert_eq!(cache.get_shard(3).unwrap().view().crate_name(), "ext_b");
        {
            let guard = cache.shards.read().unwrap();
            assert!(guard.contains_key(&0), "workspace shard must stay pinned");
            assert!(guard.contains_key(&1), "sysroot shard must stay pinned");
            assert!(guard.contains_key(&2), "recently loaded ext_a must stay");
            assert!(guard.contains_key(&6), "recently touched ext_e must stay");
            assert!(guard.contains_key(&3), "newly loaded ext_b must stay");
            assert!(!guard.contains_key(&7), "true LRU ext_f must be evicted");
        }
        assert_eq!(cache.external_count.load(Ordering::Relaxed), 3);

        cache.advise_external_cold();
        assert_eq!(cache.loaded_shard_count(), 0);
        assert_eq!(cache.external_count.load(Ordering::Relaxed), 0);

        // Re-loading after idle purge accurately tracks `external_count` again.
        assert!(cache.get_shard(2).is_some());
        assert_eq!(cache.external_count.load(Ordering::Relaxed), 1);
        assert_eq!(cache.missing_shard_count(), 0);
        assert!(cache.last_missing_shard().is_none());

        // Deleting an uncached external shard increments missing_shard_count and records its path.
        let shard3_path = cache.world().shard_path_for(3).unwrap();
        fs::remove_file(&shard3_path).unwrap();
        assert!(cache.get_shard(3).is_none());
        assert_eq!(cache.missing_shard_count(), 1);
        assert_eq!(cache.last_missing_shard(), Some((3, shard3_path.clone())));
        cache.reset_missing_shard_count();
        assert_eq!(cache.missing_shard_count(), 0);
        assert!(cache.last_missing_shard().is_none());

        // Replacing an uncached shard with another valid shard (wrong crate_blake3) also rejects & records.
        let shard4_path = cache.world().shard_path_for(4).unwrap();
        fs::copy(&shard4_path, &shard3_path).unwrap();
        assert!(cache.get_shard(3).is_none());
        assert_eq!(cache.missing_shard_count(), 1);
        assert_eq!(cache.last_missing_shard(), Some((3, shard3_path)));
        cache.reset_missing_shard_count();

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn inspect_world_header_distinguishes_format_and_semantic_versions() {
        let valid = minimal_valid_world_bytes();
        let hdr_sz = std::mem::size_of::<WorldHeader>();

        // 1. Valid v1/s1 world
        let p_ok = write_tmp("inspect-ok", &valid);
        let info = inspect_world_header(&p_ok).expect("inspect valid world");
        assert_eq!(info.format_version, FORMAT_VERSION);
        assert_eq!(info.semantic_version, crate::format::SEMANTIC_VERSION);
        assert_eq!(info.byte_len, valid.len() as u64);
        assert_eq!(info.checksum, valid[valid.len() - 32..]);
        let _ = fs::remove_file(&p_ok);

        // 2. Semantic version mismatch: inspect succeeds with exact version, MmapWorld::open STILL succeeds!
        let mut sem_mismatch = valid.clone();
        {
            let hdr: &mut WorldHeader = bytemuck::from_bytes_mut(&mut sem_mismatch[..hdr_sz]);
            hdr.semantic_version = crate::format::SEMANTIC_VERSION + 7;
        }
        let p_sem = write_tmp("inspect-sem", &sem_mismatch);
        let sem_info = inspect_world_header(&p_sem).expect("inspect semantic mismatch");
        assert_eq!(sem_info.format_version, FORMAT_VERSION);
        assert_eq!(
            sem_info.semantic_version,
            crate::format::SEMANTIC_VERSION + 7
        );
        let w_sem = MmapWorld::open(&p_sem)
            .expect("MmapWorld::open must allow semantic mismatch for --fresh allow");
        assert_eq!(
            w_sem.semantic_version(),
            crate::format::SEMANTIC_VERSION + 7
        );
        let _ = fs::remove_file(&p_sem);

        // 3. Binary format mismatch: inspect succeeds with exact version, MmapWorld::open rejects!
        let mut fmt_mismatch = valid.clone();
        {
            let hdr: &mut WorldHeader = bytemuck::from_bytes_mut(&mut fmt_mismatch[..hdr_sz]);
            hdr.version = FORMAT_VERSION + 3;
        }
        let p_fmt = write_tmp("inspect-fmt", &fmt_mismatch);
        let fmt_info = inspect_world_header(&p_fmt).expect("inspect format mismatch");
        assert_eq!(fmt_info.format_version, FORMAT_VERSION + 3);
        assert!(MmapWorld::open(&p_fmt).is_err());
        let _ = fs::remove_file(&p_fmt);

        // 4. Windows pointer-indirected snapshot resolves seamlessly in inspect_world_header.
        let p_snap = write_tmp("inspect-ptr-snap", &valid);
        let p_ptr = p_snap.with_file_name(format!(
            "rsym-world-ptr-{}-{}.ridx",
            std::process::id(),
            TMP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let snap_name = p_snap.file_name().unwrap().to_str().unwrap();
        fs::write(&p_ptr, format!("RSYM_PTR\n{snap_name}\n")).unwrap();
        let ptr_info = inspect_world_header(&p_ptr).expect("inspect pointer-indirected world");
        assert_eq!(ptr_info.format_version, FORMAT_VERSION);
        assert_eq!(ptr_info.semantic_version, crate::format::SEMANTIC_VERSION);
        assert_eq!(ptr_info.byte_len, valid.len() as u64);
        let _ = fs::remove_file(&p_ptr);
        let _ = fs::remove_file(&p_snap);

        // 5. Bad magic: inspect rejects as InvalidData
        let mut bad_magic = valid;
        bad_magic[0] = b'X';
        let p_magic = write_tmp("inspect-magic", &bad_magic);
        assert!(inspect_world_header(&p_magic).is_err());
        let _ = fs::remove_file(&p_magic);
    }

    #[test]
    fn decode_ident_postings_u32_handles_file_ids_above_65535_with_zero_overhead_below() {
        use crate::format::{CTX_METHOD_CALL, CTX_PATH_SEG, encode_varint, hash64_str};

        let empty_fst = fst::MapBuilder::memory().into_inner().unwrap();
        let ident_hash = hash64_str("LargeRepoSymbol");
        let entries: Vec<(u32, u16, u8)> = vec![
            (0, 1, CTX_PATH_SEG),
            (65_535, 3, CTX_METHOD_CALL),
            (65_536, 0, CTX_PATH_SEG),
            (100_000, u16::MAX, CTX_PATH_SEG | CTX_METHOD_CALL),
        ];
        let mut postings = Vec::new();
        let mut prev = 0u64;
        for &(gfile, fn_idx, ctx) in &entries {
            let key = (u64::from(gfile) << 16) | u64::from(fn_idx);
            encode_varint(key - prev, &mut postings);
            postings.push(ctx);
            prev = key;
        }
        // Verify zero-overhead property for `gfile < 65_536`: u64 key == u32 key byte-for-byte.
        let mut postings_u32_check = Vec::new();
        let k0_u32: u32 = 1;
        encode_varint(u64::from(k0_u32), &mut postings_u32_check);
        postings_u32_check.push(CTX_PATH_SEG);
        assert!(postings.starts_with(&postings_u32_check));

        let hdr_sz = std::mem::size_of::<WorldHeader>();
        let align8 = |n: usize| (n + 7) & !7;
        let fst_off = align8(hdr_sz);
        let ident_hashes_off = align8(fst_off + empty_fst.len());
        let ident_offs_off = align8(ident_hashes_off + 8);
        let ident_postings_off = ident_offs_off + 8;

        let header = WorldHeader {
            magic: WORLD_MAGIC,
            version: FORMAT_VERSION,
            flags: 0,
            num_crates: 0,
            num_ws_crates: 0,
            num_ws_files: 0,
            num_ws_fns: 0,
            num_global_impls: 0,
            num_ident_keys: 1,
            num_crate_deps: 0,
            semantic_version: crate::format::SEMANTIC_VERSION,
            ws_root_off: 0,
            shards_dir_off: 0,
            crates_off: hdr_sz as u32,
            crates_len: 0,
            crate_deps_off: hdr_sz as u32,
            crate_deps_len: 0,
            rev_deps_off: hdr_sz as u32,
            rev_deps_len: 0,
            cfg_bits_off: hdr_sz as u32,
            cfg_bits_len: 0,
            ws_files_off: hdr_sz as u32,
            ws_files_len: 0,
            ws_fn_spans_off: hdr_sz as u32,
            ws_fn_spans_len: 0,
            ws_str_pool_off: hdr_sz as u32,
            ws_str_pool_len: 0,
            impls_off: hdr_sz as u32,
            impls_len: 0,
            impls_by_self_off: hdr_sz as u32,
            impls_by_self_len: 0,
            sym_fst_off: fst_off as u32,
            sym_fst_len: empty_fst.len() as u32,
            sym_multi_off: ident_hashes_off as u32,
            sym_multi_len: 0,
            ident_hashes_off: ident_hashes_off as u32,
            ident_hashes_len: 8,
            ident_offs_off: ident_offs_off as u32,
            ident_offs_len: 8,
            ident_postings_off: ident_postings_off as u32,
            ident_postings_len: postings.len() as u32,
        };

        let mut buf = Vec::new();
        buf.extend_from_slice(bytemuck::bytes_of(&header));
        buf.resize(fst_off, 0);
        buf.extend_from_slice(&empty_fst);
        buf.resize(ident_hashes_off, 0);
        buf.extend_from_slice(&ident_hash.to_le_bytes());
        buf.resize(ident_offs_off, 0);
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&(postings.len() as u32).to_le_bytes());
        buf.extend_from_slice(&postings);
        let digest = blake3::hash(&buf);
        buf.extend_from_slice(digest.as_bytes());

        let p = write_tmp("wide-postings", &buf);
        let world = MmapWorld::open(&p).expect("open wide-postings world");
        let mut decoded_u32 = Vec::new();
        world.decode_ident_postings_u32(ident_hash, &mut decoded_u32);
        assert_eq!(decoded_u32, entries);

        let mut decoded_u16 = Vec::new();
        world.decode_ident_postings(ident_hash, &mut decoded_u16);
        assert_eq!(
            decoded_u16,
            vec![(0, 1, CTX_PATH_SEG), (65_535, 3, CTX_METHOD_CALL)],
            "legacy u16 decoder must skip >u16::MAX entries instead of wrapping"
        );
        let _ = fs::remove_file(&p);
    }

    #[test]
    fn ws_file_path_u32_resolves_ids_above_65535_without_wraparound() {
        let empty_fst = fst::MapBuilder::memory().into_inner().unwrap();
        let mut str_pool = crate::format::StringPoolBuilder::new();
        let p0 = str_pool.intern("crates/first/src/lib.rs");
        let p_pad = str_pool.intern("crates/pad/src/filler.rs");
        let p_65535 = str_pool.intern("crates/edge/src/f65535.rs");
        let p_65536 = str_pool.intern("crates/wide/src/f65536.rs");
        let p_65539 = str_pool.intern("crates/wide/src/f65539.rs");
        let str_pool_bytes = str_pool.into_bytes();

        let total_files: usize = 65_540;
        let mut ws_files = Vec::with_capacity(total_files);
        for i in 0..total_files {
            let path_off = match i {
                0 => p0,
                65_535 => p_65535,
                65_536 => p_65536,
                65_539 => p_65539,
                _ => p_pad,
            };
            ws_files.push(WsFileEntry {
                path_off,
                fn_base: 0,
                crate_id: 0,
                fn_count: 0,
                byte_len: 16,
            });
        }

        let hdr_sz = std::mem::size_of::<WorldHeader>();
        let align8 = |n: usize| (n + 7) & !7;
        let ws_files_off = align8(hdr_sz);
        let ws_files_bytes: &[u8] = bytemuck::cast_slice(&ws_files);
        let str_pool_off = align8(ws_files_off + ws_files_bytes.len());
        let fst_off = align8(str_pool_off + str_pool_bytes.len());
        let ident_offs_off = align8(fst_off + empty_fst.len());

        let header = WorldHeader {
            magic: WORLD_MAGIC,
            version: FORMAT_VERSION,
            flags: 0,
            num_crates: 0,
            num_ws_crates: 0,
            num_ws_files: total_files as u32,
            num_ws_fns: 0,
            num_global_impls: 0,
            num_ident_keys: 0,
            num_crate_deps: 0,
            semantic_version: crate::format::SEMANTIC_VERSION,
            ws_root_off: 0,
            shards_dir_off: 0,
            crates_off: hdr_sz as u32,
            crates_len: 0,
            crate_deps_off: hdr_sz as u32,
            crate_deps_len: 0,
            rev_deps_off: hdr_sz as u32,
            rev_deps_len: 0,
            cfg_bits_off: hdr_sz as u32,
            cfg_bits_len: 0,
            ws_files_off: ws_files_off as u32,
            ws_files_len: ws_files_bytes.len() as u32,
            ws_fn_spans_off: ws_files_off as u32,
            ws_fn_spans_len: 0,
            ws_str_pool_off: str_pool_off as u32,
            ws_str_pool_len: str_pool_bytes.len() as u32,
            impls_off: str_pool_off as u32,
            impls_len: 0,
            impls_by_self_off: str_pool_off as u32,
            impls_by_self_len: 0,
            sym_fst_off: fst_off as u32,
            sym_fst_len: empty_fst.len() as u32,
            sym_multi_off: ident_offs_off as u32,
            sym_multi_len: 0,
            ident_hashes_off: ident_offs_off as u32,
            ident_hashes_len: 0,
            ident_offs_off: ident_offs_off as u32,
            ident_offs_len: 4,
            ident_postings_off: (ident_offs_off + 4) as u32,
            ident_postings_len: 0,
        };

        let mut buf = Vec::new();
        buf.extend_from_slice(bytemuck::bytes_of(&header));
        buf.resize(ws_files_off, 0);
        buf.extend_from_slice(ws_files_bytes);
        buf.resize(str_pool_off, 0);
        buf.extend_from_slice(&str_pool_bytes);
        buf.resize(fst_off, 0);
        buf.extend_from_slice(&empty_fst);
        buf.resize(ident_offs_off, 0);
        buf.extend_from_slice(&0u32.to_le_bytes());
        let digest = blake3::hash(&buf);
        buf.extend_from_slice(digest.as_bytes());

        let p = write_tmp("wide-ws-files", &buf);
        let world = MmapWorld::open(&p).expect("open wide-ws-files world");
        assert_eq!(world.ws_files().len(), total_files);
        assert_eq!(world.ws_file_path(0), "crates/first/src/lib.rs");
        assert_eq!(world.ws_file_path_u32(0), "crates/first/src/lib.rs");
        assert_eq!(world.ws_file_path(65_535), "crates/edge/src/f65535.rs");
        assert_eq!(world.ws_file_path_u32(65_535), "crates/edge/src/f65535.rs");
        assert_eq!(world.ws_file_path_u32(65_536), "crates/wide/src/f65536.rs");
        assert_eq!(world.ws_file_path_u32(65_539), "crates/wide/src/f65539.rs");
        assert_eq!(world.ws_file_path_u32(65_540), "");
        let _ = fs::remove_file(&p);
    }
}
