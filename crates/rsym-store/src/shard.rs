//! Zero-copy `bytemuck` readers (`ShardSliceView` and `MmapShard`) for per-crate `.ridx` shards,
//! plus `madvise` cold-page reclaim helper.

use std::fs::File;
use std::io;
use std::path::Path;

use memmap2::Mmap;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::format::{
    DEF_FLAG_OUTLINE_MOD, DefKind, DefRecord, FILE_FLAG_UNATTACHED, FORMAT_VERSION, ImplRecord,
    ImportEdge, SHARD_MAGIC, ShardFileEntry, ShardHeader, read_pool_str, read_sig_entry,
    read_sig_entry_meta, unpack_kind, validate_section,
};

/// Zero-copy borrowed view over a `.ridx` byte slice (either `Mmap` or reusable `Vec<u8>`).
pub struct ShardSliceView<'a> {
    bytes: &'a [u8],
    header: &'a ShardHeader,
}

impl<'a> ShardSliceView<'a> {
    pub fn parse(bytes: &'a [u8]) -> io::Result<Self> {
        let hdr_sz = std::mem::size_of::<ShardHeader>();
        if bytes.len() < hdr_sz + 32 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "shard too short",
            ));
        }
        let header: &ShardHeader = bytemuck::try_from_bytes(&bytes[..hdr_sz]).map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("misaligned shard header: {e}"),
            )
        })?;
        if header.magic != SHARD_MAGIC || header.version != FORMAT_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("bad shard magic or version {}", header.version),
            ));
        }
        let body_len = bytes.len() - 32;
        let n_files = validate_section::<ShardFileEntry>(
            bytes,
            hdr_sz,
            body_len,
            header.files_off,
            header.files_len,
            "shard.files",
        )?;
        let n_defs = validate_section::<DefRecord>(
            bytes,
            hdr_sz,
            body_len,
            header.defs_off,
            header.defs_len,
            "shard.defs",
        )?;
        let n_impls = validate_section::<ImplRecord>(
            bytes,
            hdr_sz,
            body_len,
            header.impls_off,
            header.impls_len,
            "shard.impls",
        )?;
        let n_imports = validate_section::<ImportEdge>(
            bytes,
            hdr_sz,
            body_len,
            header.imports_off,
            header.imports_len,
            "shard.imports",
        )?;
        let n_cfgs = validate_section::<u32>(
            bytes,
            hdr_sz,
            body_len,
            header.cfgs_off,
            header.cfgs_len,
            "shard.cfgs",
        )?;
        let _ = validate_section::<u8>(
            bytes,
            hdr_sz,
            body_len,
            header.str_pool_off,
            header.str_pool_len,
            "shard.str_pool",
        )?;
        let _ = validate_section::<u8>(
            bytes,
            hdr_sz,
            body_len,
            header.sig_pool_off,
            header.sig_pool_len,
            "shard.sig_pool",
        )?;
        if n_files != header.num_files as usize
            || n_defs != header.num_defs as usize
            || n_impls != header.num_impls as usize
            || n_imports != header.num_imports as usize
            || n_cfgs != header.num_cfgs as usize
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "shard header counts do not match section byte lengths",
            ));
        }
        Ok(Self { bytes, header })
    }

    /// Verify trailing 32-byte BLAKE3 checksum of the shard file.
    pub fn verify_checksum(&self) -> bool {
        if self.bytes.len() < 32 {
            return false;
        }
        let body = &self.bytes[..self.bytes.len() - 32];
        let expected = &self.bytes[self.bytes.len() - 32..];
        blake3::hash(body).as_bytes() == expected
    }

    #[inline]
    pub fn header(&self) -> &'a ShardHeader {
        self.header
    }

    #[inline]
    pub fn files(&self) -> &'a [ShardFileEntry] {
        let s = self.header.files_off as usize;
        let e = s + self.header.files_len as usize;
        bytemuck::cast_slice(&self.bytes[s..e])
    }

    #[inline]
    pub fn defs(&self) -> &'a [DefRecord] {
        let s = self.header.defs_off as usize;
        let e = s + self.header.defs_len as usize;
        bytemuck::cast_slice(&self.bytes[s..e])
    }

    #[inline]
    pub fn impls(&self) -> &'a [ImplRecord] {
        let s = self.header.impls_off as usize;
        let e = s + self.header.impls_len as usize;
        bytemuck::cast_slice(&self.bytes[s..e])
    }

    #[inline]
    pub fn imports(&self) -> &'a [ImportEdge] {
        let s = self.header.imports_off as usize;
        let e = s + self.header.imports_len as usize;
        bytemuck::cast_slice(&self.bytes[s..e])
    }

    #[inline]
    pub fn cfgs(&self) -> &'a [u32] {
        let s = self.header.cfgs_off as usize;
        let e = s + self.header.cfgs_len as usize;
        bytemuck::cast_slice(&self.bytes[s..e])
    }

    #[inline]
    pub fn str_pool(&self) -> &'a [u8] {
        let s = self.header.str_pool_off as usize;
        let e = s + self.header.str_pool_len as usize;
        &self.bytes[s..e]
    }

    #[inline]
    pub fn sig_pool(&self) -> &'a [u8] {
        let s = self.header.sig_pool_off as usize;
        let e = s + self.header.sig_pool_len as usize;
        &self.bytes[s..e]
    }

    #[inline]
    pub fn str_at(&self, off: u32) -> &'a str {
        read_pool_str(self.str_pool(), off)
    }

    #[inline]
    pub fn crate_name(&self) -> &'a str {
        self.str_at(self.header.crate_name_off)
    }

    #[inline]
    pub fn def_name(&self, def: &DefRecord) -> &'a str {
        self.str_at(def.name_off)
    }

    #[inline]
    pub fn file_path(&self, file_id: u16) -> &'a str {
        self.files()
            .get(file_id as usize)
            .map(|f| self.str_at(f.path_off))
            .unwrap_or("")
    }

    /// Returns `(cfg_id, param_count, signature_text)` for a `DefRecord`.
    /// `param_count` is `PARAM_COUNT_UNKNOWN` (`0xFF`) for non-functions or variadic/cfg-gated params.
    #[inline]
    pub fn def_sig_meta(&self, def: &DefRecord) -> (u16, u8, &'a str) {
        read_sig_entry_meta(self.sig_pool(), def.sig_off)
    }

    /// Returns `(cfg_id, signature_text)` for a `DefRecord`.
    #[inline]
    pub fn def_sig(&self, def: &DefRecord) -> (u16, &'a str) {
        read_sig_entry(self.sig_pool(), def.sig_off)
    }

    /// Returns the raw `#[cfg(...)]` expression string for `cfg_id` (`0` -> `""`).
    #[inline]
    pub fn cfg_expr(&self, cfg_id: u16) -> &'a str {
        if cfg_id == 0 {
            return "";
        }
        self.cfgs()
            .get(cfg_id as usize)
            .map(|&off| self.str_at(off))
            .unwrap_or("")
    }

    #[inline]
    pub fn import_path(&self, edge: &ImportEdge) -> &'a str {
        self.str_at(edge.path_off)
    }

    #[inline]
    pub fn import_alias(&self, edge: &ImportEdge) -> &'a str {
        self.str_at(edge.alias_name)
    }
}

/// Owned memory-mapped `.ridx` shard (`fd` closed immediately after `mmap`).
pub struct MmapShard {
    mmap: Mmap,
}

impl MmapShard {
    pub fn open(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        // SAFETY: Shards are strictly immutable (written to `.tmp` and atomically renamed).
        let mmap = unsafe { Mmap::map(&file)? };
        drop(file); // Release fd immediately; POSIX keeps mapping valid.
        let _ = ShardSliceView::parse(&mmap)?;
        Ok(Self { mmap })
    }

    #[inline]
    pub fn view(&self) -> ShardSliceView<'_> {
        ShardSliceView::parse(&self.mmap).expect("validated on open")
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.mmap.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.mmap.is_empty()
    }

    /// Hint the OS to release clean resident pages for this read-only file mapping (`MADV_DONTNEED`).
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

    /// No-op on non-Unix platforms.
    #[cfg(not(unix))]
    pub fn advise_cold(&self) {}
}

/// Rebinds attached submodule files whose original outline `mod foo;` declaration (or declaring
/// file) is `#[cfg]`-inactive to an active sibling outline `mod foo;` declaration in the same
/// crate (e.g. `#[cfg(doc)] mod unix;` vs `#[cfg(all(not(doc), unix))] mod unix;`).
#[derive(Default)]
pub struct SiblingModRebinds<'a> {
    rebound_pmod: FxHashMap<u32, u32>,
    replaced_clauses: FxHashSet<&'a str>,
    clause_active: FxHashMap<&'a str, bool>,
}

impl<'a> SiblingModRebinds<'a> {
    pub fn build(view: &'a ShardSliceView<'a>, is_cfg_active: impl Fn(u16) -> bool) -> Self {
        Self::build_inner(view, &is_cfg_active)
    }

    fn build_inner(view: &'a ShardSliceView<'a>, is_cfg_active: &dyn Fn(u16) -> bool) -> Self {
        let files = view.files();
        let defs = view.defs();
        let has_inactive_attached = files.iter().skip(1).any(|f| {
            (f.file_flags & FILE_FLAG_UNATTACHED) == 0
                && f.parent_mod_def != u32::MAX
                && (f.parent_mod_def as usize) < defs.len()
                && (!is_cfg_active((f.file_flags >> 16) as u16)
                    || !is_cfg_active(view.def_sig(&defs[f.parent_mod_def as usize]).0))
        });
        if !has_inactive_attached {
            return Self::default();
        }
        let mut active_outline: FxHashMap<(u16, u32, &'a str), (u32, bool)> = FxHashMap::default();
        let mut active_outline_by_file: FxHashMap<(u16, &'a str), (u32, bool)> =
            FxHashMap::default();
        for (idx, d) in defs.iter().enumerate() {
            if unpack_kind(d.kind_flags) == DefKind::Module
                && (d.kind_flags & DEF_FLAG_OUTLINE_MOD) != 0
            {
                let d_cfg = view.def_sig(d).0;
                if is_cfg_active(d_cfg) {
                    let name = view.def_name(d);
                    let uncond = d_cfg == 0;
                    active_outline
                        .entry((d.file_id, d.parent_def, name))
                        .and_modify(|e| {
                            if uncond && !e.1 {
                                *e = (idx as u32, true);
                            }
                        })
                        .or_insert((idx as u32, uncond));
                    active_outline_by_file
                        .entry((d.file_id, name))
                        .and_modify(|e| {
                            if uncond && !e.1 {
                                *e = (idx as u32, true);
                            }
                        })
                        .or_insert((idx as u32, uncond));
                }
            }
        }
        let mut bound_pmods: FxHashSet<u32> = FxHashSet::default();
        let mut path_to_fid: FxHashMap<std::path::PathBuf, u16> = FxHashMap::default();
        for (fid, f) in files.iter().enumerate() {
            if (f.file_flags & FILE_FLAG_UNATTACHED) == 0 {
                if f.parent_mod_def != u32::MAX {
                    bound_pmods.insert(f.parent_mod_def);
                }
                path_to_fid.insert(
                    Path::new(view.file_path(fid as u16)).to_path_buf(),
                    fid as u16,
                );
            }
        }
        let mut out = Self::default();
        let push_clauses = |cfg_id: u16, set: &mut FxHashSet<&'a str>| {
            if cfg_id != 0 {
                for clause in rsym_cfg::split_top_level_semicolons(view.cfg_expr(cfg_id)) {
                    let c = clause.trim();
                    if !c.is_empty() {
                        set.insert(c);
                    }
                }
            }
        };
        for (fid, f) in files.iter().enumerate().skip(1) {
            if (f.file_flags & FILE_FLAG_UNATTACHED) != 0 || f.parent_mod_def == u32::MAX {
                continue;
            }
            let pmod = f.parent_mod_def;
            let Some(d) = defs.get(pmod as usize) else {
                continue;
            };
            if unpack_kind(d.kind_flags) != DefKind::Module
                || (d.kind_flags & DEF_FLAG_OUTLINE_MOD) == 0
            {
                continue;
            }
            let old_cfg = view.def_sig(d).0;
            let old_cfg_active = is_cfg_active(old_cfg);
            let old_decl_fcfg = files
                .get(d.file_id as usize)
                .map_or(0u16, |df| (df.file_flags >> 16) as u16);
            let old_decl_file_active = is_cfg_active(old_decl_fcfg);
            if old_cfg_active && old_decl_file_active {
                continue;
            }
            // 1. Same declaring file & parent module (e.g. `#[cfg(doc)] mod unix;` vs
            //    `#[cfg(all(not(doc), target_family = "unix"))] mod unix;`).
            //    NEVER steal an active `mod` decl that is already bound to a different file
            //    (e.g. `#[path = "windows.rs"] #[cfg(windows)] mod imp;` vs `#[path = "unix/mod.rs"] #[cfg(unix)] mod imp;`)!
            let mut found_alt = if !old_cfg_active {
                active_outline
                    .get(&(d.file_id, d.parent_def, view.def_name(d)))
                    .map(|&(alt, _)| alt)
                    .filter(|alt| !bound_pmods.contains(alt))
            } else {
                None
            };
            // 2. Natural parent module file overriding a foreign `#[path = "../..."]` decl whose
            //    declaring file is cfg-inactive (e.g. `std/src/os/unix/ffi/os_str.rs` linked via
            //    `fortanix_sgx/ffi.rs` instead of `unix/ffi/mod.rs`).
            if found_alt.is_none() && !old_decl_file_active {
                let fp = Path::new(view.file_path(fid as u16));
                let (mod_name_opt, parent_dir_opt) =
                    if fp.file_name().and_then(|s| s.to_str()) == Some("mod.rs") {
                        let p = fp.parent();
                        (
                            p.and_then(|d| d.file_name()).and_then(|s| s.to_str()),
                            p.and_then(|d| d.parent()),
                        )
                    } else {
                        (fp.file_stem().and_then(|s| s.to_str()), fp.parent())
                    };
                if let (Some(mname), Some(pdir)) = (mod_name_opt, parent_dir_opt) {
                    let candidates = [
                        Some(pdir.join("mod.rs")),
                        pdir.file_name().map(|_| pdir.with_extension("rs")),
                        Some(pdir.join("lib.rs")),
                        Some(pdir.join("main.rs")),
                    ];
                    for cand in candidates.into_iter().flatten() {
                        if let Some(&nat_fid) = path_to_fid.get(&cand)
                            && nat_fid != d.file_id
                            && let Some(&(alt, _)) = active_outline_by_file.get(&(nat_fid, mname))
                            && !bound_pmods.contains(&alt)
                        {
                            found_alt = Some(alt);
                            break;
                        }
                    }
                }
            }
            if let Some(alt) = found_alt {
                out.rebound_pmod.insert(pmod, alt);
                push_clauses(old_cfg, &mut out.replaced_clauses);
                if !old_decl_file_active {
                    push_clauses(old_decl_fcfg, &mut out.replaced_clauses);
                }
            }
        }
        if !out.rebound_pmod.is_empty() {
            for cid in 0..view.cfgs().len() {
                let s = view.cfg_expr(cid as u16).trim();
                if !s.is_empty() {
                    out.clause_active.insert(s, is_cfg_active(cid as u16));
                }
            }
        }
        out
    }

    #[inline]
    pub fn remap(&self, id: u32) -> u32 {
        if self.rebound_pmod.is_empty() {
            id
        } else {
            self.rebound_pmod.get(&id).copied().unwrap_or(id)
        }
    }

    pub fn file_cfg_active_after_rebind(&self, raw: &str) -> bool {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return true;
        }
        for part in rsym_cfg::split_top_level_semicolons(trimmed) {
            let p = part.trim();
            if p.is_empty() || self.replaced_clauses.contains(p) {
                continue;
            }
            if !self.clause_active.get(p).copied().unwrap_or(false) {
                return false;
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{decode_varint, read_pool_str, read_sig_entry_meta};

    fn minimal_valid_shard_bytes() -> Vec<u8> {
        let hdr_sz = std::mem::size_of::<ShardHeader>() as u32;
        let header = ShardHeader {
            magic: SHARD_MAGIC,
            version: FORMAT_VERSION,
            flags: 0,
            crate_blake3: [0u8; 32],
            crate_name_off: 0,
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
            str_pool_len: 0,
            sig_pool_off: hdr_sz,
            sig_pool_len: 0,
        };
        let mut buf = Vec::new();
        buf.extend_from_slice(bytemuck::bytes_of(&header));
        let hash = blake3::hash(&buf);
        buf.extend_from_slice(hash.as_bytes());
        buf
    }

    #[test]
    fn shard_parse_rejects_malformed_sections_and_misalignment() {
        let valid = minimal_valid_shard_bytes();
        assert!(ShardSliceView::parse(&valid).is_ok());

        // Truncated
        assert!(ShardSliceView::parse(&valid[..16]).is_err());

        // Unaligned input slice
        let mut padded = vec![0u8];
        padded.extend_from_slice(&valid);
        assert!(ShardSliceView::parse(&padded[1..]).is_err());

        // Out-of-bounds defs_len
        let mut oob = valid.clone();
        let hdr: &mut ShardHeader =
            bytemuck::from_bytes_mut(&mut oob[..std::mem::size_of::<ShardHeader>()]);
        hdr.num_defs = 1;
        hdr.defs_len = std::mem::size_of::<DefRecord>() as u32;
        assert!(ShardSliceView::parse(&oob).is_err());

        // Non-divisible section length
        let mut bad_div = valid.clone();
        bad_div.splice(
            std::mem::size_of::<ShardHeader>()..std::mem::size_of::<ShardHeader>(),
            [0u8; 16],
        );
        let hdr: &mut ShardHeader =
            bytemuck::from_bytes_mut(&mut bad_div[..std::mem::size_of::<ShardHeader>()]);
        hdr.defs_len = 5;
        assert!(ShardSliceView::parse(&bad_div).is_err());

        // Misaligned section offset
        let mut bad_align = valid.clone();
        bad_align.splice(
            std::mem::size_of::<ShardHeader>()..std::mem::size_of::<ShardHeader>(),
            [0u8; 40],
        );
        let hdr: &mut ShardHeader =
            bytemuck::from_bytes_mut(&mut bad_align[..std::mem::size_of::<ShardHeader>()]);
        hdr.defs_off = std::mem::size_of::<ShardHeader>() as u32 + 1;
        hdr.defs_len = std::mem::size_of::<DefRecord>() as u32;
        hdr.num_defs = 1;
        assert!(ShardSliceView::parse(&bad_align).is_err());

        // Header count mismatch
        let mut bad_cnt = valid.clone();
        let hdr: &mut ShardHeader =
            bytemuck::from_bytes_mut(&mut bad_cnt[..std::mem::size_of::<ShardHeader>()]);
        hdr.num_files = 3;
        assert!(ShardSliceView::parse(&bad_cnt).is_err());

        // Malformed varint with >10 continuation bytes must not panic or overflow shift!
        let bad_varint = [0xFFu8; 20];
        let (_v, consumed) = decode_varint(&bad_varint);
        assert!(consumed <= 11);
        assert_eq!(read_pool_str(&bad_varint, 0), "");
        let (_, _, sig) = read_sig_entry_meta(&bad_varint, 1);
        assert_eq!(sig, "");
    }
}
