//! Lazy per-crate module tree (`CrateModTree`) constructed on demand from `MmapShard`
//! and filtered by `MmapWorld::is_cfg_active`.

use rsym_store::{
    DEF_FLAG_MACRO_USE, DEF_FLAG_OUTLINE_MOD, DefKind, FILE_FLAG_UNATTACHED,
    IMPORT_FLAG_EXTERN_CRATE, IMPORT_FLAG_GLOB, IMPORT_FLAG_MACRO_USE, IMPORT_FLAG_PUB, MmapWorld,
    ShardSliceView, Visibility, import_cfg_id, unpack_kind, unpack_vis,
};
use rustc_hash::FxHashMap;

use crate::sig::strip_raw_ident;

/// Sentinel module ID representing the crate root module (`lib.rs` / `main.rs`).
pub const MOD_ROOT: u32 = u32::MAX;

/// Parsed, cfg-active import or `extern crate` edge owned by a module.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedImport {
    pub path: Vec<String>,
    pub is_global: bool,
    pub alias: String,
    pub is_pub: bool,
    pub is_glob: bool,
    pub is_extern_crate: bool,
    pub is_macro_use: bool,
    /// Source file index inside the crate shard (`u16::MAX` for overlay imports).
    pub file_id: u16,
}

impl ParsedImport {
    /// Local identifier bound into the owning module's namespace, or `None` for globs / `as _`.
    #[inline]
    pub fn local_name(&self) -> Option<&str> {
        if self.is_glob {
            return None;
        }
        if !self.alias.is_empty() {
            if self.alias == "_" {
                return None;
            }
            return Some(&self.alias);
        }
        if self.is_extern_crate {
            return self.path.first().map(String::as_str);
        }
        self.path.last().map(String::as_str)
    }

    /// Return `true` iff this `#[macro_use] extern crate` allows importing `macro_name`.
    /// Bare `#[macro_use]` has `path.len() == 1`; explicit `#[macro_use(a, b)]` stores
    /// `["crate_name", "|", "a", "b"]` in `path` (0 extra bytes on `ParsedImport`!).
    pub fn macro_use_allows(&self, macro_name: &str) -> bool {
        if !self.is_extern_crate || !self.is_macro_use {
            return false;
        }
        if self.path.len() <= 1 || self.path.get(1).map(String::as_str) != Some("|") {
            return true;
        }
        self.path[2..].iter().any(|s| s == macro_name)
    }
}

const COMPACT_IMP_GLOBAL: u8 = 1 << 0;
const COMPACT_IMP_PUB: u8 = 1 << 1;
const COMPACT_IMP_GLOB: u8 = 1 << 2;
const COMPACT_IMP_EXTERN_CRATE: u8 = 1 << 3;
const COMPACT_IMP_MACRO_USE: u8 = 1 << 4;

#[derive(Copy, Clone, Debug)]
struct CompactImportEntry {
    seg_start: u32,
    seg_len: u16,
    file_id: u16,
    alias_off: u32,
    alias_len: u16,
    flags: u8,
}

/// Zero-allocation borrowed view of an active import stored in `CrateModTree`'s flat CSR pool.
#[derive(Copy, Clone, Debug)]
pub struct ImportRef<'a> {
    pool: &'a str,
    segs: &'a [(u32, u16)],
    pub is_global: bool,
    pub is_pub: bool,
    pub is_glob: bool,
    pub is_extern_crate: bool,
    pub is_macro_use: bool,
    pub file_id: u16,
    pub alias: &'a str,
}

impl<'a> ImportRef<'a> {
    #[inline]
    pub fn path_is_empty(&self) -> bool {
        self.segs.is_empty()
    }

    #[inline]
    fn seg_at(&self, idx: usize) -> Option<&'a str> {
        let &(off, len) = self.segs.get(idx)?;
        Some(&self.pool[off as usize..(off as usize + len as usize)])
    }

    #[inline]
    pub fn path_first(&self) -> Option<&'a str> {
        self.seg_at(0)
    }

    #[inline]
    pub fn path_last(&self) -> Option<&'a str> {
        self.segs.len().checked_sub(1).and_then(|i| self.seg_at(i))
    }

    #[inline]
    pub fn path_iter(&self) -> impl Iterator<Item = &'a str> + 'a {
        let pool = self.pool;
        self.segs
            .iter()
            .map(move |&(off, len)| &pool[off as usize..(off as usize + len as usize)])
    }

    #[inline]
    pub fn path_refs(&self) -> Vec<&'a str> {
        self.path_iter().collect()
    }

    #[inline]
    pub fn path_strings(&self) -> Vec<String> {
        self.path_iter().map(str::to_owned).collect()
    }

    #[inline]
    pub fn local_name(&self) -> Option<&'a str> {
        if self.is_glob {
            return None;
        }
        if !self.alias.is_empty() {
            if self.alias == "_" {
                return None;
            }
            return Some(self.alias);
        }
        if self.is_extern_crate {
            return self.path_first();
        }
        self.path_last()
    }

    pub fn macro_use_allows(&self, macro_name: &str) -> bool {
        if !self.is_extern_crate || !self.is_macro_use {
            return false;
        }
        if self.segs.len() <= 1 || self.seg_at(1) != Some("|") {
            return true;
        }
        self.path_iter().skip(2).any(|s| s == macro_name)
    }

    pub fn to_parsed(&self) -> ParsedImport {
        ParsedImport {
            path: self.path_strings(),
            is_global: self.is_global,
            alias: self.alias.to_owned(),
            is_pub: self.is_pub,
            is_glob: self.is_glob,
            is_extern_crate: self.is_extern_crate,
            is_macro_use: self.is_macro_use,
            file_id: self.file_id,
        }
    }
}

#[derive(Copy, Clone, Debug)]
struct ModItemEntry {
    name_off: u32,
    defs_start: u32,
    name_len: u16,
    defs_len: u16,
}

/// Zero-overhead sorted flat map (`Box<[(K, V)]>`) eliminating `FxHashMap` bucket/ctrl overhead
/// inside long-lived `CrateModTree`s (`O(log N)` binary search, contiguous single allocation).
#[derive(Clone, Debug, Default)]
pub struct SortedMap<K, V>(Box<[(K, V)]>);

impl<K: Ord, V> SortedMap<K, V> {
    fn from_sorted_dedup(entries: Vec<(K, V)>) -> Self {
        Self(entries.into_boxed_slice())
    }

    fn from_unsorted(mut entries: Vec<(K, V)>) -> Self {
        entries.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        Self(entries.into_boxed_slice())
    }

    #[inline]
    pub fn get(&self, key: &K) -> Option<&V> {
        self.0
            .binary_search_by(|(k, _)| k.cmp(key))
            .ok()
            .map(|i| &self.0[i].1)
    }

    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = (&K, &V)> {
        self.0.iter().map(|(k, v)| (k, v))
    }
}

impl<'a, K: Ord, V> IntoIterator for &'a SortedMap<K, V> {
    type Item = (&'a K, &'a V);
    type IntoIter = std::iter::Map<std::slice::Iter<'a, (K, V)>, fn(&'a (K, V)) -> (&'a K, &'a V)>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.0.iter().map(|(k, v)| (k, v))
    }
}

/// Lazy per-crate module hierarchy, active item lookup tables, imports, and container children.
/// Stored in compact flat CSR arrays + sorted flat maps to minimize steady-state heap footprint
/// when sysroot crates (`core` / `alloc` / `std`) or large workspaces are loaded.
pub struct CrateModTree {
    pub crate_id: u16,
    /// `file_id -> owning mod_def_id` (`MOD_ROOT` for crate root or unlinked files).
    pub file_to_mod: Box<[u32]>,
    /// Out-of-line `mod foo;` `DefRecord` index -> target `file_id`.
    pub mod_to_file: SortedMap<u32, u16>,
    /// `mod_def_id -> parent mod_def_id` (`MOD_ROOT` for top-level modules).
    pub mod_parent: SortedMap<u32, u32>,
    /// `mod_def_id -> (byte_off, byte_len)` slice inside `item_names`.
    mod_name_spans: SortedMap<u32, (u32, u16)>,
    /// Single contiguous deduplicated UTF-8 pool of all module & item names in this crate.
    item_names: Box<str>,
    /// Flat CSR array of `(name, defs)` entries sorted by `name` within each `mod_id` slice.
    mod_item_entries: Box<[ModItemEntry]>,
    /// Flat CSR array of `def_idx` values referenced by `mod_item_entries`.
    mod_item_defs: Box<[u32]>,
    /// `mod_def_id -> (entry_start, entry_len)` in `mod_item_entries`.
    mod_item_ranges: SortedMap<u32, (u32, u32)>,
    /// Deduplicated UTF-8 pool of all import path segments & aliases in this crate.
    import_str_pool: Box<str>,
    /// Flat CSR array of `(byte_off, byte_len)` slices into `import_str_pool`.
    import_seg_spans: Box<[(u32, u16)]>,
    /// Flat CSR array of compact 16-byte active imports grouped by owning `mod_def_id`.
    import_entries: Box<[CompactImportEntry]>,
    /// `mod_def_id -> (entry_start, entry_len)` in `import_entries`.
    mod_import_ranges: SortedMap<u32, (u32, u32)>,
    /// Flat CSR storage for `parent_def -> active child defs` (struct fields, enum variants, trait/impl assoc items).
    /// Stored as parallel `keys` + `offs` (`offs.len() == keys.len() + 1`, 8 bytes/parent vs 12 bytes).
    parent_children_keys: Box<[u32]>,
    parent_children_offs: Box<[u32]>,
    parent_children_data: Box<[u32]>,
    /// Flat CSR storage for active defs grouped by `file_id`, sorted by `span_start`
    /// (populated for workspace crates only; external/sysroot crates fall back to shard scan on demand).
    file_def_ranges: Box<[(u32, u32)]>,
    file_defs_data: Box<[u32]>,
    active_defs_bits: Box<[u64]>,
    num_defs: usize,
    active_files_bits: Box<[u64]>,
    num_files: usize,
}

#[inline]
fn pack_bitset(states: &[u8]) -> Box<[u64]> {
    let mut bits = vec![0u64; states.len().div_ceil(64)];
    for (i, &s) in states.iter().enumerate() {
        if s == 2 || s == 4 {
            bits[i >> 6] |= 1u64 << (i & 63);
        }
    }
    bits.into_boxed_slice()
}

#[inline]
fn bit_is_set(bits: &[u64], len: usize, idx: usize) -> bool {
    idx < len && ((bits[idx >> 6] >> (idx & 63)) & 1) != 0
}

impl CrateModTree {
    /// Build a cfg-filtered `CrateModTree` from a crate's shard view.
    pub fn build<'a>(world: &MmapWorld, crate_id: u16, shard: &ShardSliceView<'a>) -> Self {
        let files = shard.files();
        let defs = shard.defs();
        let imports = shard.imports();

        // 1. Compute transitive `#[cfg]` activity for files and defs.
        // State encoding: 0 = unknown, 1 = visiting (cycle guard), 2 = active (normal),
        // 3 = inactive, 4 = active (via sibling outline-mod rebind).
        let rebinds =
            rsym_store::SiblingModRebinds::build(shard, |cid| world.is_cfg_active(crate_id, cid));
        let mut file_state = vec![0u8; files.len()];
        let mut def_state = vec![0u8; defs.len()];

        fn eval_file(
            fid: usize,
            world: &MmapWorld,
            crate_id: u16,
            shard: &ShardSliceView<'_>,
            rebinds: &rsym_store::SiblingModRebinds<'_>,
            file_state: &mut [u8],
            def_state: &mut [u8],
        ) -> u8 {
            if fid >= file_state.len() {
                return 3;
            }
            match file_state[fid] {
                st @ (2..=4) => return st,
                1 => return 2, // break hypothetical cycle conservatively
                _ => {}
            }
            file_state[fid] = 1;
            let entry = &shard.files()[fid];
            if (entry.file_flags & FILE_FLAG_UNATTACHED) != 0 {
                file_state[fid] = 3;
                return 3;
            }
            let eff_pmod = rebinds.remap(entry.parent_mod_def);
            let direct_rebind = eff_pmod != entry.parent_mod_def;
            let pmod_st = if eff_pmod != u32::MAX && (eff_pmod as usize) < def_state.len() {
                eval_def(
                    eff_pmod as usize,
                    world,
                    crate_id,
                    shard,
                    rebinds,
                    file_state,
                    def_state,
                )
            } else {
                2
            };
            if pmod_st == 3 {
                file_state[fid] = 3;
                return 3;
            }
            let inherited_rebind = direct_rebind || pmod_st == 4;
            let file_cfg_id = ((entry.file_flags >> 16) & 0xFFFF) as u16;
            let cfg_ok = world.is_cfg_active(crate_id, file_cfg_id)
                || (inherited_rebind
                    && rebinds.file_cfg_active_after_rebind(shard.cfg_expr(file_cfg_id)));
            let st = if !cfg_ok {
                3
            } else if inherited_rebind {
                4
            } else {
                2
            };
            file_state[fid] = st;
            st
        }

        fn eval_def(
            did: usize,
            world: &MmapWorld,
            crate_id: u16,
            shard: &ShardSliceView<'_>,
            rebinds: &rsym_store::SiblingModRebinds<'_>,
            file_state: &mut [u8],
            def_state: &mut [u8],
        ) -> u8 {
            if did >= def_state.len() {
                return 3;
            }
            match def_state[did] {
                st @ (2..=4) => return st,
                1 => return 2,
                _ => {}
            }
            def_state[did] = 1;
            let def = &shard.defs()[did];
            let (cfg_id, _) = shard.def_sig(def);
            if !world.is_cfg_active(crate_id, cfg_id) {
                def_state[did] = 3;
                return 3;
            }
            let fst = eval_file(
                def.file_id as usize,
                world,
                crate_id,
                shard,
                rebinds,
                file_state,
                def_state,
            );
            if fst == 3 {
                def_state[did] = 3;
                return 3;
            }
            let mut inherited_rebind = fst == 4;
            let eff_parent = rebinds.remap(def.parent_def);
            if eff_parent != u32::MAX && (eff_parent as usize) < def_state.len() {
                let pst = eval_def(
                    eff_parent as usize,
                    world,
                    crate_id,
                    shard,
                    rebinds,
                    file_state,
                    def_state,
                );
                if pst == 3 {
                    def_state[did] = 3;
                    return 3;
                }
                inherited_rebind |= pst == 4 || eff_parent != def.parent_def;
            }
            let st = if inherited_rebind { 4 } else { 2 };
            def_state[did] = st;
            st
        }

        for fid in 0..files.len() {
            eval_file(
                fid,
                world,
                crate_id,
                shard,
                &rebinds,
                &mut file_state,
                &mut def_state,
            );
        }
        for did in 0..defs.len() {
            eval_def(
                did,
                world,
                crate_id,
                shard,
                &rebinds,
                &mut file_state,
                &mut def_state,
            );
        }

        let active_files_bits = pack_bitset(&file_state);
        let active_defs_bits = pack_bitset(&def_state);
        let num_files = files.len();
        let num_defs = defs.len();
        drop(file_state);
        drop(def_state);

        // 2. Populate `file_to_mod` and `mod_to_file`.
        let mut file_to_mod = Vec::with_capacity(files.len());
        let mut mod_to_file_raw: Vec<(u32, u16)> = Vec::new();
        for (fid, f) in files.iter().enumerate() {
            let pmod = rebinds.remap(f.parent_mod_def);
            file_to_mod.push(pmod);
            if bit_is_set(&active_files_bits, num_files, fid)
                && pmod != u32::MAX
                && bit_is_set(&active_defs_bits, num_defs, pmod as usize)
            {
                mod_to_file_raw.push((pmod, fid as u16));
            }
        }
        mod_to_file_raw.sort_unstable_by_key(|&(m, _)| m);
        // Keep last insertion per `pmod` (matching `HashMap::insert` overwrite semantics).
        let mut mod_to_file_dedup: Vec<(u32, u16)> = Vec::with_capacity(mod_to_file_raw.len());
        for (m, fid) in mod_to_file_raw {
            if let Some(last) = mod_to_file_dedup.last_mut()
                && last.0 == m
            {
                last.1 = fid;
            } else {
                mod_to_file_dedup.push((m, fid));
            }
        }
        let mod_to_file = SortedMap::from_sorted_dedup(mod_to_file_dedup);

        // 3. Populate module hierarchy, flat CSR module items, parent_children, and per-file defs.
        let mut mod_parent_raw: Vec<(u32, u32)> = Vec::new();
        let mut item_names = String::new();
        let mut item_name_intern: FxHashMap<&'a str, (u32, u16)> = FxHashMap::default();
        let mut intern_item_name = |s: &'a str| -> (u32, u16) {
            if let Some(&span) = item_name_intern.get(s) {
                return span;
            }
            let off = item_names.len() as u32;
            let len = s.len().min(u16::MAX as usize) as u16;
            let clamped = &s[..s.floor_char_boundary(len as usize)];
            item_names.push_str(clamped);
            let span = (off, clamped.len() as u16);
            item_name_intern.insert(clamped, span);
            span
        };
        let mut mod_name_spans_raw: Vec<(u32, (u32, u16))> = Vec::new();
        let mut raw_mod_items: Vec<(u32, u32)> = Vec::new();
        let mut raw_parent_children: Vec<(u32, u32)> = Vec::new();
        let is_workspace = world
            .crates()
            .get(crate_id as usize)
            .is_some_and(|c| c.is_workspace != 0);
        let mut file_def_counts: Vec<u32> = if is_workspace {
            vec![0; files.len()]
        } else {
            Vec::new()
        };
        let mut total_file_defs = 0usize;

        for (idx, def) in defs.iter().enumerate() {
            if !bit_is_set(&active_defs_bits, num_defs, idx) {
                continue;
            }
            let def_idx = idx as u32;
            let kind = unpack_kind(def.kind_flags);

            if is_workspace && let Some(cnt) = file_def_counts.get_mut(def.file_id as usize) {
                *cnt += 1;
                total_file_defs += 1;
            }

            let eff_parent_def = rebinds.remap(def.parent_def);
            let parent_is_root_of_file = eff_parent_def == u32::MAX;
            let parent_kind = if !parent_is_root_of_file && (eff_parent_def as usize) < defs.len() {
                Some(unpack_kind(defs[eff_parent_def as usize].kind_flags))
            } else {
                None
            };

            // Determine direct enclosing module if this item is directly in a module.
            let direct_mod = if parent_is_root_of_file {
                Some(
                    file_to_mod
                        .get(def.file_id as usize)
                        .copied()
                        .unwrap_or(MOD_ROOT),
                )
            } else if parent_kind == Some(DefKind::Module) {
                Some(eff_parent_def)
            } else {
                None
            };

            if !parent_is_root_of_file {
                raw_parent_children.push((eff_parent_def, def_idx));
            }

            let raw_name = strip_raw_ident(shard.def_name(def));

            if kind == DefKind::Module {
                let enclosing = direct_mod.unwrap_or(MOD_ROOT);
                mod_parent_raw.push((def_idx, enclosing));
                if !raw_name.is_empty() {
                    mod_name_spans_raw.push((def_idx, intern_item_name(raw_name)));
                }
            }

            if let Some(owner_mod) = direct_mod
                && !matches!(kind, DefKind::Impl | DefKind::Field | DefKind::Variant)
                && !raw_name.is_empty()
            {
                raw_mod_items.push((owner_mod, def_idx));
            }

            // `#[macro_export] macro_rules!` (encoded via `Visibility::Pub` on `DefKind::MacroRules`)
            // is exported at crate root (`MOD_ROOT`) regardless of defining submodule.
            if kind == DefKind::MacroRules
                && unpack_vis(def.kind_flags) == Visibility::Pub
                && direct_mod != Some(MOD_ROOT)
                && !raw_name.is_empty()
            {
                raw_mod_items.push((MOD_ROOT, def_idx));
            }
        }

        // `def_idx` was iterated in strictly ascending order -> already sorted & unique!
        let mod_parent = SortedMap::from_sorted_dedup(mod_parent_raw);
        let mod_name_spans = SortedMap::from_sorted_dedup(mod_name_spans_raw);

        // Hoist `macro_rules!` defined inside `#[macro_use] mod foo` into enclosing parent modules.
        for (idx, def) in defs.iter().enumerate() {
            if !bit_is_set(&active_defs_bits, num_defs, idx)
                || unpack_kind(def.kind_flags) != DefKind::MacroRules
            {
                continue;
            }
            let raw_name = strip_raw_ident(shard.def_name(def));
            if raw_name.is_empty() {
                continue;
            }
            let eff_parent_def = rebinds.remap(def.parent_def);
            let start_mod = if eff_parent_def == u32::MAX {
                file_to_mod
                    .get(def.file_id as usize)
                    .copied()
                    .unwrap_or(MOD_ROOT)
            } else if (eff_parent_def as usize) < defs.len()
                && unpack_kind(defs[eff_parent_def as usize].kind_flags) == DefKind::Module
            {
                eff_parent_def
            } else {
                continue;
            };
            let mut cur = start_mod;
            let mut hops = 0u8;
            while cur != MOD_ROOT && hops < 16 {
                let Some(mdef) = defs.get(cur as usize) else {
                    break;
                };
                if unpack_kind(mdef.kind_flags) != DefKind::Module
                    || (mdef.kind_flags & DEF_FLAG_MACRO_USE) == 0
                {
                    break;
                }
                let parent = mod_parent.get(&cur).copied().unwrap_or(MOD_ROOT);
                raw_mod_items.push((parent, idx as u32));
                cur = parent;
                hops += 1;
            }
        }

        // Pack flat CSR `file_defs` sorted by `span_start` (workspace crates only; saves
        // ~350+ KiB of resident heap across `core`/`alloc`/`std` & external crates).
        let (file_def_ranges, file_defs_data): (Vec<(u32, u32)>, Vec<u32>) = if is_workspace {
            let mut ranges: Vec<(u32, u32)> = Vec::with_capacity(files.len());
            let mut file_write_pos: Vec<u32> = Vec::with_capacity(files.len());
            let mut off = 0u32;
            for &cnt in &file_def_counts {
                ranges.push((off, cnt));
                file_write_pos.push(off);
                off += cnt;
            }
            drop(file_def_counts);
            let mut data = vec![0u32; total_file_defs];
            for (idx, def) in defs.iter().enumerate() {
                if !bit_is_set(&active_defs_bits, num_defs, idx) {
                    continue;
                }
                if let Some(pos) = file_write_pos.get_mut(def.file_id as usize) {
                    data[*pos as usize] = idx as u32;
                    *pos += 1;
                }
            }
            drop(file_write_pos);
            for &(start, len) in &ranges {
                if len > 1 {
                    data[start as usize..(start + len) as usize].sort_unstable_by(|&a, &b| {
                        defs[a as usize]
                            .span_start
                            .cmp(&defs[b as usize].span_start)
                    });
                }
            }
            (ranges, data)
        } else {
            drop(file_def_counts);
            (Vec::new(), Vec::new())
        };

        // Pack flat CSR `parent_children` sorted by `(parent_def, span_start)`.
        raw_parent_children.sort_unstable_by(|&(pa, da), &(pb, db)| {
            pa.cmp(&pb)
                .then_with(|| {
                    defs[da as usize]
                        .span_start
                        .cmp(&defs[db as usize].span_start)
                })
                .then_with(|| da.cmp(&db))
        });
        let mut parent_children_data: Vec<u32> = Vec::with_capacity(raw_parent_children.len());
        let mut parent_children_keys: Vec<u32> = Vec::new();
        let mut parent_children_offs: Vec<u32> = Vec::new();
        let mut i = 0usize;
        while i < raw_parent_children.len() {
            let p = raw_parent_children[i].0;
            parent_children_keys.push(p);
            parent_children_offs.push(parent_children_data.len() as u32);
            while i < raw_parent_children.len() && raw_parent_children[i].0 == p {
                parent_children_data.push(raw_parent_children[i].1);
                i += 1;
            }
        }
        parent_children_offs.push(parent_children_data.len() as u32);
        drop(raw_parent_children);

        // Pack flat CSR `mod_items` sorted by `(mod_id, raw_name, def_idx)`.
        raw_mod_items.sort_unstable_by(|&(ma, da), &(mb, db)| {
            ma.cmp(&mb)
                .then_with(|| {
                    strip_raw_ident(shard.def_name(&defs[da as usize]))
                        .cmp(strip_raw_ident(shard.def_name(&defs[db as usize])))
                })
                .then_with(|| da.cmp(&db))
        });
        raw_mod_items.dedup();
        let mut mod_item_entries: Vec<ModItemEntry> = Vec::new();
        let mut mod_item_defs: Vec<u32> = Vec::with_capacity(raw_mod_items.len());
        let mut mod_item_ranges_raw: Vec<(u32, (u32, u32))> = Vec::new();
        let mut mi = 0usize;
        while mi < raw_mod_items.len() {
            let m = raw_mod_items[mi].0;
            let entry_start = mod_item_entries.len() as u32;
            while mi < raw_mod_items.len() && raw_mod_items[mi].0 == m {
                let name = strip_raw_ident(shard.def_name(&defs[raw_mod_items[mi].1 as usize]));
                let defs_start = mod_item_defs.len() as u32;
                while mi < raw_mod_items.len()
                    && raw_mod_items[mi].0 == m
                    && strip_raw_ident(shard.def_name(&defs[raw_mod_items[mi].1 as usize])) == name
                {
                    mod_item_defs.push(raw_mod_items[mi].1);
                    mi += 1;
                }
                let defs_len =
                    (mod_item_defs.len() as u32 - defs_start).min(u16::MAX as u32) as u16;
                let (name_off, name_len) = intern_item_name(name);
                mod_item_entries.push(ModItemEntry {
                    name_off,
                    defs_start,
                    name_len,
                    defs_len,
                });
            }
            let entry_len = mod_item_entries.len() as u32 - entry_start;
            mod_item_ranges_raw.push((m, (entry_start, entry_len)));
        }
        drop(raw_mod_items);
        drop(item_name_intern);
        let mod_item_ranges = SortedMap::from_sorted_dedup(mod_item_ranges_raw);

        // 4. Populate active imports into a deduplicated flat CSR pool (ZERO per-import heap
        //    allocations!), handling both resolved `DefRecord` indices and file-tagged
        //    `0x8000_0000 | file_id` encodings for `ImportEdge.src_mod`.
        let mut import_str_pool = String::new();
        let mut import_intern: FxHashMap<&'a str, (u32, u16)> = FxHashMap::default();
        let mut intern_str = |s: &'a str| -> (u32, u16) {
            if s.is_empty() {
                return (0, 0);
            }
            if let Some(&span) = import_intern.get(s) {
                return span;
            }
            let off = import_str_pool.len() as u32;
            let clamped = &s[..s.floor_char_boundary(s.len().min(u16::MAX as usize))];
            import_str_pool.push_str(clamped);
            let span = (off, clamped.len() as u16);
            import_intern.insert(clamped, span);
            span
        };
        let mut import_seg_spans: Vec<(u32, u16)> = Vec::new();
        let mut raw_mod_imports: FxHashMap<u32, Vec<CompactImportEntry>> = FxHashMap::default();
        let mut scratch_segs: Vec<&str> = Vec::with_capacity(8);

        for edge in imports {
            let cfg_id = import_cfg_id(edge.flags_cfg);
            if !world.is_cfg_active(crate_id, cfg_id) {
                continue;
            }

            let (owner_mod, src_file_id) = if edge.src_mod == u32::MAX {
                // Crate root module (check file 0 active if present)
                if num_files > 0 && !bit_is_set(&active_files_bits, num_files, 0) {
                    continue;
                }
                (MOD_ROOT, 0u16)
            } else if (edge.src_mod & 0x8000_0000) != 0 {
                let fid = (edge.src_mod & 0x7FFF_FFFF) as usize;
                if !bit_is_set(&active_files_bits, num_files, fid) {
                    continue;
                }
                (
                    file_to_mod.get(fid).copied().unwrap_or(MOD_ROOT),
                    fid as u16,
                )
            } else {
                let eff_src_mod = rebinds.remap(edge.src_mod);
                let mid = eff_src_mod as usize;
                if !bit_is_set(&active_defs_bits, num_defs, mid) {
                    continue;
                }
                // If an import's src_mod points to a Module, attach directly.
                // For out-of-line `mod foo;` declarations, `defs[mid].file_id` is the *parent*
                // file declaring `mod foo;`, whereas the module's imports actually live in
                // `mod_to_file[mid]` (so editing `lib.rs`/`main.rs` never shadows `foo.rs`'s
                // imports, while editing `foo.rs` DOES shadow them!).
                if unpack_kind(defs[mid].kind_flags) == DefKind::Module {
                    let target_fid = mod_to_file
                        .get(&eff_src_mod)
                        .copied()
                        .unwrap_or(defs[mid].file_id);
                    (eff_src_mod, target_fid)
                } else {
                    continue;
                }
            };

            if let Some(entry) = parse_import_edge_compact(
                shard,
                edge,
                src_file_id,
                &mut scratch_segs,
                &mut import_seg_spans,
                &mut intern_str,
            ) {
                raw_mod_imports.entry(owner_mod).or_default().push(entry);
            }
        }
        drop(import_intern);

        let total_imports: usize = raw_mod_imports.values().map(Vec::len).sum();
        let mut import_entries: Vec<CompactImportEntry> = Vec::with_capacity(total_imports);
        let mut mod_import_ranges_raw: Vec<(u32, (u32, u32))> =
            Vec::with_capacity(raw_mod_imports.len());
        for (m, v) in raw_mod_imports {
            let start = import_entries.len() as u32;
            let len = v.len() as u32;
            import_entries.extend(v);
            mod_import_ranges_raw.push((m, (start, len)));
        }
        let mod_import_ranges = SortedMap::from_unsorted(mod_import_ranges_raw);

        Self {
            crate_id,
            file_to_mod: file_to_mod.into_boxed_slice(),
            mod_to_file,
            mod_parent,
            mod_name_spans,
            item_names: item_names.into_boxed_str(),
            mod_item_entries: mod_item_entries.into_boxed_slice(),
            mod_item_defs: mod_item_defs.into_boxed_slice(),
            mod_item_ranges,
            import_str_pool: import_str_pool.into_boxed_str(),
            import_seg_spans: import_seg_spans.into_boxed_slice(),
            import_entries: import_entries.into_boxed_slice(),
            mod_import_ranges,
            parent_children_keys: parent_children_keys.into_boxed_slice(),
            parent_children_offs: parent_children_offs.into_boxed_slice(),
            parent_children_data: parent_children_data.into_boxed_slice(),
            file_def_ranges: file_def_ranges.into_boxed_slice(),
            file_defs_data: file_defs_data.into_boxed_slice(),
            active_defs_bits,
            num_defs,
            active_files_bits,
            num_files,
        }
    }

    #[inline]
    pub fn mod_name(&self, mod_id: u32) -> Option<&str> {
        let &(off, len) = self.mod_name_spans.get(&mod_id)?;
        Some(&self.item_names[off as usize..(off as usize + len as usize)])
    }

    #[inline]
    fn decode_import(&self, e: CompactImportEntry) -> ImportRef<'_> {
        let segs = &self.import_seg_spans
            [e.seg_start as usize..(e.seg_start as usize + e.seg_len as usize)];
        let alias = if e.alias_len == 0 {
            ""
        } else {
            &self.import_str_pool
                [e.alias_off as usize..(e.alias_off as usize + e.alias_len as usize)]
        };
        ImportRef {
            pool: &self.import_str_pool,
            segs,
            is_global: (e.flags & COMPACT_IMP_GLOBAL) != 0,
            is_pub: (e.flags & COMPACT_IMP_PUB) != 0,
            is_glob: (e.flags & COMPACT_IMP_GLOB) != 0,
            is_extern_crate: (e.flags & COMPACT_IMP_EXTERN_CRATE) != 0,
            is_macro_use: (e.flags & COMPACT_IMP_MACRO_USE) != 0,
            file_id: e.file_id,
            alias,
        }
    }

    /// Zero-allocation iterator over all active imports owned by `mod_id`.
    #[inline]
    pub fn mod_imports(&self, mod_id: u32) -> impl Iterator<Item = ImportRef<'_>> + '_ {
        let slice = self
            .mod_import_ranges
            .get(&mod_id)
            .map_or(&[][..], |&(s, l)| {
                &self.import_entries[s as usize..(s + l) as usize]
            });
        slice.iter().map(|&e| self.decode_import(e))
    }

    /// Zero-allocation iterator over `(mod_id, ImportRef)` across all modules in this crate.
    pub fn all_mod_imports(&self) -> impl Iterator<Item = (u32, ImportRef<'_>)> + '_ {
        self.mod_import_ranges
            .iter()
            .flat_map(move |(&m_id, &(s, l))| {
                self.import_entries[s as usize..(s + l) as usize]
                    .iter()
                    .map(move |&e| (m_id, self.decode_import(e)))
            })
    }

    #[inline]
    pub fn is_def_active(&self, def_idx: u32) -> bool {
        bit_is_set(&self.active_defs_bits, self.num_defs, def_idx as usize)
    }

    #[inline]
    pub fn is_file_active(&self, file_id: u16) -> bool {
        bit_is_set(&self.active_files_bits, self.num_files, file_id as usize)
    }

    #[inline]
    pub fn file_defs(&self, file_id: u16) -> Option<&[u32]> {
        let &(start, len) = self.file_def_ranges.get(file_id as usize)?;
        Some(&self.file_defs_data[start as usize..(start + len) as usize])
    }

    #[inline]
    pub fn parent_children(&self, parent_def: u32) -> Option<&[u32]> {
        let idx = self.parent_children_keys.binary_search(&parent_def).ok()?;
        let start = self.parent_children_offs[idx] as usize;
        let end = self.parent_children_offs[idx + 1] as usize;
        Some(&self.parent_children_data[start..end])
    }

    #[inline]
    pub fn mod_item_defs(&self, mod_id: u32, name: &str) -> Option<&[u32]> {
        let &(start, len) = self.mod_item_ranges.get(&mod_id)?;
        let entries = &self.mod_item_entries[start as usize..(start + len) as usize];
        let idx = entries
            .binary_search_by(|e| {
                self.item_names[e.name_off as usize..(e.name_off as usize + e.name_len as usize)]
                    .cmp(name)
            })
            .ok()?;
        let e = entries[idx];
        Some(
            &self.mod_item_defs
                [e.defs_start as usize..(e.defs_start as usize + e.defs_len as usize)],
        )
    }

    #[inline]
    pub fn mod_has_item(&self, mod_id: u32, name: &str) -> bool {
        self.mod_item_defs(mod_id, name).is_some()
    }

    #[inline]
    pub fn mod_items_iter(&self, mod_id: u32) -> impl Iterator<Item = (&str, &[u32])> {
        let entries = match self.mod_item_ranges.get(&mod_id) {
            Some(&(start, len)) => &self.mod_item_entries[start as usize..(start + len) as usize],
            None => &[],
        };
        entries.iter().map(|e| {
            let name =
                &self.item_names[e.name_off as usize..(e.name_off as usize + e.name_len as usize)];
            let defs = &self.mod_item_defs
                [e.defs_start as usize..(e.defs_start as usize + e.defs_len as usize)];
            (name, defs)
        })
    }

    /// Return the enclosing module (`MOD_ROOT` or `DefKind::Module` def index) that owns `def_idx`.
    pub fn def_owning_mod(&self, shard: &ShardSliceView<'_>, def_idx: u32) -> u32 {
        let defs = shard.defs();
        let mut cur = def_idx;
        for _ in 0..64 {
            let Some(def) = defs.get(cur as usize) else {
                return MOD_ROOT;
            };
            if def.parent_def == u32::MAX {
                return self
                    .file_to_mod
                    .get(def.file_id as usize)
                    .copied()
                    .unwrap_or(MOD_ROOT);
            }
            let p = def.parent_def;
            if let Some(pdef) = defs.get(p as usize)
                && unpack_kind(pdef.kind_flags) == DefKind::Module
            {
                return p;
            }
            cur = p;
        }
        MOD_ROOT
    }

    /// Build a qualified crate-relative module path such as `"crate"` or `"crate::foo::bar"`.
    pub fn module_path(&self, mod_id: u32) -> String {
        if mod_id == MOD_ROOT {
            return "crate".to_owned();
        }
        let mut parts: Vec<&str> = Vec::new();
        let mut cur = mod_id;
        for _ in 0..64 {
            if cur == MOD_ROOT {
                break;
            }
            if let Some(name) = self.mod_name(cur) {
                parts.push(name);
            }
            match self.mod_parent.get(&cur).copied() {
                Some(p) if p != cur => cur = p,
                _ => break,
            }
        }
        parts.reverse();
        if parts.is_empty() {
            "crate".to_owned()
        } else {
            let mut out =
                String::with_capacity(5 + parts.iter().map(|p| p.len() + 2).sum::<usize>());
            out.push_str("crate");
            for p in parts {
                out.push_str("::");
                out.push_str(p);
            }
            out
        }
    }

    /// Find the innermost inline `mod` containing `byte_offset` in `file_id`, or `file_to_mod[file_id]`.
    pub fn enclosing_mod_for_offset(
        &self,
        shard: &ShardSliceView<'_>,
        file_id: u16,
        byte_offset: u32,
    ) -> u32 {
        let defs = shard.defs();
        let mut best_mod = self
            .file_to_mod
            .get(file_id as usize)
            .copied()
            .unwrap_or(MOD_ROOT);
        let mut best_len = u32::MAX;

        if let Some(list) = self.file_defs(file_id) {
            for &def_idx in list {
                let def = &defs[def_idx as usize];
                if unpack_kind(def.kind_flags) == DefKind::Module
                    && (def.kind_flags & DEF_FLAG_OUTLINE_MOD) == 0
                {
                    let end = def.span_start.saturating_add(def.span_len);
                    if byte_offset >= def.span_start && byte_offset < end && def.span_len < best_len
                    {
                        best_mod = def_idx;
                        best_len = def.span_len;
                    }
                }
            }
        } else {
            for (idx, def) in defs.iter().enumerate() {
                if def.file_id == file_id
                    && self.is_def_active(idx as u32)
                    && unpack_kind(def.kind_flags) == DefKind::Module
                    && (def.kind_flags & DEF_FLAG_OUTLINE_MOD) == 0
                {
                    let end = def.span_start.saturating_add(def.span_len);
                    if byte_offset >= def.span_start && byte_offset < end && def.span_len < best_len
                    {
                        best_mod = idx as u32;
                        best_len = def.span_len;
                    }
                }
            }
        }
        best_mod
    }

    /// Find the innermost enclosing `impl` or `trait` containing `byte_offset` in `file_id`
    /// so `Self` resolves accurately.
    pub fn enclosing_impl_or_trait(
        &self,
        shard: &ShardSliceView<'_>,
        file_id: u16,
        byte_offset: u32,
    ) -> Option<u32> {
        let defs = shard.defs();
        let mut best: Option<(u32, u32)> = None;

        if let Some(list) = self.file_defs(file_id) {
            for &def_idx in list {
                let def = &defs[def_idx as usize];
                let kind = unpack_kind(def.kind_flags);
                if matches!(kind, DefKind::Impl | DefKind::Trait) {
                    let end = def.span_start.saturating_add(def.span_len);
                    if byte_offset >= def.span_start
                        && byte_offset < end
                        && best.is_none_or(|(_, blen)| def.span_len < blen)
                    {
                        best = Some((def_idx, def.span_len));
                    }
                }
            }
        } else {
            for (idx, def) in defs.iter().enumerate() {
                if def.file_id == file_id && self.is_def_active(idx as u32) {
                    let kind = unpack_kind(def.kind_flags);
                    if matches!(kind, DefKind::Impl | DefKind::Trait) {
                        let end = def.span_start.saturating_add(def.span_len);
                        if byte_offset >= def.span_start
                            && byte_offset < end
                            && best.is_none_or(|(_, blen)| def.span_len < blen)
                        {
                            best = Some((idx as u32, def.span_len));
                        }
                    }
                }
            }
        }
        best.map(|(idx, _)| idx)
    }

    /// Find the innermost enclosing `fn` definition containing `byte_offset` in `file_id`.
    pub fn enclosing_fn_for_offset(
        &self,
        shard: &ShardSliceView<'_>,
        file_id: u16,
        byte_offset: u32,
    ) -> Option<u32> {
        let defs = shard.defs();
        let mut best: Option<(u32, u32)> = None;

        if let Some(list) = self.file_defs(file_id) {
            for &def_idx in list {
                let def = &defs[def_idx as usize];
                if unpack_kind(def.kind_flags) == DefKind::Fn {
                    let end = def.span_start.saturating_add(def.span_len);
                    if byte_offset >= def.span_start
                        && byte_offset < end
                        && best.is_none_or(|(_, blen)| def.span_len < blen)
                    {
                        best = Some((def_idx, def.span_len));
                    }
                }
            }
        } else {
            for (idx, def) in defs.iter().enumerate() {
                if def.file_id == file_id
                    && self.is_def_active(idx as u32)
                    && unpack_kind(def.kind_flags) == DefKind::Fn
                {
                    let end = def.span_start.saturating_add(def.span_len);
                    if byte_offset >= def.span_start
                        && byte_offset < end
                        && best.is_none_or(|(_, blen)| def.span_len < blen)
                    {
                        best = Some((idx as u32, def.span_len));
                    }
                }
            }
        }
        best.map(|(idx, _)| idx)
    }

    /// Match a cursor positioned directly on an item/field/variant definition's name token.
    pub fn find_def_at_name_offset(
        &self,
        shard: &ShardSliceView<'_>,
        file_id: u16,
        byte_offset: u32,
        name: &str,
    ) -> Option<u32> {
        let defs = shard.defs();
        let target = strip_raw_ident(name);

        let mut best: Option<(u32, u32)> = None;
        if let Some(list) = self.file_defs(file_id) {
            for &def_idx in list {
                let def = &defs[def_idx as usize];
                if strip_raw_ident(shard.def_name(def)) != target {
                    continue;
                }
                let end = def.span_start.saturating_add(def.span_len.max(1));
                if byte_offset >= def.span_start && byte_offset <= end {
                    // Prefer the narrowest span containing the cursor name token.
                    if best.is_none_or(|(_, blen)| def.span_len < blen) {
                        best = Some((def_idx, def.span_len));
                    }
                }
            }
        } else {
            for (idx, def) in defs.iter().enumerate() {
                if def.file_id != file_id || !self.is_def_active(idx as u32) {
                    continue;
                }
                if strip_raw_ident(shard.def_name(def)) != target {
                    continue;
                }
                let end = def.span_start.saturating_add(def.span_len.max(1));
                if byte_offset >= def.span_start
                    && byte_offset <= end
                    && best.is_none_or(|(_, blen)| def.span_len < blen)
                {
                    best = Some((idx as u32, def.span_len));
                }
            }
        }
        best.map(|(idx, _)| idx)
    }
}

fn parse_import_edge_compact<'a>(
    shard: &ShardSliceView<'a>,
    edge: &rsym_store::ImportEdge,
    file_id: u16,
    scratch_segs: &mut Vec<&'a str>,
    seg_spans: &mut Vec<(u32, u16)>,
    intern: &mut impl FnMut(&'a str) -> (u32, u16),
) -> Option<CompactImportEntry> {
    let raw_path_full = shard.import_path(edge).trim();
    let raw_alias = strip_raw_ident(shard.import_alias(edge).trim());
    let is_pub = (edge.flags_cfg & IMPORT_FLAG_PUB) != 0;
    let is_glob = (edge.flags_cfg & IMPORT_FLAG_GLOB) != 0;
    let is_extern_crate = (edge.flags_cfg & IMPORT_FLAG_EXTERN_CRATE) != 0;
    let is_macro_use = (edge.flags_cfg & IMPORT_FLAG_MACRO_USE) != 0;

    let (raw_path, allow_list) = if is_extern_crate
        && is_macro_use
        && let Some((cname, list)) = raw_path_full.split_once('|')
    {
        (cname.trim(), Some(list))
    } else {
        (raw_path_full, None)
    };

    let is_global = raw_path.starts_with("::");
    let trimmed = raw_path.trim_start_matches("::");
    let trimmed = if is_glob {
        trimmed
            .trim_end_matches("::*")
            .trim_end_matches('*')
            .trim_end_matches("::")
    } else {
        trimmed
    };

    scratch_segs.clear();
    for s in trimmed
        .split("::")
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != "*")
    {
        scratch_segs.push(strip_raw_ident(s));
    }

    // `use foo::bar::self` -> target path `["foo", "bar"]`, implicit local binding `"bar"`.
    if !is_glob && scratch_segs.len() >= 2 && scratch_segs.last().copied() == Some("self") {
        scratch_segs.pop();
    }

    if scratch_segs.is_empty() && !is_glob {
        return None;
    }

    if let Some(list) = allow_list {
        scratch_segs.push("|");
        for s in list.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            scratch_segs.push(strip_raw_ident(s));
        }
    }

    let seg_start = seg_spans.len() as u32;
    let seg_len = scratch_segs.len().min(u16::MAX as usize) as u16;
    for &seg in scratch_segs.iter().take(seg_len as usize) {
        seg_spans.push(intern(seg));
    }
    let (alias_off, alias_len) = intern(raw_alias);
    let mut flags = 0u8;
    if is_global {
        flags |= COMPACT_IMP_GLOBAL;
    }
    if is_pub {
        flags |= COMPACT_IMP_PUB;
    }
    if is_glob {
        flags |= COMPACT_IMP_GLOB;
    }
    if is_extern_crate {
        flags |= COMPACT_IMP_EXTERN_CRATE;
    }
    if is_macro_use {
        flags |= COMPACT_IMP_MACRO_USE;
    }
    Some(CompactImportEntry {
        seg_start,
        seg_len,
        file_id,
        alias_off,
        alias_len,
        flags,
    })
}
