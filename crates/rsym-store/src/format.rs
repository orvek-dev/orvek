//! Zero-copy `#[repr(C)]` binary format definitions (v4) for per-crate `shard.ridx`
//! and merged routing super-index `world.ridx`, plus delta-varint codecs and stable 64-bit hashes.

use bytemuck::{Pod, Zeroable};

pub const SHARD_MAGIC: [u8; 8] = *b"RSYMSHRD";
pub const WORLD_MAGIC: [u8; 8] = *b"RSYMWRLD";
/// Binary `#[repr(C)]` mmap layout version for `shard.ridx` and `world.ridx`.
pub const FORMAT_VERSION: u32 = 4;
/// Extractor & index semantics version (distinct from binary `FORMAT_VERSION`).
/// Bumped whenever extraction semantics change (e.g. macro export visibility, `#[cfg]`
/// filtering, transitive file `#[cfg]` propagation, integration-test `mod` discovery,
/// `core::num` / MBE expansion & cfg-aware dedup, import/impl metadata, item-level
/// `MACRO_CALL` / `ATTR` / `use`-segment `ident_postings` via `CTX_ITEM_MACRO`,
/// multi-token joint punctuation separators in `rsym-mbe`, file-scoped `macro_rules!`
/// precedence, outer-delimiter stripping in `expand_pin_project`, 128 KiB MBE tables,
/// pure-static `#[pin_project]` attribute synthesis, full Rust literal unescaping for
/// `#[path]` attributes + whitespace-tolerant `macro_rules !` export prefiltering, and
/// exact normalized package-name matching for Cargo `OUT_DIR` discovery) without
/// altering the binary mmap layout, automatically invalidating stale CAS shards,
/// `.rsym/plan.json`, and `world.ridx.stamp`.
pub const SEMANTIC_VERSION: u32 = 14;

/// Sentinel stored in `sig_pool` `param_count` byte when a function has unknown/variadic/`#[cfg]`
/// parameters or when the item is not a function.
pub const PARAM_COUNT_UNKNOWN: u8 = 0xFF;

// ============================================================================
// Stable 64-bit hashes (FNV-1a 64-bit, deterministic across processes/runs)
// ============================================================================

#[inline]
pub fn hash64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    // Never return 0 (reserved as sentinel for inherent impl / blanket impl / empty).
    if h == 0 { 1 } else { h }
}

#[inline]
pub fn hash64_str(s: &str) -> u64 {
    hash64(s.as_bytes())
}

// ============================================================================
// DefKind, Visibility, Flags & Context Tags
// ============================================================================

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum DefKind {
    Fn = 0,
    Struct = 1,
    Enum = 2,
    Union = 3,
    Trait = 4,
    Impl = 5,
    TypeAlias = 6,
    Const = 7,
    Static = 8,
    Module = 9,
    MacroRules = 10,
    MacroDef = 11,
    Variant = 12,
    Field = 13,
}

impl DefKind {
    #[inline]
    pub fn from_u8(v: u8) -> Self {
        match v & 0x0F {
            0 => Self::Fn,
            1 => Self::Struct,
            2 => Self::Enum,
            3 => Self::Union,
            4 => Self::Trait,
            5 => Self::Impl,
            6 => Self::TypeAlias,
            7 => Self::Const,
            8 => Self::Static,
            9 => Self::Module,
            10 => Self::MacroRules,
            11 => Self::MacroDef,
            12 => Self::Variant,
            _ => Self::Field,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fn => "fn",
            Self::Struct => "struct",
            Self::Enum => "enum",
            Self::Union => "union",
            Self::Trait => "trait",
            Self::Impl => "impl",
            Self::TypeAlias => "type",
            Self::Const => "const",
            Self::Static => "static",
            Self::Module => "mod",
            Self::MacroRules => "macro_rules",
            Self::MacroDef => "macro",
            Self::Variant => "variant",
            Self::Field => "field",
        }
    }

    #[inline]
    pub fn is_type_ns(self) -> bool {
        matches!(
            self,
            Self::Struct | Self::Enum | Self::Union | Self::Trait | Self::TypeAlias | Self::Module
        )
    }

    #[inline]
    pub fn is_value_ns(self) -> bool {
        matches!(
            self,
            Self::Fn | Self::Const | Self::Static | Self::Variant | Self::Struct
        )
    }
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Visibility {
    Private = 0,
    PubSelf = 1,
    PubSuper = 2,
    PubCrate = 3,
    PubIn = 4,
    Pub = 5,
}

impl Visibility {
    #[inline]
    pub fn from_u8(v: u8) -> Self {
        match v & 0x07 {
            0 => Self::Private,
            1 => Self::PubSelf,
            2 => Self::PubSuper,
            3 => Self::PubCrate,
            4 => Self::PubIn,
            _ => Self::Pub,
        }
    }

    #[inline]
    pub fn is_pub_any(self) -> bool {
        !matches!(self, Self::Private | Self::PubSelf)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Private => "private",
            Self::PubSelf => "pub(self)",
            Self::PubSuper => "pub(super)",
            Self::PubCrate => "pub(crate)",
            Self::PubIn => "pub(in ...)",
            Self::Pub => "pub",
        }
    }
}

pub const DEF_FLAG_ASYNC: u16 = 1 << 7;
pub const DEF_FLAG_UNSAFE: u16 = 1 << 8;
pub const DEF_FLAG_CONST: u16 = 1 << 9;
pub const DEF_FLAG_HAS_BODY: u16 = 1 << 10;
pub const DEF_FLAG_HAS_NESTED_ITEMS: u16 = 1 << 11;
pub const DEF_FLAG_LANG_ITEM: u16 = 1 << 12;
pub const DEF_FLAG_TRAIT_IMPL_ITEM: u16 = 1 << 13;
pub const DEF_FLAG_HAS_SELF_PARAM: u16 = 1 << 14;
/// Marks `#[macro_use]` modules (shares bit 14, which is only set on `DefKind::Fn`).
pub const DEF_FLAG_MACRO_USE: u16 = 1 << 14;
/// Marks out-of-line `mod foo;` declarations (resolved to another `.rs` file via `ShardFileEntry.parent_mod_def`).
pub const DEF_FLAG_OUTLINE_MOD: u16 = 1 << 15;

#[inline]
pub fn pack_kind_flags(kind: DefKind, vis: Visibility, flags: u16) -> u16 {
    (kind as u16 & 0x0F) | (((vis as u16) & 0x07) << 4) | (flags & 0xFF80)
}

#[inline]
pub fn unpack_kind(kind_flags: u16) -> DefKind {
    DefKind::from_u8((kind_flags & 0x0F) as u8)
}

#[inline]
pub fn unpack_vis(kind_flags: u16) -> Visibility {
    Visibility::from_u8(((kind_flags >> 4) & 0x07) as u8)
}

/// 8-bit context mask for function-level and item-level identifier postings.
pub const CTX_PATH_SEG: u8 = 1 << 0;
pub const CTX_METHOD_CALL: u8 = 1 << 1;
pub const CTX_FIELD: u8 = 1 << 2;
pub const CTX_TYPE: u8 = 1 << 3;
pub const CTX_MACRO: u8 = 1 << 4;
pub const CTX_IMPORT: u8 = 1 << 5;
pub const CTX_QUALIFIED_SEG: u8 = 1 << 6;
/// Identifier occurring inside an item-level `MACRO_CALL` or item-level `ATTR` (`#[...]` / `#![...]`).
pub const CTX_ITEM_MACRO: u8 = 1 << 7;

pub const IMPORT_FLAG_PUB: u32 = 1 << 16;
pub const IMPORT_FLAG_GLOB: u32 = 1 << 17;
pub const IMPORT_FLAG_EXTERN_CRATE: u32 = 1 << 18;
pub const IMPORT_FLAG_MACRO_USE: u32 = 1 << 19;

#[inline]
pub fn import_cfg_id(flags_cfg: u32) -> u16 {
    (flags_cfg & 0xFFFF) as u16
}

pub const SHARD_KIND_WORKSPACE: u32 = 0;
pub const SHARD_KIND_EXTERNAL: u32 = 1;
pub const SHARD_KIND_SYSROOT: u32 = 2;

pub const FILE_FLAG_CRATE_ROOT: u32 = 1 << 0;
pub const FILE_FLAG_MOD_RS: u32 = 1 << 1;
/// File extracted via `include!(...)` / `OUT_DIR` (attached to its parent module).
pub const FILE_FLAG_INCLUDED: u32 = 1 << 2;
/// Unattached `.rs` file discovered on disk that is neither the crate root, nor linked via `mod`,
/// nor `include!()`'d. Excluded from `MOD_ROOT`, `SymbolFST`, `global_impls`, and `CrateModTree`.
pub const FILE_FLAG_UNATTACHED: u32 = 1 << 3;

// ============================================================================
// Core Fixed-Width Zero-Copy Records (exact byte sizes verified at compile time)
// ============================================================================

/// Fixed 32 bytes (2 records per 64B CPU cache line).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct DefRecord {
    pub name_off: u32,
    pub parent_def: u32,
    pub file_id: u16,
    pub kind_flags: u16,
    pub span_start: u32,
    pub span_len: u32,
    pub sig_off: u32,
    /// Raw `(doc_byte_start: u32 << 32) | (doc_byte_len: u32)` pointing back to original `.rs` file.
    pub doc_ptr: u64,
}
unsafe impl Zeroable for DefRecord {}
unsafe impl Pod for DefRecord {}
const _: () = assert!(std::mem::size_of::<DefRecord>() == 32);

impl DefRecord {
    #[inline]
    pub fn doc_range(&self) -> Option<(u32, u32)> {
        let len = (self.doc_ptr & 0xFFFF_FFFF) as u32;
        if len == 0 {
            None
        } else {
            let start = (self.doc_ptr >> 32) as u32;
            Some((start, len))
        }
    }

    #[inline]
    pub fn pack_doc_ptr(start: u32, len: u32) -> u64 {
        ((start as u64) << 32) | (len as u64)
    }
}

/// Fixed 24 bytes, sorted by `(trait_key, self_ty_fp, impl_def_id)` ascending for O(log N) lookup.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct ImplRecord {
    pub trait_key: u64,
    pub self_ty_fp: u64,
    /// Packed `(crate_idx: u16 << 48) | (local_def_id: u32 << 16) | (cfg_id: u16)`.
    pub impl_def_id: u64,
}
unsafe impl Zeroable for ImplRecord {}
unsafe impl Pod for ImplRecord {}
const _: () = assert!(std::mem::size_of::<ImplRecord>() == 24);

impl ImplRecord {
    #[inline]
    pub fn pack_impl_def_id(crate_idx: u16, local_def: u32, cfg_id: u16) -> u64 {
        ((crate_idx as u64) << 48) | ((local_def as u64) << 16) | (cfg_id as u64)
    }

    #[inline]
    pub fn crate_idx(&self) -> u16 {
        (self.impl_def_id >> 48) as u16
    }

    #[inline]
    pub fn local_def_id(&self) -> u32 {
        ((self.impl_def_id >> 16) & 0xFFFF_FFFF) as u32
    }

    #[inline]
    pub fn cfg_id(&self) -> u16 {
        (self.impl_def_id & 0xFFFF) as u16
    }
}

/// Fixed 16 bytes.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct ImportEdge {
    pub src_mod: u32,
    pub path_off: u32,
    pub alias_name: u32,
    pub flags_cfg: u32,
}
unsafe impl Zeroable for ImportEdge {}
unsafe impl Pod for ImportEdge {}
const _: () = assert!(std::mem::size_of::<ImportEdge>() == 16);

/// Fixed 24 bytes per file inside a crate shard (links out-of-line files to declaring `mod` def!).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct ShardFileEntry {
    pub path_off: u32,
    pub byte_len: u32,
    pub line_count: u32,
    pub fn_count: u32,
    /// `u32::MAX` for crate root (`lib.rs`/`main.rs`) or unlinked files; otherwise `DefRecord` index of `mod foo;`.
    pub parent_mod_def: u32,
    /// Lower 16 bits: `FILE_FLAG_*`; upper 16 bits: inherited `cfg_id`.
    pub file_flags: u32,
}
unsafe impl Zeroable for ShardFileEntry {}
unsafe impl Pod for ShardFileEntry {}
const _: () = assert!(std::mem::size_of::<ShardFileEntry>() == 24);

/// Fixed 128 bytes header for per-crate `shard.ridx` (v4).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ShardHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub flags: u32,
    pub crate_blake3: [u8; 32],
    pub crate_name_off: u32,
    pub num_files: u32,
    pub num_defs: u32,
    pub num_impls: u32,
    pub num_imports: u32,
    pub num_cfgs: u32,
    pub files_off: u32,
    pub files_len: u32,
    pub defs_off: u32,
    pub defs_len: u32,
    pub impls_off: u32,
    pub impls_len: u32,
    pub imports_off: u32,
    pub imports_len: u32,
    pub cfgs_off: u32,
    pub cfgs_len: u32,
    pub str_pool_off: u32,
    pub str_pool_len: u32,
    pub sig_pool_off: u32,
    pub sig_pool_len: u32,
}
unsafe impl Zeroable for ShardHeader {}
unsafe impl Pod for ShardHeader {}
const _: () = assert!(std::mem::size_of::<ShardHeader>() == 128);

// ============================================================================
// Merged Routing Super-Index `world.ridx` Records (v4)
// ============================================================================

/// Fixed 8 bytes per directed Cargo extern-crate dependency edge in `world.ridx`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct WorldCrateDep {
    pub from_crate: u16,
    pub to_crate: u16,
    pub extern_name_off: u32,
}
unsafe impl Zeroable for WorldCrateDep {}
unsafe impl Pod for WorldCrateDep {}
const _: () = assert!(std::mem::size_of::<WorldCrateDep>() == 8);

/// Fixed 88 bytes per crate in `world.ridx` (zero implicit padding, unlimited workspace crates).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct WorldCrateEntry {
    pub crate_blake3: [u8; 32],
    pub name_off: u32,
    pub root_path_off: u32,
    pub crate_id: u16,
    pub is_workspace: u16,
    pub edition: u16,
    pub root_file_idx: u16,
    pub num_files: u32,
    pub num_defs: u32,
    pub num_impls: u32,
    pub deps_start: u32,
    pub deps_len: u32,
    pub rev_deps_start: u32,
    pub rev_deps_len: u32,
    pub cfg_bits_off: u32,
    pub cfg_bits_len: u32,
    pub shard_kind: u32,
}
unsafe impl Zeroable for WorldCrateEntry {}
unsafe impl Pod for WorldCrateEntry {}
const _: () = assert!(std::mem::size_of::<WorldCrateEntry>() == 88);

/// Fixed 16 bytes per workspace file in `world.ridx`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct WsFileEntry {
    pub path_off: u32,
    pub fn_base: u32,
    pub crate_id: u16,
    pub fn_count: u16,
    pub byte_len: u32,
}
unsafe impl Zeroable for WsFileEntry {}
unsafe impl Pod for WsFileEntry {}
const _: () = assert!(std::mem::size_of::<WsFileEntry>() == 16);

/// Fixed 8 bytes per workspace function body span for Stage 2 on-demand `pread` + re-parse.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct WsFnSpan {
    pub body_start: u32,
    pub body_len: u32,
}
unsafe impl Zeroable for WsFnSpan {}
unsafe impl Pod for WsFnSpan {}
const _: () = assert!(std::mem::size_of::<WsFnSpan>() == 8);

/// Fixed 168 bytes header for merged `world.ridx` (v4).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct WorldHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub flags: u32,

    pub num_crates: u32,
    pub num_ws_crates: u32,
    pub num_ws_files: u32,
    pub num_ws_fns: u32,
    pub num_global_impls: u32,
    pub num_ident_keys: u32,
    pub num_crate_deps: u32,
    pub _pad: u32,

    pub ws_root_off: u32,
    pub shards_dir_off: u32,

    // Section offsets & byte lengths (every typed slice offset is 8-byte aligned!)
    pub crates_off: u32,
    pub crates_len: u32,
    pub crate_deps_off: u32,
    pub crate_deps_len: u32,
    /// Sorted `u16` transitive workspace reverse-dependency crate IDs per crate.
    pub rev_deps_off: u32,
    pub rev_deps_len: u32,
    pub cfg_bits_off: u32,
    pub cfg_bits_len: u32,

    pub ws_files_off: u32,
    pub ws_files_len: u32,
    pub ws_fn_spans_off: u32,
    pub ws_fn_spans_len: u32,
    pub ws_str_pool_off: u32,
    pub ws_str_pool_len: u32,

    pub impls_off: u32,
    pub impls_len: u32,
    /// Indices (`u32`) into `impls` sorted by `(self_ty_fp, trait_key, impl_def_id)` for O(log N) type->impls!
    pub impls_by_self_off: u32,
    pub impls_by_self_len: u32,

    pub sym_fst_off: u32,
    pub sym_fst_len: u32,
    pub sym_multi_off: u32,
    pub sym_multi_len: u32,

    // Function-level ident inverted index with 7-bit syntax context masks
    pub ident_hashes_off: u32,
    pub ident_hashes_len: u32,
    pub ident_offs_off: u32,
    pub ident_offs_len: u32,
    pub ident_postings_off: u32,
    pub ident_postings_len: u32,
}
unsafe impl Zeroable for WorldHeader {}
unsafe impl Pod for WorldHeader {}
const _: () = assert!(std::mem::size_of::<WorldHeader>() == 168);

// ============================================================================
// Varint, Signature Pool & String Pool Codecs
// ============================================================================

#[inline]
pub fn encode_varint(mut v: u64, out: &mut Vec<u8>) {
    while v >= 0x80 {
        out.push(((v as u8) & 0x7F) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

#[inline]
pub fn decode_varint(buf: &[u8]) -> (u64, usize) {
    let mut val: u64 = 0;
    let mut shift = 0u32;
    let mut i = 0usize;
    while i < buf.len() {
        let b = buf[i];
        if shift < 64 {
            val |= ((b & 0x7F) as u64) << shift;
        }
        i += 1;
        if (b & 0x80) == 0 {
            return (val, i);
        }
        shift = shift.saturating_add(7);
        if shift >= 70 {
            return (val, i);
        }
    }
    (val, i)
}

#[inline]
pub fn read_pool_str(pool: &[u8], off: u32) -> &str {
    let off = off as usize;
    if off >= pool.len() {
        return "";
    }
    let (len, hdr) = decode_varint(&pool[off..]);
    let start = off.saturating_add(hdr);
    if start > pool.len() {
        return "";
    }
    let len_usize = usize::try_from(len).unwrap_or(usize::MAX);
    let end = start.saturating_add(len_usize).min(pool.len());
    std::str::from_utf8(&pool[start..end]).unwrap_or("")
}

/// Decode a v4 signature pool record: `[cfg_id: varint][param_count: u8][sig_len: varint][sig_utf8]`.
#[inline]
pub fn read_sig_entry_meta(sig_pool: &[u8], sig_off: u32) -> (u16, u8, &str) {
    let off = sig_off as usize;
    if off == 0 || off >= sig_pool.len() {
        return (0, PARAM_COUNT_UNKNOWN, "");
    }
    let (cfg_id, n1) = decode_varint(&sig_pool[off..]);
    let p_param = off.saturating_add(n1);
    if p_param >= sig_pool.len() {
        return (cfg_id as u16, PARAM_COUNT_UNKNOWN, "");
    }
    let param_count = sig_pool[p_param];
    let p2 = p_param.saturating_add(1);
    if p2 >= sig_pool.len() {
        return (cfg_id as u16, param_count, "");
    }
    let (len, n2) = decode_varint(&sig_pool[p2..]);
    let start = p2.saturating_add(n2);
    if start > sig_pool.len() {
        return (cfg_id as u16, param_count, "");
    }
    let len_usize = usize::try_from(len).unwrap_or(usize::MAX);
    let end = start.saturating_add(len_usize).min(sig_pool.len());
    let text = std::str::from_utf8(&sig_pool[start..end]).unwrap_or("");
    (cfg_id as u16, param_count, text)
}

/// Validate a typed section `(off, len)` within `bytes[hdr_sz..body_len]` for bounds,
/// pointer alignment, and element size divisibility. Returns the element count.
pub(crate) fn validate_section<T>(
    bytes: &[u8],
    hdr_sz: usize,
    body_len: usize,
    off: u32,
    len: u32,
    name: &str,
) -> std::io::Result<usize> {
    let s = off as usize;
    let l = len as usize;
    let e = s.checked_add(l).ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("{name}: section overflow"),
        )
    })?;
    if s < hdr_sz || e > body_len {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("{name}: section [{s}..{e}) out of bounds [{hdr_sz}..{body_len})"),
        ));
    }
    let elem_sz = std::mem::size_of::<T>();
    if elem_sz == 0 || !l.is_multiple_of(elem_sz) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("{name}: length {l} not divisible by element size {elem_sz}"),
        ));
    }
    let align = std::mem::align_of::<T>();
    let addr = (bytes.as_ptr() as usize).wrapping_add(s);
    if !addr.is_multiple_of(align) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("{name}: offset {s} not aligned to {align}"),
        ));
    }
    Ok(l / elem_sz)
}

/// Decode `(cfg_id, signature_text)` from a signature pool record.
#[inline]
pub fn read_sig_entry(sig_pool: &[u8], sig_off: u32) -> (u16, &str) {
    let (cfg_id, _, text) = read_sig_entry_meta(sig_pool, sig_off);
    (cfg_id, text)
}

/// Deduplicated varint-length-prefixed UTF-8 string pool builder with zero per-string heap allocs.
/// Offset 0 is always `""`.
pub struct StringPoolBuilder {
    buf: Vec<u8>,
    map: rustc_hash::FxHashMap<u64, u32>,
}

impl Default for StringPoolBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl StringPoolBuilder {
    pub fn new() -> Self {
        Self {
            buf: vec![0u8],
            map: rustc_hash::FxHashMap::default(),
        }
    }

    pub fn reserve(&mut self, bytes: usize, entries: usize) {
        self.buf.reserve(bytes);
        self.map.reserve(entries);
    }

    /// Seed the pool directly from an existing shard's raw string pool bytes (`memcpy`) so
    /// incremental shard patching can reuse all unchanged string offsets verbatim without
    /// re-hashing or re-interning unchanged defs/files/imports.
    pub fn seed_raw(&mut self, raw: &[u8]) {
        if !raw.is_empty() {
            self.buf.clear();
            self.buf.extend_from_slice(raw);
            self.map.clear();
        }
    }

    pub fn intern(&mut self, s: &str) -> u32 {
        if s.is_empty() {
            return 0;
        }
        let h = hash64_str(s);
        if let Some(&off) = self.map.get(&h)
            && read_pool_str(&self.buf, off) == s
        {
            return off;
        }
        let off = self.buf.len() as u32;
        encode_varint(s.len() as u64, &mut self.buf);
        self.buf.extend_from_slice(s.as_bytes());
        self.map.entry(h).or_insert(off);
        off
    }

    pub fn drop_index(&mut self) {
        self.map = rustc_hash::FxHashMap::default();
    }

    pub fn into_bytes(self) -> Vec<u8> {
        self.buf
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.buf
    }
}

/// Pack a symbol target for `SymbolFST` (and `sym_multi` side table).
#[inline]
pub fn pack_sym_target(crate_idx: u16, local_def_idx: u32, kind: DefKind) -> u64 {
    ((crate_idx as u64) << 40)
        | (((local_def_idx as u64) & 0xFFFF_FFFF) << 8)
        | (kind as u64 & 0xFF)
}

/// Unpack a symbol target from `SymbolFST` / `sym_multi`.
#[inline]
pub fn unpack_sym_target(packed: u64) -> (u16, u32, DefKind) {
    let crate_idx = ((packed >> 40) & 0xFFFF) as u16;
    let local_def = ((packed >> 8) & 0xFFFF_FFFF) as u32;
    let kind = DefKind::from_u8((packed & 0xFF) as u8);
    (crate_idx, local_def, kind)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semantic_v9_keeps_binary_format_v4() {
        assert_eq!(FORMAT_VERSION, 4);
        assert_eq!(SEMANTIC_VERSION, 14);
    }
}
