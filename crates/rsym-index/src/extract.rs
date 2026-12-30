//! Single-pass `SkeletonOnly` AST event consumer (v4):
//! - Extracts `DefRecord` (32B), `ImplRecord` (24B), `ImportEdge` (16B), `#[cfg]` tags,
//!   human-readable + resolver-useful UTF-8 signatures in `sig_pool`, and zero-copy `doc_ptr`.
//! - Supports `extern crate` (`IMPORT_FLAG_EXTERN_CRATE`), `RECORD_FIELD`, `VARIANT`,
//!   out-of-line `mod foo;` (`DEF_FLAG_OUTLINE_MOD`), and `#[path = "..."]`.
//! - Links out-of-line module declarations to target `ShardFileEntry`s (`parent_mod_def` +
//!   inherited `cfg_id` + `FILE_FLAG_CRATE_ROOT` / `FILE_FLAG_MOD_RS`).
//! - Applies external-crate pruning (`mod`/`use`/`pub`/`impl`/`macro_rules!`/`#[lang]` kept;
//!   private non-exportable items pruned).
//! - For workspace crates, extracts the function-level inverted index in the same single pass.

use std::io;
use std::path::{Component, Path, PathBuf};

use rsym_parser::{
    Edition, Input, LexedStr, Output, PrefixEntryPoint, Step, SyntaxKind, TopEntryPoint,
};
use rsym_store::{
    CTX_FIELD, CTX_IMPORT, CTX_ITEM_MACRO, CTX_MACRO, CTX_METHOD_CALL, CTX_PATH_SEG,
    CTX_QUALIFIED_SEG, CTX_TYPE, DEF_FLAG_ASYNC, DEF_FLAG_CONST, DEF_FLAG_HAS_BODY,
    DEF_FLAG_HAS_NESTED_ITEMS, DEF_FLAG_HAS_SELF_PARAM, DEF_FLAG_LANG_ITEM, DEF_FLAG_OUTLINE_MOD,
    DEF_FLAG_TRAIT_IMPL_ITEM, DEF_FLAG_UNSAFE, DefKind, DefRecord, FILE_FLAG_CRATE_ROOT,
    FILE_FLAG_INCLUDED, FILE_FLAG_MOD_RS, FILE_FLAG_UNATTACHED, IMPORT_FLAG_EXTERN_CRATE,
    IMPORT_FLAG_GLOB, IMPORT_FLAG_PUB, ImplRecord, ImportEdge, PARAM_COUNT_UNKNOWN, ShardFileEntry,
    StringPoolBuilder, Visibility, WsFnSpan, decode_varint, encode_varint, hash64, hash64_str,
    pack_kind_flags,
};
use rustc_hash::{FxHashMap, FxHashSet};

/// Convert numeric Rust edition (`2015`, `2018`, `2021`, `2024`) to `rsym_parser::Edition`.
#[inline]
pub fn edition_from_u16(edition: u16) -> Edition {
    match edition {
        2015 => Edition::Edition2015,
        2018 => Edition::Edition2018,
        2021 => Edition::Edition2021,
        _ => Edition::Edition2024,
    }
}

#[derive(Debug, Default, Clone)]
pub struct ExtractStats {
    pub files: u64,
    pub lines: u64,
    pub raw_bytes: u64,
    pub skipped_body_bytes: u64,
    pub skipped_blocks: u64,
    pub nested_item_blocks: u64,
    pub nested_impls_recovered: u64,
    pub nested_macros_recovered: u64,
    pub defs_extracted: u64,
    pub defs_pruned: u64,
    pub impls_extracted: u64,
    pub derived_impls_synthesized: u64,
    pub imports_extracted: u64,
    pub doc_bytes_referenced: u64,
}

impl ExtractStats {
    pub fn merge(&mut self, other: &ExtractStats) {
        self.files += other.files;
        self.lines += other.lines;
        self.raw_bytes += other.raw_bytes;
        self.skipped_body_bytes += other.skipped_body_bytes;
        self.skipped_blocks += other.skipped_blocks;
        self.nested_item_blocks += other.nested_item_blocks;
        self.nested_impls_recovered += other.nested_impls_recovered;
        self.nested_macros_recovered += other.nested_macros_recovered;
        self.defs_extracted += other.defs_extracted;
        self.defs_pruned += other.defs_pruned;
        self.impls_extracted += other.impls_extracted;
        self.derived_impls_synthesized += other.derived_impls_synthesized;
        self.imports_extracted += other.imports_extracted;
        self.doc_bytes_referenced += other.doc_bytes_referenced;
    }
}

/// Workspace-only per-crate inverted index accumulator.
#[derive(Debug, Default)]
pub struct WorkspaceCrateIndex {
    pub file_paths: Vec<String>,
    pub file_byte_lens: Vec<u32>,
    pub file_fn_counts: Vec<u16>,
    pub fn_spans: Vec<WsFnSpan>,
    /// Function-level ident postings: `(ident_hash, local_file_idx, fn_idx, ctx_mask)`
    pub ident_postings: Vec<(u64, u16, u16, u8)>,
}

#[derive(Debug, Clone)]
pub struct PendingMacroCall {
    pub path: String,
    pub args_src: String,
    pub file_idx: u16,
    pub enclosing_mod_def: u32,
    pub enclosing_scope: Option<(u32, DefKind, String, bool)>,
    pub cfg_expr: String,
    pub span_start: u32,
    pub span_len: u32,
}

#[derive(Debug, Clone)]
pub struct PendingProcMacro {
    pub file_idx: u16,
    pub enclosing_mod_def: u32,
    pub cfg_expr: String,
    pub span_start: u32,
    pub span_len: u32,
    /// Item source without outer attributes (used for attribute proc-macros).
    pub item_src: String,
    /// Item source preserving non-`#[derive]` helper attributes (used for `#[derive(...)]` proc-macros).
    pub derive_item_src: String,
    pub derives: Vec<String>,
    /// `(optional_qualifier_crate, attr_name, optional_paren_args)`
    pub custom_attrs: Vec<(Option<String>, String, Option<String>)>,
    /// Exact `(span_start, span_len)` anchored at the `#[pin_project(...)]` attribute,
    /// used strictly by the pure-static fallback so generic `--proc-macros` base-item
    /// deduplication (`existing.span_start == pm.span_start`) stays intact.
    pub pin_project_attr_span: Option<(u32, u32)>,
}

#[derive(Debug, Clone)]
pub struct CapturedMacroDef {
    pub name: String,
    pub full_src: String,
    pub is_exported: bool,
    pub file_idx: u16,
}

#[derive(Debug, Clone)]
struct OutlineModDecl {
    mod_def_idx: u32,
    decl_file_idx: u16,
    mod_name: String,
    inline_mod_dirs: Vec<String>,
    path_attr: Option<String>,
    cfg_id: u16,
}

/// Per-crate builder holding all shard sections in flat local buffers.
/// Dropped immediately after serializing `<blake3>.ridx` to disk!
pub struct CrateShardBuilder {
    pub crate_idx: u16,
    pub crate_name: String,
    pub is_workspace: bool,
    pub shard_kind: u32,
    pub edition: Edition,
    pub files: Vec<ShardFileEntry>,
    pub defs: Vec<DefRecord>,
    pub impls: Vec<ImplRecord>,
    pub imports: Vec<ImportEdge>,
    pub cfgs: Vec<u32>,
    cfg_map: FxHashMap<String, u16>,
    cfg_strings: Vec<String>,
    pub str_pool: StringPoolBuilder,
    pub sig_pool: Vec<u8>,
    sig_dedup: FxHashMap<u64, u32>,
    sig_tmp: Vec<u8>,
    pub stats: ExtractStats,
    pub ws_index: Option<WorkspaceCrateIndex>,
    // Temporary module-linking state (cleared in `drop_dedup_maps` after `link_module_files`)
    file_paths: Vec<PathBuf>,
    file_inner_cfgs: Vec<String>,
    file_own_cfgs: Vec<u16>,
    outline_mods: Vec<OutlineModDecl>,
    path_loaded_files: FxHashSet<u16>,
    file_root_imports: Vec<(usize, u16)>,
    file_root_defs: Vec<(usize, u16)>,
    include_edges: Vec<(u16, u16)>,
    // Temporary macro-expansion capture tables (cleared in `drop_dedup_maps` -> 0 bytes in shard!)
    pub captured_macro_defs: Vec<CapturedMacroDef>,
    pub pending_macro_calls: Vec<PendingMacroCall>,
    pub pending_proc_macros: Vec<PendingProcMacro>,
    /// True iff any extracted workspace file contained both real `#[... macro_export ...]`
    /// and `macro_rules!` tokens (reuses the single `LexedStr` built during extraction).
    pub has_exported_macro_tokens: bool,
    /// Local `file_id`s of workspace files extracted by this builder that contained real
    /// `#[... macro_export ...]` + `macro_rules!` tokens (consulted after final linking &
    /// `include!()` promotion so attachment, inclusion, and transitive `#[cfg]` are exact).
    pub(crate) exported_macro_fids: Vec<u16>,
    // Reusable scratch for inverted-index per-fn deduplication
    scratch_fn_idents: FxHashMap<u64, u8>,
    /// Set if any infallible `extract_file` / `extract_included_file*` call hit the `u16` file-ID cap.
    file_id_overflow_err: Option<String>,
}

impl CrateShardBuilder {
    pub fn new(
        crate_idx: u16,
        crate_name: String,
        is_workspace: bool,
        shard_kind: u32,
        edition: Edition,
    ) -> Self {
        let mut str_pool = StringPoolBuilder::new();
        let _ = str_pool.intern(&crate_name);
        let sig_pool = vec![0u8]; // off 0 = empty sig, cfg 0
        Self {
            crate_idx,
            crate_name,
            is_workspace,
            shard_kind,
            edition,
            files: Vec::new(),
            defs: Vec::new(),
            impls: Vec::new(),
            imports: Vec::new(),
            cfgs: vec![0], // cfg_id 0 = unconditional
            cfg_map: FxHashMap::default(),
            cfg_strings: vec![String::new()],
            str_pool,
            sig_pool,
            sig_dedup: FxHashMap::default(),
            sig_tmp: Vec::with_capacity(528),
            stats: ExtractStats::default(),
            ws_index: if is_workspace {
                Some(WorkspaceCrateIndex::default())
            } else {
                None
            },
            file_paths: Vec::new(),
            file_inner_cfgs: Vec::new(),
            file_own_cfgs: Vec::new(),
            outline_mods: Vec::new(),
            path_loaded_files: FxHashSet::default(),
            file_root_imports: Vec::new(),
            file_root_defs: Vec::new(),
            include_edges: Vec::new(),
            captured_macro_defs: Vec::new(),
            pending_macro_calls: Vec::new(),
            pending_proc_macros: Vec::new(),
            has_exported_macro_tokens: false,
            exported_macro_fids: Vec::new(),
            scratch_fn_idents: FxHashMap::default(),
            file_id_overflow_err: None,
        }
    }

    pub fn intern_cfg(&mut self, cfg_expr: &str) -> u16 {
        let trimmed = cfg_expr.trim();
        if trimmed.is_empty() {
            return 0;
        }
        if let Some(&id) = self.cfg_map.get(trimmed) {
            return id;
        }
        if self.cfgs.len() >= u16::MAX as usize {
            return 0;
        }
        let str_off = self.str_pool.intern(trimmed);
        let id = self.cfgs.len() as u16;
        self.cfgs.push(str_off);
        self.cfg_strings.push(trimmed.to_owned());
        self.cfg_map.insert(trimmed.to_owned(), id);
        id
    }

    /// Seed `str_pool`, `sig_pool`, and `cfgs` directly from an existing shard's raw slices
    /// (`memcpy`) when all `old_cfgs` entries are unique, allowing incremental shard patching
    /// to preserve every unchanged def/file/import offset verbatim with zero re-hashing.
    pub fn seed_from_old_pools(
        &mut self,
        old_str_pool: &[u8],
        old_sig_pool: &[u8],
        old_cfgs: &[u32],
    ) -> bool {
        if old_str_pool.is_empty() || old_sig_pool.is_empty() || old_cfgs.is_empty() {
            return false;
        }
        let mut cfg_map: FxHashMap<String, u16> =
            FxHashMap::with_capacity_and_hasher(old_cfgs.len(), Default::default());
        let mut cfg_strings: Vec<String> = Vec::with_capacity(old_cfgs.len());
        cfg_strings.push(String::new());
        for (cid, &off) in old_cfgs.iter().enumerate().skip(1) {
            let expr = rsym_store::read_pool_str(old_str_pool, off).trim();
            if expr.is_empty() || cfg_map.contains_key(expr) {
                return false;
            }
            cfg_map.insert(expr.to_owned(), cid as u16);
            cfg_strings.push(expr.to_owned());
        }
        self.str_pool.seed_raw(old_str_pool);
        self.sig_pool.clear();
        self.sig_pool.extend_from_slice(old_sig_pool);
        self.sig_dedup.clear();
        self.cfgs.clear();
        self.cfgs.extend_from_slice(old_cfgs);
        self.cfg_map = cfg_map;
        self.cfg_strings = cfg_strings;
        true
    }

    fn combine_cfg_ids(&mut self, a: u16, b: u16) -> u16 {
        if a == 0 {
            return b;
        }
        if b == 0 || a == b {
            return a;
        }
        let sa = self
            .cfg_strings
            .get(a as usize)
            .cloned()
            .unwrap_or_default();
        let sb = self
            .cfg_strings
            .get(b as usize)
            .cloned()
            .unwrap_or_default();
        if sa.is_empty() {
            return b;
        }
        if sb.is_empty() {
            return a;
        }
        let combined = combine_cfg_exprs(&sa, &sb);
        if combined == sa {
            return a;
        }
        if combined == sb {
            return b;
        }
        self.intern_cfg(&combined)
    }

    pub fn drop_dedup_maps(&mut self) {
        self.cfg_map = FxHashMap::default();
        self.cfg_strings = Vec::new();
        self.sig_dedup = FxHashMap::default();
        self.sig_tmp = Vec::new();
        self.str_pool.drop_index();
        self.file_paths = Vec::new();
        self.file_inner_cfgs = Vec::new();
        self.file_own_cfgs = Vec::new();
        self.outline_mods = Vec::new();
        self.path_loaded_files = FxHashSet::default();
        self.file_root_imports = Vec::new();
        self.file_root_defs = Vec::new();
        self.include_edges = Vec::new();
        self.captured_macro_defs = Vec::new();
        self.pending_macro_calls = Vec::new();
        self.pending_proc_macros = Vec::new();
        self.scratch_fn_idents = FxHashMap::default();
    }

    pub fn intern_sig(&mut self, cfg_id: u16, param_count: u8, sig_utf8: &str) -> u32 {
        let sig_bytes = sig_utf8.as_bytes();
        if cfg_id == 0 && param_count == PARAM_COUNT_UNKNOWN && sig_bytes.is_empty() {
            return 0;
        }
        self.sig_tmp.clear();
        encode_varint(cfg_id as u64, &mut self.sig_tmp);
        self.sig_tmp.push(param_count);
        encode_varint(sig_bytes.len() as u64, &mut self.sig_tmp);
        self.sig_tmp.extend_from_slice(sig_bytes);
        let h = hash64(&self.sig_tmp);
        if let Some(&off) = self.sig_dedup.get(&h) {
            let s = off as usize;
            let e = s + self.sig_tmp.len();
            if e <= self.sig_pool.len() && &self.sig_pool[s..e] == self.sig_tmp.as_slice() {
                return off;
            }
        }
        let off = self.sig_pool.len() as u32;
        self.sig_pool.extend_from_slice(&self.sig_tmp);
        self.sig_dedup.entry(h).or_insert(off);
        off
    }

    pub fn decode_sig_cfg(&self, sig_off: u32) -> u16 {
        if sig_off == 0 || (sig_off as usize) >= self.sig_pool.len() {
            return 0;
        }
        decode_varint(&self.sig_pool[sig_off as usize..]).0 as u16
    }

    pub fn decode_sig(&self, sig_off: u32) -> (u16, u8, String) {
        if sig_off == 0 || (sig_off as usize) >= self.sig_pool.len() {
            return (0, PARAM_COUNT_UNKNOWN, String::new());
        }
        let slice = &self.sig_pool[sig_off as usize..];
        let (cfg_id, n1) = decode_varint(slice);
        let Some(&param_count) = slice.get(n1) else {
            return (cfg_id as u16, PARAM_COUNT_UNKNOWN, String::new());
        };
        let (sig_len, n2) = decode_varint(&slice[n1 + 1..]);
        let start = n1 + 1 + n2;
        let end = start.saturating_add(sig_len as usize).min(slice.len());
        let text = std::str::from_utf8(&slice[start..end])
            .unwrap_or("")
            .to_owned();
        (cfg_id as u16, param_count, text)
    }

    pub fn file_path(&self, file_idx: u16) -> Option<&Path> {
        self.file_paths.get(file_idx as usize).map(PathBuf::as_path)
    }

    /// Return `true` if `caller_file_idx` is already transitively included from `candidate_path`
    /// (cycle guard for `include!()` chains while allowing distinct modules to include the same file).
    pub fn include_chain_contains(&self, caller_file_idx: u16, candidate_path: &Path) -> bool {
        let target = normalize_path(candidate_path);
        let mut stack = vec![caller_file_idx];
        let mut seen = FxHashSet::default();
        while let Some(cur) = stack.pop() {
            if !seen.insert(cur) {
                continue;
            }
            if self
                .file_paths
                .get(cur as usize)
                .is_some_and(|p| normalize_path(p) == target)
            {
                return true;
            }
            for &(from_fid, to_fid) in &self.include_edges {
                if to_fid == cur {
                    stack.push(from_fid);
                }
            }
        }
        false
    }

    /// Return an `io::Error` if any extraction or `include!()` exceeded the `u16` file-ID limit.
    pub(crate) fn check_file_id_capacity(&self) -> io::Result<()> {
        if let Some(ref msg) = self.file_id_overflow_err {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, msg.clone()));
        }
        if self.files.len() > u16::MAX as usize {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "crate `{}` exceeds maximum supported file count ({} > {})",
                    self.crate_name,
                    self.files.len(),
                    u16::MAX
                ),
            ));
        }
        Ok(())
    }

    fn checked_next_file_id(&self, file_path: &Path) -> io::Result<u16> {
        let len = self.files.len();
        if len >= u16::MAX as usize {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "crate `{}` exceeds maximum supported file count ({} files; cannot add {})",
                    self.crate_name,
                    u16::MAX,
                    file_path.display()
                ),
            ));
        }
        u16::try_from(len).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "crate `{}` file ID overflow for {}",
                    self.crate_name,
                    file_path.display()
                ),
            )
        })
    }

    /// Parse and extract a single `.rs` source file in `ParseMode::SkeletonOnly`.
    /// Records an overflow error (without wrapping file IDs) if the crate exceeds `u16::MAX` files;
    /// fallible callers should prefer [`Self::try_extract_file`].
    pub fn extract_file(&mut self, file_path: &Path, src: &str) {
        if let Err(e) = self.try_extract_file(file_path, src)
            && self.file_id_overflow_err.is_none()
        {
            self.file_id_overflow_err = Some(e.to_string());
        }
    }

    /// Fallible version of [`Self::extract_file`] enforcing explicit `u16` file-ID capacity bounds.
    pub fn try_extract_file(&mut self, file_path: &Path, src: &str) -> io::Result<()> {
        self.extract_file_inner(file_path, src, u32::MAX, "", false)
    }

    /// Extract an `include!(...)` / `OUT_DIR` generated `.rs` file as a real `ShardFileEntry`
    /// linked directly to `parent_mod_def`, so Go-to-Def & Hover jump to the real generated file.
    pub fn extract_included_file(
        &mut self,
        included_path: &Path,
        src: &str,
        parent_mod_def: u32,
        inherited_cfg: &str,
    ) {
        self.extract_included_file_from(0, included_path, src, parent_mod_def, inherited_cfg);
    }

    /// Fallible version of [`Self::extract_included_file_from`] enforcing `u16` file-ID capacity.
    pub fn try_extract_included_file_from(
        &mut self,
        caller_file_idx: u16,
        included_path: &Path,
        src: &str,
        parent_mod_def: u32,
        inherited_cfg: &str,
    ) -> io::Result<()> {
        let norm_inc = normalize_path(included_path);
        if let Some(existing_fid) = self
            .file_paths
            .iter()
            .enumerate()
            .skip(1)
            .find_map(|(i, p)| {
                let f = self.files.get(i)?;
                let is_unattached_candidate = (f.file_flags & FILE_FLAG_UNATTACHED) != 0
                    && (f.file_flags & FILE_FLAG_INCLUDED) == 0
                    && f.parent_mod_def == u32::MAX;
                (is_unattached_candidate && normalize_path(p) == norm_inc).then_some(i)
            })
        {
            let existing_fid_u16 = u16::try_from(existing_fid).map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "crate `{}` file ID overflow attaching {}",
                        self.crate_name,
                        included_path.display()
                    ),
                )
            })?;
            let inc_cfg = self.intern_cfg(inherited_cfg);
            let existing_own = self.file_own_cfgs.get(existing_fid).copied().unwrap_or(0);
            let combined_own = self.combine_cfg_ids(inc_cfg, existing_own);
            if let Some(slot) = self.file_own_cfgs.get_mut(existing_fid) {
                *slot = combined_own;
            }
            let existing_cfg = (self.files[existing_fid].file_flags >> 16) as u16;
            let combined = self.combine_cfg_ids(inc_cfg, existing_cfg);
            let low = ((self.files[existing_fid].file_flags & 0xFFFF) | FILE_FLAG_INCLUDED)
                & !FILE_FLAG_UNATTACHED;
            self.files[existing_fid].parent_mod_def = parent_mod_def;
            self.files[existing_fid].file_flags = low | ((combined as u32) << 16);
            self.include_edges.push((caller_file_idx, existing_fid_u16));
            return Ok(());
        }
        let child_fid = self.checked_next_file_id(included_path)?;
        self.extract_file_inner(included_path, src, parent_mod_def, inherited_cfg, true)?;
        if (child_fid as usize) < self.files.len() {
            self.include_edges.push((caller_file_idx, child_fid));
        }
        Ok(())
    }

    /// Same as [`Self::extract_included_file`], recording the exact declaring `caller_file_idx`
    /// so crate-root reachability propagates only through attached `include!()` chains.
    ///
    /// If `included_path` was already scanned as a standalone `.rs` file inside `src/` and is
    /// currently unattached (`FILE_FLAG_UNATTACHED`, not already linked by `mod` or `include!`),
    /// attaches that existing `ShardFileEntry` in-place rather than creating a duplicate entry
    /// (so `locate_file` resolves directly to the attached entry with the true `parent_mod_def`).
    pub fn extract_included_file_from(
        &mut self,
        caller_file_idx: u16,
        included_path: &Path,
        src: &str,
        parent_mod_def: u32,
        inherited_cfg: &str,
    ) {
        if let Err(e) = self.try_extract_included_file_from(
            caller_file_idx,
            included_path,
            src,
            parent_mod_def,
            inherited_cfg,
        ) && self.file_id_overflow_err.is_none()
        {
            self.file_id_overflow_err = Some(e.to_string());
        }
    }

    fn extract_file_inner(
        &mut self,
        file_path: &Path,
        src: &str,
        parent_mod_def: u32,
        inherited_cfg: &str,
        is_included: bool,
    ) -> io::Result<()> {
        let local_file_idx = self.checked_next_file_id(file_path)?;
        let path_str = file_path.to_string_lossy().into_owned();
        let path_off = self.str_pool.intern(&path_str);
        let line_count = src.as_bytes().iter().filter(|&&b| b == b'\n').count() as u32 + 1;

        self.stats.files += 1;
        self.stats.lines += line_count as u64;
        self.stats.raw_bytes += src.len() as u64;

        let edition = self.edition;
        let lexed = LexedStr::new(edition, src);
        if self.is_workspace
            && src.contains("macro_export")
            && src.contains("macro_rules")
            && crate::plan::lexed_defines_exported_macro(&lexed)
        {
            self.has_exported_macro_tokens = true;
            self.exported_macro_fids.push(local_file_idx);
        }
        let (input, tok_map) = lexed.to_input_with_map(edition);
        let output = TopEntryPoint::SourceFile.parse_skeleton(&input);

        let fn_count_start = self.ws_index.as_ref().map_or(0, |w| w.fn_spans.len());

        let mut walker = FileWalker::new(
            self,
            local_file_idx,
            src,
            &lexed,
            &input,
            &tok_map,
            0,
            None,
            (parent_mod_def != u32::MAX).then_some(parent_mod_def),
            inherited_cfg.to_owned(),
        );
        walker.walk(&output, false);
        let file_fn_count = walker.file_fn_count;
        let file_inner_cfg = std::mem::take(&mut walker.file_inner_cfg);
        drop(walker);

        let (file_flags, own_cfg) = if is_included {
            let cfg_id = self.intern_cfg(inherited_cfg);
            (FILE_FLAG_INCLUDED | ((cfg_id as u32) << 16), cfg_id)
        } else {
            let mut f = 0u32;
            if local_file_idx == 0 {
                f |= FILE_FLAG_CRATE_ROOT;
            }
            if file_path.file_name().and_then(|s| s.to_str()) == Some("mod.rs") {
                f |= FILE_FLAG_MOD_RS;
            }
            (f, 0)
        };

        self.files.push(ShardFileEntry {
            path_off,
            byte_len: src.len() as u32,
            line_count,
            fn_count: file_fn_count as u32,
            parent_mod_def,
            file_flags,
        });
        self.file_paths.push(file_path.to_path_buf());
        self.file_inner_cfgs.push(file_inner_cfg);
        self.file_own_cfgs.push(own_cfg);

        if let Some(ws) = self.ws_index.as_mut() {
            ws.file_paths.push(path_str);
            ws.file_byte_lens.push(src.len() as u32);
            let actual_fns = (ws.fn_spans.len() - fn_count_start).min(u16::MAX as usize) as u16;
            ws.file_fn_counts.push(actual_fns);
        }
        Ok(())
    }

    /// Extract skeleton items from a macro-expanded Rust snippet, attributing every generated
    /// `DefRecord` / `ImplRecord` / `ImportEdge` back to `(file_idx, anchor_span_start, anchor_span_len)`
    /// inside the original source file (zero resident `TokenTree`s).
    #[allow(clippy::too_many_arguments)]
    pub fn extract_expanded_snippet(
        &mut self,
        file_idx: u16,
        enclosing_mod_def: u32,
        enclosing_scope: Option<(u32, DefKind, String, bool)>,
        anchor_span_start: u32,
        anchor_span_len: u32,
        inherited_cfg: &str,
        expanded_src: &str,
    ) {
        if expanded_src.trim().is_empty() {
            return;
        }
        let edition = self.edition;
        let lexed = LexedStr::new(edition, expanded_src);
        let (input, tok_map) = lexed.to_input_with_map(edition);
        let output = TopEntryPoint::SourceFile.parse_skeleton(&input);

        let mut walker = FileWalker::new(
            self,
            file_idx,
            expanded_src,
            &lexed,
            &input,
            &tok_map,
            0,
            Some((anchor_span_start, anchor_span_len)),
            (enclosing_mod_def != u32::MAX).then_some(enclosing_mod_def),
            inherited_cfg.to_owned(),
        );
        if let Some((def_idx, kind, qual_name, is_trait_impl)) = enclosing_scope {
            walker.scopes.push(ScopeEntry {
                def_idx,
                kind,
                vis: Visibility::Pub,
                qual_name,
                is_trait_impl,
                pruned: false,
            });
        }
        walker.is_expanded_mode = true;
        walker.walk(&output, false);
    }

    /// Link every out-of-line `mod foo;` (`DEF_FLAG_OUTLINE_MOD`) to its target `ShardFileEntry`
    /// (`parent_mod_def` + inherited `cfg_id`), and patch file-root `DefRecord.parent_def` and
    /// `ImportEdge.src_mod` so the crate has a unified module tree rooted at `u32::MAX`.
    /// Idempotent: may be invoked both before and after macro expansion.
    pub fn link_module_files(&mut self) {
        if self.files.is_empty() {
            return;
        }

        // 1. Apply crate-root / mod.rs flags and file-level `#![cfg(...)]`.
        self.files[0].file_flags =
            (self.files[0].file_flags | FILE_FLAG_CRATE_ROOT) & !FILE_FLAG_UNATTACHED;
        self.files[0].parent_mod_def = u32::MAX;
        if self.file_own_cfgs.len() < self.files.len() {
            self.file_own_cfgs.resize(self.files.len(), 0);
        }
        for fid in 0..self.file_inner_cfgs.len() {
            if !self.file_inner_cfgs[fid].is_empty() {
                let inner_cfg = std::mem::take(&mut self.file_inner_cfgs[fid]);
                let cid = self.intern_cfg(&inner_cfg);
                let own_combined = self.combine_cfg_ids(self.file_own_cfgs[fid], cid);
                self.file_own_cfgs[fid] = own_combined;
                let existing = (self.files[fid].file_flags >> 16) as u16;
                let combined = self.combine_cfg_ids(existing, cid);
                let low = self.files[fid].file_flags & 0xFFFF;
                self.files[fid].file_flags = low | ((combined as u32) << 16);
            }
        }

        // 2. Build normalized path -> file_idx map.
        let mut path_to_idx: FxHashMap<PathBuf, u16> = FxHashMap::default();
        for (i, p) in self.file_paths.iter().enumerate() {
            path_to_idx.insert(normalize_path(p), i as u16);
        }

        // 3. Resolve out-of-line `mod` declarations (2 passes so files loaded via `#[path]`
        //    are known before resolving their own child `mod` declarations!). Unlinked decls
        //    are retained so later macro / `include!()` rounds can link them cleanly.
        let decls = std::mem::take(&mut self.outline_mods);
        let mut linked_decl = vec![false; decls.len()];
        let mut linked_via_path_attr = vec![false; self.files.len()];

        for _pass in 0..2 {
            for (di, decl) in decls.iter().enumerate() {
                if linked_decl[di] {
                    continue;
                }
                let decl_fid = decl.decl_file_idx;
                let decl_path = &self.file_paths[decl_fid as usize];
                let decl_dir = decl_path.parent().unwrap_or(Path::new(""));
                let is_root_or_mod_rs = decl_fid == 0
                    || (self.files[decl_fid as usize].file_flags & FILE_FLAG_MOD_RS) != 0
                    || self.path_loaded_files.contains(&decl_fid);

                let mut mod_base = decl_dir.to_path_buf();
                if !is_root_or_mod_rs && let Some(stem) = decl_path.file_stem() {
                    mod_base.push(stem);
                }
                for sub in &decl.inline_mod_dirs {
                    mod_base.push(sub);
                }

                let target_fid = if let Some(path_attr) = decl.path_attr.as_deref() {
                    let c1 = normalize_path(&mod_base.join(path_attr));
                    path_to_idx.get(&c1).copied().or_else(|| {
                        let c2 = normalize_path(&decl_dir.join(path_attr));
                        path_to_idx.get(&c2).copied()
                    })
                } else {
                    let c1 = normalize_path(&mod_base.join(format!("{}.rs", decl.mod_name)));
                    let c2 = normalize_path(&mod_base.join(&decl.mod_name).join("mod.rs"));
                    path_to_idx
                        .get(&c1)
                        .copied()
                        .or_else(|| path_to_idx.get(&c2).copied())
                };

                if let Some(tfid) = target_fid
                    && tfid != decl_fid
                    && tfid != 0
                {
                    linked_decl[di] = true;
                    if decl.path_attr.is_some() {
                        self.path_loaded_files.insert(tfid);
                    }
                    let existing_parent = self.files[tfid as usize].parent_mod_def;
                    let decl_is_attached =
                        (self.files[decl_fid as usize].file_flags & FILE_FLAG_UNATTACHED) == 0;
                    let existing_is_attached = existing_parent != u32::MAX
                        && self.defs.get(existing_parent as usize).is_some_and(|d| {
                            self.files
                                .get(d.file_id as usize)
                                .is_some_and(|f| (f.file_flags & FILE_FLAG_UNATTACHED) == 0)
                        });
                    let existing_is_doc_only = existing_parent != u32::MAX
                        && self.defs.get(existing_parent as usize).is_some_and(|d| {
                            let cid = self.decode_sig_cfg(d.sig_off);
                            cid != 0
                                && self
                                    .cfg_strings
                                    .get(cid as usize)
                                    .is_some_and(|s| rsym_cfg::cfg_str_is_doc_only(s))
                        });
                    let decl_is_doc_only = decl.cfg_id != 0
                        && self
                            .cfg_strings
                            .get(decl.cfg_id as usize)
                            .is_some_and(|s| rsym_cfg::cfg_str_is_doc_only(s));
                    let existing_via_path = linked_via_path_attr[tfid as usize];
                    // Link if unlinked, prefer an attached declarer over an unattached orphan,
                    // prefer a direct non-`#[path]` mod declaration over a foreign `#[path = "..."]`
                    // reuse (e.g. `std/src/os/unix/ffi/os_str.rs` reused by `fortanix_sgx/ffi.rs`),
                    // prefer a non-doc-only `mod` declaration over a `#[cfg(doc)]` stub (e.g.
                    // Rust 1.100+ `std/src/os/mod.rs`), or prefer an unconditional `mod` decl
                    // over a cfg-gated one.
                    let should_replace = existing_parent == u32::MAX
                        || (decl_is_attached && !existing_is_attached)
                        || ((decl_is_attached || !existing_is_attached)
                            && ((existing_via_path
                                && decl.path_attr.is_none()
                                && !decl_is_doc_only)
                                || (existing_is_doc_only && !decl_is_doc_only)
                                || (decl.cfg_id == 0
                                    && !decl_is_doc_only
                                    && (existing_via_path || decl.path_attr.is_none()))));
                    if should_replace {
                        self.files[tfid as usize].parent_mod_def = decl.mod_def_idx;
                        linked_via_path_attr[tfid as usize] = decl.path_attr.is_some();
                        let own_cfg = self.file_own_cfgs.get(tfid as usize).copied().unwrap_or(0);
                        let combined = self.combine_cfg_ids(decl.cfg_id, own_cfg);
                        let low =
                            (self.files[tfid as usize].file_flags & 0xFFFF) & !FILE_FLAG_UNATTACHED;
                        self.files[tfid as usize].file_flags = low | ((combined as u32) << 16);
                        if existing_parent != u32::MAX && existing_parent != decl.mod_def_idx {
                            for def in &mut self.defs {
                                if def.file_id == tfid && def.parent_def == existing_parent {
                                    def.parent_def = decl.mod_def_idx;
                                }
                            }
                            for imp in &mut self.imports {
                                if imp.src_mod == existing_parent {
                                    // Re-point imports that belonged to `tfid` (now owned by
                                    // `decl.mod_def_idx`) only when `existing_parent` was the
                                    // previous stub module def for `tfid`.
                                    imp.src_mod = decl.mod_def_idx;
                                }
                            }
                        }
                    }
                }
            }
        }
        self.outline_mods = decls
            .into_iter()
            .zip(linked_decl)
            .filter_map(|(decl, linked)| (!linked).then_some(decl))
            .collect();

        // 4. Propagate reachability from crate root (`fid = 0`) across linked `mod` edges and
        //    recorded `include!()` edges with cycle protection. Any `.rs` file not reachable from
        //    `fid = 0` (orphaned files, their child `mod`s, or files only `include!`d from
        //    unreachable files) is marked `FILE_FLAG_UNATTACHED`.
        let n_files = self.files.len();
        let mut adj: Vec<Vec<u16>> = vec![Vec::new(); n_files];
        for (fid, f) in self.files.iter().enumerate() {
            if fid > 0
                && f.parent_mod_def != u32::MAX
                && let Some(pmod_def) = self.defs.get(f.parent_mod_def as usize)
            {
                let pfid = pmod_def.file_id as usize;
                if pfid < n_files {
                    adj[pfid].push(fid as u16);
                }
            }
        }
        let mut include_caller: Vec<Option<u16>> = vec![None; n_files];
        for &(from_fid, to_fid) in &self.include_edges {
            if (from_fid as usize) < n_files && (to_fid as usize) < n_files {
                adj[from_fid as usize].push(to_fid);
                if include_caller[to_fid as usize].is_none() {
                    include_caller[to_fid as usize] = Some(from_fid);
                }
            }
        }
        let mut reachable = vec![false; n_files];
        let mut stack: Vec<u16> = Vec::with_capacity(n_files.min(32));
        reachable[0] = true;
        stack.push(0);
        while let Some(cur) = stack.pop() {
            for &next in &adj[cur as usize] {
                if !reachable[next as usize] {
                    reachable[next as usize] = true;
                    stack.push(next);
                }
            }
        }
        for (fid, f) in self.files.iter_mut().enumerate() {
            if reachable[fid] {
                f.file_flags &= !FILE_FLAG_UNATTACHED;
            } else {
                f.file_flags |= FILE_FLAG_UNATTACHED;
            }
        }

        // Propagate parent module `#[cfg(...)]` (including inner `#![cfg(...)]` crate roots,
        // enclosing inline `mod` gates, depth >= 2 submodules, and `include!()` callers)
        // transitively top-down into every `ShardFileEntry.file_flags >> 16`.
        let mut cfg_state = vec![0u8; n_files];
        let mut eff_cfg = vec![0u16; n_files];
        for fid in 0..n_files {
            let cid = compute_transitive_file_cfg(
                self,
                fid,
                &include_caller,
                &mut cfg_state,
                &mut eff_cfg,
            );
            let low = self.files[fid].file_flags & 0xFFFF;
            self.files[fid].file_flags = low | ((cid as u32) << 16);
        }

        // 5. Patch top-level `ImportEdge.src_mod` and `DefRecord.parent_def` ONLY for files
        //    that are now reachable and linked to a real `parent_mod_def`. Retain unattached
        //    entries so subsequent macro-expansion rounds that attach submodule files (e.g.
        //    `serde_core` `crate_root!()`, `tokio` `cfg_rt! { mod runtime; }`) patch them!
        let files = &self.files;
        let imports = &mut self.imports;
        self.file_root_imports.retain(|&(imp_idx, fid)| {
            if fid == 0 {
                return false;
            }
            let fi = fid as usize;
            let pmod = files[fi].parent_mod_def;
            if reachable[fi] && pmod != u32::MAX {
                if imp_idx < imports.len() {
                    imports[imp_idx].src_mod = pmod;
                }
                false
            } else {
                true
            }
        });

        let defs = &mut self.defs;
        self.file_root_defs.retain(|&(def_idx, fid)| {
            if fid == 0 {
                return false;
            }
            let fi = fid as usize;
            let pmod = files[fi].parent_mod_def;
            if reachable[fi] && pmod != u32::MAX {
                if def_idx < defs.len()
                    && defs[def_idx].parent_def == u32::MAX
                    && def_idx as u32 != pmod
                {
                    defs[def_idx].parent_def = pmod;
                }
                false
            } else {
                true
            }
        });
    }

    /// Return `true` iff any outline `mod` declaration that remained unlinked after
    /// `link_module_files()` resolves to an existing `.rs` file on disk outside `self.file_paths`
    /// (e.g. changing `#[path = "../providers/a.rs"]` to `#[path = "../providers/b.rs"]`).
    pub(crate) fn has_unlinked_existing_outline_mod(&self) -> bool {
        for decl in &self.outline_mods {
            let decl_fid = decl.decl_file_idx;
            let Some(decl_path) = self.file_paths.get(decl_fid as usize) else {
                continue;
            };
            let decl_dir = decl_path.parent().unwrap_or(Path::new(""));
            let is_root_or_mod_rs = decl_fid == 0
                || (self.files[decl_fid as usize].file_flags & FILE_FLAG_MOD_RS) != 0
                || self.path_loaded_files.contains(&decl_fid);
            let mut mod_base = decl_dir.to_path_buf();
            if !is_root_or_mod_rs && let Some(stem) = decl_path.file_stem() {
                mod_base.push(stem);
            }
            for sub in &decl.inline_mod_dirs {
                mod_base.push(sub);
            }
            let exists = if let Some(path_attr) = decl.path_attr.as_deref() {
                normalize_path(&mod_base.join(path_attr)).is_file()
                    || normalize_path(&decl_dir.join(path_attr)).is_file()
            } else {
                normalize_path(&mod_base.join(format!("{}.rs", decl.mod_name))).is_file()
                    || normalize_path(&mod_base.join(&decl.mod_name).join("mod.rs")).is_file()
            };
            if exists {
                return true;
            }
        }
        false
    }

    /// Snapshot final post-link / post-include state for every workspace file with real
    /// `#[macro_export] macro_rules!` tokens: `(fid, path, is_included, is_unattached, eff_cfg)`.
    pub(crate) fn collect_exported_macro_file_states(
        &self,
    ) -> Vec<(u16, PathBuf, bool, bool, String)> {
        let sp = self.str_pool.as_bytes();
        let mut out = Vec::with_capacity(self.exported_macro_fids.len());
        for &fid in &self.exported_macro_fids {
            let Some(f) = self.files.get(fid as usize) else {
                continue;
            };
            let Some(path) = self.file_paths.get(fid as usize) else {
                continue;
            };
            let is_included = (f.file_flags & FILE_FLAG_INCLUDED) != 0;
            let is_unattached = (f.file_flags & FILE_FLAG_UNATTACHED) != 0;
            let cfg_id = (f.file_flags >> 16) as u16;
            let eff_cfg = if cfg_id == 0 {
                String::new()
            } else {
                self.cfgs
                    .get(cfg_id as usize)
                    .map(|&off| {
                        let start = off as usize;
                        let end = sp[start..]
                            .iter()
                            .position(|&b| b == 0)
                            .map_or(sp.len(), |n| start + n);
                        std::str::from_utf8(&sp[start..end])
                            .unwrap_or("")
                            .to_owned()
                    })
                    .unwrap_or_default()
            };
            out.push((fid, path.clone(), is_included, is_unattached, eff_cfg));
        }
        out
    }
}

/// Combine two `;`-joined stacked cfg expressions in order, deduplicating identical clauses.
pub(crate) fn combine_cfg_exprs(a: &str, b: &str) -> String {
    let mut clauses: Vec<&str> = Vec::new();
    for part in rsym_cfg::split_top_level_semicolons(a)
        .into_iter()
        .chain(rsym_cfg::split_top_level_semicolons(b))
    {
        if !clauses.contains(&part) {
            clauses.push(part);
        }
    }
    clauses.join("; ")
}

fn collect_same_file_mod_cfgs(
    builder: &CrateShardBuilder,
    start_mod_def: u32,
    expected_fid: u16,
) -> Vec<u16> {
    let mut cfgs = Vec::new();
    let mut cur = start_mod_def;
    let mut steps = 0usize;
    while cur != u32::MAX && steps < 64 {
        steps += 1;
        let Some(d) = builder.defs.get(cur as usize) else {
            break;
        };
        if d.file_id != expected_fid {
            break;
        }
        let cid = builder.decode_sig_cfg(d.sig_off);
        if cid != 0 {
            cfgs.push(cid);
        }
        cur = d.parent_def;
    }
    cfgs.reverse();
    cfgs
}

fn compute_transitive_file_cfg(
    builder: &mut CrateShardBuilder,
    fid: usize,
    include_caller: &[Option<u16>],
    state: &mut [u8],
    eff_cfg: &mut [u16],
) -> u16 {
    if fid >= state.len() {
        return 0;
    }
    match state[fid] {
        2 => return eff_cfg[fid],
        1 => return builder.file_own_cfgs.get(fid).copied().unwrap_or(0),
        _ => {}
    }
    state[fid] = 1;
    let own_cfg = builder.file_own_cfgs.get(fid).copied().unwrap_or(0);
    let mut cfg = 0u16;
    if fid > 0 {
        let pmod = builder.files[fid].parent_mod_def;
        if let Some(caller_fid) = include_caller.get(fid).copied().flatten()
            && caller_fid as usize != fid
        {
            let caller_cfg = compute_transitive_file_cfg(
                builder,
                caller_fid as usize,
                include_caller,
                state,
                eff_cfg,
            );
            cfg = builder.combine_cfg_ids(cfg, caller_cfg);
            if pmod != u32::MAX {
                for mc in collect_same_file_mod_cfgs(builder, pmod, caller_fid) {
                    cfg = builder.combine_cfg_ids(cfg, mc);
                }
            }
        } else if pmod != u32::MAX
            && let Some(pmod_def) = builder.defs.get(pmod as usize)
        {
            let pfid = pmod_def.file_id;
            if (pfid as usize) < state.len() && pfid as usize != fid {
                let parent_cfg = compute_transitive_file_cfg(
                    builder,
                    pfid as usize,
                    include_caller,
                    state,
                    eff_cfg,
                );
                cfg = builder.combine_cfg_ids(cfg, parent_cfg);
                for mc in collect_same_file_mod_cfgs(builder, pmod, pfid) {
                    cfg = builder.combine_cfg_ids(cfg, mc);
                }
            }
        }
    }
    cfg = builder.combine_cfg_ids(cfg, own_cfg);
    eff_cfg[fid] = cfg;
    state[fid] = 2;
    cfg
}

/// Lexically normalize `.` and `..` components without requiring filesystem syscalls.
pub fn normalize_path(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    out.push(comp.as_os_str());
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

// ============================================================================
// Human-Readable UTF-8 Signature Formatter (Zero-Alloc Scratch Buffer)
// ============================================================================

const MAX_SIG_BYTES: usize = 4096;

fn format_sig_text(
    lexed: &LexedStr<'_>,
    tok_map: &[u32],
    start_tok: usize,
    end_tok: usize,
    out: &mut String,
) {
    out.clear();
    if start_tok >= end_tok || start_tok >= tok_map.len() {
        return;
    }
    let last_tok = (end_tok - 1).min(tok_map.len() - 1);
    let lex_start = tok_map[start_tok] as usize;
    let lex_end = tok_map[last_tok] as usize;

    for li in lex_start..=lex_end {
        let kind = lexed.kind(li);
        if kind == SyntaxKind::COMMENT {
            continue;
        }
        if kind == SyntaxKind::WHITESPACE {
            if !out.is_empty() && !out.ends_with(' ') && out.len() < MAX_SIG_BYTES {
                out.push(' ');
            }
            continue;
        }
        let text = lexed.text(li);
        if text.is_empty() {
            continue;
        }
        if out.len() + text.len() > MAX_SIG_BYTES {
            break;
        }
        out.push_str(text);
    }
    while out.ends_with(' ') {
        out.pop();
    }
}

// ============================================================================
// Single-Pass AST Event Walker
// ============================================================================

#[derive(Clone, Debug)]
struct ScopeEntry {
    def_idx: u32,
    kind: DefKind,
    vis: Visibility,
    /// For `IMPL`: self type head name. For `TRAIT`/`STRUCT`/`ENUM`/`UNION`: item name.
    /// For `MODULE`: inline module name (or `#[path = "..."]` override).
    qual_name: String,
    is_trait_impl: bool,
    pruned: bool,
}

#[derive(Debug)]
struct ItemAccum {
    kind: DefKind,
    start_tok: usize,
    name: String,
    vis: Visibility,
    flags: u16,
    cfg_expr: String,
    path_attr: Option<String>,
    derives: Vec<(String, Option<String>)>,
    custom_attrs: Vec<(Option<String>, String, Option<String>)>,
    pin_project_attr_start: Option<u32>,
    helper_attrs_src: Vec<String>,
    is_macro_export: bool,
    doc_start: u32,
    doc_end: u32,
    sig_start_tok: Option<usize>,
    sig_end_tok: Option<usize>,
    body_tok_range: Option<(usize, usize)>,
    body_byte_range: Option<(u32, u32)>,
    /// For `FN` exact non-self parameter arity tracking:
    param_count: u8,
    param_count_unknown: bool,
    /// For `IMPL` header parsing:
    generic_params: Vec<String>,
    impl_has_for: bool,
    impl_first_ty_tokens: Option<(usize, usize)>,
    impl_second_ty_tokens: Option<(usize, usize)>,
    committed_def_idx: Option<u32>,
    pruned_scope: bool,
    inner_cfg_added: bool,
}

impl ItemAccum {
    fn new(kind: DefKind, start_tok: usize) -> Self {
        Self {
            kind,
            start_tok,
            name: String::new(),
            vis: Visibility::Private,
            flags: 0,
            cfg_expr: String::new(),
            path_attr: None,
            derives: Vec::new(),
            custom_attrs: Vec::new(),
            pin_project_attr_start: None,
            helper_attrs_src: Vec::new(),
            is_macro_export: false,
            doc_start: u32::MAX,
            doc_end: 0,
            sig_start_tok: None,
            sig_end_tok: None,
            body_tok_range: None,
            body_byte_range: None,
            param_count: 0,
            param_count_unknown: false,
            generic_params: Vec::new(),
            impl_has_for: false,
            impl_first_ty_tokens: None,
            impl_second_ty_tokens: None,
            committed_def_idx: None,
            pruned_scope: false,
            inner_cfg_added: false,
        }
    }
}

struct NodeFrame {
    kind: SyntaxKind,
    start_tok: usize,
    item_idx: Option<usize>,
}

struct FileWalker<'a, 'b> {
    builder: &'a mut CrateShardBuilder,
    local_file_idx: u16,
    src: &'b str,
    lexed: &'b LexedStr<'b>,
    input: &'b Input,
    tok_map: &'b [u32],
    base_byte_offset: u32,
    tok_idx: usize,
    frames: Vec<NodeFrame>,
    items: Vec<ItemAccum>,
    scopes: Vec<ScopeEntry>,
    sig_str: String,
    file_fn_count: u16,
    file_inner_cfg: String,
    /// Tracking active `USE` item
    use_vis: Visibility,
    use_cfg: String,
    use_start_tok: usize,
    in_use_item: bool,
    /// Tracking active `EXTERN_CRATE` item
    ec_vis: Visibility,
    ec_cfg: String,
    ec_start_tok: usize,
    ec_macro_use: bool,
    ec_macro_use_all: bool,
    ec_macro_use_list: Vec<String>,
    in_extern_crate: bool,
    /// Tracking active item-level `MACRO_CALL`
    in_macro_call: bool,
    mc_cfg: String,
    mc_start_tok: usize,
    /// Overrides for macro-expanded & `include!()` extraction
    override_span: Option<(u32, u32)>,
    base_parent_mod: Option<u32>,
    inherited_cfg: String,
    is_expanded_mode: bool,
}

impl<'a, 'b> FileWalker<'a, 'b> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        builder: &'a mut CrateShardBuilder,
        local_file_idx: u16,
        src: &'b str,
        lexed: &'b LexedStr<'b>,
        input: &'b Input,
        tok_map: &'b [u32],
        base_byte_offset: u32,
        override_span: Option<(u32, u32)>,
        base_parent_mod: Option<u32>,
        inherited_cfg: String,
    ) -> Self {
        Self {
            builder,
            local_file_idx,
            src,
            lexed,
            input,
            tok_map,
            base_byte_offset,
            tok_idx: 0,
            frames: Vec::with_capacity(32),
            items: Vec::with_capacity(16),
            scopes: Vec::with_capacity(16),
            sig_str: String::with_capacity(256),
            file_fn_count: 0,
            file_inner_cfg: String::new(),
            use_vis: Visibility::Private,
            use_cfg: String::new(),
            use_start_tok: 0,
            in_use_item: false,
            ec_vis: Visibility::Private,
            ec_cfg: String::new(),
            ec_start_tok: 0,
            ec_macro_use: false,
            ec_macro_use_all: false,
            ec_macro_use_list: Vec::new(),
            in_extern_crate: false,
            in_macro_call: false,
            mc_cfg: String::new(),
            mc_start_tok: 0,
            override_span,
            base_parent_mod,
            inherited_cfg,
            is_expanded_mode: false,
        }
    }

    #[inline]
    fn tok_text(&self, idx: usize) -> &'b str {
        if idx < self.tok_map.len() {
            let s = self.lexed.text(self.tok_map[idx] as usize);
            s.strip_prefix("r#").unwrap_or(s)
        } else {
            ""
        }
    }

    #[inline]
    fn tok_raw_text(&self, idx: usize) -> &'b str {
        if idx < self.tok_map.len() {
            self.lexed.text(self.tok_map[idx] as usize)
        } else {
            ""
        }
    }

    #[inline]
    fn tok_byte_start(&self, idx: usize) -> u32 {
        if idx < self.tok_map.len() {
            self.base_byte_offset + self.lexed.text_start(self.tok_map[idx] as usize) as u32
        } else {
            self.base_byte_offset + self.src.len() as u32
        }
    }

    #[inline]
    fn tok_byte_end(&self, idx: usize) -> u32 {
        if idx < self.tok_map.len() {
            self.base_byte_offset + self.lexed.text_range(self.tok_map[idx] as usize).end as u32
        } else {
            self.base_byte_offset + self.src.len() as u32
        }
    }

    #[inline]
    fn tok_local_byte_start(&self, idx: usize) -> usize {
        if idx < self.tok_map.len() {
            self.lexed.text_start(self.tok_map[idx] as usize)
        } else {
            self.src.len()
        }
    }

    #[inline]
    fn tok_local_byte_end(&self, idx: usize) -> usize {
        if idx < self.tok_map.len() {
            self.lexed.text_range(self.tok_map[idx] as usize).end
        } else {
            self.src.len()
        }
    }

    fn walk(&mut self, output: &Output, nested_only_mode: bool) {
        let mut nested_bodies_to_recover: Vec<(usize, usize)> = Vec::new();

        for step in output.iter() {
            match step {
                Step::Enter { kind } => {
                    let start_tok = self.tok_idx;
                    let mut item_idx = None;

                    // Record first non-attribute child token as signature start for enclosing item.
                    if let Some(parent_frame) = self.frames.last()
                        && let Some(ii) = parent_frame.item_idx
                    {
                        if !matches!(kind, SyntaxKind::ATTR | SyntaxKind::DOC_COMMENT) {
                            self.items[ii].sig_start_tok.get_or_insert(start_tok);
                        }
                        if (self.items[ii].kind == DefKind::Fn && kind == SyntaxKind::BLOCK_EXPR)
                            || (matches!(
                                self.items[ii].kind,
                                DefKind::MacroRules | DefKind::MacroDef
                            ) && kind == SyntaxKind::TOKEN_TREE)
                        {
                            self.items[ii].sig_end_tok.get_or_insert(start_tok);
                        }
                    }

                    if let Some(def_kind) = syntax_to_item_kind(kind) {
                        let in_impl_assoc_list = self
                            .frames
                            .last()
                            .is_some_and(|f| f.kind == SyntaxKind::ASSOC_ITEM_LIST)
                            && self
                                .scopes
                                .last()
                                .is_some_and(|s| s.kind == DefKind::Impl && !s.pruned);
                        if !nested_only_mode
                            || matches!(
                                def_kind,
                                DefKind::Impl | DefKind::MacroRules | DefKind::MacroDef
                            )
                            || (in_impl_assoc_list
                                && matches!(
                                    def_kind,
                                    DefKind::Fn | DefKind::TypeAlias | DefKind::Const
                                ))
                        {
                            item_idx = Some(self.items.len());
                            self.items.push(ItemAccum::new(def_kind, start_tok));
                        }
                    } else if kind == SyntaxKind::USE && !nested_only_mode {
                        self.in_use_item = true;
                        self.use_vis = Visibility::Private;
                        self.use_cfg.clear();
                        self.use_start_tok = start_tok;
                    } else if kind == SyntaxKind::EXTERN_CRATE && !nested_only_mode {
                        self.in_extern_crate = true;
                        self.ec_vis = Visibility::Private;
                        self.ec_cfg.clear();
                        self.ec_start_tok = start_tok;
                        self.ec_macro_use = false;
                        self.ec_macro_use_all = false;
                        self.ec_macro_use_list.clear();
                    } else if kind == SyntaxKind::MACRO_CALL
                        && !nested_only_mode
                        && !self.in_macro_call
                        && self.frames.last().is_some_and(|f| {
                            matches!(
                                f.kind,
                                SyntaxKind::SOURCE_FILE
                                    | SyntaxKind::ITEM_LIST
                                    | SyntaxKind::ASSOC_ITEM_LIST
                            )
                        })
                    {
                        self.in_macro_call = true;
                        self.mc_cfg.clear();
                        self.mc_start_tok = start_tok;
                    } else if kind == SyntaxKind::SELF_PARAM {
                        if let Some(item) = self.items.last_mut()
                            && item.kind == DefKind::Fn
                        {
                            item.flags |= DEF_FLAG_HAS_SELF_PARAM;
                        }
                    } else if matches!(
                        kind,
                        SyntaxKind::ITEM_LIST
                            | SyntaxKind::ASSOC_ITEM_LIST
                            | SyntaxKind::RECORD_FIELD_LIST
                            | SyntaxKind::VARIANT_LIST
                    ) {
                        // Commit enclosing container (MODULE / TRAIT / IMPL / STRUCT / UNION / ENUM / VARIANT)
                        // before descending into its children so every child gets the exact `parent_def`!
                        if let Some(parent_frame) = self.frames.last()
                            && let Some(ii) = parent_frame.item_idx
                        {
                            self.commit_scope_item(ii, start_tok);
                        }
                    }

                    self.frames.push(NodeFrame {
                        kind,
                        start_tok,
                        item_idx,
                    });
                }

                Step::Token {
                    kind,
                    n_input_tokens,
                } => {
                    let cur_tok = self.tok_idx;
                    self.tok_idx += n_input_tokens as usize;

                    if let Some(top) = self.frames.last() {
                        if let Some(ii) = top.item_idx {
                            self.items[ii].sig_start_tok.get_or_insert(cur_tok);
                        }
                        match top.kind {
                            SyntaxKind::DOC_COMMENT => {
                                if kind == SyntaxKind::OUTER_DOC_COMMENT
                                    && self.frames.len() >= 2
                                    && self.frames[self.frames.len() - 2].item_idx.is_some()
                                {
                                    let bs = self.tok_byte_start(cur_tok);
                                    let be = self.tok_byte_end(cur_tok);
                                    if let Some(item) = self.items.last_mut() {
                                        if item.doc_start == u32::MAX {
                                            item.doc_start = bs;
                                        }
                                        item.doc_end = be;
                                    }
                                }
                            }
                            SyntaxKind::FN => {
                                if let Some(ii) = top.item_idx {
                                    let item = &mut self.items[ii];
                                    match kind {
                                        SyntaxKind::ASYNC_KW => item.flags |= DEF_FLAG_ASYNC,
                                        SyntaxKind::UNSAFE_KW => item.flags |= DEF_FLAG_UNSAFE,
                                        SyntaxKind::CONST_KW => item.flags |= DEF_FLAG_CONST,
                                        _ => {}
                                    }
                                }
                            }
                            SyntaxKind::IMPL => {
                                if let Some(ii) = top.item_idx {
                                    let item = &mut self.items[ii];
                                    if kind == SyntaxKind::UNSAFE_KW {
                                        item.flags |= DEF_FLAG_UNSAFE;
                                    } else if kind == SyntaxKind::FOR_KW {
                                        item.impl_has_for = true;
                                    }
                                }
                            }
                            SyntaxKind::TRAIT => {
                                if let Some(ii) = top.item_idx
                                    && kind == SyntaxKind::UNSAFE_KW
                                {
                                    self.items[ii].flags |= DEF_FLAG_UNSAFE;
                                }
                            }
                            _ => {}
                        }
                    }
                }

                Step::FloatSplit { .. } => {
                    self.tok_idx += 1;
                }

                Step::FnBodySkipped {
                    n_input_tokens,
                    has_nested_items,
                } => {
                    let body_tok_start = self.tok_idx;
                    let body_tok_end =
                        (body_tok_start + n_input_tokens as usize).min(self.tok_map.len());
                    self.tok_idx += n_input_tokens as usize;

                    if body_tok_start < body_tok_end {
                        let local_start = self.tok_local_byte_start(body_tok_start);
                        let local_end = self.tok_local_byte_end(body_tok_end - 1);
                        let b_start = self.base_byte_offset + local_start as u32;
                        let b_end = self.base_byte_offset + local_end as u32;
                        self.builder.stats.skipped_blocks += 1;
                        self.builder.stats.skipped_body_bytes +=
                            (b_end.saturating_sub(b_start)) as u64;
                        if has_nested_items {
                            self.builder.stats.nested_item_blocks += 1;
                            if !nested_only_mode {
                                nested_bodies_to_recover.push((local_start, local_end));
                            }
                        }

                        if let Some(top) = self.frames.last()
                            && let Some(ii) = top.item_idx
                        {
                            let item = &mut self.items[ii];
                            item.flags |= DEF_FLAG_HAS_BODY;
                            if has_nested_items {
                                item.flags |= DEF_FLAG_HAS_NESTED_ITEMS;
                            }
                            item.body_tok_range = Some((body_tok_start, body_tok_end));
                            item.body_byte_range = Some((b_start, b_end));
                            if item.sig_end_tok.is_none() {
                                item.sig_end_tok = Some(body_tok_start);
                            }
                        }
                    }
                }

                Step::Exit => {
                    let end_tok = self.tok_idx;
                    let Some(frame) = self.frames.pop() else {
                        continue;
                    };
                    let parent_item_idx = self.frames.last().and_then(|f| f.item_idx);

                    match frame.kind {
                        SyntaxKind::NAME => {
                            if let Some(ii) = parent_item_idx
                                && self.items[ii].name.is_empty()
                                && frame.start_tok < end_tok
                            {
                                let name = self.tok_text(frame.start_tok).to_owned();
                                self.items[ii].name = name;
                            }
                        }
                        SyntaxKind::VISIBILITY => {
                            let vis = self.parse_visibility(frame.start_tok, end_tok);
                            if let Some(ii) = parent_item_idx {
                                self.items[ii].vis = vis;
                            } else if self.in_use_item
                                && self
                                    .frames
                                    .last()
                                    .is_some_and(|f| f.kind == SyntaxKind::USE)
                            {
                                self.use_vis = vis;
                            } else if self.in_extern_crate
                                && self
                                    .frames
                                    .last()
                                    .is_some_and(|f| f.kind == SyntaxKind::EXTERN_CRATE)
                            {
                                self.ec_vis = vis;
                            }
                        }
                        SyntaxKind::ATTR => {
                            if self.frames.len() >= 3
                                && self.frames[self.frames.len() - 1].kind == SyntaxKind::PARAM
                                && self.frames[self.frames.len() - 2].kind == SyntaxKind::PARAM_LIST
                                && self.frames[self.frames.len() - 3].kind == SyntaxKind::FN
                            {
                                let is_cfg = (frame.start_tok..end_tok).any(|t| {
                                    self.input.kind_at(t) == SyntaxKind::IDENT
                                        && matches!(self.tok_text(t), "cfg" | "cfg_attr")
                                });
                                if is_cfg
                                    && let Some(item) = self.items.last_mut()
                                    && item.kind == DefKind::Fn
                                {
                                    item.param_count_unknown = true;
                                }
                            }
                            self.handle_attr(frame.start_tok, end_tok, parent_item_idx);
                            if self.builder.is_workspace
                                && !nested_only_mode
                                && !self.is_expanded_mode
                            {
                                self.index_item_level_tokens_with_extra(
                                    frame.start_tok,
                                    end_tok,
                                    CTX_ITEM_MACRO,
                                );
                            }
                        }
                        SyntaxKind::PARAM => {
                            if self.frames.len() >= 2
                                && self.frames[self.frames.len() - 1].kind == SyntaxKind::PARAM_LIST
                                && self.frames[self.frames.len() - 2].kind == SyntaxKind::FN
                            {
                                let is_variadic = (frame.start_tok..end_tok)
                                    .any(|t| self.input.kind_at(t) == SyntaxKind::DOT3);
                                if let Some(item) = self.items.last_mut()
                                    && item.kind == DefKind::Fn
                                {
                                    if is_variadic || item.param_count >= PARAM_COUNT_UNKNOWN - 1 {
                                        item.param_count_unknown = true;
                                    } else {
                                        item.param_count += 1;
                                    }
                                }
                            }
                        }
                        SyntaxKind::TYPE_PARAM => {
                            if let Some(impl_ii) = self.find_enclosing_impl_item_idx()
                                && frame.start_tok < end_tok
                            {
                                for t in frame.start_tok..end_tok {
                                    if self.input.kind_at(t) == SyntaxKind::IDENT {
                                        let gp = self.tok_text(t).to_owned();
                                        self.items[impl_ii].generic_params.push(gp);
                                        break;
                                    }
                                }
                            }
                        }
                        SyntaxKind::PATH_TYPE
                        | SyntaxKind::REF_TYPE
                        | SyntaxKind::PTR_TYPE
                        | SyntaxKind::SLICE_TYPE
                        | SyntaxKind::ARRAY_TYPE
                        | SyntaxKind::TUPLE_TYPE
                        | SyntaxKind::FN_PTR_TYPE
                        | SyntaxKind::DYN_TRAIT_TYPE
                        | SyntaxKind::NEVER_TYPE
                        | SyntaxKind::PAREN_TYPE
                        | SyntaxKind::MACRO_TYPE => {
                            if let Some(ii) = parent_item_idx
                                && self.items[ii].kind == DefKind::Impl
                            {
                                let item = &mut self.items[ii];
                                if !item.impl_has_for {
                                    if item.impl_first_ty_tokens.is_none() {
                                        item.impl_first_ty_tokens =
                                            Some((frame.start_tok, end_tok));
                                    }
                                } else if item.impl_second_ty_tokens.is_none() {
                                    item.impl_second_ty_tokens = Some((frame.start_tok, end_tok));
                                }
                            }
                        }
                        SyntaxKind::USE if self.in_use_item => {
                            self.handle_use_item(self.use_start_tok, end_tok);
                            self.in_use_item = false;
                        }
                        SyntaxKind::EXTERN_CRATE if self.in_extern_crate => {
                            self.handle_extern_crate_item(self.ec_start_tok, end_tok);
                            self.in_extern_crate = false;
                        }
                        SyntaxKind::MACRO_CALL
                            if self.in_macro_call && frame.start_tok == self.mc_start_tok =>
                        {
                            self.handle_item_macro_call(self.mc_start_tok, end_tok);
                            if self.builder.is_workspace
                                && !nested_only_mode
                                && !self.is_expanded_mode
                            {
                                self.index_item_level_tokens_with_extra(
                                    self.mc_start_tok,
                                    end_tok,
                                    CTX_ITEM_MACRO,
                                );
                            }
                            self.in_macro_call = false;
                        }
                        SyntaxKind::MACRO_CALL
                            if !self.in_macro_call
                                && self.builder.is_workspace
                                && !nested_only_mode
                                && !self.is_expanded_mode
                                && self.frames.iter().all(|f| f.kind != SyntaxKind::BLOCK_EXPR) =>
                        {
                            self.index_item_level_tokens_with_extra(
                                frame.start_tok,
                                end_tok,
                                CTX_ITEM_MACRO,
                            );
                        }
                        _ => {}
                    }

                    if let Some(ii) = frame.item_idx {
                        let item = self.items.pop().unwrap();
                        debug_assert_eq!(self.items.len(), ii);
                        self.finish_item(item, end_tok, nested_only_mode);
                    }
                }

                Step::Error { .. } => {}
            }
        }

        // Fallback recovery for rare skipped bodies flagged with `has_nested_items`
        if !nested_only_mode && !nested_bodies_to_recover.is_empty() {
            let edition = self.builder.edition;
            for (s, e) in nested_bodies_to_recover {
                if s < e
                    && e <= self.src.len()
                    && self.src.is_char_boundary(s)
                    && self.src.is_char_boundary(e)
                {
                    let body_slice = &self.src[s..e];
                    let body_lexed = LexedStr::new(edition, body_slice);
                    let (body_input, body_tok_map) = body_lexed.to_input_with_map(edition);
                    let body_output = PrefixEntryPoint::Block.parse(&body_input);
                    let mut sub_walker = FileWalker::new(
                        self.builder,
                        self.local_file_idx,
                        body_slice,
                        &body_lexed,
                        &body_input,
                        &body_tok_map,
                        self.base_byte_offset + s as u32,
                        self.override_span,
                        self.base_parent_mod,
                        self.inherited_cfg.clone(),
                    );
                    sub_walker.is_expanded_mode = self.is_expanded_mode;
                    sub_walker.walk(&body_output, true);
                }
            }
        }
    }

    fn find_enclosing_impl_item_idx(&self) -> Option<usize> {
        if self.frames.len() >= 2
            && self.frames[self.frames.len() - 1].kind == SyntaxKind::GENERIC_PARAM_LIST
        {
            let gp_frame = &self.frames[self.frames.len() - 2];
            if gp_frame.kind == SyntaxKind::IMPL {
                return gp_frame.item_idx;
            }
        }
        None
    }

    fn current_enclosing_mod(&self) -> Option<u32> {
        self.scopes
            .iter()
            .rev()
            .find(|s| s.kind == DefKind::Module && !s.pruned)
            .map(|s| s.def_idx)
            .or(self.base_parent_mod)
    }

    fn effective_cfg_expr(&self, own_cfg: &str) -> String {
        if self.inherited_cfg.is_empty() {
            own_cfg.to_owned()
        } else if own_cfg.is_empty() {
            self.inherited_cfg.clone()
        } else {
            format!("{}; {own_cfg}", self.inherited_cfg)
        }
    }

    fn handle_item_macro_call(&mut self, start_tok: usize, end_tok: usize) {
        if start_tok >= end_tok {
            return;
        }
        // Skip leading attributes inside `MACRO_CALL` to reach the macro path and `!`.
        let mut bang_tok = None;
        let mut t = start_tok;
        while t < end_tok {
            match self.input.kind_at(t) {
                SyntaxKind::POUND => {
                    // Skip `#[...]`
                    if t + 1 < end_tok && self.input.kind_at(t + 1) == SyntaxKind::L_BRACK {
                        let mut d = 0u32;
                        let mut k = t + 1;
                        while k < end_tok {
                            match self.input.kind_at(k) {
                                SyntaxKind::L_BRACK => d += 1,
                                SyntaxKind::R_BRACK => {
                                    d = d.saturating_sub(1);
                                    if d == 0 {
                                        k += 1;
                                        break;
                                    }
                                }
                                _ => {}
                            }
                            k += 1;
                        }
                        t = k;
                        continue;
                    }
                }
                SyntaxKind::BANG => {
                    bang_tok = Some(t);
                    break;
                }
                _ => {}
            }
            t += 1;
        }
        let Some(bt) = bang_tok else {
            return;
        };
        if bt + 1 >= end_tok {
            return;
        }
        // Extract macro path segments immediately before `!`.
        let mut path_segs: Vec<&str> = Vec::new();
        let mut k = bt;
        while k > start_tok {
            k -= 1;
            match self.input.kind_at(k) {
                SyntaxKind::IDENT
                | SyntaxKind::CRATE_KW
                | SyntaxKind::SELF_KW
                | SyntaxKind::SUPER_KW => {
                    path_segs.push(self.tok_text(k));
                }
                SyntaxKind::COLON => {}
                _ => break,
            }
        }
        path_segs.reverse();
        if path_segs.is_empty() {
            return;
        }
        let path = path_segs.join("::");
        let short = path_segs.last().copied().unwrap_or("");
        if matches!(
            short,
            "assert"
                | "assert_eq"
                | "assert_ne"
                | "debug_assert"
                | "compile_error"
                | "format"
                | "println"
                | "eprintln"
                | "panic"
                | "todo"
                | "unimplemented"
                | "unreachable"
                | "vec"
        ) {
            return;
        }
        let arg_start = self.tok_local_byte_start(bt + 1);
        let mut last_tok = end_tok - 1;
        if last_tok > bt + 1 && self.input.kind_at(last_tok) == SyntaxKind::SEMICOLON {
            last_tok -= 1;
        }
        let arg_end = self.tok_local_byte_end(last_tok);
        if arg_start >= arg_end || arg_end > self.src.len() || (arg_end - arg_start) > 128 * 1024 {
            return;
        }
        let args_src = self.src[arg_start..arg_end].to_owned();
        let (span_start, span_len) = if let Some((a_start, a_len)) = self.override_span {
            (a_start, a_len)
        } else {
            let ss = self.tok_byte_start(start_tok);
            let se = self.tok_byte_end(end_tok - 1);
            (ss, se.saturating_sub(ss))
        };
        let enclosing_mod_def = self.current_enclosing_mod().unwrap_or(u32::MAX);
        let enclosing_scope = self.scopes.last().and_then(|s| {
            if !s.pruned && matches!(s.kind, DefKind::Impl | DefKind::Trait) {
                Some((s.def_idx, s.kind, s.qual_name.clone(), s.is_trait_impl))
            } else {
                None
            }
        });
        let cfg_expr = self.effective_cfg_expr(&self.mc_cfg);
        if !cfg_expr.is_empty() {
            let _ = self.builder.intern_cfg(&cfg_expr);
        }

        self.builder.pending_macro_calls.push(PendingMacroCall {
            path,
            args_src,
            file_idx: self.local_file_idx,
            enclosing_mod_def,
            enclosing_scope,
            cfg_expr,
            span_start,
            span_len,
        });
    }

    fn current_inline_mod_dirs(&self) -> Vec<String> {
        self.scopes
            .iter()
            .filter(|s| s.kind == DefKind::Module && !s.qual_name.is_empty())
            .map(|s| s.qual_name.clone())
            .collect()
    }

    fn parse_visibility(&self, start_tok: usize, end_tok: usize) -> Visibility {
        if start_tok >= end_tok {
            return Visibility::Private;
        }
        if end_tok == start_tok + 1 {
            return Visibility::Pub;
        }
        for t in (start_tok + 1)..end_tok {
            match self.input.kind_at(t) {
                SyntaxKind::CRATE_KW => return Visibility::PubCrate,
                SyntaxKind::SUPER_KW => return Visibility::PubSuper,
                SyntaxKind::SELF_KW => return Visibility::PubSelf,
                SyntaxKind::IN_KW => return Visibility::PubIn,
                _ => {}
            }
        }
        Visibility::Pub
    }

    fn append_cfg(dst: &mut String, expr: &str) {
        let trimmed = expr.trim();
        if trimmed.is_empty() {
            return;
        }
        if !dst.is_empty() {
            dst.push_str("; ");
        }
        dst.push_str(trimmed);
    }

    fn handle_attr(&mut self, start_tok: usize, end_tok: usize, parent_item_idx: Option<usize>) {
        if start_tok + 2 >= end_tok {
            return;
        }
        let mut t = start_tok + 1;
        let is_inner = t < end_tok && self.input.kind_at(t) == SyntaxKind::BANG;
        if is_inner {
            t += 1;
        }
        if t < end_tok && self.input.kind_at(t) == SyntaxKind::L_BRACK {
            t += 1;
        }
        if t + 1 < end_tok
            && self.input.kind_at(t) == SyntaxKind::COLON
            && self.input.kind_at(t + 1) == SyntaxKind::COLON
        {
            t += 2;
        }
        if t >= end_tok {
            return;
        }
        let attr_name = self.tok_text(t);
        if is_inner {
            // Capture top-level `#![cfg(...)]` for the file OR inline `mod foo { #![cfg(...)] }`!
            if attr_name == "cfg"
                && let Some(expr) = self.extract_paren_attr_body(t + 1, end_tok)
            {
                if self.frames.len() == 1 && self.frames[0].kind == SyntaxKind::SOURCE_FILE {
                    Self::append_cfg(&mut self.file_inner_cfg, expr);
                } else if self.frames.len() >= 2
                    && self.frames[self.frames.len() - 1].kind == SyntaxKind::ITEM_LIST
                    && self.frames[self.frames.len() - 2].kind == SyntaxKind::MODULE
                    && let Some(mod_ii) = self.frames[self.frames.len() - 2].item_idx
                {
                    Self::append_cfg(&mut self.items[mod_ii].cfg_expr, expr);
                    self.items[mod_ii].inner_cfg_added = true;
                }
            }
            return;
        }

        match attr_name {
            "cfg" => {
                if let Some(expr) = self.extract_paren_attr_body(t + 1, end_tok) {
                    if let Some(ii) = parent_item_idx {
                        Self::append_cfg(&mut self.items[ii].cfg_expr, expr);
                    } else if self.in_use_item
                        && self
                            .frames
                            .last()
                            .is_some_and(|f| f.kind == SyntaxKind::USE)
                    {
                        Self::append_cfg(&mut self.use_cfg, expr);
                    } else if self.in_extern_crate
                        && self
                            .frames
                            .last()
                            .is_some_and(|f| f.kind == SyntaxKind::EXTERN_CRATE)
                    {
                        Self::append_cfg(&mut self.ec_cfg, expr);
                    } else if self.in_macro_call
                        && self
                            .frames
                            .last()
                            .is_some_and(|f| f.kind == SyntaxKind::MACRO_CALL)
                    {
                        Self::append_cfg(&mut self.mc_cfg, expr);
                    }
                }
            }
            "path" => {
                if let Some(ii) = parent_item_idx
                    && t + 2 < end_tok
                    && self.input.kind_at(t + 1) == SyntaxKind::EQ
                    && self.input.kind_at(t + 2) == SyntaxKind::STRING
                {
                    let raw = self.tok_raw_text(t + 2);
                    let unquoted = rsym_parser::unescape_rust_string_literal(raw.trim())
                        .unwrap_or_else(|| raw.trim().to_owned());
                    if !unquoted.is_empty() {
                        self.items[ii].path_attr = Some(unquoted);
                    }
                }
            }
            "derive" | "derive_const" => {
                if let Some(ii) = parent_item_idx {
                    self.extract_derive_list(ii, t + 1, end_tok, None);
                }
            }
            "cfg_attr" => {
                if let Some(ii) = parent_item_idx {
                    self.extract_cfg_attr_derives(ii, t + 1, end_tok, None);
                    if !self.is_expanded_mode {
                        let attr_start = self.tok_local_byte_start(start_tok);
                        let attr_end = self.tok_local_byte_end(end_tok - 1);
                        if attr_start < attr_end && attr_end <= self.src.len() {
                            self.items[ii]
                                .helper_attrs_src
                                .push(self.src[attr_start..attr_end].to_owned());
                        }
                    }
                }
            }
            "lang" => {
                if let Some(ii) = parent_item_idx {
                    self.items[ii].flags |= DEF_FLAG_LANG_ITEM;
                }
            }
            "macro_export" => {
                if let Some(ii) = parent_item_idx {
                    self.items[ii].is_macro_export = true;
                }
            }
            "macro_use" => {
                if let Some(ii) = parent_item_idx
                    && self.items[ii].kind == DefKind::Module
                {
                    self.items[ii].flags |= rsym_store::DEF_FLAG_MACRO_USE;
                } else if self.in_extern_crate {
                    self.ec_macro_use = true;
                    if t + 1 < end_tok && self.input.kind_at(t + 1) == SyntaxKind::L_PAREN {
                        let mut p = t + 2;
                        let mut depth = 1u32;
                        while p < end_tok && depth > 0 {
                            match self.input.kind_at(p) {
                                SyntaxKind::L_PAREN => depth += 1,
                                SyntaxKind::R_PAREN => depth -= 1,
                                SyntaxKind::IDENT if depth == 1 => {
                                    let raw = self.tok_text(p);
                                    let clean = raw.strip_prefix("r#").unwrap_or(raw);
                                    if !clean.is_empty()
                                        && !self.ec_macro_use_list.iter().any(|s| s == clean)
                                    {
                                        self.ec_macro_use_list.push(clean.to_owned());
                                    }
                                }
                                _ => {}
                            }
                            p += 1;
                        }
                    } else {
                        self.ec_macro_use_all = true;
                    }
                }
            }
            "doc" => {
                if let Some(ii) = parent_item_idx
                    && self.items[ii].doc_start == u32::MAX
                    && t + 2 < end_tok
                    && self.input.kind_at(t + 1) == SyntaxKind::EQ
                    && self.input.kind_at(t + 2) == SyntaxKind::STRING
                {
                    self.items[ii].doc_start = self.tok_byte_start(t + 2);
                    self.items[ii].doc_end = self.tok_byte_end(t + 2);
                }
            }
            _ => {
                if let Some(ii) = parent_item_idx {
                    // Walk full attribute path (`a::b::attr_name`) up to `(` / `=` / `]`.
                    let mut last_seg = attr_name;
                    let mut is_qualified = false;
                    let mut p = t + 1;
                    while p + 2 < end_tok
                        && self.input.kind_at(p) == SyntaxKind::COLON
                        && self.input.kind_at(p + 1) == SyntaxKind::COLON
                        && self.input.kind_at(p + 2) == SyntaxKind::IDENT
                    {
                        last_seg = self.tok_text(p + 2);
                        is_qualified = true;
                        p += 3;
                    }
                    // Handle qualified builtin derives such as `#[core::prelude::v1::derive(Clone, Debug)]`.
                    if is_qualified
                        && matches!(last_seg, "derive" | "derive_const")
                        && matches!(attr_name, "core" | "std")
                    {
                        self.extract_derive_list(ii, p, end_tok, None);
                        return;
                    }
                    // Capture potential custom attribute proc-macros (`#[tokio::main]`, `#[tokio::test]`,
                    // `#[async_trait]`, `#[my_attr(...)]`) AND preserve helper attributes (`#[my_tag(...)]`,
                    // `#[serde(...)]`, `#[error(...)]`) for custom `#[derive(...)]` proc-macros!
                    if !self.is_expanded_mode {
                        let attr_start = self.tok_local_byte_start(start_tok);
                        let attr_end = self.tok_local_byte_end(end_tok - 1);
                        if attr_start < attr_end && attr_end <= self.src.len() {
                            self.items[ii]
                                .helper_attrs_src
                                .push(self.src[attr_start..attr_end].to_owned());
                        }

                        let is_tool_or_builtin = if is_qualified {
                            matches!(
                                attr_name,
                                "clippy" | "rustfmt" | "diagnostic" | "core" | "std"
                            )
                        } else {
                            is_builtin_rustc_attr(attr_name)
                        };
                        if !is_tool_or_builtin {
                            let attr_args =
                                self.extract_paren_attr_body(p, end_tok).map(str::to_owned);
                            let qualifier = is_qualified.then(|| attr_name.to_owned());
                            if last_seg == "pin_project"
                                && qualifier.as_deref().is_none_or(|qc| qc == "pin_project")
                            {
                                self.items[ii].pin_project_attr_start =
                                    Some(self.tok_byte_start(start_tok));
                            }
                            self.items[ii].custom_attrs.push((
                                qualifier,
                                last_seg.to_owned(),
                                attr_args,
                            ));
                        }
                    }
                }
            }
        }
    }

    fn extract_derive_list(
        &mut self,
        ii: usize,
        open_tok: usize,
        limit_tok: usize,
        extra_cfg: Option<&str>,
    ) {
        if open_tok >= limit_tok || self.input.kind_at(open_tok) != SyntaxKind::L_PAREN {
            return;
        }
        let mut depth = 1u32;
        let mut cur_last_ident: Option<&str> = None;
        for k in (open_tok + 1)..limit_tok {
            match self.input.kind_at(k) {
                SyntaxKind::L_PAREN => depth += 1,
                SyntaxKind::R_PAREN => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        if let Some(tr) = cur_last_ident.take() {
                            self.push_derive(ii, tr, extra_cfg);
                        }
                        break;
                    }
                }
                SyntaxKind::IDENT if depth == 1 => {
                    cur_last_ident = Some(self.tok_text(k));
                }
                SyntaxKind::COMMA if depth == 1 => {
                    if let Some(tr) = cur_last_ident.take() {
                        self.push_derive(ii, tr, extra_cfg);
                    }
                }
                _ => {}
            }
        }
    }

    fn push_derive(&mut self, ii: usize, trait_name: &str, extra_cfg: Option<&str>) {
        if trait_name.is_empty() {
            return;
        }
        let extra = extra_cfg
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        if !self.items[ii]
            .derives
            .iter()
            .any(|(d, c)| d == trait_name && *c == extra)
        {
            self.items[ii].derives.push((trait_name.to_owned(), extra));
        }
    }

    fn extract_cfg_attr_derives(
        &mut self,
        ii: usize,
        open_tok: usize,
        limit_tok: usize,
        parent_cfg: Option<&str>,
    ) {
        if open_tok >= limit_tok || self.input.kind_at(open_tok) != SyntaxKind::L_PAREN {
            return;
        }
        let mut depth = 1u32;
        let mut first_comma = None;
        let mut close_paren = None;
        for k in (open_tok + 1)..limit_tok {
            match self.input.kind_at(k) {
                SyntaxKind::L_PAREN => depth += 1,
                SyntaxKind::R_PAREN => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        close_paren = Some(k);
                        break;
                    }
                }
                SyntaxKind::COMMA if depth == 1 && first_comma.is_none() => {
                    first_comma = Some(k);
                }
                _ => {}
            }
        }
        let (Some(comma_tok), Some(close_tok)) = (first_comma, close_paren) else {
            return;
        };
        let cond_start = self.tok_local_byte_end(open_tok);
        let cond_end = self.tok_local_byte_start(comma_tok);
        let mut combined_cfg = parent_cfg.unwrap_or("").to_owned();
        if cond_start < cond_end && cond_end <= self.src.len() {
            Self::append_cfg(&mut combined_cfg, &self.src[cond_start..cond_end]);
        }

        // Parse each comma-separated nested attribute inside `cfg_attr(cond, attr1, attr2, ...)`.
        let mut k = comma_tok + 1;
        while k < close_tok {
            if self.input.kind_at(k) == SyntaxKind::COMMA {
                k += 1;
                continue;
            }
            // Skip optional leading `::`.
            let mut p = k;
            if p + 1 < close_tok
                && self.input.kind_at(p) == SyntaxKind::COLON
                && self.input.kind_at(p + 1) == SyntaxKind::COLON
            {
                p += 2;
            }
            let mut last_seg: Option<&str> = None;
            if p < close_tok && self.input.kind_at(p) == SyntaxKind::IDENT {
                last_seg = Some(self.tok_text(p));
                p += 1;
                while p + 2 < close_tok
                    && self.input.kind_at(p) == SyntaxKind::COLON
                    && self.input.kind_at(p + 1) == SyntaxKind::COLON
                    && self.input.kind_at(p + 2) == SyntaxKind::IDENT
                {
                    last_seg = Some(self.tok_text(p + 2));
                    p += 3;
                }
            }
            if let Some(seg) = last_seg {
                if seg == "macro_export" {
                    if rsym_cfg::eval_cfg_str_const(&combined_cfg) == Some(true) {
                        self.items[ii].is_macro_export = true;
                    }
                } else if seg == "macro_use" && self.items[ii].kind == DefKind::Module {
                    if rsym_cfg::eval_cfg_str_const(&combined_cfg) == Some(true) {
                        self.items[ii].flags |= rsym_store::DEF_FLAG_MACRO_USE;
                    }
                } else if p < close_tok && self.input.kind_at(p) == SyntaxKind::L_PAREN {
                    if matches!(seg, "derive" | "derive_const") {
                        self.extract_derive_list(ii, p, close_tok, Some(&combined_cfg));
                    } else if seg == "cfg_attr" {
                        self.extract_cfg_attr_derives(ii, p, close_tok, Some(&combined_cfg));
                    } else if seg == "cfg"
                        && let Some(q_expr) = self.extract_paren_attr_body(p, close_tok)
                    {
                        let q_trim = q_expr.trim();
                        if !q_trim.is_empty() {
                            let cond_parts = combined_cfg.trim();
                            let combined_not_p_or_q = if cond_parts.is_empty() {
                                q_trim.to_owned()
                            } else {
                                let p_expr = if cond_parts.contains(';') {
                                    format!("all({})", cond_parts.replace(';', ", "))
                                } else {
                                    cond_parts.to_owned()
                                };
                                format!("any(not({p_expr}), {q_trim})")
                            };
                            Self::append_cfg(&mut self.items[ii].cfg_expr, &combined_not_p_or_q);
                        }
                    }
                }
            }
            // Advance past this attribute to the next depth-0 comma.
            let mut nested = 0u32;
            while k < close_tok {
                match self.input.kind_at(k) {
                    SyntaxKind::L_PAREN | SyntaxKind::L_BRACK | SyntaxKind::L_CURLY => {
                        nested += 1;
                    }
                    SyntaxKind::R_PAREN | SyntaxKind::R_BRACK | SyntaxKind::R_CURLY => {
                        nested = nested.saturating_sub(1);
                    }
                    SyntaxKind::COMMA if nested == 0 => {
                        k += 1;
                        break;
                    }
                    _ => {}
                }
                k += 1;
            }
        }
    }

    fn emit_derived_impls(
        &mut self,
        def_idx: u32,
        item_name: &str,
        base_cfg_expr: &str,
        base_cfg_id: u16,
        derives: &[(String, Option<String>)],
    ) {
        if derives.is_empty() || item_name.is_empty() {
            return;
        }
        let self_ty_fp = hash64_str(item_name);
        for (tr, extra_cfg) in derives {
            let derive_cfg_id = if let Some(ec) = extra_cfg {
                let mut combined = base_cfg_expr.to_owned();
                Self::append_cfg(&mut combined, ec);
                self.builder.intern_cfg(&combined)
            } else {
                base_cfg_id
            };
            self.builder.impls.push(ImplRecord {
                trait_key: hash64_str(tr),
                self_ty_fp,
                impl_def_id: ImplRecord::pack_impl_def_id(0, def_idx, derive_cfg_id),
            });
            self.builder.stats.impls_extracted += 1;
            self.builder.stats.derived_impls_synthesized += 1;
            // L1 cold-start extra traits (e.g. `#[derive(Error)]` also implements `Display`).
            for &extra in rsym_mbe::cold_start_derive_traits(tr) {
                if extra != tr {
                    self.builder.impls.push(ImplRecord {
                        trait_key: hash64_str(extra),
                        self_ty_fp,
                        impl_def_id: ImplRecord::pack_impl_def_id(0, def_idx, derive_cfg_id),
                    });
                    self.builder.stats.impls_extracted += 1;
                    self.builder.stats.derived_impls_synthesized += 1;
                }
            }
        }
    }

    fn extract_paren_attr_body(&self, open_tok: usize, end_tok: usize) -> Option<&'b str> {
        if open_tok >= end_tok || self.input.kind_at(open_tok) != SyntaxKind::L_PAREN {
            return None;
        }
        let mut depth = 0u32;
        let mut close_tok = None;
        for k in open_tok..end_tok {
            match self.input.kind_at(k) {
                SyntaxKind::L_PAREN => depth += 1,
                SyntaxKind::R_PAREN => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        close_tok = Some(k);
                        break;
                    }
                }
                _ => {}
            }
        }
        let close = close_tok?;
        let inner_start = self.tok_local_byte_end(open_tok);
        let inner_end = self.tok_local_byte_start(close);
        if inner_start <= inner_end && inner_end <= self.src.len() {
            Some(self.src[inner_start..inner_end].trim())
        } else {
            None
        }
    }

    /// Commit a container item (`MODULE`, `TRAIT`, `IMPL`, `STRUCT`, `UNION`, `ENUM`, `VARIANT`)
    /// before descending into its children so every child gets the exact `parent_def`.
    fn commit_scope_item(&mut self, item_idx: usize, body_open_tok: usize) {
        if self.items[item_idx].committed_def_idx.is_some() || self.items[item_idx].pruned_scope {
            return;
        }
        let kind = self.items[item_idx].kind;
        if !matches!(
            kind,
            DefKind::Module
                | DefKind::Trait
                | DefKind::Impl
                | DefKind::Struct
                | DefKind::Union
                | DefKind::Enum
                | DefKind::Variant
        ) {
            return;
        }

        let enclosing_scope = self.scopes.last().cloned();
        let parent_pruned = enclosing_scope.as_ref().is_some_and(|s| s.pruned);
        let parent_def = enclosing_scope
            .as_ref()
            .map(|s| s.def_idx)
            .or(self.base_parent_mod)
            .unwrap_or(u32::MAX);
        let effective_vis = match (kind, enclosing_scope.as_ref()) {
            (DefKind::Variant, Some(sc)) if sc.kind == DefKind::Enum => sc.vis,
            _ => self.items[item_idx].vis,
        };

        // External-crate pruning for non-Module, non-Impl containers (e.g. private struct/enum/trait).
        if !self.builder.is_workspace && !matches!(kind, DefKind::Module | DefKind::Impl) {
            let is_lang = (self.items[item_idx].flags & DEF_FLAG_LANG_ITEM) != 0;
            let keep = !parent_pruned && (effective_vis.is_pub_any() || is_lang);
            if !keep {
                self.builder.stats.defs_pruned += 1;
                self.items[item_idx].pruned_scope = true;
                self.scopes.push(ScopeEntry {
                    def_idx: u32::MAX,
                    kind,
                    vis: effective_vis,
                    qual_name: String::new(),
                    is_trait_impl: false,
                    pruned: true,
                });
                return;
            }
        }

        let cfg_expr = self.effective_cfg_expr(&self.items[item_idx].cfg_expr);
        let cfg_id = self.builder.intern_cfg(&cfg_expr);
        let sig_start = self.items[item_idx]
            .sig_start_tok
            .unwrap_or(self.items[item_idx].start_tok);
        let span_start = self
            .override_span
            .map_or_else(|| self.tok_byte_start(sig_start), |(s, _)| s);
        let doc_ptr = if self.override_span.is_some() {
            0
        } else {
            pack_doc_ptr(
                self.items[item_idx].doc_start,
                self.items[item_idx].doc_end,
                &mut self.builder.stats,
            )
        };

        format_sig_text(
            self.lexed,
            self.tok_map,
            sig_start,
            body_open_tok,
            &mut self.sig_str,
        );
        if kind == DefKind::Variant && !self.sig_str.is_empty() {
            self.sig_str.push_str(" { ... }");
        }
        let sig_off = self
            .builder
            .intern_sig(cfg_id, PARAM_COUNT_UNKNOWN, &self.sig_str);

        let mut qual_name = String::new();
        let mut item_name = self.items[item_idx].name.clone();

        if kind == DefKind::Impl {
            let (t_name, s_name, is_blanket) = self.extract_impl_header(&self.items[item_idx]);
            let is_trait_impl = !t_name.is_empty();
            let trait_name = t_name;
            qual_name = s_name;
            if item_name.is_empty() {
                item_name = if is_trait_impl {
                    if qual_name.is_empty() {
                        format!("{trait_name} for _")
                    } else {
                        format!("{trait_name} for {qual_name}")
                    }
                } else {
                    qual_name.clone()
                };
            }

            // Avoid duplicating an already-extracted `impl` block when an attribute proc-macro
            // (e.g. `#[async_trait]`) re-emits it verbatim at the same expansion site.
            // Preserve distinct `#[cfg(...)]` variants emitted by a single macro call
            // (e.g. `cfg_if!`, `cfg_select!`, or `core::sync::atomic::atomic_int_ptr_sized!`).
            if self.is_expanded_mode && !item_name.is_empty() {
                let dup = self.builder.defs.iter().position(|existing| {
                    existing.file_id == self.local_file_idx
                        && existing.parent_def == parent_def
                        && existing.span_start == span_start
                        && rsym_store::unpack_kind(existing.kind_flags) == DefKind::Impl
                        && self.builder.decode_sig_cfg(existing.sig_off) == cfg_id
                        && rsym_store::read_pool_str(
                            self.builder.str_pool.as_bytes(),
                            existing.name_off,
                        ) == item_name
                });
                if let Some(existing_idx) = dup {
                    self.items[item_idx].committed_def_idx = Some(existing_idx as u32);
                    self.scopes.push(ScopeEntry {
                        def_idx: existing_idx as u32,
                        kind,
                        vis: Visibility::Pub,
                        qual_name,
                        is_trait_impl,
                        pruned: false,
                    });
                    return;
                }
            }

            let def_idx = self.builder.defs.len() as u32;
            let name_off = self.builder.str_pool.intern(&item_name);
            let kind_flags =
                pack_kind_flags(DefKind::Impl, Visibility::Pub, self.items[item_idx].flags);
            self.builder.defs.push(DefRecord {
                name_off,
                parent_def,
                file_id: self.local_file_idx,
                kind_flags,
                span_start,
                span_len: 0, // patched on exit
                sig_off,
                doc_ptr,
            });
            if parent_def == u32::MAX && self.local_file_idx > 0 {
                self.builder
                    .file_root_defs
                    .push((def_idx as usize, self.local_file_idx));
            }
            self.builder.stats.defs_extracted += 1;

            let trait_key = if is_trait_impl {
                hash64_str(&trait_name)
            } else {
                0
            };
            let self_ty_fp = if is_blanket || qual_name.is_empty() {
                0
            } else {
                hash64_str(&qual_name)
            };
            // Store `crate_idx = 0` inside CAS shards (re-stamped with world's `crate_idx` in world.rs).
            self.builder.impls.push(ImplRecord {
                trait_key,
                self_ty_fp,
                impl_def_id: ImplRecord::pack_impl_def_id(0, def_idx, cfg_id),
            });
            self.builder.stats.impls_extracted += 1;

            if self.builder.is_workspace {
                self.index_item_level_tokens(sig_start, body_open_tok);
            }

            self.items[item_idx].committed_def_idx = Some(def_idx);
            self.scopes.push(ScopeEntry {
                def_idx,
                kind,
                vis: Visibility::Pub,
                qual_name,
                is_trait_impl,
                pruned: false,
            });
            return;
        }

        // Avoid duplicating the annotated container itself when an attribute proc-macro re-emits it verbatim,
        // while keeping distinct `#[cfg(...)]` branches generated at the same macro call site.
        if self.is_expanded_mode && !item_name.is_empty() {
            let dup = self.builder.defs.iter().position(|existing| {
                existing.file_id == self.local_file_idx
                    && existing.parent_def == parent_def
                    && existing.span_start == span_start
                    && rsym_store::unpack_kind(existing.kind_flags) == kind
                    && self.builder.decode_sig_cfg(existing.sig_off) == cfg_id
                    && rsym_store::read_pool_str(
                        self.builder.str_pool.as_bytes(),
                        existing.name_off,
                    ) == item_name
            });
            if let Some(existing_idx) = dup {
                self.items[item_idx].committed_def_idx = Some(existing_idx as u32);
                self.scopes.push(ScopeEntry {
                    def_idx: existing_idx as u32,
                    kind,
                    vis: effective_vis,
                    qual_name: item_name,
                    is_trait_impl: false,
                    pruned: false,
                });
                return;
            }
        }

        // MODULE, TRAIT, STRUCT, UNION, ENUM, or struct-VARIANT
        let name_off = self.builder.str_pool.intern(&item_name);
        let kind_flags = pack_kind_flags(kind, effective_vis, self.items[item_idx].flags);
        let def_idx = self.builder.defs.len() as u32;
        self.builder.defs.push(DefRecord {
            name_off,
            parent_def,
            file_id: self.local_file_idx,
            kind_flags,
            span_start,
            span_len: 0, // patched on exit
            sig_off,
            doc_ptr,
        });
        if parent_def == u32::MAX && self.local_file_idx > 0 {
            self.builder
                .file_root_defs
                .push((def_idx as usize, self.local_file_idx));
        }
        self.builder.stats.defs_extracted += 1;

        match kind {
            DefKind::Module => {
                qual_name = self.items[item_idx]
                    .path_attr
                    .clone()
                    .unwrap_or_else(|| item_name.clone());
            }
            DefKind::Trait => {
                qual_name = item_name.clone();
                if self.builder.is_workspace {
                    self.index_item_level_tokens(sig_start, body_open_tok);
                }
            }
            DefKind::Struct | DefKind::Union | DefKind::Enum => {
                qual_name = item_name.clone();
                // Synthesize `#[derive(...)]` impls for record structs/unions/enums here.
                if !self.items[item_idx].derives.is_empty() && !item_name.is_empty() {
                    let derives = self.items[item_idx].derives.clone();
                    self.emit_derived_impls(def_idx, &item_name, &cfg_expr, cfg_id, &derives);
                }
            }
            DefKind::Variant => {
                qual_name = item_name.clone();
            }
            _ => {}
        }

        self.items[item_idx].committed_def_idx = Some(def_idx);
        self.scopes.push(ScopeEntry {
            def_idx,
            kind,
            vis: effective_vis,
            qual_name,
            is_trait_impl: false,
            pruned: false,
        });
    }

    fn finish_item(&mut self, item: ItemAccum, end_tok: usize, nested_only_mode: bool) {
        let sig_start = item.sig_start_tok.unwrap_or(item.start_tok);
        let raw_span_start = self.tok_byte_start(sig_start);
        let raw_span_end = if end_tok > sig_start {
            self.tok_byte_end(end_tok - 1)
        } else {
            raw_span_start
        };
        let (span_start, total_span_len) = self
            .override_span
            .unwrap_or((raw_span_start, raw_span_end.saturating_sub(raw_span_start)));

        // Record non-builtin derives / custom attributes for L2 proc-macro expansion (if dylibs exist).
        if !nested_only_mode
            && !self.is_expanded_mode
            && (!item.custom_attrs.is_empty()
                || item
                    .derives
                    .iter()
                    .any(|(d, extra_cfg)| extra_cfg.is_none() && !is_builtin_compiler_derive(d)))
            && end_tok > sig_start
        {
            let local_s = self.tok_local_byte_start(sig_start);
            let local_e = self.tok_local_byte_end(end_tok - 1);
            if local_s < local_e && local_e <= self.src.len() {
                let non_builtin_derives: Vec<String> = item
                    .derives
                    .iter()
                    .filter(|(d, extra_cfg)| extra_cfg.is_none() && !is_builtin_compiler_derive(d))
                    .map(|(d, _)| d.clone())
                    .collect();
                if !non_builtin_derives.is_empty() || !item.custom_attrs.is_empty() {
                    let enclosing_mod_def = self.current_enclosing_mod().unwrap_or(u32::MAX);
                    let cfg_expr = self.effective_cfg_expr(&item.cfg_expr);
                    let bare_item = &self.src[local_s..local_e];
                    let pin_project_attr_span = item.pin_project_attr_start.map(|attr_s| {
                        self.override_span
                            .unwrap_or((attr_s, raw_span_end.saturating_sub(attr_s)))
                    });
                    let derive_item_src = if item.helper_attrs_src.is_empty() {
                        bare_item.to_owned()
                    } else {
                        let mut full = String::with_capacity(bare_item.len() + 64);
                        for ha in &item.helper_attrs_src {
                            full.push_str(ha);
                            full.push('\n');
                        }
                        full.push_str(bare_item);
                        full
                    };
                    self.builder.pending_proc_macros.push(PendingProcMacro {
                        file_idx: self.local_file_idx,
                        enclosing_mod_def,
                        cfg_expr,
                        span_start,
                        span_len: total_span_len,
                        item_src: bare_item.to_owned(),
                        derive_item_src,
                        derives: non_builtin_derives,
                        custom_attrs: item.custom_attrs.clone(),
                        pin_project_attr_span,
                    });
                }
            }
        }

        if item.pruned_scope {
            if self
                .scopes
                .last()
                .is_some_and(|s| s.pruned && s.kind == item.kind)
            {
                self.scopes.pop();
            }
            return;
        }

        // If already committed as a scope item, patch `span_len`, inner `#![cfg(...)]` if present,
        // scan workspace ADT tokens, and pop scope.
        if let Some(def_idx) = item.committed_def_idx {
            if item.inner_cfg_added {
                let cfg_expr = self.effective_cfg_expr(&item.cfg_expr);
                let new_cfg_id = self.builder.intern_cfg(&cfg_expr);
                if let Some(old_sig_off) =
                    self.builder.defs.get(def_idx as usize).map(|r| r.sig_off)
                {
                    let (_, old_param_count, old_sig_text) = self.builder.decode_sig(old_sig_off);
                    let new_sig_off =
                        self.builder
                            .intern_sig(new_cfg_id, old_param_count, &old_sig_text);
                    if let Some(rec) = self.builder.defs.get_mut(def_idx as usize) {
                        rec.sig_off = new_sig_off;
                    }
                }
            }
            if let Some(rec) = self.builder.defs.get_mut(def_idx as usize) {
                rec.span_len = total_span_len;
            }
            if nested_only_mode && item.kind == DefKind::Impl {
                self.builder.stats.nested_impls_recovered += 1;
            }
            if self.scopes.last().is_some_and(|s| s.def_idx == def_idx) {
                self.scopes.pop();
            }

            if self.builder.is_workspace
                && !nested_only_mode
                && !self.is_expanded_mode
                && matches!(item.kind, DefKind::Struct | DefKind::Union | DefKind::Enum)
            {
                self.index_item_level_tokens(sig_start, end_tok);
            }
            return;
        }

        let enclosing_scope = self.scopes.last().cloned();
        if enclosing_scope.as_ref().is_some_and(|s| s.pruned) {
            self.builder.stats.defs_pruned += 1;
            return;
        }

        let parent_def = enclosing_scope
            .as_ref()
            .map(|s| s.def_idx)
            .or(self.base_parent_mod)
            .unwrap_or(u32::MAX);
        let in_trait_or_trait_impl = enclosing_scope
            .as_ref()
            .is_some_and(|s| s.kind == DefKind::Trait || s.is_trait_impl);

        // Items inside `trait`, trait `impl`s (where Rust forbids explicit `pub`), variants inside
        // `enum`, and fields inside `variant` inherit public/parent visibility!
        // `#[macro_export] macro_rules!` uses `Visibility::Pub` (since `macro_rules!` has no Rust
        // visibility modifier), keeping `size_of::<DefRecord>() == 32` unchanged.
        let effective_vis = match (item.kind, enclosing_scope.as_ref()) {
            (DefKind::MacroRules, _) if item.is_macro_export => Visibility::Pub,
            (_, Some(sc)) if sc.kind == DefKind::Trait => sc.vis,
            (_, Some(sc)) if sc.is_trait_impl => Visibility::Pub,
            (DefKind::Variant, Some(sc)) if sc.kind == DefKind::Enum => sc.vis,
            (DefKind::Field, Some(sc)) if sc.kind == DefKind::Variant => sc.vis,
            _ => item.vis,
        };

        // External crate pruning rule:
        // Keep ALL `mod`, `use`, `impl`, `macro_rules!`, `macro`, `#[lang]`, trait/trait-impl items,
        // and any `pub` items (including inside private `mod`s); prune private non-exportable items.
        if !self.builder.is_workspace {
            let is_lang = (item.flags & DEF_FLAG_LANG_ITEM) != 0;
            let keep = match item.kind {
                DefKind::Module | DefKind::Impl | DefKind::MacroRules | DefKind::MacroDef => true,
                DefKind::Fn
                | DefKind::Const
                | DefKind::Static
                | DefKind::Struct
                | DefKind::Enum
                | DefKind::Union
                | DefKind::Trait
                | DefKind::TypeAlias => {
                    effective_vis.is_pub_any() || in_trait_or_trait_impl || is_lang
                }
                DefKind::Variant | DefKind::Field => effective_vis.is_pub_any(),
            };
            if !keep {
                self.builder.stats.defs_pruned += 1;
                return;
            }
        }

        let mut flags = item.flags;
        if in_trait_or_trait_impl {
            flags |= DEF_FLAG_TRAIT_IMPL_ITEM;
        }
        if item.kind == DefKind::Module {
            // Reached `finish_item` without `ITEM_LIST` -> out-of-line `mod foo;`!
            flags |= DEF_FLAG_OUTLINE_MOD;
        }

        let combined_cfg = self.effective_cfg_expr(&item.cfg_expr);
        let cfg_id = self.builder.intern_cfg(&combined_cfg);

        let sig_off = if item.kind == DefKind::Module {
            // For out-of-line `mod foo;`, store `#[path = "..."]` literal if present, else "".
            let path_sig = item.path_attr.as_deref().unwrap_or("");
            self.builder
                .intern_sig(cfg_id, PARAM_COUNT_UNKNOWN, path_sig)
        } else {
            let mut sig_end = item.sig_end_tok.unwrap_or(end_tok).min(end_tok);
            if sig_end > sig_start
                && sig_end <= self.tok_map.len()
                && self.input.kind_at(sig_end - 1) == SyntaxKind::SEMICOLON
            {
                sig_end -= 1;
            }
            if matches!(item.kind, DefKind::Const | DefKind::Static)
                && let Some(eq_tok) = self.find_token_in_range(sig_start, sig_end, SyntaxKind::EQ)
            {
                let rhs_bytes = if sig_end > eq_tok + 1 {
                    self.tok_local_byte_end(sig_end - 1)
                        .saturating_sub(self.tok_local_byte_start(eq_tok + 1))
                } else {
                    0
                };
                if item.body_tok_range.is_some() || rhs_bytes > 64 {
                    sig_end = eq_tok;
                }
            }
            format_sig_text(
                self.lexed,
                self.tok_map,
                sig_start,
                sig_end,
                &mut self.sig_str,
            );
            let param_count = if item.kind == DefKind::Fn && !item.param_count_unknown {
                item.param_count
            } else {
                PARAM_COUNT_UNKNOWN
            };
            self.builder.intern_sig(cfg_id, param_count, &self.sig_str)
        };

        let doc_ptr = if self.override_span.is_some() {
            0
        } else {
            pack_doc_ptr(item.doc_start, item.doc_end, &mut self.builder.stats)
        };
        let name_off = self.builder.str_pool.intern(&item.name);
        let kind_flags = pack_kind_flags(item.kind, effective_vis, flags);

        // Avoid duplicating the annotated item itself when an attribute proc-macro re-emits it verbatim,
        // while keeping distinct `#[cfg(...)]` branches generated at the same macro call site.
        if self.is_expanded_mode && !item.name.is_empty() {
            let dup = self.builder.defs.iter().any(|existing| {
                existing.file_id == self.local_file_idx
                    && existing.parent_def == parent_def
                    && existing.span_start == span_start
                    && rsym_store::unpack_kind(existing.kind_flags) == item.kind
                    && self.builder.decode_sig_cfg(existing.sig_off) == cfg_id
                    && rsym_store::read_pool_str(
                        self.builder.str_pool.as_bytes(),
                        existing.name_off,
                    ) == item.name
            });
            if dup {
                return;
            }
        }

        let def_idx = self.builder.defs.len() as u32;
        self.builder.defs.push(DefRecord {
            name_off,
            parent_def,
            file_id: self.local_file_idx,
            kind_flags,
            span_start,
            span_len: total_span_len,
            sig_off,
            doc_ptr,
        });
        if parent_def == u32::MAX && self.local_file_idx > 0 {
            self.builder
                .file_root_defs
                .push((def_idx as usize, self.local_file_idx));
        }
        self.builder.stats.defs_extracted += 1;

        if item.kind == DefKind::Module && !nested_only_mode && !item.name.is_empty() {
            let inline_mod_dirs = self.current_inline_mod_dirs();
            self.builder.outline_mods.push(OutlineModDecl {
                mod_def_idx: def_idx,
                decl_file_idx: self.local_file_idx,
                mod_name: item.name.clone(),
                inline_mod_dirs,
                path_attr: item.path_attr.clone(),
                cfg_id,
            });
        }

        if nested_only_mode && matches!(item.kind, DefKind::MacroRules | DefKind::MacroDef) {
            self.builder.stats.nested_macros_recovered += 1;
        }

        // Synthesize `#[derive(...)]` impls for unit / tuple structs (record ADTs were handled in commit_scope_item).
        if matches!(item.kind, DefKind::Struct | DefKind::Enum | DefKind::Union)
            && !item.derives.is_empty()
            && !item.name.is_empty()
        {
            self.emit_derived_impls(def_idx, &item.name, &combined_cfg, cfg_id, &item.derives);
        }

        // Capture BOTH source-level AND macro-expanded `macro_rules!` definitions (e.g.
        // `cfg_proto! { macro_rules! cfg_client { ... } }` in `hyper`) so subsequent expansion
        // rounds can expand invocations of macro-generated `macro_rules!`!
        if item.kind == DefKind::MacroRules
            && !nested_only_mode
            && !item.name.is_empty()
            && end_tok > sig_start
            && self.builder.captured_macro_defs.len() < 4096
        {
            let ls = self.tok_local_byte_start(sig_start);
            let le = self.tok_local_byte_end(end_tok - 1);
            if ls < le && le <= self.src.len() {
                self.builder.captured_macro_defs.push(CapturedMacroDef {
                    name: item.name.clone(),
                    full_src: self.src[ls..le].to_owned(),
                    is_exported: item.is_macro_export,
                    file_idx: self.local_file_idx,
                });
            }
        }

        // Workspace-only: function-level identifier inverted index (original source).
        if self.builder.is_workspace && !nested_only_mode && !self.is_expanded_mode {
            let sig_end = item.sig_end_tok.unwrap_or(end_tok).min(end_tok);

            if item.kind == DefKind::Fn {
                // Always index signature tokens (`sig_start..sig_end`) at item level (`u16::MAX`),
                // because Stage 2 only `pread`s `body_start..body_end` for `fn_idx` postings!
                self.index_item_level_tokens(sig_start, sig_end);
                if let Some((bs, be)) = item.body_byte_range {
                    let fn_idx = self.file_fn_count;
                    if self.file_fn_count < u16::MAX - 1 {
                        self.file_fn_count += 1;
                    }
                    if let Some(ws) = self.builder.ws_index.as_mut() {
                        ws.fn_spans.push(WsFnSpan {
                            body_start: bs,
                            body_len: be.saturating_sub(bs),
                        });
                    }
                    self.builder.scratch_fn_idents.clear();
                    if let Some((bt_s, bt_e)) = item.body_tok_range {
                        self.scan_tokens_into_scratch(bt_s, bt_e);
                    }
                    self.flush_scratch_to_ws(fn_idx);
                }
            } else if !matches!(item.kind, DefKind::Field | DefKind::Variant) {
                // Fields & variants are already scanned as part of their enclosing Struct/Enum span.
                self.index_item_level_tokens(sig_start, end_tok);
            }
        }
    }

    fn extract_impl_header(&self, item: &ItemAccum) -> (String, String, bool) {
        if item.impl_has_for {
            let trait_name = item
                .impl_first_ty_tokens
                .map(|(s, e)| self.extract_path_last_ident(s, e))
                .unwrap_or_default();
            let (self_name, is_blanket) = item
                .impl_second_ty_tokens
                .map(|(s, e)| self.extract_simplified_self_ty(s, e, &item.generic_params))
                .unwrap_or_else(|| (String::new(), true));
            (trait_name, self_name, is_blanket)
        } else {
            let (self_name, is_blanket) = item
                .impl_first_ty_tokens
                .map(|(s, e)| self.extract_simplified_self_ty(s, e, &item.generic_params))
                .unwrap_or_else(|| (String::new(), false));
            (String::new(), self_name, is_blanket)
        }
    }

    fn extract_path_last_ident(&self, start: usize, end: usize) -> String {
        let mut angle_depth = 0u32;
        let mut brace_depth = 0u32;
        let mut paren_depth = 0u32;
        let mut bracket_depth = 0u32;
        let mut last = "";
        for t in start..end {
            match self.input.kind_at(t) {
                SyntaxKind::L_CURLY => brace_depth += 1,
                SyntaxKind::R_CURLY => brace_depth = brace_depth.saturating_sub(1),
                SyntaxKind::L_PAREN => paren_depth += 1,
                SyntaxKind::R_PAREN => paren_depth = paren_depth.saturating_sub(1),
                SyntaxKind::L_BRACK => bracket_depth += 1,
                SyntaxKind::R_BRACK => bracket_depth = bracket_depth.saturating_sub(1),
                SyntaxKind::L_ANGLE
                    if brace_depth == 0 && paren_depth == 0 && bracket_depth == 0 =>
                {
                    angle_depth += 1;
                }
                SyntaxKind::R_ANGLE
                    if brace_depth == 0 && paren_depth == 0 && bracket_depth == 0 =>
                {
                    angle_depth = angle_depth.saturating_sub(1);
                }
                SyntaxKind::SHR if brace_depth == 0 && paren_depth == 0 && bracket_depth == 0 => {
                    angle_depth = angle_depth.saturating_sub(2);
                }
                SyntaxKind::IDENT
                    if angle_depth == 0
                        && brace_depth == 0
                        && paren_depth == 0
                        && bracket_depth == 0 =>
                {
                    last = self.tok_text(t);
                }
                _ => {}
            }
        }
        last.to_owned()
    }

    fn extract_simplified_self_ty(
        &self,
        start: usize,
        end: usize,
        generic_params: &[String],
    ) -> (String, bool) {
        let mut t = start;
        while t < end {
            match self.input.kind_at(t) {
                SyntaxKind::AMP
                | SyntaxKind::LIFETIME_IDENT
                | SyntaxKind::MUT_KW
                | SyntaxKind::STAR
                | SyntaxKind::CONST_KW => t += 1,
                _ => break,
            }
        }
        if t >= end {
            return (String::new(), false);
        }
        match self.input.kind_at(t) {
            SyntaxKind::L_BRACK => return ("[slice]".to_owned(), false),
            SyntaxKind::L_PAREN => return ("(tuple)".to_owned(), false),
            SyntaxKind::FN_KW | SyntaxKind::UNSAFE_KW | SyntaxKind::EXTERN_KW => {
                return ("fn".to_owned(), false);
            }
            SyntaxKind::BANG => return ("!".to_owned(), false),
            SyntaxKind::DYN_KW => {
                // Stop at top-level `+` so `impl dyn Io + Send + 'static` indexes under `"dyn Io"`,
                // NOT `"dyn Send"` / `"dyn Sync"`!
                let mut primary_end = end;
                let (mut ang, mut par, mut brk, mut cur) = (0u32, 0u32, 0u32, 0u32);
                for k in (t + 1)..end {
                    match self.input.kind_at(k) {
                        SyntaxKind::L_ANGLE if par == 0 && brk == 0 && cur == 0 => ang += 1,
                        SyntaxKind::R_ANGLE if par == 0 && brk == 0 && cur == 0 => {
                            ang = ang.saturating_sub(1);
                        }
                        SyntaxKind::SHR if par == 0 && brk == 0 && cur == 0 => {
                            ang = ang.saturating_sub(2);
                        }
                        SyntaxKind::L_PAREN => par += 1,
                        SyntaxKind::R_PAREN => par = par.saturating_sub(1),
                        SyntaxKind::L_BRACK => brk += 1,
                        SyntaxKind::R_BRACK => brk = brk.saturating_sub(1),
                        SyntaxKind::L_CURLY => cur += 1,
                        SyntaxKind::R_CURLY => cur = cur.saturating_sub(1),
                        SyntaxKind::PLUS if ang == 0 && par == 0 && brk == 0 && cur == 0 => {
                            primary_end = k;
                            break;
                        }
                        _ => {}
                    }
                }
                let tr = self.extract_path_last_ident(t + 1, primary_end);
                return (format!("dyn {tr}"), false);
            }
            _ => {}
        }
        let head = self.extract_path_last_ident(t, end);
        if !head.is_empty() && generic_params.iter().any(|g| g == &head) {
            return (String::new(), true);
        }
        (head, false)
    }

    /// Extract `extern crate foo;` and `extern crate foo as bar;` into `ImportEdge` with `IMPORT_FLAG_EXTERN_CRATE`.
    fn handle_extern_crate_item(&mut self, start_tok: usize, end_tok: usize) {
        let enclosing_mod = self.current_enclosing_mod();
        // Tag non-root file imports with `0x8000_0000 | file_id` until `link_module_files`
        // attaches the file to its real `parent_mod_def`, so unattached files never leak into `MOD_ROOT`.
        let src_mod = enclosing_mod.unwrap_or(if self.local_file_idx > 0 {
            0x8000_0000 | (self.local_file_idx as u32)
        } else {
            u32::MAX
        });
        let cfg_id = self.builder.intern_cfg(&self.ec_cfg);
        let is_pub = self.ec_vis == Visibility::Pub;

        let mut t = start_tok;
        while t < end_tok && self.input.kind_at(t) != SyntaxKind::CRATE_KW {
            t += 1;
        }
        if t >= end_tok {
            return;
        }
        t += 1; // skip `crate`

        let mut crate_name = "";
        let mut alias = "";
        while t < end_tok {
            match self.input.kind_at(t) {
                SyntaxKind::IDENT | SyntaxKind::SELF_KW if crate_name.is_empty() => {
                    crate_name = self.tok_text(t);
                }
                SyntaxKind::AS_KW => {
                    t += 1;
                    if t < end_tok
                        && matches!(
                            self.input.kind_at(t),
                            SyntaxKind::IDENT | SyntaxKind::UNDERSCORE
                        )
                    {
                        alias = self.tok_text(t);
                    }
                    break;
                }
                SyntaxKind::SEMICOLON => break,
                _ => {}
            }
            t += 1;
        }
        if crate_name.is_empty() {
            return;
        }

        let encoded_path: String;
        let path_str = if self.ec_macro_use && !self.ec_macro_use_all {
            encoded_path = format!("{crate_name}|{}", self.ec_macro_use_list.join(","));
            encoded_path.as_str()
        } else {
            crate_name
        };
        let path_off = self.builder.str_pool.intern(path_str);
        let alias_off = if alias.is_empty() {
            0
        } else {
            self.builder.str_pool.intern(alias)
        };
        let mut flags_cfg = (cfg_id as u32) | IMPORT_FLAG_EXTERN_CRATE;
        if is_pub {
            flags_cfg |= IMPORT_FLAG_PUB;
        }
        if self.ec_macro_use {
            flags_cfg |= rsym_store::IMPORT_FLAG_MACRO_USE;
        }

        let imp_idx = self.builder.imports.len();
        self.builder.imports.push(ImportEdge {
            src_mod,
            path_off,
            alias_name: alias_off,
            flags_cfg,
        });
        if enclosing_mod.is_none() && self.local_file_idx > 0 {
            self.builder
                .file_root_imports
                .push((imp_idx, self.local_file_idx));
        }
        if self.builder.is_workspace
            && !self.is_expanded_mode
            && crate_name != "self"
            && let Some(ws) = self.builder.ws_index.as_mut()
        {
            ws.ident_postings.push((
                hash64_str(crate_name),
                self.local_file_idx,
                u16::MAX,
                CTX_IMPORT,
            ));
        }
        self.builder.stats.imports_extracted += 1;
    }

    /// Flatten `use` trees (`use a::b::{C, D as E, *};`) into `ImportEdge`s and Trait-in-Scope entries.
    fn handle_use_item(&mut self, start_tok: usize, end_tok: usize) {
        let enclosing_mod = self.current_enclosing_mod();
        let src_mod = enclosing_mod.unwrap_or(if self.local_file_idx > 0 {
            0x8000_0000 | (self.local_file_idx as u32)
        } else {
            u32::MAX
        });
        let is_file_root = enclosing_mod.is_none();
        let cfg_id = self.builder.intern_cfg(&self.use_cfg);
        let is_pub = self.use_vis == Visibility::Pub;

        let mut t = start_tok;
        while t < end_tok && self.input.kind_at(t) != SyntaxKind::USE_KW {
            t += 1;
        }
        if t >= end_tok {
            return;
        }
        t += 1; // skip `use`

        let mut tree_end = end_tok;
        if tree_end > t && self.input.kind_at(tree_end - 1) == SyntaxKind::SEMICOLON {
            tree_end -= 1;
        }

        let mut prefix: Vec<String> = Vec::new();
        self.parse_use_tree_tokens(
            t,
            tree_end,
            &mut prefix,
            src_mod,
            is_file_root,
            cfg_id,
            is_pub,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn parse_use_tree_tokens(
        &mut self,
        start: usize,
        end: usize,
        prefix: &mut Vec<String>,
        src_mod: u32,
        is_file_root: bool,
        cfg_id: u16,
        is_pub: bool,
    ) {
        let saved_len = prefix.len();
        let mut t = start;
        while t < end {
            match self.input.kind_at(t) {
                SyntaxKind::COLON => {
                    t += 1;
                }
                SyntaxKind::IDENT
                | SyntaxKind::SELF_KW
                | SyntaxKind::SUPER_KW
                | SyntaxKind::CRATE_KW => {
                    let seg = self.tok_text(t);
                    prefix.push(seg.to_owned());
                    t += 1;
                }
                SyntaxKind::STAR => {
                    let path_str = if prefix.is_empty() {
                        "*".to_owned()
                    } else {
                        format!("{}::*", prefix.join("::"))
                    };
                    let path_off = self.builder.str_pool.intern(&path_str);
                    let mut flags_cfg = (cfg_id as u32) | IMPORT_FLAG_GLOB;
                    if is_pub {
                        flags_cfg |= IMPORT_FLAG_PUB;
                    }
                    let imp_idx = self.builder.imports.len();
                    self.builder.imports.push(ImportEdge {
                        src_mod,
                        path_off,
                        alias_name: 0,
                        flags_cfg,
                    });
                    if is_file_root && self.local_file_idx > 0 {
                        self.builder
                            .file_root_imports
                            .push((imp_idx, self.local_file_idx));
                    }
                    if self.builder.is_workspace
                        && !self.is_expanded_mode
                        && let Some(ws) = self.builder.ws_index.as_mut()
                    {
                        for seg in prefix.iter() {
                            let s = seg.as_str();
                            if !s.is_empty() && !matches!(s, "self" | "super" | "crate" | "*") {
                                ws.ident_postings.push((
                                    hash64_str(s),
                                    self.local_file_idx,
                                    u16::MAX,
                                    CTX_IMPORT,
                                ));
                            }
                        }
                    }
                    self.builder.stats.imports_extracted += 1;
                    prefix.truncate(saved_len);
                    return;
                }
                SyntaxKind::AS_KW => {
                    t += 1;
                    let alias = if t < end { self.tok_text(t) } else { "" };
                    self.emit_use_leaf(prefix, alias, src_mod, is_file_root, cfg_id, is_pub);
                    prefix.truncate(saved_len);
                    return;
                }
                SyntaxKind::L_CURLY => {
                    let mut depth = 0u32;
                    let mut item_start = t + 1;
                    let mut k = t + 1;
                    while k < end {
                        match self.input.kind_at(k) {
                            SyntaxKind::L_CURLY => depth += 1,
                            SyntaxKind::R_CURLY => {
                                if depth == 0 {
                                    if item_start < k {
                                        self.parse_use_tree_tokens(
                                            item_start,
                                            k,
                                            prefix,
                                            src_mod,
                                            is_file_root,
                                            cfg_id,
                                            is_pub,
                                        );
                                    }
                                    prefix.truncate(saved_len);
                                    return;
                                }
                                depth -= 1;
                            }
                            SyntaxKind::COMMA if depth == 0 => {
                                if item_start < k {
                                    self.parse_use_tree_tokens(
                                        item_start,
                                        k,
                                        prefix,
                                        src_mod,
                                        is_file_root,
                                        cfg_id,
                                        is_pub,
                                    );
                                }
                                item_start = k + 1;
                            }
                            _ => {}
                        }
                        k += 1;
                    }
                    prefix.truncate(saved_len);
                    return;
                }
                _ => {
                    t += 1;
                }
            }
        }
        if prefix.len() > saved_len {
            self.emit_use_leaf(prefix, "", src_mod, is_file_root, cfg_id, is_pub);
        }
        prefix.truncate(saved_len);
    }

    fn emit_use_leaf(
        &mut self,
        prefix: &[String],
        alias: &str,
        src_mod: u32,
        is_file_root: bool,
        cfg_id: u16,
        is_pub: bool,
    ) {
        if prefix.is_empty() {
            return;
        }
        // Normalize `use a::b::{self}` -> `a::b` (and `use a::b::{self as bb}` -> `a::b`, alias `bb`).
        let effective_prefix = if prefix.len() >= 2 && prefix.last().is_some_and(|s| s == "self") {
            &prefix[..prefix.len() - 1]
        } else {
            prefix
        };
        let path_str = effective_prefix.join("::");
        let path_off = self.builder.str_pool.intern(&path_str);
        let alias_off = if alias.is_empty() {
            0
        } else {
            self.builder.str_pool.intern(alias)
        };
        let mut flags_cfg = cfg_id as u32;
        if is_pub {
            flags_cfg |= IMPORT_FLAG_PUB;
        }
        let imp_idx = self.builder.imports.len();
        self.builder.imports.push(ImportEdge {
            src_mod,
            path_off,
            alias_name: alias_off,
            flags_cfg,
        });
        if is_file_root && self.local_file_idx > 0 {
            self.builder
                .file_root_imports
                .push((imp_idx, self.local_file_idx));
        }
        self.builder.stats.imports_extracted += 1;

        if self.builder.is_workspace
            && !self.is_expanded_mode
            && let Some(ws) = self.builder.ws_index.as_mut()
        {
            for seg in effective_prefix {
                let s = seg.as_str();
                if !s.is_empty() && !matches!(s, "self" | "super" | "crate" | "*") {
                    ws.ident_postings.push((
                        hash64_str(s),
                        self.local_file_idx,
                        u16::MAX,
                        CTX_IMPORT,
                    ));
                }
            }
        }
    }

    fn find_token_in_range(&self, start: usize, end: usize, target: SyntaxKind) -> Option<usize> {
        let end = end.min(self.tok_map.len());
        (start..end).find(|&t| self.input.kind_at(t) == target)
    }

    fn index_item_level_tokens(&mut self, start_tok: usize, end_tok: usize) {
        self.index_item_level_tokens_with_extra(start_tok, end_tok, 0);
    }

    fn index_item_level_tokens_with_extra(
        &mut self,
        start_tok: usize,
        end_tok: usize,
        extra_mask: u8,
    ) {
        self.builder.scratch_fn_idents.clear();
        self.scan_tokens_into_scratch(start_tok, end_tok);
        self.flush_scratch_to_ws_with_extra(u16::MAX, extra_mask);
    }

    fn scan_tokens_into_scratch(&mut self, start_tok: usize, end_tok: usize) {
        let end_tok = end_tok.min(self.tok_map.len());
        let mut t = start_tok;
        while t < end_tok {
            if self.input.kind_at(t) == SyntaxKind::IDENT {
                let text = self.tok_text(t);
                if !text.is_empty() {
                    let prev = if t > start_tok {
                        self.input.kind_at(t - 1)
                    } else {
                        SyntaxKind::EOF
                    };
                    let next = if t + 1 < end_tok {
                        self.input.kind_at(t + 1)
                    } else {
                        SyntaxKind::EOF
                    };
                    let next2 = if t + 2 < end_tok {
                        self.input.kind_at(t + 2)
                    } else {
                        SyntaxKind::EOF
                    };

                    let next_is_colon2 = next == SyntaxKind::COLON && next2 == SyntaxKind::COLON;
                    let prev_is_colon2 = prev == SyntaxKind::COLON
                        && t >= start_tok + 2
                        && self.input.kind_at(t - 2) == SyntaxKind::COLON;

                    let ctx_mask = if next == SyntaxKind::BANG {
                        CTX_MACRO
                    } else if prev == SyntaxKind::DOT {
                        let is_call = next == SyntaxKind::L_PAREN
                            || (next_is_colon2
                                && t + 3 < end_tok
                                && self.input.kind_at(t + 3) == SyntaxKind::L_ANGLE);
                        if is_call { CTX_METHOD_CALL } else { CTX_FIELD }
                    } else if next == SyntaxKind::COLON && next2 != SyntaxKind::COLON {
                        if self.preceded_by_field_delim(start_tok, t, false) {
                            CTX_FIELD | CTX_PATH_SEG
                        } else {
                            CTX_PATH_SEG
                        }
                    } else if matches!(next, SyntaxKind::COMMA | SyntaxKind::R_CURLY)
                        && self.preceded_by_field_delim(start_tok, t, true)
                    {
                        // Shorthand struct literal/pattern field `Self { header, ref a, mut b, #[attr] c }`!
                        CTX_FIELD | CTX_PATH_SEG
                    } else if next_is_colon2 {
                        CTX_TYPE | CTX_PATH_SEG
                    } else if prev_is_colon2 {
                        if text.as_bytes()[0].is_ascii_uppercase() {
                            CTX_TYPE | CTX_PATH_SEG | CTX_QUALIFIED_SEG
                        } else {
                            CTX_PATH_SEG | CTX_QUALIFIED_SEG
                        }
                    } else if matches!(
                        prev,
                        SyntaxKind::COLON
                            | SyntaxKind::R_ANGLE
                            | SyntaxKind::L_ANGLE
                            | SyntaxKind::IMPL_KW
                            | SyntaxKind::DYN_KW
                            | SyntaxKind::FOR_KW
                    ) || text.as_bytes()[0].is_ascii_uppercase()
                    {
                        CTX_TYPE | CTX_PATH_SEG
                    } else {
                        CTX_PATH_SEG
                    };

                    let h = hash64_str(text);
                    self.builder
                        .scratch_fn_idents
                        .entry(h)
                        .and_modify(|m| *m |= ctx_mask)
                        .or_insert(ctx_mask);
                }
            }
            t += 1;
        }
    }

    fn preceded_by_field_delim(
        &self,
        start_tok: usize,
        t: usize,
        allow_binding_mods: bool,
    ) -> bool {
        let mut k = t;
        while k > start_tok {
            match self.input.kind_at(k - 1) {
                SyntaxKind::REF_KW | SyntaxKind::MUT_KW if allow_binding_mods => {
                    k -= 1;
                }
                SyntaxKind::R_BRACK => {
                    // Skip balanced outer attribute `#[...]` before a struct field/pattern binding.
                    let mut depth = 1u32;
                    let mut j = k - 1;
                    while j > start_tok && depth > 0 {
                        j -= 1;
                        match self.input.kind_at(j) {
                            SyntaxKind::R_BRACK => depth += 1,
                            SyntaxKind::L_BRACK => depth -= 1,
                            _ => {}
                        }
                    }
                    if depth == 0 && j > start_tok && self.input.kind_at(j - 1) == SyntaxKind::POUND
                    {
                        k = j - 1;
                    } else {
                        return false;
                    }
                }
                SyntaxKind::L_CURLY | SyntaxKind::COMMA => return true,
                _ => return false,
            }
        }
        false
    }

    fn flush_scratch_to_ws(&mut self, fn_idx: u16) {
        self.flush_scratch_to_ws_with_extra(fn_idx, 0);
    }

    fn flush_scratch_to_ws_with_extra(&mut self, fn_idx: u16, extra_mask: u8) {
        let Some(ws) = self.builder.ws_index.as_mut() else {
            return;
        };
        for (&ih, &mask) in &self.builder.scratch_fn_idents {
            ws.ident_postings
                .push((ih, self.local_file_idx, fn_idx, mask | extra_mask));
        }
    }
}

#[inline]
fn syntax_to_item_kind(kind: SyntaxKind) -> Option<DefKind> {
    match kind {
        SyntaxKind::FN => Some(DefKind::Fn),
        SyntaxKind::STRUCT => Some(DefKind::Struct),
        SyntaxKind::ENUM => Some(DefKind::Enum),
        SyntaxKind::UNION => Some(DefKind::Union),
        SyntaxKind::TRAIT => Some(DefKind::Trait),
        SyntaxKind::IMPL => Some(DefKind::Impl),
        SyntaxKind::TYPE_ALIAS => Some(DefKind::TypeAlias),
        SyntaxKind::CONST => Some(DefKind::Const),
        SyntaxKind::STATIC => Some(DefKind::Static),
        SyntaxKind::MODULE => Some(DefKind::Module),
        SyntaxKind::MACRO_RULES => Some(DefKind::MacroRules),
        SyntaxKind::MACRO_DEF => Some(DefKind::MacroDef),
        SyntaxKind::VARIANT => Some(DefKind::Variant),
        SyntaxKind::RECORD_FIELD => Some(DefKind::Field),
        _ => None,
    }
}

#[inline]
fn is_builtin_compiler_derive(name: &str) -> bool {
    matches!(
        name,
        "Debug" | "Clone" | "Copy" | "PartialEq" | "Eq" | "PartialOrd" | "Ord" | "Hash" | "Default"
    )
}

#[inline]
fn is_builtin_rustc_attr(name: &str) -> bool {
    matches!(
        name,
        "cfg"
            | "cfg_attr"
            | "derive"
            | "derive_const"
            | "allow"
            | "warn"
            | "deny"
            | "forbid"
            | "expect"
            | "doc"
            | "inline"
            | "repr"
            | "must_use"
            | "deprecated"
            | "test"
            | "ignore"
            | "should_panic"
            | "bench"
            | "cold"
            | "track_caller"
            | "no_mangle"
            | "export_name"
            | "link_section"
            | "link_name"
            | "link"
            | "lang"
            | "path"
            | "macro_export"
            | "macro_use"
            | "automatically_derived"
            | "non_exhaustive"
            | "diagnostic"
            | "target_feature"
            | "feature"
            | "recursion_limit"
            | "type_length_limit"
            | "no_std"
            | "no_core"
            | "no_main"
            | "crate_type"
            | "crate_name"
            | "used"
            | "transparent"
            | "unstable"
            | "stable"
            | "rustc_const_stable"
            | "rustc_const_unstable"
            | "rustc_intrinsic"
            | "rustc_diagnostic_item"
            | "rustc_allow_incoherent_impl"
            | "rustc_has_incoherent_inherent_impls"
            | "rustc_on_unimplemented"
            | "rustc_paren_sugar"
            | "rustc_coinductive"
            | "rustc_deny_explicit_impl"
            | "rustc_skip_during_method_dispatch"
            | "rustc_trivial_field_reads"
            | "rustc_nonnull_optimization_guaranteed"
            | "rustc_layout_scalar_valid_range_start"
            | "rustc_layout_scalar_valid_range_end"
            | "rustc_inherit_overflow_checks"
            | "fundamental"
            | "may_dangle"
            | "global_allocator"
            | "panic_handler"
            | "alloc_error_handler"
            | "clippy"
            | "rustfmt"
            | "serde"
            | "clap"
            | "command"
            | "arg"
            | "value"
            | "group"
            | "error"
            | "from"
            | "source"
            | "backtrace"
            | "reflect"
            | "component"
            | "resource"
            | "prost"
            | "strum"
            | "schemars"
            | "from_ref"
    ) || name.starts_with("rustc_")
}

#[inline]
fn pack_doc_ptr(doc_start: u32, doc_end: u32, stats: &mut ExtractStats) -> u64 {
    if doc_start == u32::MAX || doc_end <= doc_start {
        0
    } else {
        let len = doc_end - doc_start;
        stats.doc_bytes_referenced += len as u64;
        DefRecord::pack_doc_ptr(doc_start, len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expanded_mode_dedup_preserves_distinct_cfg_variants_at_same_anchor_span() {
        let mut builder = CrateShardBuilder::new(
            0,
            "cfg_macro_test".to_owned(),
            true,
            0,
            Edition::Edition2021,
        );
        builder.extract_file(Path::new("src/lib.rs"), "ptr_sized!();\n");

        // Simulate `atomic_int_ptr_sized!` expanding two distinct `#[cfg]` variants anchored at the
        // exact same macro invocation byte span `(0, 13)`.
        let expanded = r#"
#[cfg(target_pointer_width = "32")]
pub struct AtomicUsize;
#[cfg(target_pointer_width = "32")]
pub const ATOMIC_USIZE_INIT: AtomicUsize = AtomicUsize;
#[cfg(target_pointer_width = "32")]
impl AtomicUsize {
    pub fn load(&self) -> usize { 0 }
}
#[cfg(target_pointer_width = "64")]
pub struct AtomicUsize;
#[cfg(target_pointer_width = "64")]
pub const ATOMIC_USIZE_INIT: AtomicUsize = AtomicUsize;
#[cfg(target_pointer_width = "64")]
impl AtomicUsize {
    pub fn load(&self) -> usize { 0 }
}
"#;
        builder.extract_expanded_snippet(0, u32::MAX, None, 0, 13, "", expanded);

        let collect_cfgs = |kind: DefKind, name: &str| -> Vec<String> {
            let pool_bytes = builder.str_pool.as_bytes();
            builder
                .defs
                .iter()
                .filter(|d| {
                    rsym_store::unpack_kind(d.kind_flags) == kind
                        && rsym_store::read_pool_str(pool_bytes, d.name_off) == name
                })
                .map(|d| {
                    let cfg_id = builder.decode_sig_cfg(d.sig_off);
                    builder
                        .cfg_strings
                        .get(cfg_id as usize)
                        .cloned()
                        .unwrap_or_default()
                })
                .collect()
        };

        let struct_cfgs = collect_cfgs(DefKind::Struct, "AtomicUsize");
        assert!(
            struct_cfgs.iter().any(|c| c.contains("\"32\""))
                && struct_cfgs.iter().any(|c| c.contains("\"64\"")),
            "both 32-bit and 64-bit AtomicUsize structs must survive cfg-aware dedup: {struct_cfgs:?}"
        );
        let const_cfgs = collect_cfgs(DefKind::Const, "ATOMIC_USIZE_INIT");
        assert!(
            const_cfgs.iter().any(|c| c.contains("\"32\""))
                && const_cfgs.iter().any(|c| c.contains("\"64\"")),
            "both 32-bit and 64-bit ATOMIC_USIZE_INIT consts must survive cfg-aware dedup: {const_cfgs:?}"
        );
        let impl_cfgs = collect_cfgs(DefKind::Impl, "AtomicUsize");
        assert!(
            impl_cfgs.iter().any(|c| c.contains("\"32\""))
                && impl_cfgs.iter().any(|c| c.contains("\"64\"")),
            "both 32-bit and 64-bit inherent impl blocks must survive cfg-aware dedup: {impl_cfgs:?}"
        );
        let load_parents: Vec<u32> = builder
            .defs
            .iter()
            .filter(|d| {
                rsym_store::unpack_kind(d.kind_flags) == DefKind::Fn
                    && rsym_store::read_pool_str(builder.str_pool.as_bytes(), d.name_off) == "load"
            })
            .map(|d| d.parent_def)
            .collect();
        assert_eq!(
            load_parents.len(),
            2,
            "both 32-bit and 64-bit impl methods must survive: {load_parents:?}"
        );
        assert_ne!(
            load_parents[0], load_parents[1],
            "each cfg-gated load() method must attach to its own impl block"
        );
    }

    #[test]
    fn extract_file_enforces_u16_file_id_capacity_without_wrapping() {
        let mut builder =
            CrateShardBuilder::new(0, "huge_crate".to_owned(), true, 0, Edition::Edition2024);
        // Simulate a crate that has already reached the `u16::MAX` file limit.
        builder.files.resize(
            u16::MAX as usize,
            ShardFileEntry {
                path_off: 0,
                byte_len: 0,
                line_count: 1,
                fn_count: 0,
                parent_mod_def: u32::MAX,
                file_flags: 0,
            },
        );
        let err = builder
            .try_extract_file(Path::new("src/overflow.rs"), "pub fn f() {}\n")
            .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        assert!(
            err.to_string().contains("maximum supported file count"),
            "unexpected error: {err}"
        );
        assert_eq!(builder.files.len(), u16::MAX as usize);

        // Infallible wrapper must also refuse to wrap and record the error for capacity checks.
        builder.extract_file(Path::new("src/overflow2.rs"), "pub fn g() {}\n");
        assert_eq!(builder.files.len(), u16::MAX as usize);
        assert!(builder.check_file_id_capacity().is_err());
    }
}
