//! `NavEngine` — public semantic navigation query facade covering `goto_def`, `hover`,
//! `find_impls`, `search_symbols`, `outline_file`, `outline_crate`, `find_refs`, and `stats`.

use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use fst::{IntoStreamer, Streamer};
use rsym_parser::{Edition, LexedStr, SyntaxKind};
use rsym_store::{
    DEF_FLAG_OUTLINE_MOD, DEF_FLAG_TRAIT_IMPL_ITEM, DefKind, LineIndex, MmapWorld, ShardCache,
    ShardSliceView, hash64_str, read_doc_comment, snapshot, strip_windows_verbatim, unpack_kind,
    unpack_vis,
};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::cursor::{CursorAnalysis, CursorTarget, analyze_cursor_in_tree};
use crate::locals::{
    GenericParamResolution, LocalRenameEdit, LocalRenameOutcome, LocalRenamePrepare,
    local_rename_checked_in_tree_with, prepare_local_rename_in_tree_with,
    resolve_generic_type_param_in_tree, resolve_local_in_tree, resolve_local_name_in_tree_with_cfg,
};
use crate::module_tree::CrateModTree;
use crate::overlay::{DirtyOverlay, OverlayFile, is_overlay_def};
use crate::resolver::{FstKindHint, Resolver};
use crate::sig::{
    ParsedGenerics, ParsedTraitBound, TypeExpr, clean_sig_attrs, extract_sig_param_spans,
    find_tuple_field_span_in_decl, instantiate_signature_label,
    parse_adt_generics_and_tuple_fields, parse_field_type, parse_fn_sig, parse_full_impl,
    parse_impl_header, parse_query_head, parse_trait_header, parse_type_alias_generics,
};
use crate::syntax_tree::{Child, SyntaxTree};
use crate::tier2;
use crate::types::{
    GlobalDefId, HoverInfo, ImplFilter, ImplInfo, InlayHintInfo, Location, OutlineNode,
    ResolutionConfidence, ResolvedDef, SignatureHelpInfo, SignatureParamInfo, SymbolHit,
    WorldStats,
};

mod assoc;
mod hover;
mod hover_fmt;
pub(crate) mod macro_unwrap;
pub(crate) mod nav;
mod ops;
mod outline;
mod resolve_cursor;
pub(crate) mod search_impls;
mod sig_help;

pub(crate) enum OverlayGuard<'a> {
    None,
    Borrowed(&'a DirtyOverlay),
    Owned(DirtyOverlay),
}

pub(crate) struct ResolvedFileOverlay<'a> {
    pub crate_id: u16,
    pub file_id: u16,
    pub resolved_path: PathBuf,
    pub src: std::borrow::Cow<'a, str>,
    overlay: OverlayGuard<'a>,
}

impl<'a> ResolvedFileOverlay<'a> {
    #[inline]
    pub(crate) fn overlay(&self) -> Option<&DirtyOverlay> {
        match &self.overlay {
            OverlayGuard::None => None,
            OverlayGuard::Borrowed(ov) => Some(ov),
            OverlayGuard::Owned(ov) => Some(ov),
        }
    }
}

pub use outline::{
    outline_source, outline_source_arc, outline_source_arc_cold_active, outline_source_arc_with_cfg,
};

use assoc::{DeriveCache, extract_derived_traits_for_span, resolve_derived_trait_name};
use macro_unwrap::{
    extract_leading_macro_call_path, find_any_item_decl_in_macro_template, find_def_name_span,
    find_item_decl_in_macro_template, find_macro_wrapped_def_name_span,
};
use nav::resolve_include_arg_path;

#[derive(Clone, Copy)]
pub(crate) struct SourcePosCtx<'a> {
    pub crate_id: u16,
    pub file_id: u16,
    pub resolved_path: &'a Path,
    pub src: &'a str,
    pub byte_offset: u32,
    pub overlay: Option<&'a DirtyOverlay>,
}

impl<'a> SourcePosCtx<'a> {
    #[inline]
    pub(crate) fn with_src(self, src: &'a str) -> Self {
        Self { src, ..self }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct NavAstCtx<'a> {
    pub tree: &'a SyntaxTree,
    pub crate_id: u16,
    pub file_id: u16,
    pub src: &'a str,
    pub overlay: Option<&'a DirtyOverlay>,
}

#[derive(Clone, Copy)]
pub(crate) struct NavCursor<'a> {
    pub tree: &'a SyntaxTree,
    pub src: &'a str,
    pub byte_offset: u32,
}

#[derive(Clone, Copy)]
pub(crate) struct NavScopeCtx<'a> {
    pub crate_id: u16,
    pub from_mod: u32,
    pub inline_path: &'a [String],
    pub enclosing_item: Option<u32>,
    pub overlay: Option<&'a DirtyOverlay>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AssocNamespace {
    Type,
    ConstOnly,
    ValueCall,
    Value,
    Any,
}

#[derive(Clone, Debug)]
pub(crate) enum LexicalTypeBinding {
    LocalItem {
        block_nid: u32,
        item_nid: u32,
        kind: SyntaxKind,
    },
    LocalUse(crate::module_tree::ParsedImport),
    GenericTypeParam,
    GenericConstParam,
}

#[derive(Clone, Debug)]
pub(crate) struct CursorResolution {
    pub defs: Vec<GlobalDefId>,
    pub confidence: ResolutionConfidence,
}

/// Ephemeral per-query file text & `LineIndex` cache (dropped immediately when query returns
/// so steady-state process RSS stays flat).
#[derive(Default)]
pub struct EphemeralLineCache {
    files: FxHashMap<String, Option<(Arc<str>, LineIndex)>>,
    open_texts: Option<Arc<FxHashMap<PathBuf, Arc<str>>>>,
}

impl EphemeralLineCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Construct a request-scoped cache that resolves open editor buffers from `open_texts`
    /// without re-reading disk.
    pub fn with_open_texts(open_texts: Arc<FxHashMap<PathBuf, Arc<str>>>) -> Self {
        Self {
            files: FxHashMap::default(),
            open_texts: Some(open_texts),
        }
    }

    /// Insert an already-loaded `(Arc<str>, LineIndex)` entry for `path`.
    pub fn insert_loaded(&mut self, path: impl Into<String>, src: Arc<str>, idx: LineIndex) {
        self.files.insert(path.into(), Some((src, idx)));
    }

    pub fn get_or_load(&mut self, path: &str) -> Option<&(Arc<str>, LineIndex)> {
        if !self.files.contains_key(path) {
            let loaded = self
                .lookup_open_text(path)
                .or_else(|| fs::read_to_string(path).ok().map(Arc::from))
                .map(|src: Arc<str>| {
                    let idx = LineIndex::new(&src);
                    (src, idx)
                });
            self.files.insert(path.to_owned(), loaded);
        }
        self.files.get(path).and_then(Option::as_ref)
    }

    pub(crate) fn get_loaded_text(&self, path: &str) -> Option<Arc<str>> {
        if let Some(Some((src, _))) = self.files.get(path) {
            return Some(Arc::clone(src));
        }
        if !self.files.is_empty() {
            let target_canon = rsym_store::canonicalize_clean(Path::new(path));
            for (k, v) in &self.files {
                if let Some((src, _)) = v
                    && rsym_store::canonicalize_clean(Path::new(k)) == target_canon
                {
                    return Some(Arc::clone(src));
                }
            }
        }
        self.lookup_open_text(path)
    }

    fn lookup_open_text(&self, path: &str) -> Option<Arc<str>> {
        let open = self.open_texts.as_ref()?;
        if open.is_empty() {
            return None;
        }
        let p = Path::new(path);
        if let Some(buf) = open.get(p) {
            return Some(Arc::clone(buf));
        }
        if let Ok(canon) = fs::canonicalize(p).map(strip_windows_verbatim)
            && let Some(buf) = open.get(&canon)
        {
            return Some(Arc::clone(buf));
        }
        None
    }

    pub(crate) fn format_location(
        &mut self,
        file: &str,
        byte_start: u32,
        byte_len: u32,
    ) -> Location {
        let byte_end = byte_start.saturating_add(byte_len);
        let (line, col, end_line, end_col) = if let Some((_, idx)) = self.get_or_load(file) {
            let (l1, c1) = idx.line_col(byte_start);
            let (l2, c2) = idx.line_col(byte_end);
            (l1, c1, l2, c2)
        } else {
            (1, 1, 1, 1)
        };
        Location {
            file: file.to_owned(),
            line,
            col,
            end_line,
            end_col,
            byte_start,
            byte_len,
        }
    }

    pub fn line_snippet(&mut self, file: &str, line_1based: u32) -> String {
        let Some((src, idx)) = self.get_or_load(file) else {
            return String::new();
        };
        idx.line_slice(src, line_1based).trim().to_owned()
    }
}

/// Compact snapshot-level normalized-path → `ws_files` index built lazily on first `locate_file`
/// call so large monorepos (10k–100k+ files) resolve file paths in `O(1)` without linear scans or
/// repeated `fs::canonicalize` syscalls, while preserving multi-target entries (e.g. shared test
/// support modules included by multiple crates).
#[derive(Default)]
struct WsFilePathIndex {
    /// Lexically normalized path string -> all `ws_files` indices matching that path.
    by_norm_path: FxHashMap<u64, Vec<u32>>,
    /// Fallback basename hash -> all `ws_files` indices sharing that file name (only consulted
    /// when direct/normalized/canonical path lookups miss, e.g. per-file symlinks).
    by_file_name: FxHashMap<u64, Vec<u32>>,
    /// Canonicalized workspace root computed once per snapshot (if it differs from `ws_root`).
    canon_ws_root: Option<PathBuf>,
}

fn normalize_path_lexical(path: &Path) -> PathBuf {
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

impl WsFilePathIndex {
    fn build(world: &MmapWorld) -> Self {
        let ws_files = world.ws_files();
        let ws_root = world.workspace_root();
        let ws_root_path = (!ws_root.is_empty()).then(|| Path::new(ws_root));
        let canon_ws_root = ws_root_path
            .and_then(|r| fs::canonicalize(r).map(strip_windows_verbatim).ok())
            .filter(|c| ws_root_path.is_none_or(|r| c != r));

        let mut by_norm_path: FxHashMap<u64, Vec<u32>> =
            FxHashMap::with_capacity_and_hasher(ws_files.len(), Default::default());
        let mut by_file_name: FxHashMap<u64, Vec<u32>> =
            FxHashMap::with_capacity_and_hasher(ws_files.len() / 2 + 1, Default::default());

        let insert_key = |map: &mut FxHashMap<u64, Vec<u32>>, key: u64, idx: u32| {
            let slot = map.entry(key).or_default();
            if !slot.contains(&idx) {
                slot.push(idx);
            }
        };

        for (i, wf) in ws_files.iter().enumerate() {
            let idx = i as u32;
            let stored = world.str_at(wf.path_off);
            if stored.is_empty() {
                continue;
            }
            insert_key(&mut by_norm_path, hash64_str(stored), idx);

            let stored_path = Path::new(stored);
            let norm_stored = normalize_path_lexical(stored_path);
            let norm_stored_s = norm_stored.to_string_lossy();
            if norm_stored_s.as_ref() != stored {
                insert_key(&mut by_norm_path, hash64_str(norm_stored_s.as_ref()), idx);
            }

            if stored_path.is_relative()
                && let Some(root) = ws_root_path
            {
                let joined = normalize_path_lexical(&root.join(stored_path));
                insert_key(
                    &mut by_norm_path,
                    hash64_str(joined.to_string_lossy().as_ref()),
                    idx,
                );
                if let Some(ref croot) = canon_ws_root {
                    let cjoined = normalize_path_lexical(&croot.join(stored_path));
                    insert_key(
                        &mut by_norm_path,
                        hash64_str(cjoined.to_string_lossy().as_ref()),
                        idx,
                    );
                }
            } else if let (Some(root), Some(croot)) = (ws_root_path, canon_ws_root.as_ref()) {
                if let Ok(rel) = norm_stored.strip_prefix(root) {
                    let alt = normalize_path_lexical(&croot.join(rel));
                    insert_key(
                        &mut by_norm_path,
                        hash64_str(alt.to_string_lossy().as_ref()),
                        idx,
                    );
                } else if let Ok(rel) = norm_stored.strip_prefix(croot) {
                    let alt = normalize_path_lexical(&root.join(rel));
                    insert_key(
                        &mut by_norm_path,
                        hash64_str(alt.to_string_lossy().as_ref()),
                        idx,
                    );
                }
            }

            if let Some(fname) = stored_path.file_name() {
                insert_key(
                    &mut by_file_name,
                    hash64_str(fname.to_string_lossy().as_ref()),
                    idx,
                );
            }
        }

        Self {
            by_norm_path,
            by_file_name,
            canon_ws_root,
        }
    }
}

/// Top-level semantic navigation & query engine backed by zero-copy `MmapWorld` + lazy `ShardCache`.
pub struct NavEngine {
    pub(crate) world: Arc<MmapWorld>,
    pub(crate) cache: Arc<ShardCache>,
    pub(crate) resolver: Resolver,
    pub(crate) world_path: PathBuf,
    pub(crate) world_sig: Option<(u64, u64, u32)>,
    ws_file_index: OnceLock<WsFilePathIndex>,
}

impl NavEngine {
    /// Open a merged `world.ridx` super-index for semantic navigation queries.
    pub fn open(world_path: &Path) -> io::Result<Self> {
        Self::open_with_shards_dir(world_path, None)
    }

    pub fn open_with_shards_dir(
        world_path: &Path,
        shards_dir_override: Option<&Path>,
    ) -> io::Result<Self> {
        let world_sig = rsym_store::world_file_sig(world_path);
        let world = Arc::new(MmapWorld::open_with_shards_dir(
            world_path,
            shards_dir_override,
        )?);
        let cache = Arc::new(ShardCache::new(Arc::clone(&world)));
        let resolver = Resolver::new(Arc::clone(&cache));
        Ok(Self {
            world,
            cache,
            resolver,
            world_path: world_path.to_path_buf(),
            world_sig,
            ws_file_index: OnceLock::new(),
        })
    }

    /// Return `true` iff the on-disk `world.ridx` generation still matches the opened snapshot.
    /// Fails closed (`false`) if `world.ridx` was replaced or removed on disk.
    pub(crate) fn world_generation_unchanged(&self) -> bool {
        let Some(orig_sig) = self.world_sig else {
            return true;
        };
        match rsym_store::world_file_sig(&self.world_path) {
            Some(cur_sig) => cur_sig == orig_sig,
            None => false,
        }
    }

    /// Return `true` if exact target/feature cfg metadata from `.rsym/plan.json` is attached.
    #[inline]
    pub fn has_world_cfg(&self) -> bool {
        self.resolver.has_world_cfg()
    }

    /// Attach exact target `rustc --print cfg` + per-workspace-crate resolved features from
    /// `.rsym/plan.json` so unsaved `DirtyOverlay` buffers evaluate `#[cfg(...)]` identically
    /// to the indexed world.
    pub fn set_world_cfg(
        &self,
        base: rsym_cfg::CfgOptions,
        ws_crate_features: Vec<(u16, Vec<String>)>,
    ) {
        self.resolver.set_world_cfg(base, ws_crate_features);
    }

    /// Parse raw `rustc --print cfg` text and attach per-workspace-crate features to this engine.
    pub fn set_world_cfg_raw(
        &self,
        host_cfg_raw: &str,
        ws_crate_features: Vec<(u16, Vec<String>)>,
    ) {
        self.set_world_cfg(
            rsym_cfg::CfgOptions::from_rustc_print_cfg(host_cfg_raw),
            ws_crate_features,
        );
    }

    #[inline]
    pub fn world(&self) -> &MmapWorld {
        &self.world
    }

    #[inline]
    pub fn cache(&self) -> &ShardCache {
        &self.cache
    }

    /// Number of lazy `mmap` shard loads that failed (missing or hash-mismatched) since creation
    /// or the last [`Self::reset_missing_shard_count`] call.
    #[inline]
    pub fn missing_shard_count(&self) -> u64 {
        self.cache.missing_shard_count()
    }

    /// Last `(crate_id, shard_path)` that failed to load lazily from `ShardCache`, if any.
    pub fn last_missing_shard(&self) -> Option<(u16, PathBuf)> {
        self.cache.last_missing_shard()
    }

    /// Reset the lazy missing-shard counter and last-missing record on this engine's `ShardCache`.
    pub fn reset_missing_shard_count(&self) {
        self.cache.reset_missing_shard_count();
    }

    #[inline]
    pub fn resolver(&self) -> &Resolver {
        &self.resolver
    }

    /// Snapshot cumulative deep cross-crate re-export retry statistics.
    #[inline]
    pub fn deep_retry_stats(&self) -> crate::types::DeepRetryStats {
        self.resolver.deep_retry_stats()
    }

    /// Reset cumulative deep cross-crate re-export retry statistics.
    #[inline]
    pub fn reset_deep_retry_stats(&self) {
        self.resolver.reset_deep_retry_stats();
    }

    /// Return the Rust `Edition` of the crate owning `file` from already-indexed world metadata
    /// (zero disk I/O, zero `Cargo.toml` reads; defaults to `Edition2021` if unknown).
    pub fn file_edition(&self, file: &Path) -> Edition {
        self.locate_file(file)
            .map(|(cid, _, _)| Edition::from_number(self.resolver.crate_edition(cid)))
            .unwrap_or(Edition::Edition2021)
    }

    /// Return every shard `FILE_FLAG_INCLUDED` `file_id` owned by `owner_file_id` in `crate_id`
    /// so editing `owner_file_id` in `DirtyOverlay` deducts any removed disk `include!()` edges
    /// without disturbing other clean modules that independently include the same file.
    #[cold]
    #[inline(never)]
    fn compute_shadowed_included_fids(&self, crate_id: u16, owner_file_id: u16) -> Vec<u16> {
        let Some(shard) = self.cache.get_shard(crate_id) else {
            return Vec::new();
        };
        let view = shard.view();
        let files = view.files();
        if !files
            .iter()
            .any(|f| (f.file_flags & rsym_store::FILE_FLAG_INCLUDED) != 0)
        {
            return Vec::new();
        }
        let defs = view.defs();
        let crate_root_fid = files
            .iter()
            .position(|f| (f.file_flags & rsym_store::FILE_FLAG_CRATE_ROOT) != 0)
            .unwrap_or(0) as u16;
        let mut out = Vec::new();
        for (fid, f) in files.iter().enumerate() {
            if (f.file_flags & rsym_store::FILE_FLAG_INCLUDED) == 0
                || (f.file_flags & rsym_store::FILE_FLAG_UNATTACHED) != 0
            {
                continue;
            }
            let mut cur_fid = fid as u16;
            let mut resolved_owner: Option<u16> = None;
            for _ in 0..16 {
                let Some(fe) = files.get(cur_fid as usize) else {
                    break;
                };
                if fe.parent_mod_def == u32::MAX {
                    resolved_owner = Some(crate_root_fid);
                    break;
                }
                let Some(pdef) = defs.get(fe.parent_mod_def as usize) else {
                    break;
                };
                if (pdef.kind_flags & DEF_FLAG_OUTLINE_MOD) != 0 {
                    resolved_owner = files
                        .iter()
                        .position(|cand| {
                            (cand.file_flags & rsym_store::FILE_FLAG_INCLUDED) == 0
                                && cand.parent_mod_def == fe.parent_mod_def
                        })
                        .map(|idx| idx as u16);
                    break;
                }
                let next_fid = pdef.file_id;
                let Some(nfe) = files.get(next_fid as usize) else {
                    break;
                };
                if (nfe.file_flags & rsym_store::FILE_FLAG_INCLUDED) == 0 {
                    resolved_owner = Some(next_fid);
                    break;
                }
                if next_fid == cur_fid {
                    break;
                }
                cur_fid = next_fid;
            }
            if resolved_owner == Some(owner_file_id) {
                out.push(fid as u16);
            }
        }
        out
    }

    /// Build a thin live `OverlayFile` for an open unsaved editor buffer (`< 0.4 ms`, zero bodies).
    pub fn parse_overlay_file(&self, file: &Path, src: Arc<str>) -> Option<Arc<OverlayFile>> {
        let (crate_id, file_id, resolved_path) = self.locate_file(file).ok()?;
        let tree = self.resolver.get_mod_tree(crate_id)?;
        let owning_mod = tree
            .file_to_mod
            .get(file_id as usize)
            .copied()
            .unwrap_or(crate::module_tree::MOD_ROOT);
        let crate_name = self.world.crate_name(crate_id).to_owned();
        let base_module_path = tree.module_path(owning_mod);
        let edition = Edition::from_number(self.resolver.crate_edition(crate_id));
        let macro_cfg_cache = std::cell::RefCell::new(FxHashMap::<
            (Vec<String>, bool),
            Option<Option<String>>,
        >::default());
        let file_cache = std::cell::RefCell::new(FxHashMap::<String, Option<String>>::default());
        let macro_cfg_cb = |segs: &[String], is_global: bool| -> Option<Option<String>> {
            let key = (segs.to_vec(), is_global);
            if let Some(cached) = macro_cfg_cache.borrow().get(&key) {
                return cached.clone();
            }
            let srefs: Vec<&str> = segs.iter().map(String::as_str).collect();
            let mut resolved = self.resolver.resolve_path_with_overlay(
                crate_id,
                owning_mod,
                &[],
                None,
                &srefs,
                is_global,
                0,
                None,
            );
            // Also resolve crate-local textual `#[macro_use]` `macro_rules!` defined in the
            // current module or any ancestor module up to `MOD_ROOT` (e.g. Tokio's `cfg_net!`,
            // `cfg_io_driver!`, `cfg_rt!` hoisted via `#[macro_use] mod macros;`).
            if !is_global && segs.len() == 1 {
                let mut cur_mod = owning_mod;
                for _ in 0..32 {
                    if let Some(defs) = tree.mod_item_defs(cur_mod, &segs[0]) {
                        for &d in defs {
                            let gid = GlobalDefId {
                                crate_id,
                                local_def: d,
                            };
                            if self.resolver.def_kind(gid, None) == Some(DefKind::MacroRules)
                                && !resolved.contains(&gid)
                            {
                                resolved.push(gid);
                            }
                        }
                    }
                    if cur_mod == crate::module_tree::MOD_ROOT {
                        break;
                    }
                    cur_mod = tree
                        .mod_parent
                        .get(&cur_mod)
                        .copied()
                        .unwrap_or(crate::module_tree::MOD_ROOT);
                }
            }
            let mut result: Option<Option<String>> = None;
            for gid in resolved {
                if self.resolver.def_kind(gid, None) != Some(DefKind::MacroRules) {
                    continue;
                }
                let Some(shard) = self.cache.get_shard(gid.crate_id) else {
                    continue;
                };
                let view = shard.view();
                let Some(def) = view.defs().get(gid.local_def as usize) else {
                    continue;
                };
                let fpath = view.file_path(def.file_id);
                let mut fcache = file_cache.borrow_mut();
                let fsrc = fcache
                    .entry(fpath.to_owned())
                    .or_insert_with(|| fs::read_to_string(fpath).ok());
                let Some(text) = fsrc.as_deref() else {
                    continue;
                };
                let s = (def.span_start as usize).min(text.len());
                let e = (def.span_start.saturating_add(def.span_len) as usize).min(text.len());
                if s < e
                    && text.is_char_boundary(s)
                    && text.is_char_boundary(e)
                    && let Some(parsed) =
                        crate::overlay::extract_item_wrapper_macro_cfg(&text[s..e])
                {
                    result = Some(parsed);
                    break;
                }
            }
            macro_cfg_cache.borrow_mut().insert(key, result.clone());
            result
        };
        let mut of = OverlayFile::parse_with_edition_and_macro_cfg(
            resolved_path,
            crate_id,
            file_id,
            owning_mod,
            crate_name,
            base_module_path,
            src,
            edition,
            Some(&macro_cfg_cb),
        );
        of.shadowed_included_fids = self.compute_shadowed_included_fids(crate_id, file_id);
        Some(Arc::new(of))
    }

    pub(crate) fn ephemeral_overlay_for(
        &self,
        crate_id: u16,
        file_id: u16,
        resolved_path: &Path,
        src: &str,
    ) -> DirtyOverlay {
        let mut ov = DirtyOverlay::new();
        if let Some(tree) = self.resolver.get_mod_tree(crate_id) {
            let owning_mod = tree
                .file_to_mod
                .get(file_id as usize)
                .copied()
                .unwrap_or(crate::module_tree::MOD_ROOT);
            let crate_name = self.world.crate_name(crate_id).to_owned();
            let base_module_path = tree.module_path(owning_mod);
            let edition = Edition::from_number(self.resolver.crate_edition(crate_id));
            let mut of = OverlayFile::parse_with_edition(
                resolved_path.to_path_buf(),
                crate_id,
                file_id,
                owning_mod,
                crate_name,
                base_module_path,
                Arc::from(src),
                edition,
            );
            of.shadowed_included_fids = self.compute_shadowed_included_fids(crate_id, file_id);
            ov.insert(Arc::new(of));
        }
        ov
    }

    pub(crate) fn scope_context_at(
        &self,
        crate_id: u16,
        file_id: u16,
        byte_offset: u32,
        overlay: Option<&DirtyOverlay>,
    ) -> Option<(u32, Vec<String>, Option<u32>)> {
        if let Some(ov) = overlay
            && let Some(of) = ov.get(crate_id, file_id)
        {
            let inline_path = of.inline_mod_path_at(byte_offset);
            let enc = of.enclosing_impl_or_trait_at(byte_offset);
            return Some((of.owning_mod, inline_path, enc));
        }
        let shard = self.cache.get_shard(crate_id)?;
        let tree = self.resolver.get_mod_tree(crate_id)?;
        let view = shard.view();
        let from_mod = tree.enclosing_mod_for_offset(&view, file_id, byte_offset);
        let enc = tree.enclosing_impl_or_trait(&view, file_id, byte_offset);
        Some((from_mod, Vec::new(), enc))
    }

    /// Resolve `file` via `locate_file`, load source text (from `src_override` or disk), and
    /// construct an ephemeral `DirtyOverlay` when `src_override` is supplied without an explicit
    /// caller overlay.
    pub(crate) fn resolve_file_overlay<'a>(
        &self,
        file: &Path,
        src_override: Option<&'a str>,
        overlay: Option<&'a DirtyOverlay>,
    ) -> io::Result<ResolvedFileOverlay<'a>> {
        let (crate_id, file_id, resolved_path) = self.locate_file(file)?;
        self.resolve_loaded_file_overlay(crate_id, file_id, resolved_path, src_override, overlay)
    }

    pub(crate) fn resolve_loaded_file_overlay<'a>(
        &self,
        crate_id: u16,
        file_id: u16,
        resolved_path: PathBuf,
        src_override: Option<&'a str>,
        overlay: Option<&'a DirtyOverlay>,
    ) -> io::Result<ResolvedFileOverlay<'a>> {
        let src = match src_override {
            Some(s) => std::borrow::Cow::Borrowed(s),
            None => std::borrow::Cow::Owned(fs::read_to_string(&resolved_path)?),
        };
        let ov_guard = if let Some(ov) = overlay {
            OverlayGuard::Borrowed(ov)
        } else if src_override.is_some() {
            OverlayGuard::Owned(self.ephemeral_overlay_for(crate_id, file_id, &resolved_path, &src))
        } else {
            OverlayGuard::None
        };
        Ok(ResolvedFileOverlay {
            crate_id,
            file_id,
            resolved_path,
            src,
            overlay: ov_guard,
        })
    }

    /// Resolve `file` via `locate_file`, load source text (from `src_override` or disk), and
    /// construct an ephemeral `DirtyOverlay` when `src_override` is supplied without an explicit
    /// caller overlay.
    pub(crate) fn with_source_and_overlay<T>(
        &self,
        file: &Path,
        src_override: Option<&str>,
        overlay: Option<&DirtyOverlay>,
        f: impl FnOnce(u16, u16, &Path, &str, Option<&DirtyOverlay>) -> io::Result<T>,
    ) -> io::Result<T> {
        let loaded = self.resolve_file_overlay(file, src_override, overlay)?;
        f(
            loaded.crate_id,
            loaded.file_id,
            &loaded.resolved_path,
            &loaded.src,
            loaded.overlay(),
        )
    }

    /// Iterate over every reachable, cfg-active `DefKind::Impl` matching `self_head`.
    /// When `trait_only` is true, inherent impls (`trait_key == 0`) are skipped.
    /// When `owner_crate` is `Some(oc)`, impls whose crate neither equals nor reaches `oc` are skipped.
    pub(super) fn for_each_reachable_impl(
        &self,
        crate_id: u16,
        self_head: &str,
        trait_only: bool,
        owner_crate: Option<u16>,
        mut f: impl FnMut(GlobalDefId, &str, crate::sig::ParsedImplHeader),
    ) {
        let _ = self.try_for_each_reachable_impl(
            crate_id,
            self_head,
            trait_only,
            owner_crate,
            |impl_gid, isig, hdr| {
                f(impl_gid, isig, hdr);
                std::ops::ControlFlow::<()>::Continue(())
            },
        );
    }

    /// Short-circuiting variant of [`Self::for_each_reachable_impl`].
    pub(super) fn try_for_each_reachable_impl<B>(
        &self,
        crate_id: u16,
        self_head: &str,
        trait_only: bool,
        owner_crate: Option<u16>,
        mut f: impl FnMut(GlobalDefId, &str, crate::sig::ParsedImplHeader) -> std::ops::ControlFlow<B>,
    ) -> std::ops::ControlFlow<B> {
        let world = self.world();
        let key_head = match self_head {
            "slice" => "[slice]",
            "()" => "(tuple)",
            other => other,
        };
        for rec in world.impls_for_self_ty(hash64_str(key_head)) {
            if trait_only && rec.trait_key == 0 {
                continue;
            }
            let impl_crate = rec.crate_idx();
            if impl_crate != crate_id && !world.crate_reaches(impl_crate, crate_id) {
                continue;
            }
            if let Some(oc) = owner_crate
                && impl_crate != oc
                && !world.crate_reaches(oc, impl_crate)
            {
                continue;
            }
            if !world.is_cfg_active(impl_crate, rec.cfg_id()) {
                continue;
            }
            let Some(sh) = self.cache.get_shard(impl_crate) else {
                continue;
            };
            let vw = sh.view();
            let impl_idx = rec.local_def_id();
            let Some(idef) = vw.defs().get(impl_idx as usize) else {
                continue;
            };
            if unpack_kind(idef.kind_flags) != DefKind::Impl {
                continue;
            }
            let (_, isig) = vw.def_sig(idef);
            let hdr = parse_impl_header(isig);
            if hdr.self_type_head != self_head {
                continue;
            }
            let impl_gid = GlobalDefId {
                crate_id: impl_crate,
                local_def: impl_idx,
            };
            f(impl_gid, isig, hdr)?;
        }
        std::ops::ControlFlow::Continue(())
    }

    /// Run ephemeral Tier 2 function-body analysis using an already-resolved scope context.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn analyze_fn_at_scope(
        &self,
        tree: &SyntaxTree,
        crate_id: u16,
        from_mod: u32,
        inline_path: &[String],
        enclosing_item: Option<u32>,
        src: &str,
        probe_offset: u32,
        overlay: Option<&DirtyOverlay>,
    ) -> Option<tier2::FnInferResult> {
        tier2::analyze_fn_in_tree(
            tree,
            &self.resolver,
            overlay,
            tier2::Tier2Scope {
                crate_id,
                from_mod,
                inline_path,
                enclosing_item,
                src,
            },
            probe_offset,
        )
    }

    /// Resolve the module/impl scope at `scope_offset` and run ephemeral Tier 2 function-body
    /// analysis probing `probe_offset`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn analyze_fn_at_cursor(
        &self,
        tree: &SyntaxTree,
        crate_id: u16,
        file_id: u16,
        src: &str,
        scope_offset: u32,
        probe_offset: u32,
        overlay: Option<&DirtyOverlay>,
    ) -> Option<tier2::FnInferResult> {
        let (from_mod, inline_path, enclosing_item) =
            self.scope_context_at(crate_id, file_id, scope_offset, overlay)?;
        self.analyze_fn_at_scope(
            tree,
            crate_id,
            from_mod,
            &inline_path,
            enclosing_item,
            src,
            probe_offset,
            overlay,
        )
    }

    /// Return true when a syntax-item snippet has no inactive `#[cfg(...)]` for `crate_id`.
    pub(super) fn is_syntax_item_cfg_active(&self, crate_id: u16, item_txt: &str) -> bool {
        match crate::overlay::extract_item_cfg_expr(item_txt) {
            Some(cfg_expr) => self.resolver.is_overlay_cfg_active(crate_id, &cfg_expr),
            None => true,
        }
    }

    /// Return the indexed sysroot `core` crate ID, if present.
    pub(super) fn sysroot_core_crate_id(&self) -> Option<u16> {
        self.resolver
            .sysroot_crate_ids()
            .into_iter()
            .flatten()
            .find(|&cid| self.world.crate_name(cid) == "core")
    }

    /// Look up a trait method `core::<Trait>::<method>` inside the indexed sysroot `core` crate.
    pub(super) fn find_sysroot_core_trait_fn(
        &self,
        trait_name: &str,
        method_name: &str,
    ) -> Option<GlobalDefId> {
        let sys_cid = self.sysroot_core_crate_id()?;
        let shard = self.cache.get_shard(sys_cid)?;
        let view = shard.view();
        let all_defs = view.defs();
        for (cid, ldef, kind) in self.world.lookup_exact_symbol(method_name) {
            if cid != sys_cid || kind != DefKind::Fn {
                continue;
            }
            let Some(rec) = all_defs.get(ldef as usize) else {
                continue;
            };
            if rec.parent_def != u32::MAX
                && let Some(pdef) = all_defs.get(rec.parent_def as usize)
                && unpack_kind(pdef.kind_flags) == DefKind::Trait
                && view.def_name(pdef) == trait_name
            {
                return Some(GlobalDefId {
                    crate_id: cid,
                    local_def: ldef,
                });
            }
        }
        None
    }

    /// Shared synthetic `ResolvedDef` constructor for file-local / block-local / generic-param spans.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn format_local_span_def(
        &self,
        crate_id: u16,
        resolved_path: &Path,
        src: &str,
        byte_start: u32,
        byte_len: u32,
        local_def: u32,
        name: String,
        kind: &str,
        signature: String,
        module_path: String,
    ) -> ResolvedDef {
        let idx = LineIndex::new(src);
        let (line, col) = idx.line_col(byte_start);
        let (end_line, end_col) = idx.line_col(byte_start.saturating_add(byte_len));
        ResolvedDef {
            crate_name: self.world.crate_name(crate_id).to_owned(),
            crate_id,
            local_def,
            name,
            kind: kind.to_owned(),
            visibility: "private".to_owned(),
            signature,
            module_path,
            location: Location {
                file: resolved_path.to_string_lossy().into_owned(),
                line,
                col,
                end_line,
                end_col,
                byte_start,
                byte_len,
            },
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn format_span_def(
        &self,
        crate_id: u16,
        resolved_path: &Path,
        src: &str,
        byte_start: u32,
        byte_end: u32,
        name: String,
        kind: &str,
    ) -> ResolvedDef {
        self.format_local_span_def(
            crate_id,
            resolved_path,
            src,
            byte_start,
            byte_end.saturating_sub(byte_start),
            u32::MAX - 2,
            name.clone(),
            kind,
            name,
            "local".to_owned(),
        )
    }

    fn is_scope_value_pat_item(
        &self,
        crate_id: u16,
        from_mod: u32,
        inline_path: &[String],
        enclosing_item: Option<u32>,
        name: &str,
        overlay: Option<&DirtyOverlay>,
    ) -> bool {
        let defs = self.resolver.resolve_path_with_overlay(
            crate_id,
            from_mod,
            inline_path,
            enclosing_item,
            &[name],
            false,
            0,
            overlay,
        );
        for gid in defs {
            if let Some(info) = self.resolver.def_info(gid, overlay) {
                match info.kind {
                    DefKind::Const => return true,
                    DefKind::Variant | DefKind::Struct
                        if !info.signature.contains('(') && !info.signature.contains('{') =>
                    {
                        return true;
                    }
                    _ => {}
                }
            }
        }
        false
    }

    /// Shared setup for strictly-local rename operations (loads source, builds syntax tree at
    /// `byte_offset`, and provides an in-scope value-pattern predicate for const/unit-variant checks).
    fn with_local_rename_context<T>(
        &self,
        file: &Path,
        byte_offset: u32,
        src_override: Option<&str>,
        overlay: Option<&DirtyOverlay>,
        f: impl FnOnce(&SyntaxTree, &str, &dyn Fn(&str) -> bool) -> T,
    ) -> io::Result<T> {
        let owned;
        let (src, tree, scope_ctx) =
            if let Ok((crate_id, file_id, resolved_path)) = self.locate_file(file) {
                let s = match src_override {
                    Some(s) => s,
                    None => {
                        owned = fs::read_to_string(&resolved_path)?;
                        &owned
                    }
                };
                let tree = self.resolver.build_syntax_tree_for_offset(
                    crate_id,
                    file_id,
                    s,
                    byte_offset,
                    overlay,
                );
                let sc = self
                    .scope_context_at(crate_id, file_id, byte_offset, overlay)
                    .map(|(from_mod, inline_path, enclosing_item)| {
                        (crate_id, from_mod, inline_path, enclosing_item)
                    });
                (s, tree, sc)
            } else {
                let s = match src_override {
                    Some(s) => s,
                    None => {
                        owned = fs::read_to_string(file)?;
                        &owned
                    }
                };
                let tree = SyntaxTree::build_for_offset(s, byte_offset);
                (s, tree, None)
            };
        let extra_check = |name: &str| -> bool {
            if let Some((cid, from_mod, ref inline_path, enclosing_item)) = scope_ctx {
                self.is_scope_value_pat_item(
                    cid,
                    from_mod,
                    inline_path,
                    enclosing_item,
                    name,
                    overlay,
                )
            } else {
                false
            }
        };
        Ok(f(&tree, src, &extra_check))
    }

    /// Prepare a strictly-local variable rename in `file` at `byte_offset`, cleanly returning
    /// `Ok(None)` for any non-local symbol (structs, functions, fields, methods, `self`).
    pub fn prepare_local_rename_with_overlay(
        &self,
        file: &Path,
        byte_offset: u32,
        src_override: Option<&str>,
        overlay: Option<&DirtyOverlay>,
    ) -> io::Result<Option<LocalRenamePrepare>> {
        self.with_local_rename_context(
            file,
            byte_offset,
            src_override,
            overlay,
            |tree, src, extra_check| {
                prepare_local_rename_in_tree_with(tree, src, byte_offset, Some(extra_check))
            },
        )
    }

    /// Compute strictly-local rename edits in `file` at `byte_offset` for `new_name`.
    /// Cleanly returns `Ok(None)` for non-locals, invalid Rust identifiers, or binding conflicts.
    pub fn local_rename_with_overlay(
        &self,
        file: &Path,
        byte_offset: u32,
        new_name: &str,
        src_override: Option<&str>,
        overlay: Option<&DirtyOverlay>,
    ) -> io::Result<Option<Vec<LocalRenameEdit>>> {
        match self.local_rename_checked_with_overlay(
            file,
            byte_offset,
            new_name,
            src_override,
            overlay,
        )? {
            LocalRenameOutcome::Edits(edits) => Ok(Some(edits)),
            _ => Ok(None),
        }
    }

    /// Checked variant of [`Self::local_rename_with_overlay`] exposing binding-conflict diagnostics.
    pub fn local_rename_checked_with_overlay(
        &self,
        file: &Path,
        byte_offset: u32,
        new_name: &str,
        src_override: Option<&str>,
        overlay: Option<&DirtyOverlay>,
    ) -> io::Result<LocalRenameOutcome> {
        if !crate::locals::is_valid_rust_local_ident(new_name) {
            return Ok(LocalRenameOutcome::InvalidIdent);
        }
        self.with_local_rename_context(
            file,
            byte_offset,
            src_override,
            overlay,
            |tree, src, extra_check| {
                local_rename_checked_in_tree_with(
                    tree,
                    src,
                    byte_offset,
                    new_name,
                    Some(extra_check),
                )
            },
        )
    }

    /// Evaluate a `#[cfg(...)]` expression string in the context of `crate_id`, preferring the
    /// exact world cfg evaluator (from `plan.json`), then parsed-AST lookup against the crate's
    /// indexed cfg truth table, and finally falling back to `fallback_cfg`.
    pub(crate) fn is_cfg_expr_active_for_crate(
        &self,
        crate_id: u16,
        expr: &str,
        fallback_cfg: &rsym_cfg::CfgOptions,
    ) -> bool {
        let trimmed = expr.trim();
        if trimmed.is_empty() {
            return true;
        }
        if let Some(active) = self.resolver.eval_world_cfg(crate_id, trimmed) {
            return active;
        }
        if let Some(shard) = self.cache.get_shard(crate_id) {
            let view = shard.view();
            let n_cfgs = view.cfgs().len();
            for cid in 1..n_cfgs {
                let cid16 = cid as u16;
                let shard_expr = view.cfg_expr(cid16);
                if shard_expr == trimmed || rsym_cfg::cfg_strs_equivalent(shard_expr, trimmed) {
                    return self.world.is_cfg_active(crate_id, cid16);
                }
            }
        }
        fallback_cfg.eval_str(trimmed)
    }

    fn is_overlay_file_parent_active(
        &self,
        of: &OverlayFile,
        overlay: Option<&DirtyOverlay>,
        fallback_cfg: &rsym_cfg::CfgOptions,
    ) -> bool {
        self.resolver
            .is_overlay_file_active_with_fallback(of, overlay, Some(fallback_cfg))
    }

    /// Collect lightweight read-only type inlay hints (`textDocument/inlayHint`) strictly for
    /// functions overlapping the visible viewport `[start_byte, end_byte]`.
    pub fn inlay_hints_for_range(
        &self,
        file: &Path,
        start_byte: u32,
        end_byte: u32,
        src_override: Option<&str>,
    ) -> io::Result<Vec<InlayHintInfo>> {
        self.inlay_hints_with_overlay(file, start_byte, end_byte, src_override, None)
    }

    pub fn inlay_hints_with_overlay(
        &self,
        file: &Path,
        start_byte: u32,
        end_byte: u32,
        src_override: Option<&str>,
        overlay: Option<&DirtyOverlay>,
    ) -> io::Result<Vec<InlayHintInfo>> {
        self.inlay_hints_with_overlay_cancel(
            file,
            start_byte,
            end_byte,
            src_override,
            overlay,
            None,
        )
    }

    pub fn inlay_hints_with_overlay_cancel(
        &self,
        file: &Path,
        start_byte: u32,
        end_byte: u32,
        src_override: Option<&str>,
        overlay: Option<&DirtyOverlay>,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> io::Result<Vec<InlayHintInfo>> {
        self.inlay_hints_with_options(
            file,
            start_byte,
            end_byte,
            src_override,
            overlay,
            false,
            cancel,
        )
    }

    /// Collect viewport inlay hints (type hints + optional call-site parameter-name hints)
    /// inside a single ephemeral `FnInferCtx` pass (zero extra parsing or resident state).
    #[allow(clippy::too_many_arguments)]
    pub fn inlay_hints_with_options(
        &self,
        file: &Path,
        start_byte: u32,
        end_byte: u32,
        src_override: Option<&str>,
        overlay: Option<&DirtyOverlay>,
        include_param_names: bool,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> io::Result<Vec<InlayHintInfo>> {
        self.with_source_and_overlay(
            file,
            src_override,
            overlay,
            |crate_id, file_id, _resolved_path, src, eff_overlay| {
                let Some((from_mod, inline_path, _)) =
                    self.scope_context_at(crate_id, file_id, start_byte, eff_overlay)
                else {
                    return Ok(Vec::new());
                };
                Ok(tier2::collect_viewport_inlay_hints(
                    &self.resolver,
                    eff_overlay,
                    file_id,
                    tier2::Tier2Scope {
                        crate_id,
                        from_mod,
                        inline_path: &inline_path,
                        enclosing_item: None,
                        src,
                    },
                    (start_byte, end_byte),
                    include_param_names,
                    cancel,
                ))
            },
        )
    }

    /// Short 8-hex-char snapshot identifier derived from this immutable `world.ridx` checksum.
    pub fn snapshot_id(&self) -> String {
        self.world.snapshot_id()
    }

    /// Workspace root path recorded in `world.ridx`.
    pub fn workspace_root(&self) -> &str {
        self.world.workspace_root()
    }

    /// Resolve a snapshot-bound `GlobalDefId` directly to its `ResolvedDef` (verifying shard bounds & cfg activity).
    pub fn resolve_def_by_id(&self, id: GlobalDefId) -> Option<ResolvedDef> {
        let mut loc_cache = EphemeralLineCache::default();
        self.resolve_def_by_id_with_overlay(id, None, &mut loc_cache)
    }

    /// Resolve a `GlobalDefId` (disk shard or live `DirtyOverlay`) reusing `loc_cache`.
    pub fn resolve_def_by_id_with_overlay(
        &self,
        id: GlobalDefId,
        overlay: Option<&DirtyOverlay>,
        loc_cache: &mut EphemeralLineCache,
    ) -> Option<ResolvedDef> {
        if is_overlay_def(id.local_def) {
            return self.format_resolved_def(id, overlay, loc_cache);
        }
        let shard = self.cache.get_shard(id.crate_id)?;
        let view = shard.view();
        if id.local_def != crate::module_tree::MOD_ROOT {
            let rec = view.defs().get(id.local_def as usize)?;
            let (cfg_id, _) = view.def_sig(rec);
            if !self.world.is_cfg_active(id.crate_id, cfg_id) {
                return None;
            }
        }
        self.format_resolved_def(id, overlay, loc_cache)
    }

    /// Lazily resolve an inlay hint's type path (`"Point"`, `"std::vec::IntoIter"`) in the scope
    /// of `(file, byte_offset)` — called ONLY on demand from `inlayHint/resolve` so viewport
    /// `textDocument/inlayHint` stays zero-extra-shard-lookup fast!
    pub fn resolve_type_path_at_offset(
        &self,
        file: &Path,
        byte_offset: u32,
        type_path: &str,
        overlay: Option<&DirtyOverlay>,
        loc_cache: &mut EphemeralLineCache,
    ) -> Option<ResolvedDef> {
        let (crate_id, file_id, _) = self.locate_file(file).ok()?;
        let (from_mod, inline_path, enclosing_item) =
            self.scope_context_at(crate_id, file_id, byte_offset, overlay)?;
        let is_global = type_path.starts_with("::");
        let segs: Vec<String> = type_path
            .trim_start_matches("::")
            .split("::")
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .collect();
        if segs.is_empty() {
            return None;
        }
        let ty = TypeExpr::from_path(segs, is_global);
        let defs = self.resolver.resolve_type_expr_with_overlay(
            crate_id,
            from_mod,
            &inline_path,
            enclosing_item,
            &ty,
            0,
            overlay,
        );
        if defs.len() == 1 {
            return self.resolve_def_by_id_with_overlay(defs[0], overlay, loc_cache);
        }
        None
    }

    /// Evict any giant external `CrateModTree` (e.g. `libc`, `windows-sys`) on an O(1) atomic
    /// fast-path after an interactive LSP query completes. Returns `true` if any tree was dropped.
    pub fn evict_huge_external_mod_trees(&self) -> bool {
        self.resolver.evict_huge_external_mod_trees()
    }

    /// Release idle external shard pages (`madvise`/unmap), evict cold module trees, and purge allocator pages back to the OS.
    /// Intentionally retains the minimal `WorldCfgTable` (~2 KiB) so unsaved buffers keep identical
    /// `#[cfg(...)]` evaluation semantics across idle reclaim cycles.
    pub fn advise_idle_cold(&self) {
        self.resolver.evict_cold_mod_trees();
        self.cache.advise_external_cold();
        rsym_parser::release_thread_scratch();
        rsym_store::mimalloc_collect();
    }

    pub fn stats(&self) -> WorldStats {
        let hdr = self.world.header();
        let mem = snapshot();
        WorldStats {
            workspace_root: self.world.workspace_root().to_owned(),
            world_bytes: self.world.byte_len(),
            total_crates: hdr.num_crates,
            ws_crates: hdr.num_ws_crates,
            ws_files: hdr.num_ws_files,
            ws_fns: hdr.num_ws_fns,
            global_impls: hdr.num_global_impls,
            loaded_shards: self.cache.loaded_shard_count(),
            rss_mb: mem.rss_mb(),
            phys_mb: mem.phys_mb(),
        }
    }

    /// Count `(inactive_files, total_files)` across workspace crates under the active Cargo feature/cfg set.
    pub fn count_cfg_inactive_workspace_files(&self) -> (usize, usize) {
        let num_ws = self.world.header().num_ws_crates as usize;
        let mut inactive = 0usize;
        let mut total = 0usize;
        for cid_usize in 0..num_ws {
            let cid = cid_usize as u16;
            let Some(shard) = self.cache.get_shard(cid) else {
                continue;
            };
            let view = shard.view();
            let files = view.files();
            let defs = view.defs();
            let root_active = files
                .first()
                .is_none_or(|rf| self.world.is_cfg_active(cid, (rf.file_flags >> 16) as u16));
            for f in files {
                if (f.file_flags & rsym_store::FILE_FLAG_UNATTACHED) != 0 {
                    continue;
                }
                total += 1;
                let file_cfg_id = (f.file_flags >> 16) as u16;
                if !root_active || !self.world.is_cfg_active(cid, file_cfg_id) {
                    inactive += 1;
                    continue;
                }
                // Transitive check along enclosing `parent_mod_def` chain.
                let mut cur_mod = f.parent_mod_def;
                let mut hops = 0u8;
                let mut mod_inactive = false;
                while cur_mod != u32::MAX && hops < 16 {
                    let Some(mdef) = defs.get(cur_mod as usize) else {
                        break;
                    };
                    let (mdef_cfg_id, _) = view.def_sig(mdef);
                    if !self.world.is_cfg_active(cid, mdef_cfg_id) {
                        mod_inactive = true;
                        break;
                    }
                    if let Some(mf) = files.get(mdef.file_id as usize) {
                        let mf_cfg_id = (mf.file_flags >> 16) as u16;
                        if !self.world.is_cfg_active(cid, mf_cfg_id) {
                            mod_inactive = true;
                            break;
                        }
                        if mf.parent_mod_def == cur_mod {
                            break;
                        }
                        cur_mod = mf.parent_mod_def;
                    } else {
                        break;
                    }
                    hops += 1;
                }
                if mod_inactive {
                    inactive += 1;
                }
            }
        }
        (inactive, total)
    }

    /// Format a block-local item declaration (`struct Opt`, `enum Sub`, `trait`, `type`, `mod`,
    /// `const`, `static`) directly from `SyntaxTree` at its exact `NAME` span.
    fn format_local_item_def(
        &self,
        tree: &SyntaxTree,
        crate_id: u16,
        src: &str,
        resolved_path: &Path,
        item_nid: u32,
        kind: SyntaxKind,
    ) -> Option<ResolvedDef> {
        let name_node = tree.find_child(item_nid, SyntaxKind::NAME)?;
        let tid = tree.first_ident_tok(name_node)?;
        let tok = tree.tokens[tid as usize];
        let name = tree.tok_text(src, tid).to_owned();
        let kind_str = match kind {
            SyntaxKind::STRUCT => "struct",
            SyntaxKind::ENUM => "enum",
            SyntaxKind::UNION => "union",
            SyntaxKind::TRAIT => "trait",
            SyntaxKind::TYPE_ALIAS => "type",
            SyntaxKind::MODULE => "mod",
            SyntaxKind::CONST => "const",
            SyntaxKind::STATIC => "static",
            SyntaxKind::VARIANT => "variant",
            SyntaxKind::FN => "fn",
            SyntaxKind::RECORD_FIELD => "field",
            _ => return None,
        };
        let item_node = &tree.nodes[item_nid as usize];
        let raw_sig = src
            .get(item_node.byte_start as usize..(item_node.byte_end as usize).min(src.len()))
            .unwrap_or("")
            .split('{')
            .next()
            .unwrap_or("")
            .trim();
        let sig = clean_sig_attrs(raw_sig);
        Some(self.format_local_span_def(
            crate_id,
            resolved_path,
            src,
            tok.byte_start,
            tok.byte_end.saturating_sub(tok.byte_start),
            u32::MAX - 2,
            name,
            kind_str,
            sig,
            "local".to_owned(),
        ))
    }

    /// Resolve `LocalEnum::Variant` or `LocalType::assoc_item` when `item_nid` is a block-local
    /// `enum` / `struct` / `union` declared inside an enclosing function/block body.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn resolve_local_type_member_nid(
        &self,
        tree: &SyntaxTree,
        src: &str,
        byte_offset: u32,
        item_nid: u32,
        item_kind: SyntaxKind,
        type_name: &str,
        member_name: &str,
    ) -> Option<(u32, SyntaxKind)> {
        let clean_member = crate::sig::strip_raw_ident(member_name);
        if item_kind == SyntaxKind::ENUM
            && let Some(vl) = tree.find_child(item_nid, SyntaxKind::VARIANT_LIST)
        {
            for v in tree.child_nodes(vl) {
                if tree.nodes[v as usize].kind == SyntaxKind::VARIANT
                    && let Some(nn) = tree.find_child(v, SyntaxKind::NAME)
                    && let Some(tid) = tree.first_ident_tok(nn)
                    && crate::sig::strip_raw_ident(tree.tok_text(src, tid)) == clean_member
                {
                    return Some((v, SyntaxKind::VARIANT));
                }
            }
        }
        // Scan enclosing `STMT_LIST` blocks down to (and stopping at) `item_nid`'s own declaring
        // `STMT_LIST` so an inner shadowed `struct X;` never binds to an outer block's `impl X`!
        let item_stmt_list = tree
            .ancestors(item_nid)
            .into_iter()
            .find(|&a| tree.nodes[a as usize].kind == SyntaxKind::STMT_LIST);
        let tok_id = tree.find_token_at(byte_offset)?;
        for anc in tree.ancestors(tree.tokens[tok_id as usize].parent) {
            let ak = tree.nodes[anc as usize].kind;
            if ak == SyntaxKind::MODULE {
                break;
            }
            if ak != SyntaxKind::STMT_LIST {
                continue;
            }
            for ch in tree.child_nodes(anc) {
                if tree.nodes[ch as usize].kind != SyntaxKind::IMPL {
                    continue;
                }
                let imp_txt = tree.node_text(src, ch);
                let imp_hdr_str = imp_txt.split('{').next().unwrap_or(imp_txt);
                let hdr = parse_impl_header(imp_hdr_str);
                if hdr.self_type_head != type_name {
                    continue;
                }
                if let Some(ail) = tree.find_child(ch, SyntaxKind::ASSOC_ITEM_LIST) {
                    for item in tree.child_nodes(ail) {
                        let ik = tree.nodes[item as usize].kind;
                        if matches!(
                            ik,
                            SyntaxKind::FN | SyntaxKind::CONST | SyntaxKind::TYPE_ALIAS
                        ) && let Some(nn) = tree.find_child(item, SyntaxKind::NAME)
                            && let Some(tid) = tree.first_ident_tok(nn)
                            && crate::sig::strip_raw_ident(tree.tok_text(src, tid)) == clean_member
                        {
                            return Some((item, ik));
                        }
                    }
                }
            }
            if item_stmt_list == Some(anc) {
                break;
            }
        }
        None
    }

    pub(crate) fn format_generic_param_def(
        &self,
        crate_id: u16,
        resolved_path: &Path,
        src: &str,
        gp: &GenericParamResolution,
    ) -> ResolvedDef {
        let module_path = if gp.owner_name.is_empty() {
            "crate".to_owned()
        } else {
            format!("crate::{}", gp.owner_name)
        };
        self.format_local_span_def(
            crate_id,
            resolved_path,
            src,
            gp.decl_start,
            gp.decl_len,
            u32::MAX - 1,
            gp.name.clone(),
            "type_param",
            gp.display_sig.clone(),
            module_path,
        )
    }

    /// Format a resolved tuple-struct field (`pair.0` -> `G:11:16-23`, `pub 0: i32`) anchored on
    /// the exact tuple field token span inside `pub struct Pair(pub i32, pub u8)`.
    fn format_tuple_field_def(
        &self,
        adt_def: GlobalDefId,
        field_idx: usize,
        is_pub: bool,
        fty: &TypeExpr,
        overlay: Option<&DirtyOverlay>,
        loc_cache: &mut EphemeralLineCache,
    ) -> Option<ResolvedDef> {
        let adt_rd = self.format_resolved_def(adt_def, overlay, loc_cache)?;
        let (span_start, span_len, decl_is_pub) = loc_cache
            .get_or_load(&adt_rd.location.file)
            .and_then(|(text, _)| {
                find_tuple_field_span_in_decl(
                    text,
                    adt_rd.location.byte_start,
                    adt_rd
                        .location
                        .byte_start
                        .saturating_add(adt_rd.location.byte_len),
                    field_idx,
                )
            })
            .unwrap_or((adt_rd.location.byte_start, adt_rd.location.byte_len, is_pub));
        let eff_pub = decl_is_pub || is_pub;
        let loc = loc_cache.format_location(&adt_rd.location.file, span_start, span_len);
        let module_path = if adt_rd.module_path == "crate" || adt_rd.module_path.is_empty() {
            adt_rd.name.clone()
        } else {
            format!("{}::{}", adt_rd.module_path, adt_rd.name)
        };
        let vis_prefix = if eff_pub { "pub " } else { "" };
        Some(ResolvedDef {
            crate_name: adt_rd.crate_name,
            crate_id: adt_rd.crate_id,
            local_def: u32::MAX - 2,
            name: field_idx.to_string(),
            kind: "field".to_owned(),
            visibility: if eff_pub { "pub" } else { "private" }.to_owned(),
            signature: format!("{vis_prefix}{field_idx}: {}", fty.display_string()),
            module_path,
            location: loc,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn format_local_def(
        &self,
        crate_id: u16,
        resolved_path: &Path,
        src: &str,
        name: &str,
        decl_start: u32,
        decl_len: u32,
        ty_display: Option<&str>,
    ) -> ResolvedDef {
        let is_literal_tok = name.starts_with(['"', '\''])
            || name.starts_with(['b', 'c', 'r'])
                && name
                    .as_bytes()
                    .get(1)
                    .is_some_and(|&b| matches!(b, b'"' | b'\'' | b'#' | b'r'))
            || name.as_bytes().first().is_some_and(u8::is_ascii_digit);
        let signature = match ty_display {
            Some(t) if is_literal_tok => t.to_owned(),
            Some(t) => format!("let {name}: {t}"),
            None => format!("let {name}"),
        };
        self.format_local_span_def(
            crate_id,
            resolved_path,
            src,
            decl_start,
            decl_len,
            u32::MAX - 1,
            name.to_owned(),
            "local",
            signature,
            "local".to_owned(),
        )
    }

    /// Like `format_resolved_def`, but redirects out-of-line `mod foo;` definitions (and crate
    /// roots) to the target module `.rs` file for `textDocument/definition`, while keeping
    /// `textDocument/declaration`, `references`, and `hover` anchored on `mod foo;`.
    pub(crate) fn format_resolved_def_for_goto(
        &self,
        id: GlobalDefId,
        overlay: Option<&DirtyOverlay>,
        loc_cache: &mut EphemeralLineCache,
    ) -> Option<ResolvedDef> {
        let mut rd = self.format_resolved_def(id, overlay, loc_cache)?;
        let file_byte_len = |file_path: &str, cache: &mut EphemeralLineCache| -> u32 {
            if let Some((text, _)) = cache.get_or_load(file_path) {
                text.len().min(u32::MAX as usize) as u32
            } else {
                fs::metadata(file_path)
                    .map(|m| m.len().min(u32::MAX as u64) as u32)
                    .unwrap_or(0)
            }
        };

        if id.local_def == crate::module_tree::MOD_ROOT {
            let len = file_byte_len(&rd.location.file, loc_cache);
            if len > 0 {
                rd.location = loc_cache.format_location(&rd.location.file, 0, len);
            }
            return Some(rd);
        }

        let outline_mod_shard_id: Option<u32> = if is_overlay_def(id.local_def) {
            overlay
                .and_then(|ov| ov.get_def(id))
                .and_then(|(of, odef)| {
                    if odef.kind != DefKind::Module || !odef.is_outline_mod {
                        return None;
                    }
                    let mt = self.resolver.get_mod_tree(id.crate_id)?;
                    let shard = self.cache.get_shard(id.crate_id)?;
                    let sdefs = shard.view().defs();
                    let mut parent_mod = of.owning_mod;
                    for seg in &odef.inline_mod_path {
                        parent_mod = mt.mod_item_defs(parent_mod, seg.as_str()).and_then(|v| {
                            v.iter().copied().find(|&d| {
                                sdefs
                                    .get(d as usize)
                                    .is_some_and(|r| unpack_kind(r.kind_flags) == DefKind::Module)
                            })
                        })?;
                    }
                    let target_name = crate::sig::strip_raw_ident(&odef.name);
                    mt.mod_item_defs(parent_mod, target_name).and_then(|v| {
                        v.iter().copied().find(|&d| {
                            sdefs
                                .get(d as usize)
                                .is_some_and(|r| unpack_kind(r.kind_flags) == DefKind::Module)
                        })
                    })
                })
        } else {
            self.cache.get_shard(id.crate_id).and_then(|shard| {
                let rec = shard.view().defs().get(id.local_def as usize)?;
                (unpack_kind(rec.kind_flags) == DefKind::Module
                    && (rec.kind_flags & DEF_FLAG_OUTLINE_MOD) != 0)
                    .then_some(id.local_def)
            })
        };

        if let Some(mod_id) = outline_mod_shard_id
            && let Some(mt) = self.resolver.get_mod_tree(id.crate_id)
            && let Some(&child_fid) = mt.mod_to_file.get(&mod_id)
            && let Some(shard) = self.cache.get_shard(id.crate_id)
        {
            let target_path = shard.view().file_path(child_fid);
            if !target_path.is_empty() {
                let len = file_byte_len(target_path, loc_cache);
                rd.location = loc_cache.format_location(target_path, 0, len);
                return Some(rd);
            }
        }

        // Narrow macro-wrapped `DefRecord` spans (`cfg_*! { ... }`, `feature! { ... }`,
        // `doc! { ... }`, `pin_project! { ... }`) AND `macro_rules!` defs (whose `span_start`
        // may begin on leading `#[macro_export]`/`#[cfg]` attrs) to the exact declared identifier
        // token inside `src[span_start..span_end]`, so Go-to-Def lands on the exact item line
        // rather than the outer macro invocation line!
        if !is_overlay_def(id.local_def)
            && let Some(shard) = self.cache.get_shard(id.crate_id)
        {
            let view = shard.view();
            if let Some(rec) = view.defs().get(id.local_def as usize) {
                let kind = unpack_kind(rec.kind_flags);
                if kind != DefKind::Impl {
                    let target_file = rd.location.file.clone();
                    if let Some((src_arc, _)) = loc_cache.get_or_load(&target_file) {
                        let src_arc = Arc::clone(src_arc);
                        if let Some((ns, nl)) =
                            find_macro_wrapped_def_name_span(rec, &view, &src_arc)
                        {
                            rd.location = loc_cache.format_location(&target_file, ns, nl);
                        } else if kind == DefKind::Module
                            && (rec.kind_flags & DEF_FLAG_OUTLINE_MOD) == 0
                            && let Some((ns, nl)) = find_def_name_span(
                                &src_arc,
                                rec.span_start,
                                rec.span_start.saturating_add(rec.span_len),
                                DefKind::Module,
                                view.def_name(rec),
                            )
                        {
                            rd.location = loc_cache.format_location(&target_file, ns, nl);
                        }
                    }
                }
            }
        }
        Some(rd)
    }

    pub(crate) fn format_resolved_def(
        &self,
        id: GlobalDefId,
        overlay: Option<&DirtyOverlay>,
        loc_cache: &mut EphemeralLineCache,
    ) -> Option<ResolvedDef> {
        if is_overlay_def(id.local_def) {
            let ov = overlay?;
            let (of, odef) = ov.get_def(id)?;
            return Some(of.to_resolved_def(odef));
        }
        let shard = self.cache.get_shard(id.crate_id)?;
        let view = shard.view();
        if id.local_def == crate::module_tree::MOD_ROOT {
            let root_fid = self
                .world
                .crates()
                .get(id.crate_id as usize)
                .map(|c| c.root_file_idx)
                .unwrap_or(0);
            let file_path = view.file_path(root_fid);
            if file_path.is_empty() {
                return None;
            }
            let cname = self.world.crate_name(id.crate_id).to_owned();
            return Some(ResolvedDef {
                crate_name: cname.clone(),
                crate_id: id.crate_id,
                local_def: id.local_def,
                name: cname.clone(),
                kind: "crate".to_owned(),
                visibility: "pub".to_owned(),
                signature: format!("extern crate {cname}"),
                module_path: "crate".to_owned(),
                location: loc_cache.format_location(file_path, 0, 0),
            });
        }
        let rec = view.defs().get(id.local_def as usize)?;
        let kind = unpack_kind(rec.kind_flags);
        let vis = unpack_vis(rec.kind_flags);
        let (_, sig) = view.def_sig(rec);
        let file_path = view.file_path(rec.file_id);
        let owner_mod = Resolver::def_owner_mod_fast(&view, id.local_def);

        Some(ResolvedDef {
            crate_name: self.world.crate_name(id.crate_id).to_owned(),
            crate_id: id.crate_id,
            local_def: id.local_def,
            name: view.def_name(rec).to_owned(),
            kind: kind.as_str().to_owned(),
            visibility: vis.as_str().to_owned(),
            signature: sig.to_owned(),
            module_path: Resolver::module_path_fast(&view, owner_mod),
            location: loc_cache.format_location(file_path, rec.span_start, rec.span_len),
        })
    }

    /// Match a user-provided file path (relative, absolute, or symlinked) to `(crate_id, file_id, disk_path)`.
    ///
    /// Uses a lazily built `O(1)` snapshot-level normalized-path index over `world.ws_files()` so
    /// large monorepos avoid linear scans and avoid repeated `fs::canonicalize` syscalls on exact hits,
    /// while preserving multi-target crate ranking and symlink fallback semantics.
    pub(crate) fn locate_file(&self, file: &Path) -> io::Result<(u16, u16, PathBuf)> {
        let ws_root = self.world.workspace_root();
        let file_index = self
            .ws_file_index
            .get_or_init(|| WsFilePathIndex::build(&self.world));
        let ws_files = self.world.ws_files();

        // Build lexical candidates FIRST (zero filesystem syscalls!).
        let mut fast_cands: Vec<PathBuf> = Vec::with_capacity(4);
        fast_cands.push(file.to_path_buf());
        let norm_in = normalize_path_lexical(file);
        if norm_in != file {
            fast_cands.push(norm_in);
        }
        if file.is_relative() && !ws_root.is_empty() {
            let joined = normalize_path_lexical(&Path::new(ws_root).join(file));
            if !fast_cands.contains(&joined) {
                fast_cands.push(joined);
            }
            if let Some(ref croot) = file_index.canon_ws_root {
                let cjoined = normalize_path_lexical(&croot.join(file));
                if !fast_cands.contains(&cjoined) {
                    fast_cands.push(cjoined);
                }
            }
        }

        let mut ws_candidates: Vec<(u16, u32, PathBuf)> = Vec::new();
        let mut seen_ws_idx: Vec<u32> = Vec::new();
        let collect_exact_from_cands =
            |cands: &[PathBuf],
             ws_candidates: &mut Vec<(u16, u32, PathBuf)>,
             seen_ws_idx: &mut Vec<u32>| {
                for cand in cands {
                    let cand_s = cand.to_string_lossy();
                    let h = hash64_str(cand_s.as_ref());
                    let Some(indices) = file_index.by_norm_path.get(&h) else {
                        continue;
                    };
                    for &wf_idx in indices {
                        if seen_ws_idx.contains(&wf_idx) {
                            continue;
                        }
                        let Some(wf) = ws_files.get(wf_idx as usize) else {
                            continue;
                        };
                        let stored = self.world.str_at(wf.path_off);
                        let stored_path = Path::new(stored);
                        let exact_match = stored == cand_s.as_ref()
                            || normalize_path_lexical(stored_path) == *cand
                            || (stored_path.is_relative()
                                && !ws_root.is_empty()
                                && (normalize_path_lexical(&Path::new(ws_root).join(stored_path))
                                    == *cand
                                    || file_index.canon_ws_root.as_ref().is_some_and(|croot| {
                                        normalize_path_lexical(&croot.join(stored_path)) == *cand
                                    })))
                            || (!ws_root.is_empty()
                                && file_index.canon_ws_root.as_ref().is_some_and(|croot| {
                                    let ns = normalize_path_lexical(stored_path);
                                    ns.strip_prefix(ws_root).ok().is_some_and(|rel| {
                                        normalize_path_lexical(&croot.join(rel)) == *cand
                                    }) || ns.strip_prefix(croot).ok().is_some_and(|rel| {
                                        normalize_path_lexical(&Path::new(ws_root).join(rel))
                                            == *cand
                                    })
                                }));
                        if exact_match {
                            seen_ws_idx.push(wf_idx);
                            let disk = if stored_path.is_relative() && !ws_root.is_empty() {
                                Path::new(ws_root).join(stored_path)
                            } else {
                                PathBuf::from(stored)
                            };
                            ws_candidates.push((wf.crate_id, wf.path_off, disk));
                        }
                    }
                }
            };

        // Fast path 1a: O(1) lexical normalized path hit (zero `fs::canonicalize` syscalls!).
        collect_exact_from_cands(&fast_cands, &mut ws_candidates, &mut seen_ws_idx);

        // Only canonicalize `file` when lexical lookup missed (e.g. symlinked parent dir or external/sysroot file).
        let mut candidates = fast_cands;
        if ws_candidates.is_empty() {
            if let Ok(canon) = fs::canonicalize(file).map(strip_windows_verbatim)
                && !candidates.contains(&canon)
            {
                candidates.push(canon);
            }
            if file.is_relative()
                && !ws_root.is_empty()
                && let Ok(canon) =
                    fs::canonicalize(Path::new(ws_root).join(file)).map(strip_windows_verbatim)
                && !candidates.contains(&canon)
            {
                candidates.push(canon);
            }
            collect_exact_from_cands(&candidates, &mut ws_candidates, &mut seen_ws_idx);
        }

        let target_file_name = file.file_name();
        let cand_strs: Vec<String> = candidates
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect();

        // Helper matching a stored path string against our candidates (exact first, then canonicalized).
        let matches_stored = |stored: &str| -> Option<PathBuf> {
            if cand_strs.iter().any(|c| c == stored) {
                return Some(PathBuf::from(stored));
            }
            let stored_path = Path::new(stored);
            if stored_path.file_name() == target_file_name
                && let Ok(sc) = fs::canonicalize(stored_path).map(strip_windows_verbatim)
                && candidates.iter().any(|c| c == &sc)
            {
                return Some(sc);
            }
            // Handle relative stored path joined with ws_root
            if stored_path.is_relative()
                && !ws_root.is_empty()
                && stored_path.file_name() == target_file_name
            {
                let joined = Path::new(ws_root).join(stored_path);
                if candidates.iter().any(|c| c == &joined) {
                    return Some(joined);
                }
                if let Ok(sc) = fs::canonicalize(&joined).map(strip_windows_verbatim)
                    && candidates.iter().any(|c| c == &sc)
                {
                    return Some(sc);
                }
            }
            None
        };

        // Fast path 1b: Symlink fallback restricted ONLY to workspace files sharing the same basename.
        if ws_candidates.is_empty()
            && let Some(fname) = target_file_name
            && let Some(same_name_indices) = file_index
                .by_file_name
                .get(&hash64_str(fname.to_string_lossy().as_ref()))
        {
            for &wf_idx in same_name_indices {
                let Some(wf) = ws_files.get(wf_idx as usize) else {
                    continue;
                };
                let stored = self.world.str_at(wf.path_off);
                if let Some(disk_path) = matches_stored(stored) {
                    ws_candidates.push((wf.crate_id, wf.path_off, disk_path));
                }
            }
        }

        if ws_candidates.len() == 1 {
            let (cid, path_off, disk_path) = ws_candidates.pop().unwrap();
            let stored = self.world.str_at(path_off);
            if let Some(shard) = self.cache.get_shard(cid) {
                let view = shard.view();
                for (fid, sf) in view.files().iter().enumerate() {
                    let sfp = view.str_at(sf.path_off);
                    if sfp == stored || matches_stored(sfp).is_some() {
                        return Ok((cid, fid as u16, disk_path));
                    }
                }
            }
        } else if ws_candidates.len() > 1 {
            let mut best_ws_match: Option<(u8, u16, u16, PathBuf)> = None;
            for (cid, path_off, disk_path) in ws_candidates {
                let stored = self.world.str_at(path_off);
                if let Some(shard) = self.cache.get_shard(cid) {
                    let view = shard.view();
                    for (fid, sf) in view.files().iter().enumerate() {
                        let sfp = view.str_at(sf.path_off);
                        if sfp == stored || matches_stored(sfp).is_some() {
                            let fid_u16 = fid as u16;
                            let is_root = fid == 0;
                            let is_active = self
                                .resolver
                                .get_mod_tree(cid)
                                .is_none_or(|mt| mt.is_file_active(fid_u16));
                            let prio: u8 = match (is_root, is_active) {
                                (true, true) => 3,
                                (true, false) => 2,
                                (false, true) => 1,
                                (false, false) => 0,
                            };
                            if prio == 3 {
                                return Ok((cid, fid_u16, disk_path));
                            }
                            if best_ws_match
                                .as_ref()
                                .is_none_or(|&(bp, _, _, _)| prio > bp)
                            {
                                best_ws_match = Some((prio, cid, fid_u16, disk_path));
                            }
                            break;
                        }
                    }
                }
            }
            if let Some((_, cid, fid, disk_path)) = best_ws_match {
                return Ok((cid, fid, disk_path));
            }
        }

        // Path 2: Check crates whose `root_path_off` directory is a prefix of any candidate path
        // (covers external deps, sysroot files, or shards without ws_files entries).
        // `c.root_path_off` is ALREADY the crate's root directory (never call `.parent()` on it,
        // which would strip back to `~/.cargo/registry/src/<idx>/` and match every dependency!).
        let mut prefix_crates: Vec<(usize, u16)> = Vec::new();
        let mut ws_fallback_crates: Vec<u16> = Vec::new();
        for c in self.world.crates() {
            let root = self.world.str_at(c.root_path_off);
            if root.is_empty() {
                if c.is_workspace != 0 {
                    ws_fallback_crates.push(c.crate_id);
                }
                continue;
            }
            let root_dir = Path::new(root);
            let under_root = candidates.iter().any(|cand| cand.starts_with(root_dir))
                || fs::canonicalize(root_dir)
                    .map(strip_windows_verbatim)
                    .ok()
                    .is_some_and(|rc| candidates.iter().any(|cand| cand.starts_with(&rc)));
            if under_root {
                prefix_crates.push((root.len(), c.crate_id));
            } else if c.is_workspace != 0 {
                ws_fallback_crates.push(c.crate_id);
            }
        }
        // Prefer deepest (longest) matching crate root directory first.
        rsym_store::sort_unstable_by_cmp(&mut prefix_crates, |a, b| {
            b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1))
        });

        for cid in prefix_crates
            .into_iter()
            .map(|(_, id)| id)
            .chain(ws_fallback_crates)
        {
            let Some(shard) = self.cache.get_shard(cid) else {
                continue;
            };
            let view = shard.view();
            for (fid, sf) in view.files().iter().enumerate() {
                let sfp = view.str_at(sf.path_off);
                if let Some(disk_path) = matches_stored(sfp) {
                    return Ok((cid, fid as u16, disk_path));
                }
            }
        }

        Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("file `{}` is not indexed in world.ridx", file.display()),
        ))
    }
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn collect_non_trivia_tokens(src: &str, base_offset: u32) -> Vec<(SyntaxKind, String, u32, u32)> {
    let lexed = LexedStr::new(Edition::Edition2024, src);
    let mut toks = Vec::with_capacity(lexed.len() / 2);
    for i in 0..lexed.len() {
        let kind = lexed.kind(i);
        if kind.is_trivia()
            || matches!(
                kind,
                SyntaxKind::OUTER_DOC_COMMENT
                    | SyntaxKind::INNER_DOC_COMMENT
                    | SyntaxKind::EOF
                    | SyntaxKind::SHEBANG
                    | SyntaxKind::FRONTMATTER
            )
        {
            continue;
        }
        let text = lexed.text(i);
        let r = lexed.text_range(i);
        let clean = if kind == SyntaxKind::IDENT {
            text.strip_prefix("r#").unwrap_or(text)
        } else {
            text
        };
        toks.push((
            kind,
            clean.to_owned(),
            base_offset + r.start as u32,
            base_offset + r.end as u32,
        ));
    }
    toks
}

fn find_matching_rparen(toks: &[(SyntaxKind, String, u32, u32)], open_idx: usize) -> Option<usize> {
    crate::text_scan::find_matching_tok_idx(
        toks,
        open_idx,
        |t| t.0,
        SyntaxKind::L_PAREN,
        SyntaxKind::R_PAREN,
    )
}

/// Collect byte ranges `[span_start, span_end)` of all `DefKind::Fn` items in `file_id`.
/// Used to exclude function-body-local recovered `impl`/`macro_rules!` defs from file outlines
/// so indexed outlines match `OverlayFile` (skeleton) outlines 1:1.
fn collect_fn_body_spans_in_file(defs: &[rsym_store::DefRecord], file_id: u16) -> Vec<(u32, u32)> {
    let mut spans = Vec::new();
    for d in defs {
        if d.file_id == file_id && d.span_len > 0 && unpack_kind(d.kind_flags) == DefKind::Fn {
            spans.push((d.span_start, d.span_start.saturating_add(d.span_len)));
        }
    }
    spans
}

#[inline]
fn is_inside_fn_body(span_start: u32, fn_spans: &[(u32, u32)]) -> bool {
    fn_spans
        .iter()
        .any(|&(s, e)| span_start > s && span_start < e)
}

fn find_matching_delim(s: &str, open_idx: usize, open_b: u8, close_b: u8) -> Option<usize> {
    crate::text_scan::find_matching_delim_byte(
        s.as_bytes(),
        open_idx,
        open_b,
        close_b,
        false,
        false,
        usize::MAX,
    )
}

fn split_top_level_csv(s: &str) -> Vec<&str> {
    crate::text_scan::split_top_level_byte(
        s,
        b',',
        crate::text_scan::TopLevelScanOpts {
            track_angles: true,
            omit_blank_tail: true,
            ..Default::default()
        },
    )
}

fn strip_vis_prefix(s: &str) -> &str {
    let s = s.trim_start();
    if let Some(rest) = s.strip_prefix("pub") {
        let r = rest.trim_start();
        if let Some(after_p) = r.strip_prefix('(')
            && let Some(close) = after_p.find(')')
        {
            return after_p[close + 1..].trim_start();
        }
        if rest.starts_with(char::is_whitespace) {
            return r;
        }
    }
    s
}

fn node_child_tokens(tree: &SyntaxTree, nid: u32) -> impl Iterator<Item = u32> + '_ {
    tree.nodes[nid as usize]
        .children
        .iter()
        .filter_map(|&c| match c {
            Child::Tok(tid) => Some(tid),
            Child::Node(_) => None,
        })
}

/// Boundary-aware token lookup for keyword, lifetime/label, and operator navigation (`match|`,
/// `return|;`, `'a|>`, `'a'..|`, `Struct?|;`, `MyFut.await|;`): prefers an adjacent
/// keyword/lifetime/operator token touching `byte_offset` on the left when `byte_offset` sits
/// at whitespace or trailing delimiter punctuation.
fn find_nav_token_at(tree: &SyntaxTree, offset: u32) -> Option<u32> {
    let is_nav_tok = |ti: usize| {
        let tok = tree.tokens[ti];
        let k = tok.kind;
        if matches!(k, SyntaxKind::L_ANGLE | SyntaxKind::R_ANGLE) {
            return tok.parent != u32::MAX
                && tree.nodes[tok.parent as usize].kind == SyntaxKind::BIN_EXPR;
        }
        matches!(
            k,
            SyntaxKind::RETURN_KW
                | SyntaxKind::BREAK_KW
                | SyntaxKind::CONTINUE_KW
                | SyntaxKind::FOR_KW
                | SyntaxKind::FN_KW
                | SyntaxKind::MATCH_KW
                | SyntaxKind::IF_KW
                | SyntaxKind::ELSE_KW
                | SyntaxKind::FAT_ARROW
                | SyntaxKind::LIFETIME_IDENT
                | SyntaxKind::DOT2
                | SyntaxKind::DOT2EQ
                | SyntaxKind::QUESTION
                | SyntaxKind::AWAIT_KW
                | SyntaxKind::L_BRACK
                | SyntaxKind::R_BRACK
                | SyntaxKind::STAR
                | SyntaxKind::PLUS
                | SyntaxKind::MINUS
                | SyntaxKind::SLASH
                | SyntaxKind::PERCENT
                | SyntaxKind::AMP
                | SyntaxKind::PIPE
                | SyntaxKind::CARET
                | SyntaxKind::SHL
                | SyntaxKind::SHR
                | SyntaxKind::BANG
                | SyntaxKind::EQ2
                | SyntaxKind::NEQ
                | SyntaxKind::LTEQ
                | SyntaxKind::GTEQ
                | SyntaxKind::PLUSEQ
                | SyntaxKind::MINUSEQ
                | SyntaxKind::STAREQ
                | SyntaxKind::SLASHEQ
                | SyntaxKind::PERCENTEQ
                | SyntaxKind::AMPEQ
                | SyntaxKind::PIPEEQ
                | SyntaxKind::CARETEQ
                | SyntaxKind::SHLEQ
                | SyntaxKind::SHREQ
        )
    };
    if tree.tokens.is_empty() {
        return None;
    }
    let idx = tree.tokens.partition_point(|t| t.byte_end <= offset);
    if let Some(tok) = tree.tokens.get(idx)
        && tok.byte_start <= offset
        && offset < tok.byte_end
    {
        if is_nav_tok(idx) {
            return Some(idx as u32);
        }
        if idx > 0 {
            let prev = tree.tokens[idx - 1];
            if prev.byte_end == offset && is_nav_tok(idx - 1) {
                return Some((idx - 1) as u32);
            }
        }
        return Some(idx as u32);
    }
    if idx > 0 {
        let prev = tree.tokens[idx - 1];
        if prev.byte_end == offset && is_nav_tok(idx - 1) {
            return Some((idx - 1) as u32);
        }
    }
    tree.find_token_at(offset)
}

fn type_expr_is_known(ty: &TypeExpr) -> bool {
    ty.is_impl_trait
        || ty.is_dyn_trait
        || ty
            .head_name()
            .is_some_and(|h| !h.is_empty() && h != "_" && h != "{unknown}")
}

fn is_rust_primitive_name(name: &str) -> bool {
    crate::std_tables::is_named_prim(name)
}

fn is_cursor_in_pure_type_pos(tree: &SyntaxTree, byte_offset: u32) -> bool {
    let Some(tid) = tree.find_token_at(byte_offset) else {
        return false;
    };
    let ancs = tree.ancestors(tree.tokens[tid as usize].parent);
    let Some(ps_pos) = ancs
        .iter()
        .position(|&a| tree.nodes[a as usize].kind == SyntaxKind::PATH_SEGMENT)
    else {
        return false;
    };
    let Some(&path_nid) = ancs.get(ps_pos + 1) else {
        return false;
    };
    if tree.nodes[path_nid as usize].kind != SyntaxKind::PATH {
        return false;
    }
    ancs.get(ps_pos + 2)
        .is_some_and(|&p| tree.nodes[p as usize].kind == SyntaxKind::PATH_TYPE)
}

fn next_path_segment_after_cursor(
    tree: &SyntaxTree,
    src: &str,
    byte_offset: u32,
) -> Option<String> {
    let tid = tree.find_token_at(byte_offset)?;
    let ancs = tree.ancestors(tree.tokens[tid as usize].parent);
    let ps_pos = ancs
        .iter()
        .position(|&a| tree.nodes[a as usize].kind == SyntaxKind::PATH_SEGMENT)?;
    let &path_nid = ancs.get(ps_pos + 1)?;
    let &parent_path = ancs.get(ps_pos + 2)?;
    if tree.nodes[path_nid as usize].kind != SyntaxKind::PATH
        || tree.nodes[parent_path as usize].kind != SyntaxKind::PATH
    {
        return None;
    }
    let next_ps = tree.find_child(parent_path, SyntaxKind::PATH_SEGMENT)?;
    let nr = tree.find_child(next_ps, SyntaxKind::NAME_REF)?;
    let nt = tree.first_ident_tok(nr)?;
    Some(crate::sig::strip_raw_ident(tree.tok_text(src, nt)).to_owned())
}

/// True iff the local binding declared at `decl_start` sits inside a function or closure `PARAM`
/// (as opposed to a `let`, `for`, `if let`, or `match` binding).
fn is_param_binding_decl(tree: &SyntaxTree, decl_start: u32) -> bool {
    let Some(tid) = tree.find_token_at(decl_start) else {
        return false;
    };
    let ancestors = tree.ancestors(tree.tokens[tid as usize].parent);
    for &anc in &ancestors {
        let k = tree.nodes[anc as usize].kind;
        if k == SyntaxKind::PARAM {
            return true;
        }
        if matches!(
            k,
            SyntaxKind::LET_STMT
                | SyntaxKind::FOR_EXPR
                | SyntaxKind::MATCH_ARM
                | SyntaxKind::LET_EXPR
                | SyntaxKind::FN
        ) {
            return false;
        }
    }
    false
}

/// True iff the token at `byte_offset` lies in a syntactic type position (`PATH_TYPE`, `RET_TYPE`,
/// `GENERIC_ARG_LIST`, `TYPE_ARG`, `RECORD_FIELD`, `TUPLE_FIELD`, `TYPE_ALIAS`, `IMPL`).
fn is_type_position_token(tree: &SyntaxTree, byte_offset: u32) -> bool {
    let Some(tid) = tree.find_token_at(byte_offset) else {
        return false;
    };
    tree.ancestors(tree.tokens[tid as usize].parent)
        .iter()
        .any(|&a| {
            matches!(
                tree.nodes[a as usize].kind,
                SyntaxKind::PATH_TYPE
                    | SyntaxKind::RET_TYPE
                    | SyntaxKind::TYPE_ARG
                    | SyntaxKind::GENERIC_ARG_LIST
                    | SyntaxKind::TUPLE_FIELD
            )
        })
}
