//! Full Rust cross-crate name, re-export, glob, prelude, `Self`, and associated-item resolver.

mod cfg_overlay;
mod traits_assoc;
mod types;
mod walk;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use rsym_store::{
    DEF_FLAG_HAS_SELF_PARAM, DefKind, MmapWorld, PARAM_COUNT_UNKNOWN, SHARD_KIND_EXTERNAL,
    ShardCache, Visibility, unpack_kind, unpack_vis,
};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::module_tree::{CrateModTree, MOD_ROOT};
use crate::overlay::{DirtyOverlay, is_overlay_def};
use crate::sig::{TypeExpr, parse_impl_header, parse_type_alias_target, strip_raw_ident};
use crate::types::{DeepRetryStats, GlobalDefId};

/// Minimal exact `rustc --print cfg` + workspace per-crate resolved features captured for this
/// `NavEngine`'s own index signature, shared by `NavEngine` and `Resolver` for dirty-overlay
/// `#[cfg(...)]` evaluation and retained across idle reclaim (~2 KiB) for semantic consistency.
pub(crate) struct WorldCfgTable {
    base: rsym_cfg::CfgOptions,
    ws_crate_features: FxHashMap<u16, Vec<String>>,
}

impl WorldCfgTable {
    pub(crate) fn eval_for_crate(&self, crate_id: u16, expr: &str) -> bool {
        if let Some(feats) = self.ws_crate_features.get(&crate_id) {
            self.base.eval_str_with_extra_features(expr, feats, true)
        } else {
            self.base.eval_str_with_extra_features(expr, &[], false)
        }
    }
}

/// Lightweight uniform summary of either a shard `DefRecord` or a live `OverlayDef`.
#[derive(Clone, Debug)]
pub(crate) struct DefSummary {
    pub kind: DefKind,
    pub vis: Visibility,
    pub name: String,
    pub signature: String,
    pub owner_mod: u32,
    pub parent_def: Option<GlobalDefId>,
    pub has_self_param: bool,
    pub param_count: Option<u8>,
}

const MAX_RESOLVE_DEPTH: u8 = 16;
const MAX_DEEP_REEXPORT_DEPTH: u8 = 32;
const MAX_GLOB_DEPTH: u8 = 4;
const MAX_RESOLVE_STEPS: u32 = 1_500;
/// Cap on extra search steps allowed during a deep cross-crate re-export retry (within the shared `MAX_RESOLVE_STEPS` budget).
const MAX_DEEP_REEXPORT_RETRY_STEPS: u32 = 500;

/// Stack-scoped cycle detector, negative-result memoizer, and step budget for one resolution query.
/// Eliminates exponential blowup on cyclic or diamond glob re-export graphs (`step_module <-> follow_glob_import`).
/// `depth_cut_keys` records only keys whose empty result was affected by `depth_hit` (zero heap
/// allocation on normal queries); if a deep cross-crate re-export retry triggers, only those keys
/// are evicted from `visited_empty` while all unconditionally empty branches remain memoized.
#[derive(Clone, Copy)]
pub(crate) struct ResolveScope<'a> {
    pub crate_id: u16,
    pub mod_id: u32,
    pub inline_mod_path: &'a [String],
    pub enclosing_item: Option<u32>,
    pub overlay: Option<&'a DirtyOverlay>,
}

struct ResolveState {
    active: FxHashSet<(u16, u32, u64)>,
    visited_empty: FxHashSet<(u16, u32, u64)>,
    depth_cut_keys: Vec<(u16, u32, u64)>,
    steps: u32,
    step_limit: u32,
    glob_depth: u8,
    max_depth: u8,
    cycle_hit: bool,
    depth_hit: bool,
    in_cross_crate_reexport: bool,
    in_assoc_scan: bool,
    deep_reexport_depth_hit: bool,
    caller_mod: u32,
    caller_inline_path: Vec<String>,
}

impl Default for ResolveState {
    fn default() -> Self {
        Self::with_max_depth(MAX_RESOLVE_DEPTH)
    }
}

impl ResolveState {
    fn with_max_depth(max_depth: u8) -> Self {
        Self {
            active: FxHashSet::default(),
            visited_empty: FxHashSet::default(),
            depth_cut_keys: Vec::new(),
            steps: 0,
            step_limit: MAX_RESOLVE_STEPS,
            glob_depth: 0,
            max_depth,
            cycle_hit: false,
            depth_hit: false,
            in_cross_crate_reexport: false,
            in_assoc_scan: false,
            deep_reexport_depth_hit: false,
            caller_mod: MOD_ROOT,
            caller_inline_path: Vec::new(),
        }
    }

    #[inline]
    fn exhausted(&self) -> bool {
        self.steps >= self.step_limit
    }

    #[inline]
    fn is_visited_empty(&self, key: &(u16, u32, u64)) -> bool {
        self.visited_empty.contains(key)
    }

    #[inline]
    fn mark_visited_empty(&mut self, key: (u16, u32, u64)) {
        if self.visited_empty.insert(key) && self.depth_hit {
            self.depth_cut_keys.push(key);
        }
    }

    #[inline]
    fn depth_exceeded(&mut self, depth: u8) -> bool {
        if depth > self.max_depth {
            self.depth_hit = true;
            if (self.in_cross_crate_reexport || self.glob_depth > 0) && !self.in_assoc_scan {
                self.deep_reexport_depth_hit = true;
            }
            true
        } else {
            false
        }
    }
}

/// Kind hint used only when falling back to FST symbol lookup.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum FstKindHint {
    Any,
    Method,
    Field,
    Type,
    Macro,
}

/// Internal intermediate target that can represent either a crate's root module or a concrete def.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
enum Target {
    ModRoot(u16),
    Def(GlobalDefId),
}

struct DefaultTraitCandidate {
    impl_crate: u16,
    impl_mod: u32,
    inline_mod_path: Vec<String>,
    trait_path: Vec<String>,
    trait_is_global: bool,
    in_scope: bool,
}

/// External crate definition count above which a `CrateModTree` (e.g. `libc`, `windows-sys`,
/// `syn`, `rustix`, `futures_util`) is evicted immediately after the owning LSP query finishes.
const HUGE_EXTERNAL_MOD_TREE_DEFS: usize = 2_000;

/// Combined workspace `CrateModTree` definition budget retained between LSP queries:
/// above `10_000` defs across 3+ workspace trees (e.g. `tokio`, `rust-analyzer`), trim down to
/// at most 2 hottest workspace trees between queries (keeping `hir-def` + `hir-ty` warm for
/// fast cross-crate Go-to-Def), while still keeping up to 5 workspace trees warm mid-query for
/// zero-thrash cross-crate Find-Refs.
const POST_QUERY_WS_MOD_TREE_DEFS_BUDGET: usize = 10_000;
/// Combined external `CrateModTree` definition budget retained between LSP queries when 3+
/// external trees are cached (keeps 2 hottest external crates warm while bounding `tokio` peak).
const POST_QUERY_EXT_MOD_TREE_DEFS_BUDGET: usize = 2_000;

/// Lazy cross-crate Rust name resolver backed by `ShardCache` and per-crate `CrateModTree`s.
pub struct Resolver {
    cache: Arc<ShardCache>,
    mod_trees: RwLock<FxHashMap<u16, (AtomicU64, Arc<CrateModTree>)>>,
    mod_tree_tick: AtomicU64,
    has_huge_external_mod_tree: std::sync::atomic::AtomicBool,
    /// Minimal exact `#[cfg(...)]` + workspace feature table bound to this engine's own index
    /// signature; retained across idle reclaim so unsaved buffers keep identical semantics.
    world_cfg: RwLock<Option<WorldCfgTable>>,
    core_crate: Option<u16>,
    alloc_crate: Option<u16>,
    std_crate: Option<u16>,
    /// Lazily populated set of `hash64_str(supertrait_name)` for traits that are supertraits of
    /// at least one active bare-type-param blanket impl (`impl<T> Sub for T` where `trait Sub: Super`).
    blanket_supertrait_keys: std::sync::OnceLock<FxHashSet<u64>>,
    deep_retry_attempts: AtomicU64,
    deep_retry_successes: AtomicU64,
    deep_retry_initial_steps: AtomicU64,
    deep_retry_extra_steps: AtomicU64,
}

impl Resolver {
    pub fn new(cache: Arc<ShardCache>) -> Self {
        let world = cache.world();
        let core_crate = world.find_crate_by_name("core");
        let alloc_crate = world.find_crate_by_name("alloc");
        let std_crate = world.find_crate_by_name("std");
        Self {
            cache,
            mod_trees: RwLock::new(FxHashMap::default()),
            mod_tree_tick: AtomicU64::new(0),
            has_huge_external_mod_tree: std::sync::atomic::AtomicBool::new(false),
            world_cfg: RwLock::new(None),
            core_crate,
            alloc_crate,
            std_crate,
            blanket_supertrait_keys: std::sync::OnceLock::new(),
            deep_retry_attempts: AtomicU64::new(0),
            deep_retry_successes: AtomicU64::new(0),
            deep_retry_initial_steps: AtomicU64::new(0),
            deep_retry_extra_steps: AtomicU64::new(0),
        }
    }

    /// Snapshot cumulative deep cross-crate re-export retry statistics.
    pub fn deep_retry_stats(&self) -> DeepRetryStats {
        DeepRetryStats {
            attempts: self.deep_retry_attempts.load(Ordering::Relaxed),
            successes: self.deep_retry_successes.load(Ordering::Relaxed),
            initial_steps: self.deep_retry_initial_steps.load(Ordering::Relaxed),
            extra_steps: self.deep_retry_extra_steps.load(Ordering::Relaxed),
        }
    }

    /// Reset cumulative deep cross-crate re-export retry statistics.
    pub fn reset_deep_retry_stats(&self) {
        self.deep_retry_attempts.store(0, Ordering::Relaxed);
        self.deep_retry_successes.store(0, Ordering::Relaxed);
        self.deep_retry_initial_steps.store(0, Ordering::Relaxed);
        self.deep_retry_extra_steps.store(0, Ordering::Relaxed);
    }

    #[inline]
    pub(crate) fn has_world_cfg(&self) -> bool {
        self.world_cfg.read().ok().is_some_and(|g| g.is_some())
    }

    pub(crate) fn set_world_cfg(
        &self,
        base: rsym_cfg::CfgOptions,
        ws_crate_features: Vec<(u16, Vec<String>)>,
    ) {
        if let Ok(mut guard) = self.world_cfg.write() {
            *guard = Some(WorldCfgTable {
                base,
                ws_crate_features: ws_crate_features.into_iter().collect(),
            });
        }
    }

    #[inline]
    pub(crate) fn eval_world_cfg(&self, crate_id: u16, expr: &str) -> Option<bool> {
        let guard = self.world_cfg.read().ok()?;
        guard.as_ref().map(|tbl| tbl.eval_for_crate(crate_id, expr))
    }

    #[inline]
    fn sysroot_crate_id(&self, name: &str) -> Option<u16> {
        match name {
            "core" => self.core_crate,
            "alloc" => self.alloc_crate,
            "std" => self.std_crate,
            _ => None,
        }
    }

    #[inline]
    pub(crate) fn sysroot_crate_ids(&self) -> [Option<u16>; 3] {
        [self.core_crate, self.alloc_crate, self.std_crate]
    }

    /// Resolve an extern crate name in `from_crate`, covering:
    /// 1. Direct Cargo dependency edges (`world.resolve_extern_crate`),
    /// 2. Own crate name (Rust 2018+ `my_crate::...`),
    /// 3. Crate-root `extern crate orig as alias;` / `extern crate self as alias;` declarations
    ///    (including macro-generated ones such as `stdx::rustc_crates!`) in overlay or shard `MOD_ROOT`.
    pub(crate) fn resolve_extern_crate_with_overlay(
        &self,
        from_crate: u16,
        extern_name: &str,
        overlay: Option<&DirtyOverlay>,
    ) -> Option<u16> {
        let world = self.world();
        if let Some(tc) = world.resolve_extern_crate(from_crate, extern_name) {
            return Some(tc);
        }
        if world.crate_name(from_crate) == extern_name {
            return Some(from_crate);
        }
        if let Some(ov) = overlay {
            for of in ov.files_in_mod(from_crate, MOD_ROOT) {
                for (imp_idx, imp) in of.imports_with_idx_in_mod(&[]) {
                    if !self.is_overlay_import_cfg_active(of, imp_idx) {
                        continue;
                    }
                    if imp.is_extern_crate
                        && imp.local_name() == Some(extern_name)
                        && let Some(orig) = imp.path.first()
                    {
                        if orig == "self" {
                            return Some(from_crate);
                        }
                        if let Some(tc) = world.resolve_extern_crate(from_crate, orig) {
                            return Some(tc);
                        }
                    }
                }
            }
        }
        if let Some(tree) = self.get_mod_tree(from_crate) {
            for imp in tree.mod_imports(MOD_ROOT) {
                if overlay.is_some_and(|ov| ov.shadows_shard_import(from_crate, imp.file_id)) {
                    continue;
                }
                if imp.is_extern_crate
                    && imp.local_name() == Some(extern_name)
                    && let Some(orig) = imp.path_first()
                {
                    if orig == "self" {
                        return Some(from_crate);
                    }
                    if let Some(tc) = world.resolve_extern_crate(from_crate, orig) {
                        return Some(tc);
                    }
                }
            }
        }
        None
    }

    /// Zero-`CrateModTree` FST lookup for canonical sysroot lang/stdlib traits (`Deref`, `Iterator`,
    /// `IntoIterator`, `Future`, `IntoFuture`, `Index`, `Eq`, `Hash`, `Allocator`, etc.).
    pub(crate) fn find_std_lang_trait_fast(
        &self,
        from_crate: u16,
        name: &str,
    ) -> Option<GlobalDefId> {
        let mod_hint = match name {
            "Deref" | "DerefMut" | "Index" | "IndexMut" | "Not" => "ops",
            "Iterator"
            | "IntoIterator"
            | "ExactSizeIterator"
            | "DoubleEndedIterator"
            | "FusedIterator"
            | "Step" => "iter",
            "Future" | "IntoFuture" => "future",
            "Eq" | "PartialEq" | "Ord" | "PartialOrd" => "cmp",
            "Hash" | "BuildHasher" | "Hasher" => "hash",
            "Clone" => "clone",
            "Copy" | "Sized" | "Send" | "Sync" | "Unpin" => "marker",
            "Debug" | "Display" => "fmt",
            "Default" => "default",
            "AsRef" | "AsMut" | "From" | "Into" | "TryFrom" | "TryInto" => "convert",
            "Borrow" | "BorrowMut" | "ToOwned" => "borrow",
            "Allocator" | "AllocatorNightly" => "alloc",
            "Error" => "error",
            "Any" => "any",
            _ => return None,
        };
        let world = self.world();
        for crate_name in ["core", "alloc", "std"] {
            let Some(tc) = self
                .sysroot_crate_id(crate_name)
                .or_else(|| world.resolve_extern_crate(from_crate, crate_name))
            else {
                continue;
            };
            if let Some(gid) = self.lookup_sysroot_symbol_fast(tc, name, DefKind::Trait, mod_hint) {
                return Some(gid);
            }
        }
        None
    }

    /// Zero-`CrateModTree` lookup of `alloc::alloc::Global` so sysroot container allocator
    /// defaults (`Vec<T, Global>`, `Drain<T, Global>`, `Arc<T, Global>`, `IntoValues<K, V, Global>`)
    /// lower to the real sysroot ADT even in user crates that never import `alloc::alloc::Global`.
    pub(crate) fn find_std_alloc_global_fast(&self, from_crate: u16) -> Option<GlobalDefId> {
        let world = self.world();
        for crate_name in ["alloc", "std"] {
            let Some(tc) = self
                .sysroot_crate_id(crate_name)
                .or_else(|| world.resolve_extern_crate(from_crate, crate_name))
            else {
                continue;
            };
            if let Some(gid) =
                self.lookup_sysroot_symbol_fast(tc, "Global", DefKind::Struct, "alloc")
            {
                return Some(gid);
            }
        }
        None
    }

    /// Zero-`CrateModTree` lookup of a canonical public sysroot item in `target_crate` matching
    /// `(name, expected_kind, file_path_hint)`.
    fn lookup_sysroot_symbol_fast(
        &self,
        target_crate: u16,
        name: &str,
        expected_kind: DefKind,
        mod_hint: &str,
    ) -> Option<GlobalDefId> {
        let world = self.world();
        let shard = self.cache.get_shard(target_crate)?;
        let view = shard.view();
        let defs = view.defs();
        let mut fallback: Option<GlobalDefId> = None;
        for (cid, local_def, kind) in world.lookup_exact_symbol(name) {
            if cid != target_crate || kind != expected_kind {
                continue;
            }
            let Some(def) = defs.get(local_def as usize) else {
                continue;
            };
            if expected_kind != DefKind::Variant && unpack_vis(def.kind_flags) != Visibility::Pub {
                continue;
            }
            if expected_kind == DefKind::Fn
                && def.parent_def != u32::MAX
                && defs.get(def.parent_def as usize).is_some_and(|p| {
                    matches!(unpack_kind(p.kind_flags), DefKind::Impl | DefKind::Trait)
                })
            {
                continue;
            }
            let (cfg_id, _) = view.def_sig(def);
            if !world.is_cfg_active(cid, cfg_id) {
                continue;
            }
            let gid = GlobalDefId {
                crate_id: cid,
                local_def,
            };
            let fpath = view.file_path(def.file_id);
            if fpath.contains(mod_hint) {
                return Some(gid);
            }
            if fallback.is_none() {
                fallback = Some(gid);
            }
        }
        fallback
    }

    #[inline]
    pub fn cache(&self) -> &ShardCache {
        &self.cache
    }

    #[inline]
    pub fn world(&self) -> &MmapWorld {
        self.cache.world()
    }

    /// Lazily construct and cache `CrateModTree` on first access for `crate_id`.
    /// Cleared wholesale on idle via `evict_cold_mod_trees()`.
    pub fn get_mod_tree(&self, crate_id: u16) -> Option<Arc<CrateModTree>> {
        if let Ok(guard) = self.mod_trees.read()
            && let Some((ts, t)) = guard.get(&crate_id)
        {
            let tick = self.mod_tree_tick.fetch_add(1, Ordering::Relaxed) + 1;
            ts.store(tick, Ordering::Relaxed);
            return Some(Arc::clone(t));
        }
        let shard = self.cache.get_shard(crate_id)?;
        let world = self.world();
        let view = shard.view();
        let def_count = view.defs().len();
        let tree = Arc::new(CrateModTree::build(world, crate_id, &view));
        let mut evicted: Vec<Arc<CrateModTree>> = Vec::new();
        let ret = if let Ok(mut guard) = self.mod_trees.write() {
            // Bound BOTH external (cap 3) and workspace (cap 4 mid-query) `CrateModTree` entries
            // via LRU eviction so mega-workspaces (70+ workspace crates like `rust-analyzer`,
            // or external-heavy graphs like `tokio` with `rustix`/`syn`/`nix`/`libc`) stay strictly
            // under the memory envelope while keeping hot workspace and sysroot (`core`/`alloc`/`std`)
            // trees warm mid-query.
            let cmeta = world.crates().get(crate_id as usize);
            let is_external =
                cmeta.is_some_and(|c| c.is_workspace == 0 && c.shard_kind == SHARD_KIND_EXTERNAL);
            let is_workspace = cmeta.is_some_and(|c| c.is_workspace != 0);
            if is_external && def_count > HUGE_EXTERNAL_MOD_TREE_DEFS {
                self.has_huge_external_mod_tree
                    .store(true, Ordering::Release);
            }
            if is_external {
                let mut count = 0usize;
                let mut ext_defs = def_count;
                let mut oldest: Option<(u64, u16)> = None;
                for (&cid, (ts, _)) in guard.iter() {
                    if let Some(c) = world.crates().get(cid as usize)
                        && c.is_workspace == 0
                        && c.shard_kind == SHARD_KIND_EXTERNAL
                    {
                        count += 1;
                        ext_defs += c.num_defs as usize;
                        let t = ts.load(Ordering::Relaxed);
                        if oldest.is_none_or(|(ot, _)| t < ot) {
                            oldest = Some((t, cid));
                        }
                    }
                }
                if count >= 3
                    && let Some((_, victim_cid)) = oldest
                    && let Some((_, t)) = guard.remove(&victim_cid)
                {
                    if let Some(vc) = world.crates().get(victim_cid as usize) {
                        ext_defs = ext_defs.saturating_sub(vc.num_defs as usize);
                    }
                    evicted.push(t);
                }
                if count >= 2 && ext_defs > POST_QUERY_EXT_MOD_TREE_DEFS_BUDGET {
                    self.has_huge_external_mod_tree
                        .store(true, Ordering::Release);
                }
            } else if is_workspace {
                let mut count = 0usize;
                let mut ws_defs = def_count;
                let mut oldest: Option<(u64, u16)> = None;
                for (&cid, (ts, _)) in guard.iter() {
                    if let Some(c) = world.crates().get(cid as usize)
                        && c.is_workspace != 0
                    {
                        count += 1;
                        ws_defs += c.num_defs as usize;
                        let t = ts.load(Ordering::Relaxed);
                        if oldest.is_none_or(|(ot, _)| t < ot) {
                            oldest = Some((t, cid));
                        }
                    }
                }
                if count >= 5
                    && let Some((_, victim_cid)) = oldest
                    && let Some((_, t)) = guard.remove(&victim_cid)
                {
                    if let Some(vc) = world.crates().get(victim_cid as usize) {
                        ws_defs = ws_defs.saturating_sub(vc.num_defs as usize);
                    }
                    evicted.push(t);
                }
                if ws_defs > POST_QUERY_WS_MOD_TREE_DEFS_BUDGET && count >= 2 {
                    self.has_huge_external_mod_tree
                        .store(true, Ordering::Release);
                }
            }
            let tick = self.mod_tree_tick.fetch_add(1, Ordering::Relaxed) + 1;
            let entry = guard
                .entry(crate_id)
                .or_insert_with(|| (AtomicU64::new(tick), Arc::clone(&tree)));
            entry.0.store(tick, Ordering::Relaxed);
            Arc::clone(&entry.1)
        } else {
            tree
        };
        if !evicted.is_empty() {
            drop(evicted);
            rsym_store::mimalloc_collect();
        }
        Some(ret)
    }

    /// Read-only lookup of an already-cached `CrateModTree` (NEVER builds or allocates a new tree).
    #[inline]
    pub(crate) fn get_cached_mod_tree(&self, crate_id: u16) -> Option<Arc<CrateModTree>> {
        self.mod_trees
            .read()
            .ok()
            .and_then(|g| g.get(&crate_id).map(|(_, t)| Arc::clone(t)))
    }

    /// Evict giant external `CrateModTree`s (`> 2k` defs), trim oversized external caches
    /// (`> 2k` combined defs across 3+ trees down to 2), and trim oversized mega-workspace
    /// `CrateModTree` caches (`> 10k` combined defs across 3+ trees down to 2) right after
    /// an LSP query finishes so cross-crate queries stay fast mid-query without leaving multi-MiB
    /// trees resident in daemon RAM.
    pub fn evict_huge_external_mod_trees(&self) -> bool {
        if !self
            .has_huge_external_mod_tree
            .swap(false, Ordering::AcqRel)
        {
            return false;
        }
        let world = self.world();
        let mut evicted: Vec<Arc<CrateModTree>> = Vec::new();
        if let Ok(mut guard) = self.mod_trees.write() {
            let mut ext_victims: Vec<u16> = Vec::new();
            let mut ext_entries: Vec<(u64, u16, usize)> = Vec::new();
            let mut total_ext_defs = 0usize;
            let mut ws_entries: Vec<(u64, u16, usize)> = Vec::new();
            let mut total_ws_defs = 0usize;
            for (&cid, (ts, _)) in guard.iter() {
                let Some(c) = world.crates().get(cid as usize) else {
                    continue;
                };
                if c.is_workspace == 0 && c.shard_kind == SHARD_KIND_EXTERNAL {
                    let nd = c.num_defs as usize;
                    if nd > HUGE_EXTERNAL_MOD_TREE_DEFS {
                        ext_victims.push(cid);
                    } else {
                        total_ext_defs += nd;
                        ext_entries.push((ts.load(Ordering::Relaxed), cid, nd));
                    }
                } else if c.is_workspace != 0 {
                    let nd = c.num_defs as usize;
                    total_ws_defs += nd;
                    ws_entries.push((ts.load(Ordering::Relaxed), cid, nd));
                }
            }
            for cid in ext_victims {
                if let Some((_, t)) = guard.remove(&cid) {
                    evicted.push(t);
                }
            }
            while ext_entries.len() > 2 && total_ext_defs > POST_QUERY_EXT_MOD_TREE_DEFS_BUDGET {
                if let Some((idx, &(_, victim_cid, nd))) = ext_entries
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, entry)| entry.0)
                {
                    ext_entries.swap_remove(idx);
                    total_ext_defs = total_ext_defs.saturating_sub(nd);
                    if let Some((_, t)) = guard.remove(&victim_cid) {
                        evicted.push(t);
                    }
                } else {
                    break;
                }
            }
            while ws_entries.len() > 2 && total_ws_defs > POST_QUERY_WS_MOD_TREE_DEFS_BUDGET {
                if let Some((idx, &(_, victim_cid, nd))) = ws_entries
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, entry)| entry.0)
                {
                    ws_entries.swap_remove(idx);
                    total_ws_defs = total_ws_defs.saturating_sub(nd);
                    if let Some((_, t)) = guard.remove(&victim_cid) {
                        evicted.push(t);
                    }
                } else {
                    break;
                }
            }
        }
        let had = !evicted.is_empty();
        drop(evicted);
        had
    }

    /// Evict all cached `CrateModTree`s on idle so steady-state daemon RSS drops back toward baseline.
    pub fn evict_cold_mod_trees(&self) {
        self.has_huge_external_mod_tree
            .store(false, Ordering::Release);
        if let Ok(mut guard) = self.mod_trees.write() {
            guard.clear();
            guard.shrink_to_fit();
        }
    }

    /// Zero-allocation owning-module lookup directly on `ShardSliceView` (no `CrateModTree::build`!).
    pub(crate) fn def_owner_mod_fast(view: &rsym_store::ShardSliceView<'_>, def_idx: u32) -> u32 {
        let defs = view.defs();
        let files = view.files();
        let Some(mut cur) = defs.get(def_idx as usize) else {
            return MOD_ROOT;
        };
        let mut hops = 0u8;
        while cur.parent_def != u32::MAX && hops < 16 {
            let p = cur.parent_def;
            let Some(pdef) = defs.get(p as usize) else {
                break;
            };
            if unpack_kind(pdef.kind_flags) == DefKind::Module {
                return p;
            }
            cur = pdef;
            hops += 1;
        }
        files
            .get(cur.file_id as usize)
            .map_or(MOD_ROOT, |f| f.parent_mod_def)
    }

    /// Zero-`CrateModTree` module path builder walking `parent_def` directly on `ShardSliceView`.
    pub(crate) fn module_path_fast(
        view: &rsym_store::ShardSliceView<'_>,
        owner_mod: u32,
    ) -> String {
        if owner_mod == MOD_ROOT {
            return "crate".to_owned();
        }
        let defs = view.defs();
        let files = view.files();
        let mut segs: Vec<&str> = Vec::with_capacity(6);
        let mut cur = owner_mod;
        for _ in 0..32 {
            if cur == MOD_ROOT {
                break;
            }
            let Some(rec) = defs.get(cur as usize) else {
                break;
            };
            if unpack_kind(rec.kind_flags) == DefKind::Module {
                let nm = view.def_name(rec);
                if !nm.is_empty() {
                    segs.push(nm);
                }
            }
            let next = if rec.parent_def != u32::MAX {
                rec.parent_def
            } else {
                files
                    .get(rec.file_id as usize)
                    .map_or(MOD_ROOT, |f| f.parent_mod_def)
            };
            if next == cur {
                break;
            }
            cur = next;
        }
        segs.reverse();
        if segs.is_empty() {
            "crate".to_owned()
        } else {
            format!("crate::{}", segs.join("::"))
        }
    }

    /// Zero-allocation check whether `ancestor_mod` equals or is an ancestor of `descendant_mod`
    /// directly on `ShardSliceView` (ZERO `CrateModTree` builds, ZERO locks).
    #[inline]
    pub(crate) fn mod_is_ancestor_or_eq_fast(
        view: &rsym_store::ShardSliceView<'_>,
        ancestor_mod: u32,
        descendant_mod: u32,
    ) -> bool {
        if ancestor_mod == descendant_mod || ancestor_mod == MOD_ROOT {
            return true;
        }
        let mut cur = descendant_mod;
        for _ in 0..32 {
            if cur == ancestor_mod {
                return true;
            }
            if cur == MOD_ROOT {
                return false;
            }
            let parent = Self::def_owner_mod_fast(view, cur);
            if parent == cur {
                return false;
            }
            cur = parent;
        }
        false
    }

    /// Return the numeric Rust edition (`2015`, `2018`, `2021`, `2024`) of `crate_id` from
    /// existing `WorldCrateEntry` metadata (defaulting to `2021` if unset/out-of-bounds).
    #[inline]
    pub(crate) fn crate_edition(&self, crate_id: u16) -> u16 {
        let ed = self
            .world()
            .crates()
            .get(crate_id as usize)
            .map_or(2021, |c| c.edition);
        if ed == 0 { 2021 } else { ed }
    }

    /// Map `(base_mod, inline_path)` (from a dirty overlay buffer) to its exact matching shard
    /// `mod_def_id` when every inline segment exists in the shard, or `None` when any segment is
    /// a newly edited inline module not yet present in the shard. O(1) when `inline_path` is empty.
    pub(crate) fn exact_shard_mod(
        &self,
        crate_id: u16,
        base_mod: u32,
        inline_path: &[String],
    ) -> Option<u32> {
        if inline_path.is_empty() {
            return Some(base_mod);
        }
        let mt = self.get_mod_tree(crate_id)?;
        let sh = self.cache.get_shard(crate_id)?;
        let view = sh.view();
        let defs = view.defs();
        let mut cur = base_mod;
        for seg in inline_path {
            let next = mt.mod_item_defs(cur, seg.as_str()).and_then(|v| {
                v.iter().copied().find(|&d| {
                    defs.get(d as usize)
                        .is_some_and(|r| unpack_kind(r.kind_flags) == DefKind::Module)
                })
            })?;
            cur = next;
        }
        Some(cur)
    }

    /// Map `(base_mod, inline_path)` (from a dirty overlay buffer) to its deepest matching shard
    /// `mod_def_id` when `inline_path` is non-empty; O(1) no-op when `inline_path` is empty.
    pub(crate) fn effective_shard_mod(
        &self,
        crate_id: u16,
        base_mod: u32,
        inline_path: &[String],
    ) -> u32 {
        if inline_path.is_empty() {
            return base_mod;
        }
        let Some(mt) = self.get_mod_tree(crate_id) else {
            return base_mod;
        };
        let Some(sh) = self.cache.get_shard(crate_id) else {
            return base_mod;
        };
        let view = sh.view();
        let defs = view.defs();
        let mut cur = base_mod;
        for seg in inline_path {
            let next = mt.mod_item_defs(cur, seg.as_str()).and_then(|v| {
                v.iter().copied().find(|&d| {
                    defs.get(d as usize)
                        .is_some_and(|r| unpack_kind(r.kind_flags) == DefKind::Module)
                })
            });
            match next {
                Some(m) => cur = m,
                None => break,
            }
        }
        cur
    }

    /// Exact Rust module-level visibility check (`pub`, `pub(crate)`, `pub(super)`, `pub(self)`,
    /// `pub(in path)`, and private) without building `CrateModTree` on external/sysroot crates.
    ///
    /// Fast paths (O(1), zero shard locks, zero allocations):
    /// - `Visibility::Pub` -> `true`
    /// - `target_crate != from_crate` -> `false`
    /// - `Visibility::PubCrate` -> `true`
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn item_visible_from_fast(
        &self,
        from_crate: u16,
        from_mod: u32,
        eff_from_mod: u32,
        from_inline_path: &[String],
        target_crate: u16,
        target_mod: u32,
        target_inline_path: &[String],
        vis: Visibility,
        pub_in_path: Option<(&[String], bool)>,
        sig_for_pub_in: Option<&str>,
        from_crate_view: Option<&rsym_store::ShardSliceView<'_>>,
        overlay: Option<&DirtyOverlay>,
    ) -> bool {
        if vis == Visibility::Pub {
            return true;
        }
        if target_crate != from_crate {
            return false;
        }
        if vis == Visibility::PubCrate {
            return true;
        }
        let owned_shard;
        let owned_view;
        let view_opt: Option<&rsym_store::ShardSliceView<'_>> = match from_crate_view {
            Some(v) => Some(v),
            None => {
                owned_shard = self.cache.get_shard(from_crate);
                owned_view = owned_shard.as_ref().map(|s| s.view());
                owned_view.as_ref()
            }
        };

        let check_mod_ancestor = |anc_mod: u32, anc_inline: &[String]| -> bool {
            if anc_inline.is_empty() {
                if anc_mod == eff_from_mod || anc_mod == MOD_ROOT {
                    return true;
                }
                view_opt
                    .as_ref()
                    .is_some_and(|v| Self::mod_is_ancestor_or_eq_fast(v, anc_mod, eff_from_mod))
            } else {
                if from_mod == anc_mod
                    && from_inline_path.len() >= anc_inline.len()
                    && from_inline_path[..anc_inline.len()] == anc_inline[..]
                {
                    return true;
                }
                let mapped = self.effective_shard_mod(target_crate, anc_mod, anc_inline);
                mapped != anc_mod
                    && view_opt
                        .as_ref()
                        .is_some_and(|v| Self::mod_is_ancestor_or_eq_fast(v, mapped, eff_from_mod))
            }
        };

        match vis {
            Visibility::Pub | Visibility::PubCrate => true,
            Visibility::Private | Visibility::PubSelf => {
                check_mod_ancestor(target_mod, target_inline_path)
            }
            Visibility::PubSuper => {
                if !target_inline_path.is_empty() {
                    check_mod_ancestor(
                        target_mod,
                        &target_inline_path[..target_inline_path.len() - 1],
                    )
                } else if target_mod == MOD_ROOT {
                    true
                } else {
                    let parent = view_opt
                        .as_ref()
                        .map_or(MOD_ROOT, |v| Self::def_owner_mod_fast(v, target_mod));
                    check_mod_ancestor(parent, &[])
                }
            }
            Visibility::PubIn => {
                let parsed_owned;
                let path_info = match pub_in_path {
                    Some((segs, is_global)) => Some((segs, is_global)),
                    None => {
                        parsed_owned = sig_for_pub_in.and_then(crate::sig::parse_pub_in_path);
                        parsed_owned.as_ref().map(|(s, g)| (s.as_slice(), *g))
                    }
                };
                let Some((segs, is_global)) = path_info else {
                    return check_mod_ancestor(target_mod, target_inline_path);
                };
                if !is_global && segs.len() == 1 {
                    match segs[0].as_str() {
                        "crate" => return true,
                        "self" => return check_mod_ancestor(target_mod, target_inline_path),
                        "super" => {
                            return if !target_inline_path.is_empty() {
                                check_mod_ancestor(
                                    target_mod,
                                    &target_inline_path[..target_inline_path.len() - 1],
                                )
                            } else if target_mod == MOD_ROOT {
                                true
                            } else {
                                let parent = view_opt
                                    .as_ref()
                                    .map_or(MOD_ROOT, |v| Self::def_owner_mod_fast(v, target_mod));
                                check_mod_ancestor(parent, &[])
                            };
                        }
                        _ => {}
                    }
                }
                if !is_global && segs.iter().all(|s| s == "super") {
                    let mut cur_inline = target_inline_path;
                    let mut cur_mod = target_mod;
                    for _ in 0..segs.len() {
                        if !cur_inline.is_empty() {
                            cur_inline = &cur_inline[..cur_inline.len() - 1];
                        } else if cur_mod == MOD_ROOT {
                            return true;
                        } else {
                            cur_mod = view_opt
                                .as_ref()
                                .map_or(MOD_ROOT, |v| Self::def_owner_mod_fast(v, cur_mod));
                        }
                    }
                    return check_mod_ancestor(cur_mod, cur_inline);
                }
                let seg_refs: Vec<&str> = segs.iter().map(String::as_str).collect();
                let resolved = self.resolve_path_with_overlay(
                    target_crate,
                    target_mod,
                    target_inline_path,
                    None,
                    &seg_refs,
                    is_global,
                    0,
                    overlay,
                );
                for gid in resolved {
                    if gid.crate_id != from_crate {
                        continue;
                    }
                    if gid.local_def == MOD_ROOT {
                        return true;
                    }
                    if is_overlay_def(gid.local_def) {
                        if let Some(ov) = overlay
                            && let Some((of, odef)) = ov.get_def(gid)
                            && odef.kind == DefKind::Module
                        {
                            let mut sub_inline = odef.inline_mod_path.clone();
                            if !odef.is_outline_mod {
                                sub_inline.push(odef.name.clone());
                                if check_mod_ancestor(of.owning_mod, &sub_inline) {
                                    return true;
                                }
                            } else {
                                let mapped = self.effective_shard_mod(
                                    from_crate,
                                    of.owning_mod,
                                    std::slice::from_ref(&odef.name),
                                );
                                if check_mod_ancestor(mapped, &[]) {
                                    return true;
                                }
                            }
                        }
                    } else if check_mod_ancestor(gid.local_def, &[]) {
                        return true;
                    }
                }
                // Conservative fallback: do not leak if restricted path could not be resolved.
                check_mod_ancestor(target_mod, target_inline_path)
            }
        }
    }

    /// Convenience wrapper computing `eff_from_mod` automatically.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn item_visible_from(
        &self,
        from_crate: u16,
        from_mod: u32,
        from_inline_path: &[String],
        target_crate: u16,
        target_mod: u32,
        target_inline_path: &[String],
        vis: Visibility,
        pub_in_path: Option<(&[String], bool)>,
        sig_for_pub_in: Option<&str>,
        overlay: Option<&DirtyOverlay>,
    ) -> bool {
        if vis == Visibility::Pub {
            return true;
        }
        if target_crate != from_crate {
            return false;
        }
        if vis == Visibility::PubCrate {
            return true;
        }
        let eff_from_mod = self.effective_shard_mod(from_crate, from_mod, from_inline_path);
        self.item_visible_from_fast(
            from_crate,
            from_mod,
            eff_from_mod,
            from_inline_path,
            target_crate,
            target_mod,
            target_inline_path,
            vis,
            pub_in_path,
            sig_for_pub_in,
            None,
            overlay,
        )
    }

    /// Resolve a Rust path `segments` starting from `(from_crate, from_mod)`.
    pub fn resolve_path(
        &self,
        from_crate: u16,
        from_mod: u32,
        segments: &[&str],
        depth: u8,
    ) -> Vec<GlobalDefId> {
        self.resolve_path_in_context(from_crate, from_mod, None, segments, false, depth)
    }

    /// Resolve a Rust path with optional enclosing `impl`/`trait` context (for `Self`) and
    /// leading-`::` (`is_global`) indicator.
    pub fn resolve_path_in_context(
        &self,
        from_crate: u16,
        from_mod: u32,
        enclosing_item: Option<u32>,
        segments: &[&str],
        is_global: bool,
        depth: u8,
    ) -> Vec<GlobalDefId> {
        self.resolve_path_with_overlay(
            from_crate,
            from_mod,
            &[],
            enclosing_item,
            segments,
            is_global,
            depth,
            None,
        )
    }

    /// Resolve a Rust path with live `DirtyOverlay` support (checking unsaved `use` / items first).
    #[allow(clippy::too_many_arguments)]
    pub fn resolve_path_with_overlay(
        &self,
        from_crate: u16,
        from_mod: u32,
        inline_mod_path: &[String],
        enclosing_item: Option<u32>,
        segments: &[&str],
        is_global: bool,
        depth: u8,
        overlay: Option<&DirtyOverlay>,
    ) -> Vec<GlobalDefId> {
        let targets = self.resolve_path_targets_with_overlay(
            ResolveScope {
                crate_id: from_crate,
                mod_id: from_mod,
                inline_mod_path,
                enclosing_item,
                overlay,
            },
            (segments, is_global),
            depth,
        );
        let mut out = Vec::new();
        for t in targets {
            if let Target::Def(id) = t
                && !out.contains(&id)
            {
                out.push(id);
            }
        }
        out
    }

    /// Like `resolve_path_with_overlay`, but also maps `Target::ModRoot(cid)` to
    /// `GlobalDefId { crate_id: cid, local_def: MOD_ROOT }` so crate-root aliases such as
    /// `use crossbeam_epoch::{self as epoch, ...};` resolve cleanly as path containers.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn resolve_path_containers_with_overlay(
        &self,
        from_crate: u16,
        from_mod: u32,
        inline_mod_path: &[String],
        enclosing_item: Option<u32>,
        segments: &[&str],
        is_global: bool,
        depth: u8,
        overlay: Option<&DirtyOverlay>,
    ) -> Vec<GlobalDefId> {
        let targets = self.resolve_path_targets_with_overlay(
            ResolveScope {
                crate_id: from_crate,
                mod_id: from_mod,
                inline_mod_path,
                enclosing_item,
                overlay,
            },
            (segments, is_global),
            depth,
        );
        let mut out = Vec::new();
        for t in targets {
            let id = match t {
                Target::Def(id) => id,
                Target::ModRoot(cid) => GlobalDefId {
                    crate_id: cid,
                    local_def: MOD_ROOT,
                },
            };
            if !out.contains(&id) {
                out.push(id);
            }
        }
        out
    }

    fn resolve_path_targets_with_overlay(
        &self,
        scope: ResolveScope<'_>,
        path: (&[&str], bool),
        depth: u8,
    ) -> Vec<Target> {
        let mut state = ResolveState {
            caller_mod: scope.mod_id,
            caller_inline_path: scope.inline_mod_path.to_vec(),
            ..Default::default()
        };
        let mut targets = self.resolve_targets(scope, path, depth, &mut state);
        // Targeted retry ONLY when a top-level path lookup returned empty specifically because a
        // cross-crate public re-export chain (e.g. `clap -> clap_builder -> parser -> matches -> ArgMatches`)
        // hit `MAX_RESOLVE_DEPTH`. Shares the original step budget and `visited_empty` dead-end set
        // so already-proved empty branches are never re-walked.
        if targets.is_empty() && state.deep_reexport_depth_hit && !state.exhausted() {
            let initial_steps = state.steps;
            for k in state.depth_cut_keys.drain(..) {
                state.visited_empty.remove(&k);
            }
            state.max_depth = MAX_DEEP_REEXPORT_DEPTH;
            state.step_limit =
                MAX_RESOLVE_STEPS.min(initial_steps.saturating_add(MAX_DEEP_REEXPORT_RETRY_STEPS));
            state.depth_hit = false;
            state.deep_reexport_depth_hit = false;
            state.cycle_hit = false;
            state.glob_depth = 0;
            state.in_cross_crate_reexport = false;
            state.in_assoc_scan = false;
            targets = self.resolve_targets(scope, path, 0, &mut state);
            let extra_steps = state.steps.saturating_sub(initial_steps);
            self.deep_retry_attempts.fetch_add(1, Ordering::Relaxed);
            if !targets.is_empty() {
                self.deep_retry_successes.fetch_add(1, Ordering::Relaxed);
            }
            self.deep_retry_initial_steps
                .fetch_add(initial_steps as u64, Ordering::Relaxed);
            self.deep_retry_extra_steps
                .fetch_add(extra_steps as u64, Ordering::Relaxed);
        }
        targets
    }

    /// Build an ephemeral `SyntaxTree` for a single cursor `byte_offset`, automatically slicing
    /// huge (> 32 KiB) files to the exact enclosing top-level item span when in sync with the
    /// shard or live `DirtyOverlay`.
    pub(crate) fn build_syntax_tree_for_offset(
        &self,
        crate_id: u16,
        file_id: u16,
        src: &str,
        byte_offset: u32,
        overlay: Option<&DirtyOverlay>,
    ) -> crate::syntax_tree::SyntaxTree {
        self.build_syntax_tree_for_range(
            crate_id,
            file_id,
            src,
            byte_offset,
            byte_offset,
            1,
            false,
            overlay,
        )
    }

    pub(crate) fn build_syntax_tree_for_offset_with_insert(
        &self,
        crate_id: u16,
        file_id: u16,
        patched_src: &str,
        byte_offset: u32,
        insert_delta: usize,
        overlay: Option<&DirtyOverlay>,
    ) -> crate::syntax_tree::SyntaxTree {
        self.build_syntax_tree_for_range_inner(
            (crate_id, file_id, patched_src),
            (byte_offset, byte_offset),
            (1, false, insert_delta),
            overlay,
        )
    }

    /// Build an ephemeral `SyntaxTree` for `[range_start, range_end]`, slicing huge (> 32 KiB)
    /// synced files to the union of top-level item spans overlapping the range.
    ///
    /// When `viewport_items_only` is `true` (e.g. `inlayHint`), returns an empty tree if zero
    /// top-level items overlap the viewport (whitespace/comments/imports only).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_syntax_tree_for_range(
        &self,
        crate_id: u16,
        file_id: u16,
        src: &str,
        range_start: u32,
        range_end: u32,
        max_bodies: usize,
        viewport_items_only: bool,
        overlay: Option<&DirtyOverlay>,
    ) -> crate::syntax_tree::SyntaxTree {
        self.build_syntax_tree_for_range_inner(
            (crate_id, file_id, src),
            (range_start, range_end),
            (max_bodies, viewport_items_only, 0),
            overlay,
        )
    }

    fn build_syntax_tree_for_range_inner(
        &self,
        file: (u16, u16, &str),
        range: (u32, u32),
        opts: (usize, bool, usize),
        overlay: Option<&DirtyOverlay>,
    ) -> crate::syntax_tree::SyntaxTree {
        let (crate_id, file_id, src) = file;
        let (range_start, range_end) = range;
        let (max_bodies, viewport_items_only, insert_delta) = opts;
        let edition = rsym_parser::Edition::from_number(self.crate_edition(crate_id));
        const HUGE_FILE_THRESHOLD: usize = 32 * 1024;
        if src.len() > HUGE_FILE_THRESHOLD {
            let orig_len = src.len().saturating_sub(insert_delta);
            let mut synced = false;
            let mut lo = u32::MAX;
            let mut hi = 0u32;

            if let Some(ov) = overlay
                && let Some(of) = ov.get(crate_id, file_id)
                && of.src.len() == orig_len
            {
                synced = true;
                for d in &of.defs {
                    if d.parent_overlay.is_some() {
                        continue;
                    }
                    let ds = d.span_start;
                    let de = d.span_start.saturating_add(d.span_len);
                    if de >= range_start && ds <= range_end {
                        lo = lo.min(ds);
                        hi = hi.max(de);
                    }
                }
            } else if let Some(shard) = self.cache.get_shard(crate_id) {
                let view = shard.view();
                if let Some(fentry) = view.files().get(file_id as usize)
                    && fentry.byte_len as usize == orig_len
                {
                    // Top-level defs in a submodule file have `parent_def == fentry.parent_mod_def`
                    // (patched by `link_module_files`); crate-root files use `u32::MAX`.
                    let file_root_parent = fentry.parent_mod_def;
                    synced = true;
                    for d in view.defs() {
                        if d.file_id != file_id || d.parent_def != file_root_parent {
                            continue;
                        }
                        let ds = d.span_start;
                        let de = d.span_start.saturating_add(d.span_len);
                        if de >= range_start && ds <= range_end {
                            lo = lo.min(ds);
                            hi = hi.max(de);
                        }
                    }
                }
            }

            if synced {
                if lo == u32::MAX {
                    if viewport_items_only {
                        return crate::syntax_tree::SyntaxTree::empty();
                    }
                } else {
                    let covers_query =
                        viewport_items_only || (lo <= range_start && range_end <= hi);
                    let hi_adj = hi.saturating_add(insert_delta as u32);
                    let span_bytes = hi_adj.saturating_sub(lo) as usize;
                    if covers_query
                        && span_bytes > 0
                        && span_bytes * 2 < src.len()
                        && (hi_adj as usize) <= src.len()
                        && src.is_char_boundary(lo as usize)
                        && src.is_char_boundary(hi_adj as usize)
                    {
                        return crate::syntax_tree::SyntaxTree::build_for_slice_range_with_edition(
                            src,
                            lo,
                            hi_adj,
                            range_start,
                            range_end.saturating_add(insert_delta as u32),
                            max_bodies,
                            edition,
                        );
                    }
                }
            }
        }
        crate::syntax_tree::SyntaxTree::build_for_range_with_edition(
            src,
            range_start,
            range_end.saturating_add(insert_delta as u32),
            max_bodies,
            edition,
        )
    }

    /// Lightweight zero-allocation `DefKind` read for either a shard `DefRecord` or a live `OverlayDef`.
    #[inline]
    pub(crate) fn def_kind(
        &self,
        id: GlobalDefId,
        overlay: Option<&DirtyOverlay>,
    ) -> Option<DefKind> {
        if is_overlay_def(id.local_def) {
            return overlay?.get_def(id).map(|(_, odef)| odef.kind);
        }
        let shard = self.cache.get_shard(id.crate_id)?;
        let view = shard.view();
        view.defs()
            .get(id.local_def as usize)
            .map(|rec| unpack_kind(rec.kind_flags))
    }

    /// Encode the defining module scope of `id` into `TypeExpr::origin`'s `(u16, u32)` compact
    /// tag. For shard defs or file-root overlay defs, returns `(id.crate_id, owner_mod)`. For
    /// overlay defs inside inline `mod { ... }` scopes, stores `(id.crate_id, id.local_def)` (which
    /// carries `OVERLAY_DEF_TAG`) so `decode_origin_scope` recovers `(owning_mod, &inline_mod_path)`
    /// in O(1) with zero extra bytes in `TypeExpr`.
    #[inline]
    pub(crate) fn origin_scope_for_def(
        &self,
        id: GlobalDefId,
        owner_mod: u32,
        overlay: Option<&DirtyOverlay>,
    ) -> (u16, u32) {
        if is_overlay_def(id.local_def)
            && let Some(ov) = overlay
            && let Some((_, odef)) = ov.get_def(id)
            && !odef.inline_mod_path.is_empty()
        {
            return (id.crate_id, id.local_def);
        }
        (id.crate_id, owner_mod)
    }

    /// Decode a `TypeExpr::origin` `(orig_crate, raw_orig_mod)` tag back into
    /// `(orig_crate, shard_owning_mod, inline_mod_path)` in O(1).
    #[inline]
    pub(crate) fn decode_origin_scope(
        orig_crate: u16,
        raw_orig_mod: u32,
        overlay: Option<&DirtyOverlay>,
    ) -> (u16, u32, &[String]) {
        if is_overlay_def(raw_orig_mod)
            && let Some(ov) = overlay
            && let Some((of, odef)) = ov.get_def(GlobalDefId {
                crate_id: orig_crate,
                local_def: raw_orig_mod,
            })
        {
            return (orig_crate, of.owning_mod, &odef.inline_mod_path);
        }
        (orig_crate, raw_orig_mod, &[])
    }

    /// Uniform metadata read for either a shard `DefRecord` or a live `OverlayDef`.
    pub(crate) fn def_info(
        &self,
        id: GlobalDefId,
        overlay: Option<&DirtyOverlay>,
    ) -> Option<DefSummary> {
        if is_overlay_def(id.local_def) {
            let ov = overlay?;
            let (of, odef) = ov.get_def(id)?;
            return Some(DefSummary {
                kind: odef.kind,
                vis: odef.vis,
                name: odef.name.clone(),
                signature: odef.signature.clone(),
                owner_mod: of.owning_mod,
                parent_def: odef.parent_overlay.map(|p| of.global_def_id(p)),
                has_self_param: odef.has_self_param,
                param_count: odef.param_count,
            });
        }
        let shard = self.cache.get_shard(id.crate_id)?;
        let view = shard.view();
        let rec = view.defs().get(id.local_def as usize)?;
        let (_, param_count, sig) = view.def_sig_meta(rec);
        Some(DefSummary {
            kind: unpack_kind(rec.kind_flags),
            vis: unpack_vis(rec.kind_flags),
            name: strip_raw_ident(view.def_name(rec)).to_owned(),
            signature: sig.to_owned(),
            owner_mod: Self::def_owner_mod_fast(&view, id.local_def),
            parent_def: (rec.parent_def != u32::MAX).then_some(GlobalDefId {
                crate_id: id.crate_id,
                local_def: rec.parent_def,
            }),
            has_self_param: (rec.kind_flags & DEF_FLAG_HAS_SELF_PARAM) != 0,
            param_count: (param_count != PARAM_COUNT_UNKNOWN).then_some(param_count),
        })
    }

    /// Canonical owning module path (`"crate"` or `"crate::a::b"`) for either a shard or overlay def.
    pub(crate) fn def_module_path(
        &self,
        id: GlobalDefId,
        overlay: Option<&DirtyOverlay>,
    ) -> Option<String> {
        if is_overlay_def(id.local_def) {
            let ov = overlay?;
            let (of, odef) = ov.get_def(id)?;
            return Some(if odef.inline_mod_path.is_empty() {
                of.base_module_path.clone()
            } else {
                format!(
                    "{}::{}",
                    of.base_module_path,
                    odef.inline_mod_path.join("::")
                )
            });
        }
        let shard = self.cache.get_shard(id.crate_id)?;
        let view = shard.view();
        if (id.local_def as usize) >= view.defs().len() {
            return None;
        }
        let owner_mod = Self::def_owner_mod_fast(&view, id.local_def);
        Some(Self::module_path_fast(&view, owner_mod))
    }

    /// Verify that an overlay def and a shard def in the same crate originate from the same source file.
    pub(crate) fn def_file_provenance_matches(
        &self,
        overlay_id: GlobalDefId,
        shard_id: GlobalDefId,
        overlay: Option<&DirtyOverlay>,
    ) -> bool {
        if overlay_id.crate_id != shard_id.crate_id {
            return false;
        }
        let Some(ov) = overlay else {
            return false;
        };
        let Some((of, odef)) = ov.get_def(overlay_id) else {
            return false;
        };
        let Some(shard) = self.cache.get_shard(shard_id.crate_id) else {
            return false;
        };
        let view = shard.view();
        let Some(srec) = view.defs().get(shard_id.local_def as usize) else {
            return false;
        };
        if odef.source_file_idx == 0 {
            if of.file_id != u16::MAX && srec.file_id == of.file_id {
                return true;
            }
            let shard_path = std::path::Path::new(view.file_path(srec.file_id));
            of.path == shard_path
                || rsym_store::canonicalize_clean(&of.path)
                    == rsym_store::canonicalize_clean(shard_path)
        } else {
            let (ov_path, _) = of.source_for_def(odef);
            let shard_path = std::path::Path::new(view.file_path(srec.file_id));
            ov_path == shard_path
                || rsym_store::canonicalize_clean(ov_path)
                    == rsym_store::canonicalize_clean(shard_path)
        }
    }

    /// Direct child defs of a struct/enum/trait/impl (works uniformly for shard & overlay).
    pub(crate) fn def_children(
        &self,
        id: GlobalDefId,
        overlay: Option<&DirtyOverlay>,
    ) -> Vec<GlobalDefId> {
        if is_overlay_def(id.local_def) {
            let Some(ov) = overlay else {
                return Vec::new();
            };
            let Some((of, odef)) = ov.get_def(id) else {
                return Vec::new();
            };
            return of
                .children_of(odef.idx)
                .into_iter()
                .filter(|c| self.is_overlay_def_cfg_active(of, c))
                .map(|c| of.global_def_id(c.idx))
                .collect();
        }
        let Some(tree) = self.get_mod_tree(id.crate_id) else {
            return Vec::new();
        };
        tree.parent_children(id.local_def)
            .map(|kids| {
                kids.iter()
                    .map(|&local_def| GlobalDefId {
                        crate_id: id.crate_id,
                        local_def,
                    })
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Zero-`CrateModTree` scan of direct child defs of a `struct`/`enum`/`union`/`trait`/`impl`
    /// directly over contiguous lexical `DefRecord`s in the shard (avoids building full crate
    /// module trees on `core`/`alloc`/deps during completion!).
    pub(crate) fn direct_children_fast(
        &self,
        id: GlobalDefId,
        overlay: Option<&DirtyOverlay>,
    ) -> Vec<GlobalDefId> {
        if is_overlay_def(id.local_def) {
            return self.def_children(id, overlay);
        }
        if let Some(mt) = self.get_cached_mod_tree(id.crate_id) {
            return mt
                .parent_children(id.local_def)
                .unwrap_or(&[])
                .iter()
                .map(|&idx| GlobalDefId {
                    crate_id: id.crate_id,
                    local_def: idx,
                })
                .collect();
        }
        let Some(shard) = self.cache.get_shard(id.crate_id) else {
            return Vec::new();
        };
        let view = shard.view();
        let defs = view.defs();
        let pid = id.local_def as usize;
        let Some(pdef) = defs.get(pid) else {
            return Vec::new();
        };
        let p_file = pdef.file_id;
        let p_end = pdef.span_start.saturating_add(pdef.span_len);
        let mut out = Vec::new();
        let mut stop_idx = defs.len();
        for (idx, cdef) in defs.iter().enumerate().skip(pid + 1) {
            if cdef.file_id != p_file || cdef.span_start >= p_end {
                stop_idx = idx;
                break;
            }
            if cdef.parent_def == id.local_def {
                let (cfg_id, _) = view.def_sig(cdef);
                if self.world().is_cfg_active(id.crate_id, cfg_id) {
                    out.push(GlobalDefId {
                        crate_id: id.crate_id,
                        local_def: idx as u32,
                    });
                }
            }
        }
        // Also pick up macro-expanded children appended at the shard's def tail (`parent_def == id.local_def`).
        if stop_idx < defs.len() && defs.len() <= 32_768 {
            for (idx, cdef) in defs.iter().enumerate().skip(stop_idx) {
                if cdef.parent_def == id.local_def {
                    let (cfg_id, _) = view.def_sig(cdef);
                    if self.world().is_cfg_active(id.crate_id, cfg_id) {
                        out.push(GlobalDefId {
                            crate_id: id.crate_id,
                            local_def: idx as u32,
                        });
                    }
                }
            }
        }
        out
    }

    /// Zero-`CrateModTree` lookup of direct children of `parent` named `name` via FST + shard `parent_def`.
    pub(crate) fn find_direct_child_by_name(
        &self,
        parent: GlobalDefId,
        name: &str,
        prefer_methods: bool,
        overlay: Option<&DirtyOverlay>,
    ) -> Vec<GlobalDefId> {
        let clean = strip_raw_ident(name);
        let mut out = Vec::new();
        if is_overlay_def(parent.local_def) {
            if let Some(ov) = overlay
                && let Some((of, odef)) = ov.get_def(parent)
            {
                for c in of.children_of(odef.idx) {
                    if strip_raw_ident(&c.name) == clean
                        && (!prefer_methods || c.kind == DefKind::Fn)
                        && self.is_overlay_def_cfg_active(of, c)
                    {
                        push_unique(&mut out, of.global_def_id(c.idx));
                    }
                }
            }
            return out;
        }
        let Some(shard) = self.cache.get_shard(parent.crate_id) else {
            return out;
        };
        let view = shard.view();
        let defs = view.defs();
        let raw = format!("r#{clean}");
        for lookup in [clean, raw.as_str()] {
            for (cid, ldef, kind) in self.world().lookup_exact_symbol(lookup) {
                if cid != parent.crate_id || (prefer_methods && kind != DefKind::Fn) {
                    continue;
                }
                if let Some(d) = defs.get(ldef as usize)
                    && d.parent_def == parent.local_def
                {
                    let (cfg_id, _) = view.def_sig(d);
                    if self.world().is_cfg_active(cid, cfg_id) {
                        push_unique(
                            &mut out,
                            GlobalDefId {
                                crate_id: cid,
                                local_def: ldef,
                            },
                        );
                    }
                }
            }
        }
        out
    }
}

fn push_unique<T: PartialEq>(vec: &mut Vec<T>, item: T) {
    if !vec.contains(&item) {
        vec.push(item);
    }
}

fn hash_assoc(ty_name: &str, item_name: &str) -> u64 {
    let mut h: u64 = 0x517c_c1b7_2722_0a95;
    for &b in ty_name.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h ^= 0xfe;
    h = h.wrapping_mul(0x100000001b3);
    for &b in item_name.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn hash_step_module(next_seg: &str, tail: &[&str], same_crate: bool) -> u64 {
    let mut h: u64 = if same_crate {
        0x243f_6a88_85a3_08d3
    } else {
        0x1319_8a2e_0370_7344
    };
    for &b in next_seg.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h ^= 0xfe;
    h = h.wrapping_mul(0x100000001b3);
    for s in tail {
        for &b in s.as_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        h ^= 0xff;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn hash_segments(segments: &[&str], is_global: bool) -> u64 {
    let mut h: u64 = if is_global {
        0x9e3779b97f4a7c15
    } else {
        0xcbf29ce484222325
    };
    for s in segments {
        for &b in s.as_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        h ^= 0xff;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Expected `DefKind` for fast zero-`CrateModTree` sysroot prelude lookup.
fn std_prelude_expected_kind(name: &str) -> Option<DefKind> {
    match name {
        "Vec" | "String" | "Box" => Some(DefKind::Struct),
        "Option" | "Result" => Some(DefKind::Enum),
        "Some" | "None" | "Ok" | "Err" => Some(DefKind::Variant),
        "drop" | "size_of" | "size_of_val" | "align_of" | "align_of_val" => Some(DefKind::Fn),
        "ToString"
        | "ToOwned"
        | "Clone"
        | "Copy"
        | "Send"
        | "Sync"
        | "Sized"
        | "Unpin"
        | "Default"
        | "Drop"
        | "Fn"
        | "FnMut"
        | "FnOnce"
        | "AsyncFn"
        | "AsyncFnMut"
        | "AsyncFnOnce"
        | "From"
        | "Into"
        | "TryFrom"
        | "TryInto"
        | "AsRef"
        | "AsMut"
        | "Iterator"
        | "IntoIterator"
        | "DoubleEndedIterator"
        | "ExactSizeIterator"
        | "Extend"
        | "FromIterator"
        | "PartialEq"
        | "Eq"
        | "PartialOrd"
        | "Ord"
        | "Future"
        | "IntoFuture" => Some(DefKind::Trait),
        _ => None,
    }
}

/// Canonical `(crate_name, path_segments)` candidates for edition-aware Rust std prelude items.
fn std_prelude_paths_for_edition(
    name: &str,
    edition: u16,
) -> Option<&'static [(&'static str, &'static [&'static str])]> {
    match name {
        "Future" | "IntoFuture" if edition < 2024 => return None,
        "TryFrom" | "TryInto" | "FromIterator" if edition < 2021 => return None,
        _ => {}
    }
    let entries: &'static [(&'static str, &'static [&'static str])] = match name {
        "Vec" => &[("alloc", &["vec", "Vec"]), ("std", &["vec", "Vec"])],
        "String" => &[
            ("alloc", &["string", "String"]),
            ("std", &["string", "String"]),
        ],
        "ToString" => &[
            ("alloc", &["string", "ToString"]),
            ("std", &["string", "ToString"]),
        ],
        "ToOwned" => &[
            ("alloc", &["borrow", "ToOwned"]),
            ("std", &["borrow", "ToOwned"]),
        ],
        "Box" => &[("alloc", &["boxed", "Box"]), ("std", &["boxed", "Box"])],
        "Option" => &[
            ("core", &["option", "Option"]),
            ("std", &["option", "Option"]),
        ],
        "Some" => &[
            ("core", &["option", "Option", "Some"]),
            ("std", &["option", "Option", "Some"]),
        ],
        "None" => &[
            ("core", &["option", "Option", "None"]),
            ("std", &["option", "Option", "None"]),
        ],
        "Result" => &[
            ("core", &["result", "Result"]),
            ("std", &["result", "Result"]),
        ],
        "Ok" => &[
            ("core", &["result", "Result", "Ok"]),
            ("std", &["result", "Result", "Ok"]),
        ],
        "Err" => &[
            ("core", &["result", "Result", "Err"]),
            ("std", &["result", "Result", "Err"]),
        ],
        "Clone" => &[("core", &["clone", "Clone"]), ("std", &["clone", "Clone"])],
        "Copy" => &[("core", &["marker", "Copy"]), ("std", &["marker", "Copy"])],
        "Send" => &[("core", &["marker", "Send"]), ("std", &["marker", "Send"])],
        "Sync" => &[("core", &["marker", "Sync"]), ("std", &["marker", "Sync"])],
        "Sized" => &[
            ("core", &["marker", "Sized"]),
            ("std", &["marker", "Sized"]),
        ],
        "Unpin" => &[
            ("core", &["marker", "Unpin"]),
            ("std", &["marker", "Unpin"]),
        ],
        "Default" => &[
            ("core", &["default", "Default"]),
            ("std", &["default", "Default"]),
        ],
        "Drop" => &[("core", &["ops", "Drop"]), ("std", &["ops", "Drop"])],
        "drop" => &[("core", &["mem", "drop"]), ("std", &["mem", "drop"])],
        "size_of" => &[("core", &["mem", "size_of"]), ("std", &["mem", "size_of"])],
        "size_of_val" => &[
            ("core", &["mem", "size_of_val"]),
            ("std", &["mem", "size_of_val"]),
        ],
        "align_of" => &[
            ("core", &["mem", "align_of"]),
            ("std", &["mem", "align_of"]),
        ],
        "align_of_val" => &[
            ("core", &["mem", "align_of_val"]),
            ("std", &["mem", "align_of_val"]),
        ],
        "Fn" => &[("core", &["ops", "Fn"]), ("std", &["ops", "Fn"])],
        "FnMut" => &[("core", &["ops", "FnMut"]), ("std", &["ops", "FnMut"])],
        "FnOnce" => &[("core", &["ops", "FnOnce"]), ("std", &["ops", "FnOnce"])],
        "AsyncFn" => &[("core", &["ops", "AsyncFn"]), ("std", &["ops", "AsyncFn"])],
        "AsyncFnMut" => &[
            ("core", &["ops", "AsyncFnMut"]),
            ("std", &["ops", "AsyncFnMut"]),
        ],
        "AsyncFnOnce" => &[
            ("core", &["ops", "AsyncFnOnce"]),
            ("std", &["ops", "AsyncFnOnce"]),
        ],
        "From" => &[
            ("core", &["convert", "From"]),
            ("std", &["convert", "From"]),
        ],
        "Into" => &[
            ("core", &["convert", "Into"]),
            ("std", &["convert", "Into"]),
        ],
        "TryFrom" => &[
            ("core", &["convert", "TryFrom"]),
            ("std", &["convert", "TryFrom"]),
        ],
        "TryInto" => &[
            ("core", &["convert", "TryInto"]),
            ("std", &["convert", "TryInto"]),
        ],
        "AsRef" => &[
            ("core", &["convert", "AsRef"]),
            ("std", &["convert", "AsRef"]),
        ],
        "AsMut" => &[
            ("core", &["convert", "AsMut"]),
            ("std", &["convert", "AsMut"]),
        ],
        "Iterator" => &[
            ("core", &["iter", "Iterator"]),
            ("std", &["iter", "Iterator"]),
        ],
        "IntoIterator" => &[
            ("core", &["iter", "IntoIterator"]),
            ("std", &["iter", "IntoIterator"]),
        ],
        "DoubleEndedIterator" => &[
            ("core", &["iter", "DoubleEndedIterator"]),
            ("std", &["iter", "DoubleEndedIterator"]),
        ],
        "ExactSizeIterator" => &[
            ("core", &["iter", "ExactSizeIterator"]),
            ("std", &["iter", "ExactSizeIterator"]),
        ],
        "Extend" => &[("core", &["iter", "Extend"]), ("std", &["iter", "Extend"])],
        "FromIterator" => &[
            ("core", &["iter", "FromIterator"]),
            ("std", &["iter", "FromIterator"]),
        ],
        "PartialEq" => &[
            ("core", &["cmp", "PartialEq"]),
            ("std", &["cmp", "PartialEq"]),
        ],
        "Eq" => &[("core", &["cmp", "Eq"]), ("std", &["cmp", "Eq"])],
        "PartialOrd" => &[
            ("core", &["cmp", "PartialOrd"]),
            ("std", &["cmp", "PartialOrd"]),
        ],
        "Ord" => &[("core", &["cmp", "Ord"]), ("std", &["cmp", "Ord"])],
        "Future" => &[
            ("core", &["future", "Future"]),
            ("std", &["future", "Future"]),
        ],
        "IntoFuture" => &[
            ("core", &["future", "IntoFuture"]),
            ("std", &["future", "IntoFuture"]),
        ],
        _ => return None,
    };
    Some(entries)
}
