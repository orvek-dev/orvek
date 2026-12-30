//! Engine lifecycle, workspace freshness, background indexing, and LSP notifications.

use super::*;

/// Zero-heap equality check between a file on disk and an in-memory UTF-8 text slice.
/// Avoids allocating large throwaway `Vec<u8>` buffers during `didOpen` of 100–500 KiB files.
pub(super) fn file_matches_text(path: &Path, expected_str: &str) -> bool {
    let expected = expected_str.as_bytes();
    let Ok(mut f) = fs::File::open(path) else {
        return false;
    };
    let Ok(md) = f.metadata() else {
        return false;
    };
    if md.len() != expected.len() as u64 {
        return false;
    }
    let mut buf = [0u8; 8192];
    let mut off = 0usize;
    loop {
        match f.read(&mut buf) {
            Ok(0) => return off == expected.len(),
            Ok(n) => {
                if off + n > expected.len() || expected[off..off + n] != buf[..n] {
                    return false;
                }
                off += n;
            }
            Err(_) => return false,
        }
    }
}

pub(super) enum VerifiedOpen {
    Loaded(
        Arc<NavEngine>,
        FileSig,
        Vec<WsCrateManifestSnapshot>,
        Option<String>,
        Vec<(u16, Vec<String>)>,
    ),
    Incompatible(FileSig),
    Unavailable,
}

pub(super) fn attach_verified_world_plan(
    engine: &NavEngine,
    vp: rsym_index::VerifiedWorldPlan,
    cargo_cfg: &CargoConfig,
) {
    let base_cfg = vp
        .host_cfg_raw
        .as_deref()
        .map(CfgOptions::from_rustc_print_cfg)
        .unwrap_or_else(|| {
            cargo_cfg
                .target
                .as_deref()
                .map(CfgOptions::target_fallback)
                .unwrap_or_else(CfgOptions::host_fallback)
        });
    engine.set_world_cfg(base_cfg, vp.ws_crate_features);
}

pub(super) fn open_verified_engine(
    world_path: &Path,
    manifest_path: &Path,
    include_std: bool,
    allow_proc_macros: bool,
    cargo_cfg: &CargoConfig,
) -> VerifiedOpen {
    const MAX_OPEN_RETRIES: usize = 3;
    for _ in 0..MAX_OPEN_RETRIES {
        match rsym_index::check_world_identity(
            world_path,
            manifest_path,
            include_std,
            allow_proc_macros,
            cargo_cfg,
        ) {
            rsym_index::WorldIdentityCheck::Compatible { world_sig, plan } => {
                let Ok(eng) = NavEngine::open(world_path) else {
                    continue;
                };
                // Re-stat AFTER opening and verify the mapped byte length matches `world_sig.0`
                // so another client cannot atomically swap `world.ridx` mid-open and pair
                // generation A metadata with generation B bytes.
                if world_file_sig(world_path) != Some(world_sig)
                    || eng.world().byte_len() as u64 != world_sig.0
                {
                    continue;
                }
                // Bind the minimal active cfg/feature table immediately to this engine instance so
                // subsequent edits remain isolated even if another client overwrites `.rsym/plan.json`.
                let (manifest_snap, host_cfg_raw, ws_crate_features) = if let Some(vp) = plan {
                    let snap = vp.ws_manifest_snapshot.clone();
                    let hcfg = vp.host_cfg_raw.clone();
                    let feats = vp.ws_crate_features.clone();
                    attach_verified_world_plan(&eng, vp, cargo_cfg);
                    (snap, hcfg, feats)
                } else if let Some(vp) =
                    rsym_index::read_verified_world_plan_for_sig(world_path, world_sig)
                {
                    let snap = vp.ws_manifest_snapshot.clone();
                    let hcfg = vp.host_cfg_raw.clone();
                    let feats = vp.ws_crate_features.clone();
                    attach_verified_world_plan(&eng, vp, cargo_cfg);
                    (snap, hcfg, feats)
                } else {
                    (Vec::new(), None, Vec::new())
                };
                return VerifiedOpen::Loaded(
                    Arc::new(eng),
                    world_sig,
                    manifest_snap,
                    host_cfg_raw,
                    ws_crate_features,
                );
            }
            rsym_index::WorldIdentityCheck::Incompatible { world_sig } => {
                return VerifiedOpen::Incompatible(world_sig);
            }
            rsym_index::WorldIdentityCheck::PendingOrMissing => {
                return VerifiedOpen::Unavailable;
            }
        }
    }
    VerifiedOpen::Unavailable
}

pub(super) struct VerifiedPublishedWorld {
    pub(super) engine: Arc<NavEngine>,
    pub(super) world_sig: FileSig,
    pub(super) ws_manifest_snapshot: Vec<WsCrateManifestSnapshot>,
    pub(super) verified_file_sigs: Option<Vec<(PathBuf, FileSig)>>,
    pub(super) host_cfg_raw: Option<String>,
    pub(super) ws_crate_features: Vec<(u16, Vec<String>)>,
}

/// Unified verified-open routine for ALL post-index publication paths (in-process fast-only,
/// in-process full/incremental, and isolated child). Verifies that the mapped `MmapWorld`
/// matches the report's expected `world_sig` before attaching report metadata; on concurrent
/// generation replacement, falls back to `open_verified_engine` and NEVER pairs generation A
/// metadata/signatures with generation B bytes.
pub(super) fn open_engine_for_published_report(
    opts: &IndexOptions,
    expected_sig: Option<FileSig>,
    report_plan: Option<rsym_index::VerifiedWorldPlan>,
    report_manifest_snapshot: Vec<WsCrateManifestSnapshot>,
    report_verified_sigs: Option<Vec<(PathBuf, FileSig)>>,
) -> Option<VerifiedPublishedWorld> {
    if let (Some(exp_sig), Some(vp)) = (expected_sig, report_plan)
        && world_file_sig(&opts.world_path) == Some(exp_sig)
        && let Ok(eng) = NavEngine::open(&opts.world_path)
        && world_file_sig(&opts.world_path) == Some(exp_sig)
        && eng.world().byte_len() as u64 == exp_sig.0
    {
        let snap = if vp.ws_manifest_snapshot.is_empty() {
            report_manifest_snapshot
        } else {
            vp.ws_manifest_snapshot.clone()
        };
        let host_cfg_raw = vp.host_cfg_raw.clone();
        let ws_crate_features = vp.ws_crate_features.clone();
        attach_verified_world_plan(&eng, vp, &opts.cargo_cfg);
        return Some(VerifiedPublishedWorld {
            engine: Arc::new(eng),
            world_sig: exp_sig,
            ws_manifest_snapshot: snap,
            verified_file_sigs: report_verified_sigs,
            host_cfg_raw,
            ws_crate_features,
        });
    }

    match open_verified_engine(
        &opts.world_path,
        &opts.manifest_path,
        opts.include_std,
        opts.allow_proc_macros,
        &opts.cargo_cfg,
    ) {
        VerifiedOpen::Loaded(eng, actual_sig, snap, host_cfg_raw, ws_crate_features) => {
            let same_gen = expected_sig == Some(actual_sig);
            Some(VerifiedPublishedWorld {
                engine: eng,
                world_sig: actual_sig,
                ws_manifest_snapshot: if same_gen && !report_manifest_snapshot.is_empty() {
                    report_manifest_snapshot
                } else {
                    snap
                },
                verified_file_sigs: if same_gen { report_verified_sigs } else { None },
                host_cfg_raw,
                ws_crate_features,
            })
        }
        _ => None,
    }
}

pub(super) fn ensure_engine_world_cfg_loaded(
    engine: &NavEngine,
    world_path: &Path,
    expected_sig: Option<FileSig>,
    cargo_cfg: &CargoConfig,
) {
    if engine.has_world_cfg() {
        return;
    }
    let Some(expected_sig) = expected_sig else {
        return;
    };
    // Avoid reading `plan.json` when another client has already replaced `world.ridx` with a
    // different snapshot/config; `read_verified_world_plan_for_sig` additionally verifies
    // `plan.world_sig == expected_sig` inside `plan.json` to close TOCTOU races.
    if world_file_sig(world_path) != Some(expected_sig) {
        return;
    }
    if let Some(vp) = rsym_index::read_verified_world_plan_for_sig(world_path, expected_sig) {
        attach_verified_world_plan(engine, vp, cargo_cfg);
    }
}

/// Reload `NavEngine` in `< 1 ms` if an external process (e.g. AI agent CLI or another worktree)
/// atomically published a newer compatible `world.ridx` snapshot.
pub(super) fn maybe_reload_external_world(state: &mut ServerState) -> Option<Arc<NavEngine>> {
    if state.indexing_in_flight {
        return None;
    }
    let cur_sig = world_file_sig(&state.world_path)?;
    if Some(cur_sig) == state.world_file_sig || Some(cur_sig) == state.rejected_world_sig {
        return None;
    }
    let compat = rsym_index::check_index_compatibility(
        &state.world_path,
        Some(&state.manifest_path),
        Some(&state.ws_root),
        Some(state.include_std),
        state.allow_proc_macros,
        Some(&state.cargo_cfg),
        false,
    );
    match compat.status {
        rsym_index::IndexCompatibility::Fresh
        | rsym_index::IndexCompatibility::Stale(
            rsym_index::StaleReason::SourceChanged | rsym_index::StaleReason::GeneratedFileChanged,
        ) => {}
        rsym_index::IndexCompatibility::Incompatible(_)
        | rsym_index::IndexCompatibility::Stale(
            rsym_index::StaleReason::CargoConfigChanged
            | rsym_index::StaleReason::ToolchainChanged
            | rsym_index::StaleReason::WorkspaceRootChanged { .. },
        ) => {
            state.rejected_world_sig = Some(cur_sig);
            return None;
        }
        _ => return None,
    }
    match open_verified_engine(
        &state.world_path,
        &state.manifest_path,
        state.include_std,
        state.allow_proc_macros,
        &state.cargo_cfg,
    ) {
        VerifiedOpen::Loaded(new_engine, sig, manifest_snap, host_cfg_raw, ws_crate_features) => {
            if !compat.status.is_fresh()
                && !rsym_index::world_required_shards_valid(new_engine.world())
            {
                return None;
            }
            let same_world_hash = state.engine_state == EngineState::Full
                && state.active_degraded_world.is_none()
                && state
                    .engine
                    .as_ref()
                    .is_some_and(|cur| cur.world().checksum() == new_engine.world().checksum());
            if same_world_hash {
                state.world_file_sig = Some(sig);
                state.rejected_world_sig = None;
                refresh_freshness_from_stamp(state);
                prune_observed_disk_changes(state);
                return None;
            }
            let non_ws_dirs = non_workspace_crate_dirs(new_engine.world());
            state.effective_cargo_cfg.apply_indexed_world(
                new_engine.world(),
                host_cfg_raw,
                ws_crate_features,
            );
            state.active_cfg = state
                .effective_cargo_cfg
                .build_in_process_cfg(&state.ws_root);
            state
                .diag_runner
                .set_effective_cargo_cfg(state.effective_cargo_cfg.clone());
            let old_engine = state.engine.replace(new_engine);
            let had_degraded = state.active_degraded_world.is_some();
            state.engine_state = EngineState::Full;
            state.non_ws_crate_dirs = non_ws_dirs;
            state.full_manifest_snapshot = manifest_snap;
            let retired = if had_degraded {
                drop(old_engine);
                cleanup_degraded_world(&mut state.active_degraded_world);
                None
            } else {
                old_engine
            };
            state.retry_attempt = 0;
            state.next_retry_at = None;
            state.last_error_notice_key = None;
            state.world_file_sig = Some(sig);
            state.rejected_world_sig = None;
            state.world_gen = state.world_gen.wrapping_add(1);
            refresh_freshness_from_stamp(state);
            prune_observed_disk_changes(state);
            reconcile_docs_after_world_swap(state);
            retired
        }
        VerifiedOpen::Incompatible(sig) => {
            state.rejected_world_sig = Some(sig);
            None
        }
        VerifiedOpen::Unavailable => None,
    }
}

pub(super) fn prune_observed_disk_changes(state: &mut ServerState) {
    state
        .observed_disk_changes
        .retain(|k, v| state.indexed_file_sigs.get(k) != Some(v));
}

/// Capture document versions ONLY for open files whose live buffer matches disk (clean or just
/// saved), so stale disk-based Cargo diagnostics are NEVER falsely treated as matching an unsaved
/// dirty buffer when another file is saved.
#[cfg(test)]
pub(super) fn capture_cargo_diag_doc_versions(state: &ServerState) -> FxHashMap<PathBuf, u64> {
    let mut versions = FxHashMap::default();
    for (key, doc) in &state.docs {
        if (!doc.is_dirty || file_matches_text(&doc.path, &doc.text))
            && let Some(&ver) = state.doc_versions.get(key)
        {
            versions.insert(key.clone(), ver);
        }
    }
    versions
}

/// Capture both server monotonic versions and client LSP versions for clean/disk-matching open
/// files in a single pass (only called when Cargo diagnostics are enabled!).
pub(super) fn capture_cargo_diag_doc_state(
    state: &ServerState,
) -> (FxHashMap<PathBuf, u64>, FxHashMap<PathBuf, Option<i32>>) {
    let mut doc_versions = FxHashMap::default();
    let mut client_versions = FxHashMap::default();
    for (key, doc) in &state.docs {
        if !doc.is_dirty || file_matches_text(&doc.path, &doc.text) {
            if let Some(&ver) = state.doc_versions.get(key) {
                doc_versions.insert(key.clone(), ver);
            }
            client_versions.insert(key.clone(), state.client_versions.get(key).copied());
        }
    }
    (doc_versions, client_versions)
}

fn clear_reconciled_doc_versions(state: &mut ServerState, cleaned_keys: Vec<PathBuf>) {
    if cleaned_keys.is_empty() {
        return;
    }
    let versions = Arc::make_mut(&mut state.doc_versions);
    let mut normalize_qf_keys: Vec<PathBuf> = Vec::new();
    for key in &cleaned_keys {
        if let Some(prev_ver) = versions.remove(key) {
            if state.cargo_diag_doc_versions.get(key) == Some(&prev_ver) {
                state.cargo_diag_doc_versions.remove(key);
            }
            let cur_client_ver = state.client_versions.get(key).copied();
            if state
                .compiler_quick_fix_bindings
                .get(key)
                .is_some_and(|b| b.doc_version == prev_ver && b.client_version == cur_client_ver)
            {
                normalize_qf_keys.push(key.clone());
            }
        }
    }
    if !normalize_qf_keys.is_empty() {
        let bindings = Arc::make_mut(&mut state.compiler_quick_fix_bindings);
        for key in normalize_qf_keys {
            if let Some(b) = bindings.get_mut(&key) {
                b.doc_version = 0;
            }
        }
    }
}

pub(super) fn reconcile_docs_after_world_swap(state: &mut ServerState) {
    let mut cleaned_keys: Vec<PathBuf> = Vec::new();
    for (key, doc) in &mut state.docs {
        doc.parsed = None;
        // Once the freshly published `world.ridx` catches up to disk, drop `is_dirty` on clean buffers.
        if doc.is_dirty && file_matches_text(&doc.path, &doc.text) {
            doc.is_dirty = false;
            cleaned_keys.push(key.clone());
        }
    }
    clear_reconciled_doc_versions(state, cleaned_keys);
    state.syntax_rt.last_checked_sig.clear();
    state.dirty_overlay_stale = true;
}

/// Reconcile only open dirty buffers whose disk content now matches their in-memory text
/// without wiping `parsed` overlays for other dirty buffers (used on no-op world refreshes).
pub(super) fn reconcile_clean_docs_without_world_swap(state: &mut ServerState) {
    let mut cleaned_keys: Vec<PathBuf> = Vec::new();
    for (key, doc) in &mut state.docs {
        if doc.is_dirty && file_matches_text(&doc.path, &doc.text) {
            doc.is_dirty = false;
            doc.parsed = None;
            cleaned_keys.push(key.clone());
        }
    }
    if !cleaned_keys.is_empty() {
        clear_reconciled_doc_versions(state, cleaned_keys);
        state.dirty_overlay_stale = true;
    }
}

/// Zero-parse lightweight snapshot for pure-text / skeleton LSP requests (`foldingRange`,
/// `selectionRange`, `matchingBrace`, `openCargoToml`, `runnables`, `codeLens`).
pub(super) fn build_text_snapshot(state: &ServerState) -> QuerySnapshot {
    QuerySnapshot {
        root_id: state.root_id,
        ws_root: Arc::clone(&state.ws_root),
        world_path: Arc::new(state.world_path.clone()),
        world_file_sig: state.world_file_sig,
        cargo_cfg: Arc::new(state.cargo_cfg.clone()),
        effective_cargo_cfg: Arc::new(state.effective_cargo_cfg.clone()),
        engine: None,
        extra_workspace_engines: Vec::new(),
        dormant_worlds: Vec::new(),
        other_roots_dirty_files: Arc::new(FxHashSet::default()),
        world_gen: state.world_gen,
        overlay_gen: state.overlay_gen,
        inlay_hints_enabled: state.inlay_hints_enabled,
        inlay_parameter_names: state.inlay_parameter_names,
        outline_active_only: state.outline_active_only,
        max_references: state.max_references,
        max_incoming_calls: state.max_incoming_calls,
        client_caps: state.client_caps.clone(),
        active_cfg: Arc::clone(&state.active_cfg),
        dirty_overlay: Arc::clone(&state.dirty_overlay),
        pending_dirty_docs: Arc::new(Vec::new()),
        open_texts: Arc::clone(&state.open_texts),
        doc_versions: Arc::clone(&state.doc_versions),
        client_versions: Arc::clone(&state.client_versions),
        compiler_quick_fixes: Arc::clone(&state.compiler_quick_fixes),
        compiler_quick_fix_bindings: Arc::clone(&state.compiler_quick_fix_bindings),
        inactive_cfg_files: Arc::clone(&state.inactive_cfg_files),
        stale_disk_files: Arc::clone(&state.stale_disk_files),
        stale_crate_dirs: Arc::clone(&state.stale_crate_dirs),
    }
}

/// Main-loop non-blocking snapshot builder: captures lightweight immutable `(Arc<str>, version)`
/// dirty document descriptors with ZERO skeleton parsing and ZERO disk I/O so the stdio loop
/// never blocks on semantic work; the single query worker materializes missing overlays into its
/// persistent `WorkerOverlayCache`.
pub(super) fn build_lightweight_query_snapshot(state: &mut ServerState) -> QuerySnapshot {
    if state.dirty_overlay_stale {
        let mut dirty_list: Vec<PendingDirtyDoc> = Vec::new();
        for (key, doc) in &state.docs {
            if !doc.is_dirty {
                continue;
            }
            let doc_version = state.doc_versions.get(key).copied().unwrap_or(0);
            dirty_list.push(PendingDirtyDoc {
                key: key.clone(),
                path: doc.path.clone(),
                text: Arc::clone(&doc.text),
                doc_version,
            });
        }
        state.dirty_docs_snapshot = Arc::new(dirty_list);
        state.overlay_gen = state.overlay_gen.wrapping_add(1);
        state.dirty_overlay_stale = false;
    }

    QuerySnapshot {
        root_id: state.root_id,
        ws_root: Arc::clone(&state.ws_root),
        world_path: Arc::new(state.world_path.clone()),
        world_file_sig: state.world_file_sig,
        cargo_cfg: Arc::new(state.cargo_cfg.clone()),
        effective_cargo_cfg: Arc::new(state.effective_cargo_cfg.clone()),
        engine: state.engine.as_ref().map(Arc::clone),
        extra_workspace_engines: Vec::new(),
        dormant_worlds: Vec::new(),
        other_roots_dirty_files: Arc::new(FxHashSet::default()),
        world_gen: state.world_gen,
        overlay_gen: state.overlay_gen,
        inlay_hints_enabled: state.inlay_hints_enabled,
        inlay_parameter_names: state.inlay_parameter_names,
        outline_active_only: state.outline_active_only,
        max_references: state.max_references,
        max_incoming_calls: state.max_incoming_calls,
        client_caps: state.client_caps.clone(),
        active_cfg: Arc::clone(&state.active_cfg),
        dirty_overlay: Arc::new(DirtyOverlay::new()),
        pending_dirty_docs: Arc::clone(&state.dirty_docs_snapshot),
        open_texts: Arc::clone(&state.open_texts),
        doc_versions: Arc::clone(&state.doc_versions),
        client_versions: Arc::clone(&state.client_versions),
        compiler_quick_fixes: Arc::clone(&state.compiler_quick_fixes),
        compiler_quick_fix_bindings: Arc::clone(&state.compiler_quick_fix_bindings),
        inactive_cfg_files: Arc::clone(&state.inactive_cfg_files),
        stale_disk_files: Arc::clone(&state.stale_disk_files),
        stale_crate_dirs: Arc::clone(&state.stale_crate_dirs),
    }
}

/// Synchronously parse dirty documents into `DirtyOverlay` and construct an immutable
/// `QuerySnapshot` (retained for direct synchronous unit-test verification).
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn build_query_snapshot(state: &mut ServerState) -> QuerySnapshot {
    if state.dirty_overlay_stale {
        let mut rebuilt = DirtyOverlay::new();
        if let Some(engine) = &state.engine {
            let mut has_any_dirty = false;
            let mut needs_parse = false;
            for doc in state.docs.values_mut() {
                if !doc.is_dirty {
                    continue;
                }
                has_any_dirty = true;
                if let Some(ref mut of) = doc.parsed {
                    rebuilt.insert_shared(of, true);
                } else {
                    needs_parse = true;
                }
            }
            if needs_parse {
                for doc in state.docs.values_mut() {
                    if !doc.is_dirty || doc.parsed.is_some() {
                        continue;
                    }
                    if let Some(mut of) =
                        engine.parse_overlay_file(&doc.path, Arc::clone(&doc.text))
                    {
                        rebuilt.insert_shared(&mut of, false);
                        doc.parsed = Some(of);
                    }
                }
            }
            if has_any_dirty && state.world_cfg_checked_sig != state.world_file_sig {
                ensure_engine_world_cfg_loaded(
                    engine,
                    &state.world_path,
                    state.world_file_sig,
                    &state.cargo_cfg,
                );
                state.world_cfg_checked_sig = state.world_file_sig;
            }
        }
        state.dirty_overlay = Arc::new(rebuilt);
        state.overlay_gen = state.overlay_gen.wrapping_add(1);
        state.dirty_overlay_stale = false;
    } else if !state.dirty_overlay.is_empty()
        && let Some(engine) = &state.engine
        && !engine.has_world_cfg()
        && state.world_cfg_checked_sig != state.world_file_sig
    {
        ensure_engine_world_cfg_loaded(
            engine,
            &state.world_path,
            state.world_file_sig,
            &state.cargo_cfg,
        );
        state.world_cfg_checked_sig = state.world_file_sig;
    }

    QuerySnapshot {
        root_id: state.root_id,
        ws_root: Arc::clone(&state.ws_root),
        world_path: Arc::new(state.world_path.clone()),
        world_file_sig: state.world_file_sig,
        cargo_cfg: Arc::new(state.cargo_cfg.clone()),
        effective_cargo_cfg: Arc::new(state.effective_cargo_cfg.clone()),
        engine: state.engine.as_ref().map(Arc::clone),
        extra_workspace_engines: Vec::new(),
        dormant_worlds: Vec::new(),
        other_roots_dirty_files: Arc::new(FxHashSet::default()),
        world_gen: state.world_gen,
        overlay_gen: state.overlay_gen,
        inlay_hints_enabled: state.inlay_hints_enabled,
        inlay_parameter_names: state.inlay_parameter_names,
        outline_active_only: state.outline_active_only,
        max_references: state.max_references,
        max_incoming_calls: state.max_incoming_calls,
        client_caps: state.client_caps.clone(),
        active_cfg: Arc::clone(&state.active_cfg),
        dirty_overlay: Arc::clone(&state.dirty_overlay),
        pending_dirty_docs: Arc::new(Vec::new()),
        open_texts: Arc::clone(&state.open_texts),
        doc_versions: Arc::clone(&state.doc_versions),
        client_versions: Arc::clone(&state.client_versions),
        compiler_quick_fixes: Arc::clone(&state.compiler_quick_fixes),
        compiler_quick_fix_bindings: Arc::clone(&state.compiler_quick_fix_bindings),
        inactive_cfg_files: Arc::clone(&state.inactive_cfg_files),
        stale_disk_files: Arc::clone(&state.stale_disk_files),
        stale_crate_dirs: Arc::clone(&state.stale_crate_dirs),
    }
}

pub(super) fn build_capabilities(inlay_hints: bool) -> Value {
    json!({
        "positionEncoding": "utf-16",
        "textDocumentSync": {
            "openClose": true,
            "change": 2,
            "save": { "includeText": false }
        },
        "workspace": {
            "workspaceFolders": {
                "supported": true,
                "changeNotifications": true
            }
        },
        "definitionProvider": true,
        "declarationProvider": true,
        "typeDefinitionProvider": true,
        "implementationProvider": true,
        "referencesProvider": true,
        "documentHighlightProvider": true,
        "hoverProvider": true,
        "signatureHelpProvider": {
            "triggerCharacters": ["(", ","],
            "retriggerCharacters": [","]
        },
        "completionProvider": {
            "triggerCharacters": [".", ":"],
            "resolveProvider": true,
            "completionItem": {
                "labelDetailsSupport": true
            }
        },
        "codeActionProvider": {
            "codeActionKinds": ["quickfix", "refactor"],
            "resolveProvider": true
        },
        "codeLensProvider": {
            "resolveProvider": true
        },
        "renameProvider": {
            "prepareProvider": true
        },
        "documentSymbolProvider": true,
        "workspaceSymbolProvider": true,
        "callHierarchyProvider": true,
        "foldingRangeProvider": true,
        "selectionRangeProvider": true,
        "inlayHintProvider": if inlay_hints {
            json!({ "resolveProvider": true })
        } else {
            json!(false)
        },
        "executeCommandProvider": {
            "commands": [CMD_RETRY_INDEX, CMD_RELOAD_WORKSPACE, CMD_ENABLE_FEATURE]
        },
        "experimental": {
            "hoverRange": true,
            "parentModule": true,
            "childModules": true,
            "matchingBrace": true,
            "externalDocs": true,
            "openCargoToml": true,
            "runnables": true
        }
    })
}

#[cfg(test)]
pub(super) fn build_in_process_cfg(cargo_cfg: &CargoConfig) -> Arc<CfgOptions> {
    EffectiveCargoConfig::from_cargo_config_only(cargo_cfg).build_in_process_cfg(Path::new("."))
}

pub(super) fn parse_init_options(
    init_params: &Value,
    config: &LspConfig,
    default_inlay: bool,
) -> (bool, String, bool, bool, bool, bool, bool, CargoConfig) {
    let mut diag_enabled = !config.diagnostics_forced_off && config.diagnostics;
    let mut check_cmd = resolve_default_check_cmd();
    let mut syntax_diag_enabled =
        !config.syntax_diagnostics_forced_off && config.syntax_diagnostics;
    let mut allow_proc_macros = !config.proc_macros_forced_off && config.allow_proc_macros;
    let mut inlay = default_inlay;
    let mut inlay_param_names = false;
    let mut outline_active_only = true;
    let mut cargo_cfg = config.cargo_cfg.normalized();

    if let Some(opts) = init_params.get("initializationOptions") {
        if opts.get("trustWorkspace").and_then(Value::as_bool) == Some(true) {
            if !config.diagnostics_forced_off {
                diag_enabled = true;
            }
            if !config.proc_macros_forced_off {
                allow_proc_macros = true;
            }
        }
        if let Some(cmd) = opts
            .pointer("/check/command")
            .or_else(|| opts.pointer("/checkOnSave/command"))
            .and_then(Value::as_str)
        {
            check_cmd = normalize_check_cmd(cmd);
        }
        if let Some(d) = opts.get("diagnostics") {
            if let Some(b) = d.as_bool() {
                if !b || !config.diagnostics_forced_off {
                    diag_enabled = b;
                }
            } else if let Some(s) = d.as_str() {
                let lower = s.to_ascii_lowercase();
                if matches!(lower.as_str(), "off" | "0" | "false") {
                    diag_enabled = false;
                } else if !config.diagnostics_forced_off {
                    if lower == "clippy" {
                        diag_enabled = true;
                        check_cmd = "clippy".to_owned();
                    } else if matches!(lower.as_str(), "check" | "on" | "1" | "true") {
                        diag_enabled = true;
                        check_cmd = "check".to_owned();
                    }
                }
            } else if let Some(b) = d
                .get("enable")
                .or_else(|| d.get("enabled"))
                .and_then(Value::as_bool)
                && (!b || !config.diagnostics_forced_off)
            {
                diag_enabled = b;
            }
        }
        if let Some(sd) = opts.get("syntaxDiagnostics") {
            let requested = sd.as_bool().or_else(|| {
                sd.get("enable")
                    .or_else(|| sd.get("enabled"))
                    .and_then(Value::as_bool)
            });
            if let Some(b) = requested
                && (!b || !config.syntax_diagnostics_forced_off)
            {
                syntax_diag_enabled = b;
            }
        }
        if let Some(pm) = opts.get("procMacros") {
            let requested = pm
                .as_bool()
                .or_else(|| pm.get("enable").and_then(Value::as_bool));
            if let Some(b) = requested
                && (!b || !config.proc_macros_forced_off)
            {
                allow_proc_macros = b;
            }
        }
        if let Some(ih) = opts.get("inlayHints") {
            if let Some(b) = ih.as_bool() {
                inlay = b;
            } else {
                if let Some(b) = ih.get("enabled").and_then(Value::as_bool) {
                    inlay = b;
                }
                if let Some(b) = ih.get("parameterNames").and_then(Value::as_bool) {
                    inlay_param_names = b;
                }
            }
        }
        if let Some(mode) = opts
            .pointer("/outline/mode")
            .or_else(|| opts.get("outline").filter(|v| v.is_string()))
            .or_else(|| opts.get("outlineMode"))
            .and_then(Value::as_str)
        {
            if mode.eq_ignore_ascii_case("all") {
                outline_active_only = false;
            } else if mode.eq_ignore_ascii_case("active") {
                outline_active_only = true;
            }
        }
        // Single-active-config target/features from `initializationOptions` (CLI flags take precedence).
        let cargo_obj = opts.get("cargo");
        if cargo_cfg.target.is_none()
            && let Some(t) = cargo_obj
                .and_then(|c| c.get("target"))
                .or_else(|| opts.get("target"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
        {
            cargo_cfg.target = Some(t.to_owned());
        }
        if !cargo_cfg.all_features
            && cargo_obj
                .and_then(|c| c.get("allFeatures"))
                .or_else(|| opts.get("allFeatures"))
                .and_then(Value::as_bool)
                == Some(true)
        {
            cargo_cfg.all_features = true;
        }
        if !cargo_cfg.no_default_features
            && cargo_obj
                .and_then(|c| c.get("noDefaultFeatures"))
                .or_else(|| opts.get("noDefaultFeatures"))
                .and_then(Value::as_bool)
                == Some(true)
        {
            cargo_cfg.no_default_features = true;
        }
        if cargo_cfg.features.is_empty()
            && let Some(fv) = cargo_obj
                .and_then(|c| c.get("features"))
                .or_else(|| opts.get("features"))
        {
            if let Some(s) = fv.as_str() {
                if s.eq_ignore_ascii_case("all") {
                    cargo_cfg.all_features = true;
                } else {
                    cargo_cfg.features.push(s.to_owned());
                }
            } else if let Some(arr) = fv.as_array() {
                for item in arr {
                    if let Some(s) = item.as_str() {
                        cargo_cfg.features.push(s.to_owned());
                    }
                }
            }
        }
    }

    (
        diag_enabled,
        check_cmd,
        syntax_diag_enabled,
        allow_proc_macros,
        inlay,
        inlay_param_names,
        outline_active_only,
        cargo_cfg.normalized(),
    )
}

pub(super) fn parse_limit_init_options(init_params: &Value) -> (usize, usize) {
    let mut max_refs = DEFAULT_MAX_REFERENCES;
    let mut max_incoming = DEFAULT_MAX_INCOMING_CALLS;
    if let Some(opts) = init_params.get("initializationOptions") {
        if let Some(v) = opts
            .get("maxReferences")
            .or_else(|| opts.pointer("/limits/references"))
            .and_then(Value::as_u64)
        {
            max_refs = v as usize;
        }
        if let Some(v) = opts
            .get("maxIncomingCalls")
            .or_else(|| opts.pointer("/limits/incomingCalls"))
            .and_then(Value::as_u64)
        {
            max_incoming = v as usize;
        }
    }
    (max_refs, max_incoming)
}

/// Parsed initial multi-workspace discovery result at LSP `initialize`.
pub(super) struct InitialProjectResolution {
    pub(super) projects: Vec<rsym_index::DiscoveredProject>,
    pub(super) base_search_roots: Vec<PathBuf>,
    /// True when `base_search_roots` fell back to `std::env::current_dir()` because the client
    /// provided neither `workspaceFolders` nor `rootUri`/`rootPath` nor `--manifest-path`.
    pub(super) base_search_roots_is_synthetic_cwd: bool,
    pub(super) active_linked_projects: Option<Vec<String>>,
    pub(super) skipped_non_string_linked: usize,
}

fn parse_linked_projects_array(val: &Value) -> Option<(Vec<String>, usize)> {
    let arr = val.as_array()?;
    let mut paths = Vec::with_capacity(arr.len());
    let mut skipped = 0usize;
    for item in arr {
        if let Some(s) = item.as_str() {
            let trimmed = s.trim();
            if !trimmed.is_empty() {
                paths.push(trimmed.to_owned());
            }
        } else {
            // RA inline JSON project objects / scripts are intentionally not executed in v0.1.
            skipped += 1;
        }
    }
    Some((paths, skipped))
}

/// Extract RA-compatible `linkedProjects` string entries from `initialize.initializationOptions`.
pub(super) fn parse_linked_projects_from_init(init_params: &Value) -> (Option<Vec<String>>, usize) {
    let Some(init_opts) = init_params.get("initializationOptions") else {
        return (None, 0);
    };
    let candidate = init_opts
        .get("linkedProjects")
        .or_else(|| init_opts.pointer("/rsym/linkedProjects"))
        .or_else(|| init_opts.pointer("/rust-analyzer/linkedProjects"));
    match candidate.and_then(parse_linked_projects_array) {
        Some((paths, skipped)) => (Some(paths), skipped),
        None => (None, 0),
    }
}

/// Extract RA-compatible `linkedProjects` updates from `workspace/didChangeConfiguration`.
pub(super) fn parse_linked_projects_from_did_change_config(
    params: &Value,
) -> (Option<Vec<String>>, usize) {
    let Some(settings) = params.get("settings") else {
        return (None, 0);
    };
    let candidate = settings
        .get("linkedProjects")
        .or_else(|| settings.pointer("/rsym/linkedProjects"))
        .or_else(|| settings.pointer("/rust-analyzer/linkedProjects"));
    match candidate.and_then(parse_linked_projects_array) {
        Some((paths, skipped)) => (Some(paths), skipped),
        None => (None, 0),
    }
}

/// Build fallback manifest-less projects when a non-empty folder has no Rust manifests yet.
pub(super) fn discover_or_fallback_projects(
    search_roots: &[PathBuf],
) -> Vec<rsym_index::DiscoveredProject> {
    if search_roots.is_empty() {
        return Vec::new();
    }
    let discovered = rsym_index::discover_projects_for_search_roots(search_roots);
    if !discovered.is_empty() {
        return discovered;
    }
    search_roots
        .iter()
        .map(|root| {
            let clean_root = rsym_index::normalize_lexical_path(root);
            let manifest_path = rsym_index::resolve_manifest_or_default(&clean_root);
            let canon_manifest = canonical_key_tolerant(&manifest_path);
            rsym_index::DiscoveredProject {
                ws_root: clean_root,
                manifest_path,
                canon_manifest,
            }
        })
        .collect()
}

/// Resolve initial Rust projects following RA precedence:
/// 1. Explicit CLI `--manifest-path` (highest priority)
/// 2. Non-empty `initializationOptions.linkedProjects` (replaces auto-discovery; empty restores it)
/// 3. LSP `workspaceFolders` (or `rootUri` / `rootPath` / `cwd`) + RA shallow project discovery.
pub(super) fn resolve_initial_projects(
    init_params: &Value,
    explicit_manifest: Option<&Path>,
) -> io::Result<InitialProjectResolution> {
    let (base_search_roots, base_search_roots_is_synthetic_cwd) =
        resolve_workspace_roots_with_origin(init_params, explicit_manifest)?;
    if let Some(m) = explicit_manifest {
        let proj = rsym_index::resolve_explicit_manifest_project(m);
        return Ok(InitialProjectResolution {
            projects: vec![proj],
            base_search_roots,
            base_search_roots_is_synthetic_cwd: false,
            active_linked_projects: None,
            skipped_non_string_linked: 0,
        });
    }

    let (linked_opt, skipped_non_string_linked) = parse_linked_projects_from_init(init_params);
    if let Some(entries) = linked_opt
        && !entries.is_empty()
    {
        let base_dir = base_search_roots
            .first()
            .cloned()
            .or_else(|| std::env::current_dir().ok())
            .unwrap_or_else(|| PathBuf::from("."));
        let projects = rsym_index::resolve_linked_projects(&entries, &base_dir);
        return Ok(InitialProjectResolution {
            projects,
            base_search_roots,
            base_search_roots_is_synthetic_cwd,
            active_linked_projects: Some(entries),
            skipped_non_string_linked,
        });
    }

    let projects = discover_or_fallback_projects(&base_search_roots);
    Ok(InitialProjectResolution {
        projects,
        base_search_roots,
        base_search_roots_is_synthetic_cwd,
        active_linked_projects: None,
        skipped_non_string_linked,
    })
}

/// Extract all initial workspace folder roots from `initialize` params (preserving order and
/// client-facing un-canonicalized paths, deduplicating by canonical path), returning `(roots, is_synthetic_cwd)`.
fn resolve_workspace_roots_with_origin(
    init_params: &Value,
    explicit_manifest: Option<&Path>,
) -> io::Result<(Vec<PathBuf>, bool)> {
    let mut roots: Vec<PathBuf> = Vec::new();
    let mut seen: FxHashSet<PathBuf> = FxHashSet::default();
    if let Some(folders) = init_params
        .get("workspaceFolders")
        .and_then(Value::as_array)
    {
        for f in folders {
            if let Some(uri) = f.get("uri").and_then(Value::as_str)
                && let Some(p) = uri_to_path(uri)
            {
                let canon = canonical_key_tolerant(&p);
                if seen.insert(canon) {
                    roots.push(p);
                }
            }
        }
        if !roots.is_empty() {
            return Ok((roots, false));
        }
        // Client explicitly passed empty `workspaceFolders: []` without a usable `rootUri`/`rootPath`:
        // still fall back to `rootUri`/`rootPath`/`explicit_manifest` if provided, else empty!
        let has_usable_root_uri = init_params
            .get("rootUri")
            .and_then(Value::as_str)
            .and_then(uri_to_path)
            .is_some();
        if !has_usable_root_uri
            && init_params
                .get("rootPath")
                .and_then(Value::as_str)
                .is_none()
            && explicit_manifest.is_none()
        {
            return Ok((Vec::new(), false));
        }
    }
    let (single, is_synthetic_cwd) =
        resolve_workspace_root_with_origin(init_params, explicit_manifest)?;
    Ok((vec![single], is_synthetic_cwd))
}

pub(super) fn resolve_manifest_path_for_root(
    ws_root: &Path,
    explicit_manifest: Option<&Path>,
) -> PathBuf {
    match explicit_manifest {
        Some(p) => rsym_index::resolve_manifest_or_default(p),
        None => rsym_index::resolve_manifest_or_default(ws_root),
    }
}

fn resolve_workspace_root_with_origin(
    init_params: &Value,
    explicit_manifest: Option<&Path>,
) -> io::Result<(PathBuf, bool)> {
    // Preserve the editor's exact un-canonicalized root path (e.g. symlinked `~/work` or
    // macOS `/var/folders`) so `publishDiagnostics` URIs match open editor document URIs!
    if let Some(uri) = init_params.get("rootUri").and_then(Value::as_str)
        && let Some(p) = uri_to_path(uri)
    {
        return Ok((p, false));
    }
    if let Some(folders) = init_params
        .get("workspaceFolders")
        .and_then(Value::as_array)
    {
        for f in folders {
            if let Some(uri) = f.get("uri").and_then(Value::as_str)
                && let Some(p) = uri_to_path(uri)
            {
                return Ok((p, false));
            }
        }
    }
    if let Some(rp) = init_params.get("rootPath").and_then(Value::as_str) {
        return Ok((PathBuf::from(rp), false));
    }
    if let Some(m) = explicit_manifest {
        let dir = if m.is_file() {
            m.parent().unwrap_or(m)
        } else {
            m
        };
        return Ok((dir.to_path_buf(), false));
    }
    Ok((std::env::current_dir()?, true))
}

pub(super) fn cleanup_degraded_world(slot: &mut Option<PathBuf>) {
    if let Some(path) = slot.take() {
        let _ = fs::remove_file(&path);
    }
}

pub(super) fn next_degraded_world_path(world_path: &Path, index_gen: u64) -> PathBuf {
    let dir = world_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let pid = std::process::id();
    // Placed directly inside `<world_dir>/` so `MmapWorld::open` resolves `<world_dir>/shards`
    // and reuses existing workspace CAS shards without touching canonical `world.ridx`!
    dir.join(format!("degraded-{pid}-{index_gen}.ridx"))
}

pub(super) fn retry_backoff_delay(attempt: u32) -> Duration {
    let base_ms = std::env::var("RSYM_RETRY_BACKOFF_MS")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(5_000);
    let mult = 1u64 << attempt.min(4);
    Duration::from_millis(base_ms.saturating_mul(mult).min(60_000))
}

pub(super) fn should_schedule_auto_retry(category: IndexErrorCategory, attempt: u32) -> bool {
    attempt < MAX_DEGRADED_AUTO_RETRIES
        && !matches!(
            category,
            IndexErrorCategory::CargoUnavailable
                | IndexErrorCategory::WorkspaceRoot
                | IndexErrorCategory::PermissionDenied
                | IndexErrorCategory::IndexWriteError
        )
}

pub(super) fn notify_index_status_once(
    connection: &Connection,
    state: &mut ServerState,
    engine_state: EngineState,
    category: IndexErrorCategory,
    message: String,
    msg_type: i32,
) {
    let key = (engine_state, category, message.clone());
    if state.last_error_notice_key.as_ref() == Some(&key) {
        return;
    }
    state.last_error_notice_key = Some(key);
    let _ = connection
        .sender
        .send(Message::Notification(Notification::new(
            "window/showMessage".to_owned(),
            json!({
                "type": msg_type,
                "message": message,
            }),
        )));
}

/// Verify that all workspace-to-workspace crate dependency edges in an existing `Full`/`StaleFull`
/// engine still match the current `Cargo.toml` member declarations captured by `new_degraded`.
/// Returns `false` if a workspace dependency was removed, renamed, or changed so stale edges
/// never masquerade as current navigation targets.
pub(super) fn stale_full_workspace_edges_still_valid(
    old_engine: &NavEngine,
    new_degraded: &NavEngine,
) -> bool {
    let collect_ws_edges =
        |eng: &NavEngine| -> (FxHashSet<String>, FxHashSet<(String, String, String)>) {
            let w = eng.world();
            let crates = w.crates();
            let mut ws_names = FxHashSet::default();
            let mut edges = FxHashSet::default();
            for (cid, entry) in crates.iter().enumerate() {
                if entry.is_workspace == 0 {
                    continue;
                }
                let from_name = w.crate_name(cid as u16).to_owned();
                ws_names.insert(from_name.clone());
                for dep in w.crate_deps(cid as u16) {
                    let to_cid = dep.to_crate;
                    if crates
                        .get(to_cid as usize)
                        .is_some_and(|t| t.is_workspace != 0)
                    {
                        let dep_name = w.str_at(dep.extern_name_off);
                        let to_name = w.crate_name(to_cid).to_owned();
                        edges.insert((from_name.clone(), dep_name.to_owned(), to_name));
                    }
                }
            }
            (ws_names, edges)
        };
    let (old_ws, old_edges) = collect_ws_edges(old_engine);
    let (new_ws, new_edges) = collect_ws_edges(new_degraded);
    old_ws == new_ws && old_edges == new_edges
}

/// Verify that no workspace source files changed since `old_engine` (`Full`/`StaleFull`) was built:
/// compares every workspace file's `(path, byte_len, fn_spans)` between `old_engine` and
/// `new_degraded` AND checks every workspace file against `stale_disk_files` and `indexed_file_sigs`.
#[cold]
#[inline(never)]
pub(super) fn stale_full_workspace_sources_still_valid(
    old_engine: &NavEngine,
    new_degraded: &NavEngine,
    indexed_file_sigs: &FxHashMap<PathBuf, FileSig>,
    stale_disk_files: &FxHashSet<PathBuf>,
) -> bool {
    let collect_ws_files = |eng: &NavEngine| -> FxHashMap<PathBuf, (u32, Vec<(u32, u32)>)> {
        let w = eng.world();
        let fn_spans = w.ws_fn_spans();
        let mut out = FxHashMap::default();
        for f in w.ws_files() {
            let path = canonical_key_tolerant(Path::new(w.str_at(f.path_off)));
            let base = f.fn_base as usize;
            let end = (base + f.fn_count as usize).min(fn_spans.len());
            let spans = fn_spans[base..end]
                .iter()
                .map(|s| (s.body_start, s.body_len))
                .collect();
            out.insert(path, (f.byte_len, spans));
        }
        out
    };
    let old_files = collect_ws_files(old_engine);
    let new_files = collect_ws_files(new_degraded);
    if old_files != new_files {
        return false;
    }
    for path in old_files.keys() {
        if stale_disk_files.contains(path) {
            return false;
        }
        if let Some(&recorded) = indexed_file_sigs.get(path)
            && stat_file_sig(path) != Some(recorded)
        {
            return false;
        }
    }
    true
}

pub(super) fn non_workspace_crate_dirs(world: &rsym_store::MmapWorld) -> FxHashSet<PathBuf> {
    let mut dirs = FxHashSet::default();
    for c in world.crates() {
        if c.is_workspace == 0 {
            let raw = world.str_at(c.root_path_off);
            if !raw.is_empty() {
                dirs.insert(canonical_key_tolerant(Path::new(raw)));
            }
        }
    }
    dirs
}

pub(super) fn world_contains_source_path(world: &rsym_store::MmapWorld, key: &Path) -> bool {
    world.crates().iter().any(|c| {
        let raw = world.str_at(c.root_path_off);
        !raw.is_empty() && key.starts_with(canonical_key_tolerant(Path::new(raw)))
    })
}

#[cold]
#[inline(never)]
pub(super) fn freshness_state_from_audit(
    audit: &rsym_index::WorldStampAudit,
    world: Option<&rsym_store::MmapWorld>,
) -> (
    FxHashMap<PathBuf, FileSig>,
    FxHashSet<PathBuf>,
    Vec<PathBuf>,
) {
    let mut sigs = FxHashMap::default();
    for (p, &sig) in &audit.recorded_file_sigs {
        sigs.insert(canonical_key_tolerant(p), sig);
    }
    let mut stale_files = FxHashSet::default();
    let mut stale_dirs = Vec::new();
    let non_ws_dirs = world.map(non_workspace_crate_dirs).unwrap_or_default();
    for p in &audit.changed_files {
        let key = canonical_key_tolerant(p);
        if key.extension().and_then(|e| e.to_str()) == Some("rs") {
            stale_files.insert(key);
        } else if key.file_name().and_then(|n| n.to_str()) == Some("Cargo.toml")
            && let Some(parent) = key.parent()
        {
            let dir_key = canonical_key_tolerant(parent);
            if non_ws_dirs.contains(&dir_key) && !stale_dirs.contains(&dir_key) {
                stale_dirs.push(dir_key);
            }
        }
    }
    (sigs, stale_files, stale_dirs)
}

pub(super) fn apply_verified_file_sigs_fast(
    state: &mut ServerState,
    verified_sigs: Vec<(PathBuf, FileSig)>,
) {
    if state.indexed_file_sigs.is_empty() {
        for (p, sig) in verified_sigs {
            state
                .indexed_file_sigs
                .insert(canonical_key_tolerant(&p), sig);
        }
    } else {
        for (p, sig) in verified_sigs {
            if let Some(slot) = state.indexed_file_sigs.get_mut(&p) {
                *slot = sig;
            } else {
                state
                    .indexed_file_sigs
                    .insert(canonical_key_tolerant(&p), sig);
            }
        }
    }
    if !state.stale_disk_files.is_empty() {
        let stale = Arc::make_mut(&mut state.stale_disk_files);
        stale.retain(|p| stat_file_sig(p) != state.indexed_file_sigs.get(p).copied());
    }
    if !state.stale_crate_dirs.is_empty() {
        Arc::make_mut(&mut state.stale_crate_dirs).clear();
    }
}

#[cold]
#[inline(never)]
pub(super) fn refresh_freshness_from_stamp(state: &mut ServerState) {
    let Some(expected_sig) = state.world_file_sig else {
        return;
    };
    if world_file_sig(&state.world_path) != Some(expected_sig) {
        // Another writer already replaced `world.ridx` on disk; never pair Generation B's stamp
        // or current disk mtimes with Generation A's loaded engine.
        return;
    }
    let audit = rsym_index::audit_world_stamp(
        &state.world_path,
        &state.manifest_path,
        state.include_std,
        state.allow_proc_macros,
        &state.cargo_cfg,
    );
    if world_file_sig(&state.world_path) != Some(expected_sig) {
        return;
    }
    if audit.stamp_valid {
        let (sigs, stale_files, stale_dirs) =
            freshness_state_from_audit(&audit, state.engine.as_deref().map(NavEngine::world));
        state.indexed_file_sigs = sigs;
        state.stale_disk_files = Arc::new(stale_files);
        state.stale_crate_dirs = Arc::new(stale_dirs);
        return;
    }
    let mut sigs = FxHashMap::default();
    if let Some(eng) = &state.engine {
        let w = eng.world();
        for f in w.ws_files() {
            let key = canonical_key_tolerant(Path::new(w.str_at(f.path_off)));
            if let Some(sig) = stat_file_sig(&key) {
                sigs.insert(key, sig);
            }
        }
    }
    state.indexed_file_sigs = sigs;
    state.stale_disk_files = Arc::new(FxHashSet::default());
    state.stale_crate_dirs = Arc::new(Vec::new());
}

#[cold]
#[inline(never)]
pub(super) fn refresh_freshness_from_workspace_only(state: &mut ServerState) {
    let Some(eng) = &state.engine else {
        return;
    };
    let w = eng.world();
    let mut fresh_ws_files = FxHashSet::default();
    for f in w.ws_files() {
        let key = canonical_key_tolerant(Path::new(w.str_at(f.path_off)));
        if let Some(sig) = stat_file_sig(&key) {
            state.indexed_file_sigs.insert(key.clone(), sig);
        }
        fresh_ws_files.insert(key);
    }
    if !state.stale_disk_files.is_empty() {
        let stale = Arc::make_mut(&mut state.stale_disk_files);
        stale.retain(|p| !fresh_ws_files.contains(p));
    }
    if !state.stale_crate_dirs.is_empty() {
        let mut ws_dirs = FxHashSet::default();
        for c in w.crates() {
            if c.is_workspace != 0 {
                let raw = w.str_at(c.root_path_off);
                if !raw.is_empty() {
                    ws_dirs.insert(canonical_key_tolerant(Path::new(raw)));
                }
            }
        }
        let dirs = Arc::make_mut(&mut state.stale_crate_dirs);
        dirs.retain(|d| !ws_dirs.contains(d));
    }
}

#[cold]
#[inline(never)]
pub(super) fn record_watched_file_changes(
    state: &mut ServerState,
    changes: &[crate::proto::FileEvent],
) -> bool {
    let mut relevant = false;
    for ev in changes {
        let Some(path) = uri_to_path(&ev.uri) else {
            continue;
        };
        let s = path.to_string_lossy();
        if s.contains("/.rsym/") || s.contains("\\.rsym\\") {
            continue;
        }
        let is_rs = path.extension().and_then(|e| e.to_str()) == Some("rs");
        let file_name = path.file_name().and_then(|n| n.to_str());
        let is_manifest = matches!(
            file_name,
            Some(
                "Cargo.toml"
                    | "Cargo.lock"
                    | "rust-toolchain"
                    | "rust-toolchain.toml"
                    | ".rsym.toml"
                    | "rust-project.json"
                    | ".rust-project.json",
            )
        );
        if !is_rs && !is_manifest {
            continue;
        }
        let key = canonical_key_tolerant(&path);
        let cur_sig = stat_file_sig(&key);
        let recorded = state.indexed_file_sigs.get(&key).copied();
        let is_create_or_delete = matches!(ev.r#type, 1 | 3) || cur_sig.is_none();

        if is_manifest {
            // Always preserve manifest/toolchain/config changes (never coalesce away).
            relevant = true;
            if let Some(sig) = cur_sig {
                state.observed_disk_changes.insert(key.clone(), sig);
            } else {
                state.observed_disk_changes.remove(&key);
            }
            if file_name == Some("Cargo.toml")
                && recorded.is_none_or(|rec| cur_sig != Some(rec))
                && let Some(parent) = key.parent()
            {
                let dir_key = canonical_key_tolerant(parent);
                if state.non_ws_crate_dirs.contains(&dir_key) {
                    let stale_dirs = Arc::make_mut(&mut state.stale_crate_dirs);
                    if !stale_dirs.contains(&dir_key) {
                        stale_dirs.push(dir_key);
                    }
                }
            }
            continue;
        }

        // `.rs` source file event:
        if is_create_or_delete {
            // Strictly preserve creates, deletes, and renames (delete + create).
            relevant = true;
            if let Some(sig) = cur_sig {
                state.observed_disk_changes.insert(key.clone(), sig);
                state.watcher_observed_sigs.insert(key.clone(), sig);
            } else {
                state.observed_disk_changes.remove(&key);
                state.watcher_observed_sigs.remove(&key);
            }
            let track_stale = recorded.is_some()
                || state
                    .engine
                    .as_deref()
                    .is_some_and(|e| world_contains_source_path(e.world(), &key));
            if track_stale {
                Arc::make_mut(&mut state.stale_disk_files).insert(key);
            }
            continue;
        }

        // Ordinary modify event (`type == 0 | 2`) with a live on-disk signature:
        // coalesce duplicate echoes of an already-indexed signature OR an already-scheduled
        // `didSave`/watcher change with the exact same `(len, mtime_sec, mtime_nsec)`.
        let sig = cur_sig.expect("cur_sig is Some when !is_create_or_delete");
        if recorded == Some(sig) || state.observed_disk_changes.get(&key) == Some(&sig) {
            continue;
        }
        state.observed_disk_changes.insert(key.clone(), sig);
        state.watcher_observed_sigs.insert(key.clone(), sig);
        relevant = true;
        let changed = match recorded {
            Some(rec) => sig != rec,
            None => state
                .engine
                .as_deref()
                .is_some_and(|e| world_contains_source_path(e.world(), &key)),
        };
        if changed {
            Arc::make_mut(&mut state.stale_disk_files).insert(key);
        }
    }
    relevant
}

pub(super) fn enable_feature_on_root(state: &mut ServerState, feature: &str) -> bool {
    let feat = feature.trim();
    if feat.is_empty() {
        return false;
    }
    let mut next_init = state.init_cargo_cfg.clone();
    if next_init.is_auto_features() {
        next_init.features.clear();
    }
    if feat.eq_ignore_ascii_case("all") {
        next_init.all_features = true;
    } else if !next_init.features.iter().any(|f| f == feat) {
        next_init.features.push(feat.to_owned());
    }
    let next_init = next_init.normalized();
    state.explicit_cargo_override = true;
    state.init_cargo_cfg = next_init;
    let resolved =
        rsym_index::resolve_cargo_config_with_file(&state.ws_root, &state.init_cargo_cfg);
    if resolved != state.cargo_cfg {
        state.cargo_cfg = resolved;
        state.effective_cargo_cfg =
            EffectiveCargoConfig::from_requested(&state.ws_root, &state.cargo_cfg);
        state.active_cfg = state
            .effective_cargo_cfg
            .build_in_process_cfg(&state.ws_root);
        state
            .diag_runner
            .set_effective_cargo_cfg(state.effective_cargo_cfg.clone());
        return true;
    }
    false
}

pub(super) fn handle_execute_command(
    connection: &Connection,
    state: &mut ServerState,
    req: Request,
    index_queue: &mut IndexDispatchQueue,
    index_tx: &Sender<IndexDone>,
) -> Response {
    let cmd = req
        .params
        .get("command")
        .and_then(Value::as_str)
        .unwrap_or("");
    match cmd {
        CMD_RETRY_INDEX | CMD_RELOAD_WORKSPACE => {
            state.retry_attempt = 0;
            state.next_retry_at = None;
            if state.manifest_path.is_file() {
                index_queue.request(connection, state, false, index_tx);
                Response::new_ok(req.id, json!({ "status": "scheduled" }))
            } else {
                Response::new_ok(req.id, json!({ "status": "manifest_missing" }))
            }
        }
        CMD_ENABLE_FEATURE => {
            let feature = req
                .params
                .get("arguments")
                .and_then(Value::as_array)
                .and_then(|arr| {
                    if arr.len() >= 2 {
                        arr[1].as_str()
                    } else {
                        arr.first().and_then(Value::as_str)
                    }
                })
                .unwrap_or("");
            if feature.trim().is_empty() {
                return Response::new_err(
                    req.id,
                    ErrorCode::InvalidParams as i32,
                    "missing feature name argument".to_owned(),
                );
            }
            let changed = enable_feature_on_root(state, feature);
            if changed && state.manifest_path.is_file() {
                state.retry_attempt = 0;
                state.next_retry_at = None;
                index_queue.request(connection, state, false, index_tx);
            }
            Response::new_ok(
                req.id,
                json!({ "status": if changed { "scheduled" } else { "unchanged" }, "feature": feature }),
            )
        }
        _ => Response::new_err(
            req.id,
            ErrorCode::InvalidParams as i32,
            format!("unsupported command: {cmd}"),
        ),
    }
}

pub(super) struct IndexDoneOutcome {
    pub(super) retired_engine: Option<Arc<NavEngine>>,
    pub(super) effective_cfg_changed: bool,
}

pub(super) fn handle_index_done(
    connection: &Connection,
    state: &mut ServerState,
    res: Result<IndexSuccess, IndexFailure>,
) -> IndexDoneOutcome {
    let mut retired_engine = None;
    let mut effective_cfg_changed = false;
    match res {
        Ok(ok) if ok.completeness == IndexCompleteness::Full => {
            let same_world_hash = state.engine_state == EngineState::Full
                && state.active_degraded_world.is_none()
                && state
                    .engine
                    .as_ref()
                    .is_some_and(|cur| cur.world().checksum() == ok.engine.world().checksum());
            if same_world_hash {
                // No-op refresh: keep the active engine, avoid bumping `world_gen`, and preserve
                // dirty overlays & deferred completion/inlay resolve tokens!
                if !ok.ws_manifest_snapshot.is_empty() {
                    state.full_manifest_snapshot = ok.ws_manifest_snapshot;
                }
                if ok.world_sig.is_some() {
                    state.world_file_sig = ok.world_sig;
                }
                if state.effective_cargo_cfg.apply_indexed_world(
                    ok.engine.world(),
                    ok.host_cfg_raw,
                    ok.ws_crate_features,
                ) {
                    effective_cfg_changed = true;
                    state
                        .diag_runner
                        .set_effective_cargo_cfg(state.effective_cargo_cfg.clone());
                }
                state.active_cfg = state
                    .effective_cargo_cfg
                    .build_in_process_cfg(&state.ws_root);
                state.rejected_world_sig = None;
                state.retry_attempt = 0;
                state.next_retry_at = None;
                state.last_error_notice_key = None;
                if let Some(verified_sigs) = ok.verified_file_sigs {
                    apply_verified_file_sigs_fast(state, verified_sigs);
                } else {
                    refresh_freshness_from_stamp(state);
                }
                prune_observed_disk_changes(state);
                reconcile_clean_docs_without_world_swap(state);
                refresh_all_open_inactive_cfg(connection, state);
                drop(ok.engine);
                send_progress_end(connection, state, &ok.summary_msg);
                return IndexDoneOutcome {
                    retired_engine: None,
                    effective_cfg_changed,
                };
            }
            let non_ws_dirs = non_workspace_crate_dirs(ok.engine.world());
            if state.effective_cargo_cfg.apply_indexed_world(
                ok.engine.world(),
                ok.host_cfg_raw,
                ok.ws_crate_features,
            ) {
                effective_cfg_changed = true;
                state
                    .diag_runner
                    .set_effective_cargo_cfg(state.effective_cargo_cfg.clone());
            }
            state.active_cfg = state
                .effective_cargo_cfg
                .build_in_process_cfg(&state.ws_root);
            let old_degraded = state.active_degraded_world.take();
            let old_engine = state.engine.replace(ok.engine);
            state.engine_state = EngineState::Full;
            state.non_ws_crate_dirs = non_ws_dirs;
            state.full_manifest_snapshot = ok.ws_manifest_snapshot;
            state.world_file_sig = ok.world_sig;
            state.rejected_world_sig = None;
            state.retry_attempt = 0;
            state.next_retry_at = None;
            state.last_error_notice_key = None;
            state.world_gen = state.world_gen.wrapping_add(1);
            if let Some(verified_sigs) = ok.verified_file_sigs {
                apply_verified_file_sigs_fast(state, verified_sigs);
            } else {
                refresh_freshness_from_stamp(state);
            }
            prune_observed_disk_changes(state);
            reconcile_docs_after_world_swap(state);
            refresh_all_open_inactive_cfg(connection, state);
            if let Some(p) = old_degraded {
                drop(old_engine);
                let _ = fs::remove_file(p);
            } else {
                retired_engine = old_engine;
            }
            send_progress_end(connection, state, &ok.summary_msg);
        }
        Ok(ok) => {
            // Degraded `WorkspaceOnly` snapshot from offline `--no-deps`.
            let cat = ok
                .error_category
                .unwrap_or(IndexErrorCategory::MissingDependency);
            let reason = ok
                .degraded_reason
                .as_deref()
                .unwrap_or("full cargo metadata failed");
            // If we already hold a compatible Full/StaleFull engine whose workspace member
            // dependency declarations AND workspace source files still match, keep it as
            // `StaleFull` so existing external-dependency navigation remains available while
            // never serving stale source coordinates after a workspace edit.
            let keep_stale_full = matches!(
                state.engine_state,
                EngineState::Full | EngineState::StaleFull
            ) && state.engine.as_ref().is_some_and(|old| {
                stale_full_workspace_edges_still_valid(old, &ok.engine)
                    && stale_full_manifest_still_valid(
                        &state.full_manifest_snapshot,
                        &ok.ws_manifest_snapshot,
                    )
                    && stale_full_workspace_sources_still_valid(
                        old,
                        &ok.engine,
                        &state.indexed_file_sigs,
                        &state.stale_disk_files,
                    )
            });
            if keep_stale_full {
                state.engine_state = EngineState::StaleFull;
                drop(ok.engine);
                if let Some(p) = ok.degraded_world_path {
                    let _ = fs::remove_file(p);
                }
                let notice = format!(
                    "rsym index may be stale ({}): {reason}. Retaining previous full index; save or run `{CMD_RETRY_INDEX}` to retry.",
                    cat.label()
                );
                send_progress_end(
                    connection,
                    state,
                    &format!("Stale index ({}): {reason}", cat.label()),
                );
                notify_index_status_once(connection, state, EngineState::StaleFull, cat, notice, 2);
            } else {
                let non_ws_dirs = non_workspace_crate_dirs(ok.engine.world());
                if state.effective_cargo_cfg.apply_indexed_world(
                    ok.engine.world(),
                    ok.host_cfg_raw,
                    ok.ws_crate_features,
                ) {
                    effective_cfg_changed = true;
                    state
                        .diag_runner
                        .set_effective_cargo_cfg(state.effective_cargo_cfg.clone());
                }
                state.active_cfg = state
                    .effective_cargo_cfg
                    .build_in_process_cfg(&state.ws_root);
                let old_degraded = state.active_degraded_world.take();
                let old_engine = state.engine.replace(ok.engine);
                state.engine_state = EngineState::WorkspaceOnly;
                state.non_ws_crate_dirs = non_ws_dirs;
                state.active_degraded_world = ok.degraded_world_path;
                // Record any pre-existing canonical `world.ridx` signature as already observed so
                // `maybe_reload_external_world` never regresses back to a stale on-disk snapshot,
                // while still auto-upgrading immediately if a NEWER full `world.ridx` is published!
                state.world_file_sig = world_file_sig(&state.world_path);
                state.world_gen = state.world_gen.wrapping_add(1);
                refresh_freshness_from_workspace_only(state);
                prune_observed_disk_changes(state);
                reconcile_docs_after_world_swap(state);
                refresh_all_open_inactive_cfg(connection, state);
                if let Some(p) = old_degraded {
                    drop(old_engine);
                    if state.active_degraded_world.as_ref() != Some(&p) {
                        let _ = fs::remove_file(p);
                    }
                } else {
                    retired_engine = old_engine;
                }
                let notice = format!(
                    "rsym degraded to workspace-only mode ({}): {reason}. External dependencies are unavailable; run `{CMD_RETRY_INDEX}` after fixing dependencies.",
                    cat.label()
                );
                send_progress_end(connection, state, &ok.summary_msg);
                notify_index_status_once(
                    connection,
                    state,
                    EngineState::WorkspaceOnly,
                    cat,
                    notice,
                    2,
                );
            }
            if should_schedule_auto_retry(cat, state.retry_attempt) {
                state.next_retry_at =
                    Some(Instant::now() + retry_backoff_delay(state.retry_attempt));
            } else {
                state.next_retry_at = None;
            }
        }
        Err(fail) => {
            state.observed_disk_changes.clear();
            state.watcher_observed_sigs.clear();
            if matches!(
                state.engine_state,
                EngineState::Full | EngineState::StaleFull
            ) && state.engine.is_some()
            {
                state.engine_state = EngineState::StaleFull;
                let notice = format!(
                    "rsym refresh failed ({}): {}. Retaining previous full index (may be stale); run `{CMD_RETRY_INDEX}` to retry.",
                    fail.category.label(),
                    fail.summary
                );
                send_progress_end(
                    connection,
                    state,
                    &format!(
                        "Index error ({}): {} (stale index retained)",
                        fail.category.label(),
                        fail.summary
                    ),
                );
                notify_index_status_once(
                    connection,
                    state,
                    EngineState::StaleFull,
                    fail.category,
                    notice,
                    1,
                );
            } else {
                let scope_note = if state.engine_state == EngineState::WorkspaceOnly {
                    "workspace-only index retained"
                } else {
                    "local-only navigation active"
                };
                let notice = format!(
                    "rsym indexing failed ({}): {}. ({scope_note}; run `{CMD_RETRY_INDEX}` to retry.)",
                    fail.category.label(),
                    fail.summary
                );
                send_progress_end(
                    connection,
                    state,
                    &format!(
                        "Index error ({}): {} ({scope_note})",
                        fail.category.label(),
                        fail.summary
                    ),
                );
                notify_index_status_once(
                    connection,
                    state,
                    state.engine_state,
                    fail.category,
                    notice,
                    1,
                );
            }
            if should_schedule_auto_retry(fail.category, state.retry_attempt) {
                state.next_retry_at =
                    Some(Instant::now() + retry_backoff_delay(state.retry_attempt));
            } else {
                state.next_retry_at = None;
            }
        }
    }
    IndexDoneOutcome {
        retired_engine,
        effective_cfg_changed,
    }
}

pub(super) fn handle_server_request_response(state: &mut ServerState, resp: Response) {
    let Some(kind) = state.pending_server_reqs.remove(&resp.id) else {
        return;
    };
    if let Some(err) = resp.error {
        match kind {
            ServerRequestKind::WorkDoneProgressCreate => {
                // Client explicitly rejected `window/workDoneProgress/create`; suppress subsequent
                // progress requests/notifications cleanly.
                state.work_done_progress_active = false;
            }
            ServerRequestKind::RegisterCapability => {
                state.watch_registration_failed = true;
                eprintln!(
                    "rsym-lsp: client rejected dynamic file-watcher registration ({}: {})",
                    err.code, err.message
                );
            }
            ServerRequestKind::InlayHintRefresh => {}
        }
    }
}

pub(super) fn send_progress_begin(connection: &Connection, state: &mut ServerState, message: &str) {
    if !state.work_done_progress_active {
        return;
    }
    state.progress_seq += 1;
    let req_id = RequestId::from(format!(
        "rsym-prog-{}-{}",
        state.root_id, state.progress_seq
    ));
    if state.pending_server_reqs.len() >= 128 {
        state
            .pending_server_reqs
            .retain(|_, k| *k == ServerRequestKind::RegisterCapability);
    }
    state
        .pending_server_reqs
        .insert(req_id.clone(), ServerRequestKind::WorkDoneProgressCreate);
    let token = state.progress_token.as_str();
    let create_req = Request::new(
        req_id,
        "window/workDoneProgress/create".to_owned(),
        json!({ "token": token }),
    );
    let _ = connection.sender.send(Message::Request(create_req));
    let _ = connection
        .sender
        .send(Message::Notification(Notification::new(
            "$/progress".to_owned(),
            json!({
                "token": token,
                "value": { "kind": "begin", "title": "rsym", "message": message }
            }),
        )));
}

/// Resolve the effective declarative `(CargoConfig, include_std)` for `rsym-lsp`:
/// explicit LSP `initializationOptions` / `didChangeConfiguration` / CLI flags override
/// live `.rsym.toml`, which overrides saved `ExplicitCli` intent in `<rsym_root>/config-state.json`,
/// which overrides legacy `plan.json` and defaults.
///
/// Security boundary: NEVER elevates `allow_proc_macros` or `diagnostics` from on-disk state.
pub(super) fn resolve_lsp_effective_config(
    ws_root: &Path,
    world_path: &Path,
    init_cargo_cfg: &CargoConfig,
    explicit_cargo_override: bool,
    explicit_include_std: Option<bool>,
) -> (CargoConfig, bool) {
    let rsym_root = rsym_index::rsym_root_dir_for(world_path);
    let world_plan = world_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
        .join("plan.json");
    let root_plan = rsym_root.join("plan.json");
    let legacy_plan_hint = if world_plan.is_file() {
        Some(world_plan.as_path())
    } else if root_plan.is_file() {
        Some(root_plan.as_path())
    } else {
        None
    };
    if explicit_cargo_override || !init_cargo_cfg.is_default() {
        let cargo_cfg = rsym_index::resolve_cargo_config_with_file(ws_root, init_cargo_cfg);
        let base_eff = rsym_index::resolve_effective_index_config(
            ws_root,
            &rsym_root,
            None,
            explicit_include_std,
            legacy_plan_hint,
        );
        return (
            cargo_cfg,
            explicit_include_std.unwrap_or(base_eff.include_std),
        );
    }
    let eff = rsym_index::resolve_effective_index_config(
        ws_root,
        &rsym_root,
        None,
        explicit_include_std,
        legacy_plan_hint,
    );
    (eff.cargo_cfg, eff.include_std)
}

pub(super) fn spawn_background_index(
    connection: &Connection,
    state: &mut ServerState,
    tx: &Sender<IndexDone>,
    allow_degraded_reuse: bool,
) {
    state.indexing_in_flight = true;
    state.index_gen = state.index_gen.wrapping_add(1);
    let root_id = state.root_id;
    let index_gen = state.index_gen;
    send_progress_begin(connection, state, "Indexing workspace...");

    // Re-resolve declarative config via `resolve_effective_index_config` so live edits to
    // `.rsym.toml` take effect immediately while preserving inherited `ExplicitCli` intent in
    // `config-state.json` (and never elevating proc-macros/diagnostics).
    let (refreshed_cfg, refreshed_include_std) = resolve_lsp_effective_config(
        &state.ws_root,
        &state.world_path,
        &state.init_cargo_cfg,
        state.explicit_cargo_override,
        state.explicit_include_std,
    );
    if refreshed_cfg != state.cargo_cfg {
        state.cargo_cfg = refreshed_cfg;
        state.effective_cargo_cfg =
            EffectiveCargoConfig::from_requested(&state.ws_root, &state.cargo_cfg);
        state.active_cfg = state
            .effective_cargo_cfg
            .build_in_process_cfg(&state.ws_root);
        state
            .diag_runner
            .set_effective_cargo_cfg(state.effective_cargo_cfg.clone());
    }
    state.include_std = refreshed_include_std;

    let opts = IndexOptions {
        manifest_path: state.manifest_path.clone(),
        world_path: state.world_path.clone(),
        shards_dir: state.shards_dir.clone(),
        include_std: state.include_std,
        threads: state.threads,
        allow_proc_macros: state.allow_proc_macros,
        cargo_cfg: state.cargo_cfg.clone(),
    };
    let degraded_world = next_degraded_world_path(&state.world_path, index_gen);
    let isolate = state.isolate_indexer;
    let tx_err = tx.clone();
    let tx = tx.clone();
    if let Err(e) = std::thread::Builder::new()
        .name("rsym-index".into())
        .spawn(move || {
            let result = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                if isolate {
                    // Fast-path `.rs`-only incremental patch runs directly on this short-lived thread
                    // (0 `cargo metadata`, 0 `rayon`, 0 child-process spawn overhead), bounded to <= 7
                    // concurrent worker threads so multi-crate commits stay fast without inflating
                    // per-thread allocator arenas; any structural/manifest/cold/degraded rebuild still
                    // runs strictly out-of-process to keep daemon RSS minimal.
                    let mut fast_opts = opts.clone();
                    fast_opts.threads = if opts.threads > 0 {
                        opts.threads.min(7)
                    } else {
                        7
                    };
                    match rsym_index::try_refresh_workspace_incremental_fast_only(&fast_opts) {
                        Ok(Some(report)) => {
                            let summary_msg = format!(
                                "Refreshed {} crates ({} defs) in {} ms",
                                report.crates_total, report.defs, report.wall_ms
                            );
                            let report_plan = Some(rsym_index::VerifiedWorldPlan {
                                host_cfg_raw: report.host_cfg_raw,
                                ws_crate_features: report.ws_crate_features,
                                ws_manifest_snapshot: report.ws_manifest_snapshot.clone(),
                            });
                            if let Some(verified) = open_engine_for_published_report(
                                &opts,
                                report.world_sig,
                                report_plan,
                                report.ws_manifest_snapshot,
                                report.verified_file_sigs,
                            ) {
                                Ok(IndexSuccess {
                                    engine: verified.engine,
                                    world_sig: Some(verified.world_sig),
                                    completeness: IndexCompleteness::Full,
                                    degraded_world_path: None,
                                    degraded_reason: None,
                                    error_category: None,
                                    ws_manifest_snapshot: verified.ws_manifest_snapshot,
                                    verified_file_sigs: verified.verified_file_sigs,
                                    host_cfg_raw: verified.host_cfg_raw,
                                    ws_crate_features: verified.ws_crate_features,
                                    summary_msg,
                                })
                            } else {
                                run_isolated_indexer_child(
                                    &opts,
                                    &degraded_world,
                                    allow_degraded_reuse,
                                )
                            }
                        }
                        Ok(None) | Err(_) => {
                            run_isolated_indexer_child(&opts, &degraded_world, allow_degraded_reuse)
                        }
                    }
                } else {
                    run_in_process_indexer(&opts, &degraded_world, allow_degraded_reuse)
                }
            })) {
                Ok(res) => res,
                Err(_) => Err(IndexFailure {
                    category: IndexErrorCategory::Unknown,
                    summary: "background indexer worker panicked".to_owned(),
                }),
            };
            let _ = tx.send(IndexDone {
                root_id,
                index_gen,
                result,
            });
            release_parser_scratch();
            mimalloc_collect();
        })
    {
        let _ = tx_err.send(IndexDone {
            root_id,
            index_gen,
            result: Err(IndexFailure {
                category: IndexErrorCategory::Unknown,
                summary: format!("failed to spawn background indexer thread: {e}"),
            }),
        });
    }
}

pub(super) fn open_degraded_engine(
    degraded_path: &Path,
    host_cfg_raw: Option<String>,
    ws_crate_features: Vec<(u16, Vec<String>)>,
    cargo_cfg: &CargoConfig,
) -> Result<Arc<NavEngine>, IndexFailure> {
    let sig_before = world_file_sig(degraded_path);
    let eng = NavEngine::open(degraded_path).map_err(|e| {
        let raw = format!("index write error opening degraded snapshot: {e}");
        IndexFailure {
            category: classify_index_error(&raw),
            summary: sanitize_error_summary(&raw),
        }
    })?;
    let sig_after = world_file_sig(degraded_path);
    if sig_before.is_none()
        || sig_before != sig_after
        || sig_before.is_some_and(|s| eng.world().byte_len() as u64 != s.0)
    {
        return Err(IndexFailure {
            category: IndexErrorCategory::Unknown,
            summary: "degraded snapshot changed concurrently while opening".to_owned(),
        });
    }
    attach_verified_world_plan(
        &eng,
        rsym_index::VerifiedWorldPlan {
            host_cfg_raw,
            ws_crate_features,
            ws_manifest_snapshot: Vec::new(),
        },
        cargo_cfg,
    );
    Ok(Arc::new(eng))
}

pub(super) fn run_in_process_indexer(
    opts: &IndexOptions,
    degraded_world: &Path,
    allow_degraded_reuse: bool,
) -> Result<IndexSuccess, IndexFailure> {
    let report = refresh_workspace_for_lsp_with_reuse(opts, degraded_world, allow_degraded_reuse)
        .map_err(|e| {
        let raw = e.to_string();
        IndexFailure {
            category: classify_index_error(&raw),
            summary: sanitize_error_summary(&raw),
        }
    })?;
    if report.completeness == IndexCompleteness::WorkspaceOnly {
        let hcfg = report.host_cfg_raw.clone();
        let ws_feats = report.ws_crate_features.clone();
        let eng = open_degraded_engine(
            &report.effective_world_path,
            report.host_cfg_raw,
            report.ws_crate_features,
            &opts.cargo_cfg,
        )?;
        let cat = report
            .error_category
            .unwrap_or(IndexErrorCategory::MissingDependency);
        let reason = report
            .degraded_reason
            .clone()
            .unwrap_or_else(|| "full cargo metadata failed".to_owned());
        let summary_msg = format!(
            "Workspace-only ({} crates, {} defs; {}: {reason})",
            report.ws_crates,
            report.defs,
            cat.label()
        );
        return Ok(IndexSuccess {
            engine: eng,
            world_sig: None,
            completeness: IndexCompleteness::WorkspaceOnly,
            degraded_world_path: Some(report.effective_world_path),
            degraded_reason: Some(reason),
            error_category: Some(cat),
            ws_manifest_snapshot: report.ws_manifest_snapshot,
            verified_file_sigs: None,
            host_cfg_raw: hcfg,
            ws_crate_features: ws_feats,
            summary_msg,
        });
    }
    let mode = if report.incremental {
        "Refreshed"
    } else {
        "Indexed"
    };
    let summary_msg = format!(
        "{mode} {} crates ({} defs) in {} ms",
        report.crates_total, report.defs, report.wall_ms
    );
    let report_plan = report.incremental.then(|| rsym_index::VerifiedWorldPlan {
        host_cfg_raw: report.host_cfg_raw,
        ws_crate_features: report.ws_crate_features,
        ws_manifest_snapshot: report.ws_manifest_snapshot.clone(),
    });
    match open_engine_for_published_report(
        opts,
        report.world_sig,
        report_plan,
        report.ws_manifest_snapshot,
        report.verified_file_sigs,
    ) {
        Some(verified) => Ok(IndexSuccess {
            engine: verified.engine,
            world_sig: Some(verified.world_sig),
            completeness: IndexCompleteness::Full,
            degraded_world_path: None,
            degraded_reason: None,
            error_category: None,
            ws_manifest_snapshot: verified.ws_manifest_snapshot,
            verified_file_sigs: verified.verified_file_sigs,
            host_cfg_raw: verified.host_cfg_raw,
            ws_crate_features: verified.ws_crate_features,
            summary_msg,
        }),
        None => Err(IndexFailure {
            category: IndexErrorCategory::Unknown,
            summary: "indexed world replaced concurrently by another configuration".to_owned(),
        }),
    }
}

#[derive(Deserialize, Default)]
pub(super) struct IndexerChildSummary {
    #[serde(default)]
    pub(super) crates_total: u64,
    #[serde(default)]
    pub(super) ws_crates: u64,
    #[serde(default)]
    pub(super) defs: u64,
    #[serde(default)]
    pub(super) wall_ms: u64,
    #[serde(default)]
    pub(super) incremental: bool,
    #[serde(default)]
    pub(super) completeness: IndexCompleteness,
    #[serde(default)]
    pub(super) effective_world_path: Option<PathBuf>,
    #[serde(default)]
    pub(super) world_sig: Option<FileSig>,
    #[serde(default)]
    pub(super) degraded_reason: Option<String>,
    #[serde(default)]
    pub(super) error_category: Option<IndexErrorCategory>,
    #[serde(default)]
    pub(super) host_cfg_raw: Option<String>,
    #[serde(default)]
    pub(super) ws_crate_features: Vec<(u16, Vec<String>)>,
    #[serde(default)]
    pub(super) ws_manifest_snapshot: Vec<WsCrateManifestSnapshot>,
}

#[cold]
pub(super) fn run_isolated_indexer_child(
    opts: &IndexOptions,
    degraded_world: &Path,
    allow_degraded_reuse: bool,
) -> Result<IndexSuccess, IndexFailure> {
    let exe = std::env::current_exe().map_err(|e| IndexFailure {
        category: IndexErrorCategory::Unknown,
        summary: sanitize_error_summary(&e.to_string()),
    })?;
    let mut cmd = std::process::Command::new(&exe);
    let is_rsym_bin = exe
        .file_stem()
        .and_then(|s| s.to_str())
        .is_some_and(|s| s.eq_ignore_ascii_case("rsym"));
    if is_rsym_bin {
        cmd.arg("lsp");
    }
    cmd.arg("--internal-index")
        .arg("--manifest-path")
        .arg(&opts.manifest_path)
        .arg("--world")
        .arg(&opts.world_path)
        .arg("--degraded-world")
        .arg(degraded_world)
        .arg("--cache-dir")
        .arg(&opts.shards_dir);
    if !opts.include_std {
        cmd.arg("--no-std");
    }
    if opts.allow_proc_macros {
        cmd.arg("--proc-macros");
    }
    if opts.threads > 0 {
        cmd.arg("--threads").arg(opts.threads.to_string());
    }
    let norm_cfg = opts.cargo_cfg.normalized();
    if let Some(ref tgt) = norm_cfg.target {
        cmd.arg("--target").arg(tgt);
    }
    if norm_cfg.all_features {
        cmd.arg("--all-features");
    } else {
        if norm_cfg.no_default_features {
            cmd.arg("--no-default-features");
        }
        if !norm_cfg.features.is_empty() {
            cmd.arg("--features").arg(norm_cfg.features.join(","));
        }
    }
    if !allow_degraded_reuse {
        cmd.env("RSYM_BYPASS_DEGRADED_CACHE", "1");
    }
    cmd.env("MIMALLOC_PURGE_DELAY", "0")
        .env("MIMALLOC_EAGER_COMMIT", "0")
        .env("MIMALLOC_DISALLOW_ARENA_ALLOC", "1");
    let out = cmd.output().map_err(|e| {
        let raw = format!("failed to spawn isolated indexer: {e}");
        IndexFailure {
            category: classify_index_error(&raw),
            summary: sanitize_error_summary(&raw),
        }
    })?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        let category = classify_index_error(&stderr);
        let summary = sanitize_error_summary(&stderr);
        return Err(IndexFailure {
            category,
            summary: if summary.is_empty() {
                format!("isolated indexer exited {}", out.status)
            } else {
                summary
            },
        });
    }
    let parsed_opt: Option<IndexerChildSummary> =
        serde_json::from_slice(out.stdout.trim_ascii()).ok();
    let parsed = parsed_opt.as_ref();
    let completeness = parsed
        .map(|p| p.completeness)
        .unwrap_or(IndexCompleteness::Full);

    if completeness == IndexCompleteness::WorkspaceOnly {
        let p = parsed_opt.unwrap_or_default();
        let eff_path = p
            .effective_world_path
            .unwrap_or_else(|| degraded_world.to_path_buf());
        let hcfg = p.host_cfg_raw.clone();
        let ws_feats = p.ws_crate_features.clone();
        let eng = open_degraded_engine(
            &eff_path,
            p.host_cfg_raw,
            p.ws_crate_features,
            &opts.cargo_cfg,
        )?;
        let cat = p
            .error_category
            .unwrap_or(IndexErrorCategory::MissingDependency);
        let reason = p
            .degraded_reason
            .unwrap_or_else(|| "full cargo metadata failed".to_owned());
        let summary_msg = format!(
            "Workspace-only ({} crates, {} defs; {}: {reason})",
            p.ws_crates,
            p.defs,
            cat.label()
        );
        return Ok(IndexSuccess {
            engine: eng,
            world_sig: None,
            completeness: IndexCompleteness::WorkspaceOnly,
            degraded_world_path: Some(eff_path),
            degraded_reason: Some(reason),
            error_category: Some(cat),
            ws_manifest_snapshot: p.ws_manifest_snapshot,
            verified_file_sigs: None,
            host_cfg_raw: hcfg,
            ws_crate_features: ws_feats,
            summary_msg,
        });
    }

    let summary_msg = if let Some(p) = parsed {
        let mode = if p.incremental {
            "Refreshed"
        } else {
            "Indexed"
        };
        format!(
            "{mode} {} crates ({} defs) in {} ms",
            p.crates_total, p.defs, p.wall_ms
        )
    } else {
        "Indexed workspace".to_owned()
    };
    let (expected_sig, child_plan, parsed_snap) = match parsed_opt {
        Some(p) => {
            let has_cfg = p.host_cfg_raw.is_some();
            let ws_manifest_snapshot = p.ws_manifest_snapshot;
            let plan = has_cfg.then(|| rsym_index::VerifiedWorldPlan {
                host_cfg_raw: p.host_cfg_raw,
                ws_crate_features: p.ws_crate_features,
                ws_manifest_snapshot: ws_manifest_snapshot.clone(),
            });
            (p.world_sig, plan, ws_manifest_snapshot)
        }
        None => (None, None, Vec::new()),
    };
    match open_engine_for_published_report(opts, expected_sig, child_plan, parsed_snap, None) {
        Some(verified) => Ok(IndexSuccess {
            engine: verified.engine,
            world_sig: Some(verified.world_sig),
            completeness: IndexCompleteness::Full,
            degraded_world_path: None,
            degraded_reason: None,
            error_category: None,
            ws_manifest_snapshot: verified.ws_manifest_snapshot,
            verified_file_sigs: None,
            host_cfg_raw: verified.host_cfg_raw,
            ws_crate_features: verified.ws_crate_features,
            summary_msg,
        }),
        None => Err(IndexFailure {
            category: IndexErrorCategory::Unknown,
            summary: "indexed world replaced concurrently by another configuration".to_owned(),
        }),
    }
}

pub(super) fn send_progress_instant(
    connection: &Connection,
    state: &mut ServerState,
    message: &str,
) {
    if !state.work_done_progress_active {
        return;
    }
    send_progress_begin(connection, state, "Checking index...");
    send_progress_end(connection, state, message);
}

pub(super) fn send_progress_end(connection: &Connection, state: &ServerState, message: &str) {
    if !state.work_done_progress_active {
        return;
    }
    let _ = connection
        .sender
        .send(Message::Notification(Notification::new(
            "$/progress".to_owned(),
            json!({
                "token": state.progress_token.as_str(),
                "value": { "kind": "end", "message": message }
            }),
        )));
}

#[derive(Default)]
pub(super) struct NotificationAction {
    pub(super) reindex: bool,
    pub(super) diagnostics: bool,
    pub(super) opened_doc_key: Option<PathBuf>,
    pub(super) closed_doc: Option<(PathBuf, String, usize)>,
    pub(super) cancel_syntax_key: Option<PathBuf>,
    pub(super) cancel_all_syntax: bool,
    pub(super) refresh_inlay_hints: bool,
    pub(super) republish_diag_uris: Vec<String>,
}

pub(super) fn is_rust_source_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("rs"))
}

pub(super) fn handle_did_change_configuration(
    state: &mut ServerState,
    params: Value,
) -> NotificationAction {
    let mut action = NotificationAction::default();
    let Some(raw_settings) = params.get("settings") else {
        return action;
    };
    let opts = raw_settings
        .get("rsym")
        .filter(|v| v.is_object())
        .unwrap_or(raw_settings);
    if !opts.is_object() {
        return action;
    }

    // 1. Outline mode (`outline.mode` / `outline` / `outlineMode`).
    if let Some(mode) = opts
        .pointer("/outline/mode")
        .or_else(|| opts.get("outline").filter(|v| v.is_string()))
        .or_else(|| opts.get("outlineMode"))
        .and_then(Value::as_str)
    {
        if mode.eq_ignore_ascii_case("all") {
            state.outline_active_only = false;
        } else if mode.eq_ignore_ascii_case("active") {
            state.outline_active_only = true;
        }
    }

    // 2. Inlay hints (`inlayHints`, `inlayHints.enabled`/`enable`, `inlayHints.parameterNames`).
    let prev_inlay = state.inlay_hints_enabled;
    let prev_inlay_params = state.inlay_parameter_names;
    if let Some(ih) = opts.get("inlayHints") {
        if let Some(b) = ih.as_bool() {
            state.inlay_hints_enabled = b;
        } else if ih.is_object() {
            if let Some(b) = ih
                .get("enabled")
                .or_else(|| ih.get("enable"))
                .and_then(Value::as_bool)
            {
                state.inlay_hints_enabled = b;
            }
            if let Some(b) = ih.get("parameterNames").and_then(Value::as_bool) {
                state.inlay_parameter_names = b;
            }
        }
    }
    if state.inlay_hints_enabled != prev_inlay || state.inlay_parameter_names != prev_inlay_params {
        action.refresh_inlay_hints = true;
    }

    // 3. Configurable result caps (`maxReferences`, `maxIncomingCalls`).
    if let Some(v) = opts
        .get("maxReferences")
        .or_else(|| opts.pointer("/limits/references"))
        .and_then(Value::as_u64)
    {
        state.max_references = v as usize;
    }
    if let Some(v) = opts
        .get("maxIncomingCalls")
        .or_else(|| opts.pointer("/limits/incomingCalls"))
        .and_then(Value::as_u64)
    {
        state.max_incoming_calls = v as usize;
    }

    // 4. Real-time syntax diagnostics (`syntaxDiagnostics`), honoring CLI hard override.
    if let Some(sd) = opts.get("syntaxDiagnostics") {
        let requested = sd.as_bool().or_else(|| {
            sd.get("enable")
                .or_else(|| sd.get("enabled"))
                .and_then(Value::as_bool)
        });
        if let Some(b) = requested
            && (!b || !state.syntax_diagnostics_forced_off)
            && b != state.syntax_diagnostics_enabled
        {
            state.syntax_diagnostics_enabled = b;
            if !b {
                action.cancel_all_syntax = true;
                state.syntax_rt.pending.clear();
                state.syntax_rt.last_checked_sig.clear();
                for (uri, _) in state.syntax_diags.drain() {
                    action.republish_diag_uris.push(uri);
                }
            } else {
                let now = Instant::now();
                for (key, doc) in &state.docs {
                    if is_rust_source_path(&doc.path) {
                        state.syntax_rt.pending.insert(
                            key.clone(),
                            PendingSyntaxCheck {
                                uri: doc.uri.clone(),
                                scheduled_at: now,
                                due_at: now,
                            },
                        );
                    }
                }
            }
        }
    }

    // 5. Opt-in Cargo diagnostics (`diagnostics`, `check.command`, `checkOnSave.command`),
    //    strictly honoring CLI `--no-diagnostics` trust boundary.
    let prev_diag_enabled = state.diag_runner.is_enabled();
    let prev_check_cmd = state.diag_runner.check_cmd().to_owned();
    let mut new_diag_enabled = prev_diag_enabled;
    let mut new_check_cmd = prev_check_cmd.clone();
    if let Some(cmd) = opts
        .pointer("/check/command")
        .or_else(|| opts.pointer("/checkOnSave/command"))
        .and_then(Value::as_str)
    {
        new_check_cmd = normalize_check_cmd(cmd);
    }
    if let Some(d) = opts.get("diagnostics") {
        if let Some(b) = d.as_bool() {
            if !b || !state.diagnostics_forced_off {
                new_diag_enabled = b;
            }
        } else if let Some(s) = d.as_str() {
            let lower = s.to_ascii_lowercase();
            if matches!(lower.as_str(), "off" | "0" | "false") {
                new_diag_enabled = false;
            } else if !state.diagnostics_forced_off {
                if lower == "clippy" {
                    new_diag_enabled = true;
                    new_check_cmd = "clippy".to_owned();
                } else if matches!(lower.as_str(), "check" | "on" | "1" | "true") {
                    new_diag_enabled = true;
                    new_check_cmd = "check".to_owned();
                }
            }
        } else if let Some(b) = d
            .get("enable")
            .or_else(|| d.get("enabled"))
            .and_then(Value::as_bool)
            && (!b || !state.diagnostics_forced_off)
        {
            new_diag_enabled = b;
        }
    }
    if new_check_cmd != prev_check_cmd {
        state.diag_runner.set_check_cmd(&new_check_cmd);
    }
    if new_diag_enabled != prev_diag_enabled {
        state.diag_runner.set_enabled(new_diag_enabled);
        if !new_diag_enabled {
            state.cargo_diag_doc_versions.clear();
            state.cargo_diag_client_versions.clear();
            state.cargo_diag_fingerprints.clear();
            state.compiler_quick_fixes = Arc::new(FxHashMap::default());
            state.compiler_quick_fix_bindings = Arc::new(FxHashMap::default());
            for (uri, _) in state.cargo_diags.drain() {
                if !action.republish_diag_uris.contains(&uri) {
                    action.republish_diag_uris.push(uri);
                }
            }
        } else {
            action.diagnostics = true;
        }
    } else if new_diag_enabled && new_check_cmd != prev_check_cmd {
        action.diagnostics = true;
    }

    // 5b. Optional idle workspace orphan GC toggle (`idleGc`).
    if let Some(b) = opts.get("idleGc").and_then(Value::as_bool) {
        state.idle_gc_enabled = b;
    }

    // 6. Proc-macros toggle (`procMacros`), honoring CLI `--no-proc-macros`.
    if let Some(pm) = opts.get("procMacros") {
        let requested = pm.as_bool().or_else(|| {
            pm.get("enable")
                .or_else(|| pm.get("enabled"))
                .and_then(Value::as_bool)
        });
        if let Some(b) = requested
            && (!b || !state.proc_macros_forced_off)
            && b != state.allow_proc_macros
        {
            state.allow_proc_macros = b;
            action.reindex = true;
        }
    }

    // 7. Cargo target/feature configuration updates (`cargo.*`).
    if let Some(cargo_obj) = opts.get("cargo").filter(|v| v.is_object()) {
        let next_init = apply_cargo_settings_object(&state.init_cargo_cfg, cargo_obj);
        if next_init != state.init_cargo_cfg || !state.explicit_cargo_override {
            state.explicit_cargo_override = true;
            state.init_cargo_cfg = next_init;
            let resolved =
                rsym_index::resolve_cargo_config_with_file(&state.ws_root, &state.init_cargo_cfg);
            if resolved != state.cargo_cfg {
                state.cargo_cfg = resolved;
                state.effective_cargo_cfg =
                    EffectiveCargoConfig::from_requested(&state.ws_root, &state.cargo_cfg);
                state.active_cfg = state
                    .effective_cargo_cfg
                    .build_in_process_cfg(&state.ws_root);
                state
                    .diag_runner
                    .set_effective_cargo_cfg(state.effective_cargo_cfg.clone());
                action.reindex = true;
                if state.diag_runner.is_enabled() {
                    action.diagnostics = true;
                }
            }
        }
    }

    action
}

fn apply_cargo_settings_object(current: &CargoConfig, cargo_obj: &Value) -> CargoConfig {
    let mut next_init = current.clone();
    if let Some(t) = cargo_obj.get("target") {
        next_init.target = t
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
    }
    let explicit_all_features = cargo_obj.get("allFeatures").and_then(Value::as_bool);
    if let Some(b) = explicit_all_features {
        next_init.all_features = b;
    }
    if let Some(b) = cargo_obj.get("noDefaultFeatures").and_then(Value::as_bool) {
        next_init.no_default_features = b;
    }
    if let Some(fv) = cargo_obj.get("features") {
        next_init.features.clear();
        if explicit_all_features.is_none() {
            next_init.all_features = false;
        }
        if let Some(s) = fv.as_str() {
            if s.eq_ignore_ascii_case("all") {
                next_init.all_features = true;
            } else {
                for part in s.split(',') {
                    let trimmed = part.trim();
                    if !trimmed.is_empty() {
                        next_init.features.push(trimmed.to_owned());
                    }
                }
            }
        } else if let Some(arr) = fv.as_array() {
            for item in arr {
                if let Some(s) = item.as_str() {
                    next_init.features.push(s.to_owned());
                }
            }
        }
    }
    next_init.normalized()
}

/// Apply a `workspace/didChangeConfiguration` payload directly to `SessionDefaults` so
/// dynamically added workspace folders inherit live configuration updates (including `cargo.*`
/// target/features and even when `roots` was initially empty via `workspaceFolders: []`), without
/// leaking per-root actions like `rsym.enableFeature`.
pub(super) fn apply_did_change_configuration_to_session_defaults(
    defaults: &mut SessionDefaults,
    params: &Value,
) {
    let Some(raw_settings) = params.get("settings") else {
        return;
    };
    let opts = raw_settings
        .get("rsym")
        .filter(|v| v.is_object())
        .unwrap_or(raw_settings);
    if !opts.is_object() {
        return;
    }

    if let Some(mode) = opts
        .pointer("/outline/mode")
        .or_else(|| opts.get("outline").filter(|v| v.is_string()))
        .or_else(|| opts.get("outlineMode"))
        .and_then(Value::as_str)
    {
        if mode.eq_ignore_ascii_case("all") {
            defaults.outline_active_only = false;
        } else if mode.eq_ignore_ascii_case("active") {
            defaults.outline_active_only = true;
        }
    }

    if let Some(ih) = opts.get("inlayHints") {
        if let Some(b) = ih.as_bool() {
            defaults.inlay_hints_enabled = b;
        } else if ih.is_object() {
            if let Some(b) = ih
                .get("enabled")
                .or_else(|| ih.get("enable"))
                .and_then(Value::as_bool)
            {
                defaults.inlay_hints_enabled = b;
            }
            if let Some(b) = ih.get("parameterNames").and_then(Value::as_bool) {
                defaults.inlay_parameter_names = b;
            }
        }
    }

    if let Some(v) = opts
        .get("maxReferences")
        .or_else(|| opts.pointer("/limits/references"))
        .and_then(Value::as_u64)
    {
        defaults.max_references = v as usize;
    }
    if let Some(v) = opts
        .get("maxIncomingCalls")
        .or_else(|| opts.pointer("/limits/incomingCalls"))
        .and_then(Value::as_u64)
    {
        defaults.max_incoming_calls = v as usize;
    }

    if let Some(sd) = opts.get("syntaxDiagnostics") {
        let requested = sd.as_bool().or_else(|| {
            sd.get("enable")
                .or_else(|| sd.get("enabled"))
                .and_then(Value::as_bool)
        });
        if let Some(b) = requested
            && (!b || !defaults.syntax_diagnostics_forced_off)
        {
            defaults.syntax_diag_enabled = b;
        }
    }

    if let Some(cmd) = opts
        .pointer("/check/command")
        .or_else(|| opts.pointer("/checkOnSave/command"))
        .and_then(Value::as_str)
    {
        defaults.check_cmd = normalize_check_cmd(cmd);
    }
    if let Some(d) = opts.get("diagnostics") {
        if let Some(b) = d.as_bool() {
            if !b || !defaults.diagnostics_forced_off {
                defaults.diag_enabled = b;
            }
        } else if let Some(s) = d.as_str() {
            let lower = s.to_ascii_lowercase();
            if matches!(lower.as_str(), "off" | "0" | "false") {
                defaults.diag_enabled = false;
            } else if !defaults.diagnostics_forced_off {
                if lower == "clippy" {
                    defaults.diag_enabled = true;
                    defaults.check_cmd = "clippy".to_owned();
                } else if matches!(lower.as_str(), "check" | "on" | "1" | "true") {
                    defaults.diag_enabled = true;
                    defaults.check_cmd = "check".to_owned();
                }
            }
        } else if let Some(b) = d
            .get("enable")
            .or_else(|| d.get("enabled"))
            .and_then(Value::as_bool)
            && (!b || !defaults.diagnostics_forced_off)
        {
            defaults.diag_enabled = b;
        }
    }

    if let Some(b) = opts.get("idleGc").and_then(Value::as_bool) {
        defaults.idle_gc_enabled = b;
    }

    if let Some(pm) = opts.get("procMacros") {
        let requested = pm.as_bool().or_else(|| {
            pm.get("enable")
                .or_else(|| pm.get("enabled"))
                .and_then(Value::as_bool)
        });
        if let Some(b) = requested
            && (!b || !defaults.proc_macros_forced_off)
        {
            defaults.allow_proc_macros = b;
        }
    }

    if let Some(cargo_obj) = opts.get("cargo").filter(|v| v.is_object()) {
        defaults.init_cargo_cfg = apply_cargo_settings_object(&defaults.init_cargo_cfg, cargo_obj);
        defaults.explicit_cargo_override = true;
    }
}

pub(super) fn handle_notification(
    state: &mut ServerState,
    not: Notification,
) -> NotificationAction {
    match not.method.as_str() {
        "textDocument/didOpen" => {
            if let Ok(p) = serde_json::from_value::<DidOpenTextDocumentParams>(not.params)
                && let Some(path) = uri_to_path(&p.text_document.uri)
            {
                let key = canonical_key(&path);
                let uri = p.text_document.uri;
                let text: Arc<str> = Arc::from(p.text_document.text);
                // Clean `didOpen` skips overlay parsing entirely (`is_dirty = false`) without heap-reading disk!
                // Only dirty opens mutate the effective document content vs disk, so clean opens keep
                // `doc_version == 0` and do NOT invalidate existing `CallHierarchyItem` handles!
                let is_dirty = !file_matches_text(&path, &text);
                Arc::make_mut(&mut state.open_texts).insert(key.clone(), Arc::clone(&text));
                if let Some(ver) = p.text_document.version {
                    Arc::make_mut(&mut state.client_versions).insert(key.clone(), ver);
                } else {
                    Arc::make_mut(&mut state.client_versions).remove(&key);
                }
                if is_dirty {
                    let doc_ver = state.next_doc_version;
                    state.next_doc_version = state.next_doc_version.wrapping_add(1).max(1);
                    Arc::make_mut(&mut state.doc_versions).insert(key.clone(), doc_ver);
                } else {
                    Arc::make_mut(&mut state.doc_versions).remove(&key);
                }
                if state.syntax_diagnostics_enabled && is_rust_source_path(&path) {
                    let now = Instant::now();
                    state.syntax_rt.pending.insert(
                        key.clone(),
                        PendingSyntaxCheck {
                            uri: uri.clone(),
                            scheduled_at: now,
                            due_at: now + SYNTAX_DIAG_OPEN_DEBOUNCE,
                        },
                    );
                }
                state.uri_to_key.insert(uri.clone(), key.clone());
                state.docs.insert(
                    key.clone(),
                    OpenDocument {
                        uri,
                        path,
                        text,
                        is_dirty,
                        parsed: None,
                        line_index: None,
                    },
                );
                if is_dirty {
                    state.dirty_overlay_stale = true;
                }
                return NotificationAction {
                    opened_doc_key: Some(key),
                    ..NotificationAction::default()
                };
            }
            NotificationAction::default()
        }
        "textDocument/didChange" => {
            if let Ok(p) = serde_json::from_value::<DidChangeTextDocumentParams>(not.params)
                && !p.content_changes.is_empty()
            {
                let (key, path) =
                    if let Some(cached_key) = state.uri_to_key.get(&p.text_document.uri) {
                        let cached_path = state
                            .docs
                            .get(cached_key)
                            .map(|d| d.path.clone())
                            .unwrap_or_else(|| cached_key.clone());
                        (cached_key.clone(), cached_path)
                    } else if let Some(path) = uri_to_path(&p.text_document.uri) {
                        let key = canonical_key(&path);
                        state
                            .uri_to_key
                            .insert(p.text_document.uri.clone(), key.clone());
                        (key, path)
                    } else {
                        return NotificationAction::default();
                    };
                let uri = p.text_document.uri;
                let (current, new_line_index) = if let Some(doc) = state.docs.get_mut(&key) {
                    let next = apply_content_changes_with_index(
                        Some(doc.text.as_ref()),
                        &mut doc.line_index,
                        p.content_changes,
                    );
                    (next, None)
                } else {
                    let disk = if p.content_changes.iter().any(|c| c.range.is_none()) {
                        None
                    } else {
                        fs::read_to_string(&path).ok()
                    };
                    let mut idx = None;
                    let next = apply_content_changes_with_index(
                        disk.as_deref(),
                        &mut idx,
                        p.content_changes,
                    );
                    (next, idx)
                };
                let text: Arc<str> = Arc::from(current);
                let doc_ver = state.next_doc_version;
                state.next_doc_version = state.next_doc_version.wrapping_add(1).max(1);
                Arc::make_mut(&mut state.open_texts).insert(key.clone(), Arc::clone(&text));
                Arc::make_mut(&mut state.doc_versions).insert(key.clone(), doc_ver);
                if let Some(ver) = p.text_document.version {
                    Arc::make_mut(&mut state.client_versions).insert(key.clone(), ver);
                }
                let mut cancel_syntax_key = None;
                if state.syntax_diagnostics_enabled && is_rust_source_path(&path) {
                    state.syntax_rt.cancel_key(&key);
                    cancel_syntax_key = Some(key.clone());
                    let now = Instant::now();
                    let is_active_typing = state
                        .syntax_rt
                        .last_edit_at
                        .insert(key.clone(), now)
                        .is_some_and(|prev| {
                            now.duration_since(prev) < SYNTAX_DIAG_ACTIVE_EDIT_WINDOW
                        });
                    let debounce = if is_active_typing {
                        SYNTAX_DIAG_DEBOUNCE_ACTIVE
                    } else {
                        SYNTAX_DIAG_DEBOUNCE_BASE
                    };
                    state.syntax_rt.pending.insert(
                        key.clone(),
                        PendingSyntaxCheck {
                            uri: uri.clone(),
                            scheduled_at: now,
                            due_at: now + debounce,
                        },
                    );
                }
                let mut republish_diag_uris = Vec::new();
                if state.cargo_diags.contains_key(&uri) {
                    republish_diag_uris.push(uri.clone());
                }
                if let Some(doc) = state.docs.get_mut(&key) {
                    doc.text = text;
                    doc.is_dirty = true;
                    doc.parsed = None;
                } else {
                    state.docs.insert(
                        key,
                        OpenDocument {
                            uri,
                            path,
                            text,
                            is_dirty: true,
                            parsed: None,
                            line_index: new_line_index,
                        },
                    );
                }
                state.dirty_overlay_stale = true;
                return NotificationAction {
                    cancel_syntax_key,
                    republish_diag_uris,
                    ..NotificationAction::default()
                };
            }
            NotificationAction::default()
        }
        "textDocument/didSave" => {
            if let Ok(p) = serde_json::from_value::<DidSaveTextDocumentParams>(not.params) {
                let key_opt = state
                    .uri_to_key
                    .get(&p.text_document.uri)
                    .cloned()
                    .or_else(|| uri_to_path(&p.text_document.uri).map(|path| canonical_key(&path)));
                if let Some(key) = key_opt {
                    let cur_sig = stat_file_sig(&key);
                    let is_rs = is_rust_source_path(&key);
                    if state.syntax_diagnostics_enabled
                        && is_rs
                        && let Some(doc) = state.docs.get(&key)
                    {
                        let now = Instant::now();
                        state.syntax_rt.pending.insert(
                            key.clone(),
                            PendingSyntaxCheck {
                                uri: doc.uri.clone(),
                                scheduled_at: now,
                                due_at: now,
                            },
                        );
                    }
                    // Coalesce `didSave` if an identical `(key, cur_sig)` watcher event is already
                    // in-flight OR already completed indexing this exact save moments ago!
                    if is_rs && let Some(sig) = cur_sig {
                        let watcher_in_flight = state.observed_disk_changes.get(&key) == Some(&sig)
                            && state.indexing_in_flight;
                        let watcher_already_indexed = state.watcher_observed_sigs.get(&key)
                            == Some(&sig)
                            && state.indexed_file_sigs.get(&key) == Some(&sig)
                            && state.engine_state == EngineState::Full;
                        if watcher_in_flight || watcher_already_indexed {
                            if watcher_already_indexed {
                                state.watcher_observed_sigs.remove(&key);
                                let reconciled = if let Some(doc) = state.docs.get_mut(&key)
                                    && doc.is_dirty
                                    && file_matches_text(&doc.path, &doc.text)
                                {
                                    doc.is_dirty = false;
                                    doc.parsed = None;
                                    true
                                } else {
                                    false
                                };
                                if reconciled {
                                    clear_reconciled_doc_versions(state, vec![key]);
                                    state.dirty_overlay_stale = true;
                                }
                            }
                            return NotificationAction::default();
                        }
                    }
                    state.watcher_observed_sigs.remove(&key);
                    if let Some(sig) = cur_sig {
                        state.observed_disk_changes.insert(key.clone(), sig);
                    } else {
                        state.observed_disk_changes.remove(&key);
                    }
                    if is_rs
                        && state
                            .indexed_file_sigs
                            .get(&key)
                            .copied()
                            .is_none_or(|rec| cur_sig != Some(rec))
                    {
                        Arc::make_mut(&mut state.stale_disk_files).insert(key);
                    }
                    return NotificationAction {
                        reindex: true,
                        diagnostics: true,
                        ..NotificationAction::default()
                    };
                }
            }
            NotificationAction::default()
        }
        "textDocument/didClose" => {
            if let Ok(p) = serde_json::from_value::<DidCloseTextDocumentParams>(not.params) {
                let uri = p.text_document.uri;
                let key_opt = state
                    .uri_to_key
                    .remove(&uri)
                    .or_else(|| uri_to_path(&uri).map(|path| canonical_key(&path)));
                if let Some(key) = key_opt {
                    state.syntax_rt.remove_doc(&key);
                    state.inactive_cfg_logged.remove(&key);
                    Arc::make_mut(&mut state.inactive_cfg_files).remove(&key);
                    Arc::make_mut(&mut state.open_texts).remove(&key);
                    Arc::make_mut(&mut state.doc_versions).remove(&key);
                    Arc::make_mut(&mut state.client_versions).remove(&key);
                    let mut closed_bytes = 0usize;
                    if let Some(removed) = state.docs.remove(&key) {
                        closed_bytes = removed.text.len();
                        if removed.is_dirty {
                            state.dirty_overlay_stale = true;
                        }
                    }
                    if !state.docs.values().any(|d| d.is_dirty)
                        && (!state.dirty_overlay.is_empty()
                            || !state.dirty_docs_snapshot.is_empty())
                    {
                        state.dirty_overlay = Arc::new(DirtyOverlay::new());
                        state.dirty_docs_snapshot = Arc::new(Vec::new());
                        state.overlay_gen = state.overlay_gen.wrapping_add(1);
                        state.dirty_overlay_stale = false;
                    }
                    if state.docs.is_empty() {
                        if state.docs.capacity() > 16 {
                            state.docs.shrink_to_fit();
                        }
                        if state.uri_to_key.capacity() > 16 {
                            state.uri_to_key.shrink_to_fit();
                        }
                        if state.open_texts.capacity() > 16 {
                            Arc::make_mut(&mut state.open_texts).shrink_to_fit();
                        }
                        if state.doc_versions.capacity() > 16 {
                            Arc::make_mut(&mut state.doc_versions).shrink_to_fit();
                        }
                        if state.client_versions.capacity() > 16 {
                            Arc::make_mut(&mut state.client_versions).shrink_to_fit();
                        }
                    }
                    mimalloc_collect();
                    return NotificationAction {
                        closed_doc: Some((key, uri, closed_bytes)),
                        ..NotificationAction::default()
                    };
                }
            }
            NotificationAction::default()
        }
        "workspace/didChangeWatchedFiles" => {
            if let Ok(p) = serde_json::from_value::<DidChangeWatchedFilesParams>(not.params)
                && record_watched_file_changes(state, &p.changes)
            {
                return NotificationAction {
                    reindex: true,
                    diagnostics: true,
                    ..NotificationAction::default()
                };
            }
            NotificationAction::default()
        }
        "workspace/didChangeConfiguration" => handle_did_change_configuration(state, not.params),
        _ => NotificationAction::default(),
    }
}

/// Rate-limited `stat(2)`-only fallback source-signature recheck used ONLY when the client
/// declined or does not support dynamic `workspace/didChangeWatchedFiles` registration.
/// Detects external agent edits to manifests and indexed `.rs` files without full file reads.
pub(super) fn poll_fallback_watched_files(state: &mut ServerState) -> bool {
    if state.indexing_in_flight || !state.manifest_path.is_file() {
        return false;
    }
    let interval_override = std::env::var("RSYM_FALLBACK_POLL_MS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok());
    if interval_override == Some(0) {
        return false;
    }
    let interval = interval_override
        .map(Duration::from_millis)
        .unwrap_or(FALLBACK_WATCHER_RECHECK_INTERVAL);
    if state.last_fallback_sig_check.elapsed() < interval {
        return false;
    }
    state.last_fallback_sig_check = Instant::now();

    let mut changed = false;

    // 1. Check key workspace manifest & config files.
    for rel in [
        "Cargo.toml",
        "Cargo.lock",
        ".rsym.toml",
        "rust-toolchain",
        "rust-toolchain.toml",
        "rust-project.json",
        ".rust-project.json",
    ] {
        let p = state.ws_root.join(rel);
        let key = canonical_key_tolerant(&p);
        let cur_sig = stat_file_sig(&key);
        let recorded = state.indexed_file_sigs.get(&key).copied();
        if let Some(rec) = recorded {
            if cur_sig != Some(rec) && state.observed_disk_changes.get(&key).copied() != cur_sig {
                changed = true;
                if let Some(sig) = cur_sig {
                    state.observed_disk_changes.insert(key, sig);
                } else {
                    state.observed_disk_changes.remove(&key);
                }
            }
        } else if let Some(sig) = cur_sig
            && matches!(rel, ".rsym.toml" | "rust-toolchain" | "rust-toolchain.toml")
            && state.observed_disk_changes.get(&key).copied() != Some(sig)
        {
            // Newly appeared config/toolchain file.
            state.observed_disk_changes.insert(key, sig);
            changed = true;
        }
    }

    // 2. Check indexed `.rs` / path-dep files via fast `stat(2)` only (zero file reads).
    let mut newly_stale: Vec<PathBuf> = Vec::new();
    for (key, &rec_sig) in &state.indexed_file_sigs {
        let cur_sig = stat_file_sig(key);
        if cur_sig == Some(rec_sig) {
            continue;
        }
        if cur_sig.is_some() && state.observed_disk_changes.get(key).copied() == cur_sig {
            continue;
        }
        changed = true;
        if let Some(sig) = cur_sig {
            state.observed_disk_changes.insert(key.clone(), sig);
        } else {
            state.observed_disk_changes.remove(key);
        }
        if is_rust_source_path(key) {
            newly_stale.push(key.clone());
        } else if key.file_name().and_then(|n| n.to_str()) == Some("Cargo.toml")
            && let Some(parent) = key.parent()
        {
            let dir_key = canonical_key_tolerant(parent);
            if state.non_ws_crate_dirs.contains(&dir_key) {
                let stale_dirs = Arc::make_mut(&mut state.stale_crate_dirs);
                if !stale_dirs.contains(&dir_key) {
                    stale_dirs.push(dir_key);
                }
            }
        }
    }
    if !newly_stale.is_empty() {
        let stale = Arc::make_mut(&mut state.stale_disk_files);
        for key in newly_stale {
            stale.insert(key);
        }
    }

    changed
}

/// Summary of safe idle workspace-local orphan cleanup inside the current version dir.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(super) struct IdleGcReport {
    pub(super) orphan_shards_removed: usize,
    pub(super) orphan_locks_removed: usize,
    pub(super) orphan_degraded_removed: usize,
}

/// Strictly verify `world_path` is an existing, readable, current-version `world.ridx` owned
/// by `ws_root` at its default `<ws_root>/.rsym/f<F>-s<S>/world.ridx` location so custom
/// `--world` paths and shared/spoofed directories NEVER trigger idle GC!
pub(super) fn is_owned_idle_gc_world_path(world_path: &Path, ws_root: &Path) -> bool {
    rsym_index::is_owned_default_workspace_world(world_path, Some(ws_root))
}

/// Strictly workspace-local, version-dir-scoped orphan shard/lock cleanup executed on the LSP
/// idle reclaim timer.
///
/// Safety invariants:
/// - Fails closed unless `world_path` passes `rsym_index::open_verified_owned_workspace_world`
///   against `ws_root`: `world.ridx` MUST exist, open cleanly, match current `FORMAT_VERSION` /
///   `SEMANTIC_VERSION`, record a matching `workspace_root()`, and reside at the exact default
///   `<ws_root>/.rsym/f<F>-s<S>/world.ridx` path (custom `--world` paths and shared/spoofed dirs
///   cleanly NO-OP!).
/// - NEVER touches active `world.ridx`, Windows snapshot pointers (`world.*.snap.ridx`),
///   any shard referenced by `world.ridx`, `plan.json`/`plan.bin`, `world.ridx.stamp`,
///   `index.lock`, `config-state.json`, other version directories (`f*-s*`), or global CAS!
/// - NEVER removes any file newer than `min_age_secs` (default 600s).
/// - NEVER removes any held `.lock` file (verified via non-blocking exclusive `File::try_lock()`).
pub(super) fn run_safe_idle_workspace_orphan_gc(
    world_path: &Path,
    ws_root: &Path,
    active_degraded: Option<&Path>,
    min_age_secs: u64,
) -> IdleGcReport {
    let mut report = IdleGcReport::default();
    let Some((world, active_world_dir)) =
        rsym_index::open_verified_owned_workspace_world(world_path, Some(ws_root))
    else {
        // Fail closed: missing/unreadable/unowned/custom/symlinked world must never prune shards!
        return report;
    };
    let is_real_dir = |p: &Path| {
        fs::symlink_metadata(p)
            .is_ok_and(|md| !md.file_type().is_symlink() && md.file_type().is_dir())
    };
    let now = std::time::SystemTime::now();
    let age_secs = |md: &fs::Metadata| -> u64 {
        md.modified()
            .ok()
            .and_then(|mt| now.duration_since(mt).ok())
            .map(|d| d.as_secs())
            .unwrap_or(0)
    };

    let mut protected_shards: FxHashSet<String> =
        FxHashSet::with_capacity_and_hasher(world.crates().len(), Default::default());
    for c in world.crates() {
        let mut hex = String::with_capacity(69);
        for b in c.crate_blake3 {
            use std::fmt::Write as _;
            let _ = write!(&mut hex, "{b:02x}");
        }
        hex.push_str(".ridx");
        protected_shards.insert(hex);
    }

    // 1. Prune strictly unreferenced old `.ridx` and orphan `.tmp` files in `<active_world_dir>/shards/`.
    //    Refuse if `shards/` itself is a symlink!
    let ws_shards_dir = active_world_dir.join("shards");
    if is_real_dir(&ws_shards_dir)
        && let Ok(rd) = fs::read_dir(&ws_shards_dir)
    {
        for entry in rd.flatten() {
            if !entry
                .file_type()
                .is_ok_and(|ft| !ft.is_symlink() && ft.is_file())
            {
                continue;
            }
            let fname = entry.file_name();
            let Some(name) = fname.to_str() else {
                continue;
            };
            let is_ridx = name.ends_with(".ridx");
            let is_tmp = name.ends_with(".tmp");
            if !is_ridx && !is_tmp {
                continue;
            }
            if is_ridx && protected_shards.contains(name) {
                continue;
            }
            let path = entry.path();
            let Ok(md) = fs::symlink_metadata(&path) else {
                continue;
            };
            if md.file_type().is_symlink() || !md.file_type().is_file() {
                continue;
            }
            if age_secs(&md) < min_age_secs {
                continue;
            }
            if fs::remove_file(&path).is_ok() {
                report.orphan_shards_removed += 1;
            }
        }
    }

    // 2. Prune strictly unheld, old `.lock` files in `<active_world_dir>/shards/.locks/`.
    //    Refuse if `shards/` or `.locks/` is a symlink!
    let locks_dir = ws_shards_dir.join(".locks");
    if is_real_dir(&ws_shards_dir)
        && is_real_dir(&locks_dir)
        && let Ok(rd) = fs::read_dir(&locks_dir)
    {
        for entry in rd.flatten() {
            if !entry
                .file_type()
                .is_ok_and(|ft| !ft.is_symlink() && ft.is_file())
            {
                continue;
            }
            let fname = entry.file_name();
            if !fname.to_str().is_some_and(|n| n.ends_with(".lock")) {
                continue;
            }
            let path = entry.path();
            let Ok(md) = fs::symlink_metadata(&path) else {
                continue;
            };
            if md.file_type().is_symlink() || !md.file_type().is_file() {
                continue;
            }
            if age_secs(&md) < min_age_secs {
                continue;
            }
            let Ok(file) = fs::OpenOptions::new().read(true).write(true).open(&path) else {
                continue;
            };
            if file.try_lock().is_err() {
                continue;
            }
            #[cfg(windows)]
            {
                drop(file);
                if fs::remove_file(&path).is_ok() {
                    report.orphan_locks_removed += 1;
                }
            }
            #[cfg(not(windows))]
            {
                if fs::remove_file(&path).is_ok() {
                    report.orphan_locks_removed += 1;
                }
                drop(file);
            }
        }
    }

    // 3. Prune old orphan `degraded-*.ridx` files inside `<active_world_dir>/` (never touching
    //    `active_degraded`, `world.ridx`, or `world.*.snap.ridx`).
    let active_deg_canon = active_degraded.map(canonical_key_tolerant);
    if let Ok(rd) = fs::read_dir(&active_world_dir) {
        for entry in rd.flatten() {
            if !entry.file_type().is_ok_and(|ft| ft.is_file()) {
                continue;
            }
            let fname = entry.file_name();
            let Some(name) = fname.to_str() else {
                continue;
            };
            if !(name.starts_with("degraded-") && name.ends_with(".ridx")) {
                continue;
            }
            let path = entry.path();
            if active_deg_canon.as_ref() == Some(&canonical_key_tolerant(&path)) {
                continue;
            }
            let Ok(md) = fs::symlink_metadata(&path) else {
                continue;
            };
            if age_secs(&md) < min_age_secs {
                continue;
            }
            if fs::remove_file(&path).is_ok() {
                report.orphan_degraded_removed += 1;
            }
        }
    }

    report
}
