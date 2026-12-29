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
    Loaded(Arc<NavEngine>, FileSig, Vec<WsCrateManifestSnapshot>),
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
    match rsym_index::check_world_identity(
        world_path,
        manifest_path,
        include_std,
        allow_proc_macros,
        cargo_cfg,
    ) {
        rsym_index::WorldIdentityCheck::Compatible { world_sig, plan } => {
            let Ok(eng) = NavEngine::open(world_path) else {
                return VerifiedOpen::Unavailable;
            };
            // Re-stat AFTER opening to ensure another client did not atomically swap `world.ridx`
            // during `NavEngine::open`.
            if world_file_sig(world_path) != Some(world_sig) {
                return VerifiedOpen::Unavailable;
            }
            // Bind the minimal active cfg/feature table immediately to this engine instance so
            // subsequent edits remain isolated even if another client overwrites `.rsym/plan.json`.
            let manifest_snap = if let Some(vp) = plan {
                let snap = vp.ws_manifest_snapshot.clone();
                attach_verified_world_plan(&eng, vp, cargo_cfg);
                snap
            } else {
                ensure_engine_world_cfg_loaded(&eng, world_path, Some(world_sig), cargo_cfg);
                rsym_index::read_verified_world_plan_for_sig(world_path, world_sig)
                    .map(|vp| vp.ws_manifest_snapshot)
                    .unwrap_or_default()
            };
            VerifiedOpen::Loaded(Arc::new(eng), world_sig, manifest_snap)
        }
        rsym_index::WorldIdentityCheck::Incompatible { world_sig } => {
            VerifiedOpen::Incompatible(world_sig)
        }
        rsym_index::WorldIdentityCheck::PendingOrMissing => VerifiedOpen::Unavailable,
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
    match open_verified_engine(
        &state.world_path,
        &state.manifest_path,
        state.include_std,
        state.allow_proc_macros,
        &state.cargo_cfg,
    ) {
        VerifiedOpen::Loaded(new_engine, sig, manifest_snap) => {
            let old_engine = state.engine.replace(new_engine);
            let had_degraded = state.active_degraded_world.is_some();
            state.engine_state = EngineState::Full;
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
    if !cleaned_keys.is_empty() {
        let versions = Arc::make_mut(&mut state.doc_versions);
        for key in cleaned_keys {
            versions.remove(&key);
        }
    }
    state.syntax_rt.last_checked_sig.clear();
    state.dirty_overlay_stale = true;
}

/// Zero-parse lightweight snapshot for pure-text / skeleton LSP requests (`foldingRange`,
/// `selectionRange`, `matchingBrace`, `openCargoToml`, `runnables`, `codeLens`).
pub(super) fn build_text_snapshot(state: &ServerState) -> QuerySnapshot {
    QuerySnapshot {
        ws_root: Arc::clone(&state.ws_root),
        engine: None,
        world_gen: state.world_gen,
        overlay_gen: state.overlay_gen,
        inlay_hints_enabled: state.inlay_hints_enabled,
        inlay_parameter_names: state.inlay_parameter_names,
        outline_active_only: state.outline_active_only,
        client_caps: state.client_caps,
        active_cfg: Arc::clone(&state.active_cfg),
        dirty_overlay: Arc::clone(&state.dirty_overlay),
        open_texts: Arc::clone(&state.open_texts),
        doc_versions: Arc::clone(&state.doc_versions),
        client_versions: Arc::clone(&state.client_versions),
        compiler_quick_fixes: Arc::clone(&state.compiler_quick_fixes),
        stale_disk_files: Arc::clone(&state.stale_disk_files),
        stale_crate_dirs: Arc::clone(&state.stale_crate_dirs),
    }
}

/// Lazily parse ONLY open documents whose buffer differs from disk (`is_dirty == true`),
/// then construct an immutable `QuerySnapshot` for the bounded query worker.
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
        ws_root: Arc::clone(&state.ws_root),
        engine: state.engine.as_ref().map(Arc::clone),
        world_gen: state.world_gen,
        overlay_gen: state.overlay_gen,
        inlay_hints_enabled: state.inlay_hints_enabled,
        inlay_parameter_names: state.inlay_parameter_names,
        outline_active_only: state.outline_active_only,
        client_caps: state.client_caps,
        active_cfg: Arc::clone(&state.active_cfg),
        dirty_overlay: Arc::clone(&state.dirty_overlay),
        open_texts: Arc::clone(&state.open_texts),
        doc_versions: Arc::clone(&state.doc_versions),
        client_versions: Arc::clone(&state.client_versions),
        compiler_quick_fixes: Arc::clone(&state.compiler_quick_fixes),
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
            "commands": [CMD_RETRY_INDEX, CMD_RELOAD_WORKSPACE]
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

pub(super) fn build_in_process_cfg(cargo_cfg: &CargoConfig) -> Arc<CfgOptions> {
    let base = match cargo_cfg.target.as_deref() {
        Some(triple) => CfgOptions::target_fallback(triple),
        None => CfgOptions::host_fallback(),
    };
    let feats: &[String] = if cargo_cfg.is_auto_features() {
        &[]
    } else {
        &cargo_cfg.features
    };
    Arc::new(base.with_crate_features(feats.iter().map(String::as_str), true))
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

pub(super) fn resolve_workspace_root(
    init_params: &Value,
    explicit_manifest: Option<&Path>,
) -> io::Result<PathBuf> {
    // Preserve the editor's exact un-canonicalized root path (e.g. symlinked `~/work` or
    // macOS `/var/folders`) so `publishDiagnostics` URIs match open editor document URIs!
    if let Some(uri) = init_params.get("rootUri").and_then(Value::as_str)
        && let Some(p) = uri_to_path(uri)
    {
        return Ok(p);
    }
    if let Some(folders) = init_params
        .get("workspaceFolders")
        .and_then(Value::as_array)
    {
        for f in folders {
            if let Some(uri) = f.get("uri").and_then(Value::as_str)
                && let Some(p) = uri_to_path(uri)
            {
                return Ok(p);
            }
        }
    }
    if let Some(rp) = init_params.get("rootPath").and_then(Value::as_str) {
        return Ok(PathBuf::from(rp));
    }
    if let Some(m) = explicit_manifest {
        let dir = if m.is_file() {
            m.parent().unwrap_or(m)
        } else {
            m
        };
        return Ok(dir.to_path_buf());
    }
    std::env::current_dir()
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
    let audit = rsym_index::audit_world_stamp(
        &state.world_path,
        &state.manifest_path,
        state.include_std,
        state.allow_proc_macros,
        &state.cargo_cfg,
    );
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
    let non_ws_dirs = state
        .engine
        .as_deref()
        .map(|e| non_workspace_crate_dirs(e.world()));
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
                    | "rust-project.json",
            )
        );
        if !is_rs && !is_manifest {
            continue;
        }
        relevant = true;
        let key = canonical_key_tolerant(&path);
        let cur_sig = stat_file_sig(&key);
        let recorded = state.indexed_file_sigs.get(&key).copied();
        if is_rs {
            let changed = match recorded {
                Some(rec) => cur_sig != Some(rec),
                None => state
                    .engine
                    .as_deref()
                    .is_some_and(|e| world_contains_source_path(e.world(), &key)),
            };
            if changed {
                Arc::make_mut(&mut state.stale_disk_files).insert(key);
            }
        } else if file_name == Some("Cargo.toml")
            && recorded.is_none_or(|rec| cur_sig != Some(rec))
            && let Some(parent) = key.parent()
        {
            let dir_key = canonical_key_tolerant(parent);
            if non_ws_dirs
                .as_ref()
                .is_some_and(|dirs| dirs.contains(&dir_key))
            {
                let stale_dirs = Arc::make_mut(&mut state.stale_crate_dirs);
                if !stale_dirs.contains(&dir_key) {
                    stale_dirs.push(dir_key);
                }
            }
        }
    }
    relevant
}

pub(super) fn handle_execute_command(
    connection: &Connection,
    state: &mut ServerState,
    req: Request,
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
                if !state.indexing_in_flight {
                    spawn_background_index(connection, state, index_tx, false);
                } else {
                    state.pending_trailing_reindex = true;
                }
                Response::new_ok(req.id, json!({ "status": "scheduled" }))
            } else {
                Response::new_ok(req.id, json!({ "status": "manifest_missing" }))
            }
        }
        _ => Response::new_err(
            req.id,
            ErrorCode::InvalidParams as i32,
            format!("unsupported command: {cmd}"),
        ),
    }
}

pub(super) fn handle_index_done(
    connection: &Connection,
    state: &mut ServerState,
    res: Result<IndexSuccess, IndexFailure>,
) -> Option<Arc<NavEngine>> {
    let mut retired_engine = None;
    match res {
        Ok(ok) if ok.completeness == IndexCompleteness::Full => {
            let old_degraded = state.active_degraded_world.take();
            let old_engine = state.engine.replace(ok.engine);
            state.engine_state = EngineState::Full;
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
            reconcile_docs_after_world_swap(state);
            if let Some(p) = old_degraded {
                drop(old_engine);
                let _ = fs::remove_file(p);
            } else {
                retired_engine = old_engine;
            }
            send_progress_end(connection, &ok.summary_msg);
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
                    &format!("Stale index ({}): {reason}", cat.label()),
                );
                notify_index_status_once(connection, state, EngineState::StaleFull, cat, notice, 2);
            } else {
                let old_degraded = state.active_degraded_world.take();
                let old_engine = state.engine.replace(ok.engine);
                state.engine_state = EngineState::WorkspaceOnly;
                state.active_degraded_world = ok.degraded_world_path;
                // Record any pre-existing canonical `world.ridx` signature as already observed so
                // `maybe_reload_external_world` never regresses back to a stale on-disk snapshot,
                // while still auto-upgrading immediately if a NEWER full `world.ridx` is published!
                state.world_file_sig = world_file_sig(&state.world_path);
                state.world_gen = state.world_gen.wrapping_add(1);
                refresh_freshness_from_workspace_only(state);
                reconcile_docs_after_world_swap(state);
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
                send_progress_end(connection, &ok.summary_msg);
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
    retired_engine
}

pub(super) fn spawn_background_index(
    connection: &Connection,
    state: &mut ServerState,
    tx: &Sender<IndexDone>,
    allow_degraded_reuse: bool,
) {
    state.indexing_in_flight = true;
    state.index_gen = state.index_gen.wrapping_add(1);
    let index_gen = state.index_gen;
    state.progress_seq += 1;
    let create_req = Request::new(
        RequestId::from(format!("rsym-prog-{}", state.progress_seq)),
        "window/workDoneProgress/create".to_owned(),
        json!({ "token": PROGRESS_TOKEN }),
    );
    let _ = connection.sender.send(Message::Request(create_req));
    let _ = connection
        .sender
        .send(Message::Notification(Notification::new(
            "$/progress".to_owned(),
            json!({
                "token": PROGRESS_TOKEN,
                "value": { "kind": "begin", "title": "rsym", "message": "Indexing workspace..." }
            }),
        )));

    // Re-read `<ws_root>/.rsym.toml` before launching background indexing so live edits to
    // `.rsym.toml` take effect immediately without restarting `rsym-lsp`.
    let refreshed_cfg =
        rsym_index::resolve_cargo_config_with_file(&state.ws_root, &state.init_cargo_cfg);
    if refreshed_cfg != state.cargo_cfg {
        state.cargo_cfg = refreshed_cfg;
        state.active_cfg = build_in_process_cfg(&state.cargo_cfg);
    }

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
                            if let Some(sig) = report.world_sig
                                && let Ok(eng) = NavEngine::open(&opts.world_path)
                            {
                                attach_verified_world_plan(
                                    &eng,
                                    rsym_index::VerifiedWorldPlan {
                                        host_cfg_raw: report.host_cfg_raw,
                                        ws_crate_features: report.ws_crate_features,
                                        ws_manifest_snapshot: report.ws_manifest_snapshot.clone(),
                                    },
                                    &opts.cargo_cfg,
                                );
                                Ok(IndexSuccess {
                                    engine: Arc::new(eng),
                                    world_sig: Some(sig),
                                    completeness: IndexCompleteness::Full,
                                    degraded_world_path: None,
                                    degraded_reason: None,
                                    error_category: None,
                                    ws_manifest_snapshot: report.ws_manifest_snapshot,
                                    verified_file_sigs: report.verified_file_sigs,
                                    summary_msg,
                                })
                            } else {
                                match open_verified_engine(
                                    &opts.world_path,
                                    &opts.manifest_path,
                                    opts.include_std,
                                    opts.allow_proc_macros,
                                    &opts.cargo_cfg,
                                ) {
                                    VerifiedOpen::Loaded(eng, sig, snap) => Ok(IndexSuccess {
                                        engine: eng,
                                        world_sig: Some(sig),
                                        completeness: IndexCompleteness::Full,
                                        degraded_world_path: None,
                                        degraded_reason: None,
                                        error_category: None,
                                        ws_manifest_snapshot: if report
                                            .ws_manifest_snapshot
                                            .is_empty()
                                        {
                                            snap
                                        } else {
                                            report.ws_manifest_snapshot
                                        },
                                        verified_file_sigs: report.verified_file_sigs,
                                        summary_msg,
                                    }),
                                    _ => run_isolated_indexer_child(
                                        &opts,
                                        &degraded_world,
                                        allow_degraded_reuse,
                                    ),
                                }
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
            let _ = tx.send(IndexDone { index_gen, result });
            release_parser_scratch();
            mimalloc_collect();
        })
    {
        let _ = tx_err.send(IndexDone {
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
    let eng = NavEngine::open(degraded_path).map_err(|e| {
        let raw = format!("index write error opening degraded snapshot: {e}");
        IndexFailure {
            category: classify_index_error(&raw),
            summary: sanitize_error_summary(&raw),
        }
    })?;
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
    if report.incremental
        && let Some(sig) = report.world_sig
        && let Ok(eng) = NavEngine::open(&opts.world_path)
    {
        attach_verified_world_plan(
            &eng,
            rsym_index::VerifiedWorldPlan {
                host_cfg_raw: report.host_cfg_raw,
                ws_crate_features: report.ws_crate_features,
                ws_manifest_snapshot: report.ws_manifest_snapshot.clone(),
            },
            &opts.cargo_cfg,
        );
        return Ok(IndexSuccess {
            engine: Arc::new(eng),
            world_sig: Some(sig),
            completeness: IndexCompleteness::Full,
            degraded_world_path: None,
            degraded_reason: None,
            error_category: None,
            ws_manifest_snapshot: report.ws_manifest_snapshot,
            verified_file_sigs: report.verified_file_sigs,
            summary_msg,
        });
    }
    match open_verified_engine(
        &opts.world_path,
        &opts.manifest_path,
        opts.include_std,
        opts.allow_proc_macros,
        &opts.cargo_cfg,
    ) {
        VerifiedOpen::Loaded(eng, sig, snap) => Ok(IndexSuccess {
            engine: eng,
            world_sig: Some(sig),
            completeness: IndexCompleteness::Full,
            degraded_world_path: None,
            degraded_reason: None,
            error_category: None,
            ws_manifest_snapshot: if report.ws_manifest_snapshot.is_empty() {
                snap
            } else {
                report.ws_manifest_snapshot
            },
            verified_file_sigs: report.verified_file_sigs,
            summary_msg,
        }),
        _ => Err(IndexFailure {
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
    let parsed_snap = parsed_opt
        .map(|p| p.ws_manifest_snapshot)
        .unwrap_or_default();
    match open_verified_engine(
        &opts.world_path,
        &opts.manifest_path,
        opts.include_std,
        opts.allow_proc_macros,
        &opts.cargo_cfg,
    ) {
        VerifiedOpen::Loaded(eng, sig, snap) => Ok(IndexSuccess {
            engine: eng,
            world_sig: Some(sig),
            completeness: IndexCompleteness::Full,
            degraded_world_path: None,
            degraded_reason: None,
            error_category: None,
            ws_manifest_snapshot: if parsed_snap.is_empty() {
                snap
            } else {
                parsed_snap
            },
            verified_file_sigs: None,
            summary_msg,
        }),
        _ => Err(IndexFailure {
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
    state.progress_seq += 1;
    let create_req = Request::new(
        RequestId::from(format!("rsym-prog-{}", state.progress_seq)),
        "window/workDoneProgress/create".to_owned(),
        json!({ "token": PROGRESS_TOKEN }),
    );
    let _ = connection.sender.send(Message::Request(create_req));
    let _ = connection
        .sender
        .send(Message::Notification(Notification::new(
            "$/progress".to_owned(),
            json!({
                "token": PROGRESS_TOKEN,
                "value": { "kind": "begin", "title": "rsym", "message": "Checking index..." }
            }),
        )));
    send_progress_end(connection, message);
}

pub(super) fn send_progress_end(connection: &Connection, message: &str) {
    let _ = connection
        .sender
        .send(Message::Notification(Notification::new(
            "$/progress".to_owned(),
            json!({
                "token": PROGRESS_TOKEN,
                "value": { "kind": "end", "message": message }
            }),
        )));
}

#[derive(Default)]
pub(super) struct NotificationAction {
    pub(super) reindex: bool,
    pub(super) diagnostics: bool,
    pub(super) closed_doc: Option<(PathBuf, String, usize)>,
    pub(super) cancel_syntax_key: Option<PathBuf>,
}

pub(super) fn is_rust_source_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("rs"))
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
                    key,
                    OpenDocument {
                        uri,
                        path,
                        text,
                        is_dirty,
                        parsed: None,
                    },
                );
                if is_dirty {
                    state.dirty_overlay_stale = true;
                }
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
                let current = if p.content_changes.iter().any(|c| c.range.is_none()) {
                    apply_content_changes(None, p.content_changes)
                } else if let Some(d) = state.docs.get(&key) {
                    apply_content_changes(Some(d.text.as_ref()), p.content_changes)
                } else {
                    let disk = fs::read_to_string(&path).ok();
                    apply_content_changes(disk.as_deref(), p.content_changes)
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
                        },
                    );
                }
                state.dirty_overlay_stale = true;
                return NotificationAction {
                    cancel_syntax_key,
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
                    if is_rust_source_path(&key)
                        && state
                            .indexed_file_sigs
                            .get(&key)
                            .copied()
                            .is_none_or(|rec| stat_file_sig(&key) != Some(rec))
                    {
                        Arc::make_mut(&mut state.stale_disk_files).insert(key.clone());
                    }
                    if state.syntax_diagnostics_enabled
                        && is_rust_source_path(&key)
                        && let Some(doc) = state.docs.get(&key)
                    {
                        let now = Instant::now();
                        state.syntax_rt.pending.insert(
                            key,
                            PendingSyntaxCheck {
                                uri: doc.uri.clone(),
                                scheduled_at: now,
                                due_at: now,
                            },
                        );
                    }
                    return NotificationAction {
                        reindex: true,
                        diagnostics: true,
                        closed_doc: None,
                        cancel_syntax_key: None,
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
                    if !state.docs.values().any(|d| d.is_dirty) && !state.dirty_overlay.is_empty() {
                        state.dirty_overlay = Arc::new(DirtyOverlay::new());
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
                        reindex: false,
                        diagnostics: false,
                        closed_doc: Some((key, uri, closed_bytes)),
                        cancel_syntax_key: None,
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
                    closed_doc: None,
                    cancel_syntax_key: None,
                };
            }
            NotificationAction::default()
        }
        _ => NotificationAction::default(),
    }
}
