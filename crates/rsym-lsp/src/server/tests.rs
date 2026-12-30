use super::*;

#[test]
fn workspace_trust_cli_disable_overrides_init_options() {
    let mut cfg = LspConfig {
        diagnostics: false,
        diagnostics_forced_off: true,
        syntax_diagnostics: false,
        syntax_diagnostics_forced_off: true,
        allow_proc_macros: false,
        proc_macros_forced_off: true,
        ..LspConfig::default()
    };
    let params = json!({
        "initializationOptions": {
            "trustWorkspace": true,
            "diagnostics": "clippy",
            "syntaxDiagnostics": { "enable": true },
            "procMacros": true
        }
    });
    let (diag, _cmd, syn_diag, pm, _inlay, _param_hints, outline_active, _cargo) =
        parse_init_options(&params, &cfg, true);
    assert!(outline_active);
    assert!(
        !diag,
        "--no-diagnostics must never be overridden by initializationOptions"
    );
    assert!(
        !syn_diag,
        "--no-syntax-diagnostics must never be overridden by initializationOptions"
    );
    assert!(
        !pm,
        "--no-proc-macros must never be overridden by initializationOptions"
    );

    // Without forced-off flags, explicit opt-in via initializationOptions works cleanly.
    cfg.diagnostics_forced_off = false;
    cfg.syntax_diagnostics_forced_off = false;
    cfg.proc_macros_forced_off = false;
    let (diag2, cmd2, syn_diag2, pm2, _inlay2, param_hints2, outline_active2, cargo2) =
        parse_init_options(&params, &cfg, true);
    assert!(diag2);
    assert_eq!(cmd2, "clippy");
    assert!(syn_diag2);
    assert!(pm2);
    assert!(!param_hints2);
    assert!(outline_active2);
    assert!(cargo2.is_default());

    let params_cfg = json!({
        "initializationOptions": {
            "syntaxDiagnostics": { "enable": false },
            "inlayHints": { "parameterNames": true },
            "outline": { "mode": "all" },
            "cargo": {
                "target": "x86_64-unknown-linux-gnu",
                "noDefaultFeatures": true,
                "features": ["mshv", "pci"]
            }
        }
    });
    let (_, _, syn_diag3, _, _, param_hints3, outline_active3, cargo3) =
        parse_init_options(&params_cfg, &cfg, true);
    assert!(!syn_diag3);
    assert!(param_hints3);
    assert!(!outline_active3);
    assert_eq!(cargo3.target.as_deref(), Some("x86_64-unknown-linux-gnu"));
    assert!(cargo3.no_default_features);
    assert_eq!(cargo3.features, vec!["mshv".to_owned(), "pci".to_owned()]);
}

fn assert_json_symbol_containment(sym: &Value) {
    let name = sym["name"].as_str().unwrap_or("");
    assert!(!name.is_empty(), "symbol name must be non-empty: {sym}");
    let pos = |p: &Value| {
        (
            p["line"].as_u64().unwrap() as u32,
            p["character"].as_u64().unwrap() as u32,
        )
    };
    let rs = pos(&sym["range"]["start"]);
    let re = pos(&sym["range"]["end"]);
    let ss = pos(&sym["selectionRange"]["start"]);
    let se = pos(&sym["selectionRange"]["end"]);
    assert!(
        rs <= ss && ss <= se && se <= re,
        "LSP containment violated for `{name}`: range={rs:?}..{re:?}, selection={ss:?}..{se:?}"
    );
    if let Some(children) = sym.get("children").and_then(Value::as_array) {
        for child in children {
            assert_json_symbol_containment(child);
        }
    }
}

#[test]
fn document_symbol_works_when_engine_is_none() {
    let dir = std::env::temp_dir().join(format!("rsym-lsp-cold-unit-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let open_path = dir.join("main.rs");
    let closed_path = dir.join("helper.rs");
    let open_src = concat!(
        "mod helper;\n",
        "pub struct User { pub id: u32 }\n",
        "impl User { pub fn new(id: u32) -> Self { Self { id } } }\n",
        "fn main() {}\n",
    );
    let closed_src = "pub fn assist() -> usize { 1 }\n";
    fs::write(&open_path, open_src).unwrap();
    fs::write(&closed_path, closed_src).unwrap();

    let mut open_texts = FxHashMap::default();
    open_texts.insert(canonical_key(&open_path), Arc::from(open_src));
    let snap = QuerySnapshot {
        root_id: 0,
        ws_root: Arc::new(dir.clone()),
        world_path: Arc::new(PathBuf::new()),
        world_file_sig: None,
        cargo_cfg: Arc::new(CargoConfig::default()),
        effective_cargo_cfg: Arc::new(EffectiveCargoConfig::default()),
        engine: None,
        extra_workspace_engines: Vec::new(),
        dormant_worlds: Vec::new(),
        other_roots_dirty_files: Arc::new(FxHashSet::default()),
        world_gen: 1,
        overlay_gen: 1,
        inlay_hints_enabled: true,
        inlay_parameter_names: false,
        outline_active_only: true,
        max_references: DEFAULT_MAX_REFERENCES,
        max_incoming_calls: DEFAULT_MAX_INCOMING_CALLS,
        client_caps: ClientCaps::default(),
        active_cfg: Arc::new(CfgOptions::host_fallback()),
        dirty_overlay: Arc::new(DirtyOverlay::new()),
        pending_dirty_docs: Arc::new(Vec::new()),
        open_texts: Arc::new(open_texts),
        doc_versions: Arc::new(FxHashMap::default()),
        client_versions: Arc::new(FxHashMap::default()),
        compiler_quick_fixes: Arc::new(FxHashMap::default()),
        compiler_quick_fix_bindings: Arc::new(FxHashMap::default()),
        inactive_cfg_files: Arc::new(FxHashMap::default()),
        stale_disk_files: Arc::new(FxHashSet::default()),
        stale_crate_dirs: Arc::new(Vec::new()),
    };
    let cancel = AtomicBool::new(false);
    let mut cache = EphemeralLineCache::with_open_texts(Arc::clone(&snap.open_texts));

    // 1. Open buffer path with `snap.engine == None`
    let open_uri = path_to_uri(&open_path).unwrap();
    let res_open = dispatch_request(
        &snap,
        "textDocument/documentSymbol",
        json!({ "textDocument": { "uri": open_uri } }),
        &mut cache,
        &cancel,
    )
    .expect("documentSymbol open buffer");
    let syms_open = res_open.as_array().expect("symbol array");
    let names_open: Vec<&str> = syms_open
        .iter()
        .filter_map(|s| s["name"].as_str())
        .collect();
    assert!(
        names_open.contains(&"helper")
            && names_open.contains(&"User")
            && names_open.contains(&"main"),
        "expected full outline when engine is None, got {names_open:?}"
    );
    for s in syms_open {
        assert_json_symbol_containment(s);
    }

    // 2. Closed disk file path with `snap.engine == None`
    let closed_uri = path_to_uri(&closed_path).unwrap();
    let res_closed = dispatch_request(
        &snap,
        "textDocument/documentSymbol",
        json!({ "textDocument": { "uri": closed_uri } }),
        &mut cache,
        &cancel,
    )
    .expect("documentSymbol closed file");
    let syms_closed = res_closed.as_array().expect("symbol array");
    assert_eq!(syms_closed.len(), 1);
    assert_eq!(syms_closed[0]["name"], json!("assist"));
    assert_json_symbol_containment(&syms_closed[0]);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn call_hierarchy_item_clamps_selection_range_on_short_and_zero_len_defs() {
    let dir = std::env::temp_dir().join(format!("rsym-lsp-ch-unit-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let file = dir.join("lib.rs");
    let src = "pub\nfn very_long_generated_function_name() {}\n";
    fs::write(&file, src).unwrap();

    let snap = QuerySnapshot {
        root_id: 0,
        ws_root: Arc::new(dir.clone()),
        world_path: Arc::new(PathBuf::new()),
        world_file_sig: None,
        cargo_cfg: Arc::new(CargoConfig::default()),
        effective_cargo_cfg: Arc::new(EffectiveCargoConfig::default()),
        engine: None,
        extra_workspace_engines: Vec::new(),
        dormant_worlds: Vec::new(),
        other_roots_dirty_files: Arc::new(FxHashSet::default()),
        world_gen: 1,
        overlay_gen: 1,
        inlay_hints_enabled: true,
        inlay_parameter_names: false,
        outline_active_only: true,
        max_references: DEFAULT_MAX_REFERENCES,
        max_incoming_calls: DEFAULT_MAX_INCOMING_CALLS,
        client_caps: ClientCaps::default(),
        active_cfg: Arc::new(CfgOptions::host_fallback()),
        dirty_overlay: Arc::new(DirtyOverlay::new()),
        pending_dirty_docs: Arc::new(Vec::new()),
        open_texts: Arc::new(FxHashMap::default()),
        doc_versions: Arc::new(FxHashMap::default()),
        client_versions: Arc::new(FxHashMap::default()),
        compiler_quick_fixes: Arc::new(FxHashMap::default()),
        compiler_quick_fix_bindings: Arc::new(FxHashMap::default()),
        inactive_cfg_files: Arc::new(FxHashMap::default()),
        stale_disk_files: Arc::new(FxHashSet::default()),
        stale_crate_dirs: Arc::new(Vec::new()),
    };
    let mut cache = EphemeralLineCache::new();

    // Case 1: zero-len byte span (`byte_len = 0`)
    let zero_def = ResolvedDef {
        crate_name: "demo".to_owned(),
        crate_id: 0,
        local_def: 1,
        name: "very_long_generated_function_name".to_owned(),
        kind: "fn".to_owned(),
        visibility: "pub".to_owned(),
        signature: "pub fn very_long_generated_function_name()".to_owned(),
        module_path: "crate".to_owned(),
        location: rsym_resolve::Location {
            file: file.to_string_lossy().into_owned(),
            line: 2,
            col: 1,
            end_line: 2,
            end_col: 1,
            byte_start: 4,
            byte_len: 0,
        },
    };
    let item_zero = def_to_call_hierarchy_item(&snap, &zero_def, &mut cache).unwrap();
    assert!(
        item_zero.range.start <= item_zero.selection_range.start
            && item_zero.selection_range.start <= item_zero.selection_range.end
            && item_zero.selection_range.end <= item_zero.range.end,
        "zero-len item violated containment: {item_zero:?}"
    );
    assert_eq!(item_zero.selection_range, item_zero.range);

    // Case 2: short single-line span (e.g. macro call span shorter than expanded def name)
    let short_def = ResolvedDef {
        location: rsym_resolve::Location {
            file: file.to_string_lossy().into_owned(),
            line: 1,
            col: 1,
            end_line: 1,
            end_col: 4,
            byte_start: 0,
            byte_len: 3,
        },
        ..zero_def.clone()
    };
    let item_short = def_to_call_hierarchy_item(&snap, &short_def, &mut cache).unwrap();
    assert!(
        item_short.range.start <= item_short.selection_range.start
            && item_short.selection_range.start <= item_short.selection_range.end
            && item_short.selection_range.end <= item_short.range.end,
        "short single-line item violated containment: {item_short:?}"
    );
    assert_eq!(item_short.selection_range.end.character, 3);

    // Case 3: multi-line span whose first line (`pub`) is shorter than `def.name` ->
    // selectionRange locates the actual `fn` name token on line 1 (`very_long_generated_function_name`).
    let multiline_def = ResolvedDef {
        location: rsym_resolve::Location {
            file: file.to_string_lossy().into_owned(),
            line: 1,
            col: 1,
            end_line: 2,
            end_col: 42,
            byte_start: 0,
            byte_len: src.len() as u32 - 1,
        },
        ..zero_def.clone()
    };
    let item_multi = def_to_call_hierarchy_item(&snap, &multiline_def, &mut cache).unwrap();
    assert!(
        item_multi.range.start <= item_multi.selection_range.start
            && item_multi.selection_range.start <= item_multi.selection_range.end
            && item_multi.selection_range.end <= item_multi.range.end,
        "multiline item violated containment: {item_multi:?}"
    );
    assert_eq!(item_multi.selection_range.start.line, 1);
    assert_eq!(item_multi.selection_range.start.character, 3);
    assert_eq!(
        item_multi.selection_range.end.character,
        3 + "very_long_generated_function_name".len() as u32
    );

    // Case 4: multi-line span where `def.name` is macro-synthesized (absent from source) ->
    // fallback selectionRange stays clamped to the end of the first line (`pub`, col 3).
    let macro_def = ResolvedDef {
        name: "macro_synthesized_unseen_fn".to_owned(),
        ..multiline_def
    };
    let item_macro = def_to_call_hierarchy_item(&snap, &macro_def, &mut cache).unwrap();
    assert!(
        item_macro.range.start <= item_macro.selection_range.start
            && item_macro.selection_range.start <= item_macro.selection_range.end
            && item_macro.selection_range.end <= item_macro.range.end,
        "macro multiline item violated containment: {item_macro:?}"
    );
    assert_eq!(item_macro.selection_range.end.line, 0);
    assert_eq!(item_macro.selection_range.end.character, 3);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn priority_scheduler_orders_tiers_sets_preempt_flag_and_supersedes_edited_uri() {
    let sched = QueryScheduler::new();
    let mk_job = |id: i32, method: &str, uri: Option<&str>| {
        let cancel = Arc::new(AtomicBool::new(false));
        let snap = QuerySnapshot {
            root_id: 0,
            ws_root: Arc::new(PathBuf::new()),
            world_path: Arc::new(PathBuf::new()),
            world_file_sig: None,
            cargo_cfg: Arc::new(CargoConfig::default()),
            effective_cargo_cfg: Arc::new(EffectiveCargoConfig::default()),
            engine: None,
            extra_workspace_engines: Vec::new(),
            dormant_worlds: Vec::new(),
            other_roots_dirty_files: Arc::new(FxHashSet::default()),
            world_gen: 1,
            overlay_gen: 1,
            inlay_hints_enabled: true,
            inlay_parameter_names: false,
            outline_active_only: true,
            max_references: DEFAULT_MAX_REFERENCES,
            max_incoming_calls: DEFAULT_MAX_INCOMING_CALLS,
            client_caps: ClientCaps::default(),
            active_cfg: Arc::new(CfgOptions::host_fallback()),
            dirty_overlay: Arc::new(DirtyOverlay::new()),
            pending_dirty_docs: Arc::new(Vec::new()),
            open_texts: Arc::new(FxHashMap::default()),
            doc_versions: Arc::new(FxHashMap::default()),
            client_versions: Arc::new(FxHashMap::default()),
            compiler_quick_fixes: Arc::new(FxHashMap::default()),
            compiler_quick_fix_bindings: Arc::new(FxHashMap::default()),
            inactive_cfg_files: Arc::new(FxHashMap::default()),
            stale_disk_files: Arc::new(FxHashSet::default()),
            stale_crate_dirs: Arc::new(Vec::new()),
        };
        let job = QueryJob {
            req: Request::new(RequestId::from(id), method.to_owned(), Value::Null),
            snapshot: snap,
            cancel: Arc::clone(&cancel),
            priority: classify_priority(method),
            doc_uri: uri.map(str::to_owned),
        };
        (job, cancel)
    };

    let (bg, _) = mk_job(1, "callHierarchy/incomingCalls", Some("file:///a.rs"));
    let (norm_stale, norm_cancel) = mk_job(2, "textDocument/inlayHint", Some("file:///a.rs"));
    let (norm_keep, norm_keep_cancel) =
        mk_job(5, "textDocument/documentSymbol", Some("file:///a.rs"));
    let (hi_def, def_cancel) = mk_job(3, "textDocument/definition", Some("file:///a.rs"));
    let (hi_hov, hov_cancel) = mk_job(4, "textDocument/hover", Some("file:///a.rs"));

    sched.try_push(bg).unwrap();
    assert!(!sched.high_pending.load(Ordering::Acquire));
    sched.try_push(norm_stale).unwrap();
    sched.try_push(norm_keep).unwrap();
    assert!(!sched.high_pending.load(Ordering::Acquire));
    sched.try_push(hi_def).unwrap();
    assert!(sched.high_pending.load(Ordering::Acquire));
    sched.try_push(hi_hov).unwrap();

    // Editing `file:///a.rs` cancels AND immediately evicts queued hover & inlayHint, NOT definition or documentSymbol!
    let evicted = sched.cancel_stale_for_uri("file:///a.rs");
    assert!(hov_cancel.load(Ordering::Relaxed));
    assert!(norm_cancel.load(Ordering::Relaxed));
    assert!(!def_cancel.load(Ordering::Relaxed));
    assert!(!norm_keep_cancel.load(Ordering::Relaxed));
    assert_eq!(evicted.len(), 2);
    assert!(evicted.contains(&RequestId::from(4)));
    assert!(evicted.contains(&RequestId::from(2)));

    // High jobs pop before paused background, Normal, and queued Background!
    match sched.pop_next(true) {
        NextWork::Run(j) => assert_eq!(j.req.id, RequestId::from(3)),
        _ => panic!("expected High definition first"),
    }
    assert!(!sched.high_pending.load(Ordering::Acquire));
    // Once High is drained, paused background resumes immediately before new queued work!
    assert!(matches!(sched.pop_next(true), NextWork::ResumePausedBg));
    // Without a paused background job, Normal pops before Background!
    match sched.pop_next(false) {
        NextWork::Run(j) => assert_eq!(j.req.id, RequestId::from(5)),
        _ => panic!("expected Normal before Background"),
    }
    match sched.pop_next(false) {
        NextWork::Run(j) => assert_eq!(j.req.id, RequestId::from(1)),
        _ => panic!("expected Background last"),
    }
}

#[test]
fn lazy_world_cfg_load_rejects_mismatched_client_world_sig() {
    let dir = std::env::temp_dir().join(format!("rsym-lsp-cfg-iso-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let ws = dir.join("ws");
    let shards = dir.join("shards");
    let world_path = rsym_index::default_world_path(&ws);
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"iso_ws\"\nversion = \"0.1.0\"\nedition = \"2024\"\n[features]\nalt_feat = []\n",
    )
    .unwrap();
    fs::write(
        ws.join("src/lib.rs"),
        "#[cfg(feature = \"alt_feat\")]\npub fn only_alt() {}\npub fn base_fn() {}\n",
    )
    .unwrap();

    let cfg_a = CargoConfig::default();
    rsym_index::index_workspace(&rsym_index::IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: shards.clone(),
        include_std: false,
        allow_proc_macros: false,
        cargo_cfg: cfg_a.clone(),
        threads: 2,
    })
    .unwrap();
    let sig_a = world_file_sig(&world_path).unwrap();
    let engine_a = NavEngine::open(&world_path).unwrap();
    assert!(!engine_a.has_world_cfg());

    // Client B overwrites `.rsym/world.ridx` + `plan.json` with a different feature set.
    std::thread::sleep(Duration::from_millis(20));
    let mut cfg_b = CargoConfig::default();
    cfg_b.features.push("alt_feat".to_owned());
    rsym_index::index_workspace(&rsym_index::IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: shards,
        include_std: false,
        allow_proc_macros: false,
        cargo_cfg: cfg_b.clone(),
        threads: 2,
    })
    .unwrap();
    let sig_b = world_file_sig(&world_path).unwrap();
    assert_ne!(sig_a, sig_b);

    // Client A tries to lazily load WorldCfgTable for `engine_a` (opened with `sig_a`):
    // MUST reject Client B's `plan.json`!
    ensure_engine_world_cfg_loaded(&engine_a, &world_path, Some(sig_a), &cfg_a);
    assert!(
        !engine_a.has_world_cfg(),
        "engine_a must NOT adopt Client B's WorldCfgTable when world_sig differs"
    );

    // Positive control: Client B's engine (opened with `sig_b`) DOES load its matching WorldCfgTable.
    let engine_b = NavEngine::open(&world_path).unwrap();
    ensure_engine_world_cfg_loaded(&engine_b, &world_path, Some(sig_b), &cfg_b);
    assert!(
        engine_b.has_world_cfg(),
        "engine_b must load matching WorldCfgTable"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn build_query_snapshot_shares_unchanged_dirty_files_and_handles_close_reopen() {
    let dir = std::env::temp_dir().join(format!("rsym-lsp-overlay-share-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let ws = dir.join("ws");
    let shards = dir.join("shards");
    let world_path = rsym_index::default_world_path(&ws);
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"ov_share\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    let lib_rs = ws.join("src/lib.rs");
    let a_rs = ws.join("src/a.rs");
    let b_rs = ws.join("src/b.rs");
    fs::write(&lib_rs, "pub mod a;\npub mod b;\n").unwrap();
    fs::write(&a_rs, "pub fn alpha() {}\n").unwrap();
    fs::write(&b_rs, "pub fn beta() {}\n").unwrap();

    rsym_index::index_workspace(&rsym_index::IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: shards,
        include_std: false,
        allow_proc_macros: false,
        cargo_cfg: CargoConfig::default(),
        threads: 2,
    })
    .unwrap();

    let engine = Arc::new(NavEngine::open(&world_path).unwrap());
    let cargo_cfg = CargoConfig::default();
    let effective_cargo_cfg = EffectiveCargoConfig::from_requested(&ws, &cargo_cfg);
    let active_cfg = build_in_process_cfg(&cargo_cfg);
    let now = Instant::now();
    let mut state = ServerState {
        root_id: 0,
        ws_root: Arc::new(ws.clone()),
        canon_ws_root: canonical_key_tolerant(&ws),
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: dir.join("shards"),
        include_std: false,
        explicit_include_std: Some(false),
        allow_proc_macros: false,
        diagnostics_forced_off: false,
        syntax_diagnostics_forced_off: false,
        proc_macros_forced_off: false,
        init_cargo_cfg: cargo_cfg.clone(),
        explicit_cargo_override: false,
        cargo_cfg,
        effective_cargo_cfg,
        threads: 2,
        isolate_indexer: false,
        inlay_hints_enabled: true,
        inlay_parameter_names: true,
        outline_active_only: false,
        max_references: DEFAULT_MAX_REFERENCES,
        max_incoming_calls: DEFAULT_MAX_INCOMING_CALLS,
        client_caps: ClientCaps::default(),
        work_done_progress_active: true,
        watch_registration_failed: false,
        pending_server_reqs: FxHashMap::default(),
        progress_token: PROGRESS_TOKEN.to_owned(),
        active_cfg,
        engine: Some(engine),
        engine_state: EngineState::Full,
        non_ws_crate_dirs: FxHashSet::default(),
        full_manifest_snapshot: Vec::new(),
        active_degraded_world: None,
        index_gen: 0,
        retry_attempt: 0,
        next_retry_at: None,
        last_error_notice_key: None,
        world_file_sig: world_file_sig(&world_path),
        rejected_world_sig: None,
        world_cfg_checked_sig: None,
        world_gen: 1,
        overlay_gen: 0,
        next_doc_version: 1,
        docs: FxHashMap::default(),
        uri_to_key: FxHashMap::default(),
        open_texts: Arc::new(FxHashMap::default()),
        doc_versions: Arc::new(FxHashMap::default()),
        client_versions: Arc::new(FxHashMap::default()),
        dirty_overlay: Arc::new(DirtyOverlay::new()),
        dirty_docs_snapshot: Arc::new(Vec::new()),
        dirty_overlay_stale: false,
        indexed_file_sigs: FxHashMap::default(),
        observed_disk_changes: FxHashMap::default(),
        watcher_observed_sigs: FxHashMap::default(),
        stale_disk_files: Arc::new(FxHashSet::default()),
        stale_crate_dirs: Arc::new(Vec::new()),
        diag_uris: FxHashSet::default(),
        cargo_diags: FxHashMap::default(),
        cargo_diag_doc_versions: FxHashMap::default(),
        cargo_diag_client_versions: FxHashMap::default(),
        cargo_diag_fingerprints: FxHashMap::default(),
        syntax_diags: FxHashMap::default(),
        inactive_cfg_diags: FxHashMap::default(),
        inactive_cfg_files: Arc::new(FxHashMap::default()),
        inactive_cfg_logged: FxHashMap::default(),
        compiler_quick_fixes: Arc::new(FxHashMap::default()),
        compiler_quick_fix_bindings: Arc::new(FxHashMap::default()),
        syntax_diagnostics_enabled: true,
        syntax_rt: SyntaxDiagRuntime::default(),
        last_diag_gen: 0,
        diag_runner: DiagnosticsRunner::with_command(ws.clone(), false, ""),
        indexing_in_flight: false,
        pending_trailing_reindex: false,
        last_activity: now,
        idle_purged: false,
        last_fallback_sig_check: now,
        last_idle_gc_at: None,
        idle_gc_enabled: true,
        explicit_world_override: false,
        activation: RootActivation::Active,
        index_queued: false,
        progress_seq: 0,
    };

    let open_dirty = |state: &mut ServerState, p: &Path, text: &str| {
        let key = canonical_key(p);
        let arc: Arc<str> = Arc::from(text);
        Arc::make_mut(&mut state.open_texts).insert(key.clone(), Arc::clone(&arc));
        state.docs.insert(
            key,
            OpenDocument {
                uri: path_to_uri(p).unwrap_or_default(),
                path: p.to_path_buf(),
                text: arc,
                is_dirty: true,
                parsed: None,
                line_index: None,
            },
        );
        state.dirty_overlay_stale = true;
    };

    open_dirty(&mut state, &a_rs, "pub fn alpha_v1() {}\n");
    open_dirty(&mut state, &b_rs, "pub fn beta_v1() {}\n");
    let snap1 = build_query_snapshot(&mut state);
    let a1 = Arc::clone(snap1.dirty_overlay.find_by_path(&a_rs).unwrap());
    let b1 = Arc::clone(snap1.dirty_overlay.find_by_path(&b_rs).unwrap());
    assert_ne!(a1.slot, b1.slot);

    // Edit only `a.rs`: `b.rs` must share the exact same Arc<OverlayFile> in snap2!
    open_dirty(&mut state, &a_rs, "pub fn alpha_v2() {}\n");
    let snap2 = build_query_snapshot(&mut state);
    let a2 = snap2.dirty_overlay.find_by_path(&a_rs).unwrap();
    let b2 = snap2.dirty_overlay.find_by_path(&b_rs).unwrap();
    assert!(
        Arc::ptr_eq(&b1, b2),
        "unchanged dirty file b.rs must be shared without deep cloning"
    );
    assert!(!Arc::ptr_eq(&a1, a2));
    assert_eq!(a2.defs[0].name, "alpha_v2");
    assert_eq!(a1.defs[0].name, "alpha_v1", "snap1 must remain isolated");

    // Close `a.rs` and verify `b.rs` stays shared; then reopen `a.rs` dirty.
    let key_a = canonical_key(&a_rs);
    state.docs.remove(&key_a);
    Arc::make_mut(&mut state.open_texts).remove(&key_a);
    state.dirty_overlay_stale = true;
    let snap3 = build_query_snapshot(&mut state);
    assert!(snap3.dirty_overlay.find_by_path(&a_rs).is_none());
    assert!(Arc::ptr_eq(
        &b1,
        snap3.dirty_overlay.find_by_path(&b_rs).unwrap()
    ));

    open_dirty(&mut state, &a_rs, "pub fn alpha_v3() {}\n");
    let snap4 = build_query_snapshot(&mut state);
    assert_eq!(
        snap4.dirty_overlay.find_by_path(&a_rs).unwrap().defs[0].name,
        "alpha_v3"
    );
    assert!(Arc::ptr_eq(
        &b1,
        snap4.dirty_overlay.find_by_path(&b_rs).unwrap()
    ));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn idle_reclaim_preserves_unsaved_combined_cfg_outline_and_world_cfg() {
    let dir = std::env::temp_dir().join(format!("rsym-lsp-idle-cfg-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let ws = dir.join("ws");
    let shards = dir.join("shards");
    let world_path = rsym_index::default_world_path(&ws);
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        r#"[package]
name = "idle_cfg_ws"
version = "0.1.0"
edition = "2024"

[features]
default = ["regular"]
regular = []
extra = []
"#,
    )
    .unwrap();
    let lib_rs = ws.join("src/lib.rs");
    let disk_src = r#"#[cfg(feature = "regular")]
pub fn regular_fn() {}

#[cfg(feature = "extra")]
pub fn extra_fn() {}
"#;
    fs::write(&lib_rs, disk_src).unwrap();

    let cfg = CargoConfig::default();
    rsym_index::index_workspace(&rsym_index::IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: shards,
        include_std: false,
        allow_proc_macros: false,
        cargo_cfg: cfg.clone(),
        threads: 2,
    })
    .unwrap();

    let VerifiedOpen::Loaded(engine, _sig, _snap, _, _) =
        open_verified_engine(&world_path, &ws.join("Cargo.toml"), false, false, &cfg)
    else {
        panic!("expected VerifiedOpen::Loaded");
    };
    assert!(
        engine.has_world_cfg(),
        "open_verified_engine must attach WorldCfgTable immediately"
    );

    // Unsaved buffer introduces a NEW combined cfg expression absent from the disk index.
    let dirty_src = format!(
        "{disk_src}\n#[cfg(all(feature = \"regular\", not(feature = \"extra\")))]\npub fn edited_here() {{}}\n"
    );
    let of = engine
        .parse_overlay_file(&lib_rs, Arc::from(dirty_src.as_str()))
        .unwrap();
    let mut ov = DirtyOverlay::new();
    ov.insert(of.clone());
    // Server fallback `active_cfg` does NOT know Cargo's `default = ["regular"]`.
    let fallback_cfg = build_in_process_cfg(&cfg);

    let before: Vec<String> = engine
        .outline_overlay_file_with_overlay(&of, false, true, Some(&ov), &fallback_cfg)
        .into_iter()
        .map(|n| n.name)
        .collect();
    assert!(
        before.contains(&"regular_fn".to_owned()) && before.contains(&"edited_here".to_owned()),
        "pre-idle outline must include regular_fn and edited_here: {before:?}"
    );
    assert!(!before.contains(&"extra_fn".to_owned()));

    // Trigger the exact idle memory reclaim path!
    engine.advise_idle_cold();
    assert!(
        engine.has_world_cfg(),
        "advise_idle_cold must retain minimal WorldCfgTable for semantic consistency"
    );

    // Request outline again with IDENTICAL unchanged unsaved text & overlay.
    let after: Vec<String> = engine
        .outline_overlay_file_with_overlay(&of, false, true, Some(&ov), &fallback_cfg)
        .into_iter()
        .map(|n| n.name)
        .collect();
    assert_eq!(
        before, after,
        "outline of unchanged unsaved file must not drift after idle reclaim"
    );

    let _ = fs::remove_dir_all(&dir);
}

fn make_test_server_state(
    ws: &Path,
    world_path: &Path,
    shards: &Path,
    engine: Option<Arc<NavEngine>>,
    client_caps: ClientCaps,
) -> ServerState {
    let cargo_cfg = CargoConfig::default();
    let effective_cargo_cfg = EffectiveCargoConfig::from_requested(ws, &cargo_cfg);
    let active_cfg = build_in_process_cfg(&cargo_cfg);
    let non_ws_crate_dirs = engine
        .as_deref()
        .map(|e| non_workspace_crate_dirs(e.world()))
        .unwrap_or_default();
    let engine_state = if engine.is_some() {
        EngineState::Full
    } else {
        EngineState::None
    };
    let now = Instant::now();
    let work_done_progress_active = client_caps.work_done_progress;
    ServerState {
        root_id: 0,
        ws_root: Arc::new(ws.to_path_buf()),
        canon_ws_root: canonical_key_tolerant(ws),
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.to_path_buf(),
        shards_dir: shards.to_path_buf(),
        include_std: false,
        explicit_include_std: Some(false),
        allow_proc_macros: false,
        diagnostics_forced_off: false,
        syntax_diagnostics_forced_off: false,
        proc_macros_forced_off: false,
        init_cargo_cfg: cargo_cfg.clone(),
        explicit_cargo_override: false,
        cargo_cfg: cargo_cfg.clone(),
        effective_cargo_cfg,
        threads: 2,
        isolate_indexer: false,
        inlay_hints_enabled: true,
        inlay_parameter_names: true,
        outline_active_only: true,
        max_references: DEFAULT_MAX_REFERENCES,
        max_incoming_calls: DEFAULT_MAX_INCOMING_CALLS,
        client_caps,
        work_done_progress_active,
        watch_registration_failed: false,
        pending_server_reqs: FxHashMap::default(),
        progress_token: PROGRESS_TOKEN.to_owned(),
        active_cfg,
        engine,
        engine_state,
        non_ws_crate_dirs,
        full_manifest_snapshot: Vec::new(),
        active_degraded_world: None,
        index_gen: 0,
        retry_attempt: 0,
        next_retry_at: None,
        last_error_notice_key: None,
        world_file_sig: world_file_sig(world_path),
        rejected_world_sig: None,
        world_cfg_checked_sig: None,
        world_gen: 1,
        overlay_gen: 1,
        next_doc_version: 1,
        docs: FxHashMap::default(),
        uri_to_key: FxHashMap::default(),
        open_texts: Arc::new(FxHashMap::default()),
        doc_versions: Arc::new(FxHashMap::default()),
        client_versions: Arc::new(FxHashMap::default()),
        dirty_overlay: Arc::new(DirtyOverlay::new()),
        dirty_docs_snapshot: Arc::new(Vec::new()),
        dirty_overlay_stale: false,
        indexed_file_sigs: FxHashMap::default(),
        observed_disk_changes: FxHashMap::default(),
        watcher_observed_sigs: FxHashMap::default(),
        stale_disk_files: Arc::new(FxHashSet::default()),
        stale_crate_dirs: Arc::new(Vec::new()),
        diag_uris: FxHashSet::default(),
        cargo_diags: FxHashMap::default(),
        cargo_diag_doc_versions: FxHashMap::default(),
        cargo_diag_client_versions: FxHashMap::default(),
        cargo_diag_fingerprints: FxHashMap::default(),
        syntax_diags: FxHashMap::default(),
        inactive_cfg_diags: FxHashMap::default(),
        inactive_cfg_files: Arc::new(FxHashMap::default()),
        inactive_cfg_logged: FxHashMap::default(),
        compiler_quick_fixes: Arc::new(FxHashMap::default()),
        compiler_quick_fix_bindings: Arc::new(FxHashMap::default()),
        syntax_diagnostics_enabled: true,
        syntax_rt: SyntaxDiagRuntime::default(),
        last_diag_gen: 0,
        diag_runner: DiagnosticsRunner::with_command_and_config(
            ws.to_path_buf(),
            false,
            "check",
            cargo_cfg,
        ),
        indexing_in_flight: false,
        pending_trailing_reindex: false,
        last_activity: now,
        idle_purged: false,
        last_fallback_sig_check: now,
        last_idle_gc_at: None,
        idle_gc_enabled: true,
        explicit_world_override: false,
        activation: RootActivation::Active,
        index_queued: false,
        progress_seq: 0,
    }
}

#[test]
fn await_dot_completion_resolve_passes_identity_and_loads_docs_and_detail() {
    let dir = std::env::temp_dir().join(format!("rsym-lsp-await-resolve-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let ws = dir.join("ws");
    let shards = dir.join("shards");
    let world_path = rsym_index::default_world_path(&ws);
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"await_demo\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    let lib_rs = ws.join("src/lib.rs");
    let disk_src = concat!(
        "pub mod extra {\n",
        "    pub struct RemoteItem;\n",
        "}\n",
        "pub struct Client;\n",
        "impl Client {\n",
        "    /// Execute the async request.\n",
        "    pub fn foo(&self) -> u32 { 7 }\n",
        "}\n",
        "pub async fn fetch_client() -> Client { Client }\n",
        "pub async fn demo() {\n",
        "    let _ = fetch_client().await.foo();\n",
        "}\n",
    );
    fs::write(&lib_rs, disk_src).unwrap();

    rsym_index::index_workspace(&rsym_index::IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: shards.clone(),
        include_std: false,
        allow_proc_macros: false,
        cargo_cfg: CargoConfig::default(),
        threads: 2,
    })
    .unwrap();

    let engine = Arc::new(NavEngine::open(&world_path).unwrap());
    let caps = ClientCaps {
        completion_doc_markdown: true,
        hover_markdown: false,
        ..Default::default()
    };
    let mut state = make_test_server_state(&ws, &world_path, &shards, Some(engine), caps);
    let lib_uri = path_to_uri(&lib_rs).unwrap();

    // Open dirty buffer with `fetch_client().` so dot-completion proposes `await.foo`!
    let dirty_src = disk_src.replace("fetch_client().await.foo();", "fetch_client().");
    handle_notification(
        &mut state,
        Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({ "textDocument": { "uri": lib_uri, "version": 1, "text": dirty_src } }),
        ),
    );
    let snap = build_query_snapshot(&mut state);
    let cancel = AtomicBool::new(false);
    let mut cache = EphemeralLineCache::with_open_texts(Arc::clone(&snap.open_texts));

    // Line 10: `    let _ = fetch_client().` -> cursor right after `.` (col 27)
    let comp = dispatch_request(
        &snap,
        "textDocument/completion",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 10, "character": 27 } }),
        &mut cache,
        &cancel,
    )
    .expect("completion");
    let await_foo = comp["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["label"] == "await.foo")
        .unwrap_or_else(|| panic!("expected `await.foo` item in completion list: {comp}"));
    assert_eq!(
        await_foo.pointer("/data/expectedName"),
        Some(&json!("foo")),
        "decorated `await.foo` must transmit canonical `expectedName: \"foo\"`: {await_foo}"
    );

    let resolved = dispatch_request(
        &snap,
        "completionItem/resolve",
        await_foo.clone(),
        &mut cache,
        &cancel,
    )
    .expect("resolve await.foo");
    assert!(
        resolved["detail"]
            .as_str()
            .unwrap_or("")
            .contains("pub fn foo(&self) -> u32"),
        "await.foo must resolve signature detail: {resolved}"
    );
    assert!(
        resolved
            .pointer("/documentation/value")
            .and_then(Value::as_str)
            .unwrap_or("")
            .contains("Execute the async request."),
        "await.foo must resolve doc comment: {resolved}"
    );

    // Plaintext hover fallback when `hover_markdown == false`!
    let hov = dispatch_request(
        &snap,
        "textDocument/hover",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 6, "character": 12 } }),
        &mut cache,
        &cancel,
    )
    .expect("hover");
    assert_eq!(hov["contents"]["kind"], json!("plaintext"));
    assert!(
        !hov["contents"]["value"]
            .as_str()
            .unwrap_or("")
            .contains("```rust"),
        "plaintext hover must not wrap in markdown code fences: {hov}"
    );

    // Eager auto-import for minimal clients without `completionItem.resolveSupport` for `additionalTextEdits`!
    let eager_src = format!("{disk_src}\npub fn use_remote(_r: RemoteIt) {{}}\n");
    handle_notification(
        &mut state,
        Notification::new(
            "textDocument/didChange".to_owned(),
            json!({
                "textDocument": { "uri": lib_uri, "version": 2 },
                "contentChanges": [{ "text": eager_src }]
            }),
        ),
    );
    let snap2 = build_query_snapshot(&mut state);
    let mut cache2 = EphemeralLineCache::with_open_texts(Arc::clone(&snap2.open_texts));
    let eager_line = eager_src.lines().count() as u32 - 1;
    let eager_col = "pub fn use_remote(_r: RemoteIt".len() as u32;
    let comp_eager = dispatch_request(
        &snap2,
        "textDocument/completion",
        json!({
            "textDocument": { "uri": lib_uri },
            "position": { "line": eager_line, "character": eager_col }
        }),
        &mut cache2,
        &cancel,
    )
    .expect("eager completion");
    let remote = comp_eager["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["label"] == "RemoteItem")
        .unwrap_or_else(|| panic!("expected RemoteItem candidate: {comp_eager}"));
    assert!(
        remote
            .get("additionalTextEdits")
            .and_then(Value::as_array)
            .is_some_and(|a| !a.is_empty()),
        "minimal client without resolveSupport for additionalTextEdits must receive eager auto-import: {remote}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn did_change_configuration_live_updates_and_respects_cli_trust_boundaries() {
    let dir = std::env::temp_dir().join(format!("rsym-lsp-didchange-cfg-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    // 1. ClientCaps::from_init_params negotiates `workDoneProgress` and markdown defaults
    // (true when omitted; false when explicitly disabled or plaintext-only).
    let caps_default = ClientCaps::from_init_params(&json!({ "capabilities": {} }));
    assert!(caps_default.work_done_progress);
    assert!(caps_default.hover_markdown);
    assert!(!caps_default.signature_label_offsets);
    assert!(!caps_default.completion_resolve_additional_edits);

    let caps_plaintext_only = ClientCaps::from_init_params(&json!({
        "capabilities": {
            "textDocument": {
                "hover": { "contentFormat": ["plaintext"] },
                "completion": { "completionItem": { "documentationFormat": ["plaintext"] } },
                "signatureHelp": { "signatureInformation": { "documentationFormat": ["plaintext"] } }
            }
        }
    }));
    assert!(!caps_plaintext_only.hover_markdown);
    assert!(!caps_plaintext_only.completion_doc_markdown);
    assert!(!caps_plaintext_only.signature_doc_markdown);

    let caps_explicit_false = ClientCaps::from_init_params(&json!({
        "capabilities": {
            "window": { "workDoneProgress": false },
            "workspace": { "inlayHint": { "refreshSupport": true } },
            "textDocument": {
                "hover": { "contentFormat": ["markdown", "plaintext"] },
                "signatureHelp": { "signatureInformation": { "documentationFormat": ["markdown"], "parameterInformation": { "labelOffsetSupport": true } } },
                "completion": { "completionItem": { "resolveSupport": { "properties": ["additionalTextEdits"] } } },
                "inlayHint": { "resolveSupport": { "properties": ["label.location"] } }
            }
        }
    }));
    assert!(!caps_explicit_false.work_done_progress);
    assert!(caps_explicit_false.hover_markdown);
    assert!(caps_explicit_false.signature_label_offsets);
    assert!(caps_explicit_false.completion_resolve_additional_edits);
    assert!(caps_explicit_false.inlay_hint_resolve_location);
    assert!(caps_explicit_false.inlay_hint_refresh_support);

    // 2. Live `workspace/didChangeConfiguration` updates outline, inlay hints, limits, and diagnostics.
    let mut state = make_test_server_state(
        &dir,
        &rsym_index::default_world_path(&dir),
        &dir.join("shards"),
        None,
        caps_default,
    );
    assert!(state.outline_active_only);
    assert!(state.inlay_hints_enabled);
    assert_eq!(state.max_references, 200);

    let act1 = handle_notification(
        &mut state,
        Notification::new(
            "workspace/didChangeConfiguration".to_owned(),
            json!({
                "settings": {
                    "rsym": {
                        "outline": { "mode": "all" },
                        "inlayHints": { "enabled": true, "parameterNames": false },
                        "maxReferences": 500,
                        "maxIncomingCalls": 250,
                        "diagnostics": "clippy"
                    }
                }
            }),
        ),
    );
    assert!(!state.outline_active_only);
    assert!(!state.inlay_parameter_names);
    assert!(act1.refresh_inlay_hints);
    assert_eq!(state.max_references, 500);
    assert_eq!(state.max_incoming_calls, 250);
    assert!(state.diag_runner.is_enabled());
    assert_eq!(state.diag_runner.check_cmd(), "clippy");
    assert!(act1.diagnostics);

    // Turning diagnostics off clears cached cargo diagnostics and requests republish.
    state
        .cargo_diags
        .insert("file:///demo.rs".to_owned(), Vec::new());
    let act2 = handle_notification(
        &mut state,
        Notification::new(
            "workspace/didChangeConfiguration".to_owned(),
            json!({ "settings": { "diagnostics": false, "outlineMode": "active" } }),
        ),
    );
    assert!(state.outline_active_only);
    assert!(!state.diag_runner.is_enabled());
    assert!(
        act2.republish_diag_uris
            .contains(&"file:///demo.rs".to_owned())
    );

    // Hard CLI `--no-diagnostics` override cannot be re-enabled via live configuration update!
    state.diagnostics_forced_off = true;
    let act3 = handle_notification(
        &mut state,
        Notification::new(
            "workspace/didChangeConfiguration".to_owned(),
            json!({ "settings": { "diagnostics": true } }),
        ),
    );
    assert!(!state.diag_runner.is_enabled());
    assert!(!act3.diagnostics);

    // Client rejecting `window/workDoneProgress/create` disables progress cleanly.
    let prog_id = RequestId::from("rsym-prog-1".to_owned());
    state
        .pending_server_reqs
        .insert(prog_id.clone(), ServerRequestKind::WorkDoneProgressCreate);
    assert!(state.work_done_progress_active);
    handle_server_request_response(
        &mut state,
        Response::new_err(prog_id, -32601, "Method not found".to_owned()),
    );
    assert!(!state.work_done_progress_active);
    assert!(state.pending_server_reqs.is_empty());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn inlay_hint_resolve_scoped_per_uri_survives_unrelated_file_edit() {
    let dir = std::env::temp_dir().join(format!("rsym-lsp-inlay-scope-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let ws = dir.join("ws");
    let shards = dir.join("shards");
    let world_path = rsym_index::default_world_path(&ws);
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"inlay_scope\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    let lib_rs = ws.join("src/lib.rs");
    let a_rs = ws.join("src/a.rs");
    let b_rs = ws.join("src/b.rs");
    fs::write(&lib_rs, "pub mod a;\npub mod b;\npub struct Point { pub x: i32 }\nimpl Point { pub fn new() -> Self { Self { x: 1 } } }\n").unwrap();
    let a_src =
        "use crate::Point;\npub fn run_a() {\n    let p = Point::new();\n    let _ = p.x;\n}\n";
    let b_src = "pub fn run_b() -> u32 { 1 }\n";
    fs::write(&a_rs, a_src).unwrap();
    fs::write(&b_rs, b_src).unwrap();

    rsym_index::index_workspace(&rsym_index::IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: shards.clone(),
        include_std: false,
        allow_proc_macros: false,
        cargo_cfg: CargoConfig::default(),
        threads: 2,
    })
    .unwrap();

    let engine = Arc::new(NavEngine::open(&world_path).unwrap());

    // 1. Without `inlay_hint_resolve_location`, `data` is omitted.
    let mut state_no_loc = make_test_server_state(
        &ws,
        &world_path,
        &shards,
        Some(Arc::clone(&engine)),
        ClientCaps::default(),
    );
    let a_uri = path_to_uri(&a_rs).unwrap();
    let b_uri = path_to_uri(&b_rs).unwrap();
    let snap_no_loc = build_query_snapshot(&mut state_no_loc);
    let cancel = AtomicBool::new(false);
    let mut cache0 = EphemeralLineCache::new();
    let hints_no_loc = dispatch_request(
        &snap_no_loc,
        "textDocument/inlayHint",
        json!({
            "textDocument": { "uri": a_uri },
            "range": { "start": { "line": 0, "character": 0 }, "end": { "line": 5, "character": 0 } }
        }),
        &mut cache0,
        &cancel,
    )
    .expect("inlayHint without resolve loc");
    assert!(
        hints_no_loc
            .as_array()
            .unwrap()
            .iter()
            .all(|h| h.get("data").is_none()),
        "must not attach resolve data when client did not negotiate label.location: {hints_no_loc}"
    );

    // 2. With `inlay_hint_resolve_location == true`, editing UNRELATED file B bumps global
    //    `overlay_gen` but MUST NOT invalidate resolving hints emitted for file A!
    let caps = ClientCaps {
        inlay_hint_resolve_location: true,
        ..Default::default()
    };
    let mut state = make_test_server_state(&ws, &world_path, &shards, Some(engine), caps);
    handle_notification(
        &mut state,
        Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({ "textDocument": { "uri": a_uri, "version": 1, "text": a_src } }),
        ),
    );
    handle_notification(
        &mut state,
        Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({ "textDocument": { "uri": b_uri, "version": 1, "text": b_src } }),
        ),
    );
    let snap1 = build_query_snapshot(&mut state);
    let mut cache1 = EphemeralLineCache::with_open_texts(Arc::clone(&snap1.open_texts));
    let hints_a = dispatch_request(
        &snap1,
        "textDocument/inlayHint",
        json!({
            "textDocument": { "uri": a_uri },
            "range": { "start": { "line": 0, "character": 0 }, "end": { "line": 5, "character": 0 } }
        }),
        &mut cache1,
        &cancel,
    )
    .expect("inlayHint a.rs");
    let point_hint = hints_a
        .as_array()
        .unwrap()
        .iter()
        .find(|h| h["label"] == ": Point")
        .expect("type hint `: Point`")
        .clone();

    // Edit unrelated `src/b.rs`!
    handle_notification(
        &mut state,
        Notification::new(
            "textDocument/didChange".to_owned(),
            json!({
                "textDocument": { "uri": b_uri, "version": 2 },
                "contentChanges": [{ "text": "pub fn run_b() -> u32 { 42 }\n" }]
            }),
        ),
    );
    let snap2 = build_query_snapshot(&mut state);
    assert_ne!(snap1.overlay_gen, snap2.overlay_gen);
    let mut cache2 = EphemeralLineCache::with_open_texts(Arc::clone(&snap2.open_texts));
    let resolved_after_b = dispatch_request(
        &snap2,
        "inlayHint/resolve",
        point_hint.clone(),
        &mut cache2,
        &cancel,
    )
    .expect("inlayHint/resolve after unrelated edit");
    assert!(
        resolved_after_b["label"]
            .as_array()
            .is_some_and(|parts| parts
                .iter()
                .any(|p| p["value"] == "Point" && p["location"].is_object())),
        "editing unrelated file B must NOT invalidate resolving hints in file A: {resolved_after_b}"
    );

    // Editing `src/a.rs` itself MUST invalidate the old hint from `src/a.rs`!
    handle_notification(
        &mut state,
        Notification::new(
            "textDocument/didChange".to_owned(),
            json!({
                "textDocument": { "uri": a_uri, "version": 2 },
                "contentChanges": [{ "text": "pub fn run_a() {}\n" }]
            }),
        ),
    );
    let snap3 = build_query_snapshot(&mut state);
    let mut cache3 = EphemeralLineCache::with_open_texts(Arc::clone(&snap3.open_texts));
    let resolved_after_a = dispatch_request(
        &snap3,
        "inlayHint/resolve",
        point_hint,
        &mut cache3,
        &cancel,
    )
    .expect("inlayHint/resolve after editing file A");
    assert!(
        resolved_after_a["label"].is_string(),
        "editing file A itself must reject stale hint resolve: {resolved_after_a}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn save_and_watcher_coalescing_preserves_create_delete_manifest_and_reuses_identical_world() {
    let dir = std::env::temp_dir().join(format!("rsym-lsp-save-coalesce-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let ws = dir.join("ws");
    let shards = dir.join("shards");
    let world_path = rsym_index::default_world_path(&ws);
    fs::create_dir_all(ws.join("src")).unwrap();
    let manifest = ws.join("Cargo.toml");
    let lib_rs = ws.join("src/lib.rs");
    fs::write(
        &manifest,
        "[package]\nname = \"coal_ws\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    fs::write(&lib_rs, "pub fn one() -> u32 { 1 }\n").unwrap();

    rsym_index::index_workspace(&rsym_index::IndexOptions {
        manifest_path: manifest.clone(),
        world_path: world_path.clone(),
        shards_dir: shards.clone(),
        include_std: false,
        allow_proc_macros: false,
        cargo_cfg: CargoConfig::default(),
        threads: 2,
    })
    .unwrap();

    let engine = Arc::new(NavEngine::open(&world_path).unwrap());
    let mut state = make_test_server_state(
        &ws,
        &world_path,
        &shards,
        Some(Arc::clone(&engine)),
        ClientCaps::default(),
    );
    refresh_freshness_from_stamp(&mut state);
    let lib_uri = path_to_uri(&lib_rs).unwrap();
    let manifest_uri = path_to_uri(&manifest).unwrap();

    // 1. Modify `src/lib.rs` on disk, send `didSave` -> triggers reindex + diagnostics.
    std::thread::sleep(Duration::from_millis(20));
    fs::write(&lib_rs, "pub fn one() -> u32 { 2 }\n").unwrap();
    let act_save = handle_notification(
        &mut state,
        Notification::new(
            "textDocument/didSave".to_owned(),
            json!({ "textDocument": { "uri": lib_uri } }),
        ),
    );
    assert!(act_save.reindex && act_save.diagnostics);

    // 2. Duplicate watcher echo (`type: 2`, Changed) for the exact same `(path, mtime, len)` -> COALESCED!
    let act_echo = handle_notification(
        &mut state,
        Notification::new(
            "workspace/didChangeWatchedFiles".to_owned(),
            json!({ "changes": [{ "uri": lib_uri, "type": 2 }] }),
        ),
    );
    assert!(
        !act_echo.reindex && !act_echo.diagnostics,
        "watcher echo with identical signature must coalesce after didSave"
    );

    // 3. Create (`type: 1`), Delete (`type: 3`), and Manifest (`Cargo.toml`) are STRICTLY preserved!
    let act_create = handle_notification(
        &mut state,
        Notification::new(
            "workspace/didChangeWatchedFiles".to_owned(),
            json!({ "changes": [{ "uri": lib_uri, "type": 1 }] }),
        ),
    );
    assert!(act_create.reindex);
    let act_delete = handle_notification(
        &mut state,
        Notification::new(
            "workspace/didChangeWatchedFiles".to_owned(),
            json!({ "changes": [{ "uri": lib_uri, "type": 3 }] }),
        ),
    );
    assert!(act_delete.reindex);
    let act_manifest = handle_notification(
        &mut state,
        Notification::new(
            "workspace/didChangeWatchedFiles".to_owned(),
            json!({ "changes": [{ "uri": manifest_uri, "type": 2 }] }),
        ),
    );
    assert!(act_manifest.reindex);

    // 4. `handle_index_done` with an identical world checksum skips unconditional engine swap
    //    and preserves `world_gen` and dirty document overlays!
    let (srv_conn, _cli_conn) = Connection::memory();
    let dirty_key = canonical_key(&lib_rs);
    let dirty_text: Arc<str> = Arc::from("pub fn unsaved_edit() {}\n");
    let parsed_of = engine.parse_overlay_file(&lib_rs, Arc::clone(&dirty_text));
    state.docs.insert(
        dirty_key,
        OpenDocument {
            uri: lib_uri.clone(),
            path: lib_rs.clone(),
            text: dirty_text,
            is_dirty: true,
            parsed: parsed_of,
            line_index: None,
        },
    );
    let gen_before = state.world_gen;
    let same_eng = Arc::new(NavEngine::open(&world_path).unwrap());
    let outcome = handle_index_done(
        &srv_conn,
        &mut state,
        Ok(IndexSuccess {
            engine: same_eng,
            world_sig: world_file_sig(&world_path),
            completeness: IndexCompleteness::Full,
            degraded_world_path: None,
            degraded_reason: None,
            error_category: None,
            ws_manifest_snapshot: Vec::new(),
            verified_file_sigs: None,
            host_cfg_raw: None,
            ws_crate_features: Vec::new(),
            summary_msg: "Up to date".to_owned(),
        }),
    );
    assert!(
        outcome.retired_engine.is_none(),
        "no-op refresh must not replace active engine"
    );
    assert_eq!(
        state.world_gen, gen_before,
        "no-op refresh must NOT bump world_gen"
    );
    assert!(
        state
            .docs
            .get(&canonical_key(&lib_rs))
            .unwrap()
            .parsed
            .is_some(),
        "no-op refresh must NOT wipe cached dirty overlay"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cancel_stale_for_uri_evicts_queued_jobs_preventing_queue_saturation() {
    let sched = QueryScheduler::new();
    let mk_hover = |id: i32, uri: &str| {
        let cancel = Arc::new(AtomicBool::new(false));
        let snap = QuerySnapshot {
            root_id: 0,
            ws_root: Arc::new(PathBuf::new()),
            world_path: Arc::new(PathBuf::new()),
            world_file_sig: None,
            cargo_cfg: Arc::new(CargoConfig::default()),
            effective_cargo_cfg: Arc::new(EffectiveCargoConfig::default()),
            engine: None,
            extra_workspace_engines: Vec::new(),
            dormant_worlds: Vec::new(),
            other_roots_dirty_files: Arc::new(FxHashSet::default()),
            world_gen: 1,
            overlay_gen: 1,
            inlay_hints_enabled: true,
            inlay_parameter_names: false,
            outline_active_only: true,
            max_references: DEFAULT_MAX_REFERENCES,
            max_incoming_calls: DEFAULT_MAX_INCOMING_CALLS,
            client_caps: ClientCaps::default(),
            active_cfg: Arc::new(CfgOptions::host_fallback()),
            dirty_overlay: Arc::new(DirtyOverlay::new()),
            pending_dirty_docs: Arc::new(Vec::new()),
            open_texts: Arc::new(FxHashMap::default()),
            doc_versions: Arc::new(FxHashMap::default()),
            client_versions: Arc::new(FxHashMap::default()),
            compiler_quick_fixes: Arc::new(FxHashMap::default()),
            compiler_quick_fix_bindings: Arc::new(FxHashMap::default()),
            inactive_cfg_files: Arc::new(FxHashMap::default()),
            stale_disk_files: Arc::new(FxHashSet::default()),
            stale_crate_dirs: Arc::new(Vec::new()),
        };
        QueryJob {
            req: Request::new(
                RequestId::from(id),
                "textDocument/hover".to_owned(),
                Value::Null,
            ),
            snapshot: snap,
            cancel,
            priority: QueryPriority::High,
            doc_uri: Some(uri.to_owned()),
        }
    };

    // Fill queue to exact 128-job cap; 129th must fail with "queue full".
    for i in 0..MAX_QUEUED_JOBS as i32 {
        sched.try_push(mk_hover(i, "file:///burst.rs")).unwrap();
    }
    assert!(sched.try_push(mk_hover(999, "file:///burst.rs")).is_err());

    // Edit `file:///burst.rs` -> immediately evicts ALL 128 queued hover jobs and frees capacity!
    let evicted = sched.cancel_stale_for_uri("file:///burst.rs");
    assert_eq!(evicted.len(), MAX_QUEUED_JOBS);
    assert!(!sched.high_pending.load(Ordering::Acquire));

    // Pushing another full batch succeeds immediately without saturation!
    for i in 1000..(1000 + MAX_QUEUED_JOBS as i32) {
        sched.try_push(mk_hover(i, "file:///burst.rs")).unwrap();
    }
    // Single explicit `$/cancelRequest` eviction removes exact job once.
    assert!(sched.cancel_queued_by_id(&RequestId::from(1005)));
    assert!(!sched.cancel_queued_by_id(&RequestId::from(1005)));
}

#[test]
fn lightweight_snapshot_defers_overlay_parse_to_worker_cache_and_skips_when_canceled() {
    let dir = std::env::temp_dir().join(format!("rsym-lsp-worker-ov-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let ws = dir.join("ws");
    let shards = dir.join("shards");
    let world_path = rsym_index::default_world_path(&ws);
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"w_ov\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    let lib_rs = ws.join("src/lib.rs");
    let a_rs = ws.join("src/a.rs");
    let b_rs = ws.join("src/b.rs");
    fs::write(&lib_rs, "pub mod a;\npub mod b;\n").unwrap();
    fs::write(&a_rs, "pub fn a0() {}\n").unwrap();
    fs::write(&b_rs, "pub fn b0() {}\n").unwrap();

    rsym_index::index_workspace(&rsym_index::IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: shards.clone(),
        include_std: false,
        allow_proc_macros: false,
        cargo_cfg: CargoConfig::default(),
        threads: 2,
    })
    .unwrap();

    let engine = Arc::new(NavEngine::open(&world_path).unwrap());
    let mut state = make_test_server_state(
        &ws,
        &world_path,
        &shards,
        Some(engine),
        ClientCaps::default(),
    );
    let a_uri = path_to_uri(&a_rs).unwrap();
    let b_uri = path_to_uri(&b_rs).unwrap();
    handle_notification(
        &mut state,
        Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({ "textDocument": { "uri": a_uri, "version": 1, "text": "pub fn a1() {}\n" } }),
        ),
    );
    handle_notification(
        &mut state,
        Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({ "textDocument": { "uri": b_uri, "version": 1, "text": "pub fn b1() {}\n" } }),
        ),
    );

    // Main loop snapshot does ZERO overlay parsing!
    let mut snap1 = build_lightweight_query_snapshot(&mut state);
    assert!(snap1.dirty_overlay.is_empty());
    assert_eq!(snap1.pending_dirty_docs.len(), 2);
    assert!(state.docs.values().all(|d| d.parsed.is_none()));

    // Canceled worker job skips parsing entirely!
    let mut wcache = WorkerOverlayCache::default();
    let canceled = AtomicBool::new(true);
    wcache.materialize(&mut snap1, &canceled);
    assert!(snap1.dirty_overlay.is_empty());

    // Uncanceled worker job parses and caches both dirty overlays!
    let active = AtomicBool::new(false);
    wcache.materialize(&mut snap1, &active);
    let b1 = Arc::clone(snap1.dirty_overlay.find_by_path(&b_rs).unwrap());
    assert_eq!(
        snap1.dirty_overlay.find_by_path(&a_rs).unwrap().defs[0].name,
        "a1"
    );

    // Edit only `a.rs` -> worker cache reuses exact `Arc<OverlayFile>` for unchanged `b.rs`!
    handle_notification(
        &mut state,
        Notification::new(
            "textDocument/didChange".to_owned(),
            json!({
                "textDocument": { "uri": a_uri, "version": 2 },
                "contentChanges": [{ "text": "pub fn a2() {}\n" }]
            }),
        ),
    );
    let mut snap2 = build_lightweight_query_snapshot(&mut state);
    wcache.materialize(&mut snap2, &active);
    let b2 = snap2.dirty_overlay.find_by_path(&b_rs).unwrap();
    assert!(Arc::ptr_eq(&b1, b2));
    assert_eq!(
        snap2.dirty_overlay.find_by_path(&a_rs).unwrap().defs[0].name,
        "a2"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn open_engine_for_published_report_rejects_mismatched_gen_metadata() {
    let dir = std::env::temp_dir().join(format!("rsym-lsp-pub-gen-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let ws = dir.join("ws");
    let shards = dir.join("shards");
    let world_path = rsym_index::default_world_path(&ws);
    fs::create_dir_all(ws.join("src")).unwrap();
    let manifest = ws.join("Cargo.toml");
    let lib_rs = ws.join("src/lib.rs");
    fs::write(
        &manifest,
        "[package]\nname = \"pub_gen\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    fs::write(&lib_rs, "pub fn v1() {}\n").unwrap();

    let opts = rsym_index::IndexOptions {
        manifest_path: manifest.clone(),
        world_path: world_path.clone(),
        shards_dir: shards,
        include_std: false,
        allow_proc_macros: false,
        cargo_cfg: CargoConfig::default(),
        threads: 2,
    };
    let rep_a = rsym_index::index_workspace(&opts).unwrap();
    let sig_a = world_file_sig(&world_path).unwrap();

    // Concurrent writer publishes generation B with a different file & signature.
    std::thread::sleep(Duration::from_millis(20));
    fs::write(&lib_rs, "pub fn v1() {}\npub fn v2() -> u32 { 2 }\n").unwrap();
    let _rep_b = rsym_index::index_workspace(&opts).unwrap();
    let sig_b = world_file_sig(&world_path).unwrap();
    assert_ne!(sig_a, sig_b);

    // Calling `open_engine_for_published_report` with stale Generation A's `expected_sig` and
    // Generation A's `verified_file_sigs` must NEVER attach Gen A's sigs to Gen B!
    let stale_sigs = vec![(canonical_key(&lib_rs), (1, 1, 1))];
    let plan_a = rsym_index::VerifiedWorldPlan {
        host_cfg_raw: rep_a.host_cfg_raw,
        ws_crate_features: rep_a.ws_crate_features,
        ws_manifest_snapshot: rep_a.ws_manifest_snapshot.clone(),
    };
    let opened = open_engine_for_published_report(
        &opts,
        Some(sig_a),
        Some(plan_a),
        rep_a.ws_manifest_snapshot,
        Some(stale_sigs),
    )
    .expect("fallback opens verified generation B");
    assert_eq!(
        opened.world_sig, sig_b,
        "must report generation B's actual sig"
    );
    assert!(
        opened.verified_file_sigs.is_none(),
        "must discard generation A's verified_file_sigs when opening generation B"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn effective_diagnostics_suppresses_stale_cargo_on_dirty_doc_and_logs_truncation() {
    let dir = std::env::temp_dir().join(format!("rsym-lsp-stale-diag-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let file = dir.join("lib.rs");
    fs::write(&file, "pub fn a() {}\n").unwrap();
    let uri = path_to_uri(&file).unwrap();
    let key = canonical_key(&file);

    let mut state = make_test_server_state(
        &dir,
        &rsym_index::default_world_path(&dir),
        &dir.join("shards"),
        None,
        ClientCaps::default(),
    );
    state.cargo_diags.insert(
        uri.clone(),
        vec![Diagnostic {
            range: Range::default(),
            severity: 1,
            code: Some("E0308".to_owned()),
            source: "rustc",
            message: "stale error".to_owned(),
            related_information: Vec::new(),
            data: None,
        }],
    );
    // Clean doc shows Cargo diagnostic.
    handle_notification(
        &mut state,
        Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({ "textDocument": { "uri": uri, "version": 1, "text": "pub fn a() {}\n" } }),
        ),
    );
    assert_eq!(effective_diagnostics_for_uri(&state, &uri).len(), 1);

    // Editing doc bumps `doc_versions[key]` past `cargo_diag_doc_versions[key]` -> suppresses stale Cargo diag!
    handle_notification(
        &mut state,
        Notification::new(
            "textDocument/didChange".to_owned(),
            json!({
                "textDocument": { "uri": uri, "version": 2 },
                "contentChanges": [{ "text": "pub fn a() -> u32 { 1 }\n" }]
            }),
        ),
    );
    assert!(
        effective_diagnostics_for_uri(&state, &uri).is_empty(),
        "stale Cargo diagnostics must be suppressed once open document changes"
    );
    assert!(state.doc_versions.contains_key(&key));

    // Completeness/truncation notice formatting.
    assert!(
        format_bg_completeness_notice(
            "textDocument/references",
            "maxReferences",
            200,
            10,
            false,
            &[]
        )
        .is_none()
    );
    let notice = format_bg_completeness_notice(
        "textDocument/references",
        "maxReferences",
        200,
        200,
        true,
        &["oversized_body".to_owned()],
    )
    .expect("truncation notice");
    assert!(notice.contains("maxReferences") && notice.contains("oversized_body"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn scan_impl_header_spans_handles_comments_raw_strings_and_generics() {
    let src = concat!(
        "const S: &str = r#\"impl Fake { fn a() -> Self {} }\"#;\n",
        "/* outer /* impl Commented { fn b() -> Self {} } */ */\n",
        "pub struct Foo<const N: usize>;\n",
        "pub fn plain(_x: Foo<1>) {}\n",
        "impl<const N: usize> Foo<{ N + 1 }> where [(); 1 > 0]: {\n",
        "    pub fn make() -> Self { loop {} }\n",
        "}\n",
    );
    let headers = scan_impl_header_spans(src);
    assert_eq!(
        headers.len(),
        1,
        "must find only the real impl header: {headers:?}"
    );
    let (s, e) = headers[0];
    let header_slice = &src[s as usize..e as usize];
    assert!(header_slice.starts_with("impl<const N: usize> Foo<{ N + 1 }>"));
    let plain_foo_off = src.find("Foo<1>").unwrap() as u32;
    assert!(
        !(plain_foo_off >= s && plain_foo_off < e),
        "non-impl-header Foo hit must not match impl header span"
    );

    // Regression: const-generic `{ 1 < 2 }` BEFORE `for Foo` must NOT corrupt angle depth!
    let const_cmp_src = concat!(
        "pub struct Bar<const B: bool>;\n",
        "pub struct Foo;\n",
        "impl From<Bar<{ 1 < 2 }>> for Foo {\n",
        "    fn from(_: Bar<{ 1 < 2 }>) -> Self { Self }\n",
        "}\n",
    );
    let cmp_headers = scan_impl_header_spans(const_cmp_src);
    assert_eq!(cmp_headers.len(), 1, "headers={cmp_headers:?}");
    let foo_off = const_cmp_src.find("for Foo").unwrap() as u32 + 4;
    let cache = FileImplHeaderCache::from_source(const_cmp_src);
    assert_eq!(
        cache.enclosing_header_idx(foo_off),
        Some(0),
        "for Foo after const-generic `{{ 1 < 2 }}` must be inside impl header"
    );

    // Regression: nested header intervals `[(0, 100), (10, 20)]` must NOT break early at `(10, 20)`!
    let nested_cache = FileImplHeaderCache::from_headers(vec![(0, 100), (10, 20)]);
    assert_eq!(
        nested_cache.enclosing_header_idx(50),
        Some(0),
        "offset 50 inside outer (0, 100) must not be skipped due to shorter inner (10, 20)"
    );
}

#[test]
fn watcher_fast_index_then_didsave_coalesces_and_failure_clears_observed() {
    let dir = std::env::temp_dir().join(format!(
        "rsym-lsp-watcher-fast-coalesce-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    let ws = dir.join("ws");
    let shards = dir.join("shards");
    let world_path = rsym_index::default_world_path(&ws);
    fs::create_dir_all(ws.join("src")).unwrap();
    let lib_rs = ws.join("src/lib.rs");
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"wf_ws\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    fs::write(&lib_rs, "pub fn alpha() -> u32 { 1 }\n").unwrap();

    let opts = rsym_index::IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: shards.clone(),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        cargo_cfg: CargoConfig::default(),
    };
    rsym_index::index_workspace(&opts).unwrap();

    let engine = Arc::new(NavEngine::open(&world_path).unwrap());
    let mut state = make_test_server_state(
        &ws,
        &world_path,
        &shards,
        Some(engine),
        ClientCaps::default(),
    );
    refresh_freshness_from_stamp(&mut state);
    let lib_uri = path_to_uri(&lib_rs).unwrap();
    let lib_key = canonical_key_tolerant(&lib_rs);

    // 1. Modify file on disk -> watcher fires FIRST.
    std::thread::sleep(Duration::from_millis(20));
    let updated_src = "pub fn alpha() -> u32 { 2 }\n";
    fs::write(&lib_rs, updated_src).unwrap();
    let new_sig = stat_file_sig(&lib_key).unwrap();
    assert!(record_watched_file_changes(
        &mut state,
        &[crate::proto::FileEvent {
            uri: lib_uri.clone(),
            r#type: 2,
        }],
    ));

    // 2. Fast incremental watcher refresh completes BEFORE trailing `didSave` arrives!
    rsym_index::index_workspace(&opts).unwrap();
    let new_eng = Arc::new(NavEngine::open(&world_path).unwrap());
    let (srv_conn, _cli_conn) = Connection::memory();
    handle_index_done(
        &srv_conn,
        &mut state,
        Ok(IndexSuccess {
            engine: new_eng,
            world_sig: world_file_sig(&world_path),
            completeness: rsym_index::IndexCompleteness::Full,
            degraded_world_path: None,
            degraded_reason: None,
            error_category: None,
            ws_manifest_snapshot: Vec::new(),
            verified_file_sigs: Some(vec![(lib_key.clone(), new_sig)]),
            host_cfg_raw: None,
            ws_crate_features: Vec::new(),
            summary_msg: "Refreshed".to_owned(),
        }),
    );

    // 3. Trailing `didSave` for the exact same signature MUST coalesce even though
    //    `observed_disk_changes` was pruned by `handle_index_done`!
    let save_action = handle_notification(
        &mut state,
        Notification::new(
            "textDocument/didSave".to_owned(),
            json!({ "textDocument": { "uri": lib_uri } }),
        ),
    );
    assert!(
        !save_action.reindex && !save_action.diagnostics,
        "trailing didSave after completed watcher refresh must coalesce"
    );

    // 4. Failed index clears `observed_disk_changes` so a retry/subsequent watcher is never suppressed.
    std::thread::sleep(Duration::from_millis(20));
    fs::write(&lib_rs, "pub fn alpha() -> u32 { 3 }\n").unwrap();
    assert!(record_watched_file_changes(
        &mut state,
        &[crate::proto::FileEvent {
            uri: lib_uri.clone(),
            r#type: 2,
        }],
    ));
    handle_index_done(
        &srv_conn,
        &mut state,
        Err(IndexFailure {
            category: rsym_index::IndexErrorCategory::Unknown,
            summary: "transient failure".to_owned(),
        }),
    );
    assert!(
        record_watched_file_changes(
            &mut state,
            &[crate::proto::FileEvent {
                uri: lib_uri,
                r#type: 2,
            }],
        ),
        "watcher event after failed index must not be suppressed"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn capture_cargo_diag_doc_versions_excludes_unsaved_dirty_files() {
    let dir = std::env::temp_dir().join(format!("rsym-lsp-cargo-dirty-ver-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let ws = dir.join("ws");
    let shards = dir.join("shards");
    let world_path = rsym_index::default_world_path(&ws);
    fs::create_dir_all(ws.join("src")).unwrap();
    let lib_rs = ws.join("src/lib.rs");
    let other_rs = ws.join("src/other.rs");
    fs::write(&lib_rs, "pub fn a() {}\n").unwrap();
    fs::write(&other_rs, "pub fn b() {}\n").unwrap();

    let mut state = make_test_server_state(&ws, &world_path, &shards, None, ClientCaps::default());
    let lib_uri = path_to_uri(&lib_rs).unwrap();
    let other_uri = path_to_uri(&other_rs).unwrap();
    let lib_key = canonical_key(&lib_rs);
    let other_key = canonical_key(&other_rs);

    // Open both files, edit `lib.rs` WITHOUT saving, edit + write `other.rs` to disk (saved).
    handle_notification(
        &mut state,
        Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({ "textDocument": { "uri": lib_uri, "version": 1, "text": "pub fn a() {}\n" } }),
        ),
    );
    handle_notification(
        &mut state,
        Notification::new(
            "textDocument/didChange".to_owned(),
            json!({
                "textDocument": { "uri": lib_uri, "version": 2 },
                "contentChanges": [{ "text": "pub fn a() -> u32 { 1 }\n" }]
            }),
        ),
    );
    handle_notification(
        &mut state,
        Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({ "textDocument": { "uri": other_uri, "version": 1, "text": "pub fn b() {}\n" } }),
        ),
    );
    let other_v2 = "pub fn b() -> u32 { 2 }\n";
    fs::write(&other_rs, other_v2).unwrap();
    handle_notification(
        &mut state,
        Notification::new(
            "textDocument/didChange".to_owned(),
            json!({
                "textDocument": { "uri": other_uri, "version": 2 },
                "contentChanges": [{ "text": other_v2 }]
            }),
        ),
    );

    let captured = capture_cargo_diag_doc_versions(&state);
    assert!(
        !captured.contains_key(&lib_key),
        "unsaved dirty lib.rs must NOT be captured as analyzed by Cargo"
    );
    assert_eq!(
        captured.get(&other_key),
        state.doc_versions.get(&other_key),
        "saved other.rs matching disk MUST be captured"
    );

    // Simulate Cargo returning disk-v1 error for `lib.rs` + disk-v2 error for `other.rs`.
    let fake_diag = crate::proto::Diagnostic {
        range: Range {
            start: Position {
                line: 0,
                character: 0,
            },
            end: Position {
                line: 0,
                character: 3,
            },
        },
        severity: 1,
        code: None,
        source: "rustc",
        message: "disk err".to_owned(),
        related_information: Vec::new(),
        data: None,
    };
    state
        .cargo_diags
        .insert(lib_uri.clone(), vec![fake_diag.clone()]);
    state.cargo_diags.insert(other_uri.clone(), vec![fake_diag]);
    state.cargo_diag_doc_versions = captured;

    assert!(
        effective_diagnostics_for_uri(&state, &lib_uri).is_empty(),
        "stale disk Cargo diagnostics must be suppressed on unsaved dirty lib.rs"
    );
    assert_eq!(
        effective_diagnostics_for_uri(&state, &other_uri).len(),
        1,
        "fresh Cargo diagnostics must remain visible on saved other.rs"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn worker_overlay_cache_ignores_out_of_order_regression_and_clears_on_clean() {
    let dir =
        std::env::temp_dir().join(format!("rsym-lsp-worker-cache-mono-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let ws = dir.join("ws");
    let shards = dir.join("shards");
    let world_path = rsym_index::default_world_path(&ws);
    fs::create_dir_all(ws.join("src")).unwrap();
    let lib_rs = ws.join("src/lib.rs");
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"wcm_ws\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    fs::write(&lib_rs, "pub fn base() -> u32 { 0 }\n").unwrap();
    rsym_index::index_workspace(&rsym_index::IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: shards.clone(),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        cargo_cfg: CargoConfig::default(),
    })
    .unwrap();

    let engine = Arc::new(NavEngine::open(&world_path).unwrap());
    let mut state = make_test_server_state(
        &ws,
        &world_path,
        &shards,
        Some(engine),
        ClientCaps::default(),
    );
    let lib_uri = path_to_uri(&lib_rs).unwrap();
    handle_notification(
        &mut state,
        Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({ "textDocument": { "uri": lib_uri, "version": 1, "text": "pub fn base() -> u32 { 0 }\n" } }),
        ),
    );
    handle_notification(
        &mut state,
        Notification::new(
            "textDocument/didChange".to_owned(),
            json!({
                "textDocument": { "uri": lib_uri, "version": 2 },
                "contentChanges": [{ "text": "pub fn v1_only() -> u32 { 1 }\n" }]
            }),
        ),
    );
    let mut snap_old = build_lightweight_query_snapshot(&mut state);

    handle_notification(
        &mut state,
        Notification::new(
            "textDocument/didChange".to_owned(),
            json!({
                "textDocument": { "uri": lib_uri, "version": 3 },
                "contentChanges": [{ "text": "pub fn v2_newest() -> u32 { 2 }\n" }]
            }),
        ),
    );
    let mut snap_new = build_lightweight_query_snapshot(&mut state);

    let mut cache = WorkerOverlayCache::default();
    let cancel = AtomicBool::new(false);

    // 1. Newer high-priority request runs FIRST.
    cache.materialize(&mut snap_new, &cancel);
    let root_cache = cache.per_root.get(&0).unwrap();
    assert_eq!(root_cache.files.len(), 1);
    let cached_v2 = Arc::clone(&root_cache.files.values().next().unwrap().2);

    // 2. Older background request runs SECOND: must still materialize its own v1 overlay WITHOUT
    //    clobbering `files` or `last_overlay` for v2!
    cache.materialize(&mut snap_old, &cancel);
    assert!(snap_old.dirty_overlay.find_by_path(&lib_rs).is_some());
    assert!(
        Arc::ptr_eq(
            &cache
                .per_root
                .get(&0)
                .unwrap()
                .files
                .values()
                .next()
                .unwrap()
                .2,
            &cached_v2
        ),
        "older snapshot must not clobber newer cached OverlayFile"
    );

    // 3. Closing the last dirty doc clears `dirty_docs_snapshot` immediately, and the next query
    //    releases `WorkerOverlayCache` `files` & `last_overlay`!
    handle_notification(
        &mut state,
        Notification::new(
            "textDocument/didClose".to_owned(),
            json!({ "textDocument": { "uri": lib_uri } }),
        ),
    );
    assert!(
        state.dirty_docs_snapshot.is_empty(),
        "didClose of last dirty doc must release dirty_docs_snapshot immediately"
    );
    let mut snap_clean = build_lightweight_query_snapshot(&mut state);
    cache.materialize(&mut snap_clean, &cancel);
    let root_cache_after = cache.per_root.get(&0).unwrap();
    assert!(
        root_cache_after.files.is_empty() && root_cache_after.last_overlay.is_none(),
        "WorkerOverlayCache must drop stale dirty overlays once dirty set is empty"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn did_change_configuration_string_outline_and_cargo_features_reset_all_features() {
    let dir = std::env::temp_dir().join(format!("rsym-lsp-cfg-edge-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let ws = dir.join("ws");
    let shards = dir.join("shards");
    let world_path = rsym_index::default_world_path(&ws);
    fs::create_dir_all(ws.join("src")).unwrap();

    let mut state = make_test_server_state(&ws, &world_path, &shards, None, ClientCaps::default());
    // String `"outline": "all"` must work live.
    handle_notification(
        &mut state,
        Notification::new(
            "workspace/didChangeConfiguration".to_owned(),
            json!({ "settings": { "outline": "all" } }),
        ),
    );
    assert!(!state.outline_active_only);

    // Switching cargo.features from `"all"` -> `["feat_a"]` must clear sticky `all_features`!
    handle_notification(
        &mut state,
        Notification::new(
            "workspace/didChangeConfiguration".to_owned(),
            json!({ "settings": { "cargo": { "features": "all" } } }),
        ),
    );
    assert!(state.cargo_cfg.all_features);

    let act = handle_notification(
        &mut state,
        Notification::new(
            "workspace/didChangeConfiguration".to_owned(),
            json!({ "settings": { "cargo": { "features": ["feat_a"] } } }),
        ),
    );
    assert!(act.reindex);
    assert!(
        !state.cargo_cfg.all_features,
        "explicit feature list must clear previous `features: \"all\"`"
    );
    assert_eq!(state.cargo_cfg.features, vec!["feat_a".to_owned()]);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn lsp_wire_e2e_truncation_log_live_config_refresh_and_progress_rejection() {
    let dir = std::env::temp_dir().join(format!("rsym-lsp-wire-e2e-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let ws = dir.join("ws");
    let shards = dir.join("shards");
    let world_path = rsym_index::default_world_path(&ws);
    fs::create_dir_all(ws.join("src")).unwrap();
    let lib_rs = ws.join("src/lib.rs");
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"wire_ws\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    let lib_src = concat!(
        "pub fn ping() -> u32 { 1 }\n",
        "#[cfg(feature = \"never_on\")]\n",
        "pub fn gated_sym() -> u32 { 2 }\n",
        "pub fn c1() -> u32 { ping() + ping() + ping() + ping() }\n",
    );
    fs::write(&lib_rs, lib_src).unwrap();

    rsym_index::index_workspace(&rsym_index::IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: shards.clone(),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        cargo_cfg: CargoConfig::default(),
    })
    .unwrap();

    let (srv_conn, cli_conn) = Connection::memory();
    let cfg = LspConfig {
        manifest_path: Some(ws.join("Cargo.toml")),
        world_path: Some(world_path),
        shards_dir: Some(shards),
        include_std: false,
        threads: 2,
        diagnostics: false,
        diagnostics_forced_off: true,
        syntax_diagnostics: false,
        syntax_diagnostics_forced_off: true,
        allow_proc_macros: false,
        proc_macros_forced_off: true,
        isolate_indexer: false,
        cargo_cfg: CargoConfig::default(),
    };
    let srv_thread = std::thread::spawn(move || run_with_connection(&srv_conn, cfg));

    let root_uri = path_to_uri(&ws).unwrap();
    let lib_uri = path_to_uri(&lib_rs).unwrap();

    // Initialize with `maxReferences: 2`, `workspace.inlayHint.refreshSupport: true`, and
    // `window.workDoneProgress: true` (we will explicitly reject `window/workDoneProgress/create`).
    cli_conn
        .sender
        .send(Message::Request(Request::new(
            RequestId::from(1),
            "initialize".to_owned(),
            json!({
                "rootUri": root_uri,
                "initializationOptions": { "maxReferences": 2 },
                "capabilities": {
                    "window": { "workDoneProgress": true },
                    "workspace": { "inlayHint": { "refreshSupport": true } }
                }
            }),
        )))
        .unwrap();
    let init_resp = cli_conn
        .receiver
        .recv_timeout(Duration::from_secs(5))
        .unwrap();
    assert!(matches!(init_resp, Message::Response(r) if r.error.is_none()));
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();

    // Wait for `window/workDoneProgress/create` and REJECT it to verify suppression of future progress.
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut rejected_prog = false;
    while Instant::now() < deadline {
        match cli_conn.receiver.recv_timeout(Duration::from_millis(200)) {
            Ok(Message::Request(req)) if req.method == "window/workDoneProgress/create" => {
                cli_conn
                    .sender
                    .send(Message::Response(Response::new_err(
                        req.id,
                        ErrorCode::MethodNotFound as i32,
                        "progress unsupported".to_owned(),
                    )))
                    .unwrap();
                rejected_prog = true;
                break;
            }
            Ok(_) => {}
            Err(_) => break,
        }
    }
    assert!(
        rejected_prog,
        "expected initial workDoneProgress/create request"
    );

    // 1. `textDocument/references` with `maxReferences: 2` on `ping` (4 call sites) -> truncated +
    //    must emit `window/logMessage` mentioning `maxReferences`!
    cli_conn
        .sender
        .send(Message::Request(Request::new(
            RequestId::from(2),
            "textDocument/references".to_owned(),
            json!({
                "textDocument": { "uri": lib_uri },
                "position": { "line": 0, "character": 8 },
                "context": { "includeDeclaration": false }
            }),
        )))
        .unwrap();
    let mut saw_refs_resp = false;
    let mut saw_trunc_log = false;
    let deadline2 = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline2 && (!saw_refs_resp || !saw_trunc_log) {
        match cli_conn.receiver.recv_timeout(Duration::from_millis(300)) {
            Ok(Message::Response(r)) if r.id == RequestId::from(2) => {
                let arr = r.result.unwrap();
                assert_eq!(arr.as_array().unwrap().len(), 2);
                saw_refs_resp = true;
            }
            Ok(Message::Notification(n)) if n.method == "window/logMessage" => {
                let msg = n.params["message"].as_str().unwrap_or("");
                if msg.contains("maxReferences") && msg.contains("truncated") {
                    saw_trunc_log = true;
                }
            }
            Ok(_) => {}
            Err(_) => break,
        }
    }
    assert!(saw_refs_resp, "expected references response");
    assert!(
        saw_trunc_log,
        "truncated references MUST emit window/logMessage over the wire"
    );

    // 2. `workspace/didChangeConfiguration` toggling `outline: "all"` and `inlayHints.parameterNames: true`:
    //    must emit `workspace/inlayHint/refresh` and expose `gated_sym` in `documentSymbol`!
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "workspace/didChangeConfiguration".to_owned(),
            json!({
                "settings": {
                    "outline": "all",
                    "inlayHints": { "parameterNames": true }
                }
            }),
        )))
        .unwrap();
    cli_conn
        .sender
        .send(Message::Request(Request::new(
            RequestId::from(3),
            "textDocument/documentSymbol".to_owned(),
            json!({ "textDocument": { "uri": lib_uri } }),
        )))
        .unwrap();

    let mut saw_inlay_refresh = false;
    let mut saw_gated_sym = false;
    let deadline3 = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline3 && (!saw_inlay_refresh || !saw_gated_sym) {
        match cli_conn.receiver.recv_timeout(Duration::from_millis(300)) {
            Ok(Message::Request(req)) if req.method == "workspace/inlayHint/refresh" => {
                cli_conn
                    .sender
                    .send(Message::Response(Response::new_ok(req.id, Value::Null)))
                    .unwrap();
                saw_inlay_refresh = true;
            }
            Ok(Message::Response(r)) if r.id == RequestId::from(3) => {
                let syms = r.result.unwrap();
                saw_gated_sym = syms
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|s| s["name"] == "gated_sym");
            }
            Ok(_) => {}
            Err(_) => break,
        }
    }
    assert!(
        saw_inlay_refresh,
        "didChangeConfiguration toggling inlayHints must send workspace/inlayHint/refresh"
    );
    assert!(
        saw_gated_sym,
        "didChangeConfiguration setting outline='all' must immediately reveal cfg-gated symbols"
    );

    // 3. After progress rejection, a subsequent `didSave` MUST NOT emit `window/workDoneProgress/create`
    //    or `$/progress`!
    std::thread::sleep(Duration::from_millis(20));
    fs::write(&lib_rs, format!("{lib_src}pub fn extra() -> u32 {{ 3 }}\n")).unwrap();
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didSave".to_owned(),
            json!({ "textDocument": { "uri": lib_uri } }),
        )))
        .unwrap();
    cli_conn
        .sender
        .send(Message::Request(Request::new(
            RequestId::from(4),
            "shutdown".to_owned(),
            Value::Null,
        )))
        .unwrap();
    let mut saw_progress_after_reject = false;
    let deadline4 = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline4 {
        match cli_conn.receiver.recv_timeout(Duration::from_millis(300)) {
            Ok(Message::Request(req)) if req.method == "window/workDoneProgress/create" => {
                saw_progress_after_reject = true;
            }
            Ok(Message::Notification(n)) if n.method == "$/progress" => {
                saw_progress_after_reject = true;
            }
            Ok(Message::Response(r)) if r.id == RequestId::from(4) => break,
            Ok(_) => {}
            Err(_) => break,
        }
    }
    assert!(
        !saw_progress_after_reject,
        "rejected workDoneProgress/create must suppress subsequent progress messages"
    );
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "exit".to_owned(),
            Value::Null,
        )))
        .unwrap();
    let _ = srv_thread.join();

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn inlay_hint_resolve_handles_overlay_slot_shift_and_rejects_cross_file_collision() {
    let dir =
        std::env::temp_dir().join(format!("rsym-lsp-inlay-slot-shift-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let ws = dir.join("ws");
    let shards = dir.join("shards");
    let world_path = rsym_index::default_world_path(&ws);
    fs::create_dir_all(ws.join("src")).unwrap();
    let lib_rs = ws.join("src/lib.rs");
    let a_rs = ws.join("src/a.rs");
    let b_rs = ws.join("src/b.rs");
    let c_rs = ws.join("src/c.rs");
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"slot_ws\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    fs::write(&lib_rs, "pub mod a;\npub mod b;\npub mod c;\n").unwrap();
    fs::write(
        &a_rs,
        "pub fn use_widget() { let w = crate::b::make_widget(); let _ = w; }\n",
    )
    .unwrap();
    fs::write(&b_rs, "pub fn make_widget() -> u32 { 1 }\n").unwrap();
    fs::write(&c_rs, "pub fn scratch() {}\n").unwrap();

    rsym_index::index_workspace(&rsym_index::IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: shards.clone(),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        cargo_cfg: CargoConfig::default(),
    })
    .unwrap();

    let engine = Arc::new(NavEngine::open(&world_path).unwrap());
    let caps = ClientCaps::from_init_params(&json!({
        "capabilities": {
            "textDocument": {
                "inlayHint": { "resolveSupport": { "properties": ["label.location"] } }
            }
        }
    }));
    let mut state = make_test_server_state(&ws, &world_path, &shards, Some(engine), caps);
    let a_uri = path_to_uri(&a_rs).unwrap();
    let b_uri = path_to_uri(&b_rs).unwrap();
    let c_uri = path_to_uri(&c_rs).unwrap();

    // Open and dirty `c.rs` FIRST (slot 0), then `b.rs` with overlay `pub fn make_widget(count: u32)`
    // (slot 1), then `a.rs` calling `b::make_widget(7)` so the parameter inlay hint targets an overlay def!
    handle_notification(
        &mut state,
        Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({ "textDocument": { "uri": c_uri, "version": 1, "text": "pub fn make_widget(count: u32) -> u32 { count }\n" } }),
        ),
    );
    handle_notification(
        &mut state,
        Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({ "textDocument": { "uri": b_uri, "version": 1, "text": "pub struct Widget;\npub fn make_widget(count: u32) -> Widget { let _ = count; Widget }\n" } }),
        ),
    );
    handle_notification(
        &mut state,
        Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({ "textDocument": { "uri": a_uri, "version": 1, "text": "pub fn use_widget() {\n    let w = crate::b::make_widget(7);\n    let _ = w;\n}\n" } }),
        ),
    );

    let snap1 = build_query_snapshot(&mut state);
    let cancel = AtomicBool::new(false);
    let hints_resp = handle_request(
        &snap1,
        Request::new(
            RequestId::from(1),
            "textDocument/inlayHint".to_owned(),
            json!({
                "textDocument": { "uri": a_uri },
                "range": {
                    "start": { "line": 0, "character": 0 },
                    "end": { "line": 4, "character": 0 }
                }
            }),
        ),
        &cancel,
    );
    let hints = hints_resp.result.unwrap();
    let param_hint = hints
        .as_array()
        .unwrap()
        .iter()
        .find(|h| h["data"]["targetDefIdx"].is_u64())
        .cloned()
        .unwrap_or_else(|| panic!("expected overlay targetDefIdx inlay hint in {hints}"));

    // Close `c.rs` so `b.rs` shifts dense overlay slots from slot 1 -> slot 0 while unedited!
    handle_notification(
        &mut state,
        Notification::new(
            "textDocument/didClose".to_owned(),
            json!({ "textDocument": { "uri": c_uri } }),
        ),
    );
    let snap2 = build_query_snapshot(&mut state);
    let resolved = handle_request(
        &snap2,
        Request::new(
            RequestId::from(2),
            "inlayHint/resolve".to_owned(),
            param_hint.clone(),
        ),
        &cancel,
    )
    .result
    .unwrap();
    let parts = resolved["label"]
        .as_array()
        .expect("hint must still resolve across unrelated overlay slot shift");
    let link_uri = parts
        .iter()
        .find_map(|p| p.pointer("/location/uri").and_then(Value::as_str))
        .expect("expected resolved location URI");
    assert_eq!(
        canonical_key(&uri_to_path(link_uri).unwrap()),
        canonical_key(&b_rs),
        "resolved inlay hint MUST link to b.rs, never another file"
    );

    // Synthetic cross-file collision: point `targetUri` at `c.rs` while `localDef` points to `b.rs`.
    let mut forged = param_hint;
    forged["data"]["targetUri"] = json!(c_uri);
    forged["data"]["targetDocVersion"] = json!(0);
    forged["data"]
        .as_object_mut()
        .unwrap()
        .remove("targetDefIdx");
    let rejected = handle_request(
        &snap2,
        Request::new(RequestId::from(3), "inlayHint/resolve".to_owned(), forged),
        &cancel,
    )
    .result
    .unwrap();
    assert!(
        rejected["label"].is_string(),
        "cross-file overlay slot collision MUST be refused: {rejected}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn refresh_freshness_from_stamp_ignores_concurrent_generation_b() {
    let dir = std::env::temp_dir().join(format!("rsym-lsp-stamp-gen-guard-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let ws = dir.join("ws");
    let shards = dir.join("shards");
    let world_path = rsym_index::default_world_path(&ws);
    fs::create_dir_all(ws.join("src")).unwrap();
    let lib_rs = ws.join("src/lib.rs");
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"sg_ws\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    fs::write(&lib_rs, "pub fn gen_a() -> u32 { 1 }\n").unwrap();

    let opts = rsym_index::IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: shards.clone(),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        cargo_cfg: CargoConfig::default(),
    };
    rsym_index::index_workspace(&opts).unwrap();
    let eng_a = Arc::new(NavEngine::open(&world_path).unwrap());
    let mut state = make_test_server_state(
        &ws,
        &world_path,
        &shards,
        Some(eng_a),
        ClientCaps::default(),
    );
    refresh_freshness_from_stamp(&mut state);
    let lib_key = canonical_key_tolerant(&lib_rs);
    let sig_a_lib = state.indexed_file_sigs.get(&lib_key).copied().unwrap();

    // Concurrent writer publishes Generation B with updated `lib.rs` on disk while `state` still holds Gen A!
    std::thread::sleep(Duration::from_millis(20));
    fs::write(&lib_rs, "pub fn gen_b() -> u32 { 2 }\npub fn extra() {}\n").unwrap();
    rsym_index::index_workspace(&opts).unwrap();
    assert_ne!(world_file_sig(&world_path), state.world_file_sig);

    // `refresh_freshness_from_stamp` MUST NOT pair Generation B's stamp sigs onto Generation A's engine!
    refresh_freshness_from_stamp(&mut state);
    assert_eq!(
        state.indexed_file_sigs.get(&lib_key).copied(),
        Some(sig_a_lib),
        "Generation B's file signatures must NEVER overwrite Generation A's indexed_file_sigs"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn resolve_lsp_effective_config_preserves_config_state_and_live_toml() {
    let dir = std::env::temp_dir().join(format!("rsym-lsp-cfg-state-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let ws = dir.join("ws");
    fs::create_dir_all(&ws).unwrap();
    let world_path = rsym_index::default_world_path(&ws);
    let rsym_root = rsym_index::rsym_root_dir_for(&world_path);

    let cli_cfg = CargoConfig {
        features: vec!["feat_a".to_owned()],
        no_default_features: true,
        ..CargoConfig::default()
    };
    rsym_index::save_workspace_config_state(
        &ws,
        &rsym_root,
        rsym_index::ConfigIntentSource::ExplicitCli,
        &cli_cfg,
        false,
    )
    .unwrap();

    // 1. Default LSP startup & reindex preserves ExplicitCli features + no-std from config-state.json.
    let (cfg1, std1) =
        resolve_lsp_effective_config(&ws, &world_path, &CargoConfig::default(), false, None);
    assert_eq!(cfg1, cli_cfg.normalized());
    assert!(!std1);

    // 2. Live `.rsym.toml` edit overrides saved config-state.json immediately while preserving include_std.
    fs::write(
        ws.join(".rsym.toml"),
        "[cargo]\nno_default_features = true\nfeatures = [\"feat_b\"]\n",
    )
    .unwrap();
    let (cfg2, std2) =
        resolve_lsp_effective_config(&ws, &world_path, &CargoConfig::default(), false, None);
    assert_eq!(cfg2.features, vec!["feat_b".to_owned()]);
    assert!(cfg2.no_default_features);
    assert!(!std2);

    // 3. Explicit LSP override wins over both `.rsym.toml` and `config-state.json`.
    let lsp_init = CargoConfig {
        all_features: true,
        ..CargoConfig::default()
    };
    let (cfg3, std3) = resolve_lsp_effective_config(&ws, &world_path, &lsp_init, true, Some(false));
    assert!(cfg3.all_features);
    assert!(!std3);

    // 4. Clearing LSP override back to default (`explicit_cargo_override = true`) falls back to
    //    `.rsym.toml` rather than resurrecting old `config-state.json` CLI flags.
    let (cfg4, _) =
        resolve_lsp_effective_config(&ws, &world_path, &CargoConfig::default(), true, None);
    assert_eq!(cfg4.features, vec!["feat_b".to_owned()]);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn stale_compiler_quick_fix_rejected_on_distant_edit_revert_and_save() {
    let dir = std::env::temp_dir().join(format!("rsym-lsp-stale-qf-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let ws = dir.join("ws");
    let shards = dir.join("shards");
    let world_path = rsym_index::default_world_path(&ws);
    fs::create_dir_all(ws.join("src")).unwrap();
    let lib_rs = ws.join("src/lib.rs");
    let orig_src = "pub fn demo() -> u32 {\n    let mut x = 1u32;\n    let _ = x;\n    x\n}\n";
    fs::write(&lib_rs, orig_src).unwrap();

    let mut state = make_test_server_state(&ws, &world_path, &shards, None, ClientCaps::default());
    let lib_uri = path_to_uri(&lib_rs).unwrap();
    let lib_key = canonical_key(&lib_rs);

    // 1. Open clean file at LSP client version 7.
    handle_notification(
        &mut state,
        Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({ "textDocument": { "uri": lib_uri, "version": 7, "text": orig_src } }),
        ),
    );
    let (doc_vers, client_vers) = capture_cargo_diag_doc_state(&state);
    let mut_range = Range {
        start: Position {
            line: 1,
            character: 8,
        },
        end: Position {
            line: 1,
            character: 12,
        },
    };
    let orig_fp = (orig_src.len(), hash64_str(orig_src));
    let mut quick_fixes = FxHashMap::default();
    quick_fixes.insert(
        lib_uri.clone(),
        vec![CompilerQuickFix {
            title: "remove this `mut`".to_owned(),
            diag_range: mut_range,
            content_fingerprint: orig_fp,
            edits: vec![crate::diagnostics::CompilerFixEdit {
                range: mut_range,
                new_text: String::new(),
                expected_original: "mut ".to_owned(),
            }],
        }],
    );
    let mut file_fps = FxHashMap::default();
    file_fps.insert(lib_uri.clone(), orig_fp);
    let (srv_conn, _cli_conn) = Connection::memory();
    handle_cargo_diagnostics_batch(
        &srv_conn,
        &mut state,
        DiagnosticsBatch {
            root_id: 0,
            generation: 1,
            per_uri: FxHashMap::default(),
            quick_fixes,
            file_fingerprints: file_fps,
            doc_versions_at_start: doc_vers,
            client_versions_at_start: client_vers,
        },
    );

    let query_quickfixes = |st: &mut ServerState| -> Vec<Value> {
        let snap = build_query_snapshot(st);
        let res = handle_code_action(
            &snap,
            "textDocument/codeAction",
            json!({
                "textDocument": { "uri": lib_uri },
                "range": mut_range,
                "context": { "only": ["quickfix"] }
            }),
        )
        .expect("codeAction");
        res.as_array().cloned().unwrap_or_default()
    };

    // Untouched buffer (version 7, matching fingerprint) -> quickfix offered!
    let initial = query_quickfixes(&mut state);
    assert_eq!(
        initial.len(),
        1,
        "expected valid quickfix before edit: {initial:?}"
    );
    assert_eq!(initial[0]["title"], json!("remove this `mut`"));

    // 2. Edit line 2 to add `x += 1;` (version 8): line 1 STILL has `let mut x = 1u32;`
    //    so span-text matching alone would falsely succeed — MUST be rejected!
    let mutated_src = "pub fn demo() -> u32 {\n    let mut x = 1u32;\n    x += 1;\n    x\n}\n";
    handle_notification(
        &mut state,
        Notification::new(
            "textDocument/didChange".to_owned(),
            json!({
                "textDocument": { "uri": lib_uri, "version": 8 },
                "contentChanges": [{ "text": mutated_src }]
            }),
        ),
    );
    assert!(
        query_quickfixes(&mut state).is_empty(),
        "adding `x += 1;` elsewhere MUST reject stale `remove this mut` quickfix"
    );

    // 3. Even if the user saves `mutated_src` and index publication reconciles `is_dirty = false`
    //    (clearing `doc_versions[key]` back to 0) BEFORE the new Cargo check completes, BOTH
    //    content fingerprint AND client version (8 != 7) MUST keep the stale fix rejected!
    fs::write(&lib_rs, mutated_src).unwrap();
    reconcile_docs_after_world_swap(&mut state);
    assert!(!state.docs.get(&lib_key).unwrap().is_dirty);
    assert!(
        query_quickfixes(&mut state).is_empty(),
        "reconciled save before next cargo check MUST still reject stale quickfix"
    );

    // 4. Even if the user reverts back to exact original text at client version 9,
    //    exact document-version binding (version 9 != version 7) MUST reject the old fix!
    handle_notification(
        &mut state,
        Notification::new(
            "textDocument/didChange".to_owned(),
            json!({
                "textDocument": { "uri": lib_uri, "version": 9 },
                "contentChanges": [{ "text": orig_src }]
            }),
        ),
    );
    assert!(
        query_quickfixes(&mut state).is_empty(),
        "reverting to identical text at a newer document version MUST still reject stale quickfix"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn didsave_vs_index_publication_race_preserves_valid_syntax_diagnostics() {
    let dir =
        std::env::temp_dir().join(format!("rsym-lsp-didsave-syn-race-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let ws = dir.join("ws");
    let shards = dir.join("shards");
    let world_path = rsym_index::default_world_path(&ws);
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"syn_race\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    let lib_rs = ws.join("src/lib.rs");
    let clean_src = "pub fn ok() -> u32 { 1 }\n";
    fs::write(&lib_rs, clean_src).unwrap();

    let opts = rsym_index::IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: shards.clone(),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        cargo_cfg: CargoConfig::default(),
    };
    rsym_index::index_workspace(&opts).unwrap();
    let eng = Arc::new(NavEngine::open(&world_path).unwrap());
    let mut state =
        make_test_server_state(&ws, &world_path, &shards, Some(eng), ClientCaps::default());
    let lib_uri = path_to_uri(&lib_rs).unwrap();
    let lib_key = canonical_key(&lib_rs);

    // 1. Open clean file, install a pre-save Cargo warning for `clean_src`.
    handle_notification(
        &mut state,
        Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({ "textDocument": { "uri": lib_uri, "version": 1, "text": clean_src } }),
        ),
    );
    state.cargo_diags.insert(
        lib_uri.clone(),
        vec![crate::proto::Diagnostic {
            range: Range::default(),
            severity: 2,
            code: Some("old_warn".to_owned()),
            source: "rustc",
            message: "pre-save warning".to_owned(),
            related_information: Vec::new(),
            data: None,
        }],
    );
    state
        .cargo_diag_fingerprints
        .insert(lib_uri.clone(), (clean_src.len(), hash64_str(clean_src)));

    // 2. Edit to broken syntax (`doc_ver` becomes 1) and save to disk (`didSave`).
    let broken_src = "pub fn broken( {\n";
    handle_notification(
        &mut state,
        Notification::new(
            "textDocument/didChange".to_owned(),
            json!({
                "textDocument": { "uri": lib_uri, "version": 2 },
                "contentChanges": [{ "text": broken_src }]
            }),
        ),
    );
    let dispatched_ver = state.doc_versions.get(&lib_key).copied().unwrap();
    assert_ne!(dispatched_ver, 0);
    fs::write(&lib_rs, broken_src).unwrap();
    handle_notification(
        &mut state,
        Notification::new(
            "textDocument/didSave".to_owned(),
            json!({ "textDocument": { "uri": lib_uri } }),
        ),
    );

    // Compute the in-flight syntax check result captured with `dispatched_ver` BEFORE index finishes.
    let edition = state
        .engine
        .as_ref()
        .map_or(Edition::Edition2021, |e| e.file_edition(&lib_rs));
    let diags = compute_syntax_diagnostics(broken_src, edition);
    assert!(
        !diags.is_empty(),
        "broken_src must yield syntax diagnostics"
    );
    let inflight_res = SyntaxCheckResult {
        root_id: 0,
        key: lib_key.clone(),
        uri: lib_uri.clone(),
        doc_ver: dispatched_ver,
        content_sig: (broken_src.len(), hash64_str(broken_src), edition),
        diagnostics: diags,
    };

    // 3. RACE: Index publication completes FIRST, reconciling `doc.is_dirty = false` and
    //    removing `doc_versions[lib_key]` (resetting cur_ver back to 0 != dispatched_ver)!
    let (srv_conn, cli_conn) = Connection::memory();
    let new_eng = Arc::new(NavEngine::open(&world_path).unwrap());
    handle_index_done(
        &srv_conn,
        &mut state,
        Ok(IndexSuccess {
            engine: new_eng,
            world_sig: world_file_sig(&world_path),
            completeness: IndexCompleteness::Full,
            degraded_world_path: None,
            degraded_reason: None,
            error_category: None,
            ws_manifest_snapshot: Vec::new(),
            verified_file_sigs: None,
            host_cfg_raw: None,
            ws_crate_features: Vec::new(),
            summary_msg: "Refreshed".to_owned(),
        }),
    );
    assert!(!state.docs.get(&lib_key).unwrap().is_dirty);
    assert_eq!(state.doc_versions.get(&lib_key).copied().unwrap_or(0), 0);

    // 4. Late `SyntaxCheckResult` arrives: MUST be accepted (matching live content_sig!)
    //    and published, NOT dropped and NOT masked by the stale pre-save Cargo warning!
    handle_syntax_check_result(&srv_conn, &mut state, inflight_res);
    let eff = effective_diagnostics_for_uri(&state, &lib_uri);
    assert!(
        eff.iter()
            .any(|d| d.code.as_deref() == Some("syntax-error")),
        "syntax diagnostics must survive post-didSave index reconciliation: {eff:?}"
    );
    let mut saw_published_syntax = false;
    while let Ok(msg) = cli_conn.receiver.try_recv() {
        if let Message::Notification(n) = msg
            && n.method == "textDocument/publishDiagnostics"
            && n.params["uri"] == json!(lib_uri)
            && n.params["diagnostics"]
                .as_array()
                .is_some_and(|a| a.iter().any(|d| d["code"] == json!("syntax-error")))
        {
            saw_published_syntax = true;
        }
    }
    assert!(
        saw_published_syntax,
        "publishDiagnostics must emit the syntax error after late SyntaxCheckResult"
    );

    // 5. Contrast: if the user fixes the file (`didChange` -> valid Rust), a stale
    //    `SyntaxCheckResult` for the old broken text MUST still be rejected!
    handle_notification(
        &mut state,
        Notification::new(
            "textDocument/didChange".to_owned(),
            json!({
                "textDocument": { "uri": lib_uri, "version": 3 },
                "contentChanges": [{ "text": clean_src }]
            }),
        ),
    );
    state.syntax_diags.clear();
    handle_syntax_check_result(
        &srv_conn,
        &mut state,
        SyntaxCheckResult {
            root_id: 0,
            key: lib_key,
            uri: lib_uri.clone(),
            doc_ver: dispatched_ver,
            content_sig: (broken_src.len(), hash64_str(broken_src), edition),
            diagnostics: compute_syntax_diagnostics(broken_src, edition),
        },
    );
    assert!(
        !state.syntax_diags.contains_key(&lib_uri),
        "stale syntax result for edited-away broken text must be rejected"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn runnable_command_negotiation_and_effective_cargo_config_flow_into_runnables() {
    let dir = std::env::temp_dir().join(format!("rsym-lsp-runnable-eff-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let ws = dir.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"auto_run\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[features]\ndefault = []\ngpu = []\n",
    )
    .unwrap();
    let lib_rs = ws.join("src/lib.rs");
    let lib_src = "#[test]\nfn run_gpu_test() {}\n";
    fs::write(&lib_rs, lib_src).unwrap();
    let lib_uri = path_to_uri(&lib_rs).unwrap();

    // 1. Capability negotiation: `experimental.commands.commands` with `rsym.runSingle` -> portable command;
    //    legacy empty capabilities -> `rust-analyzer.runSingle` backward compatibility.
    let caps_rsym = ClientCaps::from_init_params(&json!({
        "capabilities": {
            "experimental": {
                "commands": { "commands": ["rsym.runSingle"] }
            }
        }
    }));
    assert_eq!(caps_rsym.runnable_command.as_ref(), "rsym.runSingle");

    let caps_override = ClientCaps::from_init_params(&json!({
        "initializationOptions": { "runnableCommand": "custom.runCargo" },
        "capabilities": {}
    }));
    assert_eq!(caps_override.runnable_command.as_ref(), "custom.runCargo");

    let caps_legacy = ClientCaps::from_init_params(&json!({ "capabilities": {} }));
    assert_eq!(
        caps_legacy.runnable_command.as_ref(),
        "rust-analyzer.runSingle"
    );

    // 2. `--features auto` + `--target` flows into EffectiveCargoConfig, diagnostics args, and runnables!
    let req_cfg = CargoConfig {
        target: Some("x86_64-unknown-linux-gnu".to_owned()),
        features: vec!["auto".to_owned()],
        ..CargoConfig::default()
    };
    let eff = EffectiveCargoConfig::from_requested(&ws, &req_cfg);
    assert!(eff.all_features && eff.auto_upgraded_all_features);

    let diag_args: Vec<String> = crate::diagnostics::build_cargo_check_args_effective(
        "check",
        &ws.join("target/rsym-check"),
        &eff,
        None,
    )
    .into_iter()
    .map(|s| s.to_string_lossy().into_owned())
    .collect();
    assert!(diag_args.contains(&"--all-features".to_owned()));
    assert!(!diag_args.contains(&"auto".to_owned()));
    assert!(
        diag_args
            .windows(2)
            .any(|w| w == ["--target", "x86_64-unknown-linux-gnu"])
    );

    let mut state = make_test_server_state(
        &ws,
        &rsym_index::default_world_path(&ws),
        &dir.join("shards"),
        None,
        caps_rsym,
    );
    state.cargo_cfg = req_cfg;
    state.effective_cargo_cfg = eff;
    let snap = build_text_snapshot(&state);
    let mut cache = EphemeralLineCache::new();
    let cancel = AtomicBool::new(false);

    let lenses = dispatch_request(
        &snap,
        "textDocument/codeLens",
        json!({ "textDocument": { "uri": lib_uri } }),
        &mut cache,
        &cancel,
    )
    .unwrap();
    let resolved = dispatch_request(
        &snap,
        "codeLens/resolve",
        lenses[0].clone(),
        &mut cache,
        &cancel,
    )
    .unwrap();
    assert_eq!(
        resolved.pointer("/command/command"),
        Some(&json!("rsym.runSingle"))
    );
    let cargo_args: Vec<&str> = resolved
        .pointer("/command/arguments/0/args/cargoArgs")
        .unwrap()
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .collect();
    let sep_pos = cargo_args.iter().position(|a| *a == "--").unwrap();
    let af_pos = cargo_args
        .iter()
        .position(|a| *a == "--all-features")
        .expect("--all-features in runnable cargoArgs");
    let tgt_pos = cargo_args
        .iter()
        .position(|a| *a == "--target")
        .expect("--target in runnable cargoArgs");
    assert!(af_pos < sep_pos && tgt_pos < sep_pos);
    assert_eq!(cargo_args[tgt_pos + 1], "x86_64-unknown-linux-gnu");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn safe_idle_workspace_orphan_gc_respects_all_safety_invariants() {
    let dir = std::env::temp_dir().join(format!("rsym-lsp-idle-gc-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let ws = dir.join("ws");
    let global_shards = dir.join("global-shards");
    let world_path = rsym_index::default_world_path(&ws);
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::create_dir_all(&global_shards).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"gc_demo\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    fs::write(ws.join("src/lib.rs"), "pub fn live() -> u32 { 1 }\n").unwrap();

    rsym_index::index_workspace(&rsym_index::IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: global_shards.clone(),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        cargo_cfg: CargoConfig::default(),
    })
    .unwrap();

    let active_dir = world_path.parent().unwrap();
    let ws_shards_dir = active_dir.join("shards");
    let locks_dir = ws_shards_dir.join(".locks");
    fs::create_dir_all(&locks_dir).unwrap();

    // Helper to age a file's mtime cleanly without external crates (via `std::fs::File::set_modified`).
    let old_time = std::time::SystemTime::now() - Duration::from_secs(3600);
    let write_aged = |p: &Path, data: &[u8]| {
        fs::write(p, data).unwrap();
        fs::OpenOptions::new()
            .write(true)
            .open(p)
            .unwrap()
            .set_modified(old_time)
            .unwrap();
    };

    // 1. Old unreferenced orphan shard + orphan tmp -> MUST be removed.
    let orphan_shard =
        ws_shards_dir.join("0000000000000000000000000000000000000000000000000000000000000000.ridx");
    let orphan_tmp = ws_shards_dir.join("aborted.ridx.tmp");
    write_aged(&orphan_shard, b"orphan");
    write_aged(&orphan_tmp, b"tmp");

    // 2. Fresh unreferenced shard (< 600s) -> MUST NOT be removed.
    let fresh_shard =
        ws_shards_dir.join("1111111111111111111111111111111111111111111111111111111111111111.ridx");
    fs::write(&fresh_shard, b"fresh").unwrap();

    // 3. Old unheld lock -> MUST be removed; old HELD lock -> MUST NOT be removed!
    let stale_lock = locks_dir.join("stale.lock");
    let held_lock = locks_dir.join("held.lock");
    write_aged(&stale_lock, b"");
    write_aged(&held_lock, b"");
    let held_handle = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&held_lock)
        .unwrap();
    held_handle.try_lock().expect("acquire exclusive test lock");

    // 4. Old orphan degraded world -> MUST be removed; active degraded -> MUST stay.
    let orphan_deg = active_dir.join("degraded-99999-1.ridx");
    let active_deg = active_dir.join("degraded-active-2.ridx");
    write_aged(&orphan_deg, b"deg");
    write_aged(&active_deg, b"active-deg");

    // 5. Other version dir (`f0-s1`) and global CAS shard -> MUST NEVER be touched!
    let other_ver_dir = ws.join(".rsym").join("f0-s1");
    fs::create_dir_all(&other_ver_dir).unwrap();
    let other_ver_world = other_ver_dir.join("world.ridx");
    write_aged(&other_ver_world, b"other-version");
    let global_orphan =
        global_shards.join("2222222222222222222222222222222222222222222222222222222222222222.ridx");
    write_aged(&global_orphan, b"global-cas");

    // Age active shards too so we prove protection is by world reference, NOT just mtime!
    let mut active_shard_paths = Vec::new();
    for ent in fs::read_dir(&ws_shards_dir).unwrap().flatten() {
        let p = ent.path();
        if p != orphan_shard
            && p != fresh_shard
            && p.extension().and_then(|e| e.to_str()) == Some("ridx")
        {
            let _ = fs::OpenOptions::new()
                .write(true)
                .open(&p)
                .unwrap()
                .set_modified(old_time);
            active_shard_paths.push(p);
        }
    }
    assert!(
        !active_shard_paths.is_empty(),
        "expected at least one active workspace shard"
    );

    let report = run_safe_idle_workspace_orphan_gc(&world_path, &ws, Some(&active_deg), 600);
    drop(held_handle);

    assert_eq!(
        report.orphan_shards_removed, 2,
        "expected orphan shard + orphan tmp removed: {report:?}"
    );
    assert_eq!(
        report.orphan_locks_removed, 1,
        "expected only unheld stale lock removed: {report:?}"
    );
    assert_eq!(
        report.orphan_degraded_removed, 1,
        "expected only orphan degraded world removed: {report:?}"
    );
    assert!(!orphan_shard.exists());
    assert!(!orphan_tmp.exists());
    assert!(!stale_lock.exists());
    assert!(!orphan_deg.exists());

    // Safety invariants:
    assert!(world_path.exists(), "world.ridx must remain");
    for p in active_shard_paths {
        assert!(p.exists(), "active shard {p:?} must NEVER be removed");
    }
    assert!(
        fresh_shard.exists(),
        "fresh shard < 600s must NEVER be removed"
    );
    assert!(held_lock.exists(), "held lock must NEVER be removed");
    assert!(
        active_deg.exists(),
        "active degraded world must NEVER be removed"
    );
    assert!(
        other_ver_world.exists(),
        "other version dir f0-s1 must NEVER be touched"
    );
    assert!(global_orphan.exists(), "global CAS must NEVER be touched");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn fallback_watcher_poll_detects_external_disk_edits_rate_limited() {
    let dir = std::env::temp_dir().join(format!("rsym-lsp-fallback-poll-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let ws = dir.join("ws");
    let shards = dir.join("shards");
    let world_path = rsym_index::default_world_path(&ws);
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"poll_demo\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    let lib_rs = ws.join("src/lib.rs");
    fs::write(&lib_rs, "pub fn v1() -> u32 { 1 }\n").unwrap();

    rsym_index::index_workspace(&rsym_index::IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: shards.clone(),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        cargo_cfg: CargoConfig::default(),
    })
    .unwrap();
    let eng = Arc::new(NavEngine::open(&world_path).unwrap());
    let mut state =
        make_test_server_state(&ws, &world_path, &shards, Some(eng), ClientCaps::default());
    refresh_freshness_from_stamp(&mut state);

    // Modify `lib.rs` externally on disk.
    std::thread::sleep(Duration::from_millis(20));
    fs::write(&lib_rs, "pub fn v2_external() -> u32 { 2 }\n").unwrap();

    // Rate-limited right after construction -> returns false.
    state.last_fallback_sig_check = Instant::now();
    assert!(!poll_fallback_watched_files(&mut state));

    // Once rate-limit window elapses -> detects change and marks `lib.rs` stale!
    state.last_fallback_sig_check =
        Instant::now() - FALLBACK_WATCHER_RECHECK_INTERVAL - Duration::from_secs(1);
    assert!(
        poll_fallback_watched_files(&mut state),
        "fallback watcher must detect external .rs edit"
    );
    let lib_key = canonical_key_tolerant(&lib_rs);
    assert!(state.stale_disk_files.contains(&lib_key));

    // Subsequent poll for the exact same already-observed sig does NOT trigger duplicate reindex!
    state.last_fallback_sig_check =
        Instant::now() - FALLBACK_WATCHER_RECHECK_INTERVAL - Duration::from_secs(1);
    assert!(
        !poll_fallback_watched_files(&mut state),
        "already-observed signature must not cause repeated reindex loops"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn route_root_idx_prefers_longest_prefix_and_avoids_sibling_prefix_collision() {
    let dir = std::env::temp_dir().join(format!("rsym-lsp-prefix-route-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let outer = dir.join("ws");
    let nested = outer.join("nested");
    let sibling = dir.join("ws_other");
    for d in [&outer, &nested, &sibling] {
        fs::create_dir_all(d.join("src")).unwrap();
    }
    let shards = dir.join("shards");
    let r_outer = make_test_server_state(
        &outer,
        &rsym_index::default_world_path(&outer),
        &shards,
        None,
        ClientCaps::default(),
    );
    let r_nested = make_test_server_state(
        &nested,
        &rsym_index::default_world_path(&nested),
        &shards,
        None,
        ClientCaps::default(),
    );
    let r_sibling = make_test_server_state(
        &sibling,
        &rsym_index::default_world_path(&sibling),
        &shards,
        None,
        ClientCaps::default(),
    );
    let roots = [r_outer, r_nested, r_sibling];

    let nav_ctx = ExternalNavContext::default();
    assert_eq!(
        route_root_idx_for_path(&roots, &outer.join("src/lib.rs"), 0, &nav_ctx),
        Some(0)
    );
    assert_eq!(
        route_root_idx_for_path(&roots, &nested.join("src/lib.rs"), 0, &nav_ctx),
        Some(1),
        "nested workspace must win via longest-prefix match over outer workspace"
    );
    assert_eq!(
        route_root_idx_for_path(&roots, &sibling.join("src/lib.rs"), 0, &nav_ctx),
        Some(2),
        "sibling `ws_other` must never collide with `ws`"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn safe_idle_workspace_orphan_gc_skips_custom_world_outside_version_isolated_rsym_dir() {
    let dir = std::env::temp_dir().join(format!("rsym-lsp-idle-gc-custom-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let ws = dir.join("ws");
    let global_shards = dir.join("global-shards");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::create_dir_all(&global_shards).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"gc_custom\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    fs::write(ws.join("src/lib.rs"), "pub fn live() -> u32 { 1 }\n").unwrap();

    let old_time = std::time::SystemTime::now() - Duration::from_secs(3600);
    let write_aged = |p: &Path, data: &[u8]| {
        fs::write(p, data).unwrap();
        fs::OpenOptions::new()
            .write(true)
            .open(p)
            .unwrap()
            .set_modified(old_time)
            .unwrap();
    };

    // Test four non-owned custom `--world` locations:
    // 1. `/shared/dir/world.ridx` (arbitrary shared directory)
    // 2. `/shared/f1-s1/world.ridx` (compat dir name, but grandparent is NOT `.rsym`)
    // 3. `<ws>/.rsym/world.ridx` (inside `.rsym`, but NOT inside a version-isolated `f*-s*` subdir)
    // 4. `/shared_spoof/.rsym/f<F>-s<S>/world.ridx` (EXACT `.rsym/f*-s*/` naming shape, but NOT
    //    owned by `ws` — e.g. a shared cache directory mimicking `.rsym/f1-s1/`)
    let custom_worlds = [
        dir.join("shared").join("world.ridx"),
        dir.join("shared_compat")
            .join(rsym_index::compat_dir_name())
            .join("world.ridx"),
        ws.join(".rsym").join("world.ridx"),
        dir.join("shared_spoof")
            .join(".rsym")
            .join(rsym_index::compat_dir_name())
            .join("world.ridx"),
    ];

    for world_path in &custom_worlds {
        let parent = world_path.parent().unwrap();
        fs::create_dir_all(parent).unwrap();
        rsym_index::index_workspace(&rsym_index::IndexOptions {
            manifest_path: ws.join("Cargo.toml"),
            world_path: world_path.clone(),
            shards_dir: global_shards.clone(),
            include_std: false,
            threads: 2,
            allow_proc_macros: false,
            cargo_cfg: CargoConfig::default(),
        })
        .unwrap();

        let shards_dir = parent.join("shards");
        let locks_dir = shards_dir.join(".locks");
        fs::create_dir_all(&locks_dir).unwrap();
        let sibling_ridx = shards_dir
            .join("0000000000000000000000000000000000000000000000000000000000000000.ridx");
        let sibling_tmp = shards_dir.join("other-user.ridx.tmp");
        let sibling_lock = locks_dir.join("stale.lock");
        let sibling_deg = parent.join("degraded-99999-1.ridx");
        write_aged(&sibling_ridx, b"other-world-shard");
        write_aged(&sibling_tmp, b"other-tmp");
        write_aged(&sibling_lock, b"");
        write_aged(&sibling_deg, b"other-deg");

        assert!(
            !is_owned_idle_gc_world_path(world_path, &ws),
            "custom/spoofed world path {world_path:?} must NOT pass real workspace ownership verification"
        );
        let report = run_safe_idle_workspace_orphan_gc(world_path, &ws, None, 600);
        assert_eq!(
            report,
            IdleGcReport::default(),
            "custom --world {world_path:?} MUST NO-OP idle GC"
        );
        assert!(
            sibling_ridx.exists(),
            "sibling .ridx in {world_path:?} must remain untouched"
        );
        assert!(
            sibling_tmp.exists(),
            "sibling .tmp in {world_path:?} must remain untouched"
        );
        assert!(
            sibling_lock.exists(),
            "sibling .lock in {world_path:?} must remain untouched"
        );
        assert!(
            sibling_deg.exists(),
            "sibling degraded .ridx in {world_path:?} must remain untouched"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_hard_overrides_block_did_change_configuration_for_diagnostics_and_proc_macros() {
    let dir = std::env::temp_dir().join(format!("rsym-lsp-hard-override-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let mut state = make_test_server_state(
        &dir,
        &rsym_index::default_world_path(&dir),
        &dir.join("shards"),
        None,
        ClientCaps::default(),
    );
    state.diagnostics_forced_off = true;
    state.proc_macros_forced_off = true;
    state.syntax_diagnostics_forced_off = true;
    state.diag_runner.set_enabled(false);
    state.allow_proc_macros = false;
    state.syntax_diagnostics_enabled = false;

    let mut defaults = SessionDefaults {
        shards_dir: dir.join("shards"),
        include_std: false,
        explicit_include_std: Some(false),
        diag_enabled: false,
        check_cmd: "check".to_owned(),
        syntax_diag_enabled: false,
        allow_proc_macros: false,
        diagnostics_forced_off: true,
        syntax_diagnostics_forced_off: true,
        proc_macros_forced_off: true,
        init_cargo_cfg: CargoConfig::default(),
        explicit_cargo_override: false,
        threads: 2,
        isolate_indexer: false,
        inlay_hints_enabled: true,
        inlay_parameter_names: false,
        outline_active_only: true,
        max_references: 200,
        max_incoming_calls: 100,
        client_caps: ClientCaps::default(),
        work_done_progress_active: false,
        idle_gc_enabled: true,
    };

    let payloads = [
        json!({ "settings": { "trustWorkspace": true, "diagnostics": true, "procMacros": true, "syntaxDiagnostics": true } }),
        json!({ "settings": { "rsym": { "diagnostics": "check", "procMacros": { "enable": true }, "syntaxDiagnostics": { "enable": true } } } }),
        json!({ "settings": { "rsym": { "diagnostics": "clippy", "procMacros": { "enabled": true } } } }),
        json!({ "settings": { "diagnostics": { "enabled": true }, "cargo": { "target": "x86_64-unknown-linux-gnu", "allFeatures": true } } }),
    ];

    for payload in payloads {
        let act = handle_did_change_configuration(&mut state, payload.clone());
        assert!(
            !state.diag_runner.is_enabled() && !act.diagnostics,
            "diagnostics_forced_off must block didChangeConfiguration payload: {payload}"
        );
        assert!(
            !state.allow_proc_macros,
            "proc_macros_forced_off must block didChangeConfiguration payload: {payload}"
        );
        assert!(
            !state.syntax_diagnostics_enabled,
            "syntax_diagnostics_forced_off must block didChangeConfiguration payload: {payload}"
        );

        apply_did_change_configuration_to_session_defaults(&mut defaults, &payload);
        assert!(!defaults.diag_enabled);
        assert!(!defaults.allow_proc_macros);
        assert!(!defaults.syntax_diag_enabled);
    }

    // Non-restricted Cargo settings still sync into SessionDefaults even while trust overrides hold.
    assert_eq!(
        defaults.init_cargo_cfg.target.as_deref(),
        Some("x86_64-unknown-linux-gnu")
    );
    assert!(defaults.init_cargo_cfg.all_features);
    assert!(defaults.explicit_cargo_override);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn compiler_quick_fix_survives_clean_save_and_world_swap_in_both_orderings() {
    let dir = std::env::temp_dir().join(format!("rsym-lsp-qf-save-swap-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let ws = dir.join("ws");
    let shards = dir.join("shards");
    let world_path = rsym_index::default_world_path(&ws);
    fs::create_dir_all(ws.join("src")).unwrap();
    let lib_rs = ws.join("src/lib.rs");
    let v1_src = "pub fn demo() -> u32 {\n    1\n}\n";
    let v2_unused_mut = "pub fn demo() -> u32 {\n    let mut x = 1u32;\n    let _ = x;\n    x\n}\n";
    let v3_used_mut = "pub fn demo() -> u32 {\n    let mut x = 1u32;\n    x += 1;\n    x\n}\n";
    let mut_range = Range {
        start: Position {
            line: 1,
            character: 8,
        },
        end: Position {
            line: 1,
            character: 12,
        },
    };
    let v2_fp = (v2_unused_mut.len(), hash64_str(v2_unused_mut));
    let lib_uri = path_to_uri(&lib_rs).unwrap();

    let make_batch = |generation: u64,
                      doc_vers: FxHashMap<PathBuf, u64>,
                      client_vers: FxHashMap<PathBuf, Option<i32>>| {
        let mut per_uri = FxHashMap::default();
        per_uri.insert(
            lib_uri.clone(),
            vec![crate::proto::Diagnostic {
                range: mut_range,
                severity: 2,
                code: Some("unused_mut".to_owned()),
                source: "rustc",
                message: "variable does not need to be mutable".to_owned(),
                related_information: Vec::new(),
                data: None,
            }],
        );
        let mut quick_fixes = FxHashMap::default();
        quick_fixes.insert(
            lib_uri.clone(),
            vec![CompilerQuickFix {
                title: "remove this `mut`".to_owned(),
                diag_range: mut_range,
                content_fingerprint: v2_fp,
                edits: vec![crate::diagnostics::CompilerFixEdit {
                    range: mut_range,
                    new_text: String::new(),
                    expected_original: "mut ".to_owned(),
                }],
            }],
        );
        let mut file_fps = FxHashMap::default();
        file_fps.insert(lib_uri.clone(), v2_fp);
        DiagnosticsBatch {
            root_id: 0,
            generation,
            per_uri,
            quick_fixes,
            file_fingerprints: file_fps,
            doc_versions_at_start: doc_vers,
            client_versions_at_start: client_vers,
        }
    };

    let query_quickfixes = |st: &mut ServerState| -> Vec<Value> {
        let snap = build_query_snapshot(st);
        let res = handle_code_action(
            &snap,
            "textDocument/codeAction",
            json!({
                "textDocument": { "uri": lib_uri },
                "range": mut_range,
                "context": { "only": ["quickfix"] }
            }),
        )
        .expect("codeAction");
        res.as_array().cloned().unwrap_or_default()
    };

    // --- Ordering A: Clean save -> world swap completes BEFORE Cargo diagnostics batch arrives ---
    fs::write(&lib_rs, v1_src).unwrap();
    let mut state_a =
        make_test_server_state(&ws, &world_path, &shards, None, ClientCaps::default());
    let lib_key = canonical_key(&lib_rs);
    handle_notification(
        &mut state_a,
        Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({ "textDocument": { "uri": lib_uri, "version": 1, "text": v1_src } }),
        ),
    );
    handle_notification(
        &mut state_a,
        Notification::new(
            "textDocument/didChange".to_owned(),
            json!({
                "textDocument": { "uri": lib_uri, "version": 2 },
                "contentChanges": [{ "text": v2_unused_mut }]
            }),
        ),
    );
    assert_ne!(state_a.doc_versions.get(&lib_key).copied().unwrap_or(0), 0);
    // Clean save to disk, trigger Cargo (capturing non-zero doc_ver + client_ver 2).
    fs::write(&lib_rs, v2_unused_mut).unwrap();
    let (dv_a, cv_a) = capture_cargo_diag_doc_state(&state_a);
    assert!(dv_a.contains_key(&lib_key));
    // World swap completes FIRST and resets internal `doc_versions[key]` to 0!
    reconcile_docs_after_world_swap(&mut state_a);
    assert!(!state_a.docs.get(&lib_key).unwrap().is_dirty);
    assert_eq!(state_a.doc_versions.get(&lib_key).copied().unwrap_or(0), 0);
    // Now Cargo batch arrives -> MUST keep both Cargo diagnostic AND valid Quick Fix!
    let (srv_a, _cli_a) = Connection::memory();
    handle_cargo_diagnostics_batch(&srv_a, &mut state_a, make_batch(1, dv_a, cv_a));
    assert_eq!(
        effective_diagnostics_for_uri(&state_a, &lib_uri).len(),
        1,
        "Ordering A: Cargo diagnostic must stay visible after clean save + world swap"
    );
    let fixes_a = query_quickfixes(&mut state_a);
    assert_eq!(
        fixes_a.len(),
        1,
        "Ordering A: valid Quick Fix must survive clean save + world swap: {fixes_a:?}"
    );
    assert_eq!(fixes_a[0]["title"], json!("remove this `mut`"));
    // Subsequent edit adding `x += 1;` MUST still reject the now-stale Quick Fix!
    handle_notification(
        &mut state_a,
        Notification::new(
            "textDocument/didChange".to_owned(),
            json!({
                "textDocument": { "uri": lib_uri, "version": 3 },
                "contentChanges": [{ "text": v3_used_mut }]
            }),
        ),
    );
    assert!(
        query_quickfixes(&mut state_a).is_empty(),
        "Ordering A: adding `x += 1;` MUST reject stale Quick Fix"
    );

    // --- Ordering B: Clean save -> Cargo diagnostics batch arrives BEFORE world swap ---
    fs::write(&lib_rs, v1_src).unwrap();
    let mut state_b =
        make_test_server_state(&ws, &world_path, &shards, None, ClientCaps::default());
    handle_notification(
        &mut state_b,
        Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({ "textDocument": { "uri": lib_uri, "version": 1, "text": v1_src } }),
        ),
    );
    handle_notification(
        &mut state_b,
        Notification::new(
            "textDocument/didChange".to_owned(),
            json!({
                "textDocument": { "uri": lib_uri, "version": 2 },
                "contentChanges": [{ "text": v2_unused_mut }]
            }),
        ),
    );
    fs::write(&lib_rs, v2_unused_mut).unwrap();
    let (dv_b, cv_b) = capture_cargo_diag_doc_state(&state_b);
    let (srv_b, _cli_b) = Connection::memory();
    handle_cargo_diagnostics_batch(&srv_b, &mut state_b, make_batch(1, dv_b, cv_b));
    assert_eq!(query_quickfixes(&mut state_b).len(), 1);
    // Now world swap reconciles `doc_versions[key]` to 0 while content is unchanged!
    reconcile_docs_after_world_swap(&mut state_b);
    assert_eq!(state_b.doc_versions.get(&lib_key).copied().unwrap_or(0), 0);
    let fixes_b = query_quickfixes(&mut state_b);
    assert_eq!(
        fixes_b.len(),
        1,
        "Ordering B: valid Quick Fix must survive subsequent world swap: {fixes_b:?}"
    );
    // Subsequent edit + save + world swap MUST still reject the stale Quick Fix!
    handle_notification(
        &mut state_b,
        Notification::new(
            "textDocument/didChange".to_owned(),
            json!({
                "textDocument": { "uri": lib_uri, "version": 3 },
                "contentChanges": [{ "text": v3_used_mut }]
            }),
        ),
    );
    assert!(query_quickfixes(&mut state_b).is_empty());
    fs::write(&lib_rs, v3_used_mut).unwrap();
    reconcile_docs_after_world_swap(&mut state_b);
    assert!(
        query_quickfixes(&mut state_b).is_empty(),
        "Ordering B: edited + saved file MUST still reject stale Quick Fix after world swap"
    );

    let _ = fs::remove_dir_all(&dir);
}
