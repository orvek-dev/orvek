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
        ws_root: Arc::new(dir.clone()),
        engine: None,
        world_gen: 1,
        overlay_gen: 1,
        inlay_hints_enabled: true,
        inlay_parameter_names: false,
        outline_active_only: true,
        client_caps: ClientCaps::default(),
        active_cfg: Arc::new(CfgOptions::host_fallback()),
        dirty_overlay: Arc::new(DirtyOverlay::new()),
        open_texts: Arc::new(open_texts),
        doc_versions: Arc::new(FxHashMap::default()),
        client_versions: Arc::new(FxHashMap::default()),
        compiler_quick_fixes: Arc::new(FxHashMap::default()),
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
        ws_root: Arc::new(dir.clone()),
        engine: None,
        world_gen: 1,
        overlay_gen: 1,
        inlay_hints_enabled: true,
        inlay_parameter_names: false,
        outline_active_only: true,
        client_caps: ClientCaps::default(),
        active_cfg: Arc::new(CfgOptions::host_fallback()),
        dirty_overlay: Arc::new(DirtyOverlay::new()),
        open_texts: Arc::new(FxHashMap::default()),
        doc_versions: Arc::new(FxHashMap::default()),
        client_versions: Arc::new(FxHashMap::default()),
        compiler_quick_fixes: Arc::new(FxHashMap::default()),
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
            ws_root: Arc::new(PathBuf::new()),
            engine: None,
            world_gen: 1,
            overlay_gen: 1,
            inlay_hints_enabled: true,
            inlay_parameter_names: false,
            outline_active_only: true,
            client_caps: ClientCaps::default(),
            active_cfg: Arc::new(CfgOptions::host_fallback()),
            dirty_overlay: Arc::new(DirtyOverlay::new()),
            open_texts: Arc::new(FxHashMap::default()),
            doc_versions: Arc::new(FxHashMap::default()),
            client_versions: Arc::new(FxHashMap::default()),
            compiler_quick_fixes: Arc::new(FxHashMap::default()),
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
    let (norm, norm_cancel) = mk_job(2, "textDocument/inlayHint", Some("file:///a.rs"));
    let (hi_def, def_cancel) = mk_job(3, "textDocument/definition", Some("file:///a.rs"));
    let (hi_hov, hov_cancel) = mk_job(4, "textDocument/hover", Some("file:///a.rs"));

    sched.try_push(bg).unwrap();
    assert!(!sched.high_pending.load(Ordering::Acquire));
    sched.try_push(norm).unwrap();
    assert!(!sched.high_pending.load(Ordering::Acquire));
    sched.try_push(hi_def).unwrap();
    assert!(sched.high_pending.load(Ordering::Acquire));
    sched.try_push(hi_hov).unwrap();

    // Editing `file:///a.rs` cancels queued hover & inlayHint, NOT definition!
    sched.cancel_stale_for_uri("file:///a.rs");
    assert!(hov_cancel.load(Ordering::Relaxed));
    assert!(norm_cancel.load(Ordering::Relaxed));
    assert!(!def_cancel.load(Ordering::Relaxed));

    // High jobs pop before paused background, Normal, and queued Background!
    match sched.pop_next(true) {
        NextWork::Run(j) => assert_eq!(j.req.id, RequestId::from(3)),
        _ => panic!("expected High definition first"),
    }
    assert!(sched.high_pending.load(Ordering::Acquire));
    match sched.pop_next(true) {
        NextWork::Run(j) => assert_eq!(j.req.id, RequestId::from(4)),
        _ => panic!("expected High hover second"),
    }
    assert!(!sched.high_pending.load(Ordering::Acquire));
    // Once High is drained, paused background resumes immediately before new queued work!
    assert!(matches!(sched.pop_next(true), NextWork::ResumePausedBg));
    // Without a paused background job, Normal pops before Background!
    match sched.pop_next(false) {
        NextWork::Run(j) => assert_eq!(j.req.id, RequestId::from(2)),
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
    let world_path = ws.join(".rsym/world.ridx");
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
    let world_path = ws.join(".rsym/world.ridx");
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
    let active_cfg = build_in_process_cfg(&cargo_cfg);
    let mut state = ServerState {
        ws_root: Arc::new(ws.clone()),
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: dir.join("shards"),
        include_std: false,
        allow_proc_macros: false,
        init_cargo_cfg: cargo_cfg.clone(),
        cargo_cfg,
        threads: 2,
        isolate_indexer: false,
        inlay_hints_enabled: true,
        inlay_parameter_names: true,
        outline_active_only: false,
        client_caps: ClientCaps::default(),
        active_cfg,
        engine: Some(engine),
        engine_state: EngineState::Full,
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
        dirty_overlay_stale: false,
        indexed_file_sigs: FxHashMap::default(),
        stale_disk_files: Arc::new(FxHashSet::default()),
        stale_crate_dirs: Arc::new(Vec::new()),
        diag_uris: FxHashSet::default(),
        cargo_diags: FxHashMap::default(),
        syntax_diags: FxHashMap::default(),
        compiler_quick_fixes: Arc::new(FxHashMap::default()),
        syntax_diagnostics_enabled: true,
        syntax_rt: SyntaxDiagRuntime::default(),
        last_diag_gen: 0,
        diag_runner: DiagnosticsRunner::with_command(ws.clone(), false, ""),
        indexing_in_flight: false,
        pending_trailing_reindex: false,
        last_activity: Instant::now(),
        idle_purged: false,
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
    let world_path = ws.join(".rsym/world.ridx");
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

    let VerifiedOpen::Loaded(engine, _sig, _snap) =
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
