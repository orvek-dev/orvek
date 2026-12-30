use super::*;

use std::time::Duration;

use rsym_store::{WorldHeader, inspect_world_header};

fn copy_dir_recursive(src: &Path, dst: &Path) {
    fs::create_dir_all(dst).unwrap();
    for entry in fs::read_dir(src).unwrap().flatten() {
        let p = entry.path();
        let target = dst.join(entry.file_name());
        let ft = entry.file_type().unwrap();
        if ft.is_dir() {
            copy_dir_recursive(&p, &target);
        } else if ft.is_file() {
            fs::copy(&p, &target).unwrap();
        }
    }
}

#[test]
fn version_isolated_dir_helpers_and_markers() {
    assert_eq!(FORMAT_VERSION, 1);
    assert_eq!(SEMANTIC_VERSION, 1);
    assert_eq!(PLAN_VERSION, 1);
    assert_eq!(PLAN_BIN_VERSION, 1);
    assert_eq!(STAMP_VERSION, 1);
    assert_eq!(STAMP_MAGIC, "RSYM_STAMP_V1");
    assert_eq!(rsym_mbe::PM_CACHE_VERSION, 1);
    assert_eq!(compat_dir_name(), "f1-s1");

    assert!(is_compat_dir_name("f1-s1"));
    assert!(is_compat_dir_name("f12-s345"));
    assert!(!is_compat_dir_name("f-s1"));
    assert!(!is_compat_dir_name("f1-s"));
    assert!(!is_compat_dir_name("f1-s1-extra"));
    assert!(!is_compat_dir_name("f+1-s1"));
    assert!(!is_compat_dir_name("shards"));

    let tmp = TempDirGuard::new("ver_isolated_dir");
    let ws = tmp.path().join("ws");
    write_test_file(
        &ws.join("Cargo.toml"),
        "[package]\nname = \"iso_demo\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    );
    write_test_file(&ws.join("src/lib.rs"), "pub fn iso() -> u32 { 1 }\n");

    let world_dir = default_world_dir(&ws);
    let world_path = default_world_path(&ws);
    assert_eq!(world_dir, ws.join(".rsym").join("f1-s1"));
    assert_eq!(
        world_path,
        ws.join(".rsym").join("f1-s1").join("world.ridx")
    );
    assert_eq!(rsym_root_dir_for(&world_path), ws.join(".rsym"));
    assert_eq!(
        rsym_root_dir_for(&ws.join(".rsym").join("world.ridx")),
        ws.join(".rsym")
    );
    let custom = tmp.path().join("custom").join("world.ridx");
    assert_eq!(rsym_root_dir_for(&custom), tmp.path().join("custom"));

    let opts = IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: tmp.path().join("global_shards"),
        include_std: false,
        threads: 1,
        allow_proc_macros: false,
        ..Default::default()
    };
    index_workspace(&opts).expect("index into default version-isolated dir");

    // `.gitignore`, `CACHEDIR.TAG`, and `config-state.json` live at `<ws>/.rsym/`.
    assert!(ws.join(".rsym/.gitignore").is_file());
    assert!(ws.join(".rsym/CACHEDIR.TAG").is_file());
    assert!(ws.join(".rsym/config-state.json").is_file());
    // Snapshot artifacts live inside `<ws>/.rsym/f1-s1/`.
    assert!(world_path.is_file());
    assert!(world_stamp_path(&world_path).is_file());
    assert!(world_dir.join("plan.json").is_file());
    assert!(world_dir.join("plan.bin").is_file());
    assert!(world_dir.join("shards").is_dir());
    assert!(!world_dir.join(".gitignore").exists());
    assert!(!world_dir.join("config-state.json").exists());
}

#[test]
fn out_dir_generated_code_lifecycle_and_cas_immutability() {
    let tmp = TempDirGuard::new("out_dir_lifecycle");
    let ws = tmp.path().join("ws");
    write_test_file(
        &ws.join("Cargo.toml"),
        "[package]\nname = \"gen_demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    );
    write_test_file(
        &ws.join("src/lib.rs"),
        r#"
        include!(concat!(env!("OUT_DIR"), "/generated.rs"));
        include!("optional_extra.rs");
        pub fn entry() -> u32 { 1 }
        "#,
    );

    let world_path = default_world_path(&ws);
    let opts = IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: tmp.path().join("global_shards"),
        include_std: false,
        threads: 1,
        allow_proc_macros: false,
        ..Default::default()
    };

    // 1. Index BEFORE first `cargo check` (neither `target/debug/build` nor `optional_extra.rs` exists).
    index_workspace(&opts).expect("cold index before cargo check");
    let report0 = check_index_compatibility(
        &world_path,
        Some(&opts.manifest_path),
        Some(&ws),
        Some(false),
        false,
        Some(&opts.cargo_cfg),
        true,
    );
    assert_eq!(report0.status, IndexCompatibility::Fresh, "{report0:?}");

    let stamp0 = fs::read_to_string(world_stamp_path(&world_path)).unwrap();
    assert!(
        stamp0
            .lines()
            .any(|l| l.starts_with("MG ") && l.contains("build")),
        "missing OUT_DIR root must be tracked with MG in stamp:\n{stamp0}"
    );
    assert!(
        stamp0
            .lines()
            .any(|l| l.starts_with("MG ") && l.contains("optional_extra.rs")),
        "missing relative include must be tracked with MG in stamp:\n{stamp0}"
    );

    let w0 = MmapWorld::open(&world_path).unwrap();
    assert!(!w0.lookup_exact_symbol("entry").is_empty());
    assert!(w0.lookup_exact_symbol("GenV1").is_empty());
    let hash0 = w0.crates()[0].crate_blake3;
    let shard_path0 = w0.shard_path_for(0).unwrap();
    drop(w0);

    // 2. Simulate first `cargo check`: create `target/debug/build/gen_demo-11111111/out/generated.rs`.
    let out1 = ws.join("target/debug/build/gen_demo-11111111/out");
    let gen1 = out1.join("generated.rs");
    write_test_file(&gen1, "pub struct GenV1 { pub id: u32 }\n");

    let stale_after_gen = check_index_compatibility(
        &world_path,
        Some(&opts.manifest_path),
        Some(&ws),
        Some(false),
        false,
        Some(&opts.cargo_cfg),
        false,
    );
    assert_eq!(
        stale_after_gen.status,
        IndexCompatibility::Stale(StaleReason::GeneratedFileChanged),
        "creating OUT_DIR/generated.rs after initial index must report GeneratedFileChanged: {stale_after_gen:?}"
    );
    assert!(!is_world_fresh_for_config(
        &world_path,
        &opts.manifest_path,
        false,
        false,
        &opts.cargo_cfg
    ));

    // Refresh incrementally (zero Cargo invocation required) and confirm GenV1 is indexed under a NEW CAS shard!
    refresh_workspace_incremental(&opts).expect("refresh after OUT_DIR creation");
    let w1 = MmapWorld::open(&world_path).unwrap();
    assert!(
        !w1.lookup_exact_symbol("GenV1").is_empty(),
        "GenV1 must be indexed after refresh"
    );
    let hash1 = w1.crates()[0].crate_blake3;
    let shard_path1 = w1.shard_path_for(0).unwrap();
    assert_ne!(
        hash1, hash0,
        "CAS crate_blake3 must change when OUT_DIR/generated.rs appears"
    );
    assert_ne!(
        shard_path1, shard_path0,
        "shard filename must differ when generated.rs is included (CAS immutability)"
    );
    assert_eq!(
        MmapShard::open(&shard_path1)
            .unwrap()
            .view()
            .header()
            .crate_blake3,
        hash1
    );
    drop(w1);

    let stamp1 = fs::read_to_string(world_stamp_path(&world_path)).unwrap();
    assert!(
        stamp1
            .lines()
            .any(|l| l.starts_with("G ") && l.contains("generated.rs")),
        "included generated.rs must be stamped with G:\n{stamp1}"
    );
    assert!(
        stamp1
            .lines()
            .any(|l| l.starts_with("B ") && l.contains("build")),
        "existing OUT_DIR build dir must be stamped with B:\n{stamp1}"
    );
    assert_eq!(
        check_index_compatibility(
            &world_path,
            Some(&opts.manifest_path),
            Some(&ws),
            Some(false),
            false,
            Some(&opts.cargo_cfg),
            true,
        )
        .status,
        IndexCompatibility::Fresh
    );

    // Confirm plan.bin persisted include tracking accurately across reload.
    let reloaded_plan = IndexPlan::load(&world_path).expect("reload plan via plan.bin");
    assert_eq!(reloaded_plan.crates[0].included_files.len(), 1);
    assert!(!reloaded_plan.crates[0].out_dir_watch_dirs.is_empty());
    assert!(!reloaded_plan.crates[0].missing_include_files.is_empty());

    // 3. Modify `OUT_DIR/generated.rs` in-place (without touching `src/lib.rs`).
    std::thread::sleep(Duration::from_millis(20));
    write_test_file(&gen1, "pub struct GenV2 { pub value: u64, pub ok: bool }\n");
    let stale_after_edit = check_index_compatibility(
        &world_path,
        Some(&opts.manifest_path),
        Some(&ws),
        Some(false),
        false,
        Some(&opts.cargo_cfg),
        false,
    );
    assert_eq!(
        stale_after_edit.status,
        IndexCompatibility::Stale(StaleReason::GeneratedFileChanged),
        "{stale_after_edit:?}"
    );

    refresh_workspace_incremental(&opts).expect("refresh after generated.rs edit");
    let w2 = MmapWorld::open(&world_path).unwrap();
    assert!(!w2.lookup_exact_symbol("GenV2").is_empty());
    assert!(w2.lookup_exact_symbol("GenV1").is_empty());
    let hash2 = w2.crates()[0].crate_blake3;
    let shard_path2 = w2.shard_path_for(0).unwrap();
    assert_ne!(
        hash2, hash1,
        "editing OUT_DIR/generated.rs MUST produce a new CAS hash (no aliasing!)"
    );
    assert_ne!(
        shard_path2, shard_path1,
        "editing OUT_DIR/generated.rs MUST produce a distinct <blake3>.ridx filename"
    );
    assert_eq!(
        MmapShard::open(&shard_path2)
            .unwrap()
            .view()
            .header()
            .crate_blake3,
        hash2
    );
    drop(w2);

    // 4. Cargo creates a newer `OUT_DIR` hash directory (`gen_demo-22222222`).
    std::thread::sleep(Duration::from_millis(25));
    let out2 = ws.join("target/debug/build/gen_demo-22222222/out");
    let gen2 = out2.join("generated.rs");
    write_test_file(&gen2, "pub struct GenV3FromNewOutDir;\n");
    let stale_moved_out = check_index_compatibility(
        &world_path,
        Some(&opts.manifest_path),
        Some(&ws),
        Some(false),
        false,
        Some(&opts.cargo_cfg),
        false,
    );
    assert_eq!(
        stale_moved_out.status,
        IndexCompatibility::Stale(StaleReason::GeneratedFileChanged),
        "new Cargo OUT_DIR hash dir must trigger GeneratedFileChanged: {stale_moved_out:?}"
    );
    refresh_workspace_incremental(&opts).expect("refresh after OUT_DIR move");
    let w3 = MmapWorld::open(&world_path).unwrap();
    assert!(!w3.lookup_exact_symbol("GenV3FromNewOutDir").is_empty());
    assert!(w3.lookup_exact_symbol("GenV2").is_empty());
    let hash3 = w3.crates()[0].crate_blake3;
    assert_ne!(hash3, hash2);
    drop(w3);

    // 5. Delete `generated.rs` from both OUT_DIRs -> invalidation + removal of generated symbols!
    fs::remove_file(&gen1).unwrap();
    fs::remove_file(&gen2).unwrap();
    let stale_deleted = check_index_compatibility(
        &world_path,
        Some(&opts.manifest_path),
        Some(&ws),
        Some(false),
        false,
        Some(&opts.cargo_cfg),
        false,
    );
    assert_eq!(
        stale_deleted.status,
        IndexCompatibility::Stale(StaleReason::GeneratedFileChanged),
        "{stale_deleted:?}"
    );
    refresh_workspace_incremental(&opts).expect("refresh after generated.rs deletion");
    let w4 = MmapWorld::open(&world_path).unwrap();
    assert!(w4.lookup_exact_symbol("GenV3FromNewOutDir").is_empty());
    assert_ne!(w4.crates()[0].crate_blake3, hash3);
    drop(w4);
    assert_eq!(
        check_index_compatibility(
            &world_path,
            Some(&opts.manifest_path),
            Some(&ws),
            Some(false),
            false,
            Some(&opts.cargo_cfg),
            true,
        )
        .status,
        IndexCompatibility::Fresh
    );

    // 6. Normal crate with 0 `include!()` calls has zero `G`/`B`/`MG` entries and zero `target/` watch dirs.
    let plain_ws = tmp.path().join("plain_ws");
    write_test_file(
        &plain_ws.join("Cargo.toml"),
        "[package]\nname = \"plain\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    );
    write_test_file(&plain_ws.join("src/lib.rs"), "pub fn plain_fn() {}\n");
    let plain_world = default_world_path(&plain_ws);
    index_workspace(&IndexOptions {
        manifest_path: plain_ws.join("Cargo.toml"),
        world_path: plain_world.clone(),
        shards_dir: tmp.path().join("global_shards"),
        include_std: false,
        threads: 1,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();
    let plain_plan = IndexPlan::load(&plain_world).unwrap();
    assert!(!plain_plan.crates[0].has_include_tracking());
    let plain_stamp = fs::read_to_string(world_stamp_path(&plain_world)).unwrap();
    assert!(
        !plain_stamp
            .lines()
            .any(|l| l.starts_with("G ") || l.starts_with("B ") || l.starts_with("MG ")),
        "plain crate must not record any G/B/MG entries:\n{plain_stamp}"
    );
}

#[test]
fn compat_detects_copied_workspace_missing_manifest_missing_shards_and_version_mismatches() {
    let tmp = TempDirGuard::new("compat_engine");
    let ws = tmp.path().join("orig_ws");
    let ext_dep = tmp.path().join("ext_dep");
    let global_shards = tmp.path().join("global_shards");

    write_test_file(
        &ext_dep.join("Cargo.toml"),
        "[package]\nname = \"ext_dep\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    );
    write_test_file(&ext_dep.join("src/lib.rs"), "pub struct ExtThing;\n");

    write_test_file(
        &ws.join("Cargo.toml"),
        "[workspace]\nmembers = [\"crates/app\"]\nresolver = \"2\"\n",
    );
    write_test_file(
        &ws.join("crates/app/Cargo.toml"),
        &format!(
            "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\next_dep = {{ path = \"{}\" }}\n",
            ext_dep.to_string_lossy().replace('\\', "/")
        ),
    );
    write_test_file(
        &ws.join("crates/app/src/lib.rs"),
        "pub fn use_ext() -> ext_dep::ExtThing { ext_dep::ExtThing }\n",
    );
    // Independent nested workspace (not a member of `orig_ws`).
    write_test_file(
        &ws.join("standalone/Cargo.toml"),
        "[package]\nname = \"standalone\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[workspace]\n",
    );
    write_test_file(&ws.join("standalone/src/lib.rs"), "pub fn alone() {}\n");

    let world_path = default_world_path(&ws);
    let opts = IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: global_shards.clone(),
        include_std: false,
        threads: 1,
        allow_proc_macros: false,
        ..Default::default()
    };

    // 1. Missing index before build.
    assert_eq!(
        check_index_compatibility(
            &world_path,
            Some(&opts.manifest_path),
            Some(&ws),
            Some(false),
            false,
            Some(&opts.cargo_cfg),
            false,
        )
        .status,
        IndexCompatibility::Missing
    );

    index_workspace(&opts).expect("index workspace with external path dep");

    // 2. Fresh for workspace root AND for Cargo workspace member `crates/app/Cargo.toml`.
    let root_rep = check_index_compatibility(
        &world_path,
        Some(&opts.manifest_path),
        Some(&ws),
        Some(false),
        false,
        Some(&opts.cargo_cfg),
        true,
    );
    assert_eq!(root_rep.status, IndexCompatibility::Fresh, "{root_rep:?}");
    assert_eq!(root_rep.format_version, Some(FORMAT_VERSION));
    assert_eq!(root_rep.semantic_version, Some(SEMANTIC_VERSION));
    assert!(root_rep.snapshot_id.as_ref().is_some_and(|s| s.len() == 8));

    let member_rep = check_index_compatibility(
        &world_path,
        Some(&ws.join("crates/app/Cargo.toml")),
        None,
        Some(false),
        false,
        Some(&opts.cargo_cfg),
        false,
    );
    assert_eq!(
        member_rep.status,
        IndexCompatibility::Fresh,
        "Cargo workspace member manifest must match indexed workspace root: {member_rep:?}"
    );

    // Independent nested workspace must be flagged as WorkspaceRootChanged, NOT Fresh!
    let nested_rep = check_index_compatibility(
        &world_path,
        Some(&ws.join("standalone/Cargo.toml")),
        None,
        Some(false),
        false,
        Some(&opts.cargo_cfg),
        false,
    );
    assert!(
        matches!(
            nested_rep.status,
            IndexCompatibility::Stale(StaleReason::WorkspaceRootChanged { .. })
        ),
        "independent nested workspace must not match outer workspace root: {nested_rep:?}"
    );

    // 3. Copied workspace + `.rsym/` detected as `WorkspaceRootChanged`!
    let copied_ws = tmp.path().join("copied_ws");
    copy_dir_recursive(&ws, &copied_ws);
    let copied_world = default_world_path(&copied_ws);
    let copied_manifest = copied_ws.join("Cargo.toml");
    let copied_rep = check_index_compatibility(
        &copied_world,
        Some(&copied_manifest),
        Some(&copied_ws),
        Some(false),
        false,
        Some(&opts.cargo_cfg),
        false,
    );
    assert!(
        matches!(
            copied_rep.status,
            IndexCompatibility::Stale(StaleReason::WorkspaceRootChanged { .. })
        ),
        "copied workspace must be detected as WorkspaceRootChanged: {copied_rep:?}"
    );
    assert!(
        !is_world_fresh_for_config(
            &copied_world,
            &copied_manifest,
            false,
            false,
            &opts.cargo_cfg
        ),
        "is_world_fresh_for_config must reject copied workspace"
    );
    assert!(
        matches!(
            check_world_identity(
                &copied_world,
                &copied_manifest,
                false,
                false,
                &opts.cargo_cfg
            ),
            WorldIdentityCheck::Incompatible { .. }
        ),
        "check_world_identity must reject copied workspace"
    );

    // 4. Missing manifest (`None, None` or deleted `Cargo.toml`) -> `Unverifiable(MissingManifest)`, NEVER `Fresh`!
    let none_rep = check_index_compatibility(
        &world_path,
        None,
        None,
        Some(false),
        false,
        Some(&opts.cargo_cfg),
        false,
    );
    assert_eq!(
        none_rep.status,
        IndexCompatibility::Unverifiable(UnverifiableReason::MissingManifest)
    );
    let missing_manifest_ws = tmp.path().join("deleted_manifest_ws");
    copy_dir_recursive(&ws, &missing_manifest_ws);
    fs::remove_file(missing_manifest_ws.join("Cargo.toml")).unwrap();
    let del_man_rep = check_index_compatibility(
        &default_world_path(&missing_manifest_ws),
        Some(&missing_manifest_ws.join("Cargo.toml")),
        Some(&missing_manifest_ws),
        Some(false),
        false,
        Some(&opts.cargo_cfg),
        false,
    );
    assert_eq!(
        del_man_rep.status,
        IndexCompatibility::Unverifiable(UnverifiableReason::MissingManifest)
    );

    // 5. Missing workspace shard AND missing external CAS shard -> `Incomplete(MissingShard)`.
    let world = MmapWorld::open(&world_path).unwrap();
    let app_cid = world.find_crate_by_name("app").unwrap();
    let ext_cid = world.find_crate_by_name("ext_dep").unwrap();
    let app_shard_path = world.shard_path_for(app_cid).unwrap();
    let ext_shard_path = world.shard_path_for(ext_cid).unwrap();
    let app_shard_backup = fs::read(&app_shard_path).unwrap();
    let ext_shard_backup = fs::read(&ext_shard_path).unwrap();
    drop(world);

    // 5a. Delete workspace shard
    fs::remove_file(&app_shard_path).unwrap();
    for deep in [false, true] {
        let rep = check_index_compatibility(
            &world_path,
            Some(&opts.manifest_path),
            Some(&ws),
            Some(false),
            false,
            Some(&opts.cargo_cfg),
            deep,
        );
        assert!(
            matches!(
                rep.status,
                IndexCompatibility::Incomplete(IncompleteReason::MissingShard { ref crate_name, .. })
                    if crate_name == "app"
            ),
            "deep={deep}: missing workspace shard must report Incomplete(MissingShard): {rep:?}"
        );
    }
    // Truncated shard -> Incomplete(CorruptShard) even in fast stat-only mode.
    fs::write(&app_shard_path, b"short").unwrap();
    let trunc_rep = check_index_compatibility(
        &world_path,
        Some(&opts.manifest_path),
        Some(&ws),
        Some(false),
        false,
        Some(&opts.cargo_cfg),
        false,
    );
    assert!(matches!(
        trunc_rep.status,
        IndexCompatibility::Incomplete(IncompleteReason::CorruptShard { ref crate_name, .. })
            if crate_name == "app"
    ));
    // Full-length garbage shard -> caught by deep verification.
    fs::write(&app_shard_path, vec![0xDEu8; 256]).unwrap();
    let corrupt_rep = check_index_compatibility(
        &world_path,
        Some(&opts.manifest_path),
        Some(&ws),
        Some(false),
        false,
        Some(&opts.cargo_cfg),
        true,
    );
    assert!(matches!(
        corrupt_rep.status,
        IndexCompatibility::Incomplete(IncompleteReason::CorruptShard { ref crate_name, .. })
            if crate_name == "app"
    ));
    fs::write(&app_shard_path, &app_shard_backup).unwrap();

    // 5b. Delete external CAS shard
    fs::remove_file(&ext_shard_path).unwrap();
    for deep in [false, true] {
        let rep = check_index_compatibility(
            &world_path,
            Some(&opts.manifest_path),
            Some(&ws),
            Some(false),
            false,
            Some(&opts.cargo_cfg),
            deep,
        );
        assert!(
            matches!(
                rep.status,
                IndexCompatibility::Incomplete(IncompleteReason::MissingShard { ref crate_name, .. })
                    if crate_name == "ext_dep"
            ),
            "deep={deep}: missing external CAS shard must report Incomplete(MissingShard): {rep:?}"
        );
    }
    fs::write(&ext_shard_path, &ext_shard_backup).unwrap();

    // 6. WorldHeader.semantic_version vs WorldHeader.version inspection distinction!
    let world_data_path = rsym_store::resolve_world_data_path(&world_path);
    let orig_world_bytes = fs::read(&world_data_path).unwrap();
    let hdr_sz = std::mem::size_of::<WorldHeader>();

    // 6a. SemanticVersionMismatch (format_version == 1, semantic_version == 99)
    let mut sem_bytes = orig_world_bytes.clone();
    {
        let h: &mut WorldHeader = bytemuck::from_bytes_mut(&mut sem_bytes[..hdr_sz]);
        h.semantic_version = 99;
    }
    fs::write(&world_data_path, &sem_bytes).unwrap();
    let sem_info = inspect_world_header(&world_path).expect("inspect semantic mismatch");
    assert_eq!(sem_info.format_version, FORMAT_VERSION);
    assert_eq!(sem_info.semantic_version, 99);
    let sem_rep = check_index_compatibility(
        &world_path,
        Some(&opts.manifest_path),
        Some(&ws),
        Some(false),
        false,
        Some(&opts.cargo_cfg),
        false,
    );
    assert_eq!(
        sem_rep.status,
        IndexCompatibility::Incompatible(IncompatibleReason::SemanticVersionMismatch {
            found: 99,
            expected: SEMANTIC_VERSION,
        })
    );
    // MmapWorld::open MUST still open structurally compatible semantic mismatch (for `--fresh allow`)!
    let opened_sem = MmapWorld::open(&world_path).expect("open semantic mismatch world");
    assert_eq!(opened_sem.semantic_version(), 99);
    drop(opened_sem);

    // 6b. BinaryFormatMismatch (format_version == 77)
    let mut fmt_bytes = orig_world_bytes.clone();
    {
        let h: &mut WorldHeader = bytemuck::from_bytes_mut(&mut fmt_bytes[..hdr_sz]);
        h.version = 77;
    }
    fs::write(&world_data_path, &fmt_bytes).unwrap();
    let fmt_rep = check_index_compatibility(
        &world_path,
        Some(&opts.manifest_path),
        Some(&ws),
        Some(false),
        false,
        Some(&opts.cargo_cfg),
        false,
    );
    assert_eq!(
        fmt_rep.status,
        IndexCompatibility::Incompatible(IncompatibleReason::BinaryFormatMismatch {
            found: 77,
            expected: FORMAT_VERSION,
        })
    );
    assert!(MmapWorld::open(&world_path).is_err());

    // Restore valid world and check missing stamp -> Unverifiable(MissingStamp).
    fs::write(&world_data_path, &orig_world_bytes).unwrap();
    fs::remove_file(world_stamp_path(&world_path)).unwrap();
    let no_stamp_rep = check_index_compatibility(
        &world_path,
        Some(&opts.manifest_path),
        Some(&ws),
        Some(false),
        false,
        Some(&opts.cargo_cfg),
        false,
    );
    assert_eq!(
        no_stamp_rep.status,
        IndexCompatibility::Unverifiable(UnverifiableReason::MissingStamp)
    );
}

#[test]
fn config_state_preserves_explicit_cli_across_upgrades_and_honors_rsym_toml_edits() {
    let tmp = TempDirGuard::new("config_state");
    let ws = tmp.path().join("ws");
    write_test_file(
        &ws.join("Cargo.toml"),
        "[package]\nname = \"cfg_demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[features]\ncli_feat = []\ntoml_v1 = []\ntoml_v2 = []\n",
    );
    write_test_file(&ws.join("src/lib.rs"), "pub fn base() {}\n");

    let world_path = default_world_path(&ws);
    let rsym_root = rsym_root_dir_for(&world_path);
    assert_eq!(rsym_root, ws.join(".rsym"));

    // 1. Index with explicit CLI `--features cli_feat` and `allow_proc_macros = true`.
    let cli_cfg = CargoConfig {
        target: None,
        features: vec!["cli_feat".to_owned()],
        no_default_features: false,
        all_features: false,
    };
    let opts = IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: tmp.path().join("global_shards"),
        include_std: false,
        threads: 1,
        allow_proc_macros: true,
        cargo_cfg: cli_cfg.clone(),
    };
    index_workspace_with_config_source(&opts, ConfigIntentSource::ExplicitCli)
        .expect("index with explicit CLI config");

    // Verify `config-state.json` lives at `<ws>/.rsym/` and NEVER persists proc_macros or diagnostics.
    let state_raw = fs::read_to_string(config_state_path(&rsym_root)).expect("read config-state");
    assert!(
        !state_raw.contains("proc_macro") && !state_raw.contains("diagnostics"),
        "config-state.json must NEVER persist proc_macros or diagnostics:\n{state_raw}"
    );
    let loaded = load_workspace_config_state(&rsym_root).expect("load config-state");
    assert_eq!(loaded.schema_version, CONFIG_STATE_VERSION);
    assert_eq!(loaded.source, ConfigIntentSource::ExplicitCli);
    assert_eq!(loaded.cargo_cfg, cli_cfg);
    assert!(!loaded.include_std);

    // 2. Simulate version upgrade (new binary looking at empty `.rsym/f2-s1/`):
    //    `resolve_effective_index_config` inherits ExplicitCli `--features cli_feat` + `include_std = false`!
    let inherited = resolve_effective_index_config(&ws, &rsym_root, None, None, None);
    assert_eq!(inherited.source, ConfigIntentSource::ExplicitCli);
    assert_eq!(inherited.cargo_cfg.features, vec!["cli_feat".to_owned()]);
    assert!(!inherited.include_std);

    // 3. Creating `.rsym.toml` immediately takes effect because `.rsym.toml` sig changed (`None -> Some`).
    write_test_file(
        &ws.join(".rsym.toml"),
        "[cargo]\nfeatures = [\"toml_v1\"]\n",
    );
    let from_toml = resolve_effective_index_config(&ws, &rsym_root, None, None, None);
    assert_eq!(from_toml.source, ConfigIntentSource::ConfigFile);
    assert_eq!(from_toml.cargo_cfg.features, vec!["toml_v1".to_owned()]);

    // 4. Explicit CLI override saved while `.rsym.toml` is at v1 sticks until `.rsym.toml` is edited.
    let override_cfg = CargoConfig {
        features: vec!["cli_feat".to_owned()],
        ..Default::default()
    };
    save_workspace_config_state(
        &ws,
        &rsym_root,
        ConfigIntentSource::ExplicitCli,
        &override_cfg,
        true,
    )
    .unwrap();
    let still_cli = resolve_effective_index_config(&ws, &rsym_root, None, None, None);
    assert_eq!(still_cli.source, ConfigIntentSource::ExplicitCli);
    assert_eq!(still_cli.cargo_cfg.features, vec!["cli_feat".to_owned()]);

    // 5. Editing `.rsym.toml` immediately supersedes the older saved ExplicitCli override!
    std::thread::sleep(Duration::from_millis(20));
    write_test_file(
        &ws.join(".rsym.toml"),
        "[cargo]\nfeatures = [\"toml_v2\", \"cli_feat\"]\n",
    );
    let after_toml_edit = resolve_effective_index_config(&ws, &rsym_root, None, None, None);
    assert_eq!(after_toml_edit.source, ConfigIntentSource::ConfigFile);
    assert_eq!(
        after_toml_edit.cargo_cfg.features,
        vec!["cli_feat".to_owned(), "toml_v2".to_owned()]
    );

    // 6. Explicit CLI flags passed right now always win over live `.rsym.toml`.
    let explicit_now = resolve_effective_index_config(
        &ws,
        &rsym_root,
        Some(&CargoConfig {
            all_features: true,
            ..Default::default()
        }),
        Some(false),
        None,
    );
    assert_eq!(explicit_now.source, ConfigIntentSource::ExplicitCli);
    assert!(explicit_now.cargo_cfg.all_features);
    assert!(!explicit_now.include_std);

    // 7. One-time migration fallback from legacy `plan.json` (mismatched PLAN_VERSION/SEMANTIC_VERSION)
    //    extracts ONLY declarative `cargo_cfg` + `include_std` and NEVER proc-macros.
    fs::remove_file(ws.join(".rsym.toml")).unwrap();
    fs::remove_file(config_state_path(&rsym_root)).unwrap();
    let legacy_plan = ws.join(".rsym/plan.json");
    write_test_file(
        &legacy_plan,
        r#"{
            "plan_version": 7,
            "format_version": 4,
            "semantic_version": 14,
            "include_std": false,
            "allow_proc_macros": true,
            "cargo_cfg": { "target": "x86_64-unknown-linux-gnu", "features": ["cli_feat"], "no_default_features": true, "all_features": false }
        }"#,
    );
    let migrated = resolve_effective_index_config(&ws, &rsym_root, None, None, Some(&legacy_plan));
    assert_eq!(
        migrated.cargo_cfg.target.as_deref(),
        Some("x86_64-unknown-linux-gnu")
    );
    assert_eq!(migrated.cargo_cfg.features, vec!["cli_feat".to_owned()]);
    assert!(migrated.cargo_cfg.no_default_features);
    assert!(!migrated.include_std);

    // 8. Pure default when nothing is present.
    fs::remove_file(&legacy_plan).unwrap();
    let def = resolve_effective_index_config(&ws, &rsym_root, None, None, None);
    assert_eq!(def.source, ConfigIntentSource::Default);
    assert_eq!(def.cargo_cfg, CargoConfig::default());
    assert!(def.include_std);
}

#[test]
fn cache_gc_dry_run_reclaims_old_shards_locks_and_inactive_dirs_while_preserving_active_and_global()
{
    let tmp = TempDirGuard::new("cache_gc");
    let ws = tmp.path().join("ws");
    let ext_dep = tmp.path().join("ext_dep");
    let global_shards = tmp.path().join("global_shards");
    let pm_cache = tmp.path().join("pm_cache");

    write_test_file(
        &ext_dep.join("Cargo.toml"),
        "[package]\nname = \"gc_ext\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    );
    write_test_file(&ext_dep.join("src/lib.rs"), "pub struct GcExt;\n");

    write_test_file(
        &ws.join("Cargo.toml"),
        &format!(
            "[package]\nname = \"gc_app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\ngc_ext = {{ path = \"{}\" }}\n",
            ext_dep.to_string_lossy().replace('\\', "/")
        ),
    );
    write_test_file(
        &ws.join("src/lib.rs"),
        "pub fn make_ext() -> gc_ext::GcExt { gc_ext::GcExt }\n",
    );
    write_test_file(&ws.join(".orvek/keep.txt"), "do-not-touch");

    let world_path = default_world_path(&ws);
    let world_dir = default_world_dir(&ws);
    let rsym_root = rsym_root_dir_for(&world_path);
    let opts = IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: global_shards.clone(),
        include_std: false,
        threads: 1,
        allow_proc_macros: false,
        ..Default::default()
    };
    index_workspace(&opts).expect("index workspace for cache_gc");

    let active_world = MmapWorld::open(&world_path).unwrap();
    let app_shard = active_world
        .shard_path_for(active_world.find_crate_by_name("gc_app").unwrap())
        .unwrap();
    let ext_shard = active_world
        .shard_path_for(active_world.find_crate_by_name("gc_ext").unwrap())
        .unwrap();
    drop(active_world);

    // Populate 30 unreferenced workspace shards + 30 orphan lock files (on top of the 1 unlocked
    // build lock created during `index_workspace`).
    let ws_shards_dir = world_dir.join("shards");
    let ws_locks_dir = ws_shards_dir.join(".locks");
    fs::create_dir_all(&ws_locks_dir).unwrap();
    let initial_ws_locks = fs::read_dir(&ws_locks_dir)
        .unwrap()
        .flatten()
        .filter(|e| e.file_name().to_str().is_some_and(|n| n.ends_with(".lock")))
        .count();
    for i in 0..30usize {
        fs::write(
            ws_shards_dir.join(format!("deadbeef{i:056x}.ridx")),
            vec![0xAAu8; 256],
        )
        .unwrap();
        fs::write(ws_locks_dir.join(format!("deadbeef{i:056x}.lock")), b"").unwrap();
    }
    // Also hold one active advisory lock that GC must NEVER unlink.
    let _held_lock = CasFileLock::acquire(&ws_locks_dir, "active_writer").unwrap();

    // Populate an inactive version directory (`f4-s14`), legacy root file,
    // unreferenced global CAS shards, and `pm-cache` files.
    write_test_file(&rsym_root.join("f4-s14/world.ridx"), "old-world-bytes");
    write_test_file(&rsym_root.join("plan.json"), "{\"legacy\":true}");
    for i in 0..5usize {
        fs::write(
            global_shards.join(format!("cafebabe{i:056x}.ridx")),
            vec![0xBBu8; 512],
        )
        .unwrap();
    }
    fs::create_dir_all(&pm_cache).unwrap();
    fs::write(pm_cache.join("pm1.rs"), vec![0xCCu8; 300]).unwrap();
    fs::write(pm_cache.join("pm2.rs"), vec![0xDDu8; 300]).unwrap();

    // 1. Inspect cache info + status.
    let info = inspect_cache_info(
        &ws,
        &world_path,
        &global_shards,
        Some(&pm_cache),
        Some(&opts.manifest_path),
        Some(false),
        Some(&opts.cargo_cfg),
    );
    assert_eq!(info.ws_shards_referenced, 1);
    assert_eq!(info.ws_shards_reclaimable, 30);
    assert_eq!(info.ws_shards_reclaimable_bytes, 30 * 256);
    assert_eq!(info.ws_lock_files, initial_ws_locks + 30 + 1); // build lock(s) + 30 orphan + 1 held
    assert_eq!(info.inactive_version_dirs.len(), 1);
    assert_eq!(info.inactive_version_dirs[0].name, "f4-s14");
    assert!(info.legacy_root_bytes > 0);
    assert_eq!(info.global_shards_referenced_by_ws, 1);
    assert_eq!(info.global_shards_total, 6); // 1 active + 5 unreferenced
    assert_eq!(info.pm_cache_files, 2);
    assert_eq!(info.compatibility.status, IndexCompatibility::Fresh);

    let status = inspect_index_status(
        &ws,
        &world_path,
        Some(&opts.manifest_path),
        Some(false),
        false,
        Some(&opts.cargo_cfg),
        false,
    );
    assert_eq!(status.compatibility.status, IndexCompatibility::Fresh);
    assert_eq!(status.compat_dir, "f1-s1");
    assert_eq!(status.crates_total, Some(2));
    assert_eq!(status.ws_crates, Some(1));

    // 2. Dry-run reports exact reclaimable counts without deleting anything on disk!
    let dry_rep = run_cache_gc(
        &world_path,
        &global_shards,
        Some(&pm_cache),
        &GcOptions {
            dry_run: true,
            include_global: false,
            max_bytes: None,
            max_age_secs: None,
            min_age_secs: 0,
        },
    )
    .unwrap();
    assert!(dry_rep.dry_run);
    assert_eq!(dry_rep.ws_shards_removed, 30);
    assert_eq!(dry_rep.ws_shards_bytes_freed, 30 * 256);
    assert_eq!(dry_rep.ws_locks_removed, initial_ws_locks + 30);
    assert_eq!(dry_rep.inactive_dirs_removed, 1);
    assert_eq!(dry_rep.legacy_files_removed, 1);
    assert_eq!(dry_rep.global_shards_removed, 0);
    assert_eq!(dry_rep.pm_cache_removed, 0);
    assert_eq!(dry_rep.protected_active_shards, 2);
    assert!(
        ws_shards_dir
            .join(format!("deadbeef{:056x}.ridx", 0))
            .is_file()
    );
    assert!(rsym_root.join("f4-s14/world.ridx").is_file());

    // 3. Default `min_age_secs = 600` protects freshly-created files.
    let guarded_rep = run_cache_gc(
        &world_path,
        &global_shards,
        Some(&pm_cache),
        &GcOptions::default(),
    )
    .unwrap();
    assert_eq!(guarded_rep.ws_shards_removed, 0);
    assert_eq!(guarded_rep.ws_locks_removed, 0);
    assert_eq!(guarded_rep.inactive_dirs_removed, 0);

    // 4. Real workspace GC (`min_age_secs = 0`, `include_global = false`) reclaims 30 shards +
    //    30 orphan locks + inactive dir + legacy plan.json while keeping active shards, held lock,
    //    `.gitignore`, `CACHEDIR.TAG`, `config-state.json`, global CAS, and `.orvek/`.
    let ws_gc = run_cache_gc(
        &world_path,
        &global_shards,
        Some(&pm_cache),
        &GcOptions {
            dry_run: false,
            include_global: false,
            max_bytes: None,
            max_age_secs: None,
            min_age_secs: 0,
        },
    )
    .unwrap();
    assert_eq!(ws_gc.ws_shards_removed, 30);
    assert_eq!(ws_gc.ws_locks_removed, initial_ws_locks + 30);
    assert_eq!(ws_gc.inactive_dirs_removed, 1);
    assert_eq!(ws_gc.legacy_files_removed, 1);
    assert_eq!(ws_gc.global_shards_removed, 0);
    assert_eq!(ws_gc.pm_cache_removed, 0);

    assert!(
        app_shard.is_file(),
        "active workspace shard must survive GC"
    );
    assert!(ext_shard.is_file(), "active external shard must survive GC");
    assert!(
        ws_locks_dir.join("active_writer.lock").is_file(),
        "held lock file must not be removed"
    );
    assert!(!rsym_root.join("f4-s14").exists());
    assert!(!rsym_root.join("plan.json").exists());
    assert!(rsym_root.join(".gitignore").is_file());
    assert!(rsym_root.join("CACHEDIR.TAG").is_file());
    assert!(rsym_root.join("config-state.json").is_file());
    assert!(
        ws.join(".orvek/keep.txt").is_file(),
        ".orvek/ must never be touched"
    );
    // Shared global CAS and pm-cache must remain untouched when `include_global == false`.
    assert!(
        global_shards
            .join(format!("cafebabe{:056x}.ridx", 0))
            .is_file()
    );
    assert!(pm_cache.join("pm1.rs").is_file());

    // 5. Global GC with `max_bytes` evicts oldest unprotected files while keeping active workspace's
    //    referenced external shard intact!
    let ext_len = fs::metadata(&ext_shard).unwrap().len();
    let cap_gc = run_cache_gc(
        &world_path,
        &global_shards,
        Some(&pm_cache),
        &GcOptions {
            dry_run: false,
            include_global: false,
            max_bytes: Some(ext_len + 1024),
            max_age_secs: None,
            min_age_secs: 0,
        },
    )
    .unwrap();
    assert!(
        cap_gc.global_shards_removed + cap_gc.pm_cache_removed > 0,
        "max_bytes cap must evict excess global cache entries: {cap_gc:?}"
    );
    assert!(
        ext_shard.is_file(),
        "active workspace's referenced global CAS shard must NEVER be evicted!"
    );

    // 6. Full global GC (`include_global: true`) reclaims all remaining unprotected global entries
    //    while STILL protecting the active workspace's external shard.
    let global_gc = run_cache_gc(
        &world_path,
        &global_shards,
        Some(&pm_cache),
        &GcOptions {
            dry_run: false,
            include_global: true,
            max_bytes: None,
            max_age_secs: None,
            min_age_secs: 0,
        },
    )
    .unwrap();
    assert_eq!(
        cap_gc.global_shards_removed + global_gc.global_shards_removed,
        5
    );
    assert_eq!(cap_gc.pm_cache_removed + global_gc.pm_cache_removed, 2);
    assert!(
        ext_shard.is_file(),
        "active external shard must survive full global GC"
    );
    assert_eq!(
        check_index_compatibility(
            &world_path,
            Some(&opts.manifest_path),
            Some(&ws),
            Some(false),
            false,
            Some(&opts.cargo_cfg),
            true,
        )
        .status,
        IndexCompatibility::Fresh,
        "active workspace snapshot must remain 100% Fresh after GC"
    );
}

#[test]
fn compat_covers_symlink_rust_project_stamp_reasons_and_cargo_v2_out_dir() {
    let tmp = TempDirGuard::new("compat_edge_cases");

    // 1. rust-project.json workspace: Fresh, symlinked root -> Fresh, copied -> WorkspaceRootChanged,
    //    deleted rust-project.json -> Unverifiable(MissingManifest).
    let rp_ws = tmp.path().join("rp_ws");
    write_test_file(&rp_ws.join("src/lib.rs"), "pub struct RpItem;\n");
    write_test_file(
        &rp_ws.join("rust-project.json"),
        r#"{
            "crates": [{
                "display_name": "rp_demo",
                "root_module": "src/lib.rs",
                "edition": "2021",
                "deps": []
            }]
        }"#,
    );
    let rp_world = default_world_path(&rp_ws);
    let rp_manifest = rp_ws.join("rust-project.json");
    let rp_opts = IndexOptions {
        manifest_path: rp_manifest.clone(),
        world_path: rp_world.clone(),
        shards_dir: tmp.path().join("global_shards"),
        include_std: false,
        threads: 1,
        allow_proc_macros: false,
        ..Default::default()
    };
    index_workspace(&rp_opts).expect("index rust-project.json");
    assert_eq!(
        check_index_compatibility(
            &rp_world,
            Some(&rp_manifest),
            Some(&rp_ws),
            Some(false),
            false,
            Some(&rp_opts.cargo_cfg),
            true,
        )
        .status,
        IndexCompatibility::Fresh
    );

    #[cfg(unix)]
    {
        let link_ws = tmp.path().join("rp_ws_symlink");
        std::os::unix::fs::symlink(&rp_ws, &link_ws).unwrap();
        assert_eq!(
            check_index_compatibility(
                &default_world_path(&link_ws),
                Some(&link_ws.join("rust-project.json")),
                Some(&link_ws),
                Some(false),
                false,
                Some(&rp_opts.cargo_cfg),
                false,
            )
            .status,
            IndexCompatibility::Fresh,
            "symlink pointing to the same workspace root must remain Fresh"
        );
    }

    let rp_copy = tmp.path().join("rp_ws_copy");
    copy_dir_recursive(&rp_ws, &rp_copy);
    assert!(matches!(
        check_index_compatibility(
            &default_world_path(&rp_copy),
            Some(&rp_copy.join("rust-project.json")),
            Some(&rp_copy),
            Some(false),
            false,
            Some(&rp_opts.cargo_cfg),
            false,
        )
        .status,
        IndexCompatibility::Stale(StaleReason::WorkspaceRootChanged { .. })
    ));

    // 2. Verify all remaining Stale / Incompatible stamp classifications deterministically.
    let stamp_p = world_stamp_path(&rp_world);
    let orig_stamp = fs::read_to_string(&stamp_p).unwrap();
    let mut lines = orig_stamp.lines();
    let hdr = lines.next().unwrap();
    let rest: String = lines.map(|l| format!("{l}\n")).collect();
    let parts: Vec<&str> = hdr.split_whitespace().collect();

    // Legacy RSYM_STAMP_V4 -> Incompatible(StampVersionMismatch)
    let mut v4_parts = parts.clone();
    v4_parts[0] = "RSYM_STAMP_V4";
    fs::write(&stamp_p, format!("{}\n{rest}", v4_parts.join(" "))).unwrap();
    assert_eq!(
        check_index_compatibility(
            &rp_world,
            Some(&rp_manifest),
            Some(&rp_ws),
            Some(false),
            false,
            Some(&rp_opts.cargo_cfg),
            false,
        )
        .status,
        IndexCompatibility::Incompatible(IncompatibleReason::StampVersionMismatch)
    );

    // Toolchain mismatch -> Stale(ToolchainChanged)
    let mut tc_parts = parts.clone();
    tc_parts[9] = "0000000000000000";
    fs::write(&stamp_p, format!("{}\n{rest}", tc_parts.join(" "))).unwrap();
    assert_eq!(
        check_index_compatibility(
            &rp_world,
            Some(&rp_manifest),
            Some(&rp_ws),
            Some(false),
            false,
            Some(&rp_opts.cargo_cfg),
            false,
        )
        .status,
        IndexCompatibility::Stale(StaleReason::ToolchainChanged)
    );

    // World sig mismatch -> Stale(SnapshotMismatch)
    let mut sig_parts = parts.clone();
    sig_parts[5] = "999999999";
    fs::write(&stamp_p, format!("{}\n{rest}", sig_parts.join(" "))).unwrap();
    assert_eq!(
        check_index_compatibility(
            &rp_world,
            Some(&rp_manifest),
            Some(&rp_ws),
            Some(false),
            false,
            Some(&rp_opts.cargo_cfg),
            false,
        )
        .status,
        IndexCompatibility::Stale(StaleReason::SnapshotMismatch)
    );

    // Truncated stamp without END -> Stale(IncompletePublication)
    fs::write(&stamp_p, format!("{hdr}\n")).unwrap();
    assert_eq!(
        check_index_compatibility(
            &rp_world,
            Some(&rp_manifest),
            Some(&rp_ws),
            Some(false),
            false,
            Some(&rp_opts.cargo_cfg),
            false,
        )
        .status,
        IndexCompatibility::Stale(StaleReason::IncompletePublication)
    );

    // Restore stamp and check CargoConfigChanged (requesting include_std=true / require_proc_macros=true / features)
    fs::write(&stamp_p, &orig_stamp).unwrap();
    assert_eq!(
        check_index_compatibility(
            &rp_world,
            Some(&rp_manifest),
            Some(&rp_ws),
            Some(true),
            false,
            Some(&rp_opts.cargo_cfg),
            false,
        )
        .status,
        IndexCompatibility::Stale(StaleReason::CargoConfigChanged)
    );
    assert_eq!(
        check_index_compatibility(
            &rp_world,
            Some(&rp_manifest),
            Some(&rp_ws),
            Some(false),
            true,
            Some(&rp_opts.cargo_cfg),
            false,
        )
        .status,
        IndexCompatibility::Stale(StaleReason::CargoConfigChanged)
    );

    // Source file edit -> Stale(SourceChanged)
    std::thread::sleep(Duration::from_millis(20));
    write_test_file(&rp_ws.join("src/lib.rs"), "pub struct RpItemEdited;\n");
    assert_eq!(
        check_index_compatibility(
            &rp_world,
            Some(&rp_manifest),
            Some(&rp_ws),
            Some(false),
            false,
            Some(&rp_opts.cargo_cfg),
            false,
        )
        .status,
        IndexCompatibility::Stale(StaleReason::SourceChanged)
    );

    // 3. Cargo 1.100+ v2 OUT_DIR layout (`target/debug/build/<pkg>/<hash>/out` + `run/`)
    //    moving to a new `<hash2>` under the same `<pkg>` directory triggers GeneratedFileChanged!
    let v2_ws = tmp.path().join("v2_out_ws");
    write_test_file(
        &v2_ws.join("Cargo.toml"),
        "[package]\nname = \"v2_demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    );
    write_test_file(
        &v2_ws.join("src/lib.rs"),
        "include!(concat!(env!(\"OUT_DIR\"), \"/gen.rs\"));\n",
    );
    let h1_root = v2_ws.join("target/debug/build/v2_demo/1111111111111111");
    fs::create_dir_all(h1_root.join("run")).unwrap();
    write_test_file(&h1_root.join("out/gen.rs"), "pub struct V2First;\n");

    let v2_world = default_world_path(&v2_ws);
    let v2_opts = IndexOptions {
        manifest_path: v2_ws.join("Cargo.toml"),
        world_path: v2_world.clone(),
        shards_dir: tmp.path().join("global_shards"),
        include_std: false,
        threads: 1,
        allow_proc_macros: false,
        ..Default::default()
    };
    index_workspace(&v2_opts).unwrap();
    let w1 = MmapWorld::open(&v2_world).unwrap();
    assert!(!w1.lookup_exact_symbol("V2First").is_empty());
    let first_hash = w1.crates()[0].crate_blake3;
    drop(w1);

    // Create a second `<hash2>` inside existing `target/debug/build/v2_demo/`.
    std::thread::sleep(Duration::from_millis(25));
    let h2_root = v2_ws.join("target/debug/build/v2_demo/2222222222222222");
    fs::create_dir_all(h2_root.join("run")).unwrap();
    write_test_file(&h2_root.join("out/gen.rs"), "pub struct V2Second;\n");
    assert_eq!(
        check_index_compatibility(
            &v2_world,
            Some(&v2_opts.manifest_path),
            Some(&v2_ws),
            Some(false),
            false,
            Some(&v2_opts.cargo_cfg),
            false,
        )
        .status,
        IndexCompatibility::Stale(StaleReason::GeneratedFileChanged)
    );
    refresh_workspace_incremental(&v2_opts).unwrap();
    let w2 = MmapWorld::open(&v2_world).unwrap();
    assert!(!w2.lookup_exact_symbol("V2Second").is_empty());
    assert!(w2.lookup_exact_symbol("V2First").is_empty());
    assert_ne!(w2.crates()[0].crate_blake3, first_hash);
}

#[test]
fn copied_workspace_and_semantic_mismatch_reject_incremental_fast_path_and_rebuild() {
    let tmp = TempDirGuard::new("copied_ws_refresh");
    let orig_ws = tmp.path().join("orig_ws");
    write_test_file(
        &orig_ws.join("Cargo.toml"),
        "[package]\nname = \"copy_demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    );
    write_test_file(
        &orig_ws.join("src/lib.rs"),
        "pub fn orig_fn() -> u32 { 7 }\n",
    );

    let orig_world = default_world_path(&orig_ws);
    let orig_opts = IndexOptions {
        manifest_path: orig_ws.join("Cargo.toml"),
        world_path: orig_world.clone(),
        shards_dir: tmp.path().join("global_shards"),
        include_std: false,
        threads: 1,
        allow_proc_macros: false,
        ..Default::default()
    };
    index_workspace(&orig_opts).expect("index orig_ws");

    // Simulate `cp -a` / snapshot copy of workspace + `.rsym/` where `plan.world_sig` still
    // matches `copied_world` while `orig_ws` remains intact on disk.
    let copied_ws = tmp.path().join("copied_ws");
    copy_dir_recursive(&orig_ws, &copied_ws);
    let copied_world = default_world_path(&copied_ws);
    let copied_sig = world_file_sig(&copied_world).expect("copied world sig");
    let mut copied_plan = IndexPlan::load(&copied_world).expect("load copied plan");
    copied_plan.world_sig = copied_sig;
    copied_plan
        .save(&copied_world)
        .expect("sync copied plan world_sig");

    let copied_opts = IndexOptions {
        manifest_path: copied_ws.join("Cargo.toml"),
        world_path: copied_world.clone(),
        shards_dir: tmp.path().join("global_shards"),
        include_std: false,
        threads: 1,
        allow_proc_macros: false,
        ..Default::default()
    };

    // Incremental fast path MUST reject copied workspace instead of reusing `orig_ws`'s plan!
    let fast_res = try_refresh_workspace_incremental_fast_only_with_reason(&copied_opts).unwrap();
    assert_eq!(
        fast_res.err(),
        Some(IncrementalFallbackReason::ManifestChanged),
        "copied workspace must reject incremental fast path"
    );

    // Full `refresh_workspace_incremental` must rebuild and point `world.workspace_root()` to `copied_ws`.
    let rebuilt = refresh_workspace_incremental(&copied_opts).expect("rebuild copied_ws");
    assert!(
        !rebuilt.incremental,
        "copied workspace must trigger full rebuild"
    );
    let w_copied = MmapWorld::open(&copied_world).unwrap();
    assert_eq!(
        canonicalize_clean(Path::new(w_copied.workspace_root())),
        canonicalize_clean(&copied_ws)
    );
    drop(w_copied);
    assert_eq!(
        check_index_compatibility(
            &copied_world,
            Some(&copied_opts.manifest_path),
            Some(&copied_ws),
            Some(false),
            false,
            Some(&copied_opts.cargo_cfg),
            true,
        )
        .status,
        IndexCompatibility::Fresh
    );

    // Semantic version mismatch in `world.ridx` must ALSO reject incremental fast path & rebuild to s1.
    let copied_data_path = rsym_store::resolve_world_data_path(&copied_world);
    let mut world_bytes = fs::read(&copied_data_path).unwrap();
    let hdr_sz = std::mem::size_of::<WorldHeader>();
    {
        let h: &mut WorldHeader = bytemuck::from_bytes_mut(&mut world_bytes[..hdr_sz]);
        h.semantic_version = SEMANTIC_VERSION + 5;
    }
    fs::write(&copied_data_path, &world_bytes).unwrap();
    let mut sem_plan = IndexPlan::load(&copied_world).unwrap();
    sem_plan.world_sig = world_file_sig(&copied_world).unwrap();
    sem_plan.save(&copied_world).unwrap();

    let sem_fast = try_refresh_workspace_incremental_fast_only_with_reason(&copied_opts).unwrap();
    assert_eq!(
        sem_fast.err(),
        Some(IncrementalFallbackReason::ConfigOrToolchainChanged)
    );
    let sem_rebuilt = refresh_workspace_incremental(&copied_opts).unwrap();
    assert!(!sem_rebuilt.incremental);
    assert_eq!(
        MmapWorld::open(&copied_world).unwrap().semantic_version(),
        SEMANTIC_VERSION
    );
}

#[test]
fn macro_nested_include_two_arg_env_and_preexisting_build_dirs_invalidate_cleanly() {
    let tmp = TempDirGuard::new("nested_include_prebuild");

    // 1. Classic Cargo build dir `<pkg>-<hash>` already exists WITHOUT `out/`, plus `include!()`
    //    nested inside `macro_rules!` using 2-arg `env!("OUT_DIR", "msg")` AND missing relative include.
    let ws1 = tmp.path().join("classic_pre");
    write_test_file(
        &ws1.join("Cargo.toml"),
        "[package]\nname = \"classic_pre\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    );
    write_test_file(
        &ws1.join("src/lib.rs"),
        r#"
        macro_rules! load_generated {
            () => {
                include!(concat!(env!("OUT_DIR", "OUT_DIR must be set"), "/gen.rs"));
                include!("delayed_rel.rs");
            };
        }
        load_generated!();
        pub fn anchor() {}
        "#,
    );
    let pre_classic_hash = ws1.join("target/debug/build/classic_pre-12345678");
    fs::create_dir_all(&pre_classic_hash).unwrap();

    let world1 = default_world_path(&ws1);
    let opts1 = IndexOptions {
        manifest_path: ws1.join("Cargo.toml"),
        world_path: world1.clone(),
        shards_dir: tmp.path().join("global_shards"),
        include_std: false,
        threads: 1,
        allow_proc_macros: false,
        ..Default::default()
    };
    index_workspace(&opts1).expect("index with pre-existing classic build hash dir");
    assert_eq!(
        check_index_compatibility(
            &world1,
            Some(&opts1.manifest_path),
            Some(&ws1),
            Some(false),
            false,
            Some(&opts1.cargo_cfg),
            false,
        )
        .status,
        IndexCompatibility::Fresh
    );

    // Creating `out/gen.rs` inside the pre-existing `<pkg>-<hash>` dir (without modifying
    // `target/debug/build` mtime) MUST invalidate!
    std::thread::sleep(Duration::from_millis(25));
    write_test_file(
        &pre_classic_hash.join("out/gen.rs"),
        "pub struct ClassicDelayedGen;\n",
    );
    assert_eq!(
        check_index_compatibility(
            &world1,
            Some(&opts1.manifest_path),
            Some(&ws1),
            Some(false),
            false,
            Some(&opts1.cargo_cfg),
            false,
        )
        .status,
        IndexCompatibility::Stale(StaleReason::GeneratedFileChanged)
    );
    refresh_workspace_incremental(&opts1).unwrap();
    assert!(
        !MmapWorld::open(&world1)
            .unwrap()
            .lookup_exact_symbol("ClassicDelayedGen")
            .is_empty()
    );

    // Creating the missing relative file referenced inside `macro_rules!` MUST also invalidate & index!
    std::thread::sleep(Duration::from_millis(25));
    write_test_file(
        &ws1.join("delayed_rel.rs"),
        "pub struct DelayedRelFromMacro;\n",
    );
    assert_eq!(
        check_index_compatibility(
            &world1,
            Some(&opts1.manifest_path),
            Some(&ws1),
            Some(false),
            false,
            Some(&opts1.cargo_cfg),
            false,
        )
        .status,
        IndexCompatibility::Stale(StaleReason::GeneratedFileChanged)
    );
    refresh_workspace_incremental(&opts1).unwrap();
    assert!(
        !MmapWorld::open(&world1)
            .unwrap()
            .lookup_exact_symbol("DelayedRelFromMacro")
            .is_empty()
    );

    // 2. Cargo 1.100+ v2 `<build>/<pkg>/<hash>` already exists WITHOUT `out/` or `run/`.
    let ws2 = tmp.path().join("v2_pre");
    write_test_file(
        &ws2.join("Cargo.toml"),
        "[package]\nname = \"v2_pre\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    );
    write_test_file(
        &ws2.join("src/lib.rs"),
        "include!(concat!(env!(\"OUT_DIR\"), \"/gen.rs\"));\n",
    );
    let pre_v2_hash = ws2.join("target/debug/build/v2_pre/aaaa1111bbbb2222");
    fs::create_dir_all(&pre_v2_hash).unwrap();

    let world2 = default_world_path(&ws2);
    let opts2 = IndexOptions {
        manifest_path: ws2.join("Cargo.toml"),
        world_path: world2.clone(),
        shards_dir: tmp.path().join("global_shards"),
        include_std: false,
        threads: 1,
        allow_proc_macros: false,
        ..Default::default()
    };
    index_workspace(&opts2).expect("index with pre-existing v2 hash dir");

    std::thread::sleep(Duration::from_millis(25));
    fs::create_dir_all(pre_v2_hash.join("run")).unwrap();
    write_test_file(
        &pre_v2_hash.join("out/gen.rs"),
        "pub struct V2DelayedGen;\n",
    );
    assert_eq!(
        check_index_compatibility(
            &world2,
            Some(&opts2.manifest_path),
            Some(&ws2),
            Some(false),
            false,
            Some(&opts2.cargo_cfg),
            false,
        )
        .status,
        IndexCompatibility::Stale(StaleReason::GeneratedFileChanged)
    );
    refresh_workspace_incremental(&opts2).unwrap();
    assert!(
        !MmapWorld::open(&world2)
            .unwrap()
            .lookup_exact_symbol("V2DelayedGen")
            .is_empty()
    );
}

#[test]
fn compat_pointer_snapshot_corrupt_stamp_manifest_mismatch_config_nostd_and_gc_safety() {
    let tmp = TempDirGuard::new("edge_safety");
    let ws = tmp.path().join("ws");
    let other_ws = tmp.path().join("other_ws");
    let global_shards = tmp.path().join("global_shards");
    let pm_cache = tmp.path().join("pm_cache");

    write_test_file(
        &ws.join("Cargo.toml"),
        "[package]\nname = \"edge_app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    );
    write_test_file(&ws.join("src/lib.rs"), "pub fn edge_fn() {}\n");
    write_test_file(
        &other_ws.join("Cargo.toml"),
        "[package]\nname = \"other_app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    );
    write_test_file(&other_ws.join("src/lib.rs"), "pub fn other_fn() {}\n");

    let world_path = default_world_path(&ws);
    let rsym_root = rsym_root_dir_for(&world_path);
    let opts = IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: global_shards.clone(),
        include_std: false,
        threads: 1,
        allow_proc_macros: false,
        ..Default::default()
    };
    index_workspace(&opts).unwrap();

    // 1. `index_workspace` with `include_std = false` + default CargoConfig must preserve
    //    `include_std = false` as `ExplicitCli` across upgrades!
    let saved_state = load_workspace_config_state(&rsym_root).expect("saved config state");
    assert_eq!(saved_state.source, ConfigIntentSource::ExplicitCli);
    assert!(!saved_state.include_std);
    let resolved = resolve_effective_index_config(&ws, &rsym_root, None, None, None);
    assert_eq!(resolved.source, ConfigIntentSource::ExplicitCli);
    assert!(!resolved.include_std);

    // 2. Mismatched `expected_manifest` paired with matching `expected_ws_root` must still reject!
    let mismatched = check_index_compatibility(
        &world_path,
        Some(&other_ws.join("Cargo.toml")),
        Some(&ws),
        Some(false),
        false,
        Some(&opts.cargo_cfg),
        false,
    );
    assert!(
        matches!(
            mismatched.status,
            IndexCompatibility::Stale(StaleReason::WorkspaceRootChanged { .. })
        ),
        "manifest from another workspace must not pass compatibility: {mismatched:?}"
    );

    // 3. Garbage/partial stamp header reports IncompletePublication (NOT StampVersionMismatch).
    let stamp_p = world_stamp_path(&world_path);
    let orig_stamp = fs::read_to_string(&stamp_p).unwrap();
    fs::write(&stamp_p, "CORRUPT_PARTIAL_HEADER\n").unwrap();
    assert_eq!(
        check_index_compatibility(
            &world_path,
            Some(&opts.manifest_path),
            Some(&ws),
            Some(false),
            false,
            Some(&opts.cargo_cfg),
            false,
        )
        .status,
        IndexCompatibility::Stale(StaleReason::IncompletePublication)
    );
    fs::write(&stamp_p, &orig_stamp).unwrap();

    // 4. Windows pointer-indirected `world.ridx` works cleanly with `check_index_compatibility`
    //    and `run_cache_gc` protects all shards referenced by the pointer snapshot!
    let snap_name = "world.999.1.snap.ridx";
    let snap_path = default_world_dir(&ws).join(snap_name);
    let existing_data_path = rsym_store::resolve_world_data_path(&world_path);
    fs::rename(&existing_data_path, &snap_path).unwrap();
    fs::write(&world_path, format!("RSYM_PTR\n{snap_name}\n")).unwrap();
    let ptr_sig = world_file_sig(&world_path).expect("pointer world sig");
    let mut ptr_lines = orig_stamp.lines();
    let hdr_parts: Vec<&str> = ptr_lines.next().unwrap().split_whitespace().collect();
    let rest: String = ptr_lines.map(|l| format!("{l}\n")).collect();
    let ptr_hdr = format!(
        "{} {} {} {} {} {} {} {} {} {}",
        hdr_parts[0],
        hdr_parts[1],
        hdr_parts[2],
        hdr_parts[3],
        hdr_parts[4],
        ptr_sig.0,
        ptr_sig.1,
        ptr_sig.2,
        hdr_parts[8],
        hdr_parts[9]
    );
    fs::write(&stamp_p, format!("{ptr_hdr}\n{rest}")).unwrap();

    assert_eq!(
        check_index_compatibility(
            &world_path,
            Some(&opts.manifest_path),
            Some(&ws),
            Some(false),
            false,
            Some(&opts.cargo_cfg),
            true,
        )
        .status,
        IndexCompatibility::Fresh
    );

    let active_ws_shard = MmapWorld::open(&world_path)
        .unwrap()
        .shard_path_for(0)
        .unwrap();
    // Add an orphan `.tmp` in ws_shards_dir, a held lock inside inactive `f4-s14`,
    // and an unrelated file inside `pm_cache`.
    let ws_shards_dir = default_world_dir(&ws).join("shards");
    fs::write(ws_shards_dir.join("orphan.tmp"), vec![0x11u8; 128]).unwrap();
    let info = inspect_cache_info(
        &ws,
        &world_path,
        &global_shards,
        Some(&pm_cache),
        Some(&opts.manifest_path),
        Some(false),
        Some(&opts.cargo_cfg),
    );
    assert!(
        info.ws_shards_reclaimable_bytes <= info.ws_shards_bytes,
        "reclaimable bytes ({}) must not exceed total ws_shards_bytes ({})",
        info.ws_shards_reclaimable_bytes,
        info.ws_shards_bytes
    );

    let held_inactive_dir = rsym_root.join("f4-s14");
    write_test_file(&held_inactive_dir.join("world.ridx"), "old");
    let _held_inactive_lock = CasFileLock::acquire(&held_inactive_dir, "index").unwrap();

    fs::create_dir_all(&pm_cache).unwrap();
    fs::write(pm_cache.join("cached.rs"), b"pub fn a() {}").unwrap();
    fs::write(pm_cache.join("CACHEDIR.TAG"), b"Signature: ...").unwrap();

    let gc_rep = run_cache_gc(
        &world_path,
        &global_shards,
        Some(&pm_cache),
        &GcOptions {
            dry_run: false,
            include_global: true,
            max_bytes: None,
            max_age_secs: None,
            min_age_secs: 0,
        },
    )
    .unwrap();
    assert!(
        active_ws_shard.is_file(),
        "GC must protect shards referenced by Windows pointer world snapshot"
    );
    assert!(
        held_inactive_dir.is_dir(),
        "GC must NOT remove inactive version dir whose index.lock is held"
    );
    assert_eq!(gc_rep.inactive_dirs_removed, 0);
    assert!(!pm_cache.join("cached.rs").exists());
    assert!(
        pm_cache.join("CACHEDIR.TAG").is_file(),
        "GC must NOT remove unrelated non-.rs/.tmp files in pm_cache"
    );

    // 5. Non-`.rsym` custom world dir must NEVER delete sibling `f0-s1` user directories.
    let custom_dir = tmp.path().join("custom_out");
    let custom_world = custom_dir.join("world.ridx");
    fs::create_dir_all(custom_dir.join("f0-s1")).unwrap();
    write_test_file(&custom_dir.join("f0-s1/user.txt"), "important");
    let custom_gc = run_cache_gc(
        &custom_world,
        &global_shards,
        Some(&pm_cache),
        &GcOptions {
            dry_run: false,
            include_global: false,
            max_bytes: None,
            max_age_secs: None,
            min_age_secs: 0,
        },
    )
    .unwrap();
    assert_eq!(custom_gc.inactive_dirs_removed, 0);
    assert!(
        custom_dir.join("f0-s1/user.txt").is_file(),
        "GC must NOT delete f*-s* dirs outside a `.rsym` root"
    );
}

#[test]
fn compat_concurrent_writer_churn_never_false_reports_corrupt_or_missing_shard() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    let tmp = TempDirGuard::new("compat_churn");
    let ws = tmp.path().join("ws");
    write_test_file(
        &ws.join("Cargo.toml"),
        "[package]\nname = \"churn_demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    );
    write_test_file(&ws.join("src/lib.rs"), "pub fn v0() -> u32 { 0 }\n");

    let world_path = default_world_path(&ws);
    let opts = IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: tmp.path().join("global_shards"),
        include_std: false,
        threads: 1,
        allow_proc_macros: false,
        ..Default::default()
    };
    index_workspace(&opts).unwrap();

    // Continuously republish `world.ridx` + `world.ridx.stamp` with alternating valid snapshots
    // while another thread checks `check_index_compatibility` in a tight loop.
    let snap_a = fs::read(rsym_store::resolve_world_data_path(&world_path)).unwrap();
    let stamp_p = world_stamp_path(&world_path);
    let stamp_orig = fs::read_to_string(&stamp_p).unwrap();
    let mut lines = stamp_orig.lines();
    let hdr_parts: Vec<String> = lines
        .next()
        .unwrap()
        .split_whitespace()
        .map(str::to_owned)
        .collect();
    let rest: String = lines.map(|l| format!("{l}\n")).collect();

    let stop = Arc::new(AtomicBool::new(false));
    let stop_w = Arc::clone(&stop);
    let wp_w = world_path.clone();
    let sp_w = stamp_p.clone();
    let writer = std::thread::spawn(move || {
        let mut iter = 0u64;
        while !stop_w.load(Ordering::Relaxed) {
            iter += 1;
            let tmp_w = wp_w.with_extension(format!("churn.{iter}.tmp"));
            // Flip mtime/bytes slightly? Keep valid `world.ridx` bytes; touching mtime via atomic
            // rewrite changes `world_file_sig` cleanly on every publish.
            let _ = fs::write(&tmp_w, &snap_a);
            let _ = rsym_store::publish_world_atomic(&tmp_w, &wp_w);
            if let Some((wlen, wsec, wnsec)) = world_file_sig(&wp_w) {
                let hdr = format!(
                    "{} {} {} {} {} {wlen} {wsec} {wnsec} {} {}",
                    hdr_parts[0],
                    hdr_parts[1],
                    hdr_parts[2],
                    hdr_parts[3],
                    hdr_parts[4],
                    hdr_parts[8],
                    hdr_parts[9]
                );
                let tmp_s = sp_w.with_extension(format!("stamp.{iter}.tmp"));
                let _ = fs::write(&tmp_s, format!("{hdr}\n{rest}"));
                let _ = rsym_store::atomic_replace_file(&tmp_s, &sp_w);
            }
            if iter >= 120 {
                break;
            }
        }
    });

    let mut saw_any = 0usize;
    for _ in 0..200 {
        let rep = check_index_compatibility(
            &world_path,
            Some(&opts.manifest_path),
            Some(&ws),
            Some(false),
            false,
            Some(&opts.cargo_cfg),
            false,
        );
        saw_any += 1;
        // During legitimate alternating publish of valid `world.ridx` + `stamp`, we may see
        // `Fresh`, `ConcurrentWriteChurn`, or momentary `SnapshotMismatch` (only if the writer
        // finished replacing `world.ridx` BEFORE we read `cur_sig` and hadn't written the new
        // `stamp` yet), but NEVER `Incompatible`, `Missing`, `MissingShard`, or `CorruptShard`!
        assert!(
            matches!(
                rep.status,
                IndexCompatibility::Fresh
                    | IndexCompatibility::Unverifiable(UnverifiableReason::ConcurrentWriteChurn)
                    | IndexCompatibility::Stale(StaleReason::SnapshotMismatch)
            ),
            "unexpected status under concurrent valid republication: {rep:?}"
        );
    }
    stop.store(true, Ordering::Relaxed);
    writer.join().unwrap();
    assert!(saw_any > 0);
}

#[test]
fn run_workspace_orphan_gc_refuses_custom_world_outside_rsym_compat_dir() {
    let tmp = TempDirGuard::new("orphan_gc_custom_world_guard");

    // Case 1: Custom `--world /shared/dir/world.ridx` outside `.rsym/f*-s*/`
    let shared_dir = tmp.path().join("shared_dir");
    let shared_shards = shared_dir.join("shards");
    let shared_locks = shared_shards.join(".locks");
    fs::create_dir_all(&shared_locks).unwrap();
    let custom_world = shared_dir.join("world.ridx");
    let sibling_ridx = shared_shards.join("other_project_shard.ridx");
    let sibling_tmp = shared_shards.join("inflight.tmp");
    let sibling_lock = shared_locks.join("stale.lock");
    fs::write(&sibling_ridx, b"shared shard data").unwrap();
    fs::write(&sibling_tmp, b"temp data").unwrap();
    fs::write(&sibling_lock, b"").unwrap();

    let rep1 = run_workspace_orphan_gc(&custom_world, 0).expect("custom world orphan gc");
    assert_eq!(rep1, GcReport::default());
    assert!(sibling_ridx.is_file(), "shared shard must not be deleted");
    assert!(sibling_tmp.is_file(), "shared tmp must not be deleted");
    assert!(sibling_lock.is_file(), "shared lock must not be deleted");

    // Case 2: Parent matches `f1-s1` but grandparent is NOT `.rsym`
    let fake_compat = tmp.path().join("not_rsym").join(compat_dir_name());
    let fake_shards = fake_compat.join("shards");
    fs::create_dir_all(&fake_shards).unwrap();
    let fake_world = fake_compat.join("world.ridx");
    let fake_ridx = fake_shards.join("keep_me.ridx");
    fs::write(&fake_ridx, b"keep").unwrap();

    let rep2 = run_workspace_orphan_gc(&fake_world, 0).expect("non-.rsym compat dir gc");
    assert_eq!(rep2, GcReport::default());
    assert!(
        fake_ridx.is_file(),
        "shard outside .rsym/f*-s*/ must not be deleted"
    );

    // Case 3: Legacy `<ws>/.rsym/world.ridx` without version-isolated `f*-s*` parent
    let legacy_rsym = tmp.path().join("legacy_ws").join(".rsym");
    let legacy_shards = legacy_rsym.join("shards");
    fs::create_dir_all(&legacy_shards).unwrap();
    let legacy_world = legacy_rsym.join("world.ridx");
    let legacy_ridx = legacy_shards.join("legacy.ridx");
    fs::write(&legacy_ridx, b"legacy").unwrap();

    let rep3 = run_workspace_orphan_gc(&legacy_world, 0).expect("legacy .rsym root gc");
    assert_eq!(rep3, GcReport::default());
    assert!(
        legacy_ridx.is_file(),
        "legacy .rsym/shards/ outside f*-s*/ must not be swept by orphan gc"
    );

    // Case 4: Valid `.rsym/f<F>-s<S>/` naming shape WITHOUT an actual `world.ridx` MUST fail closed!
    let missing_world_compat = tmp
        .path()
        .join("missing_world_ws")
        .join(".rsym")
        .join(compat_dir_name());
    let missing_world_shards = missing_world_compat.join("shards");
    fs::create_dir_all(&missing_world_shards).unwrap();
    let missing_world_path = missing_world_compat.join("world.ridx");
    let unverified_ridx = missing_world_shards.join("orphan.ridx");
    fs::write(&unverified_ridx, b"orphan bytes").unwrap();

    let rep4 = run_workspace_orphan_gc(&missing_world_path, 0).expect("missing world gc");
    assert_eq!(rep4, GcReport::default());
    assert!(
        unverified_ridx.is_file(),
        "orphan gc MUST fail closed when world.ridx does not exist"
    );

    // Case 5: Real workspace indexed to a custom `.rsym/f<F>-s<S>/world.ridx` OUTSIDE the workspace
    // (same naming shape, different owner!) MUST fail closed!
    let real_ws = tmp.path().join("real_ws");
    fs::create_dir_all(real_ws.join("src")).unwrap();
    fs::write(
        real_ws.join("Cargo.toml"),
        "[package]\nname = \"gc_owner_demo\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    fs::write(real_ws.join("src/lib.rs"), "pub fn owned() -> u32 { 42 }\n").unwrap();
    let global_shards = tmp.path().join("global_shards");
    let spoofed_compat = tmp
        .path()
        .join("shared_spoof")
        .join(".rsym")
        .join(compat_dir_name());
    let spoofed_world = spoofed_compat.join("world.ridx");
    crate::index_workspace(&crate::IndexOptions {
        manifest_path: real_ws.join("Cargo.toml"),
        world_path: spoofed_world.clone(),
        shards_dir: global_shards.clone(),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        cargo_cfg: crate::CargoConfig::default(),
    })
    .unwrap();
    let spoofed_orphan = spoofed_compat.join("shards").join("other.ridx");
    fs::write(&spoofed_orphan, b"shared sibling shard").unwrap();
    let rep5 = run_workspace_orphan_gc(&spoofed_world, 0).expect("spoofed compat gc");
    assert_eq!(rep5, GcReport::default());
    assert!(
        spoofed_orphan.is_file(),
        "shared dir mimicking .rsym/f*-s*/ with mismatched workspace_root must NEVER be swept"
    );

    // Case 6: Genuine owned `<ws>/.rsym/f<F>-s<S>/world.ridx` sweeps ONLY unreferenced orphans
    // while keeping active referenced shards untouched.
    let owned_world = crate::default_world_path(&real_ws);
    crate::index_workspace(&crate::IndexOptions {
        manifest_path: real_ws.join("Cargo.toml"),
        world_path: owned_world.clone(),
        shards_dir: global_shards,
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        cargo_cfg: crate::CargoConfig::default(),
    })
    .unwrap();
    let owned_shards = owned_world.parent().unwrap().join("shards");
    let orphan_ridx = owned_shards.join("orphan.ridx");
    fs::write(&orphan_ridx, b"orphan bytes").unwrap();

    let rep6 = run_workspace_orphan_gc(&owned_world, 0).expect("owned compat dir gc");
    assert_eq!(rep6.ws_shards_removed, 1);
    assert_eq!(rep6.ws_shards_bytes_freed, 12);
    assert!(rep6.protected_active_shards >= 1);
    assert!(!orphan_ridx.exists());

    // Case 7 (Unix): Isomorphic symlinked `.rsym/f*-s*`, `.rsym`, `shards/`, and `.locks/`
    // directories MUST ALL fail closed and NEVER delete files in symlink targets!
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;

        // 7a: `<ws2>/.rsym/f1-s1` symlinked to `<real_ws>/.rsym/f1-s1` (isomorphic target!)
        let target_orphan = owned_shards.join("target_orphan.ridx");
        fs::write(&target_orphan, b"target-orphan").unwrap();
        let sym_ws = tmp.path().join("sym_ver_ws");
        fs::create_dir_all(sym_ws.join(".rsym")).unwrap();
        let sym_ver = sym_ws.join(".rsym").join(compat_dir_name());
        symlink(owned_world.parent().unwrap(), &sym_ver).unwrap();
        let sym_world = sym_ver.join("world.ridx");
        let rep7a = run_workspace_orphan_gc(&sym_world, 0).expect("symlinked ver dir gc");
        assert_eq!(rep7a, GcReport::default());
        assert!(
            target_orphan.is_file(),
            "isomorphic symlinked .rsym/f*-s* MUST NEVER sweep target shards"
        );
        let _ = fs::remove_file(&target_orphan);

        // 7b: `<real_ws>/.rsym/f1-s1/shards` replaced with symlink to external dir
        let ext_shards = tmp.path().join("ext_shards");
        let ext_locks = ext_shards.join(".locks");
        fs::create_dir_all(&ext_locks).unwrap();
        let ext_ridx = ext_shards.join("external.ridx");
        let ext_lock = ext_locks.join("external.lock");
        fs::write(&ext_ridx, b"ext").unwrap();
        fs::write(&ext_lock, b"").unwrap();
        let backup_shards = owned_world.parent().unwrap().join("shards_backup");
        fs::rename(&owned_shards, &backup_shards).unwrap();
        symlink(&ext_shards, &owned_shards).unwrap();
        let rep7b = run_workspace_orphan_gc(&owned_world, 0).expect("symlinked shards dir gc");
        assert_eq!(rep7b.ws_shards_removed, 0);
        assert_eq!(rep7b.ws_locks_removed, 0);
        assert!(
            ext_ridx.is_file() && ext_lock.is_file(),
            "symlinked shards/ or .locks/ directory MUST NEVER be swept"
        );
        let _ = fs::remove_file(&owned_shards);
        let _ = fs::rename(&backup_shards, &owned_shards);
    }
}
