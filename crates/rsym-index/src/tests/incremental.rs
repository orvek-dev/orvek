use rsym_store::SHARD_KIND_WORKSPACE;

use super::*;
use crate::*;

#[test]
fn degraded_no_deps_verified_member_edges_and_non_overwrite() {
    let tmp = TempDirGuard::new("degraded_no_deps_edges");
    let ws = tmp.path().join("ws");
    for d in [
        "app/src",
        "app/tests",
        "my-helper/src",
        "ren-dep/src",
        "ws-inh/src",
        "opt-off/src",
        "opt-on/src",
        "dev-dep/src",
        "build-dep/src",
        "target-dep-on/src",
        "target-dep-off/src",
        "mid/src",
        "leaf/src",
        "excluded/src",
    ] {
        fs::create_dir_all(ws.join(d)).unwrap();
    }
    fs::write(
        ws.join("Cargo.toml"),
        r#"[workspace]
members = [
"app", "my-helper", "ren-dep", "ws-inh", "opt-off", "opt-on",
"dev-dep", "build-dep", "target-dep-on", "target-dep-off", "mid", "leaf"
]
exclude = ["excluded"]
resolver = "2"

[workspace.dependencies]
ws-inh = { path = "ws-inh" }
"#,
    )
    .unwrap();
    let pkg = |name: &str, extra: &str| {
        format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2021\"\n{extra}")
    };
    fs::write(
        ws.join("my-helper/Cargo.toml"),
        pkg("my-helper", "[lib]\nname = \"custom_lib\"\n"),
    )
    .unwrap();
    fs::write(
        ws.join("my-helper/src/lib.rs"),
        "pub fn mh() -> u32 { 1 }\n",
    )
    .unwrap();
    for (name, body) in [
        ("ren-dep", "pub fn rd() -> u32 { 2 }\n"),
        ("ws-inh", "pub fn wi() -> u32 { 3 }\n"),
        ("opt-off", "pub fn oo() -> u32 { 4 }\n"),
        ("opt-on", "pub fn oon() -> u32 { 5 }\n"),
        ("dev-dep", "pub fn dd() -> u32 { 6 }\n"),
        ("build-dep", "pub fn bd() -> u32 { 7 }\n"),
        ("target-dep-on", "pub fn td() -> u32 { 8 }\n"),
        ("target-dep-off", "pub fn td2() -> u32 { 11 }\n"),
        ("leaf", "pub fn lf() -> u32 { 9 }\n"),
        ("excluded", "pub fn ex() -> u32 { 10 }\n"),
    ] {
        fs::write(ws.join(format!("{name}/Cargo.toml")), pkg(name, "")).unwrap();
        fs::write(ws.join(format!("{name}/src/lib.rs")), body).unwrap();
    }
    fs::write(
        ws.join("mid/Cargo.toml"),
        pkg("mid", "[dependencies]\nleaf = { path = \"../leaf\" }\n"),
    )
    .unwrap();
    fs::write(
        ws.join("mid/src/lib.rs"),
        "pub fn md() -> u32 { leaf::lf() }\n",
    )
    .unwrap();

    let active_cfg_target = if cfg!(unix) {
        "cfg(unix)"
    } else {
        "cfg(windows)"
    };
    let inactive_cfg_target = if cfg!(unix) {
        "cfg(windows)"
    } else {
        "cfg(unix)"
    };

    let app_healthy_toml = format!(
        r#"[package]
name = "app"
version = "0.1.0"
edition = "2021"

[features]
default = ["dep:opt-on"]

[dependencies]
my-helper = {{ path = "../my-helper" }}
alias_dep = {{ package = "ren-dep", path = "../ren-dep" }}
ws-inh = {{ workspace = true }}
opt-off = {{ path = "../opt-off", optional = true }}
opt-on = {{ path = "../opt-on", optional = true }}
mid = {{ path = "../mid" }}
excluded = {{ path = "../excluded" }}

[dev-dependencies]
dev-dep = {{ path = "../dev-dep" }}

[build-dependencies]
build-dep = {{ path = "../build-dep" }}

[target.'{active_cfg_target}'.dependencies]
active_tgt = {{ package = "target-dep-on", path = "../target-dep-on" }}

[target.'{inactive_cfg_target}'.dependencies]
inactive_tgt = {{ package = "target-dep-off", path = "../target-dep-off" }}
"#
    );
    fs::write(ws.join("app/Cargo.toml"), &app_healthy_toml).unwrap();
    fs::write(ws.join("app/src/lib.rs"), "pub fn lib_fn() -> u32 { 1 }\n").unwrap();
    fs::write(
        ws.join("app/src/main.rs"),
        "fn main() { let _ = app::lib_fn(); }\n",
    )
    .unwrap();
    fs::write(
        ws.join("app/tests/it.rs"),
        "#[test] fn t() { let _ = app::lib_fn() + dev_dep::dd(); }\n",
    )
    .unwrap();

    let rsym_dir = ws.join(".rsym");
    let world_path = rsym_dir.join("world.ridx");
    let opts = IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: tmp.path().join("shards"),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    };

    // 1. Build a healthy full snapshot first so we can prove degraded fallback NEVER overwrites it.
    let full = index_workspace(&opts).expect("healthy full build");
    assert_eq!(full.completeness, IndexCompleteness::Full);
    let full_world_bytes = fs::read(&world_path).unwrap();
    let full_stamp_bytes = fs::read(world_stamp_path(&world_path)).unwrap();
    let full_plan_bytes = fs::read(rsym_dir.join("plan.json")).unwrap();

    // 2. Break `app/Cargo.toml` with an offline-unresolvable registry dep.
    let broken_toml =
        format!("{app_healthy_toml}\n[dependencies.rsym-ghost-dep]\nversion = \"=0.0.0\"\n");
    fs::write(ws.join("app/Cargo.toml"), &broken_toml).unwrap();

    // Strict CLI `index_workspace` MUST still fail!
    let strict_err = index_workspace(&opts).expect_err("CLI strict index must fail on missing dep");
    assert_eq!(
        classify_index_error(&strict_err.to_string()),
        IndexErrorCategory::MissingDependency
    );

    // LSP degraded fallback MUST succeed into `degraded_world` without touching canonical files!
    let degraded_path = rsym_dir.join("degraded-test.ridx");
    let deg = refresh_workspace_for_lsp(&opts, &degraded_path).expect("degraded fallback");
    assert_eq!(deg.completeness, IndexCompleteness::WorkspaceOnly);
    assert_eq!(deg.effective_world_path, degraded_path);
    assert_eq!(
        deg.error_category,
        Some(IndexErrorCategory::MissingDependency)
    );
    assert!(deg.degraded_reason.is_some());

    // Canonical world, stamp, and plan MUST be byte-for-byte untouched and NOT fresh!
    assert_eq!(fs::read(&world_path).unwrap(), full_world_bytes);
    assert_eq!(
        fs::read(world_stamp_path(&world_path)).unwrap(),
        full_stamp_bytes
    );
    assert_eq!(
        fs::read(rsym_dir.join("plan.json")).unwrap(),
        full_plan_bytes
    );
    assert!(!is_world_fresh_for_config(
        &world_path,
        &opts.manifest_path,
        false,
        false,
        &opts.cargo_cfg,
    ));

    // Verify exact edges in the degraded world!
    let dw = MmapWorld::open(&degraded_path).expect("open degraded world");
    let dep_names_for = |root_suffix: &str| -> Vec<String> {
        let cid = dw
            .crates()
            .iter()
            .enumerate()
            .find(|&(i, _)| {
                dw.crate_root_path(i as u16).ends_with("app")
                    && dw.crate_name(i as u16) == root_suffix
            })
            .map(|(i, _)| i as u16)
            .unwrap_or_else(|| panic!("crate {root_suffix} not found"));
        dw.crate_deps(cid)
            .iter()
            .map(|d| dw.str_at(d.extern_name_off).to_owned())
            .collect()
    };
    let app_lib_deps = dep_names_for("app");
    for must_have in [
        "custom_lib",
        "alias_dep",
        "ws_inh",
        "opt_on",
        "mid",
        "active_tgt",
    ] {
        assert!(
            app_lib_deps.iter().any(|d| d == must_have),
            "app lib must have verified edge `{must_have}`, got: {app_lib_deps:?}"
        );
    }
    for must_not_have in [
        "opt_off",
        "dev_dep",
        "build_dep",
        "inactive_tgt",
        "leaf",
        "excluded",
    ] {
        assert!(
            !app_lib_deps.iter().any(|d| d == must_not_have),
            "app lib must NOT have unverified edge `{must_not_have}`, got: {app_lib_deps:?}"
        );
    }
    // Integration test target `it` gets `dev_dep` and own lib `app`, still excludes `build_dep`/`excluded`.
    let it_deps = dep_names_for("it");
    assert!(
        it_deps.iter().any(|d| d == "app"),
        "test target needs own lib: {it_deps:?}"
    );
    assert!(
        it_deps.iter().any(|d| d == "dev_dep"),
        "test target needs dev_dep: {it_deps:?}"
    );
    assert!(!it_deps.iter().any(|d| d == "build_dep"));
    assert!(!it_deps.iter().any(|d| d == "excluded"));

    // Sanitizer redacts credentials & collapses control chars.
    let san = sanitize_error_summary(
        "warning: noise\nerror: failed to clone https://user:secret_tok@example.com/a.git\t\n",
    );
    assert!(san.contains("https://***@example.com/a.git"), "got: {san}");
    assert!(!san.contains("secret_tok"), "got: {san}");
}

#[cfg(unix)]
#[test]
fn permission_denied_dep_and_lock_fallback_root_and_write_errors_separated() {
    use std::os::unix::fs::PermissionsExt;
    if unsafe { libc::geteuid() } == 0 {
        return;
    }
    let tmp = TempDirGuard::new("perm-fallback");
    let ws = tmp.path().join("ws");
    write_test_file(
        &ws.join("Cargo.toml"),
        "[workspace]\nmembers = [\"app\", \"helper\"]\nexclude = [\"extra\"]\nresolver = \"2\"\n",
    );
    write_test_file(
        &ws.join("helper/Cargo.toml"),
        "[package]\nname = \"helper\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    );
    write_test_file(
        &ws.join("helper/src/lib.rs"),
        "pub fn other() -> u32 { 3 }\n",
    );
    let extra_toml = ws.join("extra/Cargo.toml");
    write_test_file(
        &extra_toml,
        "[package]\nname = \"extra\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    );
    write_test_file(
        &ws.join("extra/src/lib.rs"),
        "pub fn outside() -> u32 { 4 }\n",
    );
    write_test_file(
        &ws.join("app/Cargo.toml"),
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\nhelper = { path = \"../helper\" }\nextra = { path = \"../extra\" }\n",
    );
    write_test_file(
        &ws.join("app/src/lib.rs"),
        "pub fn run() -> u32 { helper::other() + extra::outside() }\n",
    );

    let rsym_dir = ws.join(".rsym");
    let world_path = rsym_dir.join("world.ridx");
    let opts = IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: tmp.path().join("shards"),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    };

    // 1. depdeny: unreadable excluded path dep manifest -> `--no-deps` succeeds with PermissionDenied!
    fs::set_permissions(&extra_toml, fs::Permissions::from_mode(0o000)).unwrap();
    let deg_p1 = rsym_dir.join("deg-depdeny-1.ridx");
    let rep1 = refresh_workspace_for_lsp_with_reuse(&opts, &deg_p1, true);
    let deg_p2 = rsym_dir.join("deg-depdeny-2.ridx");
    let rep2 = refresh_workspace_for_lsp_with_reuse(&opts, &deg_p2, true);
    let deg_p3 = rsym_dir.join("deg-depdeny-3.ridx");
    let rep3 = refresh_workspace_for_lsp_with_reuse(&opts, &deg_p3, false);
    fs::set_permissions(&extra_toml, fs::Permissions::from_mode(0o644)).unwrap();

    let rep1 = rep1.expect("depdeny must degrade cleanly to WorkspaceOnly");
    assert_eq!(rep1.completeness, IndexCompleteness::WorkspaceOnly);
    assert_eq!(
        rep1.error_category,
        Some(IndexErrorCategory::PermissionDenied)
    );
    let dw = MmapWorld::open(&deg_p1).expect("open depdeny degraded world");
    let app_cid = dw.find_crate_by_name("app").expect("app crate");
    assert!(
        dw.resolve_extern_crate(app_cid, "helper").is_some(),
        "helper edge must survive depdeny"
    );
    assert!(
        dw.resolve_extern_crate(app_cid, "extra").is_none(),
        "unreadable excluded dep must not be wired"
    );

    // Concurrent second startup reuses recent degraded cache without re-running Cargo;
    // explicit retry (`allow_degraded_reuse = false`) bypasses cache.
    let rep2 = rep2.expect("second client reuse must succeed");
    assert_eq!(rep2.completeness, IndexCompleteness::WorkspaceOnly);
    assert!(
        rep2.incremental,
        "second client should reuse degraded cache"
    );
    let rep3 = rep3.expect("bypass retry must still succeed");
    assert!(
        !rep3.incremental,
        "explicit retry must bypass degraded cache"
    );

    // 2. lockdeny: cold start with unreadable Cargo.lock -> `--no-deps` succeeds with PermissionDenied!
    let _ = index_workspace(&opts).expect("full build generates Cargo.lock");
    let lock_path = ws.join("Cargo.lock");
    assert!(lock_path.is_file());
    let _ = fs::remove_dir_all(&rsym_dir);
    fs::set_permissions(&lock_path, fs::Permissions::from_mode(0o000)).unwrap();
    let deg_lock = rsym_dir.join("deg-lockdeny.ridx");
    let rep_lock = refresh_workspace_for_lsp_with_reuse(&opts, &deg_lock, false);
    fs::set_permissions(&lock_path, fs::Permissions::from_mode(0o644)).unwrap();
    let rep_lock = rep_lock.expect("lockdeny must degrade cleanly to WorkspaceOnly");
    assert_eq!(rep_lock.completeness, IndexCompleteness::WorkspaceOnly);
    assert_eq!(
        rep_lock.error_category,
        Some(IndexErrorCategory::PermissionDenied)
    );

    // 3. Unreadable root Cargo.toml -> fails with PermissionDenied, no `--no-deps`.
    let root_toml = ws.join("Cargo.toml");
    fs::set_permissions(&root_toml, fs::Permissions::from_mode(0o000)).unwrap();
    let root_err =
        refresh_workspace_for_lsp_with_reuse(&opts, &rsym_dir.join("deg-rootdeny.ridx"), false);
    fs::set_permissions(&root_toml, fs::Permissions::from_mode(0o644)).unwrap();
    let root_err = root_err.expect_err("unreadable root manifest must fail");
    assert_eq!(
        classify_index_error(&root_err.to_string()),
        IndexErrorCategory::PermissionDenied
    );

    // 4. Read-only artifact dir -> classified as IndexWriteError, NOT PermissionDenied!
    let ro_dir = tmp.path().join("ro-artifacts");
    fs::create_dir_all(&ro_dir).unwrap();
    fs::set_permissions(&ro_dir, fs::Permissions::from_mode(0o555)).unwrap();
    let ro_opts = IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: ro_dir.join("sub/world.ridx"),
        shards_dir: ro_dir.join("shards"),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    };
    let ro_err =
        refresh_workspace_for_lsp_with_reuse(&ro_opts, &ro_dir.join("sub/deg.ridx"), false);
    fs::set_permissions(&ro_dir, fs::Permissions::from_mode(0o755)).unwrap();
    let ro_err = ro_err.expect_err("read-only artifact dir must fail");
    assert_eq!(
        classify_index_error(&ro_err.to_string()),
        IndexErrorCategory::IndexWriteError
    );
}

#[test]
fn incremental_refresh_aba_preserves_verified_shards_and_repairs_deleted_cache() {
    let dir = TempDirGuard::new("aba_refresh_shards");
    let ws = dir.path().join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"aba_demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    let lib_rs = ws.join("src/lib.rs");
    fs::write(&lib_rs, "pub fn alpha() -> u32 { 1 }\n").unwrap();

    let world_path = ws.join(".rsym/world.ridx");
    let cache_a = dir.path().join("cache_a");
    let cache_b = dir.path().join("cache_b");
    fs::create_dir_all(&cache_b).unwrap();

    // 1. Initial full index into cache A (with std shards in A).
    let opts_a = IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: cache_a.clone(),
        include_std: true,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    };
    let r1 = index_workspace(&opts_a).unwrap();
    assert!(r1.sysroot_crates >= 3);
    let w1 = MmapWorld::open(&world_path).unwrap();
    assert!(world_non_ws_shards_present(&w1));
    drop(w1);

    // 2. Rewrite workspace `.rs` file and refresh incrementally using EMPTY cache dir B:
    //    must preserve verified `shards_dir = A` (0 copied `.ridx` in B) and stay incremental!
    std::thread::sleep(std::time::Duration::from_millis(20));
    fs::write(&lib_rs, "pub fn alpha() -> u32 { 2 }\n").unwrap();
    let opts_b = IndexOptions {
        shards_dir: cache_b.clone(),
        ..opts_a.clone()
    };
    let r2 = refresh_workspace_incremental(&opts_b).unwrap();
    assert!(
        r2.incremental,
        "ABA refresh should stay incremental: {r2:?}"
    );
    let w2 = MmapWorld::open(&world_path).unwrap();
    assert_eq!(PathBuf::from(w2.shards_dir()), cache_a);
    assert!(world_non_ws_shards_present(&w2));
    let b_ridx_count = fs::read_dir(&cache_b)
        .unwrap()
        .filter_map(Result::ok)
        .filter(|e| e.path().extension().is_some_and(|x| x == "ridx"))
        .count();
    assert_eq!(
        b_ridx_count, 0,
        "preserving cache A must not copy shards into B"
    );
    drop(w2);

    // 3. Delete cache A entirely, edit workspace `.rs`, and refresh with B:
    //    must boundedly repair ONLY missing non-ws shards into B without full metadata!
    fs::remove_dir_all(&cache_a).unwrap();
    let w_stale = MmapWorld::open(&world_path).unwrap();
    assert!(
        !world_non_ws_shards_present(&w_stale),
        "deleted cache A must be detected as missing non-ws shards"
    );
    drop(w_stale);

    std::thread::sleep(std::time::Duration::from_millis(20));
    fs::write(&lib_rs, "pub fn alpha() -> u32 { 3 }\n").unwrap();
    let r3 = refresh_workspace_incremental(&opts_b).unwrap();
    assert!(
        r3.incremental,
        "repairing deleted cache A into B via plan should stay incremental: {r3:?}"
    );
    let w3 = MmapWorld::open(&world_path).unwrap();
    assert_eq!(PathBuf::from(w3.shards_dir()), cache_b);
    assert!(world_non_ws_shards_present(&w3));
}

#[test]
fn degraded_cache_invalidates_on_source_edit_equal_len_and_add_delete() {
    let dir = TempDirGuard::new("degraded_cache_invalidation");
    let ws = dir.path().join("ws");
    fs::create_dir_all(ws.join("app/src")).unwrap();
    fs::create_dir_all(ws.join("helper/src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[workspace]\nmembers = [\"app\", \"helper\"]\nresolver = \"2\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("app/Cargo.toml"),
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\
         [dependencies]\nhelper = { path = \"../helper\" }\nrsym-fixture-ghost-dep = \"=0.0.0\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("helper/Cargo.toml"),
        "[package]\nname = \"helper\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    let helper_rs = ws.join("helper/src/lib.rs");
    fs::write(
        &helper_rs,
        "pub fn before() -> u32 { 2 }\npub fn kept() -> u32 {3}\n",
    )
    .unwrap();
    fs::write(
        ws.join("app/src/lib.rs"),
        "pub fn run() { helper::kept(); }\n",
    )
    .unwrap();

    let opts = IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: ws.join(".rsym/world.ridx"),
        shards_dir: dir.path().join("shards"),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    };
    let deg1 = ws.join(".rsym/deg1.ridx");
    let deg2 = ws.join(".rsym/deg2.ridx");
    let deg3 = ws.join(".rsym/deg3.ridx");
    let deg4 = ws.join(".rsym/deg4.ridx");
    let deg5 = ws.join(".rsym/deg5.ridx");

    // 1. Seed degraded cache.
    let r1 = refresh_workspace_for_lsp_with_reuse(&opts, &deg1, true).unwrap();
    assert_eq!(r1.completeness, IndexCompleteness::WorkspaceOnly);
    assert!(!r1.incremental);

    // 2. Unchanged workspace within TTL reuses degraded cache.
    let r2 = refresh_workspace_for_lsp_with_reuse(&opts, &deg2, true).unwrap();
    assert_eq!(r2.completeness, IndexCompleteness::WorkspaceOnly);
    assert!(
        r2.incremental,
        "unchanged workspace should reuse degraded cache"
    );

    // 3. Source-only edit (no manifest edit) immediately invalidates degraded cache.
    fs::write(
        &helper_rs,
        "// changed while no LSP was attached\n\npub fn after() -> u32 { 2 }\npub fn kept() -> u32 {3}\n",
    )
    .unwrap();
    let r3 = refresh_workspace_for_lsp_with_reuse(&opts, &deg3, true).unwrap();
    assert_eq!(r3.completeness, IndexCompleteness::WorkspaceOnly);
    assert!(
        !r3.incremental,
        "source edit must invalidate degraded cache"
    );
    let w3 = MmapWorld::open(&deg3).unwrap();
    assert!(w3.lookup_exact_symbol("before").is_empty());
    assert!(!w3.lookup_exact_symbol("after").is_empty());
    drop(w3);

    // 4. Equal-length source replacement immediately invalidates degraded cache.
    fs::write(
        &helper_rs,
        "// changed while no LSP was attached\n\npub fn alpha() -> u32 { 2 }\npub fn kept() -> u32 {3}\n",
    )
    .unwrap();
    let r4 = refresh_workspace_for_lsp_with_reuse(&opts, &deg4, true).unwrap();
    assert!(
        !r4.incremental,
        "equal-length replacement must invalidate degraded cache"
    );
    let w4 = MmapWorld::open(&deg4).unwrap();
    assert!(w4.lookup_exact_symbol("after").is_empty());
    assert!(!w4.lookup_exact_symbol("alpha").is_empty());
    drop(w4);

    // 5. Adding and deleting a file in `helper/src/` invalidates degraded cache.
    let extra_rs = ws.join("helper/src/extra.rs");
    fs::write(&extra_rs, "pub fn added() -> u32 { 9 }\n").unwrap();
    let r5 = refresh_workspace_for_lsp_with_reuse(&opts, &deg5, true).unwrap();
    assert!(
        !r5.incremental,
        "adding a file must invalidate degraded cache"
    );
    fs::remove_file(&extra_rs).unwrap();
    let r6 = refresh_workspace_for_lsp_with_reuse(&opts, &deg5, true).unwrap();
    assert!(
        !r6.incremental,
        "deleting a file must invalidate degraded cache"
    );
}

#[test]
fn excluded_path_dep_lib_path_change_invalidates_stale_full_snapshot() {
    let dir = TempDirGuard::new("excluded_lib_path_change");
    let ws = dir.path().join("ws");
    fs::create_dir_all(ws.join("app/src")).unwrap();
    fs::create_dir_all(ws.join("other/src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[workspace]\nmembers = [\"app\"]\nexclude = [\"other\"]\nresolver = \"2\"\n",
    )
    .unwrap();
    let app_base = "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\
                    [dependencies]\nother = { path = \"../other\" }\n";
    fs::write(ws.join("app/Cargo.toml"), app_base).unwrap();
    fs::write(
        ws.join("app/src/lib.rs"),
        "pub fn run() -> u32 { other::external() }\n",
    )
    .unwrap();
    fs::write(
        ws.join("other/Cargo.toml"),
        "[package]\nname = \"other\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("other/src/lib.rs"),
        "pub fn external() -> u32 { 1 }\n",
    )
    .unwrap();

    let opts = IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: ws.join(".rsym/world.ridx"),
        shards_dir: dir.path().join("shards"),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    };
    let full = index_workspace(&opts).unwrap();
    assert_eq!(full.completeness, IndexCompleteness::Full);

    // Unchanged excluded dep + unrelated broken dep keeps stale full snapshot valid.
    fs::write(
        ws.join("app/Cargo.toml"),
        format!("{app_base}rsym-fixture-ghost-dep = \"=0.0.0\"\n"),
    )
    .unwrap();
    let deg_same =
        refresh_workspace_for_lsp_with_reuse(&opts, &ws.join(".rsym/deg_same.ridx"), false)
            .unwrap();
    assert_eq!(deg_same.completeness, IndexCompleteness::WorkspaceOnly);
    assert!(
        stale_full_manifest_still_valid(&full.ws_manifest_snapshot, &deg_same.ws_manifest_snapshot),
        "unchanged excluded path dep must remain compatible"
    );

    // Changing `other/Cargo.toml` `[lib] path = "src/new.rs"` MUST invalidate stale full!
    fs::write(
        ws.join("other/src/new.rs"),
        "pub fn external() -> u32 { 8 }\n",
    )
    .unwrap();
    fs::write(
        ws.join("other/Cargo.toml"),
        "[package]\nname = \"other\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\
         [lib]\npath = \"src/new.rs\"\n",
    )
    .unwrap();
    let deg_moved =
        refresh_workspace_for_lsp_with_reuse(&opts, &ws.join(".rsym/deg_moved.ridx"), false)
            .unwrap();
    assert_eq!(deg_moved.completeness, IndexCompleteness::WorkspaceOnly);
    assert!(
        !stale_full_manifest_still_valid(
            &full.ws_manifest_snapshot,
            &deg_moved.ws_manifest_snapshot
        ),
        "changing excluded path dep [lib] path must invalidate stale full snapshot"
    );
}

#[test]
fn refresh_without_touch_repairs_evicted_and_corrupted_external_shards() {
    let dir = TempDirGuard::new("evicted_shard_no_touch");
    let ws = dir.path().join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"evict_demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(ws.join("src/lib.rs"), "pub fn alpha() -> u32 { 1 }\n").unwrap();

    let world_path = ws.join(".rsym/world.ridx");
    let cache_a = dir.path().join("cache_a");
    let cache_b = dir.path().join("cache_b");
    let saved = dir.path().join("saved_a");

    let opts_a = IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: cache_a.clone(),
        include_std: true,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    };
    let r1 = index_workspace(&opts_a).unwrap();
    assert!(r1.sysroot_crates >= 3);

    // 1. Move cache A away WITHOUT touching any source file (`AAA` eviction).
    fs::rename(&cache_a, &saved).unwrap();
    assert!(is_world_fresh_for_config(
        &world_path,
        &opts_a.manifest_path,
        true,
        false,
        &CargoConfig::default()
    ));
    let w_missing = MmapWorld::open(&world_path).unwrap();
    assert!(!world_required_shards_valid(&w_missing));
    drop(w_missing);

    let r2 = refresh_workspace_incremental(&opts_a).unwrap();
    assert!(r2.incremental);
    assert!(
        r2.cas_misses >= 3,
        "must rebuild missing non-ws shards: {r2:?}"
    );
    let w2 = MmapWorld::open(&world_path).unwrap();
    assert!(world_required_shards_valid(&w2));
    drop(w2);

    // 2. Evict cache A again and refresh into new empty cache B WITHOUT touch (`ABB`).
    fs::remove_dir_all(&cache_a).unwrap();
    let opts_b = IndexOptions {
        shards_dir: cache_b.clone(),
        ..opts_a.clone()
    };
    let r3 = refresh_workspace_incremental(&opts_b).unwrap();
    assert!(r3.incremental);
    let w3 = MmapWorld::open(&world_path).unwrap();
    assert_eq!(PathBuf::from(w3.shards_dir()), cache_b);
    assert!(world_required_shards_valid(&w3));

    // 3. Corrupt a single non-ws shard in cache B WITHOUT touch -> only that shard recovers.
    let non_ws_shard = w3
        .crates()
        .iter()
        .enumerate()
        .find(|(_, c)| c.shard_kind != SHARD_KIND_WORKSPACE)
        .and_then(|(cid, _)| w3.shard_path_for(cid as u16))
        .unwrap();
    drop(w3);
    fs::write(&non_ws_shard, b"CORRUPTED_SHARD_HEADER").unwrap();
    let w_corrupt = MmapWorld::open(&world_path).unwrap();
    assert!(!world_required_shards_valid(&w_corrupt));
    drop(w_corrupt);

    let r4 = refresh_workspace_incremental(&opts_b).unwrap();
    assert!(r4.incremental);
    assert_eq!(
        r4.cas_misses, 1,
        "should repair only the 1 corrupted shard: {r4:?}"
    );
    let w4 = MmapWorld::open(&world_path).unwrap();
    assert!(world_required_shards_valid(&w4));
}

#[test]
fn macro_declared_nested_submodules_attach_and_patch_root_defs_while_orphans_stay_isolated() {
    let dir = TempDirGuard::new("macro_nested_submods");
    let ws = dir.path().join("ws");
    fs::create_dir_all(ws.join("src/io/util")).unwrap();
    fs::create_dir_all(ws.join("src/ser")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"nested_mac\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();

    // Tokio-style multi-round nested cfg macros + serde_core-style crate_root!()
    fs::write(
        ws.join("src/lib.rs"),
        r#"
macro_rules! cfg_io { ($($it:item)*) => { $($it)* }; }
macro_rules! cfg_io_util { ($($it:item)*) => { $($it)* }; }
macro_rules! cfg_outer { ($($it:item)*) => { $($it)* }; }
macro_rules! cfg_inner { ($($it:item)*) => { $($it)* }; }
macro_rules! crate_root {
() => {
    pub mod ser;
};
}
macro_rules! orphan_gen {
() => {
    pub struct OrphanLeaked;
};
}

cfg_io! {
pub mod io;
}
crate_root!();
"#,
    )
    .unwrap();

    // Attached in round 0; its own macro calls must be deferred (not dropped!) to round 1,
    // and its nested macro calls (`cfg_outer! { cfg_inner! { ... } }`) to round 2.
    fs::write(
        ws.join("src/io/mod.rs"),
        r#"
pub trait AsyncRead {}
cfg_io_util! {
pub mod split;
pub mod util;
}
cfg_outer! {
cfg_inner! {
    pub struct DeepNestedItem;
}
}
"#,
    )
    .unwrap();
    fs::write(ws.join("src/io/split.rs"), "pub struct ReadHalf;\n").unwrap();
    fs::write(
        ws.join("src/io/util/mod.rs"),
        "use super::AsyncRead;\npub fn copy_all() {}\n",
    )
    .unwrap();

    // Serde_core-style: `ser/mod.rs` is declared by `crate_root!()` and contains root defs,
    // root imports, and a plain child `mod fmt;`.
    fs::write(
        ws.join("src/ser/mod.rs"),
        r#"
pub mod fmt;
pub use self::fmt::FmtHelper;
pub trait Serialize {}
"#,
    )
    .unwrap();
    fs::write(ws.join("src/ser/fmt.rs"), "pub struct FmtHelper;\n").unwrap();

    // Unreachable orphan file + child + cyclic include pair (unreachable orphan/cycle negative controls).
    fs::write(
        ws.join("src/orphan.rs"),
        "mod orphan_child;\norphan_gen!();\ninclude!(\"orphan_inc.rs\");\n",
    )
    .unwrap();
    fs::write(ws.join("src/orphan_child.rs"), "pub struct OrphanChild;\n").unwrap();
    fs::write(ws.join("src/orphan_inc.rs"), "pub struct OrphanInc;\n").unwrap();
    fs::write(ws.join("src/cyc_a.rs"), "include!(\"cyc_b.rs\");\n").unwrap();
    fs::write(ws.join("src/cyc_b.rs"), "include!(\"cyc_a.rs\");\n").unwrap();

    let world_path = ws.join(".rsym/world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: dir.path().join("shards"),
        include_std: false,
        threads: 2,
        ..Default::default()
    })
    .unwrap();

    let world = MmapWorld::open(&world_path).unwrap();
    let shard_path = world.shard_path_for(0).unwrap();
    let shard = rsym_store::MmapShard::open(&shard_path).unwrap();
    let view = shard.view();

    let find_file = |suffix: &str| {
        view.files()
            .iter()
            .enumerate()
            .find(|(_, f)| Path::new(view.str_at(f.path_off)).ends_with(suffix))
            .unwrap_or_else(|| panic!("missing file entry {suffix}"))
    };
    let find_def = |name: &str| {
        view.defs()
            .iter()
            .enumerate()
            .find(|(_, d)| view.str_at(d.name_off) == name)
    };

    // 1. All macro-declared submodules & nested children must be attached (`!UNATTACHED`).
    for suffix in [
        "src/io/mod.rs",
        "src/io/split.rs",
        "src/io/util/mod.rs",
        "src/ser/mod.rs",
        "src/ser/fmt.rs",
    ] {
        let (_fid, f) = find_file(suffix);
        assert_eq!(
            f.file_flags & rsym_store::FILE_FLAG_UNATTACHED,
            0,
            "{suffix} must be attached"
        );
        assert_ne!(
            f.parent_mod_def,
            u32::MAX,
            "{suffix} must have valid parent_mod_def"
        );
    }

    // 2. Root defs & child `mod` defs in `ser/mod.rs` and `io/mod.rs` must be patched
    //    to their enclosing `mod` def (NOT orphaned at `u32::MAX`!).
    let (mod_ser_idx, _) = find_def("ser").expect("mod ser def");
    let (_ser_trait_idx, ser_trait) = find_def("Serialize").expect("Serialize trait");
    assert_eq!(ser_trait.parent_def, mod_ser_idx as u32);
    let (mod_fmt_idx, mod_fmt) = find_def("fmt").expect("mod fmt def");
    assert_eq!(mod_fmt.parent_def, mod_ser_idx as u32);
    let (_, fmt_helper) = find_def("FmtHelper").expect("FmtHelper struct");
    assert_eq!(fmt_helper.parent_def, mod_fmt_idx as u32);

    let (mod_io_idx, _) = find_def("io").expect("mod io def");
    let (_, async_read) = find_def("AsyncRead").expect("AsyncRead trait");
    assert_eq!(async_read.parent_def, mod_io_idx as u32);
    let (mod_split_idx, mod_split) = find_def("split").expect("mod split def");
    assert_eq!(mod_split.parent_def, mod_io_idx as u32);
    let (_, read_half) = find_def("ReadHalf").expect("ReadHalf struct");
    assert_eq!(read_half.parent_def, mod_split_idx as u32);
    let (mod_util_idx, mod_util) = find_def("util").expect("mod util def");
    assert_eq!(mod_util.parent_def, mod_io_idx as u32);
    let (_, copy_all) = find_def("copy_all").expect("copy_all fn");
    assert_eq!(copy_all.parent_def, mod_util_idx as u32);
    let (_, deep_nested) = find_def("DeepNestedItem").expect("DeepNestedItem struct");
    assert_eq!(deep_nested.parent_def, mod_io_idx as u32);

    // 3. Root import in `ser/mod.rs` (`pub use self::fmt::FmtHelper`) patched to `mod ser`.
    assert!(
        view.imports().iter().any(|imp| {
            imp.src_mod == mod_ser_idx as u32 && view.str_at(imp.path_off).contains("FmtHelper")
        }),
        "ser/mod.rs import must be patched to mod ser"
    );

    // 4. Unreachable orphan files and cyclic includes must remain UNATTACHED & unexpanded.
    for suffix in [
        "src/orphan.rs",
        "src/orphan_child.rs",
        "src/orphan_inc.rs",
        "src/cyc_a.rs",
        "src/cyc_b.rs",
    ] {
        let (_fid, f) = find_file(suffix);
        assert_ne!(
            f.file_flags & rsym_store::FILE_FLAG_UNATTACHED,
            0,
            "{suffix} must remain FILE_FLAG_UNATTACHED"
        );
    }
    assert!(
        find_def("OrphanLeaked").is_none(),
        "macro inside unreachable orphan must not expand"
    );
}

#[test]
fn include_inside_inline_mod_and_macro_wrapper_attaches_in_place_without_duplicates() {
    let dir = TempDirGuard::new("include_in_place");
    let ws = dir.path().join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"inc_mod\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("src/lib.rs"),
        r#"
macro_rules! passthrough { ($($tt:tt)*) => { $($tt)* }; }
passthrough!(include!("a.rs"));
pub mod inner {
include!("b.rs");
}
"#,
    )
    .unwrap();
    fs::write(ws.join("src/a.rs"), "pub fn from_a() {}\n").unwrap();
    fs::write(ws.join("src/b.rs"), "pub fn from_b() {}\n").unwrap();

    let world_path = ws.join(".rsym/world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: dir.path().join("shards"),
        include_std: false,
        threads: 2,
        ..Default::default()
    })
    .unwrap();

    let world = MmapWorld::open(&world_path).unwrap();
    let shard = rsym_store::MmapShard::open(&world.shard_path_for(0).unwrap()).unwrap();
    let view = shard.view();

    let a_entries: Vec<_> = view
        .files()
        .iter()
        .filter(|f| Path::new(view.str_at(f.path_off)).ends_with("src/a.rs"))
        .collect();
    assert_eq!(a_entries.len(), 1, "src/a.rs must not be duplicated");
    assert_eq!(
        a_entries[0].file_flags & rsym_store::FILE_FLAG_UNATTACHED,
        0
    );

    let b_entries: Vec<_> = view
        .files()
        .iter()
        .filter(|f| Path::new(view.str_at(f.path_off)).ends_with("src/b.rs"))
        .collect();
    assert_eq!(b_entries.len(), 1, "src/b.rs must not be duplicated");
    assert_eq!(
        b_entries[0].file_flags & rsym_store::FILE_FLAG_UNATTACHED,
        0
    );

    let (mod_inner_idx, _) = view
        .defs()
        .iter()
        .enumerate()
        .find(|(_, d)| view.str_at(d.name_off) == "inner")
        .expect("mod inner");
    assert_eq!(b_entries[0].parent_mod_def, mod_inner_idx as u32);
    let from_b = view
        .defs()
        .iter()
        .find(|d| view.str_at(d.name_off) == "from_b")
        .expect("from_b fn");
    assert_eq!(from_b.parent_def, mod_inner_idx as u32);
}

#[test]
fn automod_dir_attaches_integration_test_submodules_safely() {
    let dir = TempDirGuard::new("automod_dir_test");
    let ws = dir.path().join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::create_dir_all(ws.join("tests/builder")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"am_demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(ws.join("src/lib.rs"), "pub fn root_fn() {}\n").unwrap();
    fs::write(
        ws.join("tests/builder/main.rs"),
        "automod::dir!(\"tests/builder\");\n",
    )
    .unwrap();
    fs::write(
        ws.join("tests/builder/alpha.rs"),
        "pub static ALPHA_VAL: u32 = 1;\n",
    )
    .unwrap();
    fs::write(
        ws.join("tests/builder/beta.rs"),
        "pub fn beta_test() -> u32 { crate::alpha::ALPHA_VAL }\n",
    )
    .unwrap();

    let world_path = ws.join(".rsym/world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: dir.path().join("shards"),
        include_std: false,
        threads: 2,
        ..Default::default()
    })
    .unwrap();

    let world = MmapWorld::open(&world_path).unwrap();
    // Find the `builder` integration test crate shard.
    let mut found_alpha = false;
    let mut found_beta = false;
    for cid in 0..world.crates().len() {
        let Some(sp) = world.shard_path_for(cid as u16) else {
            continue;
        };
        let shard = rsym_store::MmapShard::open(&sp).unwrap();
        let view = shard.view();
        for f in view.files() {
            let p = Path::new(view.str_at(f.path_off));
            if p.ends_with("tests/builder/alpha.rs") {
                assert_eq!(f.file_flags & rsym_store::FILE_FLAG_UNATTACHED, 0);
                assert_ne!(f.parent_mod_def, u32::MAX);
                found_alpha = true;
            }
            if p.ends_with("tests/builder/beta.rs") {
                assert_eq!(f.file_flags & rsym_store::FILE_FLAG_UNATTACHED, 0);
                assert_ne!(f.parent_mod_def, u32::MAX);
                found_beta = true;
            }
        }
    }
    assert!(
        found_alpha && found_beta,
        "automod::dir! files must be attached"
    );
}

#[test]
fn per_file_incremental_patch_matches_cold_across_leaf_mod_root_and_fallback() {
    let tmp = TempDirGuard::new("perfile-patch");
    let ws = tmp.path().join("ws");
    let inc_world_path = ws.join(".rsym/world.ridx");
    let cold_world_path = tmp.path().join("cold/world.ridx");
    let shards_dir = tmp.path().join("shards");

    write_test_file(
        &ws.join("Cargo.toml"),
        "[package]\nname = \"patch_demo\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    );
    write_test_file(
        &ws.join("src/lib.rs"),
        "pub mod alpha;\npub mod beta;\npub mod nested;\npub fn root_fn() -> u32 { alpha::a_val() + beta::b_val() }\n",
    );
    write_test_file(
        &ws.join("src/alpha.rs"),
        "/// Doc mentioning `#![cfg(unix)]` and `#[path = \"fake.rs\"]`\nuse crate::beta::Beta;\npub struct Alpha { pub x: u32 }\nimpl Alpha { pub fn new(x: u32) -> Self { Self { x } } }\npub fn a_val() -> u32 { Beta::one() }\n",
    );
    write_test_file(
        &ws.join("src/beta.rs"),
        "#[derive(Debug, Clone)]\npub struct Beta;\nimpl Beta { pub fn one() -> u32 { 1 } }\npub fn b_val() -> u32 { Beta::one() }\n",
    );
    write_test_file(
        &ws.join("src/nested/mod.rs"),
        "pub mod child;\npub fn nested_top() -> u32 { child::child_val() }\n",
    );
    write_test_file(
        &ws.join("src/nested/child.rs"),
        "pub struct Child;\npub fn child_val() -> u32 { 42 }\n",
    );

    let inc_opts = IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: inc_world_path.clone(),
        shards_dir: shards_dir.clone(),
        include_std: false,
        ..Default::default()
    };
    let cold_opts = IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: cold_world_path.clone(),
        shards_dir,
        include_std: false,
        ..Default::default()
    };

    let assert_world_equiv = |label: &str| {
        let _ = index_workspace(&cold_opts).unwrap();
        let iw = MmapWorld::open(&inc_world_path).unwrap();
        let cw = MmapWorld::open(&cold_world_path).unwrap();
        assert!(iw.verify_checksum(), "{label}: inc world checksum invalid");
        assert!(cw.verify_checksum(), "{label}: cold world checksum invalid");
        assert_eq!(iw.crates().len(), cw.crates().len(), "{label}: crate len");
        assert_eq!(
            iw.impls().len(),
            cw.impls().len(),
            "{label}: global_impls len"
        );
        assert_eq!(
            iw.ws_files().len(),
            cw.ws_files().len(),
            "{label}: ws_files len"
        );
        assert_eq!(
            iw.ws_fn_spans().len(),
            cw.ws_fn_spans().len(),
            "{label}: ws_fn_spans len"
        );
        assert_eq!(
            iw.ident_hashes(),
            cw.ident_hashes(),
            "{label}: ident_hashes mismatch"
        );

        // Compare every SymbolFST key + resolved (file_path, name, kind, span_start) set!
        let collect_sym_map = |w: &MmapWorld| {
            use fst::Streamer;
            let mut map: std::collections::BTreeMap<String, Vec<(String, u16, u32)>> =
                std::collections::BTreeMap::new();
            let fst = w.sym_fst();
            let mut stream = fst.stream();
            while let Some((k, _)) = stream.next() {
                let name = String::from_utf8_lossy(k).into_owned();
                let mut hits = Vec::new();
                for (cid, did, _kind) in w.lookup_exact_symbol(&name) {
                    let sp = w.shard_path_for(cid).unwrap();
                    let sh = rsym_store::MmapShard::open(&sp).unwrap();
                    let v = sh.view();
                    let d = &v.defs()[did as usize];
                    hits.push((
                        v.file_path(d.file_id).to_owned(),
                        d.kind_flags,
                        d.span_start,
                    ));
                }
                hits.sort();
                map.insert(name, hits);
            }
            map
        };
        assert_eq!(
            collect_sym_map(&iw),
            collect_sym_map(&cw),
            "{label}: SymbolFST semantic map mismatch"
        );
        // Also verify shard structure, imports, and parent_mod_def linkage for crate 0
        let ish = rsym_store::MmapShard::open(&iw.shard_path_for(0).unwrap()).unwrap();
        let csh = rsym_store::MmapShard::open(&cw.shard_path_for(0).unwrap()).unwrap();
        let iv = ish.view();
        let cv = csh.view();
        assert_eq!(
            iv.files().len(),
            cv.files().len(),
            "{label}: shard files len"
        );
        assert_eq!(iv.defs().len(), cv.defs().len(), "{label}: shard defs len");
        assert_eq!(
            iv.impls().len(),
            cv.impls().len(),
            "{label}: shard impls len"
        );
        assert_eq!(
            iv.imports().len(),
            cv.imports().len(),
            "{label}: shard imports len"
        );
        for (fi, (if_, cf_)) in iv.files().iter().zip(cv.files().iter()).enumerate() {
            assert_eq!(iv.str_at(if_.path_off), cv.str_at(cf_.path_off));
            assert_eq!(if_.file_flags, cf_.file_flags, "{label}: file[{fi}] flags");
            assert_eq!(
                if_.parent_mod_def == u32::MAX,
                cf_.parent_mod_def == u32::MAX,
                "{label}: file[{fi}] parent_mod_def presence"
            );
        }
    };

    let r0 = index_workspace(&inc_opts).unwrap();
    assert!(!r0.incremental);

    // 1. Body-only edit in leaf `alpha.rs` (contains `#![cfg]` & `#[path]` in doc comment!)
    std::thread::sleep(std::time::Duration::from_millis(25));
    write_test_file(
        &ws.join("src/alpha.rs"),
        "/// Doc mentioning `#![cfg(unix)]` and `#[path = \"fake.rs\"]`\nuse crate::beta::Beta;\npub struct Alpha { pub x: u32 }\nimpl Alpha { pub fn new(x: u32) -> Self { Self { x: x + 1 } } }\npub fn a_val() -> u32 { Beta::one() + 2 }\n",
    );
    let r1 = refresh_workspace_incremental(&inc_opts).unwrap();
    assert!(r1.incremental);
    assert_world_equiv("1-leaf-body");

    // 2. Signature + new struct + new impl + new import in leaf `alpha.rs`
    std::thread::sleep(std::time::Duration::from_millis(25));
    write_test_file(
        &ws.join("src/alpha.rs"),
        "use crate::beta::Beta;\nuse crate::nested::child::Child;\npub struct Alpha { pub x: u32 }\npub struct AlphaExtra;\nimpl Alpha { pub fn new(x: u32) -> Self { Self { x } } }\nimpl AlphaExtra { pub fn mk() -> Child { Child } }\npub fn a_val() -> u32 { Beta::one() }\n",
    );
    let r2 = refresh_workspace_incremental(&inc_opts).unwrap();
    assert!(r2.incremental);
    assert_world_equiv("2-leaf-sig-impl-import");

    // 3. Multi-file edit (`beta.rs` + `nested/mod.rs` keeping outline `mod child;` invariant)
    std::thread::sleep(std::time::Duration::from_millis(25));
    write_test_file(
        &ws.join("src/beta.rs"),
        "#[derive(Debug, Clone)]\npub struct Beta;\nimpl Beta { pub fn one() -> u32 { 1 } pub fn two() -> u32 { 2 } }\npub fn b_val() -> u32 { Beta::two() }\n",
    );
    write_test_file(
        &ws.join("src/nested/mod.rs"),
        "pub fn before_mod_decl() -> u32 { 7 }\npub mod child;\npub fn nested_top() -> u32 { child::child_val() + before_mod_decl() }\n",
    );
    let r3 = refresh_workspace_incremental(&inc_opts).unwrap();
    assert!(r3.incremental);
    assert_world_equiv("3-multi-file-with-outline-mod-shift");

    // 4. Crate root `src/lib.rs` edit shifting outline mod def_ids (`alpha`, `beta`, `nested`)
    std::thread::sleep(std::time::Duration::from_millis(25));
    write_test_file(
        &ws.join("src/lib.rs"),
        "pub struct RootBanner;\npub mod alpha;\npub mod beta;\npub mod nested;\npub fn root_fn() -> u32 { alpha::a_val() + beta::b_val() }\n",
    );
    let r4 = refresh_workspace_incremental(&inc_opts).unwrap();
    assert!(r4.incremental);
    assert_world_equiv("4-root-lib-shift");

    // 4b. Changing outline `mod beta;` visibility (`pub mod beta;` -> `pub(crate) mod beta;`
    //     -> `pub(in crate) mod beta;` -> private `mod nested;`) keeps exact incremental parity
    //     without falling back to full crate re-extraction.
    std::thread::sleep(std::time::Duration::from_millis(25));
    write_test_file(
        &ws.join("src/lib.rs"),
        "pub struct RootBanner;\npub mod alpha;\npub(crate) mod beta;\npub mod nested;\npub fn root_fn() -> u32 { alpha::a_val() + beta::b_val() }\n",
    );
    let r4b = refresh_workspace_incremental(&inc_opts).unwrap();
    assert!(r4b.incremental);
    assert_world_equiv("4b-outline-mod-vis-change");

    std::thread::sleep(std::time::Duration::from_millis(25));
    write_test_file(
        &ws.join("src/lib.rs"),
        "pub struct RootBanner;\npub mod alpha;\npub(in crate) mod beta;\n#[cfg(all())]\nmod nested;\npub fn root_fn() -> u32 { alpha::a_val() + beta::b_val() }\n",
    );
    let r4c = refresh_workspace_incremental(&inc_opts).unwrap();
    assert!(r4c.incremental);
    assert_world_equiv("4c-outline-mod-pub-in-and-private-vis");

    // 5. Adding real `#![cfg(any())]` to `alpha.rs` -> safely falls back to full crate extract!
    std::thread::sleep(std::time::Duration::from_millis(25));
    write_test_file(
        &ws.join("src/alpha.rs"),
        "#![cfg(any())]\npub struct GatedOut;\n",
    );
    let r5 = refresh_workspace_incremental(&inc_opts).unwrap();
    assert!(r5.incremental);
    assert_world_equiv("5-inner-cfg-fallback");

    // 6. Removing `#![cfg(any())]` and adding a real `macro_rules!` -> safely falls back!
    std::thread::sleep(std::time::Duration::from_millis(25));
    write_test_file(
        &ws.join("src/alpha.rs"),
        "macro_rules! gen_alpha { ($n:ident) => { pub struct $n; }; }\ngen_alpha!(FromMacro);\npub fn a_val() -> u32 { 9 }\n",
    );
    let r6 = refresh_workspace_incremental(&inc_opts).unwrap();
    assert!(r6.incremental);
    assert_world_equiv("6-macro-rules-fallback");
}

#[test]
fn p0_1_macro_introduced_submodule_expands_nested_macros_and_excludes_orphans() {
    let tmp = TempDirGuard::new("p0_1_macro_submod");
    let ws = tmp.path().join("ws");

    write_test_file(
        &ws.join("Cargo.toml"),
        "[package]\nname = \"test_macro\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\
         [dependencies]\ndep = { path = \"dep\" }\n",
    );
    write_test_file(
        &ws.join("src/lib.rs"),
        "pub fn read() -> u32 { dep::PLAIN + dep::VIA_MACRO + dep::DEEP_CONST }\n",
    );
    write_test_file(
        &ws.join("dep/Cargo.toml"),
        "[package]\nname = \"dep\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    );
    write_test_file(
        &ws.join("dep/src/lib.rs"),
        "macro_rules! expose { () => { mod api; pub use api::*; mod l1; pub use l1::*; } }\n\
         expose!();\n",
    );
    write_test_file(
        &ws.join("dep/src/api.rs"),
        "pub const PLAIN: u32 = 1;\n\
         macro_rules! emit { () => { pub const VIA_MACRO: u32 = 2; } }\n\
         emit!();\n",
    );
    // 6-level macro-introduced submodule chain (like libc unix/linux_like/linux/gnu/b64/x86_64).
    write_test_file(
        &ws.join("dep/src/l1/mod.rs"),
        "macro_rules! m1 { () => { mod l2; pub use l2::*; } }\nm1!();\n",
    );
    write_test_file(
        &ws.join("dep/src/l1/l2/mod.rs"),
        "macro_rules! m2 { () => { mod l3; pub use l3::*; } }\nm2!();\n",
    );
    write_test_file(
        &ws.join("dep/src/l1/l2/l3/mod.rs"),
        "macro_rules! m3 { () => { mod l4; pub use l4::*; } }\nm3!();\n",
    );
    write_test_file(
        &ws.join("dep/src/l1/l2/l3/l4/mod.rs"),
        "macro_rules! m4 { () => { mod l5; pub use l5::*; } }\nm4!();\n",
    );
    write_test_file(
        &ws.join("dep/src/l1/l2/l3/l4/l5/mod.rs"),
        "macro_rules! m5 { () => { mod l6; pub use l6::*; } }\nm5!();\n",
    );
    write_test_file(
        &ws.join("dep/src/l1/l2/l3/l4/l5/l6.rs"),
        "macro_rules! m6 { () => { pub const DEEP_CONST: u32 = 6; } }\nm6!();\n",
    );
    // Unattached orphan file with its own macro call: must remain excluded!
    write_test_file(
        &ws.join("dep/src/orphan.rs"),
        "macro_rules! bad { () => { pub const ORPHAN_MAC: u32 = 99; } }\nbad!();\n",
    );

    let world_path = tmp.path().join("world.ridx");
    let opts = IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: tmp.path().join("shards"),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    };
    index_workspace(&opts).expect("index workspace");
    let world = MmapWorld::open(&world_path).expect("open world");

    assert!(
        !world.lookup_exact_symbol("PLAIN").is_empty(),
        "PLAIN must be indexed"
    );
    assert!(
        !world.lookup_exact_symbol("VIA_MACRO").is_empty(),
        "VIA_MACRO inside macro-introduced submodule must be indexed"
    );
    assert!(
        !world.lookup_exact_symbol("DEEP_CONST").is_empty(),
        "DEEP_CONST at 6-level macro submodule chain must be indexed"
    );
    assert!(
        world.lookup_exact_symbol("ORPHAN_MAC").is_empty(),
        "orphan file macro must remain excluded"
    );

    // Verify PLAIN and VIA_MACRO are properly owned by `mod api`, not stranded at MOD_ROOT.
    let dep_cid = world.find_crate_by_name("dep").expect("dep crate");
    let dep_shard = MmapShard::open(&world.shard_path_for(dep_cid).unwrap()).unwrap();
    let view = dep_shard.view();
    let defs = view.defs();
    let mod_api = defs
        .iter()
        .position(|d| unpack_kind(d.kind_flags) == DefKind::Module && view.def_name(d) == "api")
        .expect("mod api def") as u32;
    let plain_def = defs
        .iter()
        .find(|d| view.def_name(d) == "PLAIN")
        .expect("PLAIN def");
    let via_def = defs
        .iter()
        .find(|d| view.def_name(d) == "VIA_MACRO")
        .expect("VIA_MACRO def");
    assert_eq!(
        plain_def.parent_def, mod_api,
        "PLAIN must belong to mod api"
    );
    assert_eq!(
        via_def.parent_def, mod_api,
        "VIA_MACRO must belong to mod api"
    );
}

#[test]
fn p0_4_world_stamp_and_plan_invalidate_on_excluded_path_dep_manifest_change() {
    let tmp = TempDirGuard::new("p0_4_excl_path_stamp");
    let ws = tmp.path().join("ws");

    write_test_file(
        &ws.join("Cargo.toml"),
        "[workspace]\nmembers = [\"app\"]\nexclude = [\"other\"]\nresolver = \"2\"\n",
    );
    write_test_file(
        &ws.join("app/Cargo.toml"),
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\
         [dependencies]\nother = { path = \"../other\" }\n",
    );
    write_test_file(
        &ws.join("app/src/lib.rs"),
        "pub fn run() -> u32 { other::external() }\n",
    );
    let other_toml = ws.join("other/Cargo.toml");
    write_test_file(
        &other_toml,
        "[package]\nname = \"other\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    );
    write_test_file(
        &ws.join("other/src/lib.rs"),
        "pub fn external() -> u32 { 1 }\n",
    );
    write_test_file(
        &ws.join("other/src/new.rs"),
        "// new root\npub fn external() -> u32 { 2 }\n",
    );

    let world_path = tmp.path().join("world.ridx");
    let opts = IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: tmp.path().join("shards"),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    };
    index_workspace(&opts).expect("initial index");
    assert!(is_world_fresh_for_config(
        &world_path,
        &opts.manifest_path,
        false,
        false,
        &opts.cargo_cfg,
    ));

    // Change excluded path dependency's `[lib] path` to `src/new.rs`.
    std::thread::sleep(std::time::Duration::from_millis(20));
    write_test_file(
        &other_toml,
        "[package]\nname = \"other\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\
         [lib]\npath = \"src/new.rs\"\n",
    );

    assert!(
        !is_world_fresh_for_config(
            &world_path,
            &opts.manifest_path,
            false,
            false,
            &opts.cargo_cfg,
        ),
        "stamp must become stale when excluded direct path dep Cargo.toml changes"
    );

    refresh_workspace_incremental(&opts).expect("refresh after lib path change");
    let world = MmapWorld::open(&world_path).expect("open refreshed world");
    let other_cid = world.find_crate_by_name("other").expect("other crate");
    let other_shard = MmapShard::open(&world.shard_path_for(other_cid).unwrap()).unwrap();
    let root_path = other_shard.view().file_path(0).replace('\\', "/");
    assert!(
        root_path.ends_with("other/src/new.rs"),
        "other crate root must update to new.rs, got {root_path}"
    );
}

#[test]
fn p0_5_semantic_version_bumped_and_rejects_v5_upgrade_artifacts() {
    const {
        assert!(FORMAT_VERSION == 1);
        assert!(SEMANTIC_VERSION == 1);
        assert!(PLAN_VERSION == 1);
        assert!(PLAN_BIN_VERSION == 2);
        assert!(STAMP_VERSION == 1);
    }

    let tmp = TempDirGuard::new("p0_5_sem_ver");
    let ws = tmp.path().join("ws");
    write_test_file(
        &ws.join("Cargo.toml"),
        "[package]\nname = \"probe\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    );
    write_test_file(&ws.join("src/lib.rs"), "pub struct Unit;\n");

    let world_path = tmp.path().join("world.ridx");
    let opts = IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: tmp.path().join("shards"),
        include_std: false,
        threads: 1,
        allow_proc_macros: false,
        ..Default::default()
    };
    index_workspace(&opts).expect("build world");

    // Mismatch companion plan.json and world.ridx.stamp semantic_version (e.g. legacy v5).
    let mut plan = IndexPlan::load(&world_path).expect("load plan");
    plan.semantic_version = 5;
    plan.save(&world_path).expect("save mismatched plan");
    let stamp_p = world_stamp_path(&world_path);
    let stamp_txt = fs::read_to_string(&stamp_p).unwrap();
    let old_hdr = format!("{STAMP_MAGIC} {FORMAT_VERSION} {SEMANTIC_VERSION} ");
    let v5_hdr = format!("{STAMP_MAGIC} {FORMAT_VERSION} 5 ");
    fs::write(&stamp_p, stamp_txt.replacen(&old_hdr, &v5_hdr, 1)).unwrap();

    assert!(
        matches!(
            check_world_identity(
                &world_path,
                &opts.manifest_path,
                false,
                false,
                &opts.cargo_cfg
            ),
            WorldIdentityCheck::Incompatible { .. }
        ),
        "v5 world/plan/stamp must be rejected as Incompatible on startup"
    );
    assert!(
        !is_world_fresh_for_config(
            &world_path,
            &opts.manifest_path,
            false,
            false,
            &opts.cargo_cfg,
        ),
        "v5 stamp must not be treated as fresh"
    );
}

#[cfg(unix)]
#[test]
fn degraded_world_reuse_shares_same_inode_and_survives_peer_unlink() {
    use crate::incremental::degraded_cache_paths;
    use std::os::unix::fs::MetadataExt;

    let tmp = TempDirGuard::new("degraded_hardlink_inode");
    let ws = tmp.path().join("ws");
    write_test_file(
        &ws.join("Cargo.toml"),
        "[workspace]\nmembers = [\"app\"]\nresolver = \"2\"\n",
    );
    write_test_file(
        &ws.join("app/Cargo.toml"),
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nrsym-fixture-ghost-dep = \"=0.0.0\"\n",
    );
    write_test_file(&ws.join("app/src/lib.rs"), "pub fn ping() -> u32 { 1 }\n");

    let opts = IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: ws.join(".rsym/world.ridx"),
        shards_dir: tmp.path().join("shards"),
        include_std: false,
        threads: 2,
        ..Default::default()
    };
    let deg1 = ws.join(".rsym/degraded-win1.ridx");
    let deg2 = ws.join(".rsym/degraded-win2.ridx");

    let r1 = refresh_workspace_for_lsp(&opts, &deg1).unwrap();
    assert_eq!(r1.completeness, IndexCompleteness::WorkspaceOnly);
    let r2 = refresh_workspace_for_lsp(&opts, &deg2).unwrap();
    assert_eq!(r2.completeness, IndexCompleteness::WorkspaceOnly);
    assert!(r2.incremental, "second window should reuse degraded cache");

    let (_, shared) = degraded_cache_paths(&opts.world_path);
    let ino1 = fs::metadata(&deg1).unwrap().ino();
    let ino2 = fs::metadata(&deg2).unwrap().ino();
    let ino_shared = fs::metadata(&shared).unwrap().ino();
    assert_eq!(
        ino1, ino_shared,
        "window 1 degraded world must share inode with degraded-shared.ridx"
    );
    assert_eq!(
        ino2, ino_shared,
        "window 2 degraded world must share inode with window 1 and degraded-shared.ridx"
    );

    // Unlinking window 1's degraded world must leave window 2's mmap valid.
    let w2 = MmapWorld::open(&deg2).unwrap();
    fs::remove_file(&deg1).unwrap();
    assert!(w2.crates().iter().any(|c| w2.str_at(c.name_off) == "app"));
    assert!(shared.is_file());
}

#[test]
fn transitive_cfg_propagates_depth_ge_2_inner_root_and_incremental_patch() {
    let tmp = TempDirGuard::new("transitive_cfg_depth2");
    let ws = tmp.path().join("ws");
    write_test_file(
        &ws.join("Cargo.toml"),
        "[package]\nname = \"gate_app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\
         [features]\ndefault = []\nbalance = []\ninline_gate = []\nlimit = []\n",
    );
    write_test_file(
        &ws.join("src/lib.rs"),
        "pub mod always;\n\
         #[cfg(feature = \"balance\")]\npub mod balance;\n\
         #[cfg(feature = \"inline_gate\")]\npub mod wrapped {\n    pub mod leaf;\n}\n",
    );
    write_test_file(&ws.join("src/always.rs"), "pub struct AlwaysOn;\n");
    write_test_file(
        &ws.join("src/balance/mod.rs"),
        "pub mod p2c;\npub fn balance_helper() -> u32 { 1 }\n",
    );
    write_test_file(&ws.join("src/balance/p2c/mod.rs"), "pub mod layer;\n");
    write_test_file(
        &ws.join("src/balance/p2c/layer.rs"),
        "pub struct BalanceLayer;\npub fn score() -> u32 { 7 }\n",
    );
    write_test_file(&ws.join("src/wrapped/leaf.rs"), "pub struct WrappedLeaf;\n");
    write_test_file(
        &ws.join("tests/limit/main.rs"),
        "#![cfg(feature = \"limit\")]\nmod concurrency;\nmod rate;\n",
    );
    write_test_file(
        &ws.join("tests/limit/concurrency.rs"),
        "pub fn conc_helper() {}\n",
    );
    write_test_file(&ws.join("tests/limit/rate.rs"), "pub fn rate_helper() {}\n");

    let inspect_file_active =
        |world: &MmapWorld, crate_name: &str, suffix: &str| -> (bool, String) {
            let cid = world
                .crates()
                .iter()
                .position(|c| world.str_at(c.name_off) == crate_name)
                .unwrap_or_else(|| panic!("missing crate {crate_name}"))
                as u16;
            let sp = world.shard_path_for(cid).unwrap();
            let shard = rsym_store::MmapShard::open(&sp).unwrap();
            let view = shard.view();
            for (fid, fe) in view.files().iter().enumerate() {
                let path = view.file_path(fid as u16);
                if Path::new(path).ends_with(suffix) {
                    assert_eq!(
                        fe.file_flags & rsym_store::FILE_FLAG_UNATTACHED,
                        0,
                        "{crate_name}:{suffix} must be attached"
                    );
                    let cfg_id = (fe.file_flags >> 16) as u16;
                    return (
                        world.is_cfg_active(cid, cfg_id),
                        view.cfg_expr(cfg_id).to_owned(),
                    );
                }
            }
            panic!("missing file {suffix} in crate {crate_name}");
        };

    // 1. Default features: depth >= 2 `balance/p2c/layer.rs`, inline-gated `wrapped/leaf.rs`,
    //    and inner `#![cfg(feature = "limit")]` test children are all transitively inactive.
    let world_def = tmp.path().join("w_def/world.ridx");
    fs::create_dir_all(world_def.parent().unwrap()).unwrap();
    let shards_dir = tmp.path().join("shards");
    let opts_def = IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_def.clone(),
        shards_dir: shards_dir.clone(),
        include_std: false,
        allow_proc_macros: false,
        threads: 2,
        cargo_cfg: CargoConfig::default(),
    };
    index_workspace(&opts_def).expect("default-features index");
    let w_def = MmapWorld::open(&world_def).unwrap();
    assert_eq!(
        inspect_file_active(&w_def, "gate_app", "src/always.rs"),
        (true, String::new())
    );
    for suffix in [
        "src/balance/mod.rs",
        "src/balance/p2c/mod.rs",
        "src/balance/p2c/layer.rs",
    ] {
        let (active, expr) = inspect_file_active(&w_def, "gate_app", suffix);
        assert!(
            !active,
            "{suffix} must be inactive under default features (cfg={expr:?})"
        );
        assert!(
            expr.contains("balance"),
            "{suffix} must inherit balance cfg: {expr:?}"
        );
    }
    let (wrapped_act, wrapped_expr) =
        inspect_file_active(&w_def, "gate_app", "src/wrapped/leaf.rs");
    assert!(
        !wrapped_act,
        "wrapped/leaf.rs must inherit inline mod cfg: {wrapped_expr:?}"
    );
    assert!(wrapped_expr.contains("inline_gate"));
    for suffix in [
        "tests/limit/main.rs",
        "tests/limit/concurrency.rs",
        "tests/limit/rate.rs",
    ] {
        let (active, expr) = inspect_file_active(&w_def, "limit", suffix);
        assert!(
            !active,
            "{suffix} must inherit root #![cfg(feature = \"limit\")]: {expr:?}"
        );
        assert!(expr.contains("limit"));
    }

    // 2. Explicit `--features balance,limit`: balance/** & tests/limit/** active; wrapped/leaf inactive.
    let world_feat = tmp.path().join("w_feat/world.ridx");
    fs::create_dir_all(world_feat.parent().unwrap()).unwrap();
    let opts_feat = IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_feat.clone(),
        shards_dir: shards_dir.clone(),
        include_std: false,
        allow_proc_macros: false,
        threads: 2,
        cargo_cfg: CargoConfig {
            features: vec!["balance".to_owned(), "limit".to_owned()],
            ..Default::default()
        },
    };
    index_workspace(&opts_feat).expect("explicit-features index");
    let w_feat = MmapWorld::open(&world_feat).unwrap();
    assert!(inspect_file_active(&w_feat, "gate_app", "src/balance/p2c/layer.rs").0);
    assert!(!inspect_file_active(&w_feat, "gate_app", "src/wrapped/leaf.rs").0);
    assert!(inspect_file_active(&w_feat, "limit", "tests/limit/concurrency.rs").0);
    assert!(inspect_file_active(&w_feat, "limit", "tests/limit/rate.rs").0);

    // 3. `--all-features`: every gated subtree becomes active.
    let world_all = tmp.path().join("w_all/world.ridx");
    fs::create_dir_all(world_all.parent().unwrap()).unwrap();
    let opts_all = IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_all.clone(),
        shards_dir: shards_dir.clone(),
        include_std: false,
        allow_proc_macros: false,
        threads: 2,
        cargo_cfg: CargoConfig {
            all_features: true,
            ..Default::default()
        },
    };
    index_workspace(&opts_all).expect("all-features index");
    let w_all = MmapWorld::open(&world_all).unwrap();
    assert!(inspect_file_active(&w_all, "gate_app", "src/balance/p2c/layer.rs").0);
    assert!(inspect_file_active(&w_all, "gate_app", "src/wrapped/leaf.rs").0);
    assert!(inspect_file_active(&w_all, "limit", "tests/limit/rate.rs").0);

    // 4. Per-file incremental patch on depth-3 cfg-gated leaf AND mid-level mod file preserves
    //    exact transitive `file_flags` matching cold rebuild!
    std::thread::sleep(std::time::Duration::from_millis(25));
    write_test_file(
        &ws.join("src/balance/p2c/layer.rs"),
        "pub struct BalanceLayer;\npub fn score() -> u32 { 42 }\n",
    );
    write_test_file(
        &ws.join("src/balance/mod.rs"),
        "pub mod p2c;\npub fn balance_helper() -> u32 { 99 }\n",
    );
    let r_inc = refresh_workspace_incremental(&opts_def).expect("incremental depth-3 patch");
    assert!(r_inc.incremental, "expected incremental refresh: {r_inc:?}");
    let w_inc = MmapWorld::open(&world_def).unwrap();
    let world_cold = tmp.path().join("w_cold/world.ridx");
    fs::create_dir_all(world_cold.parent().unwrap()).unwrap();
    let opts_cold = IndexOptions {
        world_path: world_cold.clone(),
        ..opts_def.clone()
    };
    index_workspace(&opts_cold).expect("cold rebuild after depth-3 edit");
    let w_cold = MmapWorld::open(&world_cold).unwrap();
    for suffix in [
        "src/always.rs",
        "src/balance/mod.rs",
        "src/balance/p2c/mod.rs",
        "src/balance/p2c/layer.rs",
        "src/wrapped/leaf.rs",
    ] {
        let inc_state = inspect_file_active(&w_inc, "gate_app", suffix);
        let cold_state = inspect_file_active(&w_cold, "gate_app", suffix);
        assert_eq!(
            inc_state, cold_state,
            "incremental patch file cfg must match cold rebuild on {suffix}"
        );
    }
}

#[test]
fn integration_test_discovers_out_of_line_support_mods_without_stealing_siblings() {
    let tmp = TempDirGuard::new("itest_support_mods");
    let ws = tmp.path().join("ws");
    write_test_file(
        &ws.join("Cargo.toml"),
        "[package]\nname = \"itest_pkg\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    );
    write_test_file(&ws.join("src/lib.rs"), "pub fn core_val() -> u32 { 1 }\n");
    write_test_file(
        &ws.join("tests/foo.rs"),
        "mod support;\n#[test]\nfn test_foo() { let _ = support::helper::assist(); }\n",
    );
    write_test_file(
        &ws.join("tests/bar.rs"),
        "#[test]\nfn test_bar() { assert_eq!(itest_pkg::core_val(), 1); }\n",
    );
    write_test_file(&ws.join("tests/support/mod.rs"), "pub mod helper;\n");
    write_test_file(
        &ws.join("tests/support/helper.rs"),
        "pub fn assist() -> u32 { 42 }\n",
    );

    let world_path = tmp.path().join("world.ridx");
    let opts = IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: tmp.path().join("shards"),
        include_std: false,
        allow_proc_macros: false,
        threads: 2,
        cargo_cfg: CargoConfig::default(),
    };
    index_workspace(&opts).expect("index itest workspace");
    let world = MmapWorld::open(&world_path).unwrap();

    let crate_files = |name: &str| -> Vec<(String, bool)> {
        let cid = world
            .crates()
            .iter()
            .position(|c| world.str_at(c.name_off) == name)
            .unwrap_or_else(|| panic!("missing crate {name}")) as u16;
        let sp = world.shard_path_for(cid).unwrap();
        let shard = rsym_store::MmapShard::open(&sp).unwrap();
        let view = shard.view();
        view.files()
            .iter()
            .enumerate()
            .map(|(fid, fe)| {
                (
                    view.file_path(fid as u16).to_owned(),
                    (fe.file_flags & rsym_store::FILE_FLAG_UNATTACHED) == 0,
                )
            })
            .collect()
    };

    let foo_files = crate_files("foo");
    assert!(
        foo_files
            .iter()
            .any(|(p, att)| Path::new(p).ends_with("tests/support/mod.rs") && *att),
        "foo must attach tests/support/mod.rs: {foo_files:?}"
    );
    assert!(
        foo_files
            .iter()
            .any(|(p, att)| Path::new(p).ends_with("tests/support/helper.rs") && *att),
        "foo must attach tests/support/helper.rs: {foo_files:?}"
    );
    assert!(
        !foo_files
            .iter()
            .any(|(p, _)| Path::new(p).ends_with("tests/bar.rs")),
        "foo must not steal sibling tests/bar.rs: {foo_files:?}"
    );

    let bar_files = crate_files("bar");
    assert_eq!(
        bar_files.len(),
        1,
        "bar should own only tests/bar.rs: {bar_files:?}"
    );
    assert!(Path::new(&bar_files[0].0).ends_with("tests/bar.rs") && bar_files[0].1);
}

#[test]
fn external_macro_export_is_cached_and_expanded_plus_l1_derive_stubs() {
    let dir = TempDirGuard::new("ext_macro_export_and_l1_derives");
    let ext_dep = dir.path().join("ext_mac_dep");
    fs::create_dir_all(ext_dep.join("src")).unwrap();
    fs::write(
        ext_dep.join("Cargo.toml"),
        "[package]\nname = \"ext_mac_dep\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(
        ext_dep.join("src/lib.rs"),
        r#"
#[macro_export]
macro_rules! define_ext_service {
($name:ident) => {
    pub struct $name {
        pub id: u32,
    }
    impl $name {
        pub fn service_tag(&self) -> u32 { self.id }
    }
};
}
"#,
    )
    .unwrap();

    let ws = dir.path().join("app");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        format!(
            "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\next_mac_dep = {{ path = \"{}\" }}\n",
            ext_dep.display().to_string().replace('\\', "/")
        ),
    )
    .unwrap();
    fs::write(
        ws.join("src/lib.rs"),
        r#"
ext_mac_dep::define_ext_service!(GeneratedRpc);

#[derive(Parser, Component, Reflect, FromRef, Message)]
pub struct MyCliNode {
pub name: String,
}
"#,
    )
    .unwrap();

    let world_path = ws.join(".rsym/world.ridx");
    let shards_dir = dir.path().join("shards");
    let opts = IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: shards_dir.clone(),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    };
    index_workspace(&opts).unwrap();

    // 1. Disk cache entry written under `<shards_dir>/ext_macros/`.
    let ext_cache_dir = shards_dir.join("ext_macros");
    let cached_files: Vec<_> = fs::read_dir(&ext_cache_dir)
        .unwrap()
        .filter_map(Result::ok)
        .collect();
    assert!(
        !cached_files.is_empty(),
        "expected cached external macro_export json in {}",
        ext_cache_dir.display()
    );

    // 2. External `#[macro_export]` expanded into `app` shard (`GeneratedRpc` + `service_tag`).
    let world = MmapWorld::open(&world_path).unwrap();
    let sym_hit = |name: &str| !world.lookup_exact_symbol(name).is_empty();
    assert!(
        sym_hit("GeneratedRpc"),
        "external #[macro_export] must synthesize GeneratedRpc"
    );
    assert!(
        sym_hit("service_tag"),
        "external #[macro_export] must synthesize service_tag"
    );

    // 3. L1 zero-execution derive stubs synthesized impls for clap/bevy/axum/prost traits!
    let self_fp = rsym_store::hash64_str("MyCliNode");
    let impl_trait_keys: Vec<u64> = world
        .impls_for_self_ty(self_fp)
        .iter()
        .map(|r| r.trait_key)
        .collect();
    for tr in [
        "Parser",
        "FromArgMatches",
        "CommandFactory",
        "Component",
        "Reflect",
        "TypePath",
        "FromRef",
        "Message",
    ] {
        assert!(
            impl_trait_keys.contains(&rsym_store::hash64_str(tr)),
            "expected L1 derive trait impl `{tr}` on MyCliNode"
        );
    }
}

#[test]
fn plan_bin_adversarial_corruption_deletion_and_json_drift_fallback_cleanly() {
    let tmp = TempDirGuard::new("plan_bin_adversarial");
    let ws = tmp.path().join("ws");
    write_test_file(
        &ws.join("Cargo.toml"),
        "[package]\nname = \"pbin_adv\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    );
    write_test_file(
        &ws.join("src/lib.rs"),
        "pub mod helper;\npub fn alpha() -> u32 { helper::shared() }\n",
    );
    write_test_file(
        &ws.join("src/helper.rs"),
        "pub fn shared() -> u32 { 1 }\npub fn dup_name() -> u32 { 2 }\n",
    );

    let world_path = ws.join(".rsym/world.ridx");
    let plan_json = ws.join(".rsym/plan.json");
    let plan_bin = ws.join(".rsym/plan.bin");
    let opts = IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: tmp.path().join("shards"),
        include_std: false,
        threads: 2,
        ..Default::default()
    };

    // 1. Initial build creates both plan.json and plan.bin.
    index_workspace(&opts).unwrap();
    assert!(plan_json.is_file());
    assert!(plan_bin.is_file());
    let orig_json_len = fs::metadata(&plan_json).unwrap().len();

    // 2. Incremental `.rs`-only save updates plan.bin WITHOUT rewriting plan.json.
    std::thread::sleep(std::time::Duration::from_millis(25));
    write_test_file(
        &ws.join("src/lib.rs"),
        "pub mod helper;\npub fn alpha() -> u32 { helper::shared() + 1 }\npub fn dup_name() -> u32 { 3 }\n",
    );
    let r_inc = refresh_workspace_incremental(&opts).unwrap();
    assert!(r_inc.incremental);
    assert_eq!(fs::metadata(&plan_json).unwrap().len(), orig_json_len);
    assert!(
        IndexPlan::load(&world_path).is_some(),
        "plan.bin should load cleanly after incremental save"
    );

    // 3. Corrupt plan.bin (flip checksum byte) AND edit a `.rs` file -> `load_plan` rejects
    //    plan.bin, `plan.json` has stale world_sig, so `refresh_workspace_incremental` cleanly
    //    recovers via full rebuild!
    let mut bin_bytes = fs::read(&plan_bin).unwrap();
    let last = bin_bytes.len() - 1;
    bin_bytes[last] ^= 0xFF;
    fs::write(&plan_bin, &bin_bytes).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(25));
    write_test_file(
        &ws.join("src/lib.rs"),
        "pub mod helper;\npub fn alpha() -> u32 { helper::shared() + 2 }\npub fn dup_name() -> u32 { 3 }\n",
    );
    let r_corrupt = refresh_workspace_incremental(&opts).unwrap();
    assert!(
        !r_corrupt.incremental,
        "corrupted plan.bin after incremental save must trigger clean full rebuild"
    );
    let w_after_corrupt = MmapWorld::open(&world_path).unwrap();
    assert_eq!(
        w_after_corrupt.lookup_exact_symbol("dup_name").len(),
        2,
        "both dup_name symbols across lib.rs and helper.rs must survive recovery"
    );

    // 4. Truncate plan.bin to 4 bytes -> `IndexPlan::load` falls back to matching plan.json!
    fs::write(&plan_bin, b"RSYB").unwrap();
    assert!(
        IndexPlan::load(&world_path).is_some(),
        "truncated plan.bin must fall back cleanly to valid plan.json"
    );

    // 5. Delete plan.json while leaving plan.bin on disk -> `IndexPlan::load` MUST return None!
    fs::remove_file(&plan_json).unwrap();
    assert!(plan_bin.is_file());
    assert!(
        IndexPlan::load(&world_path).is_none(),
        "deleting plan.json must immediately invalidate companion plan.bin"
    );
    assert!(
        IndexPlan::load_identity(&world_path).is_none(),
        "deleting plan.json must immediately invalidate companion plan.bin identity"
    );

    // 6. Edit a `.rs` file with `plan.json` missing -> full refresh restores both plan.json and
    //    plan.bin with 100% intact symbols!
    std::thread::sleep(std::time::Duration::from_millis(25));
    write_test_file(
        &ws.join("src/lib.rs"),
        "pub mod helper;\npub fn alpha() -> u32 { helper::shared() + 3 }\npub fn dup_name() -> u32 { 3 }\n",
    );
    let r_restore = refresh_workspace_incremental(&opts).unwrap();
    assert!(!r_restore.incremental);
    assert!(plan_json.is_file());
    assert!(plan_bin.is_file());
    let w_final = MmapWorld::open(&world_path).unwrap();
    assert_eq!(w_final.lookup_exact_symbol("dup_name").len(), 2);
}

#[test]
fn plan_bin_rejects_same_len_same_mtime_plan_json_version_drift() {
    let tmp = TempDirGuard::new("plan_bin_same_len_mtime_drift");
    let ws = tmp.path().join("ws");
    write_test_file(
        &ws.join("Cargo.toml"),
        "[package]\nname = \"pbin_ver_guard\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    );
    write_test_file(&ws.join("src/lib.rs"), "pub fn stable() -> u32 { 7 }\n");

    let world_path = default_world_path(&ws);
    let plan_json = world_path.parent().unwrap().join("plan.json");
    let plan_bin = world_path.parent().unwrap().join("plan.bin");
    let opts = IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: tmp.path().join("shards"),
        include_std: false,
        threads: 2,
        ..Default::default()
    };

    index_workspace(&opts).unwrap();
    assert!(plan_json.is_file() && plan_bin.is_file());
    let orig_bytes = fs::read(&plan_json).unwrap();
    let orig_str = std::str::from_utf8(&orig_bytes).unwrap();
    let orig_mtime = fs::metadata(&plan_json).unwrap().modified().unwrap();
    let orig_sig = crate::stat_file_sig(&plan_json).unwrap();

    // Mutate `semantic_version`, `format_version`, and `plan_version` in `plan.json` while
    // preserving BOTH exact byte length AND exact filesystem mtime: `plan.bin` MUST detect the
    // content drift and refuse to serve stale cached state!
    for (needle, replacement) in [
        (
            format!("\"semantic_version\":{SEMANTIC_VERSION}"),
            format!("\"semantic_version\":{}", SEMANTIC_VERSION + 1),
        ),
        (
            format!("\"format_version\":{FORMAT_VERSION}"),
            format!("\"format_version\":{}", FORMAT_VERSION + 1),
        ),
        (
            format!("\"plan_version\":{PLAN_VERSION}"),
            format!("\"plan_version\":{}", PLAN_VERSION + 1),
        ),
    ] {
        assert_eq!(needle.len(), replacement.len());
        assert!(
            orig_str.contains(&needle),
            "missing `{needle}` in plan.json"
        );
        let mutated = orig_str.replacen(&needle, &replacement, 1);
        assert_eq!(mutated.len(), orig_bytes.len());
        fs::write(&plan_json, mutated.as_bytes()).unwrap();
        fs::OpenOptions::new()
            .write(true)
            .open(&plan_json)
            .unwrap()
            .set_modified(orig_mtime)
            .unwrap();
        assert_eq!(
            crate::stat_file_sig(&plan_json),
            Some(orig_sig),
            "test invariant: file length and mtime must stay identical"
        );
        assert!(
            IndexPlan::load(&world_path).is_none(),
            "plan.bin must reject same-len/same-mtime `{needle}` -> `{replacement}` drift"
        );
        assert!(
            IndexPlan::load_identity(&world_path).is_none(),
            "plan.bin identity must reject same-len/same-mtime `{needle}` -> `{replacement}` drift"
        );
    }

    // Restoring exact original `plan.json` bytes + mtime resumes fast `plan.bin` loading cleanly.
    fs::write(&plan_json, &orig_bytes).unwrap();
    fs::OpenOptions::new()
        .write(true)
        .open(&plan_json)
        .unwrap()
        .set_modified(orig_mtime)
        .unwrap();
    assert!(IndexPlan::load(&world_path).is_some());
    assert!(IndexPlan::load_identity(&world_path).is_some());
}

#[test]
fn incremental_patch_unattached_test_file_matches_cold_parity() {
    let dir = TempDirGuard::new("unattached_patch_parity");
    let ws = dir.path().join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::create_dir_all(ws.join("tests")).unwrap();
    write_test_file(
        &ws.join("Cargo.toml"),
        "[package]\nname = \"unatt_demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    );
    write_test_file(
        &ws.join("src/lib.rs"),
        "pub mod helper;\nuse std::collections::HashMap;\npub mod inline_sub { use std::fmt::Debug; pub fn dbg_ok<T: Debug>(_: T) {} }\npub fn root_fn() -> usize { helper::val() + HashMap::<u8, u8>::new().len() }\n",
    );
    write_test_file(&ws.join("src/helper.rs"), "pub fn val() -> usize { 1 }\n");
    write_test_file(
        &ws.join("tests/extra.rs"),
        "use std::collections::BTreeMap;\n#[test]\nfn t_one() { let _ = BTreeMap::<u8, u8>::new(); }\n",
    );
    write_test_file(
        &ws.join("tests/untouched.rs"),
        "use std::collections::HashSet;\n#[cfg(not(target_os = \"none\"))]\nuse std::sync::Arc;\n#[test]\nfn t_untouched() {\n    let mut s = HashSet::new();\n    s.insert(Arc::new(42usize));\n    assert_eq!(s.len(), 1);\n}\n",
    );

    let inc_world = ws.join(".rsym/world.ridx");
    let cold_world = dir.path().join("cold/world.ridx");
    let shards_dir = dir.path().join("shards");
    let opts = IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: inc_world.clone(),
        shards_dir: shards_dir.clone(),
        include_std: false,
        threads: 4,
        ..Default::default()
    };
    index_workspace(&opts).unwrap();

    // Modify BOTH an attached submodule (`src/helper.rs`) AND an unattached test (`tests/extra.rs`)
    std::thread::sleep(std::time::Duration::from_millis(25));
    write_test_file(
        &ws.join("src/helper.rs"),
        "pub fn val() -> usize { 2 }\npub fn added_helper() -> usize { 3 }\n",
    );
    write_test_file(
        &ws.join("tests/extra.rs"),
        "use std::collections::VecDeque;\n#[test]\nfn t_one() { let _ = VecDeque::<u8>::new(); }\n#[test]\nfn t_two() { let _ = unatt_demo::helper::added_helper(); }\n",
    );

    let r_inc = try_refresh_workspace_incremental_fast_only(&opts)
        .unwrap()
        .expect("editing unattached test + attached submodule must stay on fast incremental path");
    assert!(r_inc.incremental);

    let cold_opts = IndexOptions {
        world_path: cold_world.clone(),
        ..opts.clone()
    };
    let r_cold = index_workspace(&cold_opts).unwrap();
    assert_eq!(r_inc.defs, r_cold.defs, "def count parity");
    assert_eq!(r_inc.imports, r_cold.imports, "import count parity");

    let w_inc = MmapWorld::open(&inc_world).unwrap();
    let w_cold = MmapWorld::open(&cold_world).unwrap();
    assert_eq!(
        w_inc.lookup_exact_symbol("added_helper").len(),
        w_cold.lookup_exact_symbol("added_helper").len()
    );
    assert_eq!(
        w_inc.ws_fn_spans().len(),
        w_cold.ws_fn_spans().len(),
        "ws_fn_spans count must match cold build"
    );
    let s_inc = rsym_store::MmapShard::open(&w_inc.shard_path_for(0).unwrap()).unwrap();
    let s_cold = rsym_store::MmapShard::open(&w_cold.shard_path_for(0).unwrap()).unwrap();
    let imp_tuples = |sh: &rsym_store::MmapShard| -> Vec<(String, String, String)> {
        let v = sh.view();
        let defs = v.defs();
        let mut p: Vec<(String, String, String)> = v
            .imports()
            .iter()
            .map(|i| {
                let src_mod = if i.src_mod == u32::MAX {
                    "<root>".to_owned()
                } else {
                    v.def_name(&defs[i.src_mod as usize]).to_owned()
                };
                let cfg = v
                    .cfg_expr(rsym_store::import_cfg_id(i.flags_cfg))
                    .to_owned();
                (src_mod, v.import_path(i).to_owned(), cfg)
            })
            .collect();
        p.sort();
        p
    };
    assert_eq!(
        imp_tuples(&s_inc),
        imp_tuples(&s_cold),
        "root + inline-mod + untouched-unattached imports + cfgs must match cold build 100%"
    );

    // Also test the symmetric direction: edit `src/lib.rs` while both `tests/*.rs` stay untouched!
    drop((s_inc, s_cold, w_inc, w_cold));
    std::thread::sleep(std::time::Duration::from_millis(25));
    write_test_file(
        &ws.join("src/lib.rs"),
        "pub mod helper;\nuse std::collections::HashMap;\nuse std::collections::BTreeSet;\npub mod inline_sub { use std::fmt::Debug; pub fn dbg_ok<T: Debug>(_: T) {} }\npub fn root_fn() -> usize { helper::val() + HashMap::<u8, u8>::new().len() + BTreeSet::<u8>::new().len() }\n",
    );
    let r_inc2 = try_refresh_workspace_incremental_fast_only(&opts)
        .unwrap()
        .expect("editing crate root with untouched unattached tests must stay on fast path");
    assert!(r_inc2.incremental);
    let r_cold2 = index_workspace(&cold_opts).unwrap();
    assert_eq!(r_inc2.defs, r_cold2.defs, "root edit def count parity");
    assert_eq!(
        r_inc2.imports, r_cold2.imports,
        "root edit import count parity"
    );
    let w_inc2 = MmapWorld::open(&inc_world).unwrap();
    let w_cold2 = MmapWorld::open(&cold_world).unwrap();
    let s_inc2 = rsym_store::MmapShard::open(&w_inc2.shard_path_for(0).unwrap()).unwrap();
    let s_cold2 = rsym_store::MmapShard::open(&w_cold2.shard_path_for(0).unwrap()).unwrap();
    assert_eq!(
        imp_tuples(&s_inc2),
        imp_tuples(&s_cold2),
        "root edit must preserve untouched unattached test imports 100%"
    );
}

#[test]
fn outline_mod_visibility_change_explicitly_hits_patch_fast_path_and_cfg_change_falls_back() {
    use crate::plan::IndexPlan;
    use crate::shard::{PatchShardOutcome, WorkspaceShardPatchCtx, try_patch_workspace_shard};

    let dir = TempDirGuard::new("outline_mod_patch_outcome");
    let ws = dir.path().join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    write_test_file(
        &ws.join("Cargo.toml"),
        "[package]\nname = \"modvis\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    );
    write_test_file(
        &ws.join("src/lib.rs"),
        "pub mod alpha;\npub mod beta;\npub fn ping() -> u32 { alpha::a() + beta::b() }\n",
    );
    write_test_file(&ws.join("src/alpha.rs"), "pub fn a() -> u32 { 1 }\n");
    write_test_file(&ws.join("src/beta.rs"), "pub fn b() -> u32 { 2 }\n");

    let world_path = dir.path().join("world.ridx");
    let shards_dir = dir.path().join("shards");
    let opts = IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: shards_dir.clone(),
        include_std: false,
        threads: 2,
        ..Default::default()
    };
    index_workspace(&opts).unwrap();

    let run_patch = |new_lib_src: &str| -> PatchShardOutcome {
        write_test_file(&ws.join("src/lib.rs"), new_lib_src);
        let plan = IndexPlan::load(&world_path).unwrap();
        let old_world = MmapWorld::open(&world_path).unwrap();
        let pc = &plan.crates[0];
        let spec = plan.to_discovered_crate(pc);
        let old_shard_path = old_world.shard_path_for(0).unwrap();
        let macro_ctx = plan.to_macro_ctx(false);
        let mut dirty_paths = rustc_hash::FxHashSet::default();
        dirty_paths.insert(spec.files[0].clone());
        let ws_shards_dir = world_path.parent().unwrap().join("shards");
        let outcome = try_patch_workspace_shard(
            &spec,
            &old_shard_path,
            &pc.file_hashes,
            WorkspaceShardPatchCtx {
                old_world: &old_world,
                dirty_file_paths: &dirty_paths,
                shards_dir: &shards_dir,
                ws_shards_dir: &ws_shards_dir,
                macro_ctx: &macro_ctx,
                toolchain_fp: &plan.toolchain_fp,
            },
            1,
        )
        .unwrap();
        macro_ctx.shutdown();
        outcome
    };

    // 1. Visibility-only outline `mod` change (`pub mod beta;` -> `pub(crate) mod beta;`) MUST
    //    return `PatchShardOutcome::Patched` (true fast-path shard patch, NOT full crate rebuild).
    assert!(
        matches!(
            run_patch(
                "pub mod alpha;\npub(crate) mod beta;\npub fn ping() -> u32 { alpha::a() + beta::b() }\n"
            ),
            PatchShardOutcome::Patched(_)
        ),
        "visibility-only outline mod change must take PatchShardOutcome::Patched"
    );

    // 2. Changing `#[cfg(...)]` on an outline `mod` declaration MUST fall back conservatively.
    assert!(
        matches!(
            run_patch(
                "pub mod alpha;\n#[cfg(all())]\npub mod beta;\npub fn ping() -> u32 { alpha::a() + beta::b() }\n"
            ),
            PatchShardOutcome::FallbackRebuild
        ),
        "cfg-changed outline mod declaration must take PatchShardOutcome::FallbackRebuild"
    );
}

#[test]
fn fallback_rebuild_with_untouched_macro_export_file_stays_incremental() {
    let dir = TempDirGuard::new("untouched_macro_export_fallback");
    let ws = dir.path().join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"mac_ws\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("src/generated.rs"),
        "#[macro_export]\nmacro_rules ! T_ {\n    [+] => { 1u32 };\n}\n",
    )
    .unwrap();
    fs::write(
        ws.join("src/lib.rs"),
        "pub mod generated;\nmacro_rules! local_only { () => { 1u32 }; }\npub fn val() -> u32 { local_only!() }\n",
    )
    .unwrap();

    let world_path = dir.path().join("world.ridx");
    let shards_dir = dir.path().join("shards");
    let opts = IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: shards_dir.clone(),
        include_std: false,
        allow_proc_macros: false,
        threads: 2,
        cargo_cfg: CargoConfig::default(),
    };
    index_workspace_locked(&opts, false, None).unwrap();

    // 1. Edit `src/lib.rs` (which has private `macro_rules! local_only`, forcing per-crate
    //    `FallbackRebuild` -> `build_or_reuse_shard`) WITHOUT touching `src/generated.rs`.
    //    Untouched `src/generated.rs` MUST NOT abort incremental refresh to a full Cargo rebuild.
    std::thread::sleep(std::time::Duration::from_millis(20));
    fs::write(
        ws.join("src/lib.rs"),
        "pub mod generated;\nmacro_rules! local_only { () => { 42u32 }; }\npub fn val() -> u32 { local_only!() }\n",
    )
    .unwrap();
    let inc = try_incremental_refresh_locked_impl(&opts, Instant::now(), false).unwrap();
    assert!(
        inc.is_some(),
        "editing a sibling file without touching #[macro_export] must stay on the incremental path"
    );

    // 2. Adding a REAL `#[macro_export] macro_rules!` to dirty `src/lib.rs` MUST still abort
    //    to full rebuild so downstream crates observe the new exported macro.
    std::thread::sleep(std::time::Duration::from_millis(20));
    fs::write(
        ws.join("src/lib.rs"),
        "pub mod generated;\n#[macro_export]\nmacro_rules! exported_now { () => { 7u32 }; }\npub fn val() -> u32 { 7 }\n",
    )
    .unwrap();
    let inc2 = try_incremental_refresh_locked_impl(&opts, Instant::now(), false).unwrap();
    assert!(
        inc2.is_none(),
        "adding #[macro_export] macro_rules! in a dirty file must still abort to full rebuild"
    );

    // 3. Verify `CrateShardBuilder::has_exported_macro_tokens` public API compatibility.
    let b = crate::extract::CrateShardBuilder::new(
        0,
        "compat".to_owned(),
        true,
        rsym_store::SHARD_KIND_WORKSPACE,
        rsym_parser::Edition::Edition2021,
    );
    assert!(!b.has_exported_macro_tokens);
}

#[test]
fn exported_macro_spaced_syntax_path_swap_cfg_toggle_and_include_promotion_stay_cold_exact() {
    let dir = TempDirGuard::new("exported_macro_soundness");
    let ws = dir.path().join("ws");
    fs::create_dir_all(ws.join("providers")).unwrap();
    fs::create_dir_all(ws.join("provider/src")).unwrap();
    fs::create_dir_all(ws.join("consumer/src")).unwrap();

    fs::write(
        ws.join("Cargo.toml"),
        "[workspace]\nmembers = [\"provider\", \"consumer\"]\nresolver = \"2\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("provider/Cargo.toml"),
        "[package]\nname = \"provider\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("consumer/Cargo.toml"),
        "[package]\nname = \"consumer\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nprovider = { path = \"../provider\" }\n",
    )
    .unwrap();

    // Two external provider files outside `provider/src/`, using spaced `macro_rules !` syntax.
    fs::write(
        ws.join("providers/a.rs"),
        "#[macro_export]\nmacro_rules ! emit_item {\n    () => { pub struct FromA; };\n}\n",
    )
    .unwrap();
    fs::write(
        ws.join("providers/b.rs"),
        "#[macro_export]\nmacro_rules ! emit_item {\n    () => { pub struct FromB; };\n}\n",
    )
    .unwrap();
    fs::write(ws.join("provider/src/lib.rs"), "").unwrap();
    fs::write(
        ws.join("provider/src/main.rs"),
        "#[path = \"../../providers/a.rs\"]\npub mod defs;\nfn main() {}\n",
    )
    .unwrap();
    // Also include a sibling `#[path = "\x61.rs"]` test in consumer (`a.rs` vs `x61.rs`).
    fs::write(ws.join("consumer/src/a.rs"), "pub struct RealA;\n").unwrap();
    fs::write(ws.join("consumer/src/x61.rs"), "pub struct WrongX61;\n").unwrap();
    fs::write(
        ws.join("consumer/src/lib.rs"),
        "#[path = \"\\x61.rs\"]\npub mod chosen;\nprovider::emit_item!();\n",
    )
    .unwrap();

    let world_path = dir.path().join("world.ridx");
    let shards_dir = dir.path().join("shards");
    let opts = IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: shards_dir.clone(),
        include_std: false,
        allow_proc_macros: false,
        threads: 2,
        cargo_cfg: CargoConfig::default(),
    };
    index_workspace_locked(&opts, false, None).unwrap();

    // 1. Spaced `macro_rules ! emit_item` must expand in downstream `consumer`, and
    //    `#[path = "\x61.rs"]` must attach `a.rs` (`RealA`), NOT `x61.rs` (`WrongX61`).
    {
        let w = MmapWorld::open(&world_path).unwrap();
        assert!(
            !w.lookup_exact_symbol("FromA").is_empty(),
            "spaced `macro_rules ! emit_item` must expand `FromA` in consumer"
        );
        assert!(
            !w.lookup_exact_symbol("RealA").is_empty(),
            "`#[path = \"\\x61.rs\"]` must resolve to `a.rs` (`RealA`)"
        );
    }

    // 2. Swapping `#[path = "../../providers/a.rs"]` -> `../../providers/b.rs` (both pre-existing
    //    outside `src/`, so `watched_dir_sigs` does NOT change) MUST abort incremental refresh
    //    to full rebuild so `FromB` replaces `FromA`!
    std::thread::sleep(std::time::Duration::from_millis(20));
    fs::write(
        ws.join("provider/src/main.rs"),
        "#[path = \"../../providers/b.rs\"]\npub mod defs;\nfn main() {}\n",
    )
    .unwrap();
    let inc_swap = try_incremental_refresh_locked_impl(&opts, Instant::now(), false).unwrap();
    assert!(
        inc_swap.is_none(),
        "swapping #[path] to a different external exporter file must abort incremental refresh"
    );
    index_workspace_locked(&opts, false, None).unwrap();
    {
        let w = MmapWorld::open(&world_path).unwrap();
        assert!(
            !w.lookup_exact_symbol("FromB").is_empty() && w.lookup_exact_symbol("FromA").is_empty(),
            "after full refresh, consumer must see FromB and not stale FromA"
        );
    }

    // 3. Toggling `#[cfg(false)]` on `pub mod defs;` (without touching `providers/b.rs`)
    //    MUST abort incremental refresh so exporter attachment/cfg changes never go stale.
    std::thread::sleep(std::time::Duration::from_millis(20));
    fs::write(
        ws.join("provider/src/main.rs"),
        "#[cfg(false)]\n#[path = \"../../providers/b.rs\"]\npub mod defs;\nfn main() {}\n",
    )
    .unwrap();
    let inc_cfg = try_incremental_refresh_locked_impl(&opts, Instant::now(), false).unwrap();
    assert!(
        inc_cfg.is_none(),
        "toggling #[cfg(false)] on a mod owning an untouched #[macro_export] file must abort to full rebuild"
    );

    // 4. Promoting an already-present unattached `provider/src/orphan_mac.rs` into `include!()`
    //    inside `provider/src/lib.rs` MUST also abort incremental refresh!
    fs::write(
        ws.join("provider/src/orphan_mac.rs"),
        "#[macro_export]\nmacro_rules! orphan_mac { () => { pub struct OrphanItem; }; }\n",
    )
    .unwrap();
    fs::write(
        ws.join("provider/src/lib.rs"),
        "pub fn base() -> u32 { 1 }\n",
    )
    .unwrap();
    index_workspace_locked(&opts, false, None).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(20));
    fs::write(
        ws.join("provider/src/lib.rs"),
        "include!(\"orphan_mac.rs\");\npub fn base() -> u32 { 2 }\n",
    )
    .unwrap();
    let inc_promo = try_incremental_refresh_locked_impl(&opts, Instant::now(), false).unwrap();
    assert!(
        inc_promo.is_none(),
        "promoting an unattached #[macro_export] file via include!() must abort to full rebuild"
    );
}

#[test]
fn atomic_save_rename_stays_incremental_and_add_delete_falls_back() {
    let tmp = TempDirGuard::new("atomic_save_fast_path");
    let ws = tmp.path().join("ws");
    let src_dir = ws.join("src");
    fs::create_dir_all(&src_dir).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"atomic_demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    let lib_rs = src_dir.join("lib.rs");
    let helper_rs = src_dir.join("helper.rs");
    write_test_file(
        &lib_rs,
        "pub mod helper;\npub fn entry() -> u32 { helper::v1_fn() }\n",
    );
    write_test_file(&helper_rs, "pub fn v1_fn() -> u32 { 1 }\n");

    let world_path = ws.join(".rsym/world.ridx");
    let opts = IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: tmp.path().join("shards"),
        include_std: false,
        threads: 2,
        ..Default::default()
    };

    // 1. Initial cold build.
    let cold = index_workspace(&opts).unwrap();
    assert!(!cold.incremental);
    assert!(is_world_fresh_for_config(
        &world_path,
        &opts.manifest_path,
        false,
        false,
        &opts.cargo_cfg,
    ));
    let dir_sig_before = stat_dir_sig(&src_dir).unwrap();

    // 2. Zed/Neovim-style atomic save: write sibling hidden temp file + rename over `helper.rs`.
    std::thread::sleep(std::time::Duration::from_millis(25));
    let tmp_hidden = src_dir.join(".helper.rs.atomic.tmp");
    fs::write(&tmp_hidden, "pub fn v2_atomic_fn() -> u32 { 2 }\n").unwrap();
    fs::rename(&tmp_hidden, &helper_rs).unwrap();
    let dir_sig_after = stat_dir_sig(&src_dir).unwrap();
    assert_ne!(
        dir_sig_before, dir_sig_after,
        "atomic temp-file + rename must advance watched directory mtime"
    );

    let fast = try_refresh_workspace_incremental_fast_only_with_reason(&opts)
        .unwrap()
        .expect("atomic save with identical dir membership must stay on incremental fast path");
    assert!(fast.incremental);
    assert!(
        is_world_fresh_for_config(
            &world_path,
            &opts.manifest_path,
            false,
            false,
            &opts.cargo_cfg,
        ),
        "stamp and plan must persist updated directory mtime after atomic save"
    );
    {
        let w = MmapWorld::open(&world_path).unwrap();
        assert!(!w.lookup_exact_symbol("v2_atomic_fn").is_empty());
        assert!(w.lookup_exact_symbol("v1_fn").is_empty());
    }

    // 3. Second consecutive atomic save (via non-hidden temp file + rename, proving `plan.bin`
    //    retained `watched_dir_digests` across incremental refreshes).
    std::thread::sleep(std::time::Duration::from_millis(25));
    let tmp_plain = src_dir.join("helper.rs.4913.tmp");
    fs::write(&tmp_plain, "pub fn v3_atomic_fn() -> u32 { 3 }\n").unwrap();
    fs::rename(&tmp_plain, &helper_rs).unwrap();
    let fast2 = try_refresh_workspace_incremental_fast_only_with_reason(&opts)
        .unwrap()
        .expect("second atomic save must still stay on incremental fast path");
    assert!(fast2.incremental);
    {
        let w = MmapWorld::open(&world_path).unwrap();
        assert!(!w.lookup_exact_symbol("v3_atomic_fn").is_empty());
    }

    // 4. Adding a brand-new `.rs` file MUST fall back with `WatchedDirStructureChanged`.
    std::thread::sleep(std::time::Duration::from_millis(25));
    let added_rs = src_dir.join("extra.rs");
    write_test_file(&added_rs, "pub fn added_mod_fn() -> u32 { 99 }\n");
    write_test_file(
        &lib_rs,
        "pub mod extra;\npub mod helper;\npub fn entry() -> u32 { helper::v3_atomic_fn() + extra::added_mod_fn() }\n",
    );
    assert_eq!(
        try_refresh_workspace_incremental_fast_only_with_reason(&opts)
            .unwrap()
            .err(),
        Some(IncrementalFallbackReason::WatchedDirStructureChanged)
    );
    let after_add = refresh_workspace_incremental(&opts).unwrap();
    assert!(!after_add.incremental);
    {
        let w = MmapWorld::open(&world_path).unwrap();
        assert!(!w.lookup_exact_symbol("added_mod_fn").is_empty());
    }

    // 5. Deleting a `.rs` file MUST fall back with `WatchedDirStructureChanged`.
    std::thread::sleep(std::time::Duration::from_millis(25));
    fs::remove_file(&added_rs).unwrap();
    write_test_file(
        &lib_rs,
        "pub mod helper;\npub fn entry() -> u32 { helper::v3_atomic_fn() }\n",
    );
    assert_eq!(
        try_refresh_workspace_incremental_fast_only_with_reason(&opts)
            .unwrap()
            .err(),
        Some(IncrementalFallbackReason::WatchedDirStructureChanged)
    );
    let after_del = refresh_workspace_incremental(&opts).unwrap();
    assert!(!after_del.incremental);
    {
        let w = MmapWorld::open(&world_path).unwrap();
        assert!(w.lookup_exact_symbol("added_mod_fn").is_empty());
    }
}

#[test]
fn nested_path_dependency_rs_edit_and_new_file_invalidate_stamp() {
    let tmp = TempDirGuard::new("nested_path_dep_watch");
    let dep = tmp.path().join("local-dep");
    let ws = tmp.path().join("app");
    fs::create_dir_all(dep.join("src/nested")).unwrap();
    fs::create_dir_all(ws.join("src")).unwrap();

    fs::write(
        dep.join("Cargo.toml"),
        "[package]\nname = \"local-dep\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(dep.join("src/lib.rs"), "pub mod nested;\n").unwrap();
    fs::write(dep.join("src/nested/mod.rs"), "pub mod leaf;\n").unwrap();
    let nested_leaf = dep.join("src/nested/leaf.rs");
    write_test_file(&nested_leaf, "pub fn nested_v1() -> u32 { 1 }\n");

    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\nlocal-dep = { path = \"../local-dep\" }\n",
    )
    .unwrap();
    fs::write(
        ws.join("src/lib.rs"),
        "pub fn use_dep() -> u32 { local_dep::nested::leaf::nested_v1() }\n",
    )
    .unwrap();

    let world_path = ws.join(".rsym/world.ridx");
    let opts = IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: tmp.path().join("shards"),
        include_std: false,
        threads: 2,
        ..Default::default()
    };

    index_workspace(&opts).unwrap();
    assert!(is_world_fresh_for_config(
        &world_path,
        &opts.manifest_path,
        false,
        false,
        &opts.cargo_cfg,
    ));
    {
        let w = MmapWorld::open(&world_path).unwrap();
        assert!(!w.lookup_exact_symbol("nested_v1").is_empty());
    }

    // 1. Edit ONLY the nested module `.rs` file inside the non-member local path dependency
    //    (leaving `local-dep/Cargo.toml` and `local-dep/src/lib.rs` untouched).
    std::thread::sleep(std::time::Duration::from_millis(25));
    write_test_file(&nested_leaf, "pub fn nested_v2() -> u32 { 2 }\n");
    assert!(
        !is_world_fresh_for_config(
            &world_path,
            &opts.manifest_path,
            false,
            false,
            &opts.cargo_cfg,
        ),
        "editing a nested .rs file inside a local path dependency must invalidate world stamp"
    );
    assert_eq!(
        try_refresh_workspace_incremental_fast_only_with_reason(&opts)
            .unwrap()
            .err(),
        Some(IncrementalFallbackReason::ManifestChanged)
    );

    let rebuilt = refresh_workspace_incremental(&opts).unwrap();
    assert!(!rebuilt.incremental);
    {
        let w = MmapWorld::open(&world_path).unwrap();
        assert!(!w.lookup_exact_symbol("nested_v2").is_empty());
        assert!(w.lookup_exact_symbol("nested_v1").is_empty());
    }

    // 2. Adding a new `.rs` file in the nested path-dep subdirectory must also invalidate freshness.
    std::thread::sleep(std::time::Duration::from_millis(25));
    write_test_file(&dep.join("src/nested/extra.rs"), "pub fn extra_dep() {}\n");
    assert!(
        !is_world_fresh_for_config(
            &world_path,
            &opts.manifest_path,
            false,
            false,
            &opts.cargo_cfg,
        ),
        "adding a new .rs file inside a nested path-dep dir must invalidate world stamp"
    );
}

#[test]
fn external_cas_separates_roots_keeps_shared_registry_hits_and_propagates_read_errors() {
    let tmp = TempDirGuard::new("ext_cas_root_safety");
    let shards_dir = tmp.path().join("shards");
    let ws_shards_dir = tmp.path().join("ws_shards");
    fs::create_dir_all(&shards_dir).unwrap();
    fs::create_dir_all(&ws_shards_dir).unwrap();

    let copy_a = tmp.path().join("worktree_a/vendor/dep");
    let copy_b = tmp.path().join("worktree_b/vendor/dep");
    let reg = tmp.path().join("cargo_registry/dep-1.0.0");
    for d in [&copy_a, &copy_b, &reg] {
        fs::create_dir_all(d.join("src")).unwrap();
        fs::write(
            d.join("src/lib.rs"),
            "pub fn identical_api() -> u32 { 7 }\n",
        )
        .unwrap();
    }

    let make_ext_spec = |root: PathBuf, lib: PathBuf| DiscoveredCrate {
        crate_id: 1,
        name: "dep".to_owned(),
        shard_kind: rsym_store::SHARD_KIND_EXTERNAL,
        is_workspace: false,
        edition: 2021,
        root_dir: root,
        root_file: lib.clone(),
        files: vec![lib],
        features: Vec::new(),
        deps: Vec::new(),
        rev_deps: Vec::new(),
    };

    let macro_ctx = crate::shard::MacroExpandContext::empty(tmp.path().to_path_buf());
    let spec_a = make_ext_spec(copy_a.clone(), copy_a.join("src/lib.rs"));
    let spec_b = make_ext_spec(copy_b.clone(), copy_b.join("src/lib.rs"));

    // 1. Two identical copies under different roots MUST produce distinct CAS keys and shards
    //    referencing their own root paths (never colliding!).
    let meta_a = crate::shard::build_or_reuse_shard(
        &spec_a,
        &shards_dir,
        &ws_shards_dir,
        &macro_ctx,
        "tc-fp-test",
    )
    .unwrap();
    let meta_b = crate::shard::build_or_reuse_shard(
        &spec_b,
        &shards_dir,
        &ws_shards_dir,
        &macro_ctx,
        "tc-fp-test",
    )
    .unwrap();
    assert!(!meta_a.cas_hit);
    assert!(
        !meta_b.cas_hit,
        "distinct crate root must not collide in CAS"
    );
    assert_ne!(meta_a.crate_blake3, meta_b.crate_blake3);
    let shard_a = rsym_store::MmapShard::open(&meta_a.shard_path).unwrap();
    let shard_b = rsym_store::MmapShard::open(&meta_b.shard_path).unwrap();
    assert_eq!(
        Path::new(shard_a.view().str_at(shard_a.view().files()[0].path_off)),
        copy_a.join("src/lib.rs").as_path()
    );
    assert_eq!(
        Path::new(shard_b.view().str_at(shard_b.view().files()[0].path_off)),
        copy_b.join("src/lib.rs").as_path()
    );

    // 2. Shared registry/sysroot location across different worktrees (even via unnormalized `./`)
    //    MUST still produce an identical CAS key and 100% cache hit!
    let spec_reg1 = make_ext_spec(reg.clone(), reg.join("src/lib.rs"));
    let spec_reg2 = make_ext_spec(
        tmp.path().join("cargo_registry/./dep-1.0.0"),
        reg.join("src/lib.rs"),
    );
    let meta_r1 = crate::shard::build_or_reuse_shard(
        &spec_reg1,
        &shards_dir,
        &ws_shards_dir,
        &macro_ctx,
        "tc-fp-test",
    )
    .unwrap();
    let meta_r2 = crate::shard::build_or_reuse_shard(
        &spec_reg2,
        &shards_dir,
        &ws_shards_dir,
        &macro_ctx,
        "tc-fp-test",
    )
    .unwrap();
    assert!(!meta_r1.cas_hit);
    assert!(
        meta_r2.cas_hit,
        "shared registry crate must hit CAS across worktrees"
    );
    assert_eq!(meta_r1.crate_blake3, meta_r2.crate_blake3);

    // 3. Missing required source files MUST return an error instead of being silently skipped.
    let missing_ext = make_ext_spec(copy_a.clone(), copy_a.join("src/does_not_exist.rs"));
    assert_eq!(
        crate::shard::build_or_reuse_shard(
            &missing_ext,
            &shards_dir,
            &ws_shards_dir,
            &macro_ctx,
            "tc-fp-test",
        )
        .unwrap_err()
        .kind(),
        io::ErrorKind::NotFound
    );
    let mut missing_ws = missing_ext;
    missing_ws.is_workspace = true;
    missing_ws.shard_kind = SHARD_KIND_WORKSPACE;
    assert_eq!(
        crate::shard::build_or_reuse_shard(
            &missing_ws,
            &shards_dir,
            &ws_shards_dir,
            &macro_ctx,
            "tc-fp-test",
        )
        .unwrap_err()
        .kind(),
        io::ErrorKind::NotFound
    );
}

#[test]
fn extracted_file_sig_prevents_false_fresh_stamp_after_concurrent_edit() {
    let tmp = TempDirGuard::new("concurrent_extract_sig");
    let ws = tmp.path().join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"sig_demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    let lib_rs = ws.join("src/lib.rs");
    write_test_file(&lib_rs, "pub fn extracted_v1() -> u32 { 1 }\n");

    let world_path = ws.join(".rsym/world.ridx");
    let opts = IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: tmp.path().join("shards"),
        include_std: false,
        threads: 2,
        ..Default::default()
    };
    index_workspace(&opts).unwrap();

    // Capture the exact extracted sig of v1, then simulate a concurrent edit to v2 BEFORE stamping.
    let discovered = crate::discovery::discover_workspace_with_config(
        &opts.manifest_path,
        false,
        false,
        &opts.cargo_cfg,
    )
    .unwrap();
    let mut extracted_sigs = rustc_hash::FxHashMap::default();
    let mut read_buf = Vec::new();
    let v1_sig = crate::shard::read_file_with_verified_sig(&lib_rs, &mut read_buf).unwrap();
    for f in &discovered.crates[0].files {
        extracted_sigs.insert(f.clone(), v1_sig);
    }

    std::thread::sleep(std::time::Duration::from_millis(25));
    write_test_file(&lib_rs, "pub fn concurrent_v2_edit() -> u32 { 2 }\n");

    let tc = current_toolchain_fingerprint(&opts.manifest_path);
    crate::stamp::write_world_stamp_with_sigs(
        &world_path,
        &opts.manifest_path,
        &discovered,
        false,
        false,
        &opts.cargo_cfg,
        &tc,
        &extracted_sigs,
        &rustc_hash::FxHashMap::default(),
        &[],
    )
    .unwrap();

    assert!(
        !is_world_fresh_for_config(
            &world_path,
            &opts.manifest_path,
            false,
            false,
            &opts.cargo_cfg,
        ),
        "stamp must record the extracted v1 signature so a concurrent v2 edit is never falsely fresh"
    );
}

#[test]
fn single_rustc_print_cfg_reuse_and_lpt_crate_scheduling() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let tmp = TempDirGuard::new("cfg_reuse_and_lpt");
    let ws = tmp.path().join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"cfg_reuse\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(ws.join("src/lib.rs"), "pub fn ok() {}\n").unwrap();

    let discovered = crate::discovery::discover_workspace_with_config(
        &ws.join("Cargo.toml"),
        false,
        false,
        &CargoConfig::default(),
    )
    .unwrap();
    assert!(
        discovered.detected_cfg_raw.is_some(),
        "Cargo workspace discovery must capture raw `rustc --print cfg` for reuse"
    );

    let rustc_cmd = crate::active_rustc_cmd();
    let probe_calls = AtomicUsize::new(0);
    let reused = crate::incremental::resolve_host_cfg_raw_with_probe(
        &discovered,
        &ws,
        rustc_cmd.as_os_str(),
        None,
        || {
            probe_calls.fetch_add(1, Ordering::Relaxed);
            Some("fallback".to_owned())
        },
    )
    .expect("reused raw cfg");
    assert_eq!(
        probe_calls.load(Ordering::Relaxed),
        0,
        "matching workspace/toolchain/target must reuse discovery cfg with zero extra rustc spawns"
    );
    assert!(
        reused.contains("target_arch"),
        "reused cfg must contain real rustc --print cfg output"
    );

    // Mismatched target must invoke fallback probe.
    let miss_target = crate::incremental::resolve_host_cfg_raw_with_probe(
        &discovered,
        &ws,
        rustc_cmd.as_os_str(),
        Some("wasm32-unknown-unknown"),
        || {
            probe_calls.fetch_add(1, Ordering::Relaxed);
            Some("wasm-cfg".to_owned())
        },
    );
    assert_eq!(miss_target.as_deref(), Some("wasm-cfg"));
    assert_eq!(probe_calls.load(Ordering::Relaxed), 1);

    // Mismatched rustc binary must invoke fallback probe.
    let _ = crate::incremental::resolve_host_cfg_raw_with_probe(
        &discovered,
        &ws,
        std::ffi::OsStr::new("/custom/other-rustc"),
        None,
        || {
            probe_calls.fetch_add(1, Ordering::Relaxed);
            None
        },
    );
    assert_eq!(probe_calls.load(Ordering::Relaxed), 2);

    // Subdirectory with a distinct `rust-toolchain.toml` must invoke fallback probe.
    let sub_tc = ws.join("override_sub");
    fs::create_dir_all(&sub_tc).unwrap();
    fs::write(
        sub_tc.join("rust-toolchain.toml"),
        "[toolchain]\nchannel = \"stable\"\n",
    )
    .unwrap();
    let _ = crate::incremental::resolve_host_cfg_raw_with_probe(
        &discovered,
        &sub_tc,
        rustc_cmd.as_os_str(),
        None,
        || {
            probe_calls.fetch_add(1, Ordering::Relaxed);
            None
        },
    );
    assert_eq!(probe_calls.load(Ordering::Relaxed), 3);

    // Verify LPT scheduling places giant crates in `giant_queue` and orders both queues largest-first.
    let small_f = tmp.path().join("small.rs");
    let medium_f = tmp.path().join("medium.rs");
    let giant_f = tmp.path().join("giant.rs");
    fs::write(&small_f, "fn a() {}\n").unwrap();
    fs::write(&medium_f, "a".repeat(200_000)).unwrap();
    fs::write(&giant_f, "b".repeat(1_800_000)).unwrap();

    let dummy_crate = |id: u16, name: &str, files: Vec<PathBuf>| DiscoveredCrate {
        crate_id: id,
        name: name.to_owned(),
        shard_kind: SHARD_KIND_WORKSPACE,
        is_workspace: true,
        edition: 2024,
        root_dir: tmp.path().to_path_buf(),
        root_file: files[0].clone(),
        files,
        features: Vec::new(),
        deps: Vec::new(),
        rev_deps: Vec::new(),
    };
    let crates = vec![
        dummy_crate(0, "small", vec![small_f.clone()]),
        dummy_crate(1, "medium", vec![medium_f.clone()]),
        dummy_crate(2, "giant_bytes", vec![giant_f.clone()]),
        dummy_crate(3, "giant_many_files", vec![small_f.clone(); 130]),
    ];
    let (giants, normals) = crate::incremental::partition_crates_lpt(&crates);
    assert_eq!(
        giants,
        vec![2, 3],
        "giant crates must be scheduled largest-first"
    );
    assert_eq!(
        normals,
        vec![1, 0],
        "normal crates must be scheduled largest-first"
    );
}

#[test]
fn giant_crate_gate_stress_bounds_concurrency_and_cancels_without_deadlock() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    // 1. 8 giant crates + 12 normal crates on 4 threads -> max concurrent giants must be <= 2
    //    and every crate must execute exactly once in deterministic output order.
    let giants: Vec<usize> = (0..8).collect();
    let normals: Vec<usize> = (8..20).collect();
    let active_giants = AtomicUsize::new(0);
    let peak_giants = AtomicUsize::new(0);
    let executed: Vec<AtomicUsize> = (0..20).map(|_| AtomicUsize::new(0)).collect();

    let out = crate::incremental::run_lpt_scheduled_with_gate(
        20,
        &giants,
        &normals,
        4,
        |idx, is_giant| {
            executed[idx].fetch_add(1, Ordering::Relaxed);
            if is_giant {
                let cur = active_giants.fetch_add(1, Ordering::SeqCst) + 1;
                peak_giants.fetch_max(cur, Ordering::SeqCst);
                std::thread::sleep(std::time::Duration::from_millis(15));
                active_giants.fetch_sub(1, Ordering::SeqCst);
            } else {
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            Ok(idx * 10)
        },
    )
    .expect("scheduled LPT execution must succeed");

    assert_eq!(out, (0..20).map(|i| i * 10).collect::<Vec<_>>());
    assert!(
        peak_giants.load(Ordering::SeqCst) <= 2,
        "peak concurrent giant crates exceeded gate cap: {}",
        peak_giants.load(Ordering::SeqCst)
    );
    assert_eq!(active_giants.load(Ordering::SeqCst), 0);
    for (i, c) in executed.iter().enumerate() {
        assert_eq!(c.load(Ordering::Relaxed), 1, "crate {i} must execute once");
    }

    // 2. Error cancellation while worker threads are waiting in `GiantCrateGate::wait_claim`
    //    must wake all waiters immediately with zero deadlock.
    let err_giants: Vec<usize> = (0..6).collect();
    let err_normals: Vec<usize> = Vec::new();
    let start = std::time::Instant::now();
    let err = crate::incremental::run_lpt_scheduled_with_gate(
        6,
        &err_giants,
        &err_normals,
        4,
        |idx, _is_giant| {
            if idx == 1 {
                std::thread::sleep(std::time::Duration::from_millis(15));
                return Err(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "synthetic giant crate failure",
                ));
            }
            std::thread::sleep(std::time::Duration::from_millis(25));
            Ok(idx)
        },
    )
    .unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::BrokenPipe);
    assert!(
        start.elapsed() < std::time::Duration::from_secs(2),
        "cancellation under GiantCrateGate contention must terminate promptly without deadlock"
    );
}

#[test]
fn macro_export_concurrent_edit_after_macro_scan_never_stamps_false_fresh() {
    let tmp = TempDirGuard::new("macro_export_concurrent_drift");
    let ws = tmp.path().join("ws");
    fs::create_dir_all(ws.join("mac/src")).unwrap();
    fs::create_dir_all(ws.join("app/src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[workspace]\nmembers = [\"mac\", \"app\"]\nresolver = \"2\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("mac/Cargo.toml"),
        "[package]\nname = \"mac\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("app/Cargo.toml"),
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\nmac = { path = \"../mac\" }\n",
    )
    .unwrap();
    let mac_lib = ws.join("mac/src/lib.rs");
    write_test_file(
        &mac_lib,
        "#[macro_export]\nmacro_rules! gen { () => { pub fn old_macro_fn() -> u32 { 1 } }; }\n",
    );
    write_test_file(&ws.join("app/src/lib.rs"), "mac::gen!();\n");

    let world_path = ws.join(".rsym/world.ridx");
    let shards_dir = tmp.path().join("shards");
    let ws_shards_dir = ws.join(".rsym/ws_shards");
    fs::create_dir_all(&shards_dir).unwrap();
    fs::create_dir_all(&ws_shards_dir).unwrap();
    let opts = IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: shards_dir.clone(),
        include_std: false,
        threads: 2,
        ..Default::default()
    };

    // Baseline cold build so `world.ridx` exists.
    index_workspace(&opts).unwrap();

    // Simulate the exact race window: `MacroExpandContext::build_with_cache` scans `mac/src/lib.rs`
    // at v1 (`old_macro_fn`), then a concurrent writer edits `mac/src/lib.rs` to v2 (`new_macro_fn`)
    // BEFORE `build_or_reuse_shard` extracts `mac` and `app`.
    let discovered = crate::discovery::discover_workspace_with_config(
        &opts.manifest_path,
        false,
        false,
        &opts.cargo_cfg,
    )
    .unwrap();
    let macro_ctx = crate::shard::MacroExpandContext::build_with_cache(
        discovered.workspace_root.clone(),
        discovered.target_directory.clone(),
        Some(&shards_dir),
        &discovered.crates,
        false,
    );
    let v1_scan_sig = *macro_ctx
        .ws_macro_scan_sigs
        .get(
            &discovered
                .crates
                .iter()
                .find(|c| c.name == "mac")
                .unwrap()
                .files[0],
        )
        .expect("macro scan must record verified sig for mac/src/lib.rs");

    std::thread::sleep(std::time::Duration::from_millis(25));
    write_test_file(
        &mac_lib,
        "#[macro_export]\nmacro_rules! gen { () => { pub fn new_macro_fn() -> u32 { 2 } }; }\n",
    );

    let tc = current_toolchain_fingerprint(&opts.manifest_path);
    let mut built = Vec::new();
    let mut extracted_sigs = rustc_hash::FxHashMap::default();
    for spec in &discovered.crates {
        let mut meta =
            crate::shard::build_or_reuse_shard(spec, &shards_dir, &ws_shards_dir, &macro_ctx, &tc)
                .unwrap();
        for (p, sig) in std::mem::take(&mut meta.extracted_file_sigs) {
            extracted_sigs.insert(p, sig);
        }
        built.push(meta);
    }

    let mac_file = discovered
        .crates
        .iter()
        .find(|c| c.name == "mac")
        .unwrap()
        .files[0]
        .clone();
    assert_ne!(
        extracted_sigs.get(&mac_file),
        Some(&v1_scan_sig),
        "shard extraction observed newer v2 mtime after macro scan"
    );

    let can_stamp = crate::incremental::reconcile_extracted_sigs_with_macro_ctx(
        &built,
        &macro_ctx,
        &mut extracted_sigs,
    );
    assert!(can_stamp);
    assert_eq!(
        extracted_sigs.get(&mac_file),
        Some(&v1_scan_sig),
        "reconcile must pin exported-macro source back to v1 macro_scan_sig"
    );

    crate::stamp::write_world_stamp_with_sigs(
        &world_path,
        &opts.manifest_path,
        &discovered,
        false,
        false,
        &opts.cargo_cfg,
        &tc,
        &extracted_sigs,
        &rustc_hash::FxHashMap::default(),
        &[],
    )
    .unwrap();
    assert!(
        !is_world_fresh_for_config(
            &world_path,
            &opts.manifest_path,
            false,
            false,
            &opts.cargo_cfg,
        ),
        "stamp must NOT claim freshness when an exported-macro file drifted after macro scan"
    );
}

#[test]
fn concurrent_background_writer_during_index_and_incremental_refresh_never_stamps_stale_as_fresh() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    let tmp = TempDirGuard::new("concurrent_bg_writer");
    let ws = tmp.path().join("ws");
    let src_dir = ws.join("src");
    fs::create_dir_all(&src_dir).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"race_demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    let lib_rs = src_dir.join("lib.rs");
    let helper_rs = src_dir.join("helper.rs");
    write_test_file(&lib_rs, "pub mod helper;\npub fn entry() {}\n");
    write_test_file(&helper_rs, "pub fn rev_0() -> u32 { 0 }\n");

    let world_path = ws.join(".rsym/world.ridx");
    let opts = IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: tmp.path().join("shards"),
        include_std: false,
        threads: 2,
        ..Default::default()
    };
    index_workspace(&opts).unwrap();

    // Background thread performs rapid atomic saves on `helper.rs` while the main thread
    // runs repeated incremental refreshes and full rebuilds.
    let stop = Arc::new(AtomicBool::new(false));
    let rev = Arc::new(AtomicUsize::new(0));
    let stop_bg = Arc::clone(&stop);
    let rev_bg = Arc::clone(&rev);
    let helper_bg = helper_rs.clone();
    let src_bg = src_dir.clone();

    let writer = std::thread::spawn(move || {
        let mut n = 1usize;
        while !stop_bg.load(Ordering::Relaxed) && n <= 40 {
            let tmp_f = src_bg.join(format!(".helper.rs.{n}.tmp"));
            let body = format!("pub fn rev_{n}() -> u32 {{ {n} }}\n");
            if fs::write(&tmp_f, body).is_ok() && fs::rename(&tmp_f, &helper_bg).is_ok() {
                rev_bg.store(n, Ordering::Release);
            }
            n += 1;
            std::thread::sleep(std::time::Duration::from_millis(8));
        }
    });

    for round in 0..8usize {
        if round % 3 == 0 {
            let _ = index_workspace(&opts);
        } else {
            let _ = try_refresh_workspace_incremental_fast_only(&opts);
        }
        std::thread::sleep(std::time::Duration::from_millis(6));
    }

    stop.store(true, Ordering::Relaxed);
    writer.join().unwrap();

    let final_rev = rev.load(Ordering::Acquire);
    assert!(
        final_rev >= 1,
        "background writer must have published edits"
    );
    let final_sym = format!("rev_{final_rev}");

    // Core soundness invariant: if `is_world_fresh_for_config` claims true, `world.ridx` MUST
    // already contain `rev_{final_rev}`! Never false-fresh!
    if is_world_fresh_for_config(
        &world_path,
        &opts.manifest_path,
        false,
        false,
        &opts.cargo_cfg,
    ) {
        let w = MmapWorld::open(&world_path).unwrap();
        assert!(
            !w.lookup_exact_symbol(&final_sym).is_empty(),
            "fresh world.ridx MUST contain final revision `{final_sym}` (never false-fresh!)"
        );
    } else {
        // Otherwise a final incremental refresh must converge cleanly to fresh + final symbol.
        let _ = refresh_workspace_incremental(&opts).unwrap();
        assert!(is_world_fresh_for_config(
            &world_path,
            &opts.manifest_path,
            false,
            false,
            &opts.cargo_cfg,
        ));
        let w = MmapWorld::open(&world_path).unwrap();
        assert!(
            !w.lookup_exact_symbol(&final_sym).is_empty(),
            "converged world.ridx must contain `{final_sym}`"
        );
    }
}

#[test]
fn plan_bin_upgrade_after_incremental_save_recovers_without_new_source_edit() {
    let tmp = TempDirGuard::new("plan_bin_upgrade_recovery");
    let ws = tmp.path().join("ws");
    write_test_file(
        &ws.join("Cargo.toml"),
        "[package]\nname = \"upgrade_demo\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    );
    let lib_rs = ws.join("src/lib.rs");
    write_test_file(&lib_rs, "pub fn initial_sym() -> u32 { 1 }\n");

    let world_path = default_world_path(&ws);
    let opts = IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: tmp.path().join("shards"),
        include_std: false,
        threads: 2,
        ..Default::default()
    };
    index_workspace(&opts).unwrap();

    // Perform an incremental edit so `world.ridx` + `plan.bin` advance ahead of `plan.json`.
    write_test_file(
        &lib_rs,
        "pub fn initial_sym() -> u32 { 1 }\npub fn incremental_sym() -> u32 { 2 }\n",
    );
    let inc = refresh_workspace_incremental(&opts).unwrap();
    assert!(inc.incremental, "second refresh must take incremental path");

    // Simulate upgrading from an older PLAN_BIN_VERSION (e.g. v1 -> v2) by rewriting
    // plan.bin's version field so plan.bin is rejected while plan.json still references the
    // earlier pre-incremental world_sig.
    let bin_path = crate::plan_bin::plan_bin_path_for(&world_path);
    let mut bin_bytes = fs::read(&bin_path).unwrap();
    assert!(bin_bytes.len() >= 8);
    bin_bytes[4..8].copy_from_slice(&(PLAN_BIN_VERSION - 1).to_le_bytes());
    fs::write(&bin_path, &bin_bytes).unwrap();

    // Identity check reports PendingOrMissing (NOT Compatible) because plan.bin was rejected
    // and plan.json still carries the older world_sig.
    assert!(
        matches!(
            check_world_identity(
                &world_path,
                &opts.manifest_path,
                false,
                false,
                &opts.cargo_cfg,
            ),
            WorldIdentityCheck::PendingOrMissing
        ),
        "downgraded plan.bin with older plan.json must not claim Compatible"
    );

    // Without ANY further source edit, running incremental refresh must NOT get trapped by
    // the under-lock stamp freshness shortcut; it must re-sync plan.json + plan.bin so
    // check_world_identity immediately converges back to Compatible!
    let _ = refresh_workspace_incremental(&opts).unwrap();
    assert!(
        matches!(
            check_world_identity(
                &world_path,
                &opts.manifest_path,
                false,
                false,
                &opts.cargo_cfg,
            ),
            WorldIdentityCheck::Compatible { .. }
        ),
        "refresh after plan.bin version upgrade must recover to Compatible without another edit"
    );
}
