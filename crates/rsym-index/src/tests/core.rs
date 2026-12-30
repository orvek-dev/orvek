use std::ffi::OsStr;

use super::*;
use crate::stamp::compute_toolchain_probe_key;
use crate::*;

#[test]
fn synthetic_multifile_modules_cfgs_impls_and_deps() {
    let tmp = TempDirGuard::new("synthetic");
    let ws = tmp.path().join("ws");

    write_test_file(
        &ws.join("Cargo.toml"),
        r#"[workspace]
members = ["dep_crate", "app_crate"]
resolver = "2"
"#,
    );

    write_test_file(
        &ws.join("dep_crate/Cargo.toml"),
        r#"[package]
name = "dep_crate"
version = "0.1.0"
edition = "2021"
"#,
    );
    write_test_file(
        &ws.join("dep_crate/src/lib.rs"),
        r#"/// A type provided by the dependency crate.
pub struct DepItem {
pub id: u64,
}
"#,
    );

    write_test_file(
        &ws.join("app_crate/Cargo.toml"),
        r#"[package]
name = "app_crate"
version = "0.1.0"
edition = "2021"

[features]
default = ["enabled"]
enabled = []
disabled = []

[dependencies]
my_dep = { package = "dep_crate", path = "../dep_crate" }
"#,
    );

    write_test_file(
        &ws.join("app_crate/src/lib.rs"),
        r#"extern crate self as app_alias;

pub mod foo;
pub mod bar;

#[path = "custom.rs"]
pub mod baz;

#[cfg(feature = "disabled")]
pub mod gated_mod;

#[cfg(feature = "enabled")]
pub fn active_fn() -> u32 {
let w = Widget::new(String::new());
w.label.len() as u32
}

#[cfg(feature = "disabled")]
pub fn inactive_fn() -> u32 {
0
}

pub trait Greet {
fn greet(&self) -> String;
}

/// A friendly widget.
#[derive(Debug, Clone)]
pub struct Widget {
pub label: String,
}

impl Widget {
pub fn new(label: String) -> Self {
    Self { label }
}
}

impl Greet for Widget {
fn greet(&self) -> String {
    self.label.clone()
}
}

pub struct DisabledTy;

#[cfg(feature = "disabled")]
impl Greet for DisabledTy {
fn greet(&self) -> String {
    String::new()
}
}
"#,
    );

    write_test_file(
        &ws.join("app_crate/src/foo.rs"),
        r#"use my_dep::DepItem;

pub struct FooItem {
pub dep: DepItem,
}
"#,
    );

    write_test_file(
        &ws.join("app_crate/src/bar/mod.rs"),
        r#"pub mod nested;
pub fn in_bar() {}
"#,
    );

    write_test_file(
        &ws.join("app_crate/src/bar/nested.rs"),
        r#"pub fn in_nested() {}
"#,
    );

    write_test_file(
        &ws.join("app_crate/src/custom.rs"),
        r#"pub fn from_custom() {}
"#,
    );

    write_test_file(
        &ws.join("app_crate/src/gated_mod.rs"),
        r#"pub fn inside_gated_mod() {}
"#,
    );

    let shards_dir = tmp.path().join("shards");
    let world_path = tmp.path().join("world.ridx");
    let opts = IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir,
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    };

    let report = index_workspace(&opts).expect("index synthetic workspace");
    assert_eq!(report.ws_crates, 2);
    assert_eq!(report.ext_crates, 0);
    assert_eq!(report.crates_total, 2);
    assert_eq!(report.cas_hits, 0);
    assert_eq!(report.cas_misses, 2);

    let world = MmapWorld::open(&world_path).expect("open world.ridx");
    assert!(world.verify_checksum(), "world.ridx checksum must verify");

    // Verify extern-crate dependency edge (renamed `my_dep` -> `dep_crate`).
    let app_cid = world
        .find_crate_by_name("app_crate")
        .expect("find app_crate");
    let dep_cid = world
        .find_crate_by_name("dep_crate")
        .expect("find dep_crate");
    assert_eq!(
        world.resolve_extern_crate(app_cid, "my_dep"),
        Some(dep_cid),
        "renamed dependency my_dep must resolve to dep_crate"
    );
    // Verify reverse-dependency reachability: `dep_crate` is depended on by `app_crate`.
    assert!(world.crate_reaches(dep_cid, dep_cid));
    assert!(world.crate_reaches(dep_cid, app_cid));
    assert!(!world.crate_reaches(app_cid, dep_cid));

    // Open `app_crate` shard & verify checksum, module linking, signatures, extern crate, cfgs.
    let app_shard_path = world.shard_path_for(app_cid).expect("app shard path");
    let app_shard = MmapShard::open(&app_shard_path).expect("open app shard");
    let view = app_shard.view();
    assert!(view.verify_checksum(), "shard checksum must verify");

    let files = view.files();
    let defs = view.defs();
    assert!((files[0].file_flags & FILE_FLAG_CRATE_ROOT) != 0);
    assert_eq!(files[0].parent_mod_def, u32::MAX);

    let find_mod_def = |name: &str| -> u32 {
        defs.iter()
            .enumerate()
            .find(|(_, d)| unpack_kind(d.kind_flags) == DefKind::Module && view.def_name(d) == name)
            .map(|(i, _)| i as u32)
            .unwrap_or_else(|| panic!("missing mod def `{name}`"))
    };
    let find_file_idx = |suffix: &str| -> usize {
        files
            .iter()
            .enumerate()
            .find(|(i, _)| {
                view.file_path(*i as u16)
                    .replace('\\', "/")
                    .ends_with(suffix)
            })
            .map(|(i, _)| i)
            .unwrap_or_else(|| panic!("missing file ending with `{suffix}`"))
    };

    let mod_foo = find_mod_def("foo");
    let mod_bar = find_mod_def("bar");
    let mod_baz = find_mod_def("baz");
    let mod_nested = find_mod_def("nested");
    let mod_gated = find_mod_def("gated_mod");

    for &m in &[mod_foo, mod_bar, mod_baz, mod_nested, mod_gated] {
        assert!(
            (defs[m as usize].kind_flags & DEF_FLAG_OUTLINE_MOD) != 0,
            "outline mod def {m} must have DEF_FLAG_OUTLINE_MOD"
        );
    }

    // Verify `#[path = "custom.rs"]` stored in sig_pool on `mod baz;`.
    let (baz_cfg, baz_sig) = view.def_sig(&defs[mod_baz as usize]);
    assert_eq!(baz_cfg, 0);
    assert_eq!(baz_sig, "custom.rs");

    // Verify `ShardFileEntry.parent_mod_def` linking!
    let f_foo = find_file_idx("src/foo.rs");
    let f_bar = find_file_idx("src/bar/mod.rs");
    let f_nested = find_file_idx("src/bar/nested.rs");
    let f_custom = find_file_idx("src/custom.rs");
    let f_gated = find_file_idx("src/gated_mod.rs");

    assert_eq!(files[f_foo].parent_mod_def, mod_foo);
    assert_eq!(files[f_bar].parent_mod_def, mod_bar);
    assert!((files[f_bar].file_flags & FILE_FLAG_MOD_RS) != 0);
    assert_eq!(files[f_nested].parent_mod_def, mod_nested);
    assert_eq!(files[f_custom].parent_mod_def, mod_baz);
    assert_eq!(files[f_gated].parent_mod_def, mod_gated);

    // Verify `FooItem.parent_def == mod_foo` and `use my_dep::DepItem` `src_mod == mod_foo`.
    let foo_item = defs
        .iter()
        .find(|d| view.def_name(d) == "FooItem")
        .expect("FooItem def");
    assert_eq!(foo_item.parent_def, mod_foo);
    assert!(
        view.imports()
            .iter()
            .any(|imp| imp.src_mod == mod_foo && view.import_path(imp) == "my_dep::DepItem"),
        "use in src/foo.rs must have src_mod == mod_foo"
    );

    // Verify `extern crate self as app_alias;` extracted with IMPORT_FLAG_EXTERN_CRATE.
    assert!(
        view.imports().iter().any(|imp| {
            (imp.flags_cfg & IMPORT_FLAG_EXTERN_CRATE) != 0
                && view.import_path(imp) == "self"
                && view.import_alias(imp) == "app_alias"
        }),
        "extern crate self as app_alias must be extracted"
    );

    // Verify human-readable signatures in `sig_pool`.
    let new_def = defs
        .iter()
        .find(|d| unpack_kind(d.kind_flags) == DefKind::Fn && view.def_name(d) == "new")
        .expect("Widget::new def");
    assert_eq!(view.def_sig(new_def).1, "pub fn new(label: String) -> Self");

    let label_field = defs
        .iter()
        .find(|d| unpack_kind(d.kind_flags) == DefKind::Field && view.def_name(d) == "label")
        .expect("Widget.label field");
    assert_eq!(view.def_sig(label_field).1, "pub label: String");

    // Verify `#[cfg(feature = "enabled")]` vs `#[cfg(feature = "disabled")]` filtering in `world.ridx`.
    let active_def = defs
        .iter()
        .find(|d| view.def_name(d) == "active_fn")
        .expect("active_fn");
    let inactive_def = defs
        .iter()
        .find(|d| view.def_name(d) == "inactive_fn")
        .expect("inactive_fn");
    let active_cfg = view.def_sig(active_def).0;
    let inactive_cfg = view.def_sig(inactive_def).0;
    assert_ne!(active_cfg, 0);
    assert_ne!(inactive_cfg, 0);
    assert!(world.is_cfg_active(app_cid, active_cfg));
    assert!(!world.is_cfg_active(app_cid, inactive_cfg));

    // Inherited cfg on `src/gated_mod.rs` must also be inactive!
    let gated_file_cfg = (files[f_gated].file_flags >> 16) as u16;
    assert_ne!(gated_file_cfg, 0);
    assert!(!world.is_cfg_active(app_cid, gated_file_cfg));

    // `SymbolFST` includes active symbols and excludes disabled symbols (direct + inherited).
    assert!(!world.lookup_exact_symbol("active_fn").is_empty());
    assert!(world.lookup_exact_symbol("inactive_fn").is_empty());
    assert!(world.lookup_exact_symbol("inside_gated_mod").is_empty());
    assert!(!world.lookup_exact_symbol("in_nested").is_empty());
    assert!(!world.lookup_exact_symbol("from_custom").is_empty());

    // Verify BOTH `impls_for_trait` AND `impls_for_self_ty` (with disabled impl filtered out!).
    let greet_impls = world.impls_for_trait(hash64_str("Greet"));
    assert_eq!(
        greet_impls.len(),
        1,
        "only active impl Greet for Widget should be indexed"
    );
    assert_eq!(greet_impls[0].self_ty_fp, hash64_str("Widget"));
    assert_eq!(greet_impls[0].crate_idx(), app_cid);

    let widget_impls = world.impls_for_self_ty(hash64_str("Widget"));
    // Expected: inherent `impl Widget` (trait_key=0), `impl Greet for Widget`, `#[derive(Debug, Clone)]`
    assert!(
        widget_impls.iter().any(|r| r.trait_key == 0),
        "missing inherent impl Widget"
    );
    assert!(
        widget_impls
            .iter()
            .any(|r| r.trait_key == hash64_str("Greet")),
        "missing trait impl Greet for Widget"
    );
    assert!(
        widget_impls
            .iter()
            .any(|r| r.trait_key == hash64_str("Debug")),
        "missing derived Debug impl for Widget"
    );
    assert!(
        widget_impls
            .iter()
            .any(|r| r.trait_key == hash64_str("Clone")),
        "missing derived Clone impl for Widget"
    );

    // Verify function-level ident inverted index decoding roundtrip (`Widget` inside `active_fn`).
    let mut ident_hits = Vec::new();
    world.decode_ident_postings(hash64_str("Widget"), &mut ident_hits);
    assert!(!ident_hits.is_empty(), "ident postings must include Widget");

    // Verify zero-copy `read_doc_comment` via `DefRecord.doc_ptr`!
    let widget_def = defs
        .iter()
        .find(|d| unpack_kind(d.kind_flags) == DefKind::Struct && view.def_name(d) == "Widget")
        .expect("Widget def");
    let widget_doc =
        rsym_store::read_doc_comment(Path::new(view.file_path(widget_def.file_id)), widget_def);
    assert_eq!(widget_doc.as_deref(), Some("A friendly widget."));
}

#[test]
fn extract_edge_cases_stacked_cfg_inline_outline_mods_variants_nested_and_pruning() {
    use crate::extract::{CrateShardBuilder, edition_from_u16};
    use rsym_cfg::CfgOptions;
    use rsym_store::{SHARD_KIND_EXTERNAL, SHARD_KIND_WORKSPACE};

    let root = PathBuf::from("/virtual/crate/src/lib.rs");
    let sub_leaf = PathBuf::from("/virtual/crate/src/inner/leaf.rs");
    let non_mod_rs = PathBuf::from("/virtual/crate/src/alpha.rs");
    let alpha_child = PathBuf::from("/virtual/crate/src/alpha/child.rs");

    let lib_src = r#"
pub mod inner {
pub mod leaf;
}
pub mod alpha;

#[cfg(feature = "enabled")]
#[cfg(not(feature = "disabled"))]
pub fn stacked_active() {}

#[cfg(feature = "enabled")]
#[cfg(feature = "disabled")]
pub fn stacked_inactive() {}

pub type MyRes<T> = std::result::Result<T, String>;
pub const LIMIT: usize = 42;
pub const BIG_CONST: usize = {
let a = 1;
a + 2
};
pub static LABEL: &str = "ok";

pub enum Msg {
Ping,
Data(u32),
Move { x: i32, y: i32 },
}

pub trait Marker {}
impl<T: Clone> Marker for T {}

fn outer_with_nested() {
struct LocalOnly;
impl Marker for LocalOnly {}
macro_rules! inner_mac { () => {}; }
inner_mac!();
}

mod private_mod {
pub struct ReExportable {
    pub visible: u8,
    hidden: u8,
}
fn private_helper() {}
}
"#;
    let leaf_src = "pub fn from_inline_outline() {}\n";
    let alpha_src = "pub mod child;\n";
    let child_src = "pub fn from_alpha_child() {}\n";

    // 1. Workspace mode: keeps everything, links inline->outline & non-mod.rs->subdir mods.
    let mut ws_b = CrateShardBuilder::new(
        0,
        "edge".to_owned(),
        true,
        SHARD_KIND_WORKSPACE,
        edition_from_u16(2024),
    );
    ws_b.extract_file(&root, lib_src);
    ws_b.extract_file(&sub_leaf, leaf_src);
    ws_b.extract_file(&non_mod_rs, alpha_src);
    ws_b.extract_file(&alpha_child, child_src);
    ws_b.link_module_files();

    let find_def = |b: &CrateShardBuilder, kind: DefKind, name: &str| -> usize {
        b.defs
            .iter()
            .enumerate()
            .find(|(_, d)| {
                unpack_kind(d.kind_flags) == kind
                    && rsym_store::read_pool_str(b.str_pool.as_bytes(), d.name_off) == name
            })
            .map(|(i, _)| i)
            .unwrap_or_else(|| panic!("missing {kind:?} `{name}`"))
    };

    let mod_leaf = find_def(&ws_b, DefKind::Module, "leaf") as u32;
    let mod_child = find_def(&ws_b, DefKind::Module, "child") as u32;
    assert_eq!(
        ws_b.files[1].parent_mod_def, mod_leaf,
        "inline mod -> outline leaf.rs"
    );
    assert_eq!(
        ws_b.files[3].parent_mod_def, mod_child,
        "alpha.rs -> alpha/child.rs"
    );

    // Stacked `#[cfg]` evaluated by `rsym-cfg`
    let mut cfg_opts = CfgOptions::new();
    cfg_opts.insert_feature("enabled");
    let act_idx = find_def(&ws_b, DefKind::Fn, "stacked_active");
    let inact_idx = find_def(&ws_b, DefKind::Fn, "stacked_inactive");
    let (act_cid, _) = rsym_store::read_sig_entry(&ws_b.sig_pool, ws_b.defs[act_idx].sig_off);
    let (inact_cid, _) = rsym_store::read_sig_entry(&ws_b.sig_pool, ws_b.defs[inact_idx].sig_off);
    let act_expr = rsym_store::read_pool_str(ws_b.str_pool.as_bytes(), ws_b.cfgs[act_cid as usize]);
    let inact_expr =
        rsym_store::read_pool_str(ws_b.str_pool.as_bytes(), ws_b.cfgs[inact_cid as usize]);
    assert!(
        cfg_opts.eval_str(act_expr),
        "expected `{act_expr}` to be active"
    );
    assert!(
        !cfg_opts.eval_str(inact_expr),
        "expected `{inact_expr}` to be inactive"
    );

    // Verify signatures for type, const, braced const, static, enum variants, struct-variant fields.
    let sig_of = |b: &CrateShardBuilder, kind: DefKind, name: &str| -> String {
        let idx = find_def(b, kind, name);
        rsym_store::read_sig_entry(&b.sig_pool, b.defs[idx].sig_off)
            .1
            .to_owned()
    };
    assert_eq!(
        sig_of(&ws_b, DefKind::TypeAlias, "MyRes"),
        "pub type MyRes<T> = std::result::Result<T, String>"
    );
    assert_eq!(
        sig_of(&ws_b, DefKind::Const, "LIMIT"),
        "pub const LIMIT: usize = 42"
    );
    assert_eq!(
        sig_of(&ws_b, DefKind::Const, "BIG_CONST"),
        "pub const BIG_CONST: usize"
    );
    assert_eq!(
        sig_of(&ws_b, DefKind::Static, "LABEL"),
        r#"pub static LABEL: &str = "ok""#
    );
    assert_eq!(sig_of(&ws_b, DefKind::Variant, "Ping"), "Ping");
    assert_eq!(sig_of(&ws_b, DefKind::Variant, "Data"), "Data(u32)");
    assert_eq!(sig_of(&ws_b, DefKind::Variant, "Move"), "Move { ... }");
    assert_eq!(sig_of(&ws_b, DefKind::Field, "x"), "x: i32");

    let msg_idx = find_def(&ws_b, DefKind::Enum, "Msg") as u32;
    let move_idx = find_def(&ws_b, DefKind::Variant, "Move") as u32;
    let x_idx = find_def(&ws_b, DefKind::Field, "x");
    assert_eq!(ws_b.defs[move_idx as usize].parent_def, msg_idx);
    assert_eq!(ws_b.defs[x_idx].parent_def, move_idx);

    // Blanket impl (`self_ty_fp == 0`) + recovered nested impl & macro with real file byte offsets!
    assert!(
        ws_b.impls
            .iter()
            .any(|r| r.trait_key == hash64_str("Marker") && r.self_ty_fp == 0),
        "blanket impl Marker for T must have self_ty_fp == 0"
    );
    let mac_idx = find_def(&ws_b, DefKind::MacroRules, "inner_mac");
    let expected_mac_off = lib_src.find("macro_rules! inner_mac").unwrap() as u32;
    assert_eq!(ws_b.defs[mac_idx].span_start, expected_mac_off);
    assert_eq!(ws_b.stats.nested_impls_recovered, 1);
    assert_eq!(ws_b.stats.nested_macros_recovered, 1);

    // 2. External mode pruning: keeps `pub enum` variants & fields, `pub struct` inside private mod;
    //    prunes private `private_helper` and private field `hidden`.
    let mut ext_b = CrateShardBuilder::new(
        1,
        "edge_ext".to_owned(),
        false,
        SHARD_KIND_EXTERNAL,
        edition_from_u16(2024),
    );
    ext_b.extract_file(&root, lib_src);
    let has_def = |kind: DefKind, name: &str| {
        ext_b.defs.iter().any(|d| {
            unpack_kind(d.kind_flags) == kind
                && rsym_store::read_pool_str(ext_b.str_pool.as_bytes(), d.name_off) == name
        })
    };
    assert!(
        has_def(DefKind::Struct, "ReExportable"),
        "pub struct in private mod kept"
    );
    assert!(has_def(DefKind::Field, "visible"), "pub field kept");
    assert!(!has_def(DefKind::Field, "hidden"), "private field pruned");
    assert!(!has_def(DefKind::Fn, "private_helper"), "private fn pruned");
    assert!(has_def(DefKind::Variant, "Ping"), "pub enum variant kept");
    assert!(
        has_def(DefKind::Variant, "Move"),
        "pub enum struct variant kept"
    );
    assert!(
        has_def(DefKind::Field, "x"),
        "pub enum struct-variant field kept"
    );
}

#[test]
fn discover_lib_plus_bin_and_sysroot_std_graph() {
    let tmp = TempDirGuard::new("lib-bin-std");
    let ws = tmp.path().join("pkg");
    write_test_file(
        &ws.join("Cargo.toml"),
        r#"[package]
name = "dual-pkg"
version = "0.1.0"
edition = "2021"
"#,
    );
    write_test_file(&ws.join("src/lib.rs"), "pub mod util;\n");
    write_test_file(&ws.join("src/util.rs"), "pub fn answer() -> u32 { 42 }\n");
    write_test_file(
        &ws.join("src/main.rs"),
        "fn main() { let _ = dual_pkg::util::answer(); }\n",
    );

    let disc = crate::discovery::discover_workspace(&ws.join("Cargo.toml"), true)
        .expect("discover dual-pkg + sysroot");
    assert_eq!(
        disc.num_ws_crates, 2,
        "must discover both lib and bin targets"
    );
    let lib_c = &disc.crates[0];
    let bin_c = &disc.crates[1];
    assert_eq!(lib_c.name, "dual_pkg");
    assert_eq!(bin_c.name, "dual_pkg");
    assert!(lib_c.root_file.ends_with("src/lib.rs"));
    assert!(bin_c.root_file.ends_with("src/main.rs"));
    assert_eq!(
        lib_c.files.len(),
        2,
        "lib owns lib.rs + util.rs without duplicating main.rs"
    );
    assert_eq!(
        bin_c.files.len(),
        1,
        "bin owns main.rs without duplicating lib's files"
    );
    assert!(
        bin_c
            .deps
            .contains(&("dual_pkg".to_owned(), lib_c.crate_id)),
        "bin crate must depend on its package's own lib crate"
    );

    // If rust-src is installed on this host, verify sysroot crates & inter-deps!
    if disc.num_sysroot_crates > 0 {
        let find_std = |n: &str| disc.crates.iter().find(|c| c.name == n);
        let core_c = find_std("core").expect("sysroot core");
        let alloc_c = find_std("alloc").expect("sysroot alloc");
        let std_c = find_std("std").expect("sysroot std");
        assert!(core_c.files[0].ends_with("src/lib.rs"));
        assert!(alloc_c.deps.contains(&("core".to_owned(), core_c.crate_id)));
        assert!(std_c.deps.contains(&("core".to_owned(), core_c.crate_id)));
        assert!(std_c.deps.contains(&("alloc".to_owned(), alloc_c.crate_id)));
    }
}

#[test]
fn index_real_rsym_workspace_and_verify_cas_hits() {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .join("Cargo.toml");
    assert!(
        manifest.is_file(),
        "expected workspace Cargo.toml at {}",
        manifest.display()
    );

    let tmp = TempDirGuard::new("rsym-ws");
    let opts = IndexOptions {
        manifest_path: manifest,
        world_path: tmp.path().join("world.ridx"),
        shards_dir: tmp.path().join("shards"),
        include_std: false,
        threads: 4,
        allow_proc_macros: false,
        ..Default::default()
    };

    // Pass 1: cold CAS cache
    let r1 = index_workspace(&opts).expect("first index pass");
    assert!(
        r1.ws_crates >= 7,
        "expected >= 7 workspace crates, got {}",
        r1.ws_crates
    );
    assert!(
        r1.ext_crates >= 10,
        "expected >= 10 external deps, got {}",
        r1.ext_crates
    );
    assert_eq!(r1.cas_hits, 0, "cold pass must have 0 CAS hits");
    assert_eq!(r1.cas_misses, r1.crates_total);

    let w1 = MmapWorld::open(&opts.world_path).expect("open world pass 1");
    assert!(w1.verify_checksum());
    let idx_cid = w1
        .find_crate_by_name("rsym_index")
        .expect("find rsym_index");
    let store_cid = w1
        .find_crate_by_name("rsym_store")
        .expect("find rsym_store");
    assert_eq!(
        w1.resolve_extern_crate(idx_cid, "rsym_store"),
        Some(store_cid)
    );
    assert!(
        w1.lookup_exact_symbol("MmapWorld")
            .iter()
            .any(|&(cid, _, kind)| cid == store_cid && kind == DefKind::Struct),
        "SymbolFST must contain rsym_store::MmapWorld"
    );
    assert!(
        !w1.impls_for_self_ty(hash64_str("MmapWorld")).is_empty(),
        "impls_for_self_ty must contain impls for MmapWorld"
    );
    let w1_crates_len = w1.crates().len();
    let w1_store_impls = w1.impls_for_self_ty(hash64_str("MmapWorld")).len();
    drop(w1);

    // Pass 2: warm CAS cache -> 100% external dependency CAS cache hits!
    let r2 = index_workspace(&opts).expect("second index pass");
    assert_eq!(r2.ext_crates, r1.ext_crates);
    assert_eq!(r2.ws_crates, r1.ws_crates);
    assert_eq!(
        r2.cas_hits, r2.ext_crates,
        "second pass must hit 100% CAS cache for all {} external deps (got {})",
        r2.ext_crates, r2.cas_hits
    );
    assert_eq!(r2.cas_misses, r2.ws_crates);

    let w2 = MmapWorld::open(&opts.world_path).expect("open world pass 2");
    assert!(w2.verify_checksum());
    assert_eq!(w2.crates().len(), w1_crates_len);
    assert_eq!(
        w2.impls_for_self_ty(hash64_str("MmapWorld")).len(),
        w1_store_impls
    );
    assert!(w2.ws_files().len() >= 10);
}

#[test]
fn macro_rules_cross_crate_cfg_if_bitflags_rustc_crates_and_out_dir_include() {
    let tmp = TempDirGuard::new("macros-include");
    let ws = tmp.path().join("ws");

    write_test_file(
        &ws.join("Cargo.toml"),
        r#"[workspace]
members = ["mac_lib", "macro_out_app"]
resolver = "2"
"#,
    );
    write_test_file(
        &ws.join("mac_lib/Cargo.toml"),
        r#"[package]
name = "mac_lib"
version = "0.1.0"
edition = "2024"
"#,
    );
    write_test_file(
        &ws.join("mac_lib/src/lib.rs"),
        r#"#[macro_export]
macro_rules! gen_service {
($name:ident, $method:ident -> $ret:ty) => {
    pub struct $name {
        pub active: bool,
    }
    impl $name {
        pub fn $method(&self) -> $ret {
            todo!()
        }
    }
};
}
"#,
    );

    write_test_file(
        &ws.join("macro_out_app/Cargo.toml"),
        r#"[package]
name = "macro_out_app"
version = "0.1.0"
edition = "2024"

[features]
default = ["v1"]
v1 = []
v2 = []

[dependencies]
mac_lib = { path = "../mac_lib" }
"#,
    );

    // Pre-populate an opportunistic OUT_DIR file as if build.rs already ran.
    let out_gen = ws.join("target/debug/build/macro_out_app-deadbeef/out/generated.rs");
    write_test_file(
        &out_gen,
        r#"/// Generated by build.rs
pub struct GeneratedProto {
pub version: u32,
}
impl GeneratedProto {
pub fn encode(&self) -> usize { 0 }
}
"#,
    );

    write_test_file(
        &ws.join("macro_out_app/src/lib.rs"),
        r#"macro_rules! local_pair {
($name:ident : $t:ty) => {
    pub struct $name {
        pub first: $t,
        pub second: $t,
    }
};
}

local_pair!(Coords: i64);

mac_lib::gen_service!(AuthService, verify -> bool);

cfg_if::cfg_if! {
if #[cfg(feature = "v1")] {
    pub fn active_branch_fn() -> u32 { 1 }
} else if #[cfg(feature = "v2")] {
    pub fn inactive_branch_fn() -> u32 { 2 }
} else {
    pub fn fallback_branch_fn() -> u32 { 3 }
}
}

bitflags::bitflags! {
pub struct ModeFlags: u8 {
    const READ = 1;
    const WRITE = 2;
}
}

stdx::rustc_crates! {
extern crate mac_alias or mac_lib;
}

include!(concat!(env!("OUT_DIR"), "/generated.rs"));
"#,
    );

    let opts = IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: tmp.path().join("world.ridx"),
        shards_dir: tmp.path().join("shards"),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    };
    let _report = index_workspace(&opts).expect("index macro workspace");
    let world = MmapWorld::open(&opts.world_path).expect("open world");

    // 1. Local `macro_rules!` generated struct + fields
    assert!(
        !world.lookup_exact_symbol("Coords").is_empty(),
        "missing Coords from local_pair!"
    );
    assert!(
        !world.lookup_exact_symbol("first").is_empty(),
        "missing field `first` from local_pair!"
    );

    // 2. Cross-crate `#[macro_export]` generated struct + impl method
    assert!(
        !world.lookup_exact_symbol("AuthService").is_empty(),
        "missing AuthService"
    );
    assert!(
        !world.lookup_exact_symbol("verify").is_empty(),
        "missing AuthService::verify"
    );

    // 3. `cfg_if!` active branch indexed, inactive branches filtered out by `cfg_bits`!
    assert!(
        !world.lookup_exact_symbol("active_branch_fn").is_empty(),
        "missing active_branch_fn"
    );
    assert!(
        world.lookup_exact_symbol("inactive_branch_fn").is_empty(),
        "inactive_branch_fn must be cfg-filtered"
    );
    assert!(
        world.lookup_exact_symbol("fallback_branch_fn").is_empty(),
        "fallback_branch_fn must be cfg-filtered"
    );

    // 4. `bitflags!` struct + constants + helper methods
    assert!(
        !world.lookup_exact_symbol("ModeFlags").is_empty(),
        "missing ModeFlags"
    );
    assert!(
        !world.lookup_exact_symbol("READ").is_empty(),
        "missing ModeFlags::READ"
    );
    assert!(
        !world.lookup_exact_symbol("contains").is_empty(),
        "missing ModeFlags::contains"
    );

    // 5. `stdx::rustc_crates!` extern crate alias recorded in shard imports
    let app_cid = world
        .find_crate_by_name("macro_out_app")
        .expect("find macro_out_app");
    let app_shard = MmapShard::open(&world.shard_path_for(app_cid).unwrap()).unwrap();
    let view = app_shard.view();
    assert!(
        view.imports().iter().any(|imp| {
            (imp.flags_cfg & IMPORT_FLAG_EXTERN_CRATE) != 0
                && view.import_path(imp) == "mac_lib"
                && view.import_alias(imp) == "mac_alias"
        }),
        "rustc_crates! extern crate alias must be extracted"
    );

    // 6. `include!(concat!(env!("OUT_DIR"), "/generated.rs"))` extracted as real file!
    let proto_hits = world.lookup_exact_symbol("GeneratedProto");
    assert!(
        !proto_hits.is_empty(),
        "missing GeneratedProto from OUT_DIR include!"
    );
    let (_, proto_def_idx, _) = proto_hits[0];
    let proto_def = &view.defs()[proto_def_idx as usize];
    let proto_file = view.file_path(proto_def.file_id);
    assert!(
        proto_file.ends_with("generated.rs"),
        "GeneratedProto must point to real generated.rs file, got {proto_file}"
    );
    assert!(
        !world.lookup_exact_symbol("encode").is_empty(),
        "missing GeneratedProto::encode"
    );
}

#[test]
fn world_stamp_freshness_detects_edits_and_new_files() {
    let tmp = TempDirGuard::new("stamp");
    let ws = tmp.path().join("ws");
    write_test_file(
        &ws.join("Cargo.toml"),
        "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    );
    let lib_rs = ws.join("src/lib.rs");
    write_test_file(&lib_rs, "pub fn a() -> u32 { 1 }\n");

    let opts = IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: tmp.path().join("world.ridx"),
        shards_dir: tmp.path().join("shards"),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    };
    index_workspace(&opts).expect("index demo");

    assert!(is_world_fresh(&opts.world_path, &opts.manifest_path, false));
    assert!(!is_world_fresh(&opts.world_path, &opts.manifest_path, true));

    // Modifying an existing `.rs` file invalidates immediately (size changes even within same ns).
    write_test_file(&lib_rs, "pub fn a() -> u32 { 12345 }\n");
    assert!(!is_world_fresh(
        &opts.world_path,
        &opts.manifest_path,
        false
    ));

    // Re-indexing restores freshness; creating a brand new file in `src/` invalidates via dir mtime.
    index_workspace(&opts).expect("reindex demo");
    assert!(is_world_fresh(&opts.world_path, &opts.manifest_path, false));
    std::thread::sleep(std::time::Duration::from_millis(15));
    write_test_file(&ws.join("src/extra.rs"), "pub fn b() {}\n");
    assert!(!is_world_fresh(
        &opts.world_path,
        &opts.manifest_path,
        false
    ));
}

#[test]
fn cas_isolation_ws_shards_and_main_submod_ownership() {
    let tmp = TempDirGuard::new("cas-bin");
    let ws = tmp.path().join("ws");
    let ext_dep = tmp.path().join("ext_dep");

    // External non-workspace path dependency that invokes a macro name colliding with workspace `#[macro_export]`!
    write_test_file(
        &ext_dep.join("Cargo.toml"),
        "[package]\nname = \"ext_dep\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    );
    write_test_file(
        &ext_dep.join("src/lib.rs"),
        "pub struct ExtBase;\nws_leaked_macro!(ShouldNotExpandInExt);\n",
    );

    write_test_file(
        &ws.join("Cargo.toml"),
        &format!(
            "[package]\nname = \"dual_pkg\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[dependencies]\next_dep = {{ path = \"{}\" }}\n",
            ext_dep.to_string_lossy().replace('\\', "/")
        ),
    );
    write_test_file(
        &ws.join("src/lib.rs"),
        r#"
#[macro_export]
macro_rules! ws_leaked_macro {
($name:ident) => {
    pub struct $name;
};
}
pub mod lib_only;
"#,
    );
    write_test_file(&ws.join("src/lib_only.rs"), "pub fn in_lib() {}\n");
    write_test_file(
        &ws.join("src/main.rs"),
        "mod cli_only;\nfn main() { cli_only::run_cli(); }\n",
    );
    write_test_file(&ws.join("src/cli_only.rs"), "pub fn run_cli() {}\n");

    let global_shards = tmp.path().join("global_shards");
    let world_path = tmp.path().join("ws_rsym").join("world.ridx");
    fs::create_dir_all(world_path.parent().unwrap()).unwrap();
    let opts = IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: global_shards.clone(),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    };
    index_workspace(&opts).expect("index dual_pkg + ext_dep");

    let world = MmapWorld::open(&world_path).expect("open world");

    // 1. Workspace shards MUST be stored privately under `<world_dir>/shards/`, NOT global `shards_dir`!
    let ws_shards = world_path.parent().unwrap().join("shards");
    let mut ws_ridx_count = 0usize;
    for entry in fs::read_dir(&ws_shards).unwrap().flatten() {
        if entry.path().extension().and_then(|e| e.to_str()) == Some("ridx") {
            ws_ridx_count += 1;
        }
    }
    assert!(
        ws_ridx_count >= 2,
        "workspace shards must live in private `<world_dir>/shards/`"
    );
    let mut ext_ridx_count = 0usize;
    for entry in fs::read_dir(&global_shards).unwrap().flatten() {
        if entry.path().extension().and_then(|e| e.to_str()) == Some("ridx") {
            ext_ridx_count += 1;
        }
    }
    assert_eq!(
        ext_ridx_count, 1,
        "global `shards_dir` must contain ONLY external crate shards, got {ext_ridx_count}"
    );

    // 2. Workspace `#[macro_export]` macro MUST NOT leak into `ext_dep` external CAS shard!
    assert!(
        world.lookup_exact_symbol("ShouldNotExpandInExt").is_empty(),
        "workspace macro leaked into external dependency CAS shard!"
    );

    // 3. `src/cli_only.rs` declared ONLY by `src/main.rs` MUST belong to the bin crate, NOT `lib`!
    let run_cli_hits = world.lookup_exact_symbol("run_cli");
    assert_eq!(
        run_cli_hits.len(),
        1,
        "run_cli should be indexed once in bin crate: {run_cli_hits:?}"
    );
    let (bin_cid, _, _) = run_cli_hits[0];
    let bin_shard = MmapShard::open(&world.shard_path_for(bin_cid).unwrap()).unwrap();
    assert!(
        bin_shard.view().file_path(0).ends_with("main.rs"),
        "run_cli must belong to main.rs bin crate, got root {}",
        bin_shard.view().file_path(0)
    );
}

fn assert_worlds_semantically_equivalent(inc: &MmapWorld, cold: &MmapWorld) {
    assert!(inc.verify_checksum(), "incremental world checksum invalid");
    assert!(cold.verify_checksum(), "cold world checksum invalid");
    assert_eq!(
        inc.crates().len(),
        cold.crates().len(),
        "crate count mismatch"
    );
    for (a, b) in inc.crates().iter().zip(cold.crates().iter()) {
        assert_eq!(
            a.crate_blake3, b.crate_blake3,
            "crate {} blake3 mismatch",
            a.crate_id
        );
        assert_eq!(
            a.num_files, b.num_files,
            "crate {} num_files mismatch",
            a.crate_id
        );
        assert_eq!(
            a.num_defs, b.num_defs,
            "crate {} num_defs mismatch",
            a.crate_id
        );
        assert_eq!(
            a.num_impls, b.num_impls,
            "crate {} num_impls mismatch",
            a.crate_id
        );
        assert_eq!(
            inc.cfg_bits_for(a.crate_id),
            cold.cfg_bits_for(b.crate_id),
            "crate {} cfg_bits mismatch",
            a.crate_id
        );
    }
    assert_eq!(inc.impls(), cold.impls(), "global_impls mismatch");
    assert_eq!(
        inc.impls_by_self(),
        cold.impls_by_self(),
        "impls_by_self mismatch"
    );
    assert_eq!(
        inc.sym_fst_bytes(),
        cold.sym_fst_bytes(),
        "SymbolFST mismatch"
    );
    assert_eq!(inc.sym_multi(), cold.sym_multi(), "sym_multi mismatch");
    assert_eq!(
        inc.ws_files().len(),
        cold.ws_files().len(),
        "ws_files len mismatch"
    );
    for (i, (fa, fb)) in inc
        .ws_files()
        .iter()
        .zip(cold.ws_files().iter())
        .enumerate()
    {
        assert_eq!(
            inc.str_at(fa.path_off),
            cold.str_at(fb.path_off),
            "ws_file {i} path"
        );
        assert_eq!(fa.crate_id, fb.crate_id, "ws_file {i} crate_id");
        assert_eq!(fa.fn_count, fb.fn_count, "ws_file {i} fn_count");
        assert_eq!(fa.byte_len, fb.byte_len, "ws_file {i} byte_len");
    }
    assert_eq!(
        bytemuck::cast_slice::<_, u8>(inc.ws_fn_spans()),
        bytemuck::cast_slice::<_, u8>(cold.ws_fn_spans()),
        "ws_fn_spans mismatch"
    );
    assert_eq!(
        inc.ident_hashes(),
        cold.ident_hashes(),
        "ident_hashes mismatch"
    );
    let mut p_inc = Vec::new();
    let mut p_cold = Vec::new();
    for &h in inc.ident_hashes() {
        inc.decode_ident_postings(h, &mut p_inc);
        cold.decode_ident_postings(h, &mut p_cold);
        assert_eq!(p_inc, p_cold, "ident postings mismatch for hash {h:#x}");
    }
}

#[test]
fn incremental_publish_equivalence_body_sig_and_fallback() {
    let tmp = TempDirGuard::new("incremental");
    let ws = tmp.path().join("ws");
    write_test_file(
        &ws.join("Cargo.toml"),
        "[workspace]\nmembers = [\"a\", \"b\"]\nresolver = \"2\"\n",
    );
    write_test_file(
        &ws.join("a/Cargo.toml"),
        "[package]\nname = \"a\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    );
    write_test_file(
        &ws.join("a/src/lib.rs"),
        "pub trait Greet { fn hi(&self) -> u32; }\npub struct Alpha;\nimpl Greet for Alpha { fn hi(&self) -> u32 { 1 } }\npub fn keep_me() -> u32 { 42 }\n",
    );
    write_test_file(
        &ws.join("b/Cargo.toml"),
        "[package]\nname = \"b\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\na = { path = \"../a\" }\n",
    );
    write_test_file(
        &ws.join("b/src/lib.rs"),
        "use a::{Alpha, Greet, keep_me};\npub fn run() -> u32 { Alpha.hi() + keep_me() }\n",
    );

    let shards = tmp.path().join("shards");
    let inc_world = tmp.path().join("inc_rsym/world.ridx");
    let cold_world = tmp.path().join("cold_rsym/world.ridx");

    let inc_opts = IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: inc_world.clone(),
        shards_dir: shards.clone(),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    };
    let cold_opts = IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: cold_world.clone(),
        shards_dir: shards,
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    };

    // 0. Initial cold build creates `world.ridx` + `plan.json` + `.stamp`.
    let r0 = index_workspace(&inc_opts).expect("initial build");
    assert!(!r0.incremental);

    // 1. Body-only edit in `b/src/lib.rs` -> incremental fast-path (raw FST + impls reuse!).
    std::thread::sleep(std::time::Duration::from_millis(20));
    write_test_file(
        &ws.join("b/src/lib.rs"),
        "use a::{Alpha, Greet, keep_me};\npub fn run() -> u32 { let x = keep_me(); Alpha.hi() + x + 7 }\n",
    );
    let r1 = refresh_workspace_incremental(&inc_opts).expect("body edit incremental");
    assert!(
        r1.incremental,
        "body-only edit must use incremental fast-path"
    );
    index_workspace(&cold_opts).expect("cold comparison 1");
    assert_worlds_semantically_equivalent(
        &MmapWorld::open(&inc_world).unwrap(),
        &MmapWorld::open(&cold_world).unwrap(),
    );

    // 2. Signature + new symbol + new impl + deleted symbol edit in `a/src/lib.rs` ->
    //    incremental 2-way FST + impls + postings merge!
    std::thread::sleep(std::time::Duration::from_millis(20));
    write_test_file(
        &ws.join("a/src/lib.rs"),
        "pub trait Greet { fn hi(&self) -> u32; }\npub struct Alpha;\npub struct Beta;\nimpl Greet for Alpha { fn hi(&self) -> u32 { 2 } }\nimpl Greet for Beta { fn hi(&self) -> u32 { 3 } }\npub fn added_fn() -> u32 { 99 }\n",
    );
    let r2 = refresh_workspace_incremental(&inc_opts).expect("sig/symbol edit incremental");
    assert!(
        r2.incremental,
        "signature/symbol edit in existing file must use incremental path"
    );
    index_workspace(&cold_opts).expect("cold comparison 2");
    assert_worlds_semantically_equivalent(
        &MmapWorld::open(&inc_world).unwrap(),
        &MmapWorld::open(&cold_world).unwrap(),
    );

    // 3. New `.rs` file added -> watched dir mtime changes -> falls back cleanly to full build!
    std::thread::sleep(std::time::Duration::from_millis(20));
    write_test_file(
        &ws.join("a/src/extra.rs"),
        "pub fn from_extra() -> u32 { 5 }\n",
    );
    let r3 = refresh_workspace_incremental(&inc_opts).expect("new file fallback");
    assert!(
        !r3.incremental,
        "adding a new file must fall back to full rebuild"
    );
    assert!(
        !MmapWorld::open(&inc_world)
            .unwrap()
            .lookup_exact_symbol("from_extra")
            .is_empty(),
        "new file symbol must be indexed after fallback"
    );

    // 4. Deleting discardable `plan.json` + editing file -> falls back cleanly without error.
    let _ = fs::remove_file(plan::plan_path_for(&inc_world));
    std::thread::sleep(std::time::Duration::from_millis(20));
    write_test_file(
        &ws.join("a/src/extra.rs"),
        "pub fn from_extra_v2() -> u32 { 6 }\n",
    );
    let r4 = refresh_workspace_incremental(&inc_opts).expect("missing plan fallback");
    assert!(!r4.incremental);
    assert!(
        !MmapWorld::open(&inc_world)
            .unwrap()
            .lookup_exact_symbol("from_extra_v2")
            .is_empty()
    );
}

#[test]
fn macro_rules_doc_commented_items_and_cfg_attr_derives_indexed() {
    let tmp = TempDirGuard::new("macro-doc");
    let ws = tmp.path().join("macro_doc_ws");

    write_test_file(
        &ws.join("Cargo.toml"),
        r#"
[package]
name = "macro_doc_ws"
version = "0.1.0"
edition = "2021"

[features]
default = ["rt", "serde"]
rt = []
serde = []
off_feat = []
"#,
    );

    write_test_file(
        &ws.join("src/lib.rs"),
        r#"
macro_rules! cfg_rt {
($($item:item)*) => {
    $(
        #[cfg(feature = "rt")]
        $item
    )*
};
}

cfg_rt! {
/// Spawns a task on the runtime.
///
/// ```
/// let s = "hello; { world }";
/// ```
#[track_caller]
pub fn spawn() -> i32 { 1 }

/**
 * Runs a blocking closure on a dedicated thread pool.
 */
pub fn spawn_blocking() -> i32 { 2 }

/// Mixed attrs + docs before struct
#[allow(dead_code)]
/// Second doc line
#[derive(Clone, Debug)]
pub struct LocalSet {
    pub active: bool,
}

/// Enum inside cfg_rt!
pub enum TaskState {
    Running,
    Done,
}

/// Trait inside cfg_rt!
pub trait TaskRunner {
    fn poll_once(&self);
}

/// Impl inside cfg_rt!
impl TaskRunner for LocalSet {
    fn poll_once(&self) {}
}

/// Inline mod inside cfg_rt!
pub mod rt_sub {
    /// Inner item
    pub fn sub_helper() -> u32 { 3 }
}

/// Type alias inside cfg_rt!
pub type TaskHandle = u64;

/// Const inside cfg_rt!
pub const MAX_PENDING: usize = { 4 } + { 4 };

/// Static inside cfg_rt!
pub static DEFAULT_WORKERS: usize = 4;

/// Re-export inside cfg_rt!
pub use rt_sub::sub_helper;
}

#[derive(Clone, core::fmt::Debug, serde::Serialize)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
#[cfg_attr(feature = "off_feat", derive(Hash))]
pub struct DerivedModel {
pub id: u64,
}
"#,
    );

    let world_path = tmp.path().join("world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: tmp.path().join("shards"),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .expect("index macro_doc_ws");

    let world = MmapWorld::open(&world_path).expect("open world");

    for expected_sym in [
        "spawn",
        "spawn_blocking",
        "LocalSet",
        "TaskState",
        "TaskRunner",
        "rt_sub",
        "sub_helper",
        "TaskHandle",
        "MAX_PENDING",
        "DEFAULT_WORKERS",
    ] {
        assert!(
            !world.lookup_exact_symbol(expected_sym).is_empty(),
            "expected doc-commented macro item `{expected_sym}` to be indexed in world.ridx"
        );
    }

    // Verify `DerivedModel` gets separate impl records for Clone, Debug, Serialize, Deserialize
    // (and NOT Hash, whose `cfg_attr` feature is inactive).
    let model_impls = world.impls_for_self_ty(hash64_str("DerivedModel"));
    for tr in ["Clone", "Debug", "Serialize", "Deserialize"] {
        assert!(
            model_impls.iter().any(|r| r.trait_key == hash64_str(tr)),
            "missing derived `{tr}` impl record for DerivedModel"
        );
    }
    assert!(
        !model_impls
            .iter()
            .any(|r| r.trait_key == hash64_str("Hash")),
        "inactive cfg_attr(feature = \"off_feat\", derive(Hash)) must not be active"
    );
}

#[test]
fn stage1_ident_postings_capture_ref_mut_attr_struct_patterns_and_const_generic_impls() {
    use rsym_store::CTX_FIELD;

    let tmp = TempDirGuard::new("o2-o4-stage1");
    let ws = tmp.path().join("o2_o4_ws");

    write_test_file(
        &ws.join("Cargo.toml"),
        r#"
[package]
name = "o2_o4_ws"
version = "0.1.0"
edition = "2021"
"#,
    );

    write_test_file(
        &ws.join("src/lib.rs"),
        r#"
pub struct Packet {
pub header: u32,
pub len: usize,
pub payload: u8,
pub flags: u16,
pub checksum: u32,
}

pub fn unpack_ref_mut(p: Packet) {
let Packet {
    ref header,
    mut len,
    ref mut payload,
    #[allow(unused)] flags,
    #[allow(unused)] checksum: _,
} = p;
let _ = (header, len, payload, flags);
}

pub trait PageTable<const SIZE: usize> {}
pub struct ArchX86;
pub struct ArchArm<const M: usize>;

impl<const N: usize> PageTable<{ 1 << 12 }> for ArchX86 {}
impl<const N: usize, const M: usize> PageTable<{ N > 0 }> for ArchArm<{ N > M }> {}
"#,
    );

    let world_path = tmp.path().join("world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: tmp.path().join("shards"),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .expect("index o2_o4_ws");

    let world = MmapWorld::open(&world_path).expect("open world");

    // Stage 1 function-body postings (fn_idx != u16::MAX) must include CTX_FIELD for
    // `ref header`, `mut len`, `ref mut payload`, `#[allow(unused)] flags`, and `#[allow(unused)] checksum: _`.
    let mut hits = Vec::new();
    for field in ["header", "len", "payload", "flags", "checksum"] {
        world.decode_ident_postings(hash64_str(field), &mut hits);
        assert!(
            hits.iter()
                .any(|&(_, fn_idx, ctx)| fn_idx != u16::MAX && (ctx & CTX_FIELD) != 0),
            "expected function-body CTX_FIELD posting for `{field}`, got: {hits:?}"
        );
    }

    // Const-generic `{ 1 << 12 }` / `{ N > 0 }` / `{ N > M }` impls must hash trait & self type cleanly.
    let pt_impls = world.impls_for_trait(hash64_str("PageTable"));
    assert_eq!(
        pt_impls.len(),
        2,
        "expected both const-generic PageTable impls, got: {pt_impls:?}"
    );
    assert!(
        pt_impls
            .iter()
            .any(|r| r.self_ty_fp == hash64_str("ArchX86")),
        "missing ArchX86 under PageTable trait impls: {pt_impls:?}"
    );
    assert!(
        pt_impls
            .iter()
            .any(|r| r.self_ty_fp == hash64_str("ArchArm")),
        "missing ArchArm under PageTable trait impls: {pt_impls:?}"
    );
    assert!(
        world
            .impls_for_self_ty(hash64_str("ArchX86"))
            .iter()
            .any(|r| r.trait_key == hash64_str("PageTable")),
        "missing PageTable under ArchX86 self_ty impls"
    );
    assert!(
        world
            .impls_for_self_ty(hash64_str("ArchArm"))
            .iter()
            .any(|r| r.trait_key == hash64_str("PageTable")),
        "missing PageTable under ArchArm self_ty impls"
    );
}

#[test]
fn explicit_target_and_features_single_active_config_reuses_cas() {
    let tmp = TempDirGuard::new("target_features_cas");
    let ws = tmp.path().join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        r#"[package]
name = "cfg_ws"
version = "0.1.0"
edition = "2024"

[features]
default = ["kvm"]
kvm = []
mshv = []
"#,
    )
    .unwrap();
    fs::write(
        ws.join("src/lib.rs"),
        r#"#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
pub struct X86ArchRegs;

#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
pub struct ArmArchRegs;

#[cfg(feature = "mshv")]
pub struct MshvOnlyBackend;

#[cfg(feature = "kvm")]
pub struct KvmOnlyBackend;
"#,
    )
    .unwrap();

    let world_path = tmp.path().join("world.ridx");
    let shards_dir = tmp.path().join("shards");

    // 1. Index explicitly for x86_64-unknown-linux-gnu + --no-default-features --features mshv.
    let cfg_x86 = CargoConfig {
        target: Some("x86_64-unknown-linux-gnu".to_owned()),
        features: vec!["mshv".to_owned()],
        no_default_features: true,
        all_features: false,
    };
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: shards_dir.clone(),
        include_std: true,
        threads: 2,
        allow_proc_macros: false,
        cargo_cfg: cfg_x86.clone(),
    })
    .expect("index x86+mshv");

    let w1 = MmapWorld::open(&world_path).expect("open x86 world");
    assert!(!w1.lookup_exact_symbol("X86ArchRegs").is_empty());
    assert!(!w1.lookup_exact_symbol("MshvOnlyBackend").is_empty());
    assert!(w1.lookup_exact_symbol("ArmArchRegs").is_empty());
    assert!(w1.lookup_exact_symbol("KvmOnlyBackend").is_empty());
    assert!(is_world_fresh_for_config(
        &world_path,
        &ws.join("Cargo.toml"),
        true,
        false,
        &cfg_x86
    ));
    assert!(!is_world_fresh_for_config(
        &world_path,
        &ws.join("Cargo.toml"),
        true,
        false,
        &CargoConfig::default()
    ));
    assert_eq!(read_plan_cargo_config(&world_path), Some(cfg_x86));
    drop(w1);

    // 2. Switch same world path to aarch64-apple-darwin + --no-default-features --features kvm.
    let cfg_arm = CargoConfig {
        target: Some("aarch64-apple-darwin".to_owned()),
        features: vec!["kvm".to_owned()],
        no_default_features: true,
        all_features: false,
    };
    let r2 = index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir,
        include_std: true,
        threads: 2,
        allow_proc_macros: false,
        cargo_cfg: cfg_arm.clone(),
    })
    .expect("index arm+kvm");
    assert!(
        r2.cas_hits >= 1,
        "switching target/features must reuse target-independent CAS shards: {r2:?}"
    );

    let w2 = MmapWorld::open(&world_path).expect("open arm world");
    assert!(!w2.lookup_exact_symbol("ArmArchRegs").is_empty());
    assert!(!w2.lookup_exact_symbol("KvmOnlyBackend").is_empty());
    assert!(w2.lookup_exact_symbol("X86ArchRegs").is_empty());
    assert!(w2.lookup_exact_symbol("MshvOnlyBackend").is_empty());
    assert_eq!(read_plan_cargo_config(&world_path), Some(cfg_arm));
}

#[test]
fn stamp_v4_semantic_version_toolchain_and_cas_invalidation() {
    let tmp = TempDirGuard::new("issue9-stamp-v4");
    let ws = tmp.path().join("ws");
    write_test_file(
        &ws.join("Cargo.toml"),
        "[package]\nname = \"ver_demo\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    );
    write_test_file(&ws.join("src/lib.rs"), "pub fn ping() -> u32 { 42 }\n");

    let opts = IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: tmp.path().join("world.ridx"),
        shards_dir: tmp.path().join("shards"),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    };
    index_workspace(&opts).expect("index ver_demo");
    assert!(is_world_fresh(&opts.world_path, &opts.manifest_path, false));

    // 1. Verify exact 10-field RSYM_STAMP_V1 header.
    let stamp_path = world_stamp_path(&opts.world_path);
    let orig_stamp = fs::read_to_string(&stamp_path).expect("read stamp");
    let mut lines = orig_stamp.lines();
    let hdr = lines.next().expect("stamp header");
    let rest: String = lines.map(|l| format!("{l}\n")).collect();
    let parts: Vec<&str> = hdr.split_whitespace().collect();
    assert_eq!(parts.len(), 10, "expected 10-field V1 header: {parts:?}");
    assert_eq!(parts[0], STAMP_MAGIC);
    assert_eq!(parts[0], "RSYM_STAMP_V1");
    assert_eq!(parts[1], FORMAT_VERSION.to_string());
    assert_eq!(parts[2], SEMANTIC_VERSION.to_string());
    assert_eq!(parts[3], "0");
    assert_eq!(parts[8], "default");
    assert_eq!(parts[9].len(), 16, "toolchain_fp must be 16 hex chars");

    // 2. Reject legacy RSYM_STAMP_V2, RSYM_STAMP_V3, and RSYM_STAMP_V4 unconditionally.
    let v2_hdr = format!(
        "RSYM_STAMP_V2 {} 0 0 {} {} {}\n",
        FORMAT_VERSION, parts[5], parts[6], parts[7]
    );
    fs::write(&stamp_path, format!("{v2_hdr}{rest}")).unwrap();
    assert!(
        !is_world_fresh(&opts.world_path, &opts.manifest_path, false),
        "legacy RSYM_STAMP_V2 must be rejected as stale"
    );

    let v3_hdr = format!(
        "RSYM_STAMP_V3 {} 0 0 {} {} {} default\n",
        FORMAT_VERSION, parts[5], parts[6], parts[7]
    );
    fs::write(&stamp_path, format!("{v3_hdr}{rest}")).unwrap();
    assert!(
        !is_world_fresh(&opts.world_path, &opts.manifest_path, false),
        "legacy RSYM_STAMP_V3 must be rejected as stale"
    );

    let v4_hdr = format!(
        "RSYM_STAMP_V4 4 14 0 0 {} {} {} default {}\n",
        parts[5], parts[6], parts[7], parts[9]
    );
    fs::write(&stamp_path, format!("{v4_hdr}{rest}")).unwrap();
    assert!(
        !is_world_fresh(&opts.world_path, &opts.manifest_path, false),
        "legacy RSYM_STAMP_V4 must be rejected as stale"
    );

    // 3. Reject mismatched SEMANTIC_VERSION.
    let mut bad_sem = parts.clone();
    bad_sem[2] = "999999";
    fs::write(&stamp_path, format!("{}\n{rest}", bad_sem.join(" "))).unwrap();
    assert!(
        !is_world_fresh(&opts.world_path, &opts.manifest_path, false),
        "tampered SEMANTIC_VERSION must be rejected as stale"
    );

    // 4. Reject mismatched toolchain_fp.
    let mut bad_tc = parts.clone();
    bad_tc[9] = "deadbeef00000000";
    fs::write(&stamp_path, format!("{}\n{rest}", bad_tc.join(" "))).unwrap();
    assert!(
        !is_world_fresh(&opts.world_path, &opts.manifest_path, false),
        "tampered toolchain_fp must be rejected as stale"
    );

    // Restore valid stamp and confirm freshness returns true.
    fs::write(&stamp_path, &orig_stamp).unwrap();
    assert!(is_world_fresh(&opts.world_path, &opts.manifest_path, false));

    // 5. Verify IndexPlan rejects stale semantic_version and stale toolchain_fp.
    let plan = IndexPlan::load(&opts.world_path).expect("valid plan.json");
    assert_eq!(plan.semantic_version, SEMANTIC_VERSION);
    assert!(
        plan.detect_dirty_crates(
            &opts.world_path,
            false,
            false,
            &CargoConfig::default(),
            "deadbeef00000000",
        )
        .is_none(),
        "IndexPlan must reject mismatched toolchain_fp"
    );
    let mut bad_plan = plan;
    bad_plan.semantic_version = SEMANTIC_VERSION + 1;
    bad_plan.save(&opts.world_path).unwrap();
    assert!(
        IndexPlan::load(&opts.world_path).is_none(),
        "IndexPlan::load must reject mismatched semantic_version"
    );

    // 6. Verify CAS shard content hash separates distinct SEMANTIC_VERSION and toolchain_fp.
    let spec = crate::discovery::DiscoveredCrate {
        crate_id: 0,
        name: "ver_demo".to_owned(),
        shard_kind: rsym_store::SHARD_KIND_EXTERNAL,
        is_workspace: false,
        edition: 2024,
        root_dir: ws.clone(),
        root_file: ws.join("src/lib.rs"),
        files: vec![ws.join("src/lib.rs")],
        features: Vec::new(),
        deps: Vec::new(),
        rev_deps: Vec::new(),
    };
    let h1 = *crate::shard::init_crate_hasher_with_versions(
        &spec,
        FORMAT_VERSION,
        SEMANTIC_VERSION,
        "1111111111111111",
    )
    .finalize()
    .as_bytes();
    let h2 = *crate::shard::init_crate_hasher_with_versions(
        &spec,
        FORMAT_VERSION,
        SEMANTIC_VERSION + 1,
        "1111111111111111",
    )
    .finalize()
    .as_bytes();
    let h3 = *crate::shard::init_crate_hasher_with_versions(
        &spec,
        FORMAT_VERSION,
        SEMANTIC_VERSION,
        "2222222222222222",
    )
    .finalize()
    .as_bytes();
    assert_ne!(h1, h2, "CAS hash must change when SEMANTIC_VERSION bumps");
    assert_ne!(h1, h3, "CAS hash must change when toolchain_fp changes");
}

#[test]
fn stamp_truncation_world_identity_and_toolchain_probe_invariants() {
    let tmp = TempDirGuard::new("stamp_identity");
    let ws = tmp.path().join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"id_demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[features]\ndefault = [\"foo\"]\nfoo = []\nextra = []\n",
    )
    .unwrap();
    fs::write(ws.join("src/lib.rs"), "pub fn base() {}\n").unwrap();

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
    index_workspace(&opts).expect("index id_demo");
    assert!(is_world_fresh(&opts.world_path, &opts.manifest_path, false));

    // Truncating stamp to just the valid header line MUST be rejected as stale!
    let stamp_path = world_stamp_path(&opts.world_path);
    let orig_stamp = fs::read_to_string(&stamp_path).unwrap();
    let hdr_only = format!("{}\n", orig_stamp.lines().next().unwrap());
    fs::write(&stamp_path, &hdr_only).unwrap();
    assert!(
        !is_world_fresh(&opts.world_path, &opts.manifest_path, false),
        "header-only truncated RSYM_STAMP_V4 must be rejected as stale"
    );
    fs::write(&stamp_path, &orig_stamp).unwrap();
    assert!(is_world_fresh(&opts.world_path, &opts.manifest_path, false));

    // `check_world_identity` enforces exact include_std, cargo_cfg, world_sig, and stamp fallback.
    assert!(matches!(
        check_world_identity(
            &world_path,
            &opts.manifest_path,
            false,
            false,
            &CargoConfig::default()
        ),
        WorldIdentityCheck::Compatible { .. }
    ));
    assert!(read_verified_world_plan(&world_path).is_some());
    assert!(matches!(
        check_world_identity(
            &world_path,
            &opts.manifest_path,
            true,
            false,
            &CargoConfig::default()
        ),
        WorldIdentityCheck::Incompatible { .. }
    ));
    let linux_cfg = CargoConfig {
        target: Some("x86_64-unknown-linux-gnu".to_owned()),
        features: vec!["extra".to_owned()],
        no_default_features: true,
        all_features: false,
    };
    assert!(matches!(
        check_world_identity(&world_path, &opts.manifest_path, false, false, &linux_cfg),
        WorldIdentityCheck::Incompatible { .. }
    ));

    // Mid-publish race: plan.json has an older world_sig while stamp still matches old world_sig -> PendingOrMissing.
    let mut stale_plan = IndexPlan::load(&world_path).unwrap();
    stale_plan.world_sig = (1, 1, 1);
    stale_plan.save(&world_path).unwrap();
    assert!(matches!(
        check_world_identity(
            &world_path,
            &opts.manifest_path,
            false,
            false,
            &CargoConfig::default()
        ),
        WorldIdentityCheck::PendingOrMissing
    ));

    // Removing plan.json falls back cleanly to stamp header validation (rejecting mismatched config!).
    let plan_p = plan::plan_path_for(&world_path);
    let _ = fs::remove_file(&plan_p);
    assert!(matches!(
        check_world_identity(
            &world_path,
            &opts.manifest_path,
            false,
            false,
            &CargoConfig::default()
        ),
        WorldIdentityCheck::Compatible { plan: None, .. }
    ));
    assert!(matches!(
        check_world_identity(&world_path, &opts.manifest_path, false, false, &linux_cfg),
        WorldIdentityCheck::Incompatible { .. }
    ));

    // Toolchain probe key hashes `rust-toolchain.toml` contents (detects same-len changes).
    let tc_file = ws.join("rust-toolchain.toml");
    fs::write(&tc_file, "[toolchain]\nchannel = \"1.100.1\"\n").unwrap();
    let k1 = compute_toolchain_probe_key(&ws, &ws, OsStr::new("rustc"));
    fs::write(&tc_file, "[toolchain]\nchannel = \"nightly\"\n").unwrap();
    let k2 = compute_toolchain_probe_key(&ws, &ws, OsStr::new("rustc"));
    assert_ne!(
        k1, k2,
        "probe key must hash rust-toolchain.toml content bytes"
    );
}

#[test]
fn rsym_dir_auto_creates_gitignore_and_cachedir_tag_without_clobbering() {
    let tmp = TempDirGuard::new("rsym_dir_markers");
    let ws = tmp.path().join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"marker_demo\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    fs::write(ws.join("src/lib.rs"), "pub fn ping() -> u32 { 1 }\n").unwrap();

    // 1. Default `.rsym/` directory receives `.gitignore` and `CACHEDIR.TAG`.
    let rsym_dir = ws.join(".rsym");
    let opts = IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: rsym_dir.join("world.ridx"),
        shards_dir: tmp.path().join("shards"),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    };
    index_workspace(&opts).expect("index into .rsym");
    let gitignore = fs::read_to_string(rsym_dir.join(".gitignore")).expect(".gitignore");
    assert!(
        gitignore.lines().any(|l| l.trim() == "*"),
        "got: {gitignore}"
    );
    let tag = fs::read_to_string(rsym_dir.join("CACHEDIR.TAG")).expect("CACHEDIR.TAG");
    assert!(
        tag.starts_with("Signature: 8a477f597d28d172789f06886806bc55\n"),
        "got: {tag}"
    );

    // 2. Existing user-customized `.rsym/.gitignore` is preserved.
    fs::write(rsym_dir.join(".gitignore"), "# custom\n*.ridx\n").unwrap();
    index_workspace(&opts).expect("re-index preserves custom .gitignore");
    assert_eq!(
        fs::read_to_string(rsym_dir.join(".gitignore")).unwrap(),
        "# custom\n*.ridx\n"
    );

    // 3. Non-`.rsym` custom world directory is NOT given a `.gitignore`.
    let custom_dir = tmp.path().join("custom_out");
    let custom_opts = IndexOptions {
        world_path: custom_dir.join("world.ridx"),
        ..opts
    };
    index_workspace(&custom_opts).expect("index into custom dir");
    assert!(!custom_dir.join(".gitignore").exists());
    assert!(!custom_dir.join("CACHEDIR.TAG").exists());
}

#[test]
fn classic_out_dir_prefix_sibling_packages_do_not_cross_contaminate() {
    let tmp = TempDirGuard::new("out-dir-sibling-iso");
    let ws = tmp.path().join("ws");

    write_test_file(
        &ws.join("Cargo.toml"),
        "[workspace]\nmembers = [\"demo\", \"demo-support\"]\nresolver = \"2\"\n",
    );
    write_test_file(
        &ws.join("demo/Cargo.toml"),
        "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    );
    write_test_file(
        &ws.join("demo/src/lib.rs"),
        "include!(concat!(env!(\"OUT_DIR\"), \"/generated.rs\"));\n",
    );
    write_test_file(
        &ws.join("demo-support/Cargo.toml"),
        "[package]\nname = \"demo-support\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    );
    write_test_file(
        &ws.join("demo-support/src/lib.rs"),
        "include!(concat!(env!(\"OUT_DIR\"), \"/generated.rs\"));\n",
    );

    // Classic Cargo OUT_DIR layout where `demo-support` is newer than `demo`.
    write_test_file(
        &ws.join("target/debug/build/demo-11111111/out/generated.rs"),
        "pub fn demo_only_generated() -> u32 { 1 }\n",
    );
    std::thread::sleep(std::time::Duration::from_millis(20));
    write_test_file(
        &ws.join("target/debug/build/demo-support-22222222/out/generated.rs"),
        "pub fn support_only_generated() -> u32 { 2 }\n",
    );

    let world_path = ws.join(".rsym/world.ridx");
    let opts = IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: tmp.path().join("shards"),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    };
    index_workspace(&opts).expect("index sibling OUT_DIR workspace");

    let world = MmapWorld::open(&world_path).expect("open world");
    let demo_hits = world.lookup_exact_symbol("demo_only_generated");
    let support_hits = world.lookup_exact_symbol("support_only_generated");
    assert_eq!(
        demo_hits.len(),
        1,
        "demo must index its own OUT_DIR symbol exactly once (got {demo_hits:?})"
    );
    assert_eq!(
        support_hits.len(),
        1,
        "demo-support must index its own OUT_DIR symbol exactly once (got {support_hits:?})"
    );
    let demo_crate = world.crate_name(demo_hits[0].0);
    let support_crate = world.crate_name(support_hits[0].0);
    assert_eq!(demo_crate, "demo");
    assert_eq!(support_crate, "demo_support");
}
