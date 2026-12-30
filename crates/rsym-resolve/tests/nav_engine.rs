//! Comprehensive multi-file, 2-crate `.ridx` + `world.ridx` end-to-end tests for `rsym-resolve`.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use fst::MapBuilder;
use rsym_index::{IndexOptions, index_workspace};
use rsym_resolve::{DirtyOverlay, ImplFilter, MOD_ROOT, NavEngine};
use rsym_store::{
    CTX_FIELD, CTX_IMPORT, CTX_METHOD_CALL, CTX_PATH_SEG, CTX_QUALIFIED_SEG, CTX_TYPE,
    DEF_FLAG_HAS_BODY, DEF_FLAG_HAS_SELF_PARAM, DEF_FLAG_OUTLINE_MOD, DEF_FLAG_TRAIT_IMPL_ITEM,
    DefKind, DefRecord, FILE_FLAG_CRATE_ROOT, FORMAT_VERSION, HashingWriter, IMPORT_FLAG_GLOB,
    IMPORT_FLAG_PUB, ImplRecord, ImportEdge, LineIndex, MmapShard, MmapWorld, SEMANTIC_VERSION,
    SHARD_KIND_EXTERNAL, SHARD_KIND_WORKSPACE, SHARD_MAGIC, ShardFileEntry, ShardHeader,
    StringPoolBuilder, Visibility, WORLD_MAGIC, WorldCrateDep, WorldCrateEntry, WorldHeader,
    WsFileEntry, WsFnSpan, encode_varint, hash64_str, pack_kind_flags, pack_sym_target,
};

static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("rsym_resolve_test_{tag}_{pid}_{id}"));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp dir");
        let path = rsym_store::canonicalize_clean(&path);
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Minimal v2 `.ridx` shard writer for tests.
struct TestShardBuilder {
    crate_id: u16,
    crate_name: String,
    files: Vec<ShardFileEntry>,
    defs: Vec<DefRecord>,
    impls: Vec<ImplRecord>,
    imports: Vec<ImportEdge>,
    cfgs: Vec<u32>,
    str_pool: StringPoolBuilder,
    sig_pool: Vec<u8>,
}

impl TestShardBuilder {
    fn new(crate_id: u16, crate_name: &str) -> Self {
        let mut str_pool = StringPoolBuilder::new();
        str_pool.intern(crate_name);
        Self {
            crate_id,
            crate_name: crate_name.to_owned(),
            files: Vec::new(),
            defs: Vec::new(),
            impls: Vec::new(),
            imports: Vec::new(),
            cfgs: vec![0], // cfg_id 0 = unconditional
            str_pool,
            sig_pool: vec![0u8], // off 0 = empty sig, cfg 0
        }
    }

    fn add_cfg(&mut self, expr: &str) -> u16 {
        let off = self.str_pool.intern(expr);
        let id = self.cfgs.len() as u16;
        self.cfgs.push(off);
        id
    }

    fn intern_sig(&mut self, cfg_id: u16, sig: &str) -> u32 {
        if cfg_id == 0 && sig.is_empty() {
            return 0;
        }
        let off = self.sig_pool.len() as u32;
        encode_varint(cfg_id as u64, &mut self.sig_pool);
        self.sig_pool.push(rsym_store::PARAM_COUNT_UNKNOWN);
        encode_varint(sig.len() as u64, &mut self.sig_pool);
        self.sig_pool.extend_from_slice(sig.as_bytes());
        off
    }

    fn add_file(&mut self, path: &Path, src: &str, parent_mod_def: u32, flags: u32) -> u16 {
        let path_str = path.to_string_lossy().into_owned();
        let path_off = self.str_pool.intern(&path_str);
        let fid = self.files.len() as u16;
        self.files.push(ShardFileEntry {
            path_off,
            byte_len: src.len() as u32,
            line_count: src.lines().count() as u32 + 1,
            fn_count: 0,
            parent_mod_def,
            file_flags: flags,
        });
        fid
    }

    #[allow(clippy::too_many_arguments)]
    fn add_def(
        &mut self,
        file_id: u16,
        parent_def: u32,
        name: &str,
        kind: DefKind,
        vis: Visibility,
        flags: u16,
        span_start: u32,
        span_len: u32,
        cfg_id: u16,
        sig: &str,
        doc_ptr: u64,
    ) -> u32 {
        let name_off = self.str_pool.intern(name);
        let sig_off = self.intern_sig(cfg_id, sig);
        let idx = self.defs.len() as u32;
        self.defs.push(DefRecord {
            name_off,
            parent_def,
            file_id,
            kind_flags: pack_kind_flags(kind, vis, flags),
            span_start,
            span_len,
            sig_off,
            doc_ptr,
        });
        idx
    }

    fn add_impl(
        &mut self,
        trait_name: Option<&str>,
        self_ty_name: &str,
        impl_def: u32,
        cfg_id: u16,
    ) {
        self.impls.push(ImplRecord {
            trait_key: trait_name.map(hash64_str).unwrap_or(0),
            self_ty_fp: hash64_str(self_ty_name),
            impl_def_id: ImplRecord::pack_impl_def_id(self.crate_id, impl_def, cfg_id),
        });
    }

    fn add_import(&mut self, src_mod: u32, path: &str, alias: &str, flags: u32, cfg_id: u16) {
        let path_off = self.str_pool.intern(path);
        let alias_name = self.str_pool.intern(alias);
        self.imports.push(ImportEdge {
            src_mod,
            path_off,
            alias_name,
            flags_cfg: (flags & 0xFFFF_0000) | (cfg_id as u32),
        });
    }

    fn write_to_cas(&mut self, shards_dir: &Path) -> ([u8; 32], PathBuf) {
        let crate_blake3: [u8; 32] = *blake3::hash(self.crate_name.as_bytes()).as_bytes();
        let hex = blake3::Hash::from(crate_blake3).to_hex();
        let shard_path = shards_dir.join(format!("{hex}.ridx"));

        let crate_name_off = self.str_pool.intern(&self.crate_name);
        let str_bytes = self.str_pool.as_bytes();

        // Compute aligned section offsets cleanly via a two-pass layout or in-memory buffer.
        let mut buf: Vec<u8> = Vec::new();
        let hdr_sz = std::mem::size_of::<ShardHeader>();
        buf.resize(hdr_sz, 0);

        let align8 = |b: &mut Vec<u8>| {
            while !b.len().is_multiple_of(8) {
                b.push(0);
            }
        };

        align8(&mut buf);
        let files_off = buf.len() as u32;
        let files_bytes: &[u8] = bytemuck::cast_slice(&self.files);
        buf.extend_from_slice(files_bytes);
        let files_len = files_bytes.len() as u32;

        align8(&mut buf);
        let defs_off = buf.len() as u32;
        let defs_bytes: &[u8] = bytemuck::cast_slice(&self.defs);
        buf.extend_from_slice(defs_bytes);
        let defs_len = defs_bytes.len() as u32;

        align8(&mut buf);
        let impls_off = buf.len() as u32;
        let impls_bytes: &[u8] = bytemuck::cast_slice(&self.impls);
        buf.extend_from_slice(impls_bytes);
        let impls_len = impls_bytes.len() as u32;

        align8(&mut buf);
        let imports_off = buf.len() as u32;
        let imports_bytes: &[u8] = bytemuck::cast_slice(&self.imports);
        buf.extend_from_slice(imports_bytes);
        let imports_len = imports_bytes.len() as u32;

        align8(&mut buf);
        let cfgs_off = buf.len() as u32;
        let cfgs_bytes: &[u8] = bytemuck::cast_slice(&self.cfgs);
        buf.extend_from_slice(cfgs_bytes);
        let cfgs_len = cfgs_bytes.len() as u32;

        align8(&mut buf);
        let str_pool_off = buf.len() as u32;
        buf.extend_from_slice(str_bytes);
        let str_pool_len = str_bytes.len() as u32;

        align8(&mut buf);
        let sig_pool_off = buf.len() as u32;
        buf.extend_from_slice(&self.sig_pool);
        let sig_pool_len = self.sig_pool.len() as u32;

        let header = ShardHeader {
            magic: SHARD_MAGIC,
            version: FORMAT_VERSION,
            flags: 0,
            crate_blake3,
            crate_name_off,
            num_files: self.files.len() as u32,
            num_defs: self.defs.len() as u32,
            num_impls: self.impls.len() as u32,
            num_imports: self.imports.len() as u32,
            num_cfgs: self.cfgs.len() as u32,
            files_off,
            files_len,
            defs_off,
            defs_len,
            impls_off,
            impls_len,
            imports_off,
            imports_len,
            cfgs_off,
            cfgs_len,
            str_pool_off,
            str_pool_len,
            sig_pool_off,
            sig_pool_len,
        };
        buf[..hdr_sz].copy_from_slice(bytemuck::bytes_of(&header));

        let f = File::create(&shard_path).expect("create shard");
        let mut hw = HashingWriter::new(BufWriter::new(f));
        hw.write_bytes(&buf).expect("write shard");
        hw.finish_with_checksum().expect("finish shard");

        // Sanity-check shard checksum.
        let opened = MmapShard::open(&shard_path).expect("open written shard");
        assert!(opened.view().verify_checksum());

        (crate_blake3, shard_path)
    }
}

fn find_span(src: &str, needle: &str) -> (u32, u32) {
    let start = src
        .find(needle)
        .unwrap_or_else(|| panic!("missing `{needle}` in fixture"));
    (start as u32, needle.len() as u32)
}

fn line_col_of(src: &str, needle: &str) -> (u32, u32) {
    let off = src
        .find(needle)
        .unwrap_or_else(|| panic!("missing `{needle}`")) as u32;
    LineIndex::new(src).line_col(off)
}

fn line_col_of_sub(src: &str, context: &str, sub: &str) -> (u32, u32) {
    let ctx_off = src
        .find(context)
        .unwrap_or_else(|| panic!("missing `{context}`"));
    let rel = context
        .find(sub)
        .unwrap_or_else(|| panic!("missing `{sub}` in `{context}`"));
    LineIndex::new(src).line_col((ctx_off + rel) as u32)
}

struct Fixture {
    _tmp: TempDir,
    world_path: PathBuf,
    app_lib: PathBuf,
    app_sub: PathBuf,
    app_consumer: PathBuf,
    dep_lib: PathBuf,
    dep_detail: PathBuf,
    app_lib_src: String,
    app_sub_src: String,
    app_consumer_src: String,
}

fn build_two_crate_fixture() -> Fixture {
    let tmp = TempDir::new("two_crate");
    let shards_dir = tmp.path.join("shards");
    let app_dir = tmp.path.join("app/src");
    let dep_dir = tmp.path.join("dep_crate/src");
    fs::create_dir_all(&shards_dir).unwrap();
    fs::create_dir_all(&app_dir).unwrap();
    fs::create_dir_all(&dep_dir).unwrap();

    // ------------------------------------------------------------------------
    // Source Files on Disk (real Rust code for cursor parser, pread doc, LineIndex, Stage 2)
    // ------------------------------------------------------------------------
    let app_lib_src = r#"pub mod sub;
pub mod consumer;

pub use crate::sub::{Inner as Alias, *};

/// Main application structure.
pub struct MyStruct {
    pub value: i32,
    pub inner: Alias,
}

pub trait Greeter {
    fn greet(&self) -> i32;
}

impl MyStruct {
    /// Construct a fresh MyStruct.
    pub fn new() -> Self {
        Self { value: 42, inner: glob_exported() }
    }

    /// Compute double the value.
    pub fn helper(&self) -> i32 {
        let fresh = Self::new();
        let _ = fresh.value;
        self.value * 2
    }

    fn secret(&self) -> i32 {
        self.value
    }

    pub fn get_inner(&self) -> Option<&Alias> {
        Some(&self.inner)
    }
}

impl Greeter for MyStruct {
    fn greet(&self) -> i32 {
        self.helper()
    }
}

#[cfg(feature = "disabled_feat")]
pub struct HiddenCfgStruct;

#[cfg(feature = "disabled_feat")]
impl Greeter for HiddenCfgStruct {
    fn greet(&self) -> i32 { 0 }
}

#[cfg(feature = "enabled_feat")]
pub struct ActiveCfgStruct;

pub fn demo(arg: &MyStruct) -> Option<u32> {
    let x: MyStruct = MyStruct::new();
    let _v = x.value;
    let y = MyStruct::new();
    let _h = y.helper();
    let z = arg.get_inner()?;
    Some(z.count)
}
"#
    .to_owned();

    let app_sub_src = r#"/// Doc comment on Inner
/// Second doc line
pub struct Inner {
    pub count: u32,
}

pub fn glob_exported() -> Inner {
    Inner { count: 7 }
}

pub mod deep {
    pub fn back_to_parent() -> super::Inner {
        super::glob_exported()
    }
}
"#
    .to_owned();

    let app_consumer_src = r#"use super::Alias;
use super::glob_exported;
use renamed_dep::DepWidget;
use dep_crate::ReexportedType;

pub fn consume() -> u64 {
    let _a: Alias = glob_exported();
    let w = DepWidget::make();
    let _r: ReexportedType = ReexportedType;
    let _hidden = crate::HiddenCfgStruct;
    let _active = crate::ActiveCfgStruct;
    w.ping()
}
"#
    .to_owned();

    let dep_lib_src = r#"mod detail;
pub use self::detail::ReexportedType;

/// A widget from an external dependency crate.
pub struct DepWidget {
    pub id: u64,
}

impl DepWidget {
    pub fn make() -> Self {
        Self { id: 99 }
    }

    pub fn ping(&self) -> u64 {
        self.id
    }
}

impl Greeter for DepWidget {
    fn greet(&self) -> i32 {
        1
    }
}
"#
    .to_owned();

    let dep_detail_src = r#"/// Re-exported through dep_crate root.
pub struct ReexportedType;

struct PrivateDetail;
"#
    .to_owned();

    let app_lib = app_dir.join("lib.rs");
    let app_sub = app_dir.join("sub.rs");
    let app_consumer = app_dir.join("consumer.rs");
    let dep_lib = dep_dir.join("lib.rs");
    let dep_detail = dep_dir.join("detail.rs");

    fs::write(&app_lib, &app_lib_src).unwrap();
    fs::write(&app_sub, &app_sub_src).unwrap();
    fs::write(&app_consumer, &app_consumer_src).unwrap();
    fs::write(&dep_lib, &dep_lib_src).unwrap();
    fs::write(&dep_detail, &dep_detail_src).unwrap();

    // ------------------------------------------------------------------------
    // Build Crate 0: `app` (workspace)
    // ------------------------------------------------------------------------
    let mut app = TestShardBuilder::new(0, "app");
    let cfg_disabled = app.add_cfg("feature = \"disabled_feat\""); // cfg_id = 1
    let cfg_enabled = app.add_cfg("feature = \"enabled_feat\""); // cfg_id = 2

    let app_f0 = app.add_file(&app_lib, &app_lib_src, u32::MAX, FILE_FLAG_CRATE_ROOT);

    let (s, l) = find_span(&app_lib_src, "pub mod sub;");
    let def_mod_sub = app.add_def(
        app_f0,
        u32::MAX,
        "sub",
        DefKind::Module,
        Visibility::Pub,
        DEF_FLAG_OUTLINE_MOD,
        s,
        l,
        0,
        "pub mod sub",
        0,
    );
    let (s, l) = find_span(&app_lib_src, "pub mod consumer;");
    let def_mod_consumer = app.add_def(
        app_f0,
        u32::MAX,
        "consumer",
        DefKind::Module,
        Visibility::Pub,
        DEF_FLAG_OUTLINE_MOD,
        s,
        l,
        0,
        "pub mod consumer",
        0,
    );

    let app_f1 = app.add_file(&app_sub, &app_sub_src, def_mod_sub, 0);
    let app_f2 = app.add_file(&app_consumer, &app_consumer_src, def_mod_consumer, 0);

    // `app/src/lib.rs` defs
    let (doc_s, doc_l) = find_span(&app_lib_src, "/// Main application structure.");
    let (s, l) = find_span(
        &app_lib_src,
        "pub struct MyStruct {\n    pub value: i32,\n    pub inner: Alias,\n}",
    );
    let def_my_struct = app.add_def(
        app_f0,
        u32::MAX,
        "MyStruct",
        DefKind::Struct,
        Visibility::Pub,
        0,
        s,
        l,
        0,
        "pub struct MyStruct",
        DefRecord::pack_doc_ptr(doc_s, doc_l),
    );
    let (s, l) = find_span(&app_lib_src, "pub value: i32");
    app.add_def(
        app_f0,
        def_my_struct,
        "value",
        DefKind::Field,
        Visibility::Pub,
        0,
        s,
        l,
        0,
        "pub value: i32",
        0,
    );
    let (s, l) = find_span(&app_lib_src, "pub inner: Alias");
    app.add_def(
        app_f0,
        def_my_struct,
        "inner",
        DefKind::Field,
        Visibility::Pub,
        0,
        s,
        l,
        0,
        "pub inner: Alias",
        0,
    );

    let (s, l) = find_span(
        &app_lib_src,
        "pub trait Greeter {\n    fn greet(&self) -> i32;\n}",
    );
    let def_greeter = app.add_def(
        app_f0,
        u32::MAX,
        "Greeter",
        DefKind::Trait,
        Visibility::Pub,
        0,
        s,
        l,
        0,
        "pub trait Greeter",
        0,
    );
    let (s, l) = find_span(&app_lib_src, "fn greet(&self) -> i32;");
    app.add_def(
        app_f0,
        def_greeter,
        "greet",
        DefKind::Fn,
        Visibility::Pub,
        DEF_FLAG_HAS_SELF_PARAM,
        s,
        l,
        0,
        "fn greet(&self) -> i32",
        0,
    );

    let impl_inherent_src = &app_lib_src[app_lib_src.find("impl MyStruct {").unwrap()
        ..app_lib_src
            .find("impl Greeter for MyStruct")
            .unwrap()
            .saturating_sub(2)];
    let impl_inherent_start = app_lib_src.find("impl MyStruct {").unwrap() as u32;
    let def_impl_inherent = app.add_def(
        app_f0,
        u32::MAX,
        "MyStruct",
        DefKind::Impl,
        Visibility::Private,
        0,
        impl_inherent_start,
        impl_inherent_src.len() as u32,
        0,
        "impl MyStruct",
        0,
    );
    app.add_impl(None, "MyStruct", def_impl_inherent, 0);

    let (doc_s, doc_l) = find_span(&app_lib_src, "/// Construct a fresh MyStruct.");
    let (s, l) = find_span(
        &app_lib_src,
        "pub fn new() -> Self {\n        Self { value: 42, inner: glob_exported() }\n    }",
    );
    app.add_def(
        app_f0,
        def_impl_inherent,
        "new",
        DefKind::Fn,
        Visibility::Pub,
        DEF_FLAG_HAS_BODY,
        s,
        l,
        0,
        "pub fn new() -> Self",
        DefRecord::pack_doc_ptr(doc_s, doc_l),
    );

    let (doc_s, doc_l) = find_span(&app_lib_src, "/// Compute double the value.");
    let (s, l) = find_span(
        &app_lib_src,
        "pub fn helper(&self) -> i32 {\n        let fresh = Self::new();\n        let _ = fresh.value;\n        self.value * 2\n    }",
    );
    app.add_def(
        app_f0,
        def_impl_inherent,
        "helper",
        DefKind::Fn,
        Visibility::Pub,
        DEF_FLAG_HAS_BODY | DEF_FLAG_HAS_SELF_PARAM,
        s,
        l,
        0,
        "pub fn helper(&self) -> i32",
        DefRecord::pack_doc_ptr(doc_s, doc_l),
    );

    let (s, l) = find_span(
        &app_lib_src,
        "fn secret(&self) -> i32 {\n        self.value\n    }",
    );
    app.add_def(
        app_f0,
        def_impl_inherent,
        "secret",
        DefKind::Fn,
        Visibility::Private,
        DEF_FLAG_HAS_BODY | DEF_FLAG_HAS_SELF_PARAM,
        s,
        l,
        0,
        "fn secret(&self) -> i32",
        0,
    );

    let (s, l) = find_span(
        &app_lib_src,
        "pub fn get_inner(&self) -> Option<&Alias> {\n        Some(&self.inner)\n    }",
    );
    app.add_def(
        app_f0,
        def_impl_inherent,
        "get_inner",
        DefKind::Fn,
        Visibility::Pub,
        DEF_FLAG_HAS_BODY | DEF_FLAG_HAS_SELF_PARAM,
        s,
        l,
        0,
        "pub fn get_inner(&self) -> Option<&Alias>",
        0,
    );

    let (s, l) = find_span(
        &app_lib_src,
        "impl Greeter for MyStruct {\n    fn greet(&self) -> i32 {\n        self.helper()\n    }\n}",
    );
    let def_impl_greeter = app.add_def(
        app_f0,
        u32::MAX,
        "MyStruct",
        DefKind::Impl,
        Visibility::Private,
        0,
        s,
        l,
        0,
        "impl Greeter for MyStruct",
        0,
    );
    app.add_impl(Some("Greeter"), "MyStruct", def_impl_greeter, 0);

    let (s, l) = find_span(
        &app_lib_src,
        "fn greet(&self) -> i32 {\n        self.helper()\n    }",
    );
    app.add_def(
        app_f0,
        def_impl_greeter,
        "greet",
        DefKind::Fn,
        Visibility::Private,
        DEF_FLAG_HAS_BODY | DEF_FLAG_HAS_SELF_PARAM | DEF_FLAG_TRAIT_IMPL_ITEM,
        s,
        l,
        0,
        "fn greet(&self) -> i32",
        0,
    );

    // Inactive #[cfg] struct + impl (cfg_disabled = 1, bit 1 = 0!)
    let (s, l) = find_span(&app_lib_src, "pub struct HiddenCfgStruct;");
    app.add_def(
        app_f0,
        u32::MAX,
        "HiddenCfgStruct",
        DefKind::Struct,
        Visibility::Pub,
        0,
        s,
        l,
        cfg_disabled,
        "pub struct HiddenCfgStruct",
        0,
    );
    let (s, l) = find_span(
        &app_lib_src,
        "impl Greeter for HiddenCfgStruct {\n    fn greet(&self) -> i32 { 0 }\n}",
    );
    let def_hidden_impl = app.add_def(
        app_f0,
        u32::MAX,
        "HiddenCfgStruct",
        DefKind::Impl,
        Visibility::Private,
        0,
        s,
        l,
        cfg_disabled,
        "impl Greeter for HiddenCfgStruct",
        0,
    );
    app.add_impl(
        Some("Greeter"),
        "HiddenCfgStruct",
        def_hidden_impl,
        cfg_disabled,
    );

    // Active #[cfg] struct (cfg_enabled = 2, bit 2 = 1!)
    let (s, l) = find_span(&app_lib_src, "pub struct ActiveCfgStruct;");
    app.add_def(
        app_f0,
        u32::MAX,
        "ActiveCfgStruct",
        DefKind::Struct,
        Visibility::Pub,
        0,
        s,
        l,
        cfg_enabled,
        "pub struct ActiveCfgStruct",
        0,
    );

    let (s, l) = find_span(
        &app_lib_src,
        "pub fn demo(arg: &MyStruct) -> Option<u32> {\n    let x: MyStruct = MyStruct::new();\n    let _v = x.value;\n    let y = MyStruct::new();\n    let _h = y.helper();\n    let z = arg.get_inner()?;\n    Some(z.count)\n}",
    );
    app.add_def(
        app_f0,
        u32::MAX,
        "demo",
        DefKind::Fn,
        Visibility::Pub,
        DEF_FLAG_HAS_BODY,
        s,
        l,
        0,
        "pub fn demo(arg: &MyStruct) -> Option<u32>",
        0,
    );

    // `app/src/lib.rs` imports: `pub use crate::sub::{Inner as Alias, *};`
    app.add_import(MOD_ROOT, "crate::sub::Inner", "Alias", IMPORT_FLAG_PUB, 0);
    app.add_import(
        MOD_ROOT,
        "crate::sub",
        "",
        IMPORT_FLAG_PUB | IMPORT_FLAG_GLOB,
        0,
    );

    // `app/src/sub.rs` defs (file 1, owned by `def_mod_sub`)
    let (doc_s, doc_l) = find_span(
        &app_sub_src,
        "/// Doc comment on Inner\n/// Second doc line",
    );
    let (s, l) = find_span(&app_sub_src, "pub struct Inner {\n    pub count: u32,\n}");
    let def_inner = app.add_def(
        app_f1,
        u32::MAX,
        "Inner",
        DefKind::Struct,
        Visibility::Pub,
        0,
        s,
        l,
        0,
        "pub struct Inner",
        DefRecord::pack_doc_ptr(doc_s, doc_l),
    );
    let (s, l) = find_span(&app_sub_src, "pub count: u32");
    app.add_def(
        app_f1,
        def_inner,
        "count",
        DefKind::Field,
        Visibility::Pub,
        0,
        s,
        l,
        0,
        "pub count: u32",
        0,
    );

    let (s, l) = find_span(
        &app_sub_src,
        "pub fn glob_exported() -> Inner {\n    Inner { count: 7 }\n}",
    );
    app.add_def(
        app_f1,
        u32::MAX,
        "glob_exported",
        DefKind::Fn,
        Visibility::Pub,
        DEF_FLAG_HAS_BODY,
        s,
        l,
        0,
        "pub fn glob_exported() -> Inner",
        0,
    );

    let (s, l) = find_span(
        &app_sub_src,
        "pub mod deep {\n    pub fn back_to_parent() -> super::Inner {\n        super::glob_exported()\n    }\n}",
    );
    let def_mod_deep = app.add_def(
        app_f1,
        u32::MAX,
        "deep",
        DefKind::Module,
        Visibility::Pub,
        0,
        s,
        l,
        0,
        "pub mod deep",
        0,
    );
    let (s, l) = find_span(
        &app_sub_src,
        "pub fn back_to_parent() -> super::Inner {\n        super::glob_exported()\n    }",
    );
    app.add_def(
        app_f1,
        def_mod_deep,
        "back_to_parent",
        DefKind::Fn,
        Visibility::Pub,
        DEF_FLAG_HAS_BODY,
        s,
        l,
        0,
        "pub fn back_to_parent() -> super::Inner",
        0,
    );

    // `app/src/consumer.rs` defs + imports (explicitly test BOTH `0x8000_0000 | file_id` AND `def_mod_consumer`!)
    let (s, l) = find_span(
        &app_consumer_src,
        "pub fn consume() -> u64 {\n    let _a: Alias = glob_exported();\n    let w = DepWidget::make();\n    let _r: ReexportedType = ReexportedType;\n    let _hidden = crate::HiddenCfgStruct;\n    let _active = crate::ActiveCfgStruct;\n    w.ping()\n}",
    );
    app.add_def(
        app_f2,
        u32::MAX,
        "consume",
        DefKind::Fn,
        Visibility::Pub,
        DEF_FLAG_HAS_BODY,
        s,
        l,
        0,
        "pub fn consume() -> u64",
        0,
    );
    // Mix file-tagged `0x8000_0000 | file_id` and direct `def_mod_consumer` to test both encodings!
    app.add_import(0x8000_0000 | (app_f2 as u32), "super::Alias", "", 0, 0);
    app.add_import(def_mod_consumer, "super::glob_exported", "", 0, 0);
    app.add_import(
        0x8000_0000 | (app_f2 as u32),
        "renamed_dep::DepWidget",
        "",
        0,
        0,
    );
    app.add_import(def_mod_consumer, "dep_crate::ReexportedType", "", 0, 0);

    // ------------------------------------------------------------------------
    // Build Crate 1: `dep_crate` (external dependency)
    // ------------------------------------------------------------------------
    let mut dep = TestShardBuilder::new(1, "dep_crate");
    let dep_f0 = dep.add_file(&dep_lib, &dep_lib_src, u32::MAX, FILE_FLAG_CRATE_ROOT);
    let (s, l) = find_span(&dep_lib_src, "mod detail;");
    let def_mod_detail = dep.add_def(
        dep_f0,
        u32::MAX,
        "detail",
        DefKind::Module,
        Visibility::Private,
        DEF_FLAG_OUTLINE_MOD,
        s,
        l,
        0,
        "mod detail",
        0,
    );
    let dep_f1 = dep.add_file(&dep_detail, &dep_detail_src, def_mod_detail, 0);

    let (doc_s, doc_l) = find_span(
        &dep_lib_src,
        "/// A widget from an external dependency crate.",
    );
    let (s, l) = find_span(&dep_lib_src, "pub struct DepWidget {\n    pub id: u64,\n}");
    let def_dep_widget = dep.add_def(
        dep_f0,
        u32::MAX,
        "DepWidget",
        DefKind::Struct,
        Visibility::Pub,
        0,
        s,
        l,
        0,
        "pub struct DepWidget",
        DefRecord::pack_doc_ptr(doc_s, doc_l),
    );
    let (s, l) = find_span(&dep_lib_src, "pub id: u64");
    dep.add_def(
        dep_f0,
        def_dep_widget,
        "id",
        DefKind::Field,
        Visibility::Pub,
        0,
        s,
        l,
        0,
        "pub id: u64",
        0,
    );

    let (s, l) = find_span(
        &dep_lib_src,
        "impl DepWidget {\n    pub fn make() -> Self {\n        Self { id: 99 }\n    }\n\n    pub fn ping(&self) -> u64 {\n        self.id\n    }\n}",
    );
    let def_dep_impl = dep.add_def(
        dep_f0,
        u32::MAX,
        "DepWidget",
        DefKind::Impl,
        Visibility::Private,
        0,
        s,
        l,
        0,
        "impl DepWidget",
        0,
    );
    dep.add_impl(None, "DepWidget", def_dep_impl, 0);

    let (s, l) = find_span(
        &dep_lib_src,
        "pub fn make() -> Self {\n        Self { id: 99 }\n    }",
    );
    dep.add_def(
        dep_f0,
        def_dep_impl,
        "make",
        DefKind::Fn,
        Visibility::Pub,
        DEF_FLAG_HAS_BODY,
        s,
        l,
        0,
        "pub fn make() -> Self",
        0,
    );
    let (s, l) = find_span(
        &dep_lib_src,
        "pub fn ping(&self) -> u64 {\n        self.id\n    }",
    );
    dep.add_def(
        dep_f0,
        def_dep_impl,
        "ping",
        DefKind::Fn,
        Visibility::Pub,
        DEF_FLAG_HAS_BODY | DEF_FLAG_HAS_SELF_PARAM,
        s,
        l,
        0,
        "pub fn ping(&self) -> u64",
        0,
    );

    let (s, l) = find_span(
        &dep_lib_src,
        "impl Greeter for DepWidget {\n    fn greet(&self) -> i32 {\n        1\n    }\n}",
    );
    let def_dep_greeter = dep.add_def(
        dep_f0,
        u32::MAX,
        "DepWidget",
        DefKind::Impl,
        Visibility::Private,
        0,
        s,
        l,
        0,
        "impl Greeter for DepWidget",
        0,
    );
    dep.add_impl(Some("Greeter"), "DepWidget", def_dep_greeter, 0);

    // `pub use self::detail::ReexportedType;` in `dep_crate` root
    dep.add_import(
        MOD_ROOT,
        "self::detail::ReexportedType",
        "",
        IMPORT_FLAG_PUB,
        0,
    );

    // `dep_crate/src/detail.rs`
    let (doc_s, doc_l) = find_span(&dep_detail_src, "/// Re-exported through dep_crate root.");
    let (s, l) = find_span(&dep_detail_src, "pub struct ReexportedType;");
    dep.add_def(
        dep_f1,
        u32::MAX,
        "ReexportedType",
        DefKind::Struct,
        Visibility::Pub,
        0,
        s,
        l,
        0,
        "pub struct ReexportedType",
        DefRecord::pack_doc_ptr(doc_s, doc_l),
    );
    let (s, l) = find_span(&dep_detail_src, "struct PrivateDetail;");
    dep.add_def(
        dep_f1,
        u32::MAX,
        "PrivateDetail",
        DefKind::Struct,
        Visibility::Private,
        0,
        s,
        l,
        0,
        "struct PrivateDetail",
        0,
    );

    // Write both CAS shards to disk
    let (app_blake3, _) = app.write_to_cas(&shards_dir);
    let (dep_blake3, _) = dep.write_to_cas(&shards_dir);

    // ------------------------------------------------------------------------
    // Build merged `world.ridx` v2
    // ------------------------------------------------------------------------
    let mut ws_str = StringPoolBuilder::new();
    let ws_root_off = ws_str.intern(&tmp.path.to_string_lossy());
    let shards_dir_off = ws_str.intern(&shards_dir.to_string_lossy());

    let app_name_off = ws_str.intern("app");
    let app_root_off = ws_str.intern(&app_lib.to_string_lossy());
    let dep_name_off = ws_str.intern("dep_crate");
    let dep_root_off = ws_str.intern(&dep_lib.to_string_lossy());

    // Crate deps for `app` (crate 0): both `"dep_crate"` and renamed `"renamed_dep"` -> crate 1
    let dep_extern_1 = ws_str.intern("dep_crate");
    let dep_extern_2 = ws_str.intern("renamed_dep");
    let crate_deps = vec![
        WorldCrateDep {
            from_crate: 0,
            to_crate: 1,
            extern_name_off: dep_extern_1,
        },
        WorldCrateDep {
            from_crate: 0,
            to_crate: 1,
            extern_name_off: dep_extern_2,
        },
    ];

    // cfg_bits: for crate 0 (`app`): bit 0 = 1 (unconditional), bit 1 = 0 (`disabled_feat`), bit 2 = 1 (`enabled_feat`) => 0b0000_0101 = 0x05!
    // for crate 1 (`dep_crate`): bit 0 = 1 => 0x01.
    let cfg_bits: Vec<u8> = vec![0b0000_0101, 0b0000_0001];

    let rev_deps: Vec<u16> = vec![0u16, 0u16, 1u16];
    let crates = vec![
        WorldCrateEntry {
            crate_blake3: app_blake3,
            name_off: app_name_off,
            root_path_off: app_root_off,
            crate_id: 0,
            is_workspace: 1,
            edition: 2024,
            root_file_idx: 0,
            num_files: app.files.len() as u32,
            num_defs: app.defs.len() as u32,
            num_impls: app.impls.len() as u32,
            deps_start: 0,
            deps_len: crate_deps.len() as u32,
            rev_deps_start: 0,
            rev_deps_len: 1,
            cfg_bits_off: 0,
            cfg_bits_len: 1,
            shard_kind: SHARD_KIND_WORKSPACE,
        },
        WorldCrateEntry {
            crate_blake3: dep_blake3,
            name_off: dep_name_off,
            root_path_off: dep_root_off,
            crate_id: 1,
            is_workspace: 0,
            edition: 2024,
            root_file_idx: 0,
            num_files: dep.files.len() as u32,
            num_defs: dep.defs.len() as u32,
            num_impls: dep.impls.len() as u32,
            deps_start: 0,
            deps_len: 0,
            rev_deps_start: 1,
            rev_deps_len: 2,
            cfg_bits_off: 1,
            cfg_bits_len: 1,
            shard_kind: SHARD_KIND_EXTERNAL,
        },
    ];

    // Workspace files & fn body spans (for Stage 1 + Stage 2 `find_refs`!)
    let body_span = |src: &str, sig_prefix: &str| -> WsFnSpan {
        let p = src.find(sig_prefix).unwrap();
        let brace = src[p..].find('{').unwrap() + p;
        // Find matching closing brace
        let mut depth = 0i32;
        let mut end = brace;
        for (i, ch) in src[brace..].char_indices() {
            match ch {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        end = brace + i + 1;
                        break;
                    }
                }
                _ => {}
            }
        }
        WsFnSpan {
            body_start: brace as u32,
            body_len: (end - brace) as u32,
        }
    };

    // File 0 (`app/src/lib.rs`) has 3 fns indexed for Stage 2:
    // fn_idx 0 = helper, fn_idx 1 = greet (in impl Greeter), fn_idx 2 = demo
    let span_helper = body_span(&app_lib_src, "pub fn helper(&self)");
    let span_greet = body_span(&app_lib_src, "fn greet(&self) -> i32 {");
    let span_demo = body_span(&app_lib_src, "pub fn demo(arg: &MyStruct)");
    // File 2 (`app/src/consumer.rs`) has 1 fn: consume
    let span_consume = body_span(&app_consumer_src, "pub fn consume()");

    let ws_fn_spans = vec![span_helper, span_greet, span_demo, span_consume];

    let ws_f0_off = ws_str.intern(&app_lib.to_string_lossy());
    let ws_f1_off = ws_str.intern(&app_sub.to_string_lossy());
    let ws_f2_off = ws_str.intern(&app_consumer.to_string_lossy());
    let ws_files = vec![
        WsFileEntry {
            path_off: ws_f0_off,
            fn_base: 0,
            crate_id: 0,
            fn_count: 3,
            byte_len: app_lib_src.len() as u32,
        },
        WsFileEntry {
            path_off: ws_f1_off,
            fn_base: 3,
            crate_id: 0,
            fn_count: 0,
            byte_len: app_sub_src.len() as u32,
        },
        WsFileEntry {
            path_off: ws_f2_off,
            fn_base: 3,
            crate_id: 0,
            fn_count: 1,
            byte_len: app_consumer_src.len() as u32,
        },
    ];

    // Global Impls sorted by `(trait_key, self_ty_fp, impl_def_id)` + `impls_by_self` index
    let mut global_impls = Vec::new();
    global_impls.extend_from_slice(&app.impls);
    global_impls.extend_from_slice(&dep.impls);
    global_impls.sort_by_key(|r| (r.trait_key, r.self_ty_fp, r.impl_def_id));

    let mut impls_by_self: Vec<u32> = (0..global_impls.len() as u32).collect();
    impls_by_self.sort_by_key(|&i| {
        let r = global_impls[i as usize];
        (r.self_ty_fp, r.trait_key, r.impl_def_id)
    });

    // Build `sym_fst` + `sym_multi` from both crates
    let mut by_name: BTreeMap<String, Vec<u64>> = BTreeMap::new();
    for (cid, builder) in [(0u16, &app), (1u16, &dep)] {
        for (idx, d) in builder.defs.iter().enumerate() {
            let kind = rsym_store::unpack_kind(d.kind_flags);
            if kind == DefKind::Impl {
                continue;
            }
            let name = rsym_store::read_pool_str(builder.str_pool.as_bytes(), d.name_off);
            if name.is_empty() {
                continue;
            }
            by_name
                .entry(name.to_owned())
                .or_default()
                .push(pack_sym_target(cid, idx as u32, kind));
        }
    }

    let mut sym_multi: Vec<u64> = Vec::new();
    let mut fst_builder = MapBuilder::memory();
    for (name, targets) in by_name {
        let val = if targets.len() == 1 {
            targets[0]
        } else {
            let off = sym_multi.len() as u64;
            let cnt = targets.len() as u64;
            sym_multi.extend_from_slice(&targets);
            (1u64 << 63) | (off << 24) | cnt
        };
        fst_builder.insert(&name, val).unwrap();
    }
    let sym_fst_bytes = fst_builder.into_inner().unwrap();

    // Build Dim 1 ident postings & Dim 2 bigram postings for `helper`, `new`, `MyStruct`, `value`
    let mut ident_map: BTreeMap<u64, Vec<(u64, u8)>> = BTreeMap::new();
    let mut add_ident = |ident: &str, ws_fid: u16, fn_idx: u16, ctx: u8| {
        let uid = ((ws_fid as u64) << 16) | (fn_idx as u64);
        ident_map
            .entry(hash64_str(ident))
            .or_default()
            .push((uid, ctx));
    };
    // `helper` called as `.helper()` in greet (file 0, fn 1) and demo (file 0, fn 2)
    add_ident("helper", 0, 1, CTX_METHOD_CALL);
    add_ident("helper", 0, 2, CTX_METHOD_CALL);
    // `new` called as `Self::new()` in helper (file 0, fn 0) and `MyStruct::new()` in demo (file 0, fn 2)
    add_ident("new", 0, 0, CTX_QUALIFIED_SEG);
    add_ident("new", 0, 2, CTX_QUALIFIED_SEG);
    // `value` accessed as field in helper (file 0, fn 0) and demo (file 0, fn 2)
    add_ident("value", 0, 0, CTX_FIELD);
    add_ident("value", 0, 2, CTX_FIELD);
    // `MyStruct` referenced at item level in file 0 and in demo (file 0, fn 2)
    add_ident("MyStruct", 0, 2, CTX_TYPE | CTX_PATH_SEG);
    add_ident("MyStruct", 0, u16::MAX, CTX_TYPE | CTX_IMPORT);

    let mut ident_hashes: Vec<u64> = Vec::new();
    let mut ident_offs: Vec<u32> = vec![0];
    let mut ident_postings: Vec<u8> = Vec::new();
    for (h, mut list) in ident_map {
        list.sort_by_key(|&(uid, _)| uid);
        ident_hashes.push(h);
        let mut prev = 0u64;
        for (uid, ctx) in list {
            encode_varint(uid - prev, &mut ident_postings);
            ident_postings.push(ctx);
            prev = uid;
        }
        ident_offs.push(ident_postings.len() as u32);
    }

    // Serialize `world.ridx`
    let world_path = tmp.path.join("world.ridx");
    let hdr_sz = std::mem::size_of::<WorldHeader>();
    let mut wbuf: Vec<u8> = vec![0u8; hdr_sz];
    let align8 = |b: &mut Vec<u8>| {
        while !b.len().is_multiple_of(8) {
            b.push(0);
        }
    };

    align8(&mut wbuf);
    let crates_off = wbuf.len() as u32;
    let crates_bytes: &[u8] = bytemuck::cast_slice(&crates);
    wbuf.extend_from_slice(crates_bytes);
    let crates_len = crates_bytes.len() as u32;

    align8(&mut wbuf);
    let crate_deps_off = wbuf.len() as u32;
    let deps_bytes: &[u8] = bytemuck::cast_slice(&crate_deps);
    wbuf.extend_from_slice(deps_bytes);
    let crate_deps_len = deps_bytes.len() as u32;

    align8(&mut wbuf);
    let rev_deps_off = wbuf.len() as u32;
    let rdeps_bytes: &[u8] = bytemuck::cast_slice(&rev_deps);
    wbuf.extend_from_slice(rdeps_bytes);
    let rev_deps_len = rdeps_bytes.len() as u32;

    align8(&mut wbuf);
    let cfg_bits_off = wbuf.len() as u32;
    wbuf.extend_from_slice(&cfg_bits);
    let cfg_bits_len = cfg_bits.len() as u32;

    align8(&mut wbuf);
    let ws_files_off = wbuf.len() as u32;
    let wf_bytes: &[u8] = bytemuck::cast_slice(&ws_files);
    wbuf.extend_from_slice(wf_bytes);
    let ws_files_len = wf_bytes.len() as u32;

    align8(&mut wbuf);
    let ws_fn_spans_off = wbuf.len() as u32;
    let wfs_bytes: &[u8] = bytemuck::cast_slice(&ws_fn_spans);
    wbuf.extend_from_slice(wfs_bytes);
    let ws_fn_spans_len = wfs_bytes.len() as u32;

    align8(&mut wbuf);
    let ws_str_pool_off = wbuf.len() as u32;
    let ws_str_bytes = ws_str.as_bytes();
    wbuf.extend_from_slice(ws_str_bytes);
    let ws_str_pool_len = ws_str_bytes.len() as u32;

    align8(&mut wbuf);
    let impls_off = wbuf.len() as u32;
    let gi_bytes: &[u8] = bytemuck::cast_slice(&global_impls);
    wbuf.extend_from_slice(gi_bytes);
    let impls_len = gi_bytes.len() as u32;

    align8(&mut wbuf);
    let impls_by_self_off = wbuf.len() as u32;
    let ibs_bytes: &[u8] = bytemuck::cast_slice(&impls_by_self);
    wbuf.extend_from_slice(ibs_bytes);
    let impls_by_self_len = ibs_bytes.len() as u32;

    align8(&mut wbuf);
    let sym_fst_off = wbuf.len() as u32;
    wbuf.extend_from_slice(&sym_fst_bytes);
    let sym_fst_len = sym_fst_bytes.len() as u32;

    align8(&mut wbuf);
    let sym_multi_off = wbuf.len() as u32;
    let sm_bytes: &[u8] = bytemuck::cast_slice(&sym_multi);
    wbuf.extend_from_slice(sm_bytes);
    let sym_multi_len = sm_bytes.len() as u32;

    align8(&mut wbuf);
    let ident_hashes_off = wbuf.len() as u32;
    let ih_bytes: &[u8] = bytemuck::cast_slice(&ident_hashes);
    wbuf.extend_from_slice(ih_bytes);
    let ident_hashes_len = ih_bytes.len() as u32;

    align8(&mut wbuf);
    let ident_offs_off = wbuf.len() as u32;
    let io_bytes: &[u8] = bytemuck::cast_slice(&ident_offs);
    wbuf.extend_from_slice(io_bytes);
    let ident_offs_len = io_bytes.len() as u32;

    align8(&mut wbuf);
    let ident_postings_off = wbuf.len() as u32;
    wbuf.extend_from_slice(&ident_postings);
    let ident_postings_len = ident_postings.len() as u32;

    let wh = WorldHeader {
        magic: WORLD_MAGIC,
        version: FORMAT_VERSION,
        flags: 0,
        num_crates: crates.len() as u32,
        num_ws_crates: 1,
        num_ws_files: ws_files.len() as u32,
        num_ws_fns: ws_fn_spans.len() as u32,
        num_global_impls: global_impls.len() as u32,
        num_ident_keys: ident_hashes.len() as u32,
        num_crate_deps: crate_deps.len() as u32,
        semantic_version: SEMANTIC_VERSION,
        ws_root_off,
        shards_dir_off,
        crates_off,
        crates_len,
        crate_deps_off,
        crate_deps_len,
        rev_deps_off,
        rev_deps_len,
        cfg_bits_off,
        cfg_bits_len,
        ws_files_off,
        ws_files_len,
        ws_fn_spans_off,
        ws_fn_spans_len,
        ws_str_pool_off,
        ws_str_pool_len,
        impls_off,
        impls_len,
        impls_by_self_off,
        impls_by_self_len,
        sym_fst_off,
        sym_fst_len,
        sym_multi_off,
        sym_multi_len,
        ident_hashes_off,
        ident_hashes_len,
        ident_offs_off,
        ident_offs_len,
        ident_postings_off,
        ident_postings_len,
    };
    wbuf[..hdr_sz].copy_from_slice(bytemuck::bytes_of(&wh));

    let f = File::create(&world_path).unwrap();
    let mut hw = HashingWriter::new(BufWriter::new(f));
    hw.write_bytes(&wbuf).unwrap();
    hw.finish_with_checksum().unwrap();

    let check = MmapWorld::open(&world_path).unwrap();
    assert!(check.verify_checksum());

    Fixture {
        _tmp: tmp,
        world_path,
        app_lib,
        app_sub,
        app_consumer,
        dep_lib,
        dep_detail,
        app_lib_src,
        app_sub_src,
        app_consumer_src,
    }
}

#[test]
fn nested_use_reexport_glob_and_super() {
    let fx = build_two_crate_fixture();
    let engine = NavEngine::open(&fx.world_path).unwrap();

    // 1a. Click `Inner` inside `pub use crate::sub::{Inner as Alias, *};`
    let (line, col) = line_col_of_sub(&fx.app_lib_src, "Inner as Alias", "Inner");
    let defs = engine.goto_def(&fx.app_lib, line, col).unwrap();
    assert_eq!(defs.len(), 1);
    assert_eq!(defs[0].name, "Inner");
    assert_eq!(defs[0].kind, "struct");
    assert_eq!(defs[0].module_path, "crate::sub");
    assert_eq!(defs[0].location.file, fx.app_sub.to_string_lossy());

    // 1b. Click `Alias` inside `Inner as Alias` -> still jumps to `sub::Inner`!
    let (line, col) = line_col_of_sub(&fx.app_lib_src, "Inner as Alias", "Alias");
    let defs = engine.goto_def(&fx.app_lib, line, col).unwrap();
    assert_eq!(defs.len(), 1);
    assert_eq!(defs[0].name, "Inner");
    assert_eq!(defs[0].module_path, "crate::sub");

    // 1c. `use super::Alias;` in `consumer.rs` -> follows `super::` -> `pub use crate::sub::Inner as Alias` -> `sub::Inner`!
    let (line, col) = line_col_of_sub(&fx.app_consumer_src, "let _a: Alias", "Alias");
    let defs = engine.goto_def(&fx.app_consumer, line, col).unwrap();
    assert_eq!(defs.len(), 1);
    assert_eq!(defs[0].name, "Inner");
    assert_eq!(defs[0].module_path, "crate::sub");

    // 1d. `glob_exported()` in `consumer.rs` -> follows `super::glob_exported` -> glob `pub use crate::sub::*;` -> `sub::glob_exported`!
    let (line, col) = line_col_of_sub(&fx.app_consumer_src, "= glob_exported()", "glob_exported");
    let defs = engine.goto_def(&fx.app_consumer, line, col).unwrap();
    assert_eq!(defs.len(), 1);
    assert_eq!(defs[0].name, "glob_exported");
    assert_eq!(defs[0].kind, "fn");
    assert_eq!(defs[0].module_path, "crate::sub");

    // 1e. `super::Inner` inside inline `pub mod deep` in `sub.rs` -> resolves to `sub::Inner`!
    let (line, col) = line_col_of_sub(&fx.app_sub_src, "-> super::Inner", "Inner");
    let defs = engine.goto_def(&fx.app_sub, line, col).unwrap();
    assert_eq!(defs.len(), 1);
    assert_eq!(defs[0].name, "Inner");
    assert_eq!(defs[0].module_path, "crate::sub");
}

#[test]
fn cross_crate_extern_name_and_pub_use_reexport() {
    let fx = build_two_crate_fixture();
    let engine = NavEngine::open(&fx.world_path).unwrap();

    // 2a. Renamed dep `use renamed_dep::DepWidget;` -> jumps to `dep_crate`'s `DepWidget`!
    let (line, col) = line_col_of_sub(
        &fx.app_consumer_src,
        "use renamed_dep::DepWidget;",
        "DepWidget",
    );
    let defs = engine.goto_def(&fx.app_consumer, line, col).unwrap();
    assert_eq!(defs.len(), 1);
    assert_eq!(defs[0].crate_name, "dep_crate");
    assert_eq!(defs[0].name, "DepWidget");
    assert_eq!(defs[0].location.file, fx.dep_lib.to_string_lossy());

    // 2b. Cross-crate associated constructor `DepWidget::make()` -> jumps to `dep_crate`'s `make`!
    let (line, col) = line_col_of_sub(&fx.app_consumer_src, "DepWidget::make()", "make");
    let defs = engine.goto_def(&fx.app_consumer, line, col).unwrap();
    assert_eq!(defs.len(), 1);
    assert_eq!(defs[0].crate_name, "dep_crate");
    assert_eq!(defs[0].name, "make");

    // 2c. Cross-crate Tier 1 propagation: `let w = DepWidget::make(); w.ping()` -> jumps to `dep_crate`'s `ping`!
    let (line, col) = line_col_of_sub(&fx.app_consumer_src, "w.ping()", "ping");
    let defs = engine.goto_def(&fx.app_consumer, line, col).unwrap();
    assert_eq!(defs.len(), 1);
    assert_eq!(defs[0].crate_name, "dep_crate");
    assert_eq!(defs[0].name, "ping");

    // 2d. Cross-crate `pub use self::detail::ReexportedType;` from private `mod detail`!
    let (line, col) = line_col_of_sub(
        &fx.app_consumer_src,
        "let _r: ReexportedType",
        "ReexportedType",
    );
    let defs = engine.goto_def(&fx.app_consumer, line, col).unwrap();
    assert_eq!(defs.len(), 1);
    assert_eq!(defs[0].crate_name, "dep_crate");
    assert_eq!(defs[0].name, "ReexportedType");
    assert_eq!(defs[0].module_path, "crate::detail");
    assert_eq!(defs[0].location.file, fx.dep_detail.to_string_lossy());

    // 2e. Private item in `dep_crate::detail::PrivateDetail` must NOT resolve from `app`!
    let priv_res =
        engine
            .resolver()
            .resolve_path(0, MOD_ROOT, &["dep_crate", "detail", "PrivateDetail"], 0);
    assert!(
        priv_res.is_empty(),
        "private external module/item must not be accessible across crates"
    );
}

#[test]
fn self_and_tier1_local_type_propagation() {
    let fx = build_two_crate_fixture();
    let engine = NavEngine::open(&fx.world_path).unwrap();

    // 3a. `Self::new()` inside `impl MyStruct` -> resolves to `MyStruct::new`
    let (line, col) = line_col_of_sub(&fx.app_lib_src, "Self::new()", "new");
    let defs = engine.goto_def(&fx.app_lib, line, col).unwrap();
    assert_eq!(defs.len(), 1);
    assert_eq!(defs[0].name, "new");
    assert_eq!(defs[0].kind, "fn");

    // 3b. `self.helper()` inside `impl Greeter for MyStruct` -> resolves to `MyStruct::helper`
    let (line, col) = line_col_of_sub(&fx.app_lib_src, "self.helper()", "helper");
    let defs = engine.goto_def(&fx.app_lib, line, col).unwrap();
    assert_eq!(defs.len(), 1);
    assert_eq!(defs[0].name, "helper");

    // 3c. `let x: MyStruct = ...; x.value` -> resolves to field `MyStruct::value`
    let (line, col) = line_col_of_sub(&fx.app_lib_src, "let _v = x.value;", "value");
    let defs = engine.goto_def(&fx.app_lib, line, col).unwrap();
    assert_eq!(defs.len(), 1);
    assert_eq!(defs[0].name, "value");
    assert_eq!(defs[0].kind, "field");

    // 3d. `let y = MyStruct::new(); y.helper()` -> infers `y: MyStruct`, resolves to `MyStruct::helper`
    let (line, col) = line_col_of_sub(&fx.app_lib_src, "let _h = y.helper();", "helper");
    let defs = engine.goto_def(&fx.app_lib, line, col).unwrap();
    assert_eq!(defs.len(), 1);
    assert_eq!(defs[0].name, "helper");

    // 3e. `let z = arg.get_inner()?; z.count` -> parameter type -> method return `Option<&Alias>` -> `?` peel -> `Alias` -> `sub::Inner` -> field `count`!
    let (line, col) = line_col_of_sub(&fx.app_lib_src, "Some(z.count)", "count");
    let defs = engine.goto_def(&fx.app_lib, line, col).unwrap();
    assert_eq!(defs.len(), 1);
    assert_eq!(defs[0].name, "count");
    assert_eq!(defs[0].kind, "field");
    assert_eq!(defs[0].location.file, fx.app_sub.to_string_lossy());
}

#[test]
fn hover_with_zero_copy_pread_doc_comments() {
    let fx = build_two_crate_fixture();
    let engine = NavEngine::open(&fx.world_path).unwrap();

    // 4a. Hover over `Alias` usage -> resolves to `sub::Inner`, reads doc via `pread`!
    let (line, col) = line_col_of_sub(&fx.app_consumer_src, "let _a: Alias", "Alias");
    let info = engine
        .hover(&fx.app_consumer, line, col)
        .unwrap()
        .expect("hover info");
    assert_eq!(info.def.name, "Inner");
    assert_eq!(
        info.doc.as_deref(),
        Some("Doc comment on Inner\nSecond doc line")
    );
    assert_eq!(info.container, None);

    // 4b. Hover over `y.helper()` -> reads doc AND container `"impl MyStruct"`!
    let (line, col) = line_col_of_sub(&fx.app_lib_src, "let _h = y.helper();", "helper");
    let info = engine
        .hover(&fx.app_lib, line, col)
        .unwrap()
        .expect("hover helper");
    assert_eq!(info.def.name, "helper");
    assert_eq!(info.doc.as_deref(), Some("Compute double the value."));
    assert_eq!(info.container.as_deref(), Some("impl MyStruct"));

    // 4c. Hover directly on definition name (`pub struct DepWidget` in external crate)
    let (line, col) = line_col_of_sub(
        &fx.app_consumer_src,
        "use renamed_dep::DepWidget;",
        "DepWidget",
    );
    let info = engine
        .hover(&fx.app_consumer, line, col)
        .unwrap()
        .expect("hover DepWidget");
    assert_eq!(info.def.crate_name, "dep_crate");
    assert_eq!(
        info.doc.as_deref(),
        Some("A widget from an external dependency crate.")
    );
}

#[test]
fn find_impls_for_trait_and_for_type() {
    let fx = build_two_crate_fixture();
    let engine = NavEngine::open(&fx.world_path).unwrap();

    // 5a. `ImplFilter::ForTrait` for `"Greeter"`: must find BOTH `MyStruct` and `DepWidget`,
    //     and MUST exclude cfg-inactive `HiddenCfgStruct`!
    let trait_impls = engine.find_impls("Greeter", ImplFilter::ForTrait, 20);
    assert_eq!(trait_impls.len(), 2, "got: {trait_impls:?}");
    assert!(trait_impls.iter().all(|i| !i.is_inherent));
    let self_tys: Vec<&str> = trait_impls.iter().map(|i| i.self_type.as_str()).collect();
    assert!(self_tys.contains(&"MyStruct"));
    assert!(self_tys.contains(&"DepWidget"));
    assert!(!self_tys.contains(&"HiddenCfgStruct"));

    // 5b. `ImplFilter::ForType` for `"MyStruct"`: must find inherent `impl MyStruct` AND `impl Greeter for MyStruct`!
    let type_impls = engine.find_impls("MyStruct", ImplFilter::ForType, 20);
    assert_eq!(type_impls.len(), 2, "got: {type_impls:?}");
    assert!(
        type_impls
            .iter()
            .any(|i| i.is_inherent && i.trait_name.is_none())
    );
    assert!(
        type_impls
            .iter()
            .any(|i| !i.is_inherent && i.trait_name.as_deref() == Some("Greeter"))
    );

    // 5c. `ImplFilter::All` deduplicates cleanly
    let all_impls = engine.find_impls("MyStruct", ImplFilter::All, 20);
    assert_eq!(all_impls.len(), 2);
}

#[test]
fn search_symbols_and_outlines() {
    let fx = build_two_crate_fixture();
    let engine = NavEngine::open(&fx.world_path).unwrap();

    // 6a. FST prefix search `workspace_only = true` vs `false`
    let ws_only = engine.search_symbols("Dep", true, 10);
    assert!(
        ws_only.is_empty(),
        "DepWidget is in external crate, not workspace"
    );

    let all = engine.search_symbols("Dep", false, 10);
    assert_eq!(all.len(), 1);
    assert_eq!(all[0].name, "DepWidget");
    assert_eq!(all[0].crate_name, "dep_crate");
    assert!(!all[0].is_workspace);

    let ws_my = engine.search_symbols("My", true, 10);
    assert_eq!(ws_my.len(), 1);
    assert_eq!(ws_my[0].name, "MyStruct");
    assert!(ws_my[0].is_workspace);

    // 6b. `outline_file` with `pub_only = false` includes private `secret` method
    let full_outline = engine.outline_file(&fx.app_lib, false).unwrap();
    let impl_node = full_outline
        .iter()
        .find(|n| n.kind == "impl" && n.signature == "impl MyStruct")
        .expect("inherent impl node");
    assert!(impl_node.children.iter().any(|c| c.name == "secret"));
    assert!(impl_node.children.iter().any(|c| c.name == "helper"));
    assert!(full_outline.iter().any(|n| n.name == "ActiveCfgStruct"));
    assert!(!full_outline.iter().any(|n| n.name == "HiddenCfgStruct"));

    // 6c. `outline_file` with `pub_only = true` excludes private `secret`, keeps `pub` items & trait impl
    let pub_outline = engine.outline_file(&fx.app_lib, true).unwrap();
    let pub_impl_node = pub_outline
        .iter()
        .find(|n| n.kind == "impl" && n.signature == "impl MyStruct")
        .expect("inherent impl with pub children kept");
    assert!(!pub_impl_node.children.iter().any(|c| c.name == "secret"));
    assert!(pub_impl_node.children.iter().any(|c| c.name == "helper"));

    // 6d. `outline_crate("app", false)` expands out-of-line `mod sub;` into `Inner` and `glob_exported`!
    let crate_outline = engine.outline_crate("app", false).unwrap();
    let sub_node = crate_outline
        .iter()
        .find(|n| n.name == "sub" && n.kind == "mod")
        .expect("mod sub");
    assert!(sub_node.children.iter().any(|c| c.name == "Inner"));
    assert!(sub_node.children.iter().any(|c| c.name == "glob_exported"));
}

#[test]
fn cfg_inactive_filtering() {
    let fx = build_two_crate_fixture();
    let engine = NavEngine::open(&fx.world_path).unwrap();

    // 7a. Direct resolver check: `HiddenCfgStruct` (cfg_id = 1, inactive) is invisible;
    //     `ActiveCfgStruct` (cfg_id = 2, active) resolves cleanly!
    let hidden = engine
        .resolver()
        .resolve_path(0, MOD_ROOT, &["HiddenCfgStruct"], 0);
    assert!(
        hidden.is_empty(),
        "inactive cfg item must be invisible: {hidden:?}"
    );

    let active = engine
        .resolver()
        .resolve_path(0, MOD_ROOT, &["ActiveCfgStruct"], 0);
    assert_eq!(active.len(), 1);

    // 7b. `goto_def` on `crate::HiddenCfgStruct` in `consumer.rs` returns empty (even FST fallback filters cfg!)
    let (line, col) = line_col_of_sub(
        &fx.app_consumer_src,
        "crate::HiddenCfgStruct",
        "HiddenCfgStruct",
    );
    let defs = engine.goto_def(&fx.app_consumer, line, col).unwrap();
    assert!(
        defs.is_empty(),
        "inactive cfg item must not leak via goto_def or FST fallback"
    );

    // 7c. `goto_def` on `crate::ActiveCfgStruct` resolves!
    let (line, col) = line_col_of_sub(
        &fx.app_consumer_src,
        "crate::ActiveCfgStruct",
        "ActiveCfgStruct",
    );
    let defs = engine.goto_def(&fx.app_consumer, line, col).unwrap();
    assert_eq!(defs.len(), 1);
    assert_eq!(defs[0].name, "ActiveCfgStruct");

    // 7d. `search_symbols("HiddenCfg", ...)` must also filter out inactive cfg symbols!
    let sym_hidden = engine.search_symbols("HiddenCfg", false, 10);
    assert!(sym_hidden.is_empty());
    let sym_active = engine.search_symbols("ActiveCfg", false, 10);
    assert_eq!(sym_active.len(), 1);
}

#[test]
fn find_refs_stage1_stage2_and_stats_serde() {
    let fx = build_two_crate_fixture();
    let engine = NavEngine::open(&fx.world_path).unwrap();

    // 8a. Find references to `MyStruct::helper` from its definition site
    let (line, col) = line_col_of(&fx.app_lib_src, "helper(&self)");
    let report = engine.find_refs(&fx.app_lib, line, col, 50).unwrap();
    assert_eq!(
        report.target.as_ref().map(|d| d.name.as_str()),
        Some("helper")
    );
    assert_eq!(report.candidates_pruned, 2);
    assert_eq!(report.fns_parsed, 2);
    assert_eq!(report.hits.len(), 2, "hits={:?}", report.hits);
    assert!(!report.truncated);
    assert!(report.hits.iter().all(|h| h.context == "method_call"));
    let enclosing: Vec<&str> = report
        .hits
        .iter()
        .map(|h| h.enclosing_fn.as_str())
        .collect();
    assert!(enclosing.contains(&"greet"));
    assert!(enclosing.contains(&"demo"));

    // 8b. Find references to `MyStruct::new` (Dim 2 bigram pruning!)
    let (line, col) = line_col_of(&fx.app_lib_src, "new() -> Self");
    let new_report = engine.find_refs(&fx.app_lib, line, col, 50).unwrap();
    assert_eq!(
        new_report.target.as_ref().map(|d| d.name.as_str()),
        Some("new")
    );
    assert_eq!(new_report.candidates_pruned, 2);
    assert!(new_report.hits.len() >= 2, "hits={:?}", new_report.hits);

    // 8c. Stats + serde JSON verification
    let st = engine.stats();
    assert_eq!(st.total_crates, 2);
    assert_eq!(st.ws_crates, 1);
    assert_eq!(st.ws_files, 3);
    assert_eq!(st.ws_fns, 4);
    assert_eq!(st.global_impls, 5);
    assert!(st.loaded_shards >= 1);
    assert!(st.world_bytes > 0);
    assert!(serde_json::to_string(&st).is_ok());
    assert!(serde_json::to_string(&report).is_ok());
}

#[test]
fn relative_path_lookup_and_refs_truncation() {
    let fx = build_two_crate_fixture();
    let engine = NavEngine::open(&fx.world_path).unwrap();

    // 9a. Passing a relative path (relative to `workspace_root`) works cleanly!
    let rel_lib = Path::new("app/src/lib.rs");
    let (line, col) = line_col_of_sub(&fx.app_lib_src, "Self::new()", "new");
    let defs = engine.goto_def(rel_lib, line, col).unwrap();
    assert_eq!(defs.len(), 1);
    assert_eq!(defs[0].name, "new");

    // 9b. `find_refs` respects `limit = 1` and sets `truncated = true`
    let (line, col) = line_col_of(&fx.app_lib_src, "helper(&self)");
    let limited = engine.find_refs(rel_lib, line, col, 1).unwrap();
    assert_eq!(limited.hits.len(), 1);
    assert!(limited.truncated);

    // 9c. `find_refs` on a struct field (`MyStruct::value`) returns only field contexts!
    let (line, col) = line_col_of_sub(&fx.app_lib_src, "pub value: i32", "value");
    let field_refs = engine.find_refs(rel_lib, line, col, 20).unwrap();
    assert_eq!(
        field_refs.target.as_ref().map(|d| d.kind.as_str()),
        Some("field")
    );
    assert!(
        field_refs.hits.len() >= 2,
        "field hits: {:?}",
        field_refs.hits
    );
    assert!(field_refs.hits.iter().all(|h| h.context == "field"));
}

fn byte_of_sub_in(src: &str, needle: &str, sub: &str) -> u32 {
    let base = src
        .find(needle)
        .unwrap_or_else(|| panic!("missing `{needle}` in source"));
    let rel = needle
        .find(sub)
        .unwrap_or_else(|| panic!("missing `{sub}` inside `{needle}`"));
    (base + rel) as u32
}

fn index_temp_crate(tag: &str, files: &[(&str, &str)]) -> (TempDir, PathBuf, PathBuf) {
    let tmp = TempDir::new(tag);
    let ws = tmp.path.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        format!("[package]\nname = \"{tag}\"\nversion = \"0.1.0\"\nedition = \"2024\"\n"),
    )
    .unwrap();
    for &(rel, content) in files {
        let p = ws.join(rel);
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(&p, content).unwrap();
    }
    let world_path = tmp.path.join("rsym").join("world.ridx");
    fs::create_dir_all(world_path.parent().unwrap()).unwrap();
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: tmp.path.join("global_shards"),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();
    (tmp, ws, world_path)
}

#[test]
fn method_path_qualifier_and_ufcs_indexed_and_overlay() {
    let lib_src = r#"pub mod free_mod {
    pub fn spawn(n: u32) -> u32 {
        n + 100
    }
}

pub fn spawn(n: u32) -> u32 {
    n + 200
}

pub trait MyTrait {
    fn spawn(&self, n: u32) -> u32;
}

pub struct Runtime;
pub struct Other;

impl Runtime {
    pub fn spawn(&self, n: u32) -> u32 {
        n
    }

    pub fn call_self(&self) -> u32 {
        Self::spawn(self, 6)
    }
}

impl Other {
    pub fn spawn(&self, n: u32) -> u32 {
        n + 1
    }
}

impl MyTrait for Runtime {
    fn spawn(&self, n: u32) -> u32 {
        n + 2
    }
}

impl MyTrait for Other {
    fn spawn(&self, n: u32) -> u32 {
        n + 3
    }
}

pub const BAD_FN_PTR: fn(u32) -> u32 = free_mod::spawn;
pub const GOOD_FN_PTR: fn(&Runtime, u32) -> u32 = Runtime::spawn;

pub fn valid_callers(rt: &Runtime) -> u32 {
    let a = rt.spawn(1);
    let b = Runtime::spawn(rt, 2);
    let c = <Runtime>::spawn(rt, 3);
    a + b + c
}

pub fn invalid_callers(o: &Other, rt: &Runtime) -> u32 {
    let d = free_mod::spawn(4);
    let e = spawn(5);
    let f = Other::spawn(o, 7);
    let g = <Runtime as MyTrait>::spawn(rt, 8);
    d + e + f + g
}

pub fn trait_callers(rt: &Runtime, o: &Other) -> u32 {
    let t1 = MyTrait::spawn(rt, 9);
    let t2 = <Runtime as MyTrait>::spawn(rt, 10);
    let t3 = <Other as MyTrait>::spawn(o, 11);
    t1 + t2 + t3
}
"#;

    let (_tmp, ws, world_path) = index_temp_crate("w5_1_demo", &[("src/lib.rs", lib_src)]);
    let engine = NavEngine::open(&world_path).unwrap();
    let lib_path = ws.join("src/lib.rs");

    // 1. Indexed `find_refs` on inherent `Runtime::spawn(&self, n: u32)`
    let rt_spawn_off = byte_of_sub_in(
        lib_src,
        "pub fn spawn(&self, n: u32) -> u32 {\n        n",
        "spawn",
    );
    let refs = engine
        .find_refs_at_offset(&lib_path, rt_spawn_off, None, 50)
        .unwrap();
    assert!(
        refs.incomplete.is_empty(),
        "incomplete={:?}",
        refs.incomplete
    );
    let snippets: Vec<&str> = refs.hits.iter().map(|h| h.snippet.as_str()).collect();
    assert!(
        snippets.iter().any(|s| s.contains("rt.spawn(1)")),
        "must match method call rt.spawn(1): {snippets:?}"
    );
    assert!(
        snippets.iter().any(|s| s.contains("Runtime::spawn(rt, 2)")),
        "must match qualified Runtime::spawn(rt, 2): {snippets:?}"
    );
    assert!(
        snippets
            .iter()
            .any(|s| s.contains("<Runtime>::spawn(rt, 3)")),
        "must match UFCS <Runtime>::spawn(rt, 3): {snippets:?}"
    );
    assert!(
        snippets.iter().any(|s| s.contains("Self::spawn(self, 6)")),
        "must match Self::spawn inside impl Runtime: {snippets:?}"
    );
    assert!(
        snippets.iter().any(|s| s.contains("GOOD_FN_PTR")),
        "must match item-level Runtime::spawn: {snippets:?}"
    );
    assert!(
        !snippets.iter().any(|s| s.contains("free_mod::spawn")),
        "must REJECT free_mod::spawn: {snippets:?}"
    );
    assert!(
        !snippets.iter().any(|s| s.contains("let e = spawn(5);")),
        "must REJECT bare spawn(5): {snippets:?}"
    );
    assert!(
        !snippets.iter().any(|s| s.contains("Other::spawn(o, 7)")),
        "must REJECT Other::spawn(o, 7): {snippets:?}"
    );
    assert!(
        !snippets
            .iter()
            .any(|s| s.contains("<Runtime as MyTrait>::spawn")),
        "must REJECT trait UFCS <Runtime as MyTrait>::spawn for inherent method: {snippets:?}"
    );
    assert!(
        !snippets.iter().any(|s| s.contains("BAD_FN_PTR")),
        "must REJECT item-level free_mod::spawn: {snippets:?}"
    );

    // 2. Indexed `incoming_calls` on `Runtime::spawn` rejects `invalid_callers`!
    let calls = engine.incoming_calls(&lib_path, rt_spawn_off, 50).unwrap();
    let caller_names: Vec<&str> = calls.iter().map(|c| c.caller.name.as_str()).collect();
    assert!(
        caller_names.contains(&"valid_callers"),
        "callers={caller_names:?}"
    );
    assert!(
        caller_names.contains(&"call_self"),
        "callers={caller_names:?}"
    );
    assert!(
        !caller_names.contains(&"invalid_callers"),
        "invalid_callers must NOT appear in incoming_calls: {caller_names:?}"
    );

    // 3. `DirtyOverlay` path (`scan_source_refs_verified`) enforces identical rules!
    let dirty_src = format!(
        "{lib_src}\npub fn overlay_check(rt: &Runtime) -> u32 {{\n    let x = rt.spawn(10);\n    let y = Runtime::spawn(rt, 11);\n    let z = <Runtime>::spawn(rt, 12);\n    let bad1 = free_mod::spawn(13);\n    let bad2 = spawn(14);\n    x + y + z + bad1 + bad2\n}}\n"
    );
    let mut overlay = DirtyOverlay::new();
    let of = engine
        .parse_overlay_file(&lib_path, Arc::from(dirty_src.as_str()))
        .expect("overlay file");
    overlay.insert(of);
    let ov_refs = engine
        .find_refs_with_overlay(
            &lib_path,
            rt_spawn_off,
            Some(&dirty_src),
            Some(&overlay),
            50,
        )
        .unwrap();
    let ov_snips: Vec<&str> = ov_refs.hits.iter().map(|h| h.snippet.as_str()).collect();
    assert!(
        ov_snips.iter().any(|s| s.contains("rt.spawn(10)")),
        "{ov_snips:?}"
    );
    assert!(
        ov_snips
            .iter()
            .any(|s| s.contains("Runtime::spawn(rt, 11)")),
        "{ov_snips:?}"
    );
    assert!(
        ov_snips
            .iter()
            .any(|s| s.contains("<Runtime>::spawn(rt, 12)")),
        "{ov_snips:?}"
    );
    assert!(
        !ov_snips.iter().any(|s| s.contains("free_mod::spawn(13)")),
        "overlay must REJECT free_mod::spawn: {ov_snips:?}"
    );
    assert!(
        !ov_snips.iter().any(|s| s.contains("let bad2 = spawn(14);")),
        "overlay must REJECT bare spawn: {ov_snips:?}"
    );

    // 4. Trait method `MyTrait::spawn` (trait decl & concrete `impl MyTrait for Runtime`)
    let trait_decl_off = byte_of_sub_in(lib_src, "fn spawn(&self, n: u32) -> u32;", "spawn");
    let tr_refs = engine
        .find_refs_at_offset(&lib_path, trait_decl_off, None, 50)
        .unwrap();
    let tr_snips: Vec<&str> = tr_refs.hits.iter().map(|h| h.snippet.as_str()).collect();
    assert!(
        tr_snips.iter().any(|s| s.contains("MyTrait::spawn(rt, 9)")),
        "{tr_snips:?}"
    );
    assert!(
        tr_snips
            .iter()
            .any(|s| s.contains("<Runtime as MyTrait>::spawn(rt, 10)")),
        "{tr_snips:?}"
    );
    assert!(
        !tr_snips.iter().any(|s| s.contains("free_mod::spawn")),
        "trait refs must REJECT free_mod::spawn: {tr_snips:?}"
    );
    assert!(
        !tr_snips.iter().any(|s| s.contains("let e = spawn(5);")),
        "trait refs must REJECT bare spawn(5): {tr_snips:?}"
    );

    let rt_impl_trait_off = byte_of_sub_in(
        lib_src,
        "impl MyTrait for Runtime {\n    fn spawn(&self, n: u32) -> u32 {",
        "spawn",
    );
    let impl_tr_refs = engine
        .find_refs_at_offset(&lib_path, rt_impl_trait_off, None, 50)
        .unwrap();
    let impl_tr_snips: Vec<&str> = impl_tr_refs
        .hits
        .iter()
        .map(|h| h.snippet.as_str())
        .collect();
    assert!(
        impl_tr_snips
            .iter()
            .any(|s| s.contains("<Runtime as MyTrait>::spawn(rt, 10)")),
        "{impl_tr_snips:?}"
    );
    assert!(
        !impl_tr_snips
            .iter()
            .any(|s| s.contains("<Other as MyTrait>::spawn(o, 11)")),
        "concrete impl MyTrait for Runtime must REJECT <Other as MyTrait>::spawn: {impl_tr_snips:?}"
    );
    assert!(
        !impl_tr_snips.iter().any(|s| s.contains("free_mod::spawn")),
        "{impl_tr_snips:?}"
    );
}

#[test]
fn shorthand_struct_pattern_and_other_struct_rejection() {
    let lib_src = r#"pub struct Packet {
    pub header: u32,
    pub len: usize,
    pub other: u32,
}

pub struct OtherStruct {
    pub header: u32,
    pub len: usize,
}

use crate::Packet as PktAlias;

pub fn destructure_param(Packet { ref header, mut len, .. }: Packet) -> u32 {
    len += 1;
    *header + len as u32
}

pub fn use_packets(p: Packet, p2: Packet, p3: Packet, p4: Packet, o: OtherStruct, o2: OtherStruct) -> u32 {
    let Packet { header, len: _ } = p;
    let Packet { ref header, mut len, .. } = p2;
    let PktAlias { ref mut header, .. } = p3;
    let Packet { other: header, .. } = p4;
    let OtherStruct { header: h2, len: l2 } = o;
    let OtherStruct { header: _oh, .. } = o2;
    let _built_other = OtherStruct { header: 99, len: 1 };
    let _built_pkt = Packet { header: 1, len: 2, other: 3 };
    let _ = (header, len, h2, l2);
    0
}

pub fn other_shorthand(o: OtherStruct) -> u32 {
    let OtherStruct { header, .. } = o;
    header
}

pub fn ref_after_colon(p: Packet) -> u32 {
    let Packet { other: ref header, .. } = p;
    *header
}
"#;

    let (_tmp, ws, world_path) = index_temp_crate("o2_demo", &[("src/lib.rs", lib_src)]);
    let engine = NavEngine::open(&world_path).unwrap();
    let lib_path = ws.join("src/lib.rs");

    // 1. `Packet::header` refs
    let header_off = byte_of_sub_in(
        lib_src,
        "pub header: u32,\n    pub len: usize,\n    pub other",
        "header",
    );
    let refs = engine
        .find_refs_at_offset(&lib_path, header_off, None, 50)
        .unwrap();
    assert!(
        refs.incomplete.is_empty(),
        "incomplete={:?}",
        refs.incomplete
    );
    let snips: Vec<&str> = refs.hits.iter().map(|h| h.snippet.as_str()).collect();
    assert!(
        snips
            .iter()
            .any(|s| s.contains("let Packet { header, len: _ } = p;")),
        "must match shorthand `let Packet {{ header, len: _ }}`: {snips:?}"
    );
    assert!(
        snips
            .iter()
            .any(|s| s.contains("let Packet { ref header, mut len, .. } = p2;")),
        "must match `let Packet {{ ref header, mut len }}`: {snips:?}"
    );
    assert!(
        snips
            .iter()
            .any(|s| s.contains("let PktAlias { ref mut header, .. } = p3;")),
        "must match aliased `PktAlias {{ ref mut header }}`: {snips:?}"
    );
    assert!(
        snips
            .iter()
            .any(|s| s.contains("pub fn destructure_param(Packet { ref header")),
        "must match param destructuring `Packet {{ ref header }}`: {snips:?}"
    );
    assert!(
        snips
            .iter()
            .any(|s| s.contains("let _built_pkt = Packet { header: 1")),
        "must match struct literal `Packet {{ header: 1 }}`: {snips:?}"
    );
    assert!(
        !snips
            .iter()
            .any(|s| s.contains("let Packet { other: header, .. } = p4;")),
        "must REJECT binding after colon `Packet {{ other: header }}`: {snips:?}"
    );
    assert!(
        !snips
            .iter()
            .any(|s| s.contains("let Packet { other: ref header, .. } = p;")),
        "must REJECT `ref` binding after colon `Packet {{ other: ref header }}`: {snips:?}"
    );
    assert!(
        !snips
            .iter()
            .any(|s| s.contains("let OtherStruct { header: h2")),
        "must REJECT `OtherStruct {{ header: h2 }}`: {snips:?}"
    );
    assert!(
        !snips
            .iter()
            .any(|s| s.contains("let OtherStruct { header: _oh")),
        "must REJECT `OtherStruct {{ header: _oh }}`: {snips:?}"
    );
    assert!(
        !snips
            .iter()
            .any(|s| s.contains("let OtherStruct { header, .. } = o;")),
        "must REJECT shorthand `OtherStruct {{ header }}`: {snips:?}"
    );
    assert!(
        !snips
            .iter()
            .any(|s| s.contains("let _built_other = OtherStruct { header: 99")),
        "must REJECT `OtherStruct {{ header: 99 }}`: {snips:?}"
    );

    // 2. `Packet::len` refs (must catch `mut len` and reject `OtherStruct { len: l2 }`)
    let len_off = byte_of_sub_in(lib_src, "pub len: usize,\n    pub other", "len");
    let len_refs = engine
        .find_refs_at_offset(&lib_path, len_off, None, 50)
        .unwrap();
    let len_snips: Vec<&str> = len_refs.hits.iter().map(|h| h.snippet.as_str()).collect();
    assert!(
        len_snips
            .iter()
            .any(|s| s.contains("let Packet { ref header, mut len, .. } = p2;")),
        "must match `mut len`: {len_snips:?}"
    );
    assert!(
        len_snips
            .iter()
            .any(|s| s.contains("let Packet { header, len: _ } = p;")),
        "must match `len: _`: {len_snips:?}"
    );
    assert!(
        !len_snips
            .iter()
            .any(|s| s.contains("let OtherStruct { header: h2, len: l2 }")),
        "must REJECT `OtherStruct {{ len: l2 }}`: {len_snips:?}"
    );
}

#[test]
fn use_alias_pub_use_chains_fn_alias_and_shadowing() {
    let lib_src = r#"pub mod orig;
pub mod chain1;
pub mod chain2;
pub mod chain3;
pub mod consumer;
pub mod other_mod;
"#;
    let orig_src = r#"pub struct RawHandle {
    pub id: u32,
}

impl RawHandle {
    pub fn make(id: u32) -> Self {
        Self { id }
    }
}

pub fn compute(x: u32) -> u32 {
    x * 2
}

pub struct DeepTarget;
"#;
    let chain1_src = r#"pub use crate::orig::RawHandle as PubHandle;
pub use crate::orig::DeepTarget as D1;
"#;
    let chain2_src = r#"pub use crate::chain1::PubHandle as MidHandle;
pub use crate::chain1::D1 as D2;
"#;
    let chain3_src = r#"pub use crate::chain2::MidHandle as LeafHandle;
pub use crate::chain2::D2 as D3;

pub mod too_deep {
    pub use super::D3 as D4;

    pub fn use_d4(_x: D4) {}
}
"#;
    let consumer_src = r#"use crate::orig::RawHandle as Handle;
use crate::orig::compute as run_c;
use crate::chain1::PubHandle;
use crate::chain3::LeafHandle;

pub struct Holder {
    pub h: Handle,
    pub lh: LeafHandle,
}

pub fn use_aliases(h: Handle, p: PubHandle) -> u32 {
    let constructed = Handle::make(h.id + p.id);
    let Handle { id } = constructed;
    let direct_pub: crate::chain1::PubHandle = Handle { id };
    let val = run_c(direct_pub.id);
    val
}

pub fn use_then_shadow() -> u32 {
    let run_c = run_c(7);
    run_c + 1
}

pub fn shadowed_param(run_c: u32) -> u32 {
    run_c + 10
}

pub fn shadowed_let() -> u32 {
    let run_c = 55;
    run_c + 20
}

pub fn generic_shadow<Handle>(x: Handle) -> Handle {
    x
}
"#;
    let other_mod_src = r#"pub struct Handle;

pub fn unrelated(_h: Handle) -> Handle {
    Handle
}
"#;

    let (_tmp, ws, world_path) = index_temp_crate(
        "o1_demo",
        &[
            ("src/lib.rs", lib_src),
            ("src/orig.rs", orig_src),
            ("src/chain1.rs", chain1_src),
            ("src/chain2.rs", chain2_src),
            ("src/chain3.rs", chain3_src),
            ("src/consumer.rs", consumer_src),
            ("src/other_mod.rs", other_mod_src),
        ],
    );
    let engine = NavEngine::open(&world_path).unwrap();
    let orig_path = ws.join("src/orig.rs");
    let consumer_path = ws.join("src/consumer.rs");

    // 1. `RawHandle` refs: private `Handle` + 3-hop `pub use` chain (`PubHandle -> MidHandle -> LeafHandle`)
    let raw_off = byte_of_sub_in(orig_src, "pub struct RawHandle", "RawHandle");
    let raw_refs = engine
        .find_refs_at_offset(&orig_path, raw_off, None, 100)
        .unwrap();
    assert!(
        raw_refs.incomplete.is_empty(),
        "3-hop alias chain must NOT set alias_coverage: {:?}",
        raw_refs.incomplete
    );
    let raw_snips: Vec<&str> = raw_refs.hits.iter().map(|h| h.snippet.as_str()).collect();
    assert!(
        raw_snips.iter().any(|s| s.contains("pub h: Handle,")),
        "must recall struct field via `Handle`: {raw_snips:?}"
    );
    assert!(
        raw_snips.iter().any(|s| s.contains("pub lh: LeafHandle,")),
        "must recall 3-hop `LeafHandle`: {raw_snips:?}"
    );
    assert!(
        raw_snips
            .iter()
            .any(|s| s.contains("let constructed = Handle::make(")),
        "must recall `Handle::make`: {raw_snips:?}"
    );
    assert!(
        raw_snips
            .iter()
            .any(|s| s.contains("let Handle { id } = constructed;")),
        "must recall `Handle` in record pattern: {raw_snips:?}"
    );
    assert!(
        raw_snips
            .iter()
            .any(|s| s.contains("crate::chain1::PubHandle = Handle { id };")),
        "must recall qualified `PubHandle` and `Handle {{ id }}`: {raw_snips:?}"
    );
    assert!(
        !raw_snips
            .iter()
            .any(|s| s.contains("pub fn generic_shadow<Handle>")),
        "must NOT false-positive on generic type param `<Handle>`: {raw_snips:?}"
    );
    assert!(
        !raw_refs
            .hits
            .iter()
            .any(|h| h.file.ends_with("other_mod.rs")),
        "must NOT false-positive on unrelated `other_mod::Handle`: {:?}",
        raw_refs.hits
    );

    // 2. 4-hop `pub use` chain (`D1 -> D2 -> D3 -> D4`) honestly emits `"alias_coverage"` in `incomplete`!
    let deep_off = byte_of_sub_in(orig_src, "pub struct DeepTarget;", "DeepTarget");
    let deep_refs = engine
        .find_refs_at_offset(&orig_path, deep_off, None, 100)
        .unwrap();
    assert!(
        deep_refs.incomplete.iter().any(|s| s == "alias_coverage"),
        "depth > 3 alias chain must report `alias_coverage`: {:?}",
        deep_refs.incomplete
    );

    // 3. Function alias `use crate::orig::compute as run_c;` + local shadowing non-FP + `incoming_calls`!
    let compute_off = byte_of_sub_in(orig_src, "pub fn compute(x: u32)", "compute");
    let fn_refs = engine
        .find_refs_at_offset(&orig_path, compute_off, None, 100)
        .unwrap();
    assert!(
        fn_refs.incomplete.is_empty(),
        "incomplete={:?}",
        fn_refs.incomplete
    );
    let fn_snips: Vec<&str> = fn_refs.hits.iter().map(|h| h.snippet.as_str()).collect();
    assert!(
        fn_snips
            .iter()
            .any(|s| s.contains("let val = run_c(direct_pub.id);")),
        "must recall aliased call `run_c(...)`: {fn_snips:?}"
    );
    assert!(
        fn_snips.iter().any(|s| s.contains("let run_c = run_c(7);")),
        "must recall RHS `run_c(7)` before shadowing: {fn_snips:?}"
    );
    assert!(
        !fn_snips.iter().any(|s| s.contains("run_c + 1")),
        "must REJECT shadowed local after `let run_c`: {fn_snips:?}"
    );
    assert!(
        !fn_snips.iter().any(|s| s.contains("run_c + 10")),
        "must REJECT shadowed param `run_c`: {fn_snips:?}"
    );
    assert!(
        !fn_snips.iter().any(|s| s.contains("run_c + 20")),
        "must REJECT shadowed let `run_c`: {fn_snips:?}"
    );

    let incoming = engine.incoming_calls(&orig_path, compute_off, 50).unwrap();
    let callers: Vec<&str> = incoming.iter().map(|c| c.caller.name.as_str()).collect();
    assert!(
        callers.contains(&"use_aliases") && callers.contains(&"use_then_shadow"),
        "incoming_calls must find aliased callers: {callers:?}"
    );
    assert!(
        !callers.contains(&"shadowed_param") && !callers.contains(&"shadowed_let"),
        "incoming_calls must reject shadowed non-callers: {callers:?}"
    );

    // 4. `DirtyOverlay` live alias added in unsaved buffer!
    let dirty_consumer = format!(
        "use crate::orig::RawHandle as LiveAlias;\n{consumer_src}\npub fn live_fn(x: LiveAlias) -> u32 {{ x.id }}\n"
    );
    let mut overlay = DirtyOverlay::new();
    let of = engine
        .parse_overlay_file(&consumer_path, Arc::from(dirty_consumer.as_str()))
        .expect("overlay consumer");
    overlay.insert(of);
    let ov_refs = engine
        .find_refs_with_overlay(&orig_path, raw_off, None, Some(&overlay), 100)
        .unwrap();
    assert!(
        ov_refs
            .hits
            .iter()
            .any(|h| h.snippet.contains("pub fn live_fn(x: LiveAlias)")),
        "DirtyOverlay live alias must be recalled: {:?}",
        ov_refs.hits
    );
}

#[test]
fn resumable_stage2_preemption_equivalence() {
    use std::sync::atomic::AtomicBool;
    let fx = build_two_crate_fixture();
    let engine = NavEngine::open(&fx.world_path).unwrap();
    let helper_off = fx
        .app_lib_src
        .find("pub fn helper(&self)")
        .expect("helper def") as u32
        + 7;

    // 1. Un-preempted baseline vs forced-yield-every-candidate ResumableRefsJob
    let baseline_refs = engine
        .find_refs_at_offset(&fx.app_lib, helper_off, None, 100)
        .unwrap();
    let mut cache = rsym_resolve::EphemeralLineCache::new();
    let mut rjob = engine
        .start_refs_job(&fx.app_lib, helper_off, None, None, 100, true, &mut cache)
        .unwrap();
    let always_preempt = AtomicBool::new(true);
    let mut yields = 0usize;
    while !rjob.step(&engine, None, &mut cache, None, Some(&always_preempt)) {
        yields += 1;
        assert!(
            yields < 100,
            "resumable refs job must make forward progress"
        );
    }
    assert!(
        yields >= 1,
        "expected >= 1 cooperative yield across multi-candidate refs"
    );
    let resumed_refs = rjob.finish();
    assert_eq!(baseline_refs.hits, resumed_refs.hits);
    assert_eq!(baseline_refs.truncated, resumed_refs.truncated);

    // 2. Un-preempted baseline vs forced-yield-every-candidate ResumableIncomingCallsJob
    let baseline_in = engine.incoming_calls(&fx.app_lib, helper_off, 100).unwrap();
    let mut icache = rsym_resolve::EphemeralLineCache::new();
    let mut ijob = engine
        .start_incoming_calls_job(&fx.app_lib, helper_off, None, None, 100, &mut icache)
        .unwrap();
    let mut in_yields = 0usize;
    while !ijob.step(&engine, None, &mut icache, None, Some(&always_preempt)) {
        in_yields += 1;
        assert!(
            in_yields < 100,
            "resumable incomingCalls job must make forward progress"
        );
    }
    assert!(
        in_yields >= 1,
        "expected >= 1 cooperative yield across multi-candidate incomingCalls"
    );
    let resumed_in = ijob.finish().calls;
    assert_eq!(baseline_in, resumed_in);
}

#[test]
fn slice_and_defaulted_generic_std_method_resolution() {
    let dir = TempDir::new("slice_default_gen");
    let src_dir = dir.path.join("src");
    fs::create_dir_all(&src_dir).unwrap();
    fs::write(
        dir.path.join("Cargo.toml"),
        "[package]\nname = \"w3a_demo\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    let lib_p = src_dir.join("lib.rs");
    let src = r#"pub trait MyAlloc {}
pub trait MyClone {
    fn my_clone(&self) -> Self;
}
#[derive_const(MyClone)]
pub struct MyGlobal;
const unsafe impl MyAlloc for MyGlobal {}

pub trait MyAsRef<T: ?Sized> {
    fn as_ref(&self) -> &T;
}

pub trait MyTrait {
    fn configure(&self) -> u32;
}

pub struct MyVec<T, #[unstable(feature = "alloc")] A: MyAlloc = MyGlobal>(T, A);

impl<T, A: MyAlloc> MyVec<T, A> {
    pub fn len(&self) -> usize { 0 }
}

impl<T> [T] {
    pub fn slice_iter(&self) -> usize { 0 }
}

impl<T: ?Sized, A: MyAlloc + MyClone> MyClone for MyVec<T, A> {
    fn my_clone(&self) -> Self { loop {} }
}

impl<T: ?Sized, A: MyAlloc> MyAsRef<T> for MyVec<T, A> {
    fn as_ref(&self) -> &T { loop {} }
}

pub fn probe(v: &MyVec<u32>, xs: &[u32], d: &MyVec<dyn MyTrait>) -> usize {
    let _ = v.len();
    let _ = xs.slice_iter();
    let _ = d.my_clone();
    let _ = d.as_ref();
    0
}
"#;
    fs::write(&lib_p, src).unwrap();

    let world_p = dir.path.join(".rsym").join("world.ridx");
    let shards_dir = dir.path.join(".rsym").join("shards");
    index_workspace(&IndexOptions {
        manifest_path: dir.path.join("Cargo.toml"),
        world_path: world_p.clone(),
        shards_dir,
        include_std: false,
        threads: 1,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();

    let engine = NavEngine::open(&world_p).unwrap();

    // 1. Defaulted allocator generic param (`MyVec<u32>` -> `MyVec<u32, MyGlobal>` -> `len`)
    let off_len = src.find("v.len()").unwrap() as u32 + 2;
    let defs_len = engine.goto_def_at_offset(&lib_p, off_len, None).unwrap();
    assert_eq!(defs_len.len(), 1, "len: {defs_len:?}");
    assert_eq!(defs_len[0].name, "len");

    // 2. `[T]` slice inherent method indexed under `"[slice]"` at BOTH start and mid-identifier cursor!
    let off_slice_start = src.find("xs.slice_iter()").unwrap() as u32 + 3;
    let off_slice_mid = off_slice_start + 5;
    for off in [off_slice_start, off_slice_mid] {
        let defs = engine.goto_def_at_offset(&lib_p, off, None).unwrap();
        assert_eq!(defs.len(), 1, "slice method at offset {off}: {defs:?}");
        assert_eq!(defs[0].name, "slice_iter");
    }

    // 3. `#[derive_const(MyClone)]` + `const unsafe impl MyAlloc` on defaulted `MyGlobal`
    let off_clone = src.find("d.my_clone()").unwrap() as u32 + 2;
    let defs_clone = engine.goto_def_at_offset(&lib_p, off_clone, None).unwrap();
    assert_eq!(defs_clone.len(), 1, "my_clone: {defs_clone:?}");
    assert_eq!(defs_clone[0].name, "my_clone");

    // 4. Existential multi-param trait method on `MyVec<dyn MyTrait>` (`MyAsRef<?0>::as_ref`)
    let off_asref = src.find("d.as_ref()").unwrap() as u32 + 2;
    let defs_asref = engine.goto_def_at_offset(&lib_p, off_asref, None).unwrap();
    assert_eq!(defs_asref.len(), 1, "as_ref on dyn MyTrait: {defs_asref:?}");
    assert_eq!(defs_asref[0].name, "as_ref");
}

#[test]
fn confidence_aware_hover_refuses_fallback() {
    let dir = TempDir::new("zero_lie_hover");
    let src_dir = dir.path.join("src");
    fs::create_dir_all(&src_dir).unwrap();
    fs::write(
        dir.path.join("Cargo.toml"),
        "[package]\nname = \"w3b_demo\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    let lib_p = src_dir.join("lib.rs");
    let src = r#"pub struct DeviceTree;
impl DeviceTree {
    /// Unrelated DeviceTree iter method.
    pub fn iter(&self) -> usize { 0 }
}

pub struct RealStruct;
impl RealStruct {
    /// Verified RealStruct method.
    pub fn real_op(&self) -> u32 { 7 }
}

pub fn probe(r: &RealStruct) {
    let _ = r.real_op();
    let unknown = totally_missing_ctor();
    let _ = unknown.iter();
}
"#;
    fs::write(&lib_p, src).unwrap();

    let world_p = dir.path.join(".rsym").join("world.ridx");
    let shards_dir = dir.path.join(".rsym").join("shards");
    index_workspace(&IndexOptions {
        manifest_path: dir.path.join("Cargo.toml"),
        world_path: world_p.clone(),
        shards_dir,
        include_std: false,
        threads: 1,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();

    let engine = NavEngine::open(&world_p).unwrap();

    // Exact/Inferred method hover returns authoritative signature + doc.
    let off_real = src.find("r.real_op()").unwrap() as u32 + 2;
    let hov_real = engine.hover_at_offset(&lib_p, off_real, None).unwrap();
    assert!(
        hov_real.is_some(),
        "expected authoritative hover on r.real_op()"
    );
    assert_eq!(hov_real.unwrap().def.name, "real_op");

    // Unresolvable receiver method call MUST NOT hallucinate `DeviceTree::iter` on Hover!
    let off_bad = src.find("unknown.iter()").unwrap() as u32 + 8;
    let hov_bad = engine.hover_at_offset(&lib_p, off_bad, None).unwrap();
    assert!(
        hov_bad.is_none(),
        "Hover must refuse FST fallback hallucination on unresolvable receiver: {hov_bad:?}"
    );
}

#[test]
fn macro_export_and_macro_use_resolution_preserves_32b_def_record() {
    assert_eq!(std::mem::size_of::<DefRecord>(), 32);

    let dir = TempDir::new("macros");
    let dep_dir = dir.path.join("dep_log");
    let app_dir = dir.path.join("app");
    fs::create_dir_all(dep_dir.join("src")).unwrap();
    fs::create_dir_all(app_dir.join("src")).unwrap();

    fs::write(
        dir.path.join("Cargo.toml"),
        "[workspace]\nmembers = [\"dep_log\", \"app\"]\nresolver = \"2\"\n",
    )
    .unwrap();
    fs::write(
        dep_dir.join("Cargo.toml"),
        "[package]\nname = \"dep_log\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    fs::write(dep_dir.join("src/lib.rs"), "pub mod macros;\n").unwrap();
    fs::write(
        dep_dir.join("src/macros.rs"),
        "/// Exported logging macro.\n#[macro_export]\nmacro_rules! my_debug { ($($t:tt)*) => {}; }\n",
    )
    .unwrap();

    fs::write(
        app_dir.join("Cargo.toml"),
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2024\"\n[dependencies]\ndep_log = { path = \"../dep_log\" }\n",
    )
    .unwrap();
    let app_lib = app_dir.join("src/lib.rs");
    let app_src = r#"use dep_log::my_debug;

/// Decoy function with same name in value namespace.
pub fn my_debug() {}

#[macro_use]
mod local_macs {
    macro_rules! local_ping {
        ($x:expr) => { $x };
    }
}

pub fn run(x: u32) -> u32 {
    my_debug!("hello");
    dep_log::my_debug!("qualified");
    local_ping!(x)
}
"#;
    fs::write(&app_lib, app_src).unwrap();

    let world_p = dir.path.join(".rsym").join("world.ridx");
    let shards_dir = dir.path.join(".rsym").join("shards");
    index_workspace(&IndexOptions {
        manifest_path: dir.path.join("Cargo.toml"),
        world_path: world_p.clone(),
        shards_dir,
        include_std: false,
        threads: 1,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();

    let engine = NavEngine::open(&world_p).unwrap();

    // 1. Imported `#[macro_export]` macro resolves unambiguously in macro namespace (ignoring decoy fn!)
    let off_imp = app_src.find("my_debug!(\"hello\")").unwrap() as u32 + 1;
    let defs_imp = engine.goto_def_at_offset(&app_lib, off_imp, None).unwrap();
    assert_eq!(defs_imp.len(), 1, "imported macro_export: {defs_imp:?}");
    assert_eq!(defs_imp[0].kind, "macro_rules");
    assert!(Path::new(&defs_imp[0].location.file).ends_with("dep_log/src/macros.rs"));
    let hov_imp = engine.hover_at_offset(&app_lib, off_imp, None).unwrap();
    assert!(
        hov_imp.is_some(),
        "expected authoritative hover on imported macro"
    );
    assert!(
        hov_imp
            .unwrap()
            .doc
            .unwrap_or_default()
            .contains("Exported logging macro")
    );

    // 2. Qualified `dep_log::my_debug!(...)` resolves directly to `dep_log/src/macros.rs`
    let off_qual = app_src.find("dep_log::my_debug!").unwrap() as u32 + 10;
    let defs_qual = engine.goto_def_at_offset(&app_lib, off_qual, None).unwrap();
    assert_eq!(defs_qual.len(), 1, "qualified macro_export: {defs_qual:?}");
    assert!(Path::new(&defs_qual[0].location.file).ends_with("dep_log/src/macros.rs"));

    // 3. `#[macro_use] mod local_macs` macro resolves cleanly
    let off_local = app_src.find("local_ping!(x)").unwrap() as u32 + 1;
    let defs_local = engine
        .goto_def_at_offset(&app_lib, off_local, None)
        .unwrap();
    assert_eq!(defs_local.len(), 1, "macro_use local: {defs_local:?}");
    assert_eq!(defs_local[0].name, "local_ping");
}

#[test]
fn cross_crate_macro_use_never_leaks_private_imports_and_respects_allowlist() {
    assert_eq!(std::mem::size_of::<rsym_store::DefRecord>(), 32);

    let dir = TempDir::new("macro_vis_strict");
    for c in [
        "hidden",
        "direct",
        "other_direct",
        "reexport_src",
        "bridge",
        "demo",
        "demo_al",
    ] {
        fs::create_dir_all(dir.path.join(c).join("src")).unwrap();
    }
    fs::write(
        dir.path.join("Cargo.toml"),
        "[workspace]\nmembers = [\"hidden\", \"direct\", \"other_direct\", \"reexport_src\", \"bridge\", \"demo\", \"demo_al\"]\nresolver = \"2\"\n",
    )
    .unwrap();
    for c in ["hidden", "direct", "other_direct", "reexport_src"] {
        fs::write(
            dir.path.join(c).join("Cargo.toml"),
            format!("[package]\nname = \"{c}\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"),
        )
        .unwrap();
    }
    fs::write(
        dir.path.join("hidden/src/lib.rs"),
        "#[macro_export]\nmacro_rules! debug { () => { \"hidden\" }; }\n",
    )
    .unwrap();
    fs::write(
        dir.path.join("direct/src/lib.rs"),
        "#[macro_export]\nmacro_rules! debug { () => { \"direct\" }; }\n#[macro_export]\nmacro_rules! allowed_mac { () => { 1 }; }\n#[macro_export]\nmacro_rules! blocked_mac { () => { 2 }; }\n",
    )
    .unwrap();
    fs::write(
        dir.path.join("other_direct/src/lib.rs"),
        "#[macro_export]\nmacro_rules! blocked_mac { () => { 3 }; }\n",
    )
    .unwrap();
    fs::write(
        dir.path.join("reexport_src/src/lib.rs"),
        "#[macro_export]\nmacro_rules! pub_chain { () => { 4 }; }\n",
    )
    .unwrap();
    fs::write(
        dir.path.join("bridge/Cargo.toml"),
        "[package]\nname = \"bridge\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nhidden = { path = \"../hidden\" }\nreexport_src = { path = \"../reexport_src\" }\n",
    )
    .unwrap();
    let bridge_src = "use hidden::*;\npub use reexport_src::pub_chain;\npub fn b() { debug!(); }\n";
    let bridge_lib = dir.path.join("bridge/src/lib.rs");
    fs::write(&bridge_lib, bridge_src).unwrap();

    fs::write(
        dir.path.join("demo/Cargo.toml"),
        "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nbridge = { path = \"../bridge\" }\ndirect = { path = \"../direct\" }\n",
    )
    .unwrap();
    let demo_src = "#[macro_use]\nextern crate bridge;\n#[macro_use]\nextern crate direct;\npub fn d() { debug!(); bridge::pub_chain!(); }\n";
    let demo_lib = dir.path.join("demo/src/lib.rs");
    fs::write(&demo_lib, demo_src).unwrap();

    fs::write(
        dir.path.join("demo_al/Cargo.toml"),
        "[package]\nname = \"demo_al\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\ndirect = { path = \"../direct\" }\nother_direct = { path = \"../other_direct\" }\n",
    )
    .unwrap();
    let demo_al_src = "#[macro_use(allowed_mac)]\nextern crate direct;\n#[macro_use]\nextern crate other_direct;\npub fn a() { allowed_mac!(); blocked_mac!(); }\n";
    let demo_al_lib = dir.path.join("demo_al/src/lib.rs");
    fs::write(&demo_al_lib, demo_al_src).unwrap();

    let world_path = dir.path.join(".rsym/world.ridx");
    rsym_index::index_workspace(&rsym_index::IndexOptions {
        manifest_path: dir.path.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: dir.path.join("shards"),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world_path).unwrap();

    // Intra-crate inside `bridge`: `debug!()` resolves to `hidden`.
    let b_defs = engine
        .goto_def_at_offset(
            &bridge_lib,
            bridge_src.find("debug!").unwrap() as u32 + 1,
            None,
        )
        .unwrap();
    assert_eq!(b_defs.len(), 1);
    assert_eq!(b_defs[0].crate_name, "hidden");

    // Cross-crate inside `demo`: `debug!()` resolves to `direct`, NEVER leaking `bridge`'s private `use hidden::*`.
    let d_defs = engine
        .goto_def_at_offset(&demo_lib, demo_src.find("debug!").unwrap() as u32 + 1, None)
        .unwrap();
    assert_eq!(d_defs.len(), 1);
    assert_eq!(d_defs[0].crate_name, "direct");

    // Public re-export chain `bridge::pub_chain!()` still resolves to `reexport_src`.
    let p_defs = engine
        .goto_def_at_offset(
            &demo_lib,
            demo_src.find("pub_chain!").unwrap() as u32 + 1,
            None,
        )
        .unwrap();
    assert_eq!(p_defs.len(), 1);
    assert_eq!(p_defs[0].crate_name, "reexport_src");

    // `#[macro_use(allowed_mac)] extern crate direct;` imports `allowed_mac` from `direct`,
    // while `blocked_mac` resolves to `other_direct` (not `direct`).
    let al_defs = engine
        .goto_def_at_offset(
            &demo_al_lib,
            demo_al_src.find("allowed_mac!").unwrap() as u32 + 1,
            None,
        )
        .unwrap();
    assert_eq!(al_defs.len(), 1);
    assert_eq!(al_defs[0].crate_name, "direct");

    let bl_defs = engine
        .goto_def_at_offset(
            &demo_al_lib,
            demo_al_src.find("blocked_mac!").unwrap() as u32 + 1,
            None,
        )
        .unwrap();
    assert_eq!(bl_defs.len(), 1);
    assert_eq!(bl_defs[0].crate_name, "other_direct");
}

#[test]
fn macro_pub_use_chains_cfg_attr_pub_crate_and_textual_shadowing() {
    let dir = TempDir::new("macro_pub_use_and_edges");
    for name in ["dep", "bridge", "hop", "rival", "app"] {
        fs::create_dir_all(dir.path.join(name).join("src")).unwrap();
    }
    fs::write(
        dir.path.join("Cargo.toml"),
        "[workspace]\nmembers = [\"dep\", \"bridge\", \"hop\", \"rival\", \"app\"]\nresolver = \"2\"\n",
    )
    .unwrap();
    let mk_toml = |name: &str, deps: &[&str]| {
        let mut s = format!(
            "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2024\"\n[dependencies]\n"
        );
        for d in deps {
            s.push_str(&format!("{d} = {{ path = \"../{d}\" }}\n"));
        }
        s
    };
    fs::write(dir.path.join("dep/Cargo.toml"), mk_toml("dep", &[])).unwrap();
    fs::write(
        dir.path.join("bridge/Cargo.toml"),
        mk_toml("bridge", &["dep"]),
    )
    .unwrap();
    fs::write(dir.path.join("hop/Cargo.toml"), mk_toml("hop", &["bridge"])).unwrap();
    fs::write(dir.path.join("rival/Cargo.toml"), mk_toml("rival", &[])).unwrap();
    fs::write(
        dir.path.join("app/Cargo.toml"),
        mk_toml("app", &["dep", "bridge", "hop", "rival"]),
    )
    .unwrap();

    let dep_lib = dir.path.join("dep/src/lib.rs");
    let dep_src = r#"#[macro_export]
macro_rules! mac { () => { 11 }; }
#[macro_export]
macro_rules! other { () => { 22 }; }
#[macro_export]
macro_rules! blocked { () => { 33 }; }
#[cfg_attr(any(), macro_export)]
macro_rules! never_exp { () => { 1 }; }
#[cfg_attr(all(), macro_export)]
macro_rules! always_exp { () => { 2 }; }
#[cfg(any())]
#[macro_export]
macro_rules! disabled_exp { () => { 3 }; }
pub(crate) use crate::mac as scoped_alias;
mod inner { #[macro_export] macro_rules! inner_mac { () => { 44 }; } }
pub use crate::inner_mac as inner_alias;
"#;
    fs::write(&dep_lib, dep_src).unwrap();
    fs::write(
        dir.path.join("bridge/src/lib.rs"),
        r#"pub use dep::mac;
pub use dep::other as alias;
mod stage { pub use dep::mac as staged; use dep::blocked as hidden; }
pub use stage::*;
"#,
    )
    .unwrap();
    fs::write(
        dir.path.join("hop/src/lib.rs"),
        "pub use bridge::alias as hop_alias;\n",
    )
    .unwrap();
    fs::write(
        dir.path.join("rival/src/lib.rs"),
        "#[macro_export]\nmacro_rules! mac { () => { 99 }; }\n",
    )
    .unwrap();
    let app_lib = dir.path.join("app/src/lib.rs");
    let app_src = r#"#[macro_use] extern crate rival;
#[macro_use] extern crate bridge;
#[macro_use] extern crate hop;
macro_rules! repeat_mac { () => { 1 }; }
macro_rules! repeat_mac { () => { 2 }; }
macro_rules! local_root { () => { 9 }; }
pub fn probe() {
    let _ = mac!();
    let _ = alias!();
    let _ = hop_alias!();
    let _ = bridge::staged!();
    let _ = bridge::hidden!();
    let _ = dep::scoped_alias!();
    let _ = dep::never_exp!();
    let _ = dep::always_exp!();
    let _ = dep::disabled_exp!();
    let _ = dep::inner_mac!();
    let _ = dep::inner_alias!();
    let _ = repeat_mac!();
    let _ = crate::local_root!();
}
"#;
    fs::write(&app_lib, app_src).unwrap();

    let world_path = dir.path.join(".rsym/world.ridx");
    let shards_dir = dir.path.join(".rsym/shards");
    index_workspace(&IndexOptions {
        manifest_path: dir.path.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir,
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world_path).unwrap();

    let check_clean_and_dirty = |ov: Option<&rsym_resolve::DirtyOverlay>, label: &str| {
        let goto = |needle: &str| {
            let off = app_src.find(needle).unwrap() as u32 + needle.len() as u32 - 3;
            engine
                .goto_def_with_overlay(&app_lib, off, None, ov)
                .unwrap()
        };
        // Later `#[macro_use] extern crate bridge` (pub use dep::mac) shadows `rival`.
        let d_mac = goto("mac!()");
        assert_eq!(d_mac.len(), 1, "{label} mac!(): {d_mac:?}");
        assert_eq!(
            d_mac[0].crate_name, "dep",
            "{label} mac!() must come from dep"
        );

        // `#[macro_use] extern crate bridge` / `hop` resolve `pub use ... as alias` chains!
        let d_alias = goto("alias!()");
        assert_eq!(d_alias.len(), 1, "{label} alias!(): {d_alias:?}");
        assert_eq!(d_alias[0].name, "other");
        let d_hop = goto("hop_alias!()");
        assert_eq!(d_hop.len(), 1, "{label} hop_alias!(): {d_hop:?}");
        assert_eq!(d_hop[0].name, "other");

        // `pub use stage::*` exposes `pub use` `staged`, NEVER private `use` `hidden`.
        assert_eq!(goto("bridge::staged!()").len(), 1, "{label} staged");
        assert!(
            goto("bridge::hidden!()").is_empty(),
            "{label} hidden must not leak"
        );

        // `pub(crate) use` must NEVER leak cross-crate!
        assert!(
            goto("dep::scoped_alias!()").is_empty(),
            "{label} pub(crate) leaked"
        );

        // `cfg_attr(any()/all(), macro_export)` and `#[cfg(any())] #[macro_export]`
        assert!(goto("dep::never_exp!()").is_empty(), "{label} never_exp");
        assert_eq!(goto("dep::always_exp!()").len(), 1, "{label} always_exp");
        assert!(
            goto("dep::disabled_exp!()").is_empty(),
            "{label} disabled_exp"
        );

        // Nested `#[macro_export]` hoisted to root both clean and dirty!
        assert_eq!(goto("dep::inner_mac!()").len(), 1, "{label} inner_mac");
        assert_eq!(goto("dep::inner_alias!()").len(), 1, "{label} inner_alias");

        // Textual shadowing picks the SECOND `repeat_mac` uniquely!
        let d_rep = goto("repeat_mac!()");
        assert_eq!(d_rep.len(), 1, "{label} repeat_mac: {d_rep:?}");
        assert_eq!(d_rep[0].location.line, 5, "{label} second repeat_mac wins");

        // Unexported `macro_rules! local_root` is NOT path-accessible via `crate::local_root!()`.
        assert!(
            goto("crate::local_root!()").is_empty(),
            "{label} local_root"
        );
    };

    check_clean_and_dirty(None, "clean");
    let mut ov = rsym_resolve::DirtyOverlay::new();
    let dirty_dep = format!("// dirty comment\n{dep_src}");
    let of = engine
        .parse_overlay_file(&dep_lib, std::sync::Arc::from(dirty_dep))
        .expect("parse dirty dep");
    ov.insert(of);
    check_clean_and_dirty(Some(&ov), "dep-dirty");
}

#[test]
fn same_name_struct_trait_variant_refs_disambiguation() {
    let dir = TempDir::new("same_name_refs");
    let hv_dir = dir.path.join("hypervisor");
    let vmm_dir = dir.path.join("vmm");
    fs::create_dir_all(hv_dir.join("src")).unwrap();
    fs::create_dir_all(vmm_dir.join("src")).unwrap();

    fs::write(
        dir.path.join("Cargo.toml"),
        "[workspace]\nmembers = [\"hypervisor\", \"vmm\"]\nresolver = \"2\"\n",
    )
    .unwrap();
    fs::write(
        hv_dir.join("Cargo.toml"),
        "[package]\nname = \"hypervisor\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    fs::write(
        hv_dir.join("src/lib.rs"),
        "pub mod cpu;\npub use cpu::Vcpu;\n",
    )
    .unwrap();
    let hv_cpu = hv_dir.join("src/cpu.rs");
    let hv_src = "pub trait Vcpu {\n    fn id(&self) -> u32;\n}\n";
    fs::write(&hv_cpu, hv_src).unwrap();

    fs::write(
        vmm_dir.join("Cargo.toml"),
        "[package]\nname = \"vmm\"\nversion = \"0.1.0\"\nedition = \"2024\"\n[dependencies]\nhypervisor = { path = \"../hypervisor\" }\n",
    )
    .unwrap();
    fs::write(
        vmm_dir.join("src/lib.rs"),
        "pub mod cpu;\npub mod seccomp;\npub mod vm;\n",
    )
    .unwrap();
    let sec_p = vmm_dir.join("src/seccomp.rs");
    let sec_src = "pub enum Thread {\n    Vcpu,\n    Vmm,\n}\n";
    fs::write(&sec_p, sec_src).unwrap();

    let cpu_p = vmm_dir.join("src/cpu.rs");
    let cpu_src = r#"use crate::seccomp::Thread;

pub struct Vcpu {
    pub id: u32,
    pub inner: Option<&'static dyn hypervisor::Vcpu>,
}

impl Vcpu {
    pub fn kind(&self) -> Thread {
        Thread::Vcpu
    }
}
"#;
    fs::write(&cpu_p, cpu_src).unwrap();

    let vm_p = vmm_dir.join("src/vm.rs");
    let vm_src = r#"use hypervisor::Vcpu as HvVcpu;
use crate::cpu::Vcpu as VmmVcpu;
use crate::seccomp::Thread;

pub struct Mock;
impl hypervisor::Vcpu for Mock {
    fn id(&self) -> u32 { 0 }
}

pub fn check(
    s: &crate::cpu::Vcpu,
    a: &VmmVcpu,
    t: &dyn HvVcpu,
    th: Thread,
) -> bool {
    let _ = (s.id, a.id, t.id());
    matches!(th, Thread::Vcpu)
}
"#;
    fs::write(&vm_p, vm_src).unwrap();

    let world_p = dir.path.join(".rsym").join("world.ridx");
    let shards_dir = dir.path.join(".rsym").join("shards");
    index_workspace(&IndexOptions {
        manifest_path: dir.path.join("Cargo.toml"),
        world_path: world_p.clone(),
        shards_dir,
        include_std: false,
        threads: 1,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();

    let engine = NavEngine::open(&world_p).unwrap();

    // 1. Refs on `struct Vcpu` must have ZERO hits in seccomp.rs or hypervisor::Vcpu lines!
    let off_sv = cpu_src.find("pub struct Vcpu").unwrap() as u32 + 11;
    let sv_refs = engine
        .find_refs_at_offset(&cpu_p, off_sv, None, 100)
        .unwrap();
    assert!(
        sv_refs.hits.iter().all(|h| !h.file.ends_with("seccomp.rs")
            && !h.snippet.contains("dyn hypervisor::Vcpu")
            && !h.snippet.contains("Thread::Vcpu")
            && !h.snippet.contains("HvVcpu")),
        "struct Vcpu refs contaminated: {:?}",
        sv_refs.hits
    );
    assert!(
        sv_refs.hits.iter().any(|h| h.snippet.contains("VmmVcpu"))
            && sv_refs
                .hits
                .iter()
                .any(|h| h.snippet.contains("crate::cpu::Vcpu")),
        "struct Vcpu refs missing true references: {:?}",
        sv_refs.hits
    );

    // 2. Refs on `trait Vcpu` must have ZERO hits on Thread::Vcpu or struct Vcpu!
    let off_tv = hv_src.find("pub trait Vcpu").unwrap() as u32 + 10;
    let tv_refs = engine
        .find_refs_at_offset(&hv_cpu, off_tv, None, 100)
        .unwrap();
    assert!(
        tv_refs.hits.iter().all(|h| !h.file.ends_with("seccomp.rs")
            && !h.snippet.contains("Thread::Vcpu")
            && !h.snippet.contains("impl Vcpu {")),
        "trait Vcpu refs contaminated: {:?}",
        tv_refs.hits
    );
    assert!(
        tv_refs
            .hits
            .iter()
            .any(|h| h.snippet.contains("impl hypervisor::Vcpu for Mock"))
            && tv_refs
                .hits
                .iter()
                .any(|h| h.snippet.contains("dyn hypervisor::Vcpu")),
        "trait Vcpu refs missing true references: {:?}",
        tv_refs.hits
    );

    // 3. Refs on `Thread::Vcpu` variant must hit ONLY Thread::Vcpu sites!
    let off_ev = sec_src.find("Vcpu,").unwrap() as u32;
    let ev_refs = engine
        .find_refs_at_offset(&sec_p, off_ev, None, 100)
        .unwrap();
    assert_eq!(
        ev_refs.hits.len(),
        2,
        "variant Vcpu refs: {:?}",
        ev_refs.hits
    );
    assert!(
        ev_refs
            .hits
            .iter()
            .all(|h| h.snippet.contains("Thread::Vcpu")),
        "variant Vcpu refs contaminated: {:?}",
        ev_refs.hits
    );
}

#[test]
fn local_bidirectional_generic_backprop() {
    let dir = TempDir::new("backprop");
    fs::write(
        dir.path.join("Cargo.toml"),
        "[package]\nname = \"w3e_backprop\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    fs::create_dir_all(dir.path.join("src")).unwrap();
    let lib_p = dir.path.join("src/lib.rs");
    let lib_src = r#"use std::collections::HashMap;

#[derive(Clone, Debug)]
pub struct DiskConfig {
    pub path: String,
}

impl DiskConfig {
    pub fn parse(spec: &str) -> Result<Self, &'static str> {
        Ok(Self { path: spec.to_owned() })
    }
}

pub fn parse_disks(input: &Vec<&str>) -> Result<Vec<DiskConfig>, &'static str> {
    let mut disk_list = Vec::new();
    for item in input.iter() {
        let cfg = DiskConfig::parse(item)?;
        disk_list.push(cfg);
    }
    let mut by_name = HashMap::new();
    by_name.insert("root", DiskConfig::parse("img")?);
    let first_disk = disk_list.iter().next();
    let _ = (first_disk, by_name);
    Ok(disk_list)
}

pub fn return_backprop() -> Result<Vec<DiskConfig>, &'static str> {
    let empty_list = Vec::new();
    Ok(empty_list)
}
"#;
    fs::write(&lib_p, lib_src).unwrap();

    let world_p = dir.path.join(".rsym").join("world.ridx");
    let shards_dir = dir.path.join(".rsym").join("shards");
    index_workspace(&IndexOptions {
        manifest_path: dir.path.join("Cargo.toml"),
        world_path: world_p.clone(),
        shards_dir,
        include_std: true,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();

    let engine = NavEngine::open(&world_p).unwrap();

    // 1. Inlay hints across `parse_disks` must resolve `disk_list`, `by_name`, and `first_disk`.
    let hints = engine
        .inlay_hints_for_range(&lib_p, 0, lib_src.len() as u32, None)
        .unwrap();
    let hint_at = |needle: &str| -> Option<String> {
        let pos = lib_src.find(needle).unwrap() as u32;
        let end = pos + needle.len() as u32;
        hints
            .iter()
            .find(|h| h.byte_offset >= pos && h.byte_offset <= end)
            .map(|h| h.label.clone())
    };
    let dl_hint = hint_at("let mut disk_list").expect("disk_list inlay hint");
    assert!(
        dl_hint.contains("Vec<DiskConfig>") && !dl_hint.contains("Vec<T>"),
        "expected Vec<DiskConfig>, got: {dl_hint}"
    );
    let bn_hint = hint_at("let mut by_name").expect("by_name inlay hint");
    assert!(
        bn_hint.contains("HashMap<") && bn_hint.contains("DiskConfig") && !bn_hint.contains(", V"),
        "expected concrete HashMap<..., DiskConfig>, got: {bn_hint}"
    );
    let fd_hint = hint_at("let first_disk").expect("first_disk inlay hint");
    assert!(
        fd_hint.contains("Option<&DiskConfig>"),
        "expected Option<&DiskConfig>, got: {fd_hint}"
    );
    let el_hint = hint_at("let empty_list").expect("empty_list inlay hint");
    assert!(
        el_hint.contains("Vec<DiskConfig>"),
        "expected return-propagated Vec<DiskConfig>, got: {el_hint}"
    );

    // 2. Hover directly on `disk_list` declaration must ALSO show `Vec<DiskConfig>` (NOT `Vec<T>`)!
    let dl_off = lib_src.find("let mut disk_list").unwrap() as u32 + 8;
    let hov = engine
        .hover_at_offset(&lib_p, dl_off, None)
        .unwrap()
        .expect("hover on disk_list");
    assert!(
        hov.def.signature.contains("Vec<DiskConfig>") && !hov.def.signature.contains("Vec<T>"),
        "hover on disk_list should show Vec<DiskConfig>, got: {:?}",
        hov.def.signature
    );
}

#[test]
fn signature_help_method_assoc_and_no_fallback() {
    let lib_src = r#"pub trait Device {
    /// Configure the device with an ID and boot address.
    fn configure(&self, id: u32, boot_addr: u64) -> bool;
}

pub struct DiskConfig {
    pub path: String,
    pub readonly: bool,
}

impl DiskConfig {
    /// Construct a DiskConfig with explicit parameters.
    pub fn with_params(path: String, readonly: bool) -> Self {
        Self { path, readonly }
    }
}

pub struct Decoy;
impl Decoy {
    pub fn mystery(&self, x: i32) -> i32 { x }
}

macro_rules! opaque { ($e:expr) => { $e }; }

pub fn caller(dev: &dyn Device, flag: bool) {
    let _ = dev.configure(7, 0x1000);
    let _ = DiskConfig::with_params(String::new(), flag);
    let unk = opaque!(());
    let _ = unk.mystery(42);
}
"#;
    let (_tmp, ws, world_p) = index_temp_crate("sighelp_test", &[("src/lib.rs", lib_src)]);
    let engine = NavEngine::open(&world_p).unwrap();
    let lib_p = ws.join("src/lib.rs");

    // 1. Method call on `dyn Device`: activeParameter == 1 -> `boot_addr: u64` (`&self` stripped!).
    let off_method_1 = byte_of_sub_in(lib_src, "dev.configure(7, 0x1000)", "0x1000");
    let sh_method = engine
        .signature_help_with_overlay(&lib_p, off_method_1, None, None)
        .unwrap()
        .expect("method signatureHelp");
    assert!(sh_method.label.contains("fn configure("));
    assert_eq!(sh_method.active_parameter, 1);
    assert_eq!(
        sh_method.parameters.len(),
        2,
        "params={:?}",
        sh_method.parameters
    );
    assert_eq!(sh_method.parameters[0].label, "id: u32");
    assert_eq!(sh_method.parameters[1].label, "boot_addr: u64");
    assert!(
        sh_method
            .doc
            .as_deref()
            .unwrap_or("")
            .contains("boot address")
    );

    // 2. Method call arg 0 (`7`).
    let off_method_0 = byte_of_sub_in(lib_src, "dev.configure(7, 0x1000)", "7");
    let sh_method_0 = engine
        .signature_help_with_overlay(&lib_p, off_method_0, None, None)
        .unwrap()
        .expect("method arg 0 signatureHelp");
    assert_eq!(sh_method_0.active_parameter, 0);

    // 3. Associated fn call: `DiskConfig::with_params(String::new(), flag)` at `flag` -> active == 1!
    let off_assoc_1 = byte_of_sub_in(
        lib_src,
        "DiskConfig::with_params(String::new(), flag)",
        "flag",
    );
    let sh_assoc = engine
        .signature_help_with_overlay(&lib_p, off_assoc_1, None, None)
        .unwrap()
        .expect("assoc fn signatureHelp");
    assert!(sh_assoc.label.contains("fn with_params("));
    assert_eq!(sh_assoc.active_parameter, 1);
    assert_eq!(sh_assoc.parameters.len(), 2);
    assert_eq!(sh_assoc.parameters[0].label, "path: String");
    assert_eq!(sh_assoc.parameters[1].label, "readonly: bool");
    assert!(
        sh_assoc
            .doc
            .as_deref()
            .unwrap_or("")
            .contains("explicit parameters")
    );

    // 4. Zero-lie policy: unresolvable receiver `unk.mystery(42)` MUST return None (never Decoy::mystery!).
    let off_unk = byte_of_sub_in(lib_src, "unk.mystery(42)", "42");
    let sh_unk = engine
        .signature_help_with_overlay(&lib_p, off_unk, None, None)
        .unwrap();
    assert!(
        sh_unk.is_none(),
        "unresolvable receiver must not hallucinate signatureHelp: {sh_unk:?}"
    );
}

#[test]
fn optional_parameter_name_inlay_hints() {
    let lib_src = r#"pub trait Device {
    fn configure(&self, id: u32, boot_addr: u64) -> bool;
}

pub struct Runner {
    pub id: u32,
}

impl Runner {
    pub fn with_opts(name: &str, retries: u32) -> Self {
        let _ = (name, retries);
        Self { id: 0 }
    }

    pub fn boot(&self, dev: &dyn Device) {
        let _ok = dev.configure(self.id, 0x1000);
        let _r = Runner::with_opts("fast", 3);
    }
}
"#;
    let (_tmp, ws, world_p) = index_temp_crate("param_inlay_test", &[("src/lib.rs", lib_src)]);
    let engine = NavEngine::open(&world_p).unwrap();
    let lib_p = ws.join("src/lib.rs");

    // 1. Default (`include_param_names = false`): ONLY type hints, ZERO parameter hints.
    let hints_off = engine
        .inlay_hints_for_range(&lib_p, 0, lib_src.len() as u32, None)
        .unwrap();
    assert!(
        hints_off.iter().all(|h| h.kind == "type"),
        "default inlay hints must not include parameter hints: {hints_off:?}"
    );

    // 2. Opt-in (`include_param_names = true`): emits `boot_addr:`, `name:`, `retries:` while
    //    skipping self-evident `self.id` for param `id`!
    let hints_on = engine
        .inlay_hints_with_options(&lib_p, 0, lib_src.len() as u32, None, None, true, None)
        .unwrap();
    let param_labels: Vec<&str> = hints_on
        .iter()
        .filter(|h| h.kind == "parameter")
        .map(|h| h.label.as_str())
        .collect();
    assert!(
        param_labels.contains(&"boot_addr:")
            && param_labels.contains(&"name:")
            && param_labels.contains(&"retries:"),
        "expected boot_addr/name/retries param hints, got: {param_labels:?}"
    );
    assert!(
        !param_labels.contains(&"id:"),
        "self-evident `self.id` should skip `id:` hint: {param_labels:?}"
    );
    // All original type hints remain intact!
    assert_eq!(
        hints_on.iter().filter(|h| h.kind == "type").count(),
        hints_off.len()
    );
}

#[test]
fn completion_dot_member_prefix_and_resolve() {
    let lib_src = r#"pub trait Backend {
    /// Configure the backend with an id and address.
    fn configure(&self, id: u32, addr: u64) -> bool;
    /// Return the backend identifier.
    fn id(&self) -> u32;
}

/// Disk configuration descriptor.
pub struct DiskConfig {
    pub path: String,
    pub readonly: bool,
}

impl DiskConfig {
    /// Parse a disk spec into a DiskConfig.
    pub fn parse(spec: &str) -> Self {
        Self { path: spec.to_owned(), readonly: false }
    }
}

pub fn probe(dev: &dyn Backend, cfg: &DiskConfig) {
    let local_disk = cfg;
    let _ = dev.configure(1, 0x1000);
    let _ = local_disk.path.len();
    let _ = DiskConfig::parse("a");
}
"#;
    let (_tmp, ws, world_p) = index_temp_crate("completion_test", &[("src/lib.rs", lib_src)]);
    let engine = NavEngine::open(&world_p).unwrap();
    let lib_p = ws.join("src/lib.rs");

    // 1. Dot-member completion on `&dyn Backend` right after `.` -> lists `configure` AND `id`!
    let dot_off = byte_of_sub_in(lib_src, "dev.configure(", "configure");
    let dot_res = engine
        .complete_with_overlay_cancel(&lib_p, dot_off, None, None, 50, None)
        .unwrap();
    let dot_labels: Vec<&str> = dot_res.items.iter().map(|i| i.label.as_str()).collect();
    assert!(
        dot_labels.contains(&"configure") && dot_labels.contains(&"id"),
        "expected dyn Backend methods configure & id, got: {dot_labels:?}"
    );

    // 2. Dot-member completion on `&DiskConfig` -> lists struct fields `path` and `readonly`!
    let field_dot_off = byte_of_sub_in(lib_src, "local_disk.path", "path");
    let field_res = engine
        .complete_with_overlay_cancel(&lib_p, field_dot_off, None, None, 50, None)
        .unwrap();
    let field_labels: Vec<&str> = field_res.items.iter().map(|i| i.label.as_str()).collect();
    assert!(
        field_labels.contains(&"path") && field_labels.contains(&"readonly"),
        "expected DiskConfig fields path & readonly, got: {field_labels:?}"
    );

    // 3. Path completion after `DiskConfig::` -> lists `parse`!
    let path_off = byte_of_sub_in(lib_src, "DiskConfig::parse", "parse");
    let path_res = engine
        .complete_with_overlay_cancel(&lib_p, path_off, None, None, 50, None)
        .unwrap();
    let path_labels: Vec<&str> = path_res.items.iter().map(|i| i.label.as_str()).collect();
    assert!(
        path_labels.contains(&"parse"),
        "expected DiskConfig::parse, got: {path_labels:?}"
    );

    // 4. Unqualified prefix completion (`DiskC|onfig`) + Phase 2 `resolve_completion_item`!
    let pfx_off = byte_of_sub_in(lib_src, "DiskConfig::parse", "DiskC") + 5;
    let pfx_res = engine
        .complete_with_overlay_cancel(&lib_p, pfx_off, None, None, 50, None)
        .unwrap();
    let disk_item = pfx_res
        .items
        .iter()
        .find(|i| i.label == "DiskConfig")
        .expect("DiskConfig completion item");
    let gid = disk_item.def_id.expect("DiskConfig def_id");
    let resolved = engine
        .resolve_completion_item(gid, None)
        .expect("resolved DiskConfig");
    assert!(
        resolved
            .detail
            .as_deref()
            .unwrap_or("")
            .contains("struct DiskConfig"),
        "detail={:?}",
        resolved.detail
    );
    assert!(
        resolved
            .doc
            .as_deref()
            .unwrap_or("")
            .contains("Disk configuration descriptor"),
        "doc={:?}",
        resolved.doc
    );

    // 5. Lexical local completion (`local_d|isk`) appears at sort_tier == 0!
    let loc_off = byte_of_sub_in(lib_src, "local_disk.path", "local_d") + 7;
    let loc_res = engine
        .complete_with_overlay_cancel(&lib_p, loc_off, None, None, 50, None)
        .unwrap();
    assert!(
        loc_res
            .items
            .iter()
            .any(|i| i.label == "local_disk" && i.kind == "local" && i.sort_tier == 0),
        "expected local_disk at tier 0, got: {:?}",
        loc_res.items
    );
}

#[test]
fn local_variable_rename_and_non_local_refusal() {
    let lib_src = r#"pub struct DiskConfig {
    pub local_val: u32,
}

pub fn local_rename_probe(base_count: u32) -> u32 {
    let local_val = base_count + 1;
    let doubled = local_val * 2;
    let _cfg = DiskConfig { local_val };
    {
        let local_val = 99;
        let _ = local_val;
    }
    doubled + local_val
}
"#;
    let (_tmp, ws, world_p) = index_temp_crate("local_rename_test", &[("src/lib.rs", lib_src)]);
    let engine = NavEngine::open(&world_p).unwrap();
    let lib_p = ws.join("src/lib.rs");

    // 1. Prepare + rename outer `local_val`: 4 occurrences (decl, * 2, shorthand struct field, + local_val)
    //    and MUST NOT touch inner shadowed `let local_val = 99`!
    let decl_off = byte_of_sub_in(lib_src, "let local_val = base_count", "local_val");
    let prep = engine
        .prepare_local_rename_with_overlay(&lib_p, decl_off, None, None)
        .unwrap()
        .expect("prepare local rename");
    assert_eq!(prep.placeholder, "local_val");
    assert_eq!(prep.byte_start, decl_off);
    assert_eq!(prep.byte_len, "local_val".len() as u32);

    let edits = engine
        .local_rename_with_overlay(&lib_p, decl_off, "renamed_val", None, None)
        .unwrap()
        .expect("local rename edits");
    assert_eq!(edits.len(), 4, "edits={edits:?}");
    assert!(
        edits.iter().any(|e| e.new_text == "local_val: renamed_val"),
        "shorthand struct field must expand to `local_val: renamed_val`: {edits:?}"
    );
    assert_eq!(
        edits.iter().filter(|e| e.new_text == "renamed_val").count(),
        3
    );

    // 2. Non-local symbol `pub struct DiskConfig` MUST be cleanly refused (`Ok(None)`).
    let struct_off = byte_of_sub_in(lib_src, "pub struct DiskConfig", "DiskConfig");
    assert!(
        engine
            .prepare_local_rename_with_overlay(&lib_p, struct_off, None, None)
            .unwrap()
            .is_none(),
        "struct definition must not be accepted by local rename"
    );
    assert!(
        engine
            .local_rename_with_overlay(&lib_p, struct_off, "OtherConfig", None, None)
            .unwrap()
            .is_none()
    );

    // 3. Invalid Rust identifier (`fn` keyword) MUST be refused.
    assert!(
        engine
            .local_rename_with_overlay(&lib_p, decl_off, "fn", None, None)
            .unwrap()
            .is_none()
    );
}

#[test]
fn dirty_overlay_cfg_method_jump_deletion_shadowing_and_fallback_merge() {
    let lib_src = r#"pub trait HypVcpu {
    fn configure(&mut self);
}
pub struct Vcpu;
impl Vcpu {
    pub fn configure(
        &mut self,
        #[cfg(target_arch = "aarch64")] nested: bool,
        #[cfg(target_arch = "x86_64")] cpuid: u32,
    ) {}
    pub fn removable(&self) {}
}
pub fn driver(vcpu: &mut Vcpu) {
    #[cfg(target_arch = "aarch64")]
    vcpu.configure(true);
    #[cfg(target_arch = "x86_64")]
    vcpu.configure(1);
    vcpu.removable();
}
"#;
    let (_tmp, ws, world_p) = index_temp_crate("dirty_cfg_vcpu", &[("src/lib.rs", lib_src)]);
    let engine = NavEngine::open(&world_p).unwrap();
    let lib_p = ws.join("src/lib.rs");

    let cfg_needle = if cfg!(target_arch = "aarch64") {
        "vcpu.configure(true)"
    } else {
        "vcpu.configure(1)"
    };
    let call_off = byte_of_sub_in(lib_src, cfg_needle, "configure");
    let def_line = lib_src
        .lines()
        .position(|l| l.contains("pub fn configure("))
        .unwrap() as u32
        + 1;

    // 1. Clean: exact Tier 2 jump + hover on `#[cfg(...)] vcpu.configure(...)`!
    let clean_defs = engine
        .goto_def_with_overlay(&lib_p, call_off, None, None)
        .unwrap();
    assert_eq!(clean_defs.len(), 1, "clean defs={clean_defs:?}");
    assert_eq!(clean_defs[0].location.line, def_line);
    let clean_hov = engine
        .hover_with_overlay(&lib_p, call_off, None, None)
        .unwrap()
        .expect("clean hover on #[cfg] vcpu.configure");
    assert!(clean_hov.def.signature.contains("fn configure("));

    // 2. Dirty buffer with trailing edit: SAME exact jump + hover!
    let dirty_src = format!("{lib_src}\n// dirty edit\n");
    let mut ov = DirtyOverlay::new();
    ov.insert(
        engine
            .parse_overlay_file(&lib_p, std::sync::Arc::from(dirty_src.as_str()))
            .unwrap(),
    );
    let dirty_defs = engine
        .goto_def_with_overlay(&lib_p, call_off, Some(&dirty_src), Some(&ov))
        .unwrap();
    assert_eq!(dirty_defs.len(), 1, "dirty defs={dirty_defs:?}");
    assert_eq!(dirty_defs[0].location.line, def_line);
    let dirty_hov = engine
        .hover_with_overlay(&lib_p, call_off, Some(&dirty_src), Some(&ov))
        .unwrap()
        .expect("dirty hover on #[cfg] vcpu.configure");
    assert!(dirty_hov.def.signature.contains("fn configure("));

    // 3. Delete `removable()` in dirty buffer -> must NOT return ghost shard def!
    let del_src = lib_src.replace("    pub fn removable(&self) {}\n", "");
    let mut ov_del = DirtyOverlay::new();
    ov_del.insert(
        engine
            .parse_overlay_file(&lib_p, std::sync::Arc::from(del_src.as_str()))
            .unwrap(),
    );
    let rem_off = byte_of_sub_in(&del_src, "vcpu.removable()", "removable");
    let del_defs = engine
        .goto_def_with_overlay(&lib_p, rem_off, Some(&del_src), Some(&ov_del))
        .unwrap();
    assert!(
        del_defs.is_empty(),
        "deleted method in dirty buffer must not return ghost shard def: {del_defs:?}"
    );

    // 4. Unresolved receiver `unknown_var.brand_new_overlay_method()` MUST NOT guess via FST
    //    fallback in semantic navigation (`goto_def`), while explicit symbol search still merges
    //    live DirtyOverlay defs and a typed receiver resolves accurately via Tier 2!
    let fb_src = format!(
        "{lib_src}\nimpl Vcpu {{ pub fn brand_new_overlay_method(&self) {{}} }}\npub fn fb_test(v: &Vcpu) {{ unknown_var.brand_new_overlay_method(); v.brand_new_overlay_method(); }}\n"
    );
    let mut ov_fb = DirtyOverlay::new();
    ov_fb.insert(
        engine
            .parse_overlay_file(&lib_p, std::sync::Arc::from(fb_src.as_str()))
            .unwrap(),
    );
    let fb_off = byte_of_sub_in(
        &fb_src,
        "unknown_var.brand_new_overlay_method()",
        "brand_new_overlay_method",
    );
    let fb_defs = engine
        .goto_def_with_overlay(&lib_p, fb_off, Some(&fb_src), Some(&ov_fb))
        .unwrap();
    assert!(
        fb_defs.is_empty(),
        "unresolved receiver method call must not jump via FST fallback: {fb_defs:?}"
    );
    let sym_hits = engine.search_symbols_with_overlay_cancel(
        "brand_new_overlay_method",
        true,
        16,
        Some(&ov_fb),
        None,
    );
    assert_eq!(
        sym_hits.len(),
        1,
        "explicit symbol search must merge live DirtyOverlay defs: {sym_hits:?}"
    );
    assert_eq!(sym_hits[0].name, "brand_new_overlay_method");
    let typed_off = byte_of_sub_in(
        &fb_src,
        "v.brand_new_overlay_method()",
        "brand_new_overlay_method",
    );
    let typed_defs = engine
        .goto_def_with_overlay(&lib_p, typed_off, Some(&fb_src), Some(&ov_fb))
        .unwrap();
    assert_eq!(
        typed_defs.len(),
        1,
        "typed receiver must resolve live DirtyOverlay method: {typed_defs:?}"
    );
    assert_eq!(typed_defs[0].name, "brand_new_overlay_method");
}

#[test]
fn f12_hover_and_member_completion_consistency_with_lazy_prelude_traits() {
    let lib_src = r#"use std::sync::Arc;

pub trait VmOps: Send + Sync {
    fn ping(&self) -> u32;
}

pub struct Holder {
    pub vm_ops: Option<Arc<dyn VmOps>>,
}

pub struct Vcpu;
impl Vcpu {
    pub fn configure(
        &mut self,
        #[cfg(target_arch = "aarch64")] nested: bool,
        #[cfg(target_arch = "x86_64")] cpuid: u32,
    ) {}
}

impl Holder {
    pub fn check(&self, disk_list: &Vec<&str>, disk_config_list: &mut Vec<u32>, vcpu: &mut Vcpu) {
        let _ = self.vm_ops.clone();
        let _ = disk_list.iter();
        disk_config_list.push(1);
        #[cfg(target_arch = "aarch64")]
        vcpu.configure(true);
        #[cfg(target_arch = "x86_64")]
        vcpu.configure(1);
    }
}
"#;
    let tmp = TempDir::new("f12-hover-comp-std");
    let ws = tmp.path.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"f12_hover_comp\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    let lib_p = ws.join("src/lib.rs");
    fs::write(&lib_p, lib_src).unwrap();

    let world_p = tmp.path.join("world.ridx");
    let shards_dir = tmp.path.join("shards");
    let rep = rsym_index::index_workspace(&rsym_index::IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_p.clone(),
        shards_dir,
        include_std: true,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world_p).unwrap();

    let cfg_needle = if cfg!(target_arch = "aarch64") {
        "vcpu.configure(true)"
    } else {
        "vcpu.configure(1)"
    };
    let dirty_src = format!("{lib_src}\n// dirty edit\n");
    let mut ov = DirtyOverlay::new();
    ov.insert(
        engine
            .parse_overlay_file(&lib_p, std::sync::Arc::from(dirty_src.as_str()))
            .unwrap(),
    );

    let mut sites = vec![(cfg_needle, "configure", 2usize)];
    if rep.sysroot_crates > 0 {
        sites.push(("self.vm_ops.clone()", "clone", 2));
        sites.push(("disk_list.iter()", "iter", 2));
        sites.push(("disk_config_list.push(1)", "push", 2));
    }

    for (stage, src_opt, ov_opt, active_src) in [
        ("clean", None, None, lib_src),
        (
            "dirty",
            Some(dirty_src.as_str()),
            Some(&ov),
            dirty_src.as_str(),
        ),
    ] {
        for &(needle, method, pfx_len) in &sites {
            let off_after_dot = byte_of_sub_in(active_src, needle, method);
            let defs = engine
                .goto_def_with_overlay(&lib_p, off_after_dot, src_opt, ov_opt)
                .unwrap();
            assert!(!defs.is_empty(), "{stage} {needle} F12 empty");
            let hov = engine
                .hover_with_overlay(&lib_p, off_after_dot, src_opt, ov_opt)
                .unwrap()
                .unwrap_or_else(|| panic!("{stage} {needle} hover missing"));
            assert!(
                hov.def.signature.contains(&format!("fn {method}")),
                "{stage} {needle} hover sig mismatch: {}",
                hov.def.signature
            );

            let comp_empty = engine
                .complete_with_overlay_cancel(&lib_p, off_after_dot, src_opt, ov_opt, 50, None)
                .unwrap();
            assert!(
                comp_empty.items.iter().any(|i| i.label == method),
                "{stage} {needle} empty-prefix completion missing `{method}` (got {} items)",
                comp_empty.items.len()
            );

            let comp_pfx = engine
                .complete_with_overlay_cancel(
                    &lib_p,
                    off_after_dot + pfx_len as u32,
                    src_opt,
                    ov_opt,
                    50,
                    None,
                )
                .unwrap();
            assert!(
                comp_pfx.items.iter().any(|i| i.label == method),
                "{stage} {needle} prefix completion missing `{method}` (got {:?})",
                comp_pfx
                    .items
                    .iter()
                    .map(|i| i.label.as_str())
                    .collect::<Vec<_>>()
            );
        }
    }
}

#[test]
fn reverse_refs_e0034_local_shadow_macros_nested_parens_and_cross_mod_dirty_completion() {
    let dir = TempDir::new("refs_e0034_calls_comp");
    let src_dir = dir.path.join("src");
    fs::create_dir_all(&src_dir).unwrap();
    fs::write(
        dir.path.join("Cargo.toml"),
        "[package]\nname = \"c16_demo\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    let other_p = src_dir.join("other.rs");
    let other_src = "/// R1\npub struct NavOriginal;\n";
    fs::write(&other_p, other_src).unwrap();

    let lib_p = src_dir.join("lib.rs");
    let lib_src = r#"pub mod other;
pub struct A;
pub struct B;
impl A { pub fn measure(&self) {} }
impl B { pub fn measure(&self) {} }
pub trait First { fn same(&self); }
pub trait Second { fn same(&self); }
impl First for A { fn same(&self) {} }
impl Second for A { fn same(&self) {} }
pub fn helper() {}
pub fn alternate() {}
pub fn call_a(a: &A) { a.measure(); }
pub fn call_b(b: &B) { b.measure(); }
pub fn editing() { pending.measure(); }
pub fn amb_call(a: &A) { a.same(); }
pub fn param_shadow(helper: fn()) { helper(); }
pub fn closure_shadow() { let helper = || alternate(); helper(); }
pub fn parens_fn(f: fn()) { (f)(); }
pub fn parens_static() { (helper)(); }
pub fn nested_only() { fn inner() { helper(); } }
macro_rules! invoke { () => { helper() } }
macro_rules! discard { ($e:expr) => { () } }
pub fn macro_call() { invoke!(); }
pub fn macro_discard() { discard!(helper()); }
pub fn macro_stringify() { let _ = stringify!(helper()); }
pub fn use_other() { let _ = other::NavOriginal; }
"#;
    fs::write(&lib_p, lib_src).unwrap();

    let world_p = dir.path.join(".rsym").join("world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: dir.path.join("Cargo.toml"),
        world_path: world_p.clone(),
        shards_dir: dir.path.join("shards"),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world_p).unwrap();

    // 1. Reverse refs on `a.measure()` MUST NOT include `pending.measure()` and MUST report `receiver_type_unresolved`.
    let off_a_meas = lib_src.find("a.measure()").unwrap() as u32 + 2;
    let refs_a = engine
        .find_refs_at_offset(&lib_p, off_a_meas, None, 100)
        .unwrap();
    assert_eq!(refs_a.hits.len(), 1, "reverse refs A::measure: {refs_a:?}");
    assert_eq!(refs_a.hits[0].enclosing_fn, "call_a");
    assert!(
        refs_a
            .incomplete
            .iter()
            .any(|s| s == "receiver_type_unresolved"),
        "expected receiver_type_unresolved on reverse refs: {:?}",
        refs_a.incomplete
    );
    let off_pending = lib_src.find("pending.measure()").unwrap() as u32 + 8;
    assert!(
        engine
            .prepare_call_hierarchy_with_overlay(&lib_p, off_pending, None, None)
            .unwrap()
            .is_none(),
        "prepareCallHierarchy must refuse Fallback target on pending.measure()"
    );

    // 2. E0034 multi-trait conflict `a.same()` -> Ambiguous in F12, None on Hover/prepareCallHierarchy,
    //    `ambiguous_target` in outgoing calls.
    let off_same = lib_src.find("a.same()").unwrap() as u32 + 2;
    let defs_same = engine.goto_def_at_offset(&lib_p, off_same, None).unwrap();
    assert_eq!(
        defs_same.len(),
        2,
        "E0034 F12 must return both candidates: {defs_same:?}"
    );
    assert!(
        engine
            .hover_at_offset(&lib_p, off_same, None)
            .unwrap()
            .is_none()
    );
    let refs_same = engine
        .find_refs_at_offset(&lib_p, off_same, None, 100)
        .unwrap();
    assert_eq!(
        refs_same.confidence,
        Some(rsym_resolve::ResolutionConfidence::Ambiguous)
    );
    assert!(refs_same.hits.is_empty());
    assert!(
        engine
            .prepare_call_hierarchy_with_overlay(&lib_p, off_same, None, None)
            .unwrap()
            .is_none()
    );
    let amb_fn = engine
        .prepare_call_hierarchy_with_overlay(
            &lib_p,
            lib_src.find("fn amb_call").unwrap() as u32 + 3,
            None,
            None,
        )
        .unwrap()
        .unwrap();
    let amb_out = engine
        .outgoing_calls_report_for_def_with_overlay(
            rsym_resolve::GlobalDefId {
                crate_id: amb_fn.crate_id,
                local_def: amb_fn.local_def,
            },
            None,
            None,
            100,
        )
        .unwrap();
    assert!(amb_out.calls.is_empty());
    assert_eq!(amb_out.unresolved_count, 1);
    assert!(amb_out.incomplete.iter().any(|s| s == "ambiguous_target"));

    // 3. Local fn-ptr / closure shadowing, parenthesized calls, nested fn, and macro call sites.
    let call_out = |fn_name: &str| {
        let needle = format!("fn {fn_name}");
        let off = lib_src.find(&needle).unwrap() as u32 + 3;
        let def = engine
            .prepare_call_hierarchy_with_overlay(&lib_p, off, None, None)
            .unwrap()
            .unwrap();
        engine
            .outgoing_calls_report_for_def_with_overlay(
                rsym_resolve::GlobalDefId {
                    crate_id: def.crate_id,
                    local_def: def.local_def,
                },
                None,
                None,
                100,
            )
            .unwrap()
    };
    let out_param = call_out("param_shadow");
    assert!(out_param.calls.is_empty());
    assert_eq!(out_param.unresolved_count, 1);
    assert!(out_param.incomplete.iter().any(|s| s == "dynamic_dispatch"));

    let out_cshad = call_out("closure_shadow");
    assert_eq!(out_cshad.calls.len(), 1);
    assert_eq!(out_cshad.calls[0].callee.name, "alternate");
    assert_eq!(out_cshad.unresolved_count, 1);
    assert!(out_cshad.incomplete.iter().any(|s| s == "dynamic_dispatch"));

    let out_pf = call_out("parens_fn");
    assert!(out_pf.calls.is_empty());
    assert_eq!(out_pf.unresolved_count, 1);
    assert!(out_pf.incomplete.iter().any(|s| s == "dynamic_dispatch"));

    let out_ps = call_out("parens_static");
    assert_eq!(out_ps.calls.len(), 1);
    assert_eq!(out_ps.calls[0].callee.name, "helper");

    let out_nested = call_out("nested_only");
    assert!(
        out_nested.calls.is_empty(),
        "nested fn must not be attributed to outer fn"
    );

    let out_mcall = call_out("macro_call");
    assert!(out_mcall.calls.is_empty());
    assert_eq!(out_mcall.unresolved_count, 1);
    assert!(out_mcall.incomplete.iter().any(|s| s == "macro_unexpanded"));

    let out_mdisc = call_out("macro_discard");
    assert!(out_mdisc.calls.is_empty());
    assert_eq!(out_mdisc.unresolved_count, 1);
    assert!(out_mdisc.incomplete.iter().any(|s| s == "macro_unexpanded"));

    let out_mstr = call_out("macro_stringify");
    assert!(out_mstr.calls.is_empty());
    assert_eq!(out_mstr.unresolved_count, 0);

    // Incoming calls for `helper` must ONLY include `parens_static` (NOT param_shadow, closure_shadow,
    // nested_only, macro_discard, or macro_stringify).
    let helper_off = lib_src.find("pub fn helper()").unwrap() as u32 + 7;
    let inc_helper = engine.incoming_calls(&lib_p, helper_off, 100).unwrap();
    let inc_names: Vec<&str> = inc_helper.iter().map(|c| c.caller.name.as_str()).collect();
    assert_eq!(
        inc_names,
        vec!["parens_static"],
        "incoming calls for helper: {inc_names:?}"
    );

    // `prepareCallHierarchy` on shadowed `helper()` inside `param_shadow` returns None.
    let off_shadow_call = lib_src
        .find("param_shadow(helper: fn()) { helper()")
        .unwrap() as u32
        + 29;
    assert!(
        engine
            .prepare_call_hierarchy_with_overlay(&lib_p, off_shadow_call, None, None)
            .unwrap()
            .is_none()
    );

    // 4. Cross-module path completion with DirtyOverlay (rename + caller-only dirty).
    let renamed_other = "/// R2\npub struct NavReplacement;\n";
    let mut ov = DirtyOverlay::new();
    ov.insert(
        engine
            .parse_overlay_file(&other_p, std::sync::Arc::from(renamed_other))
            .unwrap(),
    );
    let comp_off = lib_src.find("other::NavOriginal").unwrap() as u32 + 10;
    let comp = engine
        .complete_with_overlay_cancel(&lib_p, comp_off, None, Some(&ov), 50, None)
        .unwrap();
    let labels: Vec<&str> = comp.items.iter().map(|i| i.label.as_str()).collect();
    assert_eq!(
        labels,
        vec!["NavReplacement"],
        "dirty cross-mod rename completion: {labels:?}"
    );

    // Caller-only dirty (other.rs clean on disk) still completes `NavOriginal`.
    let dirty_lib = format!("// comment\n{lib_src}");
    let mut ov_caller = DirtyOverlay::new();
    ov_caller.insert(
        engine
            .parse_overlay_file(&lib_p, std::sync::Arc::from(dirty_lib.as_str()))
            .unwrap(),
    );
    let comp_off2 = dirty_lib.find("other::NavOriginal").unwrap() as u32 + 10;
    let comp2 = engine
        .complete_with_overlay_cancel(
            &lib_p,
            comp_off2,
            Some(&dirty_lib),
            Some(&ov_caller),
            50,
            None,
        )
        .unwrap();
    let labels2: Vec<&str> = comp2.items.iter().map(|i| i.label.as_str()).collect();
    assert_eq!(
        labels2,
        vec!["NavOriginal"],
        "caller-only dirty cross-mod completion: {labels2:?}"
    );
}

#[test]
fn generic_type_alias_external_trait_bound_and_two_arg_guard_deref() {
    // Reproduces the real `rust-analyzer` -> `parking_lot` -> `lock_api` pattern:
    // - `lock_api` (external): `pub unsafe trait RawRwLock`, `pub struct RwLock<R, T: ?Sized>`,
    //   `impl<R: RawRwLock, T: ?Sized> RwLock<R, T> { pub fn read(&self) -> RwLockReadGuard<'_, R, T> }`
    // - `pl` (external, depends on `lock_api`): `pub struct RawRwLock<const RECURSIVE: bool = false>`,
    //   `unsafe impl<const RECURSIVE: bool> lock_api::RawRwLock for RawRwLock<RECURSIVE>`,
    //   `pub type RwLock<T> = lock_api::RwLock<RawRwLock, T>;`
    // - `app` (workspace, depends on `pl`): `vfs: Arc<RwLock<(Vfs, u32)>>` -> `self.vfs.read().0.exists()`
    //   plus fn-local `use ext_trait::Extra;` lazy resolution for probe & dot completion.
    let dir = TempDir::new("alias_ext_reaches_guard");
    let lock_api_dir = dir.path.join("ext_lock_api");
    let pl_dir = dir.path.join("ext_pl");
    let app_dir = dir.path.join("app");
    fs::create_dir_all(lock_api_dir.join("src")).unwrap();
    fs::create_dir_all(pl_dir.join("src")).unwrap();
    fs::create_dir_all(app_dir.join("src")).unwrap();

    fs::write(
        lock_api_dir.join("Cargo.toml"),
        "[package]\nname = \"lock_api\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    fs::write(
        lock_api_dir.join("src/lib.rs"),
        r#"pub unsafe trait RawRwLock {}
pub struct RwLock<R, T: ?Sized> { _r: R, _t: T }
pub struct RwLockReadGuard<'a, R: RawRwLock, T: ?Sized>(&'a R, &'a T);
impl<R: RawRwLock, T: ?Sized> RwLock<R, T> {
    pub fn read(&self) -> RwLockReadGuard<'_, R, T> { loop {} }
}
"#,
    )
    .unwrap();

    fs::write(
        pl_dir.join("Cargo.toml"),
        format!(
            "[package]\nname = \"pl\"\nversion = \"0.1.0\"\nedition = \"2024\"\n[dependencies]\nlock_api = {{ path = {:?} }}\n",
            lock_api_dir.to_string_lossy()
        ),
    )
    .unwrap();
    fs::write(
        pl_dir.join("src/lib.rs"),
        r#"pub struct RawRwLock<const RECURSIVE: bool = false>;
unsafe impl<const RECURSIVE: bool> lock_api::RawRwLock for RawRwLock<RECURSIVE> {}
pub type RwLock<T> = lock_api::RwLock<RawRwLock, T>;
"#,
    )
    .unwrap();

    fs::write(
        app_dir.join("Cargo.toml"),
        format!(
            "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2024\"\n[dependencies]\npl = {{ path = {:?} }}\n",
            pl_dir.to_string_lossy()
        ),
    )
    .unwrap();
    let app_lib = app_dir.join("src/lib.rs");
    let app_src = r#"use pl::RwLock;
pub struct Arc<T>(T);
pub struct ChangedFile;
impl ChangedFile {
    pub fn is_live(&self) -> bool { true }
}
pub struct IntoValues<K, V>(K, V);
pub struct IndexMap<K, V>(K, V);
impl<K, V> IndexMap<K, V> {
    pub fn into_values(self) -> IntoValues<K, V> { IntoValues(self.0, self.1) }
}
pub struct Vfs;
impl Vfs {
    pub fn exists(&self, id: u32) -> bool { id > 0 }
    pub fn take_changes(&self) -> IndexMap<u32, ChangedFile> { loop {} }
}
pub mod ext_trait {
    pub trait Extra {
        fn extra_op(&self) -> u32;
    }
    impl Extra for crate::Vfs {
        fn extra_op(&self) -> u32 { 1 }
    }
}
pub struct State {
    vfs: Arc<RwLock<(Vfs, u32)>>,
}
impl State {
    pub fn file_exists(&self, id: u32) -> bool {
        self.vfs.read().0.exists(id)
    }
    pub fn process_changes(&self) -> bool {
        let guard = self.vfs.read();
        let changes = guard.0.take_changes();
        for file in changes.into_values() {
            if !file.is_live() {
                return false;
            }
        }
        true
    }
    pub fn fn_local_trait(&self, v: &Vfs) -> u32 {
        use crate::ext_trait::Extra;
        v.extra_op()
    }
}
pub fn ping() {}
pub fn caller_with_string_noise(x: u32) {
    let _ = "pub fn fake() {} #[cfg(windows)]";
    if x != 0 {
        ping();
    }
}
"#;
    fs::write(&app_lib, app_src).unwrap();

    let world_p = app_dir.join(".rsym").join("world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: app_dir.join("Cargo.toml"),
        world_path: world_p.clone(),
        shards_dir: dir.path.join("shards"),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world_p).unwrap();

    // 1. External-to-external `crate_reaches`: `pl` depends on `lock_api`.
    let world = engine.world();
    let lock_api_cid = world
        .crates()
        .iter()
        .find(|c| world.str_at(c.name_off) == "lock_api")
        .unwrap()
        .crate_id;
    let pl_cid = world
        .crates()
        .iter()
        .find(|c| world.str_at(c.name_off) == "pl")
        .unwrap()
        .crate_id;
    assert_eq!(world.crates()[lock_api_cid as usize].is_workspace, 0);
    assert_eq!(world.crates()[pl_cid as usize].is_workspace, 0);
    assert!(
        world.crate_reaches(lock_api_cid, pl_cid),
        "external crate `pl` must reach its external dependency `lock_api`"
    );
    assert!(
        !world.crate_reaches(pl_cid, lock_api_cid),
        "`lock_api` must NOT reach dependent `pl`"
    );

    // 2. `self.vfs.read()` resolves through `Arc` + generic `TypeAlias` `pl::RwLock<T>` +
    //    `alias_origin`-proved `RawRwLock: lock_api::RawRwLock` bound to `lock_api::RwLock::read`!
    let off_read = app_src.find("self.vfs.read()").unwrap() as u32 + 9;
    let read_defs = engine.goto_def_at_offset(&app_lib, off_read, None).unwrap();
    assert_eq!(read_defs.len(), 1, "read() defs: {read_defs:?}");
    assert_eq!(read_defs[0].name, "read");
    assert_eq!(read_defs[0].crate_name, "lock_api");

    // 3. `self.vfs.read().0.exists(id)` derefs 2-arg `RwLockReadGuard<RawRwLock, (Vfs, u32)>`
    //    -> tuple `.0` -> `Vfs::exists`!
    let off_exists = app_src.find(".exists(id)").unwrap() as u32 + 1;
    let exists_defs = engine
        .goto_def_at_offset(&app_lib, off_exists, None)
        .unwrap();
    assert_eq!(exists_defs.len(), 1, "exists() defs: {exists_defs:?}");
    assert_eq!(exists_defs[0].name, "exists");

    // 4. Reverse `find_refs` on `Vfs::exists` finds the call site cleanly with zero `incomplete`!
    let off_exists_def = app_src.find("pub fn exists(").unwrap() as u32 + 7;
    let refs = engine
        .find_refs_at_offset(&app_lib, off_exists_def, None, 100)
        .unwrap();
    assert_eq!(refs.hits.len(), 1, "Vfs::exists refs: {refs:?}");
    assert!(
        refs.incomplete.is_empty(),
        "Vfs::exists refs must have empty incomplete: {:?}",
        refs.incomplete
    );

    // 5. Dot completion on `self.vfs.` discovers `read` via generic `TypeAlias` expansion!
    let dot_vfs = app_src.find("self.vfs.read()").unwrap() as u32 + 9;
    let comp_vfs = engine
        .complete_with_overlay_cancel(&app_lib, dot_vfs, None, None, 50, None)
        .unwrap();
    assert!(
        comp_vfs.items.iter().any(|i| i.label == "read"),
        "self.vfs. completion missing `read`: {:?}",
        comp_vfs
            .items
            .iter()
            .map(|i| i.label.as_str())
            .collect::<Vec<_>>()
    );

    // 6. Lazy fn-local `use crate::ext_trait::Extra;` works for BOTH `goto_def` AND dot completion!
    let off_extra = app_src.find("v.extra_op()").unwrap() as u32 + 2;
    let extra_defs = engine
        .goto_def_at_offset(&app_lib, off_extra, None)
        .unwrap();
    assert_eq!(extra_defs.len(), 1, "extra_op() defs: {extra_defs:?}");
    assert_eq!(extra_defs[0].name, "extra_op");
    let comp_extra = engine
        .complete_with_overlay_cancel(&app_lib, off_extra, None, None, 50, None)
        .unwrap();
    assert!(
        comp_extra.items.iter().any(|i| i.label == "extra_op"),
        "v. completion missing fn-local trait `extra_op`: {:?}",
        comp_extra
            .items
            .iter()
            .map(|i| i.label.as_str())
            .collect::<Vec<_>>()
    );

    // 7. `for file in changes.into_values()` infers `file: ChangedFile` from `IntoValues<K, V>`
    //    and reverse `find_refs` on `ChangedFile::is_live` finds the call site cleanly!
    let off_live_call = app_src.find("file.is_live()").unwrap() as u32 + 5;
    let live_defs = engine
        .goto_def_at_offset(&app_lib, off_live_call, None)
        .unwrap();
    assert_eq!(live_defs.len(), 1, "is_live() defs: {live_defs:?}");
    assert_eq!(live_defs[0].name, "is_live");
    let off_live_def = app_src.find("pub fn is_live(").unwrap() as u32 + 7;
    let live_refs = engine
        .find_refs_at_offset(&app_lib, off_live_def, None, 100)
        .unwrap();
    assert_eq!(
        live_refs.hits.len(),
        1,
        "ChangedFile::is_live refs: {live_refs:?}"
    );
    assert!(live_refs.incomplete.is_empty());

    // 8. Incoming calls fast-path handles `!=` and `"pub fn ... #[cfg(...)]"` inside strings cleanly.
    let off_ping = app_src.find("pub fn ping()").unwrap() as u32 + 7;
    let inc_ping = engine.incoming_calls(&app_lib, off_ping, 100).unwrap();
    let ping_callers: Vec<&str> = inc_ping.iter().map(|c| c.caller.name.as_str()).collect();
    assert_eq!(ping_callers, vec!["caller_with_string_noise"]);
}

#[test]
fn dirty_overlay_cfg_filtering_for_completion_and_methods() {
    let tmp = TempDir::new("dirty-overlay-cfg-completion");
    let ws = tmp.path.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"cfg_comp\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    let lib_rs = ws.join("src/lib.rs");
    fs::write(&lib_rs, "pub struct Device { pub common: u32 }\n").unwrap();

    let world = tmp.path.join("world.ridx");
    let shards = tmp.path.join("shards");
    rsym_index::index_workspace(&rsym_index::IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world.clone(),
        shards_dir: shards,
        include_std: false,
        allow_proc_macros: false,
        cargo_cfg: rsym_index::CargoConfig::default(),
        threads: 2,
    })
    .unwrap();

    let engine = NavEngine::open(&world).unwrap();
    engine.set_world_cfg(
        rsym_cfg::CfgOptions::target_fallback("aarch64-apple-darwin"),
        Vec::new(),
    );

    let dirty_src = r#"pub trait ArchTrait {
    fn arch_trait_op(&self);
}

pub struct Device {
    pub common: u32,
    #[cfg(target_arch = "x86_64")]
    pub x86_field: u32,
    #[cfg(target_arch = "aarch64")]
    pub arm_field: u32,
}

pub enum ArchKind {
    Common,
    #[cfg(target_arch = "x86_64")]
    X86Only,
    #[cfg(target_arch = "aarch64")]
    ArmOnly,
}

impl Device {
    pub fn common_method(&self) {}
    pub fn common_assoc() {}
    #[cfg(target_arch = "x86_64")]
    pub fn x86_method(&self) {}
    #[cfg(target_arch = "aarch64")]
    pub fn arm_method(&self) {}
}

#[cfg(target_arch = "x86_64")]
impl Device {
    pub fn x86_impl_method(&self) {}
    pub fn x86_impl_assoc() {}
}

#[cfg(target_arch = "x86_64")]
impl ArchTrait for Device {
    fn arch_trait_op(&self) {}
}

pub fn probe_sites(d: &Device) {
    d.;
    let _ = Device::;
    let _ = ArchKind::;
    let _ = Device {  };
}
"#;
    let mut ov = rsym_resolve::DirtyOverlay::new();
    let of = engine
        .parse_overlay_file(&lib_rs, std::sync::Arc::from(dirty_src))
        .unwrap();
    ov.insert(of);

    let dot_off = dirty_src.find("d.;").unwrap() as u32 + 2;
    let dev_path_off = dirty_src.find("Device::;").unwrap() as u32 + 8;
    let enum_path_off = dirty_src.find("ArchKind::;").unwrap() as u32 + 10;
    let rec_off = dirty_src.find("Device {  }").unwrap() as u32 + 9;

    let labels = |off: u32| -> Vec<String> {
        engine
            .complete_with_overlay_cancel(&lib_rs, off, Some(dirty_src), Some(&ov), 100, None)
            .unwrap()
            .items
            .into_iter()
            .map(|c| c.label)
            .collect()
    };

    // Under aarch64 target: aarch64 members appear; x86_64 fields, methods, cfg-impls, trait-impls, and variants are excluded!
    let dot_arm = labels(dot_off);
    assert!(
        dot_arm.contains(&"common".to_owned()),
        "dot_arm={dot_arm:?}"
    );
    assert!(
        dot_arm.contains(&"arm_field".to_owned()),
        "dot_arm={dot_arm:?}"
    );
    assert!(
        dot_arm.contains(&"common_method".to_owned()),
        "dot_arm={dot_arm:?}"
    );
    assert!(
        dot_arm.contains(&"arm_method".to_owned()),
        "dot_arm={dot_arm:?}"
    );
    assert!(
        !dot_arm.contains(&"x86_field".to_owned()),
        "inactive x86_field leaked: {dot_arm:?}"
    );
    assert!(
        !dot_arm.contains(&"x86_method".to_owned()),
        "inactive x86_method leaked: {dot_arm:?}"
    );
    assert!(
        !dot_arm.contains(&"x86_impl_method".to_owned()),
        "inactive x86_impl_method leaked: {dot_arm:?}"
    );
    assert!(
        !dot_arm.contains(&"arch_trait_op".to_owned()),
        "inactive trait impl leaked: {dot_arm:?}"
    );

    let assoc_arm = labels(dev_path_off);
    assert!(
        assoc_arm.contains(&"common_assoc".to_owned()),
        "assoc_arm={assoc_arm:?}"
    );
    assert!(
        !assoc_arm.contains(&"x86_impl_assoc".to_owned()),
        "inactive x86_impl_assoc leaked: {assoc_arm:?}"
    );
    assert!(
        !assoc_arm.contains(&"arch_trait_op".to_owned()),
        "inactive trait assoc leaked: {assoc_arm:?}"
    );

    let enum_arm = labels(enum_path_off);
    assert!(
        enum_arm.contains(&"Common".to_owned()),
        "enum_arm={enum_arm:?}"
    );
    assert!(
        enum_arm.contains(&"ArmOnly".to_owned()),
        "enum_arm={enum_arm:?}"
    );
    assert!(
        !enum_arm.contains(&"X86Only".to_owned()),
        "inactive X86Only leaked: {enum_arm:?}"
    );

    let rec_arm = labels(rec_off);
    assert!(
        rec_arm.contains(&"arm_field".to_owned()),
        "rec_arm={rec_arm:?}"
    );
    assert!(
        !rec_arm.contains(&"x86_field".to_owned()),
        "inactive x86_field leaked in record literal: {rec_arm:?}"
    );

    // Flip WorldCfgTable to x86_64: x86_64 members now appear and aarch64 members are filtered out!
    engine.set_world_cfg(
        rsym_cfg::CfgOptions::target_fallback("x86_64-unknown-linux-gnu"),
        Vec::new(),
    );
    let dot_x86 = labels(dot_off);
    assert!(
        dot_x86.contains(&"x86_field".to_owned()),
        "dot_x86={dot_x86:?}"
    );
    assert!(
        dot_x86.contains(&"x86_method".to_owned()),
        "dot_x86={dot_x86:?}"
    );
    assert!(
        dot_x86.contains(&"x86_impl_method".to_owned()),
        "dot_x86={dot_x86:?}"
    );
    assert!(
        dot_x86.contains(&"arch_trait_op".to_owned()),
        "dot_x86={dot_x86:?}"
    );
    assert!(
        !dot_x86.contains(&"arm_field".to_owned()),
        "inactive arm_field leaked: {dot_x86:?}"
    );
    assert!(
        !dot_x86.contains(&"arm_method".to_owned()),
        "inactive arm_method leaked: {dot_x86:?}"
    );
}

#[test]
fn deep_cross_crate_reexport_chain_resolves_exact_hover() {
    // Mirrors `clap -> clap_builder -> parser -> matches -> arg_matches -> ArgMatches`
    // alongside shallower `builder -> arg -> Arg` / `action -> ArgAction` / `command -> Command`.
    let tmp = TempDir::new("deep-reexport-clap");
    let ws = tmp.path.join("ws");
    let builder_dir = ws.join("fake_clap_builder");
    let facade_dir = ws.join("fake_clap");
    let app_dir = ws.join("app");
    fs::create_dir_all(builder_dir.join("src/builder")).unwrap();
    fs::create_dir_all(builder_dir.join("src/parser/matches")).unwrap();
    fs::create_dir_all(facade_dir.join("src")).unwrap();
    fs::create_dir_all(app_dir.join("src")).unwrap();

    fs::write(
        ws.join("Cargo.toml"),
        "[workspace]\nmembers = [\"fake_clap_builder\", \"fake_clap\", \"app\"]\nresolver = \"2\"\n",
    )
    .unwrap();
    fs::write(
        builder_dir.join("Cargo.toml"),
        "[package]\nname = \"fake_clap_builder\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    fs::write(
        builder_dir.join("src/lib.rs"),
        r#"pub use crate::builder::{Arg, ArgAction, ArgGroup, Command};
pub use crate::parser::ArgMatches;
pub mod builder;
pub mod parser;
"#,
    )
    .unwrap();
    fs::write(
        builder_dir.join("src/builder/mod.rs"),
        r#"mod action;
mod arg;
mod arg_group;
mod command;
pub use action::ArgAction;
pub use arg::Arg;
pub use arg_group::ArgGroup;
pub use command::Command;
"#,
    )
    .unwrap();
    fs::write(
        builder_dir.join("src/builder/action.rs"),
        "/// Action doc.\npub enum ArgAction { Set }\n",
    )
    .unwrap();
    fs::write(
        builder_dir.join("src/builder/arg.rs"),
        "/// Arg doc.\npub struct Arg;\n",
    )
    .unwrap();
    fs::write(
        builder_dir.join("src/builder/arg_group.rs"),
        "/// ArgGroup doc.\npub struct ArgGroup;\n",
    )
    .unwrap();
    fs::write(
        builder_dir.join("src/builder/command.rs"),
        "/// Command doc.\npub struct Command;\n",
    )
    .unwrap();
    fs::write(
        builder_dir.join("src/parser/mod.rs"),
        "mod matches;\npub use self::matches::ArgMatches;\n",
    )
    .unwrap();
    fs::write(
        builder_dir.join("src/parser/matches/mod.rs"),
        "mod arg_matches;\npub use arg_matches::ArgMatches;\n",
    )
    .unwrap();
    fs::write(
        builder_dir.join("src/parser/matches/arg_matches.rs"),
        "/// Parsed CLI argument matches.\npub struct ArgMatches;\n",
    )
    .unwrap();

    fs::write(
        facade_dir.join("Cargo.toml"),
        "[package]\nname = \"fake_clap\"\nversion = \"0.1.0\"\nedition = \"2024\"\n[dependencies]\nfake_clap_builder = { path = \"../fake_clap_builder\" }\n",
    )
    .unwrap();
    fs::write(
        facade_dir.join("src/lib.rs"),
        "pub use fake_clap_builder::*;\n",
    )
    .unwrap();

    fs::write(
        app_dir.join("Cargo.toml"),
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2024\"\n[dependencies]\nfake_clap = { path = \"../fake_clap\" }\n",
    )
    .unwrap();
    let app_lib = app_dir.join("src/lib.rs");
    let app_src = r#"use fake_clap::{Arg, ArgAction, ArgGroup, ArgMatches, Command};

pub struct LocalOnly;

pub fn parse(_a: Arg, _act: ArgAction, _g: ArgGroup, _m: ArgMatches, _c: Command) {}

pub fn repeated_inlay(a: ArgMatches, b: ArgMatches, c: ArgMatches) {
    let x1 = a;
    let x2 = b;
    let x3 = c;
    let _missing = LocalOnly::no_such_assoc();
    let _ = (x1, x2, x3);
}
"#;
    fs::write(&app_lib, app_src).unwrap();

    let world = tmp.path.join("world.ridx");
    let shards = tmp.path.join("shards");
    rsym_index::index_workspace(&rsym_index::IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world.clone(),
        shards_dir: shards,
        include_std: false,
        allow_proc_macros: false,
        cargo_cfg: rsym_index::CargoConfig::default(),
        threads: 2,
    })
    .unwrap();

    let engine = NavEngine::open(&world).unwrap();
    for (sym, expected_doc) in [
        ("Arg,", "Arg doc."),
        ("ArgAction,", "Action doc."),
        ("ArgGroup,", "ArgGroup doc."),
        ("ArgMatches,", "Parsed CLI argument matches."),
        ("Command}", "Command doc."),
    ] {
        let clean = sym.trim_end_matches([',', '}']);
        let off = app_src.find(sym).unwrap() as u32 + 1;
        engine.reset_deep_retry_stats();
        let hov = engine
            .hover_with_overlay(&app_lib, off, None, None)
            .unwrap()
            .unwrap_or_else(|| {
                panic!("Hover for `{clean}` must NOT be empty (must resolve Exact)")
            });
        let st = engine.deep_retry_stats();
        if clean == "ArgMatches" {
            assert!(
                st.attempts >= 1
                    && st.successes >= 1
                    && st.extra_steps > 0
                    && st.extra_steps <= 500,
                "deep cross-crate `ArgMatches` must record bounded retry stats: {st:?}"
            );
        } else {
            assert_eq!(
                st.attempts, 0,
                "shallow `{clean}` must not trigger deep retry: {st:?}"
            );
        }
        assert_eq!(hov.def.name, clean);
        assert!(
            hov.doc.as_deref().is_some_and(|d| d.contains(expected_doc)),
            "Hover doc mismatch for `{clean}`: {:?}",
            hov.doc
        );
        // Also verify `resolve_position_target` reports `Exact` (never `Fallback`)!
        let pos_res = engine
            .resolve_position_target(&app_lib, 1, off + 1)
            .unwrap();
        assert_eq!(
            pos_res.confidence,
            Some(rsym_resolve::ResolutionConfidence::Exact),
            "`{clean}` must resolve Exact, got {pos_res:?}"
        );
    }

    // Also verify usage position in function signature `_m: ArgMatches`!
    let usage_off = app_src.find("_m: ArgMatches").unwrap() as u32 + 4;
    let hov_usage = engine
        .hover_with_overlay(&app_lib, usage_off, None, None)
        .unwrap()
        .expect("Hover on `ArgMatches` in fn parameter type must succeed");
    assert_eq!(hov_usage.def.name, "ArgMatches");

    // Failed local associated-item lookup (`LocalOnly::no_such_assoc`) must NOT trigger deep retry.
    engine.reset_deep_retry_stats();
    let missing_off = app_src.find("no_such_assoc").unwrap() as u32 + 1;
    let _ = engine
        .hover_with_overlay(&app_lib, missing_off, None, None)
        .unwrap();
    let missing_st = engine.deep_retry_stats();
    assert_eq!(
        missing_st.attempts, 0,
        "missing local assoc lookup must not trigger deep cross-crate retry: {missing_st:?}"
    );

    // Repeated references to `ArgMatches` inside one viewport `inlay_hints` request must be
    // deduplicated by the request-scoped `Tier2Session` cache (at most 1 retry, not 3+).
    engine.reset_deep_retry_stats();
    let fn_start = app_src.find("pub fn repeated_inlay").unwrap() as u32;
    let fn_end = app_src.len() as u32;
    let hints = engine
        .inlay_hints_for_range(&app_lib, fn_start, fn_end, None)
        .unwrap();
    assert!(
        hints.iter().any(|h| h.label.contains("ArgMatches")),
        "inlay hints should infer ArgMatches locals: {hints:?}"
    );
    let inlay_st = engine.deep_retry_stats();
    assert!(
        inlay_st.attempts <= 1,
        "request-scoped path cache must prevent repeated deep retries inside one inlay_hints request: {inlay_st:?}"
    );
}

#[test]
fn dirty_overlay_parent_module_cfg_inheritance_filters_completion_methods_and_impls() {
    let tmp = TempDir::new("dirty-parent-mod-cfg");
    let ws = tmp.path.join("ws");
    fs::create_dir_all(ws.join("src/parent")).unwrap();

    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"parent_cfg_ws\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[features]\nextra = []\n",
    )
    .unwrap();

    let lib_rs = ws.join("src/lib.rs");
    let ext_rs = ws.join("src/ext.rs");
    let parent_rs = ws.join("src/parent.rs");
    let child_rs = ws.join("src/parent/child.rs");

    let disk_lib = r#"#[cfg(feature = "extra")]
mod ext;

#[cfg(feature = "extra")]
mod parent;

pub struct Device;

impl Device {
    pub fn run(&self) {}
}

pub fn check(d: &Device) {
    d.run();
}
"#;
    let disk_ext = r#"impl crate::Device {
    pub fn hidden_method(&self) {}
}
"#;
    let disk_parent = "pub mod child;\n";
    let disk_child = r#"impl crate::Device {
    pub fn deep_hidden(&self) {}
}
"#;
    fs::write(&lib_rs, disk_lib).unwrap();
    fs::write(&ext_rs, disk_ext).unwrap();
    fs::write(&parent_rs, disk_parent).unwrap();
    fs::write(&child_rs, disk_child).unwrap();

    // 1. Index WITHOUT `extra` feature enabled.
    let world_off = tmp.path.join("off/world.ridx");
    let shards = tmp.path.join("shards");
    rsym_index::index_workspace(&rsym_index::IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_off.clone(),
        shards_dir: shards.clone(),
        include_std: false,
        allow_proc_macros: false,
        cargo_cfg: rsym_index::CargoConfig::default(),
        threads: 2,
    })
    .unwrap();
    let engine_off = NavEngine::open(&world_off).unwrap();
    if let Some(vp) = rsym_index::read_verified_world_plan_for_sig(
        &world_off,
        rsym_store::world_file_sig(&world_off).unwrap(),
    ) {
        let base = vp
            .host_cfg_raw
            .as_deref()
            .map(rsym_cfg::CfgOptions::from_rustc_print_cfg)
            .unwrap_or_else(rsym_cfg::CfgOptions::host_fallback);
        engine_off.set_world_cfg(base, vp.ws_crate_features);
    }

    // Case A: BOTH `lib.rs` AND `ext.rs` (+ grandchild `parent/child.rs`) have unsaved edits while
    // `extra` is disabled (`parent.rs` stays clean to test multi-hop dirty-grandparent inheritance!).
    let dirty_lib_dot = r#"#[cfg(feature = "extra")]
mod ext;

#[cfg(feature = "extra")]
mod parent;

pub struct Device;

impl Device {
    pub fn run(&self) {}
}

pub fn check(d: &Device) {
    d.
}

pub fn probe_path() {
    Device::
}

pub fn probe_call(d: &Device) {
    d.hidden_method();
}
"#;
    let dirty_ext = r#"impl crate::Device {
    pub fn hidden_method(&self) {}
    pub fn newly_typed_hidden(&self) {}
}
"#;
    let dirty_child = r#"impl crate::Device {
    pub fn deep_hidden(&self) {}
    pub fn newly_typed_deep_hidden(&self) {}
}
"#;
    let mut ov = DirtyOverlay::new();
    ov.insert(
        engine_off
            .parse_overlay_file(&lib_rs, std::sync::Arc::from(dirty_lib_dot))
            .unwrap(),
    );
    ov.insert(
        engine_off
            .parse_overlay_file(&ext_rs, std::sync::Arc::from(dirty_ext))
            .unwrap(),
    );
    ov.insert(
        engine_off
            .parse_overlay_file(&child_rs, std::sync::Arc::from(dirty_child))
            .unwrap(),
    );

    let dot_off = dirty_lib_dot.find("d.\n").unwrap() as u32 + 2;
    let dot_res = engine_off
        .complete_with_overlay_cancel(&lib_rs, dot_off, Some(dirty_lib_dot), Some(&ov), 50, None)
        .unwrap();
    let dot_labels: Vec<&str> = dot_res.items.iter().map(|i| i.label.as_str()).collect();
    assert!(
        dot_labels.contains(&"run"),
        "active method `run` must appear in dot completion: {dot_labels:?}"
    );
    for forbidden in [
        "hidden_method",
        "newly_typed_hidden",
        "deep_hidden",
        "newly_typed_deep_hidden",
    ] {
        assert!(
            !dot_labels.contains(&forbidden),
            "inactive parent-mod method `{forbidden}` leaked into dot completion: {dot_labels:?}"
        );
    }

    // Path completion `Device::` must also exclude inactive parent-mod methods!
    let path_off = dirty_lib_dot.find("Device::\n").unwrap() as u32 + "Device::".len() as u32;
    let path_res = engine_off
        .complete_with_overlay_cancel(&lib_rs, path_off, Some(dirty_lib_dot), Some(&ov), 50, None)
        .unwrap();
    let path_labels: Vec<&str> = path_res.items.iter().map(|i| i.label.as_str()).collect();
    assert!(path_labels.contains(&"run"), "path labels: {path_labels:?}");
    assert!(
        !path_labels.contains(&"hidden_method") && !path_labels.contains(&"deep_hidden"),
        "inactive parent-mod methods leaked into path completion: {path_labels:?}"
    );

    // Hover on `d.hidden_method()` must NOT resolve to the cfg-inactive submodule method!
    let call_off = dirty_lib_dot.find("d.hidden_method()").unwrap() as u32 + 3;
    let hov_hidden = engine_off
        .hover_with_overlay(&lib_rs, call_off, Some(dirty_lib_dot), Some(&ov))
        .unwrap();
    assert!(
        hov_hidden.is_none(),
        "hover on inactive parent-mod method must be None, got {hov_hidden:?}"
    );

    // Case B: User edits `lib.rs` to REMOVE `#[cfg(feature = "extra")]` on `mod ext;`:
    // `newly_typed_hidden` must immediately appear!
    let dirty_lib_enabled =
        dirty_lib_dot.replace("#[cfg(feature = \"extra\")]\nmod ext;", "mod ext;");
    let mut ov_enabled = DirtyOverlay::new();
    ov_enabled.insert(
        engine_off
            .parse_overlay_file(&lib_rs, std::sync::Arc::from(dirty_lib_enabled.as_str()))
            .unwrap(),
    );
    ov_enabled.insert(
        engine_off
            .parse_overlay_file(&ext_rs, std::sync::Arc::from(dirty_ext))
            .unwrap(),
    );
    let dot_off_en = dirty_lib_enabled.find("d.\n").unwrap() as u32 + 2;
    let dot_en = engine_off
        .complete_with_overlay_cancel(
            &lib_rs,
            dot_off_en,
            Some(&dirty_lib_enabled),
            Some(&ov_enabled),
            50,
            None,
        )
        .unwrap();
    let dot_en_labels: Vec<&str> = dot_en.items.iter().map(|i| i.label.as_str()).collect();
    assert!(
        dot_en_labels.contains(&"run") && dot_en_labels.contains(&"newly_typed_hidden"),
        "un-gated dirty mod ext must expose methods immediately: {dot_en_labels:?}"
    );

    // Case C: Index WITH `extra` enabled; both files dirty -> `hidden_method` MUST appear!
    // AND if `lib.rs` is edited to gate `mod ext;` with `#[cfg(feature = "never")]` while `ext.rs`
    // stays CLEAN on disk, `hidden_method` MUST disappear!
    let world_on = tmp.path.join("on/world.ridx");
    let mut cfg_on = rsym_index::CargoConfig::default();
    cfg_on.features.push("extra".to_owned());
    rsym_index::index_workspace(&rsym_index::IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_on.clone(),
        shards_dir: shards,
        include_std: false,
        allow_proc_macros: false,
        cargo_cfg: cfg_on,
        threads: 2,
    })
    .unwrap();
    let engine_on = NavEngine::open(&world_on).unwrap();
    if let Some(vp) = rsym_index::read_verified_world_plan_for_sig(
        &world_on,
        rsym_store::world_file_sig(&world_on).unwrap(),
    ) {
        let base = vp
            .host_cfg_raw
            .as_deref()
            .map(rsym_cfg::CfgOptions::from_rustc_print_cfg)
            .unwrap_or_else(rsym_cfg::CfgOptions::host_fallback);
        engine_on.set_world_cfg(base, vp.ws_crate_features);
    }

    let mut ov_on = DirtyOverlay::new();
    ov_on.insert(
        engine_on
            .parse_overlay_file(&lib_rs, std::sync::Arc::from(dirty_lib_dot))
            .unwrap(),
    );
    ov_on.insert(
        engine_on
            .parse_overlay_file(&ext_rs, std::sync::Arc::from(dirty_ext))
            .unwrap(),
    );
    let dot_on = engine_on
        .complete_with_overlay_cancel(
            &lib_rs,
            dot_off,
            Some(dirty_lib_dot),
            Some(&ov_on),
            50,
            None,
        )
        .unwrap();
    let dot_on_labels: Vec<&str> = dot_on.items.iter().map(|i| i.label.as_str()).collect();
    assert!(
        dot_on_labels.contains(&"run") && dot_on_labels.contains(&"newly_typed_hidden"),
        "when feature `extra` is active, dirty ext.rs methods must appear: {dot_on_labels:?}"
    );

    // Dirty `lib.rs` gates `mod ext;` with `#[cfg(feature = "never")]`, while `ext.rs` is CLEAN on disk!
    let dirty_lib_gated_clean_child = dirty_lib_dot.replace(
        "#[cfg(feature = \"extra\")]\nmod ext;",
        "#[cfg(feature = \"never\")]\nmod ext;",
    );
    let mut ov_gated = DirtyOverlay::new();
    ov_gated.insert(
        engine_on
            .parse_overlay_file(
                &lib_rs,
                std::sync::Arc::from(dirty_lib_gated_clean_child.as_str()),
            )
            .unwrap(),
    );
    let dot_off_g = dirty_lib_gated_clean_child.find("d.\n").unwrap() as u32 + 2;
    let dot_gated = engine_on
        .complete_with_overlay_cancel(
            &lib_rs,
            dot_off_g,
            Some(&dirty_lib_gated_clean_child),
            Some(&ov_gated),
            50,
            None,
        )
        .unwrap();
    let dot_gated_labels: Vec<&str> = dot_gated.items.iter().map(|i| i.label.as_str()).collect();
    assert!(
        dot_gated_labels.contains(&"run") && !dot_gated_labels.contains(&"hidden_method"),
        "dirty lib.rs gating clean ext.rs must hide ext.rs shard methods: {dot_gated_labels:?}"
    );
}

#[test]
fn completion_param_cfg_rwlock_guard_weak_containers_closures_deref_fuzzy_and_postfix() {
    let dir = TempDir::new("completion-round2");
    let ws = dir.path.join("ws");
    let dep_dir = ws.join("dep");
    let decoy_dir = ws.join("decoy");
    let app_dir = ws.join("app");
    fs::create_dir_all(dep_dir.join("src/os")).unwrap();
    fs::create_dir_all(decoy_dir.join("src")).unwrap();
    fs::create_dir_all(app_dir.join("src")).unwrap();

    fs::write(
        ws.join("Cargo.toml"),
        "[workspace]\nmembers = [\"dep\", \"decoy\", \"app\"]\nresolver = \"2\"\n",
    )
    .unwrap();
    fs::write(
        decoy_dir.join("Cargo.toml"),
        "[package]\nname = \"decoy\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    fs::write(
        decoy_dir.join("src/lib.rs"),
        "pub struct Buffer;\nimpl Buffer { pub fn decoy_only(&self) {} }\n",
    )
    .unwrap();

    fs::write(
        dep_dir.join("Cargo.toml"),
        "[package]\nname = \"dep\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    fs::write(
        dep_dir.join("src/lib.rs"),
        r#"pub trait Deref {
    type Target: ?Sized;
    fn deref(&self) -> &Self::Target;
}
pub trait Send {}
pub trait Eq {}
pub trait Hash {}
pub trait BuildHasher {}
pub trait Fn<Args> { type Output; }

pub struct Vec<T>(T);
impl<T> Vec<T> {
    pub fn push(&mut self, _v: T) {}
}
impl<T> [T] {
    pub fn split_at(&self, _mid: usize) -> (&[T], &[T]) { loop {} }
}
impl<T: Eq> Eq for Vec<T> {}
impl<T: Hash> Hash for Vec<T> {}

pub enum Option<T> { Some(T), None }
impl<T> Option<T> {
    pub fn unwrap(self) -> T { loop {} }
}
pub enum Result<T, E> { Ok(T), Err(E) }
impl<T, E> Result<T, E> {
    pub fn ok(self) -> Option<T> { Option::None }
    pub fn unwrap(self) -> T { loop {} }
    pub fn map<U, F: Fn(T) -> U>(self, _f: F) -> Result<U, E> { loop {} }
}

pub struct Buffer;
impl Buffer {
    pub fn clear(&mut self) {}
}

pub struct Metadata;
impl Metadata {
    pub fn modified(&self) -> u64 { 0 }
}

pub struct Stealer<T>(T);
impl<T> Stealer<T> {
    pub fn steal_batch_and_pop(&self) -> Option<T> { None }
}

pub struct PatternSet;
impl PatternSet {
    pub fn clear(&mut self) {}
}
pub struct Pool<T, F>(T, F);
pub struct PoolGuard<'a, T: Send, F: Fn() -> T>(&'a Pool<T, F>);
impl<T: Send, F: Fn() -> T> Pool<T, F> {
    pub fn get(&self) -> PoolGuard<'_, T, F> { loop {} }
}
impl<'a, T: Send, F: Fn() -> T> Deref for PoolGuard<'a, T, F> {
    type Target = T;
    fn deref(&self) -> &T { loop {} }
}

pub mod nonpoison {
    pub struct RwLock<T>(T);
    pub struct RwLockWriteGuard<'a, T>(&'a mut T);
    impl<T> RwLock<T> {
        pub fn write(&self) -> RwLockWriteGuard<'_, T> { loop {} }
    }
}
pub mod poison {
    pub struct RwLock<T>(T);
    pub struct RwLockWriteGuard<'a, T>(&'a mut T);
    pub type LockResult<Guard> = Result<Guard, ()>;
    impl<T> RwLock<T> {
        pub fn write(&self) -> LockResult<RwLockWriteGuard<'_, T>> { loop {} }
    }
    impl<'a, T> crate::Deref for RwLockWriteGuard<'a, T> {
        type Target = T;
        fn deref(&self) -> &T { loop {} }
    }
}
pub use crate::poison::{LockResult, RwLock, RwLockWriteGuard};

pub struct Weak<T>(T);
pub struct Arc<T>(T);
impl<T> Weak<T> {
    pub fn upgrade(&self) -> Option<Arc<T>> { None }
}
pub struct IgnoreInner;
impl IgnoreInner {
    pub fn inner_only(&self) {}
}

pub struct Hasher;
pub struct BuildHasherDefault<H>(H);
impl<H> BuildHasher for BuildHasherDefault<H> {}
pub struct HashMap<K, V, S = BuildHasherDefault<Hasher>>(K, V, S);
impl<K, V, S> HashMap<K, V, S> {
    pub fn default() -> Self { loop {} }
}
impl<K: Eq + Hash, V, S: BuildHasher> HashMap<K, V, S> {
    pub fn insert(&mut self, k: K, v: V) -> Option<V> { None }
    pub fn get(&self, k: &K) -> Option<&V> { None }
    pub fn get_mut(&mut self, k: &K) -> Option<&mut V> { None }
}
pub mod fnv {
    pub type HashMap<K, V> = crate::HashMap<K, V, crate::BuildHasherDefault<crate::Hasher>>;
}

pub struct Printer<W>(W);
impl<W> Printer<W> {
    pub fn get_mut(&mut self) -> &mut W { &mut self.0 }
}
pub struct SearchWorker<W>(Printer<W>);
impl<W> SearchWorker<W> {
    pub fn printer(&mut self) -> &mut Printer<W> { &mut self.0 }
}
pub fn make_worker() -> SearchWorker<Buffer> { loop {} }

pub mod os;
"#,
    )
    .unwrap();
    fs::write(
        dep_dir.join("src/os/mod.rs"),
        r#"cfg_select! {
    unix => {
        pub mod unix;
    }
    _ => {
        pub mod other;
    }
}
"#,
    )
    .unwrap();
    fs::write(
        dep_dir.join("src/os/unix.rs"),
        r#"pub trait MetadataExt {
    fn dev(&self) -> u64;
}
impl MetadataExt for crate::Metadata {
    fn dev(&self) -> u64 { 7 }
}
"#,
    )
    .unwrap();
    fs::write(
        dep_dir.join("src/os/other.rs"),
        "pub trait MetadataExt { fn other_dev(&self) -> u64; }\n",
    )
    .unwrap();

    fs::write(
        app_dir.join("Cargo.toml"),
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2024\"\n[dependencies]\ndep = { path = \"../dep\" }\ndecoy = { path = \"../decoy\" }\n",
    )
    .unwrap();
    let app_lib = app_dir.join("src/lib.rs");
    let app_src = r#"use dep::{HashMap, IgnoreInner, Metadata, Option, PatternSet, Pool, Result, RwLock, Stealer, Vec, Weak, fnv, make_worker};

pub struct HiArgs;
impl HiArgs {
    pub fn haystack_builder(&self) {}
    pub fn hay_plain(&self) {}
}

pub fn search_parallel(
    #[cfg(target_os = "never_os")] windows_only: bool,
    args: &HiArgs,
    mode: u32,
) -> bool {
    let _ = (args, mode);
    true
}

pub fn test_param_cfg(args: &HiArgs) {
    search_pa
    let _ = search_parallel(args, 1);
}

pub fn test_rwlock_and_weak(lock: &RwLock<HashMap<u8, Weak<IgnoreInner>>>) {
    let compiled = lock.write().unwrap();
    let _ = compiled.ge(&1u8);
    if let Some(weak) = compiled.get(&1u8) {
        let _ = weak.upg();
        let _ = weak.inner_o();
    }
}

pub fn test_container_and_chain(ext: Vec<u8>) {
    let mut exts = fnv::HashMap::default();
    exts.insert(ext.clone(), vec![]);
    exts.get_mut(&ext).unwrap().pu(1u32);

    let mut searcher = make_worker();
    searcher.printer().get_mut().cle();
}

pub fn test_pool_deref(patset_pool: &Pool<PatternSet, Box<dyn Fn() -> PatternSet>>) {
    let mut patset = patset_pool.get();
    patset.cle();
}

pub fn test_closures_iter_and_local_trait(
    stealers: &[Stealer<u32>],
    meta_res: Result<Metadata, ()>,
) {
    fn attach_timestamps(get: impl Fn(&dep::Metadata) -> u64) {
        let _ = get;
    }
    attach_timestamps(|md| md.mod());

    let (left, right) = stealers.split_at(1);
    let right = &right[1..];
    let _ = right.iter().chain(left.iter()).map(|s| s.steal_ba());

    #[cfg(unix)]
    {
        use dep::os::unix::MetadataExt;
        let _ = meta_res.map(|md| md.de());
    }
}

pub fn test_fuzzy_and_postfix(args: &HiArgs, res: Result<u32, ()>) {
    args.hsb();
    args.nonexistent_method_xyz();
    let _ = args.dbg;
    let _ = res.ok();
    let _ = (1 + args).dbg;
}
"#;
    fs::write(&app_lib, app_src).unwrap();

    let world_p = ws.join(".rsym").join("world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_p.clone(),
        shards_dir: dir.path.join("shards"),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world_p).unwrap();

    let complete_at = |needle: &str| {
        let off = (app_src.find(needle).unwrap() + needle.len()) as u32;
        engine
            .complete_with_overlay_cancel(&app_lib, off, None, None, 50, None)
            .unwrap()
    };

    // Inactive `#[cfg(target_os = "never_os")]` param stripped from completion snippet, detail, signatureHelp, hover
    let c31 = complete_at("    search_pa");
    let sp = c31
        .items
        .iter()
        .find(|i| i.label == "search_parallel")
        .expect("search_parallel candidate");
    assert_eq!(
        sp.insert_snippet.as_deref(),
        Some("search_parallel(${1:args}, ${2:mode})$0"),
        "inactive cfg param must be stripped and placeholders renumbered: {sp:?}"
    );
    assert!(
        !sp.label_detail
            .as_deref()
            .unwrap_or("")
            .contains("windows_only"),
        "detail leaked inactive cfg param: {sp:?}"
    );
    let sig_off =
        app_src.find("search_parallel(args").unwrap() as u32 + "search_parallel(".len() as u32;
    let sh = engine
        .signature_help_with_overlay(&app_lib, sig_off, None, None)
        .unwrap()
        .expect("signatureHelp");
    assert!(
        !sh.label.contains("windows_only") && sh.parameters.len() == 2,
        "signatureHelp must filter inactive cfg param: {sh:?}"
    );

    // `poison::RwLock::write` disambiguated from `nonpoison::RwLock`, deref'd to HashMap, `Weak::upgrade` without deref to `IgnoreInner`
    let c32a = complete_at("compiled.ge");
    assert_eq!(
        c32a.items.first().map(|i| i.label.as_str()),
        Some("get"),
        "compiled.ge must return get #1: {:?}",
        c32a.items.iter().map(|i| &i.label).collect::<Vec<_>>()
    );
    let c32b = complete_at("weak.upg");
    assert!(
        c32b.items.iter().any(|i| i.label == "upgrade"),
        "weak.upg must suggest Weak::upgrade: {:?}",
        c32b.items.iter().map(|i| &i.label).collect::<Vec<_>>()
    );
    let c32_no_deref = complete_at("weak.inner_o");
    assert!(
        !c32_no_deref.items.iter().any(|i| i.label == "inner_only"),
        "Weak<T> must NOT deref to T: {:?}",
        c32_no_deref
            .items
            .iter()
            .map(|i| &i.label)
            .collect::<Vec<_>>()
    );

    // `fnv::HashMap::default()` + `insert(vec![])` -> `push`; `SearchWorker<Buffer>::printer().get_mut()` -> `clear` (not `decoy_only`)
    let c33a = complete_at("exts.get_mut(&ext).unwrap().pu");
    assert_eq!(
        c33a.items.first().map(|i| i.label.as_str()),
        Some("push"),
        "exts.get_mut(&ext).unwrap().pu must suggest Vec::push #1: {:?}",
        c33a.items.iter().map(|i| &i.label).collect::<Vec<_>>()
    );
    let c33b = complete_at("searcher.printer().get_mut().cle");
    assert!(
        c33b.items.iter().any(|i| i.label == "clear")
            && !c33b.items.iter().any(|i| i.label == "decoy_only"),
        "searcher.printer().get_mut().cle must resolve dep::Buffer::clear, not decoy::Buffer: {:?}",
        c33b.items.iter().map(|i| &i.label).collect::<Vec<_>>()
    );

    // Nested local fn `impl Fn`, slice range + chain + map, `cfg_select!` + fn-local trait
    let c34a = complete_at("|md| md.mod");
    assert!(
        c34a.items.iter().any(|i| i.label == "modified"),
        "nested local fn closure param must infer Metadata: {:?}",
        c34a.items.iter().map(|i| &i.label).collect::<Vec<_>>()
    );
    let c34b = complete_at("s.steal_ba");
    assert!(
        c34b.items.iter().any(|i| i.label == "steal_batch_and_pop"),
        "&right[1..].iter().chain(left.iter()).map must propagate Stealer: {:?}",
        c34b.items.iter().map(|i| &i.label).collect::<Vec<_>>()
    );
    if cfg!(unix) {
        let c34c = complete_at("md.de");
        assert!(
            c34c.items.iter().any(|i| i.label == "dev"),
            "cfg_select! unix module + fn-local trait must suggest MetadataExt::dev: {:?}",
            c34c.items.iter().map(|i| &i.label).collect::<Vec<_>>()
        );
    }

    // Generic third-party Deref guard (`PoolGuard<'a, T: Send, F: Fn() -> T>`)
    let c35 = complete_at("patset.cle");
    assert!(
        c35.items.iter().any(|i| i.label == "clear"),
        "generic PoolGuard Deref must suggest PatternSet::clear: {:?}",
        c35.items.iter().map(|i| &i.label).collect::<Vec<_>>()
    );

    // Bounded fuzzy matching & nonexistent method strict cap
    let c37 = complete_at("args.hsb");
    assert_eq!(
        c37.items.first().map(|i| i.label.as_str()),
        Some("haystack_builder"),
        "args.hsb must fuzzy-match haystack_builder: {:?}",
        c37.items.iter().map(|i| &i.label).collect::<Vec<_>>()
    );
    let c37_none = complete_at("args.nonexistent_method_xyz");
    assert!(
        c37_none.items.is_empty(),
        "nonexistent query must return empty: {:?}",
        c37_none.items
    );

    // Static postfix templates (`args.dbg`), real method `ok` not shadowed
    let c38 = complete_at("let _ = args.dbg");
    let dbg = c38
        .items
        .iter()
        .find(|i| i.label == "dbg")
        .expect("args.dbg postfix candidate");
    let te = dbg.text_edit.as_ref().expect("postfix text_edit");
    assert_eq!(te.new_text, "dbg!(args)");
    assert_eq!(
        &app_src[te.byte_start as usize..te.byte_end as usize],
        "args.dbg"
    );
    let c38_ok = complete_at("let _ = res.ok");
    let ok_items: Vec<_> = c38_ok.items.iter().filter(|i| i.label == "ok").collect();
    assert!(
        ok_items.len() == 1 && ok_items[0].text_edit.is_none(),
        "real method `ok` must not be shadowed by postfix `ok`: {ok_items:?}"
    );
}

#[test]
fn completion_lazy_auto_import_resolve_and_conflict_guards() {
    let dir = TempDir::new("lazy-auto-import");
    let ws = dir.path.join("ws");
    let dep_dir = ws.join("ignore_like");
    let app_dir = ws.join("app");
    fs::create_dir_all(dep_dir.join("src")).unwrap();
    fs::create_dir_all(app_dir.join("src")).unwrap();

    fs::write(
        ws.join("Cargo.toml"),
        "[workspace]\nmembers = [\"ignore_like\", \"app\"]\nresolver = \"2\"\n",
    )
    .unwrap();
    fs::write(
        dep_dir.join("Cargo.toml"),
        "[package]\nname = \"ignore_like\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    fs::write(
        dep_dir.join("src/lib.rs"),
        "pub use crate::walk::WalkState;\nmod walk;\n",
    )
    .unwrap();
    let walk_rs = dep_dir.join("src/walk.rs");
    let walk_src = "pub enum WalkState { Continue, Quit }\n";
    fs::write(&walk_rs, walk_src).unwrap();

    fs::write(
        app_dir.join("Cargo.toml"),
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2024\"\n[dependencies]\nignore_like = { path = \"../ignore_like\" }\n",
    )
    .unwrap();
    let app_lib = app_dir.join("src/lib.rs");
    let disk_app = concat!(
        "/*! Doc header */\n\n",
        "use ignore_like::WalkState;\n\n",
        "mod sub;\n\n",
        "pub fn run() {\n",
        "    let _ = WalkState::Continue;\n",
        "}\n",
    );
    fs::write(&app_lib, disk_app).unwrap();
    fs::write(app_dir.join("src/sub.rs"), "pub struct SubHelper;\n").unwrap();

    let world_p = ws.join(".rsym").join("world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_p.clone(),
        shards_dir: dir.path.join("shards"),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world_p).unwrap();

    // Unsaved edit removes `use ignore_like::WalkState;` AND simultaneously edits `walk.rs`!
    let dirty_app = concat!(
        "/*! Doc header */\n\n",
        "mod sub;\n\n",
        "pub fn run() {\n",
        "    let _ = WalkSta::Continue;\n",
        "    let _ = SubHel;\n",
        "}\n",
    );
    let dirty_walk = "pub enum WalkState { Continue, Quit }\npub fn extra_edit() {}\n";
    let mut ov = DirtyOverlay::new();
    ov.insert(
        engine
            .parse_overlay_file(&app_lib, std::sync::Arc::from(dirty_app))
            .unwrap(),
    );
    ov.insert(
        engine
            .parse_overlay_file(&walk_rs, std::sync::Arc::from(dirty_walk))
            .unwrap(),
    );

    let off_ws = (dirty_app.find("WalkSta").unwrap() + "WalkSta".len()) as u32;
    let res = engine
        .complete_with_overlay_cancel(&app_lib, off_ws, Some(dirty_app), Some(&ov), 50, None)
        .unwrap();
    let ws_cand = res
        .items
        .iter()
        .find(|i| i.label == "WalkState")
        .expect("WalkState FST candidate");
    assert!(
        ws_cand.needs_import,
        "deleted import must mark WalkState as needs_import=true"
    );
    let gid = ws_cand.def_id.expect("WalkState def_id");
    let edit = engine
        .compute_auto_import_edit(&app_lib, gid, "WalkState", Some(dirty_app), Some(&ov))
        .expect("auto-import edit");
    assert_eq!(edit.new_text, "use ignore_like::WalkState;\n");
    assert_eq!(edit.insert_line, 2);

    // Same-crate unimported submodule symbol (`SubHelper` -> `use crate::sub::SubHelper;\n`).
    let off_sh = (dirty_app.find("SubHel").unwrap() + "SubHel".len()) as u32;
    let res_sh = engine
        .complete_with_overlay_cancel(&app_lib, off_sh, Some(dirty_app), Some(&ov), 50, None)
        .unwrap();
    let sh_cand = res_sh
        .items
        .iter()
        .find(|i| i.label == "SubHelper")
        .expect("SubHelper candidate");
    let sh_edit = engine
        .compute_auto_import_edit(
            &app_lib,
            sh_cand.def_id.unwrap(),
            "SubHelper",
            Some(dirty_app),
            Some(&ov),
        )
        .expect("same-crate auto-import");
    assert_eq!(sh_edit.new_text, "use crate::sub::SubHelper;\n");

    // Already imported or locally shadowed symbol must NOT emit an auto-import edit.
    assert!(
        engine
            .compute_auto_import_edit(&app_lib, gid, "WalkState", Some(disk_app), None)
            .is_none(),
        "already-imported WalkState must not emit duplicate auto-import"
    );
    let shadowed_app = format!("struct WalkState;\n{dirty_app}");
    let mut ov_shadow = DirtyOverlay::new();
    ov_shadow.insert(
        engine
            .parse_overlay_file(&app_lib, std::sync::Arc::from(shadowed_app.as_str()))
            .unwrap(),
    );
    assert!(
        engine
            .compute_auto_import_edit(
                &app_lib,
                gid,
                "WalkState",
                Some(&shadowed_app),
                Some(&ov_shadow),
            )
            .is_none(),
        "locally shadowed WalkState must not emit conflicting auto-import"
    );
}

#[test]
fn cross_module_visibility_shadowing_and_fast_path_param_shadow_safety() {
    let dir = TempDir::new("rsym_cross_mod_vis");
    let src_dir = dir.path.join("src");
    fs::create_dir_all(src_dir.join("flags")).unwrap();
    fs::write(
        dir.path.join("Cargo.toml"),
        "[package]\nname = \"vis_demo\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();

    let hiargs_src = concat!(
        "pub(crate) struct HiArgs {\n",
        "    binary: bool,\n",
        "    mode: u8,\n",
        "    stats: u8,\n",
        "    pub(self) self_only: u8,\n",
        "    pub(super) super_only: u8,\n",
        "    pub(crate) crate_visible: u8,\n",
        "    pub(in crate::flags) flags_only: u8,\n",
        "    pub always_pub: u8,\n",
        "}\n",
        "pub(crate) struct TupleBox(u32, pub(crate) u64, pub(super) i32);\n",
        "impl HiArgs {\n",
        "    fn private_helper(&self) {}\n",
        "    pub(crate) fn mode(&self) -> u8 { self.mode }\n",
        "    pub(crate) fn stats(&self) -> u8 { self.stats }\n",
        "    pub(crate) fn haystack_builder(&self) -> u8 { self.always_pub }\n",
        "    pub(super) fn super_method(&self) {}\n",
        "}\n",
        "pub(crate) fn inside_hiargs(args: &HiArgs, tb: &TupleBox) {\n",
        "    let _ = args.;\n",
        "    let _ = tb.;\n",
        "}\n",
        "mod child {\n",
        "    use super::HiArgs;\n",
        "    pub(crate) fn inside_child(args: &HiArgs) {\n",
        "        let _ = args.;\n",
        "    }\n",
        "}\n",
    );
    let flags_mod_src = concat!(
        "pub(crate) use self::hiargs::{HiArgs, TupleBox};\n",
        "mod hiargs;\n",
        "pub(crate) fn in_flags_parent(args: &HiArgs, tb: &TupleBox) {\n",
        "    let _ = args.;\n",
        "    let _ = tb.;\n",
        "}\n",
    );
    let lib_src = concat!(
        "mod flags;\n",
        "use crate::flags::{HiArgs, TupleBox};\n",
        "pub struct Other { pub other_only: u32 }\n",
        "pub fn from_root(args: &HiArgs, tb: &TupleBox) {\n",
        "    let _ = args.;\n",
        "    let _ = args.mo;\n",
        "    let _ = args.sta;\n",
        "    let _ = args.bin;\n",
        "    let _ = args.hsb;\n",
        "    let _ = args.ystb;\n",
        "    let _ = tb.;\n",
        "}\n",
        "pub fn shadowed_param(args: &HiArgs) {\n",
        "    let args = Other { other_only: 1 };\n",
        "    let _ = args.;\n",
        "}\n",
    );
    let hiargs_p = src_dir.join("flags/hiargs.rs");
    let flags_p = src_dir.join("flags/mod.rs");
    let lib_p = src_dir.join("lib.rs");
    fs::write(&hiargs_p, hiargs_src).unwrap();
    fs::write(&flags_p, flags_mod_src).unwrap();
    fs::write(&lib_p, lib_src).unwrap();

    let world_p = dir.path.join(".rsym").join("world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: dir.path.join("Cargo.toml"),
        world_path: world_p.clone(),
        shards_dir: dir.path.join("shards"),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world_p).unwrap();

    // 1. From crate root (`src/lib.rs`): private, pub(self), pub(super), pub(in crate::flags) MUST be hidden!
    let off_root_dot = (lib_src.find("let _ = args.;").unwrap() + "let _ = args.".len()) as u32;
    let root_res = engine
        .complete_with_overlay_cancel(&lib_p, off_root_dot, Some(lib_src), None, 50, None)
        .unwrap();
    let root_pairs: Vec<(&str, &str)> = root_res
        .items
        .iter()
        .map(|i| (i.label.as_str(), i.kind.as_str()))
        .collect();
    assert!(
        root_pairs.contains(&("crate_visible", "field")),
        "{root_pairs:?}"
    );
    assert!(
        root_pairs.contains(&("always_pub", "field")),
        "{root_pairs:?}"
    );
    assert!(root_pairs.contains(&("mode", "method")), "{root_pairs:?}");
    assert!(root_pairs.contains(&("stats", "method")), "{root_pairs:?}");
    assert!(
        root_pairs.contains(&("haystack_builder", "method")),
        "{root_pairs:?}"
    );
    for forbidden in [
        ("binary", "field"),
        ("mode", "field"),
        ("stats", "field"),
        ("self_only", "field"),
        ("super_only", "field"),
        ("flags_only", "field"),
        ("private_helper", "method"),
        ("super_method", "method"),
    ] {
        assert!(
            !root_pairs.contains(&forbidden),
            "forbidden cross-mod member {forbidden:?} leaked in root: {root_pairs:?}"
        );
    }

    // 2. Prefix checks: `args.mo` -> `mode` (method), `args.sta` -> `stats` (method), `args.bin` -> empty!
    let off_mo = (lib_src.find("args.mo;").unwrap() + "args.mo".len()) as u32;
    let res_mo = engine
        .complete_with_overlay_cancel(&lib_p, off_mo, Some(lib_src), None, 50, None)
        .unwrap();
    assert_eq!(res_mo.items[0].label, "mode");
    assert_eq!(res_mo.items[0].kind, "method");

    let off_sta = (lib_src.find("args.sta;").unwrap() + "args.sta".len()) as u32;
    let res_sta = engine
        .complete_with_overlay_cancel(&lib_p, off_sta, Some(lib_src), None, 50, None)
        .unwrap();
    assert_eq!(res_sta.items[0].label, "stats");
    assert_eq!(res_sta.items[0].kind, "method");

    let off_bin = (lib_src.find("args.bin;").unwrap() + "args.bin".len()) as u32;
    let res_bin = engine
        .complete_with_overlay_cancel(&lib_p, off_bin, Some(lib_src), None, 50, None)
        .unwrap();
    assert!(
        !res_bin.items.iter().any(|i| i.label == "binary"),
        "private field `binary` must not appear: {:?}",
        res_bin.items
    );

    // 3. Fuzzy matching `args.hsb` and `args.ystb` -> `haystack_builder`.
    for needle in ["args.hsb", "args.ystb"] {
        let off = (lib_src.find(needle).unwrap() + needle.len()) as u32;
        let res = engine
            .complete_with_overlay_cancel(&lib_p, off, Some(lib_src), None, 50, None)
            .unwrap();
        assert!(
            res.items.iter().any(|i| i.label == "haystack_builder"),
            "{needle} must match haystack_builder: {:?}",
            res.items
        );
    }

    // 4. Tuple struct field visibility from root: `.0` (private) & `.2` (pub(super)) hidden; `.1` (pub(crate)) visible.
    let off_tb_root = (lib_src.find("let _ = tb.;").unwrap() + "let _ = tb.".len()) as u32;
    let tb_root = engine
        .complete_with_overlay_cancel(&lib_p, off_tb_root, Some(lib_src), None, 50, None)
        .unwrap();
    let tb_labels: Vec<&str> = tb_root.items.iter().map(|i| i.label.as_str()).collect();
    assert!(
        tb_labels.contains(&"1"),
        "pub(crate) tuple field .1 missing: {tb_labels:?}"
    );
    assert!(
        !tb_labels.contains(&"0"),
        "private tuple field .0 leaked: {tb_labels:?}"
    );
    assert!(
        !tb_labels.contains(&"2"),
        "pub(super) tuple field .2 leaked: {tb_labels:?}"
    );

    // 5. From parent `flags` mod: `pub(super)` and `pub(in crate::flags)` ARE visible; private/`pub(self)` remain hidden!
    let off_flags = (flags_mod_src.find("let _ = args.;").unwrap() + "let _ = args.".len()) as u32;
    let flags_res = engine
        .complete_with_overlay_cancel(&flags_p, off_flags, Some(flags_mod_src), None, 50, None)
        .unwrap();
    let flags_pairs: Vec<(&str, &str)> = flags_res
        .items
        .iter()
        .map(|i| (i.label.as_str(), i.kind.as_str()))
        .collect();
    assert!(
        flags_pairs.contains(&("super_only", "field")),
        "{flags_pairs:?}"
    );
    assert!(
        flags_pairs.contains(&("flags_only", "field")),
        "{flags_pairs:?}"
    );
    assert!(
        flags_pairs.contains(&("super_method", "method")),
        "{flags_pairs:?}"
    );
    assert!(
        !flags_pairs.contains(&("binary", "field")),
        "{flags_pairs:?}"
    );
    assert!(
        !flags_pairs.contains(&("self_only", "field")),
        "{flags_pairs:?}"
    );

    // 6. From inside defining module (`hiargs.rs`) AND descendant inline mod (`child`):
    //    private fields ARE visible AND same-name `mode` field + `mode` method BOTH coexist!
    let off_same = (hiargs_src.find("let _ = args.;").unwrap() + "let _ = args.".len()) as u32;
    let same_res = engine
        .complete_with_overlay_cancel(&hiargs_p, off_same, Some(hiargs_src), None, 50, None)
        .unwrap();
    let same_pairs: Vec<(&str, &str)> = same_res
        .items
        .iter()
        .map(|i| (i.label.as_str(), i.kind.as_str()))
        .collect();
    assert!(same_pairs.contains(&("binary", "field")), "{same_pairs:?}");
    assert!(
        same_pairs.contains(&("self_only", "field")),
        "{same_pairs:?}"
    );
    assert!(same_pairs.contains(&("mode", "field")), "{same_pairs:?}");
    assert!(same_pairs.contains(&("mode", "method")), "{same_pairs:?}");
    assert!(
        same_pairs.contains(&("private_helper", "method")),
        "{same_pairs:?}"
    );

    let off_child = (hiargs_src.rfind("let _ = args.;").unwrap() + "let _ = args.".len()) as u32;
    let child_res = engine
        .complete_with_overlay_cancel(&hiargs_p, off_child, Some(hiargs_src), None, 50, None)
        .unwrap();
    let child_pairs: Vec<(&str, &str)> = child_res
        .items
        .iter()
        .map(|i| (i.label.as_str(), i.kind.as_str()))
        .collect();
    assert!(
        child_pairs.contains(&("binary", "field")),
        "{child_pairs:?}"
    );
    assert!(child_pairs.contains(&("mode", "method")), "{child_pairs:?}");

    // 7. Zero-walk fast-path safety: shadowed parameter `let args = Other { ... }; args.` MUST resolve `Other`!
    let off_shadow = (lib_src.rfind("let _ = args.;").unwrap() + "let _ = args.".len()) as u32;
    let shadow_res = engine
        .complete_with_overlay_cancel(&lib_p, off_shadow, Some(lib_src), None, 50, None)
        .unwrap();
    let shadow_labels: Vec<&str> = shadow_res.items.iter().map(|i| i.label.as_str()).collect();
    assert!(
        shadow_labels.contains(&"other_only"),
        "shadowed param must complete `Other::other_only`: {shadow_labels:?}"
    );
    assert!(
        !shadow_labels.contains(&"haystack_builder"),
        "shadowed param must NOT leak outer param `HiArgs::haystack_builder`: {shadow_labels:?}"
    );
}

#[test]
fn nested_cfg_attr_params_consistent_across_completion_sighelp_and_hover() {
    let dir = TempDir::new("rsym_nested_cfg_attr");
    let src_dir = dir.path.join("src");
    fs::create_dir_all(&src_dir).unwrap();
    fs::write(
        dir.path.join("Cargo.toml"),
        "[package]\nname = \"cfg_attr_demo\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    let lib_p = src_dir.join("lib.rs");
    let lib_src = concat!(
        "pub fn search_parallel(\n",
        "    #[cfg_attr(all(), cfg(any()))]\n",
        "    excluded_nested: bool,\n",
        "    #[cfg_attr(all(), cfg_attr(all(), cfg(any())))]\n",
        "    excluded_double: u8,\n",
        "    #[cfg_attr(any(), cfg(any()))]\n",
        "    kept_outer_false: u16,\n",
        "    args: u32,\n",
        "    mode: u32,\n",
        ") -> bool {\n",
        "    let _ = (kept_outer_false, args, mode);\n",
        "    true\n",
        "}\n",
        "pub fn caller() {\n",
        "    let _ = search_parallel(1, 2, 3);\n",
        "    let _ = search_pa;\n",
        "}\n",
    );
    fs::write(&lib_p, lib_src).unwrap();

    let world_p = dir.path.join(".rsym").join("world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: dir.path.join("Cargo.toml"),
        world_path: world_p.clone(),
        shards_dir: dir.path.join("shards"),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world_p).unwrap();

    // 1. Completion snippet on `search_pa`
    let off_comp = (lib_src.find("search_pa;").unwrap() + "search_pa".len()) as u32;
    let comp = engine
        .complete_with_overlay_cancel(&lib_p, off_comp, Some(lib_src), None, 50, None)
        .unwrap();
    let sp = comp
        .items
        .iter()
        .find(|i| i.label == "search_parallel")
        .expect("search_parallel candidate");
    assert_eq!(
        sp.insert_snippet.as_deref(),
        Some("search_parallel(${1:kept_outer_false}, ${2:args}, ${3:mode})$0")
    );

    // 2. Signature Help inside `search_parallel(1, 2, 3)`
    let off_sig =
        (lib_src.find("search_parallel(1,").unwrap() + "search_parallel(1, ".len()) as u32;
    let sh = engine
        .signature_help_with_overlay_cache(
            &lib_p,
            off_sig,
            Some(lib_src),
            None,
            &mut rsym_resolve::EphemeralLineCache::new(),
        )
        .unwrap()
        .expect("signatureHelp");
    assert_eq!(sh.parameters.len(), 3, "expected 3 active params: {sh:?}");
    assert_eq!(sh.active_parameter, 1);
    assert!(
        !sh.label.contains("excluded_nested"),
        "sigHelp leaked excluded_nested: {}",
        sh.label
    );
    assert!(
        !sh.label.contains("excluded_double"),
        "sigHelp leaked excluded_double: {}",
        sh.label
    );

    // 3. Hover on `search_parallel` call
    let off_hov = lib_src.find("search_parallel(1,").unwrap() as u32 + 2;
    let hov = engine
        .hover_at_offset(&lib_p, off_hov, Some(lib_src))
        .unwrap()
        .expect("hover");
    assert!(
        !hov.def.signature.contains("excluded_nested"),
        "hover leaked excluded_nested: {}",
        hov.def.signature
    );
    assert!(
        !hov.def.signature.contains("excluded_double"),
        "hover leaked excluded_double: {}",
        hov.def.signature
    );
    assert!(
        hov.def.signature.contains("args: u32"),
        "hover missing active param: {}",
        hov.def.signature
    );
}

#[test]
fn auto_trait_bounds_three_state_and_stdlib_display_auto_import() {
    let dir = TempDir::new("rsym_bounds_and_display");
    let src_dir = dir.path.join("src");
    fs::create_dir_all(&src_dir).unwrap();
    fs::write(
        dir.path.join("Cargo.toml"),
        "[package]\nname = \"bounds_demo\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    let lib_p = src_dir.join("lib.rs");
    let lib_src = concat!(
        "pub struct NotSend;\n",
        "impl !Send for NotSend {}\n",
        "pub struct Wrap<T>(T);\n",
        "pub struct PtrHolder(*const u8);\n",
        "pub struct UnknownGeneric<T>(T);\n",
        "pub struct RgProbe<T>(T);\n",
        "impl<T: Send> RgProbe<T> {\n",
        "    pub fn send_only(&self) {}\n",
        "}\n",
        "pub fn test_prim(a: RgProbe<u32>) { a.sen }\n",
        "pub fn test_neg(a: RgProbe<NotSend>) { a.sen }\n",
        "pub fn test_wrap_neg(a: RgProbe<Wrap<NotSend>>) { a.sen }\n",
        "pub fn test_raw_ptr(a: RgProbe<PtrHolder>) { a.sen }\n",
        "pub fn test_generic<U>(a: RgProbe<UnknownGeneric<U>>) { a.sen }\n",
        "pub fn test_rc(a: RgProbe<std::rc::Rc<u32>>) { a.sen }\n",
        "pub fn rg_show<T: Displa>() {}\n",
    );
    fs::write(&lib_p, lib_src).unwrap();

    let world_p = dir.path.join(".rsym").join("world.ridx");
    let rep = index_workspace(&IndexOptions {
        manifest_path: dir.path.join("Cargo.toml"),
        world_path: world_p.clone(),
        shards_dir: dir.path.join("shards"),
        include_std: true,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world_p).unwrap();

    let has_send_only = |fn_name: &str| {
        let fn_start = lib_src.find(fn_name).unwrap();
        let rel = lib_src[fn_start..].find("a.sen").unwrap();
        let off = (fn_start + rel + "a.sen".len()) as u32;
        let res = engine
            .complete_with_overlay_cancel(&lib_p, off, Some(lib_src), None, 50, None)
            .unwrap();
        res.items.iter().any(|i| i.label == "send_only")
    };

    assert!(has_send_only("test_prim"), "u32 satisfies Send");
    assert!(
        !has_send_only("test_neg"),
        "NotSend has `impl !Send` and must be excluded"
    );
    assert!(
        !has_send_only("test_wrap_neg"),
        "Wrap<NotSend> structurally !Send and must be excluded"
    );
    assert!(
        !has_send_only("test_raw_ptr"),
        "PtrHolder(*const u8) is !Send and must be excluded"
    );
    assert!(
        has_send_only("test_generic"),
        "Unknown generic param U must conservatively keep candidate (Unknown != Unsatisfied)"
    );

    if rep.sysroot_crates > 0 {
        assert!(
            !has_send_only("test_rc"),
            "std::rc::Rc<u32> has `impl !Send` in alloc and must exclude send_only"
        );
        // Stdlib `Display` trait auto-import (`fn rg_show<T: Displa>() {}`)
        let off_disp = (lib_src.find("Displa>()").unwrap() + "Displa".len()) as u32;
        let disp_res = engine
            .complete_with_overlay_cancel(&lib_p, off_disp, Some(lib_src), None, 50, None)
            .unwrap();
        let disp_trait = disp_res
            .items
            .iter()
            .find(|i| i.label == "Display" && i.kind == "trait")
            .expect("Display trait candidate must not be shadowed by ffi::c_str::Display struct");
        assert!(
            disp_trait.needs_import,
            "std::fmt::Display is not in prelude and must set needs_import=true"
        );
        let edit = engine
            .compute_auto_import_edit(
                &lib_p,
                disp_trait.def_id.unwrap(),
                "Display",
                Some(lib_src),
                None,
            )
            .expect("Display auto-import edit");
        assert_eq!(edit.new_text, "use std::fmt::Display;\n");
    }
}

#[test]
fn turbofish_call_snippet_and_context_ranking() {
    let dir = TempDir::new("rsym_turbofish_and_ranking");
    let src_dir = dir.path.join("src");
    fs::create_dir_all(&src_dir).unwrap();
    fs::write(
        dir.path.join("Cargo.toml"),
        "[package]\nname = \"rank_demo\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    let lib_p = src_dir.join("lib.rs");
    let lib_src = concat!(
        "pub struct LowArgs {\n",
        "    pub color: u8,\n",
        "    pub colors: u8,\n",
        "    pub column: Option<bool>,\n",
        "    pub vimgrep: bool,\n",
        "}\n",
        "pub struct Config {\n",
        "    pub column: Option<bool>,\n",
        "}\n",
        "pub struct HiArgs;\n",
        "impl HiArgs {\n",
        "    pub fn alpha_one(&self, _x: u32) -> u32 { 0 }\n",
        "    pub fn buffer_writer(&self) -> u32 { 0 }\n",
        "    pub fn has_implicit_path(&self) -> bool { false }\n",
        "    pub fn haystack_builder(&self) -> u32 { 0 }\n",
        "    pub fn method<T>(&self) -> u32 { 0 }\n",
        "    pub fn m_one(&self, _a: u32) -> u32 { 0 }\n",
        "    pub fn m_zero(&self) -> u32 { 0 }\n",
        "}\n",
        "pub fn test_turbofish(obj: &HiArgs, value: u32) {\n",
        "    let _ = obj.met;\n",
        "    let _ = obj.met();\n",
        "    let _ = obj.met::<u32>();\n",
        "    let _ = obj.met::<Vec<u32>>();\n",
        "    let _ = obj.met::<Result<u32, u8>>();\n",
        "    let _ = obj.method::<u32>();\n",
        "    let _ = obj.met < value;\n",
        "}\n",
        "pub fn test_ranking(args: &HiArgs, low: &LowArgs) {\n",
        "    let haystack_builder = args.();\n",
        "    let column = low.col.unwrap_or(low.vimgrep);\n",
        "    let _cfg = Config { column: low.col };\n",
        "    let flag: bool = args.h;\n",
        "    let _ = args.m_();\n",
        "    let _ = args.m_(1);\n",
        "}\n",
    );
    fs::write(&lib_p, lib_src).unwrap();

    let world_p = dir.path.join(".rsym").join("world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: dir.path.join("Cargo.toml"),
        world_path: world_p.clone(),
        shards_dir: dir.path.join("shards"),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world_p).unwrap();

    let complete_at_pos = |needle: &str, advance: usize| {
        let off = (lib_src.find(needle).unwrap() + advance) as u32;
        engine
            .complete_with_overlay_cancel(&lib_p, off, Some(lib_src), None, 50, None)
            .unwrap()
    };

    // 1. Turbofish call-snippet suppression matrix (Section 3.1.8)
    let find_method = |res: rsym_resolve::CompletionResult| {
        res.items
            .into_iter()
            .find(|i| i.label == "method")
            .expect("method candidate")
    };
    assert_eq!(
        find_method(complete_at_pos("obj.met;", "obj.met".len()))
            .insert_snippet
            .as_deref(),
        Some("method()$0"),
        "plain `obj.met` must still emit call snippet"
    );
    assert_eq!(
        find_method(complete_at_pos("obj.met();", "obj.met".len())).insert_snippet,
        None,
        "`obj.met()` must not duplicate parens"
    );
    assert_eq!(
        find_method(complete_at_pos("obj.met::<u32>();", "obj.met".len())).insert_snippet,
        None,
        "`obj.met::<u32>()` must not insert parens before turbofish"
    );
    assert_eq!(
        find_method(complete_at_pos("obj.met::<Vec<u32>>();", "obj.met".len())).insert_snippet,
        None,
        "`obj.met::<Vec<u32>>()` must not insert parens before turbofish"
    );
    assert_eq!(
        find_method(complete_at_pos(
            "obj.met::<Result<u32, u8>>();",
            "obj.met".len()
        ))
        .insert_snippet,
        None,
        "`obj.met::<Result<u32, u8>>()` must not insert parens before turbofish"
    );
    assert_eq!(
        find_method(complete_at_pos("obj.method::<u32>();", "obj.met".len())).insert_snippet,
        None,
        "`obj.met|hod::<u32>()` must skip remaining ident and detect turbofish"
    );
    assert_eq!(
        find_method(complete_at_pos("obj.met < value;", "obj.met".len()))
            .insert_snippet
            .as_deref(),
        Some("method()$0"),
        "`obj.met < value` comparison must NOT be misclassified as turbofish"
    );

    // 2. Context-aware low-cost ranking tie-breakers (Section 4.2)
    let r_let_hay = complete_at_pos(
        "let haystack_builder = args.();",
        "let haystack_builder = args.".len(),
    );
    assert_eq!(
        r_let_hay.items.first().map(|i| i.label.as_str()),
        Some("haystack_builder"),
        "`let haystack_builder = args.|()` must rank haystack_builder #1: {:?}",
        r_let_hay.items.iter().map(|i| &i.label).collect::<Vec<_>>()
    );

    let r_let_col = complete_at_pos(
        "let column = low.col.unwrap_or",
        "let column = low.col".len(),
    );
    assert_eq!(
        r_let_col.items.first().map(|i| i.label.as_str()),
        Some("column"),
        "`let column = low.col|.unwrap_or(...)` must rank column #1 over color/colors: {:?}",
        r_let_col.items.iter().map(|i| &i.label).collect::<Vec<_>>()
    );

    let r_field_col = complete_at_pos(
        "Config { column: low.col }",
        "Config { column: low.col".len(),
    );
    assert_eq!(
        r_field_col.items.first().map(|i| i.label.as_str()),
        Some("column"),
        "`Config {{ column: low.col| }}` must rank column #1: {:?}",
        r_field_col
            .items
            .iter()
            .map(|i| &i.label)
            .collect::<Vec<_>>()
    );

    let r_ty_bool = complete_at_pos("let flag: bool = args.h;", "let flag: bool = args.h".len());
    assert_eq!(
        r_ty_bool.items.first().map(|i| i.label.as_str()),
        Some("has_implicit_path"),
        "`let flag: bool = args.h|` must rank bool-returning method #1: {:?}",
        r_ty_bool.items.iter().map(|i| &i.label).collect::<Vec<_>>()
    );

    let r_arity0 = complete_at_pos("args.m_();", "args.m_".len());
    assert_eq!(
        r_arity0.items.first().map(|i| i.label.as_str()),
        Some("m_zero"),
        "`args.m_|()` (0 args) must rank 0-arg method above 1-arg method: {:?}",
        r_arity0.items.iter().map(|i| &i.label).collect::<Vec<_>>()
    );

    let r_arity1 = complete_at_pos("args.m_(1);", "args.m_".len());
    assert_eq!(
        r_arity1.items.first().map(|i| i.label.as_str()),
        Some("m_one"),
        "`args.m_|(1)` (1 arg) must rank 1-arg method above 0-arg method: {:?}",
        r_arity1.items.iter().map(|i| &i.label).collect::<Vec<_>>()
    );
}

#[test]
fn nested_inline_module_auto_import_and_scopes() {
    let dir = TempDir::new("rsym_nested_mod_auto_import");
    let src_dir = dir.path.join("src");
    fs::create_dir_all(&src_dir).unwrap();
    fs::write(
        dir.path.join("Cargo.toml"),
        "[package]\nname = \"nested_demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(src_dir.join("tokens.rs"), "pub struct RemoteToken;\n").unwrap();
    let lib_p = src_dir.join("lib.rs");
    let base_src = "mod tokens;\n";
    fs::write(&lib_p, base_src).unwrap();

    let world_p = dir.path.join(".rsym").join("world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: dir.path.join("Cargo.toml"),
        world_path: world_p.clone(),
        shards_dir: dir.path.join("shards"),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world_p).unwrap();

    let apply_edit = |src: &str, edit: &rsym_resolve::AutoImportEdit| -> String {
        let mut lines: Vec<String> = src.split_inclusive('\n').map(str::to_owned).collect();
        if edit.insert_line as usize >= lines.len() {
            lines.push(edit.new_text.clone());
        } else {
            let line = &lines[edit.insert_line as usize];
            let byte_col = line
                .char_indices()
                .scan(0u32, |u16_col, (bidx, ch)| {
                    let cur = *u16_col;
                    *u16_col += ch.len_utf16() as u32;
                    Some((cur, bidx))
                })
                .find(|&(c, _)| c == edit.insert_col)
                .map_or(line.len(), |(_, b)| b);
            let mut updated = String::with_capacity(line.len() + edit.new_text.len());
            updated.push_str(&line[..byte_col]);
            updated.push_str(&edit.new_text);
            updated.push_str(&line[byte_col..]);
            lines[edit.insert_line as usize] = updated;
        }
        lines.concat()
    };

    let resolve_token_edit = |src: &str, needle: &str| {
        let off = (src.rfind(needle).unwrap() + needle.len()) as u32;
        let res = engine
            .complete_with_overlay_cancel(&lib_p, off, Some(src), None, 50, None)
            .unwrap();
        let cand = res
            .items
            .into_iter()
            .find(|i| i.label == "RemoteToken")
            .expect("RemoteToken candidate");
        let edit = if cand.needs_import {
            engine.compute_auto_import_edit_at(
                &lib_p,
                cand.def_id.unwrap(),
                "RemoteToken",
                off,
                Some(src),
                None,
            )
        } else {
            None
        };
        (cand.needs_import, edit)
    };

    // 1. Single-line inline module (`mod rg_nested { fn show(_: RemoteTok) {} }`)
    let s_single = "mod tokens;\nmod rg_nested { fn show(_: RemoteTok) {} }\n";
    let (needs, edit) = resolve_token_edit(s_single, "RemoteTok");
    assert!(needs, "inline mod must require auto-import");
    let edit = edit.expect("inline mod auto-import edit");
    let applied = apply_edit(s_single, &edit);
    assert_eq!(
        applied,
        "mod tokens;\nmod rg_nested { use crate::tokens::RemoteToken; fn show(_: RemoteTok) {} }\n"
    );

    // 2. Multi-level nested inline module with inner attr, inner doc, outer attr, AND parent import!
    let s_nested = concat!(
        "mod tokens;\n",
        "use crate::tokens::RemoteToken;\n",
        "mod sibling {\n",
        "    use crate::tokens::RemoteToken;\n",
        "}\n",
        "mod outer {\n",
        "    mod inner {\n",
        "        //! Inner module doc\n",
        "        #![allow(unused)]\n",
        "\n",
        "        #[allow(dead_code)]\n",
        "        fn show(_: RemoteTok) {}\n",
        "    }\n",
        "}\n",
    );
    let (needs, edit) = resolve_token_edit(s_nested, "RemoteTok");
    assert!(
        needs,
        "parent/sibling imports must NOT suppress auto-import inside nested inline mod"
    );
    let edit = edit.expect("nested inline mod auto-import edit");
    assert_eq!(edit.insert_col, 0);
    assert_eq!(edit.new_text, "        use crate::tokens::RemoteToken;\n");
    let applied = apply_edit(s_nested, &edit);
    assert!(
        applied.contains("#![allow(unused)]\n\n        use crate::tokens::RemoteToken;\n        #[allow(dead_code)]"),
        "nested import must sit after inner attr and before outer attr with 8-space indent:\n{applied}"
    );

    // 3. Current inline module ALREADY imports RemoteToken -> no duplicate import
    let s_already = "mod tokens;\nmod rg_nested {\n    use crate::tokens::RemoteToken;\n    fn show(_: RemoteTok) {}\n}\n";
    let (needs, edit) = resolve_token_edit(s_already, "RemoteTok");
    assert!(
        !needs && edit.is_none(),
        "must not duplicate existing inline-mod import"
    );

    // 4. Current inline module ALREADY defines same-name type `struct RemoteToken;` -> no conflict import
    let s_shadow =
        "mod tokens;\nmod rg_nested {\n    struct RemoteToken;\n    fn show(_: RemoteTok) {}\n}\n";
    let (needs, edit) = resolve_token_edit(s_shadow, "RemoteTok");
    assert!(
        !needs && edit.is_none(),
        "must not emit conflicting import when inline mod defines local RemoteToken"
    );
}

#[test]
fn edition_aware_stdlib_prelude_mixed_workspace() {
    let dir = TempDir::new("rsym_edition_prelude_matrix");
    fs::write(
        dir.path.join("Cargo.toml"),
        "[workspace]\nmembers = [\"ed2018\", \"ed2021\", \"ed2024\"]\nresolver = \"2\"\n",
    )
    .unwrap();
    for (name, ed) in [("ed2018", "2018"), ("ed2021", "2021"), ("ed2024", "2024")] {
        let p = dir.path.join(name);
        fs::create_dir_all(p.join("src")).unwrap();
        fs::write(
            p.join("Cargo.toml"),
            format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"{ed}\"\n"),
        )
        .unwrap();
        fs::write(
            p.join("src/lib.rs"),
            concat!(
                "pub fn f_fut<T: Futu>() {}\n",
                "pub fn f_into_fut<T: IntoFutu>() {}\n",
                "pub fn f_try_from<T: TryFro>() {}\n",
                "pub fn f_try_into<T: TryInt>() {}\n",
                "pub fn f_from_iter<T: FromIterato>() {}\n",
                "pub fn f_disp<T: Displa>() {}\n",
                "pub fn f_dbg<T: Debu>() {}\n",
            ),
        )
        .unwrap();
    }

    let world_p = dir.path.join(".rsym").join("world.ridx");
    let rep = index_workspace(&IndexOptions {
        manifest_path: dir.path.join("Cargo.toml"),
        world_path: world_p.clone(),
        shards_dir: dir.path.join("shards"),
        include_std: true,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();
    if rep.sysroot_crates == 0 {
        return;
    }
    let engine = NavEngine::open(&world_p).unwrap();

    let check_case = |crate_dir: &str, needle: &str, target: &str, expect_import: Option<&str>| {
        let file = dir.path.join(crate_dir).join("src/lib.rs");
        let src = fs::read_to_string(&file).unwrap();
        let off = (src.find(needle).unwrap() + needle.len()) as u32;
        let res = engine
            .complete_with_overlay_cancel(&file, off, Some(&src), None, 50, None)
            .unwrap();
        let cand = res
            .items
            .iter()
            .find(|i| i.label == target && i.kind == "trait")
            .unwrap_or_else(|| panic!("{crate_dir} missing trait {target} at {needle}"));
        let edit = engine.compute_auto_import_edit_at(
            &file,
            cand.def_id.unwrap(),
            target,
            off,
            Some(&src),
            None,
        );
        match expect_import {
            Some(expected_use) => {
                assert!(
                    cand.needs_import,
                    "{crate_dir} {target} must set needs_import=true"
                );
                let got = edit.unwrap_or_else(|| {
                    panic!("{crate_dir} {target} expected auto-import {expected_use}")
                });
                assert_eq!(got.new_text, expected_use);
            }
            None => {
                assert!(
                    !cand.needs_import,
                    "{crate_dir} {target} is in prelude and must set needs_import=false"
                );
                assert!(
                    edit.is_none(),
                    "{crate_dir} {target} is in prelude and must not generate auto-import: {edit:?}"
                );
            }
        }
    };

    // Rust 2018: Future, IntoFuture, TryFrom, TryInto, FromIterator, Display, Debug ALL need import
    check_case(
        "ed2018",
        "Futu",
        "Future",
        Some("use std::future::Future;\n"),
    );
    check_case(
        "ed2018",
        "IntoFutu",
        "IntoFuture",
        Some("use std::future::IntoFuture;\n"),
    );
    check_case(
        "ed2018",
        "TryFro",
        "TryFrom",
        Some("use std::convert::TryFrom;\n"),
    );
    check_case(
        "ed2018",
        "TryInt",
        "TryInto",
        Some("use std::convert::TryInto;\n"),
    );
    check_case(
        "ed2018",
        "FromIterato",
        "FromIterator",
        Some("use std::iter::FromIterator;\n"),
    );
    check_case(
        "ed2018",
        "Displa",
        "Display",
        Some("use std::fmt::Display;\n"),
    );
    check_case("ed2018", "Debu", "Debug", Some("use std::fmt::Debug;\n"));

    // Rust 2021: TryFrom/TryInto/FromIterator implicit; Future/IntoFuture/Display/Debug need import
    check_case(
        "ed2021",
        "Futu",
        "Future",
        Some("use std::future::Future;\n"),
    );
    check_case(
        "ed2021",
        "IntoFutu",
        "IntoFuture",
        Some("use std::future::IntoFuture;\n"),
    );
    check_case("ed2021", "TryFro", "TryFrom", None);
    check_case("ed2021", "TryInt", "TryInto", None);
    check_case("ed2021", "FromIterato", "FromIterator", None);
    check_case(
        "ed2021",
        "Displa",
        "Display",
        Some("use std::fmt::Display;\n"),
    );
    check_case("ed2021", "Debu", "Debug", Some("use std::fmt::Debug;\n"));

    // Rust 2024: Future/IntoFuture/TryFrom/TryInto/FromIterator implicit; Display/Debug need import
    check_case("ed2024", "Futu", "Future", None);
    check_case("ed2024", "IntoFutu", "IntoFuture", None);
    check_case("ed2024", "TryFro", "TryFrom", None);
    check_case("ed2024", "TryInt", "TryInto", None);
    check_case("ed2024", "FromIterato", "FromIterator", None);
    check_case(
        "ed2024",
        "Displa",
        "Display",
        Some("use std::fmt::Display;\n"),
    );
    check_case("ed2024", "Debu", "Debug", Some("use std::fmt::Debug;\n"));

    // Explicit `use std::future::Future;` or local `trait Future {}` in Rust 2021 suppresses import
    let f21 = dir.path.join("ed2021/src/lib.rs");
    for extra in [
        "use std::future::Future;\npub fn f_fut<T: Futu>() {}\n",
        "pub trait Future {}\npub fn f_fut<T: Futu>() {}\n",
    ] {
        let off = (extra.find("Futu").unwrap() + "Futu".len()) as u32;
        let res = engine
            .complete_with_overlay_cancel(&f21, off, Some(extra), None, 50, None)
            .unwrap();
        let cand = res
            .items
            .iter()
            .find(|i| i.label == "Future")
            .expect("Future candidate");
        assert!(
            !cand.needs_import,
            "explicitly imported or locally defined Future must not request auto-import"
        );
    }
}

#[test]
fn custom_send_sync_identity_and_copy_trait_bounds() {
    let dir = TempDir::new("rsym_custom_send_and_copy");
    let src_dir = dir.path.join("src");
    fs::create_dir_all(&src_dir).unwrap();
    fs::write(
        dir.path.join("Cargo.toml"),
        "[package]\nname = \"bound_id_demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    let lib_p = src_dir.join("lib.rs");
    let lib_src = concat!(
        "use std::marker::Send as ThreadSafe;\n",
        "pub struct StdSendProbe<T>(T);\n",
        "impl<T: std::marker::Send> StdSendProbe<T> { pub fn std_send_only(&self) {} }\n",
        "impl<T: ThreadSafe> StdSendProbe<T> { pub fn alias_send_only(&self) {} }\n",
        "\n",
        "pub struct GProbe<T>(T);\n",
        "impl<T: Copy> GProbe<T> { pub fn copy_only(&self) {} }\n",
        "pub struct GProbeWhere<T>(T);\n",
        "impl<T> GProbeWhere<T> where T: Copy { pub fn where_copy_only(&self) {} }\n",
        "#[derive(Copy, Clone)]\n",
        "pub struct MyCopy(u32);\n",
        "pub struct Opaque(u32);\n",
        "macro_rules! gen_copy { ($t:ty) => { impl Copy for $t {} impl Clone for $t { fn clone(&self) -> Self { *self } } }; }\n",
        "pub struct MacroOpaque(u32);\n",
        "gen_copy!(MacroOpaque);\n",
        "pub trait Unprovable {}\n",
        "pub struct UnknownProbe<T>(T);\n",
        "impl<T: Unprovable> UnknownProbe<T> { pub fn unknown_only(&self) {} }\n",
        "\n",
        "pub mod custom_send {\n",
        "    pub trait Send {}\n",
        "    impl Send for std::rc::Rc<u32> {}\n",
        "    pub struct LocalProbe<T>(T);\n",
        "    impl<T: Send> LocalProbe<T> { pub fn local_only(&self) {} }\n",
        "    pub fn check_custom_send(v: LocalProbe<std::rc::Rc<u32>>) { v.local_o; }\n",
        "}\n",
        "pub mod custom_sync {\n",
        "    pub trait Sync {}\n",
        "    impl Sync for std::rc::Rc<u32> {}\n",
        "    pub struct SyncProbe<T>(T);\n",
        "    impl<T: Sync> SyncProbe<T> { pub fn sync_local_only(&self) {} }\n",
        "    pub fn check_custom_sync(v: SyncProbe<std::rc::Rc<u32>>) { v.sync_lo; }\n",
        "}\n",
        "pub mod custom_copy {\n",
        "    pub trait Copy {}\n",
        "    impl Copy for String {}\n",
        "    pub struct CustomCopyProbe<T>(T);\n",
        "    impl<T: Copy> CustomCopyProbe<T> { pub fn custom_copy_only(&self) {} }\n",
        "    pub fn check_custom_copy(v: CustomCopyProbe<String>) { v.custom_co; }\n",
        "}\n",
        "\n",
        "pub fn test_std_send_ok(v: StdSendProbe<u32>) { v.std_sen; }\n",
        "pub fn test_std_send_rc(v: StdSendProbe<std::rc::Rc<u32>>) { v.std_sen; }\n",
        "pub fn test_alias_send_rc(v: StdSendProbe<std::rc::Rc<u32>>) { v.alias_sen; }\n",
        "pub fn test_copy_u32(v: GProbe<u32>) { v.copy_o; }\n",
        "pub fn test_copy_string(v: GProbe<String>) { v.copy_o; }\n",
        "pub fn test_copy_ref_string(v: GProbe<&String>) { v.copy_o; }\n",
        "pub fn test_copy_mut_ref(v: GProbe<&mut u32>) { v.copy_o; }\n",
        "pub fn test_copy_rc(v: GProbe<std::rc::Rc<u32>>) { v.copy_o; }\n",
        "pub fn test_copy_derive(v: GProbe<MyCopy>) { v.copy_o; }\n",
        "pub fn test_copy_opaque(v: GProbe<Opaque>) { v.copy_o; }\n",
        "pub fn test_copy_macro_opaque(v: GProbe<MacroOpaque>) { v.copy_o; }\n",
        "pub fn test_where_copy_u32(v: GProbeWhere<u32>) { v.where_co; }\n",
        "pub fn test_where_copy_string(v: GProbeWhere<String>) { v.where_co; }\n",
        "pub fn test_unknown_bound(v: UnknownProbe<String>) { v.unknown_o; }\n",
    );
    fs::write(&lib_p, lib_src).unwrap();

    let world_p = dir.path.join(".rsym").join("world.ridx");
    let rep = index_workspace(&IndexOptions {
        manifest_path: dir.path.join("Cargo.toml"),
        world_path: world_p.clone(),
        shards_dir: dir.path.join("shards"),
        include_std: true,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();
    if rep.sysroot_crates == 0 {
        return;
    }
    let engine = NavEngine::open(&world_p).unwrap();

    let has_label = |src: &str, fn_name: &str, call_needle: &str, label: &str| {
        let fn_start = src.find(fn_name).unwrap();
        let rel = src[fn_start..].find(call_needle).unwrap();
        let off = (fn_start + rel + call_needle.len()) as u32;
        let res = engine
            .complete_with_overlay_cancel(&lib_p, off, Some(src), None, 50, None)
            .unwrap();
        res.items.iter().any(|i| i.label == label)
    };

    // Issue 5: Auto-trait identity verification matrix
    assert!(has_label(
        lib_src,
        "test_std_send_ok",
        "v.std_sen",
        "std_send_only"
    ));
    assert!(!has_label(
        lib_src,
        "test_std_send_rc",
        "v.std_sen",
        "std_send_only"
    ));
    assert!(
        !has_label(
            lib_src,
            "test_alias_send_rc",
            "v.alias_sen",
            "alias_send_only"
        ),
        "aliased `use std::marker::Send as ThreadSafe;` must filter Rc<u32>"
    );
    assert!(
        has_label(lib_src, "check_custom_send", "v.local_o", "local_only"),
        "custom `trait Send {{}}` in inline mod must NOT apply std::marker::Send rules"
    );
    assert!(
        has_label(lib_src, "check_custom_sync", "v.sync_lo", "sync_local_only"),
        "custom `trait Sync {{}}` in inline mod must NOT apply std::marker::Sync rules"
    );

    // Unsaved dirty buffer adding a top-level custom `trait Send {}`
    let dirty_top_send = concat!(
        "trait Send {}\n",
        "impl Send for std::rc::Rc<u32> {}\n",
        "struct UnsavedProbe<T>(T);\n",
        "impl<T: Send> UnsavedProbe<T> { fn unsaved_local_only(&self) {} }\n",
        "fn check_unsaved(v: UnsavedProbe<std::rc::Rc<u32>>) { v.unsaved_l; }\n",
    );
    assert!(
        has_label(
            dirty_top_send,
            "check_unsaved",
            "v.unsaved_l",
            "unsaved_local_only"
        ),
        "unsaved dirty buffer with custom `trait Send {{}}` must preserve local_only"
    );

    // Issue 4: Lightweight Copy trait bound matrix
    assert!(has_label(lib_src, "test_copy_u32", "v.copy_o", "copy_only"));
    assert!(
        !has_label(lib_src, "test_copy_string", "v.copy_o", "copy_only"),
        "GProbe<String> must hide T: Copy method"
    );
    assert!(
        has_label(lib_src, "test_copy_ref_string", "v.copy_o", "copy_only"),
        "GProbe<&String> IS Copy and must keep T: Copy method"
    );
    assert!(
        !has_label(lib_src, "test_copy_mut_ref", "v.copy_o", "copy_only"),
        "GProbe<&mut u32> is !Copy and must hide T: Copy method"
    );
    assert!(
        !has_label(lib_src, "test_copy_rc", "v.copy_o", "copy_only"),
        "GProbe<Rc<u32>> implements Drop (!Copy) and must hide T: Copy method"
    );
    assert!(
        has_label(lib_src, "test_copy_derive", "v.copy_o", "copy_only"),
        "#[derive(Copy, Clone)] struct must satisfy T: Copy"
    );
    assert!(
        !has_label(lib_src, "test_copy_opaque", "v.copy_o", "copy_only"),
        "plain complete workspace struct without Copy impl/derive/macros must hide T: Copy method"
    );
    assert!(
        has_label(lib_src, "test_copy_macro_opaque", "v.copy_o", "copy_only"),
        "struct referenced by macro invocation must conservatively keep T: Copy candidate"
    );
    assert!(has_label(
        lib_src,
        "test_where_copy_u32",
        "v.where_co",
        "where_copy_only"
    ));
    assert!(
        !has_label(
            lib_src,
            "test_where_copy_string",
            "v.where_co",
            "where_copy_only"
        ),
        "where T: Copy must match inline T: Copy filtering"
    );
    assert!(
        has_label(
            lib_src,
            "check_custom_copy",
            "v.custom_co",
            "custom_copy_only"
        ),
        "custom `trait Copy {{}}` must NOT apply core::marker::Copy rules"
    );
    assert!(
        has_label(lib_src, "test_unknown_bound", "v.unknown_o", "unknown_only"),
        "unprovable arbitrary trait bound must conservatively preserve candidate"
    );
}

#[test]
fn type_definition_resolves_cross_module_return_type_without_local_import() {
    let dir = TempDir::new("tydef_cross_mod_origin");
    let ws = dir.path.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"tydef_origin\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("src/haystack.rs"),
        "pub struct HaystackBuilder;\nimpl HaystackBuilder { pub fn build(&self) -> u32 { 1 } }\n",
    )
    .unwrap();
    fs::write(
        ws.join("src/args.rs"),
        "use crate::haystack::HaystackBuilder;\npub struct HiArgs;\nimpl HiArgs {\n    pub fn haystack_builder(&self) -> HaystackBuilder { HaystackBuilder }\n}\n",
    )
    .unwrap();
    let main_src = "mod args;\nmod haystack;\nuse crate::args::HiArgs;\n\nfn run(args: &HiArgs) -> u32 {\n    let builder = args.haystack_builder();\n    builder.build()\n}\n";
    let main_rs = ws.join("src/lib.rs");
    fs::write(&main_rs, main_src).unwrap();

    let world = dir.path.join("world.ridx");
    let shards = dir.path.join("shards");
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world.clone(),
        shards_dir: shards,
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world).unwrap();

    let off = main_src.find("builder.build()").unwrap() as u32;
    let defs = engine
        .goto_type_def_at_offset(&main_rs, off, None)
        .expect("goto_type_def");
    assert_eq!(defs.len(), 1, "expected HaystackBuilder typeDef: {defs:?}");
    assert_eq!(defs[0].name, "HaystackBuilder");
    assert!(
        Path::new(&defs[0].location.file).ends_with("src/haystack.rs"),
        "expected src/haystack.rs, got {}",
        defs[0].location.file
    );
}

#[test]
fn nested_generic_fn_item_propagation_inlay_hover_and_completion() {
    let dir = TempDir::new("nested_fn_item_prop");
    let ws = dir.path.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"fn_prop\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    let lib_src = r#"pub struct Stats {
    pub count: usize,
}
pub struct MyMutex<T>(T);
impl<T> MyMutex<T> {
    pub fn new(val: T) -> MyMutex<T> {
        MyMutex(val)
    }
    pub fn lock_guard(&self) -> &T {
        &self.0
    }
}
pub struct MyErr(pub u32);
impl MyErr {
    pub fn wrap(x: u32) -> MyErr {
        MyErr(x)
    }
}
pub struct Parsed {
    pub id: u32,
}
pub fn parse_item(x: u32) -> Parsed {
    Parsed { id: x }
}
pub struct Args;
impl Args {
    pub fn stats(&self) -> Option<Stats> {
        Some(Stats { count: 1 })
    }
    pub fn raw_res(&self) -> Result<Stats, u32> {
        Ok(Stats { count: 1 })
    }
}
pub fn apply_once<T, U, F: FnOnce(T) -> U>(v: T, f: F) -> U {
    f(v)
}

pub fn demo(args: &Args, nums: Vec<u32>) {
    let stats = args.stats().map(MyMutex::new);
    let mapped_err = args.raw_res().map_err(MyErr::wrap);
    let first_parsed = nums.into_iter().map(parse_item).next();
    let direct = apply_once(Stats { count: 2 }, MyMutex::new);
    let _ = stats.as_ref().unwrap().lock_guard();
    let _ = (mapped_err, first_parsed, direct);
}
"#;
    let lib_rs = ws.join("src/lib.rs");
    fs::write(&lib_rs, lib_src).unwrap();

    let world = dir.path.join("world.ridx");
    let shards = dir.path.join("shards");
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world.clone(),
        shards_dir: shards,
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world).unwrap();

    let fn_start = lib_src.find("pub fn demo").unwrap() as u32;
    let hints = engine
        .inlay_hints_for_range(&lib_rs, fn_start, lib_src.len() as u32, None)
        .unwrap();
    let labels: Vec<&str> = hints.iter().map(|h| h.label.as_str()).collect();
    assert!(
        labels.iter().any(|l| l.contains("Option<MyMutex<Stats>>")),
        "expected Option<MyMutex<Stats>> for `args.stats().map(MyMutex::new)`, got {labels:?}"
    );
    assert!(
        labels.iter().any(|l| l.contains("Result<Stats, MyErr>")),
        "expected Result<Stats, MyErr> for `map_err(MyErr::wrap)`, got {labels:?}"
    );
    assert!(
        labels.iter().any(|l| l.contains("Option<Parsed>")),
        "expected Option<Parsed> for `.into_iter().map(parse_item).next()`, got {labels:?}"
    );
    assert!(
        labels.iter().any(|l| l.contains("MyMutex<Stats>")),
        "expected MyMutex<Stats> for `apply_once(Stats, MyMutex::new)`, got {labels:?}"
    );

    // Dot completion on `stats.as_ref().unwrap().` must see `lock_guard` on `MyMutex<Stats>`!
    let dot_off = (lib_src.find("unwrap().lock_guard").unwrap() + "unwrap().".len()) as u32;
    let comp = engine
        .complete_with_overlay_cancel(&lib_rs, dot_off, None, None, 50, None)
        .unwrap();
    assert!(
        comp.items.iter().any(|i| i.label == "lock_guard"),
        "expected lock_guard completion on unwrapped Option<MyMutex<Stats>>, got {:?}",
        comp.items.iter().map(|i| &i.label).collect::<Vec<_>>()
    );
}

#[test]
fn outgoing_calls_includes_callable_tuple_constructors_and_skips_patterns() {
    let dir = TempDir::new("outgoing_ctors");
    let ws = dir.path.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"out_ctors\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    let lib_src = r#"pub struct Wrap(pub u32);
pub enum MyOpt<T> {
    MySome(T),
    MyNone,
}
pub fn leaf() {}

pub fn caller(x: MyOpt<Wrap>) -> MyOpt<Wrap> {
    if let MyOpt::MySome(Wrap(_)) = x {
        leaf();
    }
    MyOpt::MySome(Wrap(42))
}

pub fn shadowed() -> u32 {
    let Wrap = || 7u32;
    Wrap()
}
"#;
    let lib_rs = ws.join("src/lib.rs");
    fs::write(&lib_rs, lib_src).unwrap();

    let world = dir.path.join("world.ridx");
    let shards = dir.path.join("shards");
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world.clone(),
        shards_dir: shards,
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world).unwrap();

    let caller_off = (lib_src.find("pub fn caller").unwrap() + "pub fn ".len()) as u32;
    let caller_def = engine
        .prepare_call_hierarchy_with_overlay(&lib_rs, caller_off, None, None)
        .unwrap()
        .expect("caller def");
    let report = engine
        .outgoing_calls_report_for_def_with_overlay(
            rsym_resolve::GlobalDefId {
                crate_id: caller_def.crate_id,
                local_def: caller_def.local_def,
            },
            None,
            None,
            50,
        )
        .unwrap();
    assert_eq!(report.unresolved_count, 0);
    let names: Vec<(&str, usize)> = report
        .calls
        .iter()
        .map(|c| (c.callee.name.as_str(), c.call_sites.len()))
        .collect();
    assert!(
        names.contains(&("leaf", 1))
            && names.contains(&("Wrap", 1))
            && names.contains(&("MySome", 1)),
        "expected leaf(1), Wrap(1), MySome(1) (skipping patterns), got {names:?}"
    );

    // Local closure shadowing a tuple struct name must NOT emit a false constructor edge!
    let shadow_off = (lib_src.find("pub fn shadowed").unwrap() + "pub fn ".len()) as u32;
    let shadow_def = engine
        .prepare_call_hierarchy_with_overlay(&lib_rs, shadow_off, None, None)
        .unwrap()
        .expect("shadowed def");
    let shadow_rep = engine
        .outgoing_calls_report_for_def_with_overlay(
            rsym_resolve::GlobalDefId {
                crate_id: shadow_def.crate_id,
                local_def: shadow_def.local_def,
            },
            None,
            None,
            50,
        )
        .unwrap();
    assert!(
        shadow_rep.calls.is_empty(),
        "local shadowed closure must not resolve to tuple struct Wrap: {:?}",
        shadow_rep.calls
    );
    assert!(
        shadow_rep
            .incomplete
            .iter()
            .any(|r| r == "dynamic_dispatch"),
        "expected dynamic_dispatch for shadowed local call: {:?}",
        shadow_rep.incomplete
    );
}

#[test]
fn generic_bounds_asref_into_iter_debug_and_user_shadowed_stdlib_identity() {
    let dir = TempDir::new("bounds_and_identity");
    let ws = dir.path.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"bounds_id\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    let lib_src = r#"use std::fmt::Debug;

pub struct Wrap<T>(pub T);
impl<T: AsRef<str>> Wrap<T> {
    pub fn asref_str_only(&self) {}
}
impl<T: AsRef<[u8]>> Wrap<T> {
    pub fn asref_bytes_only(&self) {}
}
impl<T: IntoIterator> Wrap<T> {
    pub fn into_iter_only(&self) {}
}
impl<T: Debug> Wrap<T> {
    pub fn debug_only(&self) {}
}

pub struct PlainVal(pub u32);

#[derive(Debug)]
pub struct DerivedVal(pub u32);

#[derive(Debug)]
pub struct DerivedGen<T>(pub T);

pub struct CustomRange<T>(pub T);

pub mod custom_not {
    pub struct String;
    impl std::ops::Not for String {
        type Output = bool;
        fn not(self) -> bool {
            true
        }
    }
    pub fn check_custom_string(x: String) {
        let _: bool = x.not;
    }
}

pub mod custom_vec_deref {
    pub struct Inner;
    impl Inner {
        pub fn inner_ping(&self) {}
    }
    pub struct Vec<T>(pub T);
    impl<T> std::ops::Deref for Vec<T> {
        type Target = Inner;
        fn deref(&self) -> &Self::Target {
            static I: Inner = Inner;
            &I
        }
    }
    pub fn check_custom_vec(v: Vec<u8>) {
        v.inner_p;
    }
}

pub fn check_bounds(
    v_vec: Wrap<Vec<u8>>,
    v_str: Wrap<String>,
    v_rf: Wrap<std::ops::Range<f32>>,
    v_ru: Wrap<std::ops::Range<u8>>,
    v_cr: Wrap<CustomRange<u8>>,
    v_plain: Wrap<PlainVal>,
    v_derived: Wrap<DerivedVal>,
    v_gen_plain: Wrap<DerivedGen<PlainVal>>,
    v_gen_ok: Wrap<DerivedGen<u32>>,
    s_std: String,
) {
    v_vec.asref_;
    v_str.asref_;
    v_rf.into_i;
    v_ru.into_i;
    v_cr.into_i;
    v_plain.debug_;
    v_derived.debug_;
    v_gen_plain.debug_;
    v_gen_ok.debug_;
    let _ = s_std.not;
}
"#;
    let lib_rs = ws.join("src/lib.rs");
    fs::write(&lib_rs, lib_src).unwrap();

    let world = dir.path.join("world.ridx");
    let rep = index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world.clone(),
        shards_dir: dir.path.join("shards"),
        include_std: true,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();
    if rep.sysroot_crates == 0 {
        return;
    }
    let engine = NavEngine::open(&world).unwrap();

    let labels_at = |needle: &str| -> Vec<String> {
        let off = (lib_src.find(needle).unwrap() + needle.len()) as u32;
        engine
            .complete_with_overlay_cancel(&lib_rs, off, Some(lib_src), None, 60, None)
            .unwrap()
            .items
            .into_iter()
            .map(|i| i.label)
            .collect()
    };

    let vec_asref = labels_at("v_vec.asref_");
    assert!(
        !vec_asref.iter().any(|l| l == "asref_str_only"),
        "Vec<u8> does not impl AsRef<str>: {vec_asref:?}"
    );
    assert!(
        vec_asref.iter().any(|l| l == "asref_bytes_only"),
        "Vec<u8> impls AsRef<[u8]>: {vec_asref:?}"
    );

    let str_asref = labels_at("v_str.asref_");
    assert!(
        str_asref.iter().any(|l| l == "asref_str_only"),
        "String impls AsRef<str>: {str_asref:?}"
    );

    assert!(
        !labels_at("v_rf.into_i")
            .iter()
            .any(|l| l == "into_iter_only"),
        "Range<f32> is not IntoIterator"
    );
    assert!(
        labels_at("v_ru.into_i")
            .iter()
            .any(|l| l == "into_iter_only"),
        "Range<u8> is IntoIterator"
    );
    assert!(
        !labels_at("v_cr.into_i")
            .iter()
            .any(|l| l == "into_iter_only"),
        "user CustomRange<u8> is not IntoIterator"
    );

    assert!(
        !labels_at("v_plain.debug_")
            .iter()
            .any(|l| l == "debug_only"),
        "PlainVal does not impl Debug"
    );
    assert!(
        labels_at("v_derived.debug_")
            .iter()
            .any(|l| l == "debug_only"),
        "DerivedVal derives Debug"
    );
    assert!(
        !labels_at("v_gen_plain.debug_")
            .iter()
            .any(|l| l == "debug_only"),
        "DerivedGen<PlainVal> does not impl Debug"
    );
    assert!(
        labels_at("v_gen_ok.debug_")
            .iter()
            .any(|l| l == "debug_only"),
        "DerivedGen<u32> impls Debug"
    );

    // User-defined `struct String` with `impl Not` must NOT be suppressed as stdlib `String`!
    assert!(
        labels_at("x.not").iter().any(|l| l == "not"),
        "user custom_not::String implements Not and must offer `not`"
    );
    assert!(
        !labels_at("s_std.not").iter().any(|l| l == "not"),
        "stdlib String does not implement Not and must not offer postfix `not`"
    );
    // User-defined `struct Vec<T>` with custom `Deref<Target = Inner>` must not falsely deref to `[T]`.
    assert!(
        labels_at("v.inner_p").iter().any(|l| l == "inner_ping"),
        "custom Vec<u8> must follow its own Deref<Target = Inner>"
    );
}

#[test]
fn cache_key_disambiguates_same_short_name_types_and_cfg_safe_auto_import() {
    let dir = TempDir::new("cache_key_and_cfg_import");
    let ws = dir.path.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"disambig\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("src/target_defs.rs"),
        r#"pub trait Formatter {}
pub struct Token(pub u32);
pub trait MakeToken {
    fn make_token(&self) -> Token;
}
impl MakeToken for u32 {
    fn make_token(&self) -> Token {
        Token(*self)
    }
}
"#,
    )
    .unwrap();
    let lib_src = r#"pub mod target_defs;

pub mod io {
    pub struct Error;
    impl Error {
        pub fn kind(&self) -> u32 {
            1
        }
    }
}

pub mod inner {
    pub struct Wrap;
    impl Wrap {
        pub fn inner_only(&self) -> u32 {
            7
        }
    }
}

pub struct Wrap(pub inner::Wrap);
impl std::ops::Deref for Wrap {
    type Target = inner::Wrap;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

pub enum Code {
    Io(io::Error),
}

pub struct Error {
    code: Code,
}

impl Error {
    pub fn classify(&self) -> u32 {
        0
    }

    pub fn inspect(&self, w: &Wrap) -> u32 {
        let _ = self.classify();
        let _ = w.inner_only();
        if let Code::Io(io_err) = &self.code {
            return io_err.kind();
        }
        0
    }
}

pub mod cfg_conflict_mod {
    #[cfg(any())]
    use crate::target_defs::Formatter;

    pub fn show<T: Formatte>() {}
}

pub mod fn_local_inlay_mod {
    pub fn uses_local_import(seed: u32) {
        use crate::target_defs::MakeToken;
        let tok = seed.make_token();
        let _ = tok;
    }

    pub trait Codec<T> {
        fn decode(&self, raw: T) -> Option<T> {
            Some(raw)
        }
    }

    pub struct Device;
    impl Codec<u32> for Device {}

    pub fn run_device(d: &Device) {
        let _ = d.decode(42);
    }
}
"#;
    let lib_rs = ws.join("src/lib.rs");
    fs::write(&lib_rs, lib_src).unwrap();

    let world = dir.path.join("world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world.clone(),
        shards_dir: dir.path.join("shards"),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world).unwrap();

    // 1. Inside `impl Error`, after `&self.classify()` caches `deref_chain(&Error)`,
    //    `io_err` (`&io::Error`) must still resolve to `io::Error::kind`, NOT `crate::Error`!
    let kind_off = (lib_src.find("io_err.kind()").unwrap() + "io_err.ki".len()) as u32;
    let kind_def = engine.goto_def_at_offset(&lib_rs, kind_off, None).unwrap();
    assert!(
        kind_def.iter().any(|t| t.name == "kind"),
        "io_err.kind() must resolve to io::Error::kind (no deref_chain_cache collision with crate::Error): {kind_def:?}"
    );
    let dot_off = (lib_src.find("io_err.kind()").unwrap() + "io_err.".len()) as u32;
    let dot_comp = engine
        .complete_with_overlay_cancel(&lib_rs, dot_off, Some(lib_src), None, 40, None)
        .unwrap();
    assert!(
        dot_comp.items.iter().any(|i| i.label == "kind"),
        "dot completion on io_err must include `kind`, got {:?}",
        dot_comp.items.iter().map(|i| &i.label).collect::<Vec<_>>()
    );

    // 2. `struct Wrap(inner::Wrap)` with `Deref<Target = inner::Wrap>` must not prematurely break
    //    `deref_chain` cycle detection due to identical short head `"Wrap"`.
    let wrap_off = (lib_src.find("w.inner_only()").unwrap() + "w.inner".len()) as u32;
    let wrap_def = engine.goto_def_at_offset(&lib_rs, wrap_off, None).unwrap();
    assert!(
        wrap_def.iter().any(|t| t.name == "inner_only"),
        "Wrap -> Deref<Target = inner::Wrap> must resolve inner_only: {wrap_def:?}"
    );

    // 3. Inactive `#[cfg(any())] use crate::target_defs::Formatter;` must produce a qualified-path
    //    auto-import edit (preventing E0252 if the cfg ever flips active).
    let cfg_off = (lib_src.find("T: Formatte").unwrap() + "T: Formatte".len()) as u32;
    let cfg_comp = engine
        .complete_with_overlay_cancel(&lib_rs, cfg_off, Some(lib_src), None, 50, None)
        .unwrap();
    let fmt_cand = cfg_comp
        .items
        .iter()
        .find(|i| i.label == "Formatter")
        .expect("Formatter candidate");
    let fmt_edit = engine
        .compute_auto_import_edit_at(
            &lib_rs,
            fmt_cand.def_id.unwrap(),
            "Formatter",
            cfg_off,
            Some(lib_src),
            None,
        )
        .expect("qualified auto-import edit");
    assert_eq!(
        fmt_edit.qualified_path.as_deref(),
        Some("crate::target_defs::Formatter"),
        "expected qualified path fallback instead of conflicting `use` under inactive cfg: {fmt_edit:?}"
    );

    // 4. `inlay_hints_for_range` must resolve function-local `use hidden::Token;`!
    let fn_start = lib_src.find("pub fn uses_local_import").unwrap() as u32;
    let fn_end = lib_src.find("pub trait Codec").unwrap() as u32;
    let hints = engine
        .inlay_hints_for_range(&lib_rs, fn_start, fn_end, None)
        .unwrap();
    assert!(
        hints.iter().any(|h| h.label.contains("Token")),
        "viewport inlay hints must honor fn-local `use hidden::Token;`, got {hints:?}"
    );

    // 5. Generic trait empty-impl default method hover must instantiate `T -> u32`.
    let dec_off = (lib_src.find("d.decode(42)").unwrap() + "d.dec".len()) as u32;
    let hov = engine
        .hover_at_offset(&lib_rs, dec_off, None)
        .unwrap()
        .expect("hover for generic trait default method");
    assert!(
        hov.instantiated_type
            .as_deref()
            .is_some_and(|s| s.contains("u32") && s.contains("Option<u32>")),
        "expected instantiated signature with u32/Option<u32>, got {:?}",
        hov.instantiated_type
    );
}

#[test]
fn round2_p0_p1_p2_bounds_aliases_identity_suffix_traits_and_hints() {
    let dir = TempDir::new("round2-semantic-all");
    let ws = dir.path.join("ws");
    fs::create_dir_all(ws.join("contract/src")).unwrap();
    fs::create_dir_all(ws.join("model/src")).unwrap();
    fs::create_dir_all(ws.join("client/src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[workspace]\nresolver = \"2\"\nmembers = [\"contract\", \"model\", \"client\"]\n",
    )
    .unwrap();
    fs::write(
        ws.join("contract/Cargo.toml"),
        "[package]\nname = \"contract\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("contract/src/lib.rs"),
        r#"
pub trait Pausable {
    fn resume(&self) -> Result<(), ()> {
        Ok(())
    }
}
pub trait Other {
    fn resume(&self) -> Result<(), ()> {
        Err(())
    }
}
"#,
    )
    .unwrap();
    fs::write(
        ws.join("model/Cargo.toml"),
        "[package]\nname = \"model\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\ncontract = { path = \"../contract\" }\n",
    )
    .unwrap();
    fs::write(
        ws.join("model/src/lib.rs"),
        r#"
use contract::Pausable;
pub struct Device;
impl Pausable for Device {}
pub struct Unrelated;
pub struct Ambiguous;
impl contract::Other for Ambiguous {}
impl Pausable for Ambiguous {}
"#,
    )
    .unwrap();
    fs::write(
        ws.join("client/Cargo.toml"),
        "[package]\nname = \"client\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\ncontract = { path = \"../contract\" }\nmodel = { path = \"../model\" }\n",
    )
    .unwrap();

    let client_src = r#"use contract::Pausable;
use model::{Device, Unrelated};
use std::ops::{Range, RangeFrom, RangeInclusive};

type Byte = u8;
type Element = Byte;
type Buffer = Vec<Element>;

struct Screen<T>(T);
impl<T: IntoIterator> Screen<T> { fn into_it(&self) {} }
impl<T: IntoIterator<Item = u8>> Screen<T> { fn item_u8(&self) {} }
impl<'a, T: IntoIterator<Item = &'a u8>> Screen<T> { fn item_ref_u8(&self) {} }
impl<T: AsRef<[Byte]>> Screen<T> { fn asref_byte(&self) {} }

struct Marker;
static M: Marker = Marker;
impl AsRef<Marker> for String { fn as_ref(&self) -> &Marker { &M } }
impl<T: AsRef<Marker>> Screen<T> { fn asref_marker(&self) {} }

mod mod_a { pub struct X; }
mod mod_b { pub struct X; }
mod mod_c { pub use super::mod_a::X; }
impl<T: AsRef<[mod_b::X]>> Screen<T> { fn asref_bx(&self) {} }
impl<T: AsRef<[mod_c::X]>> Screen<T> { fn asref_cx(&self) {} }

mod check_not {
    pub struct String;
    impl std::ops::Not for String {
        type Output = bool;
        fn not(self) -> bool { true }
    }
    type Alias = String;
    type StdAlias = std::string::String;
    fn check(a: Alias, s: StdAlias) {
        let _ = a.not;
        let _ = s.not;
    }
}

mod same_name_conflict {
    struct Display;
    pub fn ex<T: Displa>() {}
}

mod alias_reuse {
    use std::fmt::Display as Fmt;
    pub fn ex<T: Displa>() {}
}

struct NonCloneNoDebug;
#[derive(Debug)]
struct HasDebug;
struct Borrowed<'a>(&'a u8);

fn checks<'a>(
    mut_r: Screen<&mut Range<i32>>,
    ref_r: Screen<&Range<i32>>,
    mut_ri: Screen<&mut RangeInclusive<u16>>,
    mut_rif: Screen<&mut RangeInclusive<f32>>,
    mut_rf: Screen<&mut RangeFrom<u8>>,
    buf: Screen<Buffer>,
    v_u16: Screen<Vec<u16>>,
    s_mark: Screen<String>,
    arr_u8: Screen<[u8; 3]>,
    arr_i8: Screen<[i8; 3]>,
    r_u16: Screen<Range<u16>>,
    mut_r_u8: Screen<&mut Range<u8>>,
    ref_vec_u8: Screen<&Vec<u8>>,
    vx_a: Screen<Vec<mod_a::X>>,
    nc: &NonCloneNoDebug,
    hd: &HasDebug,
    borrow_any: Borrowed<'a>,
    ref_ref_any: &'a &'a u8,
) {
    mut_r.into_i;
    ref_r.into_i;
    mut_ri.into_i;
    mut_rif.into_i;
    mut_rf.into_i;
    buf.asref_b;
    v_u16.asref_b;
    s_mark.asref_m;
    arr_u8.item_u;
    arr_i8.item_u;
    r_u16.item_u;
    mut_r_u8.item_u;
    ref_vec_u8.item_ref_;
    vx_a.asref_b;
    vx_a.asref_c;
    nc.clo;
    nc.fm;
    hd.fm;
    hd.der;
    hd.type_i;
    borrow_any.type_i;
    ref_ref_any.type_i;
}

fn same_indent_and_letm(v: Vec<u16>, s: &str, n: u32) {
    let _ = v.into_iter().coll
    ();
    let _ = s.le
();
    let _ = s.le;
    (|| {})();
    n.letm;
}

pub fn concrete_hover(d: Device) -> Result<(), ()> {
    d.resume()
}

pub fn generic_hover<T: Pausable>(t: T) -> Result<(), ()> {
    t.resume()
}

mod hidden_trait {
    pub fn run(x: model::Device) -> Result<(), ()> {
        x.res()
    }
    pub fn bad(x: model::Unrelated) {
        x.res();
    }
}

fn inlay_and_fold(v: &Vec<u8>) -> bool {
    let mut flag = false;
    let chained = v
        .iter()
        .copied()
        .count();
    if chained > 0 {
        flag = true;
    } else {
        flag = false;
    }
    flag
}
"#;
    let client_lib = ws.join("client/src/lib.rs");
    fs::write(&client_lib, client_src).unwrap();

    let world = dir.path.join("world.ridx");
    let rep = index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world.clone(),
        shards_dir: dir.path.join("shards"),
        include_std: true,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();
    if rep.sysroot_crates == 0 {
        return;
    }
    let engine = NavEngine::open(&world).unwrap();

    let items_at = |src: &str, ov: Option<&rsym_resolve::DirtyOverlay>, needle: &str| {
        let off = (src.find(needle).unwrap() + needle.len()) as u32;
        engine
            .complete_with_overlay_cancel(&client_lib, off, Some(src), ov, 80, None)
            .unwrap()
            .items
    };
    let has_label =
        |src: &str, ov: Option<&rsym_resolve::DirtyOverlay>, needle: &str, lbl: &str| {
            items_at(src, ov, needle).iter().any(|i| i.label == lbl)
        };

    // P0 4.1: Mutable Range refs vs shared Range refs vs float Range
    assert!(has_label(client_src, None, "mut_r.into_i", "into_it"));
    assert!(!has_label(client_src, None, "ref_r.into_i", "into_it"));
    assert!(has_label(client_src, None, "mut_ri.into_i", "into_it"));
    assert!(!has_label(client_src, None, "mut_rif.into_i", "into_it"));
    assert!(has_label(client_src, None, "mut_rf.into_i", "into_it"));

    // P0 4.2: Multi-hop AsRef element alias
    assert!(has_label(client_src, None, "buf.asref_b", "asref_byte"));
    assert!(!has_label(client_src, None, "v_u16.asref_b", "asref_byte"));

    // P0 4.3: Local explicit impl AsRef<Marker> for String + dynamic removal via DirtyOverlay
    assert!(has_label(
        client_src,
        None,
        "s_mark.asref_m",
        "asref_marker"
    ));
    let without_impl = client_src.replace(
        "impl AsRef<Marker> for String { fn as_ref(&self) -> &Marker { &M } }",
        "// impl removed",
    );
    let mut ov = rsym_resolve::DirtyOverlay::new();
    let of = engine
        .parse_overlay_file(&client_lib, std::sync::Arc::from(without_impl.as_str()))
        .expect("overlay file");
    ov.insert(of);
    assert!(
        !has_label(&without_impl, Some(&ov), "s_mark.asref_m", "asref_marker"),
        "removing local AsRef<Marker> impl via overlay must immediately filter asref_marker"
    );

    // P0 4.4: Custom String alias .not vs std String alias .not
    assert!(has_label(client_src, None, "a.not", "not"));
    let s_not_items = items_at(client_src, None, "s.not");
    assert!(
        !s_not_items.iter().any(|i| i.label == "not"),
        "StdAlias = std::string::String must not offer .not, got: {s_not_items:?}"
    );

    // P1 6.1: IntoIterator Item = ... associated type binding
    assert!(has_label(client_src, None, "arr_u8.item_u", "item_u8"));
    assert!(!has_label(client_src, None, "arr_i8.item_u", "item_u8"));
    assert!(!has_label(client_src, None, "r_u16.item_u", "item_u8"));
    assert!(has_label(client_src, None, "mut_r_u8.item_u", "item_u8"));
    assert!(has_label(
        client_src,
        None,
        "ref_vec_u8.item_ref_",
        "item_ref_u8"
    ));

    // P1 6.2: Same-name different-module type identity vs pub use re-export
    assert!(!has_label(client_src, None, "vx_a.asref_b", "asref_bx"));
    assert!(has_label(client_src, None, "vx_a.asref_c", "asref_cx"));

    // P1 7.1, 7.2, 7.3: Same-indent / zero-indent parens, independent statement negative, letm `;`
    let coll_it = items_at(client_src, None, "v.into_iter().coll")
        .into_iter()
        .find(|i| i.label == "collect")
        .expect("collect candidate");
    assert_eq!(coll_it.insert_snippet.as_deref(), None);
    let off_zero = (client_src.find("let _ = s.le\n()").unwrap() + "let _ = s.le".len()) as u32;
    let len_z = engine
        .complete_with_overlay_cancel(&client_lib, off_zero, Some(client_src), None, 40, None)
        .unwrap()
        .items
        .into_iter()
        .find(|i| i.label == "len")
        .expect("len before zero-indent ()");
    assert_eq!(len_z.insert_snippet.as_deref(), None);
    let off_semi = (client_src.find("let _ = s.le;").unwrap() + "let _ = s.le".len()) as u32;
    let len_s = engine
        .complete_with_overlay_cancel(&client_lib, off_semi, Some(client_src), None, 40, None)
        .unwrap()
        .items
        .into_iter()
        .find(|i| i.label == "len")
        .expect("len before semicolon");
    assert_eq!(len_s.insert_snippet.as_deref(), Some("len()$0"));
    let letm_it = items_at(client_src, None, "n.letm")
        .into_iter()
        .find(|i| i.label == "letm")
        .expect("letm candidate");
    let letm_te = letm_it.text_edit.expect("letm text_edit");
    let semi_off = (client_src.find("n.letm;").unwrap() + "n.letm;".len()) as u32;
    assert_eq!(
        letm_te.byte_end, semi_off,
        "letm before `;` must consume trailing semicolon to avoid `;;`"
    );

    // P1 8.1: Same-name struct Display conflict + alias reuse
    let conflict_off = (client_src.find("mod same_name_conflict").unwrap()
        + client_src[client_src.find("mod same_name_conflict").unwrap()..]
            .find("T: Displa")
            .unwrap()
        + "T: Displa".len()) as u32;
    let conflict_disp = engine
        .complete_with_overlay_cancel(&client_lib, conflict_off, Some(client_src), None, 60, None)
        .unwrap()
        .items
        .into_iter()
        .find(|i| i.label == "Display" && i.kind == "trait")
        .expect("Display trait candidate despite local struct Display");
    assert!(
        conflict_disp
            .text_edit
            .as_ref()
            .is_some_and(|te| te.new_text.ends_with("::Display")),
        "same-name struct Display conflict must produce qualified path in initial text_edit: {conflict_disp:?}"
    );
    let alias_off = (client_src.find("mod alias_reuse").unwrap()
        + client_src[client_src.find("mod alias_reuse").unwrap()..]
            .find("T: Displa")
            .unwrap()
        + "T: Displa".len()) as u32;
    let alias_disp = engine
        .complete_with_overlay_cancel(&client_lib, alias_off, Some(client_src), None, 60, None)
        .unwrap()
        .items
        .into_iter()
        .find(|i| i.label == "Display" && i.kind == "trait")
        .expect("Display trait candidate with existing alias Fmt");
    assert_eq!(
        alias_disp.text_edit.as_ref().map(|te| te.new_text.as_str()),
        Some("Fmt"),
        "existing `use std::fmt::Display as Fmt;` must be reused"
    );

    // P1 9.1 & 9.2: type_id / fmt / deref pos & neg, and `&NonClone.clone()` return type
    let nc_clone = items_at(client_src, None, "nc.clo")
        .into_iter()
        .find(|i| i.label == "clone")
        .expect("clone on &NonCloneNoDebug");
    assert_eq!(
        nc_clone.detail.as_deref(),
        Some("(&self) -> &NonCloneNoDebug"),
        "&T where T: !Clone must report -> &T, not -> T"
    );
    assert!(!has_label(client_src, None, "nc.fm", "fmt"));
    assert!(has_label(client_src, None, "hd.fm", "fmt"));
    assert!(has_label(client_src, None, "hd.der", "deref"));
    assert!(has_label(client_src, None, "hd.type_i", "type_id"));
    assert!(
        !has_label(client_src, None, "borrow_any.type_i", "type_id"),
        "non-'static Borrowed<'a> must not satisfy Any::type_id"
    );
    assert!(
        !has_label(client_src, None, "ref_ref_any.type_i", "type_id"),
        "non-'static &'a &'a u8 must not satisfy Any::type_id"
    );

    // P1 10.3 & 10.4: Concrete `Self = Device` hover vs generic `T: Pausable`, and unimported trait auto-import
    let conc_off = (client_src.find("d.resume()").unwrap() + "d.res".len()) as u32;
    let conc_hov = engine
        .hover_at_offset(&client_lib, conc_off, None)
        .unwrap()
        .expect("concrete default trait hover");
    assert!(
        conc_hov
            .instantiated_type
            .as_deref()
            .is_some_and(|s| s.contains("Self = Device")),
        "expected Self = Device in hover, got {:?}",
        conc_hov.instantiated_type
    );
    let gen_off = (client_src.find("t.resume()").unwrap() + "t.res".len()) as u32;
    let gen_hov = engine
        .hover_at_offset(&client_lib, gen_off, None)
        .unwrap()
        .expect("generic default trait hover");
    assert!(
        !gen_hov
            .instantiated_type
            .as_deref()
            .is_some_and(|s| s.contains("Self = Device")),
        "generic T: Pausable must NOT fabricate concrete Self: {:?}",
        gen_hov.instantiated_type
    );
    let hidden_off = (client_src.find("x.res()").unwrap() + "x.res".len()) as u32;
    let hidden_res = engine
        .complete_with_overlay_cancel(&client_lib, hidden_off, Some(client_src), None, 60, None)
        .unwrap()
        .items
        .into_iter()
        .find(|i| i.label == "resume")
        .expect("unimported Pausable::resume candidate");
    assert!(
        hidden_res.needs_import,
        "unimported trait method must set needs_import"
    );
    let hidden_edit = engine
        .compute_auto_import_edit_at(
            &client_lib,
            hidden_res.def_id.unwrap(),
            "resume",
            hidden_off,
            Some(client_src),
            None,
        )
        .expect("auto-import edit for trait method must import Pausable trait");
    assert!(
        hidden_edit.new_text.contains("contract::Pausable"),
        "expected `use contract::Pausable;`, got: {hidden_edit:?}"
    );
    let bad_off = (client_src.find("x.res();").unwrap() + "x.res".len()) as u32;
    assert!(
        !engine
            .complete_with_overlay_cancel(&client_lib, bad_off, Some(client_src), None, 60, None)
            .unwrap()
            .items
            .iter()
            .any(|i| i.label == "resume"),
        "Unrelated must not offer Pausable::resume"
    );

    // P2 11.1 & 11.4: Multi-hint line + bool literal inlay + if-else folding
    let fn_s = client_src.find("fn inlay_and_fold").unwrap() as u32;
    let fn_e = client_src.len() as u32;
    let hints = engine
        .inlay_hints_for_range(&client_lib, fn_s, fn_e, None)
        .unwrap();
    assert!(
        hints.iter().any(|h| h.label == ": bool"),
        "let mut flag = false must emit : bool inlay hint, got: {hints:?}"
    );
    assert!(
        hints.iter().any(|h| h.label == "&Vec<u8>"),
        "multi-step chain root `v` must emit &Vec<u8> chaining hint, got: {hints:?}"
    );
    let folds = rsym_resolve::folding_ranges_in_source(client_src);
    let if_off = client_src.find("if chained > 0").unwrap() as u32;
    let else_end =
        (client_src.find("flag = false;\n    }").unwrap() + "flag = false;\n    }".len()) as u32;
    assert!(
        folds
            .iter()
            .any(|f| f.start_byte == if_off && f.end_byte == else_end),
        "if ... else chain must produce a combined folding span"
    );
}

#[test]
fn qualified_path_never_falls_back_to_unrelated_symbol() {
    let tmp = TempDir::new("qualified-no-fallback");
    let ws = tmp.path.join("ws");
    for d in [
        "app/src",
        "helper/src",
        "unlinked/src",
        "pkg_a/src",
        "pkg_b/src",
    ] {
        fs::create_dir_all(ws.join(d)).unwrap();
    }
    fs::write(
        ws.join("Cargo.toml"),
        r#"[workspace]
members = ["app", "helper", "unlinked", "pkg_a", "pkg_b"]
resolver = "2"
"#,
    )
    .unwrap();
    fs::write(
        ws.join("helper/Cargo.toml"),
        "[package]\nname = \"helper\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("helper/src/lib.rs"),
        r#"pub struct HelperOut;
pub fn member_unique_47() -> HelperOut { HelperOut }
pub struct RealStruct { pub ghost_field_47: u32 }
pub mod pub_reexp_mod {
    pub use crate::member_unique_47 as reexp;
}
pub mod priv_reexp_mod {
    use crate::member_unique_47;
}
"#,
    )
    .unwrap();
    fs::write(
        ws.join("unlinked/Cargo.toml"),
        "[package]\nname = \"unlinked\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("unlinked/src/lib.rs"),
        "pub fn unlinked_secret_89() -> u32 { 89 }\n",
    )
    .unwrap();
    fs::write(
        ws.join("pkg_a/Cargo.toml"),
        "[package]\nname = \"pkg_a\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("pkg_a/src/lib.rs"),
        "pub fn only_in_a_31() -> u32 { 1 }\n",
    )
    .unwrap();
    fs::write(
        ws.join("pkg_b/Cargo.toml"),
        "[package]\nname = \"pkg_b\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("pkg_b/src/lib.rs"),
        "pub fn only_in_b_31() -> u32 { 2 }\n",
    )
    .unwrap();
    fs::write(
        ws.join("app/Cargo.toml"),
        r#"[package]
name = "app"
version = "0.1.0"
edition = "2021"

[dependencies]
helper = { path = "../helper" }
dep = { package = "pkg_a", path = "../pkg_a" }
"#,
    )
    .unwrap();
    fs::write(
        ws.join("app/src/inner.rs"),
        "pub fn inner_only() -> u32 { 1 }\n",
    )
    .unwrap();
    let app_src = r#"mod inner;
mod same_mod {}
use inner as bad_alias;
#[cfg(any())]
mod disabled_mod {
    pub fn member_unique_47() -> u32 { 0 }
}
#[cfg(any())]
use helper as disabled_alias;
mod reexp_mod {
    pub use helper::member_unique_47 as reexp;
}
use ghost::member_unique_47;
use ghost_single_crate;

pub fn probe_all() {
    let _ = helper::member_unique_47();
    let _ = ::helper::member_unique_47();
    let _ = ghost::member_unique_47();
    let _ = ::ghost::member_unique_47();
    let _ = same_mod::member_unique_47();
    let _ = bad_alias::member_unique_47();
    let _ = disabled_mod::member_unique_47();
    let _ = disabled_alias::member_unique_47();
    let _ = unlinked::unlinked_secret_89();
    let _ = dep::only_in_a_31();
    let _ = dep::only_in_b_31();
    let _ = reexp_mod::reexp();
    let _ = helper::pub_reexp_mod::reexp();
    let _ = helper::priv_reexp_mod::member_unique_47();
    let _ = ghost::NoStruct { ghost_field_47: 1 };
    let _ = helper::RealStruct { ghost_field_47: 1 };
    {
        #[cfg(any())]
        use helper as fn_disabled;
        let _ = fn_disabled::member_unique_47();
    }
    {
        use helper as fn_ok;
        let _ = fn_ok::member_unique_47();
    }
}
"#;
    let app_lib = ws.join("app/src/lib.rs");
    fs::write(&app_lib, app_src).unwrap();

    let world = tmp.path.join("world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world.clone(),
        shards_dir: tmp.path.join("shards"),
        include_std: false,
        threads: 2,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world).unwrap();

    let off = |needle: &str, tok: &str| -> u32 {
        let base = app_src
            .find(needle)
            .unwrap_or_else(|| panic!("missing {needle}"));
        (base + needle.find(tok).unwrap() + 1) as u32
    };

    // Positive controls MUST resolve cleanly to the real targets
    for (needle, tok, expected_name, expected_crate) in [
        (
            "helper::member_unique_47();",
            "member_unique_47",
            "member_unique_47",
            "helper",
        ),
        (
            "::helper::member_unique_47();",
            "member_unique_47",
            "member_unique_47",
            "helper",
        ),
        (
            "dep::only_in_a_31();",
            "only_in_a_31",
            "only_in_a_31",
            "pkg_a",
        ),
        (
            "reexp_mod::reexp();",
            "reexp()",
            "member_unique_47",
            "helper",
        ),
        (
            "helper::pub_reexp_mod::reexp();",
            "reexp()",
            "member_unique_47",
            "helper",
        ),
        (
            "fn_ok::member_unique_47();",
            "member_unique_47",
            "member_unique_47",
            "helper",
        ),
        (
            "helper::RealStruct { ghost_field_47: 1 }",
            "ghost_field_47",
            "ghost_field_47",
            "helper",
        ),
    ] {
        let pos = off(needle, tok);
        let defs = engine.goto_def_at_offset(&app_lib, pos, None).unwrap();
        assert!(
            defs.iter()
                .any(|d| d.name == expected_name && d.crate_name == expected_crate),
            "positive `{needle}` must resolve to {expected_crate}::{expected_name}, got: {defs:?}"
        );
    }

    // Every unresolved / invalid / disabled / unlinked qualified path MUST return empty across
    // definition, declaration, typeDefinition, hover, references, and prepare_local_rename!
    for (needle, tok) in [
        ("use ghost::member_unique_47;", "member_unique_47"),
        ("use ghost_single_crate;", "ghost_single_crate"),
        ("ghost::member_unique_47();", "member_unique_47"),
        ("::ghost::member_unique_47();", "member_unique_47"),
        ("same_mod::member_unique_47();", "member_unique_47"),
        ("bad_alias::member_unique_47();", "member_unique_47"),
        ("disabled_mod::member_unique_47();", "member_unique_47"),
        ("disabled_alias::member_unique_47();", "member_unique_47"),
        ("unlinked::unlinked_secret_89();", "unlinked_secret_89"),
        ("dep::only_in_b_31();", "only_in_b_31"),
        (
            "helper::priv_reexp_mod::member_unique_47();",
            "member_unique_47",
        ),
        ("ghost::NoStruct { ghost_field_47: 1 }", "ghost_field_47"),
        ("fn_disabled::member_unique_47();", "member_unique_47"),
    ] {
        let pos = off(needle, tok);
        let defs = engine.goto_def_at_offset(&app_lib, pos, None).unwrap();
        assert!(
            defs.is_empty(),
            "definition for invalid qualified `{needle}` must be empty, got: {defs:?}"
        );
        let decls = engine
            .goto_declaration_at_offset(&app_lib, pos, None)
            .unwrap();
        assert!(
            decls.is_empty(),
            "declaration for invalid qualified `{needle}` must be empty, got: {decls:?}"
        );
        let tdefs = engine.goto_type_def_at_offset(&app_lib, pos, None).unwrap();
        assert!(
            tdefs.is_empty(),
            "typeDefinition for invalid qualified `{needle}` must be empty, got: {tdefs:?}"
        );
        let hov = engine.hover_at_offset(&app_lib, pos, None).unwrap();
        assert!(
            hov.is_none(),
            "hover for invalid qualified `{needle}` must be None, got: {hov:?}"
        );
        let refs = engine.find_refs_at_offset(&app_lib, pos, None, 20).unwrap();
        assert!(
            refs.target.is_none() && refs.candidates.is_empty(),
            "references for invalid qualified `{needle}` must be empty, got: {refs:?}"
        );
        let ren = engine
            .prepare_local_rename_with_overlay(&app_lib, pos, None, None)
            .unwrap();
        assert!(
            ren.is_none(),
            "prepare_local_rename for invalid qualified `{needle}` must be None, got: {ren:?}"
        );
    }
}

#[test]
fn p0_completion_regressions_bool_not_primitive_paths_and_anon_import() {
    let dir = TempDir::new("p0_completion_regressions");
    fs::create_dir_all(dir.path.join("fake_anyhow/src")).unwrap();
    fs::create_dir_all(dir.path.join("app/src")).unwrap();
    fs::write(
        dir.path.join("Cargo.toml"),
        "[workspace]\nmembers = [\"fake_anyhow\", \"app\"]\nresolver = \"2\"\n",
    )
    .unwrap();
    fs::write(
        dir.path.join("fake_anyhow/Cargo.toml"),
        "[package]\nname = \"fake_anyhow\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    // Mirrors `anyhow::__private::not::Bool`: public trait inside a private nested module under
    // `pub mod __private`, which must NEVER leak as an unimported method on `bool` / `&bool`.
    fs::write(
        dir.path.join("fake_anyhow/src/lib.rs"),
        r#"pub mod __private {
    mod not {
        pub trait Bool {
            fn not(self) -> bool;
        }
        impl Bool for bool {
            fn not(self) -> bool { !self }
        }
        impl Bool for &bool {
            fn not(self) -> bool { !*self }
        }
    }
}
"#,
    )
    .unwrap();
    fs::write(
        dir.path.join("app/Cargo.toml"),
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nfake_anyhow = { path = \"../fake_anyhow\" }\n",
    )
    .unwrap();
    let app_lib = dir.path.join("app/src/lib.rs");
    fs::write(&app_lib, "pub fn seed() {}\n").unwrap();

    let world_path = dir.path.join(".rsym/world.ridx");
    let opts = IndexOptions {
        manifest_path: dir.path.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: dir.path.join(".rsym/shards"),
        include_std: true,
        threads: 2,
        ..Default::default()
    };
    index_workspace(&opts).unwrap();
    let engine = NavEngine::open(&world_path).unwrap();

    let complete_case = |src_with_cursor: &str| {
        let cur = src_with_cursor.find('▏').expect("cursor marker");
        let clean = src_with_cursor.replace('▏', "");
        let mut ov = DirtyOverlay::new();
        ov.insert(
            engine
                .parse_overlay_file(&app_lib, std::sync::Arc::from(clean.as_str()))
                .expect("overlay"),
        );
        let res = engine
            .complete_with_overlay_cancel(&app_lib, cur as u32, Some(&clean), Some(&ov), 50, None)
            .unwrap();
        (clean, cur as u32, ov, res)
    };

    // 1a. `bool` and `&bool` without parens (`.n`, `.no`, `.not`) must pick `!x` postfix and
    // NEVER leak `fake_anyhow::__private::not::Bool::not`!
    for snippet in [
        "fn f(x: bool) { let _: bool = x.n▏; }\n",
        "fn f(x: bool) { let _: bool = x.no▏; }\n",
        "fn f(x: bool) { let _: bool = x.not▏; }\n",
        "fn f(x: &bool) { let _: bool = x.not▏; }\n",
        "fn f(x: u8) { let _: u8 = x.not▏; }\n",
        "fn f(x: i32) { let _: i32 = x.not▏; }\n",
        "#[cfg(any())] use std::ops::Not;\nfn f(x: bool) { let _: bool = x.not▏; }\n",
    ] {
        let (_, _, _, res) = complete_case(snippet);
        let not_items: Vec<_> = res.items.iter().filter(|i| i.label == "not").collect();
        assert_eq!(
            not_items.len(),
            1,
            "expected single `!x` for {snippet:?}, got {not_items:?}"
        );
        assert_eq!(
            not_items[0].kind, "snippet",
            "expected postfix snippet for {snippet:?}"
        );
        assert_eq!(
            not_items[0].text_edit.as_ref().map(|e| e.new_text.as_str()),
            Some("!x"),
            "expected `!x` edit for {snippet:?}"
        );
    }

    // 1b. Complex postfix precedence (`x.not▏.then(|| 1)`) wraps as `(!x)`.
    {
        let (_, _, _, res) = complete_case("fn f(x: bool) { let _ = x.not▏.then(|| 1); }\n");
        let item = res
            .items
            .iter()
            .find(|i| i.label == "not")
            .expect("not postfix");
        assert_eq!(
            item.text_edit.as_ref().map(|e| e.new_text.as_str()),
            Some("(!x)")
        );
    }

    // 1c. `String` must reject `.not`.
    {
        let (_, _, _, res) = complete_case("fn f(x: String) { let _ = x.not▏; }\n");
        assert!(
            res.items.iter().all(|i| i.label != "not"),
            "String must not offer .not, got {:?}",
            res.items
        );
    }

    // 1d. Existing parens `x.not▏()` on `bool` and `&bool` must offer `Not::not` with auto-import
    // (`use std::ops::Not;`) and NO `!x` postfix (`!x()` would be E0618).
    for snippet in [
        "fn f(x: bool) { let _: bool = x.not▏(); }\n",
        "fn f(x: &bool) { let _: bool = x.not▏(); }\n",
    ] {
        let (clean, cur, ov, res) = complete_case(snippet);
        let item = res
            .items
            .iter()
            .find(|i| i.label == "not")
            .unwrap_or_else(|| panic!("missing `not` method for {snippet:?}"));
        assert_eq!(item.kind, "method");
        assert!(item.needs_import, "expected needs_import for {snippet:?}");
        assert!(
            item.insert_snippet.is_none(),
            "must not duplicate existing parens"
        );
        let edit = engine
            .compute_auto_import_edit_at(
                &app_lib,
                item.def_id.unwrap(),
                "not",
                cur,
                Some(&clean),
                Some(&ov),
            )
            .expect("auto-import for std::ops::Not");
        assert!(
            edit.new_text.contains("use std::ops::Not;"),
            "unexpected auto-import edit: {edit:?}"
        );
    }

    // 1e. Existing parens with inactive cfg `#[cfg(any())] use std::ops::Not;` must emit `as _`
    // so flipping the cfg never triggers E0252.
    {
        let (clean, cur, ov, res) = complete_case(
            "#[cfg(any())] use std::ops::Not;\nfn f(x: bool) { let _: bool = x.not▏(); }\n",
        );
        let item = res
            .items
            .iter()
            .find(|i| i.label == "not")
            .expect("not method");
        assert!(item.needs_import);
        let edit = engine
            .compute_auto_import_edit_at(
                &app_lib,
                item.def_id.unwrap(),
                "not",
                cur,
                Some(&clean),
                Some(&ov),
            )
            .expect("auto-import edit");
        assert!(
            edit.new_text.contains("use std::ops::Not as _;"),
            "expected `as _` collision-free import, got {edit:?}"
        );
    }

    // 1f. Active explicit / alias / anonymous `use std::ops::Not` keeps `needs_import: false`.
    for imp in [
        "use std::ops::Not;\n",
        "use std::ops::Not as Neg;\n",
        "use std::ops::Not as _;\n",
    ] {
        let snippet = format!("{imp}fn f(x: bool) {{ let _: bool = x.not▏; }}\n");
        let (_, _, _, res) = complete_case(&snippet);
        let item = res
            .items
            .iter()
            .find(|i| i.label == "not")
            .expect("not method");
        assert_eq!(item.kind, "method");
        assert!(!item.needs_import, "already in scope for {imp:?}");
    }

    // 2. Primitive full paths (`std::primitive::u8`, `core::primitive::u8`) + `struct u8;` shadow.
    for (label, snippet, expect_hit) in [
        (
            "asref_std_primitive_u8",
            "struct Port<T>(T);\nimpl<T> Port<T> where T: AsRef<[u8]> { fn process_item(&self) {} }\nfn inspect(x: Port<Vec<std::primitive::u8>>) { x.process_it▏; }\n",
            true,
        ),
        (
            "into_iter_std_primitive_u8",
            "struct Port<T>(T);\nimpl<T> Port<T> where T: IntoIterator<Item = u8> { fn process_item(&self) {} }\nfn inspect(x: Port<Vec<std::primitive::u8>>) { x.process_it▏; }\n",
            true,
        ),
        (
            "into_iter_core_primitive_u8",
            "struct Port<T>(T);\nimpl<T> Port<T> where T: IntoIterator<Item = core::primitive::u8> { fn process_item(&self) {} }\nfn inspect(x: Port<Vec<u8>>) { x.process_it▏; }\n",
            true,
        ),
        (
            "shadowed_struct_u8_mismatch",
            "struct u8;\nstruct Port<T>(T);\nimpl<T> Port<T> where T: AsRef<[u8]> { fn process_item(&self) {} }\nfn inspect(x: Port<Vec<std::primitive::u8>>) { x.process_it▏; }\n",
            false,
        ),
        (
            "shadowed_struct_u8_match_both_local",
            "struct u8;\nstruct Port<T>(T);\nimpl<T> Port<T> where T: AsRef<[u8]> { fn process_item(&self) {} }\nfn inspect(x: Port<Vec<u8>>) { x.process_it▏; }\n",
            true,
        ),
        (
            "different_module_u8_mismatch",
            "mod a { pub struct u8; }\nmod b { pub struct u8; }\nstruct Port<T>(T);\nimpl<T> Port<T> where T: AsRef<[a::u8]> { fn process_item(&self) {} }\nfn inspect(x: Port<Vec<b::u8>>) { x.process_it▏; }\n",
            false,
        ),
    ] {
        let (_, _, _, res) = complete_case(snippet);
        let hit = res.items.iter().any(|i| i.label == "process_item");
        assert_eq!(
            hit, expect_hit,
            "case `{label}` mismatch: items={:?}",
            res.items
        );
    }

    // 3. Anonymous import `use std::fmt::Display as _;` must NEVER rewrite type bound to `_`,
    // and must resolve a valid named `use std::fmt::Display;` preserving CRLF & UTF-16!
    for (label, snippet, expected_nl) in [
        (
            "anon_word_end",
            "mod example {\n    use std::fmt::Display as _;\n    fn show<T: Displa▏>() {}\n}\n",
            "\n",
        ),
        (
            "anon_mid_word",
            "mod example {\n    use std::fmt::Display as _;\n    fn show<T: Displa▏y>() {}\n}\n",
            "\n",
        ),
        (
            "anon_crlf_nonbmp",
            "mod example {\r\n    use std::fmt::Display as _;\r\n    /* 🧩 */ fn show<T: Displa▏y>() {}\r\n}\r\n",
            "\r\n",
        ),
    ] {
        let (clean, cur, ov, res) = complete_case(snippet);
        let disp = res
            .items
            .iter()
            .find(|i| i.label == "Display" && i.kind == "trait")
            .unwrap_or_else(|| panic!("missing Display trait for {label}"));
        assert!(
            disp.needs_import,
            "Display must need import for {label}: {disp:?}"
        );
        assert!(
            disp.text_edit.is_none(),
            "anonymous `as _` must not produce `_` text_edit for {label}: {disp:?}"
        );
        let edit = engine
            .compute_auto_import_edit_at(
                &app_lib,
                disp.def_id.unwrap(),
                "Display",
                cur,
                Some(&clean),
                Some(&ov),
            )
            .unwrap_or_else(|| panic!("missing auto-import edit for {label}"));
        assert!(
            edit.qualified_path.is_none(),
            "unexpected qualified_path for {label}: {edit:?}"
        );
        assert!(
            edit.new_text.contains("use std::fmt::Display;")
                && edit.new_text.ends_with(expected_nl),
            "unexpected import edit for {label}: {edit:?}"
        );
    }

    // Named alias `use std::fmt::Display as Shown;` continues to reuse `Shown` directly.
    {
        let (_, _, _, res) = complete_case(
            "mod example {\n    use std::fmt::Display as Shown;\n    fn show<T: Displa▏y>() {}\n}\n",
        );
        let disp = res
            .items
            .iter()
            .find(|i| i.label == "Display" && i.kind == "trait")
            .expect("Display trait");
        assert!(!disp.needs_import);
        assert_eq!(
            disp.text_edit.as_ref().map(|e| e.new_text.as_str()),
            Some("Shown")
        );
    }
}

#[test]
fn p1_risk_bounds_iter_refs_local_traits_array_len_and_non_adt_asref() {
    let dir = TempDir::new("p1_risk_bounds");
    fs::create_dir_all(dir.path.join("src")).unwrap();
    fs::write(
        dir.path.join("Cargo.toml"),
        "[package]\nname = \"risk_demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    let lib_rs = dir.path.join("src/lib.rs");
    fs::write(&lib_rs, "pub fn seed() {}\n").unwrap();

    let world_path = dir.path.join(".rsym/world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: dir.path.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: dir.path.join(".rsym/shards"),
        include_std: true,
        threads: 2,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world_path).unwrap();

    let check_case = |label: &str, src_with_cursor: &str, expect_hit: bool| {
        let cur = src_with_cursor.find('▏').expect("cursor marker");
        let clean = src_with_cursor.replace('▏', "");
        let mut ov = DirtyOverlay::new();
        ov.insert(
            engine
                .parse_overlay_file(&lib_rs, std::sync::Arc::from(clean.as_str()))
                .expect("overlay"),
        );
        let res = engine
            .complete_with_overlay_cancel(&lib_rs, cur as u32, Some(&clean), Some(&ov), 50, None)
            .unwrap();
        let hit = res.items.iter().any(|i| i.label == "process_item");
        assert_eq!(
            hit, expect_hit,
            "case `{label}` mismatch: items={:?}",
            res.items
        );
    };

    // 1. Iterator references & per-layer mutability (4 FPs fixed + positive controls preserved).
    for (label, src, expect) in [
        (
            "iter_mut_iter_ok",
            "struct Port<T>(T);\nimpl<T> Port<T> where T: IntoIterator<Item = &'static mut u16> { fn process_item(&self) {} }\nfn inspect(x: Port<&'static mut std::slice::IterMut<'static, u16>>) { x.process_it▏; }\n",
            true,
        ),
        (
            "iter_mut_iter_value_fp",
            "struct Port<T>(T);\nimpl<T> Port<T> where T: IntoIterator<Item = u16> { fn process_item(&self) {} }\nfn inspect(x: Port<&'static mut std::slice::IterMut<'static, u16>>) { x.process_it▏; }\n",
            false,
        ),
        (
            "iter_ref_iter_fp",
            "struct Port<T>(T);\nimpl<T> Port<T> where T: IntoIterator<Item = &'static u16> { fn process_item(&self) {} }\nfn inspect(x: Port<&'static std::slice::Iter<'static, u16>>) { x.process_it▏; }\n",
            false,
        ),
        (
            "iter_alias_double_ok",
            "use std::iter::IntoIterator as Walk;\ntype Sequence = &'static mut &'static mut std::ops::Range<i16>;\nstruct Port<T>(T);\nimpl<T> Port<T> where T: Walk { fn process_item(&self) {} }\nfn inspect(x: Port<Sequence>) { x.process_it▏; }\n",
            true,
        ),
        (
            "iter_alias_mut_shared_fp",
            "use std::iter::IntoIterator as Walk;\ntype Sequence = &'static mut &'static std::ops::Range<i16>;\nstruct Port<T>(T);\nimpl<T> Port<T> where T: Walk { fn process_item(&self) {} }\nfn inspect(x: Port<Sequence>) { x.process_it▏; }\n",
            false,
        ),
        (
            "iter_alias_rev_ok",
            "use std::iter::IntoIterator as Walk;\ntype Sequence = &'static mut std::iter::Rev<std::ops::Range<i32>>;\nstruct Port<T>(T);\nimpl<T> Port<T> where T: Walk { fn process_item(&self) {} }\nfn inspect(x: Port<Sequence>) { x.process_it▏; }\n",
            true,
        ),
        (
            "iter_alias_shared_rev_fp",
            "use std::iter::IntoIterator as Walk;\ntype Sequence = &'static std::iter::Rev<std::ops::Range<i32>>;\nstruct Port<T>(T);\nimpl<T> Port<T> where T: Walk { fn process_item(&self) {} }\nfn inspect(x: Port<Sequence>) { x.process_it▏; }\n",
            false,
        ),
        // 2. Local trait bounds: absent, present, moved elsewhere, cfg-disabled, and re-enabled.
        (
            "local_absent_fp",
            "mod domain { pub struct Header; pub struct Footer; }\ntrait Pass {}\nstruct Port<T>(T);\nimpl<T> Port<T> where T: Pass { fn process_item(&self) {} }\nfn inspect(x: Port<domain::Header>) { x.process_it▏; }\n",
            false,
        ),
        (
            "local_present_ok",
            "mod domain { pub struct Header; pub struct Footer; }\ntrait Pass {}\nimpl Pass for domain::Header {}\nstruct Port<T>(T);\nimpl<T> Port<T> where T: Pass { fn process_item(&self) {} }\nfn inspect(x: Port<domain::Header>) { x.process_it▏; }\n",
            true,
        ),
        (
            "local_elsewhere_fp",
            "mod domain { pub struct Header; pub struct Footer; }\ntrait Pass {}\nimpl Pass for domain::Footer {}\nstruct Port<T>(T);\nimpl<T> Port<T> where T: Pass { fn process_item(&self) {} }\nfn inspect(x: Port<domain::Header>) { x.process_it▏; }\n",
            false,
        ),
        (
            "local_disabled_fp",
            "mod domain { pub struct Header; pub struct Footer; }\ntrait Pass {}\n#[cfg(any())] impl Pass for domain::Header {}\nstruct Port<T>(T);\nimpl<T> Port<T> where T: Pass { fn process_item(&self) {} }\nfn inspect(x: Port<domain::Header>) { x.process_it▏; }\n",
            false,
        ),
        (
            "local_reenabled_ok",
            "mod domain { pub struct Header; pub struct Footer; }\ntrait Pass {}\n#[cfg(all())] impl Pass for domain::Header {}\nstruct Port<T>(T);\nimpl<T> Port<T> where T: Pass { fn process_item(&self) {} }\nfn inspect(x: Port<domain::Header>) { x.process_it▏; }\n",
            true,
        ),
        // 3. Array lengths: known 2 vs 3 rejected, unknown const param stays conservative.
        (
            "length_view_two_ok",
            "struct Port<T>(T);\nimpl<T> Port<T> where T: AsRef<[[u8; 2]]> { fn process_item(&self) {} }\nfn inspect(x: Port<Vec<[u8; 2]>>) { x.process_it▏; }\n",
            true,
        ),
        (
            "length_view_three_fp",
            "struct Port<T>(T);\nimpl<T> Port<T> where T: AsRef<[[u8; 3]]> { fn process_item(&self) {} }\nfn inspect(x: Port<Vec<[u8; 2]>>) { x.process_it▏; }\n",
            false,
        ),
        (
            "length_elem_two_ok",
            "struct Port<T>(T);\nimpl<T> Port<T> where T: IntoIterator<Item = [u8; 2]> { fn process_item(&self) {} }\nfn inspect(x: Port<Vec<[u8; 2]>>) { x.process_it▏; }\n",
            true,
        ),
        (
            "length_elem_three_fp",
            "struct Port<T>(T);\nimpl<T> Port<T> where T: IntoIterator<Item = [u8; 3]> { fn process_item(&self) {} }\nfn inspect(x: Port<Vec<[u8; 2]>>) { x.process_it▏; }\n",
            false,
        ),
        (
            "length_unknown_const_conservative",
            "struct Port<T>(T);\nimpl<T, const N: usize> Port<T> where T: AsRef<[[u8; N]]> { fn process_item(&self) {} }\nfn inspect(x: Port<Vec<[u8; 2]>>) { x.process_it▏; }\n",
            true,
        ),
        // 4. Orphan-rule-legal concrete `AsRef<LocalMark>` on primitives & tuples (2 FNs fixed).
        (
            "impl_for_primitive_ok",
            "struct Mark; impl AsRef<Mark> for u8 { fn as_ref(&self) -> &Mark { &Mark } }\nstruct Port<T>(T);\nimpl<T> Port<T> where T: AsRef<Mark> { fn process_item(&self) {} }\nfn inspect(x: Port<u8>) { x.process_it▏; }\n",
            true,
        ),
        (
            "impl_for_primitive_wrong_type",
            "struct Mark; impl AsRef<Mark> for u8 { fn as_ref(&self) -> &Mark { &Mark } }\nstruct Port<T>(T);\nimpl<T> Port<T> where T: AsRef<Mark> { fn process_item(&self) {} }\nfn inspect(x: Port<u16>) { x.process_it▏; }\n",
            false,
        ),
        (
            "impl_for_pair_ok",
            "struct Mark; impl AsRef<Mark> for (u8, u8) { fn as_ref(&self) -> &Mark { &Mark } }\nstruct Port<T>(T);\nimpl<T> Port<T> where T: AsRef<Mark> { fn process_item(&self) {} }\nfn inspect(x: Port<(u8, u8)>) { x.process_it▏; }\n",
            true,
        ),
        (
            "impl_for_pair_wrong_elem",
            "struct Mark; impl AsRef<Mark> for (u8, u8) { fn as_ref(&self) -> &Mark { &Mark } }\nstruct Port<T>(T);\nimpl<T> Port<T> where T: AsRef<Mark> { fn process_item(&self) {} }\nfn inspect(x: Port<(u8, i8)>) { x.process_it▏; }\n",
            false,
        ),
    ] {
        check_case(label, src, expect);
    }
}

#[test]
fn p1_unimported_cross_crate_trait_deref_prefix_collision_e0034_and_dirty_super_glob() {
    let dir = TempDir::new("p1_section5_unimported");
    for m in ["contract", "model", "client"] {
        fs::create_dir_all(dir.path.join(m).join("src")).unwrap();
    }
    fs::write(
        dir.path.join("Cargo.toml"),
        "[workspace]\nmembers = [\"contract\", \"model\", \"client\"]\nresolver = \"2\"\n",
    )
    .unwrap();
    fs::write(
        dir.path.join("contract/Cargo.toml"),
        "[package]\nname = \"contract\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(
        dir.path.join("model/Cargo.toml"),
        "[package]\nname = \"model\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\ncontract = { path = \"../contract\" }\n",
    )
    .unwrap();
    fs::write(
        dir.path.join("client/Cargo.toml"),
        "[package]\nname = \"client\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\ncontract = { path = \"../contract\" }\nmodel = { path = \"../model\" }\n",
    )
    .unwrap();
    fs::write(
        dir.path.join("contract/src/lib.rs"),
        r#"pub trait Pausable {
    fn resume(&self) -> Result<(), ()> { Ok(()) }
}
pub trait Other {
    fn resume(&self) -> Result<(), ()> { Err(()) }
}
"#,
    )
    .unwrap();
    fs::write(
        dir.path.join("model/src/lib.rs"),
        r#"pub struct Device;
impl contract::Pausable for Device {}
pub struct DualDev;
impl contract::Pausable for DualDev {}
impl contract::Other for DualDev {}
pub struct OverrideDev;
impl contract::Pausable for OverrideDev {
    fn resume(&self) -> Result<(), ()> { Ok(()) }
}
pub struct Unrelated;
"#,
    )
    .unwrap();
    let client_lib = dir.path.join("client/src/lib.rs");
    fs::write(&client_lib, "pub fn seed() {}\n").unwrap();

    let world_path = dir.path.join(".rsym/world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: dir.path.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: dir.path.join(".rsym/shards"),
        include_std: true,
        threads: 2,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world_path).unwrap();

    let complete_case = |src_with_cursor: &str| {
        let cur = src_with_cursor.find('▏').expect("cursor marker");
        let clean = src_with_cursor.replace('▏', "");
        let mut ov = DirtyOverlay::new();
        ov.insert(
            engine
                .parse_overlay_file(&client_lib, std::sync::Arc::from(clean.as_str()))
                .expect("overlay"),
        );
        let res = engine
            .complete_with_overlay_cancel(
                &client_lib,
                cur as u32,
                Some(&clean),
                Some(&ov),
                50,
                None,
            )
            .unwrap();
        (clean, cur as u32, ov, res)
    };

    // 1. In-scope `use contract::Pausable;`: top completion, Self = Device hover, def in contract.
    {
        let src = "mod q {\n    use contract::Pausable;\n    pub fn run(x: std::sync::Arc<std::sync::Mutex<model::Device>>) -> Result<(), ()> {\n        x.lock().unwrap().resume()\n    }\n}\n";
        let mut ov = DirtyOverlay::new();
        ov.insert(
            engine
                .parse_overlay_file(&client_lib, std::sync::Arc::from(src))
                .unwrap(),
        );
        let pos = src.find("resume()").unwrap() as u32 + 2;
        let defs = engine
            .goto_def_with_overlay(&client_lib, pos, Some(src), Some(&ov))
            .unwrap();
        assert_eq!(defs.len(), 1);
        assert_eq!(defs[0].crate_name, "contract");
        let hov = engine
            .hover_with_overlay(&client_lib, pos, Some(src), Some(&ov))
            .unwrap()
            .expect("hover");
        assert!(
            hov.def.signature.contains("Result<(), ()>")
                && hov
                    .instantiated_type
                    .as_deref()
                    .unwrap_or("")
                    .contains("Self = Device"),
            "unexpected hover: {hov:?}"
        );
    }

    // 2. Unimported `Arc<Mutex<Device>>` and `&Mutex<Device>` across r, re, res, resu, resum.
    for pref in ["r", "re", "res", "resu", "resum"] {
        for sig in [
            "std::sync::Arc<std::sync::Mutex<model::Device>>",
            "&std::sync::Mutex<model::Device>",
        ] {
            let snip = format!(
                "mod q {{\n    pub fn run(x: {sig}) -> Result<(), ()> {{\n        x.lock().unwrap().{pref}▏()\n    }}\n}}\n"
            );
            let (clean, cur, ov, res) = complete_case(&snip);
            let item = res
                .items
                .iter()
                .find(|i| i.label == "resume")
                .unwrap_or_else(|| {
                    panic!(
                        "missing resume for `{sig}` prefix `{pref}`: {:?}",
                        res.items
                    )
                });
            assert!(item.needs_import, "must need import for `{sig}` `{pref}`");
            assert!(
                item.insert_snippet.is_none(),
                "must preserve existing parens"
            );
            let edit = engine
                .compute_auto_import_edit_at(
                    &client_lib,
                    item.def_id.unwrap(),
                    "resume",
                    cur,
                    Some(&clean),
                    Some(&ov),
                )
                .expect("auto-import edit");
            assert!(
                edit.new_text.contains("use contract::Pausable;"),
                "unexpected import edit: {edit:?}"
            );
        }
    }

    // 3. Inherent prefix collision (`similar::A::reset`) must NOT block unimported `Pausable::resume`!
    for pref in ["re", "res", "resu", "resum"] {
        let snip = format!(
            "mod similar {{\n    pub struct A;\n    impl A {{ fn reset(&self) {{}} }}\n    impl contract::Pausable for A {{}}\n    pub fn f(x: A) -> Result<(), ()> {{ x.{pref}▏() }}\n}}\n"
        );
        let (clean, cur, ov, res) = complete_case(&snip);
        let item = res
            .items
            .iter()
            .find(|i| i.label == "resume")
            .unwrap_or_else(|| {
                panic!(
                    "missing resume on similar::A prefix `{pref}`: {:?}",
                    res.items
                )
            });
        assert!(item.needs_import);
        let edit = engine
            .compute_auto_import_edit_at(
                &client_lib,
                item.def_id.unwrap(),
                "resume",
                cur,
                Some(&clean),
                Some(&ov),
            )
            .expect("auto-import inside mod similar");
        assert!(edit.new_text.contains("use contract::Pausable;"));
    }

    // 4. `Unrelated` must reject `resume`.
    {
        let (_, _, _, res) = complete_case(
            "mod q {\n    pub fn run(x: model::Unrelated) {\n        x.res▏()\n    }\n}\n",
        );
        assert!(
            res.items.iter().all(|i| i.label != "resume"),
            "Unrelated must not offer resume: {:?}",
            res.items
        );
    }

    // 5. E0034 ambiguity (`DualDev` + both `Pausable` & `Other` imported) must NOT return a single
    //    wrong definition, while UFCS disambiguates strictly to `Other::resume` and `OverrideDev`
    //    jumps to the explicit override in `model`.
    {
        let src = r#"mod q {
    use contract::{Pausable, Other};
    pub fn ambig(x: std::sync::Arc<std::sync::Mutex<model::DualDev>>) -> Result<(), ()> {
        x.lock().unwrap().resume()
    }
    pub fn ufcs(x: std::sync::Arc<std::sync::Mutex<model::DualDev>>) -> Result<(), ()> {
        contract::Other::resume(&*x.lock().unwrap())
    }
    pub fn over(x: std::sync::Arc<std::sync::Mutex<model::OverrideDev>>) -> Result<(), ()> {
        x.lock().unwrap().resume()
    }
}
"#;
        let mut ov = DirtyOverlay::new();
        ov.insert(
            engine
                .parse_overlay_file(&client_lib, std::sync::Arc::from(src))
                .unwrap(),
        );
        let p_amb = src.find("x.lock().unwrap().resume()").unwrap() as u32
            + "x.lock().unwrap().".len() as u32
            + 2;
        let d_amb = engine
            .goto_def_with_overlay(&client_lib, p_amb, Some(src), Some(&ov))
            .unwrap();
        assert_ne!(
            d_amb.len(),
            1,
            "E0034 ambiguous call must not return a single definition: {d_amb:?}"
        );
        let p_ufcs = src.find("contract::Other::resume").unwrap() as u32
            + "contract::Other::".len() as u32
            + 2;
        let d_ufcs = engine
            .goto_def_with_overlay(&client_lib, p_ufcs, Some(src), Some(&ov))
            .unwrap();
        assert_eq!(d_ufcs.len(), 1);
        assert_eq!(d_ufcs[0].crate_name, "contract");
        let p_over = src.rfind("x.lock().unwrap().resume()").unwrap() as u32
            + "x.lock().unwrap().".len() as u32
            + 2;
        let d_over = engine
            .goto_def_with_overlay(&client_lib, p_over, Some(src), Some(&ov))
            .unwrap();
        assert_eq!(d_over.len(), 1);
        assert_eq!(d_over[0].crate_name, "model");
    }

    // 6. Same-name struct collision (`struct Pausable;`) emits anonymous `use contract::Pausable as _;`.
    {
        let (clean, cur, ov, res) = complete_case(
            "mod q {\n    struct Pausable;\n    pub fn run(x: std::sync::Arc<std::sync::Mutex<model::Device>>) -> Result<(), ()> {\n        x.lock().unwrap().res▏()\n    }\n}\n",
        );
        let item = res
            .items
            .iter()
            .find(|i| i.label == "resume")
            .expect("resume");
        let edit = engine
            .compute_auto_import_edit_at(
                &client_lib,
                item.def_id.unwrap(),
                "resume",
                cur,
                Some(&clean),
                Some(&ov),
            )
            .expect("as _ import edit");
        assert!(
            edit.new_text.contains("use contract::Pausable as _;"),
            "expected anonymous `as _` import on struct collision, got: {edit:?}"
        );
    }

    // 7. DirtyOverlay `use super::*;` inside an inline module of `src/lib.rs` resolves parent imports.
    {
        let (_, _, _, res) = complete_case(
            "use std::sync::{Arc, Mutex};\nuse model::Device;\nmod q {\n    use super::*;\n    pub fn run(x: Arc<Mutex<Device>>) -> Result<(), ()> {\n        x.lock().unwrap().res▏()\n    }\n}\n",
        );
        assert!(
            res.items.iter().any(|i| i.label == "resume"),
            "dirty inline mod `use super::*;` must resolve Arc<Mutex<Device>> and find resume: {:?}",
            res.items
        );
    }
}

#[test]
fn reading_inlays_dyn_trait_inherent_downcast_ref_and_closure_ret_result_alias() {
    let dir = TempDir::new("reading_inlays_dyn_err_and_closure_ret");
    fs::create_dir_all(dir.path.join("src")).unwrap();
    fs::write(
        dir.path.join("Cargo.toml"),
        "[package]\nname = \"inlay_demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    let lib_src = r#"use std::error::Error as StdError;

pub struct Chain<'a>(Option<&'a (dyn StdError + 'static)>);
impl<'a> Iterator for Chain<'a> {
    type Item = &'a (dyn StdError + 'static);
    fn next(&mut self) -> Option<Self::Item> { self.0.take() }
}

pub fn check_chain(ch: Chain<'_>) {
    for cause in ch {
        if let Some(ioerr) = cause.downcast_ref::<std::io::Error>() {
            let _ = ioerr.kind();
        }
    }
}

pub fn check_spawn() {
    let print_thread = std::thread::spawn(move || -> std::io::Result<()> {
        Ok(())
    });
    if let Err(err) = print_thread.join().unwrap() {
        let _ = err.kind();
    }
}
"#;
    let lib_rs = dir.path.join("src/lib.rs");
    fs::write(&lib_rs, lib_src).unwrap();

    let world_path = dir.path.join(".rsym/world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: dir.path.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: dir.path.join(".rsym/shards"),
        include_std: true,
        threads: 2,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world_path).unwrap();

    let hints = engine
        .inlay_hints_with_overlay(&lib_rs, 0, lib_src.len() as u32, Some(lib_src), None)
        .unwrap();
    let hint_after = |needle: &str| -> Option<String> {
        let off = (lib_src.find(needle).unwrap() + needle.len()) as u32;
        hints
            .iter()
            .find(|h| h.byte_offset == off)
            .map(|h| h.label.clone())
    };
    assert_eq!(
        hint_after("Some(ioerr").as_deref(),
        Some(": &Error"),
        "dyn Error::downcast_ref must infer ioerr: &Error; hints={hints:?}"
    );
    assert_eq!(
        hint_after("Err(err").as_deref(),
        Some(": Error"),
        "closure explicit -> std::io::Result<()> + join().unwrap() must infer err: Error; hints={hints:?}"
    );
    let dc_off = (lib_src.find("downcast_ref").unwrap() + 2) as u32;
    let dc_defs = engine.goto_def_at_offset(&lib_rs, dc_off, None).unwrap();
    assert!(
        dc_defs.iter().any(|d| d.name == "downcast_ref"),
        "downcast_ref on &dyn Error must resolve definition: {dc_defs:?}"
    );
}

#[test]
fn shard_isolation_orphan_bounds_and_custom_same_name_debug_trait() {
    let dir = TempDir::new("rsym-shard-iso");
    fs::write(
        dir.path.join("Cargo.toml"),
        "[workspace]\nmembers = [\"noise_a\", \"noise_b\", \"custom_dbg\", \"app\"]\nresolver = \"2\"\n",
    )
    .unwrap();
    for pkg in ["noise_a", "noise_b", "custom_dbg"] {
        fs::create_dir_all(dir.path.join(pkg).join("src")).unwrap();
        fs::write(
            dir.path.join(pkg).join("Cargo.toml"),
            format!("[package]\nname = \"{pkg}\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"),
        )
        .unwrap();
    }
    fs::write(
        dir.path.join("noise_a/src/lib.rs"),
        r#"pub struct NoiseMark;
static NM: NoiseMark = NoiseMark;
impl AsRef<NoiseMark> for String {
    fn as_ref(&self) -> &NoiseMark { &NM }
}
pub struct NoiseSend(pub u32);
unsafe impl Send for NoiseSend {}
pub trait NoiseSliceExt {
    fn noise_slice_only(&self) -> usize;
}
impl NoiseSliceExt for [u8] {
    fn noise_slice_only(&self) -> usize { self.len() }
}
"#,
    )
    .unwrap();
    fs::write(
        dir.path.join("noise_b/src/lib.rs"),
        r#"pub struct NoiseOther;
unsafe impl Send for NoiseOther {}
"#,
    )
    .unwrap();
    fs::write(
        dir.path.join("custom_dbg/src/lib.rs"),
        r#"pub trait Debug {
    fn custom_dbg_method(&self) -> u32 { 42 }
}
"#,
    )
    .unwrap();
    fs::create_dir_all(dir.path.join("app/src")).unwrap();
    fs::write(
        dir.path.join("app/Cargo.toml"),
        r#"[package]
name = "app"
version = "0.1.0"
edition = "2021"

[dependencies]
noise_a = { path = "../noise_a" }
noise_b = { path = "../noise_b" }
custom_dbg = { path = "../custom_dbg" }
"#,
    )
    .unwrap();
    let app_lib = dir.path.join("app/src/lib.rs");
    let app_src = r#"#[derive(Debug)]
pub struct AppObj;
impl AppObj {
    pub fn app_method(&self) -> u32 { 1 }
}

pub struct AppMark;
static AM: AppMark = AppMark;
impl AsRef<AppMark> for String {
    fn as_ref(&self) -> &AppMark { &AM }
}
pub struct Wrap<T>(T);
impl<T: AsRef<AppMark>> Wrap<T> {
    pub fn asref_ok(&self) {}
}

mod custom_send {
    pub trait Send {}
    pub struct LocalPlain;
    pub struct LocalWrap<T>(T);
    impl<T: Send> LocalWrap<T> {
        pub fn local_only(&self) {}
    }
    pub fn check(w: LocalWrap<std::rc::Rc<u32>>, p: LocalWrap<LocalPlain>) {
        w.local_on;
        p.local_on;
    }
}

pub struct CustomObj;
impl custom_dbg::Debug for CustomObj {}

pub fn probe_isolated(o: &AppObj, v: &mut Vec<u8>, w: Wrap<String>) {
    let _ = o.app_me;
    let _ = v.pu;
    w.asref_o;
}

pub fn probe_custom_dbg(c: &CustomObj) {
    let _ = c.custom_db;
}
"#;
    fs::write(&app_lib, app_src).unwrap();

    let world_path = dir.path.join(".rsym/world.ridx");
    rsym_index::index_workspace(&rsym_index::IndexOptions {
        manifest_path: dir.path.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: dir.path.join(".rsym/shards"),
        include_std: true,
        threads: 2,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world_path).unwrap();
    let crate_id_of = |name: &str| -> u16 {
        (0..engine.world().crates().len() as u16)
            .find(|&cid| engine.world().crate_name(cid) == name)
            .unwrap()
    };
    let noise_a_cid = crate_id_of("noise_a");
    let noise_b_cid = crate_id_of("noise_b");

    // 1. Run completions on `AppObj`, `Vec<u8>`, `Wrap<String>`, and custom `trait Send`:
    //    none of these may open unrelated `noise_a` or `noise_b` shards!
    let complete_at = |needle: &str| {
        let off = (app_src.find(needle).unwrap() + needle.len()) as u32;
        engine
            .complete_with_overlay_cancel(&app_lib, off, Some(app_src), None, 64, None)
            .unwrap()
    };
    let r_obj = complete_at("o.app_me");
    assert!(
        r_obj.items.iter().any(|i| i.label == "app_method"),
        "expected AppObj::app_method: {r_obj:?}"
    );
    let r_vec = complete_at("v.pu");
    assert!(
        r_vec.items.iter().any(|i| i.label == "push"),
        "expected Vec::push: {r_vec:?}"
    );
    let r_asref = complete_at("w.asref_o");
    assert!(
        r_asref.items.iter().any(|i| i.label == "asref_ok"),
        "expected Wrap<String>::asref_ok via local AsRef<AppMark>: {r_asref:?}"
    );
    let r_send = complete_at("w.local_on");
    assert!(
        r_send.items.iter().any(|i| i.label == "local_only"),
        "local custom trait Send must not conflate Rc<u32> with !std::marker::Send: {r_send:?}"
    );
    let r_send_plain = complete_at("p.local_on");
    assert!(
        !r_send_plain.items.iter().any(|i| i.label == "local_only"),
        "local custom trait Send with no impl for LocalPlain must filter local_only: {r_send_plain:?}"
    );
    let loaded_before_noise = engine.cache().loaded_shard_count();
    // Opening noise_a / noise_b now should strictly increase loaded_shard_count (proving neither
    // was faulted in by any of the 4 completions above!).
    assert!(engine.cache().get_shard(noise_a_cid).is_some());
    assert!(engine.cache().get_shard(noise_b_cid).is_some());
    assert_eq!(
        engine.cache().loaded_shard_count(),
        loaded_before_noise + 2,
        "noise_a and noise_b shards must NOT be opened by AppObj/Vec/AsRef/local-Send completions"
    );

    // 2. A workspace trait that shares a canonical stdlib name (`custom_dbg::Debug`) must STILL
    //    be discovered as an unimported trait method (never falsely suppressed by std fast-path).
    let r_cdbg = complete_at("c.custom_db");
    let cdbg_item = r_cdbg
        .items
        .iter()
        .find(|i| i.label == "custom_dbg_method")
        .expect("custom workspace trait named Debug must still be discovered");
    assert!(
        cdbg_item.needs_import,
        "unimported custom_dbg::Debug::custom_dbg_method must set needs_import=true"
    );
}

#[test]
fn unresolved_receiver_method_call_never_jumps_via_fst_fallback() {
    let lib_src = r#"pub struct Alpha;
impl Alpha {
    pub fn clear(&mut self) {}
}

pub struct Beta;
impl Beta {
    pub fn clear(&mut self) {}
}

pub struct Chained;
impl Chained {
    pub fn missing_dep(&mut self) -> missing_crate::Printer {
        todo!()
    }
}

pub fn check(a: &mut Alpha, b: &mut Beta, c: &mut Chained, patset: missing_crate::PatternSet) {
    a.clear();
    b.clear();
    c.missing_dep().clear();
    patset.clear();
}
"#;
    let (_tmp, ws, world_p) =
        index_temp_crate("no_method_fst_fallback", &[("src/lib.rs", lib_src)]);
    let engine = NavEngine::open(&world_p).unwrap();
    let lib_p = ws.join("src/lib.rs");

    // Proven receivers resolve uniquely to their exact `clear` definition.
    let alpha_def_line = lib_src
        .lines()
        .position(|l| l.contains("pub fn clear(&mut self)"))
        .unwrap() as u32
        + 1;
    let beta_def_line = lib_src
        .lines()
        .enumerate()
        .filter(|(_, l)| l.contains("pub fn clear(&mut self)"))
        .last()
        .unwrap()
        .0 as u32
        + 1;
    assert_ne!(alpha_def_line, beta_def_line);

    let a_off = byte_of_sub_in(lib_src, "a.clear()", "clear");
    let a_defs = engine
        .goto_def_with_overlay(&lib_p, a_off, None, None)
        .unwrap();
    assert_eq!(
        a_defs.len(),
        1,
        "a.clear() must resolve uniquely: {a_defs:?}"
    );
    assert_eq!(a_defs[0].location.line, alpha_def_line);

    let b_off = byte_of_sub_in(lib_src, "b.clear()", "clear");
    let b_defs = engine
        .goto_def_with_overlay(&lib_p, b_off, None, None)
        .unwrap();
    assert_eq!(
        b_defs.len(),
        1,
        "b.clear() must resolve uniquely: {b_defs:?}"
    );
    assert_eq!(b_defs[0].location.line, beta_def_line);

    // Unresolved receivers (missing external dependency types) MUST return empty for goto_def,
    // goto_declaration, and goto_type_def — never unrelated `Alpha::clear`/`Beta::clear`!
    for call in ["c.missing_dep().clear()", "patset.clear()"] {
        let off = byte_of_sub_in(lib_src, call, "clear");
        let defs = engine
            .goto_def_with_overlay(&lib_p, off, None, None)
            .unwrap();
        assert!(
            defs.is_empty(),
            "{call} must not fall back to unrelated clear() definitions: {defs:?}"
        );
        let decls = engine
            .goto_declaration_with_overlay(&lib_p, off, None, None)
            .unwrap();
        assert!(
            decls.is_empty(),
            "{call} declaration must not fall back to unrelated clear(): {decls:?}"
        );
        let tdefs = engine
            .goto_type_def_with_overlay(&lib_p, off, None, None)
            .unwrap();
        assert!(
            tdefs.is_empty(),
            "{call} type_def must not fall back to unrelated clear(): {tdefs:?}"
        );
    }

    // Explicit symbol search still finds both `clear` methods globally.
    let syms = engine.search_symbols("clear", true, 16);
    assert_eq!(
        syms.len(),
        2,
        "explicit symbol search should still list both clear defs: {syms:?}"
    );
}

#[test]
fn generic_param_assoc_paths_and_primitive_u8_max_with_negative_guards() {
    let lib_src = r#"pub trait Mark { fn ping_mark()->u32{1} const MY_TAG:u32=1; type Item; }
fn run<T:Mark>() {
    let _ = T::ping_mark();
    let _ = T::MY_TAG;
    let _ = core::mem::size_of::<Option<T::Item>>();
    let _ = <T as Mark>::ping_mark();
    let _ = <T as Mark>::MY_TAG;
}
fn foo<V>() where V:Mark {
    let _ = V::ping_mark();
    let _ = V::MY_TAG;
    let _ = core::primitive::u8::MAX;
    let _ = ::core::primitive::u8::MAX;
    let _ = u8::MAX;
}

pub trait SubMark: Mark {}
fn via_super<T: SubMark>() {
    let _ = T::ping_mark();
    let _ = T::MY_TAG;
    let _ = core::mem::size_of::<Option<T::Item>>();
}

// Cyclic super-traits must never overflow or hang.
pub trait CycA: CycB {}
pub trait CycB: CycA {}
fn via_cyc<T: CycA>() {
    let _ = T::missing_cyc();
}

// Multiple valid bounds: both targets returned when ambiguous, unique when distinct.
pub trait Extra { fn ping_mark() -> u32 { 2 } fn only_extra() -> u32 { 9 } }
fn multi_bound<T: Mark + Extra>() {
    let _ = T::ping_mark();
    let _ = T::only_extra();
}

// Inner generic parameter shadows outer impl generic parameter (unbounded inner T must NOT inherit Mark!).
pub struct Boxed<T>(T);
impl<T: Mark> Boxed<T> {
    fn inherited(&self) { let _ = T::ping_mark(); }
    fn shadowed<T>(&self) { let _ = T::ping_mark(); }
}

// Negative controls: unbound generic, unrelated same-name trait in another mod, wrong alias, disabled cfg, shadowed core.
mod other {
    pub trait Mark { fn other_only() -> u32 { 7 } }
    pub struct NotATrait;
}
#[cfg(any())]
pub trait DisabledTrait { fn disabled_fn() -> u32 { 0 } }
use other::NotATrait as WrongAlias;

fn negatives<U, W: WrongAlias, D: DisabledTrait>() {
    let _ = U::ping_mark();
    let _ = U::other_only();
    let _ = W::ping_mark();
    let _ = D::disabled_fn();
    let _ = ghost::member_unique_47();
}

mod shadow_core_mod {
    pub mod core {
        pub mod primitive {
            pub struct u8;
        }
    }
    pub fn check() {
        let _ = core::primitive::u8::MAX;
    }
}
"#;
    let dir = TempDir::new("generic_param_and_prim_max");
    let ws = dir.path.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"gen_test\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    let lib_p = ws.join("src/lib.rs");
    fs::write(&lib_p, lib_src).unwrap();
    let world_p = ws.join(".rsym/world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_p.clone(),
        shards_dir: dir.path.join("shards"),
        include_std: true,
        threads: 2,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world_p).unwrap();

    let defs_at = |needle: &str, tok: &str| {
        let off = byte_of_sub_in(lib_src, needle, tok);
        engine
            .goto_def_with_overlay(&lib_p, off, None, None)
            .unwrap()
    };

    // 1. All 7 nav9 generic probes resolve uniquely to line 1 of src/lib.rs!
    for (needle, tok, expect_name) in [
        ("let _ = T::ping_mark();", "ping_mark", "ping_mark"),
        ("let _ = T::MY_TAG;", "MY_TAG", "MY_TAG"),
        ("Option<T::Item>", "Item", "Item"),
        ("<T as Mark>::ping_mark()", "ping_mark", "ping_mark"),
        ("<T as Mark>::MY_TAG;", "MY_TAG", "MY_TAG"),
        ("let _ = V::ping_mark();", "ping_mark", "ping_mark"),
        ("let _ = V::MY_TAG;", "MY_TAG", "MY_TAG"),
    ] {
        let hits = defs_at(needle, tok);
        assert_eq!(
            hits.len(),
            1,
            "expected unique hit for {needle}, got: {hits:?}"
        );
        assert_eq!(hits[0].name, expect_name);
        assert_eq!(hits[0].location.line, 1);
    }

    // 2. Super-trait traversal works for fn, const, and associated type.
    for (needle, tok) in [
        (
            "fn via_super<T: SubMark>() {\n    let _ = T::ping_mark();",
            "ping_mark",
        ),
        (
            "fn via_super<T: SubMark>() {\n    let _ = T::ping_mark();\n    let _ = T::MY_TAG;",
            "MY_TAG",
        ),
        (
            "via_super<T: SubMark>() {\n    let _ = T::ping_mark();\n    let _ = T::MY_TAG;\n    let _ = core::mem::size_of::<Option<T::Item>>();",
            "Item",
        ),
    ] {
        let hits = defs_at(needle, tok);
        assert_eq!(hits.len(), 1, "super-trait {tok}: {hits:?}");
        assert_eq!(hits[0].location.line, 1);
    }

    // 3. Cyclic super-traits return empty without hanging.
    assert!(defs_at("T::missing_cyc()", "missing_cyc").is_empty());

    // 4. Multiple bounds: ambiguous `ping_mark` returns both, distinct `only_extra` returns 1.
    let multi_ambig = defs_at(
        "fn multi_bound<T: Mark + Extra>() {\n    let _ = T::ping_mark();",
        "ping_mark",
    );
    assert_eq!(
        multi_ambig.len(),
        2,
        "multi_bound ping_mark: {multi_ambig:?}"
    );
    let multi_uniq = defs_at("T::only_extra()", "only_extra");
    assert_eq!(
        multi_uniq.len(),
        1,
        "multi_bound only_extra: {multi_uniq:?}"
    );

    // 5. Impl generic inheritance vs inner shadowing.
    assert_eq!(
        defs_at(
            "fn inherited(&self) { let _ = T::ping_mark(); }",
            "ping_mark"
        )
        .len(),
        1
    );
    assert!(
        defs_at(
            "fn shadowed<T>(&self) { let _ = T::ping_mark(); }",
            "ping_mark"
        )
        .is_empty(),
        "inner unbounded <T> must shadow outer impl<T: Mark>"
    );

    // 6. Negative controls: unbound generic, wrong alias, disabled cfg, ghost path.
    for (needle, tok) in [
        ("U::ping_mark()", "ping_mark"),
        ("U::other_only()", "other_only"),
        ("W::ping_mark()", "ping_mark"),
        ("D::disabled_fn()", "disabled_fn"),
        ("ghost::member_unique_47()", "member_unique_47"),
    ] {
        let hits = defs_at(needle, tok);
        assert!(
            hits.is_empty(),
            "negative {needle} must be empty, got: {hits:?}"
        );
    }

    // 7. Primitive `core::primitive::u8::MAX`, `::core::primitive::u8::MAX`, `u8::MAX` resolve
    //    to real `core` u8 MAX (macro def + `impl u8` expansion site, never f32/f64/u16/char/etc.),
    //    while shadowed `mod core` returns empty!
    for needle in [
        "let _ = core::primitive::u8::MAX;",
        "let _ = ::core::primitive::u8::MAX;",
        "let _ = u8::MAX;",
    ] {
        let hits = defs_at(needle, "MAX");
        assert!(
            !hits.is_empty() && hits.len() <= 2,
            "{needle} must resolve to real u8::MAX in sysroot core (1..=2 targets): {hits:?}"
        );
        for h in &hits {
            assert_eq!(h.crate_name, "core", "u8::MAX must be in core: {h:?}");
            assert_eq!(h.name, "MAX");
            assert!(
                Path::new(&h.location.file).ends_with("num/mod.rs")
                    || Path::new(&h.location.file).ends_with("num/uint_macros.rs"),
                "u8::MAX must point to u8 impl in core/src/num/mod.rs or uint_macros.rs, got: {h:?}"
            );
        }
        assert!(
            hits.iter().any(|h| {
                Path::new(&h.location.file).ends_with("num/mod.rs")
                    || Path::new(&h.location.file).ends_with("num/uint_macros.rs")
            }),
            "{needle} should include num/mod.rs or uint_macros.rs MAX definition: {hits:?}"
        );
    }
    let shadowed_core_hits = defs_at(
        "pub fn check() {\n        let _ = core::primitive::u8::MAX;",
        "MAX",
    );
    assert!(
        shadowed_core_hits.is_empty(),
        "locally shadowed `mod core` must NOT resolve to sysroot u8::MAX: {shadowed_core_hits:?}"
    );
}

#[test]
fn completion_prim_aliases_nested_ref_not_dirty_super_toggle_array_cfg_and_blanket_bounds() {
    let base_src = "pub fn ready() -> bool { true }\n";
    let dir = TempDir::new("comp_5a_regressions");
    let ws = dir.path.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"comp5a\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    let lib_p = ws.join("src/lib.rs");
    fs::write(&lib_p, base_src).unwrap();
    let world_p = ws.join(".rsym/world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_p.clone(),
        shards_dir: dir.path.join("shards"),
        include_std: true,
        threads: 2,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world_p).unwrap();

    let run_dirty = |src: &str, needle: &str, target: &str| -> Vec<String> {
        let mut ov = DirtyOverlay::new();
        ov.insert(
            engine
                .parse_overlay_file(&lib_p, Arc::from(src))
                .expect("parse overlay"),
        );
        let off = (src.find(needle).unwrap() + needle.len()) as u32;
        let res = engine
            .complete_with_overlay_cancel(&lib_p, off, Some(src), Some(&ov), 64, None)
            .unwrap();
        res.items
            .into_iter()
            .filter(|i| i.label == target)
            .map(|i| {
                i.text_edit
                    .map(|te| te.new_text)
                    .or(i.insert_snippet)
                    .unwrap_or(i.label)
            })
            .collect()
    };

    // 1. Primitive import aliases (`use std::primitive::u16 as Word;`, `use std::primitive as pr;`)
    //    for both `AsRef<[::core::primitive::u16]>` and `IntoIterator<Item=core::primitive::u16>`,
    //    plus negative controls (`struct u16`, shadowed `mod std`, `i16`, `bool`).
    for (name, head, ty, bound, want) in [
        (
            "prim_asref_renamed",
            "use std::primitive::u16 as Word;",
            "Vec<Word>",
            "AsRef<[::core::primitive::u16]>",
            true,
        ),
        (
            "prim_item_renamed",
            "use std::primitive::u16 as Word;",
            "Vec<Word>",
            "IntoIterator<Item=core::primitive::u16>",
            true,
        ),
        (
            "prim_asref_qualified",
            "use std::primitive as pr;",
            "Vec<pr::u16>",
            "AsRef<[::core::primitive::u16]>",
            true,
        ),
        (
            "prim_item_qualified",
            "use std::primitive as pr;",
            "Vec<pr::u16>",
            "IntoIterator<Item=core::primitive::u16>",
            true,
        ),
        (
            "prim_shadow_struct",
            "struct u16;",
            "Vec<u16>",
            "AsRef<[::core::primitive::u16]>",
            false,
        ),
        (
            "prim_shadow_mod",
            "mod std { pub mod primitive { pub struct u16; } }",
            "Vec<std::primitive::u16>",
            "AsRef<[::core::primitive::u16]>",
            false,
        ),
        (
            "prim_signed",
            "",
            "Vec<i16>",
            "AsRef<[::core::primitive::u16]>",
            false,
        ),
        (
            "prim_bool",
            "",
            "Vec<bool>",
            "AsRef<[::core::primitive::u16]>",
            false,
        ),
    ] {
        let src = format!(
            "mod demo {{\n{head}\nstruct Tube<T>(T);\nimpl<T> Tube<T> where T: {bound} {{ fn write_msg(&self) {{}} }}\nfn f(x:Tube<{ty}>) {{ x.write_m; }}\n}}\n"
        );
        let hits = run_dirty(&src, "x.write_m", "write_msg");
        assert_eq!(
            !hits.is_empty(),
            want,
            "{name}: expected present={want}, got {hits:?}"
        );
    }

    // 2. Nested ref explicit deref: `(*x).no` on `x: &&bool` gives `!(*x)`, while `x: &&&bool`
    //    must NOT offer `!(*x)` (`&&bool` does not implement `Not`).
    let src_nested_ref = "mod demo {\nfn foo(x:&&bool) -> bool { (*x).no }\n}\n";
    let not_hits = run_dirty(src_nested_ref, "(*x).no", "not");
    assert_eq!(
        not_hits,
        vec!["!(*x)"],
        "op_nested_ref must offer !(*x): {not_hits:?}"
    );
    let src_triple_ref = "mod demo {\nfn foo(x:&&&bool) -> bool { (*x).no }\n}\n";
    let triple_hits = run_dirty(src_triple_ref, "(*x).no", "not");
    assert!(
        !triple_hits.iter().any(|s| s.starts_with('!')),
        "&&&bool deref once is &&bool so unary !(*x) must NOT be offered: {triple_hits:?}"
    );

    // 3. `trait_module` + 5-step unsaved toggle (1, 0, 1, 0, 1) with `mod alt { use super::*; impl Draw for Record {} }`.
    let tm_on = "mod demo {\ntrait Draw {} struct Record; struct Another; mod alt { use super::*; impl Draw for Record {} }\nstruct Tube<T>(T);\nimpl<T> Tube<T> where T: Draw { fn write_msg(&self) {} }\nfn f(x:Tube<Record>) { x.write_m; }\n}\n";
    let tm_off = tm_on.replace("impl Draw for Record {}", "");
    for (step, (src, want)) in [
        (tm_on, true),
        (tm_off.as_str(), false),
        (tm_on, true),
        (tm_off.as_str(), false),
        (tm_on, true),
    ]
    .into_iter()
    .enumerate()
    {
        let hits = run_dirty(src, "x.write_m", "write_msg");
        assert_eq!(
            !hits.is_empty(),
            want,
            "trait_module toggle step {step}: expected {want}, got {hits:?}"
        );
    }

    // 4. `impl_off_array`: `#[cfg(any())] impl AsRef<Token> for [u8;4]` filtered out; flipping to
    //    `#[cfg(all())]` restores `write_msg`.
    let arr_off = "mod demo {\n#[cfg(any())] impl AsRef<Token> for [u8;4] { fn as_ref(&self) -> &Token { &Token } }\nstruct Token;\nstruct Tube<T>(T);\nimpl<T> Tube<T> where T: AsRef<Token> { fn write_msg(&self) {} }\nfn f(x:Tube<[u8;4]>) { x.write_m; }\n}\n";
    assert!(
        run_dirty(arr_off, "x.write_m", "write_msg").is_empty(),
        "impl_off_array with cfg(any()) must not offer write_msg"
    );
    let arr_on = arr_off.replace("#[cfg(any())]", "#[cfg(all())]");
    assert!(
        !run_dirty(&arr_on, "x.write_m", "write_msg").is_empty(),
        "impl_off_array flipped to cfg(all()) must offer write_msg"
    );

    // 5. `trait_blanket_constrained`: `impl<T: Clone> Draw for T {}` rejects non-Clone `Record`,
    //    accepts after `impl Clone for Record`, and handles cyclic blankets safely without panic.
    let blk_no = "mod demo {\ntrait Draw {} struct Record; impl<T: Clone> Draw for T {}\nstruct Tube<T>(T);\nimpl<T> Tube<T> where T: Draw { fn write_msg(&self) {} }\nfn f(x:Tube<Record>) { x.write_m; }\n}\n";
    assert!(
        run_dirty(blk_no, "x.write_m", "write_msg").is_empty(),
        "trait_blanket_constrained without Clone must not offer write_msg"
    );
    let blk_yes = "mod demo {\ntrait Draw {} struct Record; impl<T: Clone> Draw for T {} impl Clone for Record { fn clone(&self) -> Self { Record } }\nstruct Tube<T>(T);\nimpl<T> Tube<T> where T: Draw { fn write_msg(&self) {} }\nfn f(x:Tube<Record>) { x.write_m; }\n}\n";
    assert!(
        !run_dirty(blk_yes, "x.write_m", "write_msg").is_empty(),
        "trait_blanket_constrained_yes with Clone must offer write_msg"
    );
    let blk_cyc = "mod demo {\ntrait A {} trait B {} struct Record; impl<T: B> A for T {} impl<T: A> B for T {}\nstruct Tube<T>(T);\nimpl<T> Tube<T> where T: A { fn write_msg(&self) {} }\nfn f(x:Tube<Record>) { x.write_m; }\n}\n";
    let _ = run_dirty(blk_cyc, "x.write_m", "write_msg");
}

#[test]
fn completion_postfix_long_trivia_generic_shadow_aliases_and_trait_bound_filtering() {
    let base_src = "pub struct MyStruct;\n";
    let dir = TempDir::new("comp_5b_edits");
    let ws = dir.path.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"comp5b\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    let lib_p = ws.join("src/lib.rs");
    fs::write(&lib_p, base_src).unwrap();
    let world_p = ws.join(".rsym/world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_p.clone(),
        shards_dir: dir.path.join("shards"),
        include_std: true,
        threads: 2,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world_p).unwrap();

    let complete_dirty = |src_with_cursor: &str| {
        let off = src_with_cursor.find('▏').expect("cursor marker") as u32;
        let src = src_with_cursor.replace('▏', "");
        let mut ov = DirtyOverlay::new();
        ov.insert(
            engine
                .parse_overlay_file(&lib_p, Arc::from(src.as_str()))
                .expect("parse overlay"),
        );
        let res = engine
            .complete_with_overlay_cancel(&lib_p, off, Some(&src), Some(&ov), 64, None)
            .unwrap();
        (src, res)
    };

    let apply_edit = |src: &str, c: &rsym_resolve::CompletionCandidate| -> String {
        let te = c.text_edit.as_ref().expect("expected text_edit");
        let mut out = String::new();
        out.push_str(&src[..te.byte_start as usize]);
        out.push_str(&te.new_text);
        out.push_str(&src[te.byte_end as usize..]);
        out
    };

    // 1. Postfix `!` lookahead across 127/128/129/155B comments, nested comments, CRLF, `?`, `[`!
    for (tag, pad, suffix, expect_wrapped) in [
        (
            "c127",
            format!(" /* {} */ ", "x".repeat(127)),
            ".then_some(1)",
            true,
        ),
        (
            "c128",
            format!(" /* {} */ ", "x".repeat(128)),
            ".then_some(1)",
            true,
        ),
        (
            "c129",
            format!(" /* {} */ ", "x".repeat(129)),
            ".then_some(1)",
            true,
        ),
        (
            "c155",
            format!(" /* {} */ ", "x".repeat(155)),
            ".then_some(1)",
            true,
        ),
        (
            "nested",
            " /* outer /* inner */ outer */ ".to_owned(),
            ".then_some(1)",
            true,
        ),
        ("crlf", " // 🌤\r\n  ".to_owned(), ".then_some(1)", true),
        ("qmark", format!(" /* {} */ ", "x".repeat(155)), "?", true),
        ("index", format!(" /* {} */ ", "x".repeat(155)), "[0]", true),
        (
            "plain_semi",
            format!(" /* {} */ ", "x".repeat(155)),
            ";",
            false,
        ),
    ] {
        let code = format!("fn foo(x: bool) {{ x.not▏{pad}{suffix} }}\n");
        let (src, res) = complete_dirty(&code);
        let item = res
            .items
            .iter()
            .find(|i| i.label == "not")
            .unwrap_or_else(|| panic!("{tag}: missing not candidate in {res:?}"));
        let applied = apply_edit(&src, item);
        let expected_prefix = if expect_wrapped { "(!x)" } else { "!x" };
        assert!(
            applied.contains(&format!("{expected_prefix}{pad}{suffix}")),
            "{tag}: expected `{expected_prefix}`, got `{applied}`"
        );
    }

    // 2. `alias_alias_shadow`: `<Out, T: Displ▏ay>` must NOT emit `T: Out`, must replace full
    //    `Display` span with `std::fmt::Display` (no leftover `ay` suffix, needs_import=false).
    {
        let code = "mod demo {\nuse std::fmt::Display as Out;\nfn show<Out, T: Displ▏ay>() {}\n}\n";
        let (src, res) = complete_dirty(code);
        let item = res
            .items
            .iter()
            .find(|i| i.label == "Display")
            .expect("Display candidate");
        assert!(!item.needs_import);
        let applied = apply_edit(&src, item);
        assert!(
            applied.contains("fn show<Out, T: std::fmt::Display>() {}"),
            "alias_alias_shadow applied: {applied}"
        );
    }

    // 3. `alias_scope`: `<Display, T: Displ▏ay>` must emit `std::fmt::Display` replacing full word;
    //    and when `std` itself is also a generic param `<std, Display, T: Displ▏ay>`, emit `::std::fmt::Display`.
    {
        let code =
            "mod demo {\nuse std::fmt::Display as _;\nfn show<Display, T: Displ▏ay>() {}\n}\n";
        let (src, res) = complete_dirty(code);
        let item = res
            .items
            .iter()
            .find(|i| i.label == "Display")
            .expect("Display candidate");
        assert!(!item.needs_import);
        let applied = apply_edit(&src, item);
        assert!(
            applied.contains("fn show<Display, T: std::fmt::Display>() {}"),
            "alias_scope applied: {applied}"
        );
    }
    {
        let code =
            "mod demo {\nuse std::fmt::Display as _;\nfn show<std, Display, T: Displ▏ay>() {}\n}\n";
        let (src, res) = complete_dirty(code);
        let item = res
            .items
            .iter()
            .find(|i| i.label == "Display")
            .expect("Display candidate");
        assert!(!item.needs_import);
        let applied = apply_edit(&src, item);
        assert!(
            applied.contains("fn show<std, Display, T: ::std::fmt::Display>() {}"),
            "shadowed std alias_scope applied: {applied}"
        );
    }

    // 4. Unshadowed `alias_alias` still reuses `Out`, preserving rsym-only advantage over RA.
    {
        let code = "mod demo {\nuse std::fmt::Display as Out;\nfn show<T: Displ▏ay>() {}\n}\n";
        let (src, res) = complete_dirty(code);
        let item = res
            .items
            .iter()
            .find(|i| i.label == "Display")
            .expect("Display candidate");
        assert!(!item.needs_import);
        let applied = apply_edit(&src, item);
        assert!(
            applied.contains("fn show<T: Out>() {}"),
            "unshadowed alias_alias must keep reusing Out: {applied}"
        );
    }

    // 5. Trait-bound position filters out non-trait `struct Display` (e.g. `std::ffi::os_str::Display`)
    //    while ordinary type position and top-level `impl MyStru▏` keep structs visible!
    {
        let code = "mod client_probe {\r\n    // 中文🌤\r\n    use std::fmt::Display as _;\r\n    fn show<T: Displa▏>() {}\r\n}\r\n";
        let (_, res) = complete_dirty(code);
        let disp: Vec<_> = res.items.iter().filter(|i| i.label == "Display").collect();
        assert!(!disp.is_empty(), "expected trait Display in trait bound");
        assert!(
            disp.iter().all(|i| i.kind == "trait"),
            "trait bound must filter out non-trait struct Display: {disp:?}"
        );
    }
    {
        let code = "fn take(x: Displa▏) {}\n";
        let (_, res) = complete_dirty(code);
        assert!(
            res.items
                .iter()
                .any(|i| i.label == "Display" && i.kind == "struct"),
            "ordinary type position must keep struct Display visible: {:?}",
            res.items
                .iter()
                .filter(|i| i.label == "Display")
                .collect::<Vec<_>>()
        );
    }
    {
        let code = "pub struct MyStruct;\nimpl MyStru▏ {}\n";
        let (_, res) = complete_dirty(code);
        assert!(
            res.items
                .iter()
                .any(|i| i.label == "MyStruct" && i.kind == "struct"),
            "top-level inherent impl must keep struct MyStruct visible: {:?}",
            res.items
        );
    }
}

#[test]
fn cross_crate_aba_refresh_and_shadowed_trait_pausable_anon_auto_import() {
    let dir = TempDir::new("chain_aba_and_shadow_trait");
    let ws = dir.path.join("ws");
    for rel in ["contract/src", "model/src", "client/src"] {
        fs::create_dir_all(ws.join(rel)).unwrap();
    }
    fs::write(
        ws.join("Cargo.toml"),
        "[workspace]\nmembers=[\"contract\",\"model\",\"client\"]\nresolver=\"2\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("contract/Cargo.toml"),
        "[package]\nname=\"contract\"\nversion=\"0.1.0\"\nedition=\"2021\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("contract/src/lib.rs"),
        "pub trait Pausable {\n    fn resume(&self) -> Result<(), ()> { Ok(()) }\n}\n",
    )
    .unwrap();
    fs::write(
        ws.join("model/Cargo.toml"),
        "[package]\nname=\"model\"\nversion=\"0.1.0\"\nedition=\"2021\"\n[dependencies]\ncontract={path=\"../contract\"}\n",
    )
    .unwrap();
    fs::write(
        ws.join("model/src/lib.rs"),
        "pub struct Device;\nimpl contract::Pausable for Device {}\n",
    )
    .unwrap();
    fs::write(
        ws.join("client/Cargo.toml"),
        "[package]\nname=\"client\"\nversion=\"0.1.0\"\nedition=\"2021\"\n[dependencies]\ncontract={path=\"../contract\"}\nmodel={path=\"../model\"}\n",
    )
    .unwrap();
    let client_lib = ws.join("client/src/lib.rs");
    let orig_src = r#"mod q {
    pub fn run(x: std::sync::Arc<std::sync::Mutex<model::Device>>) -> Result<(), ()> {
        x.lock().unwrap().res()
    }
}
"#;
    fs::write(&client_lib, orig_src).unwrap();

    let world_p = ws.join(".rsym/world.ridx");
    let cache_a = dir.path.join("cache_a");
    let cache_b = dir.path.join("cache_b");
    fs::create_dir_all(&cache_b).unwrap();

    let opts_a = IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_p.clone(),
        shards_dir: cache_a.clone(),
        include_std: true,
        threads: 2,
        ..Default::default()
    };
    index_workspace(&opts_a).unwrap();

    // 1. ABA incremental refresh with modified client `.rs` and empty cache dir B:
    //    `x.lock().unwrap().res` MUST still find `contract::Pausable::resume`!
    std::thread::sleep(std::time::Duration::from_millis(20));
    fs::write(&client_lib, format!("{orig_src}// touched\n")).unwrap();
    let opts_b = IndexOptions {
        shards_dir: cache_b.clone(),
        ..opts_a.clone()
    };
    let rep = rsym_index::refresh_workspace_incremental(&opts_b).unwrap();
    assert!(rep.incremental, "ABA refresh must take incremental path");

    let engine = NavEngine::open(&world_p).unwrap();
    let cur_src = fs::read_to_string(&client_lib).unwrap();
    let off = (cur_src.find(".res()").unwrap() + 4) as u32;
    let res = engine
        .complete_with_overlay_cancel(&client_lib, off, Some(&cur_src), None, 64, None)
        .unwrap();
    let resume_item = res.items.iter().find(|i| i.label == "resume").expect(
        "ABA refreshed engine must still discover contract::Pausable::resume via MutexGuard",
    );
    assert!(resume_item.needs_import);

    // 2. Shadowed local `trait Pausable {}` in `mod inner`: must STILL discover
    //    `contract::Pausable::resume` and emit anonymous import `use contract::Pausable as _;`!
    let shadow_src = r#"mod inner {
    trait Pausable {}
    pub fn run(x: std::sync::Arc<std::sync::Mutex<model::Device>>) -> Result<(), ()> {
        x.lock().unwrap().res()
    }
}
"#;
    let mut ov = DirtyOverlay::new();
    ov.insert(
        engine
            .parse_overlay_file(&client_lib, Arc::from(shadow_src))
            .unwrap(),
    );
    let soff = (shadow_src.find(".res()").unwrap() + 4) as u32;
    let sres = engine
        .complete_with_overlay_cancel(&client_lib, soff, Some(shadow_src), Some(&ov), 64, None)
        .unwrap();
    let sitem = sres.items.iter().find(|i| i.label == "resume").expect(
        "shadowed local `trait Pausable {}` must still discover `contract::Pausable::resume`",
    );
    assert!(sitem.needs_import);
    let gid = sitem.def_id.expect("resume def_id");
    let edit = engine
        .compute_auto_import_edit_at(
            &client_lib,
            gid,
            "resume",
            soff,
            Some(shadow_src),
            Some(&ov),
        )
        .expect("expected auto-import edit for shadowed Pausable");
    assert!(
        edit.new_text.contains("use contract::Pausable as _;"),
        "shadowed trait Pausable must insert anonymous import `use contract::Pausable as _;`, got: {edit:?}"
    );
}

#[test]
fn std_fast_skip_preserves_user_named_write_renamed_alias_shadowed_std_and_interleaved_receivers() {
    let dir = TempDir::new("std-fast-skip-soundness");
    let ws = dir.path.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"fast_skip_sound\"\nversion = \"0.1.0\"\nedition = \"2018\"\n",
    )
    .unwrap();
    let lib_rs = ws.join("src/lib.rs");
    let init_src = r#"pub mod custom_io {
    pub trait Write {
        fn write_custom_packet(&self) {}
    }
}
pub mod hidden {
    pub trait SecretOps {
        fn secret_flush(&self) {}
    }
}
pub mod shadowed_std_case {
    pub mod std {
        pub mod ops {
            pub trait Deref {
                fn fake_deref_method(&self) {}
            }
        }
    }
    use std::ops::Deref;
    pub struct Holder;
    impl Deref for Holder {}
    pub fn check(h: &Holder) {
        h.fake_d
    }
}
pub struct BufA;
pub struct BufB;
impl BufA {
    pub fn push_a(&self) {}
}
impl BufB {
    pub fn push_b(&self) {}
}
impl custom_io::Write for BufA {}
mod alias_impl {
    use crate::hidden::SecretOps as Write;
    impl Write for crate::BufB {}
}
pub fn callers(a: &BufA, b: &BufB) {
    a.write_c;
    b.secret_f;
    a.p;
    b.p;
    a.pu;
    b.pu;
}
"#;
    fs::write(&lib_rs, init_src).unwrap();

    let world_p = ws.join(".rsym/world.ridx");
    let shards_dir = dir.path.join("shards");
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_p.clone(),
        shards_dir,
        include_std: true,
        threads: 2,
        ..Default::default()
    })
    .unwrap();

    let engine = NavEngine::open(&world_p).unwrap();
    let dirty_src = format!("{init_src}// unsaved edit\n");
    let mut ov = DirtyOverlay::new();
    ov.insert(
        engine
            .parse_overlay_file(&lib_rs, Arc::from(dirty_src.as_str()))
            .unwrap(),
    );

    let labels_at = |needle: &str| -> Vec<String> {
        let off = (dirty_src.find(needle).unwrap() + needle.len()) as u32;
        engine
            .complete_with_overlay_cancel(&lib_rs, off, Some(&dirty_src), Some(&ov), 64, None)
            .unwrap()
            .items
            .into_iter()
            .map(|i| i.label)
            .collect()
    };

    // 1. User-defined `trait Write` MUST NOT be skipped by `is_std_only_trait_key`.
    let a_write = labels_at("a.write_c");
    assert!(
        a_write.iter().any(|l| l == "write_custom_packet"),
        "user-defined `custom_io::Write` must still be discovered: {a_write:?}"
    );

    // 2. Renamed import `use crate::hidden::SecretOps as Write;` MUST NOT be skipped.
    let b_secret = labels_at("b.secret_f");
    assert!(
        b_secret.iter().any(|l| l == "secret_flush"),
        "renamed alias `SecretOps as Write` must still be discovered: {b_secret:?}"
    );

    // 3. Shadowed `mod std { pub mod ops { pub trait Deref { fn fake_deref_method } } }`
    //    MUST NOT falsely bypass via `resolve_canonical_std_trait_import_fast`.
    let shadowed = labels_at("h.fake_d");
    assert!(
        shadowed.iter().any(|l| l == "fake_deref_method"),
        "shadowed `mod std` must resolve local trait Deref: {shadowed:?}"
    );

    // 4. Interleaved receivers & adjacent prefixes (`p`, `pu`) return exact per-receiver methods.
    assert!(labels_at("a.p").iter().any(|l| l == "push_a"));
    assert!(!labels_at("a.p").iter().any(|l| l == "push_b"));
    assert!(labels_at("b.p").iter().any(|l| l == "push_b"));
    assert!(!labels_at("b.p").iter().any(|l| l == "push_a"));
    assert!(labels_at("a.pu").iter().any(|l| l == "push_a"));
    assert!(labels_at("b.pu").iter().any(|l| l == "push_b"));
}

#[test]
fn lexical_binding_shadows_primitive_and_block_exit_never_leaks() {
    let lib_src = r#"use std::primitive::u8 as Byte;
trait Trait { const MAX: u8 = 1; }
fn shadow_valid() { struct u8; impl u8 { const MAX: i32 = 12; } let _ = u8::MAX; }
fn alias_valid() { struct Byte; impl Byte { const MAX: i32 = 12; } let _ = Byte::MAX; }
fn generic_bound<u8: Trait>() { let _ = u8::MAX; }
fn real_prim() { let _ = u8::MAX; }
fn real_alias() { let _ = Byte::MAX; }
fn bare_local() { struct u8; let _ = u8::MAX; }
fn bare_generic<u8>() { let _ = u8::MAX; }
fn alias_local() { struct Byte; let _ = Byte::MAX; }
fn alias_generic<Byte>() { let _ = Byte::MAX; }
fn block_exit() { { use core::primitive::u8 as Inner; } let _ = Inner::MAX; }
"#;
    let dir = TempDir::new("lexical_shadow_prim");
    let ws = dir.path.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"lex_shadow\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    let lib_p = ws.join("src/lib.rs");
    fs::write(&lib_p, lib_src).unwrap();
    let world_p = ws.join(".rsym/world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_p.clone(),
        shards_dir: dir.path.join("shards"),
        include_std: true,
        threads: 2,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world_p).unwrap();

    let defs_in_fn = |fn_prefix: &str, tok: &str| {
        let start = lib_src.find(fn_prefix).unwrap();
        let line_end = lib_src[start..]
            .find('\n')
            .map_or(lib_src.len(), |i| start + i);
        let rel = lib_src[start..line_end].rfind(tok).unwrap();
        let off = (start + rel) as u32;
        engine
            .goto_def_with_overlay(&lib_p, off, None, None)
            .unwrap()
    };

    // Valid shadows point ONLY to their local MAX on lines 3 and 4.
    let sv = defs_in_fn("fn shadow_valid()", "MAX");
    assert_eq!(sv.len(), 1, "shadow_valid: {sv:?}");
    assert_eq!(sv[0].location.line, 3);
    assert!(Path::new(&sv[0].location.file).ends_with("src/lib.rs"));

    let av = defs_in_fn("fn alias_valid()", "MAX");
    assert_eq!(av.len(), 1, "alias_valid: {av:?}");
    assert_eq!(av[0].location.line, 4);
    assert!(Path::new(&av[0].location.file).ends_with("src/lib.rs"));

    // Bounded generic `<u8: Trait>` resolves to `Trait::MAX` on line 2.
    let gb = defs_in_fn("fn generic_bound", "MAX");
    assert_eq!(gb.len(), 1, "generic_bound: {gb:?}");
    assert_eq!(gb[0].location.line, 2);

    // Unshadowed `u8::MAX` and `Byte::MAX` still resolve to sysroot `core`.
    for f in ["fn real_prim()", "fn real_alias()"] {
        let hits = defs_in_fn(f, "MAX");
        assert!(!hits.is_empty(), "{f} must still resolve to core: {hits:?}");
        assert!(hits.iter().all(|h| h.crate_name == "core"));
    }

    // All five shadowed / block-exit negative controls MUST return empty.
    for f in [
        "fn bare_local()",
        "fn bare_generic",
        "fn alias_local()",
        "fn alias_generic",
        "fn block_exit()",
    ] {
        let hits = defs_in_fn(f, "MAX");
        assert!(hits.is_empty(), "{f} must return empty, got: {hits:?}");
    }
}

#[test]
fn unreachable_include_isolated_and_direct_overlay_include_toggles_cleanly() {
    let dir = TempDir::new("orphan_include_reachability");
    let ws = dir.path.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"inc_reach\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    let lib_p = ws.join("src/lib.rs");
    let lib_base = "struct Unit;\nfn f() { Unit.transitive(); }\n";
    fs::write(&lib_p, lib_base).unwrap();
    fs::write(ws.join("src/orphan.rs"), "include!(\"z.rs\");\n").unwrap();
    fs::write(
        ws.join("src/z.rs"),
        "impl crate::Unit { fn transitive(&self) {} }\n",
    )
    .unwrap();
    // Cyclic orphan include pair to confirm cycle protection never loops.
    fs::write(ws.join("src/cyc_a.rs"), "include!(\"cyc_b.rs\");\n").unwrap();
    fs::write(ws.join("src/cyc_b.rs"), "include!(\"cyc_a.rs\");\n").unwrap();

    let world_p = ws.join(".rsym/world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_p.clone(),
        shards_dir: dir.path.join("shards"),
        include_std: false,
        threads: 2,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world_p).unwrap();

    let call_off = byte_of_sub_in(lib_base, "Unit.transitive()", "transitive");
    // 1. Orphan include must produce empty F12 and empty Hover.
    assert!(
        engine
            .goto_def_with_overlay(&lib_p, call_off, None, None)
            .unwrap()
            .is_empty(),
        "unreachable orphan include must not resolve"
    );
    assert!(
        engine
            .hover_with_overlay(&lib_p, call_off, None, None)
            .unwrap()
            .is_none(),
        "unreachable orphan include must not produce hover"
    );

    // 2. Directly adding `include!("z.rs");` in unsaved overlay resolves uniquely to `src/z.rs`.
    let lib_inc = "include!(\"z.rs\");\nstruct Unit;\nfn f() { Unit.transitive(); }\n";
    let inc_off = byte_of_sub_in(lib_inc, "Unit.transitive()", "transitive");
    let mut ov = DirtyOverlay::new();
    ov.insert(
        engine
            .parse_overlay_file(&lib_p, Arc::from(lib_inc))
            .unwrap(),
    );
    let defs = engine
        .goto_def_with_overlay(&lib_p, inc_off, Some(lib_inc), Some(&ov))
        .unwrap();
    assert_eq!(
        defs.len(),
        1,
        "direct overlay include must resolve: {defs:?}"
    );
    assert!(
        Path::new(&defs[0].location.file).ends_with("src/z.rs"),
        "must jump to src/z.rs: {defs:?}"
    );
    assert!(
        engine
            .hover_with_overlay(&lib_p, inc_off, Some(lib_inc), Some(&ov))
            .unwrap()
            .is_some(),
        "direct overlay include should provide hover"
    );

    // 3. Undoing `include!("z.rs");` in overlay returns cleanly to empty F12 & Hover.
    let mut ov_undo = DirtyOverlay::new();
    ov_undo.insert(
        engine
            .parse_overlay_file(&lib_p, Arc::from(lib_base))
            .unwrap(),
    );
    assert!(
        engine
            .goto_def_with_overlay(&lib_p, call_off, Some(lib_base), Some(&ov_undo))
            .unwrap()
            .is_empty()
    );
    assert!(
        engine
            .hover_with_overlay(&lib_p, call_off, Some(lib_base), Some(&ov_undo))
            .unwrap()
            .is_none()
    );
}

#[test]
fn nav_shadow_generic_impl_trait_and_trait_return_chain_with_decoys() {
    let lib_src = r#"pub mod api {
    pub trait Parent {
        fn locate() -> u8 { 1 }
        fn unique_ping(&self) {}
        fn returns() -> UnitOut { UnitOut }
    }
    pub struct UnitOut;
    impl UnitOut { pub fn unique_tail(&self) {} }
}
use api::Parent as Source;
struct Decoy;
impl Decoy { fn unique_ping(&self) {} fn unique_tail(&self) {} }
mod nested {
    use crate::Source;
    struct T;
    impl T { fn locate() {} }
    fn f<T: Source>() { T::locate(); }
}
fn gen<T: Source>(v: T) -> impl Source { v }
fn from_gen<T: Source>(v: T) { gen(v).unique_ping(); }
fn from_static<T: Source>() { T::returns().unique_tail(); }
"#;
    let dir = TempDir::new("nav_three_chains");
    let ws = dir.path.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"three_chains\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    let lib_p = ws.join("src/lib.rs");
    fs::write(&lib_p, lib_src).unwrap();
    let world_p = ws.join(".rsym/world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_p.clone(),
        shards_dir: dir.path.join("shards"),
        include_std: false,
        threads: 2,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world_p).unwrap();

    let mut ov = DirtyOverlay::new();
    ov.insert(
        engine
            .parse_overlay_file(&lib_p, Arc::from(lib_src))
            .unwrap(),
    );

    for (mode, ov_opt) in [("disk", None), ("dirty", Some(&ov))] {
        let shadow_off = byte_of_sub_in(lib_src, "T::locate()", "locate");
        let s_defs = engine
            .goto_def_with_overlay(&lib_p, shadow_off, Some(lib_src), ov_opt)
            .unwrap();
        assert_eq!(s_defs.len(), 1, "{mode} shadow: {s_defs:?}");
        assert_eq!(s_defs[0].location.line, 3, "{mode} shadow line");

        let impl_off = byte_of_sub_in(lib_src, "gen(v).unique_ping()", "unique_ping");
        let i_defs = engine
            .goto_def_with_overlay(&lib_p, impl_off, Some(lib_src), ov_opt)
            .unwrap();
        assert_eq!(i_defs.len(), 1, "{mode} impl_trait: {i_defs:?}");
        assert_eq!(i_defs[0].location.line, 4, "{mode} impl_trait line");

        let chain_off = byte_of_sub_in(lib_src, "T::returns().unique_tail()", "unique_tail");
        let c_defs = engine
            .goto_def_with_overlay(&lib_p, chain_off, Some(lib_src), ov_opt)
            .unwrap();
        assert_eq!(c_defs.len(), 1, "{mode} trait_chain: {c_defs:?}");
        assert_eq!(c_defs[0].location.line, 8, "{mode} trait_chain line");
    }
}

#[test]
fn completion_syntax_bound_context_wrapped_blankets_and_safe_bound_edits() {
    let dir = TempDir::new("comp_v1_final_fixes");
    let ws = dir.path.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"comp_final\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    let lib_p = ws.join("src/lib.rs");
    fs::write(&lib_p, "pub fn ready() -> bool { true }\n").unwrap();
    let world_p = ws.join(".rsym/world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_p.clone(),
        shards_dir: dir.path.join("shards"),
        include_std: true,
        threads: 2,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world_p).unwrap();

    let complete_dirty = |src_with_cursor: &str| {
        let off = src_with_cursor.find('|').unwrap();
        let src = src_with_cursor.replacen('|', "", 1);
        let mut ov = DirtyOverlay::new();
        ov.insert(
            engine
                .parse_overlay_file(&lib_p, Arc::from(src.as_str()))
                .unwrap(),
        );
        let res = engine
            .complete_with_overlay_cancel(&lib_p, off as u32, Some(&src), Some(&ov), 64, None)
            .unwrap();
        (src, off, res.items)
    };

    // 1. 5.1: Comparison `<` + `+` expressions and comments containing `<` must NOT trigger trait-only filtering.
    for (name, snippet, want) in [
        (
            "cmp_const_lt",
            "const EXTRA_LIMIT: u32 = 4;\nfn f(a: u32, b: u32) -> bool { a < b + EXTRA_LIM| }\n",
            "EXTRA_LIMIT",
        ),
        (
            "cmp_param_lt",
            "fn f(a: u32, b: u32, extra_limit: u32) -> bool { a < b + extra_lim| }\n",
            "extra_limit",
        ),
        (
            "cmp_local_lt",
            "fn f(a: u32, b: u32) -> bool { let extra_variable = 4u32; a < b + extra_var| }\n",
            "extra_variable",
        ),
        (
            "cmp_func_lt",
            "fn extra_call() -> u32 { 4 }\nfn f(a: u32, b: u32) -> bool { a < b + extra_ca|() }\n",
            "extra_call",
        ),
        (
            "type_comment",
            "struct TyProbe(u32);\nfn f() { let _ = |/* < */ x: TyPro|| x; }\n",
            "TyProbe",
        ),
    ] {
        // Handle `type_comment` cursor marker cleanly without colliding with closure `|`.
        let (src, off, items) = if name == "type_comment" {
            let s = "struct TyProbe(u32);\nfn f() { let _ = |/* < */ x: TyPro| x; }\n";
            let o = s.find("TyPro").unwrap() + "TyPro".len();
            let mut ov = DirtyOverlay::new();
            ov.insert(engine.parse_overlay_file(&lib_p, Arc::from(s)).unwrap());
            let r = engine
                .complete_with_overlay_cancel(&lib_p, o as u32, Some(s), Some(&ov), 64, None)
                .unwrap();
            (s.to_owned(), o, r.items)
        } else {
            let _ = snippet;
            complete_dirty(snippet)
        };
        let _ = (src, off);
        assert!(
            items.iter().any(|it| it.label == want),
            "{name} must offer {want}, got: {:?}",
            items
                .iter()
                .map(|i| (&i.label, &i.kind))
                .collect::<Vec<_>>()
        );
    }

    // Real trait-bound position still filters non-trait ADTs (`struct Display`).
    let (_, _, bound_items) =
        complete_dirty("use std::fmt::Display as _;\nfn show<T: Displ|>() {}\n");
    let disp_items: Vec<_> = bound_items
        .iter()
        .filter(|i| i.label == "Display")
        .collect();
    assert!(!disp_items.is_empty());
    assert!(
        disp_items.iter().all(|i| i.kind == "trait"),
        "confirmed trait bound must filter non-trait Display structs: {disp_items:?}"
    );

    // 2. 5.2: Parameterized `Boxy<Record>` and blanket `Vec<Record>` reject `write_msg` when
    //    `Record: !Clone` and accept `write_msg` once `#[derive(Clone)]` is added.
    for (name, body, want) in [
        (
            "blanket_wrapped",
            "trait Draw {} struct Record; struct Boxy<T>(T); impl<T: Clone> Draw for Boxy<T> {}\n\
             struct Tube<T>(T); impl<T> Tube<T> where T: Draw { fn write_msg(&self) {} }\n\
             fn f(x: Tube<Boxy<Record>>) { x.write_m|; }\n",
            false,
        ),
        (
            "blanket_wrapped_yes",
            "trait Draw {} #[derive(Clone)] struct Record; struct Boxy<T>(T); impl<T: Clone> Draw for Boxy<T> {}\n\
             struct Tube<T>(T); impl<T> Tube<T> where T: Draw { fn write_msg(&self) {} }\n\
             fn f(x: Tube<Boxy<Record>>) { x.write_m|; }\n",
            true,
        ),
        (
            "blanket_vec",
            "trait Draw {} struct Record; impl<T: Clone> Draw for T {}\n\
             struct Tube<T>(T); impl<T> Tube<T> where T: Draw { fn write_msg(&self) {} }\n\
             fn f(x: Tube<Vec<Record>>) { x.write_m|; }\n",
            false,
        ),
        (
            "blanket_vec_yes",
            "trait Draw {} #[derive(Clone)] struct Record; impl<T: Clone> Draw for T {}\n\
             struct Tube<T>(T); impl<T> Tube<T> where T: Draw { fn write_msg(&self) {} }\n\
             fn f(x: Tube<Vec<Record>>) { x.write_m|; }\n",
            true,
        ),
    ] {
        let (_, _, items) = complete_dirty(body);
        let has = items.iter().any(|i| i.label == "write_msg");
        assert_eq!(has, want, "{name}: expected write_msg={want}, got {has}");
    }

    // 3. 5.3: `bound_std_no_space` must insert leading space (` ::std::fmt::Display`, never `T:::std`)
    //    and `bound_block` must detect `struct Out;` in enclosing `fn f()` block (never insert `Out`).
    let (src_ns, _, items_ns) =
        complete_dirty("use std::fmt::Display as _;\nfn f<std,Display,T:Displa|>() {}\n");
    let ns_disps: Vec<_> = items_ns.iter().filter(|i| i.label == "Display").collect();
    assert!(
        !ns_disps.is_empty(),
        "bound_std_no_space must offer Display"
    );
    for cand in ns_disps {
        let te = cand.text_edit.as_ref().expect("qualified textEdit");
        let applied = format!(
            "{}{}{}",
            &src_ns[..te.byte_start as usize],
            te.new_text,
            &src_ns[te.byte_end as usize..]
        );
        assert!(
            !applied.contains("T:::"),
            "bound_std_no_space must never produce triple colon: {applied}"
        );
        assert!(
            applied.contains("T: ::std::fmt::Display")
                || applied.contains("T: ::core::fmt::Display"),
            "bound_std_no_space expected valid spaced global path: {applied}"
        );
    }

    let (src_blk, _, items_blk) = complete_dirty(
        "use std::fmt::Display as Out;\nfn f() { struct Out; fn g<T: Displa|>() {} }\n",
    );
    let blk_disps: Vec<_> = items_blk.iter().filter(|i| i.label == "Display").collect();
    assert!(!blk_disps.is_empty(), "bound_block must offer Display");
    for cand in blk_disps {
        let te = cand.text_edit.as_ref().expect("qualified textEdit");
        let applied = format!(
            "{}{}{}",
            &src_blk[..te.byte_start as usize],
            te.new_text,
            &src_blk[te.byte_end as usize..]
        );
        assert!(
            !applied.contains("T: Out"),
            "bound_block must never insert shadowed Out: {applied}"
        );
        assert!(
            applied.contains("fmt::Display"),
            "bound_block expected qualified Display path: {applied}"
        );
    }
}

#[test]
fn dirty_same_crate_inherent_disambiguation_and_crate_self_alias_path_completion() {
    let dir = TempDir::new("rsym_dirty_disambig_and_self_alias");
    let ws = dir.path.join("ws");
    fs::create_dir_all(ws.join("dep/src")).unwrap();
    fs::create_dir_all(ws.join("app/src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[workspace]\nmembers = [\"dep\", \"app\"]\nresolver = \"2\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("dep/Cargo.toml"),
        "[package]\nname = \"dep_epoch\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("dep/src/default.rs"),
        "pub struct Guard;\npub fn pin() -> Guard { Guard }\n",
    )
    .unwrap();
    fs::write(
        ws.join("dep/src/lib.rs"),
        "mod default;\npub use crate::default::{Guard, pin};\n",
    )
    .unwrap();
    fs::write(
        ws.join("app/Cargo.toml"),
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\ndep_epoch = { path = \"../dep\" }\n",
    )
    .unwrap();
    fs::write(
        ws.join("app/src/counter.rs"),
        concat!(
            "use core::ops::Deref;\n",
            "pub struct Sender<C>(pub C);\n",
            "impl<C> Deref for Sender<C> {\n",
            "    type Target = C;\n",
            "    fn deref(&self) -> &C { &self.0 }\n",
            "}\n",
        ),
    )
    .unwrap();
    fs::write(
        ws.join("app/src/inner.rs"),
        concat!(
            "pub struct Channel<T>(pub T);\n",
            "impl<T> Channel<T> {\n",
            "    pub fn try_send(&self, _v: T) -> bool { true }\n",
            "}\n",
        ),
    )
    .unwrap();
    let chan_path = ws.join("app/src/channel.rs");
    let chan_src = concat!(
        "use crate::counter;\n",
        "use crate::inner;\n",
        "pub struct Sender<T> { flavor: Flavor<T> }\n",
        "enum Flavor<T> { Arr(counter::Sender<inner::Channel<T>>) }\n",
        "impl<T> Sender<T> {\n",
        "    pub fn try_send(&self, v: T) -> bool {\n",
        "        match &self.flavor {\n",
        "            Flavor::Arr(chan) => chan.try_send(v),\n",
        "        }\n",
        "    }\n",
        "}\n",
    );
    fs::write(&chan_path, chan_src).unwrap();
    let lib_path = ws.join("app/src/lib.rs");
    let lib_src = concat!(
        "pub mod counter;\n",
        "pub mod inner;\n",
        "pub mod channel;\n",
        "use dep_epoch::{self as epoch, Guard};\n",
        "pub fn use_epoch() -> Guard { epoch::pin() }\n",
    );
    fs::write(&lib_path, lib_src).unwrap();

    let world_p = dir.path.join(".rsym/world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_p.clone(),
        shards_dir: dir.path.join(".rsym/shards"),
        include_std: true,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world_p).unwrap();

    // 1. `chan.try_send(v)` must jump to `inner.rs` (Channel::try_send), NOT `channel.rs`
    //    (channel::Sender::try_send), in both clean AND dirty overlay states!
    let off = (chan_src.find("chan.try_send").unwrap() + "chan.".len() + 1) as u32;
    let clean_defs = engine
        .goto_def_with_overlay(&chan_path, off, Some(chan_src), None)
        .unwrap();
    assert_eq!(clean_defs.len(), 1, "clean def: {clean_defs:?}");
    assert!(
        clean_defs[0].location.file.ends_with("inner.rs"),
        "clean must hit inner.rs: {clean_defs:?}"
    );
    let mut ov = DirtyOverlay::new();
    let dirty_chan = format!("{chan_src}// dirty\n");
    ov.insert(
        engine
            .parse_overlay_file(&chan_path, Arc::from(dirty_chan.as_str()))
            .unwrap(),
    );
    let dirty_defs = engine
        .goto_def_with_overlay(&chan_path, off, Some(&dirty_chan), Some(&ov))
        .unwrap();
    assert_eq!(dirty_defs.len(), 1, "dirty def: {dirty_defs:?}");
    assert!(
        dirty_defs[0].location.file.ends_with("inner.rs"),
        "dirty overlay must not hijack counter::Sender with channel::Sender: {dirty_defs:?}"
    );

    // 2. `use dep_epoch::{self as epoch, ...}; epoch::pi|()` must complete `pin` without dup parens.
    let edited_lib = lib_src.replace("epoch::pin()", "epoch::pi()");
    let comp_off = (edited_lib.find("epoch::pi()").unwrap() + "epoch::pi".len()) as u32;
    let mut ov2 = DirtyOverlay::new();
    ov2.insert(
        engine
            .parse_overlay_file(&lib_path, Arc::from(edited_lib.as_str()))
            .unwrap(),
    );
    let res = engine
        .complete_with_overlay_cancel(&lib_path, comp_off, Some(&edited_lib), Some(&ov2), 50, None)
        .unwrap();
    let pin = res
        .items
        .iter()
        .find(|i| i.label == "pin")
        .unwrap_or_else(|| panic!("expected `pin` under `epoch::pi|()`: {:?}", res.items));
    assert!(
        pin.insert_snippet.is_none(),
        "existing `()` after cursor must suppress snippet parens: {pin:?}"
    );
}

#[test]
fn p1_goto_def_soundness_block_locals_derives_macros_and_assoc_types() {
    let dir = TempDir::new("p1_def_soundness");
    let ws = &dir.path;
    for sub in ["pm_crate/src", "fut_a/src", "fut_b/src", "app/src"] {
        fs::create_dir_all(ws.join(sub)).unwrap();
    }
    fs::write(
        ws.join("Cargo.toml"),
        "[workspace]\nmembers = [\"pm_crate\", \"fut_a\", \"fut_b\", \"app\"]\nresolver = \"2\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("pm_crate/Cargo.toml"),
        "[package]\nname = \"pm_crate\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[lib]\nproc-macro = true\n",
    )
    .unwrap();
    let pm_lib = ws.join("pm_crate/src/lib.rs");
    let pm_src = concat!(
        "#[proc_macro_derive(MyDerive)]\n",
        "pub fn derive_my_derive(_input: ()) {}\n",
    );
    fs::write(&pm_lib, pm_src).unwrap();

    fs::write(
        ws.join("fut_a/Cargo.toml"),
        "[package]\nname = \"fut_a\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    let fut_a_lib = ws.join("fut_a/src/lib.rs");
    fs::write(
        &fut_a_lib,
        concat!(
            "use core::future::Future;\n",
            "use core::pin::Pin;\n",
            "use core::task::{Context, Poll};\n",
            "pub struct SharedFut;\n",
            "impl Future for SharedFut {\n",
            "    type Output = u32;\n",
            "    fn poll(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<u32> { Poll::Ready(1) }\n",
            "}\n",
            "pub fn make_a() -> SharedFut { SharedFut }\n",
        ),
    )
    .unwrap();

    fs::write(
        ws.join("fut_b/Cargo.toml"),
        "[package]\nname = \"fut_b\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    let fut_b_lib = ws.join("fut_b/src/lib.rs");
    fs::write(
        &fut_b_lib,
        concat!(
            "use core::future::Future;\n",
            "use core::pin::Pin;\n",
            "use core::task::{Context, Poll};\n",
            "pub struct SharedFut;\n",
            "impl Future for SharedFut {\n",
            "    type Output = u32;\n",
            "    fn poll(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<u32> { Poll::Ready(2) }\n",
            "}\n",
            "pub fn make_b() -> SharedFut { SharedFut }\n",
        ),
    )
    .unwrap();

    fs::write(
        ws.join("app/Cargo.toml"),
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\npm_crate = { path = \"../pm_crate\" }\nfut_a = { path = \"../fut_a\" }\nfut_b = { path = \"../fut_b\" }\n",
    )
    .unwrap();

    fs::write(
        ws.join("app/src/other.rs"),
        concat!(
            "pub struct Opt { pub name: u32 }\n",
            "pub struct Shadowed;\n",
            "pub struct Dup {}\n",
            "#[allow(non_snake_case)]\n",
            "pub fn Dup() {}\n",
            "pub fn read(_x: u32) -> u32 { 0 }\n",
            "pub trait MyDerive {}\n",
        ),
    )
    .unwrap();

    fs::write(ws.join("app/src/reexp.rs"), "pub use pm_crate::MyDerive;\n").unwrap();

    let app_lib = ws.join("app/src/lib.rs");
    let app_src = concat!(
        "pub mod other;\n",
        "pub mod reexp;\n",
        "use crate::other::MyDerive;\n",
        "macro_rules! cfg_wrap { ($($it:item)*) => { $($it)* }; }\n",
        "macro_rules! check_expr { ($a:expr, $b:expr) => { let _ = ($a, $b); }; }\n",
        "macro_rules! DOC_MAC { () => { \"hello\" }; }\n",
        "cfg_wrap! {\n",
        "    pub trait WrapExt {\n",
        "        fn wrap_helper(&self) -> u32 { 1 }\n",
        "    }\n",
        "}\n",
        "pub struct WrapTarget { pub val: u32 }\n",
        "impl WrapExt for WrapTarget {}\n",
        "pub enum Kind { Alpha, Beta }\n",
        "#[derive(reexp::MyDerive)]\n",
        "#[doc = concat!(DOC_MAC!())]\n",
        "pub struct DerivedHolder {\n",
        "    pub name: u32,\n",
        "}\n",
        "pub trait MyIter {\n",
        "    type Item;\n",
        "    fn next_item(&mut self) -> Option<Self::Item>;\n",
        "}\n",
        "pub trait SubIter: MyIter {}\n",
        "pub struct Counter;\n",
        "impl MyIter for Counter {\n",
        "    type Item = u8;\n",
        "    fn next_item(&mut self) -> Option<Self::Item> { None }\n",
        "}\n",
        "pub fn use_assoc(_a: &dyn MyIter<Item = u8>, _b: &dyn SubIter<Item = u8>, _c: &dyn MyIter<Invalid = u8>) {}\n",
        "pub struct N;\n",
        "pub fn array_const<const N: usize>() -> [N; N] { loop {} }\n",
        "pub fn type_vs_val_ns() {\n",
        "    let _t: other::Dup;\n",
        "    let _v = other::Dup;\n",
        "}\n",
        "pub fn block_local_and_macros(w: &WrapTarget) {\n",
        "    struct Opt { name: u32 }\n",
        "    let name = 1u32;\n",
        "    let o = Opt { name };\n",
        "    let _ = o.name;\n",
        "    use crate::Kind::*;\n",
        "    let _ = Alpha;\n",
        "    check_expr!(Kind::Beta, w.val);\n",
        "    let _ = w.wrap_helper();\n",
        "}\n",
        "pub fn block_use_shadows_generic<Shadowed>() {\n",
        "    use crate::other::Shadowed;\n",
        "    let _: Shadowed;\n",
        "}\n",
        "pub trait ReaderTrait {\n",
        "    fn read(&self) -> u32 { crate::other::read(1) }\n",
        "}\n",
        "pub fn free_read_not_shadowed_by_trait_method() -> u32 {\n",
        "    use crate::other::read;\n",
        "    read(42)\n",
        "}\n",
        "pub async fn await_disambig() -> u32 {\n",
        "    let _a = fut_a::make_a().await;\n",
        "    fut_b::make_b().await\n",
        "}\n",
    );
    fs::write(&app_lib, app_src).unwrap();

    let world_p = ws.join(".rsym/world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_p.clone(),
        shards_dir: ws.join(".rsym/shards"),
        include_std: true,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world_p).unwrap();

    // 1. Block-local `struct Opt` + shorthand `Opt { name }` + `o.name` shadows `other::Opt`.
    let opt_use_off = app_src.find("Opt { name }").unwrap() as u32 + 1;
    let opt_defs = engine
        .goto_def_at_offset(&app_lib, opt_use_off, None)
        .unwrap();
    assert_eq!(opt_defs.len(), 1, "block-local Opt: {opt_defs:?}");
    assert!(
        Path::new(&opt_defs[0].location.file).ends_with("app/src/lib.rs"),
        "must jump to block-local Opt, not other::Opt: {opt_defs:?}"
    );
    let short_field_off = app_src.find("Opt { name }").unwrap() as u32 + "Opt { ".len() as u32 + 1;
    let short_defs = engine
        .goto_def_at_offset(&app_lib, short_field_off, None)
        .unwrap();
    assert!(
        short_defs
            .iter()
            .any(|d| d.kind == "field" && Path::new(&d.location.file).ends_with("app/src/lib.rs")),
        "shorthand Opt {{ name }} must include block-local field: {short_defs:?}"
    );
    let field_use_off =
        app_src.find("let _ = o.name;").unwrap() as u32 + "let _ = o.".len() as u32 + 1;
    let field_defs = engine
        .goto_def_at_offset(&app_lib, field_use_off, None)
        .unwrap();
    assert_eq!(field_defs.len(), 1, "block-local field: {field_defs:?}");
    assert!(
        Path::new(&field_defs[0].location.file).ends_with("app/src/lib.rs"),
        "o.name must jump to block-local Opt.name: {field_defs:?}"
    );

    // 2. Function-local glob `use crate::Kind::*; let _ = Alpha;`
    let alpha_off = app_src.find("let _ = Alpha;").unwrap() as u32 + "let _ = ".len() as u32 + 1;
    let alpha_defs = engine
        .goto_def_at_offset(&app_lib, alpha_off, None)
        .unwrap();
    assert_eq!(alpha_defs.len(), 1, "fn-local glob Alpha: {alpha_defs:?}");
    assert_eq!(alpha_defs[0].name, "Alpha");

    // 3. Block-local `use crate::other::Shadowed;` shadows generic param `Shadowed`.
    let shad_off = app_src.find("let _: Shadowed;").unwrap() as u32 + "let _: ".len() as u32 + 1;
    let shad_defs = engine.goto_def_at_offset(&app_lib, shad_off, None).unwrap();
    assert_eq!(shad_defs.len(), 1, "block use Shadowed: {shad_defs:?}");
    assert!(
        shad_defs[0].location.file.ends_with("other.rs"),
        "block-local use must shadow generic param: {shad_defs:?}"
    );

    // 4. `#[derive(reexp::MyDerive)]` jumps to `pm_crate` `derive_my_derive`, NOT `trait MyDerive`.
    let derive_off = app_src.find("#[derive(reexp::MyDerive)]").unwrap() as u32
        + "#[derive(reexp::".len() as u32
        + 1;
    let derive_defs = engine
        .goto_def_at_offset(&app_lib, derive_off, None)
        .unwrap();
    assert_eq!(derive_defs.len(), 1, "proc_macro_derive: {derive_defs:?}");
    assert!(
        Path::new(&derive_defs[0].location.file).ends_with("pm_crate/src/lib.rs"),
        "derive must target pm_crate fn, not trait MyDerive: {derive_defs:?}"
    );
    assert_eq!(derive_defs[0].name, "derive_my_derive");

    // 5. `#[doc = concat!(DOC_MAC!())]` still resolves `DOC_MAC` inside attr.
    let doc_mac_off = app_src.find("DOC_MAC!()").unwrap() as u32 + 2;
    let doc_mac_defs = engine
        .goto_def_at_offset(&app_lib, doc_mac_off, None)
        .unwrap();
    assert_eq!(
        doc_mac_defs.len(),
        1,
        "DOC_MAC inside #[doc]: {doc_mac_defs:?}"
    );
    assert_eq!(doc_mac_defs[0].name, "DOC_MAC");

    // 6. Associated type bindings: direct, super-trait, unknown (empty), and `Self::Item`.
    let direct_assoc =
        app_src.find("MyIter<Item = u8>").unwrap() as u32 + "MyIter<".len() as u32 + 1;
    let d_assoc = engine
        .goto_def_at_offset(&app_lib, direct_assoc, None)
        .unwrap();
    assert_eq!(d_assoc.len(), 1, "MyIter<Item = u8>: {d_assoc:?}");
    assert_eq!(d_assoc[0].name, "Item");

    let super_assoc =
        app_src.find("SubIter<Item = u8>").unwrap() as u32 + "SubIter<".len() as u32 + 1;
    let s_assoc = engine
        .goto_def_at_offset(&app_lib, super_assoc, None)
        .unwrap();
    assert_eq!(s_assoc.len(), 1, "SubIter<Item = u8>: {s_assoc:?}");
    assert_eq!(s_assoc[0].name, "Item");

    let invalid_assoc =
        app_src.find("MyIter<Invalid = u8>").unwrap() as u32 + "MyIter<".len() as u32 + 1;
    let inv_defs = engine
        .goto_def_at_offset(&app_lib, invalid_assoc, None)
        .unwrap();
    assert!(
        inv_defs.is_empty(),
        "unknown assoc type binding must return empty: {inv_defs:?}"
    );

    let self_item =
        app_src.find("Option<Self::Item>").unwrap() as u32 + "Option<Self::".len() as u32 + 1;
    let self_item_defs = engine
        .goto_def_at_offset(&app_lib, self_item, None)
        .unwrap();
    assert_eq!(self_item_defs.len(), 1, "Self::Item: {self_item_defs:?}");
    let trait_item_line = app_src[..app_src.find("    type Item;").unwrap()]
        .bytes()
        .filter(|&b| b == b'\n')
        .count() as u32
        + 1;
    assert_eq!(
        self_item_defs[0].location.line, trait_item_line,
        "Self::Item must jump to trait's type Item; decl: {self_item_defs:?}"
    );

    // 7. Macro-wrapped method narrows def location to `fn wrap_helper`, and expr macro args resolve.
    let wrap_call_off = app_src.find("w.wrap_helper()").unwrap() as u32 + 3;
    let wrap_defs = engine
        .goto_def_at_offset(&app_lib, wrap_call_off, None)
        .unwrap();
    assert_eq!(wrap_defs.len(), 1, "wrap_helper: {wrap_defs:?}");
    let wrap_line = app_src[..app_src.find("fn wrap_helper").unwrap()]
        .bytes()
        .filter(|&b| b == b'\n')
        .count() as u32
        + 1;
    assert_eq!(
        wrap_defs[0].location.line, wrap_line,
        "macro-wrapped method must narrow to exact fn line: {wrap_defs:?}"
    );

    let expr_var_off = app_src.find("Kind::Beta").unwrap() as u32 + "Kind::".len() as u32 + 1;
    let expr_var_defs = engine
        .goto_def_at_offset(&app_lib, expr_var_off, None)
        .unwrap();
    assert_eq!(
        expr_var_defs.len(),
        1,
        "expr macro Kind::Beta: {expr_var_defs:?}"
    );
    assert_eq!(expr_var_defs[0].name, "Beta");

    let expr_field_off = app_src.find("w.val").unwrap() as u32 + 2;
    let expr_field_defs = engine
        .goto_def_at_offset(&app_lib, expr_field_off, None)
        .unwrap();
    assert_eq!(
        expr_field_defs.len(),
        1,
        "expr macro w.val: {expr_field_defs:?}"
    );
    assert_eq!(expr_field_defs[0].name, "val");

    // 8. Const generic param in array length `[N; N]` prefers value namespace (`const N`),
    //    while the element type `[N; N]` resolves to `struct N`.
    let arr_ty_off = app_src.find("[N; N]").unwrap() as u32 + 1;
    let arr_ty_defs = engine
        .goto_def_at_offset(&app_lib, arr_ty_off, None)
        .unwrap();
    assert_eq!(arr_ty_defs.len(), 1, "[N; N] elem type: {arr_ty_defs:?}");
    assert_eq!(arr_ty_defs[0].kind, "struct");

    let arr_len_off = app_src.find("[N; N]").unwrap() as u32 + "[N; ".len() as u32;
    let arr_len_defs = engine
        .goto_def_at_offset(&app_lib, arr_len_off, None)
        .unwrap();
    assert_eq!(arr_len_defs.len(), 1, "[N; N] length: {arr_len_defs:?}");
    assert!(
        arr_len_defs[0].signature.contains("const N"),
        "array length N must jump to `const N: usize`, not `struct N`: {arr_len_defs:?}"
    );

    // 9. Type vs value namespace disambiguation for `other::Dup`.
    let ty_dup_off =
        app_src.find("let _t: other::Dup;").unwrap() as u32 + "let _t: other::".len() as u32 + 1;
    let ty_dup = engine
        .goto_def_at_offset(&app_lib, ty_dup_off, None)
        .unwrap();
    assert_eq!(ty_dup.len(), 1, "type-pos Dup: {ty_dup:?}");
    assert_eq!(ty_dup[0].kind, "struct");

    let val_dup_off =
        app_src.find("let _v = other::Dup;").unwrap() as u32 + "let _v = other::".len() as u32 + 1;
    let val_dup = engine
        .goto_def_at_offset(&app_lib, val_dup_off, None)
        .unwrap();
    assert_eq!(val_dup.len(), 1, "value-pos Dup: {val_dup:?}");
    assert_eq!(val_dup[0].kind, "fn");

    // 10. Trait method `fn read(&self)` in same module must not shadow imported free `read(42)`.
    let read_call_off = app_src.find("read(42)").unwrap() as u32 + 1;
    let read_defs = engine
        .goto_def_at_offset(&app_lib, read_call_off, None)
        .unwrap();
    assert_eq!(read_defs.len(), 1, "free read(42): {read_defs:?}");
    assert!(
        read_defs[0].location.file.ends_with("other.rs"),
        "free read(42) must resolve to other::read, not ReaderTrait::read: {read_defs:?}"
    );

    // 11. `.await` disambiguates same-named `SharedFut` across `fut_a` vs `fut_b`.
    let await_a_off =
        app_src.find("fut_a::make_a().await").unwrap() as u32 + "fut_a::make_a().".len() as u32 + 1;
    let await_a = engine
        .goto_def_at_offset(&app_lib, await_a_off, None)
        .unwrap();
    assert_eq!(await_a.len(), 1, "fut_a .await: {await_a:?}");
    assert!(
        Path::new(&await_a[0].location.file).ends_with("fut_a/src/lib.rs"),
        "fut_a .await must hit fut_a::SharedFut::poll: {await_a:?}"
    );

    let await_b_off =
        app_src.find("fut_b::make_b().await").unwrap() as u32 + "fut_b::make_b().".len() as u32 + 1;
    let await_b = engine
        .goto_def_at_offset(&app_lib, await_b_off, None)
        .unwrap();
    assert_eq!(await_b.len(), 1, "fut_b .await: {await_b:?}");
    assert!(
        Path::new(&await_b[0].location.file).ends_with("fut_b/src/lib.rs"),
        "fut_b .await must hit fut_b::SharedFut::poll: {await_b:?}"
    );
}

#[test]
fn p2_extract_unattached_goto_def_and_sig_help_regressions() {
    let dir = TempDir::new("p2_def_sig_edit");
    let ws = &dir.path;
    for sub in ["dep/src", "app/src"] {
        fs::create_dir_all(ws.join(sub)).unwrap();
    }
    fs::write(
        ws.join("Cargo.toml"),
        "[workspace]\nmembers = [\"dep\", \"app\"]\nresolver = \"2\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("dep/Cargo.toml"),
        "[package]\nname = \"dep\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(ws.join("dep/src/lib.rs"), "pub struct Sneaky;\n").unwrap();

    fs::write(
        ws.join("app/Cargo.toml"),
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\ndep = { path = \"../dep\" }\n",
    )
    .unwrap();

    // Unattached file NOT declared with `mod unattached;` in `app/src/lib.rs`: its `use dep::Sneaky;`
    // MUST NOT leak into `MOD_ROOT`!
    fs::write(ws.join("app/src/unattached.rs"), "use dep::Sneaky;\n").unwrap();
    fs::write(ws.join("app/src/included.txt"), "hello included\n").unwrap();

    let app_lib = ws.join("app/src/lib.rs");
    let app_src = concat!(
        "pub struct Concrete;\n",
        "pub trait MyTrait { fn make_item() -> u32; }\n",
        "impl MyTrait for Concrete { fn make_item() -> u32 { 7 } }\n",
        "pub struct Tag(pub u8);\n",
        "pub struct Path {}\n",
        "pub const Path: u8 = 0;\n",
        "pub struct Foo { pub field: i32 }\n",
        "pub enum Baz { Abc(Foo), None }\n",
        "pub struct Bar(pub Baz);\n",
        "/// Doc for add_one.\n",
        "pub fn add_one(x: i32) -> i32 { x + 1 }\n",
        "pub struct TupS(pub u32, pub i32, pub f32, pub u16);\n",
        "pub struct RecS { pub a: u8, pub b: bool }\n",
        "pub trait SuperTr { type SuperAssoc; }\n",
        "pub trait SubTr<T>: SuperTr { type SubAssoc; }\n",
        "pub struct MethodHost;\n",
        "impl MethodHost { pub fn greet(&self, n: u32) -> u32 { n } }\n",
        "pub struct Callable;\n",
        "impl core::ops::FnOnce<(i32, f64)> for Callable { type Output = char; }\n",
        "impl core::ops::Fn<(i32, f64)> for Callable {}\n",
        "pub struct AmbigCallable;\n",
        "impl core::ops::FnOnce<(i32, f64)> for AmbigCallable { type Output = char; }\n",
        "impl core::ops::FnOnce<(char, char)> for AmbigCallable { type Output = f64; }\n",
        "macro_rules! wrap_call { ($e:expr) => { $e }; }\n",
        "pub fn test_all<'lt>(_: &'lt ()) -> u32 {\n",
        "    let _leak: Sneaky;\n",
        "    const LOCAL_K: u32 = 9;\n",
        "    let _k = LOCAL_K;\n",
        "    let _ufcs = <Concrete as MyTrait>::make_item();\n",
        "    match Tag(Path) {\n",
        "        Tag(Path) => {}\n",
        "        _ => {}\n",
        "    }\n",
        "    let _off = core::mem::offset_of!(Bar, 0.Abc.0.field);\n",
        "    let _inc = include_str!(\"included.txt\");\n",
        "    mod inner_m { pub(super) struct InnerS; }\n",
        "    use inner_m::InnerS;\n",
        "    let _in_s = InnerS;\n",
        "    'outer: loop {\n",
        "        break 'outer;\n",
        "    }\n",
        "    if true {\n",
        "        return 1;\n",
        "    } else if false {\n",
        "        return 2;\n",
        "    }\n",
        "    let TupS(0, .., ) = TupS(0, 1, 2.0, 3);\n",
        "    let TupS(1, .., 1) = TupS(0, 1, 2.0, 3);\n",
        "    let _r = RecS { b: true, };\n",
        "    let _ = wrap_call!(add_one(1));\n",
        "    let _ = MethodHost::greet(&MethodHost, 1);\n",
        "    let _ = Callable(1, 2.0);\n",
        "    let _ = AmbigCallable(1, 2.0);\n",
        "    let (1, 3, .., ): (i32, i32, i32, i32) = (1, 3, 4, 5);\n",
        "    let (1, 3, .., );\n",
        "    0\n",
        "}\n",
        "pub fn takes_bound(_x: impl SubTr<u8>) {}\n",
        "pub fn shadow_include_mod() {\n",
        "    macro_rules! include_str { (\"included.txt\") => { \"\" }; }\n",
        "    let _s = include_str!(\"included.txt\");\n",
        "}\n",
    );
    fs::write(&app_lib, app_src).unwrap();

    let world_p = ws.join(".rsym/world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_p.clone(),
        shards_dir: ws.join(".rsym/shards"),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world_p).unwrap();

    // 1. Unattached file's `use dep::Sneaky;` must NOT leak into `MOD_ROOT`.
    let leak_off = app_src.find("let _leak: Sneaky;").unwrap() as u32 + "let _leak: ".len() as u32;
    assert!(
        engine
            .goto_def_at_offset(&app_lib, leak_off, None)
            .unwrap()
            .is_empty(),
        "unattached file import must not leak into MOD_ROOT"
    );

    // 2. Block-local `const LOCAL_K`.
    let k_off = app_src.find("let _k = LOCAL_K;").unwrap() as u32 + "let _k = ".len() as u32 + 1;
    let k_defs = engine.goto_def_at_offset(&app_lib, k_off, None).unwrap();
    assert_eq!(k_defs.len(), 1, "local const: {k_defs:?}");
    assert_eq!(k_defs[0].name, "LOCAL_K");

    // 3. UFCS `<Concrete as MyTrait>::make_item` jumps to concrete `impl MyTrait for Concrete`.
    let ufcs_off = app_src.find("::make_item()").unwrap() as u32 + 3;
    let ufcs_defs = engine.goto_def_at_offset(&app_lib, ufcs_off, None).unwrap();
    assert_eq!(ufcs_defs.len(), 1, "UFCS concrete impl: {ufcs_defs:?}");
    assert_eq!(
        ufcs_defs[0].location.line, 3,
        "must hit impl line 3: {ufcs_defs:?}"
    );

    // 4. Bare `IDENT_PAT` `Tag(Path)` jumps ONLY to `const Path` (rejecting braced `struct Path {}`).
    let pat_off = app_src.find("Tag(Path) =>").unwrap() as u32 + "Tag(".len() as u32 + 1;
    let pat_defs = engine.goto_def_at_offset(&app_lib, pat_off, None).unwrap();
    assert_eq!(
        pat_defs.len(),
        1,
        "only const Path, not braced struct: {pat_defs:?}"
    );
    assert_eq!(pat_defs[0].kind, "const");

    // 5. Chained `offset_of!(Bar, 0.Abc.0.field)` navigates both variant `Abc` and field `field`.
    let off_var = app_src.find("0.Abc.0.field").unwrap() as u32 + 3;
    let off_var_defs = engine.goto_def_at_offset(&app_lib, off_var, None).unwrap();
    assert_eq!(off_var_defs.len(), 1, "offset_of variant: {off_var_defs:?}");
    assert_eq!(off_var_defs[0].name, "Abc");
    let off_fld = app_src.find("0.Abc.0.field").unwrap() as u32 + "0.Abc.0.".len() as u32 + 1;
    let off_fld_defs = engine.goto_def_at_offset(&app_lib, off_fld, None).unwrap();
    assert_eq!(off_fld_defs.len(), 1, "offset_of field: {off_fld_defs:?}");
    assert_eq!(off_fld_defs[0].name, "field");

    // 6. `include_str!("included.txt")` jumps to file; shadowed `macro_rules! include_str` returns empty.
    let inc_off = app_src.find("include_str!(\"included.txt\")").unwrap() as u32
        + "include_str!(\"".len() as u32
        + 2;
    let inc_defs = engine.goto_def_at_offset(&app_lib, inc_off, None).unwrap();
    assert_eq!(inc_defs.len(), 1, "include_str file: {inc_defs:?}");
    assert!(inc_defs[0].location.file.ends_with("included.txt"));

    let shad_inc_off = app_src.rfind("include_str!(\"included.txt\")").unwrap() as u32
        + "include_str!(\"".len() as u32
        + 2;
    assert!(
        engine
            .goto_def_at_offset(&app_lib, shad_inc_off, None)
            .unwrap()
            .is_empty(),
        "shadowed include_str! must not resolve as builtin"
    );

    // 7. Block-local `use inner_m::InnerS;` (`use_inside_body`).
    let use_in_off =
        app_src.find("use inner_m::InnerS;").unwrap() as u32 + "use inner_m::".len() as u32 + 1;
    let use_in_defs = engine
        .goto_def_at_offset(&app_lib, use_in_off, None)
        .unwrap();
    assert_eq!(use_in_defs.len(), 1, "use_inside_body: {use_in_defs:?}");
    assert_eq!(use_in_defs[0].name, "InnerS");

    // 8. Lifetimes, labels, and control-flow keywords at right token boundary!
    let lt_off = (app_src.find("&'lt ()").unwrap() + "&'lt".len()) as u32;
    let lt_defs = engine.goto_def_at_offset(&app_lib, lt_off, None).unwrap();
    assert_eq!(lt_defs.len(), 1, "lifetime boundary: {lt_defs:?}");
    assert_eq!(lt_defs[0].name, "'lt");

    let brk_off = (app_src.find("break 'outer;").unwrap() + "break".len()) as u32;
    let brk_defs = engine.goto_def_at_offset(&app_lib, brk_off, None).unwrap();
    assert_eq!(brk_defs.len(), 1, "break -> loop: {brk_defs:?}");
    assert_eq!(brk_defs[0].name, "loop");

    let ret_off = (app_src.find("return 1;").unwrap() + "return".len()) as u32;
    let ret_defs = engine.goto_def_at_offset(&app_lib, ret_off, None).unwrap();
    assert_eq!(ret_defs.len(), 1, "return -> fn: {ret_defs:?}");
    assert_eq!(ret_defs[0].name, "fn");

    let elif_off = (app_src.find("else if false").unwrap() + "else if".len()) as u32;
    let elif_defs = engine.goto_def_at_offset(&app_lib, elif_off, None).unwrap();
    assert_eq!(elif_defs.len(), 1, "else if -> root if: {elif_defs:?}");
    assert_eq!(elif_defs[0].name, "if");

    // 9. Signature help: unclosed call `add_one(\n}`, tuple_struct_pat_rest, records, generics+assocs,
    //    macro-unwrapped call, UFCS `self: &MethodHost`, Fn impl (unique vs ambiguous), tuple pats!
    let unclosed = format!("{app_src}fn u() {{\n    add_one(\n}}\n");
    let unclosed_off = (unclosed.rfind("add_one(").unwrap() + "add_one(".len()) as u32;
    let sh_unclosed = engine
        .signature_help_with_overlay(&app_lib, unclosed_off, Some(&unclosed), None)
        .unwrap()
        .expect("unclosed call sig help");
    assert!(
        sh_unclosed.label.contains("fn add_one(x: i32) -> i32"),
        "{sh_unclosed:?}"
    );

    let rest_after = (app_src.find("TupS(0, .., )").unwrap() + "TupS(0, .., ".len()) as u32;
    let sh_rest_after = engine
        .signature_help_with_overlay(&app_lib, rest_after, None, None)
        .unwrap()
        .expect("tuple struct pat after rest");
    assert_eq!(sh_rest_after.active_parameter, 3, "{sh_rest_after:?}");

    let rest_on = (app_src.find("TupS(1, .., 1)").unwrap() + "TupS(1, ..".len()) as u32;
    let sh_rest_on = engine
        .signature_help_with_overlay(&app_lib, rest_on, None, None)
        .unwrap()
        .expect("tuple struct pat on rest");
    assert_eq!(sh_rest_on.active_parameter, 1, "{sh_rest_on:?}");

    let rec_off = (app_src.find("RecS { b: true, }").unwrap() + "RecS { b: true, ".len()) as u32;
    let sh_rec = engine
        .signature_help_with_overlay(&app_lib, rec_off, None, None)
        .unwrap()
        .expect("record literal sig help");
    assert_eq!(sh_rec.label, "struct RecS { b: bool, a: u8 }", "{sh_rec:?}");
    assert_eq!(sh_rec.active_parameter, 1);

    let gen_off = (app_src.find("SubTr<u8>").unwrap() + "SubTr<".len()) as u32;
    let sh_gen = engine
        .signature_help_with_overlay(&app_lib, gen_off, None, None)
        .unwrap()
        .expect("trait bound generic sig help");
    assert!(
        sh_gen.label.contains("SubAssoc = \u{2026}")
            && sh_gen.label.contains("SuperAssoc = \u{2026}"),
        "trait + supertrait assocs: {sh_gen:?}"
    );

    let mac_call_off =
        (app_src.find("wrap_call!(add_one(1))").unwrap() + "wrap_call!(add_one(".len()) as u32;
    let sh_mac = engine
        .signature_help_with_overlay(&app_lib, mac_call_off, None, None)
        .unwrap()
        .expect("macro-unwrapped sig help");
    assert!(
        sh_mac.label.contains("fn add_one(x: i32) -> i32"),
        "{sh_mac:?}"
    );

    let ufcs_call_off =
        (app_src.find("MethodHost::greet(").unwrap() + "MethodHost::greet(".len()) as u32;
    let sh_ufcs = engine
        .signature_help_with_overlay(&app_lib, ufcs_call_off, None, None)
        .unwrap()
        .expect("UFCS method sig help");
    assert!(sh_ufcs.label.contains("self: &MethodHost"), "{sh_ufcs:?}");

    let fn_impl_off = (app_src.find("Callable(1, 2.0)").unwrap() + "Callable(1, ".len()) as u32;
    let sh_fn_impl = engine
        .signature_help_with_overlay(&app_lib, fn_impl_off, None, None)
        .unwrap()
        .expect("Fn impl sig help");
    assert_eq!(sh_fn_impl.label, "<Callable as Fn>::call(i32, f64) -> char");
    assert_eq!(sh_fn_impl.active_parameter, 1);

    let ambig_off =
        (app_src.find("AmbigCallable(1, 2.0)").unwrap() + "AmbigCallable(1, ".len()) as u32;
    assert!(
        engine
            .signature_help_with_overlay(&app_lib, ambig_off, None, None)
            .unwrap()
            .is_none(),
        "ambiguous FnOnce impls must return None"
    );

    let tup_exp_off =
        (app_src.find("let (1, 3, .., ): (i32").unwrap() + "let (1, 3, .., ".len()) as u32;
    let sh_tup_exp = engine
        .signature_help_with_overlay(&app_lib, tup_exp_off, None, None)
        .unwrap()
        .expect("expected tuple pat with rest");
    assert_eq!(sh_tup_exp.label, "(i32, i32, i32, i32)");
    assert_eq!(sh_tup_exp.active_parameter, 3);

    let tup_free_off =
        (app_src.find("let (1, 3, .., );").unwrap() + "let (1, 3, .., ".len()) as u32;
    let sh_tup_free = engine
        .signature_help_with_overlay(&app_lib, tup_free_off, None, None)
        .unwrap()
        .expect("free tuple pat with rest");
    assert_eq!(sh_tup_free.label, "(i32, i32)");
    assert_eq!(sh_tup_free.active_parameter, 1);
}

#[test]
fn p3_conformance_ops_conversions_type_def_impl_sig_help_hover_and_scip() {
    let dir = TempDir::new("p3_def_conformance");
    let ws = &dir.path;
    for sub in ["dep/src", "mac/src", "app/src"] {
        fs::create_dir_all(ws.join(sub)).unwrap();
    }
    fs::write(
        ws.join("Cargo.toml"),
        "[workspace]\nmembers = [\"dep\", \"mac\", \"app\"]\nresolver = \"2\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("dep/Cargo.toml"),
        "[package]\nname = \"dep\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("dep/src/lib.rs"),
        concat!(
            "//! Dep crate docs.\n",
            "pub struct SecretBox {\n",
            "    pub visible: i32,\n",
            "    hidden: i32,\n",
            "}\n",
            "pub struct SecretTuple(pub i32, i32);\n",
        ),
    )
    .unwrap();
    fs::write(
        ws.join("mac/Cargo.toml"),
        "[package]\nname = \"mac\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[lib]\nproc-macro = true\n",
    )
    .unwrap();
    fs::write(
        ws.join("mac/src/lib.rs"),
        "#[proc_macro]\npub fn fn_macro(_input: ()) {}\n",
    )
    .unwrap();
    fs::write(
        ws.join("app/Cargo.toml"),
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\ndep = { path = \"../dep\" }\nmac = { path = \"../mac\" }\n",
    )
    .unwrap();
    fs::write(ws.join("app/src/docs.md"), "Included docs from file.\n").unwrap();

    let app_lib = ws.join("app/src/lib.rs");
    let app_src = concat!(
        "/// Decl docs!\n",
        "extern crate dep;\n",
        "use mac::fn_macro;\n",
        "macro_rules! tri { ($e:expr) => { $e }; }\n",
        "macro_rules! outer_call { ($x:expr) => { tri!($x) }; }\n",
        "macro_rules! cfg_sync { ($($it:item)*) => { $($it)* }; }\n",
        "cfg_sync! {\n",
        "    pub mod futures {\n",
        "        pub struct Fut;\n",
        "    }\n",
        "    pub mod once_cell {\n",
        "        pub enum SetError { Already }\n",
        "    }\n",
        "    pub use self::once_cell::SetError;\n",
        "}\n",
        "#[doc = concat!(\"Hello\", \" \", \"World\")]\n",
        "pub struct DocConcat;\n",
        "#[doc = include_str!(\"docs.md\")]\n",
        "pub struct DocInclude;\n",
        "/// Docs for TargetStruct\n",
        "pub struct TargetStruct;\n",
        "pub type AliasNoDocs = TargetStruct;\n",
        "pub struct Bar;\n",
        "pub struct Foo { pub foo: Bar }\n",
        "pub type FooAlias = Foo;\n",
        "pub trait Marker {}\n",
        "impl Foo {}\n",
        "impl FooAlias {}\n",
        "impl Marker for &Foo {}\n",
        "pub struct Val;\n",
        "impl core::ops::Add for Val {\n",
        "    type Output = Val;\n",
        "    fn add(self, _rhs: Val) -> Val { Val }\n",
        "}\n",
        "impl core::ops::Add<usize> for Val {\n",
        "    type Output = Val;\n",
        "    fn add(self, _rhs: usize) -> Val { Val }\n",
        "}\n",
        "impl core::ops::Deref for Val {\n",
        "    type Target = Bar;\n",
        "    fn deref(&self) -> &Self::Target { loop {} }\n",
        "}\n",
        "pub struct SrcA;\n",
        "pub struct DstB;\n",
        "impl From<SrcA> for DstB {\n",
        "    fn from(_: SrcA) -> Self { DstB }\n",
        "}\n",
        "pub fn with_where<F, T>(f: F) -> T where F: FnOnce() -> T { f() }\n",
        "pub struct Wrap<T>(pub T);\n",
        "pub struct Pair<T>(pub T);\n",
        "pub trait Tr<U> {}\n",
        "pub fn apit<U>(_x: Wrap<impl Tr<U>>) {}\n",
        "pub fn take_val(_v: Val) -> i32 { 0 }\n",
        "pub fn check_all(a: SrcA) -> Result<(), DstB> {\n",
        "    fn_macro!();\n",
        "    let _ = Val + Val;\n",
        "    let _ = Val + 0usize;\n",
        "    let _ = *Val;\n",
        "    let _b: DstB = a.into();\n",
        "    let _e: Result<(), SrcA> = Err(SrcA);\n",
        "    Err(SrcA)?;\n",
        "    let _rec = Foo { foo: Bar };\n",
        "    let _sh = { let foo = Bar; Foo { foo } };\n",
        "    let _: dep::SecretBox;\n",
        "    let _: dep::SecretTuple;\n",
        "    let _ = with_where();\n",
        "    let _ = apit::<i8>();\n",
        "    let _ = Pair();\n",
        "    let _ = (|v| take_val(v))();\n",
        "    let _ = 42;\n",
        "    let _ = b\"abc\";\n",
        "    fn inner_block() {\n",
        "        struct LocalS;\n",
        "        impl LocalS {}\n",
        "        trait LocalT { fn m() {} }\n",
        "        impl LocalT for LocalS { fn m() {} }\n",
        "    }\n",
        "    Ok(())\n",
        "}\n",
    );
    fs::write(&app_lib, app_src).unwrap();

    let world_p = dir.path.join(".rsym/world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_p.clone(),
        shards_dir: dir.path.join(".rsym/shards"),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world_p).unwrap();

    // 1. Proc-macro function call + macro-in-macro `tri!` + `cfg_sync!` sibling `pub use SetError`.
    let pm_off = (app_src.find("fn_macro!()").unwrap() + 1) as u32;
    let pm_defs = engine.goto_def_at_offset(&app_lib, pm_off, None).unwrap();
    assert_eq!(pm_defs.len(), 1, "proc_macro call: {pm_defs:?}");
    assert_eq!(pm_defs[0].name, "fn_macro");

    let tri_off = (app_src.find("tri!($x)").unwrap() + 1) as u32;
    let tri_defs = engine.goto_def_at_offset(&app_lib, tri_off, None).unwrap();
    assert_eq!(tri_defs.len(), 1, "macro-in-macro tri!: {tri_defs:?}");
    assert_eq!(tri_defs[0].name, "tri");

    let se_off =
        (app_src.find("self::once_cell::SetError").unwrap() + "self::once_cell::".len() + 1) as u32;
    let se_defs = engine.goto_def_at_offset(&app_lib, se_off, None).unwrap();
    assert_eq!(se_defs.len(), 1, "cfg_sync sibling SetError: {se_defs:?}");
    assert_eq!(se_defs[0].name, "SetError");

    // 2. Binary `+` disambiguation (`Val + Val` vs `Val + 0usize`), prefix `*Val`, `.into()`, and `?` From.
    let add_val_off = app_src.find("Val + Val").unwrap() as u32 + 4;
    let add_usize_off = app_src.find("Val + 0usize").unwrap() as u32 + 4;
    let d_add1 = engine
        .goto_def_at_offset(&app_lib, add_val_off, None)
        .unwrap();
    let d_add2 = engine
        .goto_def_at_offset(&app_lib, add_usize_off, None)
        .unwrap();
    assert_eq!(d_add1.len(), 1, "Val + Val: {d_add1:?}");
    assert_eq!(d_add2.len(), 1, "Val + 0usize: {d_add2:?}");
    assert_ne!(
        d_add1[0].location.line, d_add2[0].location.line,
        "must disambiguate Add<Self> vs Add<usize>"
    );

    let deref_off = app_src.find("*Val").unwrap() as u32;
    let d_deref = engine
        .goto_def_at_offset(&app_lib, deref_off, None)
        .unwrap();
    assert_eq!(d_deref.len(), 1, "*Val deref: {d_deref:?}");
    assert_eq!(d_deref[0].name, "deref");

    let into_off = (app_src.find("a.into()").unwrap() + 3) as u32;
    let d_into = engine.goto_def_at_offset(&app_lib, into_off, None).unwrap();
    assert_eq!(d_into.len(), 1, "a.into() -> From::from: {d_into:?}");
    assert_eq!(d_into[0].name, "from");

    let try_off = (app_src.find("Err(SrcA)?").unwrap() + "Err(SrcA)".len()) as u32;
    let d_try = engine.goto_def_at_offset(&app_lib, try_off, None).unwrap();
    assert_eq!(d_try.len(), 1, "Err(SrcA)? -> From::from: {d_try:?}");
    assert_eq!(d_try[0].name, "from");

    // 3. `goto_type_definition` on shorthand record field `Foo { foo }`.
    let sh_off = (app_src.find("Foo { foo }").unwrap() + "Foo { ".len() + 1) as u32;
    let td_sh = engine
        .goto_type_def_at_offset(&app_lib, sh_off, None)
        .unwrap();
    assert_eq!(td_sh.len(), 1, "shorthand field type def: {td_sh:?}");
    assert_eq!(td_sh[0].name, "Bar");

    // 4. `goto_implementation`: includes type alias impl, excludes `impl Marker for &Foo`, handles block-local ADT & trait fn.
    let foo_decl_off = (app_src.find("pub struct Foo").unwrap() + "pub struct ".len() + 1) as u32;
    let foo_impls = engine
        .goto_impl_at_offset(&app_lib, foo_decl_off, None, 20)
        .unwrap();
    assert_eq!(
        foo_impls.len(),
        2,
        "expected impl Foo + impl FooAlias (no &Foo): {foo_impls:?}"
    );

    let local_s_off = (app_src.find("struct LocalS").unwrap() + "struct ".len() + 1) as u32;
    let local_s_impls = engine
        .goto_impl_at_offset(&app_lib, local_s_off, None, 20)
        .unwrap();
    assert_eq!(
        local_s_impls.len(),
        2,
        "block-local struct impls: {local_s_impls:?}"
    );

    let local_m_off =
        (app_src.find("trait LocalT { fn m").unwrap() + "trait LocalT { fn ".len()) as u32;
    let local_m_impls = engine
        .goto_impl_at_offset(&app_lib, local_m_off, None, 20)
        .unwrap();
    assert_eq!(
        local_m_impls.len(),
        1,
        "block-local trait fn override: {local_m_impls:?}"
    );

    // 5. `signature_help`: where-bound inlining, APIT guard, generic tuple struct `{unknown}`, closure param inference.
    let wh_off = (app_src.find("with_where()").unwrap() + "with_where(".len()) as u32;
    let sh_wh = engine
        .signature_help_with_overlay(&app_lib, wh_off, None, None)
        .unwrap()
        .expect("where inlined");
    assert!(sh_wh.label.contains("<F: FnOnce() -> T, T>"), "{sh_wh:?}");

    let apit_off = (app_src.find("apit::<i8>()").unwrap() + "apit::<i8>(".len()) as u32;
    let sh_apit = engine
        .signature_help_with_overlay(&app_lib, apit_off, None, None)
        .unwrap()
        .expect("apit");
    assert!(sh_apit.label.contains("Wrap<impl Tr<U>>"), "{sh_apit:?}");

    let pair_off = (app_src.find("Pair()").unwrap() + "Pair(".len()) as u32;
    let sh_pair = engine
        .signature_help_with_overlay(&app_lib, pair_off, None, None)
        .unwrap()
        .expect("pair");
    assert!(sh_pair.label.contains("{unknown})"), "{sh_pair:?}");

    let lam_off =
        (app_src.find("(|v| take_val(v))()").unwrap() + "(|v| take_val(v))(".len()) as u32;
    let sh_lam = engine
        .signature_help_with_overlay(&app_lib, lam_off, None, None)
        .unwrap()
        .expect("lambda");
    assert_eq!(sh_lam.label, "impl Fn(v: Val) -> i32");

    // 6. `hover`: cross-crate private field filtering, extern crate + decl docs, `#[doc = concat!/include_str!]`,
    //    type alias inherited docs, and literals.
    let sb_off = (app_src.find("dep::SecretBox").unwrap() + "dep::".len() + 1) as u32;
    let h_sb = engine
        .hover_at_offset(&app_lib, sb_off, None)
        .unwrap()
        .expect("SecretBox hover");
    assert!(h_sb.def.signature.contains("pub visible: i32"), "{h_sb:?}");
    assert!(h_sb.def.signature.contains("/* … */"), "{h_sb:?}");
    assert!(!h_sb.def.signature.contains("hidden"), "{h_sb:?}");

    let st_off = (app_src.find("dep::SecretTuple").unwrap() + "dep::".len() + 1) as u32;
    let h_st = engine
        .hover_at_offset(&app_lib, st_off, None)
        .unwrap()
        .expect("SecretTuple hover");
    assert!(h_st.def.signature.contains("/* … */"), "{h_st:?}");

    let ec_off = (app_src.find("extern crate dep").unwrap() + "extern crate ".len() + 1) as u32;
    let h_ec = engine
        .hover_at_offset(&app_lib, ec_off, None)
        .unwrap()
        .expect("extern crate hover");
    assert_eq!(h_ec.def.signature, "extern crate dep");
    assert!(
        h_ec.doc
            .as_deref()
            .is_some_and(|d| d.contains("Decl docs!") && d.contains("Dep crate docs.")),
        "{h_ec:?}"
    );

    let dc_off = (app_src.find("struct DocConcat").unwrap() + "struct ".len() + 1) as u32;
    let h_dc = engine
        .hover_at_offset(&app_lib, dc_off, None)
        .unwrap()
        .expect("DocConcat hover");
    assert_eq!(h_dc.doc.as_deref(), Some("Hello World"));

    let di_off = (app_src.find("struct DocInclude").unwrap() + "struct ".len() + 1) as u32;
    let h_di = engine
        .hover_at_offset(&app_lib, di_off, None)
        .unwrap()
        .expect("DocInclude hover");
    assert_eq!(h_di.doc.as_deref(), Some("Included docs from file."));

    let al_off = (app_src.find("type AliasNoDocs").unwrap() + "type ".len() + 1) as u32;
    let h_al = engine
        .hover_at_offset(&app_lib, al_off, None)
        .unwrap()
        .expect("AliasNoDocs hover");
    assert!(
        h_al.doc.as_deref().is_some_and(
            |d| d.contains("*This is the documentation for* `pub struct TargetStruct`")
        ),
        "{h_al:?}"
    );

    let bstr_off = app_src.find("b\"abc\"").unwrap() as u32 + 1;
    let h_bstr = engine
        .hover_at_offset(&app_lib, bstr_off, None)
        .unwrap()
        .expect("byte str hover");
    assert_eq!(h_bstr.def.signature, "&'static [u8; 3]");
}

#[test]
fn p0_1_macro_introduced_submodule_nav_hover_completion() {
    for mode in ["direct", "macro"] {
        let tmp = TempDir::new(&format!("p0_1_{mode}"));
        let ws = tmp.path.join("ws");
        fs::create_dir_all(ws.join("src")).unwrap();
        fs::create_dir_all(ws.join("dep/src")).unwrap();
        fs::write(
            ws.join("Cargo.toml"),
            "[package]\nname = \"test_macro\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\
             [dependencies]\ndep = { path = \"dep\" }\n",
        )
        .unwrap();
        fs::write(
            ws.join("dep/Cargo.toml"),
            "[package]\nname = \"dep\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        let dep_lib = if mode == "direct" {
            "mod api; pub use api::*;\n"
        } else {
            "macro_rules! expose { () => { mod api; pub use api::*; } }\nexpose!();\n"
        };
        fs::write(ws.join("dep/src/lib.rs"), dep_lib).unwrap();
        fs::write(
            ws.join("dep/src/api.rs"),
            "pub const PLAIN: u32 = 1;\n\
             macro_rules! emit { () => { pub const VIA_MACRO: u32 = 2; } }\n\
             emit!();\n",
        )
        .unwrap();
        let lib_src = "pub fn read() -> u32 { dep::PLAIN + dep::VIA_MACRO }\n";
        let lib_path = ws.join("src/lib.rs");
        fs::write(&lib_path, lib_src).unwrap();

        let world_path = tmp.path.join("world.ridx");
        index_workspace(&IndexOptions {
            manifest_path: ws.join("Cargo.toml"),
            world_path: world_path.clone(),
            shards_dir: tmp.path.join("shards"),
            include_std: false,
            threads: 2,
            ..Default::default()
        })
        .unwrap();
        let engine = NavEngine::open(&world_path).unwrap();

        for (sym, pref) in [("PLAIN", "PL"), ("VIA_MACRO", "VI")] {
            let off = (lib_src.find(sym).unwrap() + 1) as u32;
            let defs = engine
                .goto_def_with_overlay(&lib_path, off, Some(lib_src), None)
                .unwrap();
            assert!(
                !defs.is_empty()
                    && defs
                        .iter()
                        .all(|d| Path::new(&d.location.file).ends_with("dep/src/api.rs")),
                "{mode}/{sym}: F12 failed: {defs:?}"
            );
            let hover = engine
                .hover_with_overlay(&lib_path, off, Some(lib_src), None)
                .unwrap();
            assert!(hover.is_some(), "{mode}/{sym}: Hover missing");

            let cut = lib_src.replacen(sym, pref, 1);
            let comp_off = (cut.find(&format!("dep::{pref}")).unwrap() + 5 + pref.len()) as u32;
            let mut ov = DirtyOverlay::new();
            ov.insert(
                engine
                    .parse_overlay_file(&lib_path, Arc::from(cut.as_str()))
                    .unwrap(),
            );
            let res = engine
                .complete_with_overlay_cancel(&lib_path, comp_off, Some(&cut), Some(&ov), 50, None)
                .unwrap();
            assert!(
                res.items.iter().any(|it| it.label == sym),
                "{mode}/{sym}: completion missing in {:?}",
                res.items.iter().map(|i| &i.label).collect::<Vec<_>>()
            );
        }
    }
}

#[test]
fn p0_2_nested_shadowed_local_type_impl_binding() {
    let tmp = TempDir::new("p0_2_nested_local");
    let ws = tmp.path.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"scope\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    let both = "fn f(){\n    struct X;\n    impl X { const MAX:u32=11; }\n    {\n        struct X;\n        impl X { const MAX:u32=22; }\n        let _=X::MAX;\n    }\n}\n";
    let lib_path = ws.join("src/lib.rs");
    fs::write(&lib_path, both).unwrap();

    let world_path = tmp.path.join("world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: tmp.path.join("shards"),
        include_std: false,
        threads: 2,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world_path).unwrap();

    let lines: Vec<&str> = both.lines().collect();
    let inner_only = both.replace(lines[2], "");
    let outer_only = both.replace(lines[5], "");
    let u8_both = both
        .replace("struct X", "struct u8")
        .replace("impl X", "impl u8")
        .replace("X::", "u8::");

    for (label, text, expect_line) in [
        ("both", both, Some(6u32)),
        ("inner", inner_only.as_str(), Some(6u32)),
        ("outer", outer_only.as_str(), None),
        ("u8", u8_both.as_str(), Some(6u32)),
    ] {
        let mut ov = DirtyOverlay::new();
        ov.insert(
            engine
                .parse_overlay_file(&lib_path, Arc::from(text))
                .unwrap(),
        );
        let off = (text.rfind("MAX").unwrap() + 1) as u32;
        let defs = engine
            .goto_def_with_overlay(&lib_path, off, Some(text), Some(&ov))
            .unwrap();
        let got_lines: Vec<u32> = defs.iter().map(|d| d.location.line).collect();
        match expect_line {
            Some(line) => assert_eq!(got_lines, vec![line], "{label}: F12 mismatch: {defs:?}"),
            None => assert!(got_lines.is_empty(), "{label}: F12 must be empty: {defs:?}"),
        }

        let hover = engine
            .hover_with_overlay(&lib_path, off, Some(text), Some(&ov))
            .unwrap();
        match expect_line {
            Some(_) => assert!(
                hover
                    .as_ref()
                    .is_some_and(|h| h.def.signature.contains("22")),
                "{label}: Hover must reflect inner impl (=22): {hover:?}"
            ),
            None => assert!(
                hover.is_none(),
                "{label}: Hover must be None when inner impl absent: {hover:?}"
            ),
        }

        // Verify completion agrees with F12/Hover (`X::MA` / `u8::MA`).
        let use_idx = text.rfind("::MAX").unwrap();
        let cut = format!("{}::MA{}", &text[..use_idx], &text[use_idx + 5..]);
        let comp_off = (use_idx + 4) as u32;
        let mut comp_ov = DirtyOverlay::new();
        comp_ov.insert(
            engine
                .parse_overlay_file(&lib_path, Arc::from(cut.as_str()))
                .unwrap(),
        );
        let comp = engine
            .complete_with_overlay_cancel(&lib_path, comp_off, Some(&cut), Some(&comp_ov), 50, None)
            .unwrap();
        let has_max = comp.items.iter().any(|i| i.label == "MAX");
        assert_eq!(
            has_max,
            expect_line.is_some(),
            "{label}: completion MAX presence must match F12/Hover: {:?}",
            comp.items.iter().map(|i| &i.label).collect::<Vec<_>>()
        );
    }

    // Multiple impls for the same local type + inner-block impl of non-shadowed outer local type.
    let multi = "fn g() {\n    struct Y;\n    impl Y { const A: u32 = 1; }\n    impl Y { const B: u32 = 2; }\n    {\n        impl Y { const C: u32 = 3; }\n        let _ = Y::A + Y::B + Y::C;\n    }\n}\n";
    let mut ov = DirtyOverlay::new();
    ov.insert(
        engine
            .parse_overlay_file(&lib_path, Arc::from(multi))
            .unwrap(),
    );
    for (sym, line) in [("Y::A", 3u32), ("Y::B", 4u32), ("Y::C", 6u32)] {
        let off = (multi.find(sym).unwrap() + 3) as u32;
        let defs = engine
            .goto_def_with_overlay(&lib_path, off, Some(multi), Some(&ov))
            .unwrap();
        assert_eq!(
            defs.iter().map(|d| d.location.line).collect::<Vec<_>>(),
            vec![line],
            "multi-impl {sym}: {defs:?}"
        );
    }

    // Local type alias shadowing outer struct X must resolve only to inner target's impl.
    let alias_shadow = "fn h() {\n    struct X;\n    impl X { const MAX: u32 = 11; }\n    {\n        struct Z;\n        impl Z { const MAX: u32 = 22; }\n        type X = Z;\n        let _ = X::MAX;\n    }\n}\n";
    let mut ov_alias = DirtyOverlay::new();
    ov_alias.insert(
        engine
            .parse_overlay_file(&lib_path, Arc::from(alias_shadow))
            .unwrap(),
    );
    let off = (alias_shadow.rfind("MAX").unwrap() + 1) as u32;
    let defs = engine
        .goto_def_with_overlay(&lib_path, off, Some(alias_shadow), Some(&ov_alias))
        .unwrap();
    assert_eq!(
        defs.iter().map(|d| d.location.line).collect::<Vec<_>>(),
        vec![6u32],
        "alias shadow must only match inner Z impl: {defs:?}"
    );
}

#[test]
fn p0_5_unsaved_delete_include_edge_hides_impl_and_preserves_alternate_path() {
    // Case A: disk `lib.rs` includes `z.rs` (plus unreachable `orphan.rs` includes `z.rs`).
    // Unsaved removal of `include!("z.rs");` must hide `transitive`, and undo must restore it.
    let tmp = TempDir::new("p0_5_unlink");
    let ws = tmp.path.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"probe\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    let inc = "include!(\"z.rs\");\n";
    let body = "struct Unit; fn f(){Unit.transitive();}\n";
    let linked = format!("{inc}{body}");
    let lib_path = ws.join("src/lib.rs");
    fs::write(&lib_path, &linked).unwrap();
    fs::write(ws.join("src/orphan.rs"), inc).unwrap();
    fs::write(
        ws.join("src/z.rs"),
        "impl crate::Unit { fn transitive(&self){} }\n",
    )
    .unwrap();

    let world_path = tmp.path.join("world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: tmp.path.join("shards"),
        include_std: false,
        threads: 1,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world_path).unwrap();

    // 1. Disk linked -> F12 & Hover hit z.rs
    let off_linked = (linked.find("transitive").unwrap() + 1) as u32;
    let d_disk = engine
        .goto_def_with_overlay(&lib_path, off_linked, Some(&linked), None)
        .unwrap();
    assert!(
        d_disk.len() == 1 && Path::new(&d_disk[0].location.file).ends_with("src/z.rs"),
        "disk linked F12: {d_disk:?}"
    );
    assert!(
        engine
            .hover_with_overlay(&lib_path, off_linked, Some(&linked), None)
            .unwrap()
            .is_some()
    );

    // 2. Unsaved buffer removes `include!("z.rs");` -> F12 empty & Hover None
    let off_unlinked = (body.find("transitive").unwrap() + 1) as u32;
    let mut ov_del = DirtyOverlay::new();
    ov_del.insert(
        engine
            .parse_overlay_file(&lib_path, Arc::from(body))
            .unwrap(),
    );
    let d_del = engine
        .goto_def_with_overlay(&lib_path, off_unlinked, Some(body), Some(&ov_del))
        .unwrap();
    assert!(
        d_del.is_empty(),
        "unsaved deletion of include! must hide z.rs impl: {d_del:?}"
    );
    let h_del = engine
        .hover_with_overlay(&lib_path, off_unlinked, Some(body), Some(&ov_del))
        .unwrap();
    assert!(
        h_del.is_none(),
        "unsaved deletion of include! must clear Hover: {h_del:?}"
    );

    // 3. Undo restores `include!("z.rs");` -> F12 & Hover hit z.rs again
    let mut ov_undo = DirtyOverlay::new();
    ov_undo.insert(
        engine
            .parse_overlay_file(&lib_path, Arc::from(linked.as_str()))
            .unwrap(),
    );
    let d_undo = engine
        .goto_def_with_overlay(&lib_path, off_linked, Some(&linked), Some(&ov_undo))
        .unwrap();
    assert!(
        d_undo.len() == 1 && Path::new(&d_undo[0].location.file).ends_with("src/z.rs"),
        "undo must restore z.rs F12: {d_undo:?}"
    );
    assert!(
        engine
            .hover_with_overlay(&lib_path, off_linked, Some(&linked), Some(&ov_undo))
            .unwrap()
            .is_some()
    );

    // Case B: alternate reachable `mod keep_mod` also includes `z.rs` -> deleting `include!("z.rs");`
    // in `lib.rs` must NOT hide `transitive` while `keep_mod` still includes it!
    let tmp_b = TempDir::new("p0_5_alt_path");
    let ws_b = tmp_b.path.join("ws");
    fs::create_dir_all(ws_b.join("src")).unwrap();
    fs::write(
        ws_b.join("Cargo.toml"),
        "[package]\nname = \"probe_alt\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    let linked_b = format!("mod keep_mod;\n{inc}{body}");
    let unlinked_b = format!("mod keep_mod;\n{body}");
    let lib_b = ws_b.join("src/lib.rs");
    fs::write(&lib_b, &linked_b).unwrap();
    fs::write(ws_b.join("src/keep_mod.rs"), inc).unwrap();
    fs::write(
        ws_b.join("src/z.rs"),
        "impl crate::Unit { fn transitive(&self){} }\n",
    )
    .unwrap();

    let world_b = tmp_b.path.join("world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: ws_b.join("Cargo.toml"),
        world_path: world_b.clone(),
        shards_dir: tmp_b.path.join("shards"),
        include_std: false,
        threads: 1,
        ..Default::default()
    })
    .unwrap();
    let eng_b = NavEngine::open(&world_b).unwrap();
    let mut ov_b = DirtyOverlay::new();
    ov_b.insert(
        eng_b
            .parse_overlay_file(&lib_b, Arc::from(unlinked_b.as_str()))
            .unwrap(),
    );
    let off_b = (unlinked_b.find("transitive").unwrap() + 1) as u32;
    let d_b = eng_b
        .goto_def_with_overlay(&lib_b, off_b, Some(&unlinked_b), Some(&ov_b))
        .unwrap();
    assert!(
        d_b.len() == 1 && Path::new(&d_b[0].location.file).ends_with("src/z.rs"),
        "alternate reachable include! in keep_mod.rs must preserve z.rs impl: {d_b:?}"
    );
}

#[test]
fn w2_ufcs_trait_method_pin_self_receiver_and_shorthand_pin_project_field() {
    let dir = TempDir::new("w2_engine_def_precision");
    let ws = &dir.path;
    for sub in ["ena_dep/src", "app/src"] {
        fs::create_dir_all(ws.join(sub)).unwrap();
    }
    fs::write(
        ws.join("Cargo.toml"),
        "[workspace]\nmembers = [\"ena_dep\", \"app\"]\nresolver = \"2\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("ena_dep/Cargo.toml"),
        "[package]\nname = \"ena_dep\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("ena_dep/src/lib.rs"),
        r#"
pub trait UndoLogs<T> {
    fn num_open_snapshots(&self) -> usize;
    fn in_snapshot(&self) -> bool {
        self.num_open_snapshots() > 0
    }
}
"#,
    )
    .unwrap();

    fs::write(
        ws.join("app/Cargo.toml"),
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\
         [dependencies]\nena_dep = { path = \"../ena_dep\" }\n",
    )
    .unwrap();
    let app_src = r#"
use ena_dep::UndoLogs;

pub struct UndoLog;
pub struct InferCtxtUndoLogs {
    count: usize,
}
impl<T> UndoLogs<T> for InferCtxtUndoLogs {
    fn num_open_snapshots(&self) -> usize {
        self.count
    }
}
pub struct Inner {
    pub undo_log: InferCtxtUndoLogs,
}
pub struct InferCtxt {
    pub inner: Inner,
}
impl InferCtxt {
    pub fn open_count(&self) -> usize {
        UndoLogs::<UndoLog>::num_open_snapshots(&self.inner.undo_log)
    }
    pub fn is_open(&self) -> bool {
        UndoLogs::<UndoLog>::in_snapshot(&self.inner.undo_log)
    }
}
pub fn generic_open_count<U: UndoLogs<UndoLog>>(u: &U) -> usize {
    UndoLogs::<UndoLog>::num_open_snapshots(u)
}

pub trait MyDerefMut {
    type Target;
}
pub struct Pin<P>(pub P);
impl<P> Pin<P> {
    pub fn as_mut(&mut self) -> Pin<&mut P> {
        Pin(&mut self.0)
    }
}
pub trait Write {
    fn poll_shutdown(self: Pin<&mut Self>) -> usize;
}
pub struct ConcreteWriter;
impl Write for ConcreteWriter {
    fn poll_shutdown(self: Pin<&mut Self>) -> usize {
        1
    }
}
fn pin_as_deref_mut<P: MyDerefMut>(_pin: Pin<&mut Pin<P>>) -> Pin<&mut P::Target> {
    loop {}
}
impl<P> Write for Pin<P>
where
    P: MyDerefMut,
    P::Target: Write,
{
    fn poll_shutdown(self: Pin<&mut Self>) -> usize {
        pin_as_deref_mut(self).poll_shutdown()
    }
}
pub fn call_concrete_pin(p: Pin<&mut ConcreteWriter>) -> usize {
    p.poll_shutdown()
}
pub fn call_double_pin<P: MyDerefMut>(p: Pin<&mut Pin<P>>) -> usize
where
    P::Target: Write,
{
    p.poll_shutdown()
}

macro_rules! pin_project {
    ($($tt:tt)*) => { $($tt)* };
}
pin_project! {
    pub struct StreamBodyWithTrailers<S> {
        stream: S,
    }
}
impl<S> StreamBodyWithTrailers<S> {
    pub fn new(stream: S) -> Self {
        Self {
            stream,
        }
    }
}
"#;
    let app_lib = ws.join("app/src/lib.rs");
    fs::write(&app_lib, app_src).unwrap();

    let world_path = ws.join("world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: ws.join("shards"),
        include_std: false,
        threads: 2,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world_path).unwrap();

    // 1a. UFCS trait method call on concrete field (`UndoLogs::<UndoLog>::num_open_snapshots(&self.inner.undo_log)`)
    //     resolves directly to `impl<T> UndoLogs<T> for InferCtxtUndoLogs::num_open_snapshots` in app/src/lib.rs!
    let ufcs_call_off = app_src
        .find("UndoLogs::<UndoLog>::num_open_snapshots(&self")
        .unwrap() as u32
        + 23;
    let ufcs_hits = engine
        .goto_def_at_offset(&app_lib, ufcs_call_off, None)
        .unwrap();
    assert_eq!(ufcs_hits.len(), 1, "UFCS concrete impl hit: {ufcs_hits:?}");
    assert!(
        Path::new(&ufcs_hits[0].location.file).ends_with("app/src/lib.rs")
            && ufcs_hits[0].location.line == 9,
        "UFCS concrete call must jump to impl at app/src/lib.rs:9, got {ufcs_hits:?}"
    );

    // 1b. UFCS defaulted trait method (`in_snapshot`) stays on trait declaration in ena_dep!
    let ufcs_def_off = app_src.find("UndoLogs::<UndoLog>::in_snapshot").unwrap() as u32 + 23;
    let ufcs_def_hits = engine
        .goto_def_at_offset(&app_lib, ufcs_def_off, None)
        .unwrap();
    assert_eq!(
        ufcs_def_hits.len(),
        1,
        "UFCS defaulted method hit: {ufcs_def_hits:?}"
    );
    assert!(
        Path::new(&ufcs_def_hits[0].location.file).ends_with("ena_dep/src/lib.rs"),
        "UFCS defaulted method must stay on ena_dep trait decl: {ufcs_def_hits:?}"
    );

    // 1c. UFCS trait method call on generic receiver `u: &U` stays on trait declaration in ena_dep!
    let ufcs_gen_off = app_src
        .find("UndoLogs::<UndoLog>::num_open_snapshots(u)")
        .unwrap() as u32
        + 23;
    let ufcs_gen_hits = engine
        .goto_def_at_offset(&app_lib, ufcs_gen_off, None)
        .unwrap();
    assert_eq!(
        ufcs_gen_hits.len(),
        1,
        "UFCS generic receiver hit: {ufcs_gen_hits:?}"
    );
    assert!(
        Path::new(&ufcs_gen_hits[0].location.file).ends_with("ena_dep/src/lib.rs"),
        "UFCS generic call must stay on ena_dep trait decl: {ufcs_gen_hits:?}"
    );

    // 2a. `pin_as_deref_mut(self).poll_shutdown()` inside `impl<P> Write for Pin<P>` has receiver
    //     `Pin<&mut P::Target>` (single Pin, abstract `P::Target`), so it must jump to `trait Write::poll_shutdown`,
    //     NEVER recursively to `impl<P> Write for Pin<P>::poll_shutdown`!
    let trait_poll_line = app_src
        .lines()
        .position(|l| l.contains("fn poll_shutdown(self: Pin<&mut Self>) -> usize;"))
        .unwrap() as u32
        + 1;
    let concrete_poll_line = app_src
        .lines()
        .position(|l| l.contains("impl Write for ConcreteWriter"))
        .unwrap() as u32
        + 2;
    let pin_impl_poll_line = app_src
        .lines()
        .position(|l| l.contains("pin_as_deref_mut(self).poll_shutdown()"))
        .unwrap() as u32;

    let pin_deref_off = app_src
        .find("pin_as_deref_mut(self).poll_shutdown()")
        .unwrap() as u32
        + 25;
    let pin_deref_hits = engine
        .goto_def_at_offset(&app_lib, pin_deref_off, None)
        .unwrap();
    assert_eq!(
        pin_deref_hits
            .iter()
            .map(|d| d.location.line)
            .collect::<Vec<_>>(),
        vec![trait_poll_line],
        "Pin<&mut P::Target>.poll_shutdown() must resolve to trait Write decl (line {trait_poll_line}), not self-impl (line {pin_impl_poll_line}): {pin_deref_hits:?}"
    );

    // 2b. `p.poll_shutdown()` on `Pin<&mut ConcreteWriter>` resolves to `impl Write for ConcreteWriter::poll_shutdown`!
    let conc_pin_off = app_src
        .find("call_concrete_pin")
        .and_then(|s| app_src[s..].find("p.poll_shutdown()").map(|d| s + d + 4))
        .unwrap() as u32;
    let conc_pin_hits = engine
        .goto_def_at_offset(&app_lib, conc_pin_off, None)
        .unwrap();
    assert_eq!(
        conc_pin_hits
            .iter()
            .map(|d| d.location.line)
            .collect::<Vec<_>>(),
        vec![concrete_poll_line],
        "Pin<&mut ConcreteWriter>.poll_shutdown() must resolve to ConcreteWriter impl (line {concrete_poll_line}): {conc_pin_hits:?}"
    );

    // 2c. `p.poll_shutdown()` on `Pin<&mut Pin<P>>` (double Pin) resolves to `impl<P> Write for Pin<P>::poll_shutdown`!
    let dbl_pin_off = app_src
        .find("call_double_pin")
        .and_then(|s| app_src[s..].find("p.poll_shutdown()").map(|d| s + d + 4))
        .unwrap() as u32;
    let dbl_pin_hits = engine
        .goto_def_at_offset(&app_lib, dbl_pin_off, None)
        .unwrap();
    assert_eq!(
        dbl_pin_hits
            .iter()
            .map(|d| d.location.line)
            .collect::<Vec<_>>(),
        vec![pin_impl_poll_line],
        "Pin<&mut Pin<P>>.poll_shutdown() must resolve to impl Write for Pin<P> (line {pin_impl_poll_line}): {dbl_pin_hits:?}"
    );

    // 3. Shorthand `Self { stream, }` for macro-wrapped `pin_project!` struct returns BOTH local param and struct field!
    let stream_field_line = app_src
        .lines()
        .position(|l| l.trim() == "stream: S,")
        .unwrap() as u32
        + 1;
    let stream_param_line = app_src
        .lines()
        .position(|l| l.contains("pub fn new(stream: S) -> Self"))
        .unwrap() as u32
        + 1;
    let shorthand_off = app_src.find("stream,\n").unwrap() as u32 + 2;
    let sh_hits = engine
        .goto_def_at_offset(&app_lib, shorthand_off, None)
        .unwrap();
    let sh_lines: Vec<u32> = sh_hits.iter().map(|d| d.location.line).collect();
    assert!(
        sh_lines.contains(&stream_param_line) && sh_lines.contains(&stream_field_line),
        "shorthand Self {{ stream, }} must return both local param ({stream_param_line}) and struct field ({stream_field_line}): {sh_hits:?}"
    );
}

#[test]
fn local_adt_field_refs_shorthand_let_chain_and_match_shadowing() {
    let td = TempDir::new("local_field_refs_let_chain");
    let dir = &td.path;
    fs::create_dir_all(dir.join("src")).unwrap();
    fs::write(
        dir.join("Cargo.toml"),
        "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    let src = r#"
pub struct Other {
    pub fn_start: u32,
}

pub fn run(cond: bool, fn_start: u32, other: Option<Other>) -> u32 {
    struct LocalSnap {
        fn_start: u32,
    }
    let mut snap_opt: Option<LocalSnap> = None;
    if cond {
        snap_opt = Some(LocalSnap {
            fn_start,
        });
    }
    let mut sum = 0u32;
    if cond && let Some(snap) = snap_opt.as_ref() {
        sum += snap.fn_start;
    }
    match snap_opt {
        Some(snap) => {
            sum += snap.fn_start;
        }
        None => {}
    }
    // Shadowing & else-branch negative checks: MUST NOT match LocalSnap::fn_start.
    if let Some(snap) = other {
        sum += snap.fn_start;
    } else if let Some(other_s) = Some(Other { fn_start: 1 }) {
        sum += other_s.fn_start;
    }
    enum LocalBranch {
        IfBranch { root_if: u32 },
    }
    let br = LocalBranch::IfBranch { root_if: sum };
    match br {
        LocalBranch::IfBranch { root_if } => root_if,
    }
}
"#;
    let lib_rs = dir.join("src/lib.rs");
    fs::write(&lib_rs, src).unwrap();

    let world_path = dir.join("world.ridx");
    index_workspace(&IndexOptions {
        manifest_path: dir.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: dir.join("shards"),
        include_std: false,
        threads: 2,
        ..Default::default()
    })
    .unwrap();
    let engine = NavEngine::open(&world_path).unwrap();

    let decl_off = src.find("fn_start: u32,\n    }").unwrap() as u32 + 2;
    let rep = engine
        .find_refs_at_offset(&lib_rs, decl_off, None, 0)
        .unwrap();
    let hit_lines: Vec<u32> = rep.hits.iter().map(|h| h.line).collect();
    let shorthand_line = src.lines().position(|l| l.trim() == "fn_start,").unwrap() as u32 + 1;
    let let_chain_line = src
        .lines()
        .position(|l| l.contains("sum += snap.fn_start;"))
        .unwrap() as u32
        + 1;
    let match_line = src
        .lines()
        .enumerate()
        .skip(let_chain_line as usize)
        .find(|(_, l)| l.contains("sum += snap.fn_start;"))
        .unwrap()
        .0 as u32
        + 1;
    assert_eq!(
        hit_lines,
        vec![shorthand_line, let_chain_line, match_line],
        "expected exact refs on shorthand ({shorthand_line}), let-chain ({let_chain_line}), and match ({match_line}), got {rep:?}"
    );

    // Block-local enum struct-variant shorthand pattern (`LocalBranch::IfBranch { root_if }`)
    // resolves to both the local binding and the variant field declaration.
    let var_field_line = src
        .lines()
        .position(|l| l.contains("IfBranch { root_if: u32 }"))
        .unwrap() as u32
        + 1;
    let pat_shorthand_off = src.find("LocalBranch::IfBranch { root_if }").unwrap() as u32 + 26;
    let pat_defs = engine
        .goto_def_at_offset(&lib_rs, pat_shorthand_off, None)
        .unwrap();
    let pat_lines: Vec<u32> = pat_defs.iter().map(|d| d.location.line).collect();
    assert!(
        pat_lines.contains(&var_field_line),
        "local enum struct-variant shorthand pattern must include field decl line {var_field_line}: {pat_defs:?}"
    );
}

#[test]
fn review_local_adt_shadowing_let_else_for_closure_and_incremental_mod_vis() {
    let td = TempDir::new("review_local_adt_shadowing");
    let dir = &td.path;
    fs::create_dir_all(dir.join("lib_a/src")).unwrap();
    fs::create_dir_all(dir.join("app/src")).unwrap();
    fs::write(
        dir.join("Cargo.toml"),
        "[workspace]\nmembers = [\"lib_a\", \"app\"]\nresolver = \"2\"\n",
    )
    .unwrap();
    fs::write(
        dir.join("lib_a/Cargo.toml"),
        "[package]\nname = \"lib_a\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    fs::write(
        dir.join("app/Cargo.toml"),
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2024\"\n[dependencies]\nlib_a = { path = \"../lib_a\" }\n",
    )
    .unwrap();
    fs::write(
        dir.join("lib_a/src/child.rs"),
        "pub struct Secret { pub v: u32 }\n",
    )
    .unwrap();
    fs::write(
        dir.join("lib_a/src/lib.rs"),
        "#[cfg(all())]\npub mod child;\npub fn ping() -> u32 { child::Secret { v: 1 }.v }\n",
    )
    .unwrap();

    let app_src = r#"
pub struct Other {
    pub fn_start: u32,
}

pub fn check_vis() -> u32 {
    let s = lib_a::child::Secret { v: 7 };
    s.v
}

pub fn edge_cases(
    cond: bool,
    other: Other,
    others: &[Other],
    other_pairs: &[(Other, u32)],
) -> Option<u32> {
    struct LocalSnap {
        fn_start: u32,
    }
    let mut sum = 0u32;

    // 1. Self-shadowing `let snap = snap.fn_start;` MUST find `snap.fn_start` on RHS.
    {
        let snap = LocalSnap { fn_start: 10 };
        let snap = snap.fn_start; // HIT_SELF_SHADOW
        sum += snap;
    }

    // 2. `let ... else` MUST NOT treat `snap` as in scope inside `else`, MUST match after.
    let snap_opt: Option<LocalSnap> = Some(LocalSnap { fn_start: 20 });
    {
        let snap = Other { fn_start: 99 };
        let Some(snap) = snap_opt.as_ref() else {
            return Some(snap.fn_start); // NEG_LET_ELSE
        };
        sum += snap.fn_start; // HIT_AFTER_LET_ELSE
    }

    // 3. `for snap in others` and destructured closure params MUST shadow outer `LocalSnap`.
    {
        let snap = LocalSnap { fn_start: 30 };
        for snap in others {
            sum += snap.fn_start; // NEG_FOR_SHADOW
        }
        others.iter().for_each(|&snap| {
            sum += snap.fn_start; // NEG_REF_CLOSURE_SHADOW
        });
        other_pairs.iter().for_each(|(snap, _)| {
            sum += snap.fn_start; // NEG_TUPLE_CLOSURE_SHADOW
        });
        let _ = snap;
    }

    // 4. `@` subpattern, nested `Some(Ok(snap))`, chained `if let`, `while let` + `break`,
    //    `match` guard shadowing, and `?` (`TRY_EXPR`).
    if let _outer @ Some(snap) = snap_opt.as_ref() {
        sum += snap.fn_start; // HIT_AT_PAT
    }
    let nested_res: Option<Result<LocalSnap, Other>> = Some(Ok(LocalSnap { fn_start: 40 }));
    if let Some(Ok(snap)) = nested_res.as_ref() {
        sum += snap.fn_start; // HIT_NESTED_SOME_OK
    }
    let nested_opt: Option<Option<LocalSnap>> = Some(Some(LocalSnap { fn_start: 50 }));
    if let Some(a) = nested_opt.as_ref()
        && let Some(b) = a.as_ref()
    {
        sum += b.fn_start; // HIT_CHAINED_LET
    }
    let mut wl = Some(LocalSnap { fn_start: 60 });
    while let Some(snap) = wl.take() {
        if !cond {
            break;
        }
        sum += snap.fn_start; // HIT_WHILE_LET
    }
    let outer_snap = LocalSnap { fn_start: 70 };
    match Some(other) {
        Some(outer_snap) if outer_snap.fn_start > 0 => {
            sum += outer_snap.fn_start; // NEG_MATCH_GUARD_AND_BODY
        }
        _ => {
            sum += outer_snap.fn_start; // HIT_OUTER_FALLBACK_ARM
        }
    }
    let unwrapped = snap_opt?;
    sum += unwrapped.fn_start; // HIT_TRY_EXPR
    Some(sum)
}
"#;
    let app_lib = dir.join("app/src/lib.rs");
    fs::write(&app_lib, app_src).unwrap();

    let world_path = dir.join(".rsym/world.ridx");
    let opts = IndexOptions {
        manifest_path: dir.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: dir.join(".rsym/shards"),
        include_std: false,
        threads: 2,
        ..Default::default()
    };
    index_workspace(&opts).unwrap();
    let engine = NavEngine::open(&world_path).unwrap();

    let decl_off = app_src.find("fn_start: u32,\n    }").unwrap() as u32 + 2;
    let rep = engine
        .find_refs_at_offset(&app_lib, decl_off, None, 0)
        .unwrap();
    let hit_lines: Vec<u32> = rep.hits.iter().map(|h| h.line).collect();
    let line_of = |marker: &str| -> u32 {
        app_src
            .lines()
            .position(|l| l.contains(marker))
            .unwrap_or_else(|| panic!("missing marker {marker}")) as u32
            + 1
    };
    let expected_hits = vec![
        line_of("fn_start: 10"),
        line_of("HIT_SELF_SHADOW"),
        line_of("fn_start: 20"),
        line_of("HIT_AFTER_LET_ELSE"),
        line_of("fn_start: 30"),
        line_of("HIT_AT_PAT"),
        line_of("fn_start: 40"),
        line_of("HIT_NESTED_SOME_OK"),
        line_of("fn_start: 50"),
        line_of("HIT_CHAINED_LET"),
        line_of("fn_start: 60"),
        line_of("HIT_WHILE_LET"),
        line_of("fn_start: 70"),
        line_of("HIT_OUTER_FALLBACK_ARM"),
        line_of("HIT_TRY_EXPR"),
    ];
    assert_eq!(
        hit_lines, expected_hits,
        "local ADT field refs must match exact positives and reject every shadowed negative: {rep:?}"
    );
    for neg in [
        "NEG_LET_ELSE",
        "NEG_FOR_SHADOW",
        "NEG_REF_CLOSURE_SHADOW",
        "NEG_TUPLE_CLOSURE_SHADOW",
        "NEG_MATCH_GUARD_AND_BODY",
    ] {
        let nl = line_of(neg);
        assert!(
            !hit_lines.contains(&nl),
            "false positive on shadowed line {nl} ({neg}): {hit_lines:?}"
        );
    }

    // Cross-crate visibility check before & after incremental outline `mod` visibility transition:
    // `pub mod child;` -> `pub(crate) mod child;` stays on incremental patch path AND updates
    // cross-crate `Resolver` visibility immediately on reopen.
    let child_off = app_src.find("lib_a::child::Secret").unwrap() as u32 + "lib_a::".len() as u32;
    let defs_pub = engine
        .goto_def_at_offset(&app_lib, child_off, None)
        .unwrap();
    assert!(
        defs_pub.iter().any(|d| d.name == "child"),
        "expected `lib_a::child` visible when `pub mod child;`, got {defs_pub:?}"
    );
    drop(engine);

    std::thread::sleep(std::time::Duration::from_millis(25));
    fs::write(
        dir.join("lib_a/src/lib.rs"),
        "#[cfg(all())]\npub(crate) mod child;\npub fn ping() -> u32 { child::Secret { v: 1 }.v }\n",
    )
    .unwrap();
    let inc = rsym_index::refresh_workspace_incremental(&opts).unwrap();
    assert!(
        inc.incremental,
        "outline mod visibility change must stay incremental"
    );
    let engine2 = NavEngine::open(&world_path).unwrap();
    let defs_crate = engine2
        .goto_def_at_offset(&app_lib, child_off, None)
        .unwrap();
    assert!(
        defs_crate.is_empty(),
        "cross-crate `lib_a::child` must NOT resolve after incremental `pub` -> `pub(crate)`, got {defs_crate:?}"
    );
    drop(engine2);

    // Round-trip `pub(crate) mod child;` -> private `mod child;` -> `pub mod child;`
    // stays incremental and restores cross-crate visibility.
    std::thread::sleep(std::time::Duration::from_millis(25));
    fs::write(
        dir.join("lib_a/src/lib.rs"),
        "#[cfg(all())]\nmod child;\npub fn ping() -> u32 { child::Secret { v: 1 }.v }\n",
    )
    .unwrap();
    let inc2 = rsym_index::refresh_workspace_incremental(&opts).unwrap();
    assert!(inc2.incremental);
    let engine3 = NavEngine::open(&world_path).unwrap();
    assert!(
        engine3
            .goto_def_at_offset(&app_lib, child_off, None)
            .unwrap()
            .is_empty()
    );
    drop(engine3);

    std::thread::sleep(std::time::Duration::from_millis(25));
    fs::write(
        dir.join("lib_a/src/lib.rs"),
        "#[cfg(all())]\npub mod child;\npub fn ping() -> u32 { child::Secret { v: 1 }.v }\n",
    )
    .unwrap();
    let inc3 = rsym_index::refresh_workspace_incremental(&opts).unwrap();
    assert!(inc3.incremental);
    let engine4 = NavEngine::open(&world_path).unwrap();
    assert!(
        engine4
            .goto_def_at_offset(&app_lib, child_off, None)
            .unwrap()
            .iter()
            .any(|d| d.name == "child"),
        "cross-crate `lib_a::child` must resolve again after incremental `mod` -> `pub mod`"
    );
}

#[test]
fn phase5_correctness_controlflow_try_labeled_while_let_hex_suffix_and_utf8() {
    // `ControlFlow<Other, Local>?` must resolve `?` to Continue (`Local`), NOT Break (`Other`),
    // and `'outer: while let Some(s) = ...` must resolve local struct field references.
    // Plus hex literals `0xff32` / `0xf64` must infer as integer (NOT `f32`/`f64`) while `1f32`
    // infers as `f32`, and multibyte UTF-8 at 2048B before an ADT must never panic.
    let mut pad_comment = String::from("//é");
    pad_comment.push_str(&"a".repeat(2046));
    let lib_src = format!(
        r#"{pad_comment}
pub struct Utf8Padded {{
    pub x: u32,
}}

pub enum ControlFlow<B, C> {{
    Continue(C),
    Break(B),
}}

pub struct OuterBreak {{
    pub val: u32,
}}

pub fn demo(opt: Option<u32>) -> ControlFlow<OuterBreak, ()> {{
    struct LocalCont {{
        val: u32,
    }}
    let cf: ControlFlow<OuterBreak, LocalCont> = ControlFlow::Continue(LocalCont {{ val: 7 }});
    let c = cf?;
    let _a = c.val;

    let mut cur = Some(LocalCont {{ val: 1 }});
    'outer: while let Some(item) = cur.take() {{
        let _b = item.val;
        if opt.is_some() {{
            break 'outer;
        }}
    }}

    let hex_a = 0xff32;
    let hex_b = 0xff32u32;
    let flt_c = 1f32;
    let _ = (hex_a, hex_b, flt_c, Utf8Padded {{ x: 0 }}.x);
    ControlFlow::Continue(())
}}
"#
    );
    let (_tmp, ws, world_p) = index_temp_crate("phase5_correctness", &[("src/lib.rs", &lib_src)]);
    let engine = NavEngine::open(&world_p).unwrap();
    let lib_p = ws.join("src/lib.rs");

    // 1. Find-refs on `LocalCont::val` must include BOTH `c.val` (from `ControlFlow?`) AND
    //    `item.val` (from `'outer: while let Some(item)`), while `OuterBreak::val` must NOT
    //    claim `c.val`.
    let outer_val_decl = lib_src.find("val: u32,").unwrap() as u32;
    let local_val_decl = (outer_val_decl as usize
        + 1
        + lib_src[outer_val_decl as usize + 1..]
            .find("val: u32")
            .unwrap()) as u32;
    let c_val_off = (lib_src.find("c.val").unwrap() + 2) as u32;
    let item_val_off = (lib_src.find("item.val").unwrap() + 5) as u32;
    let refs = engine
        .find_refs_at_offset(&lib_p, local_val_decl, None, 0)
        .unwrap();
    let hit_starts: Vec<u32> = refs.hits.iter().map(|h| h.byte_start).collect();
    assert!(
        hit_starts.contains(&c_val_off),
        "ControlFlow<OuterBreak, LocalCont>? must include `c.val` in LocalCont::val refs: {hit_starts:?}"
    );
    assert!(
        hit_starts.contains(&item_val_off),
        "labeled `'outer: while let` must include `item.val` in LocalCont::val refs: {hit_starts:?}"
    );
    let outer_refs = engine
        .find_refs_at_offset(&lib_p, outer_val_decl, None, 0)
        .unwrap();
    assert!(
        !outer_refs.hits.iter().any(|h| h.byte_start == c_val_off),
        "ControlFlow<OuterBreak, LocalCont>? must NOT attribute `c.val` to OuterBreak::val"
    );

    // 2. Hex literal `0xff32` must NOT hover as `f32`; `0xff32u32` -> `u32`; `1f32` -> `f32`.
    let hex_a_off = lib_src.find("hex_a = 0xff32").unwrap() as u32;
    let hex_b_off = lib_src.find("hex_b = 0xff32u32").unwrap() as u32;
    let flt_c_off = lib_src.find("flt_c = 1f32").unwrap() as u32;
    let h_a = engine
        .hover_at_offset(&lib_p, hex_a_off, None)
        .unwrap()
        .unwrap();
    assert!(
        !h_a.def.signature.contains("f32"),
        "0xff32 must not infer as f32: {}",
        h_a.def.signature
    );
    let h_b = engine
        .hover_at_offset(&lib_p, hex_b_off, None)
        .unwrap()
        .unwrap();
    assert!(
        h_b.def.signature.contains("u32"),
        "0xff32u32 must infer as u32: {}",
        h_b.def.signature
    );
    let h_c = engine
        .hover_at_offset(&lib_p, flt_c_off, None)
        .unwrap()
        .unwrap();
    assert!(
        h_c.def.signature.contains("f32"),
        "1f32 must infer as f32: {}",
        h_c.def.signature
    );

    // 3. UTF-8 2048B boundary before `Utf8Padded`: hover/completion on `Utf8Padded` must never panic.
    let utf8_off = lib_src.find("Utf8Padded { x: 0 }").unwrap() as u32;
    let _ = engine.hover_at_offset(&lib_p, utf8_off, None).unwrap();
}

#[test]
fn phase5_post_review_hardening_record_utf8_snippets_assoc_numeric_try_and_actions() {
    let mut big_unify_pad = String::new();
    for i in 0..700 {
        big_unify_pad.push_str(&format!("pub fn _pad_{i}() -> u32 {{ {i} }}\n"));
    }
    let lib_src = format!(
        r##"
pub struct S {{
    pub text: &'static str,
    pub n: u8,
}}

pub struct C<const N: char>;
pub fn alpha_func(x: C<'"'>, y: i32) -> u8 {{ let _ = (x, y); 0 }}

pub trait Tr {{ fn ping(&self) -> u8; }}
pub struct RetBox;
impl RetBox {{
    pub fn get(&self) -> fn (u8) {{ |_| {{}} }}
    pub fn value(&self) /* units */ -> u8 {{ 1 }}
}}

pub trait Wrong {{ fn wrong(&self); }}
pub trait Right {{ fn right(&self); fn make() -> u32 {{ 1 }} }}
pub trait SourceGat {{ type Out<T: Wrong>: Right; }}
pub trait SourceParen {{ type Out: (Right); }}

pub enum ControlFlow<B, C = ()> {{
    Continue(C),
    Break(B),
}}
pub enum Poll<T> {{
    Ready(T),
    Pending,
}}

pub fn test_fill_raw_str() {{
    let _ = S {{ text: r#""}}"#, n: 1 }};
}}

pub fn test_generic_dot<T: Tr>(x: T) {{
    let _ = stringify!(x.pi);
}}

pub fn test_ret_snippets(s: RetBox) -> fn(u8) {{
    s.ge
}}

pub fn test_comment_ret_snippet(s: RetBox) -> u8 {{
    s.val
}}

pub fn test_char_quote_call() {{
    alpha_fu
}}

pub fn test_gat_dot<S: SourceGat, U: Wrong>(x: S::Out<U>) {{
    x.
}}

pub fn test_paren_assoc<S: SourceParen>() {{
    S::Out::ma
}}

pub fn test_numeric_and_try(cf: ControlFlow<u8>, p: Poll<Result<bool, ()>>) -> ControlFlow<u8> {{
    let cf_out = cf?;
    let poll_out = p?;
    let v = vec![0xff32];
    let _ = (cf_out, poll_out, v);
    ControlFlow::Continue(())
}}

pub fn test_type_pos_casts() {{
    let y1:  = 0xff as f32;
    let y2:  = 1 + 0xff32;
    let y3:  = 1e3;
    let _ = (y1, y2, y3);
}}

pub fn fun_utf8(δcount: u8, count: u8) {{ let _ = (δcount, count); }}
pub fn fun_tuple(pair: (u8, u8), count: u8) {{ let _ = (pair, count); }}

pub mod ext_traits {{
    pub trait Interner {{
        type LocalDefId;
    }}
    pub trait DefId<I: Interner, Local = <I as Interner>::LocalDefId> {{
        fn as_local(self) -> Option<Local>;
    }}
    pub trait UnifyValue {{
        type Error;
        fn unify_values(v1: &Self, v2: &Self) -> Result<Self, Self::Error>;
    }}
    pub struct NoError;
}}

pub struct MyInterner;
impl ext_traits::Interner for MyInterner {{
    type LocalDefId = u32;
}}
pub struct MyDefId;
impl ext_traits::DefId<MyInterner> for MyDefId {{
}}

pub struct ValA;
impl ext_traits::UnifyValue for ValA {{
}}
{big_unify_pad}
pub struct ValB;
impl ext_traits::UnifyValue for ValB {{
    type Error = ext_traits::NoError;
    fn unify_values(_v1: &Self, _v2: &Self) -> Result<Self, Self::Error> {{ Ok(ValB) }}
}}
"##
    );

    let (_tmp, ws, world_p) = index_temp_crate("phase5_post_review", &[("src/lib.rs", &lib_src)]);
    let engine = NavEngine::open(&world_p).unwrap();
    let lib_p = ws.join("src/lib.rs");

    // 1. Fill missing fields must NOT offer an edit on `S { text: r#""}"#, n: 1 }`.
    let raw_s_off = lib_src.find(r##"S { text: r#""}"#, n: 1 }"##).unwrap() as u32;
    let raw_actions = engine.structural_code_actions_at_offset(&lib_p, raw_s_off, None, None);
    assert!(
        !raw_actions
            .iter()
            .any(|a| a.title.contains("Fill missing fields")),
        "raw string containing `}}` must not trigger Fill missing fields: {raw_actions:?}"
    );

    // 2. Three UTF-8 completion boundary inputs must never panic.
    let utf8_a = format!("//{}中\nfn f() {{ let num = 2; nu }}", "a".repeat(4093));
    let off_a = (utf8_a.rfind("nu").unwrap() + 2) as u32;
    let _ = engine
        .complete_with_overlay_cancel(&lib_p, off_a, Some(&utf8_a), None, 50, None)
        .unwrap();

    let utf8_b = format!("fn f(){{ let é{} = Foo::; }}", "a".repeat(254));
    let off_b = (utf8_b.rfind("::").unwrap() + 2) as u32;
    let _ = engine
        .complete_with_overlay_cancel(&lib_p, off_b, Some(&utf8_b), None, 50, None)
        .unwrap();

    let utf8_c = format!("fn f(){{ \"é{}\".le }}", "a".repeat(254));
    let off_c = (utf8_c.rfind(".le").unwrap() + 3) as u32;
    let _ = engine
        .complete_with_overlay_cancel(&lib_p, off_c, Some(&utf8_c), None, 50, None)
        .unwrap();

    // 3. Generic-bound dot fallback must preserve BOTH `detail` AND strip `self` from snippet.
    let pi_off = (lib_src.find("x.pi").unwrap() + 4) as u32;
    let dot_res = engine
        .complete_with_overlay_cancel(&lib_p, pi_off, None, None, 50, None)
        .unwrap();
    let ping = dot_res
        .items
        .iter()
        .find(|c| c.label == "ping")
        .expect("expected ping method");
    assert!(
        ping.detail.as_deref().is_some_and(|d| d.contains("-> u8")),
        "ping must preserve detail: {ping:?}"
    );
    assert_eq!(
        ping.insert_snippet.as_deref(),
        Some("ping()$0"),
        "dot trait method must strip self from snippet: {ping:?}"
    );

    // 4. `fn(&self) -> fn (u8)` and `fn(&self) /* units */ -> u8` must NOT append `;`.
    let ge_off = (lib_src.find("s.ge").unwrap() + 4) as u32;
    let ge_res = engine
        .complete_with_overlay_cancel(&lib_p, ge_off, None, None, 50, None)
        .unwrap();
    let get_c = ge_res
        .items
        .iter()
        .find(|c| c.label == "get")
        .expect("expected get");
    assert_eq!(get_c.insert_snippet.as_deref(), Some("get()$0"));

    let val_off = (lib_src.find("s.val").unwrap() + 5) as u32;
    let val_res = engine
        .complete_with_overlay_cancel(&lib_p, val_off, None, None, 50, None)
        .unwrap();
    let val_c = val_res
        .items
        .iter()
        .find(|c| c.label == "value")
        .expect("expected value");
    assert_eq!(val_c.insert_snippet.as_deref(), Some("value()$0"));

    // 5. Char literal `'"'` inside generic arg must not break call snippet.
    let af_off = (lib_src.rfind("alpha_fu").unwrap() + 8) as u32;
    let af_res = engine
        .complete_with_overlay_cancel(&lib_p, af_off, None, None, 50, None)
        .unwrap();
    let af_c = af_res
        .items
        .iter()
        .find(|c| c.label == "alpha_func")
        .expect("expected alpha_func");
    assert!(
        af_c.insert_snippet
            .as_deref()
            .is_some_and(|s| s.contains("${1:x}") && s.contains("${2:y}")),
        "alpha_func must emit 2-arg snippet: {af_c:?}"
    );

    // 6. Associated-type bounds: GAT `<T: Wrong>: Right` and parenthesized `(Right)`.
    let gat_off = (lib_src.find("    x.\n").unwrap() + 6) as u32;
    let gat_res = engine
        .complete_with_overlay_cancel(&lib_p, gat_off, None, None, 50, None)
        .unwrap();
    assert!(
        gat_res.items.iter().any(|c| c.label == "right"),
        "GAT assoc bound must include right: {:?}",
        gat_res.items
    );
    assert!(
        !gat_res.items.iter().any(|c| c.label == "wrong"),
        "GAT generic param bound must not leak wrong: {:?}",
        gat_res.items
    );

    let paren_off = (lib_src.find("S::Out::ma").unwrap() + 10) as u32;
    let paren_res = engine
        .complete_with_overlay_cancel(&lib_p, paren_off, None, None, 50, None)
        .unwrap();
    assert!(
        paren_res.items.iter().any(|c| c.label == "make"),
        "parenthesized assoc bound `(Right)` must include make: {:?}",
        paren_res.items
    );

    // 7. `ControlFlow<u8>?` -> `()`, `Poll<Result<bool, ()>>?` -> `Poll<bool>`, `vec![0xff32]` -> `Vec<i32>`.
    let cf_off = lib_src.find("cf_out = cf?").unwrap() as u32;
    let cf_hov = engine
        .hover_at_offset(&lib_p, cf_off, None)
        .unwrap()
        .unwrap();
    assert!(
        cf_hov.def.signature.contains("()") && !cf_hov.def.signature.contains("u8"),
        "1-arg ControlFlow<u8>? must hover as (): {}",
        cf_hov.def.signature
    );

    let poll_off = lib_src.find("poll_out = p?").unwrap() as u32;
    let poll_hov = engine
        .hover_at_offset(&lib_p, poll_off, None)
        .unwrap()
        .unwrap();
    assert!(
        poll_hov.def.signature.contains("Poll<bool>"),
        "Poll<Result<bool, ()>>? must hover as Poll<bool>: {}",
        poll_hov.def.signature
    );

    let vec_off = (lib_src.find("let v = vec![0xff32]").unwrap() + 4) as u32;
    let vec_hov = engine
        .hover_at_offset(&lib_p, vec_off, None)
        .unwrap()
        .unwrap();
    assert!(
        vec_hov.def.signature.contains("Vec<i32>") && !vec_hov.def.signature.contains("f32"),
        "vec![0xff32] must infer Vec<i32>, NOT Vec<f32>: {}",
        vec_hov.def.signature
    );

    // 8. Type-position inference on `0xff as f32`, `1 + 0xff32`, `1e3`.
    let y1_off = (lib_src.find("let y1:  = 0xff as f32").unwrap() + 8) as u32;
    let y1_res = engine
        .complete_with_overlay_cancel(&lib_p, y1_off, None, None, 50, None)
        .unwrap();
    assert!(
        y1_res.items.iter().any(|c| c.label == "f32"),
        "0xff as f32 must suggest f32: {:?}",
        y1_res.items.iter().take(10).collect::<Vec<_>>()
    );
    let y2_off = (lib_src.find("let y2:  = 1 + 0xff32").unwrap() + 8) as u32;
    let y2_res = engine
        .complete_with_overlay_cancel(&lib_p, y2_off, None, None, 50, None)
        .unwrap();
    assert!(
        y2_res.items.iter().any(|c| c.label == "i32")
            && !y2_res.items.iter().take(10).any(|c| c.label == "f32"),
        "1 + 0xff32 must suggest i32 (not f32): {:?}",
        y2_res.items.iter().take(10).collect::<Vec<_>>()
    );
    let y3_off = (lib_src.find("let y3:  = 1e3").unwrap() + 8) as u32;
    let y3_res = engine
        .complete_with_overlay_cancel(&lib_p, y3_off, None, None, 50, None)
        .unwrap();
    assert!(
        y3_res.items.iter().any(|c| c.label == "f64"),
        "1e3 must suggest f64: {:?}",
        y3_res.items.iter().take(10).collect::<Vec<_>>()
    );

    // 9. Parameter location helper handles UTF-8 ident boundary and tuple parameter.
    let f1_s = lib_src.find("pub fn fun_utf8").unwrap() as u32;
    let f1_e = (lib_src[f1_s as usize..].find('\n').unwrap()) as u32;
    let (ps1, pe1) =
        rsym_resolve::find_fn_param_name_byte_span(&lib_src, f1_s, f1_e, "count").unwrap();
    assert_eq!(&lib_src[ps1 as usize..pe1 as usize], "count");
    let expected_c1 = lib_src[f1_s as usize..(f1_s + f1_e) as usize]
        .find(", count:")
        .unwrap()
        + 2;
    assert_eq!(ps1, f1_s + expected_c1 as u32);

    let f2_s = lib_src.find("pub fn fun_tuple").unwrap() as u32;
    let f2_e = (lib_src[f2_s as usize..].find('\n').unwrap()) as u32;
    let (ps2, pe2) =
        rsym_resolve::find_fn_param_name_byte_span(&lib_src, f2_s, f2_e, "count").unwrap();
    assert_eq!(&lib_src[ps2 as usize..pe2 as usize], "count");

    // 10. `implement_missing_members`: defaulted generic param `Local = <I as Interner>::LocalDefId`
    //     and sibling `UnifyValue::Error = ext_traits::NoError` across a > 32 KiB file!
    let def_impl_off = lib_src.find("impl ext_traits::DefId<MyInterner>").unwrap() as u32 + 5;
    let def_acts = engine.structural_code_actions_at_offset(&lib_p, def_impl_off, None, None);
    let def_impl_act = def_acts
        .iter()
        .find(|a| a.title == "Implement missing members")
        .expect("expected implement_missing_members for DefId");
    let def_edit = &def_impl_act.edits[0].new_text;
    assert!(
        def_edit.contains("MyInterner") && def_edit.contains("ext_traits::Interner"),
        "defaulted trait param `Local` must substitute `I` and qualify `Interner`: {def_edit}"
    );

    let unify_impl_off = lib_src
        .find("impl ext_traits::UnifyValue for ValA")
        .unwrap() as u32
        + 5;
    let unify_acts = engine.structural_code_actions_at_offset(&lib_p, unify_impl_off, None, None);
    let unify_act = unify_acts
        .iter()
        .find(|a| a.title == "Implement missing members")
        .expect("expected implement_missing_members for UnifyValue");
    let unify_edit = &unify_act.edits[0].new_text;
    assert!(
        unify_edit.contains("type Error = ext_traits::NoError;"),
        "UnifyValue in > 32 KiB file must infer sibling `type Error = ext_traits::NoError;`: {unify_edit}"
    );
}

#[test]
fn wide_ws_file_ids_above_65535_stage2_nav_and_rename() {
    let tmp = TempDir::new("wide_ws_65536");
    let shards_dir = tmp.path.join("shards");
    let src_dir = tmp.path.join("src");
    fs::create_dir_all(&shards_dir).unwrap();
    fs::create_dir_all(&src_dir).unwrap();

    let lib_path = src_dir.join("lib.rs");
    let pad_path = src_dir.join("pad.rs");
    let wide_def_path = src_dir.join("wide_def.rs");
    let wide_use_path = src_dir.join("wide_use.rs");
    let wide_other_path = src_dir.join("wide_other.rs");

    let lib_src = "pub mod wide_def;\npub mod wide_use;\npub mod wide_other;\n";
    let pad_src = "pub fn pad() {}\n";
    let wide_other_src = "pub fn untouched_wide_sibling() -> u32 { 42 }\n";
    let wide_def_src = r#"pub struct WideTarget;

fn wide_priv() -> u32 {
    7
}

pub fn wide_callee() -> u32 {
    wide_priv()
}

pub fn wide_caller_a() -> u32 {
    wide_callee() + wide_priv()
}
"#;
    let wide_use_src = r#"use crate::wide_def::{WideTarget, wide_callee};

pub type WideAlias = WideTarget;

impl WideAlias {
    pub fn alias_ping(&self) -> u32 {
        1
    }
}

pub fn wide_caller_b() -> u32 {
    wide_callee()
}
"#;

    fs::write(&lib_path, lib_src).unwrap();
    fs::write(&pad_path, pad_src).unwrap();
    fs::write(&wide_def_path, wide_def_src).unwrap();
    fs::write(&wide_use_path, wide_use_src).unwrap();
    fs::write(&wide_other_path, wide_other_src).unwrap();

    let find_span = |src: &str, needle: &str| -> (u32, u32) {
        let s = src
            .find(needle)
            .unwrap_or_else(|| panic!("missing `{needle}`"));
        (s as u32, needle.len() as u32)
    };
    let body_span = |src: &str, sig_prefix: &str| -> WsFnSpan {
        let p = src.find(sig_prefix).unwrap();
        let brace = src[p..].find('{').unwrap() + p;
        let mut depth = 0i32;
        let mut end = brace;
        for (i, ch) in src[brace..].char_indices() {
            match ch {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        end = brace + i + 1;
                        break;
                    }
                }
                _ => {}
            }
        }
        WsFnSpan {
            body_start: brace as u32,
            body_len: (end - brace) as u32,
        }
    };

    let mut sb = TestShardBuilder::new(0, "wide_ws");
    let f_lib = sb.add_file(&lib_path, lib_src, u32::MAX, FILE_FLAG_CRATE_ROOT);

    let (s, l) = find_span(lib_src, "pub mod wide_def;");
    let def_mod_def = sb.add_def(
        f_lib,
        u32::MAX,
        "wide_def",
        DefKind::Module,
        Visibility::Pub,
        DEF_FLAG_OUTLINE_MOD,
        s,
        l,
        0,
        "pub mod wide_def",
        0,
    );
    let (s, l) = find_span(lib_src, "pub mod wide_use;");
    let def_mod_use = sb.add_def(
        f_lib,
        u32::MAX,
        "wide_use",
        DefKind::Module,
        Visibility::Pub,
        DEF_FLAG_OUTLINE_MOD,
        s,
        l,
        0,
        "pub mod wide_use",
        0,
    );

    let f_def = sb.add_file(&wide_def_path, wide_def_src, def_mod_def, 0);
    let f_use = sb.add_file(&wide_use_path, wide_use_src, def_mod_use, 0);

    let (s, l) = find_span(wide_def_src, "pub struct WideTarget;");
    sb.add_def(
        f_def,
        def_mod_def,
        "WideTarget",
        DefKind::Struct,
        Visibility::Pub,
        0,
        s,
        l,
        0,
        "pub struct WideTarget",
        0,
    );
    let (s, l) = find_span(wide_def_src, "fn wide_priv() -> u32 {\n    7\n}");
    sb.add_def(
        f_def,
        def_mod_def,
        "wide_priv",
        DefKind::Fn,
        Visibility::Private,
        DEF_FLAG_HAS_BODY,
        s,
        l,
        0,
        "fn wide_priv() -> u32",
        0,
    );
    let (s, l) = find_span(
        wide_def_src,
        "pub fn wide_callee() -> u32 {\n    wide_priv()\n}",
    );
    sb.add_def(
        f_def,
        def_mod_def,
        "wide_callee",
        DefKind::Fn,
        Visibility::Pub,
        DEF_FLAG_HAS_BODY,
        s,
        l,
        0,
        "pub fn wide_callee() -> u32",
        0,
    );
    let (s, l) = find_span(
        wide_def_src,
        "pub fn wide_caller_a() -> u32 {\n    wide_callee() + wide_priv()\n}",
    );
    sb.add_def(
        f_def,
        def_mod_def,
        "wide_caller_a",
        DefKind::Fn,
        Visibility::Pub,
        DEF_FLAG_HAS_BODY,
        s,
        l,
        0,
        "pub fn wide_caller_a() -> u32",
        0,
    );

    sb.add_import(def_mod_use, "crate::wide_def::WideTarget", "", 0, 0);
    sb.add_import(def_mod_use, "crate::wide_def::wide_callee", "", 0, 0);
    let (s, l) = find_span(wide_use_src, "pub type WideAlias = WideTarget;");
    sb.add_def(
        f_use,
        def_mod_use,
        "WideAlias",
        DefKind::TypeAlias,
        Visibility::Pub,
        0,
        s,
        l,
        0,
        "pub type WideAlias = WideTarget",
        0,
    );
    let (s, l) = find_span(
        wide_use_src,
        "impl WideAlias {\n    pub fn alias_ping(&self) -> u32 {\n        1\n    }\n}",
    );
    let def_impl_alias = sb.add_def(
        f_use,
        def_mod_use,
        "WideAlias",
        DefKind::Impl,
        Visibility::Private,
        0,
        s,
        l,
        0,
        "impl WideAlias",
        0,
    );
    sb.add_impl(None, "WideAlias", def_impl_alias, 0);
    let (s, l) = find_span(
        wide_use_src,
        "pub fn alias_ping(&self) -> u32 {\n        1\n    }",
    );
    sb.add_def(
        f_use,
        def_impl_alias,
        "alias_ping",
        DefKind::Fn,
        Visibility::Pub,
        DEF_FLAG_HAS_BODY | DEF_FLAG_HAS_SELF_PARAM,
        s,
        l,
        0,
        "pub fn alias_ping(&self) -> u32",
        0,
    );
    let (s, l) = find_span(
        wide_use_src,
        "pub fn wide_caller_b() -> u32 {\n    wide_callee()\n}",
    );
    sb.add_def(
        f_use,
        def_mod_use,
        "wide_caller_b",
        DefKind::Fn,
        Visibility::Pub,
        DEF_FLAG_HAS_BODY,
        s,
        l,
        0,
        "pub fn wide_caller_b() -> u32",
        0,
    );

    let (crate_blake3, _) = sb.write_to_cas(&shards_dir);

    let mut ws_str = StringPoolBuilder::new();
    let ws_root_off = ws_str.intern(&tmp.path.to_string_lossy());
    let shards_dir_off = ws_str.intern(&shards_dir.to_string_lossy());
    let crate_name_off = ws_str.intern("wide_ws");
    let root_path_off = ws_str.intern(&lib_path.to_string_lossy());
    let p_lib_off = ws_str.intern(&lib_path.to_string_lossy());
    let p_pad_off = ws_str.intern(&pad_path.to_string_lossy());
    let p_def_off = ws_str.intern(&wide_def_path.to_string_lossy());
    let p_use_off = ws_str.intern(&wide_use_path.to_string_lossy());
    let p_other_off = ws_str.intern(&wide_other_path.to_string_lossy());

    let ws_fn_spans = vec![
        body_span(wide_def_src, "fn wide_priv()"),
        body_span(wide_def_src, "pub fn wide_callee()"),
        body_span(wide_def_src, "pub fn wide_caller_a()"),
        body_span(wide_use_src, "pub fn alias_ping(&self)"),
        body_span(wide_use_src, "pub fn wide_caller_b()"),
    ];

    // Place `wide_def.rs` at `ws_file_id = 65_536`, `wide_use.rs` at `65_537`, and `wide_other.rs` at `65_538`.
    let mut ws_files = Vec::with_capacity(65_539);
    ws_files.push(WsFileEntry {
        path_off: p_lib_off,
        fn_base: 0,
        crate_id: 0,
        fn_count: 0,
        byte_len: lib_src.len() as u32,
    });
    for _ in 1..65_536 {
        ws_files.push(WsFileEntry {
            path_off: p_pad_off,
            fn_base: 0,
            crate_id: 0,
            fn_count: 0,
            byte_len: pad_src.len() as u32,
        });
    }
    ws_files.push(WsFileEntry {
        path_off: p_def_off,
        fn_base: 0,
        crate_id: 0,
        fn_count: 3,
        byte_len: wide_def_src.len() as u32,
    });
    ws_files.push(WsFileEntry {
        path_off: p_use_off,
        fn_base: 3,
        crate_id: 0,
        fn_count: 2,
        byte_len: wide_use_src.len() as u32,
    });
    ws_files.push(WsFileEntry {
        path_off: p_other_off,
        fn_base: 5,
        crate_id: 0,
        fn_count: 0,
        byte_len: wide_other_src.len() as u32,
    });
    assert_eq!(ws_files.len(), 65_539);

    let cfg_bits: Vec<u8> = vec![0b0000_0001];
    let rev_deps: Vec<u16> = vec![0u16];
    let crates = vec![WorldCrateEntry {
        crate_blake3,
        name_off: crate_name_off,
        root_path_off,
        crate_id: 0,
        is_workspace: 1,
        edition: 2024,
        root_file_idx: 0,
        num_files: sb.files.len() as u32,
        num_defs: sb.defs.len() as u32,
        num_impls: sb.impls.len() as u32,
        deps_start: 0,
        deps_len: 0,
        rev_deps_start: 0,
        rev_deps_len: 1,
        cfg_bits_off: 0,
        cfg_bits_len: 1,
        shard_kind: SHARD_KIND_WORKSPACE,
    }];

    let mut global_impls = sb.impls.clone();
    global_impls.sort_by_key(|r| (r.trait_key, r.self_ty_fp, r.impl_def_id));
    let mut impls_by_self: Vec<u32> = (0..global_impls.len() as u32).collect();
    impls_by_self.sort_by_key(|&i| {
        let r = global_impls[i as usize];
        (r.self_ty_fp, r.trait_key, r.impl_def_id)
    });

    let mut by_name: BTreeMap<String, Vec<u64>> = BTreeMap::new();
    for (idx, d) in sb.defs.iter().enumerate() {
        let kind = rsym_store::unpack_kind(d.kind_flags);
        if kind == DefKind::Impl {
            continue;
        }
        let name = rsym_store::read_pool_str(sb.str_pool.as_bytes(), d.name_off);
        if !name.is_empty() {
            by_name
                .entry(name.to_owned())
                .or_default()
                .push(pack_sym_target(0, idx as u32, kind));
        }
    }
    let mut sym_multi: Vec<u64> = Vec::new();
    let mut fst_builder = MapBuilder::memory();
    for (name, targets) in by_name {
        let val = if targets.len() == 1 {
            targets[0]
        } else {
            let off = sym_multi.len() as u64;
            let cnt = targets.len() as u64;
            sym_multi.extend_from_slice(&targets);
            (1u64 << 63) | (off << 24) | cnt
        };
        fst_builder.insert(&name, val).unwrap();
    }
    let sym_fst_bytes = fst_builder.into_inner().unwrap();

    // Encode wide u32 workspace file IDs (`65_536` and `65_537`) in ident postings.
    let mut ident_map: BTreeMap<u64, Vec<(u64, u8)>> = BTreeMap::new();
    let mut add_ident = |ident: &str, ws_fid: u32, fn_idx: u16, ctx: u8| {
        let uid = (u64::from(ws_fid) << 16) | u64::from(fn_idx);
        ident_map
            .entry(hash64_str(ident))
            .or_default()
            .push((uid, ctx));
    };
    add_ident("wide_priv", 65_536, 1, CTX_PATH_SEG);
    add_ident("wide_priv", 65_536, 2, CTX_PATH_SEG);
    add_ident("wide_callee", 65_536, 2, CTX_PATH_SEG);
    add_ident("wide_callee", 65_537, 1, CTX_PATH_SEG);
    add_ident("wide_callee", 65_537, u16::MAX, CTX_IMPORT);
    add_ident(
        "WideTarget",
        65_537,
        u16::MAX,
        CTX_TYPE | CTX_PATH_SEG | CTX_IMPORT,
    );

    let mut ident_hashes: Vec<u64> = Vec::new();
    let mut ident_offs: Vec<u32> = vec![0];
    let mut ident_postings: Vec<u8> = Vec::new();
    for (h, mut list) in ident_map {
        list.sort_by_key(|&(uid, _)| uid);
        ident_hashes.push(h);
        let mut prev = 0u64;
        for (uid, ctx) in list {
            encode_varint(uid - prev, &mut ident_postings);
            ident_postings.push(ctx);
            prev = uid;
        }
        ident_offs.push(ident_postings.len() as u32);
    }

    let world_path = tmp.path.join("world.ridx");
    let hdr_sz = std::mem::size_of::<WorldHeader>();
    let mut wbuf: Vec<u8> = vec![0u8; hdr_sz];
    let align8 = |b: &mut Vec<u8>| {
        while !b.len().is_multiple_of(8) {
            b.push(0);
        }
    };

    align8(&mut wbuf);
    let crates_off = wbuf.len() as u32;
    let crates_bytes: &[u8] = bytemuck::cast_slice(&crates);
    wbuf.extend_from_slice(crates_bytes);
    let crates_len = crates_bytes.len() as u32;

    align8(&mut wbuf);
    let crate_deps_off = wbuf.len() as u32;
    let crate_deps_len = 0u32;

    align8(&mut wbuf);
    let rev_deps_off = wbuf.len() as u32;
    let rdeps_bytes: &[u8] = bytemuck::cast_slice(&rev_deps);
    wbuf.extend_from_slice(rdeps_bytes);
    let rev_deps_len = rdeps_bytes.len() as u32;

    align8(&mut wbuf);
    let cfg_bits_off = wbuf.len() as u32;
    wbuf.extend_from_slice(&cfg_bits);
    let cfg_bits_len = cfg_bits.len() as u32;

    align8(&mut wbuf);
    let ws_files_off = wbuf.len() as u32;
    let wf_bytes: &[u8] = bytemuck::cast_slice(&ws_files);
    wbuf.extend_from_slice(wf_bytes);
    let ws_files_len = wf_bytes.len() as u32;

    align8(&mut wbuf);
    let ws_fn_spans_off = wbuf.len() as u32;
    let wfs_bytes: &[u8] = bytemuck::cast_slice(&ws_fn_spans);
    wbuf.extend_from_slice(wfs_bytes);
    let ws_fn_spans_len = wfs_bytes.len() as u32;

    align8(&mut wbuf);
    let ws_str_pool_off = wbuf.len() as u32;
    let ws_str_bytes = ws_str.as_bytes();
    wbuf.extend_from_slice(ws_str_bytes);
    let ws_str_pool_len = ws_str_bytes.len() as u32;

    align8(&mut wbuf);
    let impls_off = wbuf.len() as u32;
    let gi_bytes: &[u8] = bytemuck::cast_slice(&global_impls);
    wbuf.extend_from_slice(gi_bytes);
    let impls_len = gi_bytes.len() as u32;

    align8(&mut wbuf);
    let impls_by_self_off = wbuf.len() as u32;
    let ibs_bytes: &[u8] = bytemuck::cast_slice(&impls_by_self);
    wbuf.extend_from_slice(ibs_bytes);
    let impls_by_self_len = ibs_bytes.len() as u32;

    align8(&mut wbuf);
    let sym_fst_off = wbuf.len() as u32;
    wbuf.extend_from_slice(&sym_fst_bytes);
    let sym_fst_len = sym_fst_bytes.len() as u32;

    align8(&mut wbuf);
    let sym_multi_off = wbuf.len() as u32;
    let sm_bytes: &[u8] = bytemuck::cast_slice(&sym_multi);
    wbuf.extend_from_slice(sm_bytes);
    let sym_multi_len = sm_bytes.len() as u32;

    align8(&mut wbuf);
    let ident_hashes_off = wbuf.len() as u32;
    let ih_bytes: &[u8] = bytemuck::cast_slice(&ident_hashes);
    wbuf.extend_from_slice(ih_bytes);
    let ident_hashes_len = ih_bytes.len() as u32;

    align8(&mut wbuf);
    let ident_offs_off = wbuf.len() as u32;
    let io_bytes: &[u8] = bytemuck::cast_slice(&ident_offs);
    wbuf.extend_from_slice(io_bytes);
    let ident_offs_len = io_bytes.len() as u32;

    align8(&mut wbuf);
    let ident_postings_off = wbuf.len() as u32;
    wbuf.extend_from_slice(&ident_postings);
    let ident_postings_len = ident_postings.len() as u32;

    let wh = WorldHeader {
        magic: WORLD_MAGIC,
        version: FORMAT_VERSION,
        flags: 0,
        num_crates: crates.len() as u32,
        num_ws_crates: 1,
        num_ws_files: ws_files.len() as u32,
        num_ws_fns: ws_fn_spans.len() as u32,
        num_global_impls: global_impls.len() as u32,
        num_ident_keys: ident_hashes.len() as u32,
        num_crate_deps: 0,
        semantic_version: SEMANTIC_VERSION,
        ws_root_off,
        shards_dir_off,
        crates_off,
        crates_len,
        crate_deps_off,
        crate_deps_len,
        rev_deps_off,
        rev_deps_len,
        cfg_bits_off,
        cfg_bits_len,
        ws_files_off,
        ws_files_len,
        ws_fn_spans_off,
        ws_fn_spans_len,
        ws_str_pool_off,
        ws_str_pool_len,
        impls_off,
        impls_len,
        impls_by_self_off,
        impls_by_self_len,
        sym_fst_off,
        sym_fst_len,
        sym_multi_off,
        sym_multi_len,
        ident_hashes_off,
        ident_hashes_len,
        ident_offs_off,
        ident_offs_len,
        ident_postings_off,
        ident_postings_len,
    };
    wbuf[..hdr_sz].copy_from_slice(bytemuck::bytes_of(&wh));
    let f = File::create(&world_path).unwrap();
    let mut hw = HashingWriter::new(BufWriter::new(f));
    hw.write_bytes(&wbuf).unwrap();
    hw.finish_with_checksum().unwrap();

    let engine = NavEngine::open(&world_path).expect("open wide-65536 engine");

    // 1. Stage 1/2 `find_refs`: public fn `wide_callee` referenced across `ws_file_id` 65_536 & 65_537.
    let callee_off = wide_def_src.find("wide_callee").unwrap() as u32;
    let callee_refs = engine
        .find_refs_at_offset(&wide_def_path, callee_off, None, 50)
        .expect("find_refs wide_callee");
    assert!(
        callee_refs
            .hits
            .iter()
            .any(|h| h.file.ends_with("wide_def.rs")),
        "expected call site in wide_def.rs (ws_file_id=65536): {:?}",
        callee_refs.hits
    );
    assert!(
        callee_refs
            .hits
            .iter()
            .any(|h| h.file.ends_with("wide_use.rs")),
        "expected call/use site in wide_use.rs (ws_file_id=65537): {:?}",
        callee_refs.hits
    );

    // 2. Stage 1/2 `find_refs`: private fn `wide_priv` exercises `meta.def_ws_file = Some(65_536)`
    //    and `private_ws_file_visible_to_target(0, 65_536, 65_536)` without u16 wraparound!
    let priv_off = wide_def_src.find("wide_priv").unwrap() as u32;
    let priv_refs = engine
        .find_refs_at_offset(&wide_def_path, priv_off, None, 50)
        .expect("find_refs wide_priv");
    assert!(
        priv_refs.hits.len() >= 2,
        "expected both private calls in wide_def.rs (ws_file_id=65536): {:?}",
        priv_refs.hits
    );

    // 3. `nav::goto_impl_at_offset`: discovers `impl WideAlias` via `WideTarget` item-level posting
    //    at `ws_file_id = 65_537` (`decode_ident_postings_u32` + `ws_file_path_u32`).
    let target_off = wide_def_src.find("WideTarget").unwrap() as u32;
    let impls = engine
        .goto_impl_at_offset(&wide_def_path, target_off, None, 20)
        .expect("goto_impl WideTarget");
    assert!(
        impls.iter().any(|i| i.self_type.contains("WideAlias")),
        "expected impl WideAlias discovered via ws_file_id=65537 posting: {impls:?}"
    );

    // 4. `rename`: drift check over `ws_files` at index 65_536+ must NOT wrap to index 0 (`lib.rs`)!
    let rename_ok = engine
        .workspace_rename_checked_with_overlay(
            &wide_def_path,
            callee_off,
            "wide_callee_v2",
            None,
            None,
            None,
        )
        .expect("rename wide_callee");
    match rename_ok {
        rsym_resolve::WorkspaceRenameOutcome::Edits(edits) => {
            assert!(
                edits.iter().any(|e| e.file.ends_with("wide_def.rs")),
                "expected rename edits in wide_def.rs: {edits:?}"
            );
            assert!(
                edits.iter().any(|e| e.file.ends_with("wide_use.rs")),
                "expected rename edits in wide_use.rs: {edits:?}"
            );
        }
        other => panic!("clean rename at ws_file_id >= 65536 must succeed, got: {other:?}"),
    }

    // Mutate `wide_other.rs` (index 65_538, untouched by Stage 2 postings) on disk while leaving
    // index 0..2 untouched: `rename.rs` workspace drift scan MUST inspect `ws_file_path_u32(65_538)`
    // without u16 wraparound and refuse citing `wide_other.rs`!
    fs::write(&wide_other_path, format!("{wide_other_src}// drifted\n")).unwrap();
    let rename_drifted = engine
        .workspace_rename_checked_with_overlay(
            &wide_def_path,
            callee_off,
            "wide_callee_v2",
            None,
            None,
            None,
        )
        .expect("rename wide_callee after sibling drift");
    match rename_drifted {
        rsym_resolve::WorkspaceRenameOutcome::Refused(msg) => {
            assert!(
                msg.contains("wide_other.rs"),
                "expected drift refusal citing wide_other.rs, got: {msg}"
            );
        }
        other => panic!("expected rename refusal on drifted ws_file_id=65538, got: {other:?}"),
    }
}
