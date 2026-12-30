//! Zero-Salsa macro expansion engine for `rsym`:
//! - Declarative `macro_rules!` matching & transcription (`mbe`)
//! - Built-in `cfg_if!` (preserving full `#[cfg]` superset), `bitflags!`, and `rustc_crates!`
//! - `include!(...)` + opportunistic `OUT_DIR` resolution (`include`)
//! - Sysroot `rust-analyzer-proc-macro-srv` NDJSON client with content-addressed disk
//!   skeleton cache and automatic idle child-process reaping (`proc_macro`).

pub mod include;
pub mod mbe;
pub mod pin_project;
pub mod proc_macro;
pub mod tt;

pub use include::{
    IncludeResolution, analyze_include_arg, discover_out_dir, discover_out_dir_in,
    include_arg_references_out_dir, resolve_include_path,
};
pub use mbe::{
    MacroDef, MacroRegistry, expand_bitflags, expand_cfg_if, expand_cfg_select, expand_decl_derive,
    expand_rustc_crates, expand_task_local, expand_thread_local,
};
pub use pin_project::{
    expand_pin_project, synthesize_pin_project_attr_defs, synthesize_pin_project_defs,
};
pub use proc_macro::{
    FlatTree, PM_CACHE_VERSION, ProcMacroClient, ProcMacroKind, cold_start_derive_traits,
    default_pm_cache_dir, discover_proc_macro_dylibs, discover_proc_macro_dylibs_in,
    find_sysroot_proc_macro_srv, find_sysroot_proc_macro_srv_in, flat_tree_to_subtree,
    subtree_to_flat_tree,
};
pub use tt::{
    DelimiterKind, Ident, Leaf, LitKind, Literal, Punct, Spacing, Subtree, TokenTree, parse_tt,
    tokens_to_source, tt_to_source,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::time::Duration;

    #[test]
    fn macro_rules_item_generation_repetitions_and_crate_hygiene() {
        let def = MacroDef::parse(
            "define_models".to_owned(),
            r#"
            macro_rules! define_models {
                ( $( $vis:vis struct $name:ident { $( $fvis:vis $field:ident : $ty:ty ),* $(,)? } )* ) => {
                    $(
                        $vis struct $name {
                            $( $fvis $field: $ty, )*
                        }
                        impl $name {
                            pub fn kind_name(&self) -> &'static str {
                                stringify!($name)
                            }
                            pub fn marker() -> $crate::Marker {
                                $crate::Marker
                            }
                        }
                    )*
                };
            }
            "#,
            "crate".to_owned(),
            true,
        )
        .expect("parse macro_rules!");

        let expanded = def
            .expand_str(
                r#"
                pub struct User {
                    pub id: u64,
                    pub name: String,
                }
                struct Internal {
                    count: usize
                }
                "#,
            )
            .expect("expand define_models!");

        assert!(expanded.contains("pub struct User"), "got: {expanded}");
        assert!(
            expanded.contains("pub id:u64") || expanded.contains("pub id : u64"),
            "got: {expanded}"
        );
        assert!(expanded.contains("impl User"), "got: {expanded}");
        assert!(expanded.contains("pub fn kind_name"), "got: {expanded}");
        assert!(expanded.contains("crate::Marker"), "got: {expanded}");
        assert!(expanded.contains("struct Internal"), "got: {expanded}");
        assert!(expanded.contains("impl Internal"), "got: {expanded}");
    }

    #[test]
    fn macro_rules_recursive_helper_and_cfg_if_bitflags_rustc_crates() {
        let mut reg = MacroRegistry::new();
        reg.insert(
            MacroDef::parse(
                "make_getter".to_owned(),
                r#"
                macro_rules! make_getter {
                    ($ty:ty, $fn_name:ident -> $ret:ty) => {
                        impl $ty {
                            pub fn $fn_name(&self) -> $ret { todo!() }
                        }
                    };
                }
                "#,
                "crate".to_owned(),
                false,
            )
            .unwrap(),
        );
        reg.insert(
            MacroDef::parse(
                "wrap_getter".to_owned(),
                r#"
                macro_rules! wrap_getter {
                    ($ty:ty, $fn_name:ident -> $ret:ty) => {
                        make_getter!($ty, $fn_name -> $ret);
                    };
                }
                "#,
                "crate".to_owned(),
                false,
            )
            .unwrap(),
        );

        let rec = reg
            .expand_invocation("wrap_getter", "MyType, get_val -> u32")
            .expect("recursive macro expand");
        assert!(rec.contains("impl MyType"), "got: {rec}");
        assert!(rec.contains("pub fn get_val"), "got: {rec}");

        let cfg_exp = reg
            .expand_invocation(
                "cfg_if::cfg_if",
                r#"
                if #[cfg(unix)] {
                    pub fn platform_id() -> u32 { 1 }
                } else if #[cfg(windows)] {
                    pub fn platform_id() -> u32 { 2 }
                } else {
                    pub fn platform_id() -> u32 { 3 }
                }
                "#,
            )
            .expect("expand cfg_if!");
        assert!(cfg_exp.contains("#[cfg(unix)]"), "got: {cfg_exp}");
        assert!(
            cfg_exp.contains("#[cfg(all(not(unix), windows))]"),
            "got: {cfg_exp}"
        );
        assert!(
            cfg_exp.contains("#[cfg(all(not(unix), not(windows)))]"),
            "got: {cfg_exp}"
        );

        let bf_exp = reg
            .expand_invocation(
                "bitflags",
                r#"
                #[derive(Debug, Clone, Copy)]
                pub struct Perms: u32 {
                    const READ = 0b001;
                    const WRITE = 0b010;
                }
                "#,
            )
            .expect("expand bitflags!");
        assert!(bf_exp.contains("pub struct Perms(u32);"), "got: {bf_exp}");
        assert!(bf_exp.contains("pub const READ: Self"), "got: {bf_exp}");
        assert!(bf_exp.contains("pub const fn contains"), "got: {bf_exp}");

        let rc_exp = reg
            .expand_invocation(
                "stdx::rustc_crates",
                "extern crate rustc_lexer or ra_ap_rustc_lexer;",
            )
            .expect("expand rustc_crates!");
        assert!(
            rc_exp.contains("pub extern crate ra_ap_rustc_lexer as rustc_lexer;"),
            "got: {rc_exp}"
        );
    }

    #[test]
    fn out_dir_matches_exact_package_name_across_siblings_mtime_and_mixed_separators() {
        let target = std::env::temp_dir().join(format!("rsym-mbe-pkg-{}", std::process::id()));
        let _ = fs::remove_dir_all(&target);

        // 1. Only longer sibling built: `demo` must never pick up `demo-support`.
        let sibling = target.join("debug/build/demo-support-deadbeef/out");
        fs::create_dir_all(&sibling).unwrap();
        assert_eq!(
            discover_out_dir_in(&target, "demo_support"),
            Some(sibling.clone())
        );
        assert_eq!(discover_out_dir_in(&target, "demo"), None);

        // 2. Hex-suffix sibling & short-hex / non-hex directories must never match `demo`.
        let hex_sibling = target.join("debug/build/demo-cafe-1234abcd/out");
        let short_hex = target.join("debug/build/demo-cafe/out");
        let non_hex = target.join("debug/build/demo-support/out");
        fs::create_dir_all(&hex_sibling).unwrap();
        fs::create_dir_all(&short_hex).unwrap();
        fs::create_dir_all(&non_hex).unwrap();
        assert_eq!(discover_out_dir_in(&target, "demo"), None);
        assert_eq!(discover_out_dir_in(&target, "demo_cafe"), Some(hex_sibling));

        // 3. Dual-directory mtime race: older `demo` vs newer `demo-support`.
        let demo_out = target.join("debug/build/demo-11111111/out");
        fs::create_dir_all(&demo_out).unwrap();
        // Touch `demo-support` strictly later so a buggy prefix match would hijack `demo`.
        std::thread::sleep(std::time::Duration::from_millis(20));
        let newer_sibling = target.join("debug/build/demo-support-22222222/out");
        fs::create_dir_all(&newer_sibling).unwrap();
        assert_eq!(discover_out_dir_in(&target, "demo"), Some(demo_out));
        assert_eq!(
            discover_out_dir_in(&target, "demo_support"),
            Some(newer_sibling)
        );

        // 4. Mixed `-` and `_` package names work in both classic and Cargo 1.100+ v2 layouts.
        let mixed_classic = target.join("debug/build/foo-bar_baz-abcdef01/out");
        fs::create_dir_all(&mixed_classic).unwrap();
        assert_eq!(
            discover_out_dir_in(&target, "foo_bar_baz"),
            Some(mixed_classic)
        );
        let mixed_v2_root = target.join("release/build/qux-quux_corge/abcdef0123456789");
        let mixed_v2_out = mixed_v2_root.join("out");
        fs::create_dir_all(&mixed_v2_out).unwrap();
        fs::create_dir_all(mixed_v2_root.join("run")).unwrap();
        assert_eq!(
            discover_out_dir_in(&target, "qux_quux_corge"),
            Some(mixed_v2_out)
        );

        let _ = fs::remove_dir_all(&target);
    }

    #[test]
    fn include_concat_out_dir_resolution() {
        let dir = std::env::temp_dir().join(format!("rsym-mbe-inc-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let out_dir = dir.join("target/debug/build/demo-1234abcd/out");
        let src_dir = dir.join("src");
        fs::create_dir_all(&out_dir).unwrap();
        fs::create_dir_all(&src_dir).unwrap();

        let gen_rs = out_dir.join("proto.rs");
        fs::write(&gen_rs, "pub struct ProtoMsg { pub seq: u32 }\n").unwrap();
        let rel_rs = src_dir.join("extra.rs");
        fs::write(&rel_rs, "pub fn extra_fn() {}\n").unwrap();

        let disc_out = discover_out_dir(&dir, "demo").expect("discover OUT_DIR");
        assert_eq!(disc_out, out_dir);

        let p1 = resolve_include_path(
            r#"concat!(env!("OUT_DIR"), "/proto.rs")"#,
            &src_dir.join("lib.rs"),
            &dir,
            Some(&disc_out),
        )
        .expect("resolve OUT_DIR include");
        assert_eq!(p1, gen_rs);

        let p2 = resolve_include_path(
            r#""extra.rs""#,
            &src_dir.join("lib.rs"),
            &dir,
            Some(&disc_out),
        )
        .expect("resolve relative include");
        assert_eq!(p2, rel_rs);

        // Verify `PM_CACHE_VERSION == 1` and `analyze_include_arg` / `include_arg_references_out_dir`.
        assert_eq!(PM_CACHE_VERSION, 1);
        assert!(include_arg_references_out_dir(
            r#"concat!(env!("OUT_DIR"), "/proto.rs")"#
        ));
        assert!(include_arg_references_out_dir(
            r#"concat!(std::env!("OUT_DIR"), "/proto.rs")"#
        ));
        assert!(include_arg_references_out_dir(
            r#"concat!(core::option_env!("OUT_DIR"), "/proto.rs")"#
        ));
        assert!(include_arg_references_out_dir(
            r#"concat!(env!("OUT_DIR", "OUT_DIR must be set"), "/proto.rs")"#
        ));
        assert!(include_arg_references_out_dir(
            r#"concat!(env!("OUT_DIR",), "/proto.rs")"#
        ));
        let two_arg_res = analyze_include_arg(
            r#"concat!(env!("OUT_DIR", "missing OUT_DIR"), "/proto.rs")"#,
            &src_dir.join("lib.rs"),
            &dir,
            Some(&out_dir),
        );
        assert_eq!(two_arg_res.resolved, Some(gen_rs.clone()));
        assert!(two_arg_res.references_out_dir);
        assert!(!include_arg_references_out_dir(r#""OUT_DIR.rs""#));
        assert!(!include_arg_references_out_dir(
            r#"concat!(env!("CARGO_MANIFEST_DIR"), "/OUT_DIR/a.rs")"#
        ));

        let missing_out = analyze_include_arg(
            r#"concat!(env!("OUT_DIR"), "/not_yet.rs")"#,
            &src_dir.join("lib.rs"),
            &dir,
            None,
        );
        assert!(missing_out.resolved.is_none());
        assert!(missing_out.references_out_dir);

        let missing_rel =
            analyze_include_arg(r#""missing.rs""#, &src_dir.join("lib.rs"), &dir, None);
        assert!(missing_rel.resolved.is_none());
        assert!(!missing_rel.references_out_dir);
        assert_eq!(
            missing_rel.missing_candidates,
            vec![src_dir.join("missing.rs"), dir.join("missing.rs")]
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn flat_tree_roundtrip_and_sysroot_proc_macro_srv_ipc_and_idle_reap() {
        // 1. FlatTree v5 codec roundtrip including raw idents, lifetimes, strings, raw strings, suffixes.
        let src = r##"#[derive(Debug)] pub struct Foo<'a> { pub r#type: &'a str, pub n: u32, pub s: r#"hi"# }"##;
        let st = parse_tt(src);
        let flat = subtree_to_flat_tree(&st, 5);
        let back = flat_tree_to_subtree(flat, 5);
        assert_eq!(st, back);
        let rendered = tt_to_source(&back);
        assert!(rendered.contains("r#type"), "rendered: {rendered}");
        assert!(rendered.contains("'a"), "rendered: {rendered}");

        // Global path spacing after `:`, `impl<...>`, `+ 'static`, and invisible subtrees (no `:::` corruption!).
        let generic_src = "impl<T: std::fmt::Display> ::core::fmt::Display for GenErr<T> where T: ::core::fmt::Display + 'static { fn f(x: ::core::option::Option<Vec<T>>) { let _ = Vec::<T>::new(); } }";
        let generic_rendered = tt_to_source(&parse_tt(generic_src));
        assert!(
            !generic_rendered.contains(":::"),
            "tt_to_source must never glue `:` + `::` into `:::`: {generic_rendered}"
        );
        assert!(
            generic_rendered.contains("> ::core::fmt::Display"),
            "expected space after impl<...> before ::core: {generic_rendered}"
        );
        assert!(
            generic_rendered.contains("T: ::core::fmt::Display + 'static"),
            "expected clean where bound spacing: {generic_rendered}"
        );
        assert!(
            generic_rendered.contains("x: ::core::option::Option"),
            "expected clean param global path spacing: {generic_rendered}"
        );
        assert!(
            generic_rendered.contains("Vec::<T>::new"),
            "turbofish associated call must stay intact: {generic_rendered}"
        );
        // Invisible subtree starting with `::core` directly after `impl` keyword
        let inv = Subtree {
            delimiter: DelimiterKind::Invisible,
            tokens: vec![
                TokenTree::ident("impl"),
                TokenTree::Subtree(Subtree {
                    delimiter: DelimiterKind::Invisible,
                    tokens: vec![
                        TokenTree::punct(':', Spacing::Joint),
                        TokenTree::punct(':', Spacing::Alone),
                        TokenTree::ident("core"),
                    ],
                }),
            ],
        };
        assert_eq!(tt_to_source(&inv), "impl ::core");

        // 2. Real sysroot `rust-analyzer-proc-macro-srv` probe + idle reaping!
        if find_sysroot_proc_macro_srv().is_some() {
            let cache_dir =
                std::env::temp_dir().join(format!("rsym-pm-test-{}", std::process::id()));
            let _ = fs::remove_dir_all(&cache_dir);
            let mut client =
                ProcMacroClient::new(Some(cache_dir.clone()), Duration::from_millis(50));
            assert!(client.is_available());
            assert!(!client.is_process_alive());

            // Test against any existing proc-macro dylib in rsym's own target/debug/deps (e.g. serde_derive or clap_derive)!
            let rsym_root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .parent()
                .unwrap()
                .parent()
                .unwrap()
                .to_path_buf();
            let dylibs = discover_proc_macro_dylibs(&rsym_root);
            let (_, dylib_path) = dylibs
                .iter()
                .find(|(k, _)| k.contains("serde_derive") || k.contains("clap_derive"))
                .expect("expected serde_derive or clap_derive dylib in rsym/target");
            {
                let macros = client
                    .list_macros(dylib_path)
                    .expect("ListMacros via sysroot srv");
                assert!(
                    !macros.is_empty(),
                    "expected exported proc macros from {:?}",
                    dylib_path
                );
                assert!(client.is_process_alive());
                assert!(client.api_version().unwrap_or(0) >= 3);

                // Expand a real `#[derive(Serialize)]` or `#[derive(Parser)]` struct!
                let (mname, _) = macros
                    .iter()
                    .find(|(_, k)| *k == ProcMacroKind::CustomDerive)
                    .unwrap();
                let expanded = client
                    .expand_macro(
                        dylib_path,
                        mname,
                        "pub struct Demo { pub id: u64 }",
                        None,
                        Some(&rsym_root),
                        &[],
                    )
                    .expect("ExpandMacro via sysroot srv");
                assert!(
                    expanded.contains("impl"),
                    "expected expanded impl, got: {expanded}"
                );

                // Verify idle reaping terminates the child process cleanly!
                std::thread::sleep(Duration::from_millis(70));
                assert!(
                    client.reap_if_idle(),
                    "expected proc-macro-srv child to be reaped on idle"
                );
                assert!(!client.is_process_alive());

                // Verify disk cache hit works WITHOUT respawning proc-macro-srv!
                let cached = client
                    .expand_macro(
                        dylib_path,
                        mname,
                        "pub struct Demo { pub id: u64 }",
                        None,
                        Some(&rsym_root),
                        &[],
                    )
                    .expect("cached ExpandMacro");
                assert_eq!(cached, expanded);
                assert!(
                    !client.is_process_alive(),
                    "disk cache hit must NOT spawn proc-macro-srv!"
                );
            }
            let _ = fs::remove_dir_all(&cache_dir);
        }
    }

    #[test]
    fn macro_rules_item_preserves_doc_comments_and_mixed_attrs() {
        // Reproduces tokio's `cfg_rt!` (`($($item:item)*) => { $(#[cfg(all())] $item)* };`)
        // and pass-through `($($item:item)*) => { $($item)* };` across every Rust item kind.
        let cfg_rt = MacroDef::parse(
            "cfg_rt".to_owned(),
            r#"
            macro_rules! cfg_rt {
                ($($item:item)*) => {
                    $(
                        #[cfg(all())]
                        $item
                    )*
                };
            }
            "#,
            "crate".to_owned(),
            true,
        )
        .expect("parse cfg_rt!");

        let pass_through = MacroDef::parse(
            "pass_through".to_owned(),
            r#"
            macro_rules! pass_through {
                ($($item:item)*) => {
                    $($item)*
                };
            }
            "#,
            "crate".to_owned(),
            true,
        )
        .expect("parse pass_through!");

        let all_items_src = r#"
            /// Spawns a new async task.
            ///
            /// ```
            /// let msg = "hello \"world\" \\ path";
            /// println!("{msg}!");
            /// let _ = { 1 + 2 };
            /// ```
            #[track_caller]
            pub fn spawn_item() -> i32 { 1 }

            /**
             * Multi-line block doc with "quotes", \backslash, /* nested */ and ; semicolons.
             */
            #[derive(Clone, Debug)]
            pub struct LocalSet {
                /// Field doc comment
                pub count: usize,
            }

            /// Mixed attr before and after doc comments
            #[allow(dead_code)]
            /** Block doc after attr */
            /// Line doc after block doc
            #[inline]
            pub enum TaskKind {
                /// Variant doc
                Blocking,
                Local,
            }

            /// Trait doc
            pub trait Runner {
                /// Method doc
                fn run(&self);
            }

            /// Impl doc
            impl Runner for LocalSet {
                /// Impl method doc
                fn run(&self) {}
            }

            /// Inline module doc
            pub mod inner_mod {
                //! Inner line doc comment
                /*! Inner block doc comment */
                /// Nested fn doc
                pub fn nested_fn() -> u32 { 42 }
            }

            /// Outline module doc
            pub mod outline_mod;

            /// Type alias doc
            pub type TaskId = u64;

            /** Const item with block expressions */
            pub const MAX_TASKS: usize = { 1 } + { 2 };

            /// Static item doc
            pub static DEFAULT_LABEL: &str = "rt";

            /// Use item with brace group
            pub use inner_mod::{nested_fn};
        "#;

        for (label, def) in [("cfg_rt", &cfg_rt), ("pass_through", &pass_through)] {
            let expanded = def
                .expand_str(all_items_src)
                .unwrap_or_else(|| panic!("{label}: expansion failed"));

            // Every single item must survive expansion as parseable Rust (not commented out by `///`).
            let lexed = rsym_parser::LexedStr::new(rsym_parser::Edition::Edition2024, &expanded);
            let input = lexed.to_input(rsym_parser::Edition::Edition2024);
            let output = rsym_parser::TopEntryPoint::SourceFile.parse(&input);
            let mut parse_errors = Vec::new();
            for step in output.iter() {
                if let rsym_parser::Step::Error { msg } = step {
                    parse_errors.push(msg.to_owned());
                }
            }
            assert!(
                parse_errors.is_empty(),
                "{label}: expanded source had syntax errors {parse_errors:?}:\n{expanded}"
            );

            for expected in [
                "pub fn spawn_item",
                "pub struct LocalSet",
                "pub enum TaskKind",
                "pub trait Runner",
                "impl Runner for LocalSet",
                "pub mod inner_mod",
                "pub fn nested_fn",
                "pub mod outline_mod;",
                "pub type TaskId",
                "pub const MAX_TASKS",
                "pub static DEFAULT_LABEL",
                "pub use inner_mod",
                "#[track_caller]",
                "#[doc =",
                "#![doc =",
            ] {
                assert!(
                    expanded.contains(expected),
                    "{label}: missing `{expected}` in expanded output:\n{expanded}"
                );
            }
        }

        // `$(#[$meta:meta])*` must also match `///` and `/** ... */` doc comments (standard rustc desugaring).
        let meta_macro = MacroDef::parse(
            "with_meta".to_owned(),
            r#"
            macro_rules! with_meta {
                ($(#[$meta:meta])* $vis:vis fn $name:ident() -> $ret:ty $body:block) => {
                    $(#[$meta])*
                    $vis fn $name() -> $ret $body
                };
            }
            "#,
            "crate".to_owned(),
            false,
        )
        .expect("parse with_meta!");
        let meta_expanded = meta_macro
            .expand_str(
                r#"
                /// Line doc
                /** Block doc */
                #[inline]
                pub fn documented() -> u32 { 7 }
                "#,
            )
            .expect("expand with_meta!");
        assert!(
            meta_expanded.contains("pub fn documented"),
            "got: {meta_expanded}"
        );
        assert!(
            meta_expanded.contains("#[doc = \" Line doc\"]"),
            "got: {meta_expanded}"
        );
        assert!(
            meta_expanded.contains("#[doc = \" Block doc \"]"),
            "got: {meta_expanded}"
        );
        assert!(meta_expanded.contains("#[inline]"), "got: {meta_expanded}");

        // FlatTree v5 roundtrip of desugared doc comments must be lossless.
        let doc_st = parse_tt("/// doc with \"quotes\" and \\slash\npub fn f() {}");
        let flat = subtree_to_flat_tree(&doc_st, 5);
        assert_eq!(doc_st, flat_tree_to_subtree(flat, 5));

        // `cfg_if!` and `bitflags!` must also preserve doc comments and bracketed attributes.
        let cfg_if_exp = expand_cfg_if(
            r#"
            if #[cfg(unix)] {
                /// Unix doc
                pub fn os_call() {}
            } else {
                /** Other OS doc */
                pub fn os_call() {}
            }
            "#,
        )
        .expect("expand cfg_if! with docs");
        assert!(cfg_if_exp.contains("pub fn os_call"), "got: {cfg_if_exp}");
        assert!(cfg_if_exp.contains("#[doc ="), "got: {cfg_if_exp}");

        let bf_exp = expand_bitflags(
            r#"
            /// Permission flags
            #[derive(Debug, Clone)]
            pub struct Flags: u32 {
                const READ = 1;
            }
            "#,
        )
        .expect("expand bitflags! with docs");
        assert!(bf_exp.contains("#[derive(Debug, Clone)]"), "got: {bf_exp}");
        assert!(bf_exp.contains("pub struct Flags(u32);"), "got: {bf_exp}");
    }

    #[test]
    fn expand_invocation_with_fallback_preserves_precedence_and_cross_recursion() {
        let mut shared = MacroRegistry::new();
        shared.insert(
            MacroDef::parse(
                "emit_item".to_owned(),
                "macro_rules! emit_item { ($n:ident) => { pub fn $n() -> i32 { 1 } }; }",
                "ws".to_owned(),
                true,
            )
            .unwrap(),
        );
        shared.insert(
            MacroDef::parse(
                "shared_wrapper".to_owned(),
                "macro_rules! shared_wrapper { ($n:ident) => { local_helper!($n); }; }",
                "ws".to_owned(),
                true,
            )
            .unwrap(),
        );

        let mut local = MacroRegistry::new();
        // Local shadows `emit_item` when invoked with `local $n:ident`, otherwise falls back to `shared`.
        local.insert(
            MacroDef::parse(
                "emit_item".to_owned(),
                "macro_rules! emit_item { (local $n:ident) => { pub fn $n() -> i32 { 2 } }; }",
                "crate".to_owned(),
                false,
            )
            .unwrap(),
        );
        local.insert(
            MacroDef::parse(
                "local_helper".to_owned(),
                "macro_rules! local_helper { ($n:ident) => { emit_item!($n); }; }",
                "crate".to_owned(),
                false,
            )
            .unwrap(),
        );

        // Local override wins when matched.
        let ov = local
            .expand_invocation_with_fallback(Some(&shared), "emit_item", "local foo")
            .unwrap();
        assert!(ov.contains("pub fn foo") && ov.contains("2"), "got: {ov}");

        // Falls through to shared when local arm does not match.
        let fb = local
            .expand_invocation_with_fallback(Some(&shared), "emit_item", "bar")
            .unwrap();
        assert!(fb.contains("pub fn bar") && fb.contains("1"), "got: {fb}");

        // Shared -> local -> shared recursive expansion works seamlessly without cloning shared.
        let cross = local
            .expand_invocation_with_fallback(Some(&shared), "shared_wrapper", "baz")
            .unwrap();
        assert!(
            cross.contains("pub fn baz") && cross.contains("1"),
            "got: {cross}"
        );

        // With `fallback = None` (external/sysroot crate isolation), workspace exports are invisible.
        assert!(
            local
                .expand_invocation_with_fallback(None, "shared_wrapper", "baz")
                .is_none()
        );
    }

    #[test]
    fn cfg_select_expands_mutually_exclusive_arms_and_wildcard_fallback() {
        let src = r#"
            unix => {
                pub mod unix;
            }
            windows => {
                pub mod windows;
            }
            _ => {
                pub mod fallback;
            }
        "#;
        let expanded = expand_cfg_select(src).expect("expand cfg_select!");
        assert!(
            expanded.contains("#[cfg(unix)]") && expanded.contains("pub mod unix;"),
            "got: {expanded}"
        );
        assert!(
            expanded.contains("#[cfg(all(not(unix), windows))]")
                && expanded.contains("pub mod windows;"),
            "got: {expanded}"
        );
        assert!(
            expanded.contains("#[cfg(all(not(unix), not(windows)))]")
                && expanded.contains("pub mod fallback;"),
            "got: {expanded}"
        );

        let reg = MacroRegistry::new();
        let via_reg = reg
            .expand_invocation_with_fallback(None, "cfg_select", src)
            .expect("registry dispatches cfg_select!");
        assert!(via_reg.contains("pub mod unix;"), "got: {via_reg}");
    }

    #[test]
    fn macro_rules_preserves_unbound_metavar_in_nested_macro_and_pin_project() {
        // Reproduces `serde_core::crate_root!()` / `serde::crate_root!()` where an outer
        // zero-arg macro emits a nested `macro_rules! tri { ($expr:expr) => { match $expr { ... } }; }`
        // alongside `pub mod de;`. Unbound `$expr` must pass through literally.
        let def = MacroDef::parse(
            "crate_root".to_owned(),
            r#"
            macro_rules! crate_root {
                () => {
                    macro_rules! tri {
                        ($expr:expr) => {
                            match $expr {
                                Ok(val) => val,
                                Err(err) => return Err(err),
                            }
                        };
                    }
                    pub mod de;
                    pub mod ser;
                };
            }
            "#,
            "crate".to_owned(),
            true,
        )
        .expect("parse crate_root!");

        let expanded = def.expand_str("").expect("expand crate_root!()");
        assert!(
            expanded.contains("$expr"),
            "unbound nested metavar `$expr` must be preserved literally: {expanded}"
        );
        assert!(
            expanded.contains("pub mod de;"),
            "subsequent module decls must survive nested macro_rules!: {expanded}"
        );
        assert!(
            expanded.contains("pub mod ser;"),
            "expected pub mod ser: {expanded}"
        );

        // Built-in `pin_project!` / `pin_project_lite::pin_project!` expansion.
        let reg = MacroRegistry::new();
        let pp = reg
            .expand_invocation_with_fallback(
                None,
                "pin_project_lite::pin_project",
                r#"
                pub struct ReadFut<'a, R: ?Sized> {
                    #[pin]
                    reader: &'a mut R,
                    buf: &'a mut [u8],
                }
                "#,
            )
            .expect("registry dispatches pin_project!");
        assert!(pp.contains("pub struct ReadFut"), "got: {pp}");
        assert!(
            pp.contains("reader") && pp.contains("buf"),
            "fields must be preserved: {pp}"
        );
        assert!(
            pp.contains("pub fn project<'__pin>(self: ::core::pin::Pin<&'__pin mut Self>) -> __PinProj_ReadFut<'__pin, 'a, R>"),
            "synthesized project() method missing: {pp}"
        );
        assert!(
            pp.contains("pub reader: ::core::pin::Pin<&'__pin mut &'a mut R>")
                && pp.contains("pub buf: &'__pin mut &'a mut[u8]"),
            "projected field types missing: {pp}"
        );

        let pp_enum = reg
            .expand_invocation_with_fallback(
                None,
                "pin_project",
                r#"
                #[project = EitherProj]
                #[project_replace = EitherProjReplace]
                pub enum Either<A, B = ()> where A: Clone {
                    Left { #[pin] fut: A, meta: usize },
                    Right(#[pin] B),
                    Done,
                }
                "#,
            )
            .expect("enum pin_project!");
        assert!(
            pp_enum.contains("pub enum EitherProj<'__pin, A, B> where A:Clone")
                && pp_enum.contains("Left { fut: ::core::pin::Pin<&'__pin mut A>, meta: &'__pin mut usize, }")
                && pp_enum.contains("Right(::core::pin::Pin<&'__pin mut B>)")
                && pp_enum.contains("pub enum EitherProjReplace<A, B> where A:Clone")
                && pp_enum.contains("pub fn project_replace(self: ::core::pin::Pin<&mut Self>, _replacement: Self) -> EitherProjReplace<A, B>"),
            "enum projection synthesis mismatch: {pp_enum}"
        );
        // Without `#[project_ref = ...]`, do NOT fabricate a `project_ref()` returning a `&mut` projected struct.
        assert!(
            !pp_enum.contains("fn project_ref"),
            "must not emit mutable project_ref without #[project_ref = ...]: {pp_enum}"
        );

        // Generics with `Fn(...) -> R` return arrows, lifetime bounds `'a: 'b`, HRTBs, and `#[project_ref = ...]`.
        let pp_fn_bound = synthesize_pin_project_defs(
            r#"
            #[project = MapProj]
            #[project_ref = MapProjRef]
            pub struct Map<'a: 'b, 'b, F: FnOnce(&'a u8, usize) -> Result<T, ()>, T = ()>
            where
                for<'x> T: Clone,
            {
                #[pin]
                fut: F,
                #[cfg(feature = "extra")]
                item: &'b T,
            }
            "#,
        )
        .expect("synthesize Fn-bound pin_project");
        assert!(
            pp_fn_bound.contains(
                "pub struct MapProj<'__pin, 'a: 'b, 'b, F:FnOnce(&'a u8, usize) -> Result<T,()>, T>"
            ),
            "FnOnce -> arrow corrupted generics: {pp_fn_bound}"
        );
        assert!(
            pp_fn_bound.contains("pub struct MapProjRef<'__pin")
                && pp_fn_bound.contains("pub fut: ::core::pin::Pin<&'__pin F>")
                && pp_fn_bound.contains("pub fn project_ref<'__pin>(self: ::core::pin::Pin<&'__pin Self>) -> MapProjRef<'__pin, 'a, 'b, F, T>"),
            "immutable #[project_ref = ...] synthesis mismatch: {pp_fn_bound}"
        );
        assert!(
            pp_fn_bound.contains("#[cfg(feature = \"extra\")]")
                || pp_fn_bound.contains("#[cfg(feature=\"extra\")]"),
            "#[cfg] must propagate onto projected fields: {pp_fn_bound}"
        );
    }

    #[test]
    fn large_macro_output_over_128kb_and_cfg_propagated_nested_expansion() {
        // 1. General large macro expansion (>128 KiB output, matching Rust 1.100+ `core::num::uint_impl!`
        //    and `int_impl!` which expand to ~152-156 KiB including desugared doc attributes).
        let mut big_body = String::from("macro_rules! big_int_impl { ($SelfT:ty) => {\n");
        for i in 0..360 {
            big_body.push_str(&format!(
                "/// Detailed documentation line A for method_{i} explaining overflow semantics and examples.\n\
                 /// Detailed documentation line B for method_{i} explaining constant evaluation details.\n\
                 /// Detailed documentation line C for method_{i} showing usage with `$SelfT` values.\n\
                 #[doc = concat!(\"assert_eq!(1_\", stringify!($SelfT), \".method_{i}(1), 2);\")]\n\
                 #[inline(always)]\n\
                 pub const fn method_{i}(self, rhs: $SelfT) -> $SelfT {{ self + rhs }}\n"
            ));
        }
        big_body.push_str(
            "pub const fn saturating_add(self, rhs: Self) -> Self { self }\n\
             pub const fn to_le_bytes(self) -> [u8; 4] { [0; 4] }\n\
             }; }",
        );
        let big_def = MacroDef::parse(
            "big_int_impl".to_owned(),
            &big_body,
            "crate".to_owned(),
            false,
        )
        .expect("parse large macro_rules!");
        let expanded = big_def
            .expand_str("u32")
            .expect("large macro (>128 KiB) must expand cleanly");
        assert!(
            expanded.len() > 128 * 1024,
            "test fixture should exercise >128 KiB output, got {} bytes",
            expanded.len()
        );
        assert!(expanded.contains("pub const fn saturating_add"));
        assert!(expanded.contains("pub const fn to_le_bytes"));

        // 2. Nested multi-item macro guarded by `#[cfg(...)]` (matching Rust 1.100+
        //    `core::sync::atomic::atomic_int_ptr_sized!` -> `atomic_int!`): the `#[cfg(...)]`
        //    attribute must propagate onto EVERY expanded top-level item, not just the first.
        let mut reg = MacroRegistry::new();
        reg.insert(
            MacroDef::parse(
                "inner_atomic".to_owned(),
                r#"
                macro_rules! inner_atomic {
                    ($int_ty:ident $atom_ty:ident) => {
                        pub type $atom_ty = Atomic<$int_ty>;
                        impl $atom_ty {
                            pub const fn new(v: $int_ty) -> Self { todo!() }
                            pub const fn fetch_add(&self, v: $int_ty) -> $int_ty { todo!() }
                        }
                    };
                }
                "#,
                "crate".to_owned(),
                false,
            )
            .unwrap(),
        );
        reg.insert(
            MacroDef::parse(
                "outer_ptr_sized".to_owned(),
                r#"
                macro_rules! outer_ptr_sized {
                    ($($width:literal)*) => { $(
                        #[cfg(target_pointer_width = $width)]
                        inner_atomic! { usize AtomicUsize }
                    )* };
                }
                "#,
                "crate".to_owned(),
                false,
            )
            .unwrap(),
        );
        let nested = reg
            .expand_invocation("outer_ptr_sized", r#""16" "32" "64""#)
            .expect("expand cfg-guarded nested multi-item macro");
        assert!(
            nested.contains(r#"#[cfg(target_pointer_width = "64")]"#)
                && nested.contains("pub type AtomicUsize")
                && nested.contains("impl AtomicUsize"),
            "got: {nested}"
        );
        // Each of the 3 pointer widths emits 2 top-level items (`pub type` + `impl`), so `#[cfg]`
        // must appear 6 times (propagated to both items per branch).
        assert_eq!(
            nested.matches("#[cfg(target_pointer_width =").count(),
            6,
            "expected #[cfg] propagated to both pub type and impl for all 3 widths: {nested}"
        );

        // 3. Space-separated `$($t:ty)*` repetitions (matching `core::ops::arith::add_impl!`,
        //    `core::ops::bit::bitand_impl!`, `core::convert::num::impl_from_bool!`), plus complex
        //    types (`&'a mut Vec<u8>`, `for<'a> extern "C" fn(&'a u8) -> *const u8`, `dyn Display + 'static`).
        let space_ty = MacroDef::parse(
            "add_impl".to_owned(),
            r#"
            macro_rules! add_impl {
                ($($t:ty)*) => { $(
                    impl Add for $t {
                        type Output = $t;
                        fn add(self, other: $t) -> $t { self }
                    }
                )* };
            }
            "#,
            "crate".to_owned(),
            false,
        )
        .unwrap();
        let add_exp = space_ty
            .expand_str("usize u8 u16 u32 u64 i32")
            .expect("expand space-separated :ty list");
        for ty in ["usize", "u8", "u16", "u32", "u64", "i32"] {
            assert!(
                add_exp.contains(&format!("impl Add for {ty}")),
                "missing `impl Add for {ty}` in: {add_exp}"
            );
        }

        let complex_ty = MacroDef::parse(
            "pair_ty".to_owned(),
            r#"
            macro_rules! pair_ty {
                ($a:ty ; $b:ty ; $c:ty) => {
                    type A = $a;
                    type B = $b;
                    type C = $c;
                };
            }
            "#,
            "crate".to_owned(),
            false,
        )
        .unwrap();
        let complex_exp = complex_ty
            .expand_str(
                r#"&'a mut Vec<Option<u8>> ; for<'a> unsafe extern "C" fn(&'a u8) -> *const u8 ; dyn std::fmt::Display + 'static"#,
            )
            .expect("expand complex :ty args");
        assert!(
            complex_exp.contains("Vec<Option<u8>>")
                && complex_exp.contains("fn(&'a u8) ->")
                && complex_exp.contains("*const u8")
                && complex_exp.contains("Display + 'static"),
            "got: {complex_exp}"
        );
    }

    #[test]
    fn macro_rules_multi_token_joint_punct_separators() {
        // Exact pattern from `serde_core::de::declare_error_trait!` & `serde_core::ser::declare_error_trait!`:
        // `$(+ $($supertrait:ident)::+)*` uses `::` (2 joint `:` tokens) as the repetition separator.
        let decl_err = MacroDef::parse(
            "declare_error_trait".to_owned(),
            r#"
            macro_rules! declare_error_trait {
                (Error: Sized $(+ $($supertrait:ident)::+)*) => {
                    pub trait Error: Sized $(+ $($supertrait)::+)* {
                        fn custom<T>(msg: T) -> Self;
                    }
                };
            }
            "#,
            "crate".to_owned(),
            false,
        )
        .expect("parse declare_error_trait!");

        let exp_std = decl_err
            .expand_str("Error: Sized + StdError")
            .expect("expand single supertrait");
        assert!(
            exp_std.contains("pub trait Error:Sized + StdError")
                && exp_std.contains("fn custom<T>(msg:T) -> Self"),
            "unexpected std Error expansion: {exp_std}"
        );

        let exp_nostd = decl_err
            .expand_str("Error: Sized + core::fmt::Debug + core::fmt::Display")
            .expect("expand multi-segment :: supertraits");
        assert!(
            exp_nostd.contains("pub trait Error:Sized + core::fmt::Debug + core::fmt::Display"),
            "unexpected multi-segment :: expansion: {exp_nostd}"
        );

        // 2-char (`=>`, `->`) and 3-char (`..=`) joint punctuation separators.
        let range_mac = MacroDef::parse(
            "range_mac".to_owned(),
            r#"
            macro_rules! range_mac {
                ($($x:ident)..=+) => {
                    pub const RANGES: &str = stringify!($($x)..=+);
                };
            }
            "#,
            "crate".to_owned(),
            false,
        )
        .expect("parse range_mac!");
        let exp_range = range_mac
            .expand_str("a..=b..=c")
            .expect("expand ..= separator");
        assert!(
            exp_range.contains("a..= b..= c") || exp_range.contains("a..=b..=c"),
            "unexpected ..= expansion: {exp_range}"
        );
    }

    #[test]
    fn expand_pin_project_strips_outer_braces_so_items_parse_at_top_level() {
        let args_with_braces = r#"{
            /// Buffered writer.
            pub struct BufWriter<W> {
                #[pin]
                inner: W,
                buf: Vec<u8>,
            }
        }"#;
        let expanded = expand_pin_project(args_with_braces).expect("expand pin_project");
        assert!(
            !expanded.trim_start().starts_with('{'),
            "expand_pin_project must strip outer `{{ ... }}` so struct parses at top level, got:\n{expanded}"
        );
        assert!(
            expanded.contains("pub struct BufWriter<W>") && expanded.contains("fn project"),
            "expected original struct + synthesized `project` method, got:\n{expanded}"
        );
    }

    #[test]
    fn expand_invocation_in_file_prefers_same_file_macro_over_sibling_shadow() {
        let ser_mac = MacroDef::parse(
            "declare_error_trait".to_owned(),
            r#"
            macro_rules! declare_error_trait {
                (Error: Sized $(+ $($supertrait:ident)::+)*) => {
                    pub trait Error: Sized $(+ $($supertrait)::+)* {
                        fn custom<T>(msg: T) -> Self;
                    }
                };
            }
            "#,
            "crate".to_owned(),
            false,
        )
        .expect("ser macro")
        .with_source_file(1);

        let de_mac = MacroDef::parse(
            "declare_error_trait".to_owned(),
            r#"
            macro_rules! declare_error_trait {
                (Error: Sized $(+ $($supertrait:ident)::+)*) => {
                    pub trait Error: Sized $(+ $($supertrait)::+)* {
                        fn custom<T>(msg: T) -> Self;
                        fn missing_field(field: &'static str) -> Self;
                    }
                };
            }
            "#,
            "crate".to_owned(),
            false,
        )
        .expect("de macro")
        .with_source_file(2);

        // Register `de` first and `ser` second so reverse insertion order would pick `ser`
        // unless file-scoped precedence checks `caller_file_idx` first!
        let mut reg = MacroRegistry::new();
        reg.insert(de_mac);
        reg.insert(ser_mac);

        let de_out = reg
            .expand_invocation_in_file(None, Some(2), "declare_error_trait", "Error: Sized")
            .expect("de expansion");
        assert!(
            de_out.contains("fn missing_field"),
            "file 2 must expand using file 2's macro, got:\n{de_out}"
        );

        let ser_out = reg
            .expand_invocation_in_file(None, Some(1), "declare_error_trait", "Error: Sized")
            .expect("ser expansion");
        assert!(
            !ser_out.contains("fn missing_field") && ser_out.contains("fn custom"),
            "file 1 must expand using file 1's macro, got:\n{ser_out}"
        );
    }

    #[test]
    fn ty_fragment_handles_fn_ptr_arrow_inside_angles_and_cross_crate_macro_alias() {
        let opaque = MacroDef::parse(
            "opaque_future".to_owned(),
            r#"
            macro_rules! opaque_future {
                ($(#[$m:meta])* pub type $name:ident<$($param:ident),+> = $actual:ty;) => {
                    pin_project_lite::pin_project! {
                        $(#[$m])*
                        pub struct $name<$($param),+> {
                            #[pin]
                            inner: $actual,
                        }
                    }
                    impl<$($param),+> $name<$($param),+> {
                        pub(crate) fn new(inner: $actual) -> Self { Self { inner } }
                    }
                };
            }
            "#,
            "crate".to_owned(),
            false,
        )
        .expect("parse opaque_future");
        let mut reg = MacroRegistry::new();
        reg.insert(opaque);

        let out = reg
            .expand_invocation(
                "opaque_future",
                r#"
                /// Response future.
                pub type ResponseFuture<F, E> = futures_util::future::MapErr<F, fn(E) -> crate::BoxError>;
                "#,
            )
            .expect("opaque_future with fn(E) -> BoxError inside <...> must expand");
        assert!(
            out.contains("pub struct ResponseFuture<F, E>") && out.contains("fn new("),
            "expected expanded ResponseFuture struct + new(), got:\n{out}"
        );

        // Cross-crate `use axum_core::__define_rejection as define_rejection;` alias via fallback.
        let mut ws_exported = MacroRegistry::new();
        let def_rej = MacroDef::parse(
            "__define_rejection".to_owned(),
            r#"
            macro_rules! __define_rejection {
                (pub struct $name:ident;) => {
                    pub struct $name;
                    impl $name { pub fn status(&self) -> u16 { 500 } }
                };
            }
            "#,
            "axum_core".to_owned(),
            true,
        )
        .expect("parse __define_rejection");
        ws_exported.insert(def_rej);

        let mut local_reg = MacroRegistry::new();
        assert!(local_reg.insert_alias_with_fallback(
            "define_rejection".to_owned(),
            "__define_rejection",
            Some(&ws_exported),
        ));
        let rej_out = local_reg
            .expand_invocation_with_fallback(
                Some(&ws_exported),
                "define_rejection",
                "pub struct MissingExtension;",
            )
            .expect("cross-crate aliased macro must expand");
        assert!(
            rej_out.contains("pub struct MissingExtension") && rej_out.contains("fn status"),
            "expected MissingExtension expansion, got:\n{rej_out}"
        );
    }

    #[test]
    fn large_standard_headers_table_and_pin_project_attr_synthesis() {
        let def = MacroDef::parse(
            "standard_headers".to_owned(),
            r#"
            macro_rules! standard_headers {
                (
                    $(
                        $(#[$docs:meta])*
                        ($konst:ident, $upcase:ident, $name_bytes:literal);
                    )+
                ) => {
                    enum StandardHeader {
                        $( $konst, )+
                    }
                    $(
                        $(#[$docs])*
                        pub const $upcase: HeaderName = HeaderName {
                            inner: Repr::Standard(StandardHeader::$konst),
                        };
                    )+
                };
            }
            "#,
            "crate".to_owned(),
            false,
        )
        .expect("parse standard_headers!");

        // Simulate `http`'s ~73 KiB `standard_headers!` table (100 entries with 15-line /// docs).
        let mut args = String::new();
        for i in 0..100 {
            for l in 0..15 {
                args.push_str(&format!(
                    "/// Standard HTTP header documentation line {l} for entry {i} with extra padding text.\n"
                ));
            }
            args.push_str(&format!("(Header{i}, HEADER_{i}, b\"x-header-{i}\");\n"));
        }
        assert!(args.len() > 70_000, "args len = {}", args.len());
        let expanded = def
            .expand_str(&args)
            .expect("75 KiB standard_headers! must expand cleanly");
        assert!(
            expanded.contains("pub const HEADER_99:HeaderName")
                || expanded.contains("pub const HEADER_99: HeaderName"),
            "expected HEADER_99 in expansion (len={})",
            expanded.len()
        );

        // Pure-static `#[pin_project]` attribute synthesis (struct + enum + project/project_ref).
        let struct_src = r#"
            #[pin_project]
            pub struct ResponseFuture<F> {
                #[pin]
                pub inner: F,
                count: usize,
            }
        "#;
        let synth = synthesize_pin_project_attr_defs(None, struct_src)
            .expect("synthesize default #[pin_project] struct");
        assert!(synth.contains("pub fn project<'__pin>"), "got:\n{synth}");
        assert!(
            synth.contains("pub fn project_ref<'__pin>"),
            "got:\n{synth}"
        );
        assert!(
            synth.contains("pub inner: ::core::pin::Pin<&'__pin mut F>"),
            "got:\n{synth}"
        );
        assert!(synth.contains("count: &'__pin mut usize"), "got:\n{synth}");

        let enum_src = r#"
            #[pin_project(project = CaseProj, project_ref = CaseProjRef)]
            pub enum Case<A, B> {
                First(#[pin] A),
                Second { #[pin] body: B, flag: bool },
            }
        "#;
        let enum_synth = synthesize_pin_project_attr_defs(
            Some("project = CaseProj, project_ref = CaseProjRef"),
            enum_src,
        )
        .expect("synthesize #[pin_project(project = CaseProj, ...)] enum");
        assert!(
            enum_synth.contains("pub enum CaseProj<'__pin"),
            "got:\n{enum_synth}"
        );
        assert!(
            enum_synth.contains("pub enum CaseProjRef<'__pin"),
            "got:\n{enum_synth}"
        );
        assert!(
            enum_synth.contains("pub fn project<'__pin>"),
            "got:\n{enum_synth}"
        );
        assert!(
            enum_synth.contains("pub fn project_ref<'__pin>"),
            "got:\n{enum_synth}"
        );
    }

    #[test]
    fn thread_local_task_local_and_decl_derive_expanders() {
        let reg = MacroRegistry::new();

        let tl = reg
            .expand_invocation_with_fallback(
                None,
                "std::thread_local",
                "{ #[allow(dead_code)] pub(crate) static CACHED: RefCell<u32> = const { RefCell::new(0) }; static OTHER: bool = false; }",
            )
            .expect("expand thread_local!");
        assert!(
            tl.contains("pub(crate) static CACHED: ::std::thread::LocalKey<RefCell<u32>>")
                || tl
                    .contains("pub(crate) static CACHED: ::std::thread::LocalKey<RefCell < u32 >>"),
            "got:\n{tl}"
        );
        assert!(
            tl.contains("static OTHER: ::std::thread::LocalKey<bool>"),
            "got:\n{tl}"
        );

        // Parenthesized `thread_local!(...)` (used by `hyper::common::date`) and `->` inside
        // generic angle brackets (`Fn(u32) -> bool`).
        let tl_paren = reg
            .expand_invocation_with_fallback(
                None,
                "thread_local",
                "(static CACHED: RefCell<Box<dyn Fn(u32) -> bool>> = RefCell::new(Box::new(|_| true));)",
            )
            .expect("expand parenthesized thread_local!");
        assert!(
            tl_paren.contains("static CACHED: ::std::thread::LocalKey<"),
            "got:\n{tl_paren}"
        );
        assert!(
            tl_paren.contains("Fn") && tl_paren.contains("bool"),
            "got:\n{tl_paren}"
        );

        let task_l = reg
            .expand_invocation_with_fallback(
                None,
                "tokio::task_local",
                "{ pub(crate) static NUM_LOCKED: AtomicUsize; static REQ_ID: u32; }",
            )
            .expect("expand task_local!");
        assert!(
            task_l.contains("pub(crate) static NUM_LOCKED: ::tokio::task::LocalKey<AtomicUsize>"),
            "got:\n{task_l}"
        );
        assert!(
            task_l.contains("static REQ_ID: ::tokio::task::LocalKey<u32>"),
            "got:\n{task_l}"
        );
        // `task_local!` rejects `=` initializers so it never hijacks custom macros with `=`.
        assert!(expand_task_local("{ static X: u32 = 1; }").is_none());

        let dd = reg
            .expand_invocation_with_fallback(
                None,
                "synstructure::decl_derive",
                "([ GenericTypeVisitable, attributes(generic_type_visitable) ] => #[doc = \"Derive doc\"] generic_type_visitable_derive)",
            )
            .expect("expand decl_derive!");
        assert!(
            dd.contains("#[proc_macro_derive(GenericTypeVisitable)]"),
            "got:\n{dd}"
        );
        assert!(dd.contains("pub fn GenericTypeVisitable("), "got:\n{dd}");
        assert!(dd.contains("Derive doc"), "got:\n{dd}");
    }
}
