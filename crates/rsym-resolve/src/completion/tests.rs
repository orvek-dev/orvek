//! Unit tests for completion trigger, context, snippet, filter, and ranking helpers.

use rsym_store::DefKind;

use super::{
    filter_active_fn_sig_params, find_module_use_insert_line, has_existing_call_suffix,
    is_std_prelude_def, match_candidate_rank, match_dot_member_rank, prefix_matches,
};

#[test]
fn prefix_matches_ascii_case_insensitive_and_utf8_safe() {
    assert!(prefix_matches("ArgMatches", ""));
    assert!(prefix_matches("ArgMatches", "Arg"));
    assert!(prefix_matches("ArgMatches", "argm"));
    assert!(prefix_matches("arg_matches", "ARG_"));
    assert!(!prefix_matches("Arg", "ArgMatches"));
    assert!(!prefix_matches("foo_bar", "baz"));
    // Non-ASCII UTF-8 bytes remain exact while ASCII letters fold case.
    assert!(prefix_matches("αBeta", "αb"));
    assert!(prefix_matches("Fooα", "fooα"));
    assert!(!prefix_matches("αBeta", "β"));
}

#[test]
fn match_candidate_rank_orders_exact_prefix_initials_and_subsequence() {
    assert_eq!(
        match_candidate_rank("haystack_builder", "haystack_builder"),
        Some(0)
    );
    assert_eq!(match_candidate_rank("haystack_builder", "hay"), Some(1));
    assert_eq!(match_candidate_rank("haystack_builder", "HAY"), Some(2));
    assert_eq!(match_candidate_rank("haystack_builder", "hb"), Some(3));
    assert_eq!(match_candidate_rank("WalkState", "ws"), Some(3));
    assert_eq!(match_candidate_rank("haystack_builder", "hsb"), Some(4));
    // Single char fuzzy disabled; mismatched first char rejected in O(1).
    assert_eq!(match_candidate_rank("haystack_builder", "sb"), None);
    assert_eq!(
        match_candidate_rank("haystack_builder", "nonexistent_method_xyz"),
        None
    );
    // Dot-member bounded non-leading subsequence requires >= 3 ASCII chars.
    assert_eq!(match_dot_member_rank("haystack_builder", "ystb"), Some(5));
    assert_eq!(match_dot_member_rank("haystack_builder", "sb"), None);
    assert_eq!(
        match_dot_member_rank("haystack_builder", "nonexistent_method_xyz"),
        None
    );
}

#[test]
fn filter_active_fn_sig_params_handles_nested_and_multi_cfg_attr() {
    let eval = |expr: &str| match expr.trim() {
        "unix" | "all()" => true,
        "windows" | "any()" => false,
        _ => true,
    };
    let sig = concat!(
        "fn search_parallel(",
        "#[cfg_attr(unix, cfg(windows))] win_nested: bool, ",
        "#[cfg_attr(unix, cfg_attr(unix, cfg(windows)))] double_nested: bool, ",
        "#[cfg_attr(unix, allow(unused), cfg(windows))] multi_attr: bool, ",
        "#[cfg_attr(windows, cfg(windows))] inactive_outer: u8, ",
        "#[cfg_attr(unix, cfg(unix))] active_nested: u16, ",
        "args: &HiArgs, mode: SearchMode) -> bool",
    );
    let filtered = filter_active_fn_sig_params(sig, &eval).expect("cfg-filtered sig");
    assert_eq!(
        filtered,
        "fn search_parallel(inactive_outer: u8, active_nested: u16, args: &HiArgs, mode: SearchMode) -> bool"
    );
    // Zero-alloc fast path when `cfg` is absent.
    assert!(filter_active_fn_sig_params("fn plain(a: u32, b: u32)", &eval).is_none());
}

#[test]
fn std_prelude_identity_excludes_display_debug_and_non_sysroot_types() {
    assert!(is_std_prelude_def("core", DefKind::Enum, "Option", 2018));
    assert!(is_std_prelude_def("alloc", DefKind::Struct, "Vec", 2021));
    assert!(is_std_prelude_def("core", DefKind::Trait, "Clone", 2018));
    // Display and Debug are NOT in any Rust edition prelude (require explicit import).
    for ed in [2015u16, 2018, 2021, 2024] {
        assert!(!is_std_prelude_def("core", DefKind::Trait, "Display", ed));
        assert!(!is_std_prelude_def("std", DefKind::Trait, "Display", ed));
        assert!(!is_std_prelude_def("core", DefKind::Trait, "Debug", ed));
    }
    // Rust 2021 prelude additions: TryFrom, TryInto, FromIterator.
    for name in ["TryFrom", "TryInto", "FromIterator"] {
        assert!(!is_std_prelude_def("core", DefKind::Trait, name, 2015));
        assert!(!is_std_prelude_def("core", DefKind::Trait, name, 2018));
        assert!(is_std_prelude_def("core", DefKind::Trait, name, 2021));
        assert!(is_std_prelude_def("std", DefKind::Trait, name, 2024));
    }
    // Rust 2024 prelude additions: Future, IntoFuture.
    for name in ["Future", "IntoFuture"] {
        assert!(!is_std_prelude_def("core", DefKind::Trait, name, 2018));
        assert!(!is_std_prelude_def("core", DefKind::Trait, name, 2021));
        assert!(!is_std_prelude_def("std", DefKind::Trait, name, 2021));
        assert!(is_std_prelude_def("core", DefKind::Trait, name, 2024));
        assert!(is_std_prelude_def("std", DefKind::Trait, name, 2024));
    }
    // Non-sysroot crates with colliding names are NEVER prelude items.
    assert!(!is_std_prelude_def(
        "anyhow",
        DefKind::TypeAlias,
        "Result",
        2024
    ));
    assert!(!is_std_prelude_def(
        "my_crate",
        DefKind::Struct,
        "Box",
        2024
    ));
    assert!(!is_std_prelude_def("core", DefKind::Struct, "Clone", 2024));
    assert!(!is_std_prelude_def(
        "my_crate",
        DefKind::Trait,
        "Future",
        2024
    ));
}

#[test]
fn find_module_use_insert_line_respects_doc_comments_and_attrs() {
    let src = "/*!\nHeader doc\n*/\n\nuse std::io;\n\nuse crate::flags::HiArgs;\n\n#[macro_use]\nmod messages;\n";
    assert_eq!(find_module_use_insert_line(src), Some(7));

    let no_uses = "#![allow(dead_code)]\n\n#[cfg(unix)]\nfn main() {}\n";
    assert_eq!(find_module_use_insert_line(no_uses), Some(2));
}

#[test]
fn has_existing_call_suffix_handles_parens_turbofish_and_comparison() {
    let at = |s: &str, marker: &str| s.find(marker).unwrap() as u32;
    assert!(!has_existing_call_suffix("obj.met", 7));
    assert!(has_existing_call_suffix("obj.met()", at("obj.met()", "(")));
    assert!(has_existing_call_suffix(
        "obj.met::<T>()",
        at("obj.met::<T>()", "::")
    ));
    assert!(has_existing_call_suffix(
        "obj.col::<Vec<_>>()",
        at("obj.col::<Vec<_>>()", "::")
    ));
    assert!(has_existing_call_suffix(
        "obj.met::<Result<T, E>>()",
        at("obj.met::<Result<T, E>>()", "::")
    ));
    assert!(has_existing_call_suffix(
        "obj.method::<T>()",
        at("obj.method::<T>()", "hod")
    ));
    assert!(has_existing_call_suffix(
        "obj.col\n    ::<Vec<_>>()",
        at("obj.col\n    ::<Vec<_>>()", "\n")
    ));
    assert!(has_existing_call_suffix(
        "obj.col :: <Vec<_>>()",
        at("obj.col :: <Vec<_>>()", " ::")
    ));
    // Comparison operator `<` must NOT be confused with turbofish.
    assert!(!has_existing_call_suffix(
        "obj.met < value",
        at("obj.met < value", " <")
    ));
    // In Rust (no automatic semicolon insertion), a `(` on the next line without an
    // intervening `;` is syntactically a call argument list at any indentation.
    assert!(has_existing_call_suffix(
        "obj.met\n()",
        at("obj.met\n()", "\n")
    ));
    assert!(has_existing_call_suffix(
        "fn f() {\n    iter.col\n    ()\n}\n",
        at("fn f() {\n    iter.col\n    ()\n}\n", "\n    ()")
    ));
    assert!(has_existing_call_suffix(
        "fn f() {\n    /* 🧩 */ x.le\n()\n}\n",
        at("fn f() {\n    /* 🧩 */ x.le\n()\n}\n", "\n()")
    ));
    // Block comment (including nested block comment) or line comment before turbofish!
    assert!(has_existing_call_suffix(
        "iter.col /* keep */ ::<Vec<_>>()",
        at("iter.col /* keep */ ::<Vec<_>>()", " /*")
    ));
    assert!(has_existing_call_suffix(
        "iter.col /* outer /* inner */ */ ::<Vec<_>>()",
        at("iter.col /* outer /* inner */ */ ::<Vec<_>>()", " /*")
    ));
    assert!(has_existing_call_suffix(
        "iter.col // note\n    ::<Vec<_>>()",
        at("iter.col // note\n    ::<Vec<_>>()", " //")
    ));

    // Record variant brace detection skips comments and rejects statement blocks.
    let s_rec = "Error::WithDe { depth, err }";
    assert!(super::detect_existing_suffix(s_rec, at(s_rec, " {")).has_record_brace);
    let s_rec_cmt = "Error::WithDe /* keep */ { depth, err }";
    assert!(super::detect_existing_suffix(s_rec_cmt, at(s_rec_cmt, " /*")).has_record_brace);
    let s_stmt = "if cond { let x = 1; }";
    assert!(!super::detect_existing_suffix(s_stmt, at(s_stmt, " {")).has_record_brace);

    // Multiline indented call parens and record braces (LF + CRLF + comments)
    let s_ml_call = "fn f() {\n    iter.col\n        ()\n}\n";
    assert!(
        super::detect_existing_suffix(s_ml_call, at(s_ml_call, "\n        ()"))
            .has_call_or_turbofish
    );
    let s_crlf_call = "fn f() {\r\n    iter.col\r\n        ()\r\n}\r\n";
    assert!(
        super::detect_existing_suffix(s_crlf_call, at(s_crlf_call, "\r\n        ()"))
            .has_call_or_turbofish
    );
    let s_cmt_call = "iter.col /* keep */ ()";
    assert!(super::detect_existing_suffix(s_cmt_call, at(s_cmt_call, " /*")).has_call_or_turbofish);
    let s_ml_cmt_call = "iter.col /* line1\n line2 */ ()";
    assert!(
        super::detect_existing_suffix(s_ml_cmt_call, at(s_ml_cmt_call, " /*"))
            .has_call_or_turbofish
    );
    let s_ml_rec = "fn f() {\n    Error::WithDe\n        { depth, err }\n}\n";
    assert!(super::detect_existing_suffix(s_ml_rec, at(s_ml_rec, "\n        {")).has_record_brace);
    let s_crlf_rec = "fn f() {\r\n    Error::WithDe\r\n        { depth: 1, err }\r\n}\r\n";
    assert!(
        super::detect_existing_suffix(s_crlf_rec, at(s_crlf_rec, "\r\n        {")).has_record_brace
    );

    // Counterexamples: semicolon ends statement before next-line closure call or block.
    let s_semi = "fn f() {\n    iter.col;\n        ()\n}\n";
    assert!(!super::detect_existing_suffix(s_semi, at(s_semi, ";")).has_call_or_turbofish);
    let s_semi_closure = "fn f(s: &str) {\n    let _ = s.le;\n    (|| {})();\n}\n";
    assert!(
        !super::detect_existing_suffix(s_semi_closure, at(s_semi_closure, ";"))
            .has_call_or_turbofish
    );
    let s_semi_block = "fn f(s: &str) {\n    let _ = s.le;\n    {\n        let _ = s;\n    }\n}\n";
    assert!(!super::detect_existing_suffix(s_semi_block, at(s_semi_block, ";")).has_record_brace);
    let s_block_call = "fn f() {\n    Error::WithDe\n        { do_work() }\n}\n";
    assert!(
        !super::detect_existing_suffix(s_block_call, at(s_block_call, "\n        {"))
            .has_record_brace
    );
}

#[test]
fn detect_completion_trigger_supports_non_ascii_identifiers() {
    let dot_src = "fn f(s: S) { s.长 }";
    let dot_off = (dot_src.find('长').unwrap() + '长'.len_utf8()) as u32;
    match super::detect_completion_trigger(dot_src, dot_off) {
        super::CompletionTrigger::DotMember { prefix, .. } => assert_eq!(prefix, "长"),
        _ => panic!("expected DotMember for non-ASCII dot prefix"),
    }

    let path_src = "fn f() { 枚举::变体 }";
    let path_off = (path_src.find("变体").unwrap() + "变体".len()) as u32;
    match super::detect_completion_trigger(path_src, path_off) {
        super::CompletionTrigger::PathMember {
            segments,
            is_global,
            prefix,
        } => {
            assert_eq!(segments, vec!["枚举"]);
            assert!(!is_global);
            assert_eq!(prefix, "变体");
        }
        _ => panic!("expected PathMember for non-ASCII path prefix"),
    }
}

#[test]
fn inline_mod_use_insert_respects_outer_doc_inner_attr_inner_doc_and_extern_crate() {
    let call = |src: &str, mod_name: &str, needle: &str, import_path: &str| {
        let mod_start = src.find("mod ").unwrap() as u32;
        let mod_end = src.rfind('}').unwrap() as u32 + 1;
        let mod_name_end = (src.find(mod_name).unwrap() + mod_name.len()) as u32;
        let byte_offset = src.find(needle).unwrap() as u32;
        super::find_inline_mod_use_insert_edit(
            src,
            mod_start,
            mod_end,
            mod_name_end,
            byte_offset,
            import_path,
            super::detect_line_ending(src, byte_offset as usize),
        )
        .unwrap()
    };

    let doc_src = "mod rg_doc {\n    /// Must stay on show.\n    pub fn show<T: Display>() {}\n}\n";
    let edit_doc = call(doc_src, "rg_doc", "Display", "std::fmt::Display");
    assert_eq!(edit_doc.insert_line, 1);
    assert_eq!(edit_doc.new_text, "    use std::fmt::Display;\n");

    let mix_src =
        "mod rg_mix {\n    #![allow(dead_code)]\n    //! Detail\n    fn show<T: Display>() {}\n}\n";
    let edit_mix = call(mix_src, "rg_mix", "Display", "std::fmt::Display");
    assert_eq!(edit_mix.insert_line, 3);
    assert_eq!(edit_mix.new_text, "    use std::fmt::Display;\n");

    let mixed_line =
        "mod rg_mix { #![allow(dead_code)]\n    //! Detail\n    fn show<T: Display>() {}\n}\n";
    let edit_mixed = call(mixed_line, "rg_mix", "Display", "std::fmt::Display");
    assert_eq!(edit_mixed.insert_line, 2);
    assert_eq!(edit_mixed.new_text, "    use std::fmt::Display;\n");

    let prelude_src = "mod rg_explicit {\n    #![no_implicit_prelude]\n    extern crate std;\n    fn show<T: TryFrom<u8>>() {}\n}\n";
    let edit_prelude = call(
        prelude_src,
        "rg_explicit",
        "TryFrom",
        "std::convert::TryFrom",
    );
    assert_eq!(edit_prelude.insert_line, 3);
    assert_eq!(edit_prelude.new_text, "    use std::convert::TryFrom;\n");
}

#[test]
fn outer_attr_scanner_detects_doc_hidden_unstable_deprecated_and_flyimport_ignores() {
    let hidden_prev = "pub struct Other;\n#[doc(hidden)]\n/// docs\n";
    let f1 = super::scan_outer_attrs_backward(hidden_prev);
    assert!(f1.doc_hidden);
    assert!(!f1.unstable);

    // Previous item's `#[doc(hidden)]` must NOT bleed across `;` or `}`!
    let prev_item = "#[doc(hidden)]\npub struct Hidden;\n/// visible docs\n";
    let f2 = super::scan_outer_attrs_backward(prev_item);
    assert!(!f2.doc_hidden);

    // `#[unstable]` overridden by sibling `#[stable]`.
    let unstable_only = "#[unstable(feature = \"foo\", issue = \"1\")]\n#[inline]\n";
    assert!(super::scan_outer_attrs_backward(unstable_only).unstable);
    let both_stable =
        "#[unstable(feature = \"foo\")]\n#[stable(feature = \"rust1\", since = \"1.0.0\")]\n";
    assert!(!super::scan_outer_attrs_backward(both_stable).unstable);

    // `#[rust_analyzer::completions(ignore_flyimport)]` & `ignore_flyimport_methods`.
    let ign = "#[rust_analyzer::completions(ignore_flyimport)]\n#[deprecated]\n";
    let f3 = super::scan_outer_attrs_forward(ign);
    assert!(f3.ignore_flyimport);
    assert!(!f3.ignore_flyimport_methods);
    assert!(f3.deprecated);
    let ign_m = "#[rust_analyzer::completions(ignore_flyimport_methods)] pub trait T {}";
    let f4 = super::scan_outer_attrs_forward(ign_m);
    assert!(f4.ignore_flyimport_methods);
    assert!(!f4.ignore_flyimport);
}

#[test]
fn use_statement_and_nested_use_tree_detection_stops_at_prior_items() {
    let s1 = "pub struct X;\npub mod bar {}\npub use ;";
    assert!(!super::in_use_statement(s1, s1.find(';').unwrap() as u32));
    assert!(super::in_use_statement(s1, s1.rfind(';').unwrap() as u32));

    let s2 = "struct X;\nmod bar {}\nuse {};";
    assert!(super::in_use_statement(s2, s2.rfind('}').unwrap() as u32));

    let s3 = "mod foo { pub mod bar { pub mod baz {} } }\nuse foo::{bar::{baz::}}";
    let off3 = (s3.find("baz::").unwrap() + "baz::".len()) as u32;
    assert!(super::in_use_statement(s3, off3));
    match super::detect_completion_trigger(s3, off3) {
        super::CompletionTrigger::PathMember {
            segments,
            is_global,
            prefix,
        } => {
            assert_eq!(segments, vec!["foo", "bar", "baz"]);
            assert!(!is_global);
            assert_eq!(prefix, "");
        }
        _ => panic!("expected nested use PathMember"),
    }

    // Bare type anchor `<Bar>::foo` stays PathMember (never falls through to IdentPrefix).
    let s4 = "fn main() { <Bar>::foo }";
    let off4 = (s4.find("foo").unwrap() + 3) as u32;
    match super::detect_completion_trigger(s4, off4) {
        super::CompletionTrigger::PathMember {
            segments,
            is_global,
            prefix,
        } => {
            assert_eq!(segments, vec!["Bar"]);
            assert!(!is_global);
            assert_eq!(prefix, "foo");
        }
        _ => panic!("expected PathMember for <Bar>::foo"),
    }
}

#[test]
fn ranking_helpers_count_args_callable_fields_and_exclude_current_line() {
    assert_eq!(super::count_call_args_at_paren("()", 0), Some(0));
    assert_eq!(super::count_call_args_at_paren("(a)", 0), Some(1));
    assert_eq!(
        super::count_call_args_at_paren("(f(1, 2), g::<A, B>())", 0),
        Some(2)
    );
    assert!(super::is_callable_field_detail(Some("fn() -> u32")));
    assert!(super::is_callable_field_detail(Some("Box<dyn FnMut(i32)>")));
    assert!(!super::is_callable_field_detail(Some("u32")));
    assert!(!super::is_callable_field_detail(Some("String")));

    // File-local frequency strictly excludes the current line so masked tokens never leak.
    let src = "fn a() {\n    x.push(1);\n    x.len();\n    x.unique_on_this_line();\n}\n";
    let off = src.find("unique_on_this_line").unwrap() as u32;
    let counts = super::collect_file_local_ident_counts(src, off, true);
    assert_eq!(counts.get("push").copied(), Some(1));
    assert_eq!(counts.get("len").copied(), Some(1));
    assert_eq!(counts.get("unique_on_this_line"), None);
}

#[test]
fn phase2_derive_smart_ptr_blanket_and_mod_kind_helpers() {
    // `#[derive(...)]` extraction handles qualified paths and multi-derives.
    let derives =
        super::extract_derive_names_from_window("#[derive(clap::Parser, Debug, Clone)]\n");
    assert_eq!(derives, vec!["Parser", "Debug", "Clone"]);

    // Reference + lifetime stripping preserves raw type path cleanly.
    assert_eq!(
        super::strip_type_ref_and_lifetimes("&'a mut TcpStream"),
        "TcpStream"
    );
    assert_eq!(super::strip_type_ref_and_lifetimes("&'static str"), "str");

    // Transparent smart-pointer unwrapping emits outer wrapper AND inner target paths.
    let paths = super::extract_type_and_deref_paths("Pin<Box<libc::aiocb>>");
    assert_eq!(
        paths,
        vec![
            (vec!["Pin".to_owned()], false),
            (vec!["Box".to_owned()], false),
            (vec!["libc".to_owned(), "aiocb".to_owned()], false),
        ]
    );
    let arc_paths = super::extract_type_and_deref_paths("Arc<Inner<T>>");
    assert_eq!(
        arc_paths,
        vec![
            (vec!["Arc".to_owned()], false),
            (vec!["Inner".to_owned()], false),
        ]
    );

    // Unconstrained blanket impl detector rejects bounded/where/concrete impls.
    assert!(super::is_unconstrained_blanket_impl_sig(
        "impl<T> Configure for T"
    ));
    assert!(super::is_unconstrained_blanket_impl_sig(
        "impl<T: ?Sized> Ext for T"
    ));
    assert!(!super::is_unconstrained_blanket_impl_sig(
        "impl<T: Clone> Ext for T"
    ));
    assert!(!super::is_unconstrained_blanket_impl_sig(
        "impl<T> Ext for T where T: Debug"
    ));
    assert!(!super::is_unconstrained_blanket_impl_sig(
        "impl Configure for Foo"
    ));

    // Module member pre-filter drops consts/fns in type position (`MaybeUninit::<libc::|>`).
    assert!(super::mod_member_kind_allowed(
        rsym_store::DefKind::Struct,
        true,
        false
    ));
    assert!(!super::mod_member_kind_allowed(
        rsym_store::DefKind::Const,
        true,
        false
    ));
    assert!(!super::mod_member_kind_allowed(
        rsym_store::DefKind::Fn,
        true,
        false
    ));
    assert!(super::mod_member_kind_allowed(
        rsym_store::DefKind::Const,
        false,
        true
    ));
    assert!(!super::mod_member_kind_allowed(
        rsym_store::DefKind::Fn,
        false,
        true
    ));
}

#[test]
fn phase2_postfix_format_escape_restricted_reexport_and_word_overlap_helpers() {
    // Postfix `.format` / `.println` hoists compound `{ expr }` args while preserving `{{`
    // and keeping simple `{x}` format captures intact.
    assert_eq!(
        super::format_like_string_postfix_args("\"{ 2 + 2 } {{lit}} {a.b:?}\""),
        "\"{} {{lit}} {:?}\", 2 + 2, a.b"
    );

    // Postfix snippet escaper escapes `\` and `$` without escaping `}`.
    assert_eq!(
        super::escape_postfix_snippet("a \\ $1 { b }"),
        "a \\\\ \\$1 { b }"
    );

    // Same-crate `pub(crate)` / `pub(super)` re-export extraction respects `allow_pub_super`.
    let head = "pub(crate) use inner::{Alpha, Beta as Gamma};\npub(super) use sub::Delta;\nuse priv_mod::Eps;\n";
    let crate_only = super::extract_restricted_pub_use_names(head, false);
    assert!(crate_only.contains("Alpha"));
    assert!(crate_only.contains("Gamma"));
    assert!(!crate_only.contains("Delta"));
    assert!(!crate_only.contains("Eps"));
    let with_super = super::extract_restricted_pub_use_names(head, true);
    assert!(with_super.contains("Delta"));

    // Snake/Camel word overlap scoring & callback-arg context guard.
    let mut target_words = Vec::new();
    super::split_ident_words("output_buffer_len", &mut target_words);
    assert!(super::ident_word_overlap_score("buffer_len", &target_words) > 0);
    assert_eq!(
        super::ident_word_overlap_score("unrelated_xyz", &target_words),
        0
    );

    let src_cb = "fn f(o: Option<E>) { let _ = o.unwrap_or(E::); let _ = o.map(Foo::); }";
    let tree_cb =
        crate::syntax_tree::SyntaxTree::build_for_range(src_cb, 0, src_cb.len() as u32, 8);
    let unwrap_off = (src_cb.find("E::").unwrap() + 3) as u32;
    let map_off = (src_cb.find("Foo::").unwrap() + 5) as u32;
    let ctx_unwrap =
        super::analyze_site_context(&tree_cb, src_cb, unwrap_off, unwrap_off, false, false);
    let ctx_map = super::analyze_site_context(&tree_cb, src_cb, map_off, map_off, false, false);
    assert!(!ctx_unwrap.is_callback_arg);
    assert!(ctx_map.is_callback_arg);
}

#[test]
fn phase3_fuzzy_macro_sig_keyword_guard_and_site_context_helpers() {
    // In-scope single-char dummy triggers pass client-side filtering; longer prefixes match case-insensitively.
    // Flyimport fuzzy matching enforces exact prefix for short all-uppercase (`RC` -> `RC_ITEM`, not `Rc`/`rc`),
    // case-insensitive prefix for short lowercase (`rc` -> `Rc`), and subsequence matching for 3+ chars.
    assert!(super::in_scope_prefix_matches("TestStruct", "x"));
    assert!(super::in_scope_prefix_matches("TestStruct", "test"));
    assert!(!super::in_scope_prefix_matches("foo", "xyz"));
    assert!(super::flyimport_fuzzy_rank("RC_ITEM", "RC").is_some());
    assert!(super::flyimport_fuzzy_rank("Rc", "RC").is_none());
    assert!(super::flyimport_fuzzy_rank("rc", "RC").is_none());
    assert!(super::flyimport_fuzzy_rank("Rc", "rc").is_some());
    assert!(super::flyimport_fuzzy_rank("TestStruct", "tst").is_some());
    assert!(super::flyimport_fuzzy_rank("TestStruct", "TestS").is_some());

    // Macro formatting respects `#[rust_analyzer::macro_style(braces)]` and strips suffixes cleanly.
    let (lbl_paren, snip_paren) = super::format_fn_macro_completion("makro", true, None);
    assert_eq!(lbl_paren, "makro!(…)");
    assert_eq!(snip_paren.as_deref(), Some("makro!($0)"));
    let (lbl_brace, snip_brace) = super::format_fn_macro_completion(
        "macro_with_curlies",
        true,
        Some("#[rust_analyzer::macro_style(braces)]\n"),
    );
    assert_eq!(lbl_brace, "macro_with_curlies!");
    assert_eq!(snip_brace.as_deref(), Some("macro_with_curlies! {$0}"));
    assert_eq!(super::strip_macro_label_suffix("makro!(…)"), "makro");
    assert_eq!(
        super::strip_macro_label_suffix("macro_with_curlies!"),
        "macro_with_curlies"
    );
    assert!(super::is_rustc_builtin_non_fn_macro(
        rsym_store::DefKind::MacroDef,
        "Clone",
        "pub macro Clone {}",
        Some("#[rustc_builtin_macro]\n"),
    ));
    assert!(!super::is_rustc_builtin_non_fn_macro(
        rsym_store::DefKind::MacroDef,
        "format_args",
        "pub macro format_args {}",
        Some("#[rustc_builtin_macro]\n"),
    ));

    // Signature / generic / type-qualification / pattern-name helpers.
    assert_eq!(
        super::parse_generic_params_from_header("struct Foo<'a, T: Copy = u32, const N: usize>"),
        (1, vec![(false, true), (true, false)])
    );
    assert_eq!(
        super::parse_fn_sig_params_and_ret("fn bar(a: u32, b: &str) -> Result<i32, E>"),
        (
            vec!["u32".to_owned(), "&str".to_owned()],
            Some("Result<i32, E>".to_owned()),
        )
    );
    let mut mod_names = rustc_hash::FxHashSet::default();
    mod_names.insert("Foo".to_owned());
    assert_eq!(
        super::qualify_type_str_for_mod("Option<Foo>", "foo::", &mod_names),
        "Option<foo::Foo>".to_owned()
    );
    assert_eq!(
        super::qualify_type_str_for_mod("u32", "foo::", &mod_names),
        "u32".to_owned()
    );
    assert_eq!(
        super::suggest_snake_case_pat_name("MyStruct"),
        Some("my_struct".to_owned())
    );
    assert!(super::sig_has_generics("struct Box<T>(T)"));
    assert!(!super::sig_has_generics("struct Unit;"));

    // `use ::f` leading-keyword guard must NOT absorb `use` as a path segment!
    let use_src = "use ::f";
    match super::detect_completion_trigger(use_src, use_src.len() as u32) {
        super::CompletionTrigger::PathMember {
            segments,
            is_global,
            prefix,
        } => {
            assert!(segments.is_empty());
            assert!(is_global);
            assert_eq!(prefix, "f");
        }
        _ => panic!("expected PathMember for `use ::f`"),
    }

    // Phase 3 `analyze_site_context` signals:
    // 1) `followed_path_seg` on `std::|::spawn`
    let s_seg = "fn main() { std::::spawn(); }";
    let t_seg = crate::syntax_tree::SyntaxTree::build_for_range(s_seg, 0, s_seg.len() as u32, 8);
    let o_seg = (s_seg.find("std::").unwrap() + 5) as u32;
    let c_seg = super::analyze_site_context(&t_seg, s_seg, o_seg, o_seg, false, false);
    assert!(c_seg.followed_by_colons);
    assert_eq!(c_seg.followed_path_seg.as_deref(), Some("spawn"));

    // 2) `[(); Self::|]` array length expression is NOT strict type pos!
    let s_arr = "struct S { f: [(); Self::] }";
    let t_arr = crate::syntax_tree::SyntaxTree::build_for_range(s_arr, 0, s_arr.len() as u32, 8);
    let o_arr = (s_arr.find("Self::").unwrap() + 6) as u32;
    let c_arr = super::analyze_site_context(&t_arr, s_arr, o_arr, o_arr, false, false);
    assert!(!c_arr.is_strict_type_pos);

    // 3) Range arg `drain(..)`, `== Some(...)`, `as usize`, and `contains(char::|)` callback!
    let s_misc = "fn f(v: Vec<u8>, s: &str) { v.(..); if v.() == Some(1) {} let _ = v. as usize; s.contains(char::); }";
    let t_misc = crate::syntax_tree::SyntaxTree::build_for_range(s_misc, 0, s_misc.len() as u32, 8);
    let o_rng = (s_misc.find("v.(..)").unwrap() + 2) as u32;
    let c_rng = super::analyze_site_context(&t_misc, s_misc, o_rng, o_rng, false, true);
    assert!(c_rng.call_first_arg_is_range);
    let o_opt = (s_misc.find("v.() ==").unwrap() + 2) as u32;
    let c_opt = super::analyze_site_context(&t_misc, s_misc, o_opt, o_opt, false, true);
    assert!(c_opt.wants_option_or_result);
    let o_as = (s_misc.find("v. as").unwrap() + 2) as u32;
    let c_as = super::analyze_site_context(&t_misc, s_misc, o_as, o_as, false, true);
    assert!(c_as.wants_int);
    let o_cb = (s_misc.find("char::").unwrap() + 6) as u32;
    let c_cb = super::analyze_site_context(&t_misc, s_misc, o_cb, o_cb, false, false);
    assert!(c_cb.is_callback_arg);
}

#[test]
fn method_detail_param_count_and_return_type_ignore_tuple_ret_and_closure_arrows() {
    // Tuple return types MUST NOT confuse parameter count (`size_hint` has 0 non-self params,
    // `prepare_enum_variant_enum` has 1, `duplex` has 1, `unit_ret` has 0).
    assert_eq!(
        super::rank::method_detail_non_self_param_count("fn(&self) -> (usize, Option<usize>)"),
        Some(0)
    );
    assert_eq!(
        super::rank::method_detail_non_self_param_count("fn(&self) -> ()"),
        Some(0)
    );
    assert_eq!(
        super::rank::method_detail_non_self_param_count(
            "fn(variants: &[Variant]) -> (TokenStream, Stmts)"
        ),
        Some(1)
    );
    assert_eq!(
        super::rank::method_detail_non_self_param_count(
            "fn(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>>"
        ),
        Some(1)
    );
    assert_eq!(
        super::rank::method_detail_non_self_param_count(
            "fn(&mut self, a: (u8, u16), f: impl FnMut(T) -> bool) -> (usize, usize)"
        ),
        Some(2)
    );

    // Return-type extraction MUST ignore `->` inside closure parameters or `where` clauses.
    assert_eq!(
        super::rank::detail_return_type_str("method", "fn(&self, f: impl FnMut(T) -> bool)"),
        None
    );
    assert_eq!(
        super::rank::detail_return_type_str("method", "fn(&self) -> impl Fn(u32) -> bool"),
        Some("impl Fn(u32) -> bool")
    );
    assert_eq!(
        super::rank::detail_return_type_str("method", "fn(&self) -> Option<T> where T: Fn(A) -> B"),
        Some("Option<T> where T: Fn(A) -> B")
    );
    assert_eq!(
        super::rank::detail_return_type_str("fn", "fn(x: u32) -> (u32, u32)"),
        Some("(u32, u32)")
    );
    // `where` clause arrow without declared return type must return `None`, NOT `B`.
    assert_eq!(
        super::rank::detail_return_type_str("method", "fn(&self) where T: Fn(A) -> B"),
        None
    );
    assert_eq!(
        super::rank::detail_return_type_str("method", "fn(&self) -> impl Fn() -> ()"),
        Some("impl Fn() -> ()")
    );
    // Generic bound arrow before fn params must not hijack param parens!
    assert_eq!(
        super::rank::method_detail_non_self_param_count("fn f<F: Fn() -> (u8, u8)>(&self, x: F)"),
        Some(1)
    );
    assert_eq!(
        super::rank::method_detail_non_self_param_count(
            "fn(&self, cb: Wrapper<fn() -> u8, u16>) -> bool"
        ),
        Some(1)
    );
    let sig_generic = "fn f<F: Fn() -> (u8, u8)>(x: F)";
    let (_, lp, rp) = super::snippet::find_fn_param_parens(sig_generic).unwrap();
    assert_eq!(&sig_generic[lp..=rp], "(x: F)");

    // Compact rendered `fn(&self) -> fn (u8)` must match the FIRST param list, NOT `fn (u8)`!
    let compact_fn_ret = "fn(&self) -> fn (u8)";
    let (_, lp2, rp2) = super::snippet::find_fn_param_parens(compact_fn_ret).unwrap();
    assert_eq!(&compact_fn_ret[lp2..=rp2], "(&self)");
    assert_eq!(
        super::rank::detail_return_type_str("method", compact_fn_ret),
        Some("fn (u8)")
    );
    assert!(!super::rank::detail_is_unit_return(compact_fn_ret));

    // Comment between `)` and `->` must still parse return type and NOT count as unit return.
    assert_eq!(
        super::rank::detail_return_type_str("method", "fn(&self) /* units */ -> u8"),
        Some("u8")
    );
    assert!(!super::rank::detail_is_unit_return(
        "fn(&self) /* units */ -> u8"
    ));
    assert!(super::rank::detail_is_unit_return(
        "fn(&self) -> () where T: Clone"
    ));
    assert!(super::rank::detail_is_unit_return(
        "fn(&self) where T: Fn(A) -> B"
    ));
    // Malformed detail must NEVER be misclassified as unit return.
    assert!(!super::rank::detail_is_unit_return("malformed detail"));

    // Char literal `'"'` inside generic param must NOT open a double-quoted string.
    let char_quote_sig = "fn alpha_func(x: C<'\"'>, y: i32) -> u8";
    let (_, lp3, rp3) = super::snippet::find_fn_param_parens(char_quote_sig).unwrap();
    assert_eq!(&char_quote_sig[lp3..=rp3], "(x: C<'\"'>, y: i32)");
}

#[test]
fn utf8_multibyte_boundaries_never_panic_in_context_and_record_scanners() {
    // 1. Unmatched `{` with multibyte UTF-8 right across the 8 KiB cutoff in `record.rs`
    //    (cursor sits right after `, ` so the scanner actually enters step 4!).
    let prefix = "fn f() { let _ = S { a: 1, ";
    let mut rec_src = String::from(prefix);
    rec_src.push_str(&" ".repeat(8180));
    rec_src.push_str("中文ééééééééééééééé");
    let ctx = super::detect_record_field_context(&rec_src, prefix.len())
        .expect("cursor after `, ` must exercise record context scanner");
    assert!(
        !ctx.has_closing_brace,
        "truncated 8 KiB scan without `}}` must mark has_closing_brace=false"
    );

    // 1b. Raw string containing `}` must NOT close record context prematurely.
    let raw_rec =
        r##"struct S { text: &'static str, n: u8 } fn f() { let _ = S { text: r#""}"#, n: 1 }; }"##;
    let s_off = raw_rec.rfind("S {").unwrap();
    let raw_ctx = super::detect_record_context_anywhere(raw_rec, s_off).unwrap();
    assert!(raw_ctx.has_closing_brace);
    assert!(raw_ctx.existing_fields.contains("text"));
    assert!(raw_ctx.existing_fields.contains("n"));

    // 2. `impl` lookahead with multibyte UTF-8 right across the 256-byte cutoff in `context.rs`
    //    (preceding word MUST be `impl` so `is_impl_trait_for_header` runs its 256B loop).
    let impl_prefix = "impl ";
    let mut ctx_src = String::from(impl_prefix);
    let off = ctx_src.len() as u32;
    ctx_src.push_str(&"a".repeat(255));
    ctx_src.push_str("中文 for Bar {}");
    let tree = crate::syntax_tree::SyntaxTree::build_for_offset(&ctx_src, off);
    let _ = super::analyze_site_context(&tree, &ctx_src, off, off, false, false);

    // 3. `file_allows_unstable` with multibyte UTF-8 straddling byte 4096.
    let mut unstable_src = String::from("//");
    unstable_src.push_str(&"a".repeat(4093));
    unstable_src.push_str("中\nfn f() {}");
    assert!(!super::filter::file_allows_unstable(&unstable_src));

    // 4. `find_expr_chain_start` and `is_type_position_for_path` with multibyte UTF-8 at 256B.
    let mut chain_src = String::from("fn f(){ \"é");
    chain_src.push_str(&"a".repeat(254));
    chain_src.push_str("\".le }");
    let dot_pos = chain_src.rfind('.').unwrap();
    let chain_start = super::context::find_expr_chain_start(&chain_src, dot_pos, true);
    assert!(chain_src.is_char_boundary(chain_start));

    let mut path_src = String::from("fn f(){ let é");
    path_src.push_str(&"a".repeat(254));
    path_src.push_str(" = Foo::; }");
    let colon_pos = path_src.rfind("::").unwrap();
    assert!(!super::context::is_type_position_for_path_completion(
        &path_src,
        (colon_pos + 2) as u32,
        0
    ));
}

#[test]
fn record_pattern_classifier_and_call_arg_paren_scanner_handle_adversarial_contexts() {
    // Nested patterns MUST classify as `is_pattern == true`.
    for pat_case in [
        "fn f(v: Option<Foo>) { match v { Some(Foo { a,  }) => {}, _ => {} } }",
        "fn f(v: (Foo, u32)) { match v { (Foo { a,  }, b) => {}, } }",
        "fn f(v: (Foo, u32)) { match v { (Foo { a,  }, ..) => {}, } }",
    ] {
        let pos = pat_case.find("a,  ").unwrap() + 3;
        let ctx = super::detect_record_field_context(pat_case, pos)
            .unwrap_or_else(|| panic!("expected record context for `{pat_case}`"));
        assert!(
            ctx.is_pattern,
            "nested record pattern must be classified as pattern: `{pat_case}`"
        );
    }

    // Struct literal expressions inside match arm RHS / calls / comparisons MUST NOT be
    // misclassified as patterns!
    for expr_case in [
        "fn f(x: u32) -> Option<Foo> { match x { 0 => Some(Foo { a: 1,  }), _ => None } }",
        "fn f() { foo(Bar { a: 1,  })\nlet x = 2; }",
        "fn f() { let _ = foo(Bar { a: 1,  }) != other; }",
        "fn f() { let _ = Some(Foo { a: 1,  }).unwrap(); }",
    ] {
        let pos = expr_case.find("1,  ").unwrap() + 3;
        let ctx = super::detect_record_field_context(expr_case, pos)
            .unwrap_or_else(|| panic!("expected record context for `{expr_case}`"));
        assert!(
            !ctx.is_pattern,
            "struct literal expression must NOT be misclassified as pattern: `{expr_case}`"
        );
    }

    // Unclosed call-arg paren scanner must NOT let binary `>` or closure `->` swallow commas!
    let cmp_src = "fn f(a: u32, b: u32, c: u32) { take(a, b > c, ";
    let cur = cmp_src.len() as u32;
    let tree = crate::syntax_tree::SyntaxTree::build_for_offset(cmp_src, cur);
    let site = super::analyze_site_context(&tree, cmp_src, cur, cur, false, false);
    assert_eq!(
        site.enclosing_call_arg.as_ref().map(|c| c.arg_idx),
        Some(2),
        "binary `>` must not swallow earlier commas in unclosed call arg list"
    );

    let clo_src = "fn f(a: u32) { take(a, |x: u32| -> u32 { x }, ";
    let cur2 = clo_src.len() as u32;
    let tree2 = crate::syntax_tree::SyntaxTree::build_for_offset(clo_src, cur2);
    let site2 = super::analyze_site_context(&tree2, clo_src, cur2, cur2, false, false);
    assert_eq!(
        site2.enclosing_call_arg.as_ref().map(|c| c.arg_idx),
        Some(2),
        "closure `->` arrow must not swallow earlier commas in unclosed call arg list"
    );

    // Receiver of chained method call inside `let b: bool = obj.|.is_empty()` must NOT inherit `bool`!
    let chain_src = "fn f(obj: S) { let b: bool = obj.foo.is_empty(); }";
    let off = chain_src.find("foo").unwrap() as u32;
    let tree3 = crate::syntax_tree::SyntaxTree::build_for_offset(chain_src, off);
    let site3 = super::analyze_site_context(&tree3, chain_src, off, off + 3, false, true);
    assert!(
        site3.expected_ty.is_none(),
        "receiver of `.is_empty()` must not inherit outer `bool` expected type: {:?}",
        site3.expected_ty
    );
}

#[test]
fn score_candidate_attribution_and_ablation() {
    use super::rank::{
        ArityAndArgMatch, CandidateFeatures, CandidateOriginTier, CompletionDomain,
        ExpectedTypeMatch, NameAffinity, RankingWeights, SyntacticAffinity, score_candidate,
    };

    let base = CandidateFeatures {
        domain: CompletionDomain::Dot,
        origin_tier: CandidateOriginTier::InherentOrVariant,
        kind_position_score: 155,
        expected_ty_match: ExpectedTypeMatch::Exact,
        syntactic_affinity: SyntacticAffinity::StrongMatch,
        arity_arg_match: ArityAndArgMatch::ExactArityAndArgType,
        name_affinity: NameAffinity::ExactBindingOrField,
        is_same_crate: true,
        fn_recent_count: 2,
        fn_min_dist_bytes: 120,
        file_container_count: 3,
        file_general_count: 3, // equal to container -> 0 extra general hits (no double-count!)
        ws_other_fns: 31,
        ws_same_file_other_fns: 2,
        path_coherence: 1,
        next_unmatched_decl_order: true,
        is_idiomatic_prior: 1,
        ..CandidateFeatures::default()
    };
    let w = RankingWeights::DEFAULT;
    let b = score_candidate(&base, &w);
    let sum = b.kind_position
        + b.origin_tier
        + b.expected_type
        + b.syntactic_affinity
        + b.arity_and_args
        + b.name_affinity
        + b.locality_and_recency
        + b.workspace_popularity
        + b.path_coherence
        + b.match_exhaustiveness
        + b.quality_and_safety;
    assert_eq!(
        b.total(),
        sum,
        "ScoreBreakdown::total() must equal exact component sum"
    );
    assert_eq!(b.expected_type, w.ty_exact);
    assert_eq!(b.syntactic_affinity, w.syn_strong_match);
    assert_eq!(b.arity_and_args, w.arity_exact_and_arg);
    assert_eq!(b.name_affinity, w.name_exact_binding);
    assert_eq!(b.path_coherence, w.path_coherence_ty);
    assert_eq!(b.match_exhaustiveness, w.next_decl_order_bonus);
    assert_eq!(
        b.locality_and_recency,
        w.same_crate + w.fn_recency_close + 2 * w.fn_recency_per_cnt + 3 * w.file_container_per_hit,
        "container hits must not be double-counted inside file_general_count"
    );

    // Offline ablation: zeroing one weight must alter ONLY its attributed component.
    let mut ablated_w = w;
    ablated_w.ty_exact = 0;
    let b_no_ty = score_candidate(&base, &ablated_w);
    assert_eq!(b_no_ty.expected_type, 0);
    assert_eq!(b.total() - b_no_ty.total(), w.ty_exact);
    assert_eq!(b_no_ty.locality_and_recency, b.locality_and_recency);
    assert_eq!(b_no_ty.workspace_popularity, b.workspace_popularity);
}

#[test]
fn score_candidate_and_sort_tier_monotonicity() {
    use super::rank::{
        CandidateFeatures, CandidateOriginTier, ExpectedTypeMatch, RankingWeights,
        compute_candidate_sort_tier, score_candidate,
    };

    let w = &RankingWeights::DEFAULT;
    let score = |f: CandidateFeatures| score_candidate(&f, w).total();

    // 1. ExpectedTypeMatch monotonicity.
    let ty_order = [
        ExpectedTypeMatch::Exact,
        ExpectedTypeMatch::GenericMatch,
        ExpectedTypeMatch::DerefCoerce,
        ExpectedTypeMatch::SameHeadDiffRef,
        ExpectedTypeMatch::None,
        ExpectedTypeMatch::ConcreteMismatch,
        ExpectedTypeMatch::GenericConflict,
        ExpectedTypeMatch::UnitMismatch,
    ];
    for pair in ty_order.windows(2) {
        let hi = score(CandidateFeatures {
            expected_ty_match: pair[0],
            ..Default::default()
        });
        let lo = score(CandidateFeatures {
            expected_ty_match: pair[1],
            ..Default::default()
        });
        assert!(
            hi >= lo,
            "expected {:?} ({hi}) >= {:?} ({lo})",
            pair[0],
            pair[1]
        );
    }

    // 2. Origin tier monotonicity & soft-blanket popularity capping.
    let origin_order = [
        CandidateOriginTier::InherentOrVariant,
        CandidateOriginTier::InScopeTraitOrAssoc,
        CandidateOriginTier::SoftUniversalBlanket,
        CandidateOriginTier::HardUniversalBlanket,
    ];
    for pair in origin_order.windows(2) {
        let hi = score(CandidateFeatures {
            origin_tier: pair[0],
            ..Default::default()
        });
        let lo = score(CandidateFeatures {
            origin_tier: pair[1],
            ..Default::default()
        });
        assert!(
            hi > lo,
            "expected {:?} ({hi}) > {:?} ({lo})",
            pair[0],
            pair[1]
        );
    }
    let soft_small = score_candidate(
        &CandidateFeatures {
            origin_tier: CandidateOriginTier::SoftUniversalBlanket,
            ws_other_fns: 7,
            ws_same_file_other_fns: 0,
            ..Default::default()
        },
        w,
    );
    let soft_huge = score_candidate(
        &CandidateFeatures {
            origin_tier: CandidateOriginTier::SoftUniversalBlanket,
            ws_other_fns: 10_000,
            ws_same_file_other_fns: 4,
            ..Default::default()
        },
        w,
    );
    assert_eq!(
        soft_small.workspace_popularity, soft_huge.workspace_popularity,
        "soft universal blankets must cap global popularity and ignore same-file other-fn counts"
    );

    // 3. Locality, recency, match-arm exhaustiveness, and unsafe-block monotonicity.
    let close_rec = score(CandidateFeatures {
        fn_recent_count: 1,
        fn_min_dist_bytes: 50,
        ..Default::default()
    });
    let far_rec = score(CandidateFeatures {
        fn_recent_count: 1,
        fn_min_dist_bytes: 2000,
        ..Default::default()
    });
    assert!(close_rec > far_rec);

    let prior_arm = score(CandidateFeatures {
        already_matched_in_prior_arm: true,
        fn_recent_count: 3,
        fn_min_dist_bytes: 40,
        file_container_count: 4,
        ..Default::default()
    });
    let next_unmatched = score(CandidateFeatures {
        next_unmatched_decl_order: true,
        ..Default::default()
    });
    assert!(next_unmatched > 0 && prior_arm < 0);

    let unsafe_out = score(CandidateFeatures {
        is_unsafe_fn: true,
        in_unsafe_block: false,
        ..Default::default()
    });
    let unsafe_in = score(CandidateFeatures {
        is_unsafe_fn: true,
        in_unsafe_block: true,
        in_unsafe_expr_block: true,
        ..Default::default()
    });
    assert!(unsafe_out < 0 && unsafe_in > 0);

    // 4. `compute_candidate_sort_tier` prefix precedence & tier ordering.
    let prefix_hit = CandidateFeatures {
        prefix_match_rank: 1,
        prefix_is_empty: false,
        origin_tier: CandidateOriginTier::InherentOrVariant,
        ..Default::default()
    };
    let fuzzy_hit = CandidateFeatures {
        prefix_match_rank: 4,
        prefix_is_empty: false,
        ..prefix_hit
    };
    let non_match = CandidateFeatures {
        prefix_match_rank: 6,
        prefix_is_empty: false,
        ..prefix_hit
    };
    let auto_imp = CandidateFeatures {
        origin_tier: CandidateOriginTier::AutoImport,
        ..prefix_hit
    };
    let hard_blanket = CandidateFeatures {
        origin_tier: CandidateOriginTier::HardUniversalBlanket,
        ..prefix_hit
    };
    assert_eq!(compute_candidate_sort_tier(&prefix_hit, 100), 0);
    assert_eq!(compute_candidate_sort_tier(&prefix_hit, -50), 1);
    assert_eq!(compute_candidate_sort_tier(&hard_blanket, 100), 2);
    assert_eq!(compute_candidate_sort_tier(&auto_imp, 100), 3);
    assert_eq!(compute_candidate_sort_tier(&fuzzy_hit, 500), 4);
    assert_eq!(compute_candidate_sort_tier(&non_match, 500), 5);
}

#[test]
fn site_context_extracts_match_arms_first_arg_and_record_field_without_leakage() {
    use super::context::{FirstArgKind, TypePosRole, classify_first_call_arg};

    // 1. Prior unguarded match arms & OR-pattern sibling variants (strictly before cursor; guarded skipped!).
    let msrc = "fn f(k: Kind) {\n    match k {\n        Kind::Alpha => 1,\n        Kind::Beta if cond => 2,\n        Kind::Gamma | Kind::\n    }\n}";
    let moff = msrc.find("Kind::\n").unwrap() as u32 + 6;
    let mtree = crate::syntax_tree::SyntaxTree::build_for_offset(msrc, moff);
    let mctx = super::analyze_site_context(&mtree, msrc, moff, moff, false, false);
    assert!(mctx.prior_match_arm_variants.iter().any(|v| v == "Alpha"));
    assert!(
        !mctx.prior_match_arm_variants.iter().any(|v| v == "Beta"),
        "guarded match arm must not exhaust variant"
    );
    assert!(
        mctx.prior_match_arm_variants.iter().any(|v| v == "Gamma"),
        "prior OR-pattern sibling in same arm must be demoted"
    );

    // 2. Implicit tail return must NOT leak into `match` scrutinee or `if` condition!
    let scrut_src = "fn f(x: S) -> String { match &x.val { _ => String::new() } }";
    let soff = scrut_src.find("val").unwrap() as u32;
    let stree = crate::syntax_tree::SyntaxTree::build_for_offset(scrut_src, soff);
    let sctx = super::analyze_site_context(&stree, scrut_src, soff, soff + 3, false, true);
    assert!(sctx.is_match_scrutinee);
    assert!(sctx.expected_ty.is_none());
    assert!(!sctx.followed_by_open_brace);

    // 3. `if a || fs:: {` must NOT treat block `{` as a struct literal brace!
    let if_src = "fn f(a: bool) { if a || fs:: { } }";
    let ioff = if_src.find("fs::").unwrap() as u32 + 4;
    let itree = crate::syntax_tree::SyntaxTree::build_for_offset(if_src, ioff);
    let ictx = super::analyze_site_context(&itree, if_src, ioff, ioff, false, false);
    assert!(!ictx.followed_by_open_brace);

    // 4. `FirstArgKind` classification.
    assert_eq!(classify_first_call_arg("(|x| x)", 0), FirstArgKind::Closure);
    assert_eq!(
        classify_first_call_arg("(Option::transpose)", 0),
        FirstArgKind::FnPath
    );
    assert_eq!(
        classify_first_call_arg("(async move { 1 })", 0),
        FirstArgKind::AsyncBlock
    );
    assert_eq!(
        classify_first_call_arg("(\"abc\")", 0),
        FirstArgKind::StringLit
    );
    assert_eq!(classify_first_call_arg("('x')", 0), FirstArgKind::CharLit);
    assert_eq!(classify_first_call_arg("(42)", 0), FirstArgKind::IntLit);
    assert_eq!(classify_first_call_arg("(true)", 0), FirstArgKind::BoolLit);
    assert_eq!(classify_first_call_arg("(..end)", 0), FirstArgKind::Range);
    assert_eq!(classify_first_call_arg("(&mut x)", 0), FirstArgKind::RefMut);

    // 5. `TypePosRole` for `Result<Ok, Err>` and top-level `fn -> Ret`.
    let res_src = "fn f() -> Result<foo::Ok, foo::Err> {}";
    let ok_off = res_src.find("Ok").unwrap() as u32;
    let err_off = res_src.find("Err").unwrap() as u32;
    let rtree = crate::syntax_tree::SyntaxTree::build_for_offset(res_src, ok_off);
    assert_eq!(
        super::analyze_site_context(&rtree, res_src, ok_off, ok_off + 2, false, false)
            .type_pos_role,
        TypePosRole::ResultOkArg
    );
    assert_eq!(
        super::analyze_site_context(&rtree, res_src, err_off, err_off + 3, false, false)
            .type_pos_role,
        TypePosRole::ResultErrArg
    );

    // 6. `collect_file_local_counts` strictly excludes the cursor line (zero data leakage).
    let fsrc = "fn f() {\n    a.alpha();\n    a.beta();\n    a.alpha();\n}";
    let boff = fsrc.find("beta").unwrap() as u32;
    let counts = super::rank::collect_file_local_counts(fsrc, boff, true, Some("a"));
    assert_eq!(counts.container.get("alpha").copied(), Some(2));
    assert_eq!(counts.container.get("beta").copied(), None);
    assert_eq!(counts.general.get("beta").copied(), None);
}

#[test]
fn rank_popularity_and_ws_file_locator_support_ws_file_ids_above_65535() {
    use rsym_store::{
        CTX_PATH_SEG, FORMAT_VERSION, MmapWorld, SEMANTIC_VERSION, StringPoolBuilder, WORLD_MAGIC,
        WorldHeader, WsFileEntry, WsFnSpan, encode_varint, hash64_str,
    };
    use std::path::Path;

    let empty_fst = fst::MapBuilder::memory().into_inner().unwrap();
    let mut str_pool = StringPoolBuilder::new();
    let p_zero = str_pool.intern("crates/pad/src/zero.rs");
    let p_65536 = str_pool.intern("crates/wide/src/f65536.rs");
    let p_65537 = str_pool.intern("crates/wide/src/f65537.rs");
    let str_pool_bytes = str_pool.into_bytes();

    let ws_fn_spans = vec![
        WsFnSpan {
            body_start: 10,
            body_len: 40,
        },
        WsFnSpan {
            body_start: 60,
            body_len: 40,
        },
        WsFnSpan {
            body_start: 5,
            body_len: 30,
        },
    ];

    let total_files: usize = 65_538;
    let mut ws_files = Vec::with_capacity(total_files);
    for i in 0..total_files {
        let entry = match i {
            65_536 => WsFileEntry {
                path_off: p_65536,
                fn_base: 0,
                crate_id: 0,
                fn_count: 2,
                byte_len: 120,
            },
            65_537 => WsFileEntry {
                path_off: p_65537,
                fn_base: 2,
                crate_id: 0,
                fn_count: 1,
                byte_len: 60,
            },
            _ => WsFileEntry {
                path_off: p_zero,
                fn_base: 0,
                crate_id: 0,
                fn_count: 0,
                byte_len: 10,
            },
        };
        ws_files.push(entry);
    }

    // Encode postings for `WideRankSym` at `(65_536, 0)`, `(65_536, 1)`, and `(65_537, 0)`.
    let ident_hash = hash64_str("WideRankSym");
    let entries: [(u32, u16, u8); 3] = [
        (65_536, 0, CTX_PATH_SEG),
        (65_536, 1, CTX_PATH_SEG),
        (65_537, 0, CTX_PATH_SEG),
    ];
    let mut postings = Vec::new();
    let mut prev = 0u64;
    for &(gfile, fn_idx, ctx) in &entries {
        let key = (u64::from(gfile) << 16) | u64::from(fn_idx);
        encode_varint(key - prev, &mut postings);
        postings.push(ctx);
        prev = key;
    }

    let hdr_sz = std::mem::size_of::<WorldHeader>();
    let align8 = |n: usize| (n + 7) & !7;
    let ws_files_off = align8(hdr_sz);
    let ws_files_bytes: &[u8] = bytemuck::cast_slice(&ws_files);
    let ws_fn_spans_off = align8(ws_files_off + ws_files_bytes.len());
    let ws_fn_spans_bytes: &[u8] = bytemuck::cast_slice(&ws_fn_spans);
    let str_pool_off = align8(ws_fn_spans_off + ws_fn_spans_bytes.len());
    let fst_off = align8(str_pool_off + str_pool_bytes.len());
    let ident_hashes_off = align8(fst_off + empty_fst.len());
    let ident_offs_off = align8(ident_hashes_off + 8);
    let ident_postings_off = ident_offs_off + 8;

    let header = WorldHeader {
        magic: WORLD_MAGIC,
        version: FORMAT_VERSION,
        flags: 0,
        num_crates: 0,
        num_ws_crates: 0,
        num_ws_files: total_files as u32,
        num_ws_fns: ws_fn_spans.len() as u32,
        num_global_impls: 0,
        num_ident_keys: 1,
        num_crate_deps: 0,
        semantic_version: SEMANTIC_VERSION,
        ws_root_off: 0,
        shards_dir_off: 0,
        crates_off: hdr_sz as u32,
        crates_len: 0,
        crate_deps_off: hdr_sz as u32,
        crate_deps_len: 0,
        rev_deps_off: hdr_sz as u32,
        rev_deps_len: 0,
        cfg_bits_off: hdr_sz as u32,
        cfg_bits_len: 0,
        ws_files_off: ws_files_off as u32,
        ws_files_len: ws_files_bytes.len() as u32,
        ws_fn_spans_off: ws_fn_spans_off as u32,
        ws_fn_spans_len: ws_fn_spans_bytes.len() as u32,
        ws_str_pool_off: str_pool_off as u32,
        ws_str_pool_len: str_pool_bytes.len() as u32,
        impls_off: str_pool_off as u32,
        impls_len: 0,
        impls_by_self_off: str_pool_off as u32,
        impls_by_self_len: 0,
        sym_fst_off: fst_off as u32,
        sym_fst_len: empty_fst.len() as u32,
        sym_multi_off: ident_hashes_off as u32,
        sym_multi_len: 0,
        ident_hashes_off: ident_hashes_off as u32,
        ident_hashes_len: 8,
        ident_offs_off: ident_offs_off as u32,
        ident_offs_len: 8,
        ident_postings_off: ident_postings_off as u32,
        ident_postings_len: postings.len() as u32,
    };

    let mut buf = Vec::new();
    buf.extend_from_slice(bytemuck::bytes_of(&header));
    buf.resize(ws_files_off, 0);
    buf.extend_from_slice(ws_files_bytes);
    buf.resize(ws_fn_spans_off, 0);
    buf.extend_from_slice(ws_fn_spans_bytes);
    buf.resize(str_pool_off, 0);
    buf.extend_from_slice(&str_pool_bytes);
    buf.resize(fst_off, 0);
    buf.extend_from_slice(&empty_fst);
    buf.resize(ident_hashes_off, 0);
    buf.extend_from_slice(&ident_hash.to_le_bytes());
    buf.resize(ident_offs_off, 0);
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&(postings.len() as u32).to_le_bytes());
    buf.extend_from_slice(&postings);
    let digest = blake3::hash(&buf);
    buf.extend_from_slice(digest.as_bytes());

    let tmp_path =
        std::env::temp_dir().join(format!("rsym-rank-wide-65536-{}.ridx", std::process::id()));
    std::fs::write(&tmp_path, &buf).unwrap();
    let world = MmapWorld::open(&tmp_path).expect("open wide rank world");

    let (wfi, fni) = super::rank::locate_current_ws_file_and_fn(
        &world,
        Path::new("crates/wide/src/f65536.rs"),
        25,
    );
    assert_eq!(wfi, Some(65_536));
    assert_eq!(fni, Some(0));

    let mut postings_buf = Vec::new();
    let (other_fns, same_file_other_fns) = super::rank::workspace_popularity_counts(
        &world,
        "WideRankSym",
        CTX_PATH_SEG,
        wfi,
        fni,
        &mut postings_buf,
    );
    assert_eq!(
        other_fns, 2,
        "must count (65_536, 1) and (65_537, 0) while excluding current (65_536, 0)"
    );
    assert_eq!(same_file_other_fns, 1);

    // Also verify excluding file 0 does NOT falsely exclude file 65_536!
    let (other_from_zero, same_from_zero) = super::rank::workspace_popularity_counts(
        &world,
        "WideRankSym",
        CTX_PATH_SEG,
        Some(0),
        Some(0),
        &mut postings_buf,
    );
    assert_eq!(other_from_zero, 3);
    assert_eq!(same_from_zero, 0);

    let _ = std::fs::remove_file(&tmp_path);
}
