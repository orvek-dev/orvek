//! Built-in `pin_project_lite::pin_project!` expansion & projected-type synthesis.

use crate::mbe::{MAX_OUTPUT_BYTES, split_top_level_items};
use crate::tt::{DelimiterKind, TokenTree, parse_tt, tokens_to_source};

/// Expand `pin_project_lite::pin_project! { pub struct Foo<T> { #[pin] field: T, ... } }`
/// into the original `struct`/`enum` declaration PLUS its synthesized projected types
/// (`#[project = ...]`, optional `#[project_ref = ...]`, optional `#[project_replace = ...]`)
/// and inherent `impl` with `project` (and `project_ref` / `project_replace` when requested).
pub fn expand_pin_project(args_src: &str) -> Option<String> {
    let trimmed = args_src.trim();
    if trimmed.is_empty()
        || (!trimmed.contains("struct") && !trimmed.contains("enum"))
        || trimmed.len() > MAX_OUTPUT_BYTES
    {
        return None;
    }
    // `CrateShardBuilder` passes the full `TOKEN_TREE` slice including outer `{ ... }` / `( ... )`
    // / `[ ... ]`. Strip matching outer delimiters when the entire input is a single subtree so
    // the emitted original `struct`/`enum` items parse at top level instead of as a stray block!
    let inner = {
        let st = parse_tt(trimmed);
        if st.tokens.len() == 1
            && st.tokens[0].as_subtree().is_some()
            && trimmed.len() >= 2
            && matches!(
                (trimmed.as_bytes()[0], trimmed.as_bytes()[trimmed.len() - 1]),
                (b'{', b'}') | (b'(', b')') | (b'[', b']')
            )
        {
            trimmed[1..trimmed.len() - 1].trim()
        } else {
            trimmed
        }
    };
    let mut out = String::with_capacity(inner.len().saturating_mul(3).min(MAX_OUTPUT_BYTES));
    out.push_str(inner);
    out.push('\n');
    if let Some(synth) = synthesize_pin_project_defs(inner)
        && out.len().saturating_add(synth.len()) <= MAX_OUTPUT_BYTES
    {
        out.push_str(&synth);
    }
    Some(out)
}

/// Synthesize ONLY the projected structs/enums and inherent `impl` (`project`, optional
/// `project_ref`, optional `project_replace`) for a `pin_project! { ... }` body, without
/// repeating the original item text (used by `DirtyOverlay` so original items keep exact
/// source byte offsets).
pub fn synthesize_pin_project_defs(args_src: &str) -> Option<String> {
    let trimmed = args_src.trim();
    if trimmed.is_empty()
        || (!trimmed.contains("struct") && !trimmed.contains("enum"))
        || trimmed.len() > MAX_OUTPUT_BYTES
    {
        return None;
    }
    let st = parse_tt(trimmed);
    let toks: &[TokenTree] = if st.tokens.len() == 1
        && let Some(sub) = st.tokens[0].as_subtree()
        && sub.delimiter == DelimiterKind::Brace
    {
        &sub.tokens
    } else {
        &st.tokens
    };

    let mut out = String::new();
    for item in split_top_level_items(toks) {
        if let Some(synth) = synthesize_pin_project_item(item, None, false)
            && out.len().saturating_add(synth.len()) <= MAX_OUTPUT_BYTES
        {
            out.push_str(&synth);
        }
    }
    (!out.is_empty()).then_some(out)
}

/// Pure-static, zero-execution synthesis for `#[pin_project]` / `#[pin_project(...)]`
/// attribute macros (from the `pin-project` crate) on a `struct` or `enum`.
///
/// Parses optional `project = Name`, `project_ref = Name`, `project_replace` /
/// `project_replace = Name` options from `attr_args` (or from a leading `#[pin_project(...)]`
/// attribute inside `item_src`) and synthesizes the projected types plus inherent
/// `project`, `project_ref`, and optional `project_replace` methods.
pub fn synthesize_pin_project_attr_defs(attr_args: Option<&str>, item_src: &str) -> Option<String> {
    let trimmed = item_src.trim();
    if trimmed.is_empty()
        || (!trimmed.contains("struct") && !trimmed.contains("enum"))
        || trimmed.len() > MAX_OUTPUT_BYTES
    {
        return None;
    }
    let st = parse_tt(trimmed);
    synthesize_pin_project_item(&st.tokens, attr_args, true)
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum PinProjMode {
    Mut,
    Ref,
    Replace,
}

#[inline]
fn is_closing_angle(toks: &[TokenTree], idx: usize) -> bool {
    toks[idx].is_punct('>') && !(idx > 0 && toks[idx - 1].is_punct('-'))
}

#[inline]
fn tt_ident_str(t: &TokenTree) -> Option<&str> {
    t.as_ident().map(|id| id.text.as_str())
}

fn wrap_pin_proj_field_ty(ty_src: &str, is_pin: bool, mode: PinProjMode) -> String {
    let t = ty_src.trim();
    match mode {
        PinProjMode::Mut => {
            if is_pin {
                format!("::core::pin::Pin<&'__pin mut {t}>")
            } else {
                format!("&'__pin mut {t}")
            }
        }
        PinProjMode::Ref => {
            if is_pin {
                format!("::core::pin::Pin<&'__pin {t}>")
            } else {
                format!("&'__pin {t}")
            }
        }
        PinProjMode::Replace => {
            if is_pin {
                "()".to_owned()
            } else {
                t.to_owned()
            }
        }
    }
}

fn split_top_level_commas_tt(toks: &[TokenTree]) -> Vec<&[TokenTree]> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut angle = 0i32;
    for (idx, t) in toks.iter().enumerate() {
        if t.is_punct('<') {
            angle += 1;
        } else if is_closing_angle(toks, idx) && angle > 0 {
            angle -= 1;
        } else if t.is_punct(',') && angle == 0 {
            if idx > start {
                out.push(&toks[start..idx]);
            }
            start = idx + 1;
        }
    }
    if start < toks.len() {
        out.push(&toks[start..]);
    }
    out
}

fn extract_pin_proj_attr_val(bracket_toks: &[TokenTree], key: &str) -> Option<String> {
    if tt_ident_str(bracket_toks.first()?) != Some(key) {
        return None;
    }
    if !bracket_toks.get(1)?.is_punct('=') {
        return None;
    }
    tt_ident_str(bracket_toks.get(2)?).map(str::to_owned)
}

fn parse_pin_proj_generics(gen_toks: &[TokenTree]) -> (String, String, String, String) {
    let mut impl_params: Vec<String> = Vec::new();
    let mut arg_names: Vec<String> = Vec::new();
    for part in split_top_level_commas_tt(gen_toks) {
        if part.is_empty() {
            continue;
        }
        // Strip default `= ...` at angle depth 0 (ignoring `->` arrows inside `Fn(...) -> R` bounds).
        let mut eq_idx = None;
        let mut angle = 0i32;
        for (idx, t) in part.iter().enumerate() {
            if t.is_punct('<') {
                angle += 1;
            } else if is_closing_angle(part, idx) && angle > 0 {
                angle -= 1;
            } else if t.is_punct('=') && angle == 0 {
                eq_idx = Some(idx);
                break;
            }
        }
        let no_default = eq_idx.map_or(part, |e| &part[..e]);
        if no_default.is_empty() {
            continue;
        }
        impl_params.push(tokens_to_source(no_default));
        if no_default.len() >= 2
            && no_default[0].is_punct('\'')
            && let Some(lt) = tt_ident_str(&no_default[1])
        {
            arg_names.push(format!("'{lt}"));
        } else if no_default[0].is_ident("const")
            && let Some(cn) = no_default.get(1).and_then(tt_ident_str)
        {
            arg_names.push(cn.to_owned());
        } else if let Some(tn) = tt_ident_str(&no_default[0]) {
            arg_names.push(tn.to_owned());
        }
    }
    let impl_gen_decl = if impl_params.is_empty() {
        String::new()
    } else {
        format!("<{}>", impl_params.join(", "))
    };
    let proj_gen_decl = if impl_params.is_empty() {
        "<'__pin>".to_owned()
    } else {
        format!("<'__pin, {}>", impl_params.join(", "))
    };
    let orig_gen_args = if arg_names.is_empty() {
        String::new()
    } else {
        format!("<{}>", arg_names.join(", "))
    };
    let proj_gen_args = if arg_names.is_empty() {
        "<'__pin>".to_owned()
    } else {
        format!("<'__pin, {}>", arg_names.join(", "))
    };
    (impl_gen_decl, proj_gen_decl, orig_gen_args, proj_gen_args)
}

fn strip_field_attrs_and_vis(field: &[TokenTree]) -> (usize, bool, String) {
    let mut i = 0usize;
    let mut is_pin = false;
    let mut cfg_attrs = String::new();
    while i + 1 < field.len()
        && field[i].is_punct('#')
        && let Some(br) = field[i + 1].as_subtree()
        && br.delimiter == DelimiterKind::Bracket
    {
        if br.tokens.len() == 1 && br.tokens[0].is_ident("pin") {
            is_pin = true;
        } else if br.tokens.first().is_some_and(|t| t.is_ident("cfg")) {
            cfg_attrs.push_str(&format!("#[{}] ", tokens_to_source(&br.tokens)));
        }
        i += 2;
    }
    if field.get(i).is_some_and(|t| t.is_ident("pub")) {
        i += 1;
        if field
            .get(i)
            .and_then(TokenTree::as_subtree)
            .is_some_and(|s| s.delimiter == DelimiterKind::Parenthesis)
        {
            i += 1;
        }
    }
    (i, is_pin, cfg_attrs)
}

fn transform_record_fields_tt(
    fields_toks: &[TokenTree],
    mode: PinProjMode,
    is_struct: bool,
) -> String {
    let mut out = String::from("{ ");
    for field in split_top_level_commas_tt(fields_toks) {
        let (i, is_pin, cfg_attrs) = strip_field_attrs_and_vis(field);
        let Some(fname) = field.get(i).and_then(tt_ident_str) else {
            continue;
        };
        if !field.get(i + 1).is_some_and(|t| t.is_punct(':')) {
            continue;
        }
        let ty_src = tokens_to_source(&field[i + 2..]);
        if ty_src.trim().is_empty() {
            continue;
        }
        let wrapped = wrap_pin_proj_field_ty(&ty_src, is_pin, mode);
        let vis_prefix = if is_struct { "pub " } else { "" };
        out.push_str(&format!("{cfg_attrs}{vis_prefix}{fname}: {wrapped}, "));
    }
    out.push('}');
    out
}

fn transform_tuple_fields_tt(
    fields_toks: &[TokenTree],
    mode: PinProjMode,
    is_struct: bool,
) -> String {
    let mut out = String::from("(");
    let mut emitted = 0usize;
    for field in split_top_level_commas_tt(fields_toks) {
        let (i, is_pin, cfg_attrs) = strip_field_attrs_and_vis(field);
        let ty_src = tokens_to_source(&field[i..]);
        if ty_src.trim().is_empty() {
            continue;
        }
        if emitted > 0 {
            out.push_str(", ");
        }
        emitted += 1;
        let wrapped = wrap_pin_proj_field_ty(&ty_src, is_pin, mode);
        let vis_prefix = if is_struct { "pub " } else { "" };
        out.push_str(&format!("{cfg_attrs}{vis_prefix}{wrapped}"));
    }
    out.push(')');
    out
}

fn transform_enum_variants_tt(variants_toks: &[TokenTree], mode: PinProjMode) -> String {
    let mut out = String::from("{ ");
    for var in split_top_level_commas_tt(variants_toks) {
        let mut i = 0usize;
        let mut cfg_attrs = String::new();
        while i + 1 < var.len()
            && var[i].is_punct('#')
            && let Some(br) = var[i + 1].as_subtree()
            && br.delimiter == DelimiterKind::Bracket
        {
            if br.tokens.first().is_some_and(|t| t.is_ident("cfg")) {
                cfg_attrs.push_str(&format!("#[{}] ", tokens_to_source(&br.tokens)));
            }
            i += 2;
        }
        let Some(vname) = var.get(i).and_then(tt_ident_str) else {
            continue;
        };
        i += 1;
        if let Some(sub) = var.get(i).and_then(TokenTree::as_subtree) {
            match sub.delimiter {
                DelimiterKind::Brace => {
                    let body = transform_record_fields_tt(&sub.tokens, mode, false);
                    out.push_str(&format!("{cfg_attrs}{vname} {body}, "));
                }
                DelimiterKind::Parenthesis => {
                    let body = transform_tuple_fields_tt(&sub.tokens, mode, false);
                    out.push_str(&format!("{cfg_attrs}{vname}{body}, "));
                }
                _ => out.push_str(&format!("{cfg_attrs}{vname}, ")),
            }
        } else {
            out.push_str(&format!("{cfg_attrs}{vname}, "));
        }
    }
    out.push('}');
    out
}

fn parse_pin_project_attr_args(
    toks: &[TokenTree],
    proj_name_opt: &mut Option<String>,
    proj_ref_name_opt: &mut Option<String>,
    proj_replace_name_opt: &mut Option<String>,
    wants_anon_replace: &mut bool,
) {
    for part in split_top_level_commas_tt(toks) {
        if let Some(v) = extract_pin_proj_attr_val(part, "project") {
            *proj_name_opt = Some(v);
        } else if let Some(v) = extract_pin_proj_attr_val(part, "project_ref") {
            *proj_ref_name_opt = Some(v);
        } else if let Some(v) = extract_pin_proj_attr_val(part, "project_replace") {
            *proj_replace_name_opt = Some(v);
        } else if part.len() == 1 && part[0].is_ident("project_replace") {
            *wants_anon_replace = true;
        }
    }
}

fn synthesize_pin_project_item(
    toks: &[TokenTree],
    attr_args: Option<&str>,
    from_attr: bool,
) -> Option<String> {
    let mut i = 0usize;
    let mut proj_name_opt: Option<String> = None;
    let mut proj_ref_name_opt: Option<String> = None;
    let mut proj_replace_name_opt: Option<String> = None;
    let mut wants_anon_replace = false;
    let mut cfg_attrs = String::new();

    if let Some(args) = attr_args {
        let ast = parse_tt(args);
        let inner: &[TokenTree] = if ast.tokens.len() == 1
            && let Some(sub) = ast.tokens[0].as_subtree()
            && sub.delimiter == DelimiterKind::Parenthesis
        {
            &sub.tokens
        } else {
            &ast.tokens
        };
        parse_pin_project_attr_args(
            inner,
            &mut proj_name_opt,
            &mut proj_ref_name_opt,
            &mut proj_replace_name_opt,
            &mut wants_anon_replace,
        );
    }

    while i + 1 < toks.len()
        && toks[i].is_punct('#')
        && let Some(br) = toks[i + 1].as_subtree()
        && br.delimiter == DelimiterKind::Bracket
    {
        if let Some(v) = extract_pin_proj_attr_val(&br.tokens, "project") {
            proj_name_opt = Some(v);
        } else if let Some(v) = extract_pin_proj_attr_val(&br.tokens, "project_ref") {
            proj_ref_name_opt = Some(v);
        } else if let Some(v) = extract_pin_proj_attr_val(&br.tokens, "project_replace") {
            proj_replace_name_opt = Some(v);
        } else if br.tokens.first().is_some_and(|t| t.is_ident("cfg")) {
            cfg_attrs.push_str(&format!("#[{}]\n", tokens_to_source(&br.tokens)));
        } else if br.tokens.iter().any(|t| t.is_ident("pin_project"))
            && let Some(sub) = br.tokens.last().and_then(TokenTree::as_subtree)
            && sub.delimiter == DelimiterKind::Parenthesis
        {
            parse_pin_project_attr_args(
                &sub.tokens,
                &mut proj_name_opt,
                &mut proj_ref_name_opt,
                &mut proj_replace_name_opt,
                &mut wants_anon_replace,
            );
        }
        i += 2;
    }

    let vis_start = i;
    if toks.get(i).is_some_and(|t| t.is_ident("pub")) {
        i += 1;
        if toks
            .get(i)
            .and_then(TokenTree::as_subtree)
            .is_some_and(|s| s.delimiter == DelimiterKind::Parenthesis)
        {
            i += 1;
        }
    }
    let vis_str = if i > vis_start {
        format!("{} ", tokens_to_source(&toks[vis_start..i]))
    } else {
        String::new()
    };

    let kw = tt_ident_str(toks.get(i)?)?;
    let is_enum = match kw {
        "struct" => false,
        "enum" => true,
        _ => return None,
    };
    i += 1;

    let item_name = tt_ident_str(toks.get(i)?)?.to_owned();
    i += 1;

    // Optional `<...>` generics (ignoring `->` arrows in `Fn(...) -> R` bounds).
    let gen_slice: &[TokenTree] = if toks.get(i).is_some_and(|t| t.is_punct('<')) {
        let gstart = i + 1;
        let mut depth = 1i32;
        i += 1;
        while i < toks.len() && depth > 0 {
            if toks[i].is_punct('<') {
                depth += 1;
            } else if is_closing_angle(toks, i) {
                depth -= 1;
                if depth == 0 {
                    break;
                }
            }
            i += 1;
        }
        if depth != 0 {
            return None;
        }
        let gend = i;
        i += 1;
        &toks[gstart..gend]
    } else {
        &[]
    };
    let (impl_gen_decl, proj_gen_decl, orig_gen_args, proj_gen_args) =
        parse_pin_proj_generics(gen_slice);

    let mut where_str = String::new();
    let mut tuple_sub: Option<&[TokenTree]> = None;
    let mut brace_sub: Option<&[TokenTree]> = None;

    if !is_enum
        && let Some(sub) = toks.get(i).and_then(TokenTree::as_subtree)
        && sub.delimiter == DelimiterKind::Parenthesis
    {
        tuple_sub = Some(&sub.tokens);
        i += 1;
        if toks.get(i).is_some_and(|t| t.is_ident("where")) {
            let wstart = i;
            while i < toks.len() && !toks[i].is_punct(';') {
                i += 1;
            }
            where_str = format!(" {}", tokens_to_source(&toks[wstart..i]));
        }
    } else {
        if toks.get(i).is_some_and(|t| t.is_ident("where")) {
            let wstart = i;
            while i < toks.len()
                && !toks[i]
                    .as_subtree()
                    .is_some_and(|s| s.delimiter == DelimiterKind::Brace)
            {
                i += 1;
            }
            where_str = format!(" {}", tokens_to_source(&toks[wstart..i]));
        }
        if let Some(sub) = toks.get(i).and_then(TokenTree::as_subtree)
            && sub.delimiter == DelimiterKind::Brace
        {
            brace_sub = Some(&sub.tokens);
        }
    }

    if tuple_sub.is_none() && brace_sub.is_none() {
        return None;
    }

    let proj_name = proj_name_opt.unwrap_or_else(|| format!("__PinProj_{item_name}"));
    if from_attr && proj_ref_name_opt.is_none() {
        proj_ref_name_opt = Some(format!("__PinProjRef_{item_name}"));
    }
    if wants_anon_replace && proj_replace_name_opt.is_none() {
        proj_replace_name_opt = Some(format!("__PinProjReplace_{item_name}"));
    }

    let build_decl = |name: &str, gen_decl: &str, mode: PinProjMode| -> String {
        if is_enum {
            let body = transform_enum_variants_tt(brace_sub.unwrap_or(&[]), mode);
            format!(
                "#[allow(dead_code)]\n{cfg_attrs}{vis_str}enum {name}{gen_decl}{where_str} {body}\n"
            )
        } else if let Some(ts) = tuple_sub {
            let body = transform_tuple_fields_tt(ts, mode, true);
            format!(
                "#[allow(dead_code)]\n{cfg_attrs}{vis_str}struct {name}{gen_decl}{body}{where_str};\n"
            )
        } else {
            let body = transform_record_fields_tt(brace_sub.unwrap_or(&[]), mode, true);
            format!(
                "#[allow(dead_code)]\n{cfg_attrs}{vis_str}struct {name}{gen_decl}{where_str} {body}\n"
            )
        }
    };

    let mut out = String::new();
    out.push_str(&build_decl(&proj_name, &proj_gen_decl, PinProjMode::Mut));
    if let Some(ref ref_name) = proj_ref_name_opt {
        out.push_str(&build_decl(ref_name, &proj_gen_decl, PinProjMode::Ref));
    }
    if let Some(ref rep_name) = proj_replace_name_opt {
        out.push_str(&build_decl(rep_name, &impl_gen_decl, PinProjMode::Replace));
    }

    out.push_str(&format!(
        "{cfg_attrs}impl{impl_gen_decl} {item_name}{orig_gen_args}{where_str} {{\n"
    ));
    out.push_str(&format!(
        "    #[allow(dead_code)]\n    {vis_str}fn project<'__pin>(self: ::core::pin::Pin<&'__pin mut Self>) -> {proj_name}{proj_gen_args} {{ loop {{}} }}\n"
    ));
    if let Some(ref ref_name) = proj_ref_name_opt {
        out.push_str(&format!(
            "    #[allow(dead_code)]\n    {vis_str}fn project_ref<'__pin>(self: ::core::pin::Pin<&'__pin Self>) -> {ref_name}{proj_gen_args} {{ loop {{}} }}\n"
        ));
    }
    if let Some(ref rep_name) = proj_replace_name_opt {
        out.push_str(&format!(
            "    #[allow(dead_code)]\n    {vis_str}fn project_replace(self: ::core::pin::Pin<&mut Self>, _replacement: Self) -> {rep_name}{orig_gen_args} {{ loop {{}} }}\n"
        ));
    }
    out.push_str("}\n");
    Some(out)
}
