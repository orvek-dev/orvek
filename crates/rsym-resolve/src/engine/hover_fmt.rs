//! Hover formatting, doc-attribute / MBE doc evaluation, signature normalization,
//! and enum discriminant const-evaluation helpers.

use super::*;

pub(super) fn bare_hover(def: ResolvedDef, span: Option<(u32, u32)>) -> HoverInfo {
    HoverInfo {
        def,
        doc: None,
        container: None,
        instantiated_type: None,
        span,
    }
}

/// Return `true` when the `idx`-th field of a tuple struct signature (`struct Foo(pub i32, i32)`)
/// has unrestricted `pub` visibility (not `pub(crate)` / `pub(super)` / private).
pub(super) fn is_tuple_field_pub(sig: &str, idx: usize) -> bool {
    let Some(open_p) = sig.find('(') else {
        return false;
    };
    let Some(close_p) = find_matching_delim(sig, open_p, b'(', b')') else {
        return false;
    };
    let inner = &sig[open_p + 1..close_p];
    let fields = split_top_level_csv(inner);
    let Some(f) = fields.get(idx) else {
        return false;
    };
    let clean = clean_sig_attrs(f.trim());
    let rest = clean.trim_start();
    rest.starts_with("pub ") || rest.starts_with("pub\t")
}

/// Evaluate `#[doc = "..."]`, `#[doc = concat!(...)]`, `#[doc = include_str!(...)]`, or `///`
/// doc comments immediately preceding or inside an item starting at `item_start`.
pub(super) fn extract_leading_doc_from_src(
    src: &str,
    item_start: usize,
    current_file: &Path,
) -> Option<String> {
    let start = floor_char_boundary(src, item_start);
    let prefix = &src[..start];
    let mut blocks: Vec<String> = Vec::new();
    for line in prefix.lines().rev() {
        let t = line.trim();
        if t.is_empty() {
            if blocks.is_empty() {
                continue;
            }
            break;
        }
        if let Some(rest) = t.strip_prefix("///") {
            blocks.push(rest.strip_prefix(' ').unwrap_or(rest).to_owned());
        } else if t.starts_with("#[doc") {
            if let Some(val) = eval_doc_attr_line(t, current_file) {
                blocks.push(val);
            }
        } else if t.starts_with("#[") {
            continue;
        } else {
            break;
        }
    }
    if blocks.is_empty() {
        return None;
    }
    blocks.reverse();
    let joined = blocks.join("\n").trim().to_owned();
    (!joined.is_empty()).then_some(joined)
}

/// Evaluate `#[doc = ...]` or `doc_comment! { concat!(...), ... }` inside an item's own span.
pub(super) fn extract_doc_from_item_or_macro_call(
    slice: &str,
    current_file: &Path,
) -> Option<String> {
    let mut parts: Vec<String> = Vec::new();
    for line in slice.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("///") {
            parts.push(rest.strip_prefix(' ').unwrap_or(rest).to_owned());
        } else if t.starts_with("#[doc")
            && let Some(val) = eval_doc_attr_line(t, current_file)
        {
            parts.push(val);
        } else if let Some(val) = eval_doc_expr_value(t.trim_end_matches(','), current_file)
            && (t.starts_with("concat!") || t.starts_with("include_str!"))
        {
            parts.push(val);
        } else if t.starts_with("pub ")
            || t.starts_with("struct ")
            || t.starts_with("enum ")
            || t.starts_with("fn ")
            || t.starts_with("trait ")
            || t.starts_with("const ")
            || t.starts_with("static ")
            || t.starts_with("type ")
        {
            break;
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("\n").trim().to_owned())
    }
}

pub(super) fn eval_doc_attr_line(line: &str, current_file: &Path) -> Option<String> {
    let eq = line.find('=')?;
    let rhs = line[eq + 1..].trim();
    let rhs = rhs.strip_suffix(']')?.trim();
    eval_doc_expr_value(rhs, current_file)
}

pub(super) fn literal_token_hover_type(kind: SyntaxKind, raw: &str) -> Option<String> {
    match kind {
        SyntaxKind::STRING => Some("&'static str".to_owned()),
        SyntaxKind::C_STRING => Some("&'static {unknown}".to_owned()),
        SyntaxKind::BYTE => Some("u8".to_owned()),
        SyntaxKind::CHAR => Some("char".to_owned()),
        SyntaxKind::BYTE_STRING => {
            let len = unescaped_byte_string_len(raw)?;
            Some(format!("&'static [u8; {len}]"))
        }
        SyntaxKind::FLOAT_NUMBER => Some(
            crate::std_tables::parse_numeric_literal_suffix(raw)
                .unwrap_or("f64")
                .to_owned(),
        ),
        SyntaxKind::INT_NUMBER => Some(
            crate::std_tables::parse_numeric_literal_suffix(raw)
                .unwrap_or("i32")
                .to_owned(),
        ),
        _ => None,
    }
}

fn unescaped_byte_string_len(raw: &str) -> Option<usize> {
    if let Some((_, inner)) = rsym_parser::strip_raw_string_literal(raw, "br") {
        return Some(inner.len());
    }
    let rest = raw.strip_prefix('b')?;
    if rest.starts_with('r') {
        return None;
    }
    let inner = rest.strip_prefix('"')?.strip_suffix('"')?;
    let bytes = inner.as_bytes();
    let mut count = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            match bytes[i + 1] {
                b'x' if i + 3 < bytes.len() => {
                    count += 1;
                    i += 4;
                }
                b'\n' | b'\r' => {
                    i += 2;
                    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                        i += 1;
                    }
                }
                _ => {
                    count += 1;
                    i += 2;
                }
            }
        } else {
            count += 1;
            i += 1;
        }
    }
    Some(count)
}

pub(super) fn eval_doc_expr_value(rhs: &str, current_file: &Path) -> Option<String> {
    let r = rhs.trim();
    if let Some(lit) = r.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
        return Some(lit.to_owned());
    }
    if let Some(inner) = r
        .strip_prefix("stringify!")
        .map(str::trim_start)
        .and_then(|s| s.strip_prefix('('))
        .and_then(|s| s.strip_suffix(')'))
    {
        return Some(inner.trim().to_owned());
    }
    if let Some(inner) = r
        .strip_prefix("concat!")
        .map(str::trim_start)
        .and_then(|s| s.strip_prefix('('))
        .and_then(|s| s.strip_suffix(')'))
    {
        let mut combined = String::new();
        for part in split_top_level_csv(inner) {
            let p = part.trim();
            if p.is_empty() {
                continue;
            }
            let val = eval_doc_expr_value(p, current_file)?;
            combined.push_str(&val);
        }
        return Some(combined);
    }
    if let Some(inner) = r
        .strip_prefix("include_str!")
        .map(str::trim_start)
        .and_then(|s| s.strip_prefix('('))
        .and_then(|s| s.strip_suffix(')'))
    {
        let target = resolve_include_arg_path(inner, current_file)?;
        return fs::read_to_string(target).ok().map(|s| s.trim().to_owned());
    }
    None
}

/// Find `///` or `#[doc = "..."]` immediately preceding `def_name` inside `macro_rules! <mac_name>`.
pub(super) fn find_macro_template_doc(
    src: &str,
    mac_name: &str,
    def_name: &str,
    current_file: &Path,
) -> Option<String> {
    let pat = format!("macro_rules! {mac_name}");
    let pos = src.find(&pat)?;
    let tail = &src[pos..];
    let arrow = tail.find("=>")?;
    let body = &tail[arrow + 2..];
    let item_needle = format!("fn {def_name}");
    let item_pos = body
        .find(&item_needle)
        .or_else(|| body.find(&format!("struct {def_name}")))
        .or_else(|| body.find(&format!("enum {def_name}")))?;
    extract_leading_doc_from_src(body, item_pos, current_file)
}

/// Strip anonymous `_: ` parameter labels inside `fn(...)` pointer types (`fn(i32, _: i32)` -> `fn(i32, i32)`).
pub(super) fn strip_fn_ptr_anon_params(sig: &str) -> String {
    sig.replace("(_: ", "(").replace(", _: ", ", ")
}

pub(super) fn builtin_lint_hover_doc(lint: &str) -> Option<&'static str> {
    Some(match lint {
        "arithmetic_overflow" => "arithmetic operation overflows",
        "clippy::almost_swapped" => "Checks for `foo = bar; bar = foo` sequences.",
        "dead_code" => "detect unused, unexported items",
        "unused_variables" => "detect variables which are not used in any way",
        "unused_imports" => "imports that are never used",
        "unused_mut" => "detect mut variables which don't need to be mutable",
        "deprecated" => "detects use of deprecated items",
        "unreachable_code" => "detects unreachable code paths",
        "non_snake_case" => {
            "variables, methods, functions, lifetime parameters and modules should have snake case names"
        }
        "non_camel_case_types" => {
            "types, variants, traits and type parameters should have camel case names"
        }
        "non_upper_case_globals" => "static constants should have uppercase identifiers",
        "missing_docs" => "detects missing documentation for public members",
        _ => return None,
    })
}

pub(super) fn builtin_primitive_hover_doc(ident: &str) -> Option<&'static str> {
    Some(match ident {
        "bool" => "The boolean type.",
        "char" => "A character type (Unicode scalar value).",
        "str" => "String slice primitive type.",
        "i8" => "The 8-bit signed integer type.",
        "i16" => "The 16-bit signed integer type.",
        "i32" => "The 32-bit signed integer type.",
        "i64" => "The 64-bit signed integer type.",
        "i128" => "The 128-bit signed integer type.",
        "isize" => "The pointer-sized signed integer type.",
        "u8" => "The 8-bit unsigned integer type.",
        "u16" => "The 16-bit unsigned integer type.",
        "u32" => "The 32-bit unsigned integer type.",
        "u64" => "The 64-bit unsigned integer type.",
        "u128" => "The 128-bit unsigned integer type.",
        "usize" => "The pointer-sized unsigned integer type.",
        "f16" => "A 16-bit floating-point type.",
        "f32" => "A 32-bit floating-point type.",
        "f64" => "A 64-bit floating-point type.",
        "f128" => "A 128-bit floating-point type.",
        _ => return None,
    })
}

/// Read leading `//!` inner doc comments from a module file (`foo.rs` / `lib.rs`, bounded to first
/// 4 KiB) for `hover.mod` / `hover.module`.
pub(super) fn read_module_inner_doc(
    path: &Path,
    loc_cache: &mut EphemeralLineCache,
) -> Option<String> {
    let key = path.to_string_lossy().into_owned();
    let (src, _) = loc_cache.get_or_load(&key)?;
    let prefix = &src[..src.floor_char_boundary(src.len().min(4096))];
    let mut lines: Vec<&str> = Vec::new();
    for line in prefix.lines() {
        let t = line.trim_start();
        if let Some(rest) = t.strip_prefix("//!") {
            lines.push(rest.strip_prefix(' ').unwrap_or(rest));
        } else if (t.is_empty() || t.starts_with("#!")) && lines.is_empty() {
            continue;
        } else {
            break;
        }
    }
    if lines.is_empty() {
        None
    } else {
        Some(lines.join("\n").trim().to_owned())
    }
}

/// Builtin inert attribute documentation (`#[doc]`, `#[allow]`, `#[warn]`, `#[deny]`, `#[cfg]`, ...).
pub(super) fn builtin_inert_attr_hover(
    tok_txt: &str,
    attr_txt: &str,
) -> Option<(&'static str, &'static str)> {
    let trimmed = attr_txt.trim_start();
    let after_head = trimmed
        .strip_prefix("#![")
        .or_else(|| trimmed.strip_prefix("#["))?
        .trim_start();
    if !after_head.starts_with(tok_txt) {
        return None;
    }
    let next_ch = after_head[tok_txt.len()..].chars().next();
    if next_ch.is_some_and(|c| c.is_ascii_alphanumeric() || c == '_') {
        return None;
    }
    Some(match tok_txt {
        "doc" => (
            "#[doc]",
            "Valid forms are:\n\n* \\#\\[doc(hidden|inline|...)\\]\n* \\#\\[doc = string\\]",
        ),
        "allow" => (
            "#[allow]",
            "Valid forms are:\n\n* \\#\\[allow(lint1, lint2, ..., /*opt*/ reason = \"...\")\\]",
        ),
        "warn" => (
            "#[warn]",
            "Valid forms are:\n\n* \\#\\[warn(lint1, lint2, ..., /*opt*/ reason = \"...\")\\]",
        ),
        "deny" => (
            "#[deny]",
            "Valid forms are:\n\n* \\#\\[deny(lint1, lint2, ..., /*opt*/ reason = \"...\")\\]",
        ),
        "forbid" => (
            "#[forbid]",
            "Valid forms are:\n\n* \\#\\[forbid(lint1, lint2, ..., /*opt*/ reason = \"...\")\\]",
        ),
        "expect" => (
            "#[expect]",
            "Valid forms are:\n\n* \\#\\[expect(lint1, lint2, ..., /*opt*/ reason = \"...\")\\]",
        ),
        "cfg" => (
            "#[cfg]",
            "Conditionally compiles the annotated item based on configuration predicates.",
        ),
        "repr" => (
            "#[repr]",
            "Controls the memory layout representation of a type.",
        ),
        "inline" => (
            "#[inline]",
            "Suggests whether the compiler should inline calls to this function.",
        ),
        "must_use" => (
            "#[must_use]",
            "Issues a diagnostic if a value of this type or function result is unused.",
        ),
        "deprecated" => (
            "#[deprecated]",
            "Marks an item as deprecated and emits a warning on use.",
        ),
        _ => return None,
    })
}

/// Adjust raw-identifier escaping (`r#dyn` vs `dyn`) in a hover signature to match the
/// cursor crate's Rust edition (`raw_keyword_different_editions`).
pub(super) fn adjust_sig_raw_keyword_for_edition(
    sig: &str,
    def_name: &str,
    cursor_edition: u16,
) -> String {
    let bare = crate::sig::strip_raw_ident(def_name);
    let edition_kw = matches!(bare, "dyn" | "async" | "await" | "try" | "gen");
    if !edition_kw {
        return sig.to_owned();
    }
    let needs_raw = match bare {
        "dyn" | "async" | "await" | "try" => cursor_edition >= 2018,
        "gen" => cursor_edition >= 2024,
        _ => false,
    };
    let raw_form = format!("r#{bare}");
    if needs_raw {
        if sig.contains(&raw_form) {
            return sig.to_owned();
        }
        for kw in [
            "fn ", "struct ", "enum ", "trait ", "type ", "const ", "static ", "mod ", "union ",
        ] {
            let pat = format!("{kw}{bare}");
            if let Some(pos) = sig.find(&pat) {
                let after = pos + pat.len();
                let boundary = sig[after..]
                    .chars()
                    .next()
                    .is_none_or(|c| !(c.is_ascii_alphanumeric() || c == '_'));
                if boundary {
                    let mut out = String::with_capacity(sig.len() + 2);
                    out.push_str(&sig[..pos + kw.len()]);
                    out.push_str(&raw_form);
                    out.push_str(&sig[after..]);
                    return out;
                }
            }
        }
    } else if sig.contains(&raw_form) {
        return sig.replace(&raw_form, bare);
    }
    sig.to_owned()
}

/// Insert `: {error}` before `=` when a `static`/`const` signature lacks a type annotation
/// (`pub static BAR_ = Foo::new(...)` -> `pub static BAR_: {error} = Foo::new(...)`).
pub(super) fn insert_missing_static_const_error_type(sig: &str) -> String {
    if let Some(eq_pos) = sig.find('=') {
        let before = &sig[..eq_pos];
        if !before.contains(':') {
            let trimmed = before.trim_end();
            return format!("{trimmed}: {{error}} {}", &sig[eq_pos..]);
        }
    }
    sig.to_owned()
}

/// Find the byte index of a single bound colon `:` (NOT `::`) appearing at top-level
/// before any default `=` in a generic parameter (`T: Copy = Default` -> `Some(1)`,
/// `S = std::hash::RandomState` -> `None`).
fn find_generic_param_bound_colon(param: &str) -> Option<usize> {
    let bytes = param.as_bytes();
    let mut i = 0usize;
    let mut angle = 0i32;
    while i < bytes.len() {
        match bytes[i] {
            b'<' => angle += 1,
            b'>' if angle > 0 && !(i > 0 && bytes[i - 1] == b'-') => angle -= 1,
            b'=' if angle == 0 => return None,
            b':' if angle == 0 => {
                if bytes.get(i + 1) == Some(&b':') {
                    i += 2;
                    continue;
                }
                return Some(i);
            }
            _ => {}
        }
        i += 1;
    }
    None
}

/// Find the byte index of a top-level default `=` at angle depth 0 in a generic parameter
/// (`Copy + Clone = std::hash::RandomState`).
fn find_top_level_default_eq(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut angle = 0i32;
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'<' => angle += 1,
            b'>' if angle > 0 && !(i > 0 && bytes[i - 1] == b'-') => angle -= 1,
            b'=' if angle == 0 => return Some(i),
            _ => {}
        }
        i += 1;
    }
    None
}

/// Extract inline generic bounds from a leading `<T: Copy, U: Debug>` parameter list,
/// returning `(cleaned_header, extracted_where_preds)`.
pub(super) fn lift_inline_generic_bounds(hdr: &str) -> (String, Vec<String>) {
    let Some(open) = hdr.find('<') else {
        return (hdr.to_owned(), Vec::new());
    };
    let Some(close) = find_matching_delim(hdr, open, b'<', b'>') else {
        return (hdr.to_owned(), Vec::new());
    };
    let inner = &hdr[open + 1..close];
    if !inner.contains(':') {
        return (hdr.to_owned(), Vec::new());
    }
    let mut clean_params: Vec<String> = Vec::new();
    let mut bounds: Vec<String> = Vec::new();
    for part in split_top_level_csv(inner) {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        if p.starts_with("const ") {
            clean_params.push(p.to_owned());
            continue;
        }
        if let Some(colon_pos) = find_generic_param_bound_colon(p) {
            let pname = p[..colon_pos].trim();
            let rhs_all = p[colon_pos + 1..].trim();
            let (bnd, default_tail) = match find_top_level_default_eq(rhs_all) {
                Some(eq) => (rhs_all[..eq].trim(), Some(rhs_all[eq..].trim())),
                None => (rhs_all, None),
            };
            if let Some(def) = default_tail {
                clean_params.push(format!("{pname} {def}"));
            } else {
                clean_params.push(pname.to_owned());
            }
            if !bnd.is_empty() {
                bounds.push(format!("{pname}: {bnd}"));
            }
        } else {
            clean_params.push(p.to_owned());
        }
    }
    if bounds.is_empty() {
        return (hdr.to_owned(), Vec::new());
    }
    let mut out = String::with_capacity(hdr.len());
    out.push_str(&hdr[..open + 1]);
    out.push_str(&clean_params.join(", "));
    out.push_str(&hdr[close..]);
    (out, bounds)
}

/// Format combined `impl<T> Foo<T>\nfn foo<U>(...)` hover signature, moving inline bounds
/// on the `impl` header and item into a clean trailing `where` clause (merging cleanly if
/// `item_sig` already contains a `where` clause).
pub(super) fn format_container_and_item_sig(container: &str, item_sig: &str) -> String {
    if container.starts_with("impl<") && container.contains(':') {
        let (clean_c, impl_bounds) = lift_inline_generic_bounds(container);
        let (clean_i, item_bounds) = lift_inline_generic_bounds(item_sig);
        if !impl_bounds.is_empty() {
            let mut out = format!("{clean_c}\n{clean_i}");
            let has_where = clean_i.contains("\nwhere")
                || clean_i.contains(" where ")
                || clean_i.ends_with(" where");
            if has_where {
                let trimmed_end = out.trim_end();
                if !trimmed_end.ends_with(',') && !trimmed_end.ends_with("where") {
                    out.truncate(trimmed_end.len());
                    out.push(',');
                }
            } else {
                out.push_str("\nwhere");
            }
            for b in &item_bounds {
                out.push_str("\n    ");
                out.push_str(b);
                out.push(',');
            }
            out.push_str("\n    // Bounds from impl:");
            for b in &impl_bounds {
                out.push_str("\n    ");
                out.push_str(b);
                out.push(',');
            }
            return out;
        }
    }
    format!("{container}\n{item_sig}")
}

/// Format an evaluated integer discriminant matching rust-analyzer:
/// `0..=9` -> decimal (`8`), `>= 10` or `< 0` -> decimal + uppercase hex (`12 (0xC)`).
pub(super) fn format_discriminant_val(val: i128) -> String {
    if (0..10).contains(&val) {
        val.to_string()
    } else if val >= 10 {
        format!("{val} (0x{val:X})")
    } else {
        format!("{val} (0x{:X})", val as i32 as u32)
    }
}

/// Compact recursive-descent integer const expression evaluator for enum discriminants
/// (`1 << 3`, `(1 << 3) + (1 << 2)`, `E::A as u8 + 1`, `0xFF`, `b'a'`, `b'\n'`, `-1`).
pub(super) fn eval_const_int_expr(
    expr: &str,
    lookup: &dyn Fn(&str) -> Option<i128>,
) -> Option<i128> {
    const MAX_DEPTH: u8 = 64;
    #[derive(Clone, Debug)]
    enum Tok<'a> {
        Int(i128),
        Ident(&'a str),
        LParen,
        RParen,
        Plus,
        Minus,
        Star,
        Slash,
        Percent,
        Shl,
        Shr,
        Amp,
        Pipe,
        Caret,
        Bang,
        As,
    }
    let lexed = LexedStr::new(Edition::Edition2024, expr);
    let mut toks: Vec<Tok<'_>> = Vec::with_capacity(16);
    let mut i = 0usize;
    while i < lexed.len() {
        let k = lexed.kind(i);
        if k.is_trivia() || k == SyntaxKind::EOF {
            i += 1;
            continue;
        }
        let txt = lexed.text(i);
        match k {
            SyntaxKind::INT_NUMBER => {
                toks.push(Tok::Int(parse_rust_int_literal(txt)?));
            }
            SyntaxKind::BYTE => {
                toks.push(Tok::Int(parse_rust_byte_literal(txt)? as i128));
            }
            SyntaxKind::IDENT | SyntaxKind::SELF_TYPE_KW => {
                // Coalesce `Enum::Variant` into the final variant ident for `lookup`.
                let mut last_ident = txt;
                while i + 2 < lexed.len()
                    && lexed.kind(i + 1) == SyntaxKind::COLON
                    && lexed.kind(i + 2) == SyntaxKind::COLON
                {
                    let mut j = i + 3;
                    while j < lexed.len() && lexed.kind(j).is_trivia() {
                        j += 1;
                    }
                    if j < lexed.len() && lexed.kind(j) == SyntaxKind::IDENT {
                        last_ident = lexed.text(j);
                        i = j;
                    } else {
                        break;
                    }
                }
                toks.push(Tok::Ident(last_ident));
            }
            SyntaxKind::AS_KW => toks.push(Tok::As),
            SyntaxKind::L_PAREN => toks.push(Tok::LParen),
            SyntaxKind::R_PAREN => toks.push(Tok::RParen),
            SyntaxKind::PLUS => toks.push(Tok::Plus),
            SyntaxKind::MINUS => toks.push(Tok::Minus),
            SyntaxKind::STAR => toks.push(Tok::Star),
            SyntaxKind::SLASH => toks.push(Tok::Slash),
            SyntaxKind::PERCENT => toks.push(Tok::Percent),
            SyntaxKind::AMP => toks.push(Tok::Amp),
            SyntaxKind::PIPE => toks.push(Tok::Pipe),
            SyntaxKind::CARET => toks.push(Tok::Caret),
            SyntaxKind::BANG => toks.push(Tok::Bang),
            SyntaxKind::L_ANGLE
                if i + 1 < lexed.len() && lexed.kind(i + 1) == SyntaxKind::L_ANGLE =>
            {
                toks.push(Tok::Shl);
                i += 1;
            }
            SyntaxKind::R_ANGLE
                if i + 1 < lexed.len() && lexed.kind(i + 1) == SyntaxKind::R_ANGLE =>
            {
                toks.push(Tok::Shr);
                i += 1;
            }
            _ => return None,
        }
        i += 1;
    }
    if toks.is_empty() {
        return None;
    }
    struct Parser<'a, 'b> {
        toks: &'b [Tok<'a>],
        pos: usize,
        depth: u8,
        lookup: &'b dyn Fn(&str) -> Option<i128>,
    }
    impl<'a, 'b> Parser<'a, 'b> {
        fn peek(&self) -> Option<&Tok<'a>> {
            self.toks.get(self.pos)
        }
        fn parse_bitor(&mut self) -> Option<i128> {
            let mut v = self.parse_bitxor()?;
            while matches!(self.peek(), Some(Tok::Pipe)) {
                self.pos += 1;
                v |= self.parse_bitxor()?;
            }
            Some(v)
        }
        fn parse_bitxor(&mut self) -> Option<i128> {
            let mut v = self.parse_bitand()?;
            while matches!(self.peek(), Some(Tok::Caret)) {
                self.pos += 1;
                v ^= self.parse_bitand()?;
            }
            Some(v)
        }
        fn parse_bitand(&mut self) -> Option<i128> {
            let mut v = self.parse_shift()?;
            while matches!(self.peek(), Some(Tok::Amp)) {
                self.pos += 1;
                v &= self.parse_shift()?;
            }
            Some(v)
        }
        fn parse_shift(&mut self) -> Option<i128> {
            let mut v = self.parse_add()?;
            loop {
                match self.peek() {
                    Some(Tok::Shl) => {
                        self.pos += 1;
                        let r = self.parse_add()?;
                        v = v.checked_shl(u32::try_from(r).ok()?)?;
                    }
                    Some(Tok::Shr) => {
                        self.pos += 1;
                        let r = self.parse_add()?;
                        v = v.checked_shr(u32::try_from(r).ok()?)?;
                    }
                    _ => break,
                }
            }
            Some(v)
        }
        fn parse_add(&mut self) -> Option<i128> {
            let mut v = self.parse_mul()?;
            loop {
                match self.peek() {
                    Some(Tok::Plus) => {
                        self.pos += 1;
                        v = v.checked_add(self.parse_mul()?)?;
                    }
                    Some(Tok::Minus) => {
                        self.pos += 1;
                        v = v.checked_sub(self.parse_mul()?)?;
                    }
                    _ => break,
                }
            }
            Some(v)
        }
        fn parse_mul(&mut self) -> Option<i128> {
            let mut v = self.parse_cast()?;
            loop {
                match self.peek() {
                    Some(Tok::Star) => {
                        self.pos += 1;
                        v = v.checked_mul(self.parse_cast()?)?;
                    }
                    Some(Tok::Slash) => {
                        self.pos += 1;
                        let r = self.parse_cast()?;
                        v = v.checked_div(r)?;
                    }
                    Some(Tok::Percent) => {
                        self.pos += 1;
                        let r = self.parse_cast()?;
                        v = v.checked_rem(r)?;
                    }
                    _ => break,
                }
            }
            Some(v)
        }
        fn parse_cast(&mut self) -> Option<i128> {
            let mut v = self.parse_unary()?;
            while matches!(self.peek(), Some(Tok::As)) {
                self.pos += 1;
                let Some(Tok::Ident(ty)) = self.peek().cloned() else {
                    return None;
                };
                self.pos += 1;
                v = match ty {
                    "u8" => (v as u8) as i128,
                    "i8" => (v as i8) as i128,
                    "u16" => (v as u16) as i128,
                    "i16" => (v as i16) as i128,
                    "u32" => (v as u32) as i128,
                    "i32" => (v as i32) as i128,
                    "u64" => (v as u64) as i128,
                    "i64" => (v as i64) as i128,
                    "usize" => (v as usize) as i128,
                    "isize" => (v as isize) as i128,
                    "u128" | "i128" => v,
                    _ => return None,
                };
            }
            Some(v)
        }
        fn parse_unary(&mut self) -> Option<i128> {
            if self.depth >= MAX_DEPTH {
                return None;
            }
            self.depth += 1;
            let res = match self.peek() {
                Some(Tok::Minus) => {
                    self.pos += 1;
                    self.parse_unary()?.checked_neg()
                }
                Some(Tok::Plus) => {
                    self.pos += 1;
                    self.parse_unary()
                }
                Some(Tok::Bang) => {
                    self.pos += 1;
                    Some(!self.parse_unary()?)
                }
                _ => self.parse_primary(),
            };
            self.depth -= 1;
            res
        }
        fn parse_primary(&mut self) -> Option<i128> {
            match self.peek().cloned()? {
                Tok::Int(n) => {
                    self.pos += 1;
                    Some(n)
                }
                Tok::Ident(name) => {
                    self.pos += 1;
                    (self.lookup)(name)
                }
                Tok::LParen => {
                    if self.depth >= MAX_DEPTH {
                        return None;
                    }
                    self.depth += 1;
                    self.pos += 1;
                    let v = self.parse_bitor();
                    self.depth -= 1;
                    let v = v?;
                    if !matches!(self.peek(), Some(Tok::RParen)) {
                        return None;
                    }
                    self.pos += 1;
                    Some(v)
                }
                _ => None,
            }
        }
    }
    let mut p = Parser {
        toks: &toks,
        pos: 0,
        depth: 0,
        lookup,
    };
    let val = p.parse_bitor()?;
    (p.pos == toks.len()).then_some(val)
}

fn parse_rust_byte_literal(txt: &str) -> Option<u8> {
    let inner = txt.strip_prefix("b'")?.strip_suffix('\'')?;
    if inner.len() == 1 {
        return Some(inner.as_bytes()[0]);
    }
    match inner {
        "\\n" => Some(b'\n'),
        "\\r" => Some(b'\r'),
        "\\t" => Some(b'\t'),
        "\\0" => Some(0),
        "\\\\" => Some(b'\\'),
        "\\'" => Some(b'\''),
        "\\\"" => Some(b'"'),
        _ => {
            let hex = inner.strip_prefix("\\x")?;
            u8::from_str_radix(hex, 16).ok()
        }
    }
}

fn parse_rust_int_literal(raw: &str) -> Option<i128> {
    let mut s = raw;
    for suf in [
        "usize", "isize", "u128", "i128", "u64", "i64", "u32", "i32", "u16", "i16", "u8", "i8",
    ] {
        if let Some(stripped) = s.strip_suffix(suf) {
            s = stripped;
            break;
        }
    }
    let clean: String = s.chars().filter(|&c| c != '_').collect();
    if let Some(hex) = clean
        .strip_prefix("0x")
        .or_else(|| clean.strip_prefix("0X"))
    {
        i128::from_str_radix(hex, 16).ok()
    } else if let Some(bin) = clean
        .strip_prefix("0b")
        .or_else(|| clean.strip_prefix("0B"))
    {
        i128::from_str_radix(bin, 2).ok()
    } else if let Some(oct) = clean
        .strip_prefix("0o")
        .or_else(|| clean.strip_prefix("0O"))
    {
        i128::from_str_radix(oct, 8).ok()
    } else {
        clean.parse::<i128>().ok()
    }
}

/// Extract the explicit discriminant expression after `=` on an enum variant source slice,
/// strictly ignoring any `=` inside leading outer attributes (`#[serde(rename = "foo")]`,
/// `#[cfg(feature = "x")]`, `#[doc = "..."]`).
pub(super) fn extract_variant_discriminant_expr(raw_variant: &str) -> Option<String> {
    let trimmed = raw_variant.trim().trim_end_matches(',').trim();
    if !trimmed.contains('=') {
        return None;
    }
    let lexed = LexedStr::new(Edition::Edition2024, trimmed);
    let mut i = 0usize;
    let mut seen_name = false;
    let mut delim_depth = 0i32;
    while i < lexed.len() {
        let k = lexed.kind(i);
        if k.is_trivia() || k == SyntaxKind::EOF {
            i += 1;
            continue;
        }
        if !seen_name {
            // Skip leading `#[...]` attributes before the variant identifier.
            if k == SyntaxKind::POUND {
                i += 1;
                while i < lexed.len() && lexed.kind(i).is_trivia() {
                    i += 1;
                }
                if i < lexed.len() && lexed.kind(i) == SyntaxKind::L_BRACK {
                    let mut bd = 1i32;
                    i += 1;
                    while i < lexed.len() && bd > 0 {
                        match lexed.kind(i) {
                            SyntaxKind::L_BRACK => bd += 1,
                            SyntaxKind::R_BRACK => bd -= 1,
                            _ => {}
                        }
                        i += 1;
                    }
                    continue;
                }
            }
            if k == SyntaxKind::IDENT {
                seen_name = true;
            }
            i += 1;
            continue;
        }
        match k {
            SyntaxKind::L_PAREN | SyntaxKind::L_CURLY | SyntaxKind::L_BRACK => delim_depth += 1,
            SyntaxKind::R_PAREN | SyntaxKind::R_CURLY | SyntaxKind::R_BRACK => {
                delim_depth = (delim_depth - 1).max(0);
            }
            SyntaxKind::EQ if delim_depth == 0 => {
                let eq_end = lexed.text_range(i).end;
                let expr = trimmed.get(eq_end..)?.trim();
                return (!expr.is_empty()).then(|| expr.to_owned());
            }
            _ => {}
        }
        i += 1;
    }
    None
}

/// Extract leading docs preceding `item_start`, also expanding user-defined macros inside
/// `#[doc = my_macro!(...)]` using `rsym_mbe` (`test_hover_doc_attr_user_macro_returning_string`).
pub(super) fn extract_leading_doc_from_src_with_macros(
    src: &str,
    item_start: usize,
    current_file: &Path,
) -> Option<String> {
    if let Some(doc) = extract_leading_doc_from_src(src, item_start, current_file) {
        return Some(doc);
    }
    let start = floor_char_boundary(src, item_start);
    let prefix = &src[..start];
    let mut blocks: Vec<String> = Vec::new();
    for line in prefix.lines().rev() {
        let t = line.trim();
        if t.is_empty() {
            if blocks.is_empty() {
                continue;
            }
            break;
        }
        if t.starts_with("#[doc")
            && let Some(eq) = t.find('=')
            && let Some(rhs) = t[eq + 1..].trim().strip_suffix(']').map(str::trim)
            && let Some(bang) = rhs.find('!')
        {
            let mname = rhs[..bang].trim().rsplit("::").next().unwrap_or("").trim();
            let after_bang = rhs[bang + 1..].trim();
            if after_bang.len() >= 2
                && let Some(args_inner) = after_bang
                    .strip_prefix('(')
                    .and_then(|s| s.strip_suffix(')'))
                    .or_else(|| {
                        after_bang
                            .strip_prefix('{')
                            .and_then(|s| s.strip_suffix('}'))
                    })
                    .or_else(|| {
                        after_bang
                            .strip_prefix('[')
                            .and_then(|s| s.strip_suffix(']'))
                    })
                && let Some(mdef) = parse_local_macro_def_in_src(src, mname)
                && let Some(expanded) = mdef.expand_str(args_inner)
                && let Some(val) = eval_doc_expr_value(&expanded, current_file)
            {
                blocks.push(val);
            }
        } else if t.starts_with("#[") {
            continue;
        } else {
            break;
        }
    }
    if blocks.is_empty() {
        return None;
    }
    blocks.reverse();
    let joined = blocks.join("\n").trim().to_owned();
    (!joined.is_empty()).then_some(joined)
}

/// Parse a `macro_rules! <mac_name> { ... }` definition directly from `src`.
pub(super) fn parse_local_macro_def_in_src(
    src: &str,
    mac_name: &str,
) -> Option<rsym_mbe::MacroDef> {
    let pat = format!("macro_rules! {mac_name}");
    let pos = src.find(&pat)?;
    let tail = &src[pos..];
    let open = tail.find(['{', '(', '['])?;
    let (ob, cb) = match tail.as_bytes()[open] {
        b'{' => (b'{', b'}'),
        b'(' => (b'(', b')'),
        b'[' => (b'[', b']'),
        _ => return None,
    };
    let close = find_matching_delim(tail, open, ob, cb)?;
    rsym_mbe::MacroDef::parse(
        mac_name.to_owned(),
        &tail[..=close],
        "crate".to_owned(),
        false,
    )
}

/// Expand a macro call slice (`bar!(Bar)`) using `rsym_mbe` and extract the evaluated
/// `///` / `#[doc = concat!(..., stringify!(Bar))]` doc comment preceding `def_name`.
pub(super) fn expand_and_find_macro_item_doc(
    full_src: &str,
    call_slice: &str,
    mac_name: &str,
    def_name: &str,
    current_file: &Path,
) -> Option<String> {
    let mdef = parse_local_macro_def_in_src(full_src, mac_name)?;
    let bang = call_slice.find('!')?;
    let after = call_slice[bang + 1..].trim_start();
    let open_b = *after.as_bytes().first()?;
    let close_b = match open_b {
        b'(' => b')',
        b'{' => b'}',
        b'[' => b']',
        _ => return None,
    };
    let close_pos = find_matching_delim(after, 0, open_b, close_b)?;
    let args_inner = &after[1..close_pos];
    let expanded = mdef.expand_str(args_inner)?;
    let clean_name = crate::sig::strip_raw_ident(def_name);
    for kw in [
        "fn", "struct", "enum", "trait", "const", "static", "type", "mod", "union",
    ] {
        let needle = format!("{kw} {clean_name}");
        if let Some(pos) = expanded.find(&needle)
            && let Some(doc) = extract_doc_before_pos_in_expanded(&expanded, pos, current_file)
        {
            return Some(doc);
        }
    }
    None
}

/// Extract `///` or `#[doc = ...]` immediately preceding `item_pos` in a single-line or
/// multi-line MBE-expanded token stream (handles `#[doc = concat!(...)] fn foo(...)`),
/// strictly stopping at item boundaries so earlier items' docs are never stolen.
pub(super) fn extract_doc_before_pos_in_expanded(
    expanded: &str,
    item_pos: usize,
    current_file: &Path,
) -> Option<String> {
    if let Some(doc) = extract_leading_doc_from_src(expanded, item_pos, current_file) {
        return Some(doc);
    }
    // MBE `expand_str` may flatten attributes and item onto one line:
    // `# [ doc = concat ! ( ... ) ] pub unsafe async fn foo`.
    // Walk backward strictly over contiguous outer attributes & item qualifiers preceding `item_pos`.
    let mut cursor = expanded[..item_pos].trim_end();
    // Peel optional trailing item qualifiers (`pub`, `pub(...)`, `unsafe`, `async`, `const`, `extern "..."`).
    loop {
        let before = cursor;
        for kw in ["unsafe", "async", "const", "default", "pub"] {
            if let Some(rest) = cursor.strip_suffix(kw)
                && rest
                    .chars()
                    .last()
                    .is_none_or(|c| !(c.is_ascii_alphanumeric() || c == '_'))
            {
                cursor = rest.trim_end();
            }
        }
        if let Some(rp) = cursor.strip_suffix(')') {
            // `pub(crate)` / `pub(super)` / `pub(in ...)`
            let mut depth = 1i32;
            let mut open_idx = None;
            for (idx, b) in rp.bytes().enumerate().rev() {
                match b {
                    b')' => depth += 1,
                    b'(' => {
                        depth -= 1;
                        if depth == 0 {
                            open_idx = Some(idx);
                            break;
                        }
                    }
                    _ => {}
                }
            }
            if let Some(oi) = open_idx {
                let pre = rp[..oi].trim_end();
                if let Some(after_pub) = pre.strip_suffix("pub")
                    && after_pub
                        .chars()
                        .last()
                        .is_none_or(|c| !(c.is_ascii_alphanumeric() || c == '_'))
                {
                    cursor = after_pub.trim_end();
                }
            }
        }
        if cursor.len() == before.len() {
            break;
        }
    }

    let mut parts: Vec<String> = Vec::new();
    while let Some(without_rb) = cursor.strip_suffix(']') {
        let mut depth = 1i32;
        let mut open_brack = None;
        for (idx, b) in without_rb.bytes().enumerate().rev() {
            match b {
                b']' => depth += 1,
                b'[' => {
                    depth -= 1;
                    if depth == 0 {
                        open_brack = Some(idx);
                        break;
                    }
                }
                _ => {}
            }
        }
        let Some(ob) = open_brack else {
            break;
        };
        let pre = without_rb[..ob].trim_end();
        let Some(before_pound) = pre.strip_suffix('#') else {
            break;
        };
        let inner = without_rb[ob + 1..].trim();
        if let Some(rest) = inner.strip_prefix("doc")
            && let Some((_, rhs)) = rest.split_once('=')
        {
            let norm_rhs = normalize_mbe_doc_expr(rhs);
            if let Some(val) = eval_doc_expr_value(&norm_rhs, current_file) {
                parts.push(val);
            }
        }
        cursor = before_pound.trim_end();
    }
    if parts.is_empty() {
        return None;
    }
    parts.reverse();
    Some(parts.join("\n"))
}

/// Collapse MBE token spacing around `!` (`concat ! (` -> `concat!(`, `stringify ! (` -> `stringify!(`).
fn normalize_mbe_doc_expr(raw: &str) -> String {
    raw.replace(" ! (", "!(")
        .replace(" !(", "!(")
        .replace("! (", "!(")
        .trim()
        .to_owned()
}

impl NavEngine {
    /// Evaluate explicit or implicit enum variant discriminants (`One = 0`, `A = 8`, `A = 12 (0xC)`,
    /// `B = E::A as u8 + 1` -> `B = 2`, `B` after `A = 4` -> `B = 5`, invalid `A = {}` -> `A = {}`).
    pub(super) fn format_enum_variant_discriminant(
        &self,
        target_id: GlobalDefId,
        def: &mut ResolvedDef,
        overlay: Option<&DirtyOverlay>,
        loc_cache: &mut EphemeralLineCache,
    ) {
        let sig_before_eq = def
            .signature
            .split('=')
            .next()
            .unwrap_or(&def.signature)
            .trim();
        // Only unit / C-like variants (no tuple `(...)` or struct `{...}` payload before `=`).
        if sig_before_eq.contains('(') || sig_before_eq.contains('{') {
            return;
        }
        let Some(tinfo) = self.resolver.def_info(target_id, overlay) else {
            return;
        };
        let Some(enum_gid) = tinfo.parent_def else {
            return;
        };
        if self.resolver.def_kind(enum_gid, overlay) != Some(DefKind::Enum) {
            return;
        }
        let Some((vsrc_arc, _)) = loc_cache.get_or_load(&def.location.file) else {
            return;
        };
        let vsrc = Arc::clone(vsrc_arc);
        let children = self.resolver.direct_children_fast(enum_gid, overlay);
        let mut next_disc: Option<i128> = Some(0);
        let mut prev_vals: FxHashMap<String, i128> = FxHashMap::default();
        for ch in children {
            let Some(ci) = self.resolver.def_info(ch, overlay) else {
                continue;
            };
            if ci.kind != DefKind::Variant {
                continue;
            }
            let raw_expr: Option<String> = self
                .def_file_and_span(ch, overlay)
                .and_then(|(_, bs, bl, _)| {
                    let s = bs as usize;
                    let e = (bs.saturating_add(bl) as usize).min(vsrc.len());
                    if s < e && vsrc.is_char_boundary(s) && vsrc.is_char_boundary(e) {
                        extract_variant_discriminant_expr(&vsrc[s..e])
                    } else {
                        None
                    }
                })
                .or_else(|| extract_variant_discriminant_expr(&ci.signature));
            let vname = crate::sig::strip_raw_ident(&ci.name).to_owned();
            if let Some(expr) = raw_expr {
                let eval_val = eval_const_int_expr(&expr, &|k| prev_vals.get(k).copied());
                if let Some(val) = eval_val {
                    prev_vals.insert(vname, val);
                    next_disc = val.checked_add(1);
                    if ch == target_id {
                        def.signature =
                            format!("{sig_before_eq} = {}", format_discriminant_val(val));
                        return;
                    }
                } else {
                    next_disc = None;
                    if ch == target_id {
                        def.signature = format!("{sig_before_eq} = {expr}");
                        return;
                    }
                }
            } else if let Some(val) = next_disc {
                prev_vals.insert(vname, val);
                next_disc = val.checked_add(1);
                if ch == target_id {
                    def.signature = format!("{sig_before_eq} = {}", format_discriminant_val(val));
                    return;
                }
            } else if ch == target_id {
                return;
            }
        }
    }

    /// When hovering a macro argument identifier (`m!(abc$0)`) that expands into multiple item
    /// declarations with doc comments (`/// Outer` + `/// Inner`), aggregate all expanded docs
    /// (matches rust-analyzer `hover_shows_all_macro_descends`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn collect_macro_descend_hover_docs(
        &self,
        tree: &SyntaxTree,
        crate_id: u16,
        file_id: u16,
        src: &str,
        byte_offset: u32,
        overlay: Option<&DirtyOverlay>,
        loc_cache: &mut EphemeralLineCache,
    ) -> Option<String> {
        let mut tok_id = tree.find_token_at(byte_offset)?;
        if tree.tokens[tok_id as usize].kind != SyntaxKind::IDENT
            && byte_offset > 0
            && let Some(prev) = tree.find_token_at(byte_offset - 1)
            && tree.tokens[prev as usize].kind == SyntaxKind::IDENT
        {
            tok_id = prev;
        }
        let tok = tree.tokens[tok_id as usize];
        if tok.kind != SyntaxKind::IDENT {
            return None;
        }
        let ident = crate::sig::strip_raw_ident(tree.raw_tok_text(src, tok_id));
        let mc_nid = tree
            .ancestors(tok.parent)
            .into_iter()
            .find(|&a| tree.nodes[a as usize].kind == SyntaxKind::MACRO_CALL)?;
        let path_nid = tree.find_child(mc_nid, SyntaxKind::PATH)?;
        let tt_nid = tree.find_child(mc_nid, SyntaxKind::TOKEN_TREE)?;
        let (mac_segs, is_global) = crate::cursor::extract_path_segments(tree, src, path_nid);
        let (from_mod, inline_path, enclosing_item) =
            self.scope_context_at(crate_id, file_id, byte_offset, overlay)?;
        let seg_refs: Vec<&str> = mac_segs.iter().map(String::as_str).collect();
        let mac_gid = self
            .resolver
            .resolve_path_with_overlay(
                crate_id,
                from_mod,
                &inline_path,
                enclosing_item,
                &seg_refs,
                is_global,
                0,
                overlay,
            )
            .into_iter()
            .find(|&gid| self.resolver.def_kind(gid, overlay) == Some(DefKind::MacroRules))?;
        let mac_rd = self.format_resolved_def(mac_gid, overlay, loc_cache)?;
        let (mac_src_arc, _) = loc_cache.get_or_load(&mac_rd.location.file)?;
        let mac_src_arc = Arc::clone(mac_src_arc);
        let mdef = parse_local_macro_def_in_src(&mac_src_arc, &mac_rd.name)?;
        let tt_node = &tree.nodes[tt_nid as usize];
        let tt_s = tt_node.byte_start as usize;
        let tt_e = (tt_node.byte_end as usize).min(src.len());
        if tt_e < tt_s + 2 {
            return None;
        }
        let expanded = mdef.expand_str(src.get(tt_s + 1..tt_e - 1)?)?;
        let cur_file = Path::new(&mac_rd.location.file);
        // Also collect docs from the raw macro template if MBE stripped `///` comments!
        let mut docs: Vec<String> = Vec::new();
        for source_text in [expanded.as_str(), &*mac_src_arc] {
            let needles = [
                format!("fn {ident}"),
                format!("struct {ident}"),
                format!("enum {ident}"),
                "fn $".to_owned(),
            ];
            for needle in &needles {
                if needle == "fn $" && std::ptr::eq(source_text, expanded.as_str()) {
                    continue;
                }
                if needle != "fn $" && !std::ptr::eq(source_text, expanded.as_str()) {
                    continue;
                }
                let mut search_from = 0usize;
                while let Some(rel) = source_text[search_from..].find(needle.as_str()) {
                    let abs = search_from + rel;
                    if let Some(d) = extract_doc_before_pos_in_expanded(source_text, abs, cur_file)
                        && !docs.contains(&d)
                    {
                        docs.push(d);
                    }
                    search_from = abs + needle.len();
                }
            }
            if !docs.is_empty() {
                break;
            }
        }
        (!docs.is_empty()).then(|| docs.join("\n\n---\n\n"))
    }
}
