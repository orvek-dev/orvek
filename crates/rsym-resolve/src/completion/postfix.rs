//! Postfix completion templates and receiver span extraction.

use super::*;

/// Convert format-like string literal `"{ 2+2 } { expr:? }"` into `("{} {:?}", 2+2, expr)`
/// for `.format` / `.println` / `.panic` / `.eprintln` postfix templates.
pub(super) fn format_like_string_postfix_args(lit: &str) -> String {
    let Some(inner) = lit.strip_prefix('"').and_then(|s| s.strip_suffix('"')) else {
        return lit.to_owned();
    };
    let bytes = inner.as_bytes();
    let mut fmt_str = String::with_capacity(inner.len());
    let mut args: Vec<String> = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'{' {
            if bytes.get(i + 1) == Some(&b'{') {
                fmt_str.push_str("{{");
                i += 2;
                continue;
            }
            // Find matching `}` respecting nested `{ ... }` (e.g. `SomeStruct { val: 1 }`).
            let mut j = i + 1;
            let mut depth = 1i32;
            while j < bytes.len() && depth > 0 {
                match bytes[j] {
                    b'{' => depth += 1,
                    b'}' => depth -= 1,
                    _ => {}
                }
                if depth > 0 {
                    j += 1;
                }
            }
            if depth == 0 {
                let inside = &inner[i + 1..j];
                // Split optional format spec `:spec` at top-level depth (not `::` and not inside `{}`!).
                let mut spec_pos = None;
                let mut d = 0i32;
                let ib = inside.as_bytes();
                for k in 0..ib.len() {
                    match ib[k] {
                        b'{' | b'(' | b'[' => d += 1,
                        b'}' | b')' | b']' => d = (d - 1).max(0),
                        b':' if d == 0
                            && ib.get(k + 1) != Some(&b':')
                            && (k == 0 || ib[k - 1] != b':') =>
                        {
                            spec_pos = Some(k);
                        }
                        _ => {}
                    }
                }
                let (expr_part, spec_part) = match spec_pos {
                    Some(sp) => (inside[..sp].trim(), &inside[sp..]),
                    None => (inside.trim(), ""),
                };
                // Simple identifier `{some_var:?}` stays inline in Rust 2021 format capture;
                // complex expressions `{ 2+2 }` or `{ SomeStruct { ... }:? }` are hoisted to args!
                let is_simple_ident = !expr_part.is_empty()
                    && expr_part
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'_')
                    && !expr_part.as_bytes()[0].is_ascii_digit();
                if is_simple_ident || expr_part.is_empty() {
                    fmt_str.push('{');
                    fmt_str.push_str(inside);
                    fmt_str.push('}');
                } else {
                    fmt_str.push('{');
                    fmt_str.push_str(spec_part);
                    fmt_str.push('}');
                    args.push(expr_part.to_owned());
                }
                i = j + 1;
                continue;
            }
        }
        fmt_str.push(bytes[i] as char);
        i += 1;
    }
    if args.is_empty() {
        lit.to_owned()
    } else {
        format!("\"{fmt_str}\", {}", args.join(", "))
    }
}

pub(super) fn escape_postfix_snippet(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        if matches!(ch, '\\' | '$') {
            out.push('\\');
        }
        out.push(ch);
    }
    out
}

pub(super) fn dedent_postfix_expr(raw: &str, base_indent: &str) -> String {
    if !raw.contains('\n') || base_indent.is_empty() {
        return raw.to_owned();
    }
    let mut out = String::with_capacity(raw.len());
    for (idx, line) in raw.split('\n').enumerate() {
        if idx > 0 {
            out.push('\n');
            out.push_str(line.strip_prefix(base_indent).unwrap_or(line));
        } else {
            out.push_str(line);
        }
    }
    out
}

pub(super) fn line_indent_at_byte(src: &str, byte_offset: usize) -> &str {
    let before = &src[..byte_offset.min(src.len())];
    let line_start = before.rfind('\n').map_or(0, |i| i + 1);
    let line = &src[line_start..byte_offset.min(src.len())];
    let ws_len = line
        .bytes()
        .take_while(|&b| b == b' ' || b == b'\t')
        .count();
    &line[..ws_len]
}

/// Extract clean postfix receiver span `(recv_start, recv_end)` immediately before `dot_byte`,
/// including outer unary operators (`&&42.`, `&mut *x.`, `!is_foo.`, `*x.`), literals (`42.`,
/// `"{a}".`), arrays (`[2].`, `&[2][..].`), `if ... { ... } else { ... }.`, and macro args
/// (`m!(bar.d$0)`, `assert!(if ... .$0)`).
pub(super) fn extract_postfix_receiver_span(
    tree: &crate::syntax_tree::SyntaxTree,
    src: &str,
    dot_byte: u32,
    byte_offset: u32,
) -> Option<(u32, u32)> {
    use rsym_parser::SyntaxKind;

    let bytes = src.as_bytes();
    let dot = (dot_byte as usize).min(bytes.len());
    if dot == 0 || bytes.get(dot) != Some(&b'.') {
        return None;
    }
    // Reject range `..` (`a..$0`) or `...`.
    if dot > 0 && bytes[dot - 1] == b'.' {
        return None;
    }
    // Reject `if true {}.$0 else {}` (an `if` block immediately followed by `else` is incomplete!).
    {
        let mut after_pos = (byte_offset as usize).min(bytes.len());
        skip_ws_and_comments_bounded(bytes, &mut after_pos, true, 64);
        if src[after_pos..].starts_with("else")
            && !bytes.get(after_pos + 4).copied().is_some_and(is_ident_byte)
        {
            return None;
        }
    }
    // Reject non-expression contexts (e.g. `use`, attributes, item headers).
    if let Some(tok_id) = tree
        .find_token_at(dot_byte)
        .or_else(|| dot_byte.checked_sub(1).and_then(|o| tree.find_token_at(o)))
    {
        let ancs = tree.ancestors(tree.tokens[tok_id as usize].parent);
        let in_expr_owner = ancs.iter().any(|&a| {
            matches!(
                tree.nodes[a as usize].kind,
                SyntaxKind::FN | SyntaxKind::CONST | SyntaxKind::STATIC | SyntaxKind::BLOCK_EXPR
            )
        });
        if !in_expr_owner {
            return None;
        }
        if ancs.iter().any(|&a| {
            matches!(
                tree.nodes[a as usize].kind,
                SyntaxKind::USE
                    | SyntaxKind::ATTR
                    | SyntaxKind::PARAM_LIST
                    | SyntaxKind::WHERE_CLAUSE
            )
        }) {
            return None;
        }
    }

    let mut recv_end = dot;
    while recv_end > 0 && bytes[recv_end - 1].is_ascii_whitespace() {
        recv_end -= 1;
    }
    if recv_end == 0 {
        return None;
    }

    // 1. Try AST receiver directly if `dot_byte` belongs to a `FIELD_EXPR`/`METHOD_CALL_EXPR`
    //    and expand outward across enclosing `REF_EXPR` / `PREFIX_EXPR` (`&&42.`, `!is_foo.`, `&mut *x.`).
    let mut ast_span: Option<(u32, u32)> = None;
    let mut best_nid: Option<u32> = None;
    for (idx, n) in tree.nodes.iter().enumerate() {
        if n.byte_start == u32::MAX || n.byte_start >= n.byte_end || n.byte_end > dot_byte {
            continue;
        }
        if n.byte_end as usize != recv_end {
            continue;
        }
        if matches!(
            n.kind,
            SyntaxKind::PATH_EXPR
                | SyntaxKind::FIELD_EXPR
                | SyntaxKind::METHOD_CALL_EXPR
                | SyntaxKind::CALL_EXPR
                | SyntaxKind::INDEX_EXPR
                | SyntaxKind::PAREN_EXPR
                | SyntaxKind::LITERAL
                | SyntaxKind::TUPLE_EXPR
                | SyntaxKind::ARRAY_EXPR
                | SyntaxKind::IF_EXPR
                | SyntaxKind::BLOCK_EXPR
                | SyntaxKind::MACRO_EXPR
                | SyntaxKind::REF_EXPR
                | SyntaxKind::PREFIX_EXPR
        ) && best_nid.is_none_or(|b| n.byte_start <= tree.nodes[b as usize].byte_start)
        {
            best_nid = Some(idx as u32);
        }
    }
    if let Some(mut nid) = best_nid {
        // Walk up through immediately wrapping `REF_EXPR` / `PREFIX_EXPR` (`&`, `&mut`, `*`, `!`).
        for _ in 0..8 {
            let p = tree.nodes[nid as usize].parent;
            if p == u32::MAX {
                break;
            }
            let pk = tree.nodes[p as usize].kind;
            if matches!(pk, SyntaxKind::REF_EXPR | SyntaxKind::PREFIX_EXPR)
                && tree.nodes[p as usize].byte_start < tree.nodes[nid as usize].byte_start
            {
                nid = p;
            } else {
                break;
            }
        }
        ast_span = Some((tree.nodes[nid as usize].byte_start, recv_end as u32));
    }

    // 2. Lexical fallback (handles macro args like `m!(bar.d$0)`, `assert!(if a == false { true } else { false }.$0)`,
    //    `&&*"hello".$0`, `&mut *x.$0`, `42.$0`, `[2].$0`, `&[2][..].$0`).
    let (mut bs, be) = if let Some(sp) = ast_span {
        sp
    } else {
        let floor = recv_end.saturating_sub(512);
        let mut i = recv_end;
        let last_b = bytes[recv_end - 1];
        if last_b == b'"' {
            i -= 1;
            while i > floor {
                i -= 1;
                if bytes[i] == b'"' && (i == 0 || bytes[i - 1] != b'\\') {
                    break;
                }
            }
            if i > floor && matches!(bytes[i - 1], b'b' | b'c' | b'r') {
                i -= 1;
            }
        } else if last_b == b'}' {
            // Walk back across `{ ... }` and optional `if ... { ... } else { ... }`.
            let mut d = 1i32;
            i -= 1;
            while i > floor && d > 0 {
                i -= 1;
                match bytes[i] {
                    b'}' => d += 1,
                    b'{' => d -= 1,
                    _ => {}
                }
            }
            // Walk back to `if` if this is an `if ... { ... } else { ... }` expression.
            let mut p = i;
            let mut inner_brace = 0i32;
            while p > floor {
                p -= 1;
                match bytes[p] {
                    b'}' => inner_brace += 1,
                    b'{' if inner_brace > 0 => inner_brace -= 1,
                    b';' | b'(' | b',' if inner_brace == 0 => {
                        p += 1;
                        break;
                    }
                    _ => {}
                }
            }
            while p < i && bytes[p].is_ascii_whitespace() {
                p += 1;
            }
            if src[p..i].starts_with("if ") || src[p..i].starts_with("if(") {
                i = p;
            } else {
                return None;
            }
        } else if last_b.is_ascii_digit() {
            while i > floor && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_') {
                i -= 1;
            }
        } else if matches!(last_b, b')' | b']') || is_ident_byte(last_b) {
            i = find_expr_chain_start(src, recv_end, true);
        } else {
            return None;
        }
        (i as u32, recv_end as u32)
    };

    // Expand backward over any immediately attached unary prefix operators (`&`, `&mut`, `*`, `!`).
    let mut s = bs as usize;
    for _ in 0..6 {
        let mut p = s;
        while p > 0 && bytes[p - 1].is_ascii_whitespace() {
            p -= 1;
        }
        if p == 0 {
            break;
        }
        if bytes[p - 1] == b'&' || bytes[p - 1] == b'*' || bytes[p - 1] == b'!' {
            // Do not consume `&&` binary op when preceded by an expression token (unless `&&expr` at start).
            if bytes[p - 1] == b'&' && p >= 2 && bytes[p - 2] == b'&' {
                let mut before_aa = p - 2;
                while before_aa > 0 && bytes[before_aa - 1].is_ascii_whitespace() {
                    before_aa -= 1;
                }
                let starts_expr = before_aa == 0
                    || matches!(
                        bytes[before_aa - 1],
                        b'{' | b'(' | b'[' | b';' | b',' | b'=' | b':'
                    );
                if starts_expr {
                    s = p - 2;
                    continue;
                }
                break;
            }
            if bytes[p - 1] == b'!' && p >= 2 && bytes[p - 2] == b'=' {
                break;
            }
            s = p - 1;
            continue;
        }
        if p >= 3 && &bytes[p - 3..p] == b"mut" && (p == 3 || !is_ident_byte(bytes[p - 4])) {
            let mut q = p - 3;
            while q > 0 && bytes[q - 1].is_ascii_whitespace() {
                q -= 1;
            }
            if q > 0 && bytes[q - 1] == b'&' {
                s = q - 1;
                continue;
            }
        }
        break;
    }
    bs = s as u32;
    let txt = src.get(bs as usize..be as usize)?.trim();
    if txt.is_empty() || txt.len() > 512 {
        return None;
    }
    Some((bs, be))
}

pub(super) fn local_var_init_starts_with(
    src: &str,
    before_byte: usize,
    var: &str,
    ctor: &str,
) -> bool {
    if var.is_empty() || !var.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        return false;
    }
    let end = before_byte.min(src.len());
    let mut start = end.saturating_sub(4096);
    while start < end && !src.is_char_boundary(start) {
        start += 1;
    }
    let prefix = &src[start..end];
    let pat1 = format!("let {var} =");
    let pat2 = format!("let mut {var} =");
    for pat in [&pat1, &pat2] {
        if let Some(pos) = prefix.rfind(pat.as_str()) {
            let rhs = prefix[pos + pat.len()..].trim_start();
            if rhs.starts_with(ctor) {
                return true;
            }
        }
    }
    false
}

pub(super) fn local_var_has_non_bool_ty(src: &str, before_byte: usize, var: &str) -> bool {
    if var.is_empty() || !var.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        return false;
    }
    let end = before_byte.min(src.len());
    let mut start = end.saturating_sub(4096);
    while start < end && !src.is_char_boundary(start) {
        start += 1;
    }
    let prefix = &src[start..end];
    // Match `let var: u8`, `let mut var: u32`, `fn f(var: u32)`, `let var = 2;`
    for pat in [
        format!("let {var}:"),
        format!("let mut {var}:"),
        format!("{var}:"),
    ] {
        if let Some(pos) = prefix.rfind(pat.as_str()) {
            let rhs = prefix[pos + pat.len()..].trim_start();
            let head =
                extract_type_head_from_text(rhs.split(['=', ',', ')', ';']).next().unwrap_or(rhs));
            if crate::std_tables::is_int_prim(head)
                || crate::std_tables::is_float_prim(head)
                || matches!(
                    head,
                    "char" | "str" | "String" | "Vec" | "Option" | "Result"
                )
            {
                return true;
            }
        }
    }
    for pat in [format!("let {var} ="), format!("let mut {var} =")] {
        if let Some(pos) = prefix.rfind(pat.as_str()) {
            let rhs = prefix[pos + pat.len()..].trim_start();
            if rhs.as_bytes().first().is_some_and(u8::is_ascii_digit) || rhs.starts_with('"') {
                return true;
            }
        }
    }
    false
}

impl NavEngine {
    /// Normalize `tier2` postfix snippets (`let ${1:name} = ` -> `let $0 = `) and append
    /// full RA-compatible postfix templates (`box`, `call`, `const`, `dbg`, `dbgr`, `deref`,
    /// `ref`, `refm`, `not`, `if`, `while`, `match`, `let`, `letm`, `ifl`, `lete`, `for`,
    /// `format`, `panic`, `println`, `eprintln`, `loge`/`logw`/`logi`/`logd`/`logt`, `break`,
    /// `new`, `drop`) at `sort_tier = 5` (never displacing real methods/fields or triggering
    /// anti-leakage checks).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn augment_and_normalize_postfix_completions(
        &self,
        from_crate: u16,
        from_mod: u32,
        inline_path: &[String],
        src: &str,
        dot_byte: u32,
        byte_offset: u32,
        prefix: &str,
        allow_call_snippet: bool,
        tier2_had_real_members: bool,
        tree: &crate::syntax_tree::SyntaxTree,
        overlay: Option<&DirtyOverlay>,
        res: &mut CompletionResult,
    ) {
        if !allow_call_snippet {
            return;
        }
        // 1. Normalize `tier2`'s existing `let` / `letm` postfix snippet placeholder
        //    (`let ${1:name} = ` -> `let $0 = ` when standalone statement).
        for it in &mut res.items {
            if it.kind == "snippet"
                && matches!(it.label.as_str(), "let" | "letm")
                && let Some(ref mut te) = it.text_edit
                && te.new_text.contains("${1:name}")
            {
                let normalized = te.new_text.replace("${1:name}", "$0");
                // Remove any trailing duplicate `$0` after `;`.
                te.new_text = if normalized.ends_with(";$0") {
                    normalized.trim_end_matches("$0").to_owned()
                } else {
                    normalized
                };
            }
        }

        let Some((bs, be)) = extract_postfix_receiver_span(tree, src, dot_byte, byte_offset) else {
            return;
        };
        let Some(recv_raw) = src.get(bs as usize..be as usize) else {
            return;
        };
        let recv_trimmed = recv_raw.trim();
        if recv_trimmed.is_empty() {
            return;
        }
        let indent = line_indent_at_byte(src, bs as usize);
        let recv_text = dedent_postfix_expr(recv_trimmed, indent);
        let esc = escape_postfix_snippet(&recv_text);
        let replace_end = byte_offset.min(src.len() as u32);

        // Scan forward after `replace_end` for an immediate `;` so `let`/`letm` never double `;;`.
        let bytes = src.as_bytes();
        let trailing_semi: Option<(u32, bool)> = {
            let mut p = replace_end as usize;
            let lim = p.saturating_add(128).min(bytes.len());
            let mut saw_nl = false;
            while p < lim {
                match bytes[p] {
                    b' ' | b'\t' => p += 1,
                    b'\r' | b'\n' => {
                        saw_nl = true;
                        p += 1;
                    }
                    _ => break,
                }
            }
            if p < lim && bytes[p] == b';' {
                Some(((p + 1) as u32, saw_nl))
            } else {
                None
            }
        };

        // Detect context immediately before `bs`:
        // - `if expr.$0` / `if true && expr.$0` (`in_if_cond`)
        // - `let x = expr.$0` / `= expr.$0` (`in_value_assign`)
        // - `|| expr.$0` / `=> expr.$0` (`in_single_expr_body` -> wrap `let` in `{ ... }`)
        let before_bs = src[..bs as usize].trim_end();
        let in_loop_expr = tree
            .find_token_at(dot_byte)
            .or_else(|| dot_byte.checked_sub(1).and_then(|o| tree.find_token_at(o)))
            .is_some_and(|tid| {
                tree.ancestors(tree.tokens[tid as usize].parent)
                    .iter()
                    .any(|&a| {
                        matches!(
                            tree.nodes[a as usize].kind,
                            rsym_parser::SyntaxKind::LOOP_EXPR
                                | rsym_parser::SyntaxKind::WHILE_EXPR
                                | rsym_parser::SyntaxKind::FOR_EXPR
                        )
                    })
            });
        let in_if_cond = before_bs
            .strip_suffix("if")
            .is_some_and(|r| r.is_empty() || !is_ident_byte(*r.as_bytes().last().unwrap_or(&b' ')))
            || (before_bs.ends_with("&&") && {
                let line_start = before_bs.rfind('\n').map(|i| i + 1).unwrap_or(0);
                let line_pre = before_bs[line_start..].trim_start();
                line_pre.starts_with("if ") || line_pre.starts_with("while ")
            });
        let in_value_assign = !in_if_cond
            && ((before_bs.ends_with('=')
                && !before_bs.ends_with("==")
                && !before_bs.ends_with("!=")
                && !before_bs.ends_with("<=")
                && !before_bs.ends_with(">=")
                && !before_bs.ends_with("=>"))
                || before_bs.ends_with('+')
                || before_bs.ends_with('-')
                || before_bs.ends_with('*')
                || before_bs.ends_with('/'));
        let in_single_expr_body = before_bs.ends_with("=>")
            || (before_bs.ends_with('|')
                && (!before_bs.ends_with("||") || {
                    let pre_or = before_bs.trim_end_matches("||").trim_end();
                    pre_or.is_empty()
                        || pre_or.ends_with('=')
                        || pre_or.ends_with('(')
                        || pre_or.ends_with(',')
                        || pre_or.ends_with('{')
                        || pre_or.ends_with("move")
                }));

        // Detect receiver shape/type conservatively from `res.items`, `recv_text`, and local decls.
        let has_item = |name: &str| {
            res.items
                .iter()
                .any(|it| it.label == name && it.kind != "snippet")
        };
        let is_option = has_item("is_some")
            || has_item("unwrap_or") && !has_item("is_ok")
            || recv_text.starts_with("Some(")
            || local_var_init_starts_with(src, bs as usize, &recv_text, "Some(");
        let is_result = has_item("is_ok")
            || has_item("is_err")
            || recv_text.starts_with("Ok(")
            || recv_text.starts_with("Err(")
            || local_var_init_starts_with(src, bs as usize, &recv_text, "Ok(")
            || local_var_init_starts_with(src, bs as usize, &recv_text, "Err(");
        let is_iterable = recv_text.starts_with('[')
            || recv_text.starts_with("&[")
            || has_item("iter")
            || has_item("into_iter");
        let is_string_lit = recv_text.starts_with('"') && recv_text.ends_with('"');
        let is_format_string_lit =
            is_string_lit && recv_text.contains('{') && recv_text.contains('}');
        let is_numeric_lit = recv_text.as_bytes().first().is_some_and(u8::is_ascii_digit);
        let is_negated = recv_text.starts_with('!');
        let is_bool_method_call = recv_text.ends_with(".is_some()")
            || recv_text.ends_with(".is_none()")
            || recv_text.ends_with(".is_ok()")
            || recv_text.ends_with(".is_err()")
            || recv_text.ends_with(".is_empty()");
        let is_ref_non_bool = (recv_text.starts_with('&') || recv_text.starts_with('*'))
            && recv_text
                .trim_start_matches(['&', '*'])
                .trim_start_matches("mut ")
                .trim_start()
                .as_bytes()
                .first()
                .is_some_and(|b| b.is_ascii_digit() || *b == b'"' || *b == b'[');
        let definitely_non_bool = is_numeric_lit
            || is_string_lit
            || is_ref_non_bool
            || is_option
            || is_result
            || is_iterable
            || has_item("len")
            || has_item("format_into")
            || has_item("saturating_add")
            || has_item("as_bytes")
            || has_item("push")
            || local_var_has_non_bool_ty(src, bs as usize, &recv_text);
        let definitely_not_negatable = is_string_lit
            || is_option
            || is_result
            || is_iterable
            || has_item("as_bytes")
            || has_item("push")
            || has_item("len");
        let has_drop_impl = {
            let end = (bs as usize).min(src.len());
            let mut start = end.saturating_sub(4096);
            while start < end && !src.is_char_boundary(start) {
                start += 1;
            }
            let win = &src[start..end];
            win.contains("Drop for")
        };

        // Binding suggestion for `if let Some(${1:bar}) = bar` / `let Some(${1:bar}) = bar else`.
        let pat_bind_name: &str = if recv_text
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_')
            && !is_numeric_lit
        {
            recv_text.as_str()
        } else {
            "it"
        };

        // Re-check `needs_prefix_parens` after `replace_end` (`.`, `?`, `[`).
        let needs_prefix_parens = {
            let mut p = replace_end as usize;
            skip_ws_and_comments_bounded(bytes, &mut p, true, 128);
            p < bytes.len() && matches!(bytes[p], b'.' | b'?' | b'[')
        };

        let mut existing: FxHashSet<String> = res.items.iter().map(|it| it.label.clone()).collect();
        // When `in_if_cond` or `in_single_expr_body`, replace any plain `let`/`letm` snippet
        // emitted by `tier2` so our context-aware `if let Some(...)` / `{ let $1 = ...; $0 }` wins!
        if in_if_cond || in_single_expr_body {
            res.items.retain(|it| {
                !(it.kind == "snippet" && matches!(it.label.as_str(), "let" | "letm"))
            });
            existing.remove("let");
            existing.remove("letm");
        }
        let mut push_snip =
            |lbl: &str, desc: &str, new_text: String, is_snippet: bool, edit_end: u32| {
                if !in_scope_prefix_matches(lbl, prefix) {
                    return;
                }
                if !existing.insert(lbl.to_owned()) {
                    return;
                }
                res.items.push(CompletionCandidate {
                    label: lbl.to_owned(),
                    kind: "snippet".to_owned(),
                    detail: Some(desc.to_owned()),
                    label_detail: Some(desc.to_owned()),
                    insert_snippet: None,
                    sort_tier: 5,
                    def_id: None,
                    needs_import: false,
                    text_edit: Some(CompletionTextEdit {
                        byte_start: bs,
                        byte_end: edit_end,
                        new_text,
                        is_snippet,
                    }),
                });
            };

        // Always-available expression postfix snippets.
        push_snip(
            "box",
            "Box::new(expr)",
            format!("Box::new({recv_text})"),
            false,
            replace_end,
        );
        push_snip(
            "call",
            "function(expr)",
            format!("${{1}}({esc})"),
            true,
            replace_end,
        );
        push_snip(
            "const",
            "const {}",
            format!("const {{ {recv_text} }}"),
            false,
            replace_end,
        );
        push_snip(
            "dbg",
            "dbg!(expr)",
            format!("dbg!({recv_text})"),
            false,
            replace_end,
        );
        push_snip(
            "dbgr",
            "dbg!(&expr)",
            format!("dbg!(&{recv_text})"),
            false,
            replace_end,
        );
        push_snip(
            "return",
            "return expr",
            format!("return {recv_text}"),
            false,
            replace_end,
        );
        if in_loop_expr {
            push_snip(
                "break",
                "break expr",
                format!("break {recv_text}"),
                false,
                replace_end,
            );
        }
        push_snip(
            "unsafe",
            "unsafe {}",
            format!("unsafe {{ {recv_text} }}"),
            false,
            replace_end,
        );

        // When `tier2` ALREADY resolved real members for a >= 2-char prefix, `tier2`'s
        // `append_static_postfix_templates` already ran full `TypeExpr` type-checking for
        // `if` / `while` / `not`; never override `tier2`'s type-filtered rejection of those three!
        let tier2_checked_type_filtered_postfix = tier2_had_real_members && prefix.len() >= 2;

        if !definitely_not_negatable && !tier2_checked_type_filtered_postfix {
            push_snip(
                "not",
                "!expr",
                if needs_prefix_parens {
                    format!("(!{recv_text})")
                } else {
                    format!("!{recv_text}")
                },
                false,
                replace_end,
            );
        }

        // `if` / `while` (only for bool / unknown-bool receivers).
        if (!definitely_non_bool || is_negated || is_bool_method_call)
            && !in_if_cond
            && !tier2_checked_type_filtered_postfix
        {
            let if_body = if in_value_assign {
                format!(
                    "if {esc} {{\n{indent}    $1\n{indent}}} else {{\n{indent}    $0\n{indent}}}"
                )
            } else {
                format!("if {esc} {{\n{indent}    $0\n{indent}}}")
            };
            push_snip("if", "if expr {}", if_body, true, replace_end);
            push_snip(
                "while",
                "while expr {}",
                format!("while {esc} {{\n{indent}    $0\n{indent}}}"),
                true,
                replace_end,
            );
        }

        // `match` (specialized arms for `Result` and `Option`!).
        let match_body = if is_result {
            format!(
                "match {esc} {{\n{indent}    Ok(${{1:_}}) => {{$2}},\n{indent}    Err(${{3:_}}) => {{$0}},\n{indent}}}"
            )
        } else if is_option {
            format!(
                "match {esc} {{\n{indent}    Some(${{1:_}}) => {{$2}},\n{indent}    None => {{$0}},\n{indent}}}"
            )
        } else {
            format!("match {esc} {{\n{indent}    $0\n{indent}}}")
        };
        push_snip("match", "match expr {}", match_body, true, replace_end);

        // `let` / `letm` (context-aware for `if expr.$0`, closure/match arm, or statement).
        if in_if_cond {
            if is_option {
                push_snip(
                    "let",
                    "if let Some(...) = expr",
                    format!("let Some(${{0:{pat_bind_name}}}) = {esc}"),
                    true,
                    replace_end,
                );
                push_snip(
                    "letm",
                    "if let Some(mut ...) = expr",
                    format!("let Some(mut ${{0:{pat_bind_name}}}) = {esc}"),
                    true,
                    replace_end,
                );
            } else if is_result {
                push_snip(
                    "let",
                    "if let Ok(...) = expr",
                    format!("let Ok(${{0:{pat_bind_name}}}) = {esc}"),
                    true,
                    replace_end,
                );
                push_snip(
                    "letm",
                    "if let Ok(mut ...) = expr",
                    format!("let Ok(mut ${{0:{pat_bind_name}}}) = {esc}"),
                    true,
                    replace_end,
                );
            } else {
                push_snip(
                    "let",
                    "if let ... = expr",
                    format!("let $1 = {esc}"),
                    true,
                    replace_end,
                );
                push_snip(
                    "letm",
                    "if let mut ... = expr",
                    format!("let mut $1 = {esc}"),
                    true,
                    replace_end,
                );
            }
        } else if in_single_expr_body {
            push_snip(
                "let",
                "let ... = expr;",
                format!("{{\n{indent}    let $1 = {esc};\n{indent}    $0\n{indent}}}"),
                true,
                replace_end,
            );
            push_snip(
                "letm",
                "let mut ... = expr;",
                format!("{{\n{indent}    let mut $1 = {esc};\n{indent}    $0\n{indent}}}"),
                true,
                replace_end,
            );
        } else {
            let (let_txt, let_end) = match trailing_semi {
                Some((semi_end, false)) => (format!("let $0 = {esc};"), semi_end),
                Some((_, true)) => (format!("let $0 = {esc}"), replace_end),
                None => (format!("let $0 = {esc};"), replace_end),
            };
            push_snip("let", "let ... = expr;", let_txt, true, let_end);
            let (letm_txt, letm_end) = match trailing_semi {
                Some((semi_end, false)) => (format!("let mut $0 = {esc};"), semi_end),
                Some((_, true)) => (format!("let mut $0 = {esc}"), replace_end),
                None => (format!("let mut $0 = {esc};"), replace_end),
            };
            push_snip("letm", "let mut ... = expr;", letm_txt, true, letm_end);
        }

        // `ifl` (`if let`) and `lete` (`let ... else`) for `Option` / `Result`.
        if is_option || is_result {
            let ctor = if is_option { "Some" } else { "Ok" };
            let ifl_txt = if in_value_assign {
                format!(
                    "if let {ctor}(${{1:{pat_bind_name}}}) = {esc} {{\n{indent}    $2\n{indent}}} else {{\n{indent}    $0\n{indent}}}"
                )
            } else {
                format!(
                    "if let {ctor}(${{1:{pat_bind_name}}}) = {esc} {{\n{indent}    $0\n{indent}}}"
                )
            };
            push_snip("ifl", "if let ... = expr {}", ifl_txt, true, replace_end);
            let (lete_txt, lete_end) = match trailing_semi {
                Some((semi_end, false)) => (
                    format!(
                        "let {ctor}(${{1:{pat_bind_name}}}) = {esc} else {{\n{indent}    $2\n{indent}}};$0"
                    ),
                    semi_end,
                ),
                _ => (
                    format!(
                        "let {ctor}(${{1:{pat_bind_name}}}) = {esc} else {{\n{indent}    $2\n{indent}}};$0"
                    ),
                    replace_end,
                ),
            };
            push_snip("lete", "let ... = expr else {}", lete_txt, true, lete_end);
        }

        // `for` loop postfix on iterables (`[2].for`, `&[2][..].for`, `[2][..].for`, `vec.for`).
        if is_iterable && !in_if_cond {
            let iter_expr = if recv_text.ends_with("[..]") && !recv_text.starts_with('&') {
                format!("&{esc}")
            } else {
                esc.clone()
            };
            push_snip(
                "for",
                "for ele in expr {}",
                format!("for ele in {iter_expr} {{\n{indent}    $0\n{indent}}}"),
                true,
                replace_end,
            );
        }

        // Format-like string literal postfix (`"{some_var:?}".format`, `"Panic with {a}".panic`,
        // `"{ 2+2 } { SomeStruct { val: 1 }:? }".println`, `"{2+2}".loge`/logw/logi/logd/logt).
        if is_format_string_lit {
            let fmt_args = format_like_string_postfix_args(&recv_text);
            for (lbl, macro_path, semi) in [
                ("format", "format!", ""),
                ("panic", "panic!", ";"),
                ("println", "println!", ";"),
                ("eprintln", "eprintln!", ";"),
                ("loge", "log::error!", ";"),
                ("logw", "log::warn!", ";"),
                ("logi", "log::info!", ";"),
                ("logd", "log::debug!", ";"),
                ("logt", "log::trace!", ";"),
            ] {
                push_snip(
                    lbl,
                    &format!("{macro_path}(expr){semi}"),
                    format!("{macro_path}({fmt_args}){semi}"),
                    false,
                    replace_end,
                );
            }
        }

        // Expected-type `::new(expr)` postfix (`let thing: foo::RefCell<T> = other_thing.$0;` ->
        // `foo::RefCell::new(other_thing$0)` when `RefCell` has an inherent `fn new(1 param)`).
        if in_value_assign {
            let line_start = before_bs.rfind('\n').map(|i| i + 1).unwrap_or(0);
            let assign_lhs = before_bs[line_start..].trim_end_matches('=').trim();
            if let Some((_, ty_raw)) = assign_lhs.split_once(':') {
                let ty_base = strip_type_ref_and_lifetimes(ty_raw)
                    .split('<')
                    .next()
                    .unwrap_or("")
                    .trim();
                let ty_segs: Vec<&str> = ty_base
                    .trim_start_matches("::")
                    .split("::")
                    .map(strip_raw_ident)
                    .filter(|s| !s.is_empty())
                    .collect();
                if !ty_segs.is_empty() {
                    let is_g = ty_base.starts_with("::");
                    for tgid in self.resolver.resolve_path_with_overlay(
                        from_crate,
                        from_mod,
                        inline_path,
                        None,
                        &ty_segs,
                        is_g,
                        0,
                        overlay,
                    ) {
                        let ug = self
                            .resolver
                            .unwrap_type_alias_with_overlay(tgid, 0, overlay);
                        if let Some(ti) = self.resolver.def_info(ug, overlay)
                            && matches!(ti.kind, DefKind::Struct | DefKind::Enum)
                        {
                            let head = strip_raw_ident(&ti.name);
                            let has_new = self
                                .world
                                .impls_for_self_ty(hash64_str(head))
                                .iter()
                                .any(|rec| {
                                    rec.trait_key == 0
                                        && rec.crate_idx() == ug.crate_id
                                        && self
                                            .resolver
                                            .find_direct_child_by_name(
                                                GlobalDefId {
                                                    crate_id: rec.crate_idx(),
                                                    local_def: rec.local_def_id(),
                                                },
                                                "new",
                                                true,
                                                overlay,
                                            )
                                            .into_iter()
                                            .any(|ng| {
                                                self.resolver.def_info(ng, overlay).is_some_and(
                                                    |ni| {
                                                        ni.kind == DefKind::Fn && !ni.has_self_param
                                                    },
                                                )
                                            })
                                });
                            if has_new {
                                push_snip(
                                    "new",
                                    &format!("{ty_base}::new(expr)"),
                                    format!("{ty_base}::new({esc}$0)"),
                                    true,
                                    replace_end,
                                );
                                break;
                            }
                        }
                    }
                }
            }
        }

        // `drop(expr)` postfix when a `Drop` impl is present in scope.
        if has_drop_impl {
            push_snip(
                "drop",
                "drop(expr)",
                format!("drop({recv_text})"),
                false,
                replace_end,
            );
        }

        // For `ref` / `refm` / `deref` on a reference-prefixed literal (`&&42.refm` -> `&&&mut 42`),
        // apply the operator to the innermost non-`&` operand so existing leading `&` stays outside!
        let (ref_bs, ref_inner) = {
            let mut inner_off = 0usize;
            let rb = recv_text.as_bytes();
            while inner_off < rb.len() && rb[inner_off] == b'&' {
                inner_off += 1;
            }
            if inner_off > 0 && inner_off < rb.len() && !recv_text[inner_off..].starts_with("mut ")
            {
                (bs + inner_off as u32, &recv_text[inner_off..])
            } else {
                (bs, recv_text.as_str())
            }
        };
        let push_ref_snip = |items: &mut Vec<CompletionCandidate>,
                             existing: &mut FxHashSet<String>,
                             lbl: &str,
                             desc: &str,
                             op: &str| {
            if !in_scope_prefix_matches(lbl, prefix) {
                return;
            }
            if !existing.insert(lbl.to_owned()) {
                return;
            }
            let new_text = if needs_prefix_parens {
                format!("({op}{ref_inner})")
            } else {
                format!("{op}{ref_inner}")
            };
            items.push(CompletionCandidate {
                label: lbl.to_owned(),
                kind: "snippet".to_owned(),
                detail: Some(desc.to_owned()),
                label_detail: Some(desc.to_owned()),
                insert_snippet: None,
                sort_tier: 5,
                def_id: None,
                needs_import: false,
                text_edit: Some(CompletionTextEdit {
                    byte_start: ref_bs,
                    byte_end: replace_end,
                    new_text,
                    is_snippet: false,
                }),
            });
        };
        push_ref_snip(&mut res.items, &mut existing, "deref", "*expr", "*");
        push_ref_snip(&mut res.items, &mut existing, "ref", "&expr", "&");
        push_ref_snip(&mut res.items, &mut existing, "refm", "&mut expr", "&mut ");
    }
}
