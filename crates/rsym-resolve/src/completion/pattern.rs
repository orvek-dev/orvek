//! Pattern-position classification, match-arm binding extraction, and snake_case name suggestions.

use super::*;

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(super) enum PatternCtx {
    #[default]
    None,
    /// `let ref mut x$0` or `let &mut x$0`: no completions allowed.
    RefMutBinding,
    /// `let ref x$0`, `let &x$0`, `for &$0`: only `mut` keyword.
    RefBinding,
    /// `let en$0 @ x` or `Foo { bar$0 }`: only `mut`, `ref` keywords.
    RebindOrFieldPatName,
    /// General pattern (`match x { $0 }`, `if let $0 =`, `fn f($0)`, `|$0| {}`, `Foo { x: $0 }`):
    /// only structs, enums, variants, consts, modules, macros, type aliases, and pattern keywords.
    GeneralPattern,
}

pub(super) fn classify_pattern_context(
    tree: &crate::syntax_tree::SyntaxTree,
    src: &str,
    prefix_start: u32,
    byte_offset: u32,
    ancestors: &[u32],
) -> PatternCtx {
    use crate::syntax_tree::Child;
    use rsym_parser::SyntaxKind;

    let bytes = src.as_bytes();
    let mut in_pat = false;
    let mut in_record_pat_field_name = false;

    for &anc in ancestors {
        let k = tree.nodes[anc as usize].kind;
        match k {
            SyntaxKind::IDENT_PAT
            | SyntaxKind::PATH_PAT
            | SyntaxKind::TUPLE_STRUCT_PAT
            | SyntaxKind::TUPLE_PAT
            | SyntaxKind::RECORD_PAT
            | SyntaxKind::RECORD_PAT_FIELD
            | SyntaxKind::RECORD_PAT_FIELD_LIST
            | SyntaxKind::REF_PAT
            | SyntaxKind::OR_PAT
            | SyntaxKind::SLICE_PAT => {
                if k == SyntaxKind::RECORD_PAT_FIELD {
                    let has_colon_before = tree.nodes[anc as usize].children.iter().any(|c| {
                        matches!(*c, Child::Tok(tid)
                            if tree.tokens[tid as usize].kind == SyntaxKind::COLON
                                && tree.tokens[tid as usize].byte_end <= prefix_start)
                    });
                    if !has_colon_before {
                        in_record_pat_field_name = true;
                    }
                }
                in_pat = true;
                break;
            }
            SyntaxKind::PARAM => {
                // Before `:` (or when no `:`) in `fn foo($0)` / `|$0| {}` is a pattern!
                let colon = tree.nodes[anc as usize].children.iter().find_map(|c| {
                    if let Child::Tok(tid) = *c {
                        (tree.tokens[tid as usize].kind == SyntaxKind::COLON)
                            .then_some(tree.tokens[tid as usize].byte_start)
                    } else {
                        None
                    }
                });
                if colon.is_none_or(|c| byte_offset <= c) {
                    in_pat = true;
                }
                break;
            }
            SyntaxKind::PARAM_LIST => {
                in_pat = true;
                break;
            }
            SyntaxKind::LET_STMT | SyntaxKind::LET_EXPR => {
                let stop = tree.nodes[anc as usize].children.iter().find_map(|c| {
                    if let Child::Tok(tid) = *c {
                        matches!(
                            tree.tokens[tid as usize].kind,
                            SyntaxKind::EQ | SyntaxKind::COLON
                        )
                        .then_some(tree.tokens[tid as usize].byte_start)
                    } else {
                        None
                    }
                });
                if stop.is_none_or(|s| byte_offset <= s) {
                    in_pat = true;
                }
                break;
            }
            SyntaxKind::MATCH_ARM_LIST => {
                in_pat = true;
                break;
            }
            SyntaxKind::MATCH_ARM => {
                let fat_arrow = tree.nodes[anc as usize].children.iter().find_map(|c| {
                    if let Child::Tok(tid) = *c {
                        (tree.tokens[tid as usize].kind == SyntaxKind::FAT_ARROW)
                            .then_some(tree.tokens[tid as usize].byte_start)
                    } else {
                        None
                    }
                });
                if fat_arrow.is_none_or(|a| {
                    byte_offset <= a
                        || src
                            .get(a as usize..(byte_offset as usize).min(src.len()))
                            .is_some_and(|s| s.contains(','))
                }) {
                    in_pat = true;
                }
                break;
            }
            SyntaxKind::TOKEN_TREE => {
                // Macro argument containing `match <scrut> { ... $0` (e.g. `m!(match E::X { a$0 })`).
                let pre = &src[..(prefix_start as usize).min(src.len())];
                if let Some(lb) = pre.rfind('{') {
                    let inside = pre[lb + 1..].trim();
                    let before_lb = pre[..lb].trim_end();
                    let after_match = before_lb
                        .rsplit(['(', '[', ';', '{'])
                        .next()
                        .unwrap_or(before_lb)
                        .trim_start();
                    if (after_match.starts_with("match ") || after_match.starts_with("match("))
                        && (!inside.contains("=>") || inside.ends_with(','))
                    {
                        in_pat = true;
                        break;
                    }
                }
            }
            SyntaxKind::FOR_EXPR => {
                let in_kw = tree.nodes[anc as usize].children.iter().find_map(|c| {
                    if let Child::Tok(tid) = *c {
                        (tree.tokens[tid as usize].kind == SyntaxKind::IN_KW)
                            .then_some(tree.tokens[tid as usize].byte_start)
                    } else {
                        None
                    }
                });
                if in_kw.is_none_or(|a| byte_offset <= a) {
                    in_pat = true;
                }
                break;
            }
            SyntaxKind::CALL_EXPR
            | SyntaxKind::METHOD_CALL_EXPR
            | SyntaxKind::RECORD_EXPR
            | SyntaxKind::RECORD_EXPR_FIELD_LIST
            | SyntaxKind::MATCH_GUARD
            | SyntaxKind::RETURN_EXPR
            | SyntaxKind::BIN_EXPR
            | SyntaxKind::EXPR_STMT
            | SyntaxKind::BLOCK_EXPR => break,
            _ => {}
        }
    }

    if !in_pat {
        return PatternCtx::None;
    }

    // Check immediate preceding binding modifiers: `ref mut`, `&mut`, `ref`, `&`, or trailing `@`.
    let mut p = (prefix_start as usize).min(bytes.len());
    while p > 0 && bytes[p - 1].is_ascii_whitespace() {
        p -= 1;
    }
    // Collect up to 2 preceding tokens (`ref`, `mut`, `&`).
    let mut prev1 = "";
    let mut prev2 = "";
    if p > 0 {
        if bytes[p - 1] == b'&' {
            prev1 = "&";
        } else if is_ident_byte(bytes[p - 1]) {
            let e1 = p;
            while p > 0 && is_ident_byte(bytes[p - 1]) {
                p -= 1;
            }
            prev1 = &src[p..e1];
            while p > 0 && bytes[p - 1].is_ascii_whitespace() {
                p -= 1;
            }
            if p > 0 {
                if bytes[p - 1] == b'&' {
                    prev2 = "&";
                } else if is_ident_byte(bytes[p - 1]) {
                    let e2 = p;
                    while p > 0 && is_ident_byte(bytes[p - 1]) {
                        p -= 1;
                    }
                    prev2 = &src[p..e2];
                }
            }
        }
    }

    if (prev1 == "mut" && matches!(prev2, "ref" | "&")) || (prev1 == "ref" && prev2 == "mut") {
        return PatternCtx::RefMutBinding;
    }
    if prev1 == "ref" || prev1 == "&" {
        return PatternCtx::RefBinding;
    }
    // Check for `let en$0 @ x` rebind pattern (`@` follows identifier).
    let mut after = (byte_offset as usize).min(bytes.len());
    while after < bytes.len() && is_ident_byte(bytes[after]) {
        after += 1;
    }
    skip_ws_and_comments_bounded(bytes, &mut after, false, 64);
    if after < bytes.len() && bytes[after] == b'@' {
        return PatternCtx::RebindOrFieldPatName;
    }
    if in_record_pat_field_name {
        return PatternCtx::RebindOrFieldPatName;
    }

    PatternCtx::GeneralPattern
}

/// Extract pattern bindings from enclosing `MATCH_ARM` patterns (left of `=>`) when cursor is
/// inside the arm body (`match 0 { matcharm => 1 + $0 }`).
pub(super) fn collect_enclosing_match_arm_bindings(
    tree: &crate::syntax_tree::SyntaxTree,
    src: &str,
    byte_offset: u32,
) -> Vec<String> {
    use crate::syntax_tree::Child;
    use rsym_parser::SyntaxKind;

    let Some(tok_id) = tree.find_token_at(byte_offset).or_else(|| {
        byte_offset
            .checked_sub(1)
            .and_then(|o| tree.find_token_at(o))
    }) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for anc in tree.ancestors(tree.tokens[tok_id as usize].parent) {
        if tree.nodes[anc as usize].kind != SyntaxKind::MATCH_ARM {
            continue;
        }
        let fat_arrow = tree.nodes[anc as usize].children.iter().find_map(|c| {
            if let Child::Tok(tid) = *c {
                (tree.tokens[tid as usize].kind == SyntaxKind::FAT_ARROW)
                    .then_some(tree.tokens[tid as usize].byte_start)
            } else {
                None
            }
        });
        let Some(arrow_pos) = fat_arrow else {
            continue;
        };
        if byte_offset <= arrow_pos {
            continue;
        }
        // Walk pattern nodes strictly before `=>` and extract `IDENT_PAT` -> `NAME` identifiers.
        let mut stack: Vec<u32> = tree
            .child_nodes(anc)
            .filter(|&c| tree.nodes[c as usize].byte_end <= arrow_pos)
            .collect();
        while let Some(nid) = stack.pop() {
            let n = &tree.nodes[nid as usize];
            if n.kind == SyntaxKind::IDENT_PAT
                && let Some(nn) = tree.find_child(nid, SyntaxKind::NAME)
                && let Some(tid) = tree.first_ident_tok(nn)
            {
                let name = strip_raw_ident(tree.tok_text(src, tid));
                if !name.is_empty() && name != "_" && !out.iter().any(|x| x == name) {
                    out.push(name.to_owned());
                }
            }
            for ch in tree.child_nodes(nid) {
                stack.push(ch);
            }
        }
    }
    out
}

/// Convert a Rust PascalCase type name (`S1`, `MyFooBar`) into a snake_case pattern variable
/// suggestion (`s1`, `my_foo_bar`), returning `None` if it collides with a Rust keyword (`struct`).
pub(super) fn suggest_snake_case_pat_name(ty_name: &str) -> Option<String> {
    let head = ty_name
        .trim()
        .trim_start_matches('&')
        .trim_start_matches("mut ")
        .split('<')
        .next()
        .unwrap_or("")
        .rsplit("::")
        .next()
        .unwrap_or("")
        .trim();
    if head.is_empty() || !head.chars().next().is_some_and(char::is_uppercase) {
        return None;
    }
    let mut out = String::with_capacity(head.len() + 4);
    for (i, ch) in head.chars().enumerate() {
        if ch.is_uppercase() {
            if i > 0 && !out.ends_with('_') {
                out.push('_');
            }
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
        } else if ch.is_alphanumeric() || ch == '_' {
            out.push(ch);
        } else {
            return None;
        }
    }
    if out.is_empty()
        || matches!(
            out.as_str(),
            "as" | "async"
                | "await"
                | "break"
                | "const"
                | "continue"
                | "crate"
                | "dyn"
                | "else"
                | "enum"
                | "extern"
                | "false"
                | "fn"
                | "for"
                | "if"
                | "impl"
                | "in"
                | "let"
                | "loop"
                | "match"
                | "mod"
                | "move"
                | "mut"
                | "pub"
                | "ref"
                | "return"
                | "self"
                | "static"
                | "struct"
                | "super"
                | "trait"
                | "true"
                | "type"
                | "unsafe"
                | "use"
                | "where"
                | "while"
        )
    {
        return None;
    }
    Some(out)
}
