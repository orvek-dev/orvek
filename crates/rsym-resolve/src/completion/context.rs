//! Syntactic and AST site-context analysis for completion.

use super::*;

/// Local right-hand suffix context at a completion offset, computed ONCE per request.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct ExistingSuffix {
    /// Existing call parens `(` or turbofish `::<` (after optional trivia/comments).
    pub(super) has_call_or_turbofish: bool,
    /// Existing record field block `{ ... }` (not a statement block with top-level `;`).
    pub(super) has_record_brace: bool,
}

/// Walk `pos` backward over ASCII whitespace.
#[inline]
pub(super) fn skip_ws_back(bytes: &[u8], pos: &mut usize) {
    while *pos > 0 && bytes[*pos - 1].is_ascii_whitespace() {
        *pos -= 1;
    }
}

/// If `bytes[*pos - 1] == close`, walk `*pos` backward past the balanced `open..close` pair
/// (within `max_scan` bytes) leaving `*pos` at the opening byte and returning `true`.
#[inline]
pub(super) fn skip_delim_back(
    bytes: &[u8],
    pos: &mut usize,
    open: u8,
    close: u8,
    max_scan: usize,
) -> bool {
    if *pos == 0 || bytes[*pos - 1] != close {
        return false;
    }
    let mut p = *pos - 1;
    let mut depth = 1i32;
    let floor = p.saturating_sub(max_scan);
    while p > floor && depth > 0 {
        p -= 1;
        if bytes[p] == close {
            depth += 1;
        } else if bytes[p] == open {
            depth -= 1;
        }
    }
    if depth == 0 {
        *pos = p;
        true
    } else {
        false
    }
}

/// Return `(byte_start, byte_end)` of the first direct child token of `nid` matching `kind`.
#[inline]
pub(super) fn find_node_tok_span(
    tree: &crate::syntax_tree::SyntaxTree,
    nid: u32,
    kind: rsym_parser::SyntaxKind,
) -> Option<(u32, u32)> {
    tree.nodes[nid as usize].children.iter().find_map(|c| {
        if let crate::syntax_tree::Child::Tok(tid) = *c
            && tree.tokens[tid as usize].kind == kind
        {
            let t = &tree.tokens[tid as usize];
            Some((t.byte_start, t.byte_end))
        } else {
            None
        }
    })
}

/// Walk `pos` backward past a `::`-qualified path (with optional balanced `<...>` generics).
#[inline]
fn skip_path_with_generics_back(bytes: &[u8], pos: &mut usize) {
    let mut angle = 0i32;
    while *pos > 0 {
        let b = bytes[*pos - 1];
        if b == b'>' {
            if *pos >= 2 && bytes[*pos - 2] == b'-' {
                break;
            }
            angle += 1;
            *pos -= 1;
        } else if b == b'<' && angle > 0 {
            angle -= 1;
            *pos -= 1;
        } else if angle > 0 || is_ident_byte(b) || b == b':' || b == b'#' {
            *pos -= 1;
        } else {
            break;
        }
    }
}

/// Skip whitespace and comments with a bounded byte budget so malformed/huge comments never cause
/// unbounded scans. Returns `(saw_newline, started_multiline_block_comment_on_same_line)`.
pub(super) fn skip_ws_and_comments_bounded(
    bytes: &[u8],
    pos: &mut usize,
    allow_newlines: bool,
    max_bytes: usize,
) -> (bool, bool) {
    let limit = (*pos).saturating_add(max_bytes).min(bytes.len());
    let mut saw_any_nl = false;
    let mut multiline_cmt_from_same_line = false;
    while *pos < limit {
        let b = bytes[*pos];
        if b == b' ' || b == b'\t' || b == b'\r' {
            *pos += 1;
            continue;
        }
        if b == b'\n' {
            if !allow_newlines {
                break;
            }
            saw_any_nl = true;
            *pos += 1;
            continue;
        }
        if b == b'/' && *pos + 1 < limit {
            if bytes[*pos + 1] == b'*' {
                // Nested block comment `/* ... */`.
                let saved = *pos;
                let mut p = *pos + 2;
                let mut depth = 1usize;
                let mut saw_nl = false;
                while p < limit && depth > 0 {
                    if bytes[p] == b'\n' {
                        saw_nl = true;
                        if !allow_newlines {
                            break;
                        }
                    }
                    if p + 1 < limit && bytes[p] == b'/' && bytes[p + 1] == b'*' {
                        depth += 1;
                        p += 2;
                    } else if p + 1 < limit && bytes[p] == b'*' && bytes[p + 1] == b'/' {
                        depth -= 1;
                        p += 2;
                    } else {
                        p += 1;
                    }
                }
                if depth == 0 && (allow_newlines || !saw_nl) {
                    if saw_nl && !saw_any_nl {
                        multiline_cmt_from_same_line = true;
                    }
                    if saw_nl {
                        saw_any_nl = true;
                    }
                    *pos = p;
                    continue;
                }
                *pos = saved;
                break;
            }
            if allow_newlines && bytes[*pos + 1] == b'/' {
                *pos += 2;
                while *pos < limit && bytes[*pos] != b'\n' {
                    *pos += 1;
                }
                continue;
            }
        }
        break;
    }
    (saw_any_nl, multiline_cmt_from_same_line)
}

/// Heuristic check that `{ ... }` starting at `brace_pos` looks like an existing record literal
/// or record pattern field block (e.g. `{ depth, err }`, `{ a: 1, .. }`, `{ }`) rather than a
/// subsequent statement/expression block (`{ let x = 1; do_work(); }`, `{ do_work() }`, `{ 1 + 2 }`).
pub(super) fn looks_like_record_brace_block(src: &str, brace_pos: usize) -> bool {
    let bytes = src.as_bytes();
    if bytes.get(brace_pos) != Some(&b'{') {
        return false;
    }
    let limit = src.floor_char_boundary((brace_pos + 1024).min(bytes.len()));

    // 1. Validate the opening token inside `{` matches valid record literal/pattern syntax:
    //    `}`, `..`, or optional `#[...]` attrs followed by `<ident>` then `:` (not `::`), `,`, or `}`.
    let mut k = brace_pos + 1;
    loop {
        let rem = limit.saturating_sub(k);
        skip_ws_and_comments_bounded(bytes, &mut k, true, rem);
        if k + 1 < limit && bytes[k] == b'#' && bytes[k + 1] == b'[' {
            // Skip field-level outer attribute `#[cfg(...)]`.
            k += 2;
            let mut bd = 1i32;
            while k < limit && bd > 0 {
                match bytes[k] {
                    b'[' => bd += 1,
                    b']' => bd -= 1,
                    _ => {}
                }
                k += 1;
            }
            continue;
        }
        break;
    }
    if k >= limit {
        return false;
    }
    if bytes[k] != b'}' && !(k + 1 < limit && bytes[k] == b'.' && bytes[k + 1] == b'.') {
        // Must start with an identifier (supporting `r#ident` and non-ASCII Rust idents).
        if k + 1 < limit && bytes[k] == b'r' && bytes[k + 1] == b'#' {
            k += 2;
        }
        let id_start = k;
        let mut chars = src[k..limit].chars();
        let Some(first_ch) = chars.next() else {
            return false;
        };
        if !(first_ch == '_' || first_ch.is_alphabetic()) {
            return false;
        }
        k += first_ch.len_utf8();
        for ch in chars {
            if ch == '_' || ch.is_alphanumeric() {
                k += ch.len_utf8();
            } else {
                break;
            }
        }
        let first_ident = &src[id_start..k];
        if in_word_list(
            first_ident,
            "let return if else while for loop match fn struct enum union impl mod use const \
             static trait type break continue unsafe async pub extern move where in",
        ) {
            return false;
        }
        let rem = limit.saturating_sub(k);
        skip_ws_and_comments_bounded(bytes, &mut k, true, rem);
        if k >= limit {
            return false;
        }
        let next = bytes[k];
        if !(next == b':' && bytes.get(k + 1) != Some(&b':')) && next != b',' && next != b'}' {
            return false;
        }
    }

    // 2. Scan inside `{ ... }` up to 1024 bytes: reject any top-level `;` (statement block).
    let mut i = brace_pos + 1;
    let (mut brace_d, mut paren_d, mut brack_d) = (1i32, 0i32, 0i32);
    while i < limit && brace_d > 0 {
        if let Some(next) =
            crate::text_scan::skip_rust_comment_or_string_no_char(&bytes[..limit], i)
        {
            i = next;
            continue;
        }
        match bytes[i] {
            b'{' => brace_d += 1,
            b'}' => brace_d -= 1,
            b'(' => paren_d += 1,
            b')' => paren_d = (paren_d - 1).max(0),
            b'[' => brack_d += 1,
            b']' => brack_d = (brack_d - 1).max(0),
            b';' if brace_d == 1 && paren_d == 0 && brack_d == 0 => return false,
            _ => {}
        }
        i += 1;
    }
    true
}

/// Compute the UTF-8 byte span `(ident_start, clamped_cursor, ident_end)` of the Rust identifier
/// surrounding `byte_offset`. Walks left and right over `ch == '_' || ch.is_alphanumeric()`,
/// handling non-ASCII Unicode Rust identifiers safely without scanning the whole file.
pub fn ident_span_at(src: &str, byte_offset: u32) -> (u32, u32, u32) {
    let mut cur = (byte_offset as usize).min(src.len());
    while cur > 0 && !src.is_char_boundary(cur) {
        cur -= 1;
    }
    let mut start = cur;
    while start > 0 {
        let Some(prev) = src[..start].chars().next_back() else {
            break;
        };
        if prev == '_' || prev.is_alphanumeric() {
            start -= prev.len_utf8();
        } else {
            break;
        }
    }
    let mut end = cur;
    for ch in src[end..].chars() {
        if ch == '_' || ch.is_alphanumeric() {
            end += ch.len_utf8();
        } else {
            break;
        }
    }
    (start as u32, cur as u32, end as u32)
}

/// Detect the document's line ending (`"\r\n"` vs `"\n"`) in O(1) bounded work without scanning
/// the entire file: inspects the first 4 KiB (or a 4 KiB window around `hint_offset` if needed).
pub(crate) fn detect_line_ending(src: &str, hint_offset: usize) -> &'static str {
    let bytes = src.as_bytes();
    let first_end = bytes.len().min(4096);
    if let Some(nl) = bytes[..first_end].iter().position(|&b| b == b'\n') {
        return if nl > 0 && bytes[nl - 1] == b'\r' {
            "\r\n"
        } else {
            "\n"
        };
    }
    if first_end < bytes.len() {
        let start = hint_offset.saturating_sub(2048).min(bytes.len());
        let end = hint_offset.saturating_add(2048).min(bytes.len());
        if let Some(rel) = bytes[start..end].iter().position(|&b| b == b'\n') {
            let nl = start + rel;
            return if nl > 0 && bytes[nl - 1] == b'\r' {
                "\r\n"
            } else {
                "\n"
            };
        }
    }
    "\n"
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TraitBoundContext {
    /// Confirmed syntax-node trait-bound context (`<T: ...>`, `where T: ...`, `dyn ...`,
    /// type-position `impl ...`, `trait Sub: ...`): safe to filter non-trait ADTs.
    Confirmed,
    /// Incomplete/error syntax resembling a trait bound: preserve all candidates, boost traits.
    Probable,
    /// Not a trait-bound position (expression, closure/fn param, let binding, struct field, etc.).
    None,
}

/// Classify whether `prefix_start` lies in a Rust trait-bound position using the already-parsed
/// `SyntaxTree` (ignoring trivia/comments/string literals with zero extra parsing).
pub(super) fn classify_trait_bound_context(
    tree: &crate::syntax_tree::SyntaxTree,
    prefix_start: u32,
) -> TraitBoundContext {
    use rsym_parser::SyntaxKind;

    let tok_opt = tree.find_token_at(prefix_start).or_else(|| {
        prefix_start
            .checked_sub(1)
            .and_then(|o| tree.find_token_at(o))
    });
    let prev_tok_kind = tree
        .tokens
        .iter()
        .rev()
        .find(|t| t.byte_end <= prefix_start)
        .map(|t| t.kind);

    let Some(tok_id) = tok_opt else {
        return TraitBoundContext::None;
    };

    // When completing an empty prefix (e.g. `fn f<T: |>()`) the cursor may land on `>` or `)`;
    // inspect the token immediately preceding `prefix_start` in that case.
    let anchor_tok_id = if tree.tokens[tok_id as usize].byte_start >= prefix_start
        && !matches!(
            tree.tokens[tok_id as usize].kind,
            SyntaxKind::IDENT
                | SyntaxKind::CRATE_KW
                | SyntaxKind::SUPER_KW
                | SyntaxKind::SELF_KW
                | SyntaxKind::SELF_TYPE_KW
        ) {
        tree.tokens
            .iter()
            .enumerate()
            .rev()
            .find(|(_, t)| t.byte_end <= prefix_start)
            .map(|(i, _)| i as u32)
            .unwrap_or(tok_id)
    } else {
        tok_id
    };

    let mut saw_error = false;
    for anc in tree.ancestors(tree.tokens[anchor_tok_id as usize].parent) {
        match tree.nodes[anc as usize].kind {
            SyntaxKind::TYPE_BOUND
            | SyntaxKind::TYPE_BOUND_LIST
            | SyntaxKind::DYN_TRAIT_TYPE
            | SyntaxKind::IMPL_TRAIT_TYPE => {
                return TraitBoundContext::Confirmed;
            }
            // Inside generic/fn-trait args, return types, or compound type wrappers of a trait
            // bound (`E::Error: From<io::Error>`, `F: FnMut(&Self::Captures) -> Result<bool, E>`),
            // cursor is a TYPE position, NOT a trait bound!
            SyntaxKind::GENERIC_ARG_LIST
            | SyntaxKind::PARENTHESIZED_ARG_LIST
            | SyntaxKind::RET_TYPE
            | SyntaxKind::REF_TYPE
            | SyntaxKind::PTR_TYPE
            | SyntaxKind::SLICE_TYPE
            | SyntaxKind::ARRAY_TYPE
            | SyntaxKind::TUPLE_TYPE => {
                return TraitBoundContext::None;
            }
            SyntaxKind::TYPE_PARAM | SyntaxKind::WHERE_PRED | SyntaxKind::TRAIT => {
                // Inside `where E::|: From<io::Error>`, cursor sits BEFORE the `:` of `WHERE_PRED`
                // so it is a type/associated-type position, NOT a trait bound!
                if tree.nodes[anc as usize].kind == SyntaxKind::WHERE_PRED {
                    let colon_pos = tree.nodes[anc as usize].children.iter().find_map(|c| {
                        if let crate::syntax_tree::Child::Tok(tid) = *c {
                            (tree.tokens[tid as usize].kind == SyntaxKind::COLON)
                                .then_some(tree.tokens[tid as usize].byte_start)
                        } else {
                            None
                        }
                    });
                    if colon_pos.is_some_and(|c| prefix_start <= c) {
                        return TraitBoundContext::None;
                    }
                }
                if matches!(
                    prev_tok_kind,
                    Some(
                        SyntaxKind::COLON
                            | SyntaxKind::PLUS
                            | SyntaxKind::DYN_KW
                            | SyntaxKind::IMPL_KW
                    )
                ) {
                    return TraitBoundContext::Confirmed;
                }
                return TraitBoundContext::None;
            }
            SyntaxKind::BIN_EXPR
            | SyntaxKind::PREFIX_EXPR
            | SyntaxKind::CALL_EXPR
            | SyntaxKind::METHOD_CALL_EXPR
            | SyntaxKind::PAREN_EXPR
            | SyntaxKind::LET_STMT
            | SyntaxKind::PARAM
            | SyntaxKind::RECORD_FIELD
            | SyntaxKind::TUPLE_FIELD
            | SyntaxKind::CLOSURE_EXPR
            | SyntaxKind::EXPR_STMT
            | SyntaxKind::BLOCK_EXPR
            | SyntaxKind::RETURN_EXPR
            | SyntaxKind::IF_EXPR
            | SyntaxKind::MATCH_EXPR
            | SyntaxKind::WHILE_EXPR
            | SyntaxKind::FOR_EXPR
            | SyntaxKind::LOOP_EXPR
            | SyntaxKind::ARRAY_EXPR
            | SyntaxKind::TUPLE_EXPR
            | SyntaxKind::RECORD_EXPR
            | SyntaxKind::ARG_LIST => {
                return TraitBoundContext::None;
            }
            SyntaxKind::ERROR => {
                saw_error = true;
            }
            _ => {}
        }
    }
    if saw_error && matches!(prev_tok_kind, Some(SyntaxKind::DYN_KW)) {
        return TraitBoundContext::Probable;
    }
    TraitBoundContext::None
}

/// Format a qualified replacement path for insertion at `byte_start`, inserting a single leading
/// space when `qpath` begins with `::` directly after a `:` token (preventing invalid `T:::std`).
pub fn format_qualified_path_insert(src: &str, byte_start: u32, qpath: &str) -> String {
    if qpath.starts_with("::")
        && byte_start > 0
        && src.as_bytes().get((byte_start - 1) as usize) == Some(&b':')
    {
        format!(" {qpath}")
    } else {
        qpath.to_owned()
    }
}

/// Lexical names visible at the completion insertion point (enclosing generic type/const params,
/// local variables, and function-local items/imports) that would shadow a bare identifier or
/// module-level alias even if a module-level `use` were inserted.
#[derive(Default)]
pub(super) struct LexicalShadows {
    pub(super) type_names: FxHashSet<String>,
    pub(super) value_names: FxHashSet<String>,
}

impl LexicalShadows {
    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.type_names.is_empty() && self.value_names.is_empty()
    }

    #[inline]
    pub(super) fn shadows_kind(&self, name: &str, kind: Option<DefKind>) -> bool {
        match kind {
            Some(
                DefKind::Struct
                | DefKind::Enum
                | DefKind::Union
                | DefKind::Trait
                | DefKind::TypeAlias
                | DefKind::Module,
            ) => self.type_names.contains(name),
            Some(DefKind::Fn | DefKind::Const | DefKind::Static | DefKind::Variant) => {
                self.value_names.contains(name)
            }
            _ => self.type_names.contains(name) || self.value_names.contains(name),
        }
    }
}

#[inline(never)]
pub(super) fn collect_lexical_shadows_at(
    tree: &crate::syntax_tree::SyntaxTree,
    src: &str,
    byte_offset: u32,
    include_local_vars: bool,
    is_cfg_active: &dyn Fn(&str) -> bool,
) -> LexicalShadows {
    use rsym_parser::SyntaxKind;
    let mut out = LexicalShadows::default();
    let Some(tok_id) = tree.find_token_at(byte_offset).or_else(|| {
        byte_offset
            .checked_sub(1)
            .and_then(|o| tree.find_token_at(o))
    }) else {
        return out;
    };
    let ancestors = tree.ancestors(tree.tokens[tok_id as usize].parent);

    // 1. Enclosing generic parameters obeying Rust E0401 inheritance rules.
    let mut prev_item: Option<u32> = None;
    for &anc in &ancestors {
        let k = tree.nodes[anc as usize].kind;
        if !matches!(
            k,
            SyntaxKind::FN
                | SyntaxKind::IMPL
                | SyntaxKind::STRUCT
                | SyntaxKind::ENUM
                | SyntaxKind::UNION
                | SyntaxKind::TRAIT
                | SyntaxKind::TYPE_ALIAS
        ) {
            continue;
        }
        if let Some(prev) = prev_item {
            let prev_parent = tree.nodes[prev as usize].parent;
            let inherits = matches!(k, SyntaxKind::IMPL | SyntaxKind::TRAIT)
                && prev_parent != u32::MAX
                && tree.nodes[prev_parent as usize].kind == SyntaxKind::ASSOC_ITEM_LIST
                && tree.nodes[prev_parent as usize].parent == anc;
            if !inherits {
                break;
            }
        }
        if let Some(gpl) = tree.find_child(anc, SyntaxKind::GENERIC_PARAM_LIST) {
            for child in tree.child_nodes(gpl) {
                let ck = tree.nodes[child as usize].kind;
                if matches!(ck, SyntaxKind::TYPE_PARAM | SyntaxKind::CONST_PARAM)
                    && let Some(name_node) = tree.find_child(child, SyntaxKind::NAME)
                    && let Some(tid) = tree.first_ident_tok(name_node)
                {
                    let name = strip_raw_ident(tree.tok_text(src, tid)).to_owned();
                    if !name.is_empty() {
                        if ck == SyntaxKind::TYPE_PARAM {
                            out.type_names.insert(name);
                        } else {
                            out.value_names.insert(name);
                        }
                    }
                }
            }
        }
        prev_item = Some(anc);
    }

    // 2. If inside any enclosing block (including nested `fn g<T: ...>()` inside `fn f() { struct Out; ... }`),
    //    collect local variables (innermost fn only) and block-local items/imports across enclosing blocks.
    let in_fn_block = ancestors
        .iter()
        .any(|&a| tree.nodes[a as usize].kind == SyntaxKind::BLOCK_EXPR);
    if in_fn_block {
        if include_local_vars {
            for local_name in collect_visible_locals_in_tree(tree, src, byte_offset) {
                out.value_names.insert(local_name);
            }
        }
        for &anc in &ancestors {
            let k = tree.nodes[anc as usize].kind;
            if k == SyntaxKind::MODULE {
                break;
            }
            if k == SyntaxKind::BLOCK_EXPR {
                let stmt_list = tree.find_child(anc, SyntaxKind::STMT_LIST).unwrap_or(anc);
                for ch in tree.child_nodes(stmt_list) {
                    let ck = tree.nodes[ch as usize].kind;
                    match ck {
                        SyntaxKind::STRUCT
                        | SyntaxKind::ENUM
                        | SyntaxKind::UNION
                        | SyntaxKind::TRAIT
                        | SyntaxKind::TYPE_ALIAS
                        | SyntaxKind::MODULE => {
                            let item_txt = tree.node_text(src, ch);
                            if let Some(cfg_expr) = crate::overlay::extract_item_cfg_expr(item_txt)
                                && !is_cfg_active(&cfg_expr)
                            {
                                continue;
                            }
                            if let Some(nn) = tree.find_child(ch, SyntaxKind::NAME)
                                && let Some(tid) = tree.first_ident_tok(nn)
                            {
                                let name = strip_raw_ident(tree.tok_text(src, tid)).to_owned();
                                if !name.is_empty() {
                                    out.type_names.insert(name);
                                }
                            }
                        }
                        SyntaxKind::FN | SyntaxKind::CONST | SyntaxKind::STATIC => {
                            let item_txt = tree.node_text(src, ch);
                            if let Some(cfg_expr) = crate::overlay::extract_item_cfg_expr(item_txt)
                                && !is_cfg_active(&cfg_expr)
                            {
                                continue;
                            }
                            if let Some(nn) = tree.find_child(ch, SyntaxKind::NAME)
                                && let Some(tid) = tree.first_ident_tok(nn)
                            {
                                let name = strip_raw_ident(tree.tok_text(src, tid)).to_owned();
                                if !name.is_empty() {
                                    out.value_names.insert(name);
                                }
                            }
                        }
                        SyntaxKind::USE => {
                            let use_txt = tree.node_text(src, ch);
                            if let Some(cfg_expr) = crate::overlay::extract_item_cfg_expr(use_txt)
                                && !is_cfg_active(&cfg_expr)
                            {
                                continue;
                            }
                            for imp in crate::overlay::parse_use_statement_text(use_txt, false) {
                                if !imp.is_glob
                                    && imp.alias != "_"
                                    && let Some(ln) = imp.local_name()
                                {
                                    out.type_names.insert(ln.to_owned());
                                    out.value_names.insert(ln.to_owned());
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    out
}

/// Inspect tokens immediately following `byte_offset` ONCE per completion request so call/tuple
/// snippets (`(` / `::<`) and record-variant field snippets (`{ ... }`) never duplicate existing
/// suffixes — even when comments (`/* keep */`, `// ...`, nested block comments) or newlines
/// (LF/CRLF, any indentation including same-indent and zero-indent) intervene, while stopping
/// cleanly at statement terminators (`;`, `,`, `}`) and rejecting statement blocks.
pub(super) fn detect_existing_suffix(src: &str, byte_offset: u32) -> ExistingSuffix {
    let bytes = src.as_bytes();
    let mut pos = (byte_offset as usize).min(bytes.len());
    // Ensure `pos` sits on a valid UTF-8 boundary and advance past any remaining identifier chars
    // (including non-ASCII Unicode Rust identifiers).
    while pos < bytes.len() && !src.is_char_boundary(pos) {
        pos += 1;
    }
    if pos < bytes.len() {
        for ch in src[pos..].chars() {
            if ch == '_' || ch.is_alphanumeric() {
                pos += ch.len_utf8();
            } else {
                break;
            }
        }
    }

    // 1. Same-line `(` or `{` (skipping horizontal whitespace and inline block comments only).
    let mut same_line = pos;
    skip_ws_and_comments_bounded(bytes, &mut same_line, false, 512);
    if same_line < bytes.len() {
        if bytes[same_line] == b'(' {
            return ExistingSuffix {
                has_call_or_turbofish: true,
                has_record_brace: false,
            };
        }
        if bytes[same_line] == b'{' && looks_like_record_brace_block(src, same_line) {
            return ExistingSuffix {
                has_call_or_turbofish: false,
                has_record_brace: true,
            };
        }
    }

    // 2. Bounded cross-line/comment lookahead (max 512 bytes) for:
    //    - Turbofish `::<` (`iter.col\n    ::<Vec<_>>()`),
    //    - Multi-line call `(` at any indentation (`iter.col\n    ()`, `x.le\n()`) — Rust has no
    //      automatic semicolon insertion, so any `(` reached across pure whitespace/comments
    //      without an intervening `;`/`,`/`}` is syntactically a call argument list,
    //    - Multi-line record literal/pattern `{ field }` (`Error::WithDe\n    { depth, err }`).
    let mut across = same_line;
    let _ = skip_ws_and_comments_bounded(bytes, &mut across, true, 512);
    if across < bytes.len() {
        if bytes[across] == b'(' {
            return ExistingSuffix {
                has_call_or_turbofish: true,
                has_record_brace: false,
            };
        }
        if bytes[across] == b'{' && looks_like_record_brace_block(src, across) {
            return ExistingSuffix {
                has_call_or_turbofish: false,
                has_record_brace: true,
            };
        }
        if across + 2 <= bytes.len() && bytes[across] == b':' && bytes[across + 1] == b':' {
            let mut tf = across + 2;
            skip_ws_and_comments_bounded(bytes, &mut tf, true, 256);
            if tf < bytes.len() && bytes[tf] == b'<' {
                return ExistingSuffix {
                    has_call_or_turbofish: true,
                    has_record_brace: false,
                };
            }
        }
    }
    ExistingSuffix::default()
}

/// Returns `true` when the completion site already has a call suffix — either `(` or a
/// turbofish generic argument list `::<...>` — ignoring any remaining identifier bytes of the
/// token under cursor, trivia, and comments.
#[cfg(test)]
pub(super) fn has_existing_call_suffix(src: &str, byte_offset: u32) -> bool {
    detect_existing_suffix(src, byte_offset).has_call_or_turbofish
}

/// Returns `true` when `byte_offset` lies inside a `use ...;` import statement, where
/// call-site snippets (`foo()$0`) must never be emitted.
pub(super) fn in_use_statement(src: &str, byte_offset: u32) -> bool {
    let bytes = src.as_bytes();
    let end = (byte_offset as usize).min(bytes.len());
    let is_use_tree_open_brace = |open_pos: usize| -> bool {
        let mut p = open_pos;
        skip_ws_back(bytes, &mut p);
        if p >= 2 && bytes[p - 1] == b':' && bytes[p - 2] == b':' {
            return true;
        }
        let we = p;
        p = walk_back_rust_ident(src, we);
        &src[p..we] == "use" && (p == 0 || !is_ident_byte(bytes[p - 1]))
    };

    let mut i = end;
    while i > 0 {
        i -= 1;
        match bytes[i] {
            b';' => {
                i += 1;
                break;
            }
            b'}' => {
                // Only cross a balanced `{ ... }` group if it's a sibling `use` tree group
                // (e.g. `use foo::{a::{b}, $0}`), NOT a preceding item body (`mod foo {}`).
                let mut open_p = i + 1;
                if skip_delim_back(bytes, &mut open_p, b'{', b'}', i + 1)
                    && is_use_tree_open_brace(open_p)
                {
                    i = open_p;
                } else {
                    i += 1;
                    break;
                }
            }
            b'{' if !is_use_tree_open_brace(i) => {
                i += 1;
                break;
            }
            _ => {}
        }
    }
    let slice = src[i..end].trim_start();
    // Strip optional `pub` / `pub(...)` visibility prefix.
    let rest = if let Some(after_pub) = slice.strip_prefix("pub") {
        let after_ws = after_pub.trim_start();
        if let Some(in_paren) = after_ws.strip_prefix('(') {
            in_paren
                .find(')')
                .map(|c| in_paren[c + 1..].trim_start())
                .unwrap_or(after_ws)
        } else if after_pub.starts_with(char::is_whitespace) {
            after_ws
        } else {
            slice
        }
    } else {
        slice
    };
    rest.starts_with("use ")
        || rest.starts_with("use\t")
        || rest.starts_with("use\n")
        || rest.starts_with("use{")
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(super) enum FirstArgKind {
    #[default]
    None,
    Closure,
    FnPath,
    AsyncBlock,
    Range,
    StringLit,
    CharLit,
    IntLit,
    BoolLit,
    RefMut,
    Ref,
    OtherExpr,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(super) enum CallbackExpectedRet {
    #[default]
    None,
    Any,
    Bool,
    OptionOrResult,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(super) enum TypePosRole {
    #[default]
    None,
    FnRetTopLevel,
    ResultOkArg,
    ResultErrArg,
}

#[derive(Clone, Debug)]
pub(super) struct EnclosingRecordFieldCtx {
    pub(super) struct_path_segs: Vec<String>,
    pub(super) is_global: bool,
    pub(super) field_name: String,
    pub(super) wrapper_ctor: Option<&'static str>,
}

#[derive(Clone, Debug)]
pub(super) struct EnclosingCallArgCtx {
    pub(super) call_nid: Option<u32>,
    pub(super) is_method_call: bool,
    pub(super) arg_idx: usize,
    pub(super) open_paren_byte: u32,
}

#[derive(Clone, Debug, Default)]
pub(super) struct CompletionSiteCtx {
    pub(super) followed_by_open_paren: bool,
    pub(super) followed_by_open_brace: bool,
    pub(super) followed_by_open_angle: bool,
    pub(super) is_call_followed: bool,
    pub(super) call_arg_count: Option<usize>,
    pub(super) call_first_arg_is_closure: bool,
    pub(super) call_first_arg_is_range: bool,
    pub(super) first_arg_kind: FirstArgKind,
    pub(super) followed_by_colons: bool,
    pub(super) followed_path_seg: Option<String>,
    pub(super) followed_by_dot_or_try: bool,
    pub(super) followed_by_try: bool,
    pub(super) followed_chain_method: Option<String>,
    pub(super) followed_by_assign: bool,
    pub(super) in_unsafe_block: bool,
    pub(super) in_unsafe_expr_block: bool,
    pub(super) wants_bool: bool,
    pub(super) wants_iter: bool,
    pub(super) wants_iter_tuple: bool,
    pub(super) wants_int: bool,
    pub(super) wants_option_or_result: bool,
    pub(super) is_stmt_expr: bool,
    pub(super) is_value_expr: bool,
    pub(super) is_match_scrutinee: bool,
    pub(super) is_callback_arg: bool,
    pub(super) callback_expected_ret: CallbackExpectedRet,
    pub(super) is_strict_type_pos: bool,
    pub(super) type_pos_role: TypePosRole,
    pub(super) is_missing_ret_arrow: bool,
    pub(super) ret_arrow_insert_byte: u32,
    pub(super) ret_arrow_needs_leading_space: bool,
    pub(super) is_impl_trait_for: bool,
    pub(super) is_trait_bound: bool,
    pub(super) pattern_ctx: PatternCtx,
    pub(super) is_decl_name: bool,
    pub(super) is_assoc_item_list_slot: bool,
    pub(super) is_use_as_rename: bool,
    pub(super) expected_ty_head: Option<String>,
    pub(super) expected_ty: Option<crate::sig::TypeExpr>,
    pub(super) enclosing_call_arg: Option<EnclosingCallArgCtx>,
    pub(super) enclosing_record_field: Option<EnclosingRecordFieldCtx>,
    pub(super) assign_lhs_local: Option<String>,
    pub(super) expected_name: Option<String>,
    pub(super) expected_name_is_call_param: bool,
    pub(super) eq_lhs_member: Option<String>,
    pub(super) receiver_base_ident: Option<String>,
    pub(super) enclosing_fn_name: Option<String>,
    pub(super) let_binding_name: Option<String>,
    pub(super) call_arg_words: Vec<String>,
    pub(super) match_arm_pat_words: Vec<String>,
    pub(super) match_arm_exact_norm: Option<String>,
    pub(super) prior_match_arm_variants: Vec<String>,
    pub(super) last_prior_match_arm_variant: Option<String>,
}

impl CompletionSiteCtx {
    #[inline]
    pub(super) fn set_expected_ty(&mut self, te: crate::sig::TypeExpr) {
        if let Some(h) = te.head_name()
            && !h.is_empty()
            && h != "_"
        {
            self.expected_ty_head = Some(h.to_owned());
        }
        self.expected_ty = Some(te);
    }
}

/// Detect `impl <Trait> for <Type>` trait-header position (both `impl $0 for Bar {}` and
/// `impl outer::$0 for Bar {}`).
pub(super) fn is_impl_trait_for_header(
    tree: &crate::syntax_tree::SyntaxTree,
    src: &str,
    prefix_start: u32,
    byte_offset: u32,
) -> bool {
    use crate::syntax_tree::Child;
    use rsym_parser::SyntaxKind;

    // 1. AST check on enclosing `IMPL` node.
    if let Some(tok_id) = tree.find_token_at(prefix_start).or_else(|| {
        prefix_start
            .checked_sub(1)
            .and_then(|o| tree.find_token_at(o))
    }) {
        for anc in tree.ancestors(tree.tokens[tok_id as usize].parent) {
            match tree.nodes[anc as usize].kind {
                SyntaxKind::GENERIC_ARG_LIST => {
                    // Only bail out when cursor sits strictly INSIDE `<...>` (after `L_ANGLE`),
                    // NOT when cursor sits right before `<...>` (`impl ops::$0<Node> for Grammar`).
                    let after_open_angle = tree.nodes[anc as usize].children.iter().any(|ch| {
                        matches!(*ch, Child::Tok(tid)
                            if tree.tokens[tid as usize].kind == SyntaxKind::L_ANGLE
                                && tree.tokens[tid as usize].byte_end <= prefix_start)
                    });
                    if after_open_angle {
                        return false;
                    }
                }
                SyntaxKind::ASSOC_ITEM_LIST
                | SyntaxKind::WHERE_CLAUSE
                | SyntaxKind::GENERIC_PARAM_LIST
                | SyntaxKind::BLOCK_EXPR => {
                    break;
                }
                SyntaxKind::IMPL => {
                    let has_for_after = tree.nodes[anc as usize].children.iter().any(|ch| {
                        matches!(*ch, Child::Tok(tid)
                            if tree.tokens[tid as usize].kind == SyntaxKind::FOR_KW
                                && tree.tokens[tid as usize].byte_start >= byte_offset)
                    });
                    if has_for_after {
                        return true;
                    }
                    break;
                }
                _ => {}
            }
        }
    }

    // 2. Fallback lexical check for incomplete `impl outer::$0 for Bar { }` when parser emits ERROR.
    let bytes = src.as_bytes();
    let mut i = (prefix_start as usize).min(bytes.len());
    skip_path_with_generics_back(bytes, &mut i);
    skip_ws_back(bytes, &mut i);
    if skip_delim_back(bytes, &mut i, b'<', b'>', usize::MAX) {
        skip_ws_back(bytes, &mut i);
    }
    let kw_end = i;
    i = walk_back_rust_ident(src, kw_end);
    if &src[i..kw_end] == "impl" {
        // Check forward before `{` or `;` for keyword `for`.
        let after_start = (byte_offset as usize).min(bytes.len());
        let after_end = (after_start + 256).min(bytes.len());
        let tb = &bytes[after_start..after_end];
        let mut j = 0usize;
        let mut ang = 0i32;
        while j < tb.len() {
            match tb[j] {
                b'{' | b';' => break,
                b'<' => ang += 1,
                b'>' if ang > 0 => ang -= 1,
                _ if ang == 0
                    && j + 3 <= tb.len()
                    && &tb[j..j + 3] == b"for"
                    && (j == 0 || !is_ident_byte(tb[j - 1]))
                    && (j + 3 == tb.len() || !is_ident_byte(tb[j + 3])) =>
                {
                    return true;
                }
                _ => {}
            }
            j += 1;
        }
    }
    false
}

/// Count top-level comma-separated arguments inside `(...)` starting at `open_paren`.
pub(super) fn count_call_args_at_paren(src: &str, open_paren: usize) -> Option<usize> {
    let bytes = src.as_bytes();
    if bytes.get(open_paren) != Some(&b'(') {
        return None;
    }
    let limit = (open_paren + 2048).min(bytes.len());
    let mut i = open_paren + 1;
    let (mut paren, mut brace, mut brack, mut angle) = (1i32, 0i32, 0i32, 0i32);
    let (mut has_non_ws, mut commas, mut last_was_comma) = (false, 0usize, false);
    while i < limit && paren > 0 {
        if let Some(next) =
            crate::text_scan::skip_rust_comment_or_string_no_char(&bytes[..limit], i)
        {
            if bytes[i] == b'"' {
                has_non_ws = true;
                last_was_comma = false;
            }
            i = next;
            continue;
        }
        match bytes[i] {
            b'(' => {
                paren += 1;
                has_non_ws = true;
                last_was_comma = false;
            }
            b')' => {
                paren -= 1;
                if paren == 0 {
                    break;
                }
            }
            b'{' => {
                brace += 1;
                has_non_ws = true;
                last_was_comma = false;
            }
            b'}' => brace = (brace - 1).max(0),
            b'[' => {
                brack += 1;
                has_non_ws = true;
                last_was_comma = false;
            }
            b']' => brack = (brack - 1).max(0),
            b'<' if paren == 1 && brace == 0 && brack == 0 => {
                angle += 1;
                has_non_ws = true;
                last_was_comma = false;
            }
            b'>' if paren == 1 && brace == 0 && brack == 0 && angle > 0 => angle -= 1,
            b',' if paren == 1 && brace == 0 && brack == 0 && angle == 0 => {
                commas += 1;
                last_was_comma = true;
            }
            b if !b.is_ascii_whitespace() => {
                has_non_ws = true;
                last_was_comma = false;
            }
            _ => {}
        }
        i += 1;
    }
    if paren != 0 {
        return None;
    }
    if !has_non_ws {
        Some(0)
    } else if last_was_comma {
        Some(commas)
    } else {
        Some(commas + 1)
    }
}

/// Analyze syntactic and type-context signals ONCE per completion request (zero disk I/O).
pub(super) fn analyze_site_context(
    tree: &crate::syntax_tree::SyntaxTree,
    src: &str,
    prefix_start: u32,
    byte_offset: u32,
    in_use: bool,
    is_dot: bool,
) -> CompletionSiteCtx {
    use rsym_parser::SyntaxKind;

    let mut ctx = CompletionSiteCtx::default();
    let bytes = src.as_bytes();

    // 1. Inspect right-hand tokens immediately following the current identifier.
    let mut after = (byte_offset as usize).min(bytes.len());
    while after < bytes.len() && !src.is_char_boundary(after) {
        after += 1;
    }
    for ch in src[after..].chars() {
        if ch == '_' || ch.is_alphanumeric() {
            after += ch.len_utf8();
        } else {
            break;
        }
    }
    let mut rhs = after;
    skip_ws_and_comments_bounded(bytes, &mut rhs, true, 256);
    if rhs < bytes.len() {
        if bytes[rhs] == b'(' {
            let same_line_paren = !bytes[after..rhs].contains(&b'\n');
            ctx.followed_by_open_paren = same_line_paren;
            ctx.is_call_followed = same_line_paren;
            if same_line_paren {
                ctx.call_arg_count = count_call_args_at_paren(src, rhs);
                ctx.call_arg_words = extract_call_arg_words(src, rhs);
                ctx.first_arg_kind = classify_first_call_arg(src, rhs);
                ctx.call_first_arg_is_closure = ctx.first_arg_kind == FirstArgKind::Closure;
                ctx.call_first_arg_is_range = ctx.first_arg_kind == FirstArgKind::Range;
            }
            // Look past matching `)` for chained `.method` or `?`.
            if let Some(close) = find_matching_delim_fwd(bytes, rhs, b'(', b')', 2048) {
                let mut post = close + 1;
                skip_ws_and_comments_bounded(bytes, &mut post, true, 128);
                if post < bytes.len() {
                    if bytes[post] == b'?' {
                        ctx.followed_by_dot_or_try = true;
                        ctx.followed_by_try = true;
                        ctx.wants_option_or_result = true;
                    } else if bytes[post] == b'.' && bytes.get(post + 1) != Some(&b'.') {
                        ctx.followed_by_dot_or_try = true;
                        if let Some(mname) = scan_ident_after_dot(src, post) {
                            if is_option_or_result_chain_method(mname) {
                                ctx.wants_option_or_result = true;
                            } else if is_iter_chain_method(mname) {
                                ctx.wants_iter = true;
                            }
                            ctx.followed_chain_method = Some(mname.to_owned());
                        }
                    }
                }
            }
        } else if bytes[rhs] == b'{' {
            ctx.followed_by_open_brace = looks_like_record_brace_block(src, rhs);
        } else if bytes[rhs] == b'<'
            && !is_dot
            && !in_use
            && bytes.get(rhs + 1).is_none_or(|&b| b != b'=' && b != b'<')
        {
            ctx.followed_by_open_angle = true;
        } else if rhs + 2 <= bytes.len() && bytes[rhs] == b':' && bytes[rhs + 1] == b':' {
            let mut tf = rhs + 2;
            skip_ws_and_comments_bounded(bytes, &mut tf, true, 128);
            if tf < bytes.len() && bytes[tf] == b'<' {
                ctx.is_call_followed = true;
                if let Some(close_ang) = find_matching_delim_fwd(bytes, tf, b'<', b'>', 512) {
                    let mut ap = close_ang + 1;
                    skip_ws_and_comments_bounded(bytes, &mut ap, true, 128);
                    if ap < bytes.len() && bytes[ap] == b'(' {
                        ctx.followed_by_open_paren = true;
                        ctx.call_arg_count = count_call_args_at_paren(src, ap);
                        ctx.call_arg_words = extract_call_arg_words(src, ap);
                    }
                }
            } else {
                ctx.followed_by_colons = true;
                if tf < bytes.len() && is_ident_byte(bytes[tf]) {
                    let mut seg_e = tf;
                    if bytes[seg_e] == b'r' && bytes.get(seg_e + 1) == Some(&b'#') {
                        seg_e += 2;
                    }
                    let id_s = seg_e;
                    while seg_e < bytes.len() && is_ident_byte(bytes[seg_e]) {
                        seg_e += 1;
                    }
                    if seg_e > id_s {
                        ctx.followed_path_seg = Some(src[id_s..seg_e].to_owned());
                    }
                }
            }
        } else if bytes[rhs] == b'?' {
            ctx.followed_by_dot_or_try = true;
            ctx.followed_by_try = true;
            ctx.wants_option_or_result = true;
        } else if bytes[rhs] == b'.' && bytes.get(rhs + 1) != Some(&b'.') {
            ctx.followed_by_dot_or_try = true;
            if let Some(mname) = scan_ident_after_dot(src, rhs) {
                if is_option_or_result_chain_method(mname) {
                    ctx.wants_option_or_result = true;
                } else if is_iter_chain_method(mname) {
                    ctx.wants_iter = true;
                }
                ctx.followed_chain_method = Some(mname.to_owned());
            }
        } else if bytes[rhs] == b'=' && bytes.get(rhs + 1) != Some(&b'=') {
            ctx.followed_by_assign = true;
        }
    }

    // 2. Check `use ... as $0` rename position.
    if in_use {
        let mut p = (prefix_start as usize).min(bytes.len());
        skip_ws_back(bytes, &mut p);
        let we = p;
        p = walk_back_rust_ident(src, we);
        if &src[p..we] == "as" && (p == 0 || !is_ident_byte(bytes[p - 1])) {
            ctx.is_use_as_rename = true;
        }
    }

    // 3. Check `impl <Trait> for <Type>` and trait-bound context.
    if !is_dot && !in_use {
        ctx.is_impl_trait_for = is_impl_trait_for_header(tree, src, prefix_start, byte_offset);
        ctx.is_trait_bound = ctx.is_impl_trait_for
            || classify_trait_bound_context(tree, prefix_start) != TraitBoundContext::None;
    }

    // 4. Inspect `SyntaxTree` ancestors around `prefix_start` / `byte_offset`.
    //    When the cursor sits on whitespace or a closing delimiter (e.g. `Foo { x: $0 }`,
    //    `fn func(_: Enum::$0) {}`), anchor on the immediately preceding non-trivia token!
    let raw_tok = tree.find_token_at(prefix_start);
    let anchor_tok = match raw_tok {
        Some(tid)
            if tree.tokens[tid as usize].byte_start < prefix_start
                || matches!(
                    tree.tokens[tid as usize].kind,
                    SyntaxKind::IDENT
                        | SyntaxKind::CRATE_KW
                        | SyntaxKind::SUPER_KW
                        | SyntaxKind::SELF_KW
                        | SyntaxKind::SELF_TYPE_KW
                ) =>
        {
            Some(tid)
        }
        _ => tree
            .tokens
            .iter()
            .enumerate()
            .rev()
            .find(|(_, t)| t.byte_end <= prefix_start)
            .map(|(idx, _)| idx as u32)
            .or(raw_tok),
    };

    if let Some(tok_id) = anchor_tok {
        let ancestors = tree.ancestors(tree.tokens[tok_id as usize].parent);
        // Check unsafe block/fn enclosing context and control-flow headers (`if`/`while`/`for`/`match`).
        for &anc in &ancestors {
            let k = tree.nodes[anc as usize].kind;
            if matches!(k, SyntaxKind::BLOCK_EXPR | SyntaxKind::FN) {
                let txt = tree.node_text(src, anc).trim_start();
                if txt.starts_with("unsafe ") || txt.starts_with("unsafe{") {
                    ctx.in_unsafe_block = true;
                    if k == SyntaxKind::BLOCK_EXPR {
                        ctx.in_unsafe_expr_block = true;
                    }
                    break;
                }
                if txt.contains(" unsafe fn ") {
                    ctx.in_unsafe_block = true;
                    break;
                }
            }
        }
        // Clear `followed_by_open_brace` whenever cursor sits in an `if`/`while`/`for`/`match`
        // header before its body `{`, and detect `match` scrutinee position!
        for &anc in &ancestors {
            let k = tree.nodes[anc as usize].kind;
            if matches!(k, SyntaxKind::BLOCK_EXPR | SyntaxKind::MATCH_ARM_LIST) {
                break;
            }
            match k {
                SyntaxKind::IF_EXPR | SyntaxKind::WHILE_EXPR | SyntaxKind::FOR_EXPR => {
                    ctx.followed_by_open_brace = false;
                    break;
                }
                SyntaxKind::MATCH_EXPR => {
                    ctx.followed_by_open_brace = false;
                    ctx.is_match_scrutinee = true;
                    ctx.is_value_expr = true;
                    break;
                }
                _ => {}
            }
        }

        if !is_dot && !in_use {
            let (_, cur_clamped, ident_end) = ident_span_at(src, byte_offset);
            let at_ident_end = ident_end == cur_clamped;
            // Detect declaration name position (`struct Str$0`, `enum Foo { Barba$0() }`, `fn f$0`, `trait T$0`, `mod m$0`)
            // when typing at the end of the declaration identifier.
            if at_ident_end && let Some(&first_anc) = ancestors.first() {
                let fk = tree.nodes[first_anc as usize].kind;
                if fk == SyntaxKind::NAME
                    && let Some(&grand) = ancestors.get(1)
                {
                    let gk = tree.nodes[grand as usize].kind;
                    if matches!(
                        gk,
                        SyntaxKind::STRUCT
                            | SyntaxKind::ENUM
                            | SyntaxKind::UNION
                            | SyntaxKind::TRAIT
                            | SyntaxKind::FN
                            | SyntaxKind::MODULE
                            | SyntaxKind::VARIANT
                            | SyntaxKind::TYPE_ALIAS
                            | SyntaxKind::CONST
                            | SyntaxKind::STATIC
                            | SyntaxKind::RECORD_FIELD
                    ) {
                        ctx.is_decl_name = true;
                    }
                }
            }
            // Fallback lexical check for incomplete item declaration (`struct Str$0`, `enum Foo { Barba$0() }`).
            if at_ident_end && !ctx.is_decl_name {
                let mut p = (prefix_start as usize).min(bytes.len());
                skip_ws_back(bytes, &mut p);
                let we = p;
                p = walk_back_rust_ident(src, we);
                if matches!(
                    &src[p..we],
                    "struct" | "enum" | "union" | "trait" | "mod" | "fn"
                ) && (p == 0 || !is_ident_byte(bytes[p - 1]))
                    && !ancestors
                        .iter()
                        .any(|&a| tree.nodes[a as usize].kind == SyntaxKind::TUPLE_FIELD_LIST)
                {
                    ctx.is_decl_name = true;
                }
            }
            // Detect direct slot inside `trait Foo { som$0 }` or `impl Foo { som$0 }` (`ASSOC_ITEM_LIST`).
            if !ctx.is_decl_name {
                for &anc in &ancestors {
                    let k = tree.nodes[anc as usize].kind;
                    if matches!(
                        k,
                        SyntaxKind::FN
                            | SyntaxKind::CONST
                            | SyntaxKind::TYPE_ALIAS
                            | SyntaxKind::MACRO_CALL
                            | SyntaxKind::BLOCK_EXPR
                            | SyntaxKind::PARAM_LIST
                            | SyntaxKind::RET_TYPE
                            | SyntaxKind::WHERE_CLAUSE
                    ) {
                        break;
                    }
                    if k == SyntaxKind::ASSOC_ITEM_LIST {
                        ctx.is_assoc_item_list_slot = true;
                        break;
                    }
                }
            }

            // Detect strict type position (`fn f(_: Enum::$0)`, `let x: Ty`, `-> Ty`, `Vec<Ty>`).
            for &anc in &ancestors {
                let k = tree.nodes[anc as usize].kind;
                match k {
                    SyntaxKind::ARRAY_TYPE => {
                        // `[T; LEN]` — before `;` is type position, AFTER `;` is a const
                        // expression position (`_f4: [(); Self::ASSOC]`)!
                        let after_semi = tree.nodes[anc as usize].children.iter().any(|c| {
                            matches!(*c, crate::syntax_tree::Child::Tok(tid)
                                if tree.tokens[tid as usize].kind == SyntaxKind::SEMICOLON
                                    && tree.tokens[tid as usize].byte_end <= byte_offset)
                        });
                        if !after_semi {
                            ctx.is_strict_type_pos = true;
                        }
                        break;
                    }
                    SyntaxKind::PATH_TYPE
                    | SyntaxKind::RET_TYPE
                    | SyntaxKind::GENERIC_ARG_LIST
                    | SyntaxKind::TUPLE_FIELD
                    | SyntaxKind::RECORD_FIELD
                    | SyntaxKind::REF_TYPE
                    | SyntaxKind::PTR_TYPE
                    | SyntaxKind::SLICE_TYPE
                    | SyntaxKind::TUPLE_TYPE
                    | SyntaxKind::FN_PTR_TYPE => {
                        ctx.is_strict_type_pos = true;
                        if k == SyntaxKind::RET_TYPE
                            || ancestors
                                .iter()
                                .any(|&a| tree.nodes[a as usize].kind == SyntaxKind::RET_TYPE)
                        {
                            for &fa in &ancestors {
                                if tree.nodes[fa as usize].kind == SyntaxKind::FN {
                                    if let Some(nn) = tree.find_child(fa, SyntaxKind::NAME)
                                        && let Some(tid) = tree.first_ident_tok(nn)
                                    {
                                        ctx.enclosing_fn_name = Some(
                                            strip_raw_ident(tree.tok_text(src, tid)).to_owned(),
                                        );
                                    }
                                    break;
                                }
                            }
                        }
                        break;
                    }
                    SyntaxKind::PARAM => {
                        // Inside `fn f(x: $0)` (after `:`) is type pos; before `:` is pattern pos!
                        if find_node_tok_span(tree, anc, SyntaxKind::COLON)
                            .is_some_and(|(_, c)| byte_offset >= c)
                        {
                            ctx.is_strict_type_pos = true;
                        }
                        break;
                    }
                    SyntaxKind::LET_STMT | SyntaxKind::CONST | SyntaxKind::STATIC => {
                        let colon =
                            find_node_tok_span(tree, anc, SyntaxKind::COLON).map(|(_, e)| e);
                        let eq = find_node_tok_span(tree, anc, SyntaxKind::EQ).map(|(s, _)| s);
                        if let Some(c) = colon
                            && byte_offset >= c
                            && eq.is_none_or(|e| byte_offset <= e)
                        {
                            ctx.is_strict_type_pos = true;
                        }
                        break;
                    }
                    SyntaxKind::EXPR_STMT
                    | SyntaxKind::CALL_EXPR
                    | SyntaxKind::METHOD_CALL_EXPR
                    | SyntaxKind::RECORD_EXPR
                    | SyntaxKind::MATCH_GUARD
                    | SyntaxKind::MATCH_ARM
                    | SyntaxKind::MATCH_EXPR
                    | SyntaxKind::IF_EXPR
                    | SyntaxKind::WHILE_EXPR
                    | SyntaxKind::BLOCK_EXPR => break,
                    _ => {}
                }
            }

            // Detect missing `->` return type position directly after a `fn` parameter list
            // (`fn x() u$0`, `fn foo() $0`, `fn foo() foo::$0`, `fn foo()$0`, `identity! { fn foo() u$0 }`).
            if !ctx.is_decl_name && !ctx.is_trait_bound {
                let mut ret_start = (prefix_start as usize).min(bytes.len());
                loop {
                    let mut p = ret_start;
                    skip_ws_back(bytes, &mut p);
                    if p >= 2 && bytes[p - 1] == b':' && bytes[p - 2] == b':' {
                        let mut seg_e = p - 2;
                        skip_ws_back(bytes, &mut seg_e);
                        let seg_s = walk_back_rust_ident(src, seg_e);
                        if seg_s < seg_e {
                            ret_start = seg_s;
                            continue;
                        }
                    }
                    break;
                }
                let mut rp = ret_start;
                skip_ws_back(bytes, &mut rp);
                let mut q = rp;
                if !src[rp..ret_start].contains("->")
                    && skip_delim_back(bytes, &mut q, b'(', b')', rp)
                {
                    skip_ws_back(bytes, &mut q);
                    if skip_delim_back(bytes, &mut q, b'<', b'>', usize::MAX) {
                        skip_ws_back(bytes, &mut q);
                    }
                    let name_s = walk_back_rust_ident(src, q);
                    if name_s < q {
                        let mut kw_e = name_s;
                        skip_ws_back(bytes, &mut kw_e);
                        let kw_s = walk_back_rust_ident(src, kw_e);
                        if &src[kw_s..kw_e] == "fn" {
                            ctx.is_strict_type_pos = true;
                            ctx.is_missing_ret_arrow = true;
                            ctx.ret_arrow_insert_byte = ret_start as u32;
                            ctx.ret_arrow_needs_leading_space =
                                ret_start > 0 && bytes[ret_start - 1] == b')';
                        }
                    }
                }
            }
        }

        // Detect pattern position (`match`, `if let`, `let`, `fn` param, closure param).
        if !is_dot && !in_use && !ctx.is_strict_type_pos && !ctx.is_decl_name && !ctx.is_trait_bound
        {
            ctx.pattern_ctx =
                classify_pattern_context(tree, src, prefix_start, byte_offset, &ancestors);
        }
        if !ctx.is_strict_type_pos {
            ctx.followed_by_open_angle = false;
        } else if !is_dot && !in_use {
            // Classify top-level fn return type (`fn f() -> mod::|`) vs `Result<Ok, Err>` generic args.
            for &anc in &ancestors {
                let k = tree.nodes[anc as usize].kind;
                if k == SyntaxKind::GENERIC_ARG_LIST {
                    let parent = tree.nodes[anc as usize].parent;
                    let owner_is_result = parent != u32::MAX
                        && tree.nodes[parent as usize].kind == SyntaxKind::PATH_SEGMENT
                        && tree.first_ident_tok(parent).is_some_and(|tid| {
                            strip_raw_ident(tree.tok_text(src, tid)) == "Result"
                        });
                    if owner_is_result {
                        let mut arg_idx = 0usize;
                        for ch in &tree.nodes[anc as usize].children {
                            if let crate::syntax_tree::Child::Tok(tid) = *ch
                                && tree.tokens[tid as usize].kind == SyntaxKind::COMMA
                                && tree.tokens[tid as usize].byte_end <= prefix_start
                            {
                                arg_idx += 1;
                            }
                        }
                        ctx.type_pos_role = match arg_idx {
                            0 => TypePosRole::ResultOkArg,
                            1 => TypePosRole::ResultErrArg,
                            _ => TypePosRole::None,
                        };
                    }
                    break;
                }
                if k == SyntaxKind::RET_TYPE {
                    ctx.type_pos_role = TypePosRole::FnRetTopLevel;
                    break;
                }
                if matches!(
                    k,
                    SyntaxKind::TUPLE_TYPE
                        | SyntaxKind::SLICE_TYPE
                        | SyntaxKind::ARRAY_TYPE
                        | SyntaxKind::PARAM
                        | SyntaxKind::RECORD_FIELD
                        | SyntaxKind::LET_STMT
                        | SyntaxKind::BLOCK_EXPR
                ) {
                    break;
                }
            }
        }

        // 5. Inspect enclosing expression context for semantic ranking (bool / iter / int / stmt / value / expected_ty).
        let expr_start = find_expr_chain_start(src, prefix_start as usize, is_dot);
        if is_dot {
            let mut r_end = (prefix_start as usize).min(bytes.len());
            while r_end > 0 && bytes[r_end - 1].is_ascii_whitespace() {
                r_end -= 1;
            }
            if r_end > 0 && bytes[r_end - 1] == b'.' {
                let recv_slice = src.get(expr_start..r_end - 1).map(str::trim).unwrap_or("");
                let base_end = recv_slice
                    .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                    .unwrap_or(recv_slice.len());
                let base = strip_raw_ident(&recv_slice[..base_end]);
                if !base.is_empty() && base != "self" && base.bytes().all(is_ident_byte) {
                    ctx.receiver_base_ident = Some(base.to_owned());
                }
            }
        }
        // Strip leading unary `&`, `&mut`, `*` before `expr_start` for `expected_name` / binding analysis
        // (`let this_value = &params.|;`, `match &self.| {`).
        let mut before_expr = expr_start;
        skip_ws_back(bytes, &mut before_expr);
        let mut before_unary = before_expr;
        for _ in 0..3 {
            if before_unary > 0 && matches!(bytes[before_unary - 1], b'&' | b'*') {
                if bytes[before_unary - 1] == b'&'
                    && before_unary >= 2
                    && bytes[before_unary - 2] == b'&'
                {
                    break;
                }
                before_unary -= 1;
                skip_ws_back(bytes, &mut before_unary);
            } else if before_unary >= 3
                && &bytes[before_unary - 3..before_unary] == b"mut"
                && (before_unary == 3 || !is_ident_byte(bytes[before_unary - 4]))
            {
                let mut probe = before_unary - 3;
                skip_ws_back(bytes, &mut probe);
                if probe > 0 && bytes[probe - 1] == b'&' {
                    before_unary = probe - 1;
                    skip_ws_back(bytes, &mut before_unary);
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        // Check preceding token/operator/keyword before the expression chain.
        if before_unary > 0 {
            let pb = bytes[before_unary - 1];
            if (pb == b'!' && bytes.get(before_unary.saturating_sub(2)) != Some(&b'='))
                || (before_unary >= 2
                    && ((pb == b'&' && bytes[before_unary - 2] == b'&')
                        || (pb == b'|' && bytes[before_unary - 2] == b'|')))
            {
                ctx.wants_bool = true;
                ctx.is_value_expr = true;
            } else if matches!(pb, b'<' | b'>' | b'+' | b'-' | b'*' | b'/' | b'%')
                && !(pb == b'>' && before_unary >= 2 && bytes[before_unary - 2] == b'=')
            {
                ctx.wants_int = true;
                ctx.is_value_expr = true;
            } else if pb == b'=' {
                ctx.is_value_expr = true;
                if before_unary >= 2 && matches!(bytes[before_unary - 2], b'=' | b'!') {
                    ctx.wants_bool = false;
                    let mut lp = before_unary - 2;
                    skip_ws_back(bytes, &mut lp);
                    if lp > 0 {
                        if bytes[lp - 1] == b'"' {
                            ctx.expected_ty_head = Some("str".to_owned());
                        } else if bytes[lp - 1].is_ascii_digit() {
                            ctx.wants_int = true;
                        } else {
                            let mut mp = lp;
                            skip_delim_back(bytes, &mut mp, b'(', b')', 64);
                            let mend = mp;
                            let mstart = walk_back_rust_ident(src, mend);
                            let mword = strip_raw_ident(&src[mstart..mend]);
                            if !mword.is_empty() {
                                let mut before_m = mstart;
                                skip_ws_back(bytes, &mut before_m);
                                if before_m > 0
                                    && bytes[before_m - 1] == b'.'
                                    && !(before_m >= 2 && bytes[before_m - 2] == b'.')
                                {
                                    ctx.eq_lhs_member = Some(mword.to_owned());
                                } else if matches!(mword, "true" | "false") {
                                    ctx.wants_bool = true;
                                } else if matches!(mword, "Some" | "None" | "Ok" | "Err") {
                                    ctx.wants_option_or_result = true;
                                }
                            }
                        }
                    }
                }
            } else if matches!(pb, b'(' | b',' | b'[' | b':') {
                ctx.is_value_expr = true;
                if pb == b'(' && !ctx.is_call_followed {
                    // Only treat `Type::method` as a callback method reference inside higher-order
                    // combinators (`.map(String::as_str)`, `.and_then(...)`, `.filter_map(...)`),
                    // NOT inside `.unwrap_or(SystemTime::UNIX_EPOCH)` or `is_keyword(Edition::LATEST)`!
                    let mut p = before_unary - 1;
                    while p > 0 && bytes[p - 1].is_ascii_whitespace() {
                        p -= 1;
                    }
                    let ce = p;
                    let cs = walk_back_rust_ident(src, ce);
                    let callee = strip_raw_ident(&src[cs..ce]);
                    ctx.callback_expected_ret = match callee {
                        "any" | "all" | "filter" | "retain" | "take_while" | "skip_while"
                        | "partition" | "position" | "rposition" | "find" | "rfind"
                        | "is_some_and" | "is_ok_and" | "is_err_and" | "starts_with"
                        | "ends_with" | "contains" | "trim_matches" | "trim_start_matches"
                        | "trim_end_matches" => CallbackExpectedRet::Bool,
                        "and_then" | "filter_map" | "find_map" | "or_else" => {
                            CallbackExpectedRet::OptionOrResult
                        }
                        "map"
                        | "map_err"
                        | "flat_map"
                        | "for_each"
                        | "try_for_each"
                        | "inspect"
                        | "inspect_err"
                        | "unwrap_or_else"
                        | "ok_or_else"
                        | "map_or"
                        | "map_or_else"
                        | "sort_by"
                        | "sort_by_key"
                        | "sort_unstable_by"
                        | "sort_unstable_by_key"
                        | "min_by_key"
                        | "max_by_key"
                        | "then_with"
                        | "split"
                        | "rsplit"
                        | "matches"
                        | "rmatches" => CallbackExpectedRet::Any,
                        _ => CallbackExpectedRet::None,
                    };
                    ctx.is_callback_arg = ctx.callback_expected_ret != CallbackExpectedRet::None;
                }
            } else if is_ident_byte(pb) {
                let mut ws = before_unary;
                while ws > 0 && is_ident_byte(bytes[ws - 1]) {
                    ws -= 1;
                }
                match &src[ws..before_unary] {
                    "if" | "while" => {
                        ctx.wants_bool = true;
                        ctx.is_value_expr = true;
                        // `{` after `if expr` / `while expr` starts a block, NOT a struct literal!
                        ctx.followed_by_open_brace = false;
                    }
                    "in" => {
                        ctx.wants_iter = true;
                        ctx.is_value_expr = true;
                        ctx.followed_by_open_brace = false;
                        // Detect `for (a, b) in expr.|` 2-tuple destructuring!
                        let mut p = ws;
                        while p > 0 && bytes[p - 1].is_ascii_whitespace() {
                            p -= 1;
                        }
                        if p > 0 && bytes[p - 1] == b')' {
                            let mut q = p - 1;
                            let mut depth = 1i32;
                            let mut has_comma = false;
                            let floor = q.saturating_sub(128);
                            while q > floor && depth > 0 {
                                q -= 1;
                                match bytes[q] {
                                    b')' => depth += 1,
                                    b'(' => depth -= 1,
                                    b',' if depth == 1 => has_comma = true,
                                    _ => {}
                                }
                            }
                            if depth == 0 && has_comma {
                                ctx.wants_iter_tuple = true;
                            }
                        }
                    }
                    "return" => {
                        ctx.is_value_expr = true;
                    }
                    "match" => {
                        ctx.is_value_expr = true;
                        ctx.followed_by_open_brace = false;
                    }
                    _ => {}
                }
            } else if matches!(pb, b';' | b'{' | b'}') {
                // Expression starts at statement boundary; check if terminated by `;` after call/ident.
                let tail_end = if ctx.followed_by_open_paren {
                    find_matching_delim_fwd(bytes, rhs, b'(', b')', 2048).map_or(rhs, |c| c + 1)
                } else {
                    rhs
                };
                let mut post = tail_end;
                skip_ws_and_comments_bounded(bytes, &mut post, true, 64);
                if post < bytes.len() && bytes[post] == b';' {
                    ctx.is_stmt_expr = true;
                }
            }
        }
        // Right-hand binary operators after expression (`x.| < 10`, `x.| && ...`, `x.| == 0`).
        let post_expr_pos = if ctx.followed_by_open_paren {
            find_matching_delim_fwd(bytes, rhs, b'(', b')', 2048).map_or(rhs, |c| c + 1)
        } else {
            rhs
        };
        let mut pe = post_expr_pos;
        skip_ws_and_comments_bounded(bytes, &mut pe, true, 64);
        if pe < bytes.len() {
            if pe + 1 < bytes.len()
                && ((bytes[pe] == b'&' && bytes[pe + 1] == b'&')
                    || (bytes[pe] == b'|' && bytes[pe + 1] == b'|'))
            {
                ctx.wants_bool = true;
                ctx.is_value_expr = true;
            } else if matches!(bytes[pe], b'<' | b'>' | b'+' | b'-' | b'*' | b'/' | b'%')
                && !(bytes[pe] == b'-' && bytes.get(pe + 1) == Some(&b'>'))
            {
                ctx.wants_int = true;
                ctx.wants_bool = false;
                ctx.is_value_expr = true;
            } else if pe + 1 < bytes.len()
                && ((bytes[pe] == b'=' && bytes[pe + 1] == b'=')
                    || (bytes[pe] == b'!' && bytes[pe + 1] == b'='))
            {
                ctx.is_value_expr = true;
                let mut rhs_cmp = pe + 2;
                skip_ws_and_comments_bounded(bytes, &mut rhs_cmp, true, 32);
                if rhs_cmp < bytes.len() {
                    let tail = &src[rhs_cmp..];
                    let rhs_is_bool_lit = (tail.starts_with("true")
                        && !tail.as_bytes().get(4).copied().is_some_and(is_ident_byte))
                        || (tail.starts_with("false")
                            && !tail.as_bytes().get(5).copied().is_some_and(is_ident_byte));
                    if !rhs_is_bool_lit {
                        // `if p.at(...) && p.nth(1) == T!['(']` compares non-bools!
                        ctx.wants_bool = false;
                    }
                    if bytes[rhs_cmp].is_ascii_digit() {
                        ctx.wants_int = true;
                    } else if tail.starts_with("Some(")
                        || tail.starts_with("Ok(")
                        || tail.starts_with("Err(")
                        || (tail.starts_with("None")
                            && !tail.as_bytes().get(4).copied().is_some_and(is_ident_byte))
                    {
                        ctx.wants_option_or_result = true;
                    } else if bytes[rhs_cmp].is_ascii_uppercase() {
                        // `expr == EnumName::Variant` -> expected type head is `EnumName`.
                        let mut re = rhs_cmp;
                        while re < bytes.len() && is_ident_byte(bytes[re]) {
                            re += 1;
                        }
                        let mut after_re = re;
                        while after_re < bytes.len() && bytes[after_re].is_ascii_whitespace() {
                            after_re += 1;
                        }
                        if after_re + 1 < bytes.len()
                            && bytes[after_re] == b':'
                            && bytes[after_re + 1] == b':'
                        {
                            let ty_name = strip_raw_ident(&src[rhs_cmp..re]);
                            if !ty_name.is_empty() && ctx.expected_ty_head.is_none() {
                                ctx.expected_ty_head = Some(ty_name.to_owned());
                            }
                        }
                    }
                }
            } else if bytes[pe..].starts_with(b"as")
                && bytes.get(pe + 2).is_some_and(u8::is_ascii_whitespace)
            {
                let mut at = pe + 2;
                skip_ws_and_comments_bounded(bytes, &mut at, true, 32);
                let mut ae = at;
                while ae < bytes.len() && is_ident_byte(bytes[ae]) {
                    ae += 1;
                }
                let cast_ty = &src[at..ae];
                if is_integer_ty_head(cast_ty) || matches!(cast_ty, "f32" | "f64") {
                    ctx.wants_int = true;
                    ctx.is_value_expr = true;
                }
            }
        }
        if ctx.followed_by_dot_or_try {
            ctx.is_value_expr = true;
            ctx.is_stmt_expr = false;
            // `if foo.strip_prefix(...).is_some()` — outer `if` wants bool, not `strip_prefix`!
            ctx.wants_bool = false;
        }

        // Extract expected binding/field name (`let haystack_builder = args.|()`, `Config { column: low.| }`,
        // `let this_value = &params.|;`, `attrs: &[syn::|]`, `if let Some(x) = expr.|`).
        if before_unary > 0 {
            let pb = bytes[before_unary - 1];
            let mut name_pos: Option<(usize, bool)> = None;
            if pb == b'='
                && !matches!(
                    bytes.get(before_unary.saturating_sub(2)),
                    Some(b'=' | b'!' | b'<' | b'>')
                )
            {
                let mut p = before_unary - 1;
                skip_ws_back(bytes, &mut p);
                let mut w_end = p;
                if skip_delim_back(bytes, &mut w_end, b'(', b')', 128) {
                    let w_start = walk_back_rust_ident(src, w_end);
                    match strip_raw_ident(&src[w_start..w_end]) {
                        "Some" => {
                            ctx.expected_ty_head = Some("Option".to_owned());
                            ctx.wants_option_or_result = true;
                            ctx.wants_bool = false;
                        }
                        "Ok" | "Err" => {
                            ctx.expected_ty_head = Some("Result".to_owned());
                            ctx.wants_option_or_result = true;
                            ctx.wants_bool = false;
                        }
                        _ => {}
                    }
                }
                let (mut scan, mut ang, mut par) = (p, 0i32, 0i32);
                let floor = scan.saturating_sub(128);
                while scan > floor {
                    match bytes[scan - 1] {
                        b'>' => ang += 1,
                        b'<' if ang > 0 => ang -= 1,
                        b')' => par += 1,
                        b'(' if par > 0 => par -= 1,
                        b';' | b'{' | b'}' if ang == 0 && par == 0 => break,
                        b':' if ang == 0
                            && par == 0
                            && bytes.get(scan.saturating_sub(2)) != Some(&b':')
                            && bytes.get(scan) != Some(&b':') =>
                        {
                            p = scan - 1;
                            skip_ws_back(bytes, &mut p);
                            break;
                        }
                        _ => {}
                    }
                    scan -= 1;
                }
                name_pos = Some((p, true));
            } else if pb == b':' && bytes.get(before_unary.saturating_sub(2)) != Some(&b':') {
                let mut p = before_unary - 1;
                skip_ws_back(bytes, &mut p);
                name_pos = Some((p, false));
            } else if pb == b'[' && ctx.is_strict_type_pos {
                let mut p = before_unary - 1;
                while p > 0
                    && (bytes[p - 1].is_ascii_whitespace()
                        || bytes[p - 1] == b'&'
                        || bytes[p - 1] == b'\'')
                {
                    p -= 1;
                }
                if p > 0 && bytes[p - 1] == b':' && bytes.get(p.saturating_sub(2)) != Some(&b':') {
                    p -= 1;
                    skip_ws_back(bytes, &mut p);
                    name_pos = Some((p, false));
                }
            }
            if let Some((id_end, is_assign)) = name_pos {
                let id_start = walk_back_rust_ident(src, id_end);
                let cand_name = strip_raw_ident(&src[id_start..id_end]);
                if !cand_name.is_empty() && cand_name != "_" {
                    ctx.expected_name = Some(cand_name.to_owned());
                    if is_assign {
                        let mut before_lhs = id_start;
                        skip_ws_back(bytes, &mut before_lhs);
                        if before_lhs == 0
                            || matches!(bytes[before_lhs - 1], b';' | b'{' | b'}' | b'>')
                        {
                            ctx.assign_lhs_local = Some(cand_name.to_owned());
                        }
                    }
                }
            }
        }

        // Extract expected return/binding/struct-field type (`let x: Ty = ...`, `fn -> Ty`,
        // `Foo { field: <cursor> }`, implicit fn tail return) OR enclosing call/method argument
        // position (`foo(a, <cursor>)`, `x.bar(<cursor>)`) for semantic completion ranking!
        let mut wrapper_ctor: Option<&'static str> = None;
        let mut passed_match_arm_rhs = false;
        let mut passed_block_expr = false;
        for &anc in &ancestors {
            let k = tree.nodes[anc as usize].kind;
            if k == SyntaxKind::BLOCK_EXPR {
                passed_block_expr = true;
            } else if k == SyntaxKind::MATCH_ARM {
                let after_arrow = tree.nodes[anc as usize].children.iter().any(|c| {
                    matches!(*c, crate::syntax_tree::Child::Tok(tid)
                        if tree.tokens[tid as usize].kind == SyntaxKind::FAT_ARROW
                            && byte_offset > tree.tokens[tid as usize].byte_end)
                });
                if after_arrow {
                    passed_match_arm_rhs = true;
                } else {
                    break;
                }
            } else if (k == SyntaxKind::MATCH_EXPR && !passed_match_arm_rhs)
                || (matches!(
                    k,
                    SyntaxKind::IF_EXPR | SyntaxKind::WHILE_EXPR | SyntaxKind::FOR_EXPR
                ) && !passed_block_expr)
            {
                break;
            }
            if k == SyntaxKind::RECORD_EXPR_FIELD {
                if find_node_tok_span(tree, anc, SyntaxKind::COLON)
                    .is_some_and(|(_, c)| prefix_start >= c)
                    && let Some(nr) = tree.find_child(anc, SyntaxKind::NAME_REF)
                    && let Some(ftid) = tree.first_ident_tok(nr)
                {
                    let fname = strip_raw_ident(tree.tok_text(src, ftid)).to_owned();
                    let flist = tree.nodes[anc as usize].parent;
                    let rec_expr = (flist != u32::MAX)
                        .then(|| tree.nodes[flist as usize].parent)
                        .filter(|&p| {
                            p != u32::MAX && tree.nodes[p as usize].kind == SyntaxKind::RECORD_EXPR
                        });
                    if let Some(re_nid) = rec_expr
                        && let Some(path_nid) = tree.find_child(re_nid, SyntaxKind::PATH)
                    {
                        let ptxt = tree.node_text(src, path_nid).trim();
                        let is_g = ptxt.starts_with("::");
                        let mut segs: Vec<String> = ptxt
                            .strip_prefix("::")
                            .unwrap_or(ptxt)
                            .split("::")
                            .map(|s| {
                                strip_raw_ident(s.split('<').next().unwrap_or(s).trim()).to_owned()
                            })
                            .filter(|s| !s.is_empty())
                            .collect();
                        if segs.len() == 1
                            && segs[0] == "Self"
                            && let Some(imp_self) = enclosing_impl_self_ty(tree, src, prefix_start)
                            && !imp_self.path.is_empty()
                        {
                            segs = imp_self.path;
                        }
                        if !segs.is_empty() && !fname.is_empty() {
                            ctx.enclosing_record_field = Some(EnclosingRecordFieldCtx {
                                struct_path_segs: segs,
                                is_global: is_g,
                                field_name: fname,
                                wrapper_ctor,
                            });
                        }
                    }
                }
                break;
            }
            if k == SyntaxKind::LET_STMT {
                if let Some(ty_node) = tree.child_nodes(anc).find(|&c| {
                    matches!(
                        tree.nodes[c as usize].kind,
                        SyntaxKind::PATH_TYPE
                            | SyntaxKind::REF_TYPE
                            | SyntaxKind::SLICE_TYPE
                            | SyntaxKind::TUPLE_TYPE
                            | SyntaxKind::ARRAY_TYPE
                            | SyntaxKind::PTR_TYPE
                            | SyntaxKind::IMPL_TRAIT_TYPE
                            | SyntaxKind::DYN_TRAIT_TYPE
                    )
                }) {
                    let ty_txt = tree.node_text(src, ty_node);
                    if let Some(te) = crate::sig::parse_type_expr(ty_txt) {
                        ctx.set_expected_ty(unwrap_wrapper_expected_ty(te, wrapper_ctor));
                    }
                }
                break;
            }
            if k == SyntaxKind::RETURN_EXPR {
                for &fn_anc in &ancestors {
                    if tree.nodes[fn_anc as usize].kind == SyntaxKind::FN {
                        if let Some(rt) = tree.find_child(fn_anc, SyntaxKind::RET_TYPE) {
                            let raw_rt = tree.node_text(src, rt).trim_start_matches("->").trim();
                            if let Some(te) = crate::sig::parse_type_expr(raw_rt) {
                                ctx.set_expected_ty(unwrap_wrapper_expected_ty(te, wrapper_ctor));
                            }
                        }
                        break;
                    }
                }
                break;
            }
            if k == SyntaxKind::ARG_LIST {
                let parent = tree.nodes[anc as usize].parent;
                if parent != u32::MAX {
                    let pk = tree.nodes[parent as usize].kind;
                    if matches!(pk, SyntaxKind::CALL_EXPR | SyntaxKind::METHOD_CALL_EXPR)
                        && let Some((lp, _)) = find_node_tok_span(tree, anc, SyntaxKind::L_PAREN)
                        && prefix_start > lp
                    {
                        let arg_idx = tree.nodes[anc as usize]
                            .children
                            .iter()
                            .filter(|c| {
                                matches!(**c, crate::syntax_tree::Child::Tok(tid)
                                    if tree.tokens[tid as usize].kind == SyntaxKind::COMMA
                                        && tree.tokens[tid as usize].byte_end <= prefix_start)
                            })
                            .count();
                        if pk == SyntaxKind::CALL_EXPR
                            && arg_idx == 0
                            && wrapper_ctor.is_none()
                            && let Some(callee_n) = tree.first_non_attr_child(parent)
                            && tree.nodes[callee_n as usize].kind == SyntaxKind::PATH_EXPR
                        {
                            let ct = tree.node_text(src, callee_n).trim();
                            let last = ct.rsplit("::").next().unwrap_or(ct).trim();
                            if matches!(last, "Some" | "Ok" | "Err") {
                                wrapper_ctor = Some(match last {
                                    "Some" => "Some",
                                    "Ok" => "Ok",
                                    _ => "Err",
                                });
                                continue;
                            }
                        }
                        ctx.enclosing_call_arg = Some(EnclosingCallArgCtx {
                            call_nid: Some(parent),
                            is_method_call: pk == SyntaxKind::METHOD_CALL_EXPR,
                            arg_idx,
                            open_paren_byte: lp,
                        });
                        break;
                    }
                }
            }
            if k == SyntaxKind::FN
                && !ctx.is_stmt_expr
                && !ctx.is_strict_type_pos
                && !ctx.followed_by_dot_or_try
                && !ctx.is_match_scrutinee
                && !ctx.wants_bool
                && !ctx.wants_iter
                && ctx.pattern_ctx == PatternCtx::None
                && !in_use
            {
                if let Some(rt) = tree.find_child(anc, SyntaxKind::RET_TYPE)
                    && let Some(body) = tree.find_child(anc, SyntaxKind::BLOCK_EXPR)
                    && let body_end = tree.nodes[body as usize].byte_end as usize
                    && body_end <= src.len()
                    && (byte_offset as usize) < body_end
                    && !src[(byte_offset as usize)..body_end].contains(';')
                {
                    let raw_rt = tree.node_text(src, rt).trim_start_matches("->").trim();
                    if let Some(te) = crate::sig::parse_type_expr(raw_rt) {
                        ctx.set_expected_ty(unwrap_wrapper_expected_ty(te, wrapper_ctor));
                    }
                }
                break;
            }
            if k == SyntaxKind::METHOD_CALL_EXPR {
                // If cursor is in the RECEIVER of `.bar()` (strictly before `.bar`'s method name),
                // do NOT inherit the outer `let x: Ty` / `fn -> Ty` / outer call arg type!
                if let Some(nr) = tree.find_child(anc, SyntaxKind::NAME_REF)
                    && prefix_start < tree.nodes[nr as usize].byte_start
                {
                    break;
                }
            }
            if k == SyntaxKind::FIELD_EXPR {
                // If cursor is in the BASE expression of `a.|.field`, do NOT inherit outer type!
                if let Some(nr) = tree.find_child(anc, SyntaxKind::NAME_REF)
                    && prefix_start < tree.nodes[nr as usize].byte_start
                {
                    break;
                }
            }
            if matches!(
                k,
                SyntaxKind::CLOSURE_EXPR
                    | SyntaxKind::BIN_EXPR
                    | SyntaxKind::INDEX_EXPR
                    | SyntaxKind::TUPLE_EXPR
                    | SyntaxKind::ARRAY_EXPR
                    | SyntaxKind::EXPR_STMT
            ) {
                break;
            }
        }
        // Fallback for `let` assignment without explicit `: Ty` when RHS is a plain local assignment.
        if ctx.expected_ty.is_none()
            && !in_use
            && let Some(ref lhs_local) = ctx.assign_lhs_local
            && let Some(te) = extract_local_declared_types_in_tree(tree, src, prefix_start)
                .get(lhs_local)
                .cloned()
        {
            ctx.set_expected_ty(te);
        }
        // Fallback for unclosed call parens (`foo(a, <cursor>` or `x.bar(<cursor>`) where the
        // error-recovering parser did not form a complete `ARG_LIST` node.
        if ctx.expected_ty.is_none()
            && ctx.enclosing_call_arg.is_none()
            && !in_use
            && let Some((lp, arg_idx)) =
                find_enclosing_unclosed_call_paren(src, prefix_start as usize)
        {
            let mut s = lp;
            skip_ws_back(bytes, &mut s);
            if skip_delim_back(bytes, &mut s, b'<', b'>', usize::MAX) {
                if s >= 2 && bytes[s - 1] == b':' && bytes[s - 2] == b':' {
                    s -= 2;
                }
                skip_ws_back(bytes, &mut s);
            }
            s = walk_back_rust_ident(src, s);
            skip_ws_back(bytes, &mut s);
            ctx.enclosing_call_arg = Some(EnclosingCallArgCtx {
                call_nid: None,
                is_method_call: s > 0 && bytes[s - 1] == b'.',
                arg_idx,
                open_paren_byte: lp as u32,
            });
        }
        // Extract LHS pattern words when cursor sits on the RHS of a `MATCH_ARM`
        // (`VARIANT_LIST => items::|`, `Content::UnitStruct(n) => serializer.|(n)`),
        // and enclosing `FN` name for short delegating methods (`fn cmp(...) { (*self as u16).| }`).
        for &anc in &ancestors {
            let k = tree.nodes[anc as usize].kind;
            if k == SyntaxKind::MATCH_ARM && ctx.match_arm_pat_words.is_empty() {
                let fat_arrow =
                    find_node_tok_span(tree, anc, SyntaxKind::FAT_ARROW).map(|(s, _)| s);
                if let Some(arrow_pos) = fat_arrow
                    && byte_offset > arrow_pos
                {
                    let arm_start = tree.nodes[anc as usize].byte_start as usize;
                    let arrow_u = (arrow_pos as usize).min(src.len());
                    if arm_start < arrow_u && arrow_u - arm_start <= 256 {
                        let pat_txt = &src[arm_start..arrow_u];
                        let pb = pat_txt.as_bytes();
                        let mut pi = 0usize;
                        while pi < pb.len() && ctx.match_arm_pat_words.len() < 8 {
                            if pb[pi].is_ascii_alphabetic() || pb[pi] == b'_' {
                                let ps = pi;
                                pi += 1;
                                while pi < pb.len() && is_ident_byte(pb[pi]) {
                                    pi += 1;
                                }
                                let word = strip_raw_ident(&pat_txt[ps..pi]);
                                split_ident_words(word, &mut ctx.match_arm_pat_words);
                                // Capture exact `::Variant` on LHS pattern (including 3-char `Ref`/`Mut`/`Str`).
                                if ctx.match_arm_exact_norm.is_none()
                                    && ps >= 2
                                    && pb[ps - 1] == b':'
                                    && pb[ps - 2] == b':'
                                    && word.len() >= 3
                                    && word.as_bytes()[0].is_ascii_uppercase()
                                    && pb.get(pi..pi + 2) != Some(b"::")
                                {
                                    let norm: String = word
                                        .bytes()
                                        .filter(|b| b.is_ascii_alphanumeric())
                                        .map(|b| b.to_ascii_lowercase() as char)
                                        .collect();
                                    if norm.len() >= 3 {
                                        ctx.match_arm_exact_norm = Some(norm);
                                    }
                                }
                            } else if pb[pi] == b'"' {
                                // Short string literal pattern (`"ident" => Self::|`,
                                // `"commandwitharguments" => ValueHint::|`).
                                pi += 1;
                                let ss = pi;
                                while pi < pb.len() && pb[pi] != b'"' {
                                    if pb[pi] == b'\\' && pi + 1 < pb.len() {
                                        pi += 2;
                                    } else {
                                        pi += 1;
                                    }
                                }
                                let lit = &pat_txt[ss..pi];
                                if lit.len() >= 3 && lit.len() <= 32 {
                                    split_ident_words(lit, &mut ctx.match_arm_pat_words);
                                    if ctx.match_arm_exact_norm.is_none()
                                        && lit.bytes().all(|b| {
                                            b.is_ascii_alphanumeric() || b == b'_' || b == b'-'
                                        })
                                    {
                                        let norm: String = lit
                                            .bytes()
                                            .filter(|b| b.is_ascii_alphanumeric())
                                            .map(|b| (b as char).to_ascii_lowercase())
                                            .collect();
                                        if norm.len() >= 3 {
                                            ctx.match_arm_exact_norm = Some(norm);
                                        }
                                    }
                                }
                                if pi < pb.len() {
                                    pi += 1;
                                }
                            } else {
                                pi += 1;
                            }
                        }
                    }
                } else if !is_dot
                    && !in_use
                    && ctx.prior_match_arm_variants.is_empty()
                    && fat_arrow.is_none_or(|a| byte_offset <= a)
                {
                    // Cursor sits in the PATTERN of a `MATCH_ARM` (strictly before `=>`):
                    // collect already-exhausted variants from STRICTLY PRECEDING unguarded
                    // sibling arms AND earlier OR-pattern branches (`A | B | Enum::|`) in the
                    // current arm strictly before the cursor (zero lookahead!).
                    let arm_start = tree.nodes[anc as usize].byte_start;
                    let list_nid = tree.nodes[anc as usize].parent;
                    if list_nid != u32::MAX
                        && tree.nodes[list_nid as usize].kind == SyntaxKind::MATCH_ARM_LIST
                    {
                        collect_prior_match_arm_variants(
                            tree,
                            src,
                            list_nid,
                            arm_start,
                            &mut ctx.prior_match_arm_variants,
                            &mut ctx.last_prior_match_arm_variant,
                        );
                    }
                    let arm_s = (arm_start as usize).min(src.len());
                    let cur_e = (prefix_start as usize).min(src.len());
                    if arm_s < cur_e && cur_e - arm_s <= 256 {
                        let pre_pat = &src[arm_s..cur_e];
                        if let Some(last_bar) = pre_pat.rfind('|') {
                            let before_bar = &pre_pat[..last_bar];
                            let mut same_arm_vars = Vec::new();
                            collect_top_level_pat_variants(
                                before_bar,
                                &mut same_arm_vars,
                                &mut ctx.last_prior_match_arm_variant,
                            );
                            for v in same_arm_vars {
                                split_ident_words(&v, &mut ctx.match_arm_pat_words);
                                if !ctx.prior_match_arm_variants.iter().any(|x| x == &v) {
                                    ctx.prior_match_arm_variants.push(v);
                                }
                            }
                        }
                    }
                }
            } else if k == SyntaxKind::LET_STMT
                && ctx.let_binding_name.is_none()
                && ctx.expected_name.is_none()
            {
                if find_node_tok_span(tree, anc, SyntaxKind::EQ)
                    .is_some_and(|(_, eq_end)| prefix_start >= eq_end)
                    && let Some(pat_nid) = tree.find_child(anc, SyntaxKind::IDENT_PAT)
                    && let Some(nn) = tree.find_child(pat_nid, SyntaxKind::NAME)
                    && let Some(tid) = tree.first_ident_tok(nn)
                {
                    let bn = strip_raw_ident(tree.tok_text(src, tid));
                    if bn.len() >= 3 && bn != "_" {
                        ctx.let_binding_name = Some(bn.to_owned());
                    }
                }
            } else if k == SyntaxKind::FN && ctx.enclosing_fn_name.is_none() {
                if let Some(nn) = tree.find_child(anc, SyntaxKind::NAME)
                    && let Some(tid) = tree.first_ident_tok(nn)
                {
                    let fns = tree.nodes[anc as usize].byte_start as usize;
                    let fne = tree.nodes[anc as usize].byte_end as usize;
                    // Only capture enclosing fn name on short delegating fns (<= 400 bytes)
                    // or when already in RET_TYPE (handled above).
                    if fne.saturating_sub(fns) <= 400 {
                        ctx.enclosing_fn_name =
                            Some(strip_raw_ident(tree.tok_text(src, tid)).to_owned());
                    }
                }
                break;
            }
        }
    }

    ctx
}

pub(super) fn find_matching_delim_fwd(
    bytes: &[u8],
    open_pos: usize,
    open_ch: u8,
    close_ch: u8,
    max_scan: usize,
) -> Option<usize> {
    crate::text_scan::find_matching_delim_byte(
        bytes, open_pos, open_ch, close_ch, false, true, max_scan,
    )
}

pub(super) fn find_expr_chain_start(src: &str, prefix_start: usize, is_dot: bool) -> usize {
    let bytes = src.as_bytes();
    let mut i = src.floor_char_boundary(prefix_start.min(bytes.len()));
    let floor = src.floor_char_boundary(i.saturating_sub(256));
    let mut paren = 0i32;
    let mut brack = 0i32;
    let mut angle = 0i32;
    while i > floor {
        let b = bytes[i - 1];
        if b == b')' {
            paren += 1;
            i -= 1;
        } else if b == b'(' {
            if paren == 0 {
                break;
            }
            paren -= 1;
            i -= 1;
        } else if b == b']' {
            brack += 1;
            i -= 1;
        } else if b == b'[' {
            if brack == 0 {
                break;
            }
            brack -= 1;
            i -= 1;
        } else if b == b'>'
            && !(i >= 2 && bytes[i - 2] == b'-')
            && !(i >= 2 && bytes[i - 2] == b'=')
        {
            angle += 1;
            i -= 1;
        } else if b == b'<' && angle > 0 {
            angle -= 1;
            i -= 1;
        } else if paren > 0
            || brack > 0
            || angle > 0
            || is_ident_byte(b)
            || b == b':'
            || b == b'?'
            || (is_dot && b == b'.')
            || b == b'#'
        {
            i -= 1;
        } else if b == b'"' && is_dot {
            // Walk back over string literal receiver `"foo".|`.
            i -= 1;
            while i > floor {
                i -= 1;
                if bytes[i] == b'"' && (i == 0 || bytes[i - 1] != b'\\') {
                    break;
                }
            }
        } else if b.is_ascii_whitespace() {
            // Keep walking across whitespace only if immediately preceded by `.` or `::`.
            let mut p = i - 1;
            while p > floor && bytes[p - 1].is_ascii_whitespace() {
                p -= 1;
            }
            if p > floor
                && ((is_dot && bytes[p - 1] == b'.')
                    || (p >= 2 && bytes[p - 1] == b':' && bytes[p - 2] == b':'))
            {
                i = p;
            } else {
                break;
            }
        } else {
            break;
        }
    }
    src.floor_char_boundary(i.min(bytes.len()))
}

#[inline]
pub(super) fn extract_type_head_from_text(ty: &str) -> &str {
    let mut s = ty.trim();
    loop {
        if let Some(rest) = s.strip_prefix('&') {
            s = rest.trim_start();
            if s.starts_with('\'') {
                s = s
                    .trim_start_matches(|c: char| {
                        c == '\'' || c.is_ascii_alphanumeric() || c == '_'
                    })
                    .trim_start();
            }
            if let Some(r) = s.strip_prefix("mut")
                && r.starts_with(char::is_whitespace)
            {
                s = r.trim_start();
            }
            continue;
        }
        break;
    }
    let before_gen = s.split('<').next().unwrap_or(s).trim();
    let head = before_gen.rsplit("::").next().unwrap_or(before_gen).trim();
    strip_raw_ident(head)
}

/// Extract up to 8 meaningful snake/camel words from identifier tokens inside `(...)` call args.
pub(super) fn extract_call_arg_words(src: &str, open_paren: usize) -> Vec<String> {
    let bytes = src.as_bytes();
    let Some(close) = find_matching_delim_fwd(bytes, open_paren, b'(', b')', 256) else {
        return Vec::new();
    };
    let inner = &src[open_paren + 1..close];
    let ib = inner.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < ib.len() && out.len() < 8 {
        if let Some(next) = crate::text_scan::skip_rust_comment_or_string_no_char(ib, i) {
            i = next;
            continue;
        }
        if ib[i].is_ascii_alphabetic() || ib[i] == b'_' {
            let s = i;
            i += 1;
            while i < ib.len() && is_ident_byte(ib[i]) {
                i += 1;
            }
            split_ident_words(&inner[s..i], &mut out);
        } else {
            i += 1;
        }
    }
    out.truncate(8);
    out
}

/// Extract trait bounds on a generic type parameter `param_name` (e.g. `St` in `impl<St: Stream>`
/// or `where C: Decoder`) from enclosing `FN`/`IMPL`/`TRAIT`/`STRUCT`/`ENUM` nodes in `tree`.
pub(super) fn collect_generic_param_trait_bounds(
    tree: &crate::syntax_tree::SyntaxTree,
    src: &str,
    byte_offset: u32,
    param_name: &str,
) -> Vec<(Vec<String>, bool)> {
    use rsym_parser::SyntaxKind;

    let Some(tok_id) = tree.find_token_at(byte_offset).or_else(|| {
        byte_offset
            .checked_sub(1)
            .and_then(|o| tree.find_token_at(o))
    }) else {
        return Vec::new();
    };
    let mut out: Vec<(Vec<String>, bool)> = Vec::new();
    let push_bound_text = |out: &mut Vec<(Vec<String>, bool)>, raw: &str| {
        for part in raw.split('+') {
            let mut s = part.trim();
            if s.is_empty() || s.starts_with('\'') || s.starts_with('?') {
                continue;
            }
            if let Some(after_for) = s.strip_prefix("for<")
                && let Some(gt) = after_for.find('>')
            {
                s = after_for[gt + 1..].trim();
            }
            let is_glob = s.starts_with("::");
            let trimmed = s.strip_prefix("::").unwrap_or(s).trim();
            let no_gen = trimmed.split('<').next().unwrap_or(trimmed).trim();
            let segs: Vec<String> = no_gen
                .split("::")
                .map(|seg| strip_raw_ident(seg.trim()).to_owned())
                .filter(|seg| !seg.is_empty())
                .collect();
            if !segs.is_empty() && !out.iter().any(|(e, g)| e == &segs && *g == is_glob) {
                out.push((segs, is_glob));
            }
        }
    };

    for anc in tree.ancestors(tree.tokens[tok_id as usize].parent) {
        let k = tree.nodes[anc as usize].kind;
        if !matches!(
            k,
            SyntaxKind::FN
                | SyntaxKind::IMPL
                | SyntaxKind::TRAIT
                | SyntaxKind::STRUCT
                | SyntaxKind::ENUM
                | SyntaxKind::UNION
                | SyntaxKind::TYPE_ALIAS
        ) {
            continue;
        }
        if let Some(gpl) = tree.find_child(anc, SyntaxKind::GENERIC_PARAM_LIST) {
            for gp in tree.child_nodes(gpl) {
                if tree.nodes[gp as usize].kind == SyntaxKind::TYPE_PARAM
                    && let Some(nn) = tree.find_child(gp, SyntaxKind::NAME)
                    && let Some(tid) = tree.first_ident_tok(nn)
                    && strip_raw_ident(tree.tok_text(src, tid)) == param_name
                    && let Some(tbl) = tree.find_child(gp, SyntaxKind::TYPE_BOUND_LIST)
                {
                    push_bound_text(&mut out, tree.node_text(src, tbl));
                }
            }
        }
        if let Some(wc) = tree.find_child(anc, SyntaxKind::WHERE_CLAUSE) {
            for pred in tree.child_nodes(wc) {
                if tree.nodes[pred as usize].kind == SyntaxKind::WHERE_PRED {
                    let txt = tree.node_text(src, pred);
                    if let Some((lhs, rhs)) = txt.split_once(':')
                        && strip_raw_ident(lhs.trim()) == param_name
                    {
                        push_bound_text(&mut out, rhs);
                    }
                }
            }
        }
        // Lexical fallback when masked `A:: >` right before `where A: Trait` breaks AST `WHERE_CLAUSE`.
        if out.is_empty() {
            let ns = tree.nodes[anc as usize].byte_start as usize;
            let ne = (tree.nodes[anc as usize].byte_end as usize).min(src.len());
            if ns < ne {
                let header_end = src.floor_char_boundary(ne.min(ns + 1024));
                let header = &src[ns..header_end];
                let head_end = header.find('{').unwrap_or(header.len());
                let hdr = &header[..head_end];
                if let Some(wpos) = hdr.find("where") {
                    let after_w = &hdr[wpos + 5..];
                    for pred in split_top_level_commas(after_w) {
                        if let Some((lhs, rhs)) = pred.split_once(':')
                            && strip_raw_ident(lhs.trim()) == param_name
                        {
                            push_bound_text(&mut out, rhs);
                        }
                    }
                }
            }
        }
    }
    out
}

/// Extract function-local `use` bindings (`use std::cmp::Ordering;`, `use foo::{self, Bar as Baz};`)
/// visible in enclosing blocks/functions at `byte_offset` in `tree` (zero disk I/O).
pub(super) fn collect_local_use_bindings_in_tree(
    tree: &crate::syntax_tree::SyntaxTree,
    src: &str,
    byte_offset: u32,
) -> Vec<(String, Vec<String>, bool)> {
    use rsym_parser::SyntaxKind;

    let Some(tok_id) = tree.find_token_at(byte_offset).or_else(|| {
        byte_offset
            .checked_sub(1)
            .and_then(|o| tree.find_token_at(o))
    }) else {
        return Vec::new();
    };
    let mut out: Vec<(String, Vec<String>, bool)> = Vec::new();
    for anc in tree.ancestors(tree.tokens[tok_id as usize].parent) {
        let k = tree.nodes[anc as usize].kind;
        if !matches!(k, SyntaxKind::BLOCK_EXPR | SyntaxKind::STMT_LIST) {
            continue;
        }
        for ch in tree.child_nodes(anc) {
            let ck = tree.nodes[ch as usize].kind;
            if ck == SyntaxKind::USE {
                let raw = tree.node_text(src, ch);
                parse_local_use_stmt_text(raw, &mut out);
            } else if ck == SyntaxKind::STMT_LIST {
                for sch in tree.child_nodes(ch) {
                    if tree.nodes[sch as usize].kind == SyntaxKind::USE {
                        parse_local_use_stmt_text(tree.node_text(src, sch), &mut out);
                    }
                }
            }
        }
    }
    out
}

pub(super) fn parse_local_use_stmt_text(raw: &str, out: &mut Vec<(String, Vec<String>, bool)>) {
    let Some(idx) = raw.find("use") else {
        return;
    };
    let rest = raw[idx + 3..].trim().trim_end_matches(';').trim();
    if rest.is_empty() {
        return;
    }
    let is_global = rest.starts_with("::");
    let body = rest.strip_prefix("::").unwrap_or(rest).trim();
    let mut prefix: Vec<String> = Vec::new();
    expand_local_use_tree(body, is_global, &mut prefix, out);
}

pub(super) fn expand_local_use_tree(
    tree: &str,
    is_global: bool,
    prefix: &mut Vec<String>,
    out: &mut Vec<(String, Vec<String>, bool)>,
) {
    let t = tree.trim();
    if t.is_empty() || t == "*" {
        return;
    }
    if let Some(lb) = t.find('{')
        && let Some(rb) = t.rfind('}')
        && rb > lb
    {
        let head = t[..lb].trim().trim_end_matches("::").trim();
        let saved = prefix.len();
        if !head.is_empty() {
            for seg in head.split("::") {
                let s = strip_raw_ident(seg.trim());
                if !s.is_empty() {
                    prefix.push(s.to_owned());
                }
            }
        }
        for item in split_top_level_commas(&t[lb + 1..rb]) {
            expand_local_use_tree(item, is_global, prefix, out);
        }
        prefix.truncate(saved);
        return;
    }
    let (path_part, alias_opt) = if let Some((l, r)) = t.rsplit_once(" as ") {
        (l.trim(), Some(strip_raw_ident(r.trim())))
    } else {
        (t, None)
    };
    let saved = prefix.len();
    for seg in path_part.split("::") {
        let s = strip_raw_ident(seg.trim());
        if !s.is_empty() && s != "self" {
            prefix.push(s.to_owned());
        }
    }
    if !prefix.is_empty() {
        let bind_name = alias_opt
            .filter(|a| !a.is_empty() && *a != "_")
            .map(str::to_owned)
            .or_else(|| prefix.last().cloned());
        if let Some(bn) = bind_name {
            out.push((bn, prefix.clone(), is_global));
        }
    }
    prefix.truncate(saved);
}

pub(super) fn extract_restricted_pub_use_names(
    src: &str,
    allow_pub_super: bool,
) -> FxHashSet<String> {
    let mut out = FxHashSet::default();
    let bytes = src.as_bytes();
    let mut i = 0usize;
    let n = bytes.len();
    while i + 10 < n {
        // Skip line and block comments and string literals.
        if let Some(next) = crate::text_scan::skip_rust_comment_or_string_no_char(bytes, i) {
            i = next;
            continue;
        }
        let is_crate = bytes[i..].starts_with(b"pub(crate)");
        let is_super = allow_pub_super && bytes[i..].starts_with(b"pub(super)");
        if (is_crate || is_super) && (i == 0 || !is_ident_byte(bytes[i - 1])) {
            let mut j = i + 10;
            while j < n && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if bytes[j..].starts_with(b"use")
                && j + 3 < n
                && (bytes[j + 3].is_ascii_whitespace() || bytes[j + 3] == b':')
            {
                let mut end = j + 3;
                while end < n && bytes[end] != b';' {
                    end += 1;
                }
                let mut parsed = Vec::new();
                parse_local_use_stmt_text(&src[j..end.min(n)], &mut parsed);
                for (name, _, _) in parsed {
                    out.insert(name);
                }
                i = (end + 1).min(n);
                continue;
            }
        }
        i += 1;
    }
    out
}

/// Classify the first argument inside `(...)` at `open_paren` in O(1) bounded scan.
pub(super) fn classify_first_call_arg(src: &str, open_paren: usize) -> FirstArgKind {
    let bytes = src.as_bytes();
    if bytes.get(open_paren) != Some(&b'(') {
        return FirstArgKind::None;
    }
    let mut i = open_paren + 1;
    skip_ws_and_comments_bounded(bytes, &mut i, true, 64);
    if i >= bytes.len() || bytes[i] == b')' {
        return FirstArgKind::None;
    }
    if bytes[i] == b'|'
        || (bytes[i..].starts_with(b"move")
            && bytes
                .get(i + 4)
                .is_some_and(|b| b.is_ascii_whitespace() || *b == b'|')
            && {
                let mut j = i + 4;
                skip_ws_and_comments_bounded(bytes, &mut j, true, 32);
                bytes.get(j) == Some(&b'|')
            })
    {
        return FirstArgKind::Closure;
    }
    let b = bytes[i];
    let lim = (i + 96).min(bytes.len());
    if bytes[i..].starts_with(b"async")
        && bytes
            .get(i + 5)
            .is_some_and(|b| b.is_ascii_whitespace() || *b == b'{')
    {
        return FirstArgKind::AsyncBlock;
    }
    // Check for function-path callback argument (`Option::transpose`, `Result::ok`, `str::trim`):
    // a `::`-qualified path ending in a lowercase identifier without `(` or `{`.
    if b.is_ascii_alphabetic() || b == b'_' || (b == b':' && bytes.get(i + 1) == Some(&b':')) {
        let mut p = i;
        let mut saw_colons = false;
        let mut last_seg_start = i;
        while p < lim {
            let c = bytes[p];
            if is_ident_byte(c) {
                p += 1;
            } else if c == b':' && p + 1 < lim && bytes[p + 1] == b':' {
                saw_colons = true;
                p += 2;
                last_seg_start = p;
            } else {
                break;
            }
        }
        let mut after_p = p;
        skip_ws_and_comments_bounded(bytes, &mut after_p, false, 16);
        let at_arg_end = after_p < bytes.len() && matches!(bytes[after_p], b')' | b',');
        if saw_colons
            && at_arg_end
            && last_seg_start < p
            && bytes[last_seg_start].is_ascii_lowercase()
        {
            return FirstArgKind::FnPath;
        }
    }
    // Check top-level range `..` within the first argument.
    let mut k = i;
    let mut depth = 0i32;
    while k < lim {
        match bytes[k] {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => {
                if depth == 0 {
                    break;
                }
                depth -= 1;
            }
            b',' if depth == 0 => break,
            b'.' if depth == 0 && bytes.get(k + 1) == Some(&b'.') => return FirstArgKind::Range,
            _ => {}
        }
        k += 1;
    }
    if b == b'"'
        || (b == b'r'
            && (bytes.get(i + 1) == Some(&b'"')
                || (bytes.get(i + 1) == Some(&b'#') && bytes[i + 1..lim].contains(&b'"'))))
    {
        return FirstArgKind::StringLit;
    }
    if b == b'\'' {
        // Char literal `'x'` or `'\n'` (not lifetime).
        if bytes.get(i + 1) == Some(&b'\\') || bytes.get(i + 2) == Some(&b'\'') {
            return FirstArgKind::CharLit;
        }
    }
    if b.is_ascii_digit() {
        return FirstArgKind::IntLit;
    }
    if (bytes[i..].starts_with(b"true") && !bytes.get(i + 4).copied().is_some_and(is_ident_byte))
        || (bytes[i..].starts_with(b"false")
            && !bytes.get(i + 5).copied().is_some_and(is_ident_byte))
    {
        return FirstArgKind::BoolLit;
    }
    if b == b'&' {
        let mut j = i + 1;
        skip_ws_and_comments_bounded(bytes, &mut j, false, 16);
        if bytes.get(j..j + 3) == Some(b"mut")
            && !bytes.get(j + 3).copied().is_some_and(is_ident_byte)
        {
            return FirstArgKind::RefMut;
        }
        return FirstArgKind::Ref;
    }
    FirstArgKind::OtherExpr
}

/// Unwrap outer `Option<T>` / `Result<T, E>` when cursor sits inside `Some(<cursor>)`,
/// `Ok(<cursor>)`, or `Err(<cursor>)`.
fn unwrap_wrapper_expected_ty(
    mut outer: crate::sig::TypeExpr,
    wrapper: Option<&'static str>,
) -> crate::sig::TypeExpr {
    match (wrapper, outer.head_name()) {
        (Some("Some"), Some("Option")) | (Some("Ok"), Some("Result")) => {
            if !outer.args.is_empty() {
                outer.args.swap_remove(0)
            } else {
                outer
            }
        }
        (Some("Err"), Some("Result")) => {
            if outer.args.len() >= 2 {
                outer.args.swap_remove(1)
            } else {
                outer
            }
        }
        _ => outer,
    }
}

/// Collect `::Variant` names already matched in strictly preceding unguarded sibling `MATCH_ARM`s
/// of `list_nid` (100% left/above cursor, zero lookahead!).
fn collect_prior_match_arm_variants(
    tree: &crate::syntax_tree::SyntaxTree,
    src: &str,
    list_nid: u32,
    cur_arm_start: u32,
    out: &mut Vec<String>,
    last_variant: &mut Option<String>,
) {
    use rsym_parser::SyntaxKind;
    let mut arms_seen = 0usize;
    for ch in tree.child_nodes(list_nid) {
        if arms_seen >= 64 {
            break;
        }
        let n = &tree.nodes[ch as usize];
        if n.kind != SyntaxKind::MATCH_ARM {
            continue;
        }
        if n.byte_start >= cur_arm_start {
            break;
        }
        arms_seen += 1;
        // Skip arms with an `if` guard — guarded arms do not exhaust the variant!
        if tree.find_child(ch, SyntaxKind::MATCH_GUARD).is_some() {
            continue;
        }
        let Some((arrow_pos, _)) = find_node_tok_span(tree, ch, SyntaxKind::FAT_ARROW) else {
            continue;
        };
        let s = (n.byte_start as usize).min(src.len());
        let e = (arrow_pos as usize).min(src.len());
        if s >= e || e - s > 256 {
            continue;
        }
        collect_top_level_pat_variants(&src[s..e], out, last_variant);
    }
}

/// Extract top-level `::Variant` names from a match-arm pattern slice (depth 0 outside `()/{}/[]`).
fn collect_top_level_pat_variants(
    pat: &str,
    out: &mut Vec<String>,
    last_variant: &mut Option<String>,
) {
    let pb = pat.as_bytes();
    let mut i = 0usize;
    let mut depth = 0i32;
    while i + 2 < pb.len() {
        match pb[i] {
            b'(' | b'{' | b'[' => {
                depth += 1;
                i += 1;
            }
            b')' | b'}' | b']' => {
                depth = (depth - 1).max(0);
                i += 1;
            }
            b':' if depth == 0 && pb[i + 1] == b':' => {
                let mut p = i + 2;
                while p < pb.len() && pb[p].is_ascii_whitespace() {
                    p += 1;
                }
                let id_s = p;
                while p < pb.len() && is_ident_byte(pb[p]) {
                    p += 1;
                }
                let mut after_id = p;
                while after_id < pb.len() && pb[after_id].is_ascii_whitespace() {
                    after_id += 1;
                }
                let followed_by_colons =
                    after_id + 1 < pb.len() && pb[after_id] == b':' && pb[after_id + 1] == b':';
                if p > id_s && !followed_by_colons {
                    let v = strip_raw_ident(&pat[id_s..p]);
                    if !v.is_empty() {
                        *last_variant = Some(v.to_owned());
                        if !out.iter().any(|x| x == v) {
                            out.push(v.to_owned());
                        }
                    }
                }
                i = p;
            }
            _ => i += 1,
        }
    }
}

/// Extract the self `TypeExpr` of the innermost `impl` block enclosing `offset`.
pub(super) fn enclosing_impl_self_ty(
    tree: &crate::syntax_tree::SyntaxTree,
    src: &str,
    offset: u32,
) -> Option<crate::sig::TypeExpr> {
    let mut best_impl: Option<u32> = None;
    for (nid, node) in tree.nodes.iter().enumerate() {
        if node.kind == rsym_parser::SyntaxKind::IMPL
            && node.byte_start != u32::MAX
            && node.byte_start <= offset
            && offset <= node.byte_end
            && best_impl.is_none_or(|b| node.byte_start >= tree.nodes[b as usize].byte_start)
        {
            best_impl = Some(nid as u32);
        }
    }
    let impl_txt = tree.node_text(src, best_impl?);
    let hdr = impl_txt.split_once('{').map_or(impl_txt, |(h, _)| h);
    crate::sig::parse_full_impl(hdr).self_ty
}

/// Fast zero-I/O extraction of derive macro names from outer `#[derive(...)]` attributes
/// immediately preceding a struct/enum definition (e.g. `#[derive(Parser, Debug)]`).
pub(super) fn extract_derive_names_from_window(before: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = before;
    while let Some(pos) = rest.find("derive(") {
        let after = &rest[pos + 7..];
        let Some(end) = after.find(')') else {
            break;
        };
        for item in after[..end].split(',') {
            let name = strip_raw_ident(item.trim().rsplit("::").next().unwrap_or(""));
            if !name.is_empty() && !out.iter().any(|x| x == name) {
                out.push(name.to_owned());
            }
        }
        rest = &after[end + 1..];
    }
    out
}

/// Strip leading `&`, lifetimes (`'a`, `'_`, `'static`), and `mut ` from a raw Rust type snippet
/// (e.g. `&'a mut TcpStream` -> `TcpStream`, `&'static str` -> `str`).
pub(super) fn strip_type_ref_and_lifetimes(mut ty: &str) -> &str {
    loop {
        ty = ty.trim();
        if let Some(rest) = ty.strip_prefix('&') {
            ty = rest.trim_start();
            if ty.starts_with('\'') {
                let end = ty[1..]
                    .find(|c: char| !c.is_alphanumeric() && c != '_')
                    .map(|i| i + 1)
                    .unwrap_or(ty.len());
                ty = ty[end..].trim_start();
            }
            if let Some(mrest) = ty.strip_prefix("mut")
                && mrest
                    .as_bytes()
                    .first()
                    .is_some_and(u8::is_ascii_whitespace)
            {
                ty = mrest.trim_start();
            }
            continue;
        }
        if let Some(rest) = ty.strip_prefix("*const")
            && rest.as_bytes().first().is_some_and(u8::is_ascii_whitespace)
        {
            ty = rest.trim_start();
            continue;
        }
        if let Some(rest) = ty.strip_prefix("*mut")
            && rest.as_bytes().first().is_some_and(u8::is_ascii_whitespace)
        {
            ty = rest.trim_start();
            continue;
        }
        break;
    }
    ty
}

/// Parse a raw Rust type snippet into `(outer_path, inner_smart_ptr_deref_paths)` (up to 2 hops
/// through transparent wrappers `Arc<T>`, `Box<T>`, `Pin<T>`, `Rc<T>`, `ManuallyDrop<T>`,
/// `NonNull<T>`, `MutexGuard<T>`, `RwLockReadGuard<T>`, `RwLockWriteGuard<T>`).
pub(super) fn extract_type_and_deref_paths(ty_raw: &str) -> Vec<(Vec<String>, bool)> {
    let mut out: Vec<(Vec<String>, bool)> = Vec::new();
    let mut cur = strip_type_ref_and_lifetimes(ty_raw);
    for _ in 0..3 {
        cur = strip_type_ref_and_lifetimes(cur);
        if cur.is_empty() {
            break;
        }
        let is_g = cur.starts_with("::");
        let body = cur.strip_prefix("::").unwrap_or(cur);
        let (path_part, gen_rest) = match body.find('<') {
            Some(lt) => (&body[..lt], Some(&body[lt + 1..])),
            None => (body, None),
        };
        let segs: Vec<String> = path_part
            .split("::")
            .map(|s| strip_raw_ident(s.trim()).to_owned())
            .filter(|s| !s.is_empty() && s.bytes().all(is_ident_byte))
            .collect();
        if segs.is_empty() {
            break;
        }
        let last = segs.last().map(String::as_str).unwrap_or("");
        let is_smart_ptr = crate::std_tables::is_transparent_smart_ptr(last, false);
        out.push((segs, is_g));
        if !is_smart_ptr {
            break;
        }
        let Some(gr) = gen_rest else {
            break;
        };
        let Some(gt) = gr.rfind('>') else {
            break;
        };
        let inner_args = split_top_level_commas(&gr[..gt]);
        let Some(first_ty) = inner_args.iter().find(|a| {
            let t = a.trim();
            !t.is_empty() && !t.starts_with('\'')
        }) else {
            break;
        };
        cur = first_ty.trim();
    }
    out
}

/// Check if a blanket impl signature (`impl<T> Trait for T`, `impl<T: ?Sized> Trait for T`) is
/// unconstrained so it applies to any resolved receiver when `Trait` is explicitly in scope.
pub(super) fn is_unconstrained_blanket_impl_sig(sig: &str) -> bool {
    if sig.contains("where") {
        return false;
    }
    let fimpl = crate::sig::parse_full_impl(sig);
    if fimpl.trait_ty.is_none() || fimpl.generics.type_params.len() != 1 {
        return false;
    }
    let tp = &fimpl.generics.type_params[0];
    if !tp
        .bounds
        .iter()
        .all(|b| matches!(b.head_name(), Some("?Sized" | "Sized")))
    {
        return false;
    }
    let Some(ref sty) = fimpl.self_ty else {
        return false;
    };
    sty.path.len() == 1 && sty.path[0] == tp.name && sty.args.is_empty()
}

/// Check whether an item signature declares generic parameters (`struct Foo<T>`, `type Foo<T> = ...`).
pub(super) fn sig_has_generics(sig: &str) -> bool {
    let head = sig
        .split(['(', '{', '=', ';'])
        .next()
        .unwrap_or(sig)
        .split(" where ")
        .next()
        .unwrap_or(sig);
    if let Some(lt) = head.find('<')
        && let Some(gt) = head[lt + 1..].find('>')
    {
        !head[lt + 1..lt + 1 + gt].trim().is_empty()
    } else {
        false
    }
}

/// Classification of the active positional slot inside a generic argument list `<...>`.
pub(super) enum GenericArgSlot {
    TypeOnly,
    AssocTypeOnly(Vec<String>),
    TypeOrAssocType(Vec<String>),
    ConstOnly,
    LifetimeOnly(Vec<String>),
}

/// Parse `<'a, 'b, const N: usize, T, U = u8>` into `(num_lifetimes, Vec<(is_const, has_default)>)`.
pub(super) fn parse_generic_params_from_header(hdr: &str) -> (usize, Vec<(bool, bool)>) {
    let head = hdr
        .split(['(', '{', ';'])
        .next()
        .unwrap_or(hdr)
        .split(" where ")
        .next()
        .unwrap_or(hdr);
    let Some(lt) = head.find('<') else {
        return (0, Vec::new());
    };
    let bytes = head.as_bytes();
    let mut depth = 0i32;
    let mut gt = None;
    for (i, &b) in bytes.iter().enumerate().skip(lt) {
        match b {
            b'<' => depth += 1,
            b'>' => {
                depth -= 1;
                if depth == 0 {
                    gt = Some(i);
                    break;
                }
            }
            _ => {}
        }
    }
    let Some(close) = gt else {
        return (0, Vec::new());
    };
    let inner = &head[lt + 1..close];
    let mut n_lt = 0usize;
    let mut non_lt = Vec::new();
    for part in split_top_level_commas(inner) {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        if p.starts_with('\'') {
            n_lt += 1;
        } else {
            let is_const = p.starts_with("const ") || p.starts_with("const\t");
            let has_default = p.contains('=');
            non_lt.push((is_const, has_default));
        }
    }
    (n_lt, non_lt)
}

/// Parse function parameter types and return type from a signature string (`fn f(x: i32, f: fn(u64) -> u64) -> R`).
pub(super) fn parse_fn_sig_params_and_ret(sig: &str) -> (Vec<String>, Option<String>) {
    let Some(lp) = sig.find('(') else {
        return (Vec::new(), None);
    };
    let bytes = sig.as_bytes();
    let mut depth = 0i32;
    let mut rp = None;
    for (i, &b) in bytes.iter().enumerate().skip(lp) {
        match b {
            b'(' => depth += 1,
            b')' => {
                depth -= 1;
                if depth == 0 {
                    rp = Some(i);
                    break;
                }
            }
            _ => {}
        }
    }
    let Some(close) = rp else {
        return (Vec::new(), None);
    };
    let params_str = &sig[lp + 1..close];
    let mut param_tys = Vec::new();
    for p in split_top_level_commas(params_str) {
        let p = p.trim();
        if p.is_empty() {
            continue;
        }
        if let Some((_, ty)) = p.split_once(':') {
            param_tys.push(ty.trim().to_owned());
        } else {
            param_tys.push(p.to_owned());
        }
    }
    let after = sig[close + 1..].trim();
    let ret = after.strip_prefix("->").map(|r| {
        r.split('{')
            .next()
            .unwrap_or(r)
            .split(" where ")
            .next()
            .unwrap_or(r)
            .trim()
            .trim_end_matches(';')
            .trim()
            .to_owned()
    });
    (param_tys, ret)
}

/// Qualify unqualified identifiers in a rendered type string (e.g. `Foo<Foo<i32>>`) with `mod_prefix`
/// (`a::`) when those identifiers are defined inside `mod_gid` rather than current scope.
pub(super) fn qualify_type_str_for_mod(
    ty: &str,
    mod_prefix: &str,
    mod_names: &FxHashSet<String>,
) -> String {
    if mod_prefix.is_empty() || mod_names.is_empty() {
        return ty.to_owned();
    }
    let mut out = String::with_capacity(ty.len() + 16);
    let bytes = ty.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if is_ident_byte(bytes[i]) && !bytes[i].is_ascii_digit() {
            let start = i;
            while i < bytes.len() && is_ident_byte(bytes[i]) {
                i += 1;
            }
            let ident = &ty[start..i];
            let preceded_by_colons =
                start >= 2 && bytes[start - 1] == b':' && bytes[start - 2] == b':';
            if !preceded_by_colons && mod_names.contains(ident) {
                out.push_str(mod_prefix);
            }
            out.push_str(ident);
        } else {
            let ch = ty[i..].chars().next().unwrap_or(' ');
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

/// True iff a `Type::prefix` completion at `byte_offset` sits in a syntactic type position
/// (after `:`, `->`, `type ... =`, `as`, `impl`, `where`, or inside `<...>`) rather than a value
/// expression position (`let src = Point::|`), where Rust rejects associated types (`E0599`)!
pub(super) fn is_type_position_for_path_completion(
    src: &str,
    byte_offset: u32,
    prefix_len: usize,
) -> bool {
    let bytes = src.as_bytes();
    let end = (byte_offset as usize)
        .saturating_sub(prefix_len)
        .min(bytes.len());
    // Walk back across `::`, path segments, and balanced `<...>`.
    let mut i = end;
    skip_path_with_generics_back(bytes, &mut i);
    skip_ws_back(bytes, &mut i);
    if i == 0 {
        return false;
    }
    // Check single/double-char punctuation preceding the path.
    let prev = bytes[i - 1];
    if prev == b'>' && i >= 2 && bytes[i - 2] == b'-' {
        return true; // `-> Point::Output`
    }
    if prev == b':' && !(i >= 2 && bytes[i - 2] == b':') {
        // Distinguish type annotation `let x: Point::` / `fn f(x: Point::)` from struct literal
        // field value `S { field: Point:: }`! If the enclosing unmatched delimiter is `{` of a
        // struct literal expression, wait: inside `S { field: Point:: }`, `:` starts a value expr!
        // Only treat `:` as type position when NOT inside a struct literal `{ ... }` or when
        // preceded by `let` / `const` / `static` / `fn` params / `struct` field decl.
        let mut scan = i - 1;
        skip_ws_back(bytes, &mut scan);
        let (mut curly, mut paren) = (0i32, 0i32);
        let floor = scan.saturating_sub(512);
        let mut j = scan;
        while j > floor {
            j -= 1;
            match bytes[j] {
                b'}' => curly += 1,
                b'{' if curly == 0 && paren == 0 => {
                    let mut p = j;
                    skip_ws_back(bytes, &mut p);
                    while p > 0 && (is_ident_byte(bytes[p - 1]) || bytes[p - 1] == b':') {
                        p -= 1;
                    }
                    skip_ws_back(bytes, &mut p);
                    let we = p;
                    p = walk_back_rust_ident(src, we);
                    return matches!(&src[p..we], "struct" | "enum" | "union");
                }
                b'{' => curly -= 1,
                b')' => paren += 1,
                b'(' if paren == 0 && curly == 0 => return true,
                b'(' => paren -= 1,
                b';' if curly == 0 && paren == 0 => return true,
                _ => {}
            }
        }
        return true;
    }
    if matches!(prev, b'<' | b'&') {
        return true;
    }
    if prev == b',' {
        let (mut ang, mut par, mut brk, mut cur) = (0i32, 0i32, 0i32, 0i32);
        let floor = i.saturating_sub(256);
        let mut j = i - 1;
        while j > floor {
            j -= 1;
            match bytes[j] {
                b'>' if j > 0 && bytes[j - 1] == b'-' => j -= 1,
                b'>' => ang += 1,
                b'<' if ang == 0 && par == 0 && brk == 0 && cur == 0 => {
                    let mut p = j;
                    skip_ws_back(bytes, &mut p);
                    if p > 0 && (is_ident_byte(bytes[p - 1]) || bytes[p - 1] == b':') {
                        return true;
                    }
                    break;
                }
                b'<' => ang -= 1,
                b')' => par += 1,
                b'(' if par == 0 && cur == 0 && brk == 0 => break,
                b'(' => par -= 1,
                b']' => brk += 1,
                b'[' if brk == 0 && par == 0 && cur == 0 => break,
                b'[' => brk -= 1,
                b'}' => cur += 1,
                b'{' if cur == 0 && par == 0 && brk == 0 => break,
                b'{' => cur -= 1,
                b';' if cur == 0 && par == 0 && brk == 0 && ang == 0 => break,
                _ => {}
            }
        }
    }
    // Check preceding keyword (`as`, `impl`, `where`, `dyn`, `mut`) or lifetime (`&'a Self::|`).
    let we = i;
    let mut ws = i;
    while ws > 0 && is_ident_byte(bytes[ws - 1]) {
        ws -= 1;
    }
    let word = &src[ws..we];
    if matches!(word, "as" | "impl" | "where" | "dyn" | "mut") {
        return true;
    }
    if ws > 0 && bytes[ws - 1] == b'\'' {
        let mut p = ws - 1;
        while p > 0 && bytes[p - 1].is_ascii_whitespace() {
            p -= 1;
        }
        if p > 0 && bytes[p - 1] == b'&' {
            return true; // `&'a Self::|`
        }
    }
    if prev == b'=' {
        // `type Foo = Point::Output;` -> true; `let x = Point::ORIGIN;` -> false!
        let mut j = i - 1;
        let floor = src.floor_char_boundary(j.saturating_sub(256));
        while j > floor && !matches!(bytes[j - 1], b';' | b'{' | b'}' | b'\n') {
            j -= 1;
        }
        let j_aligned = src.floor_char_boundary(j);
        let stmt = src[j_aligned..i].trim_start();
        if stmt.starts_with("type ")
            || stmt.starts_with("pub type ")
            || stmt.starts_with("pub(") && stmt.contains(" type ")
        {
            return true;
        }
    }
    false
}

/// Bounded backward scan (<= 512 bytes) to locate an enclosing unmatched `(` of a function/method
/// call and count top-level `,` separators before `cursor_byte`.
fn find_enclosing_unclosed_call_paren(src: &str, cursor_byte: usize) -> Option<(usize, usize)> {
    let bytes = src.as_bytes();
    let mut i = cursor_byte.min(bytes.len());
    let floor = i.saturating_sub(512);
    let mut paren = 0i32;
    let mut brace = 0i32;
    let mut brack = 0i32;
    let mut angle = 0i32;
    let mut commas = 0usize;
    while i > floor {
        i -= 1;
        match bytes[i] {
            b')' => paren += 1,
            b'(' => {
                if paren == 0 && brace == 0 && brack == 0 {
                    // Reject control-flow / fn headers (`if (`, `fn foo(`, `for (`).
                    let mut p = i;
                    while p > 0 && bytes[p - 1].is_ascii_whitespace() {
                        p -= 1;
                    }
                    if p == 0 || (!is_ident_byte(bytes[p - 1]) && bytes[p - 1] != b'>') {
                        return None;
                    }
                    let id_end = p;
                    let mut id_start = p;
                    while id_start > 0 && is_ident_byte(bytes[id_start - 1]) {
                        id_start -= 1;
                    }
                    let word = &src[id_start..id_end];
                    if matches!(word, "if" | "while" | "match" | "for" | "fn" | "return") {
                        return None;
                    }
                    return Some((i, commas));
                }
                paren -= 1;
            }
            b'}' => brace += 1,
            b'{' => {
                if brace == 0 {
                    return None;
                }
                brace -= 1;
            }
            b']' => brack += 1,
            b'[' => {
                if brack == 0 {
                    return None;
                }
                brack -= 1;
            }
            b'>' if paren == 0 && brace == 0 && brack == 0 => {
                // Only treat `>` as closing generic args (e.g. `Foo::<A, B>`), NEVER `->`, `>=`,
                // `>>`, or spaced binary comparison `a > b` (which would swallow earlier commas!).
                let prev = i.checked_sub(1).and_then(|p| bytes.get(p).copied());
                let next = bytes.get(i + 1).copied();
                if !matches!(
                    prev,
                    Some(b'-' | b'=' | b'>' | b' ' | b'\t' | b'\r' | b'\n')
                ) && next != Some(b'=')
                {
                    angle += 1;
                }
            }
            b'<' if paren == 0 && brace == 0 && brack == 0 && angle > 0 => angle -= 1,
            b',' if paren == 0 && brace == 0 && brack == 0 && angle == 0 => commas += 1,
            b';' if paren == 0 && brace == 0 && brack == 0 => return None,
            _ => {}
        }
    }
    None
}

/// Extract explicitly annotated local variable / parameter types (`param: Ty`, `let x: Ty = ...`)
/// visible in the enclosing function strictly before `prefix_start` (zero Tier 2 / zero I/O).
pub(super) fn extract_local_declared_types_in_tree(
    tree: &crate::syntax_tree::SyntaxTree,
    src: &str,
    prefix_start: u32,
) -> FxHashMap<String, crate::sig::TypeExpr> {
    use rsym_parser::SyntaxKind;
    let mut out: FxHashMap<String, crate::sig::TypeExpr> = FxHashMap::default();
    let mut fn_nid: Option<u32> = None;
    for (nid, node) in tree.nodes.iter().enumerate() {
        if node.kind == SyntaxKind::FN
            && node.byte_start != u32::MAX
            && node.byte_start <= prefix_start
            && prefix_start <= node.byte_end
            && fn_nid.is_none_or(|best| node.byte_start >= tree.nodes[best as usize].byte_start)
        {
            fn_nid = Some(nid as u32);
        }
    }
    let Some(fn_nid) = fn_nid else {
        return out;
    };
    let fn_start = tree.nodes[fn_nid as usize].byte_start;
    let fn_end = tree.nodes[fn_nid as usize].byte_end;

    // 1. Function parameters (`name: Ty`).
    if let Some(pl) = tree.find_child(fn_nid, SyntaxKind::PARAM_LIST) {
        for p in tree.child_nodes(pl) {
            if tree.nodes[p as usize].kind == SyntaxKind::PARAM {
                let ptxt = tree.node_text(src, p);
                if let Some((lhs, rhs)) = ptxt.split_once(':') {
                    let pname = strip_raw_ident(
                        lhs.trim()
                            .trim_start_matches("mut ")
                            .trim_start_matches("ref ")
                            .trim(),
                    );
                    if !pname.is_empty()
                        && pname != "_"
                        && let Some(te) = crate::sig::parse_type_expr(rhs.trim())
                    {
                        out.insert(pname.to_owned(), te);
                    }
                }
            }
        }
    }

    // 2. Preceding `let` statements inside the enclosing fn (`let x: Ty = ...;` or simple
    //    literal/struct-literal/constructor initializers).
    for (nid, node) in tree.nodes.iter().enumerate() {
        if node.kind != SyntaxKind::LET_STMT
            || node.byte_start < fn_start
            || node.byte_end > fn_end
            || node.byte_end > prefix_start
        {
            continue;
        }
        let ltxt = tree.node_text(src, nid as u32).trim();
        let Some(rest) = ltxt.strip_prefix("let") else {
            continue;
        };
        let rest = rest.trim_start();
        let Some((lhs, rhs_after_eq)) = rest.split_once('=') else {
            continue;
        };
        let (pat_part, ty_part) = match lhs.split_once(':') {
            Some((p, t)) => (p.trim(), Some(t.trim())),
            None => (lhs.trim(), None),
        };
        let vname = strip_raw_ident(
            pat_part
                .trim_start_matches("mut ")
                .trim_start_matches("ref ")
                .trim(),
        );
        if vname.is_empty()
            || vname == "_"
            || !vname
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_')
        {
            continue;
        }
        if let Some(ty_s) = ty_part
            && let Some(te) = crate::sig::parse_type_expr(ty_s)
            && te.head_name() != Some("_")
        {
            out.insert(vname.to_owned(), te);
            continue;
        }
        let init = rhs_after_eq.trim().trim_end_matches(';').trim();
        if init.starts_with('"') || init.starts_with("r\"") || init.starts_with("r#\"") {
            let mut s = crate::sig::TypeExpr::simple("str");
            s.is_ref = true;
            out.insert(vname.to_owned(), s);
        } else if init == "true" || init == "false" {
            out.insert(vname.to_owned(), crate::sig::TypeExpr::simple("bool"));
        } else if let Some((head, _)) = init
            .split_once("::new(")
            .or_else(|| init.split_once("::from("))
            && let Some(te) = crate::sig::parse_type_expr(head.trim())
        {
            out.insert(vname.to_owned(), te);
        }
    }
    out
}

impl NavEngine {
    /// Zero-Tier-2 O(1) resolution of the expected field `TypeExpr` inside a struct/variant
    /// record literal (`Config { invalid_input: s.| }`, `Node { kind: SyntaxKind::| }`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn resolve_record_field_expected_type(
        &self,
        crate_id: u16,
        from_mod: u32,
        inline_path: &[String],
        enclosing_item: Option<u32>,
        rec_field: &EnclosingRecordFieldCtx,
        overlay: Option<&DirtyOverlay>,
    ) -> Option<crate::sig::TypeExpr> {
        let segs: Vec<&str> = rec_field
            .struct_path_segs
            .iter()
            .map(String::as_str)
            .collect();
        let resolved = self.resolver.resolve_path_with_overlay(
            crate_id,
            from_mod,
            inline_path,
            enclosing_item,
            &segs,
            rec_field.is_global,
            0,
            overlay,
        );
        for gid in resolved {
            let ugid = self
                .resolver
                .unwrap_type_alias_with_overlay(gid, 0, overlay);
            for child in
                self.resolver
                    .find_direct_child_by_name(ugid, &rec_field.field_name, false, overlay)
            {
                if let Some(fi) = self.resolver.def_info(child, overlay)
                    && fi.kind == DefKind::Field
                {
                    let ty_str = fi
                        .signature
                        .split_once(':')
                        .map_or(fi.signature.as_str(), |(_, rhs)| rhs)
                        .trim();
                    if let Some(te) = crate::sig::parse_type_expr(ty_str) {
                        let unwrapped = unwrap_wrapper_expected_ty(te, rec_field.wrapper_ctor);
                        if unwrapped
                            .head_name()
                            .is_some_and(|h| !h.is_empty() && h != "_")
                        {
                            return Some(unwrapped);
                        }
                    }
                }
            }
        }
        None
    }

    /// Resolve the expected parameter `(TypeExpr, Option<param_name>)` at `call_arg.arg_idx`
    /// for an enclosing function or method call (`foo(a, <cursor>)`, `x.bar(<cursor>)`),
    /// performing basic generic receiver/turbofish substitution when available.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn resolve_call_arg_expected_type(
        &self,
        tree: &crate::syntax_tree::SyntaxTree,
        crate_id: u16,
        _file_id: u16,
        from_mod: u32,
        inline_path: &[String],
        enclosing_item: Option<u32>,
        src: &str,
        call_arg: &EnclosingCallArgCtx,
        overlay: Option<&DirtyOverlay>,
    ) -> Option<(crate::sig::TypeExpr, Option<String>)> {
        use rsym_parser::SyntaxKind;

        let arg_idx = call_arg.arg_idx;
        if call_arg.is_method_call {
            let (method_tok_start, method_name_str) = if let Some(cnid) = call_arg.call_nid
                && let Some(nr) = tree.find_child(cnid, SyntaxKind::NAME_REF)
                && let Some(mt) = tree.first_ident_tok(nr)
            {
                (
                    tree.tokens[mt as usize].byte_start,
                    strip_raw_ident(tree.tok_text(src, mt)),
                )
            } else {
                let bytes = src.as_bytes();
                let mut p = (call_arg.open_paren_byte as usize).min(bytes.len());
                skip_ws_back(bytes, &mut p);
                if skip_delim_back(bytes, &mut p, b'<', b'>', usize::MAX) {
                    if p >= 2 && bytes[p - 1] == b':' && bytes[p - 2] == b':' {
                        p -= 2;
                    }
                    skip_ws_back(bytes, &mut p);
                }
                let end = p;
                p = walk_back_rust_ident(src, end);
                if p == end {
                    return None;
                }
                (p as u32, strip_raw_ident(&src[p..end]))
            };
            if method_name_str.is_empty() {
                return None;
            }
            // Fast path (zero Tier-2 inference, < 0.05 ms): if receiver before `.method(` is a
            // simple typed local/param (`h.put(<cursor>)`) or `self`, look up the inherent method
            // directly on the receiver ADT and substitute receiver generic args!
            if let Some(fast_res) = self.try_resolve_simple_method_call_arg_fast(
                tree,
                crate_id,
                from_mod,
                inline_path,
                enclosing_item,
                src,
                method_tok_start,
                method_name_str,
                arg_idx,
                overlay,
            ) {
                return Some(fast_res);
            }
            let (recv_ty, hit) = crate::tier2::analyze_fn_method_call_budgeted(
                tree,
                &self.resolver,
                overlay,
                crate::tier2::Tier2Scope {
                    crate_id,
                    from_mod,
                    inline_path,
                    enclosing_item,
                    src,
                },
                method_tok_start,
                method_name_str,
            )?;
            let info = self.resolver.def_info(hit.method_def, overlay)?;
            let fsig = crate::sig::parse_fn_sig(&info.signature);
            let (pname_raw, pty) = fsig.params.get(arg_idx)?;
            let mut subst = hit.subst.clone();
            if !subst.contains_key("Self") {
                subst.insert("Self".to_owned(), hit.receiver_step_ty.clone());
            }
            let self_sub = subst
                .get("Self")
                .cloned()
                .unwrap_or_else(|| recv_ty.clone());
            let subst_ty = pty.substitute_params(&subst).substitute_self(&self_sub);
            if subst_ty
                .head_name()
                .is_some_and(|h| !h.is_empty() && h != "_")
            {
                let pname = (!pname_raw.is_empty() && pname_raw != "_")
                    .then(|| strip_raw_ident(pname_raw).to_owned());
                return Some((subst_ty, pname));
            }
            return None;
        }

        // Regular `CALL_EXPR`: extract callee path text before `(`.
        let raw_callee = if let Some(cnid) = call_arg.call_nid
            && let Some(callee_n) = tree.first_non_attr_child(cnid)
            && tree.nodes[callee_n as usize].kind == SyntaxKind::PATH_EXPR
        {
            tree.node_text(src, callee_n).trim()
        } else {
            let lp = (call_arg.open_paren_byte as usize).min(src.len());
            let before = src[..lp].trim_end();
            let mut p = before.len();
            skip_path_with_generics_back(before.as_bytes(), &mut p);
            before[p..].trim()
        };
        if raw_callee.is_empty() {
            return None;
        }
        let is_global = raw_callee.starts_with("::");
        let parsed_callee = crate::sig::parse_type_expr(raw_callee)?;
        let segs: Vec<&str> = parsed_callee.path.iter().map(String::as_str).collect();
        if segs.is_empty() {
            return None;
        }

        // Fast path 1: nested local `fn` inside enclosing `FN`.
        if segs.len() == 1 && !is_global {
            let target_fn = strip_raw_ident(segs[0]);
            for (nid, node) in tree.nodes.iter().enumerate() {
                if node.kind == SyntaxKind::FN
                    && node.byte_start != u32::MAX
                    && node.byte_start < call_arg.open_paren_byte
                    && let Some(nn) = tree.find_child(nid as u32, SyntaxKind::NAME)
                    && let Some(tid) = tree.first_ident_tok(nn)
                    && strip_raw_ident(tree.tok_text(src, tid)) == target_fn
                {
                    let ftxt = tree.node_text(src, nid as u32);
                    let hdr = ftxt.split_once('{').map_or(ftxt, |(h, _)| h);
                    let fsig = crate::sig::parse_fn_sig(hdr);
                    if let Some((pname_raw, pty)) = fsig.params.get(arg_idx) {
                        let mut subst: FxHashMap<String, crate::sig::TypeExpr> =
                            FxHashMap::default();
                        for (tp, arg) in fsig
                            .generics
                            .type_params
                            .iter()
                            .zip(parsed_callee.args.iter())
                        {
                            subst.insert(tp.name.clone(), arg.clone());
                        }
                        let ty = pty.substitute_params(&subst);
                        if ty.head_name().is_some_and(|h| !h.is_empty() && h != "_") {
                            let pname = (!pname_raw.is_empty() && pname_raw != "_")
                                .then(|| strip_raw_ident(pname_raw).to_owned());
                            return Some((ty, pname));
                        }
                    }
                }
            }
        }

        // Fast path 2: resolve callee path (including associated fns `Type::func`) via Resolver.
        let resolved = self.resolver.resolve_path_with_overlay(
            crate_id,
            from_mod,
            inline_path,
            enclosing_item,
            &segs,
            is_global,
            0,
            overlay,
        );
        let self_ty_for_assoc: Option<crate::sig::TypeExpr> = if segs.len() >= 2 {
            let ty_segs = &segs[..segs.len() - 1];
            self.resolver
                .resolve_path_with_overlay(
                    crate_id,
                    from_mod,
                    inline_path,
                    enclosing_item,
                    ty_segs,
                    is_global,
                    0,
                    overlay,
                )
                .into_iter()
                .find_map(|td| {
                    let utd = self.resolver.unwrap_type_alias_with_overlay(td, 0, overlay);
                    let ti = self.resolver.def_info(utd, overlay)?;
                    matches!(ti.kind, DefKind::Struct | DefKind::Enum | DefKind::Union)
                        .then(|| crate::sig::TypeExpr::simple(&ti.name))
                })
        } else {
            None
        };

        for gid in resolved {
            let ugid = self
                .resolver
                .unwrap_type_alias_with_overlay(gid, 0, overlay);
            let Some(info) = self.resolver.def_info(ugid, overlay) else {
                continue;
            };
            match info.kind {
                DefKind::Fn => {
                    let fsig = crate::sig::parse_fn_sig(&info.signature);
                    let mut subst: FxHashMap<String, crate::sig::TypeExpr> = FxHashMap::default();
                    for (tp, arg) in fsig
                        .generics
                        .type_params
                        .iter()
                        .zip(parsed_callee.args.iter())
                    {
                        subst.insert(tp.name.clone(), arg.clone());
                    }
                    if let Some(ref st) = self_ty_for_assoc {
                        subst.insert("Self".to_owned(), st.clone());
                    }
                    let eff_idx = if info.has_self_param {
                        if arg_idx == 0 {
                            if let Some(st) = self_ty_for_assoc {
                                return Some((st, Some("self".to_owned())));
                            }
                            return None;
                        }
                        arg_idx - 1
                    } else {
                        arg_idx
                    };
                    if let Some((pname_raw, pty)) = fsig.params.get(eff_idx) {
                        let mut ty = pty.substitute_params(&subst);
                        if let Some(ref st) = self_ty_for_assoc {
                            ty = ty.substitute_self(st);
                        }
                        if ty.head_name().is_some_and(|h| !h.is_empty() && h != "_") {
                            let pname = (!pname_raw.is_empty() && pname_raw != "_")
                                .then(|| strip_raw_ident(pname_raw).to_owned());
                            return Some((ty, pname));
                        }
                    }
                }
                DefKind::Struct | DefKind::Variant => {
                    let (tparams, fields) =
                        crate::sig::parse_adt_generics_and_tuple_fields(&info.signature);
                    if let Some(fty) = fields.get(arg_idx) {
                        let mut subst: FxHashMap<String, crate::sig::TypeExpr> =
                            FxHashMap::default();
                        for (tp, arg) in tparams.type_params.iter().zip(parsed_callee.args.iter()) {
                            subst.insert(tp.name.clone(), arg.clone());
                        }
                        let ty = fty.substitute_params(&subst);
                        if ty.head_name().is_some_and(|h| !h.is_empty() && h != "_") {
                            return Some((ty, None));
                        }
                    }
                }
                _ => {}
            }
        }
        None
    }

    /// Zero-Tier-2 fast path for `var.method(<cursor>)` and `self.method(<cursor>)`: resolves the
    /// receiver's declared/impl type and inherent method signature with generic arg substitution.
    #[allow(clippy::too_many_arguments)]
    fn try_resolve_simple_method_call_arg_fast(
        &self,
        tree: &crate::syntax_tree::SyntaxTree,
        crate_id: u16,
        from_mod: u32,
        inline_path: &[String],
        enclosing_item: Option<u32>,
        src: &str,
        method_tok_start: u32,
        method_name: &str,
        arg_idx: usize,
        overlay: Option<&DirtyOverlay>,
    ) -> Option<(crate::sig::TypeExpr, Option<String>)> {
        let bytes = src.as_bytes();
        let mut p = (method_tok_start as usize).min(bytes.len());
        skip_ws_back(bytes, &mut p);
        if p == 0 || bytes[p - 1] != b'.' {
            return None;
        }
        p -= 1;
        skip_ws_back(bytes, &mut p);
        let id_end = p;
        p = walk_back_rust_ident(src, id_end);
        if p == id_end {
            return None;
        }
        let mut before_id = p;
        skip_ws_back(bytes, &mut before_id);
        if before_id > 0 && matches!(bytes[before_id - 1], b'.' | b':') {
            return None;
        }
        let recv_ident = strip_raw_ident(&src[p..id_end]);
        let recv_ty = if recv_ident == "self" {
            enclosing_impl_self_ty(tree, src, method_tok_start)?
        } else {
            let locals = extract_local_declared_types_in_tree(tree, src, method_tok_start);
            locals.get(recv_ident)?.clone()
        };
        let mut peeled = recv_ty.clone();
        peeled.is_ref = false;
        peeled.is_mut_ref = false;
        let head = peeled.head_name()?;
        if head.is_empty() || head == "_" {
            return None;
        }
        let resolved = self.resolver.resolve_type_expr_with_overlay(
            crate_id,
            from_mod,
            inline_path,
            enclosing_item,
            &peeled,
            0,
            overlay,
        );
        let adt_gid = resolved.into_iter().find_map(|d| {
            let u = self.resolver.unwrap_type_alias_with_overlay(d, 0, overlay);
            let info = self.resolver.def_info(u, overlay)?;
            matches!(info.kind, DefKind::Struct | DefKind::Enum | DefKind::Union).then_some(u)
        })?;
        let adt_info = self.resolver.def_info(adt_gid, overlay)?;
        let adt_head = strip_raw_ident(&adt_info.name);
        let try_impl = |impl_sig: &str, method_sig: &str| {
            let parsed_imp = crate::sig::parse_full_impl(impl_sig);
            let fsig = crate::sig::parse_fn_sig(method_sig);
            let (pname_raw, pty) = fsig.params.get(arg_idx)?;
            let mut subst: FxHashMap<String, crate::sig::TypeExpr> = FxHashMap::default();
            if let Some(ref imp_sty) = parsed_imp.self_ty {
                for (ip, ra) in imp_sty.args.iter().zip(peeled.args.iter()) {
                    if !ip.is_global && ip.path.len() == 1 {
                        subst.insert(ip.path[0].clone(), ra.clone());
                    }
                }
            }
            subst.insert("Self".to_owned(), peeled.clone());
            let subst_ty = pty.substitute_params(&subst).substitute_self(&peeled);
            if subst_ty
                .head_name()
                .is_some_and(|h| !h.is_empty() && h != "_")
            {
                let pname = (!pname_raw.is_empty() && pname_raw != "_")
                    .then(|| strip_raw_ident(pname_raw).to_owned());
                return Some((subst_ty, pname));
            }
            None
        };
        // 1. Check overlay inherent impls in `adt_gid.crate_id`.
        if let Some(ov) = overlay {
            for of in ov.all_files() {
                if of.crate_id != adt_gid.crate_id {
                    continue;
                }
                for imp in &of.impls {
                    if imp.trait_head.is_some() || strip_raw_ident(&imp.self_type_head) != adt_head
                    {
                        continue;
                    }
                    let Some(imp_def) = of.defs.get(imp.overlay_def_idx as usize) else {
                        continue;
                    };
                    for &cidx in &imp.children {
                        if let Some(cd) = of.defs.get(cidx as usize)
                            && cd.kind == DefKind::Fn
                            && cd.has_self_param
                            && strip_raw_ident(&cd.name) == method_name
                            && let Some(hit) = try_impl(&imp_def.signature, &cd.signature)
                        {
                            return Some(hit);
                        }
                    }
                }
            }
        }
        // 2. Check indexed shard inherent impls on `adt_head` in `adt_gid.crate_id`.
        let fp = rsym_store::hash64_str(adt_head);
        let impls = self.world.impls();
        let by_self = self.world.impls_by_self();
        let lo = by_self.partition_point(|&idx| impls[idx as usize].self_ty_fp < fp);
        let hi = by_self[lo..].partition_point(|&idx| impls[idx as usize].self_ty_fp == fp);
        for &imp_idx in &by_self[lo..lo + hi] {
            let rec = impls[imp_idx as usize];
            if rec.trait_key != 0 || rec.crate_idx() != adt_gid.crate_id {
                continue;
            }
            if !self.world.is_cfg_active(rec.crate_idx(), rec.cfg_id()) {
                continue;
            }
            let Some(sh) = self.cache.get_shard(rec.crate_idx()) else {
                continue;
            };
            let view = sh.view();
            let imp_ldef = rec.local_def_id();
            let Some(imp_rec) = view.defs().get(imp_ldef as usize) else {
                continue;
            };
            if overlay.is_some_and(|ov| ov.is_file_dirty(rec.crate_idx(), imp_rec.file_id)) {
                continue;
            }
            let (_, imp_sig) = view.def_sig(imp_rec);
            let imp_gid = crate::types::GlobalDefId {
                crate_id: rec.crate_idx(),
                local_def: imp_ldef,
            };
            for cgid in self
                .resolver
                .find_direct_child_by_name(imp_gid, method_name, true, overlay)
            {
                if let Some(cinfo) = self.resolver.def_info(cgid, overlay)
                    && cinfo.kind == DefKind::Fn
                    && cinfo.has_self_param
                    && let Some(hit) = try_impl(imp_sig, &cinfo.signature)
                {
                    return Some(hit);
                }
            }
        }
        None
    }
}
