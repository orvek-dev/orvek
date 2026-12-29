//! Ephemeral AST selection ranges (`textDocument/selectionRange`) and balanced delimiter
//! matching (`experimental/matchingBrace`).

use rsym_parser::{Edition, LexedStr, SyntaxKind};

use crate::syntax_tree::SyntaxTree;

/// Compute nested syntactic selection-range byte-span chains from innermost token/point outward
/// to the whole file for each requested `offset` (`textDocument/selectionRange`).
///
/// Supports word & comment-group selection in comments/strings, start-of-line indentation items,
/// comma/`+`-separated list item extension, lifetime token affinity, doc-comment attachment on
/// items, and inner AST unwrapping inside `macro! { ... }` token trees.
pub fn selection_ranges_in_source(src: &str, offsets: &[u32]) -> Vec<Vec<(u32, u32)>> {
    if offsets.is_empty() {
        return Vec::new();
    }
    let file_len = src.len() as u32;
    let mut results = Vec::with_capacity(offsets.len());
    let mut cached_trees: Vec<(u32, u32, SyntaxTree)> = Vec::new();
    let lexed = LexedStr::new(Edition::Edition2024, src);

    let push_span = |chain: &mut Vec<(u32, u32)>, span: (u32, u32)| {
        if span.1 <= span.0 {
            return;
        }
        if let Some(&last) = chain.last() {
            if last == span {
                return;
            }
            if span.0 > last.0 || span.1 < last.1 {
                return;
            }
        }
        chain.push(span);
    };

    for &off in offsets {
        let clamped = off.min(file_len);
        let tree_idx = if let Some(idx) = cached_trees
            .iter()
            .position(|(s, e, _)| clamped >= *s && clamped <= *e)
        {
            idx
        } else {
            let tree = SyntaxTree::build_for_offset(src, clamped);
            let mut cov = (clamped, clamped);
            if let Some(tid) = tree.find_token_at(clamped) {
                let ancs = tree.ancestors(tree.tokens[tid as usize].parent);
                if let Some(&outer) = ancs
                    .iter()
                    .rev()
                    .find(|&&a| tree.nodes[a as usize].kind != SyntaxKind::SOURCE_FILE)
                {
                    let nd = &tree.nodes[outer as usize];
                    if nd.byte_start != u32::MAX && nd.byte_end > nd.byte_start {
                        cov = (nd.byte_start, nd.byte_end);
                    }
                }
            }
            cached_trees.push((cov.0, cov.1, tree));
            cached_trees.len() - 1
        };
        let tree = &cached_trees[tree_idx].2;

        let mut chain: Vec<(u32, u32)> = Vec::new();
        chain.push((clamped, clamped));

        // 1. Check whether cursor sits inside a comment or whitespace trivia token via `LexedStr`.
        if let Some(lex_idx) = find_lex_token_at(&lexed, clamped) {
            let lkind = lexed.kind(lex_idx);
            let lr = lexed.text_range(lex_idx);
            let ls = lr.start as u32;
            let le = lr.end as u32;

            if matches!(
                lkind,
                SyntaxKind::COMMENT
                    | SyntaxKind::DOC_COMMENT
                    | SyntaxKind::OUTER_DOC_COMMENT
                    | SyntaxKind::INNER_DOC_COMMENT
            ) {
                let raw = lexed.text(lex_idx);
                let (cs, ce) = comment_content_bounds(raw, ls, le);
                if clamped >= cs
                    && clamped <= ce
                    && let Some(word_span) = find_word_span_in_slice(src, cs, ce, clamped)
                {
                    push_span(&mut chain, word_span);
                }
                push_span(&mut chain, (ls, le));
                // Group contiguous line comments of matching flavor (`//` / `///` / `//!`).
                if !raw.starts_with("/*")
                    && let Some(grp) = contiguous_line_comment_group(&lexed, lex_idx)
                {
                    push_span(&mut chain, grp);
                }
                // Continue outward through enclosing AST nodes covering this comment.
                append_enclosing_ast_nodes(src, tree, clamped, &mut chain, &push_span);
                if file_len > 0 {
                    push_span(&mut chain, (0, file_len));
                }
                results.push(chain);
                continue;
            }

            if lkind == SyntaxKind::WHITESPACE {
                // Start-of-line indentation before an item (`impl S {\n|    fn foo() {\n\n    }\n}`):
                // select the indented item including leading spaces + trailing newline!
                if (clamped == 0 || src.as_bytes()[(clamped - 1) as usize] == b'\n')
                    && let Some(first_non_ws) = next_non_horiz_ws_on_same_line(src, clamped)
                    && let Some(item_span) = outermost_node_starting_at(tree, first_non_ws)
                {
                    let mut end = item_span.1;
                    if src.as_bytes().get(end as usize) == Some(&b'\n') {
                        end += 1;
                    }
                    push_span(&mut chain, (clamped, end));
                    append_enclosing_ast_nodes(src, tree, first_non_ws, &mut chain, &push_span);
                    if file_len > 0 {
                        push_span(&mut chain, (0, file_len));
                    }
                    results.push(chain);
                    continue;
                }
                // If cursor sits right on the boundary of an adjacent identifier, lifetime, or
                // literal (e.g. `DeserializeOwned| +` or `T: |Copy` or `11, |22`), fall through
                // to Step 2 (`pick_best_selection_token`) rather than selecting `' '`!
                let is_word_like_tok = |k: SyntaxKind| {
                    crate::syntax_tree::is_ident_like(k)
                        || matches!(
                            k,
                            SyntaxKind::LIFETIME_IDENT
                                | SyntaxKind::INT_NUMBER
                                | SyntaxKind::FLOAT_NUMBER
                                | SyntaxKind::STRING
                                | SyntaxKind::BYTE_STRING
                                | SyntaxKind::C_STRING
                                | SyntaxKind::CHAR
                                | SyntaxKind::BYTE
                        )
                };
                let touches_word_left =
                    clamped == ls && lex_idx > 0 && is_word_like_tok(lexed.kind(lex_idx - 1));
                let touches_word_right = clamped == le
                    && lex_idx + 1 < lexed.len()
                    && is_word_like_tok(lexed.kind(lex_idx + 1));
                if !touches_word_left && !touches_word_right {
                    // Otherwise (e.g. whitespace inside `{\n    |\n}`): select the whitespace span first,
                    // then walk outward through enclosing AST nodes!
                    push_span(&mut chain, (ls, le));
                    append_enclosing_ast_nodes(src, tree, clamped, &mut chain, &push_span);
                    if file_len > 0 {
                        push_span(&mut chain, (0, file_len));
                    }
                    results.push(chain);
                    continue;
                }
            }
        }

        // 2. Non-trivia token: pick best token at boundary (prefer IDENT / LIFETIME_IDENT over punct!).
        if let Some(tid) = pick_best_selection_token(tree, clamped) {
            let tok = tree.tokens[tid as usize];
            let ancs = tree.ancestors(tok.parent);

            // Check if cursor is inside a `MACRO_CALL`'s `TOKEN_TREE`: parse inner tokens to
            // recover fine-grained Rust AST selection steps (e.g. `name` -> `name:usize` -> `(name:usize)` -> `fn ...`)!
            let outer_tt_in_macro = ancs.iter().copied().rev().find(|&a| {
                tree.nodes[a as usize].kind == SyntaxKind::TOKEN_TREE
                    && tree.nodes[a as usize].parent != u32::MAX
                    && tree.nodes[tree.nodes[a as usize].parent as usize].kind
                        == SyntaxKind::MACRO_CALL
            });
            if let Some(tt_nid) = outer_tt_in_macro {
                let tt_nd = &tree.nodes[tt_nid as usize];
                if tt_nd.byte_end > tt_nd.byte_start + 2
                    && clamped > tt_nd.byte_start
                    && clamped < tt_nd.byte_end
                {
                    let inner_base = tt_nd.byte_start + 1;
                    let inner_end = tt_nd.byte_end - 1;
                    if let Some(inner_src) = src.get(inner_base as usize..inner_end as usize) {
                        let inner_off = clamped - inner_base;
                        let inner_tree = SyntaxTree::build_for_offset(inner_src, inner_off);
                        if let Some(itid) = pick_best_selection_token(&inner_tree, inner_off) {
                            let itok = inner_tree.tokens[itid as usize];
                            if itok.byte_end > itok.byte_start {
                                push_span(
                                    &mut chain,
                                    (inner_base + itok.byte_start, inner_base + itok.byte_end),
                                );
                            }
                            for ianc in inner_tree.ancestors(itok.parent) {
                                let ind = &inner_tree.nodes[ianc as usize];
                                if ind.kind == SyntaxKind::SOURCE_FILE {
                                    continue;
                                }
                                if ind.byte_start != u32::MAX && ind.byte_end > ind.byte_start {
                                    push_span(
                                        &mut chain,
                                        (inner_base + ind.byte_start, inner_base + ind.byte_end),
                                    );
                                    if let Some(ext) =
                                        extend_list_item_span(inner_src, &inner_tree, ianc)
                                    {
                                        push_span(
                                            &mut chain,
                                            (inner_base + ext.0, inner_base + ext.1),
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
                // Then append outer `TOKEN_TREE`, `MACRO_CALL`, and enclosing outer ancestors.
                let mut reached_tt = false;
                for &anc in &ancs {
                    if anc == tt_nid {
                        reached_tt = true;
                    }
                    if !reached_tt {
                        continue;
                    }
                    let n = &tree.nodes[anc as usize];
                    if n.kind == SyntaxKind::SOURCE_FILE {
                        continue;
                    }
                    if n.byte_start != u32::MAX && n.byte_end > n.byte_start {
                        push_span(&mut chain, item_span_with_leading_doc(src, n));
                    }
                }
                if file_len > 0 {
                    push_span(&mut chain, (0, file_len));
                }
                results.push(chain);
                continue;
            }

            if tok.byte_end > tok.byte_start {
                // Inside a string literal:
                // - Multi-line strings select unquoted inner contents before the full literal.
                // - Single-line strings select an alphanumeric/`_` word at cursor (never wide box-drawing symbols).
                if matches!(
                    tok.kind,
                    SyntaxKind::STRING | SyntaxKind::BYTE_STRING | SyntaxKind::C_STRING
                ) && let Some(raw) = src.get(tok.byte_start as usize..tok.byte_end as usize)
                    && let Some((inner_s, inner_e)) =
                        string_literal_inner_span(raw, tok.byte_start, tok.byte_end)
                    && clamped >= inner_s
                    && clamped <= inner_e
                {
                    if raw.contains('\n') {
                        push_span(&mut chain, (inner_s, inner_e));
                    } else if let Some(word_span) =
                        find_word_span_in_slice(src, inner_s, inner_e, clamped)
                    {
                        push_span(&mut chain, word_span);
                    }
                }
                push_span(&mut chain, (tok.byte_start, tok.byte_end));
            }
            for &anc in &ancs {
                let n = &tree.nodes[anc as usize];
                if n.kind == SyntaxKind::SOURCE_FILE {
                    continue;
                }
                if n.byte_start != u32::MAX && n.byte_end > n.byte_start {
                    push_span(&mut chain, item_span_with_leading_doc(src, n));
                    if let Some(ext) = extend_list_item_span(src, tree, anc) {
                        push_span(&mut chain, ext);
                    }
                }
            }
        }
        if file_len > 0 {
            push_span(&mut chain, (0, file_len));
        }
        results.push(chain);
    }
    results
}

fn find_lex_token_at(lexed: &LexedStr<'_>, offset: u32) -> Option<usize> {
    let off = offset as usize;
    let mut lo = 0usize;
    let mut hi = lexed.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if lexed.text_range(mid).end <= off {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if lo < lexed.len() {
        let r = lexed.text_range(lo);
        if r.start <= off && off < r.end {
            // If sitting on the right boundary of a comment/ident (e.g. `foo|+`), check if left is a comment.
            if lo > 0 && r.start == off {
                let pk = lexed.kind(lo - 1);
                let lk = lexed.kind(lo);
                if matches!(
                    pk,
                    SyntaxKind::COMMENT
                        | SyntaxKind::DOC_COMMENT
                        | SyntaxKind::OUTER_DOC_COMMENT
                        | SyntaxKind::INNER_DOC_COMMENT
                ) && lk == SyntaxKind::WHITESPACE
                {
                    return Some(lo - 1);
                }
            }
            return Some(lo);
        }
    }
    if lo > 0 && lexed.text_range(lo - 1).end == off {
        return Some(lo - 1);
    }
    None
}

fn comment_content_bounds(raw: &str, ls: u32, le: u32) -> (u32, u32) {
    let prefix_len = if raw.starts_with("///")
        || raw.starts_with("//!")
        || raw.starts_with("/**")
        || raw.starts_with("/*!")
    {
        3u32
    } else if raw.starts_with("//") || raw.starts_with("/*") {
        2u32
    } else {
        0u32
    };
    let suffix_len = if raw.starts_with("/*") && raw.ends_with("*/") && raw.len() >= 4 {
        2u32
    } else {
        0u32
    };
    let cs = ls.saturating_add(prefix_len).min(le);
    let ce = le.saturating_sub(suffix_len).max(cs);
    (cs, ce)
}

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn find_word_span_in_slice(
    src: &str,
    bound_s: u32,
    bound_e: u32,
    offset: u32,
) -> Option<(u32, u32)> {
    let slice = src.get(bound_s as usize..bound_e as usize)?;
    let rel = (offset.clamp(bound_s, bound_e) - bound_s) as usize;
    let mut start = rel;
    let mut end = rel;

    // Determine whether cursor sits on or directly after a word character.
    let char_at = slice[rel..].chars().next();
    let char_before = slice[..rel].chars().next_back();
    if char_at.is_some_and(is_word_char) {
        for (idx, c) in slice[..rel].char_indices().rev() {
            if is_word_char(c) {
                start = idx;
            } else {
                break;
            }
        }
        for (idx, c) in slice[rel..].char_indices() {
            if is_word_char(c) {
                end = rel + idx + c.len_utf8();
            } else {
                break;
            }
        }
    } else if char_before.is_some_and(is_word_char) {
        for (idx, c) in slice[..rel].char_indices().rev() {
            if is_word_char(c) {
                start = idx;
            } else {
                break;
            }
        }
    } else {
        return None;
    }

    (end > start).then_some((bound_s + start as u32, bound_s + end as u32))
}

fn line_comment_flavor(txt: &str) -> Option<u8> {
    if txt.starts_with("/*") {
        return None;
    }
    if txt.starts_with("///") && !txt.starts_with("////") {
        Some(1)
    } else if txt.starts_with("//!") {
        Some(2)
    } else if txt.starts_with("//") {
        Some(0)
    } else {
        None
    }
}

fn contiguous_line_comment_group(lexed: &LexedStr<'_>, idx: usize) -> Option<(u32, u32)> {
    let flavor = line_comment_flavor(lexed.text(idx))?;
    let mut first = idx;
    let mut last = idx;

    // Scan backward across single-newline whitespace + same-flavor line comments.
    let mut cur = idx;
    while cur > 0 {
        let mut p = cur - 1;
        if lexed.kind(p) == SyntaxKind::WHITESPACE {
            if lexed.text(p).bytes().filter(|&b| b == b'\n').count() != 1 || p == 0 {
                break;
            }
            p -= 1;
        }
        if matches!(
            lexed.kind(p),
            SyntaxKind::COMMENT
                | SyntaxKind::DOC_COMMENT
                | SyntaxKind::OUTER_DOC_COMMENT
                | SyntaxKind::INNER_DOC_COMMENT
        ) && line_comment_flavor(lexed.text(p)) == Some(flavor)
        {
            first = p;
            cur = p;
        } else {
            break;
        }
    }

    // Scan forward across single-newline whitespace + same-flavor line comments.
    cur = idx;
    while cur + 1 < lexed.len() {
        let mut n = cur + 1;
        if lexed.kind(n) == SyntaxKind::WHITESPACE {
            if lexed.text(n).bytes().filter(|&b| b == b'\n').count() != 1 || n + 1 >= lexed.len() {
                break;
            }
            n += 1;
        }
        if matches!(
            lexed.kind(n),
            SyntaxKind::COMMENT
                | SyntaxKind::DOC_COMMENT
                | SyntaxKind::OUTER_DOC_COMMENT
                | SyntaxKind::INNER_DOC_COMMENT
        ) && line_comment_flavor(lexed.text(n)) == Some(flavor)
        {
            last = n;
            cur = n;
        } else {
            break;
        }
    }

    (last > first).then(|| {
        (
            lexed.text_range(first).start as u32,
            lexed.text_range(last).end as u32,
        )
    })
}

fn next_non_horiz_ws_on_same_line(src: &str, start: u32) -> Option<u32> {
    let bytes = src.as_bytes();
    let mut i = start as usize;
    let mut saw_ws = false;
    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t') {
        saw_ws = true;
        i += 1;
    }
    if saw_ws && i < bytes.len() && !matches!(bytes[i], b'\n' | b'\r') {
        Some(i as u32)
    } else {
        None
    }
}

fn outermost_node_starting_at(tree: &SyntaxTree, start: u32) -> Option<(u32, u32)> {
    let mut best: Option<(u32, u32)> = None;
    for nd in &tree.nodes {
        if nd.kind == SyntaxKind::SOURCE_FILE || nd.byte_start != start || nd.byte_end <= start {
            continue;
        }
        if best.is_none_or(|b| nd.byte_end > b.1) {
            best = Some((nd.byte_start, nd.byte_end));
        }
    }
    best
}

fn append_enclosing_ast_nodes(
    src: &str,
    tree: &SyntaxTree,
    offset: u32,
    chain: &mut Vec<(u32, u32)>,
    push_span: &impl Fn(&mut Vec<(u32, u32)>, (u32, u32)),
) {
    // Find the innermost non-SOURCE_FILE node strictly covering `offset`.
    let mut best_nid: Option<u32> = None;
    let mut best_len: u32 = u32::MAX;
    for (nid, nd) in tree.nodes.iter().enumerate() {
        if nd.kind == SyntaxKind::SOURCE_FILE
            || nd.byte_start == u32::MAX
            || nd.byte_end <= nd.byte_start
        {
            continue;
        }
        if nd.byte_start <= offset && offset <= nd.byte_end {
            let len = nd.byte_end - nd.byte_start;
            if len <= best_len {
                best_len = len;
                best_nid = Some(nid as u32);
            }
        }
    }
    if let Some(nid) = best_nid {
        for anc in tree.ancestors(nid) {
            let n = &tree.nodes[anc as usize];
            if n.kind == SyntaxKind::SOURCE_FILE {
                continue;
            }
            if n.byte_start != u32::MAX && n.byte_end > n.byte_start {
                push_span(chain, item_span_with_leading_doc(src, n));
                if let Some(ext) = extend_list_item_span(src, tree, anc) {
                    push_span(chain, ext);
                }
            }
        }
    }
}

fn pick_best_selection_token(tree: &SyntaxTree, offset: u32) -> Option<u32> {
    if tree.tokens.is_empty() {
        return None;
    }
    let idx = tree.tokens.partition_point(|t| t.byte_end <= offset);
    let score = |k: SyntaxKind| -> u8 {
        if crate::syntax_tree::is_ident_like(k) || k == SyntaxKind::LIFETIME_IDENT {
            3
        } else if matches!(
            k,
            SyntaxKind::INT_NUMBER
                | SyntaxKind::FLOAT_NUMBER
                | SyntaxKind::STRING
                | SyntaxKind::BYTE_STRING
                | SyntaxKind::C_STRING
                | SyntaxKind::CHAR
                | SyntaxKind::BYTE
        ) {
            2
        } else {
            1
        }
    };
    let right = tree
        .tokens
        .get(idx)
        .filter(|t| t.byte_start <= offset && offset < t.byte_end)
        .map(|t| (idx as u32, score(t.kind)));
    let left = if idx > 0 {
        let prev = tree.tokens[idx - 1];
        (prev.byte_end == offset).then_some(((idx - 1) as u32, score(prev.kind)))
    } else {
        None
    };
    match (left, right) {
        (Some((li, ls)), Some((ri, rs))) => Some(if ls > rs { li } else { ri }),
        (Some((li, _)), None) => Some(li),
        (None, Some((ri, _))) => Some(ri),
        (None, None) => None,
    }
}

/// Include contiguous outer `///` doc comments directly above an item declaration node
/// (matching rust-analyzer's AST where leading outer doc comments belong to the item).
fn item_span_with_leading_doc(src: &str, nd: &crate::syntax_tree::SyntaxNode) -> (u32, u32) {
    let mut start = nd.byte_start;
    let end = nd.byte_end;
    if !matches!(
        nd.kind,
        SyntaxKind::STRUCT
            | SyntaxKind::ENUM
            | SyntaxKind::UNION
            | SyntaxKind::FN
            | SyntaxKind::TRAIT
            | SyntaxKind::IMPL
            | SyntaxKind::TYPE_ALIAS
            | SyntaxKind::CONST
            | SyntaxKind::STATIC
            | SyntaxKind::MODULE
            | SyntaxKind::MACRO_RULES
            | SyntaxKind::MACRO_DEF
    ) {
        return (start, end);
    }
    // Walk backward line-by-line while the immediately preceding line is an outer `///` doc comment.
    let bytes = src.as_bytes();
    let mut line_start = start as usize;
    while line_start > 0 && bytes[line_start - 1] != b'\n' {
        if !matches!(bytes[line_start - 1], b' ' | b'\t') {
            return (start, end);
        }
        line_start -= 1;
    }
    let mut cur = line_start;
    while cur > 0 && bytes[cur - 1] == b'\n' {
        let prev_end = cur - 1;
        let mut prev_start = prev_end;
        while prev_start > 0 && bytes[prev_start - 1] != b'\n' {
            prev_start -= 1;
        }
        let line = &src[prev_start..prev_end];
        let trimmed = line.trim_start();
        if trimmed.starts_with("///") && !trimmed.starts_with("////") {
            let ws_len = line.len() - trimmed.len();
            start = (prev_start + ws_len) as u32;
            cur = prev_start;
        } else {
            break;
        }
    }
    (start, end)
}

/// If `node_id` is an element inside a `,`- or `+`-separated syntactic list, return the
/// extended span covering the item plus its adjacent delimiter + horizontal whitespace
/// (preferring a trailing delimiter; falling back to a leading delimiter for the final item).
fn extend_list_item_span(src: &str, tree: &SyntaxTree, node_id: u32) -> Option<(u32, u32)> {
    let nd = &tree.nodes[node_id as usize];
    let parent_id = nd.parent;
    if parent_id == u32::MAX {
        return None;
    }
    let pk = tree.nodes[parent_id as usize].kind;
    let sep_byte = match pk {
        SyntaxKind::PARAM_LIST
        | SyntaxKind::ARG_LIST
        | SyntaxKind::TUPLE_EXPR
        | SyntaxKind::TUPLE_TYPE
        | SyntaxKind::TUPLE_PAT
        | SyntaxKind::TUPLE_FIELD_LIST
        | SyntaxKind::RECORD_FIELD_LIST
        | SyntaxKind::RECORD_EXPR_FIELD_LIST
        | SyntaxKind::RECORD_PAT_FIELD_LIST
        | SyntaxKind::GENERIC_ARG_LIST
        | SyntaxKind::GENERIC_PARAM_LIST
        | SyntaxKind::ARRAY_EXPR
        | SyntaxKind::VARIANT_LIST
        | SyntaxKind::WHERE_CLAUSE
        | SyntaxKind::USE_TREE_LIST
        | SyntaxKind::SLICE_PAT => b',',
        SyntaxKind::TYPE_BOUND_LIST => b'+',
        _ => return None,
    };
    let parent_nd = &tree.nodes[parent_id as usize];
    let bytes = src.as_bytes();
    let s = nd.byte_start as usize;
    let e = nd.byte_end as usize;
    let pe = (parent_nd.byte_end as usize).min(bytes.len());
    let ps = parent_nd.byte_start as usize;

    // 1. Check trailing separator after `nd.byte_end` (skip horizontal spaces before separator).
    let mut after = e;
    while after < pe && matches!(bytes[after], b' ' | b'\t') {
        after += 1;
    }
    if after < pe && bytes[after] == sep_byte {
        let mut ext_end = after + 1;
        while ext_end < pe && matches!(bytes[ext_end], b' ' | b'\t') {
            ext_end += 1;
        }
        return Some((s as u32, ext_end as u32));
    }

    // 2. Otherwise check leading separator before `nd.byte_start` (for the final element).
    let mut before = s;
    while before > ps && matches!(bytes[before - 1], b' ' | b'\t') {
        before -= 1;
    }
    if before > ps && bytes[before - 1] == sep_byte {
        return Some(((before - 1) as u32, e as u32));
    }

    None
}

fn string_literal_inner_span(raw: &str, start: u32, end: u32) -> Option<(u32, u32)> {
    let bytes = raw.as_bytes();
    let open_q = bytes.iter().position(|&b| b == b'"')?;
    let close_q = bytes.iter().rposition(|&b| b == b'"')?;
    if close_q <= open_q + 1 {
        return None;
    }
    let is = start.saturating_add((open_q + 1) as u32);
    let ie = start.saturating_add(close_q as u32).min(end);
    (ie > is).then_some((is, ie))
}

/// Find the matching delimiter byte offset for each position (`{}`, `()`, `[]`, `<>`) in a single
/// ephemeral `LexedStr` pass, ignoring comments and string literals (`experimental/matchingBrace`).
pub fn matching_braces_in_source(src: &str, offsets: &[u32]) -> Vec<Option<u32>> {
    if src.is_empty() || offsets.is_empty() {
        return vec![None; offsets.len()];
    }
    let lexed = LexedStr::new(Edition::Edition2024, src);
    let mut pairs: Vec<(u32, u32)> = Vec::new();
    let mut curly: Vec<u32> = Vec::new();
    let mut paren: Vec<u32> = Vec::new();
    let mut brack: Vec<u32> = Vec::new();
    let mut angle: Vec<u32> = Vec::new();

    for i in 0..lexed.len() {
        let kind = lexed.kind(i);
        if kind == SyntaxKind::EOF {
            break;
        }
        let s = lexed.text_range(i).start as u32;
        match kind {
            SyntaxKind::L_CURLY => curly.push(s),
            SyntaxKind::R_CURLY => {
                if let Some(o) = curly.pop() {
                    pairs.push((o, s));
                }
            }
            SyntaxKind::L_PAREN => paren.push(s),
            SyntaxKind::R_PAREN => {
                if let Some(o) = paren.pop() {
                    pairs.push((o, s));
                }
            }
            SyntaxKind::L_BRACK => brack.push(s),
            SyntaxKind::R_BRACK => {
                if let Some(o) = brack.pop() {
                    pairs.push((o, s));
                }
            }
            SyntaxKind::L_ANGLE => angle.push(s),
            SyntaxKind::R_ANGLE => {
                if let Some(o) = angle.pop() {
                    pairs.push((o, s));
                }
            }
            _ => {}
        }
    }

    offsets
        .iter()
        .map(|&off| {
            // Match delimiter starting AT `off` first, or immediately ending AT `off` (`off - 1`).
            pairs
                .iter()
                .find_map(|&(open, close)| {
                    if open == off {
                        Some(close)
                    } else if close == off {
                        Some(open)
                    } else {
                        None
                    }
                })
                .or_else(|| {
                    let prev = off.checked_sub(1)?;
                    pairs.iter().find_map(|&(open, close)| {
                        if open == prev {
                            Some(close)
                        } else if close == prev {
                            Some(open)
                        } else {
                            None
                        }
                    })
                })
        })
        .collect()
}
