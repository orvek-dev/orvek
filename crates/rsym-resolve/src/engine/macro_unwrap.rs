//! Macro-call body unwrapping (`try_unwrap_macro_source_at`), token-tree path prefix extraction,
//! and macro-wrapped definition name span / template scanning.

use super::*;

impl NavEngine {
    /// Construct a 1-byte-for-1-byte offset-preserving view of `src` with the enclosing
    /// `MACRO_CALL` unwrapped so full AST & Tier 2 resolution works inside:
    /// - Item-wrapper `{ ... }` macros (`cfg_rt!`, `cfg_io_util!`, `feature! { #![unix] ... }`, `pin_project!`),
    /// - Expression-argument `(...)` macros (`assert!`, `assert_eq!`, `tri!`, `format!`, `matches!`, `assert_ok!`),
    /// - Bracket-argument `[...]` macros (`vec![...]`).
    pub(crate) fn try_unwrap_macro_source_at(
        tree: &SyntaxTree,
        src: &str,
        byte_offset: u32,
    ) -> Option<String> {
        let tok_id = tree
            .find_token_at(byte_offset)
            .or_else(|| {
                (byte_offset > 0)
                    .then(|| tree.find_token_at(byte_offset - 1))
                    .flatten()
            })
            .or_else(|| {
                let idx = tree.tokens.partition_point(|t| t.byte_start < byte_offset);
                idx.checked_sub(1).map(|i| i as u32)
            })?;
        let ancestors = tree.ancestors(tree.tokens[tok_id as usize].parent);
        if ancestors.iter().any(|&a| {
            matches!(
                tree.nodes[a as usize].kind,
                SyntaxKind::MACRO_RULES | SyntaxKind::MACRO_DEF
            )
        }) {
            return None;
        }
        let mc_pos = ancestors
            .iter()
            .position(|&a| tree.nodes[a as usize].kind == SyntaxKind::MACRO_CALL)?;
        let mc_nid = ancestors[mc_pos];
        let tt_nid = tree.find_child(mc_nid, SyntaxKind::TOKEN_TREE)?;
        let tt_node = &tree.nodes[tt_nid as usize];
        let tt_start = tt_node.byte_start as usize;
        let tt_end = (tt_node.byte_end as usize).min(src.len());
        if (byte_offset as usize) < tt_start {
            return None;
        }
        if (byte_offset as usize) >= tt_end {
            // Unclosed `mac!(foo(a, |` stops `TOKEN_TREE` at the last non-trivia token (`,`);
            // allow cursor on trailing whitespace right after an unclosed `(` token tree.
            let unclosed_paren = src.as_bytes().get(tt_start) == Some(&b'(')
                && tt_end > tt_start
                && src.as_bytes().get(tt_end - 1) != Some(&b')');
            let ws_only = src
                .get(tt_end..(byte_offset as usize).min(src.len()))
                .is_some_and(|gap| gap.bytes().all(|b| b.is_ascii_whitespace()));
            if !(unclosed_paren && ws_only) {
                return None;
            }
        }

        // Determine macro short name to skip non-Rust DSL macros (`cfg_if`, `bitflags`, `quote`, `asm`).
        let mc_node = &tree.nodes[mc_nid as usize];
        let mc_start = mc_node.byte_start as usize;
        if tt_start >= tt_end || mc_start > tt_start || !src.is_char_boundary(mc_start) {
            return None;
        }
        let header_slice = src.get(mc_start..tt_start)?;
        let bang_rel = header_slice.rfind('!')?;
        let mac_short = header_slice[..bang_rel]
            .trim()
            .rsplit("::")
            .next()
            .unwrap_or("")
            .trim();
        let mac_short = crate::sig::strip_raw_ident(mac_short);

        let open_byte = *src.as_bytes().get(tt_start)?;
        let close_byte = *src.as_bytes().get(tt_end.checked_sub(1)?)?;
        let mut bytes = src.as_bytes().to_vec();

        let blank_range = |buf: &mut [u8], lo: usize, hi: usize| {
            for b in &mut buf[lo..hi] {
                if *b != b'\n' && *b != b'\r' {
                    *b = b' ';
                }
            }
        };

        if open_byte == b'{' && close_byte == b'}' {
            // Expression-level `{ ... }` macros inside a function body (e.g. `abort! { kind.span(), ... }`,
            // `quote_spanned! { ty.span()=> ... }`): unwrap the expression prefix before `=>` or turn
            // `{ ... }` into `( ... )` with `!` blanked so full AST & Tier 2 resolution works!
            let parent_kind = ancestors
                .get(mc_pos + 1)
                .map(|&p| tree.nodes[p as usize].kind);
            if !matches!(
                parent_kind,
                Some(
                    SyntaxKind::SOURCE_FILE
                        | SyntaxKind::ITEM_LIST
                        | SyntaxKind::ASSOC_ITEM_LIST
                        | SyntaxKind::MACRO_ITEMS
                )
            ) {
                let in_expr_owner = ancestors.iter().any(|&a| {
                    matches!(
                        tree.nodes[a as usize].kind,
                        SyntaxKind::FN
                            | SyntaxKind::CONST
                            | SyntaxKind::STATIC
                            | SyntaxKind::BLOCK_EXPR
                    )
                });
                if in_expr_owner && mac_short == "quote_spanned" {
                    if let Some(inner) = src.get(tt_start + 1..tt_end - 1)
                        && let Some(arrow_rel) = inner.find("=>")
                    {
                        let arrow_abs = tt_start + 1 + arrow_rel;
                        if (byte_offset as usize) < arrow_abs {
                            blank_range(&mut bytes, mc_start, tt_start + 1);
                            blank_range(&mut bytes, arrow_abs, tt_end);
                            return String::from_utf8(bytes).ok();
                        }
                    }
                    return None;
                }
                if in_expr_owner && mac_short == "select" {
                    // 1-byte-for-1-byte offset-preserving unwrapping of the exact `select!` arm
                    // containing `byte_offset` (`crossbeam_channel::select!`, `tokio::select!`,
                    // `futures::select!`), preserving all outer locals in the enclosing function!
                    if let Some(unwrapped) = unwrap_select_arm_at(
                        src,
                        &mut bytes,
                        mc_start,
                        tt_start,
                        tt_end,
                        byte_offset as usize,
                    ) {
                        return Some(unwrapped);
                    }
                    return None;
                }
                if in_expr_owner
                    && !matches!(
                        mac_short,
                        "cfg_if"
                            | "cfg_select"
                            | "bitflags"
                            | "quote"
                            | "quote_spanned"
                            | "asm"
                            | "global_asm"
                            | "select"
                            | "join"
                            | "try_join"
                    )
                {
                    let bang_abs = mc_start + bang_rel;
                    if bytes.get(bang_abs) == Some(&b'!') {
                        bytes[bang_abs] = b' ';
                        bytes[tt_start] = b'(';
                        bytes[tt_end - 1] = b')';
                        return String::from_utf8(bytes).ok();
                    }
                }
                return None;
            }
            if matches!(
                mac_short,
                "cfg_if"
                    | "cfg_select"
                    | "bitflags"
                    | "quote"
                    | "quote_spanned"
                    | "asm"
                    | "global_asm"
                    | "select"
                    | "join"
                    | "try_join"
            ) {
                return None;
            }
            blank_range(&mut bytes, mc_start, tt_start + 1);
            blank_range(&mut bytes, tt_end - 1, tt_end);

            // Also blank leading `#![...]` inner flags right after `{` (e.g. tokio's `feature! { #![unix] ... }`)
            // so the unwrapped items parse cleanly mid-file after other items!
            let inner_s = tt_start + 1;
            let inner_e = tt_end - 1;
            if let Some(inner) = src.get(inner_s..inner_e) {
                let lexed = LexedStr::new(Edition::Edition2024, inner);
                let mut ti = 0usize;
                while ti < lexed.len() {
                    let k = lexed.kind(ti);
                    if k.is_trivia() {
                        ti += 1;
                        continue;
                    }
                    if k == SyntaxKind::POUND
                        && lexed.kind(ti + 1) == SyntaxKind::BANG
                        && lexed.kind(ti + 2) == SyntaxKind::L_BRACK
                    {
                        let attr_lo = inner_s + lexed.text_range(ti).start;
                        let mut depth = 1i32;
                        let mut j = ti + 3;
                        while j < lexed.len() && depth > 0 {
                            match lexed.kind(j) {
                                SyntaxKind::L_BRACK => depth += 1,
                                SyntaxKind::R_BRACK => depth -= 1,
                                _ => {}
                            }
                            j += 1;
                        }
                        let attr_hi = if j > 0 && j <= lexed.len() {
                            inner_s + lexed.text_range(j - 1).end
                        } else {
                            inner_e
                        };
                        if attr_lo < attr_hi
                            && attr_hi <= inner_e
                            && src.is_char_boundary(attr_lo)
                            && src.is_char_boundary(attr_hi)
                        {
                            blank_range(&mut bytes, attr_lo, attr_hi);
                        }
                        ti = j;
                        continue;
                    }
                    break;
                }
            }
            return String::from_utf8(bytes).ok();
        }

        // Expression-level `(...)` or `[...]` macro inside a `FN` / `CONST` / `STATIC` body.
        let in_expr_owner = ancestors.iter().any(|&a| {
            matches!(
                tree.nodes[a as usize].kind,
                SyntaxKind::FN | SyntaxKind::CONST | SyntaxKind::STATIC | SyntaxKind::BLOCK_EXPR
            )
        });
        if !in_expr_owner {
            // Item-level closure-taking test/DSL macros such as:
            //   `rgtest!(test_name, |dir: Dir, mut cmd: TestCommand| { ... });`
            // Locate the exact top-level comma-separated closure argument containing `byte_offset`
            // (ignoring bitwise `|` in earlier args, supporting multi-closure & trailing-arg macros)
            // and place `fn _(){ ... }` without ever overwriting `\n`/`\r` so BOTH byte offsets and
            // line numbers stay 1-to-1 preserved!
            if open_byte == b'('
                && close_byte == b')'
                && !matches!(
                    mac_short,
                    "include"
                        | "include_str"
                        | "include_bytes"
                        | "env"
                        | "option_env"
                        | "concat"
                        | "stringify"
                        | "cfg"
                        | "asm"
                        | "global_asm"
                        | "compile_error"
                        | "macro_rules"
                )
                && let Some(inner) = src.get(tt_start + 1..tt_end - 1)
            {
                let lexed = LexedStr::new(Edition::Edition2024, inner);
                let n_toks = lexed.len();
                let mut ti = 0usize;
                let mut found_closure: Option<(usize, usize)> = None;
                while ti < n_toks {
                    while ti < n_toks && lexed.kind(ti).is_trivia() {
                        ti += 1;
                    }
                    if ti >= n_toks || lexed.kind(ti) == SyntaxKind::EOF {
                        break;
                    }
                    let arg_start_ti = ti;
                    let mut p = ti;
                    while p < n_toks {
                        let pk = lexed.kind(p);
                        if pk.is_trivia()
                            || matches!(pk, SyntaxKind::ASYNC_KW | SyntaxKind::MOVE_KW)
                        {
                            p += 1;
                        } else {
                            break;
                        }
                    }
                    let is_closure_arg =
                        p < n_toks && matches!(lexed.kind(p), SyntaxKind::PIPE | SyntaxKind::PIPE2);
                    let mut depth = 0i32;
                    let mut in_closure_params = false;
                    let mut angle_depth = 0i32;
                    if is_closure_arg {
                        if lexed.kind(p) == SyntaxKind::PIPE {
                            in_closure_params = true;
                        }
                        ti = p + 1;
                    }
                    let mut arg_end_rel = inner.len();
                    while ti < n_toks {
                        let k = lexed.kind(ti);
                        if k == SyntaxKind::EOF {
                            arg_end_rel = lexed.text_range(ti).start;
                            break;
                        }
                        if in_closure_params {
                            match k {
                                SyntaxKind::L_PAREN | SyntaxKind::L_BRACK | SyntaxKind::L_CURLY => {
                                    depth += 1;
                                }
                                SyntaxKind::R_PAREN | SyntaxKind::R_BRACK | SyntaxKind::R_CURLY => {
                                    depth = (depth - 1).max(0);
                                }
                                SyntaxKind::L_ANGLE if depth == 0 => angle_depth += 1,
                                SyntaxKind::R_ANGLE if depth == 0 => {
                                    // Ignore `->` arrows inside `Fn(...) -> R` parameter types.
                                    let is_arrow = ti > 0
                                        && lexed.kind(ti - 1) == SyntaxKind::MINUS
                                        && lexed.text_range(ti - 1).end
                                            == lexed.text_range(ti).start;
                                    if !is_arrow {
                                        angle_depth = (angle_depth - 1).max(0);
                                    }
                                }
                                SyntaxKind::PIPE if depth == 0 && angle_depth == 0 => {
                                    in_closure_params = false;
                                }
                                _ => {}
                            }
                            ti += 1;
                            continue;
                        }
                        match k {
                            SyntaxKind::L_PAREN | SyntaxKind::L_BRACK | SyntaxKind::L_CURLY => {
                                depth += 1;
                            }
                            SyntaxKind::R_PAREN | SyntaxKind::R_BRACK | SyntaxKind::R_CURLY => {
                                depth = (depth - 1).max(0);
                            }
                            SyntaxKind::COMMA if depth == 0 => {
                                arg_end_rel = lexed.text_range(ti).start;
                                ti += 1;
                                break;
                            }
                            _ => {}
                        }
                        ti += 1;
                    }
                    if is_closure_arg {
                        let c_start_abs = tt_start + 1 + lexed.text_range(arg_start_ti).start;
                        let c_end_abs = tt_start + 1 + arg_end_rel;
                        if c_start_abs <= byte_offset as usize && (byte_offset as usize) < c_end_abs
                        {
                            found_closure = Some((c_start_abs, c_end_abs));
                            break;
                        }
                    }
                }
                if let Some((c_start_abs, c_end_abs)) = found_closure
                    && c_start_abs <= c_end_abs
                    && c_end_abs < tt_end
                    && src.is_char_boundary(c_start_abs)
                    && src.is_char_boundary(c_end_abs)
                {
                    blank_range(&mut bytes, mc_start, c_start_abs);
                    let place_tok = |buf: &mut [u8],
                                     mut pos: usize,
                                     hi: usize,
                                     tok: &[u8],
                                     need_leading_ws: bool|
                     -> Option<usize> {
                        if need_leading_ws {
                            if pos >= hi {
                                return None;
                            }
                            // Must leave at least one space/newline separating adjacent idents.
                            pos += 1;
                        }
                        while pos + tok.len() <= hi {
                            if let Some(nl) = buf[pos..pos + tok.len()]
                                .iter()
                                .position(|&b| b == b'\n' || b == b'\r')
                            {
                                pos += nl + 1;
                            } else {
                                buf[pos..pos + tok.len()].copy_from_slice(tok);
                                return Some(pos + tok.len());
                            }
                        }
                        None
                    };
                    if let Some(p1) = place_tok(&mut bytes, mc_start, c_start_abs, b"fn", false)
                        && let Some(p2) = place_tok(&mut bytes, p1, c_start_abs, b"_()", true)
                        && place_tok(&mut bytes, p2, c_start_abs, b"{", false).is_some()
                    {
                        blank_range(&mut bytes, c_end_abs, tt_end - 1);
                        bytes[tt_end - 1] = b'}';
                        return String::from_utf8(bytes).ok();
                    }
                }
            }
            return None;
        }
        if matches!(
            mac_short,
            "include"
                | "include_str"
                | "include_bytes"
                | "env"
                | "option_env"
                | "concat"
                | "stringify"
                | "cfg"
                | "asm"
                | "global_asm"
        ) {
            return None;
        }

        if open_byte == b'(' {
            // `matches!(expr, pat [if guard])`: when cursor lies in the pattern/guard after the
            // first top-level comma, rewrite 1-byte-for-1-byte into `match _{ pat [if guard] }`
            // so pattern-only syntax (`ref field`, `mut x`, `@`, `|`, `if guard`) parses cleanly!
            if close_byte == b')'
                && mac_short == "matches"
                && let Some(inner) = src.get(tt_start + 1..tt_end - 1)
            {
                let lexed = LexedStr::new(Edition::Edition2024, inner);
                let mut depth = 0i32;
                let mut comma_abs = None;
                for ti in 0..lexed.len() {
                    match lexed.kind(ti) {
                        SyntaxKind::L_PAREN | SyntaxKind::L_BRACK | SyntaxKind::L_CURLY => {
                            depth += 1;
                        }
                        SyntaxKind::R_PAREN | SyntaxKind::R_BRACK | SyntaxKind::R_CURLY => {
                            depth = (depth - 1).max(0);
                        }
                        SyntaxKind::COMMA if depth == 0 => {
                            comma_abs = Some(tt_start + 1 + lexed.text_range(ti).start);
                            break;
                        }
                        _ => {}
                    }
                }
                if let Some(c_abs) = comma_abs
                    && (byte_offset as usize) > c_abs
                    && c_abs + 1 < tt_end
                {
                    blank_range(&mut bytes, mc_start, c_abs + 1);
                    let mut placed = false;
                    let mut pos = mc_start;
                    while pos + 8 <= c_abs + 1 {
                        if let Some(nl) = bytes[pos..pos + 8]
                            .iter()
                            .position(|&b| b == b'\n' || b == b'\r')
                        {
                            pos += nl + 1;
                        } else {
                            bytes[pos..pos + 8].copy_from_slice(b"match _{");
                            placed = true;
                            break;
                        }
                    }
                    if placed {
                        bytes[tt_end - 1] = b'}';
                        return String::from_utf8(bytes).ok();
                    }
                }
            }
            let bang_abs = mc_start + bang_rel;
            if bytes.get(bang_abs) == Some(&b'!') {
                bytes[bang_abs] = b' ';
                return String::from_utf8(bytes).ok();
            }
        } else if open_byte == b'[' && close_byte == b']' {
            // `vec![a, b]` -> `    [a, b]` (valid array expression, exact byte offsets!)
            blank_range(&mut bytes, mc_start, tt_start);
            return String::from_utf8(bytes).ok();
        }
        None
    }

    /// Reconstruct a `::`-qualified path ending at `tok_id` directly from tokens inside an
    /// unexpanded `MACRO_CALL` `TOKEN_TREE` (e.g. `EngineChoice::Default`, `SyntaxKind::C_STRING`,
    /// `::std::io::Error`).
    pub(super) fn extract_token_tree_path_prefix(
        tree: &SyntaxTree,
        src: &str,
        tok_id: u32,
    ) -> Option<(Vec<String>, bool)> {
        let mut rev_segs: Vec<String> = Vec::new();
        let cur_tok = tree.tokens[tok_id as usize];
        if !crate::syntax_tree::is_ident_like(cur_tok.kind) {
            return None;
        }
        rev_segs.push(tree.tok_text(src, tok_id).to_owned());

        let mut i = tok_id as usize;
        let mut is_global = false;
        while let Some(p1) = (0..i).rev().find(|&ti| !tree.tokens[ti].kind.is_trivia()) {
            // Step backward over trivia to check for `::` (either `COLON2` or two `COLON`s).
            let before_colon2 = if tree.tokens[p1].kind == SyntaxKind::COLON2 {
                p1
            } else if tree.tokens[p1].kind == SyntaxKind::COLON
                && p1 > 0
                && tree.tokens[p1 - 1].kind == SyntaxKind::COLON
            {
                p1 - 1
            } else {
                break;
            };
            // Check token before `::`.
            let Some(prev_ident) = (0..before_colon2)
                .rev()
                .find(|&ti| !tree.tokens[ti].kind.is_trivia())
            else {
                is_global = true;
                break;
            };
            if crate::syntax_tree::is_ident_like(tree.tokens[prev_ident].kind) {
                rev_segs.push(tree.tok_text(src, prev_ident as u32).to_owned());
                i = prev_ident;
            } else {
                is_global = true;
                break;
            }
        }
        rev_segs.reverse();
        if rev_segs.len() < 2 && !is_global {
            return None;
        }
        Some((rev_segs, is_global))
    }
}

/// For a shard `DefRecord` whose source span starts with a macro invocation wrapper
/// (`cfg_io_util! { ... }`, `cfg_rt! { ... }`, `feature! { ... }`, `doc! { ... }`,
/// `pin_project! { ... }`) OR is a `DefKind::MacroRules` (whose span may start on `#[macro_export]`),
/// locate the exact `(byte_start, byte_len)` of the declared item's identifier token inside
/// `src[span_start..span_end]`. Returns `None` for normal non-macro defs (zero overhead).
pub(super) fn find_macro_wrapped_def_name_span(
    rec: &rsym_store::DefRecord,
    view: &ShardSliceView<'_>,
    src: &str,
) -> Option<(u32, u32)> {
    let kind = unpack_kind(rec.kind_flags);
    if kind == DefKind::Impl {
        return None;
    }
    let raw_name = view.def_name(rec);
    let target = crate::sig::strip_raw_ident(raw_name);
    if target.is_empty() {
        return None;
    }
    let s = rec.span_start as usize;
    let e = (rec.span_start.saturating_add(rec.span_len) as usize).min(src.len());
    if s >= e || !src.is_char_boundary(s) || !src.is_char_boundary(e) {
        return None;
    }
    let slice = &src[s..e];

    let lex_non_trivia = |txt: &str| -> Vec<(SyntaxKind, usize, usize)> {
        let lexed = LexedStr::new(Edition::Edition2024, txt);
        let mut out = Vec::with_capacity(lexed.len() / 2);
        for i in 0..lexed.len() {
            let k = lexed.kind(i);
            if k.is_trivia() || k == SyntaxKind::EOF {
                continue;
            }
            let r = lexed.text_range(i);
            out.push((k, r.start, r.end));
        }
        out
    };

    // Fast pre-check on prefix so normal (non-macro, non-MacroRules) defs return `None` in <1µs.
    let prefix_end = src.floor_char_boundary((s + 512).min(e));
    let prefix = &src[s..prefix_end];
    let starts_with_macro = {
        let ptoks = lex_non_trivia(prefix);
        let mut idx = 0usize;
        // Skip outer `#[...]` attributes before the macro call.
        while idx < ptoks.len()
            && ptoks[idx].0 == SyntaxKind::POUND
            && ptoks.get(idx + 1).map(|t| t.0) == Some(SyntaxKind::L_BRACK)
        {
            let mut bd = 1i32;
            idx += 2;
            while idx < ptoks.len() && bd > 0 {
                match ptoks[idx].0 {
                    SyntaxKind::L_BRACK => bd += 1,
                    SyntaxKind::R_BRACK => bd -= 1,
                    _ => {}
                }
                idx += 1;
            }
        }
        // Check `[::] ident (:: ident)* ! ({ | ( | [)` (excluding `macro_rules!`).
        if ptoks.get(idx).map(|t| t.0) == Some(SyntaxKind::COLON2) {
            idx += 1;
        } else if ptoks.get(idx).map(|t| t.0) == Some(SyntaxKind::COLON)
            && ptoks.get(idx + 1).map(|t| t.0) == Some(SyntaxKind::COLON)
        {
            idx += 2;
        }
        let first_ident_is_mac_rules = ptoks
            .get(idx)
            .is_some_and(|&(k, a, b)| k == SyntaxKind::IDENT && &prefix[a..b] == "macro_rules");
        let mut matched_path = false;
        while ptoks.get(idx).map(|t| t.0) == Some(SyntaxKind::IDENT) {
            matched_path = true;
            idx += 1;
            if ptoks.get(idx).map(|t| t.0) == Some(SyntaxKind::COLON2) {
                idx += 1;
            } else if ptoks.get(idx).map(|t| t.0) == Some(SyntaxKind::COLON)
                && ptoks.get(idx + 1).map(|t| t.0) == Some(SyntaxKind::COLON)
            {
                idx += 2;
            } else {
                break;
            }
        }
        matched_path
            && !first_ident_is_mac_rules
            && ptoks.get(idx).map(|t| t.0) == Some(SyntaxKind::BANG)
            && matches!(
                ptoks.get(idx + 1).map(|t| t.0),
                Some(SyntaxKind::L_CURLY | SyntaxKind::L_PAREN | SyntaxKind::L_BRACK)
            )
    };

    if kind != DefKind::MacroRules && !starts_with_macro {
        return None;
    }

    let toks = lex_non_trivia(slice);
    let n = toks.len();

    // Helper: skip balanced delimiters starting at `toks[open_idx]`, returning index AFTER closing delim.
    let skip_balanced = |open_idx: usize| -> usize {
        let Some(&(open_k, _, _)) = toks.get(open_idx) else {
            return open_idx;
        };
        let close_k = match open_k {
            SyntaxKind::L_CURLY => SyntaxKind::R_CURLY,
            SyntaxKind::L_PAREN => SyntaxKind::R_PAREN,
            SyntaxKind::L_BRACK => SyntaxKind::R_BRACK,
            _ => return open_idx + 1,
        };
        let mut depth = 1i32;
        let mut j = open_idx + 1;
        while j < n && depth > 0 {
            let k = toks[j].0;
            if k == open_k {
                depth += 1;
            } else if k == close_k {
                depth -= 1;
            }
            j += 1;
        }
        j
    };

    // Case 1: `DefKind::MacroRules`: find `macro_rules ! <target>` (handling `doc! { macro_rules! select { ... } }`
    // AND leading `#[macro_export]` / `#[cfg(...)]` attributes!).
    if kind == DefKind::MacroRules {
        let mut i = 0usize;
        while i + 2 < n {
            if toks[i].0 == SyntaxKind::IDENT
                && &slice[toks[i].1..toks[i].2] == "macro_rules"
                && toks[i + 1].0 == SyntaxKind::BANG
                && toks[i + 2].0 == SyntaxKind::IDENT
            {
                let (_, ts, te) = toks[i + 2];
                if crate::sig::strip_raw_ident(&slice[ts..te]) == target {
                    return Some(((s + ts) as u32, (te - ts) as u32));
                }
            }
            i += 1;
        }
        return None;
    }

    let introducer_matches = |dk: DefKind, k: SyntaxKind, txt: &str| -> bool {
        match dk {
            DefKind::Fn => k == SyntaxKind::FN_KW,
            DefKind::Struct => k == SyntaxKind::STRUCT_KW,
            DefKind::Enum => k == SyntaxKind::ENUM_KW,
            DefKind::Union => {
                k == SyntaxKind::UNION_KW || (k == SyntaxKind::IDENT && txt == "union")
            }
            DefKind::Trait => k == SyntaxKind::TRAIT_KW,
            DefKind::TypeAlias => k == SyntaxKind::TYPE_KW,
            DefKind::Const => k == SyntaxKind::CONST_KW,
            DefKind::Static => k == SyntaxKind::STATIC_KW,
            DefKind::Module => k == SyntaxKind::MOD_KW,
            DefKind::MacroDef => {
                k == SyntaxKind::MACRO_KW || (k == SyntaxKind::IDENT && txt == "macro")
            }
            _ => false,
        }
    };

    // Locate the body token range(s) `[body_lo..body_hi)` of the enclosing parent container
    // (`Trait`, `Struct`, `Enum`, `Union`, `Impl`) inside the macro block when `parent_def`
    // is in the same file & span! (Multiple `impl Handle { ... }` blocks may appear inside
    // a single `cfg_rt! { ... }` macro, e.g. `tokio/src/runtime/scheduler/mod.rs`.)
    let mut search_ranges: Vec<(usize, usize)> = Vec::new();

    if rec.parent_def != u32::MAX
        && let Some(pdef) = view.defs().get(rec.parent_def as usize)
        && pdef.file_id == rec.file_id
    {
        let pkind = unpack_kind(pdef.kind_flags);
        if matches!(
            pkind,
            DefKind::Trait | DefKind::Struct | DefKind::Enum | DefKind::Union
        ) {
            let pname = crate::sig::strip_raw_ident(view.def_name(pdef));
            let mut i = 0usize;
            while i < n {
                // Skip `macro_rules! foo { ... }` bodies inside the wrapper macro!
                if toks[i].0 == SyntaxKind::IDENT
                    && &slice[toks[i].1..toks[i].2] == "macro_rules"
                    && toks.get(i + 1).map(|t| t.0) == Some(SyntaxKind::BANG)
                    && toks.get(i + 3).map(|t| t.0) == Some(SyntaxKind::L_CURLY)
                {
                    i = skip_balanced(i + 3);
                    continue;
                }
                if introducer_matches(pkind, toks[i].0, &slice[toks[i].1..toks[i].2])
                    && let Some(&(SyntaxKind::IDENT, ns, ne)) = toks.get(i + 1)
                    && crate::sig::strip_raw_ident(&slice[ns..ne]) == pname
                {
                    // Find opening `{` of this container (skipping generics/where clauses).
                    let mut j = i + 2;
                    while j < n && !matches!(toks[j].0, SyntaxKind::L_CURLY | SyntaxKind::SEMICOLON)
                    {
                        if matches!(toks[j].0, SyntaxKind::L_PAREN | SyntaxKind::L_BRACK) {
                            j = skip_balanced(j);
                        } else {
                            j += 1;
                        }
                    }
                    if j < n && toks[j].0 == SyntaxKind::L_CURLY {
                        let end_j = skip_balanced(j);
                        search_ranges.push((j + 1, end_j.saturating_sub(1)));
                        i = end_j;
                        continue;
                    }
                }
                i += 1;
            }
        } else if pkind == DefKind::Variant {
            // Enum variant field inside a macro (e.g. `pin_project! { enum Kind { Left { inner }, Right { inner } } }`):
            // narrow search to `<variant_name> { ... }` (within the owning enum if present) so
            // sibling variants with identical field names never collide.
            let vname = crate::sig::strip_raw_ident(view.def_name(pdef));
            let mut enum_lo = 0usize;
            let mut enum_hi = n;
            if pdef.parent_def != u32::MAX
                && let Some(edef) = view.defs().get(pdef.parent_def as usize)
                && edef.file_id == rec.file_id
                && unpack_kind(edef.kind_flags) == DefKind::Enum
            {
                let ename = crate::sig::strip_raw_ident(view.def_name(edef));
                let mut i = 0usize;
                while i < n {
                    if toks[i].0 == SyntaxKind::ENUM_KW
                        && let Some(&(SyntaxKind::IDENT, ns, ne)) = toks.get(i + 1)
                        && crate::sig::strip_raw_ident(&slice[ns..ne]) == ename
                    {
                        let mut j = i + 2;
                        while j < n && toks[j].0 != SyntaxKind::L_CURLY {
                            if matches!(toks[j].0, SyntaxKind::L_PAREN | SyntaxKind::L_BRACK) {
                                j = skip_balanced(j);
                            } else {
                                j += 1;
                            }
                        }
                        if j < n && toks[j].0 == SyntaxKind::L_CURLY {
                            let end_j = skip_balanced(j);
                            enum_lo = j + 1;
                            enum_hi = end_j.saturating_sub(1);
                            break;
                        }
                    }
                    i += 1;
                }
            }
            let mut i = enum_lo;
            while i < enum_hi {
                if toks[i].0 == SyntaxKind::POUND
                    && toks.get(i + 1).map(|t| t.0) == Some(SyntaxKind::L_BRACK)
                {
                    i = skip_balanced(i + 1);
                    continue;
                }
                if matches!(
                    toks[i].0,
                    SyntaxKind::L_PAREN | SyntaxKind::L_BRACK | SyntaxKind::L_CURLY
                ) {
                    i = skip_balanced(i);
                    continue;
                }
                if toks[i].0 == SyntaxKind::IDENT
                    && crate::sig::strip_raw_ident(&slice[toks[i].1..toks[i].2]) == vname
                    && toks.get(i + 1).map(|t| t.0) == Some(SyntaxKind::L_CURLY)
                {
                    let end_j = skip_balanced(i + 1);
                    search_ranges.push((i + 2, end_j.saturating_sub(1)));
                    i = end_j;
                    continue;
                }
                i += 1;
            }
        } else if pkind == DefKind::Impl {
            let (_, psig) = view.def_sig(pdef);
            let hdr = parse_impl_header(psig);
            let mut i = 0usize;
            while i < n {
                if toks[i].0 == SyntaxKind::IDENT
                    && &slice[toks[i].1..toks[i].2] == "macro_rules"
                    && toks.get(i + 1).map(|t| t.0) == Some(SyntaxKind::BANG)
                    && toks.get(i + 3).map(|t| t.0) == Some(SyntaxKind::L_CURLY)
                {
                    i = skip_balanced(i + 3);
                    continue;
                }
                if toks[i].0 == SyntaxKind::IMPL_KW {
                    let mut j = i + 1;
                    let mut angle = 0i32;
                    let mut saw_for = false;
                    let mut saw_trait = hdr.trait_head.is_none();
                    let mut saw_self = hdr.self_type_head.is_empty();
                    while j < n && toks[j].0 != SyntaxKind::L_CURLY {
                        let (jk, js, je) = toks[j];
                        match jk {
                            SyntaxKind::L_ANGLE => angle += 1,
                            SyntaxKind::R_ANGLE => angle = (angle - 1).max(0),
                            SyntaxKind::L_PAREN | SyntaxKind::L_BRACK => {
                                j = skip_balanced(j);
                                continue;
                            }
                            SyntaxKind::FOR_KW if angle == 0 => saw_for = true,
                            SyntaxKind::WHERE_KW if angle == 0 => {
                                while j < n && toks[j].0 != SyntaxKind::L_CURLY {
                                    j += 1;
                                }
                                break;
                            }
                            SyntaxKind::IDENT if angle == 0 => {
                                let id = crate::sig::strip_raw_ident(&slice[js..je]);
                                if let Some(ref th) = hdr.trait_head {
                                    if !saw_for && id == th.as_str() {
                                        saw_trait = true;
                                    } else if saw_for && id == hdr.self_type_head.as_str() {
                                        saw_self = true;
                                    }
                                } else if !saw_for && id == hdr.self_type_head.as_str() {
                                    saw_self = true;
                                }
                            }
                            _ => {}
                        }
                        j += 1;
                    }
                    let trait_polarity_ok = hdr.trait_head.is_some() == saw_for;
                    if j < n && toks[j].0 == SyntaxKind::L_CURLY {
                        let end_j = skip_balanced(j);
                        if trait_polarity_ok && saw_trait && saw_self {
                            search_ranges.push((j + 1, end_j.saturating_sub(1)));
                        }
                        i = end_j;
                        continue;
                    }
                }
                i += 1;
            }
            // `bitflags! { pub struct Flags: u32 { const X = ...; } }`: inherent impl
            // constants live inside the `struct <Self>: <Repr> { ... }` body, not an `impl` block.
            if search_ranges.is_empty()
                && kind == DefKind::Const
                && hdr.trait_head.is_none()
                && !hdr.self_type_head.is_empty()
            {
                let mut i = 0usize;
                while i < n {
                    if toks[i].0 == SyntaxKind::STRUCT_KW
                        && let Some(&(SyntaxKind::IDENT, ns, ne)) = toks.get(i + 1)
                        && crate::sig::strip_raw_ident(&slice[ns..ne])
                            == hdr.self_type_head.as_str()
                    {
                        let mut j = i + 2;
                        while j < n
                            && !matches!(toks[j].0, SyntaxKind::L_CURLY | SyntaxKind::SEMICOLON)
                        {
                            if matches!(toks[j].0, SyntaxKind::L_PAREN | SyntaxKind::L_BRACK) {
                                j = skip_balanced(j);
                            } else {
                                j += 1;
                            }
                        }
                        if j < n && toks[j].0 == SyntaxKind::L_CURLY {
                            let end_j = skip_balanced(j);
                            search_ranges.push((j + 1, end_j.saturating_sub(1)));
                            i = end_j;
                            continue;
                        }
                    }
                    i += 1;
                }
            }
        }
    }
    if search_ranges.is_empty() {
        search_ranges.push((0, n));
    }

    // Search inside each matching `[search_lo..search_hi)` range for `target`:
    for (search_lo, search_hi) in search_ranges {
        if kind == DefKind::Field {
            // Struct/variant field: `<target> :` at top-level of container body (skipping attributes & sub-blocks).
            let mut i = search_lo;
            while i + 1 < search_hi {
                match toks[i].0 {
                    SyntaxKind::POUND
                        if toks.get(i + 1).map(|t| t.0) == Some(SyntaxKind::L_BRACK) =>
                    {
                        i = skip_balanced(i + 1);
                        continue;
                    }
                    SyntaxKind::L_PAREN | SyntaxKind::L_BRACK | SyntaxKind::L_CURLY => {
                        i = skip_balanced(i);
                        continue;
                    }
                    SyntaxKind::IDENT if toks[i + 1].0 == SyntaxKind::COLON => {
                        let (_, ts, te) = toks[i];
                        if crate::sig::strip_raw_ident(&slice[ts..te]) == target {
                            return Some(((s + ts) as u32, (te - ts) as u32));
                        }
                    }
                    _ => {}
                }
                i += 1;
            }
            continue;
        }

        if kind == DefKind::Variant {
            // Enum variant at top-level of `enum { ... }`: `<target>` followed by `(`, `{`, `=`, `,`, or end.
            let mut i = search_lo;
            while i < search_hi {
                match toks[i].0 {
                    SyntaxKind::POUND
                        if toks.get(i + 1).map(|t| t.0) == Some(SyntaxKind::L_BRACK) =>
                    {
                        i = skip_balanced(i + 1);
                        continue;
                    }
                    SyntaxKind::L_PAREN | SyntaxKind::L_BRACK | SyntaxKind::L_CURLY => {
                        i = skip_balanced(i);
                        continue;
                    }
                    SyntaxKind::IDENT => {
                        let (_, ts, te) = toks[i];
                        let next_k = toks.get(i + 1).map(|t| t.0);
                        if crate::sig::strip_raw_ident(&slice[ts..te]) == target
                            && (i + 1 >= search_hi
                                || matches!(
                                    next_k,
                                    Some(
                                        SyntaxKind::L_PAREN
                                            | SyntaxKind::L_CURLY
                                            | SyntaxKind::EQ
                                            | SyntaxKind::COMMA
                                    )
                                ))
                        {
                            return Some(((s + ts) as u32, (te - ts) as u32));
                        }
                    }
                    _ => {}
                }
                i += 1;
            }
            continue;
        }

        // Item (`Fn`, `Struct`, `Enum`, `Union`, `Trait`, `TypeAlias`, `Const`, `Static`, `Module`, `MacroDef`):
        // Scan skipping `macro_rules! ... { ... }` bodies and skipping nested `{ ... }` item bodies so
        // we match the true declared item (not a local fn inside another fn or a macro template)!
        let mut i = search_lo;
        while i < search_hi {
            let (k, a, b) = toks[i];
            // Skip `#[...]` / `#![...]` attributes.
            if k == SyntaxKind::POUND {
                if toks.get(i + 1).map(|t| t.0) == Some(SyntaxKind::L_BRACK) {
                    i = skip_balanced(i + 1);
                    continue;
                }
                if toks.get(i + 1).map(|t| t.0) == Some(SyntaxKind::BANG)
                    && toks.get(i + 2).map(|t| t.0) == Some(SyntaxKind::L_BRACK)
                {
                    i = skip_balanced(i + 2);
                    continue;
                }
            }
            // Skip `macro_rules! name { ... }` bodies completely.
            if k == SyntaxKind::IDENT
                && &slice[a..b] == "macro_rules"
                && toks.get(i + 1).map(|t| t.0) == Some(SyntaxKind::BANG)
                && toks.get(i + 3).map(|t| t.0) == Some(SyntaxKind::L_CURLY)
            {
                i = skip_balanced(i + 3);
                continue;
            }
            // Step INTO item-wrapper macro calls (`cfg_*! { ... }`, `feature! { ... }`, `pin_project! { ... }`,
            // `thread_local!(...)`) at both file top-level AND container body level.
            if k == SyntaxKind::BANG
                && matches!(
                    toks.get(i + 1).map(|t| t.0),
                    Some(SyntaxKind::L_CURLY | SyntaxKind::L_PAREN | SyntaxKind::L_BRACK)
                )
            {
                i += 2;
                continue;
            }
            // Step INTO labeled branch blocks inside macro wrappers (`cfg_metrics_variant! { stable: { ... }, unstable: { ... } }`).
            if k == SyntaxKind::IDENT
                && toks.get(i + 1).map(|t| t.0) == Some(SyntaxKind::COLON)
                && toks.get(i + 2).map(|t| t.0) == Some(SyntaxKind::L_CURLY)
            {
                i += 3;
                continue;
            }
            // Skip `{ ... }` bodies of other items (fn bodies, impl blocks, trait blocks, struct bodies)
            // when searching for a sibling item at this level!
            if k == SyntaxKind::L_CURLY {
                i = skip_balanced(i);
                continue;
            }
            if matches!(k, SyntaxKind::L_PAREN | SyntaxKind::L_BRACK) {
                i = skip_balanced(i);
                continue;
            }
            if introducer_matches(kind, k, &slice[a..b])
                && let Some(&(nk, ns, ne)) = toks.get(i + 1)
                && (nk == SyntaxKind::IDENT
                    || (kind == DefKind::Const && nk == SyntaxKind::UNDERSCORE))
                && crate::sig::strip_raw_ident(&slice[ns..ne]) == target
            {
                return Some(((s + ns) as u32, (ne - ns) as u32));
            }
            i += 1;
        }
    }

    // Macro-DSL declaration fallbacks when the generated item's kind differs from the surface
    // token in the macro invocation:
    // 1. `opaque_future! { pub type Foo<S> = ...; }` generates `pub struct Foo<S>`.
    if kind == DefKind::Struct {
        for i in 0..n.saturating_sub(1) {
            if toks[i].0 == SyntaxKind::TYPE_KW
                && let Some(&(SyntaxKind::IDENT, ns, ne)) = toks.get(i + 1)
                && crate::sig::strip_raw_ident(&slice[ns..ne]) == target
            {
                return Some(((s + ns) as u32, (ne - ns) as u32));
            }
        }
    }
    // 2. `pin_project! { #[project = NameProj] enum/struct ... }` generates projected `NameProj`.
    if matches!(kind, DefKind::Struct | DefKind::Enum) {
        for i in 0..n.saturating_sub(2) {
            if toks[i].0 == SyntaxKind::IDENT
                && matches!(
                    &slice[toks[i].1..toks[i].2],
                    "project" | "project_ref" | "project_replace"
                )
                && toks[i + 1].0 == SyntaxKind::EQ
                && let Some(&(SyntaxKind::IDENT, ns, ne)) = toks.get(i + 2)
                && crate::sig::strip_raw_ident(&slice[ns..ne]) == target
            {
                return Some(((s + ns) as u32, (ne - ns) as u32));
            }
        }
    }
    // 3. `synstructure::decl_derive!([DeriveName, attributes(...)] => fn_name)` generates `DeriveName`.
    if kind == DefKind::Fn {
        for i in 0..n.saturating_sub(1) {
            if toks[i].0 == SyntaxKind::L_BRACK
                && let Some(&(SyntaxKind::IDENT, ns, ne)) = toks.get(i + 1)
                && crate::sig::strip_raw_ident(&slice[ns..ne]) == target
            {
                let close = skip_balanced(i);
                if close + 1 < n
                    && toks[close].0 == SyntaxKind::EQ
                    && toks[close + 1].0 == SyntaxKind::R_ANGLE
                {
                    return Some(((s + ns) as u32, (ne - ns) as u32));
                }
            }
        }
    }
    None
}

/// Locate the exact `(byte_start, byte_len)` of a definition's identifier token inside
/// `src[span_start..span_end]`, skipping visibility groups like `pub(in crate::foo)` and
/// item modifiers so `selectionRange` lands precisely on the declared identifier.
pub(super) fn find_def_name_span(
    src: &str,
    span_start: u32,
    span_end: u32,
    kind: DefKind,
    raw_name: &str,
) -> Option<(u32, u32)> {
    if kind == DefKind::Impl || raw_name.is_empty() {
        return None;
    }
    let s = span_start as usize;
    let e = span_end as usize;
    if s >= e || e > src.len() || !src.is_char_boundary(s) || !src.is_char_boundary(e) {
        return None;
    }
    let target = crate::sig::strip_raw_ident(raw_name);
    if target.is_empty() {
        return None;
    }

    let scan = |slice: &str| -> Option<(u32, u32)> {
        let lexed = LexedStr::new(Edition::Edition2024, slice);
        let mut paren_depth = 0u32;
        let mut bracket_depth = 0u32;
        let mut seen_introducer = matches!(kind, DefKind::Field | DefKind::Variant);
        for i in 0..lexed.len() {
            let k = lexed.kind(i);
            if k.is_trivia() || k == SyntaxKind::EOF {
                continue;
            }
            match k {
                SyntaxKind::L_PAREN => {
                    paren_depth += 1;
                    continue;
                }
                SyntaxKind::R_PAREN => {
                    paren_depth = paren_depth.saturating_sub(1);
                    continue;
                }
                SyntaxKind::L_BRACK => {
                    bracket_depth += 1;
                    continue;
                }
                SyntaxKind::R_BRACK => {
                    bracket_depth = bracket_depth.saturating_sub(1);
                    continue;
                }
                _ => {}
            }
            if paren_depth > 0 || bracket_depth > 0 {
                continue;
            }
            if matches!(k, SyntaxKind::L_CURLY | SyntaxKind::SEMICOLON) {
                break;
            }
            if !seen_introducer {
                let is_introducer = match kind {
                    DefKind::Fn => k == SyntaxKind::FN_KW,
                    DefKind::Struct => k == SyntaxKind::STRUCT_KW,
                    DefKind::Enum => k == SyntaxKind::ENUM_KW,
                    DefKind::Union => {
                        k == SyntaxKind::UNION_KW
                            || (k == SyntaxKind::IDENT && lexed.text(i) == "union")
                    }
                    DefKind::Trait => k == SyntaxKind::TRAIT_KW,
                    DefKind::TypeAlias => k == SyntaxKind::TYPE_KW,
                    DefKind::Const => k == SyntaxKind::CONST_KW,
                    DefKind::Static => k == SyntaxKind::STATIC_KW,
                    DefKind::Module => k == SyntaxKind::MOD_KW,
                    DefKind::MacroRules => k == SyntaxKind::BANG,
                    DefKind::MacroDef => {
                        k == SyntaxKind::MACRO_KW
                            || (k == SyntaxKind::IDENT && lexed.text(i) == "macro")
                    }
                    DefKind::Field | DefKind::Variant | DefKind::Impl => false,
                };
                if is_introducer {
                    seen_introducer = true;
                }
                continue;
            }
            if (k == SyntaxKind::IDENT || (kind == DefKind::Const && k == SyntaxKind::UNDERSCORE))
                && crate::sig::strip_raw_ident(lexed.text(i)) == target
            {
                let r = lexed.text_range(i);
                return Some(((s + r.start) as u32, (r.end - r.start) as u32));
            }
        }
        None
    };

    let prefix_end = src.floor_char_boundary((s + 512).min(e));
    if let Some(found) = scan(&src[s..prefix_end]) {
        return Some(found);
    }
    if prefix_end < e {
        return scan(&src[s..e]);
    }
    None
}

/// Scan the template body of a `macro_rules!` definition for an associated item declaration
/// (`const NAME:`, `fn NAME(`, `fn NAME<`, `type NAME`) matching `item_name` and `ns`.
pub(super) fn find_item_decl_in_macro_template(
    macro_src: &str,
    item_name: &str,
    ns: AssocNamespace,
) -> Option<(&'static str, usize, usize)> {
    let lexed = LexedStr::new(Edition::Edition2024, macro_src);
    let mut toks: Vec<(SyntaxKind, usize, usize)> = Vec::with_capacity(lexed.len() / 2);
    for i in 0..lexed.len() {
        let k = lexed.kind(i);
        if k.is_trivia() {
            continue;
        }
        let r = lexed.text_range(i);
        toks.push((k, r.start, r.end));
    }
    // Advance past the first `=>` (`=` `>`) so macro matcher parameter names (e.g. `MAX = $MaxV:literal`)
    // are never mistaken for generated declarations!
    let mut start_idx = 0usize;
    for i in 0..toks.len().saturating_sub(1) {
        if toks[i].0 == SyntaxKind::EQ
            && toks[i + 1].0 == SyntaxKind::R_ANGLE
            && toks[i].2 == toks[i + 1].1
        {
            start_idx = i + 2;
            break;
        }
    }
    let want_const = matches!(
        ns,
        AssocNamespace::ConstOnly
            | AssocNamespace::Value
            | AssocNamespace::ValueCall
            | AssocNamespace::Any
    );
    let want_fn = matches!(
        ns,
        AssocNamespace::Value | AssocNamespace::ValueCall | AssocNamespace::Any
    );
    let want_type = matches!(ns, AssocNamespace::Type | AssocNamespace::Any);

    let mut const_hit: Option<(&'static str, usize, usize)> = None;
    let mut fn_hit: Option<(&'static str, usize, usize)> = None;
    let mut type_hit: Option<(&'static str, usize, usize)> = None;

    for i in start_idx..toks.len().saturating_sub(2) {
        let (k0, _, _) = toks[i];
        let (k1, s1, e1) = toks[i + 1];
        let (k2, _, _) = toks[i + 2];
        if k1 != SyntaxKind::IDENT {
            continue;
        }
        if crate::sig::strip_raw_ident(&macro_src[s1..e1]) != item_name {
            continue;
        }
        if k0 == SyntaxKind::CONST_KW && k2 == SyntaxKind::COLON && want_const {
            if const_hit.is_none() {
                const_hit = Some(("const", s1, e1 - s1));
            }
        } else if k0 == SyntaxKind::FN_KW
            && matches!(k2, SyntaxKind::L_PAREN | SyntaxKind::L_ANGLE)
            && want_fn
        {
            if fn_hit.is_none() {
                fn_hit = Some(("fn", s1, e1 - s1));
            }
        } else if k0 == SyntaxKind::TYPE_KW
            && matches!(
                k2,
                SyntaxKind::EQ | SyntaxKind::COLON | SyntaxKind::SEMICOLON | SyntaxKind::L_ANGLE
            )
            && want_type
            && type_hit.is_none()
        {
            type_hit = Some(("type", s1, e1 - s1));
        }
    }

    match ns {
        AssocNamespace::Type => type_hit,
        AssocNamespace::ConstOnly => const_hit,
        AssocNamespace::ValueCall => fn_hit.or(const_hit),
        AssocNamespace::Value => const_hit.or(fn_hit),
        AssocNamespace::Any => fn_hit.or(const_hit).or(type_hit),
    }
}

/// Extract the leading macro invocation path `(segments, is_global)` from a source slice that
/// starts with `[#[...]...] [::] ident (:: ident)* ! ( { | ( | [ )` (excluding `macro_rules!`).
pub(crate) fn extract_leading_macro_call_path(slice: &str) -> Option<(Vec<String>, bool)> {
    let lexed = LexedStr::new(Edition::Edition2024, slice);
    let mut toks: Vec<(SyntaxKind, usize, usize)> = Vec::with_capacity(32);
    for i in 0..lexed.len() {
        let k = lexed.kind(i);
        if k.is_trivia() || k == SyntaxKind::EOF {
            continue;
        }
        let r = lexed.text_range(i);
        toks.push((k, r.start, r.end));
        if toks.len() >= 128 {
            break;
        }
    }
    let mut idx = 0usize;
    while idx < toks.len()
        && toks[idx].0 == SyntaxKind::POUND
        && toks.get(idx + 1).map(|t| t.0) == Some(SyntaxKind::L_BRACK)
    {
        let mut bd = 1i32;
        idx += 2;
        while idx < toks.len() && bd > 0 {
            match toks[idx].0 {
                SyntaxKind::L_BRACK => bd += 1,
                SyntaxKind::R_BRACK => bd -= 1,
                _ => {}
            }
            idx += 1;
        }
    }
    let mut is_global = false;
    if toks.get(idx).map(|t| t.0) == Some(SyntaxKind::COLON2) {
        is_global = true;
        idx += 1;
    } else if toks.get(idx).map(|t| t.0) == Some(SyntaxKind::COLON)
        && toks.get(idx + 1).map(|t| t.0) == Some(SyntaxKind::COLON)
    {
        is_global = true;
        idx += 2;
    }
    let mut segs = Vec::new();
    while let Some(&(SyntaxKind::IDENT, a, b)) = toks.get(idx) {
        let seg = crate::sig::strip_raw_ident(&slice[a..b]);
        if segs.is_empty() && seg == "macro_rules" {
            return None;
        }
        segs.push(seg.to_owned());
        idx += 1;
        if toks.get(idx).map(|t| t.0) == Some(SyntaxKind::COLON2) {
            idx += 1;
        } else if toks.get(idx).map(|t| t.0) == Some(SyntaxKind::COLON)
            && toks.get(idx + 1).map(|t| t.0) == Some(SyntaxKind::COLON)
        {
            idx += 2;
        } else {
            break;
        }
    }
    if segs.is_empty()
        || toks.get(idx).map(|t| t.0) != Some(SyntaxKind::BANG)
        || !matches!(
            toks.get(idx + 1).map(|t| t.0),
            Some(SyntaxKind::L_CURLY | SyntaxKind::L_PAREN | SyntaxKind::L_BRACK)
        )
    {
        return None;
    }
    Some((segs, is_global))
}

/// Scan the template body (after `=>`) of a `macro_rules!` definition for a literal item
/// declaration `<kw> <item_name>` matching `kind` (e.g. `fn foo`, `pub struct Foo`).
pub(super) fn find_any_item_decl_in_macro_template(
    macro_src: &str,
    kind: DefKind,
    item_name: &str,
) -> Option<(usize, usize)> {
    let target = crate::sig::strip_raw_ident(item_name);
    if target.is_empty() {
        return None;
    }
    let lexed = LexedStr::new(Edition::Edition2024, macro_src);
    let mut toks: Vec<(SyntaxKind, usize, usize)> = Vec::with_capacity(lexed.len() / 2);
    for i in 0..lexed.len() {
        let k = lexed.kind(i);
        if k.is_trivia() || k == SyntaxKind::EOF {
            continue;
        }
        let r = lexed.text_range(i);
        toks.push((k, r.start, r.end));
    }
    let mut start_idx = 0usize;
    for i in 0..toks.len().saturating_sub(1) {
        if toks[i].0 == SyntaxKind::EQ
            && toks[i + 1].0 == SyntaxKind::R_ANGLE
            && toks[i].2 == toks[i + 1].1
        {
            start_idx = i + 2;
            break;
        }
    }
    for i in start_idx..toks.len().saturating_sub(1) {
        let (k0, s0, e0) = toks[i];
        let (k1, s1, e1) = toks[i + 1];
        if k1 != SyntaxKind::IDENT {
            continue;
        }
        if crate::sig::strip_raw_ident(&macro_src[s1..e1]) != target {
            continue;
        }
        let kw_matches = match kind {
            DefKind::Fn => k0 == SyntaxKind::FN_KW,
            DefKind::Struct => k0 == SyntaxKind::STRUCT_KW,
            DefKind::Enum => k0 == SyntaxKind::ENUM_KW,
            DefKind::Union => {
                k0 == SyntaxKind::UNION_KW
                    || (k0 == SyntaxKind::IDENT && &macro_src[s0..e0] == "union")
            }
            DefKind::Trait => k0 == SyntaxKind::TRAIT_KW,
            DefKind::TypeAlias => k0 == SyntaxKind::TYPE_KW,
            DefKind::Const => k0 == SyntaxKind::CONST_KW,
            DefKind::Static => k0 == SyntaxKind::STATIC_KW,
            DefKind::Module => k0 == SyntaxKind::MOD_KW,
            _ => false,
        };
        if kw_matches {
            return Some((s1, e1 - s1));
        }
    }
    None
}

/// 1-byte-for-1-byte offset-preserving unwrapper for `select! { ... }` (`crossbeam_channel::select!`,
/// `tokio::select!`, `futures::select!`). Locates the exact arm containing `cursor` and blanks the
/// surrounding `select!` syntax while preserving `\n`/`\r` so the arm handler or header expression
/// parses cleanly in the enclosing function with all outer locals visible.
fn unwrap_select_arm_at(
    src: &str,
    bytes: &mut [u8],
    mc_start: usize,
    tt_start: usize,
    tt_end: usize,
    cursor: usize,
) -> Option<String> {
    if cursor <= tt_start || cursor + 1 >= tt_end {
        return None;
    }
    let inner_start = tt_start + 1;
    let inner_end = tt_end - 1;
    let inner = src.get(inner_start..inner_end)?;
    let blank_range = |buf: &mut [u8], lo: usize, hi: usize| {
        for b in &mut buf[lo..hi] {
            if *b != b'\n' && *b != b'\r' {
                *b = b' ';
            }
        }
    };

    let ib = inner.as_bytes();
    let n = ib.len();
    let mut i = 0usize;
    // Skip optional leading `biased;`
    while i < n && ib[i].is_ascii_whitespace() {
        i += 1;
    }
    if inner[i..].starts_with("biased") {
        let mut j = i + 6;
        while j < n && ib[j].is_ascii_whitespace() {
            j += 1;
        }
        if j < n && ib[j] == b';' {
            i = j + 1;
        }
    }

    let skip_str = |b: &[u8], mut p: usize| -> usize {
        if p < b.len() && b[p] == b'"' {
            p += 1;
            while p < b.len() {
                if b[p] == b'\\' {
                    p = (p + 2).min(b.len());
                    continue;
                }
                if b[p] == b'"' {
                    return p + 1;
                }
                p += 1;
            }
        }
        p
    };

    let mut arms_seen = 0usize;
    while i < n && arms_seen < 64 {
        loop {
            while i < n && (ib[i].is_ascii_whitespace() || ib[i] == b',') {
                i += 1;
            }
            if let Some(next) = crate::text_scan::skip_rust_comment(ib, i) {
                i = next;
                continue;
            }
            break;
        }
        if i >= n {
            break;
        }
        arms_seen += 1;
        let hdr_start = i;
        let mut depth = 0i32;
        let mut arrow_pos = None;
        while i < n {
            if let Some(next) = crate::text_scan::skip_rust_comment_or_string_no_char(ib, i) {
                i = next;
                continue;
            }
            match ib[i] {
                b'(' | b'[' | b'{' => {
                    depth += 1;
                    i += 1;
                }
                b')' | b']' | b'}' => {
                    depth -= 1;
                    i += 1;
                }
                b'=' if depth == 0 && i + 1 < n && ib[i + 1] == b'>' => {
                    arrow_pos = Some(i);
                    i += 2;
                    break;
                }
                _ => i += 1,
            }
        }
        let Some(ap) = arrow_pos else { break };
        while i < n && ib[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= n {
            break;
        }
        let h_start = i;
        let h_end = if ib[i] == b'{' {
            let mut bdepth = 0i32;
            while i < n {
                if let Some(next) = crate::text_scan::skip_rust_comment_or_string_no_char(ib, i) {
                    i = next;
                    continue;
                }
                match ib[i] {
                    b'{' => {
                        bdepth += 1;
                        i += 1;
                    }
                    b'}' => {
                        bdepth -= 1;
                        i += 1;
                        if bdepth == 0 {
                            break;
                        }
                    }
                    _ => i += 1,
                }
            }
            i
        } else {
            let mut edepth = 0i32;
            while i < n {
                match ib[i] {
                    b'/' if i + 1 < n && ib[i + 1] == b'/' => {
                        while i < n && ib[i] != b'\n' {
                            i += 1;
                        }
                    }
                    b'"' => i = skip_str(ib, i),
                    b'(' | b'[' | b'{' => {
                        edepth += 1;
                        i += 1;
                    }
                    b')' | b']' | b'}' => {
                        edepth -= 1;
                        i += 1;
                    }
                    b',' if edepth == 0 => break,
                    _ => i += 1,
                }
            }
            i
        };

        let abs_h_start = inner_start + h_start;
        let abs_h_end = inner_start + h_end;
        if cursor >= abs_h_start && cursor < abs_h_end {
            // Cursor is inside the arm handler (`{ ... }` or expr): blank everything around it.
            blank_range(bytes, mc_start, abs_h_start);
            blank_range(bytes, abs_h_end, tt_end);
            return String::from_utf8(bytes.to_vec()).ok();
        }

        let abs_hdr_start = inner_start + hdr_start;
        let abs_hdr_end = inner_start + ap;
        if cursor >= abs_hdr_start && cursor < abs_hdr_end {
            let hdr = &inner[hdr_start..ap];
            // Check `recv(expr)` / `send(expr1, expr2)` in `crossbeam_channel::select!`
            if let Some(lp) = hdr.find('(')
                && let Some(rp) = hdr.rfind(')')
                && rp > lp
            {
                let abs_e_start = abs_hdr_start + lp + 1;
                let abs_e_end = abs_hdr_start + rp;
                if cursor >= abs_e_start && cursor < abs_e_end {
                    blank_range(bytes, mc_start, abs_e_start);
                    blank_range(bytes, abs_e_end, tt_end);
                    return String::from_utf8(bytes.to_vec()).ok();
                }
            }
            // Check `pat = fut_expr` in `tokio::select!` / `futures::select!`
            let hb = hdr.as_bytes();
            let mut d = 0i32;
            let mut eq_rel = None;
            let mut k = 0usize;
            while k < hb.len() {
                match hb[k] {
                    b'(' | b'[' | b'{' => d += 1,
                    b')' | b']' | b'}' => d -= 1,
                    b'=' if d == 0
                        && (k == 0 || !matches!(hb[k - 1], b'=' | b'!' | b'<' | b'>'))
                        && hb.get(k + 1) != Some(&b'=')
                        && hb.get(k + 1) != Some(&b'>') =>
                    {
                        eq_rel = Some(k);
                        break;
                    }
                    _ => {}
                }
                k += 1;
            }
            if let Some(eq) = eq_rel {
                let mut e_end_rel = hb.len();
                let mut kd = 0i32;
                for (m, &b) in hb.iter().enumerate().skip(eq + 1) {
                    match b {
                        b'(' | b'[' | b'{' => kd += 1,
                        b')' | b']' | b'}' => kd -= 1,
                        b',' if kd == 0 => {
                            e_end_rel = m;
                            break;
                        }
                        _ => {}
                    }
                }
                let abs_e_start = abs_hdr_start + eq + 1;
                let abs_e_end = abs_hdr_start + e_end_rel;
                if cursor >= abs_e_start && cursor < abs_e_end {
                    blank_range(bytes, mc_start, abs_e_start);
                    blank_range(bytes, abs_e_end, tt_end);
                    return String::from_utf8(bytes.to_vec()).ok();
                }
            }
            return None;
        }
    }
    None
}
