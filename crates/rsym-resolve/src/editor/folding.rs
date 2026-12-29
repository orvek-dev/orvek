//! Single-pass `LexedStr` folding ranges (`textDocument/foldingRange`).

use rsym_parser::{Edition, LexedStr, SyntaxKind};
use rsym_store::LineIndex;

use super::FoldingSpan;

/// Compute folding ranges (`imports`, `comment`, `region`, `where`, attributes, strings,
/// method chains, `let`, and multi-line `{}`/`()`/`[]` blocks) in a single ephemeral `LexedStr` pass.
pub fn folding_ranges_in_source(src: &str) -> Vec<FoldingSpan> {
    if src.is_empty() || src.len() > 4 * 1024 * 1024 {
        return Vec::new();
    }
    let line_idx = LineIndex::new(src);
    folding_ranges_in_source_with_line_index(src, &line_idx)
}

#[derive(Default)]
struct FoldGroup {
    start: Option<u32>,
    end: u32,
    count: usize,
    is_pub: bool,
    in_decl: bool,
    cur_start: u32,
    cur_is_pub: bool,
}

impl FoldGroup {
    #[inline]
    fn flush(&mut self, out: &mut Vec<FoldingSpan>, kind: Option<&'static str>) {
        if let Some(s) = self.start.take()
            && self.count >= 2
            && self.end > s
        {
            out.push(FoldingSpan {
                start_byte: s,
                end_byte: self.end,
                kind,
            });
        }
        self.count = 0;
    }

    #[inline]
    fn start_decl(
        &mut self,
        rs: u32,
        pending_pub_start: &mut Option<u32>,
        pending_item_attr_start: &mut Option<u32>,
    ) {
        self.in_decl = true;
        self.cur_is_pub = pending_pub_start.is_some();
        self.cur_start = pending_item_attr_start
            .take()
            .or_else(|| pending_pub_start.take())
            .unwrap_or(rs);
    }

    #[inline]
    fn finish_vis_decl(&mut self, re: u32, out: &mut Vec<FoldingSpan>) {
        self.in_decl = false;
        if self.start.is_some() && self.is_pub != self.cur_is_pub {
            self.flush(out, None);
        }
        if self.start.is_none() {
            self.start = Some(self.cur_start);
            self.is_pub = self.cur_is_pub;
        }
        self.end = re;
        self.count += 1;
    }

    #[inline]
    fn finish_plain_decl(&mut self, re: u32) {
        self.in_decl = false;
        if self.start.is_none() {
            self.start = Some(self.cur_start);
        }
        self.end = re;
        self.count += 1;
    }
}

#[inline]
fn is_vis_prefix_tok(kind: SyntaxKind) -> bool {
    matches!(
        kind,
        SyntaxKind::PUB_KW
            | SyntaxKind::L_PAREN
            | SyntaxKind::R_PAREN
            | SyntaxKind::CRATE_KW
            | SyntaxKind::SUPER_KW
            | SyntaxKind::SELF_KW
            | SyntaxKind::IN_KW
            | SyntaxKind::IDENT
            | SyntaxKind::COLON2
    )
}

/// Compute folding ranges reusing a caller-provided [`LineIndex`] for `src`.
pub fn folding_ranges_in_source_with_line_index(
    src: &str,
    line_idx: &LineIndex,
) -> Vec<FoldingSpan> {
    if src.is_empty() || src.len() > 4 * 1024 * 1024 {
        return Vec::new();
    }
    let lexed = LexedStr::new(Edition::Edition2024, src);
    let mut out: Vec<FoldingSpan> = Vec::new();

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum BraceOwner {
        CodeBlock,
        NonCodeBlock,
        MatchBody,
        FnBody {
            fn_start: u32,
            has_multiline_ret_type: bool,
        },
        IfBranch {
            root_if: u32,
            chained: bool,
        },
    }

    struct BraceFrame {
        open_byte: u32,
        owner: BraceOwner,
        /// Start byte of the current trailing expression/statement at this block's depth.
        last_stmt_start: Option<u32>,
        /// For `MatchBody`: waiting for first token after `=>` at this match's depth.
        match_arm_rhs_pending: bool,
        /// For `MatchBody`: `(rhs_start_byte, first_tok_kind)` of current match arm RHS.
        match_arm_rhs: Option<(u32, SyntaxKind)>,
    }

    // Track balanced delimiters `{}` / `()` / `[]` / `<>` (automatically ignoring comments & strings!).
    let mut brace_stack: Vec<BraceFrame> = Vec::new();
    let mut paren_stack: Vec<u32> = Vec::new();
    let mut brack_stack: Vec<u32> = Vec::new();
    let mut angle_stack: Vec<(u32, usize, usize, usize)> = Vec::new();
    let mut let_stack: Vec<(u32, usize, usize, usize)> = Vec::new();
    let mut where_stack: Vec<(u32, usize, usize, usize)> = Vec::new();
    let mut fn_head_stack: Vec<(u32, bool, usize, usize, usize)> = Vec::new();
    let mut ret_type_stack: Vec<(u32, usize, usize, usize)> = Vec::new();
    let mut match_head_stack: Vec<(usize, usize, usize)> = Vec::new();
    let mut non_code_head_stack: Vec<(usize, usize, usize)> = Vec::new();
    let mut if_head_stack: Vec<(u32, bool, usize, usize, usize)> = Vec::new();
    let mut else_pending: Option<(u32, usize, usize, usize)> = None;
    let mut just_closed_if: Option<(u32, bool, u32, usize, usize, usize)> = None;
    let mut region_stack: Vec<u32> = Vec::new();

    // Contiguous `mod`, `const`, `static`, and `use` declaration groups (blank line splits).
    let mut mod_group = FoldGroup::default();
    let mut const_group = FoldGroup::default();
    let mut static_group = FoldGroup::default();
    let mut use_group = FoldGroup::default();
    let mut use_brace_depth: u32 = 0;

    let mut pending_pub_start: Option<u32> = None;
    let mut pending_item_attr_start: Option<u32> = None;

    // Contiguous `//` / `///` / `//!` comment groups (split by comment flavor & blank lines).
    let mut comment_start: Option<u32> = None;
    let mut comment_end: u32 = 0;
    let mut comment_start_line: u32 = 0;
    let mut comment_last_line: u32 = 0;
    let mut comment_flavor: u8 = 0;

    // Contiguous `#[...]` / `#![...]` attribute groups.
    let mut attr_group_start: Option<u32> = None;
    let mut attr_group_end: u32 = 0;
    let mut attr_group_start_line: u32 = 0;
    let mut attr_group_last_line: u32 = 0;
    let mut in_attr = false;
    let mut attr_brack_depth: u32 = 0;
    let mut cur_attr_start: u32 = 0;
    let mut cur_attr_is_inner = false;

    // Track multi-line method call chains (`expr\n  .foo()\n  .bar()`).
    let mut chain_start: Option<(u32, u32, usize, usize, usize)> = None;
    let mut chain_end: u32 = 0;
    let mut chain_dots: usize = 0;

    let mut prev_sig_kind: SyntaxKind = SyntaxKind::EOF;
    let mut prev_sig_start: u32 = 0;
    let mut prev_sig_end: u32 = 0;

    let flush_comments = |out: &mut Vec<FoldingSpan>,
                          start: &mut Option<u32>,
                          end: &mut u32,
                          start_line: u32,
                          last_line: u32| {
        if let Some(s) = start.take()
            && last_line > start_line
            && *end > s
        {
            out.push(FoldingSpan {
                start_byte: s,
                end_byte: *end,
                kind: Some("comment"),
            });
        }
    };

    let flush_attrs = |out: &mut Vec<FoldingSpan>,
                       start: &mut Option<u32>,
                       end: &mut u32,
                       start_line: u32,
                       last_line: u32| {
        if let Some(s) = start.take()
            && last_line > start_line
            && *end > s
        {
            out.push(FoldingSpan {
                start_byte: s,
                end_byte: *end,
                kind: None,
            });
        }
    };

    let flush_chain = |out: &mut Vec<FoldingSpan>,
                       chain_start: &mut Option<(u32, u32, usize, usize, usize)>,
                       chain_end: &mut u32,
                       chain_dots: &mut usize| {
        if let Some((s, sl, _, _, _)) = chain_start.take() {
            let (el, _) = line_idx.line_col(chain_end.saturating_sub(1).max(s));
            if *chain_dots >= 3 && el > sl && *chain_end > s {
                out.push(FoldingSpan {
                    start_byte: s,
                    end_byte: *chain_end,
                    kind: None,
                });
            }
        }
        *chain_dots = 0;
    };

    for i in 0..lexed.len() {
        let kind = lexed.kind(i);
        if kind == SyntaxKind::EOF {
            break;
        }
        let r = lexed.text_range(i);
        let rs = r.start as u32;
        let re = r.end as u32;

        if kind == SyntaxKind::WHITESPACE {
            let nl_count = lexed.text(i).bytes().filter(|&b| b == b'\n').count();
            if nl_count >= 2 {
                // A blank line separates consecutive item/import/comment groups.
                use_group.flush(&mut out, Some("imports"));
                mod_group.flush(&mut out, None);
                const_group.flush(&mut out, None);
                static_group.flush(&mut out, None);
                flush_comments(
                    &mut out,
                    &mut comment_start,
                    &mut comment_end,
                    comment_start_line,
                    comment_last_line,
                );
                if !in_attr {
                    pending_item_attr_start = None;
                }
            }
            continue;
        }
        if matches!(
            kind,
            SyntaxKind::COMMENT
                | SyntaxKind::DOC_COMMENT
                | SyntaxKind::OUTER_DOC_COMMENT
                | SyntaxKind::INNER_DOC_COMMENT
        ) {
            let txt = lexed.text(i);
            let is_block_comment = txt.starts_with("/*");
            let trimmed_comment = txt.trim_start_matches('/').trim();
            if !is_block_comment
                && (trimmed_comment.starts_with("region") || trimmed_comment.starts_with("#region"))
            {
                flush_comments(
                    &mut out,
                    &mut comment_start,
                    &mut comment_end,
                    comment_start_line,
                    comment_last_line,
                );
                region_stack.push(rs);
                continue;
            }
            if !is_block_comment
                && (trimmed_comment.starts_with("endregion")
                    || trimmed_comment.starts_with("#endregion"))
            {
                flush_comments(
                    &mut out,
                    &mut comment_start,
                    &mut comment_end,
                    comment_start_line,
                    comment_last_line,
                );
                if let Some(reg_s) = region_stack.pop() {
                    let (sl, _) = line_idx.line_col(reg_s);
                    let (el, _) = line_idx.line_col(re.saturating_sub(1).max(reg_s));
                    if el > sl {
                        out.push(FoldingSpan {
                            start_byte: reg_s,
                            end_byte: re,
                            kind: Some("region"),
                        });
                    }
                }
                continue;
            }
            let (sl, _) = line_idx.line_col(rs);
            let (el, _) = line_idx.line_col(re.saturating_sub(1).max(rs));
            if is_block_comment || el > sl {
                // Multi-line block comment `/* ... */`
                flush_comments(
                    &mut out,
                    &mut comment_start,
                    &mut comment_end,
                    comment_start_line,
                    comment_last_line,
                );
                if el > sl {
                    out.push(FoldingSpan {
                        start_byte: rs,
                        end_byte: re,
                        kind: Some("comment"),
                    });
                }
            } else {
                let flavor: u8 = if txt.starts_with("///") && !txt.starts_with("////") {
                    1
                } else if txt.starts_with("//!") {
                    2
                } else {
                    0
                };
                if comment_start.is_some()
                    && flavor == comment_flavor
                    && sl == comment_last_line + 1
                {
                    comment_end = re;
                    comment_last_line = el;
                } else {
                    flush_comments(
                        &mut out,
                        &mut comment_start,
                        &mut comment_end,
                        comment_start_line,
                        comment_last_line,
                    );
                    comment_start = Some(rs);
                    comment_end = re;
                    comment_start_line = sl;
                    comment_last_line = el;
                    comment_flavor = flavor;
                }
            }
            continue;
        } else {
            flush_comments(
                &mut out,
                &mut comment_start,
                &mut comment_end,
                comment_start_line,
                comment_last_line,
            );
        }

        // Contiguous `#[...]` / `#![...]` attribute grouping.
        if in_attr {
            if kind == SyntaxKind::BANG && attr_brack_depth == 0 {
                cur_attr_is_inner = true;
            }
            match kind {
                SyntaxKind::L_BRACK => attr_brack_depth += 1,
                SyntaxKind::R_BRACK => {
                    attr_brack_depth = attr_brack_depth.saturating_sub(1);
                    if attr_brack_depth == 0 {
                        in_attr = false;
                        if !cur_attr_is_inner && pending_item_attr_start.is_none() {
                            pending_item_attr_start = Some(cur_attr_start);
                        }
                        let (sl, _) = line_idx.line_col(cur_attr_start);
                        let (el, _) = line_idx.line_col(re.saturating_sub(1).max(cur_attr_start));
                        if attr_group_start.is_some() && sl <= attr_group_last_line + 1 {
                            attr_group_end = re;
                            attr_group_last_line = el;
                        } else {
                            flush_attrs(
                                &mut out,
                                &mut attr_group_start,
                                &mut attr_group_end,
                                attr_group_start_line,
                                attr_group_last_line,
                            );
                            attr_group_start = Some(cur_attr_start);
                            attr_group_end = re;
                            attr_group_start_line = sl;
                            attr_group_last_line = el;
                        }
                    }
                }
                _ => {}
            }
            prev_sig_kind = kind;
            prev_sig_start = rs;
            prev_sig_end = re;
            continue;
        } else if kind == SyntaxKind::POUND {
            cur_attr_start = rs;
            cur_attr_is_inner = false;
            in_attr = true;
            attr_brack_depth = 0;
            prev_sig_kind = kind;
            prev_sig_start = rs;
            prev_sig_end = re;
            continue;
        } else {
            flush_attrs(
                &mut out,
                &mut attr_group_start,
                &mut attr_group_end,
                attr_group_start_line,
                attr_group_last_line,
            );
        }

        let is_thin_arrow = kind == SyntaxKind::THIN_ARROW
            || (prev_sig_kind == SyntaxKind::MINUS
                && kind == SyntaxKind::R_ANGLE
                && prev_sig_end == rs);
        let is_fat_arrow = kind == SyntaxKind::FAT_ARROW
            || (prev_sig_kind == SyntaxKind::EQ
                && kind == SyntaxKind::R_ANGLE
                && prev_sig_end == rs);

        // Record start of trailing statement/expr inside active code blocks, and match arm RHS.
        if paren_stack.is_empty() || brace_stack.last().is_some() {
            let cur_bd = brace_stack.len();
            if let Some(top) = brace_stack.last_mut()
                && cur_bd > 0
                && !matches!(kind, SyntaxKind::R_CURLY)
            {
                if top.owner == BraceOwner::MatchBody
                    && paren_stack.is_empty()
                    && brack_stack.is_empty()
                {
                    if top.match_arm_rhs_pending {
                        top.match_arm_rhs_pending = false;
                        top.match_arm_rhs = Some((rs, kind));
                    } else if is_fat_arrow {
                        top.match_arm_rhs_pending = true;
                    } else if kind == SyntaxKind::COMMA
                        && let Some((arm_s, first_k)) = top.match_arm_rhs.take()
                        && !matches!(
                            first_k,
                            SyntaxKind::L_CURLY | SyntaxKind::L_BRACK | SyntaxKind::L_PAREN
                        )
                    {
                        let end_b = prev_sig_end.max(arm_s);
                        let (sl, _) = line_idx.line_col(arm_s);
                        let (el, _) = line_idx.line_col(end_b.saturating_sub(1).max(arm_s));
                        if el > sl && end_b > arm_s {
                            out.push(FoldingSpan {
                                start_byte: arm_s,
                                end_byte: end_b,
                                kind: None,
                            });
                        }
                    }
                } else if matches!(
                    top.owner,
                    BraceOwner::CodeBlock | BraceOwner::FnBody { .. } | BraceOwner::IfBranch { .. }
                ) && paren_stack.is_empty()
                    && brack_stack.is_empty()
                {
                    if kind == SyntaxKind::SEMICOLON {
                        top.last_stmt_start = None;
                    } else if top.last_stmt_start.is_none() {
                        top.last_stmt_start = Some(rs);
                    }
                }
            }
        }

        // Multi-line string / raw string / byte string / C-string literals.
        if matches!(
            kind,
            SyntaxKind::STRING | SyntaxKind::BYTE_STRING | SyntaxKind::C_STRING
        ) {
            let (sl, _) = line_idx.line_col(rs);
            let (el, _) = line_idx.line_col(re.saturating_sub(1).max(rs));
            if el > sl {
                out.push(FoldingSpan {
                    start_byte: rs,
                    end_byte: re,
                    kind: None,
                });
            }
        }

        // Multi-line method call chain tracking (`expr\n  .foo()\n  .bar()`).
        if let Some((_, _, cbd, cpd, ckd)) = chain_start {
            if brace_stack.len() == cbd && paren_stack.len() == cpd && brack_stack.len() == ckd {
                if kind == SyntaxKind::DOT {
                    chain_dots += 1;
                    chain_end = re;
                } else if matches!(
                    kind,
                    SyntaxKind::SEMICOLON
                        | SyntaxKind::COMMA
                        | SyntaxKind::QUESTION
                        | SyntaxKind::L_CURLY
                        | SyntaxKind::R_CURLY
                        | SyntaxKind::R_PAREN
                        | SyntaxKind::R_BRACK
                        | SyntaxKind::EQ
                        | SyntaxKind::FAT_ARROW
                        | SyntaxKind::AMP2
                        | SyntaxKind::PIPE2
                        | SyntaxKind::IF_KW
                        | SyntaxKind::FOR_KW
                        | SyntaxKind::WHILE_KW
                        | SyntaxKind::MATCH_KW
                        | SyntaxKind::RETURN_KW
                ) {
                    flush_chain(&mut out, &mut chain_start, &mut chain_end, &mut chain_dots);
                } else {
                    chain_end = re;
                }
            }
        } else if kind == SyntaxKind::DOT && prev_sig_kind != SyntaxKind::EOF {
            let (sl, _) = line_idx.line_col(rs);
            chain_start = Some((
                rs,
                sl,
                brace_stack.len(),
                paren_stack.len(),
                brack_stack.len(),
            ));
            chain_end = re;
            chain_dots = 1;
        }

        // Contiguous `const ...;` and `static ...;` declarations at top-level delimiter depth 0.
        let at_top_depth =
            brace_stack.is_empty() && paren_stack.is_empty() && brack_stack.is_empty();
        if const_group.in_decl {
            if kind == SyntaxKind::FN_KW || kind == SyntaxKind::L_CURLY {
                const_group.in_decl = false;
                const_group.flush(&mut out, None);
            } else if kind == SyntaxKind::SEMICOLON && at_top_depth {
                const_group.finish_vis_decl(re, &mut out);
            }
        } else if kind == SyntaxKind::CONST_KW && at_top_depth {
            const_group.start_decl(rs, &mut pending_pub_start, &mut pending_item_attr_start);
        } else if !is_vis_prefix_tok(kind) {
            const_group.flush(&mut out, None);
        }

        if static_group.in_decl {
            if kind == SyntaxKind::SEMICOLON && at_top_depth {
                static_group.finish_vis_decl(re, &mut out);
            }
        } else if kind == SyntaxKind::STATIC_KW && at_top_depth {
            static_group.start_decl(rs, &mut pending_pub_start, &mut pending_item_attr_start);
        } else if !is_vis_prefix_tok(kind) {
            static_group.flush(&mut out, None);
        }

        // Contiguous `mod foo;` / `pub mod foo;` declarations at top-level delimiter depth 0,
        // grouped by matching visibility (matching rust-analyzer's `fold_mods`).
        if mod_group.in_decl {
            match kind {
                SyntaxKind::SEMICOLON => mod_group.finish_vis_decl(re, &mut out),
                SyntaxKind::IDENT => {}
                _ => {
                    mod_group.in_decl = false;
                    mod_group.flush(&mut out, None);
                }
            }
        } else if kind == SyntaxKind::MOD_KW && at_top_depth {
            mod_group.start_decl(rs, &mut pending_pub_start, &mut pending_item_attr_start);
        } else if !is_vis_prefix_tok(kind) {
            mod_group.flush(&mut out, None);
        }

        // Import grouping (`use ...;` / `pub use ...;`) at top-level delimiter depth 0.
        if !use_group.in_decl {
            if kind == SyntaxKind::PUB_KW && at_top_depth {
                pending_pub_start = Some(rs);
            } else if kind == SyntaxKind::USE_KW && paren_stack.is_empty() && brack_stack.is_empty()
            {
                use_brace_depth = 0;
                use_group.start_decl(rs, &mut pending_pub_start, &mut pending_item_attr_start);
            } else if pending_pub_start.is_some()
                && !matches!(
                    kind,
                    SyntaxKind::L_PAREN
                        | SyntaxKind::R_PAREN
                        | SyntaxKind::CRATE_KW
                        | SyntaxKind::SUPER_KW
                        | SyntaxKind::SELF_KW
                        | SyntaxKind::IN_KW
                        | SyntaxKind::IDENT
                        | SyntaxKind::COLON2
                )
            {
                pending_pub_start = None;
                use_group.flush(&mut out, Some("imports"));
            } else if pending_pub_start.is_none() {
                use_group.flush(&mut out, Some("imports"));
            }
        } else {
            match kind {
                SyntaxKind::L_CURLY => use_brace_depth += 1,
                SyntaxKind::R_CURLY => use_brace_depth = use_brace_depth.saturating_sub(1),
                SyntaxKind::SEMICOLON if use_brace_depth == 0 => use_group.finish_plain_decl(re),
                _ => {}
            }
        }

        if !matches!(
            kind,
            SyntaxKind::PUB_KW
                | SyntaxKind::L_PAREN
                | SyntaxKind::R_PAREN
                | SyntaxKind::CRATE_KW
                | SyntaxKind::SUPER_KW
                | SyntaxKind::SELF_KW
                | SyntaxKind::IN_KW
                | SyntaxKind::IDENT
                | SyntaxKind::COLON2
        ) {
            pending_item_attr_start = None;
        }

        // Track multi-line `-> ReturnType` on functions (`fold_return_type`).
        if is_thin_arrow
            && fn_head_stack.last().is_some_and(|e| {
                e.2 == brace_stack.len() && e.3 == paren_stack.len() && e.4 == brack_stack.len()
            })
        {
            let arrow_start = if kind == SyntaxKind::THIN_ARROW {
                rs
            } else {
                prev_sig_start
            };
            ret_type_stack.push((
                arrow_start,
                brace_stack.len(),
                paren_stack.len(),
                brack_stack.len(),
            ));
        } else if matches!(
            kind,
            SyntaxKind::L_CURLY | SyntaxKind::SEMICOLON | SyntaxKind::WHERE_KW
        ) && let Some(&(rts, bd, pd, kd)) = ret_type_stack.last()
            && bd == brace_stack.len()
            && pd == paren_stack.len()
            && kd == brack_stack.len()
        {
            ret_type_stack.pop();
            let end_b = prev_sig_end.max(rts);
            let (sl, _) = line_idx.line_col(rts);
            let (el, _) = line_idx.line_col(end_b.saturating_sub(1).max(rts));
            if el > sl && end_b > rts {
                if let Some(fh) = fn_head_stack.last_mut()
                    && fh.2 == bd
                    && fh.3 == pd
                    && fh.4 == kd
                {
                    fh.1 = true;
                }
                // Remove duplicate outer delimiter fold starting on the same line right after `->`
                // and ending at `end_b` (e.g. `-> (\n bool,\n bool,\n)`).
                out.retain(|f| {
                    let (fsl, _) = line_idx.line_col(f.start_byte);
                    !(f.start_byte > rts && fsl == sl && f.end_byte == end_b && f.kind.is_none())
                });
                out.push(FoldingSpan {
                    start_byte: rts,
                    end_byte: end_b,
                    kind: None,
                });
            }
        }

        // Track multi-line `where` clauses terminating at `{` or `;` at matching delimiter depth.
        if kind == SyntaxKind::WHERE_KW {
            where_stack.push((rs, brace_stack.len(), paren_stack.len(), brack_stack.len()));
        } else if matches!(kind, SyntaxKind::L_CURLY | SyntaxKind::SEMICOLON)
            && let Some(&(ws, bd, pd, kd)) = where_stack.last()
            && bd == brace_stack.len()
            && pd == paren_stack.len()
            && kd == brack_stack.len()
        {
            where_stack.pop();
            let end_b = prev_sig_end.max(ws);
            let (sl, _) = line_idx.line_col(ws);
            let (el, _) = line_idx.line_col(end_b.saturating_sub(1).max(ws));
            if el > sl && end_b > ws {
                out.push(FoldingSpan {
                    start_byte: ws,
                    end_byte: end_b,
                    kind: None,
                });
            }
        }

        // Track multi-line `let ...;` statements at matching delimiter depth (skip `if let` / `while let` / `&& let`).
        if kind == SyntaxKind::LET_KW
            && !matches!(
                prev_sig_kind,
                SyntaxKind::IF_KW | SyntaxKind::WHILE_KW | SyntaxKind::AMP2 | SyntaxKind::AMP
            )
        {
            let_stack.push((rs, brace_stack.len(), paren_stack.len(), brack_stack.len()));
        } else if kind == SyntaxKind::SEMICOLON
            && let Some(&(ls, bd, pd, kd)) = let_stack.last()
            && bd == brace_stack.len()
            && pd == paren_stack.len()
            && kd == brack_stack.len()
        {
            let_stack.pop();
            let (sl, _) = line_idx.line_col(ls);
            let (el, _) = line_idx.line_col(re);
            if el > sl {
                out.push(FoldingSpan {
                    start_byte: ls,
                    end_byte: re,
                    kind: None,
                });
            }
        }

        // Track `match` and non-code container headers (`struct`, `enum`, `trait`, `impl`, `mod`, `use`).
        if kind == SyntaxKind::MATCH_KW {
            match_head_stack.push((brace_stack.len(), paren_stack.len(), brack_stack.len()));
        } else if matches!(
            kind,
            SyntaxKind::STRUCT_KW
                | SyntaxKind::ENUM_KW
                | SyntaxKind::TRAIT_KW
                | SyntaxKind::IMPL_KW
                | SyntaxKind::MOD_KW
                | SyntaxKind::USE_KW
        ) {
            non_code_head_stack.push((brace_stack.len(), paren_stack.len(), brack_stack.len()));
        } else if kind == SyntaxKind::SEMICOLON {
            while match_head_stack.last().is_some_and(|e| {
                e.0 == brace_stack.len() && e.1 == paren_stack.len() && e.2 == brack_stack.len()
            }) {
                match_head_stack.pop();
            }
            while non_code_head_stack.last().is_some_and(|e| {
                e.0 == brace_stack.len() && e.1 == paren_stack.len() && e.2 == brack_stack.len()
            }) {
                non_code_head_stack.pop();
            }
            while angle_stack.last().is_some_and(|e| {
                e.1 == brace_stack.len() && e.2 == paren_stack.len() && e.3 == brack_stack.len()
            }) {
                angle_stack.pop();
            }
        }

        // Flush any completed `if ... { ... } else { ... }` chain once a non-`else` token arrives.
        if let Some((root_if, chained, close_re, jbd, jpd, jkd)) = just_closed_if.take() {
            if kind == SyntaxKind::ELSE_KW
                && jbd == brace_stack.len()
                && jpd == paren_stack.len()
                && jkd == brack_stack.len()
            {
                else_pending = Some((root_if, jbd, jpd, jkd));
            } else if chained {
                let (sl, _) = line_idx.line_col(root_if);
                let (el, _) = line_idx.line_col(close_re);
                if el > sl {
                    out.push(FoldingSpan {
                        start_byte: root_if,
                        end_byte: close_re,
                        kind: None,
                    });
                }
            }
        }

        // Track multi-line `fn` item headers (`fn foo(\n...\n) {\n...\n}`) and `if ... else` chains.
        if kind == SyntaxKind::FN_KW {
            fn_head_stack.push((
                rs,
                false,
                brace_stack.len(),
                paren_stack.len(),
                brack_stack.len(),
            ));
        } else if (prev_sig_kind == SyntaxKind::FN_KW && kind == SyntaxKind::L_PAREN)
            || matches!(
                kind,
                SyntaxKind::SEMICOLON | SyntaxKind::COMMA | SyntaxKind::EQ
            )
        {
            while fn_head_stack.last().is_some_and(|e| {
                e.2 == brace_stack.len() && e.3 == paren_stack.len() && e.4 == brack_stack.len()
            }) {
                fn_head_stack.pop();
            }
        }
        if kind == SyntaxKind::IF_KW {
            if let Some((root_if, ebd, epd, ekd)) = else_pending
                && ebd == brace_stack.len()
                && epd == paren_stack.len()
                && ekd == brack_stack.len()
            {
                else_pending = None;
                if_head_stack.push((
                    root_if,
                    true,
                    brace_stack.len(),
                    paren_stack.len(),
                    brack_stack.len(),
                ));
            } else {
                if_head_stack.push((
                    rs,
                    false,
                    brace_stack.len(),
                    paren_stack.len(),
                    brack_stack.len(),
                ));
            }
        } else if is_fat_arrow || kind == SyntaxKind::SEMICOLON {
            // Cancel `match` guard `if` heads (`Pat if cond => { ... }`).
            while if_head_stack.last().is_some_and(|e| {
                e.2 == brace_stack.len() && e.3 == paren_stack.len() && e.4 == brack_stack.len()
            }) {
                if_head_stack.pop();
            }
        }

        // Delimiter folding (`{ ... }`, `( ... )`, `[ ... ]`, `< ... >`) spanning multiple lines.
        match kind {
            SyntaxKind::L_ANGLE => {
                if matches!(
                    prev_sig_kind,
                    SyntaxKind::IDENT
                        | SyntaxKind::COLON2
                        | SyntaxKind::FN_KW
                        | SyntaxKind::STRUCT_KW
                        | SyntaxKind::ENUM_KW
                        | SyntaxKind::TRAIT_KW
                        | SyntaxKind::TYPE_KW
                        | SyntaxKind::IMPL_KW
                        | SyntaxKind::SELF_TYPE_KW
                ) {
                    angle_stack.push((rs, brace_stack.len(), paren_stack.len(), brack_stack.len()));
                }
            }
            SyntaxKind::R_ANGLE => {
                if let Some(&(open, bd, pd, kd)) = angle_stack.last()
                    && bd == brace_stack.len()
                    && pd == paren_stack.len()
                    && kd == brack_stack.len()
                {
                    angle_stack.pop();
                    let (sl, _) = line_idx.line_col(open);
                    let (el, _) = line_idx.line_col(re);
                    if el > sl {
                        out.push(FoldingSpan {
                            start_byte: open,
                            end_byte: re,
                            kind: None,
                        });
                    }
                }
            }
            SyntaxKind::L_CURLY => {
                let bd = brace_stack.len();
                let pd = paren_stack.len();
                let kd = brack_stack.len();
                let owner = if let Some((root_if, ebd, epd, ekd)) = else_pending
                    && ebd == bd
                    && epd == pd
                    && ekd == kd
                {
                    else_pending = None;
                    BraceOwner::IfBranch {
                        root_if,
                        chained: true,
                    }
                } else if let Some(&(root_if, chained, ibd, ipd, ikd)) = if_head_stack.last()
                    && ibd == bd
                    && ipd == pd
                    && ikd == kd
                {
                    if_head_stack.pop();
                    BraceOwner::IfBranch { root_if, chained }
                } else if let Some(&(fn_start, has_multiline_ret_type, fbd, fpd, fkd)) =
                    fn_head_stack.last()
                    && fbd == bd
                    && fpd == pd
                    && fkd == kd
                {
                    fn_head_stack.pop();
                    BraceOwner::FnBody {
                        fn_start,
                        has_multiline_ret_type,
                    }
                } else if match_head_stack
                    .last()
                    .is_some_and(|&(mbd, mpd, mkd)| mbd == bd && mpd == pd && mkd == kd)
                {
                    match_head_stack.pop();
                    BraceOwner::MatchBody
                } else if non_code_head_stack
                    .last()
                    .is_some_and(|&(nbd, npd, nkd)| nbd == bd && npd == pd && nkd == kd)
                {
                    non_code_head_stack.pop();
                    BraceOwner::NonCodeBlock
                } else if matches!(prev_sig_kind, SyntaxKind::BANG | SyntaxKind::IDENT) {
                    // Macro block `foo! { ... }` or struct literal `S { ... }`.
                    BraceOwner::NonCodeBlock
                } else {
                    BraceOwner::CodeBlock
                };
                brace_stack.push(BraceFrame {
                    open_byte: rs,
                    owner,
                    last_stmt_start: None,
                    match_arm_rhs_pending: false,
                    match_arm_rhs: None,
                });
            }
            SyntaxKind::R_CURLY => {
                if let Some(frame) = brace_stack.pop() {
                    let cur_bd = brace_stack.len();
                    while let_stack.last().is_some_and(|e| e.1 > cur_bd) {
                        let_stack.pop();
                    }
                    while where_stack.last().is_some_and(|e| e.1 > cur_bd) {
                        where_stack.pop();
                    }
                    while fn_head_stack.last().is_some_and(|e| e.2 > cur_bd) {
                        fn_head_stack.pop();
                    }
                    while ret_type_stack.last().is_some_and(|e| e.1 > cur_bd) {
                        ret_type_stack.pop();
                    }
                    while if_head_stack.last().is_some_and(|e| e.2 > cur_bd) {
                        if_head_stack.pop();
                    }
                    while match_head_stack.last().is_some_and(|e| e.0 > cur_bd) {
                        match_head_stack.pop();
                    }
                    while non_code_head_stack.last().is_some_and(|e| e.0 > cur_bd) {
                        non_code_head_stack.pop();
                    }
                    while angle_stack.last().is_some_and(|e| e.1 > cur_bd) {
                        angle_stack.pop();
                    }

                    // Flush any final non-comma-terminated match arm RHS before closing `match`.
                    if frame.owner == BraceOwner::MatchBody
                        && let Some((arm_s, first_k)) = frame.match_arm_rhs
                        && !matches!(
                            first_k,
                            SyntaxKind::L_CURLY | SyntaxKind::L_BRACK | SyntaxKind::L_PAREN
                        )
                    {
                        let end_b = prev_sig_end.max(arm_s);
                        let (asl, _) = line_idx.line_col(arm_s);
                        let (ael, _) = line_idx.line_col(end_b.saturating_sub(1).max(arm_s));
                        if ael > asl && end_b > arm_s {
                            out.push(FoldingSpan {
                                start_byte: arm_s,
                                end_byte: end_b,
                                kind: None,
                            });
                        }
                    }

                    // Emit multi-line tail expression fold (`tailexpr`) for code blocks whose
                    // final expression has no trailing `;` or `,`.
                    if matches!(
                        frame.owner,
                        BraceOwner::CodeBlock
                            | BraceOwner::FnBody { .. }
                            | BraceOwner::IfBranch { .. }
                    ) && !matches!(
                        prev_sig_kind,
                        SyntaxKind::SEMICOLON | SyntaxKind::COMMA | SyntaxKind::L_CURLY
                    ) && let Some(ts) = frame.last_stmt_start
                    {
                        let end_b = prev_sig_end.max(ts);
                        let (tsl, _) = line_idx.line_col(ts);
                        let (tel, _) = line_idx.line_col(end_b.saturating_sub(1).max(ts));
                        if tel > tsl && end_b > ts && ts > frame.open_byte {
                            out.push(FoldingSpan {
                                start_byte: ts,
                                end_byte: end_b,
                                kind: None,
                            });
                        }
                    }

                    let (sl, _) = line_idx.line_col(frame.open_byte);
                    let (el, _) = line_idx.line_col(re);
                    if el > sl {
                        out.push(FoldingSpan {
                            start_byte: frame.open_byte,
                            end_byte: re,
                            kind: None,
                        });
                    }
                    match frame.owner {
                        BraceOwner::FnBody {
                            fn_start,
                            has_multiline_ret_type,
                        } => {
                            let (fsl, _) = line_idx.line_col(fn_start);
                            if !has_multiline_ret_type && fsl < sl && el > fsl {
                                out.push(FoldingSpan {
                                    start_byte: fn_start,
                                    end_byte: re,
                                    kind: None,
                                });
                            }
                        }
                        BraceOwner::IfBranch { root_if, chained } => {
                            just_closed_if = Some((
                                root_if,
                                chained,
                                re,
                                cur_bd,
                                paren_stack.len(),
                                brack_stack.len(),
                            ));
                        }
                        BraceOwner::CodeBlock
                        | BraceOwner::NonCodeBlock
                        | BraceOwner::MatchBody => {}
                    }
                }
            }
            SyntaxKind::L_PAREN => paren_stack.push(rs),
            SyntaxKind::R_PAREN => {
                if let Some(open) = paren_stack.pop() {
                    let cur_pd = paren_stack.len();
                    while fn_head_stack
                        .last()
                        .is_some_and(|e| e.2 == brace_stack.len() && e.3 > cur_pd)
                    {
                        fn_head_stack.pop();
                    }
                    while angle_stack
                        .last()
                        .is_some_and(|e| e.1 == brace_stack.len() && e.2 > cur_pd)
                    {
                        angle_stack.pop();
                    }
                    let (sl, _) = line_idx.line_col(open);
                    let (el, _) = line_idx.line_col(re);
                    if el > sl {
                        out.push(FoldingSpan {
                            start_byte: open,
                            end_byte: re,
                            kind: None,
                        });
                    }
                }
            }
            SyntaxKind::L_BRACK => brack_stack.push(rs),
            SyntaxKind::R_BRACK => {
                if let Some(open) = brack_stack.pop() {
                    let cur_kd = brack_stack.len();
                    while fn_head_stack
                        .last()
                        .is_some_and(|e| e.2 == brace_stack.len() && e.4 > cur_kd)
                    {
                        fn_head_stack.pop();
                    }
                    while angle_stack
                        .last()
                        .is_some_and(|e| e.1 == brace_stack.len() && e.3 > cur_kd)
                    {
                        angle_stack.pop();
                    }
                    let (sl, _) = line_idx.line_col(open);
                    let (el, _) = line_idx.line_col(re);
                    if el > sl {
                        out.push(FoldingSpan {
                            start_byte: open,
                            end_byte: re,
                            kind: None,
                        });
                    }
                }
            }
            _ => {}
        }
        prev_sig_kind = kind;
        prev_sig_start = rs;
        prev_sig_end = re;
    }

    if let Some((root_if, true, close_re, _, _, _)) = just_closed_if {
        let (sl, _) = line_idx.line_col(root_if);
        let (el, _) = line_idx.line_col(close_re);
        if el > sl {
            out.push(FoldingSpan {
                start_byte: root_if,
                end_byte: close_re,
                kind: None,
            });
        }
    }

    mod_group.flush(&mut out, None);
    const_group.flush(&mut out, None);
    static_group.flush(&mut out, None);
    use_group.flush(&mut out, Some("imports"));
    flush_comments(
        &mut out,
        &mut comment_start,
        &mut comment_end,
        comment_start_line,
        comment_last_line,
    );
    flush_attrs(
        &mut out,
        &mut attr_group_start,
        &mut attr_group_end,
        attr_group_start_line,
        attr_group_last_line,
    );
    flush_chain(&mut out, &mut chain_start, &mut chain_end, &mut chain_dots);

    rsym_store::sort_unstable_by_cmp(&mut out, |a, b| {
        (a.start_byte, a.end_byte).cmp(&(b.start_byte, b.end_byte))
    });
    out.dedup_by_key(|f| (f.start_byte, f.end_byte, f.kind));
    out
}
