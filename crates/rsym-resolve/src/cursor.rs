//! On-demand single-file cursor analyzer built on the shared ephemeral `SyntaxTree`.
//!
//! Classifies what syntactic construct the cursor points at (`use` path, qualified path,
//! method call, field access, struct record field, or definition name) plus enclosing
//! `Self` type and function name. Local type inference lives strictly in Tier 2 (`tier2/`).

use rsym_parser::SyntaxKind;

use crate::sig::{TypeExpr, parse_impl_header, strip_raw_ident};
use crate::syntax_tree::{Child, SyntaxTree, is_ident_like};

/// What syntactic construct the cursor is pointing at.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CursorTarget {
    UsePath {
        segments: Vec<String>,
        is_global: bool,
    },
    Path {
        segments: Vec<String>,
        is_global: bool,
    },
    /// Macro invocation path (`debug!(...)`, `dep_log::debug!(...)`) resolved in macro namespace.
    MacroCall {
        segments: Vec<String>,
        is_global: bool,
    },
    MethodCall {
        receiver_expr: String,
        method_name: String,
    },
    FieldAccess {
        receiver_expr: String,
        field_name: String,
    },
    /// Field name inside a struct literal (`MyStruct { value: 42 }`) or pattern (`MyStruct { value }`).
    RecordField {
        struct_path: Vec<String>,
        is_global: bool,
        field_name: String,
    },
    DefName {
        byte_start: u32,
        name: String,
    },
}

/// Complete cursor analysis output for a single `(source_text, byte_offset)`.
#[derive(Clone, Debug, Default)]
pub struct CursorAnalysis {
    pub target: Option<CursorTarget>,
    pub ident_at_cursor: Option<String>,
    /// Exact UTF-8 byte span `[start, end)` of the syntactic token under the cursor.
    pub cursor_span: Option<(u32, u32)>,
    /// Type of `self` derived from the innermost enclosing `impl` or `trait`.
    pub self_type: Option<TypeExpr>,
    pub enclosing_fn_name: Option<String>,
}

#[inline]
fn is_def_item_kind(kind: SyntaxKind) -> bool {
    matches!(
        kind,
        SyntaxKind::FN
            | SyntaxKind::STRUCT
            | SyntaxKind::ENUM
            | SyntaxKind::UNION
            | SyntaxKind::TRAIT
            | SyntaxKind::TYPE_ALIAS
            | SyntaxKind::CONST
            | SyntaxKind::STATIC
            | SyntaxKind::MODULE
            | SyntaxKind::MACRO_RULES
            | SyntaxKind::MACRO_DEF
            | SyntaxKind::RECORD_FIELD
            | SyntaxKind::VARIANT
    )
}

/// Analyze the syntactic target at `byte_offset` in `src`.
pub fn analyze_cursor(src: &str, byte_offset: u32) -> CursorAnalysis {
    let tree = SyntaxTree::build_for_offset(src, byte_offset);
    analyze_cursor_in_tree(&tree, src, byte_offset)
}

/// Analyze the syntactic target at `byte_offset` reusing an already-built `SyntaxTree`.
pub(crate) fn analyze_cursor_in_tree(
    tree: &SyntaxTree,
    src: &str,
    byte_offset: u32,
) -> CursorAnalysis {
    let Some(mut tok_id) = tree.find_token_at(byte_offset) else {
        return CursorAnalysis::default();
    };
    // Support right-boundary cursor on numeric tuple field names (`Foo { 0|: 0 }`).
    if tree.tokens[tok_id as usize].kind == SyntaxKind::COLON
        && tok_id > 0
        && tree.tokens[tok_id as usize - 1].byte_end == byte_offset
        && tree.tokens[tok_id as usize - 1].kind == SyntaxKind::INT_NUMBER
    {
        tok_id -= 1;
    }
    let tok = tree.tokens[tok_id as usize];
    let ident_at_cursor = if is_ident_like(tok.kind) {
        Some(tree.tok_text(src, tok_id).to_owned())
    } else {
        None
    };

    let ancestors = tree.ancestors(tok.parent);
    let self_type = extract_enclosing_self_type(tree, src, &ancestors);
    let enclosing_fn_name = ancestors
        .iter()
        .copied()
        .find(|&a| tree.nodes[a as usize].kind == SyntaxKind::FN)
        .and_then(|fn_node| {
            tree.find_child(fn_node, SyntaxKind::NAME)
                .map(|n| strip_raw_ident(tree.node_text(src, n).trim()).to_owned())
        });
    let target = classify_cursor_target(tree, src, tok_id, &ancestors);

    CursorAnalysis {
        target,
        ident_at_cursor,
        cursor_span: Some((tok.byte_start, tok.byte_end)),
        self_type,
        enclosing_fn_name,
    }
}

/// O(token-length) zero-allocation byte span of the identifier, tuple field index, or `?`
/// operator under `byte_offset`. Used to populate LSP `LocationLink::originSelectionRange`.
pub fn token_byte_span_at(src: &str, byte_offset: u32) -> Option<(u32, u32)> {
    if src.is_empty() {
        return None;
    }
    let mut off = (byte_offset as usize).min(src.len());
    while off > 0 && !src.is_char_boundary(off) {
        off -= 1;
    }
    let is_word = |c: char| c.is_alphanumeric() || c == '_';

    // Check char at `off` first; if on boundary (e.g. end of ident), step back one char.
    let probe = if let Some(ch) = src[off..].chars().next()
        && (is_word(ch) || ch == '?')
    {
        off
    } else if off > 0
        && let Some((idx, ch)) = src[..off].char_indices().next_back()
        && (is_word(ch) || ch == '?')
    {
        idx
    } else {
        return None;
    };

    let ch = src[probe..].chars().next()?;
    if ch == '?' {
        return Some((probe as u32, (probe + 1) as u32));
    }
    let mut start = probe;
    for (idx, c) in src[..probe].char_indices().rev() {
        if is_word(c) {
            start = idx;
        } else {
            break;
        }
    }
    if start >= 2 && src.as_bytes()[start - 2..start] == *b"r#" {
        start -= 2;
    }
    let mut end = probe;
    for (rel, c) in src[probe..].char_indices() {
        if is_word(c) {
            end = probe + rel + c.len_utf8();
        } else {
            break;
        }
    }
    // Raw identifier `r#ident`: if cursor landed on the leading `r`, extend through `#ident`
    // (never into raw string literals `r#"..."#` or `r##"..."##`).
    if &src[start..end] == "r"
        && let Some(after_hash) = src[end..].strip_prefix('#')
        && after_hash.chars().next().is_some_and(is_word)
    {
        let mut ext = end + 1;
        for (rel, c) in after_hash.char_indices() {
            if is_word(c) {
                ext = end + 1 + rel + c.len_utf8();
            } else {
                break;
            }
        }
        end = ext;
    }
    (end > start).then_some((start as u32, end as u32))
}

/// If `byte_offset` lies on the shorthand field/binding identifier inside `Point { x }`
/// (`RECORD_EXPR_FIELD` without `:`) or `let Point { x, y: yy } = p` (`RECORD_PAT_FIELD`
/// without `:`), return `(struct_path, is_global, field_name)` so goto-definition and
/// document-highlight can expose BOTH the local binding AND the struct field identity.
pub(crate) fn shorthand_record_field_at(
    tree: &SyntaxTree,
    src: &str,
    byte_offset: u32,
) -> Option<(Vec<String>, bool, String)> {
    let tid = tree.find_token_at(byte_offset)?;
    let tok = tree.tokens[tid as usize];
    if tok.kind != SyntaxKind::IDENT {
        return None;
    }
    let ancestors = tree.ancestors(tok.parent);
    let rf_pos = ancestors.iter().position(|&a| {
        matches!(
            tree.nodes[a as usize].kind,
            SyntaxKind::RECORD_EXPR_FIELD | SyntaxKind::RECORD_PAT_FIELD
        )
    })?;
    let rf_node = ancestors[rf_pos];
    let has_colon = tree.nodes[rf_node as usize].children.iter().any(
        |ch| matches!(*ch, Child::Tok(t) if tree.tokens[t as usize].kind == SyntaxKind::COLON),
    );
    if has_colon {
        return None;
    }
    // Ensure cursor is directly on the shorthand binding/expr itself, not nested inside another expr/pat.
    let rf_kind = tree.nodes[rf_node as usize].kind;
    let is_direct = if rf_kind == SyntaxKind::RECORD_PAT_FIELD {
        rf_pos == 2
            && tree.nodes[ancestors[0] as usize].kind == SyntaxKind::NAME
            && tree.nodes[ancestors[1] as usize].kind == SyntaxKind::IDENT_PAT
    } else {
        rf_pos == 4
            && tree.nodes[ancestors[0] as usize].kind == SyntaxKind::NAME_REF
            && tree.nodes[ancestors[1] as usize].kind == SyntaxKind::PATH_SEGMENT
            && tree.nodes[ancestors[2] as usize].kind == SyntaxKind::PATH
            && tree.nodes[ancestors[3] as usize].kind == SyntaxKind::PATH_EXPR
    };
    if !is_direct {
        return None;
    }
    let rec_node = ancestors[rf_pos + 1..].iter().copied().find(|&a| {
        matches!(
            tree.nodes[a as usize].kind,
            SyntaxKind::RECORD_EXPR | SyntaxKind::RECORD_PAT
        )
    })?;
    let path_node = tree.find_child(rec_node, SyntaxKind::PATH)?;
    let (struct_path, is_global) = extract_path_segments(tree, src, path_node);
    if struct_path.is_empty() {
        return None;
    }
    let field_name = tree.tok_text(src, tid).to_owned();
    Some((struct_path, is_global, field_name))
}

fn extract_enclosing_self_type(
    tree: &SyntaxTree,
    src: &str,
    ancestors: &[u32],
) -> Option<TypeExpr> {
    for &anc in ancestors {
        let kind = tree.nodes[anc as usize].kind;
        if kind == SyntaxKind::IMPL {
            let start = tree.nodes[anc as usize].byte_start as usize;
            let end = tree
                .find_child(anc, SyntaxKind::ASSOC_ITEM_LIST)
                .map(|b| tree.nodes[b as usize].byte_start as usize)
                .unwrap_or(tree.nodes[anc as usize].byte_end as usize);
            let impl_hdr = src
                .get(start.min(src.len())..end.min(src.len()))
                .unwrap_or("");
            let hdr = parse_impl_header(impl_hdr);
            if !hdr.self_type_path.is_empty() {
                return Some(TypeExpr::from_path(
                    hdr.self_type_path,
                    hdr.self_type_is_global,
                ));
            }
            return None;
        } else if kind == SyntaxKind::TRAIT {
            if let Some(name_node) = tree.find_child(anc, SyntaxKind::NAME) {
                let tname = strip_raw_ident(tree.node_text(src, name_node).trim());
                if !tname.is_empty() {
                    return Some(TypeExpr::simple(tname));
                }
            }
            return None;
        }
    }
    None
}

// ============================================================================
// Target Classification
// ============================================================================

fn classify_cursor_target(
    tree: &SyntaxTree,
    src: &str,
    tok_id: u32,
    ancestors: &[u32],
) -> Option<CursorTarget> {
    let tok = tree.tokens[tok_id as usize];
    // Tuple field index (`pair.0`, `tup.1`, `Foo { 0: 0 }`): accept `INT_NUMBER` strictly inside
    // `FIELD_EXPR -> NAME_REF` or `RECORD_EXPR_FIELD / RECORD_PAT_FIELD -> NAME_REF`.
    if tok.kind == SyntaxKind::INT_NUMBER
        && let Some(&nr_node) = ancestors.first()
        && tree.nodes[nr_node as usize].kind == SyntaxKind::NAME_REF
        && let Some(&parent_node) = ancestors.get(1)
    {
        let pk = tree.nodes[parent_node as usize].kind;
        if pk == SyntaxKind::FIELD_EXPR
            && let Some(recv_node) = tree.first_non_attr_child(parent_node)
        {
            let receiver_expr = tree.node_text(src, recv_node).trim().to_owned();
            return Some(CursorTarget::FieldAccess {
                receiver_expr,
                field_name: tree.tok_text(src, tok_id).to_owned(),
            });
        }
        if matches!(
            pk,
            SyntaxKind::RECORD_EXPR_FIELD | SyntaxKind::RECORD_PAT_FIELD
        ) && let Some(&rec_node) = ancestors.iter().find(|&&a| {
            matches!(
                tree.nodes[a as usize].kind,
                SyntaxKind::RECORD_EXPR | SyntaxKind::RECORD_PAT
            )
        }) && let Some(path_node) = tree.find_child(rec_node, SyntaxKind::PATH)
        {
            let (struct_path, is_global) = extract_path_segments(tree, src, path_node);
            if !struct_path.is_empty() {
                return Some(CursorTarget::RecordField {
                    struct_path,
                    is_global,
                    field_name: tree.tok_text(src, tok_id).to_owned(),
                });
            }
        }
    }
    if !is_ident_like(tok.kind) {
        return None;
    }
    let tok_str = tree.tok_text(src, tok_id);

    // 1. Inside a `use` tree (handles arbitrary nested braces `use a::{b::{C, D as E}, self};`).
    if ancestors
        .iter()
        .any(|&a| tree.nodes[a as usize].kind == SyntaxKind::USE_TREE)
        && let Some((segments, is_global)) = extract_use_cursor_path(tree, src, ancestors)
    {
        return Some(CursorTarget::UsePath {
            segments,
            is_global,
        });
    }

    // 2. Inside `extern crate foo as bar;` (excluding outer `#[macro_use(...)]` attributes).
    if !ancestors
        .iter()
        .any(|&a| tree.nodes[a as usize].kind == SyntaxKind::ATTR)
        && let Some(&ec_node) = ancestors
            .iter()
            .find(|&&a| tree.nodes[a as usize].kind == SyntaxKind::EXTERN_CRATE)
        && let Some(nr) = tree.find_child(ec_node, SyntaxKind::NAME_REF)
    {
        let name = strip_raw_ident(tree.node_text(src, nr).trim()).to_owned();
        if !name.is_empty() {
            return Some(CursorTarget::UsePath {
                segments: vec![name],
                is_global: true,
            });
        }
    }

    // 3. Direct definition `NAME` (`fn foo`, `struct Bar`, `field: T`, `Variant`, `mod sub`).
    if let Some(&name_node) = ancestors.first()
        && tree.nodes[name_node as usize].kind == SyntaxKind::NAME
        && let Some(&parent_node) = ancestors.get(1)
        && is_def_item_kind(tree.nodes[parent_node as usize].kind)
    {
        return Some(CursorTarget::DefName {
            byte_start: tok.byte_start,
            name: tok_str.to_owned(),
        });
    }

    // 4. `METHOD_CALL_EXPR` -> cursor directly on the method's `NAME_REF`.
    if let Some(&nr_node) = ancestors.first()
        && tree.nodes[nr_node as usize].kind == SyntaxKind::NAME_REF
        && let Some(&mc_node) = ancestors.get(1)
        && tree.nodes[mc_node as usize].kind == SyntaxKind::METHOD_CALL_EXPR
        && let Some(recv_node) = tree.first_non_attr_child(mc_node)
    {
        let receiver_expr = tree.node_text(src, recv_node).trim().to_owned();
        return Some(CursorTarget::MethodCall {
            receiver_expr,
            method_name: tok_str.to_owned(),
        });
    }

    // 5. `FIELD_EXPR` -> cursor directly on the field's `NAME_REF`.
    if let Some(&nr_node) = ancestors.first()
        && tree.nodes[nr_node as usize].kind == SyntaxKind::NAME_REF
        && let Some(&fe_node) = ancestors.get(1)
        && tree.nodes[fe_node as usize].kind == SyntaxKind::FIELD_EXPR
        && let Some(recv_node) = tree.first_non_attr_child(fe_node)
    {
        let receiver_expr = tree.node_text(src, recv_node).trim().to_owned();
        return Some(CursorTarget::FieldAccess {
            receiver_expr,
            field_name: tok_str.to_owned(),
        });
    }

    // 6. Struct literal field `MyStruct { value: 42 }` or struct pattern `MyStruct { value }`.
    if let Some(&nr_node) = ancestors.first()
        && tree.nodes[nr_node as usize].kind == SyntaxKind::NAME_REF
        && let Some(&rf_node) = ancestors.get(1)
        && matches!(
            tree.nodes[rf_node as usize].kind,
            SyntaxKind::RECORD_EXPR_FIELD | SyntaxKind::RECORD_PAT_FIELD
        )
        && let Some(&rec_node) = ancestors.iter().find(|&&a| {
            matches!(
                tree.nodes[a as usize].kind,
                SyntaxKind::RECORD_EXPR | SyntaxKind::RECORD_PAT
            )
        })
        && let Some(path_node) = tree.find_child(rec_node, SyntaxKind::PATH)
    {
        let (struct_path, is_global) = extract_path_segments(tree, src, path_node);
        if !struct_path.is_empty() {
            return Some(CursorTarget::RecordField {
                struct_path,
                is_global,
                field_name: tok_str.to_owned(),
            });
        }
    }

    // 6b. Associated type binding in generic args (`Iterator<Item = u8>`,
    //     `<() as Iterator<Item = ()>>::Item`, `Sub<Item = u8>`): resolve `Item`
    //     as an associated item on the owning trait path instead of walking up to
    //     the outer `PATH_SEGMENT` (`Iterator`).
    if let Some(&nr_node) = ancestors.first()
        && tree.nodes[nr_node as usize].kind == SyntaxKind::NAME_REF
        && let Some(&ata_node) = ancestors.get(1)
        && tree.nodes[ata_node as usize].kind == SyntaxKind::ASSOC_TYPE_ARG
        && let Some(&gal_node) = ancestors.get(2)
        && tree.nodes[gal_node as usize].kind == SyntaxKind::GENERIC_ARG_LIST
        && let Some(&ps_node) = ancestors.get(3)
        && tree.nodes[ps_node as usize].kind == SyntaxKind::PATH_SEGMENT
        && let Some(&path_node) = ancestors.get(4)
        && tree.nodes[path_node as usize].kind == SyntaxKind::PATH
    {
        let (mut segments, is_global) = extract_path_segments(tree, src, path_node);
        if !segments.is_empty() {
            segments.push(tok_str.to_owned());
            return Some(CursorTarget::Path {
                segments,
                is_global,
            });
        }
    }

    // 7. Inside a `PATH_SEGMENT` -> parent `PATH` gives exact prefix up to cursor segment!
    if let Some(ps_pos) = ancestors
        .iter()
        .position(|&a| tree.nodes[a as usize].kind == SyntaxKind::PATH_SEGMENT)
        && let Some(&path_node) = ancestors.get(ps_pos + 1)
        && tree.nodes[path_node as usize].kind == SyntaxKind::PATH
    {
        let (segments, is_global) = extract_path_segments(tree, src, path_node);
        if !segments.is_empty() {
            let is_macro_call = ancestors
                .get(ps_pos + 2)
                .is_some_and(|&a| tree.nodes[a as usize].kind == SyntaxKind::MACRO_CALL);
            if is_macro_call {
                return Some(CursorTarget::MacroCall {
                    segments,
                    is_global,
                });
            }
            return Some(CursorTarget::Path {
                segments,
                is_global,
            });
        }
    }

    // 8. Standalone `NAME_REF` (e.g. shorthand `RECORD_EXPR_FIELD` or macro path).
    if let Some(&nr_node) = ancestors.first()
        && tree.nodes[nr_node as usize].kind == SyntaxKind::NAME_REF
    {
        return Some(CursorTarget::Path {
            segments: vec![tok_str.to_owned()],
            is_global: false,
        });
    }

    // 9. Inside a non-attribute `TOKEN_TREE`:
    //    (a) Macro call inside a `macro_rules!` / `macro` / `MACRO_CALL` body (`tri!(...)`,
    //        `crate::my_mac!(...)`): classify `IDENT` immediately followed by `!` (excluding
    //        `$mac!` metavars and `macro_rules!`) as `CursorTarget::MacroCall`!
    //    (b) Bare identifier argument inside a `MACRO_CALL` `TOKEN_TREE` (`define!(callee)`,
    //        `call!(callee)`): classify as `CursorTarget::Path` for `prepareCallHierarchy`.
    if tok.kind == SyntaxKind::IDENT
        && !ancestors
            .iter()
            .any(|&a| tree.nodes[a as usize].kind == SyntaxKind::ATTR)
        && ancestors
            .iter()
            .any(|&a| tree.nodes[a as usize].kind == SyntaxKind::TOKEN_TREE)
    {
        let prev_k = (0..tok_id as usize)
            .rev()
            .find(|&ti| !tree.tokens[ti].kind.is_trivia())
            .map(|ti| tree.tokens[ti].kind);
        let next_k = ((tok_id as usize + 1)..tree.tokens.len())
            .find(|&ti| !tree.tokens[ti].kind.is_trivia())
            .map(|ti| tree.tokens[ti].kind);
        if next_k == Some(SyntaxKind::BANG)
            && prev_k != Some(SyntaxKind::DOLLAR)
            && tok_str != "macro_rules"
        {
            // Reconstruct optional `::`-qualified prefix (`foo::bar!`, `::a::b!`).
            let mut rev_segs = vec![tok_str.to_owned()];
            let mut is_global = false;
            let mut cur = tok_id as usize;
            loop {
                let mut colon_count = 0usize;
                let mut j = cur;
                while j > 0 {
                    j -= 1;
                    let tk = tree.tokens[j].kind;
                    if tk.is_trivia() {
                        continue;
                    }
                    if tk == SyntaxKind::COLON2 {
                        colon_count = 2;
                        cur = j;
                        break;
                    } else if tk == SyntaxKind::COLON {
                        colon_count += 1;
                        cur = j;
                        if colon_count == 2 {
                            break;
                        }
                    } else {
                        break;
                    }
                }
                if colon_count < 2 {
                    break;
                }
                let prev_ident = (0..cur).rev().find(|&ti| !tree.tokens[ti].kind.is_trivia());
                if let Some(pi) = prev_ident
                    && is_ident_like(tree.tokens[pi].kind)
                {
                    rev_segs.push(tree.tok_text(src, pi as u32).to_owned());
                    cur = pi;
                } else {
                    is_global = true;
                    break;
                }
            }
            rev_segs.reverse();
            return Some(CursorTarget::MacroCall {
                segments: rev_segs,
                is_global,
            });
        }
        if !ancestors.iter().any(|&a| {
            matches!(
                tree.nodes[a as usize].kind,
                SyntaxKind::MACRO_RULES | SyntaxKind::MACRO_DEF
            )
        }) && ancestors
            .iter()
            .any(|&a| tree.nodes[a as usize].kind == SyntaxKind::MACRO_CALL)
            && !matches!(
                prev_k,
                Some(SyntaxKind::DOT | SyntaxKind::COLON | SyntaxKind::COLON2 | SyntaxKind::DOLLAR)
            )
            && !matches!(
                next_k,
                Some(SyntaxKind::COLON2 | SyntaxKind::COLON | SyntaxKind::BANG)
            )
        {
            return Some(CursorTarget::Path {
                segments: vec![tok_str.to_owned()],
                is_global: false,
            });
        }
    }

    None
}

/// Reconstruct the full qualified path inside nested `use` trees such as
/// `use crate::foo::{bar::{Baz, Qux as Q}, self};`.
fn extract_use_cursor_path(
    tree: &SyntaxTree,
    src: &str,
    ancestors: &[u32],
) -> Option<(Vec<String>, bool)> {
    let mut use_trees: Vec<u32> = ancestors
        .iter()
        .copied()
        .filter(|&a| tree.nodes[a as usize].kind == SyntaxKind::USE_TREE)
        .collect();
    use_trees.reverse();
    if use_trees.is_empty() {
        return None;
    }

    let mut full_segments: Vec<String> = Vec::new();
    let mut is_global = false;

    for (idx, &ut) in use_trees[..use_trees.len() - 1].iter().enumerate() {
        if idx == 0 && use_tree_has_leading_colon2(tree, ut) {
            is_global = true;
        }
        if let Some(path_node) = tree.find_child(ut, SyntaxKind::PATH) {
            let (segs, p_global) = extract_path_segments(tree, src, path_node);
            if idx == 0 && p_global {
                is_global = true;
            }
            full_segments.extend(segs);
        }
    }

    let inner_ut = *use_trees.last().unwrap();
    if use_trees.len() == 1 && use_tree_has_leading_colon2(tree, inner_ut) {
        is_global = true;
    }

    let in_rename = ancestors
        .iter()
        .any(|&a| tree.nodes[a as usize].kind == SyntaxKind::RENAME);
    if in_rename {
        if let Some(path_node) = tree.find_child(inner_ut, SyntaxKind::PATH) {
            let (segs, p_global) = extract_path_segments(tree, src, path_node);
            if use_trees.len() == 1 && p_global {
                is_global = true;
            }
            full_segments.extend(segs);
        }
    } else if let Some(ps_pos) = ancestors
        .iter()
        .position(|&a| tree.nodes[a as usize].kind == SyntaxKind::PATH_SEGMENT)
        && let Some(&cursor_path) = ancestors.get(ps_pos + 1)
        && tree.nodes[cursor_path as usize].kind == SyntaxKind::PATH
    {
        let (segs, p_global) = extract_path_segments(tree, src, cursor_path);
        if use_trees.len() == 1 && p_global {
            is_global = true;
        }
        full_segments.extend(segs);
    } else if let Some(path_node) = tree.find_child(inner_ut, SyntaxKind::PATH) {
        let (segs, p_global) = extract_path_segments(tree, src, path_node);
        if use_trees.len() == 1 && p_global {
            is_global = true;
        }
        full_segments.extend(segs);
    }

    if full_segments.len() >= 2 && full_segments.last().map(String::as_str) == Some("self") {
        full_segments.pop();
    }

    if full_segments.is_empty() {
        None
    } else {
        Some((full_segments, is_global))
    }
}

fn use_tree_has_leading_colon2(tree: &SyntaxTree, ut_node: u32) -> bool {
    tree.first_token_in(ut_node)
        .is_some_and(|t| tree.tokens[t as usize].kind == SyntaxKind::COLON2)
}

/// Extract `(segments, is_global)` from a left-recursive `PATH` node.
/// Supports `<A as Trait>::Assoc` `TYPE_ANCHOR` prefixes cleanly.
pub(crate) fn extract_path_segments(
    tree: &SyntaxTree,
    src: &str,
    path_node: u32,
) -> (Vec<String>, bool) {
    let mut segments = Vec::new();
    let mut is_global = false;
    collect_path_segments(tree, src, path_node, &mut segments, &mut is_global);
    (segments, is_global)
}

fn collect_path_segments(
    tree: &SyntaxTree,
    src: &str,
    path_node: u32,
    out: &mut Vec<String>,
    is_global: &mut bool,
) {
    let mut qual_path = None;
    let mut seg_node = None;

    for cid in tree.child_nodes(path_node) {
        match tree.nodes[cid as usize].kind {
            SyntaxKind::PATH => qual_path = Some(cid),
            SyntaxKind::PATH_SEGMENT => seg_node = Some(cid),
            _ => {}
        }
    }

    if let Some(qp) = qual_path {
        collect_path_segments(tree, src, qp, out, is_global);
    }

    if let Some(sn) = seg_node {
        if qual_path.is_none()
            && let Some(first_tok) = tree.first_token_in(sn)
            && tree.tokens[first_tok as usize].kind == SyntaxKind::COLON2
        {
            *is_global = true;
        }

        if let Some(anchor) = tree.find_child(sn, SyntaxKind::TYPE_ANCHOR) {
            let mut path_types: Vec<u32> = tree
                .child_nodes(anchor)
                .filter(|&c| tree.nodes[c as usize].kind == SyntaxKind::PATH_TYPE)
                .collect();
            if let Some(chosen_pt) = path_types.pop()
                && let Some(inner_path) = tree.find_child(chosen_pt, SyntaxKind::PATH)
            {
                collect_path_segments(tree, src, inner_path, out, is_global);
                return;
            }
            if let Some(tt) = tree.find_child(anchor, SyntaxKind::TUPLE_TYPE)
                && tree.node_text(src, tt).trim() == "()"
            {
                out.push("()".to_owned());
                return;
            }
            // Handle `<&str>::deserialize`, `<&[u8]>::len`, `<[u8]>::len`, `<&Foo>::bar`
            // when `TYPE_ANCHOR` has no `as Trait` path type.
            if let Some(rt) = tree.find_child(anchor, SyntaxKind::REF_TYPE) {
                if let Some(pt) = tree.find_child(rt, SyntaxKind::PATH_TYPE)
                    && let Some(inner_path) = tree.find_child(pt, SyntaxKind::PATH)
                {
                    collect_path_segments(tree, src, inner_path, out, is_global);
                    return;
                }
                if tree.find_child(rt, SyntaxKind::SLICE_TYPE).is_some()
                    || tree.find_child(rt, SyntaxKind::ARRAY_TYPE).is_some()
                {
                    out.push("[slice]".to_owned());
                    return;
                }
            }
            if tree.find_child(anchor, SyntaxKind::SLICE_TYPE).is_some()
                || tree.find_child(anchor, SyntaxKind::ARRAY_TYPE).is_some()
            {
                out.push("[slice]".to_owned());
                return;
            }
            if tree.find_child(anchor, SyntaxKind::PTR_TYPE).is_some() {
                out.push("pointer".to_owned());
                return;
            }
        }

        if let Some(nr) = tree.find_child(sn, SyntaxKind::NAME_REF) {
            let text = strip_raw_ident(tree.node_text(src, nr).trim());
            if !text.is_empty() {
                out.push(text.to_owned());
            }
        } else {
            for &child in &tree.nodes[sn as usize].children {
                if let Child::Tok(tid) = child
                    && is_ident_like(tree.tokens[tid as usize].kind)
                {
                    let text = tree.tok_text(src, tid);
                    if !text.is_empty() {
                        out.push(text.to_owned());
                        break;
                    }
                }
            }
        }
    }
}

/// Parsed `<SelfTy as Trait>::item` fully-qualified UFCS cursor target.
pub(crate) struct QualifiedAsTrait {
    pub self_segs: Vec<String>,
    pub self_is_global: bool,
    pub self_ty_raw: String,
    pub trait_segs: Vec<String>,
    pub trait_first_arg_head: Option<String>,
    pub item_name: String,
}

/// Return the parsed `<SelfTy as Trait>::item` components when `byte_offset` sits on `item`.
pub(crate) fn qualified_as_trait_at(
    tree: &SyntaxTree,
    src: &str,
    byte_offset: u32,
) -> Option<QualifiedAsTrait> {
    let tid = tree.find_token_at(byte_offset)?;
    let tok = tree.tokens[tid as usize];
    if !is_ident_like(tok.kind) {
        return None;
    }
    let item_name = strip_raw_ident(tree.tok_text(src, tid)).to_owned();
    let ancs = tree.ancestors(tok.parent);
    if ancs.len() < 3
        || tree.nodes[ancs[0] as usize].kind != SyntaxKind::NAME_REF
        || tree.nodes[ancs[1] as usize].kind != SyntaxKind::PATH_SEGMENT
        || tree.nodes[ancs[2] as usize].kind != SyntaxKind::PATH
    {
        return None;
    }
    let outer_path = ancs[2];
    let qual_path = tree.find_child(outer_path, SyntaxKind::PATH)?;
    let qual_seg = tree.find_child(qual_path, SyntaxKind::PATH_SEGMENT)?;
    let anchor = tree.find_child(qual_seg, SyntaxKind::TYPE_ANCHOR)?;
    let has_as_kw = tree.nodes[anchor as usize].children.iter().any(|ch| {
        matches!(
            *ch,
            crate::syntax_tree::Child::Tok(kt)
                if tree.tokens[kt as usize].kind == SyntaxKind::AS_KW
        )
    });
    if !has_as_kw {
        return None;
    }
    let child_nodes: Vec<u32> = tree.child_nodes(anchor).collect();
    if child_nodes.len() < 2 {
        return None;
    }
    let self_ty_node = child_nodes[0];
    let trait_ty_node = *child_nodes.last()?;
    if tree.nodes[trait_ty_node as usize].kind != SyntaxKind::PATH_TYPE {
        return None;
    }
    let self_ty_raw = tree.node_text(src, self_ty_node).trim().to_owned();
    let (self_segs, self_is_global) = if tree.nodes[self_ty_node as usize].kind
        == SyntaxKind::PATH_TYPE
        && let Some(self_path) = tree.find_child(self_ty_node, SyntaxKind::PATH)
    {
        extract_path_segments(tree, src, self_path)
    } else {
        (Vec::new(), false)
    };
    let trait_path = tree.find_child(trait_ty_node, SyntaxKind::PATH)?;
    let (trait_segs, _) = extract_path_segments(tree, src, trait_path);
    let trait_first_arg_head = crate::sig::parse_type_expr(tree.node_text(src, trait_ty_node))
        .and_then(|te| {
            te.args.iter().find_map(|a| {
                a.peel_smart_ptr()
                    .head_name()
                    .filter(|h| !h.is_empty() && *h != "_")
                    .map(str::to_owned)
            })
        });
    if self_ty_raw.is_empty() || trait_segs.is_empty() || item_name.is_empty() {
        return None;
    }
    Some(QualifiedAsTrait {
        self_segs,
        self_is_global,
        self_ty_raw,
        trait_segs,
        trait_first_arg_head,
        item_name,
    })
}

/// Return `true` when `byte_offset` lies inside an `ATTR` node (e.g. `#[arg(default_value = "42")]`).
pub(crate) fn is_inside_attr(tree: &SyntaxTree, byte_offset: u32) -> bool {
    let Some(tid) = tree.find_token_at(byte_offset) else {
        return false;
    };
    tree.ancestors(tree.tokens[tid as usize].parent)
        .iter()
        .any(|&a| tree.nodes[a as usize].kind == SyntaxKind::ATTR)
}

/// Return `true` when `byte_offset` sits inside a non-attribute `MACRO_CALL`'s `TOKEN_TREE`.
pub(crate) fn is_inside_macro_token_tree(tree: &SyntaxTree, byte_offset: u32) -> bool {
    let Some(tid) = tree.find_token_at(byte_offset) else {
        return false;
    };
    let ancs = tree.ancestors(tree.tokens[tid as usize].parent);
    !ancs.iter().any(|&a| {
        matches!(
            tree.nodes[a as usize].kind,
            SyntaxKind::ATTR | SyntaxKind::MACRO_RULES | SyntaxKind::MACRO_DEF
        )
    }) && ancs
        .iter()
        .any(|&a| tree.nodes[a as usize].kind == SyntaxKind::TOKEN_TREE)
        && ancs
            .iter()
            .any(|&a| tree.nodes[a as usize].kind == SyntaxKind::MACRO_CALL)
}

/// Return `true` when `tok_id` inside an `ATTR` appears on the RHS of `=` (e.g.
/// `#[command(version = VERSION)]`, `#[arg(value_parser = BoolishValueParser::new())]`),
/// distinguishing Rust value expressions from attribute DSL keys before `=` or `,`.
pub(crate) fn is_attr_value_expr(tree: &SyntaxTree, tok_id: u32) -> bool {
    let tok = tree.tokens[tok_id as usize];
    let ancs = tree.ancestors(tok.parent);
    let Some(&attr_nid) = ancs
        .iter()
        .find(|&&a| tree.nodes[a as usize].kind == SyntaxKind::ATTR)
    else {
        return false;
    };
    let attr_start = tree.nodes[attr_nid as usize].byte_start;
    let mut depth = 0i32;
    let mut i = tok_id as usize;
    while i > 0 {
        i -= 1;
        let t = tree.tokens[i];
        if t.byte_end <= attr_start {
            break;
        }
        match t.kind {
            SyntaxKind::R_PAREN | SyntaxKind::R_BRACK | SyntaxKind::R_CURLY => depth += 1,
            SyntaxKind::L_PAREN | SyntaxKind::L_BRACK | SyntaxKind::L_CURLY => {
                if depth == 0 {
                    // Continue scanning outside call parens (`value_parser = Foo::new(ARG)`).
                    continue;
                }
                depth -= 1;
            }
            SyntaxKind::COMMA if depth == 0 => return false,
            SyntaxKind::EQ if depth == 0 => return true,
            _ => {}
        }
    }
    false
}

/// Extract an implicit format argument identifier (`{a}`, `{Bar}`, `{x:?}`) when `byte_offset`
/// lies inside a format string literal argument of `format_args!` / `format!` / `println!` / etc.
/// When `allow_any_macro` is true (used by hover when a local binding matches), also handles user
/// wrapper macros (`foo!(r"{aaaaa}")`).
pub(crate) fn extract_format_arg_ident_at(
    tree: &SyntaxTree,
    src: &str,
    byte_offset: u32,
) -> Option<(String, (u32, u32))> {
    extract_format_arg_ident_at_inner(tree, src, byte_offset, false)
}

pub(crate) fn extract_format_arg_ident_any_macro_at(
    tree: &SyntaxTree,
    src: &str,
    byte_offset: u32,
) -> Option<(String, (u32, u32))> {
    extract_format_arg_ident_at_inner(tree, src, byte_offset, true)
}

fn extract_format_arg_ident_at_inner(
    tree: &SyntaxTree,
    src: &str,
    byte_offset: u32,
    allow_any_macro: bool,
) -> Option<(String, (u32, u32))> {
    let tid = tree.find_token_at(byte_offset)?;
    let tok = tree.tokens[tid as usize];
    if tok.kind != SyntaxKind::STRING {
        return None;
    }
    let ancs = tree.ancestors(tok.parent);
    let mc_nid = ancs
        .iter()
        .copied()
        .find(|&a| tree.nodes[a as usize].kind == SyntaxKind::MACRO_CALL)?;
    let path_nid = tree.find_child(mc_nid, SyntaxKind::PATH)?;
    let (segs, _) = extract_path_segments(tree, src, path_nid);
    let mac = segs.last().map(String::as_str)?;
    if !allow_any_macro && !crate::std_tables::is_std_format_macro(mac) {
        return None;
    }
    let s = tok.byte_start as usize;
    let e = (tok.byte_end as usize).min(src.len());
    let lit = src.get(s..e)?;
    let rel = (byte_offset as usize).checked_sub(s)?;
    let bytes = lit.as_bytes();
    // Walk `{...}` format placeholders, skipping escaped `{{` and `}}`.
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'{' {
            if bytes.get(i + 1) == Some(&b'{') {
                i += 2;
                continue;
            }
            let start = i + 1;
            let mut end = start;
            while end < bytes.len()
                && bytes[end] != b'}'
                && bytes[end] != b':'
                && bytes[end] != b'{'
            {
                end += 1;
            }
            if end > start && rel >= start && rel <= end {
                let name = lit[start..end].trim();
                if !name.is_empty()
                    && name
                        .chars()
                        .next()
                        .is_some_and(|c| c.is_alphabetic() || c == '_')
                    && name.chars().all(|c| c.is_alphanumeric() || c == '_')
                {
                    let abs_s = (s + start) as u32;
                    let abs_e = (s + end) as u32;
                    return Some((name.to_owned(), (abs_s, abs_e)));
                }
            }
            i = end;
            continue;
        }
        i += 1;
    }
    None
}

/// If `byte_offset` sits on an identifier inside `#[derive(...)]`, `#[derive_const(...)]`,
/// `#[core::prelude::*::derive(...)]`, or `#[cfg_attr(..., derive(...))]`, return
/// `(segments_up_to_cursor, is_global, is_final_segment)`.
///
/// For `#[derive(clap::Args)]`:
/// - cursor on `clap` -> `(["clap"], false, false)` (prefix segment -> normal path/crate lookup)
/// - cursor on `Args` -> `(["clap", "Args"], false, true)` (final derive macro target)
pub(crate) fn derive_macro_at(
    tree: &SyntaxTree,
    src: &str,
    byte_offset: u32,
) -> Option<(Vec<String>, bool, bool)> {
    let tid = tree.find_token_at(byte_offset)?;
    let tok = tree.tokens[tid as usize];
    if !is_ident_like(tok.kind) {
        return None;
    }
    let ancestors = tree.ancestors(tok.parent);
    let attr_nid = ancestors
        .iter()
        .copied()
        .find(|&a| tree.nodes[a as usize].kind == SyntaxKind::ATTR)?;
    let attr_node = &tree.nodes[attr_nid as usize];
    let attr_start = attr_node.byte_start as usize;
    let attr_end = (attr_node.byte_end as usize).min(src.len());
    let cursor_rel = (tok.byte_start as usize).checked_sub(attr_start)?;
    let attr_slice = src.get(attr_start..attr_end)?;

    // Lex the attribute tokens to locate the enclosing `derive(...)` / `derive_const(...)` paren group.
    let lexed = rsym_parser::LexedStr::new(rsym_parser::Edition::Edition2024, attr_slice);
    let mut non_trivia: Vec<(SyntaxKind, usize, usize)> = Vec::new();
    for i in 0..lexed.len() {
        let k = lexed.kind(i);
        if k.is_trivia() || k == SyntaxKind::EOF {
            continue;
        }
        let r = lexed.text_range(i);
        non_trivia.push((k, r.start, r.end));
    }

    // Find the `derive` / `derive_const` token whose immediate `(...)` group spans `cursor_rel`.
    let mut list_start = None;
    let mut list_end = None;
    for idx in 0..non_trivia.len() {
        let (k, s, e) = non_trivia[idx];
        if k != SyntaxKind::IDENT {
            continue;
        }
        let name = strip_raw_ident(&attr_slice[s..e]);
        if !matches!(name, "derive" | "derive_const") {
            continue;
        }
        if non_trivia.get(idx + 1).map(|t| t.0) != Some(SyntaxKind::L_PAREN) {
            continue;
        }
        // Match closing `)`.
        let mut depth = 0i32;
        let mut close_idx = None;
        for (j, &(jk, _, _)) in non_trivia.iter().enumerate().skip(idx + 1) {
            match jk {
                SyntaxKind::L_PAREN => depth += 1,
                SyntaxKind::R_PAREN => {
                    depth -= 1;
                    if depth == 0 {
                        close_idx = Some(j);
                        break;
                    }
                }
                _ => {}
            }
        }
        if let Some(cj) = close_idx {
            let open_off = non_trivia[idx + 1].2;
            let close_off = non_trivia[cj].1;
            if cursor_rel >= open_off && cursor_rel < close_off {
                list_start = Some(idx + 2);
                list_end = Some(cj);
                break;
            }
        }
    }
    let (ls, le) = (list_start?, list_end?);

    // Locate the cursor token index inside `[ls..le)` and isolate its comma-delimited path entry.
    let cursor_ti = (ls..le).find(|&i| {
        let (_, s, e) = non_trivia[i];
        cursor_rel >= s && cursor_rel < e
    })?;

    let mut entry_start = cursor_ti;
    while entry_start > ls && non_trivia[entry_start - 1].0 != SyntaxKind::COMMA {
        entry_start -= 1;
    }
    let mut entry_end = cursor_ti + 1;
    while entry_end < le && non_trivia[entry_end].0 != SyntaxKind::COMMA {
        entry_end += 1;
    }

    let mut is_global = false;
    let mut segments: Vec<String> = Vec::new();
    let mut i = entry_start;
    if i < entry_end && non_trivia[i].0 == SyntaxKind::COLON2 {
        is_global = true;
        i += 1;
    } else if i + 1 < entry_end
        && non_trivia[i].0 == SyntaxKind::COLON
        && non_trivia[i + 1].0 == SyntaxKind::COLON
    {
        is_global = true;
        i += 2;
    }

    while i <= cursor_ti {
        let (k, s, e) = non_trivia[i];
        if is_ident_like(k) {
            segments.push(strip_raw_ident(&attr_slice[s..e]).to_owned());
        } else if !matches!(k, SyntaxKind::COLON | SyntaxKind::COLON2) {
            return None;
        }
        i += 1;
    }
    if segments.is_empty() {
        return None;
    }
    // Check whether another `:: <ident>` follows `cursor_ti` inside this comma entry.
    let is_final = cursor_ti + 1 >= entry_end
        || !matches!(
            non_trivia[cursor_ti + 1].0,
            SyntaxKind::COLON | SyntaxKind::COLON2
        );
    Some((segments, is_global, is_final))
}

/// If `byte_offset` sits directly on the derive name inside `#[proc_macro_derive(DeriveName, ...)]`
/// attached to a `fn <fn_name>(...)` item, return `(fn_name, fn_byte_start)`.
pub(crate) fn proc_macro_derive_decl_fn_at(
    tree: &SyntaxTree,
    src: &str,
    byte_offset: u32,
) -> Option<(String, u32)> {
    let tid = tree.find_token_at(byte_offset)?;
    let tok = tree.tokens[tid as usize];
    if !is_ident_like(tok.kind) {
        return None;
    }
    let ancestors = tree.ancestors(tok.parent);
    // Also recognize `synstructure::decl_derive!([DeriveName, ...] => ...)` when cursor sits
    // directly on `DeriveName` inside `[DeriveName, ...]`.
    if let Some(&mc_nid) = ancestors
        .iter()
        .find(|&&a| tree.nodes[a as usize].kind == SyntaxKind::MACRO_CALL)
    {
        let mc_node = &tree.nodes[mc_nid as usize];
        let mc_start = mc_node.byte_start as usize;
        let mc_end = (mc_node.byte_end as usize).min(src.len());
        if let Some(mc_slice) = src.get(mc_start..mc_end)
            && mc_slice.contains("decl_derive")
            && let Some(cursor_rel) = (tok.byte_start as usize).checked_sub(mc_start)
        {
            let lexed = rsym_parser::LexedStr::new(rsym_parser::Edition::Edition2024, mc_slice);
            let mut non_trivia: Vec<(SyntaxKind, usize, usize)> = Vec::new();
            for i in 0..lexed.len() {
                let k = lexed.kind(i);
                if k.is_trivia() || k == SyntaxKind::EOF {
                    continue;
                }
                let r = lexed.text_range(i);
                non_trivia.push((k, r.start, r.end));
            }
            for idx in 0..non_trivia.len().saturating_sub(4) {
                let (k, s, e) = non_trivia[idx];
                if k == SyntaxKind::IDENT
                    && strip_raw_ident(&mc_slice[s..e]) == "decl_derive"
                    && non_trivia[idx + 1].0 == SyntaxKind::BANG
                    && matches!(
                        non_trivia[idx + 2].0,
                        SyntaxKind::L_PAREN | SyntaxKind::L_CURLY
                    )
                    && non_trivia[idx + 3].0 == SyntaxKind::L_BRACK
                    && let Some(&(dk, ds, de)) = non_trivia.get(idx + 4)
                    && is_ident_like(dk)
                    && cursor_rel >= ds
                    && cursor_rel < de
                {
                    let dname = strip_raw_ident(&mc_slice[ds..de]).to_owned();
                    if !dname.is_empty() {
                        return Some((dname, mc_node.byte_start));
                    }
                }
            }
        }
    }
    let attr_nid = ancestors
        .iter()
        .copied()
        .find(|&a| tree.nodes[a as usize].kind == SyntaxKind::ATTR)?;
    let fn_nid = tree.nodes[attr_nid as usize].parent;
    if fn_nid == u32::MAX || tree.nodes[fn_nid as usize].kind != SyntaxKind::FN {
        return None;
    }
    let attr_node = &tree.nodes[attr_nid as usize];
    let attr_start = attr_node.byte_start as usize;
    let attr_end = (attr_node.byte_end as usize).min(src.len());
    let cursor_rel = (tok.byte_start as usize).checked_sub(attr_start)?;
    let attr_slice = src.get(attr_start..attr_end)?;
    if !attr_slice.contains("proc_macro_derive") {
        return None;
    }
    let lexed = rsym_parser::LexedStr::new(rsym_parser::Edition::Edition2024, attr_slice);
    let mut non_trivia: Vec<(SyntaxKind, usize, usize)> = Vec::new();
    for i in 0..lexed.len() {
        let k = lexed.kind(i);
        if k.is_trivia() || k == SyntaxKind::EOF {
            continue;
        }
        let r = lexed.text_range(i);
        non_trivia.push((k, r.start, r.end));
    }
    for idx in 0..non_trivia.len() {
        let (k, s, e) = non_trivia[idx];
        if k == SyntaxKind::IDENT
            && strip_raw_ident(&attr_slice[s..e]) == "proc_macro_derive"
            && non_trivia.get(idx + 1).map(|t| t.0) == Some(SyntaxKind::L_PAREN)
            && let Some(&(dk, ds, de)) = non_trivia.get(idx + 2)
            && is_ident_like(dk)
            && cursor_rel >= ds
            && cursor_rel < de
        {
            let name_nid = tree.find_child(fn_nid, SyntaxKind::NAME)?;
            let fn_tok = tree.first_ident_tok(name_nid)?;
            let fn_name = strip_raw_ident(tree.raw_tok_text(src, fn_tok)).to_owned();
            if !fn_name.is_empty() {
                return Some((fn_name, tree.nodes[fn_nid as usize].byte_start));
            }
        }
    }
    None
}

/// If `byte_offset` sits on a macro identifier inside `#[macro_use(foo, bar)] extern crate mac;`,
/// return `(extern_crate_name, macro_name)`.
pub(crate) fn macro_use_attr_at(
    tree: &SyntaxTree,
    src: &str,
    byte_offset: u32,
) -> Option<(String, String)> {
    let tid = tree.find_token_at(byte_offset)?;
    let tok = tree.tokens[tid as usize];
    if tok.kind != SyntaxKind::IDENT {
        return None;
    }
    let ancestors = tree.ancestors(tok.parent);
    let attr_pos = ancestors
        .iter()
        .position(|&a| tree.nodes[a as usize].kind == SyntaxKind::ATTR)?;
    let attr_nid = ancestors[attr_pos];
    let ec_nid = *ancestors.get(attr_pos + 1)?;
    if tree.nodes[ec_nid as usize].kind != SyntaxKind::EXTERN_CRATE {
        return None;
    }
    let attr_txt = tree.node_text(src, attr_nid);
    let open = attr_txt.find("macro_use")?;
    let after = &attr_txt[open + "macro_use".len()..];
    let lpar = after.find('(')?;
    let rpar = after[lpar + 1..].find(')')?;
    let inner_start =
        tree.nodes[attr_nid as usize].byte_start as usize + open + "macro_use".len() + lpar + 1;
    let inner_end = inner_start + rpar;
    let cur = tok.byte_start as usize;
    if cur < inner_start || cur >= inner_end {
        return None;
    }
    let nr = tree.find_child(ec_nid, SyntaxKind::NAME_REF)?;
    let crate_name = strip_raw_ident(tree.node_text(src, nr).trim()).to_owned();
    if crate_name.is_empty() {
        return None;
    }
    Some((crate_name, tree.tok_text(src, tid).to_owned()))
}

/// Extract an explicit rustdoc intra-doc link path (`[Point]`, `[foo::helper]`, ``[`Point::new`]``,
/// `[label](Self::One)`, `[label][ref_id]`, or inside `#[doc = "..."]` / `#![doc = "..."]`)
/// when `byte_offset` lies inside a doc comment or `#[doc = "..."]` string, ignoring plain `//`
/// comments, URLs (`<https://...>`), and external markdown links `[text](https://...)`.
pub(crate) fn extract_doc_link_at_offset(
    src: &str,
    byte_offset: u32,
) -> Option<(Vec<String>, bool, (u32, u32))> {
    let off = (byte_offset as usize).min(src.len());
    let line_start = src[..off].rfind('\n').map_or(0, |i| i + 1);
    let line_end = src[off..].find('\n').map_or(src.len(), |i| off + i);
    let line = &src[line_start..line_end];
    let trimmed = line.trim_start();
    let is_line_doc = trimmed.starts_with("///")
        || trimmed.starts_with("//!")
        || trimmed.starts_with("/**")
        || trimmed.starts_with("/*!");
    let is_doc_attr_line = !is_line_doc
        && (trimmed.starts_with("#[doc") || trimmed.starts_with("#![doc"))
        && line.contains('"');
    let is_block_doc_cont = !is_line_doc
        && !is_doc_attr_line
        && src[..line_start].rfind("/*").is_some_and(|open_pos| {
            let tail = &src[open_pos..];
            (tail.starts_with("/**") || tail.starts_with("/*!"))
                && !src[open_pos + 2..line_start].contains("*/")
        });
    if !is_line_doc && !is_doc_attr_line && !is_block_doc_cont {
        return None;
    }

    let rel = off.saturating_sub(line_start);
    let bytes = line.as_bytes();

    // Parse a rustdoc target string (`struct@Foo<T>`, `Self::do_something()`, `mac!()`, `::a::b`)
    // into `(segments, is_global)`. Rejects URLs, relative file paths, and fragments.
    let parse_doc_target = |raw_in: &str| -> Option<(Vec<String>, bool)> {
        let mut s = raw_in.trim();
        if let Some(stripped) = s.strip_prefix('`').and_then(|x| x.strip_suffix('`')) {
            s = stripped.trim();
        }
        if s.is_empty()
            || s.contains("://")
            || s.starts_with("mailto:")
            || s.starts_with('#')
            || s.starts_with('.')
            || s.starts_with('/')
            || s.contains(' ')
        {
            return None;
        }
        // Strip rustdoc item disambiguator prefixes (`struct@`, `fn@`, `mod@`, `macro@`, etc.)
        if let Some((prefix, rest)) = s.split_once('@')
            && matches!(
                prefix.trim(),
                "struct"
                    | "enum"
                    | "trait"
                    | "union"
                    | "type"
                    | "mod"
                    | "module"
                    | "fn"
                    | "function"
                    | "method"
                    | "const"
                    | "static"
                    | "macro"
                    | "derive"
                    | "prim"
                    | "primitive"
                    | "value"
                    | "variant"
                    | "field"
            )
        {
            s = rest.trim();
        }
        // Strip trailing `()`, `!`, `!()`, `![]`, `!{}`
        s = s
            .trim_end_matches("()")
            .trim_end_matches("[]")
            .trim_end_matches("{}")
            .trim_end_matches('!')
            .trim();
        // Strip generic arguments `<...>` from each segment (`Foo<T>::bar<U>` -> `Foo::bar`).
        let mut no_generics = String::with_capacity(s.len());
        let mut angle = 0i32;
        for ch in s.chars() {
            match ch {
                '<' => angle += 1,
                '>' => {
                    if angle > 0 {
                        angle -= 1;
                    }
                }
                _ if angle == 0 => no_generics.push(ch),
                _ => {}
            }
        }
        let s = no_generics.trim();
        if s.is_empty() {
            return None;
        }
        let is_global = s.starts_with("::");
        let path_str = s.strip_prefix("::").unwrap_or(s).trim();
        let segs: Vec<String> = path_str
            .split("::")
            .map(|seg| strip_raw_ident(seg.trim()).to_owned())
            .collect();
        if segs.is_empty()
            || segs
                .iter()
                .any(|seg| seg.is_empty() || !seg.chars().all(|c| c.is_alphanumeric() || c == '_'))
        {
            return None;
        }
        Some((segs, is_global))
    };

    // Helper: look up reference-style link definition `[ref_id]: target` in nearby doc lines.
    let lookup_ref_def = |ref_key: &str| -> Option<String> {
        let key_clean = ref_key.trim().trim_matches('`').trim();
        if key_clean.is_empty() {
            return None;
        }
        let needle_a = format!("[{key_clean}]:");
        let needle_b = format!("[`{key_clean}`]:");
        // Scan up to 40 lines around `line_start` inside contiguous doc comments.
        let scan_lo = src[..line_start]
            .rmatch_indices('\n')
            .nth(40)
            .map_or(0, |(i, _)| i + 1);
        let scan_hi = src[line_end..]
            .match_indices('\n')
            .nth(40)
            .map_or(src.len(), |(i, _)| line_end + i);
        for l in src[scan_lo..scan_hi].lines() {
            let lt = l.trim_start();
            let content = lt
                .strip_prefix("///")
                .or_else(|| lt.strip_prefix("//!"))
                .or_else(|| lt.strip_prefix('*'))
                .unwrap_or(lt)
                .trim();
            if let Some(rest) = content
                .strip_prefix(&needle_a)
                .or_else(|| content.strip_prefix(&needle_b))
            {
                let target = rest.split_whitespace().next().unwrap_or("");
                if !target.is_empty() {
                    return Some(target.to_owned());
                }
            }
        }
        None
    };

    // Case 1: Cursor inside `(...)` of `[label](target)`!
    let mut paren_open = None;
    {
        let mut j = rel;
        while j > 0 {
            j -= 1;
            if bytes[j] == b')' {
                break;
            }
            if bytes[j] == b'(' {
                paren_open = Some(j);
                break;
            }
        }
    }
    if let Some(po) = paren_open
        && po >= 2
        && bytes[po - 1] == b']'
        && let Some(pc) = line[po + 1..].find(')').map(|p| po + 1 + p)
        && rel > po
        && rel <= pc
        && let Some(lo) = line[..po - 1].rfind('[')
    {
        let raw_target = &line[po + 1..pc];
        if let Some((segs, is_global)) = parse_doc_target(raw_target) {
            return Some((
                segs,
                is_global,
                ((line_start + lo) as u32, (line_start + pc + 1) as u32),
            ));
        }
        return None;
    }

    // Case 2: Cursor inside `[...]` — handles `[Path]`, ``[`Path`]``, `[label](target)`,
    // `[label][ref_id]`, and reference definition `[ref_id]: target`!
    let mut open_idx = None;
    let mut i = rel;
    while i > 0 {
        i -= 1;
        if bytes[i] == b']' {
            return None;
        }
        if bytes[i] == b'[' {
            open_idx = Some(i);
            break;
        }
    }
    let open = open_idx?;
    let close = line[open + 1..].find(']').map(|p| open + 1 + p)?;
    if rel < open + 1 || rel > close {
        return None;
    }

    // `[label](target)` with cursor on `label`:
    if bytes.get(close + 1) == Some(&b'(')
        && let Some(pc) = line[close + 2..].find(')').map(|p| close + 2 + p)
    {
        let raw_target = &line[close + 2..pc];
        if let Some((segs, is_global)) = parse_doc_target(raw_target) {
            return Some((
                segs,
                is_global,
                ((line_start + open) as u32, (line_start + pc + 1) as u32),
            ));
        }
        return None;
    }

    // `[label][ref_id]` with cursor on `label` or `ref_id`:
    if bytes.get(close + 1) == Some(&b'[')
        && let Some(rc) = line[close + 2..].find(']').map(|p| close + 2 + p)
    {
        let ref_id = &line[close + 2..rc];
        let target_str = lookup_ref_def(ref_id).unwrap_or_else(|| ref_id.to_owned());
        if let Some((segs, is_global)) = parse_doc_target(&target_str) {
            return Some((
                segs,
                is_global,
                ((line_start + open) as u32, (line_start + rc + 1) as u32),
            ));
        }
        return None;
    }

    // Check if cursor is on the second `[ref_id]` of `[label][ref_id]`:
    if open > 0 && bytes[open - 1] == b']' {
        let ref_id = &line[open + 1..close];
        let target_str = lookup_ref_def(ref_id).unwrap_or_else(|| ref_id.to_owned());
        if let Some((segs, is_global)) = parse_doc_target(&target_str) {
            return Some((
                segs,
                is_global,
                ((line_start + open) as u32, (line_start + close + 1) as u32),
            ));
        }
        return None;
    }

    // Check if this is a reference definition line `[ref_id]: target`:
    if bytes.get(close + 1) == Some(&b':') {
        let rest = line[close + 2..].trim();
        let target_tok = rest.split_whitespace().next().unwrap_or("");
        if let Some((segs, is_global)) = parse_doc_target(target_tok) {
            return Some((
                segs,
                is_global,
                ((line_start + open) as u32, (line_start + close + 1) as u32),
            ));
        }
        return None;
    }

    // Shorthand `[Path]` or `[label]` backed by `[label]: target`:
    let inner_raw = &line[open + 1..close];
    if let Some(ref_target) = lookup_ref_def(inner_raw)
        && let Some((segs, is_global)) = parse_doc_target(&ref_target)
    {
        return Some((
            segs,
            is_global,
            ((line_start + open) as u32, (line_start + close + 1) as u32),
        ));
    }
    let (segs, is_global) = parse_doc_target(inner_raw)?;
    Some((
        segs,
        is_global,
        ((line_start + open) as u32, (line_start + close + 1) as u32),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_use_tree_reconstruction() {
        let src = "use crate::foo::{bar::{Baz, Qux as Q}, self};\n";

        let baz_off = src.find("Baz").unwrap() as u32;
        let a1 = analyze_cursor(src, baz_off);
        assert_eq!(
            a1.target,
            Some(CursorTarget::UsePath {
                segments: vec!["crate".into(), "foo".into(), "bar".into(), "Baz".into()],
                is_global: false,
            })
        );

        let q_off = src.rfind('Q').unwrap() as u32;
        let a2 = analyze_cursor(src, q_off);
        assert_eq!(
            a2.target,
            Some(CursorTarget::UsePath {
                segments: vec!["crate".into(), "foo".into(), "bar".into(), "Qux".into()],
                is_global: false,
            })
        );

        let self_off = src.find("self").unwrap() as u32;
        let a3 = analyze_cursor(src, self_off);
        assert_eq!(
            a3.target,
            Some(CursorTarget::UsePath {
                segments: vec!["crate".into(), "foo".into()],
                is_global: false,
            })
        );

        let bar_off = src.find("bar").unwrap() as u32;
        let a4 = analyze_cursor(src, bar_off);
        assert_eq!(
            a4.target,
            Some(CursorTarget::UsePath {
                segments: vec!["crate".into(), "foo".into(), "bar".into()],
                is_global: false,
            })
        );
    }

    #[test]
    fn path_prefix_stops_at_cursor_segment() {
        let src = "fn f() { let _ = alpha::beta::Gamma::new(); }\n";

        let beta_off = src.find("beta").unwrap() as u32;
        let a1 = analyze_cursor(src, beta_off);
        assert_eq!(
            a1.target,
            Some(CursorTarget::Path {
                segments: vec!["alpha".into(), "beta".into()],
                is_global: false,
            })
        );

        let new_off = src.find("new").unwrap() as u32;
        let a2 = analyze_cursor(src, new_off);
        assert_eq!(
            a2.target,
            Some(CursorTarget::Path {
                segments: vec!["alpha".into(), "beta".into(), "Gamma".into(), "new".into()],
                is_global: false,
            })
        );
    }

    #[test]
    fn method_field_and_enclosing_self_type() {
        let src = r#"
impl MyStruct {
    pub fn run(&self, arg: &Other) {
        let x: Bar = make();
        let _ = self.helper();
        let _ = x.value;
        let _ = MyStruct { value: 1 };
    }
}
"#;
        let helper_off = src.find("helper").unwrap() as u32;
        let a1 = analyze_cursor(src, helper_off);
        assert_eq!(a1.self_type, Some(TypeExpr::simple("MyStruct")));
        assert_eq!(a1.enclosing_fn_name.as_deref(), Some("run"));
        assert!(matches!(
            a1.target,
            Some(CursorTarget::MethodCall { ref method_name, .. }) if method_name == "helper"
        ));

        let val_off = src.find("value").unwrap() as u32;
        let a2 = analyze_cursor(src, val_off);
        assert!(matches!(
            a2.target,
            Some(CursorTarget::FieldAccess { ref receiver_expr, ref field_name })
                if receiver_expr == "x" && field_name == "value"
        ));

        let rec_off = src.rfind("value").unwrap() as u32;
        let a3 = analyze_cursor(src, rec_off);
        assert!(matches!(
            a3.target,
            Some(CursorTarget::RecordField { ref struct_path, ref field_name, .. })
                if struct_path == &["MyStruct"] && field_name == "value"
        ));
    }

    #[test]
    fn handles_tuple_float_split() {
        let src = r#"
fn f(tup: ((i32, i32), i32)) {
    let _ = tup.0.1;
    let x = Foo::new();
    let _ = x.bar();
}
"#;
        let bar_off = src.find("bar").unwrap() as u32;
        let a = analyze_cursor(src, bar_off);
        assert!(matches!(
            a.target,
            Some(CursorTarget::MethodCall { ref receiver_expr, ref method_name })
                if receiver_expr == "x" && method_name == "bar"
        ));
    }

    #[test]
    fn p3_macro_use_macro_in_macro_tuple_record_doc_link_and_format_args() {
        // 1. `#[macro_use(foo)] extern crate mac;` must NOT classify `foo` as UsePath("mac").
        let mu_src = "#[macro_use(foo)]\nextern crate mac;\n";
        let foo_off = (mu_src.find("foo").unwrap() + 1) as u32;
        let a_mu = analyze_cursor(mu_src, foo_off);
        assert!(
            a_mu.target.is_none(),
            "macro_use arg must leave target None: {a_mu:?}"
        );
        let tree_mu = SyntaxTree::build_for_offset(mu_src, foo_off);
        assert_eq!(
            macro_use_attr_at(&tree_mu, mu_src, foo_off),
            Some(("mac".to_owned(), "foo".to_owned()))
        );

        // 2. Macro invocation inside `macro_rules!` body (`tri!(...)`) classifies as MacroCall.
        let mim_src = "macro_rules! outer { ($x:expr) => { tri!($x) }; }\n";
        let tri_off = (mim_src.find("tri!").unwrap() + 1) as u32;
        let a_mim = analyze_cursor(mim_src, tri_off);
        assert_eq!(
            a_mim.target,
            Some(CursorTarget::MacroCall {
                segments: vec!["tri".to_owned()],
                is_global: false,
            })
        );

        // 3. Tuple struct record literal field (`Foo { 0: 0 }`) at right boundary.
        let tup_src = "fn f() { let _ = Foo { 0: 0 }; }\n";
        let zero_end = (tup_src.find("0: 0").unwrap() + 1) as u32;
        let a_tup = analyze_cursor(tup_src, zero_end);
        assert_eq!(
            a_tup.target,
            Some(CursorTarget::RecordField {
                struct_path: vec!["Foo".to_owned()],
                is_global: false,
                field_name: "0".to_owned(),
            })
        );

        // 4. Intra-doc links: `[label](Self::One)`, `[label]: target`, and `#[doc = "..."]`.
        let doc_src = "/// See [`Variant`](Self::One) and [`Foo<T>`].\n#[doc = \"See [`Bar`]\"]\nenum E { One }\n";
        let self_off = (doc_src.find("Self::One").unwrap() + 2) as u32;
        let (segs, is_g, _) = extract_doc_link_at_offset(doc_src, self_off).expect("Self link");
        assert_eq!(segs, vec!["Self".to_owned(), "One".to_owned()]);
        assert!(!is_g);
        let gen_off = (doc_src.find("Foo<T>").unwrap() + 1) as u32;
        let (gsegs, _, _) = extract_doc_link_at_offset(doc_src, gen_off).expect("generic link");
        assert_eq!(gsegs, vec!["Foo".to_owned()]);
        let attr_off = (doc_src.find("Bar").unwrap() + 1) as u32;
        let (asegs, _, _) = extract_doc_link_at_offset(doc_src, attr_off).expect("doc attr link");
        assert_eq!(asegs, vec!["Bar".to_owned()]);

        // 5. Implicit format argument `{a}`.
        let fmt_src = "fn f() { let a = 1; format_args!(\"hello {a}\"); }\n";
        let fmt_off = (fmt_src.find("{a}").unwrap() + 1) as u32;
        let tree_fmt = SyntaxTree::build_for_offset(fmt_src, fmt_off);
        let (ident, _) = extract_format_arg_ident_at(&tree_fmt, fmt_src, fmt_off).expect("fmt arg");
        assert_eq!(ident, "a");
    }
}
