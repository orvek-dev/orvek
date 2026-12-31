//! Ephemeral single-function lexical scope analyzer for local variable references
//! (`textDocument/references`) and `textDocument/documentHighlight` (Read / Write classification).
//!
//! Parses ONLY the single function body containing the cursor via `PrefixEntryPoint::Block`,
//! resolves shadowing & pattern bindings accurately, and drops 100% of temporary AST memory immediately.

use std::borrow::Cow;

use rsym_parser::{Edition, LexedStr, SyntaxKind};
use rustc_hash::{FxHashMap, FxHashSet};
use serde::Serialize;

use crate::sig::strip_raw_ident;
use crate::syntax_tree::{Child, SyntaxTree};

/// LSP 3.17 `DocumentHighlightKind`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize)]
#[repr(u8)]
pub enum HighlightKind {
    Text = 1,
    Read = 2,
    Write = 3,
}

/// Verified occurrence of a local binding or symbol inside the current document.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct LocalOccurrence {
    pub byte_start: u32,
    pub byte_len: u32,
    pub is_decl: bool,
    pub kind: HighlightKind,
}

#[inline(never)]
fn sort_dedup_local_occs(occs: &mut Vec<LocalOccurrence>) {
    rsym_store::sort_unstable_by_cmp(occs, |a, b| a.byte_start.cmp(&b.byte_start));
    occs.dedup_by_key(|o| o.byte_start);
}

/// Complete local-variable analysis result when cursor sits on a local binding or use.
#[derive(Clone, Debug)]
pub struct LocalVarResolution {
    pub name: String,
    pub decl_start: u32,
    pub decl_len: u32,
    pub occurrences: Vec<LocalOccurrence>,
    /// True when the resolved declaration itself lives inside a `#[cfg(...)]` statement that
    /// evaluated to `false` under the active crate configuration.
    pub cursor_decl_inactive_cfg: bool,
}

/// Complete generic type/const parameter resolution within its lexical declaring item scope.
#[derive(Clone, Debug)]
pub struct GenericParamResolution {
    pub name: String,
    pub decl_start: u32,
    pub decl_len: u32,
    /// Formatted declaration with bounds (e.g. `T: Copy`).
    pub display_sig: String,
    /// Enclosing declaring item name (e.g. `identity`, `Envelope`).
    pub owner_name: String,
    pub occurrences: Vec<LocalOccurrence>,
}

/// Prepared local-variable rename span (`textDocument/prepareRename`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct LocalRenamePrepare {
    pub byte_start: u32,
    pub byte_len: u32,
    pub placeholder: String,
}

/// Single byte-addressed text edit produced by strictly-local rename (`textDocument/rename`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct LocalRenameEdit {
    pub byte_start: u32,
    pub byte_len: u32,
    pub new_text: String,
}

/// Outcome of a binding-preserving strictly-local rename check.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LocalRenameOutcome {
    /// Cursor does not sit on a renameable local variable (or sits on `self`).
    NotLocal,
    /// `new_name` is not a syntactically valid Rust local identifier.
    InvalidIdent,
    /// Renaming would change lexical bindings (shadowing, outer capture, or duplicate binding).
    BindingConflict(String),
    /// Verified binding-preserving edits within the enclosing function.
    Edits(Vec<LocalRenameEdit>),
}

// ============================================================================
// Unicode NFC Identifier Keys, Format-String Parser & Value-Pattern Items
// ============================================================================

#[inline]
fn is_combining_mark(c: char) -> bool {
    matches!(
        c as u32,
        0x0300..=0x036F | 0x1AB0..=0x1AFF | 0x1DC0..=0x1DFF | 0x20D0..=0x20FF | 0xFE20..=0xFE2F
    )
}

fn has_combining_mark(s: &str) -> bool {
    !s.is_ascii() && s.chars().any(is_combining_mark)
}

/// Compose common Latin base + combining diacritic pairs into their Unicode NFC precomposed form.
fn compose_latin_nfc_pair(base: char, comb: char) -> Option<char> {
    Some(match (base, comb) {
        ('A', '\u{0300}') => 'À',
        ('A', '\u{0301}') => 'Á',
        ('A', '\u{0302}') => 'Â',
        ('A', '\u{0303}') => 'Ã',
        ('A', '\u{0308}') => 'Ä',
        ('A', '\u{030A}') => 'Å',
        ('A', '\u{0304}') => 'Ā',
        ('A', '\u{0306}') => 'Ă',
        ('A', '\u{0328}') => 'Ą',
        ('C', '\u{0327}') => 'Ç',
        ('C', '\u{0301}') => 'Ć',
        ('C', '\u{0302}') => 'Ĉ',
        ('C', '\u{0307}') => 'Ċ',
        ('C', '\u{030C}') => 'Č',
        ('D', '\u{030C}') => 'Ď',
        ('E', '\u{0300}') => 'È',
        ('E', '\u{0301}') => 'É',
        ('E', '\u{0302}') => 'Ê',
        ('E', '\u{0308}') => 'Ë',
        ('E', '\u{0304}') => 'Ē',
        ('E', '\u{0306}') => 'Ĕ',
        ('E', '\u{0307}') => 'Ė',
        ('E', '\u{0328}') => 'Ę',
        ('E', '\u{030C}') => 'Ě',
        ('G', '\u{0302}') => 'Ĝ',
        ('G', '\u{0306}') => 'Ğ',
        ('G', '\u{0307}') => 'Ġ',
        ('G', '\u{0327}') => 'Ģ',
        ('H', '\u{0302}') => 'Ĥ',
        ('I', '\u{0300}') => 'Ì',
        ('I', '\u{0301}') => 'Í',
        ('I', '\u{0302}') => 'Î',
        ('I', '\u{0308}') => 'Ï',
        ('I', '\u{0303}') => 'Ĩ',
        ('I', '\u{0304}') => 'Ī',
        ('I', '\u{0306}') => 'Ĭ',
        ('I', '\u{0328}') => 'Į',
        ('I', '\u{0307}') => 'İ',
        ('J', '\u{0302}') => 'Ĵ',
        ('K', '\u{0327}') => 'Ķ',
        ('L', '\u{0301}') => 'Ĺ',
        ('L', '\u{0327}') => 'Ļ',
        ('L', '\u{030C}') => 'Ľ',
        ('N', '\u{0303}') => 'Ñ',
        ('N', '\u{0301}') => 'Ń',
        ('N', '\u{0327}') => 'Ņ',
        ('N', '\u{030C}') => 'Ň',
        ('O', '\u{0300}') => 'Ò',
        ('O', '\u{0301}') => 'Ó',
        ('O', '\u{0302}') => 'Ô',
        ('O', '\u{0303}') => 'Õ',
        ('O', '\u{0308}') => 'Ö',
        ('O', '\u{0304}') => 'Ō',
        ('O', '\u{0306}') => 'Ŏ',
        ('O', '\u{030B}') => 'Ő',
        ('R', '\u{0301}') => 'Ŕ',
        ('R', '\u{0327}') => 'Ŗ',
        ('R', '\u{030C}') => 'Ř',
        ('S', '\u{0301}') => 'Ś',
        ('S', '\u{0302}') => 'Ŝ',
        ('S', '\u{0327}') => 'Ş',
        ('S', '\u{030C}') => 'Š',
        ('T', '\u{0327}') => 'Ţ',
        ('T', '\u{030C}') => 'Ť',
        ('U', '\u{0300}') => 'Ù',
        ('U', '\u{0301}') => 'Ú',
        ('U', '\u{0302}') => 'Û',
        ('U', '\u{0308}') => 'Ü',
        ('U', '\u{0303}') => 'Ũ',
        ('U', '\u{0304}') => 'Ū',
        ('U', '\u{0306}') => 'Ŭ',
        ('U', '\u{030A}') => 'Ů',
        ('U', '\u{030B}') => 'Ű',
        ('U', '\u{0328}') => 'Ų',
        ('W', '\u{0302}') => 'Ŵ',
        ('Y', '\u{0301}') => 'Ý',
        ('Y', '\u{0302}') => 'Ŷ',
        ('Y', '\u{0308}') => 'Ÿ',
        ('Z', '\u{0301}') => 'Ź',
        ('Z', '\u{0307}') => 'Ż',
        ('Z', '\u{030C}') => 'Ž',
        ('a', '\u{0300}') => 'à',
        ('a', '\u{0301}') => 'á',
        ('a', '\u{0302}') => 'â',
        ('a', '\u{0303}') => 'ã',
        ('a', '\u{0308}') => 'ä',
        ('a', '\u{030A}') => 'å',
        ('a', '\u{0304}') => 'ā',
        ('a', '\u{0306}') => 'ă',
        ('a', '\u{0328}') => 'ą',
        ('c', '\u{0327}') => 'ç',
        ('c', '\u{0301}') => 'ć',
        ('c', '\u{0302}') => 'ĉ',
        ('c', '\u{0307}') => 'ċ',
        ('c', '\u{030C}') => 'č',
        ('d', '\u{030C}') => 'ď',
        ('e', '\u{0300}') => 'è',
        ('e', '\u{0301}') => 'é',
        ('e', '\u{0302}') => 'ê',
        ('e', '\u{0308}') => 'ë',
        ('e', '\u{0304}') => 'ē',
        ('e', '\u{0306}') => 'ĕ',
        ('e', '\u{0307}') => 'ė',
        ('e', '\u{0328}') => 'ę',
        ('e', '\u{030C}') => 'ě',
        ('g', '\u{0302}') => 'ĝ',
        ('g', '\u{0306}') => 'ğ',
        ('g', '\u{0307}') => 'ġ',
        ('g', '\u{0327}') => 'ģ',
        ('h', '\u{0302}') => 'ĥ',
        ('i', '\u{0300}') => 'ì',
        ('i', '\u{0301}') => 'í',
        ('i', '\u{0302}') => 'î',
        ('i', '\u{0308}') => 'ï',
        ('i', '\u{0303}') => 'ĩ',
        ('i', '\u{0304}') => 'ī',
        ('i', '\u{0306}') => 'ĭ',
        ('i', '\u{0328}') => 'į',
        ('j', '\u{0302}') => 'ĵ',
        ('k', '\u{0327}') => 'ķ',
        ('l', '\u{0301}') => 'ĺ',
        ('l', '\u{0327}') => 'ļ',
        ('l', '\u{030C}') => 'ľ',
        ('n', '\u{0303}') => 'ñ',
        ('n', '\u{0301}') => 'ń',
        ('n', '\u{0327}') => 'ņ',
        ('n', '\u{030C}') => 'ň',
        ('o', '\u{0300}') => 'ò',
        ('o', '\u{0301}') => 'ó',
        ('o', '\u{0302}') => 'ô',
        ('o', '\u{0303}') => 'õ',
        ('o', '\u{0308}') => 'ö',
        ('o', '\u{0304}') => 'ō',
        ('o', '\u{0306}') => 'ŏ',
        ('o', '\u{030B}') => 'ő',
        ('r', '\u{0301}') => 'ŕ',
        ('r', '\u{0327}') => 'ŗ',
        ('r', '\u{030C}') => 'ř',
        ('s', '\u{0301}') => 'ś',
        ('s', '\u{0302}') => 'ŝ',
        ('s', '\u{0327}') => 'ş',
        ('s', '\u{030C}') => 'š',
        ('t', '\u{0327}') => 'ţ',
        ('t', '\u{030C}') => 'ť',
        ('u', '\u{0300}') => 'ù',
        ('u', '\u{0301}') => 'ú',
        ('u', '\u{0302}') => 'û',
        ('u', '\u{0308}') => 'ü',
        ('u', '\u{0303}') => 'ũ',
        ('u', '\u{0304}') => 'ū',
        ('u', '\u{0306}') => 'ŭ',
        ('u', '\u{030A}') => 'ů',
        ('u', '\u{030B}') => 'ű',
        ('u', '\u{0328}') => 'ų',
        ('w', '\u{0302}') => 'ŵ',
        ('y', '\u{0301}') => 'ý',
        ('y', '\u{0302}') => 'ŷ',
        ('y', '\u{0308}') => 'ÿ',
        ('z', '\u{0301}') => 'ź',
        ('z', '\u{0307}') => 'ż',
        ('z', '\u{030C}') => 'ž',
        _ => return None,
    })
}

/// Normalize a Rust identifier to its NFC semantic comparison key (zero-alloc for ASCII).
/// Rust compares identifiers after Unicode NFC normalization (RFC 2457), so `e\u{0301}` and `é`
/// denote the exact same binding.
fn nfc_ident_key(s: &str) -> Cow<'_, str> {
    if s.is_ascii() {
        return Cow::Borrowed(s);
    }
    if !s.chars().any(is_combining_mark) {
        return Cow::Borrowed(s);
    }
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if let Some(&next) = chars.peek()
            && is_combining_mark(next)
            && let Some(composed) = compose_latin_nfc_pair(c, next)
        {
            out.push(composed);
            chars.next();
            continue;
        }
        out.push(c);
    }
    Cow::Owned(out)
}

/// Extract all named identifier captures from an unescaped Rust format string (including `{ident}`,
/// `{ ident }`, `{ident:...}`, `{:width$}`, `{:.prec$}`, `{ident:>width$}`, and Unicode names),
/// ignoring escaped `{{` and `}}`.
fn parse_format_string_captures(unescaped: &str) -> Vec<(u32, String)> {
    let mut out = Vec::new();
    let bytes = unescaped.as_bytes();
    let mut i = 0usize;
    let mut slot_idx = 0u32;
    while i < bytes.len() {
        if bytes[i] == b'{' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'{' {
                i += 2;
                continue;
            }
            let open = i + 1;
            let mut close = open;
            while close < bytes.len() && bytes[close] != b'}' {
                close += 1;
            }
            if close >= bytes.len() {
                break;
            }
            let inside = &unescaped[open..close];
            let (arg_part, spec_part) = match inside.find(':') {
                Some(colon) => (&inside[..colon], Some(&inside[colon + 1..])),
                None => (inside, None),
            };
            let arg_trimmed = arg_part.trim();
            if !arg_trimmed.is_empty()
                && !arg_trimmed.as_bytes()[0].is_ascii_digit()
                && rsym_parser::leading_ident_len(arg_trimmed) == arg_trimmed.len()
            {
                out.push((slot_idx, strip_raw_ident(arg_trimmed).to_owned()));
                slot_idx += 1;
            }
            if let Some(spec) = spec_part {
                // Skip optional `[fill]align` (`<`, `^`, `>`) so fill char `$` is not misread.
                let mut spec_rest = spec;
                let mut sc = spec.char_indices();
                if let Some((_, c0)) = sc.next() {
                    if let Some((i1, c1)) = sc.next()
                        && matches!(c1, '<' | '^' | '>')
                    {
                        spec_rest = &spec[i1 + c1.len_utf8()..];
                    } else if matches!(c0, '<' | '^' | '>') {
                        spec_rest = &spec[c0.len_utf8()..];
                    }
                }
                for (dollar_pos, ch) in spec_rest.char_indices() {
                    if ch != '$' {
                        continue;
                    }
                    let prefix = &spec_rest[..dollar_pos];
                    let mut start = dollar_pos;
                    for (idx, pc) in prefix.char_indices().rev() {
                        if rsym_parser::is_ident_continue(pc) {
                            start = idx;
                        } else {
                            break;
                        }
                    }
                    let candidate = &spec_rest[start..dollar_pos];
                    if !candidate.is_empty()
                        && candidate
                            .chars()
                            .next()
                            .is_some_and(rsym_parser::is_ident_start)
                    {
                        out.push((slot_idx, strip_raw_ident(candidate).to_owned()));
                        slot_idx += 1;
                    }
                }
            }
            i = close + 1;
        } else if bytes[i] == b'}' && i + 1 < bytes.len() && bytes[i + 1] == b'}' {
            i += 2;
        } else {
            i += 1;
        }
    }
    out
}

/// Collect value-namespace pattern items (`const`, unit `struct Unit;`, imported unit `enum`
/// variants, and std prelude `None`) visible in the file/enclosing module/enclosing function
/// directly from `tree` (works cold, dirty, and indexed without extra parses).
fn collect_source_value_pat_items(tree: &SyntaxTree, src: &str, fn_node: u32) -> FxHashSet<String> {
    let mut out: FxHashSet<String> = FxHashSet::default();
    out.insert("None".to_owned());

    let mut containers: Vec<u32> = Vec::new();
    let mut cur = tree.nodes[fn_node as usize].parent;
    while cur != u32::MAX && (cur as usize) < tree.nodes.len() {
        let k = tree.nodes[cur as usize].kind;
        if matches!(
            k,
            SyntaxKind::SOURCE_FILE | SyntaxKind::ITEM_LIST | SyntaxKind::BLOCK_EXPR
        ) {
            containers.push(cur);
        }
        cur = tree.nodes[cur as usize].parent;
    }
    if let Some(body) = tree.find_child(fn_node, SyntaxKind::BLOCK_EXPR) {
        containers.push(body);
    }

    let mut enum_unit_variants: FxHashMap<String, Vec<String>> = FxHashMap::default();
    let mut use_nodes: Vec<u32> = Vec::new();

    for container in containers {
        for child in tree.child_nodes(container) {
            let ck = tree.nodes[child as usize].kind;
            match ck {
                SyntaxKind::CONST => {
                    if let Some(name_n) = tree.find_child(child, SyntaxKind::NAME)
                        && let Some(tid) = tree.first_ident_tok(name_n)
                    {
                        let n = tree.tok_text(src, tid);
                        if !n.is_empty() && n != "_" {
                            out.insert(nfc_ident_key(n).into_owned());
                        }
                    }
                }
                SyntaxKind::STRUCT => {
                    // Only unit structs (`struct Unit;`) live in the pattern/value namespace.
                    let is_unit = tree
                        .find_child(child, SyntaxKind::RECORD_FIELD_LIST)
                        .is_none()
                        && tree
                            .find_child(child, SyntaxKind::TUPLE_FIELD_LIST)
                            .is_none();
                    if is_unit
                        && let Some(name_n) = tree.find_child(child, SyntaxKind::NAME)
                        && let Some(tid) = tree.first_ident_tok(name_n)
                    {
                        let n = tree.tok_text(src, tid);
                        if !n.is_empty() {
                            out.insert(nfc_ident_key(n).into_owned());
                        }
                    }
                }
                SyntaxKind::ENUM => {
                    if let Some(name_n) = tree.find_child(child, SyntaxKind::NAME)
                        && let Some(tid) = tree.first_ident_tok(name_n)
                    {
                        let ename = nfc_ident_key(tree.tok_text(src, tid)).into_owned();
                        if let Some(vlist) = tree.find_child(child, SyntaxKind::VARIANT_LIST) {
                            let entry = enum_unit_variants.entry(ename).or_default();
                            for v in tree.child_nodes(vlist) {
                                if tree.nodes[v as usize].kind == SyntaxKind::VARIANT {
                                    let is_unit =
                                        tree.find_child(v, SyntaxKind::RECORD_FIELD_LIST).is_none()
                                            && tree
                                                .find_child(v, SyntaxKind::TUPLE_FIELD_LIST)
                                                .is_none();
                                    if is_unit
                                        && let Some(vn) = tree.find_child(v, SyntaxKind::NAME)
                                        && let Some(vtid) = tree.first_ident_tok(vn)
                                    {
                                        entry.push(
                                            nfc_ident_key(tree.tok_text(src, vtid)).into_owned(),
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
                SyntaxKind::USE => {
                    use_nodes.push(child);
                }
                _ => {}
            }
        }
    }

    if !enum_unit_variants.is_empty() {
        for unode in use_nodes {
            let text = tree.node_text(src, unode);
            collect_use_enum_unit_variants(text, &enum_unit_variants, &mut out);
        }
    }

    out
}

fn collect_use_enum_unit_variants(
    use_text: &str,
    enum_unit_variants: &FxHashMap<String, Vec<String>>,
    out: &mut FxHashSet<String>,
) {
    let lexed = LexedStr::new(Edition::Edition2024, use_text);
    let mut toks: Vec<(SyntaxKind, String)> = Vec::new();
    for i in 0..lexed.len() {
        let k = lexed.kind(i);
        if matches!(k, SyntaxKind::WHITESPACE | SyntaxKind::COMMENT) {
            continue;
        }
        toks.push((k, strip_raw_ident(lexed.text(i)).to_owned()));
    }
    let Some(use_pos) = toks.iter().position(|(k, _)| *k == SyntaxKind::USE_KW) else {
        return;
    };
    let slice = &toks[use_pos + 1..];
    // Handle `use ...::E::*;`, `use ...::E::V;`, `use ...::E::V as X;`, `use ...::E::{A, B as C};`
    // Note: `LexedStr` emits `::` as two adjacent `SyntaxKind::COLON` tokens.
    for i in 0..slice.len() {
        if slice[i].0 != SyntaxKind::IDENT {
            continue;
        }
        let ename = nfc_ident_key(&slice[i].1);
        let Some(variants) = enum_unit_variants.get(ename.as_ref()) else {
            continue;
        };
        if i + 3 >= slice.len()
            || slice[i + 1].0 != SyntaxKind::COLON
            || slice[i + 2].0 != SyntaxKind::COLON
        {
            continue;
        }
        match slice[i + 3].0 {
            SyntaxKind::STAR => {
                for v in variants {
                    out.insert(v.clone());
                }
            }
            SyntaxKind::IDENT => {
                let vname = nfc_ident_key(&slice[i + 3].1);
                if variants.iter().any(|v| v == vname.as_ref()) {
                    if i + 5 < slice.len()
                        && slice[i + 4].0 == SyntaxKind::AS_KW
                        && slice[i + 5].0 == SyntaxKind::IDENT
                    {
                        out.insert(nfc_ident_key(&slice[i + 5].1).into_owned());
                    } else {
                        out.insert(vname.into_owned());
                    }
                }
            }
            SyntaxKind::L_CURLY => {
                let mut k = i + 4;
                while k < slice.len() && slice[k].0 != SyntaxKind::R_CURLY {
                    if slice[k].0 == SyntaxKind::STAR {
                        for v in variants {
                            out.insert(v.clone());
                        }
                    } else if slice[k].0 == SyntaxKind::IDENT {
                        let vname = nfc_ident_key(&slice[k].1);
                        if variants.iter().any(|v| v == vname.as_ref()) {
                            if k + 2 < slice.len()
                                && slice[k + 1].0 == SyntaxKind::AS_KW
                                && slice[k + 2].0 == SyntaxKind::IDENT
                            {
                                out.insert(nfc_ident_key(&slice[k + 2].1).into_owned());
                                k += 3;
                                continue;
                            }
                            out.insert(vname.into_owned());
                        }
                    }
                    k += 1;
                }
            }
            _ => {}
        }
    }
}

#[derive(Clone, Debug)]
struct ShorthandEditInfo {
    /// Span to replace (starts at `ref`/`mut` modifier when `S { mut v }`, otherwise at `v`).
    replace_start: u32,
    replace_len: u32,
    /// Original field name token (raw text, e.g. `v` or `r#type`).
    field_name: String,
    /// Prefix before new binding name (e.g. `""`, `"mut "`, `"ref "`, `"ref mut "`).
    modifiers: String,
}

// ============================================================================
// Lexical Scope Walker with Shadowing & Read/Write Classification
// ============================================================================

#[derive(Clone, Debug)]
struct LocalDecl {
    name: String,
    byte_start: u32,
    byte_len: u32,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum NodeCfgState {
    Active,
    SkipInactive,
    InactiveContainsCursor,
}

struct ScopeWalker<'a> {
    outer_tree: &'a SyntaxTree,
    src: &'a str,
    decls: Vec<LocalDecl>,
    /// Stack of lexical scopes: `nfc_key -> decl_id`
    scopes: Vec<FxHashMap<String, usize>>,
    occ_by_decl: Vec<Vec<LocalOccurrence>>,
    tok_to_decl: FxHashMap<u32, usize>,
    /// Shorthand struct expr/pat field expansions keyed by occurrence `byte_start`.
    shorthand_edits: FxHashMap<u32, ShorthandEditInfo>,
    /// True if any single param list or single pattern branch bound the same identifier twice.
    has_duplicate_binding: bool,
    /// When `true` (used strictly during rename safety verification), also track `{ident}`
    /// implicit format-string captures inside macro `TOKEN_TREE` string literals.
    track_format_captures: bool,
    /// `(string_tok_byte_start, slot_idx, Option<decl_id>)`
    fmt_captures: Vec<(u32, u32, Option<usize>)>,
    /// When `true` (rename verification), unknown macros & `macro_rules!` record all mentioned
    /// identifier keys conservatively instead of guessing whether they are variable expressions.
    strict_macro_mode: bool,
    opaque_macro_idents: FxHashSet<String>,
    has_opaque_macro: bool,
    /// True if any seen identifier retained an uncomposed combining mark after `nfc_ident_key`.
    has_uncomposed_combining: bool,
    /// Source-local + resolver-backed check for `const` / unit `struct` / unit `enum` variant names.
    local_pat_items: FxHashSet<String>,
    extra_pat_item_check: Option<&'a dyn Fn(&str) -> bool>,
    /// Optional cursor byte offset for snapshotting visible lexical locals (completion).
    snapshot_at: Option<u32>,
    snapshot_taken: bool,
    snapshot_names: Vec<String>,
    /// Optional `#[cfg(...)]` active predicate for skipping inactive conditional statements
    /// (e.g. `#[cfg(not(unix))] let x = ...;` shadowing an active `#[cfg(unix)] let x = ...;`).
    cfg_eval: Option<&'a dyn Fn(&str) -> bool>,
    /// Cursor byte offset (prevents skipping the inactive `#[cfg]` stmt the cursor itself sits on).
    cursor_offset: Option<u32>,
    /// True if any walked `LET_STMT` / statement in the enclosing function carried a `#[cfg(...)]`.
    has_cfg_gated_local: bool,
    /// `decl_id`s bound by an inactive `#[cfg(...)]` statement containing `cursor_offset`.
    inactive_cfg_decls: FxHashSet<usize>,
}

impl<'a> ScopeWalker<'a> {
    fn new(
        tree: &'a SyntaxTree,
        src: &'a str,
        local_pat_items: FxHashSet<String>,
        extra_pat_item_check: Option<&'a dyn Fn(&str) -> bool>,
    ) -> Self {
        Self {
            outer_tree: tree,
            src,
            decls: Vec::new(),
            scopes: vec![FxHashMap::default()],
            occ_by_decl: Vec::new(),
            tok_to_decl: FxHashMap::default(),
            shorthand_edits: FxHashMap::default(),
            has_duplicate_binding: false,
            track_format_captures: false,
            fmt_captures: Vec::new(),
            strict_macro_mode: false,
            opaque_macro_idents: FxHashSet::default(),
            has_opaque_macro: false,
            has_uncomposed_combining: false,
            local_pat_items,
            extra_pat_item_check,
            snapshot_at: None,
            snapshot_taken: false,
            snapshot_names: Vec::new(),
            cfg_eval: None,
            cursor_offset: None,
            has_cfg_gated_local: false,
            inactive_cfg_decls: FxHashSet::default(),
        }
    }

    /// Extract inner `#[cfg(...)]` predicate expressions attached directly to `nid`.
    fn node_cfg_exprs(&self, tree: &SyntaxTree, nid: u32) -> (Vec<String>, bool) {
        extract_node_cfg_exprs(tree, self.src, nid, self.cfg_eval)
    }

    /// Classify whether `nid` carries a `#[cfg(...)]` predicate that evaluates to `false`
    /// under `self.cfg_eval`, distinguishing cursor-outside (`SkipInactive`) from
    /// cursor-inside (`InactiveContainsCursor`, which must bind only in an isolated scope so
    /// the inactive declaration never leaks into active code and claims active references).
    fn classify_cfg_node(&mut self, tree: &SyntaxTree, nid: u32) -> NodeCfgState {
        let (cfgs, saw_any_cfg) = self.node_cfg_exprs(tree, nid);
        if !saw_any_cfg {
            return NodeCfgState::Active;
        }
        self.has_cfg_gated_local = true;
        let Some(eval) = self.cfg_eval else {
            return NodeCfgState::Active;
        };
        if !cfgs.iter().any(|expr| !eval(expr)) {
            return NodeCfgState::Active;
        }
        let n = &tree.nodes[nid as usize];
        if let Some(cur) = self.cursor_offset
            && n.byte_start != u32::MAX
            && cur >= n.byte_start
            && cur <= n.byte_end
        {
            return NodeCfgState::InactiveContainsCursor;
        }
        NodeCfgState::SkipInactive
    }

    fn is_value_pat_item(&self, name: &str) -> bool {
        let key = nfc_ident_key(name);
        if self.local_pat_items.contains(key.as_ref()) {
            return true;
        }
        if let Some(check) = self.extra_pat_item_check
            && (check(name) || (key.as_ref() != name && check(key.as_ref())))
        {
            return true;
        }
        false
    }

    fn take_snapshot(&mut self) {
        if self.snapshot_taken {
            return;
        }
        self.snapshot_taken = true;
        let mut seen = FxHashSet::default();
        for scope in self.scopes.iter().rev() {
            for &did in scope.values() {
                let name = &self.decls[did].name;
                if seen.insert(name.as_str()) {
                    self.snapshot_names.push(name.clone());
                }
            }
        }
    }

    fn push_scope(&mut self) {
        self.scopes.push(FxHashMap::default());
    }

    fn pop_scope(&mut self) {
        if self.scopes.len() > 1 {
            self.scopes.pop();
        }
    }

    fn map_outer_tid(&self, tree: &SyntaxTree, tid: u32, byte_start: u32) -> Option<u32> {
        if std::ptr::eq(tree, self.outer_tree) {
            Some(tid)
        } else {
            self.outer_tree.find_token_at(byte_start)
        }
    }

    fn declare_or_merge(
        &mut self,
        tree: &SyntaxTree,
        name: &str,
        tid: u32,
        or_group: Option<&mut FxHashMap<String, usize>>,
    ) {
        if name.is_empty() || name == "_" {
            return;
        }
        let key = nfc_ident_key(name).into_owned();
        if has_combining_mark(&key) {
            self.has_uncomposed_combining = true;
        }
        let tok = tree.tokens[tid as usize];
        let len = tok.byte_end.saturating_sub(tok.byte_start);
        if let Some(group) = or_group {
            if let Some(&existing_id) = group.get(&key) {
                self.occ_by_decl[existing_id].push(LocalOccurrence {
                    byte_start: tok.byte_start,
                    byte_len: len,
                    is_decl: true,
                    kind: HighlightKind::Write,
                });
                if let Some(otid) = self.map_outer_tid(tree, tid, tok.byte_start) {
                    self.tok_to_decl.insert(otid, existing_id);
                }
                if let Some(top) = self.scopes.last_mut() {
                    top.insert(key, existing_id);
                }
                return;
            }
            let id = self.decls.len();
            self.decls.push(LocalDecl {
                name: name.to_owned(),
                byte_start: tok.byte_start,
                byte_len: len,
            });
            self.occ_by_decl.push(vec![LocalOccurrence {
                byte_start: tok.byte_start,
                byte_len: len,
                is_decl: true,
                kind: HighlightKind::Write,
            }]);
            if let Some(otid) = self.map_outer_tid(tree, tid, tok.byte_start) {
                self.tok_to_decl.insert(otid, id);
            }
            group.insert(key.clone(), id);
            if let Some(top) = self.scopes.last_mut() {
                top.insert(key, id);
            }
            return;
        }
        self.declare(tree, name, tid);
    }

    fn declare(&mut self, tree: &SyntaxTree, name: &str, tid: u32) {
        if name.is_empty() || name == "_" {
            return;
        }
        let key = nfc_ident_key(name).into_owned();
        if has_combining_mark(&key) {
            self.has_uncomposed_combining = true;
        }
        let tok = tree.tokens[tid as usize];
        let id = self.decls.len();
        let len = tok.byte_end.saturating_sub(tok.byte_start);
        self.decls.push(LocalDecl {
            name: name.to_owned(),
            byte_start: tok.byte_start,
            byte_len: len,
        });
        self.occ_by_decl.push(vec![LocalOccurrence {
            byte_start: tok.byte_start,
            byte_len: len,
            is_decl: true,
            kind: HighlightKind::Write,
        }]);
        if let Some(otid) = self.map_outer_tid(tree, tid, tok.byte_start) {
            self.tok_to_decl.insert(otid, id);
        }
        if let Some(top) = self.scopes.last_mut() {
            top.insert(key, id);
        }
    }

    fn lookup(&self, name: &str) -> Option<usize> {
        let key = nfc_ident_key(name);
        for scope in self.scopes.iter().rev() {
            if let Some(&id) = scope.get(key.as_ref()) {
                return Some(id);
            }
        }
        None
    }

    fn record_use(&mut self, tree: &SyntaxTree, tid: u32, name: &str, kind: HighlightKind) {
        if let Some(decl_id) = self.lookup(name) {
            let tok = tree.tokens[tid as usize];
            let len = tok.byte_end.saturating_sub(tok.byte_start);
            self.occ_by_decl[decl_id].push(LocalOccurrence {
                byte_start: tok.byte_start,
                byte_len: len,
                is_decl: false,
                kind,
            });
            if let Some(otid) = self.map_outer_tid(tree, tid, tok.byte_start) {
                self.tok_to_decl.insert(otid, decl_id);
            }
        }
    }

    fn walk_fn(&mut self, fn_node: u32) {
        self.walk_fn_in(self.outer_tree, fn_node);
    }

    fn walk_fn_in(&mut self, tree: &SyntaxTree, fn_node: u32) {
        self.push_scope();
        if let Some(pl) = tree.find_child(fn_node, SyntaxKind::PARAM_LIST) {
            let mut param_names: FxHashSet<String> = FxHashSet::default();
            for child in tree.child_nodes(pl) {
                match tree.nodes[child as usize].kind {
                    SyntaxKind::SELF_PARAM => {
                        if let Some(tid) = Self::first_ident_or_self_tok_in(tree, child) {
                            if !param_names.insert("self".to_owned()) {
                                self.has_duplicate_binding = true;
                            }
                            self.declare(tree, "self", tid);
                        }
                    }
                    SyntaxKind::PARAM => {
                        // First non-attr child before `:` is the parameter pattern.
                        for c in tree.child_nodes(child) {
                            let k = tree.nodes[c as usize].kind;
                            if k != SyntaxKind::ATTR {
                                self.walk_pat_inner_in(tree, c, None, &mut param_names, false);
                                break;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        if let Some(body) = tree.find_child(fn_node, SyntaxKind::BLOCK_EXPR) {
            self.walk_node_in(tree, body);
        }
        self.pop_scope();
    }

    fn walk_pat_in(&mut self, tree: &SyntaxTree, pat_node: u32) {
        let mut branch_names: FxHashSet<String> = FxHashSet::default();
        self.walk_pat_inner_in(tree, pat_node, None, &mut branch_names, false);
    }

    fn walk_pat_inner_in(
        &mut self,
        tree: &SyntaxTree,
        pat_node: u32,
        mut or_group: Option<&mut FxHashMap<String, usize>>,
        branch_names: &mut FxHashSet<String>,
        in_shorthand_record_field: bool,
    ) {
        let kind = tree.nodes[pat_node as usize].kind;
        match kind {
            SyntaxKind::IDENT_PAT => {
                let mut has_ref = false;
                let mut has_mut = false;
                let mut has_at = false;
                for &ch in &tree.nodes[pat_node as usize].children {
                    if let Child::Tok(t) = ch {
                        match tree.tokens[t as usize].kind {
                            SyntaxKind::REF_KW => has_ref = true,
                            SyntaxKind::MUT_KW => has_mut = true,
                            SyntaxKind::AT => has_at = true,
                            _ => {}
                        }
                    }
                }
                if let Some(name_node) = tree.find_child(pat_node, SyntaxKind::NAME)
                    && let Some(tid) = Self::first_ident_or_self_tok_in(tree, name_node)
                {
                    let name = tree.tok_text(self.src, tid).to_owned();
                    let is_bare_value_pat = !has_ref
                        && !has_mut
                        && !has_at
                        && !in_shorthand_record_field
                        && self.is_value_pat_item(&name);
                    if !is_bare_value_pat {
                        let key = nfc_ident_key(&name).into_owned();
                        if !name.is_empty() && name != "_" && !branch_names.insert(key) {
                            self.has_duplicate_binding = true;
                        }
                        self.declare_or_merge(tree, &name, tid, or_group.as_deref_mut());
                        if in_shorthand_record_field {
                            let tok = tree.tokens[tid as usize];
                            let pat_n = &tree.nodes[pat_node as usize];
                            let replace_start = if (has_ref || has_mut)
                                && pat_n.byte_start != u32::MAX
                                && pat_n.byte_start <= tok.byte_start
                            {
                                pat_n.byte_start
                            } else {
                                tok.byte_start
                            };
                            let modifiers = match (has_ref, has_mut) {
                                (true, true) => "ref mut ".to_owned(),
                                (true, false) => "ref ".to_owned(),
                                (false, true) => "mut ".to_owned(),
                                (false, false) => String::new(),
                            };
                            self.shorthand_edits.insert(
                                tok.byte_start,
                                ShorthandEditInfo {
                                    replace_start,
                                    replace_len: tok.byte_end.saturating_sub(replace_start),
                                    field_name: tree.raw_tok_text(self.src, tid).to_owned(),
                                    modifiers,
                                },
                            );
                        }
                    }
                }
                // Handle `x @ SubPat`
                for c in tree.child_nodes(pat_node) {
                    if tree.nodes[c as usize].kind != SyntaxKind::NAME {
                        self.walk_pat_inner_in(
                            tree,
                            c,
                            or_group.as_deref_mut(),
                            branch_names,
                            false,
                        );
                    }
                }
            }
            SyntaxKind::RECORD_PAT => {
                if let Some(fl) = tree.find_child(pat_node, SyntaxKind::RECORD_PAT_FIELD_LIST) {
                    for f in tree.child_nodes(fl) {
                        if tree.nodes[f as usize].kind == SyntaxKind::RECORD_PAT_FIELD {
                            let has_colon = tree.nodes[f as usize].children.iter().any(|ch| {
                                matches!(*ch, Child::Tok(t) if tree.tokens[t as usize].kind == SyntaxKind::COLON)
                            });
                            // `Foo { a: b }` has NAME_REF + COLON + PAT; shorthand `Foo { [ref] [mut] a }` has IDENT_PAT!
                            for c in tree.child_nodes(f) {
                                if tree.nodes[c as usize].kind != SyntaxKind::NAME_REF {
                                    self.walk_pat_inner_in(
                                        tree,
                                        c,
                                        or_group.as_deref_mut(),
                                        branch_names,
                                        !has_colon,
                                    );
                                }
                            }
                        }
                    }
                }
            }
            SyntaxKind::OR_PAT => {
                let outer_names = branch_names.clone();
                let mut merged_names = outer_names.clone();
                if let Some(existing) = or_group {
                    for c in tree.child_nodes(pat_node) {
                        if tree.nodes[c as usize].kind != SyntaxKind::PATH {
                            let mut arm_names = outer_names.clone();
                            self.walk_pat_inner_in(tree, c, Some(existing), &mut arm_names, false);
                            merged_names.extend(arm_names);
                        }
                    }
                } else {
                    let mut shared: FxHashMap<String, usize> = FxHashMap::default();
                    for c in tree.child_nodes(pat_node) {
                        if tree.nodes[c as usize].kind != SyntaxKind::PATH {
                            let mut arm_names = outer_names.clone();
                            self.walk_pat_inner_in(
                                tree,
                                c,
                                Some(&mut shared),
                                &mut arm_names,
                                false,
                            );
                            merged_names.extend(arm_names);
                        }
                    }
                }
                *branch_names = merged_names;
            }
            SyntaxKind::TUPLE_STRUCT_PAT
            | SyntaxKind::TUPLE_PAT
            | SyntaxKind::SLICE_PAT
            | SyntaxKind::REF_PAT
            | SyntaxKind::PAREN_PAT
            | SyntaxKind::BOX_PAT => {
                for c in tree.child_nodes(pat_node) {
                    if tree.nodes[c as usize].kind != SyntaxKind::PATH {
                        self.walk_pat_inner_in(
                            tree,
                            c,
                            or_group.as_deref_mut(),
                            branch_names,
                            false,
                        );
                    }
                }
            }
            SyntaxKind::MACRO_PAT | SyntaxKind::MACRO_CALL => {
                let mc_node = if kind == SyntaxKind::MACRO_PAT {
                    tree.find_child(pat_node, SyntaxKind::MACRO_CALL)
                        .unwrap_or(pat_node)
                } else {
                    pat_node
                };
                if let Some(tt) = tree.find_child(mc_node, SyntaxKind::TOKEN_TREE) {
                    let mut toks: Vec<u32> = Vec::new();
                    let mut stack = vec![tt];
                    while let Some(nid) = stack.pop() {
                        for &ch in tree.nodes[nid as usize].children.iter().rev() {
                            match ch {
                                Child::Node(cid) => stack.push(cid),
                                Child::Tok(tid) => toks.push(tid),
                            }
                        }
                    }
                    for (idx, &tid) in toks.iter().enumerate() {
                        let tok = tree.tokens[tid as usize];
                        if tok.kind != SyntaxKind::IDENT {
                            continue;
                        }
                        let prev_k = toks[..idx]
                            .iter()
                            .rev()
                            .map(|&t| tree.tokens[t as usize].kind)
                            .find(|k| !k.is_trivia());
                        let next_k = toks[idx + 1..]
                            .iter()
                            .map(|&t| tree.tokens[t as usize].kind)
                            .find(|k| !k.is_trivia());
                        if matches!(prev_k, Some(SyntaxKind::COLON2 | SyntaxKind::DOT))
                            || matches!(
                                next_k,
                                Some(SyntaxKind::COLON2 | SyntaxKind::BANG | SyntaxKind::COLON)
                            )
                        {
                            continue;
                        }
                        let name = tree.tok_text(self.src, tid).to_owned();
                        if name.is_empty()
                            || name == "_"
                            || !name
                                .chars()
                                .next()
                                .is_some_and(|c| c.is_lowercase() || c == '_')
                            || self.is_value_pat_item(&name)
                        {
                            continue;
                        }
                        let key = nfc_ident_key(&name).into_owned();
                        if !branch_names.insert(key) {
                            self.has_duplicate_binding = true;
                        }
                        self.declare_or_merge(tree, &name, tid, or_group.as_deref_mut());
                    }
                }
            }
            _ => {}
        }
    }

    fn walk_node_in(&mut self, tree: &SyntaxTree, nid: u32) {
        if let Some(target) = self.snapshot_at {
            if self.snapshot_taken {
                return;
            }
            let n = &tree.nodes[nid as usize];
            if n.byte_start != u32::MAX && n.byte_start >= target {
                self.take_snapshot();
                return;
            }
        }
        let kind = tree.nodes[nid as usize].kind;
        match kind {
            SyntaxKind::BLOCK_EXPR => {
                self.push_scope();
                for c in tree.child_nodes(nid) {
                    self.walk_node_in(tree, c);
                }
                if let Some(target) = self.snapshot_at {
                    let n = &tree.nodes[nid as usize];
                    if !self.snapshot_taken
                        && n.byte_start != u32::MAX
                        && n.byte_start <= target
                        && target <= n.byte_end
                    {
                        self.take_snapshot();
                    }
                }
                self.pop_scope();
            }
            SyntaxKind::LET_STMT => {
                let cfg_state = self.classify_cfg_node(tree, nid);
                if cfg_state == NodeCfgState::SkipInactive {
                    return;
                }
                // CRITICAL for Rust shadowing: walk the RHS initializer BEFORE binding the LHS pattern!
                let mut pat = None;
                let mut seen_eq = false;
                let mut rhs = None;
                let mut let_else = None;
                for &ch in &tree.nodes[nid as usize].children {
                    match ch {
                        Child::Tok(tid) if tree.tokens[tid as usize].kind == SyntaxKind::EQ => {
                            seen_eq = true;
                        }
                        Child::Node(cid) => {
                            let ck = tree.nodes[cid as usize].kind;
                            if ck == SyntaxKind::ATTR {
                                continue;
                            }
                            if ck == SyntaxKind::LET_ELSE {
                                let_else = Some(cid);
                            } else if !seen_eq {
                                if pat.is_none() {
                                    pat = Some(cid);
                                }
                            } else if rhs.is_none() {
                                rhs = Some(cid);
                            }
                        }
                        _ => {}
                    }
                }
                if let Some(r) = rhs {
                    self.walk_node_in(tree, r);
                }
                if let Some(le) = let_else {
                    self.walk_node_in(tree, le);
                }
                if let Some(p) = pat {
                    if cfg_state == NodeCfgState::InactiveContainsCursor {
                        // Bind pattern in an isolated scope and immediately pop so an inactive
                        // `#[cfg]` local declaration NEVER shadows active bindings or claims
                        // subsequent active references.
                        self.push_scope();
                        let prev_decls = self.decls.len();
                        self.walk_pat_in(tree, p);
                        for id in prev_decls..self.decls.len() {
                            self.inactive_cfg_decls.insert(id);
                        }
                        self.pop_scope();
                    } else {
                        self.walk_pat_in(tree, p);
                    }
                }
            }
            SyntaxKind::FOR_EXPR => {
                let mut pat = None;
                let mut iter_expr = None;
                let mut body = None;
                let mut seen_in = false;
                for &ch in &tree.nodes[nid as usize].children {
                    match ch {
                        Child::Tok(tid) if tree.tokens[tid as usize].kind == SyntaxKind::IN_KW => {
                            seen_in = true;
                        }
                        Child::Node(cid) => {
                            let ck = tree.nodes[cid as usize].kind;
                            if matches!(ck, SyntaxKind::ATTR | SyntaxKind::LABEL) {
                                continue;
                            }
                            if !seen_in {
                                if pat.is_none() {
                                    pat = Some(cid);
                                }
                            } else if iter_expr.is_none() {
                                iter_expr = Some(cid);
                            } else {
                                body = Some(cid);
                            }
                        }
                        _ => {}
                    }
                }
                if let Some(ie) = iter_expr {
                    self.walk_node_in(tree, ie);
                }
                self.push_scope();
                if let Some(p) = pat {
                    self.walk_pat_in(tree, p);
                }
                if let Some(b) = body {
                    self.walk_node_in(tree, b);
                }
                self.pop_scope();
            }
            SyntaxKind::IF_EXPR => {
                let mut before_else: Vec<u32> = Vec::new();
                let mut after_else: Vec<u32> = Vec::new();
                let mut seen_else = false;
                for &ch in &tree.nodes[nid as usize].children {
                    match ch {
                        Child::Tok(tid)
                            if tree.tokens[tid as usize].kind == SyntaxKind::ELSE_KW =>
                        {
                            seen_else = true;
                        }
                        Child::Node(cid) => {
                            if tree.nodes[cid as usize].kind == SyntaxKind::ATTR {
                                continue;
                            }
                            if seen_else {
                                after_else.push(cid);
                            } else {
                                before_else.push(cid);
                            }
                        }
                        _ => {}
                    }
                }
                self.push_scope();
                for c in before_else {
                    self.walk_node_in(tree, c);
                }
                self.pop_scope();
                for c in after_else {
                    self.walk_node_in(tree, c);
                }
            }
            SyntaxKind::WHILE_EXPR => {
                self.push_scope();
                for c in tree.child_nodes(nid) {
                    self.walk_node_in(tree, c);
                }
                self.pop_scope();
            }
            SyntaxKind::LET_EXPR => {
                let mut pat = None;
                let mut seen_eq = false;
                let mut rhs = None;
                for &ch in &tree.nodes[nid as usize].children {
                    match ch {
                        Child::Tok(tid) if tree.tokens[tid as usize].kind == SyntaxKind::EQ => {
                            seen_eq = true;
                        }
                        Child::Node(cid) => {
                            if !seen_eq && pat.is_none() {
                                pat = Some(cid);
                            } else if seen_eq && rhs.is_none() {
                                rhs = Some(cid);
                            }
                        }
                        _ => {}
                    }
                }
                if let Some(r) = rhs {
                    self.walk_node_in(tree, r);
                }
                if let Some(p) = pat {
                    self.walk_pat_in(tree, p);
                }
            }
            SyntaxKind::MATCH_ARM => {
                self.push_scope();
                let mut kids = tree.child_nodes(nid).peekable();
                while let Some(&c) = kids.peek() {
                    if tree.nodes[c as usize].kind == SyntaxKind::ATTR {
                        kids.next();
                    } else {
                        break;
                    }
                }
                if let Some(pat) = kids.next() {
                    self.walk_pat_in(tree, pat);
                }
                for rest in kids {
                    self.walk_node_in(tree, rest);
                }
                self.pop_scope();
            }
            SyntaxKind::CLOSURE_EXPR => {
                self.push_scope();
                if let Some(pl) = tree.find_child(nid, SyntaxKind::PARAM_LIST) {
                    let mut param_names: FxHashSet<String> = FxHashSet::default();
                    for param in tree.child_nodes(pl) {
                        if tree.nodes[param as usize].kind == SyntaxKind::PARAM
                            && let Some(pat) = tree
                                .child_nodes(param)
                                .find(|&c| tree.nodes[c as usize].kind != SyntaxKind::ATTR)
                        {
                            self.walk_pat_inner_in(tree, pat, None, &mut param_names, false);
                        }
                    }
                }
                for c in tree.child_nodes(nid) {
                    if tree.nodes[c as usize].kind != SyntaxKind::PARAM_LIST {
                        self.walk_node_in(tree, c);
                    }
                }
                self.pop_scope();
            }
            SyntaxKind::PATH_EXPR => {
                // Only single-segment relative paths (`x`, `self`) can refer to a local variable!
                if let Some(path) = tree.find_child(nid, SyntaxKind::PATH)
                    && tree.find_child(path, SyntaxKind::PATH).is_none()
                    && let Some(seg) = tree.find_child(path, SyntaxKind::PATH_SEGMENT)
                    && let Some(tid) = Self::first_ident_or_self_tok_in(tree, seg)
                {
                    let name = tree.tok_text(self.src, tid).to_owned();
                    let kind = Self::classify_use_kind_in(tree, nid);
                    self.record_use(tree, tid, &name, kind);
                }
            }
            SyntaxKind::RECORD_EXPR_FIELD => {
                let has_colon = tree.nodes[nid as usize].children.iter().any(|ch| {
                    matches!(*ch, Child::Tok(t) if tree.tokens[t as usize].kind == SyntaxKind::COLON)
                });
                for c in tree.child_nodes(nid) {
                    let ck = tree.nodes[c as usize].kind;
                    if ck != SyntaxKind::NAME_REF {
                        if !has_colon
                            && ck == SyntaxKind::PATH_EXPR
                            && let Some(tid) = Self::first_ident_or_self_tok_in(tree, c)
                        {
                            let tok = tree.tokens[tid as usize];
                            self.shorthand_edits.insert(
                                tok.byte_start,
                                ShorthandEditInfo {
                                    replace_start: tok.byte_start,
                                    replace_len: tok.byte_end.saturating_sub(tok.byte_start),
                                    field_name: tree.raw_tok_text(self.src, tid).to_owned(),
                                    modifiers: String::new(),
                                },
                            );
                        }
                        self.walk_node_in(tree, c);
                    }
                }
            }
            SyntaxKind::MACRO_CALL => {
                self.walk_macro_call_in(tree, nid);
            }
            SyntaxKind::MACRO_RULES => {
                if self.strict_macro_mode
                    && let Some(tt) = tree.find_child(nid, SyntaxKind::TOKEN_TREE)
                {
                    self.collect_opaque_macro_idents_in(tree, tt);
                }
            }
            SyntaxKind::TOKEN_TREE => {
                if self.strict_macro_mode {
                    self.collect_opaque_macro_idents_in(tree, nid);
                } else {
                    self.walk_token_tree_permissive_in(tree, nid);
                }
            }
            SyntaxKind::FN
            | SyntaxKind::STRUCT
            | SyntaxKind::ENUM
            | SyntaxKind::IMPL
            | SyntaxKind::TRAIT => {
                // Nested items do not capture outer local variables in Rust.
            }
            _ => {
                for c in tree.child_nodes(nid) {
                    self.walk_node_in(tree, c);
                }
            }
        }
    }

    fn macro_call_name(&self, tree: &SyntaxTree, macro_call_nid: u32) -> Option<String> {
        let path = tree.find_child(macro_call_nid, SyntaxKind::PATH)?;
        // Last segment of the macro path (e.g. `std::println` -> `println`).
        let mut last_ident: Option<String> = None;
        fn walk_path(tree: &SyntaxTree, src: &str, nid: u32, last: &mut Option<String>) {
            for &ch in &tree.nodes[nid as usize].children {
                match ch {
                    Child::Tok(tid) if tree.tokens[tid as usize].kind == SyntaxKind::IDENT => {
                        *last = Some(tree.tok_text(src, tid).to_owned());
                    }
                    Child::Node(cid) => walk_path(tree, src, cid, last),
                    _ => {}
                }
            }
        }
        walk_path(tree, self.src, path, &mut last_ident);
        last_ident
    }

    fn walk_macro_call_in(&mut self, tree: &SyntaxTree, nid: u32) {
        let Some(tt) = tree.find_child(nid, SyntaxKind::TOKEN_TREE) else {
            return;
        };
        let mac_name = self.macro_call_name(tree, nid).unwrap_or_default();

        // Category 1: non-evaluating literal/metadata macros never bind or read local variables.
        if crate::std_tables::is_non_eval_builtin_macro(&mac_name) {
            return;
        }

        // Category 2: known standard format macros (`fmt_arg_idx` = index of format string arg).
        let fmt_arg_idx = crate::std_tables::std_format_macro_fmt_arg_index(&mac_name);
        if let Some(fmt_idx) = fmt_arg_idx {
            let args = Self::split_tt_args_in(tree, tt, false);
            let mut explicit_fmt_names: FxHashSet<String> = FxHashSet::default();
            let mut expr_spans: Vec<(u32, u32)> = Vec::new();

            for (idx, &(a_start, a_end)) in args.iter().enumerate() {
                if idx == fmt_idx {
                    continue;
                }
                if idx > fmt_idx
                    && let Some((label, rhs_start, rhs_end)) =
                        self.split_named_format_arg(a_start, a_end)
                {
                    explicit_fmt_names.insert(nfc_ident_key(&label).into_owned());
                    expr_spans.push((rhs_start, rhs_end));
                } else {
                    expr_spans.push((a_start, a_end));
                }
            }

            if let Some(&(fs, fe)) = args.get(fmt_idx) {
                let raw_slice = self.src.get(fs as usize..fe as usize).unwrap_or("").trim();
                let lexed = LexedStr::new(Edition::Edition2024, raw_slice);
                let mut str_toks = Vec::new();
                for i in 0..lexed.len() {
                    let k = lexed.kind(i);
                    if !matches!(k, SyntaxKind::WHITESPACE | SyntaxKind::COMMENT) {
                        str_toks.push((k, i));
                    }
                }
                if str_toks.len() == 1 && str_toks[0].0 == SyntaxKind::STRING {
                    if self.track_format_captures {
                        let raw_lit = lexed.text(str_toks[0].1);
                        if let Some(unescaped) = rsym_parser::unescape_rust_string_literal(raw_lit)
                        {
                            for (slot_idx, cap_name) in parse_format_string_captures(&unescaped) {
                                let cap_key = nfc_ident_key(&cap_name);
                                if !explicit_fmt_names.contains(cap_key.as_ref()) {
                                    let resolved = self.lookup(&cap_name);
                                    self.fmt_captures.push((fs, slot_idx, resolved));
                                }
                            }
                        } else {
                            self.has_opaque_macro = true;
                        }
                    }
                } else {
                    if self.strict_macro_mode {
                        self.has_opaque_macro = true;
                    }
                    expr_spans.push((fs, fe));
                }
            }

            for (es, ee) in expr_spans {
                let sub = SyntaxTree::build_expr_for_slice(self.src, es, ee);
                if !sub.nodes.is_empty() {
                    self.walk_node_in(&sub, 0);
                }
            }
            return;
        }

        // Category 3: known pure-expression macros (`dbg!`, `vec!`).
        if matches!(mac_name.as_str(), "dbg" | "vec") {
            let allow_semi = mac_name == "vec";
            for (es, ee) in Self::split_tt_args_in(tree, tt, allow_semi) {
                let sub = SyntaxTree::build_expr_for_slice(self.src, es, ee);
                if !sub.nodes.is_empty() {
                    self.walk_node_in(&sub, 0);
                }
            }
            return;
        }

        // Category 4: unknown / user-defined macros.
        if self.strict_macro_mode {
            self.collect_opaque_macro_idents_in(tree, tt);
        } else {
            self.walk_token_tree_permissive_in(tree, tt);
        }
    }

    /// Split a macro `TOKEN_TREE`'s direct contents (excluding outer delimiter tokens) by top-level
    /// `,` (and optionally `;` for `vec![e; n]`) into trimmed non-empty `(byte_start, byte_end)` spans.
    fn split_tt_args_in(tree: &SyntaxTree, tt_nid: u32, split_semi: bool) -> Vec<(u32, u32)> {
        let children = &tree.nodes[tt_nid as usize].children;
        if children.len() < 2 {
            return Vec::new();
        }
        let inner = &children[1..children.len() - 1];
        let mut out = Vec::new();
        let mut cur_start: Option<u32> = None;
        let mut cur_end: u32 = 0;

        for &ch in inner {
            let (is_sep, cs, ce) = match ch {
                Child::Tok(tid) => {
                    let t = tree.tokens[tid as usize];
                    let sep = t.kind == SyntaxKind::COMMA
                        || (split_semi && t.kind == SyntaxKind::SEMICOLON);
                    (sep, t.byte_start, t.byte_end)
                }
                Child::Node(cid) => {
                    let n = &tree.nodes[cid as usize];
                    (false, n.byte_start, n.byte_end)
                }
            };
            if is_sep {
                if let Some(s) = cur_start.take()
                    && s < cur_end
                {
                    out.push((s, cur_end));
                }
                continue;
            }
            if cs != u32::MAX && cs < ce {
                if cur_start.is_none() {
                    cur_start = Some(cs);
                }
                cur_end = ce;
            }
        }
        if let Some(s) = cur_start
            && s < cur_end
        {
            out.push((s, cur_end));
        }
        out
    }

    /// Detect `ident = expr` explicit named argument in format macros (e.g. `println!("{a}", a = a)`).
    fn split_named_format_arg(&self, a_start: u32, a_end: u32) -> Option<(String, u32, u32)> {
        let slice = self.src.get(a_start as usize..a_end as usize)?;
        let lexed = LexedStr::new(Edition::Edition2024, slice);
        let mut non_trivia = (0..lexed.len())
            .filter(|&i| !matches!(lexed.kind(i), SyntaxKind::WHITESPACE | SyntaxKind::COMMENT));
        let first = non_trivia.next()?;
        let second = non_trivia.next()?;
        if lexed.kind(first) != SyntaxKind::IDENT || lexed.kind(second) != SyntaxKind::EQ {
            return None;
        }
        let rhs_first = non_trivia.next()?;
        let rhs_start = a_start + lexed.text_range(rhs_first).start as u32;
        Some((
            strip_raw_ident(lexed.text(first)).to_owned(),
            rhs_start,
            a_end,
        ))
    }

    fn collect_opaque_macro_idents_in(&mut self, tree: &SyntaxTree, nid: u32) {
        for &ch in &tree.nodes[nid as usize].children {
            match ch {
                Child::Tok(tid) => {
                    let tok = tree.tokens[tid as usize];
                    if matches!(tok.kind, SyntaxKind::IDENT | SyntaxKind::SELF_KW) {
                        let key = nfc_ident_key(tree.tok_text(self.src, tid)).into_owned();
                        if has_combining_mark(&key) {
                            self.has_uncomposed_combining = true;
                        }
                        self.opaque_macro_idents.insert(key);
                    } else if tok.kind == SyntaxKind::STRING
                        && let Some(unescaped) = rsym_parser::unescape_rust_string_literal(
                            tree.raw_tok_text(self.src, tid),
                        )
                    {
                        for (_, cap) in parse_format_string_captures(&unescaped) {
                            self.opaque_macro_idents
                                .insert(nfc_ident_key(&cap).into_owned());
                        }
                    }
                }
                Child::Node(cid) => self.collect_opaque_macro_idents_in(tree, cid),
            }
        }
    }

    fn walk_token_tree_permissive_in(&mut self, tree: &SyntaxTree, nid: u32) {
        for &ch in &tree.nodes[nid as usize].children {
            match ch {
                Child::Tok(tid) => {
                    let tok = tree.tokens[tid as usize];
                    if matches!(tok.kind, SyntaxKind::IDENT | SyntaxKind::SELF_KW) {
                        let prev_bad = tid > 0
                            && matches!(
                                tree.tokens[(tid - 1) as usize].kind,
                                SyntaxKind::DOT | SyntaxKind::COLON2
                            );
                        let next_bad = ((tid + 1) as usize) < tree.tokens.len()
                            && matches!(
                                tree.tokens[(tid + 1) as usize].kind,
                                SyntaxKind::BANG | SyntaxKind::COLON2
                            );
                        if !prev_bad && !next_bad {
                            let name = tree.tok_text(self.src, tid).to_owned();
                            self.record_use(tree, tid, &name, HighlightKind::Read);
                        }
                    }
                }
                Child::Node(cid) => self.walk_node_in(tree, cid),
            }
        }
    }

    fn classify_use_kind_in(tree: &SyntaxTree, path_expr_node: u32) -> HighlightKind {
        let mut cur = path_expr_node;
        while cur != u32::MAX {
            let parent = tree.nodes[cur as usize].parent;
            if parent == u32::MAX {
                break;
            }
            let pkind = tree.nodes[parent as usize].kind;
            if pkind == SyntaxKind::BIN_EXPR
                && tree.child_nodes(parent).next() == Some(cur)
                && Self::is_assignment_bin_expr_in(tree, parent)
            {
                return HighlightKind::Write;
            }
            if pkind == SyntaxKind::REF_EXPR && Self::has_mut_token_in(tree, parent) {
                return HighlightKind::Write;
            }
            if matches!(
                pkind,
                SyntaxKind::FIELD_EXPR | SyntaxKind::INDEX_EXPR | SyntaxKind::PAREN_EXPR
            ) && tree.child_nodes(parent).next() == Some(cur)
            {
                cur = parent;
                continue;
            }
            break;
        }
        HighlightKind::Read
    }

    fn is_assignment_bin_expr_in(tree: &SyntaxTree, bin_node: u32) -> bool {
        for &c in &tree.nodes[bin_node as usize].children {
            if let Child::Tok(tid) = c {
                let k = tree.tokens[tid as usize].kind;
                if matches!(
                    k,
                    SyntaxKind::EQ
                        | SyntaxKind::PLUSEQ
                        | SyntaxKind::MINUSEQ
                        | SyntaxKind::STAREQ
                        | SyntaxKind::SLASHEQ
                        | SyntaxKind::PERCENTEQ
                        | SyntaxKind::AMPEQ
                        | SyntaxKind::PIPEEQ
                        | SyntaxKind::CARETEQ
                        | SyntaxKind::SHLEQ
                        | SyntaxKind::SHREQ
                ) {
                    return true;
                }
            }
        }
        false
    }

    fn has_mut_token_in(tree: &SyntaxTree, ref_node: u32) -> bool {
        tree.nodes[ref_node as usize]
            .children
            .iter()
            .any(|c| matches!(*c, Child::Tok(tid) if tree.tokens[tid as usize].kind == SyntaxKind::MUT_KW))
    }

    fn first_ident_or_self_tok_in(tree: &SyntaxTree, nid: u32) -> Option<u32> {
        for &c in &tree.nodes[nid as usize].children {
            match c {
                Child::Tok(tid)
                    if matches!(
                        tree.tokens[tid as usize].kind,
                        SyntaxKind::IDENT | SyntaxKind::SELF_KW
                    ) =>
                {
                    return Some(tid);
                }
                Child::Node(cid) => {
                    if let Some(t) = Self::first_ident_or_self_tok_in(tree, cid) {
                        return Some(t);
                    }
                }
                _ => {}
            }
        }
        None
    }
}

/// If `byte_offset` in `src` lies on a local variable (declaration or reference), return
/// all lexical-scope occurrences (respecting Rust shadowing and Read/Write kinds).
pub fn resolve_local_variable(src: &str, byte_offset: u32) -> Option<LocalVarResolution> {
    let tree = SyntaxTree::build_for_offset(src, byte_offset);
    resolve_local_in_tree(&tree, src, byte_offset)
}

/// Resolve a local variable reusing an already-built `SyntaxTree`.
/// Run `ScopeWalker` ONCE over `fn_node` and return a compact bitset of token IDs that resolve
/// to a lexical local binding inside `fn_node`. Enables O(1) local-variable checks across all
/// call sites in a function body with minimal transient memory (~2 KiB for a 16k-token fn).
pub(crate) fn collect_local_token_ids_in_fn(
    tree: &SyntaxTree,
    src: &str,
    fn_node: u32,
) -> Vec<u64> {
    let local_pat_items = collect_source_value_pat_items(tree, src, fn_node);
    let mut walker = ScopeWalker::new(tree, src, local_pat_items, None);
    walker.walk_fn(fn_node);
    let mut bits = vec![0u64; tree.tokens.len().div_ceil(64)];
    for &tid in walker.tok_to_decl.keys() {
        let idx = (tid as usize) >> 6;
        if let Some(word) = bits.get_mut(idx) {
            *word |= 1u64 << (tid & 63);
        }
    }
    bits
}

pub(crate) fn resolve_local_in_tree(
    tree: &SyntaxTree,
    src: &str,
    byte_offset: u32,
) -> Option<LocalVarResolution> {
    resolve_local_in_tree_with(tree, src, byte_offset, None)
}

pub(crate) fn resolve_local_in_tree_with(
    tree: &SyntaxTree,
    src: &str,
    byte_offset: u32,
    extra_pat_item_check: Option<&dyn Fn(&str) -> bool>,
) -> Option<LocalVarResolution> {
    resolve_local_in_tree_with_cfg(tree, src, byte_offset, extra_pat_item_check, None)
}

pub(crate) fn resolve_local_in_tree_with_cfg(
    tree: &SyntaxTree,
    src: &str,
    byte_offset: u32,
    extra_pat_item_check: Option<&dyn Fn(&str) -> bool>,
    cfg_eval: Option<&dyn Fn(&str) -> bool>,
) -> Option<LocalVarResolution> {
    let tid = tree.find_token_at(byte_offset)?;
    let tok = tree.tokens[tid as usize];
    if !matches!(tok.kind, SyntaxKind::IDENT | SyntaxKind::SELF_KW) {
        return None;
    }
    let fn_node = tree.enclosing_fn(tok.parent)?;
    // Skip if cursor is directly on the function's own name (`fn foo`)!
    if let Some(fn_name_node) = tree.find_child(fn_node, SyntaxKind::NAME)
        && tok.parent == fn_name_node
    {
        return None;
    }

    let local_pat_items = collect_source_value_pat_items(tree, src, fn_node);
    let mut walker = ScopeWalker::new(tree, src, local_pat_items, extra_pat_item_check);
    walker.cfg_eval = cfg_eval;
    walker.cursor_offset = Some(byte_offset);
    walker.walk_fn(fn_node);

    let &decl_id = walker.tok_to_decl.get(&tid)?;
    let decl = &walker.decls[decl_id];
    let mut occs = walker.occ_by_decl[decl_id].clone();
    sort_dedup_local_occs(&mut occs);

    let cursor_decl_inactive_cfg = walker.inactive_cfg_decls.contains(&decl_id);
    Some(LocalVarResolution {
        name: decl.name.clone(),
        decl_start: decl.byte_start,
        decl_len: decl.byte_len,
        occurrences: occs,
        cursor_decl_inactive_cfg,
    })
}

/// Resolve an identifier name referenced synthetically inside a string literal (e.g.
/// `format_args!("hello {a}")`) to the innermost preceding active local binding in the enclosing
/// `fn`, honoring active `#[cfg(...)]` predicates so format captures never jump to inactive `let`s.
pub(crate) fn resolve_local_name_in_tree_with_cfg(
    tree: &SyntaxTree,
    src: &str,
    byte_offset: u32,
    target_name: &str,
    cfg_eval: Option<&dyn Fn(&str) -> bool>,
) -> Option<LocalVarResolution> {
    let tid = tree.find_token_at(byte_offset)?;
    let tok = tree.tokens[tid as usize];
    let fn_node = tree.enclosing_fn(tok.parent)?;
    let local_pat_items = collect_source_value_pat_items(tree, src, fn_node);
    let mut walker = ScopeWalker::new(tree, src, local_pat_items, None);
    walker.cfg_eval = cfg_eval;
    walker.cursor_offset = Some(byte_offset);
    walker.walk_fn(fn_node);

    let key = nfc_ident_key(target_name);
    let mut best: Option<usize> = None;
    for (idx, decl) in walker.decls.iter().enumerate() {
        if walker.inactive_cfg_decls.contains(&idx) {
            continue;
        }
        if decl.byte_start < byte_offset && nfc_ident_key(&decl.name) == key {
            match best {
                Some(prev) if walker.decls[prev].byte_start >= decl.byte_start => {}
                _ => best = Some(idx),
            }
        }
    }
    let decl_id = best?;
    let decl = &walker.decls[decl_id];
    let mut occs = walker.occ_by_decl[decl_id].clone();
    sort_dedup_local_occs(&mut occs);
    Some(LocalVarResolution {
        name: decl.name.clone(),
        decl_start: decl.byte_start,
        decl_len: decl.byte_len,
        occurrences: occs,
        cursor_decl_inactive_cfg: false,
    })
}

#[inline]
fn is_generic_owner_item(kind: SyntaxKind) -> bool {
    matches!(
        kind,
        SyntaxKind::FN
            | SyntaxKind::IMPL
            | SyntaxKind::STRUCT
            | SyntaxKind::ENUM
            | SyntaxKind::UNION
            | SyntaxKind::TRAIT
            | SyntaxKind::TYPE_ALIAS
    )
}

/// Return true if `tok_id` is in a syntactic position that can refer to a generic type/const
/// parameter (its own `TYPE_PARAM`/`CONST_PARAM` declaration `NAME`, or the leading path segment
/// of a type/bound/where-pred/generic-arg or qualified associated path `T::Assoc`).
fn is_generic_param_token_pos(tree: &SyntaxTree, tok_id: u32) -> Option<(bool, u32)> {
    let tok = tree.tokens[tok_id as usize];
    if tok.kind != SyntaxKind::IDENT {
        return None;
    }
    let ancestors = tree.ancestors(tok.parent);
    if let Some(&n0) = ancestors.first()
        && tree.nodes[n0 as usize].kind == SyntaxKind::NAME
        && let Some(&n1) = ancestors.get(1)
        && matches!(
            tree.nodes[n1 as usize].kind,
            SyntaxKind::TYPE_PARAM | SyntaxKind::CONST_PARAM
        )
    {
        return Some((true, n1));
    }
    if let Some(&n0) = ancestors.first()
        && tree.nodes[n0 as usize].kind == SyntaxKind::NAME_REF
        && let Some(&n1) = ancestors.get(1)
        && tree.nodes[n1 as usize].kind == SyntaxKind::PATH_SEGMENT
        && let Some(&path_nid) = ancestors.get(2)
        && tree.nodes[path_nid as usize].kind == SyntaxKind::PATH
        && tree.find_child(path_nid, SyntaxKind::PATH).is_none()
    {
        // Reject leading `::T` global paths, `use` paths, attributes, and macro paths.
        if let Some(first_tok) = tree.first_token_in(n1)
            && tree.tokens[first_tok as usize].kind == SyntaxKind::COLON2
        {
            return None;
        }
        if ancestors.iter().any(|&a| {
            matches!(
                tree.nodes[a as usize].kind,
                SyntaxKind::USE_TREE
                    | SyntaxKind::EXTERN_CRATE
                    | SyntaxKind::ATTR
                    | SyntaxKind::MACRO_CALL
            )
        }) {
            return None;
        }
        if let Some(&parent_of_path) = ancestors.get(3) {
            let pk = tree.nodes[parent_of_path as usize].kind;
            // Accept type positions (`T` in `arg: T`, `-> T`, `let x: T`, `where T: ...`,
            // `Vec<T>`, `<T as Tr>`), leading segment of qualified path `T::Assoc`, AND
            // expression positions (`PATH_EXPR`) for `const` generic parameters (e.g. `[N; N]`,
            // `let x = N;`). Namespace matching (`TYPE_PARAM` vs `CONST_PARAM`) is enforced
            // in `resolve_generic_type_param_in_tree` / `collect_generic_param_occurrences`.
            if matches!(
                pk,
                SyntaxKind::PATH_TYPE
                    | SyntaxKind::TYPE_BOUND
                    | SyntaxKind::WHERE_PRED
                    | SyntaxKind::GENERIC_ARG_LIST
                    | SyntaxKind::TYPE_ARG
                    | SyntaxKind::ASSOC_TYPE_ARG
                    | SyntaxKind::TYPE_ANCHOR
                    | SyntaxKind::PATH
                    | SyntaxKind::PATH_EXPR
            ) {
                return Some((false, path_nid));
            }
        }
    }
    None
}

fn find_generic_param_decl_in_item(
    tree: &SyntaxTree,
    src: &str,
    item_nid: u32,
    name: &str,
) -> Option<(u32, u32, u32, String)> {
    let gpl = tree.find_child(item_nid, SyntaxKind::GENERIC_PARAM_LIST)?;
    for child in tree.child_nodes(gpl) {
        let ck = tree.nodes[child as usize].kind;
        if !matches!(ck, SyntaxKind::TYPE_PARAM | SyntaxKind::CONST_PARAM) {
            continue;
        }
        if let Some(name_node) = tree.find_child(child, SyntaxKind::NAME)
            && let Some(tid) = tree.first_ident_tok(name_node)
            && tree.tok_text(src, tid) == name
        {
            let tok = tree.tokens[tid as usize];
            let raw_decl = tree.node_text(src, child).trim();
            let mut sig = if raw_decl.is_empty() {
                name.to_owned()
            } else {
                raw_decl.to_owned()
            };
            // Append matching `where T: ...` bounds if present on the same item.
            if let Some(wc) = tree.find_child(item_nid, SyntaxKind::WHERE_CLAUSE) {
                let mut extra_bounds = Vec::new();
                for wp in tree.child_nodes(wc) {
                    if tree.nodes[wp as usize].kind != SyntaxKind::WHERE_PRED {
                        continue;
                    }
                    let txt = tree.node_text(src, wp).trim();
                    if let Some((lhs, rhs)) = txt.split_once(':')
                        && lhs.trim() == name
                        && !rhs.trim().is_empty()
                    {
                        extra_bounds.push(rhs.trim().to_owned());
                    }
                }
                if !extra_bounds.is_empty() {
                    if sig.contains(':') {
                        sig.push_str(" + ");
                    } else {
                        sig.push_str(": ");
                    }
                    sig.push_str(&extra_bounds.join(" + "));
                }
            }
            return Some((
                child,
                tok.byte_start,
                tok.byte_end.saturating_sub(tok.byte_start),
                sig,
            ));
        }
    }
    None
}

fn generic_owner_display_name(tree: &SyntaxTree, src: &str, item_nid: u32) -> String {
    let kind = tree.nodes[item_nid as usize].kind;
    if kind == SyntaxKind::IMPL {
        let start = tree.nodes[item_nid as usize].byte_start as usize;
        let end = tree
            .find_child(item_nid, SyntaxKind::ASSOC_ITEM_LIST)
            .map(|b| tree.nodes[b as usize].byte_start as usize)
            .unwrap_or(tree.nodes[item_nid as usize].byte_end as usize);
        let hdr = crate::sig::parse_impl_header(
            src.get(start.min(src.len())..end.min(src.len()))
                .unwrap_or(""),
        );
        if !hdr.self_type_head.is_empty() {
            return hdr.self_type_head;
        }
        return "impl".to_owned();
    }
    tree.find_child(item_nid, SyntaxKind::NAME)
        .map(|n| strip_raw_ident(tree.node_text(src, n).trim()).to_owned())
        .unwrap_or_default()
}

fn collect_generic_param_occurrences(
    tree: &SyntaxTree,
    src: &str,
    root_item: u32,
    decl_param_node: u32,
    name: &str,
    out: &mut Vec<LocalOccurrence>,
) {
    fn walk(
        tree: &SyntaxTree,
        src: &str,
        nid: u32,
        root_item: u32,
        decl_param_node: u32,
        name: &str,
        out: &mut Vec<LocalOccurrence>,
    ) {
        let kind = tree.nodes[nid as usize].kind;
        if nid != root_item {
            let root_kind = tree.nodes[root_item as usize].kind;
            match kind {
                // Nested items inside a fn/struct/etc. cannot inherit outer generics (Rust E0401),
                // except direct assoc items of `IMPL`/`TRAIT` unless they shadow `name`.
                SyntaxKind::FN | SyntaxKind::TYPE_ALIAS | SyntaxKind::CONST => {
                    let parent_is_assoc = tree.nodes[nid as usize].parent != u32::MAX
                        && tree.nodes[tree.nodes[nid as usize].parent as usize].kind
                            == SyntaxKind::ASSOC_ITEM_LIST
                        && tree.nodes[tree.nodes[nid as usize].parent as usize].parent == root_item
                        && matches!(root_kind, SyntaxKind::IMPL | SyntaxKind::TRAIT);
                    if !parent_is_assoc {
                        return;
                    }
                    if find_generic_param_decl_in_item(tree, src, nid, name).is_some() {
                        return;
                    }
                }
                SyntaxKind::STRUCT
                | SyntaxKind::ENUM
                | SyntaxKind::UNION
                | SyntaxKind::TRAIT
                | SyntaxKind::IMPL
                | SyntaxKind::MODULE
                | SyntaxKind::STATIC => {
                    return;
                }
                _ => {}
            }
        }

        for &ch in &tree.nodes[nid as usize].children {
            match ch {
                Child::Tok(tid) => {
                    let tok = tree.tokens[tid as usize];
                    if tok.kind == SyntaxKind::IDENT
                        && tree.tok_text(src, tid) == name
                        && let Some((is_decl, anchor)) = is_generic_param_token_pos(tree, tid)
                    {
                        if is_decl && anchor != decl_param_node {
                            continue;
                        }
                        if !is_decl
                            && !generic_param_matches_use_ns(
                                tree,
                                tid,
                                tree.nodes[decl_param_node as usize].kind,
                            )
                        {
                            continue;
                        }
                        out.push(LocalOccurrence {
                            byte_start: tok.byte_start,
                            byte_len: tok.byte_end.saturating_sub(tok.byte_start),
                            is_decl,
                            kind: HighlightKind::Text,
                        });
                    }
                }
                Child::Node(cid) => {
                    walk(tree, src, cid, root_item, decl_param_node, name, out);
                }
            }
        }
    }

    walk(tree, src, root_item, root_item, decl_param_node, name, out);
    sort_dedup_local_occs(out);
}

/// Enforce Rust namespace separation between `TYPE_PARAM` and `CONST_PARAM` at use sites:
/// - `PATH_EXPR` (e.g. array length `[N; N]`, `let x = N;`) matches ONLY `CONST_PARAM`.
/// - Pure `PATH_TYPE` outside `TYPE_ARG` (e.g. element type `[N; N]`, `arg: N`) matches ONLY `TYPE_PARAM`.
fn generic_param_matches_use_ns(tree: &SyntaxTree, tid: u32, param_kind: SyntaxKind) -> bool {
    let ancestors = tree.ancestors(tree.tokens[tid as usize].parent);
    let Some(&parent_of_path) = ancestors.get(3) else {
        return true;
    };
    let pk = tree.nodes[parent_of_path as usize].kind;
    match param_kind {
        SyntaxKind::CONST_PARAM => {
            if pk == SyntaxKind::PATH_EXPR {
                return true;
            }
            // Allow `Foo<N>` where `rsym-parser` parses a generic const arg as `TYPE_ARG -> PATH_TYPE`.
            if pk == SyntaxKind::PATH_TYPE {
                return ancestors
                    .get(4)
                    .is_some_and(|&a| tree.nodes[a as usize].kind == SyntaxKind::TYPE_ARG);
            }
            matches!(pk, SyntaxKind::TYPE_ARG | SyntaxKind::GENERIC_ARG_LIST)
        }
        SyntaxKind::TYPE_PARAM => pk != SyntaxKind::PATH_EXPR,
        _ => true,
    }
}

/// Resolve a generic type or const parameter (`T` in `fn identity<T: Copy>(arg: T) -> T` or
/// `impl<T> Envelope<T>`) within its lexical declaring item scope, reusing `tree`.
pub(crate) fn resolve_generic_type_param_in_tree(
    tree: &SyntaxTree,
    src: &str,
    byte_offset: u32,
) -> Option<GenericParamResolution> {
    let tid = tree.find_token_at(byte_offset)?;
    let (is_decl, _) = is_generic_param_token_pos(tree, tid)?;
    let name = tree.tok_text(src, tid).to_owned();
    let ancestors = tree.ancestors(tree.tokens[tid as usize].parent);

    // Walk enclosing items respecting Rust E0401 generic-inheritance rules:
    // - A `FN` inherits outer generics ONLY from a directly enclosing `IMPL`/`TRAIT`.
    // - A nested `FN`/`STRUCT`/`ENUM`/`TRAIT`/`IMPL` inside a `FN` does NOT inherit outer generics.
    let mut prev_item_nid: Option<u32> = None;
    let mut matched: Option<(u32, u32, u32, u32, String)> = None;
    for &anc in &ancestors {
        let k = tree.nodes[anc as usize].kind;
        if !is_generic_owner_item(k) {
            continue;
        }
        if let Some(prev) = prev_item_nid {
            let prev_parent = tree.nodes[prev as usize].parent;
            let inherits = matches!(k, SyntaxKind::IMPL | SyntaxKind::TRAIT)
                && prev_parent != u32::MAX
                && tree.nodes[prev_parent as usize].kind == SyntaxKind::ASSOC_ITEM_LIST
                && tree.nodes[prev_parent as usize].parent == anc;
            if !inherits {
                break;
            }
        }
        if let Some((param_node, ds, dl, sig)) =
            find_generic_param_decl_in_item(tree, src, anc, &name)
            && (is_decl
                || generic_param_matches_use_ns(tree, tid, tree.nodes[param_node as usize].kind))
        {
            matched = Some((anc, param_node, ds, dl, sig));
            break;
        }
        if is_decl {
            // Cursor is directly on a `TYPE_PARAM` decl whose owning item must be this item.
            break;
        }
        prev_item_nid = Some(anc);
    }

    let (owner_nid, param_node, decl_start, decl_len, display_sig) = matched?;
    let owner_name = generic_owner_display_name(tree, src, owner_nid);
    let mut occurrences = Vec::new();
    collect_generic_param_occurrences(tree, src, owner_nid, param_node, &name, &mut occurrences);
    Some(GenericParamResolution {
        name,
        decl_start,
        decl_len,
        display_sig,
        owner_name,
        occurrences,
    })
}

/// Collect all lexical local variable names in scope at `byte_offset` inside the enclosing
/// function, reusing an already-built `SyntaxTree` (zero extra parsing).
pub(crate) fn collect_visible_locals_in_tree(
    tree: &SyntaxTree,
    src: &str,
    byte_offset: u32,
) -> Vec<String> {
    let mut enclosing_fn = None;
    for (nid, node) in tree.nodes.iter().enumerate() {
        if node.kind == SyntaxKind::FN
            && node.byte_start != u32::MAX
            && node.byte_start <= byte_offset
            && byte_offset <= node.byte_end
        {
            enclosing_fn = Some(nid as u32);
        }
    }
    let Some(fn_node) = enclosing_fn else {
        return Vec::new();
    };
    let local_pat_items = collect_source_value_pat_items(tree, src, fn_node);
    let mut walker = ScopeWalker::new(tree, src, local_pat_items, None);
    walker.snapshot_at = Some(byte_offset);
    walker.walk_fn(fn_node);
    if !walker.snapshot_taken {
        walker.take_snapshot();
    }
    walker.snapshot_names
}

/// Return `true` iff `name` is a syntactically valid Rust local variable identifier
/// (allowing raw identifiers `r#foo` except reserved path keywords, and rejecting keywords
/// and invalid Unicode XID characters like `a²`).
pub fn is_valid_rust_local_ident(name: &str) -> bool {
    if !rsym_parser::is_valid_rust_ident(Edition::Edition2024, name) {
        return false;
    }
    if let Some(body) = name.strip_prefix("r#") {
        return !matches!(body, "crate" | "self" | "super" | "Self" | "_");
    }
    !matches!(
        name,
        "abstract"
            | "become"
            | "box"
            | "do"
            | "final"
            | "gen"
            | "macro"
            | "override"
            | "priv"
            | "try"
            | "typeof"
            | "unsized"
            | "virtual"
            | "yield"
    )
}

/// Prepare a strictly-local variable rename inside an already-built ephemeral `SyntaxTree`.
/// Returns `None` cleanly for any non-local symbol (structs, fns, fields, methods, `self`,
/// constants, unit structs, enum variants).
pub(crate) fn prepare_local_rename_in_tree(
    tree: &SyntaxTree,
    src: &str,
    byte_offset: u32,
) -> Option<LocalRenamePrepare> {
    prepare_local_rename_in_tree_with(tree, src, byte_offset, None)
}

pub(crate) fn prepare_local_rename_in_tree_with(
    tree: &SyntaxTree,
    src: &str,
    byte_offset: u32,
    extra_pat_item_check: Option<&dyn Fn(&str) -> bool>,
) -> Option<LocalRenamePrepare> {
    let local = resolve_local_in_tree_with(tree, src, byte_offset, extra_pat_item_check)?;
    if local.name == "self" {
        return None;
    }
    let occ = local
        .occurrences
        .iter()
        .find(|o| {
            byte_offset >= o.byte_start && byte_offset <= o.byte_start.saturating_add(o.byte_len)
        })
        .or_else(|| {
            let tid = tree.find_token_at(byte_offset)?;
            let ts = tree.tokens[tid as usize].byte_start;
            local.occurrences.iter().find(|o| o.byte_start == ts)
        })?;
    Some(LocalRenamePrepare {
        byte_start: occ.byte_start,
        byte_len: occ.byte_len,
        placeholder: local.name,
    })
}

/// Compute binding-preserving strictly-local rename edits inside an already-built ephemeral `SyntaxTree`.
/// Verifies on the re-parsed enclosing function slice that:
/// 1. No duplicate binding is introduced in any parameter list or destructuring pattern.
/// 2. `new_name` does not collide with an in-scope `const`, unit `struct`, or unit `enum` variant.
/// 3. Every local variable declaration and reference (including parsed expression arguments of
///    known standard macros, Unicode NFC-normalized names, and unescaped format-string implicit
///    captures including width/precision `$` args) retains an exact 1:1 bijection to its original
///    declaration.
/// 4. No unknown/unexpanded macro or local `macro_rules!` mentions `old_name` or `new_name`.
pub(crate) fn local_rename_checked_in_tree(
    tree: &SyntaxTree,
    src: &str,
    byte_offset: u32,
    new_name: &str,
) -> LocalRenameOutcome {
    local_rename_checked_in_tree_with(tree, src, byte_offset, new_name, None)
}

/// Strict local-variable audit check for `rsym refs --explain`: returns `Some(blocker_code)`
/// when the enclosing function contains an opaque/unexpanded macro, `macro_rules!` body,
/// non-static format string, or a strict-walker format capture resolving to this local that
/// was not already reported in `verified_hits`.
pub(crate) fn local_audit_blocker_for_explain(
    tree: &SyntaxTree,
    src: &str,
    byte_offset: u32,
    local_name: &str,
    verified_hits: usize,
    cfg_eval: Option<&dyn Fn(&str) -> bool>,
) -> Option<&'static str> {
    let tid = tree.find_token_at(byte_offset)?;
    let tok = tree.tokens[tid as usize];
    let fn_node = tree.enclosing_fn(tok.parent)?;
    let local_pat_items = collect_source_value_pat_items(tree, src, fn_node);
    let mut walker = ScopeWalker::new(tree, src, local_pat_items, None);
    walker.cfg_eval = cfg_eval;
    walker.cursor_offset = Some(byte_offset);
    walker.track_format_captures = true;
    walker.strict_macro_mode = true;
    walker.walk_fn(fn_node);
    let key = nfc_ident_key(strip_raw_ident(local_name));
    if walker.has_opaque_macro || walker.opaque_macro_idents.contains(key.as_ref()) {
        return Some("local_opaque_macro");
    }
    if verified_hits == 0 {
        if walker.has_cfg_gated_local {
            return Some("cfg_gated_local_binding");
        }
        if let Some(&target_decl_id) = walker.tok_to_decl.get(&tid)
            && walker
                .fmt_captures
                .iter()
                .any(|&(_, _, resolved)| resolved == Some(target_decl_id))
        {
            return Some("local_format_capture_detected");
        }
        // In Rust, local bindings can anchor RAII drop guards (`let _lock = ...`,
        // `let _tmp = TempDir::new(...)`, or any type with `Drop` glue) whose side effect runs
        // implicitly at scope exit; zero textual references never proves deletion is safe!
        if strip_raw_ident(local_name).starts_with('_') {
            return Some("raii_drop_guard_binding");
        }
        return Some("local_lifetime_or_drop_effect");
    }
    None
}

/// Strip comments (`/* ... */`, `// ...`) from an attribute body while preserving string literals.
fn strip_attr_comments(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0usize;
    let mut in_str = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if b == b'\\' && i + 1 < bytes.len() {
                out.push(b as char);
                out.push(bytes[i + 1] as char);
                i += 2;
                continue;
            }
            if b == b'"' {
                in_str = false;
            }
            if let Some(ch) = s[i..].chars().next() {
                out.push(ch);
                i += ch.len_utf8();
            } else {
                break;
            }
            continue;
        }
        if bytes.get(i..i + 2) == Some(b"//") {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            out.push(' ');
            continue;
        }
        if bytes.get(i..i + 2) == Some(b"/*") {
            i += 2;
            let mut depth = 1usize;
            while i + 1 < bytes.len() && depth > 0 {
                if bytes[i] == b'/' && bytes[i + 1] == b'*' {
                    depth += 1;
                    i += 2;
                } else if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            out.push(' ');
            continue;
        }
        if b == b'"' {
            in_str = true;
            out.push('"');
            i += 1;
            continue;
        }
        if let Some(ch) = s[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    out
}

/// Split top-level comma-separated arguments inside `cfg_attr(cond, attr1, attr2, ...)`.
fn split_top_level_commas(s: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let bytes = s.as_bytes();
    let mut depth = 0usize;
    let mut in_str = false;
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if b == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth = depth.saturating_sub(1),
            b',' if depth == 0 => {
                parts.push(s[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    let tail = s[start..].trim();
    if !tail.is_empty() {
        parts.push(tail);
    }
    parts
}

fn extract_cfg_exprs_from_clean_attr(
    inner: &str,
    cfg_eval: Option<&dyn Fn(&str) -> bool>,
    out: &mut Vec<String>,
    saw_any_cfg: &mut bool,
    depth: u8,
) {
    if depth >= 64 {
        if inner.trim().starts_with("cfg") {
            *saw_any_cfg = true;
        }
        return;
    }
    let inner = inner.trim();
    if let Some(rest) = inner.strip_prefix("cfg") {
        let rest_trim = rest.trim_start();
        if let Some(arg) = rest_trim
            .strip_prefix('(')
            .and_then(|s| s.strip_suffix(')'))
        {
            *saw_any_cfg = true;
            out.push(arg.trim().to_owned());
            return;
        }
    }
    if let Some(rest) = inner.strip_prefix("cfg_attr") {
        let rest_trim = rest.trim_start();
        if let Some(arg) = rest_trim
            .strip_prefix('(')
            .and_then(|s| s.strip_suffix(')'))
        {
            let parts = split_top_level_commas(arg);
            if parts.len() >= 2 {
                let cond = parts[0];
                let mentions_cfg = parts[1..].iter().any(|p| p.trim().starts_with("cfg"));
                if mentions_cfg {
                    *saw_any_cfg = true;
                }
                if cfg_eval.is_none_or(|ev| ev(cond)) {
                    for sub in &parts[1..] {
                        extract_cfg_exprs_from_clean_attr(
                            sub,
                            cfg_eval,
                            out,
                            saw_any_cfg,
                            depth + 1,
                        );
                    }
                }
            }
        }
    }
}

/// Extract active `#[cfg(...)]` predicate expressions attached directly to AST node `nid`,
/// handling comments between `cfg` and `(` as well as nested `#[cfg_attr(cond, cfg(...))]`.
/// Shared by both lexical `ScopeWalker` (`locals.rs`) and Tier 2 `infer_let_stmt`.
pub(crate) fn extract_node_cfg_exprs(
    tree: &SyntaxTree,
    src: &str,
    nid: u32,
    cfg_eval: Option<&dyn Fn(&str) -> bool>,
) -> (Vec<String>, bool) {
    let mut out = Vec::new();
    let mut saw_any_cfg = false;
    for &ch in &tree.nodes[nid as usize].children {
        let Child::Node(cid) = ch else {
            continue;
        };
        if tree.nodes[cid as usize].kind != SyntaxKind::ATTR {
            continue;
        }
        let n = &tree.nodes[cid as usize];
        if n.byte_start == u32::MAX || n.byte_end <= n.byte_start {
            continue;
        }
        let Some(raw) = src.get(n.byte_start as usize..n.byte_end as usize) else {
            continue;
        };
        let cleaned = strip_attr_comments(raw);
        let t = cleaned.trim();
        // Rust allows whitespace and comments between `#` and `[` (`# [cfg(any())]`).
        let Some(after_hash) = t.strip_prefix('#') else {
            continue;
        };
        let Some(inner) = after_hash
            .trim_start()
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
        else {
            continue;
        };
        extract_cfg_exprs_from_clean_attr(inner, cfg_eval, &mut out, &mut saw_any_cfg, 0);
    }
    (out, saw_any_cfg)
}

pub(crate) fn local_rename_checked_in_tree_with(
    tree: &SyntaxTree,
    src: &str,
    byte_offset: u32,
    new_name: &str,
    extra_pat_item_check: Option<&dyn Fn(&str) -> bool>,
) -> LocalRenameOutcome {
    if !is_valid_rust_local_ident(new_name) {
        return LocalRenameOutcome::InvalidIdent;
    }
    let Some(tid) = tree.find_token_at(byte_offset) else {
        return LocalRenameOutcome::NotLocal;
    };
    let tok = tree.tokens[tid as usize];
    if !matches!(tok.kind, SyntaxKind::IDENT | SyntaxKind::SELF_KW) {
        return LocalRenameOutcome::NotLocal;
    }
    let Some(fn_node) = tree.enclosing_fn(tok.parent) else {
        return LocalRenameOutcome::NotLocal;
    };
    if let Some(fn_name_node) = tree.find_child(fn_node, SyntaxKind::NAME)
        && tok.parent == fn_name_node
    {
        return LocalRenameOutcome::NotLocal;
    }

    let local_pat_items = collect_source_value_pat_items(tree, src, fn_node);
    let mut orig_walker =
        ScopeWalker::new(tree, src, local_pat_items.clone(), extra_pat_item_check);
    orig_walker.track_format_captures = true;
    orig_walker.strict_macro_mode = true;
    orig_walker.walk_fn(fn_node);

    let Some(&target_decl_id) = orig_walker.tok_to_decl.get(&tid) else {
        return LocalRenameOutcome::NotLocal;
    };
    let old_name = orig_walker.decls[target_decl_id].name.clone();
    if old_name == "self" {
        return LocalRenameOutcome::NotLocal;
    }

    let new_stripped = strip_raw_ident(new_name);
    let old_key = nfc_ident_key(&old_name).into_owned();
    let new_key = nfc_ident_key(new_stripped).into_owned();

    // Reject renaming onto an in-scope `const`, unit `struct`, or unit `enum` variant (E0530/E0005/E0308).
    if orig_walker.is_value_pat_item(new_stripped) {
        return LocalRenameOutcome::BindingConflict(format!(
            "renaming `{old_name}` to `{new_name}` conflicts with an in-scope constant, unit struct, or enum variant"
        ));
    }

    // Reject if an unexpanded/opaque macro in this function mentions `old_name` or `new_name`,
    // or if a format string could not be statically decoded.
    if orig_walker.has_opaque_macro
        || orig_walker.opaque_macro_idents.contains(&old_key)
        || orig_walker.opaque_macro_idents.contains(&new_key)
    {
        return LocalRenameOutcome::BindingConflict(format!(
            "renaming `{old_name}` to `{new_name}` cannot be proven safe across unexpanded macro tokens"
        ));
    }

    // Conservative NFC safety net for rare non-Latin combining marks outside our composer table.
    if (has_combining_mark(&new_key) || orig_walker.has_uncomposed_combining)
        && orig_walker
            .decls
            .iter()
            .enumerate()
            .any(|(i, d)| i != target_decl_id && !d.name.is_ascii())
    {
        return LocalRenameOutcome::BindingConflict(format!(
            "renaming `{old_name}` to `{new_name}` involves uncomposed Unicode combining marks that cannot be proven collision-free"
        ));
    }

    let mut occs = orig_walker.occ_by_decl[target_decl_id].clone();
    sort_dedup_local_occs(&mut occs);
    if occs.is_empty() {
        return LocalRenameOutcome::NotLocal;
    }

    let mut edits: Vec<LocalRenameEdit> = Vec::with_capacity(occs.len());
    // `(edit_start, edit_orig_len, edit_new_len, occ_orig_start, new_occ_offset_from_edit_start)`
    let mut edit_map: Vec<(u32, u32, u32, u32, u32)> = Vec::with_capacity(occs.len());
    let raw_target = tree.raw_tok_text(src, tid);
    let exact_same_spelling = raw_target == new_name;
    for o in &occs {
        if !exact_same_spelling && let Some(sh) = orig_walker.shorthand_edits.get(&o.byte_start) {
            let prefix = format!("{}: {}", sh.field_name, sh.modifiers);
            let txt = format!("{prefix}{new_name}");
            let new_occ_delta = prefix.len() as u32;
            edit_map.push((
                sh.replace_start,
                sh.replace_len,
                txt.len() as u32,
                o.byte_start,
                new_occ_delta,
            ));
            edits.push(LocalRenameEdit {
                byte_start: sh.replace_start,
                byte_len: sh.replace_len,
                new_text: txt,
            });
        } else {
            edit_map.push((
                o.byte_start,
                o.byte_len,
                new_name.len() as u32,
                o.byte_start,
                0,
            ));
            edits.push(LocalRenameEdit {
                byte_start: o.byte_start,
                byte_len: o.byte_len,
                new_text: new_name.to_owned(),
            });
        }
    }

    if exact_same_spelling {
        return LocalRenameOutcome::Edits(edits);
    }

    // Apply edits strictly to the ephemeral enclosing-function slice and re-verify every lexical binding!
    let fn_n = &tree.nodes[fn_node as usize];
    if fn_n.byte_start == u32::MAX || fn_n.byte_start >= fn_n.byte_end {
        return LocalRenameOutcome::BindingConflict(
            "unable to isolate enclosing function for rename verification".to_owned(),
        );
    }
    let fn_start = fn_n.byte_start as usize;
    let fn_end = (fn_n.byte_end as usize).min(src.len());
    if edits.iter().any(|e| {
        (e.byte_start as usize) < fn_start || (e.byte_start + e.byte_len) as usize > fn_end
    }) {
        return LocalRenameOutcome::BindingConflict(
            "rename edit falls outside enclosing function".to_owned(),
        );
    }

    let mut rewritten = String::with_capacity(fn_end - fn_start + edits.len() * 8);
    let mut cursor = fn_start;
    for e in &edits {
        let es = e.byte_start as usize;
        let ee = (e.byte_start + e.byte_len) as usize;
        if es < cursor || ee > fn_end {
            return LocalRenameOutcome::BindingConflict(
                "overlapping local rename edits".to_owned(),
            );
        }
        rewritten.push_str(&src[cursor..es]);
        rewritten.push_str(&e.new_text);
        cursor = ee;
    }
    rewritten.push_str(&src[cursor..fn_end]);

    let new_tree = SyntaxTree::build_for_range(&rewritten, 0, rewritten.len() as u32, 1);
    let Some(new_fn_node) = new_tree
        .nodes
        .iter()
        .enumerate()
        .find_map(|(nid, n)| (n.kind == SyntaxKind::FN).then_some(nid as u32))
    else {
        return LocalRenameOutcome::BindingConflict(
            "renamed function failed to re-parse cleanly".to_owned(),
        );
    };

    let mut new_walker =
        ScopeWalker::new(&new_tree, &rewritten, local_pat_items, extra_pat_item_check);
    new_walker.track_format_captures = true;
    new_walker.strict_macro_mode = true;
    new_walker.walk_fn(new_fn_node);

    // 1. Reject duplicate parameter or destructuring pattern bindings (e.g. `fn f(b: i32, b: i32)` / `let (b, b) = ...`).
    if new_walker.has_duplicate_binding || new_walker.has_opaque_macro {
        return LocalRenameOutcome::BindingConflict(format!(
            "renaming `{old_name}` to `{new_name}` creates a duplicate binding in parameters or pattern"
        ));
    }

    let map_orig_pos = |orig_pos: u32| -> u32 {
        let mut delta = -(fn_start as i64);
        for &(es, el, nl, occ_orig, new_occ_delta) in &edit_map {
            let ee = es.saturating_add(el);
            if ee <= orig_pos {
                delta += (nl as i64) - (el as i64);
            } else if orig_pos == occ_orig && es <= orig_pos && orig_pos < ee {
                return ((es as i64) + delta + (new_occ_delta as i64)).max(0) as u32;
            } else {
                break;
            }
        }
        ((orig_pos as i64) + delta).max(0) as u32
    };

    // 2. Verify exact 1:1 bijection of ALL `(occ_start, decl_start, is_decl)` pairs across the function.
    let mut expected_pairs: Vec<(u32, u32, bool)> = Vec::new();
    for (did, d_occs) in orig_walker.occ_by_decl.iter().enumerate() {
        let mapped_decl = map_orig_pos(orig_walker.decls[did].byte_start);
        for o in d_occs {
            expected_pairs.push((map_orig_pos(o.byte_start), mapped_decl, o.is_decl));
        }
    }
    expected_pairs.sort_unstable();
    expected_pairs.dedup();

    let mut actual_pairs: Vec<(u32, u32, bool)> = Vec::new();
    for (did, d_occs) in new_walker.occ_by_decl.iter().enumerate() {
        let actual_decl = new_walker.decls[did].byte_start;
        for o in d_occs {
            actual_pairs.push((o.byte_start, actual_decl, o.is_decl));
        }
    }
    actual_pairs.sort_unstable();
    actual_pairs.dedup();

    if expected_pairs != actual_pairs {
        return LocalRenameOutcome::BindingConflict(format!(
            "renaming `{old_name}` to `{new_name}` would change lexical bindings (shadowing or capture)"
        ));
    }

    // 3. Verify exact 1:1 bijection of format-string implicit captures (including `{a }`, `{:a$}`,
    //    `{:.a$}`, `{甲}`, `\x7ba}`, raw strings, and capture of previously non-local names).
    let mut expected_fmt: Vec<(u32, u32, Option<u32>)> = orig_walker
        .fmt_captures
        .iter()
        .map(|&(s_off, slot, did_opt)| {
            (
                map_orig_pos(s_off),
                slot,
                did_opt.map(|did| map_orig_pos(orig_walker.decls[did].byte_start)),
            )
        })
        .collect();
    expected_fmt.sort_unstable();
    expected_fmt.dedup();

    let mut actual_fmt: Vec<(u32, u32, Option<u32>)> = new_walker
        .fmt_captures
        .iter()
        .map(|&(s_off, slot, did_opt)| {
            (
                s_off,
                slot,
                did_opt.map(|did| new_walker.decls[did].byte_start),
            )
        })
        .collect();
    actual_fmt.sort_unstable();
    actual_fmt.dedup();

    if expected_fmt != actual_fmt {
        return LocalRenameOutcome::BindingConflict(format!(
            "renaming `{old_name}` to `{new_name}` would change a format-string capture"
        ));
    }

    LocalRenameOutcome::Edits(edits)
}

/// Compute strictly-local rename edits inside an already-built ephemeral `SyntaxTree`.
/// Returns `None` if the cursor is not on a renameable local variable, `new_name` is invalid,
/// or the rename would alter any lexical binding (shadowing, capture, or duplicate binding).
pub(crate) fn local_rename_in_tree(
    tree: &SyntaxTree,
    src: &str,
    byte_offset: u32,
    new_name: &str,
) -> Option<Vec<LocalRenameEdit>> {
    match local_rename_checked_in_tree(tree, src, byte_offset, new_name) {
        LocalRenameOutcome::Edits(edits) => Some(edits),
        _ => None,
    }
}

/// Prepare a strictly-local variable rename directly from source text (zero index/shard work).
pub fn prepare_local_rename_in_source(src: &str, byte_offset: u32) -> Option<LocalRenamePrepare> {
    let tree = SyntaxTree::build_for_offset(src, byte_offset);
    prepare_local_rename_in_tree(&tree, src, byte_offset)
}

/// Compute strictly-local rename edits directly from source text (zero index/shard work).
pub fn local_rename_in_source(
    src: &str,
    byte_offset: u32,
    new_name: &str,
) -> Option<Vec<LocalRenameEdit>> {
    if !is_valid_rust_local_ident(new_name) {
        return None;
    }
    let tree = SyntaxTree::build_for_offset(src, byte_offset);
    local_rename_in_tree(&tree, src, byte_offset, new_name)
}

/// Checked variant returning the explicit [`LocalRenameOutcome`] directly from source text.
pub fn local_rename_checked_in_source(
    src: &str,
    byte_offset: u32,
    new_name: &str,
) -> LocalRenameOutcome {
    if !is_valid_rust_local_ident(new_name) {
        return LocalRenameOutcome::InvalidIdent;
    }
    let tree = SyntaxTree::build_for_offset(src, byte_offset);
    local_rename_checked_in_tree(&tree, src, byte_offset, new_name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lexical_shadowing_and_read_write_highlights() {
        let src = r#"
fn compute(mut acc: i32) -> i32 {
    let x = acc + 1;
    acc += x;
    let mut y = x * 2;
    let r = &mut y;
    let x = x + *r;
    x + acc
}
"#;
        // 1. Clicking first `x` declaration: includes decl (`let x =`), `acc += x`, `x * 2`,
        //    AND RHS of shadowing `let x = x + *r`, but NOT the shadowed `let x` or final `x + acc`!
        let first_x_decl = src.find("let x =").unwrap() as u32 + 4;
        let res1 = resolve_local_variable(src, first_x_decl).expect("resolve first x");
        assert_eq!(res1.name, "x");
        assert_eq!(
            res1.occurrences.len(),
            4,
            "first x occurrences: {:?}",
            res1.occurrences
        );
        assert_eq!(res1.occurrences[0].kind, HighlightKind::Write);
        assert!(res1.occurrences[0].is_decl);
        assert_eq!(res1.occurrences[1].kind, HighlightKind::Read);
        assert_eq!(res1.occurrences[2].kind, HighlightKind::Read);
        assert_eq!(res1.occurrences[3].kind, HighlightKind::Read);

        // 2. Clicking final `x` after shadow: ONLY the second `let x` (Write) and `x + acc` (Read)!
        let final_x = src.rfind("x + acc").unwrap() as u32;
        let res2 = resolve_local_variable(src, final_x).expect("resolve shadowed x");
        assert_eq!(
            res2.occurrences.len(),
            2,
            "second x occurrences: {:?}",
            res2.occurrences
        );
        assert!(res2.occurrences[0].is_decl);
        assert_eq!(res2.occurrences[0].kind, HighlightKind::Write);
        assert_eq!(res2.occurrences[1].kind, HighlightKind::Read);

        // 3. Clicking `acc`: param (Write), `acc + 1` (Read), `acc += x` (Write), `x + acc` (Read)!
        let acc_pos = src.find("acc += x").unwrap() as u32;
        let res_acc = resolve_local_variable(src, acc_pos).expect("resolve acc");
        assert_eq!(res_acc.occurrences.len(), 4);
        assert_eq!(res_acc.occurrences[0].kind, HighlightKind::Write);
        assert_eq!(res_acc.occurrences[1].kind, HighlightKind::Read);
        assert_eq!(res_acc.occurrences[2].kind, HighlightKind::Write);
        assert_eq!(res_acc.occurrences[3].kind, HighlightKind::Read);

        // 4. Clicking `y`: decl (Write), `&mut y` (Write)!
        let y_pos = src.find("&mut y").unwrap() as u32 + 5;
        let res_y = resolve_local_variable(src, y_pos).expect("resolve y");
        assert_eq!(res_y.occurrences.len(), 2);
        assert_eq!(res_y.occurrences[0].kind, HighlightKind::Write);
        assert_eq!(res_y.occurrences[1].kind, HighlightKind::Write);
    }

    #[test]
    fn pattern_destructuring_for_match_and_closure_locals() {
        let src = r#"
fn process(items: Vec<Item>) {
    let Foo { alpha, beta: renamed } = make();
    let _ = alpha + renamed;
    for elem in items {
        let f = |v| v + elem;
        match Some(elem) {
            Some(inner) => { let _ = f(inner); }
            None => {}
        }
    }
}
"#;
        let ren_pos = src.find("+ renamed").unwrap() as u32 + 2;
        let r1 = resolve_local_variable(src, ren_pos).expect("resolve renamed");
        assert_eq!(r1.occurrences.len(), 2);

        let elem_pos = src.find("+ elem").unwrap() as u32 + 2;
        let r2 = resolve_local_variable(src, elem_pos).expect("resolve elem");
        assert_eq!(r2.occurrences.len(), 3); // `for elem`, `+ elem`, `Some(elem)`

        let inner_pos = src.find("f(inner)").unwrap() as u32 + 2;
        let r3 = resolve_local_variable(src, inner_pos).expect("resolve inner");
        assert_eq!(r3.occurrences.len(), 2);
    }

    #[test]
    fn or_pat_if_let_else_slice_for_field_index_write_and_macro_locals() {
        let src = r#"
fn edge_cases(opt: Option<i32>, res: Result<i32, i32>, pairs: &[[i32; 2]]) {
    let mut item = Holder { field: 0 };
    item.field = 1;
    let mut arr = [0; 2];
    arr[0] = 2;
    let v = 10;
    if let Some(v) = opt {
        assert_eq!(v, 1);
    } else {
        let _ = v + 1;
    }
    let _ = match res {
        Ok(k) | Err(k) => k + 1,
    };
    for [a, b] in pairs {
        let _ = a + b;
    }
}
"#;
        // 1. `item.field = 1` highlights `item` as Write!
        let item_w = src.find("item.field = 1").unwrap() as u32;
        let ri = resolve_local_variable(src, item_w).expect("resolve item");
        assert_eq!(ri.occurrences.len(), 2);
        assert_eq!(ri.occurrences[0].kind, HighlightKind::Write);
        assert_eq!(ri.occurrences[1].kind, HighlightKind::Write);

        // 2. `arr[0] = 2` highlights `arr` as Write!
        let arr_w = src.find("arr[0] = 2").unwrap() as u32;
        let ra = resolve_local_variable(src, arr_w).expect("resolve arr");
        assert_eq!(ra.occurrences.len(), 2);
        assert_eq!(ra.occurrences[1].kind, HighlightKind::Write);

        // 3. `if let Some(v)` does NOT leak into `else`, AND `assert_eq!(v, 1)` inside macro IS found!
        let inner_v_decl = src.find("Some(v)").unwrap() as u32 + 5;
        let rv_in = resolve_local_variable(src, inner_v_decl).expect("resolve inner v");
        assert_eq!(
            rv_in.occurrences.len(),
            2,
            "inner v (decl + macro arg): {:?}",
            rv_in.occurrences
        );
        let outer_v_else = src.find("v + 1").unwrap() as u32;
        let rv_out = resolve_local_variable(src, outer_v_else).expect("resolve outer v in else");
        assert_eq!(
            rv_out.occurrences.len(),
            2,
            "outer v (decl + else): {:?}",
            rv_out.occurrences
        );

        // 4. `OR_PAT`: `Ok(k) | Err(k) => k + 1` merges into ONE shared declaration with 3 occurrences!
        let k_use = src.find("k + 1").unwrap() as u32;
        let rk = resolve_local_variable(src, k_use).expect("resolve or-pat k");
        assert_eq!(
            rk.occurrences.len(),
            3,
            "or-pat k must have 3 occurrences: {:?}",
            rk.occurrences
        );

        // 5. `for [a, b] in pairs`: SLICE_PAT binding works cleanly!
        let a_use = src.find("a + b").unwrap() as u32;
        let r_a = resolve_local_variable(src, a_use).expect("resolve slice-pat a");
        assert_eq!(r_a.occurrences.len(), 2);
    }

    #[test]
    fn local_rename_preserves_bindings_and_rejects_shadow_capture_and_duplicates() {
        // 1. Valid local rename + shorthand struct field expansion
        let valid_src = "fn f(x: i32) -> Foo { let y = x + 1; Foo { y } }";
        let y_off = valid_src.find("let y").unwrap() as u32 + 4;
        let edits = local_rename_in_source(valid_src, y_off, "z").expect("valid rename y->z");
        assert_eq!(edits.len(), 2);
        assert_eq!(edits[0].new_text, "z");
        assert_eq!(edits[1].new_text, "y: z");

        // 2. Downstream shadowing (`left` -> `right` would change return value from 8 to 2!)
        let shadow_src = "fn sample() -> i32 { let left = 7; let right = 1; left + right }";
        let left_off = shadow_src.find("left = 7").unwrap() as u32;
        assert!(matches!(
            local_rename_checked_in_source(shadow_src, left_off, "right"),
            LocalRenameOutcome::BindingConflict(_)
        ));
        assert!(local_rename_in_source(shadow_src, left_off, "right").is_none());

        // 3. Outer-variable capture inside macro TOKEN_TREE (even with 0-use local!)
        let macro_cap = r#"
fn cap() {
    let a = 1;
    let b = 2;
    {
        let c = 3;
        println!("{}", a);
    }
    let _ = b;
}
"#;
        let c_off = macro_cap.find("let c = 3").unwrap() as u32 + 4;
        assert!(matches!(
            local_rename_checked_in_source(macro_cap, c_off, "a"),
            LocalRenameOutcome::BindingConflict(_)
        ));

        // 4. Outer-variable implicit format-string capture (`println!("{a}")`)
        let fmt_cap = r#"
fn fmt_cap() {
    let a = 1;
    {
        let c = 3;
        println!("{a}");
    }
}
"#;
        let fc_off = fmt_cap.find("let c = 3").unwrap() as u32 + 4;
        assert!(matches!(
            local_rename_checked_in_source(fmt_cap, fc_off, "a"),
            LocalRenameOutcome::BindingConflict(_)
        ));

        // 5. Duplicate function parameter (`fn f(a: i32, b: i32)` renaming `a` -> `b`)
        let dup_param = "fn dup(a: i32, b: i32) -> i32 { a + b }";
        let pa_off = dup_param.find("a: i32").unwrap() as u32;
        assert!(matches!(
            local_rename_checked_in_source(dup_param, pa_off, "b"),
            LocalRenameOutcome::BindingConflict(_)
        ));

        // 6. Duplicate destructuring pattern (`let (a, b) = (1, 2)` renaming `a` -> `b`)
        let dup_pat = "fn pat() -> i32 { let (a, b) = (1, 2); a + b }";
        let da_off = dup_pat.find("(a, b)").unwrap() as u32 + 1;
        assert!(matches!(
            local_rename_checked_in_source(dup_pat, da_off, "b"),
            LocalRenameOutcome::BindingConflict(_)
        ));

        // 7. Non-local item capture (`const K: i32 = 5; fn g() { let x = 1; K + x }`)
        let item_cap = "fn g() -> i32 { let x = 1; K + x }";
        let x_off = item_cap.find("let x = 1").unwrap() as u32 + 4;
        assert!(matches!(
            local_rename_checked_in_source(item_cap, x_off, "K"),
            LocalRenameOutcome::BindingConflict(_)
        ));
    }

    #[test]
    fn local_rename_rejects_format_const_macro_nfc_and_invalid_xid_bypasses() {
        // Format-string captures: width $, precision $, CJK, escape \x7b, trailing space, raw str
        for src in [
            "fn main() { let a = 2usize; { let c = 4usize; println!(\"|{:a$}|\"); } }",
            "fn main() { let a = 2usize; { let c = 4usize; println!(\"{:.a$}\", 1.0); } }",
            r#"fn main() { let a = 2; { let c = 4; println!("\x7ba}"); } }"#,
            "fn main() { let a = 2; { let c = 4; println!(\"{a }\"); } }",
            r##"fn main() { let a = 2; { let c = 4; println!(r#"{a}"#); } }"##,
        ] {
            let c_off = src.find("let c").unwrap() as u32 + 4;
            assert!(
                matches!(
                    local_rename_checked_in_source(src, c_off, "a"),
                    LocalRenameOutcome::BindingConflict(_)
                ),
                "expected BindingConflict for format capture in: {src}"
            );
        }
        let cjk_fmt = "fn main() { let 甲 = 2; { let c = 4; println!(\"{甲}\"); } }";
        let c_off = cjk_fmt.find("let c").unwrap() as u32 + 4;
        assert!(matches!(
            local_rename_checked_in_source(cjk_fmt, c_off, "甲"),
            LocalRenameOutcome::BindingConflict(_)
        ));
        // Escaped `{{a}}` is NOT a format capture -> allowed!
        let escaped_ok = "fn main() { let a = 2; { let c = 4; println!(\"{{a}}\"); } }";
        let c_off = escaped_ok.find("let c").unwrap() as u32 + 4;
        assert!(matches!(
            local_rename_checked_in_source(escaped_ok, c_off, "a"),
            LocalRenameOutcome::Edits(_)
        ));
        // Explicit named format arg `println!("{a}", a = a)` keeps label `a` and renames RHS only.
        let explicit_fmt = "fn main() { let a = 2; println!(\"{a}\", a = a); }";
        let a_off = explicit_fmt.find("let a").unwrap() as u32 + 4;
        let edits = local_rename_in_source(explicit_fmt, a_off, "renamed").expect("explicit fmt");
        assert_eq!(
            edits.len(),
            2,
            "must rename decl + RHS only, not named label: {edits:?}"
        );

        // Const / unit struct / imported enum variant patterns must NOT be treated as locals,
        // and locals must NOT be renamed onto them!
        let const_pat =
            "const VALUE: i32 = 1; fn main() { let _ = match 2 { VALUE => 1, _ => 0 }; }";
        let val_off = const_pat.rfind("VALUE").unwrap() as u32;
        assert!(prepare_local_rename_in_source(const_pat, val_off).is_none());
        assert!(matches!(
            local_rename_checked_in_source(const_pat, val_off, "other"),
            LocalRenameOutcome::NotLocal
        ));

        let unit_pat =
            "enum E { A, B } use E::*; fn main() { let _ = match E::B { A => 1, B => 0 }; }";
        let a_pat_off = unit_pat.rfind("A =>").unwrap() as u32;
        assert!(prepare_local_rename_in_source(unit_pat, a_pat_off).is_none());

        let const_target = "const VALUE: i32 = 1; fn main() { let a = 2; let _ = a; }";
        let a_off = const_target.find("let a").unwrap() as u32 + 4;
        assert!(matches!(
            local_rename_checked_in_source(const_target, a_off, "VALUE"),
            LocalRenameOutcome::BindingConflict(_)
        ));

        let unit_target = "struct Unit; fn main() { let a = 2; let _ = a; }";
        let a_off = unit_target.find("let a").unwrap() as u32 + 4;
        assert!(matches!(
            local_rename_checked_in_source(unit_target, a_off, "Unit"),
            LocalRenameOutcome::BindingConflict(_)
        ));

        // Macro arg fields (`S { v: a }`), literal macros, `stringify!`, and unknown macros
        let mtfield = "struct S { v: i32 } fn main() { let a = 2; { let c = 4; println!(\"{}\", S { v: a }.v); } }";
        let c_off = mtfield.find("let c").unwrap() as u32 + 4;
        assert!(matches!(
            local_rename_checked_in_source(mtfield, c_off, "a"),
            LocalRenameOutcome::BindingConflict(_)
        ));
        let mtfield_use =
            "struct S { v: i32 } fn main() { let a = 2; println!(\"{}\", S { v: a }.v); }";
        let a_off = mtfield_use.find("let a").unwrap() as u32 + 4;
        let edits = local_rename_in_source(mtfield_use, a_off, "renamed").expect("mtfield_use");
        assert_eq!(
            edits.len(),
            2,
            "must rename both decl and S {{ v: a }}: {edits:?}"
        );

        let mtliteral = "macro_rules! m { (a) => { 2 }; (b) => { 4 }; } fn main() { let a = 2; let _ = m!(a); }";
        let a_off = mtliteral.find("let a").unwrap() as u32 + 4;
        assert!(matches!(
            local_rename_checked_in_source(mtliteral, a_off, "b"),
            LocalRenameOutcome::BindingConflict(_)
        ));

        let macrocolon = "macro_rules! m { (v:$x:expr) => { $x } } fn main() { let a = 2; { let c = 4; let _ = m!(v:a); } }";
        let c_off = macrocolon.find("let c").unwrap() as u32 + 4;
        assert!(matches!(
            local_rename_checked_in_source(macrocolon, c_off, "a"),
            LocalRenameOutcome::BindingConflict(_)
        ));

        // `stringify!(a)` must NOT be rewritten when renaming local `a -> b`.
        let mtstr = "fn main() { let a = 2; println!(\"{}\", stringify!(a)); }";
        let a_off = mtstr.find("let a").unwrap() as u32 + 4;
        let edits = local_rename_in_source(mtstr, a_off, "b").expect("stringify safe");
        assert_eq!(
            edits.len(),
            1,
            "stringify!(a) token must NOT be edited: {edits:?}"
        );

        // Unicode NFC equivalence (`e\u{0301}` vs `é`)
        let nfc_src = "fn main() { let e\u{0301} = 2; { let c = 4; let _ = e\u{0301}; } }";
        let c_off = nfc_src.find("let c").unwrap() as u32 + 4;
        assert!(matches!(
            local_rename_checked_in_source(nfc_src, c_off, "é"),
            LocalRenameOutcome::BindingConflict(_)
        ));

        // Invalid XID (`a²`) rejected cleanly
        assert!(!is_valid_rust_local_ident("a²"));
        assert!(is_valid_rust_local_ident("变量"));
        assert!(is_valid_rust_local_ident("r#type"));
        assert!(!is_valid_rust_local_ident("r#_"));

        // Shorthand struct pattern with `mut` / `ref` expands cleanly (`v: mut z`, `v: ref z`)
        let mutpat = "struct S { v: i32 } fn main() { let S { mut v } = S { v: 3 }; let _ = v; }";
        let v_off = mutpat.find("mut v").unwrap() as u32 + 4;
        let edits = local_rename_in_source(mutpat, v_off, "z").expect("mutpat rename");
        assert_eq!(edits[0].new_text, "v: mut z");
        let refpat = "struct S { v: i32 } fn main() { let S { ref v } = S { v: 3 }; let _ = v; }";
        let v_off = refpat.find("ref v").unwrap() as u32 + 4;
        let edits = local_rename_in_source(refpat, v_off, "z").expect("refpat rename");
        assert_eq!(edits[0].new_text, "v: ref z");

        // `MACRO_PAT` (`pat!(bind)`) binds lowercase identifier arguments cleanly.
        let pat_mac = "macro_rules! pat { ($x:ident) => { Some($x) }; } fn f(e: Option<u8>) { match e { pat!(bind) => { let _ = bind; } _ => {} } }";
        let use_off = pat_mac.rfind("bind").unwrap() as u32 + 1;
        let tree_pm = SyntaxTree::build_for_offset(pat_mac, use_off);
        let res = resolve_local_in_tree(&tree_pm, pat_mac, use_off).expect("pat macro binding");
        assert_eq!(res.name, "bind");
        assert_eq!(
            res.decl_start as usize,
            pat_mac.find("pat!(bind)").unwrap() + 5
        );

        // `resolve_local_name_in_tree_with_cfg` locates nearest preceding binding for format args.
        let fmt_src = "fn f() { let a = 1; format_args!(\"{a}\"); }";
        let fmt_off = fmt_src.find("{a}").unwrap() as u32 + 1;
        let tree_fmt = SyntaxTree::build_for_offset(fmt_src, fmt_off);
        let res_fmt = resolve_local_name_in_tree_with_cfg(&tree_fmt, fmt_src, fmt_off, "a", None)
            .expect("fmt local");
        assert_eq!(res_fmt.name, "a");
    }
}
