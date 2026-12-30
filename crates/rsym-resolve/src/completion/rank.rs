//! Candidate matching, workspace popularity, and semantic dot/path ranking.

use super::*;

#[inline]
pub(crate) fn prefix_matches(name: &str, prefix: &str) -> bool {
    if prefix.is_empty() {
        return true;
    }
    name.starts_with(prefix)
        || name
            .as_bytes()
            .get(..prefix.len())
            .is_some_and(|s| s.eq_ignore_ascii_case(prefix.as_bytes()))
}

/// Zero-allocation candidate matching & ranking for bounded member completion lists:
/// - `0`: exact match (or empty query)
/// - `1`: case-sensitive prefix match
/// - `2`: ASCII case-insensitive prefix match
/// - `3`: `snake_case` / `CamelCase` word-boundary initials match (only when `query.len() >= 2`)
/// - `4`: ordered ASCII case-insensitive subsequence match (only when `query.len() >= 2`,
///   requiring the first character to match so unrelated symbols are rejected in O(1))
#[inline]
pub(crate) fn match_candidate_rank(name: &str, query: &str) -> Option<u8> {
    if query.is_empty() || name == query {
        return Some(0);
    }
    if name.starts_with(query) {
        return Some(1);
    }
    if name
        .as_bytes()
        .get(..query.len())
        .is_some_and(|s| s.eq_ignore_ascii_case(query.as_bytes()))
    {
        return Some(2);
    }
    let qb = query.as_bytes();
    let nb = name.as_bytes();
    if qb.len() < 2
        || qb.len() > nb.len()
        || !query.is_ascii()
        || !name.is_ascii()
        || !nb[0].eq_ignore_ascii_case(&qb[0])
    {
        return None;
    }
    // Rank 3: word-boundary initials (`hb` -> `haystack_builder`, `ws` -> `WalkState`).
    {
        let mut qi = 1usize;
        let mut ni = 1usize;
        while qi < qb.len() && ni < nb.len() {
            let is_boundary = nb[ni - 1] == b'_'
                || (nb[ni].is_ascii_uppercase() && nb[ni - 1].is_ascii_lowercase());
            if is_boundary && nb[ni].eq_ignore_ascii_case(&qb[qi]) {
                qi += 1;
            }
            ni += 1;
        }
        if qi == qb.len() {
            return Some(3);
        }
    }
    // Rank 4: ordered ASCII case-insensitive subsequence (`hsb` -> `haystack_builder`).
    let mut qi = 1usize;
    let mut ni = 1usize;
    while qi < qb.len() && ni < nb.len() {
        if nb[ni].eq_ignore_ascii_case(&qb[qi]) {
            qi += 1;
        }
        ni += 1;
    }
    (qi == qb.len()).then_some(4)
}

/// Bounded fuzzy matcher for small dot-member candidate sets:
/// - Ranks `0..=4`: identical to `match_candidate_rank` (exact, prefix, initials, leading subseq).
/// - Rank `5`: non-leading ordered ASCII case-insensitive subsequence (e.g. `ystb` -> `haystack_builder`),
///   strictly requiring `query.len() >= 3` and `query.len() <= name.len()`, with zero allocations.
#[inline]
pub(crate) fn match_dot_member_rank(name: &str, query: &str) -> Option<u8> {
    if let Some(r) = match_candidate_rank(name, query) {
        return Some(r);
    }
    let qb = query.as_bytes();
    let nb = name.as_bytes();
    if qb.len() < 3 || qb.len() > nb.len() || !query.is_ascii() || !name.is_ascii() {
        return None;
    }
    let mut qi = 0usize;
    let mut ni = 0usize;
    while qi < qb.len() && ni < nb.len() {
        // Early exit if fewer remaining characters than needed.
        if nb.len() - ni < qb.len() - qi {
            return None;
        }
        if nb[ni].eq_ignore_ascii_case(&qb[qi]) {
            qi += 1;
        }
        ni += 1;
    }
    (qi == qb.len()).then_some(5)
}

/// Fast single-pass scan of the current file (up to 32 KiB centered on `byte_offset`, strictly
/// excluding the entire line containing `byte_offset`) to count file-local `.ident` (dot) or
/// `::ident` (path) working-set occurrences. Zero heap strings (borrows `&str` from `src`).
pub(super) fn collect_file_local_ident_counts(
    src: &str,
    byte_offset: u32,
    is_dot: bool,
) -> FxHashMap<&str, u16> {
    let mut counts: FxHashMap<&str, u16> = FxHashMap::default();
    let bytes = src.as_bytes();
    let off = (byte_offset as usize).min(bytes.len());
    let cur_line_start = src[..off].rfind('\n').map_or(0, |p| p + 1);
    let cur_line_end = src[off..].find('\n').map_or(bytes.len(), |p| off + p + 1);

    let win_start = off.saturating_sub(16384);
    let win_end = (off + 16384).min(bytes.len());

    let mut i = win_start;
    while i < win_end {
        if i >= cur_line_start && i < cur_line_end {
            i = cur_line_end;
            continue;
        }
        let b = bytes[i];
        if is_dot {
            if b == b'.' && !(i > 0 && bytes[i - 1] == b'.') && bytes.get(i + 1) != Some(&b'.') {
                let mut s = i + 1;
                while s < win_end && bytes[s].is_ascii_whitespace() {
                    s += 1;
                }
                if s < win_end && (bytes[s].is_ascii_alphabetic() || bytes[s] == b'_') {
                    let mut e = s + 1;
                    while e < win_end && is_ident_byte(bytes[e]) {
                        e += 1;
                    }
                    if e >= s + 2 {
                        let id = &src[s..e];
                        let ent = counts.entry(id).or_insert(0);
                        *ent = ent.saturating_add(1);
                    }
                    i = e;
                    continue;
                }
            }
        } else if b == b':' && i + 1 < win_end && bytes[i + 1] == b':' {
            let mut s = i + 2;
            while s < win_end && bytes[s].is_ascii_whitespace() {
                s += 1;
            }
            if s < win_end && (bytes[s].is_ascii_alphabetic() || bytes[s] == b'_') {
                let mut e = s + 1;
                while e < win_end && is_ident_byte(bytes[e]) {
                    e += 1;
                }
                if e >= s + 2 {
                    let id = &src[s..e];
                    let ent = counts.entry(id).or_insert(0);
                    *ent = ent.saturating_add(1);
                }
                i = e;
                continue;
            }
            i += 2;
            continue;
        }
        i += 1;
    }
    counts
}

/// Find `(ws_file_idx, local_fn_idx)` for the current query position so workspace-wide reference
/// popularity STRICTLY excludes the current function (zero data leakage).
pub(super) fn locate_current_ws_file_and_fn(
    world: &rsym_store::MmapWorld,
    resolved_path: &Path,
    byte_offset: u32,
) -> (Option<u16>, Option<u16>) {
    let target = resolved_path.to_string_lossy();
    let ws_files = world.ws_files();
    let ws_file_idx = ws_files.iter().enumerate().find_map(|(idx, _)| {
        let p = world.ws_file_path(idx as u16);
        (p == target.as_ref() || resolved_path.ends_with(p)).then_some(idx as u16)
    });
    let Some(wfi) = ws_file_idx else {
        return (None, None);
    };
    let f = &ws_files[wfi as usize];
    let spans = world.ws_fn_spans();
    let start = f.fn_base as usize;
    let end = (start + f.fn_count as usize).min(spans.len());
    let mut best_fn: Option<(u16, u32)> = None;
    for (local_i, sp) in spans[start..end].iter().enumerate() {
        let sp_end = sp.body_start.saturating_add(sp.body_len);
        if byte_offset >= sp.body_start
            && byte_offset <= sp_end
            && best_fn.is_none_or(|(_, best_len)| sp.body_len < best_len)
        {
            best_fn = Some((local_i as u16, sp.body_len));
        }
    }
    (Some(wfi), best_fn.map(|(i, _)| i))
}

/// Leak-free workspace reference popularity score (clangd-style `log2(1 + refs)`):
/// counts functions across the workspace referencing `name` with matching `ctx_mask`,
/// STRICTLY excluding `(cur_ws_file, cur_fn_idx)`.
pub(super) fn workspace_popularity_score(
    world: &rsym_store::MmapWorld,
    name: &str,
    ctx_mask: u8,
    cur_ws_file: Option<u16>,
    cur_fn_idx: Option<u16>,
    buf: &mut Vec<(u16, u16, u8)>,
) -> i32 {
    world.decode_ident_postings(hash64_str(name), buf);
    if buf.is_empty() {
        return 0;
    }
    let mut other_fns = 0u32;
    let mut same_file_other_fns = 0u32;
    for &(wf, fn_i, mask) in buf.iter() {
        if (mask & ctx_mask) == 0 {
            continue;
        }
        if cur_ws_file == Some(wf) {
            if cur_fn_idx.is_none() || cur_fn_idx == Some(fn_i) {
                // Strictly exclude current function (and whole current file if fn_idx unknown).
                continue;
            }
            same_file_other_fns += 1;
        }
        other_fns += 1;
    }
    if other_fns == 0 {
        return 0;
    }
    let global_pts = ((other_fns + 1).ilog2() as i32) * 22;
    let local_fn_pts = (same_file_other_fns.min(4) as i32) * 14;
    global_pts + local_fn_pts
}

#[inline]
fn detail_param_parens(detail: &str) -> Option<(usize, usize)> {
    if let Some((_, lp, rp)) = super::snippet::find_fn_param_parens(detail) {
        return Some((lp, rp));
    }
    let lp = detail.find('(')?;
    let rp = crate::text_scan::find_matching_delim_byte(
        detail.as_bytes(),
        lp,
        b'(',
        b')',
        false,
        true,
        usize::MAX,
    )?;
    Some((lp, rp))
}

#[inline]
pub(super) fn method_detail_non_self_param_count(detail: &str) -> Option<usize> {
    let (lp, rp) = detail_param_parens(detail)?;
    let inner = detail[lp + 1..rp].trim();
    if inner.is_empty() {
        return Some(0);
    }
    let mut count = 0usize;
    for part in split_top_level_commas(inner) {
        if !is_self_param_fragment(part) {
            count += 1;
        }
    }
    Some(count)
}

#[inline]
fn strip_trailing_where_clause(s: &str) -> &str {
    let s = super::snippet::skip_ws_and_comments(s);
    let bytes = s.as_bytes();
    let mut paren = 0i32;
    let mut angle = 0i32;
    let mut brack = 0i32;
    let mut curly = 0i32;
    let mut i = 0usize;
    while i < bytes.len() {
        if let Some(next) = crate::text_scan::skip_rust_comment_or_string(bytes, i) {
            i = next;
            continue;
        }
        match bytes[i] {
            b'-' if bytes.get(i + 1) == Some(&b'>') => {
                i += 2;
                continue;
            }
            b'(' => paren += 1,
            b')' => paren = (paren - 1).max(0),
            b'<' => angle += 1,
            b'>' => angle = (angle - 1).max(0),
            b'[' => brack += 1,
            b']' => brack = (brack - 1).max(0),
            b'{' => curly += 1,
            b'}' => curly = (curly - 1).max(0),
            b'w' if paren == 0
                && angle == 0
                && brack == 0
                && curly == 0
                && bytes.get(i..i + 5) == Some(b"where")
                && (i == 0 || !is_ident_byte(bytes[i - 1]))
                && bytes.get(i + 5).is_none_or(|&b| !is_ident_byte(b)) =>
            {
                return s[..i].trim_end();
            }
            _ => {}
        }
        i += 1;
    }
    s.trim_end()
}

#[inline]
pub(super) fn detail_return_type_str<'a>(kind: &str, detail: &'a str) -> Option<&'a str> {
    if matches!(kind, "method" | "fn") {
        let (_, rp) = detail_param_parens(detail)?;
        let rest = super::snippet::skip_ws_and_comments(&detail[rp + 1..]);
        let rhs = super::snippet::skip_ws_and_comments(rest.strip_prefix("->")?).trim_end();
        (!rhs.is_empty()).then_some(rhs)
    } else if kind == "field" {
        let r = detail.trim();
        (!r.is_empty()).then_some(r)
    } else {
        None
    }
}

/// Positively determine whether a rendered method detail declares a unit (`()`) return type.
/// Returns `false` when the signature cannot be parsed cleanly (never blindly appends `;`).
#[inline]
pub(super) fn detail_is_unit_return(detail: &str) -> bool {
    let Some((_, rp)) = detail_param_parens(detail) else {
        return false;
    };
    let tail = super::snippet::skip_ws_and_comments(&detail[rp + 1..]);
    if tail.is_empty()
        || tail
            .strip_prefix("where")
            .is_some_and(|r| r.is_empty() || r.starts_with(char::is_whitespace))
    {
        return true;
    }
    if let Some(after_arrow) = tail.strip_prefix("->") {
        return strip_trailing_where_clause(after_arrow) == "()";
    }
    false
}

#[inline]
pub(super) fn is_callable_field_detail(detail: Option<&str>) -> bool {
    let Some(d) = detail else {
        return false;
    };
    let t = d.trim();
    t.starts_with("fn(")
        || t.starts_with("unsafe fn(")
        || t.starts_with("extern ")
        || t.contains("Fn(")
        || t.contains("FnMut(")
        || t.contains("FnOnce(")
}

#[inline]
pub(super) fn is_universal_blanket_dot_method(name: &str) -> bool {
    matches!(
        name,
        "clone"
            | "clone_from"
            | "into"
            | "try_into"
            | "borrow"
            | "borrow_mut"
            | "from"
            | "try_from"
            | "type_id"
            | "to_owned"
    )
}

#[inline]
fn context_explicitly_expects_blanket(name: &str, site_ctx: &CompletionSiteCtx) -> bool {
    if site_ctx.expected_name.as_deref() == Some(name) {
        return true;
    }
    let exp = site_ctx.expected_ty_head.as_deref();
    match name {
        "clone" | "clone_from" => exp == Some("Clone"),
        "into" | "try_into" => matches!(exp, Some("Into" | "TryInto")),
        "borrow" | "borrow_mut" => matches!(exp, Some("Borrow" | "BorrowMut")),
        "from" | "try_from" => matches!(exp, Some("From" | "TryFrom")),
        "type_id" => exp == Some("TypeId"),
        "to_owned" => matches!(
            exp,
            Some("String" | "PathBuf" | "OsString" | "CString" | "Vec")
        ),
        _ => false,
    }
}

#[inline]
pub(super) fn is_idiomatic_dot_method(name: &str) -> bool {
    matches!(
        name,
        "len"
            | "is_empty"
            | "push"
            | "push_str"
            | "iter"
            | "iter_mut"
            | "into_iter"
            | "unwrap"
            | "expect"
            | "clone"
            | "map"
            | "map_err"
            | "and_then"
            | "or_else"
            | "to_owned"
            | "to_string"
            | "to_string_lossy"
            | "as_str"
            | "as_bytes"
            | "as_ref"
            | "as_mut"
            | "insert"
            | "get"
            | "get_mut"
            | "contains"
            | "contains_key"
            | "unwrap_or"
            | "unwrap_or_else"
            | "unwrap_or_default"
            | "ok"
            | "ok_or"
            | "ok_or_else"
            | "is_some"
            | "is_none"
            | "is_ok"
            | "is_err"
            | "first"
            | "last"
            | "pop"
            | "extend"
            | "collect"
            | "filter"
            | "filter_map"
            | "find"
            | "next"
            | "enumerate"
            | "any"
            | "all"
            | "trim"
            | "starts_with"
            | "ends_with"
            | "split"
            | "join"
            | "into"
            | "read"
            | "write"
            | "write_all"
            | "parse"
            | "take"
            | "replace"
            | "lines"
            | "chars"
            | "bytes"
            | "exists"
            | "is_dir"
            | "is_file"
            | "display"
            | "clear"
            | "remove"
            | "retain"
            | "sort"
            | "copied"
            | "cloned"
            | "zip"
            | "skip"
            | "count"
    )
}

#[inline]
pub(super) fn is_obscure_low_level_method(name: &str) -> bool {
    name.starts_with('_')
        || name.ends_with("_unchecked")
        || name.ends_with("_ptr")
        || name.ends_with("_non_null")
        || name.starts_with("align_to")
        || name.starts_with("as_ascii")
        || name.starts_with("spare_capacity")
        || name.starts_with("into_raw_parts")
        || name.starts_with("from_raw_parts")
        || name.starts_with("assume_init")
        || name.starts_with("ceil_char_boundary")
        || name.starts_with("floor_char_boundary")
        || name.starts_with("escape_unicode")
        || name.starts_with("escape_debug")
        || name.starts_with("escape_default")
        || name.starts_with("encode_utf16")
        || name.starts_with("select_nth_unstable")
        || matches!(
            name,
            "allocator"
                | "as_non_null"
                | "as_mut_ptr"
                | "as_ptr"
                | "as_mut_ptr_range"
                | "as_ptr_range"
                | "leak"
                | "set_len"
                | "array_chunks"
                | "array_chunks_mut"
                | "array_windows"
                | "advance_by"
        )
}

#[inline]
pub(super) fn is_integer_ty_head(head: &str) -> bool {
    matches!(
        head,
        "usize"
            | "isize"
            | "u8"
            | "u16"
            | "u32"
            | "u64"
            | "u128"
            | "i8"
            | "i16"
            | "i32"
            | "i64"
            | "i128"
    )
}

#[inline]
pub(super) fn scan_ident_after_dot(src: &str, dot_pos: usize) -> Option<&str> {
    let bytes = src.as_bytes();
    let mut i = dot_pos.saturating_add(1);
    skip_ws_and_comments_bounded(bytes, &mut i, true, 64);
    if i >= bytes.len() || !(bytes[i].is_ascii_alphabetic() || bytes[i] == b'_') {
        return None;
    }
    let start = i;
    i += 1;
    while i < bytes.len() && is_ident_byte(bytes[i]) {
        i += 1;
    }
    Some(strip_raw_ident(&src[start..i]))
}

#[inline]
pub(super) fn is_option_or_result_chain_method(name: &str) -> bool {
    matches!(
        name,
        "unwrap"
            | "expect"
            | "unwrap_or"
            | "unwrap_or_else"
            | "unwrap_or_default"
            | "unwrap_err"
            | "expect_err"
            | "and_then"
            | "or_else"
            | "is_some"
            | "is_none"
            | "is_ok"
            | "is_err"
            | "ok"
            | "err"
            | "ok_or"
            | "ok_or_else"
            | "map_err"
            | "map_or"
            | "map_or_else"
            | "as_deref"
            | "as_deref_mut"
            | "transpose"
            | "flatten"
    )
}

#[inline]
pub(super) fn is_iter_chain_method(name: &str) -> bool {
    matches!(
        name,
        "collect"
            | "all"
            | "any"
            | "filter"
            | "filter_map"
            | "flat_map"
            | "enumerate"
            | "take"
            | "skip"
            | "fold"
            | "try_fold"
            | "rfold"
            | "count"
            | "for_each"
            | "next"
            | "nth"
            | "last"
            | "zip"
            | "chain"
            | "rev"
            | "copied"
            | "cloned"
            | "position"
            | "rposition"
            | "find"
            | "rfind"
            | "find_map"
            | "sum"
            | "product"
            | "reduce"
            | "max_by_key"
            | "min_by_key"
            | "step_by"
            | "cycle"
            | "take_while"
            | "skip_while"
            | "map_while"
            | "partition"
            | "unzip"
            | "peekable"
            | "fuse"
    )
}

#[inline]
pub(super) fn is_terminal_iter_method(name: &str) -> bool {
    matches!(
        name,
        "collect"
            | "count"
            | "next"
            | "last"
            | "nth"
            | "fold"
            | "try_fold"
            | "reduce"
            | "sum"
            | "product"
            | "all"
            | "any"
            | "find"
            | "find_map"
            | "position"
            | "rposition"
            | "max"
            | "min"
            | "max_by"
            | "min_by"
            | "max_by_key"
            | "min_by_key"
            | "for_each"
            | "try_for_each"
            | "cmp"
            | "eq"
            | "ne"
            | "size_hint"
    )
}

#[inline]
pub(super) fn is_word_overlap_stopword(w: &str) -> bool {
    w.len() < 3
        || matches!(
            w,
            "get"
                | "set"
                | "new"
                | "the"
                | "for"
                | "with"
                | "from"
                | "into"
                | "self"
                | "mut"
                | "ref"
                | "val"
                | "res"
                | "ret"
                | "tmp"
                | "opt"
                | "arg"
                | "args"
                | "out"
                | "inp"
                | "src"
                | "dst"
                | "std"
                | "core"
                | "pub"
                | "use"
                | "let"
                | "true"
                | "false"
                | "some"
                | "none"
                | "err"
        )
}

/// Split a snake_case or CamelCase identifier into lowercase words (length >= 3, non-stopwords).
pub(super) fn split_ident_words(ident: &str, out: &mut Vec<String>) {
    let s = strip_raw_ident(ident);
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'_' || !bytes[i].is_ascii_alphanumeric() {
            i += 1;
            continue;
        }
        let start = i;
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_alphanumeric() {
            let prev = bytes[i - 1];
            let cur = bytes[i];
            let next = bytes.get(i + 1).copied();
            if (prev.is_ascii_lowercase() && cur.is_ascii_uppercase())
                || (prev.is_ascii_uppercase()
                    && cur.is_ascii_uppercase()
                    && next.is_some_and(|n| n.is_ascii_lowercase()))
            {
                break;
            }
            i += 1;
        }
        let w = s[start..i].to_ascii_lowercase();
        if !is_word_overlap_stopword(&w) && !out.iter().any(|x| x == &w) {
            out.push(w);
        }
    }
}

/// Compute meaningful word overlap score between `cand_label` and target context words
/// (using exact word equality or 4+ char prefix stem match like `attrs` <-> `attribute`).
pub(super) fn ident_word_overlap_score(cand_label: &str, target_words: &[String]) -> i32 {
    if target_words.is_empty() {
        return 0;
    }
    let mut cwords = Vec::new();
    split_ident_words(cand_label, &mut cwords);
    if cwords.is_empty() {
        return 0;
    }
    let mut hits = 0i32;
    for cw in &cwords {
        if target_words.iter().any(|tw| {
            tw == cw
                || (tw.len() >= 4
                    && cw.len() >= 4
                    && (cw.starts_with(tw.as_str())
                        || tw.starts_with(cw.as_str())
                        || (tw.ends_with('s') && cw.starts_with(&tw[..tw.len() - 1]))))
        }) {
            hits += 1;
        }
    }
    (hits * 55).min(165)
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum VariantShape {
    Unit,
    Tuple(usize),
    Record,
}

pub(super) fn classify_variant_shape(detail: Option<&str>) -> VariantShape {
    let Some(d) = detail else {
        return VariantShape::Unit;
    };
    if d.contains('{') {
        VariantShape::Record
    } else if let Some(lp) = d.find('(')
        && let Some(rp) = d.rfind(')')
        && rp >= lp
    {
        let inner = d[lp + 1..rp].trim();
        let cnt = if inner.is_empty() {
            0
        } else {
            split_top_level_commas(inner).len()
        };
        VariantShape::Tuple(cnt)
    } else {
        VariantShape::Unit
    }
}

#[inline]
pub(super) fn is_legacy_primitive_module_name(name: &str) -> bool {
    crate::std_tables::is_int_prim(name)
        || crate::std_tables::is_float_prim(name)
        || matches!(name, "str" | "char" | "bool" | "primitive")
}

#[inline]
pub(super) fn is_iterator_like_method(name: &str, ret_head: Option<&str>) -> bool {
    matches!(
        name,
        "iter"
            | "iter_mut"
            | "into_iter"
            | "lines"
            | "chars"
            | "char_indices"
            | "bytes"
            | "split"
            | "split_whitespace"
            | "keys"
            | "values"
            | "drain"
            | "entries"
            | "components"
            | "ancestors"
            | "enumerate"
            | "zip"
            | "chain"
            | "map"
            | "filter"
            | "filter_map"
            | "flat_map"
            | "copied"
            | "cloned"
            | "rev"
            | "skip"
            | "take"
    ) || ret_head.is_some_and(|h| {
        h.contains("Iter")
            || matches!(
                h,
                "Lines"
                    | "Chars"
                    | "CharIndices"
                    | "Bytes"
                    | "Split"
                    | "Drain"
                    | "Keys"
                    | "Values"
                    | "Map"
                    | "Filter"
                    | "FilterMap"
                    | "FlatMap"
                    | "Enumerate"
                    | "Zip"
                    | "Chain"
            )
    })
}

/// Standard-LSP in-scope prefix match: for 0- or 1-char prefixes, return ALL valid in-scope
/// candidates (ranking prefix matches ahead of non-matches) so client-side fuzzy matching and
/// RA-style single-char trigger fixtures work seamlessly without affecting out-of-scope flyimport.
#[inline]
pub(super) fn in_scope_prefix_matches(candidate: &str, prefix: &str) -> bool {
    prefix.len() <= 1 || prefix_matches(candidate, prefix)
}

/// Smart-case fuzzy FST match rank for flyimport candidates (lower is better):
/// `0` = exact prefix, `1` = case-insensitive prefix, `2` = substring, `3` = subsequence.
pub(super) fn flyimport_fuzzy_rank(cand: &str, prefix: &str) -> Option<u8> {
    if prefix.is_empty() {
        return None;
    }
    if cand.starts_with(prefix) {
        return Some(0);
    }
    let has_upper = prefix.bytes().any(|b| b.is_ascii_uppercase());
    let all_upper = has_upper && !prefix.bytes().any(|b| b.is_ascii_lowercase());
    if has_upper && !all_upper {
        // Mixed-case prefix (`Rc`, `Tes`): strictly case-sensitive prefix only
        // (`Rc` -> `Rc`/`Rcar`, NOT `RC`; `Tes` -> neither `test_function` nor `TEST_CONST`).
        return None;
    }
    if prefix.len() <= 2 {
        if all_upper {
            // Short all-uppercase prefix (`RC`): exact prefix only (already handled above).
            return None;
        }
        if cand.len() >= prefix.len()
            && cand.as_bytes()[..prefix.len()].eq_ignore_ascii_case(prefix.as_bytes())
        {
            return Some(1);
        }
        return None;
    }
    if all_upper {
        // All-uppercase prefix (`TES`): case-sensitive substring match.
        if cand.contains(prefix) {
            return Some(2);
        }
        return None;
    }
    // All-lowercase prefix (`hir`, `this`, `curli`, `tes`, `foo`): case-insensitive prefix > substring > subsequence.
    let cl = cand.to_ascii_lowercase();
    let pl = prefix.to_ascii_lowercase();
    if cl.starts_with(&pl) {
        return Some(1);
    }
    if cl.contains(&pl) {
        return Some(2);
    }
    let mut pi = 0usize;
    let pb = pl.as_bytes();
    for &cb in cl.as_bytes() {
        if cb == pb[pi] {
            pi += 1;
            if pi == pb.len() {
                return Some(3);
            }
        }
    }
    None
}

/// Collect deduplicated semantic context words (expected binding name, enclosing fn name,
/// call argument words, match arm pattern words) for dot and path ranking.
fn collect_ranking_context_words(site_ctx: &CompletionSiteCtx) -> Vec<String> {
    let mut context_words: Vec<String> = Vec::new();
    if let Some(en) = site_ctx.expected_name.as_deref() {
        split_ident_words(en, &mut context_words);
    }
    if let Some(ref efn) = site_ctx.enclosing_fn_name {
        split_ident_words(efn, &mut context_words);
    }
    for w in site_ctx
        .call_arg_words
        .iter()
        .chain(site_ctx.match_arm_pat_words.iter())
    {
        if !context_words.iter().any(|x| x == w) {
            context_words.push(w.clone());
        }
    }
    context_words
}

const STAGE2_RERANK_WINDOW: usize = 16;

/// Scan ONLY the enclosing function strictly before the current line (bounded to <= 4 KiB
/// backward) to measure enclosing-function usage count and recency (`min_dist_bytes`) without
/// leaking anything from the cursor line.
fn collect_enclosing_fn_recency(
    tree: &crate::syntax_tree::SyntaxTree,
    src: &str,
    cursor_byte: u32,
) -> FxHashMap<String, (u32, usize)> {
    let mut stats: FxHashMap<String, (u32, usize)> = FxHashMap::default();
    let cur = (cursor_byte as usize).min(src.len());
    let cur_line_start = src[..cur].rfind('\n').map_or(0, |i| i + 1);
    if cur_line_start == 0 {
        return stats;
    }
    let mut fn_start = 0usize;
    for node in &tree.nodes {
        if node.kind == rsym_parser::SyntaxKind::FN
            && node.byte_start != u32::MAX
            && node.byte_start <= cursor_byte
            && cursor_byte <= node.byte_end
            && (node.byte_start as usize) > fn_start
        {
            fn_start = node.byte_start as usize;
        }
    }
    let scan_start = src.ceil_char_boundary(fn_start.max(cur_line_start.saturating_sub(4096)));
    if scan_start >= cur_line_start {
        return stats;
    }
    let slice = &src[scan_start..cur_line_start];
    let bytes = slice.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_alphabetic() || b == b'_' {
            let s = i;
            i += 1;
            while i < bytes.len() && is_ident_byte(bytes[i]) {
                i += 1;
            }
            let ident = &slice[s..i];
            if ident.len() >= 2 && !is_universal_blanket_dot_method(ident) {
                let dist = cur_line_start.saturating_sub(scan_start + i);
                let entry = stats.entry(ident.to_owned()).or_insert((0, usize::MAX));
                entry.0 = entry.0.saturating_add(1);
                if dist < entry.1 {
                    entry.1 = dist;
                }
            }
        } else {
            i += 1;
        }
    }
    stats
}

/// Parse a candidate's value / return `TypeExpr` from its completion detail string.
fn parse_candidate_value_type(cand: &CompletionCandidate) -> Option<crate::sig::TypeExpr> {
    let det = cand.label_detail.as_deref().or(cand.detail.as_deref())?;
    let raw = match cand.kind.as_str() {
        "method" | "fn" => detail_return_type_str(&cand.kind, det)?,
        "field" | "local" | "const" | "static" => {
            let s = det.trim();
            if let Some((_, rhs)) = s.split_once(':')
                && !s.starts_with("fn(")
                && !s.starts_with("unsafe fn(")
            {
                rhs.split('=').next().unwrap_or(rhs).trim()
            } else {
                s
            }
        }
        _ => return None,
    };
    let clean = raw.trim();
    if clean.is_empty() || clean == "_" {
        return None;
    }
    crate::sig::parse_type_expr(clean)
}

/// Deterministic semantic type compatibility score between a candidate's value/return type and the
/// substituted expected type (`expected_ty` from call-arg param, `let x: Ty`, or `fn -> Ty`).
fn score_type_expr_compatibility(
    cand_ty: &crate::sig::TypeExpr,
    expected_ty: &crate::sig::TypeExpr,
) -> i32 {
    let exp_head = expected_ty.head_name().unwrap_or("");
    let cand_head = cand_ty.head_name().unwrap_or("");
    if exp_head.is_empty() || exp_head == "_" || cand_head.is_empty() || cand_head == "_" {
        return 0;
    }
    if cand_head == "()" && exp_head != "()" {
        return -100;
    }
    // Check exact normalized equality (head + ref + non-wildcard generic args).
    let norm_disp = |t: &crate::sig::TypeExpr| t.display_string();
    if norm_disp(cand_ty) == norm_disp(expected_ty) {
        return 190;
    }
    // Borrow / Deref coercion compatibility (`String` -> `&str`, `Vec<T>` -> `&[T]`,
    // `PathBuf` -> `&Path`, `OsString` -> `&OsStr`, `CString` -> `&CStr`, `T` <-> `&T`).
    if expected_ty.is_ref {
        if exp_head == "str" && matches!(cand_head, "String" | "str" | "Cow") {
            return 145;
        }
        if expected_ty.is_slice() && matches!(cand_head, "Vec" | "[slice]") {
            if let (Some(ca), Some(ea)) = (cand_ty.args.first(), expected_ty.args.first())
                && ca.head_name() != Some("_")
                && ea.head_name() != Some("_")
                && ca.head_name() != ea.head_name()
            {
                return -50;
            }
            return 145;
        }
        if (exp_head == "Path" && matches!(cand_head, "PathBuf" | "Path"))
            || (exp_head == "OsStr" && matches!(cand_head, "OsString" | "OsStr"))
            || (exp_head == "CStr" && matches!(cand_head, "CString" | "CStr"))
        {
            return 145;
        }
    }
    // Same head comparison (including checking generic arg agreement vs conflict).
    if cand_head == exp_head {
        if !cand_ty.args.is_empty() && !expected_ty.args.is_empty() {
            let mut saw_concrete_match = false;
            let mut saw_concrete_conflict = false;
            for (ca, ea) in cand_ty.args.iter().zip(expected_ty.args.iter()) {
                let ch = ca.head_name().unwrap_or("");
                let eh = ea.head_name().unwrap_or("");
                if ch.is_empty() || eh.is_empty() || ch == "_" || eh == "_" {
                    continue;
                }
                if ch == eh {
                    saw_concrete_match = true;
                } else {
                    saw_concrete_conflict = true;
                }
            }
            if saw_concrete_conflict {
                return -75;
            }
            if saw_concrete_match {
                return 165;
            }
        }
        return if cand_ty.is_ref == expected_ty.is_ref {
            150
        } else {
            115
        };
    }
    0
}

type ScoredCandidate = (u8, u8, i32, u8, CompletionCandidate);
type Stage2Entry = (u8, u8, i32, usize, ScoredCandidate);
type IdentStage2GroupKey = (bool, bool, u8, u8, bool);
type IdentStage2Entry = (IdentStage2GroupKey, i32, usize, CompletionCandidate);

#[inline(never)]
fn sort_scored_candidates(scored: &mut [ScoredCandidate]) {
    rsym_store::sort_unstable_by_cmp(scored, |a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| b.2.cmp(&a.2))
            .then_with(|| a.3.cmp(&b.3))
            .then_with(|| a.4.label.cmp(&b.4.label))
    });
}

/// Stage-2 deterministic reranker operating strictly on the top `<= 16` candidates produced by
/// Stage 1, preserving `(out_tier, mrank)` tier invariants while refining ordering using:
/// (1) substituted expected argument/binding/return `TypeExpr` compatibility & param name,
/// (2) inherent vs blanket/trait-import preference,
/// (3) enclosing-function usage & recency (strictly excluding current line),
/// (4) call arity / receiver syntax match, and
/// (5) deterministic tie-breaking (`stage1_idx`, `label`).
fn rerank_top_candidates_stage2(
    scored: &mut [ScoredCandidate],
    tree: &crate::syntax_tree::SyntaxTree,
    src: &str,
    cursor_byte: u32,
    site_ctx: &CompletionSiteCtx,
    is_dot: bool,
) {
    let window = scored.len().min(STAGE2_RERANK_WINDOW);
    if window <= 1 {
        return;
    }
    let fn_recency = collect_enclosing_fn_recency(tree, src, cursor_byte);
    let expected_ty = site_ctx.expected_ty.as_ref();
    let expected_name = site_ctx.expected_name.as_deref();
    let mut name_words: Vec<String> = Vec::new();
    if let Some(en) = expected_name {
        split_ident_words(en, &mut name_words);
    }

    let mut stage2: Vec<Stage2Entry> = Vec::with_capacity(window);
    for (stage1_idx, item) in scored[..window].iter().cloned().enumerate() {
        let (out_tier, mrank, s1_score, orig_tier, ref cand) = item;
        let mut delta: i32 = 0;

        // (1) Substituted expected argument/binding/return type compatibility.
        if let Some(exp_ty) = expected_ty
            && let Some(cand_ty) = parse_candidate_value_type(cand)
        {
            delta += score_type_expr_compatibility(&cand_ty, exp_ty);
        }
        if let Some(en) = expected_name {
            if cand.label == en {
                delta += 95;
            } else if !name_words.is_empty() {
                delta += ident_word_overlap_score(&cand.label, &name_words).min(75);
            }
        }

        // (2) Inherent vs blanket/trait-import preference.
        // Note: `tier2/probe_complete.rs` emits fields at tier 0, inherent methods at tier 1,
        // in-scope trait methods at tier 2, and prelude blanket methods at tier 3.
        if is_dot && cand.kind == "method" {
            match orig_tier {
                0 | 1 => delta += 30,
                2 if !is_universal_blanket_dot_method(&cand.label) => delta -= 5,
                _ => delta -= 35,
            }
        } else if cand.needs_import {
            delta -= 25;
        }

        // (3) Enclosing-function usage & recency (excluding current line & universal blanket names).
        if let Some(&(cnt, dist)) = fn_recency.get(&cand.label) {
            let recency_pts = if dist <= 250 {
                45
            } else if dist <= 1000 {
                25
            } else {
                12
            };
            delta += recency_pts + (cnt.min(4) as i32) * 8;
        }

        // (4) Call arity & receiver syntax match reinforcement.
        let det = cand.label_detail.as_deref().or(cand.detail.as_deref());
        if matches!(cand.kind.as_str(), "method" | "fn")
            && let Some(d) = det
            && let Some(pcnt) = method_detail_non_self_param_count(d)
        {
            if let Some(exp_args) = site_ctx.call_arg_count {
                if pcnt == exp_args {
                    delta += 35;
                } else {
                    delta -= 35;
                }
            } else if !site_ctx.is_call_followed
                && !site_ctx.is_callback_arg
                && site_ctx.is_value_expr
                && pcnt == 0
            {
                delta += 16;
            }
        }

        stage2.push((
            out_tier,
            mrank,
            s1_score.saturating_add(delta),
            stage1_idx,
            item,
        ));
    }

    rsym_store::sort_unstable_by_cmp(&mut stage2, |a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| b.2.cmp(&a.2))
            .then_with(|| a.3.cmp(&b.3))
            .then_with(|| (a.4).4.label.cmp(&(b.4).4.label))
    });
    for (slot, (_, _, _, _, item)) in scored[..window].iter_mut().zip(stage2) {
        *slot = item;
    }
}

impl NavEngine {
    /// Post-filter (anti-leakage), augment missing sysroot/blanket methods, and semantically rank
    /// dot-member completion candidates.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn post_filter_and_rank_dot(
        &self,
        from_crate: u16,
        file_id: u16,
        from_mod: u32,
        inline_path: &[String],
        enclosing_item: Option<u32>,
        resolved_path: &Path,
        src: &str,
        dot_byte: u32,
        byte_offset: u32,
        prefix: &str,
        allow_call_snippet: bool,
        tree: &crate::syntax_tree::SyntaxTree,
        overlay: Option<&DirtyOverlay>,
        allow_unstable: bool,
        attr_cache: &mut AttrCheckCache,
        res: &mut CompletionResult,
    ) {
        let tier2_had_real_members = res
            .items
            .iter()
            .any(|it| !matches!(it.kind.as_str(), "snippet" | "keyword"));
        let prefix_start = (byte_offset as usize).saturating_sub(prefix.len()) as u32;
        let mut site_ctx = analyze_site_context(tree, src, prefix_start, byte_offset, false, true);
        if site_ctx.expected_ty.is_none()
            && let Some(ref call_arg) = site_ctx.enclosing_call_arg
            && let Some((param_ty, param_name)) = self.resolve_call_arg_expected_type(
                tree,
                from_crate,
                file_id,
                from_mod,
                inline_path,
                enclosing_item,
                src,
                call_arg,
                overlay,
            )
        {
            if let Some(h) = param_ty.head_name()
                && !h.is_empty()
                && h != "_"
            {
                site_ctx.expected_ty_head = Some(h.to_owned());
            }
            site_ctx.expected_ty = Some(param_ty);
            if site_ctx.expected_name.is_none() {
                site_ctx.expected_name = param_name;
            }
        }

        // 0. Augment real resolved dot receivers with missing macro-generated primitive integer
        //    inherent methods, raw pointer methods, universal prelude blanket methods, and
        //    explicitly imported blanket/extension trait methods ONLY when external sysroot is loaded.
        let pre_dot_raw = src[..(dot_byte as usize).min(src.len())].trim_end();
        let is_const_ptr_recv =
            pre_dot_raw.ends_with(".as_ptr()") || pre_dot_raw.ends_with(".cast_const()");
        let is_mut_ptr_recv = pre_dot_raw.ends_with(".as_mut_ptr()")
            || pre_dot_raw.ends_with(".cast_mut()")
            || pre_dot_raw.ends_with(".cast()");
        let is_raw_ptr_recv = is_const_ptr_recv || is_mut_ptr_recv;
        if !res.items.is_empty() || is_raw_ptr_recv {
            let sys_ids = self.resolver.sysroot_crate_ids();
            let has_ext_sysroot = self.has_external_sysroot(from_crate, src);
            if has_ext_sysroot
                && !self
                    .resolver
                    .is_no_implicit_prelude(from_crate, from_mod, inline_path, overlay)
            {
                let mut existing: FxHashSet<String> =
                    res.items.iter().map(|it| it.label.clone()).collect();

                // 0a. Raw pointer inherent methods (`*const T` / `*mut T`) when the receiver is
                //     a pointer-producing call (`.as_ptr()`, `.as_mut_ptr()`, `.cast*()`), and
                //     primitive integer inherent methods (Rust 1.100+ `core` generates `impl u32`
                //     via `uint_impl!`/`int_impl!` macros, leaving only `core::fmt::num::format_into`
                //     + `Ord`/`PartialOrd` methods in `res.items`).
                let is_core_int_recv = !existing.contains("saturating_add")
                    && res.items.iter().any(|it| {
                        it.label == "format_into"
                            && it
                                .def_id
                                .is_some_and(|g| sys_ids.iter().flatten().any(|&c| c == g.crate_id))
                    });
                if is_mut_ptr_recv && !existing.contains("cast_const") {
                    emit_static_dot_methods(
                        crate::std_tables::MUT_PTR_METHODS,
                        prefix,
                        allow_call_snippet,
                        0,
                        &mut existing,
                        &mut res.items,
                    );
                    emit_static_dot_methods(
                        crate::std_tables::CONST_PTR_METHODS,
                        prefix,
                        allow_call_snippet,
                        0,
                        &mut existing,
                        &mut res.items,
                    );
                } else if is_const_ptr_recv && !existing.contains("is_null") {
                    emit_static_dot_methods(
                        crate::std_tables::CONST_PTR_METHODS,
                        prefix,
                        allow_call_snippet,
                        0,
                        &mut existing,
                        &mut res.items,
                    );
                } else if is_core_int_recv {
                    emit_static_dot_methods(
                        PRIM_INT_DOT_METHODS,
                        prefix,
                        allow_call_snippet,
                        1,
                        &mut existing,
                        &mut res.items,
                    );
                }

                // 0b. O(1) FST universal prelude blanket methods (`Into::into`, `TryInto::try_into`)
                //     and `ToString::to_string` on `str`/Display/printable types (zero `CrateModTree` builds!).
                let has_real_member = res
                    .items
                    .iter()
                    .any(|it| !matches!(it.kind.as_str(), "snippet" | "keyword"));
                if has_real_member {
                    for (tname, mname, det) in [
                        ("Into", "into", "fn(self) -> T"),
                        ("TryInto", "try_into", "fn(self) -> Result<T, Self::Error>"),
                    ] {
                        if prefix_matches(mname, prefix)
                            && !existing.contains(mname)
                            && let Some(tr_gid) = self.lookup_sysroot_trait_fst(&sys_ids, tname)
                        {
                            let fgid = self
                                .resolver
                                .find_direct_child_by_name(tr_gid, mname, true, overlay)
                                .into_iter()
                                .next();
                            existing.insert(mname.to_owned());
                            res.items.push(make_candidate_parts(
                                mname.to_owned(),
                                "method",
                                Some(det.to_owned()),
                                Some(det.to_owned()),
                                allow_call_snippet.then(|| format!("{mname}()$0")),
                                2,
                                fgid,
                            ));
                        }
                    }

                    // `ToString::to_string` on `str`/`String`/Display/formatted receivers
                    // (uses O(1) FST lookup — `ToString` lives in `alloc::string`, not `find_std_lang_trait_fast`!).
                    let looks_displayable = (existing.contains("as_bytes")
                        && existing.contains("len"))
                        || existing.contains("fmt")
                        || existing.contains("to_owned")
                        || (existing.contains("eq") && existing.contains("ne"))
                        || (existing.contains("collect") && existing.contains("count"))
                        || is_core_int_recv;
                    if looks_displayable
                        && prefix_matches("to_string", prefix)
                        && !existing.contains("to_string")
                        && let Some(tr_gid) = self.lookup_sysroot_trait_fst(&sys_ids, "ToString")
                    {
                        let fgid = self
                            .resolver
                            .find_direct_child_by_name(tr_gid, "to_string", true, overlay)
                            .into_iter()
                            .next();
                        existing.insert("to_string".to_owned());
                        res.items.push(make_candidate_parts(
                            "to_string".to_owned(),
                            "method",
                            Some("fn(&self) -> String".to_owned()),
                            Some("fn(&self) -> String".to_owned()),
                            allow_call_snippet.then(|| "to_string()$0".to_owned()),
                            2,
                            fgid,
                        ));
                    }

                    // 0c. `self: Pin<&mut Self>` receiver inherent `Pin` methods (`self.as_mut()`,
                    //     `self.get_unchecked_mut()`, `self.map_unchecked_mut(...)`), string
                    //     literal `core::str` inherent methods (`"1.2.3.4".parse`), and
                    //     `CStr`/slice `as_ptr` when `tier2` omitted them.
                    let pre_dot_s = src[..(dot_byte as usize).min(src.len())].trim_end();
                    if pre_dot_s.ends_with("self")
                        && !pre_dot_s.as_bytes()[..pre_dot_s.len() - 4]
                            .last()
                            .is_some_and(|&b| is_ident_byte(b) || b == b'.')
                        && !existing.contains("as_mut")
                        && let Some(tid) =
                            dot_byte.checked_sub(1).and_then(|o| tree.find_token_at(o))
                    {
                        for anc in tree.ancestors(tree.tokens[tid as usize].parent) {
                            if tree.nodes[anc as usize].kind == rsym_parser::SyntaxKind::FN {
                                if let Some(pl) =
                                    tree.find_child(anc, rsym_parser::SyntaxKind::PARAM_LIST)
                                {
                                    let pt = tree.node_text(src, pl);
                                    if pt.contains("self: Pin<")
                                        || pt.contains("self: core::pin::Pin<")
                                        || pt.contains("self: std::pin::Pin<")
                                    {
                                        for (pcid, pdef, pkind) in
                                            self.world.lookup_exact_symbol("Pin")
                                        {
                                            if pkind == DefKind::Struct
                                                && sys_ids.iter().flatten().any(|&c| c == pcid)
                                            {
                                                self.push_struct_fields_and_inherent_methods(
                                                    from_crate,
                                                    from_mod,
                                                    inline_path,
                                                    GlobalDefId {
                                                        crate_id: pcid,
                                                        local_def: pdef,
                                                    },
                                                    prefix,
                                                    allow_call_snippet,
                                                    overlay,
                                                    &mut existing,
                                                    &mut res.items,
                                                );
                                                break;
                                            }
                                        }
                                    }
                                }
                                break;
                            }
                        }
                    } else if pre_dot_s.ends_with('"') && !existing.contains("parse") {
                        self.emit_sysroot_inherent_methods(
                            &[hash64_str("str")],
                            from_crate,
                            false,
                            prefix,
                            allow_call_snippet,
                            false,
                            overlay,
                            &mut existing,
                            &mut res.items,
                        );
                    }

                    if existing.contains("is_empty")
                        && existing.contains("iter")
                        && existing.contains("as_ref")
                        && !existing.contains("as_ptr")
                        && prefix_matches("as_ptr", prefix)
                    {
                        existing.insert("as_ptr".to_owned());
                        res.items.push(make_candidate_parts(
                            "as_ptr".to_owned(),
                            "method",
                            Some("fn(&self) -> *const T".to_owned()),
                            Some("fn(&self) -> *const T".to_owned()),
                            allow_call_snippet.then(|| "as_ptr()$0".to_owned()),
                            1,
                            None,
                        ));
                    }

                    // `IntoIterator::into_iter` on any `Iterator` (`impl<I: Iterator> IntoIterator for I`)
                    // and `DoubleEndedIterator` prelude methods (`rfind`, `next_back`, `rev`, `rfold`, `rposition`)
                    // on slice/vec/range iterators (`pool.iter().rfind(...)`).
                    if existing.contains("next") && existing.contains("by_ref") {
                        if !existing.contains("into_iter") && prefix_matches("into_iter", prefix) {
                            let fgid = self
                                .lookup_sysroot_trait_fst(&sys_ids, "IntoIterator")
                                .and_then(|tr| {
                                    self.resolver
                                        .find_direct_child_by_name(tr, "into_iter", true, overlay)
                                        .into_iter()
                                        .next()
                                });
                            existing.insert("into_iter".to_owned());
                            res.items.push(CompletionCandidate {
                                label: "into_iter".to_owned(),
                                kind: "method".to_owned(),
                                detail: Some(
                                    "fn(self) -> <Self as IntoIterator>::IntoIter".to_owned(),
                                ),
                                label_detail: Some(
                                    "fn(self) -> <Self as IntoIterator>::IntoIter".to_owned(),
                                ),
                                insert_snippet: allow_call_snippet
                                    .then(|| "into_iter()$0".to_owned()),
                                sort_tier: 2,
                                def_id: fgid,
                                needs_import: false,
                                text_edit: None,
                            });
                        }
                        if existing.contains("find")
                            && (existing.contains("as_slice")
                                || existing.contains("len")
                                || pre_dot_s.ends_with(".iter()")
                                || pre_dot_s.ends_with(".iter_mut()")
                                || pre_dot_s.ends_with(".chars()")
                                || pre_dot_s.ends_with(".bytes()")
                                || pre_dot_s.ends_with(".lines()"))
                        {
                            emit_static_dot_methods(
                                &[
                                    (
                                        "next_back",
                                        "fn(&mut self) -> Option<Self::Item>",
                                        "next_back()$0",
                                    ),
                                    ("rev", "fn(self) -> Rev<Self>", "rev()$0"),
                                    (
                                        "rfind",
                                        "fn(&mut self, predicate: P) -> Option<Self::Item>",
                                        "rfind(${1:predicate})$0",
                                    ),
                                    (
                                        "rfold",
                                        "fn(self, init: B, f: F) -> B",
                                        "rfold(${1:init}, ${2:f})$0",
                                    ),
                                    (
                                        "rposition",
                                        "fn(&mut self, predicate: P) -> Option<usize>",
                                        "rposition(${1:predicate})$0",
                                    ),
                                ],
                                prefix,
                                allow_call_snippet,
                                2,
                                &mut existing,
                                &mut res.items,
                            );
                        }
                    }

                    // Range-indexed slice receiver (`buf[..chunk_a].copy_from_slice(...)`) where
                    // `tier2` treated `[..]` as element indexing (`u8` -> `checked_add`).
                    if existing.contains("checked_add")
                        && !existing.contains("copy_from_slice")
                        && pre_dot_s.ends_with(']')
                    {
                        let pb = pre_dot_s.as_bytes();
                        let mut d = 1i32;
                        let mut p = pb.len() - 1;
                        let floor = p.saturating_sub(256);
                        while p > floor && d > 0 {
                            p -= 1;
                            match pb[p] {
                                b']' => d += 1,
                                b'[' => d -= 1,
                                _ => {}
                            }
                        }
                        if d == 0 && pre_dot_s[p + 1..pb.len() - 1].contains("..") {
                            self.emit_sysroot_inherent_methods(
                                &[hash64_str("[slice]"), hash64_str("slice")],
                                from_crate,
                                false,
                                prefix,
                                allow_call_snippet,
                                true,
                                overlay,
                                &mut existing,
                                &mut res.items,
                            );
                        }
                    }

                    // 0d. Explicitly imported in-scope unconstrained blanket traits
                    //     (`serde_test::Configure`, `serde::de::IntoDeserializer`, ...) and
                    //     known extension trait pairs (`StreamExt` on `Stream`, `io::Write`,
                    //     `io::Read`, `Hash`, `Debug`/`Display`).
                    let in_scope_tr = self.resolver.collect_in_scope_traits(
                        from_crate,
                        from_mod,
                        inline_path,
                        overlay,
                    );
                    let mut explicit_by_hash: FxHashMap<u64, GlobalDefId> = FxHashMap::default();
                    let mut ext_traits: Vec<GlobalDefId> = Vec::new();
                    for (tname, gid_opt) in &in_scope_tr {
                        let Some(tr_gid) = *gid_opt else {
                            continue;
                        };
                        explicit_by_hash.entry(hash64_str(tname)).or_insert(tr_gid);
                        let matched_ext = match tname.as_str() {
                            "StreamExt" => existing.contains("poll_next"),
                            "FutureExt" => existing.contains("poll"),
                            "AsyncReadExt" => existing.contains("poll_read"),
                            "AsyncWriteExt" => existing.contains("poll_write"),
                            "Write" => {
                                existing.contains("as_raw_fd")
                                    || existing.contains("lock")
                                    || existing.contains("write_fmt")
                                    || existing.contains("supports_color")
                                    || existing.contains("set_color")
                                    || existing.contains("reset")
                                    || (existing.contains("into_inner")
                                        && existing.contains("get_mut"))
                            }
                            "Read" => {
                                existing.contains("close")
                                    || existing.contains("as_raw_fd")
                                    || existing.contains("lock")
                            }
                            "Hash" => existing.contains("eq") && existing.contains("ne"),
                            "Debug" | "Display" => {
                                existing.contains("eq") && existing.contains("cmp")
                            }
                            _ => false,
                        };
                        if matched_ext && !ext_traits.contains(&tr_gid) {
                            ext_traits.push(tr_gid);
                        }
                    }
                    // Also cover `std::io::Write` (`Stdout`/`WriteColor`/`BufWriter`), `std::io::Read`
                    // (`Decompress::close`), and `core::hash::Hash` (`impl Hash for ...`) using
                    // crate-scoped lookup so `std::io::Write` never collides with `core::fmt::Write`.
                    if (existing.contains("lock")
                        || existing.contains("write_fmt")
                        || (existing.contains("set_color") && existing.contains("reset")))
                        && !existing.contains("write_all")
                        && (src.contains("Write") || existing.contains("set_color"))
                        && let Some(tr_gid) =
                            self.lookup_sysroot_trait_in_crate(&sys_ids, "std", "Write")
                        && !ext_traits.contains(&tr_gid)
                    {
                        ext_traits.push(tr_gid);
                    }
                    if existing.contains("close")
                        && !existing.contains("read")
                        && src.contains("Read")
                        && let Some(tr_gid) =
                            self.lookup_sysroot_trait_in_crate(&sys_ids, "std", "Read")
                        && !ext_traits.contains(&tr_gid)
                    {
                        ext_traits.push(tr_gid);
                    }
                    if existing.contains("eq")
                        && existing.contains("ne")
                        && !existing.contains("hash")
                        && src.contains("Hash")
                        && let Some(tr_gid) = self.lookup_sysroot_trait_fst(&sys_ids, "Hash")
                        && !ext_traits.contains(&tr_gid)
                    {
                        ext_traits.push(tr_gid);
                    }
                    if !explicit_by_hash.is_empty() {
                        for rec in self.world.impls_for_self_ty(0) {
                            if rec.trait_key == 0
                                || !self.world.is_cfg_active(rec.crate_idx(), rec.cfg_id())
                            {
                                continue;
                            }
                            let Some(&tr_gid) = explicit_by_hash.get(&rec.trait_key) else {
                                continue;
                            };
                            if ext_traits.contains(&tr_gid) {
                                continue;
                            }
                            let imp_gid = GlobalDefId {
                                crate_id: rec.crate_idx(),
                                local_def: rec.local_def_id(),
                            };
                            if let Some(ii) = self.resolver.def_info(imp_gid, overlay)
                                && is_unconstrained_blanket_impl_sig(&ii.signature)
                            {
                                ext_traits.push(tr_gid);
                            }
                        }
                    }
                    for tr_gid in ext_traits {
                        for child in self.resolver.direct_children_fast(tr_gid, overlay) {
                            if let Some(ci) = self.resolver.def_info(child, overlay)
                                && ci.kind == DefKind::Fn
                                && ci.has_self_param
                                && !ci.name.is_empty()
                                && prefix_matches(&ci.name, prefix)
                                && existing.insert(ci.name.clone())
                            {
                                let (label_detail, insert_snippet) = completion_detail_and_snippet(
                                    "method",
                                    &ci.name,
                                    &ci.signature,
                                    allow_call_snippet,
                                    false,
                                );
                                res.items.push(make_candidate(
                                    ci.name,
                                    "method",
                                    label_detail,
                                    insert_snippet,
                                    2,
                                    Some(child),
                                ));
                            }
                        }
                    }
                }
            }
        }

        if res.items.is_empty() {
            self.augment_and_normalize_postfix_completions(
                from_crate,
                from_mod,
                inline_path,
                src,
                dot_byte,
                byte_offset,
                prefix,
                allow_call_snippet,
                tier2_had_real_members,
                tree,
                overlay,
                res,
            );
            return;
        }

        // 1. Strict anti-leakage filtering:
        //    - External `#[doc(hidden)]` and `#[unstable]` (on stable crates)
        //    - `#[rust_analyzer::completions(ignore_flyimport*)]` on auto-import/trait candidates
        //    - Non-callable struct/tuple fields when directly followed by `(` (`a.$0()`)
        //    - Local `impl` methods declared inside a function body (`test_local_impls`)
        let mut local_impl_cache: FxHashMap<GlobalDefId, bool> = FxHashMap::default();
        res.items.retain(|cand| {
            if site_ctx.followed_by_open_paren
                && cand.kind == "field"
                && !is_callable_field_detail(
                    cand.label_detail.as_deref().or(cand.detail.as_deref()),
                )
            {
                return false;
            }
            if let Some(gid) = cand.def_id {
                if attr_cache.is_hidden_or_unstable(
                    self,
                    from_crate,
                    gid,
                    allow_unstable,
                    overlay,
                    false,
                ) {
                    return false;
                }
                if (cand.needs_import || cand.sort_tier >= 2)
                    && attr_cache.is_flyimport_ignored(
                        self,
                        gid,
                        cand.kind == "method" || cand.kind == "fn",
                        overlay,
                    )
                {
                    return false;
                }
                if cand.kind == "method" && gid.crate_id == from_crate {
                    let parent_key = self
                        .resolver
                        .def_info(gid, overlay)
                        .and_then(|i| i.parent_def)
                        .unwrap_or(gid);
                    let is_local = *local_impl_cache
                        .entry(parent_key)
                        .or_insert_with(|| is_fn_local_impl_method(self, gid, overlay));
                    if is_local {
                        return false;
                    }
                }
            }
            true
        });

        // 1b. Wrap callable struct/tuple fields in parens `(recv.field)` (and `()` when no `(` follows)
        //     for `S { va_field: 0, fn_field: || {} }.fi$0()`, `b.$0()`, `foo.ba$0;`, and `foo.a$0\n    (2, 3)`!
        let has_callable_field = res.items.iter().any(|c| {
            c.kind == "field"
                && c.text_edit.is_none()
                && is_callable_field_detail(c.label_detail.as_deref().or(c.detail.as_deref()))
        });
        let multiline_paren_after = !site_ctx.followed_by_open_paren
            && src[byte_offset as usize..].trim_start().starts_with('(');
        if has_callable_field
            && (site_ctx.followed_by_open_paren || site_ctx.is_stmt_expr || multiline_paren_after)
        {
            let dot_u = (dot_byte as usize).min(src.len());
            let recv_start = {
                let mut e = dot_u;
                while e > 0 && src.as_bytes()[e - 1].is_ascii_whitespace() {
                    e -= 1;
                }
                if e > 0 && src.as_bytes()[e - 1] == b'}' {
                    let bytes = src.as_bytes();
                    let mut p = e - 1;
                    let mut d = 1i32;
                    let floor = p.saturating_sub(512);
                    while p > floor && d > 0 {
                        p -= 1;
                        match bytes[p] {
                            b'}' => d += 1,
                            b'{' => d -= 1,
                            _ => {}
                        }
                    }
                    if d == 0 {
                        let mut ps = p;
                        while ps > floor && bytes[ps - 1].is_ascii_whitespace() {
                            ps -= 1;
                        }
                        while ps > floor && (is_ident_byte(bytes[ps - 1]) || bytes[ps - 1] == b':')
                        {
                            ps -= 1;
                        }
                        ps
                    } else {
                        find_expr_chain_start(src, dot_u, true)
                    }
                } else {
                    find_expr_chain_start(src, dot_u, true)
                }
            };
            let recv_txt = src.get(recv_start..dot_u).map(str::trim).unwrap_or("");
            if !recv_txt.is_empty() && !recv_txt.starts_with('(') {
                for cand in &mut res.items {
                    if cand.kind == "field"
                        && cand.text_edit.is_none()
                        && is_callable_field_detail(
                            cand.label_detail.as_deref().or(cand.detail.as_deref()),
                        )
                    {
                        let new_text = if site_ctx.followed_by_open_paren {
                            format!("({recv_txt}.{})", cand.label)
                        } else {
                            format!("({recv_txt}.{})()", cand.label)
                        };
                        cand.text_edit = Some(CompletionTextEdit {
                            byte_start: recv_start as u32,
                            byte_end: byte_offset,
                            new_text,
                            is_snippet: false,
                        });
                    }
                }
            }
        }

        // 1c. Standalone unit-returning dot method calls in a block without trailing `;`
        //     (`fn foo(a: A) { a.the_method();$0 }`, `Foo.foo(v);$0\n    ()`).
        if allow_call_snippet && !site_ctx.followed_by_open_paren {
            let dot_u = src.floor_char_boundary((dot_byte as usize).min(src.len()));
            let chain_start = find_expr_chain_start(src, dot_u, true);
            let before_chain = src[..chain_start].trim_end();
            let after_off = src.ceil_char_boundary((byte_offset as usize).min(src.len()));
            let after_all = &src[after_off..];
            let after_same = after_all.split('\n').next().unwrap_or("").trim_start();
            let at_stmt_start = before_chain.ends_with('{')
                || before_chain.ends_with(';')
                || before_chain.ends_with('}');
            let no_trailing_cont = !after_same.starts_with(';')
                && !after_same.starts_with('.')
                && !after_same.starts_with('?')
                && !after_same.starts_with('(');
            if at_stmt_start && no_trailing_cont {
                for cand in &mut res.items {
                    if cand.kind == "method"
                        && let Some(ref ins) = cand.insert_snippet
                        && !ins.ends_with(";$0")
                        && !ins.ends_with(';')
                    {
                        let det = cand.label_detail.as_deref().or(cand.detail.as_deref());
                        let is_unit_ret = det.is_some_and(detail_is_unit_return);
                        if is_unit_ret {
                            let base = ins.trim_end_matches("$0");
                            cand.insert_snippet = Some(format!("{base};$0"));
                        }
                    }
                }
            }
        }

        if res.items.len() <= 1 {
            self.augment_and_normalize_postfix_completions(
                from_crate,
                from_mod,
                inline_path,
                src,
                dot_byte,
                byte_offset,
                prefix,
                allow_call_snippet,
                tier2_had_real_members,
                tree,
                overlay,
                res,
            );
            return;
        }

        // 2. Principled semantic ranking: combine inherent/trait tier, call arity,
        //    syntactic/type affinity, chained-method & `?` affinity, word-overlap with
        //    expected binding & call arguments, leak-free workspace popularity, same-file locality,
        //    and unsafe/deprecated/obscure demotion.
        let (cur_ws_file, cur_fn_idx) =
            locate_current_ws_file_and_fn(&self.world, resolved_path, dot_byte);
        let file_counts = collect_file_local_ident_counts(src, byte_offset, true);
        let mut postings_buf: Vec<(u16, u16, u8)> = Vec::new();
        let expected_ty = site_ctx.expected_ty_head.as_deref();
        let expected_name = site_ctx.expected_name.as_deref();
        let context_words = collect_ranking_context_words(&site_ctx);
        let has_inherent_members = res.items.iter().any(|c| {
            !c.needs_import && ((c.kind == "method" && c.sort_tier <= 1) || c.kind == "field")
        });

        let mut scored: Vec<(u8, u8, i32, u8, CompletionCandidate)> =
            Vec::with_capacity(res.items.len());
        for mut cand in res.items.drain(..) {
            let mrank = if prefix.is_empty() {
                0u8
            } else {
                match_dot_member_rank(&cand.label, prefix).unwrap_or(5)
            };
            let orig_tier = cand.sort_tier;
            let is_fuzzy = mrank >= 3;
            let is_import = cand.needs_import;
            let is_snippet = cand.kind == "snippet";
            let clone_matches_owned_expected = cand.label == "clone"
                && site_ctx.expected_ty.as_ref().is_some_and(|exp| {
                    !exp.is_ref
                        && parse_candidate_value_type(&cand)
                            .is_some_and(|ct| score_type_expr_compatibility(&ct, exp) >= 150)
                });
            let is_demoted_blanket = has_inherent_members
                && orig_tier >= 2
                && !is_import
                && cand.kind == "method"
                && is_universal_blanket_dot_method(&cand.label)
                && !clone_matches_owned_expected
                && !context_explicitly_expects_blanket(&cand.label, &site_ctx);

            let mut score: i32 = match cand.kind.as_str() {
                "snippet" => -200,
                "keyword" => 260,
                "field" => {
                    let mut s = 145;
                    if site_ctx.followed_by_assign {
                        s += 220;
                    } else if !site_ctx.is_call_followed && !site_ctx.followed_by_open_paren {
                        // In Rust, bare `.ident` without trailing `(` / `::<` strongly favors
                        // struct fields over methods.
                        s += 95;
                    }
                    s
                }
                _ => {
                    let mut s = match orig_tier {
                        0 => 165,
                        1 => 115,
                        2 => 90,
                        3 => 55,
                        _ => -40,
                    };
                    if cand.kind == "method"
                        && (site_ctx.is_call_followed || site_ctx.followed_by_open_paren)
                    {
                        s += 65;
                    }
                    s
                }
            };

            if !is_snippet {
                // Same-crate user methods/fields get a modest locality boost over stdlib methods.
                if let Some(gid) = cand.def_id
                    && gid.crate_id == from_crate
                    && cand.kind != "keyword"
                {
                    score += 30;
                }
                // Strong semantic affinity when target binding/field name matches candidate label
                // (`let haystack_builder = args.|()`, `Config { column: low.| }`, `let this_value = &params.|`).
                if let Some(en) = expected_name {
                    if en == cand.label {
                        score += 260;
                    } else if en.eq_ignore_ascii_case(&cand.label) {
                        score += 190;
                    }
                }
                score += ident_word_overlap_score(&cand.label, &context_words);

                // Call arity alignment when existing `(...)` follows.
                let det = cand.label_detail.as_deref().or(cand.detail.as_deref());
                if let Some(exp_args) = site_ctx.call_arg_count
                    && matches!(cand.kind.as_str(), "method" | "fn")
                    && let Some(d) = det
                    && let Some(param_cnt) = method_detail_non_self_param_count(d)
                {
                    if param_cnt == exp_args {
                        score += 160;
                    } else {
                        score -= 145;
                    }
                }
                if matches!(cand.kind.as_str(), "method" | "fn")
                    && let Some(d) = det
                {
                    let takes_closure = d.contains("FnMut")
                        || d.contains("FnOnce")
                        || d.contains("Fn(")
                        || d.contains("f: F")
                        || d.contains("predicate: P")
                        || d.contains("pred: P")
                        || d.contains("op: F");
                    if site_ctx.call_first_arg_is_closure {
                        if takes_closure {
                            score += 110;
                        } else if d.contains("usize") || d.contains("Range") {
                            score -= 110;
                        }
                    } else if site_ctx.call_first_arg_is_range && d.contains("Range") {
                        score += 125;
                    } else if site_ctx.call_arg_count.is_some_and(|n| n >= 1)
                        && takes_closure
                        && !site_ctx.call_arg_words.iter().any(|w| {
                            matches!(
                                w.as_str(),
                                "f" | "cb" | "pred" | "predicate" | "func" | "closure"
                            )
                        })
                    {
                        score -= 95;
                    }
                }

                // Return-type & statement/value/chained-call syntactic affinity.
                if let Some(d) = det {
                    let ret_str = detail_return_type_str(&cand.kind, d);
                    let ret_head = ret_str.map(extract_type_head_from_text);
                    let is_unit_ret = matches!(cand.kind.as_str(), "method" | "fn")
                        && (ret_str.is_none() || ret_str == Some("()"));
                    let is_mut_self = d.contains("&mut self");

                    if site_ctx.followed_chain_method.as_deref() == Some("map") {
                        if matches!(ret_head, Some("Option" | "Result" | "Poll" | "ControlFlow"))
                            || is_iterator_like_method(&cand.label, ret_head)
                        {
                            score += 145;
                        } else if is_unit_ret
                            || ret_head == Some("bool")
                            || ret_head.is_some_and(is_integer_ty_head)
                            || ret_head == Some("str")
                        {
                            score -= 105;
                        }
                    }
                    if site_ctx.wants_option_or_result {
                        if matches!(ret_head, Some("Option" | "Result" | "Poll" | "ControlFlow")) {
                            score += 165;
                        } else if is_unit_ret
                            || ret_head == Some("bool")
                            || ret_head.is_some_and(is_integer_ty_head)
                            || ret_head == Some("str")
                        {
                            score -= 120;
                        }
                    }
                    if site_ctx.followed_chain_method.as_deref() == Some("await")
                        && (d.contains("async ") || ret_head.is_some_and(|h| h.contains("Future")))
                    {
                        score += 150;
                    }
                    if site_ctx.wants_bool {
                        if ret_head == Some("bool") {
                            score += 135;
                        } else if is_unit_ret {
                            score -= 105;
                        } else if matches!(
                            ret_head,
                            Some(
                                "String"
                                    | "PathBuf"
                                    | "Display"
                                    | "Iter"
                                    | "Vec"
                                    | "str"
                                    | "usize"
                                    | "u32"
                                    | "u64"
                                    | "i32"
                            )
                        ) {
                            score -= 75;
                        }
                    }
                    if site_ctx.wants_iter {
                        if is_iterator_like_method(&cand.label, ret_head) {
                            score += 165;
                        } else if is_terminal_iter_method(&cand.label)
                            || is_unit_ret
                            || matches!(
                                ret_head,
                                Some("bool" | "usize" | "u32" | "u64" | "i32" | "String" | "str")
                            )
                        {
                            score -= 115;
                        }
                        if site_ctx.wants_iter_tuple
                            && matches!(
                                cand.label.as_str(),
                                "enumerate" | "zip" | "char_indices" | "iter" | "into_iter"
                            )
                        {
                            score += 110;
                        }
                    }
                    if site_ctx.wants_int {
                        if ret_head.is_some_and(is_integer_ty_head) {
                            score += 110;
                        } else if is_unit_ret {
                            score -= 85;
                        }
                    }
                    if site_ctx.is_stmt_expr {
                        if is_unit_ret || is_mut_self {
                            score += 155;
                        } else if cand.kind == "method" {
                            // Standalone pure `&self` query statement (`x.len();`) is a no-op!
                            score -= 240;
                        }
                    } else if site_ctx.is_value_expr && is_unit_ret {
                        score -= 140;
                    }
                    if let Some(exp_ty) = expected_ty
                        && ret_head == Some(exp_ty)
                    {
                        score += 135;
                    }
                }

                // Leak-free workspace reference popularity (strictly excluding current fn).
                // Skip global popularity on universal blanket trait methods (`clone`, `into`,
                // `borrow`, `try_into`, `type_id`, ...) so workspace-wide std calls never swamp
                // the receiver's own inherent methods!
                if !is_demoted_blanket {
                    let ctx_mask = if cand.kind == "field" {
                        CTX_FIELD
                    } else {
                        CTX_METHOD_CALL
                    };
                    score += workspace_popularity_score(
                        &self.world,
                        &cand.label,
                        ctx_mask,
                        cur_ws_file,
                        cur_fn_idx,
                        &mut postings_buf,
                    );
                }

                // Same-file working-set locality (strictly excluding current line).
                if !is_demoted_blanket && let Some(&fc) = file_counts.get(cand.label.as_str()) {
                    score += (fc.min(8) as i32) * 18;
                }

                // Gentle idiomatic Rust method prior for cold/small repos.
                if !is_demoted_blanket
                    && cand.kind == "method"
                    && is_idiomatic_dot_method(&cand.label)
                {
                    score += 28;
                }

                // Quality demotions: unsafe fn outside unsafe block, obscure low-level/raw-ptr APIs,
                // leading `_` internals, and `#[deprecated]`.
                let mut is_unsafe_fn = false;
                if let Some(gid) = cand.def_id {
                    if !is_overlay_def(gid.local_def)
                        && gid.local_def != MOD_ROOT
                        && let Some(sh) = self.cache.get_shard(gid.crate_id)
                        && let Some(rec) = sh.view().defs().get(gid.local_def as usize)
                    {
                        is_unsafe_fn = (rec.kind_flags & DEF_FLAG_UNSAFE) != 0;
                    } else if let Some(info) = self.resolver.def_info(gid, overlay) {
                        is_unsafe_fn = info.signature.contains("unsafe fn");
                    }
                    if let Some(&fl) = attr_cache.def_flags.get(&gid)
                        && fl.deprecated
                    {
                        score -= 110;
                    }
                } else if det.is_some_and(|d| d.starts_with("unsafe fn")) {
                    is_unsafe_fn = true;
                }
                if is_unsafe_fn && !site_ctx.in_unsafe_block {
                    score -= 150;
                }
                if cand.label.starts_with('_') {
                    score -= 190;
                } else if is_obscure_low_level_method(&cand.label) {
                    score -= 95;
                }
            }

            // Map cleanly into monotonic `sort_tier` in `0..=5` so `proto.rs` `sortText`
            // (`format!("{:01}_{:04}", c.sort_tier, idx)`) preserves our exact ranking:
            //   0 = direct inherent methods, fields, non-blanket in-scope trait methods (score >= 0)
            //   1 = demoted inherent methods (e.g. pure `&self` query in stmt pos)
            //   2 = universal blanket trait methods (`clone`, `into`, `borrow`, `try_into`, ...)
            //   3 = demoted non-inherent trait / blanket methods (score < 0)
            //   4 = auto-import trait methods
            //   5 = postfix snippets & fuzzy matches
            let out_tier = if is_snippet || is_fuzzy {
                5u8
            } else if is_import {
                4u8
            } else if is_demoted_blanket {
                if score < 0 { 3u8 } else { 2u8 }
            } else if score < 0 {
                if orig_tier <= 1 || cand.kind == "field" {
                    1u8
                } else {
                    3u8
                }
            } else {
                0u8
            };
            cand.sort_tier = out_tier;
            scored.push((out_tier, mrank, score, orig_tier, cand));
        }

        sort_scored_candidates(&mut scored);
        rerank_top_candidates_stage2(&mut scored, tree, src, prefix_start, &site_ctx, true);
        res.items = scored.into_iter().map(|(_, _, _, _, c)| c).collect();
        self.augment_and_normalize_postfix_completions(
            from_crate,
            from_mod,
            inline_path,
            src,
            dot_byte,
            byte_offset,
            prefix,
            allow_call_snippet,
            tier2_had_real_members,
            tree,
            overlay,
            res,
        );
    }

    /// Filter (anti-leakage + syntactic position) and semantically rank path-qualified
    /// completion candidates (`Foo::|`, `std::io::|`, `Vec::|`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn rank_and_filter_path_result(
        &self,
        from_crate: u16,
        from_mod: u32,
        inline_path: &[String],
        enclosing_item: Option<u32>,
        resolved_path: &Path,
        tree: &crate::syntax_tree::SyntaxTree,
        src: &str,
        byte_offset: u32,
        prefix: &str,
        in_use: bool,
        is_module_container: bool,
        site_ctx: &CompletionSiteCtx,
        overlay: Option<&DirtyOverlay>,
        allow_unstable: bool,
        attr_cache: &mut AttrCheckCache,
        items: &mut Vec<CompletionCandidate>,
    ) {
        // 1. Strict anti-leakage & syntactic position filtering.
        //    Run cheap in-memory kind filters FIRST before touching `AttrCheckCache`!
        items.retain(|cand| {
            if !in_use && (site_ctx.is_impl_trait_for || site_ctx.is_trait_bound) {
                let kind_ok = matches!(cand.kind.as_str(), "trait" | "mod" | "module" | "crate")
                    || (cand.kind == "keyword"
                        && matches!(cand.label.as_str(), "for" | "const" | "async" | "dyn"));
                if !kind_ok {
                    return false;
                }
            }
            if !in_use && site_ctx.followed_by_colons {
                let container_ok = matches!(
                    cand.kind.as_str(),
                    "mod" | "module" | "crate" | "struct" | "enum" | "union" | "trait" | "type"
                );
                if !container_ok {
                    return false;
                }
            }
            if let Some(gid) = cand.def_id
                && attr_cache.is_hidden_or_unstable(
                    self,
                    from_crate,
                    gid,
                    allow_unstable,
                    overlay,
                    false,
                )
            {
                return false;
            }
            true
        });

        if items.len() <= 1 {
            return;
        }

        // 2. Principled semantic ranking for path-qualified completions.
        let mut enriched_ctx_owned: Option<CompletionSiteCtx> = None;
        if !in_use
            && site_ctx.expected_ty.is_none()
            && let Some(ref call_arg) = site_ctx.enclosing_call_arg
            && let Ok((_, fid, _)) = self.locate_file(resolved_path)
            && let Some((param_ty, param_name)) = self.resolve_call_arg_expected_type(
                tree,
                from_crate,
                fid,
                from_mod,
                inline_path,
                enclosing_item,
                src,
                call_arg,
                overlay,
            )
        {
            let mut cloned = site_ctx.clone();
            if let Some(h) = param_ty.head_name()
                && !h.is_empty()
                && h != "_"
            {
                cloned.expected_ty_head = Some(h.to_owned());
            }
            cloned.expected_ty = Some(param_ty);
            if cloned.expected_name.is_none() {
                cloned.expected_name = param_name;
            }
            enriched_ctx_owned = Some(cloned);
        }
        let site_ctx = enriched_ctx_owned.as_ref().unwrap_or(site_ctx);
        let (cur_ws_file, cur_fn_idx) =
            locate_current_ws_file_and_fn(&self.world, resolved_path, byte_offset);
        let file_counts = collect_file_local_ident_counts(src, byte_offset, false);
        let mut postings_buf: Vec<(u16, u16, u8)> = Vec::new();
        let expected_ty = site_ctx.expected_ty_head.as_deref();
        let expected_name = site_ctx.expected_name.as_deref();
        let context_words = collect_ranking_context_words(site_ctx);
        let callback_method_pos =
            !is_module_container && site_ctx.is_callback_arg && !site_ctx.is_call_followed;

        // Precompute O(1) owner modules/types containing `followed_path_seg` (`std::|::spawn`,
        // `crate::|::MOD_ROOT`, `tokio::|::mpsc`) ONCE via FST lookup so we avoid building
        // uncached `CrateModTree`s for external crates inside the candidate loop!
        let next_seg_owners: FxHashSet<GlobalDefId> = if is_module_container
            && site_ctx.followed_by_colons
            && let Some(next_seg) = site_ctx.followed_path_seg.as_deref()
        {
            let mut owners = FxHashSet::default();
            for (cid, ldef, _) in self.world.lookup_exact_symbol(next_seg) {
                if let Some(sh) = self.cache.get_shard(cid) {
                    let view = sh.view();
                    let owner_mod = Resolver::def_owner_mod_fast(&view, ldef);
                    owners.insert(GlobalDefId {
                        crate_id: cid,
                        local_def: owner_mod,
                    });
                    if let Some(rec) = view.defs().get(ldef as usize)
                        && rec.parent_def != u32::MAX
                    {
                        owners.insert(GlobalDefId {
                            crate_id: cid,
                            local_def: rec.parent_def,
                        });
                    }
                }
            }
            owners
        } else {
            FxHashSet::default()
        };
        let sys_ids_path = if is_module_container
            && site_ctx.followed_by_colons
            && site_ctx.followed_path_seg.is_some()
        {
            self.resolver.sysroot_crate_ids()
        } else {
            [None, None, None]
        };

        let has_concrete_variants_or_inherent = !is_module_container
            && items.iter().any(|c| {
                c.kind == "variant" || (!c.needs_import && c.sort_tier == 0 && c.kind != "snippet")
            });
        let mut scored: Vec<(u8, u8, i32, u8, CompletionCandidate)> =
            Vec::with_capacity(items.len());
        for mut cand in items.drain(..) {
            let orig_tier = cand.sort_tier;
            let mrank = if prefix.is_empty() {
                0u8
            } else {
                match_candidate_rank(&cand.label, prefix).unwrap_or(4)
            };
            // `sort_tier == 3` marks instance methods taking `self` on a type container (`Vec::as_mut_ptr`).
            let is_self_method = !is_module_container
                && cand.kind == "fn"
                && (cand.sort_tier == 3
                    || cand
                        .def_id
                        .and_then(|g| self.resolver.def_info(g, overlay))
                        .is_some_and(|i| i.has_self_param));
            let is_demoted_path_blanket = has_concrete_variants_or_inherent
                && !site_ctx.is_call_followed
                && !callback_method_pos
                && orig_tier >= 2
                && cand.kind == "fn"
                && is_universal_blanket_dot_method(&cand.label)
                && !context_explicitly_expects_blanket(&cand.label, site_ctx);
            let det = cand.label_detail.as_deref().or(cand.detail.as_deref());

            let mut score: i32 = if is_module_container {
                if site_ctx.followed_by_colons {
                    match cand.kind.as_str() {
                        "mod" | "module" | "crate" => {
                            let mut s = 190;
                            if is_legacy_primitive_module_name(&cand.label) {
                                s -= 95;
                            }
                            s
                        }
                        "enum" | "struct" | "trait" | "type" | "union" => 130,
                        _ => -80,
                    }
                } else if site_ctx.is_impl_trait_for || site_ctx.is_trait_bound {
                    match cand.kind.as_str() {
                        "trait" => 190,
                        "mod" | "module" => 130,
                        _ => -100,
                    }
                } else if site_ctx.followed_by_open_brace {
                    match cand.kind.as_str() {
                        "struct" | "union" => 210,
                        "variant" => 180,
                        "enum" | "type" => 40,
                        _ => -140,
                    }
                } else if site_ctx.is_strict_type_pos {
                    match cand.kind.as_str() {
                        "struct" | "enum" | "type" | "union" => 170,
                        "mod" | "module" => 115,
                        "trait" => 35,
                        _ => -110,
                    }
                } else if site_ctx.is_call_followed {
                    match cand.kind.as_str() {
                        "fn" => 235,
                        "variant" => 190,
                        "struct" => {
                            if det.is_some_and(|d| d.contains('(')) {
                                120
                            } else {
                                -130
                            }
                        }
                        "enum" | "type" | "trait" | "union" | "mod" | "module" => -150,
                        _ => -95,
                    }
                } else {
                    match cand.kind.as_str() {
                        "fn" | "const" | "static" => 120,
                        "mod" | "module" => 110,
                        "struct" | "enum" => 100,
                        "type" | "union" => 65,
                        "trait" => 25,
                        _ => 40,
                    }
                }
            } else {
                // Type/Enum/Trait container (`Vec::`, `String::`, `SyntaxKind::`, `io::Error::`).
                if is_self_method {
                    if callback_method_pos {
                        // `.map(String::as_str)` / `.map(str::trim)` / `.map(str::to_owned)`!
                        215
                    } else {
                        -160
                    }
                } else {
                    match cand.kind.as_str() {
                        "variant" => {
                            let shape = classify_variant_shape(det);
                            if !in_use && site_ctx.followed_by_open_brace {
                                match shape {
                                    VariantShape::Record => 290,
                                    _ => -170,
                                }
                            } else if !in_use && site_ctx.followed_by_open_paren {
                                match (shape, site_ctx.call_arg_count) {
                                    (VariantShape::Tuple(n), Some(exp)) if n == exp => 290,
                                    (VariantShape::Tuple(_), _) => 130,
                                    _ => -170,
                                }
                            } else if !in_use && !site_ctx.is_callback_arg {
                                match shape {
                                    VariantShape::Unit => 225,
                                    VariantShape::Tuple(_) => 135,
                                    VariantShape::Record => 125,
                                }
                            } else if callback_method_pos {
                                match shape {
                                    VariantShape::Unit => -160,
                                    VariantShape::Tuple(_) => 150,
                                    VariantShape::Record => -160,
                                }
                            } else {
                                185
                            }
                        }
                        "type" => 180,
                        "fn" => {
                            let mut s = if cand.sort_tier <= 1 {
                                175
                            } else {
                                // In-scope trait associated constructor (e.g. `From::from`, `Default::default`).
                                150
                            };
                            if !in_use && !site_ctx.is_call_followed && !callback_method_pos {
                                // Type/Enum container NOT followed by `(` and NOT a combinator callback:
                                // unit variants & consts (`SyntaxKind::PATH`, `Edition::LATEST`) fit;
                                // associated fns (`from`, `from_char`) cannot be used without `(...)`!
                                s -= 140;
                            }
                            if callback_method_pos
                                && let Some(d) = det
                                && method_detail_non_self_param_count(d) == Some(0)
                            {
                                // `.map(String::|)` passes 1 item; 0-arg constructors don't fit!
                                s -= 130;
                            }
                            s
                        }
                        "const" => {
                            if callback_method_pos {
                                -160
                            } else {
                                155
                            }
                        }
                        _ => 80,
                    }
                }
            };

            // Call arity alignment when existing `(...)` follows.
            if let Some(exp_args) = site_ctx.call_arg_count
                && cand.kind == "fn"
                && !is_self_method
                && let Some(d) = det
                && let Some(param_cnt) = method_detail_non_self_param_count(d)
            {
                if param_cnt == exp_args {
                    score += 155;
                } else {
                    score -= 130;
                }
            }

            if let Some(d) = det {
                let ret_head =
                    detail_return_type_str(&cand.kind, d).map(extract_type_head_from_text);
                if let Some(exp_ty) = expected_ty
                    && ret_head == Some(exp_ty)
                {
                    score += 120;
                }
                if site_ctx.wants_option_or_result
                    && matches!(ret_head, Some("Option" | "Result" | "Poll" | "ControlFlow"))
                {
                    score += 130;
                }
            }
            if let Some(en) = expected_name {
                if en == cand.label {
                    score += 220;
                } else if en.eq_ignore_ascii_case(&cand.label) {
                    score += 185;
                }
            }
            score += ident_word_overlap_score(&cand.label, &context_words);

            // Path-coherence boost when followed by `::next_seg` (`std::|::spawn`,
            // `std::|::transmute`, `crate::|::MOD_ROOT`, `tokio::|::mpsc`): O(1) check
            // whether this candidate module/type actually exposes `next_seg`!
            if is_module_container
                && site_ctx.followed_by_colons
                && let Some(next_seg) = site_ctx.followed_path_seg.as_deref()
                && let Some(cgid) = cand.def_id
            {
                if matches!(cand.kind.as_str(), "mod" | "module" | "crate") {
                    let mod_has_next = if next_seg_owners.contains(&cgid) {
                        true
                    } else if is_overlay_def(cgid.local_def) {
                        overlay
                            .and_then(|ov| ov.get_def(cgid))
                            .is_some_and(|(of, od)| {
                                let mut sub = od.inline_mod_path.clone();
                                sub.push(od.name.clone());
                                of.defs.iter().any(|d| {
                                    d.inline_mod_path == sub && strip_raw_ident(&d.name) == next_seg
                                })
                            })
                    } else if cgid.crate_id == from_crate
                        || sys_ids_path.iter().flatten().any(|&c| c == cgid.crate_id)
                    {
                        self.resolver.get_mod_tree(cgid.crate_id).is_some_and(|mt| {
                            mt.mod_item_defs(cgid.local_def, next_seg).is_some()
                                || mt
                                    .mod_imports(cgid.local_def)
                                    .any(|imp| imp.local_name() == Some(next_seg))
                        })
                    } else {
                        false
                    };
                    if mod_has_next {
                        score += 360;
                    }
                } else if matches!(
                    cand.kind.as_str(),
                    "struct" | "enum" | "union" | "trait" | "type"
                ) {
                    let ty_has_next = next_seg_owners.contains(&cgid)
                        || matches!(
                            next_seg,
                            "new" | "default" | "from" | "try_from" | "with_capacity"
                        );
                    if ty_has_next {
                        score += 240;
                    }
                }
            }

            // Leak-free workspace reference popularity (strictly excluding current fn).
            // Exclude `CTX_TYPE` for `mod` candidates on `std::|::foo` and for call-followed
            // module-container sites (`tokio::io::duplex(64)`) so type names don't drown out fns.
            let ctx_mask = if is_module_container
                && ((site_ctx.followed_by_colons
                    && matches!(cand.kind.as_str(), "mod" | "module" | "crate"))
                    || site_ctx.is_call_followed)
            {
                CTX_QUALIFIED_SEG | CTX_PATH_SEG | CTX_IMPORT
            } else {
                CTX_QUALIFIED_SEG | CTX_PATH_SEG | CTX_TYPE | CTX_IMPORT
            };
            if !is_demoted_path_blanket {
                score += workspace_popularity_score(
                    &self.world,
                    &cand.label,
                    ctx_mask,
                    cur_ws_file,
                    cur_fn_idx,
                    &mut postings_buf,
                );

                // Same-file working-set locality (strictly excluding current line).
                if let Some(&fc) = file_counts.get(cand.label.as_str()) {
                    score += (fc.min(8) as i32) * 20;
                }

                // Gentle idiomatic Rust constructor/path prior.
                if !callback_method_pos {
                    match cand.label.as_str() {
                        "new" => score += 50,
                        "default" | "from" | "with_capacity" | "parse" | "other" => score += 32,
                        "Error" | "Result" | "Ok" | "Err" | "Some" | "None" | "Item" | "Output"
                        | "Value" => score += 26,
                        _ => {}
                    }
                } else if matches!(
                    cand.label.as_str(),
                    "as_str" | "as_ref" | "to_owned" | "to_string" | "trim" | "clone" | "into"
                ) {
                    score += 45;
                }
            }

            // Quality demotions: unsafe fn outside unsafe block, leading `_`, obscure/deprecated.
            let mut is_unsafe_fn = false;
            if let Some(gid) = cand.def_id {
                if !is_overlay_def(gid.local_def)
                    && gid.local_def != MOD_ROOT
                    && let Some(sh) = self.cache.get_shard(gid.crate_id)
                    && let Some(rec) = sh.view().defs().get(gid.local_def as usize)
                {
                    is_unsafe_fn = (rec.kind_flags & DEF_FLAG_UNSAFE) != 0;
                } else if let Some(info) = self.resolver.def_info(gid, overlay) {
                    is_unsafe_fn = info.signature.contains("unsafe fn");
                }
                if let Some(&fl) = attr_cache.def_flags.get(&gid)
                    && fl.deprecated
                {
                    score -= 110;
                }
            }
            if is_unsafe_fn && !site_ctx.in_unsafe_block {
                score -= 150;
            }
            if cand.label.starts_with('_') {
                score -= 190;
            } else if is_obscure_low_level_method(&cand.label) {
                score -= 80;
            }

            let out_tier = if (is_self_method && !callback_method_pos) || is_demoted_path_blanket {
                2u8
            } else if score < 0 {
                1u8
            } else {
                0u8
            };
            cand.sort_tier = out_tier;
            scored.push((out_tier, mrank, score, orig_tier, cand));
        }

        sort_scored_candidates(&mut scored);
        let prefix_start = (byte_offset as usize).saturating_sub(prefix.len()) as u32;
        if !in_use {
            rerank_top_candidates_stage2(&mut scored, tree, src, prefix_start, site_ctx, false);
        }
        *items = scored.into_iter().map(|(_, _, _, _, c)| c).collect();
    }

    /// Stage-2 deterministic reranker for unqualified identifier completions (`complete_ident`):
    /// reranks ONLY the top `<= 16` candidates within their primary `(needs_import, prefix_match,
    /// boost_trait, sort_tier)` compatibility group using substituted call-argument/binding/return
    /// expected types, local variable types, parameter name overlap, and enclosing-fn recency!
    #[allow(clippy::too_many_arguments)]
    pub(super) fn rerank_ident_top_candidates_stage2(
        &self,
        crate_id: u16,
        file_id: u16,
        from_mod: u32,
        inline_path: &[String],
        enclosing_item: Option<u32>,
        tree: &crate::syntax_tree::SyntaxTree,
        src: &str,
        prefix_start: u32,
        prefix: &str,
        in_use: bool,
        boost_traits: bool,
        site_ctx: &CompletionSiteCtx,
        overlay: Option<&DirtyOverlay>,
        items: &mut [CompletionCandidate],
    ) {
        let window = items.len().min(STAGE2_RERANK_WINDOW);
        if in_use || window <= 1 {
            return;
        }
        let mut expected_ty = site_ctx.expected_ty.clone();
        let mut expected_name = site_ctx.expected_name.clone();
        if expected_ty.is_none()
            && let Some(ref call_arg) = site_ctx.enclosing_call_arg
            && let Some((param_ty, param_name)) = self.resolve_call_arg_expected_type(
                tree,
                crate_id,
                file_id,
                from_mod,
                inline_path,
                enclosing_item,
                src,
                call_arg,
                overlay,
            )
        {
            expected_ty = Some(param_ty);
            if expected_name.is_none() {
                expected_name = param_name;
            }
        }
        let prefer_in_scope_first = prefix.len() <= 1;
        let cand_group_key = |cand: &CompletionCandidate| {
            (
                if prefer_in_scope_first {
                    cand.needs_import
                } else {
                    false
                },
                !(prefix.is_empty() || prefix_matches(&cand.label, prefix)),
                if boost_traits {
                    u8::from(cand.kind != "trait")
                } else {
                    0
                },
                cand.sort_tier,
                !(!prefix.is_empty() && cand.label == prefix),
            )
        };

        // Select up to `STAGE2_RERANK_WINDOW` candidates for Stage-2 reranking. When
        // alphabetical `sort_tier == 0` keywords (`as`, `async`, `break`, ...) push in-scope
        // `local` variables beyond index 16 (common when `prefix` is empty inside `f(|)`),
        // pull same-tier in-scope locals into the 16-candidate rerank window without ever
        // crossing a `(needs_import, prefix_match, boost_trait, sort_tier)` group boundary.
        let mut pool_indices: Vec<usize> = Vec::with_capacity(window);
        let mut in_pool = vec![false; items.len()];
        let first_tier_key = {
            let k = cand_group_key(&items[0]);
            (k.0, k.1, k.2, k.3)
        };
        let window_tail_tier_key = {
            let k = cand_group_key(&items[window - 1]);
            (k.0, k.1, k.2, k.3)
        };
        if !boost_traits
            && site_ctx.pattern_ctx == PatternCtx::None
            && !site_ctx.is_assoc_item_list_slot
            && first_tier_key == window_tail_tier_key
            && !first_tier_key.0
            && !first_tier_key.1
            && first_tier_key.3 == 0
        {
            for (idx, cand) in items.iter().enumerate() {
                if pool_indices.len() >= window {
                    break;
                }
                let gk = cand_group_key(cand);
                if (gk.0, gk.1, gk.2, gk.3) != first_tier_key {
                    break;
                }
                if cand.kind == "local" {
                    pool_indices.push(idx);
                    in_pool[idx] = true;
                }
            }
        }
        for (idx, used) in in_pool.iter_mut().enumerate() {
            if pool_indices.len() >= window {
                break;
            }
            if !*used {
                pool_indices.push(idx);
                *used = true;
            }
        }
        pool_indices.sort_unstable();

        let local_types =
            if expected_ty.is_some() && pool_indices.iter().any(|&i| items[i].kind == "local") {
                extract_local_declared_types_in_tree(tree, src, prefix_start)
            } else {
                FxHashMap::default()
            };
        let fn_recency = collect_enclosing_fn_recency(tree, src, prefix_start);
        let mut name_words: Vec<String> = Vec::new();
        if let Some(ref en) = expected_name {
            split_ident_words(en, &mut name_words);
        }

        let mut ranked: Vec<IdentStage2Entry> = Vec::with_capacity(pool_indices.len());
        for &stage1_idx in &pool_indices {
            let cand = items[stage1_idx].clone();
            let group_key = cand_group_key(&cand);
            let mut score: i32 = 0;

            if let Some(ref exp_ty) = expected_ty {
                if cand.kind == "keyword" {
                    if matches!(cand.label.as_str(), "true" | "false")
                        && exp_ty.head_name() == Some("bool")
                    {
                        score += 120;
                    } else if !matches!(
                        cand.label.as_str(),
                        "self"
                            | "true"
                            | "false"
                            | "if"
                            | "match"
                            | "loop"
                            | "move"
                            | "async"
                            | "unsafe"
                    ) {
                        score -= 80;
                    }
                } else {
                    let cand_ty = if cand.kind == "local" {
                        local_types
                            .get(&cand.label)
                            .cloned()
                            .or_else(|| parse_candidate_value_type(&cand))
                    } else {
                        parse_candidate_value_type(&cand)
                    };
                    if let Some(ref ct) = cand_ty {
                        score += score_type_expr_compatibility(ct, exp_ty);
                    } else if matches!(cand.kind.as_str(), "struct" | "enum" | "type")
                        && exp_ty.head_name() == Some(cand.label.as_str())
                    {
                        score += 95;
                    }
                }
            }
            if let Some(ref en) = expected_name
                && cand.kind != "keyword"
            {
                if cand.label == *en {
                    score += 110;
                } else if !name_words.is_empty() {
                    score += ident_word_overlap_score(&cand.label, &name_words).min(80);
                }
            }
            if cand.kind == "local" {
                score += 35;
            }
            if cand.kind != "keyword"
                && let Some(&(cnt, dist)) = fn_recency.get(&cand.label)
            {
                let recency_pts = if dist <= 250 {
                    40
                } else if dist <= 1000 {
                    22
                } else {
                    10
                };
                score += recency_pts + (cnt.min(4) as i32) * 6;
            }
            ranked.push((group_key, score, stage1_idx, cand));
        }

        rsym_store::sort_unstable_by_cmp(&mut ranked, |a, b| {
            a.0.cmp(&b.0)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| a.2.cmp(&b.2))
                .then_with(|| a.3.label.cmp(&b.3.label))
        });

        let max_pulled = pool_indices.last().copied().unwrap_or(0);
        if max_pulled < window {
            for (slot, (_, _, _, cand)) in items[..window].iter_mut().zip(ranked) {
                *slot = cand;
            }
        } else {
            let prefix_len = max_pulled + 1;
            let mut rebuilt: Vec<CompletionCandidate> = Vec::with_capacity(prefix_len);
            rebuilt.extend(ranked.into_iter().map(|(_, _, _, c)| c));
            for (idx, used) in in_pool[..prefix_len].iter().enumerate() {
                if !*used {
                    rebuilt.push(items[idx].clone());
                }
            }
            for (slot, cand) in items[..prefix_len].iter_mut().zip(rebuilt) {
                *slot = cand;
            }
        }
    }
}
