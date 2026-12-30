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

/// File-local working-set counts (borrowing `&str` from `src`, zero heap strings,
/// strictly excluding the entire cursor line for zero data leakage).
pub(super) struct FileLocalCounts<'a> {
    /// Exact `<receiver>.<ident>` or `<container>::<ident>` matches in the file.
    pub(super) container: FxHashMap<&'a str, u16>,
    /// General `.<ident>` or `::<ident>` matches anywhere in the 32 KiB window.
    pub(super) general: FxHashMap<&'a str, u16>,
}

/// Fast single-pass scan of the current file (up to 32 KiB centered on `byte_offset`, strictly
/// excluding the entire line containing `byte_offset`) to count file-local `.ident` (dot) or
/// `::ident` (path) working-set occurrences, distinguishing exact receiver/container matches
/// (`Duration::from_millis`, `FxHashMap::default`, `p.error`) from general file usage.
pub(super) fn collect_file_local_counts<'a>(
    src: &'a str,
    byte_offset: u32,
    is_dot: bool,
    container_key: Option<&str>,
) -> FileLocalCounts<'a> {
    let mut container: FxHashMap<&'a str, u16> = FxHashMap::default();
    let mut general: FxHashMap<&'a str, u16> = FxHashMap::default();
    let bytes = src.as_bytes();
    let off = (byte_offset as usize).min(bytes.len());
    let cur_line_start = src[..off].rfind('\n').map_or(0, |p| p + 1);
    let cur_line_end = src[off..].find('\n').map_or(bytes.len(), |p| off + p + 1);

    let win_start = off.saturating_sub(16384);
    let win_end = (off + 16384).min(bytes.len());

    let prev_ident_matches = |pos: usize, key: &str| -> bool {
        let mut p = pos;
        skip_ws_back(bytes, &mut p);
        p = p.max(win_start);
        let max_scan = 96.min(p - win_start);
        if !is_dot && skip_delim_back(bytes, &mut p, b'<', b'>', max_scan) {
            if p >= 2 && bytes[p - 1] == b':' && bytes[p - 2] == b':' {
                p -= 2;
            }
            skip_ws_back(bytes, &mut p);
            p = p.max(win_start);
        }
        let end = p;
        p = walk_back_rust_ident(src, end);
        end > p && strip_raw_ident(&src[p..end]) == key
    };

    let mut i = win_start;
    while i < win_end {
        if i >= cur_line_start && i < cur_line_end {
            i = cur_line_end;
            continue;
        }
        let sep_len = if is_dot {
            usize::from(
                bytes[i] == b'.'
                    && !(i > 0 && bytes[i - 1] == b'.')
                    && bytes.get(i + 1) != Some(&b'.'),
            )
        } else if bytes[i] == b':' && i + 1 < win_end && bytes[i + 1] == b':' {
            2
        } else {
            0
        };
        if sep_len > 0 {
            let mut s = i + sep_len;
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
                    let ent = general.entry(id).or_insert(0);
                    *ent = ent.saturating_add(1);
                    if let Some(ck) = container_key
                        && prev_ident_matches(i, ck)
                    {
                        let cent = container.entry(id).or_insert(0);
                        *cent = cent.saturating_add(1);
                    }
                }
                i = e;
                continue;
            }
            i += sep_len;
            continue;
        }
        i += 1;
    }
    FileLocalCounts { container, general }
}

#[cfg(test)]
pub(super) fn collect_file_local_ident_counts(
    src: &str,
    byte_offset: u32,
    is_dot: bool,
) -> FxHashMap<&str, u16> {
    collect_file_local_counts(src, byte_offset, is_dot, None).general
}

/// Find `(ws_file_idx, local_fn_idx)` for the current query position so workspace-wide reference
/// popularity STRICTLY excludes the current function (zero data leakage).
pub(super) fn locate_current_ws_file_and_fn(
    world: &rsym_store::MmapWorld,
    resolved_path: &Path,
    byte_offset: u32,
) -> (Option<u32>, Option<u16>) {
    let target = resolved_path.to_string_lossy();
    let ws_files = world.ws_files();
    let ws_file_idx = ws_files.iter().enumerate().find_map(|(idx, _)| {
        let idx_u32 = idx as u32;
        let p = world.ws_file_path_u32(idx_u32);
        (p == target.as_ref() || resolved_path.ends_with(p)).then_some(idx_u32)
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

/// Leak-free workspace identifier posting counts: returns `(other_fns, same_file_other_fns)`
/// referencing `name` with matching `ctx_mask`, STRICTLY excluding `(cur_ws_file, cur_fn_idx)`.
pub(super) fn workspace_popularity_counts(
    world: &rsym_store::MmapWorld,
    name: &str,
    ctx_mask: u8,
    cur_ws_file: Option<u32>,
    cur_fn_idx: Option<u16>,
    buf: &mut Vec<(u32, u16, u8)>,
) -> (u32, u8) {
    world.decode_ident_postings_u32(hash64_str(name), buf);
    if buf.is_empty() {
        return (0, 0);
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
    (other_fns, same_file_other_fns.min(4) as u8)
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

#[cfg(test)]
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

#[cfg(test)]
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

/// Universal blanket methods that are almost never invoked directly in dot/enum completion
/// (`Any::type_id`, `Borrow::borrow`, `Clone::clone_from`, `From::from`, `TryFrom::try_from`).
#[inline]
pub(super) fn is_hard_universal_blanket_method(name: &str) -> bool {
    matches!(
        name,
        "clone_from" | "borrow" | "borrow_mut" | "from" | "try_from" | "type_id"
    )
}

/// Commonly called universal trait methods (`Clone::clone`, `Into::into`, `TryInto::try_into`):
/// gently offset vs inherent methods without hard-banishing behind hundreds of inherent items.
#[inline]
pub(super) fn is_soft_universal_blanket_method(name: &str) -> bool {
    matches!(name, "clone" | "into" | "try_into")
}

#[inline]
pub(super) fn is_universal_blanket_dot_method(name: &str) -> bool {
    is_hard_universal_blanket_method(name) || is_soft_universal_blanket_method(name)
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
pub(super) fn in_word_list(name: &str, space_sep: &str) -> bool {
    space_sep.split(' ').any(|w| w == name)
}

#[inline]
pub(super) fn is_idiomatic_dot_method(name: &str) -> bool {
    in_word_list(
        name,
        "len is_empty push push_str iter iter_mut into_iter unwrap expect clone map map_err \
         and_then or_else to_owned to_string to_string_lossy as_str as_bytes as_ref as_mut \
         insert get get_mut contains contains_key unwrap_or unwrap_or_else unwrap_or_default \
         ok ok_or ok_or_else is_some is_none is_ok is_err first last pop extend collect filter \
         filter_map find next enumerate any all trim starts_with ends_with split join into read \
         write write_all parse take replace lines chars bytes exists is_dir is_file display \
         clear remove retain sort copied cloned zip skip count",
    )
}

#[inline]
pub(super) fn is_obscure_low_level_method(name: &str) -> bool {
    name.starts_with('_')
        || name.contains("_unchecked")
        || name.ends_with("_ptr")
        || name.ends_with("_non_null")
        || in_word_list(
            name,
            "allocator as_non_null as_mut_ptr as_ptr as_mut_ptr_range as_ptr_range leak set_len \
             array_chunks array_chunks_mut array_windows advance_by",
        )
        || "align_to as_ascii spare_capacity into_raw_parts from_raw_parts assume_init \
            ceil_char_boundary floor_char_boundary escape_unicode escape_debug escape_default \
            encode_utf16 select_nth_unstable"
            .split(' ')
            .any(|p| name.starts_with(p))
}

#[inline]
pub(super) fn is_integer_ty_head(head: &str) -> bool {
    in_word_list(head, "usize isize u8 u16 u32 u64 u128 i8 i16 i32 i64 i128")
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
    in_word_list(
        name,
        "unwrap expect unwrap_or unwrap_or_else unwrap_or_default unwrap_err expect_err and_then \
         or_else or xor take replace is_some is_none is_some_and is_ok is_err is_ok_and \
         is_err_and ok err ok_or ok_or_else map_err map_or map_or_else as_deref as_deref_mut \
         transpose flatten",
    )
}

#[inline]
pub(super) fn is_iter_chain_method(name: &str) -> bool {
    in_word_list(
        name,
        "collect all any filter filter_map flat_map enumerate take skip fold try_fold rfold count \
         for_each next nth last zip chain rev copied cloned position rposition find rfind \
         find_map sum product reduce max_by_key min_by_key step_by cycle take_while skip_while \
         map_while partition unzip peekable fuse",
    )
}

#[inline]
pub(super) fn is_terminal_iter_method(name: &str) -> bool {
    in_word_list(
        name,
        "collect count next last nth fold try_fold reduce sum product all any find find_map \
         position rposition max min max_by min_by max_by_key min_by_key for_each try_for_each \
         cmp eq ne size_hint",
    )
}

#[inline]
pub(super) fn is_word_overlap_stopword(w: &str) -> bool {
    w.len() < 3
        || in_word_list(
            w,
            "get set new the for with from into self mut ref val res ret tmp opt arg args out inp \
             src dst std core pub use let true false some none err",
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
                || (prev.is_ascii_alphabetic() && cur.is_ascii_digit() && i - start >= 3)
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

/// Count meaningful word overlaps (capped `0..=3`) between `cand_label` and target context words.
pub(super) fn ident_word_overlap_hits(cand_label: &str, target_words: &[String]) -> u8 {
    if target_words.is_empty() {
        return 0;
    }
    let bare = strip_raw_ident(cand_label);
    if bare.len() >= 4
        && target_words
            .iter()
            .any(|tw| tw.len() == bare.len() && tw.eq_ignore_ascii_case(bare))
    {
        return 3;
    }
    let mut cwords = Vec::new();
    split_ident_words(cand_label, &mut cwords);
    if cwords.is_empty() {
        return 0;
    }
    let mut hits = 0u8;
    for cw in &cwords {
        if target_words.iter().any(|tw| {
            tw == cw
                || (tw.len() >= 4
                    && cw.len() >= 4
                    && (cw.starts_with(tw.as_str())
                        || tw.starts_with(cw.as_str())
                        || (tw.ends_with('s') && cw.starts_with(&tw[..tw.len() - 1]))))
        }) {
            hits = hits.saturating_add(1);
            if hits >= 3 {
                break;
            }
        }
    }
    hits
}

/// Compute meaningful word overlap score between `cand_label` and target context words.
pub(super) fn ident_word_overlap_score(cand_label: &str, target_words: &[String]) -> i32 {
    (ident_word_overlap_hits(cand_label, target_words) as i32 * 55).min(165)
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

/// Legacy Rust primitive modules (`std::u32`, `std::usize`, `std::f64`, `std::char`, `std::bool`,
/// `std::primitive`); excludes `std::str` because `std::str::from_utf8` is idiomatic modern Rust.
#[inline]
pub(super) fn is_legacy_primitive_module_name(name: &str) -> bool {
    crate::std_tables::is_int_prim(name)
        || crate::std_tables::is_float_prim(name)
        || matches!(name, "char" | "bool" | "primitive")
}

#[inline]
pub(super) fn is_iterator_like_method(name: &str, ret_head: Option<&str>) -> bool {
    in_word_list(
        name,
        "iter iter_mut into_iter by_ref fuse peekable cycle step_by lines chars char_indices \
         bytes split split_whitespace keys values drain entries components ancestors enumerate \
         zip chain map filter filter_map flat_map copied cloned rev skip take",
    ) || ret_head.is_some_and(|h| {
        h.contains("Iter")
            || in_word_list(
                h,
                "Lines Chars CharIndices Bytes Split Drain Keys Values Map Filter FilterMap \
                 FlatMap Enumerate Zip Chain",
            )
    })
}

#[inline]
fn is_iterable_collection_ty(head: &str) -> bool {
    in_word_list(
        head,
        "Vec [slice] HashMap HashSet BTreeMap BTreeSet VecDeque FxHashMap FxHashSet SmallVec \
         IndexMap IndexSet Range RangeInclusive LinkedList BinaryHeap",
    )
}

/// Returns `true` when `head` is an uninstantiated generic type parameter (`T`, `U`, `E`, `Self`,
/// `Item`, `Output`, `Target`, `Owned`) rather than a concrete nominal type.
#[inline]
fn is_likely_generic_type_param(head: &str) -> bool {
    (head.len() == 1 && head.as_bytes()[0].is_ascii_uppercase())
        || in_word_list(head, "Self Item Output Target Owned Error Err")
}

/// Well-known concrete scalar/stdlib types where a mismatch against another distinct concrete
/// expected type is a definite Rust type mismatch (never a generic wildcard!).
#[inline]
fn is_known_concrete_non_generic_head(head: &str) -> bool {
    is_integer_ty_head(head)
        || in_word_list(
            head,
            "bool char f32 f64 str String Path PathBuf OsStr OsString CStr CString Vec [slice] \
             Option Result Iter IterMut IntoIter",
        )
}

#[inline]
fn normalized_alnum_eq(label: &str, norm_lower: &str) -> bool {
    let mut it = label
        .bytes()
        .filter(|b| b.is_ascii_alphanumeric())
        .map(|b| b.to_ascii_lowercase());
    let mut nb = norm_lower.bytes();
    loop {
        match (it.next(), nb.next()) {
            (Some(a), Some(b)) if a == b => continue,
            (None, None) => return true,
            _ => return false,
        }
    }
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

/// Structured metadata extracted ONCE per completion candidate from shard `DefRecord` flags
/// and (at most once) its display signature — eliminating redundant re-parsing across ranking passes.
#[derive(Copy, Clone, Debug, Default)]
pub(crate) struct ParsedCandidateSig<'a> {
    pub non_self_param_count: Option<usize>,
    pub has_self_param: bool,
    pub is_mut_self: bool,
    pub is_owned_self: bool,
    pub is_ref_self: bool,
    pub is_unsafe: bool,
    pub is_async: bool,
    pub is_generic: bool,
    pub is_private_or_crate: bool,
    pub first_param_ty: Option<&'a str>,
    pub ret_ty_raw: Option<&'a str>,
    pub ret_ty_head: Option<&'a str>,
    pub is_unit_return: bool,
    pub ret_is_mut_ref: bool,
    pub takes_closure: bool,
    pub takes_range: bool,
    pub variant_shape: Option<VariantShape>,
}

/// Completion domain for unified dot & path feature extraction.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) enum CompletionDomain {
    #[default]
    Dot,
    PathModule,
    PathType,
}

/// Origin / precedence tier of a candidate before syntactic & locality ranking.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) enum CandidateOriginTier {
    Field,
    #[default]
    InherentOrVariant,
    InScopeTraitOrAssoc,
    SoftUniversalBlanket,
    HardUniversalBlanket,
    AutoImport,
    Snippet,
    Keyword,
}

/// Semantic compatibility between a candidate's value/return type and the expected `TypeExpr`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) enum ExpectedTypeMatch {
    #[default]
    None,
    Exact,
    GenericMatch,
    DerefCoerce,
    SameHeadSameRef,
    SameHeadDiffRef,
    ConcreteMismatch,
    GenericConflict,
    UnitMismatch,
}

/// Syntactic & return-type affinity for the enclosing expression/type position.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) enum SyntacticAffinity {
    #[default]
    None,
    StrongMatch,
    MildMatch,
    Mismatch,
    StrongMismatch,
}

/// Alignment between call argument count / first-argument shape and candidate parameters.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) enum ArityAndArgMatch {
    #[default]
    NotApplicable,
    ExactArityAndArgType,
    ExactArity,
    ArgShapeMatchOnly,
    ArityOrArgMismatch,
    StrongMismatch,
}

/// Semantic identifier affinity with expected binding/field/param/comparison/context words.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) enum NameAffinity {
    #[default]
    None,
    ExactBindingOrField,
    CaseInsensitiveBinding,
    ExactCallParam,
    ExactEqLhsMirror,
    WordOverlap(u8),
}

/// Unified, zero-allocation explainable feature vector shared across dot and path completion.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct CandidateFeatures {
    pub domain: CompletionDomain,
    /// Prefix match quality: 0=exact/empty, 1=prefix_cs, 2=prefix_ci, 3=initials, 4=subseq, 5=dot_fuzzy, 6=no_match.
    pub prefix_match_rank: u8,
    pub prefix_is_empty: bool,
    pub origin_tier: CandidateOriginTier,
    pub kind_position_score: i32,
    pub expected_ty_match: ExpectedTypeMatch,
    pub syntactic_affinity: SyntacticAffinity,
    pub arity_arg_match: ArityAndArgMatch,
    pub name_affinity: NameAffinity,
    pub context_word_hits: u8,
    pub match_arm_word_hits: u8,
    pub is_same_crate: bool,
    pub is_private_or_crate_vis: bool,
    pub fn_recent_count: u8,
    pub fn_min_dist_bytes: u16,
    pub file_container_count: u8,
    pub file_container_is_short_local: bool,
    pub file_general_count: u8,
    pub ws_other_fns: u32,
    pub ws_same_file_other_fns: u8,
    pub suppress_global_popularity: bool,
    pub path_coherence: u8,
    pub already_matched_in_prior_arm: bool,
    pub next_unmatched_decl_order: bool,
    pub is_unsafe_fn: bool,
    pub in_unsafe_block: bool,
    pub in_unsafe_expr_block: bool,
    pub is_deprecated: bool,
    pub is_underscore_internal: bool,
    pub is_obscure_low_level: bool,
    pub is_legacy_prim_mod: bool,
    pub is_idiomatic_prior: u8,
    pub is_shadow_clone_idiom: bool,
    pub is_ufcs_self_method: bool,
    pub is_demoted_self_method: bool,
}

/// Explainable per-feature score attribution returned by [`score_candidate`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ScoreBreakdown {
    pub kind_position: i32,
    pub origin_tier: i32,
    pub expected_type: i32,
    pub syntactic_affinity: i32,
    pub arity_and_args: i32,
    pub name_affinity: i32,
    pub locality_and_recency: i32,
    pub workspace_popularity: i32,
    pub path_coherence: i32,
    pub match_exhaustiveness: i32,
    pub quality_and_safety: i32,
}

impl ScoreBreakdown {
    #[inline]
    pub(crate) const fn total(&self) -> i32 {
        self.kind_position
            + self.origin_tier
            + self.expected_type
            + self.syntactic_affinity
            + self.arity_and_args
            + self.name_affinity
            + self.locality_and_recency
            + self.workspace_popularity
            + self.path_coherence
            + self.match_exhaustiveness
            + self.quality_and_safety
    }
}

/// Deterministic linear ranking weights for [`score_candidate`], tuned via offline ablation.
#[derive(Copy, Clone, Debug)]
pub(crate) struct RankingWeights {
    pub origin_field: i32,
    pub origin_inherent: i32,
    pub origin_in_scope_trait: i32,
    pub origin_soft_blanket: i32,
    pub origin_hard_blanket: i32,
    pub origin_auto_import: i32,
    pub ty_exact: i32,
    pub ty_generic_match: i32,
    pub ty_deref_coerce: i32,
    pub ty_same_head_same_ref: i32,
    pub ty_same_head_diff_ref: i32,
    pub ty_concrete_mismatch: i32,
    pub ty_generic_conflict: i32,
    pub ty_unit_mismatch: i32,
    pub syn_strong_match: i32,
    pub syn_mild_match: i32,
    pub syn_mismatch: i32,
    pub syn_strong_mismatch: i32,
    pub arity_exact_and_arg: i32,
    pub arity_exact: i32,
    pub arity_arg_shape_only: i32,
    pub arity_mismatch: i32,
    pub arity_strong_mismatch: i32,
    pub name_exact_binding: i32,
    pub name_ci_binding: i32,
    pub name_exact_call_param: i32,
    pub name_eq_lhs_mirror: i32,
    pub name_word_overlap: i32,
    pub match_arm_word_overlap: i32,
    pub same_crate: i32,
    pub fn_recency_close: i32,
    pub fn_recency_med: i32,
    pub fn_recency_far: i32,
    pub fn_recency_per_cnt: i32,
    pub file_container_per_hit: i32,
    pub file_short_local_per_hit: i32,
    pub file_general_per_hit: i32,
    pub ws_log2_weight: i32,
    pub ws_same_file_fn_weight: i32,
    pub path_coherence_mod: i32,
    pub path_coherence_ty: i32,
    pub prior_arm_penalty: i32,
    pub next_decl_order_bonus: i32,
    pub unsafe_outside_penalty: i32,
    pub unsafe_inside_block_bonus: i32,
    pub deprecated_penalty: i32,
    pub underscore_penalty: i32,
    pub obscure_penalty: i32,
    pub legacy_prim_mod_penalty: i32,
    pub idiomatic_mild: i32,
    pub idiomatic_strong: i32,
    pub shadow_clone_bonus: i32,
}

impl RankingWeights {
    pub(crate) const DEFAULT: Self = Self {
        origin_field: 30,
        origin_inherent: 35,
        origin_in_scope_trait: -5,
        origin_soft_blanket: -80,
        origin_hard_blanket: -165,
        origin_auto_import: -80,
        ty_exact: 215,
        ty_generic_match: 190,
        ty_deref_coerce: 165,
        ty_same_head_same_ref: 165,
        ty_same_head_diff_ref: 125,
        ty_concrete_mismatch: -75,
        ty_generic_conflict: -80,
        ty_unit_mismatch: -115,
        syn_strong_match: 165,
        syn_mild_match: 95,
        syn_mismatch: -110,
        syn_strong_mismatch: -235,
        arity_exact_and_arg: 245,
        arity_exact: 165,
        arity_arg_shape_only: 115,
        arity_mismatch: -155,
        arity_strong_mismatch: -245,
        name_exact_binding: 295,
        name_ci_binding: 210,
        name_exact_call_param: 90,
        name_eq_lhs_mirror: 195,
        name_word_overlap: 60,
        match_arm_word_overlap: 120,
        same_crate: 28,
        fn_recency_close: 50,
        fn_recency_med: 28,
        fn_recency_far: 14,
        fn_recency_per_cnt: 9,
        file_container_per_hit: 44,
        file_short_local_per_hit: 18,
        file_general_per_hit: 12,
        ws_log2_weight: 22,
        ws_same_file_fn_weight: 14,
        path_coherence_mod: 360,
        path_coherence_ty: 240,
        prior_arm_penalty: -280,
        next_decl_order_bonus: 115,
        unsafe_outside_penalty: -155,
        unsafe_inside_block_bonus: 95,
        deprecated_penalty: -115,
        underscore_penalty: -195,
        obscure_penalty: -95,
        legacy_prim_mod_penalty: -140,
        idiomatic_mild: 26,
        idiomatic_strong: 48,
        shadow_clone_bonus: 320,
    };

    #[inline]
    pub(crate) fn expected_type_score(&self, m: ExpectedTypeMatch) -> i32 {
        match m {
            ExpectedTypeMatch::None => 0,
            ExpectedTypeMatch::Exact => self.ty_exact,
            ExpectedTypeMatch::GenericMatch => self.ty_generic_match,
            ExpectedTypeMatch::DerefCoerce => self.ty_deref_coerce,
            ExpectedTypeMatch::SameHeadSameRef => self.ty_same_head_same_ref,
            ExpectedTypeMatch::SameHeadDiffRef => self.ty_same_head_diff_ref,
            ExpectedTypeMatch::ConcreteMismatch => self.ty_concrete_mismatch,
            ExpectedTypeMatch::GenericConflict => self.ty_generic_conflict,
            ExpectedTypeMatch::UnitMismatch => self.ty_unit_mismatch,
        }
    }
}

/// Shared syntactic affinity for type-position roles (`FnRetTopLevel`, `Result<Ok, Err>`).
#[inline]
fn eval_type_pos_role_affinity(
    role: TypePosRole,
    label: &str,
    kind: &str,
    allow_fn_ret: bool,
) -> SyntacticAffinity {
    let is_err = label == "Error" || label.ends_with("Error");
    match role {
        TypePosRole::FnRetTopLevel if allow_fn_ret => {
            if kind == "type" || label == "Result" {
                SyntacticAffinity::StrongMatch
            } else if is_err && kind != "type" {
                SyntacticAffinity::Mismatch
            } else {
                SyntacticAffinity::None
            }
        }
        TypePosRole::ResultOkArg => {
            if matches!(label, "Ok" | "Value" | "Output") {
                SyntacticAffinity::StrongMatch
            } else if is_err {
                SyntacticAffinity::Mismatch
            } else {
                SyntacticAffinity::None
            }
        }
        TypePosRole::ResultErrArg if is_err => SyntacticAffinity::StrongMatch,
        _ => SyntacticAffinity::None,
    }
}

/// Shared locality/recency/deprecation/popularity & final scoring pass for dot and path candidates.
#[allow(clippy::too_many_arguments)]
fn populate_locality_and_score(
    world: &rsym_store::MmapWorld,
    from_crate: u16,
    cand: &CompletionCandidate,
    sig: &ParsedCandidateSig<'_>,
    site_ctx: &CompletionSiteCtx,
    attr_cache: &AttrCheckCache,
    fn_recency: &FxHashMap<String, (u32, usize)>,
    file_counts: &FileLocalCounts<'_>,
    ignore_file_general: bool,
    cur_ws_file: Option<u32>,
    cur_fn_idx: Option<u16>,
    ctx_mask: u8,
    postings_buf: &mut Vec<(u32, u16, u8)>,
    features: &mut CandidateFeatures,
) -> (i32, u8) {
    let (ws_other_fns, ws_same_file_other_fns) =
        if !features.suppress_global_popularity && ctx_mask != 0 {
            workspace_popularity_counts(
                world,
                &cand.label,
                ctx_mask,
                cur_ws_file,
                cur_fn_idx,
                postings_buf,
            )
        } else {
            (0, 0)
        };
    let (fn_recent_count, fn_min_dist_bytes) = fn_recency
        .get(&cand.label)
        .map(|&(c, d)| (c.min(4) as u8, d.min(u16::MAX as usize) as u16))
        .unwrap_or((0, u16::MAX));
    let is_same_crate = cand
        .def_id
        .is_some_and(|g| g.crate_id == from_crate && cand.kind != "keyword");
    features.is_same_crate = is_same_crate;
    features.is_private_or_crate_vis = is_same_crate && sig.is_private_or_crate;
    features.fn_recent_count = fn_recent_count;
    features.fn_min_dist_bytes = fn_min_dist_bytes;
    features.file_container_count = file_counts
        .container
        .get(cand.label.as_str())
        .copied()
        .unwrap_or(0)
        .min(6) as u8;
    features.file_general_count = if ignore_file_general {
        0
    } else {
        file_counts
            .general
            .get(cand.label.as_str())
            .copied()
            .unwrap_or(0)
            .min(6) as u8
    };
    features.ws_other_fns = ws_other_fns;
    features.ws_same_file_other_fns = ws_same_file_other_fns;
    features.is_unsafe_fn = sig.is_unsafe;
    features.in_unsafe_block = site_ctx.in_unsafe_block;
    features.in_unsafe_expr_block = site_ctx.in_unsafe_expr_block;
    features.is_deprecated = cand
        .def_id
        .and_then(|g| attr_cache.def_flags.get(&g))
        .is_some_and(|fl| fl.deprecated);
    features.is_underscore_internal = cand.label.starts_with('_');
    features.is_obscure_low_level = is_obscure_low_level_method(&cand.label);
    let score = score_candidate(features, &RankingWeights::DEFAULT).total();
    (score, compute_candidate_sort_tier(features, score))
}

/// Pure, deterministic, explainable candidate scorer shared by dot and path completion.
pub(crate) fn score_candidate(f: &CandidateFeatures, w: &RankingWeights) -> ScoreBreakdown {
    if f.origin_tier == CandidateOriginTier::Snippet {
        return ScoreBreakdown {
            kind_position: -200,
            ..ScoreBreakdown::default()
        };
    }
    if f.origin_tier == CandidateOriginTier::Keyword {
        return ScoreBreakdown {
            kind_position: f.kind_position_score,
            ..ScoreBreakdown::default()
        };
    }

    let origin_tier = match f.origin_tier {
        CandidateOriginTier::Field => w.origin_field,
        CandidateOriginTier::InherentOrVariant => w.origin_inherent,
        CandidateOriginTier::InScopeTraitOrAssoc => w.origin_in_scope_trait,
        CandidateOriginTier::SoftUniversalBlanket => w.origin_soft_blanket,
        CandidateOriginTier::HardUniversalBlanket => w.origin_hard_blanket,
        CandidateOriginTier::AutoImport => w.origin_auto_import,
        CandidateOriginTier::Snippet | CandidateOriginTier::Keyword => 0,
    };

    let expected_type = w.expected_type_score(f.expected_ty_match);

    let syntactic_affinity = match f.syntactic_affinity {
        SyntacticAffinity::None => 0,
        SyntacticAffinity::StrongMatch => w.syn_strong_match,
        SyntacticAffinity::MildMatch => w.syn_mild_match,
        SyntacticAffinity::Mismatch => w.syn_mismatch,
        SyntacticAffinity::StrongMismatch => w.syn_strong_mismatch,
    };

    let arity_and_args = match f.arity_arg_match {
        ArityAndArgMatch::NotApplicable => 0,
        ArityAndArgMatch::ExactArityAndArgType => w.arity_exact_and_arg,
        ArityAndArgMatch::ExactArity => w.arity_exact,
        ArityAndArgMatch::ArgShapeMatchOnly => w.arity_arg_shape_only,
        ArityAndArgMatch::ArityOrArgMismatch => w.arity_mismatch,
        ArityAndArgMatch::StrongMismatch => w.arity_strong_mismatch,
    };

    let mut name_affinity = match f.name_affinity {
        NameAffinity::None => 0,
        NameAffinity::ExactBindingOrField => w.name_exact_binding,
        NameAffinity::CaseInsensitiveBinding => w.name_ci_binding,
        NameAffinity::ExactCallParam => w.name_exact_call_param,
        NameAffinity::ExactEqLhsMirror => w.name_eq_lhs_mirror,
        NameAffinity::WordOverlap(h) => (h.min(3) as i32) * w.name_word_overlap,
    };
    if f.match_arm_word_hits > 0 && f.name_affinity != NameAffinity::ExactBindingOrField {
        name_affinity += (f.match_arm_word_hits.min(3) as i32) * w.match_arm_word_overlap;
    } else if !matches!(
        f.name_affinity,
        NameAffinity::ExactBindingOrField | NameAffinity::WordOverlap(_)
    ) && f.context_word_hits > 0
    {
        name_affinity += (f.context_word_hits.min(3) as i32) * w.name_word_overlap;
    }
    if f.is_shadow_clone_idiom {
        name_affinity += w.shadow_clone_bonus;
    }

    let mut locality_and_recency = 0i32;
    if f.is_same_crate {
        locality_and_recency += w.same_crate;
    }
    if !f.already_matched_in_prior_arm {
        if f.fn_recent_count > 0 {
            let rec_pts = if f.fn_min_dist_bytes <= 250 {
                w.fn_recency_close
            } else if f.fn_min_dist_bytes <= 1000 {
                w.fn_recency_med
            } else {
                w.fn_recency_far
            };
            locality_and_recency +=
                rec_pts + (f.fn_recent_count.min(4) as i32) * w.fn_recency_per_cnt;
        }
        // Never double-count container hits inside general file hits!
        if f.file_container_count > 0 {
            let per_hit = if f.file_container_is_short_local {
                w.file_short_local_per_hit
            } else {
                w.file_container_per_hit
            };
            locality_and_recency += (f.file_container_count.min(4) as i32) * per_hit;
        }
        let other_file_hits = f.file_general_count.saturating_sub(f.file_container_count);
        if !f.suppress_global_popularity && other_file_hits > 0 {
            locality_and_recency += (other_file_hits.min(5) as i32) * w.file_general_per_hit;
        }
    }

    let workspace_popularity = if f.suppress_global_popularity || f.ws_other_fns == 0 {
        0
    } else if f.origin_tier == CandidateOriginTier::SoftUniversalBlanket {
        // Cap global popularity on `clone`/`into`/`try_into` and suppress same-file
        // other-fn counts so unrelated `.clone()` calls do not beat inherent methods!
        ((f.ws_other_fns.min(7) + 1).ilog2() as i32) * w.ws_log2_weight
    } else {
        ((f.ws_other_fns + 1).ilog2() as i32) * w.ws_log2_weight
            + (f.ws_same_file_other_fns.min(4) as i32) * w.ws_same_file_fn_weight
    };

    let path_coherence = match f.path_coherence {
        2 => w.path_coherence_mod,
        1 => w.path_coherence_ty,
        _ => 0,
    };

    let match_exhaustiveness = if f.already_matched_in_prior_arm {
        w.prior_arm_penalty
    } else if f.next_unmatched_decl_order {
        w.next_decl_order_bonus
    } else {
        0
    };

    let mut quality_and_safety = 0i32;
    if f.is_unsafe_fn {
        if !f.in_unsafe_block {
            quality_and_safety += w.unsafe_outside_penalty;
        } else if f.in_unsafe_expr_block {
            quality_and_safety += w.unsafe_inside_block_bonus;
        }
    }
    if f.is_deprecated {
        quality_and_safety += w.deprecated_penalty;
    }
    if f.is_underscore_internal {
        quality_and_safety += w.underscore_penalty;
    } else if f.is_obscure_low_level && !f.in_unsafe_expr_block {
        quality_and_safety += w.obscure_penalty;
    }
    if f.is_legacy_prim_mod {
        quality_and_safety += w.legacy_prim_mod_penalty;
    }
    if !f.suppress_global_popularity {
        match f.is_idiomatic_prior {
            2 => quality_and_safety += w.idiomatic_strong,
            1 => quality_and_safety += w.idiomatic_mild,
            _ => {}
        }
    }

    ScoreBreakdown {
        kind_position: f.kind_position_score,
        origin_tier,
        expected_type,
        syntactic_affinity,
        arity_and_args,
        name_affinity,
        locality_and_recency,
        workspace_popularity,
        path_coherence,
        match_exhaustiveness,
        quality_and_safety,
    }
}

/// Map unified candidate features + score into a monotonic `sort_tier` (`0..=5`) so LSP `sortText`
/// (`format!("{:01}_{:04}", sort_tier, idx)`) preserves prefix-match precedence and ranking order:
/// - `0`: prefix-matching (or empty prefix) primary / soft-blanket candidate (`score >= 0`)
/// - `1`: prefix-matching demoted candidate (`score < 0`)
/// - `2`: hard universal blanket (`borrow`, `type_id`, `clone_from`) or non-UFCS self-method on type
/// - `3`: auto-import candidate (`needs_import`)
/// - `4`: fuzzy match (`mrank 3..=5`)
/// - `5`: non-matching candidate (`mrank >= 6`) or postfix snippet
#[inline]
pub(crate) fn compute_candidate_sort_tier(f: &CandidateFeatures, score: i32) -> u8 {
    if f.origin_tier == CandidateOriginTier::Snippet
        || (!f.prefix_is_empty && f.prefix_match_rank >= 6)
    {
        return 5;
    }
    if !f.prefix_is_empty && f.prefix_match_rank >= 3 {
        return 4;
    }
    if f.origin_tier == CandidateOriginTier::AutoImport {
        return 3;
    }
    if f.origin_tier == CandidateOriginTier::HardUniversalBlanket || f.is_demoted_self_method {
        return 2;
    }
    if score < 0 { 1 } else { 0 }
}

/// Single-pass extraction of structured signature & shard-record metadata for a candidate.
fn extract_candidate_sig<'a>(
    engine: &NavEngine,
    cand: &'a CompletionCandidate,
    overlay: Option<&DirtyOverlay>,
    need_generic_check: bool,
) -> ParsedCandidateSig<'a> {
    let mut out = ParsedCandidateSig::default();
    if let Some(gid) = cand.def_id {
        if !is_overlay_def(gid.local_def)
            && gid.local_def != MOD_ROOT
            && let Some(sh) = engine.cache.get_shard(gid.crate_id)
            && let Some(rec) = sh.view().defs().get(gid.local_def as usize)
        {
            out.is_unsafe = (rec.kind_flags & DEF_FLAG_UNSAFE) != 0;
            out.has_self_param = (rec.kind_flags & rsym_store::DEF_FLAG_HAS_SELF_PARAM) != 0;
            out.is_private_or_crate =
                !matches!(rsym_store::unpack_vis(rec.kind_flags), Visibility::Pub);
            if need_generic_check {
                let (_, s) = sh.view().def_sig(rec);
                out.is_generic = sig_has_generics(s);
            }
        } else if let Some(info) = engine.resolver.def_info(gid, overlay) {
            out.is_unsafe = info.signature.contains("unsafe fn");
            out.has_self_param = info.has_self_param;
            out.is_private_or_crate = info.vis != Visibility::Pub;
            if need_generic_check {
                out.is_generic = sig_has_generics(&info.signature);
            }
        }
    }
    let det = cand.label_detail.as_deref().or(cand.detail.as_deref());
    let Some(d) = det else {
        return out;
    };
    if !out.is_unsafe && d.starts_with("unsafe fn") {
        out.is_unsafe = true;
    }
    if need_generic_check && !out.is_generic {
        out.is_generic = sig_has_generics(d);
    }
    match cand.kind.as_str() {
        "method" | "fn" => {
            out.is_async = d.contains("async ");
            if let Some((lp, rp)) = detail_param_parens(d) {
                let inner = d[lp + 1..rp].trim();
                let mut non_self = 0usize;
                if !inner.is_empty() {
                    for part in split_top_level_commas(inner) {
                        let p = part.trim();
                        if is_self_param_fragment(p) {
                            out.has_self_param = true;
                            if p.contains("&mut") {
                                out.is_mut_self = true;
                            } else if p.starts_with('&') {
                                out.is_ref_self = true;
                            } else {
                                out.is_owned_self = true;
                            }
                        } else {
                            if non_self == 0 {
                                let pty = p.split_once(':').map_or(p, |(_, rhs)| rhs).trim();
                                out.first_param_ty = Some(pty);
                            }
                            non_self += 1;
                        }
                    }
                }
                out.non_self_param_count = Some(non_self);
                out.takes_closure = d.contains("FnMut")
                    || d.contains("FnOnce")
                    || d.contains("Fn(")
                    || d.contains("f: F")
                    || d.contains("b: F")
                    || d.contains("g: F")
                    || d.contains("func: F")
                    || d.contains("cb: F")
                    || d.contains("predicate: P")
                    || d.contains("pred: P")
                    || d.contains("op: F");
                out.takes_range = d.contains("Range") || d.contains("SliceIndex");

                let tail = super::snippet::skip_ws_and_comments(&d[rp + 1..]);
                if tail.is_empty()
                    || tail
                        .strip_prefix("where")
                        .is_some_and(|r| r.is_empty() || r.starts_with(char::is_whitespace))
                {
                    out.is_unit_return = true;
                } else if let Some(after_arrow) = tail.strip_prefix("->") {
                    let clean = strip_trailing_where_clause(after_arrow);
                    if clean == "()" {
                        out.is_unit_return = true;
                    } else if !clean.is_empty() {
                        out.ret_ty_raw = Some(clean);
                        let head = extract_type_head_from_text(clean);
                        if !head.is_empty() {
                            out.ret_ty_head = Some(head);
                            if head.contains("Future") {
                                out.is_async = true;
                            }
                        }
                        out.ret_is_mut_ref = !clean.starts_with("&mut Self")
                            && !clean.starts_with("&'a mut Self")
                            && !clean.starts_with("&'_ mut Self")
                            && (clean.starts_with("&mut ")
                                || clean.contains("<&mut ")
                                || clean.contains("IterMut"));
                    }
                }
            }
        }
        "field" | "local" | "const" | "static" => {
            let s = d.trim();
            let raw = if let Some((_, rhs)) = s.split_once(':')
                && !s.starts_with("fn(")
                && !s.starts_with("unsafe fn(")
            {
                rhs.split('=').next().unwrap_or(rhs).trim()
            } else {
                s
            };
            if !raw.is_empty() && raw != "_" {
                out.ret_ty_raw = Some(raw);
                let head = extract_type_head_from_text(raw);
                if !head.is_empty() {
                    out.ret_ty_head = Some(head);
                }
            }
        }
        "variant" => {
            out.variant_shape = Some(classify_variant_shape(Some(d)));
        }
        _ => {}
    }
    out
}

/// Classify compatibility between a candidate's return/value type and the substituted expected type.
pub(crate) fn classify_type_expr_compatibility(
    cand_ty: &crate::sig::TypeExpr,
    expected_ty: &crate::sig::TypeExpr,
) -> ExpectedTypeMatch {
    let exp_head = expected_ty.head_name().unwrap_or("");
    let cand_head = cand_ty.head_name().unwrap_or("");
    if exp_head.is_empty()
        || exp_head == "_"
        || cand_head.is_empty()
        || cand_head == "_"
        || is_likely_generic_type_param(exp_head)
    {
        return ExpectedTypeMatch::None;
    }
    if cand_head == "()" && exp_head != "()" {
        return ExpectedTypeMatch::UnitMismatch;
    }
    // `ToOwned::to_owned(&self) -> Self::Owned` matches concrete owned targets (`String`, `PathBuf`, ...).
    if cand_head == "Owned"
        && !expected_ty.is_ref
        && matches!(
            exp_head,
            "String" | "PathBuf" | "OsString" | "CString" | "Vec"
        )
    {
        return ExpectedTypeMatch::SameHeadSameRef;
    }
    if is_likely_generic_type_param(cand_head) {
        return ExpectedTypeMatch::None;
    }
    if cand_ty.display_string() == expected_ty.display_string() {
        return ExpectedTypeMatch::Exact;
    }
    if expected_ty.is_ref {
        if exp_head == "str" && matches!(cand_head, "String" | "str" | "Cow") {
            return ExpectedTypeMatch::DerefCoerce;
        }
        if expected_ty.is_slice() && matches!(cand_head, "Vec" | "[slice]") {
            if let (Some(ca), Some(ea)) = (cand_ty.args.first(), expected_ty.args.first())
                && let (Some(ch), Some(eh)) = (ca.head_name(), ea.head_name())
                && ch != "_"
                && eh != "_"
                && !is_likely_generic_type_param(ch)
                && !is_likely_generic_type_param(eh)
                && ch != eh
            {
                return ExpectedTypeMatch::GenericConflict;
            }
            return ExpectedTypeMatch::DerefCoerce;
        }
        if (exp_head == "Path" && matches!(cand_head, "PathBuf" | "Path"))
            || (exp_head == "OsStr" && matches!(cand_head, "OsString" | "OsStr"))
            || (exp_head == "CStr" && matches!(cand_head, "CString" | "CStr"))
        {
            return ExpectedTypeMatch::DerefCoerce;
        }
    }
    if cand_head == exp_head {
        if !cand_ty.args.is_empty() && !expected_ty.args.is_empty() {
            let mut saw_concrete_match = false;
            let mut saw_concrete_conflict = false;
            for (ca, ea) in cand_ty.args.iter().zip(expected_ty.args.iter()) {
                let ch = ca.head_name().unwrap_or("");
                let eh = ea.head_name().unwrap_or("");
                if ch.is_empty()
                    || eh.is_empty()
                    || ch == "_"
                    || eh == "_"
                    || is_likely_generic_type_param(ch)
                    || is_likely_generic_type_param(eh)
                {
                    continue;
                }
                if ch == eh {
                    saw_concrete_match = true;
                } else {
                    saw_concrete_conflict = true;
                }
            }
            if saw_concrete_conflict {
                return ExpectedTypeMatch::GenericConflict;
            }
            if saw_concrete_match {
                return ExpectedTypeMatch::GenericMatch;
            }
        }
        return if cand_ty.is_ref == expected_ty.is_ref {
            ExpectedTypeMatch::SameHeadSameRef
        } else {
            ExpectedTypeMatch::SameHeadDiffRef
        };
    }
    // Definite incompatible concrete primitive/stdlib types (e.g. `len() -> usize` when `String` expected).
    if is_known_concrete_non_generic_head(cand_head)
        && is_known_concrete_non_generic_head(exp_head)
        && !(is_integer_ty_head(cand_head) && is_integer_ty_head(exp_head))
    {
        return ExpectedTypeMatch::ConcreteMismatch;
    }
    ExpectedTypeMatch::None
}

/// Evaluate compatibility of `ParsedCandidateSig` against `site_ctx.expected_ty` / `expected_ty_head`,
/// substituting `Self` with `self_ty_head` (e.g. `ColorSpecs::default() -> Self`) when known.
fn eval_expected_type_match(
    sig: &ParsedCandidateSig<'_>,
    site_ctx: &CompletionSiteCtx,
    self_ty_head: Option<&str>,
) -> ExpectedTypeMatch {
    if let Some(ref exp_ty) = site_ctx.expected_ty {
        let exp_head = exp_ty.head_name().unwrap_or("");
        if sig.is_unit_return && !exp_head.is_empty() && exp_head != "()" {
            return ExpectedTypeMatch::UnitMismatch;
        }
        if let Some(raw) = sig.ret_ty_raw
            && let Some(mut cand_ty) = crate::sig::parse_type_expr(raw)
        {
            if let Some(sh) = self_ty_head
                && !sh.is_empty()
                && sh != "Self"
            {
                cand_ty = cand_ty.substitute_self(&crate::sig::TypeExpr::simple(sh));
            }
            return classify_type_expr_compatibility(&cand_ty, exp_ty);
        }
        if let Some(ret_head) = sig.ret_ty_head {
            let eff_head = if ret_head == "Self" {
                self_ty_head.unwrap_or(ret_head)
            } else {
                ret_head
            };
            if eff_head == exp_head && !exp_head.is_empty() {
                return ExpectedTypeMatch::SameHeadSameRef;
            }
        }
        return ExpectedTypeMatch::None;
    }
    if let Some(exp_head) = site_ctx.expected_ty_head.as_deref()
        && let Some(ret_head) = sig.ret_ty_head
    {
        let eff_head = if ret_head == "Self" {
            self_ty_head.unwrap_or(ret_head)
        } else {
            ret_head
        };
        if eff_head == exp_head {
            return ExpectedTypeMatch::SameHeadSameRef;
        }
    }
    ExpectedTypeMatch::None
}

/// Classify first-argument shape compatibility (`+1` match, `0` neutral, `-1` conflict).
fn classify_first_arg_compat(
    first_arg: FirstArgKind,
    sig: &ParsedCandidateSig<'_>,
    call_arg_words: &[String],
) -> i8 {
    let pty = sig.first_param_ty.unwrap_or("");
    let phead = extract_type_head_from_text(pty);
    match first_arg {
        FirstArgKind::None => 0,
        FirstArgKind::Closure | FirstArgKind::FnPath => {
            if sig.takes_closure {
                1
            } else if is_known_concrete_non_generic_head(phead) || pty.contains("Range") {
                -1
            } else {
                0
            }
        }
        FirstArgKind::AsyncBlock => {
            if pty.contains("Future") || phead == "F" {
                1
            } else if matches!(phead, "str" | "char" | "bool") || is_integer_ty_head(phead) {
                -1
            } else {
                0
            }
        }
        FirstArgKind::Range => {
            if sig.takes_range {
                1
            } else if sig.takes_closure
                || is_integer_ty_head(phead)
                || matches!(phead, "str" | "String" | "char" | "bool")
            {
                -1
            } else {
                0
            }
        }
        FirstArgKind::StringLit => {
            if sig.takes_closure || matches!(phead, "char" | "bool") || is_integer_ty_head(phead) {
                -1
            } else if phead == "str"
                || phead == "String"
                || phead == "Path"
                || phead == "OsStr"
                || phead == "BStr"
                || pty.contains("Pattern")
                || pty.contains("Path")
                || pty.contains("Str")
                || pty.contains("str")
                || pty.contains("Display")
            {
                1
            } else {
                0
            }
        }
        FirstArgKind::CharLit => {
            if sig.takes_closure
                || matches!(phead, "str" | "String" | "bool")
                || is_integer_ty_head(phead)
                || pty.contains("Range")
            {
                -1
            } else if phead == "char"
                || pty.contains("<char>")
                || pty.contains("Option<char>")
                || pty.contains("Pattern")
            {
                1
            } else {
                0
            }
        }
        FirstArgKind::IntLit => {
            if sig.takes_closure || matches!(phead, "str" | "String" | "char" | "bool") {
                -1
            } else if is_integer_ty_head(phead) || phead == "Self" || pty.contains("Index") {
                1
            } else {
                0
            }
        }
        FirstArgKind::BoolLit => {
            if sig.takes_closure
                || matches!(phead, "str" | "String" | "char")
                || is_integer_ty_head(phead)
            {
                -1
            } else if phead == "bool" {
                1
            } else {
                0
            }
        }
        FirstArgKind::RefMut => {
            if pty.starts_with("&mut ") || pty.starts_with("&'a mut ") {
                1
            } else if matches!(phead, "char" | "bool" | "str") || is_integer_ty_head(phead) {
                -1
            } else {
                0
            }
        }
        FirstArgKind::Ref => {
            if pty.starts_with("&mut ") {
                -1
            } else {
                0
            }
        }
        FirstArgKind::OtherExpr => {
            if sig.takes_closure
                && !call_arg_words.iter().any(|w| {
                    matches!(
                        w.as_str(),
                        "f" | "cb" | "pred" | "predicate" | "func" | "closure" | "op"
                    )
                })
            {
                -1
            } else {
                0
            }
        }
    }
}

/// Shared arity + first-argument compatibility evaluation for callable dot & path candidates.
fn eval_arity_arg_match(
    sig: &ParsedCandidateSig<'_>,
    site_ctx: &CompletionSiteCtx,
) -> ArityAndArgMatch {
    let arg_compat =
        classify_first_arg_compat(site_ctx.first_arg_kind, sig, &site_ctx.call_arg_words);
    if let Some(exp_args) = site_ctx.call_arg_count
        && let Some(param_cnt) = sig.non_self_param_count
    {
        if param_cnt == exp_args {
            if arg_compat > 0 {
                ArityAndArgMatch::ExactArityAndArgType
            } else if arg_compat < 0 {
                ArityAndArgMatch::ArityOrArgMismatch
            } else {
                ArityAndArgMatch::ExactArity
            }
        } else if arg_compat < 0 {
            ArityAndArgMatch::StrongMismatch
        } else {
            ArityAndArgMatch::ArityOrArgMismatch
        }
    } else if arg_compat > 0 {
        ArityAndArgMatch::ArgShapeMatchOnly
    } else if arg_compat < 0 {
        ArityAndArgMatch::ArityOrArgMismatch
    } else {
        ArityAndArgMatch::NotApplicable
    }
}

/// Shared semantic name affinity evaluation (exact binding/field, normalized match-arm literal,
/// call-param, `==` LHS mirror, and context word overlap).
fn eval_name_affinity(
    label: &str,
    site_ctx: &CompletionSiteCtx,
    context_words: &[String],
) -> (NameAffinity, u8, u8) {
    let context_word_hits = ident_word_overlap_hits(label, context_words);
    let match_arm_word_hits = ident_word_overlap_hits(label, &site_ctx.match_arm_pat_words);
    if let Some(ref norm) = site_ctx.match_arm_exact_norm
        && normalized_alnum_eq(label, norm)
    {
        return (
            NameAffinity::ExactBindingOrField,
            context_word_hits,
            match_arm_word_hits,
        );
    }
    if site_ctx.eq_lhs_member.as_deref() == Some(label) {
        return (
            NameAffinity::ExactEqLhsMirror,
            context_word_hits,
            match_arm_word_hits,
        );
    }
    if let Some(en) = site_ctx.expected_name.as_deref() {
        if en == label {
            let aff = if site_ctx.expected_name_is_call_param {
                NameAffinity::ExactCallParam
            } else {
                NameAffinity::ExactBindingOrField
            };
            return (aff, context_word_hits, match_arm_word_hits);
        }
        if en.eq_ignore_ascii_case(label) {
            let aff = if site_ctx.expected_name_is_call_param {
                NameAffinity::ExactCallParam
            } else {
                NameAffinity::CaseInsensitiveBinding
            };
            return (aff, context_word_hits, match_arm_word_hits);
        }
    }
    let aff = if context_word_hits > 0 {
        NameAffinity::WordOverlap(context_word_hits)
    } else {
        NameAffinity::None
    };
    (aff, context_word_hits, match_arm_word_hits)
}

/// Collect deduplicated semantic context words (expected binding name, enclosing fn name,
/// call argument words, match arm pattern words) for dot and path ranking.
fn collect_ranking_context_words(site_ctx: &CompletionSiteCtx) -> Vec<String> {
    let mut context_words: Vec<String> = Vec::new();
    if let Some(en) = site_ctx.expected_name.as_deref() {
        split_ident_words(en, &mut context_words);
    }
    if let Some(ref lb) = site_ctx.let_binding_name {
        split_ident_words(lb, &mut context_words);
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
            if ident.len() >= 2 && !is_hard_universal_blanket_method(ident) {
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

/// Extract the immediate identifier directly preceding `dot_byte` (for receiver-contextualized
/// file-local usage counts, e.g. `p` in `p.|`, `world` in `self.world.|`).
fn extract_dot_receiver_key(src: &str, dot_byte: u32) -> Option<&str> {
    let bytes = src.as_bytes();
    let mut p = (dot_byte as usize).min(bytes.len());
    while p > 0 && bytes[p - 1].is_ascii_whitespace() {
        p -= 1;
    }
    let end = p;
    while p > 0 && is_ident_byte(bytes[p - 1]) {
        p -= 1;
    }
    (end > p).then(|| strip_raw_ident(&src[p..end]))
}

/// Detect the shadow-clone idiom (`let panic_file = panic_file.|`, `let token2 = token1.|`,
/// `let path = path.as_ref().|`) without any per-repo or per-method hardcoding.
#[inline]
fn is_shadow_clone_binding(site_ctx: &CompletionSiteCtx) -> bool {
    if site_ctx.expected_name_is_call_param {
        return false;
    }
    let (Some(en), Some(rb)) = (
        site_ctx.expected_name.as_deref(),
        site_ctx.receiver_base_ident.as_deref(),
    ) else {
        return false;
    };
    if en == rb {
        return true;
    }
    let en_trim = en.trim_end_matches(|c: char| c.is_ascii_digit() || c == '_');
    let rb_trim = rb.trim_end_matches(|c: char| c.is_ascii_digit() || c == '_');
    en_trim.len() >= 3 && en_trim == rb_trim
}

type ScoredCandidate = (u8, u8, i32, u8, CompletionCandidate);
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

impl NavEngine {
    /// Populate `site_ctx.expected_ty` from enclosing struct-literal field or call argument (zero Tier-2 fast path).
    #[allow(clippy::too_many_arguments)]
    fn enrich_site_expected_type(
        &self,
        from_crate: u16,
        file_id: Option<u16>,
        from_mod: u32,
        inline_path: &[String],
        enclosing_item: Option<u32>,
        resolved_path: &Path,
        tree: &crate::syntax_tree::SyntaxTree,
        src: &str,
        overlay: Option<&DirtyOverlay>,
        site_ctx: &mut CompletionSiteCtx,
    ) {
        if site_ctx.expected_ty.is_some() {
            return;
        }
        if let Some(ref rec_field) = site_ctx.enclosing_record_field
            && let Some(fty) = self.resolve_record_field_expected_type(
                from_crate,
                from_mod,
                inline_path,
                enclosing_item,
                rec_field,
                overlay,
            )
        {
            site_ctx.set_expected_ty(fty);
            return;
        }
        if let Some(ref call_arg) = site_ctx.enclosing_call_arg {
            let fid = file_id.or_else(|| self.locate_file(resolved_path).ok().map(|(_, f, _)| f));
            if let Some(fid) = fid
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
                site_ctx.set_expected_ty(param_ty);
                if site_ctx.expected_name.is_none() && param_name.is_some() {
                    site_ctx.expected_name = param_name;
                    site_ctx.expected_name_is_call_param = true;
                }
            }
        }
    }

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
        let eff_byte_offset = if byte_offset <= dot_byte {
            dot_byte
                .saturating_add(1)
                .saturating_add(prefix.len() as u32)
        } else {
            byte_offset
        };
        let prefix_start = (eff_byte_offset as usize).saturating_sub(prefix.len()) as u32;
        let mut site_ctx =
            analyze_site_context(tree, src, prefix_start, eff_byte_offset, false, true);
        self.enrich_site_expected_type(
            from_crate,
            Some(file_id),
            from_mod,
            inline_path,
            enclosing_item,
            resolved_path,
            tree,
            src,
            overlay,
            &mut site_ctx,
        );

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
                    emit_prim_int_dot_methods(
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
                    let push_sysroot_trait_method =
                        |existing: &mut FxHashSet<String>,
                         out: &mut Vec<CompletionCandidate>,
                         tname: &str,
                         mname: &str,
                         det: &str,
                         require_trait: bool| {
                            if !prefix_matches(mname, prefix) || existing.contains(mname) {
                                return;
                            }
                            let tr_gid = self.lookup_sysroot_trait_fst(&sys_ids, tname);
                            if require_trait && tr_gid.is_none() {
                                return;
                            }
                            let fgid = tr_gid.and_then(|tr| {
                                self.resolver
                                    .find_direct_child_by_name(tr, mname, true, overlay)
                                    .into_iter()
                                    .next()
                            });
                            existing.insert(mname.to_owned());
                            out.push(make_candidate(
                                mname.to_owned(),
                                "method",
                                Some(det.to_owned()),
                                allow_call_snippet.then(|| format!("{mname}()$0")),
                                2,
                                fgid,
                            ));
                        };
                    push_sysroot_trait_method(
                        &mut existing,
                        &mut res.items,
                        "Into",
                        "into",
                        "fn(self) -> T",
                        true,
                    );
                    push_sysroot_trait_method(
                        &mut existing,
                        &mut res.items,
                        "TryInto",
                        "try_into",
                        "fn(self) -> Result<T, Self::Error>",
                        true,
                    );
                    let looks_displayable = (existing.contains("as_bytes")
                        && existing.contains("len"))
                        || existing.contains("fmt")
                        || existing.contains("to_owned")
                        || (existing.contains("eq") && existing.contains("ne"))
                        || (existing.contains("collect") && existing.contains("count"))
                        || is_core_int_recv;
                    if looks_displayable {
                        push_sysroot_trait_method(
                            &mut existing,
                            &mut res.items,
                            "ToString",
                            "to_string",
                            "fn(&self) -> String",
                            true,
                        );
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
                        push_sysroot_trait_method(
                            &mut existing,
                            &mut res.items,
                            "IntoIterator",
                            "into_iter",
                            "fn(self) -> <Self as IntoIterator>::IntoIter",
                            false,
                        );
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
                        let mut p = pre_dot_s.len();
                        if skip_delim_back(pre_dot_s.as_bytes(), &mut p, b'[', b']', 256)
                            && pre_dot_s[p + 1..pre_dot_s.len() - 1].contains("..")
                        {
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
            let bytes = src.as_bytes();
            let mut e = dot_u;
            skip_ws_back(bytes, &mut e);
            let recv_start = if skip_delim_back(bytes, &mut e, b'{', b'}', 512) {
                skip_ws_back(bytes, &mut e);
                let floor = e.saturating_sub(512);
                while e > floor && (is_ident_byte(bytes[e - 1]) || bytes[e - 1] == b':') {
                    e -= 1;
                }
                e
            } else {
                find_expr_chain_start(src, dot_u, true)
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

        // 2. Unified explainable single-pass semantic ranking via `CandidateFeatures`.
        let (cur_ws_file, cur_fn_idx) =
            locate_current_ws_file_and_fn(&self.world, resolved_path, dot_byte);
        let recv_key = extract_dot_receiver_key(src, dot_byte);
        let recv_is_short_local = recv_key.is_some_and(|k| k.len() <= 2 && k != "self");
        let file_counts = collect_file_local_counts(src, eff_byte_offset, true, recv_key);
        let fn_recency = collect_enclosing_fn_recency(tree, src, prefix_start);
        let mut postings_buf: Vec<(u32, u16, u8)> = Vec::new();
        let context_words = collect_ranking_context_words(&site_ctx);
        let shadow_clone = is_shadow_clone_binding(&site_ctx);
        let has_inherent_members = res.items.iter().any(|c| {
            !c.needs_import && ((c.kind == "method" && c.sort_tier <= 1) || c.kind == "field")
        });
        let has_same_crate_inherent = res.items.iter().any(|c| {
            !c.needs_import
                && ((c.kind == "method" && c.sort_tier <= 1) || c.kind == "field")
                && c.def_id.is_some_and(|g| g.crate_id == from_crate)
        });

        // O(1) dot-chain member coherence: when `.next_member` immediately follows the cursor,
        // find which concrete type heads actually own `.next_member` (plus raw pointers and `Self`).
        let chain_next_m = site_ctx.followed_chain_method.as_deref().filter(|&m| {
            !matches!(
                m,
                "clone"
                    | "into"
                    | "try_into"
                    | "to_string"
                    | "to_owned"
                    | "borrow"
                    | "borrow_mut"
                    | "type_id"
                    | "fmt"
                    | "eq"
                    | "ne"
                    | "cmp"
                    | "partial_cmp"
                    | "hash"
                    | "as_ref"
                    | "as_mut"
                    | "deref"
                    | "deref_mut"
                    | "default"
                    | "await"
                    | "map"
            )
        });
        let recv_has_chain_next_m =
            chain_next_m.is_some_and(|nm| res.items.iter().any(|c| c.label == nm));
        let chain_next_is_ptr_method = chain_next_m.is_some_and(|nm| {
            matches!(
                nm,
                "cast"
                    | "cast_const"
                    | "cast_mut"
                    | "is_null"
                    | "offset"
                    | "byte_offset"
                    | "wrapping_add"
                    | "wrapping_sub"
                    | "addr"
                    | "read_unaligned"
                    | "write_unaligned"
            )
        });
        let mut chain_next_type_heads: FxHashSet<String> = FxHashSet::default();
        if let Some(nm) = chain_next_m
            && !is_option_or_result_chain_method(nm)
            && !is_iter_chain_method(nm)
        {
            let defs = self.world.lookup_exact_symbol(nm);
            if defs.len() <= 48 {
                for (cid, ldef, dkind) in defs {
                    if !matches!(dkind, DefKind::Field | DefKind::Fn) {
                        continue;
                    }
                    let Some(sh) = self.cache.get_shard(cid) else {
                        continue;
                    };
                    let view = sh.view();
                    let Some(rec) = view.defs().get(ldef as usize) else {
                        continue;
                    };
                    if rec.parent_def == u32::MAX {
                        continue;
                    }
                    let Some(prec) = view.defs().get(rec.parent_def as usize) else {
                        continue;
                    };
                    match rsym_store::unpack_kind(prec.kind_flags) {
                        DefKind::Struct | DefKind::Enum | DefKind::Union => {
                            let pn = strip_raw_ident(view.def_name(prec));
                            if !pn.is_empty() {
                                chain_next_type_heads.insert(pn.to_owned());
                            }
                        }
                        DefKind::Impl => {
                            let (_, isig) = view.def_sig(prec);
                            let h = crate::sig::parse_impl_header(isig).self_type_head;
                            if !h.is_empty() {
                                chain_next_type_heads.insert(h);
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        let mut scored: Vec<ScoredCandidate> = Vec::with_capacity(res.items.len());
        for mut cand in res.items.drain(..) {
            let mrank = if prefix.is_empty() {
                0u8
            } else {
                match_dot_member_rank(&cand.label, prefix).unwrap_or(6)
            };
            let orig_tier = cand.sort_tier;
            let sig = extract_candidate_sig(self, &cand, overlay, false);
            let exp_ty_match = eval_expected_type_match(&sig, &site_ctx, None);

            let is_hard_blanket = has_inherent_members
                && orig_tier >= 2
                && !cand.needs_import
                && cand.kind == "method"
                && is_hard_universal_blanket_method(&cand.label)
                && !context_explicitly_expects_blanket(&cand.label, &site_ctx);
            let is_soft_blanket = has_inherent_members
                && orig_tier >= 2
                && !cand.needs_import
                && cand.kind == "method"
                && is_soft_universal_blanket_method(&cand.label)
                && !context_explicitly_expects_blanket(&cand.label, &site_ctx)
                && !matches!(
                    exp_ty_match,
                    ExpectedTypeMatch::Exact
                        | ExpectedTypeMatch::GenericMatch
                        | ExpectedTypeMatch::SameHeadSameRef
                );

            let origin_tier = match cand.kind.as_str() {
                "snippet" => CandidateOriginTier::Snippet,
                "keyword" => CandidateOriginTier::Keyword,
                _ if cand.needs_import => CandidateOriginTier::AutoImport,
                "field" => CandidateOriginTier::Field,
                _ if is_hard_blanket => CandidateOriginTier::HardUniversalBlanket,
                _ if is_soft_blanket => CandidateOriginTier::SoftUniversalBlanket,
                _ if orig_tier <= 1 => CandidateOriginTier::InherentOrVariant,
                _ => CandidateOriginTier::InScopeTraitOrAssoc,
            };

            let mut kind_position_score: i32 = match cand.kind.as_str() {
                "snippet" => -200,
                "keyword" => 260,
                "field" => {
                    let mut s = 145;
                    if site_ctx.followed_by_assign {
                        s += 220;
                    } else if site_ctx.is_stmt_expr {
                        if !is_callable_field_detail(
                            cand.label_detail.as_deref().or(cand.detail.as_deref()),
                        ) {
                            s -= 260;
                        }
                    } else if !site_ctx.is_call_followed && !site_ctx.followed_by_open_paren {
                        s += 80;
                    }
                    s
                }
                _ => {
                    let mut s = match orig_tier {
                        0 => 155,
                        1 => 115,
                        2 => 95,
                        3 => 65,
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
            if site_ctx.wants_iter_tuple
                && matches!(
                    cand.label.as_str(),
                    "enumerate" | "zip" | "char_indices" | "iter" | "into_iter"
                )
            {
                kind_position_score += 95;
            }

            let mut syntactic_affinity = SyntacticAffinity::None;
            if matches!(cand.kind.as_str(), "method" | "fn" | "field") {
                let ret_head = sig.ret_ty_head;
                if site_ctx.followed_chain_method.as_deref() == Some("map") {
                    if matches!(ret_head, Some("Option" | "Result" | "Poll" | "ControlFlow"))
                        || is_iterator_like_method(&cand.label, ret_head)
                    {
                        syntactic_affinity = SyntacticAffinity::StrongMatch;
                    } else if sig.is_unit_return
                        || ret_head == Some("bool")
                        || ret_head.is_some_and(is_integer_ty_head)
                        || ret_head == Some("str")
                    {
                        syntactic_affinity = SyntacticAffinity::Mismatch;
                    }
                } else if site_ctx.wants_option_or_result {
                    if matches!(ret_head, Some("Option" | "Result" | "Poll" | "ControlFlow")) {
                        syntactic_affinity = SyntacticAffinity::StrongMatch;
                    } else if sig.is_unit_return
                        || ret_head == Some("bool")
                        || ret_head.is_some_and(is_integer_ty_head)
                        || ret_head == Some("str")
                    {
                        syntactic_affinity = SyntacticAffinity::Mismatch;
                    }
                } else if site_ctx.followed_chain_method.as_deref() == Some("await") && sig.is_async
                {
                    syntactic_affinity = SyntacticAffinity::StrongMatch;
                } else if site_ctx.wants_bool {
                    if ret_head == Some("bool") {
                        syntactic_affinity = SyntacticAffinity::StrongMatch;
                    } else if sig.is_unit_return
                        || ret_head == Some("Self")
                        || matches!(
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
                        )
                    {
                        syntactic_affinity = SyntacticAffinity::Mismatch;
                    }
                } else if site_ctx.wants_iter {
                    if is_iterator_like_method(&cand.label, ret_head)
                        || ret_head.is_some_and(is_iterable_collection_ty)
                    {
                        syntactic_affinity = SyntacticAffinity::StrongMatch;
                    } else if is_terminal_iter_method(&cand.label)
                        || sig.is_unit_return
                        || matches!(
                            ret_head,
                            Some(
                                "bool"
                                    | "usize"
                                    | "u16"
                                    | "u32"
                                    | "u64"
                                    | "i32"
                                    | "String"
                                    | "str"
                                    | "PathBuf"
                            )
                        )
                    {
                        syntactic_affinity = SyntacticAffinity::Mismatch;
                    }
                } else if site_ctx.wants_int {
                    if ret_head.is_some_and(is_integer_ty_head) {
                        syntactic_affinity = SyntacticAffinity::MildMatch;
                    } else if sig.is_unit_return {
                        syntactic_affinity = SyntacticAffinity::Mismatch;
                    }
                } else if site_ctx.is_stmt_expr && !site_ctx.followed_by_assign {
                    if cand.kind == "method" {
                        if sig.is_unit_return || (sig.is_mut_self && !sig.ret_is_mut_ref) {
                            syntactic_affinity = SyntacticAffinity::StrongMatch;
                        } else if sig.is_ref_self {
                            // Pure `&self` non-unit query in statement pos (`x.len();`) is a no-op!
                            syntactic_affinity = SyntacticAffinity::StrongMismatch;
                        }
                    }
                } else if site_ctx.is_match_scrutinee {
                    if sig.is_unit_return {
                        syntactic_affinity = SyntacticAffinity::StrongMismatch;
                    } else if ret_head == Some("bool") {
                        syntactic_affinity = SyntacticAffinity::Mismatch;
                    }
                } else if site_ctx.is_value_expr && sig.is_unit_return {
                    syntactic_affinity = SyntacticAffinity::Mismatch;
                }
            }

            let arity_arg_match = if matches!(cand.kind.as_str(), "method" | "fn") {
                eval_arity_arg_match(&sig, &site_ctx)
            } else {
                ArityAndArgMatch::NotApplicable
            };
            let (name_affinity, context_word_hits, match_arm_word_hits) =
                eval_name_affinity(&cand.label, &site_ctx, &context_words);

            let dot_chain_coherence = if syntactic_affinity != SyntacticAffinity::StrongMatch
                && matches!(cand.kind.as_str(), "method" | "fn" | "field")
            {
                let ptr_ok = chain_next_is_ptr_method
                    && sig
                        .ret_ty_raw
                        .is_some_and(|r| r.starts_with("*const ") || r.starts_with("*mut "));
                let self_ok = recv_has_chain_next_m && sig.ret_ty_head == Some("Self");
                let ty_ok = sig
                    .ret_ty_head
                    .is_some_and(|h| chain_next_type_heads.contains(h));
                u8::from(ptr_ok || self_ok || ty_ok)
            } else {
                0
            };

            let ctx_mask = if matches!(cand.kind.as_str(), "snippet" | "keyword") {
                0
            } else if cand.kind == "field" {
                CTX_FIELD
            } else {
                CTX_METHOD_CALL
            };
            let mut features = CandidateFeatures {
                domain: CompletionDomain::Dot,
                prefix_match_rank: mrank,
                prefix_is_empty: prefix.is_empty(),
                origin_tier,
                kind_position_score,
                expected_ty_match: exp_ty_match,
                syntactic_affinity,
                arity_arg_match,
                name_affinity,
                context_word_hits,
                match_arm_word_hits,
                file_container_is_short_local: recv_is_short_local,
                suppress_global_popularity: is_hard_blanket
                    || (is_soft_blanket
                        && has_same_crate_inherent
                        && !shadow_clone
                        && site_ctx.expected_ty.is_none()),
                path_coherence: dot_chain_coherence,
                is_idiomatic_prior: u8::from(
                    cand.kind == "method" && is_idiomatic_dot_method(&cand.label),
                ),
                is_shadow_clone_idiom: shadow_clone
                    && matches!(cand.label.as_str(), "clone" | "to_owned"),
                ..CandidateFeatures::default()
            };
            let (score, out_tier) = populate_locality_and_score(
                &self.world,
                from_crate,
                &cand,
                &sig,
                &site_ctx,
                attr_cache,
                &fn_recency,
                &file_counts,
                false,
                cur_ws_file,
                cur_fn_idx,
                ctx_mask,
                &mut postings_buf,
                &mut features,
            );
            cand.sort_tier = out_tier;
            scored.push((out_tier, mrank, score, orig_tier, cand));
        }

        sort_scored_candidates(&mut scored);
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
        container_seg: Option<&str>,
        in_use: bool,
        is_module_container: bool,
        site_ctx: &CompletionSiteCtx,
        overlay: Option<&DirtyOverlay>,
        allow_unstable: bool,
        attr_cache: &mut AttrCheckCache,
        items: &mut Vec<CompletionCandidate>,
    ) {
        // 1. Strict anti-leakage & syntactic position filtering.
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

        // 2. Enrich expected type from enclosing struct field or call argument (zero Tier-2 fast path).
        let mut enriched_ctx_owned: Option<CompletionSiteCtx> = None;
        if !in_use
            && site_ctx.expected_ty.is_none()
            && (site_ctx.enclosing_record_field.is_some() || site_ctx.enclosing_call_arg.is_some())
        {
            let mut cloned = site_ctx.clone();
            self.enrich_site_expected_type(
                from_crate,
                None,
                from_mod,
                inline_path,
                enclosing_item,
                resolved_path,
                tree,
                src,
                overlay,
                &mut cloned,
            );
            enriched_ctx_owned = Some(cloned);
        }
        let site_ctx = enriched_ctx_owned.as_ref().unwrap_or(site_ctx);
        let prefix_start = (byte_offset as usize).saturating_sub(prefix.len()) as u32;
        let (cur_ws_file, cur_fn_idx) =
            locate_current_ws_file_and_fn(&self.world, resolved_path, byte_offset);
        let file_counts = collect_file_local_counts(src, byte_offset, false, container_seg);
        let fn_recency = if in_use {
            FxHashMap::default()
        } else {
            collect_enclosing_fn_recency(tree, src, prefix_start)
        };
        let mut postings_buf: Vec<(u32, u16, u8)> = Vec::new();
        let context_words = collect_ranking_context_words(site_ctx);
        let callback_method_pos =
            !is_module_container && site_ctx.is_callback_arg && !site_ctx.is_call_followed;

        // Compute the next unmatched variant in enum source declaration order.
        let next_decl_order_variant: Option<String> =
            if !is_module_container && !site_ctx.prior_match_arm_variants.is_empty() {
                let last_idx = site_ctx
                    .last_prior_match_arm_variant
                    .as_deref()
                    .and_then(|lv| {
                        items
                            .iter()
                            .position(|c| c.kind == "variant" && c.label == lv)
                    });
                let start = last_idx.map_or(0, |i| i + 1);
                items[start..]
                    .iter()
                    .chain(items[..start].iter())
                    .find(|c| {
                        c.kind == "variant"
                            && !site_ctx
                                .prior_match_arm_variants
                                .iter()
                                .any(|v| v == &c.label)
                    })
                    .map(|c| c.label.clone())
            } else {
                None
            };

        // Precompute O(1) owner modules/types (and sysroot owner module names for glob re-exports
        // like `std::hash::Hasher` -> `core::hash::Hasher`) containing `followed_path_seg`.
        let sys_ids_path = if is_module_container
            && site_ctx.followed_by_colons
            && site_ctx.followed_path_seg.is_some()
        {
            self.resolver.sysroot_crate_ids()
        } else {
            [None, None, None]
        };
        let (next_seg_mod_owners, next_seg_mod_names, next_seg_ty_owners, next_seg_impl_heads): (
            FxHashSet<GlobalDefId>,
            FxHashSet<String>,
            FxHashSet<GlobalDefId>,
            FxHashSet<String>,
        ) = if is_module_container
            && site_ctx.followed_by_colons
            && let Some(next_seg) = site_ctx.followed_path_seg.as_deref()
        {
            let mut mod_owners = FxHashSet::default();
            let mut mod_names = FxHashSet::default();
            let mut ty_owners = FxHashSet::default();
            let mut impl_heads = FxHashSet::default();
            let defs = self.world.lookup_exact_symbol(next_seg);
            let is_common_ctor = matches!(next_seg, "new" | "default" | "from" | "with_capacity");
            let collect_impls = defs.len() <= 96 || is_common_ctor;
            let mut impl_scans = 0usize;
            for (cid, ldef, _) in defs {
                if let Some(sh) = self.cache.get_shard(cid) {
                    let view = sh.view();
                    let Some(rec) = view.defs().get(ldef as usize) else {
                        continue;
                    };
                    let parent_kind = (rec.parent_def != u32::MAX)
                        .then(|| view.defs().get(rec.parent_def as usize))
                        .flatten()
                        .map(|pr| rsym_store::unpack_kind(pr.kind_flags));
                    let is_mod_level_item =
                        rec.parent_def == u32::MAX || parent_kind == Some(DefKind::Module);
                    if is_mod_level_item {
                        let owner_mod = Resolver::def_owner_mod_fast(&view, ldef);
                        mod_owners.insert(GlobalDefId {
                            crate_id: cid,
                            local_def: owner_mod,
                        });
                        let is_sysroot_cid = sys_ids_path.iter().flatten().any(|&c| c == cid);
                        let mut cur = owner_mod;
                        for _ in 0..4 {
                            if cur == MOD_ROOT || cur == u32::MAX {
                                break;
                            }
                            mod_owners.insert(GlobalDefId {
                                crate_id: cid,
                                local_def: cur,
                            });
                            if let Some(mrec) = view.defs().get(cur as usize) {
                                if is_sysroot_cid {
                                    let mn = strip_raw_ident(view.def_name(mrec));
                                    if !mn.is_empty() {
                                        mod_names.insert(mn.to_owned());
                                    }
                                }
                                cur = Resolver::def_owner_mod_fast(&view, cur);
                            } else {
                                break;
                            }
                        }
                    } else if rec.parent_def != u32::MAX {
                        match parent_kind {
                            Some(DefKind::Impl)
                                if collect_impls
                                    && (!is_common_ctor
                                        || impl_scans < 96
                                        || cid == from_crate
                                        || sys_ids_path.iter().flatten().any(|&c| c == cid)) =>
                            {
                                impl_scans += 1;
                                if let Some(prec) = view.defs().get(rec.parent_def as usize) {
                                    let (_, isig) = view.def_sig(prec);
                                    let h = crate::sig::parse_impl_header(isig).self_type_head;
                                    if !h.is_empty() {
                                        impl_heads.insert(h);
                                    }
                                }
                            }
                            Some(
                                DefKind::Struct | DefKind::Enum | DefKind::Union | DefKind::Trait,
                            ) => {
                                ty_owners.insert(GlobalDefId {
                                    crate_id: cid,
                                    local_def: rec.parent_def,
                                });
                            }
                            _ => {}
                        }
                    }
                }
            }
            (mod_owners, mod_names, ty_owners, impl_heads)
        } else {
            (
                FxHashSet::default(),
                FxHashSet::default(),
                FxHashSet::default(),
                FxHashSet::default(),
            )
        };

        let has_enum_variants = !is_module_container && items.iter().any(|c| c.kind == "variant");
        let has_consts = !is_module_container && items.iter().any(|c| c.kind == "const");
        let has_concrete_variants_or_inherent = has_enum_variants
            || (!is_module_container
                && items
                    .iter()
                    .any(|c| !c.needs_import && c.sort_tier == 0 && c.kind != "snippet"));

        let mut scored: Vec<ScoredCandidate> = Vec::with_capacity(items.len());
        for mut cand in items.drain(..) {
            let orig_tier = cand.sort_tier;
            let mrank = if prefix.is_empty() {
                0u8
            } else {
                match_candidate_rank(&cand.label, prefix).unwrap_or(6)
            };
            let need_gen_check = is_module_container
                && site_ctx.followed_by_open_angle
                && matches!(
                    cand.kind.as_str(),
                    "struct" | "enum" | "type" | "trait" | "union"
                );
            let mut sig = extract_candidate_sig(self, &cand, overlay, need_gen_check);
            let self_ty_head = (!is_module_container)
                .then_some(container_seg)
                .flatten()
                .filter(|&c| c != "Self");
            if cand.kind == "variant" && sig.ret_ty_head.is_none() {
                sig.ret_ty_head = self_ty_head;
            }
            let exp_ty_match = eval_expected_type_match(&sig, site_ctx, self_ty_head);
            let is_self_method =
                !is_module_container && cand.kind == "fn" && (orig_tier == 3 || sig.has_self_param);
            let is_ufcs_self_call = is_self_method
                && site_ctx.is_call_followed
                && site_ctx
                    .call_arg_count
                    .is_some_and(|exp| sig.non_self_param_count.is_some_and(|ns| ns + 1 == exp))
                && matches!(
                    site_ctx.first_arg_kind,
                    FirstArgKind::Ref | FirstArgKind::RefMut | FirstArgKind::OtherExpr
                );
            let is_demoted_self_method =
                is_self_method && !callback_method_pos && !is_ufcs_self_call;

            // On struct containers (`!has_enum_variants`) with `(` (`String::from("")`,
            // `ArgGroup::from(&g)`), `From::from` is a primary constructor; on enum containers
            // with 1-arg `(` (`IpAddr::from(...)`), treat `from` as soft (never hard-banished!).
            let is_struct_from_ctor =
                !has_enum_variants && site_ctx.is_call_followed && cand.label == "from";
            let is_enum_from_call = has_enum_variants
                && site_ctx.is_call_followed
                && site_ctx.call_arg_count == Some(1)
                && cand.label == "from";
            let is_path_blanket = !is_module_container
                && has_concrete_variants_or_inherent
                && !callback_method_pos
                && !is_struct_from_ctor
                && orig_tier >= 2
                && cand.kind == "fn"
                && (is_universal_blanket_dot_method(&cand.label)
                    || (has_enum_variants && cand.label == "default"))
                && !context_explicitly_expects_blanket(&cand.label, site_ctx);
            let is_hard_path_blanket = is_path_blanket
                && !is_enum_from_call
                && is_hard_universal_blanket_method(&cand.label);

            let origin_tier = if cand.kind == "keyword" {
                CandidateOriginTier::Keyword
            } else if cand.needs_import {
                CandidateOriginTier::AutoImport
            } else if is_hard_path_blanket {
                CandidateOriginTier::HardUniversalBlanket
            } else if is_path_blanket {
                CandidateOriginTier::SoftUniversalBlanket
            } else if is_module_container || cand.kind == "variant" || orig_tier <= 1 {
                CandidateOriginTier::InherentOrVariant
            } else {
                CandidateOriginTier::InScopeTraitOrAssoc
            };

            let det = cand.label_detail.as_deref().or(cand.detail.as_deref());
            let kind_position_score: i32 = if is_module_container {
                if site_ctx.followed_by_colons {
                    match cand.kind.as_str() {
                        "mod" | "module" | "crate" => 195,
                        "enum" | "struct" | "trait" | "type" | "union" => 130,
                        _ => -90,
                    }
                } else if site_ctx.is_impl_trait_for || site_ctx.is_trait_bound {
                    match cand.kind.as_str() {
                        "trait" => 200,
                        "mod" | "module" => 130,
                        _ => -110,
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
                        "struct" | "enum" | "type" | "union" => 175,
                        "mod" | "module" => 120,
                        "trait" => 35,
                        _ => -120,
                    }
                } else if site_ctx.is_call_followed {
                    match cand.kind.as_str() {
                        "fn" => 245,
                        "variant" => 195,
                        "struct" if det.is_some_and(|d| d.contains('(')) => 125,
                        _ => -260,
                    }
                } else {
                    // Value/expression position without trailing `(` or `::`.
                    match cand.kind.as_str() {
                        "const" | "static" => {
                            if site_ctx.wants_int {
                                225
                            } else {
                                180
                            }
                        }
                        "fn" => {
                            if site_ctx.wants_int {
                                115
                            } else {
                                160
                            }
                        }
                        "mod" | "module" => 130,
                        "struct" | "enum" => 95,
                        "type" | "union" => 45,
                        "trait" => -40,
                        _ => 40,
                    }
                }
            } else if is_self_method {
                if callback_method_pos {
                    if sig.non_self_param_count == Some(0) {
                        260
                    } else {
                        -200
                    }
                } else if is_ufcs_self_call {
                    155
                } else {
                    -180
                }
            } else {
                match cand.kind.as_str() {
                    "variant" => {
                        let shape = sig.variant_shape.unwrap_or(VariantShape::Unit);
                        if !in_use && site_ctx.followed_by_open_brace {
                            match shape {
                                VariantShape::Record => 295,
                                _ => -180,
                            }
                        } else if !in_use && site_ctx.followed_by_open_paren {
                            match (shape, site_ctx.call_arg_count) {
                                (VariantShape::Tuple(n), Some(exp)) if n == exp => 310,
                                (VariantShape::Tuple(_), _) => 145,
                                _ => -180,
                            }
                        } else if callback_method_pos {
                            match shape {
                                VariantShape::Tuple(1) => 160,
                                VariantShape::Tuple(_) => 90,
                                VariantShape::Unit | VariantShape::Record => -180,
                            }
                        } else if !in_use {
                            match shape {
                                VariantShape::Unit => 195,
                                VariantShape::Tuple(_) => 185,
                                VariantShape::Record => 160,
                            }
                        } else {
                            185
                        }
                    }
                    "type" => 185,
                    "fn" => {
                        let mut s = if orig_tier <= 1 { 180 } else { 145 };
                        if !in_use && site_ctx.followed_by_open_brace {
                            s = -180;
                        } else if !in_use && !site_ctx.is_call_followed && !callback_method_pos {
                            if has_enum_variants {
                                s -= 130;
                            } else if has_consts
                                && container_seg.is_some_and(|c| {
                                    is_integer_ty_head(c) || matches!(c, "f32" | "f64")
                                })
                            {
                                s -= 40;
                            }
                        }
                        if callback_method_pos {
                            if sig.non_self_param_count == Some(1) {
                                let phead = sig
                                    .first_param_ty
                                    .map(extract_type_head_from_text)
                                    .unwrap_or("");
                                if cand.label == "from"
                                    || phead == "Self"
                                    || is_likely_generic_type_param(phead)
                                    || container_seg.is_some_and(|c| c == phead)
                                {
                                    s += 10;
                                } else {
                                    s -= 80;
                                }
                            } else {
                                s -= 190;
                            }
                        }
                        s
                    }
                    "const" => {
                        if callback_method_pos || (!in_use && site_ctx.followed_by_open_brace) {
                            -180
                        } else {
                            175
                        }
                    }
                    _ => 80,
                }
            };

            let mut syntactic_affinity = SyntacticAffinity::None;
            if site_ctx.is_strict_type_pos {
                syntactic_affinity = eval_type_pos_role_affinity(
                    site_ctx.type_pos_role,
                    &cand.label,
                    &cand.kind,
                    is_module_container,
                );
                if is_module_container
                    && site_ctx.followed_by_open_angle
                    && matches!(
                        cand.kind.as_str(),
                        "struct" | "enum" | "type" | "trait" | "union"
                    )
                {
                    if sig.is_generic {
                        if syntactic_affinity == SyntacticAffinity::None {
                            syntactic_affinity = SyntacticAffinity::MildMatch;
                        }
                    } else {
                        syntactic_affinity = SyntacticAffinity::Mismatch;
                    }
                }
            } else if callback_method_pos && cand.kind == "fn" {
                match site_ctx.callback_expected_ret {
                    CallbackExpectedRet::Bool => {
                        syntactic_affinity = if sig.ret_ty_head == Some("bool") {
                            SyntacticAffinity::StrongMatch
                        } else {
                            SyntacticAffinity::Mismatch
                        };
                    }
                    CallbackExpectedRet::OptionOrResult => {
                        if matches!(sig.ret_ty_head, Some("Option" | "Result")) {
                            syntactic_affinity = SyntacticAffinity::StrongMatch;
                        } else if sig.is_unit_return
                            || matches!(sig.ret_ty_head, Some("bool" | "Self"))
                        {
                            syntactic_affinity = SyntacticAffinity::Mismatch;
                        }
                    }
                    _ => {}
                }
            } else if site_ctx.wants_option_or_result
                && matches!(
                    sig.ret_ty_head,
                    Some("Option" | "Result" | "Poll" | "ControlFlow")
                )
            {
                syntactic_affinity = SyntacticAffinity::StrongMatch;
            } else if site_ctx.wants_int && sig.ret_ty_head.is_some_and(is_integer_ty_head) {
                syntactic_affinity = SyntacticAffinity::MildMatch;
            }

            let arity_arg_match = if cand.kind == "fn" && !is_self_method {
                eval_arity_arg_match(&sig, site_ctx)
            } else if is_ufcs_self_call {
                ArityAndArgMatch::ExactArity
            } else {
                ArityAndArgMatch::NotApplicable
            };
            let (name_affinity, context_word_hits, match_arm_word_hits) =
                eval_name_affinity(&cand.label, site_ctx, &context_words);

            let path_coherence = if is_module_container
                && site_ctx.followed_by_colons
                && let Some(next_seg) = site_ctx.followed_path_seg.as_deref()
                && let Some(cgid) = cand.def_id
            {
                if matches!(cand.kind.as_str(), "mod" | "module" | "crate") {
                    let is_sysroot_cand =
                        sys_ids_path.iter().flatten().any(|&c| c == cgid.crate_id);
                    let mod_has_next = if next_seg_mod_owners.contains(&cgid)
                        || (is_sysroot_cand && next_seg_mod_names.contains(&cand.label))
                    {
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
                    } else if cgid.crate_id == from_crate || is_sysroot_cand {
                        self.resolver.get_mod_tree(cgid.crate_id).is_some_and(|mt| {
                            mt.mod_item_defs(cgid.local_def, next_seg).is_some()
                                || mt
                                    .mod_imports(cgid.local_def)
                                    .any(|imp| imp.local_name() == Some(next_seg))
                        })
                    } else {
                        false
                    };
                    if mod_has_next { 2 } else { 0 }
                } else if matches!(
                    cand.kind.as_str(),
                    "struct" | "enum" | "union" | "trait" | "type"
                ) {
                    let ty_has_next = next_seg_ty_owners.contains(&cgid)
                        || next_seg_impl_heads.contains(cand.label.as_str())
                        || (matches!(cand.kind.as_str(), "struct" | "enum")
                            && matches!(next_seg, "default" | "from" | "try_from"));
                    u8::from(ty_has_next)
                } else {
                    0
                }
            } else {
                0
            };

            let ctx_mask = match cand.kind.as_str() {
                "mod" | "module" | "crate" => CTX_PATH_SEG | CTX_IMPORT,
                "fn" | "variant" | "const" | "static" => CTX_QUALIFIED_SEG | CTX_PATH_SEG,
                "struct" | "enum" | "union" | "trait" | "type" => {
                    if site_ctx.is_strict_type_pos
                        || site_ctx.is_trait_bound
                        || site_ctx.is_impl_trait_for
                        || in_use
                    {
                        CTX_QUALIFIED_SEG | CTX_PATH_SEG | CTX_TYPE | CTX_IMPORT
                    } else {
                        CTX_QUALIFIED_SEG | CTX_PATH_SEG | CTX_IMPORT
                    }
                }
                _ => CTX_QUALIFIED_SEG | CTX_PATH_SEG | CTX_IMPORT,
            };

            let is_mod_cand = matches!(cand.kind.as_str(), "mod" | "module" | "crate");
            let is_legacy_prim_mod = is_module_container
                && is_mod_cand
                && is_legacy_primitive_module_name(&cand.label)
                && path_coherence == 0;
            let is_idiomatic_prior = if callback_method_pos {
                u8::from(matches!(
                    cand.label.as_str(),
                    "as_str" | "as_ref" | "to_owned" | "to_string" | "trim" | "clone" | "into"
                ))
            } else if !is_module_container && cand.kind == "fn" {
                match cand.label.as_str() {
                    "new" => 2,
                    "default" | "from" | "with_capacity" | "parse" | "other" => 1,
                    _ => 0,
                }
            } else if !is_mod_cand
                && matches!(
                    cand.label.as_str(),
                    "Error"
                        | "Result"
                        | "Ok"
                        | "Err"
                        | "Some"
                        | "None"
                        | "Item"
                        | "Output"
                        | "Value"
                )
            {
                1
            } else {
                0
            };

            let mut features = CandidateFeatures {
                domain: if is_module_container {
                    CompletionDomain::PathModule
                } else {
                    CompletionDomain::PathType
                },
                prefix_match_rank: mrank,
                prefix_is_empty: prefix.is_empty(),
                origin_tier,
                kind_position_score,
                expected_ty_match: exp_ty_match,
                syntactic_affinity,
                arity_arg_match,
                name_affinity,
                context_word_hits,
                match_arm_word_hits,
                suppress_global_popularity: is_hard_path_blanket || is_legacy_prim_mod,
                path_coherence,
                already_matched_in_prior_arm: !is_module_container
                    && cand.kind == "variant"
                    && site_ctx
                        .prior_match_arm_variants
                        .iter()
                        .any(|v| v == &cand.label),
                next_unmatched_decl_order: !is_module_container
                    && cand.kind == "variant"
                    && next_decl_order_variant.as_deref() == Some(cand.label.as_str()),
                is_legacy_prim_mod,
                is_idiomatic_prior,
                is_ufcs_self_method: is_ufcs_self_call,
                is_demoted_self_method,
                ..CandidateFeatures::default()
            };
            let (score, out_tier) = populate_locality_and_score(
                &self.world,
                from_crate,
                &cand,
                &sig,
                site_ctx,
                attr_cache,
                &fn_recency,
                &file_counts,
                is_mod_cand,
                cur_ws_file,
                cur_fn_idx,
                ctx_mask,
                &mut postings_buf,
                &mut features,
            );
            cand.sort_tier = out_tier;
            scored.push((out_tier, mrank, score, orig_tier, cand));
        }

        sort_scored_candidates(&mut scored);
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
                        local_types.get(&cand.label).cloned().or_else(|| {
                            let s = extract_candidate_sig(self, &cand, overlay, false);
                            s.ret_ty_raw.and_then(crate::sig::parse_type_expr)
                        })
                    } else {
                        let s = extract_candidate_sig(self, &cand, overlay, false);
                        s.ret_ty_raw.and_then(crate::sig::parse_type_expr)
                    };
                    if let Some(ref ct) = cand_ty {
                        score += RankingWeights::DEFAULT
                            .expected_type_score(classify_type_expr_compatibility(ct, exp_ty));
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
