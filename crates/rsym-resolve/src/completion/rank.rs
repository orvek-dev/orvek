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
