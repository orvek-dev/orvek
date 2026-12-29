//! Shared zero-allocation Rust lexical text-scanning primitives:
//! - Nested block comments (`/* /* */ */`), line comments (`// ...`), quoted strings (`"..."`),
//!   raw strings (`r"..."`, `r#"..."#`, `br#"..."#`, `cr#"..."#`), and char literals (`'a'`, `'\''`)
//!   without confusing lifetimes (`'a`) or raw identifiers (`r#type`).
//! - Top-level byte splitters and delimiter matchers preserving exact angle/arrow/quote semantics.

use rsym_parser::SyntaxKind;

/// Skip a Rust line comment `// ...` starting at `i` (stopping at `\n` or `bytes.len()`).
#[inline]
pub(crate) fn skip_line_comment(bytes: &[u8], i: usize) -> Option<usize> {
    if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
        let mut j = i + 2;
        while j < bytes.len() && bytes[j] != b'\n' {
            j += 1;
        }
        Some(j)
    } else {
        None
    }
}

/// Skip a nested Rust block comment `/* ... */` starting at `i`.
/// Returns `Some((next_pos, closed))` where `closed` is `true` iff every nested `/*` matched a `*/`.
#[inline]
pub(crate) fn skip_block_comment(bytes: &[u8], i: usize) -> Option<(usize, bool)> {
    let len = bytes.len();
    if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'*' {
        let mut j = i + 2;
        let mut depth = 1usize;
        while j + 1 < len && depth > 0 {
            if bytes[j] == b'/' && bytes[j + 1] == b'*' {
                depth += 1;
                j += 2;
            } else if bytes[j] == b'*' && bytes[j + 1] == b'/' {
                depth -= 1;
                j += 2;
            } else {
                j += 1;
            }
        }
        if depth > 0 {
            Some((len, false))
        } else {
            Some((j, true))
        }
    } else {
        None
    }
}

/// Skip a Rust line or nested block comment starting at `i`.
#[inline]
pub(crate) fn skip_rust_comment(bytes: &[u8], i: usize) -> Option<usize> {
    if let Some(next) = skip_line_comment(bytes, i) {
        return Some(next);
    }
    if let Some((next, _)) = skip_block_comment(bytes, i) {
        return Some(next);
    }
    None
}

/// Skip a double-quoted string literal `"..."` (with `\` escapes) starting at `i`.
#[inline]
pub(crate) fn skip_quoted_string(bytes: &[u8], i: usize) -> Option<usize> {
    let len = bytes.len();
    if bytes.get(i) != Some(&b'"') {
        return None;
    }
    let mut j = i + 1;
    while j < len {
        if bytes[j] == b'\\' {
            j = (j + 2).min(len);
        } else if bytes[j] == b'"' {
            return Some(j + 1);
        } else {
            j += 1;
        }
    }
    Some(len)
}

#[inline]
fn is_ident_continue_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b >= 0x80
}

/// Skip a Rust raw string literal (`r"..."`, `r#"..."#`, `br#"..."#`, `cr#"..."#`) starting at `i`.
/// Returns `None` for identifiers such as `r#type` or `raw_str`.
#[inline]
pub(crate) fn skip_raw_string(bytes: &[u8], i: usize) -> Option<usize> {
    let len = bytes.len();
    let &b = bytes.get(i)?;
    let r_pos = if b == b'r' {
        i
    } else if matches!(b, b'b' | b'c') && bytes.get(i + 1) == Some(&b'r') {
        i + 1
    } else {
        return None;
    };
    if i > 0 && is_ident_continue_byte(bytes[i - 1]) {
        return None;
    }
    let mut j = r_pos + 1;
    let mut hashes = 0usize;
    while j < len && bytes[j] == b'#' {
        hashes += 1;
        j += 1;
    }
    if j >= len || bytes[j] != b'"' {
        return None;
    }
    j += 1;
    while j < len {
        if bytes[j] == b'"' {
            let mut h = 0usize;
            while h < hashes && j + 1 + h < len && bytes[j + 1 + h] == b'#' {
                h += 1;
            }
            if h == hashes {
                return Some(j + 1 + hashes);
            }
        }
        j += 1;
    }
    Some(len)
}

/// Skip a Rust character or byte-character literal (`'a'`, `'\''`, `'\u{1F600}'`, `b'x'`)
/// starting at `i`, returning `None` for lifetimes (`'a`, `'static`, `'_`).
#[inline]
pub(crate) fn skip_char_literal(bytes: &[u8], i: usize) -> Option<usize> {
    let len = bytes.len();
    let &b = bytes.get(i)?;
    let q = if b == b'\'' {
        i
    } else if b == b'b'
        && bytes.get(i + 1) == Some(&b'\'')
        && (i == 0 || !is_ident_continue_byte(bytes[i - 1]))
    {
        i + 1
    } else {
        return None;
    };
    let next = *bytes.get(q + 1)?;
    if next == b'\'' || next == b'\n' || next == b'\r' {
        return None;
    }
    if next == b'\\' {
        // Escaped char literal: `\'`, `\"`, `\\`, `\n`, `\x7f`, `\u{...}` (bounded scan).
        let max_end = (q + 14).min(len);
        let mut j = q + 2;
        if j < max_end {
            j += 1;
        }
        while j < max_end {
            if bytes[j] == b'\'' {
                return Some(j + 1);
            }
            if matches!(bytes[j], b'\n' | b'\r') {
                return None;
            }
            j += 1;
        }
        return None;
    }
    // Single UTF-8 scalar followed immediately by closing `'`.
    let char_len = if next < 0x80 {
        1
    } else if next & 0xE0 == 0xC0 {
        2
    } else if next & 0xF0 == 0xE0 {
        3
    } else if next & 0xF8 == 0xF0 {
        4
    } else {
        return None;
    };
    if bytes.get(q + 1 + char_len) == Some(&b'\'') {
        Some(q + 2 + char_len)
    } else {
        None
    }
}

/// Skip a Rust comment (`//`, nested `/* */`), raw string (`r#"..."#`, `br#"..."#`, `cr#"..."#`),
/// double-quoted string (`"..."`), or char/byte-char literal (`'a'`, `'\''`, `b'x'`) at `i`.
#[inline]
pub(crate) fn skip_rust_comment_or_string(bytes: &[u8], i: usize) -> Option<usize> {
    skip_rust_comment(bytes, i)
        .or_else(|| skip_raw_string(bytes, i))
        .or_else(|| skip_quoted_string(bytes, i))
        .or_else(|| skip_char_literal(bytes, i))
}

/// Same as [`skip_rust_comment_or_string`] without touching single quotes `'`.
#[inline]
pub(crate) fn skip_rust_comment_or_string_no_char(bytes: &[u8], i: usize) -> Option<usize> {
    skip_rust_comment(bytes, i)
        .or_else(|| skip_raw_string(bytes, i))
        .or_else(|| skip_quoted_string(bytes, i))
}

/// Options controlling top-level byte splitting/searching over Rust syntax fragments.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct TopLevelScanOpts {
    /// Track `<` / `>` nesting depth in addition to `()` / `[]` / `{}`.
    pub track_angles: bool,
    /// Ignore `>` in `->` arrows when `track_angles` is enabled.
    pub skip_arrows: bool,
    /// Ignore delimiters inside `"..."` string literals.
    pub track_quotes: bool,
    /// Trim each yielded slice and drop empty slices.
    pub trim_non_empty: bool,
    /// When `trim_non_empty` is `false`, omit a trailing empty slice after a trailing separator
    /// (i.e. `start < s.len()` instead of `start <= s.len()`).
    pub omit_empty_tail: bool,
    /// When `trim_non_empty` is `false`, only push the final tail if `!tail.trim().is_empty()`.
    pub omit_blank_tail: bool,
}

/// Find the byte index of the first top-level occurrence of `needle` in `s`.
pub(crate) fn find_top_level_byte(s: &str, needle: u8, opts: TopLevelScanOpts) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut d_angle = 0i32;
    let mut d_paren = 0i32;
    let mut d_brack = 0i32;
    let mut d_brace = 0i32;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if opts.track_quotes
            && b == b'"'
            && let Some(next) = skip_quoted_string(bytes, i)
        {
            i = next;
            continue;
        }
        if opts.skip_arrows && b == b'-' && bytes.get(i + 1) == Some(&b'>') {
            i += 2;
            continue;
        }
        if b == needle && d_angle == 0 && d_paren == 0 && d_brack == 0 && d_brace == 0 {
            return Some(i);
        }
        match b {
            b'<' if opts.track_angles => d_angle += 1,
            b'>' if opts.track_angles => d_angle = (d_angle - 1).max(0),
            b'(' => d_paren += 1,
            b')' => d_paren = (d_paren - 1).max(0),
            b'[' => d_brack += 1,
            b']' => d_brack = (d_brack - 1).max(0),
            b'{' => d_brace += 1,
            b'}' => d_brace = (d_brace - 1).max(0),
            _ => {}
        }
        i += 1;
    }
    None
}

/// Split `s` on top-level occurrences of `sep` according to `opts`.
pub(crate) fn split_top_level_byte(s: &str, sep: u8, opts: TopLevelScanOpts) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes = s.as_bytes();
    let mut d_angle = 0i32;
    let mut d_paren = 0i32;
    let mut d_brack = 0i32;
    let mut d_brace = 0i32;
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if opts.track_quotes
            && b == b'"'
            && let Some(next) = skip_quoted_string(bytes, i)
        {
            i = next;
            continue;
        }
        if opts.skip_arrows && b == b'-' && bytes.get(i + 1) == Some(&b'>') {
            i += 2;
            continue;
        }
        if b == sep && d_angle == 0 && d_paren == 0 && d_brack == 0 && d_brace == 0 {
            let piece = &s[start..i];
            if opts.trim_non_empty {
                let t = piece.trim();
                if !t.is_empty() {
                    out.push(t);
                }
            } else {
                out.push(piece);
            }
            start = i + 1;
            i += 1;
            continue;
        }
        match b {
            b'<' if opts.track_angles => d_angle += 1,
            b'>' if opts.track_angles => d_angle = (d_angle - 1).max(0),
            b'(' => d_paren += 1,
            b')' => d_paren = (d_paren - 1).max(0),
            b'[' => d_brack += 1,
            b']' => d_brack = (d_brack - 1).max(0),
            b'{' => d_brace += 1,
            b'}' => d_brace = (d_brace - 1).max(0),
            _ => {}
        }
        i += 1;
    }
    if opts.trim_non_empty {
        let tail = s[start..].trim();
        if !tail.is_empty() {
            out.push(tail);
        }
    } else if opts.omit_blank_tail {
        let tail = &s[start..];
        if !tail.trim().is_empty() {
            out.push(tail);
        }
    } else if !opts.omit_empty_tail || start < s.len() {
        out.push(&s[start..]);
    }
    out
}

/// Find the byte index of the matching `close_b` for `open_b` at `open_pos`.
pub(crate) fn find_matching_delim_byte(
    bytes: &[u8],
    open_pos: usize,
    open_b: u8,
    close_b: u8,
    skip_arrows: bool,
    track_quotes: bool,
    max_scan: usize,
) -> Option<usize> {
    if bytes.get(open_pos) != Some(&open_b) {
        return None;
    }
    let limit = open_pos.saturating_add(max_scan).min(bytes.len());
    let mut i = open_pos + 1;
    let mut depth = 1i32;
    while i < limit && depth > 0 {
        let b = bytes[i];
        if track_quotes && let Some(next) = skip_rust_comment_or_string(&bytes[..limit], i) {
            i = next;
            continue;
        }
        if skip_arrows && b == b'-' && i + 1 < limit && bytes[i + 1] == b'>' {
            i += 2;
            continue;
        }
        if b == open_b {
            depth += 1;
        } else if b == close_b {
            depth -= 1;
            if depth == 0 {
                return Some(i);
            }
        }
        i += 1;
    }
    None
}

/// Find the index of the matching closing token (`close_k`) for `open_k` at `open_idx`.
pub(crate) fn find_matching_tok_idx<T>(
    toks: &[T],
    open_idx: usize,
    kind_of: impl Fn(&T) -> SyntaxKind,
    open_k: SyntaxKind,
    close_k: SyntaxKind,
) -> Option<usize> {
    let mut depth = 0i32;
    for (i, t) in toks.iter().enumerate().skip(open_idx) {
        let k = kind_of(t);
        if k == open_k {
            depth += 1;
        } else if k == close_k {
            depth -= 1;
            if depth == 0 {
                return Some(i);
            }
        }
    }
    None
}

/// Find the index of the matching `)`/`]`/`}` token for a bracket token at `open_idx`.
pub(crate) fn find_matching_bracket_tok_idx<T>(
    toks: &[T],
    open_idx: usize,
    kind_of: impl Fn(&T) -> SyntaxKind,
) -> Option<usize> {
    let open_k = kind_of(toks.get(open_idx)?);
    let close_k = match open_k {
        SyntaxKind::L_PAREN => SyntaxKind::R_PAREN,
        SyntaxKind::L_BRACK => SyntaxKind::R_BRACK,
        SyntaxKind::L_CURLY => SyntaxKind::R_CURLY,
        _ => return None,
    };
    find_matching_tok_idx(toks, open_idx, kind_of, open_k, close_k)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skips_nested_comments_raw_strings_and_chars_not_lifetimes() {
        let b = b"/* outer /* inner */ still */x";
        assert_eq!(skip_block_comment(b, 0), Some((b.len() - 1, true)));
        let unclosed = b"/* outer /* inner */";
        assert_eq!(
            skip_block_comment(unclosed, 0),
            Some((unclosed.len(), false))
        );

        let raw = br##"r#"foo " bar"#" + 1"##;
        assert_eq!(skip_raw_string(raw, 0), Some(14));
        let raw_ident = b"r#type";
        assert_eq!(skip_raw_string(raw_ident, 0), None);
        let ident_r = b"foo_r\"x\"";
        assert_eq!(skip_raw_string(ident_r, 4), None);
        let br = br##"br#"a"#"x"##;
        assert_eq!(skip_raw_string(br, 0), Some(7));

        assert_eq!(skip_char_literal(b"'a'x", 0), Some(3));
        assert_eq!(skip_char_literal(b"'\\''x", 0), Some(4));
        assert_eq!(skip_char_literal("'\u{1F600}'x".as_bytes(), 0), Some(6));
        assert_eq!(skip_char_literal(b"'\\u{1F600}'x", 0), Some(11));
        assert_eq!(skip_char_literal(b"b'x'y", 0), Some(4));
        assert_eq!(skip_char_literal(b"'a + 'b", 0), None);
        assert_eq!(skip_char_literal(b"'static", 0), None);
    }

    #[test]
    fn top_level_split_and_match_preserve_arrows_and_quotes() {
        let args = "Fn(i32) -> Result<u8, ()>, Box<dyn Trait<Item = (A, B)>>";
        let parts = split_top_level_byte(
            args,
            b',',
            TopLevelScanOpts {
                track_angles: true,
                skip_arrows: true,
                trim_non_empty: true,
                ..Default::default()
            },
        );
        assert_eq!(
            parts,
            vec!["Fn(i32) -> Result<u8, ()>", "Box<dyn Trait<Item = (A, B)>>"]
        );

        let attr = r#"feature = "a,b", cfg(all(unix, not(windows)))"#;
        let attr_parts = split_top_level_byte(
            attr,
            b',',
            TopLevelScanOpts {
                track_quotes: true,
                trim_non_empty: true,
                ..Default::default()
            },
        );
        assert_eq!(
            attr_parts,
            vec![r#"feature = "a,b""#, "cfg(all(unix, not(windows)))"]
        );

        let generic = "<Fn(i32) -> u8, Vec<u32>>";
        assert_eq!(
            find_matching_delim_byte(generic.as_bytes(), 0, b'<', b'>', true, false, usize::MAX),
            Some(generic.len() - 1)
        );
    }

    #[test]
    fn handles_malformed_raw_strings_unclosed_comments_and_nested_arrows() {
        let unterm_raw = br####"r###"unterminated raw string"####;
        assert_eq!(skip_raw_string(unterm_raw, 0), Some(unterm_raw.len()));
        assert_eq!(
            skip_rust_comment_or_string(unterm_raw, 0),
            Some(unterm_raw.len())
        );

        let cr = br##"cr#"cstr"#"z"##;
        assert_eq!(skip_raw_string(cr, 0), Some(10));

        let slash_star_slash = b"/*/";
        assert_eq!(skip_block_comment(slash_star_slash, 0), Some((3, false)));

        let unterm_esc = br#""trailing\"#;
        assert_eq!(skip_quoted_string(unterm_esc, 0), Some(unterm_esc.len()));

        let nested = "<Fn(i32) -> Result<(u8, u16), ()>, Box<dyn Fn() -> i32>>";
        assert_eq!(
            find_matching_delim_byte(nested.as_bytes(), 0, b'<', b'>', true, false, usize::MAX),
            Some(nested.len() - 1)
        );
    }
}
