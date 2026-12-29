//! Zero-Salsa ephemeral `TokenTree` built directly from `rsym_parser::LexedStr`.
//!
//! Designed strictly for short-lived macro expansion: token trees are built on demand,
//! expanded into Rust source strings, extracted into flat `.ridx` skeleton records,
//! and dropped immediately (zero resident token trees in memory).

use std::fmt;

use rsym_parser::{Edition, LexedStr, SyntaxKind};

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum DelimiterKind {
    Invisible,
    Parenthesis,
    Brace,
    Bracket,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Spacing {
    Alone,
    Joint,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum LitKind {
    Err,
    Byte,
    Char,
    Integer,
    Float,
    Str,
    StrRaw(u8),
    ByteStr,
    ByteStrRaw(u8),
    CStr,
    CStrRaw(u8),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ident {
    pub text: String,
    pub is_raw: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Punct {
    pub char: char,
    pub spacing: Spacing,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Literal {
    /// Raw literal text without outer quotes/prefixes (matches rust-analyzer FlatTree v5).
    pub text: String,
    pub kind: LitKind,
    pub suffix: String,
}

impl Literal {
    /// Parse a Rust literal token slice (from `LexedStr`) into structured `(text, kind, suffix)`.
    pub fn from_source_token(raw: &str, syntax_kind: SyntaxKind) -> Self {
        match syntax_kind {
            SyntaxKind::INT_NUMBER => {
                let (num, suf) = split_num_suffix(raw, false);
                Self {
                    text: num.to_owned(),
                    kind: LitKind::Integer,
                    suffix: suf.to_owned(),
                }
            }
            SyntaxKind::FLOAT_NUMBER => {
                let (num, suf) = split_num_suffix(raw, true);
                Self {
                    text: num.to_owned(),
                    kind: LitKind::Float,
                    suffix: suf.to_owned(),
                }
            }
            SyntaxKind::CHAR => {
                let inner = strip_quotes(raw, "'", "'");
                Self {
                    text: inner.to_owned(),
                    kind: LitKind::Char,
                    suffix: String::new(),
                }
            }
            SyntaxKind::BYTE => {
                let inner = strip_quotes(raw, "b'", "'");
                Self {
                    text: inner.to_owned(),
                    kind: LitKind::Byte,
                    suffix: String::new(),
                }
            }
            SyntaxKind::STRING => {
                if let Some((hashes, inner)) = parse_raw_str(raw, "r") {
                    Self {
                        text: inner.to_owned(),
                        kind: LitKind::StrRaw(hashes),
                        suffix: String::new(),
                    }
                } else {
                    let inner = strip_quotes(raw, "\"", "\"");
                    Self {
                        text: inner.to_owned(),
                        kind: LitKind::Str,
                        suffix: String::new(),
                    }
                }
            }
            SyntaxKind::BYTE_STRING => {
                if let Some((hashes, inner)) = parse_raw_str(raw, "br") {
                    Self {
                        text: inner.to_owned(),
                        kind: LitKind::ByteStrRaw(hashes),
                        suffix: String::new(),
                    }
                } else {
                    let inner = strip_quotes(raw, "b\"", "\"");
                    Self {
                        text: inner.to_owned(),
                        kind: LitKind::ByteStr,
                        suffix: String::new(),
                    }
                }
            }
            SyntaxKind::C_STRING => {
                if let Some((hashes, inner)) = parse_raw_str(raw, "cr") {
                    Self {
                        text: inner.to_owned(),
                        kind: LitKind::CStrRaw(hashes),
                        suffix: String::new(),
                    }
                } else {
                    let inner = strip_quotes(raw, "c\"", "\"");
                    Self {
                        text: inner.to_owned(),
                        kind: LitKind::CStr,
                        suffix: String::new(),
                    }
                }
            }
            _ => Self {
                text: raw.to_owned(),
                kind: LitKind::Err,
                suffix: String::new(),
            },
        }
    }

    /// Parse from a full Rust literal source string (e.g. `FlatTree` v0..v4).
    pub fn from_raw_str(raw: &str) -> Self {
        let lexed = LexedStr::new(Edition::Edition2024, raw);
        for i in 0..lexed.len() {
            let k = lexed.kind(i);
            if !k.is_trivia() {
                return Self::from_source_token(lexed.text(i), k);
            }
        }
        Self {
            text: raw.to_owned(),
            kind: LitKind::Err,
            suffix: String::new(),
        }
    }
}

impl fmt::Display for Literal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.kind {
            LitKind::Byte => write!(f, "b'{}'", self.text)?,
            LitKind::Char => write!(f, "'{}'", self.text)?,
            LitKind::Integer | LitKind::Float | LitKind::Err => write!(f, "{}", self.text)?,
            LitKind::Str => write!(f, "\"{}\"", self.text)?,
            LitKind::ByteStr => write!(f, "b\"{}\"", self.text)?,
            LitKind::CStr => write!(f, "c\"{}\"", self.text)?,
            LitKind::StrRaw(n) => {
                let hashes = "#".repeat(n as usize);
                write!(f, "r{hashes}\"{}\"{hashes}", self.text)?;
            }
            LitKind::ByteStrRaw(n) => {
                let hashes = "#".repeat(n as usize);
                write!(f, "br{hashes}\"{}\"{hashes}", self.text)?;
            }
            LitKind::CStrRaw(n) => {
                let hashes = "#".repeat(n as usize);
                write!(f, "cr{hashes}\"{}\"{hashes}", self.text)?;
            }
        }
        f.write_str(&self.suffix)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Leaf {
    Ident(Ident),
    Punct(Punct),
    Literal(Literal),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Subtree {
    pub delimiter: DelimiterKind,
    pub tokens: Vec<TokenTree>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TokenTree {
    Leaf(Leaf),
    Subtree(Subtree),
}

impl TokenTree {
    pub fn ident(text: impl Into<String>) -> Self {
        Self::Leaf(Leaf::Ident(Ident {
            text: text.into(),
            is_raw: false,
        }))
    }

    pub fn punct(ch: char, spacing: Spacing) -> Self {
        Self::Leaf(Leaf::Punct(Punct { char: ch, spacing }))
    }

    pub fn is_punct(&self, ch: char) -> bool {
        matches!(self, Self::Leaf(Leaf::Punct(p)) if p.char == ch)
    }

    pub fn is_ident(&self, name: &str) -> bool {
        matches!(self, Self::Leaf(Leaf::Ident(id)) if !id.is_raw && id.text == name)
    }

    pub fn as_ident(&self) -> Option<&Ident> {
        match self {
            Self::Leaf(Leaf::Ident(id)) => Some(id),
            _ => None,
        }
    }

    pub fn as_subtree(&self) -> Option<&Subtree> {
        match self {
            Self::Subtree(st) => Some(st),
            _ => None,
        }
    }
}

/// Lex Rust source code into a balanced `Subtree` (`DelimiterKind::Invisible` root).
pub fn parse_tt(src: &str) -> Subtree {
    parse_tt_with_edition(src, Edition::Edition2024)
}

/// Lex Rust source code into a balanced `Subtree` under a specific edition.
pub fn parse_tt_with_edition(src: &str, edition: Edition) -> Subtree {
    let lexed = LexedStr::new(edition, src);
    let mut stack: Vec<(DelimiterKind, Vec<TokenTree>)> = vec![(
        DelimiterKind::Invisible,
        Vec::with_capacity(lexed.len() / 2 + 4),
    )];

    // Pre-collect non-trivia indices so we can accurately compute `Spacing::Joint`.
    let mut non_trivia: Vec<usize> = Vec::with_capacity(lexed.len());
    for i in 0..lexed.len() {
        let kind = lexed.kind(i);
        if !kind.is_trivia()
            && !matches!(
                kind,
                SyntaxKind::EOF | SyntaxKind::SHEBANG | SyntaxKind::FRONTMATTER
            )
        {
            non_trivia.push(i);
        }
    }

    for (pos, &li) in non_trivia.iter().enumerate() {
        let kind = lexed.kind(li);
        let text = lexed.text(li);
        let range = lexed.text_range(li);

        match kind {
            SyntaxKind::L_PAREN => {
                stack.push((DelimiterKind::Parenthesis, Vec::new()));
            }
            SyntaxKind::L_CURLY => {
                stack.push((DelimiterKind::Brace, Vec::new()));
            }
            SyntaxKind::L_BRACK => {
                stack.push((DelimiterKind::Bracket, Vec::new()));
            }
            SyntaxKind::R_PAREN => {
                close_delimiter(&mut stack, DelimiterKind::Parenthesis);
            }
            SyntaxKind::R_CURLY => {
                close_delimiter(&mut stack, DelimiterKind::Brace);
            }
            SyntaxKind::R_BRACK => {
                close_delimiter(&mut stack, DelimiterKind::Bracket);
            }
            SyntaxKind::OUTER_DOC_COMMENT | SyntaxKind::INNER_DOC_COMMENT => {
                // Desugar Rust doc comments (`///...`, `/**...*/`, `//!...`, `/*!...*/`)
                // into `#[doc = "..."]` / `#![doc = "..."]` token trees, matching rustc /
                // proc-macro token streams so `$item:item`, `$(#[$meta:meta])*`, and
                // single-line `tt_to_source` rendering preserve both docs and following items.
                let is_inner = kind == SyntaxKind::INNER_DOC_COMMENT;
                let body = doc_comment_body(text, is_inner);
                let cur = &mut stack.last_mut().unwrap().1;
                cur.push(TokenTree::Leaf(Leaf::Punct(Punct {
                    char: '#',
                    spacing: Spacing::Alone,
                })));
                if is_inner {
                    cur.push(TokenTree::Leaf(Leaf::Punct(Punct {
                        char: '!',
                        spacing: Spacing::Alone,
                    })));
                }
                cur.push(TokenTree::Subtree(Subtree {
                    delimiter: DelimiterKind::Bracket,
                    tokens: vec![
                        TokenTree::ident("doc"),
                        TokenTree::punct('=', Spacing::Alone),
                        TokenTree::Leaf(Leaf::Literal(Literal {
                            text: escape_str_literal(&body),
                            kind: LitKind::Str,
                            suffix: String::new(),
                        })),
                    ],
                }));
            }
            SyntaxKind::LIFETIME_IDENT => {
                // Rust TokenTree represents `'a` as `Punct('\'', Joint)` + `Ident("a")`.
                let cur = &mut stack.last_mut().unwrap().1;
                cur.push(TokenTree::Leaf(Leaf::Punct(Punct {
                    char: '\'',
                    spacing: Spacing::Joint,
                })));
                let name = text.strip_prefix('\'').unwrap_or(text);
                let (is_raw, clean) = if let Some(rest) = name.strip_prefix("r#") {
                    (true, rest)
                } else {
                    (false, name)
                };
                cur.push(TokenTree::Leaf(Leaf::Ident(Ident {
                    text: clean.to_owned(),
                    is_raw,
                })));
            }
            SyntaxKind::INT_NUMBER
            | SyntaxKind::FLOAT_NUMBER
            | SyntaxKind::CHAR
            | SyntaxKind::BYTE
            | SyntaxKind::STRING
            | SyntaxKind::BYTE_STRING
            | SyntaxKind::C_STRING => {
                let lit = Literal::from_source_token(text, kind);
                stack
                    .last_mut()
                    .unwrap()
                    .1
                    .push(TokenTree::Leaf(Leaf::Literal(lit)));
            }
            _ if kind.is_keyword(edition)
                || kind == SyntaxKind::IDENT
                || kind == SyntaxKind::UNDERSCORE =>
            {
                let (is_raw, clean) = if let Some(rest) = text.strip_prefix("r#") {
                    (true, rest)
                } else {
                    (false, text)
                };
                stack
                    .last_mut()
                    .unwrap()
                    .1
                    .push(TokenTree::Leaf(Leaf::Ident(Ident {
                        text: clean.to_owned(),
                        is_raw,
                    })));
            }
            _ => {
                // Punctuation token (usually 1 char from `LexedStr`, handle multi-char defensively).
                let next_is_adjacent_punct = non_trivia.get(pos + 1).is_some_and(|&nli| {
                    let nk = lexed.kind(nli);
                    let nr = lexed.text_range(nli);
                    nr.start == range.end && is_punct_syntax_kind(nk, edition)
                });
                let chars: Vec<char> = text.chars().collect();
                let cur = &mut stack.last_mut().unwrap().1;
                for (ci, &ch) in chars.iter().enumerate() {
                    let is_last = ci + 1 == chars.len();
                    let spacing = if !is_last || next_is_adjacent_punct {
                        Spacing::Joint
                    } else {
                        Spacing::Alone
                    };
                    cur.push(TokenTree::Leaf(Leaf::Punct(Punct { char: ch, spacing })));
                }
            }
        }
    }

    // Close any unclosed delimiters gracefully.
    while stack.len() > 1 {
        let (delim, tokens) = stack.pop().unwrap();
        stack
            .last_mut()
            .unwrap()
            .1
            .push(TokenTree::Subtree(Subtree {
                delimiter: delim,
                tokens,
            }));
    }

    let (delimiter, tokens) = stack.pop().unwrap();
    Subtree { delimiter, tokens }
}

fn close_delimiter(stack: &mut Vec<(DelimiterKind, Vec<TokenTree>)>, expected: DelimiterKind) {
    if stack.len() <= 1 {
        return;
    }
    if stack.last().unwrap().0 == expected {
        let (delim, tokens) = stack.pop().unwrap();
        stack
            .last_mut()
            .unwrap()
            .1
            .push(TokenTree::Subtree(Subtree {
                delimiter: delim,
                tokens,
            }));
    } else if let Some(idx) = stack.iter().rposition(|(d, _)| *d == expected)
        && idx > 0
    {
        while stack.len() > idx {
            let (delim, tokens) = stack.pop().unwrap();
            stack
                .last_mut()
                .unwrap()
                .1
                .push(TokenTree::Subtree(Subtree {
                    delimiter: delim,
                    tokens,
                }));
        }
    }
}

fn is_punct_syntax_kind(kind: SyntaxKind, edition: Edition) -> bool {
    !matches!(
        kind,
        SyntaxKind::IDENT
            | SyntaxKind::UNDERSCORE
            | SyntaxKind::LIFETIME_IDENT
            | SyntaxKind::INT_NUMBER
            | SyntaxKind::FLOAT_NUMBER
            | SyntaxKind::CHAR
            | SyntaxKind::BYTE
            | SyntaxKind::STRING
            | SyntaxKind::BYTE_STRING
            | SyntaxKind::C_STRING
            | SyntaxKind::OUTER_DOC_COMMENT
            | SyntaxKind::INNER_DOC_COMMENT
            | SyntaxKind::SHEBANG
            | SyntaxKind::FRONTMATTER
            | SyntaxKind::L_PAREN
            | SyntaxKind::R_PAREN
            | SyntaxKind::L_CURLY
            | SyntaxKind::R_CURLY
            | SyntaxKind::L_BRACK
            | SyntaxKind::R_BRACK
            | SyntaxKind::EOF
    ) && !kind.is_keyword(edition)
        && !kind.is_trivia()
}

fn doc_comment_body(raw: &str, is_inner: bool) -> String {
    let stripped = if is_inner {
        if let Some(rest) = raw.strip_prefix("//!") {
            rest.strip_suffix('\r').unwrap_or(rest)
        } else if let Some(rest) = raw.strip_prefix("/*!") {
            rest.strip_suffix("*/").unwrap_or(rest)
        } else {
            raw
        }
    } else if let Some(rest) = raw.strip_prefix("///") {
        rest.strip_suffix('\r').unwrap_or(rest)
    } else if let Some(rest) = raw.strip_prefix("/**") {
        rest.strip_suffix("*/").unwrap_or(rest)
    } else {
        raw
    };
    if stripped.contains('\r') {
        stripped.replace("\r\n", "\n").replace('\r', "\n")
    } else {
        stripped.to_owned()
    }
}

fn escape_str_literal(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\0' => out.push_str("\\0"),
            c if c.is_control() => {
                use fmt::Write as _;
                let _ = write!(out, "\\u{{{:x}}}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

/// Render a `Subtree` back into valid Rust source text, preserving joint punctuation & spacing.
pub fn tt_to_source(subtree: &Subtree) -> String {
    let mut out = String::with_capacity(subtree.tokens.len() * 6 + 16);
    write_subtree(subtree, &mut out, false);
    out
}

/// Render a slice of `TokenTree`s back into Rust source text.
pub fn tokens_to_source(tokens: &[TokenTree]) -> String {
    let mut out = String::with_capacity(tokens.len() * 6 + 16);
    write_token_slice(tokens, &mut out);
    out
}

fn write_subtree(st: &Subtree, out: &mut String, emit_delims: bool) {
    if emit_delims {
        match st.delimiter {
            DelimiterKind::Invisible => {}
            DelimiterKind::Parenthesis => out.push('('),
            DelimiterKind::Brace => out.push('{'),
            DelimiterKind::Bracket => out.push('['),
        }
    }
    write_token_slice(&st.tokens, out);
    if emit_delims {
        match st.delimiter {
            DelimiterKind::Invisible => {}
            DelimiterKind::Parenthesis => out.push(')'),
            DelimiterKind::Brace => out.push('}'),
            DelimiterKind::Bracket => out.push(']'),
        }
    }
}

fn write_token_slice(tokens: &[TokenTree], out: &mut String) {
    let mut prev_joint_punct = false;
    let mut prev_was_apostrophe_joint = false;
    let mut prev_was_ident_or_lit = false;

    for (i, tt) in tokens.iter().enumerate() {
        match tt {
            TokenTree::Leaf(Leaf::Ident(id)) => {
                if !out.is_empty()
                    && !prev_was_apostrophe_joint
                    && !prev_joint_punct
                    && (prev_was_ident_or_lit || needs_space_before_ident(out))
                {
                    out.push(' ');
                }
                if id.is_raw {
                    out.push_str("r#");
                }
                out.push_str(&id.text);
                prev_joint_punct = false;
                prev_was_apostrophe_joint = false;
                prev_was_ident_or_lit = true;
            }
            TokenTree::Leaf(Leaf::Literal(lit)) => {
                if !out.is_empty()
                    && !prev_joint_punct
                    && (prev_was_ident_or_lit || needs_space_before_ident(out))
                {
                    out.push(' ');
                }
                use fmt::Write as _;
                let _ = write!(out, "{lit}");
                prev_joint_punct = false;
                prev_was_apostrophe_joint = false;
                prev_was_ident_or_lit = true;
            }
            TokenTree::Leaf(Leaf::Punct(p)) => {
                // Lifetime `'a`: `Punct('\'', Joint)` followed by `Ident` must have no space after `'`.
                let next_is_ident =
                    matches!(tokens.get(i + 1), Some(TokenTree::Leaf(Leaf::Ident(_))));
                let next_is_colon = matches!(
                    tokens.get(i + 1),
                    Some(TokenTree::Leaf(Leaf::Punct(np))) if np.char == ':'
                );
                let trailing_kw = trailing_non_raw_ident(out);
                let needs_leading_colons_space = p.char == ':'
                    && p.spacing == Spacing::Joint
                    && next_is_colon
                    && !prev_joint_punct
                    && (trailing_kw.is_some_and(is_kw_before_global_path)
                        || out.ends_with("->")
                        || out.ends_with("=>")
                        || out.ends_with([':', '=', '+', ',', ';', ')'])
                        || ends_with_impl_or_for_generics(out));
                if !out.is_empty()
                    && !prev_joint_punct
                    && (needs_leading_colons_space
                        || needs_space_before_punct(out, p.char, prev_was_ident_or_lit))
                {
                    out.push(' ');
                }
                out.push(p.char);
                prev_was_apostrophe_joint = p.char == '\'' && next_is_ident;
                prev_joint_punct = p.spacing == Spacing::Joint && !prev_was_apostrophe_joint;
                prev_was_ident_or_lit = false;
            }
            TokenTree::Subtree(st) => {
                if !out.is_empty()
                    && matches!(st.delimiter, DelimiterKind::Brace)
                    && !out.ends_with([' ', '\n', '(', '[', '{'])
                {
                    out.push(' ');
                }
                write_subtree(st, out, true);
                prev_joint_punct = false;
                prev_was_apostrophe_joint = false;
                prev_was_ident_or_lit = matches!(st.delimiter, DelimiterKind::Invisible);
            }
        }
    }
}

fn is_kw_before_global_path(ident: &str) -> bool {
    matches!(
        ident,
        "impl"
            | "use"
            | "dyn"
            | "for"
            | "in"
            | "where"
            | "as"
            | "return"
            | "break"
            | "match"
            | "if"
            | "else"
            | "while"
            | "let"
            | "ref"
            | "mut"
            | "pub"
            | "const"
            | "static"
            | "type"
            | "trait"
            | "move"
            | "async"
            | "unsafe"
            | "extern"
    )
}

fn trailing_non_raw_ident(out: &str) -> Option<&str> {
    let bytes = out.as_bytes();
    let mut i = bytes.len();
    while i > 0 && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_') {
        i -= 1;
    }
    if i == bytes.len() {
        return None;
    }
    // Exclude raw identifiers (`r#type`)
    if i >= 2 && bytes[i - 1] == b'#' && bytes[i - 2] == b'r' {
        return None;
    }
    Some(&out[i..])
}

fn ends_with_impl_or_for_generics(out: &str) -> bool {
    let bytes = out.as_bytes();
    if bytes.last() != Some(&b'>') {
        return false;
    }
    let mut depth = 0i32;
    let mut i = bytes.len();
    while i > 0 {
        i -= 1;
        match bytes[i] {
            b'>' => {
                // Skip `->` / `=>` inside generic bounds (e.g. `impl<F: Fn() -> i32>`)
                if i > 0 && matches!(bytes[i - 1], b'-' | b'=') {
                    continue;
                }
                depth += 1;
            }
            b'<' => {
                depth -= 1;
                if depth == 0 {
                    let before = out[..i].trim_end();
                    return matches!(trailing_non_raw_ident(before), Some("impl" | "for"));
                }
            }
            _ => {}
        }
    }
    false
}

fn needs_space_before_ident(out: &str) -> bool {
    let Some(last) = out.chars().last() else {
        return false;
    };
    !matches!(
        last,
        ' ' | '\n'
            | '('
            | '['
            | '{'
            | '<'
            | ':'
            | '.'
            | '&'
            | '*'
            | '!'
            | '@'
            | '#'
            | '$'
            | '~'
            | '\''
    )
}

fn needs_space_before_punct(out: &str, ch: char, prev_was_ident_or_lit: bool) -> bool {
    let Some(last) = out.chars().last() else {
        return false;
    };
    if matches!(last, ' ' | '\n' | '(' | '[' | '{' | '<') {
        return false;
    }
    // Avoid accidentally gluing two punctuation characters when the previous punct was Alone
    // (e.g. `> >` in generics, `: :` in `T: ::core`, `. .`, `- >`, `= >`).
    if !prev_was_ident_or_lit
        && ((last == ch && matches!(ch, '>' | '<' | ':' | '.' | '=' | '&' | '|' | '-' | '+'))
            || (ch == '>' && matches!(last, '-' | '='))
            || (ch == '='
                && matches!(
                    last,
                    '!' | '<' | '>' | '+' | '-' | '*' | '/' | '%' | '^' | '&' | '|'
                )))
    {
        return true;
    }
    if matches!(ch, ',' | ';' | '.' | ':' | '?' | '!' | ')') {
        return false;
    }
    if ch == '\'' && (prev_was_ident_or_lit || matches!(last, '+' | ':' | ',')) {
        return true;
    }
    if ch == '-' && last == ')' {
        return true;
    }
    matches!(ch, '=' | '+' | '-' | '*' | '/' | '%' | '^' | '|' | '&') && prev_was_ident_or_lit
}

fn strip_quotes<'a>(raw: &'a str, prefix: &str, suffix: &str) -> &'a str {
    let s = raw.strip_prefix(prefix).unwrap_or(raw);
    s.strip_suffix(suffix).unwrap_or(s)
}

fn parse_raw_str<'a>(raw: &'a str, prefix: &str) -> Option<(u8, &'a str)> {
    rsym_parser::strip_raw_string_literal(raw, prefix)
}

fn split_num_suffix(raw: &str, is_float: bool) -> (&str, &str) {
    let bytes = raw.as_bytes();
    if raw.starts_with("0x") || raw.starts_with("0X") {
        for (i, &b) in bytes.iter().enumerate().skip(2) {
            if b.is_ascii_alphabetic() && !matches!(b, b'a'..=b'f' | b'A'..=b'F') {
                return raw.split_at(i);
            }
        }
        return (raw, "");
    }
    if raw.starts_with("0b")
        || raw.starts_with("0B")
        || raw.starts_with("0o")
        || raw.starts_with("0O")
    {
        for (i, &b) in bytes.iter().enumerate().skip(2) {
            if b.is_ascii_alphabetic() {
                return raw.split_at(i);
            }
        }
        return (raw, "");
    }
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if is_float && (b == b'e' || b == b'E') {
            i += 1;
            if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
                i += 1;
            }
            continue;
        }
        if b.is_ascii_alphabetic() {
            return raw.split_at(i);
        }
        i += 1;
    }
    (raw, "")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_tt_handles_truncated_multibyte_raw_string_without_panicking() {
        assert_eq!(parse_raw_str("r#\"中", "r"), None);
        assert_eq!(parse_raw_str("br#\"中", "br"), None);
        assert_eq!(parse_raw_str("cr#\"中", "cr"), None);
        let _ = parse_tt("r#\"中");
        let _ = parse_tt("br#\"中");
    }
}
