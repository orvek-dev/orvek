//! Standalone event-based Rust parser adapted from `rust-analyzer`'s parser crate.
//!
//! `rsym-parser` tokenizes source text via `ra_ap_rustc_lexer` ([`LexedStr`]), feeds compact
//! token streams through [`Input`], and emits flat parse events into [`Output`] without
//! constructing a resident syntax tree.
//!
//! The [`Parser`] cursor drives the grammar rules in `grammar` using reusable thread-local
//! scratch buffers (reclaimable via [`release_thread_scratch`]). Two parsing modes are supported:
//!
//! - [`ParseMode::Full`]: full Rust syntax parse including function and initializer bodies.
//! - [`ParseMode::SkeletonOnly`]: skips braced function bodies and const/static initializers in
//!   O(N) token time, emitting compact [`Step::FnBodySkipped`] records with nested-item detection.
//!
//! [`Parser`]: crate::parser::Parser

#![allow(rustdoc::private_intra_doc_links)]
#![allow(dead_code)]

extern crate ra_ap_rustc_lexer as rustc_lexer;

pub mod edition;
mod event;
mod frontmatter;
mod grammar;
mod input;
mod lexed_str;
mod output;
mod parser;
mod shortcuts;
mod syntax_kind;
mod token_set;

use std::cell::RefCell;

pub use T_ as T;

pub(crate) use token_set::TokenSet;

pub use crate::edition::Edition;

pub use crate::{
    input::Input,
    lexed_str::LexedStr,
    output::{Output, Step},
    shortcuts::StrStep,
    syntax_kind::SyntaxKind,
};

/// True if `c` is whitespace in Rust source (Unicode Pattern_White_Space as in the language reference).
///
/// See <https://doc.rust-lang.org/reference/whitespace.html>.
pub fn is_rust_whitespace(c: char) -> bool {
    frontmatter::is_whitespace(c)
}

/// Return the byte length of the Rust identifier (including optional `r#` raw prefix and full
/// Unicode XID characters) starting at byte 0 of `text`, or `0` if `text` does not start with
/// an identifier token. Runs in O(token_len) with zero allocations.
pub fn leading_ident_len(text: &str) -> usize {
    let Some(tok) = rustc_lexer::tokenize(text, rustc_lexer::FrontmatterAllowed::No).next() else {
        return 0;
    };
    match tok.kind {
        rustc_lexer::TokenKind::Ident
        | rustc_lexer::TokenKind::RawIdent
        | rustc_lexer::TokenKind::InvalidIdent => tok.len as usize,
        _ => 0,
    }
}

/// True if `c` is a valid Rust identifier start character (`_` or Unicode XID_Start).
#[inline]
pub fn is_ident_start(c: char) -> bool {
    c == '_' || rustc_lexer::is_id_start(c)
}

/// True if `c` is a valid Rust identifier continuation character (Unicode XID_Continue).
#[inline]
pub fn is_ident_continue(c: char) -> bool {
    rustc_lexer::is_id_continue(c)
}

/// True if `name` is a single valid Rust identifier token (including raw identifiers like `r#type`,
/// excluding keywords, `_`, whitespace, and invalid Unicode chars like `a²`) under the given edition.
pub fn is_valid_rust_ident(edition: Edition, name: &str) -> bool {
    if name.is_empty() || name == "_" || name == "r#_" {
        return false;
    }
    matches!(
        LexedStr::single_token(edition, name),
        Some((SyntaxKind::IDENT, None))
    )
}

/// Parse a raw string / byte-string / C-string literal with the given prefix (`"r"`, `"br"`,
/// `"cr"`), verifying the opening quote, UTF-8 char boundaries, and exact closing `"###` marker.
/// Returns `(hash_count.min(255), inner_body)` without panicking on truncated/malformed input.
pub fn strip_raw_string_literal<'a>(raw_lit: &'a str, prefix: &str) -> Option<(u8, &'a str)> {
    let rest = raw_lit.strip_prefix(prefix)?;
    let hashes = rest.bytes().take_while(|&b| b == b'#').count();
    let after_open = rest.get(hashes..)?.strip_prefix('"')?;
    let suffix_len = 1usize.checked_add(hashes)?;
    let split_at = after_open.len().checked_sub(suffix_len)?;
    let tail = after_open.get(split_at..)?;
    if !tail.starts_with('"') || !tail.as_bytes()[1..].iter().all(|&b| b == b'#') {
        return None;
    }
    let inner = after_open.get(..split_at)?;
    Some((hashes.min(255) as u8, inner))
}

/// Unescape a Rust normal (`"..."`) or raw (`r#"..."#`) string literal token into its runtime
/// `String` value using `rustc_literal_escaper`. Returns `None` on malformed or non-string tokens.
pub fn unescape_rust_string_literal(raw_lit: &str) -> Option<String> {
    if let Some(rest) = raw_lit.strip_prefix('"') {
        let inner = rest.strip_suffix('"')?;
        let mut out = String::with_capacity(inner.len());
        let mut fatal = false;
        rustc_literal_escaper::unescape_str(inner, |_, res| match res {
            Ok(ch) => out.push(ch),
            Err(err) => {
                if err.is_fatal() {
                    fatal = true;
                }
            }
        });
        return (!fatal).then_some(out);
    }
    strip_raw_string_literal(raw_lit, "r").map(|(_, inner)| inner.to_owned())
}

/// Parse the whole of the input as a given syntactic construct.
///
/// This covers two main use-cases:
///
///   * Parsing a Rust file.
///   * Parsing a result of macro expansion.
///
/// That is, for something like
///
/// ```ignore
/// quick_check! {
///    fn prop() {}
/// }
/// ```
///
/// the input to the macro will be parsed with [`PrefixEntryPoint::Item`], and
/// the result will be [`TopEntryPoint::MacroItems`].
///
/// [`TopEntryPoint::parse`] makes a guarantee that
///   * all input is consumed
///   * the result is a valid tree (there's one root node)
#[derive(Debug)]
pub enum TopEntryPoint {
    SourceFile,
    MacroStmts,
    MacroItems,
    Pattern,
    Type,
    Expr,
    /// Edge case -- macros generally don't expand to attributes, with the
    /// exception of `cfg_attr` which does!
    MetaItem,
}

#[derive(Default)]
struct ParserScratch {
    events: Vec<event::Event>,
    forward_parents: Vec<SyntaxKind>,
}

impl ParserScratch {
    fn reset_and_cap(&mut self) {
        self.events.clear();
        self.forward_parents.clear();
        // Keep TLS memory bounded (<= 512 KiB/thread) after parsing unusually large files while
        // avoiding per-parse reallocation churn across mimalloc size classes on normal 50–100 KiB
        // Rust source files. Idle purge still drops TLS buffers completely via
        // `release_thread_scratch()`.
        const MAX_EVENTS_CAP: usize = 65_536;
        if self.events.capacity() > MAX_EVENTS_CAP {
            self.events = Vec::new();
        }
        if self.forward_parents.capacity() > 256 {
            self.forward_parents = Vec::new();
        }
    }
}

thread_local! {
    static PARSER_SCRATCH: RefCell<ParserScratch> = RefCell::new(ParserScratch::default());
}

/// Immediately release this thread's reusable parser scratch buffers back to the allocator.
pub fn release_thread_scratch() {
    PARSER_SCRATCH.with(|cell| {
        if let Ok(mut scratch) = cell.try_borrow_mut() {
            scratch.events = Vec::new();
            scratch.forward_parents = Vec::new();
        }
    });
}

/// Parsing mode for `rsym-parser`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ParseMode {
    /// Full Rust parse (including function bodies and const/static initializers).
    #[default]
    Full,
    /// Skeleton-only parse: skips `{ ... }` bodies of functions and braced const/static
    /// initializers in O(N) token time, emitting a compact `Step::FnBodySkipped` step
    /// with nested-item detection (`has_nested_items`).
    SkeletonOnly,
}

fn run_parser(
    input: &Input,
    entry_point: fn(&'_ mut parser::Parser<'_>),
    mode: ParseMode,
) -> Output {
    PARSER_SCRATCH.with(|cell| {
        if let Ok(mut scratch) = cell.try_borrow_mut() {
            let mut events = std::mem::take(&mut scratch.events);
            let mut forward_parents = std::mem::take(&mut scratch.forward_parents);
            events.clear();
            forward_parents.clear();
            let mut p = parser::Parser::with_events(input, events, mode);
            entry_point(&mut p);
            let (mut events, errors) = p.finish();
            let res = event::process(&mut events, errors, &mut forward_parents);
            scratch.events = events;
            scratch.forward_parents = forward_parents;
            scratch.reset_and_cap();
            res
        } else {
            let mut p = parser::Parser::new(input, mode);
            entry_point(&mut p);
            let (mut events, errors) = p.finish();
            let mut forward_parents = Vec::new();
            event::process(&mut events, errors, &mut forward_parents)
        }
    })
}

impl TopEntryPoint {
    pub fn parse(&self, input: &Input) -> Output {
        self.parse_with_mode(input, ParseMode::Full)
    }

    pub fn parse_skeleton(&self, input: &Input) -> Output {
        self.parse_with_mode(input, ParseMode::SkeletonOnly)
    }

    /// Parse `input` in `ParseMode::Full` solely to detect syntax errors.
    ///
    /// When the parse succeeds with zero errors (the common case for valid Rust files), skips
    /// `event::process` and `Output` event-buffer allocation entirely, returning `None`.
    pub fn parse_if_errors(&self, input: &Input) -> Option<Output> {
        let entry_point: fn(&'_ mut parser::Parser<'_>) = match self {
            TopEntryPoint::SourceFile => grammar::entry::top::source_file,
            TopEntryPoint::MacroStmts => grammar::entry::top::macro_stmts,
            TopEntryPoint::MacroItems => grammar::entry::top::macro_items,
            TopEntryPoint::Pattern => grammar::entry::top::pattern,
            TopEntryPoint::Type => grammar::entry::top::type_,
            TopEntryPoint::Expr => grammar::entry::top::expr,
            TopEntryPoint::MetaItem => grammar::entry::top::meta_item,
        };
        PARSER_SCRATCH.with(|cell| {
            if let Ok(mut scratch) = cell.try_borrow_mut() {
                let mut events = std::mem::take(&mut scratch.events);
                let mut forward_parents = std::mem::take(&mut scratch.forward_parents);
                events.clear();
                forward_parents.clear();
                let mut p = parser::Parser::with_events(input, events, ParseMode::Full);
                entry_point(&mut p);
                let (mut events, errors) = p.finish();
                let res = if errors.is_empty() {
                    None
                } else {
                    Some(event::process(&mut events, errors, &mut forward_parents))
                };
                scratch.events = events;
                scratch.forward_parents = forward_parents;
                scratch.reset_and_cap();
                res
            } else {
                let mut p = parser::Parser::new(input, ParseMode::Full);
                entry_point(&mut p);
                let (mut events, errors) = p.finish();
                if errors.is_empty() {
                    None
                } else {
                    let mut forward_parents = Vec::new();
                    Some(event::process(&mut events, errors, &mut forward_parents))
                }
            }
        })
    }

    pub fn parse_with_mode(&self, input: &Input, mode: ParseMode) -> Output {
        let entry_point: fn(&'_ mut parser::Parser<'_>) = match self {
            TopEntryPoint::SourceFile => grammar::entry::top::source_file,
            TopEntryPoint::MacroStmts => grammar::entry::top::macro_stmts,
            TopEntryPoint::MacroItems => grammar::entry::top::macro_items,
            TopEntryPoint::Pattern => grammar::entry::top::pattern,
            TopEntryPoint::Type => grammar::entry::top::type_,
            TopEntryPoint::Expr => grammar::entry::top::expr,
            TopEntryPoint::MetaItem => grammar::entry::top::meta_item,
        };
        let res = run_parser(input, entry_point, mode);

        if cfg!(debug_assertions) {
            let mut depth = 0;
            let mut first = true;
            for step in res.iter() {
                assert!(depth > 0 || first);
                first = false;
                match step {
                    Step::Enter { .. } => depth += 1,
                    Step::Exit => depth -= 1,
                    Step::FloatSplit {
                        ends_in_dot: has_pseudo_dot,
                    } => depth -= 1 + !has_pseudo_dot as usize,
                    Step::Token { .. } | Step::Error { .. } | Step::FnBodySkipped { .. } => (),
                }
            }
            assert!(!first, "no tree at all");
            assert_eq!(depth, 0, "unbalanced tree");
        }

        res
    }
}

/// Parse a prefix of the input as a given syntactic construct.
///
/// This is used by macro-by-example parser to implement things like `$i:item`
/// and the naming of variants follows the naming of macro fragments.
///
/// Note that this is generally non-optional -- the result is intentionally not
/// `Option<Output>`. The way MBE work, by the time we *try* to parse `$e:expr`
/// we already commit to expression. In other words, this API by design can't be
/// used to implement "rollback and try another alternative" logic.
#[derive(Debug)]
pub enum PrefixEntryPoint {
    Vis,
    Block,
    Stmt,
    Pat,
    PatTop,
    Ty,
    Expr,
    Path,
    Item,
    MetaItem,
}

impl PrefixEntryPoint {
    pub fn parse(&self, input: &Input) -> Output {
        let entry_point: fn(&'_ mut parser::Parser<'_>) = match self {
            PrefixEntryPoint::Vis => grammar::entry::prefix::vis,
            PrefixEntryPoint::Block => grammar::entry::prefix::block,
            PrefixEntryPoint::Stmt => grammar::entry::prefix::stmt,
            PrefixEntryPoint::Pat => grammar::entry::prefix::pat,
            PrefixEntryPoint::PatTop => grammar::entry::prefix::pat_top,
            PrefixEntryPoint::Ty => grammar::entry::prefix::ty,
            PrefixEntryPoint::Expr => grammar::entry::prefix::expr,
            PrefixEntryPoint::Path => grammar::entry::prefix::path,
            PrefixEntryPoint::Item => grammar::entry::prefix::item,
            PrefixEntryPoint::MetaItem => grammar::entry::prefix::meta_item,
        };
        run_parser(input, entry_point, ParseMode::Full)
    }
}

/// A parsing function for a specific braced-block.
pub struct Reparser(fn(&mut parser::Parser<'_>));

impl Reparser {
    /// If the node is a braced block, return the corresponding `Reparser`.
    pub fn for_node(
        node: SyntaxKind,
        first_child: Option<SyntaxKind>,
        parent: Option<SyntaxKind>,
    ) -> Option<Reparser> {
        grammar::reparser(node, first_child, parent).map(Reparser)
    }

    /// Re-parse given tokens using this `Reparser`.
    ///
    /// Tokens must start with `{`, end with `}` and form a valid brace
    /// sequence.
    pub fn parse(self, tokens: &Input) -> Output {
        let Reparser(r) = self;
        run_parser(tokens, r, ParseMode::Full)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn count_consumed(output: &Output) -> (usize, Vec<(u32, bool)>) {
        let mut consumed = 0usize;
        let mut skipped = Vec::new();
        for step in output.iter() {
            match step {
                Step::Token { n_input_tokens, .. } => consumed += n_input_tokens as usize,
                Step::FloatSplit { .. } => consumed += 1,
                Step::FnBodySkipped {
                    n_input_tokens,
                    has_nested_items,
                } => {
                    consumed += n_input_tokens as usize;
                    skipped.push((n_input_tokens, has_nested_items));
                }
                Step::Enter { .. } | Step::Exit | Step::Error { .. } => {}
            }
        }
        (consumed, skipped)
    }

    #[test]
    fn skeleton_only_skips_fn_and_const_and_detects_nested_items() {
        let src = r#"
            /// Doc comment
            pub fn simple(x: i32) -> impl Clone {
                let y = x + 1;
                if y > 0 { y } else { 0 }
            }

            fn with_nested_impl() {
                struct Local;
                impl Local { fn m(&self) {} }
            }

            fn with_nested_macro() {
                macro_rules! inner { () => {}; }
                inner!();
            }

            const BRACED: usize = {
                let a = 1;
                a + 2
            };

            const EXPR_AFTER_BRACE: usize = { 1 } + 2;

            const WITH_IMPL: () = {
                struct Hidden;
                impl Default for Hidden { fn default() -> Self { Hidden } }
            };
        "#;
        let lexed = LexedStr::new(Edition::Edition2024, src);
        let (input, tok_map) = lexed.to_input_with_map(Edition::Edition2024);
        let out_full = TopEntryPoint::SourceFile.parse(&input);
        let out_skel = TopEntryPoint::SourceFile.parse_skeleton(&input);

        let (c_full, s_full) = count_consumed(&out_full);
        let (c_skel, s_skel) = count_consumed(&out_skel);
        assert_eq!(c_full, input.len());
        assert_eq!(c_skel, input.len());
        assert!(s_full.is_empty());
        // Expect 5 skipped blocks: simple, with_nested_impl, with_nested_macro, BRACED, WITH_IMPL
        // (EXPR_AFTER_BRACE falls back to full expr parse because `+ 2` follows `}`).
        assert_eq!(s_skel.len(), 5, "skipped={s_skel:?}");
        assert!(
            !s_skel[0].1,
            "simple has `-> impl Clone` outside body, no nested impl"
        );
        assert!(s_skel[1].1, "with_nested_impl must flag has_nested_items");
        assert!(s_skel[2].1, "with_nested_macro must flag has_nested_items");
        assert!(!s_skel[3].1, "BRACED has no nested items");
        assert!(s_skel[4].1, "WITH_IMPL must flag has_nested_items");
        assert!(out_skel.len() < out_full.len());

        // Verify byte slice extraction for first skipped body using tok_map
        let mut tok_idx = 0usize;
        let mut first_body = None;
        for step in out_skel.iter() {
            match step {
                Step::Token { n_input_tokens, .. } => tok_idx += n_input_tokens as usize,
                Step::FloatSplit { .. } => tok_idx += 1,
                Step::FnBodySkipped { n_input_tokens, .. } => {
                    if first_body.is_none() {
                        let start_byte = lexed.text_start(tok_map[tok_idx] as usize);
                        let end_byte = lexed
                            .text_range(tok_map[tok_idx + n_input_tokens as usize - 1] as usize)
                            .end;
                        first_body = Some(&src[start_byte..end_byte]);
                    }
                    tok_idx += n_input_tokens as usize;
                }
                _ => {}
            }
        }
        let body = first_body.unwrap();
        assert!(body.starts_with('{') && body.ends_with('}'));
        assert!(body.contains("let y = x + 1;"));
    }

    #[test]
    fn raw_string_literal_helpers_reject_truncated_multibyte_without_panicking() {
        assert_eq!(strip_raw_string_literal("r#\"中", "r"), None);
        assert_eq!(strip_raw_string_literal("br#\"中", "br"), None);
        assert_eq!(strip_raw_string_literal("cr##\"中\"", "cr"), None);
        assert_eq!(unescape_rust_string_literal("r#\"中"), None);
        assert_eq!(unescape_rust_string_literal("r#\"abc\"##"), None);
        assert_eq!(
            strip_raw_string_literal("r#\"sub/中.rs\"#", "r"),
            Some((1, "sub/中.rs"))
        );
        assert_eq!(
            unescape_rust_string_literal("r#\"sub/中.rs\"#").as_deref(),
            Some("sub/中.rs")
        );
        assert_eq!(
            unescape_rust_string_literal("\"sub/a.rs\"").as_deref(),
            Some("sub/a.rs")
        );
    }
}
