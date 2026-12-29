//! See [`Input`].

use crate::{Edition, SyntaxKind};

const KIND_BITS: u32 = 12;
const KIND_MASK: u32 = (1 << KIND_BITS) - 1;
const CONTEXTUAL_SHIFT: u32 = KIND_BITS;
const EDITION_SHIFT: u32 = KIND_BITS * 2;
const EDITION_MASK: u32 = 0xF;
const JOINT_BIT: u32 = 1 << 28;

const _: () = assert!((SyntaxKind::__LAST as u32) <= KIND_MASK);
const _: () = assert!((Edition::LATEST as u32) <= EDITION_MASK);

/// Input for the parser -- a sequence of tokens.
///
/// As of now, parser doesn't have access to the *text* of the tokens, and makes
/// decisions based solely on their classification. Unlike `LexerToken`, the
/// `Tokens` doesn't include whitespace and comments. Main input to the parser.
///
/// Each token is bit-packed into a single `u32`:
/// - bits `0..12`: `kind` (`SyntaxKind`)
/// - bits `12..24`: `contextual_kind` (`SyntaxKind`)
/// - bits `24..28`: `edition` (`Edition`)
/// - bit `28`: `is_joint`
///
/// This collapses 4 heap allocations into 1 and places all token metadata on the
/// same 4-byte cache line for `Parser::nth_at` / `at_composite2`.
pub struct Input {
    tokens: Vec<u32>,
}

/// `pub` impl used by callers to create `Tokens`.
impl Input {
    #[inline]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            tokens: Vec::with_capacity(capacity),
        }
    }
    #[inline]
    pub fn push(&mut self, kind: SyntaxKind, edition: Edition) {
        self.push_impl(kind, SyntaxKind::EOF, edition)
    }
    #[inline]
    pub fn push_ident(&mut self, contextual_kind: SyntaxKind, edition: Edition) {
        self.push_impl(SyntaxKind::IDENT, contextual_kind, edition)
    }
    /// Sets jointness for the last token we've pushed.
    ///
    /// This is a separate API rather than an argument to the `push` to make it
    /// convenient both for textual and mbe tokens. With text, you know whether
    /// the *previous* token was joint, with mbe, you know whether the *current*
    /// one is joint. This API allows for styles of usage:
    ///
    /// ```ignore
    /// // In text:
    /// tokens.was_joint(prev_joint);
    /// tokens.push(curr);
    ///
    /// // In MBE:
    /// token.push(curr);
    /// tokens.push(curr_joint)
    /// ```
    #[inline]
    pub fn was_joint(&mut self) {
        *self.tokens.last_mut().unwrap() |= JOINT_BIT;
    }
    #[inline]
    fn push_impl(&mut self, kind: SyntaxKind, contextual_kind: SyntaxKind, edition: Edition) {
        let packed = (kind as u32)
            | ((contextual_kind as u32) << CONTEXTUAL_SHIFT)
            | ((edition as u32) << EDITION_SHIFT);
        self.tokens.push(packed);
    }
}

/// pub(crate) impl used by the parser to consume `Tokens`.
impl Input {
    #[inline]
    pub(crate) fn kind(&self, idx: usize) -> SyntaxKind {
        match self.tokens.get(idx) {
            Some(&packed) => SyntaxKind::from((packed & KIND_MASK) as u16),
            None => SyntaxKind::EOF,
        }
    }
    #[inline]
    pub(crate) fn at_kind(&self, idx: usize, kind: SyntaxKind) -> bool {
        match self.tokens.get(idx) {
            Some(&packed) => (packed & KIND_MASK) == (kind as u32),
            None => kind == SyntaxKind::EOF,
        }
    }
    #[inline]
    pub(crate) fn at_joint_kind(&self, idx: usize, kind: SyntaxKind) -> bool {
        match self.tokens.get(idx) {
            Some(&packed) => (packed & (KIND_MASK | JOINT_BIT)) == ((kind as u32) | JOINT_BIT),
            None => false,
        }
    }
    #[inline]
    pub(crate) fn contextual_kind(&self, idx: usize) -> SyntaxKind {
        match self.tokens.get(idx) {
            Some(&packed) => SyntaxKind::from(((packed >> CONTEXTUAL_SHIFT) & KIND_MASK) as u16),
            None => SyntaxKind::EOF,
        }
    }
    #[inline]
    pub(crate) fn edition(&self, idx: usize) -> Edition {
        Edition::from_u32((self.tokens[idx] >> EDITION_SHIFT) & EDITION_MASK)
    }
    #[inline]
    pub(crate) fn is_joint(&self, n: usize) -> bool {
        (self.tokens[n] & JOINT_BIT) != 0
    }
}

impl Input {
    #[inline]
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    #[inline]
    pub fn kind_at(&self, idx: usize) -> SyntaxKind {
        self.kind(idx)
    }

    #[inline]
    pub fn contextual_kind_at(&self, idx: usize) -> SyntaxKind {
        self.contextual_kind(idx)
    }

    #[inline]
    pub fn is_joint_at(&self, idx: usize) -> bool {
        idx < self.tokens.len() && self.is_joint(idx)
    }
}
