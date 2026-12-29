//! Unified ephemeral flat CST built over `rsym_parser::Output`.
//!
//! Parses files in `SkeletonOnly` mode (~170 MB/s) and splices a full `PrefixEntryPoint::Block`
//! parse ONLY for the single function body containing a cursor offset (`build_for_offset`) or
//! the bounded set of function bodies overlapping a viewport range (`build_for_range`).
//! Dropped immediately after each query (0 retained heap).

use rsym_parser::{Edition, LexedStr, Output, PrefixEntryPoint, Step, SyntaxKind, TopEntryPoint};

use crate::sig::strip_raw_ident;

#[derive(Clone, Copy, Debug)]
pub(crate) enum Child {
    Node(u32),
    Tok(u32),
}

#[derive(Debug)]
pub(crate) struct SyntaxNode {
    pub kind: SyntaxKind,
    pub parent: u32,
    pub byte_start: u32,
    pub byte_end: u32,
    pub children: Vec<Child>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct SyntaxTok {
    pub kind: SyntaxKind,
    pub parent: u32,
    pub byte_start: u32,
    pub byte_end: u32,
}

pub(crate) struct SyntaxTree {
    pub nodes: Vec<SyntaxNode>,
    pub tokens: Vec<SyntaxTok>,
    /// Byte offsets of parser `Step::Error` events (empty / zero-alloc on valid Rust files).
    pub parse_error_offsets: Vec<u32>,
}

/// Reusable single-file skeleton parse for batching ephemeral per-function body splices
/// (used by `rsym stats` to avoid re-lexing/re-parsing the file skeleton for every function
/// while keeping `SyntaxTree` tokens strictly sorted and memory bounded to one small batch).
pub(crate) struct FileSkeletonParse<'a> {
    lexed: LexedStr<'a>,
    tok_map: Vec<u32>,
    output: Output,
    edition: Edition,
    /// `(body_start, body_end)` UTF-8 byte spans of every top-level/item `Step::FnBodySkipped`.
    pub(crate) fn_body_spans: Vec<(u32, u32)>,
}

impl<'a> FileSkeletonParse<'a> {
    pub(crate) fn parse(src: &'a str, edition: Edition) -> Self {
        let lexed = LexedStr::new(edition, src);
        let (input, tok_map) = lexed.to_input_with_map(edition);
        let output = TopEntryPoint::SourceFile.parse_skeleton(&input);
        let mut fn_body_spans = Vec::new();
        let mut tok_idx = 0usize;
        for step in output.iter() {
            match step {
                Step::Token { n_input_tokens, .. } => {
                    tok_idx += n_input_tokens as usize;
                }
                Step::FloatSplit { .. } => {
                    tok_idx += 1;
                }
                Step::FnBodySkipped { n_input_tokens, .. } => {
                    let n = n_input_tokens as usize;
                    if n > 0 && tok_idx + n <= tok_map.len() {
                        let s = lexed.text_start(tok_map[tok_idx] as usize) as u32;
                        let e = lexed.text_range(tok_map[tok_idx + n - 1] as usize).end as u32;
                        fn_body_spans.push((s, e));
                    }
                    tok_idx += n;
                }
                Step::Enter { .. } | Step::Exit | Step::Error { .. } => {}
            }
        }
        Self {
            lexed,
            tok_map,
            output,
            edition,
            fn_body_spans,
        }
    }

    /// Materialize a fresh ephemeral `SyntaxTree` splicing ONLY function bodies whose index in
    /// `fn_body_spans` is contained in the sorted `splice_indices` slice.
    pub(crate) fn build_tree_for_body_indices(
        &self,
        src: &str,
        splice_indices: &[usize],
    ) -> SyntaxTree {
        let mut tree = SyntaxTree {
            nodes: Vec::with_capacity(256),
            tokens: Vec::with_capacity(512),
            parse_error_offsets: Vec::new(),
        };
        let mut stack = Vec::with_capacity(64);
        let mut spliced = 0usize;
        let mut body_cursor = 0usize;
        let mut splice_cursor = 0usize;
        feed_tree_inner(
            &mut tree,
            &mut stack,
            src,
            &self.lexed,
            &self.tok_map,
            &self.output,
            0,
            SplicePolicy::Indices {
                indices: splice_indices,
                body_cursor: &mut body_cursor,
                splice_cursor: &mut splice_cursor,
            },
            &mut spliced,
            self.edition,
        );
        tree
    }
}

#[inline]
pub(crate) fn is_ident_like(kind: SyntaxKind) -> bool {
    matches!(
        kind,
        SyntaxKind::IDENT
            | SyntaxKind::SELF_KW
            | SyntaxKind::SELF_TYPE_KW
            | SyntaxKind::SUPER_KW
            | SyntaxKind::CRATE_KW
    )
}

impl SyntaxTree {
    /// Empty `SyntaxTree` (used when a huge synced file has zero top-level items in a viewport).
    pub(crate) fn empty() -> Self {
        Self {
            nodes: Vec::new(),
            tokens: Vec::new(),
            parse_error_offsets: Vec::new(),
        }
    }

    /// Parse `src` in `SkeletonOnly` mode, fully splicing ONLY the single function body
    /// containing `offset`.
    pub(crate) fn build_for_offset(src: &str, offset: u32) -> Self {
        Self::build_for_range(src, offset, offset, 1)
    }

    /// Parse `src` in `SkeletonOnly` mode, fully splicing up to `max_bodies` function bodies
    /// overlapping `[range_start, range_end]`.
    pub(crate) fn build_for_range(
        src: &str,
        range_start: u32,
        range_end: u32,
        max_bodies: usize,
    ) -> Self {
        Self::build_for_slice_range_with_edition(
            src,
            0,
            src.len() as u32,
            range_start,
            range_end,
            max_bodies,
            Edition::Edition2024,
        )
    }

    /// Edition-aware variant of [`Self::build_for_range`].
    pub(crate) fn build_for_range_with_edition(
        src: &str,
        range_start: u32,
        range_end: u32,
        max_bodies: usize,
        edition: Edition,
    ) -> Self {
        Self::build_for_slice_range_with_edition(
            src,
            0,
            src.len() as u32,
            range_start,
            range_end,
            max_bodies,
            edition,
        )
    }

    /// Parse ONLY `&src[slice_start..slice_end]` in `SkeletonOnly` mode while shifting all
    /// node/token byte offsets by `slice_start`, so every `node_text(src, ...)` and byte-offset
    /// query matches a whole-file parse while avoiding lexing 10k-LOC files on point/viewport queries.
    pub(crate) fn build_for_slice_range(
        src: &str,
        slice_start: u32,
        slice_end: u32,
        range_start: u32,
        range_end: u32,
        max_bodies: usize,
    ) -> Self {
        Self::build_for_slice_range_with_edition(
            src,
            slice_start,
            slice_end,
            range_start,
            range_end,
            max_bodies,
            Edition::Edition2024,
        )
    }

    /// Edition-aware variant of [`Self::build_for_slice_range`].
    pub(crate) fn build_for_slice_range_with_edition(
        src: &str,
        slice_start: u32,
        slice_end: u32,
        range_start: u32,
        range_end: u32,
        max_bodies: usize,
        edition: Edition,
    ) -> Self {
        let s = (slice_start as usize).min(src.len());
        let e = (slice_end as usize).min(src.len()).max(s);
        let sub = &src[s..e];
        let lexed = LexedStr::new(edition, sub);
        let (input, tok_map) = lexed.to_input_with_map(edition);
        let output = TopEntryPoint::SourceFile.parse_skeleton(&input);
        let cap_hint = if s == 0 && e == src.len() { 256 } else { 64 };
        let mut tree = Self {
            nodes: Vec::with_capacity(cap_hint),
            tokens: Vec::with_capacity(cap_hint * 2),
            parse_error_offsets: Vec::new(),
        };
        let mut stack = Vec::with_capacity(64);
        let mut spliced = 0usize;
        feed_tree(
            &mut tree,
            &mut stack,
            src,
            &lexed,
            &tok_map,
            &output,
            s as u32,
            Some((range_start, range_end, max_bodies)),
            &mut spliced,
            edition,
        );
        tree
    }

    /// Parse a standalone Rust expression slice `&src[slice_start..slice_end]` (e.g. a macro
    /// argument inside `println!(...)` or `assert_eq!(...)`) with absolute byte offsets into `src`.
    pub(crate) fn build_expr_for_slice(src: &str, slice_start: u32, slice_end: u32) -> Self {
        let mut s = (slice_start as usize).min(src.len());
        while s > 0 && !src.is_char_boundary(s) {
            s -= 1;
        }
        let mut e = (slice_end as usize).min(src.len()).max(s);
        while e > s && !src.is_char_boundary(e) {
            e -= 1;
        }
        let sub = &src[s..e];
        if sub.trim().is_empty() {
            return Self::empty();
        }
        let lexed = LexedStr::new(Edition::Edition2024, sub);
        let (input, tok_map) = lexed.to_input_with_map(Edition::Edition2024);
        let output = TopEntryPoint::Expr.parse(&input);
        let mut tree = Self {
            nodes: Vec::with_capacity(16),
            tokens: Vec::with_capacity(32),
            parse_error_offsets: Vec::new(),
        };
        let mut stack = Vec::with_capacity(16);
        let mut spliced = 0usize;
        feed_tree(
            &mut tree,
            &mut stack,
            src,
            &lexed,
            &tok_map,
            &output,
            s as u32,
            None,
            &mut spliced,
            Edition::Edition2024,
        );
        tree
    }

    #[inline]
    pub(crate) fn node_text<'a>(&self, src: &'a str, nid: u32) -> &'a str {
        let n = &self.nodes[nid as usize];
        if n.byte_start == u32::MAX || n.byte_start > n.byte_end {
            return "";
        }
        let s = (n.byte_start as usize).min(src.len());
        let e = (n.byte_end as usize).min(src.len());
        &src[s..e]
    }

    #[inline]
    pub(crate) fn raw_tok_text<'a>(&self, src: &'a str, tid: u32) -> &'a str {
        let t = self.tokens[tid as usize];
        let s = (t.byte_start as usize).min(src.len());
        let e = (t.byte_end as usize).min(src.len());
        &src[s..e]
    }

    #[inline]
    pub(crate) fn tok_text<'a>(&self, src: &'a str, tid: u32) -> &'a str {
        strip_raw_ident(self.raw_tok_text(src, tid))
    }

    #[inline]
    pub(crate) fn child_nodes(&self, nid: u32) -> impl DoubleEndedIterator<Item = u32> + '_ {
        self.nodes[nid as usize]
            .children
            .iter()
            .filter_map(|c| match *c {
                Child::Node(id) => Some(id),
                Child::Tok(_) => None,
            })
    }

    #[inline]
    pub(crate) fn non_attr_child_nodes(
        &self,
        nid: u32,
    ) -> impl DoubleEndedIterator<Item = u32> + '_ {
        self.child_nodes(nid)
            .filter(|&c| self.nodes[c as usize].kind != SyntaxKind::ATTR)
    }

    #[inline]
    pub(crate) fn first_non_attr_child(&self, nid: u32) -> Option<u32> {
        self.non_attr_child_nodes(nid).next()
    }

    pub(crate) fn find_child(&self, nid: u32, kind: SyntaxKind) -> Option<u32> {
        self.child_nodes(nid)
            .find(|&c| self.nodes[c as usize].kind == kind)
    }

    pub(crate) fn find_token_at(&self, offset: u32) -> Option<u32> {
        if self.tokens.is_empty() {
            return None;
        }
        let idx = self.tokens.partition_point(|t| t.byte_end <= offset);
        if let Some(tok) = self.tokens.get(idx)
            && tok.byte_start <= offset
            && offset < tok.byte_end
        {
            if is_ident_like(tok.kind) {
                return Some(idx as u32);
            }
            if idx > 0 {
                let prev = self.tokens[idx - 1];
                if prev.byte_end == offset && is_ident_like(prev.kind) {
                    return Some((idx - 1) as u32);
                }
            }
            return Some(idx as u32);
        }
        if idx > 0 {
            let prev = self.tokens[idx - 1];
            if prev.byte_end == offset && is_ident_like(prev.kind) {
                return Some((idx - 1) as u32);
            }
        }
        None
    }

    pub(crate) fn ancestors(&self, start_node: u32) -> Vec<u32> {
        let mut out = Vec::with_capacity(16);
        let mut cur = start_node;
        while cur != u32::MAX && (cur as usize) < self.nodes.len() {
            out.push(cur);
            cur = self.nodes[cur as usize].parent;
        }
        out
    }

    pub(crate) fn enclosing_fn(&self, start_node: u32) -> Option<u32> {
        let mut cur = start_node;
        while cur != u32::MAX && (cur as usize) < self.nodes.len() {
            if self.nodes[cur as usize].kind == SyntaxKind::FN {
                return Some(cur);
            }
            cur = self.nodes[cur as usize].parent;
        }
        None
    }

    pub(crate) fn enclosing_impl_or_trait_node(&self, start_node: u32) -> Option<u32> {
        let mut cur = start_node;
        while cur != u32::MAX && (cur as usize) < self.nodes.len() {
            let k = self.nodes[cur as usize].kind;
            if matches!(k, SyntaxKind::IMPL | SyntaxKind::TRAIT) {
                return Some(cur);
            }
            cur = self.nodes[cur as usize].parent;
        }
        None
    }

    pub(crate) fn first_token_in(&self, nid: u32) -> Option<u32> {
        for &c in &self.nodes[nid as usize].children {
            match c {
                Child::Tok(tid) => return Some(tid),
                Child::Node(cid) => {
                    if let Some(t) = self.first_token_in(cid) {
                        return Some(t);
                    }
                }
            }
        }
        None
    }

    pub(crate) fn first_ident_tok(&self, nid: u32) -> Option<u32> {
        for &c in &self.nodes[nid as usize].children {
            match c {
                Child::Tok(tid)
                    if matches!(
                        self.tokens[tid as usize].kind,
                        SyntaxKind::IDENT | SyntaxKind::SELF_KW | SyntaxKind::INT_NUMBER
                    ) =>
                {
                    return Some(tid);
                }
                Child::Node(cid) => {
                    if let Some(t) = self.first_ident_tok(cid) {
                        return Some(t);
                    }
                }
                _ => {}
            }
        }
        None
    }
}

enum SplicePolicy<'a> {
    None,
    Range(u32, u32, usize),
    Indices {
        indices: &'a [usize],
        body_cursor: &'a mut usize,
        splice_cursor: &'a mut usize,
    },
}

#[allow(clippy::too_many_arguments)]
fn feed_tree(
    tree: &mut SyntaxTree,
    stack: &mut Vec<u32>,
    full_src: &str,
    lexed: &LexedStr<'_>,
    tok_map: &[u32],
    output: &Output,
    base_offset: u32,
    splice_range: Option<(u32, u32, usize)>,
    spliced_count: &mut usize,
    edition: Edition,
) {
    let policy = match splice_range {
        Some((rs, re, max_b)) => SplicePolicy::Range(rs, re, max_b),
        None => SplicePolicy::None,
    };
    feed_tree_inner(
        tree,
        stack,
        full_src,
        lexed,
        tok_map,
        output,
        base_offset,
        policy,
        spliced_count,
        edition,
    );
}

#[allow(clippy::too_many_arguments)]
fn feed_tree_inner(
    tree: &mut SyntaxTree,
    stack: &mut Vec<u32>,
    full_src: &str,
    lexed: &LexedStr<'_>,
    tok_map: &[u32],
    output: &Output,
    base_offset: u32,
    mut splice_policy: SplicePolicy<'_>,
    spliced_count: &mut usize,
    edition: Edition,
) {
    let mut tok_idx = 0usize;
    let expand = |tree: &mut SyntaxTree, nid: u32, s: u32, e: u32| {
        if nid == u32::MAX {
            return;
        }
        let n = &mut tree.nodes[nid as usize];
        if n.byte_start == u32::MAX || s < n.byte_start {
            n.byte_start = s;
        }
        if e > n.byte_end {
            n.byte_end = e;
        }
    };
    let pop = |tree: &mut SyntaxTree, stack: &mut Vec<u32>| {
        if let Some(fin) = stack.pop()
            && let Some(&parent) = stack.last()
        {
            let fs = tree.nodes[fin as usize].byte_start;
            let fe = tree.nodes[fin as usize].byte_end;
            if fs != u32::MAX {
                let pn = &mut tree.nodes[parent as usize];
                if pn.byte_start == u32::MAX || fs < pn.byte_start {
                    pn.byte_start = fs;
                }
                if fe > pn.byte_end {
                    pn.byte_end = fe;
                }
            }
        }
    };

    for step in output.iter() {
        match step {
            Step::Enter { kind } => {
                let parent = stack.last().copied().unwrap_or(u32::MAX);
                let id = tree.nodes.len() as u32;
                tree.nodes.push(SyntaxNode {
                    kind,
                    parent,
                    byte_start: u32::MAX,
                    byte_end: 0,
                    children: Vec::new(),
                });
                if parent != u32::MAX {
                    tree.nodes[parent as usize].children.push(Child::Node(id));
                }
                stack.push(id);
            }
            Step::Exit => pop(tree, stack),
            Step::Token {
                kind,
                n_input_tokens,
            } => {
                let n = n_input_tokens as usize;
                if n > 0 && tok_idx + n <= tok_map.len() {
                    let s = lexed.text_start(tok_map[tok_idx] as usize) as u32 + base_offset;
                    let e = lexed.text_range(tok_map[tok_idx + n - 1] as usize).end as u32
                        + base_offset;
                    let parent = stack.last().copied().unwrap_or(u32::MAX);
                    let tid = tree.tokens.len() as u32;
                    tree.tokens.push(SyntaxTok {
                        kind,
                        parent,
                        byte_start: s,
                        byte_end: e,
                    });
                    if parent != u32::MAX {
                        tree.nodes[parent as usize].children.push(Child::Tok(tid));
                        expand(tree, parent, s, e);
                    }
                }
                tok_idx += n;
            }
            Step::FloatSplit { ends_in_dot } => {
                if tok_idx < tok_map.len() {
                    let r = lexed.text_range(tok_map[tok_idx] as usize);
                    let s = r.start as u32 + base_offset;
                    let e = r.end as u32 + base_offset;
                    let parent = stack.last().copied().unwrap_or(u32::MAX);
                    let tid = tree.tokens.len() as u32;
                    tree.tokens.push(SyntaxTok {
                        kind: SyntaxKind::FLOAT_NUMBER,
                        parent,
                        byte_start: s,
                        byte_end: e,
                    });
                    if parent != u32::MAX {
                        tree.nodes[parent as usize].children.push(Child::Tok(tid));
                        expand(tree, parent, s, e);
                    }
                }
                tok_idx += 1;
                for _ in 0..(1 + usize::from(!ends_in_dot)) {
                    pop(tree, stack);
                }
            }
            Step::FnBodySkipped { n_input_tokens, .. } => {
                let n = n_input_tokens as usize;
                if n > 0 && tok_idx + n <= tok_map.len() {
                    let s = lexed.text_start(tok_map[tok_idx] as usize) as u32 + base_offset;
                    let e = lexed.text_range(tok_map[tok_idx + n - 1] as usize).end as u32
                        + base_offset;
                    // If this skipped body runs to the very end of the parsed slice without a
                    // closing `}` (mid-typing at EOF, e.g. `foo(1, |` with trailing space/newline),
                    // extend `effective_end` through trailing trivia so the body still splices!
                    let effective_end = if tok_idx + n == tok_map.len()
                        && lexed.kind(tok_map[tok_idx + n - 1] as usize) != SyntaxKind::R_CURLY
                        && !lexed.is_empty()
                    {
                        let slice_end = (lexed.text_range(lexed.len() - 1).end as u32)
                            .saturating_add(base_offset)
                            .min(full_src.len() as u32);
                        e.max(slice_end)
                    } else {
                        e
                    };
                    let parent = stack.last().copied().unwrap_or(u32::MAX);
                    expand(tree, parent, s, effective_end);
                    // Also splice the body when the cursor lies on the owning `fn` header
                    // (`&self`, parameter declarations, generic params) so local refs/highlights
                    // from parameter declarations inspect the entire function body!
                    let effective_start = if parent != u32::MAX
                        && tree.nodes[parent as usize].kind == SyntaxKind::FN
                        && tree.nodes[parent as usize].byte_start != u32::MAX
                    {
                        tree.nodes[parent as usize].byte_start
                    } else {
                        s
                    };
                    let should_splice = match &mut splice_policy {
                        SplicePolicy::None => false,
                        SplicePolicy::Range(rs, re, max_b) => {
                            *spliced_count < *max_b
                                && effective_end >= *rs
                                && effective_start <= *re
                                && (e as usize) <= full_src.len()
                        }
                        SplicePolicy::Indices {
                            indices,
                            body_cursor,
                            splice_cursor,
                        } => {
                            let idx = **body_cursor;
                            **body_cursor += 1;
                            if let Some(&want) = indices.get(**splice_cursor)
                                && want == idx
                            {
                                **splice_cursor += 1;
                                (e as usize) <= full_src.len()
                            } else {
                                false
                            }
                        }
                    };
                    if should_splice {
                        *spliced_count += 1;
                        let slice = &full_src[s as usize..e as usize];
                        let bl = LexedStr::new(edition, slice);
                        let (bi, bm) = bl.to_input_with_map(edition);
                        let bo = PrefixEntryPoint::Block.parse(&bi);
                        feed_tree_inner(
                            tree,
                            stack,
                            full_src,
                            &bl,
                            &bm,
                            &bo,
                            s,
                            SplicePolicy::None,
                            spliced_count,
                            edition,
                        );
                    }
                }
                tok_idx += n;
            }
            Step::Error { .. } => {
                let err_off = if tok_idx < tok_map.len() {
                    lexed.text_start(tok_map[tok_idx] as usize) as u32 + base_offset
                } else {
                    tree.tokens.last().map_or(base_offset, |t| t.byte_end)
                };
                tree.parse_error_offsets.push(err_off);
            }
        }
    }
}
