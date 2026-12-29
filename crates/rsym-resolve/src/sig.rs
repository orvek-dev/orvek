//! Lightweight signature & type expression parsers built directly on `rsym_parser::LexedStr`.
//!
//! Handles `impl` headers (including generics & HRTB `for<'a>`), function return types,
//! struct field types, `type` alias targets, and smart-pointer / wrapper type peeling.

use rsym_parser::{Edition, LexedStr, SyntaxKind};

/// Lightweight non-trivia token extracted from `LexedStr`.
#[derive(Clone, Copy, Debug)]
struct Tok<'a> {
    kind: SyntaxKind,
    text: &'a str,
    start: usize,
    end: usize,
}

fn lex_non_trivia(src: &str) -> Vec<Tok<'_>> {
    lex_non_trivia_with_edition(src, Edition::Edition2024)
}

fn lex_non_trivia_with_edition(src: &str, edition: Edition) -> Vec<Tok<'_>> {
    let lexed = LexedStr::new(edition, src);
    let mut out: Vec<Tok<'_>> = Vec::with_capacity(lexed.len() / 2 + 4);
    for i in 0..lexed.len() {
        let kind = lexed.kind(i);
        if kind.is_trivia() {
            continue;
        }
        let range = lexed.text_range(i);
        let text = &src[range.start..range.end];
        // Coalesce adjacent single-char lexer tokens into multi-char Rust operators (`::`, `->`).
        if let Some(prev) = out.last_mut()
            && prev.end == range.start
        {
            if prev.kind == SyntaxKind::COLON && kind == SyntaxKind::COLON {
                prev.kind = SyntaxKind::COLON2;
                prev.end = range.end;
                prev.text = &src[prev.start..prev.end];
                continue;
            }
            if prev.kind == SyntaxKind::MINUS && kind == SyntaxKind::R_ANGLE {
                prev.kind = SyntaxKind::THIN_ARROW;
                prev.end = range.end;
                prev.text = &src[prev.start..prev.end];
                continue;
            }
        }
        out.push(Tok {
            kind,
            text,
            start: range.start,
            end: range.end,
        });
    }
    out
}

#[inline]
pub(crate) fn strip_raw_ident(s: &str) -> &str {
    s.strip_prefix("r#").unwrap_or(s)
}

#[inline]
fn is_path_ident_kind(k: SyntaxKind) -> bool {
    matches!(
        k,
        SyntaxKind::IDENT
            | SyntaxKind::CRATE_KW
            | SyntaxKind::SUPER_KW
            | SyntaxKind::SELF_KW
            | SyntaxKind::SELF_TYPE_KW
            | SyntaxKind::GEN_KW
    )
}

/// Balanced delimiter depth tracker that ignores `<` / `>` / `>>` inside `{}`, `()`, and `[]`
/// (e.g. const-generic expressions like `PageTable<{ 1 << 12 }>` or `[(); { N > 0 }]`).
#[derive(Clone, Copy, Default)]
struct DelimDepth {
    angle: i32,
    brace: i32,
    paren: i32,
    brack: i32,
}

impl DelimDepth {
    #[inline]
    fn is_zero(&self) -> bool {
        self.angle == 0 && self.brace == 0 && self.paren == 0 && self.brack == 0
    }

    #[inline]
    fn step(&mut self, kind: SyntaxKind) {
        match kind {
            SyntaxKind::L_CURLY => self.brace += 1,
            SyntaxKind::R_CURLY => self.brace = (self.brace - 1).max(0),
            SyntaxKind::L_PAREN => self.paren += 1,
            SyntaxKind::R_PAREN => self.paren = (self.paren - 1).max(0),
            SyntaxKind::L_BRACK => self.brack += 1,
            SyntaxKind::R_BRACK => self.brack = (self.brack - 1).max(0),
            SyntaxKind::L_ANGLE if self.brace == 0 && self.paren == 0 && self.brack == 0 => {
                self.angle += 1;
            }
            SyntaxKind::R_ANGLE if self.brace == 0 && self.paren == 0 && self.brack == 0 => {
                self.angle = (self.angle - 1).max(0);
            }
            SyntaxKind::SHR if self.brace == 0 && self.paren == 0 && self.brack == 0 => {
                self.angle = (self.angle - 2).max(0);
            }
            _ => {}
        }
    }
}

/// Skip a balanced `< ... >` generic parameter/argument list starting at `toks[i]` (`L_ANGLE`).
/// Returns the index immediately after the matching `R_ANGLE`.
fn skip_angles(toks: &[Tok<'_>], mut i: usize) -> usize {
    if i >= toks.len() || toks[i].kind != SyntaxKind::L_ANGLE {
        return i;
    }
    let mut angle_d = 0i32;
    let mut brace_d = 0i32;
    let mut paren_d = 0i32;
    let mut brack_d = 0i32;
    while i < toks.len() {
        match toks[i].kind {
            SyntaxKind::L_CURLY => brace_d += 1,
            SyntaxKind::R_CURLY => brace_d = (brace_d - 1).max(0),
            SyntaxKind::L_PAREN => paren_d += 1,
            SyntaxKind::R_PAREN => paren_d = (paren_d - 1).max(0),
            SyntaxKind::L_BRACK => brack_d += 1,
            SyntaxKind::R_BRACK => brack_d = (brack_d - 1).max(0),
            SyntaxKind::L_ANGLE if brace_d == 0 && paren_d == 0 && brack_d == 0 => {
                angle_d += 1;
            }
            SyntaxKind::R_ANGLE if brace_d == 0 && paren_d == 0 && brack_d == 0 => {
                angle_d -= 1;
                if angle_d <= 0 {
                    return i + 1;
                }
            }
            SyntaxKind::SHR if brace_d == 0 && paren_d == 0 && brack_d == 0 => {
                angle_d -= 2;
                if angle_d <= 0 {
                    return i + 1;
                }
            }
            _ => {}
        }
        i += 1;
    }
    i
}

/// Parsed structure of an `impl` header signature such as `impl<T: Debug> Display for Foo<T>`.
#[derive(Clone, Debug, Default)]
pub(crate) struct ParsedImplHeader {
    pub trait_path: Option<Vec<String>>,
    pub trait_is_global: bool,
    pub trait_display: Option<String>,
    pub trait_head: Option<String>,
    pub is_negative: bool,
    pub self_type_path: Vec<String>,
    pub self_type_is_global: bool,
    pub self_type_display: String,
    pub self_type_head: String,
}

/// Parse an `impl` header string (e.g. `impl<T: for<'a> Fn(&'a u8)> Display for crate::Foo<T>`).
pub(crate) fn parse_impl_header(sig: &str) -> ParsedImplHeader {
    let toks = lex_non_trivia(sig);
    let mut i = 0usize;

    // Skip leading qualifiers: `unsafe`, `default`, `const`, `impl`
    while i < toks.len() {
        match toks[i].kind {
            SyntaxKind::UNSAFE_KW | SyntaxKind::DEFAULT_KW | SyntaxKind::CONST_KW => i += 1,
            SyntaxKind::IMPL_KW => {
                i += 1;
                break;
            }
            _ => break,
        }
    }

    // Skip impl generic parameters `impl<...>`
    if i < toks.len() && toks[i].kind == SyntaxKind::L_ANGLE {
        i = skip_angles(&toks, i);
    }

    // Scan at depth 0 for top-level `for` (NOT HRTB `for<...>`) up to `where` or `{`.
    let body_start = i;
    let mut body_end = toks.len();
    let mut for_pos: Option<usize> = None;
    let mut depth = DelimDepth::default();

    let mut j = body_start;
    while j < toks.len() {
        let k = toks[j].kind;
        if depth.is_zero() {
            if matches!(k, SyntaxKind::WHERE_KW | SyntaxKind::L_CURLY) {
                body_end = j;
                break;
            }
            if k == SyntaxKind::FOR_KW {
                // Distinguish `for<'a>` HRTB from `impl Trait for Type`
                let is_hrtb = toks
                    .get(j + 1)
                    .is_some_and(|t| t.kind == SyntaxKind::L_ANGLE);
                if !is_hrtb {
                    for_pos = Some(j);
                }
            }
        }
        depth.step(k);
        j += 1;
    }

    let mut res = ParsedImplHeader::default();

    let (trait_slice, self_slice) = if let Some(fp) = for_pos {
        (Some(&toks[body_start..fp]), &toks[fp + 1..body_end])
    } else {
        (None, &toks[body_start..body_end])
    };

    if let Some(ts) = trait_slice
        && !ts.is_empty()
    {
        let raw_span = sig[ts[0].start..ts[ts.len() - 1].end].trim();
        res.trait_display = Some(raw_span.to_owned());
        let mut ts_eff = if ts[0].kind == SyntaxKind::BANG {
            res.is_negative = true;
            &ts[1..]
        } else {
            ts
        };
        if ts_eff.len() >= 3
            && ts_eff[0].kind == SyntaxKind::L_BRACK
            && ts_eff[1].kind == SyntaxKind::CONST_KW
            && ts_eff[2].kind == SyntaxKind::R_BRACK
        {
            ts_eff = &ts_eff[3..];
        }
        if let Some(te) = parse_type_from_toks(ts_eff) {
            res.trait_head = te.head_name().map(str::to_owned);
            res.trait_is_global = te.is_global;
            res.trait_path = Some(te.path);
        }
    }

    if !self_slice.is_empty() {
        let raw_span = sig[self_slice[0].start..self_slice[self_slice.len() - 1].end].trim();
        res.self_type_display = raw_span.to_owned();
        if let Some(te) = parse_type_from_toks(self_slice) {
            res.self_type_head = te.head_name().unwrap_or("").to_owned();
            res.self_type_is_global = te.is_global;
            res.self_type_path = te.path;
        }
    }

    res
}

/// Outermost reference or raw-pointer wrapper on a [`TypeExpr`], preserved independently of
/// inner wrappers (e.g. `& &mut u8` is `SharedRef`, `&mut *const u8` is `MutableRef`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum OuterWrapper {
    #[default]
    None,
    SharedRef,
    MutableRef,
    ConstPtr,
    MutablePtr,
}

impl OuterWrapper {
    #[inline]
    pub(crate) fn to_bits(self) -> u16 {
        match self {
            OuterWrapper::None => 0,
            OuterWrapper::SharedRef => 1,
            OuterWrapper::MutableRef => 2,
            OuterWrapper::ConstPtr => 3,
            OuterWrapper::MutablePtr => 4,
        }
    }

    #[inline]
    pub(crate) fn from_bits(bits: u16) -> Self {
        match bits & 0b111 {
            1 => OuterWrapper::SharedRef,
            2 => OuterWrapper::MutableRef,
            3 => OuterWrapper::ConstPtr,
            4 => OuterWrapper::MutablePtr,
            _ => OuterWrapper::None,
        }
    }
}

/// Structured lightweight representation of a Rust type expression.
#[derive(Clone, Debug)]
pub struct TypeExpr {
    pub path: Vec<String>,
    pub is_global: bool,
    pub args: Vec<TypeExpr>,
    pub is_ref: bool,
    pub is_mut_ref: bool,
    pub is_raw_ptr: bool,
    pub outer_wrapper: OuterWrapper,
    /// Compact per-layer reference/pointer stack (3 bits per layer, bits 0..2 = outermost, up to
    /// 5 layers, 0 heap allocations) so nested wrappers like `&mut &T` vs `&mut &mut T` preserve
    /// exact mutability of each layer when peeled one layer at a time.
    pub wrapper_layers: u16,
    pub ref_depth: u8,
    pub is_array: bool,
    /// Known compile-time integer length for fixed-size arrays `[T; N]` (e.g. `Some(2)` for
    /// `[u8; 2]`; `None` for const-generic parameters or non-literal expressions `[T; N + 1]`).
    pub array_len: Option<u64>,
    pub is_impl_trait: bool,
    pub is_dyn_trait: bool,
    pub assoc_bindings: Vec<(String, TypeExpr)>,
    /// Optional defining `(crate_id, owner_mod)` lazily stamped when a type originates in another
    /// module or crate (e.g. `termcolor::Buffer` returned by `BufferWriter::buffer()`, or
    /// `globset::fnv::Hasher` expanded from a type alias). Zero-cost at call/alias time; resolved
    /// lazily only if downstream method/field/Deref probing actually inspects this type!
    pub origin: Option<(u16, u32)>,
}

impl PartialEq for TypeExpr {
    fn eq(&self, other: &Self) -> bool {
        self.path == other.path
            && self.is_global == other.is_global
            && self.args == other.args
            && self.is_ref == other.is_ref
            && self.is_mut_ref == other.is_mut_ref
            && self.is_raw_ptr == other.is_raw_ptr
            && self.effective_wrapper_layers() == other.effective_wrapper_layers()
            && self.is_array == other.is_array
            && self.array_len == other.array_len
            && self.is_impl_trait == other.is_impl_trait
            && self.is_dyn_trait == other.is_dyn_trait
            && self.assoc_bindings == other.assoc_bindings
    }
}

impl Eq for TypeExpr {}

impl TypeExpr {
    pub(crate) fn simple(name: impl Into<String>) -> Self {
        Self {
            path: vec![name.into()],
            is_global: false,
            args: Vec::new(),
            is_ref: false,
            is_mut_ref: false,
            is_raw_ptr: false,
            outer_wrapper: OuterWrapper::None,
            wrapper_layers: 0,
            ref_depth: 0,
            is_array: false,
            array_len: None,
            is_impl_trait: false,
            is_dyn_trait: false,
            assoc_bindings: Vec::new(),
            origin: None,
        }
    }

    pub(crate) fn from_path(path: Vec<String>, is_global: bool) -> Self {
        Self {
            path,
            is_global,
            args: Vec::new(),
            is_ref: false,
            is_mut_ref: false,
            is_raw_ptr: false,
            outer_wrapper: OuterWrapper::None,
            wrapper_layers: 0,
            ref_depth: 0,
            is_array: false,
            array_len: None,
            is_impl_trait: false,
            is_dyn_trait: false,
            assoc_bindings: Vec::new(),
            origin: None,
        }
    }

    pub(crate) fn tuple(elems: Vec<TypeExpr>) -> Self {
        if elems.is_empty() {
            Self::simple("()")
        } else {
            Self {
                path: vec!["(tuple)".to_owned()],
                is_global: false,
                args: elems,
                is_ref: false,
                is_mut_ref: false,
                is_raw_ptr: false,
                outer_wrapper: OuterWrapper::None,
                wrapper_layers: 0,
                ref_depth: 0,
                is_array: false,
                array_len: None,
                is_impl_trait: false,
                is_dyn_trait: false,
                assoc_bindings: Vec::new(),
                origin: None,
            }
        }
    }

    fn slice_or_array(
        elem: TypeExpr,
        is_ref: bool,
        is_array: bool,
        array_len: Option<u64>,
    ) -> Self {
        let ow = if is_ref {
            OuterWrapper::SharedRef
        } else {
            OuterWrapper::None
        };
        Self {
            path: vec!["slice".to_owned()],
            is_global: false,
            args: vec![elem],
            is_ref,
            is_mut_ref: false,
            is_raw_ptr: false,
            outer_wrapper: ow,
            wrapper_layers: ow.to_bits(),
            ref_depth: u8::from(is_ref),
            is_array,
            array_len,
            is_impl_trait: false,
            is_dyn_trait: false,
            assoc_bindings: Vec::new(),
            origin: None,
        }
    }

    pub(crate) fn slice(elem: TypeExpr, is_ref: bool) -> Self {
        Self::slice_or_array(elem, is_ref, false, None)
    }

    pub(crate) fn array(elem: TypeExpr, is_ref: bool) -> Self {
        Self::array_with_len(elem, is_ref, None)
    }

    pub(crate) fn array_with_len(elem: TypeExpr, is_ref: bool, array_len: Option<u64>) -> Self {
        Self::slice_or_array(elem, is_ref, true, array_len)
    }

    /// Resolve the outermost reference/pointer wrapper even when callers mutate `is_ref`/`is_mut_ref`
    /// directly without updating `outer_wrapper`.
    #[inline]
    pub(crate) fn effective_outer_wrapper(&self) -> OuterWrapper {
        if !self.is_ref && !self.is_raw_ptr {
            return OuterWrapper::None;
        }
        if self.outer_wrapper != OuterWrapper::None {
            return self.outer_wrapper;
        }
        if self.is_raw_ptr {
            if self.is_mut_ref {
                OuterWrapper::MutablePtr
            } else {
                OuterWrapper::ConstPtr
            }
        } else if self.is_mut_ref {
            OuterWrapper::MutableRef
        } else {
            OuterWrapper::SharedRef
        }
    }

    /// Resolve the full compact wrapper stack, remaining compatible with legacy callers that
    /// mutated `is_ref`/`is_mut_ref`/`outer_wrapper` directly.
    #[inline]
    pub(crate) fn effective_wrapper_layers(&self) -> u16 {
        let ow = self.effective_outer_wrapper();
        if ow == OuterWrapper::None {
            return 0;
        }
        if self.wrapper_layers != 0 {
            (self.wrapper_layers & !0b111) | ow.to_bits()
        } else {
            ow.to_bits()
        }
    }

    /// Prepend a single outermost wrapper layer (`&`, `&mut`, `*const`, `*mut`) onto this type.
    #[inline]
    pub(crate) fn push_outer_wrapper(&mut self, w: OuterWrapper) {
        if w == OuterWrapper::None {
            return;
        }
        let existing = self.effective_wrapper_layers();
        self.wrapper_layers = ((existing & 0x0FFF) << 3) | w.to_bits();
        self.outer_wrapper = w;
        self.is_ref = true;
        self.is_mut_ref = matches!(w, OuterWrapper::MutableRef);
        self.is_raw_ptr = matches!(w, OuterWrapper::ConstPtr | OuterWrapper::MutablePtr);
        if matches!(w, OuterWrapper::SharedRef | OuterWrapper::MutableRef) {
            self.ref_depth = self.ref_depth.saturating_add(1);
        }
    }

    /// Prepend all wrapper layers of `outer` (preserving order: outermost of `outer` stays
    /// outermost) on top of `self`'s existing layers.
    pub(crate) fn prepend_wrappers_from(&mut self, outer: &TypeExpr) {
        let mut bits = outer.effective_wrapper_layers();
        if bits == 0 {
            return;
        }
        let mut stack = [OuterWrapper::None; 5];
        let mut len = 0usize;
        while bits != 0 && len < 5 {
            let w = OuterWrapper::from_bits(bits);
            if w != OuterWrapper::None {
                stack[len] = w;
                len += 1;
            }
            bits >>= 3;
        }
        for &w in stack[..len].iter().rev() {
            self.push_outer_wrapper(w);
        }
    }

    /// Peel ONLY the single outermost reference/pointer wrapper layer, exposing the exact next
    /// layer (`&mut &T` -> `&T`, `&mut &mut T` -> `&mut T`, `&T` -> `T`).
    pub(crate) fn peel_one_wrapper(&self) -> TypeExpr {
        let mut out = self.clone();
        let cur_layers = self.effective_wrapper_layers();
        let popped = OuterWrapper::from_bits(cur_layers);
        let rest = cur_layers >> 3;
        if rest == 0 {
            out.wrapper_layers = 0;
            out.outer_wrapper = OuterWrapper::None;
            out.is_ref = false;
            out.is_mut_ref = false;
            out.is_raw_ptr = false;
            out.ref_depth = 0;
        } else {
            let next = OuterWrapper::from_bits(rest);
            out.wrapper_layers = rest;
            out.outer_wrapper = next;
            out.is_ref = true;
            out.is_mut_ref = matches!(next, OuterWrapper::MutableRef);
            out.is_raw_ptr = matches!(next, OuterWrapper::ConstPtr | OuterWrapper::MutablePtr);
            if matches!(popped, OuterWrapper::SharedRef | OuterWrapper::MutableRef) {
                out.ref_depth = out.ref_depth.saturating_sub(1);
            }
            if matches!(next, OuterWrapper::SharedRef | OuterWrapper::MutableRef)
                && out.ref_depth == 0
            {
                out.ref_depth = 1;
            }
        }
        out
    }

    pub(crate) fn closure(params: Vec<TypeExpr>, ret: Option<TypeExpr>) -> Self {
        let mut assoc_bindings = Vec::new();
        if let Some(r) = ret {
            assoc_bindings.push(("Output".to_owned(), r));
        }
        Self {
            path: vec!["(closure)".to_owned()],
            is_global: false,
            args: params,
            is_ref: false,
            is_mut_ref: false,
            is_raw_ptr: false,
            outer_wrapper: OuterWrapper::None,
            wrapper_layers: 0,
            ref_depth: 0,
            is_array: false,
            array_len: None,
            is_impl_trait: false,
            is_dyn_trait: false,
            assoc_bindings,
            origin: None,
        }
    }

    fn callable_ty(tag: &str, params: Vec<TypeExpr>, ret: Option<TypeExpr>) -> Self {
        let mut assoc_bindings = Vec::new();
        if let Some(r) = ret {
            assoc_bindings.push(("Output".to_owned(), r));
        }
        Self {
            path: vec![tag.to_owned()],
            is_global: false,
            args: params,
            is_ref: false,
            is_mut_ref: false,
            is_raw_ptr: false,
            outer_wrapper: OuterWrapper::None,
            wrapper_layers: 0,
            ref_depth: 0,
            is_array: false,
            array_len: None,
            is_impl_trait: false,
            is_dyn_trait: false,
            assoc_bindings,
            origin: None,
        }
    }

    pub(crate) fn async_closure(params: Vec<TypeExpr>, ret: Option<TypeExpr>) -> Self {
        Self::callable_ty("(async closure)", params, ret)
    }

    pub(crate) fn fn_ptr(params: Vec<TypeExpr>, ret: Option<TypeExpr>) -> Self {
        Self::callable_ty("(fn)", params, ret)
    }

    #[inline]
    pub(crate) fn head_name(&self) -> Option<&str> {
        self.path.last().map(String::as_str)
    }

    #[inline]
    pub(crate) fn is_tuple(&self) -> bool {
        self.path.len() == 1 && self.path[0] == "(tuple)"
    }

    #[inline]
    pub(crate) fn is_slice(&self) -> bool {
        self.path.len() == 1 && self.path[0] == "slice"
    }

    #[inline]
    pub(crate) fn is_closure(&self) -> bool {
        self.path.len() == 1 && matches!(self.path[0].as_str(), "(closure)" | "(async closure)")
    }

    #[inline]
    pub(crate) fn is_async_closure(&self) -> bool {
        self.path.len() == 1 && self.path[0] == "(async closure)"
    }

    #[inline]
    pub(crate) fn is_fn_ptr(&self) -> bool {
        self.path.len() == 1 && self.path[0] == "(fn)"
    }

    #[inline]
    pub(crate) fn is_callable_sig(&self) -> bool {
        self.is_closure()
            || self.is_fn_ptr()
            || ((self.is_impl_trait || self.is_dyn_trait)
                && matches!(
                    self.head_name(),
                    Some("Fn" | "FnMut" | "FnOnce" | "AsyncFn" | "AsyncFnMut" | "AsyncFnOnce")
                ))
    }

    #[inline]
    pub(crate) fn callable_output(&self) -> Option<&TypeExpr> {
        self.assoc_bindings
            .iter()
            .find(|(k, _)| k == "Output")
            .map(|(_, v)| v)
    }

    /// Format this type expression as clean human-readable Rust syntax (for Hover & Inlay Hints).
    pub fn display_string(&self) -> String {
        let mut prefix = String::new();
        if self.is_ref {
            prefix.push('&');
            if self.is_mut_ref {
                prefix.push_str("mut ");
            }
        }
        if self.is_closure() {
            let params: Vec<String> = self.args.iter().map(Self::display_string).collect();
            let trait_kw = if self.is_async_closure() {
                "AsyncFn"
            } else {
                "Fn"
            };
            let ret = self.callable_output().map(Self::display_string);
            return match ret {
                Some(r) if !r.is_empty() && r != "()" => {
                    format!("{prefix}impl {trait_kw}({}) -> {r}", params.join(", "))
                }
                _ => format!("{prefix}impl {trait_kw}({})", params.join(", ")),
            };
        }
        if self.is_fn_ptr() {
            let params: Vec<String> = self.args.iter().map(Self::display_string).collect();
            let ret = self.callable_output().map(Self::display_string);
            return match ret {
                Some(r) if !r.is_empty() && r != "()" => {
                    format!("{prefix}fn({}) -> {r}", params.join(", "))
                }
                _ => format!("{prefix}fn({})", params.join(", ")),
            };
        }
        if self.is_impl_trait {
            prefix.push_str("impl ");
        } else if self.is_dyn_trait {
            prefix.push_str("dyn ");
        }
        if (self.is_impl_trait || self.is_dyn_trait)
            && matches!(
                self.head_name(),
                Some("Fn" | "FnMut" | "FnOnce" | "AsyncFn" | "AsyncFnMut" | "AsyncFnOnce")
            )
            && (!self.args.is_empty() || self.callable_output().is_some())
        {
            let head = self.head_name().unwrap_or("Fn");
            let params: Vec<String> = self.args.iter().map(Self::display_string).collect();
            let ret = self.callable_output().map(Self::display_string);
            return match ret {
                Some(r) if !r.is_empty() && r != "()" => {
                    format!("{prefix}{head}({}) -> {r}", params.join(", "))
                }
                _ => format!("{prefix}{head}({})", params.join(", ")),
            };
        }
        if self.is_tuple() {
            let elems: Vec<String> = self.args.iter().map(Self::display_string).collect();
            return format!("{prefix}({})", elems.join(", "));
        }
        if self.is_slice() {
            let inner = self
                .args
                .first()
                .map(Self::display_string)
                .unwrap_or_else(|| "_".to_owned());
            return format!("{prefix}[{inner}]");
        }
        let head = self.head_name().unwrap_or("_");
        let mut body = head.to_owned();
        if !self.args.is_empty() || !self.assoc_bindings.is_empty() {
            let mut parts: Vec<String> = self.args.iter().map(Self::display_string).collect();
            for (k, v) in &self.assoc_bindings {
                parts.push(format!("{k} = {}", v.display_string()));
            }
            body.push('<');
            body.push_str(&parts.join(", "));
            body.push('>');
        }
        format!("{prefix}{body}")
    }

    /// Collision-free structural cache key that preserves full module path segments,
    /// global prefix, wrapper/array/trait flags, and cross-module `origin` (unlike
    /// `display_string()`, which intentionally strips module qualifiers for compact UI labels).
    pub(crate) fn cache_key(&self) -> String {
        let mut out = String::with_capacity(24);
        self.write_cache_key(&mut out);
        out
    }

    fn write_cache_key(&self, out: &mut String) {
        use std::fmt::Write;
        let mut wbits = self.effective_wrapper_layers();
        while wbits != 0 {
            match OuterWrapper::from_bits(wbits) {
                OuterWrapper::None => {}
                OuterWrapper::SharedRef => out.push('&'),
                OuterWrapper::MutableRef => out.push_str("&mut "),
                OuterWrapper::ConstPtr => out.push_str("*const "),
                OuterWrapper::MutablePtr => out.push_str("*mut "),
            }
            wbits >>= 3;
        }
        if self.is_impl_trait {
            out.push_str("impl ");
        }
        if self.is_dyn_trait {
            out.push_str("dyn ");
        }
        if self.is_array {
            if let Some(n) = self.array_len {
                let _ = write!(out, "arr[{n}]!");
            } else {
                out.push_str("arr!");
            }
        }
        if self.is_global {
            out.push_str("::");
        }
        for (idx, seg) in self.path.iter().enumerate() {
            if idx > 0 {
                out.push_str("::");
            }
            out.push_str(seg);
        }
        if let Some((cid, mid)) = self.origin {
            let _ = write!(out, "@{cid}:{mid}");
        }
        if !self.args.is_empty() || !self.assoc_bindings.is_empty() {
            out.push('<');
            for (idx, a) in self.args.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                a.write_cache_key(out);
            }
            for (k, v) in &self.assoc_bindings {
                out.push(';');
                out.push_str(k);
                out.push('=');
                v.write_cache_key(out);
            }
            out.push('>');
        }
    }

    /// Substitute named generic parameters (`T -> User`, `Self -> MyStruct<User>`) recursively.
    pub(crate) fn substitute_params(
        &self,
        subst: &rustc_hash::FxHashMap<String, TypeExpr>,
    ) -> TypeExpr {
        if self.path.len() == 1
            && !self.is_global
            && let Some(rep) = subst.get(&self.path[0])
        {
            let mut out = rep.clone();
            out.prepend_wrappers_from(self);
            return out;
        }
        if self.path.len() == 2
            && !self.is_global
            && self.path[0] == "Self"
            && let Some(rep) = subst.get(&format!("Self::{}", self.path[1]))
        {
            let mut out = rep.clone();
            out.prepend_wrappers_from(self);
            return out;
        }
        if self.path.len() >= 2
            && !self.is_global
            && self.path[0] != "Self"
            && let Some(rep) = subst.get(&self.path[0])
            && rep.path.len() == 1
            && !rep.is_ref
            && !rep.is_raw_ptr
            && !rep.is_tuple()
            && !rep.is_slice()
            && !rep.is_impl_trait
            && !rep.is_dyn_trait
            && rep.assoc_bindings.is_empty()
            && rep.args.is_empty()
        {
            let mut new_path = self.path.clone();
            new_path[0] = rep.path[0].clone();
            return self.substitute_params_with_path(new_path, subst);
        }
        self.substitute_params_with_path(self.path.clone(), subst)
    }

    fn substitute_params_with_path(
        &self,
        path: Vec<String>,
        subst: &rustc_hash::FxHashMap<String, TypeExpr>,
    ) -> TypeExpr {
        TypeExpr {
            path,
            is_global: self.is_global,
            args: self
                .args
                .iter()
                .map(|a| a.substitute_params(subst))
                .collect(),
            is_ref: self.is_ref,
            is_mut_ref: self.is_mut_ref,
            is_raw_ptr: self.is_raw_ptr,
            outer_wrapper: self.effective_outer_wrapper(),
            wrapper_layers: self.effective_wrapper_layers(),
            ref_depth: self.ref_depth,
            is_array: self.is_array,
            array_len: self.array_len,
            is_impl_trait: self.is_impl_trait,
            is_dyn_trait: self.is_dyn_trait,
            assoc_bindings: self
                .assoc_bindings
                .iter()
                .map(|(k, v)| (k.clone(), v.substitute_params(subst)))
                .collect(),
            origin: self.origin,
        }
    }

    /// Peel transparent smart-pointer / guard wrappers (`Box<T>`, `Arc<T>`, `Rc<T>`, `Pin<T>`,
    /// `Ref<'_, T>`, `MutexGuard<'_, T>`, `Cow<'_, T>`, etc.) for Deref method & field lookup.
    pub(crate) fn peel_smart_ptr(&self) -> &TypeExpr {
        let mut cur = self;
        for _ in 0..8 {
            let Some(head) = cur.head_name() else {
                break;
            };
            if crate::std_tables::is_transparent_smart_ptr(head, true)
                && let Some(inner) = cur.args.first()
            {
                cur = inner;
            } else {
                break;
            }
        }
        cur
    }

    /// Peel `?` / `.unwrap()` / `.expect()` containers (`Result<T, E>`, `Option<T>`, `ControlFlow`).
    pub(crate) fn peel_try(&self) -> &TypeExpr {
        let cur = self.peel_smart_ptr();
        if let Some(head) = cur.head_name()
            && matches!(head, "Result" | "Option" | "ControlFlow" | "Poll")
            && let Some(inner) = cur.args.first()
        {
            return inner;
        }
        cur
    }

    /// Compute the `?` (`Try::Output`) result type for `self`:
    /// - `ControlFlow<B, C>` -> `C` (or default `()` for 1-arg `ControlFlow<B>`)
    /// - `Poll<Result<T, E>>` -> `Poll<T>` and `Poll<Option<Result<T, E>>>` -> `Poll<Option<T>>`
    /// - `Result<T, E>`, `Option<T>`, other `Poll<T>` -> `args[0]` via `peel_try()`.
    pub(crate) fn peel_try_output(&self) -> TypeExpr {
        let cur = self.peel_smart_ptr();
        match cur.head_name() {
            Some("ControlFlow") => cur
                .args
                .get(1)
                .cloned()
                .unwrap_or_else(|| TypeExpr::simple("()")),
            Some("Poll") => {
                if let Some(inner) = cur.args.first() {
                    let inner_p = inner.peel_smart_ptr();
                    if inner_p.head_name() == Some("Result")
                        && let Some(ok_ty) = inner_p.args.first()
                    {
                        let mut out = cur.clone();
                        out.args = vec![ok_ty.clone()];
                        return out;
                    }
                    if inner_p.head_name() == Some("Option")
                        && let Some(opt_inner) = inner_p.args.first()
                    {
                        let opt_p = opt_inner.peel_smart_ptr();
                        if opt_p.head_name() == Some("Result")
                            && let Some(ok_ty) = opt_p.args.first()
                        {
                            let mut new_opt = inner_p.clone();
                            new_opt.args = vec![ok_ty.clone()];
                            let mut out = cur.clone();
                            out.args = vec![new_opt];
                            return out;
                        }
                    }
                }
                self.peel_try().clone()
            }
            _ => self.peel_try().clone(),
        }
    }

    /// Replace occurrences of `Self` anywhere in this type expression with `self_ty`.
    pub(crate) fn substitute_self(&self, self_ty: &TypeExpr) -> TypeExpr {
        if self.path.len() == 1 && self.path[0] == "Self" {
            let mut out = self_ty.clone();
            out.prepend_wrappers_from(self);
            return out;
        }
        TypeExpr {
            path: self.path.clone(),
            is_global: self.is_global,
            args: self
                .args
                .iter()
                .map(|a| a.substitute_self(self_ty))
                .collect(),
            is_ref: self.is_ref,
            is_mut_ref: self.is_mut_ref,
            is_raw_ptr: self.is_raw_ptr,
            outer_wrapper: self.effective_outer_wrapper(),
            wrapper_layers: self.effective_wrapper_layers(),
            ref_depth: self.ref_depth,
            is_array: self.is_array,
            array_len: self.array_len,
            is_impl_trait: self.is_impl_trait,
            is_dyn_trait: self.is_dyn_trait,
            assoc_bindings: self
                .assoc_bindings
                .iter()
                .map(|(k, v)| (k.clone(), v.substitute_self(self_ty)))
                .collect(),
            origin: self.origin,
        }
    }

    /// Zero-allocation, zero-I/O recursive stamping of defining `(crate_id, owner_mod)` onto
    /// concrete type nodes whose `origin` is unset and whose name is not a generic parameter.
    pub(crate) fn stamp_origin_with<F>(&mut self, crate_id: u16, owner_mod: u32, is_param: &F)
    where
        F: Fn(&str) -> bool,
    {
        for arg in &mut self.args {
            arg.stamp_origin_with(crate_id, owner_mod, is_param);
        }
        for (_, v) in &mut self.assoc_bindings {
            v.stamp_origin_with(crate_id, owner_mod, is_param);
        }
        if self.origin.is_some()
            || self.path.is_empty()
            || self.is_tuple()
            || self.is_slice()
            || self.is_closure()
            || self.is_fn_ptr()
            || self.is_callable_sig()
        {
            return;
        }
        if !self.is_global && self.path.len() == 1 {
            let h = self.path[0].as_str();
            if h == "_" || h == "Self" || is_primitive_type(h) || is_param(h) {
                return;
            }
        }
        self.origin = Some((crate_id, owner_mod));
    }
}

/// Returns `true` if `s` is a Rust primitive type name (including `()` and `!`).
#[inline]
pub(crate) fn is_primitive_type(s: &str) -> bool {
    matches!(
        s,
        "bool"
            | "char"
            | "str"
            | "u8"
            | "u16"
            | "u32"
            | "u64"
            | "u128"
            | "usize"
            | "i8"
            | "i16"
            | "i32"
            | "i64"
            | "i128"
            | "isize"
            | "f16"
            | "f32"
            | "f64"
            | "f128"
            | "()"
            | "!"
    )
}

/// Parse a Rust type expression snippet (e.g. `&'a mut io::Result<Arc<Foo>>`).
pub(crate) fn parse_type_expr(src: &str) -> Option<TypeExpr> {
    let toks = lex_non_trivia(src);
    parse_type_from_toks(&toks)
}

fn parse_type_from_toks(toks: &[Tok<'_>]) -> Option<TypeExpr> {
    let (ty, _) = parse_type_at(toks, 0)?;
    Some(ty)
}

fn parse_array_len_after_semi(toks: &[Tok<'_>]) -> (bool, Option<u64>) {
    let mut depth = DelimDepth::default();
    let mut semi_idx = None;
    for (idx, tok) in toks.iter().enumerate() {
        if tok.kind == SyntaxKind::SEMICOLON && depth.is_zero() {
            semi_idx = Some(idx);
            break;
        }
        depth.step(tok.kind);
    }
    let Some(si) = semi_idx else {
        return (false, None);
    };
    let after = &toks[si + 1..];
    if after.len() != 1 || after[0].kind != SyntaxKind::INT_NUMBER {
        return (true, None);
    }
    let raw = after[0].text.trim_end_matches("usize").replace('_', "");
    let parsed = if let Some(hex) = raw.strip_prefix("0x").or_else(|| raw.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).ok()
    } else if let Some(bin) = raw.strip_prefix("0b").or_else(|| raw.strip_prefix("0B")) {
        u64::from_str_radix(bin, 2).ok()
    } else if let Some(oct) = raw.strip_prefix("0o").or_else(|| raw.strip_prefix("0O")) {
        u64::from_str_radix(oct, 8).ok()
    } else {
        raw.parse::<u64>().ok()
    };
    (true, parsed)
}

fn parse_type_at(toks: &[Tok<'_>], mut i: usize) -> Option<(TypeExpr, usize)> {
    let mut prefix_wrappers = [OuterWrapper::None; 5];
    let mut prefix_len = 0usize;
    let mut extra_ref_depth = 0u8;
    let mut is_impl_trait = false;
    let mut is_dyn_trait = false;

    let apply_wrappers = |ty: &mut TypeExpr,
                          prefix_wrappers: &[OuterWrapper; 5],
                          prefix_len: usize,
                          extra_ref_depth: u8| {
        for &w in prefix_wrappers[..prefix_len].iter().rev() {
            ty.push_outer_wrapper(w);
        }
        if extra_ref_depth > 0 {
            ty.ref_depth = ty.ref_depth.saturating_add(extra_ref_depth);
        }
    };

    // Strip leading wrappers: `&`, `'a`, `mut`, `const`, `*`, `!`, `dyn`, `impl`, `for<'a>`
    // while recording every wrapper layer in exact outer-to-inner order so `&mut &T` vs
    // `&mut &mut T` and `& &mut T` preserve exact per-layer mutability!
    loop {
        if i >= toks.len() {
            return None;
        }
        match toks[i].kind {
            SyntaxKind::AMP => {
                let mut peek = i + 1;
                while peek < toks.len() && toks[peek].kind == SyntaxKind::LIFETIME_IDENT {
                    peek += 1;
                }
                let w = if peek < toks.len() && toks[peek].kind == SyntaxKind::MUT_KW {
                    OuterWrapper::MutableRef
                } else {
                    OuterWrapper::SharedRef
                };
                if prefix_len < 5 {
                    prefix_wrappers[prefix_len] = w;
                    prefix_len += 1;
                } else {
                    extra_ref_depth = extra_ref_depth.saturating_add(1);
                }
                i += 1;
            }
            SyntaxKind::STAR => {
                let w = if toks
                    .get(i + 1)
                    .is_some_and(|t| t.kind == SyntaxKind::MUT_KW)
                {
                    OuterWrapper::MutablePtr
                } else {
                    OuterWrapper::ConstPtr
                };
                if prefix_len < 5 {
                    prefix_wrappers[prefix_len] = w;
                    prefix_len += 1;
                }
                i += 1;
            }
            SyntaxKind::MUT_KW => {
                i += 1;
            }
            SyntaxKind::IMPL_KW => {
                is_impl_trait = true;
                i += 1;
            }
            SyntaxKind::DYN_KW => {
                is_dyn_trait = true;
                i += 1;
            }
            SyntaxKind::L_BRACK
                if (is_impl_trait || is_dyn_trait)
                    && i + 2 < toks.len()
                    && toks[i + 1].kind == SyntaxKind::CONST_KW
                    && toks[i + 2].kind == SyntaxKind::R_BRACK =>
            {
                i += 3;
            }
            SyntaxKind::LIFETIME_IDENT
            | SyntaxKind::CONST_KW
            | SyntaxKind::QUESTION
            | SyntaxKind::UNSAFE_KW => {
                i += 1;
            }
            SyntaxKind::EXTERN_KW => {
                i += 1;
                if i < toks.len() && toks[i].kind == SyntaxKind::STRING {
                    i += 1;
                }
            }
            SyntaxKind::BANG => {
                if !is_impl_trait
                    && !is_dyn_trait
                    && (i + 1 >= toks.len() || !is_path_ident_kind(toks[i + 1].kind))
                {
                    let mut nv = TypeExpr::simple("!");
                    apply_wrappers(&mut nv, &prefix_wrappers, prefix_len, extra_ref_depth);
                    return Some((nv, i + 1));
                }
                i += 1;
            }
            SyntaxKind::FN_KW => {
                i += 1;
                if i < toks.len() && toks[i].kind == SyntaxKind::L_PAREN {
                    let close_i =
                        find_matching_delim(toks, i, SyntaxKind::L_PAREN, SyntaxKind::R_PAREN);
                    let inner = &toks[i + 1..close_i.saturating_sub(1).max(i + 1)];
                    let mut params = Vec::new();
                    for part in split_top_level_commas(inner) {
                        if part.is_empty() {
                            continue;
                        }
                        // Support optional parameter names inside fn pointers: `fn(x: i32, bool)`
                        let ty_slice = if part.len() >= 3
                            && matches!(part[0].kind, SyntaxKind::IDENT | SyntaxKind::UNDERSCORE)
                            && part[1].kind == SyntaxKind::COLON
                        {
                            &part[2..]
                        } else {
                            part
                        };
                        if let Some(pty) = parse_type_from_toks(ty_slice) {
                            params.push(pty);
                        }
                    }
                    let mut next_i = close_i;
                    let ret = if next_i < toks.len() && toks[next_i].kind == SyntaxKind::THIN_ARROW
                    {
                        if let Some((rty, after_r)) = parse_type_at(toks, next_i + 1) {
                            next_i = after_r;
                            Some(rty)
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    let mut fp = TypeExpr::fn_ptr(params, ret);
                    apply_wrappers(&mut fp, &prefix_wrappers, prefix_len, extra_ref_depth);
                    return Some((fp, next_i));
                }
                return None;
            }
            SyntaxKind::FOR_KW => {
                i += 1;
                if i < toks.len() && toks[i].kind == SyntaxKind::L_ANGLE {
                    i = skip_angles(toks, i);
                }
            }
            SyntaxKind::L_PAREN => {
                // Unit `()`, parenthesized `(T)`, or real tuple `(A, B, ...)`.
                let close_i =
                    find_matching_delim(toks, i, SyntaxKind::L_PAREN, SyntaxKind::R_PAREN);
                let inner = &toks[i + 1..close_i.saturating_sub(1).max(i + 1)];
                if inner.is_empty() {
                    let mut u = TypeExpr::simple("()");
                    apply_wrappers(&mut u, &prefix_wrappers, prefix_len, extra_ref_depth);
                    return Some((u, close_i));
                }
                let parts = split_top_level_commas(inner);
                if parts.len() == 1 && !inner.last().is_some_and(|t| t.kind == SyntaxKind::COMMA) {
                    let mut single = parse_type_from_toks(parts[0])?;
                    apply_wrappers(&mut single, &prefix_wrappers, prefix_len, extra_ref_depth);
                    return Some((single, close_i));
                }
                let elems: Vec<TypeExpr> =
                    parts.into_iter().filter_map(parse_type_from_toks).collect();
                let mut tup = TypeExpr::tuple(elems);
                apply_wrappers(&mut tup, &prefix_wrappers, prefix_len, extra_ref_depth);
                return Some((tup, close_i));
            }
            SyntaxKind::L_BRACK => {
                // Slice `[T]` vs fixed-size array `[T; N]`.
                let close_i =
                    find_matching_delim(toks, i, SyntaxKind::L_BRACK, SyntaxKind::R_BRACK);
                let inner_toks = &toks[i + 1..close_i.saturating_sub(1).max(i + 1)];
                let (is_array, array_len) = parse_array_len_after_semi(inner_toks);
                if let Some((elem, _)) = parse_type_at(toks, i + 1) {
                    let mut sl = if is_array {
                        TypeExpr::array_with_len(elem, false, array_len)
                    } else {
                        TypeExpr::slice(elem, false)
                    };
                    apply_wrappers(&mut sl, &prefix_wrappers, prefix_len, extra_ref_depth);
                    return Some((sl, close_i));
                }
                return None;
            }
            SyntaxKind::UNDERSCORE => {
                let mut wc = TypeExpr::simple("_");
                apply_wrappers(&mut wc, &prefix_wrappers, prefix_len, extra_ref_depth);
                return Some((wc, i + 1));
            }
            _ => break,
        }
    }

    // Qualified associated type projection `<BaseTy as Trait>::Assoc<Args>` / `<BaseTy>::Assoc`
    // (e.g. `Query<'q, DB, <DB as Database>::Arguments<'q>>`).
    if i < toks.len() && toks[i].kind == SyntaxKind::L_ANGLE {
        let close_i = skip_angles(toks, i);
        if close_i > i + 1
            && toks
                .get(close_i)
                .is_some_and(|t| t.kind == SyntaxKind::COLON2)
            && toks
                .get(close_i + 1)
                .is_some_and(|t| is_path_ident_kind(t.kind))
        {
            let inner = &toks[i + 1..close_i.saturating_sub(1)];
            let mut d = DelimDepth::default();
            let mut as_pos = None;
            for (idx, tok) in inner.iter().enumerate() {
                if d.is_zero() && tok.kind == SyntaxKind::AS_KW {
                    as_pos = Some(idx);
                    break;
                }
                d.step(tok.kind);
            }
            let base_slice = as_pos.map_or(inner, |ap| &inner[..ap]);
            let mut proj_path: Vec<String> = parse_type_from_toks(base_slice)
                .filter(|bt| !bt.path.is_empty() && !bt.is_tuple() && !bt.is_slice())
                .map(|bt| bt.path)
                .unwrap_or_else(|| vec!["_".to_owned()]);
            let mut k = close_i + 1;
            while k < toks.len() && is_path_ident_kind(toks[k].kind) {
                proj_path.push(strip_raw_ident(toks[k].text).to_owned());
                k += 1;
                if k < toks.len()
                    && toks[k].kind == SyntaxKind::COLON2
                    && toks.get(k + 1).is_some_and(|t| is_path_ident_kind(t.kind))
                {
                    k += 1;
                    continue;
                }
                break;
            }
            let mut gat_args = Vec::new();
            let mut gat_assoc = Vec::new();
            if k < toks.len() && toks[k].kind == SyntaxKind::L_ANGLE {
                let gclose = skip_angles(toks, k);
                let ginner_end = gclose.saturating_sub(1);
                for slice in split_top_level_commas(&toks[k + 1..ginner_end.max(k + 1)]) {
                    if slice.is_empty()
                        || (slice.len() == 1 && slice[0].kind == SyntaxKind::LIFETIME_IDENT)
                    {
                        continue;
                    }
                    if slice.len() >= 3
                        && slice[0].kind == SyntaxKind::IDENT
                        && slice[1].kind == SyntaxKind::EQ
                    {
                        if let Some(rhs_ty) = parse_type_from_toks(&slice[2..]) {
                            gat_assoc.push((strip_raw_ident(slice[0].text).to_owned(), rhs_ty));
                        }
                    } else if let Some(arg_ty) = parse_type_from_toks(slice) {
                        gat_args.push(arg_ty);
                    }
                }
                k = gclose;
            }
            let mut te = TypeExpr {
                path: proj_path,
                is_global: false,
                args: gat_args,
                is_ref: false,
                is_mut_ref: false,
                is_raw_ptr: false,
                outer_wrapper: OuterWrapper::None,
                wrapper_layers: 0,
                ref_depth: 0,
                is_array: false,
                array_len: None,
                is_impl_trait,
                is_dyn_trait,
                assoc_bindings: gat_assoc,
                origin: None,
            };
            apply_wrappers(&mut te, &prefix_wrappers, prefix_len, extra_ref_depth);
            return Some((te, k));
        }
    }

    let mut is_global = false;
    if i < toks.len() && toks[i].kind == SyntaxKind::COLON2 {
        is_global = true;
        i += 1;
    }

    let mut path = Vec::new();
    while i < toks.len() && is_path_ident_kind(toks[i].kind) {
        path.push(strip_raw_ident(toks[i].text).to_owned());
        i += 1;
        if i < toks.len() && toks[i].kind == SyntaxKind::COLON2 {
            if toks.get(i + 1).is_some_and(|t| is_path_ident_kind(t.kind)) {
                i += 1;
                continue;
            } else if toks
                .get(i + 1)
                .is_some_and(|t| t.kind == SyntaxKind::L_ANGLE)
            {
                i += 1;
                break;
            }
        }
        break;
    }

    if path.is_empty() {
        return None;
    }

    // Parse optional generic type arguments `<...>` AND associated type bindings `Item = Foo`.
    let mut args = Vec::new();
    let mut assoc_bindings = Vec::new();
    if i < toks.len() && toks[i].kind == SyntaxKind::L_ANGLE {
        let close_i = skip_angles(toks, i);
        let inner_end = close_i.saturating_sub(1);
        for slice in split_top_level_commas(&toks[i + 1..inner_end.max(i + 1)]) {
            if slice.is_empty() || (slice.len() == 1 && slice[0].kind == SyntaxKind::LIFETIME_IDENT)
            {
                continue;
            }
            if slice.len() >= 3
                && slice[0].kind == SyntaxKind::IDENT
                && slice[1].kind == SyntaxKind::EQ
            {
                if let Some(rhs_ty) = parse_type_from_toks(&slice[2..]) {
                    assoc_bindings.push((strip_raw_ident(slice[0].text).to_owned(), rhs_ty));
                }
            } else if let Some(arg_ty) = parse_type_from_toks(slice) {
                args.push(arg_ty);
            }
        }
        i = close_i;
    } else if i < toks.len() && toks[i].kind == SyntaxKind::L_PAREN {
        // Parenthesized Fn-trait sugar (`impl Fn(Clause) -> u64`, `dyn FnMut(&str) -> bool`)
        let close_i = find_matching_delim(toks, i, SyntaxKind::L_PAREN, SyntaxKind::R_PAREN);
        let inner = &toks[i + 1..close_i.saturating_sub(1).max(i + 1)];
        for slice in split_top_level_commas(inner) {
            if let Some(arg_ty) = parse_type_from_toks(slice) {
                args.push(arg_ty);
            }
        }
        i = close_i;
        if i < toks.len() && toks[i].kind == SyntaxKind::THIN_ARROW {
            if let Some((ret_ty, after_r)) = parse_type_at(toks, i + 1) {
                assoc_bindings.push(("Output".to_owned(), ret_ty));
                i = after_r;
            }
        } else {
            assoc_bindings.push(("Output".to_owned(), TypeExpr::simple("()")));
        }
    }

    let mut out = TypeExpr {
        path,
        is_global,
        args,
        is_ref: false,
        is_mut_ref: false,
        is_raw_ptr: false,
        outer_wrapper: OuterWrapper::None,
        wrapper_layers: 0,
        ref_depth: 0,
        is_array: false,
        array_len: None,
        is_impl_trait,
        is_dyn_trait,
        assoc_bindings,
        origin: None,
    };
    apply_wrappers(&mut out, &prefix_wrappers, prefix_len, extra_ref_depth);
    Some((out, i))
}

fn find_matching_delim(
    toks: &[Tok<'_>],
    start: usize,
    open: SyntaxKind,
    close: SyntaxKind,
) -> usize {
    let mut depth = 0i32;
    let mut i = start;
    while i < toks.len() {
        if toks[i].kind == open {
            depth += 1;
        } else if toks[i].kind == close {
            depth -= 1;
            if depth <= 0 {
                return i + 1;
            }
        }
        i += 1;
    }
    toks.len()
}

fn split_top_level_tok<'a, 'b>(toks: &'a [Tok<'b>], sep: SyntaxKind) -> Vec<&'a [Tok<'b>]> {
    let mut parts = Vec::new();
    let mut depth = DelimDepth::default();
    let mut start = 0usize;
    for (i, t) in toks.iter().enumerate() {
        if depth.is_zero() && t.kind == sep {
            if start < i {
                parts.push(&toks[start..i]);
            }
            start = i + 1;
        } else {
            depth.step(t.kind);
        }
    }
    if start < toks.len() {
        parts.push(&toks[start..]);
    }
    parts
}

fn split_top_level_commas<'a, 'b>(toks: &'a [Tok<'b>]) -> Vec<&'a [Tok<'b>]> {
    split_top_level_tok(toks, SyntaxKind::COMMA)
}

fn split_top_level_plus<'a, 'b>(toks: &'a [Tok<'b>]) -> Vec<&'a [Tok<'b>]> {
    split_top_level_tok(toks, SyntaxKind::PLUS)
}

/// Structured trait bound (e.g. `Iterator<Item = User>`, `FnMut(&User) -> bool`, `std::fmt::Display`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ParsedTraitBound {
    pub trait_path: Vec<String>,
    pub is_global: bool,
    pub args: Vec<TypeExpr>,
    pub assoc_bindings: Vec<(String, TypeExpr)>,
    /// Populated for `Fn(A, B) -> R` / `FnMut(...)` / `FnOnce(...)` bounds.
    pub fn_inputs: Option<Vec<TypeExpr>>,
    pub fn_output: Option<TypeExpr>,
}

impl ParsedTraitBound {
    #[inline]
    pub(crate) fn head_name(&self) -> Option<&str> {
        self.trait_path.last().map(String::as_str)
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct ParsedGenericParam {
    pub name: String,
    pub bounds: Vec<ParsedTraitBound>,
    pub default: Option<TypeExpr>,
}

#[derive(Clone, Debug)]
pub(crate) struct ParsedWherePred {
    pub bounded_ty: TypeExpr,
    pub bounds: Vec<ParsedTraitBound>,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct ParsedGenerics {
    pub type_params: Vec<ParsedGenericParam>,
    pub where_preds: Vec<ParsedWherePred>,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) enum ReceiverKind {
    #[default]
    None,
    Value,
    SharedRef,
    MutRef,
    Explicit,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct ParsedFnSig {
    pub is_async: bool,
    pub receiver_kind: ReceiverKind,
    pub generics: ParsedGenerics,
    pub params: Vec<(String, TypeExpr)>,
    pub ret_ty: Option<TypeExpr>,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct ParsedTraitHeader {
    pub generics: ParsedGenerics,
    pub super_bounds: Vec<ParsedTraitBound>,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct ParsedFullImpl {
    pub generics: ParsedGenerics,
    pub trait_ty: Option<TypeExpr>,
    pub self_ty: Option<TypeExpr>,
    pub is_negative: bool,
}

fn parse_trait_bound_slice(mut slice: &[Tok<'_>]) -> Option<ParsedTraitBound> {
    // Unwrap balanced parenthesized trait bounds such as `type Out: (Right) + (Send);`.
    while slice.len() >= 2
        && slice[0].kind == SyntaxKind::L_PAREN
        && find_matching_delim(slice, 0, SyntaxKind::L_PAREN, SyntaxKind::R_PAREN) == slice.len()
    {
        slice = &slice[1..slice.len() - 1];
    }
    let mut i = 0;
    while i < slice.len() {
        match slice[i].kind {
            SyntaxKind::QUESTION => return None, // skip `?Sized`
            SyntaxKind::LIFETIME_IDENT => {
                if slice.len() == 1 {
                    return None;
                }
                i += 1;
            }
            SyntaxKind::FOR_KW => {
                i += 1;
                if i < slice.len() && slice[i].kind == SyntaxKind::L_ANGLE {
                    i = skip_angles(slice, i);
                }
            }
            SyntaxKind::L_BRACK
                if i + 2 < slice.len()
                    && slice[i + 1].kind == SyntaxKind::CONST_KW
                    && slice[i + 2].kind == SyntaxKind::R_BRACK =>
            {
                i += 3;
            }
            SyntaxKind::TILDE | SyntaxKind::CONST_KW | SyntaxKind::ASYNC_KW => i += 1,
            _ => break,
        }
    }
    if i >= slice.len() {
        return None;
    }

    let mut is_global = false;
    if slice[i].kind == SyntaxKind::COLON2 {
        is_global = true;
        i += 1;
    }
    let mut path = Vec::new();
    while i < slice.len() && is_path_ident_kind(slice[i].kind) {
        path.push(strip_raw_ident(slice[i].text).to_owned());
        i += 1;
        if i + 1 < slice.len()
            && slice[i].kind == SyntaxKind::COLON2
            && is_path_ident_kind(slice[i + 1].kind)
        {
            i += 1;
            continue;
        }
        break;
    }
    if path.is_empty() {
        return None;
    }

    let mut args = Vec::new();
    let mut assoc_bindings = Vec::new();
    let mut fn_inputs = None;
    let mut fn_output = None;

    if i < slice.len() && slice[i].kind == SyntaxKind::L_ANGLE {
        let close_i = skip_angles(slice, i);
        let inner_end = close_i.saturating_sub(1);
        for part in split_top_level_commas(&slice[i + 1..inner_end.max(i + 1)]) {
            if part.is_empty() || (part.len() == 1 && part[0].kind == SyntaxKind::LIFETIME_IDENT) {
                continue;
            }
            if part.len() >= 3
                && part[0].kind == SyntaxKind::IDENT
                && part[1].kind == SyntaxKind::EQ
            {
                if let Some(rhs) = parse_type_from_toks(&part[2..]) {
                    assoc_bindings.push((strip_raw_ident(part[0].text).to_owned(), rhs));
                }
            } else if let Some(ty) = parse_type_from_toks(part) {
                args.push(ty);
            }
        }
    } else if i < slice.len() && slice[i].kind == SyntaxKind::L_PAREN {
        // Parenthesized Fn-trait sugar: `FnMut(&User, usize) -> bool`
        let close_i = find_matching_delim(slice, i, SyntaxKind::L_PAREN, SyntaxKind::R_PAREN);
        let inner = &slice[i + 1..close_i.saturating_sub(1).max(i + 1)];
        let inputs: Vec<TypeExpr> = split_top_level_commas(inner)
            .into_iter()
            .filter_map(parse_type_from_toks)
            .collect();
        fn_inputs = Some(inputs);
        if close_i < slice.len() && slice[close_i].kind == SyntaxKind::THIN_ARROW {
            fn_output = parse_type_from_toks(&slice[close_i + 1..]);
        } else {
            fn_output = Some(TypeExpr::simple("()"));
        }
    }

    Some(ParsedTraitBound {
        trait_path: path,
        is_global,
        args,
        assoc_bindings,
        fn_inputs,
        fn_output,
    })
}

fn parse_bound_list(slice: &[Tok<'_>]) -> Vec<ParsedTraitBound> {
    split_top_level_plus(slice)
        .into_iter()
        .filter_map(parse_trait_bound_slice)
        .collect()
}

/// Parse trait bounds from a trait associated type signature (`type Data: Buf + Send = ...;`,
/// `type Gat<T: Clone>: Iterator<Item = T> + Send where T: Sync;`).
pub fn parse_assoc_type_bounds(sig: &str) -> Vec<ParsedTraitBound> {
    let toks = lex_non_trivia(sig);
    let mut i = toks
        .iter()
        .position(|t| t.kind == SyntaxKind::TYPE_KW)
        .map_or(0, |pos| pos + 1);
    if i < toks.len() && is_path_ident_kind(toks[i].kind) {
        i += 1;
        if i < toks.len() && toks[i].kind == SyntaxKind::L_ANGLE {
            i = skip_angles(&toks, i);
        }
    }
    // Locate the declaration-level `:` before top-level `=`, `where`, or `;`.
    let mut depth = DelimDepth::default();
    let mut colon_idx = None;
    while i < toks.len() {
        let k = toks[i].kind;
        if depth.is_zero() {
            if k == SyntaxKind::COLON {
                colon_idx = Some(i);
                break;
            }
            if matches!(
                k,
                SyntaxKind::EQ | SyntaxKind::WHERE_KW | SyntaxKind::SEMICOLON
            ) {
                return Vec::new();
            }
        }
        depth.step(k);
        i += 1;
    }
    let Some(ci) = colon_idx else {
        return Vec::new();
    };
    let rest = &toks[ci + 1..];
    // Truncate at top-level `=`, `where`, or `;` without being tripped by `<Item = ...>`.
    let mut bound_depth = DelimDepth::default();
    let mut end = rest.len();
    for (idx, t) in rest.iter().enumerate() {
        if bound_depth.is_zero()
            && matches!(
                t.kind,
                SyntaxKind::EQ | SyntaxKind::WHERE_KW | SyntaxKind::SEMICOLON
            )
        {
            end = idx;
            break;
        }
        bound_depth.step(t.kind);
    }
    let slice = &rest[..end];
    if slice.is_empty() {
        return Vec::new();
    }
    parse_bound_list(slice)
}

fn parse_generic_param_list(
    toks: &[Tok<'_>],
    open_angle: usize,
) -> (Vec<ParsedGenericParam>, usize) {
    if open_angle >= toks.len() || toks[open_angle].kind != SyntaxKind::L_ANGLE {
        return (Vec::new(), open_angle);
    }
    let close_i = skip_angles(toks, open_angle);
    let inner_end = close_i.saturating_sub(1);
    let mut params = Vec::new();

    for raw_part in split_top_level_commas(&toks[open_angle + 1..inner_end.max(open_angle + 1)]) {
        // Skip leading outer attributes on generic parameters (e.g. Rust stdlib
        // `pub struct Vec<T, #[unstable(...)] A: Allocator = Global>`).
        let mut pstart = 0usize;
        while pstart + 1 < raw_part.len()
            && raw_part[pstart].kind == SyntaxKind::POUND
            && raw_part[pstart + 1].kind == SyntaxKind::L_BRACK
        {
            pstart = find_matching_delim(
                raw_part,
                pstart + 1,
                SyntaxKind::L_BRACK,
                SyntaxKind::R_BRACK,
            );
        }
        let part = &raw_part[pstart..];
        if part.is_empty() {
            continue;
        }
        // Skip lifetime params (`'a`) and `const N: usize`
        if matches!(
            part[0].kind,
            SyntaxKind::LIFETIME_IDENT | SyntaxKind::CONST_KW
        ) {
            continue;
        }
        if part[0].kind != SyntaxKind::IDENT {
            continue;
        }
        let name = strip_raw_ident(part[0].text).to_owned();
        let mut bounds = Vec::new();
        let mut default = None;
        let mut colon_pos = None;
        let mut eq_pos = None;
        let mut depth = DelimDepth::default();
        for (k, tk) in part.iter().enumerate().skip(1) {
            if depth.is_zero() {
                if tk.kind == SyntaxKind::COLON && colon_pos.is_none() && eq_pos.is_none() {
                    colon_pos = Some(k);
                } else if tk.kind == SyntaxKind::EQ && eq_pos.is_none() {
                    eq_pos = Some(k);
                }
            }
            depth.step(tk.kind);
        }
        if let Some(cp) = colon_pos {
            let b_end = eq_pos.unwrap_or(part.len());
            bounds = parse_bound_list(&part[cp + 1..b_end]);
        }
        if let Some(ep) = eq_pos {
            default = parse_type_from_toks(&part[ep + 1..]);
        }
        params.push(ParsedGenericParam {
            name,
            bounds,
            default,
        });
    }
    (params, close_i)
}

fn parse_where_clause_toks(toks: &[Tok<'_>], where_pos: usize) -> Vec<ParsedWherePred> {
    if where_pos >= toks.len() || toks[where_pos].kind != SyntaxKind::WHERE_KW {
        return Vec::new();
    }
    let mut end = where_pos + 1;
    let mut depth = DelimDepth::default();
    while end < toks.len() {
        if depth.is_zero()
            && matches!(
                toks[end].kind,
                SyntaxKind::L_CURLY | SyntaxKind::SEMICOLON | SyntaxKind::EQ
            )
        {
            break;
        }
        depth.step(toks[end].kind);
        end += 1;
    }

    let mut preds = Vec::new();
    for part in split_top_level_commas(&toks[where_pos + 1..end]) {
        // Find top-level `:` separating bounded type from bounds
        let mut depth = DelimDepth::default();
        let mut colon_pos = None;
        for (k, tk) in part.iter().enumerate() {
            if depth.is_zero() && tk.kind == SyntaxKind::COLON {
                colon_pos = Some(k);
                break;
            }
            depth.step(tk.kind);
        }
        if let Some(cp) = colon_pos
            && let Some(bounded_ty) = parse_type_from_toks(&part[..cp])
        {
            let bounds = parse_bound_list(&part[cp + 1..]);
            if !bounds.is_empty() {
                preds.push(ParsedWherePred { bounded_ty, bounds });
            }
        }
    }
    preds
}

fn find_top_level_where(toks: &[Tok<'_>], start: usize) -> Option<usize> {
    let mut depth = DelimDepth::default();
    for (i, t) in toks.iter().enumerate().skip(start) {
        if depth.is_zero() {
            if t.kind == SyntaxKind::WHERE_KW {
                return Some(i);
            }
            if matches!(t.kind, SyntaxKind::L_CURLY | SyntaxKind::SEMICOLON) {
                return None;
            }
        }
        depth.step(t.kind);
    }
    None
}

/// Structured result of parsing a callee path expression with optional turbofish on both
/// the qualifying type (`FxHashMap::<K, V>::default`) and trailing fn (`Foo::<A>::bar::<B>`).
pub(crate) struct ParsedCalleePath {
    pub segs: Vec<String>,
    pub is_global: bool,
    pub qual_type_args: Vec<TypeExpr>,
    pub fn_turbo_args: Vec<TypeExpr>,
}

/// Parse a Rust callee path expression with optional turbofish on both the qualifying type
/// segment (`FxHashMap::<K, V>::default`, `Arc::<[u8]>::new_uninit_slice`) and the trailing
/// function segment (`Foo::<A>::bar::<B>`).
pub(crate) fn parse_callee_path_with_edition(
    src: &str,
    edition: Edition,
) -> Option<ParsedCalleePath> {
    let toks = lex_non_trivia_with_edition(src, edition);
    if toks.is_empty() {
        return None;
    }
    let mut i = 0usize;
    let mut is_global = false;
    if toks[i].kind == SyntaxKind::COLON2 {
        is_global = true;
        i += 1;
    }
    let mut segs: Vec<String> = Vec::new();
    let mut qual_type_args: Vec<TypeExpr> = Vec::new();
    let mut fn_turbo_args: Vec<TypeExpr> = Vec::new();

    while i < toks.len() && is_path_ident_kind(toks[i].kind) {
        segs.push(strip_raw_ident(toks[i].text).to_owned());
        i += 1;
        let mut seg_args: Vec<TypeExpr> = Vec::new();
        let has_turbo_angle = i < toks.len()
            && ((toks[i].kind == SyntaxKind::COLON2
                && toks
                    .get(i + 1)
                    .is_some_and(|t| t.kind == SyntaxKind::L_ANGLE))
                || toks[i].kind == SyntaxKind::L_ANGLE);
        if has_turbo_angle {
            if toks[i].kind == SyntaxKind::COLON2 {
                i += 1;
            }
            let close_i = skip_angles(&toks, i);
            let inner_end = close_i.saturating_sub(1);
            for slice in split_top_level_commas(&toks[i + 1..inner_end.max(i + 1)]) {
                if slice.is_empty()
                    || (slice.len() == 1 && slice[0].kind == SyntaxKind::LIFETIME_IDENT)
                {
                    continue;
                }
                if slice.len() >= 3
                    && slice[0].kind == SyntaxKind::IDENT
                    && slice[1].kind == SyntaxKind::EQ
                {
                    continue;
                }
                if let Some(arg_ty) = parse_type_from_toks(slice) {
                    seg_args.push(arg_ty);
                }
            }
            i = close_i;
        }
        if i < toks.len()
            && toks[i].kind == SyntaxKind::COLON2
            && toks.get(i + 1).is_some_and(|t| is_path_ident_kind(t.kind))
        {
            if !seg_args.is_empty() {
                qual_type_args = seg_args;
            }
            i += 1;
            continue;
        }
        fn_turbo_args = seg_args;
        break;
    }
    if segs.is_empty() {
        return None;
    }
    Some(ParsedCalleePath {
        segs,
        is_global,
        qual_type_args,
        fn_turbo_args,
    })
}

/// Parse a full `fn` signature (async, generics, where clauses, parameters, return type).
pub(crate) fn parse_fn_sig(sig: &str) -> ParsedFnSig {
    let toks = lex_non_trivia(sig);
    let mut res = ParsedFnSig::default();
    let mut i = 0;

    while i < toks.len() {
        if toks[i].kind == SyntaxKind::ASYNC_KW {
            res.is_async = true;
        }
        if toks[i].kind == SyntaxKind::FN_KW {
            i += 2; // skip `fn` + name
            break;
        }
        i += 1;
    }

    if i < toks.len() && toks[i].kind == SyntaxKind::L_ANGLE {
        let (type_params, next) = parse_generic_param_list(&toks, i);
        res.generics.type_params = type_params;
        i = next;
    }

    if i < toks.len() && toks[i].kind == SyntaxKind::L_PAREN {
        let close_p = find_matching_delim(&toks, i, SyntaxKind::L_PAREN, SyntaxKind::R_PAREN);
        let inner = &toks[i + 1..close_p.saturating_sub(1).max(i + 1)];
        for (param_idx, part) in split_top_level_commas(inner).into_iter().enumerate() {
            if part.is_empty() {
                continue;
            }
            let mut depth = DelimDepth::default();
            let mut cp = None;
            for (k, tk) in part.iter().enumerate() {
                if depth.is_zero() && tk.kind == SyntaxKind::COLON {
                    cp = Some(k);
                    break;
                }
                depth.step(tk.kind);
            }
            let Some(cpos) = cp else {
                // Shorthand receiver `self` / `mut self` / `&self` / `&mut self` (no `:`).
                if param_idx == 0 && part.iter().any(|t| t.kind == SyntaxKind::SELF_KW) {
                    let has_amp = part.iter().any(|t| t.kind == SyntaxKind::AMP);
                    let has_mut = part.iter().any(|t| t.kind == SyntaxKind::MUT_KW);
                    res.receiver_kind = if has_amp {
                        if has_mut {
                            ReceiverKind::MutRef
                        } else {
                            ReceiverKind::SharedRef
                        }
                    } else {
                        ReceiverKind::Value
                    };
                }
                continue;
            };
            let pname = part[..cpos]
                .iter()
                .rev()
                .find(|t| matches!(t.kind, SyntaxKind::IDENT | SyntaxKind::SELF_KW))
                .map(|t| strip_raw_ident(t.text).to_owned())
                .unwrap_or_else(|| "_".to_owned());
            if param_idx == 0 && pname == "self" {
                res.receiver_kind = ReceiverKind::Explicit;
            }
            if let Some(pty) = parse_type_from_toks(&part[cpos + 1..]) {
                res.params.push((pname, pty));
            }
        }
        i = close_p;
    }

    let where_pos = find_top_level_where(&toks, i);
    if i < toks.len() && toks[i].kind == SyntaxKind::THIN_ARROW {
        let ret_end = where_pos.unwrap_or_else(|| {
            let mut e = i + 1;
            let mut depth = DelimDepth::default();
            while e < toks.len() {
                if depth.is_zero()
                    && matches!(toks[e].kind, SyntaxKind::L_CURLY | SyntaxKind::SEMICOLON)
                {
                    break;
                }
                depth.step(toks[e].kind);
                e += 1;
            }
            e
        });
        res.ret_ty = parse_type_from_toks(&toks[i + 1..ret_end]);
    }

    if let Some(wp) = where_pos {
        res.generics.where_preds = parse_where_clause_toks(&toks, wp);
    }
    res
}

/// Extract exact `(param_text, byte_start, byte_end)` parameter spans inside a `fn` (or tuple
/// struct/variant) signature string for LSP `textDocument/signatureHelp`.
///
/// When `strip_self` is `true` (dot-method calls `recv.foo(...)`), any leading `self` / `&self` /
/// `&mut self` / `self: Type` receiver parameter is omitted from the returned parameter list so
/// argument index `0` aligns with the first explicit argument.
pub(crate) fn extract_sig_param_spans(
    sig: &str,
    is_fn: bool,
    strip_self: bool,
) -> Vec<(String, u32, u32)> {
    let toks = lex_non_trivia(sig);
    let mut i = 0usize;
    if is_fn {
        let mut found_fn = false;
        while i < toks.len() {
            if toks[i].kind == SyntaxKind::FN_KW {
                i += 2; // skip `fn` + name
                found_fn = true;
                break;
            }
            i += 1;
        }
        if !found_fn {
            return Vec::new();
        }
        if i < toks.len() && toks[i].kind == SyntaxKind::L_ANGLE {
            let (_, next) = parse_generic_param_list(&toks, i);
            i = next;
        }
    } else {
        // Tuple struct or tuple enum variant: locate the first top-level `(` after optional generics.
        let mut depth = DelimDepth::default();
        while i < toks.len() {
            if depth.is_zero() && toks[i].kind == SyntaxKind::L_PAREN {
                break;
            }
            if depth.is_zero() && toks[i].kind == SyntaxKind::L_ANGLE {
                let (_, next) = parse_generic_param_list(&toks, i);
                i = next;
                continue;
            }
            depth.step(toks[i].kind);
            i += 1;
        }
    }

    if i >= toks.len() || toks[i].kind != SyntaxKind::L_PAREN {
        return Vec::new();
    }
    let close_p = find_matching_delim(&toks, i, SyntaxKind::L_PAREN, SyntaxKind::R_PAREN);
    let inner_end = close_p.saturating_sub(1).max(i + 1);
    let inner = &toks[i + 1..inner_end];

    let mut out = Vec::new();
    for (idx, part) in split_top_level_commas(inner).into_iter().enumerate() {
        if part.is_empty() {
            continue;
        }
        if strip_self && idx == 0 {
            // Check whether this first parameter is a receiver (`self`, `&self`, `&'a mut self`,
            // or `self: Pin<&mut Self>` — i.e., `SELF_KW` appears before any top-level `:`).
            let mut is_self_param = false;
            let mut depth = DelimDepth::default();
            for tk in part {
                if depth.is_zero() && tk.kind == SyntaxKind::COLON {
                    break;
                }
                if depth.is_zero() && tk.kind == SyntaxKind::SELF_KW {
                    is_self_param = true;
                    break;
                }
                depth.step(tk.kind);
            }
            if is_self_param {
                continue;
            }
        }
        let start = part[0].start;
        let end = part[part.len() - 1].end;
        if start < end && end <= sig.len() {
            out.push((sig[start..end].to_owned(), start as u32, end as u32));
        }
    }
    out
}

/// Parse a `trait` header (`pub trait Sub<T>: Super1 + Super2<Item = T> where ...`).
pub(crate) fn parse_trait_header(sig: &str) -> ParsedTraitHeader {
    let toks = lex_non_trivia(sig);
    let mut res = ParsedTraitHeader::default();
    let mut i = 0;
    while i < toks.len() {
        if toks[i].kind == SyntaxKind::TRAIT_KW {
            i += 2; // skip `trait` + name
            break;
        }
        i += 1;
    }
    if i < toks.len() && toks[i].kind == SyntaxKind::L_ANGLE {
        let (tp, next) = parse_generic_param_list(&toks, i);
        res.generics.type_params = tp;
        i = next;
    }
    let where_pos = find_top_level_where(&toks, i);
    if i < toks.len() && toks[i].kind == SyntaxKind::COLON {
        let b_end = where_pos.unwrap_or_else(|| {
            let mut e = i + 1;
            let mut depth = DelimDepth::default();
            while e < toks.len() {
                if depth.is_zero()
                    && matches!(toks[e].kind, SyntaxKind::L_CURLY | SyntaxKind::SEMICOLON)
                {
                    break;
                }
                depth.step(toks[e].kind);
                e += 1;
            }
            e
        });
        res.super_bounds = parse_bound_list(&toks[i + 1..b_end]);
    }
    if let Some(wp) = where_pos {
        res.generics.where_preds = parse_where_clause_toks(&toks, wp);
    }
    res
}

/// Parse an ADT (`struct` / `enum` / `union`) header's generic params + `where` clause + tuple fields.
pub(crate) fn parse_adt_generics_and_tuple_fields(sig: &str) -> (ParsedGenerics, Vec<TypeExpr>) {
    let toks = lex_non_trivia(sig);
    let mut generics = ParsedGenerics::default();
    let mut tuple_fields = Vec::new();
    let mut i = 0;
    while i < toks.len() {
        if matches!(
            toks[i].kind,
            SyntaxKind::STRUCT_KW | SyntaxKind::ENUM_KW | SyntaxKind::UNION_KW
        ) {
            i += 2; // skip keyword + name
            break;
        }
        i += 1;
    }
    if i < toks.len() && toks[i].kind == SyntaxKind::L_ANGLE {
        let (tp, next) = parse_generic_param_list(&toks, i);
        generics.type_params = tp;
        i = next;
    }
    if i < toks.len() && toks[i].kind == SyntaxKind::L_PAREN {
        let close_p = find_matching_delim(&toks, i, SyntaxKind::L_PAREN, SyntaxKind::R_PAREN);
        let inner = &toks[i + 1..close_p.saturating_sub(1).max(i + 1)];
        for part in split_top_level_commas(inner) {
            let mut k = 0;
            // Strip leading `#[...]` attributes (e.g. `AnyArgumentBuffer<'q>(#[doc(hidden)] pub Vec<...>)`).
            while part.get(k).is_some_and(|t| t.kind == SyntaxKind::POUND)
                && part
                    .get(k + 1)
                    .is_some_and(|t| t.kind == SyntaxKind::L_BRACK)
            {
                k = find_matching_delim(part, k + 1, SyntaxKind::L_BRACK, SyntaxKind::R_BRACK);
            }
            // Strip leading `pub` / `pub(...)`
            if part.get(k).is_some_and(|t| t.kind == SyntaxKind::PUB_KW) {
                k += 1;
                if part.get(k).is_some_and(|t| t.kind == SyntaxKind::L_PAREN) {
                    k = find_matching_delim(part, k, SyntaxKind::L_PAREN, SyntaxKind::R_PAREN);
                }
            }
            if let Some(ty) = parse_type_from_toks(&part[k..]) {
                tuple_fields.push(ty);
            }
        }
        i = close_p;
    }
    if let Some(wp) = find_top_level_where(&toks, i) {
        generics.where_preds = parse_where_clause_toks(&toks, wp);
    }
    (generics, tuple_fields)
}

/// Parse a `type` alias header's generic params + `where` clauses (supporting both pre-`=` and
/// trailing post-`=` where clauses).
pub(crate) fn parse_type_alias_generics(sig: &str) -> ParsedGenerics {
    let toks = lex_non_trivia(sig);
    let mut generics = ParsedGenerics::default();
    let mut i = 0;
    while i < toks.len() {
        if toks[i].kind == SyntaxKind::TYPE_KW {
            i += 2; // skip `type` + name
            break;
        }
        i += 1;
    }
    if i < toks.len() && toks[i].kind == SyntaxKind::L_ANGLE {
        let (tp, next) = parse_generic_param_list(&toks, i);
        generics.type_params = tp;
        i = next;
    }
    let mut scan = i;
    let mut depth = DelimDepth::default();
    while scan < toks.len() {
        if depth.is_zero() && toks[scan].kind == SyntaxKind::WHERE_KW {
            generics
                .where_preds
                .extend(parse_where_clause_toks(&toks, scan));
        }
        depth.step(toks[scan].kind);
        scan += 1;
    }
    generics
}

/// Parse leading visibility (`pub`, `pub(crate)`, `pub(super)`, `pub(self)`, `pub(in path)`,
/// or private) from a non-trivia token slice, skipping any leading outer `#[...]` attributes.
fn parse_vis_from_toks(part: &[Tok<'_>]) -> (rsym_store::Visibility, Option<(Vec<String>, bool)>) {
    let mut k = 0usize;
    while k + 1 < part.len()
        && part[k].kind == SyntaxKind::POUND
        && part[k + 1].kind == SyntaxKind::L_BRACK
    {
        k = find_matching_delim(part, k + 1, SyntaxKind::L_BRACK, SyntaxKind::R_BRACK);
    }
    if part.get(k).is_none_or(|t| t.kind != SyntaxKind::PUB_KW) {
        return (rsym_store::Visibility::Private, None);
    }
    if !part
        .get(k + 1)
        .is_some_and(|t| t.kind == SyntaxKind::L_PAREN)
    {
        return (rsym_store::Visibility::Pub, None);
    }
    let close = find_matching_delim(part, k + 1, SyntaxKind::L_PAREN, SyntaxKind::R_PAREN);
    let inner = &part[k + 2..close.saturating_sub(1).max(k + 2)];
    if inner.is_empty() {
        return (rsym_store::Visibility::Pub, None);
    }
    if inner.len() == 1 {
        return match inner[0].kind {
            SyntaxKind::CRATE_KW => (rsym_store::Visibility::PubCrate, None),
            SyntaxKind::SUPER_KW => (rsym_store::Visibility::PubSuper, None),
            SyntaxKind::SELF_KW => (rsym_store::Visibility::PubSelf, None),
            _ => (rsym_store::Visibility::PubIn, None),
        };
    }
    let path_toks = if inner[0].kind == SyntaxKind::IN_KW {
        &inner[1..]
    } else {
        inner
    };
    let mut is_global = false;
    let mut p = 0usize;
    if path_toks
        .first()
        .is_some_and(|t| t.kind == SyntaxKind::COLON2)
    {
        is_global = true;
        p = 1;
    } else if path_toks.len() >= 2
        && path_toks[0].kind == SyntaxKind::COLON
        && path_toks[1].kind == SyntaxKind::COLON
    {
        is_global = true;
        p = 2;
    }
    let mut segs = Vec::new();
    while p < path_toks.len() {
        match path_toks[p].kind {
            SyntaxKind::IDENT
            | SyntaxKind::CRATE_KW
            | SyntaxKind::SUPER_KW
            | SyntaxKind::SELF_KW => {
                segs.push(strip_raw_ident(path_toks[p].text).to_owned());
            }
            SyntaxKind::COLON | SyntaxKind::COLON2 => {}
            _ => break,
        }
        p += 1;
    }
    if segs.is_empty() {
        (rsym_store::Visibility::PubIn, None)
    } else {
        (rsym_store::Visibility::PubIn, Some((segs, is_global)))
    }
}

/// Extract the restricted module path from a leading `pub(in <path>)` visibility modifier
/// on an item or field signature (fast-path returns `None` when `"pub"` is absent).
pub(crate) fn parse_pub_in_path(sig: &str) -> Option<(Vec<String>, bool)> {
    if !sig.contains("pub") {
        return None;
    }
    let toks = lex_non_trivia(sig);
    parse_vis_from_toks(&toks).1
}

/// Parsed `pub(in <path>)` target module path `(segments, is_global)`.
pub(crate) type PubInPath = (Vec<String>, bool);

/// Parsed field/item visibility paired with an optional `pub(in <path>)` target.
pub(crate) type VisDetail = (rsym_store::Visibility, Option<PubInPath>);

/// Return full visibility (`Visibility` + optional `pub(in path)` target) for each tuple field
/// in a tuple `struct` signature (e.g. `pub struct Pair(pub(crate) i32, pub(super) u8, bool)`).
pub(crate) fn parse_adt_tuple_field_vis_details(sig: &str) -> Vec<VisDetail> {
    let toks = lex_non_trivia(sig);
    let mut vis = Vec::new();
    let mut i = 0;
    while i < toks.len() {
        if matches!(
            toks[i].kind,
            SyntaxKind::STRUCT_KW | SyntaxKind::ENUM_KW | SyntaxKind::UNION_KW
        ) {
            i += 2;
            break;
        }
        i += 1;
    }
    if i < toks.len() && toks[i].kind == SyntaxKind::L_ANGLE {
        let (_, next) = parse_generic_param_list(&toks, i);
        i = next;
    }
    if i < toks.len() && toks[i].kind == SyntaxKind::L_PAREN {
        let close_p = find_matching_delim(&toks, i, SyntaxKind::L_PAREN, SyntaxKind::R_PAREN);
        let inner = &toks[i + 1..close_p.saturating_sub(1).max(i + 1)];
        for part in split_top_level_commas(inner) {
            if part.is_empty() {
                continue;
            }
            vis.push(parse_vis_from_toks(part));
        }
    }
    vis
}

/// Locate the exact `(byte_start, byte_len, is_pub)` span of the `field_idx`-th tuple field
/// inside a tuple struct declaration `src[struct_span_start..struct_span_end]`, e.g.
/// `pub i32` or `pub u8` in `pub struct Pair(pub i32, pub u8);`.
pub(crate) fn find_tuple_field_span_in_decl(
    src: &str,
    struct_span_start: u32,
    struct_span_end: u32,
    field_idx: usize,
) -> Option<(u32, u32, bool)> {
    let s = struct_span_start as usize;
    let e = (struct_span_end as usize).min(src.len());
    if s >= e || !src.is_char_boundary(s) || !src.is_char_boundary(e) {
        return None;
    }
    let slice = &src[s..e];
    let toks = lex_non_trivia(slice);
    let mut i = 0;
    while i < toks.len() {
        if toks[i].kind == SyntaxKind::STRUCT_KW {
            i += 2;
            break;
        }
        i += 1;
    }
    if i < toks.len() && toks[i].kind == SyntaxKind::L_ANGLE {
        let (_, next) = parse_generic_param_list(&toks, i);
        i = next;
    }
    if i >= toks.len() || toks[i].kind != SyntaxKind::L_PAREN {
        return None;
    }
    let close_p = find_matching_delim(&toks, i, SyntaxKind::L_PAREN, SyntaxKind::R_PAREN);
    let inner = &toks[i + 1..close_p.saturating_sub(1).max(i + 1)];
    let parts = split_top_level_commas(inner);
    let part = parts.get(field_idx)?;
    if part.is_empty() {
        return None;
    }
    // Skip leading outer attributes `#[...]` on the field itself.
    let mut k = 0;
    while k + 1 < part.len()
        && part[k].kind == SyntaxKind::POUND
        && part[k + 1].kind == SyntaxKind::L_BRACK
    {
        k = find_matching_delim(part, k + 1, SyntaxKind::L_BRACK, SyntaxKind::R_BRACK);
    }
    if k >= part.len() {
        return None;
    }
    let is_pub = part[k].kind == SyntaxKind::PUB_KW
        && !part
            .get(k + 1)
            .is_some_and(|t| t.kind == SyntaxKind::L_PAREN);
    let start = s + part[k].start;
    let end = s + part[part.len() - 1].end;
    (end > start).then_some((start as u32, (end - start) as u32, is_pub))
}

/// Strip inline outer attributes `#[...]` from a signature string (e.g.
/// `Some(#[stable(feature = "rust1", since = "1.0.0")] T)` -> `Some(T)`).
pub(crate) fn clean_sig_attrs(sig: &str) -> String {
    if !sig.contains("#[") {
        return sig.to_owned();
    }
    let toks = lex_non_trivia(sig);
    let mut removals: Vec<(usize, usize)> = Vec::new();
    let mut i = 0;
    while i + 1 < toks.len() {
        if toks[i].kind == SyntaxKind::POUND && toks[i + 1].kind == SyntaxKind::L_BRACK {
            let start = toks[i].start;
            let next = find_matching_delim(&toks, i + 1, SyntaxKind::L_BRACK, SyntaxKind::R_BRACK);
            let mut end = if next > 0 {
                toks[next - 1].end
            } else {
                sig.len()
            };
            while end < sig.len() && sig.as_bytes()[end].is_ascii_whitespace() {
                end += 1;
            }
            removals.push((start, end));
            i = next;
        } else {
            i += 1;
        }
    }
    if removals.is_empty() {
        return sig.to_owned();
    }
    let mut out = String::with_capacity(sig.len());
    let mut cursor = 0;
    for (rs, re) in removals {
        if rs > cursor {
            out.push_str(&sig[cursor..rs]);
        }
        cursor = re.max(cursor);
    }
    if cursor < sig.len() {
        out.push_str(&sig[cursor..]);
    }
    out
}

/// Clean attributes and instantiate generic parameter/return types in a call-site signature
/// label using concrete call-site substitutions, preserving parameter names, `self`, and generics.
pub(crate) fn instantiate_signature_label(
    raw_sig: &str,
    is_fn: bool,
    subst: &rustc_hash::FxHashMap<String, TypeExpr>,
) -> String {
    let cleaned = clean_sig_attrs(raw_sig);
    if subst.is_empty() {
        return cleaned;
    }
    let toks = lex_non_trivia(&cleaned);
    let mut i = 0usize;
    if is_fn {
        let mut found_fn = false;
        while i < toks.len() {
            if toks[i].kind == SyntaxKind::FN_KW {
                i += 2;
                found_fn = true;
                break;
            }
            i += 1;
        }
        if !found_fn {
            return cleaned;
        }
        if i < toks.len() && toks[i].kind == SyntaxKind::L_ANGLE {
            let (_, next) = parse_generic_param_list(&toks, i);
            i = next;
        }
    } else {
        let mut depth = DelimDepth::default();
        while i < toks.len() {
            if depth.is_zero() && toks[i].kind == SyntaxKind::L_PAREN {
                break;
            }
            if depth.is_zero() && toks[i].kind == SyntaxKind::L_ANGLE {
                let (_, next) = parse_generic_param_list(&toks, i);
                i = next;
                continue;
            }
            depth.step(toks[i].kind);
            i += 1;
        }
    }
    if i >= toks.len() || toks[i].kind != SyntaxKind::L_PAREN {
        return cleaned;
    }
    let close_p = find_matching_delim(&toks, i, SyntaxKind::L_PAREN, SyntaxKind::R_PAREN);
    let inner_end = close_p.saturating_sub(1).max(i + 1);
    let inner = &toks[i + 1..inner_end];

    let apply_subst = |ty: &TypeExpr| -> Option<String> {
        let mut st = ty.substitute_params(subst);
        if let Some(self_t) = subst.get("Self") {
            st = st.substitute_self(self_t);
        }
        if st != *ty {
            Some(st.display_string())
        } else {
            None
        }
    };

    let mut edits: Vec<(usize, usize, String)> = Vec::new();
    for part in split_top_level_commas(inner) {
        if part.is_empty() {
            continue;
        }
        if is_fn {
            let mut colon_idx = None;
            let mut depth = DelimDepth::default();
            for (k, tk) in part.iter().enumerate() {
                if depth.is_zero() && tk.kind == SyntaxKind::COLON {
                    colon_idx = Some(k);
                    break;
                }
                depth.step(tk.kind);
            }
            if let Some(ci) = colon_idx
                && ci + 1 < part.len()
                && let Some(pty) = parse_type_from_toks(&part[ci + 1..])
                && let Some(rep) = apply_subst(&pty)
            {
                edits.push((part[ci + 1].start, part[part.len() - 1].end, rep));
            }
        } else {
            let mut k = 0;
            if part.get(k).is_some_and(|t| t.kind == SyntaxKind::PUB_KW) {
                k += 1;
                if part.get(k).is_some_and(|t| t.kind == SyntaxKind::L_PAREN) {
                    k = find_matching_delim(part, k, SyntaxKind::L_PAREN, SyntaxKind::R_PAREN);
                }
            }
            if k < part.len()
                && let Some(pty) = parse_type_from_toks(&part[k..])
                && let Some(rep) = apply_subst(&pty)
            {
                edits.push((part[k].start, part[part.len() - 1].end, rep));
            }
        }
    }

    if is_fn && close_p < toks.len() && toks[close_p].kind == SyntaxKind::THIN_ARROW {
        let ret_start_idx = close_p + 1;
        let mut ret_end_idx = ret_start_idx;
        let mut depth = DelimDepth::default();
        while ret_end_idx < toks.len() {
            if depth.is_zero()
                && matches!(
                    toks[ret_end_idx].kind,
                    SyntaxKind::WHERE_KW | SyntaxKind::L_CURLY | SyntaxKind::SEMICOLON
                )
            {
                break;
            }
            depth.step(toks[ret_end_idx].kind);
            ret_end_idx += 1;
        }
        if ret_start_idx < ret_end_idx
            && let Some(rty) = parse_type_from_toks(&toks[ret_start_idx..ret_end_idx])
            && let Some(rep) = apply_subst(&rty)
        {
            edits.push((toks[ret_start_idx].start, toks[ret_end_idx - 1].end, rep));
        }
    }

    if edits.is_empty() {
        return cleaned;
    }
    rsym_store::sort_unstable_by_cmp(&mut edits, |a, b| a.0.cmp(&b.0));
    let mut out = String::with_capacity(cleaned.len() + 32);
    let mut pos = 0usize;
    for (es, ee, rep) in edits {
        if es >= pos && ee <= cleaned.len() {
            out.push_str(&cleaned[pos..es]);
            out.push_str(&rep);
            pos = ee;
        }
    }
    if pos < cleaned.len() {
        out.push_str(&cleaned[pos..]);
    }
    out
}

/// Parse a full `impl` header including generics, `where` clauses, full trait `TypeExpr`, and full self `TypeExpr`.
pub(crate) fn parse_full_impl(sig: &str) -> ParsedFullImpl {
    let toks = lex_non_trivia(sig);
    let mut res = ParsedFullImpl::default();
    let mut i = 0;
    while i < toks.len() {
        match toks[i].kind {
            SyntaxKind::UNSAFE_KW | SyntaxKind::DEFAULT_KW | SyntaxKind::CONST_KW => i += 1,
            SyntaxKind::IMPL_KW => {
                i += 1;
                break;
            }
            _ => break,
        }
    }
    if i < toks.len() && toks[i].kind == SyntaxKind::L_ANGLE {
        let (tp, next) = parse_generic_param_list(&toks, i);
        res.generics.type_params = tp;
        i = next;
    }

    let body_start = i;
    let mut body_end = toks.len();
    let mut for_pos = None;
    let mut where_pos = None;
    let mut depth = DelimDepth::default();

    for (j, t) in toks.iter().enumerate().skip(body_start) {
        if depth.is_zero() {
            if t.kind == SyntaxKind::WHERE_KW {
                body_end = j;
                where_pos = Some(j);
                break;
            }
            if t.kind == SyntaxKind::L_CURLY {
                body_end = j;
                break;
            }
            if t.kind == SyntaxKind::FOR_KW {
                let is_hrtb = toks
                    .get(j + 1)
                    .is_some_and(|nt| nt.kind == SyntaxKind::L_ANGLE);
                if !is_hrtb {
                    for_pos = Some(j);
                }
            }
        }
        depth.step(t.kind);
    }

    if let Some(fp) = for_pos {
        let trait_toks = if body_start < fp && toks[body_start].kind == SyntaxKind::BANG {
            res.is_negative = true;
            &toks[body_start + 1..fp]
        } else {
            &toks[body_start..fp]
        };
        res.trait_ty = parse_type_from_toks(trait_toks);
        res.self_ty = parse_type_from_toks(&toks[fp + 1..body_end]);
    } else {
        res.self_ty = parse_type_from_toks(&toks[body_start..body_end]);
    }
    if let Some(wp) = where_pos {
        res.generics.where_preds = parse_where_clause_toks(&toks, wp);
    }
    res
}

/// Extract the field type from a field signature string (e.g. `pub world: Arc<MmapWorld>` or `Arc<MmapWorld>`).
pub(crate) fn parse_field_type(sig: &str) -> Option<TypeExpr> {
    let toks = lex_non_trivia(sig);
    let mut depth = DelimDepth::default();
    for (i, tok) in toks.iter().enumerate() {
        if depth.is_zero() && tok.kind == SyntaxKind::COLON {
            return parse_type_from_toks(&toks[i + 1..]);
        }
        depth.step(tok.kind);
    }
    // Tuple struct field sig might just be the type itself without `name:`
    parse_type_from_toks(&toks)
}

/// Extract the RHS target type from a `type Alias<T> = Target<T>;` signature.
pub(crate) fn parse_type_alias_target(sig: &str) -> Option<TypeExpr> {
    parse_type_alias_params_and_target(sig).map(|(_, target)| target)
}

/// Parse a `type Alias<T, U = Default> = Target<...>;` signature into its generic type parameter
/// list (with optional defaults) and RHS `TypeExpr`, enabling generic type-alias expansion
/// (e.g. `parking_lot::RwLock<T> = lock_api::RwLock<RawRwLock, T>`).
pub(crate) fn parse_type_alias_params_and_target(
    sig: &str,
) -> Option<(Vec<ParsedGenericParam>, TypeExpr)> {
    let toks = lex_non_trivia(sig);
    let mut eq_idx = None;
    let mut depth = DelimDepth::default();
    for (i, tok) in toks.iter().enumerate() {
        if depth.is_zero() && tok.kind == SyntaxKind::EQ {
            eq_idx = Some(i);
            break;
        }
        depth.step(tok.kind);
    }
    let eq = eq_idx?;

    let mut params = Vec::new();
    if let Some(type_kw) = toks[..eq]
        .iter()
        .position(|t| t.kind == SyntaxKind::TYPE_KW)
    {
        let mut i = type_kw + 1;
        if i < eq && toks[i].kind == SyntaxKind::IDENT {
            i += 1;
            if i < eq && toks[i].kind == SyntaxKind::L_ANGLE {
                let (p, _) = parse_generic_param_list(&toks[..eq], i);
                params = p;
            }
        }
    }

    let mut end = eq + 1;
    let mut rhs_depth = DelimDepth::default();
    while end < toks.len() {
        if rhs_depth.is_zero() && toks[end].kind == SyntaxKind::SEMICOLON {
            break;
        }
        rhs_depth.step(toks[end].kind);
        end += 1;
    }
    let target = parse_type_from_toks(&toks[eq + 1..end])?;
    Some((params, target))
}

/// Extract the head identifier from a user query such as `std::fmt::Display` or `Foo<T>`.
pub(crate) fn parse_query_head(query: &str) -> &str {
    let trimmed = query.trim();
    let without_generics = trimmed.split('<').next().unwrap_or(trimmed).trim();
    let head = without_generics
        .rsplit("::")
        .next()
        .unwrap_or(without_generics)
        .trim();
    strip_raw_ident(head)
}

/// Edition-aware check whether `name` is a standard library prelude trait (always in scope
/// without explicit `use`) for `edition` (`2015`, `2018`, `2021`, `2024`).
///
/// - Rust 2015 / 2018 (`std::prelude::v1`): base traits only.
/// - Rust 2021+: adds `TryFrom`, `TryInto`, `FromIterator`.
/// - Rust 2024+: adds `Future`, `IntoFuture`.
#[inline]
pub(crate) fn is_prelude_trait_for_edition(name: &str, edition: u16) -> bool {
    match name {
        "Future" | "IntoFuture" => edition >= 2024,
        "TryFrom" | "TryInto" | "FromIterator" => edition >= 2021,
        "Clone"
        | "Copy"
        | "Send"
        | "Sync"
        | "Sized"
        | "Unpin"
        | "Drop"
        | "Fn"
        | "FnMut"
        | "FnOnce"
        | "AsyncFn"
        | "AsyncFnMut"
        | "AsyncFnOnce"
        | "From"
        | "Into"
        | "Default"
        | "Iterator"
        | "IntoIterator"
        | "DoubleEndedIterator"
        | "ExactSizeIterator"
        | "Extend"
        | "AsRef"
        | "AsMut"
        | "ToOwned"
        | "ToString"
        | "PartialEq"
        | "Eq"
        | "PartialOrd"
        | "Ord" => true,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_complex_impl_headers() {
        let h1 = parse_impl_header(
            "impl<T: for<'a> Fn(&'a u8)> std::fmt::Display for crate::Foo<T> where T: Clone",
        );
        assert_eq!(h1.trait_head.as_deref(), Some("Display"));
        assert_eq!(
            h1.trait_path.as_deref(),
            Some(&["std".into(), "fmt".into(), "Display".into()][..])
        );
        assert_eq!(h1.self_type_head, "Foo");
        assert_eq!(h1.self_type_path, vec!["crate", "Foo"]);

        let h2 = parse_impl_header("impl<T> MyStruct<T>");
        assert!(h2.trait_head.is_none());
        assert_eq!(h2.self_type_head, "MyStruct");
        assert_eq!(h2.self_type_display, "MyStruct<T>");

        // Const-generic expressions containing `<<`, `>`, `>>` inside `{ ... }` must not
        // corrupt `<...>` angle-bracket balancing!
        let h3 = parse_impl_header("impl<const N: usize> PageTable<{ 1 << 12 }> for ArchX86");
        assert_eq!(h3.trait_head.as_deref(), Some("PageTable"));
        assert_eq!(h3.trait_display.as_deref(), Some("PageTable<{ 1 << 12 }>"));
        assert_eq!(h3.self_type_head, "ArchX86");
        assert_eq!(h3.self_type_display, "ArchX86");

        let h4 = parse_impl_header(
            "impl<const N: usize> PageTable<{ N > 0 }> for ArchArm<{ 1 << 4 }> where [(); { N >> 1 }]: Sized",
        );
        assert_eq!(h4.trait_head.as_deref(), Some("PageTable"));
        assert_eq!(h4.self_type_head, "ArchArm");
        assert_eq!(h4.self_type_display, "ArchArm<{ 1 << 4 }>");

        let full3 = parse_full_impl("impl<const N: usize> PageTable<{ 1 << 12 }> for ArchX86");
        assert_eq!(
            full3.trait_ty.as_ref().and_then(|t| t.head_name()),
            Some("PageTable")
        );
        assert_eq!(
            full3.self_ty.as_ref().and_then(|t| t.head_name()),
            Some("ArchX86")
        );
    }

    #[test]
    fn parses_return_field_and_alias_types() {
        let ret = parse_fn_sig("pub async fn open(p: &Path) -> io::Result<Arc<Self>>")
            .ret_ty
            .unwrap();
        assert_eq!(ret.head_name(), Some("Result"));
        let peeled = ret.peel_try().peel_smart_ptr();
        assert_eq!(peeled.head_name(), Some("Self"));

        let subst = ret.substitute_self(&TypeExpr::simple("NavEngine"));
        assert_eq!(
            subst.peel_try().peel_smart_ptr().head_name(),
            Some("NavEngine")
        );

        let field = parse_field_type("pub value: Option<&'a MyStruct>").unwrap();
        assert_eq!(field.head_name(), Some("Option"));
        assert_eq!(field.peel_try().head_name(), Some("MyStruct"));

        let alias =
            parse_type_alias_target("pub type MyAlias<T> = crate::inner::Real<T>;").unwrap();
        assert_eq!(alias.path, vec!["crate", "inner", "Real"]);
    }

    #[test]
    fn parses_attributed_defaulted_stdlib_generic_params() {
        let (pg, _) = parse_adt_generics_and_tuple_fields(
            r#"pub struct Vec<T, #[unstable(feature = "allocator_api", issue = "32838")] A: Allocator = Global>"#,
        );
        assert_eq!(pg.type_params.len(), 2);
        assert_eq!(pg.type_params[0].name, "T");
        assert!(pg.type_params[0].default.is_none());
        assert_eq!(pg.type_params[1].name, "A");
        assert_eq!(
            pg.type_params[1]
                .default
                .as_ref()
                .and_then(|d| d.head_name()),
            Some("Global")
        );
        assert_eq!(pg.type_params[1].bounds[0].head_name(), Some("Allocator"));
    }

    #[test]
    fn parses_outer_wrapper_and_fixed_array_vs_slice() {
        let shared_of_mut = parse_type_expr("& &mut u8").unwrap();
        assert_eq!(
            shared_of_mut.effective_outer_wrapper(),
            OuterWrapper::SharedRef
        );
        assert!(shared_of_mut.is_ref);
        assert!(!shared_of_mut.is_mut_ref);

        let mut_of_ptr = parse_type_expr("&mut *const u8").unwrap();
        assert_eq!(
            mut_of_ptr.effective_outer_wrapper(),
            OuterWrapper::MutableRef
        );
        assert!(mut_of_ptr.is_ref);
        assert!(mut_of_ptr.is_mut_ref);

        let const_ptr = parse_type_expr("*const u8").unwrap();
        assert_eq!(const_ptr.effective_outer_wrapper(), OuterWrapper::ConstPtr);

        let mut_ptr = parse_type_expr("*mut u8").unwrap();
        assert_eq!(mut_ptr.effective_outer_wrapper(), OuterWrapper::MutablePtr);

        let arr = parse_type_expr("[u8; 4]").unwrap();
        assert!(arr.is_slice());
        assert!(arr.is_array);
        assert_eq!(arr.array_len, Some(4));
        assert_eq!(arr.args.len(), 1);
        assert_eq!(arr.args[0].head_name(), Some("u8"));

        let arr_const = parse_type_expr("[u8; N]").unwrap();
        assert!(arr_const.is_array);
        assert_eq!(arr_const.array_len, None);

        let mut_shared = parse_type_expr("&'static mut &'static u16").unwrap();
        assert_eq!(
            mut_shared.effective_outer_wrapper(),
            OuterWrapper::MutableRef
        );
        let peeled_once = mut_shared.peel_one_wrapper();
        assert_eq!(
            peeled_once.effective_outer_wrapper(),
            OuterWrapper::SharedRef
        );
        let peeled_twice = peeled_once.peel_one_wrapper();
        assert_eq!(peeled_twice.effective_outer_wrapper(), OuterWrapper::None);

        let slc = parse_type_expr("[u8]").unwrap();
        assert!(slc.is_slice());
        assert!(!slc.is_array);

        let ref_slc = parse_type_expr("&[u8]").unwrap();
        assert!(ref_slc.is_slice());
        assert!(!ref_slc.is_array);
        assert_eq!(ref_slc.effective_outer_wrapper(), OuterWrapper::SharedRef);
    }

    #[test]
    fn parse_assoc_type_bounds_handles_gat_assoc_eq_and_default_only_alias() {
        let b1 = parse_assoc_type_bounds("type Out: A<Item = Self::Item> + B;");
        let b1_names: Vec<&str> = b1.iter().filter_map(|b| b.head_name()).collect();
        assert_eq!(b1_names, vec!["A", "B"]);

        let b2 =
            parse_assoc_type_bounds("type Gat<T: Clone>: Iterator<Item = T> + Send where T: Sync;");
        let b2_names: Vec<&str> = b2.iter().filter_map(|b| b.head_name()).collect();
        assert_eq!(b2_names, vec!["Iterator", "Send"]);

        let b3 = parse_assoc_type_bounds("type Alias = core::fmt::Debug;");
        assert!(
            b3.is_empty(),
            "type alias without declaration `:` must not parse `::` as bounds: {b3:?}"
        );
    }
}
