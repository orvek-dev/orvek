//! Lexical/syntactic reference token scanner, qualifier extractor, arity counter, and span helpers.

use std::fs::{self, File};
use std::io;

use rsym_parser::{Edition, LexedStr, PrefixEntryPoint, Step, SyntaxKind, TopEntryPoint};
use rsym_store::{DefKind, MmapWorld, Visibility};

use crate::module_tree::{CrateModTree, MOD_ROOT};
use crate::sig::strip_raw_ident;
use crate::syntax_tree::SyntaxTree;
use crate::types::{GlobalDefId, ResolvedDef};

pub(super) const MAX_ALIAS_CHAIN_DEPTH: usize = 3;

#[derive(Clone, Debug)]
pub(super) struct AliasBinding {
    pub(super) name: String,
    pub(super) crate_id: u16,
    pub(super) owner_mod: u32,
    pub(super) src_file_id: u16,
    pub(super) is_pub: bool,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct ScannedRef {
    pub(super) byte_off: u32,
    pub(super) ctx: &'static str,
    pub(super) record_path: Option<(u32, u32)>,
    pub(super) is_alias: bool,
    pub(super) in_trait_position: bool,
    pub(super) in_nested_use: bool,
    /// True for associated item bindings inside generic args (`Trait<Item = T>` / `Trait<Item: Clone>`).
    pub(super) in_assoc_type_binding: bool,
    /// True when the token occurred inside a `MACRO_CALL`'s `TOKEN_TREE` (unexpanded macro args).
    pub(super) in_macro_tt: bool,
    /// True for bare unit enum variant / const pattern (`IDENT_PAT -> NAME`, e.g. `match x { A => .. }`).
    pub(super) is_ident_pat: bool,
    /// When `in_macro_tt` inside an item-level `MACRO_CALL`, the `(start, bang)` byte span of the
    /// outermost item-level `MACRO_CALL` header (including leading `#[cfg(...)]` attributes) so
    /// Stage 2 can skip provably-inactive `#[cfg(...)]`-gated item macro invocations.
    pub(super) macro_call_hdr: Option<(u32, u32)>,
}

#[derive(Clone)]
pub(super) struct RefMeta {
    pub(super) ident: String,
    pub(super) qual: String,
    pub(super) target_self_qual: String,
    pub(super) kind: DefKind,
    pub(super) vis: Visibility,
    pub(super) def_crate: Option<u16>,
    pub(super) def_ws_file: Option<u32>,
    pub(super) target_def: Option<GlobalDefId>,
    pub(super) is_inherent_assoc: bool,
    pub(super) is_trait_method: bool,
    pub(super) target_is_trait_decl: bool,
    pub(super) has_self: bool,
    pub(super) expected_method_args: Option<usize>,
    pub(super) has_resolved_target: bool,
    pub(super) target_trait_def: Option<GlobalDefId>,
    pub(super) target_self_type_def: Option<GlobalDefId>,
    pub(super) target_parent_def: Option<GlobalDefId>,
    /// True iff `target_def` is a named field of an enum struct-variant (`Enum::Variant { f }`),
    /// which can only appear in struct-variant literals/patterns (`record_path.is_some()`),
    /// never as a dot field access `x.f`.
    pub(super) target_parent_is_variant: bool,
    pub(super) aliases: Vec<AliasBinding>,
    pub(super) alias_depth_exceeded: bool,
    /// True iff another active non-Impl/non-Field definition (or common std/local name) may share
    /// `ident` in a workspace or reachable crate (enables two-stage semantic disambiguation).
    pub(super) has_name_collision: bool,
    /// True if `target_def` is a `#[proc_macro_attribute]` entry point.
    pub(super) is_proc_macro_attr: bool,
    /// True if `target_def` is a `#[proc_macro_derive(...)]` or `#[proc_macro]` entry point.
    pub(super) is_proc_macro_derive: bool,
    /// Derive trait name declared in `#[proc_macro_derive(Name, ...)]` (e.g. `"Serialize"`).
    pub(super) proc_macro_derive_name: Option<String>,
    /// True if `target_def` itself is gated by an inactive `#[cfg]` (or has an inactive cfg-split sibling).
    pub(super) target_inactive_cfg: bool,
    /// True ONLY when `target_def` itself (or its defining file/ancestor module) is currently
    /// `#[cfg]`-inactive (distinct from an active target that merely has an inactive cfg-split sibling).
    /// When `false`, Stage 2 skips `#[cfg]`-inactive candidate files and inactive enclosing defs.
    pub(super) target_is_inactive_def: bool,
    /// `true` when the resolved target definition itself was generated inside a macro invocation
    /// (e.g. `cfg_not_wasi! { mod fs { ... } }`), so exhaustive reference/expansion coverage cannot
    /// be guaranteed without full macro expansion.
    pub(super) target_macro_expanded: bool,
}

#[inline]
pub(super) fn needs_stage2_path_verify(m: &ScannedRef, meta: &RefMeta) -> bool {
    if meta.is_proc_macro_derive && m.ctx == "attr" {
        return false;
    }
    if matches!(meta.kind, DefKind::MacroRules | DefKind::MacroDef) && m.ctx == "path" {
        return true;
    }
    m.is_alias
        || m.is_ident_pat
        || (meta.has_name_collision
            && !meta.is_inherent_assoc
            && !meta.is_trait_method
            && !matches!(meta.kind, DefKind::Field | DefKind::Impl)
            && matches!(m.ctx, "path" | "type" | "import" | "macro" | "attr"))
}

pub(super) fn is_common_std_name(ident: &str) -> bool {
    matches!(
        ident,
        "Error"
            | "Result"
            | "Option"
            | "Ok"
            | "Err"
            | "Some"
            | "None"
            | "Value"
            | "Context"
            | "Poll"
            | "Waker"
            | "Pin"
            | "Future"
            | "Stream"
            | "Iterator"
            | "IntoIterator"
            | "OsStr"
            | "OsString"
            | "Path"
            | "PathBuf"
            | "HashMap"
            | "HashSet"
            | "BTreeMap"
            | "BTreeSet"
            | "Vec"
            | "String"
            | "Box"
            | "Arc"
            | "Rc"
            | "Cow"
            | "Cell"
            | "RefCell"
            | "Mutex"
            | "RwLock"
            | "File"
            | "Metadata"
            | "OpenOptions"
            | "Command"
            | "Child"
            | "Read"
            | "Write"
            | "Seek"
            | "BufRead"
            | "BufReader"
            | "BufWriter"
            | "Cursor"
            | "Instant"
            | "Duration"
            | "SystemTime"
            | "Range"
            | "Ordering"
            | "Formatter"
            | "Debug"
            | "Display"
            | "Clone"
            | "Copy"
            | "Default"
            | "Drop"
            | "From"
            | "Into"
            | "TryFrom"
            | "TryInto"
            | "AsRef"
            | "AsMut"
            | "Deref"
            | "DerefMut"
            | "PartialEq"
            | "Eq"
            | "PartialOrd"
            | "Ord"
            | "Hash"
            | "Hasher"
            | "Index"
            | "IndexMut"
            | "Send"
            | "Sync"
            | "Unpin"
            | "Sized"
            | "Any"
            | "TypeId"
            | "PhantomData"
            | "NonNull"
            | "MaybeUninit"
            | "UnsafeCell"
            | "Once"
            | "TcpStream"
            | "TcpListener"
            | "UdpSocket"
            | "SocketAddr"
            | "JoinHandle"
            | "Sender"
            | "Receiver"
            | "Parser"
            | "Output"
            | "Target"
            | "Item"
            | "IntoFuture"
    )
}

pub(super) fn ident_len_at(src: &str, byte_off: usize) -> usize {
    let Some(rest) = src.get(byte_off..) else {
        return 0;
    };
    rsym_parser::leading_ident_len(rest)
}

/// Like `ident_len_at`, but when `byte_off` does not start an identifier, falls back to the
/// first UTF-8 character's byte width (never returning a mid-UTF-8-character offset!).
pub(super) fn ident_len_at_nonempty(src: &str, byte_off: usize) -> usize {
    let len = ident_len_at(src, byte_off);
    if len > 0 {
        return len;
    }
    src.get(byte_off..)
        .and_then(|rest| rest.chars().next())
        .map_or(0, char::len_utf8)
}

/// Locate the exact byte span `(start, end)` of the declared identifier `name` inside an item
/// span `[byte_start, byte_start + byte_len)` (skipping leading `#[...]` attributes, visibility,
/// and keywords like `pub async unsafe fn`). Used for accurate LSP `selectionRange`.
pub fn find_def_name_byte_span(
    text: &str,
    byte_start: u32,
    byte_len: u32,
    name: &str,
) -> Option<(u32, u32)> {
    if name.is_empty() || byte_len == 0 {
        return None;
    }
    let mut s = (byte_start as usize).min(text.len());
    while s > 0 && !text.is_char_boundary(s) {
        s -= 1;
    }
    let mut e = byte_start.saturating_add(byte_len).min(text.len() as u32) as usize;
    if e <= s {
        return None;
    }
    e = e.min(s.saturating_add(4096)).min(text.len());
    while e > s && !text.is_char_boundary(e) {
        e -= 1;
    }
    let slice = text.get(s..e)?;
    let target = strip_raw_ident(name);
    let lexed = LexedStr::new(Edition::Edition2024, slice);
    let n = lexed.len();
    let mut brack_depth = 0i32;
    let mut paren_depth = 0i32;
    let mut expect_decl_name = false;
    let mut first_match: Option<(u32, u32)> = None;
    for i in 0..n {
        let k = lexed.kind(i);
        match k {
            SyntaxKind::WHITESPACE | SyntaxKind::COMMENT => continue,
            SyntaxKind::L_BRACK => {
                brack_depth += 1;
                continue;
            }
            SyntaxKind::R_BRACK => {
                brack_depth = (brack_depth - 1).max(0);
                continue;
            }
            SyntaxKind::L_PAREN => {
                paren_depth += 1;
                continue;
            }
            SyntaxKind::R_PAREN => {
                paren_depth = (paren_depth - 1).max(0);
                continue;
            }
            SyntaxKind::L_CURLY if brack_depth == 0 && paren_depth == 0 => break,
            _ => {}
        }
        if brack_depth > 0 || paren_depth > 0 {
            continue;
        }
        if matches!(
            k,
            SyntaxKind::FN_KW
                | SyntaxKind::STRUCT_KW
                | SyntaxKind::ENUM_KW
                | SyntaxKind::TRAIT_KW
                | SyntaxKind::MOD_KW
                | SyntaxKind::CONST_KW
                | SyntaxKind::STATIC_KW
                | SyntaxKind::TYPE_KW
        ) {
            expect_decl_name = true;
            continue;
        }
        if k == SyntaxKind::IDENT {
            let txt = lexed.text(i);
            let stripped = strip_raw_ident(txt);
            if stripped == target {
                let r = lexed.text_range(i);
                let span = ((s + r.start) as u32, (s + r.end) as u32);
                if expect_decl_name {
                    return Some(span);
                }
                if first_match.is_none() {
                    first_match = Some(span);
                }
            }
            expect_decl_name = false;
        } else if !matches!(k, SyntaxKind::MUT_KW) {
            expect_decl_name = false;
        }
    }
    if first_match.is_some() {
        return first_match;
    }
    // Single-ident macro definition/call spans (`define!(callee)`, `call!(callee);`):
    // map `selectionRange` to the exact argument identifier inside the delimiters.
    let trimmed = slice.trim_end();
    if trimmed.ends_with(')') || trimmed.ends_with(");") {
        let mut non_triv: Vec<(SyntaxKind, usize)> = Vec::new();
        for i in 0..n {
            let k = lexed.kind(i);
            if !k.is_trivia() && k != SyntaxKind::EOF {
                non_triv.push((k, i));
            }
        }
        if non_triv.len() >= 5
            && non_triv[0].0 == SyntaxKind::IDENT
            && non_triv[1].0 == SyntaxKind::BANG
            && non_triv[2].0 == SyntaxKind::L_PAREN
            && non_triv[3].0 == SyntaxKind::IDENT
            && non_triv[4].0 == SyntaxKind::R_PAREN
            && (non_triv.len() == 5
                || (non_triv.len() == 6 && non_triv[5].0 == SyntaxKind::SEMICOLON))
            && strip_raw_ident(lexed.text(non_triv[3].1)) == target
        {
            let r = lexed.text_range(non_triv[3].1);
            return Some(((s + r.start) as u32, (s + r.end) as u32));
        }
    }
    None
}

/// Locate the exact byte span `(start, end)` of parameter `param_name` inside a function header
/// span `[byte_start, byte_start + byte_len)` using `LexedStr` tokenization with balanced generic
/// and tuple delimiters and exact Rust identifier token matching (UTF-8 safe).
pub fn find_fn_param_name_byte_span(
    text: &str,
    byte_start: u32,
    byte_len: u32,
    param_name: &str,
) -> Option<(u32, u32)> {
    if param_name.is_empty() || byte_len == 0 {
        return None;
    }
    let s = text.floor_char_boundary((byte_start as usize).min(text.len()));
    let raw_e = byte_start.saturating_add(byte_len).min(text.len() as u32) as usize;
    let e = text.floor_char_boundary(raw_e.min(s.saturating_add(4096)).min(text.len()));
    if e <= s {
        return None;
    }
    let slice = text.get(s..e)?;
    let target = strip_raw_ident(param_name);
    let lexed = LexedStr::new(Edition::Edition2024, slice);
    let n = lexed.len();

    // 1. Locate top-level `fn` keyword (skipping leading `#[...]` attributes and `pub(...)`).
    let mut i = 0usize;
    let mut brack = 0i32;
    let mut paren = 0i32;
    let mut found_fn = false;
    while i < n {
        match lexed.kind(i) {
            SyntaxKind::L_BRACK => brack += 1,
            SyntaxKind::R_BRACK => brack = (brack - 1).max(0),
            SyntaxKind::L_PAREN => paren += 1,
            SyntaxKind::R_PAREN => paren = (paren - 1).max(0),
            SyntaxKind::FN_KW if brack == 0 && paren == 0 => {
                found_fn = true;
                i += 1;
                break;
            }
            _ => {}
        }
        i += 1;
    }
    if !found_fn {
        return None;
    }

    // 2. Skip fn name and optional generic parameters `<...>` to reach the parameter list `(`.
    let mut angle = 0i32;
    let mut curly = 0i32;
    let mut in_params = false;
    while i < n {
        let k = lexed.kind(i);
        if k == SyntaxKind::MINUS
            && i + 1 < n
            && lexed.kind(i + 1) == SyntaxKind::R_ANGLE
            && lexed.text_range(i).end == lexed.text_range(i + 1).start
        {
            i += 2;
            continue;
        }
        match k {
            SyntaxKind::L_CURLY => {
                if angle == 0 {
                    return None;
                }
                curly += 1;
            }
            SyntaxKind::R_CURLY => curly = (curly - 1).max(0),
            SyntaxKind::L_ANGLE if curly == 0 => angle += 1,
            SyntaxKind::R_ANGLE if curly == 0 && angle > 0 => angle -= 1,
            SyntaxKind::L_PAREN if angle == 0 && curly == 0 => {
                in_params = true;
                i += 1;
                break;
            }
            _ => {}
        }
        i += 1;
    }
    if !in_params {
        return None;
    }

    // 3. Walk balanced parameter list `(...)` and match top-level `<ident>:` parameter bindings.
    let mut p_paren = 1i32;
    let mut p_brack = 0i32;
    let mut p_curly = 0i32;
    let mut p_angle = 0i32;
    while i < n && p_paren > 0 {
        let k = lexed.kind(i);
        if k == SyntaxKind::MINUS
            && i + 1 < n
            && lexed.kind(i + 1) == SyntaxKind::R_ANGLE
            && lexed.text_range(i).end == lexed.text_range(i + 1).start
        {
            i += 2;
            continue;
        }
        match k {
            SyntaxKind::L_PAREN => p_paren += 1,
            SyntaxKind::R_PAREN => {
                p_paren -= 1;
                if p_paren == 0 {
                    break;
                }
            }
            SyntaxKind::L_BRACK => p_brack += 1,
            SyntaxKind::R_BRACK => p_brack = (p_brack - 1).max(0),
            SyntaxKind::L_CURLY => p_curly += 1,
            SyntaxKind::R_CURLY => p_curly = (p_curly - 1).max(0),
            SyntaxKind::L_ANGLE if p_curly == 0 => p_angle += 1,
            SyntaxKind::R_ANGLE if p_curly == 0 && p_angle > 0 => p_angle -= 1,
            SyntaxKind::IDENT
                if p_paren == 1
                    && p_brack == 0
                    && p_curly == 0
                    && p_angle == 0
                    && strip_raw_ident(lexed.text(i)) == target =>
            {
                let mut next = i + 1;
                while next < n && lexed.kind(next).is_trivia() {
                    next += 1;
                }
                if next < n && lexed.kind(next) == SyntaxKind::COLON {
                    let is_colon2 = next + 1 < n
                        && lexed.kind(next + 1) == SyntaxKind::COLON
                        && lexed.text_range(next).end == lexed.text_range(next + 1).start;
                    if !is_colon2 {
                        let r = lexed.text_range(i);
                        return Some(((s + r.start) as u32, (s + r.end) as u32));
                    }
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

/// Returns `true` if `pre` ends with `suffix` after stripping any trailing whitespace,
/// `// ...` line comments, and `/* ... */` block comments (so a prose comment ending in `.`
/// immediately before a macro call like `// ... done.\n error!(...)` is never mistaken for
/// field/method dot-access `.error`).
pub(in crate::refs) fn prev_non_trivia_ends_with(pre: &str, suffix: &str) -> bool {
    let mut cur = pre;
    for _ in 0..32 {
        cur = cur.trim_end();
        if cur.is_empty() {
            return false;
        }
        // Strip trailing block comment `/* ... */` (supporting Rust nested block comments).
        if cur.ends_with("*/") {
            let b = cur.as_bytes();
            let mut depth = 1i32;
            let mut i = b.len().saturating_sub(2);
            let mut matched = None;
            while i >= 2 {
                if b[i - 2] == b'*' && b[i - 1] == b'/' {
                    depth += 1;
                    i -= 2;
                } else if b[i - 2] == b'/' && b[i - 1] == b'*' {
                    depth -= 1;
                    i -= 2;
                    if depth == 0 {
                        matched = Some(i);
                        break;
                    }
                } else {
                    i -= 1;
                }
            }
            if let Some(start) = matched {
                cur = &cur[..start];
                continue;
            }
        }
        // Strip trailing `// ...` line comment on the final line (ignoring `//` inside quotes).
        let line_start = cur.rfind('\n').map_or(0, |p| p + 1);
        let line = &cur[line_start..];
        if line.contains("//") {
            let lb = line.as_bytes();
            let mut j = 0usize;
            let mut in_str = false;
            let mut in_char = false;
            let mut block_depth = 0i32;
            let mut slash_pos = None;
            while j < lb.len() {
                if block_depth > 0 {
                    if j + 1 < lb.len() && lb[j] == b'/' && lb[j + 1] == b'*' {
                        block_depth += 1;
                        j += 2;
                    } else if j + 1 < lb.len() && lb[j] == b'*' && lb[j + 1] == b'/' {
                        block_depth -= 1;
                        j += 2;
                    } else {
                        j += 1;
                    }
                } else if in_str {
                    if lb[j] == b'\\' {
                        j = (j + 2).min(lb.len());
                    } else {
                        if lb[j] == b'"' {
                            in_str = false;
                        }
                        j += 1;
                    }
                } else if in_char {
                    if lb[j] == b'\\' {
                        j = (j + 2).min(lb.len());
                    } else {
                        if lb[j] == b'\'' {
                            in_char = false;
                        }
                        j += 1;
                    }
                } else if lb[j] == b'"' {
                    in_str = true;
                    j += 1;
                } else if lb[j] == b'\'' {
                    // Only enter char literal for `'x'` / `'\n'` (not lifetime `'a`).
                    if j + 2 < lb.len() && (lb[j + 1] == b'\\' || lb[j + 2] == b'\'') {
                        in_char = true;
                    }
                    j += 1;
                } else if j + 1 < lb.len() && lb[j] == b'/' && lb[j + 1] == b'*' {
                    block_depth = 1;
                    j += 2;
                } else if j + 1 < lb.len() && lb[j] == b'/' && lb[j + 1] == b'/' {
                    slash_pos = Some(j);
                    break;
                } else {
                    j += 1;
                }
            }
            if let Some(sp) = slash_pos {
                cur = &cur[..line_start + sp];
                continue;
            }
        }
        break;
    }
    cur.ends_with(suffix)
}

/// Locate a verbatim trait-item override (`type Foo = ...;`, `fn foo(...)`, `const FOO: ...`)
/// inside a pass-through macro invocation such as `cfg_server! { impl Dispatch for Server { ... } }`.
/// Returns `None` for non-verbatim macros (e.g. `array_impls! { 1 2 3 }`) where no explicit
/// `impl ... <trait_name> for <self_type_head> { <kw> <item_name> }` exists in the source text.
pub(in crate::refs) fn find_macro_wrapped_trait_item_span(
    text: &str,
    byte_start: u32,
    byte_len: u32,
    trait_name: &str,
    self_type_head: &str,
    item_name: &str,
    kind: DefKind,
) -> Option<(u32, u32)> {
    let target_kw = match kind {
        DefKind::Fn => SyntaxKind::FN_KW,
        DefKind::TypeAlias => SyntaxKind::TYPE_KW,
        DefKind::Const => SyntaxKind::CONST_KW,
        _ => return None,
    };
    if item_name.is_empty() || trait_name.is_empty() || byte_len == 0 {
        return None;
    }
    let mut s = (byte_start as usize).min(text.len());
    while s > 0 && !text.is_char_boundary(s) {
        s -= 1;
    }
    let mut e = byte_start.saturating_add(byte_len).min(text.len() as u32) as usize;
    if e <= s {
        return None;
    }
    e = e.min(s.saturating_add(64 * 1024)).min(text.len());
    while e > s && !text.is_char_boundary(e) {
        e -= 1;
    }
    let slice = text.get(s..e)?;
    if !span_starts_with_macro_call(slice) {
        return None;
    }
    let trait_clean = strip_raw_ident(trait_name);
    let self_clean = strip_raw_ident(self_type_head);
    let item_clean = strip_raw_ident(item_name);

    let lexed = LexedStr::new(Edition::Edition2024, slice);
    let n = lexed.len();
    let mut depth = 0i32;
    let mut i = 0usize;
    let mut pending_impl_start: Option<usize> = None;
    let mut in_matching_impl_depth: Option<i32> = None;
    let mut expect_decl_name = false;

    while i < n {
        let k = lexed.kind(i);
        if k.is_trivia() {
            i += 1;
            continue;
        }
        match k {
            SyntaxKind::L_CURLY => {
                if let Some(impl_start) = pending_impl_start.take() {
                    let brace_start = lexed.text_start(i);
                    if let Some(hdr_str) = slice.get(impl_start..brace_start) {
                        let hdr = crate::sig::parse_impl_header(hdr_str);
                        let trait_ok = hdr
                            .trait_head
                            .as_deref()
                            .is_some_and(|th| strip_raw_ident(th) == trait_clean);
                        let self_ok = self_clean.is_empty()
                            || strip_raw_ident(&hdr.self_type_head) == self_clean;
                        if trait_ok && self_ok {
                            in_matching_impl_depth = Some(depth + 1);
                            expect_decl_name = false;
                        }
                    }
                }
                depth += 1;
            }
            SyntaxKind::R_CURLY => {
                if in_matching_impl_depth == Some(depth) {
                    in_matching_impl_depth = None;
                    expect_decl_name = false;
                }
                depth = (depth - 1).max(0);
            }
            SyntaxKind::SEMICOLON => {
                if in_matching_impl_depth.is_none() {
                    pending_impl_start = None;
                }
                expect_decl_name = false;
            }
            SyntaxKind::IMPL_KW if in_matching_impl_depth.is_none() && depth == 1 => {
                pending_impl_start = Some(lexed.text_start(i));
            }
            _ if in_matching_impl_depth == Some(depth) => {
                if k == target_kw {
                    expect_decl_name = true;
                } else if expect_decl_name && k == SyntaxKind::IDENT {
                    if strip_raw_ident(lexed.text(i)) == item_clean {
                        let r = lexed.text_range(i);
                        return Some(((s + r.start) as u32, (s + r.end) as u32));
                    }
                    expect_decl_name = false;
                } else if !matches!(
                    k,
                    SyntaxKind::UNSAFE_KW | SyntaxKind::ASYNC_KW | SyntaxKind::CONST_KW
                ) {
                    expect_decl_name = false;
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

/// Locate the exact byte span `(start, end)` of the self-type head identifier inside an `impl`
/// block header (`impl<T> Trait for SelfTy<T>` or `impl<T> SelfTy<T>`), skipping generics,
/// attributes, and the trait path before `for`.
pub fn find_impl_self_ty_byte_span(
    text: &str,
    byte_start: u32,
    byte_len: u32,
    self_type: &str,
) -> Option<(u32, u32)> {
    if byte_len == 0 {
        return None;
    }
    let mut s = (byte_start as usize).min(text.len());
    while s > 0 && !text.is_char_boundary(s) {
        s -= 1;
    }
    let mut e = byte_start.saturating_add(byte_len).min(text.len() as u32) as usize;
    if e <= s {
        return None;
    }
    e = e.min(s.saturating_add(4096)).min(text.len());
    while e > s && !text.is_char_boundary(e) {
        e -= 1;
    }
    let slice = text.get(s..e)?;
    let head = crate::sig::parse_type_expr(self_type)
        .and_then(|t| t.head_name().map(str::to_owned))
        .unwrap_or_else(|| self_type.trim().to_owned());
    let target = strip_raw_ident(&head);

    let lexed = LexedStr::new(Edition::Edition2024, slice);
    let n = lexed.len();
    let mut brack_depth = 0i32;
    let mut paren_depth = 0i32;
    let mut angle_depth = 0i32;
    let mut seen_impl = false;
    let mut seen_for = false;
    let mut after_impl_idents: Vec<(String, u32, u32)> = Vec::new();
    let mut after_for_idents: Vec<(String, u32, u32)> = Vec::new();

    for i in 0..n {
        let k = lexed.kind(i);
        match k {
            SyntaxKind::WHITESPACE | SyntaxKind::COMMENT => continue,
            SyntaxKind::L_BRACK => {
                brack_depth += 1;
                continue;
            }
            SyntaxKind::R_BRACK => {
                brack_depth = (brack_depth - 1).max(0);
                continue;
            }
            SyntaxKind::L_PAREN => {
                paren_depth += 1;
                continue;
            }
            SyntaxKind::R_PAREN => {
                paren_depth = (paren_depth - 1).max(0);
                continue;
            }
            SyntaxKind::L_ANGLE if brack_depth == 0 && paren_depth == 0 => {
                angle_depth += 1;
                continue;
            }
            SyntaxKind::R_ANGLE if brack_depth == 0 && paren_depth == 0 => {
                angle_depth = (angle_depth - 1).max(0);
                continue;
            }
            SyntaxKind::L_CURLY | SyntaxKind::WHERE_KW
                if brack_depth == 0 && paren_depth == 0 && angle_depth == 0 =>
            {
                break;
            }
            _ => {}
        }
        if brack_depth > 0 || paren_depth > 0 || angle_depth > 0 {
            continue;
        }
        if k == SyntaxKind::IMPL_KW {
            seen_impl = true;
            continue;
        }
        if !seen_impl {
            continue;
        }
        if k == SyntaxKind::FOR_KW {
            seen_for = true;
            continue;
        }
        if k == SyntaxKind::IDENT {
            let txt = strip_raw_ident(lexed.text(i)).to_owned();
            let r = lexed.text_range(i);
            let span = (txt, (s + r.start) as u32, (s + r.end) as u32);
            if seen_for {
                after_for_idents.push(span);
            } else {
                after_impl_idents.push(span);
            }
        }
    }

    let pool = if seen_for {
        &after_for_idents
    } else {
        &after_impl_idents
    };
    if !target.is_empty()
        && let Some((_, bs, be)) = pool.iter().rfind(|(t, _, _)| t == target)
    {
        return Some((*bs, *be));
    }
    pool.last().map(|(_, bs, be)| (*bs, *be))
}

pub(super) fn import_path_last_seg(raw_path: &str) -> Option<&str> {
    let mut parts = raw_path
        .trim()
        .trim_start_matches("::")
        .split("::")
        .map(|s| strip_raw_ident(s.trim()))
        .filter(|s| !s.is_empty() && *s != "*");
    let mut last = parts.next()?;
    let mut prev = None;
    for p in parts {
        prev = Some(last);
        last = p;
    }
    if last == "self" { prev } else { Some(last) }
}

pub(super) fn parse_import_path_segs(raw_path: &str) -> (Vec<&str>, bool) {
    let trimmed = raw_path.trim();
    let is_global = trimmed.starts_with("::");
    let mut segs: Vec<&str> = trimmed
        .trim_start_matches("::")
        .split("::")
        .map(|s| strip_raw_ident(s.trim()))
        .filter(|s| !s.is_empty() && *s != "*")
        .collect();
    if segs.len() >= 2 && segs.last() == Some(&"self") {
        segs.pop();
    }
    (segs, is_global)
}

pub(super) fn mod_is_same_or_descendant(
    tree: &CrateModTree,
    mut cur_mod: u32,
    ancestor_mod: u32,
) -> bool {
    if ancestor_mod == MOD_ROOT {
        return true;
    }
    for _ in 0..64 {
        if cur_mod == ancestor_mod {
            return true;
        }
        if cur_mod == MOD_ROOT {
            return false;
        }
        match tree.mod_parent.get(&cur_mod).copied() {
            Some(p) if p != cur_mod => cur_mod = p,
            _ => return false,
        }
    }
    false
}

pub(super) fn local_file_in_private_alias_scope(
    tree: &CrateModTree,
    local_fid: u16,
    ab: &AliasBinding,
) -> bool {
    if ab.src_file_id != u16::MAX && local_fid == ab.src_file_id {
        return true;
    }
    let file_mod = tree
        .file_to_mod
        .get(local_fid as usize)
        .copied()
        .unwrap_or(MOD_ROOT);
    mod_is_same_or_descendant(tree, file_mod, ab.owner_mod)
}

pub(super) fn is_shadowed_by_generic_param(
    tree: &SyntaxTree,
    src: &str,
    tok_id: u32,
    name: &str,
    target_kind: DefKind,
) -> bool {
    if !target_kind.is_type_ns() && target_kind != DefKind::Const {
        return false;
    }
    let tok = tree.tokens[tok_id as usize];
    for anc in tree.ancestors(tok.parent) {
        let kind = tree.nodes[anc as usize].kind;
        if matches!(
            kind,
            SyntaxKind::FN
                | SyntaxKind::IMPL
                | SyntaxKind::STRUCT
                | SyntaxKind::ENUM
                | SyntaxKind::UNION
                | SyntaxKind::TRAIT
                | SyntaxKind::TYPE_ALIAS
        ) && let Some(gpl) = tree.find_child(anc, SyntaxKind::GENERIC_PARAM_LIST)
        {
            for param in tree.child_nodes(gpl) {
                let pk = tree.nodes[param as usize].kind;
                let matches_ns = (target_kind.is_type_ns() && pk == SyntaxKind::TYPE_PARAM)
                    || (target_kind == DefKind::Const && pk == SyntaxKind::CONST_PARAM);
                if matches_ns
                    && let Some(nm_node) = tree.find_child(param, SyntaxKind::NAME)
                    && strip_raw_ident(tree.node_text(src, nm_node).trim()) == name
                {
                    return true;
                }
            }
        }
    }
    false
}

pub(super) fn is_rust_primitive_type(s: &str) -> bool {
    crate::std_tables::is_named_prim(s)
}

pub(super) fn is_likely_type_or_param(seg: &str) -> bool {
    seg.as_bytes()
        .first()
        .is_some_and(|b| b.is_ascii_uppercase())
        || is_rust_primitive_type(seg)
}

/// Find whole-word occurrence of `ident` inside `slice`, never matching inside another keyword/ident
/// (e.g. searching `"u"` in `"pub fn u()"` skips `'u'` inside `"pub"` and finds `u`!),
/// safely handling Unicode XID characters and multi-byte UTF-8 boundaries.
pub(super) fn find_whole_ident_in_slice(slice: &str, ident: &str) -> Option<usize> {
    if ident.is_empty() {
        return None;
    }
    let mut from = 0usize;
    while from <= slice.len() {
        let pos = slice[from..].find(ident)?;
        let abs = from + pos;
        let end = abs + ident.len();
        let left_ok = slice[..abs]
            .chars()
            .next_back()
            .is_none_or(|c| !rsym_parser::is_ident_continue(c));
        let right_ok = slice[end..]
            .chars()
            .next()
            .is_none_or(|c| !rsym_parser::is_ident_continue(c));
        if left_ok && right_ok {
            return Some(abs);
        }
        let step = slice[abs..].chars().next().map_or(1, char::len_utf8);
        from = abs + step;
    }
    None
}

pub(super) fn is_same_as_def(
    target: Option<&ResolvedDef>,
    file_path: &str,
    byte_off: u32,
    file_src: Option<&str>,
) -> bool {
    let Some(t) = target else {
        return false;
    };
    let def_start = t.location.byte_start;
    let def_end = def_start.saturating_add(t.location.byte_len);
    if byte_off < def_start || byte_off >= def_end {
        return false;
    }
    if t.location.file != file_path {
        let same_canon = fs::canonicalize(&t.location.file)
            .map(rsym_store::strip_windows_verbatim)
            .ok()
            == fs::canonicalize(file_path)
                .map(rsym_store::strip_windows_verbatim)
                .ok();
        if !same_canon {
            return false;
        }
    }
    // When full file source is available, locate the item header end (before `{`, `(`, or `=`)
    // so neither short 1-line recursive functions `fn f(n: u32) -> u32 { f(n - 1) }` nor long
    // visibility headers `pub(in crate::a::b) async unsafe fn ...` are misclassified!
    if let Some(src) = file_src {
        let s = (def_start as usize).min(src.len());
        let e = (def_end as usize).min(src.len());
        let item_slice = &src[s..e];
        // For macro-generated definitions whose span is the macro call itself (e.g. `m!(func)`),
        // treat the definition name token inside `mac!(...)` / `mac![...]` as the declaration.
        if let Some(bang_pos) = item_slice.find('!')
            && item_slice[..bang_pos]
                .trim()
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == ':')
            && item_slice[bang_pos + 1..]
                .trim_start()
                .starts_with(['(', '['])
            && let Some(first_name) = find_whole_ident_in_slice(item_slice, &t.name)
        {
            return byte_off == def_start.saturating_add(first_name as u32);
        }
        let mut paren_depth = 0u32;
        let mut header_end = item_slice.len();
        let bytes = item_slice.as_bytes();
        for (i, &b) in bytes.iter().enumerate() {
            match b {
                b'(' => {
                    // For `fn foo(...)` the name is strictly before the first `(` (except `pub(crate)`!)
                    if paren_depth == 0 && i >= 3 && !item_slice[..i].trim_end().ends_with("pub") {
                        header_end = i;
                        break;
                    }
                    paren_depth += 1;
                }
                b')' => paren_depth = paren_depth.saturating_sub(1),
                b':' if paren_depth == 0
                    && bytes.get(i.wrapping_sub(1)) != Some(&b':')
                    && bytes.get(i + 1) != Some(&b':') =>
                {
                    // Single `:` starts bounds/type (`type QueryResult: ... + Extend<Self::QueryResult>;`,
                    // `trait Foo: ...`, `const X: Ty = ...`, `field: Ty`); the def name is strictly before `:`.
                    header_end = i;
                    break;
                }
                b'{' | b'=' | b';' if paren_depth == 0 => {
                    header_end = i;
                    break;
                }
                _ => {}
            }
        }
        return (byte_off as usize) < s + header_end;
    }
    // Function body hits (`file_src == None`) come strictly from inside `{ ... }`, never from the header!
    false
}

/// Check Rust file/submodule visibility for `Visibility::Private` items.
pub(super) fn private_ws_file_visible(
    world: &MmapWorld,
    def_file_id: u32,
    target_file_id: u32,
) -> bool {
    if def_file_id == target_file_id {
        return true;
    }
    let files = world.ws_files();
    let Some(df) = files.get(def_file_id as usize) else {
        return true;
    };
    let Some(tf) = files.get(target_file_id as usize) else {
        return false;
    };
    if df.crate_id != tf.crate_id {
        return false;
    }
    let def_path = world.str_at(df.path_off);
    let tgt_path = world.str_at(tf.path_off);
    fn strip_leaf<'a>(s: &'a str, leaf: &str) -> Option<&'a str> {
        s.strip_suffix(leaf)
            .and_then(|p| p.strip_suffix('/').or_else(|| p.strip_suffix('\\')))
    }
    let prefix_dir = if let Some(p) = strip_leaf(def_path, "mod.rs") {
        p
    } else if let Some(p) = strip_leaf(def_path, "lib.rs") {
        p
    } else if let Some(p) = strip_leaf(def_path, "main.rs") {
        p
    } else if let Some(p) = def_path.strip_suffix(".rs") {
        p
    } else {
        return false;
    };
    tgt_path.len() > prefix_dir.len()
        && tgt_path.starts_with(prefix_dir)
        && matches!(tgt_path.as_bytes()[prefix_dir.len()], b'/' | b'\\')
}

pub(super) fn read_exact_at_file(file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(buf, offset)
    }
    #[cfg(not(unix))]
    {
        use std::io::{Read, Seek, SeekFrom};
        let mut f = file.try_clone()?;
        f.seek(SeekFrom::Start(offset))?;
        f.read_exact(buf)
    }
}

/// Extract function-local alias names introduced by `use ... <target> as <Alias>;` statements
/// inside `body_str` (e.g. `use TryCurrentErrorKind as E;` inside a method body).
fn collect_body_local_use_aliases(
    lexed: &LexedStr<'_>,
    tok_map: &[u32],
    target_ident: &str,
    existing: &[String],
) -> Vec<String> {
    let mut out = Vec::new();
    let n = tok_map.len();
    let mut i = 0usize;
    while i < n {
        if lexed.kind(tok_map[i] as usize) != SyntaxKind::USE_KW {
            i += 1;
            continue;
        }
        i += 1;
        while i < n && lexed.kind(tok_map[i] as usize) != SyntaxKind::SEMICOLON {
            if lexed.kind(tok_map[i] as usize) == SyntaxKind::AS_KW
                && i > 0
                && i + 1 < n
                && lexed.kind(tok_map[i - 1] as usize) == SyntaxKind::IDENT
                && lexed.kind(tok_map[i + 1] as usize) == SyntaxKind::IDENT
            {
                let src_ident = strip_raw_ident(lexed.text(tok_map[i - 1] as usize));
                let alias_ident = strip_raw_ident(lexed.text(tok_map[i + 1] as usize));
                if src_ident == target_ident
                    && !alias_ident.is_empty()
                    && alias_ident != "_"
                    && alias_ident != target_ident
                    && !existing.iter().any(|a| strip_raw_ident(a) == alias_ident)
                    && !out.iter().any(|a| a == alias_ident)
                {
                    out.push(alias_ident.to_owned());
                }
            }
            i += 1;
        }
    }
    out
}

/// Stage 2 single-function `Block` parse verifying exact reference sites and syntax contexts.
pub(super) fn scan_fn_body_refs(
    body_str: &str,
    body_start: u32,
    meta: &RefMeta,
    file_aliases: &[String],
) -> Vec<ScannedRef> {
    let lexed = LexedStr::new(Edition::Edition2024, body_str);
    let (input, tok_map) = lexed.to_input_with_map(Edition::Edition2024);
    let output = PrefixEntryPoint::Block.parse(&input);
    let mut merged_aliases: Vec<String>;
    let eff_aliases: &[String] = if body_str.contains("use ") && body_str.contains(" as ") {
        let local_aliases =
            collect_body_local_use_aliases(&lexed, &tok_map, &meta.ident, file_aliases);
        if local_aliases.is_empty() {
            file_aliases
        } else {
            merged_aliases = file_aliases.to_vec();
            merged_aliases.extend(local_aliases);
            &merged_aliases
        }
    } else {
        file_aliases
    };
    collect_verified_tokens(
        &lexed,
        &tok_map,
        &output,
        body_start,
        meta,
        eff_aliases,
        false,
        false,
    )
    .0
}

/// Item-level scan returning `(hits, saw_unverified_macro_ident)`. When `macro_tt_only` is `true`,
/// only tokens inside item-level `MACRO_CALL` `TOKEN_TREE`s (and non-builtin `ATTR` value exprs
/// for `DefKind::Const`) are scanned, avoiding duplicate hits on files already indexed normally.
pub(super) fn scan_item_level_refs_with_macro_flag(
    file_src: &str,
    meta: &RefMeta,
    file_aliases: &[String],
    macro_tt_only: bool,
) -> (Vec<ScannedRef>, bool) {
    let lexed = LexedStr::new(Edition::Edition2024, file_src);
    let (input, tok_map) = lexed.to_input_with_map(Edition::Edition2024);
    let output = TopEntryPoint::SourceFile.parse_skeleton(&input);
    collect_verified_tokens(
        &lexed,
        &tok_map,
        &output,
        0,
        meta,
        file_aliases,
        true,
        macro_tt_only,
    )
}

fn is_template_macro_name(name: &str) -> bool {
    matches!(
        name,
        "quote"
            | "quote_spanned"
            | "quote_expr"
            | "quote_block"
            | "quote_tokens"
            | "parse_quote"
            | "parse_quote_spanned"
            | "stringify"
            | "format_ident"
    )
}

/// Detect a template/non-evaluating macro (`stringify!`, `quote!`, `format_ident!`) nested
/// inside another `MACRO_CALL`'s raw `TOKEN_TREE` (e.g. `concat!(..., stringify!(foo!()))`,
/// `assert_eq!(stringify!(Foo), "Foo")`), where the parser emits flat tokens rather than a
/// nested `MACRO_CALL` syntax node.
fn is_inside_nested_template_macro_tt(
    lexed: &LexedStr<'_>,
    tok_map: &[u32],
    ident_tok_idx: usize,
) -> bool {
    let mut paren_d = 0i32;
    let mut brack_d = 0i32;
    let mut curly_d = 0i32;
    let mut i = ident_tok_idx;
    while i > 0 {
        i -= 1;
        let k = lexed.kind(tok_map[i] as usize);
        let stepped_out = match k {
            SyntaxKind::R_PAREN => {
                paren_d += 1;
                false
            }
            SyntaxKind::L_PAREN => {
                if paren_d > 0 {
                    paren_d -= 1;
                    false
                } else {
                    true
                }
            }
            SyntaxKind::R_BRACK => {
                brack_d += 1;
                false
            }
            SyntaxKind::L_BRACK => {
                if brack_d > 0 {
                    brack_d -= 1;
                    false
                } else {
                    true
                }
            }
            SyntaxKind::R_CURLY => {
                curly_d += 1;
                false
            }
            SyntaxKind::L_CURLY => {
                if curly_d > 0 {
                    curly_d -= 1;
                    false
                } else {
                    true
                }
            }
            _ => false,
        };
        if stepped_out && i >= 2 {
            let bang_k = lexed.kind(tok_map[i - 1] as usize);
            let name_k = lexed.kind(tok_map[i - 2] as usize);
            if bang_k == SyntaxKind::BANG
                && name_k == SyntaxKind::IDENT
                && is_template_macro_name(strip_raw_ident(lexed.text(tok_map[i - 2] as usize)))
            {
                return true;
            }
        }
    }
    false
}

fn is_builtin_non_value_attr(name: &str) -> bool {
    matches!(
        name,
        "cfg"
            | "cfg_attr"
            | "allow"
            | "warn"
            | "deny"
            | "forbid"
            | "expect"
            | "doc"
            | "derive"
            | "inline"
            | "must_use"
            | "deprecated"
            | "test"
            | "should_panic"
            | "ignore"
            | "no_mangle"
            | "export_name"
            | "link_name"
            | "link_section"
            | "track_caller"
            | "cold"
            | "non_exhaustive"
            | "automatically_derived"
            | "macro_export"
            | "macro_use"
            | "path"
    )
}

/// Check if token at `ident_tok_idx` sits inside a `#[derive(...)]` or `#[cfg_attr(..., derive(...))]`
/// argument list (not nested inside another call/parens like `#[attr(foo(Serialize))]`).
fn is_inside_derive_attr_list(lexed: &LexedStr<'_>, tok_map: &[u32], ident_tok_idx: usize) -> bool {
    let mut paren_d = 0i32;
    let mut i = ident_tok_idx;
    while i > 0 {
        i -= 1;
        let k = lexed.kind(tok_map[i] as usize);
        match k {
            SyntaxKind::R_PAREN => paren_d += 1,
            SyntaxKind::L_PAREN => {
                if paren_d == 0 {
                    return i > 0
                        && lexed.kind(tok_map[i - 1] as usize) == SyntaxKind::IDENT
                        && strip_raw_ident(lexed.text(tok_map[i - 1] as usize)) == "derive";
                }
                paren_d -= 1;
            }
            SyntaxKind::L_BRACK | SyntaxKind::R_BRACK => return false,
            _ => {}
        }
    }
    false
}

/// Check if an attribute token tree at `ident_tok_idx` is a Rust const-value argument inside a
/// non-builtin helper attribute (e.g. `#[arg(display_order = DISPLAY_ORDER)]` or `#[repr(align(ALIGN))]`).
fn is_const_value_in_helper_attr(
    lexed: &LexedStr<'_>,
    tok_map: &[u32],
    ident_tok_idx: usize,
) -> bool {
    if ident_tok_idx == 0 {
        return false;
    }
    let prev = lexed.kind(tok_map[ident_tok_idx - 1] as usize);
    if !matches!(
        prev,
        SyntaxKind::EQ
            | SyntaxKind::L_PAREN
            | SyntaxKind::COLON2
            | SyntaxKind::COLON
            | SyntaxKind::PLUS
            | SyntaxKind::MINUS
    ) {
        return false;
    }
    // Walk backwards to the opening `[` of `#[attr_name(...)]` and check `attr_name`.
    let mut paren_d = 0i32;
    let mut i = ident_tok_idx;
    while i > 0 {
        i -= 1;
        let k = lexed.kind(tok_map[i] as usize);
        match k {
            SyntaxKind::R_PAREN => paren_d += 1,
            SyntaxKind::L_PAREN => paren_d = (paren_d - 1).max(0),
            SyntaxKind::L_BRACK if paren_d == 0 => {
                let mut attr_idx = i + 1;
                if attr_idx < tok_map.len()
                    && lexed.kind(tok_map[attr_idx] as usize) == SyntaxKind::BANG
                {
                    attr_idx += 1;
                }
                // Walk path segments `a::b::attr_name` right after `[`.
                let mut last_ident = None;
                while attr_idx < ident_tok_idx {
                    let ak = lexed.kind(tok_map[attr_idx] as usize);
                    if ak == SyntaxKind::IDENT {
                        last_ident = Some(strip_raw_ident(lexed.text(tok_map[attr_idx] as usize)));
                    } else if !matches!(ak, SyntaxKind::COLON | SyntaxKind::COLON2) {
                        break;
                    }
                    attr_idx += 1;
                }
                return last_ident.is_some_and(|nm| !is_builtin_non_value_attr(nm));
            }
            SyntaxKind::R_BRACK => return false,
            _ => {}
        }
    }
    false
}

pub(super) struct RecordPathFrame {
    pub(super) owner_depth: usize,
    pub(super) in_direct_path: bool,
    pub(super) byte_start: Option<u32>,
    pub(super) byte_end: Option<u32>,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn collect_verified_tokens(
    lexed: &LexedStr<'_>,
    tok_map: &[u32],
    output: &rsym_parser::Output,
    base_offset: u32,
    meta: &RefMeta,
    file_aliases: &[String],
    is_item_level: bool,
    macro_tt_only: bool,
) -> (Vec<ScannedRef>, bool) {
    let mut hits = Vec::new();
    let mut saw_unverified_macro_ident = false;
    let mut stack: Vec<SyntaxKind> = Vec::with_capacity(32);
    let mut record_path_stack: Vec<RecordPathFrame> = Vec::with_capacity(4);
    let mut record_pat_field_colon_stack: Vec<bool> = Vec::with_capacity(4);
    let mut record_expr_field_colon_stack: Vec<bool> = Vec::with_capacity(4);
    // Stack of `(macro_call_depth, is_template_macro, first_tok_start, bang_start)` for active `MACRO_CALL` nodes.
    let mut macro_call_stack: Vec<(usize, bool, Option<u32>, Option<u32>)> = Vec::with_capacity(4);
    let mut tok_idx = 0usize;

    let pop_node =
        |stack: &mut Vec<SyntaxKind>,
         record_path_stack: &mut Vec<RecordPathFrame>,
         record_pat_field_colon_stack: &mut Vec<bool>,
         record_expr_field_colon_stack: &mut Vec<bool>,
         macro_call_stack: &mut Vec<(usize, bool, Option<u32>, Option<u32>)>| {
            let cur_depth = stack.len();
            if let Some(popped) = stack.pop() {
                match popped {
                    SyntaxKind::MACRO_CALL => {
                        if macro_call_stack
                            .last()
                            .is_some_and(|&(d, _, _, _)| d == cur_depth)
                        {
                            macro_call_stack.pop();
                        }
                    }
                    SyntaxKind::RECORD_PAT | SyntaxKind::RECORD_EXPR => {
                        if record_path_stack
                            .last()
                            .is_some_and(|f| f.owner_depth == cur_depth)
                        {
                            record_path_stack.pop();
                        }
                    }
                    SyntaxKind::PATH => {
                        if let Some(frame) = record_path_stack.last_mut()
                            && frame.in_direct_path
                            && cur_depth == frame.owner_depth + 1
                        {
                            frame.in_direct_path = false;
                        }
                    }
                    SyntaxKind::RECORD_PAT_FIELD => {
                        record_pat_field_colon_stack.pop();
                    }
                    SyntaxKind::RECORD_EXPR_FIELD => {
                        record_expr_field_colon_stack.pop();
                    }
                    _ => {}
                }
            }
        };

    for step in output.iter() {
        match step {
            Step::Enter { kind } => {
                stack.push(kind);
                let cur_depth = stack.len();
                match kind {
                    SyntaxKind::MACRO_CALL => {
                        macro_call_stack.push((cur_depth, false, None, None));
                    }
                    SyntaxKind::RECORD_PAT | SyntaxKind::RECORD_EXPR => {
                        record_path_stack.push(RecordPathFrame {
                            owner_depth: cur_depth,
                            in_direct_path: false,
                            byte_start: None,
                            byte_end: None,
                        });
                    }
                    SyntaxKind::PATH => {
                        if let Some(frame) = record_path_stack.last_mut()
                            && frame.byte_start.is_none()
                            && cur_depth == frame.owner_depth + 1
                        {
                            frame.in_direct_path = true;
                        }
                    }
                    SyntaxKind::RECORD_PAT_FIELD => {
                        record_pat_field_colon_stack.push(false);
                    }
                    SyntaxKind::RECORD_EXPR_FIELD => {
                        record_expr_field_colon_stack.push(false);
                    }
                    _ => {}
                }
            }
            Step::Exit => {
                pop_node(
                    &mut stack,
                    &mut record_path_stack,
                    &mut record_pat_field_colon_stack,
                    &mut record_expr_field_colon_stack,
                    &mut macro_call_stack,
                );
            }
            Step::FloatSplit { ends_in_dot } => {
                tok_idx += 1;
                let pops = 1 + usize::from(!ends_in_dot);
                for _ in 0..pops {
                    pop_node(
                        &mut stack,
                        &mut record_path_stack,
                        &mut record_pat_field_colon_stack,
                        &mut record_expr_field_colon_stack,
                        &mut macro_call_stack,
                    );
                }
            }
            Step::FnBodySkipped { n_input_tokens, .. } => {
                tok_idx += n_input_tokens as usize;
            }
            Step::Token {
                kind,
                n_input_tokens,
            } => {
                let n = n_input_tokens as usize;
                if n > 0
                    && tok_idx < tok_map.len()
                    && let Some(top_mc) = macro_call_stack.last_mut()
                    && top_mc.2.is_none()
                {
                    top_mc.2 =
                        Some(lexed.text_start(tok_map[tok_idx] as usize) as u32 + base_offset);
                }
                // Detect `quote!` / `quote_spanned!` / `stringify!` etc. macro calls before entering their TOKEN_TREE.
                if kind == SyntaxKind::BANG
                    && n == 1
                    && stack.last() == Some(&SyntaxKind::MACRO_CALL)
                    && tok_idx > 0
                    && tok_idx < tok_map.len()
                    && let Some(top_mc) = macro_call_stack.last_mut()
                {
                    if top_mc.3.is_none() {
                        top_mc.3 =
                            Some(lexed.text_start(tok_map[tok_idx] as usize) as u32 + base_offset);
                    }
                    let prev_lex = tok_map[tok_idx - 1] as usize;
                    if lexed.kind(prev_lex) == SyntaxKind::IDENT
                        && is_template_macro_name(strip_raw_ident(lexed.text(prev_lex)))
                    {
                        top_mc.1 = true;
                    }
                }
                if n > 0
                    && tok_idx + n <= tok_map.len()
                    && let Some(frame) = record_path_stack.last_mut()
                    && frame.in_direct_path
                {
                    let ts = lexed.text_start(tok_map[tok_idx] as usize) as u32 + base_offset;
                    let te = lexed.text_range(tok_map[tok_idx + n - 1] as usize).end as u32
                        + base_offset;
                    if frame.byte_start.is_none() {
                        frame.byte_start = Some(ts);
                    }
                    frame.byte_end = Some(te);
                }
                if kind == SyntaxKind::COLON {
                    if stack.last() == Some(&SyntaxKind::RECORD_PAT_FIELD)
                        && let Some(has_c) = record_pat_field_colon_stack.last_mut()
                    {
                        *has_c = true;
                    } else if stack.last() == Some(&SyntaxKind::RECORD_EXPR_FIELD)
                        && let Some(has_c) = record_expr_field_colon_stack.last_mut()
                    {
                        *has_c = true;
                    }
                }
                if !macro_tt_only
                    && (kind == SyntaxKind::SUPER_KW
                        || (kind == SyntaxKind::SELF_KW
                            && is_followed_by_colon2(lexed, tok_map, tok_idx)))
                    && meta.kind == DefKind::Module
                    && n == 1
                    && tok_idx < tok_map.len()
                    && !stack.contains(&SyntaxKind::MACRO_RULES)
                {
                    let lex_i = tok_map[tok_idx] as usize;
                    let byte_off = lexed.text_start(lex_i) as u32 + base_offset;
                    let in_use = stack
                        .iter()
                        .rev()
                        .take(6)
                        .any(|&k| k == SyntaxKind::USE_TREE);
                    hits.push(ScannedRef {
                        byte_off,
                        ctx: if in_use { "import" } else { "path" },
                        record_path: None,
                        is_alias: true,
                        in_trait_position: false,
                        in_nested_use: in_use && stack.contains(&SyntaxKind::USE_TREE_LIST),
                        in_assoc_type_binding: false,
                        in_macro_tt: false,
                        is_ident_pat: false,
                        macro_call_hdr: None,
                    });
                }
                if kind == SyntaxKind::IDENT && n == 1 && tok_idx < tok_map.len() {
                    let lex_i = tok_map[tok_idx] as usize;
                    let txt = strip_raw_ident(lexed.text(lex_i));
                    let in_attr = stack.contains(&SyntaxKind::ATTR);
                    let in_derive_match = in_attr
                        && meta.is_proc_macro_derive
                        && meta
                            .proc_macro_derive_name
                            .as_deref()
                            .is_some_and(|dn| txt == dn)
                        && stack.contains(&SyntaxKind::TOKEN_TREE)
                        && is_inside_derive_attr_list(lexed, tok_map, tok_idx);
                    let is_primary = txt == meta.ident || in_derive_match;
                    let is_alias = !is_primary && file_aliases.iter().any(|a| a == txt);
                    if (is_primary || is_alias) && !stack.contains(&SyntaxKind::MACRO_RULES) {
                        let parent = stack.last().copied();
                        let grand = stack.len().checked_sub(2).map(|i| stack[i]);
                        let in_macro_tt = stack.contains(&SyntaxKind::MACRO_CALL)
                            && stack.contains(&SyntaxKind::TOKEN_TREE);
                        let in_template_macro = in_macro_tt
                            && (macro_call_stack.iter().any(|&(_, is_tmpl, _, _)| is_tmpl)
                                || is_inside_nested_template_macro_tt(lexed, tok_map, tok_idx));

                        // Skip tokens inside attributes unless:
                        // - target is a `#[proc_macro_attribute]` (match outer attr path),
                        // - target is a `#[proc_macro_derive(Name)]` (match `Name` inside `#[derive(...)]`),
                        // - target is a `DefKind::Const` referenced as an expression inside a proc-macro helper
                        //   attribute such as `#[arg(display_order = DISPLAY_ORDER)]`.
                        let in_const_helper_attr = in_attr
                            && !meta.is_proc_macro_attr
                            && !meta.is_proc_macro_derive
                            && meta.kind == DefKind::Const
                            && stack.contains(&SyntaxKind::TOKEN_TREE)
                            && is_const_value_in_helper_attr(lexed, tok_map, tok_idx);

                        let skip_attr = if in_attr {
                            if meta.is_proc_macro_attr {
                                stack.contains(&SyntaxKind::TOKEN_TREE)
                                    || parent != Some(SyntaxKind::NAME_REF)
                            } else {
                                !(in_derive_match || in_const_helper_attr)
                            }
                        } else {
                            false
                        };

                        let skip_for_mode = macro_tt_only && !in_macro_tt && !in_const_helper_attr;

                        if !skip_attr && !in_template_macro && !skip_for_mode {
                            // O-2: Allow shorthand struct pattern destructuring `let Packet { header }`
                            // and `let Packet { ref header, mut len }` (`RECORD_PAT_FIELD -> IDENT_PAT -> NAME`
                            // with no `:` inside `RECORD_PAT_FIELD`), while rejecting `Packet { other: header }`!
                            let is_shorthand_record_pat_field = !in_macro_tt
                                && is_primary
                                && meta.kind == DefKind::Field
                                && stack.len() >= 3
                                && stack[stack.len() - 3..]
                                    == [
                                        SyntaxKind::RECORD_PAT_FIELD,
                                        SyntaxKind::IDENT_PAT,
                                        SyntaxKind::NAME,
                                    ]
                                && record_pat_field_colon_stack.last() == Some(&false);

                            // Bare unit enum variant or const in a pattern (`match x { A => .. }`,
                            // `if let A = x {}`, `| ASM_REG_SPEC`) parses as `IDENT_PAT -> NAME`.
                            let is_ident_pat = !in_macro_tt
                                && is_primary
                                && matches!(meta.kind, DefKind::Variant | DefKind::Const)
                                && parent == Some(SyntaxKind::NAME)
                                && grand == Some(SyntaxKind::IDENT_PAT)
                                && !is_binding_only_ident_pat(&stack, lexed, tok_map, tok_idx);

                            // Skip definition site `NAME` tokens (`fn foo`, `let foo`, `struct Foo`, `use X as Y`)
                            // and declaration names inside macro token trees (`cfg_io_util! { mod split; fn split(..) }`).
                            let is_def_name = (parent == Some(SyntaxKind::NAME)
                                && !is_shorthand_record_pat_field
                                && !is_ident_pat)
                                || (in_macro_tt && is_preceded_by_def_kw(lexed, tok_map, tok_idx));
                            if !is_def_name {
                                let in_assoc_type_binding = !in_macro_tt
                                    && parent == Some(SyntaxKind::NAME_REF)
                                    && grand == Some(SyntaxKind::ASSOC_TYPE_ARG);

                                let is_shorthand_record_expr_field = !in_macro_tt
                                    && (meta.kind == DefKind::Field || !meta.has_resolved_target)
                                    && parent == Some(SyntaxKind::NAME_REF)
                                    && stack.len() >= 5
                                    && stack[stack.len() - 5..]
                                        == [
                                            SyntaxKind::RECORD_EXPR_FIELD,
                                            SyntaxKind::PATH_EXPR,
                                            SyntaxKind::PATH,
                                            SyntaxKind::PATH_SEGMENT,
                                            SyntaxKind::NAME_REF,
                                        ]
                                    && record_expr_field_colon_stack.last() == Some(&false)
                                    && tok_idx + 1 < tok_map.len()
                                    && matches!(
                                        lexed.kind(tok_map[tok_idx + 1] as usize),
                                        SyntaxKind::COMMA | SyntaxKind::R_CURLY
                                    );

                                let ctx = if in_const_helper_attr {
                                    "path"
                                } else if in_attr {
                                    "attr"
                                } else if is_shorthand_record_pat_field
                                    || is_shorthand_record_expr_field
                                {
                                    "field"
                                } else if is_ident_pat {
                                    "path"
                                } else if in_assoc_type_binding {
                                    if meta.kind == DefKind::Const {
                                        "path"
                                    } else {
                                        "type"
                                    }
                                } else if in_macro_tt {
                                    classify_macro_tt_token(lexed, tok_map, tok_idx, meta)
                                } else {
                                    classify_ref_context(&stack, parent, grand)
                                };

                                // Associated type/const bindings (`Trait<Item = T>`) only ever
                                // match associated types/consts, never standalone types/traits/fns.
                                let assoc_binding_ok = !in_assoc_type_binding
                                    || ((meta.is_inherent_assoc || meta.is_trait_method)
                                        && matches!(
                                            meta.kind,
                                            DefKind::TypeAlias | DefKind::Const
                                        ));

                                let ctx_ok = assoc_binding_ok && context_matches_meta(ctx, meta);
                                if ctx_ok {
                                    // For inherent associated items and trait items (methods, associated
                                    // types, associated consts), a `path`/`type`-context reference
                                    // (outside `Trait<Item = T>`) MUST be preceded by `::`!
                                    let qual_ok = if (meta.is_inherent_assoc
                                        || meta.is_trait_method)
                                        && matches!(ctx, "path" | "type")
                                        && !in_assoc_type_binding
                                        && !meta.qual.is_empty()
                                    {
                                        is_preceded_by_colon2(lexed, tok_map, tok_idx)
                                    } else {
                                        true
                                    };

                                    // Strict Rust namespace/syntax invariants:
                                    // - A Module outside `use` MUST be followed by `::` (never a bare value `Err(error)`).
                                    // - A Fn/Const/Static/Variant can NEVER be followed by `::IDENT` (rejects `usize::MAX` for `fn usize`).
                                    let ns_syntax_ok = if !meta.has_resolved_target {
                                        true
                                    } else {
                                        match meta.kind {
                                            DefKind::Module if ctx != "import" => {
                                                is_followed_by_colon2(lexed, tok_map, tok_idx)
                                            }
                                            DefKind::Fn
                                            | DefKind::Const
                                            | DefKind::Static
                                            | DefKind::Variant => {
                                                !is_followed_by_colon2_non_turbofish(
                                                    lexed, tok_map, tok_idx,
                                                )
                                            }
                                            DefKind::MacroRules | DefKind::MacroDef => {
                                                if ctx == "path" {
                                                    // Broken-code macro call without `!` (`m1()`):
                                                    // only allow direct call position `(`, never
                                                    // bare vars/types or tokens inside macro TTs.
                                                    !in_macro_tt
                                                        && !is_preceded_by_dot(
                                                            lexed, tok_map, tok_idx,
                                                        )
                                                        && !is_followed_by_colon2(
                                                            lexed, tok_map, tok_idx,
                                                        )
                                                        && tok_idx + 1 < tok_map.len()
                                                        && lexed.kind(tok_map[tok_idx + 1] as usize)
                                                            == SyntaxKind::L_PAREN
                                                } else if ctx == "import" {
                                                    // A `macro_rules!` / `macro` can be imported as
                                                    // the leaf of `use crate::m;`, never as an
                                                    // intermediate module segment `use crate::m::X;`.
                                                    !is_followed_by_colon2(lexed, tok_map, tok_idx)
                                                } else if in_macro_tt {
                                                    // Inside another macro's token tree
                                                    // (`assert_eq!(Command::foo())`), require `!`
                                                    // so same-name types/paths never match a macro.
                                                    is_followed_by_bang(lexed, tok_map, tok_idx)
                                                } else {
                                                    true
                                                }
                                            }
                                            _ => true,
                                        }
                                    };

                                    // Conservative arity check:
                                    // - On `method_call` (`x.m(a, b)`): require `actual == expected_method_args`.
                                    // - On UFCS/path call (`T::m(recv, a, b)`) for a `&self`/`self` method:
                                    //   require `actual == expected_method_args + 1` (rejects `IgnoredAny::deserialize(d)`
                                    //   1-arg call on `DeserializeSeed::deserialize(self, d)` 2-arg method!).
                                    let arity_ok = if let Some(expected_args) =
                                        meta.expected_method_args
                                    {
                                        if ctx == "method_call" {
                                            count_call_args_safe(lexed, tok_map, tok_idx)
                                                .is_none_or(|actual| actual == expected_args)
                                        } else if ctx == "path"
                                            && meta.has_self
                                            && is_followed_by_call_or_turbofish(
                                                lexed, tok_map, tok_idx,
                                            )
                                        {
                                            count_call_args_safe(lexed, tok_map, tok_idx)
                                                .is_none_or(|actual| actual == expected_args + 1)
                                        } else {
                                            true
                                        }
                                    } else {
                                        true
                                    };
                                    if qual_ok && ns_syntax_ok && arity_ok {
                                        let record_owner_depth = if is_shorthand_record_pat_field {
                                            stack.len().checked_sub(4)
                                        } else if is_shorthand_record_expr_field {
                                            stack.len().checked_sub(6)
                                        } else if !in_macro_tt
                                            && parent == Some(SyntaxKind::NAME_REF)
                                            && matches!(
                                                grand,
                                                Some(
                                                    SyntaxKind::RECORD_PAT_FIELD
                                                        | SyntaxKind::RECORD_EXPR_FIELD
                                                )
                                            )
                                        {
                                            stack.len().checked_sub(3)
                                        } else {
                                            None
                                        };
                                        let record_path = record_owner_depth.and_then(|d| {
                                            record_path_stack
                                                .last()
                                                .filter(|f| f.owner_depth == d)
                                                .and_then(|f| Some((f.byte_start?, f.byte_end?)))
                                        });
                                        let mut in_trait_position = false;
                                        for &k in stack.iter().rev() {
                                            match k {
                                                SyntaxKind::DYN_TRAIT_TYPE
                                                | SyntaxKind::TYPE_BOUND => {
                                                    in_trait_position = true;
                                                    break;
                                                }
                                                SyntaxKind::GENERIC_ARG_LIST
                                                | SyntaxKind::PARAM_LIST
                                                | SyntaxKind::BLOCK_EXPR
                                                | SyntaxKind::ARG_LIST => break,
                                                _ => {}
                                            }
                                        }
                                        let in_nested_use = ctx == "import"
                                            && stack.contains(&SyntaxKind::USE_TREE_LIST);
                                        let byte_off = lexed.text_start(lex_i) as u32 + base_offset;
                                        let macro_call_hdr = if is_item_level && in_macro_tt {
                                            macro_call_stack
                                                .first()
                                                .and_then(|&(_, _, s, b)| Some((s?, b?)))
                                        } else {
                                            None
                                        };
                                        hits.push(ScannedRef {
                                            byte_off,
                                            ctx,
                                            record_path,
                                            is_alias,
                                            in_trait_position,
                                            in_nested_use,
                                            in_assoc_type_binding,
                                            in_macro_tt,
                                            is_ident_pat,
                                            macro_call_hdr,
                                        });
                                    } else if is_item_level
                                        && in_macro_tt
                                        && is_primary
                                        && ((!qual_ok
                                            && (meta.is_trait_method || meta.is_inherent_assoc))
                                            || (!in_attr
                                                && !ns_syntax_ok
                                                && matches!(
                                                    meta.kind,
                                                    DefKind::MacroRules | DefKind::MacroDef
                                                )
                                                && !is_preceded_by_dot(lexed, tok_map, tok_idx)
                                                && !is_preceded_by_colon2(lexed, tok_map, tok_idx)
                                                && !is_followed_by_colon2(lexed, tok_map, tok_idx)
                                                && !is_followed_by_single_colon(
                                                    lexed, tok_map, tok_idx,
                                                )))
                                    {
                                        saw_unverified_macro_ident = true;
                                    }
                                } else if is_item_level
                                    && in_macro_tt
                                    && is_primary
                                    && !in_attr
                                    && ctx == "macro"
                                    && (meta.is_trait_method
                                        || meta.is_inherent_assoc
                                        || (meta.kind == DefKind::Field
                                            && is_followed_by_single_colon(
                                                lexed, tok_map, tok_idx,
                                            )))
                                {
                                    // Bare associated method/type ident or `field:` DSL arg passed
                                    // into an item-level macro (e.g. `primitive_impl!(u8, serialize_u8);`,
                                    // `t! { ... uri: "/", ... }`): cannot be verified without expanding
                                    // the macro -> honest `macro_unexpanded`.
                                    saw_unverified_macro_ident = true;
                                }
                            }
                        }
                    }
                }
                tok_idx += n;
            }
            Step::Error { .. } => {}
        }
    }

    (hits, saw_unverified_macro_ident)
}

pub(super) fn classify_ref_context(
    stack: &[SyntaxKind],
    parent: Option<SyntaxKind>,
    grand: Option<SyntaxKind>,
) -> &'static str {
    if parent == Some(SyntaxKind::NAME_REF) && grand == Some(SyntaxKind::METHOD_CALL_EXPR) {
        return "method_call";
    }
    if parent == Some(SyntaxKind::NAME_REF)
        && matches!(
            grand,
            Some(
                SyntaxKind::FIELD_EXPR
                    | SyntaxKind::RECORD_EXPR_FIELD
                    | SyntaxKind::RECORD_PAT_FIELD
            )
        )
    {
        return "field";
    }
    if stack
        .iter()
        .rev()
        .take(6)
        .any(|&k| k == SyntaxKind::USE_TREE)
    {
        return "import";
    }
    if stack
        .iter()
        .rev()
        .take(6)
        .any(|&k| k == SyntaxKind::MACRO_CALL)
    {
        return "macro";
    }
    if stack
        .iter()
        .rev()
        .take(6)
        .any(|&k| k == SyntaxKind::PATH_TYPE)
    {
        return "type";
    }
    "path"
}

pub(super) fn context_matches_meta(ctx: &str, meta: &RefMeta) -> bool {
    if !meta.has_resolved_target {
        return true;
    }
    if meta.is_proc_macro_attr {
        return matches!(ctx, "attr" | "import");
    }
    if meta.is_proc_macro_derive {
        return matches!(ctx, "attr" | "import");
    }
    if meta.is_inherent_assoc || meta.is_trait_method {
        return match meta.kind {
            DefKind::Fn if !meta.has_self => ctx == "path",
            DefKind::Fn => matches!(ctx, "method_call" | "path"),
            DefKind::TypeAlias => matches!(ctx, "type" | "path"),
            DefKind::Const => ctx == "path",
            _ => !matches!(ctx, "method_call" | "field"),
        };
    }
    match meta.kind {
        DefKind::Field => ctx == "field",
        DefKind::Fn => matches!(ctx, "path" | "import" | "macro"),
        DefKind::Variant => matches!(ctx, "path" | "import" | "macro"),
        DefKind::MacroRules | DefKind::MacroDef => matches!(ctx, "macro" | "import" | "path"),
        DefKind::Impl => true,
        _ => !matches!(ctx, "method_call" | "field"),
    }
}

pub(super) fn classify_macro_tt_token(
    lexed: &LexedStr<'_>,
    tok_map: &[u32],
    ident_tok_idx: usize,
    meta: &RefMeta,
) -> &'static str {
    if is_preceded_by_dot(lexed, tok_map, ident_tok_idx) {
        if is_followed_by_call_or_turbofish(lexed, tok_map, ident_tok_idx) {
            return "method_call";
        }
        return "field";
    }
    if is_followed_by_bang(lexed, tok_map, ident_tok_idx) {
        return "macro";
    }
    if is_preceded_by_colon2(lexed, tok_map, ident_tok_idx) {
        return "path";
    }
    if meta.kind == DefKind::Field
        && is_preceded_by_record_field_delim(lexed, tok_map, ident_tok_idx)
        && (is_followed_by_single_colon(lexed, tok_map, ident_tok_idx)
            || is_shorthand_record_field_in_macro_tt(lexed, tok_map, ident_tok_idx))
    {
        return "field";
    }
    "macro"
}

/// Detect shorthand struct literal / pattern field inside a macro token tree
/// (e.g. `tokio::select! { ... let s = TestService { tx: msg_tx, trailers_tx, }; }`):
/// `ident` preceded by `{` or `,`, followed by `,` or `}`, and enclosed by `{ ... }`
/// immediately preceded by a struct/variant type path token (`IDENT` / `Self` / `>`).
fn is_shorthand_record_field_in_macro_tt(
    lexed: &LexedStr<'_>,
    tok_map: &[u32],
    ident_tok_idx: usize,
) -> bool {
    if ident_tok_idx + 1 >= tok_map.len() {
        return false;
    }
    let next = lexed.kind(tok_map[ident_tok_idx + 1] as usize);
    if !matches!(next, SyntaxKind::COMMA | SyntaxKind::R_CURLY) {
        return false;
    }
    // Walk backward within a bounded window to find the enclosing `{` delimiter.
    let mut depth = 0i32;
    let start = ident_tok_idx.saturating_sub(96);
    let mut i = ident_tok_idx;
    while i > start {
        i -= 1;
        match lexed.kind(tok_map[i] as usize) {
            SyntaxKind::R_CURLY | SyntaxKind::R_PAREN | SyntaxKind::R_BRACK => depth += 1,
            SyntaxKind::L_PAREN | SyntaxKind::L_BRACK => {
                if depth == 0 {
                    return false;
                }
                depth -= 1;
            }
            SyntaxKind::L_CURLY => {
                if depth == 0 {
                    if i == 0 {
                        return false;
                    }
                    let before = lexed.kind(tok_map[i - 1] as usize);
                    return matches!(
                        before,
                        SyntaxKind::IDENT | SyntaxKind::SELF_TYPE_KW | SyntaxKind::R_ANGLE
                    );
                }
                depth -= 1;
            }
            _ => {}
        }
    }
    false
}

pub(super) fn is_preceded_by_colon2(
    lexed: &LexedStr<'_>,
    tok_map: &[u32],
    ident_tok_idx: usize,
) -> bool {
    if ident_tok_idx == 0 {
        return false;
    }
    let prev = tok_map[ident_tok_idx - 1] as usize;
    if lexed.kind(prev) == SyntaxKind::COLON2 {
        return true;
    }
    ident_tok_idx >= 2
        && lexed.kind(prev) == SyntaxKind::COLON
        && lexed.kind(tok_map[ident_tok_idx - 2] as usize) == SyntaxKind::COLON
}

pub(super) fn is_followed_by_colon2(
    lexed: &LexedStr<'_>,
    tok_map: &[u32],
    ident_tok_idx: usize,
) -> bool {
    if ident_tok_idx + 1 >= tok_map.len() {
        return false;
    }
    let next = lexed.kind(tok_map[ident_tok_idx + 1] as usize);
    if next == SyntaxKind::COLON2 {
        return true;
    }
    next == SyntaxKind::COLON
        && ident_tok_idx + 2 < tok_map.len()
        && lexed.kind(tok_map[ident_tok_idx + 2] as usize) == SyntaxKind::COLON
}

pub(super) fn is_followed_by_colon2_non_turbofish(
    lexed: &LexedStr<'_>,
    tok_map: &[u32],
    ident_tok_idx: usize,
) -> bool {
    if ident_tok_idx + 1 >= tok_map.len() {
        return false;
    }
    let next = lexed.kind(tok_map[ident_tok_idx + 1] as usize);
    let after_c2 = if next == SyntaxKind::COLON2 {
        ident_tok_idx + 2
    } else if next == SyntaxKind::COLON
        && ident_tok_idx + 2 < tok_map.len()
        && lexed.kind(tok_map[ident_tok_idx + 2] as usize) == SyntaxKind::COLON
    {
        ident_tok_idx + 3
    } else {
        return false;
    };
    after_c2 < tok_map.len() && lexed.kind(tok_map[after_c2] as usize) != SyntaxKind::L_ANGLE
}

pub(super) fn is_preceded_by_dot(
    lexed: &LexedStr<'_>,
    tok_map: &[u32],
    ident_tok_idx: usize,
) -> bool {
    if ident_tok_idx == 0 {
        return false;
    }
    let prev = lexed.kind(tok_map[ident_tok_idx - 1] as usize);
    if prev != SyntaxKind::DOT {
        return false;
    }
    ident_tok_idx < 2 || lexed.kind(tok_map[ident_tok_idx - 2] as usize) != SyntaxKind::DOT
}

pub(super) fn is_followed_by_call_or_turbofish(
    lexed: &LexedStr<'_>,
    tok_map: &[u32],
    ident_tok_idx: usize,
) -> bool {
    if ident_tok_idx + 1 >= tok_map.len() {
        return false;
    }
    let next = lexed.kind(tok_map[ident_tok_idx + 1] as usize);
    if next == SyntaxKind::L_PAREN {
        return true;
    }
    if next == SyntaxKind::COLON2 {
        return ident_tok_idx + 2 < tok_map.len()
            && lexed.kind(tok_map[ident_tok_idx + 2] as usize) == SyntaxKind::L_ANGLE;
    }
    next == SyntaxKind::COLON
        && ident_tok_idx + 3 < tok_map.len()
        && lexed.kind(tok_map[ident_tok_idx + 2] as usize) == SyntaxKind::COLON
        && lexed.kind(tok_map[ident_tok_idx + 3] as usize) == SyntaxKind::L_ANGLE
}

pub(super) fn is_followed_by_bang(
    lexed: &LexedStr<'_>,
    tok_map: &[u32],
    ident_tok_idx: usize,
) -> bool {
    if ident_tok_idx + 1 >= tok_map.len() {
        return false;
    }
    if lexed.kind(tok_map[ident_tok_idx + 1] as usize) != SyntaxKind::BANG {
        return false;
    }
    ident_tok_idx + 2 >= tok_map.len()
        || lexed.kind(tok_map[ident_tok_idx + 2] as usize) != SyntaxKind::EQ
}

pub(super) fn is_followed_by_single_colon(
    lexed: &LexedStr<'_>,
    tok_map: &[u32],
    ident_tok_idx: usize,
) -> bool {
    if ident_tok_idx + 1 >= tok_map.len() {
        return false;
    }
    if lexed.kind(tok_map[ident_tok_idx + 1] as usize) != SyntaxKind::COLON {
        return false;
    }
    ident_tok_idx + 2 >= tok_map.len()
        || lexed.kind(tok_map[ident_tok_idx + 2] as usize) != SyntaxKind::COLON
}

pub(super) fn is_preceded_by_record_field_delim(
    lexed: &LexedStr<'_>,
    tok_map: &[u32],
    ident_tok_idx: usize,
) -> bool {
    let mut i = ident_tok_idx;
    while i > 0
        && matches!(
            lexed.kind(tok_map[i - 1] as usize),
            SyntaxKind::REF_KW | SyntaxKind::MUT_KW
        )
    {
        i -= 1;
    }
    if i == 0 {
        return false;
    }
    let prev = lexed.kind(tok_map[i - 1] as usize);
    matches!(prev, SyntaxKind::L_CURLY | SyntaxKind::COMMA)
}

pub(super) fn is_preceded_by_def_kw(
    lexed: &LexedStr<'_>,
    tok_map: &[u32],
    ident_tok_idx: usize,
) -> bool {
    if ident_tok_idx == 0 {
        return false;
    }
    let prev = lexed.kind(tok_map[ident_tok_idx - 1] as usize);
    match prev {
        SyntaxKind::FN_KW
        | SyntaxKind::MOD_KW
        | SyntaxKind::STRUCT_KW
        | SyntaxKind::ENUM_KW
        | SyntaxKind::UNION_KW
        | SyntaxKind::TRAIT_KW
        | SyntaxKind::TYPE_KW
        | SyntaxKind::STATIC_KW => true,
        SyntaxKind::CONST_KW => {
            // Distinguish `const FOO: T` from `*const Type`.
            ident_tok_idx < 2 || lexed.kind(tok_map[ident_tok_idx - 2] as usize) != SyntaxKind::STAR
        }
        SyntaxKind::MUT_KW => {
            ident_tok_idx >= 2
                && matches!(
                    lexed.kind(tok_map[ident_tok_idx - 2] as usize),
                    SyntaxKind::STATIC_KW | SyntaxKind::LET_KW
                )
        }
        SyntaxKind::LET_KW => {
            // `if let Enum::Variant(x) = ...`, `let Struct { a } = ...`, `let Tuple(x) = ...`
            // begin with a type/variant path, NOT a local variable binding!
            if is_followed_by_colon2(lexed, tok_map, ident_tok_idx) {
                return false;
            }
            let next_k = tok_map
                .get(ident_tok_idx + 1)
                .map(|&li| lexed.kind(li as usize));
            !matches!(next_k, Some(SyntaxKind::L_CURLY | SyntaxKind::L_PAREN))
        }
        _ => false,
    }
}

pub(super) fn is_binding_only_ident_pat(
    stack: &[SyntaxKind],
    lexed: &LexedStr<'_>,
    tok_map: &[u32],
    ident_tok_idx: usize,
) -> bool {
    if ident_tok_idx > 0
        && matches!(
            lexed.kind(tok_map[ident_tok_idx - 1] as usize),
            SyntaxKind::MUT_KW | SyntaxKind::REF_KW
        )
    {
        return true;
    }
    if ident_tok_idx + 1 < tok_map.len()
        && lexed.kind(tok_map[ident_tok_idx + 1] as usize) == SyntaxKind::AT
    {
        return true;
    }
    for &k in stack.iter().rev() {
        match k {
            SyntaxKind::MATCH_ARM
            | SyntaxKind::OR_PAT
            | SyntaxKind::TUPLE_STRUCT_PAT
            | SyntaxKind::RECORD_PAT
            | SyntaxKind::SLICE_PAT
            | SyntaxKind::TUPLE_PAT
            | SyntaxKind::LET_EXPR => return false,
            SyntaxKind::LET_STMT | SyntaxKind::PARAM | SyntaxKind::CLOSURE_EXPR => return true,
            _ => {}
        }
    }
    false
}

/// Extract the trait path immediately preceding `<...>` for an associated item binding
/// such as `M: Matcher<Captures = C, Error = io::Error>` when `byte_off` points to `Error`.
pub(super) fn extract_assoc_binding_trait_before(
    src: &str,
    byte_off: usize,
) -> Option<(Vec<&str>, bool)> {
    let prefix = src.get(..byte_off)?;
    let bytes = prefix.as_bytes();
    let mut angle_d = 0i32;
    let mut paren_d = 0i32;
    let mut brack_d = 0i32;
    let mut brace_d = 0i32;
    let mut i = bytes.len();
    let mut open_angle = None;
    while i > 0 {
        i -= 1;
        match bytes[i] {
            b')' => paren_d += 1,
            b'(' => paren_d = (paren_d - 1).max(0),
            b']' => brack_d += 1,
            b'[' => brack_d = (brack_d - 1).max(0),
            b'}' => brace_d += 1,
            b'{' => brace_d = (brace_d - 1).max(0),
            b'>' if paren_d == 0 && brack_d == 0 && brace_d == 0 => {
                if i > 0 && matches!(bytes[i - 1], b'-' | b'=') {
                    continue;
                }
                angle_d += 1;
            }
            b'<' if paren_d == 0 && brack_d == 0 && brace_d == 0 => {
                if angle_d == 0 {
                    open_angle = Some(i);
                    break;
                }
                angle_d -= 1;
            }
            _ => {}
        }
    }
    let l_angle = open_angle?;
    let before = prefix[..l_angle].trim_end();
    let before = before.strip_suffix("::").unwrap_or(before).trim_end();
    if before.is_empty() {
        return None;
    }
    // Extract trailing Rust path right before `<`.
    let mut rev_segs: Vec<&str> = Vec::with_capacity(4);
    let mut is_global = false;
    let mut s = before;
    for _ in 0..16 {
        let end = s.len();
        let start = s
            .rfind(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .map_or(0, |idx| idx + 1);
        let seg = &s[start..end];
        if seg.is_empty() {
            break;
        }
        let is_raw = s[..start].ends_with("r#");
        if !is_raw && is_expr_keyword(seg) {
            break;
        }
        rev_segs.push(seg);
        let cut = if is_raw { start - 2 } else { start };
        s = s[..cut].trim_end();
        if let Some(prev) = s.strip_suffix("::") {
            let trimmed = prev.trim_end();
            if trimmed.is_empty()
                || !trimmed
                    .as_bytes()
                    .last()
                    .is_some_and(|&b| b.is_ascii_alphanumeric() || b == b'_')
            {
                is_global = true;
                break;
            }
            s = trimmed;
        } else {
            break;
        }
    }
    if rev_segs.is_empty() {
        return None;
    }
    rev_segs.reverse();
    Some((rev_segs, is_global))
}

/// Check if the dot-access at `byte_off` has literal receiver `self` (e.g. `self.config`,
/// `!self.config`, `tri!(self.map.next())`, NOT `foo.self.x` or `my_self.x`).
pub(super) fn dot_receiver_is_self(src: &str, byte_off: usize) -> bool {
    let Some(pre) = src.get(..byte_off) else {
        return false;
    };
    let Some(before_dot) = pre.trim_end().strip_suffix('.') else {
        return false;
    };
    if before_dot.ends_with('.') {
        return false;
    }
    let before_self = before_dot.trim_end();
    let Some(rest) = before_self.strip_suffix("self") else {
        return false;
    };
    rest.chars()
        .next_back()
        .is_none_or(|c| !rsym_parser::is_ident_continue(c) && c != '.')
}

/// For a record-literal field inside a macro token tree (`assert_eq!(Opt::Fetch { repo: ... })`),
/// scan backwards to the enclosing `{` and return the byte range of the struct/variant path
/// immediately preceding `{`, if any.
pub(super) fn extract_macro_record_path_before(src: &str, byte_off: usize) -> Option<(u32, u32)> {
    let prefix = src.get(..byte_off)?;
    let bytes = prefix.as_bytes();
    let mut brace_d = 0i32;
    let mut paren_d = 0i32;
    let mut brack_d = 0i32;
    let mut i = bytes.len();
    let mut open_brace = None;
    while i > 0 {
        i -= 1;
        match bytes[i] {
            b')' => paren_d += 1,
            b'(' => paren_d = (paren_d - 1).max(0),
            b']' => brack_d += 1,
            b'[' => brack_d = (brack_d - 1).max(0),
            b'}' if paren_d == 0 && brack_d == 0 => brace_d += 1,
            b'{' if paren_d == 0 && brack_d == 0 => {
                if brace_d == 0 {
                    open_brace = Some(i);
                    break;
                }
                brace_d -= 1;
            }
            _ => {}
        }
    }
    let l_brace = open_brace?;
    let before = prefix[..l_brace].trim_end();
    if before.is_empty() {
        return None;
    }
    // Walk backwards over an optional generic `<...>` + path `A::B::C`.
    let end = before.len();
    let mut s = before;
    let mut start = end;
    for _ in 0..16 {
        if s.ends_with('>') {
            let l_ang = find_matching_l_angle(s)?;
            s = s[..l_ang].trim_end();
            s = s.strip_suffix("::").unwrap_or(s).trim_end();
        }
        let seg_end = s.len();
        let seg_start = s
            .rfind(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .map_or(0, |idx| idx + 1);
        let seg = &s[seg_start..seg_end];
        if seg.is_empty() || is_expr_keyword(seg) {
            break;
        }
        let is_raw = s[..seg_start].ends_with("r#");
        let cut = if is_raw { seg_start - 2 } else { seg_start };
        start = cut;
        s = s[..cut].trim_end();
        if let Some(prev) = s.strip_suffix("::") {
            let trimmed = prev.trim_end();
            if trimmed.is_empty()
                || !trimmed
                    .as_bytes()
                    .last()
                    .is_some_and(|&b| b.is_ascii_alphanumeric() || b == b'_' || b == b'>')
            {
                start = cut - (s.len() - prev.len());
                break;
            }
            s = trimmed;
        } else {
            break;
        }
    }
    if start < end {
        Some((start as u32, end as u32))
    } else {
        None
    }
}

/// Fallback lexical scan backwards from `byte_off` to locate the enclosing `impl ... {` or
/// `trait ... {` header text when `scope_context_at` has no active indexed enclosing item
/// (e.g. inside an inactive `#[cfg(windows)]` file or an unexpanded item-level macro block).
pub(super) fn find_enclosing_impl_or_trait_header_in_src(
    src: &str,
    byte_off: usize,
) -> Option<(bool, &str)> {
    let prefix = src.get(..byte_off)?;
    let bytes = prefix.as_bytes();
    let min_i = bytes.len().saturating_sub(16 * 1024);
    let mut brace_d = 0i32;
    let mut i = bytes.len();
    let mut checked = 0usize;
    while i > min_i {
        i -= 1;
        match bytes[i] {
            b'}' => brace_d += 1,
            b'{' => {
                if brace_d == 0 {
                    checked += 1;
                    let mut ws = i.saturating_sub(512);
                    while ws < i && !src.is_char_boundary(ws) {
                        ws += 1;
                    }
                    let header_win = &src[ws..i];
                    let cut = header_win.rfind([';', '}', '{']).map_or(0, |p| p + 1);
                    let cand = header_win[cut..].trim();
                    if let Some(pos) = find_whole_ident_in_slice(cand, "impl") {
                        let after = &cand[pos..];
                        let before_impl = cand[..pos].trim_end();
                        if before_impl.is_empty()
                            || before_impl.ends_with("unsafe")
                            || before_impl.ends_with(']')
                        {
                            return Some((true, after));
                        }
                    }
                    if let Some(pos) = find_whole_ident_in_slice(cand, "trait") {
                        let after = &cand[pos..];
                        let before_trait = cand[..pos].trim_end();
                        if before_trait.is_empty()
                            || before_trait.ends_with("pub")
                            || before_trait.ends_with("unsafe")
                            || before_trait.ends_with(')')
                            || before_trait.ends_with(']')
                        {
                            return Some((false, after));
                        }
                    }
                    if checked >= 6 {
                        break;
                    }
                } else {
                    brace_d -= 1;
                }
            }
            _ => {}
        }
    }
    None
}

/// Extract trait bound head names (e.g. `["Deserializer"]`) for generic parameter `param`
/// from an item signature string (`fn foo<D: Deserializer<'de>>(...) where D: Clone + Sync`).
pub(super) fn extract_param_trait_bounds_from_sig(sig: &str, param: &str) -> Vec<String> {
    extract_param_trait_bound_paths_from_sig(sig, param)
        .into_iter()
        .filter_map(|(mut path, _)| path.pop())
        .collect()
}

/// Extract full trait bound paths (`(segs, is_global)`) for generic type parameter `param`
/// from an inline generic list (`<T: a::B + C>`) and/or `where` clause (`where T: ?Sized + a::B`).
pub(super) fn extract_param_trait_bound_paths_from_sig(
    sig: &str,
    param: &str,
) -> Vec<(Vec<String>, bool)> {
    let mut bounds: Vec<(Vec<String>, bool)> = Vec::new();
    let lexed = LexedStr::new(Edition::Edition2024, sig);
    let mut toks: Vec<(SyntaxKind, &str)> = Vec::with_capacity(32);
    for i in 0..lexed.len() {
        let k = lexed.kind(i);
        if !k.is_trivia() && k != SyntaxKind::EOF {
            let r = lexed.text_range(i);
            toks.push((k, &sig[r.start..r.end]));
        }
    }
    let mut i = 0usize;
    let mut paren_d = 0i32;
    let mut brack_d = 0i32;
    let mut angle_d = 0i32;
    let mut in_where = false;

    while i < toks.len() {
        let (k, txt) = toks[i];
        match k {
            SyntaxKind::L_PAREN => paren_d += 1,
            SyntaxKind::R_PAREN => paren_d = (paren_d - 1).max(0),
            SyntaxKind::L_BRACK => brack_d += 1,
            SyntaxKind::R_BRACK => brack_d = (brack_d - 1).max(0),
            SyntaxKind::L_ANGLE if paren_d == 0 && brack_d == 0 => angle_d += 1,
            SyntaxKind::R_ANGLE if paren_d == 0 && brack_d == 0 => {
                if i == 0 || toks[i - 1].0 != SyntaxKind::MINUS {
                    angle_d = (angle_d - 1).max(0);
                }
            }
            SyntaxKind::WHERE_KW if paren_d == 0 && brack_d == 0 && angle_d == 0 => {
                in_where = true;
            }
            SyntaxKind::L_CURLY if paren_d == 0 && brack_d == 0 && angle_d == 0 => break,
            SyntaxKind::IDENT
                if paren_d == 0
                    && brack_d == 0
                    && ((angle_d == 1 && !in_where) || (in_where && angle_d == 0))
                    && strip_raw_ident(txt) == param
                    && i + 1 < toks.len()
                    && toks[i + 1].0 == SyntaxKind::COLON
                    && (i + 2 >= toks.len() || toks[i + 2].0 != SyntaxKind::COLON) =>
            {
                let starts_pred = i == 0
                    || matches!(
                        toks[i - 1].0,
                        SyntaxKind::L_ANGLE | SyntaxKind::COMMA | SyntaxKind::WHERE_KW
                    );
                if starts_pred {
                    i += 2; // skip `param` and `:`
                    let mut b_angle = 0i32;
                    let mut b_paren = 0i32;
                    let mut cur_path: Vec<String> = Vec::new();
                    let mut cur_global = false;
                    let mut saw_question = false;
                    let flush_bound =
                        |bounds: &mut Vec<(Vec<String>, bool)>,
                         cur_path: &mut Vec<String>,
                         cur_global: &mut bool,
                         saw_question: &mut bool| {
                            if !cur_path.is_empty() && !*saw_question {
                                bounds.push((std::mem::take(cur_path), *cur_global));
                            } else {
                                cur_path.clear();
                            }
                            *cur_global = false;
                            *saw_question = false;
                        };
                    while i < toks.len() {
                        let (bk, btxt) = toks[i];
                        if b_angle == 0 && b_paren == 0 {
                            match bk {
                                SyntaxKind::COMMA
                                | SyntaxKind::L_CURLY
                                | SyntaxKind::SEMICOLON
                                | SyntaxKind::WHERE_KW => {
                                    flush_bound(
                                        &mut bounds,
                                        &mut cur_path,
                                        &mut cur_global,
                                        &mut saw_question,
                                    );
                                    break;
                                }
                                SyntaxKind::R_ANGLE if !in_where => {
                                    flush_bound(
                                        &mut bounds,
                                        &mut cur_path,
                                        &mut cur_global,
                                        &mut saw_question,
                                    );
                                    angle_d = (angle_d - 1).max(0);
                                    break;
                                }
                                SyntaxKind::PLUS => {
                                    flush_bound(
                                        &mut bounds,
                                        &mut cur_path,
                                        &mut cur_global,
                                        &mut saw_question,
                                    );
                                    i += 1;
                                    continue;
                                }
                                SyntaxKind::QUESTION => {
                                    saw_question = true;
                                }
                                SyntaxKind::COLON2 if cur_path.is_empty() => {
                                    cur_global = true;
                                }
                                SyntaxKind::IDENT => {
                                    cur_path.push(strip_raw_ident(btxt).to_owned());
                                }
                                SyntaxKind::CRATE_KW
                                | SyntaxKind::SUPER_KW
                                | SyntaxKind::SELF_KW => {
                                    cur_path.push(btxt.to_owned());
                                }
                                SyntaxKind::COLON
                                | SyntaxKind::COLON2
                                | SyntaxKind::TILDE
                                | SyntaxKind::CONST_KW
                                | SyntaxKind::LIFETIME_IDENT => {}
                                SyntaxKind::L_ANGLE => b_angle += 1,
                                SyntaxKind::L_PAREN => b_paren += 1,
                                _ => {}
                            }
                        } else {
                            match bk {
                                SyntaxKind::L_ANGLE => b_angle += 1,
                                SyntaxKind::R_ANGLE => {
                                    if i == 0 || toks[i - 1].0 != SyntaxKind::MINUS {
                                        b_angle = (b_angle - 1).max(0);
                                    }
                                }
                                SyntaxKind::L_PAREN => b_paren += 1,
                                SyntaxKind::R_PAREN => b_paren = (b_paren - 1).max(0),
                                _ => {}
                            }
                        }
                        i += 1;
                    }
                    flush_bound(
                        &mut bounds,
                        &mut cur_path,
                        &mut cur_global,
                        &mut saw_question,
                    );
                    continue;
                }
            }
            _ => {}
        }
        i += 1;
    }
    bounds
}

pub(super) struct QualifierBefore<'a> {
    pub(super) path: Option<(Vec<&'a str>, bool)>,
    pub(super) ufcs_trait: Option<(Vec<&'a str>, bool)>,
    pub(super) ufcs_self_raw: Option<&'a str>,
    /// Trailing associated-type projection segments after `<SelfTy as Trait>::` or `<SelfTy>::`,
    /// e.g. `["Assoc"]` for `<super::b::Other as super::b::Trait>::Assoc::new()`.
    pub(super) ufcs_proj_tail: Vec<&'a str>,
}

pub(super) fn find_matching_l_angle(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    if bytes.last() != Some(&b'>') {
        return None;
    }
    let mut angle_d = 0i32;
    let mut paren_d = 0i32;
    let mut brack_d = 0i32;
    let mut brace_d = 0i32;
    let mut i = bytes.len();
    while i > 0 {
        i -= 1;
        match bytes[i] {
            b')' => paren_d += 1,
            b'(' => paren_d = (paren_d - 1).max(0),
            b']' => brack_d += 1,
            b'[' => brack_d = (brack_d - 1).max(0),
            b'}' => brace_d += 1,
            b'{' => brace_d = (brace_d - 1).max(0),
            b'>' if paren_d == 0 && brack_d == 0 && brace_d == 0 => {
                if i > 0 && matches!(bytes[i - 1], b'-' | b'=') {
                    continue;
                }
                angle_d += 1;
            }
            b'<' if paren_d == 0 && brack_d == 0 && brace_d == 0 => {
                angle_d -= 1;
                if angle_d == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
    }
    None
}

pub(super) fn is_expr_keyword(word: &str) -> bool {
    matches!(
        word,
        "return"
            | "break"
            | "yield"
            | "match"
            | "if"
            | "else"
            | "while"
            | "for"
            | "in"
            | "as"
            | "ref"
            | "mut"
            | "move"
            | "unsafe"
            | "async"
            | "const"
            | "let"
            | "where"
            | "loop"
            | "dyn"
            | "impl"
            | "pub"
            | "fn"
            | "type"
            | "struct"
            | "enum"
            | "trait"
            | "mod"
            | "use"
            | "static"
            | "extern"
            | "continue"
    )
}

pub(super) fn is_ufcs_angle_prefix(before: &str) -> bool {
    let trimmed = before.trim_end();
    if trimmed.is_empty() {
        return true;
    }
    if trimmed.ends_with("::") {
        return false;
    }
    let last_b = trimmed.as_bytes()[trimmed.len() - 1];
    if !(last_b.is_ascii_alphanumeric() || last_b == b'_') {
        return true;
    }
    let start = trimmed
        .rfind(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .map_or(0, |i| i + 1);
    is_expr_keyword(&trimmed[start..])
}

/// Split UFCS `<SelfTy>` or `<SelfTy as Trait>` interior at top-level `as` keyword.
pub(super) fn split_ufcs_as(inner: &str) -> (&str, Option<&str>) {
    let lexed = LexedStr::new(Edition::Edition2024, inner);
    let mut angle_d = 0i32;
    let mut paren_d = 0i32;
    let mut brack_d = 0i32;
    let mut brace_d = 0i32;
    let mut prev_non_trivia = SyntaxKind::EOF;
    for i in 0..lexed.len() {
        let k = lexed.kind(i);
        if k.is_trivia() {
            continue;
        }
        if angle_d == 0 && paren_d == 0 && brack_d == 0 && brace_d == 0 && k == SyntaxKind::AS_KW {
            let r = lexed.text_range(i);
            return (inner[..r.start].trim(), Some(inner[r.end..].trim()));
        }
        match k {
            SyntaxKind::L_PAREN => paren_d += 1,
            SyntaxKind::R_PAREN => paren_d = (paren_d - 1).max(0),
            SyntaxKind::L_BRACK => brack_d += 1,
            SyntaxKind::R_BRACK => brack_d = (brack_d - 1).max(0),
            SyntaxKind::L_CURLY => brace_d += 1,
            SyntaxKind::R_CURLY => brace_d = (brace_d - 1).max(0),
            SyntaxKind::L_ANGLE if paren_d == 0 && brack_d == 0 && brace_d == 0 => angle_d += 1,
            SyntaxKind::R_ANGLE
                if paren_d == 0
                    && brack_d == 0
                    && brace_d == 0
                    && prev_non_trivia != SyntaxKind::MINUS =>
            {
                angle_d = (angle_d - 1).max(0);
            }
            _ => {}
        }
        prev_non_trivia = k;
    }
    (inner.trim(), None)
}

/// Extract leading Rust path segments `(segs, is_global)` from a type/trait/record path snippet,
/// stripping leading `&`/`'a`/`mut`/`*const`/`*mut`/`dyn`/`impl` and skipping generic `<...>` args.
pub(super) fn extract_head_path_from_type_str(ty_str: &str) -> Option<(Vec<&str>, bool)> {
    let lexed = LexedStr::new(Edition::Edition2024, ty_str);
    let mut toks: Vec<(SyntaxKind, &str)> = Vec::with_capacity(8);
    for i in 0..lexed.len() {
        let k = lexed.kind(i);
        if !k.is_trivia() && k != SyntaxKind::EOF {
            let r = lexed.text_range(i);
            toks.push((k, &ty_str[r.start..r.end]));
        }
    }
    let mut i = 0usize;
    while i < toks.len() {
        match toks[i].0 {
            SyntaxKind::AMP
            | SyntaxKind::LIFETIME_IDENT
            | SyntaxKind::MUT_KW
            | SyntaxKind::CONST_KW
            | SyntaxKind::STAR
            | SyntaxKind::DYN_KW
            | SyntaxKind::IMPL_KW => i += 1,
            _ => break,
        }
    }
    let mut is_global = false;
    if i + 1 < toks.len() && toks[i].0 == SyntaxKind::COLON && toks[i + 1].0 == SyntaxKind::COLON {
        is_global = true;
        i += 2;
    }
    let mut segs: Vec<&str> = Vec::with_capacity(4);
    while i < toks.len() {
        match toks[i].0 {
            SyntaxKind::IDENT
            | SyntaxKind::CRATE_KW
            | SyntaxKind::SUPER_KW
            | SyntaxKind::SELF_KW
            | SyntaxKind::SELF_TYPE_KW => {
                segs.push(strip_raw_ident(toks[i].1));
                i += 1;
            }
            _ => break,
        }
        // Skip optional generic args `<...>` or turbofish `::<...>` on this path segment.
        let mut peek = i;
        if peek + 2 < toks.len()
            && toks[peek].0 == SyntaxKind::COLON
            && toks[peek + 1].0 == SyntaxKind::COLON
            && toks[peek + 2].0 == SyntaxKind::L_ANGLE
        {
            peek += 2;
        }
        if peek < toks.len() && toks[peek].0 == SyntaxKind::L_ANGLE {
            let mut angle_d = 0i32;
            let mut paren_d = 0i32;
            let mut brack_d = 0i32;
            let mut brace_d = 0i32;
            let mut prev_k = SyntaxKind::EOF;
            while peek < toks.len() {
                let k = toks[peek].0;
                match k {
                    SyntaxKind::L_PAREN => paren_d += 1,
                    SyntaxKind::R_PAREN => paren_d = (paren_d - 1).max(0),
                    SyntaxKind::L_BRACK => brack_d += 1,
                    SyntaxKind::R_BRACK => brack_d = (brack_d - 1).max(0),
                    SyntaxKind::L_CURLY => brace_d += 1,
                    SyntaxKind::R_CURLY => brace_d = (brace_d - 1).max(0),
                    SyntaxKind::L_ANGLE if paren_d == 0 && brack_d == 0 && brace_d == 0 => {
                        angle_d += 1;
                    }
                    SyntaxKind::R_ANGLE
                        if paren_d == 0
                            && brack_d == 0
                            && brace_d == 0
                            && prev_k != SyntaxKind::MINUS =>
                    {
                        angle_d -= 1;
                        if angle_d <= 0 {
                            peek += 1;
                            break;
                        }
                    }
                    _ => {}
                }
                prev_k = k;
                peek += 1;
            }
            i = peek;
        }
        if i + 1 < toks.len()
            && toks[i].0 == SyntaxKind::COLON
            && toks[i + 1].0 == SyntaxKind::COLON
        {
            i += 2;
        } else {
            break;
        }
    }
    if segs.is_empty() {
        None
    } else {
        Some((segs, is_global))
    }
}

/// Zero-parse reverse extraction of the qualifier immediately preceding `::ident`,
/// supporting both plain/turbofish paths (`AliasS::build`, `crate::foo::Bar::<T>::new`)
/// and UFCS forms (`<Runtime>::spawn`, `<Runtime as MyTrait>::spawn`).
fn trim_end_trivia(mut s: &str) -> &str {
    loop {
        let trimmed =
            s.trim_end_matches(|c: char| c.is_whitespace() || matches!(c, '\u{200E}' | '\u{200F}'));
        if trimmed.len() != s.len() {
            s = trimmed;
            continue;
        }
        // Strip trailing nested `/* ... */` block comment.
        if s.ends_with("*/") {
            let bytes = s.as_bytes();
            let mut i = bytes.len().saturating_sub(2);
            let mut depth = 1usize;
            while i >= 2 && depth > 0 {
                if bytes[i - 2] == b'*' && bytes[i - 1] == b'/' {
                    depth += 1;
                    i -= 2;
                } else if bytes[i - 2] == b'/' && bytes[i - 1] == b'*' {
                    depth -= 1;
                    i -= 2;
                } else {
                    i -= 1;
                }
            }
            if depth == 0 {
                s = &s[..i];
                continue;
            }
        }
        // Strip trailing `// ...` line comment if the final line starts with `//` (after code/ws).
        let line_start = s.rfind('\n').map_or(0, |p| p + 1);
        let tail = &s[line_start..];
        if let Some(rel_sl) = tail.find("//")
            && !tail[..rel_sl].contains('"')
        {
            s = &s[..line_start + rel_sl];
            continue;
        }
        break;
    }
    s
}

pub(super) fn extract_qualifier_before(src: &str, byte_off: usize) -> Option<QualifierBefore<'_>> {
    let before = src.get(..byte_off)?;
    let before = before.strip_suffix("r#").unwrap_or(before);
    let mut s = trim_end_trivia(trim_end_trivia(before).strip_suffix("::")?);
    if s.is_empty() {
        return None;
    }

    // Handle UFCS `<Type>::item` and `<Type as Trait>::item`.
    if s.ends_with('>')
        && let Some(c) = find_matching_l_angle(s)
        && is_ufcs_angle_prefix(&s[..c])
    {
        let inner = s[c + 1..s.len() - 1].trim();
        let (self_str, trait_str_opt) = split_ufcs_as(inner);
        let path = extract_head_path_from_type_str(self_str);
        let ufcs_trait = trait_str_opt.and_then(extract_head_path_from_type_str);
        return Some(QualifierBefore {
            path,
            ufcs_trait,
            ufcs_self_raw: Some(self_str),
            ufcs_proj_tail: Vec::new(),
        });
    }

    let mut rev_segs: Vec<&str> = Vec::with_capacity(4);
    let mut is_global = false;
    for _ in 0..16 {
        // Skip optional turbofish/generic args `<...>` attached to a path segment.
        if s.ends_with('>') {
            let c = find_matching_l_angle(s)?;
            if is_ufcs_angle_prefix(&s[..c]) {
                if !rev_segs.is_empty() {
                    let inner = s[c + 1..s.len() - 1].trim();
                    let (self_str, trait_str_opt) = split_ufcs_as(inner);
                    let path = extract_head_path_from_type_str(self_str);
                    let ufcs_trait = trait_str_opt.and_then(extract_head_path_from_type_str);
                    rev_segs.reverse();
                    return Some(QualifierBefore {
                        path,
                        ufcs_trait,
                        ufcs_self_raw: Some(self_str),
                        ufcs_proj_tail: rev_segs,
                    });
                }
                break;
            }
            s = s[..c].trim_end();
            s = s.strip_suffix("::").unwrap_or(s).trim_end();
        }
        let end = s.len();
        let start = s
            .rfind(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .map_or(0, |i| i + 1);
        let seg = &s[start..end];
        if seg.is_empty() {
            break;
        }
        let is_raw = s[..start].ends_with("r#");
        if !is_raw && is_expr_keyword(seg) {
            break;
        }
        rev_segs.push(seg);
        let cut_pos = if is_raw { start - 2 } else { start };
        s = s[..cut_pos].trim_end();
        if let Some(before) = s.strip_suffix("::") {
            let trimmed = before.trim_end();
            if trimmed.is_empty()
                || !trimmed
                    .as_bytes()
                    .last()
                    .is_some_and(|&b| b.is_ascii_alphanumeric() || b == b'_' || b == b'>')
            {
                is_global = true;
                break;
            }
            s = trimmed;
        } else {
            break;
        }
    }
    if rev_segs.is_empty() {
        return None;
    }
    rev_segs.reverse();
    Some(QualifierBefore {
        path: Some((rev_segs, is_global)),
        ufcs_trait: None,
        ufcs_self_raw: None,
        ufcs_proj_tail: Vec::new(),
    })
}

/// Conservative method call argument counter: returns `None` on closures (`|`), `#[cfg]`,
/// or unclosed parens so valid calls are NEVER falsely dropped!
pub(super) fn count_call_args_safe(
    lexed: &LexedStr<'_>,
    tok_map: &[u32],
    method_tok_idx: usize,
) -> Option<usize> {
    let mut i = method_tok_idx + 1;
    if i + 2 < tok_map.len()
        && lexed.kind(tok_map[i] as usize) == SyntaxKind::COLON
        && lexed.kind(tok_map[i + 1] as usize) == SyntaxKind::COLON
        && lexed.kind(tok_map[i + 2] as usize) == SyntaxKind::L_ANGLE
    {
        i += 2;
        let mut angle_d = 0i32;
        let mut inner_d = 0i32;
        while i < tok_map.len() {
            match lexed.kind(tok_map[i] as usize) {
                SyntaxKind::L_PAREN | SyntaxKind::L_BRACK | SyntaxKind::L_CURLY => inner_d += 1,
                SyntaxKind::R_PAREN | SyntaxKind::R_BRACK | SyntaxKind::R_CURLY => {
                    inner_d = (inner_d - 1).max(0);
                }
                SyntaxKind::L_ANGLE if inner_d == 0 => angle_d += 1,
                SyntaxKind::R_ANGLE if inner_d == 0 => {
                    if i > 0 && lexed.kind(tok_map[i - 1] as usize) == SyntaxKind::MINUS {
                        i += 1;
                        continue;
                    }
                    angle_d -= 1;
                    if angle_d <= 0 {
                        i += 1;
                        break;
                    }
                }
                _ => {}
            }
            i += 1;
        }
    }
    if i >= tok_map.len() || lexed.kind(tok_map[i] as usize) != SyntaxKind::L_PAREN {
        return None;
    }
    i += 1;
    let mut paren_d = 1i32;
    let mut brack_d = 0i32;
    let mut brace_d = 0i32;
    let mut args = 0usize;
    let mut saw_in_arg = false;
    while i < tok_map.len() {
        let k = lexed.kind(tok_map[i] as usize);
        if paren_d == 1 && brack_d == 0 && brace_d == 0 {
            if k == SyntaxKind::R_PAREN {
                if saw_in_arg {
                    args += 1;
                }
                return Some(args);
            }
            if k == SyntaxKind::COMMA {
                args += 1;
                saw_in_arg = false;
                i += 1;
                continue;
            }
            // Bail out conservatively on closures (`|a, b| ...`) or `#[cfg(...)]` attributes.
            if k == SyntaxKind::PIPE {
                return None;
            }
            if k == SyntaxKind::POUND
                && i + 2 < tok_map.len()
                && lexed.kind(tok_map[i + 1] as usize) == SyntaxKind::L_BRACK
                && matches!(lexed.text(tok_map[i + 2] as usize), "cfg" | "cfg_attr")
            {
                return None;
            }
        }
        saw_in_arg = true;
        match k {
            SyntaxKind::L_PAREN => paren_d += 1,
            SyntaxKind::R_PAREN => paren_d -= 1,
            SyntaxKind::L_BRACK => brack_d += 1,
            SyntaxKind::R_BRACK => brack_d = (brack_d - 1).max(0),
            SyntaxKind::L_CURLY => brace_d += 1,
            SyntaxKind::R_CURLY => brace_d = (brace_d - 1).max(0),
            _ => {}
        }
        i += 1;
    }
    None
}

/// Single-pass zero-allocation conservative scan over `&body[..rel]` (skipping line/block
/// comments, normal strings, and raw strings `r#"..."#`) returning `true` iff `rel` may be:
/// 1. inside an unclosed `<ident>!(...)` / `<ident>![...]` / `<ident>!{...}` macro call,
/// 2. inside a nested `fn ... { ... }` body, or
/// 3. preceded by a `#[cfg` attribute outside comments/strings.
///
/// Clean call sites in functions that only contain `!=`, `!flag`, closed `debug!(...)`, or
/// `"pub fn ..."` inside test string literals skip full-file loads & `SyntaxTree` parsing!
pub(super) fn body_needs_incoming_ast_verify(body: &str, rel: usize) -> bool {
    let prefix = body.get(..rel).unwrap_or("");
    if !prefix.contains('!') && !prefix.contains("fn") && !prefix.contains("cfg") {
        return false;
    }
    let bytes = prefix.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    // Stack of open delimiters relevant to macro calls (`kind == 1`) and nested `fn` bodies (`kind == 2`).
    let mut stack: [(u8, u8); 64] = [(0, 0); 64];
    let mut sp = 0usize;
    let mut macro_depth = 0usize;
    let mut nested_fn_depth = 0usize;
    let mut pending_nested_fn = false;

    while i < len {
        if let Some(next) = crate::text_scan::skip_rust_comment_or_string(bytes, i) {
            i = next;
            continue;
        }
        let b = bytes[i];
        // Detect `#[cfg...` or `#[ cfg...` outside strings/comments
        if b == b'#' && i + 1 < len && bytes[i + 1] == b'[' {
            let mut j = i + 2;
            while j < len && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if bytes.get(j..j + 3) == Some(b"cfg") {
                return true;
            }
        }
        // Detect nested `fn <ident>` item (NOT `fn(` function pointer type!)
        if b == b'f'
            && i + 2 < len
            && bytes[i + 1] == b'n'
            && bytes[i + 2].is_ascii_whitespace()
            && (i == 0
                || !(bytes[i - 1].is_ascii_alphanumeric()
                    || bytes[i - 1] == b'_'
                    || bytes[i - 1] >= 0x80))
        {
            let mut j = i + 3;
            while j < len && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < len && (bytes[j].is_ascii_alphabetic() || bytes[j] == b'_' || bytes[j] >= 0x80) {
                pending_nested_fn = true;
            }
            i += 2;
            continue;
        }
        // Detect `<ident> ! ( | [ | {`
        if b == b'!' && i > 0 && i + 1 < len && bytes[i + 1] != b'=' {
            let mut prev = i;
            while prev > 0 && bytes[prev - 1].is_ascii_whitespace() {
                prev -= 1;
            }
            let preceded_by_ident = prev > 0
                && (bytes[prev - 1].is_ascii_alphanumeric()
                    || bytes[prev - 1] == b'_'
                    || bytes[prev - 1] >= 0x80);
            if preceded_by_ident {
                let mut next = i + 1;
                while next < len && bytes[next].is_ascii_whitespace() {
                    next += 1;
                }
                let closer = match bytes.get(next).copied() {
                    Some(b'(') => Some(b')'),
                    Some(b'[') => Some(b']'),
                    Some(b'{') => Some(b'}'),
                    _ => None,
                };
                if let Some(cl) = closer {
                    if sp >= stack.len() {
                        return true;
                    }
                    stack[sp] = (cl, 1);
                    sp += 1;
                    macro_depth += 1;
                    i = next + 1;
                    continue;
                }
            }
        }
        match b {
            b';' if pending_nested_fn => {
                pending_nested_fn = false;
            }
            b'{' if pending_nested_fn => {
                pending_nested_fn = false;
                if sp >= stack.len() {
                    return true;
                }
                stack[sp] = (b'}', 2);
                sp += 1;
                nested_fn_depth += 1;
            }
            b'(' | b'[' | b'{' => {
                if macro_depth > 0 || nested_fn_depth > 0 {
                    let cl = match b {
                        b'(' => b')',
                        b'[' => b']',
                        _ => b'}',
                    };
                    if sp >= stack.len() {
                        return true;
                    }
                    stack[sp] = (cl, 0);
                    sp += 1;
                }
            }
            b')' | b']' | b'}' if sp > 0 && stack[sp - 1].0 == b => {
                sp -= 1;
                match stack[sp].1 {
                    1 => macro_depth -= 1,
                    2 => nested_fn_depth -= 1,
                    _ => {}
                }
            }
            _ => {}
        }
        i += 1;
    }
    macro_depth > 0 || nested_fn_depth > 0
}

/// Check whether a `"path"` reference at `ident_start..ident_start+ident_len` is actually
/// invoked as a call (`foo(...)` or `foo::<...>(...)`), NOT used as a function value (`let f = foo;`).
pub fn is_path_invoked_as_call(src: &str, ident_start: usize, ident_len: usize) -> bool {
    let mut rest = src.get(ident_start + ident_len..).unwrap_or("");
    loop {
        let trimmed = rest.trim_start();
        if let Some(after_line) = trimmed.strip_prefix("//") {
            rest = after_line.split_once('\n').map_or("", |(_, tail)| tail);
            continue;
        }
        if let Some(after_blk) = trimmed.strip_prefix("/*") {
            rest = after_blk.split_once("*/").map_or("", |(_, tail)| tail);
            continue;
        }
        rest = trimmed;
        break;
    }
    if rest.starts_with('(') {
        return true;
    }
    // Parenthesized callee: `(foo)()` / `((foo))()` — require matching `(` before `ident_start`!
    if rest.starts_with(')') {
        let mut r_parens = 0usize;
        let mut after_rp = rest;
        while let Some(next) = after_rp.strip_prefix(')') {
            r_parens += 1;
            after_rp = next.trim_start();
        }
        if after_rp.starts_with('(') {
            let pre = src.get(..ident_start).unwrap_or("").trim_end();
            let l_parens = pre.bytes().rev().take_while(|&b| b == b'(').count();
            if l_parens >= r_parens {
                return true;
            }
        }
    }
    // Skip optional turbofish `::<...>` then check for `(`
    if let Some(after_c2) = rest.strip_prefix("::") {
        let after_ws = after_c2.trim_start();
        if after_ws.starts_with('<') {
            let mut depth = 0i32;
            let bytes = after_ws.as_bytes();
            let mut i = 0usize;
            while i < bytes.len() {
                match bytes[i] {
                    b'<' => depth += 1,
                    b'>' => {
                        if i > 0 && bytes[i - 1] == b'-' {
                            i += 1;
                            continue;
                        }
                        depth -= 1;
                        if depth == 0 {
                            return after_ws[i + 1..].trim_start().starts_with('(');
                        }
                    }
                    _ => {}
                }
                i += 1;
            }
        }
    }
    false
}

/// Zero-allocation LHS assignment detector for field highlights (`q.x = 9; q.x += 3;` -> `Write`,
/// excluding `==`, `=>`, `!=`, `<=`, `>=`).
pub(super) fn is_field_write_at(src: &str, byte_start: u32, byte_len: u32) -> bool {
    let start = (byte_start as usize).min(src.len());
    let end = (byte_start.saturating_add(byte_len) as usize).min(src.len());
    if start == 0 || end >= src.len() {
        return false;
    }
    // Must be preceded by `.` (ignoring horizontal whitespace), ensuring field access `q.x`,
    // not a record literal or pattern `Point { x: ... }` or local variable.
    let pre = src[..start].trim_end();
    if !pre.ends_with('.') || pre.ends_with("..") {
        return false;
    }
    let rest = src[end..].trim_start_matches([' ', '\t']);
    let bytes = rest.as_bytes();
    if bytes.is_empty() {
        return false;
    }
    match bytes[0] {
        b'=' => !matches!(bytes.get(1), Some(b'=' | b'>')),
        b'+' | b'-' | b'*' | b'/' | b'%' | b'&' | b'|' | b'^' => bytes.get(1) == Some(&b'='),
        b'<' if bytes.get(1) == Some(&b'<') => bytes.get(2) == Some(&b'='),
        b'>' if bytes.get(1) == Some(&b'>') => bytes.get(2) == Some(&b'='),
        _ => false,
    }
}

/// Fast raw-bytes substring check (zero allocations) for reused-buffer item-level macro pre-filtering.
pub(super) fn bytes_contain(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() {
        return true;
    }
    if needle.len() > haystack.len() {
        return false;
    }
    let first = needle[0];
    let limit = haystack.len() - needle.len();
    let mut i = 0usize;
    while i <= limit {
        if let Some(rel) = haystack[i..=limit].iter().position(|&b| b == first) {
            let pos = i + rel;
            if &haystack[pos..pos + needle.len()] == needle {
                return true;
            }
            i = pos + 1;
        } else {
            return false;
        }
    }
    false
}

/// Fast zero-allocation pre-check: returns `true` iff `src` contains `ident` inside an
/// item-level macro invocation (`<mac>!(...)` / `<mac>!{...}` / `<mac>![...]` outside `fn` bodies)
/// or (when `allow_const_attr`) inside an item-level `#[...]` attribute. Skips `fn` bodies,
/// strings, and comments so 95%+ of files avoid `parse_skeleton` entirely!
fn slice_has_bare_macro_ident_arg(slice: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() || needle.len() > slice.len() {
        return false;
    }
    let is_id = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b >= 0x80;
    let mut i = 0usize;
    let len = slice.len();
    while i + needle.len() <= len {
        let b = slice[i];
        if b == b'/' && i + 1 < len && slice[i + 1] == b'/' {
            i += 2;
            while i < len && slice[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'"' {
            i += 1;
            while i < len {
                if slice[i] == b'\\' {
                    i += 2;
                    continue;
                }
                if slice[i] == b'"' {
                    i += 1;
                    break;
                }
                i += 1;
            }
            continue;
        }
        if b == needle[0]
            && &slice[i..i + needle.len()] == needle
            && (i == 0 || !is_id(slice[i - 1]))
            && (i + needle.len() == len || !is_id(slice[i + needle.len()]))
        {
            let mut r = i + needle.len();
            while r < len && slice[r].is_ascii_whitespace() {
                r += 1;
            }
            let followed_by_decl_punct = (slice.get(r) == Some(&b':')
                && slice.get(r + 1) != Some(&b':'))
                || slice.get(r) == Some(&b'!');
            if !followed_by_decl_punct {
                let mut l = i;
                while l > 0 && slice[l - 1].is_ascii_whitespace() {
                    l -= 1;
                }
                let prev_ok = if l == 0 {
                    true
                } else {
                    let pb = slice[l - 1];
                    if matches!(pb, b'.' | b':' | b'$' | b'#') {
                        false
                    } else if is_id(pb) {
                        let mut ws = l - 1;
                        while ws > 0 && is_id(slice[ws - 1]) {
                            ws -= 1;
                        }
                        !matches!(
                            &slice[ws..l],
                            b"fn"
                                | b"let"
                                | b"mut"
                                | b"const"
                                | b"static"
                                | b"type"
                                | b"struct"
                                | b"enum"
                                | b"trait"
                                | b"mod"
                                | b"use"
                                | b"as"
                                | b"pub"
                                | b"ref"
                                | b"for"
                                | b"in"
                                | b"impl"
                        )
                    } else {
                        true
                    }
                };
                if prev_ok {
                    return true;
                }
            }
            i += needle.len();
            continue;
        }
        i += 1;
    }
    false
}

pub(super) fn has_item_level_macro_or_attr_with_ident(
    src: &str,
    ident: &str,
    allow_const_attr: bool,
) -> bool {
    has_item_level_macro_or_attr_with_ident_impl(src, ident, allow_const_attr, false)
}

pub(super) fn has_item_level_macro_bare_ident_arg(src: &str, ident: &str) -> bool {
    has_item_level_macro_or_attr_with_ident_impl(src, ident, false, true)
}

fn has_item_level_macro_or_attr_with_ident_impl(
    src: &str,
    ident: &str,
    allow_const_attr: bool,
    bare_arg_only: bool,
) -> bool {
    let bytes = src.as_bytes();
    let needle = ident.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut brace_depth = 0usize;
    let mut fn_body_depth: Option<usize> = None;
    let mut pending_fn_body = false;

    while i < len {
        if let Some(next) = crate::text_scan::skip_rust_comment_or_string(bytes, i) {
            i = next;
            continue;
        }
        let b = bytes[i];

        if let Some(fd) = fn_body_depth {
            if b == b'{' {
                brace_depth += 1;
            } else if b == b'}' {
                brace_depth = brace_depth.saturating_sub(1);
                if brace_depth <= fd {
                    fn_body_depth = None;
                }
            }
            i += 1;
            continue;
        }

        // Outside fn bodies: check `#[...]` for Const helper attrs.
        if allow_const_attr && b == b'#' && i + 1 < len && bytes[i + 1] == b'[' {
            let start = i + 2;
            let mut j = start;
            let mut bd = 1i32;
            while j < len && bd > 0 {
                match bytes[j] {
                    b'[' => bd += 1,
                    b']' => bd -= 1,
                    b'"' => {
                        j += 1;
                        while j < len {
                            if bytes[j] == b'\\' {
                                j += 2;
                                continue;
                            }
                            if bytes[j] == b'"' {
                                break;
                            }
                            j += 1;
                        }
                    }
                    _ => {}
                }
                j += 1;
            }
            if bytes_contain(&bytes[start..j.min(len)], needle) {
                return true;
            }
            i = j;
            continue;
        }

        // Track `fn <ident>` item headers so we skip their `{ ... }` bodies completely.
        if b == b'f'
            && i + 2 < len
            && bytes[i + 1] == b'n'
            && bytes[i + 2].is_ascii_whitespace()
            && (i == 0
                || !(bytes[i - 1].is_ascii_alphanumeric()
                    || bytes[i - 1] == b'_'
                    || bytes[i - 1] >= 0x80))
        {
            let mut j = i + 3;
            while j < len && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < len && (bytes[j].is_ascii_alphabetic() || bytes[j] == b'_' || bytes[j] >= 0x80) {
                pending_fn_body = true;
            }
            i += 2;
            continue;
        }

        // Check item-level macro invocation `<ident> ! ( | [ | {` (skipping `macro_rules!`).
        if b == b'!' && i > 0 && i + 1 < len && bytes[i + 1] != b'=' && !pending_fn_body {
            let mut prev_end = i;
            while prev_end > 0 && bytes[prev_end - 1].is_ascii_whitespace() {
                prev_end -= 1;
            }
            let mut prev_start = prev_end;
            while prev_start > 0
                && (bytes[prev_start - 1].is_ascii_alphanumeric()
                    || bytes[prev_start - 1] == b'_'
                    || bytes[prev_start - 1] >= 0x80)
            {
                prev_start -= 1;
            }
            if prev_start < prev_end {
                let mac_name = &bytes[prev_start..prev_end];
                if mac_name != b"macro_rules" {
                    let mut next = i + 1;
                    while next < len && bytes[next].is_ascii_whitespace() {
                        next += 1;
                    }
                    let delim = match bytes.get(next).copied() {
                        Some(b'(') => Some((b'(', b')')),
                        Some(b'[') => Some((b'[', b']')),
                        Some(b'{') => Some((b'{', b'}')),
                        _ => None,
                    };
                    if let Some((open_b, close_b)) = delim {
                        let start = next + 1;
                        let mut j = start;
                        let mut d = 1i32;
                        while j < len && d > 0 {
                            let c = bytes[j];
                            if c == b'/' && j + 1 < len && bytes[j + 1] == b'/' {
                                j += 2;
                                while j < len && bytes[j] != b'\n' {
                                    j += 1;
                                }
                                continue;
                            }
                            if c == b'"' {
                                j += 1;
                                while j < len {
                                    if bytes[j] == b'\\' {
                                        j += 2;
                                        continue;
                                    }
                                    if bytes[j] == b'"' {
                                        j += 1;
                                        break;
                                    }
                                    j += 1;
                                }
                                continue;
                            }
                            if c == open_b {
                                d += 1;
                            } else if c == close_b {
                                d -= 1;
                            }
                            j += 1;
                        }
                        if !is_template_macro_name(std::str::from_utf8(mac_name).unwrap_or(""))
                            && bytes_contain(&bytes[start..j.min(len)], needle)
                            && (!bare_arg_only
                                || slice_has_bare_macro_ident_arg(
                                    &bytes[start..j.min(len)],
                                    needle,
                                ))
                        {
                            return true;
                        }
                        i = j;
                        continue;
                    }
                }
            }
        }

        match b {
            b';' if pending_fn_body => pending_fn_body = false,
            b'{' => {
                if pending_fn_body {
                    pending_fn_body = false;
                    fn_body_depth = Some(brace_depth);
                }
                brace_depth += 1;
            }
            b'}' => brace_depth = brace_depth.saturating_sub(1),
            _ => {}
        }
        i += 1;
    }
    false
}

/// Extract every non-comment `use ...;` path in `src` that explicitly binds `ident` (handling
/// simple `use a::b::Ident;`, braced `use a::b::{Ident, C};`, self-braced `use a::Ident::{self, C};`,
/// and `use a::b as Ident;`). Also returns any glob roots (`use crate_or_mod::*;`) separately.
pub(super) fn extract_src_import_paths_for_ident(
    src: &str,
    ident: &str,
) -> (Vec<Vec<String>>, Vec<Vec<String>>) {
    let mut explicit: Vec<Vec<String>> = Vec::new();
    let mut globs: Vec<Vec<String>> = Vec::new();
    if ident.is_empty() || !src.contains("use ") {
        return (explicit, globs);
    }
    // Strip line comments (`//...`) quickly line-by-line so doc-comment `/// use ...;` is ignored.
    let mut clean = String::with_capacity(src.len().min(32 * 1024));
    for line in src.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("//") {
            continue;
        }
        if let Some(pos) = line.find("//")
            && !line[..pos].contains('"')
        {
            clean.push_str(&line[..pos]);
            clean.push('\n');
            continue;
        }
        clean.push_str(line);
        clean.push('\n');
    }

    fn expand_use_tree(
        tree: &str,
        prefix: &[String],
        ident: &str,
        explicit: &mut Vec<Vec<String>>,
        globs: &mut Vec<Vec<String>>,
    ) {
        let t = tree.trim();
        if t.is_empty() {
            return;
        }
        // Split top-level comma-separated items inside `{ ... }` if wrapped.
        if let Some(inner) = t.strip_prefix('{').and_then(|s| s.strip_suffix('}')) {
            let mut depth = 0i32;
            let mut start = 0usize;
            for (idx, b) in inner.bytes().enumerate() {
                match b {
                    b'{' => depth += 1,
                    b'}' => depth -= 1,
                    b',' if depth == 0 => {
                        expand_use_tree(&inner[start..idx], prefix, ident, explicit, globs);
                        start = idx + 1;
                    }
                    _ => {}
                }
            }
            expand_use_tree(&inner[start..], prefix, ident, explicit, globs);
            return;
        }
        // Check for nested `{ ... }` group (`a::b::{c, d}`).
        if let Some(lbrace) = t.find('{')
            && let Some(rbrace) = t.rfind('}')
            && rbrace > lbrace
        {
            let head = t[..lbrace].trim().trim_end_matches("::");
            let mut next_pref = prefix.to_vec();
            for seg in head.trim_start_matches("::").split("::") {
                let s = strip_raw_ident(seg.trim());
                if !s.is_empty() {
                    next_pref.push(s.to_owned());
                }
            }
            expand_use_tree(&t[lbrace..=rbrace], &next_pref, ident, explicit, globs);
            return;
        }
        // Leaf `path` or `path as alias` or `path::*`.
        let (path_part, alias_part) = if let Some((p, a)) = t.split_once(" as ") {
            (p.trim(), Some(strip_raw_ident(a.trim())))
        } else {
            (t, None)
        };
        let mut full = prefix.to_vec();
        for seg in path_part.trim_start_matches("::").split("::") {
            let s = strip_raw_ident(seg.trim());
            if !s.is_empty() {
                full.push(s.to_owned());
            }
        }
        if full.last().map(String::as_str) == Some("*") {
            full.pop();
            if !full.is_empty() {
                globs.push(full);
            }
            return;
        }
        if full.last().map(String::as_str) == Some("self") {
            full.pop();
        }
        if full.is_empty() {
            return;
        }
        let local_nm = alias_part.unwrap_or_else(|| full.last().map(String::as_str).unwrap_or(""));
        if local_nm == ident {
            explicit.push(full);
        }
    }

    let mut rest = clean.as_str();
    while let Some(pos) = rest.find("use ") {
        let before_ok = pos == 0
            || !rest[..pos]
                .chars()
                .next_back()
                .is_some_and(rsym_parser::is_ident_continue);
        let after = &rest[pos + 4..];
        let Some(semi) = after.find(';') else {
            break;
        };
        if before_ok {
            let stmt = after[..semi].trim();
            if stmt.contains(ident) || stmt.contains('*') {
                expand_use_tree(stmt, &[], ident, &mut explicit, &mut globs);
            }
        }
        rest = &after[semi + 1..];
    }
    (explicit, globs)
}

/// Inspect `use ...;` statements directly in `src` (a function body or inactive-`#[cfg]` file
/// whose imports are absent from `CrateModTree.mod_imports`). Returns `true` iff `src` contains
/// at least one explicit non-glob `use` binding `ident` AND every such binding comes from `std`/
/// `core`/`alloc` (when `target_is_std` is `false`).
pub(super) fn src_explicitly_imports_from_std(src: &str, ident: &str, target_is_std: bool) -> bool {
    if target_is_std || ident.is_empty() || !src.contains("use ") || !src.contains(ident) {
        return false;
    }
    let (explicit, _) = extract_src_import_paths_for_ident(src, ident);
    !explicit.is_empty()
        && explicit.iter().all(|segs| {
            segs.first()
                .is_some_and(|r| matches!(r.as_str(), "std" | "core" | "alloc"))
        })
}

/// Detect local `use ...::OtherEnum::*;` inside a function body (e.g. `use self::Unexpected::*;`
/// or `use self::GlobSetMatchStrategy::*;`) when `enum_qual` is NOT glob-imported in `body_str`.
pub(super) fn body_has_conflicting_enum_glob(body_str: &str, enum_qual: &str) -> bool {
    if enum_qual.is_empty() || !body_str.contains("::*;") {
        return false;
    }
    let mut saw_other_enum_glob = false;
    let mut rest = body_str;
    while let Some(pos) = rest.find("use ") {
        let before_ok = pos == 0
            || !rest[..pos]
                .chars()
                .next_back()
                .is_some_and(rsym_parser::is_ident_continue);
        let after = &rest[pos + 4..];
        let Some(semi) = after.find(';') else {
            break;
        };
        if before_ok {
            let stmt = after[..semi].trim();
            if let Some(before_star) = stmt.strip_suffix("::*") {
                let last_seg = before_star
                    .rsplit("::")
                    .next()
                    .map(|s| strip_raw_ident(s.trim()))
                    .unwrap_or("");
                if last_seg == enum_qual {
                    return false;
                }
                if last_seg
                    .as_bytes()
                    .first()
                    .is_some_and(|b| b.is_ascii_uppercase())
                {
                    saw_other_enum_glob = true;
                }
            }
        }
        rest = &after[semi + 1..];
    }
    saw_other_enum_glob
}

/// Detect a local item declaration (`struct Ident`, `enum Ident`, `type Ident`, `trait Ident`,
/// `union Ident`, `const Ident`, `static Ident`, `fn Ident`) directly inside a function body
/// that shadows a same-named item from another crate/module (e.g. `fn complex() { struct First { .. } }`).
pub(super) fn body_defines_local_item(body_str: &str, ident: &str, kind: DefKind) -> bool {
    if ident.is_empty() || !body_str.contains(ident) {
        return false;
    }
    let kws: &[&str] = if kind.is_type_ns() {
        &["struct", "enum", "type", "trait", "union"]
    } else if matches!(kind, DefKind::Fn | DefKind::Const | DefKind::Static) {
        &["fn", "const", "static"]
    } else {
        return false;
    };
    let mut from = 0usize;
    while let Some(rel) = find_whole_ident_in_slice(&body_str[from..], ident) {
        let abs = from + rel;
        let pre = body_str[..abs].trim_end();
        for &kw in kws {
            if let Some(before_kw) = pre.strip_suffix(kw) {
                let kw_boundary = before_kw
                    .chars()
                    .next_back()
                    .is_none_or(|c| !rsym_parser::is_ident_continue(c));
                if kw_boundary {
                    // Reject `const` inside `*const Type` pointer syntax.
                    if kw == "const" && before_kw.trim_end().ends_with('*') {
                        continue;
                    }
                    return true;
                }
            }
        }
        from = abs + ident.len();
    }
    false
}

/// A single segment in a simple dot-receiver chain (`self.world().crate_name` ->
/// `[DotChainSeg { name: "self", is_call: false }, DotChainSeg { name: "world", is_call: true }]`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) struct DotChainSeg<'a> {
    pub name: &'a str,
    pub is_call: bool,
    pub indexed: bool,
}

/// Extract a simple dot-receiver chain immediately preceding `.member` at `byte_off`
/// (e.g. `self.world.crate_name(cid)` -> `[self, world]`, `self.world().crate_name(cid)` ->
/// `[self, world()]`, `args.heading` -> `[args]`, `(&args).heading` -> `[args]`).
/// Returns `None` if preceded by non-empty-arg calls, indexing, or complex expressions.
pub(super) fn extract_dot_receiver_chain(
    src: &str,
    byte_off: usize,
) -> Option<Vec<DotChainSeg<'_>>> {
    let pre = src.get(..byte_off)?.trim_end();
    let mut s = pre.strip_suffix('.')?;
    if s.ends_with('.') {
        return None;
    }
    s = s.trim_end();

    let mut rev: Vec<DotChainSeg<'_>> = Vec::with_capacity(4);
    for _ in 0..8 {
        if s.is_empty() {
            break;
        }
        // Unwrap trailing `[index]` (e.g. `d.columns()[0].name()` or `items[i].foo()`) and
        // outer grouping parens `(&args)` / `(*world)` OR recognize a 0-arg method call `world()`.
        let mut indexed = false;
        if s.ends_with(']') {
            let bytes = s.as_bytes();
            let mut depth = 0i32;
            let mut open = None;
            for i in (0..bytes.len()).rev() {
                match bytes[i] {
                    b']' => depth += 1,
                    b'[' => {
                        depth -= 1;
                        if depth == 0 {
                            open = Some(i);
                            break;
                        }
                    }
                    _ => {}
                }
            }
            let op = open?;
            indexed = true;
            s = s[..op].trim_end();
        }
        let mut is_call = false;
        while s.ends_with(')') {
            let bytes = s.as_bytes();
            let mut depth = 0i32;
            let mut open = None;
            for i in (0..bytes.len()).rev() {
                match bytes[i] {
                    b')' => depth += 1,
                    b'(' => {
                        depth -= 1;
                        if depth == 0 {
                            open = Some(i);
                            break;
                        }
                    }
                    _ => {}
                }
            }
            let op = open?;
            let inside = s[op + 1..s.len() - 1].trim();
            let before_paren = s[..op].trim_end();
            if before_paren
                .as_bytes()
                .last()
                .is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_')
            {
                // Allow only zero-argument `.method()` calls in chains (e.g. `self.world().crate_name(..)`).
                if !inside.is_empty() {
                    return None;
                }
                is_call = true;
                s = before_paren;
                break;
            }
            if before_paren.ends_with('>') {
                // Turbofish call `foo::<T>()` — bail out cleanly.
                return None;
            }
            s = inside;
            while let Some(rest) = s
                .strip_prefix("&mut")
                .filter(|r| r.starts_with(|c: char| c.is_whitespace() || c == '('))
                .or_else(|| s.strip_prefix('&'))
                .or_else(|| s.strip_prefix('*'))
            {
                s = rest.trim_start();
            }
        }

        let end = s.len();
        let start = s
            .rfind(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .map_or(0, |i| i + 1);
        let seg = &s[start..end];
        if seg.is_empty()
            || seg.as_bytes()[0].is_ascii_digit()
            || (!s[..start].ends_with("r#") && seg != "self" && is_expr_keyword(seg))
        {
            return None;
        }
        // Reject a leading standalone free-function call `make_foo().bar()` — only allow
        // 0-arg calls as dot-projected methods (checked after reversing).
        rev.push(DotChainSeg {
            name: seg,
            is_call,
            indexed,
        });
        let cut = if s[..start].ends_with("r#") {
            start - 2
        } else {
            start
        };
        let rest = s[..cut].trim_end();
        if let Some(before_dot) = rest.strip_suffix('.') {
            if before_dot.ends_with('.') {
                return None;
            }
            s = before_dot.trim_end();
            continue;
        }
        // Reject path-qualified prefixes like `Foo::bar.baz` or `mod::val.baz` as bare locals.
        if rest.ends_with("::") {
            return None;
        }
        break;
    }
    if rev.is_empty() {
        return None;
    }
    rev.reverse();
    if rev[0].is_call {
        return None;
    }
    Some(rev)
}

/// Find the byte offset of the nearest enclosing `fn` header (`fn ... {`) around `byte_off`
/// (including inactive `#[cfg(...)]` functions absent from `CrateModTree`), returning the
/// header slice `fn ... where ...` up to the opening `{` or `;`.
pub(super) fn find_enclosing_fn_header_in_src(src: &str, byte_off: usize) -> Option<&str> {
    if byte_off > src.len() {
        return None;
    }
    // Search backward up to 2 KiB for `fn <ident>` whose header encompasses or precedes `byte_off`.
    let win_start = src.floor_char_boundary(byte_off.saturating_sub(2048));
    let win_end = src.ceil_char_boundary((byte_off + 1024).min(src.len()));
    let window = &src[win_start..win_end];
    let rel_off = byte_off - win_start;

    let mut best: Option<(usize, usize)> = None;
    let mut scan = 0usize;
    while let Some(pos) = find_whole_ident_in_slice(&window[scan..], "fn") {
        let abs = scan + pos;
        if abs > rel_off {
            break;
        }
        scan = abs + 2;
        // Skip function pointer types (`fn(...)`) where `(` immediately follows `fn`.
        let after = window[abs + 2..].trim_start();
        if after.starts_with('(') {
            continue;
        }
        // Locate end of signature (`{` or `;` at paren/bracket depth 0).
        let bytes = window.as_bytes();
        let mut p = abs + 2;
        let mut paren_d = 0i32;
        let mut brack_d = 0i32;
        let mut sig_end = None;
        while p < bytes.len() {
            match bytes[p] {
                b'(' => paren_d += 1,
                b')' => paren_d = (paren_d - 1).max(0),
                b'[' => brack_d += 1,
                b']' => brack_d = (brack_d - 1).max(0),
                b'{' | b';' if paren_d == 0 && brack_d == 0 => {
                    sig_end = Some(p);
                    break;
                }
                _ => {}
            }
            p += 1;
        }
        if let Some(se) = sig_end {
            // Accept if `byte_off` is inside the signature itself (`abs..=se`) or inside its body.
            if se >= rel_off
                || window[se..rel_off].matches('{').count()
                    > window[se..rel_off].matches('}').count()
            {
                best = Some((abs, se));
            }
        }
    }
    best.map(|(s, e)| &window[s..e])
}

/// Returns `true` if `src` could possibly bring `enum_name::variant_name` into unqualified scope
/// (via `use ...::EnumName::*`, `use ...::EnumName::Variant`, `use ...::EnumName::{..., Variant}`,
/// or `use Self::*` inside `impl EnumName`). Used to reject bare unrelated struct/variant names
/// in other crates when `resolve_path_with_overlay` could not resolve the unqualified ident.
pub(super) fn src_may_glob_or_import_enum_variant(
    src: &str,
    enum_name: &str,
    variant_name: &str,
) -> bool {
    if enum_name.is_empty() {
        return true;
    }
    let enum_colon2 = format!("{enum_name}::");
    if src.contains(&enum_colon2) {
        return true;
    }
    // Check `use Self::*` or `use Self::Variant` when the file itself implements `enum_name`.
    if (src.contains("Self::*") || src.contains(&format!("Self::{variant_name}")))
        && src.contains(enum_name)
    {
        return true;
    }
    false
}

/// Find the byte offset (relative to `body_src`) of the nearest local binding declaration
/// (`let var`, `let mut var`, `for var in`, `for (_, var) in`, or `(var:` param) before
/// `before_rel_off` that is ALREADY in scope at `before_rel_off`.
pub(super) fn find_local_binding_decl_in_body(
    body_src: &str,
    before_rel_off: usize,
    var_name: &str,
) -> Option<usize> {
    if var_name.is_empty() || before_rel_off > body_src.len() {
        return None;
    }
    let prefix = &body_src[..before_rel_off];
    let mut best: Option<usize> = None;
    let mut scan = 0usize;
    while let Some(rel) = find_whole_ident_in_slice(&prefix[scan..], var_name) {
        let abs = scan + rel;
        scan = abs + var_name.len();
        let before = prefix[..abs].trim_end();
        let after_slice = &prefix[abs + var_name.len()..];
        let after = after_slice.trim_start();
        let preceded_by_let = before
            .strip_suffix("mut")
            .map(str::trim_end)
            .unwrap_or(before)
            .strip_suffix("let")
            .is_some_and(|b| {
                b.chars()
                    .next_back()
                    .is_none_or(|c| !rsym_parser::is_ident_continue(c))
            });
        // In `let x = expr(x);`, `x` inside `expr(x)` refers to the OUTER binding/parameter,
        // NOT the newly introduced `let x` which only enters scope after `;` (or `{` for `if let`).
        if preceded_by_let {
            if after_slice.contains(';') || after_slice.contains('{') {
                best = Some(abs);
            }
            continue;
        }
        let preceded_by_for = before.strip_suffix("for").is_some_and(|b| {
            b.chars()
                .next_back()
                .is_none_or(|c| !rsym_parser::is_ident_continue(c))
        });
        // `for var in ...` / `if let Some(var) = ...` / `for (i, var) in ...` / `|var|`
        let is_simple_pat_bind = preceded_by_for
            || ((before.ends_with('(') || before.ends_with('|'))
                && (after.starts_with(')')
                    || after.starts_with('|')
                    || after.starts_with(':')
                    || after.starts_with(',')))
            || (before.ends_with(',')
                && (after.starts_with(')') || after.starts_with(','))
                && after_slice.contains("in "));
        if is_simple_pat_bind {
            best = Some(abs);
        }
    }
    best
}

/// Returns `true` if `snippet` (starting at a `DefRecord`'s `span_start`, skipping leading
/// trivia/comments/outer attributes) begins with a macro invocation `<path>::<ident>!` rather
/// than an explicit Rust item keyword (`fn`, `mod`, `struct`, `enum`, etc.).
pub(super) fn span_starts_with_macro_call(snippet: &str) -> bool {
    let lexed = LexedStr::new(Edition::Edition2024, snippet);
    let n = lexed.len();
    let mut i = 0usize;
    while i < n {
        let k = lexed.kind(i);
        if k.is_trivia() {
            i += 1;
            continue;
        }
        // Skip outer attributes `#[...]`
        if k == SyntaxKind::POUND {
            i += 1;
            while i < n && lexed.kind(i).is_trivia() {
                i += 1;
            }
            if i < n && lexed.kind(i) == SyntaxKind::L_BRACK {
                let mut depth = 0i32;
                while i < n {
                    match lexed.kind(i) {
                        SyntaxKind::L_BRACK => depth += 1,
                        SyntaxKind::R_BRACK => {
                            depth -= 1;
                            if depth == 0 {
                                i += 1;
                                break;
                            }
                        }
                        _ => {}
                    }
                    i += 1;
                }
                continue;
            }
        }
        break;
    }
    // Now scan an optional `::`-separated path ending in `IDENT` followed immediately by `!`.
    let mut saw_ident = false;
    while i < n {
        let k = lexed.kind(i);
        if k.is_trivia() {
            i += 1;
            continue;
        }
        match k {
            SyntaxKind::IDENT
            | SyntaxKind::CRATE_KW
            | SyntaxKind::SUPER_KW
            | SyntaxKind::SELF_KW => {
                saw_ident = true;
                i += 1;
            }
            SyntaxKind::COLON2 => {
                i += 1;
            }
            SyntaxKind::BANG => {
                return saw_ident;
            }
            _ => return false,
        }
    }
    false
}

/// Returns `true` if `byte_off` sits immediately inside a non-evaluating built-in/template macro
/// (`stringify!`, `concat!`, `cfg!`, `env!`, `option_env!`, `include!`, `quote!`, `quote_spanned!`).
pub(super) fn macro_tt_is_non_evaluating(src: &str, byte_off: usize) -> bool {
    let Some(pre) = src.get(..byte_off) else {
        return false;
    };
    let bytes = pre.as_bytes();
    let mut paren_d = 0i32;
    let mut brack_d = 0i32;
    let mut brace_d = 0i32;
    let mut i = bytes.len();
    while i > 0 {
        i -= 1;
        match bytes[i] {
            b')' => paren_d += 1,
            b']' => brack_d += 1,
            b'}' => brace_d += 1,
            b'(' => {
                if paren_d == 0 {
                    if let Some(name) = macro_name_before_open_delim(pre, i) {
                        return is_non_eval_macro_name(name);
                    }
                } else {
                    paren_d -= 1;
                }
            }
            b'[' => {
                if brack_d == 0 {
                    if let Some(name) = macro_name_before_open_delim(pre, i) {
                        return is_non_eval_macro_name(name);
                    }
                } else {
                    brack_d -= 1;
                }
            }
            b'{' => {
                if brace_d == 0 {
                    if let Some(name) = macro_name_before_open_delim(pre, i) {
                        return is_non_eval_macro_name(name);
                    }
                    // Stopped at enclosing block `{` without hitting a macro call.
                    break;
                } else {
                    brace_d -= 1;
                }
            }
            _ => {}
        }
    }
    false
}

fn macro_name_before_open_delim(pre: &str, delim_pos: usize) -> Option<&str> {
    let before = pre[..delim_pos].trim_end();
    let before_bang = before.strip_suffix('!')?.trim_end();
    let start = before_bang
        .rfind(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .map_or(0, |k| k + 1);
    let name = &before_bang[start..];
    if name.is_empty() { None } else { Some(name) }
}

fn is_non_eval_macro_name(name: &str) -> bool {
    matches!(
        name,
        "stringify"
            | "concat"
            | "cfg"
            | "env"
            | "option_env"
            | "include"
            | "include_str"
            | "include_bytes"
            | "quote"
            | "quote_spanned"
    )
}

/// Fast O(N) pre-filter for `CTX_MACRO`-recovered bodies on `Field`/`Const`/`Static`/`Variant`:
/// returns `true` iff `body` contains at least one whole-word occurrence of `ident` that is NOT
/// immediately invoked as a macro (`ident!(...)` / `ident![...]` / `ident!{...}`).
/// Preserves `x.field != y` (where `!` is followed by `=`) and `debug!(x.field)` while skipping
/// unrelated macro invocations like `format!(...)` when searching for a field named `format`.
pub(super) fn body_has_non_macro_call_ident(body: &str, ident: &str) -> bool {
    if ident.is_empty() {
        return false;
    }
    let bytes = body.as_bytes();
    let mut from = 0usize;
    while from <= body.len() {
        let Some(pos) = body[from..].find(ident) else {
            return false;
        };
        let abs = from + pos;
        let end = abs + ident.len();
        let left_ok = body[..abs]
            .chars()
            .next_back()
            .is_none_or(|c| !rsym_parser::is_ident_continue(c));
        let right_ok = body[end..]
            .chars()
            .next()
            .is_none_or(|c| !rsym_parser::is_ident_continue(c));
        if left_ok && right_ok {
            let mut j = end;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            let is_macro_bang = bytes.get(j) == Some(&b'!') && bytes.get(j + 1) != Some(&b'=');
            if !is_macro_bang {
                return true;
            }
        }
        let step = body[abs..].chars().next().map_or(1, char::len_utf8);
        from = abs + step;
    }
    false
}
