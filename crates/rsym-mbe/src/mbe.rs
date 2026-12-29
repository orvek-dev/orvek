//! Zero-Salsa declarative `macro_rules!` parser, matcher, transcriber, and built-in
//! item-macro expanders (`cfg_if!`, `bitflags!`, `rustc_crates!`).

use rustc_hash::FxHashMap;

use crate::tt::{
    DelimiterKind, Leaf, Punct, Spacing, Subtree, TokenTree, parse_tt, tokens_to_source,
    tt_to_source,
};

const MAX_EXPANSION_DEPTH: usize = 8;
const MAX_TOTAL_EXPANSIONS: usize = 32;
const MAX_MATCH_STEPS: usize = 16_000;
const MAX_EXPANDED_TOKENS: usize = 65_536;
const MAX_INPUT_BYTES: usize = 128 * 1024;
pub(crate) const MAX_OUTPUT_BYTES: usize = 512 * 1024;

/// Supported Rust `macro_rules!` fragment specifiers.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum FragSpec {
    Ident,
    Ty,
    Path,
    Expr,
    Stmt,
    Pat,
    Item,
    Block,
    Meta,
    Literal,
    Lifetime,
    Vis,
    Tt,
}

impl FragSpec {
    fn parse(s: &str) -> Option<Self> {
        match s {
            "ident" => Some(Self::Ident),
            "ty" => Some(Self::Ty),
            "path" => Some(Self::Path),
            "expr" | "expr_2021" => Some(Self::Expr),
            "stmt" => Some(Self::Stmt),
            "pat" | "pat_param" => Some(Self::Pat),
            "item" => Some(Self::Item),
            "block" => Some(Self::Block),
            "meta" => Some(Self::Meta),
            "literal" => Some(Self::Literal),
            "lifetime" => Some(Self::Lifetime),
            "vis" => Some(Self::Vis),
            "tt" => Some(Self::Tt),
            _ => None,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum RepeatKind {
    ZeroOrMore, // *
    OneOrMore,  // +
    ZeroOrOne,  // ?
}

#[derive(Clone, Debug)]
enum PatNode {
    MetaVar {
        name: String,
        kind: FragSpec,
    },
    LiteralToken(TokenTree),
    Group {
        delimiter: DelimiterKind,
        items: Vec<PatNode>,
    },
    Repeat {
        items: Vec<PatNode>,
        sep: Vec<TokenTree>,
        kind: RepeatKind,
    },
}

#[derive(Clone, Debug)]
enum TmplNode {
    MetaVar(String),
    CrateKw,
    LiteralToken(TokenTree),
    Group {
        delimiter: DelimiterKind,
        items: Vec<TmplNode>,
    },
    Repeat {
        items: Vec<TmplNode>,
        sep: Vec<TokenTree>,
    },
}

#[derive(Clone, Debug)]
pub struct MacroRule {
    pattern: Vec<PatNode>,
    template: Vec<TmplNode>,
}

/// Compiled declarative `macro_rules!` definition (ephemeral, zero Salsa).
#[derive(Clone, Debug)]
pub struct MacroDef {
    pub name: String,
    /// Defining crate extern name for `$crate` replacement (`"crate"` when same crate).
    pub crate_path: String,
    pub is_exported: bool,
    /// Optional defining file index within the crate so same-name `macro_rules!` in sibling
    /// modules (e.g. `serde_core/src/ser/mod.rs` vs `serde_core/src/de/mod.rs` both defining
    /// `declare_error_trait!`) resolve to the caller's own file first!
    pub source_file_idx: Option<u16>,
    pub rules: Vec<MacroRule>,
}

impl MacroDef {
    /// Parse a full `macro_rules! foo { (...) => { ... }; }` item or its `{ ... }` body.
    pub fn parse(name: String, src: &str, crate_path: String, is_exported: bool) -> Option<Self> {
        let st = parse_tt(src);
        // Locate the outer macro body subtree (`{ ... }`, `( ... )`, or `[ ... ]`).
        let body = if st.tokens.len() == 1
            && let Some(sub) = st.tokens[0].as_subtree()
        {
            sub
        } else {
            // Skip `macro_rules ! name` prefix to reach the body subtree.
            st.tokens.iter().rev().find_map(TokenTree::as_subtree)?
        };

        let rules = parse_rules(&body.tokens);
        if rules.is_empty() {
            return None;
        }
        Some(Self {
            name,
            crate_path,
            is_exported,
            source_file_idx: None,
            rules,
        })
    }

    /// Tag this macro definition with its defining file index within its crate.
    #[inline]
    pub fn with_source_file(mut self, file_idx: u16) -> Self {
        self.source_file_idx = Some(file_idx);
        self
    }

    /// Expand a single invocation given raw argument source (inside the outer `(...)` / `{...}` / `[...]`).
    pub fn expand_str(&self, args_src: &str) -> Option<String> {
        if args_src.len() > MAX_INPUT_BYTES {
            return None;
        }
        let st = parse_tt(args_src);
        let tokens = if st.tokens.len() == 1
            && let Some(sub) = st.tokens[0].as_subtree()
        {
            &sub.tokens
        } else {
            &st.tokens
        };
        let out = self.expand_tokens(tokens)?;
        let rendered = tokens_to_source(&out);
        if rendered.len() > MAX_OUTPUT_BYTES {
            None
        } else {
            Some(rendered)
        }
    }

    /// Expand a single invocation given its inner `TokenTree` slice.
    pub fn expand_tokens(&self, input: &[TokenTree]) -> Option<Vec<TokenTree>> {
        for rule in &self.rules {
            let mut steps = 0usize;
            if let Some(bindings) = match_pattern(&rule.pattern, input, &mut steps) {
                let mut out = Vec::new();
                if transcribe(&rule.template, &bindings, &self.crate_path, &mut out) {
                    return Some(out);
                }
            }
        }
        None
    }
}

/// Ephemeral registry of declarative `macro_rules!` definitions for one crate indexing pass.
#[derive(Default, Clone, Debug)]
pub struct MacroRegistry {
    macros: FxHashMap<String, Vec<MacroDef>>,
}

impl MacroRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, def: MacroDef) {
        self.macros.entry(def.name.clone()).or_default().push(def);
    }

    /// Register a `use orig as alias;` re-export alias, resolving `target` against `self` first
    /// and then optional `fallback` (e.g. sibling workspace `#[macro_export]` macros like
    /// `use axum_core::__define_rejection as define_rejection;`).
    pub fn insert_alias_with_fallback(
        &mut self,
        alias: String,
        target: &str,
        fallback: Option<&MacroRegistry>,
    ) -> bool {
        if alias.is_empty() || alias == target || self.macros.contains_key(&alias) {
            return false;
        }
        if let Some(defs) = self
            .macros
            .get(target)
            .or_else(|| fallback.and_then(|fb| fb.macros.get(target)))
            .cloned()
        {
            self.macros.insert(alias, defs);
            return true;
        }
        false
    }

    pub fn is_empty(&self) -> bool {
        self.macros.is_empty()
    }

    pub fn len(&self) -> usize {
        self.macros.len()
    }

    pub fn get(&self, name: &str) -> Option<&[MacroDef]> {
        self.macros.get(name).map(Vec::as_slice)
    }

    /// Expand an item-level macro invocation (`path!(args)` / `path!{args}`), recursively
    /// expanding nested item-level macro calls up to `MAX_EXPANSION_DEPTH` and `MAX_TOTAL_EXPANSIONS`.
    pub fn expand_invocation(&self, macro_path: &str, args_src: &str) -> Option<String> {
        self.expand_invocation_with_fallback(None, macro_path, args_src)
    }

    /// Like [`Self::expand_invocation`], checking `self` (crate-local macros in reverse definition
    /// order) first and falling back to an immutable shared `fallback` registry (e.g. workspace
    /// `#[macro_export]` macros) without cloning the fallback table per crate.
    pub fn expand_invocation_with_fallback(
        &self,
        fallback: Option<&MacroRegistry>,
        macro_path: &str,
        args_src: &str,
    ) -> Option<String> {
        self.expand_invocation_in_file(fallback, None, macro_path, args_src)
    }

    /// Like [`Self::expand_invocation_with_fallback`], preferring `macro_rules!` definitions from
    /// `caller_file_idx` before falling back to other files in the same crate so identically named
    /// private macros in sibling modules never shadow each other.
    pub fn expand_invocation_in_file(
        &self,
        fallback: Option<&MacroRegistry>,
        caller_file_idx: Option<u16>,
        macro_path: &str,
        args_src: &str,
    ) -> Option<String> {
        if args_src.len() > MAX_INPUT_BYTES {
            return None;
        }
        let out = self.expand_once_in_file(fallback, caller_file_idx, macro_path, args_src)?;
        let mut budget = MAX_TOTAL_EXPANSIONS;
        Some(self.expand_nested_items_with_fallback(
            fallback,
            caller_file_idx,
            &out,
            1,
            &mut budget,
        ))
    }

    /// Perform a single-level expansion preferring `macro_rules!` defined in `caller_file_idx`.
    pub fn expand_once_in_file(
        &self,
        fallback: Option<&MacroRegistry>,
        caller_file_idx: Option<u16>,
        macro_path: &str,
        args_src: &str,
    ) -> Option<String> {
        if args_src.len() > MAX_INPUT_BYTES {
            return None;
        }
        let short_name = macro_path.rsplit("::").next().unwrap_or(macro_path).trim();

        // Special superset-preserving built-in `cfg_if!` & `cfg_select!` so `.ridx` keeps ALL `#[cfg]` branches!
        if short_name == "cfg_if" {
            return expand_cfg_if(args_src);
        }
        if short_name == "cfg_select" {
            return expand_cfg_select(args_src);
        }
        // Built-in `pin_project_lite::pin_project!` expander: `pin-project-lite`'s own
        // `macro_rules! pin_project!` delegates through a 30+ deep TT-muncher
        // (`__pin_project_internal!`) that exceeds bounded MBE depth. Run our exact
        // struct/enum + projected-type synthesizer directly whenever the body declares an item.
        if short_name == "pin_project"
            && let Some(expanded) = crate::pin_project::expand_pin_project(args_src)
        {
            return Some(expanded);
        }
        // Built-in `tokio::task_local!` & `synstructure::decl_derive!` expanders:
        // `tokio::task_local!` delegates to `#[doc(hidden)] __task_local_inner!`, and
        // `synstructure::decl_derive!` delegates through external helper macros. Run our
        // exact item synthesizers directly whenever the invocation syntax matches strictly.
        if short_name == "task_local"
            && let Some(expanded) = expand_task_local(args_src)
        {
            return Some(expanded);
        }
        if short_name == "decl_derive"
            && let Some(expanded) = expand_decl_derive(args_src)
        {
            return Some(expanded);
        }

        // Direct crate-local `macro_rules!` definitions first (preferring the caller's own file
        // before sibling modules, shadowing workspace exports).
        if let Some(defs) = self.macros.get(short_name) {
            if let Some(cfid) = caller_file_idx {
                for def in defs.iter().rev() {
                    if def.source_file_idx == Some(cfid)
                        && let Some(expanded) = def.expand_str(args_src)
                    {
                        return Some(expanded);
                    }
                }
            }
            for def in defs.iter().rev() {
                if caller_file_idx.is_some() && def.source_file_idx == caller_file_idx {
                    continue;
                }
                if let Some(expanded) = def.expand_str(args_src) {
                    return Some(expanded);
                }
            }
        }

        // Shared workspace & cached direct-dependency `#[macro_export]` definitions second
        // (borrowed without cloning; prefer matching crate qualifier when path is `crate_name::mac!`).
        if let Some(fb) = fallback
            && let Some(defs) = fb.macros.get(short_name)
        {
            let qual_crate = macro_path
                .trim()
                .strip_prefix("::")
                .unwrap_or(macro_path.trim())
                .split("::")
                .next()
                .filter(|first| *first != short_name);
            if let Some(qc) = qual_crate {
                let mut matched_crate = false;
                for def in defs.iter().rev() {
                    if def.crate_path == qc {
                        matched_crate = true;
                        if let Some(expanded) = def.expand_str(args_src) {
                            return Some(expanded);
                        }
                    }
                }
                if matched_crate {
                    return None;
                }
            }
            for def in defs.iter().rev() {
                if let Some(expanded) = def.expand_str(args_src) {
                    return Some(expanded);
                }
            }
        }

        // Ecosystem built-in item-macro fallbacks (when external macro definition isn't in this crate).
        match short_name {
            "bitflags" => expand_bitflags(args_src),
            "rustc_crates" => expand_rustc_crates(args_src),
            "pin_project" => crate::pin_project::expand_pin_project(args_src),
            "thread_local" => expand_thread_local(args_src),
            "task_local" => expand_task_local(args_src),
            "decl_derive" => expand_decl_derive(args_src),
            _ => None,
        }
    }

    /// Recursively expand top-level macro calls inside an already-expanded item snippet.
    fn expand_nested_items_with_fallback(
        &self,
        fallback: Option<&MacroRegistry>,
        caller_file_idx: Option<u16>,
        src: &str,
        depth: usize,
        budget: &mut usize,
    ) -> String {
        if depth >= MAX_EXPANSION_DEPTH
            || *budget == 0
            || src.len() > MAX_OUTPUT_BYTES
            || !src.contains('!')
        {
            return src.to_owned();
        }
        let st = parse_tt(src);
        let mut out_tokens: Vec<TokenTree> = Vec::with_capacity(st.tokens.len());
        let mut changed = false;
        let mut i = 0;
        let toks = &st.tokens;

        while i < toks.len() {
            // Capture consecutive outer `#[cfg(...)]` attributes immediately preceding a nested
            // item-macro call so that expanding a multi-item macro (e.g. `core::sync::atomic`'s
            // `#[cfg(target_pointer_width = "...")] atomic_int! { ... }`) preserves the `#[cfg]`
            // guard on every expanded top-level item rather than only the first item.
            let mut attr_end = i;
            let mut leading_cfgs: Vec<(&TokenTree, &TokenTree)> = Vec::new();
            while attr_end + 1 < toks.len()
                && toks[attr_end].is_punct('#')
                && toks[attr_end + 1].as_subtree().is_some_and(|s| {
                    s.delimiter == DelimiterKind::Bracket
                        && s.tokens.first().is_some_and(|t| t.is_ident("cfg"))
                })
            {
                leading_cfgs.push((&toks[attr_end], &toks[attr_end + 1]));
                attr_end += 2;
            }

            if *budget > 0
                && let Some((path, arg_sub, next_i)) = try_parse_macro_call(toks, attr_end)
            {
                let short = path.rsplit("::").next().unwrap_or(&path);
                if !is_non_item_builtin_macro(short) {
                    let inner_src = tokens_to_source(&arg_sub.tokens);
                    if let Some(expanded) =
                        self.expand_once_in_file(fallback, caller_file_idx, &path, &inner_src)
                    {
                        *budget = budget.saturating_sub(1);
                        let sub_expanded = self.expand_nested_items_with_fallback(
                            fallback,
                            caller_file_idx,
                            &expanded,
                            depth + 1,
                            budget,
                        );
                        let sub_toks = parse_tt(&sub_expanded).tokens;
                        if leading_cfgs.is_empty() {
                            out_tokens.extend(sub_toks);
                        } else {
                            let items = split_top_level_items(&sub_toks);
                            if items.is_empty() {
                                for &(pound, bracket) in &leading_cfgs {
                                    out_tokens.push(pound.clone());
                                    out_tokens.push(bracket.clone());
                                }
                                out_tokens.extend(sub_toks);
                            } else {
                                for item_toks in items {
                                    for &(pound, bracket) in &leading_cfgs {
                                        out_tokens.push(pound.clone());
                                        out_tokens.push(bracket.clone());
                                    }
                                    out_tokens.extend(item_toks.iter().cloned());
                                }
                            }
                        }
                        changed = true;
                        i = next_i;
                        continue;
                    }
                }
            }
            out_tokens.push(toks[i].clone());
            i += 1;
        }

        if changed {
            let rendered = tokens_to_source(&out_tokens);
            if rendered.len() > MAX_OUTPUT_BYTES {
                src.to_owned()
            } else {
                rendered
            }
        } else {
            src.to_owned()
        }
    }
}

fn is_non_item_builtin_macro(short: &str) -> bool {
    matches!(
        short,
        "macro_rules"
            | "include"
            | "include_str"
            | "include_bytes"
            | "stringify"
            | "concat"
            | "env"
            | "option_env"
            | "cfg"
            | "file"
            | "line"
            | "column"
            | "module_path"
            | "format"
            | "format_args"
            | "println"
            | "eprintln"
            | "print"
            | "eprint"
            | "write"
            | "writeln"
            | "vec"
            | "panic"
            | "todo"
            | "unimplemented"
            | "unreachable"
            | "assert"
            | "assert_eq"
            | "assert_ne"
            | "debug_assert"
            | "debug_assert_eq"
            | "debug_assert_ne"
            | "matches"
            | "compile_error"
    )
}

fn try_parse_macro_call(toks: &[TokenTree], start: usize) -> Option<(String, &Subtree, usize)> {
    let mut i = start;
    // Skip optional leading `::`
    if i + 1 < toks.len() && toks[i].is_punct(':') && toks[i + 1].is_punct(':') {
        i += 2;
    }
    let mut path = String::new();
    let first = toks.get(i)?.as_ident()?;
    // Don't confuse keywords like `pub`, `fn`, `struct`, `impl`, `macro_rules`, `use`, `mod`, `type`
    if matches!(
        first.text.as_str(),
        "pub"
            | "fn"
            | "struct"
            | "enum"
            | "union"
            | "trait"
            | "impl"
            | "use"
            | "mod"
            | "type"
            | "const"
            | "static"
            | "extern"
            | "macro_rules"
            | "unsafe"
            | "async"
    ) {
        return None;
    }
    path.push_str(&first.text);
    i += 1;

    while i + 2 < toks.len() && toks[i].is_punct(':') && toks[i + 1].is_punct(':') {
        if let Some(seg) = toks[i + 2].as_ident() {
            path.push_str("::");
            path.push_str(&seg.text);
            i += 3;
        } else {
            break;
        }
    }

    if !toks.get(i)?.is_punct('!') {
        return None;
    }
    i += 1;
    let arg_sub = toks.get(i)?.as_subtree()?;
    i += 1;
    // Skip optional trailing `;` after `mac!(...)` or `mac![...]`
    if toks.get(i).is_some_and(|t| t.is_punct(';')) {
        i += 1;
    }
    Some((path, arg_sub, i))
}

// ============================================================================
// Rule Parsing
// ============================================================================

fn parse_rules(tokens: &[TokenTree]) -> Vec<MacroRule> {
    let mut rules = Vec::new();
    let mut i = 0;
    while i < tokens.len() {
        let Some(lhs_sub) = tokens[i].as_subtree() else {
            i += 1;
            continue;
        };
        i += 1;
        // Expect `=>`
        if i + 1 >= tokens.len() || !tokens[i].is_punct('=') || !tokens[i + 1].is_punct('>') {
            continue;
        }
        i += 2;
        let Some(rhs_sub) = tokens.get(i).and_then(TokenTree::as_subtree) else {
            break;
        };
        i += 1;
        if tokens.get(i).is_some_and(|t| t.is_punct(';')) {
            i += 1;
        }
        let pattern = compile_pattern(&lhs_sub.tokens);
        let template = compile_template(&rhs_sub.tokens);
        rules.push(MacroRule { pattern, template });
    }
    rules
}

fn compile_pattern(tokens: &[TokenTree]) -> Vec<PatNode> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < tokens.len() {
        if tokens[i].is_punct('$') {
            // Repetition: `$( ... ) sep? (*|+|?)`
            if let Some(sub) = tokens.get(i + 1).and_then(TokenTree::as_subtree)
                && sub.delimiter == DelimiterKind::Parenthesis
            {
                let inner = compile_pattern(&sub.tokens);
                if let Some((sep, kind, next)) = parse_repeat_sep_and_kind(tokens, i + 2) {
                    out.push(PatNode::Repeat {
                        items: inner,
                        sep,
                        kind,
                    });
                    i = next;
                    continue;
                }
                out.push(PatNode::LiteralToken(tokens[i].clone()));
                i += 1;
                continue;
            }
            // Metavariable: `$name:spec`
            if let Some(name_id) = tokens.get(i + 1).and_then(TokenTree::as_ident)
                && tokens.get(i + 2).is_some_and(|t| t.is_punct(':'))
                && let Some(spec_id) = tokens.get(i + 3).and_then(TokenTree::as_ident)
                && let Some(spec) = FragSpec::parse(&spec_id.text)
            {
                out.push(PatNode::MetaVar {
                    name: name_id.text.clone(),
                    kind: spec,
                });
                i += 4;
                continue;
            }
        }
        match &tokens[i] {
            TokenTree::Subtree(sub) => {
                out.push(PatNode::Group {
                    delimiter: sub.delimiter,
                    items: compile_pattern(&sub.tokens),
                });
            }
            other => out.push(PatNode::LiteralToken(other.clone())),
        }
        i += 1;
    }
    out
}

fn compile_template(tokens: &[TokenTree]) -> Vec<TmplNode> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < tokens.len() {
        if tokens[i].is_punct('$') {
            // Repetition: `$( ... ) sep? (*|+|?)`
            if let Some(sub) = tokens.get(i + 1).and_then(TokenTree::as_subtree)
                && sub.delimiter == DelimiterKind::Parenthesis
            {
                let inner = compile_template(&sub.tokens);
                if let Some((sep, _kind, next)) = parse_repeat_sep_and_kind(tokens, i + 2) {
                    out.push(TmplNode::Repeat { items: inner, sep });
                    i = next;
                    continue;
                }
            }
            // `$crate`
            if tokens.get(i + 1).is_some_and(|t| t.is_ident("crate")) {
                out.push(TmplNode::CrateKw);
                i += 2;
                continue;
            }
            // `$var`
            if let Some(id) = tokens.get(i + 1).and_then(TokenTree::as_ident) {
                out.push(TmplNode::MetaVar(id.text.clone()));
                i += 2;
                continue;
            }
        }
        match &tokens[i] {
            TokenTree::Subtree(sub) => {
                out.push(TmplNode::Group {
                    delimiter: sub.delimiter,
                    items: compile_template(&sub.tokens),
                });
            }
            other => out.push(TmplNode::LiteralToken(other.clone())),
        }
        i += 1;
    }
    out
}

fn as_repeat_kind(tt: &TokenTree) -> Option<RepeatKind> {
    match tt {
        TokenTree::Leaf(Leaf::Punct(Punct { char: '*', .. })) => Some(RepeatKind::ZeroOrMore),
        TokenTree::Leaf(Leaf::Punct(Punct { char: '+', .. })) => Some(RepeatKind::OneOrMore),
        TokenTree::Leaf(Leaf::Punct(Punct { char: '?', .. })) => Some(RepeatKind::ZeroOrOne),
        _ => None,
    }
}

#[inline]
fn as_punct(tt: &TokenTree) -> Option<&Punct> {
    match tt {
        TokenTree::Leaf(Leaf::Punct(p)) => Some(p),
        _ => None,
    }
}

fn normalize_sep_spacing(mut sep: Vec<TokenTree>) -> Vec<TokenTree> {
    if let Some(TokenTree::Leaf(Leaf::Punct(p))) = sep.last_mut() {
        // In `$(...)::+`, the trailing `:` was lexed as `Spacing::Joint` with `+`.
        // Reset the final punct token of the separator to `Spacing::Alone` so transcription
        // renders `a::b`, `a -> b`, `a => b`, `a..=b` cleanly without gluing onto following tokens.
        p.spacing = Spacing::Alone;
    }
    sep
}

/// Parse an optional Rust `MacroRepSep` (including 2- and 3-character joint punctuation tokens
/// such as `::`, `->`, `=>`, `..`, `..=`, `&&`, `||`) followed by `*`, `+`, or `?`.
fn parse_repeat_sep_and_kind(
    tokens: &[TokenTree],
    start: usize,
) -> Option<(Vec<TokenTree>, RepeatKind, usize)> {
    // 1. No separator: `$( ... )*`, `$( ... )+`, `$( ... )?`
    if let Some(rk) = tokens.get(start).and_then(as_repeat_kind) {
        return Some((Vec::new(), rk, start + 1));
    }
    // 2. 3-char joint punctuation separator (`..=`, `...`, `<<=`, `>>=`)
    if start + 3 < tokens.len()
        && let (Some(p0), Some(p1), Some(p2), Some(rk)) = (
            as_punct(&tokens[start]),
            as_punct(&tokens[start + 1]),
            as_punct(&tokens[start + 2]),
            as_repeat_kind(&tokens[start + 3]),
        )
        && p0.spacing == Spacing::Joint
        && p1.spacing == Spacing::Joint
        && matches!(
            (p0.char, p1.char, p2.char),
            ('.', '.', '=') | ('.', '.', '.') | ('<', '<', '=') | ('>', '>', '=')
        )
    {
        return Some((
            normalize_sep_spacing(tokens[start..start + 3].to_vec()),
            rk,
            start + 4,
        ));
    }
    // 3. 2-char joint punctuation separator (`::`, `->`, `=>`, `..`, `&&`, `||`, etc.)
    if start + 2 < tokens.len()
        && let (Some(p0), Some(p1), Some(rk)) = (
            as_punct(&tokens[start]),
            as_punct(&tokens[start + 1]),
            as_repeat_kind(&tokens[start + 2]),
        )
        && p0.spacing == Spacing::Joint
        && matches!(
            (p0.char, p1.char),
            (':', ':')
                | ('-', '>')
                | ('=', '>')
                | ('.', '.')
                | ('&', '&')
                | ('|', '|')
                | ('=', '=')
                | ('!', '=')
                | ('<', '=')
                | ('>', '=')
                | ('<', '<')
                | ('>', '>')
                | ('+', '=')
                | ('-', '=')
                | ('*', '=')
                | ('/', '=')
                | ('%', '=')
                | ('&', '=')
                | ('|', '=')
                | ('^', '=')
        )
    {
        return Some((
            normalize_sep_spacing(tokens[start..start + 2].to_vec()),
            rk,
            start + 3,
        ));
    }
    // 4. Single-token separator (`,`, `;`, `+`, ident, etc.)
    if let (Some(s), Some(rk)) = (
        tokens.get(start),
        tokens.get(start + 1).and_then(as_repeat_kind),
    ) {
        return Some((normalize_sep_spacing(vec![s.clone()]), rk, start + 2));
    }
    None
}

// ============================================================================
// Pattern Matching Engine (with backtracking & nested repetitions)
// ============================================================================

#[derive(Clone, Debug)]
enum Binding {
    Fragment(Vec<TokenTree>),
    Nested(Vec<Binding>),
}

type Bindings = FxHashMap<String, Binding>;

fn match_pattern(pattern: &[PatNode], input: &[TokenTree], steps: &mut usize) -> Option<Bindings> {
    let mut bindings = Bindings::default();
    let end_pos = match_seq(pattern, 0, input, 0, true, &mut bindings, steps)?;
    if end_pos == input.len() {
        Some(bindings)
    } else {
        None
    }
}

fn match_seq(
    pat: &[PatNode],
    pi: usize,
    inp: &[TokenTree],
    ii: usize,
    must_consume_all: bool,
    bindings: &mut Bindings,
    steps: &mut usize,
) -> Option<usize> {
    *steps += 1;
    if *steps > MAX_MATCH_STEPS {
        return None;
    }
    if pi == pat.len() {
        return if !must_consume_all || ii == inp.len() {
            Some(ii)
        } else {
            None
        };
    }

    match &pat[pi] {
        PatNode::LiteralToken(expected) => {
            let actual = inp.get(ii)?;
            if tokens_match(expected, actual) {
                match_seq(pat, pi + 1, inp, ii + 1, must_consume_all, bindings, steps)
            } else {
                None
            }
        }
        PatNode::Group { delimiter, items } => {
            let actual = inp.get(ii)?.as_subtree()?;
            if actual.delimiter != *delimiter {
                return None;
            }
            let saved = bindings.clone();
            if let Some(sub_end) = match_seq(items, 0, &actual.tokens, 0, true, bindings, steps)
                && sub_end == actual.tokens.len()
                && let Some(final_pos) =
                    match_seq(pat, pi + 1, inp, ii + 1, must_consume_all, bindings, steps)
            {
                return Some(final_pos);
            }
            *bindings = saved;
            None
        }
        PatNode::MetaVar { name, kind } => {
            let next_pat = pat.get(pi + 1);
            let candidates = match_fragment(*kind, inp, ii, next_pat);
            for end in candidates {
                let saved = bindings.clone();
                let frag = inp[ii..end].to_vec();
                bindings.insert(name.clone(), Binding::Fragment(frag));
                if let Some(final_pos) =
                    match_seq(pat, pi + 1, inp, end, must_consume_all, bindings, steps)
                {
                    return Some(final_pos);
                }
                *bindings = saved;
            }
            None
        }
        PatNode::Repeat { items, sep, kind } => match_repeat(
            pat,
            pi,
            items,
            sep,
            *kind,
            inp,
            ii,
            must_consume_all,
            bindings,
            steps,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn match_repeat(
    pat: &[PatNode],
    pi: usize,
    items: &[PatNode],
    sep: &[TokenTree],
    kind: RepeatKind,
    inp: &[TokenTree],
    ii: usize,
    must_consume_all: bool,
    bindings: &mut Bindings,
    steps: &mut usize,
) -> Option<usize> {
    // Collect metavariable names declared inside `items` so 0-iteration repetitions still bind empty `Nested([])`.
    let mut inner_vars = Vec::new();
    collect_pat_vars(items, &mut inner_vars);

    // O(N) memory: track end positions and one flat `collected` vector instead of cloning `collected` per step!
    let mut positions: Vec<usize> = vec![ii];
    let mut collected: Vec<Bindings> = Vec::new();

    let max_iters = match kind {
        RepeatKind::ZeroOrOne => 1,
        RepeatKind::ZeroOrMore | RepeatKind::OneOrMore => inp.len().saturating_sub(ii) + 1,
    };

    let mut cur_pos = ii;

    for iter_idx in 0..max_iters {
        if *steps > MAX_MATCH_STEPS {
            return None;
        }
        let mut next_start = cur_pos;
        if iter_idx > 0 && !sep.is_empty() {
            if next_start + sep.len() <= inp.len()
                && sep
                    .iter()
                    .zip(&inp[next_start..next_start + sep.len()])
                    .all(|(expected, actual)| tokens_match(expected, actual))
            {
                next_start += sep.len();
            } else {
                break;
            }
        }
        if next_start >= inp.len() {
            break;
        }
        let mut iter_bindings = Bindings::default();
        let Some(after_iter) =
            match_seq(items, 0, inp, next_start, false, &mut iter_bindings, steps)
        else {
            break;
        };
        // Prevent infinite loop on zero-width repetition matches (e.g. `$( $v:vis )*`).
        if after_iter == cur_pos {
            break;
        }
        cur_pos = after_iter;
        collected.push(iter_bindings);
        positions.push(cur_pos);
    }

    let min_iters = match kind {
        RepeatKind::OneOrMore => 1,
        RepeatKind::ZeroOrMore | RepeatKind::ZeroOrOne => 0,
    };

    // Fast path: ONLY when this repetition is the final node of a whole-input / group match,
    // only the longest match can consume all input! Nested tail repetitions (`$(+ $($p:ident)::+)*`)
    // match a prefix of `inp` and must NOT require `pos == inp.len()`.
    let is_tail = must_consume_all && pi + 1 == pat.len();
    let max_k = collected.len();
    let low_k = if is_tail { max_k } else { min_iters };

    for k in (low_k..=max_k).rev() {
        if k < min_iters {
            continue;
        }
        let pos = positions[k];
        if is_tail && pos != inp.len() {
            continue;
        }
        let saved = bindings.clone();
        for var in &inner_vars {
            let mut list = Vec::with_capacity(k);
            for ib in &collected[..k] {
                if let Some(b) = ib.get(var) {
                    list.push(b.clone());
                } else {
                    list.push(Binding::Fragment(Vec::new()));
                }
            }
            bindings.insert(var.clone(), Binding::Nested(list));
        }
        if let Some(final_pos) = match_seq(pat, pi + 1, inp, pos, must_consume_all, bindings, steps)
        {
            return Some(final_pos);
        }
        *bindings = saved;
    }

    None
}

fn collect_pat_vars(items: &[PatNode], out: &mut Vec<String>) {
    for node in items {
        match node {
            PatNode::MetaVar { name, .. } => {
                if !out.contains(name) {
                    out.push(name.clone());
                }
            }
            PatNode::Group { items, .. } | PatNode::Repeat { items, .. } => {
                collect_pat_vars(items, out);
            }
            PatNode::LiteralToken(_) => {}
        }
    }
}

fn tokens_match(expected: &TokenTree, actual: &TokenTree) -> bool {
    match (expected, actual) {
        (TokenTree::Leaf(Leaf::Ident(a)), TokenTree::Leaf(Leaf::Ident(b))) => a.text == b.text,
        (TokenTree::Leaf(Leaf::Punct(a)), TokenTree::Leaf(Leaf::Punct(b))) => a.char == b.char,
        (TokenTree::Leaf(Leaf::Literal(a)), TokenTree::Leaf(Leaf::Literal(b))) => {
            a.text == b.text && a.kind == b.kind && a.suffix == b.suffix
        }
        _ => false,
    }
}

/// Match a fragment specifier starting at `inp[ii]`, returning candidate end indices
/// (ordered most-likely first for clean backtracking).
fn match_fragment(
    spec: FragSpec,
    inp: &[TokenTree],
    ii: usize,
    next_pat: Option<&PatNode>,
) -> Vec<usize> {
    match spec {
        FragSpec::Tt => {
            if ii < inp.len() {
                vec![ii + 1]
            } else {
                Vec::new()
            }
        }
        FragSpec::Ident => {
            if inp.get(ii).and_then(TokenTree::as_ident).is_some() {
                vec![ii + 1]
            } else {
                Vec::new()
            }
        }
        FragSpec::Literal => {
            if let Some(tt) = inp.get(ii) {
                if matches!(tt, TokenTree::Leaf(Leaf::Literal(_))) {
                    return vec![ii + 1];
                }
                // Handle negative numeric literal `-1`
                if tt.is_punct('-')
                    && matches!(inp.get(ii + 1), Some(TokenTree::Leaf(Leaf::Literal(_))))
                {
                    return vec![ii + 2];
                }
            }
            Vec::new()
        }
        FragSpec::Lifetime => {
            if inp.get(ii).is_some_and(|t| t.is_punct('\''))
                && inp.get(ii + 1).and_then(TokenTree::as_ident).is_some()
            {
                vec![ii + 2]
            } else {
                Vec::new()
            }
        }
        FragSpec::Block => {
            if let Some(sub) = inp.get(ii).and_then(TokenTree::as_subtree)
                && sub.delimiter == DelimiterKind::Brace
            {
                vec![ii + 1]
            } else {
                Vec::new()
            }
        }
        FragSpec::Vis => {
            // `pub`, `pub(...)`, or empty (private)
            if inp.get(ii).is_some_and(|t| t.is_ident("pub")) {
                if let Some(sub) = inp.get(ii + 1).and_then(TokenTree::as_subtree)
                    && sub.delimiter == DelimiterKind::Parenthesis
                {
                    return vec![ii + 2, ii + 1];
                }
                return vec![ii + 1];
            }
            vec![ii]
        }
        FragSpec::Meta => {
            // `foo`, `foo::bar`, `foo(...)`, `foo = ...`
            let mut j = ii;
            if inp.get(j).is_some_and(|t| t.is_punct(':'))
                && inp.get(j + 1).is_some_and(|t| t.is_punct(':'))
            {
                j += 2;
            }
            if inp.get(j).and_then(TokenTree::as_ident).is_none() {
                return Vec::new();
            }
            j += 1;
            while inp.get(j).is_some_and(|t| t.is_punct(':'))
                && inp.get(j + 1).is_some_and(|t| t.is_punct(':'))
                && inp.get(j + 2).and_then(TokenTree::as_ident).is_some()
            {
                j += 3;
            }
            if inp.get(j).and_then(TokenTree::as_subtree).is_some() {
                vec![j + 1]
            } else if inp.get(j).is_some_and(|t| t.is_punct('=')) {
                let end = scan_until_delimiter(inp, j + 1, next_pat);
                if end > j + 1 { vec![end] } else { Vec::new() }
            } else {
                vec![j]
            }
        }
        FragSpec::Path => {
            let mut j = ii;
            if inp.get(j).is_some_and(|t| t.is_punct(':'))
                && inp.get(j + 1).is_some_and(|t| t.is_punct(':'))
            {
                j += 2;
            }
            if inp.get(j).and_then(TokenTree::as_ident).is_none() {
                return Vec::new();
            }
            j += 1;
            loop {
                if inp.get(j).is_some_and(|t| t.is_punct(':'))
                    && inp.get(j + 1).is_some_and(|t| t.is_punct(':'))
                {
                    if inp.get(j + 2).and_then(TokenTree::as_ident).is_some() {
                        j += 3;
                        continue;
                    }
                    if inp.get(j + 2).is_some_and(|t| t.is_punct('<')) {
                        j = skip_balanced_angles(inp, j + 2);
                        continue;
                    }
                } else if inp.get(j).is_some_and(|t| t.is_punct('<')) {
                    j = skip_balanced_angles(inp, j);
                    continue;
                }
                break;
            }
            vec![j]
        }
        FragSpec::Ty => {
            if ii >= inp.len() {
                return Vec::new();
            }
            let end = scan_type_end(inp, ii, next_pat);
            if end > ii { vec![end] } else { Vec::new() }
        }
        FragSpec::Item => {
            if ii >= inp.len() {
                return Vec::new();
            }
            let end = scan_item_end(inp, ii);
            if end > ii { vec![end] } else { Vec::new() }
        }
        FragSpec::Expr | FragSpec::Pat | FragSpec::Stmt => {
            if ii >= inp.len() {
                return Vec::new();
            }
            let end = scan_until_delimiter(inp, ii, next_pat);
            if end > ii { vec![end] } else { Vec::new() }
        }
    }
}

fn skip_balanced_angles(inp: &[TokenTree], start: usize) -> usize {
    let mut i = start;
    let mut depth = 0i32;
    while i < inp.len() {
        if depth > 0
            && (inp[i].is_punct('-') || inp[i].is_punct('='))
            && inp.get(i + 1).is_some_and(|t| t.is_punct('>'))
        {
            // Skip `->` (fn pointer / `Fn(...) -> Ret`) and `=>` inside `<...>`.
            i += 2;
            continue;
        }
        if inp[i].is_punct('<') {
            depth += 1;
        } else if inp[i].is_punct('>') {
            depth -= 1;
            if depth <= 0 {
                return i + 1;
            }
        }
        i += 1;
    }
    i
}

fn scan_type_end(inp: &[TokenTree], start: usize, next_pat: Option<&PatNode>) -> usize {
    let mut i = start;
    let mut angle_depth = 0i32;
    let mut atom_complete = false;
    let mut expects_cont = false;
    let mut after_plus = false;
    let mut after_fn_kw = false;
    let mut after_for_kw = false;
    let mut in_hrtb_angles = false;
    let mut saw_extern = false;

    while i < inp.len() {
        if angle_depth == 0 {
            if i > start && matches_next_pat_boundary(inp, i, next_pat) {
                break;
            }
            // Standard Rust follow-set boundaries for `:ty`
            if i > start
                && (inp[i].is_punct(',')
                    || inp[i].is_punct(';')
                    || inp[i].is_punct('=')
                    || inp[i].is_ident("where")
                    || inp[i].is_ident("as")
                    || matches!(
                        inp[i].as_subtree(),
                        Some(Subtree {
                            delimiter: DelimiterKind::Brace,
                            ..
                        })
                    ))
            {
                // Keep `=` / `,` inside `<...>` (handled by angle_depth > 0), stop at depth 0.
                break;
            }
            if atom_complete && !expects_cont {
                let is_colon2 =
                    inp[i].is_punct(':') && inp.get(i + 1).is_some_and(|t| t.is_punct(':'));
                let is_arrow =
                    inp[i].is_punct('-') && inp.get(i + 1).is_some_and(|t| t.is_punct('>'));
                let is_fn_parens = matches!(
                    inp[i].as_subtree(),
                    Some(Subtree {
                        delimiter: DelimiterKind::Parenthesis,
                        ..
                    })
                ) && (after_fn_kw
                    || inp
                        .get(i.saturating_sub(1))
                        .and_then(TokenTree::as_ident)
                        .is_some());
                if !is_colon2
                    && !inp[i].is_punct('<')
                    && !inp[i].is_punct('+')
                    && !is_arrow
                    && !is_fn_parens
                {
                    break;
                }
            }
        }
        if angle_depth > 0
            && (inp[i].is_punct('-') || inp[i].is_punct('='))
            && inp.get(i + 1).is_some_and(|t| t.is_punct('>'))
        {
            // Do not let `->` in `MapErr<F, fn(E) -> BoxError>` or `Fn(A) -> B` close `<...>`!
            i += 2;
            continue;
        }
        if inp[i].is_punct('<') {
            if angle_depth == 0 && after_for_kw {
                in_hrtb_angles = true;
            }
            angle_depth += 1;
            expects_cont = false;
            after_plus = false;
            after_fn_kw = false;
            after_for_kw = false;
            saw_extern = false;
        } else if inp[i].is_punct('>') {
            if angle_depth == 0 {
                break;
            }
            angle_depth -= 1;
            if angle_depth == 0 {
                if in_hrtb_angles {
                    in_hrtb_angles = false;
                    expects_cont = true;
                    atom_complete = false;
                } else {
                    atom_complete = true;
                    expects_cont = false;
                }
            }
        } else if angle_depth == 0 {
            if inp[i].is_punct(':') && inp.get(i + 1).is_some_and(|t| t.is_punct(':')) {
                expects_cont = true;
                after_plus = false;
                after_fn_kw = false;
                after_for_kw = false;
                saw_extern = false;
                i += 2;
                continue;
            }
            if inp[i].is_punct('-') && inp.get(i + 1).is_some_and(|t| t.is_punct('>')) {
                expects_cont = true;
                atom_complete = false;
                after_plus = false;
                after_fn_kw = false;
                after_for_kw = false;
                saw_extern = false;
                i += 2;
                continue;
            }
            if inp[i].is_punct('\'') && inp.get(i + 1).and_then(TokenTree::as_ident).is_some() {
                if after_plus {
                    // Lifetime bound `T + 'static` completes the bound term.
                    atom_complete = true;
                    expects_cont = false;
                    after_plus = false;
                } else if !expects_cont {
                    atom_complete = true;
                }
                i += 2;
                continue;
            }
            if inp[i].is_punct('+') {
                expects_cont = true;
                after_plus = true;
                after_fn_kw = false;
                after_for_kw = false;
                saw_extern = false;
            } else if inp[i].is_punct('&') || inp[i].is_punct('*') || inp[i].is_punct('?') {
                expects_cont = true;
                after_plus = false;
                after_fn_kw = false;
                after_for_kw = false;
                saw_extern = false;
            } else if let Some(id) = inp[i].as_ident() {
                if !id.is_raw
                    && matches!(
                        id.text.as_str(),
                        "mut" | "const" | "dyn" | "impl" | "unsafe" | "extern" | "fn" | "for"
                    )
                {
                    expects_cont = true;
                    after_plus = false;
                    after_fn_kw = id.text == "fn";
                    after_for_kw = id.text == "for";
                    saw_extern = id.text == "extern";
                } else {
                    atom_complete = true;
                    expects_cont = false;
                    after_plus = false;
                    after_fn_kw = false;
                    after_for_kw = false;
                    saw_extern = false;
                }
            } else if saw_extern && matches!(inp[i], TokenTree::Leaf(Leaf::Literal(_))) {
                expects_cont = true;
                saw_extern = false;
            } else if inp[i].is_punct('!') || inp[i].as_subtree().is_some() {
                atom_complete = true;
                expects_cont = false;
                after_plus = false;
                after_fn_kw = false;
                after_for_kw = false;
                saw_extern = false;
            } else if i > start {
                break;
            }
        }
        i += 1;
    }
    i
}

fn scan_item_end(inp: &[TokenTree], start: usize) -> usize {
    let mut i = start;
    // Skip leading outer attributes `#[...]` (including desugared `///` / `/** ... */` doc comments).
    while i + 1 < inp.len()
        && inp[i].is_punct('#')
        && inp[i + 1]
            .as_subtree()
            .is_some_and(|s| s.delimiter == DelimiterKind::Bracket)
    {
        i += 2;
    }
    let must_end_with_semi = is_semicolon_terminated_item(inp, i);
    // Scan forward to either a terminating `;` or a body `{ ... }` subtree!
    while i < inp.len() {
        if inp[i].is_punct(';') {
            return i + 1;
        }
        if !must_end_with_semi
            && let Some(sub) = inp[i].as_subtree()
            && sub.delimiter == DelimiterKind::Brace
        {
            // Distinguish `use a::{b, c};` / `mac! { ... };` (followed by `;`) from `struct Foo { ... }` / `fn f() { ... }`
            if inp.get(i + 1).is_some_and(|t| t.is_punct(';')) {
                return i + 2;
            }
            return i + 1;
        }
        i += 1;
    }
    i
}

fn is_semicolon_terminated_item(inp: &[TokenTree], start: usize) -> bool {
    let mut i = start;
    // Skip optional visibility (`pub` or `pub(...)`).
    if inp.get(i).is_some_and(|t| t.is_ident("pub")) {
        i += 1;
        if inp
            .get(i)
            .and_then(TokenTree::as_subtree)
            .is_some_and(|s| s.delimiter == DelimiterKind::Parenthesis)
        {
            i += 1;
        }
    }
    let Some(kw) = inp.get(i).and_then(TokenTree::as_ident) else {
        return false;
    };
    if kw.is_raw {
        return false;
    }
    match kw.text.as_str() {
        "use" | "type" | "static" => true,
        "extern" => inp.get(i + 1).is_some_and(|t| t.is_ident("crate")),
        "const" => !inp.get(i + 1).is_some_and(|t| {
            t.is_ident("fn")
                || t.is_ident("unsafe")
                || t.is_ident("extern")
                || t.is_ident("async")
                || t.is_ident("trait")
                || t.is_ident("impl")
        }),
        _ => false,
    }
}

fn scan_until_delimiter(inp: &[TokenTree], start: usize, next_pat: Option<&PatNode>) -> usize {
    let mut i = start;
    let mut angle_depth = 0i32;
    while i < inp.len() {
        if angle_depth == 0 && i > start {
            if matches_next_pat_boundary(inp, i, next_pat) {
                break;
            }
            if next_pat.is_none()
                && (inp[i].is_punct(',')
                    || inp[i].is_punct(';')
                    || (inp[i].is_punct('=') && inp.get(i + 1).is_some_and(|t| t.is_punct('>'))))
            {
                break;
            }
        }
        if inp[i].is_punct('<') {
            angle_depth += 1;
        } else if inp[i].is_punct('>') && angle_depth > 0 {
            angle_depth -= 1;
        }
        i += 1;
    }
    i
}

fn matches_next_pat_boundary(inp: &[TokenTree], pos: usize, next_pat: Option<&PatNode>) -> bool {
    let Some(np) = next_pat else {
        return false;
    };
    let Some(tok) = inp.get(pos) else {
        return false;
    };
    match np {
        PatNode::LiteralToken(lit) => tokens_match(lit, tok),
        PatNode::Group { delimiter, .. } => {
            tok.as_subtree().is_some_and(|s| s.delimiter == *delimiter)
        }
        PatNode::Repeat { items, .. } => matches_next_pat_boundary(inp, pos, items.first()),
        PatNode::MetaVar { .. } => false,
    }
}

// ============================================================================
// Template Transcription Engine
// ============================================================================

fn transcribe(
    tmpl: &[TmplNode],
    bindings: &Bindings,
    crate_path: &str,
    out: &mut Vec<TokenTree>,
) -> bool {
    transcribe_at(tmpl, bindings, &[], crate_path, out)
}

fn transcribe_at(
    tmpl: &[TmplNode],
    bindings: &Bindings,
    indices: &[usize],
    crate_path: &str,
    out: &mut Vec<TokenTree>,
) -> bool {
    for node in tmpl {
        if out.len() > MAX_EXPANDED_TOKENS {
            return false;
        }
        match node {
            TmplNode::LiteralToken(tt) => out.push(tt.clone()),
            TmplNode::CrateKw => {
                if crate_path.is_empty() || crate_path == "crate" {
                    out.push(TokenTree::ident("crate"));
                } else {
                    out.push(TokenTree::punct(':', Spacing::Joint));
                    out.push(TokenTree::punct(':', Spacing::Alone));
                    out.push(TokenTree::ident(crate_path));
                }
            }
            TmplNode::MetaVar(name) => {
                let Some(b) = lookup_binding(bindings, name, indices) else {
                    // Per Rust MBE rules, an unbound `$ident` in a macro template (such as a
                    // nested `macro_rules! tri { ($expr:expr) => { match $expr { ... } } }` inside
                    // `serde_core::crate_root!()`) is transcribed literally as `$` + `ident`.
                    out.push(TokenTree::punct('$', Spacing::Alone));
                    out.push(TokenTree::ident(name));
                    continue;
                };
                match b {
                    Binding::Fragment(toks) => out.extend(toks.iter().cloned()),
                    Binding::Nested(_) => return false,
                }
            }
            TmplNode::Group { delimiter, items } => {
                let mut inner = Vec::new();
                if !transcribe_at(items, bindings, indices, crate_path, &mut inner) {
                    return false;
                }
                out.push(TokenTree::Subtree(Subtree {
                    delimiter: *delimiter,
                    tokens: inner,
                }));
            }
            TmplNode::Repeat { items, sep } => {
                let count = determine_repeat_count(items, bindings, indices).unwrap_or_default();
                let mut sub_indices = indices.to_vec();
                for k in 0..count {
                    if k > 0 && !sep.is_empty() {
                        out.extend(sep.iter().cloned());
                    }
                    sub_indices.push(k);
                    if !transcribe_at(items, bindings, &sub_indices, crate_path, out) {
                        return false;
                    }
                    sub_indices.pop();
                }
            }
        }
    }
    true
}

fn lookup_binding<'a>(
    bindings: &'a Bindings,
    name: &str,
    indices: &[usize],
) -> Option<&'a Binding> {
    let mut cur = bindings.get(name)?;
    for &idx in indices {
        match cur {
            Binding::Nested(vec) => cur = vec.get(idx)?,
            Binding::Fragment(_) => return Some(cur),
        }
    }
    Some(cur)
}

fn determine_repeat_count(
    items: &[TmplNode],
    bindings: &Bindings,
    indices: &[usize],
) -> Option<usize> {
    for node in items {
        match node {
            TmplNode::MetaVar(name) => {
                if let Some(Binding::Nested(vec)) = lookup_binding(bindings, name, indices) {
                    return Some(vec.len());
                }
            }
            TmplNode::Group { items, .. } | TmplNode::Repeat { items, .. } => {
                if let Some(c) = determine_repeat_count(items, bindings, indices) {
                    return Some(c);
                }
            }
            TmplNode::LiteralToken(_) | TmplNode::CrateKw => {}
        }
    }
    None
}

// ============================================================================
// Built-in Ecosystem Item Macros (`cfg_if!`, `bitflags!`, `rustc_crates!`)
// ============================================================================

/// Expand `cfg_if! { if #[cfg(A)] { ... } else if #[cfg(B)] { ... } else { ... } }`
/// into `#[cfg(...)]` tagged items preserving the full `#[cfg]` superset for `.ridx`!
pub fn expand_cfg_if(args_src: &str) -> Option<String> {
    let st = parse_tt(args_src);
    let toks = if st.tokens.len() == 1
        && let Some(sub) = st.tokens[0].as_subtree()
    {
        &sub.tokens
    } else {
        &st.tokens
    };

    let mut branches: Vec<(Option<String>, &Subtree)> = Vec::new();
    let mut i = 0;

    while i < toks.len() {
        if toks[i].is_ident("if") {
            i += 1;
            let cfg_expr = parse_cfg_attr_tokens(toks, &mut i)?;
            let body = toks.get(i)?.as_subtree()?;
            if body.delimiter != DelimiterKind::Brace {
                return None;
            }
            i += 1;
            branches.push((Some(cfg_expr), body));
        } else if toks[i].is_ident("else") {
            i += 1;
            if toks.get(i).is_some_and(|t| t.is_ident("if")) {
                continue;
            }
            let body = toks.get(i)?.as_subtree()?;
            if body.delimiter != DelimiterKind::Brace {
                return None;
            }
            branches.push((None, body));
            break;
        } else {
            i += 1;
        }
    }

    if branches.is_empty() {
        return None;
    }

    let mut out = String::new();
    let mut prev_cfgs: Vec<String> = Vec::new();

    for (opt_cfg, body) in branches {
        let mut cond_parts: Vec<String> = prev_cfgs.iter().map(|c| format!("not({c})")).collect();
        if let Some(ref c) = opt_cfg {
            cond_parts.push(c.clone());
            prev_cfgs.push(c.clone());
        }
        let combined_cfg = if cond_parts.len() == 1 {
            cond_parts[0].clone()
        } else {
            format!("all({})", cond_parts.join(", "))
        };

        // Tag every top-level item inside this branch with `#[cfg(<combined_cfg>)]`.
        let items = split_top_level_items(&body.tokens);
        for item_toks in items {
            if item_toks.is_empty() {
                continue;
            }
            out.push_str(&format!("#[cfg({combined_cfg})]\n"));
            out.push_str(&tokens_to_source(item_toks));
            out.push('\n');
        }
    }

    if out.is_empty() { None } else { Some(out) }
}

/// Expand Rust 1.95+ `cfg_select! { pred1 => { items... } pred2 => { items... } _ => { items... } }`
/// into `#[cfg(...)]` tagged items preserving the full `#[cfg]` superset for `.ridx`!
pub fn expand_cfg_select(args_src: &str) -> Option<String> {
    let st = parse_tt(args_src);
    let toks = if st.tokens.len() == 1
        && let Some(sub) = st.tokens[0].as_subtree()
    {
        &sub.tokens
    } else {
        &st.tokens
    };

    let mut branches: Vec<(Option<String>, &[TokenTree])> = Vec::new();
    let mut i = 0usize;

    while i < toks.len() {
        while i < toks.len() && toks[i].is_punct(',') {
            i += 1;
        }
        if i >= toks.len() {
            break;
        }

        let pred_start = i;
        let mut arrow_pos = None;
        while i + 1 < toks.len() {
            if toks[i].is_punct('=') && toks[i + 1].is_punct('>') {
                arrow_pos = Some(i);
                break;
            }
            i += 1;
        }
        let arrow = arrow_pos?;
        let pred_toks = &toks[pred_start..arrow];
        let opt_cfg = if pred_toks.len() == 1 && pred_toks[0].is_ident("_") {
            None
        } else {
            let expr = tokens_to_source(pred_toks).trim().to_owned();
            if expr.is_empty() {
                return None;
            }
            Some(expr)
        };
        i = arrow + 2;
        if i >= toks.len() {
            break;
        }

        if let Some(body) = toks[i].as_subtree()
            && body.delimiter == DelimiterKind::Brace
        {
            branches.push((opt_cfg, &body.tokens));
            i += 1;
        } else {
            let item_start = i;
            while i < toks.len() && !toks[i].is_punct(',') {
                i += 1;
            }
            if i > item_start {
                branches.push((opt_cfg, &toks[item_start..i]));
            }
        }
        if i < toks.len() && toks[i].is_punct(',') {
            i += 1;
        }
    }

    if branches.is_empty() {
        return None;
    }

    let mut out = String::new();
    let mut prev_cfgs: Vec<String> = Vec::new();

    for (opt_cfg, body_toks) in branches {
        let mut cond_parts: Vec<String> = prev_cfgs.iter().map(|c| format!("not({c})")).collect();
        if let Some(ref c) = opt_cfg {
            cond_parts.push(c.clone());
            prev_cfgs.push(c.clone());
        }
        let combined_cfg = if cond_parts.is_empty() {
            String::new()
        } else if cond_parts.len() == 1 {
            cond_parts[0].clone()
        } else {
            format!("all({})", cond_parts.join(", "))
        };

        let items = split_top_level_items(body_toks);
        for item_toks in items {
            if item_toks.is_empty() {
                continue;
            }
            if !combined_cfg.is_empty() {
                out.push_str(&format!("#[cfg({combined_cfg})]\n"));
            }
            out.push_str(&tokens_to_source(item_toks));
            out.push('\n');
        }
    }

    if out.is_empty() { None } else { Some(out) }
}

fn parse_cfg_attr_tokens(toks: &[TokenTree], i: &mut usize) -> Option<String> {
    if !toks.get(*i)?.is_punct('#') {
        return None;
    }
    let bracket = toks.get(*i + 1)?.as_subtree()?;
    if bracket.delimiter != DelimiterKind::Bracket {
        return None;
    }
    if !bracket.tokens.first()?.is_ident("cfg") {
        return None;
    }
    let paren = bracket.tokens.get(1)?.as_subtree()?;
    if paren.delimiter != DelimiterKind::Parenthesis {
        return None;
    }
    *i += 2;
    Some(tokens_to_source(&paren.tokens))
}

pub(crate) fn split_top_level_items(toks: &[TokenTree]) -> Vec<&[TokenTree]> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < toks.len() {
        let start = i;
        let end = scan_item_end(toks, start);
        if end > start {
            out.push(&toks[start..end]);
            i = end;
        } else {
            break;
        }
    }
    out
}

fn take_outer_attrs(toks: &[TokenTree], i: &mut usize) -> Vec<String> {
    let mut attrs = Vec::new();
    while *i + 1 < toks.len()
        && toks[*i].is_punct('#')
        && let Some(sub) = toks[*i + 1].as_subtree()
        && sub.delimiter == DelimiterKind::Bracket
    {
        attrs.push(format!("#[{}]", tt_to_source(sub)));
        *i += 2;
    }
    attrs
}

/// Expand `bitflags! { #[attr] pub struct Flags: u32 { const A = 1; ... } }` into
/// struct + `impl Flags` with constants and standard bitflags helper methods.
pub fn expand_bitflags(args_src: &str) -> Option<String> {
    let st = parse_tt(args_src);
    let toks = if st.tokens.len() == 1
        && let Some(sub) = st.tokens[0].as_subtree()
    {
        &sub.tokens
    } else {
        &st.tokens
    };

    let mut out = String::new();
    let mut i = 0;
    while i < toks.len() {
        let attrs = take_outer_attrs(toks, &mut i);
        let vis = if toks.get(i).is_some_and(|t| t.is_ident("pub")) {
            if let Some(sub) = toks.get(i + 1).and_then(TokenTree::as_subtree)
                && sub.delimiter == DelimiterKind::Parenthesis
            {
                let v = format!("pub({})", tokens_to_source(&sub.tokens));
                i += 2;
                v
            } else {
                i += 1;
                "pub".to_owned()
            }
        } else {
            String::new()
        };

        if !toks.get(i).is_some_and(|t| t.is_ident("struct")) {
            i += 1;
            continue;
        }
        i += 1;
        let Some(name_id) = toks.get(i).and_then(TokenTree::as_ident) else {
            break;
        };
        let struct_name = name_id.text.clone();
        i += 1;
        if !toks.get(i).is_some_and(|t| t.is_punct(':')) {
            continue;
        }
        i += 1;
        let ty_end = scan_type_end(toks, i, None);
        let repr_ty = tokens_to_source(&toks[i..ty_end]);
        i = ty_end;
        let Some(body) = toks.get(i).and_then(TokenTree::as_subtree) else {
            break;
        };
        i += 1;

        for a in &attrs {
            out.push_str(a);
            out.push('\n');
        }
        let vis_sp = if vis.is_empty() {
            String::new()
        } else {
            format!("{vis} ")
        };
        out.push_str(&format!("{vis_sp}struct {struct_name}({repr_ty});\n"));
        out.push_str(&format!("impl {struct_name} {{\n"));

        // Extract `const NAME = expr;` declarations from body.
        let mut j = 0;
        let bt = &body.tokens;
        while j < bt.len() {
            if bt[j].is_ident("const")
                && let Some(cname) = bt.get(j + 1).and_then(TokenTree::as_ident)
            {
                out.push_str(&format!("    pub const {}: Self = Self(0);\n", cname.text));
                while j < bt.len() && !bt[j].is_punct(';') {
                    j += 1;
                }
            }
            j += 1;
        }

        out.push_str(&format!(
            "    pub const fn empty() -> Self {{ Self(0) }}\n\
             pub const fn all() -> Self {{ Self(0) }}\n\
             pub const fn bits(&self) -> {repr_ty} {{ self.0 }}\n\
             pub const fn from_bits(bits: {repr_ty}) -> Option<Self> {{ Some(Self(bits)) }}\n\
             pub const fn from_bits_truncate(bits: {repr_ty}) -> Self {{ Self(bits) }}\n\
             pub const fn is_empty(&self) -> bool {{ self.0 == 0 }}\n\
             pub const fn contains(&self, other: Self) -> bool {{ (self.0 & other.0) == other.0 }}\n\
             pub fn insert(&mut self, other: Self) {{ self.0 |= other.0; }}\n\
             pub fn remove(&mut self, other: Self) {{ self.0 &= !other.0; }}\n\
             }}\n"
        ));
    }

    if out.is_empty() { None } else { Some(out) }
}

/// Expand `stdx::rustc_crates! { extern crate rustc_lexer or ra_ap_rustc_lexer; ... }`
/// into real `extern crate ra_ap_rustc_lexer as rustc_lexer;` edges so `rust-analyzer`
/// crate-alias imports resolve 100% accurately!
pub fn expand_rustc_crates(args_src: &str) -> Option<String> {
    let st = parse_tt(args_src);
    let toks = if st.tokens.len() == 1
        && let Some(sub) = st.tokens[0].as_subtree()
    {
        &sub.tokens
    } else {
        &st.tokens
    };

    let mut out = String::new();
    let mut i = 0;
    while i < toks.len() {
        if toks[i].is_ident("extern") && toks.get(i + 1).is_some_and(|t| t.is_ident("crate")) {
            i += 2;
            if let Some(first_name) = toks.get(i).and_then(TokenTree::as_ident) {
                i += 1;
                if toks.get(i).is_some_and(|t| t.is_ident("or"))
                    && let Some(second_name) = toks.get(i + 1).and_then(TokenTree::as_ident)
                {
                    out.push_str(&format!(
                        "pub extern crate {} as {};\n",
                        second_name.text, first_name.text
                    ));
                    i += 2;
                } else {
                    out.push_str(&format!("pub extern crate {};\n", first_name.text));
                }
            }
        } else {
            i += 1;
        }
    }
    if out.is_empty() { None } else { Some(out) }
}

/// Shared parser for `std::thread_local!` (`require_init = true`) and `tokio::task_local!`
/// (`require_init = false`), emitting real `static NAME: <local_key_path><TY> = ...;` items.
fn expand_local_key_macro(
    args_src: &str,
    local_key_path: &str,
    require_init: bool,
) -> Option<String> {
    let st = parse_tt(args_src);
    let toks = if st.tokens.len() == 1
        && let Some(sub) = st.tokens[0].as_subtree()
        && matches!(
            sub.delimiter,
            DelimiterKind::Brace | DelimiterKind::Parenthesis | DelimiterKind::Bracket
        ) {
        &sub.tokens
    } else {
        &st.tokens
    };

    let mut out = String::new();
    let mut i = 0usize;
    while i < toks.len() {
        let attrs = take_outer_attrs(toks, &mut i);
        let vis = if toks.get(i).is_some_and(|t| t.is_ident("pub")) {
            if let Some(sub) = toks.get(i + 1).and_then(TokenTree::as_subtree)
                && sub.delimiter == DelimiterKind::Parenthesis
            {
                let v = format!("pub({}) ", tokens_to_source(&sub.tokens));
                i += 2;
                v
            } else {
                i += 1;
                "pub ".to_owned()
            }
        } else {
            String::new()
        };

        if !toks.get(i).is_some_and(|t| t.is_ident("static")) {
            return None;
        }
        i += 1;
        let name_id = toks.get(i).and_then(TokenTree::as_ident)?;
        let name = name_id.text.clone();
        i += 1;
        if !toks.get(i).is_some_and(|t| t.is_punct(':')) {
            return None;
        }
        i += 1;

        let ty_start = i;
        let mut angle = 0i32;
        while i < toks.len() {
            if angle == 0 && (toks[i].is_punct('=') || toks[i].is_punct(';')) {
                break;
            }
            if toks[i].is_punct('<') {
                angle += 1;
            } else if toks[i].is_punct('>')
                && angle > 0
                && !(i > 0 && (toks[i - 1].is_punct('-') || toks[i - 1].is_punct('=')))
            {
                angle -= 1;
            }
            i += 1;
        }
        if i <= ty_start {
            return None;
        }
        let ty_src = tokens_to_source(&toks[ty_start..i]);
        let has_eq = toks.get(i).is_some_and(|t| t.is_punct('='));
        if require_init != has_eq {
            return None;
        }
        if has_eq {
            i += 1;
            while i < toks.len() && !toks[i].is_punct(';') {
                i += 1;
            }
        }
        if toks.get(i).is_some_and(|t| t.is_punct(';')) {
            i += 1;
        }

        for a in &attrs {
            out.push_str(a);
            out.push('\n');
        }
        out.push_str(&format!(
            "{vis}static {name}: {local_key_path}<{ty_src}> = ::core::todo!();\n"
        ));
    }

    if out.is_empty() { None } else { Some(out) }
}

/// Expand `std::thread_local! { $(#[attr])* $vis static $name: $ty = $init; }` into
/// `$(#[attr])* $vis static $name: ::std::thread::LocalKey<$ty> = ...;`.
pub fn expand_thread_local(args_src: &str) -> Option<String> {
    expand_local_key_macro(args_src, "::std::thread::LocalKey", true)
}

/// Expand `tokio::task_local! { $(#[attr])* $vis static $name: $ty; }` into
/// `$(#[attr])* $vis static $name: ::tokio::task::LocalKey<$ty> = ...;`.
pub fn expand_task_local(args_src: &str) -> Option<String> {
    expand_local_key_macro(args_src, "::tokio::task::LocalKey", false)
}

/// Expand `synstructure::decl_derive!([DeriveName, attributes(...)] => #[attrs...] fn_name)`
/// into a `#[proc_macro_derive(DeriveName)] pub fn DeriveName(...)` entry point so derive
/// imports, `#[derive(DeriveName)]`, Go-to-Def, Hover docs, and Find-Refs resolve cleanly.
pub fn expand_decl_derive(args_src: &str) -> Option<String> {
    let st = parse_tt(args_src);
    let toks = if st.tokens.len() == 1
        && let Some(sub) = st.tokens[0].as_subtree()
        && matches!(
            sub.delimiter,
            DelimiterKind::Parenthesis | DelimiterKind::Brace
        ) {
        &sub.tokens
    } else {
        &st.tokens
    };

    let bracket = toks.first()?.as_subtree()?;
    if bracket.delimiter != DelimiterKind::Bracket {
        return None;
    }
    let derive_name = bracket.tokens.first()?.as_ident()?.text.clone();
    if derive_name.is_empty() {
        return None;
    }
    // Expect `=>` right after `[...]`.
    if !toks.get(1).is_some_and(|t| t.is_punct('='))
        || !toks.get(2).is_some_and(|t| t.is_punct('>'))
    {
        return None;
    }

    // Collect any doc/outer attributes placed after `=>` before the derive helper fn name.
    let mut i = 3usize;
    let attrs = take_outer_attrs(toks, &mut i);
    if toks.get(i).is_some_and(|t| t.is_ident("pub")) {
        i += 1;
    }
    // Must end with the derive helper function identifier (optional trailing comma/semicolon).
    let _fn_name = toks.get(i)?.as_ident()?;

    let mut out = String::new();
    for a in &attrs {
        out.push_str(a);
        out.push('\n');
    }
    out.push_str(&format!(
        "#[proc_macro_derive({derive_name})]\npub fn {derive_name}(input: ::proc_macro::TokenStream) -> ::proc_macro::TokenStream {{ input }}\n"
    ));
    Some(out)
}
