//! Thin live dirty-file symbol/import/impl overlay (`DirtyOverlay`) for open unsaved buffers.
//!
//! Parsed on demand in `< 0.4 ms` via `rsym_parser::TopEntryPoint::SourceFile.parse_skeleton`
//! (skipping 100% of function bodies, zero `rowan`, zero `salsa`). Held ONLY for the 0–5
//! open dirty files in an editor session and dropped immediately on `didClose` or ephemeral query exit.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use rsym_parser::{Edition, LexedStr, Step, SyntaxKind, TopEntryPoint};
use rsym_store::{DefKind, LineIndex, Visibility, clean_rust_doc};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::module_tree::{MOD_ROOT, ParsedImport};
use crate::sig::{parse_impl_header, strip_raw_ident};
use crate::types::{GlobalDefId, ImplInfo, Location, OutlineNode, ResolvedDef};

/// Synthetic local_def base bit identifying a live `OverlayDef` (never collides with shard indices or `MOD_ROOT`).
/// Layout: bit 31 = 1, bits 20..31 = dense overlay file slot (`0..2045`), bits 0..20 = def_idx (`< 1_048_576`).
pub const OVERLAY_DEF_TAG: u32 = 0x8000_0000;
const OVERLAY_SLOT_MOD: u32 = 2046;
const OVERLAY_IDX_MASK: u32 = 0x000F_FFFF;

#[inline]
pub fn pack_overlay_local_def(file_slot: u16, def_idx: u32) -> u32 {
    let slot = (file_slot as u32) % OVERLAY_SLOT_MOD;
    OVERLAY_DEF_TAG | (slot << 20) | (def_idx & OVERLAY_IDX_MASK)
}

#[inline]
pub fn unpack_overlay_local_def(local_def: u32) -> (u32, usize) {
    let slot = (local_def >> 20) & 0x7FF;
    let idx = (local_def & OVERLAY_IDX_MASK) as usize;
    (slot, idx)
}

#[derive(Clone, Debug)]
pub struct OverlayDef {
    pub idx: u32,
    pub name: String,
    pub kind: DefKind,
    pub vis: Visibility,
    pub signature: String,
    /// Byte span of outer doc comments within `source_for_def(self)` (`doc_start == u32::MAX` when none).
    /// Cleaned lazily on Hover / `completionItem/resolve` / `signatureHelp` to keep `didChange` heap zero-doc.
    pub doc_start: u32,
    pub doc_end: u32,
    pub span_start: u32,
    pub span_len: u32,
    pub name_start: u32,
    pub name_len: u32,
    pub parent_overlay: Option<u32>,
    /// Inline module path relative to this file's owning module (e.g. `[]` or `["inner"]`).
    pub inline_mod_path: Vec<String>,
    pub has_self_param: bool,
    pub param_count: Option<u8>,
    pub is_trait_impl_item: bool,
    pub is_outline_mod: bool,
    pub is_macro_use: bool,
    pub no_implicit_prelude: bool,
    /// `0` for the primary overlay file (`OverlayFile::path`/`src`); `1..` indexes into
    /// `OverlayFile::included_sources` for items pulled in via active item-level `include!(...)`.
    pub source_file_idx: u16,
}

#[derive(Clone, Debug)]
pub struct OverlayImpl {
    pub overlay_def_idx: u32,
    pub signature: String,
    pub trait_head: Option<String>,
    pub trait_path: Option<Vec<String>>,
    pub trait_is_global: bool,
    pub self_type_head: String,
    pub self_type_display: String,
    pub is_inherent: bool,
    pub children: Vec<u32>,
}

/// Live skeleton snapshot of ONE open unsaved `.rs` file.
#[derive(Clone, Debug)]
pub struct OverlayFile {
    pub path: PathBuf,
    pub crate_id: u16,
    pub file_id: u16,
    /// Dense collision-free slot (`0..2045`) assigned by [`DirtyOverlay::insert`].
    pub slot: u16,
    pub owning_mod: u32,
    pub crate_name: String,
    pub base_module_path: String,
    pub src: Arc<str>,
    pub file_cfg_expr: String,
    pub file_no_implicit_prelude: bool,
    pub defs: Vec<OverlayDef>,
    /// Optional `#[cfg(...)]` expressions attached to specific `OverlayDef::idx` entries.
    pub def_cfgs: FxHashMap<u32, Box<str>>,
    /// Optional `#[cfg_attr(COND, macro_export)]` conditions attached to `OverlayDef::idx` entries.
    pub def_macro_export_cfgs: FxHashMap<u32, Box<str>>,
    /// Imports grouped by inline module path (`[]` for file root).
    pub imports: Vec<(Vec<String>, ParsedImport)>,
    /// Optional `#[cfg(...)]` expressions attached to specific entries in `imports` (indexed by
    /// position in `imports`; empty when no overlay `use`/`extern crate` carries `#[cfg]`).
    pub import_cfgs: FxHashMap<usize, String>,
    pub impls: Vec<OverlayImpl>,
    /// Additional `(path, src)` pairs pulled in via item-level `include!(...)` in this buffer.
    pub included_sources: Vec<(PathBuf, Arc<str>)>,
    /// Shard `file_id`s of disk `FILE_FLAG_INCLUDED` files owned by this buffer's primary file
    /// (empty when the crate had no disk includes owned by this file), so editing or deleting
    /// `include!(...)` in this buffer shadows the stale disk copies without affecting other clean
    /// modules that independently include the same file.
    pub shadowed_included_fids: Vec<u16>,
}

/// Callback resolving an item-wrapper macro path `(path_segs, is_global)` to:
/// - `Some(Some(cfg_expr))` for item-wrapper `macro_rules!` gating `$item` under `#[cfg(cfg_expr)]`,
/// - `Some(None)` for unconditional `$item` wrapper macros,
/// - `None` for non-wrapper macros (never blindly unwrapped).
pub type MacroCfgResolver<'a> = dyn Fn(&[String], bool) -> Option<Option<String>> + 'a;

impl OverlayFile {
    /// Parse an unsaved buffer into a thin live skeleton overlay in `< 0.4 ms`.
    pub fn parse(
        path: PathBuf,
        crate_id: u16,
        file_id: u16,
        owning_mod: u32,
        crate_name: String,
        base_module_path: String,
        src: Arc<str>,
    ) -> Self {
        Self::parse_with_edition(
            path,
            crate_id,
            file_id,
            owning_mod,
            crate_name,
            base_module_path,
            src,
            Edition::Edition2021,
        )
    }

    /// Parse an unsaved buffer into a thin live skeleton overlay using the crate's exact `edition`.
    #[allow(clippy::too_many_arguments)]
    pub fn parse_with_edition(
        path: PathBuf,
        crate_id: u16,
        file_id: u16,
        owning_mod: u32,
        crate_name: String,
        base_module_path: String,
        src: Arc<str>,
        edition: Edition,
    ) -> Self {
        Self::parse_with_edition_and_macro_cfg(
            path,
            crate_id,
            file_id,
            owning_mod,
            crate_name,
            base_module_path,
            src,
            edition,
            None,
        )
    }

    /// Parse an unsaved buffer into a thin live skeleton overlay using the crate's exact `edition`
    /// and an optional resolver callback `macro_cfg_resolver(path_segs, is_global)` returning:
    /// - `Some(Some(cfg_expr))` for item-wrapper `macro_rules!` gating `$item` under `#[cfg(cfg_expr)]`,
    /// - `Some(None)` for unconditional `$item` wrapper macros,
    /// - `None` for non-wrapper macros (never blindly unwrapped).
    #[allow(clippy::too_many_arguments)]
    pub fn parse_with_edition_and_macro_cfg(
        path: PathBuf,
        crate_id: u16,
        file_id: u16,
        owning_mod: u32,
        crate_name: String,
        base_module_path: String,
        src: Arc<str>,
        edition: Edition,
        macro_cfg_resolver: Option<&MacroCfgResolver<'_>>,
    ) -> Self {
        let mut pending_includes: Vec<(Vec<String>, String, PathBuf)> = Vec::new();
        let mut pending_inline_macros: Vec<PendingInlineMacro> = Vec::new();
        let mut this = Self {
            path,
            crate_id,
            file_id,
            slot: ((file_id as u32) % OVERLAY_SLOT_MOD) as u16,
            owning_mod,
            crate_name,
            base_module_path,
            src,
            file_cfg_expr: String::new(),
            file_no_implicit_prelude: false,
            defs: Vec::new(),
            def_cfgs: FxHashMap::default(),
            def_macro_export_cfgs: FxHashMap::default(),
            imports: Vec::new(),
            import_cfgs: FxHashMap::default(),
            impls: Vec::new(),
            included_sources: Vec::new(),
            shadowed_included_fids: Vec::new(),
        };
        Self::parse_body_into(
            &mut this,
            edition,
            &mut pending_includes,
            &mut pending_inline_macros,
            macro_cfg_resolver,
        );
        if !pending_inline_macros.is_empty() {
            this.expand_overlay_inline_macros(
                pending_inline_macros,
                edition,
                macro_cfg_resolver,
                0,
            );
        }
        if !pending_includes.is_empty() {
            let mut visited: FxHashSet<PathBuf> = FxHashSet::default();
            visited.insert(rsym_store::canonicalize_clean(&this.path));
            this.expand_overlay_includes(pending_includes, edition, &mut visited, 0);
        }
        this.defs.shrink_to_fit();
        this.imports.shrink_to_fit();
        this.impls.shrink_to_fit();
        this
    }

    #[inline]
    pub fn def_cfg_expr(&self, def_idx: u32) -> &str {
        self.def_cfgs.get(&def_idx).map(Box::as_ref).unwrap_or("")
    }

    #[inline]
    pub fn def_macro_export_cfg(&self, def_idx: u32) -> &str {
        self.def_macro_export_cfgs
            .get(&def_idx)
            .map(Box::as_ref)
            .unwrap_or("")
    }

    /// Lazily extract and clean outer doc comments for `def` directly from its backing source buffer.
    pub fn def_doc(&self, def: &OverlayDef) -> Option<String> {
        if def.doc_start == u32::MAX || def.doc_end <= def.doc_start {
            return None;
        }
        let (_, backing) = self.source_for_def(def);
        backing
            .get(def.doc_start as usize..def.doc_end as usize)
            .map(clean_rust_doc)
            .filter(|s| !s.is_empty())
    }

    fn parse_body_into(
        this: &mut Self,
        edition: Edition,
        pending_includes: &mut Vec<(Vec<String>, String, PathBuf)>,
        pending_inline_macros: &mut Vec<PendingInlineMacro>,
        macro_cfg_resolver: Option<&MacroCfgResolver<'_>>,
    ) {
        Self::parse_body_into_inner(
            this,
            edition,
            pending_includes,
            pending_inline_macros,
            macro_cfg_resolver,
            true,
        );
    }

    fn parse_body_into_inner(
        this: &mut Self,
        edition: Edition,
        pending_includes: &mut Vec<(Vec<String>, String, PathBuf)>,
        pending_inline_macros: &mut Vec<PendingInlineMacro>,
        macro_cfg_resolver: Option<&MacroCfgResolver<'_>>,
        allow_error_recovery: bool,
    ) {
        let src = Arc::clone(&this.src);
        let path = this.path.clone();
        let lexed = LexedStr::new(edition, &src);
        let (input, tok_map) = lexed.to_input_with_map(edition);
        let output = TopEntryPoint::SourceFile.parse_skeleton(&input);

        let defs = &mut this.defs;
        let def_cfgs = &mut this.def_cfgs;
        let def_macro_export_cfgs = &mut this.def_macro_export_cfgs;
        let imports = &mut this.imports;
        let import_cfgs = &mut this.import_cfgs;
        let impls = &mut this.impls;
        let file_cfg_expr = &mut this.file_cfg_expr;
        let file_no_implicit_prelude = &mut this.file_no_implicit_prelude;

        struct Frame {
            kind: SyntaxKind,
            start_tok: usize,
            def_idx: Option<u32>,
            vis: Visibility,
            name: String,
            name_span: Option<(u32, u32)>,
            doc_start: u32,
            doc_end: u32,
            sig_start_tok: Option<usize>,
            sig_end_tok: Option<usize>,
            has_self: bool,
            param_count: u8,
            param_count_unknown: bool,
            is_trait_impl: bool,
            is_use: bool,
            is_extern_crate: bool,
            is_mod_scope: bool,
            is_macro_use: bool,
            no_implicit_prelude: bool,
            cfg_expr: String,
            macro_export_cfg: String,
            derive_traits: Vec<String>,
            has_pin_project: bool,
        }

        let mut stack: Vec<Frame> = Vec::with_capacity(32);
        let mut container_stack: Vec<(u32, DefKind, bool)> = Vec::new(); // (def_idx, kind, is_trait_impl)
        let mut inline_mod_path: Vec<String> = Vec::new();
        let mut tok_idx = 0usize;
        let mut had_parse_error = false;
        // Captures an unclosed `FnBodySkipped` that swallowed the rest of the file to EOF.
        struct SwallowedEofBody {
            fn_start: u32,
            body_open: u32,
            fn_def_idx: Option<u32>,
            encl_impl: Option<u32>,
            mod_path: Vec<String>,
        }
        let mut swallowed_eof_body: Option<SwallowedEofBody> = None;
        // Captures a `FnBodySkipped` inside an `impl` whose unclosed `{` stole the enclosing
        // `impl`'s own closing `}` (leaving `impl` unclosed with `had_parse_error == true`),
        // along with snapshot counts so corrupted post-`impl` items can be cleanly rolled back
        // and re-parsed at true scope!
        struct StolenImplSnap {
            fn_start: u32,
            body_open: u32,
            fn_def_idx: Option<u32>,
            imp_id: u32,
            mod_path: Vec<String>,
            keep_defs_len: usize,
            keep_imports_len: usize,
            keep_includes_len: usize,
            keep_macros_len: usize,
        }
        let mut stolen_impl_body: Option<StolenImplSnap> = None;

        let tok_byte_start = |ti: usize| -> u32 {
            tok_map
                .get(ti)
                .map(|&li| lexed.text_start(li as usize) as u32)
                .unwrap_or(src.len() as u32)
        };
        let tok_byte_end = |ti: usize| -> u32 {
            tok_map
                .get(ti)
                .map(|&li| lexed.text_range(li as usize).end as u32)
                .unwrap_or(src.len() as u32)
        };
        let tok_text = |ti: usize| -> &str {
            tok_map
                .get(ti)
                .map(|&li| strip_raw_ident(lexed.text(li as usize)))
                .unwrap_or("")
        };

        for step in output.iter() {
            match step {
                Step::Enter { kind } => {
                    let start_tok = tok_idx;
                    if let Some(parent) = stack.last_mut()
                        && parent.def_idx.is_some()
                    {
                        if !matches!(kind, SyntaxKind::ATTR | SyntaxKind::DOC_COMMENT) {
                            parent.sig_start_tok.get_or_insert(start_tok);
                        }
                        if matches!(
                            kind,
                            SyntaxKind::BLOCK_EXPR
                                | SyntaxKind::ITEM_LIST
                                | SyntaxKind::ASSOC_ITEM_LIST
                                | SyntaxKind::RECORD_FIELD_LIST
                                | SyntaxKind::VARIANT_LIST
                        ) {
                            parent.sig_end_tok.get_or_insert(start_tok);
                        }
                    }

                    // Commit container def when entering its child list so children get `parent_overlay`!
                    if matches!(
                        kind,
                        SyntaxKind::ITEM_LIST
                            | SyntaxKind::ASSOC_ITEM_LIST
                            | SyntaxKind::RECORD_FIELD_LIST
                            | SyntaxKind::VARIANT_LIST
                    ) && let Some(parent) = stack.last_mut()
                        && let Some(d_idx) = parent.def_idx
                    {
                        let dk = syntax_to_def_kind(parent.kind).unwrap();
                        if !container_stack.iter().any(|&(id, _, _)| id == d_idx) {
                            let sig_s = parent.sig_start_tok.unwrap_or(parent.start_tok);
                            let sig =
                                extract_sig(&src, tok_byte_start(sig_s), tok_byte_start(start_tok));
                            let mut is_tr_impl = false;
                            if dk == DefKind::Impl {
                                let hdr = parse_impl_header(&sig);
                                is_tr_impl = hdr.trait_head.is_some();
                                parent.is_trait_impl = is_tr_impl;
                                if parent.name.is_empty() {
                                    parent.name = if let Some(ref th) = hdr.trait_head {
                                        format!("{th} for {}", hdr.self_type_head)
                                    } else {
                                        hdr.self_type_head
                                    };
                                }
                            }
                            if dk == DefKind::Module && !parent.name.is_empty() {
                                inline_mod_path.push(parent.name.clone());
                                parent.is_mod_scope = true;
                            }
                            container_stack.push((d_idx, dk, is_tr_impl));
                        }
                    }

                    if kind == SyntaxKind::SELF_PARAM
                        && let Some(fn_f) =
                            stack.iter_mut().rev().find(|f| f.kind == SyntaxKind::FN)
                    {
                        fn_f.has_self = true;
                    }

                    let def_idx = if let Some(dk) = syntax_to_def_kind(kind) {
                        let id = defs.len() as u32;
                        let parent_overlay = container_stack.last().map(|&(p, _, _)| p);
                        let is_trait_impl_item = container_stack
                            .last()
                            .is_some_and(|&(_, pk, is_tr)| pk == DefKind::Trait || is_tr);
                        defs.push(OverlayDef {
                            idx: id,
                            name: String::new(),
                            kind: dk,
                            vis: Visibility::Private,
                            signature: String::new(),
                            doc_start: u32::MAX,
                            doc_end: 0,
                            span_start: tok_byte_start(start_tok),
                            span_len: 0,
                            name_start: tok_byte_start(start_tok),
                            name_len: 0,
                            parent_overlay,
                            inline_mod_path: inline_mod_path.clone(),
                            has_self_param: false,
                            param_count: None,
                            is_trait_impl_item,
                            is_outline_mod: false,
                            is_macro_use: false,
                            no_implicit_prelude: false,
                            source_file_idx: 0,
                        });
                        Some(id)
                    } else {
                        None
                    };

                    stack.push(Frame {
                        kind,
                        start_tok,
                        def_idx,
                        vis: Visibility::Private,
                        name: String::new(),
                        name_span: None,
                        doc_start: u32::MAX,
                        doc_end: 0,
                        sig_start_tok: None,
                        sig_end_tok: None,
                        has_self: false,
                        param_count: 0,
                        param_count_unknown: false,
                        is_trait_impl: false,
                        is_use: kind == SyntaxKind::USE,
                        is_extern_crate: kind == SyntaxKind::EXTERN_CRATE,
                        is_mod_scope: false,
                        is_macro_use: false,
                        no_implicit_prelude: false,
                        cfg_expr: String::new(),
                        macro_export_cfg: String::new(),
                        derive_traits: Vec::new(),
                        has_pin_project: false,
                    });
                }
                Step::Token {
                    kind,
                    n_input_tokens,
                } => {
                    let cur = tok_idx;
                    tok_idx += n_input_tokens as usize;
                    if let Some(top) = stack.last_mut() {
                        if top.def_idx.is_some() {
                            top.sig_start_tok.get_or_insert(cur);
                        }
                        if top.kind == SyntaxKind::DOC_COMMENT
                            && kind == SyntaxKind::OUTER_DOC_COMMENT
                            && stack.len() >= 2
                        {
                            let bs = tok_byte_start(cur);
                            let be = tok_byte_end(cur);
                            let parent_idx = stack.len() - 2;
                            let p = &mut stack[parent_idx];
                            if p.def_idx.is_some() {
                                if p.doc_start == u32::MAX {
                                    p.doc_start = bs;
                                }
                                p.doc_end = be;
                            }
                        }
                    }
                }
                Step::FnBodySkipped { n_input_tokens, .. } => {
                    let cur = tok_idx;
                    tok_idx += n_input_tokens as usize;
                    if let Some(top) = stack.last_mut()
                        && top.def_idx.is_some()
                    {
                        top.sig_end_tok.get_or_insert(cur);
                    }
                    // Detect an unclosed function body (unbalanced `{` / `(`) that swallowed the
                    // remainder of the file to EOF, or stole an enclosing `impl`'s closing `}`,
                    // so post-pass recovery can salvage sibling methods and top-level items.
                    if allow_error_recovery && n_input_tokens > 0 {
                        if swallowed_eof_body.is_none() && tok_idx == tok_map.len() {
                            let mut brace_bal = 0i32;
                            for ti in cur..tok_idx {
                                match input.kind_at(ti) {
                                    SyntaxKind::L_CURLY => brace_bal += 1,
                                    SyntaxKind::R_CURLY => brace_bal -= 1,
                                    _ => {}
                                }
                            }
                            if brace_bal > 0 {
                                let fn_frame =
                                    stack.iter().rev().find(|f| f.kind == SyntaxKind::FN);
                                let fn_start = fn_frame.map_or_else(
                                    || tok_byte_start(cur),
                                    |f| tok_byte_start(f.start_tok),
                                );
                                let fn_def_idx = fn_frame.and_then(|f| f.def_idx);
                                let encl_impl = container_stack
                                    .last()
                                    .and_then(|&(id, dk, _)| (dk == DefKind::Impl).then_some(id));
                                swallowed_eof_body = Some(SwallowedEofBody {
                                    fn_start,
                                    body_open: tok_byte_start(cur),
                                    fn_def_idx,
                                    encl_impl,
                                    mod_path: inline_mod_path.clone(),
                                });
                            }
                        }
                        if swallowed_eof_body.is_none()
                            && stolen_impl_body.is_none()
                            && let Some(&(imp_id, DefKind::Impl, _)) = container_stack.last()
                            && input.kind_at(tok_idx - 1) == SyntaxKind::R_CURLY
                        {
                            let fn_frame = stack.iter().rev().find(|f| f.kind == SyntaxKind::FN);
                            let fn_start = fn_frame.map_or_else(
                                || tok_byte_start(cur),
                                |f| tok_byte_start(f.start_tok),
                            );
                            let fn_def_idx = fn_frame.and_then(|f| f.def_idx);
                            let close_b = tok_byte_start(tok_idx - 1) as usize;
                            let fn_s = (fn_start as usize).min(src.len());
                            let fn_ls = src[..fn_s].rfind('\n').map_or(0, |i| i + 1);
                            let close_ls = src[..close_b.min(src.len())]
                                .rfind('\n')
                                .map_or(0, |i| i + 1);
                            if close_ls > fn_ls {
                                let fn_ind = src[fn_ls..fn_s]
                                    .bytes()
                                    .take_while(|&b| b == b' ' || b == b'\t')
                                    .count();
                                let close_ind = src[close_ls..close_b.min(src.len())]
                                    .bytes()
                                    .take_while(|&b| b == b' ' || b == b'\t')
                                    .count();
                                if close_ind < fn_ind {
                                    stolen_impl_body = Some(StolenImplSnap {
                                        fn_start,
                                        body_open: tok_byte_start(cur),
                                        fn_def_idx,
                                        imp_id,
                                        mod_path: inline_mod_path.clone(),
                                        keep_defs_len: defs.len(),
                                        keep_imports_len: imports.len(),
                                        keep_includes_len: pending_includes.len(),
                                        keep_macros_len: pending_inline_macros.len(),
                                    });
                                }
                            }
                        }
                    }
                }
                Step::FloatSplit { .. } => {
                    tok_idx += 1;
                }
                Step::Error { .. } => {
                    had_parse_error = true;
                }
                Step::Exit => {
                    let end_tok = tok_idx;
                    let Some(frame) = stack.pop() else {
                        continue;
                    };
                    match frame.kind {
                        SyntaxKind::NAME => {
                            if let Some(parent) = stack.last_mut()
                                && parent.def_idx.is_some()
                                && parent.name.is_empty()
                                && frame.start_tok < end_tok
                            {
                                let txt = tok_text(frame.start_tok);
                                let ns = tok_byte_start(frame.start_tok);
                                let ne = tok_byte_end(frame.start_tok);
                                parent.name = txt.to_owned();
                                parent.name_span = Some((ns, ne.saturating_sub(ns)));
                            }
                        }
                        SyntaxKind::VISIBILITY => {
                            let vis = parse_vis_tokens(&input, frame.start_tok, end_tok);
                            if let Some(parent) = stack.last_mut() {
                                parent.vis = vis;
                            }
                        }
                        SyntaxKind::ATTR => {
                            let parsed_attr = parse_overlay_attr(
                                &src,
                                &input,
                                &tok_map,
                                &lexed,
                                frame.start_tok,
                                end_tok,
                            );
                            if parsed_attr.has_no_implicit_prelude && parsed_attr.is_inner {
                                if stack.len() == 1 && stack[0].kind == SyntaxKind::SOURCE_FILE {
                                    *file_no_implicit_prelude = true;
                                } else if stack.len() >= 2
                                    && stack[stack.len() - 1].kind == SyntaxKind::ITEM_LIST
                                    && stack[stack.len() - 2].kind == SyntaxKind::MODULE
                                {
                                    let m_idx = stack.len() - 2;
                                    stack[m_idx].no_implicit_prelude = true;
                                }
                            }
                            if let Some(expr) = parsed_attr.cfg_expr {
                                if parsed_attr.is_inner {
                                    if stack.len() == 1 && stack[0].kind == SyntaxKind::SOURCE_FILE
                                    {
                                        append_cfg_expr(file_cfg_expr, &expr);
                                    } else if stack.len() >= 2
                                        && stack[stack.len() - 1].kind == SyntaxKind::ITEM_LIST
                                        && stack[stack.len() - 2].kind == SyntaxKind::MODULE
                                    {
                                        let m_idx = stack.len() - 2;
                                        append_cfg_expr(&mut stack[m_idx].cfg_expr, &expr);
                                    }
                                } else if let Some(parent) = stack.last_mut()
                                    && (parent.def_idx.is_some()
                                        || parent.is_use
                                        || parent.is_extern_crate
                                        || parent.kind == SyntaxKind::MACRO_CALL)
                                {
                                    append_cfg_expr(&mut parent.cfg_expr, &expr);
                                }
                            }
                            if !parsed_attr.is_inner
                                && let Some(parent) = stack.last_mut()
                            {
                                if parent.kind == SyntaxKind::MACRO_RULES {
                                    if parsed_attr.has_macro_export {
                                        parent.vis = Visibility::Pub;
                                        parent.macro_export_cfg.clear();
                                    } else if let Some(cond) = parsed_attr.cfg_attr_macro_export
                                        && parent.vis != Visibility::Pub
                                    {
                                        parent.vis = Visibility::Pub;
                                        parent.macro_export_cfg = cond;
                                    }
                                } else if parent.kind == SyntaxKind::MODULE
                                    && parsed_attr.has_macro_use
                                {
                                    parent.is_macro_use = true;
                                }
                                if !parsed_attr.derive_traits.is_empty()
                                    && matches!(
                                        parent.kind,
                                        SyntaxKind::STRUCT | SyntaxKind::ENUM | SyntaxKind::UNION
                                    )
                                {
                                    parent.derive_traits.extend(parsed_attr.derive_traits);
                                }
                                if parsed_attr.has_pin_project
                                    && matches!(parent.kind, SyntaxKind::STRUCT | SyntaxKind::ENUM)
                                {
                                    parent.has_pin_project = true;
                                }
                            }
                            if stack.len() >= 3
                                && stack[stack.len() - 1].kind == SyntaxKind::PARAM
                                && stack[stack.len() - 2].kind == SyntaxKind::PARAM_LIST
                                && stack[stack.len() - 3].kind == SyntaxKind::FN
                                && (frame.start_tok..end_tok).any(|t| {
                                    input.kind_at(t) == SyntaxKind::IDENT
                                        && matches!(tok_text(t), "cfg" | "cfg_attr")
                                })
                            {
                                let fn_idx = stack.len() - 3;
                                stack[fn_idx].param_count_unknown = true;
                            }
                        }
                        SyntaxKind::PARAM => {
                            if stack.len() >= 2
                                && stack[stack.len() - 1].kind == SyntaxKind::PARAM_LIST
                                && stack[stack.len() - 2].kind == SyntaxKind::FN
                            {
                                let is_variadic = (frame.start_tok..end_tok)
                                    .any(|t| input.kind_at(t) == SyntaxKind::DOT3);
                                let fn_idx = stack.len() - 2;
                                if is_variadic || stack[fn_idx].param_count >= u8::MAX - 1 {
                                    stack[fn_idx].param_count_unknown = true;
                                } else {
                                    stack[fn_idx].param_count += 1;
                                }
                            }
                        }
                        SyntaxKind::USE if frame.is_use => {
                            let is_pub = frame.vis == Visibility::Pub;
                            let s_byte = tok_byte_start(frame.start_tok);
                            let e_byte = if end_tok > frame.start_tok {
                                tok_byte_end(end_tok - 1)
                            } else {
                                s_byte
                            };
                            if let Some(slice) = src.get(s_byte as usize..e_byte as usize) {
                                for imp in parse_use_statement_text(slice, is_pub) {
                                    let idx = imports.len();
                                    imports.push((inline_mod_path.clone(), imp));
                                    if !frame.cfg_expr.is_empty() {
                                        import_cfgs.insert(idx, frame.cfg_expr.clone());
                                    }
                                }
                            }
                        }
                        SyntaxKind::EXTERN_CRATE if frame.is_extern_crate => {
                            let is_pub = frame.vis == Visibility::Pub;
                            let s_byte = tok_byte_start(frame.start_tok);
                            let e_byte = if end_tok > frame.start_tok {
                                tok_byte_end(end_tok - 1)
                            } else {
                                s_byte
                            };
                            if let Some(slice) = src.get(s_byte as usize..e_byte as usize)
                                && let Some(imp) = parse_extern_crate_text(slice, is_pub)
                            {
                                let idx = imports.len();
                                imports.push((inline_mod_path.clone(), imp));
                                if !frame.cfg_expr.is_empty() {
                                    import_cfgs.insert(idx, frame.cfg_expr.clone());
                                }
                            }
                        }
                        SyntaxKind::MACRO_CALL => {
                            let at_mod_level = container_stack
                                .iter()
                                .all(|&(_, pk, _)| pk == DefKind::Module);
                            if at_mod_level && end_tok > frame.start_tok {
                                let s_byte = tok_byte_start(frame.start_tok);
                                let e_byte = tok_byte_end(end_tok - 1);
                                if let Some(slice) = src.get(s_byte as usize..e_byte as usize) {
                                    if let Some(inc_path) =
                                        resolve_overlay_include_path(slice, &path)
                                    {
                                        pending_includes.push((
                                            inline_mod_path.clone(),
                                            frame.cfg_expr.clone(),
                                            inc_path,
                                        ));
                                    } else if let Some((inner_s, inner_e)) =
                                        extract_overlay_pin_project_body(slice, s_byte)
                                    {
                                        pending_inline_macros.push(PendingInlineMacro {
                                            mod_prefix: inline_mod_path.clone(),
                                            cfg_expr: frame.cfg_expr.clone(),
                                            inner_start: inner_s,
                                            inner_end: inner_e,
                                            is_pin_project: true,
                                            is_pin_project_attr: false,
                                        });
                                    } else if let Some(resolver_cb) = macro_cfg_resolver
                                        && let Some((mpath, is_global, mut inner_s, inner_e)) =
                                            extract_overlay_curly_macro_body(slice, s_byte)
                                    {
                                        let short = mpath.last().map(String::as_str).unwrap_or("");
                                        if short == "feature"
                                            && let Some((meta_cfg, body_after_meta)) =
                                                strip_leading_inner_meta_attr(
                                                    &src, inner_s, inner_e,
                                                )
                                        {
                                            let mut c = frame.cfg_expr.clone();
                                            append_cfg_expr(&mut c, &meta_cfg);
                                            inner_s = body_after_meta;
                                            pending_inline_macros.push(PendingInlineMacro {
                                                mod_prefix: inline_mod_path.clone(),
                                                cfg_expr: c,
                                                inner_start: inner_s,
                                                inner_end: inner_e,
                                                is_pin_project: false,
                                                is_pin_project_attr: false,
                                            });
                                        } else if let Some(extra_cfg_opt) =
                                            resolver_cb(&mpath, is_global)
                                        {
                                            let mut c = frame.cfg_expr.clone();
                                            if let Some(ec) = extra_cfg_opt
                                                && !ec.is_empty()
                                            {
                                                append_cfg_expr(&mut c, &ec);
                                            }
                                            pending_inline_macros.push(PendingInlineMacro {
                                                mod_prefix: inline_mod_path.clone(),
                                                cfg_expr: c,
                                                inner_start: inner_s,
                                                inner_end: inner_e,
                                                is_pin_project: false,
                                                is_pin_project_attr: false,
                                            });
                                        }
                                    }
                                }
                            }
                        }
                        _ => {}
                    }

                    if let Some(d_idx) = frame.def_idx {
                        let dk = defs[d_idx as usize].kind;
                        if container_stack
                            .last()
                            .is_some_and(|&(id, _, _)| id == d_idx)
                        {
                            container_stack.pop();
                        }
                        if frame.is_mod_scope {
                            inline_mod_path.pop();
                        }
                        let sig_s_tok = frame.sig_start_tok.unwrap_or(frame.start_tok);
                        let span_start = tok_byte_start(sig_s_tok);
                        let span_end = if end_tok > sig_s_tok {
                            tok_byte_end(end_tok - 1)
                        } else {
                            span_start
                        };
                        let mut sig_e_tok = frame.sig_end_tok.unwrap_or(end_tok).min(end_tok);
                        if sig_e_tok > sig_s_tok
                            && sig_e_tok <= tok_map.len()
                            && input.kind_at(sig_e_tok - 1) == SyntaxKind::SEMICOLON
                        {
                            sig_e_tok -= 1;
                        }
                        let sig_end_byte = if sig_e_tok > sig_s_tok {
                            tok_byte_end(sig_e_tok - 1)
                        } else {
                            span_end
                        };
                        let signature = extract_sig(&src, span_start, sig_end_byte);
                        let (doc_start, doc_end) =
                            if frame.doc_start != u32::MAX && frame.doc_end > frame.doc_start {
                                (frame.doc_start, frame.doc_end)
                            } else {
                                (u32::MAX, 0)
                            };

                        let mut name = frame.name;
                        if dk == DefKind::Impl {
                            let hdr = parse_impl_header(&signature);
                            if name.is_empty() {
                                name = if let Some(ref th) = hdr.trait_head {
                                    format!("{th} for {}", hdr.self_type_head)
                                } else {
                                    hdr.self_type_head.clone()
                                };
                            }
                            let children: Vec<u32> = defs
                                .iter()
                                .filter(|d| d.parent_overlay == Some(d_idx))
                                .map(|d| d.idx)
                                .collect();
                            impls.push(OverlayImpl {
                                overlay_def_idx: d_idx,
                                signature: signature.clone(),
                                trait_head: hdr.trait_head.clone(),
                                trait_path: hdr.trait_path,
                                trait_is_global: hdr.trait_is_global,
                                self_type_head: hdr.self_type_head,
                                self_type_display: hdr.self_type_display,
                                is_inherent: hdr.trait_head.is_none(),
                                children,
                            });
                        } else if matches!(dk, DefKind::Struct | DefKind::Enum | DefKind::Union)
                            && !frame.derive_traits.is_empty()
                            && !name.is_empty()
                        {
                            // Preserve `#[derive(Clone, ...)]` trait impls in dirty overlays so
                            // dot/path completion never loses `clone`/`clone_from` when the defining
                            // file is edited!
                            for dt in frame.derive_traits {
                                let head = dt.rsplit("::").next().unwrap_or(&dt).trim().to_owned();
                                if head.is_empty() {
                                    continue;
                                }
                                let segs: Vec<String> = dt
                                    .trim_start_matches("::")
                                    .split("::")
                                    .map(|s| s.trim().to_owned())
                                    .filter(|s| !s.is_empty())
                                    .collect();
                                impls.push(OverlayImpl {
                                    overlay_def_idx: d_idx,
                                    signature: format!("impl {dt} for {name}"),
                                    trait_head: Some(head),
                                    trait_path: (!segs.is_empty()).then_some(segs),
                                    trait_is_global: dt.trim_start().starts_with("::"),
                                    self_type_head: name.clone(),
                                    self_type_display: name.clone(),
                                    is_inherent: false,
                                    children: Vec::new(),
                                });
                            }
                        }

                        if frame.has_pin_project
                            && matches!(dk, DefKind::Struct | DefKind::Enum)
                            && !name.is_empty()
                        {
                            let attr_start = tok_byte_start(frame.start_tok);
                            if span_end > attr_start {
                                pending_inline_macros.push(PendingInlineMacro {
                                    mod_prefix: inline_mod_path.clone(),
                                    cfg_expr: frame.cfg_expr.clone(),
                                    inner_start: attr_start,
                                    inner_end: span_end,
                                    is_pin_project: true,
                                    is_pin_project_attr: true,
                                });
                            }
                        }

                        let (ns, nl) = frame.name_span.unwrap_or((span_start, 0));
                        let slot = &mut defs[d_idx as usize];
                        slot.name = name;
                        slot.vis = frame.vis;
                        slot.signature = signature;
                        slot.doc_start = doc_start;
                        slot.doc_end = doc_end;
                        slot.span_start = span_start;
                        slot.span_len = span_end.saturating_sub(span_start);
                        slot.name_start = ns;
                        slot.name_len = nl;
                        slot.has_self_param = frame.has_self;
                        slot.param_count = (dk == DefKind::Fn && !frame.param_count_unknown)
                            .then_some(frame.param_count);
                        slot.is_outline_mod = dk == DefKind::Module && !frame.is_mod_scope;
                        slot.is_macro_use = frame.is_macro_use;
                        slot.no_implicit_prelude = frame.no_implicit_prelude;
                        if !frame.cfg_expr.is_empty() {
                            def_cfgs.insert(d_idx, frame.cfg_expr.into_boxed_str());
                        }
                        if !frame.macro_export_cfg.is_empty() {
                            def_macro_export_cfgs
                                .insert(d_idx, frame.macro_export_cfg.into_boxed_str());
                        }
                    }
                }
            }
        }

        // Cold recovery passes for mid-typing broken buffers (zero cost on valid Rust files).
        if allow_error_recovery {
            if let Some(SwallowedEofBody {
                fn_start,
                body_open,
                fn_def_idx,
                encl_impl,
                mod_path,
            }) = swallowed_eof_body
            {
                Self::recover_swallowed_eof_tail(
                    this,
                    edition,
                    fn_start,
                    body_open,
                    fn_def_idx,
                    encl_impl,
                    &mod_path,
                    None,
                    pending_includes,
                    pending_inline_macros,
                    macro_cfg_resolver,
                );
            } else if had_parse_error && let Some(snap) = stolen_impl_body {
                Self::recover_swallowed_eof_tail(
                    this,
                    edition,
                    snap.fn_start,
                    snap.body_open,
                    snap.fn_def_idx,
                    Some(snap.imp_id),
                    &snap.mod_path,
                    Some((
                        snap.keep_defs_len,
                        snap.keep_imports_len,
                        snap.keep_includes_len,
                        snap.keep_macros_len,
                    )),
                    pending_includes,
                    pending_inline_macros,
                    macro_cfg_resolver,
                );
            }
            if had_parse_error {
                Self::reattach_orphaned_self_methods(this);
            }
        }
    }

    /// Re-attach orphaned top-level `fn` defs that have a `self` parameter (`&self` / `&mut self` / `self`)
    /// back onto the immediately preceding `impl` block when a mid-typing extra `}` prematurely closed
    /// that `impl` block. Valid Rust never allows `self` parameters on free functions, so this is
    /// strictly sound with zero false positives.
    #[cold]
    #[inline(never)]
    fn reattach_orphaned_self_methods(this: &mut Self) {
        let mut last_impl: Option<(u32, Vec<String>)> = None;
        let mut newly_attached: Vec<(u32, u32)> = Vec::new();
        for d in &mut this.defs {
            if d.parent_overlay.is_some() {
                continue;
            }
            match d.kind {
                DefKind::Impl => {
                    last_impl = Some((d.idx, d.inline_mod_path.clone()));
                }
                DefKind::Fn if d.has_self_param => {
                    if let Some((imp_idx, ref imp_mod)) = last_impl
                        && *imp_mod == d.inline_mod_path
                    {
                        d.parent_overlay = Some(imp_idx);
                        newly_attached.push((imp_idx, d.idx));
                    }
                }
                DefKind::Struct
                | DefKind::Enum
                | DefKind::Union
                | DefKind::Trait
                | DefKind::Module => {
                    last_impl = None;
                }
                _ => {}
            }
        }
        for (imp_idx, fn_idx) in newly_attached {
            if let Some(imp) = this.impls.iter_mut().find(|i| i.overlay_def_idx == imp_idx)
                && !imp.children.contains(&fn_idx)
            {
                imp.children.push(fn_idx);
            }
        }
    }

    /// Salvage sibling `impl` methods and subsequent top-level declarations when an unclosed `{`
    /// inside a function body caused `parse_skeleton` to swallow the rest of the file into
    /// `Step::FnBodySkipped`. Strictly cold (never executes on balanced Rust files).
    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn recover_swallowed_eof_tail(
        this: &mut Self,
        edition: Edition,
        fn_start: u32,
        body_open: u32,
        fn_def_idx: Option<u32>,
        encl_impl: Option<u32>,
        mod_path: &[String],
        rollback_counts: Option<(usize, usize, usize, usize)>,
        pending_includes: &mut Vec<(Vec<String>, String, PathBuf)>,
        pending_inline_macros: &mut Vec<PendingInlineMacro>,
        macro_cfg_resolver: Option<&MacroCfgResolver<'_>>,
    ) {
        let src_arc = Arc::clone(&this.src);
        let src: &str = &src_arc;
        let fn_s = (fn_start as usize).min(src.len());
        let open_b = (body_open as usize).min(src.len());
        if open_b >= src.len() {
            return;
        }
        let fn_line_start = src[..fn_s].rfind('\n').map_or(0, |i| i + 1);
        let fn_indent = src[fn_line_start..fn_s]
            .bytes()
            .take_while(|&b| b == b' ' || b == b'\t')
            .count();

        let looks_like_item_header = |trimmed: &str| -> bool {
            trimmed.starts_with("pub ")
                || trimmed.starts_with("pub(")
                || trimmed.starts_with("fn ")
                || trimmed.starts_with("async fn ")
                || trimmed.starts_with("unsafe fn ")
                || trimmed.starts_with("const fn ")
                || trimmed.starts_with("struct ")
                || trimmed.starts_with("enum ")
                || trimmed.starts_with("union ")
                || trimmed.starts_with("trait ")
                || trimmed.starts_with("unsafe trait ")
                || trimmed.starts_with("impl ")
                || trimmed.starts_with("impl<")
                || trimmed.starts_with("unsafe impl")
                || trimmed.starts_with("type ")
                || trimmed.starts_with("const ")
                || trimmed.starts_with("static ")
                || trimmed.starts_with("mod ")
                || trimmed.starts_with("#[")
        };

        // Start scanning lines strictly AFTER the line containing `body_open`.
        let Some(first_nl) = src[open_b..].find('\n') else {
            return;
        };
        let scan_start = open_b + first_nl + 1;
        if scan_start >= src.len() {
            return;
        }

        let mut impl_sibling_start: Option<usize> = None;
        let mut top_tail_start: Option<usize> = None;
        let mut impl_close_byte: Option<usize> = None;

        let mut pos = scan_start;
        while pos < src.len() {
            let line_end = src[pos..].find('\n').map_or(src.len(), |i| pos + i);
            let line = &src[pos..line_end];
            let indent = line
                .bytes()
                .take_while(|&b| b == b' ' || b == b'\t')
                .count();
            let trimmed = line[indent..].trim_start();
            if !trimmed.is_empty() && !trimmed.starts_with("//") {
                if encl_impl.is_some() {
                    if indent < fn_indent && trimmed.starts_with('}') {
                        // Closing brace of the enclosing `impl` block!
                        impl_close_byte = Some(pos);
                        if line_end + 1 < src.len() {
                            top_tail_start = Some(line_end + 1);
                        }
                        break;
                    }
                    if indent < fn_indent && looks_like_item_header(trimmed) {
                        top_tail_start = Some(pos);
                        break;
                    }
                    if impl_sibling_start.is_none()
                        && indent == fn_indent
                        && looks_like_item_header(trimmed)
                    {
                        impl_sibling_start = Some(pos);
                    }
                } else if indent <= fn_indent && looks_like_item_header(trimmed) {
                    top_tail_start = Some(pos);
                    break;
                }
            }
            pos = if line_end < src.len() {
                line_end + 1
            } else {
                src.len()
            };
        }

        // If a stolen `impl` body corrupted items parsed after `impl_close_byte` (e.g.
        // `struct TSeq` / `impl TSeq` parsed inside an unclosed `impl Extractor`!), roll back
        // all post-broken-fn defs/impls/imports/macros so Step 1 & Step 2 re-parse them cleanly
        // at their true lexical scope!
        let mut recover_top_tail = rollback_counts.is_none();
        if let Some((keep_defs, keep_imports, keep_includes, keep_macros)) = rollback_counts
            && (impl_close_byte.is_some() || top_tail_start.is_some())
        {
            let keep_u32 = keep_defs as u32;
            if this.defs.len() > keep_defs {
                this.defs.truncate(keep_defs);
                this.def_cfgs.retain(|&k, _| k < keep_u32);
                this.def_macro_export_cfgs.retain(|&k, _| k < keep_u32);
            }
            this.impls.retain(|imp| imp.overlay_def_idx < keep_u32);
            for imp in &mut this.impls {
                imp.children.retain(|&c| c < keep_u32);
            }
            if this.imports.len() > keep_imports {
                this.imports.truncate(keep_imports);
                this.import_cfgs.retain(|&k, _| k < keep_imports);
            }
            if pending_includes.len() > keep_includes {
                pending_includes.truncate(keep_includes);
            }
            if pending_inline_macros.len() > keep_macros {
                pending_inline_macros.truncate(keep_macros);
            }
            recover_top_tail = true;
        }

        // Trim bloated spans on the broken fn (and enclosing impl when its `}` was located)
        // so salvaged sibling methods and subsequent top-level items are never overlapped.
        if let Some(fidx) = fn_def_idx
            && let Some(fdef) = this.defs.get_mut(fidx as usize)
            && let Some(trim_end) = impl_sibling_start
                .or(impl_close_byte)
                .or(top_tail_start)
                .filter(|&e| (e as u32) > fdef.span_start)
        {
            fdef.span_len = fdef.span_len.min((trim_end as u32) - fdef.span_start);
        }
        if let (Some(imp_idx), Some(close_b)) = (encl_impl, impl_close_byte)
            && let Some(idef) = this.defs.get_mut(imp_idx as usize)
            && (close_b as u32) >= idef.span_start
        {
            let target_len = (close_b as u32)
                .saturating_add(1)
                .saturating_sub(idef.span_start);
            if idef.span_len > target_len {
                idef.span_len = target_len;
            }
        }

        // 1. Recover sibling methods/consts/types inside the same enclosing `impl` block.
        if let (Some(imp_idx), Some(sib_start)) = (encl_impl, impl_sibling_start) {
            let sib_end = impl_close_byte.or(top_tail_start).unwrap_or(src.len());
            if sib_start < sib_end
                && let Some(imp_sig) = this.defs.get(imp_idx as usize).map(|d| d.signature.clone())
                && !imp_sig.is_empty()
            {
                let prefix = format!("{imp_sig} {{\n");
                let wrapped = format!("{prefix}{}\n}}", &src[sib_start..sib_end]);
                let prefix_len = prefix.len() as u32;
                let mut tmp_inc = Vec::new();
                let mut tmp_mac = Vec::new();
                let mut sub = Self {
                    path: this.path.clone(),
                    crate_id: this.crate_id,
                    file_id: this.file_id,
                    slot: this.slot,
                    owning_mod: this.owning_mod,
                    crate_name: this.crate_name.clone(),
                    base_module_path: this.base_module_path.clone(),
                    src: Arc::from(wrapped),
                    file_cfg_expr: String::new(),
                    file_no_implicit_prelude: false,
                    defs: Vec::new(),
                    def_cfgs: FxHashMap::default(),
                    def_macro_export_cfgs: FxHashMap::default(),
                    imports: Vec::new(),
                    import_cfgs: FxHashMap::default(),
                    impls: Vec::new(),
                    included_sources: Vec::new(),
                    shadowed_included_fids: Vec::new(),
                };
                Self::parse_body_into_inner(
                    &mut sub,
                    edition,
                    &mut tmp_inc,
                    &mut tmp_mac,
                    macro_cfg_resolver,
                    false,
                );
                let mut added_children: Vec<u32> = Vec::new();
                for mut d in sub.defs {
                    if d.parent_overlay != Some(0) {
                        continue;
                    }
                    let old_idx = d.idx;
                    let new_idx = this.defs.len() as u32;
                    d.idx = new_idx;
                    d.parent_overlay = Some(imp_idx);
                    d.span_start = d
                        .span_start
                        .saturating_sub(prefix_len)
                        .saturating_add(sib_start as u32);
                    d.name_start = d
                        .name_start
                        .saturating_sub(prefix_len)
                        .saturating_add(sib_start as u32);
                    if d.doc_start != u32::MAX {
                        d.doc_start = d
                            .doc_start
                            .saturating_sub(prefix_len)
                            .saturating_add(sib_start as u32);
                        d.doc_end = d
                            .doc_end
                            .saturating_sub(prefix_len)
                            .saturating_add(sib_start as u32);
                    }
                    d.inline_mod_path = mod_path.to_vec();
                    if this.defs.iter().any(|ex| {
                        ex.parent_overlay == Some(imp_idx)
                            && ex.span_start == d.span_start
                            && ex.name == d.name
                    }) {
                        continue;
                    }
                    if let Some(cfg) = sub.def_cfgs.remove(&old_idx) {
                        this.def_cfgs.insert(new_idx, cfg);
                    }
                    this.defs.push(d);
                    added_children.push(new_idx);
                }
                if !added_children.is_empty()
                    && let Some(imp) = this.impls.iter_mut().find(|i| i.overlay_def_idx == imp_idx)
                {
                    imp.children.extend(added_children);
                }
            }
        }

        // 2. Recover all top-level (or nested inline-module) items after the broken block.
        //    When inside inline `mod a { mod b { ...`, wrap `tail_slice` in synthetic
        //    `mod a { mod b {\n` so `parse_skeleton` naturally tracks closing `}` of inline
        //    modules instead of shoving post-module items into `mod_path`!
        if recover_top_tail
            && let Some(tail_s) = top_tail_start
            && tail_s < src.len()
        {
            let tail_slice = &src[tail_s..];
            let mut mod_prefix_src = String::new();
            for seg in mod_path {
                mod_prefix_src.push_str("mod ");
                mod_prefix_src.push_str(seg);
                mod_prefix_src.push_str(" { ");
            }
            if !mod_prefix_src.is_empty() {
                mod_prefix_src.push('\n');
            }
            let mod_prefix_len = mod_prefix_src.len() as u32;
            let sub_src: Arc<str> = if mod_prefix_src.is_empty() {
                Arc::from(tail_slice)
            } else {
                Arc::from(format!("{mod_prefix_src}{tail_slice}"))
            };
            let mut sub_inc = Vec::new();
            let mut sub_mac = Vec::new();
            let mut sub = Self {
                path: this.path.clone(),
                crate_id: this.crate_id,
                file_id: this.file_id,
                slot: this.slot,
                owning_mod: this.owning_mod,
                crate_name: this.crate_name.clone(),
                base_module_path: this.base_module_path.clone(),
                src: sub_src,
                file_cfg_expr: String::new(),
                file_no_implicit_prelude: false,
                defs: Vec::new(),
                def_cfgs: FxHashMap::default(),
                def_macro_export_cfgs: FxHashMap::default(),
                imports: Vec::new(),
                import_cfgs: FxHashMap::default(),
                impls: Vec::new(),
                included_sources: Vec::new(),
                shadowed_included_fids: Vec::new(),
            };
            Self::parse_body_into_inner(
                &mut sub,
                edition,
                &mut sub_inc,
                &mut sub_mac,
                macro_cfg_resolver,
                false,
            );
            let shift = tail_s as u32;
            let mut remap: Vec<Option<u32>> = vec![None; sub.defs.len()];
            for mut d in sub.defs {
                let old_idx = d.idx;
                if mod_prefix_len > 0 && d.span_start < mod_prefix_len {
                    // Map synthetic wrapper `mod <name>` back to its real `OverlayDef::idx` in `this.defs`.
                    let real_mod = this.defs.iter().rev().find_map(|ex| {
                        (ex.kind == DefKind::Module
                            && ex.name == d.name
                            && ex.inline_mod_path == d.inline_mod_path)
                            .then_some(ex.idx)
                    });
                    if let Some(slot) = remap.get_mut(old_idx as usize) {
                        *slot = real_mod;
                    }
                    continue;
                }
                let new_idx = this.defs.len() as u32;
                if let Some(slot) = remap.get_mut(old_idx as usize) {
                    *slot = Some(new_idx);
                }
                d.idx = new_idx;
                d.parent_overlay = d
                    .parent_overlay
                    .and_then(|p| remap.get(p as usize).copied().flatten());
                d.span_start = d
                    .span_start
                    .saturating_sub(mod_prefix_len)
                    .saturating_add(shift);
                d.name_start = d
                    .name_start
                    .saturating_sub(mod_prefix_len)
                    .saturating_add(shift);
                if d.doc_start != u32::MAX {
                    d.doc_start = d
                        .doc_start
                        .saturating_sub(mod_prefix_len)
                        .saturating_add(shift);
                    d.doc_end = d
                        .doc_end
                        .saturating_sub(mod_prefix_len)
                        .saturating_add(shift);
                }
                if let Some(cfg) = sub.def_cfgs.remove(&old_idx) {
                    this.def_cfgs.insert(new_idx, cfg);
                }
                if let Some(mc) = sub.def_macro_export_cfgs.remove(&old_idx) {
                    this.def_macro_export_cfgs.insert(new_idx, mc);
                }
                this.defs.push(d);
            }
            for (ii, (mp, imp)) in sub.imports.into_iter().enumerate() {
                let new_idx = this.imports.len();
                this.imports.push((mp, imp));
                if let Some(ic) = sub.import_cfgs.remove(&ii) {
                    this.import_cfgs.insert(new_idx, ic);
                }
            }
            for mut imp in sub.impls {
                let Some(new_imp_idx) = remap.get(imp.overlay_def_idx as usize).copied().flatten()
                else {
                    continue;
                };
                imp.overlay_def_idx = new_imp_idx;
                imp.children = imp
                    .children
                    .into_iter()
                    .filter_map(|c| remap.get(c as usize).copied().flatten())
                    .collect();
                this.impls.push(imp);
            }
            pending_includes.extend(sub_inc);
            for mut pm in sub_mac {
                pm.inner_start = pm
                    .inner_start
                    .saturating_sub(mod_prefix_len)
                    .saturating_add(shift);
                pm.inner_end = pm
                    .inner_end
                    .saturating_sub(mod_prefix_len)
                    .saturating_add(shift);
                pending_inline_macros.push(pm);
            }
        }
    }

    /// Unwrap unconditional item-defining macros like `pin_project! { pub struct Foo { ... } }`
    /// into live `OverlayDef`s with exact original file byte offsets (`source_file_idx = 0`).
    #[cold]
    #[inline(never)]
    fn expand_overlay_inline_macros(
        &mut self,
        pending: Vec<PendingInlineMacro>,
        edition: Edition,
        macro_cfg_resolver: Option<&MacroCfgResolver<'_>>,
        depth: u8,
    ) {
        if depth >= 4 {
            return;
        }
        let src_arc = Arc::clone(&self.src);
        for PendingInlineMacro {
            mod_prefix,
            cfg_expr: mac_cfg,
            inner_start,
            inner_end,
            is_pin_project,
            is_pin_project_attr,
        } in pending
        {
            let Some(body_slice) = src_arc.get(inner_start as usize..inner_end as usize) else {
                continue;
            };
            if !is_pin_project_attr {
                let mut child_includes: Vec<(Vec<String>, String, PathBuf)> = Vec::new();
                let mut child_inline_macros: Vec<PendingInlineMacro> = Vec::new();
                let mut child_of = Self {
                    path: self.path.clone(),
                    crate_id: self.crate_id,
                    file_id: self.file_id,
                    slot: self.slot,
                    owning_mod: self.owning_mod,
                    crate_name: self.crate_name.clone(),
                    base_module_path: self.base_module_path.clone(),
                    src: Arc::from(body_slice),
                    file_cfg_expr: String::new(),
                    file_no_implicit_prelude: false,
                    defs: Vec::new(),
                    def_cfgs: FxHashMap::default(),
                    def_macro_export_cfgs: FxHashMap::default(),
                    imports: Vec::new(),
                    import_cfgs: FxHashMap::default(),
                    impls: Vec::new(),
                    included_sources: Vec::new(),
                    shadowed_included_fids: Vec::new(),
                };
                Self::parse_body_into(
                    &mut child_of,
                    edition,
                    &mut child_includes,
                    &mut child_inline_macros,
                    macro_cfg_resolver,
                );
                let base_def = self.defs.len() as u32;
                for mut d in child_of.defs {
                    let old_idx = d.idx;
                    d.idx += base_def;
                    d.parent_overlay = d.parent_overlay.map(|p| p + base_def);
                    d.span_start = d.span_start.saturating_add(inner_start);
                    d.name_start = d.name_start.saturating_add(inner_start);
                    if d.doc_start != u32::MAX {
                        d.doc_start = d.doc_start.saturating_add(inner_start);
                        d.doc_end = d.doc_end.saturating_add(inner_start);
                    }
                    if !mod_prefix.is_empty() {
                        let mut mp = mod_prefix.clone();
                        mp.extend(d.inline_mod_path);
                        d.inline_mod_path = mp;
                    }
                    let child_cfg = child_of.def_cfgs.remove(&old_idx);
                    let mut c = mac_cfg.clone();
                    if let Some(ref dc) = child_cfg
                        && !dc.is_empty()
                    {
                        append_cfg_expr(&mut c, dc);
                    }
                    if !c.is_empty() {
                        self.def_cfgs.insert(d.idx, c.into_boxed_str());
                    }
                    if let Some(mc) = child_of.def_macro_export_cfgs.remove(&old_idx) {
                        self.def_macro_export_cfgs.insert(d.idx, mc);
                    }
                    d.source_file_idx = 0;
                    self.defs.push(d);
                }
                for (old_imp_idx, (mut imp_mod_path, imp)) in
                    child_of.imports.into_iter().enumerate()
                {
                    if !mod_prefix.is_empty() {
                        let mut mp = mod_prefix.clone();
                        mp.extend(imp_mod_path);
                        imp_mod_path = mp;
                    }
                    let new_imp_idx = self.imports.len();
                    self.imports.push((imp_mod_path, imp));
                    let child_icfg = child_of.import_cfgs.remove(&old_imp_idx);
                    let mut c = mac_cfg.clone();
                    if let Some(ref ic) = child_icfg
                        && !ic.is_empty()
                    {
                        append_cfg_expr(&mut c, ic);
                    }
                    if !c.is_empty() {
                        self.import_cfgs.insert(new_imp_idx, c);
                    }
                }
                for mut imp in child_of.impls {
                    imp.overlay_def_idx += base_def;
                    for c in &mut imp.children {
                        *c += base_def;
                    }
                    self.impls.push(imp);
                }

                if !child_inline_macros.is_empty() {
                    let remapped: Vec<PendingInlineMacro> = child_inline_macros
                        .into_iter()
                        .map(|mut pm| {
                            if !mod_prefix.is_empty() {
                                let mut mp = mod_prefix.clone();
                                mp.extend(pm.mod_prefix);
                                pm.mod_prefix = mp;
                            }
                            if !mac_cfg.is_empty() {
                                let mut c = mac_cfg.clone();
                                if !pm.cfg_expr.is_empty() {
                                    append_cfg_expr(&mut c, &pm.cfg_expr);
                                }
                                pm.cfg_expr = c;
                            }
                            pm.inner_start = pm.inner_start.saturating_add(inner_start);
                            pm.inner_end = pm.inner_end.saturating_add(inner_start);
                            pm
                        })
                        .collect();
                    self.expand_overlay_inline_macros(
                        remapped,
                        edition,
                        macro_cfg_resolver,
                        depth + 1,
                    );
                }
            }

            // Synthesize `pin_project!` / `#[pin_project]` projected types (`__PinProj_*`,
            // `#[project = ...]`, optional `#[project_ref = ...]`, optional `#[project_replace = ...]`)
            // and inherent `project()` / `project_ref()` / `project_replace()` methods via `rsym_mbe`.
            let synth_opt = if is_pin_project_attr {
                rsym_mbe::synthesize_pin_project_attr_defs(None, body_slice)
            } else if is_pin_project {
                rsym_mbe::synthesize_pin_project_defs(body_slice)
            } else {
                None
            };
            if let Some(synth_src) = synth_opt {
                let synth_slice = synth_src.trim();
                if !synth_slice.is_empty() {
                    let mut synth_includes: Vec<(Vec<String>, String, PathBuf)> = Vec::new();
                    let mut synth_inline_macros: Vec<PendingInlineMacro> = Vec::new();
                    let mut synth_of = Self {
                        path: self.path.clone(),
                        crate_id: self.crate_id,
                        file_id: self.file_id,
                        slot: self.slot,
                        owning_mod: self.owning_mod,
                        crate_name: self.crate_name.clone(),
                        base_module_path: self.base_module_path.clone(),
                        src: Arc::from(synth_slice),
                        file_cfg_expr: String::new(),
                        file_no_implicit_prelude: false,
                        defs: Vec::new(),
                        def_cfgs: FxHashMap::default(),
                        def_macro_export_cfgs: FxHashMap::default(),
                        imports: Vec::new(),
                        import_cfgs: FxHashMap::default(),
                        impls: Vec::new(),
                        included_sources: Vec::new(),
                        shadowed_included_fids: Vec::new(),
                    };
                    Self::parse_body_into(
                        &mut synth_of,
                        edition,
                        &mut synth_includes,
                        &mut synth_inline_macros,
                        None,
                    );
                    let synth_base = self.defs.len() as u32;
                    for mut d in synth_of.defs {
                        let old_idx = d.idx;
                        d.idx += synth_base;
                        d.parent_overlay = d.parent_overlay.map(|p| p + synth_base);
                        d.span_start = inner_start;
                        d.span_len = inner_end.saturating_sub(inner_start);
                        d.name_start = inner_start;
                        d.name_len = 0;
                        d.doc_start = u32::MAX;
                        d.doc_end = u32::MAX;
                        if !mod_prefix.is_empty() {
                            let mut mp = mod_prefix.clone();
                            mp.extend(d.inline_mod_path);
                            d.inline_mod_path = mp;
                        }
                        let child_cfg = synth_of.def_cfgs.remove(&old_idx);
                        let mut c = mac_cfg.clone();
                        if let Some(ref dc) = child_cfg
                            && !dc.is_empty()
                        {
                            append_cfg_expr(&mut c, dc);
                        }
                        if !c.is_empty() {
                            self.def_cfgs.insert(d.idx, c.into_boxed_str());
                        }
                        d.source_file_idx = 0;
                        self.defs.push(d);
                    }
                    for mut imp in synth_of.impls {
                        imp.overlay_def_idx += synth_base;
                        for c in &mut imp.children {
                            *c += synth_base;
                        }
                        self.impls.push(imp);
                    }
                }
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn expand_overlay_includes(
        &mut self,
        pending: Vec<(Vec<String>, String, PathBuf)>,
        edition: Edition,
        visited: &mut FxHashSet<PathBuf>,
        depth: u8,
    ) {
        if depth >= 4 {
            return;
        }
        for (mod_prefix, inc_cfg, inc_path) in pending {
            let canon = rsym_store::canonicalize_clean(&inc_path);
            if !visited.insert(canon.clone()) {
                continue;
            }
            let Ok(md) = std::fs::metadata(&canon) else {
                continue;
            };
            if !md.is_file() || md.len() > 2 * 1024 * 1024 {
                continue;
            }
            let Ok(raw) = std::fs::read_to_string(&canon) else {
                continue;
            };
            let inc_src: Arc<str> = Arc::from(raw);
            let mut child_includes: Vec<(Vec<String>, String, PathBuf)> = Vec::new();
            let mut child_of = Self {
                path: canon.clone(),
                crate_id: self.crate_id,
                file_id: self.file_id,
                slot: ((self.file_id as u32) % OVERLAY_SLOT_MOD) as u16,
                owning_mod: self.owning_mod,
                crate_name: self.crate_name.clone(),
                base_module_path: self.base_module_path.clone(),
                src: Arc::clone(&inc_src),
                file_cfg_expr: String::new(),
                file_no_implicit_prelude: false,
                defs: Vec::new(),
                def_cfgs: FxHashMap::default(),
                def_macro_export_cfgs: FxHashMap::default(),
                imports: Vec::new(),
                import_cfgs: FxHashMap::default(),
                impls: Vec::new(),
                included_sources: Vec::new(),
                shadowed_included_fids: Vec::new(),
            };
            let mut child_inline_macros: Vec<PendingInlineMacro> = Vec::new();
            Self::parse_body_into(
                &mut child_of,
                edition,
                &mut child_includes,
                &mut child_inline_macros,
                None,
            );

            let src_idx = (self.included_sources.len() + 1) as u16;
            self.included_sources.push((canon, inc_src));
            let base_def = self.defs.len() as u32;
            let mut combined_cfg = inc_cfg.clone();
            if !child_of.file_cfg_expr.is_empty() {
                append_cfg_expr(&mut combined_cfg, &child_of.file_cfg_expr);
            }
            for mut d in child_of.defs {
                let old_idx = d.idx;
                d.idx += base_def;
                d.parent_overlay = d.parent_overlay.map(|p| p + base_def);
                if !mod_prefix.is_empty() {
                    let mut mp = mod_prefix.clone();
                    mp.extend(d.inline_mod_path);
                    d.inline_mod_path = mp;
                }
                let child_cfg = child_of.def_cfgs.remove(&old_idx);
                let mut c = combined_cfg.clone();
                if let Some(ref dc) = child_cfg
                    && !dc.is_empty()
                {
                    append_cfg_expr(&mut c, dc);
                }
                if !c.is_empty() {
                    self.def_cfgs.insert(d.idx, c.into_boxed_str());
                }
                if let Some(mc) = child_of.def_macro_export_cfgs.remove(&old_idx) {
                    self.def_macro_export_cfgs.insert(d.idx, mc);
                }
                d.source_file_idx = src_idx;
                self.defs.push(d);
            }
            for (i_idx, (mut imp_mp, imp)) in child_of.imports.into_iter().enumerate() {
                if !mod_prefix.is_empty() {
                    let mut mp = mod_prefix.clone();
                    mp.extend(imp_mp);
                    imp_mp = mp;
                }
                let new_idx = self.imports.len();
                self.imports.push((imp_mp, imp));
                let mut c = combined_cfg.clone();
                if let Some(ic) = child_of.import_cfgs.get(&i_idx)
                    && !ic.is_empty()
                {
                    append_cfg_expr(&mut c, ic);
                }
                if !c.is_empty() {
                    self.import_cfgs.insert(new_idx, c);
                }
            }
            for mut im in child_of.impls {
                im.overlay_def_idx += base_def;
                for ch in &mut im.children {
                    *ch += base_def;
                }
                self.impls.push(im);
            }
            if !child_includes.is_empty() {
                let nested: Vec<(Vec<String>, String, PathBuf)> = child_includes
                    .into_iter()
                    .map(|(mut mp, mut cfg, p)| {
                        if !mod_prefix.is_empty() {
                            let mut full = mod_prefix.clone();
                            full.extend(mp);
                            mp = full;
                        }
                        if !combined_cfg.is_empty() {
                            let mut full_cfg = combined_cfg.clone();
                            if !cfg.is_empty() {
                                append_cfg_expr(&mut full_cfg, &cfg);
                            }
                            cfg = full_cfg;
                        }
                        (mp, cfg, p)
                    })
                    .collect();
                self.expand_overlay_includes(nested, edition, visited, depth + 1);
            }
        }
    }

    pub(crate) fn source_for_def(&self, def: &OverlayDef) -> (&Path, &str) {
        if def.source_file_idx > 0
            && let Some((p, s)) = self
                .included_sources
                .get((def.source_file_idx - 1) as usize)
        {
            return (p.as_path(), s.as_ref());
        }
        (self.path.as_path(), self.src.as_ref())
    }

    /// Compute the inline module path containing `byte_offset` in this overlay file.
    pub fn inline_mod_path_at(&self, byte_offset: u32) -> Vec<String> {
        let mut mods: Vec<(&OverlayDef, u32)> = self
            .defs
            .iter()
            .filter(|d| {
                if d.source_file_idx != 0 || d.kind != DefKind::Module || d.is_outline_mod {
                    return false;
                }
                let end = d.span_start.saturating_add(d.span_len);
                byte_offset >= d.span_start
                    && (byte_offset < end
                        || (byte_offset == end
                            && end > d.span_start
                            && self.src.as_bytes().get(end as usize - 1) != Some(&b'}')))
            })
            .map(|d| (d, d.span_len))
            .collect();
        // Sort outermost to innermost (descending span_len)
        rsym_store::sort_unstable_by_cmp(&mut mods, |a, b| b.1.cmp(&a.1));
        mods.into_iter().map(|(d, _)| d.name.clone()).collect()
    }

    /// Return the innermost inline `mod` definition containing `byte_offset` in this overlay file.
    pub fn innermost_inline_mod_at(&self, byte_offset: u32) -> Option<&OverlayDef> {
        self.defs
            .iter()
            .filter(|d| {
                if d.source_file_idx != 0 || d.kind != DefKind::Module || d.is_outline_mod {
                    return false;
                }
                let end = d.span_start.saturating_add(d.span_len);
                byte_offset >= d.span_start
                    && (byte_offset < end
                        || (byte_offset == end
                            && end > d.span_start
                            && self.src.as_bytes().get(end as usize - 1) != Some(&b'}')))
            })
            .min_by_key(|d| d.span_len)
    }

    /// Find an item declared directly in `inline_path` matching `name`.
    pub fn find_item_in_mod(&self, inline_path: &[String], name: &str) -> Vec<&OverlayDef> {
        let target = strip_raw_ident(name);
        self.defs
            .iter()
            .filter(|d| {
                !matches!(d.kind, DefKind::Impl | DefKind::Field | DefKind::Variant)
                    && d.parent_overlay
                        .is_none_or(|p| self.defs[p as usize].kind == DefKind::Module)
                    && d.inline_mod_path == inline_path
                    && strip_raw_ident(&d.name) == target
            })
            .collect()
    }

    /// Find `#[macro_export] macro_rules!` items declared in nested submodules of this file
    /// (which Rust hoists to the crate root `MOD_ROOT`).
    pub fn find_hoisted_macro_exports(&self, name: &str) -> Vec<&OverlayDef> {
        let target = strip_raw_ident(name);
        self.defs
            .iter()
            .filter(|d| {
                d.kind == DefKind::MacroRules
                    && d.vis == Visibility::Pub
                    && !d.inline_mod_path.is_empty()
                    && strip_raw_ident(&d.name) == target
            })
            .collect()
    }

    /// Find textual `macro_rules!` / `macro` definitions visible in `inline_path` (including
    /// macros inside `#[macro_use] mod` children hoisted up into `inline_path`), in source order.
    pub fn find_textual_macros_in_mod(
        &self,
        inline_path: &[String],
        name: &str,
        max_byte_offset: Option<u32>,
    ) -> Vec<&OverlayDef> {
        let target = strip_raw_ident(name);
        let mut out = Vec::new();
        for d in &self.defs {
            if !matches!(d.kind, DefKind::MacroRules | DefKind::MacroDef)
                || strip_raw_ident(&d.name) != target
            {
                continue;
            }
            if let Some(max_off) = max_byte_offset
                && d.span_start >= max_off
            {
                continue;
            }
            if d.inline_mod_path == inline_path {
                out.push(d);
                continue;
            }
            // Check if `d` is inside a chain of `#[macro_use] mod` children rooted at `inline_path`.
            if d.inline_mod_path.len() > inline_path.len()
                && d.inline_mod_path.starts_with(inline_path)
            {
                let mut cur_parent = d.parent_overlay;
                let mut all_macro_use = true;
                let mut reached_target_mod = false;
                while let Some(pidx) = cur_parent {
                    let pdef = &self.defs[pidx as usize];
                    if pdef.kind != DefKind::Module {
                        all_macro_use = false;
                        break;
                    }
                    if !pdef.is_macro_use {
                        all_macro_use = false;
                        break;
                    }
                    if pdef.inline_mod_path == inline_path {
                        reached_target_mod = true;
                        break;
                    }
                    cur_parent = pdef.parent_overlay;
                }
                if all_macro_use && reached_target_mod {
                    out.push(d);
                }
            }
        }
        rsym_store::sort_unstable_by_cmp(&mut out, |a, b| a.span_start.cmp(&b.span_start));
        out
    }

    /// Find an item declared inside this file whose name token contains `byte_offset`.
    pub fn find_def_at_offset(&self, byte_offset: u32, name: &str) -> Option<&OverlayDef> {
        let target = strip_raw_ident(name);
        // 1. Exact name-token span match first (avoids matching enclosing `fn foo` when cursor is on a local `foo` inside its body!).
        if let Some(exact) = self
            .defs
            .iter()
            .filter(|d| {
                d.source_file_idx == 0
                    && strip_raw_ident(&d.name) == target
                    && d.name_len > 0
                    && byte_offset >= d.name_start
                    && byte_offset <= d.name_start.saturating_add(d.name_len)
            })
            .min_by_key(|d| d.span_len)
        {
            return Some(exact);
        }
        // 2. Fallback for unnamed items (`impl`) or synthetic spans without `name_len`.
        self.defs
            .iter()
            .filter(|d| {
                d.source_file_idx == 0
                    && strip_raw_ident(&d.name) == target
                    && d.name_len == 0
                    && byte_offset >= d.span_start
                    && byte_offset <= d.span_start.saturating_add(d.span_len.max(1))
            })
            .min_by_key(|d| d.span_len)
    }

    /// Find the innermost enclosing `impl` or `trait` def index at `byte_offset`.
    pub fn enclosing_impl_or_trait_at(&self, byte_offset: u32) -> Option<u32> {
        self.defs
            .iter()
            .filter(|d| {
                d.source_file_idx == 0
                    && matches!(d.kind, DefKind::Impl | DefKind::Trait)
                    && byte_offset >= d.span_start
                    && byte_offset < d.span_start.saturating_add(d.span_len)
            })
            .min_by_key(|d| d.span_len)
            .map(|d| pack_overlay_local_def(self.slot, d.idx))
    }

    /// Find the innermost enclosing `fn` def index at `byte_offset`.
    pub fn enclosing_fn_at(&self, byte_offset: u32) -> Option<&OverlayDef> {
        self.defs
            .iter()
            .filter(|d| {
                d.source_file_idx == 0
                    && d.kind == DefKind::Fn
                    && byte_offset >= d.span_start
                    && byte_offset < d.span_start.saturating_add(d.span_len)
            })
            .min_by_key(|d| d.span_len)
    }

    /// Find direct children of an overlay container def (`struct` fields, `enum` variants, `trait`/`impl` items).
    pub fn children_of(&self, parent_idx: u32) -> Vec<&OverlayDef> {
        self.defs
            .iter()
            .filter(|d| d.parent_overlay == Some(parent_idx))
            .collect()
    }

    /// Optional `#[cfg(...)]` expression guarding `self.imports[idx]`.
    #[inline]
    pub fn import_cfg(&self, idx: usize) -> Option<&str> {
        self.import_cfgs.get(&idx).map(String::as_str)
    }

    /// Return `true` iff `#![no_implicit_prelude]` applies to `inline_path` (either at file root
    /// or on any enclosing inline module along `inline_path`).
    pub fn is_no_implicit_prelude(&self, inline_path: &[String]) -> bool {
        if self.file_no_implicit_prelude {
            return true;
        }
        if inline_path.is_empty() {
            return false;
        }
        self.defs.iter().any(|d| {
            d.kind == DefKind::Module
                && d.no_implicit_prelude
                && d.inline_mod_path.len() < inline_path.len()
                && inline_path.starts_with(&d.inline_mod_path)
                && inline_path[d.inline_mod_path.len()] == d.name
        })
    }

    /// Find imports in `inline_path` along with their index into `self.imports` (for `#[cfg]` lookup).
    pub fn imports_with_idx_in_mod<'a>(
        &'a self,
        inline_path: &'a [String],
    ) -> impl Iterator<Item = (usize, &'a ParsedImport)> {
        self.imports
            .iter()
            .enumerate()
            .filter(move |(_, (mp, _))| mp.as_slice() == inline_path)
            .map(|(idx, (_, imp))| (idx, imp))
    }

    /// Find imports active in `inline_path`.
    pub fn imports_in_mod<'a>(
        &'a self,
        inline_path: &'a [String],
    ) -> impl Iterator<Item = &'a ParsedImport> {
        self.imports
            .iter()
            .filter(move |(mp, _)| mp.as_slice() == inline_path)
            .map(|(_, imp)| imp)
    }

    /// Format an `OverlayDef` as a public `ResolvedDef`.
    pub fn to_resolved_def(&self, def: &OverlayDef) -> ResolvedDef {
        let (def_path, def_src) = self.source_for_def(def);
        let line_idx = LineIndex::new(def_src);
        let (line, col) = line_idx.line_col(def.span_start);
        let (end_line, end_col) = line_idx.line_col(def.span_start.saturating_add(def.span_len));
        let module_path = if def.inline_mod_path.is_empty() {
            self.base_module_path.clone()
        } else {
            format!(
                "{}::{}",
                self.base_module_path,
                def.inline_mod_path.join("::")
            )
        };
        ResolvedDef {
            crate_name: self.crate_name.clone(),
            crate_id: self.crate_id,
            local_def: pack_overlay_local_def(self.slot, def.idx),
            name: def.name.clone(),
            kind: def.kind.as_str().to_owned(),
            visibility: def.vis.as_str().to_owned(),
            signature: def.signature.clone(),
            module_path,
            location: Location {
                file: def_path.to_string_lossy().into_owned(),
                line,
                col,
                end_line,
                end_col,
                byte_start: def.span_start,
                byte_len: def.span_len,
            },
        }
    }

    /// Format an `OverlayImpl` as a public `ImplInfo`.
    pub fn to_impl_info(&self, imp: &OverlayImpl) -> ImplInfo {
        let def = &self.defs[imp.overlay_def_idx as usize];
        let (def_path, def_src) = self.source_for_def(def);
        let line_idx = LineIndex::new(def_src);
        let (line, col) = line_idx.line_col(def.span_start);
        let (end_line, end_col) = line_idx.line_col(def.span_start.saturating_add(def.span_len));
        ImplInfo {
            crate_name: self.crate_name.clone(),
            signature: imp.signature.clone(),
            trait_name: imp.trait_head.clone(),
            self_type: if imp.self_type_display.is_empty() {
                imp.self_type_head.clone()
            } else {
                imp.self_type_display.clone()
            },
            is_inherent: imp.is_inherent,
            location: Location {
                file: def_path.to_string_lossy().into_owned(),
                line,
                col,
                end_line,
                end_col,
                byte_start: def.span_start,
                byte_len: def.span_len,
            },
        }
    }

    /// Build a hierarchical `OutlineNode` tree, filtering `#[cfg(...)]` items against
    /// `active_cfg` when provided (`None` includes all items regardless of `#[cfg]`).
    pub fn to_outline_with_cfg(
        &self,
        pub_only: bool,
        active_cfg: Option<&rsym_cfg::CfgOptions>,
    ) -> Vec<OutlineNode> {
        match active_cfg {
            Some(cfg) => self.to_outline_with_predicate(pub_only, |expr| cfg.eval_str(expr)),
            None => self.to_outline_with_predicate(pub_only, |_| true),
        }
    }

    /// Build a hierarchical `OutlineNode` tree filtering each item's `#[cfg(...)]` via `is_cfg_active`.
    pub fn to_outline_with_predicate<F>(&self, pub_only: bool, is_cfg_active: F) -> Vec<OutlineNode>
    where
        F: Fn(&str) -> bool,
    {
        if !self.file_cfg_expr.is_empty() && !is_cfg_active(&self.file_cfg_expr) {
            return Vec::new();
        }
        let line_idx = LineIndex::new(&self.src);
        let mut by_parent: FxHashMap<Option<u32>, Vec<u32>> = FxHashMap::default();
        for d in &self.defs {
            if d.source_file_idx != 0 {
                continue;
            }
            by_parent.entry(d.parent_overlay).or_default().push(d.idx);
        }
        fn build_node(
            of: &OverlayFile,
            by_parent: &FxHashMap<Option<u32>, Vec<u32>>,
            line_idx: &LineIndex,
            idx: u32,
            pub_only: bool,
            is_cfg_active: &dyn Fn(&str) -> bool,
        ) -> Option<OutlineNode> {
            let d = of.defs.get(idx as usize)?;
            let cfg_expr = of.def_cfg_expr(d.idx);
            if !cfg_expr.is_empty() && !is_cfg_active(cfg_expr) {
                return None;
            }
            let mut children = Vec::new();
            if let Some(cids) = by_parent.get(&Some(idx)) {
                for &cid in cids {
                    let child_pub = pub_only
                        && !matches!(d.kind, DefKind::Enum | DefKind::Trait)
                        && !(d.kind == DefKind::Impl
                            && of
                                .defs
                                .get(cid as usize)
                                .is_some_and(|cd| cd.is_trait_impl_item));
                    if let Some(cn) =
                        build_node(of, by_parent, line_idx, cid, child_pub, is_cfg_active)
                    {
                        children.push(cn);
                    }
                }
            }
            // Include nested `fn` declarations inside function bodies (`fn caller() { fn nested() {} }`)
            // identically across cold, indexed, and dirty outlines (fast O(1) `"fn "` pre-filter!).
            if d.kind == DefKind::Fn && d.span_len > 0 {
                let nested = extract_nested_fns_in_body(
                    &of.src,
                    d.span_start,
                    d.span_start.saturating_add(d.span_len),
                    pub_only,
                    line_idx,
                    is_cfg_active,
                );
                children.extend(nested);
            }
            if pub_only {
                let keep = match d.kind {
                    DefKind::Impl => {
                        parse_impl_header(&d.signature).trait_head.is_some() || !children.is_empty()
                    }
                    DefKind::Variant => true,
                    _ => d.vis.is_pub_any(),
                };
                if !keep {
                    return None;
                }
            }
            let name = if d.name.is_empty() && d.kind == DefKind::Impl {
                if !d.signature.is_empty() {
                    d.signature.clone()
                } else {
                    "impl".to_owned()
                }
            } else {
                d.name.clone()
            };
            if name.is_empty() {
                return None;
            }
            let span_start = d.span_start;
            let span_end = d.span_start.saturating_add(d.span_len);
            let (name_start, name_len) = if d.name_len > 0
                && d.name_start >= span_start
                && d.name_start.saturating_add(d.name_len) <= span_end
            {
                (d.name_start, d.name_len)
            } else {
                (span_start, 0)
            };
            let (line, _) = line_idx.line_col(span_start);
            let (end_line, _) = line_idx.line_col(span_end);
            Some(OutlineNode {
                name,
                kind: d.kind.as_str().to_owned(),
                visibility: d.vis.as_str().to_owned(),
                signature: d.signature.clone(),
                line,
                end_line,
                span_start,
                span_end,
                name_start,
                name_len,
                children,
            })
        }
        let mut roots = Vec::new();
        if let Some(top) = by_parent.get(&None) {
            for &idx in top {
                if let Some(n) =
                    build_node(self, &by_parent, &line_idx, idx, pub_only, &is_cfg_active)
                {
                    roots.push(n);
                }
            }
        }
        roots
    }

    pub fn global_def_id(&self, def_idx: u32) -> GlobalDefId {
        GlobalDefId {
            crate_id: self.crate_id,
            local_def: pack_overlay_local_def(self.slot, def_idx),
        }
    }
}

/// Collection of thin live overlays for currently open unsaved editor files (typically 0–5 files).
#[derive(Default, Clone, Debug)]
pub struct DirtyOverlay {
    by_file: FxHashMap<(u16, u16), Arc<OverlayFile>>,
    by_mod: FxHashMap<(u16, u32), Vec<Arc<OverlayFile>>>,
    file_slots: FxHashMap<(u16, u16), u16>,
    slot_to_file: Vec<Option<(u16, u16)>>,
    /// Reference-counted `(crate_id, included_file_id)` entries for disk `FILE_FLAG_INCLUDED`
    /// shard files owned by currently dirty buffers in `by_file`.
    shadowed_included: FxHashMap<(u16, u16), u16>,
}

impl DirtyOverlay {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.by_file.is_empty()
    }

    fn allocate_slot(&mut self, key: (u16, u16), file_id: u16, preferred_slot: Option<u16>) -> u16 {
        if let Some(&existing) = self.file_slots.get(&key) {
            return existing;
        }
        if let Some(pref) = preferred_slot {
            let idx = pref as usize;
            if idx < OVERLAY_SLOT_MOD as usize
                && self.slot_to_file.get(idx).copied().flatten().is_none()
            {
                if idx >= self.slot_to_file.len() {
                    self.slot_to_file.resize(idx + 1, None);
                }
                self.slot_to_file[idx] = Some(key);
                return pref;
            }
        }
        if let Some(free) = self.slot_to_file.iter().position(Option::is_none) {
            self.slot_to_file[free] = Some(key);
            free as u16
        } else {
            let s = self.slot_to_file.len();
            if s < OVERLAY_SLOT_MOD as usize {
                self.slot_to_file.push(Some(key));
                s as u16
            } else {
                ((file_id as u32) % OVERLAY_SLOT_MOD) as u16
            }
        }
    }

    fn update_shadowed_included(&mut self, old: Option<&OverlayFile>, new: &OverlayFile) {
        if let Some(prev) = old {
            for &fid in &prev.shadowed_included_fids {
                if let Some(cnt) = self.shadowed_included.get_mut(&(prev.crate_id, fid)) {
                    *cnt = cnt.saturating_sub(1);
                    if *cnt == 0 {
                        self.shadowed_included.remove(&(prev.crate_id, fid));
                    }
                }
            }
        }
        for &fid in &new.shadowed_included_fids {
            *self
                .shadowed_included
                .entry((new.crate_id, fid))
                .or_insert(0) += 1;
        }
    }

    pub fn insert(&mut self, mut file: Arc<OverlayFile>) {
        let key = (file.crate_id, file.file_id);
        let mod_key = (file.crate_id, file.owning_mod);
        let slot = self.allocate_slot(key, file.file_id, None);
        if file.slot != slot {
            Arc::make_mut(&mut file).slot = slot;
        }
        self.file_slots.insert(key, slot);
        let prev = self.by_file.insert(key, Arc::clone(&file));
        self.update_shadowed_included(prev.as_deref(), &file);
        let bucket = self.by_mod.entry(mod_key).or_default();
        bucket.retain(|f| f.file_id != file.file_id);
        bucket.push(file);
    }

    /// Insert an `OverlayFile` while updating `file` in-place (using copy-on-write only if its
    /// assigned dense slot changes), allowing callers that cache `Arc<OverlayFile>` per open
    /// document to share unchanged parsed files across `DirtyOverlay` rebuilds with zero deep
    /// cloning.
    ///
    /// Pass `prefer_existing_slot = true` for already-slotted cached files and `false` for
    /// freshly parsed files whose initial `slot` has not yet been densely assigned.
    pub fn insert_shared(&mut self, file: &mut Arc<OverlayFile>, prefer_existing_slot: bool) {
        let key = (file.crate_id, file.file_id);
        let mod_key = (file.crate_id, file.owning_mod);
        let preferred = prefer_existing_slot.then_some(file.slot);
        let slot = self.allocate_slot(key, file.file_id, preferred);
        if file.slot != slot {
            Arc::make_mut(file).slot = slot;
        }
        self.file_slots.insert(key, slot);
        let prev = self.by_file.insert(key, Arc::clone(file));
        self.update_shadowed_included(prev.as_deref(), file);
        let bucket = self.by_mod.entry(mod_key).or_default();
        bucket.retain(|f| f.file_id != file.file_id);
        bucket.push(Arc::clone(file));
    }

    pub fn get(&self, crate_id: u16, file_id: u16) -> Option<&Arc<OverlayFile>> {
        self.by_file.get(&(crate_id, file_id))
    }

    pub fn files_in_mod(&self, crate_id: u16, mod_id: u32) -> &[Arc<OverlayFile>] {
        self.by_mod
            .get(&(crate_id, mod_id))
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    pub fn all_files(&self) -> impl Iterator<Item = &Arc<OverlayFile>> {
        self.by_file.values()
    }

    pub fn find_by_path(&self, path: &Path) -> Option<&Arc<OverlayFile>> {
        if let Some(found) = self.by_file.values().find(|f| f.path == path) {
            return Some(found);
        }
        if self.by_file.is_empty() {
            return None;
        }
        let canon = std::fs::canonicalize(path)
            .map(rsym_store::strip_windows_verbatim)
            .ok()?;
        self.by_file.values().find(|f| {
            f.path == canon
                || std::fs::canonicalize(&f.path)
                    .map(rsym_store::strip_windows_verbatim)
                    .ok()
                    .as_deref()
                    == Some(canon.as_path())
        })
    }

    pub fn is_file_dirty(&self, crate_id: u16, file_id: u16) -> bool {
        self.by_file.contains_key(&(crate_id, file_id))
            || (!self.shadowed_included.is_empty()
                && self.shadowed_included.contains_key(&(crate_id, file_id)))
    }

    /// Return `true` when an indexed shard `DefRecord` in `(crate_id, file_id)` must be shadowed
    /// because that file (or the dirty primary file that previously `include!()`d it) currently
    /// has a live unsaved `OverlayFile` replacing its declarations.
    ///
    /// Preserves out-of-line `mod foo;` shard links while `mod foo;` still exists in the dirty
    /// buffer (so `foo::Item` continues navigating into `foo.rs`), while immediately hiding
    /// deleted/renamed items, deleted `include!()` targets, and deleted `mod foo;` declarations.
    pub fn shadows_shard_def(
        &self,
        crate_id: u16,
        file_id: u16,
        kind: DefKind,
        is_outline_mod: bool,
        name: &str,
    ) -> bool {
        if let Some(of) = self.by_file.get(&(crate_id, file_id)) {
            if kind == DefKind::Module && is_outline_mod {
                let target = strip_raw_ident(name);
                let still_declared = of.defs.iter().any(|d| {
                    d.kind == DefKind::Module
                        && d.is_outline_mod
                        && strip_raw_ident(&d.name) == target
                });
                return !still_declared;
            }
            return true;
        }
        if !self.shadowed_included.is_empty()
            && self.shadowed_included.contains_key(&(crate_id, file_id))
        {
            if kind == DefKind::Module && is_outline_mod {
                let target = strip_raw_ident(name);
                let still_declared = self.by_file.values().any(|of| {
                    of.crate_id == crate_id
                        && of.shadowed_included_fids.contains(&file_id)
                        && of.defs.iter().any(|d| {
                            d.kind == DefKind::Module
                                && d.is_outline_mod
                                && strip_raw_ident(&d.name) == target
                        })
                });
                return !still_declared;
            }
            return true;
        }
        false
    }

    /// Return `true` when an indexed shard `ParsedImport` is shadowed by a dirty overlay file.
    #[inline]
    pub fn shadows_shard_import(&self, crate_id: u16, file_id: u16) -> bool {
        file_id != u16::MAX && self.is_file_dirty(crate_id, file_id)
    }

    /// Resolve a `GlobalDefId` that carries `OVERLAY_DEF_TAG` in O(1) without `file_id % 2046` collisions.
    pub fn get_def(&self, id: GlobalDefId) -> Option<(&Arc<OverlayFile>, &OverlayDef)> {
        if !is_overlay_def(id.local_def) {
            return None;
        }
        let (slot, idx) = unpack_overlay_local_def(id.local_def);
        if let Some(Some((cid, fid))) = self.slot_to_file.get(slot as usize).copied()
            && cid == id.crate_id
            && let Some(f) = self.by_file.get(&(cid, fid))
            && let Some(d) = f.defs.get(idx)
        {
            return Some((f, d));
        }
        for f in self.by_file.values() {
            if f.crate_id == id.crate_id
                && (f.slot as u32) == slot
                && let Some(d) = f.defs.get(idx)
            {
                return Some((f, d));
            }
        }
        None
    }

    pub fn remove(&mut self, crate_id: u16, file_id: u16) {
        let key = (crate_id, file_id);
        if let Some(slot) = self.file_slots.remove(&key)
            && let Some(entry) = self.slot_to_file.get_mut(slot as usize)
        {
            *entry = None;
        }
        if let Some(old) = self.by_file.remove(&key)
            && let Some(bucket) = self.by_mod.get_mut(&(old.crate_id, old.owning_mod))
        {
            bucket.retain(|f| f.file_id != file_id);
        }
    }

    pub fn clear(&mut self) {
        self.by_file.clear();
        self.by_mod.clear();
        self.file_slots.clear();
        self.slot_to_file.clear();
    }
}

/// Sentinel helper checking if a `local_def` belongs to a live `DirtyOverlay`.
#[inline]
pub fn is_overlay_def(local_def: u32) -> bool {
    local_def != MOD_ROOT && (local_def & OVERLAY_DEF_TAG) != 0
}

fn syntax_to_def_kind(kind: SyntaxKind) -> Option<DefKind> {
    match kind {
        SyntaxKind::FN => Some(DefKind::Fn),
        SyntaxKind::STRUCT => Some(DefKind::Struct),
        SyntaxKind::ENUM => Some(DefKind::Enum),
        SyntaxKind::UNION => Some(DefKind::Union),
        SyntaxKind::TRAIT => Some(DefKind::Trait),
        SyntaxKind::IMPL => Some(DefKind::Impl),
        SyntaxKind::TYPE_ALIAS => Some(DefKind::TypeAlias),
        SyntaxKind::CONST => Some(DefKind::Const),
        SyntaxKind::STATIC => Some(DefKind::Static),
        SyntaxKind::MODULE => Some(DefKind::Module),
        SyntaxKind::MACRO_RULES => Some(DefKind::MacroRules),
        SyntaxKind::MACRO_DEF => Some(DefKind::MacroDef),
        SyntaxKind::VARIANT => Some(DefKind::Variant),
        SyntaxKind::RECORD_FIELD => Some(DefKind::Field),
        _ => None,
    }
}

fn parse_vis_tokens(input: &rsym_parser::Input, start_tok: usize, end_tok: usize) -> Visibility {
    if start_tok >= end_tok {
        return Visibility::Private;
    }
    if end_tok == start_tok + 1 {
        return Visibility::Pub;
    }
    for t in (start_tok + 1)..end_tok {
        match input.kind_at(t) {
            SyntaxKind::CRATE_KW => return Visibility::PubCrate,
            SyntaxKind::SUPER_KW => return Visibility::PubSuper,
            SyntaxKind::SELF_KW => return Visibility::PubSelf,
            SyntaxKind::IN_KW => return Visibility::PubIn,
            _ => {}
        }
    }
    Visibility::Pub
}

fn extract_sig(src: &str, start: u32, end: u32) -> String {
    let s = (start as usize).min(src.len());
    let e = (end as usize).min(src.len()).max(s);
    let raw = &src[s..e];
    let collapsed = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.len() > 512 {
        collapsed[..collapsed.floor_char_boundary(512)].to_owned()
    } else {
        collapsed
    }
}

/// Flatten a `use ...;` statement string into `Vec<ParsedImport>`.
/// Extract combined leading `#[cfg(...)]` / `#[cfg_attr(..., cfg(...))]` expression from an item
/// snippet (such as a function-local `use` statement). Fast O(1) short-circuit when no `#[` appears.
pub(crate) fn extract_item_cfg_expr(stmt: &str) -> Option<String> {
    if !stmt.contains("#[") {
        return None;
    }
    let lexed = LexedStr::new(Edition::Edition2024, stmt);
    let (input, tok_map) = lexed.to_input_with_map(Edition::Edition2024);
    let mut cfg_expr = String::new();
    let mut t = 0usize;
    let n = input.len();
    while t < n {
        if input.kind_at(t) == SyntaxKind::POUND {
            let start = t;
            t += 1;
            if t < n && input.kind_at(t) == SyntaxKind::BANG {
                t += 1;
            }
            if t < n && input.kind_at(t) == SyntaxKind::L_BRACK {
                let mut depth = 1i32;
                t += 1;
                while t < n && depth > 0 {
                    match input.kind_at(t) {
                        SyntaxKind::L_BRACK => depth += 1,
                        SyntaxKind::R_BRACK => depth -= 1,
                        _ => {}
                    }
                    t += 1;
                }
                let parsed = parse_overlay_attr(stmt, &input, &tok_map, &lexed, start, t);
                if let Some(expr) = parsed.cfg_expr {
                    append_cfg_expr(&mut cfg_expr, &expr);
                }
                continue;
            }
        }
        break;
    }
    if cfg_expr.is_empty() {
        None
    } else {
        Some(cfg_expr)
    }
}

pub(crate) fn parse_use_statement_text(stmt: &str, is_pub: bool) -> Vec<ParsedImport> {
    let lexed = LexedStr::new(Edition::Edition2024, stmt);
    let mut toks: Vec<(SyntaxKind, &str)> = Vec::new();
    for i in 0..lexed.len() {
        let k = lexed.kind(i);
        if !k.is_trivia() && k != SyntaxKind::EOF {
            toks.push((k, strip_raw_ident(lexed.text(i))));
        }
    }
    let Some(use_pos) = toks.iter().position(|&(k, _)| k == SyntaxKind::USE_KW) else {
        return Vec::new();
    };
    let mut end = toks.len();
    if end > use_pos + 1 && toks[end - 1].0 == SyntaxKind::SEMICOLON {
        end -= 1;
    }
    let slice = &toks[use_pos + 1..end];
    let is_global =
        slice.len() >= 2 && slice[0].0 == SyntaxKind::COLON && slice[1].0 == SyntaxKind::COLON;
    let mut out = Vec::new();
    let mut prefix = Vec::new();
    flatten_use_tokens(slice, is_global, is_pub, &mut prefix, &mut out);
    out
}

fn flatten_use_tokens(
    toks: &[(SyntaxKind, &str)],
    is_global: bool,
    is_pub: bool,
    prefix: &mut Vec<String>,
    out: &mut Vec<ParsedImport>,
) {
    let saved = prefix.len();
    let mut i = 0;
    while i < toks.len() {
        match toks[i].0 {
            SyntaxKind::COLON => i += 1,
            SyntaxKind::IDENT
            | SyntaxKind::SELF_KW
            | SyntaxKind::SUPER_KW
            | SyntaxKind::CRATE_KW => {
                prefix.push(toks[i].1.to_owned());
                i += 1;
            }
            SyntaxKind::STAR => {
                out.push(ParsedImport {
                    path: prefix.clone(),
                    is_global,
                    alias: String::new(),
                    is_pub,
                    is_glob: true,
                    is_extern_crate: false,
                    is_macro_use: false,
                    file_id: u16::MAX,
                });
                prefix.truncate(saved);
                return;
            }
            SyntaxKind::AS_KW => {
                let alias = toks.get(i + 1).map(|t| t.1.to_owned()).unwrap_or_default();
                let mut p = prefix.clone();
                if p.len() >= 2 && p.last().map(String::as_str) == Some("self") {
                    p.pop();
                }
                if !p.is_empty() {
                    out.push(ParsedImport {
                        path: p,
                        is_global,
                        alias,
                        is_pub,
                        is_glob: false,
                        is_extern_crate: false,
                        is_macro_use: false,
                        file_id: u16::MAX,
                    });
                }
                prefix.truncate(saved);
                return;
            }
            SyntaxKind::L_CURLY => {
                let mut depth = 0u32;
                let mut item_start = i + 1;
                let mut k = i + 1;
                while k < toks.len() {
                    match toks[k].0 {
                        SyntaxKind::L_CURLY => depth += 1,
                        SyntaxKind::R_CURLY => {
                            if depth == 0 {
                                if item_start < k {
                                    flatten_use_tokens(
                                        &toks[item_start..k],
                                        is_global,
                                        is_pub,
                                        prefix,
                                        out,
                                    );
                                }
                                prefix.truncate(saved);
                                return;
                            }
                            depth -= 1;
                        }
                        SyntaxKind::COMMA if depth == 0 => {
                            if item_start < k {
                                flatten_use_tokens(
                                    &toks[item_start..k],
                                    is_global,
                                    is_pub,
                                    prefix,
                                    out,
                                );
                            }
                            item_start = k + 1;
                        }
                        _ => {}
                    }
                    k += 1;
                }
                prefix.truncate(saved);
                return;
            }
            _ => i += 1,
        }
    }
    if prefix.len() > saved {
        let mut p = prefix.clone();
        if p.len() >= 2 && p.last().map(String::as_str) == Some("self") {
            p.pop();
        }
        if !p.is_empty() {
            out.push(ParsedImport {
                path: p,
                is_global,
                alias: String::new(),
                is_pub,
                is_glob: false,
                is_extern_crate: false,
                is_macro_use: false,
                file_id: u16::MAX,
            });
        }
    }
    prefix.truncate(saved);
}

fn parse_extern_crate_text(stmt: &str, is_pub: bool) -> Option<ParsedImport> {
    let lexed = LexedStr::new(Edition::Edition2024, stmt);
    let mut toks: Vec<(SyntaxKind, &str)> = Vec::new();
    for i in 0..lexed.len() {
        let k = lexed.kind(i);
        if !k.is_trivia() && k != SyntaxKind::EOF {
            toks.push((k, strip_raw_ident(lexed.text(i))));
        }
    }
    let crate_pos = toks.iter().position(|&(k, _)| k == SyntaxKind::CRATE_KW)?;
    let name = toks.get(crate_pos + 1)?.1.to_owned();
    let alias = if toks
        .get(crate_pos + 2)
        .is_some_and(|t| t.0 == SyntaxKind::AS_KW)
    {
        toks.get(crate_pos + 3)
            .map(|t| t.1.to_owned())
            .unwrap_or_default()
    } else {
        String::new()
    };
    let mut is_macro_use = false;
    let mut macro_use_all = false;
    let mut macro_use_list: Vec<String> = Vec::new();
    let mut ti = 0usize;
    while ti < crate_pos {
        if toks[ti].0 == SyntaxKind::IDENT && toks[ti].1 == "macro_use" {
            is_macro_use = true;
            if toks.get(ti + 1).is_some_and(|t| t.0 == SyntaxKind::L_PAREN) {
                let mut p = ti + 2;
                let mut depth = 1u32;
                while p < crate_pos && depth > 0 {
                    match toks[p].0 {
                        SyntaxKind::L_PAREN => depth += 1,
                        SyntaxKind::R_PAREN => depth -= 1,
                        SyntaxKind::IDENT
                            if depth == 1 && !macro_use_list.iter().any(|s| s == toks[p].1) =>
                        {
                            macro_use_list.push(toks[p].1.to_owned());
                        }
                        _ => {}
                    }
                    p += 1;
                }
                ti = p;
                continue;
            } else {
                macro_use_all = true;
            }
        }
        ti += 1;
    }
    let mut path = vec![name];
    if is_macro_use && !macro_use_all {
        path.push("|".to_owned());
        path.extend(macro_use_list);
    }
    Some(ParsedImport {
        path,
        is_global: true,
        alias,
        is_pub,
        is_glob: false,
        is_extern_crate: true,
        is_macro_use,
        file_id: u16::MAX,
    })
}

fn append_cfg_expr(target: &mut String, expr: &str) {
    let trimmed = expr.trim();
    if trimmed.is_empty() {
        return;
    }
    if !target.is_empty() {
        target.push(';');
    }
    target.push_str(trimmed);
}

#[derive(Default)]
struct ParsedOverlayAttr {
    is_inner: bool,
    cfg_expr: Option<String>,
    has_macro_export: bool,
    cfg_attr_macro_export: Option<String>,
    has_macro_use: bool,
    has_no_implicit_prelude: bool,
    has_pin_project: bool,
    derive_traits: Vec<String>,
}

fn parse_overlay_attr(
    src: &str,
    input: &rsym_parser::Input,
    tok_map: &[u32],
    lexed: &LexedStr<'_>,
    start_tok: usize,
    end_tok: usize,
) -> ParsedOverlayAttr {
    let mut out = ParsedOverlayAttr::default();
    if start_tok + 2 >= end_tok {
        return out;
    }
    let mut t = start_tok + 1; // skip `#`
    if t < end_tok && input.kind_at(t) == SyntaxKind::BANG {
        out.is_inner = true;
        t += 1;
    }
    if t < end_tok && input.kind_at(t) == SyntaxKind::L_BRACK {
        t += 1;
    }
    if t + 1 < end_tok
        && input.kind_at(t) == SyntaxKind::COLON
        && input.kind_at(t + 1) == SyntaxKind::COLON
    {
        t += 2;
    }
    if t >= end_tok || input.kind_at(t) != SyntaxKind::IDENT {
        return out;
    }
    let tok_str = |idx: usize| -> Option<&str> {
        let li = *tok_map.get(idx)? as usize;
        Some(strip_raw_ident(lexed.text(li)))
    };
    let paren_body = |open: usize, limit: usize| -> Option<(usize, String)> {
        if open >= limit || input.kind_at(open) != SyntaxKind::L_PAREN {
            return None;
        }
        let mut depth = 1i32;
        let mut close = open + 1;
        while close < limit {
            match input.kind_at(close) {
                SyntaxKind::L_PAREN => depth += 1,
                SyntaxKind::R_PAREN => {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                _ => {}
            }
            close += 1;
        }
        if depth != 0 || close <= open + 1 {
            return None;
        }
        let s_byte = lexed.text_start(*tok_map.get(open + 1)? as usize);
        let e_byte = lexed.text_range(*tok_map.get(close - 1)? as usize).end;
        let body = src.get(s_byte..e_byte)?.trim();
        if body.is_empty() {
            return None;
        }
        Some((close, body.to_owned()))
    };

    let Some(name) = tok_str(t) else {
        return out;
    };
    match name {
        "cfg" => {
            if let Some((_, body)) = paren_body(t + 1, end_tok) {
                out.cfg_expr = Some(body);
            }
        }
        "macro_export" => {
            out.has_macro_export = true;
        }
        "macro_use" => {
            out.has_macro_use = true;
        }
        "no_implicit_prelude" => {
            out.has_no_implicit_prelude = true;
        }
        "pin_project" => {
            if t + 3 < end_tok
                && input.kind_at(t + 1) == SyntaxKind::COLON
                && input.kind_at(t + 2) == SyntaxKind::COLON
            {
                if tok_str(t + 3) == Some("pin_project") {
                    out.has_pin_project = true;
                }
            } else {
                out.has_pin_project = true;
            }
        }
        "derive" => {
            if let Some((_, body)) = paren_body(t + 1, end_tok) {
                for part in body.split(',') {
                    let tr = part.trim();
                    if !tr.is_empty() {
                        out.derive_traits.push(tr.to_owned());
                    }
                }
            }
        }
        "cfg_attr" => {
            #[allow(clippy::too_many_arguments)]
            fn walk_cfg_attr(
                input: &rsym_parser::Input,
                lexed: &rsym_parser::LexedStr<'_>,
                tok_map: &[u32],
                src: &str,
                open: usize,
                end_tok: usize,
                parent_cond: &str,
                depth: u8,
                out: &mut ParsedOverlayAttr,
            ) {
                if depth > 8 || open >= end_tok || input.kind_at(open) != SyntaxKind::L_PAREN {
                    return;
                }
                let tok_str = |idx: usize| -> Option<&str> {
                    let &li = tok_map.get(idx)?;
                    Some(lexed.text(li as usize))
                };
                let paren_body = |p_open: usize, limit: usize| -> Option<(usize, String)> {
                    if p_open >= limit || input.kind_at(p_open) != SyntaxKind::L_PAREN {
                        return None;
                    }
                    let mut d = 1u32;
                    let mut close = None;
                    for k in (p_open + 1)..limit {
                        match input.kind_at(k) {
                            SyntaxKind::L_PAREN => d += 1,
                            SyntaxKind::R_PAREN => {
                                d = d.saturating_sub(1);
                                if d == 0 {
                                    close = Some(k);
                                    break;
                                }
                            }
                            _ => {}
                        }
                    }
                    let close = close?;
                    if close <= p_open + 1 {
                        return None;
                    }
                    let s = lexed.text_start(*tok_map.get(p_open + 1)? as usize);
                    let e = lexed.text_range(*tok_map.get(close - 1)? as usize).end;
                    let body = src.get(s..e)?.trim();
                    if body.is_empty() {
                        return None;
                    }
                    Some((close, body.to_owned()))
                };
                let mut d = 1u32;
                let mut first_comma = None;
                let mut close_paren = None;
                for k in (open + 1)..end_tok {
                    match input.kind_at(k) {
                        SyntaxKind::L_PAREN => d += 1,
                        SyntaxKind::R_PAREN => {
                            d = d.saturating_sub(1);
                            if d == 0 {
                                close_paren = Some(k);
                                break;
                            }
                        }
                        SyntaxKind::COMMA if d == 1 && first_comma.is_none() => {
                            first_comma = Some(k);
                        }
                        _ => {}
                    }
                }
                let (Some(comma_tok), Some(close_tok)) = (first_comma, close_paren) else {
                    return;
                };
                if comma_tok <= open + 1 {
                    return;
                }
                let (Some(&li_s), Some(&li_e)) =
                    (tok_map.get(open + 1), tok_map.get(comma_tok - 1))
                else {
                    return;
                };
                let cond_s = lexed.text_start(li_s as usize);
                let cond_e = lexed.text_range(li_e as usize).end;
                let local_cond = src.get(cond_s..cond_e).unwrap_or("").trim();
                let mut combined_cond = parent_cond.to_owned();
                append_cfg_expr(&mut combined_cond, local_cond);
                let cond = combined_cond.trim();

                let mut k = comma_tok + 1;
                while k < close_tok {
                    if input.kind_at(k) == SyntaxKind::COMMA {
                        k += 1;
                        continue;
                    }
                    let mut p = k;
                    if p + 1 < close_tok
                        && input.kind_at(p) == SyntaxKind::COLON
                        && input.kind_at(p + 1) == SyntaxKind::COLON
                    {
                        p += 2;
                    }
                    let mut last_seg = None;
                    if p < close_tok && input.kind_at(p) == SyntaxKind::IDENT {
                        last_seg = tok_str(p);
                        p += 1;
                        while p + 2 < close_tok
                            && input.kind_at(p) == SyntaxKind::COLON
                            && input.kind_at(p + 1) == SyntaxKind::COLON
                            && input.kind_at(p + 2) == SyntaxKind::IDENT
                        {
                            last_seg = tok_str(p + 2);
                            p += 3;
                        }
                    }
                    if let Some(seg) = last_seg {
                        if seg == "macro_export" {
                            match rsym_cfg::eval_cfg_str_const(cond) {
                                Some(true) => out.has_macro_export = true,
                                Some(false) => {}
                                None => out.cfg_attr_macro_export = Some(cond.to_owned()),
                            }
                        } else if seg == "macro_use" {
                            if rsym_cfg::eval_cfg_str_const(cond) == Some(true) {
                                out.has_macro_use = true;
                            }
                        } else if seg == "cfg_attr" {
                            walk_cfg_attr(
                                input,
                                lexed,
                                tok_map,
                                src,
                                p,
                                close_tok,
                                cond,
                                depth + 1,
                                out,
                            );
                        } else if seg == "cfg"
                            && let Some((_, q_body)) = paren_body(p, close_tok)
                        {
                            let expr = if cond.is_empty() {
                                q_body
                            } else {
                                format!("any(not({cond}), {q_body})")
                            };
                            match out.cfg_expr.as_mut() {
                                Some(existing) => append_cfg_expr(existing, &expr),
                                None => out.cfg_expr = Some(expr),
                            }
                        }
                    }
                    let mut nested = 0u32;
                    while k < close_tok {
                        match input.kind_at(k) {
                            SyntaxKind::L_PAREN | SyntaxKind::L_BRACK | SyntaxKind::L_CURLY => {
                                nested += 1
                            }
                            SyntaxKind::R_PAREN | SyntaxKind::R_BRACK | SyntaxKind::R_CURLY => {
                                nested = nested.saturating_sub(1)
                            }
                            SyntaxKind::COMMA if nested == 0 => {
                                k += 1;
                                break;
                            }
                            _ => {}
                        }
                        k += 1;
                    }
                }
            }
            walk_cfg_attr(input, lexed, tok_map, src, t + 1, end_tok, "", 0, &mut out);
        }
        _ => {}
    }
    out
}

/// Extract nested `fn` declarations directly inside a function body `[fn_start, fn_end)` for
/// consistent cold/indexed/dirty document outlines. Uses a fast `"fn "` substring gate
/// so functions without nested functions incur ~10ns and zero parsing.
pub(crate) fn extract_nested_fns_in_body(
    src: &str,
    fn_start: u32,
    fn_end: u32,
    pub_only: bool,
    line_idx: &LineIndex,
    is_cfg_active: &dyn Fn(&str) -> bool,
) -> Vec<OutlineNode> {
    let s = (fn_start as usize).min(src.len());
    let e = (fn_end as usize).min(src.len());
    if s >= e || !src.is_char_boundary(s) || !src.is_char_boundary(e) {
        return Vec::new();
    }
    let fn_slice = &src[s..e];
    // Locate opening `{` of the function body (skipping signature).
    let Some(rel_brace) = fn_slice.find('{') else {
        return Vec::new();
    };
    let body_start = s + rel_brace;
    let body_slice = &src[body_start..e];
    // Fast comment/string-aware O(len) gate: 99%+ of functions contain no nested `fn ` item
    // (ignores `"fn "` inside comments and string literals to avoid wasted re-parses!).
    if !body_may_contain_nested_fn(body_slice) {
        return Vec::new();
    }
    let inner_start = body_start + 1;
    let inner_end = e.saturating_sub(1).max(inner_start);
    if inner_start >= inner_end
        || !src.is_char_boundary(inner_start)
        || !src.is_char_boundary(inner_end)
    {
        return Vec::new();
    }
    let body_tree = crate::syntax_tree::SyntaxTree::build_for_slice_range(
        src,
        inner_start as u32,
        inner_end as u32,
        0,
        0,
        0,
    );
    let mut out = Vec::new();
    for (nid_u, node) in body_tree.nodes.iter().enumerate() {
        if node.kind != SyntaxKind::FN || node.byte_start == u32::MAX {
            continue;
        }
        // Only direct top-level nested `fn`s inside this body (skip closures/inner-inner items).
        let parent_kind = if node.parent != u32::MAX {
            Some(body_tree.nodes[node.parent as usize].kind)
        } else {
            None
        };
        if !matches!(
            parent_kind,
            Some(SyntaxKind::SOURCE_FILE | SyntaxKind::STMT_LIST | SyntaxKind::BLOCK_EXPR)
        ) {
            continue;
        }
        let nid = nid_u as u32;
        let Some(name_node) = body_tree.find_child(nid, SyntaxKind::NAME) else {
            continue;
        };
        let Some(name_tok) = body_tree.first_ident_tok(name_node) else {
            continue;
        };
        let tok = body_tree.tokens[name_tok as usize];
        let name = strip_raw_ident(body_tree.raw_tok_text(src, name_tok)).to_owned();
        if name.is_empty() {
            continue;
        }
        // Check `#[cfg(...)]` attributes on this nested `fn`.
        let mut cfg_expr = String::new();
        for attr_nid in body_tree.child_nodes(nid) {
            if body_tree.nodes[attr_nid as usize].kind == SyntaxKind::ATTR {
                let atxt = body_tree.node_text(src, attr_nid).trim();
                if let Some(inner) = atxt
                    .strip_prefix("#[cfg(")
                    .and_then(|r| r.strip_suffix(")]"))
                {
                    if !cfg_expr.is_empty() {
                        cfg_expr.push_str("; ");
                    }
                    cfg_expr.push_str(inner.trim());
                }
            }
        }
        if !cfg_expr.is_empty() && !is_cfg_active(&cfg_expr) {
            continue;
        }
        let has_pub = body_tree.find_child(nid, SyntaxKind::VISIBILITY).is_some();
        if pub_only && !has_pub {
            continue;
        }
        let sig_end = body_tree
            .find_child(nid, SyntaxKind::BLOCK_EXPR)
            .map(|b| body_tree.nodes[b as usize].byte_start)
            .unwrap_or(node.byte_end);
        let sig_start = body_tree
            .non_attr_child_nodes(nid)
            .next()
            .map(|c| body_tree.nodes[c as usize].byte_start)
            .unwrap_or(node.byte_start)
            .min(tok.byte_start);
        let raw_sig = src
            .get((sig_start as usize).min(src.len())..(sig_end as usize).min(src.len()))
            .unwrap_or("")
            .trim();
        let signature = raw_sig.split_whitespace().collect::<Vec<_>>().join(" ");
        let (line, _) = line_idx.line_col(node.byte_start);
        let (end_line, _) = line_idx.line_col(node.byte_end);
        out.push(OutlineNode {
            name,
            kind: "fn".to_owned(),
            visibility: if has_pub { "pub" } else { "private" }.to_owned(),
            signature,
            line,
            end_line,
            span_start: node.byte_start,
            span_end: node.byte_end,
            name_start: tok.byte_start,
            name_len: tok.byte_end.saturating_sub(tok.byte_start),
            children: Vec::new(),
        });
    }
    out
}

/// Comment- and string-aware O(len) pre-check: returns true iff `body` contains a standalone
/// `fn` keyword outside comments and string/raw-string literals (prevents wasted parses on
/// functions whose comments or format strings mention `"fn "`).
fn body_may_contain_nested_fn(body: &str) -> bool {
    let b = body.as_bytes();
    let len = b.len();
    let mut i = 0usize;
    while i < len {
        if let Some(next) = crate::text_scan::skip_rust_comment_or_string_no_char(b, i) {
            i = next;
            continue;
        }
        if b[i] == b'f'
            && i + 2 < len
            && b[i + 1] == b'n'
            && matches!(b[i + 2], b' ' | b'\t' | b'\n' | b'\r')
            && (i == 0 || !(b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_'))
        {
            return true;
        }
        i += 1;
    }
    false
}

/// Detect an item-level `pin_project! { ... }` / `pin_project_lite::pin_project! { ... }`
/// invocation in an unsaved overlay buffer and return the exact file byte range `(inner_start, inner_end)`
/// strictly inside its `{ ... }` body (preserving exact original file byte offsets).
fn extract_overlay_pin_project_body(call_text: &str, call_start_byte: u32) -> Option<(u32, u32)> {
    let toks = lex_macro_call_tokens(call_text);
    let bang = toks.iter().position(|&(k, _, _)| k == SyntaxKind::BANG)?;
    let path_toks = &toks[..bang];
    let is_pin_project = match path_toks {
        [(SyntaxKind::IDENT, s, e)] => &call_text[*s..*e] == "pin_project",
        [
            (SyntaxKind::IDENT, s0, e0),
            (SyntaxKind::COLON, _, _),
            (SyntaxKind::COLON, _, _),
            (SyntaxKind::IDENT, s1, e1),
        ] => &call_text[*s0..*e0] == "pin_project_lite" && &call_text[*s1..*e1] == "pin_project",
        [
            (SyntaxKind::COLON, _, _),
            (SyntaxKind::COLON, _, _),
            (SyntaxKind::IDENT, s0, e0),
            (SyntaxKind::COLON, _, _),
            (SyntaxKind::COLON, _, _),
            (SyntaxKind::IDENT, s1, e1),
        ] => &call_text[*s0..*e0] == "pin_project_lite" && &call_text[*s1..*e1] == "pin_project",
        _ => false,
    };
    if !is_pin_project {
        return None;
    }
    let open = toks.get(bang + 1)?;
    if open.0 != SyntaxKind::L_CURLY {
        return None;
    }
    let close = toks
        .iter()
        .rposition(|&(k, _, _)| k == SyntaxKind::R_CURLY)?;
    if close <= bang + 1 {
        return None;
    }
    let inner_start = call_start_byte.saturating_add(open.2 as u32);
    let inner_end = call_start_byte.saturating_add(toks[close].1 as u32);
    (inner_start < inner_end).then_some((inner_start, inner_end))
}

struct PendingInlineMacro {
    mod_prefix: Vec<String>,
    cfg_expr: String,
    inner_start: u32,
    inner_end: u32,
    is_pin_project: bool,
    is_pin_project_attr: bool,
}

/// Extract `(path_segs, is_global, inner_start, inner_end)` from an item-level `{ ... }`
/// macro invocation (e.g. `cfg_net! { ... }`, `crate::cfg_rt! { ... }`, `feature! { #![...] ... }`),
/// Lex non-trivia tokens of a macro invocation while skipping leading outer `#[...]` attributes.
fn lex_macro_call_tokens(call_text: &str) -> Vec<(SyntaxKind, usize, usize)> {
    let lexed = LexedStr::new(Edition::Edition2021, call_text);
    let mut toks: Vec<(SyntaxKind, usize, usize)> = Vec::new();
    let mut i = 0usize;
    while i < lexed.len() {
        let k = lexed.kind(i);
        if k.is_trivia() || k == SyntaxKind::EOF {
            i += 1;
            continue;
        }
        if toks.is_empty() && k == SyntaxKind::POUND {
            let mut j = i + 1;
            while j < lexed.len() && lexed.kind(j).is_trivia() {
                j += 1;
            }
            if j < lexed.len() && lexed.kind(j) == SyntaxKind::L_BRACK {
                let mut depth = 1i32;
                j += 1;
                while j < lexed.len() && depth > 0 {
                    match lexed.kind(j) {
                        SyntaxKind::L_BRACK => depth += 1,
                        SyntaxKind::R_BRACK => depth -= 1,
                        _ => {}
                    }
                    j += 1;
                }
                i = j;
                continue;
            }
        }
        let r = lexed.text_range(i);
        toks.push((k, r.start, r.end));
        i += 1;
    }
    toks
}

/// excluding known non-item DSL macros.
fn extract_overlay_curly_macro_body(
    call_text: &str,
    call_start_byte: u32,
) -> Option<(Vec<String>, bool, u32, u32)> {
    let toks = lex_macro_call_tokens(call_text);
    let bang = toks.iter().position(|&(k, _, _)| k == SyntaxKind::BANG)?;
    let open = toks.get(bang + 1)?;
    if open.0 != SyntaxKind::L_CURLY {
        return None;
    }
    let close = toks
        .iter()
        .rposition(|&(k, _, _)| k == SyntaxKind::R_CURLY)?;
    if close <= bang + 1 {
        return None;
    }
    let path_toks = &toks[..bang];
    if path_toks.is_empty() {
        return None;
    }
    let is_global = path_toks.len() >= 2
        && path_toks[0].0 == SyntaxKind::COLON
        && path_toks[1].0 == SyntaxKind::COLON;
    let mut segs: Vec<String> = Vec::new();
    for &(k, s, e) in path_toks {
        if matches!(
            k,
            SyntaxKind::IDENT | SyntaxKind::CRATE_KW | SyntaxKind::SELF_KW | SyntaxKind::SUPER_KW
        ) {
            segs.push(strip_raw_ident(&call_text[s..e]).to_owned());
        } else if k != SyntaxKind::COLON && k != SyntaxKind::COLON2 {
            return None;
        }
    }
    let short = segs.last()?.as_str();
    if matches!(
        short,
        "cfg_if"
            | "cfg_select"
            | "bitflags"
            | "quote"
            | "quote_spanned"
            | "asm"
            | "global_asm"
            | "select"
            | "join"
            | "try_join"
            | "thread_local"
            | "macro_rules"
            | "include"
    ) {
        return None;
    }
    let inner_start = call_start_byte.saturating_add(open.2 as u32);
    let inner_end = call_start_byte.saturating_add(toks[close].1 as u32);
    (inner_start < inner_end).then_some((segs, is_global, inner_start, inner_end))
}

/// Strip a leading `#![<meta>]` attribute inside `feature! { #![<meta>] items... }` and return
/// `(meta_cfg_expr, new_inner_start_byte)`.
fn strip_leading_inner_meta_attr(
    src: &str,
    inner_start: u32,
    inner_end: u32,
) -> Option<(String, u32)> {
    let body = src.get(inner_start as usize..inner_end as usize)?;
    let lexed = LexedStr::new(Edition::Edition2021, body);
    let mut i = 0usize;
    while i < lexed.len() && lexed.kind(i).is_trivia() {
        i += 1;
    }
    if lexed.kind(i) != SyntaxKind::POUND
        || lexed.kind(i + 1) != SyntaxKind::BANG
        || lexed.kind(i + 2) != SyntaxKind::L_BRACK
    {
        return None;
    }
    let meta_s = lexed.text_range(i + 2).end;
    let mut depth = 1i32;
    let mut j = i + 3;
    while j < lexed.len() && depth > 0 {
        match lexed.kind(j) {
            SyntaxKind::L_BRACK => depth += 1,
            SyntaxKind::R_BRACK => depth -= 1,
            _ => {}
        }
        j += 1;
    }
    if depth != 0 {
        return None;
    }
    let close_r = lexed.text_range(j - 1);
    let meta = body.get(meta_s..close_r.start)?.trim();
    if meta.is_empty() {
        return None;
    }
    Some((
        meta.to_owned(),
        inner_start.saturating_add(close_r.end as u32),
    ))
}

/// Inspect a `macro_rules!` definition's source text and return:
/// - `Some(Some(cfg_expr))` when it is a pure `$item:item` wrapper macro gating `$item` with `#[cfg(...)]`,
/// - `Some(None)` when it is an unconditional `$item:item` wrapper macro,
/// - `None` when it is NOT a pure item-wrapper macro.
pub(crate) fn extract_item_wrapper_macro_cfg(macro_src: &str) -> Option<Option<String>> {
    if !macro_src.contains(":item") {
        return None;
    }
    let (lhs, rhs) = macro_src.split_once("=>")?;
    // Ensure the matcher only captures an item repetition (`($($item:item)*)` / `($($i:item)+)`),
    // rejecting multi-arm / DSL macros that take extra non-item tokens before `$item:item`.
    let colon_item = lhs.find(":item")?;
    let before = lhs[..colon_item].trim_end();
    let dollar = before.rfind('$')?;
    let var_name = before[dollar + 1..].trim();
    if var_name.is_empty()
        || !var_name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_')
    {
        return None;
    }
    let var_ref = format!("${var_name}");
    if !rhs.contains(&var_ref) {
        return None;
    }
    // Reject macros that wrap `$item` inside a generated `mod`/`struct`/`impl`/`fn` rather than
    // emitting `$item` directly with optional attributes.
    let before_var = rhs.split_once(&var_ref)?.0;
    for kw in ["mod ", "struct ", "enum ", "impl ", "trait ", "fn "] {
        if before_var.contains(kw) {
            return None;
        }
    }
    // Collect all `#[cfg(...)]` attributes applied to `$item` in the template.
    let mut combined_cfg = String::new();
    let lexed = LexedStr::new(Edition::Edition2021, rhs);
    let mut i = 0usize;
    while i < lexed.len() {
        if lexed.kind(i) == SyntaxKind::POUND {
            let mut j = i + 1;
            while j < lexed.len() && lexed.kind(j).is_trivia() {
                j += 1;
            }
            if j < lexed.len() && lexed.kind(j) == SyntaxKind::L_BRACK {
                let attr_s = lexed.text_range(j).end;
                let mut depth = 1i32;
                j += 1;
                while j < lexed.len() && depth > 0 {
                    match lexed.kind(j) {
                        SyntaxKind::L_BRACK => depth += 1,
                        SyntaxKind::R_BRACK => depth -= 1,
                        _ => {}
                    }
                    j += 1;
                }
                if depth == 0 {
                    let attr_e = lexed.text_range(j - 1).start;
                    let inner = rhs[attr_s..attr_e].trim();
                    if let Some(rest) = inner.strip_prefix("cfg") {
                        let rest = rest.trim_start();
                        if let Some(cfg_inner) =
                            rest.strip_prefix('(').and_then(|s| s.strip_suffix(')'))
                        {
                            let cfg_trimmed = cfg_inner.trim();
                            if !cfg_trimmed.is_empty() && !cfg_trimmed.contains('$') {
                                append_cfg_expr(&mut combined_cfg, cfg_trimmed);
                            }
                        }
                    }
                }
                i = j;
                continue;
            }
        }
        i += 1;
    }
    if combined_cfg.is_empty() {
        Some(None)
    } else {
        Some(Some(combined_cfg))
    }
}

/// Resolve an item-level `include!("relative.rs");` macro call in an unsaved overlay buffer
/// into a concrete `.rs` path relative to `decl_file` (returns `None` for non-`include!` calls
/// or unresolvable dynamic expressions).
fn resolve_overlay_include_path(call_text: &str, decl_file: &Path) -> Option<PathBuf> {
    let toks: Vec<(SyntaxKind, &str)> = lex_macro_call_tokens(call_text)
        .into_iter()
        .map(|(k, s, e)| (k, &call_text[s..e]))
        .collect();
    let bang = toks.iter().position(|&(k, _)| k == SyntaxKind::BANG)?;
    let path_toks = &toks[..bang];
    let is_include = matches!(
        path_toks,
        [(SyntaxKind::IDENT, "include")]
            | [
                (SyntaxKind::IDENT, "core" | "std"),
                (SyntaxKind::COLON, ":"),
                (SyntaxKind::COLON, ":"),
                (SyntaxKind::IDENT, "include"),
            ]
            | [
                (SyntaxKind::COLON, ":"),
                (SyntaxKind::COLON, ":"),
                (SyntaxKind::IDENT, "core" | "std"),
                (SyntaxKind::COLON, ":"),
                (SyntaxKind::COLON, ":"),
                (SyntaxKind::IDENT, "include"),
            ]
    );
    if !is_include {
        return None;
    }
    let open = bang + 1;
    let close_kind = match toks.get(open)?.0 {
        SyntaxKind::L_PAREN => SyntaxKind::R_PAREN,
        SyntaxKind::L_BRACK => SyntaxKind::R_BRACK,
        SyntaxKind::L_CURLY => SyntaxKind::R_CURLY,
        _ => return None,
    };
    let close = toks.iter().rposition(|&(k, _)| k == close_kind)?;
    if close <= open + 1 {
        return None;
    }
    let inner = &toks[open + 1..close];
    if inner.len() != 1 || inner[0].0 != SyntaxKind::STRING {
        return None;
    }
    let raw = inner[0].1;
    let rel = if let Some(s) = raw.strip_prefix('"').and_then(|x| x.strip_suffix('"')) {
        s.replace("\\\\", "\\")
    } else {
        let rest = raw.strip_prefix('r')?;
        let hashes = rest.bytes().take_while(|&b| b == b'#').count();
        let body = rest.get(hashes..)?.strip_prefix('"')?;
        let end_hashes = "#".repeat(hashes);
        body.strip_suffix(&format!("\"{end_hashes}"))?.to_owned()
    };
    if rel.is_empty() {
        return None;
    }
    let rel_p = Path::new(&rel);
    if rel_p.is_absolute() {
        Some(rel_p.to_path_buf())
    } else {
        Some(decl_file.parent()?.join(rel_p))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_overlay_file(file_id: u16, name: &str) -> Arc<OverlayFile> {
        Arc::new(OverlayFile::parse(
            PathBuf::from(format!("/fake/f_{file_id}.rs")),
            0,
            file_id,
            0,
            "c".to_owned(),
            "crate".to_owned(),
            Arc::from(format!("pub struct {name};")),
        ))
    }

    #[test]
    fn insert_shared_avoids_clone_on_fresh_and_reused_files_and_preserves_cow_isolation() {
        // 1. Freshly parsed files with strong_count == 1 mutate slot in-place (zero clone).
        let mut f_a = make_overlay_file(42, "Alpha");
        let ptr_a_initial = Arc::as_ptr(&f_a);
        let mut f_b = make_overlay_file(99, "Beta");
        let ptr_b_initial = Arc::as_ptr(&f_b);

        let mut ov1 = DirtyOverlay::new();
        ov1.insert_shared(&mut f_a, false);
        ov1.insert_shared(&mut f_b, false);
        assert_eq!(f_a.slot, 0);
        assert_eq!(f_b.slot, 1);
        assert_eq!(
            Arc::as_ptr(&f_a),
            ptr_a_initial,
            "fresh file with strong_count == 1 must assign dense slot in-place without cloning"
        );
        assert_eq!(
            Arc::as_ptr(&f_b),
            ptr_b_initial,
            "fresh file with strong_count == 1 must assign dense slot in-place without cloning"
        );
        assert!(Arc::ptr_eq(ov1.get(0, 42).unwrap(), &f_a));
        assert!(Arc::ptr_eq(ov1.get(0, 99).unwrap(), &f_b));

        // 2. Rebuilding overlay in reverse order reuses f_b's existing slot without cloning
        //    while f_a is replaced with a newly parsed file.
        let mut f_a2 = make_overlay_file(42, "AlphaV2");
        let ptr_a2 = Arc::as_ptr(&f_a2);
        let mut ov2 = DirtyOverlay::new();
        ov2.insert_shared(&mut f_b, true);
        ov2.insert_shared(&mut f_a2, false);
        assert_eq!(f_b.slot, 1);
        assert_eq!(f_a2.slot, 0, "new file reclaims freed slot 0");
        assert_eq!(
            Arc::as_ptr(&f_b),
            ptr_b_initial,
            "unchanged dirty file must be shared across snapshots with zero clone"
        );
        assert_eq!(Arc::as_ptr(&f_a2), ptr_a2);
        assert!(Arc::ptr_eq(
            ov2.get(0, 99).unwrap(),
            ov1.get(0, 99).unwrap()
        ));

        // 3. Slot collision forces copy-on-write, protecting older snapshot ov1's Arc untouched.
        let mut f_c = make_overlay_file(7, "Gamma");
        let mut ov3 = DirtyOverlay::new();
        ov3.insert_shared(&mut f_c, false); // claims slot 0
        // Simulate another cached file whose preferred slot is also 0 while ov1 still holds it.
        let mut f_b_alias = Arc::clone(&f_b);
        assert_eq!(f_b_alias.slot, 1);
        let mut ov4 = DirtyOverlay::new();
        // Pre-occupy slot 1 with f_c (slot 0) and f_a2 (slot 1) to force f_b_alias onto slot 2.
        let mut f_d = make_overlay_file(8, "Delta");
        ov4.insert_shared(&mut f_c, false); // slot 0
        ov4.insert_shared(&mut f_d, false); // slot 1
        ov4.insert_shared(&mut f_b_alias, true); // preferred slot 1 occupied -> CoW to slot 2
        assert_eq!(f_b_alias.slot, 2);
        assert_eq!(
            ov1.get(0, 99).unwrap().slot,
            1,
            "old snapshot must retain original slot via copy-on-write"
        );
        assert!(!Arc::ptr_eq(&f_b_alias, ov1.get(0, 99).unwrap()));
        let gid_old = ov1.get(0, 99).unwrap().global_def_id(0);
        let gid_new = ov4.get(0, 99).unwrap().global_def_id(0);
        assert_eq!(ov1.get_def(gid_old).unwrap().1.name, "Beta");
        assert_eq!(ov4.get_def(gid_new).unwrap().1.name, "Beta");
    }
}
