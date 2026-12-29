//! Lazy `completionItem/resolve` and conflict-free auto-import edits.

use super::*;

#[derive(Copy, Clone, PartialEq, Eq)]
pub(super) enum CommentRole {
    InnerDoc,
    OuterDoc,
    Regular,
}

#[inline]
pub(super) fn classify_rust_comment(txt: &str) -> CommentRole {
    if txt.starts_with("//!") || txt.starts_with("/*!") {
        CommentRole::InnerDoc
    } else if (txt.starts_with("///") && !txt.starts_with("////"))
        || (txt.starts_with("/**") && !txt.starts_with("/***") && txt != "/**/")
    {
        CommentRole::OuterDoc
    } else {
        CommentRole::Regular
    }
}

pub(super) struct ModuleHeaderScan {
    pub(super) after_inner_end: Option<usize>,
    pub(super) last_use_end: Option<usize>,
    pub(super) first_item_byte: Option<usize>,
}

/// Token-accurate scan of a module body header (used ONLY on `completionItem/resolve` when
/// constructing an auto-import edit). Precisely separates:
///   inner attrs `#![...]` + inner docs `//!`/`/*!`
///     -> leading `use`/`extern crate` statements
///       -> [new import insertion point]
///         -> outer docs `///`/`/**` + outer attrs `#[...]` + first item.
pub(super) fn scan_module_header_tokens(body: &str) -> Option<ModuleHeaderScan> {
    use rsym_parser::SyntaxKind;
    let lexed = rsym_parser::LexedStr::new(rsym_parser::Edition::Edition2021, body);
    let n = lexed.len();

    let skip_balanced_brack = |start: usize| -> Option<usize> {
        if start >= n || lexed.kind(start) != SyntaxKind::L_BRACK {
            return None;
        }
        let mut depth = 1i32;
        let mut k = start + 1;
        while k < n && depth > 0 {
            match lexed.kind(k) {
                SyntaxKind::L_BRACK => depth += 1,
                SyntaxKind::R_BRACK => depth -= 1,
                _ => {}
            }
            k += 1;
        }
        (depth == 0).then_some(k)
    };

    let skip_balanced_paren = |start: usize| -> Option<usize> {
        if start >= n || lexed.kind(start) != SyntaxKind::L_PAREN {
            return None;
        }
        let mut depth = 1i32;
        let mut k = start + 1;
        while k < n && depth > 0 {
            match lexed.kind(k) {
                SyntaxKind::L_PAREN => depth += 1,
                SyntaxKind::R_PAREN => depth -= 1,
                _ => {}
            }
            k += 1;
        }
        (depth == 0).then_some(k)
    };

    let mut i = 0usize;
    let mut after_inner_end: Option<usize> = None;

    // 1. Scan module preamble: inner attributes `#![...]`, inner docs `//!`/`/*!`, and
    //    interleaved whitespace / regular comments. Stop immediately on outer docs `///`/`/**`,
    //    outer attributes `#[...]`, or any item token.
    while i < n {
        let kind = lexed.kind(i);
        if kind == SyntaxKind::EOF {
            break;
        }
        if kind == SyntaxKind::WHITESPACE {
            i += 1;
            continue;
        }
        if matches!(
            kind,
            SyntaxKind::COMMENT
                | SyntaxKind::DOC_COMMENT
                | SyntaxKind::OUTER_DOC_COMMENT
                | SyntaxKind::INNER_DOC_COMMENT
        ) {
            match classify_rust_comment(lexed.text(i)) {
                CommentRole::InnerDoc => {
                    after_inner_end = Some(lexed.text_range(i).end);
                    i += 1;
                    continue;
                }
                CommentRole::Regular => {
                    i += 1;
                    continue;
                }
                CommentRole::OuterDoc => break,
            }
        }
        if kind == SyntaxKind::POUND {
            let mut j = i + 1;
            while j < n && lexed.kind(j).is_trivia() {
                j += 1;
            }
            if j < n && lexed.kind(j) == SyntaxKind::BANG {
                j += 1;
                while j < n && lexed.kind(j).is_trivia() {
                    j += 1;
                }
                let next_i = skip_balanced_brack(j)?;
                after_inner_end = Some(lexed.text_range(next_i - 1).end);
                i = next_i;
                continue;
            }
        }
        break;
    }

    let first_item_byte = if i < n && lexed.kind(i) != SyntaxKind::EOF {
        Some(lexed.text_range(i).start)
    } else {
        None
    };

    // 2. Scan leading `use ...;` / `pub use ...;` / `extern crate ...;` statements, allowing
    //    outer attributes (`#[cfg(...)]`) and outer docs ONLY when they decorate a `use` or
    //    `extern crate` statement.
    let mut last_use_end: Option<usize> = None;
    while i < n {
        let mut probe = i;
        while probe < n {
            let k = lexed.kind(probe);
            if k == SyntaxKind::EOF {
                break;
            }
            if k == SyntaxKind::WHITESPACE
                || matches!(
                    k,
                    SyntaxKind::COMMENT
                        | SyntaxKind::DOC_COMMENT
                        | SyntaxKind::OUTER_DOC_COMMENT
                        | SyntaxKind::INNER_DOC_COMMENT
                )
            {
                probe += 1;
                continue;
            }
            if k == SyntaxKind::POUND {
                let mut j = probe + 1;
                while j < n && lexed.kind(j).is_trivia() {
                    j += 1;
                }
                if j < n && lexed.kind(j) == SyntaxKind::L_BRACK {
                    probe = skip_balanced_brack(j)?;
                    continue;
                }
            }
            break;
        }
        if probe >= n || lexed.kind(probe) == SyntaxKind::EOF {
            break;
        }
        // Optional `pub` / `pub(...)` visibility prefix.
        let mut head = probe;
        if lexed.kind(head) == SyntaxKind::PUB_KW {
            head += 1;
            while head < n && lexed.kind(head).is_trivia() {
                head += 1;
            }
            if head < n && lexed.kind(head) == SyntaxKind::L_PAREN {
                head = skip_balanced_paren(head)?;
                while head < n && lexed.kind(head).is_trivia() {
                    head += 1;
                }
            }
        }
        let is_use = head < n && lexed.kind(head) == SyntaxKind::USE_KW;
        let is_extern_crate = head < n && lexed.kind(head) == SyntaxKind::EXTERN_KW && {
            let mut j = head + 1;
            while j < n && lexed.kind(j).is_trivia() {
                j += 1;
            }
            j < n && lexed.kind(j) == SyntaxKind::CRATE_KW
        };
        if !is_use && !is_extern_crate {
            break;
        }
        // Advance to terminating `;` at brace depth 0.
        let mut k = head + 1;
        let mut brace = 0i32;
        let mut found_semi = None;
        while k < n {
            match lexed.kind(k) {
                SyntaxKind::L_CURLY => brace += 1,
                SyntaxKind::R_CURLY => brace -= 1,
                SyntaxKind::SEMICOLON if brace <= 0 => {
                    found_semi = Some(k);
                    break;
                }
                SyntaxKind::EOF => break,
                _ => {}
            }
            k += 1;
        }
        let semi_tok = found_semi?;
        last_use_end = Some(lexed.text_range(semi_tok).end);
        i = semi_tok + 1;
    }

    Some(ModuleHeaderScan {
        after_inner_end,
        last_use_end,
        first_item_byte,
    })
}

/// Find a safe 0-based line number to insert a new top-level `use ...;` statement in `src`:
/// skips inner docs (`//!`, `/*!`) and `#![...]` inner attributes, inserts immediately after
/// the last leading `use`/`extern crate` statement, or BEFORE any outer doc (`///`, `/**`),
/// outer attribute (`#[...]`), or first item.
pub(super) fn find_module_use_insert_line(src: &str) -> Option<u32> {
    let scan = scan_module_header_tokens(src)?;
    let line_of = |byte: usize| -> u32 {
        src[..byte.min(src.len())]
            .bytes()
            .filter(|&b| b == b'\n')
            .count() as u32
    };
    if let Some(use_end) = scan.last_use_end {
        return Some(line_of(use_end.saturating_sub(1)) + 1);
    }
    let min_line = scan
        .after_inner_end
        .map(|e| line_of(e.saturating_sub(1)) + 1)
        .unwrap_or(0);
    if let Some(first_b) = scan.first_item_byte {
        return Some(line_of(first_b).max(min_line));
    }
    Some(min_line)
}

/// Compute a safe, properly indented `AutoImportEdit` inside an inline `mod foo { ... }` spanning
/// `[mod_start, mod_end)` when `byte_offset` sits inside its brace body. Accurately handles
/// multi-line, single-line, and mixed-line modules while preserving `#![...]` inner attributes,
/// `//!`/`/*!` inner docs, outer docs (`///`/`/**`), outer attributes (`#[...]`), and `extern crate`.
pub(super) fn find_inline_mod_use_insert_edit(
    src: &str,
    mod_start: u32,
    mod_end: u32,
    mod_name_end: u32,
    byte_offset: u32,
    import_path: &str,
    nl: &str,
) -> Option<AutoImportEdit> {
    let bytes = src.as_bytes();
    let m_start = (mod_start as usize).min(bytes.len());
    let m_end = (mod_end as usize).min(bytes.len());
    let search_start = (mod_name_end as usize).clamp(m_start, m_end);
    if search_start >= m_end {
        return None;
    }

    // Locate the opening `{` of `mod name { ... }`, skipping whitespace, comments, and any
    // leading outer `#[...]` attributes (when `mod_name_end == mod_start` from shard spans).
    let mut i = search_start;
    let mut open_brace = None;
    while i < m_end {
        if let Some(next) = crate::text_scan::skip_rust_comment(&bytes[..m_end], i) {
            i = next;
            continue;
        }
        if i + 1 < m_end && bytes[i] == b'#' && bytes[i + 1] == b'[' {
            if let Some(close) = crate::text_scan::find_matching_delim_byte(
                &bytes[..m_end],
                i + 1,
                b'[',
                b']',
                false,
                true,
                m_end,
            ) {
                i = close + 1;
                continue;
            }
            break;
        }
        if bytes[i] == b'{' {
            open_brace = Some(i);
            break;
        }
        if bytes[i] == b';' {
            return None;
        }
        i += 1;
    }
    let open_brace = open_brace?;
    if (byte_offset as usize) <= open_brace {
        return None;
    }

    let close_brace = if m_end > open_brace + 1 && bytes[m_end - 1] == b'}' {
        m_end - 1
    } else {
        m_end
    };
    if close_brace <= open_brace {
        return None;
    }

    let body = &src[open_brace + 1..close_brace];
    let scan = scan_module_header_tokens(body)?;
    let body_base = open_brace + 1;

    let line_of_abs = |abs_byte: usize| -> u32 {
        src[..abs_byte.min(src.len())]
            .bytes()
            .filter(|&b| b == b'\n')
            .count() as u32
    };

    let inline_edit_at = |anchor: usize| -> AutoImportEdit {
        let line_start = src[..anchor].rfind('\n').map_or(0, |p| p + 1);
        let insert_line = line_of_abs(line_start);
        let insert_col = src[line_start..anchor].encode_utf16().count() as u32;
        let next_byte = bytes.get(anchor).copied();
        let needs_trailing_space =
            !matches!(next_byte, None | Some(b' ' | b'\t' | b'\r' | b'\n' | b'}'));
        let new_text = if needs_trailing_space {
            format!(" use {import_path}; ")
        } else {
            format!(" use {import_path};")
        };
        AutoImportEdit {
            insert_line,
            insert_col,
            replace_end_line: None,
            replace_end_col: None,
            new_text,
            qualified_path: None,
        }
    };

    // Pure single-line inline module (`mod rg_nested { fn show<T: Display>() {} }`).
    if !body.contains('\n') {
        let rel_anchor = scan.last_use_end.or(scan.after_inner_end).unwrap_or(0);
        return Some(inline_edit_at(body_base + rel_anchor));
    }

    // Multi-line or mixed-line inline module: prefer line-oriented insertion whenever the
    // insertion boundary sits on a line break, falling back to exact inline column only when
    // the next item shares the exact same line as `{` / `#![...]` / `use ...;`.
    let indent = body
        .lines()
        .skip(1)
        .find(|l| !l.trim().is_empty())
        .map(|l| {
            let ws_len = l.bytes().take_while(|&b| b == b' ' || b == b'\t').count();
            l[..ws_len].to_owned()
        })
        .unwrap_or_else(|| {
            let mod_line_start = src[..m_start].rfind('\n').map_or(0, |p| p + 1);
            let mod_ws_len = src[mod_line_start..m_start]
                .bytes()
                .take_while(|&b| b == b' ' || b == b'\t')
                .count();
            format!("{}    ", &src[mod_line_start..mod_line_start + mod_ws_len])
        });

    if let Some(use_end) = scan.last_use_end {
        let abs_end = body_base + use_end;
        let end_line = line_of_abs(abs_end.saturating_sub(1));
        let rest_same_line = src[abs_end..close_brace]
            .split('\n')
            .next()
            .unwrap_or("")
            .trim();
        if !rest_same_line.is_empty() && !rest_same_line.starts_with("//") {
            return Some(inline_edit_at(abs_end));
        }
        return Some(AutoImportEdit {
            insert_line: end_line + 1,
            insert_col: 0,
            replace_end_line: None,
            replace_end_col: None,
            new_text: format!("{indent}use {import_path};{nl}"),
            qualified_path: None,
        });
    }

    if let Some(inner_end) = scan.after_inner_end {
        let abs_inner = body_base + inner_end;
        let inner_line = line_of_abs(abs_inner.saturating_sub(1));
        let rest_same_line = src[abs_inner..close_brace]
            .split('\n')
            .next()
            .unwrap_or("")
            .trim();
        if !rest_same_line.is_empty() && !rest_same_line.starts_with("//") {
            return Some(inline_edit_at(abs_inner));
        }
        let first_line = scan
            .first_item_byte
            .map(|b| line_of_abs(body_base + b))
            .unwrap_or(inner_line + 1);
        return Some(AutoImportEdit {
            insert_line: first_line.max(inner_line + 1),
            insert_col: 0,
            replace_end_line: None,
            replace_end_col: None,
            new_text: format!("{indent}use {import_path};{nl}"),
            qualified_path: None,
        });
    }

    if let Some(first_b) = scan.first_item_byte {
        let abs_first = body_base + first_b;
        if line_of_abs(abs_first) == line_of_abs(open_brace) {
            return Some(inline_edit_at(body_base));
        }
        return Some(AutoImportEdit {
            insert_line: line_of_abs(abs_first),
            insert_col: 0,
            replace_end_line: None,
            replace_end_col: None,
            new_text: format!("{indent}use {import_path};{nl}"),
            qualified_path: None,
        });
    }

    Some(AutoImportEdit {
        insert_line: line_of_abs(open_brace) + 1,
        insert_col: 0,
        replace_end_line: None,
        replace_end_col: None,
        new_text: format!("{indent}use {import_path};{nl}"),
        qualified_path: None,
    })
}

impl NavEngine {
    /// Phase 2 lazy completion item resolution (`completionItem/resolve`): loads full signature,
    /// container, and zero-copy `pread` doc comment ONLY for the single selected item.
    pub fn resolve_completion_item(
        &self,
        gid: GlobalDefId,
        overlay: Option<&DirtyOverlay>,
    ) -> Option<CompletionResolveInfo> {
        self.resolve_completion_item_checked(gid, None, None, overlay)
    }

    /// Version- and identity-checked Phase 2 lazy completion item resolution:
    /// verifies `expected_name` / `expected_kind` when supplied and refuses to dereference
    /// a disk shard definition whose file is currently shadowed by a live `DirtyOverlay`.
    pub fn resolve_completion_item_checked(
        &self,
        gid: GlobalDefId,
        expected_name: Option<&str>,
        expected_kind: Option<&str>,
        overlay: Option<&DirtyOverlay>,
    ) -> Option<CompletionResolveInfo> {
        let expected_name = expected_name.map(strip_macro_label_suffix);
        if is_overlay_def(gid.local_def) {
            let (of, odef) = overlay?.get_def(gid)?;
            if let Some(exp) = expected_name
                && odef.name != exp
            {
                return None;
            }
            if let Some(exp_k) = expected_kind
                && !expected_kind_matches(odef.kind, exp_k)
            {
                return None;
            }
            let container = odef.parent_overlay.and_then(|pi| {
                let p = of.defs.get(pi as usize)?;
                match p.kind {
                    DefKind::Impl => Some(if !p.signature.is_empty() {
                        p.signature.clone()
                    } else {
                        format!("impl {}", p.name)
                    }),
                    DefKind::Trait | DefKind::Struct | DefKind::Enum | DefKind::Union => {
                        Some(format!("{} {}", p.kind.as_str(), p.name))
                    }
                    _ => None,
                }
            });
            let detail = if !odef.signature.is_empty() {
                let sig = if odef.kind == DefKind::Fn {
                    let eval = |e: &str| self.resolver.is_overlay_cfg_active(gid.crate_id, e);
                    filter_active_fn_sig_params(&odef.signature, &eval)
                        .unwrap_or_else(|| odef.signature.clone())
                } else {
                    odef.signature.clone()
                };
                Some(sig)
            } else {
                Some(format!("{} {}", odef.kind.as_str(), odef.name))
            };
            return Some(CompletionResolveInfo {
                detail,
                doc: of.def_doc(odef),
                container,
                auto_import: None,
            });
        }

        if gid.local_def == MOD_ROOT {
            let cname = self.world.crate_name(gid.crate_id);
            if let Some(exp) = expected_name
                && cname != exp
            {
                return None;
            }
            return Some(CompletionResolveInfo {
                detail: Some(format!("crate {cname}")),
                doc: None,
                container: None,
                auto_import: None,
            });
        }

        let shard = self.cache.get_shard(gid.crate_id)?;
        let view = shard.view();
        let all_defs = view.defs();
        let rec = all_defs.get(gid.local_def as usize)?;
        // Never resolve a disk shard def whose file (or owning include file) has unsaved edits in `DirtyOverlay`:
        // its byte spans and symbol set may no longer match the live buffer.
        if overlay.is_some_and(|ov| ov.is_file_dirty(gid.crate_id, rec.file_id)) {
            return None;
        }
        let kind = unpack_kind(rec.kind_flags);
        let name = strip_raw_ident(view.def_name(rec));
        if let Some(exp) = expected_name
            && name != exp
        {
            return None;
        }
        if let Some(exp_k) = expected_kind
            && !expected_kind_matches(kind, exp_k)
        {
            return None;
        }
        let (_, sig) = view.def_sig(rec);
        let file_path = view.file_path(rec.file_id);
        let doc = self.read_def_doc(gid, overlay, file_path);

        let detail = if !sig.is_empty() {
            let filtered = if kind == DefKind::Fn {
                let eval = |e: &str| self.resolver.is_overlay_cfg_active(gid.crate_id, e);
                filter_active_fn_sig_params(sig, &eval)
            } else {
                None
            };
            Some(filtered.unwrap_or_else(|| sig.to_owned()))
        } else {
            Some(format!("{} {name}", kind.as_str()))
        };

        let container = if rec.parent_def != u32::MAX
            && let Some(pdef) = all_defs.get(rec.parent_def as usize)
        {
            let pkind = unpack_kind(pdef.kind_flags);
            match pkind {
                DefKind::Impl => {
                    let (_, psig) = view.def_sig(pdef);
                    if !psig.is_empty() {
                        Some(psig.to_owned())
                    } else {
                        let pname = view.def_name(pdef);
                        (!pname.is_empty()).then(|| format!("impl {pname}"))
                    }
                }
                DefKind::Trait | DefKind::Struct | DefKind::Enum | DefKind::Union => {
                    let pname = view.def_name(pdef);
                    (!pname.is_empty()).then(|| format!("{} {pname}", pkind.as_str()))
                }
                _ => None,
            }
        } else {
            let owner_mod = Resolver::def_owner_mod_fast(&view, gid.local_def);
            let mpath = Resolver::module_path_fast(&view, owner_mod);
            let cname = self.world.crate_name(gid.crate_id);
            if mpath == "crate" || mpath.is_empty() {
                Some(cname.to_owned())
            } else if let Some(rest) = mpath.strip_prefix("crate::") {
                Some(format!("{cname}::{rest}"))
            } else {
                Some(format!("{cname}::{mpath}"))
            }
        };

        Some(CompletionResolveInfo {
            detail,
            doc,
            container,
            auto_import: None,
        })
    }

    /// Lazily compute a safe module-level `use ...;` insertion edit during Phase 2
    /// (`completionItem/resolve`) for file top-level scope (byte offset 0).
    pub fn compute_auto_import_edit(
        &self,
        file: &Path,
        gid: GlobalDefId,
        expected_name: &str,
        src_override: Option<&str>,
        overlay: Option<&DirtyOverlay>,
    ) -> Option<AutoImportEdit> {
        self.compute_auto_import_edit_at(file, gid, expected_name, 0, src_override, overlay)
    }

    /// Lazily compute a safe scope-aware `use ...;` insertion edit during Phase 2
    /// (`completionItem/resolve`) at `byte_offset` (supporting file top-level as well as single-
    /// and multi-level inline `mod { ... }` scopes). Performs zero work in Phase 1 and
    /// conservatively returns `None` whenever the symbol is already in scope, shadowed, ambiguous,
    /// private, or lacks a clean insertion site inside its owning module.
    pub fn compute_auto_import_edit_at(
        &self,
        file: &Path,
        gid: GlobalDefId,
        expected_name: &str,
        byte_offset: u32,
        src_override: Option<&str>,
        overlay: Option<&DirtyOverlay>,
    ) -> Option<AutoImportEdit> {
        if expected_name.is_empty() || gid.local_def == MOD_ROOT {
            return None;
        }
        let loaded = self
            .resolve_file_overlay(file, src_override, overlay)
            .ok()?;
        let (from_crate, file_id, src, eff_overlay) = (
            loaded.crate_id,
            loaded.file_id,
            &*loaded.src,
            loaded.overlay(),
        );
        if (byte_offset as usize) > src.len() {
            return None;
        }
        let (from_mod, inline_path, _) =
            self.scope_context_at(from_crate, file_id, byte_offset, eff_overlay)?;
        self.compute_auto_import_edit_at_resolved(
            from_crate,
            file_id,
            from_mod,
            &inline_path,
            src,
            byte_offset,
            gid,
            expected_name,
            eff_overlay,
        )
    }

    /// Return a visibility-verified accessible Rust path to `gid` from `(from_crate, from_mod, inline_path)`
    /// (e.g. `std::fmt::Formatter`, `std::fmt::Result`, `crate::foo::MyEnum`), reusing flyimport's
    /// shortest public re-export and `core`/`std` remapping logic.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn accessible_path_for_def_in_scope(
        &self,
        from_crate: u16,
        file_id: u16,
        from_mod: u32,
        inline_path: &[String],
        gid: GlobalDefId,
        expected_name: &str,
        eff_overlay: Option<&DirtyOverlay>,
    ) -> Option<String> {
        let ai = self.compute_auto_import_edit_at_resolved(
            from_crate,
            file_id,
            from_mod,
            inline_path,
            "",
            0,
            gid,
            expected_name,
            eff_overlay,
        )?;
        if let Some(qp) = ai.qualified_path {
            return Some(qp);
        }
        let p = ai
            .new_text
            .trim()
            .trim_start_matches("use ")
            .trim_end_matches(';')
            .trim();
        (!p.is_empty()).then(|| p.to_owned())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compute_auto_import_edit_at_resolved(
        &self,
        from_crate: u16,
        file_id: u16,
        from_mod: u32,
        inline_path: &[String],
        src: &str,
        byte_offset: u32,
        mut gid: GlobalDefId,
        expected_name_in: &str,
        eff_overlay: Option<&DirtyOverlay>,
    ) -> Option<AutoImportEdit> {
        let expected_name_in = strip_macro_label_suffix(expected_name_in);
        let eff_from_mod = self
            .resolver
            .effective_shard_mod(from_crate, from_mod, inline_path);

        // If `gid` is a trait assoc item (`DefKind::Fn | DefKind::Const` whose parent is `DefKind::Trait`),
        // redirect auto-import to the parent trait (e.g. `contract::Pausable::resume` -> `use contract::Pausable;`).
        let mut for_trait_method = false;
        let mut for_unresolved_qualifier = false;
        let redirected_name: String;
        let expected_name: &str = if let Some(info) = self.resolver.def_info(gid, eff_overlay)
            && matches!(info.kind, DefKind::Fn | DefKind::Const)
            && strip_raw_ident(&info.name) == expected_name_in
            && let Some(parent_gid) = info.parent_def
            && let Some(pinfo) = self.resolver.def_info(parent_gid, eff_overlay)
            && pinfo.kind == DefKind::Trait
        {
            for_trait_method = true;
            gid = parent_gid;
            redirected_name = strip_raw_ident(&pinfo.name).to_owned();
            &redirected_name
        } else if let CompletionTrigger::PathMember {
            segments,
            is_global: false,
            ..
        } = detect_completion_trigger(src, byte_offset)
            && let Some(first_seg) = segments.first()
            && !matches!(first_seg.as_str(), "crate" | "self" | "super")
        {
            // Unresolved qualifier (`bar::baz::Ite$0` -> `use foo::bar;`, `Item::TEST_A$0` -> `use foo::Item;`,
            // `bar::Item::TEST_A$0` -> `use foo::bar;`): redirect import to the ancestor container
            // matching `segments[0]`!
            let mut found_qual: Option<GlobalDefId> = None;
            if let Some(sh) = self.cache.get_shard(gid.crate_id) {
                let view = sh.view();
                let mut cur_def = gid.local_def;
                for _ in 0..8 {
                    let Some(rec) = view.defs().get(cur_def as usize) else {
                        break;
                    };
                    if strip_raw_ident(view.def_name(rec)) == first_seg.as_str()
                        && matches!(
                            unpack_kind(rec.kind_flags),
                            DefKind::Module
                                | DefKind::Struct
                                | DefKind::Enum
                                | DefKind::Union
                                | DefKind::Trait
                        )
                    {
                        found_qual = Some(GlobalDefId {
                            crate_id: gid.crate_id,
                            local_def: cur_def,
                        });
                        break;
                    }
                    if rec.parent_def == u32::MAX {
                        break;
                    }
                    // If parent is an `impl Item { ... }`, resolve `Item` in the same module.
                    let p_rec = view.defs().get(rec.parent_def as usize);
                    if let Some(pr) = p_rec
                        && unpack_kind(pr.kind_flags) == DefKind::Impl
                    {
                        let hdr = parse_impl_header(view.def_sig(pr).1);
                        let imod = Resolver::def_owner_mod_fast(&view, rec.parent_def);
                        if hdr.self_type_head == first_seg.as_str()
                            && let Some(mt) = self.resolver.get_mod_tree(gid.crate_id)
                            && let Some(defs) = mt.mod_item_defs(imod, first_seg.as_str())
                            && let Some(&sdef) = defs.first()
                        {
                            found_qual = Some(GlobalDefId {
                                crate_id: gid.crate_id,
                                local_def: sdef,
                            });
                            break;
                        }
                    }
                    cur_def = rec.parent_def;
                }
                if found_qual.is_none()
                    && let Some(mt) = self.resolver.get_mod_tree(gid.crate_id)
                {
                    let mut mcur = Resolver::def_owner_mod_fast(&view, gid.local_def);
                    for _ in 0..16 {
                        if mcur == MOD_ROOT {
                            break;
                        }
                        if mt.mod_name(mcur) == Some(first_seg.as_str()) {
                            found_qual = Some(GlobalDefId {
                                crate_id: gid.crate_id,
                                local_def: mcur,
                            });
                            break;
                        }
                        mcur = mt.mod_parent.get(&mcur).copied().unwrap_or(MOD_ROOT);
                    }
                }
            }
            if let Some(qgid) = found_qual {
                for_unresolved_qualifier = true;
                gid = qgid;
                redirected_name = first_seg.clone();
                &redirected_name
            } else {
                expected_name_in
            }
        } else {
            expected_name_in
        };

        // 1. Validate target `gid` is a top-level importable item matching `expected_name`.
        let (target_kind, target_vis, target_owner_mod) = if is_overlay_def(gid.local_def) {
            let (of, odef) = eff_overlay?.get_def(gid)?;
            let is_assoc_or_member = odef.parent_overlay.is_some_and(|p| {
                of.defs
                    .get(p as usize)
                    .is_none_or(|pd| pd.kind != DefKind::Module)
            });
            if is_assoc_or_member
                || strip_raw_ident(&odef.name) != expected_name
                || !self.resolver.is_overlay_file_active(of, eff_overlay)
                || !self.resolver.is_overlay_def_cfg_active(of, odef)
            {
                return None;
            }
            (odef.kind, odef.vis, of.owning_mod)
        } else {
            let sh = self.cache.get_shard(gid.crate_id)?;
            let view = sh.view();
            let rec = view.defs().get(gid.local_def as usize)?;
            let is_assoc_or_member = rec.parent_def != u32::MAX
                && view
                    .defs()
                    .get(rec.parent_def as usize)
                    .is_some_and(|p| unpack_kind(p.kind_flags) != DefKind::Module);
            if is_assoc_or_member {
                return None;
            }
            if eff_overlay.is_some_and(|ov| ov.is_file_dirty(gid.crate_id, rec.file_id)) {
                // When the target file is open in `eff_overlay` (e.g. unresolved qualifier
                // `Item::TEST_A` referencing `mod foo { pub struct Item; }` in the same file),
                // remap to the matching live overlay def instead of bailing out!
                let remapped = eff_overlay
                    .and_then(|ov| ov.get(gid.crate_id, rec.file_id))
                    .and_then(|of| {
                        let want_kind = unpack_kind(rec.kind_flags);
                        of.defs
                            .iter()
                            .find(|d| {
                                d.kind == want_kind && strip_raw_ident(&d.name) == expected_name
                            })
                            .map(|d| (of.global_def_id(d.idx), d.kind, d.vis, of.owning_mod))
                    });
                if let Some((ogid, okind, ovis, omod)) = remapped {
                    gid = ogid;
                    (okind, ovis, omod)
                } else {
                    return None;
                }
            } else {
                if strip_raw_ident(view.def_name(rec)) != expected_name {
                    return None;
                }
                let (cfg_id, _) = view.def_sig(rec);
                if !self.world.is_cfg_active(gid.crate_id, cfg_id) {
                    return None;
                }
                let owner_mod = Resolver::def_owner_mod_fast(&view, gid.local_def);
                (
                    unpack_kind(rec.kind_flags),
                    rsym_store::unpack_vis(rec.kind_flags),
                    owner_mod,
                )
            }
        };
        if matches!(
            target_kind,
            DefKind::Impl | DefKind::Field | DefKind::Variant
        ) {
            return None;
        }
        let target_cname_pre = self.world.crate_name(gid.crate_id);
        let from_edition = self.resolver.crate_edition(from_crate);
        let no_prelude =
            self.resolver
                .is_no_implicit_prelude(from_crate, from_mod, inline_path, eff_overlay);
        if !no_prelude
            && is_std_prelude_def(target_cname_pre, target_kind, expected_name, from_edition)
        {
            return None;
        }
        if gid.crate_id != from_crate && target_vis != Visibility::Pub {
            return None;
        }

        // 2. Check existing bindings & aliases in THIS module scope:
        //    - If `expected_name` ALREADY resolves to `gid`, no import or qualification is needed.
        //    - If THIS module already imports `gid` via an explicit `use ... as Alias;`, reuse `Alias`!
        //    - If THIS module declares or imports a DIFFERENT symbol with `expected_name` (e.g.
        //      `struct Display;` when completing trait `Display`), do NOT insert a conflicting
        //      `use` (E0252/E0255) and do NOT return `None` (which would leave bare `Display` ->
        //      E0404); emit a conflict-free qualified path replacement instead!
        let existing_resolved = self.resolver.resolve_path_with_overlay(
            from_crate,
            from_mod,
            inline_path,
            None,
            &[expected_name],
            false,
            0,
            eff_overlay,
        );
        let lex_shadows = if !for_trait_method && !src.is_empty() {
            let (ident_start, _, _) = ident_span_at(src, byte_offset);
            let before = &src[..(ident_start as usize).min(src.len())];
            if before.contains(expected_name) || before.contains(" as ") || before.contains("mod ")
            {
                let tree = self.resolver.build_syntax_tree_for_offset(
                    from_crate,
                    file_id,
                    src,
                    byte_offset,
                    eff_overlay,
                );
                collect_lexical_shadows_at(&tree, src, byte_offset, true, &|cfg| {
                    self.resolver.is_overlay_cfg_active(from_crate, cfg)
                })
            } else {
                LexicalShadows::default()
            }
        } else {
            LexicalShadows::default()
        };
        let target_lex_shadowed =
            !for_trait_method && lex_shadows.shadows_kind(expected_name, Some(target_kind));
        if existing_resolved.contains(&gid) && !target_lex_shadowed {
            return None;
        }
        let mut has_active_name_collision = target_lex_shadowed;
        if let Some(ov) = eff_overlay
            && let Some(of) = ov.get(from_crate, file_id)
        {
            for (idx, (imp_inline, imp)) in of.imports.iter().enumerate() {
                if imp_inline.as_slice() != inline_path
                    || !self.resolver.is_overlay_import_cfg_active(of, idx)
                    || imp.is_glob
                {
                    continue;
                }
                if !imp.alias.is_empty() && !imp.path.is_empty() {
                    let segs: Vec<&str> = imp.path.iter().map(String::as_str).collect();
                    if self
                        .resolver
                        .resolve_path_with_overlay(
                            from_crate,
                            from_mod,
                            inline_path,
                            None,
                            &segs,
                            imp.is_global,
                            0,
                            eff_overlay,
                        )
                        .contains(&gid)
                    {
                        if for_trait_method {
                            // Any active alias (`use Trait as _;` or `as Alias;`) already brings
                            // the trait's methods into scope!
                            return None;
                        }
                        if imp.alias != "_" {
                            if lex_shadows.shadows_kind(&imp.alias, Some(target_kind)) {
                                has_active_name_collision = true;
                            } else {
                                return Some(AutoImportEdit {
                                    insert_line: 0,
                                    insert_col: 0,
                                    replace_end_line: None,
                                    replace_end_col: None,
                                    new_text: String::new(),
                                    qualified_path: Some(imp.alias.clone()),
                                });
                            }
                        }
                    }
                }
                if imp.local_name() == Some(expected_name) {
                    has_active_name_collision = true;
                }
            }
            for d in &of.defs {
                if d.inline_mod_path.as_slice() == inline_path
                    && d.parent_overlay.is_none_or(|p| {
                        of.defs
                            .get(p as usize)
                            .is_some_and(|pd| pd.kind == DefKind::Module)
                    })
                    && d.kind != DefKind::Impl
                    && strip_raw_ident(&d.name) == expected_name
                    && self.resolver.is_overlay_def_cfg_active(of, d)
                {
                    if of.global_def_id(d.idx) == gid {
                        return None;
                    }
                    if def_kinds_share_namespace(d.kind, target_kind) {
                        has_active_name_collision = true;
                    }
                }
            }
        } else if let Some(shard_mod) =
            self.resolver
                .exact_shard_mod(from_crate, from_mod, inline_path)
            && let Some(mt) = self.resolver.get_mod_tree(from_crate)
        {
            for imp in mt.mod_imports(shard_mod) {
                if eff_overlay.is_some_and(|ov| ov.shadows_shard_import(from_crate, imp.file_id))
                    || imp.is_glob
                {
                    continue;
                }
                if !imp.alias.is_empty() && !imp.path_is_empty() {
                    let segs = imp.path_refs();
                    if self
                        .resolver
                        .resolve_path_with_overlay(
                            from_crate,
                            shard_mod,
                            &[],
                            None,
                            &segs,
                            imp.is_global,
                            0,
                            eff_overlay,
                        )
                        .contains(&gid)
                    {
                        if for_trait_method {
                            return None;
                        }
                        if imp.alias != "_" {
                            if lex_shadows.shadows_kind(imp.alias, Some(target_kind)) {
                                has_active_name_collision = true;
                            } else {
                                return Some(AutoImportEdit {
                                    insert_line: 0,
                                    insert_col: 0,
                                    replace_end_line: None,
                                    replace_end_col: None,
                                    new_text: String::new(),
                                    qualified_path: Some(imp.alias.to_owned()),
                                });
                            }
                        }
                    }
                }
                if imp.local_name() == Some(expected_name) {
                    has_active_name_collision = true;
                }
            }
            if let Some(defs) = mt.mod_item_defs(shard_mod, expected_name)
                && let Some(sh) = self.cache.get_shard(from_crate)
            {
                let view = sh.view();
                for &ldef in defs {
                    let Some(rec) = view.defs().get(ldef as usize) else {
                        continue;
                    };
                    let dk = unpack_kind(rec.kind_flags);
                    let is_outline = (rec.kind_flags & rsym_store::DEF_FLAG_OUTLINE_MOD) != 0;
                    if eff_overlay.is_some_and(|ov| {
                        ov.shadows_shard_def(from_crate, rec.file_id, dk, is_outline, expected_name)
                    }) {
                        continue;
                    }
                    if (GlobalDefId {
                        crate_id: from_crate,
                        local_def: ldef,
                    }) == gid
                    {
                        return None;
                    }
                    if def_kinds_share_namespace(dk, target_kind) {
                        has_active_name_collision = true;
                    }
                }
            }
        }
        if !has_active_name_collision && !existing_resolved.is_empty() {
            let collides_non_prelude = existing_resolved.iter().any(|&d| {
                self.resolver.def_info(d, eff_overlay).is_some_and(|di| {
                    def_kinds_share_namespace(di.kind, target_kind)
                        && !is_std_prelude_def(
                            self.world.crate_name(d.crate_id),
                            di.kind,
                            expected_name,
                            from_edition,
                        )
                })
            });
            if collides_non_prelude {
                has_active_name_collision = true;
            }
        }

        let verify_path = |segs: &[&str]| -> bool {
            let resolved = self.resolver.resolve_path_with_overlay(
                from_crate,
                from_mod,
                inline_path,
                None,
                segs,
                false,
                0,
                eff_overlay,
            );
            if !resolved.contains(&gid) {
                return false;
            }
            // Reject ambiguous paths that also resolve to a different definition of the same kind.
            resolved.iter().all(|&d| {
                d == gid
                    || self
                        .resolver
                        .def_info(d, eff_overlay)
                        .is_some_and(|di| di.kind != target_kind)
            })
        };

        // Collect defining module chain from outermost child of `MOD_ROOT` down to `target_owner_mod`.
        let target_mt = self.resolver.get_mod_tree(gid.crate_id);
        let mut mod_chain: Vec<(u32, String)> = Vec::new();
        if target_owner_mod != MOD_ROOT
            && let Some(mt) = target_mt.as_deref()
        {
            let mut cur = target_owner_mod;
            for _ in 0..32 {
                if cur == MOD_ROOT {
                    break;
                }
                let Some(mname) = mt.mod_name(cur) else {
                    mod_chain.clear();
                    break;
                };
                mod_chain.push((cur, mname.to_owned()));
                let Some(&parent) = mt.mod_parent.get(&cur) else {
                    break;
                };
                if parent == cur {
                    break;
                }
                cur = parent;
            }
            mod_chain.reverse();
        }
        // When `gid` lives inside an inline module of an unsaved `DirtyOverlay` file, its
        // `target_owner_mod` is the file's outer module while the inline module hops live in
        // `OverlayDef::inline_mod_path`. Collect those hops so `crate::inline_mod::Item` resolves!
        let overlay_inline_mods: Vec<(String, Visibility)> = if is_overlay_def(gid.local_def)
            && let Some((of, od)) = eff_overlay.and_then(|ov| ov.get_def(gid))
            && !od.inline_mod_path.is_empty()
        {
            let mut out = Vec::with_capacity(od.inline_mod_path.len());
            for depth_i in 0..od.inline_mod_path.len() {
                let mname = &od.inline_mod_path[depth_i];
                let parent_slice = &od.inline_mod_path[..depth_i];
                let mvis = of
                    .defs
                    .iter()
                    .find(|d| {
                        d.kind == DefKind::Module
                            && d.inline_mod_path.as_slice() == parent_slice
                            && strip_raw_ident(&d.name) == mname.as_str()
                    })
                    .map(|d| d.vis)
                    .unwrap_or(Visibility::Private);
                out.push((mname.clone(), mvis));
            }
            out
        } else {
            Vec::new()
        };

        let import_path = if gid.crate_id == from_crate {
            let mt_ref = target_mt.as_deref();
            // 3a. Same-crate root re-export or root item (`crate::Name`).
            let mut found: Option<String> = None;
            if target_owner_mod == MOD_ROOT && overlay_inline_mods.is_empty() {
                if mod_item_visible_from(
                    from_crate,
                    eff_from_mod,
                    from_crate,
                    MOD_ROOT,
                    target_vis,
                    mt_ref,
                ) && verify_path(&["crate", expected_name])
                {
                    found = Some(format!("crate::{expected_name}"));
                }
            } else {
                // Check `crate::Name` if `MOD_ROOT` publicly re-exports `gid`.
                let root_reexports = mt_ref.is_some_and(|mt| {
                    mt.mod_imports(MOD_ROOT).any(|imp| {
                        !eff_overlay
                            .is_some_and(|ov| ov.shadows_shard_import(from_crate, imp.file_id))
                            && imp.is_pub
                            && (imp.is_glob || imp.local_name() == Some(expected_name))
                    })
                });
                if root_reexports && verify_path(&["crate", expected_name]) {
                    found = Some(format!("crate::{expected_name}"));
                }
                if found.is_none() && (!mod_chain.is_empty() || !overlay_inline_mods.is_empty()) {
                    // Walk from outermost ancestor module down to `target_owner_mod`, verifying
                    // every module hop is visible from `from_mod`.
                    let mut all_mods_visible = true;
                    let mut segs: Vec<&str> =
                        Vec::with_capacity(mod_chain.len() + overlay_inline_mods.len() + 2);
                    segs.push("crate");
                    for (idx, (mid, mname)) in mod_chain.iter().enumerate() {
                        let parent_mod = mt_ref
                            .and_then(|mt| mt.mod_parent.get(mid).copied())
                            .unwrap_or(MOD_ROOT);
                        let mvis = self
                            .resolver
                            .def_info(
                                GlobalDefId {
                                    crate_id: from_crate,
                                    local_def: *mid,
                                },
                                eff_overlay,
                            )
                            .map(|i| i.vis)
                            .unwrap_or(Visibility::Private);
                        if !mod_item_visible_from(
                            from_crate,
                            eff_from_mod,
                            from_crate,
                            parent_mod,
                            mvis,
                            mt_ref,
                        ) {
                            all_mods_visible = false;
                            break;
                        }
                        segs.push(mname.as_str());
                        let is_leaf = idx + 1 == mod_chain.len() && overlay_inline_mods.is_empty();
                        let allowed = if is_leaf {
                            mod_item_visible_from(
                                from_crate,
                                eff_from_mod,
                                from_crate,
                                target_owner_mod,
                                target_vis,
                                mt_ref,
                            )
                        } else {
                            mt_ref.is_some_and(|mt| {
                                mt.mod_imports(*mid).any(|imp| {
                                    !eff_overlay.is_some_and(|ov| {
                                        ov.shadows_shard_import(from_crate, imp.file_id)
                                    }) && imp.is_pub
                                        && (imp.is_glob || imp.local_name() == Some(expected_name))
                                })
                            })
                        };
                        if allowed {
                            segs.push(expected_name);
                            if verify_path(&segs) {
                                found = Some(segs.join("::"));
                                break;
                            }
                            segs.pop();
                        }
                    }
                    if found.is_none() && all_mods_visible && !overlay_inline_mods.is_empty() {
                        let mut ov_vis_ok = true;
                        for (idx, (mname, mvis)) in overlay_inline_mods.iter().enumerate() {
                            let same_or_ancestor = eff_from_mod == target_owner_mod
                                && inline_path.len() >= idx
                                && inline_path[..idx]
                                    .iter()
                                    .zip(overlay_inline_mods[..idx].iter())
                                    .all(|(a, (b, _))| a == b);
                            let hop_ok = matches!(
                                mvis,
                                Visibility::Pub | Visibility::PubCrate | Visibility::PubSuper
                            ) || same_or_ancestor;
                            if !hop_ok {
                                ov_vis_ok = false;
                                break;
                            }
                            segs.push(mname.as_str());
                        }
                        let leaf_ok = ov_vis_ok
                            && (matches!(
                                target_vis,
                                Visibility::Pub | Visibility::PubCrate | Visibility::PubSuper
                            ) || (eff_from_mod == target_owner_mod
                                && inline_path.len() >= overlay_inline_mods.len()
                                && inline_path[..overlay_inline_mods.len()]
                                    .iter()
                                    .zip(overlay_inline_mods.iter())
                                    .all(|(a, (b, _))| a == b)));
                        if leaf_ok {
                            segs.push(expected_name);
                            if verify_path(&segs) {
                                found = Some(segs.join("::"));
                            }
                            segs.pop();
                        }
                    }
                }
            }
            found?
        } else {
            // 3b. External / workspace dep / sysroot crate.
            let mut direct_roots: Vec<&str> = Vec::new();
            for dep in self.world.crate_deps(from_crate) {
                if dep.to_crate == gid.crate_id {
                    let ename = self.world.str_at(dep.extern_name_off);
                    if !ename.is_empty() && !direct_roots.contains(&ename) {
                        direct_roots.push(ename);
                    }
                }
            }

            let target_cname = self.world.crate_name(gid.crate_id);
            let is_sysroot_target = matches!(target_cname, "std" | "core" | "alloc" | "proc_macro");
            if is_sysroot_target {
                if matches!(target_cname, "core" | "alloc")
                    && self.world.resolve_extern_crate(from_crate, "std").is_some()
                    && !direct_roots.contains(&"std")
                {
                    direct_roots.insert(0, "std");
                }
                if !direct_roots.contains(&target_cname) {
                    direct_roots.push(target_cname);
                }
            }

            let mut resolved_paths: Vec<String> = Vec::new();
            for &root_name in &direct_roots {
                // Shortest public re-export at crate root first (`ignore::WalkState`).
                if verify_path(&[root_name, expected_name]) {
                    resolved_paths.push(format!("{root_name}::{expected_name}"));
                    if is_sysroot_target && root_name == "std" {
                        break;
                    }
                    continue;
                }
                // Walk ancestor modules from outermost to defining module (`std::sync::RwLock`).
                let mut segs: Vec<&str> = Vec::with_capacity(mod_chain.len() + 2);
                segs.push(root_name);
                let mut matched = false;
                for (_, mname) in &mod_chain {
                    segs.push(mname.as_str());
                    segs.push(expected_name);
                    if verify_path(&segs) {
                        resolved_paths.push(segs.join("::"));
                        matched = true;
                        break;
                    }
                    segs.pop();
                }
                if matched && is_sysroot_target && root_name == "std" {
                    break;
                }
            }

            // Transitive dependency re-exported at a direct dependency's crate root.
            if resolved_paths.is_empty() && direct_roots.is_empty() {
                for dep in self.world.crate_deps(from_crate) {
                    if !self.world.crate_reaches(gid.crate_id, dep.to_crate) {
                        continue;
                    }
                    let ename = self.world.str_at(dep.extern_name_off);
                    if ename.is_empty() {
                        continue;
                    }
                    if verify_path(&[ename, expected_name]) {
                        let p = format!("{ename}::{expected_name}");
                        if !resolved_paths.contains(&p) {
                            resolved_paths.push(p);
                        }
                        if resolved_paths.len() > 1 {
                            break;
                        }
                    }
                }
            }

            // Only emit auto-import when there is a single unique accessible path.
            if resolved_paths.len() != 1 {
                return None;
            }
            resolved_paths.pop()?
        };

        // 4. Detect whether THIS module scope already declares an inactive `#[cfg(...)]`-gated
        //    import or item with the same `expected_name`. Inserting an unconditional `use` would
        //    compile on the current target but fail with `rustc E0252` when that `#[cfg]` flips
        //    active; emit a conflict-free fully qualified path replacement instead!
        let mut has_inactive_cfg_name_collision = false;
        if let Some(ov) = eff_overlay
            && let Some(of) = ov.get(from_crate, file_id)
        {
            let inactive_imp = of
                .imports
                .iter()
                .enumerate()
                .any(|(idx, (imp_inline, imp))| {
                    imp_inline.as_slice() == inline_path
                        && !imp.is_glob
                        && imp.local_name() == Some(expected_name)
                        && !self.resolver.is_overlay_import_cfg_active(of, idx)
                });
            let inactive_def = of.defs.iter().any(|d| {
                d.inline_mod_path.as_slice() == inline_path
                    && d.parent_overlay.is_none_or(|p| {
                        of.defs
                            .get(p as usize)
                            .is_some_and(|pd| pd.kind == DefKind::Module)
                    })
                    && d.kind != DefKind::Impl
                    && strip_raw_ident(&d.name) == expected_name
                    && !self.resolver.is_overlay_def_cfg_active(of, d)
            });
            has_inactive_cfg_name_collision = inactive_imp || inactive_def;
        } else if let Some(sh) = self.cache.get_shard(from_crate) {
            let view = sh.view();
            let inactive_imp = view.imports().iter().any(|edge| {
                if (edge.flags_cfg & IMPORT_FLAG_GLOB) != 0 {
                    return false;
                }
                if self
                    .world
                    .is_cfg_active(from_crate, import_cfg_id(edge.flags_cfg))
                {
                    return false;
                }
                let owner = if edge.src_mod == MOD_ROOT {
                    MOD_ROOT
                } else if (edge.src_mod & 0x8000_0000) != 0 {
                    let fid = edge.src_mod & 0x7FFF_FFFF;
                    self.resolver
                        .get_mod_tree(from_crate)
                        .and_then(|mt| mt.file_to_mod.get(fid as usize).copied())
                        .unwrap_or(MOD_ROOT)
                } else {
                    edge.src_mod
                };
                if owner != eff_from_mod {
                    return false;
                }
                let lname = if edge.alias_name != 0 {
                    strip_raw_ident(view.str_at(edge.alias_name))
                } else {
                    let raw = view.str_at(edge.path_off);
                    strip_raw_ident(raw.rsplit("::").next().unwrap_or(raw))
                };
                lname == expected_name
            });
            let inactive_def = view.defs().iter().enumerate().any(|(idx, rec)| {
                if rec.file_id != file_id {
                    return false;
                }
                let (cfg_id, _) = view.def_sig(rec);
                if self.world.is_cfg_active(from_crate, cfg_id) {
                    return false;
                }
                if unpack_kind(rec.kind_flags) == DefKind::Impl {
                    return false;
                }
                strip_raw_ident(view.def_name(rec)) == expected_name
                    && Resolver::def_owner_mod_fast(&view, idx as u32) == eff_from_mod
            });
            has_inactive_cfg_name_collision = inactive_imp || inactive_def;
        }

        let prefer_underscore = for_trait_method && {
            if is_overlay_def(gid.local_def) {
                eff_overlay
                    .and_then(|ov| ov.get_def(gid))
                    .is_some_and(|(of, od)| {
                        window_before_byte(&of.src, od.name_start as usize, 256)
                            .contains("prefer_underscore_import")
                    })
            } else {
                AttrCheckCache::read_before_window_uncached(self, gid)
                    .is_some_and(|w| w.contains("prefer_underscore_import"))
            }
        };
        let import_path = if (for_unresolved_qualifier || prefer_underscore)
            && from_mod == MOD_ROOT
            && inline_path.is_empty()
            && let Some(stripped) = import_path.strip_prefix("crate::")
        {
            stripped.to_owned()
        } else {
            import_path
        };
        let import_spec =
            if has_inactive_cfg_name_collision || has_active_name_collision || prefer_underscore {
                if for_trait_method {
                    // For dot-method calls (`x.fmt()`), bring the trait's methods into scope via
                    // `use path::Trait as _;` without colliding with any active/inactive binding.
                    format!("{import_path} as _")
                } else {
                    let first_seg = import_path.split("::").next().unwrap_or("");
                    let safe_path = if !first_seg.is_empty()
                        && !matches!(first_seg, "crate" | "self" | "super")
                        && !import_path.starts_with("::")
                        && lex_shadows.type_names.contains(first_seg)
                    {
                        format!("::{import_path}")
                    } else {
                        import_path
                    };
                    return Some(AutoImportEdit {
                        insert_line: 0,
                        insert_col: 0,
                        replace_end_line: None,
                        replace_end_col: None,
                        new_text: String::new(),
                        qualified_path: Some(safe_path),
                    });
                }
            } else {
                import_path
            };

        let nl = detect_line_ending(src, byte_offset as usize);

        // 5. Choose the insertion site: top-level fast path vs. enclosing inline `mod { ... }`.
        let inline_mod_span: Option<(u32, u32, u32)> = if let Some(ov) = eff_overlay
            && let Some(of) = ov.get(from_crate, file_id)
        {
            if inline_path.is_empty() {
                None
            } else {
                let mdef = of.innermost_inline_mod_at(byte_offset)?;
                Some((
                    mdef.span_start,
                    mdef.span_start.saturating_add(mdef.span_len),
                    mdef.name_start.saturating_add(mdef.name_len),
                ))
            }
        } else {
            let file_owning_mod = self
                .resolver
                .get_mod_tree(from_crate)
                .and_then(|mt| mt.file_to_mod.get(file_id as usize).copied())
                .unwrap_or(MOD_ROOT);
            if from_mod == file_owning_mod {
                None
            } else {
                let sh = self.cache.get_shard(from_crate)?;
                let rec = sh.view().defs().get(from_mod as usize)?;
                Some((
                    rec.span_start,
                    rec.span_start.saturating_add(rec.span_len),
                    rec.span_start,
                ))
            }
        };

        if let Some((mod_start, mod_end, mod_name_end)) = inline_mod_span {
            return find_inline_mod_use_insert_edit(
                src,
                mod_start,
                mod_end,
                mod_name_end,
                byte_offset,
                &import_spec,
                nl,
            );
        }

        if !import_spec.contains(" as ") {
            match try_merge_top_level_use_tree(src, &import_spec) {
                UseTreeMergeOutcome::Merged(edit) => return Some(edit),
                UseTreeMergeOutcome::AlreadyPresent => return None,
                UseTreeMergeOutcome::NoMatch => {}
            }
        }

        let insert_line = find_module_use_insert_line(src)?;
        Some(AutoImportEdit {
            insert_line,
            insert_col: 0,
            replace_end_line: None,
            replace_end_col: None,
            new_text: format!("use {import_spec};{nl}"),
            qualified_path: None,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum UseMergeNode {
    Leaf(String),
    Path(String, Box<UseMergeNode>),
    Group(Vec<UseMergeNode>),
}

impl UseMergeNode {
    fn sort_key(&self) -> &str {
        match self {
            Self::Leaf(s) => s.as_str(),
            Self::Path(seg, _) => seg.as_str(),
            Self::Group(v) => v.first().map_or("", Self::sort_key),
        }
    }

    fn from_segments(segs: &[&str]) -> Option<Self> {
        let (&first, rest) = segs.split_first()?;
        if rest.is_empty() {
            Some(Self::Leaf(first.to_owned()))
        } else {
            Some(Self::Path(
                first.to_owned(),
                Box::new(Self::from_segments(rest)?),
            ))
        }
    }

    fn format(&self) -> String {
        match self {
            Self::Leaf(s) => s.clone(),
            Self::Path(seg, next) => format!("{seg}::{}", next.format()),
            Self::Group(items) => {
                let parts: Vec<String> = items.iter().map(Self::format).collect();
                format!("{{{}}}", parts.join(", "))
            }
        }
    }

    /// Merge `segs` into `self` if `self` shares at least the leading path segment.
    /// Returns `true` when merged (or already present).
    fn merge_path(&mut self, segs: &[&str]) -> bool {
        let Some((&head, tail)) = segs.split_first() else {
            return false;
        };
        match self {
            Self::Leaf(existing) => existing == head && tail.is_empty(),
            Self::Path(seg, child) => {
                if seg != head || tail.is_empty() {
                    return false;
                }
                if child.merge_path(tail) {
                    return true;
                }
                let Some(new_node) = Self::from_segments(tail) else {
                    return false;
                };
                match child.as_mut() {
                    Self::Group(items) => {
                        if !items.contains(&new_node) {
                            items.push(new_node);
                            rsym_store::sort_unstable_by_cmp(items, |a, b| {
                                a.sort_key().cmp(b.sort_key())
                            });
                        }
                    }
                    other => {
                        let old = std::mem::replace(other, Self::Leaf(String::new()));
                        let mut items = vec![old, new_node];
                        rsym_store::sort_unstable_by_cmp(&mut items, |a, b| {
                            a.sort_key().cmp(b.sort_key())
                        });
                        *other = Self::Group(items);
                    }
                }
                true
            }
            Self::Group(items) => {
                for item in items.iter_mut() {
                    if item.merge_path(segs) {
                        return true;
                    }
                }
                false
            }
        }
    }
}

fn parse_simple_use_tree(s: &str) -> Option<UseMergeNode> {
    let s = s.trim();
    if s.is_empty() || s.contains('*') {
        return None;
    }
    if let Some(inner) = s.strip_prefix('{').and_then(|t| t.strip_suffix('}')) {
        let mut children = Vec::new();
        let mut depth = 0i32;
        let mut start = 0usize;
        for (i, ch) in inner.char_indices() {
            match ch {
                '{' => depth += 1,
                '}' => depth -= 1,
                ',' if depth == 0 => {
                    let part = inner[start..i].trim();
                    if !part.is_empty() {
                        children.push(parse_simple_use_tree(part)?);
                    }
                    start = i + 1;
                }
                _ => {}
            }
        }
        if depth != 0 {
            return None;
        }
        let last = inner[start..].trim();
        if !last.is_empty() {
            children.push(parse_simple_use_tree(last)?);
        }
        if children.is_empty() {
            return None;
        }
        return Some(UseMergeNode::Group(children));
    }
    // Split off the first `::` at brace depth 0.
    let mut depth = 0i32;
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i + 1 < bytes.len() {
        match bytes[i] {
            b'{' => depth += 1,
            b'}' => depth -= 1,
            b':' if depth == 0 && bytes[i + 1] == b':' => {
                let head = s[..i].trim();
                let rest = s[i + 2..].trim();
                if head.is_empty() || head.contains(char::is_whitespace) || rest.is_empty() {
                    return None;
                }
                return Some(UseMergeNode::Path(
                    head.to_owned(),
                    Box::new(parse_simple_use_tree(rest)?),
                ));
            }
            _ => {}
        }
        i += 1;
    }
    if s.contains(char::is_whitespace) || s.contains('{') || s.contains('}') {
        return None;
    }
    Some(UseMergeNode::Leaf(s.to_owned()))
}

enum UseTreeMergeOutcome {
    Merged(AutoImportEdit),
    AlreadyPresent,
    NoMatch,
}

/// Attempt to merge `import_spec` (e.g. `dep::some_module::ThirdStruct`) into an existing
/// top-level plain `use ...;` statement sharing the same root prefix (matching rust-analyzer's
/// `MergeBehavior::Crate`). Skips `pub use`, `#[...]`-attributed `use`, aliased `as`, globs,
/// and multi-line `use` blocks without re-parsing the full file AST.
fn try_merge_top_level_use_tree(src: &str, import_spec: &str) -> UseTreeMergeOutcome {
    let segs: Vec<&str> = import_spec
        .strip_prefix("::")
        .unwrap_or(import_spec)
        .split("::")
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if segs.len() < 2 {
        return UseTreeMergeOutcome::NoMatch;
    }
    let root_seg = segs[0];
    let lexed = rsym_parser::LexedStr::new(rsym_parser::Edition::Edition2024, src);
    let mut brace_depth = 0i32;
    let mut pending_outer_attr = false;
    let mut i = 0usize;
    while i < lexed.len() {
        let k = lexed.kind(i);
        if k.is_trivia() || k == rsym_parser::SyntaxKind::EOF {
            i += 1;
            continue;
        }
        if brace_depth > 0 {
            match k {
                rsym_parser::SyntaxKind::L_CURLY => brace_depth += 1,
                rsym_parser::SyntaxKind::R_CURLY => brace_depth -= 1,
                _ => {}
            }
            i += 1;
            continue;
        }
        // At top-level (`brace_depth == 0`):
        if k == rsym_parser::SyntaxKind::POUND {
            // Distinguish inner `#![...]` (file attr, does NOT attach to next item) from outer `#[...]`.
            let mut j = i + 1;
            while j < lexed.len() && lexed.kind(j).is_trivia() {
                j += 1;
            }
            let is_inner = j < lexed.len() && lexed.kind(j) == rsym_parser::SyntaxKind::BANG;
            if is_inner {
                j += 1;
                while j < lexed.len() && lexed.kind(j).is_trivia() {
                    j += 1;
                }
            }
            if j < lexed.len() && lexed.kind(j) == rsym_parser::SyntaxKind::L_BRACK {
                let mut bd = 1i32;
                j += 1;
                while j < lexed.len() && bd > 0 {
                    match lexed.kind(j) {
                        rsym_parser::SyntaxKind::L_BRACK => bd += 1,
                        rsym_parser::SyntaxKind::R_BRACK => bd -= 1,
                        _ => {}
                    }
                    j += 1;
                }
                if !is_inner {
                    pending_outer_attr = true;
                }
                i = j;
                continue;
            }
        }
        if k == rsym_parser::SyntaxKind::PUB_KW {
            // Skip `pub use ...;` and reset pending attr when the item ends.
            pending_outer_attr = false;
            // Advance past `pub` (and optional `(...)`) + `use ...;` if applicable.
            i += 1;
            while i < lexed.len() && lexed.kind(i).is_trivia() {
                i += 1;
            }
            if i < lexed.len() && lexed.kind(i) == rsym_parser::SyntaxKind::L_PAREN {
                let mut pd = 1i32;
                i += 1;
                while i < lexed.len() && pd > 0 {
                    match lexed.kind(i) {
                        rsym_parser::SyntaxKind::L_PAREN => pd += 1,
                        rsym_parser::SyntaxKind::R_PAREN => pd -= 1,
                        _ => {}
                    }
                    i += 1;
                }
                while i < lexed.len() && lexed.kind(i).is_trivia() {
                    i += 1;
                }
            }
            if i < lexed.len() && lexed.kind(i) == rsym_parser::SyntaxKind::USE_KW {
                while i < lexed.len() && lexed.kind(i) != rsym_parser::SyntaxKind::SEMICOLON {
                    i += 1;
                }
                if i < lexed.len() {
                    i += 1;
                }
            }
            continue;
        }
        if k == rsym_parser::SyntaxKind::USE_KW {
            let had_attr = pending_outer_attr;
            pending_outer_attr = false;
            let use_start = lexed.text_range(i).start;
            let mut j = i + 1;
            let mut has_as = false;
            while j < lexed.len() && lexed.kind(j) != rsym_parser::SyntaxKind::SEMICOLON {
                if lexed.kind(j) == rsym_parser::SyntaxKind::AS_KW {
                    has_as = true;
                }
                j += 1;
            }
            if j >= lexed.len() {
                break;
            }
            let use_end = lexed.text_range(j).end;
            i = j + 1;
            if had_attr || has_as {
                continue;
            }
            let utxt = &src[use_start..use_end];
            if utxt.contains('\n') {
                continue;
            }
            let Some(body) = utxt
                .trim()
                .strip_prefix("use")
                .map(str::trim_start)
                .map(|s| s.trim_end_matches(';').trim())
            else {
                continue;
            };
            let Some(mut parsed) = parse_simple_use_tree(body) else {
                continue;
            };
            let matches_root = match &parsed {
                UseMergeNode::Path(seg, _) => seg == root_seg,
                _ => false,
            };
            if !matches_root || !parsed.merge_path(&segs) {
                continue;
            }
            let merged = format!("use {};", parsed.format());
            if merged == utxt.trim() {
                return UseTreeMergeOutcome::AlreadyPresent;
            }
            let line_idx = rsym_store::LineIndex::new(src);
            let (sl, sc) = line_idx.utf16_line_col(src, use_start as u32);
            let (el, ec) = line_idx.utf16_line_col(src, use_end as u32);
            return UseTreeMergeOutcome::Merged(AutoImportEdit {
                insert_line: sl,
                insert_col: sc,
                replace_end_line: Some(el),
                replace_end_col: Some(ec),
                new_text: merged,
                qualified_path: None,
            });
        }
        match k {
            rsym_parser::SyntaxKind::L_CURLY => {
                brace_depth += 1;
                pending_outer_attr = false;
            }
            rsym_parser::SyntaxKind::SEMICOLON => {
                pending_outer_attr = false;
            }
            _ => {}
        }
        i += 1;
    }
    UseTreeMergeOutcome::NoMatch
}
