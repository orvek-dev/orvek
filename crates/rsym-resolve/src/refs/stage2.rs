//! Stage 1 inverted-index candidate pruning and Stage 2 on-demand `pread` verification loop.

use std::cell::OnceCell;
use std::fs::{self, File};
use std::io::Read;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use rsym_parser::{Edition, LexedStr, Step, SyntaxKind, TopEntryPoint};
use rsym_store::{
    CTX_FIELD, CTX_IMPORT, CTX_ITEM_MACRO, CTX_MACRO, CTX_METHOD_CALL, CTX_PATH_SEG,
    CTX_QUALIFIED_SEG, CTX_TYPE, DefKind, FILE_FLAG_INCLUDED, FILE_FLAG_UNATTACHED,
    IMPORT_FLAG_EXTERN_CRATE, IMPORT_FLAG_GLOB, IMPORT_FLAG_PUB, LineIndex, Visibility, hash64_str,
    import_cfg_id, unpack_kind,
};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::engine::{EphemeralLineCache, NavEngine};
use crate::locals::resolve_local_in_tree;
use crate::module_tree::{CrateModTree, MOD_ROOT};
use crate::overlay::{DirtyOverlay, is_overlay_def};
use crate::sig::{TypeExpr, parse_impl_header, strip_raw_ident};
use crate::syntax_tree::{FileSkeletonParse, SyntaxTree};
use crate::tier2;
use crate::types::{GlobalDefId, Location, RefHit, ResolvedDef, SearchEvidence};

use super::call_hierarchy::classify_call_site_in_tree;
use super::scan::{
    AliasBinding, MAX_ALIAS_CHAIN_DEPTH, RefMeta, body_has_non_macro_call_ident,
    body_needs_incoming_ast_verify, bytes_contain, extract_qualifier_before,
    find_def_name_byte_span, find_macro_wrapped_trait_item_span,
    has_item_level_macro_bare_ident_arg, has_item_level_macro_or_attr_with_ident,
    ident_len_at_nonempty, import_path_last_seg, is_common_std_name, is_path_invoked_as_call,
    is_same_as_def, local_file_in_private_alias_scope, mod_is_same_or_descendant,
    needs_stage2_path_verify, parse_import_path_segs, prev_non_trivia_ends_with,
    private_ws_file_visible, read_exact_at_file, scan_fn_body_refs,
    scan_item_level_refs_with_macro_flag, span_starts_with_macro_call,
};
use super::verify::{
    FastConcreteRejectCache, FastDotCheck, FastDotMemberReq, MacroTtVerifyReq, VerifyScope,
    VerifySite, VerifyTarget,
};
use super::{OutgoingCallSiteKind, ReceiverVerify, Stage2Cursor, Stage2EvidenceTrack, Stage2Sink};

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Stage1PruneStats {
    pub(super) postings_seen: usize,
    pub(super) context_candidates: usize,
}

type QualSelfCacheKey = (u16, u32, Vec<String>, Vec<String>, bool);
type ScopeCtxEntry = (u32, Vec<String>, Option<u32>);

/// Request bundle for [`NavEngine::run_stage2_verify`].
#[derive(Clone, Copy)]
pub(super) struct Stage2VerifyReq<'a> {
    pub meta: &'a RefMeta,
    pub target_id: Option<GlobalDefId>,
    pub target_def: Option<&'a ResolvedDef>,
    pub candidates: &'a [(u32, u16)],
    pub limit: usize,
    pub overlay: Option<&'a DirtyOverlay>,
    pub cancel: Option<&'a AtomicBool>,
    pub include_snippets: bool,
    pub deadline: Option<std::time::Instant>,
    pub max_candidates: Option<usize>,
}

/// Request bundle for [`NavEngine::scan_source_refs_verified`].
#[derive(Clone, Copy)]
pub(super) struct SourceRefsScanReq<'a> {
    pub crate_id: u16,
    pub file_id: u16,
    pub src: &'a str,
    pub meta: &'a RefMeta,
    pub target_id: Option<GlobalDefId>,
    pub overlay: Option<&'a DirtyOverlay>,
    pub incoming_calls_only: bool,
}

#[derive(Clone, Copy)]
struct ItemMatchCtx<'a> {
    crate_id: u16,
    local_fid: Option<u16>,
    file_src: &'a str,
    meta: &'a RefMeta,
    target_id: Option<GlobalDefId>,
    needs_receiver_check: bool,
    overlay: Option<&'a DirtyOverlay>,
}

struct Stage2FnPrefilterState<'a> {
    cur_file_aliases: &'a [String],
    cur_file_has_target_impl: bool,
    colon2_ident: &'a str,
    crate_import_aliases: &'a FxHashSet<String>,
    type_alias_names_cache: &'a mut FxHashMap<String, bool>,
    cur_file_local_adt_cache: &'a mut FxHashMap<String, bool>,
    file_loc_cache: &'a mut EphemeralLineCache,
    file_src_cell: &'a OnceCell<Arc<str>>,
}

#[derive(Clone, Copy)]
struct Stage2Target<'a> {
    meta: &'a RefMeta,
    target_id: Option<GlobalDefId>,
    target_def: Option<&'a ResolvedDef>,
}

struct Stage2CursorOut<'a> {
    sink: &'a mut Stage2Sink,
    incomplete_set: &'a mut FxHashSet<&'static str>,
    truncated: &'a mut bool,
    evidence: &'a mut Stage2EvidenceTrack,
}

#[derive(Clone, Copy)]
struct Stage2FnVerifyCtx<'a, 'r> {
    fentry: &'a rsym_store::WsFileEntry,
    file_path: &'a str,
    cur_local_fid: Option<u16>,
    cur_file_aliases: &'a [String],
    span: &'a rsym_store::WsFnSpan,
    body_str: &'a str,
    body_matches: &'a [super::scan::ScannedRef],
    fast_matched_offsets: &'a FxHashSet<u32>,
    t2_fn: Option<&'a tier2::FnInferResult>,
    is_incoming: bool,
    needs_receiver_check: bool,
    overlay: Option<&'r DirtyOverlay>,
}

struct Stage2FnVerifyState<'a, 'r> {
    file_loc_cache: &'a mut EphemeralLineCache,
    qual_self_cache: &'a mut FxHashMap<QualSelfCacheKey, bool>,
    type_alias_names_cache: &'a mut FxHashMap<String, bool>,
    shared_t2_session: &'a mut Option<tier2::Tier2Session<'r>>,
    shared_in_scope: &'a mut FxHashMap<(u16, u32, Vec<String>), Option<tier2::InScopeTraitsList>>,
}

fn needs_stage2_receiver_check(meta: &RefMeta) -> bool {
    meta.has_resolved_target
        && ((meta.kind == DefKind::Fn && (meta.has_self || meta.is_trait_method))
            || (meta.kind == DefKind::Field && !meta.target_parent_is_variant))
        && !meta.qual.is_empty()
}

#[inline]
fn narrower_vis(a: Visibility, b: Visibility) -> Visibility {
    match (a, b) {
        (Visibility::Private, _) | (_, Visibility::Private) => Visibility::Private,
        (Visibility::PubSelf, _) | (_, Visibility::PubSelf) => Visibility::PubSelf,
        (Visibility::PubSuper, _) | (_, Visibility::PubSuper) => Visibility::PubSuper,
        (Visibility::PubCrate | Visibility::PubIn, _)
        | (_, Visibility::PubCrate | Visibility::PubIn) => Visibility::PubCrate,
        (Visibility::Pub, Visibility::Pub) => Visibility::Pub,
    }
}

/// Returns `true` when `file_src` contains at least one occurrence of `mod_ident` adjacent to
/// `::` that is NOT `std::<mod_ident>` or `core::<mod_ident>` (for non-sysroot workspace modules,
/// skipping hundreds of files that only mention `std::error::Error` / `core::error::Error`).
fn module_src_has_non_sysroot_occ(file_src: &str, mod_ident: &str) -> bool {
    if file_src.contains("mod std")
        || file_src.contains("mod core")
        || file_src.contains("as std")
        || file_src.contains("as core")
    {
        return true;
    }
    let bytes = file_src.as_bytes();
    let needle = mod_ident.as_bytes();
    if needle.is_empty() || needle.len() > bytes.len() {
        return false;
    }
    let is_id_byte = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b >= 0x80;
    let mut pos = 0usize;
    while pos + needle.len() <= bytes.len() {
        let Some(rel) = file_src[pos..].find(mod_ident) else {
            break;
        };
        let idx = pos + rel;
        let end = idx + needle.len();
        pos = end;
        if (idx > 0 && is_id_byte(bytes[idx - 1])) || (end < bytes.len() && is_id_byte(bytes[end]))
        {
            continue;
        }
        let has_prev_c2 = idx >= 2 && bytes[idx - 2] == b':' && bytes[idx - 1] == b':';
        let has_next_c2 = end + 2 <= bytes.len() && bytes[end] == b':' && bytes[end + 1] == b':';
        if !has_prev_c2 && !has_next_c2 {
            continue;
        }
        if has_prev_c2 {
            let mut left = idx - 2;
            while left > 0 && bytes[left - 1].is_ascii_whitespace() {
                left -= 1;
            }
            let mut id_start = left;
            while id_start > 0 && is_id_byte(bytes[id_start - 1]) {
                id_start -= 1;
            }
            let prev = &file_src[id_start..left];
            if prev == "std" || prev == "core" {
                continue;
            }
        }
        return true;
    }
    false
}

/// Extract the type identifier immediately preceding `::` at `c2_pos`, stepping cleanly over
/// turbofish generics (`Vec::<u8>::new`, `FxHashMap::<K, V>::new`) while returning `None` for
/// angle-qualified UFCS (`<T as Trait>::new`, `<&str>::new`), macros (`$ty::new`), or non-ASCII.
fn extract_ident_before_colon2(body_str: &str, c2_pos: usize) -> Option<&str> {
    let bytes = body_str.as_bytes();
    let mut left = c2_pos;
    while left > 0 && bytes[left - 1].is_ascii_whitespace() {
        left -= 1;
    }
    if left == 0 {
        return None;
    }
    if bytes[left - 1] == b'>' {
        // Walk backwards across balanced `<...>` to see if this is `Ident::<...>::method`.
        let mut depth = 0i32;
        let mut i = left;
        while i > 0 {
            i -= 1;
            match bytes[i] {
                b'>' => depth += 1,
                b'<' => {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                _ => {}
            }
        }
        if depth != 0 {
            return None;
        }
        let mut before_lt = i;
        while before_lt > 0 && bytes[before_lt - 1].is_ascii_whitespace() {
            before_lt -= 1;
        }
        // Turbofish requires `::` immediately before `<`; otherwise it's UFCS `<Type>::method`.
        if before_lt < 2 || bytes[before_lt - 1] != b':' || bytes[before_lt - 2] != b':' {
            return None;
        }
        left = before_lt - 2;
        while left > 0 && bytes[left - 1].is_ascii_whitespace() {
            left -= 1;
        }
        if left == 0 {
            return None;
        }
    }
    let prev_b = bytes[left - 1];
    if !(prev_b.is_ascii_alphanumeric() || prev_b == b'_') {
        return None;
    }
    let mut id_start = left - 1;
    while id_start > 0
        && (bytes[id_start - 1].is_ascii_alphanumeric() || bytes[id_start - 1] == b'_')
    {
        id_start -= 1;
    }
    if id_start > 0 && (bytes[id_start - 1] == b'$' || bytes[id_start - 1] >= 0x80) {
        return None;
    }
    Some(&body_str[id_start..left])
}

/// Returns `true` iff `src` contains a real (non-string, non-comment) `type Alias ... = ...;`
/// declaration. Runs an O(1) SIMD + byte-level candidate pre-check BEFORE lexing so >99% of
/// real function bodies (including those with `// type ...` comments) bail out in nanoseconds
/// with zero lexing, while raw-string Rust code fixtures (`r#"type A = B;"#`) are rejected cleanly.
fn body_has_local_type_alias(src: &str) -> bool {
    let mut lex_slot = None;
    body_has_local_type_alias_with_lex(src, &mut lex_slot)
}

fn body_has_local_type_alias_with_lex<'a>(
    src: &'a str,
    lex_slot: &mut Option<LexedStr<'a>>,
) -> bool {
    if !src.contains("type ")
        && !src.contains("type\n")
        && !src.contains("type\t")
        && !src.contains("type\r")
    {
        return false;
    }
    let bytes = src.as_bytes();
    let mut candidate = false;
    let mut pos = 0usize;
    while let Some(rel) = src[pos..].find("type") {
        let idx = pos + rel;
        pos = idx + 4;
        if idx > 0 {
            let pb = bytes[idx - 1];
            if pb.is_ascii_alphanumeric() || pb == b'_' || pb >= 0x80 {
                continue;
            }
        }
        if !bytes.get(idx + 4).is_some_and(u8::is_ascii_whitespace) {
            continue;
        }
        let line_start = src[..idx].rfind('\n').map_or(0, |n| n + 1);
        let before = src[line_start..idx].trim_start();
        if before.starts_with("//") || before.starts_with('*') {
            continue;
        }
        let rest_ws = src[idx + 4..].trim_start();
        if rest_ws
            .as_bytes()
            .first()
            .is_some_and(|&b| b.is_ascii_alphabetic() || b == b'_')
        {
            let mut win_end = (rest_ws.len()).min(512);
            while win_end > 0 && !rest_ws.is_char_boundary(win_end) {
                win_end -= 1;
            }
            let win = &rest_ws[..win_end];
            if let Some(eq_i) = win.find('=') {
                let stop_i = win.find([';', '{', '}']).unwrap_or(usize::MAX);
                if eq_i < stop_i {
                    candidate = true;
                    break;
                }
            }
        }
    }
    if !candidate {
        return false;
    }
    if !src.contains('"') && !src.contains("/*") {
        return true;
    }
    let lexed = lex_slot.get_or_insert_with(|| LexedStr::new(Edition::Edition2021, src));
    let len = lexed.len();
    let mut i = 0usize;
    while i < len {
        if lexed.kind(i) == SyntaxKind::TYPE_KW {
            let mut j = i + 1;
            while j < len && matches!(lexed.kind(j), SyntaxKind::WHITESPACE | SyntaxKind::COMMENT) {
                j += 1;
            }
            if j < len && lexed.kind(j) == SyntaxKind::IDENT {
                j += 1;
                while j < len {
                    match lexed.kind(j) {
                        SyntaxKind::EQ => return true,
                        SyntaxKind::SEMICOLON | SyntaxKind::L_CURLY | SyntaxKind::R_CURLY => break,
                        _ => {}
                    }
                    j += 1;
                }
            }
        }
        i += 1;
    }
    false
}

/// Returns `true` iff `src` contains a real (non-string, non-comment) `use ... as ...;` or
/// `extern crate ...;` statement. Runs O(1) SIMD + byte-level pre-checks BEFORE lexing so >99.5%
/// of function bodies bail out with zero lexing, while raw-string Rust code fixtures never trigger
/// false positives and multi-line `use { ... as ... };` statements have no fixed byte-window limit.
fn body_has_local_import_alias(src: &str) -> bool {
    let mut lex_slot = None;
    body_has_local_import_alias_with_lex(src, &mut lex_slot)
}

fn body_has_local_import_alias_with_lex<'a>(
    src: &'a str,
    lex_slot: &mut Option<LexedStr<'a>>,
) -> bool {
    let may_have_extern = src.contains("extern")
        && (src.contains("extern crate ")
            || src.contains("extern\ncrate")
            || src.contains("extern\tcrate")
            || src.contains("extern\rcrate"));
    let may_have_use = src.contains("use ")
        || src.contains("use\n")
        || src.contains("use\t")
        || src.contains("use\r");
    let may_have_as = may_have_use
        && (src.contains(" as ")
            || src.contains(" as\n")
            || src.contains("\nas ")
            || src.contains("\tas ")
            || src.contains(" as\t")
            || src.contains(" as\r")
            || src.contains("\ras "));
    if !may_have_extern && !may_have_as {
        return false;
    }
    let bytes = src.as_bytes();
    let mut candidate = false;
    if may_have_extern {
        let mut pos = 0usize;
        while let Some(rel) = src[pos..].find("extern") {
            let idx = pos + rel;
            pos = idx + 6;
            if idx > 0 {
                let pb = bytes[idx - 1];
                if pb.is_ascii_alphanumeric() || pb == b'_' || pb >= 0x80 {
                    continue;
                }
            }
            if !bytes.get(idx + 6).is_some_and(u8::is_ascii_whitespace) {
                continue;
            }
            let mut cur = idx + 6;
            while cur < bytes.len() && bytes[cur].is_ascii_whitespace() {
                cur += 1;
            }
            if !src[cur..].starts_with("crate")
                || !bytes.get(cur + 5).is_some_and(u8::is_ascii_whitespace)
            {
                continue;
            }
            let line_start = src[..idx].rfind('\n').map_or(0, |n| n + 1);
            let before = src[line_start..idx].trim_start();
            if !before.starts_with("//") && !before.starts_with('*') {
                candidate = true;
                break;
            }
        }
    }
    if !candidate && may_have_as {
        let slice_has_kw_as = |stmt: &str| -> bool {
            let sb = stmt.as_bytes();
            let mut p = 0usize;
            while let Some(r) = stmt[p..].find("as") {
                let s = p + r;
                p = s + 2;
                let prev_ws = s > 0 && sb[s - 1].is_ascii_whitespace();
                let next_ws = sb.get(s + 2).is_some_and(u8::is_ascii_whitespace);
                if prev_ws && next_ws {
                    return true;
                }
            }
            false
        };
        let mut pos = 0usize;
        while let Some(rel) = src[pos..].find("use") {
            let idx = pos + rel;
            pos = idx + 3;
            if idx > 0 {
                let pb = bytes[idx - 1];
                if pb.is_ascii_alphanumeric() || pb == b'_' || pb >= 0x80 {
                    continue;
                }
            }
            if !bytes.get(idx + 3).is_some_and(u8::is_ascii_whitespace) {
                continue;
            }
            let line_start = src[..idx].rfind('\n').map_or(0, |n| n + 1);
            let before_raw = src[line_start..idx].trim();
            if before_raw.starts_with("//") || before_raw.starts_with('*') {
                continue;
            }
            let stmt_boundary = before_raw.is_empty()
                || before_raw.ends_with(';')
                || before_raw.ends_with('{')
                || before_raw.ends_with('}')
                || before_raw.ends_with(']')
                || before_raw.ends_with('(')
                || before_raw.ends_with("pub")
                || before_raw.ends_with(')');
            if !stmt_boundary {
                continue;
            }
            let rest = &src[idx + 3..];
            let end = rest.find(';').unwrap_or(rest.len());
            if slice_has_kw_as(&rest[..end]) {
                candidate = true;
                break;
            }
        }
    }
    if !candidate {
        return false;
    }
    if !src.contains('"') && !src.contains("/*") {
        return true;
    }
    let lexed = lex_slot.get_or_insert_with(|| LexedStr::new(Edition::Edition2021, src));
    let len = lexed.len();
    let mut i = 0usize;
    while i < len {
        match lexed.kind(i) {
            SyntaxKind::EXTERN_KW if may_have_extern => {
                let mut j = i + 1;
                while j < len
                    && matches!(lexed.kind(j), SyntaxKind::WHITESPACE | SyntaxKind::COMMENT)
                {
                    j += 1;
                }
                if j < len && lexed.kind(j) == SyntaxKind::CRATE_KW {
                    return true;
                }
            }
            SyntaxKind::USE_KW if may_have_as => {
                let mut j = i + 1;
                let mut brace_depth = 0u32;
                while j < len {
                    match lexed.kind(j) {
                        SyntaxKind::AS_KW => return true,
                        SyntaxKind::L_CURLY => brace_depth += 1,
                        SyntaxKind::R_CURLY => {
                            if brace_depth == 0 {
                                break;
                            }
                            brace_depth -= 1;
                        }
                        SyntaxKind::SEMICOLON if brace_depth == 0 => break,
                        _ => {}
                    }
                    j += 1;
                }
                i = j;
            }
            _ => {}
        }
        i += 1;
    }
    false
}

/// Returns `true` iff `ident` appears as a whole identifier in `src` at least once NOT
/// immediately preceded by `.` (ignoring whitespace). Used to skip dot-only accesses
/// (`x.args`) when searching for enum struct-variant fields (`Variant { args }`).
fn body_has_non_dot_ident(src: &str, ident: &str) -> bool {
    let bytes = src.as_bytes();
    let needle = ident.as_bytes();
    if needle.is_empty() || needle.len() > bytes.len() {
        return false;
    }
    let is_id = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b >= 0x80;
    let mut pos = 0usize;
    while pos + needle.len() <= bytes.len() {
        let Some(rel) = src[pos..].find(ident) else {
            break;
        };
        let idx = pos + rel;
        let end = idx + needle.len();
        pos = end;
        if (idx > 0 && is_id(bytes[idx - 1])) || (end < bytes.len() && is_id(bytes[end])) {
            continue;
        }
        let mut left = idx;
        while left > 0 && bytes[left - 1].is_ascii_whitespace() {
            left -= 1;
        }
        if left == 0 || bytes[left - 1] != b'.' {
            return true;
        }
    }
    false
}

impl NavEngine {
    // ========================================================================
    // Internal Find-References Stage 1 (4-Dim Pruning) & Stage 2 (Re-parse)
    // ========================================================================

    pub(super) fn extract_ref_meta(
        &self,
        target_id: Option<GlobalDefId>,
        ident: &str,
        overlay: Option<&DirtyOverlay>,
    ) -> RefMeta {
        let mut meta = RefMeta {
            ident: ident.to_owned(),
            qual: String::new(),
            target_self_qual: String::new(),
            kind: DefKind::Fn,
            vis: Visibility::Pub,
            def_crate: None,
            def_ws_file: None,
            target_def: target_id,
            is_inherent_assoc: false,
            is_trait_method: false,
            target_is_trait_decl: false,
            has_self: false,
            expected_method_args: None,
            has_resolved_target: false,
            target_trait_def: None,
            target_self_type_def: None,
            target_parent_def: None,
            target_parent_is_variant: false,
            aliases: Vec::new(),
            alias_depth_exceeded: false,
            has_name_collision: false,
            is_proc_macro_attr: false,
            is_proc_macro_derive: false,
            proc_macro_derive_name: None,
            target_inactive_cfg: false,
            target_is_inactive_def: false,
            target_macro_expanded: false,
        };

        let Some(id) = target_id else {
            return meta;
        };
        let Some(info) = self.resolver.def_info(id, overlay) else {
            return meta;
        };

        meta.has_resolved_target = true;
        meta.kind = info.kind;
        meta.vis = info.vis;
        meta.has_self = info.has_self_param;
        meta.def_crate = Some(id.crate_id);
        if info.kind == DefKind::Fn && info.has_self_param {
            meta.expected_method_args = info.param_count.map(|c| c as usize);
        }

        // Check whether the target def itself is behind an inactive `#[cfg]` and locate its file.
        let mut target_byte_span: Option<(u32, u32)> = None;
        let def_path: Option<String> = if is_overlay_def(id.local_def) {
            overlay.and_then(|ov| ov.get_def(id)).map(|(of, od)| {
                if !self.resolver.is_overlay_def_cfg_active(of, od)
                    || !self.resolver.is_overlay_file_active(of, overlay)
                {
                    meta.target_inactive_cfg = true;
                    meta.target_is_inactive_def = true;
                }
                target_byte_span = Some((od.span_start, od.span_len));
                of.path.to_string_lossy().into_owned()
            })
        } else {
            self.cache.get_shard(id.crate_id).and_then(|sh| {
                let view = sh.view();
                let defs = view.defs();
                defs.get(id.local_def as usize).map(|d| {
                    let (def_cfg, _) = view.def_sig(d);
                    let transitive_inactive =
                        self.resolver.get_mod_tree(id.crate_id).is_some_and(|mt| {
                            !mt.is_def_active(id.local_def) || !mt.is_file_active(d.file_id)
                        });
                    if !self.world.is_cfg_active(id.crate_id, def_cfg) || transitive_inactive {
                        meta.target_inactive_cfg = true;
                        meta.target_is_inactive_def = true;
                    } else if info.kind == DefKind::Module {
                        // Detect cfg-split sibling modules with the same `(file_id, name)` where
                        // one branch is inactive (e.g. `#[cfg(unix)] mod sys` vs `#[cfg(wasi)] mod sys`,
                        // `#[cfg(feature = "string")] mod inner` vs `#[cfg(not(feature = "string"))] mod inner`).
                        let target_name = strip_raw_ident(&info.name);
                        let target_file = d.file_id;
                        let own_mod_file = self
                            .resolver
                            .get_mod_tree(id.crate_id)
                            .and_then(|mt| mt.mod_to_file.get(&id.local_def).copied());
                        for (sidx, sib) in defs.iter().enumerate() {
                            if sidx as u32 == id.local_def {
                                continue;
                            }
                            if sib.file_id == target_file
                                && unpack_kind(sib.kind_flags) == DefKind::Module
                                && sib.parent_def == d.parent_def
                                && strip_raw_ident(view.def_name(sib)) == target_name
                            {
                                let (sib_cfg, _) = view.def_sig(sib);
                                if !self.world.is_cfg_active(id.crate_id, sib_cfg) {
                                    meta.target_inactive_cfg = true;
                                    break;
                                }
                            }
                            // Also detect cfg-inactive items declared directly inside this module
                            // (e.g. `mod big_notify { #[cfg(not(...))] fn notified(&self) { ... } }`)
                            // so dead-cfg `self`/`super` references inside skipped items are never
                            // silently dropped without recording `inactive_cfg`.
                            if sib.file_id == target_file || own_mod_file == Some(sib.file_id) {
                                let (sib_cfg, _) = view.def_sig(sib);
                                if !self.world.is_cfg_active(id.crate_id, sib_cfg) {
                                    let mut cur_p = sib.parent_def;
                                    let mut inside_mod =
                                        own_mod_file == Some(sib.file_id) && cur_p == u32::MAX;
                                    for _ in 0..8 {
                                        if cur_p == id.local_def {
                                            inside_mod = true;
                                            break;
                                        }
                                        if cur_p == u32::MAX {
                                            break;
                                        }
                                        cur_p = defs
                                            .get(cur_p as usize)
                                            .map_or(u32::MAX, |pd| pd.parent_def);
                                    }
                                    if inside_mod {
                                        meta.target_inactive_cfg = true;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    target_byte_span = Some((d.span_start, d.span_len));
                    view.file_path(d.file_id).to_owned()
                })
            })
        };
        if let Some(ref dp) = def_path {
            if !matches!(info.kind, DefKind::MacroRules | DefKind::MacroDef)
                && let Some((bs, bl)) = target_byte_span
                && bl > 0
            {
                let is_macro_target = if is_overlay_def(id.local_def) {
                    overlay
                        .and_then(|ov| ov.get_def(id))
                        .and_then(|(of, _)| {
                            let s = (bs as usize).min(of.src.len());
                            let e = of
                                .src
                                .ceil_char_boundary(s.saturating_add(256).min(of.src.len()));
                            of.src.get(s..e)
                        })
                        .is_some_and(span_starts_with_macro_call)
                } else if let Ok(f) = File::open(dp) {
                    let mut buf = [0u8; 256];
                    let take = (bl as usize).min(buf.len());
                    read_exact_at_file(&f, &mut buf[..take], bs as u64).is_ok()
                        && std::str::from_utf8(&buf[..take])
                            .ok()
                            .or_else(|| {
                                (1..4).find_map(|cut| {
                                    take.checked_sub(cut)
                                        .and_then(|k| std::str::from_utf8(&buf[..k]).ok())
                                })
                            })
                            .is_some_and(span_starts_with_macro_call)
                } else {
                    false
                };
                if is_macro_target {
                    meta.target_macro_expanded = true;
                }
            }
            for (idx, wf) in self.world.ws_files().iter().enumerate() {
                if wf.crate_id == id.crate_id && self.world.str_at(wf.path_off) == dp {
                    meta.def_ws_file = Some(idx as u32);
                    break;
                }
            }
        }

        // Detect `#[proc_macro_attribute]` / `#[proc_macro_derive(...)]` / `#[proc_macro]` on top-level `fn`.
        if info.kind == DefKind::Fn
            && info.parent_def.is_none()
            && let (Some(dp), Some((bs, _))) = (def_path.as_deref(), target_byte_span)
        {
            let attr_snippet: Option<String> = if is_overlay_def(id.local_def) {
                overlay.and_then(|ov| ov.get_def(id)).map(|(of, _)| {
                    let lo = (bs as usize).saturating_sub(256);
                    let hi = ((bs as usize) + 256).min(of.src.len());
                    let mut s = lo;
                    while s < hi && !of.src.is_char_boundary(s) {
                        s += 1;
                    }
                    let mut e = hi;
                    while e > s && !of.src.is_char_boundary(e) {
                        e -= 1;
                    }
                    of.src[s..e].to_owned()
                })
            } else if let Ok(f) = File::open(dp)
                && let Ok(md) = f.metadata()
            {
                let flen = md.len() as usize;
                let lo = (bs as usize).saturating_sub(256);
                let hi = ((bs as usize) + 256).min(flen);
                if hi > lo {
                    let mut buf = vec![0u8; hi - lo];
                    if read_exact_at_file(&f, &mut buf, lo as u64).is_ok() {
                        Some(String::from_utf8_lossy(&buf).into_owned())
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(snip) = attr_snippet {
                let fn_pos = snip
                    .find(&format!("fn {}", info.name))
                    .unwrap_or(snip.len());
                let hdr = &snip[..fn_pos];
                if hdr.contains("#[proc_macro_attribute]") {
                    meta.is_proc_macro_attr = true;
                } else if let Some(dp_idx) = hdr.find("#[proc_macro_derive(") {
                    meta.is_proc_macro_derive = true;
                    let after = &hdr[dp_idx + "#[proc_macro_derive(".len()..];
                    let dname = after
                        .split([',', ')'])
                        .next()
                        .map(str::trim)
                        .map(strip_raw_ident)
                        .unwrap_or("");
                    if !dname.is_empty() {
                        meta.proc_macro_derive_name = Some(dname.to_owned());
                    }
                } else if hdr.contains("#[proc_macro]") {
                    meta.is_proc_macro_derive = true;
                } else if snip.contains("decl_derive!") {
                    // `synstructure::decl_derive!([DeriveName, ...] => fn_name)` expanded into
                    // `#[proc_macro_derive(DeriveName)] pub fn DeriveName(...)`.
                    let pat = format!("[{}", info.name);
                    let pat_sp = format!("[ {}", info.name);
                    if snip.contains(&pat) || snip.contains(&pat_sp) {
                        meta.is_proc_macro_derive = true;
                        meta.proc_macro_derive_name = Some(info.name.clone());
                    }
                }
            }
        }

        // Determine parent qualifier (`Type` for inherent impl / struct field, `Trait` for trait/trait-impl, `Enum` for variant).
        if let Some(pid) = info.parent_def
            && let Some(pinfo) = self.resolver.def_info(pid, overlay)
        {
            match pinfo.kind {
                DefKind::Impl => {
                    let hdr = parse_impl_header(&pinfo.signature);
                    if let Some(sty) = crate::sig::parse_full_impl(&pinfo.signature).self_ty {
                        meta.target_self_type_def = self
                            .resolver
                            .resolve_type_expr_with_overlay(
                                pid.crate_id,
                                pinfo.owner_mod,
                                &[],
                                None,
                                &sty,
                                0,
                                overlay,
                            )
                            .into_iter()
                            .next()
                            .map(|d| self.resolver.unwrap_type_alias_with_overlay(d, 0, overlay));
                    }
                    if let Some(th) = hdr.trait_head {
                        meta.is_trait_method = true;
                        meta.qual = th;
                        meta.target_self_qual = if hdr.self_type_head.is_empty() {
                            hdr.self_type_display
                        } else {
                            hdr.self_type_head
                        };
                        if let Some(tr_item) =
                            self.resolver.resolve_trait_item_for_impl_item(id, overlay)
                            && let Some(ti) = self.resolver.def_info(tr_item, overlay)
                        {
                            meta.target_trait_def = ti.parent_def;
                        }
                        // Static trait impl items (`!meta.has_self`, e.g. `impl Default for Private`)
                        // on a non-`pub` concrete ADT cannot be invoked or re-exported outside the
                        // ADT's visibility boundary (Rust rejects both `E0365` and `E0446`; trait
                        // methods WITH `self` stay `Pub` because `dyn Trait` / `impl Trait` can call them).
                        if !meta.has_self
                            && let Some(st_def) = meta.target_self_type_def
                            && st_def.crate_id == id.crate_id
                            && let Some(st_info) = self.resolver.def_info(st_def, overlay)
                            && matches!(
                                st_info.kind,
                                DefKind::Struct | DefKind::Enum | DefKind::Union
                            )
                            && st_info.vis != Visibility::Pub
                        {
                            let clamp_vis = if st_info.owner_mod == info.owner_mod {
                                st_info.vis
                            } else {
                                Visibility::PubCrate
                            };
                            meta.vis = narrower_vis(meta.vis, clamp_vis);
                        }
                    } else {
                        meta.is_inherent_assoc = true;
                        meta.qual = hdr.self_type_head;
                        meta.target_self_qual = meta.qual.clone();
                        // Inherent items on a non-`pub` ADT cannot escape the ADT's crate
                        // (Rust rejects `E0446: private type in public interface`); clamp to
                        // `PubCrate` (or exact `self_ty` visibility when in the same module).
                        // Note: Voldemort `pub struct` inside a private mod has `vis == Pub`,
                        // so it remains `Pub`.
                        if let Some(st_def) = meta.target_self_type_def
                            && st_def.crate_id == id.crate_id
                            && let Some(st_info) = self.resolver.def_info(st_def, overlay)
                            && matches!(
                                st_info.kind,
                                DefKind::Struct | DefKind::Enum | DefKind::Union
                            )
                            && st_info.vis != Visibility::Pub
                        {
                            let clamp_vis = if st_info.owner_mod == info.owner_mod {
                                st_info.vis
                            } else {
                                Visibility::PubCrate
                            };
                            meta.vis = narrower_vis(meta.vis, clamp_vis);
                        }
                    }
                }
                DefKind::Trait => {
                    meta.is_trait_method = true;
                    meta.target_is_trait_decl = true;
                    meta.qual = strip_raw_ident(&pinfo.name).to_owned();
                    meta.target_trait_def = Some(pid);
                }
                DefKind::Enum | DefKind::Struct | DefKind::Union | DefKind::Variant => {
                    meta.qual = strip_raw_ident(&pinfo.name).to_owned();
                    meta.target_parent_def = Some(pid);
                    if info.kind == DefKind::Field && pinfo.kind == DefKind::Variant {
                        meta.target_parent_is_variant = true;
                        if let Some(enum_pid) = pinfo.parent_def
                            && let Some(einfo) = self.resolver.def_info(enum_pid, overlay)
                        {
                            meta.vis = narrower_vis(meta.vis, einfo.vis);
                        }
                    } else if matches!(info.kind, DefKind::Field | DefKind::Variant)
                        && matches!(pinfo.kind, DefKind::Struct | DefKind::Enum | DefKind::Union)
                    {
                        meta.vis = narrower_vis(meta.vis, pinfo.vis);
                    }
                    // Anonymous `pin_project!` projection structs (`__PinProj_*`, without an
                    // explicit `#[project = ...]`) are module-private in `pin-project-lite`;
                    // clamping their synthesized fields to `Private` avoids scanning the entire
                    // workspace for private fields like `Then::f`.
                    if info.kind == DefKind::Field
                        && pinfo.kind == DefKind::Struct
                        && pinfo.name.starts_with("__PinProj_")
                    {
                        meta.vis = Visibility::Private;
                    }
                }
                _ => {}
            }
        }

        // O-1: Query-time `use X as Y` / `pub use X as Y` alias discovery across reachable
        // workspace crates (up to depth 3; deeper alias chains honestly record `"alias_coverage"`).
        // Also perform a zero-shard-open FST check to detect whether any other active def shares
        // `meta.ident` (zero-cost fast path when the symbol name is globally unique!).
        if !meta.is_inherent_assoc
            && !meta.is_trait_method
            && !matches!(meta.kind, DefKind::Field | DefKind::Impl)
        {
            self.collect_alias_bindings(id, &mut meta, overlay);
            let crates = self.world.crates();
            let mut has_collision = matches!(meta.kind, DefKind::Module | DefKind::Fn)
                || is_common_std_name(&meta.ident)
                || meta
                    .ident
                    .bytes()
                    .next()
                    .is_some_and(|b| b.is_ascii_lowercase());
            if !has_collision {
                for (cid, ldef, kind) in self.world.lookup_exact_symbol(&meta.ident) {
                    if kind == DefKind::Impl || kind == DefKind::Field {
                        continue;
                    }
                    if cid == id.crate_id && ldef == id.local_def {
                        continue;
                    }
                    let is_ws = crates
                        .get(cid as usize)
                        .is_some_and(|c| c.is_workspace != 0);
                    let collides_in_reachable_ws = is_ws
                        || cid == id.crate_id
                        || self.world.crate_reaches(cid, id.crate_id)
                        || (meta.vis == Visibility::Pub
                            && crates.iter().any(|wc| {
                                wc.is_workspace != 0
                                    && self.world.crate_reaches(id.crate_id, wc.crate_id)
                                    && self.world.crate_reaches(cid, wc.crate_id)
                            }));
                    if collides_in_reachable_ws {
                        has_collision = true;
                        break;
                    }
                }
            }
            if !has_collision && let Some(ov) = overlay {
                'ov_scan: for of in ov.all_files() {
                    for od in &of.defs {
                        if matches!(od.kind, DefKind::Impl | DefKind::Field) {
                            continue;
                        }
                        if strip_raw_ident(&od.name) == meta.ident && of.global_def_id(od.idx) != id
                        {
                            has_collision = true;
                            break 'ov_scan;
                        }
                    }
                }
            }
            meta.has_name_collision = has_collision;
        }

        meta
    }

    pub(super) fn collect_alias_bindings(
        &self,
        target_id: GlobalDefId,
        meta: &mut RefMeta,
        overlay: Option<&DirtyOverlay>,
    ) {
        let Some(def_crate) = meta.def_crate else {
            return;
        };
        let reachable_crates: Vec<u16> = match meta.vis {
            Visibility::Pub => self
                .world
                .crates()
                .iter()
                .filter(|c| c.is_workspace != 0 && self.world.crate_reaches(def_crate, c.crate_id))
                .map(|c| c.crate_id)
                .collect(),
            _ => {
                if self
                    .world
                    .crates()
                    .get(def_crate as usize)
                    .is_some_and(|c| c.is_workspace != 0)
                {
                    vec![def_crate]
                } else {
                    Vec::new()
                }
            }
        };
        if reachable_crates.is_empty() {
            return;
        }
        let reachable_set: FxHashSet<u16> = reachable_crates.iter().copied().collect();

        let mut frontier: FxHashSet<String> = FxHashSet::default();
        frontier.insert(meta.ident.clone());
        let mut seen_frontier: FxHashSet<String> = FxHashSet::default();
        seen_frontier.insert(meta.ident.clone());
        let mut seen_bindings: FxHashSet<(String, u16, u32, bool)> = FxHashSet::default();

        for depth in 1..=(MAX_ALIAS_CHAIN_DEPTH + 1) {
            if frontier.is_empty() {
                break;
            }
            let mut next_frontier: FxHashSet<String> = FxHashSet::default();

            // 1. Live `DirtyOverlay` imports (take precedence over shadowed shard imports).
            if let Some(ov) = overlay {
                for of in ov.all_files() {
                    if !reachable_set.contains(&of.crate_id) {
                        continue;
                    }
                    for (inline_path, imp) in &of.imports {
                        if imp.is_glob
                            || imp.is_extern_crate
                            || imp.alias.is_empty()
                            || imp.alias == "_"
                        {
                            continue;
                        }
                        let Some(last_seg) = imp.path.last().map(String::as_str) else {
                            continue;
                        };
                        if !frontier.contains(last_seg) {
                            continue;
                        }
                        let key = (imp.alias.clone(), of.crate_id, of.owning_mod, imp.is_pub);
                        if depth <= MAX_ALIAS_CHAIN_DEPTH && seen_bindings.contains(&key) {
                            continue;
                        }
                        let seg_refs: Vec<&str> = imp.path.iter().map(String::as_str).collect();
                        if self.path_resolves_to_target_with_aliases(
                            VerifyScope {
                                crate_id: of.crate_id,
                                from_mod: of.owning_mod,
                                inline_path,
                                enclosing_item: None,
                                overlay,
                            },
                            (&seg_refs, imp.is_global),
                            target_id,
                            &meta.aliases,
                            4,
                        ) {
                            if depth > MAX_ALIAS_CHAIN_DEPTH {
                                meta.alias_depth_exceeded = true;
                                return;
                            }
                            if seen_bindings.insert(key) {
                                meta.aliases.push(AliasBinding {
                                    name: imp.alias.clone(),
                                    crate_id: of.crate_id,
                                    owner_mod: of.owning_mod,
                                    src_file_id: of.file_id,
                                    is_pub: imp.is_pub,
                                });
                            }
                            if seen_frontier.insert(imp.alias.clone()) {
                                next_frontier.insert(imp.alias.clone());
                            }
                        }
                    }
                }
            }

            // 2. Indexed shard `ImportEdge`s across reachable workspace crates (zero `CrateModTree`
            //    construction unless an aliased edge's last path segment hits `frontier`).
            for &cid in &reachable_crates {
                let Some(shard) = self.cache.get_shard(cid) else {
                    continue;
                };
                let view = shard.view();
                let mut mod_tree_cache: Option<Arc<CrateModTree>> = None;

                for edge in view.imports() {
                    if edge.alias_name == 0 {
                        continue;
                    }
                    if (edge.flags_cfg & (IMPORT_FLAG_GLOB | IMPORT_FLAG_EXTERN_CRATE)) != 0 {
                        continue;
                    }
                    if !self.world.is_cfg_active(cid, import_cfg_id(edge.flags_cfg)) {
                        continue;
                    }
                    let alias = strip_raw_ident(view.import_alias(edge).trim());
                    if alias.is_empty() || alias == "_" {
                        continue;
                    }
                    let raw_path = view.import_path(edge).trim();
                    let Some(last_seg) = import_path_last_seg(raw_path) else {
                        continue;
                    };
                    if !frontier.contains(last_seg) {
                        continue;
                    }

                    let tree = match mod_tree_cache.as_ref() {
                        Some(t) => t,
                        None => {
                            let Some(t) = self.resolver.get_mod_tree(cid) else {
                                break;
                            };
                            mod_tree_cache.insert(t)
                        }
                    };

                    let (owner_mod, src_file_id) = if edge.src_mod == u32::MAX {
                        if !view.files().is_empty() && !tree.is_file_active(0) {
                            continue;
                        }
                        (MOD_ROOT, 0u16)
                    } else if (edge.src_mod & 0x8000_0000) != 0 {
                        let fid = (edge.src_mod & 0x7FFF_FFFF) as u16;
                        if !tree.is_file_active(fid) {
                            continue;
                        }
                        (
                            tree.file_to_mod
                                .get(fid as usize)
                                .copied()
                                .unwrap_or(MOD_ROOT),
                            fid,
                        )
                    } else {
                        let mid = edge.src_mod;
                        if !tree.is_def_active(mid) {
                            continue;
                        }
                        let fid = tree.mod_to_file.get(&mid).copied().unwrap_or_else(|| {
                            view.defs()
                                .get(mid as usize)
                                .map_or(u16::MAX, |d| d.file_id)
                        });
                        (mid, fid)
                    };

                    if overlay.is_some_and(|ov| ov.shadows_shard_import(cid, src_file_id)) {
                        continue;
                    }

                    let is_pub = (edge.flags_cfg & IMPORT_FLAG_PUB) != 0;
                    let key = (alias.to_owned(), cid, owner_mod, is_pub);
                    if depth <= MAX_ALIAS_CHAIN_DEPTH && seen_bindings.contains(&key) {
                        continue;
                    }

                    let (segs, is_global) = parse_import_path_segs(raw_path);
                    if segs.is_empty() {
                        continue;
                    }
                    if self.path_resolves_to_target_with_aliases(
                        VerifyScope {
                            crate_id: cid,
                            from_mod: owner_mod,
                            inline_path: &[],
                            enclosing_item: None,
                            overlay,
                        },
                        (&segs, is_global),
                        target_id,
                        &meta.aliases,
                        4,
                    ) {
                        if depth > MAX_ALIAS_CHAIN_DEPTH {
                            meta.alias_depth_exceeded = true;
                            return;
                        }
                        if seen_bindings.insert(key) {
                            meta.aliases.push(AliasBinding {
                                name: alias.to_owned(),
                                crate_id: cid,
                                owner_mod,
                                src_file_id,
                                is_pub,
                            });
                        }
                        if seen_frontier.insert(alias.to_owned()) {
                            next_frontier.insert(alias.to_owned());
                        }
                    }
                }
            }

            frontier = next_frontier;
        }
    }

    pub(super) fn aliases_for_file(
        &self,
        crate_id: u16,
        local_fid: Option<u16>,
        meta: &RefMeta,
    ) -> Vec<String> {
        if meta.aliases.is_empty() {
            return Vec::new();
        }
        let mut out: Vec<String> = Vec::new();
        for ab in &meta.aliases {
            if ab.name == meta.ident {
                continue;
            }
            let applies = if ab.is_pub {
                self.world.crate_reaches(ab.crate_id, crate_id)
            } else if ab.crate_id == crate_id {
                if let Some(lfid) = local_fid
                    && let Some(tree) = self.resolver.get_mod_tree(crate_id)
                {
                    local_file_in_private_alias_scope(&tree, lfid, ab)
                } else {
                    true
                }
            } else {
                false
            };
            if applies && !out.iter().any(|s| s == &ab.name) {
                out.push(ab.name.clone());
            }
        }
        out
    }

    pub(super) fn module_super_ws_files(&self, meta: &RefMeta) -> FxHashSet<u32> {
        let mut out = FxHashSet::default();
        if meta.kind != DefKind::Module {
            return out;
        }
        let Some(tid) = meta.target_def else {
            return out;
        };
        let Some(mt) = self.resolver.get_mod_tree(tid.crate_id) else {
            return out;
        };
        let Some(shard) = self.cache.get_shard(tid.crate_id) else {
            return out;
        };
        let view = shard.view();
        let mut local_fids: Vec<u16> = Vec::new();
        if let Some(&own_fid) = mt.mod_to_file.get(&tid.local_def) {
            local_fids.push(own_fid);
        } else if let Some(drec) = view.defs().get(tid.local_def as usize) {
            local_fids.push(drec.file_id);
        }
        for (&child_mod, &parent_mod) in &mt.mod_parent {
            if parent_mod == tid.local_def
                && let Some(&cfid) = mt.mod_to_file.get(&child_mod)
                && !local_fids.contains(&cfid)
            {
                local_fids.push(cfid);
            }
        }
        if !local_fids.is_empty() {
            let ws_files = self.world.ws_files();
            for lfid in local_fids {
                let target_path = view.file_path(lfid);
                if target_path.is_empty() {
                    continue;
                }
                if let Some((ws_fid, _)) = ws_files.iter().enumerate().find(|(_, wf)| {
                    wf.crate_id == tid.crate_id && self.world.str_at(wf.path_off) == target_path
                }) {
                    out.insert(ws_fid as u32);
                }
            }
        }
        out
    }

    pub(super) fn run_stage1_prune(&self, meta: &RefMeta) -> Vec<(u32, u16)> {
        self.run_stage1_prune_with_stats(meta).0
    }

    pub(super) fn run_stage1_prune_with_stats(
        &self,
        meta: &RefMeta,
    ) -> (Vec<(u32, u16)>, Stage1PruneStats) {
        let mut raw_postings = Vec::new();
        self.world
            .decode_ident_postings_u32(hash64_str(&meta.ident), &mut raw_postings);
        let mut postings_seen = raw_postings.len();

        // Context-tag mask derived from `DefKind` + receiver.
        let mut required_ctx: u8 = if !meta.has_resolved_target {
            0xFF
        } else {
            match meta.kind {
                DefKind::Fn if meta.is_inherent_assoc && !meta.has_self => {
                    // Include `CTX_PATH_SEG` so `Type::make::<u8>()` (turbofish) is never
                    // dropped even on pre-existing indexes where `next_is_colon2` ran first.
                    CTX_QUALIFIED_SEG | CTX_PATH_SEG
                }
                DefKind::Fn if meta.is_trait_method && !meta.has_self => {
                    CTX_QUALIFIED_SEG | CTX_PATH_SEG
                }
                DefKind::Fn if meta.has_self => {
                    // Include `CTX_TYPE` (`0x08`) so qualified turbofish calls like
                    // `Type::method::<T>(&val)` (tagged `CTX_TYPE | CTX_PATH_SEG = 0x09`
                    // in `f1-s1` because `next_is_colon2` precedes `prev_is_colon2`) are
                    // never pruned on existing v0.1.0 or freshly built `f1-s1` indexes,
                    // while plain `CTX_PATH_SEG` (`0x01`) and `CTX_FIELD` (`0x04`) stay pruned.
                    CTX_METHOD_CALL | CTX_QUALIFIED_SEG | CTX_TYPE
                }
                DefKind::Fn => CTX_PATH_SEG | CTX_IMPORT,
                DefKind::TypeAlias if meta.is_inherent_assoc || meta.is_trait_method => {
                    CTX_TYPE | CTX_PATH_SEG | CTX_QUALIFIED_SEG
                }
                DefKind::Struct
                | DefKind::Enum
                | DefKind::Union
                | DefKind::Trait
                | DefKind::TypeAlias => CTX_TYPE | CTX_PATH_SEG | CTX_IMPORT,
                DefKind::MacroRules | DefKind::MacroDef => {
                    CTX_MACRO | CTX_IMPORT | CTX_PATH_SEG | CTX_ITEM_MACRO
                }
                DefKind::Field => {
                    // Include `CTX_MACRO` so `x.field != y` (where `!=` starts with `BANG`
                    // and the indexer tags `field` as `CTX_MACRO`) is never silently missed.
                    CTX_FIELD | CTX_MACRO
                }
                DefKind::Const | DefKind::Static => {
                    // Include `CTX_FIELD` (`0..CONST`) and `CTX_MACRO` (`CONST != x`).
                    CTX_PATH_SEG | CTX_TYPE | CTX_IMPORT | CTX_FIELD | CTX_MACRO
                }
                DefKind::Module => CTX_PATH_SEG | CTX_TYPE | CTX_IMPORT | CTX_ITEM_MACRO,
                DefKind::Variant => CTX_PATH_SEG | CTX_TYPE | CTX_IMPORT | CTX_MACRO,
                DefKind::Impl => 0xFF,
            }
        };
        if meta.is_proc_macro_attr || meta.is_proc_macro_derive {
            required_ctx |= CTX_ITEM_MACRO;
        }

        let mut candidates: Vec<(u32, u16)> = raw_postings
            .iter()
            .filter(|&&(_, _, mask)| (mask & required_ctx) != 0)
            .map(|&(fid, fn_idx, _)| (fid, fn_idx))
            .collect();

        // For `#[proc_macro_derive(DeriveName)]`, also pull indexed postings for `DeriveName`
        // so `#[derive(DeriveName)]` inside function bodies (e.g. local structs inside `#[test]` fns!)
        // is discovered via Stage 1 postings with zero extra full-file parsing.
        if meta.is_proc_macro_derive
            && let Some(ref dname) = meta.proc_macro_derive_name
            && dname != &meta.ident
        {
            let mut derive_postings = Vec::new();
            self.world
                .decode_ident_postings_u32(hash64_str(dname), &mut derive_postings);
            postings_seen += derive_postings.len();
            for &(fid, fn_idx, _) in &derive_postings {
                candidates.push((fid, fn_idx));
            }
        }

        // O-1: Union file/crate-scoped postings for discovered `use X as Y` / `pub use X as Y` aliases.
        if !meta.aliases.is_empty() {
            let ws_files = self.world.ws_files();
            let mut unique_names: Vec<&str> = Vec::new();
            for ab in &meta.aliases {
                if ab.name != meta.ident && !unique_names.contains(&ab.name.as_str()) {
                    unique_names.push(ab.name.as_str());
                }
            }
            let mut alias_postings = Vec::new();
            for alias_name in unique_names {
                self.world
                    .decode_ident_postings_u32(hash64_str(alias_name), &mut alias_postings);
                postings_seen += alias_postings.len();
                if alias_postings.is_empty() {
                    continue;
                }
                let mut file_ok_cache: FxHashMap<u32, bool> = FxHashMap::default();
                for &(ws_fid, fn_idx, mask) in &alias_postings {
                    if (mask & required_ctx) == 0 {
                        continue;
                    }
                    let ok = *file_ok_cache.entry(ws_fid).or_insert_with(|| {
                        let Some(wf) = ws_files.get(ws_fid as usize) else {
                            return false;
                        };
                        let file_path = self.world.str_at(wf.path_off);
                        let mut local_fid_opt: Option<Option<u16>> = None;
                        for ab in &meta.aliases {
                            if ab.name != alias_name {
                                continue;
                            }
                            if ab.is_pub && self.world.crate_reaches(ab.crate_id, wf.crate_id) {
                                return true;
                            }
                            if !ab.is_pub && ab.crate_id == wf.crate_id {
                                let lfid = *local_fid_opt.get_or_insert_with(|| {
                                    self.local_file_id_for_path(wf.crate_id, file_path)
                                });
                                if let Some(lf) = lfid
                                    && let Some(tree) = self.resolver.get_mod_tree(wf.crate_id)
                                {
                                    if local_file_in_private_alias_scope(&tree, lf, ab) {
                                        return true;
                                    }
                                } else {
                                    return true;
                                }
                            }
                        }
                        false
                    });
                    if ok {
                        candidates.push((ws_fid, fn_idx));
                    }
                }
            }
        }

        // Note: Dim 2 (Qualifier Bigram hard pruning) and Dim 3 (Trait-in-Scope Bitmap hard
        // pruning) are intentionally disabled because Rust type aliases (`use Foo as F; F::new()`)
        // and qualified trait bounds (`fn run<T: path::Execute>(x: T)`) cannot be pruned soundly
        // by bare lexical bigrams or import bitmaps! Stage 2 performs semantic verification instead.

        // When finding references to a module, also include the module's own file (for
        // inline `mod child { super::... }`) and direct child module files so `super::` hits are found.
        if meta.kind == DefKind::Module {
            let ws_files = self.world.ws_files();
            for ws_fid in self.module_super_ws_files(meta) {
                if let Some(wf) = ws_files.get(ws_fid as usize) {
                    candidates.push((ws_fid, u16::MAX));
                    for fi in 0..wf.fn_count {
                        candidates.push((ws_fid, fi));
                    }
                }
            }
        }

        // Item-level `MACRO_CALL`s, `ATTR`s, and intermediate `use` path segments are indexed
        // directly into `ws_index.ident_postings` (`CTX_ITEM_MACRO` / `CTX_IMPORT`, SEMANTIC_VERSION >= 9),
        // eliminating full-workspace disk scans for macros, modules, and proc-macro attrs/derives.
        if matches!(meta.vis, Visibility::Private | Visibility::PubSelf)
            && let Some(def_file) = meta.def_ws_file
        {
            // Ensure same-file item-level macro blocks (e.g. `cfg_*! { ... }` in `driver.rs`) are scanned.
            candidates.push((def_file, u16::MAX));
        }

        // Visibility & Crate Reachability Mask.
        let context_candidates = candidates.len();
        if let Some(def_crate) = meta.def_crate {
            let ws_files = self.world.ws_files();
            match meta.vis {
                Visibility::Private | Visibility::PubSelf => {
                    if matches!(meta.kind, DefKind::MacroRules | DefKind::MacroDef) {
                        // `#[macro_use]` scopes `macro_rules!` across the entire defining crate.
                        candidates.retain(|&(fid, _)| {
                            ws_files
                                .get(fid as usize)
                                .is_some_and(|f| f.crate_id == def_crate)
                        });
                    } else if let Some(def_file) = meta.def_ws_file {
                        candidates.retain(|&(fid, _)| {
                            self.private_ws_file_visible_to_target(def_crate, def_file, fid)
                        });
                    } else {
                        candidates.retain(|&(fid, _)| {
                            ws_files
                                .get(fid as usize)
                                .is_some_and(|f| f.crate_id == def_crate)
                        });
                    }
                }
                Visibility::PubSuper => {
                    let parent_mod_opt = meta.target_def.and_then(|tid| {
                        let info = self.resolver.def_info(tid, None)?;
                        let tree = self.resolver.get_mod_tree(def_crate)?;
                        let pmod = tree
                            .mod_parent
                            .get(&info.owner_mod)
                            .copied()
                            .unwrap_or(MOD_ROOT);
                        let pmod_ws_fid = tree.mod_to_file.get(&pmod).and_then(|&lfid| {
                            let sh = self.cache.get_shard(def_crate)?;
                            let p = sh.view().file_path(lfid);
                            ws_files
                                .iter()
                                .position(|wf| {
                                    wf.crate_id == def_crate && self.world.str_at(wf.path_off) == p
                                })
                                .map(|i| i as u32)
                        });
                        Some((tree, pmod, pmod_ws_fid))
                    });
                    candidates.retain(|&(fid, _)| {
                        let Some(f) = ws_files.get(fid as usize) else {
                            return false;
                        };
                        if f.crate_id != def_crate {
                            return false;
                        }
                        if let Some((ref tree, parent_mod, pmod_ws_fid)) = parent_mod_opt
                            && parent_mod != MOD_ROOT
                            && let Some(lfid) = self
                                .local_file_id_for_path(def_crate, self.world.str_at(f.path_off))
                        {
                            let file_mod = tree
                                .file_to_mod
                                .get(lfid as usize)
                                .copied()
                                .unwrap_or(MOD_ROOT);
                            if file_mod != MOD_ROOT {
                                return mod_is_same_or_descendant(tree, file_mod, parent_mod);
                            }
                            if let Some(pws) = pmod_ws_fid {
                                return private_ws_file_visible(&self.world, pws, fid);
                            }
                        }
                        true
                    });
                }
                Visibility::PubCrate | Visibility::PubIn => {
                    candidates.retain(|&(fid, _)| {
                        ws_files
                            .get(fid as usize)
                            .is_some_and(|f| f.crate_id == def_crate)
                    });
                }
                Visibility::Pub => {
                    candidates.retain(|&(fid, _)| {
                        ws_files
                            .get(fid as usize)
                            .is_some_and(|f| self.world.crate_reaches(def_crate, f.crate_id))
                    });
                }
            }
        }

        candidates.sort_unstable();
        candidates.dedup();
        (
            candidates,
            Stage1PruneStats {
                postings_seen,
                context_candidates,
            },
        )
    }

    pub(super) fn run_stage2_verify_with_evidence(
        &self,
        req: Stage2VerifyReq<'_>,
        s1_stats: Stage1PruneStats,
        collect_evidence: bool,
        loc_cache: &mut EphemeralLineCache,
    ) -> (
        usize,
        Vec<RefHit>,
        bool,
        Vec<String>,
        Option<SearchEvidence>,
    ) {
        let Stage2VerifyReq {
            meta,
            target_id,
            target_def,
            candidates,
            limit,
            overlay,
            cancel,
            include_snippets,
            deadline,
            max_candidates,
        } = req;
        let module_super_files = self.module_super_ws_files(meta);
        let mut cursor = Stage2Cursor::new(
            meta.clone(),
            target_id,
            target_def.cloned(),
            candidates.to_vec(),
            module_super_files,
            overlay,
            Stage2Sink::Refs {
                hits: Vec::new(),
                limit,
                include_snippets,
            },
        );
        cursor.deadline = deadline;
        cursor.max_candidates = max_candidates;
        cursor.evidence.collect_sites = collect_evidence;
        self.step_stage2_cursor(&mut cursor, overlay, loc_cache, cancel, None);
        // In explain / semantic-diff audit mode, scan reachable workspace files for string-literal
        // attribute callbacks (`#[serde(skip_serializing_if = "foo")]`, `#[serde(with = "mod")]`)
        // and implicit format captures (`eprintln!("{MY_CONST}")`) — even when ordinary Rust hits
        // were already verified (so mixed targets like `ERROR_CAT_TAG_PREFIX` / `PROGRESS_TOKEN`
        // never undercount or report falsely complete coverage).
        if collect_evidence
            && !cursor.truncated
            && meta.has_resolved_target
            && matches!(
                meta.kind,
                DefKind::Const | DefKind::Static | DefKind::Fn | DefKind::Module
            )
        {
            self.audit_string_and_attr_references(meta, overlay, &mut cursor);
        }
        let incomplete = cursor.incomplete_sorted();
        let hits = match cursor.sink {
            Stage2Sink::Refs { hits, .. } => hits,
            Stage2Sink::IncomingCalls { .. } => Vec::new(),
        };
        let evidence = collect_evidence.then(|| SearchEvidence {
            postings_seen: s1_stats.postings_seen,
            context_candidates: s1_stats.context_candidates,
            reachable_candidates: candidates.len(),
            bodies_checked: cursor.fns_parsed + cursor.evidence.item_scopes_checked,
            verified_hits: hits.len(),
            rejected_mismatches: cursor.evidence.rejected_mismatches,
            unresolved_sites: cursor.evidence.unresolved_sites,
            skipped_candidates: cursor.evidence.skipped_candidates,
            unverified_sites: cursor.evidence.unverified_sites,
            unverified_sites_truncated: cursor.evidence.unverified_sites_truncated,
            audit_blockers: Vec::new(),
        });
        (
            cursor.fns_parsed,
            hits,
            cursor.truncated,
            incomplete,
            evidence,
        )
    }

    /// Sound crate-scoped check: could `ident` possibly resolve to `target_qual` via a reachable
    /// `type Alias = ...` in `from_crate` (or is `ident` absent from the world FST)?
    /// Returns `false` for concrete non-alias types (`Vec`, `Arc`, `Box`, `Mutex`, `FxHashMap`,
    /// `Builder`, etc.) whose reachable `TypeAlias`es (if any) cannot point to `target_qual`.
    fn ident_may_alias_target_type(
        &self,
        from_crate: u16,
        def_crate: Option<u16>,
        ident: &str,
        target_qual: &str,
        cache: &mut FxHashMap<String, bool>,
    ) -> bool {
        if let Some(&cached) = cache.get(ident) {
            return cached;
        }
        let syms = self.world.lookup_exact_symbol(ident);
        let res = if syms.is_empty() {
            true
        } else {
            let mut may_alias = false;
            for (cid, ldef, kind) in syms {
                if kind != DefKind::TypeAlias {
                    continue;
                }
                if cid != from_crate && !self.world.crate_reaches(cid, from_crate) {
                    continue;
                }
                // Inspect the alias RHS signature in shard mmap (zero file I/O):
                // if RHS explicitly names `target_qual`, or its head is empty/another `TypeAlias`
                // (chained alias), conservatively treat as plausible; otherwise reject soundly!
                let Some(sh) = self.cache.get_shard(cid) else {
                    may_alias = true;
                    break;
                };
                let view = sh.view();
                let Some(drec) = view.defs().get(ldef as usize) else {
                    may_alias = true;
                    break;
                };
                let (_, sig) = view.def_sig(drec);
                let Some((lhs, rhs)) = sig.split_once('=') else {
                    // Associated type declaration `type Item;` inside a trait — never a type alias to `target_qual`.
                    continue;
                };
                let rhs = rhs.trim().trim_end_matches(';').trim();
                if rhs.is_empty() || rhs.contains(target_qual) {
                    may_alias = true;
                    break;
                }
                let Some(rhs_ty) = crate::sig::parse_type_expr(rhs) else {
                    may_alias = true;
                    break;
                };
                let Some(rhs_head) = rhs_ty.head_name() else {
                    may_alias = true;
                    break;
                };
                if rhs_head == target_qual {
                    may_alias = true;
                    break;
                }
                // Self-named wrapper alias (`pub(crate) type Arc<T> = std::sync::Arc<T>;` in
                // `loom`): every other reachable `TypeAlias` named `ident` is already visited by
                // this loop, so `rhs_head == ident` cannot introduce a new chain to `target_qual`.
                if rhs_head == ident {
                    continue;
                }
                // Sound DAG reachability pruning: if the crate `cid` defining this `TypeAlias`
                // cannot depend (directly or transitively) on `def_crate`, then no concrete type
                // in `cid`'s dependency cone can name `def_crate::target_qual`! Only keep if
                // `rhs_head` is itself a generic type param declared on `lhs` (`type Id<T> = T;`).
                if let Some(dc) = def_crate
                    && !self.world.crate_reaches(dc, cid)
                    && !type_alias_lhs_declares_param(lhs, rhs_head)
                {
                    continue;
                }
                // Chained type alias (`type A = B; type B = Target`)? Check FST for `rhs_head`.
                let rhs_syms = self.world.lookup_exact_symbol(rhs_head);
                if rhs_syms.is_empty()
                    || rhs_syms.iter().any(|&(rcid, _, rk)| {
                        rk == DefKind::TypeAlias
                            && (rcid == cid || self.world.crate_reaches(rcid, cid))
                    })
                {
                    may_alias = true;
                    break;
                }
            }
            may_alias
        };
        cache.insert(ident.to_owned(), res);
        res
    }

    /// Returns `true` iff `local_fid` in `crate_id` could contain an `impl` whose `Self` is
    /// `target_qual` (inherent or trait impl, including blanket/alias/`include!()` files),
    /// enabling O(1) rejection of unrelated `Self::new()` across 400+ non-matching files.
    fn file_has_impl_for_target(
        &self,
        crate_id: u16,
        def_crate: Option<u16>,
        local_fid: Option<u16>,
        target_qual: &str,
        alias_cache: &mut FxHashMap<String, bool>,
    ) -> bool {
        let Some(lfid) = local_fid else {
            return true;
        };
        let Some(sh) = self.cache.get_shard(crate_id) else {
            return true;
        };
        let view = sh.view();
        if view
            .files()
            .get(lfid as usize)
            .is_none_or(|fe| (fe.file_flags & FILE_FLAG_INCLUDED) != 0)
        {
            return true;
        }
        for d in view.defs() {
            if d.file_id != lfid || unpack_kind(d.kind_flags) != DefKind::Impl {
                continue;
            }
            let (_, sig) = view.def_sig(d);
            let hdr = parse_impl_header(sig);
            if hdr.self_type_head.is_empty()
                || hdr.self_type_head == target_qual
                || self.ident_may_alias_target_type(
                    crate_id,
                    def_crate,
                    &hdr.self_type_head,
                    target_qual,
                    alias_cache,
                )
            {
                return true;
            }
        }
        false
    }

    /// Advance a [`Stage2Cursor`] until finished, canceled, or preempted by a High-priority job.
    /// Returns `true` when finished/canceled, `false` when yielded cleanly.
    pub(super) fn step_stage2_cursor(
        &self,
        cursor: &mut Stage2Cursor,
        overlay: Option<&DirtyOverlay>,
        loc_cache: &mut EphemeralLineCache,
        cancel: Option<&AtomicBool>,
        preempt: Option<&AtomicBool>,
    ) -> bool {
        // Run candidate verification in its own scope so per-file source/LineIndex and Tier 2
        // caches are dropped BEFORE item-macro / overlay / override phases (preventing peak RAM
        // from stacking across phases).
        if let Some(done) = self.step_stage2_candidates(cursor, overlay, cancel, preempt) {
            return done;
        }
        if self.step_stage2_item_macro_scan(cursor, overlay, loc_cache, cancel) {
            return true;
        }
        self.step_stage2_overlay_and_overrides(cursor, overlay, loc_cache, cancel)
    }

    fn emit_verified_item_matches(
        &self,
        target: Stage2Target<'_>,
        file_ctx: (u16, Option<u16>, &str, &str),
        matches: Vec<super::scan::ScannedRef>,
        dedup_existing: bool,
        overlay: Option<&DirtyOverlay>,
        out: &mut Stage2CursorOut<'_>,
    ) -> bool {
        let (crate_id, local_fid, file_path, file_src) = file_ctx;
        let needs_receiver_check = needs_stage2_receiver_check(target.meta);
        let mut item_verify_tree: Option<SyntaxTree> = None;
        let mut item_line_idx: Option<LineIndex> = None;
        for m in matches {
            if !target.meta.target_is_inactive_def
                && let Some(hdr) = m.macro_call_hdr
                && self.is_item_macro_hdr_cfg_inactive(crate_id, file_src, hdr)
            {
                continue;
            }
            if is_same_as_def(target.target_def, file_path, m.byte_off, Some(file_src)) {
                continue;
            }
            match self.verify_stage2_item_match(
                ItemMatchCtx {
                    crate_id,
                    local_fid,
                    file_src,
                    meta: target.meta,
                    target_id: target.target_id,
                    needs_receiver_check,
                    overlay,
                },
                &m,
                &mut item_verify_tree,
                out.incomplete_set,
            ) {
                ReceiverVerify::Matched => {}
                ReceiverVerify::Mismatched => {
                    out.evidence.rejected_mismatches += 1;
                    continue;
                }
                ReceiverVerify::Unresolved => {
                    let (line, col) = if out.evidence.collect_sites {
                        item_line_idx
                            .get_or_insert_with(|| LineIndex::new(file_src))
                            .line_col(m.byte_off)
                    } else {
                        (0, 0)
                    };
                    let reason = if m.in_macro_tt {
                        "macro_unexpanded"
                    } else if target.meta.kind == DefKind::Field && m.record_path.is_some() {
                        "path_type_unresolved"
                    } else {
                        "receiver_type_unresolved"
                    };
                    out.evidence
                        .record_unverified(file_path, line, col, String::new(), reason);
                    continue;
                }
            }
            if let Stage2Sink::Refs {
                include_snippets, ..
            } = out.sink
            {
                let idx = item_line_idx.get_or_insert_with(|| LineIndex::new(file_src));
                let (line, col) = idx.line_col(m.byte_off);
                let snippet = if *include_snippets {
                    idx.line_slice(file_src, line).trim().to_owned()
                } else {
                    String::new()
                };
                let byte_len = ident_len_at_nonempty(file_src, m.byte_off as usize) as u32;
                let hit = RefHit {
                    file: file_path.to_owned(),
                    line,
                    col,
                    byte_start: m.byte_off,
                    byte_len,
                    enclosing_fn: String::new(),
                    context: m.ctx.to_owned(),
                    snippet,
                };
                if out.sink.push_ref_hit(hit, dedup_existing) {
                    *out.truncated = true;
                    return true;
                }
            }
        }
        false
    }

    fn step_stage2_candidates(
        &self,
        cursor: &mut Stage2Cursor,
        overlay: Option<&DirtyOverlay>,
        cancel: Option<&AtomicBool>,
        preempt: Option<&AtomicBool>,
    ) -> Option<bool> {
        let ws_files = self.world.ws_files();
        let fn_spans = self.world.ws_fn_spans();
        let is_incoming = matches!(cursor.sink, Stage2Sink::IncomingCalls { .. });
        let meta = &cursor.meta;
        let target_id = cursor.target_id;

        let mut read_buf: Vec<u8> = Vec::with_capacity(8192);
        let mut open_file_id: Option<u32> = None;
        let mut open_file: Option<File> = None;
        let mut cur_meta_ws_fid: Option<u32> = None;
        let mut cur_local_fid: Option<u16> = None;
        let mut cur_file_active = true;
        let mut cur_file_aliases: Vec<String> = Vec::new();
        let mut cur_file_has_target_impl = true;

        let needs_receiver_check = needs_stage2_receiver_check(meta);
        let target_is_sysroot_mod = meta.kind == DefKind::Module
            && meta
                .def_crate
                .is_some_and(|dc| matches!(self.world.crate_name(dc), "std" | "core" | "alloc"));

        // Ephemeral per-slice Tier 2 session & single-file source/LineIndex cache:
        // `cursor.candidates` is sorted by `(ws_fid, fn_idx)`, so dropping `file_loc_cache`
        // whenever `ws_fid` advances guarantees AT MOST 1 source file + `LineIndex` stays in RAM
        // at any instant while keeping `shared_t2_session` warm across files for fast P95 latency!
        let mut shared_t2_session: Option<tier2::Tier2Session<'_>> = None;
        let mut shared_in_scope: FxHashMap<
            (u16, u32, Vec<String>),
            Option<tier2::InScopeTraitsList>,
        > = FxHashMap::default();
        let mut file_loc_cache = EphemeralLineCache::new();
        let mut t2_fns_since_reset = 0usize;
        // Cache `qualifier_matches_self_type` per `(crate_id, from_mod, inline_path, segs, is_global)`
        // within a crate, plus a cross-crate FST non-alias cache so `Arc::new`/`Vec::new`/`Mutex::new`
        // across 250 test crates never trigger redundant shard/mod-tree loads!
        let mut qual_self_cache: FxHashMap<QualSelfCacheKey, bool> = FxHashMap::default();
        let mut qual_self_cache_crate: Option<u16> = None;
        let mut fast_reject_cache = FastConcreteRejectCache::default();
        let fast_reject_owner: Option<GlobalDefId> = if needs_receiver_check {
            let cand = if meta.kind == DefKind::Field && !meta.target_parent_is_variant {
                meta.target_parent_def
            } else if meta.is_inherent_assoc && !meta.is_trait_method {
                meta.target_self_type_def
            } else {
                None
            };
            cand.filter(|&g| {
                !matches!(self.world.crate_name(g.crate_id), "core" | "alloc" | "std")
                    && self.resolver.def_info(g, overlay).is_some_and(|di| {
                        matches!(di.kind, DefKind::Struct | DefKind::Enum | DefKind::Union)
                    })
            })
        } else {
            None
        };
        let can_fast_accept: bool = if let (Some(owner_gid), Some(tid)) =
            (fast_reject_owner, target_id)
            && let Some(tinfo) = self.resolver.def_info(tid, overlay)
            && let Some(oinfo) = self.resolver.def_info(owner_gid, overlay)
        {
            let target_active = is_overlay_def(tid.local_def)
                || self.cache.get_shard(tid.crate_id).is_some_and(|sh| {
                    let view = sh.view();
                    view.defs().get(tid.local_def as usize).is_some_and(|d| {
                        let (cfg_id, _) = view.def_sig(d);
                        self.world.is_cfg_active(tid.crate_id, cfg_id)
                    })
                });
            if !target_active {
                false
            } else if meta.kind == DefKind::Field {
                // Ensure `owner_gid` does not declare duplicate `#[cfg]` fields with `meta.ident`.
                if is_overlay_def(owner_gid.local_def) {
                    false
                } else {
                    self.cache.get_shard(owner_gid.crate_id).is_some_and(|sh| {
                        let view = sh.view();
                        let defs = view.defs();
                        let mut count = 0usize;
                        for child in self.resolver.direct_children_fast(owner_gid, overlay) {
                            if child.crate_id != owner_gid.crate_id {
                                continue;
                            }
                            if let Some(d) = defs.get(child.local_def as usize)
                                && unpack_kind(d.kind_flags) == DefKind::Field
                                && strip_raw_ident(view.str_at(d.name_off)) == meta.ident
                            {
                                count += 1;
                                if count > 1 {
                                    return false;
                                }
                            }
                        }
                        count == 1
                    })
                }
            } else {
                // Non-generic concrete ADT (`E0592` forbids duplicate inherent methods) with standard
                // non-`Pin` receiver and no overlay override.
                !oinfo.signature.contains('<')
                    && !tinfo.signature.contains("Pin<")
                    && overlay.is_none()
            }
        } else {
            false
        };
        let mut crate_import_aliases: FxHashSet<String> = FxHashSet::default();
        let mut type_alias_names_cache: FxHashMap<String, bool> = FxHashMap::default();
        let mut cur_file_local_adt_cache: FxHashMap<String, bool> = FxHashMap::default();
        let colon2_ident = if meta.is_inherent_assoc && !meta.has_self {
            format!("::{}", meta.ident)
        } else {
            String::new()
        };
        let bang_ident = if matches!(meta.kind, DefKind::MacroRules | DefKind::MacroDef) {
            format!("{}!", meta.ident)
        } else {
            String::new()
        };
        let bang_ws_ident = if matches!(meta.kind, DefKind::MacroRules | DefKind::MacroDef) {
            format!("{} !", meta.ident)
        } else {
            String::new()
        };
        let mod_prefix_c2 = if meta.kind == DefKind::Module {
            format!("{}::", meta.ident)
        } else {
            String::new()
        };
        let suffix_c2 = format!("::{}", meta.ident);
        let bare_attr_ident = if meta.is_proc_macro_attr {
            format!("#[{}", meta.ident)
        } else {
            String::new()
        };

        let mut processed = 0usize;
        while cursor.next_idx < cursor.candidates.len() {
            let run_ws_fid = cursor.candidates[cursor.next_idx].0;
            // Ephemeral per-file skeleton parse + batched SyntaxTree (dropped immediately when
            // `run_ws_fid` advances -> 0 retained RAM, eliminates O(N²) full-file re-lexing
            // when a single file has 10–50+ candidate functions needing Tier 2!).
            let file_src_cell: OnceCell<Arc<str>> = OnceCell::new();
            let mut file_skel: Option<FileSkeletonParse<'_>> = None;
            let mut batch_tree: Option<(SyntaxTree, Vec<(u32, u32)>)> = None;

            while cursor.next_idx < cursor.candidates.len()
                && cursor.candidates[cursor.next_idx].0 == run_ws_fid
            {
                if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                    cursor.evidence.skipped_candidates +=
                        cursor.candidates.len().saturating_sub(cursor.next_idx);
                    cursor.truncated = true;
                    return Some(true);
                }
                if cursor
                    .deadline
                    .is_some_and(|dl| std::time::Instant::now() >= dl)
                {
                    cursor.evidence.skipped_candidates +=
                        cursor.candidates.len().saturating_sub(cursor.next_idx);
                    cursor.truncated = true;
                    cursor.incomplete_set.insert("compute_budget_time_exceeded");
                    return Some(true);
                }
                if cursor
                    .max_candidates
                    .is_some_and(|cap| cursor.fns_parsed >= cap)
                {
                    cursor.evidence.skipped_candidates +=
                        cursor.candidates.len().saturating_sub(cursor.next_idx);
                    cursor.truncated = true;
                    cursor
                        .incomplete_set
                        .insert("compute_budget_candidates_exceeded");
                    return Some(true);
                }
                if cursor.sink.at_limit() {
                    cursor.evidence.skipped_candidates +=
                        cursor.candidates.len().saturating_sub(cursor.next_idx);
                    cursor.truncated = true;
                    return Some(true);
                }
                if processed > 0 && preempt.is_some_and(|p| p.load(Ordering::Acquire)) {
                    return Some(false);
                }
                let (ws_fid, fn_idx) = cursor.candidates[cursor.next_idx];
                cursor.next_idx += 1;
                processed += 1;

                // Item-level matches never have an enclosing function caller.
                if is_incoming && fn_idx == u16::MAX {
                    continue;
                }
                let Some(fentry) = ws_files.get(ws_fid as usize) else {
                    continue;
                };
                let file_path = self.world.str_at(fentry.path_off);
                let is_dirty = cursor.dirty_paths.contains(file_path)
                    || (Path::new(file_path)
                        .file_name()
                        .and_then(|s| s.to_str())
                        .is_some_and(|fnm| {
                            cursor
                                .dirty_crate_files
                                .contains(&(fentry.crate_id, fnm.to_owned()))
                        })
                        && fs::canonicalize(file_path)
                            .map(rsym_store::strip_windows_verbatim)
                            .ok()
                            .is_some_and(|c| {
                                cursor
                                    .dirty_paths
                                    .contains(&c.to_string_lossy().into_owned())
                            }));
                if is_dirty {
                    continue;
                }

                if cur_meta_ws_fid != Some(ws_fid) {
                    cur_local_fid = self.local_file_id_for_path(fentry.crate_id, file_path);
                    cur_file_active = meta.target_is_inactive_def
                        || self.is_ws_file_cfg_active(fentry.crate_id, cur_local_fid);
                    cur_file_aliases = if cur_file_active {
                        self.aliases_for_file(fentry.crate_id, cur_local_fid, meta)
                    } else {
                        Vec::new()
                    };
                    cur_meta_ws_fid = Some(ws_fid);
                    cur_file_local_adt_cache.clear();
                    file_loc_cache = EphemeralLineCache::new();
                    if t2_fns_since_reset >= 32 {
                        shared_t2_session = None;
                        shared_in_scope.clear();
                        t2_fns_since_reset = 0;
                    } else if shared_in_scope.len() >= 32 {
                        shared_in_scope.clear();
                    }
                    if qual_self_cache_crate != Some(fentry.crate_id) {
                        qual_self_cache.clear();
                        crate_import_aliases.clear();
                        type_alias_names_cache.clear();
                        if meta.is_inherent_assoc
                            && !meta.has_self
                            && let Some(sh) = self.cache.get_shard(fentry.crate_id)
                        {
                            let view = sh.view();
                            for imp in view.imports() {
                                if imp.alias_name != 0 {
                                    let al = strip_raw_ident(view.import_alias(imp));
                                    if !al.is_empty() && al != "_" {
                                        crate_import_aliases.insert(al.to_owned());
                                    }
                                }
                            }
                        }
                        qual_self_cache_crate = Some(fentry.crate_id);
                        shared_t2_session = None;
                        shared_in_scope.clear();
                        t2_fns_since_reset = 0;
                    }
                    cur_file_has_target_impl = if meta.is_inherent_assoc
                        && !meta.has_self
                        && meta.def_crate == Some(fentry.crate_id)
                        && !meta.qual.is_empty()
                    {
                        self.file_has_impl_for_target(
                            fentry.crate_id,
                            meta.def_crate,
                            cur_local_fid,
                            &meta.qual,
                            &mut type_alias_names_cache,
                        )
                    } else {
                        false
                    };
                }
                if !cur_file_active {
                    continue;
                }

                if fn_idx == u16::MAX {
                    cursor.scanned_item_files.insert(ws_fid);
                    // Reused-buffer single-read zero-RAM-bloat pre-filter for ALL broad item-level
                    // scans (`proc_macro_attr`, `proc_macro_derive`, `macro_rules!`, `mod`, private
                    // same-file macro blocks): avoids allocating `Arc<str>` or building `LineIndex`
                    // on hundreds of non-matching files, and reuses `read_buf` directly on hits!
                    if (meta.is_proc_macro_attr || meta.is_proc_macro_derive)
                        && fentry.byte_len > 1024 * 1024
                    {
                        cursor.incomplete_set.insert("oversized_body");
                        cursor.evidence.skipped_candidates += 1;
                        cursor.evidence.record_unverified(
                            file_path,
                            0,
                            0,
                            String::new(),
                            "oversized_body",
                        );
                        continue;
                    }
                    read_buf.clear();
                    if File::open(file_path)
                        .and_then(|mut f| f.read_to_end(&mut read_buf))
                        .is_err()
                    {
                        cursor.incomplete_set.insert("stale_source");
                        cursor.evidence.skipped_candidates += 1;
                        cursor.evidence.record_unverified(
                            file_path,
                            0,
                            0,
                            String::new(),
                            "unreadable_source",
                        );
                        continue;
                    }
                    let allow_super = cursor.module_super_files.contains(&ws_fid)
                        && (bytes_contain(&read_buf, b"super")
                            || bytes_contain(&read_buf, b"self::"));
                    let has_alias_b = cur_file_aliases
                        .iter()
                        .any(|a| bytes_contain(&read_buf, a.as_bytes()));
                    let has_primary = if meta.is_proc_macro_derive {
                        let has_derive = meta.proc_macro_derive_name.as_deref().is_some_and(|dn| {
                            bytes_contain(&read_buf, b"derive")
                                && bytes_contain(&read_buf, dn.as_bytes())
                        });
                        has_derive || bytes_contain(&read_buf, meta.ident.as_bytes())
                    } else if meta.is_proc_macro_attr {
                        if !bytes_contain(&read_buf, meta.ident.as_bytes()) {
                            false
                        } else if matches!(meta.ident.as_str(), "test" | "main") {
                            bytes_contain(&read_buf, suffix_c2.as_bytes())
                                || (bytes_contain(&read_buf, bare_attr_ident.as_bytes())
                                    && bytes_contain(&read_buf, b"use "))
                        } else {
                            bytes_contain(&read_buf, b"#[") || bytes_contain(&read_buf, b"use ")
                        }
                    } else if !bytes_contain(&read_buf, meta.ident.as_bytes()) {
                        false
                    } else if matches!(meta.kind, DefKind::MacroRules | DefKind::MacroDef) {
                        bytes_contain(&read_buf, bang_ident.as_bytes())
                            || bytes_contain(&read_buf, bang_ws_ident.as_bytes())
                            || bytes_contain(&read_buf, suffix_c2.as_bytes())
                            || (meta.def_ws_file == Some(ws_fid) && bytes_contain(&read_buf, b"!"))
                    } else if meta.kind == DefKind::Module {
                        bytes_contain(&read_buf, mod_prefix_c2.as_bytes())
                            || bytes_contain(&read_buf, suffix_c2.as_bytes())
                    } else {
                        true
                    };
                    if !has_primary && !has_alias_b && !allow_super {
                        continue;
                    }
                    let Ok(file_src) = std::str::from_utf8(&read_buf) else {
                        cursor.incomplete_set.insert("stale_source");
                        cursor.evidence.skipped_candidates += 1;
                        cursor.evidence.record_unverified(
                            file_path,
                            0,
                            0,
                            String::new(),
                            "invalid_utf8",
                        );
                        continue;
                    };
                    if meta.kind == DefKind::Module
                        && !target_is_sysroot_mod
                        && !has_alias_b
                        && !allow_super
                        && !module_src_has_non_sysroot_occ(file_src, &meta.ident)
                    {
                        continue;
                    }
                    // For inherent static associated items (`Type::new()`, `Type::CONST`), skip
                    // full-file `scan_item_level_refs_with_macro_flag` when EVERY item-level slice
                    // outside indexed `fn_spans` contains only known non-alias concrete qualifiers
                    // (e.g. `static SEQ: AtomicU64 = AtomicU64::new(0);` in 400 KiB test files!).
                    if meta.is_inherent_assoc
                        && !meta.has_self
                        && cur_file_aliases.is_empty()
                        && overlay.is_none()
                        && !meta.qual.is_empty()
                        && file_src.len() == fentry.byte_len as usize
                    {
                        let base = fentry.fn_base as usize;
                        let cnt = fentry.fn_count as usize;
                        let spans_slice =
                            fn_spans.get(base..base.saturating_add(cnt)).unwrap_or(&[]);
                        let mut item_plausible = false;
                        let mut spans_valid = spans_slice.len() == cnt;
                        let mut check_gap = |gap: &str| -> bool {
                            if !gap.contains(&meta.ident) {
                                return false;
                            }
                            let has_sp = body_has_spaced_colon2_ident(gap, &meta.ident);
                            // If `gap` has any item-level macro call (`!`), never skip when `meta.ident`
                            // appears as a bare (non-`::`, non-declaration, non-comment) identifier such as
                            // `top_level_handler_fn!(head, HEAD)` so `scan_item_level_refs_with_macro_flag`
                            // can honestly flag `macro_unexpanded` instead of silently missing it!
                            if gap.contains('!') {
                                let gb = gap.as_bytes();
                                let idb = meta.ident.as_bytes();
                                let is_id =
                                    |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b >= 0x80;
                                let mut p = 0usize;
                                while p + idb.len() <= gb.len() {
                                    let Some(rel) = gap[p..].find(&meta.ident) else {
                                        break;
                                    };
                                    let idx = p + rel;
                                    let end = idx + idb.len();
                                    p = end;
                                    if (idx > 0 && is_id(gb[idx - 1]))
                                        || (end < gb.len() && is_id(gb[end]))
                                    {
                                        continue;
                                    }
                                    let line_start = gap[..idx].rfind('\n').map_or(0, |n| n + 1);
                                    let before_line = gap[line_start..idx].trim_start();
                                    if before_line.starts_with("//") || before_line.starts_with('*')
                                    {
                                        continue;
                                    }
                                    let mut left = idx;
                                    while left > 0 && gb[left - 1].is_ascii_whitespace() {
                                        left -= 1;
                                    }
                                    // Qualified `::ident` is handled precisely by the loop below.
                                    if left >= 2 && gb[left - 2] == b':' && gb[left - 1] == b':' {
                                        continue;
                                    }
                                    // Declaration headers `fn new`, `const HEAD`, `type X`, etc.
                                    let mut kw_start = left;
                                    while kw_start > 0 && is_id(gb[kw_start - 1]) {
                                        kw_start -= 1;
                                    }
                                    let prev_kw = &gap[kw_start..left];
                                    if matches!(
                                        prev_kw,
                                        "fn" | "const"
                                            | "static"
                                            | "type"
                                            | "struct"
                                            | "enum"
                                            | "trait"
                                            | "mod"
                                            | "use"
                                    ) {
                                        continue;
                                    }
                                    return true;
                                }
                            }
                            if !gap.contains(&colon2_ident) && !has_sp {
                                return false;
                            }
                            if has_sp
                                || gap.contains("::r#")
                                || body_has_local_import_alias(gap)
                                || body_has_local_type_alias(gap)
                            {
                                return true;
                            }
                            let gb = gap.as_bytes();
                            let nb = colon2_ident.as_bytes();
                            let mut pos = 0usize;
                            while pos + nb.len() <= gb.len() {
                                let Some(rel) = gap[pos..].find(&colon2_ident) else {
                                    break;
                                };
                                let c2_pos = pos + rel;
                                let after_pos = c2_pos + nb.len();
                                pos = c2_pos + 2;
                                if let Some(&b) = gb.get(after_pos)
                                    && (b.is_ascii_alphanumeric() || b == b'_' || b >= 0x80)
                                {
                                    continue;
                                }
                                let Some(prev_ident) = extract_ident_before_colon2(gap, c2_pos)
                                else {
                                    return true;
                                };
                                if prev_ident == meta.qual
                                    || (prev_ident == "Self" && cur_file_has_target_impl)
                                    || crate_import_aliases.contains(prev_ident)
                                    || meta
                                        .aliases
                                        .iter()
                                        .any(|a| strip_raw_ident(&a.name) == prev_ident)
                                {
                                    return true;
                                }
                                if self.ident_may_alias_target_type(
                                    fentry.crate_id,
                                    meta.def_crate,
                                    prev_ident,
                                    &meta.qual,
                                    &mut type_alias_names_cache,
                                ) {
                                    let is_local_adt =
                                        if self.world.lookup_exact_symbol(prev_ident).is_empty() {
                                            *cur_file_local_adt_cache
                                                .entry(prev_ident.to_owned())
                                                .or_insert_with(|| {
                                                    src_declares_concrete_adt_not_alias(
                                                        file_src, prev_ident,
                                                    )
                                                })
                                        } else {
                                            false
                                        };
                                    if !is_local_adt {
                                        return true;
                                    }
                                }
                            }
                            false
                        };
                        if spans_valid {
                            let mut cur = 0usize;
                            for sp in spans_slice {
                                let s = sp.body_start as usize;
                                let e = s.saturating_add(sp.body_len as usize);
                                if e > file_src.len()
                                    || !file_src.is_char_boundary(s)
                                    || !file_src.is_char_boundary(e)
                                {
                                    spans_valid = false;
                                    break;
                                }
                                if s > cur && check_gap(&file_src[cur..s]) {
                                    item_plausible = true;
                                    break;
                                }
                                if e > cur {
                                    cur = e;
                                }
                            }
                            if spans_valid
                                && !item_plausible
                                && cur < file_src.len()
                                && check_gap(&file_src[cur..])
                            {
                                item_plausible = true;
                            }
                        }
                        if spans_valid && !item_plausible {
                            continue;
                        }
                    }
                    cursor.evidence.item_scopes_checked += 1;
                    let (matches, saw_unverified_macro) = scan_item_level_refs_with_macro_flag(
                        file_src,
                        meta,
                        &cur_file_aliases,
                        false,
                    );
                    if saw_unverified_macro {
                        cursor.incomplete_set.insert("macro_unexpanded");
                        cursor.evidence.record_unverified(
                            file_path,
                            0,
                            0,
                            String::new(),
                            "macro_unexpanded",
                        );
                    }
                    if self.emit_verified_item_matches(
                        Stage2Target {
                            meta,
                            target_id,
                            target_def: cursor.target_def.as_ref(),
                        },
                        (fentry.crate_id, cur_local_fid, file_path, file_src),
                        matches,
                        false,
                        overlay,
                        &mut Stage2CursorOut {
                            sink: &mut cursor.sink,
                            incomplete_set: &mut cursor.incomplete_set,
                            truncated: &mut cursor.truncated,
                            evidence: &mut cursor.evidence,
                        },
                    ) {
                        cursor.evidence.skipped_candidates +=
                            cursor.candidates.len().saturating_sub(cursor.next_idx);
                        return Some(true);
                    }
                    continue;
                }

                if fn_idx >= fentry.fn_count {
                    cursor.incomplete_set.insert("stale_source");
                    cursor.evidence.skipped_candidates += 1;
                    cursor.evidence.record_unverified(
                        file_path,
                        0,
                        0,
                        String::new(),
                        "stale_source",
                    );
                    continue;
                }
                let span_idx = fentry.fn_base as usize + fn_idx as usize;
                let Some(span) = fn_spans.get(span_idx) else {
                    cursor.incomplete_set.insert("stale_source");
                    cursor.evidence.skipped_candidates += 1;
                    cursor.evidence.record_unverified(
                        file_path,
                        0,
                        0,
                        String::new(),
                        "stale_source",
                    );
                    continue;
                };
                if span.body_len == 0 {
                    continue;
                }
                if span.body_len > 256 * 1024 {
                    cursor.incomplete_set.insert("oversized_body");
                    cursor.evidence.skipped_candidates += 1;
                    let (line, col) = if cursor.evidence.collect_sites {
                        file_loc_cache
                            .get_or_load(file_path)
                            .map(|(_, idx)| idx.line_col(span.body_start))
                            .unwrap_or((0, 0))
                    } else {
                        (0, 0)
                    };
                    let enc = if cursor.evidence.collect_sites {
                        self.lookup_enclosing_fn_name(fentry.crate_id, file_path, span.body_start)
                    } else {
                        String::new()
                    };
                    cursor
                        .evidence
                        .record_unverified(file_path, line, col, enc, "oversized_body");
                    continue;
                }

                if open_file_id != Some(ws_fid) {
                    open_file = File::open(file_path).ok();
                    if let Some(ref f) = open_file {
                        if let Ok(md) = f.metadata()
                            && fentry.byte_len > 0
                            && md.len() != fentry.byte_len as u64
                        {
                            cursor.incomplete_set.insert("stale_source");
                        }
                    } else {
                        cursor.incomplete_set.insert("unreadable_source");
                    }
                    open_file_id = Some(ws_fid);
                }
                let Some(ref f) = open_file else {
                    cursor.evidence.skipped_candidates += 1;
                    cursor.evidence.record_unverified(
                        file_path,
                        0,
                        0,
                        String::new(),
                        "unreadable_source",
                    );
                    continue;
                };

                read_buf.resize(span.body_len as usize, 0);
                if read_exact_at_file(f, &mut read_buf, span.body_start as u64).is_err() {
                    cursor.incomplete_set.insert("stale_source");
                    cursor.evidence.skipped_candidates += 1;
                    cursor.evidence.record_unverified(
                        file_path,
                        0,
                        0,
                        String::new(),
                        "stale_source",
                    );
                    continue;
                }
                let Ok(body_str) = std::str::from_utf8(&read_buf) else {
                    cursor.incomplete_set.insert("stale_source");
                    cursor.evidence.skipped_candidates += 1;
                    cursor.evidence.record_unverified(
                        file_path,
                        0,
                        0,
                        String::new(),
                        "invalid_utf8",
                    );
                    continue;
                };
                if !self.step_stage2_fn_body_prefilter(
                    &cursor.meta,
                    fentry,
                    file_path,
                    body_str,
                    overlay,
                    &mut Stage2FnPrefilterState {
                        cur_file_aliases: &cur_file_aliases,
                        cur_file_has_target_impl,
                        colon2_ident: &colon2_ident,
                        crate_import_aliases: &crate_import_aliases,
                        type_alias_names_cache: &mut type_alias_names_cache,
                        cur_file_local_adt_cache: &mut cur_file_local_adt_cache,
                        file_loc_cache: &mut file_loc_cache,
                        file_src_cell: &file_src_cell,
                    },
                ) {
                    continue;
                }

                cursor.fns_parsed += 1;
                let mut body_matches =
                    scan_fn_body_refs(body_str, span.body_start, meta, &cur_file_aliases);
                if meta.target_parent_is_variant {
                    body_matches.retain(|m| {
                        !(m.ctx == "field" && m.record_path.is_none() && !m.in_macro_tt)
                    });
                }
                if is_incoming {
                    // Fast pre-filter for incomingCalls BEFORE Tier 2 / full-file load:
                    // drop non-call contexts (`import`/`type`) and non-invoked paths directly on `body_str`.
                    body_matches.retain(|m| {
                        if matches!(m.ctx, "import" | "type") {
                            return false;
                        }
                        if m.ctx == "path" {
                            let rel = m.byte_off.saturating_sub(span.body_start) as usize;
                            let len = ident_len_at_nonempty(body_str, rel);
                            return is_path_invoked_as_call(body_str, rel, len);
                        }
                        true
                    });
                }
                if body_matches.is_empty() {
                    continue;
                }

                // 100%-sound zero-Tier-2 concrete receiver fast-classification for concrete
                // non-sysroot ADT fields & inherent methods: prune `Mismatched` hits and directly
                // confirm `Matched` hits (`can_fast_accept`) without `FileSkeletonParse` or Tier 2!
                let mut fast_matched_offsets: FxHashSet<u32> = FxHashSet::default();
                if let (Some(target_owner), Some(lfid)) = (fast_reject_owner, cur_local_fid)
                    && body_matches.iter().any(|m| {
                        !m.in_macro_tt
                            && (m.ctx == "method_call"
                                || (m.ctx == "field" && m.record_path.is_none()))
                    })
                {
                    if file_src_cell.get().is_none()
                        && let Some((s, _)) = file_loc_cache.get_or_load(file_path)
                    {
                        let _ = file_src_cell.set(Arc::clone(s));
                    }
                    let fsrc_opt = file_src_cell.get().map(|s| s.as_ref());
                    body_matches.retain(|m| {
                        if !m.in_macro_tt
                            && (m.ctx == "method_call"
                                || (m.ctx == "field" && m.record_path.is_none()))
                        {
                            match self.try_fast_check_dot_member(
                                FastDotMemberReq {
                                    crate_id: fentry.crate_id,
                                    file_id: lfid,
                                    body_str,
                                    body_start: span.body_start,
                                    m_byte_off: m.byte_off,
                                    file_src: fsrc_opt,
                                    target_owner,
                                    can_fast_accept,
                                    overlay,
                                },
                                &mut fast_reject_cache,
                            ) {
                                FastDotCheck::Matched => {
                                    fast_matched_offsets.insert(m.byte_off);
                                    true
                                }
                                FastDotCheck::Mismatched => {
                                    cursor.evidence.rejected_mismatches += 1;
                                    false
                                }
                                FastDotCheck::Unknown => true,
                            }
                        } else {
                            true
                        }
                    });
                    if body_matches.is_empty() {
                        continue;
                    }
                }

                // Tier 2 Receiver-Type Semantic Verification for method_call / dot-field hits!
                let t2_fn = if needs_receiver_check
                    && body_matches.iter().any(|m| {
                        (m.ctx == "method_call" || (m.ctx == "field" && m.record_path.is_none()))
                            && !fast_matched_offsets.contains(&m.byte_off)
                    }) {
                    if file_src_cell.get().is_none()
                        && let Some((s, _)) = file_loc_cache.get_or_load(file_path)
                    {
                        let _ = file_src_cell.set(Arc::clone(s));
                    }
                    if t2_fns_since_reset >= 32 {
                        shared_t2_session = None;
                        shared_in_scope.clear();
                        t2_fns_since_reset = 0;
                    }
                    t2_fns_since_reset += 1;
                    let sess = shared_t2_session
                        .get_or_insert_with(|| tier2::Tier2Session::new(&self.resolver, overlay));
                    if let (Some(fsrc_arc), Some(lfid)) = (file_src_cell.get(), cur_local_fid) {
                        let fsrc: &str = fsrc_arc;
                        let mut recv_min = u32::MAX;
                        let mut recv_max = 0u32;
                        for m in &body_matches {
                            if (m.ctx == "method_call"
                                || (m.ctx == "field" && m.record_path.is_none()))
                                && !fast_matched_offsets.contains(&m.byte_off)
                            {
                                recv_min = recv_min.min(m.byte_off);
                                recv_max = recv_max.max(m.byte_off);
                            }
                        }
                        let probe_off = if recv_min != u32::MAX {
                            recv_min
                        } else {
                            body_matches[0].byte_off
                        };
                        let target_min = probe_off;
                        let target_max = if recv_min != u32::MAX {
                            recv_max
                        } else {
                            probe_off
                        };
                        let need_method_hits = meta.kind != DefKind::Field;
                        let target_method_name = (meta.kind == DefKind::Fn
                            && cur_file_aliases.is_empty())
                        .then_some(meta.ident.as_str());
                        self.scope_context_at(fentry.crate_id, lfid, probe_off, overlay)
                            .and_then(|(mod_id, inline_p, enc)| {
                                let scope_slot = shared_in_scope
                                    .entry((fentry.crate_id, mod_id, inline_p.clone()))
                                    .or_insert(None);
                                let t2_scope = tier2::Tier2Scope {
                                    crate_id: fentry.crate_id,
                                    from_mod: mod_id,
                                    inline_path: &inline_p,
                                    enclosing_item: enc,
                                    src: fsrc,
                                };
                                let has_more_in_file =
                                    cursor.candidates.get(cursor.next_idx).is_some_and(
                                        |&(nf, nfi)| nf == run_ws_fid && nfi < fentry.fn_count,
                                    );
                                let use_batched =
                                    batch_tree.is_some() || file_skel.is_some() || has_more_in_file;
                                if use_batched {
                                    let covered = batch_tree.as_ref().is_some_and(|(_, spans)| {
                                        spans
                                            .iter()
                                            .any(|&(bs, be)| probe_off >= bs && probe_off <= be)
                                    });
                                    if !covered {
                                        let edition = Edition::from_number(
                                            self.resolver.crate_edition(fentry.crate_id),
                                        );
                                        let skel = file_skel.get_or_insert_with(|| {
                                            FileSkeletonParse::parse(fsrc, edition)
                                        });
                                        let find_span_idx = |off: u32| -> Option<usize> {
                                            let idx = skel
                                                .fn_body_spans
                                                .partition_point(|&(bs, _)| bs <= off)
                                                .checked_sub(1)?;
                                            let (bs, be) = skel.fn_body_spans[idx];
                                            (off >= bs && off <= be).then_some(idx)
                                        };
                                        if let Some(cur_idx) = find_span_idx(probe_off) {
                                            let mut indices = Vec::with_capacity(16);
                                            let mut spans = Vec::with_capacity(16);
                                            indices.push(cur_idx);
                                            spans.push(skel.fn_body_spans[cur_idx]);
                                            let mut extra_bytes = 0usize;
                                            for &(nf, nfi) in &cursor.candidates[cursor.next_idx..]
                                            {
                                                if nf != run_ws_fid || indices.len() >= 16 {
                                                    break;
                                                }
                                                if nfi >= fentry.fn_count {
                                                    continue;
                                                }
                                                let Some(nspan) = fn_spans
                                                    .get(fentry.fn_base as usize + nfi as usize)
                                                else {
                                                    continue;
                                                };
                                                if nspan.body_len == 0
                                                    || nspan.body_len > 64 * 1024
                                                    || extra_bytes + nspan.body_len as usize
                                                        > 64 * 1024
                                                {
                                                    continue;
                                                }
                                                if let Some(nidx) = find_span_idx(nspan.body_start)
                                                    && !indices.contains(&nidx)
                                                {
                                                    indices.push(nidx);
                                                    spans.push(skel.fn_body_spans[nidx]);
                                                    extra_bytes += nspan.body_len as usize;
                                                }
                                            }
                                            indices.sort_unstable();
                                            let tree =
                                                skel.build_tree_for_body_indices(fsrc, &indices);
                                            batch_tree = Some((tree, spans));
                                        } else {
                                            batch_tree = None;
                                        }
                                    }
                                    if let Some((ref tree, ref spans)) = batch_tree
                                        && spans
                                            .iter()
                                            .any(|&(bs, be)| probe_off >= bs && probe_off <= be)
                                    {
                                        return tier2::analyze_fn_in_tree_with_session_opts(
                                            tree,
                                            sess,
                                            scope_slot,
                                            t2_scope,
                                            probe_off,
                                            (target_min, target_max),
                                            need_method_hits,
                                            target_method_name,
                                        );
                                    }
                                }
                                tier2::analyze_fn_for_ref_targets_with_session(
                                    sess,
                                    scope_slot,
                                    lfid,
                                    t2_scope,
                                    probe_off,
                                    (target_min, target_max),
                                    need_method_hits,
                                    target_method_name,
                                )
                            })
                    } else {
                        None
                    }
                } else {
                    None
                };

                if self.step_stage2_fn_body_verify_matches(
                    Stage2Target {
                        meta,
                        target_id,
                        target_def: cursor.target_def.as_ref(),
                    },
                    Stage2FnVerifyCtx {
                        fentry,
                        file_path,
                        cur_local_fid,
                        cur_file_aliases: &cur_file_aliases,
                        span,
                        body_str,
                        body_matches: &body_matches,
                        fast_matched_offsets: &fast_matched_offsets,
                        t2_fn: t2_fn.as_ref(),
                        is_incoming,
                        needs_receiver_check,
                        overlay,
                    },
                    &mut Stage2FnVerifyState {
                        file_loc_cache: &mut file_loc_cache,
                        qual_self_cache: &mut qual_self_cache,
                        type_alias_names_cache: &mut type_alias_names_cache,
                        shared_t2_session: &mut shared_t2_session,
                        shared_in_scope: &mut shared_in_scope,
                    },
                    &mut Stage2CursorOut {
                        sink: &mut cursor.sink,
                        incomplete_set: &mut cursor.incomplete_set,
                        truncated: &mut cursor.truncated,
                        evidence: &mut cursor.evidence,
                    },
                ) {
                    cursor.evidence.skipped_candidates +=
                        cursor.candidates.len().saturating_sub(cursor.next_idx);
                    return Some(true);
                }
            }
        }
        None
    }

    fn step_stage2_fn_body_prefilter(
        &self,
        meta: &RefMeta,
        fentry: &rsym_store::WsFileEntry,
        file_path: &str,
        body_str: &str,
        overlay: Option<&DirtyOverlay>,
        st: &mut Stage2FnPrefilterState<'_>,
    ) -> bool {
        let cur_file_aliases = st.cur_file_aliases;
        let cur_file_has_target_impl = st.cur_file_has_target_impl;
        let colon2_ident = st.colon2_ident;
        let crate_import_aliases = st.crate_import_aliases;
        let type_alias_names_cache = &mut *st.type_alias_names_cache;
        let cur_file_local_adt_cache = &mut *st.cur_file_local_adt_cache;
        let file_loc_cache = &mut *st.file_loc_cache;
        let file_src_cell = st.file_src_cell;

        // Skip bodies where a `Field`/`Const`/`Static`/`Variant` ident only appears as a
        // macro invocation (`ident!(...)`) pulled in via `CTX_MACRO` for `!=` recovery.
        if matches!(
            meta.kind,
            DefKind::Field | DefKind::Const | DefKind::Static | DefKind::Variant
        ) && cur_file_aliases.is_empty()
            && !body_has_non_macro_call_ident(body_str, &meta.ident)
        {
            return false;
        }
        // Enum struct-variant fields (`Enum::Variant { field }`) can only appear inside
        // braced literals/patterns (`{ ... }`) or macros, never solely as dot-field accesses (`x.field`).
        if meta.target_parent_is_variant
            && cur_file_aliases.is_empty()
            && !body_has_non_dot_ident(body_str, &meta.ident)
        {
            return false;
        }
        // Inherent associated items without `self` (`Type::new()`, `Self::CONST`) must be
        // path-qualified with `::` — skip lexing bodies lacking `::ident`, and when every
        // `Qual::ident` in the body has a known non-alias concrete qualifier (`Arc::new`,
        // `Vec::new`, `Vec::<u8>::new`, `Mutex::new`) that cannot alias `meta.qual`, skip
        // parsing in O(1)!
        if meta.is_inherent_assoc && !meta.has_self && cur_file_aliases.is_empty() {
            let has_spaced_c2 = body_has_spaced_colon2_ident(body_str, &meta.ident);
            if !body_str.contains(colon2_ident) && !has_spaced_c2 {
                return false;
            }
            let mut body_lex_slot: Option<LexedStr<'_>> = None;
            let has_body_import_alias =
                body_has_local_import_alias_with_lex(body_str, &mut body_lex_slot);
            if overlay.is_none()
                && !meta.qual.is_empty()
                && !has_body_import_alias
                && !body_has_local_type_alias_with_lex(body_str, &mut body_lex_slot)
            {
                let mut prev_ident_plausible = |prev_ident: &str| -> bool {
                    if prev_ident == meta.qual
                        || (prev_ident == "Self" && cur_file_has_target_impl)
                        || crate_import_aliases.contains(prev_ident)
                        || meta
                            .aliases
                            .iter()
                            .any(|a| strip_raw_ident(&a.name) == prev_ident)
                    {
                        return true;
                    }
                    if self.ident_may_alias_target_type(
                        fentry.crate_id,
                        meta.def_crate,
                        prev_ident,
                        &meta.qual,
                        type_alias_names_cache,
                    ) {
                        // Unattached integration-test structs (`struct TempWs`, `struct TempDir`)
                        // are absent from the world FST (`syms.is_empty()`): check lazily once per
                        // file whether `file_src` declares `struct/enum prev_ident` with no
                        // `type prev_ident` / `as prev_ident` alias!
                        let is_file_local_concrete_adt =
                            if self.world.lookup_exact_symbol(prev_ident).is_empty() {
                                *cur_file_local_adt_cache
                                    .entry(prev_ident.to_owned())
                                    .or_insert_with(|| {
                                        if file_src_cell.get().is_none()
                                            && let Some((s, _)) =
                                                file_loc_cache.get_or_load(file_path)
                                        {
                                            let _ = file_src_cell.set(Arc::clone(s));
                                        }
                                        file_src_cell.get().is_some_and(|fs| {
                                            src_declares_concrete_adt_not_alias(fs, prev_ident)
                                        })
                                    })
                            } else {
                                false
                            };
                        return !is_file_local_concrete_adt;
                    }
                    false
                };

                let has_raw_c2 = body_str.contains("::r#");
                let mut any_plausible = has_spaced_c2 || has_raw_c2;
                if !any_plausible {
                    let bytes = body_str.as_bytes();
                    let needle = colon2_ident.as_bytes();
                    let mut pos = 0usize;
                    while pos + needle.len() <= bytes.len() {
                        let Some(rel) = body_str[pos..].find(colon2_ident) else {
                            break;
                        };
                        let c2_pos = pos + rel;
                        let after_pos = c2_pos + needle.len();
                        pos = c2_pos + 2;
                        // Ensure whole-identifier right boundary (skip `::new_foo` for `new`).
                        if let Some(&b) = bytes.get(after_pos)
                            && (b.is_ascii_alphanumeric() || b == b'_' || b >= 0x80)
                        {
                            continue;
                        }
                        let Some(prev_ident) = extract_ident_before_colon2(body_str, c2_pos) else {
                            any_plausible = true;
                            break;
                        };
                        if prev_ident_plausible(prev_ident) {
                            any_plausible = true;
                            break;
                        }
                    }
                }
                // If the byte-level scan tripped ONLY because of `::ident` / `::r#` inside
                // string literals or comments (e.g. embedded Rust test fixtures `r#"... User::new() ..."#`),
                // verify lexically with `LexedStr` before paying for full body parsing.
                if any_plausible
                    && (has_spaced_c2
                        || has_raw_c2
                        || body_str.contains('"')
                        || body_str.contains("//")
                        || body_str.contains("/*"))
                {
                    let lexed = body_lex_slot
                        .get_or_insert_with(|| LexedStr::new(Edition::Edition2021, body_str));
                    let toks: Vec<usize> = (0..lexed.len())
                        .filter(|&idx| {
                            !matches!(
                                lexed.kind(idx),
                                SyntaxKind::WHITESPACE | SyntaxKind::COMMENT
                            )
                        })
                        .collect();
                    any_plausible = false;
                    let mut ti = 0usize;
                    while ti < toks.len() {
                        let k = lexed.kind(toks[ti]);
                        let (c2_start, ident_ti) = if k == SyntaxKind::COLON2 && ti + 1 < toks.len()
                        {
                            (ti, ti + 1)
                        } else if k == SyntaxKind::COLON
                            && ti + 2 < toks.len()
                            && lexed.kind(toks[ti + 1]) == SyntaxKind::COLON
                            && lexed.text_range(toks[ti]).end
                                == lexed.text_range(toks[ti + 1]).start
                        {
                            (ti, ti + 2)
                        } else {
                            ti += 1;
                            continue;
                        };
                        let ik = lexed.kind(toks[ident_ti]);
                        if ik != SyntaxKind::IDENT
                            || strip_raw_ident(lexed.text(toks[ident_ti])) != meta.ident
                        {
                            ti += 1;
                            continue;
                        }
                        // Find the qualifier token immediately before `::ident`, stepping
                        // cleanly over turbofish `Ident::<...>::ident`.
                        if c2_start == 0 {
                            any_plausible = true;
                            break;
                        }
                        let mut qti = c2_start - 1;
                        if lexed.kind(toks[qti]) == SyntaxKind::R_ANGLE {
                            let mut depth = 1i32;
                            while qti > 0 && depth > 0 {
                                qti -= 1;
                                match lexed.kind(toks[qti]) {
                                    SyntaxKind::R_ANGLE => {
                                        // Skip `->` / `=>` arrows inside `<fn() -> T>`.
                                        let is_arrow = qti > 0
                                            && matches!(
                                                lexed.kind(toks[qti - 1]),
                                                SyntaxKind::MINUS | SyntaxKind::EQ
                                            )
                                            && lexed.text_range(toks[qti - 1]).end
                                                == lexed.text_range(toks[qti]).start;
                                        if !is_arrow {
                                            depth += 1;
                                        }
                                    }
                                    SyntaxKind::L_ANGLE => depth -= 1,
                                    _ => {}
                                }
                            }
                            if depth != 0 {
                                any_plausible = true;
                                break;
                            }
                            // Turbofish requires `::` immediately before `<`; otherwise `<T>::ident` UFCS.
                            let turbo_prev =
                                if qti >= 2 && lexed.kind(toks[qti - 1]) == SyntaxKind::COLON2 {
                                    Some(qti - 2)
                                } else if qti >= 3
                                    && lexed.kind(toks[qti - 1]) == SyntaxKind::COLON
                                    && lexed.kind(toks[qti - 2]) == SyntaxKind::COLON
                                    && lexed.text_range(toks[qti - 2]).end
                                        == lexed.text_range(toks[qti - 1]).start
                                {
                                    Some(qti - 3)
                                } else {
                                    None
                                };
                            let Some(tp) = turbo_prev else {
                                any_plausible = true;
                                break;
                            };
                            qti = tp;
                        }
                        // Macro metavar `$ty::ident` is conservatively plausible.
                        if qti > 0 && lexed.kind(toks[qti - 1]) == SyntaxKind::DOLLAR {
                            any_plausible = true;
                            break;
                        }
                        let qk = lexed.kind(toks[qti]);
                        let prev_ident = if qk == SyntaxKind::SELF_TYPE_KW {
                            "Self"
                        } else if qk == SyntaxKind::IDENT {
                            strip_raw_ident(lexed.text(toks[qti]))
                        } else {
                            any_plausible = true;
                            break;
                        };
                        if prev_ident_plausible(prev_ident) {
                            any_plausible = true;
                            break;
                        }
                        ti = ident_ti + 1;
                    }
                }
                if !any_plausible {
                    return false;
                }
            }
        }
        true
    }

    fn step_stage2_fn_body_verify_matches<'r>(
        &'r self,
        target: Stage2Target<'_>,
        fctx: Stage2FnVerifyCtx<'_, 'r>,
        st: &mut Stage2FnVerifyState<'_, 'r>,
        out: &mut Stage2CursorOut<'_>,
    ) -> bool {
        let Stage2FnVerifyCtx {
            fentry,
            file_path,
            cur_local_fid,
            cur_file_aliases,
            span,
            body_str,
            body_matches,
            fast_matched_offsets,
            t2_fn,
            is_incoming,
            needs_receiver_check,
            overlay,
        } = fctx;
        let file_loc_cache = &mut *st.file_loc_cache;
        let qual_self_cache = &mut *st.qual_self_cache;
        let type_alias_names_cache = &mut *st.type_alias_names_cache;
        let shared_t2_session = &mut *st.shared_t2_session;
        let shared_in_scope = &mut *st.shared_in_scope;
        let Stage2Target {
            meta,
            target_id,
            target_def,
        } = target;

        // Build ONE ephemeral single-fn SyntaxTree LAZILY only if zero-parse collision check
        // cannot decide a hit (aliases, nested `use { ... }`, or unqualified value-ns locals).
        let mut fn_verify_ctx: Option<Option<(Arc<str>, SyntaxTree)>> = None;

        let mut enclosing_fn_cache: Option<String> = None;
        let mut macro_local_ty_cache: FxHashMap<String, Option<TypeExpr>> = FxHashMap::default();
        let mut fn_scope_ctx_cache: Option<Option<ScopeCtxEntry>> = None;
        let mut body_has_local_alias_cache: Option<bool> = None;

        for m in body_matches {
            if is_same_as_def(target_def, file_path, m.byte_off, None) {
                continue;
            }
            if needs_stage2_path_verify(m, meta)
                && let Some(tid) = target_id
                && let Some(lfid) = cur_local_fid
            {
                let fast = self.verify_stage2_collision_fast(
                    VerifySite {
                        crate_id: fentry.crate_id,
                        file_id: lfid,
                        src: body_str,
                        byte_off: m.byte_off,
                        overlay,
                    },
                    m.byte_off.saturating_sub(span.body_start) as usize,
                    m,
                    VerifyTarget {
                        meta,
                        target_id: tid,
                    },
                    true,
                );
                let keep = match fast {
                    Some(ok) => ok,
                    None => {
                        let ctx_opt = fn_verify_ctx.get_or_insert_with(|| {
                            let fsrc = file_loc_cache
                                .get_or_load(file_path)
                                .map(|(s, _)| Arc::clone(s))?;
                            let v_min = body_matches
                                .iter()
                                .filter(|bm| needs_stage2_path_verify(bm, meta))
                                .map(|bm| bm.byte_off)
                                .min()
                                .unwrap_or(span.body_start);
                            let v_max = body_matches
                                .iter()
                                .filter(|bm| needs_stage2_path_verify(bm, meta))
                                .map(|bm| bm.byte_off)
                                .max()
                                .unwrap_or(v_min);
                            let tree = self.resolver.build_syntax_tree_for_range(
                                fentry.crate_id,
                                lfid,
                                &fsrc,
                                v_min,
                                v_max,
                                4,
                                false,
                                overlay,
                            );
                            Some((fsrc, tree))
                        });
                        if let Some((ref fsrc, ref tree)) = *ctx_opt {
                            self.verify_stage2_path_hit_in_tree(
                                tree,
                                VerifySite {
                                    crate_id: fentry.crate_id,
                                    file_id: lfid,
                                    src: fsrc,
                                    byte_off: m.byte_off,
                                    overlay,
                                },
                                VerifyTarget {
                                    meta,
                                    target_id: tid,
                                },
                                (true, m.is_alias),
                            )
                        } else {
                            true
                        }
                    }
                };
                if !keep {
                    out.evidence.rejected_mismatches += 1;
                    continue;
                }
            }
            if (meta.is_inherent_assoc || meta.is_trait_method)
                && matches!(m.ctx, "path" | "type")
                && let Some(tid) = target_id
            {
                let ok = if m.in_assoc_type_binding {
                    self.verify_stage2_assoc_binding_hit(
                        (fentry.crate_id, file_path, m.byte_off),
                        VerifyTarget {
                            meta,
                            target_id: tid,
                        },
                        overlay,
                        &mut *file_loc_cache,
                    )
                } else {
                    // Zero-file-load fast-path on `body_str` for inherent `OtherType::new()` calls
                    // so common constructors (`new`/`default`/`from`) never load full files on misses!
                    let rel = m.byte_off.saturating_sub(span.body_start) as usize;
                    let fast_inherent = if meta.is_inherent_assoc
                        && let Some(lfid) = cur_local_fid
                        && let Some(qual) = extract_qualifier_before(body_str, rel)
                    {
                        if !qual.ufcs_proj_tail.is_empty() || qual.ufcs_self_raw.is_some() {
                            None
                        } else if qual.ufcs_trait.is_some() {
                            Some(false)
                        } else if let Some((segs, is_global)) = qual.path
                            && !(segs.len() == 1 && !is_global && segs[0] == "Self")
                        {
                            // Sound O(1) FST reject for known concrete non-alias qualifiers
                            // (`Arc::new`, `Vec::new`, `Mutex::new`, `String::new`, ...) that
                            // differ from `meta.qual` and have ZERO `TypeAlias` defs in `world`.
                            let fst_non_alias_reject = if !meta.qual.is_empty()
                                && overlay.is_none()
                                && let Some(&raw_last) = segs.last()
                            {
                                let last_seg = strip_raw_ident(raw_last);
                                if last_seg != meta.qual
                                    && last_seg != "Self"
                                    && !cur_file_aliases
                                        .iter()
                                        .any(|a| strip_raw_ident(a) == last_seg)
                                    && !meta
                                        .aliases
                                        .iter()
                                        .any(|a| strip_raw_ident(&a.name) == last_seg)
                                    && !body_has_local_type_alias(body_str)
                                    && !body_has_local_import_alias(body_str)
                                {
                                    !self.ident_may_alias_target_type(
                                        fentry.crate_id,
                                        meta.def_crate,
                                        last_seg,
                                        &meta.qual,
                                        type_alias_names_cache,
                                    )
                                } else {
                                    false
                                }
                            } else {
                                false
                            };
                            if fst_non_alias_reject {
                                Some(false)
                            } else {
                                let scope_opt = fn_scope_ctx_cache.get_or_insert_with(|| {
                                    self.scope_context_at(
                                        fentry.crate_id,
                                        lfid,
                                        span.body_start,
                                        overlay,
                                    )
                                });
                                let body_has_local_alias = *body_has_local_alias_cache
                                    .get_or_insert_with(|| {
                                        body_has_local_import_alias(body_str)
                                            || body_has_local_type_alias(body_str)
                                    });
                                if !body_has_local_alias
                                    && let Some((from_mod, ref inline_path, _)) = *scope_opt
                                {
                                    let cache_key = (
                                        fentry.crate_id,
                                        from_mod,
                                        inline_path.clone(),
                                        segs.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>(),
                                        is_global,
                                    );
                                    if let Some(&cached) = qual_self_cache.get(&cache_key) {
                                        Some(cached)
                                    } else {
                                        let matched = self.qualifier_matches_self_type(
                                            VerifySite {
                                                crate_id: fentry.crate_id,
                                                file_id: lfid,
                                                src: body_str,
                                                byte_off: m.byte_off,
                                                overlay,
                                            },
                                            (&segs, is_global),
                                            (meta.target_self_type_def, &meta.qual, tid.crate_id),
                                        );
                                        qual_self_cache.insert(cache_key, matched);
                                        Some(matched)
                                    }
                                } else {
                                    Some(self.qualifier_matches_self_type(
                                        VerifySite {
                                            crate_id: fentry.crate_id,
                                            file_id: lfid,
                                            src: body_str,
                                            byte_off: m.byte_off,
                                            overlay,
                                        },
                                        (&segs, is_global),
                                        (meta.target_self_type_def, &meta.qual, tid.crate_id),
                                    ))
                                }
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    fast_inherent.unwrap_or_else(|| {
                        self.verify_stage2_assoc_path_hit(
                            (fentry.crate_id, file_path, m.byte_off),
                            VerifyTarget {
                                meta,
                                target_id: tid,
                            },
                            overlay,
                            file_loc_cache,
                        )
                    })
                };
                if !ok {
                    if out.evidence.collect_sites
                        && !m.in_assoc_type_binding
                        && meta.is_inherent_assoc
                        && matches!(
                            self.verify_stage2_assoc_path_hit_verdict(
                                (fentry.crate_id, file_path, m.byte_off),
                                VerifyTarget {
                                    meta,
                                    target_id: tid,
                                },
                                overlay,
                                file_loc_cache,
                            ),
                            ReceiverVerify::Unresolved
                        )
                    {
                        out.incomplete_set.insert("path_type_unresolved");
                        let enc = enclosing_fn_cache
                            .get_or_insert_with(|| {
                                self.lookup_enclosing_fn_name(
                                    fentry.crate_id,
                                    file_path,
                                    span.body_start,
                                )
                            })
                            .clone();
                        let (l, c) = file_loc_cache
                            .get_or_load(file_path)
                            .map_or((0, 0), |(_, idx)| idx.line_col(m.byte_off));
                        out.evidence.record_unverified(
                            file_path,
                            l,
                            c,
                            enc,
                            "path_type_unresolved",
                        );
                        continue;
                    }
                    out.evidence.rejected_mismatches += 1;
                    continue;
                }
            }
            if meta.kind == DefKind::Field
                && m.ctx == "field"
                && let Some((rp_start, rp_end)) = m.record_path
            {
                match self.verify_stage2_record_field_hit(
                    (fentry.crate_id, file_path, m.byte_off),
                    (rp_start, rp_end),
                    meta,
                    overlay,
                    file_loc_cache,
                ) {
                    ReceiverVerify::Matched => {}
                    ReceiverVerify::Mismatched => {
                        out.evidence.rejected_mismatches += 1;
                        continue;
                    }
                    ReceiverVerify::Unresolved => {
                        out.incomplete_set.insert("path_type_unresolved");
                        let (line, col, enc) = if out.evidence.collect_sites {
                            let enc = enclosing_fn_cache
                                .get_or_insert_with(|| {
                                    self.lookup_enclosing_fn_name(
                                        fentry.crate_id,
                                        file_path,
                                        span.body_start,
                                    )
                                })
                                .clone();
                            let (l, c) = file_loc_cache
                                .get_or_load(file_path)
                                .map_or((0, 0), |(_, idx)| idx.line_col(m.byte_off));
                            (l, c, enc)
                        } else {
                            (0, 0, String::new())
                        };
                        out.evidence.record_unverified(
                            file_path,
                            line,
                            col,
                            enc,
                            "path_type_unresolved",
                        );
                        continue;
                    }
                }
            }
            if m.in_macro_tt && matches!(m.ctx, "method_call" | "field") {
                let t2_verdict = t2_fn.map_or(ReceiverVerify::Unresolved, |t2| {
                    self.verify_stage2_hit_receiver(t2, m.byte_off, m.ctx, meta, target_id, overlay)
                });
                match t2_verdict {
                    ReceiverVerify::Matched => {}
                    ReceiverVerify::Mismatched => {
                        out.evidence.rejected_mismatches += 1;
                        continue;
                    }
                    ReceiverVerify::Unresolved => {
                        if let Some(lfid) = cur_local_fid {
                            let full_src = file_loc_cache
                                .get_or_load(file_path)
                                .map(|(s, _)| Arc::clone(s));
                            let rel = m.byte_off.saturating_sub(span.body_start) as usize;
                            match self.verify_macro_tt_dot_or_record_hit(
                                MacroTtVerifyReq {
                                    crate_id: fentry.crate_id,
                                    file_id: lfid,
                                    slice_src: body_str,
                                    rel_byte_off: rel,
                                    full_src: full_src.as_deref(),
                                    abs_byte_off: m.byte_off,
                                    fn_body_start: Some(span.body_start),
                                    ctx: m.ctx,
                                    meta,
                                    target_id,
                                    overlay,
                                },
                                &mut macro_local_ty_cache,
                                Some(shared_t2_session),
                                Some(shared_in_scope),
                            ) {
                                ReceiverVerify::Matched => {}
                                ReceiverVerify::Mismatched => {
                                    out.evidence.rejected_mismatches += 1;
                                    continue;
                                }
                                ReceiverVerify::Unresolved => {
                                    out.incomplete_set.insert("macro_unexpanded");
                                    let (line, col, enc) = if out.evidence.collect_sites {
                                        let enc = enclosing_fn_cache
                                            .get_or_insert_with(|| {
                                                self.lookup_enclosing_fn_name(
                                                    fentry.crate_id,
                                                    file_path,
                                                    span.body_start,
                                                )
                                            })
                                            .clone();
                                        let (l, c) = file_loc_cache
                                            .get_or_load(file_path)
                                            .map(|(_, idx)| idx.line_col(m.byte_off))
                                            .unwrap_or((0, 0));
                                        (l, c, enc)
                                    } else {
                                        (0, 0, String::new())
                                    };
                                    out.evidence.record_unverified(
                                        file_path,
                                        line,
                                        col,
                                        enc,
                                        "macro_unexpanded",
                                    );
                                    continue;
                                }
                            }
                        } else {
                            out.incomplete_set.insert("macro_unexpanded");
                            let (line, col, enc) = if out.evidence.collect_sites {
                                let enc = enclosing_fn_cache
                                    .get_or_insert_with(|| {
                                        self.lookup_enclosing_fn_name(
                                            fentry.crate_id,
                                            file_path,
                                            span.body_start,
                                        )
                                    })
                                    .clone();
                                let (l, c) = file_loc_cache
                                    .get_or_load(file_path)
                                    .map_or((0, 0), |(_, idx)| idx.line_col(m.byte_off));
                                (l, c, enc)
                            } else {
                                (0, 0, String::new())
                            };
                            out.evidence.record_unverified(
                                file_path,
                                line,
                                col,
                                enc,
                                "macro_unexpanded",
                            );
                            continue;
                        }
                    }
                }
            } else if needs_receiver_check
                && (m.ctx == "method_call" || (m.ctx == "field" && m.record_path.is_none()))
            {
                if fast_matched_offsets.contains(&m.byte_off) {
                    // 100%-sound concrete fast-accept (zero Tier 2 / zero FileSkeletonParse).
                } else if let Some(t2) = t2_fn {
                    match self
                        .verify_stage2_hit_receiver(t2, m.byte_off, m.ctx, meta, target_id, overlay)
                    {
                        ReceiverVerify::Matched => {}
                        ReceiverVerify::Mismatched => {
                            out.evidence.rejected_mismatches += 1;
                            continue;
                        }
                        ReceiverVerify::Unresolved => {
                            out.incomplete_set.insert("receiver_type_unresolved");
                            let (line, col, enc) = if out.evidence.collect_sites {
                                let enc = enclosing_fn_cache
                                    .get_or_insert_with(|| {
                                        self.lookup_enclosing_fn_name(
                                            fentry.crate_id,
                                            file_path,
                                            span.body_start,
                                        )
                                    })
                                    .clone();
                                let (l, c) = file_loc_cache
                                    .get_or_load(file_path)
                                    .map(|(_, idx)| idx.line_col(m.byte_off))
                                    .unwrap_or((0, 0));
                                (l, c, enc)
                            } else {
                                (0, 0, String::new())
                            };
                            out.evidence.record_unverified(
                                file_path,
                                line,
                                col,
                                enc,
                                "receiver_type_unresolved",
                            );
                            continue;
                        }
                    }
                } else {
                    out.incomplete_set.insert("receiver_type_unresolved");
                    let (line, col, enc) = if out.evidence.collect_sites {
                        let enc = enclosing_fn_cache
                            .get_or_insert_with(|| {
                                self.lookup_enclosing_fn_name(
                                    fentry.crate_id,
                                    file_path,
                                    span.body_start,
                                )
                            })
                            .clone();
                        let (l, c) = file_loc_cache
                            .get_or_load(file_path)
                            .map(|(_, idx)| idx.line_col(m.byte_off))
                            .unwrap_or((0, 0));
                        (l, c, enc)
                    } else {
                        (0, 0, String::new())
                    };
                    out.evidence.record_unverified(
                        file_path,
                        line,
                        col,
                        enc,
                        "receiver_type_unresolved",
                    );
                    continue;
                }
            }
            // Verify incoming calls & unqualified Fn path hits against inactive `#[cfg]`,
            // non-eval/unknown macros (`stringify!`, `discard!`), and local fn-ptr/closure shadowing!
            // Fast-path skips full-file loads & SyntaxTree parsing on >95% of clean calls.
            if (is_incoming
                || (meta.kind == DefKind::Fn
                    && m.ctx == "path"
                    && !meta.is_inherent_assoc
                    && !meta.is_trait_method))
                && let Some(lfid) = cur_local_fid
            {
                let rel = m.byte_off.saturating_sub(span.body_start) as usize;
                let len = ident_len_at_nonempty(body_str, rel);
                if is_incoming && m.ctx == "path" && !is_path_invoked_as_call(body_str, rel, len) {
                    continue;
                }
                let qualified_prefix = body_str
                    .get(..rel)
                    .is_some_and(|pre| prev_non_trivia_ends_with(pre, "::"));
                let matched_name = body_str.get(rel..rel + len).unwrap_or(meta.ident.as_str());
                let may_shadow = !qualified_prefix
                    && m.ctx == "path"
                    && (body_str
                        .get(..rel)
                        .is_some_and(|pre| pre.contains(matched_name))
                        || (body_str.contains("fn ")
                            && body_str
                                .get(rel + len..)
                                .is_some_and(|post| post.contains(matched_name)))
                        || self.enclosing_fn_sig_params_contain(
                            fentry.crate_id,
                            lfid,
                            span.body_start,
                            matched_name,
                        ));
                let need_ast_verify = if is_incoming {
                    m.ctx == "macro" || may_shadow || body_needs_incoming_ast_verify(body_str, rel)
                } else {
                    may_shadow
                };
                if need_ast_verify {
                    let ctx_opt = fn_verify_ctx.get_or_insert_with(|| {
                        let fsrc = file_loc_cache
                            .get_or_load(file_path)
                            .map(|(s, _)| Arc::clone(s))?;
                        let v_min = body_matches
                            .iter()
                            .map(|bm| bm.byte_off)
                            .min()
                            .unwrap_or(span.body_start);
                        let v_max = body_matches
                            .iter()
                            .map(|bm| bm.byte_off)
                            .max()
                            .unwrap_or(v_min);
                        let tree = self.resolver.build_syntax_tree_for_range(
                            fentry.crate_id,
                            lfid,
                            &fsrc,
                            v_min,
                            v_max,
                            4,
                            false,
                            overlay,
                        );
                        Some((fsrc, tree))
                    });
                    if let Some((ref fsrc, ref tree)) = *ctx_opt {
                        if !qualified_prefix
                            && m.ctx == "path"
                            && resolve_local_in_tree(tree, fsrc, m.byte_off).is_some()
                        {
                            continue;
                        }
                        if is_incoming {
                            let host_cfg = rsym_cfg::CfgOptions::host_fallback();
                            let sk = classify_call_site_in_tree(
                                tree,
                                fsrc,
                                m.byte_off,
                                Some(span.body_start),
                                None,
                                &|expr| {
                                    self.is_cfg_expr_active_for_crate(
                                        fentry.crate_id,
                                        expr,
                                        &host_cfg,
                                    )
                                },
                            );
                            match sk {
                                OutgoingCallSiteKind::NonCall => continue,
                                OutgoingCallSiteKind::UnexpandedMacroToken => {
                                    if self.macro_call_invokes_target_ident(
                                        (fentry.crate_id, lfid, fsrc),
                                        tree,
                                        (m.byte_off, &meta.ident),
                                        overlay,
                                        file_loc_cache,
                                    ) {
                                        // Verified via `macro_rules!` expansion!
                                    } else {
                                        out.incomplete_set.insert("macro_unexpanded");
                                        continue;
                                    }
                                }
                                OutgoingCallSiteKind::MethodCall
                                | OutgoingCallSiteKind::DirectCall
                                | OutgoingCallSiteKind::KnownExprMacroToken => {}
                            }
                        }
                    }
                }
            }
            let rel_off = m.byte_off.saturating_sub(span.body_start) as usize;
            let byte_len = ident_len_at_nonempty(body_str, rel_off) as u32;
            match out.sink {
                Stage2Sink::Refs {
                    include_snippets, ..
                } => {
                    let enclosing_fn = enclosing_fn_cache.get_or_insert_with(|| {
                        self.lookup_enclosing_fn_name(fentry.crate_id, file_path, span.body_start)
                    });
                    let (line, col) = match file_loc_cache.get_or_load(file_path) {
                        Some((_, idx)) => idx.line_col(m.byte_off),
                        None => {
                            out.incomplete_set.insert("unreadable_source");
                            (0, 0)
                        }
                    };
                    let snippet = if *include_snippets {
                        file_loc_cache.line_snippet(file_path, line)
                    } else {
                        String::new()
                    };
                    let hit = RefHit {
                        file: file_path.to_owned(),
                        line,
                        col,
                        byte_start: m.byte_off,
                        byte_len,
                        enclosing_fn: enclosing_fn.clone(),
                        context: m.ctx.to_owned(),
                        snippet,
                    };
                    if out.sink.push_ref_hit(hit, false) {
                        *out.truncated = true;
                        return true;
                    }
                }
                Stage2Sink::IncomingCalls { by_caller, .. } => {
                    let Some(lfid) = cur_local_fid else {
                        continue;
                    };
                    let Some(shard) = self.cache.get_shard(fentry.crate_id) else {
                        continue;
                    };
                    let Some(tree) = self.resolver.get_mod_tree(fentry.crate_id) else {
                        continue;
                    };
                    let Some(caller_def_idx) =
                        tree.enclosing_fn_for_offset(&shard.view(), lfid, m.byte_off)
                    else {
                        continue;
                    };
                    let caller_gid = GlobalDefId {
                        crate_id: fentry.crate_id,
                        local_def: caller_def_idx,
                    };
                    let call_loc = file_loc_cache.format_location(file_path, m.byte_off, byte_len);
                    if let Some((_, sites)) = by_caller.get_mut(&caller_gid) {
                        sites.push(call_loc);
                    } else if let Some(caller_def) =
                        self.format_resolved_def(caller_gid, overlay, file_loc_cache)
                    {
                        by_caller.insert(caller_gid, (caller_def, vec![call_loc]));
                    }
                }
            }
        }
        false
    }

    fn step_stage2_item_macro_scan(
        &self,
        cursor: &mut Stage2Cursor,
        overlay: Option<&DirtyOverlay>,
        loc_cache: &mut EphemeralLineCache,
        cancel: Option<&AtomicBool>,
    ) -> bool {
        let ws_files = self.world.ws_files();
        let is_incoming = matches!(cursor.sink, Stage2Sink::IncomingCalls { .. });
        let meta = &cursor.meta;
        let target_def = cursor.target_def.as_ref();
        let mut read_buf: Vec<u8> = Vec::with_capacity(8192);

        // Fast reused-buffer item-level macro-TT & const-helper-attr discovery for reachable
        // workspace files not already scanned at item level (`u16::MAX`), catching refs inside
        // unindexed item-level macros (`cfg_rt! { ... }`, `rt_test! { ... }`, `async_assert_fn!(...)`,
        // `primitive_impl!(...)`) and `#[arg(display_order = CONST)]` with zero RAM bloat!
        if !cursor.macro_scan_done {
            cursor.macro_scan_done = true;
            if is_incoming
                && !cursor.truncated
                && meta.has_resolved_target
                && meta.kind == DefKind::Fn
                && !meta.is_inherent_assoc
                && !meta.is_trait_method
                && let Stage2Sink::IncomingCalls { extra_callers, .. } = &mut cursor.sink
            {
                let ident_bytes = meta.ident.as_bytes();
                let mut macro_postings = Vec::new();
                self.world
                    .decode_ident_postings_u32(hash64_str(&meta.ident), &mut macro_postings);
                let mut candidate_fids: Vec<u32> = macro_postings
                    .into_iter()
                    .filter(|&(_, fn_idx, _)| fn_idx == u16::MAX)
                    .map(|(fid, _, _)| fid)
                    .collect();
                candidate_fids.sort_unstable();
                candidate_fids.dedup();
                for ws_fid in candidate_fids {
                    let Some(fentry) = ws_files.get(ws_fid as usize) else {
                        continue;
                    };
                    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                        cursor.truncated = true;
                        return true;
                    }
                    if cursor
                        .deadline
                        .is_some_and(|dl| std::time::Instant::now() >= dl)
                    {
                        cursor.truncated = true;
                        cursor.incomplete_set.insert("compute_budget_time_exceeded");
                        return true;
                    }
                    if fentry.byte_len > 512 * 1024 {
                        cursor.incomplete_set.insert("oversized_body");
                        cursor.evidence.skipped_candidates += 1;
                        cursor.evidence.record_unverified(
                            self.world.str_at(fentry.path_off),
                            0,
                            0,
                            String::new(),
                            "oversized_body",
                        );
                        continue;
                    }
                    let visible = match meta.def_crate {
                        Some(dc) => match meta.vis {
                            Visibility::Private | Visibility::PubSelf => fentry.crate_id == dc,
                            Visibility::PubSuper | Visibility::PubCrate | Visibility::PubIn => {
                                fentry.crate_id == dc
                            }
                            Visibility::Pub => self.world.crate_reaches(dc, fentry.crate_id),
                        },
                        None => true,
                    };
                    if !visible {
                        continue;
                    }
                    let file_path = self.world.str_at(fentry.path_off);
                    if cursor.dirty_paths.contains(file_path) {
                        continue;
                    }
                    read_buf.clear();
                    if File::open(file_path)
                        .and_then(|mut f| f.read_to_end(&mut read_buf))
                        .is_err()
                    {
                        cursor.incomplete_set.insert("stale_source");
                        cursor.evidence.skipped_candidates += 1;
                        cursor.evidence.record_unverified(
                            file_path,
                            0,
                            0,
                            String::new(),
                            "unreadable_source",
                        );
                        continue;
                    }
                    if !read_buf.contains(&b'!') || !bytes_contain(&read_buf, ident_bytes) {
                        continue;
                    }
                    let Ok(file_src) = std::str::from_utf8(&read_buf) else {
                        cursor.incomplete_set.insert("stale_source");
                        cursor.evidence.skipped_candidates += 1;
                        cursor.evidence.record_unverified(
                            file_path,
                            0,
                            0,
                            String::new(),
                            "invalid_utf8",
                        );
                        continue;
                    };
                    let Some(lfid) = self.local_file_id_for_path(fentry.crate_id, file_path) else {
                        continue;
                    };
                    if !meta.target_is_inactive_def
                        && !self.is_ws_file_cfg_active(fentry.crate_id, Some(lfid))
                    {
                        continue;
                    }
                    let generated = self.collect_item_macro_incoming_callers(
                        (fentry.crate_id, lfid, file_path, file_src),
                        (&meta.ident, target_def),
                        overlay,
                        loc_cache,
                    );
                    extra_callers.extend(generated);
                }
            }
            if !is_incoming
                && !cursor.truncated
                && meta.has_resolved_target
                && !meta.is_proc_macro_attr
                && !meta.is_proc_macro_derive
                && !matches!(
                    meta.kind,
                    DefKind::MacroRules | DefKind::MacroDef | DefKind::Module
                )
            {
                let ident_bytes = meta.ident.as_bytes();
                let need_attr_for_const = meta.kind == DefKind::Const;
                let colon2_ident = format!("::{}", meta.ident);
                let dot_ident = format!(".{}", meta.ident);
                let field_colon_ident = format!("{}:", meta.ident);
                let mut macro_alias_cache: FxHashMap<String, bool> = FxHashMap::default();
                let mut macro_alias_cache_crate: Option<u16> = None;
                let mut macro_crate_import_aliases: FxHashSet<String> = FxHashSet::default();
                let pub_super_parent = if meta.vis == Visibility::PubSuper
                    && let Some(dc) = meta.def_crate
                    && let Some(tid) = meta.target_def
                    && let Some(info) = self.resolver.def_info(tid, overlay)
                    && let Some(tree) = self.resolver.get_mod_tree(dc)
                {
                    let pmod = tree
                        .mod_parent
                        .get(&info.owner_mod)
                        .copied()
                        .unwrap_or(MOD_ROOT);
                    Some((dc, pmod))
                } else {
                    None
                };
                let mut macro_postings = Vec::new();
                self.world
                    .decode_ident_postings_u32(hash64_str(&meta.ident), &mut macro_postings);
                let mut macro_candidate_fids: Vec<u32> = macro_postings
                    .iter()
                    .filter(|&&(_, fn_idx, mask)| {
                        fn_idx == u16::MAX && (mask & CTX_ITEM_MACRO) != 0
                    })
                    .map(|&(fid, _, _)| fid)
                    .collect();
                for ab in &meta.aliases {
                    if ab.name != meta.ident {
                        macro_postings.clear();
                        self.world
                            .decode_ident_postings_u32(hash64_str(&ab.name), &mut macro_postings);
                        for &(fid, fn_idx, mask) in &macro_postings {
                            if fn_idx == u16::MAX && (mask & CTX_ITEM_MACRO) != 0 {
                                macro_candidate_fids.push(fid);
                            }
                        }
                    }
                }
                macro_candidate_fids.sort_unstable();
                macro_candidate_fids.dedup();
                for ws_fid in macro_candidate_fids {
                    let Some(fentry) = ws_files.get(ws_fid as usize) else {
                        continue;
                    };
                    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                        cursor.truncated = true;
                        return true;
                    }
                    if cursor
                        .deadline
                        .is_some_and(|dl| std::time::Instant::now() >= dl)
                    {
                        cursor.truncated = true;
                        cursor.incomplete_set.insert("compute_budget_time_exceeded");
                        return true;
                    }
                    if cursor.sink.at_limit() {
                        cursor.truncated = true;
                        return true;
                    }
                    if cursor.scanned_item_files.contains(&ws_fid) {
                        continue;
                    }
                    // Respect visibility & crate reachability strictly.
                    let visible = match meta.def_crate {
                        Some(dc) => match meta.vis {
                            Visibility::Private | Visibility::PubSelf => {
                                meta.def_ws_file.map_or(fentry.crate_id == dc, |df| {
                                    self.private_ws_file_visible_to_target(dc, df, ws_fid)
                                })
                            }
                            Visibility::PubSuper => {
                                if fentry.crate_id != dc {
                                    false
                                } else if let Some((_, pmod)) = pub_super_parent
                                    && let Some(tree) = self.resolver.get_mod_tree(dc)
                                    && let Some(lfid) = self.local_file_id_for_path(
                                        dc,
                                        self.world.str_at(fentry.path_off),
                                    )
                                {
                                    let fmod = tree
                                        .file_to_mod
                                        .get(lfid as usize)
                                        .copied()
                                        .unwrap_or(MOD_ROOT);
                                    mod_is_same_or_descendant(&tree, fmod, pmod)
                                } else {
                                    true
                                }
                            }
                            Visibility::PubCrate | Visibility::PubIn => fentry.crate_id == dc,
                            Visibility::Pub => self.world.crate_reaches(dc, fentry.crate_id),
                        },
                        None => true,
                    };
                    if !visible {
                        continue;
                    }
                    if fentry.byte_len > 512 * 1024 {
                        cursor.incomplete_set.insert("oversized_body");
                        cursor.evidence.skipped_candidates += 1;
                        cursor.evidence.record_unverified(
                            self.world.str_at(fentry.path_off),
                            0,
                            0,
                            String::new(),
                            "oversized_body",
                        );
                        continue;
                    }
                    let file_path = self.world.str_at(fentry.path_off);
                    if cursor.dirty_paths.contains(file_path) {
                        continue;
                    }
                    read_buf.clear();
                    if File::open(file_path)
                        .and_then(|mut f| f.read_to_end(&mut read_buf))
                        .is_err()
                    {
                        cursor.incomplete_set.insert("stale_source");
                        cursor.evidence.skipped_candidates += 1;
                        cursor.evidence.record_unverified(
                            file_path,
                            0,
                            0,
                            String::new(),
                            "unreadable_source",
                        );
                        continue;
                    }
                    if !bytes_contain(&read_buf, ident_bytes) {
                        continue;
                    }
                    let has_macro_or_attr = read_buf.contains(&b'!')
                        || (need_attr_for_const && bytes_contain(&read_buf, b"#["));
                    if !has_macro_or_attr {
                        continue;
                    }
                    // Fast syntax-specific raw-byte pre-filters avoiding unnecessary item-macro
                    // scans on common names like `new` / `from` / `len` / `text`.
                    // Soundness guard: if an inherent associated item's ident is passed as a bare
                    // token argument to an item-level macro (e.g. `impl_foldable!(Consts, intern_consts);`),
                    // mark honest `macro_unexpanded` before skipping so we never silently miss it.
                    if meta.is_inherent_assoc && !meta.has_self {
                        if !bytes_contain(&read_buf, colon2_ident.as_bytes()) {
                            if let Ok(file_src) = std::str::from_utf8(&read_buf)
                                && has_item_level_macro_bare_ident_arg(file_src, &meta.ident)
                            {
                                let lfid = self.local_file_id_for_path(fentry.crate_id, file_path);
                                if meta.target_is_inactive_def
                                    || self.is_ws_file_cfg_active(fentry.crate_id, lfid)
                                {
                                    cursor.incomplete_set.insert("macro_unexpanded");
                                    cursor.evidence.record_unverified(
                                        file_path,
                                        0,
                                        0,
                                        String::new(),
                                        "macro_unexpanded",
                                    );
                                }
                            }
                            continue;
                        }
                    } else if meta.is_inherent_assoc && meta.has_self {
                        if !bytes_contain(&read_buf, dot_ident.as_bytes())
                            && !bytes_contain(&read_buf, colon2_ident.as_bytes())
                        {
                            if let Ok(file_src) = std::str::from_utf8(&read_buf)
                                && has_item_level_macro_bare_ident_arg(file_src, &meta.ident)
                            {
                                let lfid = self.local_file_id_for_path(fentry.crate_id, file_path);
                                if meta.target_is_inactive_def
                                    || self.is_ws_file_cfg_active(fentry.crate_id, lfid)
                                {
                                    cursor.incomplete_set.insert("macro_unexpanded");
                                    cursor.evidence.record_unverified(
                                        file_path,
                                        0,
                                        0,
                                        String::new(),
                                        "macro_unexpanded",
                                    );
                                }
                            }
                            continue;
                        }
                    } else if meta.kind == DefKind::Field {
                        if meta.target_parent_is_variant {
                            if !bytes_contain(&read_buf, field_colon_ident.as_bytes())
                                && !bytes_contain(&read_buf, meta.qual.as_bytes())
                            {
                                continue;
                            }
                        } else if !bytes_contain(&read_buf, dot_ident.as_bytes())
                            && !bytes_contain(&read_buf, field_colon_ident.as_bytes())
                        {
                            continue;
                        }
                    }
                    let Ok(file_src) = std::str::from_utf8(&read_buf) else {
                        cursor.incomplete_set.insert("stale_source");
                        cursor.evidence.skipped_candidates += 1;
                        cursor.evidence.record_unverified(
                            file_path,
                            0,
                            0,
                            String::new(),
                            "invalid_utf8",
                        );
                        continue;
                    };
                    if meta.target_parent_is_variant
                        && !body_has_non_dot_ident(file_src, &meta.ident)
                    {
                        continue;
                    }
                    if !has_item_level_macro_or_attr_with_ident(
                        file_src,
                        &meta.ident,
                        need_attr_for_const,
                    ) {
                        continue;
                    }
                    let lfid = self.local_file_id_for_path(fentry.crate_id, file_path);
                    if !meta.target_is_inactive_def
                        && !self.is_ws_file_cfg_active(fentry.crate_id, lfid)
                    {
                        continue;
                    }
                    // For inherent static items (`OnceCell::new`, `ReadBuf::new`, `MacroRegistry::new`),
                    // skip full-file item-macro parsing when every `Qual::ident` in the file has
                    // a known concrete non-alias qualifier (e.g. `cfg_rt! { ... Vec::new() ... }`).
                    if meta.is_inherent_assoc
                        && !meta.has_self
                        && overlay.is_none()
                        && !meta.qual.is_empty()
                        && !file_src.contains("::r#")
                        && !body_has_local_type_alias(file_src)
                    {
                        if macro_alias_cache_crate != Some(fentry.crate_id) {
                            macro_alias_cache.clear();
                            macro_crate_import_aliases.clear();
                            if let Some(sh) = self.cache.get_shard(fentry.crate_id) {
                                let view = sh.view();
                                for imp in view.imports() {
                                    if imp.alias_name != 0 {
                                        let al = strip_raw_ident(view.import_alias(imp));
                                        if !al.is_empty() && al != "_" {
                                            macro_crate_import_aliases.insert(al.to_owned());
                                        }
                                    }
                                }
                            }
                            macro_alias_cache_crate = Some(fentry.crate_id);
                        }
                        let file_has_impl = meta.def_crate == Some(fentry.crate_id)
                            && self.file_has_impl_for_target(
                                fentry.crate_id,
                                meta.def_crate,
                                lfid,
                                &meta.qual,
                                &mut macro_alias_cache,
                            );
                        let bytes = file_src.as_bytes();
                        let needle = colon2_ident.as_bytes();
                        let mut pos = 0usize;
                        let mut any_plausible = false;
                        while pos + needle.len() <= bytes.len() {
                            let Some(rel) = file_src[pos..].find(&colon2_ident) else {
                                break;
                            };
                            let c2_pos = pos + rel;
                            let after_pos = c2_pos + needle.len();
                            pos = c2_pos + 2;
                            if let Some(&b) = bytes.get(after_pos)
                                && (b.is_ascii_alphanumeric() || b == b'_' || b >= 0x80)
                            {
                                continue;
                            }
                            let Some(prev_ident) = extract_ident_before_colon2(file_src, c2_pos)
                            else {
                                any_plausible = true;
                                break;
                            };
                            if prev_ident == meta.qual
                                || (prev_ident == "Self" && file_has_impl)
                                || macro_crate_import_aliases.contains(prev_ident)
                                || meta
                                    .aliases
                                    .iter()
                                    .any(|a| strip_raw_ident(&a.name) == prev_ident)
                                || self.ident_may_alias_target_type(
                                    fentry.crate_id,
                                    meta.def_crate,
                                    prev_ident,
                                    &meta.qual,
                                    &mut macro_alias_cache,
                                )
                            {
                                any_plausible = true;
                                break;
                            }
                        }
                        if !any_plausible {
                            continue;
                        }
                    }
                    let file_aliases = self.aliases_for_file(fentry.crate_id, lfid, meta);
                    let (matches, saw_unverified_macro) =
                        scan_item_level_refs_with_macro_flag(file_src, meta, &file_aliases, true);
                    if saw_unverified_macro {
                        cursor.incomplete_set.insert("macro_unexpanded");
                        cursor.evidence.record_unverified(
                            file_path,
                            0,
                            0,
                            String::new(),
                            "macro_unexpanded",
                        );
                    }
                    if matches.is_empty() {
                        continue;
                    }
                    if self.emit_verified_item_matches(
                        Stage2Target {
                            meta,
                            target_id: cursor.target_id,
                            target_def,
                        },
                        (fentry.crate_id, lfid, file_path, file_src),
                        matches,
                        true,
                        overlay,
                        &mut Stage2CursorOut {
                            sink: &mut cursor.sink,
                            incomplete_set: &mut cursor.incomplete_set,
                            truncated: &mut cursor.truncated,
                            evidence: &mut cursor.evidence,
                        },
                    ) {
                        return true;
                    }
                }
            }
        }
        false
    }

    fn step_stage2_overlay_and_overrides(
        &self,
        cursor: &mut Stage2Cursor,
        overlay: Option<&DirtyOverlay>,
        loc_cache: &mut EphemeralLineCache,
        cancel: Option<&AtomicBool>,
    ) -> bool {
        let is_incoming = matches!(cursor.sink, Stage2Sink::IncomingCalls { .. });
        let meta = &cursor.meta;
        let target_id = cursor.target_id;
        let target_def = cursor.target_def.as_ref();

        // Also scan open unsaved `DirtyOverlay` buffers (respecting visibility and crate reachability)!
        if !cursor.overlay_done {
            cursor.overlay_done = true;
            if let Some(ov) = overlay
                && !cursor.truncated
            {
                for of in ov.all_files() {
                    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                        cursor.truncated = true;
                        return true;
                    }
                    if cursor
                        .deadline
                        .is_some_and(|dl| std::time::Instant::now() >= dl)
                    {
                        cursor.truncated = true;
                        cursor.incomplete_set.insert("compute_budget_time_exceeded");
                        return true;
                    }
                    if cursor.sink.at_limit() {
                        cursor.truncated = true;
                        return true;
                    }
                    if !self.overlay_file_visible_to_target(of, meta) {
                        continue;
                    }
                    if !meta.target_is_inactive_def
                        && !self.resolver.is_overlay_file_active(of, overlay)
                    {
                        continue;
                    }
                    let file_path = of.path.to_string_lossy().into_owned();
                    let line_idx = LineIndex::new(&of.src);
                    if is_incoming
                        && meta.has_resolved_target
                        && meta.kind == DefKind::Fn
                        && !meta.is_inherent_assoc
                        && !meta.is_trait_method
                        && let Stage2Sink::IncomingCalls { extra_callers, .. } = &mut cursor.sink
                    {
                        let generated = self.collect_item_macro_incoming_callers(
                            (of.crate_id, of.file_id, &file_path, &of.src),
                            (&meta.ident, target_def),
                            overlay,
                            loc_cache,
                        );
                        extra_callers.extend(generated);
                    }
                    let matches = self.scan_source_refs_verified(
                        SourceRefsScanReq {
                            crate_id: of.crate_id,
                            file_id: of.file_id,
                            src: &of.src,
                            meta,
                            target_id,
                            overlay,
                            incoming_calls_only: is_incoming,
                        },
                        Some(&mut cursor.incomplete_set),
                    );
                    for (byte_off, ctx) in matches {
                        if is_same_as_def(target_def, &file_path, byte_off, Some(&of.src)) {
                            continue;
                        }
                        let byte_len = ident_len_at_nonempty(&of.src, byte_off as usize) as u32;
                        match &mut cursor.sink {
                            Stage2Sink::Refs {
                                include_snippets, ..
                            } => {
                                let (line, col) = line_idx.line_col(byte_off);
                                let snippet = if *include_snippets {
                                    line_idx.line_slice(&of.src, line).trim().to_owned()
                                } else {
                                    String::new()
                                };
                                let enclosing_fn = of
                                    .enclosing_fn_at(byte_off)
                                    .map(|f| f.name.clone())
                                    .unwrap_or_default();
                                let hit = RefHit {
                                    file: file_path.clone(),
                                    line,
                                    col,
                                    byte_start: byte_off,
                                    byte_len,
                                    enclosing_fn,
                                    context: ctx.to_owned(),
                                    snippet,
                                };
                                if cursor.sink.push_ref_hit(hit, false) {
                                    cursor.truncated = true;
                                    return true;
                                }
                            }
                            Stage2Sink::IncomingCalls { by_caller, .. } => {
                                if matches!(ctx, "import" | "type") {
                                    continue;
                                }
                                if ctx == "path"
                                    && !is_path_invoked_as_call(
                                        &of.src,
                                        byte_off as usize,
                                        byte_len as usize,
                                    )
                                {
                                    continue;
                                }
                                if let Some(caller_odef) = of.enclosing_fn_at(byte_off) {
                                    let caller_gid = of.global_def_id(caller_odef.idx);
                                    let (sl, sc) = line_idx.line_col(byte_off);
                                    let (el, ec) =
                                        line_idx.line_col(byte_off.saturating_add(byte_len));
                                    let call_loc = Location {
                                        file: file_path.clone(),
                                        line: sl,
                                        col: sc,
                                        end_line: el,
                                        end_col: ec,
                                        byte_start: byte_off,
                                        byte_len,
                                    };
                                    if let Some((_, sites)) = by_caller.get_mut(&caller_gid) {
                                        sites.push(call_loc);
                                    } else {
                                        by_caller.insert(
                                            caller_gid,
                                            (of.to_resolved_def(caller_odef), vec![call_loc]),
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
            // When finding references to a trait method declaration (`trait Measure { fn measure }`),
            // include all concrete overriding impl method definitions (`impl Measure for T { fn measure }`)!
            if !is_incoming
                && !cursor.truncated
                && meta.is_trait_method
                && meta.target_is_trait_decl
                && let Some(t_tr) = meta.target_trait_def
                && let Stage2Sink::Refs {
                    hits,
                    limit,
                    include_snippets,
                } = &mut cursor.sink
            {
                let overrides = self.find_trait_item_override_defs_opts(
                    t_tr,
                    &meta.qual,
                    &meta.ident,
                    meta.kind,
                    *limit,
                    crate::engine::search_impls::TraitItemOverrideOpts {
                        workspace_only: true,
                        allow_inactive_cfg: meta.target_is_inactive_def,
                        check_ws_file_cfg: true,
                    },
                    overlay,
                    cancel,
                );
                let mut existing: FxHashSet<(String, u32)> = hits
                    .iter()
                    .map(|h| (h.file.clone(), h.byte_start))
                    .collect();
                for (oid, _) in overrides {
                    if *limit > 0 && hits.len() >= *limit {
                        cursor.truncated = true;
                        break;
                    }
                    let Some(rd) = self.format_resolved_def(oid, overlay, loc_cache) else {
                        continue;
                    };
                    if is_overlay_def(oid.local_def)
                        && let Some((of, _)) = overlay.and_then(|ov| ov.get_def(oid))
                    {
                        loc_cache.insert_loaded(
                            rd.location.file.clone(),
                            std::sync::Arc::clone(&of.src),
                            rsym_store::LineIndex::new(&of.src),
                        );
                    }
                    let (byte_start, byte_len, line, col, snippet) =
                        if let Some((text, idx)) = loc_cache.get_or_load(&rd.location.file) {
                            // Only emit override hits when the trait item's name actually appears
                            // inside the override's source span — skipping macro-generated impls
                            // (e.g. `array_impls! { ... }`, `atomic_impl! { ... }`) whose span
                            // anchors at the macro invocation line rather than an explicit item.
                            let Some((ns, ne)) = find_def_name_byte_span(
                                text,
                                rd.location.byte_start,
                                rd.location.byte_len,
                                &rd.name,
                            )
                            .or_else(|| {
                                let self_head = self
                                    .resolver
                                    .def_info(oid, overlay)
                                    .and_then(|oi| oi.parent_def)
                                    .and_then(|pid| self.resolver.def_info(pid, overlay))
                                    .map(|pinfo| parse_impl_header(&pinfo.signature).self_type_head)
                                    .unwrap_or_default();
                                find_macro_wrapped_trait_item_span(
                                    text,
                                    rd.location.byte_start,
                                    rd.location.byte_len,
                                    &meta.qual,
                                    &self_head,
                                    &rd.name,
                                    meta.kind,
                                )
                            }) else {
                                continue;
                            };
                            let (ln, cl) = idx.line_col(ns);
                            let snip = if *include_snippets {
                                idx.line_slice(text, ln).trim().to_owned()
                            } else {
                                String::new()
                            };
                            (ns, ne.saturating_sub(ns), ln, cl, snip)
                        } else {
                            (
                                rd.location.byte_start,
                                rd.name.len() as u32,
                                rd.location.line,
                                rd.location.col,
                                String::new(),
                            )
                        };
                    if is_same_as_def(
                        target_def,
                        &rd.location.file,
                        byte_start,
                        loc_cache
                            .get_or_load(&rd.location.file)
                            .map(|(t, _)| t.as_ref()),
                    ) {
                        continue;
                    }
                    if existing.insert((rd.location.file.clone(), byte_start)) {
                        hits.push(RefHit {
                            file: rd.location.file,
                            line,
                            col,
                            byte_start,
                            byte_len,
                            enclosing_fn: String::new(),
                            context: "trait_impl".to_owned(),
                            snippet,
                        });
                    }
                }
            }
        }
        true
    }

    /// Scan an entire single-file source (item-level + every fn body) with Tier 2 receiver verification.
    pub(super) fn scan_source_refs_verified(
        &self,
        req: SourceRefsScanReq<'_>,
        mut incomplete_set: Option<&mut FxHashSet<&'static str>>,
    ) -> Vec<(u32, &'static str)> {
        let SourceRefsScanReq {
            crate_id,
            file_id,
            src,
            meta,
            target_id,
            overlay,
            incoming_calls_only,
        } = req;
        let mut out = Vec::new();
        let mut seen = FxHashSet::default();
        let file_aliases = self.aliases_for_file(crate_id, Some(file_id), meta);

        let needs_receiver_check = meta.has_resolved_target
            && ((meta.kind == DefKind::Fn && (meta.has_self || meta.is_trait_method))
                || meta.kind == DefKind::Field)
            && !meta.qual.is_empty();
        let needs_item_dot_check =
            needs_receiver_check && !(meta.kind == DefKind::Field && meta.target_parent_is_variant);

        let (item_matches, saw_unverified_macro) =
            scan_item_level_refs_with_macro_flag(src, meta, &file_aliases, false);
        if saw_unverified_macro && let Some(ref mut inc) = incomplete_set {
            inc.insert("macro_unexpanded");
        }
        let mut item_verify_tree: Option<SyntaxTree> = None;
        for m in item_matches {
            if !meta.target_is_inactive_def
                && let Some(hdr) = m.macro_call_hdr
                && self.is_item_macro_hdr_cfg_inactive(crate_id, src, hdr)
            {
                continue;
            }
            if needs_stage2_path_verify(&m, meta)
                && let Some(tid) = target_id
            {
                let vsite = VerifySite {
                    crate_id,
                    file_id,
                    src,
                    byte_off: m.byte_off,
                    overlay,
                };
                let vtarget = VerifyTarget {
                    meta,
                    target_id: tid,
                };
                let fast = self.verify_stage2_collision_fast(
                    vsite,
                    m.byte_off as usize,
                    &m,
                    vtarget,
                    false,
                );
                let keep = match fast {
                    Some(ok) => ok,
                    None => {
                        let tree = item_verify_tree
                            .get_or_insert_with(|| SyntaxTree::build_for_range(src, 0, 0, 0));
                        self.verify_stage2_path_hit_in_tree(
                            tree,
                            vsite,
                            vtarget,
                            (false, m.is_alias),
                        )
                    }
                };
                if !keep {
                    continue;
                }
            }
            if (meta.is_inherent_assoc || meta.is_trait_method)
                && matches!(m.ctx, "path" | "type")
                && let Some(tid) = target_id
            {
                let vsite = VerifySite {
                    crate_id,
                    file_id,
                    src,
                    byte_off: m.byte_off,
                    overlay,
                };
                let vtarget = VerifyTarget {
                    meta,
                    target_id: tid,
                };
                let ok = if m.in_assoc_type_binding {
                    self.verify_stage2_assoc_binding_in_src(vsite, vtarget)
                } else {
                    self.verify_stage2_assoc_path_in_src(vsite, vtarget)
                };
                if !ok {
                    continue;
                }
            }
            if (m.in_macro_tt
                || (needs_item_dot_check
                    && (m.ctx == "method_call" || (m.ctx == "field" && m.record_path.is_none()))))
                && matches!(m.ctx, "method_call" | "field")
            {
                let mut item_macro_local_ty = FxHashMap::default();
                match self.verify_macro_tt_dot_or_record_hit(
                    MacroTtVerifyReq {
                        crate_id,
                        file_id,
                        slice_src: src,
                        rel_byte_off: m.byte_off as usize,
                        full_src: Some(src),
                        abs_byte_off: m.byte_off,
                        fn_body_start: None,
                        ctx: m.ctx,
                        meta,
                        target_id,
                        overlay,
                    },
                    &mut item_macro_local_ty,
                    None,
                    None,
                ) {
                    ReceiverVerify::Matched => {}
                    ReceiverVerify::Mismatched => continue,
                    ReceiverVerify::Unresolved => {
                        if let Some(ref mut inc) = incomplete_set {
                            inc.insert(if m.in_macro_tt {
                                "macro_unexpanded"
                            } else {
                                "receiver_type_unresolved"
                            });
                        }
                        continue;
                    }
                }
            }
            if meta.kind == DefKind::Field
                && m.ctx == "field"
                && let Some((rp_start, rp_end)) = m.record_path
            {
                match self.verify_stage2_record_field_in_src(
                    VerifySite {
                        crate_id,
                        file_id,
                        src,
                        byte_off: m.byte_off,
                        overlay,
                    },
                    (rp_start, rp_end),
                    meta,
                ) {
                    ReceiverVerify::Matched => {}
                    ReceiverVerify::Mismatched => continue,
                    ReceiverVerify::Unresolved => {
                        if let Some(ref mut inc) = incomplete_set {
                            inc.insert("path_type_unresolved");
                        }
                        continue;
                    }
                }
            }
            if seen.insert(m.byte_off) {
                out.push((m.byte_off, m.ctx));
            }
        }

        let lexed = LexedStr::new(Edition::Edition2024, src);
        let (input, tok_map) = lexed.to_input_with_map(Edition::Edition2024);
        let skel = TopEntryPoint::SourceFile.parse_skeleton(&input);

        // Ephemeral per-query Tier 2 session shared across candidate functions in this `find_refs`
        // call (dropped to 0 bytes before `run_stage2_verify` returns!).
        let mut shared_t2_session =
            needs_receiver_check.then(|| tier2::Tier2Session::new(&self.resolver, overlay));
        let mut shared_in_scope: FxHashMap<
            (u16, u32, Vec<String>),
            Option<tier2::InScopeTraitsList>,
        > = FxHashMap::default();

        let mut tok_idx = 0usize;
        for step in skel.iter() {
            match step {
                Step::Token { n_input_tokens, .. } => tok_idx += n_input_tokens as usize,
                Step::FloatSplit { .. } => tok_idx += 1,
                Step::FnBodySkipped { n_input_tokens, .. } => {
                    let n = n_input_tokens as usize;
                    if n > 0 && tok_idx + n <= tok_map.len() {
                        let bs = lexed.text_start(tok_map[tok_idx] as usize);
                        let be = lexed.text_range(tok_map[tok_idx + n - 1] as usize).end;
                        if let Some(body) = src.get(bs..be)
                            && (body.contains(&meta.ident)
                                || file_aliases.iter().any(|a| body.contains(a.as_str()))
                                || (meta.kind == DefKind::Module
                                    && (body.contains("super") || body.contains("self::"))))
                        {
                            let body_hits = scan_fn_body_refs(body, bs as u32, meta, &file_aliases);
                            if !body_hits.is_empty() {
                                let t2_fn = if needs_receiver_check
                                    && body_hits.iter().any(|m| {
                                        m.ctx == "method_call"
                                            || (m.ctx == "field" && m.record_path.is_none())
                                    })
                                    && let Some(sess) = shared_t2_session.as_mut()
                                {
                                    let probe_off = body_hits[0].byte_off;
                                    let target_min = body_hits
                                        .iter()
                                        .map(|m| m.byte_off)
                                        .min()
                                        .unwrap_or(probe_off);
                                    let target_max = body_hits
                                        .iter()
                                        .map(|m| m.byte_off)
                                        .max()
                                        .unwrap_or(probe_off);
                                    self.scope_context_at(crate_id, file_id, probe_off, overlay)
                                        .and_then(|(mod_id, inline_p, enc)| {
                                            let scope_slot = shared_in_scope
                                                .entry((crate_id, mod_id, inline_p.clone()))
                                                .or_insert(None);
                                            tier2::analyze_fn_for_targets_with_session(
                                                sess,
                                                scope_slot,
                                                file_id,
                                                tier2::Tier2Scope {
                                                    crate_id,
                                                    from_mod: mod_id,
                                                    inline_path: &inline_p,
                                                    enclosing_item: enc,
                                                    src,
                                                },
                                                probe_off,
                                                (target_min, target_max),
                                            )
                                        })
                                } else {
                                    None
                                };
                                let mut fn_verify_tree: Option<SyntaxTree> = None;
                                for m in &body_hits {
                                    if needs_stage2_path_verify(m, meta)
                                        && let Some(tid) = target_id
                                    {
                                        let vtarget = VerifyTarget {
                                            meta,
                                            target_id: tid,
                                        };
                                        let fast = self.verify_stage2_collision_fast(
                                            VerifySite {
                                                crate_id,
                                                file_id,
                                                src: body,
                                                byte_off: m.byte_off,
                                                overlay,
                                            },
                                            m.byte_off.saturating_sub(bs as u32) as usize,
                                            m,
                                            vtarget,
                                            true,
                                        );
                                        let keep = match fast {
                                            Some(ok) => ok,
                                            None => {
                                                let tree =
                                                    fn_verify_tree.get_or_insert_with(|| {
                                                        let v_min = body_hits
                                                            .iter()
                                                            .filter(|bm| {
                                                                needs_stage2_path_verify(bm, meta)
                                                            })
                                                            .map(|bm| bm.byte_off)
                                                            .min()
                                                            .unwrap_or(bs as u32);
                                                        let v_max = body_hits
                                                            .iter()
                                                            .filter(|bm| {
                                                                needs_stage2_path_verify(bm, meta)
                                                            })
                                                            .map(|bm| bm.byte_off)
                                                            .max()
                                                            .unwrap_or(v_min);
                                                        self.resolver.build_syntax_tree_for_range(
                                                            crate_id, file_id, src, v_min, v_max,
                                                            4, false, overlay,
                                                        )
                                                    });
                                                self.verify_stage2_path_hit_in_tree(
                                                    tree,
                                                    VerifySite {
                                                        crate_id,
                                                        file_id,
                                                        src,
                                                        byte_off: m.byte_off,
                                                        overlay,
                                                    },
                                                    vtarget,
                                                    (true, m.is_alias),
                                                )
                                            }
                                        };
                                        if !keep {
                                            continue;
                                        }
                                    }
                                    if (meta.is_inherent_assoc || meta.is_trait_method)
                                        && matches!(m.ctx, "path" | "type")
                                        && let Some(tid) = target_id
                                    {
                                        let vsite = VerifySite {
                                            crate_id,
                                            file_id,
                                            src,
                                            byte_off: m.byte_off,
                                            overlay,
                                        };
                                        let vtarget = VerifyTarget {
                                            meta,
                                            target_id: tid,
                                        };
                                        let ok = if m.in_assoc_type_binding {
                                            self.verify_stage2_assoc_binding_in_src(vsite, vtarget)
                                        } else {
                                            self.verify_stage2_assoc_path_in_src(vsite, vtarget)
                                        };
                                        if !ok {
                                            continue;
                                        }
                                    }
                                    if meta.kind == DefKind::Field
                                        && m.ctx == "field"
                                        && let Some((rp_start, rp_end)) = m.record_path
                                    {
                                        match self.verify_stage2_record_field_in_src(
                                            VerifySite {
                                                crate_id,
                                                file_id,
                                                src,
                                                byte_off: m.byte_off,
                                                overlay,
                                            },
                                            (rp_start, rp_end),
                                            meta,
                                        ) {
                                            ReceiverVerify::Matched => {}
                                            ReceiverVerify::Mismatched => continue,
                                            ReceiverVerify::Unresolved => {
                                                if let Some(ref mut inc) = incomplete_set {
                                                    inc.insert("path_type_unresolved");
                                                }
                                                continue;
                                            }
                                        }
                                    }
                                    if m.in_macro_tt && matches!(m.ctx, "method_call" | "field") {
                                        let t2_verdict = t2_fn.as_ref().map_or(
                                            ReceiverVerify::Unresolved,
                                            |t2| {
                                                self.verify_stage2_hit_receiver(
                                                    t2, m.byte_off, m.ctx, meta, target_id, overlay,
                                                )
                                            },
                                        );
                                        match t2_verdict {
                                            ReceiverVerify::Matched => {}
                                            ReceiverVerify::Mismatched => continue,
                                            ReceiverVerify::Unresolved => {
                                                let rel =
                                                    m.byte_off.saturating_sub(bs as u32) as usize;
                                                let mut body_macro_local_ty = FxHashMap::default();
                                                match self.verify_macro_tt_dot_or_record_hit(
                                                    MacroTtVerifyReq {
                                                        crate_id,
                                                        file_id,
                                                        slice_src: body,
                                                        rel_byte_off: rel,
                                                        full_src: Some(src),
                                                        abs_byte_off: m.byte_off,
                                                        fn_body_start: Some(bs as u32),
                                                        ctx: m.ctx,
                                                        meta,
                                                        target_id,
                                                        overlay,
                                                    },
                                                    &mut body_macro_local_ty,
                                                    Some(&mut shared_t2_session),
                                                    Some(&mut shared_in_scope),
                                                ) {
                                                    ReceiverVerify::Matched => {}
                                                    ReceiverVerify::Mismatched => continue,
                                                    ReceiverVerify::Unresolved => {
                                                        if let Some(ref mut inc) = incomplete_set {
                                                            inc.insert("macro_unexpanded");
                                                        }
                                                        continue;
                                                    }
                                                }
                                            }
                                        }
                                    } else if needs_receiver_check
                                        && (m.ctx == "method_call"
                                            || (m.ctx == "field" && m.record_path.is_none()))
                                    {
                                        if let Some(ref t2) = t2_fn {
                                            match self.verify_stage2_hit_receiver(
                                                t2, m.byte_off, m.ctx, meta, target_id, overlay,
                                            ) {
                                                ReceiverVerify::Matched => {}
                                                ReceiverVerify::Mismatched => continue,
                                                ReceiverVerify::Unresolved => {
                                                    if let Some(ref mut inc) = incomplete_set {
                                                        inc.insert("receiver_type_unresolved");
                                                    }
                                                    continue;
                                                }
                                            }
                                        } else {
                                            if let Some(ref mut inc) = incomplete_set {
                                                inc.insert("receiver_type_unresolved");
                                            }
                                            continue;
                                        }
                                    }
                                    if incoming_calls_only
                                        || (meta.kind == DefKind::Fn
                                            && m.ctx == "path"
                                            && !meta.is_inherent_assoc
                                            && !meta.is_trait_method)
                                    {
                                        let qualified_prefix =
                                            src.get(..m.byte_off as usize).is_some_and(|pre| {
                                                prev_non_trivia_ends_with(pre, "::")
                                            });
                                        if incoming_calls_only || !qualified_prefix {
                                            let tree = fn_verify_tree.get_or_insert_with(|| {
                                                let v_min = body_hits
                                                    .iter()
                                                    .map(|bm| bm.byte_off)
                                                    .min()
                                                    .unwrap_or(bs as u32);
                                                let v_max = body_hits
                                                    .iter()
                                                    .map(|bm| bm.byte_off)
                                                    .max()
                                                    .unwrap_or(v_min);
                                                self.resolver.build_syntax_tree_for_range(
                                                    crate_id, file_id, src, v_min, v_max, 4, false,
                                                    overlay,
                                                )
                                            });
                                            if !qualified_prefix
                                                && m.ctx == "path"
                                                && resolve_local_in_tree(tree, src, m.byte_off)
                                                    .is_some()
                                            {
                                                continue;
                                            }
                                            if incoming_calls_only {
                                                let host_cfg =
                                                    rsym_cfg::CfgOptions::host_fallback();
                                                let sk = classify_call_site_in_tree(
                                                    tree,
                                                    src,
                                                    m.byte_off,
                                                    Some(bs as u32),
                                                    None,
                                                    &|expr| {
                                                        self.is_cfg_expr_active_for_crate(
                                                            crate_id, expr, &host_cfg,
                                                        )
                                                    },
                                                );
                                                match sk {
                                                    OutgoingCallSiteKind::NonCall => continue,
                                                    OutgoingCallSiteKind::UnexpandedMacroToken => {
                                                        let mut tmp_cache =
                                                            EphemeralLineCache::default();
                                                        if self.macro_call_invokes_target_ident(
                                                            (crate_id, file_id, src),
                                                            tree,
                                                            (m.byte_off, &meta.ident),
                                                            overlay,
                                                            &mut tmp_cache,
                                                        ) {
                                                            // Verified via `macro_rules!` expansion!
                                                        } else {
                                                            if let Some(ref mut inc) =
                                                                incomplete_set
                                                            {
                                                                inc.insert("macro_unexpanded");
                                                            }
                                                            continue;
                                                        }
                                                    }
                                                    OutgoingCallSiteKind::MethodCall
                                                    | OutgoingCallSiteKind::DirectCall
                                                    | OutgoingCallSiteKind::KnownExprMacroToken => {
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    if seen.insert(m.byte_off) {
                                        out.push((m.byte_off, m.ctx));
                                    }
                                }
                            }
                        }
                    }
                    tok_idx += n;
                }
                Step::Enter { .. } | Step::Exit | Step::Error { .. } => {}
            }
        }
        out.sort_unstable_by_key(|&(off, _)| off);
        out
    }

    /// Verify a single item-level Stage 2 match (path collision check + macro-TT receiver check).
    fn verify_stage2_item_match(
        &self,
        ctx: ItemMatchCtx<'_>,
        m: &super::scan::ScannedRef,
        item_verify_tree: &mut Option<SyntaxTree>,
        incomplete_set: &mut FxHashSet<&'static str>,
    ) -> ReceiverVerify {
        let ItemMatchCtx {
            crate_id,
            local_fid,
            file_src,
            meta,
            target_id,
            needs_receiver_check,
            overlay,
        } = ctx;
        if needs_stage2_path_verify(m, meta)
            && let Some(tid) = target_id
            && let Some(lfid) = local_fid
        {
            let vsite = VerifySite {
                crate_id,
                file_id: lfid,
                src: file_src,
                byte_off: m.byte_off,
                overlay,
            };
            let vtarget = VerifyTarget {
                meta,
                target_id: tid,
            };
            let fast =
                self.verify_stage2_collision_fast(vsite, m.byte_off as usize, m, vtarget, false);
            let keep = match fast {
                Some(ok) => ok,
                None => {
                    let tree = item_verify_tree
                        .get_or_insert_with(|| SyntaxTree::build_for_range(file_src, 0, 0, 0));
                    self.verify_stage2_path_hit_in_tree(tree, vsite, vtarget, (false, m.is_alias))
                }
            };
            if !keep {
                return ReceiverVerify::Mismatched;
            }
        }
        if (meta.is_inherent_assoc || meta.is_trait_method)
            && matches!(m.ctx, "path" | "type")
            && let Some(tid) = target_id
            && let Some(lfid) = local_fid
        {
            let vsite = VerifySite {
                crate_id,
                file_id: lfid,
                src: file_src,
                byte_off: m.byte_off,
                overlay,
            };
            let vtarget = VerifyTarget {
                meta,
                target_id: tid,
            };
            let ok = if m.in_assoc_type_binding {
                self.verify_stage2_assoc_binding_in_src(vsite, vtarget)
            } else {
                self.verify_stage2_assoc_path_in_src(vsite, vtarget)
            };
            if !ok {
                return ReceiverVerify::Mismatched;
            }
        }
        if (m.in_macro_tt
            || (needs_receiver_check
                && (m.ctx == "method_call" || (m.ctx == "field" && m.record_path.is_none()))))
            && matches!(m.ctx, "method_call" | "field")
            && let Some(lfid) = local_fid
        {
            let mut item_macro_local_ty = FxHashMap::default();
            match self.verify_macro_tt_dot_or_record_hit(
                MacroTtVerifyReq {
                    crate_id,
                    file_id: lfid,
                    slice_src: file_src,
                    rel_byte_off: m.byte_off as usize,
                    full_src: Some(file_src),
                    abs_byte_off: m.byte_off,
                    fn_body_start: None,
                    ctx: m.ctx,
                    meta,
                    target_id,
                    overlay,
                },
                &mut item_macro_local_ty,
                None,
                None,
            ) {
                ReceiverVerify::Matched => {}
                ReceiverVerify::Mismatched => return ReceiverVerify::Mismatched,
                ReceiverVerify::Unresolved => {
                    incomplete_set.insert(if m.in_macro_tt {
                        "macro_unexpanded"
                    } else {
                        "receiver_type_unresolved"
                    });
                    return ReceiverVerify::Unresolved;
                }
            }
        }
        if meta.kind == DefKind::Field
            && m.ctx == "field"
            && let Some((rp_start, rp_end)) = m.record_path
            && let Some(lfid) = local_fid
        {
            match self.verify_stage2_record_field_in_src(
                VerifySite {
                    crate_id,
                    file_id: lfid,
                    src: file_src,
                    byte_off: m.byte_off,
                    overlay,
                },
                (rp_start, rp_end),
                meta,
            ) {
                ReceiverVerify::Matched => {}
                ReceiverVerify::Mismatched => return ReceiverVerify::Mismatched,
                ReceiverVerify::Unresolved => {
                    incomplete_set.insert("path_type_unresolved");
                    return ReceiverVerify::Unresolved;
                }
            }
        }
        ReceiverVerify::Matched
    }

    /// Fail-closed explain-mode audit for string-literal references that never appear as normal
    /// Rust identifier tokens in `world.ridx`:
    /// - attribute callbacks like `#[serde(skip_serializing_if = "is_zero_u32")]` or
    ///   `#[serde(default = "Type::method")]`
    /// - implicit format-string captures like `eprintln!("{MISSING_RUST_SRC_WARNING}")`
    fn audit_string_and_attr_references(
        &self,
        meta: &RefMeta,
        overlay: Option<&DirtyOverlay>,
        cursor: &mut Stage2Cursor,
    ) {
        if meta.ident.is_empty() {
            return;
        }
        let mut search_idents: Vec<&str> = Vec::with_capacity(1 + meta.aliases.len());
        search_idents.push(meta.ident.as_str());
        for a in &meta.aliases {
            let name = strip_raw_ident(&a.name);
            if !name.is_empty() && !search_idents.contains(&name) {
                search_idents.push(name);
            }
        }
        // For Serde `#[serde(with = "mod_name")]` module callbacks (`mod_name::serialize` /
        // `mod_name::deserialize`), the attribute string names the enclosing module rather than
        // `serialize`/`deserialize` itself — include the enclosing module leaf for attribute-only
        // string scanning so those helpers are never certified as unused!
        let serde_mod_leaf: Option<String> = if meta.kind == DefKind::Fn
            && matches!(meta.ident.as_str(), "serialize" | "deserialize")
            && let Some(tid) = meta.target_def
            && let Some(info) = self.resolver.def_info(tid, overlay)
            && info.owner_mod != MOD_ROOT
            && let Some(sh) = self.cache.get_shard(tid.crate_id)
        {
            let mpath = crate::Resolver::module_path_fast(&sh.view(), info.owner_mod);
            let leaf = mpath.rsplit("::").next().unwrap_or("");
            (!leaf.is_empty() && leaf != "crate").then(|| strip_raw_ident(leaf).to_owned())
        } else {
            None
        };
        let ws_files = self.world.ws_files();
        let mut read_buf: Vec<u8> = Vec::new();
        for (ws_fid_u, fentry) in ws_files.iter().enumerate() {
            if cursor
                .deadline
                .is_some_and(|dl| std::time::Instant::now() >= dl)
            {
                cursor.truncated = true;
                cursor.incomplete_set.insert("compute_budget_time_exceeded");
                return;
            }
            let ws_fid = ws_fid_u as u32;
            let visible = match meta.def_crate {
                Some(dc) => match meta.vis {
                    Visibility::Private | Visibility::PubSelf => {
                        if serde_mod_leaf.is_some() {
                            fentry.crate_id == dc
                        } else {
                            meta.def_ws_file.map_or(fentry.crate_id == dc, |df| {
                                self.private_ws_file_visible_to_target(dc, df, ws_fid)
                            })
                        }
                    }
                    Visibility::PubSuper | Visibility::PubCrate | Visibility::PubIn => {
                        fentry.crate_id == dc
                    }
                    Visibility::Pub => self.world.crate_reaches(dc, fentry.crate_id),
                },
                None => true,
            };
            if !visible {
                continue;
            }
            let file_path = self.world.str_at(fentry.path_off);
            let lfid = self.local_file_id_for_path(fentry.crate_id, file_path);
            if !meta.target_is_inactive_def && !self.is_ws_file_cfg_active(fentry.crate_id, lfid) {
                continue;
            }

            let any_needle_in = |hay: &[u8]| -> bool {
                search_idents
                    .iter()
                    .any(|id| bytes_contain(hay, id.as_bytes()))
                    || serde_mod_leaf
                        .as_deref()
                        .is_some_and(|m| bytes_contain(hay, m.as_bytes()))
            };

            let ov_src = overlay
                .and_then(|ov| lfid.and_then(|id| ov.get(fentry.crate_id, id)))
                .map(|of| of.src.as_ref());
            let file_str: &str = if let Some(s) = ov_src {
                if !any_needle_in(s.as_bytes()) {
                    continue;
                }
                s
            } else {
                if fentry.byte_len > 2 * 1024 * 1024 {
                    cursor.incomplete_set.insert("oversized_body");
                    cursor.evidence.skipped_candidates += 1;
                    cursor.evidence.record_unverified(
                        file_path,
                        0,
                        0,
                        String::new(),
                        "oversized_body",
                    );
                    continue;
                }
                let Ok(mut f) = File::open(file_path) else {
                    cursor.incomplete_set.insert("unreadable_source");
                    cursor.evidence.skipped_candidates += 1;
                    cursor.evidence.record_unverified(
                        file_path,
                        0,
                        0,
                        String::new(),
                        "unreadable_source",
                    );
                    continue;
                };
                if f.metadata().is_ok_and(|md| md.len() > 2 * 1024 * 1024) {
                    cursor.incomplete_set.insert("oversized_body");
                    cursor.evidence.skipped_candidates += 1;
                    cursor.evidence.record_unverified(
                        file_path,
                        0,
                        0,
                        String::new(),
                        "oversized_body",
                    );
                    continue;
                }
                read_buf.clear();
                if f.read_to_end(&mut read_buf).is_err() {
                    cursor.incomplete_set.insert("unreadable_source");
                    cursor.evidence.skipped_candidates += 1;
                    cursor.evidence.record_unverified(
                        file_path,
                        0,
                        0,
                        String::new(),
                        "unreadable_source",
                    );
                    continue;
                }
                if !any_needle_in(&read_buf) {
                    continue;
                }
                match std::str::from_utf8(&read_buf) {
                    Ok(s) => s,
                    Err(_) => {
                        cursor.incomplete_set.insert("stale_source");
                        cursor.evidence.skipped_candidates += 1;
                        cursor.evidence.record_unverified(
                            file_path,
                            0,
                            0,
                            String::new(),
                            "invalid_utf8",
                        );
                        continue;
                    }
                }
            };

            let allow_format_scan = matches!(meta.kind, DefKind::Const | DefKind::Static);
            let require_qualified_attr = meta.is_inherent_assoc && !meta.qual.is_empty();
            let mut line_idx: Option<LineIndex> = None;
            for &id in &search_idents {
                let hits = scan_string_and_attr_ref_candidates(
                    file_str,
                    id,
                    !allow_format_scan,
                    require_qualified_attr,
                );
                if hits.is_empty() {
                    continue;
                }
                let lidx = line_idx.get_or_insert_with(|| LineIndex::new(file_str));
                for (byte_off, reason) in hits {
                    let (line, col) = lidx.line_col(byte_off);
                    cursor.incomplete_set.insert(reason);
                    cursor
                        .evidence
                        .record_unverified(file_path, line, col, String::new(), reason);
                }
            }
            if let Some(ref mod_leaf) = serde_mod_leaf {
                let hits = scan_string_and_attr_ref_candidates(file_str, mod_leaf, true, false);
                if !hits.is_empty() {
                    let lidx = line_idx.get_or_insert_with(|| LineIndex::new(file_str));
                    for (byte_off, reason) in hits {
                        let (line, col) = lidx.line_col(byte_off);
                        cursor.incomplete_set.insert(reason);
                        cursor.evidence.record_unverified(
                            file_path,
                            line,
                            col,
                            String::new(),
                            reason,
                        );
                    }
                }
            }
        }
    }

    /// Determine whether a workspace file should be scanned during `find_refs` for an active target.
    ///
    /// Returns `false` ONLY when an attached submodule (`lfid != 0`) is provably inactive under
    /// deterministic Cargo `feature = "..."` or host target-platform predicates using Kleene
    /// 3-valued logic, while conservatively preserving crate roots (`lfid == 0`, whose imports and
    /// top-level items can still be active under rust-analyzer / `cargo test`) and files gated
    /// solely by custom/tool cfg atoms (`miri`, `loom`).
    pub(crate) fn is_ws_file_cfg_active(&self, crate_id: u16, local_fid: Option<u16>) -> bool {
        let Some(lfid) = local_fid else {
            return true;
        };
        if lfid == 0 {
            return true;
        }
        let Some(tree) = self.resolver.get_mod_tree(crate_id) else {
            return true;
        };
        if tree.is_file_active(lfid) {
            return true;
        }
        let Some(shard) = self.cache.get_shard(crate_id) else {
            return true;
        };
        let view = shard.view();
        let files = view.files();
        let Some(fe) = files.get(lfid as usize) else {
            return true;
        };
        let defs = view.defs();
        // For unattached files (e.g. `mod foo;` inside an unexpanded macro like `cfg_io_util!`
        // or `cfg_client!`), keep scanning UNLESS the enclosing directory's own attached `mod.rs`
        // (or `<dir>.rs`) is provably inactive under a known Cargo feature/platform `#[cfg]`
        // (e.g. `src/proto/h2/client.rs` inside inactive `#[cfg(feature = "http2")] mod h2;`).
        if (fe.file_flags & FILE_FLAG_UNATTACHED) != 0 {
            let p = Path::new(view.file_path(lfid));
            if let Some(dir) = p.parent() {
                let dir_mod_rs = dir.join("mod.rs");
                let dir_stem_rs = dir.with_extension("rs");
                for (cand_fid, cand_fe) in files.iter().enumerate() {
                    if cand_fid == 0
                        || cand_fid == lfid as usize
                        || (cand_fe.file_flags & FILE_FLAG_UNATTACHED) != 0
                    {
                        continue;
                    }
                    let cp = Path::new(view.file_path(cand_fid as u16));
                    if cp == dir_mod_rs || cp == dir_stem_rs {
                        return self.is_ws_file_cfg_active(crate_id, Some(cand_fid as u16));
                    }
                }
            }
            return true;
        }
        // Walk the attached ancestor `parent_mod_def` chain to confirm at least one inactive
        // `#[cfg]` predicate is a deterministic Cargo `feature` or host-target platform gate
        // (using 3-valued logic so `all(windows, not(loom))` is provably inactive on Unix!).
        let mut cur_fid = lfid as usize;
        for _ in 0..32 {
            let Some(entry) = files.get(cur_fid) else {
                break;
            };
            if (entry.file_flags & FILE_FLAG_UNATTACHED) != 0 {
                return true;
            }
            let file_cfg = (entry.file_flags >> 16) as u16;
            if file_cfg != 0
                && !self.world.is_cfg_active(crate_id, file_cfg)
                && self.is_cfg_id_provably_inactive(crate_id, &view, file_cfg)
            {
                return false;
            }
            if entry.parent_mod_def == u32::MAX {
                break;
            }
            let mut cur_def = entry.parent_mod_def as usize;
            let mut next_fid = None;
            for _ in 0..32 {
                let Some(d) = defs.get(cur_def) else {
                    break;
                };
                let (d_cfg, _) = view.def_sig(d);
                if d_cfg != 0
                    && !self.world.is_cfg_active(crate_id, d_cfg)
                    && self.is_cfg_id_provably_inactive(crate_id, &view, d_cfg)
                {
                    return false;
                }
                next_fid = Some(d.file_id as usize);
                if d.parent_def == u32::MAX {
                    break;
                }
                cur_def = d.parent_def as usize;
            }
            match next_fid {
                Some(nf) if nf != cur_fid => cur_fid = nf,
                _ => break,
            }
        }
        true
    }

    /// Return `true` when the leading attributes of an item-level `MACRO_CALL` (`hdr = (start, bang)`)
    /// include a `#[cfg(...)]` predicate that is provably inactive under deterministic Cargo feature
    /// or host-platform predicates (e.g. `#[cfg(feature = "bigdecimal")] test_type!(...)`).
    /// Uses `LexedStr` so comments (`// #[cfg(...)]`) and doc-strings (`#[doc = "#[cfg(...)]"]`)
    /// can never falsely disable an active macro invocation.
    fn is_item_macro_hdr_cfg_inactive(
        &self,
        crate_id: u16,
        file_src: &str,
        hdr: (u32, u32),
    ) -> bool {
        let Some(hdr_txt) = file_src.get(hdr.0 as usize..hdr.1 as usize) else {
            return false;
        };
        if !hdr_txt.contains("cfg") {
            return false;
        }
        let lexed = LexedStr::new(Edition::Edition2024, hdr_txt);
        let mut toks: Vec<(SyntaxKind, usize, usize)> = Vec::new();
        for i in 0..lexed.len() {
            let k = lexed.kind(i);
            if k.is_trivia() || k == SyntaxKind::EOF {
                continue;
            }
            let r = lexed.text_range(i);
            toks.push((k, r.start, r.end));
        }
        let mut i = 0usize;
        while i + 5 < toks.len() {
            if toks[i].0 == SyntaxKind::POUND && toks[i + 1].0 == SyntaxKind::L_BRACK {
                // Find matching `]` for this outer attribute so we never peek inside nested strings/args.
                let mut brack = 1usize;
                let mut attr_end = i + 2;
                while attr_end < toks.len() && brack > 0 {
                    match toks[attr_end].0 {
                        SyntaxKind::L_BRACK => brack += 1,
                        SyntaxKind::R_BRACK => brack -= 1,
                        _ => {}
                    }
                    attr_end += 1;
                }
                if brack != 0 {
                    break;
                }
                // Exact `#[cfg(<expr>)]` form: `#[` `cfg` `(` ... `)` `]`.
                if toks[i + 2].0 == SyntaxKind::IDENT
                    && &hdr_txt[toks[i + 2].1..toks[i + 2].2] == "cfg"
                    && toks.get(i + 3).is_some_and(|t| t.0 == SyntaxKind::L_PAREN)
                    && attr_end >= i + 6
                    && toks[attr_end - 2].0 == SyntaxKind::R_PAREN
                {
                    let inner_start = toks[i + 3].2;
                    let inner_end = toks[attr_end - 2].1;
                    if inner_start <= inner_end {
                        let cfg_inner = hdr_txt[inner_start..inner_end].trim();
                        if self.is_cfg_str_provably_inactive(crate_id, cfg_inner, false) {
                            return true;
                        }
                        if !self.resolver.has_world_cfg()
                            && !cfg_inner.is_empty()
                            && !cfg_str_uses_unknown_tool_atom(cfg_inner)
                            && let Some(shard) = self.cache.get_shard(crate_id)
                        {
                            let view = shard.view();
                            for cid in 1..view.cfgs().len() {
                                let cid16 = cid as u16;
                                let shard_expr = view.cfg_expr(cid16);
                                if (shard_expr == cfg_inner
                                    || rsym_cfg::cfg_strs_equivalent(shard_expr, cfg_inner))
                                    && !self.world.is_cfg_active(crate_id, cid16)
                                {
                                    return true;
                                }
                            }
                        }
                    }
                }
                i = attr_end;
                continue;
            }
            i += 1;
        }
        false
    }

    fn is_cfg_id_provably_inactive(
        &self,
        crate_id: u16,
        view: &rsym_store::ShardSliceView<'_>,
        cfg_id: u16,
    ) -> bool {
        let cfgs = view.cfgs();
        let raw_cfg = cfgs
            .get(cfg_id as usize)
            .map_or("", |&off| view.str_at(off));
        self.is_cfg_str_provably_inactive(crate_id, raw_cfg, true)
    }

    fn is_cfg_str_provably_inactive(
        &self,
        crate_id: u16,
        raw_cfg: &str,
        known_false_in_world: bool,
    ) -> bool {
        if raw_cfg.trim().is_empty() {
            return false;
        }
        if self.resolver.has_world_cfg() {
            return rsym_cfg::split_top_level_semicolons(raw_cfg)
                .into_iter()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .any(|part| {
                    let expr = rsym_cfg::parse_cfg(part);
                    eval_cfg_tri(&expr, &|pred| self.resolver.eval_world_cfg(crate_id, pred))
                        == TriBool::False
                });
        }
        // Fallback when `WorldCfgTable` is absent (e.g. unit test opening world directly):
        // if `world.is_cfg_active` already confirmed this cfg_id is false and no unknown tool
        // atom appears anywhere in it, it is provably inactive.
        known_false_in_world && !cfg_str_uses_unknown_tool_atom(raw_cfg)
    }
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum TriBool {
    True,
    False,
    Unknown,
}

fn is_known_cfg_atom(a: &str) -> bool {
    matches!(
        a,
        "unix" | "windows" | "test" | "debug_assertions" | "doctest" | "docsrs"
    )
}

fn is_known_cfg_kv_key(key: &str) -> bool {
    matches!(
        key,
        "feature"
            | "target_os"
            | "target_arch"
            | "target_family"
            | "target_env"
            | "target_vendor"
            | "target_endian"
            | "target_pointer_width"
            | "target_has_atomic"
            | "target_has_atomic_load_store"
            | "target_has_atomic_equal_alignment"
            | "target_feature"
    )
}

fn eval_cfg_tri<F: Fn(&str) -> Option<bool>>(expr: &rsym_cfg::CfgExpr, eval: &F) -> TriBool {
    match expr {
        rsym_cfg::CfgExpr::True => TriBool::True,
        rsym_cfg::CfgExpr::False => TriBool::False,
        rsym_cfg::CfgExpr::Atom(a) => {
            if !is_known_cfg_atom(a) {
                return TriBool::Unknown;
            }
            match eval(a) {
                Some(true) => TriBool::True,
                Some(false) => TriBool::False,
                None => TriBool::Unknown,
            }
        }
        rsym_cfg::CfgExpr::KeyValue { key, value } => {
            if !is_known_cfg_kv_key(key) {
                return TriBool::Unknown;
            }
            let pred = format!("{key} = \"{value}\"");
            match eval(&pred) {
                Some(true) => TriBool::True,
                Some(false) => TriBool::False,
                None => TriBool::Unknown,
            }
        }
        rsym_cfg::CfgExpr::Not(inner) => match eval_cfg_tri(inner, eval) {
            TriBool::True => TriBool::False,
            TriBool::False => TriBool::True,
            TriBool::Unknown => TriBool::Unknown,
        },
        rsym_cfg::CfgExpr::All(xs) => {
            let mut any_unknown = false;
            for x in xs {
                match eval_cfg_tri(x, eval) {
                    TriBool::False => return TriBool::False,
                    TriBool::Unknown => any_unknown = true,
                    TriBool::True => {}
                }
            }
            if any_unknown {
                TriBool::Unknown
            } else {
                TriBool::True
            }
        }
        rsym_cfg::CfgExpr::Any(xs) => {
            let mut any_unknown = false;
            for x in xs {
                match eval_cfg_tri(x, eval) {
                    TriBool::True => return TriBool::True,
                    TriBool::Unknown => any_unknown = true,
                    TriBool::False => {}
                }
            }
            if any_unknown {
                TriBool::Unknown
            } else {
                TriBool::False
            }
        }
    }
}

fn cfg_str_uses_unknown_tool_atom(raw_cfg: &str) -> bool {
    raw_cfg
        .split(';')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .any(|part| cfg_expr_uses_unknown_tool_atom(&rsym_cfg::parse_cfg(part)))
}

fn cfg_expr_uses_unknown_tool_atom(expr: &rsym_cfg::CfgExpr) -> bool {
    match expr {
        rsym_cfg::CfgExpr::True | rsym_cfg::CfgExpr::False => false,
        rsym_cfg::CfgExpr::Atom(a) => !is_known_cfg_atom(a),
        rsym_cfg::CfgExpr::KeyValue { key, .. } => !is_known_cfg_kv_key(key),
        rsym_cfg::CfgExpr::All(xs) | rsym_cfg::CfgExpr::Any(xs) => {
            xs.iter().any(cfg_expr_uses_unknown_tool_atom)
        }
        rsym_cfg::CfgExpr::Not(inner) => cfg_expr_uses_unknown_tool_atom(inner),
    }
}

/// Returns `true` iff `lhs` of `type Alias<T, U = ...>` declares `param_name` as a type parameter.
fn type_alias_lhs_declares_param(lhs: &str, param_name: &str) -> bool {
    let Some(lt) = lhs.find('<') else {
        return false;
    };
    let Some(gt) = lhs.rfind('>') else {
        return false;
    };
    if gt <= lt + 1 {
        return false;
    }
    let inside = &lhs[lt + 1..gt];
    let mut depth = 0i32;
    let mut start = 0usize;
    let bytes = inside.as_bytes();
    for i in 0..=bytes.len() {
        let ch = bytes.get(i).copied();
        match ch {
            Some(b'<') | Some(b'(') | Some(b'[') => depth += 1,
            Some(b'>') | Some(b')') | Some(b']') => depth = (depth - 1).max(0),
            Some(b',') | None if depth == 0 => {
                let seg = inside[start..i].trim();
                let head = seg
                    .split([':', '=', ' '])
                    .next()
                    .map(strip_raw_ident)
                    .unwrap_or("");
                if head == param_name {
                    return true;
                }
                start = i + 1;
            }
            _ => {}
        }
    }
    false
}

/// Returns `true` iff `src` declares a concrete `struct <ident>` or `enum <ident>` (whole word)
/// and contains neither `type <ident>` nor `as <ident>`, proving `ident` is a file-local ADT
/// (e.g. `TempWs` / `TempDir` in integration test files) rather than a type/import alias.
fn src_declares_concrete_adt_not_alias(src: &str, ident: &str) -> bool {
    if ident.is_empty() {
        return false;
    }
    let has_kw_ident = |kw: &str| -> bool {
        let needle = format!("{kw} {ident}");
        let bytes = src.as_bytes();
        let nb = needle.as_bytes();
        let mut pos = 0usize;
        while pos + nb.len() <= bytes.len() {
            let Some(rel) = src[pos..].find(&needle) else {
                break;
            };
            let s = pos + rel;
            let e = s + nb.len();
            pos = s + 1;
            let prev_ok = s == 0
                || !(bytes[s - 1].is_ascii_alphanumeric()
                    || bytes[s - 1] == b'_'
                    || bytes[s - 1] >= 0x80);
            let next_ok = e == bytes.len()
                || !(bytes[e].is_ascii_alphanumeric() || bytes[e] == b'_' || bytes[e] >= 0x80);
            if prev_ok && next_ok {
                return true;
            }
        }
        false
    };
    (has_kw_ident("struct") || has_kw_ident("enum")) && !has_kw_ident("type") && !has_kw_ident("as")
}

/// Returns `true` iff `body_str` contains `::` followed by whitespace and whole-identifier `ident`
/// (e.g. `Foo::\n    new()`), without tripping on unrelated comments/strings containing `:: `.
/// Scan `src` for string literals that could reference `ident` invisibly to the Rust token index:
/// 1. Attribute string callbacks (e.g. `#[serde(skip_serializing_if = "is_zero_u32")]`,
///    `#[serde(skip_serializing_if = "ExpnGlobals::skip_serializing_if")]`, `#[serde(default = "f")]`);
/// 2. Format-string interpolation placeholders (e.g. `"{MISSING_RUST_SRC_WARNING}"`, `"{:width$}"`).
fn attr_header_is_builtin_non_callback(src: &str, attr_body_start: usize) -> bool {
    let rest = src.get(attr_body_start..).unwrap_or("").trim_start();
    let head_len = rest
        .bytes()
        .take_while(|b| b.is_ascii_alphanumeric() || *b == b'_')
        .count();
    let head = &rest[..head_len];
    matches!(
        head,
        "cfg"
            | "doc"
            | "deprecated"
            | "allow"
            | "warn"
            | "deny"
            | "forbid"
            | "expect"
            | "must_use"
            | "repr"
            | "inline"
            | "cold"
            | "track_caller"
            | "link"
            | "link_name"
            | "link_section"
            | "export_name"
            | "target_feature"
            | "diagnostic"
    )
}

fn is_rust_path_string_value(s: &str) -> bool {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return false;
    }
    for seg in trimmed.split("::") {
        let seg = seg.trim();
        if seg.is_empty() {
            continue;
        }
        let seg = seg.strip_prefix("r#").unwrap_or(seg);
        let mut chars = seg.chars();
        let Some(first) = chars.next() else {
            return false;
        };
        if !(first == '_' || first.is_alphabetic()) {
            return false;
        }
        if !chars.all(|c| c == '_' || c.is_alphanumeric()) {
            return false;
        }
    }
    true
}

fn scan_string_and_attr_ref_candidates(
    src: &str,
    ident: &str,
    attr_only: bool,
    require_qualified_attr: bool,
) -> Vec<(u32, &'static str)> {
    let bytes = src.as_bytes();
    let mut out: Vec<(u32, &'static str)> = Vec::new();
    let mut i = 0usize;
    let mut attr_depth: i32 = 0;
    let mut attr_ignored = false;

    while i < bytes.len() {
        let b = bytes[i];
        // Skip line comments.
        if bytes.get(i..i + 2) == Some(b"//") {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Skip nested block comments.
        if bytes.get(i..i + 2) == Some(b"/*") {
            i += 2;
            let mut depth = 1usize;
            while i + 1 < bytes.len() && depth > 0 {
                if bytes[i] == b'/' && bytes[i + 1] == b'*' {
                    depth += 1;
                    i += 2;
                } else if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            continue;
        }
        // Track attribute bracket depth (`#[...]` / `#![...]`).
        if b == b'#' {
            if bytes.get(i + 1) == Some(&b'[') {
                if attr_depth == 0 {
                    attr_ignored = attr_header_is_builtin_non_callback(src, i + 2);
                }
                attr_depth += 1;
                i += 2;
                continue;
            }
            if bytes.get(i + 1..i + 3) == Some(b"![") {
                if attr_depth == 0 {
                    attr_ignored = attr_header_is_builtin_non_callback(src, i + 3);
                }
                attr_depth += 1;
                i += 3;
                continue;
            }
        }
        if attr_depth > 0 {
            if b == b'[' {
                attr_depth += 1;
                i += 1;
                continue;
            }
            if b == b']' {
                attr_depth = attr_depth.saturating_sub(1);
                if attr_depth == 0 {
                    attr_ignored = false;
                }
                i += 1;
                continue;
            }
        }
        // Skip char/byte literals (`'"'`, `b'"'`, `'\''`, `'['`, `']'`, `'\u{22}'`) cleanly
        // without misclassifying Rust lifetimes (`'a`, `'static`), so `'"'`/`'['`/`']'` never
        // corrupt string or attribute bracket state.
        if b == b'\'' {
            if bytes.get(i + 1) == Some(&b'\\') {
                let mut cur = i + 2;
                while cur < bytes.len() && bytes[cur] != b'\n' {
                    if bytes[cur] == b'\\' {
                        cur = (cur + 2).min(bytes.len());
                        continue;
                    }
                    if bytes[cur] == b'\'' {
                        i = cur + 1;
                        break;
                    }
                    cur += 1;
                }
                if cur < bytes.len() && bytes.get(cur) == Some(&b'\'') {
                    continue;
                }
            } else if let Some(ch) = src.get(i + 1..).and_then(|s| s.chars().next())
                && ch != '\''
                && ch != '\n'
                && bytes.get(i + 1 + ch.len_utf8()) == Some(&b'\'')
            {
                i = i + 1 + ch.len_utf8() + 1;
                continue;
            }
            i += 1;
            continue;
        }
        // Detect raw string literals `r#*"..."#*` as well as `br#*"..."#*` / `cr#*"..."#*`.
        let is_id_byte = |x: u8| x.is_ascii_alphanumeric() || x == b'_' || x >= 0x80;
        let is_raw_str_start = b == b'r'
            && (i == 0
                || !is_id_byte(bytes[i - 1])
                || (matches!(bytes[i - 1], b'b' | b'c') && (i < 2 || !is_id_byte(bytes[i - 2]))));
        if is_raw_str_start {
            let is_byte_or_c_raw = i > 0
                && matches!(bytes[i - 1], b'b' | b'c')
                && (i < 2 || !is_id_byte(bytes[i - 2]));
            let mut k = i + 1;
            let mut hashes = 0usize;
            while bytes.get(k) == Some(&b'#') {
                hashes += 1;
                k += 1;
            }
            if bytes.get(k) == Some(&b'"') {
                let inner_start = k + 1;
                let mut cur = inner_start;
                let mut found_end = None;
                while cur < bytes.len() {
                    if bytes[cur] == b'"' {
                        let mut matched = 0usize;
                        while matched < hashes && bytes.get(cur + 1 + matched) == Some(&b'#') {
                            matched += 1;
                        }
                        if matched == hashes {
                            found_end = Some((cur, cur + 1 + hashes));
                            break;
                        }
                    }
                    cur += 1;
                }
                if let Some((inner_end, next_i)) = found_end {
                    if !is_byte_or_c_raw
                        && (!attr_only || (attr_depth > 0 && !attr_ignored))
                        && !(attr_depth > 0 && attr_ignored)
                    {
                        let inner = &src[inner_start..inner_end];
                        check_string_literal_for_ident_ref(
                            inner,
                            inner_start,
                            ident,
                            attr_depth > 0,
                            require_qualified_attr,
                            &mut out,
                        );
                    }
                    i = next_i;
                    continue;
                }
            }
        }
        // Detect ordinary string literals `"..."` (skipping `b"..."`/`c"..."` payload checks).
        if b == b'"' {
            let is_byte_or_c_str = i > 0
                && matches!(bytes[i - 1], b'b' | b'c')
                && (i < 2 || !is_id_byte(bytes[i - 2]));
            let inner_start = i + 1;
            let mut cur = inner_start;
            while cur < bytes.len() {
                if bytes[cur] == b'\\' {
                    cur = (cur + 2).min(bytes.len());
                    continue;
                }
                if bytes[cur] == b'"' {
                    break;
                }
                cur += 1;
            }
            let inner_end = cur.min(bytes.len());
            if !is_byte_or_c_str
                && inner_end > inner_start
                && (!attr_only || (attr_depth > 0 && !attr_ignored))
                && !(attr_depth > 0 && attr_ignored)
            {
                let inner = &src[inner_start..inner_end];
                check_string_literal_for_ident_ref(
                    inner,
                    inner_start,
                    ident,
                    attr_depth > 0,
                    require_qualified_attr,
                    &mut out,
                );
            }
            i = (inner_end + 1).min(bytes.len());
            continue;
        }
        i += 1;
    }
    out
}

fn check_string_literal_for_ident_ref(
    inner: &str,
    inner_start: usize,
    ident: &str,
    in_attr: bool,
    require_qualified_attr: bool,
    out: &mut Vec<(u32, &'static str)>,
) {
    if !inner.contains(ident) {
        return;
    }
    let bytes = inner.as_bytes();
    let needle = ident.as_bytes();
    let is_ident_byte = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b >= 0x80;

    // 1. Inside non-builtin `#[...]`, a Rust-path-shaped string literal naming `ident` (e.g.
    //    `skip_serializing_if = "is_zero_u32"`, `default = "Foo::bar"`, `with = "hex32"`)
    //    is a proc-macro attribute callback candidate!
    if in_attr {
        if !is_rust_path_string_value(inner) {
            return;
        }
        if require_qualified_attr && !inner.contains("::") {
            return;
        }
        let mut pos = 0usize;
        while pos + needle.len() <= bytes.len() {
            let Some(rel) = inner[pos..].find(ident) else {
                break;
            };
            let idx = pos + rel;
            let end = idx + needle.len();
            let prev_ok = idx == 0 || !is_ident_byte(bytes[idx - 1]);
            let next_ok = end == bytes.len() || !is_ident_byte(bytes[end]);
            if prev_ok && next_ok {
                out.push((
                    (inner_start + idx) as u32,
                    "attr_string_reference_candidate",
                ));
            }
            pos = end;
        }
        return;
    }

    // 2. Outside attributes, scan Rust format-string placeholders `{ident}`, `{ident:...}`,
    //    `{:ident$}`, `{:0ident$}`, `{:.ident$}` (skipping `{{` escapes).
    let mut k = 0usize;
    while k < bytes.len() {
        if bytes[k] == b'{' {
            if bytes.get(k + 1) == Some(&b'{') {
                k += 2;
                continue;
            }
            let open = k + 1;
            let mut close = open;
            while close < bytes.len() && bytes[close] != b'}' {
                close += 1;
            }
            if close >= bytes.len() {
                break;
            }
            let placeholder = &inner[open..close];
            if placeholder.contains(ident) {
                let mut pos = 0usize;
                while pos + needle.len() <= placeholder.len() {
                    let Some(rel) = placeholder[pos..].find(ident) else {
                        break;
                    };
                    let idx = pos + rel;
                    let end = idx + needle.len();
                    let pb = placeholder.as_bytes();
                    let prev_ok = idx == 0 || !is_ident_byte(pb[idx - 1]);
                    let next_ok = end == pb.len() || !is_ident_byte(pb[end]);
                    // Also allow `{:0ident$}` where `0` zero-pad flag precedes the ident.
                    let prev_zero_pad =
                        idx > 0 && pb[idx - 1] == b'0' && pb.get(end) == Some(&b'$');
                    if (prev_ok || prev_zero_pad) && next_ok {
                        out.push((
                            (inner_start + open + idx) as u32,
                            "format_string_reference_candidate",
                        ));
                    }
                    pos = end;
                }
            }
            k = close + 1;
            continue;
        }
        k += 1;
    }
}

/// Detect `::` followed by optional whitespace (ASCII or Unicode, e.g. U+0085)/comments and
/// optional `r#` before `ident` (e.g. `S::/* comment */make()`, `S::r#make()`, `S::\n    make()`).
fn body_has_spaced_colon2_ident(body_str: &str, ident: &str) -> bool {
    if ident.is_empty() {
        return false;
    }
    let bytes = body_str.as_bytes();
    let ident_b = ident.as_bytes();
    let mut pos = 0usize;
    while pos + 2 < bytes.len() {
        let Some(rel) = body_str[pos..].find("::") else {
            break;
        };
        let mut cur = pos + rel + 2;
        pos = cur;
        let trivia_start = cur;
        loop {
            while let Some(ch) = body_str.get(cur..).and_then(|s| s.chars().next()) {
                // Match Rust's Pattern_White_Space (including U+200E / U+200F recognized by
                // `rsym-parser/src/frontmatter.rs`, which `char::is_whitespace` excludes).
                if ch.is_whitespace() || matches!(ch, '\u{200E}' | '\u{200F}') {
                    cur += ch.len_utf8();
                } else {
                    break;
                }
            }
            if bytes.get(cur..cur + 2) == Some(b"//") {
                cur += 2;
                while cur < bytes.len() && bytes[cur] != b'\n' {
                    cur += 1;
                }
                continue;
            }
            if bytes.get(cur..cur + 2) == Some(b"/*") {
                cur += 2;
                let mut depth = 1usize;
                while cur + 1 < bytes.len() && depth > 0 {
                    if bytes[cur] == b'/' && bytes[cur + 1] == b'*' {
                        depth += 1;
                        cur += 2;
                    } else if bytes[cur] == b'*' && bytes[cur + 1] == b'/' {
                        depth -= 1;
                        cur += 2;
                    } else {
                        cur += 1;
                    }
                }
                continue;
            }
            break;
        }
        let has_raw = bytes.get(cur..cur + 2) == Some(b"r#");
        if cur == trivia_start && !has_raw {
            continue;
        }
        let after_raw = if has_raw { cur + 2 } else { cur };
        if bytes
            .get(after_raw..after_raw + ident_b.len())
            .is_some_and(|sl| sl == ident_b)
        {
            let next = bytes.get(after_raw + ident_b.len()).copied();
            if next.is_none_or(|b| !(b.is_ascii_alphanumeric() || b == b'_' || b >= 0x80)) {
                return true;
            }
        }
    }
    false
}
