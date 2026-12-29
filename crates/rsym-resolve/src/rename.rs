//! Fail-closed cross-file workspace symbol rename (`textDocument/prepareRename` & `textDocument/rename`).
//!
//! Local variables, parameters, pattern bindings, and loop labels are always handled first by the
//! fast single-function local rename engine (`locals.rs`). For non-local workspace items
//! (`struct`, `enum`, `union`, `trait`, `fn`, `method`, `const`, `static`, `type`, `field`,
//! `variant`, inline `mod`), rsym runs an unlimited workspace reference scan (`find_refs`) and
//! **fails closed** whenever:
//! - the target is defined outside the workspace (external dependency or sysroot `std`/`core`),
//! - the target is a `macro_rules!`, macro-generated item, or out-of-line module (`mod foo;`),
//! - the reference scan reports ANY `incomplete` reason (e.g. `oversized_body`, `stale_source`,
//!   unexpanded macro, canceled) or `truncated == true`,
//! - target resolution is not `Exact`/`Inferred` (refuses `Ambiguous`/`Fallback`),
//! - any reference span's text does not match the old identifier (aliasing / macro call site),
//! - a sibling item with `new_name` already exists in the same owning scope and namespace, or
//! - a struct field shorthand has a `mut`/`ref` binding modifier that cannot be safely rewritten.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use rsym_parser::{Edition, LexedStr, SyntaxKind};
use rsym_store::{DefKind, canonicalize_clean};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::cursor::token_byte_span_at;
use crate::engine::{EphemeralLineCache, NavEngine};
use crate::locals::{LocalRenameOutcome, LocalRenamePrepare, is_valid_rust_local_ident};
use crate::overlay::{DirtyOverlay, is_overlay_def};
use crate::refs::find_def_name_byte_span;
use crate::sig::parse_impl_header;
use crate::types::{GlobalDefId, ResolutionConfidence, ResolvedDef, is_synthetic_local_def};

/// Single byte-span text edit targeting a workspace file during cross-file rename.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkspaceRenameEdit {
    pub file: PathBuf,
    pub byte_start: u32,
    pub byte_len: u32,
    pub new_text: String,
}

/// Fail-closed outcome of `textDocument/rename`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WorkspaceRenameOutcome {
    /// Verified, non-overlapping, deterministically sorted multi-file edits.
    Edits(Vec<WorkspaceRenameEdit>),
    /// Safely refused with a clear user-facing diagnostic reason.
    Refused(String),
    /// Cursor is not positioned on a renameable symbol.
    NotRenameable,
}

enum TargetEligibility {
    Eligible {
        def: Box<ResolvedDef>,
        lifted_to_trait: bool,
        tok_start: u32,
        tok_len: u32,
        placeholder: String,
    },
    Refused(String),
    NotRenameable,
}

enum TraitImplLift {
    NotTraitImpl,
    Lifted(ResolvedDef),
    Refused(String),
}

fn strip_raw_prefix(ident: &str) -> &str {
    ident.strip_prefix("r#").unwrap_or(ident)
}

fn is_disallowed_cursor_token(tok: &str) -> bool {
    matches!(tok, "self" | "Self" | "crate" | "super" | "_")
}

fn is_inline_module_def(def_src: &str, byte_start: u32, byte_len: u32) -> bool {
    let start = (byte_start as usize).min(def_src.len());
    let end = (byte_start.saturating_add(byte_len) as usize).min(def_src.len());
    if start >= end || !def_src.is_char_boundary(start) || !def_src.is_char_boundary(end) {
        return false;
    }
    let slice = &def_src[start..end];
    let lexed = LexedStr::new(Edition::Edition2024, slice);
    let mut brack_depth = 0i32;
    let mut paren_depth = 0i32;
    for i in 0..lexed.len() {
        match lexed.kind(i) {
            SyntaxKind::WHITESPACE | SyntaxKind::COMMENT => continue,
            SyntaxKind::L_BRACK => brack_depth += 1,
            SyntaxKind::R_BRACK => brack_depth = (brack_depth - 1).max(0),
            SyntaxKind::L_PAREN => paren_depth += 1,
            SyntaxKind::R_PAREN => paren_depth = (paren_depth - 1).max(0),
            SyntaxKind::L_CURLY if brack_depth == 0 && paren_depth == 0 => return true,
            SyntaxKind::SEMICOLON if brack_depth == 0 && paren_depth == 0 => return false,
            _ => {}
        }
    }
    false
}

fn kind_is_type_ns(kind: DefKind) -> bool {
    matches!(
        kind,
        DefKind::Struct
            | DefKind::Enum
            | DefKind::Union
            | DefKind::Trait
            | DefKind::TypeAlias
            | DefKind::Module
    )
}

fn kind_is_value_ns(kind: DefKind) -> bool {
    matches!(
        kind,
        DefKind::Fn | DefKind::Const | DefKind::Static | DefKind::Variant
    )
}

fn kinds_can_collide(a: DefKind, b: DefKind) -> bool {
    if a == DefKind::Field || b == DefKind::Field {
        return a == b;
    }
    if a == DefKind::Variant || b == DefKind::Variant {
        return a == b;
    }
    (kind_is_type_ns(a) && kind_is_type_ns(b)) || (kind_is_value_ns(a) && kind_is_value_ns(b))
}

fn def_kind_from_str(k: &str) -> Option<DefKind> {
    match k {
        "struct" => Some(DefKind::Struct),
        "enum" => Some(DefKind::Enum),
        "union" => Some(DefKind::Union),
        "trait" => Some(DefKind::Trait),
        "fn" | "method" => Some(DefKind::Fn),
        "const" => Some(DefKind::Const),
        "static" => Some(DefKind::Static),
        "type" => Some(DefKind::TypeAlias),
        "field" => Some(DefKind::Field),
        "variant" => Some(DefKind::Variant),
        "mod" => Some(DefKind::Module),
        _ => None,
    }
}

/// Inspect surrounding syntax of a field reference to determine whether it is a struct literal /
/// pattern shorthand (`Foo { x }` / `Foo { x, }`) vs explicit `Foo { x: val }` / `obj.x`.
enum FieldEditStyle {
    Plain,
    Shorthand,
    UnsafeShorthandModifier,
}

fn classify_field_reference(src: &str, start: usize, end: usize) -> FieldEditStyle {
    // Lex the prefix `[..start]` and a bounded suffix `[end..]` so comments, attributes,
    // raw identifiers, and enclosing delimiter types (`{` vs `(`) are handled accurately.
    let after_end = end.saturating_add(256).min(src.len());
    let mut after_end_cb = after_end;
    while after_end_cb < src.len() && !src.is_char_boundary(after_end_cb) {
        after_end_cb += 1;
    }
    let after_lex = LexedStr::new(Edition::Edition2024, &src[end..after_end_cb]);
    let mut next_kind = None;
    for i in 0..after_lex.len() {
        let k = after_lex.kind(i);
        if matches!(k, SyntaxKind::WHITESPACE | SyntaxKind::COMMENT) {
            continue;
        }
        next_kind = Some(k);
        break;
    }
    if next_kind == Some(SyntaxKind::COLON) {
        // Explicit `field: expr` / `field: pat` or field declaration `pub field: Ty`.
        return FieldEditStyle::Plain;
    }

    let before_lex = LexedStr::new(Edition::Edition2024, &src[..start]);
    let mut prev_kind = None;
    let mut delim_stack: Vec<SyntaxKind> = Vec::new();
    for i in 0..before_lex.len() {
        let k = before_lex.kind(i);
        if matches!(k, SyntaxKind::WHITESPACE | SyntaxKind::COMMENT) {
            continue;
        }
        prev_kind = Some(k);
        match k {
            SyntaxKind::L_CURLY | SyntaxKind::L_PAREN | SyntaxKind::L_BRACK => {
                delim_stack.push(k);
            }
            SyntaxKind::R_CURLY if delim_stack.last() == Some(&SyntaxKind::L_CURLY) => {
                delim_stack.pop();
            }
            SyntaxKind::R_PAREN if delim_stack.last() == Some(&SyntaxKind::L_PAREN) => {
                delim_stack.pop();
            }
            SyntaxKind::R_BRACK if delim_stack.last() == Some(&SyntaxKind::L_BRACK) => {
                delim_stack.pop();
            }
            _ => {}
        }
    }
    if matches!(prev_kind, Some(SyntaxKind::DOT | SyntaxKind::COLON2)) {
        // Field access `obj.field` or qualified path.
        return FieldEditStyle::Plain;
    }
    if matches!(prev_kind, Some(SyntaxKind::MUT_KW | SyntaxKind::REF_KW)) {
        return FieldEditStyle::UnsafeShorthandModifier;
    }
    // Struct literal / pattern shorthand: `Foo { x }` or `Foo { x, }` ONLY inside `{ ... }`
    // (never inside `offset_of!(Foo, x,)` or parenthesized argument lists).
    if matches!(next_kind, Some(SyntaxKind::COMMA | SyntaxKind::R_CURLY))
        && delim_stack.last() == Some(&SyntaxKind::L_CURLY)
    {
        return FieldEditStyle::Shorthand;
    }
    FieldEditStyle::Plain
}

fn loc_cache_from_overlay(overlay: Option<&DirtyOverlay>) -> EphemeralLineCache {
    let Some(ov) = overlay else {
        return EphemeralLineCache::default();
    };
    let mut map: FxHashMap<PathBuf, Arc<str>> = FxHashMap::default();
    for of in ov.all_files() {
        let canon = canonicalize_clean(&of.path);
        map.insert(of.path.clone(), Arc::clone(&of.src));
        map.insert(canon, Arc::clone(&of.src));
    }
    if map.is_empty() {
        EphemeralLineCache::default()
    } else {
        EphemeralLineCache::with_open_texts(Arc::new(map))
    }
}

impl NavEngine {
    /// Returns the name of a reachable workspace `macro_rules!` / `macro` definition whose
    /// expansion template (`=> ...`) references `target_name` via a qualified path (`::$name`,
    /// `$crate::...::$name`) or type/trait/import position (`impl $name`, `for $name`, `: $name`,
    /// `-> $name`, `use ...::$name`), excluding macro metavariables (`$name`).
    fn symbol_referenced_in_macro_rules_template(
        &self,
        target_def: &ResolvedDef,
        target_name: &str,
        overlay: Option<&DirtyOverlay>,
        loc_cache: &mut EphemeralLineCache,
    ) -> Option<String> {
        if target_name.is_empty() {
            return None;
        }
        let num_ws = self.world.header().num_ws_crates as usize;
        let crates = self.world.crates();
        let target_crate_name = self.world.crate_name(target_def.crate_id);
        let is_foreign_root = |macro_crate: u16, root_seg: &str| -> bool {
            if matches!(root_seg, "$crate" | "crate" | "self" | "super")
                || root_seg == target_crate_name
            {
                return false;
            }
            if matches!(root_seg, "std" | "core" | "alloc" | "proc_macro") {
                return true;
            }
            self.world.crate_deps(macro_crate).iter().any(|dep| {
                usize::from(dep.to_crate) >= num_ws
                    && (self.world.str_at(dep.extern_name_off) == root_seg
                        || self.world.crate_name(dep.to_crate) == root_seg)
            })
        };
        if let Some(ov) = overlay {
            for of in ov.all_files() {
                if usize::from(of.crate_id) >= num_ws {
                    continue;
                }
                if of.crate_id != target_def.crate_id
                    && !self.world.crate_reaches(target_def.crate_id, of.crate_id)
                {
                    continue;
                }
                if !of.src.contains(target_name) {
                    continue;
                }
                for d in &of.defs {
                    if !matches!(d.kind, DefKind::MacroRules | DefKind::MacroDef) {
                        continue;
                    }
                    let s = (d.span_start as usize).min(of.src.len());
                    let e = d
                        .span_start
                        .saturating_add(d.span_len)
                        .min(of.src.len() as u32) as usize;
                    if let Some(slice) = of.src.get(s..e)
                        && slice.contains(target_name)
                        && macro_rules_template_mentions_symbol(slice, target_name, |root| {
                            is_foreign_root(of.crate_id, root)
                        })
                    {
                        return Some(d.name.clone());
                    }
                }
            }
        }
        for cid in 0..num_ws.min(crates.len()) {
            let cid_u16 = cid as u16;
            if cid_u16 != target_def.crate_id
                && !self.world.crate_reaches(target_def.crate_id, cid_u16)
            {
                continue;
            }
            let Some(shard) = self.cache.get_shard(cid_u16) else {
                continue;
            };
            let view = shard.view();
            for drec in view.defs() {
                let dk = rsym_store::unpack_kind(drec.kind_flags);
                if !matches!(dk, DefKind::MacroRules | DefKind::MacroDef) {
                    continue;
                }
                if overlay.is_some_and(|ov| ov.is_file_dirty(cid_u16, drec.file_id)) {
                    continue;
                }
                let (dcfg, _) = view.def_sig(drec);
                if !self.world.is_cfg_active(cid_u16, dcfg) {
                    continue;
                }
                if drec.span_len == 0 || drec.span_len > 256 * 1024 {
                    continue;
                }
                let fpath = view.file_path(drec.file_id);
                let Some((text, _)) = loc_cache.get_or_load(fpath) else {
                    continue;
                };
                let s = (drec.span_start as usize).min(text.len());
                let e = drec
                    .span_start
                    .saturating_add(drec.span_len)
                    .min(text.len() as u32) as usize;
                let Some(slice) = text.get(s..e) else {
                    continue;
                };
                if !slice.contains(target_name) {
                    continue;
                }
                if macro_rules_template_mentions_symbol(slice, target_name, |root| {
                    is_foreign_root(cid_u16, root)
                }) {
                    return Some(view.def_name(drec).to_owned());
                }
            }
        }
        None
    }

    fn read_file_text_for_rename(
        &self,
        path: &Path,
        cursor_path: &Path,
        src_override: Option<&str>,
        overlay: Option<&DirtyOverlay>,
        text_cache: &mut FxHashMap<PathBuf, String>,
    ) -> Option<String> {
        let canon = canonicalize_clean(path);
        if let Some(cached) = text_cache.get(&canon) {
            return Some(cached.clone());
        }
        if let Some(s) = src_override
            && canonicalize_clean(cursor_path) == canon
        {
            text_cache.insert(canon, s.to_owned());
            return Some(s.to_owned());
        }
        if let Some(ov) = overlay
            && let Some(of) = ov.find_by_path(&canon).or_else(|| ov.find_by_path(path))
        {
            let txt = of.src.to_string();
            text_cache.insert(canon, txt.clone());
            return Some(txt);
        }
        let txt = fs::read_to_string(&canon)
            .or_else(|_| fs::read_to_string(path))
            .ok()?;
        text_cache.insert(canon, txt.clone());
        Some(txt)
    }

    fn check_cross_file_rename_target(
        &self,
        file: &Path,
        byte_offset: u32,
        src: &str,
        overlay: Option<&DirtyOverlay>,
        text_cache: &mut FxHashMap<PathBuf, String>,
    ) -> TargetEligibility {
        let Some((tok_s, tok_e)) = token_byte_span_at(src, byte_offset) else {
            return TargetEligibility::NotRenameable;
        };
        let (ts, te) = (tok_s as usize, tok_e as usize);
        if ts >= te || te > src.len() || !src.is_char_boundary(ts) || !src.is_char_boundary(te) {
            return TargetEligibility::NotRenameable;
        }
        let tok_raw = &src[ts..te];
        let tok_clean = strip_raw_prefix(tok_raw);
        if is_disallowed_cursor_token(tok_raw) || !is_valid_rust_local_ident(tok_raw) {
            return TargetEligibility::NotRenameable;
        }

        let gdef_src = if overlay.is_some() { Some(src) } else { None };
        let defs = match self.goto_def_with_overlay(file, byte_offset, gdef_src, overlay) {
            Ok(d) => d,
            Err(_) => return TargetEligibility::NotRenameable,
        };
        if defs.is_empty() {
            return TargetEligibility::NotRenameable;
        }
        if defs.len() > 1 {
            return TargetEligibility::Refused(
                "refused cross-file rename: ambiguous symbol target".to_owned(),
            );
        }
        let mut def = defs.into_iter().next().unwrap();
        if is_synthetic_local_def(def.local_def) {
            return TargetEligibility::NotRenameable;
        }

        let num_ws = self.world.header().num_ws_crates;
        if u32::from(def.crate_id) >= num_ws {
            return TargetEligibility::Refused(format!(
                "cannot rename external symbol `{}` from crate `{}`",
                def.name, def.crate_name
            ));
        }

        // If cursor resolved to a method/assoc-type/const inside `impl Trait for T`, check whether
        // the implemented trait is external (refuse), unresolved (fail closed), or workspace (lift).
        let mut lifted_to_trait = false;
        if matches!(def.kind.as_str(), "method" | "fn" | "type" | "const") {
            match self.lift_impl_item_to_trait_def(&def, overlay) {
                TraitImplLift::NotTraitImpl => {}
                TraitImplLift::Refused(reason) => return TargetEligibility::Refused(reason),
                TraitImplLift::Lifted(lifted) => {
                    if u32::from(lifted.crate_id) >= num_ws {
                        return TargetEligibility::Refused(format!(
                            "cannot rename implementation of external trait item `{}` from crate `{}`",
                            lifted.name, lifted.crate_name
                        ));
                    }
                    def = lifted;
                    lifted_to_trait = true;
                }
            }
        }

        if matches!(def.kind.as_str(), "macro_rules" | "macro") {
            return TargetEligibility::Refused(
                "cross-file rename of macros is disabled to avoid unsound macro expansion edits"
                    .to_owned(),
            );
        }
        if def_kind_from_str(&def.kind).is_none() {
            return TargetEligibility::NotRenameable;
        }

        // Cursor token must match the target definition's name (fail closed on `use Foo as Bar`
        // aliases or `Self`!).
        if strip_raw_prefix(&def.name) != tok_clean {
            return TargetEligibility::Refused(format!(
                "refused cross-file rename: cursor token `{tok_raw}` does not match target name `{}` (possible alias)",
                def.name
            ));
        }

        let def_path = PathBuf::from(&def.location.file);
        let Some(def_src) =
            self.read_file_text_for_rename(&def_path, file, Some(src), overlay, text_cache)
        else {
            return TargetEligibility::Refused(format!(
                "refused cross-file rename: cannot read definition file `{}`",
                def.location.file
            ));
        };

        if def.kind == "mod"
            && !is_inline_module_def(&def_src, def.location.byte_start, def.location.byte_len)
        {
            return TargetEligibility::Refused(
                "cannot rename out-of-line module without moving its source file".to_owned(),
            );
        }

        // Definition's identifier must genuinely exist in source at its recorded span (rejects
        // macro-generated definitions whose span points at a macro invocation).
        if find_def_name_byte_span(
            &def_src,
            def.location.byte_start,
            def.location.byte_len,
            &def.name,
        )
        .is_none()
        {
            return TargetEligibility::Refused(format!(
                "cannot rename macro-generated item `{}`",
                def.name
            ));
        }

        TargetEligibility::Eligible {
            def: Box::new(def),
            lifted_to_trait,
            tok_start: tok_s,
            tok_len: tok_e - tok_s,
            placeholder: tok_raw.to_owned(),
        }
    }

    /// If `def` is an associated item inside `impl Trait for Type`, resolve the corresponding
    /// item declared in `Trait` via the resolver's overlay-aware trait-item lookup. Fails closed
    /// whenever the enclosing `impl` is a trait impl whose trait cannot be resolved.
    fn lift_impl_item_to_trait_def(
        &self,
        def: &ResolvedDef,
        overlay: Option<&DirtyOverlay>,
    ) -> TraitImplLift {
        let gid = GlobalDefId {
            crate_id: def.crate_id,
            local_def: def.local_def,
        };
        let Some(info) = self.resolver.def_info(gid, overlay) else {
            return TraitImplLift::NotTraitImpl;
        };
        let Some(parent_gid) = info.parent_def else {
            return TraitImplLift::NotTraitImpl;
        };
        let Some(parent_info) = self.resolver.def_info(parent_gid, overlay) else {
            return TraitImplLift::NotTraitImpl;
        };
        if parent_info.kind != DefKind::Impl {
            return TraitImplLift::NotTraitImpl;
        }
        let hdr = parse_impl_header(&parent_info.signature);
        if hdr.trait_path.is_none() {
            return TraitImplLift::NotTraitImpl;
        }
        let Some(trait_item_gid) = self.resolver.resolve_trait_item_for_impl_item(gid, overlay)
        else {
            return TraitImplLift::Refused(format!(
                "refused cross-file rename: cannot verify trait declaration for impl item `{}`",
                def.name
            ));
        };
        let mut loc_cache = loc_cache_from_overlay(overlay);
        let Some(resolved) =
            self.resolve_def_by_id_with_overlay(trait_item_gid, overlay, &mut loc_cache)
        else {
            return TraitImplLift::Refused(format!(
                "refused cross-file rename: cannot load trait declaration for impl item `{}`",
                def.name
            ));
        };
        TraitImplLift::Lifted(resolved)
    }

    /// Check whether `new_name` already collides with an active sibling definition in the same
    /// owning scope (module, struct, enum, trait, or impl block) and namespace.
    fn check_owning_scope_collision(
        &self,
        target: &ResolvedDef,
        new_name: &str,
        overlay: Option<&DirtyOverlay>,
    ) -> Option<String> {
        let target_kind = def_kind_from_str(&target.kind)?;
        let gid = GlobalDefId {
            crate_id: target.crate_id,
            local_def: target.local_def,
        };
        let shard = self.cache.get_shard(gid.crate_id)?;
        let view = shard.view();

        let (parent_def, owner_mod) = if is_overlay_def(gid.local_def) {
            let (of, od) = overlay.and_then(|ov| ov.get_def(gid))?;
            let pdef = od
                .parent_overlay
                .map_or(u32::MAX, |p| of.global_def_id(p).local_def);
            (pdef, of.owning_mod)
        } else {
            let rec = view.defs().get(gid.local_def as usize)?;
            let f_mod = view
                .files()
                .get(rec.file_id as usize)
                .map_or(crate::module_tree::MOD_ROOT, |f| f.parent_mod_def);
            (rec.parent_def, f_mod)
        };

        let check_sibling = |sib_local: u32, sib_name: &str, sib_kind: DefKind| -> Option<String> {
            if sib_local == gid.local_def {
                return None;
            }
            if strip_raw_prefix(sib_name) == strip_raw_prefix(new_name)
                && kinds_can_collide(target_kind, sib_kind)
            {
                return Some(format!(
                    "cannot rename `{}` to `{new_name}`: a `{}` named `{new_name}` already exists in this scope",
                    target.name,
                    sib_kind.as_str()
                ));
            }
            None
        };

        // If `target` is an inherent associated item (`impl Foo { fn a }`), collect ALL inherent
        // `impl Foo` parent IDs in the same crate so collisions across split `impl` blocks are caught.
        let mut matching_impl_parents: FxHashSet<u32> = FxHashSet::default();
        if parent_def != u32::MAX {
            matching_impl_parents.insert(parent_def);
            let parent_gid = GlobalDefId {
                crate_id: gid.crate_id,
                local_def: parent_def,
            };
            if let Some(pinfo) = self.resolver.def_info(parent_gid, overlay)
                && pinfo.kind == DefKind::Impl
            {
                let phdr = parse_impl_header(&pinfo.signature);
                if phdr.trait_path.is_none() && !phdr.self_type_head.is_empty() {
                    let target_head = phdr.self_type_head;
                    for (idx, d) in view.defs().iter().enumerate() {
                        if let Some(ov) = overlay
                            && ov.is_file_dirty(gid.crate_id, d.file_id)
                        {
                            continue;
                        }
                        if rsym_store::unpack_kind(d.kind_flags) != DefKind::Impl {
                            continue;
                        }
                        let (cfg_id, sig) = view.def_sig(d);
                        if !self.world.is_cfg_active(gid.crate_id, cfg_id) {
                            continue;
                        }
                        let h = parse_impl_header(sig);
                        if h.trait_path.is_none() && h.self_type_head == target_head {
                            matching_impl_parents.insert(idx as u32);
                        }
                    }
                    if let Some(ov) = overlay {
                        for of in ov.all_files() {
                            if of.crate_id != gid.crate_id {
                                continue;
                            }
                            for (di, od) in of.defs.iter().enumerate() {
                                if od.kind != DefKind::Impl {
                                    continue;
                                }
                                let h = parse_impl_header(&od.signature);
                                if h.trait_path.is_none() && h.self_type_head == target_head {
                                    matching_impl_parents
                                        .insert(of.global_def_id(di as u32).local_def);
                                }
                            }
                        }
                    }
                }
            }
        }

        // 1. Check disk shard siblings (skipping files shadowed by dirty overlay).
        let defs = view.defs();
        let files = view.files();
        for (idx, d) in defs.iter().enumerate() {
            if let Some(ov) = overlay
                && ov.is_file_dirty(gid.crate_id, d.file_id)
            {
                continue;
            }
            let (cfg_id, _) = view.def_sig(d);
            if !self.world.is_cfg_active(gid.crate_id, cfg_id) {
                continue;
            }
            let same_scope = if parent_def != u32::MAX {
                matching_impl_parents.contains(&d.parent_def)
            } else {
                d.parent_def == u32::MAX
                    && files
                        .get(d.file_id as usize)
                        .is_some_and(|f| f.parent_mod_def == owner_mod)
            };
            if !same_scope {
                continue;
            }
            let skind = rsym_store::unpack_kind(d.kind_flags);
            let sname = view.str_at(d.name_off);
            if let Some(msg) = check_sibling(idx as u32, sname, skind) {
                return Some(msg);
            }
        }

        // 2. Check dirty overlay siblings in the same crate/scope.
        if let Some(ov) = overlay {
            for of in ov.all_files() {
                if of.crate_id != gid.crate_id {
                    continue;
                }
                for (di, od) in of.defs.iter().enumerate() {
                    let od_parent = od
                        .parent_overlay
                        .map_or(u32::MAX, |p| of.global_def_id(p).local_def);
                    let same_scope = if parent_def != u32::MAX {
                        matching_impl_parents.contains(&od_parent)
                    } else {
                        od_parent == u32::MAX && of.owning_mod == owner_mod
                    };
                    if !same_scope {
                        continue;
                    }
                    let od_local = of.global_def_id(di as u32).local_def;
                    if let Some(msg) = check_sibling(od_local, &od.name, od.kind) {
                        return Some(msg);
                    }
                }
            }
        }
        None
    }

    /// LSP `textDocument/prepareRename`: tries fast local rename first, then checks fail-closed
    /// cross-file workspace item eligibility.
    pub fn prepare_workspace_rename_with_overlay(
        &self,
        file: &Path,
        byte_offset: u32,
        src_override: Option<&str>,
        overlay: Option<&DirtyOverlay>,
    ) -> io::Result<Option<LocalRenamePrepare>> {
        if let Some(local) =
            self.prepare_local_rename_with_overlay(file, byte_offset, src_override, overlay)?
        {
            return Ok(Some(local));
        }
        let loaded = self.resolve_file_overlay(file, src_override, overlay)?;
        let mut text_cache = FxHashMap::default();
        match self.check_cross_file_rename_target(
            &loaded.resolved_path,
            byte_offset,
            &loaded.src,
            loaded.overlay(),
            &mut text_cache,
        ) {
            TargetEligibility::Eligible {
                tok_start,
                tok_len,
                placeholder,
                ..
            } => Ok(Some(LocalRenamePrepare {
                byte_start: tok_start,
                byte_len: tok_len,
                placeholder,
            })),
            TargetEligibility::Refused(_) | TargetEligibility::NotRenameable => Ok(None),
        }
    }

    /// LSP `textDocument/rename`: handles local variables first, then performs fail-closed
    /// cross-file workspace symbol rename backed by unlimited `find_refs`.
    pub fn workspace_rename_checked_with_overlay(
        &self,
        file: &Path,
        byte_offset: u32,
        new_name: &str,
        src_override: Option<&str>,
        overlay: Option<&DirtyOverlay>,
        cancel: Option<&AtomicBool>,
    ) -> io::Result<WorkspaceRenameOutcome> {
        if !is_valid_rust_local_ident(new_name) {
            return Ok(WorkspaceRenameOutcome::Refused(format!(
                "invalid Rust identifier for rename: `{new_name}`"
            )));
        }

        let (crate_id, file_id, resolved_path) = self.locate_file(file)?;
        match self.local_rename_checked_with_overlay(
            &resolved_path,
            byte_offset,
            new_name,
            src_override,
            overlay,
        )? {
            LocalRenameOutcome::Edits(local_edits) => {
                let edits = local_edits
                    .into_iter()
                    .map(|e| WorkspaceRenameEdit {
                        file: resolved_path.clone(),
                        byte_start: e.byte_start,
                        byte_len: e.byte_len,
                        new_text: e.new_text,
                    })
                    .collect();
                return Ok(WorkspaceRenameOutcome::Edits(edits));
            }
            LocalRenameOutcome::BindingConflict(reason) => {
                return Ok(WorkspaceRenameOutcome::Refused(reason));
            }
            LocalRenameOutcome::InvalidIdent => {
                return Ok(WorkspaceRenameOutcome::Refused(format!(
                    "invalid Rust identifier for rename: `{new_name}`"
                )));
            }
            LocalRenameOutcome::NotLocal => {}
        }

        let loaded = self.resolve_loaded_file_overlay(
            crate_id,
            file_id,
            resolved_path,
            src_override,
            overlay,
        )?;
        let resolved_path = &loaded.resolved_path;
        let src: &str = &loaded.src;
        let eff_overlay = loaded.overlay();
        let mut text_cache: FxHashMap<PathBuf, String> = FxHashMap::default();
        let (target_def, lifted_to_trait) = match self.check_cross_file_rename_target(
            resolved_path,
            byte_offset,
            src,
            eff_overlay,
            &mut text_cache,
        ) {
            TargetEligibility::Eligible {
                def,
                lifted_to_trait,
                ..
            } => (*def, lifted_to_trait),
            TargetEligibility::Refused(reason) => {
                return Ok(WorkspaceRenameOutcome::Refused(reason));
            }
            TargetEligibility::NotRenameable => {
                return Ok(WorkspaceRenameOutcome::NotRenameable);
            }
        };

        if strip_raw_prefix(&target_def.name) == strip_raw_prefix(new_name) {
            return Ok(WorkspaceRenameOutcome::Edits(Vec::new()));
        }

        // Check owning-scope name collision before scanning workspace.
        if let Some(conflict) =
            self.check_owning_scope_collision(&target_def, new_name, eff_overlay)
        {
            return Ok(WorkspaceRenameOutcome::Refused(conflict));
        }

        // Unlimited workspace reference scan (`limit = 0`). When targeting a workspace trait item
        // (either lifted from `impl Trait for Type` or resolved directly via `goto_def` jumping
        // from an `impl` override to the trait declaration), scan directly for the trait item
        // `GlobalDefId` so the trait decl, all workspace impl overrides, and all call sites update!
        let target_gid = GlobalDefId {
            crate_id: target_def.crate_id,
            local_def: target_def.local_def,
        };
        let target_is_trait_member = self
            .resolver
            .def_info(target_gid, eff_overlay)
            .and_then(|info| info.parent_def)
            .and_then(|pid| self.resolver.def_info(pid, eff_overlay))
            .is_some_and(|pinfo| pinfo.kind == DefKind::Trait);
        let mut loc_cache = loc_cache_from_overlay(eff_overlay);
        let report = if lifted_to_trait || target_is_trait_member {
            self.find_refs_for_def_with_overlay_cancel(
                target_gid,
                eff_overlay,
                0,
                cancel,
                false,
                &mut loc_cache,
            )?
        } else {
            self.find_refs_with_overlay_cancel_opts(
                resolved_path,
                byte_offset,
                src_override,
                eff_overlay,
                0,
                cancel,
                false,
                &mut loc_cache,
            )?
        };

        // Strict fail-closed honesty & completeness checks.
        if report.truncated {
            return Ok(WorkspaceRenameOutcome::Refused(
                "refused cross-file rename: reference scan was truncated".to_owned(),
            ));
        }
        if !report.incomplete.is_empty() {
            return Ok(WorkspaceRenameOutcome::Refused(format!(
                "refused cross-file rename: incomplete reference scan ({})",
                report.incomplete.join(", ")
            )));
        }
        if !matches!(
            report.confidence,
            Some(ResolutionConfidence::Exact | ResolutionConfidence::Inferred)
        ) {
            return Ok(WorkspaceRenameOutcome::Refused(
                "refused cross-file rename: target resolution is not exact".to_owned(),
            ));
        }
        let Some(ref rep_target) = report.target else {
            return Ok(WorkspaceRenameOutcome::Refused(
                "refused cross-file rename: could not resolve target symbol".to_owned(),
            ));
        };
        let num_ws = self.world.header().num_ws_crates;
        if u32::from(rep_target.crate_id) >= num_ws {
            return Ok(WorkspaceRenameOutcome::Refused(format!(
                "cannot rename external symbol `{}` from crate `{}`",
                rep_target.name, rep_target.crate_name
            )));
        }
        if rep_target.crate_id != target_def.crate_id
            || rep_target.local_def != target_def.local_def
        {
            return Ok(WorkspaceRenameOutcome::Refused(
                "refused cross-file rename: inconsistent target resolution between definition and reference scan"
                    .to_owned(),
            ));
        }

        let old_name_clean = strip_raw_prefix(&target_def.name);
        let is_field = target_def.kind == "field";

        // Refuse cross-file rename when any reachable workspace `macro_rules!` template
        // references `old_name_clean` as a qualified path or type/trait/item name (e.g.
        // `$crate::BoxError`, `$crate::response::Response`, `$crate::response::IntoResponse`):
        // Stage 2 intentionally does not rewrite inside `macro_rules!` bodies, so proceeding
        // would leave macro expansions calling the old name and break compilation.
        if !is_field
            && let Some(macro_name) = self.symbol_referenced_in_macro_rules_template(
                &target_def,
                old_name_clean,
                eff_overlay,
                &mut loc_cache,
            )
        {
            return Ok(WorkspaceRenameOutcome::Refused(format!(
                "refused cross-file rename: symbol `{old_name_clean}` is referenced inside `macro_rules! {macro_name}` template"
            )));
        }

        // Collect declaration span + all reference spans, deduplicated by `(canon_file, byte_start)`.
        let mut raw_sites: Vec<(PathBuf, u32, u32)> = Vec::with_capacity(report.hits.len() + 1);
        let def_path = PathBuf::from(&target_def.location.file);
        let Some(def_text) = self.read_file_text_for_rename(
            &def_path,
            resolved_path,
            Some(src),
            eff_overlay,
            &mut text_cache,
        ) else {
            return Ok(WorkspaceRenameOutcome::Refused(format!(
                "refused cross-file rename: cannot read definition file `{}`",
                target_def.location.file
            )));
        };
        let Some((dn_s, dn_e)) = find_def_name_byte_span(
            &def_text,
            target_def.location.byte_start,
            target_def.location.byte_len,
            &target_def.name,
        ) else {
            return Ok(WorkspaceRenameOutcome::Refused(format!(
                "refused cross-file rename: definition identifier `{}` not found at span",
                target_def.name
            )));
        };
        raw_sites.push((def_path, dn_s, dn_e - dn_s));

        for hit in &report.hits {
            raw_sites.push((PathBuf::from(&hit.file), hit.byte_start, hit.byte_len));
        }

        let mut seen: FxHashSet<(PathBuf, u32)> = FxHashSet::default();
        let mut edits: Vec<WorkspaceRenameEdit> = Vec::with_capacity(raw_sites.len());
        let mut known_aliases: Option<FxHashSet<String>> = None;

        for (site_file, b_start, b_len) in raw_sites {
            let canon = canonicalize_clean(&site_file);
            if !seen.insert((canon.clone(), b_start)) {
                continue;
            }
            let Some(ftext) = self.read_file_text_for_rename(
                &site_file,
                resolved_path,
                Some(src),
                eff_overlay,
                &mut text_cache,
            ) else {
                return Ok(WorkspaceRenameOutcome::Refused(format!(
                    "refused cross-file rename: cannot read referencing file `{}`",
                    site_file.display()
                )));
            };
            let s = b_start as usize;
            let e = b_start.saturating_add(b_len) as usize;
            if s >= e || e > ftext.len() || !ftext.is_char_boundary(s) || !ftext.is_char_boundary(e)
            {
                return Ok(WorkspaceRenameOutcome::Refused(format!(
                    "refused cross-file rename: stale byte span in `{}`",
                    site_file.display()
                )));
            }
            let slice = &ftext[s..e];
            if matches!(slice, "Self" | "self") {
                continue;
            }
            let slice_clean = strip_raw_prefix(slice);
            if slice_clean != old_name_clean {
                // Local import alias usages (`use foo::Bar as Baz; ... Baz`) stay named `Baz`
                // because the `use foo::NewBar as Baz;` import site itself is renamed above.
                let aliases = known_aliases.get_or_insert_with(|| {
                    self.target_import_alias_names(target_gid, &target_def.name, eff_overlay)
                });
                if aliases.contains(slice_clean) {
                    continue;
                }
                return Ok(WorkspaceRenameOutcome::Refused(format!(
                    "refused cross-file rename: span `{slice}` in `{}` does not match `{}` (possible macro expansion or alias)",
                    site_file.display(),
                    target_def.name
                )));
            }

            let replacement = if is_field {
                match classify_field_reference(&ftext, s, e) {
                    FieldEditStyle::Plain => new_name.to_owned(),
                    FieldEditStyle::Shorthand => format!("{new_name}: {slice}"),
                    FieldEditStyle::UnsafeShorthandModifier => {
                        return Ok(WorkspaceRenameOutcome::Refused(format!(
                            "refused cross-file rename: field shorthand with `mut`/`ref` modifier in `{}` requires manual rewrite",
                            site_file.display()
                        )));
                    }
                }
            } else {
                new_name.to_owned()
            };

            edits.push(WorkspaceRenameEdit {
                file: canon,
                byte_start: b_start,
                byte_len: b_len,
                new_text: replacement,
            });
        }

        rsym_store::sort_unstable_by_cmp(&mut edits, |a, b| {
            a.file
                .cmp(&b.file)
                .then_with(|| a.byte_start.cmp(&b.byte_start))
        });
        // Final overlap guard per file.
        for pair in edits.windows(2) {
            if pair[0].file == pair[1].file
                && pair[0].byte_start.saturating_add(pair[0].byte_len) > pair[1].byte_start
            {
                return Ok(WorkspaceRenameOutcome::Refused(
                    "refused cross-file rename: overlapping edit spans detected".to_owned(),
                ));
            }
        }

        Ok(WorkspaceRenameOutcome::Edits(edits))
    }
}

/// Inspect a `macro_rules! name { (pat) => { template }; ... }` source slice and return `true`
/// if any rule's expansion template (`=> { ... }`) references `target_name` as a qualified path
/// (`::$name`) or type/trait/import reference (`impl $name`, `for $name`, `: $name`, `-> $name`),
/// ignoring macro metavariables (`$name`) and comments.
fn macro_rules_template_mentions_symbol(
    macro_src: &str,
    target_name: &str,
    is_foreign_root: impl Fn(&str) -> bool,
) -> bool {
    let lexed = rsym_parser::LexedStr::new(rsym_parser::Edition::Edition2024, macro_src);
    let mut toks: Vec<(SyntaxKind, &str)> = Vec::with_capacity(lexed.len() / 2 + 4);
    for i in 0..lexed.len() {
        let k = lexed.kind(i);
        if k.is_trivia() || k == SyntaxKind::EOF {
            continue;
        }
        toks.push((k, lexed.text(i)));
    }
    let mut depth = 0i32;
    let mut in_template_depth: Option<i32> = None;
    let mut expect_template_open = false;
    for i in 0..toks.len() {
        let (k, txt) = toks[i];
        let is_open = matches!(
            k,
            SyntaxKind::L_CURLY | SyntaxKind::L_PAREN | SyntaxKind::L_BRACK
        );
        let is_close = matches!(
            k,
            SyntaxKind::R_CURLY | SyntaxKind::R_PAREN | SyntaxKind::R_BRACK
        );
        if is_open {
            depth += 1;
            if expect_template_open {
                in_template_depth = Some(depth);
                expect_template_open = false;
            }
            continue;
        }
        if is_close {
            if in_template_depth == Some(depth) {
                in_template_depth = None;
            }
            depth = (depth - 1).max(0);
            continue;
        }
        // Detect `=>` at macro rule level (depth == 1)
        if in_template_depth.is_none()
            && depth == 1
            && k == SyntaxKind::EQ
            && toks
                .get(i + 1)
                .is_some_and(|&(nk, _)| nk == SyntaxKind::R_ANGLE)
        {
            expect_template_open = true;
            continue;
        }
        if in_template_depth.is_some()
            && k == SyntaxKind::IDENT
            && strip_raw_prefix(txt) == target_name
        {
            let prev1 = i.checked_sub(1).map(|p| toks[p].0);
            let prev2 = i.checked_sub(2).map(|p| toks[p].0);
            if prev1 == Some(SyntaxKind::DOLLAR) {
                continue;
            }
            let preceded_by_colon2 =
                prev1 == Some(SyntaxKind::COLON) && prev2 == Some(SyntaxKind::COLON);
            if preceded_by_colon2 {
                // Walk backwards over the `::`-separated path (`std::error::Error`,
                // `$crate::response::Response`, `crate::BoxError`) to identify the path root
                // and ignore provably foreign sysroot/external-crate paths like `std::error::Error`!
                let mut cur = i;
                let mut root_seg: Option<&str> = None;
                while cur >= 2
                    && toks[cur - 1].0 == SyntaxKind::COLON
                    && toks[cur - 2].0 == SyntaxKind::COLON
                {
                    let Some(seg_idx) = cur.checked_sub(3) else {
                        break;
                    };
                    let (sk, stxt) = toks[seg_idx];
                    if matches!(
                        sk,
                        SyntaxKind::IDENT
                            | SyntaxKind::CRATE_KW
                            | SyntaxKind::SELF_KW
                            | SyntaxKind::SUPER_KW
                    ) {
                        if sk == SyntaxKind::CRATE_KW
                            && seg_idx > 0
                            && toks[seg_idx - 1].0 == SyntaxKind::DOLLAR
                        {
                            root_seg = Some("$crate");
                            break;
                        }
                        root_seg = Some(strip_raw_prefix(stxt));
                        cur = seg_idx;
                    } else {
                        break;
                    }
                }
                if root_seg.is_some_and(&is_foreign_root) {
                    continue;
                }
                return true;
            }
            let preceded_by_arrow =
                prev1 == Some(SyntaxKind::R_ANGLE) && prev2 == Some(SyntaxKind::MINUS);
            let preceded_by_type_ctx = matches!(
                prev1,
                Some(
                    SyntaxKind::IMPL_KW
                        | SyntaxKind::FOR_KW
                        | SyntaxKind::COLON
                        | SyntaxKind::USE_KW
                )
            );
            if preceded_by_arrow || preceded_by_type_ctx {
                return true;
            }
        }
    }
    false
}
