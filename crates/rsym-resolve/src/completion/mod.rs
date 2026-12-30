//! Lightweight, zero-resident-memory two-phase completion (`textDocument/completion` +
//! `completionItem/resolve`).
//!
//! Architecture invariants:
//! - Phase 1 (`complete_with_overlay_cancel`) performs ZERO source-file disk reads, ZERO
//!   `LineIndex` builds, and ZERO `pread` doc loads!
//!   - Dot-member (`recv.|` / `recv.pre|`): single ephemeral Tier 2 receiver inference + Autoderef
//!     enumeration using zero-`CrateModTree` `direct_children_fast`.
//!   - Path-qualified (`Foo::|` / `crate::cpu::V|`): direct module/enum/struct/trait child walk.
//!   - Unqualified prefix (`DiskC|`): lexical locals -> current module & imports -> zero-copy
//!     `world.sym_fst()` prefix stream (ZERO shard mmaps, ZERO disk reads!).
//! - Phase 2 (`resolve_completion_item`) lazily loads signature, container, and `pread` doc
//!   ONLY for the single item selected by the user.

mod context;
mod dot;
mod filter;
mod flyimport;
mod ident;
mod path;
mod pattern;
mod postfix;
mod rank;
mod record;
mod snippet;
#[cfg(test)]
mod tests;
mod type_pos;

pub(crate) use context::detect_line_ending;
pub use context::{format_qualified_path_insert, ident_span_at};
pub(crate) use rank::{match_dot_member_rank, prefix_matches};
pub(crate) use record::{
    classify_record_brace_is_pattern, detect_record_context_anywhere, detect_record_field_context,
};
pub(crate) use snippet::{
    completion_detail_and_snippet, completion_detail_and_snippet_with_cfg,
    filter_active_fn_sig_params, strip_leading_rust_attrs,
};

use context::*;
use dot::*;
use filter::*;
#[cfg(test)]
use flyimport::*;
use pattern::*;
#[cfg(test)]
use postfix::*;
use rank::*;
use snippet::*;

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use fst::{IntoStreamer, Streamer};
use rsym_store::{
    CTX_FIELD, CTX_IMPORT, CTX_METHOD_CALL, CTX_PATH_SEG, CTX_QUALIFIED_SEG, CTX_TYPE,
    DEF_FLAG_UNSAFE, DefKind, IMPORT_FLAG_GLOB, SHARD_KIND_EXTERNAL, SHARD_KIND_SYSROOT,
    Visibility, hash64_str, import_cfg_id, unpack_kind,
};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::engine::NavEngine;
use crate::locals::collect_visible_locals_in_tree;
use crate::module_tree::MOD_ROOT;
use crate::overlay::{DirtyOverlay, OverlayFile, is_overlay_def};
use crate::resolver::Resolver;
use crate::sig::{parse_impl_header, strip_raw_ident};
use crate::tier2;
use crate::types::{
    AutoImportEdit, CompletionCandidate, CompletionResolveInfo, CompletionResult,
    CompletionTextEdit, GlobalDefId,
};

const DEFAULT_COMPLETION_LIMIT: usize = 50;
const MAX_FST_KEYS_SCANNED: usize = 512;

enum CompletionTrigger<'a> {
    DotMember {
        dot_byte: u32,
        prefix: &'a str,
    },
    PathMember {
        segments: Vec<String>,
        is_global: bool,
        prefix: &'a str,
    },
    IdentPrefix {
        prefix_start: u32,
        prefix: &'a str,
    },
}

#[inline]
fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

#[inline]
fn walk_back_rust_ident(src: &str, end: usize) -> usize {
    let mut start = end.min(src.len());
    while start > 0 && !src.is_char_boundary(start) {
        start -= 1;
    }
    while start > 0 {
        let Some(ch) = src[..start].chars().next_back() else {
            break;
        };
        if ch == '_' || ch.is_alphanumeric() {
            start -= ch.len_utf8();
        } else {
            break;
        }
    }
    start
}

fn detect_completion_trigger(src: &str, byte_offset: u32) -> CompletionTrigger<'_> {
    let bytes = src.as_bytes();
    let mut end = (byte_offset as usize).min(bytes.len());
    while end > 0 && !src.is_char_boundary(end) {
        end -= 1;
    }
    let start = walk_back_rust_ident(src, end);
    let prefix = &src[start..end];

    let mut before = start;
    while before > 0 && bytes[before - 1].is_ascii_whitespace() {
        before -= 1;
    }

    // 1. Dot-member trigger: single `.` (not range `..` or `..=`).
    if before > 0 && bytes[before - 1] == b'.' && !(before >= 2 && bytes[before - 2] == b'.') {
        return CompletionTrigger::DotMember {
            dot_byte: (before - 1) as u32,
            prefix,
        };
    }

    // 2. Path-qualified trigger: `::` preceded by path segments (e.g. `DiskConfig::|` or `crate::cpu::V|`).
    if before >= 2 && bytes[before - 1] == b':' && bytes[before - 2] == b':' {
        let (mut segments, mut is_global) = extract_path_before_colons(src, before - 2);
        if in_use_statement(src, byte_offset)
            && !is_global
            && let Some((outer_segs, outer_global)) = extract_enclosing_use_tree_prefix(src, start)
            && !outer_segs.is_empty()
        {
            let mut combined = outer_segs;
            combined.append(&mut segments);
            segments = combined;
            is_global = outer_global;
        }
        if !segments.is_empty() || is_global {
            return CompletionTrigger::PathMember {
                segments,
                is_global,
                prefix,
            };
        }
    }

    // 2b. Nested `use` tree without immediate `::` (e.g. `use foo::{$0}` or `use foo::{bar, $0}`).
    if in_use_statement(src, byte_offset)
        && let Some((outer_segs, outer_global)) = extract_enclosing_use_tree_prefix(src, start)
        && (!outer_segs.is_empty() || outer_global)
    {
        return CompletionTrigger::PathMember {
            segments: outer_segs,
            is_global: outer_global,
            prefix,
        };
    }

    CompletionTrigger::IdentPrefix {
        prefix_start: start as u32,
        prefix,
    }
}

/// For nested `use` trees (`use foo::{$0}`, `use foo::{bar::{baz::$0}}`, `use self::{foo::*, bar$0}`),
/// recover the enclosing outer path segments preceding `{` inside the same `use` statement.
fn extract_enclosing_use_tree_prefix(src: &str, start_pos: usize) -> Option<(Vec<String>, bool)> {
    let bytes = src.as_bytes();
    let mut i = start_pos.min(bytes.len());
    let mut curly = 0i32;
    let mut chunks: Vec<(Vec<String>, bool)> = Vec::new();
    while i > 0 {
        i -= 1;
        match bytes[i] {
            b';' => break,
            b'}' => curly += 1,
            b'{' => {
                if curly > 0 {
                    curly -= 1;
                } else {
                    let mut p = i;
                    while p > 0 && bytes[p - 1].is_ascii_whitespace() {
                        p -= 1;
                    }
                    if p >= 2 && bytes[p - 1] == b':' && bytes[p - 2] == b':' {
                        let (segs, is_glob) = extract_path_before_colons(src, p - 2);
                        chunks.push((segs, is_glob));
                        if is_glob {
                            break;
                        }
                        // Continue scanning outward for doubly-nested `use a::{b::{c::$0}}`.
                        i = p - 2;
                    } else {
                        break;
                    }
                }
            }
            _ => {}
        }
    }
    if chunks.is_empty() {
        return None;
    }
    chunks.reverse();
    let mut out = Vec::new();
    let mut is_global = false;
    for (idx, (segs, g)) in chunks.into_iter().enumerate() {
        if idx == 0 {
            is_global = g;
        }
        out.extend(segs);
    }
    Some((out, is_global))
}

/// Scan backward from the byte index immediately before `::` to recover path segments
/// (skipping balanced turbofish `<...>` generic args such as `Vec::<u8>::`).
fn extract_path_before_colons(src: &str, colons_start: usize) -> (Vec<String>, bool) {
    let bytes = src.as_bytes();
    let mut pos = colons_start;
    let mut rev_segs: Vec<String> = Vec::new();
    let mut is_global = false;

    loop {
        while pos > 0 && bytes[pos - 1].is_ascii_whitespace() {
            pos -= 1;
        }
        // Skip optional turbofish `<...>` or UFCS `<SelfTy as TraitPath>` before `::`.
        if pos > 0 && bytes[pos - 1] == b'>' {
            let angle_end = pos - 1;
            let mut depth = 0i32;
            while pos > 0 {
                pos -= 1;
                match bytes[pos] {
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
            // UFCS `<Point as Source>::|` — if `<...>` contains top-level ` as `,
            // resolve the trait path directly!
            if rev_segs.is_empty() && bytes.get(pos) == Some(&b'<') && angle_end > pos + 1 {
                let inside = &src[pos + 1..angle_end];
                let mut d = 0i32;
                let mut as_pos = None;
                let ib = inside.as_bytes();
                for idx in 0..ib.len() {
                    match ib[idx] {
                        b'<' | b'(' | b'[' => d += 1,
                        b'>' | b')' | b']' => d = (d - 1).max(0),
                        _ if d == 0 && idx + 4 <= ib.len() && ib[idx..idx + 4] == *b" as " => {
                            as_pos = Some(idx + 4);
                        }
                        _ => {}
                    }
                }
                if let Some(ap) = as_pos {
                    let trait_raw = inside[ap..].trim();
                    let trait_is_global = trait_raw.starts_with("::");
                    let trimmed = trait_raw.strip_prefix("::").unwrap_or(trait_raw).trim();
                    let no_gen = trimmed.split('<').next().unwrap_or(trimmed).trim();
                    let segs: Vec<String> = no_gen
                        .split("::")
                        .map(|s| strip_raw_ident(s.trim()).to_owned())
                        .filter(|s| !s.is_empty())
                        .collect();
                    if !segs.is_empty() {
                        return (segs, trait_is_global);
                    }
                } else {
                    // Bare type anchor `<Bar>::|` (not turbofish `Vec::<u8>::|`):
                    // if NOT preceded by `::` or an identifier, resolve the type path inside `<...>`.
                    let mut before_lt = pos;
                    while before_lt > 0 && bytes[before_lt - 1].is_ascii_whitespace() {
                        before_lt -= 1;
                    }
                    let preceded_by_colons = before_lt >= 2
                        && bytes[before_lt - 1] == b':'
                        && bytes[before_lt - 2] == b':';
                    let preceded_by_ident =
                        before_lt > 0 && walk_back_rust_ident(src, before_lt) < before_lt;
                    if !preceded_by_colons && !preceded_by_ident {
                        let ty_raw = inside.trim();
                        let ty_is_global = ty_raw.starts_with("::");
                        let trimmed = ty_raw.strip_prefix("::").unwrap_or(ty_raw).trim();
                        let no_gen = trimmed.split('<').next().unwrap_or(trimmed).trim();
                        let segs: Vec<String> = no_gen
                            .split("::")
                            .map(|s| strip_raw_ident(s.trim()).to_owned())
                            .filter(|s| !s.is_empty())
                            .collect();
                        if !segs.is_empty() {
                            return (segs, ty_is_global);
                        }
                    }
                }
            }
            while pos > 0 && bytes[pos - 1].is_ascii_whitespace() {
                pos -= 1;
            }
            if pos >= 2 && bytes[pos - 1] == b':' && bytes[pos - 2] == b':' {
                pos -= 2;
                while pos > 0 && bytes[pos - 1].is_ascii_whitespace() {
                    pos -= 1;
                }
            }
        }

        let seg_end = pos;
        pos = walk_back_rust_ident(src, pos);
        if pos == seg_end {
            break;
        }
        let seg = strip_raw_ident(&src[pos..seg_end]);
        // Stop at statement/item keywords preceding a leading global `::` (`use ::f`, `let x: ::a::b`).
        if matches!(
            seg,
            "use"
                | "pub"
                | "let"
                | "return"
                | "in"
                | "as"
                | "if"
                | "else"
                | "match"
                | "for"
                | "while"
                | "loop"
                | "where"
                | "impl"
                | "trait"
                | "struct"
                | "enum"
                | "fn"
                | "const"
                | "static"
                | "type"
                | "mut"
                | "ref"
                | "move"
                | "async"
                | "unsafe"
        ) {
            if rev_segs.is_empty() {
                is_global = true;
            }
            break;
        }
        rev_segs.push(seg.to_owned());

        let mut prev = pos;
        while prev > 0 && bytes[prev - 1].is_ascii_whitespace() {
            prev -= 1;
        }
        if prev >= 2 && bytes[prev - 1] == b':' && bytes[prev - 2] == b':' {
            pos = prev - 2;
            // Check if this is a leading global `::foo` (no ident before `::`).
            let mut probe = pos;
            while probe > 0 && bytes[probe - 1].is_ascii_whitespace() {
                probe -= 1;
            }
            let prev_is_ident_or_angle =
                probe > 0 && (bytes[probe - 1] == b'>' || walk_back_rust_ident(src, probe) < probe);
            if !prev_is_ident_or_angle {
                is_global = true;
                break;
            }
        } else {
            break;
        }
    }

    rev_segs.reverse();
    (rev_segs, is_global)
}

/// Identity- and edition-aware check whether `(crate_name, kind, name)` is automatically in
/// scope via the consumer crate's Rust standard prelude (never needs `use ...;` auto-import).
///
/// Crucially:
/// - Non-sysroot crates (e.g. `anyhow::Result`, user `Box`) are NEVER considered prelude items.
/// - `std::io::Result` / `core::fmt::Result` (`DefKind::TypeAlias`) are NOT `core::result::Result` (`Enum`).
/// - `std::fmt::Debug` and `std::fmt::Display` traits are NOT in any Rust edition prelude.
/// - `TryFrom`, `TryInto`, `FromIterator` enter the prelude in Rust 2021 (`edition >= 2021`).
/// - `Future` and `IntoFuture` enter the prelude in Rust 2024 (`edition >= 2024`).
#[inline]
fn is_std_prelude_def(crate_name: &str, kind: DefKind, name: &str, edition: u16) -> bool {
    if !matches!(crate_name, "core" | "alloc" | "std") {
        return false;
    }
    match kind {
        DefKind::Struct => matches!(name, "Vec" | "String" | "Box"),
        DefKind::Enum => matches!(name, "Option" | "Result"),
        DefKind::Variant => matches!(name, "Some" | "None" | "Ok" | "Err"),
        DefKind::Trait => crate::sig::is_prelude_trait_for_edition(name, edition),
        _ => false,
    }
}

#[inline]
fn expected_kind_matches(actual: DefKind, expected: &str) -> bool {
    actual.as_str() == expected || (actual == DefKind::Fn && expected == "method")
}

/// Returns `true` when two `DefKind`s occupy the same Rust lexical namespace (Type vs Value vs Macro).
#[inline]
fn def_kinds_share_namespace(a: DefKind, b: DefKind) -> bool {
    let ns = |k: DefKind| -> u8 {
        match k {
            DefKind::Struct
            | DefKind::Enum
            | DefKind::Union
            | DefKind::Trait
            | DefKind::TypeAlias
            | DefKind::Module => 1,
            DefKind::Fn | DefKind::Const | DefKind::Static | DefKind::Variant => 2,
            DefKind::MacroRules | DefKind::MacroDef => 3,
            DefKind::Impl | DefKind::Field => 0,
        }
    };
    let na = ns(a);
    na != 0 && na == ns(b)
}

#[inline]
fn kind_str_to_def_kind(k: &str) -> Option<DefKind> {
    match k {
        "struct" => Some(DefKind::Struct),
        "enum" => Some(DefKind::Enum),
        "union" => Some(DefKind::Union),
        "trait" => Some(DefKind::Trait),
        "type" => Some(DefKind::TypeAlias),
        "mod" => Some(DefKind::Module),
        "fn" | "method" => Some(DefKind::Fn),
        "const" => Some(DefKind::Const),
        "static" => Some(DefKind::Static),
        "variant" => Some(DefKind::Variant),
        "macro" => Some(DefKind::MacroRules),
        _ => None,
    }
}

/// Pre-filter module members by position (`strict_type_only` / `in_pattern`) BEFORE counting
/// toward `limit`, preventing huge FFI crates like `libc` from truncating structs behind 3,000+
/// `const` and `fn` items in type position (`MaybeUninit::<libc::|>`).
#[inline]
fn mod_member_kind_allowed(kind: DefKind, strict_type_only: bool, in_pattern: bool) -> bool {
    if strict_type_only {
        matches!(
            kind,
            DefKind::Module
                | DefKind::Struct
                | DefKind::Enum
                | DefKind::Union
                | DefKind::TypeAlias
                | DefKind::MacroRules
                | DefKind::MacroDef
        )
    } else if in_pattern {
        matches!(
            kind,
            DefKind::Module
                | DefKind::Struct
                | DefKind::Enum
                | DefKind::Variant
                | DefKind::Const
                | DefKind::TypeAlias
                | DefKind::MacroRules
                | DefKind::MacroDef
        )
    } else {
        true
    }
}

/// Slice up to `max_bytes` immediately before `byte_pos`, aligned to a valid UTF-8 char boundary.
fn window_before_byte(src: &str, byte_pos: usize, max_bytes: usize) -> &str {
    let end = byte_pos.min(src.len());
    let mut start = end.saturating_sub(max_bytes);
    while start < end && !src.is_char_boundary(start) {
        start += 1;
    }
    &src[start..end]
}

/// Returns `true` iff `ancestor_mod` equals `from_mod` or is an ancestor of `from_mod`
/// in the crate's module hierarchy.
fn mod_is_ancestor_or_eq(
    mt: Option<&crate::module_tree::CrateModTree>,
    ancestor_mod: u32,
    from_mod: u32,
) -> bool {
    if ancestor_mod == from_mod || ancestor_mod == MOD_ROOT {
        return true;
    }
    let Some(mt) = mt else {
        return false;
    };
    let mut cur = from_mod;
    for _ in 0..64 {
        if cur == ancestor_mod {
            return true;
        }
        if cur == MOD_ROOT {
            return false;
        }
        let Some(&parent) = mt.mod_parent.get(&cur) else {
            return false;
        };
        if parent == cur {
            return false;
        }
        cur = parent;
    }
    false
}

/// Exact Rust module-item visibility check for path completion (`foo::` vs `super::`).
fn mod_item_visible_from(
    from_crate: u16,
    from_mod: u32,
    mod_crate: u16,
    target_mod: u32,
    vis: Visibility,
    mt: Option<&crate::module_tree::CrateModTree>,
) -> bool {
    if vis == Visibility::Pub {
        return true;
    }
    if mod_crate != from_crate {
        return false;
    }
    match vis {
        Visibility::Pub | Visibility::PubCrate => true,
        Visibility::PubSuper => {
            let parent = mt
                .and_then(|t| t.mod_parent.get(&target_mod).copied())
                .unwrap_or(MOD_ROOT);
            mod_is_ancestor_or_eq(mt, parent, from_mod)
        }
        Visibility::Private | Visibility::PubSelf | Visibility::PubIn => {
            mod_is_ancestor_or_eq(mt, target_mod, from_mod)
        }
    }
}

impl NavEngine {
    /// Returns `true` iff a genuine external Rust sysroot (`SHARD_KIND_SYSROOT`) is loaded for
    /// `from_crate` (strictly excluding `--no-std` / `#![rustc_coherence_is_core]` test fixtures
    /// even when a sibling workspace crate happens to be named `core`).
    fn has_external_sysroot(&self, from_crate: u16, src: &str) -> bool {
        if src.contains("rustc_coherence_is_core") {
            return false;
        }
        let sys_ids = self.resolver.sysroot_crate_ids();
        let crates = self.world.crates();
        sys_ids.iter().flatten().any(|&c| {
            c != from_crate
                && crates
                    .get(c as usize)
                    .is_some_and(|cr| cr.shard_kind == SHARD_KIND_SYSROOT)
        })
    }

    /// Attach an unindexed / detached workspace `.rs` file (e.g., trybuild UI tests, shared test
    /// submodules, `#![cfg]`-gated integration tests, or unsaved new files) to its deepest
    /// enclosing workspace crate so completion works with full workspace & sysroot resolution.
    fn locate_detached_workspace_crate(&self, file: &Path) -> Option<(u16, PathBuf)> {
        let ws_root_s = self.world.workspace_root();
        let mut cands: Vec<PathBuf> = Vec::with_capacity(3);
        cands.push(file.to_path_buf());
        if file.is_relative() && !ws_root_s.is_empty() {
            cands.push(Path::new(ws_root_s).join(file));
        }
        if let Ok(canon) = fs::canonicalize(file)
            && !cands.contains(&canon)
        {
            cands.push(canon);
        }

        let mut best: Option<(usize, u16)> = None;
        let mut fallback_ws: Option<u16> = None;
        for c in self.world.crates() {
            if c.is_workspace == 0 {
                continue;
            }
            if fallback_ws.is_none() {
                fallback_ws = Some(c.crate_id);
            }
            let root = self.world.str_at(c.root_path_off);
            if root.is_empty() {
                continue;
            }
            let root_dir = Path::new(root);
            let under = cands.iter().any(|p| p.starts_with(root_dir))
                || fs::canonicalize(root_dir)
                    .ok()
                    .is_some_and(|rc| cands.iter().any(|p| p.starts_with(&rc)));
            if under && best.is_none_or(|(blen, _)| root.len() > blen) {
                best = Some((root.len(), c.crate_id));
            }
        }
        if let Some((_, cid)) = best {
            return Some((
                cid,
                cands
                    .into_iter()
                    .next()
                    .unwrap_or_else(|| file.to_path_buf()),
            ));
        }
        if !ws_root_s.is_empty()
            && let Some(cid) = fallback_ws
        {
            let ws_dir = Path::new(ws_root_s);
            let under_ws = cands.iter().any(|p| p.starts_with(ws_dir))
                || fs::canonicalize(ws_dir)
                    .ok()
                    .is_some_and(|rc| cands.iter().any(|p| p.starts_with(&rc)));
            if under_ws {
                return Some((
                    cid,
                    cands
                        .into_iter()
                        .next()
                        .unwrap_or_else(|| file.to_path_buf()),
                ));
            }
        }
        None
    }

    /// Phase 1 lightweight completion (`textDocument/completion`) with zero resident state
    /// and zero file/doc I/O.
    pub fn complete_with_overlay_cancel(
        &self,
        file: &Path,
        byte_offset: u32,
        src_override: Option<&str>,
        overlay: Option<&DirtyOverlay>,
        limit: usize,
        cancel: Option<&AtomicBool>,
    ) -> io::Result<CompletionResult> {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Ok(CompletionResult::default());
        }
        let (crate_id, file_id, resolved_path, is_detached) = match self.locate_file(file) {
            Ok((cid, fid, p)) => (cid, fid, p, false),
            Err(e) => {
                if (src_override.is_some() || file.is_file())
                    && let Some((cid, p)) = self.locate_detached_workspace_crate(file)
                {
                    (cid, u16::MAX - 1, p, true)
                } else {
                    return Err(e);
                }
            }
        };
        let owned;
        let src = match src_override {
            Some(s) => s,
            None => {
                owned = fs::read_to_string(&resolved_path)?;
                &owned
            }
        };
        let ephemeral;
        let eff_overlay = if is_detached {
            let mut ov = DirtyOverlay::new();
            let crate_name = self.world.crate_name(crate_id).to_owned();
            let edition = rsym_parser::Edition::from_number(self.resolver.crate_edition(crate_id));
            let mut of = OverlayFile::parse_with_edition(
                resolved_path.clone(),
                crate_id,
                file_id,
                MOD_ROOT,
                crate_name,
                String::new(),
                Arc::from(src),
                edition,
            );
            // Detached `#![cfg(...)]` test/UI buffers are actively edited by the user; keep their
            // own imports & local items active during completion.
            of.file_cfg_expr.clear();
            ov.insert(Arc::new(of));
            ephemeral = ov;
            Some(&ephemeral)
        } else if overlay.is_some() {
            overlay
        } else if src_override.is_some() {
            ephemeral = self.ephemeral_overlay_for(crate_id, file_id, &resolved_path, src);
            Some(&ephemeral)
        } else {
            None
        };
        let cap = if limit == 0 {
            DEFAULT_COMPLETION_LIMIT
        } else {
            limit
        };
        let Some((from_mod, inline_path, enclosing_item)) =
            self.scope_context_at(crate_id, file_id, byte_offset, eff_overlay)
        else {
            return Ok(CompletionResult::default());
        };

        let in_use = in_use_statement(src, byte_offset);
        let suffix = detect_existing_suffix(src, byte_offset);
        // Preserve `detect_existing_suffix` for same-line `(` / `::<`, multiline turbofish `::<`,
        // and assigned/less-indented continuations (`let _ = s.le\n()`), while allowing snippets
        // when a standalone statement is followed on the next line by a same-or-more-indented
        // tuple/unit literal (`    foo\n    ()`, `    foo.\n    (2, 3)`).
        let is_ambiguous_next_line_tuple_expr = suffix.has_call_or_turbofish && {
            let b = src.as_bytes();
            let mut pos = (byte_offset as usize).min(b.len());
            while pos < b.len() && !src.is_char_boundary(pos) {
                pos += 1;
            }
            for ch in src[pos..].chars() {
                if ch == '_' || ch.is_alphanumeric() {
                    pos += ch.len_utf8();
                } else {
                    break;
                }
            }
            let mut rhs = pos;
            skip_ws_and_comments_bounded(b, &mut rhs, true, 512);
            let next_line_open_paren =
                rhs < b.len() && b[rhs] == b'(' && b[pos..rhs].contains(&b'\n');
            if next_line_open_paren {
                let cur_line_start = src[..pos].rfind('\n').map(|i| i + 1).unwrap_or(0);
                let cur_line = &src[cur_line_start..pos];
                let cur_indent = cur_line.len() - cur_line.trim_start().len();
                let cur_trimmed = cur_line.trim_start();
                let next_line_start = src[..rhs].rfind('\n').map(|i| i + 1).unwrap_or(0);
                let next_indent = rhs.saturating_sub(next_line_start);
                !cur_trimmed.starts_with("let ")
                    && !cur_trimmed.contains('=')
                    && next_indent >= cur_indent
                    && cur_indent > 0
            } else {
                false
            }
        };
        let allow_call_snippet =
            (!suffix.has_call_or_turbofish || is_ambiguous_next_line_tuple_expr) && !in_use;
        let allow_record_snippet = !suffix.has_record_brace && !in_use;
        let allow_unstable = file_allows_unstable(src);
        let mut attr_cache = AttrCheckCache::default();

        match detect_completion_trigger(src, byte_offset) {
            CompletionTrigger::DotMember { dot_byte, prefix } => {
                // Functional update after single dot inside struct literal (`Foo { thing, .$0 }`):
                // emit `..Default::default()` (when `Foo: Default`) and `..` snippet!
                if !in_use
                    && let Some(fu_res) = self.try_complete_record_functional_update(
                        crate_id,
                        from_mod,
                        &inline_path,
                        enclosing_item,
                        src,
                        dot_byte,
                        byte_offset,
                        eff_overlay,
                    )
                {
                    return Ok(fu_res);
                }
                // Dot-member completion is scoped to a single receiver's autoderef ladder (~5-250
                // methods); allow a generous cap so `[T]::iter` (step 1) and prelude trait methods
                // like `Option::clone` (tier 2) are never truncated behind 50 inherent `Vec`/`Option`
                // methods on an empty prefix while keeping global `IdentPrefix` capped at `cap` (50).
                let member_cap = cap.max(512);
                let mut owned_src: Option<String> = None;
                let mut eff_dot_byte = dot_byte;
                let mut tree = self.resolver.build_syntax_tree_for_offset(
                    crate_id,
                    file_id,
                    src,
                    eff_dot_byte,
                    eff_overlay,
                );
                // Unwrap enclosing macro calls (`cfg_not_wasi! { cfg_net! { ... } }`,
                // `assert!(matcher.|)`, `tri!(...).1.|`) with 1-to-1 byte offsets before dot inference.
                for _ in 0..4 {
                    let cur_src = owned_src.as_deref().unwrap_or(src);
                    if !crate::cursor::is_inside_macro_token_tree(&tree, eff_dot_byte)
                        || crate::cursor::is_inside_attr(&tree, eff_dot_byte)
                    {
                        break;
                    }
                    let Some(unwrapped) =
                        Self::try_unwrap_macro_source_at(&tree, cur_src, eff_dot_byte)
                    else {
                        break;
                    };
                    tree = self.resolver.build_syntax_tree_for_offset(
                        crate_id,
                        file_id,
                        &unwrapped,
                        eff_dot_byte,
                        eff_overlay,
                    );
                    owned_src = Some(unwrapped);
                }
                // Split tuple-index float tokens (`tmp.0.|` / `pair.1.|` where Rust lexes `0.` as
                // `FLOAT_NUMBER` instead of `INT_NUMBER` + `DOT`) by inserting a space before `.`.
                {
                    let cur_src = owned_src.as_deref().unwrap_or(src);
                    let db = eff_dot_byte as usize;
                    if db > 0
                        && db < cur_src.len()
                        && cur_src.as_bytes()[db - 1].is_ascii_digit()
                        && prefix.is_empty()
                    {
                        let mut dstart = db;
                        while dstart > 0 && cur_src.as_bytes()[dstart - 1].is_ascii_digit() {
                            dstart -= 1;
                        }
                        if dstart > 0 && cur_src.as_bytes()[dstart - 1] == b'.' {
                            let mut patched = String::with_capacity(cur_src.len() + 1);
                            patched.push_str(&cur_src[..db]);
                            patched.push(' ');
                            patched.push_str(&cur_src[db..]);
                            eff_dot_byte += 1;
                            tree = self.resolver.build_syntax_tree_for_offset(
                                crate_id,
                                file_id,
                                &patched,
                                eff_dot_byte,
                                eff_overlay,
                            );
                            owned_src = Some(patched);
                        }
                    }
                }
                let eff_src = owned_src.as_deref().unwrap_or(src);
                let mut res = tier2::complete_dot_members_in_tree(
                    &tree,
                    &self.resolver,
                    eff_overlay,
                    tier2::Tier2Scope {
                        crate_id,
                        from_mod,
                        inline_path: &inline_path,
                        enclosing_item,
                        src: eff_src,
                    },
                    tier2::DotCompleteOpts {
                        dot_byte: eff_dot_byte,
                        prefix,
                        allow_snippet: allow_call_snippet,
                        limit: member_cap,
                        cancel,
                    },
                );
                // For single-char dummy triggers (`m!(a.x$0)`, `foo.a$0`) where `prefix` matched
                // no real members, retry `tier2` with empty prefix so client-side filtering sees
                // all receiver members without sacrificing `prefix = "r"` unimported trait search!
                if prefix.len() == 1
                    && !res
                        .items
                        .iter()
                        .any(|it| !matches!(it.kind.as_str(), "snippet" | "keyword"))
                {
                    let wide = tier2::complete_dot_members_in_tree(
                        &tree,
                        &self.resolver,
                        eff_overlay,
                        tier2::Tier2Scope {
                            crate_id,
                            from_mod,
                            inline_path: &inline_path,
                            enclosing_item,
                            src: eff_src,
                        },
                        tier2::DotCompleteOpts {
                            dot_byte: eff_dot_byte,
                            prefix: "",
                            allow_snippet: allow_call_snippet,
                            limit: member_cap,
                            cancel,
                        },
                    );
                    if wide
                        .items
                        .iter()
                        .any(|it| !matches!(it.kind.as_str(), "snippet" | "keyword"))
                    {
                        res = wide;
                    }
                }
                let tier2_prefix = if prefix.len() == 1 { "" } else { prefix };
                let tier2_has_real_members = res
                    .items
                    .iter()
                    .any(|it| !matches!(it.kind.as_str(), "snippet" | "keyword"));
                if !tier2_has_real_members {
                    // If `prefix` is >= 2 chars, probe `tier2` on an empty prefix first so we ONLY
                    // invoke the fallback when `tier2` genuinely could not resolve the receiver
                    // (never overriding `tier2`'s visibility or trait-bound filtering!).
                    let tier2_resolved_receiver = prefix.len() >= 2
                        && tier2::complete_dot_members_in_tree(
                            &tree,
                            &self.resolver,
                            eff_overlay,
                            tier2::Tier2Scope {
                                crate_id,
                                from_mod,
                                inline_path: &inline_path,
                                enclosing_item,
                                src: eff_src,
                            },
                            tier2::DotCompleteOpts {
                                dot_byte: eff_dot_byte,
                                prefix: "",
                                allow_snippet: false,
                                limit: 1,
                                cancel,
                            },
                        )
                        .items
                        .iter()
                        .any(|it| !matches!(it.kind.as_str(), "snippet" | "keyword"));
                    if !tier2_resolved_receiver {
                        self.try_complete_const_static_dot_fallback(
                            crate_id,
                            from_mod,
                            &inline_path,
                            enclosing_item,
                            eff_src,
                            eff_dot_byte,
                            tier2_prefix,
                            allow_call_snippet,
                            &tree,
                            eff_overlay,
                            &mut res,
                        );
                    }
                }
                self.post_filter_and_rank_dot(
                    crate_id,
                    file_id,
                    from_mod,
                    &inline_path,
                    enclosing_item,
                    &resolved_path,
                    eff_src,
                    eff_dot_byte,
                    byte_offset,
                    prefix,
                    allow_call_snippet,
                    &tree,
                    eff_overlay,
                    allow_unstable,
                    &mut attr_cache,
                    &mut res,
                );
                Ok(res)
            }
            CompletionTrigger::PathMember {
                segments,
                is_global,
                prefix,
            } => {
                let path_cap = cap.max(4096);
                // When completing an empty path suffix (`Edition::|`, `Result<T, A::|>`,
                // `[(); Self::|]`), synthesize a temporary copy of `src` with a dummy ident
                // inserted at `byte_offset` (matching rust-analyzer's `intellijRulezz` strategy)
                // so the parser preserves valid `PATH_EXPR`/`PATH_TYPE`/`MATCH_GUARD` structure
                // instead of shattering adjacent tokens into `ERROR` nodes!
                let mut owned_path_src: Option<String> = None;
                let insert_delta = if prefix.is_empty() && (byte_offset as usize) <= src.len() {
                    path::PATH_COMP_DUMMY_IDENT.len()
                } else {
                    0
                };
                let mut tree = if insert_delta > 0 {
                    let pos = byte_offset as usize;
                    let mut patched = String::with_capacity(src.len() + insert_delta);
                    patched.push_str(&src[..pos]);
                    patched.push_str(path::PATH_COMP_DUMMY_IDENT);
                    patched.push_str(&src[pos..]);
                    let t = self.resolver.build_syntax_tree_for_offset_with_insert(
                        crate_id,
                        file_id,
                        &patched,
                        byte_offset,
                        insert_delta,
                        eff_overlay,
                    );
                    owned_path_src = Some(patched);
                    t
                } else {
                    self.resolver.build_syntax_tree_for_offset(
                        crate_id,
                        file_id,
                        src,
                        byte_offset,
                        eff_overlay,
                    )
                };
                // Also unwrap enclosing item-wrapper/expr macros (`cfg_net! { ... }`, `assert!(...)`)
                // for path completion with 1-to-1 byte offsets!
                for _ in 0..4 {
                    let cur_src = owned_path_src.as_deref().unwrap_or(src);
                    if !crate::cursor::is_inside_macro_token_tree(&tree, byte_offset)
                        || crate::cursor::is_inside_attr(&tree, byte_offset)
                    {
                        break;
                    }
                    let Some(unwrapped) =
                        Self::try_unwrap_macro_source_at(&tree, cur_src, byte_offset)
                    else {
                        break;
                    };
                    tree = self.resolver.build_syntax_tree_for_offset_with_insert(
                        crate_id,
                        file_id,
                        &unwrapped,
                        byte_offset,
                        insert_delta,
                        eff_overlay,
                    );
                    owned_path_src = Some(unwrapped);
                }
                let eff_src = owned_path_src.as_deref().unwrap_or(src);
                let allow_assoc_types =
                    is_type_position_for_path_completion(eff_src, byte_offset, prefix.len());
                if !is_global
                    && segments.len() == 1
                    && path::src_may_declare_local_type(eff_src, &segments[0])
                    && let Some(crate::engine::LexicalTypeBinding::LocalItem {
                        block_nid,
                        item_nid,
                        kind,
                    }) = self.lookup_lexical_type_binding(
                        &tree,
                        crate_id,
                        eff_src,
                        byte_offset,
                        &segments[0],
                    )
                    && (kind != rsym_parser::SyntaxKind::MODULE
                        || tree
                            .find_child(item_nid, rsym_parser::SyntaxKind::ITEM_LIST)
                            .is_some())
                {
                    return Ok(
                        self.complete_local_item_assoc_members(path::LocalItemAssocReq {
                            tree: &tree,
                            crate_id,
                            src: eff_src,
                            byte_offset,
                            decl_block_nid: block_nid,
                            item_nid,
                            item_kind: kind,
                            prefix,
                            in_use,
                            allow_snippet: allow_call_snippet,
                            allow_record_snippet,
                            allow_assoc_types,
                            overlay: eff_overlay,
                            limit: path_cap,
                        }),
                    );
                }
                Ok(self.complete_path_members(
                    path::PathCompleteReq {
                        from_crate: crate_id,
                        from_mod,
                        inline_path: &inline_path,
                        enclosing_item,
                        resolved_path: &resolved_path,
                        src: eff_src,
                        byte_offset,
                        tree: &tree,
                        segments: &segments,
                        is_global,
                        prefix,
                        in_use,
                        allow_snippet: allow_call_snippet,
                        allow_record_snippet,
                        allow_assoc_types,
                        allow_unstable,
                        overlay: eff_overlay,
                        limit: path_cap,
                        cancel,
                    },
                    &mut attr_cache,
                ))
            }
            CompletionTrigger::IdentPrefix {
                prefix_start,
                prefix,
            } => {
                // Detect struct literal (`Point { | }`, `Point { x: 1, | }`) and struct
                // pattern (`let Point { | } = p;`, `let Point { x: px, | } = p;`) field-name slots
                // BEFORE falling back to general lexical/FST identifier completion!
                if !in_use
                    && let Some(rec_res) = self.try_complete_record_fields(
                        crate_id,
                        from_mod,
                        &inline_path,
                        enclosing_item,
                        src,
                        prefix_start,
                        prefix,
                        allow_unstable,
                        &mut attr_cache,
                        eff_overlay,
                        cap,
                    )
                {
                    return Ok(rec_res);
                }
                Ok(self.complete_ident_prefix(
                    ident::IdentCompleteReq {
                        crate_id,
                        file_id,
                        from_mod,
                        inline_path: &inline_path,
                        enclosing_item,
                        src,
                        prefix_start,
                        byte_offset,
                        prefix,
                        in_use,
                        allow_snippet: allow_call_snippet,
                        allow_auto_import: !in_use,
                        allow_unstable,
                        overlay: eff_overlay,
                        limit: cap,
                        cancel,
                    },
                    &mut attr_cache,
                ))
            }
        }
    }

    /// Validate that `gid` still refers to a live definition named `expected_name` (and if it is
    /// a disk shard definition, that its file is not currently shadowed by a `DirtyOverlay`).
    pub fn validate_def_identity(
        &self,
        gid: GlobalDefId,
        expected_name: &str,
        overlay: Option<&DirtyOverlay>,
    ) -> bool {
        if is_overlay_def(gid.local_def) {
            return overlay
                .and_then(|ov| ov.get_def(gid))
                .is_some_and(|(_, odef)| odef.name == expected_name);
        }
        if gid.local_def == MOD_ROOT {
            return self.world.crate_name(gid.crate_id) == expected_name;
        }
        let Some(shard) = self.cache.get_shard(gid.crate_id) else {
            return false;
        };
        let view = shard.view();
        let Some(rec) = view.defs().get(gid.local_def as usize) else {
            return false;
        };
        if overlay.is_some_and(|ov| ov.is_file_dirty(gid.crate_id, rec.file_id)) {
            return false;
        }
        strip_raw_ident(view.def_name(rec)) == expected_name
    }

    /// Build a completion candidate for a module/item definition, formatting function-like
    /// macros (`!(…)` / `macro_style(braces)`) and `#[cfg]`-aware signatures uniformly.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn build_mod_def_candidate(
        &self,
        crate_id: u16,
        kind: DefKind,
        name: &str,
        sig: &str,
        def_id: Option<GlobalDefId>,
        allow_snippet: bool,
        in_use: bool,
        followed_by_bang: bool,
        before_win: Option<&str>,
        sort_tier: u8,
    ) -> CompletionCandidate {
        let kind_str = kind.as_str();
        let (label, label_detail, insert_snippet) = if !in_use
            && !followed_by_bang
            && matches!(kind, DefKind::MacroRules | DefKind::MacroDef)
        {
            let (ml, ms) = format_fn_macro_completion(name, allow_snippet, before_win);
            (ml, None, ms)
        } else {
            let (ld, ins) = self.detail_and_snippet_for_crate(
                crate_id,
                kind_str,
                name,
                sig,
                allow_snippet,
                false,
            );
            (name.to_owned(), ld, ins)
        };
        make_candidate(
            label,
            kind_str,
            label_detail,
            insert_snippet,
            sort_tier,
            def_id,
        )
    }

    /// Format `(label_detail, insert_snippet)` for a definition in `crate_id` using that crate's
    /// active `#[cfg]` evaluator.
    #[inline]
    pub(super) fn detail_and_snippet_for_crate(
        &self,
        crate_id: u16,
        kind_str: &str,
        name: &str,
        sig: &str,
        allow_snippet: bool,
        strip_self: bool,
    ) -> (Option<String>, Option<String>) {
        let cfg_eval = |e: &str| self.resolver.is_overlay_cfg_active(crate_id, e);
        completion_detail_and_snippet_with_cfg(
            kind_str,
            name,
            sig,
            allow_snippet,
            strip_self,
            Some(&cfg_eval),
        )
    }
}

/// Split a Rust path string (`"::foo::bar"` or `"crate::r#mod::Item"`) into owned stripped
/// segments and a leading-`::` global flag.
pub(super) fn split_rust_path_owned(raw: &str) -> (Vec<String>, bool) {
    let trimmed = raw.trim();
    let is_global = trimmed.starts_with("::");
    let segs = trimmed
        .trim_start_matches("::")
        .split("::")
        .map(|s| strip_raw_ident(s).to_owned())
        .filter(|s| !s.is_empty())
        .collect();
    (segs, is_global)
}

/// Borrowed variant of `split_rust_path_owned`.
pub(super) fn split_rust_path_refs(raw: &str) -> (Vec<&str>, bool) {
    let trimmed = raw.trim();
    let is_global = trimmed.starts_with("::");
    let segs = trimmed
        .trim_start_matches("::")
        .split("::")
        .map(strip_raw_ident)
        .filter(|s| !s.is_empty())
        .collect();
    (segs, is_global)
}

/// Construct a standard non-import `CompletionCandidate` with matching `detail` / `label_detail`.
#[inline]
pub(super) fn make_candidate(
    label: String,
    kind: &str,
    detail: Option<String>,
    insert_snippet: Option<String>,
    sort_tier: u8,
    def_id: Option<GlobalDefId>,
) -> CompletionCandidate {
    make_candidate_parts(
        label,
        kind,
        detail.clone(),
        detail,
        insert_snippet,
        sort_tier,
        def_id,
    )
}

/// Construct a non-import `CompletionCandidate` with distinct `detail` and `label_detail`.
#[inline]
pub(super) fn make_candidate_parts(
    label: String,
    kind: &str,
    detail: Option<String>,
    label_detail: Option<String>,
    insert_snippet: Option<String>,
    sort_tier: u8,
    def_id: Option<GlobalDefId>,
) -> CompletionCandidate {
    CompletionCandidate {
        label,
        kind: kind.to_owned(),
        detail,
        label_detail,
        insert_snippet,
        sort_tier,
        def_id,
        needs_import: false,
        text_edit: None,
    }
}

/// Construct an auto-import (`needs_import = true`) `CompletionCandidate`.
#[inline]
pub(super) fn make_import_candidate(
    label: String,
    kind: &str,
    detail: Option<String>,
    label_detail: Option<String>,
    insert_snippet: Option<String>,
    sort_tier: u8,
    def_id: Option<GlobalDefId>,
) -> CompletionCandidate {
    let mut c = make_candidate_parts(
        label,
        kind,
        detail,
        label_detail,
        insert_snippet,
        sort_tier,
        def_id,
    );
    c.needs_import = true;
    c
}

/// Construct a `CompletionCandidate` carrying an explicit `CompletionTextEdit`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn make_edit_candidate(
    label: String,
    kind: &str,
    detail: Option<String>,
    label_detail: Option<String>,
    sort_tier: u8,
    byte_start: u32,
    byte_end: u32,
    new_text: String,
    is_snippet: bool,
) -> CompletionCandidate {
    let mut c = make_candidate_parts(label, kind, detail, label_detail, None, sort_tier, None);
    c.text_edit = Some(CompletionTextEdit {
        byte_start,
        byte_end,
        new_text,
        is_snippet,
    });
    c
}

/// Construct a keyword `CompletionCandidate`.
#[inline]
pub(super) fn kw_candidate(
    kw: &str,
    insert_snippet: Option<String>,
    sort_tier: u8,
) -> CompletionCandidate {
    make_candidate_parts(
        kw.to_owned(),
        "keyword",
        None,
        None,
        insert_snippet,
        sort_tier,
        None,
    )
}
