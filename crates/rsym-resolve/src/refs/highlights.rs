//! `textDocument/documentHighlight` and nested-`fn` occurrence tracking.

use std::fs;
use std::io;
use std::path::Path;

use rsym_parser::SyntaxKind;
use rsym_store::{DefKind, LineIndex};
use rustc_hash::FxHashSet;

use crate::cursor::{CursorAnalysis, CursorTarget, analyze_cursor_in_tree};
use crate::engine::{EphemeralLineCache, NavEngine};
use crate::locals::{
    HighlightKind, LocalVarResolution, extract_node_cfg_exprs, resolve_generic_type_param_in_tree,
    resolve_local_in_tree, resolve_local_in_tree_with_cfg,
};
use crate::overlay::{DirtyOverlay, is_overlay_def};
use crate::sig::{TypeExpr, strip_raw_ident};
use crate::syntax_tree::{Child, SyntaxTree};
use crate::types::{
    DocumentHighlightHit, GlobalDefId, IncomingCall, Location, NESTED_FN_LOCAL_DEF,
    ResolutionConfidence, ResolvedDef,
};

use super::scan::{
    find_def_name_byte_span, find_whole_ident_in_slice, ident_len_at, is_field_write_at,
    is_rust_primitive_type,
};

#[inline(never)]
fn sort_highlights_by_start(out: &mut [DocumentHighlightHit]) {
    rsym_store::sort_unstable_by_cmp(out, |a, b| a.byte_start.cmp(&b.byte_start));
}

#[inline(never)]
fn sort_dedup_occs(occs: &mut Vec<(u32, u32, bool)>) {
    rsym_store::sort_unstable_by_cmp(occs, |a, b| a.0.cmp(&b.0).then_with(|| b.2.cmp(&a.2)));
    occs.dedup_by_key(|o| o.0);
}

impl NavEngine {
    // ========================================================================
    // 6a. Document Highlights & Viewport Inlay Hints
    // ========================================================================

    /// Compute LSP `textDocument/documentHighlight` spans in the current document:
    /// - For local variables: exact lexical-scope Read/Write highlights (shadowing-aware!).
    /// - For items/methods/fields: verified occurrences in the current file only.
    pub fn document_highlights_at_offset(
        &self,
        file: &Path,
        byte_offset: u32,
        src_override: Option<&str>,
    ) -> io::Result<Vec<DocumentHighlightHit>> {
        self.document_highlights_with_overlay(file, byte_offset, src_override, None)
    }

    pub fn document_highlights_with_overlay(
        &self,
        file: &Path,
        byte_offset: u32,
        src_override: Option<&str>,
        overlay: Option<&DirtyOverlay>,
    ) -> io::Result<Vec<DocumentHighlightHit>> {
        let loaded = self.resolve_file_overlay(file, src_override, overlay)?;
        let (crate_id, file_id, resolved_path, src, eff_overlay) = (
            loaded.crate_id,
            loaded.file_id,
            &loaded.resolved_path,
            &*loaded.src,
            loaded.overlay(),
        );
        // 1. Local variable lexical-scope Read/Write highlights (honoring active #[cfg] predicates)!
        let tree = SyntaxTree::build_for_offset(src, byte_offset);
        let fallback_cfg = rsym_cfg::CfgOptions::host_fallback();
        let cfg_eval =
            |expr: &str| self.is_cfg_expr_active_for_crate(crate_id, expr, &fallback_cfg);
        if let Some(local) =
            resolve_local_in_tree_with_cfg(&tree, src, byte_offset, None, Some(&cfg_eval))
        {
            let mut out: Vec<DocumentHighlightHit> = local
                .occurrences
                .into_iter()
                .map(|o| DocumentHighlightHit {
                    byte_start: o.byte_start,
                    byte_len: o.byte_len,
                    kind: o.kind,
                })
                .collect();
            // On shorthand struct literal (`Point { x }`) or pattern (`let Point { x } = p`),
            // merge the field's highlights in the current file alongside the local binding.
            if let Some((struct_path, is_global, field_name)) =
                crate::cursor::shorthand_record_field_at(&tree, src, byte_offset)
            {
                let analysis = analyze_cursor_in_tree(&tree, src, byte_offset);
                let field_analysis = CursorAnalysis {
                    target: Some(CursorTarget::RecordField {
                        struct_path,
                        is_global,
                        field_name: field_name.clone(),
                    }),
                    ident_at_cursor: Some(field_name),
                    cursor_span: analysis.cursor_span,
                    self_type: analysis.self_type,
                    enclosing_fn_name: analysis.enclosing_fn_name,
                };
                let fres = self.resolve_cursor_target_with_confidence(
                    &tree,
                    crate_id,
                    file_id,
                    src,
                    byte_offset,
                    &field_analysis,
                    eff_overlay,
                    None,
                );
                if matches!(
                    fres.confidence,
                    ResolutionConfidence::Exact | ResolutionConfidence::Inferred
                ) && let Some(fid) = fres.defs.into_iter().next()
                    && let Some(finfo) = self.resolver.def_info(fid, eff_overlay)
                {
                    let fmeta = self.extract_ref_meta(Some(fid), &finfo.name, eff_overlay);
                    let ident_len = finfo.name.len() as u32;
                    let mut seen: FxHashSet<u32> = out.iter().map(|h| h.byte_start).collect();
                    let file_matches = self.scan_source_refs_verified(
                        super::stage2::SourceRefsScanReq {
                            crate_id,
                            file_id,
                            src,
                            meta: &fmeta,
                            target_id: Some(fid),
                            overlay: eff_overlay,
                            incoming_calls_only: false,
                        },
                        None,
                    );
                    for (off, _ctx) in file_matches {
                        if seen.insert(off) {
                            let hit_len = ident_len_at(src, off as usize) as u32;
                            let eff_len = if hit_len > 0 { hit_len } else { ident_len };
                            let kind = if is_field_write_at(src, off, eff_len) {
                                HighlightKind::Write
                            } else {
                                HighlightKind::Read
                            };
                            out.push(DocumentHighlightHit {
                                byte_start: off,
                                byte_len: eff_len,
                                kind,
                            });
                        }
                    }
                    sort_highlights_by_start(&mut out);
                }
            }
            return Ok(out);
        }

        if let Some(gp) = resolve_generic_type_param_in_tree(&tree, src, byte_offset) {
            return Ok(gp
                .occurrences
                .into_iter()
                .map(|o| DocumentHighlightHit {
                    byte_start: o.byte_start,
                    byte_len: o.byte_len,
                    kind: o.kind,
                })
                .collect());
        }

        if let Some((_, occs, _)) = collect_nested_fn_occurrences(
            &tree,
            src,
            byte_offset,
            crate_id,
            self.world.crate_name(crate_id),
            resolved_path,
        ) {
            return Ok(occs
                .into_iter()
                .map(|(bs, bl, is_decl)| DocumentHighlightHit {
                    byte_start: bs,
                    byte_len: bl,
                    kind: if is_decl {
                        HighlightKind::Write
                    } else {
                        HighlightKind::Read
                    },
                })
                .collect());
        }

        // 2. Non-local symbol: scan ONLY the current document (item-level + function bodies).
        let analysis = analyze_cursor_in_tree(&tree, src, byte_offset);
        let resolution = self.resolve_cursor_target_with_confidence(
            &tree,
            crate_id,
            file_id,
            src,
            byte_offset,
            &analysis,
            eff_overlay,
            None,
        );
        let target_id = match resolution.confidence {
            ResolutionConfidence::Fallback => return Ok(Vec::new()),
            ResolutionConfidence::Exact | ResolutionConfidence::Inferred => {
                resolution.defs.into_iter().next()
            }
            ResolutionConfidence::Ambiguous => {
                if matches!(
                    analysis.target,
                    Some(CursorTarget::Path { .. } | CursorTarget::UsePath { .. })
                ) {
                    let non_macros: Vec<GlobalDefId> = resolution
                        .defs
                        .into_iter()
                        .filter(|&gid| {
                            self.resolver.def_info(gid, eff_overlay).is_some_and(|i| {
                                !matches!(i.kind, DefKind::MacroRules | DefKind::MacroDef)
                            })
                        })
                        .collect();
                    if non_macros.len() == 1 {
                        Some(non_macros[0])
                    } else {
                        return Ok(Vec::new());
                    }
                } else {
                    return Ok(Vec::new());
                }
            }
        };
        let Some(target_id_val) = target_id else {
            return Ok(Vec::new());
        };
        let target_id = Some(target_id_val);
        let Some(ident) = self
            .resolver
            .def_info(target_id_val, eff_overlay)
            .map(|i| i.name)
            .or(analysis.ident_at_cursor)
        else {
            return Ok(Vec::new());
        };
        let meta = self.extract_ref_meta(target_id, &ident, eff_overlay);
        let ident_len = ident.len() as u32;
        let mut out: Vec<DocumentHighlightHit> = Vec::new();
        let mut seen: FxHashSet<u32> = FxHashSet::default();

        // Include definition site if in this file!
        let mut loc_cache = EphemeralLineCache::default();
        if let Some(tid) = target_id {
            if is_overlay_def(tid.local_def)
                && let Some(ov) = eff_overlay
                && let Some((of, od)) = ov.get_def(tid)
                && (of.path == *resolved_path
                    || fs::canonicalize(&of.path)
                        .map(rsym_store::strip_windows_verbatim)
                        .ok()
                        == fs::canonicalize(resolved_path)
                            .map(rsym_store::strip_windows_verbatim)
                            .ok())
                && od.name_len > 0
                && seen.insert(od.name_start)
            {
                out.push(DocumentHighlightHit {
                    byte_start: od.name_start,
                    byte_len: od.name_len,
                    kind: HighlightKind::Write,
                });
            } else if let Some(rd) = self.format_resolved_def(tid, eff_overlay, &mut loc_cache)
                && (Path::new(&rd.location.file) == resolved_path
                    || fs::canonicalize(&rd.location.file)
                        .map(rsym_store::strip_windows_verbatim)
                        .ok()
                        == fs::canonicalize(resolved_path)
                            .map(rsym_store::strip_windows_verbatim)
                            .ok())
            {
                let slice_start = (rd.location.byte_start as usize).min(src.len());
                let slice_end = rd
                    .location
                    .byte_start
                    .saturating_add(rd.location.byte_len)
                    .min(src.len() as u32) as usize;
                if let Some(rel) = find_whole_ident_in_slice(&src[slice_start..slice_end], &ident) {
                    let bs = (slice_start + rel) as u32;
                    if seen.insert(bs) {
                        out.push(DocumentHighlightHit {
                            byte_start: bs,
                            byte_len: ident_len,
                            kind: HighlightKind::Write,
                        });
                    }
                }
            }
        }

        // Scan item-level and all fn bodies in this single file (with Tier 2 receiver check!).
        let file_matches = self.scan_source_refs_verified(
            super::stage2::SourceRefsScanReq {
                crate_id,
                file_id,
                src,
                meta: &meta,
                target_id,
                overlay: eff_overlay,
                incoming_calls_only: false,
            },
            None,
        );
        for (off, _ctx) in file_matches {
            if seen.insert(off) {
                let hit_len = ident_len_at(src, off as usize) as u32;
                let eff_len = if hit_len > 0 { hit_len } else { ident_len };
                let kind = if meta.kind == DefKind::Field && is_field_write_at(src, off, eff_len) {
                    HighlightKind::Write
                } else {
                    HighlightKind::Read
                };
                out.push(DocumentHighlightHit {
                    byte_start: off,
                    byte_len: eff_len,
                    kind,
                });
            }
        }
        // On a trait method declaration (`trait Measure { fn measure }`), also highlight
        // overriding `impl Measure for T { fn measure }` definitions in the current file!
        if meta.is_trait_method
            && meta.target_is_trait_decl
            && let Some(t_tr) = meta.target_trait_def
        {
            let overrides = self.find_trait_item_override_defs(
                t_tr,
                &meta.qual,
                &meta.ident,
                meta.kind,
                100,
                eff_overlay,
                None,
            );
            let canon_cur = fs::canonicalize(resolved_path)
                .map(rsym_store::strip_windows_verbatim)
                .ok();
            for (oid, _) in overrides {
                if let Some(rd) = self.format_resolved_def(oid, eff_overlay, &mut loc_cache) {
                    let same_file = Path::new(&rd.location.file) == resolved_path
                        || (canon_cur.is_some()
                            && fs::canonicalize(&rd.location.file)
                                .map(rsym_store::strip_windows_verbatim)
                                .ok()
                                == canon_cur);
                    if same_file
                        && let Some((ns, ne)) = find_def_name_byte_span(
                            src,
                            rd.location.byte_start,
                            rd.location.byte_len,
                            &rd.name,
                        )
                        && seen.insert(ns)
                    {
                        out.push(DocumentHighlightHit {
                            byte_start: ns,
                            byte_len: ne.saturating_sub(ns),
                            kind: HighlightKind::Write,
                        });
                    }
                }
            }
        }
        sort_highlights_by_start(&mut out);
        Ok(out)
    }
}

/// Outcome of lexically resolving a nested `fn` declaration at a cursor byte offset.
pub(crate) enum NestedFnLookup {
    /// Cursor does not resolve to an in-scope nested `fn` (may still resolve globally).
    NotFound,
    /// Cursor uniquely resolves to a single lexically enclosing nested `fn`.
    Unique(ResolvedDef),
    /// Multiple same-named nested `fn` declarations exist in the innermost matching block;
    /// callers must NOT fall through to an unrelated global `fn` of the same name.
    Ambiguous(Vec<ResolvedDef>),
}

enum NestedFnNodeLookup {
    NotFound,
    Unique { fn_nid: u32, owner_block: u32 },
    Ambiguous { fn_nids: Vec<u32> },
}

fn is_unqualified_value_path_ident(tree: &SyntaxTree, ancestors: &[u32]) -> bool {
    if ancestors.len() < 4 {
        return false;
    }
    let nr = ancestors[0];
    let seg = ancestors[1];
    let path = ancestors[2];
    let path_expr = ancestors[3];
    if tree.nodes[nr as usize].kind != SyntaxKind::NAME_REF
        || tree.nodes[seg as usize].kind != SyntaxKind::PATH_SEGMENT
        || tree.nodes[path as usize].kind != SyntaxKind::PATH
        || tree.nodes[path_expr as usize].kind != SyntaxKind::PATH_EXPR
    {
        return false;
    }
    // Reject qualified paths (`crate::inner`, `self::inner`, `foo::inner`).
    if tree.find_child(path, SyntaxKind::PATH).is_some() {
        return false;
    }
    // Reject leading `::inner` global paths.
    let has_colon2 = |nid: u32| {
        tree.nodes[nid as usize].children.iter().any(
            |&ch| matches!(ch, Child::Tok(t) if tree.tokens[t as usize].kind == SyntaxKind::COLON2),
        )
    };
    !has_colon2(path) && !has_colon2(seg)
}

fn collect_direct_matching_fns_in_block(
    tree: &SyntaxTree,
    src: &str,
    block_nid: u32,
    ident: &str,
    out: &mut Vec<u32>,
) {
    let mut check_fn = |nid: u32| {
        let node = &tree.nodes[nid as usize];
        if node.kind == SyntaxKind::FN
            && node.byte_start != u32::MAX
            && let Some(nn) = tree.find_child(nid, SyntaxKind::NAME)
            && let Some(nt) = tree.first_ident_tok(nn)
            && strip_raw_ident(tree.raw_tok_text(src, nt)) == ident
        {
            out.push(nid);
        }
    };
    for child in tree.child_nodes(block_nid) {
        let ck = tree.nodes[child as usize].kind;
        if ck == SyntaxKind::FN {
            check_fn(child);
        } else if ck == SyntaxKind::STMT_LIST {
            for stmt in tree.child_nodes(child) {
                check_fn(stmt);
            }
        }
    }
}

fn lookup_nested_fn_node_at_cursor(
    tree: &SyntaxTree,
    src: &str,
    byte_offset: u32,
) -> NestedFnNodeLookup {
    let Some(tid) = tree.find_token_at(byte_offset) else {
        return NestedFnNodeLookup::NotFound;
    };
    let tok = tree.tokens[tid as usize];
    let ancestors = tree.ancestors(tok.parent);
    let enclosing_fns: Vec<u32> = ancestors
        .iter()
        .copied()
        .filter(|&a| tree.nodes[a as usize].kind == SyntaxKind::FN)
        .collect();
    if enclosing_fns.is_empty() {
        return NestedFnNodeLookup::NotFound;
    }
    let outermost_fn = *enclosing_fns.last().unwrap();

    // Case 1: Cursor sits directly on a nested `fn`'s own `NAME` (or `fn` keyword when called
    // via CallHierarchyItem `byteStart`) — nested means >= 2 enclosing `FN`s.
    if enclosing_fns.len() >= 2
        && ((tok.kind == SyntaxKind::IDENT
            && ancestors
                .first()
                .is_some_and(|&n0| tree.nodes[n0 as usize].kind == SyntaxKind::NAME)
            && ancestors.get(1) == Some(&enclosing_fns[0]))
            || (tok.kind == SyntaxKind::FN_KW && ancestors.first() == Some(&enclosing_fns[0])))
    {
        let fn_nid = enclosing_fns[0];
        let fn_ancs = tree.ancestors(tree.nodes[fn_nid as usize].parent);
        let owner_block = fn_ancs
            .iter()
            .copied()
            .take_while(|&a| a != outermost_fn)
            .find(|&a| tree.nodes[a as usize].kind == SyntaxKind::BLOCK_EXPR)
            .unwrap_or(enclosing_fns[1]);
        return NestedFnNodeLookup::Unique {
            fn_nid,
            owner_block,
        };
    }

    // Case 2: Cursor sits on an unqualified single-segment value path expression inside a function
    // body, NOT shadowed by a local variable/param/closure binding. Walk lexical `BLOCK_EXPR`
    // ancestors innermost-first (stopping at `outermost_fn`) so sibling blocks never leak and
    // inner nested `fn` declarations shadow outer ones.
    if tok.kind != SyntaxKind::IDENT || !is_unqualified_value_path_ident(tree, &ancestors) {
        return NestedFnNodeLookup::NotFound;
    }
    if resolve_local_in_tree(tree, src, byte_offset).is_some() {
        return NestedFnNodeLookup::NotFound;
    }
    let ident = strip_raw_ident(tree.raw_tok_text(src, tid));
    let mut matches = Vec::new();
    for &a in &ancestors {
        if tree.nodes[a as usize].kind == SyntaxKind::BLOCK_EXPR {
            matches.clear();
            collect_direct_matching_fns_in_block(tree, src, a, ident, &mut matches);
            match matches.len() {
                0 => {}
                1 => {
                    return NestedFnNodeLookup::Unique {
                        fn_nid: matches[0],
                        owner_block: a,
                    };
                }
                _ => {
                    return NestedFnNodeLookup::Ambiguous { fn_nids: matches };
                }
            }
        }
        if a == outermost_fn {
            break;
        }
    }
    NestedFnNodeLookup::NotFound
}

fn format_nested_fn_node(
    tree: &SyntaxTree,
    src: &str,
    fn_nid: u32,
    crate_id: u16,
    crate_name: &str,
    resolved_path: &Path,
    idx: &LineIndex,
) -> Option<ResolvedDef> {
    let node = &tree.nodes[fn_nid as usize];
    let name_node = tree.find_child(fn_nid, SyntaxKind::NAME)?;
    let name_tok = tree.first_ident_tok(name_node)?;
    let name = strip_raw_ident(tree.raw_tok_text(src, name_tok)).to_owned();
    let raw_full = src
        .get((node.byte_start as usize).min(src.len())..(node.byte_end as usize).min(src.len()))
        .unwrap_or("");
    let raw_sig = raw_full
        .split_once('{')
        .map_or(raw_full, |(hdr, _)| hdr)
        .trim();
    let signature = raw_sig.split_whitespace().collect::<Vec<_>>().join(" ");
    let (line, col) = idx.line_col(node.byte_start);
    let (end_line, end_col) = idx.line_col(node.byte_end);
    Some(ResolvedDef {
        crate_name: crate_name.to_owned(),
        crate_id,
        local_def: NESTED_FN_LOCAL_DEF,
        name,
        kind: "fn".to_owned(),
        visibility: "private".to_owned(),
        signature,
        module_path: "local".to_owned(),
        location: Location {
            file: resolved_path.to_string_lossy().into_owned(),
            line,
            col,
            end_line,
            end_col,
            byte_start: node.byte_start,
            byte_len: node.byte_end.saturating_sub(node.byte_start),
        },
    })
}

/// Lexically resolve a nested `fn` declaration at `byte_offset`, distinguishing unique matches
/// from ambiguous same-block duplicates (never silently falling back to a same-named global `fn`).
pub(crate) fn lookup_nested_fn_at_cursor(
    tree: &SyntaxTree,
    src: &str,
    byte_offset: u32,
    crate_id: u16,
    crate_name: &str,
    resolved_path: &Path,
) -> NestedFnLookup {
    match lookup_nested_fn_node_at_cursor(tree, src, byte_offset) {
        NestedFnNodeLookup::NotFound => NestedFnLookup::NotFound,
        NestedFnNodeLookup::Unique { fn_nid, .. } => {
            let idx = LineIndex::new(src);
            match format_nested_fn_node(
                tree,
                src,
                fn_nid,
                crate_id,
                crate_name,
                resolved_path,
                &idx,
            ) {
                Some(rd) => NestedFnLookup::Unique(rd),
                None => NestedFnLookup::NotFound,
            }
        }
        NestedFnNodeLookup::Ambiguous { fn_nids } => {
            let idx = LineIndex::new(src);
            let cands: Vec<ResolvedDef> = fn_nids
                .into_iter()
                .filter_map(|nid| {
                    format_nested_fn_node(tree, src, nid, crate_id, crate_name, resolved_path, &idx)
                })
                .collect();
            if cands.len() == 1 {
                NestedFnLookup::Unique(cands.into_iter().next().unwrap())
            } else if cands.len() >= 2 {
                NestedFnLookup::Ambiguous(cands)
            } else {
                NestedFnLookup::NotFound
            }
        }
    }
}

/// Locate a unique nested `fn` declaration inside an enclosing function body when the cursor sits
/// on its declaration name or an unshadowed lexically scoped reference to it.
pub(crate) fn find_nested_fn_def_at_cursor(
    tree: &SyntaxTree,
    src: &str,
    byte_offset: u32,
    crate_id: u16,
    crate_name: &str,
    resolved_path: &Path,
) -> Option<ResolvedDef> {
    match lookup_nested_fn_at_cursor(tree, src, byte_offset, crate_id, crate_name, resolved_path) {
        NestedFnLookup::Unique(rd) => Some(rd),
        NestedFnLookup::NotFound | NestedFnLookup::Ambiguous(_) => None,
    }
}

impl NavEngine {
    /// Compute `callHierarchy/incomingCalls` for a nested `fn` declared inside an enclosing
    /// function body (`fn caller() { fn nested() {} nested(9); }`).
    pub(super) fn incoming_calls_for_nested_fn(
        &self,
        file: &Path,
        byte_offset: u32,
        src_override: Option<&str>,
        overlay: Option<&DirtyOverlay>,
        nested_def: &ResolvedDef,
        loc_cache: &mut EphemeralLineCache,
    ) -> io::Result<Vec<IncomingCall>> {
        let (crate_id, file_id, resolved_path) = self.locate_file(file)?;
        let owned;
        let src = match src_override {
            Some(s) => s,
            None => {
                owned = fs::read_to_string(&resolved_path)?;
                &owned
            }
        };
        let tree = SyntaxTree::build_for_offset(src, byte_offset);
        let NestedFnNodeLookup::Unique {
            fn_nid: target_fn_nid,
            owner_block,
        } = lookup_nested_fn_node_at_cursor(&tree, src, byte_offset)
        else {
            return Ok(Vec::new());
        };
        let owner_ancs = tree.ancestors(owner_block);
        let Some(outer_fn_nid) = owner_ancs
            .iter()
            .copied()
            .rfind(|&a| tree.nodes[a as usize].kind == SyntaxKind::FN)
        else {
            return Ok(Vec::new());
        };
        let outer_node = &tree.nodes[outer_fn_nid as usize];
        let scope_node = &tree.nodes[owner_block as usize];
        let nested_start = nested_def.location.byte_start;
        let nested_end = nested_start.saturating_add(nested_def.location.byte_len);

        // Resolve the enclosing outer function's `ResolvedDef` (from overlay or shard).
        let caller_gid = overlay
            .and_then(|ov| ov.get(crate_id, file_id))
            .and_then(|of| {
                of.defs
                    .iter()
                    .find(|d| {
                        d.kind == DefKind::Fn
                            && d.span_start <= outer_node.byte_start
                            && outer_node.byte_start < d.span_start.saturating_add(d.span_len)
                    })
                    .map(|d| of.global_def_id(d.idx))
            })
            .or_else(|| {
                let shard = self.cache.get_shard(crate_id)?;
                let mt = self.resolver.get_mod_tree(crate_id)?;
                let view = shard.view();
                let fn_idx = mt.enclosing_fn_for_offset(&view, file_id, outer_node.byte_start)?;
                Some(GlobalDefId {
                    crate_id,
                    local_def: fn_idx,
                })
            });
        let Some(outer_caller_def) =
            caller_gid.and_then(|gid| self.format_resolved_def(gid, overlay, loc_cache))
        else {
            return Ok(Vec::new());
        };

        let idx = LineIndex::new(src);
        let file_str = resolved_path.to_string_lossy().into_owned();
        let crate_name = self.world.crate_name(crate_id);
        let mut by_caller: rustc_hash::FxHashMap<u32, (ResolvedDef, Vec<Location>)> =
            rustc_hash::FxHashMap::default();
        for (nid_u, node) in tree.nodes.iter().enumerate() {
            if node.kind != SyntaxKind::CALL_EXPR
                || node.byte_start == u32::MAX
                || node.byte_start < scope_node.byte_start
                || node.byte_end > scope_node.byte_end
            {
                continue;
            }
            // Exclude calls inside the nested fn itself (keep enclosing/sibling caller sites).
            if node.byte_start >= nested_start && node.byte_end <= nested_end {
                continue;
            }
            let Some(callee) = tree.first_non_attr_child(nid_u as u32) else {
                continue;
            };
            if tree.nodes[callee as usize].kind != SyntaxKind::PATH_EXPR {
                continue;
            }
            let Some(path_node) = tree.find_child(callee, SyntaxKind::PATH) else {
                continue;
            };
            let Some(tok) = matching_nested_fn_call_token(
                &tree,
                src,
                path_node,
                &nested_def.name,
                target_fn_nid,
            ) else {
                continue;
            };
            let call_fn = tree.enclosing_fn(nid_u as u32).unwrap_or(outer_fn_nid);
            let caller_def = if call_fn == outer_fn_nid {
                outer_caller_def.clone()
            } else if let Some(sib) = format_nested_fn_node(
                &tree,
                src,
                call_fn,
                crate_id,
                crate_name,
                &resolved_path,
                &idx,
            ) {
                sib
            } else {
                outer_caller_def.clone()
            };
            let (line, col) = idx.line_col(tok.byte_start);
            let (end_line, end_col) = idx.line_col(tok.byte_end);
            let site = Location {
                file: file_str.clone(),
                line,
                col,
                end_line,
                end_col,
                byte_start: tok.byte_start,
                byte_len: tok.byte_end.saturating_sub(tok.byte_start),
            };
            by_caller
                .entry(call_fn)
                .or_insert_with(|| (caller_def, Vec::new()))
                .1
                .push(site);
        }
        let mut out: Vec<IncomingCall> = by_caller
            .into_values()
            .map(|(caller, call_sites)| IncomingCall { caller, call_sites })
            .collect();
        rsym_store::sort_unstable_by_cmp(&mut out, |a, b| {
            a.caller
                .location
                .byte_start
                .cmp(&b.caller.location.byte_start)
        });
        Ok(out)
    }
}

type NestedFnOccurrences = (ResolvedDef, Vec<(u32, u32, bool)>, String);

/// Collect all occurrences `(byte_start, byte_len, is_decl)` of a nested `fn` inside its
/// lexically enclosing block (for `textDocument/references` and `textDocument/documentHighlight`).
pub(super) fn collect_nested_fn_occurrences(
    tree: &SyntaxTree,
    src: &str,
    byte_offset: u32,
    crate_id: u16,
    crate_name: &str,
    resolved_path: &Path,
) -> Option<NestedFnOccurrences> {
    // Cursor directly on the `fn` keyword of a nested `fn` targets exit-point highlights
    // (`goto_ref_fn_kw`), not nested-fn caller lookup (which `CallHierarchy` handles via
    // `lookup_nested_fn_at_cursor`).
    if tree
        .find_token_at(byte_offset)
        .is_some_and(|tid| tree.tokens[tid as usize].kind == SyntaxKind::FN_KW)
    {
        return None;
    }
    let NestedFnNodeLookup::Unique {
        fn_nid: target_fn_nid,
        owner_block,
    } = lookup_nested_fn_node_at_cursor(tree, src, byte_offset)
    else {
        return None;
    };
    let idx = LineIndex::new(src);
    let mut nested_def = format_nested_fn_node(
        tree,
        src,
        target_fn_nid,
        crate_id,
        crate_name,
        resolved_path,
        &idx,
    )?;
    let owner_ancs = tree.ancestors(owner_block);
    let outer_fn_nid = owner_ancs
        .iter()
        .copied()
        .find(|&a| tree.nodes[a as usize].kind == SyntaxKind::FN)
        .or_else(|| {
            owner_ancs
                .iter()
                .copied()
                .rfind(|&a| tree.nodes[a as usize].kind == SyntaxKind::FN)
        })?;
    let scope_node = &tree.nodes[owner_block as usize];
    let owner_name = tree
        .find_child(outer_fn_nid, SyntaxKind::NAME)
        .and_then(|nn| tree.first_ident_tok(nn))
        .map(|nt| strip_raw_ident(tree.raw_tok_text(src, nt)).to_owned())
        .unwrap_or_default();

    let mut occs: Vec<(u32, u32, bool)> = Vec::new();
    let mut decl_span: Option<(u32, u32)> = None;

    // 1. Exact declaration name token of `target_fn_nid`.
    if let Some(nn) = tree.find_child(target_fn_nid, SyntaxKind::NAME)
        && let Some(nt) = tree.first_ident_tok(nn)
    {
        let tok = tree.tokens[nt as usize];
        let len = tok.byte_end.saturating_sub(tok.byte_start);
        decl_span = Some((tok.byte_start, len));
        occs.push((tok.byte_start, len, true));
    }
    if let Some((ds, dl)) = decl_span {
        let (ln, cl) = idx.line_col(ds);
        let (eln, ecl) = idx.line_col(ds.saturating_add(dl));
        nested_def.location.line = ln;
        nested_def.location.col = cl;
        nested_def.location.end_line = eln;
        nested_def.location.end_col = ecl;
        nested_def.location.byte_start = ds;
        nested_def.location.byte_len = dl;
    }

    // 2. If `target_fn_nid` lives inside a local `impl LocalTy { fn method(..) }` block inside a
    //    function body, collect its method calls (`.method(...)`) and qualified associated calls
    //    (`LocalTy::method` / `Self::method`) inside `owner_block`.
    let fn_ancs = tree.ancestors(tree.nodes[target_fn_nid as usize].parent);
    let enclosing_local_impl = fn_ancs
        .iter()
        .copied()
        .take_while(|&a| a != owner_block)
        .find(|&a| tree.nodes[a as usize].kind == SyntaxKind::IMPL);
    if let Some(impl_nid) = enclosing_local_impl {
        let has_self = tree
            .find_child(target_fn_nid, SyntaxKind::PARAM_LIST)
            .and_then(|pl| tree.find_child(pl, SyntaxKind::SELF_PARAM))
            .is_some();
        let impl_hdr = tree.node_text(src, impl_nid);
        let impl_hdr_prefix = impl_hdr.split_once('{').map_or(impl_hdr, |(h, _)| h);
        let parsed_impl = crate::sig::parse_impl_header(impl_hdr_prefix);
        let impl_self_head = parsed_impl.self_type_head;

        for (nid_u, node) in tree.nodes.iter().enumerate() {
            if node.byte_start == u32::MAX
                || node.byte_start < scope_node.byte_start
                || node.byte_end > scope_node.byte_end
            {
                continue;
            }
            if has_self && node.kind == SyntaxKind::METHOD_CALL_EXPR {
                if let Some(nr) = tree.find_child(nid_u as u32, SyntaxKind::NAME_REF)
                    && let Some(nt) = tree.first_ident_tok(nr)
                {
                    let tok = tree.tokens[nt as usize];
                    if strip_raw_ident(tree.raw_tok_text(src, nt)) == nested_def.name {
                        occs.push((
                            tok.byte_start,
                            tok.byte_end.saturating_sub(tok.byte_start),
                            false,
                        ));
                    }
                }
            } else if node.kind == SyntaxKind::PATH_EXPR
                && let Some(path_node) = tree.find_child(nid_u as u32, SyntaxKind::PATH)
                && let Some(qual_path) = tree.find_child(path_node, SyntaxKind::PATH)
                && let Some(seg) = tree.find_child(path_node, SyntaxKind::PATH_SEGMENT)
                && let Some(nt) = tree.first_ident_tok(seg)
            {
                let tok = tree.tokens[nt as usize];
                if strip_raw_ident(tree.raw_tok_text(src, nt)) == nested_def.name {
                    let qual_txt = tree.node_text(src, qual_path).trim();
                    let qual_last = qual_txt
                        .rsplit("::")
                        .next()
                        .map(|s| strip_raw_ident(s.split('<').next().unwrap_or(s).trim()))
                        .unwrap_or("");
                    if qual_last == "Self"
                        || (!impl_self_head.is_empty() && qual_last == impl_self_head)
                    {
                        occs.push((
                            tok.byte_start,
                            tok.byte_end.saturating_sub(tok.byte_start),
                            false,
                        ));
                    }
                }
            }
        }
        sort_dedup_occs(&mut occs);
        return Some((nested_def, occs, owner_name));
    }

    // 3. Collect every unshadowed single-segment `PATH_EXPR` inside `owner_block` whose lexical
    //    binding resolves to `target_fn_nid` (including recursive self-calls & sibling nested fns).
    for (nid_u, node) in tree.nodes.iter().enumerate() {
        if node.kind != SyntaxKind::PATH_EXPR
            || node.byte_start == u32::MAX
            || node.byte_start < scope_node.byte_start
            || node.byte_end > scope_node.byte_end
        {
            continue;
        }
        let Some(path_node) = tree.find_child(nid_u as u32, SyntaxKind::PATH) else {
            continue;
        };
        let Some(tok) =
            matching_nested_fn_call_token(tree, src, path_node, &nested_def.name, target_fn_nid)
        else {
            continue;
        };
        occs.push((
            tok.byte_start,
            tok.byte_end.saturating_sub(tok.byte_start),
            false,
        ));
    }
    // 4. Also collect unshadowed calls to `target_fn_nid` inside macro token trees
    //    (e.g. `assert!(valid_json_content_type("...").await)`), excluding `#[attr(...)]`,
    //    member accesses (`.f` / `::f`), and struct field keys (`f: val`).
    let decl_byte = decl_span.map(|(s, _)| s);
    for (tok_idx, t) in tree.tokens.iter().enumerate() {
        if t.kind != SyntaxKind::IDENT
            || t.byte_start < scope_node.byte_start
            || t.byte_end > scope_node.byte_end
            || decl_byte == Some(t.byte_start)
        {
            continue;
        }
        if strip_raw_ident(tree.raw_tok_text(src, tok_idx as u32)) != nested_def.name {
            continue;
        }
        let t_ancs = tree.ancestors(t.parent);
        let in_macro_tt = t_ancs
            .iter()
            .any(|&a| tree.nodes[a as usize].kind == SyntaxKind::TOKEN_TREE)
            && !t_ancs
                .iter()
                .any(|&a| tree.nodes[a as usize].kind == SyntaxKind::ATTR);
        if !in_macro_tt {
            continue;
        }
        if t_ancs
            .iter()
            .take_while(|&&a| a != owner_block)
            .any(|&a| tree.nodes[a as usize].kind == SyntaxKind::MODULE)
        {
            continue;
        }
        let prev_non_trivia = (0..tok_idx)
            .rev()
            .find(|&pi| !tree.tokens[pi].kind.is_trivia());
        let next_non_trivia =
            ((tok_idx + 1)..tree.tokens.len()).find(|&ni| !tree.tokens[ni].kind.is_trivia());
        let preceded_by_member_or_decl = prev_non_trivia.is_some_and(|pi| {
            matches!(
                tree.tokens[pi].kind,
                SyntaxKind::DOT
                    | SyntaxKind::COLON2
                    | SyntaxKind::FN_KW
                    | SyntaxKind::LET_KW
                    | SyntaxKind::MUT_KW
                    | SyntaxKind::STRUCT_KW
                    | SyntaxKind::ENUM_KW
                    | SyntaxKind::CONST_KW
                    | SyntaxKind::STATIC_KW
                    | SyntaxKind::TYPE_KW
                    | SyntaxKind::MOD_KW
                    | SyntaxKind::TRAIT_KW
            ) || (tree.tokens[pi].kind == SyntaxKind::COLON
                && pi > 0
                && tree.tokens[pi - 1].kind == SyntaxKind::COLON
                && tree.tokens[pi - 1].byte_end == tree.tokens[pi].byte_start)
        });
        let followed_by_single_colon_or_bang = next_non_trivia.is_some_and(|ni| {
            tree.tokens[ni].kind == SyntaxKind::BANG
                || (tree.tokens[ni].kind == SyntaxKind::COLON
                    && !(ni + 1 < tree.tokens.len()
                        && tree.tokens[ni + 1].kind == SyntaxKind::COLON
                        && tree.tokens[ni].byte_end == tree.tokens[ni + 1].byte_start))
        });
        if preceded_by_member_or_decl || followed_by_single_colon_or_bang {
            continue;
        }
        if find_enclosing_local_resolution_by_name(
            tree,
            src,
            t.parent,
            t.byte_start,
            &nested_def.name,
            None,
        )
        .is_some()
        {
            continue;
        }
        occs.push((t.byte_start, t.byte_end.saturating_sub(t.byte_start), false));
    }
    sort_dedup_occs(&mut occs);
    Some((nested_def, occs, owner_name))
}

#[inline]
fn nested_local_item_kind_str(kind: SyntaxKind) -> Option<&'static str> {
    match kind {
        SyntaxKind::CONST => Some("const"),
        SyntaxKind::STATIC => Some("static"),
        SyntaxKind::STRUCT => Some("struct"),
        SyntaxKind::ENUM => Some("enum"),
        SyntaxKind::UNION => Some("union"),
        SyntaxKind::TYPE_ALIAS => Some("type"),
        SyntaxKind::MODULE => Some("mod"),
        _ => None,
    }
}

#[inline]
fn is_unit_struct_node(tree: &SyntaxTree, nid: u32) -> bool {
    tree.nodes[nid as usize].kind == SyntaxKind::STRUCT
        && tree
            .find_child(nid, SyntaxKind::RECORD_FIELD_LIST)
            .is_none()
        && tree.find_child(nid, SyntaxKind::TUPLE_FIELD_LIST).is_none()
}

#[inline]
fn struct_has_value_ns(tree: &SyntaxTree, nid: u32) -> bool {
    // Both unit structs (`struct Foo;`) AND tuple structs (`struct SendOnDrop(T);`) define a
    // value-namespace constructor in Rust; only braced record structs (`struct Foo { .. }`) are
    // type-namespace-only.
    tree.nodes[nid as usize].kind == SyntaxKind::STRUCT
        && tree
            .find_child(nid, SyntaxKind::RECORD_FIELD_LIST)
            .is_none()
}

#[inline]
fn local_item_namespaces(tree: &SyntaxTree, nid: u32) -> (bool, bool) {
    // Returns `(in_type_ns, in_value_ns)`.
    match tree.nodes[nid as usize].kind {
        SyntaxKind::CONST | SyntaxKind::STATIC => (false, true),
        SyntaxKind::STRUCT => (true, struct_has_value_ns(tree, nid)),
        SyntaxKind::ENUM | SyntaxKind::UNION | SyntaxKind::TYPE_ALIAS | SyntaxKind::MODULE => {
            (true, false)
        }
        _ => (false, false),
    }
}

fn path_ref_prefers_type_ns(tree: &SyntaxTree, ancs: &[u32]) -> bool {
    for &a in ancs {
        match tree.nodes[a as usize].kind {
            SyntaxKind::PATH_TYPE
            | SyntaxKind::RECORD_EXPR
            | SyntaxKind::RECORD_PAT
            | SyntaxKind::TUPLE_STRUCT_PAT
            | SyntaxKind::USE_TREE => return true,
            SyntaxKind::PATH_EXPR | SyntaxKind::IDENT_PAT => return false,
            SyntaxKind::PATH => {
                // Qualifier segment `Foo::bar`: parent is another `PATH` -> type/module namespace.
                let p = tree.nodes[a as usize].parent;
                if p != u32::MAX && tree.nodes[p as usize].kind == SyntaxKind::PATH {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

fn collect_direct_matching_local_items_in_block(
    tree: &SyntaxTree,
    src: &str,
    block_nid: u32,
    ident: &str,
    want_ns: Option<(bool, bool)>,
    out: &mut Vec<u32>,
) {
    let mut check_item = |nid: u32| {
        if nested_local_item_kind_str(tree.nodes[nid as usize].kind).is_none() {
            return;
        }
        if let Some((wt, wv)) = want_ns {
            let (it, iv) = local_item_namespaces(tree, nid);
            if !((wt && it) || (wv && iv)) {
                return;
            }
        }
        if let Some(nn) = tree.find_child(nid, SyntaxKind::NAME)
            && let Some(nt) = tree.first_ident_tok(nn)
            && strip_raw_ident(tree.raw_tok_text(src, nt)) == ident
        {
            out.push(nid);
        }
    };
    for child in tree.child_nodes(block_nid) {
        let ck = tree.nodes[child as usize].kind;
        if nested_local_item_kind_str(ck).is_some() {
            check_item(child);
        } else if ck == SyntaxKind::STMT_LIST {
            for stmt in tree.child_nodes(child) {
                check_item(stmt);
            }
        }
    }
}

/// Collect all single-file occurrences `(byte_start, byte_len, is_decl)` of a function-local
/// `const` / `static` / `struct` / `enum` / `union` / `type` / `mod` item (or a variant of a
/// function-local `enum`) declared inside an enclosing `FN` body
/// (e.g. `fn f() { const N: usize = 1; let _ = N; }` or `fn f() { enum E { A } let _ = E::A; }`).
struct MacroLocalStaticDecl {
    name: String,
    byte_start: u32,
    byte_len: u32,
    ty_str: String,
    key_path: &'static str,
}

/// Extract each `static NAME: TY [= ...]` declared inside a function-body `task_local!` /
/// `thread_local!` / `tokio_thread_local!` macro call.
fn extract_macro_local_static_decls(
    tree: &SyntaxTree,
    src: &str,
    mc_nid: u32,
) -> Vec<MacroLocalStaticDecl> {
    let mc_node = &tree.nodes[mc_nid as usize];
    let Some(tt_nid) = tree.find_child(mc_nid, SyntaxKind::TOKEN_TREE) else {
        return Vec::new();
    };
    let tt_node = &tree.nodes[tt_nid as usize];
    let mc_s = mc_node.byte_start as usize;
    let tt_s = tt_node.byte_start as usize;
    let tt_e = (tt_node.byte_end as usize).min(src.len());
    if mc_s >= tt_s || tt_s + 2 >= tt_e {
        return Vec::new();
    }
    let Some(hdr) = src.get(mc_s..tt_s) else {
        return Vec::new();
    };
    let mac_short = hdr
        .trim()
        .trim_end_matches('!')
        .trim()
        .rsplit("::")
        .next()
        .map(strip_raw_ident)
        .unwrap_or("");
    let key_path = match mac_short {
        "task_local" => "tokio::task::LocalKey",
        "thread_local" | "tokio_thread_local" => "std::thread::LocalKey",
        _ => return Vec::new(),
    };
    let Some(inner) = src.get(tt_s + 1..tt_e - 1) else {
        return Vec::new();
    };
    let base_off = (tt_s + 1) as u32;
    let lexed = rsym_parser::LexedStr::new(rsym_parser::Edition::Edition2024, inner);
    let mut toks: Vec<(SyntaxKind, usize, usize)> = Vec::new();
    for i in 0..lexed.len() {
        let k = lexed.kind(i);
        if k.is_trivia() || k == SyntaxKind::EOF {
            continue;
        }
        let r = lexed.text_range(i);
        toks.push((k, r.start, r.end));
    }
    let mut out = Vec::new();
    let n = toks.len();
    let mut i = 0usize;
    let mut brace_depth = 0i32;
    let mut paren_depth = 0i32;
    let mut brack_depth = 0i32;
    while i < n {
        match toks[i].0 {
            SyntaxKind::L_CURLY => brace_depth += 1,
            SyntaxKind::R_CURLY => brace_depth = (brace_depth - 1).max(0),
            SyntaxKind::L_PAREN => paren_depth += 1,
            SyntaxKind::R_PAREN => paren_depth = (paren_depth - 1).max(0),
            SyntaxKind::L_BRACK => brack_depth += 1,
            SyntaxKind::R_BRACK => brack_depth = (brack_depth - 1).max(0),
            SyntaxKind::STATIC_KW
                if brace_depth == 0
                    && paren_depth == 0
                    && brack_depth == 0
                    && toks.get(i + 1).map(|t| t.0) == Some(SyntaxKind::IDENT)
                    && toks.get(i + 2).map(|t| t.0) == Some(SyntaxKind::COLON) =>
            {
                let (_, ns, ne) = toks[i + 1];
                let name = strip_raw_ident(&inner[ns..ne]).to_owned();
                let mut j = i + 3;
                let ty_start = toks.get(j).map(|t| t.1).unwrap_or(ne);
                let mut ty_end = ty_start;
                let mut angle = 0i32;
                let mut bd = 0i32;
                let mut pd = 0i32;
                let mut kd = 0i32;
                while j < n {
                    let (jk, _, je) = toks[j];
                    if angle == 0
                        && bd == 0
                        && pd == 0
                        && kd == 0
                        && matches!(jk, SyntaxKind::EQ | SyntaxKind::SEMICOLON)
                    {
                        break;
                    }
                    match jk {
                        SyntaxKind::L_ANGLE => angle += 1,
                        SyntaxKind::R_ANGLE => angle = (angle - 1).max(0),
                        SyntaxKind::L_CURLY => bd += 1,
                        SyntaxKind::R_CURLY => bd = (bd - 1).max(0),
                        SyntaxKind::L_PAREN => pd += 1,
                        SyntaxKind::R_PAREN => pd = (pd - 1).max(0),
                        SyntaxKind::L_BRACK => kd += 1,
                        SyntaxKind::R_BRACK => kd = (kd - 1).max(0),
                        _ => {}
                    }
                    ty_end = je;
                    j += 1;
                }
                let ty_str = inner.get(ty_start..ty_end).unwrap_or("_").trim().to_owned();
                if !name.is_empty() {
                    out.push(MacroLocalStaticDecl {
                        name,
                        byte_start: base_off + ns as u32,
                        byte_len: (ne - ns) as u32,
                        ty_str,
                        key_path,
                    });
                }
                i = j;
                continue;
            }
            _ => {}
        }
        i += 1;
    }
    out
}

fn direct_macro_calls_in_block(tree: &SyntaxTree, block_nid: u32) -> Vec<u32> {
    let mut out = Vec::new();
    let stmt_container = tree
        .find_child(block_nid, SyntaxKind::STMT_LIST)
        .unwrap_or(block_nid);
    for child in tree.child_nodes(stmt_container) {
        match tree.nodes[child as usize].kind {
            SyntaxKind::MACRO_CALL => out.push(child),
            SyntaxKind::MACRO_EXPR | SyntaxKind::EXPR_STMT => {
                for gc in tree.child_nodes(child) {
                    match tree.nodes[gc as usize].kind {
                        SyntaxKind::MACRO_CALL => out.push(gc),
                        SyntaxKind::MACRO_EXPR => {
                            if let Some(mc) = tree.find_child(gc, SyntaxKind::MACRO_CALL) {
                                out.push(mc);
                            }
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
    out
}

/// Resolve a function-body `task_local!` / `thread_local!` / `tokio_thread_local!` static
/// declaration and collect all lexical occurrences inside its enclosing block (including
/// references inside macro calls like `assert_eq!(REQ_ID.get(), 1)`).
pub(crate) fn collect_nested_macro_local_static_occurrences(
    tree: &SyntaxTree,
    src: &str,
    byte_offset: u32,
    crate_id: u16,
    crate_name: &str,
    resolved_path: &Path,
) -> Option<NestedFnOccurrences> {
    let tid = tree.find_token_at(byte_offset)?;
    let tok = tree.tokens[tid as usize];
    if tok.kind != SyntaxKind::IDENT {
        return None;
    }
    let ancestors = tree.ancestors(tok.parent);
    let outermost_fn = ancestors
        .iter()
        .copied()
        .rfind(|&a| tree.nodes[a as usize].kind == SyntaxKind::FN)?;
    let fn_node = &tree.nodes[outermost_fn as usize];
    let fn_src = src.get(
        (fn_node.byte_start as usize).min(src.len())..(fn_node.byte_end as usize).min(src.len()),
    )?;
    if !fn_src.contains("task_local!") && !fn_src.contains("thread_local!") {
        return None;
    }

    let ident = strip_raw_ident(tree.raw_tok_text(src, tid));
    // Case 1: cursor sits directly on `static NAME: TY` inside `task_local!` / `thread_local!`.
    let mut found: Option<(MacroLocalStaticDecl, u32)> = None;
    if let Some(&mc_nid) = ancestors
        .iter()
        .find(|&&a| tree.nodes[a as usize].kind == SyntaxKind::MACRO_CALL)
    {
        for decl in extract_macro_local_static_decls(tree, src, mc_nid) {
            if decl.byte_start == tok.byte_start && decl.name == ident {
                let mc_ancs = tree.ancestors(tree.nodes[mc_nid as usize].parent);
                if let Some(ob) = mc_ancs
                    .iter()
                    .copied()
                    .take_while(|&a| a != outermost_fn)
                    .find(|&a| tree.nodes[a as usize].kind == SyntaxKind::BLOCK_EXPR)
                {
                    found = Some((decl, ob));
                    break;
                }
            }
        }
    }

    // Case 2: cursor sits on an unshadowed reference to `NAME` inside the enclosing fn body.
    if found.is_none() {
        let valid_ref_pos = if let Some(&seg_nid) = ancestors
            .iter()
            .take(3)
            .find(|&&a| tree.nodes[a as usize].kind == SyntaxKind::PATH_SEGMENT)
        {
            let p = tree.nodes[seg_nid as usize].parent;
            let is_leading = !(p != u32::MAX
                && tree.nodes[p as usize].kind == SyntaxKind::PATH
                && tree.find_child(p, SyntaxKind::PATH).is_some());
            is_leading && !path_ref_prefers_type_ns(tree, &ancestors)
        } else {
            let in_macro_tt = ancestors
                .iter()
                .any(|&a| tree.nodes[a as usize].kind == SyntaxKind::TOKEN_TREE)
                && !ancestors
                    .iter()
                    .any(|&a| tree.nodes[a as usize].kind == SyntaxKind::ATTR);
            if in_macro_tt {
                is_standalone_macro_tt_ident(tree, tid as usize)
            } else {
                false
            }
        };
        if valid_ref_pos && resolve_local_in_tree(tree, src, byte_offset).is_none() {
            for &a in &ancestors {
                if tree.nodes[a as usize].kind == SyntaxKind::MODULE {
                    break;
                }
                if tree.nodes[a as usize].kind == SyntaxKind::BLOCK_EXPR {
                    let mut block_hits = Vec::new();
                    for mc_nid in direct_macro_calls_in_block(tree, a) {
                        for decl in extract_macro_local_static_decls(tree, src, mc_nid) {
                            if decl.name == ident {
                                block_hits.push(decl);
                            }
                        }
                    }
                    if block_hits.len() == 1 {
                        found = Some((block_hits.pop().unwrap(), a));
                        break;
                    } else if block_hits.len() > 1 {
                        return None;
                    }
                }
                if a == outermost_fn {
                    break;
                }
            }
        }
    }

    let (
        MacroLocalStaticDecl {
            name,
            byte_start: decl_start,
            byte_len: decl_len,
            ty_str,
            key_path,
        },
        owner_block,
    ) = found?;
    let idx = LineIndex::new(src);
    let (line, col) = idx.line_col(decl_start);
    let (end_line, end_col) = idx.line_col(decl_start.saturating_add(decl_len));
    let nested_def = ResolvedDef {
        crate_name: crate_name.to_owned(),
        crate_id,
        local_def: NESTED_FN_LOCAL_DEF,
        name: name.clone(),
        kind: "static".to_owned(),
        visibility: "private".to_owned(),
        signature: format!("static {name}: {key_path}<{ty_str}>"),
        module_path: "local".to_owned(),
        location: Location {
            file: resolved_path.to_string_lossy().into_owned(),
            line,
            col,
            end_line,
            end_col,
            byte_start: decl_start,
            byte_len: decl_len,
        },
    };
    let owner_ancs = tree.ancestors(owner_block);
    let outer_fn_nid = owner_ancs
        .iter()
        .copied()
        .find(|&a| tree.nodes[a as usize].kind == SyntaxKind::FN)
        .unwrap_or(outermost_fn);
    let owner_name = tree
        .find_child(outer_fn_nid, SyntaxKind::NAME)
        .and_then(|nn| tree.first_ident_tok(nn))
        .map(|itok| strip_raw_ident(tree.raw_tok_text(src, itok)).to_owned())
        .unwrap_or_default();

    let scope_node = &tree.nodes[owner_block as usize];
    let mut occs: Vec<(u32, u32, bool)> = vec![(decl_start, decl_len, true)];
    for (tok_idx, t) in tree.tokens.iter().enumerate() {
        if t.kind != SyntaxKind::IDENT
            || t.byte_start < scope_node.byte_start
            || t.byte_end > scope_node.byte_end
            || t.byte_start == decl_start
        {
            continue;
        }
        if strip_raw_ident(tree.raw_tok_text(src, tok_idx as u32)) != name {
            continue;
        }
        let t_ancs = tree.ancestors(t.parent);
        if t_ancs
            .iter()
            .take_while(|&&a| a != owner_block)
            .any(|&a| tree.nodes[a as usize].kind == SyntaxKind::MODULE)
        {
            continue;
        }
        let is_use = if let Some(&seg_nid) = t_ancs
            .iter()
            .take(3)
            .find(|&&a| tree.nodes[a as usize].kind == SyntaxKind::PATH_SEGMENT)
        {
            let p = tree.nodes[seg_nid as usize].parent;
            let is_leading = !(p != u32::MAX
                && tree.nodes[p as usize].kind == SyntaxKind::PATH
                && tree.find_child(p, SyntaxKind::PATH).is_some());
            is_leading && !path_ref_prefers_type_ns(tree, &t_ancs)
        } else {
            let in_macro_tt = t_ancs
                .iter()
                .any(|&a| tree.nodes[a as usize].kind == SyntaxKind::TOKEN_TREE)
                && !t_ancs
                    .iter()
                    .any(|&a| tree.nodes[a as usize].kind == SyntaxKind::ATTR);
            if in_macro_tt {
                is_standalone_macro_tt_ident(tree, tok_idx)
            } else {
                false
            }
        };
        if !is_use {
            continue;
        }
        if resolve_local_in_tree(tree, src, t.byte_start).is_some() {
            continue;
        }
        occs.push((t.byte_start, t.byte_end.saturating_sub(t.byte_start), false));
    }
    rsym_store::sort_unstable_by_cmp(&mut occs, |a, b| a.0.cmp(&b.0));
    occs.dedup_by_key(|o| o.0);
    Some((nested_def, occs, owner_name))
}

pub(super) fn collect_nested_local_item_occurrences(
    tree: &SyntaxTree,
    src: &str,
    byte_offset: u32,
    crate_id: u16,
    crate_name: &str,
    resolved_path: &Path,
) -> Option<NestedFnOccurrences> {
    if let Some(var_res) = collect_nested_local_variant_occurrences(
        tree,
        src,
        byte_offset,
        crate_id,
        crate_name,
        resolved_path,
    ) {
        return Some(var_res);
    }
    if let Some(field_res) = collect_nested_local_field_occurrences(
        tree,
        src,
        byte_offset,
        crate_id,
        crate_name,
        resolved_path,
    ) {
        return Some(field_res);
    }
    if let Some(tls_res) = collect_nested_macro_local_static_occurrences(
        tree,
        src,
        byte_offset,
        crate_id,
        crate_name,
        resolved_path,
    ) {
        return Some(tls_res);
    }
    let tid = tree.find_token_at(byte_offset)?;
    let tok = tree.tokens[tid as usize];
    if tok.kind != SyntaxKind::IDENT {
        return None;
    }
    let ancestors = tree.ancestors(tok.parent);
    let outermost_fn = ancestors
        .iter()
        .copied()
        .rfind(|&a| tree.nodes[a as usize].kind == SyntaxKind::FN)?;

    // Determine `(target_item_nid, owner_block)` from either:
    // 1. Cursor directly on the local item's `NAME` inside an enclosing `FN` body, OR
    // 2. Cursor on an unshadowed single-segment path reference inside `outermost_fn`.
    let (target_nid, owner_block): (u32, u32) = if ancestors
        .first()
        .is_some_and(|&n0| tree.nodes[n0 as usize].kind == SyntaxKind::NAME)
        && let Some(&item_nid) = ancestors.get(1)
        && nested_local_item_kind_str(tree.nodes[item_nid as usize].kind).is_some()
        && item_nid != outermost_fn
    {
        let item_ancs = tree.ancestors(tree.nodes[item_nid as usize].parent);
        // Must sit inside a `BLOCK_EXPR` of an enclosing `FN` (not an `impl` associated item).
        if item_ancs
            .iter()
            .take_while(|&&a| a != outermost_fn)
            .any(|&a| {
                matches!(
                    tree.nodes[a as usize].kind,
                    SyntaxKind::IMPL | SyntaxKind::TRAIT
                )
            })
        {
            return None;
        }
        let ob = item_ancs
            .iter()
            .copied()
            .take_while(|&a| a != outermost_fn)
            .find(|&a| tree.nodes[a as usize].kind == SyntaxKind::BLOCK_EXPR)?;
        (item_nid, ob)
    } else {
        // Only resolve leading/unqualified path segments (never `.field` / `.method` / trailing `A::B`).
        let in_path_seg = ancestors
            .iter()
            .take(3)
            .any(|&a| tree.nodes[a as usize].kind == SyntaxKind::PATH_SEGMENT);
        if !in_path_seg {
            return None;
        }
        // Reject qualified trailing segments `foo::Ident` (where `PATH` has a child qualifier `PATH`).
        if let Some(&seg_nid) = ancestors
            .iter()
            .find(|&&a| tree.nodes[a as usize].kind == SyntaxKind::PATH_SEGMENT)
        {
            let p = tree.nodes[seg_nid as usize].parent;
            if p != u32::MAX
                && tree.nodes[p as usize].kind == SyntaxKind::PATH
                && tree.find_child(p, SyntaxKind::PATH).is_some()
            {
                return None;
            }
        }
        let ident = strip_raw_ident(tree.raw_tok_text(src, tid));
        let ref_is_type = path_ref_prefers_type_ns(tree, &ancestors);
        let want_ns = Some((ref_is_type, !ref_is_type));
        let mut found = None;
        let mut matches = Vec::new();
        for &a in &ancestors {
            if tree.nodes[a as usize].kind == SyntaxKind::MODULE {
                // Nested `mod` blocks do not inherit items from enclosing function blocks.
                break;
            }
            if tree.nodes[a as usize].kind == SyntaxKind::BLOCK_EXPR {
                matches.clear();
                collect_direct_matching_local_items_in_block(
                    tree,
                    src,
                    a,
                    ident,
                    want_ns,
                    &mut matches,
                );
                if matches.len() == 1 {
                    found = Some((matches[0], a));
                    break;
                } else if matches.len() > 1 {
                    return None;
                }
            }
            if a == outermost_fn {
                break;
            }
        }
        let (item_nid, ob) = found?;
        // For value items (`const`/`static`), ensure no local variable shadows the reference.
        if matches!(
            tree.nodes[item_nid as usize].kind,
            SyntaxKind::CONST | SyntaxKind::STATIC
        ) && resolve_local_in_tree(tree, src, byte_offset).is_some()
        {
            return None;
        }
        (item_nid, ob)
    };

    let item_kind = tree.nodes[target_nid as usize].kind;
    let kind_str = nested_local_item_kind_str(item_kind)?;
    let (item_in_type_ns, item_in_value_ns) = local_item_namespaces(tree, target_nid);
    let is_value_item = matches!(item_kind, SyntaxKind::CONST | SyntaxKind::STATIC);
    let is_unit_struct = is_unit_struct_node(tree, target_nid);
    let idx = LineIndex::new(src);
    let name_node = tree.find_child(target_nid, SyntaxKind::NAME)?;
    let name_tok = tree.first_ident_tok(name_node)?;
    let nt = tree.tokens[name_tok as usize];
    let name = strip_raw_ident(tree.raw_tok_text(src, name_tok)).to_owned();
    let decl_len = nt.byte_end.saturating_sub(nt.byte_start);
    let (line, col) = idx.line_col(nt.byte_start);
    let (end_line, end_col) = idx.line_col(nt.byte_end);
    let item_node = &tree.nodes[target_nid as usize];
    let raw_full = src
        .get(
            (item_node.byte_start as usize).min(src.len())
                ..(item_node.byte_end as usize).min(src.len()),
        )
        .unwrap_or("");
    let raw_hdr = raw_full.split_once('{').map_or(raw_full, |(hdr, _)| hdr);
    let raw_sig = raw_hdr
        .split_once('=')
        .map_or(raw_hdr, |(hdr, _)| hdr)
        .trim();
    let signature = raw_sig.split_whitespace().collect::<Vec<_>>().join(" ");
    let nested_def = ResolvedDef {
        crate_name: crate_name.to_owned(),
        crate_id,
        local_def: NESTED_FN_LOCAL_DEF,
        name: name.clone(),
        kind: kind_str.to_owned(),
        visibility: "private".to_owned(),
        signature,
        module_path: "local".to_owned(),
        location: Location {
            file: resolved_path.to_string_lossy().into_owned(),
            line,
            col,
            end_line,
            end_col,
            byte_start: nt.byte_start,
            byte_len: decl_len,
        },
    };
    let owner_ancs = tree.ancestors(owner_block);
    let outer_fn_nid = owner_ancs
        .iter()
        .copied()
        .find(|&a| tree.nodes[a as usize].kind == SyntaxKind::FN)
        .unwrap_or(outermost_fn);
    let owner_name = tree
        .find_child(outer_fn_nid, SyntaxKind::NAME)
        .and_then(|nn| tree.first_ident_tok(nn))
        .map(|itok| strip_raw_ident(tree.raw_tok_text(src, itok)).to_owned())
        .unwrap_or_default();

    let scope_node = &tree.nodes[owner_block as usize];
    let mut occs: Vec<(u32, u32, bool)> = vec![(nt.byte_start, decl_len, true)];

    for (tok_idx, t) in tree.tokens.iter().enumerate() {
        if t.kind != SyntaxKind::IDENT
            || t.byte_start < scope_node.byte_start
            || t.byte_end > scope_node.byte_end
            || t.byte_start == nt.byte_start
        {
            continue;
        }
        if strip_raw_ident(tree.raw_tok_text(src, tok_idx as u32)) != name {
            continue;
        }
        let t_ancs = tree.ancestors(t.parent);
        // Nested `mod` blocks inside the function body do not inherit enclosing local items.
        if t_ancs
            .iter()
            .take_while(|&&a| a != owner_block)
            .any(|&a| tree.nodes[a as usize].kind == SyntaxKind::MODULE)
        {
            continue;
        }
        let mut from_token_tree = false;
        let in_path_seg = if let Some(&seg_nid) = t_ancs
            .iter()
            .take(3)
            .find(|&&a| tree.nodes[a as usize].kind == SyntaxKind::PATH_SEGMENT)
        {
            let p = tree.nodes[seg_nid as usize].parent;
            let is_leading = !(p != u32::MAX
                && tree.nodes[p as usize].kind == SyntaxKind::PATH
                && tree.find_child(p, SyntaxKind::PATH).is_some());
            if !is_leading {
                false
            } else {
                let want_type = path_ref_prefers_type_ns(tree, &t_ancs);
                (want_type && item_in_type_ns) || (!want_type && item_in_value_ns)
            }
        } else if (item_kind == SyntaxKind::CONST || is_unit_struct)
            && t_ancs
                .first()
                .is_some_and(|&a| tree.nodes[a as usize].kind == SyntaxKind::NAME)
            && t_ancs.get(1).is_some_and(|&a| {
                tree.nodes[a as usize].kind == SyntaxKind::IDENT_PAT
                    && !tree.nodes[a as usize].children.iter().any(|ch| {
                        matches!(
                            *ch,
                            Child::Tok(kt)
                                if matches!(
                                    tree.tokens[kt as usize].kind,
                                    SyntaxKind::MUT_KW | SyntaxKind::REF_KW
                                )
                        )
                    })
            })
        {
            // Unit struct / const pattern (`while let Some((Any, Any)) = ...`, `match x { C => ... }`).
            true
        } else {
            // Also include unshadowed unqualified references inside macro token trees
            // (e.g. `assert_eq!(vec.len(), NO_BREAD.len())`, `vec![LOCAL_CONST]`),
            // strictly excluding `#[attr(...)]` token trees and `ident: val` field keys.
            let in_macro_tt = t_ancs
                .iter()
                .any(|&a| tree.nodes[a as usize].kind == SyntaxKind::TOKEN_TREE)
                && !t_ancs
                    .iter()
                    .any(|&a| tree.nodes[a as usize].kind == SyntaxKind::ATTR);
            if in_macro_tt {
                let prev_non_trivia = (0..tok_idx)
                    .rev()
                    .find(|&pi| !tree.tokens[pi].kind.is_trivia());
                let next_non_trivia = ((tok_idx + 1)..tree.tokens.len())
                    .find(|&ni| !tree.tokens[ni].kind.is_trivia());
                // Inside `TOKEN_TREE`, `::` is two adjacent `COLON` tokens rather than `COLON2`.
                let preceded_by_member = prev_non_trivia.is_some_and(|pi| {
                    matches!(tree.tokens[pi].kind, SyntaxKind::DOT | SyntaxKind::COLON2)
                        || (tree.tokens[pi].kind == SyntaxKind::COLON
                            && pi > 0
                            && tree.tokens[pi - 1].kind == SyntaxKind::COLON
                            && tree.tokens[pi - 1].byte_end == tree.tokens[pi].byte_start)
                });
                let followed_by_single_colon = next_non_trivia.is_some_and(|ni| {
                    tree.tokens[ni].kind == SyntaxKind::COLON
                        && !(ni + 1 < tree.tokens.len()
                            && tree.tokens[ni + 1].kind == SyntaxKind::COLON
                            && tree.tokens[ni].byte_end == tree.tokens[ni + 1].byte_start)
                });
                from_token_tree = !preceded_by_member && !followed_by_single_colon;
                from_token_tree
            } else {
                false
            }
        };
        if !in_path_seg {
            continue;
        }
        // Check no inner block re-declares a local item of the same name in the same namespace.
        let mut shadowed = false;
        let mut inner_hits = Vec::new();
        for &a in &t_ancs {
            if a == owner_block {
                break;
            }
            if tree.nodes[a as usize].kind == SyntaxKind::BLOCK_EXPR {
                inner_hits.clear();
                collect_direct_matching_local_items_in_block(
                    tree,
                    src,
                    a,
                    &name,
                    Some((item_in_type_ns, item_in_value_ns)),
                    &mut inner_hits,
                );
                if !inner_hits.is_empty() {
                    shadowed = true;
                    break;
                }
            }
        }
        if shadowed {
            continue;
        }
        if is_value_item {
            if from_token_tree {
                if find_enclosing_local_resolution_by_name(
                    tree,
                    src,
                    t.parent,
                    t.byte_start,
                    &name,
                    None,
                )
                .is_some()
                {
                    continue;
                }
            } else if resolve_local_in_tree(tree, src, t.byte_start).is_some() {
                continue;
            }
        }
        occs.push((t.byte_start, t.byte_end.saturating_sub(t.byte_start), false));
    }
    sort_dedup_occs(&mut occs);
    Some((nested_def, occs, owner_name))
}

/// Find the matching `VARIANT` node inside a local `ENUM` declaration by identifier name.
fn find_enum_variant_by_name(
    tree: &SyntaxTree,
    src: &str,
    enum_nid: u32,
    ident: &str,
) -> Option<u32> {
    let vlist = tree.find_child(enum_nid, SyntaxKind::VARIANT_LIST)?;
    for v in tree.child_nodes(vlist) {
        if tree.nodes[v as usize].kind == SyntaxKind::VARIANT
            && let Some(nn) = tree.find_child(v, SyntaxKind::NAME)
            && let Some(nt) = tree.first_ident_tok(nn)
            && strip_raw_ident(tree.raw_tok_text(src, nt)) == ident
        {
            return Some(v);
        }
    }
    None
}

/// Collect single-file occurrences `(byte_start, byte_len, is_decl)` of a variant declared on a
/// function-local `enum` inside an enclosing `FN` body (e.g. `enum E { A(u32) } ... E::A(1)`).
fn collect_nested_local_variant_occurrences(
    tree: &SyntaxTree,
    src: &str,
    byte_offset: u32,
    crate_id: u16,
    crate_name: &str,
    resolved_path: &Path,
) -> Option<NestedFnOccurrences> {
    let tid = tree.find_token_at(byte_offset)?;
    let tok = tree.tokens[tid as usize];
    if tok.kind != SyntaxKind::IDENT {
        return None;
    }
    let ancestors = tree.ancestors(tok.parent);
    let outermost_fn = ancestors
        .iter()
        .copied()
        .rfind(|&a| tree.nodes[a as usize].kind == SyntaxKind::FN)?;

    let (enum_nid, variant_nid, owner_block): (u32, u32, u32) = if ancestors
        .first()
        .is_some_and(|&n0| tree.nodes[n0 as usize].kind == SyntaxKind::NAME)
        && let Some(&var_nid) = ancestors.get(1)
        && tree.nodes[var_nid as usize].kind == SyntaxKind::VARIANT
        && let Some(&vlist_nid) = ancestors.get(2)
        && tree.nodes[vlist_nid as usize].kind == SyntaxKind::VARIANT_LIST
        && let Some(&en_nid) = ancestors.get(3)
        && tree.nodes[en_nid as usize].kind == SyntaxKind::ENUM
    {
        let enum_ancs = tree.ancestors(tree.nodes[en_nid as usize].parent);
        if enum_ancs
            .iter()
            .take_while(|&&a| a != outermost_fn)
            .any(|&a| {
                matches!(
                    tree.nodes[a as usize].kind,
                    SyntaxKind::IMPL | SyntaxKind::TRAIT | SyntaxKind::MODULE
                )
            })
        {
            return None;
        }
        let ob = enum_ancs
            .iter()
            .copied()
            .take_while(|&a| a != outermost_fn)
            .find(|&a| tree.nodes[a as usize].kind == SyntaxKind::BLOCK_EXPR)?;
        (en_nid, var_nid, ob)
    } else if let Some(&seg_nid) = ancestors
        .iter()
        .take(3)
        .find(|&&a| tree.nodes[a as usize].kind == SyntaxKind::PATH_SEGMENT)
    {
        // Qualified reference `LocalEnum::Variant` inside the function body.
        let p = tree.nodes[seg_nid as usize].parent;
        if p == u32::MAX || tree.nodes[p as usize].kind != SyntaxKind::PATH {
            return None;
        }
        let qual_path = tree.find_child(p, SyntaxKind::PATH)?;
        // Only single-segment qualifier `LocalEnum::Variant`.
        if tree.find_child(qual_path, SyntaxKind::PATH).is_some() {
            return None;
        }
        let qseg = tree.find_child(qual_path, SyntaxKind::PATH_SEGMENT)?;
        let qtok = tree.first_ident_tok(qseg)?;
        let qident = strip_raw_ident(tree.raw_tok_text(src, qtok));
        let vident = strip_raw_ident(tree.raw_tok_text(src, tid));
        let mut found = None;
        let mut matches = Vec::new();
        for &a in &ancestors {
            if tree.nodes[a as usize].kind == SyntaxKind::MODULE {
                break;
            }
            if tree.nodes[a as usize].kind == SyntaxKind::BLOCK_EXPR {
                matches.clear();
                collect_direct_matching_local_items_in_block(
                    tree,
                    src,
                    a,
                    qident,
                    Some((true, false)),
                    &mut matches,
                );
                if matches.len() == 1
                    && tree.nodes[matches[0] as usize].kind == SyntaxKind::ENUM
                    && let Some(vnid) = find_enum_variant_by_name(tree, src, matches[0], vident)
                {
                    found = Some((matches[0], vnid, a));
                    break;
                } else if !matches.is_empty() {
                    return None;
                }
            }
            if a == outermost_fn {
                break;
            }
        }
        found?
    } else {
        return None;
    };

    let enum_name_tok = tree
        .find_child(enum_nid, SyntaxKind::NAME)
        .and_then(|nn| tree.first_ident_tok(nn))?;
    let enum_name = strip_raw_ident(tree.raw_tok_text(src, enum_name_tok)).to_owned();
    let var_name_tok = tree
        .find_child(variant_nid, SyntaxKind::NAME)
        .and_then(|nn| tree.first_ident_tok(nn))?;
    let nt = tree.tokens[var_name_tok as usize];
    let var_name = strip_raw_ident(tree.raw_tok_text(src, var_name_tok)).to_owned();
    let decl_len = nt.byte_end.saturating_sub(nt.byte_start);
    let (nested_def, owner_name) = build_local_item_resolved_def_and_owner(
        tree,
        src,
        variant_nid,
        nt,
        &var_name,
        "variant",
        crate_id,
        crate_name,
        resolved_path,
        owner_block,
        outermost_fn,
    );

    let scope_node = &tree.nodes[owner_block as usize];
    let scope_src = src
        .get(
            (scope_node.byte_start as usize).min(src.len())
                ..(scope_node.byte_end as usize).min(src.len()),
        )
        .unwrap_or("");
    let has_local_use_variant = scope_src.contains(&format!("{enum_name}::*"))
        || scope_src.contains(&format!("{enum_name}::{var_name}"));
    let mut occs: Vec<(u32, u32, bool)> = vec![(nt.byte_start, decl_len, true)];

    for (tok_idx, t) in tree.tokens.iter().enumerate() {
        if t.kind != SyntaxKind::IDENT
            || t.byte_start < scope_node.byte_start
            || t.byte_end > scope_node.byte_end
            || t.byte_start == nt.byte_start
        {
            continue;
        }
        if strip_raw_ident(tree.raw_tok_text(src, tok_idx as u32)) != var_name {
            continue;
        }
        let t_ancs = tree.ancestors(t.parent);
        if t_ancs
            .iter()
            .take_while(|&&a| a != owner_block)
            .any(|&a| tree.nodes[a as usize].kind == SyntaxKind::MODULE)
        {
            continue;
        }
        // Check no inner block re-declares a type with `enum_name`.
        let mut shadowed = false;
        let mut inner_hits = Vec::new();
        for &a in &t_ancs {
            if a == owner_block {
                break;
            }
            if tree.nodes[a as usize].kind == SyntaxKind::BLOCK_EXPR {
                inner_hits.clear();
                collect_direct_matching_local_items_in_block(
                    tree,
                    src,
                    a,
                    &enum_name,
                    Some((true, false)),
                    &mut inner_hits,
                );
                if !inner_hits.is_empty() {
                    shadowed = true;
                    break;
                }
            }
        }
        if shadowed {
            continue;
        }
        let matched = if let Some(&seg_nid) = t_ancs
            .iter()
            .take(3)
            .find(|&&a| tree.nodes[a as usize].kind == SyntaxKind::PATH_SEGMENT)
        {
            let p = tree.nodes[seg_nid as usize].parent;
            if p != u32::MAX
                && tree.nodes[p as usize].kind == SyntaxKind::PATH
                && let Some(qual_path) = tree.find_child(p, SyntaxKind::PATH)
            {
                tree.find_child(qual_path, SyntaxKind::PATH).is_none()
                    && tree
                        .find_child(qual_path, SyntaxKind::PATH_SEGMENT)
                        .and_then(|qs| tree.first_ident_tok(qs))
                        .is_some_and(|qt| strip_raw_ident(tree.raw_tok_text(src, qt)) == enum_name)
            } else {
                has_local_use_variant && resolve_local_in_tree(tree, src, t.byte_start).is_none()
            }
        } else if t_ancs
            .iter()
            .any(|&a| tree.nodes[a as usize].kind == SyntaxKind::TOKEN_TREE)
        {
            // Macro token tree: check immediately preceding `EnumName ::`
            let mut prevs = (0..tok_idx)
                .rev()
                .filter(|&pi| !tree.tokens[pi].kind.is_trivia());
            let p1 = prevs.next();
            let p2 = prevs.next();
            let p3 = prevs.next();
            match (p1, p2, p3) {
                (Some(i1), Some(i2), _)
                    if tree.tokens[i1].kind == SyntaxKind::COLON2
                        && tree.tokens[i2].kind == SyntaxKind::IDENT =>
                {
                    strip_raw_ident(tree.raw_tok_text(src, i2 as u32)) == enum_name
                }
                (Some(i1), Some(i2), Some(i3))
                    if tree.tokens[i1].kind == SyntaxKind::COLON
                        && tree.tokens[i2].kind == SyntaxKind::COLON
                        && tree.tokens[i3].kind == SyntaxKind::IDENT =>
                {
                    strip_raw_ident(tree.raw_tok_text(src, i3 as u32)) == enum_name
                }
                _ => false,
            }
        } else {
            false
        };
        if matched {
            occs.push((t.byte_start, t.byte_end.saturating_sub(t.byte_start), false));
        }
    }
    sort_dedup_occs(&mut occs);
    Some((nested_def, occs, owner_name))
}

/// Find a named `RECORD_FIELD` inside a function-local `STRUCT` or `UNION` declaration.
fn find_record_field_by_name(
    tree: &SyntaxTree,
    src: &str,
    adt_nid: u32,
    ident: &str,
) -> Option<u32> {
    let rfl = tree.find_child(adt_nid, SyntaxKind::RECORD_FIELD_LIST)?;
    for f in tree.child_nodes(rfl) {
        if tree.nodes[f as usize].kind == SyntaxKind::RECORD_FIELD
            && let Some(nn) = tree.find_child(f, SyntaxKind::NAME)
            && let Some(nt) = tree.first_ident_tok(nn)
            && strip_raw_ident(tree.raw_tok_text(src, nt)) == ident
        {
            return Some(f);
        }
    }
    None
}

/// Extract the stripped self-type head name of the nearest enclosing `IMPL` block up to `stop_nid`.
fn enclosing_impl_self_head(
    tree: &SyntaxTree,
    src: &str,
    ancs: &[u32],
    stop_nid: u32,
) -> Option<String> {
    for &a in ancs {
        if a == stop_nid {
            break;
        }
        let k = tree.nodes[a as usize].kind;
        if k == SyntaxKind::MODULE {
            break;
        }
        if k == SyntaxKind::IMPL {
            let txt = tree.node_text(src, a);
            let hdr = txt.split_once('{').map_or(txt, |(h, _)| h);
            let parsed = crate::sig::parse_full_impl(hdr);
            let sty = parsed.self_ty?;
            let head = crate::sig::strip_raw_ident(sty.head_name()?);
            if !head.is_empty() {
                return Some(head.to_owned());
            }
            return None;
        }
    }
    None
}

/// Extract the single-segment local struct/union head name of a `RECORD_EXPR` or `RECORD_PAT`
/// (resolving `Self` via enclosing `IMPL` inside `stop_nid`).
fn local_record_type_head(
    tree: &SyntaxTree,
    src: &str,
    rec_nid: u32,
    ancs: &[u32],
    stop_nid: u32,
) -> Option<String> {
    let path_nid = tree.find_child(rec_nid, SyntaxKind::PATH)?;
    if tree.find_child(path_nid, SyntaxKind::PATH).is_some() {
        return None;
    }
    let seg = tree.find_child(path_nid, SyntaxKind::PATH_SEGMENT)?;
    let tok = tree.first_ident_tok(seg)?;
    let ident = strip_raw_ident(tree.raw_tok_text(src, tok));
    if ident == "Self" {
        enclosing_impl_self_head(tree, src, ancs, stop_nid)
    } else if !ident.is_empty() {
        Some(ident.to_owned())
    } else {
        None
    }
}

/// Resolve a single-segment struct/union type name to its unique function-local `STRUCT`/`UNION`
/// inside enclosing `BLOCK_EXPR`s up to `outermost_fn`.
fn resolve_local_adt_in_ancestors(
    tree: &SyntaxTree,
    src: &str,
    ancs: &[u32],
    outermost_fn: u32,
    type_name: &str,
) -> Option<(u32, u32)> {
    let mut matches = Vec::new();
    for &a in ancs {
        if tree.nodes[a as usize].kind == SyntaxKind::MODULE {
            break;
        }
        if tree.nodes[a as usize].kind == SyntaxKind::BLOCK_EXPR {
            matches.clear();
            collect_direct_matching_local_items_in_block(
                tree,
                src,
                a,
                type_name,
                Some((true, false)),
                &mut matches,
            );
            if matches.len() == 1
                && matches!(
                    tree.nodes[matches[0] as usize].kind,
                    SyntaxKind::STRUCT | SyntaxKind::UNION
                )
            {
                return Some((matches[0], a));
            } else if !matches.is_empty() {
                return None;
            }
        }
        if a == outermost_fn {
            break;
        }
    }
    None
}

/// Extract the unref'd type head name from an expression node when it clearly constructs or
/// references a function-local struct/union (e.g. `S { ... }`, `&mut S { ... }`, `S::new(...)`).
/// Inspect local `impl <type_head>` blocks in enclosing `BLOCK_EXPR`s up to `stop_nid` to find
/// the return-type head of `type_head::method_name(...)`.
fn infer_local_impl_assoc_ret_head(
    tree: &SyntaxTree,
    src: &str,
    ancs: &[u32],
    stop_nid: u32,
    type_head: &str,
    method_name: &str,
) -> Option<Option<String>> {
    for &a in ancs {
        let ak = tree.nodes[a as usize].kind;
        if ak == SyntaxKind::MODULE {
            break;
        }
        if ak == SyntaxKind::BLOCK_EXPR {
            let stmt_list = tree.find_child(a, SyntaxKind::STMT_LIST).unwrap_or(a);
            for ch in tree.child_nodes(stmt_list) {
                if tree.nodes[ch as usize].kind != SyntaxKind::IMPL {
                    continue;
                }
                let txt = tree.node_text(src, ch);
                let hdr = txt.split_once('{').map_or(txt, |(h, _)| h);
                let parsed_impl = crate::sig::parse_full_impl(hdr);
                let self_head = parsed_impl
                    .self_ty
                    .as_ref()
                    .and_then(|st| st.head_name())
                    .map(strip_raw_ident);
                if self_head != Some(type_head) {
                    continue;
                }
                let Some(ail) = tree.find_child(ch, SyntaxKind::ASSOC_ITEM_LIST) else {
                    continue;
                };
                for item in tree.child_nodes(ail) {
                    if tree.nodes[item as usize].kind != SyntaxKind::FN {
                        continue;
                    }
                    let Some(nn) = tree.find_child(item, SyntaxKind::NAME) else {
                        continue;
                    };
                    let Some(nt) = tree.first_ident_tok(nn) else {
                        continue;
                    };
                    if strip_raw_ident(tree.raw_tok_text(src, nt)) != method_name {
                        continue;
                    }
                    let fn_txt = tree.node_text(src, item);
                    let fn_hdr = fn_txt.split_once('{').map_or(fn_txt, |(h, _)| h);
                    let fsig = crate::sig::parse_fn_sig(fn_hdr);
                    let ret_head = fsig.ret_ty.and_then(|r| {
                        let h = r.peel_smart_ptr().head_name()?;
                        if h == "Self" {
                            Some(type_head.to_owned())
                        } else {
                            Some(strip_raw_ident(h).to_owned())
                        }
                    });
                    return Some(ret_head);
                }
            }
        }
        if a == stop_nid {
            break;
        }
    }
    None
}

#[derive(Clone, Copy)]
struct LocalAdtCtx<'a> {
    tree: &'a SyntaxTree,
    src: &'a str,
    stop_nid: u32,
}

#[derive(Clone, Copy)]
enum PatUnwrap {
    OptionOrOk,
    ResultErr,
    ControlFlowBreak,
    ControlFlowContinue,
}

/// Extract `(decl_byte, unwrap_chain)` if `pat_nid` binds `var_name` directly or inside
/// `Some(...)` / `Ok(...)` / `Err(...)` / `Break(...)` / `Continue(...)` / `outer @ ...` /
/// `&...` / `(...)` / `a | b` patterns.
fn find_pat_var_unwrap(
    tree: &SyntaxTree,
    src: &str,
    pat_nid: u32,
    var_name: &str,
) -> Option<(u32, Vec<PatUnwrap>)> {
    match tree.nodes[pat_nid as usize].kind {
        SyntaxKind::IDENT_PAT => {
            if let Some(nn) = tree.find_child(pat_nid, SyntaxKind::NAME)
                && let Some(nt) = tree.first_ident_tok(nn)
                && strip_raw_ident(tree.raw_tok_text(src, nt)) == var_name
            {
                return Some((tree.tokens[nt as usize].byte_start, Vec::new()));
            }
            // Descend into `@ subpat` (e.g. `outer @ Some(snap)`).
            for ch in tree.non_attr_child_nodes(pat_nid) {
                if tree.nodes[ch as usize].kind != SyntaxKind::NAME
                    && let Some(hit) = find_pat_var_unwrap(tree, src, ch, var_name)
                {
                    return Some(hit);
                }
            }
            None
        }
        SyntaxKind::PAREN_PAT | SyntaxKind::REF_PAT | SyntaxKind::BOX_PAT => {
            let inner = tree.non_attr_child_nodes(pat_nid).next()?;
            find_pat_var_unwrap(tree, src, inner, var_name)
        }
        SyntaxKind::OR_PAT => tree
            .non_attr_child_nodes(pat_nid)
            .find_map(|arm| find_pat_var_unwrap(tree, src, arm, var_name)),
        SyntaxKind::TUPLE_STRUCT_PAT => {
            let path_nid = tree.find_child(pat_nid, SyntaxKind::PATH)?;
            let ptxt = tree.node_text(src, path_nid).trim();
            let head = strip_raw_ident(ptxt.rsplit("::").next().unwrap_or(ptxt).trim());
            let step = match head {
                "Some" | "Ok" | "Ready" => PatUnwrap::OptionOrOk,
                "Err" => PatUnwrap::ResultErr,
                "Break" => PatUnwrap::ControlFlowBreak,
                "Continue" => PatUnwrap::ControlFlowContinue,
                _ => return None,
            };
            let sub = tree
                .non_attr_child_nodes(pat_nid)
                .find(|&c| tree.nodes[c as usize].kind != SyntaxKind::PATH)?;
            let (pos, mut chain) = find_pat_var_unwrap(tree, src, sub, var_name)?;
            chain.push(step);
            Some((pos, chain))
        }
        _ => None,
    }
}

/// Apply an outer-to-inner pattern unwrap chain (stored inner-to-outer by `find_pat_var_unwrap`)
/// to a scrutinee `TypeExpr`.
fn unwrap_pat_type_expr(mut ty: TypeExpr, chain: &[PatUnwrap]) -> Option<TypeExpr> {
    for &step in chain.iter().rev() {
        let peeled = ty.peel_smart_ptr();
        let head = peeled.head_name()?;
        let next = match step {
            PatUnwrap::OptionOrOk if matches!(head, "Option" | "Result" | "Poll") => {
                peeled.args.first()?.clone()
            }
            PatUnwrap::ResultErr if head == "Result" => peeled.args.get(1)?.clone(),
            PatUnwrap::ControlFlowBreak if head == "ControlFlow" => peeled.args.first()?.clone(),
            PatUnwrap::ControlFlowContinue if head == "ControlFlow" => peeled.args.get(1)?.clone(),
            _ => return None,
        };
        ty = next;
    }
    Some(ty)
}

fn replace_self_in_local_type(ctx: LocalAdtCtx<'_>, use_ancs: &[u32], te: TypeExpr) -> TypeExpr {
    if let Some(self_head) = enclosing_impl_self_head(ctx.tree, ctx.src, use_ancs, ctx.stop_nid) {
        te.substitute_self(&TypeExpr::simple(self_head))
    } else {
        te
    }
}

fn collect_cond_let_exprs(tree: &SyntaxTree, nid: u32, out: &mut Vec<u32>) {
    match tree.nodes[nid as usize].kind {
        SyntaxKind::LET_EXPR => out.push(nid),
        SyntaxKind::PAREN_EXPR => {
            if let Some(ch) = tree.non_attr_child_nodes(nid).next() {
                collect_cond_let_exprs(tree, ch, out);
            }
        }
        SyntaxKind::BIN_EXPR => {
            let is_and = tree.nodes[nid as usize].children.iter().any(|ch| {
                matches!(*ch, Child::Tok(tid) if tree.tokens[tid as usize].kind == SyntaxKind::AMP2)
            });
            if is_and {
                for ch in tree.non_attr_child_nodes(nid) {
                    collect_cond_let_exprs(tree, ch, out);
                }
            }
        }
        _ => {}
    }
}

const MAX_LOCAL_ADT_INFER_DEPTH: u8 = 10;

/// Extract a lightweight `TypeExpr` from an expression node when it constructs or propagates a
/// function-local struct/union (e.g. `S { ... }`, `Some(S { ... })`, `S::new(...)`, `opt.as_ref()`).
fn infer_expr_local_adt_type(
    ctx: LocalAdtCtx<'_>,
    mut expr_nid: u32,
    depth: u8,
) -> Option<TypeExpr> {
    if depth >= MAX_LOCAL_ADT_INFER_DEPTH {
        return None;
    }
    let tree = ctx.tree;
    let src = ctx.src;
    for _ in 0..4 {
        let k = tree.nodes[expr_nid as usize].kind;
        match k {
            SyntaxKind::PAREN_EXPR | SyntaxKind::REF_EXPR | SyntaxKind::PREFIX_EXPR => {
                expr_nid = tree.non_attr_child_nodes(expr_nid).next()?;
            }
            SyntaxKind::TRY_EXPR => {
                let inner = tree.non_attr_child_nodes(expr_nid).next()?;
                let rty = infer_expr_local_adt_type(ctx, inner, depth + 1)?;
                return Some(rty.peel_try_output());
            }
            SyntaxKind::RECORD_EXPR => {
                let ancs = tree.ancestors(expr_nid);
                let head = local_record_type_head(tree, src, expr_nid, &ancs, ctx.stop_nid)?;
                return Some(TypeExpr::simple(head));
            }
            SyntaxKind::PATH_EXPR => {
                let p = tree.find_child(expr_nid, SyntaxKind::PATH)?;
                if tree.find_child(p, SyntaxKind::PATH).is_some() {
                    return None;
                }
                let seg = tree.find_child(p, SyntaxKind::PATH_SEGMENT)?;
                let tok = tree.first_ident_tok(seg)?;
                let ident = strip_raw_ident(tree.raw_tok_text(src, tok));
                let ancs = tree.ancestors(expr_nid);
                if ident == "self" {
                    let head = enclosing_impl_self_head(tree, src, &ancs, ctx.stop_nid)?;
                    return Some(TypeExpr::simple(head));
                }
                return infer_local_var_type_expr(
                    ctx,
                    &ancs,
                    ident,
                    tree.tokens[tok as usize].byte_start,
                    depth + 1,
                );
            }
            SyntaxKind::METHOD_CALL_EXPR => {
                let recv = tree.non_attr_child_nodes(expr_nid).next()?;
                let nr = tree.find_child(expr_nid, SyntaxKind::NAME_REF)?;
                let mt = tree.first_ident_tok(nr)?;
                let mname = strip_raw_ident(tree.raw_tok_text(src, mt));
                if matches!(
                    mname,
                    "as_ref"
                        | "as_mut"
                        | "as_deref"
                        | "as_deref_mut"
                        | "take"
                        | "clone"
                        | "cloned"
                        | "copied"
                ) {
                    return infer_expr_local_adt_type(ctx, recv, depth + 1);
                }
                if matches!(mname, "unwrap" | "expect") {
                    let rty = infer_expr_local_adt_type(ctx, recv, depth + 1)?;
                    return Some(rty.peel_try().clone());
                }
                return None;
            }
            SyntaxKind::CALL_EXPR => {
                let callee = tree.non_attr_child_nodes(expr_nid).next()?;
                if tree.nodes[callee as usize].kind == SyntaxKind::PATH_EXPR
                    && let Some(p) = tree.find_child(callee, SyntaxKind::PATH)
                {
                    if let Some(qp) = tree.find_child(p, SyntaxKind::PATH) {
                        if tree.find_child(qp, SyntaxKind::PATH).is_none()
                            && let Some(qs) = tree.find_child(qp, SyntaxKind::PATH_SEGMENT)
                            && let Some(qt) = tree.first_ident_tok(qs)
                            && let Some(ms) = tree.find_child(p, SyntaxKind::PATH_SEGMENT)
                            && let Some(mt) = tree.first_ident_tok(ms)
                        {
                            let ancs = tree.ancestors(expr_nid);
                            let raw_head = strip_raw_ident(tree.raw_tok_text(src, qt));
                            let type_head = if raw_head == "Self" {
                                enclosing_impl_self_head(tree, src, &ancs, ctx.stop_nid)?
                            } else if !raw_head.is_empty() {
                                raw_head.to_owned()
                            } else {
                                return None;
                            };
                            let method_name = strip_raw_ident(tree.raw_tok_text(src, mt));
                            // Verify actual return type from local `impl <Type>` blocks so `S::into_other()`
                            // returning `Other` never falsely claims to return `S`.
                            if let Some(resolved_ret) = infer_local_impl_assoc_ret_head(
                                tree,
                                src,
                                &ancs,
                                ctx.stop_nid,
                                &type_head,
                                method_name,
                            ) {
                                return resolved_ret.map(TypeExpr::simple);
                            }
                            // Allow standard derived/trait constructors when no explicit local impl defines them.
                            if matches!(method_name, "default" | "clone" | "from") {
                                return Some(TypeExpr::simple(type_head));
                            }
                        }
                    } else if let Some(ms) = tree.find_child(p, SyntaxKind::PATH_SEGMENT)
                        && let Some(mt) = tree.first_ident_tok(ms)
                    {
                        let cname = strip_raw_ident(tree.raw_tok_text(src, mt));
                        if matches!(cname, "Some" | "Ok")
                            && let Some(arg_list) = tree.find_child(expr_nid, SyntaxKind::ARG_LIST)
                            && let Some(arg0) = tree.non_attr_child_nodes(arg_list).next()
                            && let Some(inner) = infer_expr_local_adt_type(ctx, arg0, depth + 1)
                        {
                            let mut wrap =
                                TypeExpr::simple(if cname == "Some" { "Option" } else { "Result" });
                            wrap.args.push(inner);
                            return Some(wrap);
                        }
                    }
                }
                return None;
            }
            _ => return None,
        }
    }
    None
}

/// Extract the nearest lexical binding's lightweight `TypeExpr` for `var_name` visible at
/// `use_byte` within `ctx.stop_nid` (checking `let` statements, `if let`/`while let` chains,
/// `match` arms, and enclosing fn/closure params).
/// Properly respects lexical shadowing: a closer binding with an unknown or non-ADT type
/// (`let s = 42;` or untyped closure param `|s| s.x`) shadows any outer `let s = S { .. }`
/// and returns `None`.
fn infer_local_var_type_expr(
    ctx: LocalAdtCtx<'_>,
    use_ancs: &[u32],
    var_name: &str,
    use_byte: u32,
    depth: u8,
) -> Option<TypeExpr> {
    if depth >= MAX_LOCAL_ADT_INFER_DEPTH {
        return None;
    }
    let tree = ctx.tree;
    let src = ctx.src;
    // Track `(decl_byte, Option<TypeExpr>)` of the innermost/latest lexical binding of `var_name`.
    let mut best: Option<(u32, Option<TypeExpr>)> = None;

    let inspect_let_pat = |pat_nid: u32,
                           rhs_nid: Option<u32>,
                           ty_node: Option<u32>,
                           best: &mut Option<(u32, Option<TypeExpr>)>| {
        let Some((decl_pos, unwrap_chain)) = find_pat_var_unwrap(tree, src, pat_nid, var_name)
        else {
            if let Some(decl_pos) = find_pat_binding_offset(tree, src, pat_nid, var_name)
                && decl_pos < use_byte
                && best.as_ref().is_none_or(|(b, _)| decl_pos > *b)
            {
                *best = Some((decl_pos, None));
            }
            return;
        };
        if decl_pos >= use_byte || best.as_ref().is_some_and(|(b, _)| decl_pos <= *b) {
            return;
        }
        let mut base_ty: Option<TypeExpr> = None;
        if let Some(tn) = ty_node
            && let Some(te) = crate::sig::parse_type_expr(tree.node_text(src, tn).trim())
        {
            base_ty = Some(replace_self_in_local_type(ctx, use_ancs, te));
        }
        if base_ty.is_none()
            && let Some(rhs) = rhs_nid
        {
            base_ty = infer_expr_local_adt_type(ctx, rhs, depth + 1);
        }
        let inferred = base_ty.and_then(|ty| unwrap_pat_type_expr(ty, &unwrap_chain));
        // Always record this binding position (even when `inferred` is `None`) so shadowing
        // `let s = 42;` or `if let Some(s) = unknown` masks any earlier `let s = S { .. };`.
        *best = Some((decl_pos, inferred));
    };

    for (anc_idx, &a) in use_ancs.iter().enumerate() {
        let ak = tree.nodes[a as usize].kind;
        if ak == SyntaxKind::MODULE {
            break;
        }
        if matches!(ak, SyntaxKind::FN | SyntaxKind::CLOSURE_EXPR)
            && let Some(pl) = tree.find_child(a, SyntaxKind::PARAM_LIST)
        {
            for p in tree.child_nodes(pl) {
                if tree.nodes[p as usize].kind != SyntaxKind::PARAM {
                    continue;
                }
                let Some(pat_nid) = tree
                    .non_attr_child_nodes(p)
                    .next()
                    .filter(|&c| tree.nodes[c as usize].kind != SyntaxKind::SELF_PARAM)
                else {
                    continue;
                };
                let mut seen_colon = false;
                let mut ty_node = None;
                for &ch in &tree.nodes[p as usize].children {
                    match ch {
                        Child::Tok(tid) if tree.tokens[tid as usize].kind == SyntaxKind::COLON => {
                            seen_colon = true;
                        }
                        Child::Node(cn)
                            if seen_colon
                                && tree.nodes[cn as usize].kind != SyntaxKind::ATTR
                                && ty_node.is_none() =>
                        {
                            ty_node = Some(cn);
                        }
                        _ => {}
                    }
                }
                inspect_let_pat(pat_nid, None, ty_node, &mut best);
            }
        }
        // Check `for pat in iter { body }` loop bindings (only inside `body`, never `iter`).
        if ak == SyntaxKind::FOR_EXPR {
            let child_on_path = anc_idx
                .checked_sub(1)
                .and_then(|i| use_ancs.get(i).copied());
            let mut pat_nid: Option<u32> = None;
            let mut body_block: Option<u32> = None;
            let mut seen_in = false;
            for &ch in &tree.nodes[a as usize].children {
                match ch {
                    Child::Tok(tid) if tree.tokens[tid as usize].kind == SyntaxKind::IN_KW => {
                        seen_in = true;
                    }
                    Child::Node(cid) => {
                        let ck = tree.nodes[cid as usize].kind;
                        if matches!(ck, SyntaxKind::ATTR | SyntaxKind::LABEL) {
                            continue;
                        }
                        if !seen_in && pat_nid.is_none() {
                            pat_nid = Some(cid);
                        } else if seen_in && ck == SyntaxKind::BLOCK_EXPR {
                            body_block = Some(cid);
                        }
                    }
                    _ => {}
                }
            }
            if body_block.is_some()
                && body_block == child_on_path
                && let Some(p) = pat_nid
                && let Some(decl_pos) = find_pat_binding_offset(tree, src, p, var_name)
                && decl_pos < use_byte
                && best.as_ref().is_none_or(|(b, _)| decl_pos > *b)
            {
                best = Some((decl_pos, None));
            }
        }
        // Check `if let` / `if cond && let` / `while let` bindings (strictly excluding `else`).
        if matches!(ak, SyntaxKind::IF_EXPR | SyntaxKind::WHILE_EXPR) {
            let mut cond_nid: Option<u32> = None;
            let mut seen_else = false;
            let mut in_else = false;
            let child_on_path = anc_idx
                .checked_sub(1)
                .and_then(|i| use_ancs.get(i).copied());
            for &ch in &tree.nodes[a as usize].children {
                match ch {
                    Child::Tok(tid) if tree.tokens[tid as usize].kind == SyntaxKind::ELSE_KW => {
                        seen_else = true;
                    }
                    Child::Node(cid) => {
                        if matches!(
                            tree.nodes[cid as usize].kind,
                            SyntaxKind::ATTR | SyntaxKind::LABEL
                        ) {
                            continue;
                        }
                        if seen_else {
                            if child_on_path == Some(cid) {
                                in_else = true;
                            }
                        } else if cond_nid.is_none()
                            && tree.nodes[cid as usize].kind != SyntaxKind::BLOCK_EXPR
                        {
                            cond_nid = Some(cid);
                        }
                    }
                    _ => {}
                }
            }
            if !in_else && let Some(cn) = cond_nid {
                let mut let_exprs = Vec::new();
                collect_cond_let_exprs(tree, cn, &mut let_exprs);
                for le in let_exprs {
                    if tree.nodes[le as usize].byte_end > use_byte {
                        continue;
                    }
                    let mut pat = None;
                    let mut seen_eq = false;
                    let mut rhs = None;
                    for &ch in &tree.nodes[le as usize].children {
                        match ch {
                            Child::Tok(tid) if tree.tokens[tid as usize].kind == SyntaxKind::EQ => {
                                seen_eq = true;
                            }
                            Child::Node(cid) => {
                                if !seen_eq && pat.is_none() {
                                    pat = Some(cid);
                                } else if seen_eq && rhs.is_none() {
                                    rhs = Some(cid);
                                }
                            }
                            _ => {}
                        }
                    }
                    if let Some(p) = pat {
                        inspect_let_pat(p, rhs, None, &mut best);
                    }
                }
            }
        }
        // Check `match expr { Some(var) => ... }` arm bindings.
        if ak == SyntaxKind::MATCH_ARM {
            let mut arm_pat = None;
            for &ch in &tree.nodes[a as usize].children {
                match ch {
                    Child::Tok(tid) if tree.tokens[tid as usize].kind == SyntaxKind::FAT_ARROW => {
                        break;
                    }
                    Child::Node(cid) if tree.nodes[cid as usize].kind != SyntaxKind::ATTR => {
                        arm_pat = Some(cid);
                        break;
                    }
                    _ => {}
                }
            }
            if let Some(p) = arm_pat {
                let scrutinee = use_ancs
                    .get(anc_idx + 2)
                    .copied()
                    .filter(|&m| tree.nodes[m as usize].kind == SyntaxKind::MATCH_EXPR)
                    .and_then(|m| tree.non_attr_child_nodes(m).next());
                inspect_let_pat(p, scrutinee, None, &mut best);
            }
        }
        // Check `LET_STMT` bindings directly in enclosing `BLOCK_EXPR`s strictly completed before
        // `use_byte` (so neither `let snap = snap.fn_start;` nor `let Some(snap) = opt else { snap.fn_start }`
        // treats the LHS binding as already in scope inside its own initializer or `else` block).
        if ak == SyntaxKind::BLOCK_EXPR {
            let inspect_stmt = |stmt: u32, best: &mut Option<(u32, Option<TypeExpr>)>| {
                let sn = &tree.nodes[stmt as usize];
                if sn.kind != SyntaxKind::LET_STMT || sn.byte_end > use_byte {
                    return;
                }
                let mut pat: Option<u32> = None;
                let mut has_colon = false;
                let mut has_eq = false;
                let mut init_expr: Option<u32> = None;
                let mut ty_node: Option<u32> = None;
                for &ch in &tree.nodes[stmt as usize].children {
                    match ch {
                        Child::Tok(tid) => {
                            let tk = tree.tokens[tid as usize].kind;
                            if tk == SyntaxKind::COLON && !has_eq {
                                has_colon = true;
                            } else if tk == SyntaxKind::EQ {
                                has_eq = true;
                            }
                        }
                        Child::Node(cn) => {
                            if tree.nodes[cn as usize].kind == SyntaxKind::ATTR {
                                continue;
                            }
                            if pat.is_none() && !has_colon && !has_eq {
                                pat = Some(cn);
                            } else if has_eq && init_expr.is_none() {
                                init_expr = Some(cn);
                            } else if has_colon && !has_eq && ty_node.is_none() {
                                ty_node = Some(cn);
                            }
                        }
                    }
                }
                if let Some(p) = pat {
                    inspect_let_pat(p, init_expr, ty_node, best);
                }
            };
            for ch in tree.child_nodes(a) {
                let ck = tree.nodes[ch as usize].kind;
                if ck == SyntaxKind::LET_STMT {
                    inspect_stmt(ch, &mut best);
                } else if ck == SyntaxKind::STMT_LIST {
                    for st in tree.child_nodes(ch) {
                        inspect_stmt(st, &mut best);
                    }
                }
            }
        }
        if a == ctx.stop_nid {
            break;
        }
    }
    best.and_then(|(_, ty)| ty)
}

/// Extract the nearest lexical binding's struct/union head name for `var_name` visible at
/// `use_byte` within `owner_block`.
fn infer_local_var_adt_head(
    tree: &SyntaxTree,
    src: &str,
    owner_block: u32,
    use_ancs: &[u32],
    var_name: &str,
    use_byte: u32,
) -> Option<String> {
    let ctx = LocalAdtCtx {
        tree,
        src,
        stop_nid: owner_block,
    };
    let ty = infer_local_var_type_expr(ctx, use_ancs, var_name, use_byte, 0)?;
    let head = ty.peel_smart_ptr().head_name()?;
    Some(strip_raw_ident(head).to_owned())
}

/// Extract the local struct/union head name of a `FIELD_EXPR`'s receiver expression.
fn infer_field_expr_receiver_adt_head(
    tree: &SyntaxTree,
    src: &str,
    field_expr_nid: u32,
    field_ancs: &[u32],
    stop_nid: u32,
) -> Option<String> {
    let mut recv = tree.non_attr_child_nodes(field_expr_nid).next()?;
    for _ in 0..4 {
        match tree.nodes[recv as usize].kind {
            SyntaxKind::PAREN_EXPR | SyntaxKind::PREFIX_EXPR | SyntaxKind::REF_EXPR => {
                recv = tree.non_attr_child_nodes(recv).next()?;
            }
            _ => break,
        }
    }
    let ctx = LocalAdtCtx {
        tree,
        src,
        stop_nid,
    };
    match tree.nodes[recv as usize].kind {
        SyntaxKind::PATH_EXPR => {
            let p = tree.find_child(recv, SyntaxKind::PATH)?;
            if tree.find_child(p, SyntaxKind::PATH).is_some() {
                return None;
            }
            let seg = tree.find_child(p, SyntaxKind::PATH_SEGMENT)?;
            let tok = tree.first_ident_tok(seg)?;
            let ident = strip_raw_ident(tree.raw_tok_text(src, tok));
            if ident == "self" {
                enclosing_impl_self_head(tree, src, field_ancs, stop_nid)
            } else {
                infer_local_var_adt_head(
                    tree,
                    src,
                    stop_nid,
                    field_ancs,
                    ident,
                    tree.tokens[tok as usize].byte_start,
                )
            }
        }
        _ => infer_expr_local_adt_type(ctx, recv, 0)
            .and_then(|ty| ty.peel_smart_ptr().head_name().map(str::to_owned))
            .map(|h| strip_raw_ident(&h).to_owned()),
    }
}

/// Check if a `RECORD_EXPR_FIELD` or `RECORD_PAT_FIELD` has a `:` token (explicit `field: val`
/// vs shorthand `field`).
fn record_field_has_colon(tree: &SyntaxTree, rf_nid: u32) -> bool {
    tree.nodes[rf_nid as usize].children.iter().any(
        |ch| matches!(*ch, Child::Tok(tid) if tree.tokens[tid as usize].kind == SyntaxKind::COLON),
    )
}

/// If `ancs` points at the field-name token of a `RECORD_EXPR_FIELD` or `RECORD_PAT_FIELD`
/// (either explicit `field: expr` or shorthand `field`), return its enclosing `RECORD_EXPR` or
/// `RECORD_PAT` node id.
fn find_record_field_owner_node(tree: &SyntaxTree, ancs: &[u32]) -> Option<u32> {
    let ref_nid = *ancs.iter().take(5).find(|&&a| {
        matches!(
            tree.nodes[a as usize].kind,
            SyntaxKind::RECORD_EXPR_FIELD | SyntaxKind::RECORD_PAT_FIELD
        )
    })?;
    let ref_kind = tree.nodes[ref_nid as usize].kind;
    let is_field_pos = if record_field_has_colon(tree, ref_nid) {
        ancs.first()
            .is_some_and(|&n0| tree.nodes[n0 as usize].kind == SyntaxKind::NAME_REF)
            && ancs.get(1) == Some(&ref_nid)
    } else if ref_kind == SyntaxKind::RECORD_EXPR_FIELD {
        ancs.get(4) == Some(&ref_nid)
            && tree.nodes[ancs[0] as usize].kind == SyntaxKind::NAME_REF
            && tree.nodes[ancs[1] as usize].kind == SyntaxKind::PATH_SEGMENT
            && tree.nodes[ancs[2] as usize].kind == SyntaxKind::PATH
            && tree.nodes[ancs[3] as usize].kind == SyntaxKind::PATH_EXPR
            && tree.find_child(ref_nid, SyntaxKind::PATH_EXPR) == Some(ancs[3])
    } else {
        tree.find_child(ref_nid, SyntaxKind::IDENT_PAT)
            .is_some_and(|ip| {
                ancs.first()
                    .is_some_and(|&n0| tree.nodes[n0 as usize].kind == SyntaxKind::NAME)
                    && ancs.get(1) == Some(&ip)
            })
    };
    if !is_field_pos {
        return None;
    }
    ancs.iter().copied().find(|&a| {
        matches!(
            tree.nodes[a as usize].kind,
            SyntaxKind::RECORD_EXPR | SyntaxKind::RECORD_PAT
        )
    })
}

/// Collect single-file occurrences `(byte_start, byte_len, is_decl)` of a named field declared on
/// a function-local `struct` or `union` inside an enclosing `FN` body (e.g.
/// `fn f() { struct S { x: u32 } impl S { fn g(&self) { let _ = self.x; } } let s = S { x: 1 }; s.x }`).
fn collect_nested_local_field_occurrences(
    tree: &SyntaxTree,
    src: &str,
    byte_offset: u32,
    crate_id: u16,
    crate_name: &str,
    resolved_path: &Path,
) -> Option<NestedFnOccurrences> {
    let tid = tree.find_token_at(byte_offset)?;
    let tok = tree.tokens[tid as usize];
    if tok.kind != SyntaxKind::IDENT {
        return None;
    }
    let ancestors = tree.ancestors(tok.parent);
    let outermost_fn = ancestors
        .iter()
        .copied()
        .rfind(|&a| tree.nodes[a as usize].kind == SyntaxKind::FN)?;
    let cursor_ident = strip_raw_ident(tree.raw_tok_text(src, tid));

    let (adt_nid, field_nid, owner_block): (u32, u32, u32) = if ancestors
        .first()
        .is_some_and(|&n0| tree.nodes[n0 as usize].kind == SyntaxKind::NAME)
        && let Some(&rf_nid) = ancestors.get(1)
        && tree.nodes[rf_nid as usize].kind == SyntaxKind::RECORD_FIELD
        && let Some(&rfl_nid) = ancestors.get(2)
        && tree.nodes[rfl_nid as usize].kind == SyntaxKind::RECORD_FIELD_LIST
        && let Some(&struct_nid) = ancestors.get(3)
        && matches!(
            tree.nodes[struct_nid as usize].kind,
            SyntaxKind::STRUCT | SyntaxKind::UNION
        ) {
        // Case 1: Cursor directly on field declaration `NAME` inside function-local struct/union.
        let adt_ancs = tree.ancestors(tree.nodes[struct_nid as usize].parent);
        if adt_ancs
            .iter()
            .take_while(|&&a| a != outermost_fn)
            .any(|&a| {
                matches!(
                    tree.nodes[a as usize].kind,
                    SyntaxKind::IMPL | SyntaxKind::TRAIT | SyntaxKind::MODULE
                )
            })
        {
            return None;
        }
        let ob = adt_ancs
            .iter()
            .copied()
            .take_while(|&a| a != outermost_fn)
            .find(|&a| tree.nodes[a as usize].kind == SyntaxKind::BLOCK_EXPR)?;
        (struct_nid, rf_nid, ob)
    } else if ancestors
        .first()
        .is_some_and(|&n0| tree.nodes[n0 as usize].kind == SyntaxKind::NAME_REF)
        && let Some(&fe_nid) = ancestors.get(1)
        && tree.nodes[fe_nid as usize].kind == SyntaxKind::FIELD_EXPR
    {
        // Case 2: Cursor on `.field` access (`self.field` or `local.field`).
        let adt_head =
            infer_field_expr_receiver_adt_head(tree, src, fe_nid, &ancestors, outermost_fn)?;
        let (struct_nid, ob) =
            resolve_local_adt_in_ancestors(tree, src, &ancestors, outermost_fn, &adt_head)?;
        let fnid = find_record_field_by_name(tree, src, struct_nid, cursor_ident)?;
        (struct_nid, fnid, ob)
    } else {
        // Case 3: Cursor on field key (explicit `field: ...` or shorthand `field`) in struct literal/pattern.
        let rec_nid = find_record_field_owner_node(tree, &ancestors)?;
        let adt_head = local_record_type_head(tree, src, rec_nid, &ancestors, outermost_fn)?;
        let (struct_nid, ob) =
            resolve_local_adt_in_ancestors(tree, src, &ancestors, outermost_fn, &adt_head)?;
        let fnid = find_record_field_by_name(tree, src, struct_nid, cursor_ident)?;
        (struct_nid, fnid, ob)
    };

    let adt_name_tok = tree
        .find_child(adt_nid, SyntaxKind::NAME)
        .and_then(|nn| tree.first_ident_tok(nn))?;
    let adt_name = strip_raw_ident(tree.raw_tok_text(src, adt_name_tok)).to_owned();
    let field_name_tok = tree
        .find_child(field_nid, SyntaxKind::NAME)
        .and_then(|nn| tree.first_ident_tok(nn))?;
    let nt = tree.tokens[field_name_tok as usize];
    let field_name = strip_raw_ident(tree.raw_tok_text(src, field_name_tok)).to_owned();
    let decl_len = nt.byte_end.saturating_sub(nt.byte_start);
    let (nested_def, owner_name) = build_local_item_resolved_def_and_owner(
        tree,
        src,
        field_nid,
        nt,
        &field_name,
        "field",
        crate_id,
        crate_name,
        resolved_path,
        owner_block,
        outermost_fn,
    );

    let scope_node = &tree.nodes[owner_block as usize];
    let mut occs: Vec<(u32, u32, bool)> = vec![(nt.byte_start, decl_len, true)];

    let is_adt_shadowed = |t_ancs: &[u32]| -> bool {
        let mut inner_hits = Vec::new();
        for &a in t_ancs {
            if a == owner_block {
                break;
            }
            if tree.nodes[a as usize].kind == SyntaxKind::BLOCK_EXPR {
                inner_hits.clear();
                collect_direct_matching_local_items_in_block(
                    tree,
                    src,
                    a,
                    &adt_name,
                    Some((true, false)),
                    &mut inner_hits,
                );
                if !inner_hits.is_empty() {
                    return true;
                }
            }
        }
        false
    };

    for (tok_idx, t) in tree.tokens.iter().enumerate() {
        if t.kind != SyntaxKind::IDENT
            || t.byte_start < scope_node.byte_start
            || t.byte_end > scope_node.byte_end
            || t.byte_start == nt.byte_start
        {
            continue;
        }
        if strip_raw_ident(tree.raw_tok_text(src, tok_idx as u32)) != field_name {
            continue;
        }
        let t_ancs = tree.ancestors(t.parent);
        if t_ancs
            .iter()
            .take_while(|&&a| a != owner_block)
            .any(|&a| tree.nodes[a as usize].kind == SyntaxKind::MODULE)
            || is_adt_shadowed(&t_ancs)
        {
            continue;
        }

        let matched = if t_ancs
            .first()
            .is_some_and(|&n0| tree.nodes[n0 as usize].kind == SyntaxKind::NAME_REF)
            && let Some(&fe_nid) = t_ancs.get(1)
            && tree.nodes[fe_nid as usize].kind == SyntaxKind::FIELD_EXPR
        {
            infer_field_expr_receiver_adt_head(tree, src, fe_nid, &t_ancs, owner_block).as_deref()
                == Some(adt_name.as_str())
        } else if let Some(rec_nid) = find_record_field_owner_node(tree, &t_ancs) {
            local_record_type_head(tree, src, rec_nid, &t_ancs, owner_block).as_deref()
                == Some(adt_name.as_str())
        } else if t_ancs
            .iter()
            .any(|&a| tree.nodes[a as usize].kind == SyntaxKind::TOKEN_TREE)
            && !t_ancs
                .iter()
                .any(|&a| tree.nodes[a as usize].kind == SyntaxKind::ATTR)
        {
            // Macro token tree: `<recv>.<field>` (not method call `<recv>.<field>(`).
            let next_nt =
                ((tok_idx + 1)..tree.tokens.len()).find(|&ni| !tree.tokens[ni].kind.is_trivia());
            let is_call = next_nt.is_some_and(|ni| tree.tokens[ni].kind == SyntaxKind::L_PAREN);
            if is_call {
                false
            } else {
                let mut prevs = (0..tok_idx)
                    .rev()
                    .filter(|&pi| !tree.tokens[pi].kind.is_trivia());
                match (prevs.next(), prevs.next(), prevs.next()) {
                    (Some(i1), Some(i2), i3)
                        if tree.tokens[i1].kind == SyntaxKind::DOT
                            && tree.tokens[i2].kind == SyntaxKind::IDENT
                            && !i3.is_some_and(|idx| {
                                matches!(
                                    tree.tokens[idx].kind,
                                    SyntaxKind::DOT | SyntaxKind::COLON2
                                )
                            }) =>
                    {
                        let rname = strip_raw_ident(tree.raw_tok_text(src, i2 as u32));
                        if rname == "self" {
                            enclosing_impl_self_head(tree, src, &t_ancs, owner_block).as_deref()
                                == Some(adt_name.as_str())
                        } else {
                            infer_local_var_adt_head(
                                tree,
                                src,
                                owner_block,
                                &t_ancs,
                                rname,
                                tree.tokens[i2].byte_start,
                            )
                            .as_deref()
                                == Some(adt_name.as_str())
                        }
                    }
                    _ => false,
                }
            }
        } else {
            false
        };
        if matched {
            occs.push((t.byte_start, t.byte_end.saturating_sub(t.byte_start), false));
        }
    }
    sort_dedup_occs(&mut occs);
    Some((nested_def, occs, owner_name))
}

// ============================================================================
// Single-file lexical references: Lifetimes, Labels, Control-Flow Branches /
// Exit / Yield / Loop-Break Points, Trait `Self`, Primitives, `use self;`, and
// Struct/Union/Enum/Variant constructor-brace (`{` / `(`) cursor detection.
// ============================================================================

/// Kind of constructor-literal filter requested when the cursor sits directly on
/// the opening `{` or `(` of a `struct`/`union`/`enum`/`variant` definition.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum AdtCtorFilter {
    /// `struct Foo { ... }` / `union Foo { ... }` / `enum E { A { ... } }`: keep only `RECORD_EXPR` paths.
    RecordExpr,
    /// `struct Foo(...)`: keep only `CALL_EXPR` tuple constructor paths.
    TupleCallExpr,
    /// `enum Foo { ... }`: keep only value-expression `Foo::Variant` paths (excluding `PATH_TYPE`).
    EnumValuePath,
}

/// Detect when the cursor sits directly on the opening `{` or `(` of a `STRUCT`/`UNION`/`ENUM`/
/// `VARIANT` field or variant list (e.g. `struct Foo $0{`, `struct Foo$0(i32)`, `enum Foo $0{`),
/// returning `(decl_name_byte_offset, filter)`.
pub(super) fn detect_adt_ctor_brace_cursor(
    tree: &SyntaxTree,
    byte_offset: u32,
) -> Option<(u32, AdtCtorFilter)> {
    // Prefer a token starting directly at `byte_offset` (`struct Foo$0(i32)` / `enum Foo$0{`)
    // over `find_token_at`'s bias toward a preceding identifier ending at `byte_offset`.
    let tid = tree
        .tokens
        .iter()
        .position(|t| {
            t.byte_start == byte_offset
                && matches!(t.kind, SyntaxKind::L_CURLY | SyntaxKind::L_PAREN)
        })
        .map(|i| i as u32)
        .or_else(|| tree.find_token_at(byte_offset))?;
    let tok = tree.tokens[tid as usize];
    let parent = tok.parent;
    if parent == u32::MAX {
        return None;
    }
    let pk = tree.nodes[parent as usize].kind;
    let grand = tree.nodes[parent as usize].parent;
    if grand == u32::MAX {
        return None;
    }
    let gk = tree.nodes[grand as usize].kind;
    let filter = match (tok.kind, pk, gk) {
        (
            SyntaxKind::L_CURLY,
            SyntaxKind::RECORD_FIELD_LIST,
            SyntaxKind::STRUCT | SyntaxKind::UNION | SyntaxKind::VARIANT,
        ) => AdtCtorFilter::RecordExpr,
        (SyntaxKind::L_PAREN, SyntaxKind::TUPLE_FIELD_LIST, SyntaxKind::STRUCT) => {
            AdtCtorFilter::TupleCallExpr
        }
        (SyntaxKind::L_CURLY, SyntaxKind::VARIANT_LIST, SyntaxKind::ENUM) => {
            AdtCtorFilter::EnumValuePath
        }
        _ => return None,
    };
    let name_node = tree.find_child(grand, SyntaxKind::NAME)?;
    let name_tok = tree.first_ident_tok(name_node)?;
    Some((tree.tokens[name_tok as usize].byte_start, filter))
}

/// Verify whether a reference hit at `byte_start` in `src` satisfies `filter` for ADT constructor search.
pub(super) fn ref_hit_matches_adt_ctor_filter(
    src: &str,
    byte_start: u32,
    filter: AdtCtorFilter,
) -> bool {
    let tree = SyntaxTree::build_for_offset(src, byte_start);
    let Some(tid) = tree.find_token_at(byte_start) else {
        return false;
    };
    let ancs = tree.ancestors(tree.tokens[tid as usize].parent);
    if ancs.iter().any(|&a| {
        matches!(
            tree.nodes[a as usize].kind,
            SyntaxKind::PATH_TYPE | SyntaxKind::USE_TREE
        )
    }) {
        return false;
    }
    match filter {
        AdtCtorFilter::RecordExpr => {
            // Find the outermost `PATH` ancestor and require its parent to be `RECORD_EXPR`.
            let mut outermost_path = None;
            for &a in &ancs {
                match tree.nodes[a as usize].kind {
                    SyntaxKind::PATH => outermost_path = Some(a),
                    SyntaxKind::PATH_SEGMENT | SyntaxKind::NAME_REF => {}
                    _ => break,
                }
            }
            outermost_path.is_some_and(|p| {
                let pp = tree.nodes[p as usize].parent;
                pp != u32::MAX && tree.nodes[pp as usize].kind == SyntaxKind::RECORD_EXPR
            })
        }
        AdtCtorFilter::TupleCallExpr => {
            let mut path_expr = None;
            for &a in &ancs {
                match tree.nodes[a as usize].kind {
                    SyntaxKind::PATH_EXPR => {
                        path_expr = Some(a);
                        break;
                    }
                    SyntaxKind::PATH | SyntaxKind::PATH_SEGMENT | SyntaxKind::NAME_REF => {}
                    _ => break,
                }
            }
            path_expr.is_some_and(|pe| {
                let pp = tree.nodes[pe as usize].parent;
                pp != u32::MAX && tree.nodes[pp as usize].kind == SyntaxKind::CALL_EXPR
            })
        }
        AdtCtorFilter::EnumValuePath => {
            // Enum value constructor `Foo::A`, `Foo::B()`, `Foo::C{}`: inside `PATH_EXPR` or
            // `RECORD_EXPR` and immediately followed by `::` (qualifier of a variant path).
            let in_expr = ancs.iter().any(|&a| {
                matches!(
                    tree.nodes[a as usize].kind,
                    SyntaxKind::PATH_EXPR | SyntaxKind::RECORD_EXPR
                )
            });
            if !in_expr {
                return false;
            }
            let tok = tree.tokens[tid as usize];
            src.get(tok.byte_end as usize..)
                .is_some_and(|rest| rest.trim_start().starts_with("::"))
        }
    }
}

/// Normalize an end-of-token cursor position (`ident$0 `, `'a$0)`, `CONST$0:`, `if$0 true`) to the
/// last byte of the immediately preceding token, while leaving ADT constructor `{`/`(` untouched.
pub(super) fn effective_refs_cursor_offset(tree: &SyntaxTree, byte_offset: u32) -> u32 {
    if detect_adt_ctor_brace_cursor(tree, byte_offset).is_some() {
        return byte_offset;
    }
    let is_target_tok = |k: SyntaxKind| {
        matches!(
            k,
            SyntaxKind::IDENT
                | SyntaxKind::LIFETIME_IDENT
                | SyntaxKind::SELF_TYPE_KW
                | SyntaxKind::SELF_KW
                | SyntaxKind::SUPER_KW
                | SyntaxKind::CRATE_KW
                | SyntaxKind::FN_KW
                | SyntaxKind::ASYNC_KW
                | SyntaxKind::IF_KW
                | SyntaxKind::MATCH_KW
                | SyntaxKind::FAT_ARROW
                | SyntaxKind::FOR_KW
                | SyntaxKind::WHILE_KW
                | SyntaxKind::LOOP_KW
                | SyntaxKind::BREAK_KW
                | SyntaxKind::CONTINUE_KW
                | SyntaxKind::RETURN_KW
        )
    };
    if let Some(tid) = tree.find_token_at(byte_offset)
        && is_target_tok(tree.tokens[tid as usize].kind)
    {
        return byte_offset;
    }
    if byte_offset > 0
        && let Some(prev_tid) = tree.find_token_at(byte_offset - 1)
    {
        let ptok = tree.tokens[prev_tid as usize];
        if ptok.byte_end == byte_offset && is_target_tok(ptok.kind) {
            return byte_offset - 1;
        }
    }
    byte_offset
}

fn normalize_lifetime_name(raw: &str) -> &str {
    let s = raw.strip_prefix('\'').unwrap_or(raw);
    s.strip_prefix("r#").unwrap_or(s)
}

fn node_direct_label_name<'a>(
    tree: &SyntaxTree,
    src: &'a str,
    nid: u32,
) -> Option<(&'a str, u32, u32)> {
    let lbl = tree.find_child(nid, SyntaxKind::LABEL)?;
    let lt = tree.find_child(lbl, SyntaxKind::LIFETIME)?;
    for &ch in &tree.nodes[lt as usize].children {
        if let Child::Tok(tid) = ch
            && tree.tokens[tid as usize].kind == SyntaxKind::LIFETIME_IDENT
        {
            let tok = tree.tokens[tid as usize];
            return Some((
                normalize_lifetime_name(tree.raw_tok_text(src, tid)),
                tok.byte_start,
                tree.nodes[lbl as usize].byte_end,
            ));
        }
    }
    None
}

fn expr_lifetime_label_name<'a>(
    tree: &SyntaxTree,
    src: &'a str,
    expr_nid: u32,
) -> Option<(&'a str, u32)> {
    let lt = tree.find_child(expr_nid, SyntaxKind::LIFETIME)?;
    for &ch in &tree.nodes[lt as usize].children {
        if let Child::Tok(tid) = ch
            && tree.tokens[tid as usize].kind == SyntaxKind::LIFETIME_IDENT
        {
            return Some((
                normalize_lifetime_name(tree.raw_tok_text(src, tid)),
                tree.tokens[tid as usize].byte_end,
            ));
        }
    }
    None
}

fn node_declares_lifetime_param(
    tree: &SyntaxTree,
    src: &str,
    nid: u32,
    target_norm: &str,
) -> Option<(u32, u32)> {
    let gpl = tree
        .find_child(nid, SyntaxKind::GENERIC_PARAM_LIST)
        .or_else(|| {
            tree.find_child(nid, SyntaxKind::FOR_BINDER)
                .and_then(|fb| tree.find_child(fb, SyntaxKind::GENERIC_PARAM_LIST))
        })?;
    for param in tree.child_nodes(gpl) {
        if tree.nodes[param as usize].kind == SyntaxKind::LIFETIME_PARAM
            && let Some(lt) = tree.find_child(param, SyntaxKind::LIFETIME)
        {
            for &ch in &tree.nodes[lt as usize].children {
                if let Child::Tok(tid) = ch
                    && tree.tokens[tid as usize].kind == SyntaxKind::LIFETIME_IDENT
                    && normalize_lifetime_name(tree.raw_tok_text(src, tid)) == target_norm
                {
                    let tok = tree.tokens[tid as usize];
                    return Some((tok.byte_start, tok.byte_end));
                }
            }
        }
    }
    None
}

fn is_label_position(tree: &SyntaxTree, tok_parent: u32) -> bool {
    let ancs = tree.ancestors(tok_parent);
    if ancs.len() < 2 {
        return false;
    }
    let k0 = tree.nodes[ancs[0] as usize].kind;
    let k1 = tree.nodes[ancs[1] as usize].kind;
    k0 == SyntaxKind::LIFETIME
        && matches!(
            k1,
            SyntaxKind::LABEL | SyntaxKind::BREAK_EXPR | SyntaxKind::CONTINUE_EXPR
        )
}

fn collect_label_refs_recursive(
    tree: &SyntaxTree,
    src: &str,
    nid: u32,
    root_nid: u32,
    target_norm: &str,
    out: &mut Vec<(u32, u32)>,
) {
    let node = &tree.nodes[nid as usize];
    if nid != root_nid {
        // Nested functions/closures start a fresh label namespace.
        if matches!(node.kind, SyntaxKind::FN | SyntaxKind::CLOSURE_EXPR) {
            return;
        }
        // Inner label with the exact same name shadows the outer label.
        if matches!(
            node.kind,
            SyntaxKind::LOOP_EXPR
                | SyntaxKind::WHILE_EXPR
                | SyntaxKind::FOR_EXPR
                | SyntaxKind::BLOCK_EXPR
        ) && node_direct_label_name(tree, src, nid).is_some_and(|(n, _, _)| n == target_norm)
        {
            return;
        }
    }
    if matches!(
        node.kind,
        SyntaxKind::BREAK_EXPR | SyntaxKind::CONTINUE_EXPR
    ) && let Some(lt) = tree.find_child(nid, SyntaxKind::LIFETIME)
    {
        for &ch in &tree.nodes[lt as usize].children {
            if let Child::Tok(tid) = ch
                && tree.tokens[tid as usize].kind == SyntaxKind::LIFETIME_IDENT
                && normalize_lifetime_name(tree.raw_tok_text(src, tid)) == target_norm
            {
                let tok = tree.tokens[tid as usize];
                out.push((tok.byte_start, tok.byte_end));
            }
        }
    }
    for child in tree.child_nodes(nid) {
        collect_label_refs_recursive(tree, src, child, root_nid, target_norm, out);
    }
}

fn collect_lifetime_refs_recursive(
    tree: &SyntaxTree,
    src: &str,
    nid: u32,
    root_nid: u32,
    decl_start: u32,
    target_norm: &str,
    out: &mut Vec<(u32, u32)>,
) {
    let node = &tree.nodes[nid as usize];
    if nid != root_nid
        && matches!(
            node.kind,
            SyntaxKind::FN
                | SyntaxKind::IMPL
                | SyntaxKind::TRAIT
                | SyntaxKind::STRUCT
                | SyntaxKind::ENUM
                | SyntaxKind::UNION
                | SyntaxKind::TYPE_ALIAS
                | SyntaxKind::FOR_BINDER
        )
        && node_declares_lifetime_param(tree, src, nid, target_norm).is_some()
    {
        return;
    }
    for &ch in &node.children {
        match ch {
            Child::Node(child) => {
                collect_lifetime_refs_recursive(
                    tree,
                    src,
                    child,
                    root_nid,
                    decl_start,
                    target_norm,
                    out,
                );
            }
            Child::Tok(tid) => {
                let tok = tree.tokens[tid as usize];
                if tok.kind == SyntaxKind::LIFETIME_IDENT
                    && tok.byte_start != decl_start
                    && !is_label_position(tree, tok.parent)
                    && normalize_lifetime_name(tree.raw_tok_text(src, tid)) == target_norm
                {
                    out.push((tok.byte_start, tok.byte_end));
                }
            }
        }
    }
}

pub(super) fn is_async_block(tree: &SyntaxTree, nid: u32) -> bool {
    tree.nodes[nid as usize].kind == SyntaxKind::BLOCK_EXPR
        && tree.nodes[nid as usize]
            .children
            .iter()
            .any(|&ch| matches!(ch, Child::Tok(t) if tree.tokens[t as usize].kind == SyntaxKind::ASYNC_KW))
}

fn is_try_block(tree: &SyntaxTree, nid: u32) -> bool {
    tree.nodes[nid as usize].kind == SyntaxKind::BLOCK_EXPR
        && tree.nodes[nid as usize].children.iter().any(
            |&ch| matches!(ch, Child::Tok(t) if tree.tokens[t as usize].kind == SyntaxKind::TRY_KW),
        )
}

pub(super) fn find_direct_tok(tree: &SyntaxTree, nid: u32, kind: SyntaxKind) -> Option<u32> {
    for &ch in &tree.nodes[nid as usize].children {
        if let Child::Tok(tid) = ch
            && tree.tokens[tid as usize].kind == kind
        {
            return Some(tid);
        }
    }
    None
}

fn match_arm_body_expr(tree: &SyntaxTree, arm_nid: u32) -> Option<u32> {
    let mut after_arrow = false;
    for &ch in &tree.nodes[arm_nid as usize].children {
        match ch {
            Child::Tok(tid) if tree.tokens[tid as usize].kind == SyntaxKind::FAT_ARROW => {
                after_arrow = true;
            }
            Child::Node(c) if after_arrow => {
                let ck = tree.nodes[c as usize].kind;
                if ck != SyntaxKind::ATTR {
                    return Some(c);
                }
            }
            _ => {}
        }
    }
    None
}

fn block_tail_expr(tree: &SyntaxTree, block_nid: u32) -> Option<u32> {
    let sl = tree.find_child(block_nid, SyntaxKind::STMT_LIST)?;
    let last_node = tree.child_nodes(sl).last()?;
    let lk = tree.nodes[last_node as usize].kind;
    if lk == SyntaxKind::LET_STMT {
        return None;
    }
    if lk == SyntaxKind::EXPR_STMT {
        if find_direct_tok(tree, last_node, SyntaxKind::SEMICOLON).is_some() {
            return None;
        }
        return tree.first_non_attr_child(last_node);
    }
    Some(last_node)
}

fn if_expr_branches(tree: &SyntaxTree, if_nid: u32) -> (Option<u32>, Option<u32>) {
    let mut seen_else = false;
    let mut then_blk = None;
    let mut else_expr = None;
    for &ch in &tree.nodes[if_nid as usize].children {
        match ch {
            Child::Tok(tid) if tree.tokens[tid as usize].kind == SyntaxKind::ELSE_KW => {
                seen_else = true;
            }
            Child::Node(c) => {
                let ck = tree.nodes[c as usize].kind;
                if seen_else {
                    if matches!(ck, SyntaxKind::BLOCK_EXPR | SyntaxKind::IF_EXPR) {
                        else_expr = Some(c);
                    }
                } else if ck == SyntaxKind::BLOCK_EXPR {
                    then_blk = Some(c);
                }
            }
            _ => {}
        }
    }
    (then_blk, else_expr)
}

pub(super) fn collect_branch_tail_exprs(tree: &SyntaxTree, nid: u32, out: &mut Vec<(u32, u32)>) {
    let node = &tree.nodes[nid as usize];
    match node.kind {
        SyntaxKind::BLOCK_EXPR => {
            if let Some(tail) = block_tail_expr(tree, nid) {
                collect_branch_tail_exprs(tree, tail, out);
            }
        }
        SyntaxKind::IF_EXPR => {
            let (then_b, else_b) = if_expr_branches(tree, nid);
            if let Some(tb) = then_b {
                collect_branch_tail_exprs(tree, tb, out);
            }
            if let Some(eb) = else_b {
                collect_branch_tail_exprs(tree, eb, out);
            }
        }
        SyntaxKind::MATCH_EXPR => {
            if let Some(arms) = tree.find_child(nid, SyntaxKind::MATCH_ARM_LIST) {
                for arm in tree.child_nodes(arms) {
                    if tree.nodes[arm as usize].kind == SyntaxKind::MATCH_ARM
                        && let Some(expr) = match_arm_body_expr(tree, arm)
                    {
                        collect_branch_tail_exprs(tree, expr, out);
                    }
                }
            }
        }
        _ => {
            if node.byte_start != u32::MAX && node.byte_end > node.byte_start {
                out.push((node.byte_start, node.byte_end));
            }
        }
    }
}

fn collect_if_chain_highlights(tree: &SyntaxTree, if_nid: u32, out: &mut Vec<(u32, u32)>) {
    if let Some(if_tok) = find_direct_tok(tree, if_nid, SyntaxKind::IF_KW) {
        let t = tree.tokens[if_tok as usize];
        out.push((t.byte_start, t.byte_end));
    }
    let (then_b, else_b) = if_expr_branches(tree, if_nid);
    if let Some(tb) = then_b {
        collect_branch_tail_exprs(tree, tb, out);
    }
    if let Some(eb) = else_b {
        if tree.nodes[eb as usize].kind == SyntaxKind::IF_EXPR {
            collect_if_chain_highlights(tree, eb, out);
        } else {
            collect_branch_tail_exprs(tree, eb, out);
        }
    }
}

pub(super) fn collect_fn_exits_recursive(
    tree: &SyntaxTree,
    nid: u32,
    root_nid: u32,
    include_try_q: bool,
    in_try_block: bool,
    out: &mut Vec<(u32, u32)>,
) {
    let node = &tree.nodes[nid as usize];
    if nid != root_nid
        && (matches!(node.kind, SyntaxKind::FN | SyntaxKind::CLOSURE_EXPR)
            || is_async_block(tree, nid))
    {
        return;
    }
    let next_in_try = in_try_block || (nid != root_nid && is_try_block(tree, nid));
    if include_try_q
        && !next_in_try
        && node.kind == SyntaxKind::TRY_EXPR
        && let Some(qtok) = find_direct_tok(tree, nid, SyntaxKind::QUESTION)
    {
        let t = tree.tokens[qtok as usize];
        out.push((t.byte_start, t.byte_end));
    }
    for &ch in &node.children {
        match ch {
            Child::Node(child) => {
                collect_fn_exits_recursive(tree, child, root_nid, include_try_q, next_in_try, out);
            }
            Child::Tok(tid) => {
                if tree.tokens[tid as usize].kind == SyntaxKind::RETURN_KW {
                    let t = tree.tokens[tid as usize];
                    out.push((t.byte_start, t.byte_end));
                }
            }
        }
    }
}

fn collect_async_yields_recursive(
    tree: &SyntaxTree,
    nid: u32,
    root_nid: u32,
    include_returns: bool,
    out: &mut Vec<(u32, u32)>,
) {
    let node = &tree.nodes[nid as usize];
    if nid != root_nid
        && (matches!(node.kind, SyntaxKind::FN | SyntaxKind::CLOSURE_EXPR)
            || is_async_block(tree, nid))
    {
        return;
    }
    for &ch in &node.children {
        match ch {
            Child::Node(child) => {
                collect_async_yields_recursive(tree, child, root_nid, include_returns, out);
            }
            Child::Tok(tid) => {
                let k = tree.tokens[tid as usize].kind;
                if k == SyntaxKind::AWAIT_KW || (include_returns && k == SyntaxKind::RETURN_KW) {
                    let t = tree.tokens[tid as usize];
                    out.push((t.byte_start, t.byte_end));
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn collect_loop_jumps_recursive(
    tree: &SyntaxTree,
    src: &str,
    nid: u32,
    root_nid: u32,
    target_label: Option<&str>,
    is_labeled_block: bool,
    loop_depth: usize,
    want_break: bool,
    want_continue: bool,
    out: &mut Vec<(u32, u32)>,
) {
    let node = &tree.nodes[nid as usize];
    if nid != root_nid {
        if matches!(node.kind, SyntaxKind::FN | SyntaxKind::CLOSURE_EXPR)
            || is_async_block(tree, nid)
        {
            return;
        }
        if let Some(tl) = target_label
            && matches!(
                node.kind,
                SyntaxKind::LOOP_EXPR
                    | SyntaxKind::WHILE_EXPR
                    | SyntaxKind::FOR_EXPR
                    | SyntaxKind::BLOCK_EXPR
            )
            && node_direct_label_name(tree, src, nid).is_some_and(|(n, _, _)| n == tl)
        {
            return;
        }
    }
    let next_depth = if nid != root_nid
        && matches!(
            node.kind,
            SyntaxKind::LOOP_EXPR | SyntaxKind::WHILE_EXPR | SyntaxKind::FOR_EXPR
        ) {
        loop_depth + 1
    } else {
        loop_depth
    };

    if want_break
        && node.kind == SyntaxKind::BREAK_EXPR
        && let Some(btok) = find_direct_tok(tree, nid, SyntaxKind::BREAK_KW)
    {
        let bs = tree.tokens[btok as usize].byte_start;
        let be = tree.tokens[btok as usize].byte_end;
        match expr_lifetime_label_name(tree, src, nid) {
            Some((lbl, lbl_end)) => {
                if target_label == Some(lbl) {
                    out.push((bs, lbl_end));
                }
            }
            None => {
                if !is_labeled_block && loop_depth == 0 {
                    out.push((bs, be));
                }
            }
        }
    } else if want_continue
        && node.kind == SyntaxKind::CONTINUE_EXPR
        && let Some(ctok) = find_direct_tok(tree, nid, SyntaxKind::CONTINUE_KW)
    {
        let cs = tree.tokens[ctok as usize].byte_start;
        let ce = tree.tokens[ctok as usize].byte_end;
        match expr_lifetime_label_name(tree, src, nid) {
            Some((lbl, lbl_end)) => {
                if target_label == Some(lbl) {
                    out.push((cs, lbl_end));
                }
            }
            None => {
                if !is_labeled_block && loop_depth == 0 {
                    out.push((cs, ce));
                }
            }
        }
    }

    for child in tree.child_nodes(nid) {
        collect_loop_jumps_recursive(
            tree,
            src,
            child,
            root_nid,
            target_label,
            is_labeled_block,
            next_depth,
            want_break,
            want_continue,
            out,
        );
    }
}

fn loop_or_block_header_span(tree: &SyntaxTree, src: &str, nid: u32) -> Option<(u32, u32)> {
    let node = &tree.nodes[nid as usize];
    let lbl_span = node_direct_label_name(tree, src, nid).map(|(_, s, e)| (s, e));
    if node.kind == SyntaxKind::BLOCK_EXPR {
        return lbl_span;
    }
    let kw_kind = match node.kind {
        SyntaxKind::FOR_EXPR => SyntaxKind::FOR_KW,
        SyntaxKind::WHILE_EXPR => SyntaxKind::WHILE_KW,
        SyntaxKind::LOOP_EXPR => SyntaxKind::LOOP_KW,
        _ => return None,
    };
    let kw_tok = find_direct_tok(tree, nid, kw_kind)?;
    let ks = tree.tokens[kw_tok as usize].byte_start;
    let ke = tree.tokens[kw_tok as usize].byte_end;
    match lbl_span {
        Some((ls, _)) => Some((ls, ke)),
        None => Some((ks, ke)),
    }
}

fn collect_trait_self_tokens_recursive(
    tree: &SyntaxTree,
    nid: u32,
    root_nid: u32,
    out: &mut Vec<(u32, u32)>,
) {
    let node = &tree.nodes[nid as usize];
    if nid != root_nid && matches!(node.kind, SyntaxKind::TRAIT | SyntaxKind::IMPL) {
        return;
    }
    for &ch in &node.children {
        match ch {
            Child::Node(child) => collect_trait_self_tokens_recursive(tree, child, root_nid, out),
            Child::Tok(tid) => {
                if tree.tokens[tid as usize].kind == SyntaxKind::SELF_TYPE_KW {
                    let t = tree.tokens[tid as usize];
                    out.push((t.byte_start, t.byte_end));
                }
            }
        }
    }
}

/// Fast single-file lexical references handler for tokens that have no cross-file `GlobalDefId`:
/// - Lifetimes (`'a`, `'r#fn`) & Labels (`'a:`, `'r#break:`)
/// - Control-flow branches (`if`/`else if`, `match`, `=>`)
/// - Exit / yield / loop-break points (`fn`, `return`, `async`, `for`/`while`/`loop`, `break`/`continue`)
/// - Trait `Self` type parameter (`trait Foo where Self { fn f() -> Self; }`)
/// - Built-in primitive types (`bool`, `i32`, `str`, ...)
/// - `use self;` module self-import
///
/// Returns `Some((spans_with_ctx))` where each tuple is `(byte_start, byte_end, context)`.
pub(super) fn collect_single_file_lexical_refs(
    tree: &SyntaxTree,
    src: &str,
    byte_offset: u32,
) -> Option<Vec<(u32, u32, &'static str)>> {
    let tid = tree.find_token_at(byte_offset)?;
    let tok = tree.tokens[tid as usize];
    let ancs = tree.ancestors(tok.parent);

    // 1. Lifetimes & Labels (`LIFETIME_IDENT`)
    if tok.kind == SyntaxKind::LIFETIME_IDENT {
        let target_norm = normalize_lifetime_name(tree.raw_tok_text(src, tid));
        if is_label_position(tree, tok.parent) {
            let mut owner = None;
            for &a in &ancs {
                let k = tree.nodes[a as usize].kind;
                if matches!(k, SyntaxKind::FN | SyntaxKind::CLOSURE_EXPR) {
                    break;
                }
                if matches!(
                    k,
                    SyntaxKind::LOOP_EXPR
                        | SyntaxKind::WHILE_EXPR
                        | SyntaxKind::FOR_EXPR
                        | SyntaxKind::BLOCK_EXPR
                ) && node_direct_label_name(tree, src, a)
                    .is_some_and(|(n, _, _)| n == target_norm)
                {
                    owner = Some(a);
                    break;
                }
            }
            let owner_nid = owner?;
            let mut spans = Vec::new();
            collect_label_refs_recursive(tree, src, owner_nid, owner_nid, target_norm, &mut spans);
            spans.sort_unstable();
            spans.dedup();
            return Some(spans.into_iter().map(|(s, e)| (s, e, "label")).collect());
        }
        // Lifetime param (`'a` on fn/impl/trait/struct/enum/union/type/for<'a>).
        let mut owner = None;
        for &a in &ancs {
            if matches!(
                tree.nodes[a as usize].kind,
                SyntaxKind::FN
                    | SyntaxKind::IMPL
                    | SyntaxKind::TRAIT
                    | SyntaxKind::STRUCT
                    | SyntaxKind::ENUM
                    | SyntaxKind::UNION
                    | SyntaxKind::TYPE_ALIAS
                    | SyntaxKind::FOR_BINDER
            ) && let Some((ds, _)) = node_declares_lifetime_param(tree, src, a, target_norm)
            {
                owner = Some((a, ds));
                break;
            }
        }
        let (owner_nid, decl_start) = owner?;
        let mut spans = Vec::new();
        collect_lifetime_refs_recursive(
            tree,
            src,
            owner_nid,
            owner_nid,
            decl_start,
            target_norm,
            &mut spans,
        );
        spans.sort_unstable();
        spans.dedup();
        return Some(spans.into_iter().map(|(s, e)| (s, e, "lifetime")).collect());
    }

    // 2. Control-flow branches: `if`, `match`, `=>`
    if tok.kind == SyntaxKind::IF_KW
        && tok.parent != u32::MAX
        && tree.nodes[tok.parent as usize].kind == SyntaxKind::IF_EXPR
    {
        // Walk up `else if` chains to the outermost `IF_EXPR`.
        let mut root_if = tok.parent;
        loop {
            let p = tree.nodes[root_if as usize].parent;
            if p != u32::MAX && tree.nodes[p as usize].kind == SyntaxKind::IF_EXPR {
                let (_, else_b) = if_expr_branches(tree, p);
                if else_b == Some(root_if) {
                    root_if = p;
                    continue;
                }
            }
            break;
        }
        let mut spans = Vec::new();
        collect_if_chain_highlights(tree, root_if, &mut spans);
        spans.sort_unstable();
        spans.dedup();
        return Some(spans.into_iter().map(|(s, e)| (s, e, "branch")).collect());
    }
    if tok.kind == SyntaxKind::MATCH_KW
        && tok.parent != u32::MAX
        && tree.nodes[tok.parent as usize].kind == SyntaxKind::MATCH_EXPR
    {
        let mut spans = vec![(tok.byte_start, tok.byte_end)];
        if let Some(arms) = tree.find_child(tok.parent, SyntaxKind::MATCH_ARM_LIST) {
            for arm in tree.child_nodes(arms) {
                if tree.nodes[arm as usize].kind == SyntaxKind::MATCH_ARM
                    && let Some(expr) = match_arm_body_expr(tree, arm)
                {
                    collect_branch_tail_exprs(tree, expr, &mut spans);
                }
            }
        }
        spans.sort_unstable();
        spans.dedup();
        return Some(spans.into_iter().map(|(s, e)| (s, e, "branch")).collect());
    }
    if tok.kind == SyntaxKind::FAT_ARROW
        && tok.parent != u32::MAX
        && tree.nodes[tok.parent as usize].kind == SyntaxKind::MATCH_ARM
    {
        let mut spans = vec![(tok.byte_start, tok.byte_end)];
        if let Some(expr) = match_arm_body_expr(tree, tok.parent) {
            collect_branch_tail_exprs(tree, expr, &mut spans);
        }
        spans.sort_unstable();
        spans.dedup();
        return Some(spans.into_iter().map(|(s, e)| (s, e, "branch")).collect());
    }

    // 3. Exit points (`fn` / `return`) & Yield points (`async`)
    if matches!(tok.kind, SyntaxKind::FN_KW | SyntaxKind::RETURN_KW) {
        let on_fn_kw = tok.kind == SyntaxKind::FN_KW;
        if on_fn_kw
            && (tok.parent == u32::MAX || tree.nodes[tok.parent as usize].kind != SyntaxKind::FN)
        {
            return None;
        }
        let owner = ancs.iter().copied().find(|&a| {
            matches!(
                tree.nodes[a as usize].kind,
                SyntaxKind::FN | SyntaxKind::CLOSURE_EXPR
            ) || is_async_block(tree, a)
        })?;
        let mut spans = Vec::new();
        let owner_kind = tree.nodes[owner as usize].kind;
        if owner_kind == SyntaxKind::FN {
            let body = tree.find_child(owner, SyntaxKind::BLOCK_EXPR)?;
            if let Some(fk) = find_direct_tok(tree, owner, SyntaxKind::FN_KW) {
                let t = tree.tokens[fk as usize];
                spans.push((t.byte_start, t.byte_end));
            }
            collect_fn_exits_recursive(tree, body, owner, on_fn_kw, false, &mut spans);
            if on_fn_kw && tree.find_child(owner, SyntaxKind::RET_TYPE).is_some() {
                collect_branch_tail_exprs(tree, body, &mut spans);
            }
        } else if is_async_block(tree, owner) {
            if let Some(ak) = find_direct_tok(tree, owner, SyntaxKind::ASYNC_KW) {
                let t = tree.tokens[ak as usize];
                spans.push((t.byte_start, t.byte_end));
            }
            collect_fn_exits_recursive(tree, owner, owner, false, false, &mut spans);
        } else {
            // Closure
            collect_fn_exits_recursive(tree, owner, owner, false, false, &mut spans);
        }
        spans.sort_unstable();
        spans.dedup();
        return Some(spans.into_iter().map(|(s, e)| (s, e, "exit")).collect());
    }

    if tok.kind == SyntaxKind::ASYNC_KW && tok.parent != u32::MAX {
        let pk = tree.nodes[tok.parent as usize].kind;
        if pk == SyntaxKind::FN {
            let mut spans = vec![(tok.byte_start, tok.byte_end)];
            if let Some(body) = tree.find_child(tok.parent, SyntaxKind::BLOCK_EXPR) {
                collect_async_yields_recursive(tree, body, tok.parent, false, &mut spans);
            }
            spans.sort_unstable();
            spans.dedup();
            return Some(spans.into_iter().map(|(s, e)| (s, e, "yield")).collect());
        }
        if pk == SyntaxKind::BLOCK_EXPR {
            let mut spans = vec![(tok.byte_start, tok.byte_end)];
            collect_async_yields_recursive(tree, tok.parent, tok.parent, true, &mut spans);
            spans.sort_unstable();
            spans.dedup();
            return Some(spans.into_iter().map(|(s, e)| (s, e, "yield")).collect());
        }
    }

    // 4. Loop / labeled-block `for`/`while`/`loop`/`break`/`continue`
    if matches!(
        tok.kind,
        SyntaxKind::FOR_KW
            | SyntaxKind::WHILE_KW
            | SyntaxKind::LOOP_KW
            | SyntaxKind::BREAK_KW
            | SyntaxKind::CONTINUE_KW
    ) {
        let (target_nid, want_break, want_continue) = match tok.kind {
            SyntaxKind::FOR_KW | SyntaxKind::WHILE_KW | SyntaxKind::LOOP_KW => {
                let pk = (tok.parent != u32::MAX).then(|| tree.nodes[tok.parent as usize].kind);
                if !matches!(
                    pk,
                    Some(SyntaxKind::FOR_EXPR | SyntaxKind::WHILE_EXPR | SyntaxKind::LOOP_EXPR)
                ) {
                    return None;
                }
                (tok.parent, true, true)
            }
            SyntaxKind::BREAK_KW | SyntaxKind::CONTINUE_KW => {
                let is_break = tok.kind == SyntaxKind::BREAK_KW;
                let expr_nid = tok.parent;
                if expr_nid == u32::MAX {
                    return None;
                }
                let lbl_opt = expr_lifetime_label_name(tree, src, expr_nid).map(|(n, _)| n);
                let mut found = None;
                for &a in &ancs {
                    if a == expr_nid {
                        continue;
                    }
                    let k = tree.nodes[a as usize].kind;
                    if matches!(k, SyntaxKind::FN | SyntaxKind::CLOSURE_EXPR)
                        || is_async_block(tree, a)
                    {
                        break;
                    }
                    if let Some(req_lbl) = lbl_opt {
                        if matches!(
                            k,
                            SyntaxKind::LOOP_EXPR
                                | SyntaxKind::WHILE_EXPR
                                | SyntaxKind::FOR_EXPR
                                | SyntaxKind::BLOCK_EXPR
                        ) && node_direct_label_name(tree, src, a)
                            .is_some_and(|(n, _, _)| n == req_lbl)
                        {
                            found = Some(a);
                            break;
                        }
                    } else if matches!(
                        k,
                        SyntaxKind::LOOP_EXPR | SyntaxKind::WHILE_EXPR | SyntaxKind::FOR_EXPR
                    ) {
                        found = Some(a);
                        break;
                    }
                }
                (found?, is_break, !is_break)
            }
            _ => unreachable!(),
        };
        let target_label = node_direct_label_name(tree, src, target_nid).map(|(n, _, _)| n);
        let is_labeled_block = tree.nodes[target_nid as usize].kind == SyntaxKind::BLOCK_EXPR;
        let mut spans = Vec::new();
        if let Some(hdr) = loop_or_block_header_span(tree, src, target_nid) {
            spans.push(hdr);
        }
        collect_loop_jumps_recursive(
            tree,
            src,
            target_nid,
            target_nid,
            target_label,
            is_labeled_block,
            0,
            want_break,
            want_continue,
            &mut spans,
        );
        spans.sort_unstable();
        spans.dedup();
        return Some(spans.into_iter().map(|(s, e)| (s, e, "jump")).collect());
    }

    // 5. Trait `Self` type parameter (`trait Foo where Self { fn f() -> Self; }`, `trait Foo = where Self: ;`)
    if tok.kind == SyntaxKind::SELF_TYPE_KW {
        let enclosing = ancs.iter().copied().find(|&a| {
            matches!(
                tree.nodes[a as usize].kind,
                SyntaxKind::TRAIT | SyntaxKind::IMPL
            )
        })?;
        if tree.nodes[enclosing as usize].kind == SyntaxKind::TRAIT {
            let mut spans = Vec::new();
            collect_trait_self_tokens_recursive(tree, enclosing, enclosing, &mut spans);
            spans.sort_unstable();
            spans.dedup();
            return Some(spans.into_iter().map(|(s, e)| (s, e, "type")).collect());
        }
    }

    // 6. Built-in primitive types (`bool`, `i32`, `u8`, `str`, ...) in `PATH_TYPE`
    if tok.kind == SyntaxKind::IDENT {
        let name = strip_raw_ident(tree.raw_tok_text(src, tid));
        if is_rust_primitive_type(name)
            && ancs.len() >= 4
            && tree.nodes[ancs[0] as usize].kind == SyntaxKind::NAME_REF
            && tree.nodes[ancs[1] as usize].kind == SyntaxKind::PATH_SEGMENT
            && tree.nodes[ancs[2] as usize].kind == SyntaxKind::PATH
            && tree.nodes[ancs[3] as usize].kind == SyntaxKind::PATH_TYPE
            && tree.find_child(ancs[2], SyntaxKind::PATH).is_none()
        {
            let full_tree = SyntaxTree::build_for_range(src, 0, src.len() as u32, usize::MAX);
            let mut spans = Vec::new();
            for (nid_u, node) in full_tree.nodes.iter().enumerate() {
                if node.kind == SyntaxKind::PATH_TYPE
                    && let Some(p) = full_tree.find_child(nid_u as u32, SyntaxKind::PATH)
                    && full_tree.find_child(p, SyntaxKind::PATH).is_none()
                    && let Some(seg) = full_tree.find_child(p, SyntaxKind::PATH_SEGMENT)
                    && let Some(nt) = full_tree.first_ident_tok(seg)
                    && strip_raw_ident(full_tree.raw_tok_text(src, nt)) == name
                {
                    let pt = full_tree.tokens[nt as usize];
                    spans.push((pt.byte_start, pt.byte_end));
                }
            }
            spans.sort_unstable();
            spans.dedup();
            return Some(spans.into_iter().map(|(s, e)| (s, e, "type")).collect());
        }
    }

    // 7. Bare `use self;` (module self-import)
    if tok.kind == SyntaxKind::SELF_KW
        && ancs
            .iter()
            .take(5)
            .any(|&a| tree.nodes[a as usize].kind == SyntaxKind::USE_TREE)
    {
        // Only handle bare `use self;` (not `use self::foo;`).
        let followed_by_colon2 = src
            .get(tok.byte_end as usize..)
            .is_some_and(|rest| rest.trim_start().starts_with("::"));
        if !followed_by_colon2 {
            return Some(vec![(tok.byte_start, tok.byte_end, "import")]);
        }
    }

    None
}

// ============================================================================
// Implicit `format_args!` / `format!` / `println!` Local Capture References
// ============================================================================

fn is_format_macro_name(name: &str) -> bool {
    crate::std_tables::is_std_format_macro(name)
}

fn macro_call_last_ident<'a>(tree: &SyntaxTree, src: &'a str, mc_nid: u32) -> Option<&'a str> {
    let path_nid = tree.find_child(mc_nid, SyntaxKind::PATH)?;
    let seg = tree.find_child(path_nid, SyntaxKind::PATH_SEGMENT)?;
    let nt = tree.first_ident_tok(seg)?;
    Some(strip_raw_ident(tree.raw_tok_text(src, nt)))
}

/// Extract `(ident, abs_byte_start, abs_byte_end)` for every implicit `{ident}` / `{ident:...}`
/// capture inside a Rust string literal token `raw_lit` starting at `lit_byte_start`.
fn parse_format_string_captures(raw_lit: &str, lit_byte_start: u32) -> Vec<(String, u32, u32)> {
    let mut out = Vec::new();
    let (inner, inner_off, is_raw) = if let Some(rest) = raw_lit.strip_prefix('"') {
        let Some(body) = rest.strip_suffix('"') else {
            return out;
        };
        (body, 1usize, false)
    } else if let Some(rest) = raw_lit.strip_prefix('r') {
        let hashes = rest.bytes().take_while(|&b| b == b'#').count();
        let after_hashes = &rest[hashes..];
        let Some(after_open) = after_hashes.strip_prefix('"') else {
            return out;
        };
        let suffix_len = 1 + hashes;
        if after_open.len() < suffix_len {
            return out;
        }
        (
            &after_open[..after_open.len() - suffix_len],
            1 + hashes + 1,
            true,
        )
    } else {
        return out;
    };

    let bytes = inner.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if !is_raw && bytes[i] == b'\\' {
            i = (i + 2).min(bytes.len());
            continue;
        }
        if bytes[i] == b'{' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'{' {
                i += 2;
                continue;
            }
            let open = i + 1;
            let mut close = open;
            while close < bytes.len() && bytes[close] != b'}' {
                if !is_raw && bytes[close] == b'\\' {
                    close = (close + 2).min(bytes.len());
                } else {
                    close += 1;
                }
            }
            if close >= bytes.len() {
                break;
            }
            let inside = &inner[open..close];
            let colon_rel = inside.find(':');
            let (arg_part, spec_off_opt) = match colon_rel {
                Some(c) => (&inside[..c], Some(open + c + 1)),
                None => (inside, None),
            };
            let arg_trimmed = arg_part.trim();
            if !arg_trimmed.is_empty()
                && arg_trimmed
                    .chars()
                    .next()
                    .is_some_and(|c| c == '_' || c.is_alphabetic())
                && arg_trimmed.chars().all(|c| c == '_' || c.is_alphanumeric())
                && arg_trimmed != "_"
            {
                let lead_ws = arg_part.len() - arg_part.trim_start().len();
                let abs_s = lit_byte_start + (inner_off + open + lead_ws) as u32;
                let abs_e = abs_s + arg_trimmed.len() as u32;
                out.push((arg_trimmed.to_owned(), abs_s, abs_e));
            }
            // Also extract dynamic width/precision identifier captures (`{:width$}`, `{:0width$}`,
            // `{:.prec$}`, `{:宽$}`), skipping optional `[fill]align` (`<`, `^`, `>`) and
            // `[+|-][#][0]` format flags using UTF-8-safe character boundaries.
            if let Some(mut spec_start) = spec_off_opt {
                let spec_slice = &inner[spec_start..close];
                let mut sc = spec_slice.char_indices();
                if let Some((_, c0)) = sc.next() {
                    if let Some((i1, c1)) = sc.next()
                        && matches!(c1, '<' | '^' | '>')
                    {
                        spec_start += i1 + c1.len_utf8();
                    } else if matches!(c0, '<' | '^' | '>') {
                        spec_start += c0.len_utf8();
                    }
                }
                // Strip optional `[+|-]`, `#`, and leading `0` (zero-padding flag) before width!
                if matches!(inner.as_bytes().get(spec_start), Some(b'+' | b'-')) {
                    spec_start += 1;
                }
                if inner.as_bytes().get(spec_start) == Some(&b'#') {
                    spec_start += 1;
                }
                if inner.as_bytes().get(spec_start) == Some(&b'0')
                    && inner
                        .get(spec_start + 1..close)
                        .and_then(|s| s.chars().next())
                        .is_some_and(|c| c == '_' || c.is_alphabetic())
                {
                    spec_start += 1;
                }
                let spec_rest = &inner[spec_start..close];
                for (dollar_pos, ch) in spec_rest.char_indices() {
                    if ch != '$' {
                        continue;
                    }
                    let before = &spec_rest[..dollar_pos];
                    let start_in_before = before
                        .char_indices()
                        .rev()
                        .find(|&(_, c)| !(c == '_' || c.is_alphanumeric()))
                        .map_or(0, |(idx, c)| idx + c.len_utf8());
                    let cap = &before[start_in_before..];
                    if !cap.is_empty()
                        && cap
                            .chars()
                            .next()
                            .is_some_and(|c| c == '_' || c.is_alphabetic())
                        && cap != "_"
                    {
                        let abs_s =
                            lit_byte_start + (inner_off + spec_start + start_in_before) as u32;
                        let abs_e = abs_s + cap.len() as u32;
                        out.push((cap.to_owned(), abs_s, abs_e));
                    }
                }
            }
            i = (close + 1).min(bytes.len());
            continue;
        } else if bytes[i] == b'}' && i + 1 < bytes.len() && bytes[i + 1] == b'}' {
            i += 2;
            continue;
        }
        i += 1;
    }
    out
}

/// Collect explicit named format arguments (`ident = expr`) inside a format macro's `TOKEN_TREE`.
fn collect_format_named_args(tree: &SyntaxTree, src: &str, tt_nid: u32) -> FxHashSet<String> {
    let mut named = FxHashSet::default();
    let children = &tree.nodes[tt_nid as usize].children;
    let mut toks: Vec<u32> = Vec::new();
    for &ch in children {
        if let Child::Tok(tid) = ch {
            toks.push(tid);
        }
    }
    let mut depth = 0i32;
    let mut after_comma = false;
    for i in 0..toks.len() {
        let k = tree.tokens[toks[i] as usize].kind;
        match k {
            SyntaxKind::L_PAREN | SyntaxKind::L_BRACK | SyntaxKind::L_CURLY => {
                if i > 0 {
                    depth += 1;
                }
                after_comma = false;
            }
            SyntaxKind::R_PAREN | SyntaxKind::R_BRACK | SyntaxKind::R_CURLY => {
                depth = (depth - 1).max(0);
                after_comma = false;
            }
            SyntaxKind::COMMA if depth == 0 => {
                after_comma = true;
            }
            SyntaxKind::IDENT if depth == 0 && after_comma => {
                if i + 1 < toks.len() && tree.tokens[toks[i + 1] as usize].kind == SyntaxKind::EQ {
                    named.insert(strip_raw_ident(tree.raw_tok_text(src, toks[i])).to_owned());
                }
                after_comma = false;
            }
            _ => {
                after_comma = false;
            }
        }
    }
    named
}

/// Find the nearest local variable binding named `var_name` visible at `ref_offset` inside `tree`
/// by locating its declaration `NAME` token in enclosing blocks/params and resolving via `resolve_local_in_tree`.
fn node_is_inactive_cfg(
    tree: &SyntaxTree,
    src: &str,
    nid: u32,
    cfg_eval: Option<&dyn Fn(&str) -> bool>,
) -> bool {
    let Some(eval) = cfg_eval else {
        return false;
    };
    let (cfgs, _) = extract_node_cfg_exprs(tree, src, nid, cfg_eval);
    cfgs.iter().any(|expr| !eval(expr))
}

fn find_enclosing_local_resolution_by_name(
    tree: &SyntaxTree,
    src: &str,
    scope_node: u32,
    ref_offset: u32,
    var_name: &str,
    cfg_eval: Option<&dyn Fn(&str) -> bool>,
) -> Option<LocalVarResolution> {
    let ancs = tree.ancestors(scope_node);
    for &anc in &ancs {
        let kind = tree.nodes[anc as usize].kind;
        match kind {
            SyntaxKind::BLOCK_EXPR => {
                let stmts = tree.find_child(anc, SyntaxKind::STMT_LIST).unwrap_or(anc);
                let mut best_decl: Option<u32> = None;
                for ch in tree.child_nodes(stmts) {
                    let cn = &tree.nodes[ch as usize];
                    if cn.byte_start >= ref_offset {
                        break;
                    }
                    if cn.kind == SyntaxKind::LET_STMT {
                        if node_is_inactive_cfg(tree, src, ch, cfg_eval) {
                            continue;
                        }
                        if let Some(pat) = tree.child_nodes(ch).find(|&p| {
                            matches!(
                                tree.nodes[p as usize].kind,
                                SyntaxKind::IDENT_PAT
                                    | SyntaxKind::TUPLE_PAT
                                    | SyntaxKind::RECORD_PAT
                                    | SyntaxKind::TUPLE_STRUCT_PAT
                                    | SyntaxKind::SLICE_PAT
                                    | SyntaxKind::REF_PAT
                            )
                        }) && let Some(off) = find_pat_binding_offset(tree, src, pat, var_name)
                        {
                            best_decl = Some(off);
                        }
                    }
                }
                if let Some(off) = best_decl
                    && let Some(res) =
                        resolve_local_in_tree_with_cfg(tree, src, off, None, cfg_eval)
                {
                    return Some(res);
                }
            }
            SyntaxKind::FN | SyntaxKind::CLOSURE_EXPR => {
                if let Some(pl) = tree.find_child(anc, SyntaxKind::PARAM_LIST) {
                    for p in tree.child_nodes(pl) {
                        if tree.nodes[p as usize].kind == SyntaxKind::PARAM
                            && let Some(off) = find_pat_binding_offset(tree, src, p, var_name)
                            && let Some(res) =
                                resolve_local_in_tree_with_cfg(tree, src, off, None, cfg_eval)
                        {
                            return Some(res);
                        }
                    }
                }
                if kind == SyntaxKind::FN {
                    break;
                }
            }
            SyntaxKind::FOR_EXPR | SyntaxKind::MATCH_ARM | SyntaxKind::LET_EXPR => {
                if let Some(off) = find_pat_binding_offset(tree, src, anc, var_name)
                    && off < ref_offset
                    && let Some(res) =
                        resolve_local_in_tree_with_cfg(tree, src, off, None, cfg_eval)
                {
                    return Some(res);
                }
            }
            _ => {}
        }
    }
    None
}

fn find_pat_binding_offset(tree: &SyntaxTree, src: &str, nid: u32, var_name: &str) -> Option<u32> {
    let node = &tree.nodes[nid as usize];
    if node.kind == SyntaxKind::IDENT_PAT
        && let Some(name_nid) = tree.find_child(nid, SyntaxKind::NAME)
        && let Some(tid) = tree.first_ident_tok(name_nid)
        && strip_raw_ident(tree.raw_tok_text(src, tid)) == var_name
    {
        return Some(tree.tokens[tid as usize].byte_start);
    }
    for ch in tree.child_nodes(nid) {
        let ck = tree.nodes[ch as usize].kind;
        // Don't descend into expressions / blocks when searching pattern bindings.
        if matches!(ck, SyntaxKind::BLOCK_EXPR | SyntaxKind::EXPR_STMT) {
            continue;
        }
        if let Some(off) = find_pat_binding_offset(tree, src, ch, var_name) {
            return Some(off);
        }
    }
    None
}

/// If `byte_offset` sits on an implicit `{ident}` / `{ident:...}` capture inside a format macro
/// string literal (`format_args!("hello {a} {a} {}", a)`), resolve the captured local binding.
pub(super) fn resolve_format_arg_local_at_cursor(
    tree: &SyntaxTree,
    src: &str,
    byte_offset: u32,
    cfg_eval: Option<&dyn Fn(&str) -> bool>,
) -> Option<LocalVarResolution> {
    let tid = tree
        .find_token_at(byte_offset)
        .or_else(|| (byte_offset > 0).then(|| tree.find_token_at(byte_offset - 1))?)?;
    let tok = tree.tokens[tid as usize];
    if tok.kind != SyntaxKind::STRING {
        return None;
    }
    let ancs = tree.ancestors(tok.parent);
    let mut tt_nid = None;
    let mut mc_nid = None;
    for &a in &ancs {
        match tree.nodes[a as usize].kind {
            SyntaxKind::TOKEN_TREE if tt_nid.is_none() => tt_nid = Some(a),
            SyntaxKind::MACRO_CALL => {
                mc_nid = Some(a);
                break;
            }
            _ => {}
        }
    }
    let (tt_nid, mc_nid) = (tt_nid?, mc_nid?);
    let mname = macro_call_last_ident(tree, src, mc_nid)?;
    if !is_format_macro_name(mname) {
        return None;
    }
    let raw_lit = tree.raw_tok_text(src, tid);
    let captures = parse_format_string_captures(raw_lit, tok.byte_start);
    let (cap_name, _, _) = captures
        .into_iter()
        .find(|(_, s, e)| byte_offset >= *s && byte_offset <= *e)?;
    let named = collect_format_named_args(tree, src, tt_nid);
    if named.contains(&cap_name) {
        return None;
    }
    let mc_start = tree.nodes[mc_nid as usize].byte_start;
    find_enclosing_local_resolution_by_name(tree, src, mc_nid, mc_start, &cap_name, cfg_eval)
}

/// Collect all implicit `{local}` format-string capture spans inside the enclosing function
/// that resolve cleanly (without shadowing or named-arg override) to `local`.
pub(super) fn collect_format_arg_captures_for_local(
    tree: &SyntaxTree,
    src: &str,
    local: &LocalVarResolution,
    cfg_eval: Option<&dyn Fn(&str) -> bool>,
) -> Vec<(u32, u32)> {
    let Some(decl_tid) = tree.find_token_at(local.decl_start) else {
        return Vec::new();
    };
    let decl_parent = tree.tokens[decl_tid as usize].parent;
    let scope_root = tree
        .ancestors(decl_parent)
        .into_iter()
        .find(|&a| tree.nodes[a as usize].kind == SyntaxKind::FN)
        .or_else(|| {
            tree.ancestors(decl_parent)
                .into_iter()
                .find(|&a| tree.nodes[a as usize].kind == SyntaxKind::BLOCK_EXPR)
        });
    let Some(root) = scope_root else {
        return Vec::new();
    };
    let mut out = Vec::new();
    collect_format_captures_rec(tree, src, root, local, cfg_eval, &mut out);
    out.sort_unstable();
    out.dedup();
    out
}

fn collect_format_captures_rec(
    tree: &SyntaxTree,
    src: &str,
    nid: u32,
    local: &LocalVarResolution,
    cfg_eval: Option<&dyn Fn(&str) -> bool>,
    out: &mut Vec<(u32, u32)>,
) {
    let node = &tree.nodes[nid as usize];
    if node.byte_end <= local.decl_start {
        return;
    }
    if node.kind == SyntaxKind::LET_STMT && node_is_inactive_cfg(tree, src, nid, cfg_eval) {
        return;
    }
    if node.kind == SyntaxKind::MACRO_CALL
        && let Some(mname) = macro_call_last_ident(tree, src, nid)
        && is_format_macro_name(mname)
        && let Some(tt_nid) = tree.find_child(nid, SyntaxKind::TOKEN_TREE)
    {
        let named = collect_format_named_args(tree, src, tt_nid);
        if !named.contains(&local.name) {
            for &ch in &tree.nodes[tt_nid as usize].children {
                if let Child::Tok(tid) = ch
                    && tree.tokens[tid as usize].kind == SyntaxKind::STRING
                {
                    let tok = tree.tokens[tid as usize];
                    let raw_lit = tree.raw_tok_text(src, tid);
                    for (cap_name, cs, ce) in parse_format_string_captures(raw_lit, tok.byte_start)
                    {
                        if cap_name == local.name
                            && find_enclosing_local_resolution_by_name(
                                tree,
                                src,
                                nid,
                                node.byte_start,
                                &local.name,
                                cfg_eval,
                            )
                            .is_some_and(|r| r.decl_start == local.decl_start)
                        {
                            out.push((cs, ce));
                        }
                    }
                }
            }
        }
        return;
    }
    for ch in tree.child_nodes(nid) {
        collect_format_captures_rec(tree, src, ch, local, cfg_eval, out);
    }
}

/// Lex every `Self` (`SELF_TYPE_KW`) token span `(byte_start, byte_len)` directly owned by the
/// `impl` block spanning `impl_start..impl_end` (scanning full fn bodies too, while skipping
/// nested `impl` / `trait` blocks inside the body).
fn collect_direct_impl_self_ty_tokens(
    src: &str,
    impl_start: u32,
    impl_end: u32,
    out: &mut Vec<(u32, u32)>,
) {
    let s = impl_start as usize;
    let e = (impl_end as usize).min(src.len());
    if s >= e || !src.is_char_boundary(s) || !src.is_char_boundary(e) {
        return;
    }
    let slice = &src[s..e];
    let lexed = rsym_parser::LexedStr::new(rsym_parser::Edition::Edition2024, slice);
    let mut brace_depth = 0i32;
    // When we see a nested `impl` or `trait` item inside the impl body (`brace_depth >= 1`),
    // suppress `Self` tokens in its header and until its matching `{ ... }` block closes.
    // Crucially, distinguish `impl Trait` type position (`x: impl Foo`, `-> impl Iterator<Item = Self>`)
    // from nested `impl ... { ... }` items!
    let mut pending_nested_scope = false;
    let mut nested_skip_depth: Option<i32> = None;
    let mut prev_non_trivia = SyntaxKind::EOF;
    for i in 0..lexed.len() {
        let k = lexed.kind(i);
        if k.is_trivia() || k == SyntaxKind::EOF {
            continue;
        }
        match k {
            SyntaxKind::L_CURLY => {
                brace_depth += 1;
                if pending_nested_scope && nested_skip_depth.is_none() {
                    nested_skip_depth = Some(brace_depth);
                    pending_nested_scope = false;
                }
            }
            SyntaxKind::R_CURLY => {
                if nested_skip_depth == Some(brace_depth) {
                    nested_skip_depth = None;
                }
                brace_depth = (brace_depth - 1).max(0);
            }
            SyntaxKind::TRAIT_KW if brace_depth >= 1 => {
                if nested_skip_depth.is_none() {
                    pending_nested_scope = true;
                }
            }
            SyntaxKind::IMPL_KW if brace_depth >= 1 => {
                let is_impl_trait_ty = matches!(
                    prev_non_trivia,
                    SyntaxKind::COLON
                        | SyntaxKind::R_ANGLE
                        | SyntaxKind::L_ANGLE
                        | SyntaxKind::L_PAREN
                        | SyntaxKind::COMMA
                        | SyntaxKind::EQ
                        | SyntaxKind::AMP
                        | SyntaxKind::PLUS
                        | SyntaxKind::L_BRACK
                        | SyntaxKind::PIPE
                        | SyntaxKind::FOR_KW
                        | SyntaxKind::AS_KW
                        | SyntaxKind::MUT_KW
                        | SyntaxKind::TILDE
                        | SyntaxKind::QUESTION
                        | SyntaxKind::STAR
                        | SyntaxKind::LIFETIME_IDENT
                );
                if !is_impl_trait_ty && nested_skip_depth.is_none() {
                    pending_nested_scope = true;
                }
            }
            SyntaxKind::SEMICOLON if pending_nested_scope && nested_skip_depth.is_none() => {
                pending_nested_scope = false;
            }
            SyntaxKind::SELF_TYPE_KW | SyntaxKind::IDENT
                if nested_skip_depth.is_none()
                    && !pending_nested_scope
                    && lexed.text(i) == "Self" =>
            {
                let r = lexed.text_range(i);
                out.push(((s + r.start) as u32, (r.end - r.start) as u32));
            }
            _ => {}
        }
        prev_non_trivia = k;
    }
}

/// If `byte_offset` sits on (or immediately after) a `Self` (`SELF_TYPE_KW`) inside an `impl`
/// block (not a `trait`), return the `impl`'s self-type focus span plus every `Self` token inside
/// that `impl` block (matches rust-analyzer `references::test_self_ty`).
pub fn collect_impl_self_ty_refs_at_cursor(src: &str, byte_offset: u32) -> Option<Vec<(u32, u32)>> {
    let tree = SyntaxTree::build_for_offset(src, byte_offset);
    let mut tid = tree.find_token_at(byte_offset)?;
    if tree.tokens[tid as usize].kind != SyntaxKind::SELF_TYPE_KW
        && byte_offset > 0
        && let Some(prev) = tree.find_token_at(byte_offset - 1)
        && tree.tokens[prev as usize].kind == SyntaxKind::SELF_TYPE_KW
    {
        tid = prev;
    }
    if tree.tokens[tid as usize].kind != SyntaxKind::SELF_TYPE_KW {
        return None;
    }
    let impl_nid = crate::engine::nav::find_enclosing_impl_before_trait(
        &tree,
        tree.tokens[tid as usize].parent,
    )?;
    let impl_node = &tree.nodes[impl_nid as usize];
    let mut spans = Vec::new();
    if let Some(focus) = crate::engine::nav::impl_self_ty_focus_span(&tree, impl_nid) {
        spans.push(focus);
    }
    collect_direct_impl_self_ty_tokens(src, impl_node.byte_start, impl_node.byte_end, &mut spans);
    spans.sort_unstable();
    spans.dedup();
    (!spans.is_empty()).then_some(spans)
}

/// Given an occurrence at `hit_byte_offset` in `src` (for a `struct`/`enum`/`union` target),
/// if that occurrence is the `SelfTy` of an `impl` header, return all `Self` token spans inside
/// that `impl` block (matches rust-analyzer `references::test_self` / `test_self_ty`).
pub fn collect_impl_self_ty_tokens_for_header_hit(
    src: &str,
    hit_byte_offset: u32,
) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    if !src.contains("Self") {
        return out;
    }
    let tree = SyntaxTree::build_for_offset(src, hit_byte_offset);
    let Some(tid) = tree.find_token_at(hit_byte_offset) else {
        return out;
    };
    let Some(impl_nid) = crate::engine::nav::find_enclosing_impl_before_trait(
        &tree,
        tree.tokens[tid as usize].parent,
    ) else {
        return out;
    };
    let impl_node = &tree.nodes[impl_nid as usize];
    if let Some((fs, fl)) = crate::engine::nav::impl_self_ty_focus_span(&tree, impl_nid)
        && hit_byte_offset >= fs
        && hit_byte_offset < fs.saturating_add(fl)
    {
        collect_direct_impl_self_ty_tokens(src, impl_node.byte_start, impl_node.byte_end, &mut out);
        out.sort_unstable();
        out.dedup();
    }
    out
}

/// Batched single-file helper reusing one ephemeral `SyntaxTree` across multiple `SelfTy` header
/// hits in the same file (keeps [`collect_impl_self_ty_tokens_for_header_hit`] intact).
pub fn collect_impl_self_ty_tokens_for_header_hits(
    src: &str,
    hit_byte_offsets: &[u32],
) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    if hit_byte_offsets.is_empty() || !src.contains("Self") {
        return out;
    }
    if hit_byte_offsets.len() == 1 {
        return collect_impl_self_ty_tokens_for_header_hit(src, hit_byte_offsets[0]);
    }
    // Single zero-body skeleton parse over `src` (only impl headers are needed to find enclosing
    // `IMPL` spans, then `collect_direct_impl_self_ty_tokens` lexes each matched impl span once!).
    let tree = SyntaxTree::build_for_range(src, 0, 0, 0);
    let mut seen_impl_spans: FxHashSet<(u32, u32)> = FxHashSet::default();
    for &hit_off in hit_byte_offsets {
        let Some(tid) = tree.find_token_at(hit_off) else {
            continue;
        };
        let Some(impl_nid) = crate::engine::nav::find_enclosing_impl_before_trait(
            &tree,
            tree.tokens[tid as usize].parent,
        ) else {
            continue;
        };
        let impl_node = &tree.nodes[impl_nid as usize];
        let span_key = (impl_node.byte_start, impl_node.byte_end);
        if !seen_impl_spans.insert(span_key) {
            continue;
        }
        if let Some((fs, fl)) = crate::engine::nav::impl_self_ty_focus_span(&tree, impl_nid)
            && hit_off >= fs
            && hit_off < fs.saturating_add(fl)
        {
            collect_direct_impl_self_ty_tokens(
                src,
                impl_node.byte_start,
                impl_node.byte_end,
                &mut out,
            );
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

fn matching_nested_fn_call_token(
    tree: &SyntaxTree,
    src: &str,
    path_node: u32,
    expected_name: &str,
    target_fn_nid: u32,
) -> Option<crate::syntax_tree::SyntaxTok> {
    if tree.find_child(path_node, SyntaxKind::PATH).is_some() {
        return None;
    }
    let seg = tree.find_child(path_node, SyntaxKind::PATH_SEGMENT)?;
    let nt = tree.first_ident_tok(seg)?;
    let tok = tree.tokens[nt as usize];
    if strip_raw_ident(tree.raw_tok_text(src, nt)) != expected_name {
        return None;
    }
    matches!(
        lookup_nested_fn_node_at_cursor(tree, src, tok.byte_start),
        NestedFnNodeLookup::Unique { fn_nid, .. } if fn_nid == target_fn_nid
    )
    .then_some(tok)
}

fn is_standalone_macro_tt_ident(tree: &SyntaxTree, tok_idx: usize) -> bool {
    let prev_nt = (0..tok_idx)
        .rev()
        .find(|&pi| !tree.tokens[pi].kind.is_trivia());
    let next_nt = ((tok_idx + 1)..tree.tokens.len()).find(|&ni| !tree.tokens[ni].kind.is_trivia());
    let preceded_by_member = prev_nt.is_some_and(|pi| {
        matches!(tree.tokens[pi].kind, SyntaxKind::DOT | SyntaxKind::COLON2)
            || (tree.tokens[pi].kind == SyntaxKind::COLON
                && pi > 0
                && tree.tokens[pi - 1].kind == SyntaxKind::COLON
                && tree.tokens[pi - 1].byte_end == tree.tokens[pi].byte_start)
    });
    let followed_by_single_colon = next_nt.is_some_and(|ni| {
        tree.tokens[ni].kind == SyntaxKind::COLON
            && !(ni + 1 < tree.tokens.len()
                && tree.tokens[ni + 1].kind == SyntaxKind::COLON
                && tree.tokens[ni].byte_end == tree.tokens[ni + 1].byte_start)
    });
    !preceded_by_member && !followed_by_single_colon
}

#[allow(clippy::too_many_arguments)]
fn build_local_item_resolved_def_and_owner(
    tree: &SyntaxTree,
    src: &str,
    item_nid: u32,
    nt: crate::syntax_tree::SyntaxTok,
    name: &str,
    kind: &str,
    crate_id: u16,
    crate_name: &str,
    resolved_path: &Path,
    owner_block: u32,
    outermost_fn: u32,
) -> (ResolvedDef, String) {
    let decl_len = nt.byte_end.saturating_sub(nt.byte_start);
    let idx = LineIndex::new(src);
    let (line, col) = idx.line_col(nt.byte_start);
    let (end_line, end_col) = idx.line_col(nt.byte_end);
    let item_node = &tree.nodes[item_nid as usize];
    let raw_sig = src
        .get(
            (item_node.byte_start as usize).min(src.len())
                ..(item_node.byte_end as usize).min(src.len()),
        )
        .unwrap_or("")
        .trim()
        .trim_end_matches(',');
    let signature = raw_sig.split_whitespace().collect::<Vec<_>>().join(" ");
    let nested_def = ResolvedDef {
        crate_name: crate_name.to_owned(),
        crate_id,
        local_def: NESTED_FN_LOCAL_DEF,
        name: name.to_owned(),
        kind: kind.to_owned(),
        visibility: "private".to_owned(),
        signature,
        module_path: "local".to_owned(),
        location: Location {
            file: resolved_path.to_string_lossy().into_owned(),
            line,
            col,
            end_line,
            end_col,
            byte_start: nt.byte_start,
            byte_len: decl_len,
        },
    };
    let owner_ancs = tree.ancestors(owner_block);
    let outer_fn_nid = owner_ancs
        .iter()
        .copied()
        .find(|&a| tree.nodes[a as usize].kind == SyntaxKind::FN)
        .unwrap_or(outermost_fn);
    let owner_name = tree
        .find_child(outer_fn_nid, SyntaxKind::NAME)
        .and_then(|nn| tree.first_ident_tok(nn))
        .map(|itok| strip_raw_ident(tree.raw_tok_text(src, itok)).to_owned())
        .unwrap_or_default();
    (nested_def, owner_name)
}
