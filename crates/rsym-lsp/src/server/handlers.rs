//! LSP request dispatch and feature handlers (navigation, hover, completion, inlays, code actions, runnables).

use super::*;

pub(super) fn handle_request(snap: &QuerySnapshot, req: Request, cancel: &AtomicBool) -> Response {
    let id = req.id.clone();
    let mut line_cache = EphemeralLineCache::with_open_texts(Arc::clone(&snap.open_texts));
    let result = dispatch_request(snap, &req.method, req.params, &mut line_cache, cancel);
    match result {
        Ok(val) => Response::new_ok(id, val),
        Err((code, msg)) => Response::new_err(id, code as i32, msg),
    }
}

pub(super) type RpcResult = Result<Value, (ErrorCode, String)>;

fn load_doc_text_and_index(
    snap: &QuerySnapshot,
    uri: &str,
) -> Option<(PathBuf, PathBuf, Arc<str>, LineIndex)> {
    let path = uri_to_path(uri)?;
    let key = canonical_key(&path);
    let src: Arc<str> = if let Some(buf) = snap.open_texts.get(&key) {
        Arc::clone(buf)
    } else {
        Arc::from(fs::read_to_string(&path).ok()?)
    };
    let line_idx = LineIndex::new(&src);
    Some((path, key, src, line_idx))
}

fn byte_span_to_lsp_cached(
    path: &Path,
    fallback_src: &str,
    start: u32,
    len: u32,
    line_cache: &mut EphemeralLineCache,
) -> Range {
    let end = start.saturating_add(len);
    let key_str = canonical_key(path).to_string_lossy().into_owned();
    if let Some((text, idx)) = line_cache.get_or_load(&key_str) {
        byte_range_to_lsp(text, idx, start, end)
    } else {
        let idx = LineIndex::new(fallback_src);
        byte_range_to_lsp(fallback_src, &idx, start, end)
    }
}

fn positions_to_byte_offsets(src: &str, idx: &LineIndex, positions: &[Position]) -> Vec<u32> {
    positions
        .iter()
        .map(|pos| {
            idx.offset_from_utf16(src, pos.line, pos.character)
                .unwrap_or(0)
        })
        .collect()
}

pub(super) fn dispatch_request(
    snap: &QuerySnapshot,
    method: &str,
    params: Value,
    line_cache: &mut EphemeralLineCache,
    cancel: &AtomicBool,
) -> RpcResult {
    match method {
        "textDocument/definition"
        | "textDocument/declaration"
        | "textDocument/typeDefinition"
        | "textDocument/implementation"
        | "textDocument/references"
        | "textDocument/documentHighlight" => {
            handle_navigation_request(snap, method, params, line_cache, cancel)
        }
        "textDocument/hover" | "textDocument/signatureHelp" => {
            handle_hover_and_sig_help(snap, method, params, line_cache)
        }
        "textDocument/completion"
        | "completionItem/resolve"
        | "textDocument/prepareRename"
        | "textDocument/rename" => {
            handle_completion_and_rename(snap, method, params, line_cache, cancel)
        }
        "textDocument/inlayHint" | "inlayHint/resolve" => {
            handle_inlay_hints(snap, method, params, line_cache, cancel)
        }
        "textDocument/documentSymbol"
        | "workspace/symbol"
        | "textDocument/prepareCallHierarchy"
        | "callHierarchy/incomingCalls"
        | "callHierarchy/outgoingCalls" => {
            handle_symbols_and_call_hierarchy(snap, method, params, line_cache, cancel)
        }
        "textDocument/codeAction" | "codeAction/resolve" => {
            handle_code_action(snap, method, params)
        }
        "textDocument/foldingRange"
        | "textDocument/selectionRange"
        | "textDocument/codeLens"
        | "codeLens/resolve"
        | "experimental/matchingBrace"
        | "experimental/parentModule"
        | "experimental/childModules"
        | "experimental/openCargoToml"
        | "experimental/externalDocs"
        | "experimental/runnables" => {
            handle_editor_and_experimental(snap, method, params, line_cache)
        }
        _ => Err((
            ErrorCode::MethodNotFound,
            format!("method not supported: {method}"),
        )),
    }
}

pub(super) fn format_nav_defs(
    snap: &QuerySnapshot,
    defs: &[rsym_resolve::ResolvedDef],
    path: &Path,
    offset: u32,
    link_support: bool,
    line_cache: &mut EphemeralLineCache,
) -> RpcResult {
    if link_support {
        let origin = origin_token_range(path, offset, line_cache);
        let links: Vec<_> = defs
            .iter()
            .filter_map(|d| def_to_location_link(snap, d, origin, line_cache))
            .collect();
        Ok(serde_json::to_value(links).unwrap_or(Value::Null))
    } else {
        let locs: Vec<_> = defs
            .iter()
            .filter_map(|d| def_to_name_location(snap, d, line_cache))
            .collect();
        Ok(serde_json::to_value(locs).unwrap_or(Value::Null))
    }
}

pub(super) fn lexical_local_nav_response(
    path: &Path,
    src: &str,
    offset: u32,
    link_support: bool,
    line_cache: &mut EphemeralLineCache,
    cancel: &AtomicBool,
) -> RpcResult {
    if cancel.load(Ordering::Relaxed) {
        return Err((ErrorCode::RequestCanceled, "request canceled".to_owned()));
    }
    let analysis = rsym_resolve::analyze_cursor(src, offset);
    let eligible_for_local = analysis.target.is_none()
        || matches!(
            analysis.target,
            Some(rsym_resolve::CursorTarget::Path {
                ref segments,
                is_global: false,
            }) if segments.len() == 1
        );
    if !eligible_for_local {
        return Ok(json!([]));
    }
    let Some(local) = rsym_resolve::resolve_local_variable(src, offset) else {
        return Ok(json!([]));
    };
    if cancel.load(Ordering::Relaxed) {
        return Err((ErrorCode::RequestCanceled, "request canceled".to_owned()));
    }
    let Some(uri) = path_to_uri(path) else {
        return Ok(json!([]));
    };
    let range = byte_span_to_lsp_cached(path, src, local.decl_start, local.decl_len, line_cache);
    if link_support {
        let origin = origin_token_range(path, offset, line_cache);
        let link = LspLocationLink {
            origin_selection_range: origin,
            target_uri: uri,
            target_range: range,
            target_selection_range: range,
        };
        Ok(serde_json::to_value(vec![link]).unwrap_or(Value::Null))
    } else {
        let loc = LspLocation { uri, range };
        Ok(serde_json::to_value(vec![loc]).unwrap_or(Value::Null))
    }
}

pub(super) fn handle_navigation_request(
    snap: &QuerySnapshot,
    method: &str,
    params: Value,
    line_cache: &mut EphemeralLineCache,
    cancel: &AtomicBool,
) -> RpcResult {
    let overlay_opt = Some(snap.dirty_overlay.as_ref());
    match method {
        "textDocument/definition" | "textDocument/declaration" | "textDocument/typeDefinition" => {
            let p: TextDocumentPositionParams = parse_params(params)?;
            let Some((path, src, offset)) =
                resolve_doc_pos(snap, &p.text_document.uri, p.position, line_cache)
            else {
                return Ok(Value::Null);
            };
            let Some(engine) = &snap.engine else {
                // Document-only lexical fallback for provable current-document local bindings
                // when both full and `--no-deps` metadata fail (e.g. broken `Cargo.toml`).
                // Never treat a local variable declaration as `textDocument/typeDefinition`.
                return match method {
                    "textDocument/definition" => lexical_local_nav_response(
                        &path,
                        &src,
                        offset,
                        snap.client_caps.definition_link_support,
                        line_cache,
                        cancel,
                    ),
                    "textDocument/declaration" => lexical_local_nav_response(
                        &path,
                        &src,
                        offset,
                        snap.client_caps.declaration_link_support,
                        line_cache,
                        cancel,
                    ),
                    _ => Ok(Value::Null),
                };
            };
            let (defs_res, link_support) = match method {
                "textDocument/definition" => (
                    engine.goto_def_with_overlay_cache(
                        &path,
                        offset,
                        Some(&src),
                        overlay_opt,
                        line_cache,
                    ),
                    snap.client_caps.definition_link_support,
                ),
                "textDocument/declaration" => (
                    engine.goto_declaration_with_overlay_cache(
                        &path,
                        offset,
                        Some(&src),
                        overlay_opt,
                        line_cache,
                    ),
                    snap.client_caps.declaration_link_support,
                ),
                _ => (
                    engine.goto_type_def_with_overlay_cache(
                        &path,
                        offset,
                        Some(&src),
                        overlay_opt,
                        line_cache,
                    ),
                    snap.client_caps.type_definition_link_support,
                ),
            };
            let defs = match defs_res {
                Ok(defs) => defs,
                Err(_) if method != "textDocument/typeDefinition" => {
                    // File outside the indexed workspace (e.g. excluded member in WorkspaceOnly
                    // mode): still allow provable lexical current-document local navigation.
                    return lexical_local_nav_response(
                        &path,
                        &src,
                        offset,
                        link_support,
                        line_cache,
                        cancel,
                    );
                }
                Err(_) => Vec::new(),
            };
            format_nav_defs(snap, &defs, &path, offset, link_support, line_cache)
        }

        "textDocument/implementation" => {
            let p: TextDocumentPositionParams = parse_params(params)?;
            let Some(engine) = &snap.engine else {
                return Ok(Value::Null);
            };
            let Some((path, src, offset)) =
                resolve_doc_pos(snap, &p.text_document.uri, p.position, line_cache)
            else {
                return Ok(Value::Null);
            };
            let impls = engine
                .goto_impl_with_overlay_cancel_cache(
                    &path,
                    offset,
                    Some(&src),
                    overlay_opt,
                    200,
                    Some(cancel),
                    line_cache,
                )
                .unwrap_or_default();
            if snap.client_caps.implementation_link_support {
                let origin = origin_token_range(&path, offset, line_cache);
                let mut seen_locs: FxHashSet<(String, Position, Position)> = FxHashSet::default();
                let links: Vec<_> = impls
                    .iter()
                    .filter_map(|i| impl_to_location_link(snap, i, origin, line_cache))
                    .filter(|l| {
                        seen_locs.insert((
                            l.target_uri.clone(),
                            l.target_selection_range.start,
                            l.target_selection_range.end,
                        ))
                    })
                    .collect();
                Ok(serde_json::to_value(links).unwrap_or(Value::Null))
            } else {
                let mut seen_locs: FxHashSet<(String, Position, Position)> = FxHashSet::default();
                let locs: Vec<_> = impls
                    .iter()
                    .filter_map(|i| impl_to_name_location(snap, i, line_cache))
                    .filter(|l| seen_locs.insert((l.uri.clone(), l.range.start, l.range.end)))
                    .collect();
                Ok(serde_json::to_value(locs).unwrap_or(Value::Null))
            }
        }

        "textDocument/references" => {
            let p: ReferenceParams = parse_params(params)?;
            let Some(engine) = &snap.engine else {
                return Ok(json!([]));
            };
            let Some((path, src, offset)) =
                resolve_doc_pos(snap, &p.text_document.uri, p.position, line_cache)
            else {
                return Ok(json!([]));
            };
            if let Some(val) = try_impl_self_ty_refs_response(&path, &src, offset) {
                return Ok(val);
            }
            let include_decl = p.context.is_some_and(|c| c.include_declaration);
            let Ok(report) = engine.find_refs_with_overlay_cancel_opts(
                &path,
                offset,
                Some(&src),
                overlay_opt,
                snap.max_references,
                Some(cancel),
                false,
                line_cache,
            ) else {
                return Ok(json!([]));
            };
            Ok(format_refs_response(
                snap,
                &report,
                include_decl,
                line_cache,
            ))
        }

        "textDocument/documentHighlight" => {
            let p: TextDocumentPositionParams = parse_params(params)?;
            let Some(engine) = &snap.engine else {
                return Ok(json!([]));
            };
            let Some((path, src, offset)) =
                resolve_doc_pos(snap, &p.text_document.uri, p.position, line_cache)
            else {
                return Ok(json!([]));
            };
            let hits = engine
                .document_highlights_with_overlay(&path, offset, Some(&src), overlay_opt)
                .unwrap_or_default();
            let path_key = canonical_key(&path).to_string_lossy().into_owned();
            let out: Vec<DocumentHighlight> =
                if let Some((text, line_idx)) = line_cache.get_or_load(&path_key) {
                    hits.into_iter()
                        .map(|h| DocumentHighlight {
                            range: byte_range_to_lsp(
                                text,
                                line_idx,
                                h.byte_start,
                                h.byte_start.saturating_add(h.byte_len),
                            ),
                            kind: h.kind as u8,
                        })
                        .collect()
                } else {
                    Vec::new()
                };
            Ok(serde_json::to_value(out).unwrap_or_else(|_| json!([])))
        }

        _ => unreachable!(),
    }
}

pub(super) fn handle_hover_and_sig_help(
    snap: &QuerySnapshot,
    method: &str,
    params: Value,
    line_cache: &mut EphemeralLineCache,
) -> RpcResult {
    let overlay_opt = Some(snap.dirty_overlay.as_ref());
    match method {
        "textDocument/hover" => {
            let p: HoverParams = parse_params(params)?;
            let Some(engine) = &snap.engine else {
                return Ok(Value::Null);
            };
            let (path, info) = match p.position {
                HoverPosition::Position(pos) => {
                    let Some((path, src, offset)) =
                        resolve_doc_pos(snap, &p.text_document.uri, pos, line_cache)
                    else {
                        return Ok(Value::Null);
                    };
                    let Ok(Some(info)) = engine.hover_with_overlay_cache(
                        &path,
                        offset,
                        Some(&src),
                        overlay_opt,
                        line_cache,
                    ) else {
                        return Ok(Value::Null);
                    };
                    (path, info)
                }
                HoverPosition::Range(r) => {
                    let Some((path, src, start_off)) =
                        resolve_doc_pos(snap, &p.text_document.uri, r.start, line_cache)
                    else {
                        return Ok(Value::Null);
                    };
                    let key_str = canonical_key(&path).to_string_lossy().into_owned();
                    let end_off = line_cache
                        .get_or_load(&key_str)
                        .and_then(|(t, idx)| idx.offset_from_utf16(t, r.end.line, r.end.character))
                        .unwrap_or(start_off);
                    let Ok(Some(info)) = engine.hover_range_with_overlay_cache(
                        &path,
                        start_off,
                        end_off,
                        Some(&src),
                        overlay_opt,
                        line_cache,
                    ) else {
                        return Ok(Value::Null);
                    };
                    (path, info)
                }
            };
            if is_stale_disk_def(snap, &info.def) {
                return Ok(Value::Null);
            }
            let use_markdown = snap.client_caps.hover_markdown;
            let mut body = String::new();
            if info.def.kind == "local" {
                if use_markdown {
                    body.push_str("```rust\n");
                    body.push_str(&info.def.signature);
                    body.push_str("\n```");
                } else {
                    body.push_str(&info.def.signature);
                }
            } else if info.def.kind == "primitive" {
                if use_markdown {
                    body.push_str("```rust\n");
                    body.push_str(&info.def.signature);
                    body.push_str("\n```");
                    if let Some(doc) = &info.doc {
                        body.push_str("\n\n---\n\n");
                        body.push_str(&format_hover_doc_markdown(doc));
                    }
                } else {
                    body.push_str(&info.def.signature);
                    if let Some(doc) = &info.doc {
                        body.push_str("\n\n");
                        body.push_str(doc);
                    }
                }
            } else {
                let display_path =
                    if info.def.module_path == "crate" || info.def.module_path.is_empty() {
                        info.def.crate_name.clone()
                    } else if let Some(rest) = info.def.module_path.strip_prefix("crate::") {
                        format!("{}::{rest}", info.def.crate_name)
                    } else {
                        format!("{}::{}", info.def.crate_name, info.def.module_path)
                    };
                if use_markdown {
                    body.push_str(&format!("`{display_path}`"));
                    if let Some(container) = &info.container {
                        body.push_str(&format!(" — `{container}`"));
                    }
                    body.push_str("\n\n```rust\n");
                    if !info.def.signature.is_empty() {
                        body.push_str(&info.def.signature);
                    } else {
                        body.push_str(&format!("{} {}", info.def.kind, info.def.name));
                    }
                    if let Some(inst) = &info.instantiated_type {
                        body.push_str(&format!("\n// instantiated: {inst}"));
                    }
                    body.push_str("\n```");
                    if let Some(doc) = &info.doc {
                        body.push_str("\n\n---\n\n");
                        body.push_str(&format_hover_doc_markdown(doc));
                    }
                } else {
                    body.push_str(&display_path);
                    if let Some(container) = &info.container {
                        body.push_str(&format!(" - {container}"));
                    }
                    body.push_str("\n\n");
                    if !info.def.signature.is_empty() {
                        body.push_str(&info.def.signature);
                    } else {
                        body.push_str(&format!("{} {}", info.def.kind, info.def.name));
                    }
                    if let Some(inst) = &info.instantiated_type {
                        body.push_str(&format!("\n// instantiated: {inst}"));
                    }
                    if let Some(doc) = &info.doc {
                        body.push_str("\n\n");
                        body.push_str(doc);
                    }
                }
            }
            let range = info.span.and_then(|(bs, be)| {
                let key_str = canonical_key(&path).to_string_lossy().into_owned();
                let (text, idx) = line_cache.get_or_load(&key_str)?;
                Some(byte_range_to_lsp(text, idx, bs, be))
            });
            let hover = Hover {
                contents: MarkupContent {
                    kind: if use_markdown {
                        "markdown"
                    } else {
                        "plaintext"
                    },
                    value: body,
                },
                range,
            };
            Ok(serde_json::to_value(hover).unwrap_or(Value::Null))
        }

        "textDocument/signatureHelp" => {
            let p: TextDocumentPositionParams = parse_params(params)?;
            let Some(engine) = &snap.engine else {
                return Ok(Value::Null);
            };
            let Some((path, src, offset)) =
                resolve_doc_pos(snap, &p.text_document.uri, p.position, line_cache)
            else {
                return Ok(Value::Null);
            };
            let Ok(Some(info)) = engine.signature_help_with_overlay_cache(
                &path,
                offset,
                Some(&src),
                overlay_opt,
                line_cache,
            ) else {
                return Ok(Value::Null);
            };
            Ok(serde_json::to_value(signature_help_to_lsp_with_caps(
                info,
                snap.client_caps.signature_label_offsets,
                snap.client_caps.signature_doc_markdown,
            ))
            .unwrap_or(Value::Null))
        }

        _ => unreachable!(),
    }
}

/// Normalize rustdoc markdown for LSP hover rendering (matching rust-analyzer):
/// - Rewrite rustdoc shortcut intra-doc links `` [`Name`] `` (not followed by `(` or `[`)
///   into standard markdown links `` [`Name`](rustdoc://Name) ``.
/// - Normalize leading `- ` unordered list bullets to `* `.
pub(super) fn format_hover_doc_markdown(doc: &str) -> String {
    let mut out = String::with_capacity(doc.len() + 32);
    let mut in_code_fence = false;
    for (li, raw_line) in doc.lines().enumerate() {
        if li > 0 {
            out.push('\n');
        }
        let trimmed = raw_line.trim_start();
        if trimmed.starts_with("```") {
            in_code_fence = !in_code_fence;
            out.push_str(raw_line);
            continue;
        }
        if in_code_fence {
            out.push_str(raw_line);
            continue;
        }
        let line = if let Some(rest) = trimmed.strip_prefix("- ") {
            let indent = &raw_line[..raw_line.len() - trimmed.len()];
            format!("{indent}* {rest}")
        } else {
            raw_line.to_owned()
        };
        // Rewrite rustdoc shortcut intra-doc links `` [`Foo`] `` / `` [`Foo<T>`] `` -> `` [`Foo`](rustdoc://Foo) ``.
        let bytes = line.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            if bytes[i] == b'['
                && bytes.get(i + 1) == Some(&b'`')
                && let Some(rel_end) = line[i + 2..].find("`]")
            {
                let close_brack = i + 2 + rel_end + 1;
                let after = bytes.get(close_brack + 1).copied();
                if !matches!(after, Some(b'(' | b'[')) {
                    let target = &line[i + 2..i + 2 + rel_end];
                    let clean_url: String = target.chars().filter(|c| !c.is_whitespace()).collect();
                    out.push_str(&line[i..=close_brack]);
                    out.push_str("(rustdoc://");
                    out.push_str(&clean_url);
                    out.push(')');
                    i = close_brack + 1;
                    continue;
                }
            }
            let ch = line[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

pub(super) fn handle_completion_and_rename(
    snap: &QuerySnapshot,
    method: &str,
    params: Value,
    line_cache: &mut EphemeralLineCache,
    cancel: &AtomicBool,
) -> RpcResult {
    let overlay_opt = Some(snap.dirty_overlay.as_ref());
    match method {
        "textDocument/completion" => {
            let p: TextDocumentPositionParams = parse_params(params)?;
            let Some(engine) = &snap.engine else {
                return Ok(json!({ "isIncomplete": false, "items": [] }));
            };
            let Some((path, src, offset)) =
                resolve_doc_pos(snap, &p.text_document.uri, p.position, line_cache)
            else {
                return Ok(json!({ "isIncomplete": false, "items": [] }));
            };
            let mut res = engine
                .complete_with_overlay_cancel(
                    &path,
                    offset,
                    Some(&src),
                    overlay_opt,
                    50,
                    Some(cancel),
                )
                .unwrap_or_default();
            if !snap.stale_disk_files.is_empty() || !snap.stale_crate_dirs.is_empty() {
                res.items
                    .retain(|it| !is_stale_disk_completion_item(snap, engine, it));
            }
            let doc_ver = snap
                .doc_versions
                .get(&canonical_key(&path))
                .copied()
                .unwrap_or(0);
            let (_, cur_b, ident_end) = rsym_resolve::ident_span_at(&src, offset);
            let need_line_idx =
                ident_end > cur_b || res.items.iter().any(|it| it.text_edit.is_some());
            let mut owned_line_idx = need_line_idx.then(|| LineIndex::new(&src));
            let mut list = completion_result_to_lsp(
                res,
                snap.world_gen,
                snap.overlay_gen,
                doc_ver,
                &p.text_document.uri,
                offset,
                snap.client_caps.completion_snippet_support,
                snap.client_caps.completion_label_details_support,
                snap.client_caps.completion_insert_replace_support,
                owned_line_idx.as_ref().map(|idx| (src.as_ref(), idx)),
            );
            // For clients that do NOT advertise `completionItem.resolveSupport` for
            // `additionalTextEdits`, compute safe eager auto-import up front for a small bounded
            // set of top candidates so minimal clients still receive working auto-imports.
            if !snap.client_caps.completion_resolve_additional_edits {
                const MAX_EAGER_AUTO_IMPORTS: usize = 8;
                let mut eager_computed = 0usize;
                for it in &mut list.items {
                    if eager_computed >= MAX_EAGER_AUTO_IMPORTS || cancel.load(Ordering::Relaxed) {
                        break;
                    }
                    let Some(ref mut data) = it.data else {
                        continue;
                    };
                    if !data.needs_import {
                        continue;
                    }
                    eager_computed += 1;
                    let gid = GlobalDefId {
                        crate_id: data.crate_id,
                        local_def: data.local_def,
                    };
                    let ename = data
                        .expected_name
                        .as_deref()
                        .unwrap_or_else(|| canonical_completion_expected_name(&it.label));
                    if let Some(edit) = engine.compute_auto_import_edit_at(
                        &path,
                        gid,
                        ename,
                        offset,
                        Some(&src),
                        overlay_opt,
                    ) {
                        if let Some(qpath) = edit.qualified_path {
                            if it.text_edit.is_none() {
                                let idx =
                                    owned_line_idx.get_or_insert_with(|| LineIndex::new(&src));
                                let (start_b, cur_b, end_b) =
                                    rsym_resolve::ident_span_at(&src, offset);
                                let (sl, sc) = idx.utf16_line_col(&src, start_b);
                                let (cl, cc) = idx.utf16_line_col(&src, cur_b);
                                let (el, ec) = idx.utf16_line_col(&src, end_b);
                                let qpath_insert = rsym_resolve::format_qualified_path_insert(
                                    &src, start_b, &qpath,
                                );
                                let (new_text, keep_snippet_fmt) = match it.insert_text.as_deref() {
                                    Some(ins) if ins.starts_with(ename) => {
                                        (format!("{qpath_insert}{}", &ins[ename.len()..]), true)
                                    }
                                    _ => (qpath_insert, false),
                                };
                                it.insert_text = None;
                                if !keep_snippet_fmt {
                                    it.insert_text_format = None;
                                }
                                if it.filter_text.is_none() {
                                    it.filter_text = Some(it.label.clone());
                                }
                                it.text_edit =
                                    Some(if snap.client_caps.completion_insert_replace_support {
                                        CompletionItemTextEdit::InsertReplace(InsertReplaceEdit {
                                            new_text,
                                            insert: Range {
                                                start: Position {
                                                    line: sl,
                                                    character: sc,
                                                },
                                                end: Position {
                                                    line: cl,
                                                    character: cc,
                                                },
                                            },
                                            replace: Range {
                                                start: Position {
                                                    line: sl,
                                                    character: sc,
                                                },
                                                end: Position {
                                                    line: el,
                                                    character: ec,
                                                },
                                            },
                                        })
                                    } else {
                                        CompletionItemTextEdit::Edit(TextEdit {
                                            range: Range {
                                                start: Position {
                                                    line: sl,
                                                    character: sc,
                                                },
                                                end: Position {
                                                    line: el,
                                                    character: ec,
                                                },
                                            },
                                            new_text,
                                        })
                                    });
                            }
                            data.needs_import = false;
                            data.byte_offset = None;
                        } else {
                            let end_line = edit.replace_end_line.unwrap_or(edit.insert_line);
                            let end_col = edit.replace_end_col.unwrap_or(edit.insert_col);
                            it.additional_text_edits = Some(vec![TextEdit {
                                range: Range {
                                    start: Position {
                                        line: edit.insert_line,
                                        character: edit.insert_col,
                                    },
                                    end: Position {
                                        line: end_line,
                                        character: end_col,
                                    },
                                },
                                new_text: edit.new_text,
                            }]);
                            data.needs_import = false;
                            data.byte_offset = None;
                        }
                    }
                }
            }
            Ok(serde_json::to_value(list)
                .unwrap_or_else(|_| json!({ "isIncomplete": false, "items": [] })))
        }

        "completionItem/resolve" => {
            let mut item = params;
            if let Some(engine) = &snap.engine
                && let Some(data) = item.get("data")
                && data.get("worldGen").and_then(Value::as_u64) == Some(snap.world_gen)
                && let (Some(crate_id), Some(local_def)) = (
                    data.get("crateId").and_then(Value::as_u64),
                    data.get("localDef").and_then(Value::as_u64),
                )
            {
                let gid = GlobalDefId {
                    crate_id: crate_id as u16,
                    local_def: local_def as u32,
                };
                let overlay_ok = !is_overlay_def(gid.local_def)
                    || data.get("overlayGen").and_then(Value::as_u64) == Some(snap.overlay_gen);
                let source_doc_ok = match (
                    data.get("sourceUri").and_then(Value::as_str),
                    data.get("docVersion").and_then(Value::as_u64),
                ) {
                    (Some(src_uri), Some(item_doc_ver)) => {
                        let cur_doc_ver = uri_to_path(src_uri)
                            .and_then(|p| snap.doc_versions.get(&canonical_key(&p)).copied())
                            .unwrap_or(0);
                        item_doc_ver == cur_doc_ver
                    }
                    _ => true,
                };
                let expected_name =
                    data.get("expectedName")
                        .and_then(Value::as_str)
                        .or_else(|| {
                            item.get("label")
                                .and_then(Value::as_str)
                                .map(canonical_completion_expected_name)
                        });
                let expected_kind = data.get("expectedKind").and_then(Value::as_str);
                let needs_import = data
                    .get("needsImport")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let byte_offset = data
                    .get("byteOffset")
                    .and_then(Value::as_u64)
                    .map(|v| v as u32)
                    .unwrap_or(0);
                let source_uri = data
                    .get("sourceUri")
                    .and_then(Value::as_str)
                    .map(str::to_owned);
                let exp_name_owned = expected_name.map(str::to_owned);
                if overlay_ok
                    && source_doc_ok
                    && let Some(info) = engine.resolve_completion_item_checked(
                        gid,
                        expected_name,
                        expected_kind,
                        overlay_opt,
                    )
                    && let Some(obj) = item.as_object_mut()
                {
                    if let Some(ref detail) = info.detail {
                        obj.insert("detail".to_owned(), Value::String(detail.clone()));
                    }
                    let use_markdown = snap.client_caps.completion_doc_markdown;
                    let mut doc_body = String::new();
                    if let Some(ref c) = info.container {
                        if use_markdown {
                            doc_body.push_str(&format!("`{c}`\n\n"));
                        } else {
                            doc_body.push_str(&format!("{c}\n\n"));
                        }
                    }
                    if let Some(ref sig) = info.detail {
                        if use_markdown {
                            doc_body.push_str(&format!("```rust\n{sig}\n```"));
                        } else {
                            doc_body.push_str(sig);
                        }
                    }
                    if let Some(ref doc) = info.doc {
                        if !doc_body.is_empty() {
                            if use_markdown {
                                doc_body.push_str("\n\n---\n\n");
                            } else {
                                doc_body.push_str("\n\n");
                            }
                        }
                        doc_body.push_str(doc);
                    }
                    if !doc_body.is_empty() {
                        obj.insert(
                            "documentation".to_owned(),
                            json!({
                                "kind": if use_markdown { "markdown" } else { "plaintext" },
                                "value": doc_body
                            }),
                        );
                    }
                    if needs_import
                        && let (Some(src_uri), Some(ename)) =
                            (source_uri.as_deref(), exp_name_owned.as_deref())
                        && let Some(src_path) = uri_to_path(src_uri)
                    {
                        let src_text = snap.open_texts.get(&canonical_key(&src_path));
                        if let Some(edit) = engine.compute_auto_import_edit_at(
                            &src_path,
                            gid,
                            ename,
                            byte_offset,
                            src_text.map(|s| s.as_ref()),
                            overlay_opt,
                        ) {
                            if let Some(qpath) = edit.qualified_path {
                                if obj.get("textEdit").is_none() {
                                    let owned_disk;
                                    let src_str: Option<&str> = match src_text {
                                        Some(s) => Some(s.as_ref()),
                                        None => {
                                            owned_disk = std::fs::read_to_string(&src_path).ok();
                                            owned_disk.as_deref()
                                        }
                                    };
                                    if let Some(s) = src_str {
                                        let (start_b, cur_b, end_b) =
                                            rsym_resolve::ident_span_at(s, byte_offset);
                                        let idx = LineIndex::new(s);
                                        let (sl, sc) = idx.utf16_line_col(s, start_b);
                                        let (cl, cc) = idx.utf16_line_col(s, cur_b);
                                        let (el, ec) = idx.utf16_line_col(s, end_b);
                                        let qpath_insert =
                                            rsym_resolve::format_qualified_path_insert(
                                                s, start_b, &qpath,
                                            );
                                        let new_text =
                                            match obj.get("insertText").and_then(Value::as_str) {
                                                Some(ins) if ins.starts_with(ename) => {
                                                    format!("{qpath_insert}{}", &ins[ename.len()..])
                                                }
                                                _ => qpath_insert,
                                            };
                                        if snap.client_caps.completion_insert_replace_support {
                                            obj.insert(
                                                "textEdit".to_owned(),
                                                json!({
                                                    "newText": new_text,
                                                    "insert": {
                                                        "start": { "line": sl, "character": sc },
                                                        "end": { "line": cl, "character": cc }
                                                    },
                                                    "replace": {
                                                        "start": { "line": sl, "character": sc },
                                                        "end": { "line": el, "character": ec }
                                                    }
                                                }),
                                            );
                                        } else {
                                            obj.insert(
                                                "textEdit".to_owned(),
                                                json!({
                                                    "range": {
                                                        "start": { "line": sl, "character": sc },
                                                        "end": { "line": el, "character": ec }
                                                    },
                                                    "newText": new_text
                                                }),
                                            );
                                        }
                                    }
                                }
                            } else {
                                let end_line = edit.replace_end_line.unwrap_or(edit.insert_line);
                                let end_col = edit.replace_end_col.unwrap_or(edit.insert_col);
                                obj.insert(
                                    "additionalTextEdits".to_owned(),
                                    json!([{
                                        "range": {
                                            "start": { "line": edit.insert_line, "character": edit.insert_col },
                                            "end": { "line": end_line, "character": end_col }
                                        },
                                        "newText": edit.new_text
                                    }]),
                                );
                            }
                        }
                    }
                }
            }
            Ok(item)
        }

        "textDocument/prepareRename" => {
            let p: TextDocumentPositionParams = parse_params(params)?;
            let Some((path, src, offset)) =
                resolve_doc_pos(snap, &p.text_document.uri, p.position, line_cache)
            else {
                return Ok(Value::Null);
            };
            let prep = if let Some(engine) = &snap.engine {
                engine
                    .prepare_workspace_rename_with_overlay(&path, offset, Some(&src), overlay_opt)
                    .ok()
                    .flatten()
            } else {
                prepare_local_rename_in_source(&src, offset)
            };
            let Some(prep) = prep else {
                return Ok(Value::Null);
            };
            let range =
                byte_span_to_lsp_cached(&path, &src, prep.byte_start, prep.byte_len, line_cache);
            Ok(serde_json::to_value(PrepareRenameResult {
                range,
                placeholder: prep.placeholder,
            })
            .unwrap_or(Value::Null))
        }

        "textDocument/rename" => {
            let p: RenameParams = parse_params(params)?;
            if !is_valid_rust_local_ident(&p.new_name) {
                return Err((
                    ErrorCode::InvalidParams,
                    format!("invalid Rust identifier for rename: `{}`", p.new_name),
                ));
            }
            let Some((path, src, offset)) =
                resolve_doc_pos(snap, &p.text_document.uri, p.position, line_cache)
            else {
                return Ok(Value::Null);
            };
            let canon_cursor = canonical_key(&path);
            if snap.other_roots_dirty_files.contains(&canon_cursor) {
                return Err((
                    ErrorCode::InvalidRequest,
                    format!(
                        "cannot rename in file with unsaved edits in another workspace: {}",
                        path.display()
                    ),
                ));
            }
            let outcome = if let Some(engine) = &snap.engine {
                engine
                    .workspace_rename_checked_with_overlay(
                        &path,
                        offset,
                        &p.new_name,
                        Some(&src),
                        overlay_opt,
                        Some(cancel),
                    )
                    .unwrap_or(WorkspaceRenameOutcome::NotRenameable)
            } else {
                match local_rename_checked_in_source(&src, offset, &p.new_name) {
                    LocalRenameOutcome::Edits(edits) => WorkspaceRenameOutcome::Edits(
                        edits
                            .into_iter()
                            .map(|e| WorkspaceRenameEdit {
                                file: canon_cursor.clone(),
                                byte_start: e.byte_start,
                                byte_len: e.byte_len,
                                new_text: e.new_text,
                            })
                            .collect(),
                    ),
                    LocalRenameOutcome::BindingConflict(reason) => {
                        WorkspaceRenameOutcome::Refused(reason)
                    }
                    LocalRenameOutcome::InvalidIdent => WorkspaceRenameOutcome::Refused(format!(
                        "invalid Rust identifier for rename: `{}`",
                        p.new_name
                    )),
                    LocalRenameOutcome::NotLocal => WorkspaceRenameOutcome::NotRenameable,
                }
            };
            let raw_edits = match outcome {
                WorkspaceRenameOutcome::Edits(edits) => edits,
                WorkspaceRenameOutcome::Refused(reason) => {
                    return Err((ErrorCode::InvalidParams, reason));
                }
                WorkspaceRenameOutcome::NotRenameable => return Ok(Value::Null),
            };
            // Group edits by canonical file path preserving deterministic order.
            let mut by_file: Vec<(PathBuf, Vec<WorkspaceRenameEdit>)> = Vec::new();
            for edit in raw_edits {
                if let Some((_, list)) = by_file.last_mut().filter(|(f, _)| *f == edit.file) {
                    list.push(edit);
                } else if let Some((_, list)) = by_file.iter_mut().find(|(f, _)| *f == edit.file) {
                    list.push(edit);
                } else {
                    by_file.push((edit.file.clone(), vec![edit]));
                }
            }
            let mut changes: std::collections::HashMap<String, Vec<TextEdit>> =
                std::collections::HashMap::with_capacity(by_file.len());
            let mut doc_changes: Vec<TextDocumentEdit> =
                if snap.client_caps.document_changes_support {
                    Vec::with_capacity(by_file.len())
                } else {
                    Vec::new()
                };
            let canon_ws = canonical_key(&snap.ws_root);
            for (file_path, file_edits) in by_file {
                let is_cursor_file = file_path == canon_cursor;
                if snap.other_roots_dirty_files.contains(&file_path) {
                    return Err((
                        ErrorCode::InvalidRequest,
                        format!(
                            "cannot rename across workspace boundary into unsaved file: {}",
                            file_path.display()
                        ),
                    ));
                }
                let uri = if is_cursor_file {
                    p.text_document.uri.clone()
                } else {
                    let client_path = file_path
                        .strip_prefix(&canon_ws)
                        .map(|rel| snap.ws_root.join(rel))
                        .unwrap_or_else(|_| file_path.clone());
                    let Some(u) = path_to_uri(&client_path) else {
                        return Err((
                            ErrorCode::InternalError,
                            format!("failed to build URI for {}", client_path.display()),
                        ));
                    };
                    u
                };
                let key_str = file_path.to_string_lossy().into_owned();
                let lsp_edits: Vec<TextEdit> =
                    if let Some((text, line_idx)) = line_cache.get_or_load(&key_str) {
                        file_edits
                            .into_iter()
                            .map(|e| TextEdit {
                                range: byte_range_to_lsp(
                                    text,
                                    line_idx,
                                    e.byte_start,
                                    e.byte_start.saturating_add(e.byte_len),
                                ),
                                new_text: e.new_text,
                            })
                            .collect()
                    } else if is_cursor_file {
                        let idx = LineIndex::new(&src);
                        file_edits
                            .into_iter()
                            .map(|e| TextEdit {
                                range: byte_range_to_lsp(
                                    &src,
                                    &idx,
                                    e.byte_start,
                                    e.byte_start.saturating_add(e.byte_len),
                                ),
                                new_text: e.new_text,
                            })
                            .collect()
                    } else {
                        return Err((
                            ErrorCode::InternalError,
                            format!(
                                "failed to load file for rename edit: {}",
                                file_path.display()
                            ),
                        ));
                    };
                if snap.client_caps.document_changes_support {
                    doc_changes.push(TextDocumentEdit {
                        text_document: OptionalVersionedTextDocumentIdentifier {
                            uri,
                            version: snap.client_versions.get(&file_path).copied(),
                        },
                        edits: lsp_edits,
                    });
                } else {
                    changes.insert(uri, lsp_edits);
                }
            }
            let ws_edit = if snap.client_caps.document_changes_support {
                WorkspaceEdit {
                    changes: std::collections::HashMap::new(),
                    document_changes: Some(doc_changes),
                }
            } else {
                WorkspaceEdit {
                    changes,
                    document_changes: None,
                }
            };
            Ok(serde_json::to_value(ws_edit).unwrap_or(Value::Null))
        }

        _ => unreachable!(),
    }
}

pub(super) fn handle_inlay_hints(
    snap: &QuerySnapshot,
    method: &str,
    params: Value,
    line_cache: &mut EphemeralLineCache,
    cancel: &AtomicBool,
) -> RpcResult {
    let overlay_opt = Some(snap.dirty_overlay.as_ref());
    match method {
        "textDocument/inlayHint" => {
            if !snap.inlay_hints_enabled {
                return Ok(json!([]));
            }
            let p: InlayHintParams = parse_params(params)?;
            let Some(engine) = &snap.engine else {
                return Ok(json!([]));
            };
            let Some((path, key, src, line_idx)) =
                load_doc_text_and_index(snap, &p.text_document.uri)
            else {
                return Ok(json!([]));
            };
            let doc_ver = snap.doc_versions.get(&key).copied().unwrap_or(0);
            let start_byte = line_idx
                .offset_from_utf16(&src, p.range.start.line, p.range.start.character)
                .unwrap_or(0);
            let end_byte = line_idx
                .offset_from_utf16(&src, p.range.end.line, p.range.end.character)
                .unwrap_or(src.len() as u32);
            let raw_hints = engine
                .inlay_hints_with_options(
                    &path,
                    start_byte,
                    end_byte,
                    Some(&src),
                    overlay_opt,
                    snap.inlay_parameter_names,
                    Some(cancel),
                )
                .unwrap_or_default();
            let emit_resolve_data = snap.client_caps.inlay_hint_resolve_location;
            let hints: Vec<InlayHint> = raw_hints
                .into_iter()
                .map(|h| {
                    let (line, character) = line_idx.utf16_line_col(&src, h.byte_offset);
                    let is_param = h.kind == "parameter";
                    let data = if !emit_resolve_data {
                        None
                    } else if let Some(gid) = h.target_def {
                        if is_overlay_def(gid.local_def) {
                            let (target_uri, target_doc_ver, target_name, target_def_idx) = snap
                                .dirty_overlay
                                .get_def(gid)
                                .map(|(of, odef)| {
                                    let tkey = canonical_key(&of.path);
                                    let tver = snap.doc_versions.get(&tkey).copied().unwrap_or(0);
                                    (
                                        path_to_uri(&of.path),
                                        tver,
                                        Some(odef.name.clone()),
                                        Some(odef.idx),
                                    )
                                })
                                .unwrap_or((None, 0, None, None));
                            Some(json!({
                                "worldGen": snap.world_gen,
                                "sourceUri": p.text_document.uri,
                                "docVersion": doc_ver,
                                "crateId": gid.crate_id,
                                "localDef": gid.local_def,
                                "targetUri": target_uri,
                                "targetDocVersion": target_doc_ver,
                                "targetName": target_name,
                                "targetDefIdx": target_def_idx,
                                "kind": h.kind,
                                "paramName": h.target_param,
                                "resolveLoc": true,
                            }))
                        } else {
                            Some(json!({
                                "worldGen": snap.world_gen,
                                "sourceUri": p.text_document.uri,
                                "docVersion": doc_ver,
                                "crateId": gid.crate_id,
                                "localDef": gid.local_def,
                                "kind": h.kind,
                                "paramName": h.target_param,
                                "resolveLoc": true,
                            }))
                        }
                    } else if let Some(type_path) = h.target_type_head {
                        Some(json!({
                            "worldGen": snap.world_gen,
                            "sourceUri": p.text_document.uri,
                            "docVersion": doc_ver,
                            "uri": p.text_document.uri,
                            "byteOffset": h.byte_offset,
                            "typePath": type_path,
                            "kind": h.kind,
                            "resolveLoc": true,
                        }))
                    } else {
                        None
                    };
                    InlayHint {
                        position: Position { line, character },
                        label: InlayHintLabel::Text(h.label),
                        kind: if is_param { 2 } else { 1 }, // 1 = Type, 2 = Parameter
                        padding_left: Some(h.padding_left),
                        padding_right: Some(is_param),
                        data,
                    }
                })
                .collect();
            Ok(serde_json::to_value(hints).unwrap_or_else(|_| json!([])))
        }

        "inlayHint/resolve" => {
            let mut hint: InlayHint = parse_params(params)?;
            let Some(engine) = &snap.engine else {
                return Ok(serde_json::to_value(hint).unwrap_or(Value::Null));
            };
            let Some(data) = hint.data.as_ref() else {
                return Ok(serde_json::to_value(hint).unwrap_or(Value::Null));
            };
            if data.get("worldGen").and_then(Value::as_u64) != Some(snap.world_gen) {
                return Ok(serde_json::to_value(hint).unwrap_or(Value::Null));
            }
            // Scope invalidation strictly to `(sourceUri, docVersion, worldGen)` so editing an
            // unrelated file B never invalidates resolving inlay hints in file A.
            if let (Some(src_uri), Some(item_doc_ver)) = (
                data.get("sourceUri")
                    .or_else(|| data.get("uri"))
                    .and_then(Value::as_str),
                data.get("docVersion").and_then(Value::as_u64),
            ) {
                let cur_doc_ver = uri_to_path(src_uri)
                    .and_then(|p| snap.doc_versions.get(&canonical_key(&p)).copied())
                    .unwrap_or(0);
                if item_doc_ver != cur_doc_ver {
                    return Ok(serde_json::to_value(hint).unwrap_or(Value::Null));
                }
            }
            let def_opt = if let (Some(cid), Some(ldef)) = (
                data.get("crateId").and_then(Value::as_u64),
                data.get("localDef").and_then(Value::as_u64),
            ) {
                let gid = GlobalDefId {
                    crate_id: cid as u16,
                    local_def: ldef as u32,
                };
                if is_overlay_def(gid.local_def) {
                    let target_path_opt = data
                        .get("targetUri")
                        .and_then(Value::as_str)
                        .and_then(uri_to_path);
                    let target_key_opt = target_path_opt.as_deref().map(canonical_key);
                    if let (Some(target_key), Some(tver)) = (
                        target_key_opt.as_ref(),
                        data.get("targetDocVersion").and_then(Value::as_u64),
                    ) {
                        let cur_tver = snap.doc_versions.get(target_key).copied().unwrap_or(0);
                        if tver != cur_tver {
                            return Ok(serde_json::to_value(hint).unwrap_or(Value::Null));
                        }
                    } else if let Some(og) = data.get("overlayGen").and_then(Value::as_u64)
                        && og != snap.overlay_gen
                    {
                        return Ok(serde_json::to_value(hint).unwrap_or(Value::Null));
                    }
                    // Prefer path-stable overlay lookup via `(targetPath, targetDefIdx)` so dense
                    // `DirtyOverlay` slot shifts from closing/opening unrelated files neither break
                    // resolution nor collide across files!
                    let eff_gid = if let (Some(target_path), Some(def_idx)) = (
                        target_path_opt.as_deref(),
                        data.get("targetDefIdx").and_then(Value::as_u64),
                    ) && let Some(of) =
                        snap.dirty_overlay.find_by_path(target_path)
                        && of.crate_id == gid.crate_id
                    {
                        of.global_def_id(def_idx as u32)
                    } else {
                        gid
                    };
                    let resolved =
                        engine.resolve_def_by_id_with_overlay(eff_gid, overlay_opt, line_cache);
                    resolved.filter(|d| {
                        let name_ok = data
                            .get("targetName")
                            .and_then(Value::as_str)
                            .is_none_or(|exp| d.name == exp);
                        let file_ok = target_key_opt
                            .as_ref()
                            .is_none_or(|tkey| canonical_key(Path::new(&d.location.file)) == *tkey);
                        name_ok && file_ok
                    })
                } else {
                    let resolved =
                        engine.resolve_def_by_id_with_overlay(gid, overlay_opt, line_cache);
                    resolved.filter(|d| !is_stale_disk_def(snap, d))
                }
            } else if let (Some(uri_s), Some(byte_off), Some(type_path)) = (
                data.get("uri").and_then(Value::as_str),
                data.get("byteOffset").and_then(Value::as_u64),
                data.get("typePath").and_then(Value::as_str),
            ) {
                // Legacy fallback only when `docVersion` is absent from synthetic data.
                if data.get("docVersion").is_none()
                    && data.get("overlayGen").and_then(Value::as_u64) != Some(snap.overlay_gen)
                {
                    return Ok(serde_json::to_value(hint).unwrap_or(Value::Null));
                }
                uri_to_path(uri_s).and_then(|path| {
                    engine.resolve_type_path_at_offset(
                        &path,
                        byte_off as u32,
                        type_path,
                        overlay_opt,
                        line_cache,
                    )
                })
            } else {
                None
            };
            if let Some(def) = def_opt {
                let raw_text = match &hint.label {
                    InlayHintLabel::Text(s) => s.clone(),
                    InlayHintLabel::Parts(ps) => {
                        ps.iter().map(|p| p.value.as_str()).collect::<String>()
                    }
                };
                if data.get("kind").and_then(Value::as_str) == Some("parameter")
                    && let Some(pname) = data.get("paramName").and_then(Value::as_str)
                {
                    let param_loc = find_param_location_in_fn_def(&def, pname, line_cache)
                        .or_else(|| def_to_name_location(snap, &def, line_cache));
                    if let Some(loc) = param_loc {
                        let base = raw_text.strip_suffix(':').unwrap_or(&raw_text).to_owned();
                        hint.label = InlayHintLabel::Parts(vec![
                            InlayHintLabelPart {
                                value: base,
                                location: Some(loc),
                            },
                            InlayHintLabelPart {
                                value: ":".to_owned(),
                                location: None,
                            },
                        ]);
                    }
                } else if let Some(loc) = def_to_name_location(snap, &def, line_cache) {
                    if let Some(pos) = raw_text.find(&def.name) {
                        let mut parts = Vec::with_capacity(3);
                        if pos > 0 {
                            parts.push(InlayHintLabelPart {
                                value: raw_text[..pos].to_owned(),
                                location: None,
                            });
                        }
                        let end = pos + def.name.len();
                        parts.push(InlayHintLabelPart {
                            value: raw_text[pos..end].to_owned(),
                            location: Some(loc),
                        });
                        if end < raw_text.len() {
                            parts.push(InlayHintLabelPart {
                                value: raw_text[end..].to_owned(),
                                location: None,
                            });
                        }
                        hint.label = InlayHintLabel::Parts(parts);
                    } else {
                        hint.label = InlayHintLabel::Parts(vec![InlayHintLabelPart {
                            value: raw_text,
                            location: Some(loc),
                        }]);
                    }
                }
            }
            Ok(serde_json::to_value(hint).unwrap_or(Value::Null))
        }

        _ => unreachable!(),
    }
}

pub(super) fn handle_symbols_and_call_hierarchy(
    snap: &QuerySnapshot,
    method: &str,
    params: Value,
    line_cache: &mut EphemeralLineCache,
    cancel: &AtomicBool,
) -> RpcResult {
    let overlay_opt = Some(snap.dirty_overlay.as_ref());
    match method {
        "textDocument/documentSymbol" => {
            let p: DocumentSymbolParams = parse_params(params)?;
            let Some(path) = uri_to_path(&p.text_document.uri) else {
                return Ok(json!([]));
            };
            let key = canonical_key(&path);
            let active_only = snap.outline_active_only;
            let syms: Vec<_> = if let Some(of) = snap
                .dirty_overlay
                .find_by_path(&path)
                .or_else(|| snap.dirty_overlay.find_by_path(&key))
            {
                let nodes = if let Some(engine) = &snap.engine {
                    engine.outline_overlay_file_with_overlay(
                        of,
                        false,
                        active_only,
                        overlay_opt,
                        &snap.active_cfg,
                    )
                } else if active_only {
                    of.to_outline_with_predicate(false, |expr| {
                        snap.active_cfg.eval_str_cold_active(expr)
                    })
                } else {
                    of.to_outline_with_cfg(false, None)
                };
                let line_idx = LineIndex::new(&of.src);
                nodes
                    .into_iter()
                    .map(|n| {
                        outline_into_document_symbol_with_src(n, Some(&of.src), Some(&line_idx))
                    })
                    .collect()
            } else if let Some(engine) = &snap.engine
                && let Ok(nodes) =
                    engine.outline_file_with_options(&path, false, active_only, line_cache)
            {
                let key_str = key.to_string_lossy().into_owned();
                let entry = line_cache.get_or_load(&key_str);
                let (src_opt, idx_opt) = match entry {
                    Some((s, i)) => (Some(s.as_ref()), Some(i)),
                    None => (None, None),
                };
                nodes
                    .into_iter()
                    .map(|n| outline_into_document_symbol_with_src(n, src_opt, idx_opt))
                    .collect()
            } else if let Some(buf) = snap.open_texts.get(&key) {
                let nodes = if active_only {
                    rsym_resolve::outline_source_arc_cold_active(
                        Arc::clone(buf),
                        false,
                        &snap.active_cfg,
                    )
                } else {
                    rsym_resolve::outline_source_arc_with_cfg(Arc::clone(buf), false, None)
                };
                let line_idx = LineIndex::new(buf);
                nodes
                    .into_iter()
                    .map(|n| outline_into_document_symbol_with_src(n, Some(buf), Some(&line_idx)))
                    .collect()
            } else if let Ok(disk_src) = fs::read_to_string(&path) {
                let arc_src: Arc<str> = Arc::from(disk_src);
                let nodes = if active_only {
                    rsym_resolve::outline_source_arc_cold_active(
                        Arc::clone(&arc_src),
                        false,
                        &snap.active_cfg,
                    )
                } else {
                    rsym_resolve::outline_source_arc_with_cfg(Arc::clone(&arc_src), false, None)
                };
                let line_idx = LineIndex::new(&arc_src);
                nodes
                    .into_iter()
                    .map(|n| {
                        outline_into_document_symbol_with_src(n, Some(&arc_src), Some(&line_idx))
                    })
                    .collect()
            } else {
                Vec::new()
            };
            Ok(serde_json::to_value(syms).unwrap_or_else(|_| json!([])))
        }

        "workspace/symbol" => {
            let p: WorkspaceSymbolParams = parse_params(params)?;
            if p.query.is_empty() {
                return Ok(json!([]));
            }
            let mut syms: Vec<SymbolInformation> = Vec::new();
            let mut seen: FxHashSet<(String, Position, Position)> = FxHashSet::default();
            if let Some(engine) = &snap.engine {
                let hits = engine.search_symbols_with_overlay_cancel(
                    &p.query,
                    false,
                    100,
                    overlay_opt,
                    Some(cancel),
                );
                for h in &hits {
                    if syms.len() >= 100 {
                        break;
                    }
                    let Some(location) = loc_narrowed_to_name(
                        snap,
                        &h.location,
                        &h.name,
                        &h.kind,
                        h.local_def,
                        line_cache,
                    ) else {
                        continue;
                    };
                    if seen.insert((
                        location.uri.clone(),
                        location.range.start,
                        location.range.end,
                    )) {
                        syms.push(SymbolInformation {
                            name: h.name.clone(),
                            kind: def_kind_to_lsp_symbol_kind(&h.kind),
                            location,
                            container_name: h
                                .container_name
                                .clone()
                                .or_else(|| Some(h.crate_name.clone())),
                        });
                    }
                }
            }
            for extra_engine in &snap.extra_workspace_engines {
                if syms.len() >= 100 || cancel.load(Ordering::Relaxed) {
                    break;
                }
                let remaining = 100 - syms.len();
                let hits = extra_engine.search_symbols_with_overlay_cancel(
                    &p.query,
                    false,
                    remaining,
                    None,
                    Some(cancel),
                );
                for h in &hits {
                    if syms.len() >= 100 {
                        break;
                    }
                    let Some(location) = loc_narrowed_to_name(
                        snap,
                        &h.location,
                        &h.name,
                        &h.kind,
                        h.local_def,
                        line_cache,
                    ) else {
                        continue;
                    };
                    if seen.insert((
                        location.uri.clone(),
                        location.range.start,
                        location.range.end,
                    )) {
                        syms.push(SymbolInformation {
                            name: h.name.clone(),
                            kind: def_kind_to_lsp_symbol_kind(&h.kind),
                            location,
                            container_name: h
                                .container_name
                                .clone()
                                .or_else(|| Some(h.crate_name.clone())),
                        });
                    }
                }
            }
            // Query existing persisted indexes of dormant workspaces on demand without triggering
            // cold `cargo metadata` or retaining dormant mmaps in memory, strictly verifying
            // workspace identity, effective Cargo config, freshness, and required shards first.
            for dw in &snap.dormant_worlds {
                if syms.len() >= 100 || cancel.load(Ordering::Relaxed) {
                    break;
                }
                let (cargo_cfg, include_std) = resolve_lsp_effective_config(
                    &dw.ws_root,
                    &dw.world_path,
                    &dw.init_cargo_cfg,
                    dw.explicit_cargo_override,
                    dw.explicit_include_std
                        .or((!dw.include_std).then_some(false)),
                );
                let compat = rsym_index::check_index_compatibility(
                    &dw.world_path,
                    Some(&dw.manifest_path),
                    Some(&dw.ws_root),
                    Some(include_std),
                    dw.allow_proc_macros,
                    Some(&cargo_cfg),
                    false,
                );
                if !compat.status.is_fresh() {
                    continue;
                }
                let VerifiedOpen::Loaded(dormant_eng, sig, _, _, _) = open_verified_engine(
                    &dw.world_path,
                    &dw.manifest_path,
                    include_std,
                    dw.allow_proc_macros,
                    &cargo_cfg,
                ) else {
                    continue;
                };
                if world_file_sig(&dw.world_path) != Some(sig)
                    || !rsym_index::world_required_shards_valid(dormant_eng.world())
                {
                    continue;
                }
                let remaining = 100 - syms.len();
                let hits = dormant_eng.search_symbols_with_overlay_cancel(
                    &p.query,
                    false,
                    remaining,
                    None,
                    Some(cancel),
                );
                for h in &hits {
                    if syms.len() >= 100 {
                        break;
                    }
                    let Some(location) = loc_narrowed_to_name(
                        snap,
                        &h.location,
                        &h.name,
                        &h.kind,
                        h.local_def,
                        line_cache,
                    ) else {
                        continue;
                    };
                    if seen.insert((
                        location.uri.clone(),
                        location.range.start,
                        location.range.end,
                    )) {
                        syms.push(SymbolInformation {
                            name: h.name.clone(),
                            kind: def_kind_to_lsp_symbol_kind(&h.kind),
                            location,
                            container_name: h
                                .container_name
                                .clone()
                                .or_else(|| Some(h.crate_name.clone())),
                        });
                    }
                }
            }
            Ok(serde_json::to_value(syms).unwrap_or_else(|_| json!([])))
        }

        "textDocument/prepareCallHierarchy" => {
            let p: TextDocumentPositionParams = parse_params(params)?;
            let Some(engine) = &snap.engine else {
                return Ok(Value::Null);
            };
            let Some((path, src, offset)) =
                resolve_doc_pos(snap, &p.text_document.uri, p.position, line_cache)
            else {
                return Ok(Value::Null);
            };
            let Ok(Some(def)) =
                engine.prepare_call_hierarchy_with_overlay(&path, offset, Some(&src), overlay_opt)
            else {
                return Ok(Value::Null);
            };
            let Some(item) = def_to_call_hierarchy_item(snap, &def, line_cache) else {
                return Ok(Value::Null);
            };
            Ok(serde_json::to_value(vec![item]).unwrap_or(Value::Null))
        }

        "callHierarchy/incomingCalls" => {
            let p: CallHierarchyIncomingCallsParams = parse_params(params)?;
            let Some(engine) = &snap.engine else {
                return Ok(json!([]));
            };
            let calls = match resolve_call_hierarchy_item(snap, engine, &p.item, overlay_opt) {
                CallHierarchyTarget::Def(gid) => engine
                    .incoming_calls_report_for_def_with_overlay_cancel_cache(
                        gid,
                        overlay_opt,
                        snap.max_incoming_calls,
                        Some(cancel),
                        line_cache,
                    )
                    .map(|r| r.calls)
                    .unwrap_or_default(),
                CallHierarchyTarget::RawOffset(path, byte_off) => {
                    let src_override = snap
                        .open_texts
                        .get(&canonical_key(&path))
                        .map(|s| s.as_ref());
                    engine
                        .incoming_calls_with_overlay_cancel_cache(
                            &path,
                            byte_off,
                            src_override,
                            overlay_opt,
                            snap.max_incoming_calls,
                            Some(cancel),
                            line_cache,
                        )
                        .unwrap_or_default()
                }
                CallHierarchyTarget::Stale => return Ok(json!([])),
            };
            Ok(format_incoming_calls_response(snap, &calls, line_cache))
        }

        "callHierarchy/outgoingCalls" => {
            let p: CallHierarchyOutgoingCallsParams = parse_params(params)?;
            let Some(engine) = &snap.engine else {
                return Ok(json!([]));
            };
            let calls = match resolve_call_hierarchy_item(snap, engine, &p.item, overlay_opt) {
                CallHierarchyTarget::Def(gid) => {
                    let src_override = uri_to_path(&p.item.uri).and_then(|path| {
                        snap.open_texts
                            .get(&canonical_key(&path))
                            .map(|s| s.as_ref())
                    });
                    engine
                        .outgoing_calls_for_def_with_overlay_cancel_cache(
                            gid,
                            src_override,
                            overlay_opt,
                            100,
                            Some(cancel),
                            line_cache,
                        )
                        .unwrap_or_default()
                }
                CallHierarchyTarget::RawOffset(path, byte_off) => {
                    let src_override = snap
                        .open_texts
                        .get(&canonical_key(&path))
                        .map(|s| s.as_ref());
                    engine
                        .outgoing_calls_with_overlay_cancel_cache(
                            &path,
                            byte_off,
                            src_override,
                            overlay_opt,
                            100,
                            Some(cancel),
                            line_cache,
                        )
                        .unwrap_or_default()
                }
                CallHierarchyTarget::Stale => return Ok(json!([])),
            };
            let out: Vec<CallHierarchyOutgoingCall> = calls
                .iter()
                .filter_map(|c| {
                    let to = def_to_call_hierarchy_item(snap, &c.callee, line_cache)?;
                    let from_ranges: Vec<Range> = c
                        .call_sites
                        .iter()
                        .filter_map(|s| loc_to_lsp(snap, s, line_cache).map(|l| l.range))
                        .collect();
                    Some(CallHierarchyOutgoingCall { to, from_ranges })
                })
                .collect();
            Ok(serde_json::to_value(out).unwrap_or_else(|_| json!([])))
        }

        _ => unreachable!(),
    }
}

pub(super) fn handle_editor_and_experimental(
    snap: &QuerySnapshot,
    method: &str,
    params: Value,
    line_cache: &mut EphemeralLineCache,
) -> RpcResult {
    let overlay_opt = Some(snap.dirty_overlay.as_ref());
    match method {
        "textDocument/foldingRange" => {
            let p: TextDocumentOnlyParams = parse_params(params)?;
            let Some((_path, _key, src, line_idx)) =
                load_doc_text_and_index(snap, &p.text_document.uri)
            else {
                return Ok(json!([]));
            };
            let spans = rsym_resolve::folding_ranges_in_source_with_line_index(&src, &line_idx);
            let line_only = snap.client_caps.folding_line_folding_only;
            let mut seen_lines: FxHashSet<(u32, u32, Option<&'static str>)> = FxHashSet::default();
            let ranges: Vec<FoldingRange> = spans
                .into_iter()
                .filter_map(|sp| {
                    let (sl, sc) = line_idx.utf16_line_col(&src, sp.start_byte);
                    let (mut el, ec) = line_idx.utf16_line_col(&src, sp.end_byte);
                    if line_only && sp.kind.is_none() && el > sl + 1 {
                        // Under `lineFoldingOnly`, keep the closing delimiter line visible whenever
                        // trailing syntax follows on the same line (e.g. `} else {`, `};`, `},`, `)?;`).
                        let tail_start = (sp.end_byte as usize).min(src.len());
                        let line_rest = src
                            .get(tail_start..)
                            .and_then(|s| s.split(['\n', '\r']).next())
                            .unwrap_or("");
                        if !line_rest.trim().is_empty() {
                            el -= 1;
                        }
                    }
                    if line_only && !seen_lines.insert((sl, el, sp.kind)) {
                        return None;
                    }
                    Some(FoldingRange {
                        start_line: sl,
                        start_character: (!line_only).then_some(sc),
                        end_line: el,
                        end_character: (!line_only).then_some(ec),
                        kind: sp.kind,
                    })
                })
                .collect();
            Ok(serde_json::to_value(ranges).unwrap_or_else(|_| json!([])))
        }

        "textDocument/selectionRange" => {
            let p: PositionsParams = parse_params(params)?;
            let Some((_path, _key, src, line_idx)) =
                load_doc_text_and_index(snap, &p.text_document.uri)
            else {
                return Ok(json!([]));
            };
            let offsets = positions_to_byte_offsets(&src, &line_idx, &p.positions);
            let chains = rsym_resolve::selection_ranges_in_source(&src, &offsets);
            let out: Vec<SelectionRange> = chains
                .into_iter()
                .map(|spans| {
                    let mut cur: Option<Box<SelectionRange>> = None;
                    for (bs, be) in spans.into_iter().rev() {
                        cur = Some(Box::new(SelectionRange {
                            range: byte_range_to_lsp(&src, &line_idx, bs, be),
                            parent: cur,
                        }));
                    }
                    *cur.unwrap_or_else(|| {
                        Box::new(SelectionRange {
                            range: Range::default(),
                            parent: None,
                        })
                    })
                })
                .collect();
            Ok(serde_json::to_value(out).unwrap_or_else(|_| json!([])))
        }

        "experimental/matchingBrace" => {
            let p: PositionsParams = parse_params(params)?;
            let Some((_path, _key, src, line_idx)) =
                load_doc_text_and_index(snap, &p.text_document.uri)
            else {
                return Ok(json!([]));
            };
            let offsets = positions_to_byte_offsets(&src, &line_idx, &p.positions);
            let matched = rsym_resolve::matching_braces_in_source(&src, &offsets);
            let out: Vec<Position> = p
                .positions
                .into_iter()
                .zip(matched)
                .map(|(orig, m)| match m {
                    Some(off) => {
                        let (line, character) = line_idx.utf16_line_col(&src, off);
                        Position { line, character }
                    }
                    None => orig,
                })
                .collect();
            Ok(serde_json::to_value(out).unwrap_or_else(|_| json!([])))
        }

        "experimental/parentModule" => {
            let p: TextDocumentPositionParams = parse_params(params)?;
            let Some(engine) = &snap.engine else {
                return Ok(json!([]));
            };
            let Some((path, src, offset)) =
                resolve_doc_pos(snap, &p.text_document.uri, p.position, line_cache)
            else {
                return Ok(json!([]));
            };
            let defs = engine
                .parent_module_at_offset(&path, offset, Some(&src), overlay_opt, line_cache)
                .unwrap_or_default();
            let locs: Vec<_> = defs
                .iter()
                .filter_map(|d| def_to_name_location(snap, d, line_cache))
                .collect();
            Ok(serde_json::to_value(locs).unwrap_or_else(|_| json!([])))
        }

        "experimental/childModules" => {
            let p: OptionalPositionParams = parse_params(params)?;
            let Some(engine) = &snap.engine else {
                return Ok(json!([]));
            };
            let pos = p.position.unwrap_or_default();
            let Some((path, src, offset)) =
                resolve_doc_pos(snap, &p.text_document.uri, pos, line_cache)
            else {
                return Ok(json!([]));
            };
            let defs = engine
                .child_modules_at_offset(&path, offset, Some(&src), overlay_opt, line_cache)
                .unwrap_or_default();
            let locs: Vec<_> = defs
                .iter()
                .filter_map(|d| def_to_name_location(snap, d, line_cache))
                .collect();
            Ok(serde_json::to_value(locs).unwrap_or_else(|_| json!([])))
        }

        "experimental/openCargoToml" => {
            let p: TextDocumentOnlyParams = parse_params(params)?;
            let Some(path) = uri_to_path(&p.text_document.uri) else {
                return Ok(Value::Null);
            };
            let Some(manifest) = find_owning_cargo_toml(&path) else {
                return Ok(Value::Null);
            };
            let Some(uri) = path_to_uri(&manifest) else {
                return Ok(Value::Null);
            };
            Ok(serde_json::to_value(LspLocation {
                uri,
                range: Range::default(),
            })
            .unwrap_or(Value::Null))
        }

        "experimental/externalDocs" => {
            let p: TextDocumentPositionParams = parse_params(params)?;
            let Some(engine) = &snap.engine else {
                return Ok(Value::Null);
            };
            let Some((path, src, offset)) =
                resolve_doc_pos(snap, &p.text_document.uri, p.position, line_cache)
            else {
                return Ok(Value::Null);
            };
            let Ok(Some(docs)) =
                engine.external_docs_at_offset(&path, offset, Some(&src), overlay_opt, line_cache)
            else {
                return Ok(Value::Null);
            };
            let local = docs
                .local
                .and_then(|(lp, frag)| path_to_uri(&lp).map(|u| format!("{u}{frag}")));
            Ok(json!({ "web": docs.web, "local": local }))
        }

        "experimental/runnables" => {
            let p: OptionalPositionParams = parse_params(params)?;
            let Some((path, _key, src, line_idx)) =
                load_doc_text_and_index(snap, &p.text_document.uri)
            else {
                return Ok(json!([]));
            };
            let cursor_offset = p
                .position
                .and_then(|pos| line_idx.offset_from_utf16(&src, pos.line, pos.character));
            let entries = build_runnables_for_doc(
                snap,
                &p.text_document.uri,
                &path,
                &src,
                &line_idx,
                cursor_offset,
            );
            let out: Vec<Value> = entries.into_iter().map(|e| e.runnable_json).collect();
            Ok(Value::Array(out))
        }

        "textDocument/codeLens" => {
            let p: TextDocumentOnlyParams = parse_params(params)?;
            let Some((path, _key, src, line_idx)) =
                load_doc_text_and_index(snap, &p.text_document.uri)
            else {
                return Ok(json!([]));
            };
            let entries =
                build_runnables_for_doc(snap, &p.text_document.uri, &path, &src, &line_idx, None);
            let runnable_cmd = snap.client_caps.runnable_command.as_ref();
            let lenses: Vec<CodeLens> = entries
                .into_iter()
                .map(|e| CodeLens {
                    range: e.name_range,
                    command: None,
                    data: Some(json!({
                        "title": e.lens_title,
                        "command": runnable_cmd,
                        "runnable": e.runnable_json,
                    })),
                })
                .collect();
            Ok(serde_json::to_value(lenses).unwrap_or_else(|_| json!([])))
        }

        "codeLens/resolve" => {
            let mut lens: CodeLens = parse_params(params)?;
            if lens.command.is_none()
                && let Some(data) = lens.data.as_ref()
                && let Some(runnable) = data.get("runnable").cloned()
            {
                let title = data
                    .get("title")
                    .and_then(Value::as_str)
                    .unwrap_or("Run")
                    .to_owned();
                let command = data
                    .get("command")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .unwrap_or(snap.client_caps.runnable_command.as_ref())
                    .to_owned();
                lens.command = Some(LspCommand {
                    title,
                    command,
                    arguments: vec![runnable],
                });
            }
            Ok(serde_json::to_value(lens).unwrap_or(Value::Null))
        }

        _ => unreachable!(),
    }
}

pub(super) fn code_action_kind_allowed(only: Option<&[String]>, kind: &str) -> bool {
    let Some(only) = only else {
        return true;
    };
    if only.is_empty() {
        return true;
    }
    only.iter().any(|req| {
        kind == req.as_str()
            || (kind.len() > req.len()
                && kind.starts_with(req.as_str())
                && kind.as_bytes()[req.len()] == b'.')
    })
}

pub(super) fn ranges_intersect(a: Range, b: Range) -> bool {
    a.start <= b.end && b.start <= a.end
}

pub(super) fn exact_utf16_byte_offset(src: &str, idx: &LineIndex, pos: Position) -> Option<usize> {
    let off = idx.offset_from_utf16(src, pos.line, pos.character)? as usize;
    let (rl, rc) = idx.utf16_line_col(src, off as u32);
    (rl == pos.line && rc == pos.character).then_some(off)
}

pub(super) fn build_single_file_workspace_edit(
    snap: &QuerySnapshot,
    uri: &str,
    key: &Path,
    edits: Vec<TextEdit>,
) -> WorkspaceEdit {
    if snap.client_caps.document_changes_support {
        let version = snap.client_versions.get(key).copied();
        WorkspaceEdit {
            changes: std::collections::HashMap::new(),
            document_changes: Some(vec![TextDocumentEdit {
                text_document: OptionalVersionedTextDocumentIdentifier {
                    uri: uri.to_owned(),
                    version,
                },
                edits,
            }]),
        }
    } else {
        let mut changes = std::collections::HashMap::with_capacity(1);
        changes.insert(uri.to_owned(), edits);
        WorkspaceEdit {
            changes,
            document_changes: None,
        }
    }
}

pub(super) fn handle_code_action(snap: &QuerySnapshot, method: &str, params: Value) -> RpcResult {
    if method == "codeAction/resolve" {
        return Ok(params);
    }
    let p: CodeActionParams = parse_params(params)?;
    let Some((path, key, src, line_idx)) = load_doc_text_and_index(snap, &p.text_document.uri)
    else {
        return Ok(json!([]));
    };
    let only = p.context.as_ref().and_then(|c| c.only.as_deref());
    let mut actions: Vec<CodeAction> = Vec::new();
    let mut seen_titles: FxHashSet<String> = FxHashSet::default();

    // 1. Verified same-file `MachineApplicable` compiler quick fixes (rustc / clippy).
    //    Strictly bound to BOTH exact document version AND full-file content fingerprint
    //    so edits elsewhere in the file (e.g. adding `x += 1;` after `let mut x = 1;`) NEVER
    //    offer stale compiler fixes even when the local edit span text still matches.
    if code_action_kind_allowed(only, "quickfix")
        && let Some(fixes) = snap.compiler_quick_fixes.get(&p.text_document.uri)
        && !fixes.is_empty()
    {
        let cur_doc_ver = snap.doc_versions.get(&key).copied().unwrap_or(0);
        let cur_client_ver = snap.client_versions.get(&key).copied();
        let version_ok = match snap.compiler_quick_fix_bindings.get(&key) {
            Some(binding) => {
                // When a clean save triggers world swap, internal `doc_versions[key]` resets back
                // to 0 while the live text and LSP `client_version` are unchanged. Accept
                // `cur_doc_ver == 0` ONLY when `client_version` still matches (exact full-file
                // content equality is additionally enforced by `fix.content_fingerprint == live_fp`
                // below). Any edit mutating content or bumping `client_version` is still rejected!
                let client_ver_ok = match binding.client_version {
                    Some(exp_cv) => cur_client_ver == Some(exp_cv),
                    None => cur_client_ver.is_none(),
                };
                let doc_ver_ok = cur_doc_ver == binding.doc_version || cur_doc_ver == 0;
                doc_ver_ok && client_ver_ok
            }
            None => cur_doc_ver == 0,
        };
        let live_fp = (src.len(), hash64_str(&src));

        if version_ok {
            for fix in fixes {
                if fix.content_fingerprint != live_fp {
                    continue;
                }
                let overlaps = ranges_intersect(p.range, fix.diag_range)
                    || fix.edits.iter().any(|e| ranges_intersect(p.range, e.range));
                if !overlaps {
                    continue;
                }
                let mut text_edits: Vec<TextEdit> = Vec::with_capacity(fix.edits.len());
                let mut verified = true;
                for edit in &fix.edits {
                    let Some(s) = exact_utf16_byte_offset(&src, &line_idx, edit.range.start) else {
                        verified = false;
                        break;
                    };
                    let Some(e) = exact_utf16_byte_offset(&src, &line_idx, edit.range.end) else {
                        verified = false;
                        break;
                    };
                    if s > e || src.get(s..e) != Some(edit.expected_original.as_str()) {
                        verified = false;
                        break;
                    }
                    text_edits.push(TextEdit {
                        range: edit.range,
                        new_text: edit.new_text.clone(),
                    });
                }
                if verified && !text_edits.is_empty() && seen_titles.insert(fix.title.clone()) {
                    actions.push(CodeAction {
                        title: fix.title.clone(),
                        kind: "quickfix",
                        is_preferred: true,
                        edit: Some(build_single_file_workspace_edit(
                            snap,
                            &p.text_document.uri,
                            &key,
                            text_edits,
                        )),
                        command: None,
                        data: None,
                    });
                }
            }
        }
    }

    // 1b. Non-spammy quick-fix action on line 0 of a `#[cfg]`-inactive file gated by feature(s).
    if code_action_kind_allowed(only, "quickfix")
        && p.range.start.line == 0
        && let Some(inactive) = snap.inactive_cfg_files.get(&key)
        && !inactive.gating_features.is_empty()
    {
        let root_uri = path_to_uri(&snap.ws_root).unwrap_or_else(|| p.text_document.uri.clone());
        for feat in &inactive.gating_features {
            let title = format!(
                "Enable Cargo feature `{feat}` for workspace (activates `#[cfg({})]`)",
                inactive.cfg_expr
            );
            if seen_titles.insert(title.clone()) {
                actions.push(CodeAction {
                    title: title.clone(),
                    kind: "quickfix",
                    is_preferred: false,
                    edit: None,
                    command: Some(LspCommand {
                        title,
                        command: CMD_ENABLE_FEATURE.to_owned(),
                        arguments: vec![json!(root_uri), json!(feat)],
                    }),
                    data: None,
                });
            }
        }
    }

    // 2. Single-cursor structural Code Actions (Fill Struct Fields + Auto-Import).
    if let Some(engine) = &snap.engine
        && let Some(cursor_off) =
            line_idx.offset_from_utf16(&src, p.range.start.line, p.range.start.character)
    {
        let overlay_opt = Some(snap.dirty_overlay.as_ref());
        let structural =
            engine.structural_code_actions_at_offset(&path, cursor_off, Some(&src), overlay_opt);
        for act in structural {
            if !code_action_kind_allowed(only, act.kind) || !seen_titles.insert(act.title.clone()) {
                continue;
            }
            let edits: Vec<TextEdit> = act
                .edits
                .into_iter()
                .map(|e| TextEdit {
                    range: byte_range_to_lsp(&src, &line_idx, e.byte_start, e.byte_end),
                    new_text: e.new_text,
                })
                .collect();
            if !edits.is_empty() {
                actions.push(CodeAction {
                    title: act.title,
                    kind: act.kind,
                    is_preferred: false,
                    edit: Some(build_single_file_workspace_edit(
                        snap,
                        &p.text_document.uri,
                        &key,
                        edits,
                    )),
                    command: None,
                    data: None,
                });
            }
        }
    }

    Ok(serde_json::to_value(actions).unwrap_or_else(|_| json!([])))
}

pub(super) struct BuiltRunnable {
    pub(super) name_range: Range,
    pub(super) lens_title: &'static str,
    pub(super) runnable_json: Value,
}

pub(super) enum CargoTargetKind {
    Lib,
    Bin(String),
    Example(String),
    IntegrationTest(String),
    Bench(String),
}

pub(super) fn parse_cargo_package_name(manifest_path: &Path) -> Option<String> {
    let mut f = fs::File::open(manifest_path).ok()?;
    let mut buf = Vec::with_capacity(2048);
    let _ = f.by_ref().take(8192).read_to_end(&mut buf);
    let text = String::from_utf8_lossy(&buf);
    let mut in_package = false;
    for raw_line in text.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') {
            in_package = line == "[package]";
            continue;
        }
        if !in_package {
            continue;
        }
        if let Some((k, v)) = line.split_once('=')
            && k.trim() == "name"
        {
            let trimmed = v.trim();
            if let Some(unq) = trimmed
                .strip_prefix('"')
                .and_then(|s| s.strip_suffix('"'))
                .or_else(|| {
                    trimmed
                        .strip_prefix('\'')
                        .and_then(|s| s.strip_suffix('\''))
                })
                && !unq.is_empty()
            {
                return Some(unq.to_owned());
            }
        }
    }
    None
}

pub(super) fn derive_cargo_target_and_file_mod(
    file: &Path,
    pkg_dir: Option<&Path>,
    pkg_name: Option<&str>,
) -> (CargoTargetKind, Vec<String>) {
    let Some(pkg_dir) = pkg_dir else {
        return (CargoTargetKind::Lib, Vec::new());
    };
    let Ok(rel) = file.strip_prefix(pkg_dir) else {
        return (CargoTargetKind::Lib, Vec::new());
    };
    let comps: Vec<String> = rel
        .components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect();
    if comps.is_empty() {
        return (CargoTargetKind::Lib, Vec::new());
    }
    let stem_of = |s: &str| s.strip_suffix(".rs").unwrap_or(s).to_owned();
    match comps[0].as_str() {
        "tests" if comps.len() >= 2 => {
            let tgt = stem_of(&comps[1]);
            let mut mods = Vec::new();
            if comps.len() > 2 {
                for seg in &comps[2..comps.len() - 1] {
                    mods.push(seg.clone());
                }
                let last = stem_of(&comps[comps.len() - 1]);
                if last != "mod" && last != "main" {
                    mods.push(last);
                }
            }
            (CargoTargetKind::IntegrationTest(tgt), mods)
        }
        "examples" if comps.len() >= 2 => {
            (CargoTargetKind::Example(stem_of(&comps[1])), Vec::new())
        }
        "benches" if comps.len() >= 2 => (CargoTargetKind::Bench(stem_of(&comps[1])), Vec::new()),
        "src" if comps.len() >= 2 => {
            if comps[1] == "bin" && comps.len() >= 3 {
                let bin_name = stem_of(&comps[2]);
                let mut mods = Vec::new();
                if comps.len() > 3 {
                    for seg in &comps[3..comps.len() - 1] {
                        mods.push(seg.clone());
                    }
                    let last = stem_of(&comps[comps.len() - 1]);
                    if last != "mod" && last != "main" {
                        mods.push(last);
                    }
                }
                return (CargoTargetKind::Bin(bin_name), mods);
            }
            if comps.len() == 2 && comps[1] == "main.rs" {
                let bin_name = pkg_name.unwrap_or("main").to_owned();
                return (CargoTargetKind::Bin(bin_name), Vec::new());
            }
            let mut mods = Vec::new();
            if comps.len() == 2 && comps[1] == "lib.rs" {
                return (CargoTargetKind::Lib, mods);
            }
            for seg in &comps[1..comps.len() - 1] {
                mods.push(seg.clone());
            }
            let last = stem_of(&comps[comps.len() - 1]);
            if last != "mod" && last != "lib" && last != "main" {
                mods.push(last);
            }
            if pkg_dir.join("src").join("lib.rs").is_file() {
                (CargoTargetKind::Lib, mods)
            } else if pkg_dir.join("src").join("main.rs").is_file()
                && let Some(pkg) = pkg_name
            {
                (CargoTargetKind::Bin(pkg.to_owned()), mods)
            } else {
                (CargoTargetKind::Lib, mods)
            }
        }
        _ => (CargoTargetKind::Lib, Vec::new()),
    }
}

pub(super) fn push_target_flag(cargo_args: &mut Vec<String>, target: &CargoTargetKind) {
    match target {
        CargoTargetKind::Lib => cargo_args.push("--lib".to_owned()),
        CargoTargetKind::Bin(b) => {
            cargo_args.push("--bin".to_owned());
            cargo_args.push(b.clone());
        }
        CargoTargetKind::Example(ex) => {
            cargo_args.push("--example".to_owned());
            cargo_args.push(ex.clone());
        }
        CargoTargetKind::IntegrationTest(t) => {
            cargo_args.push("--test".to_owned());
            cargo_args.push(t.clone());
        }
        CargoTargetKind::Bench(b) => {
            cargo_args.push("--bench".to_owned());
            cargo_args.push(b.clone());
        }
    }
}

pub(super) fn build_runnables_for_doc(
    snap: &QuerySnapshot,
    uri: &str,
    path: &Path,
    src: &str,
    line_idx: &LineIndex,
    cursor_offset: Option<u32>,
) -> Vec<BuiltRunnable> {
    let items: Vec<RunnableItem> = rsym_resolve::runnables_in_source(src);
    if items.is_empty() {
        return Vec::new();
    }
    let manifest = find_owning_cargo_toml(path);
    let pkg_dir = manifest.as_deref().and_then(Path::parent);
    let pkg_name = manifest.as_deref().and_then(parse_cargo_package_name);
    let (target, file_mods) = derive_cargo_target_and_file_mod(path, pkg_dir, pkg_name.as_deref());
    let ws_root_str = snap.ws_root.to_string_lossy().into_owned();

    let mut out = Vec::with_capacity(items.len());
    for item in items {
        if let Some(off) = cursor_offset
            && (off < item.item_start || off > item.item_end)
        {
            continue;
        }
        let name_range = byte_range_to_lsp(src, line_idx, item.name_start, item.name_end);
        let item_range = byte_range_to_lsp(src, line_idx, item.item_start, item.item_end);

        let mut filter_parts: Vec<&str> =
            Vec::with_capacity(file_mods.len() + item.module_path.len() + 1);
        for m in &file_mods {
            filter_parts.push(m.as_str());
        }
        for m in &item.module_path {
            filter_parts.push(m.as_str());
        }
        filter_parts.push(item.name.as_str());
        let filter_path = filter_parts.join("::");

        let mut cargo_args: Vec<String> = Vec::new();
        let (label, lens_title) = match item.kind {
            RunnableKind::BinMain => {
                cargo_args.push("run".to_owned());
                if let Some(ref pkg) = pkg_name {
                    cargo_args.push("--package".to_owned());
                    cargo_args.push(pkg.clone());
                }
                let run_name = match &target {
                    CargoTargetKind::Example(ex) => {
                        cargo_args.push("--example".to_owned());
                        cargo_args.push(ex.clone());
                        ex.as_str()
                    }
                    CargoTargetKind::Bin(b) => {
                        cargo_args.push("--bin".to_owned());
                        cargo_args.push(b.clone());
                        b.as_str()
                    }
                    _ => {
                        if let Some(ref pkg) = pkg_name {
                            cargo_args.push("--bin".to_owned());
                            cargo_args.push(pkg.clone());
                            pkg.as_str()
                        } else {
                            "main"
                        }
                    }
                };
                snap.effective_cargo_cfg.push_runnable_cargo_args(
                    &mut cargo_args,
                    manifest.as_deref(),
                    pkg_name.as_deref(),
                );
                (format!("run {run_name}"), "▶ Run")
            }
            RunnableKind::TestFn => {
                cargo_args.push("test".to_owned());
                if let Some(ref pkg) = pkg_name {
                    cargo_args.push("--package".to_owned());
                    cargo_args.push(pkg.clone());
                }
                push_target_flag(&mut cargo_args, &target);
                snap.effective_cargo_cfg.push_runnable_cargo_args(
                    &mut cargo_args,
                    manifest.as_deref(),
                    pkg_name.as_deref(),
                );
                cargo_args.push("--".to_owned());
                cargo_args.push(filter_path);
                cargo_args.push("--exact".to_owned());
                cargo_args.push("--show-output".to_owned());
                (format!("test {}", item.name), "▶ Run Test")
            }
            RunnableKind::TestMod => {
                cargo_args.push("test".to_owned());
                if let Some(ref pkg) = pkg_name {
                    cargo_args.push("--package".to_owned());
                    cargo_args.push(pkg.clone());
                }
                push_target_flag(&mut cargo_args, &target);
                snap.effective_cargo_cfg.push_runnable_cargo_args(
                    &mut cargo_args,
                    manifest.as_deref(),
                    pkg_name.as_deref(),
                );
                cargo_args.push("--".to_owned());
                cargo_args.push(filter_path);
                cargo_args.push("--show-output".to_owned());
                (format!("test-mod {}", item.name), "▶ Run Tests")
            }
            RunnableKind::BenchFn => {
                cargo_args.push("bench".to_owned());
                if let Some(ref pkg) = pkg_name {
                    cargo_args.push("--package".to_owned());
                    cargo_args.push(pkg.clone());
                }
                push_target_flag(&mut cargo_args, &target);
                snap.effective_cargo_cfg.push_runnable_cargo_args(
                    &mut cargo_args,
                    manifest.as_deref(),
                    pkg_name.as_deref(),
                );
                cargo_args.push("--".to_owned());
                cargo_args.push(filter_path);
                cargo_args.push("--exact".to_owned());
                (format!("bench {}", item.name), "▶ Run Bench")
            }
        };

        let runnable_json = json!({
            "label": label,
            "location": {
                "targetUri": uri,
                "targetRange": item_range,
                "targetSelectionRange": name_range,
            },
            "kind": "cargo",
            "args": {
                "workspaceRoot": ws_root_str,
                "cargoArgs": cargo_args,
                "cargoExtraArgs": [],
                "executableArgs": [],
            }
        });
        out.push(BuiltRunnable {
            name_range,
            lens_title,
            runnable_json,
        });
    }
    out
}
