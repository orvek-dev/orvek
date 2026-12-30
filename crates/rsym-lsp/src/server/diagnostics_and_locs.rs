//! Syntax/Cargo diagnostic publishing, LSP location conversion, and call-hierarchy helpers.

use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct QuickFixDocBinding {
    pub(super) doc_version: u64,
    pub(super) client_version: Option<i32>,
}

/// Metadata for an open `.rs` file that is currently inactive under the workspace's active
/// Cargo target / feature configuration (e.g. behind `#[cfg(feature = "gpu")]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct InactiveCfgInfo {
    pub(super) crate_name: String,
    pub(super) cfg_expr: String,
    pub(super) gating_features: Vec<String>,
}

/// Extract feature names from `feature = "..."` clauses inside a `cfg(...)` expression string.
pub(super) fn extract_cfg_feature_names(cfg_expr: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = cfg_expr;
    while let Some(pos) = rest.find("feature") {
        // Ensure `feature` is a whole identifier (not `my_feature` or `features`).
        let before_ok = pos == 0
            || !rest.as_bytes()[pos - 1].is_ascii_alphanumeric()
                && rest.as_bytes()[pos - 1] != b'_';
        let after_ident = &rest[pos + "feature".len()..];
        if before_ok {
            let trimmed = after_ident.trim_start();
            if let Some(after_eq) = trimmed.strip_prefix('=') {
                let after_eq = after_eq.trim_start();
                if let Some(after_quote) = after_eq.strip_prefix('"')
                    && let Some(end_q) = after_quote.find('"')
                {
                    let feat = &after_quote[..end_q];
                    if !feat.is_empty() && !out.iter().any(|x| x == feat) {
                        out.push(feat.to_owned());
                    }
                    rest = &after_quote[end_q + 1..];
                    continue;
                }
            }
        }
        rest = after_ident;
    }
    out
}

/// Inspect the indexed workspace engine to determine if canonical file path `key` is completely
/// inactive under the active `#[cfg(...)]` / feature set, returning the exact gating cfg expression
/// and any feature names that gate it.
pub(super) fn detect_inactive_cfg_for_file(
    engine: &NavEngine,
    key: &Path,
) -> Option<InactiveCfgInfo> {
    let world = engine.world();
    let num_ws = world.header().num_ws_crates as usize;
    let mut inactive_match: Option<InactiveCfgInfo> = None;

    for cid_usize in 0..num_ws {
        let cid = cid_usize as u16;
        let Some(shard) = engine.cache().get_shard(cid) else {
            continue;
        };
        let view = shard.view();
        let files = view.files();
        let defs = view.defs();
        let root_cfg_id = files
            .first()
            .map_or(0u16, |rf| (rf.file_flags >> 16) as u16);
        let root_active = world.is_cfg_active(cid, root_cfg_id);

        for (fid, f) in files.iter().enumerate() {
            let fp = view.file_path(fid as u16);
            if fp.is_empty() {
                continue;
            }
            if canonical_key_tolerant(Path::new(fp)) != key {
                continue;
            }
            if (f.file_flags & rsym_store::FILE_FLAG_UNATTACHED) != 0 {
                continue;
            }

            let mut blocking_exprs: Vec<String> = Vec::new();
            let push_cfg = |expr: &str, out: &mut Vec<String>| {
                let t = expr.trim();
                if !t.is_empty() && !out.iter().any(|x| x == t) {
                    out.push(t.to_owned());
                }
            };

            if !root_active {
                push_cfg(view.cfg_expr(root_cfg_id), &mut blocking_exprs);
            }
            let file_cfg_id = (f.file_flags >> 16) as u16;
            if !world.is_cfg_active(cid, file_cfg_id) {
                push_cfg(view.cfg_expr(file_cfg_id), &mut blocking_exprs);
            }

            let mut cur_mod = f.parent_mod_def;
            let mut hops = 0u8;
            while cur_mod != u32::MAX && hops < 16 {
                let Some(mdef) = defs.get(cur_mod as usize) else {
                    break;
                };
                let (mdef_cfg_id, _) = view.def_sig(mdef);
                if !world.is_cfg_active(cid, mdef_cfg_id) {
                    push_cfg(view.cfg_expr(mdef_cfg_id), &mut blocking_exprs);
                }
                if let Some(mf) = files.get(mdef.file_id as usize) {
                    let mf_cfg_id = (mf.file_flags >> 16) as u16;
                    if !world.is_cfg_active(cid, mf_cfg_id) {
                        push_cfg(view.cfg_expr(mf_cfg_id), &mut blocking_exprs);
                    }
                    if mf.parent_mod_def == cur_mod {
                        break;
                    }
                    cur_mod = mf.parent_mod_def;
                } else {
                    break;
                }
                hops += 1;
            }

            if blocking_exprs.is_empty() {
                // Active in at least one workspace crate target -> file is active!
                return None;
            }
            if inactive_match.is_none() {
                let cfg_expr = blocking_exprs.join("; ");
                let gating_features = extract_cfg_feature_names(&cfg_expr);
                inactive_match = Some(InactiveCfgInfo {
                    crate_name: world.crate_name(cid).to_owned(),
                    cfg_expr,
                    gating_features,
                });
            }
        }
    }

    inactive_match
}

pub(super) fn build_inactive_cfg_hint_diagnostic(info: &InactiveCfgInfo) -> Diagnostic {
    let hint_tail = if !info.gating_features.is_empty() {
        let feat_list = info
            .gating_features
            .iter()
            .map(|f| format!("`{f}`"))
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            "Enable feature {feat_list} via Quick Fix, editor `rsym.cargo.features`, or `.rsym.toml` to activate symbols."
        )
    } else {
        "Configure `cargo.target` or `cargo.features` in `.rsym.toml` or editor settings to activate symbols."
            .to_owned()
    };
    Diagnostic {
        range: Range {
            start: Position {
                line: 0,
                character: 0,
            },
            end: Position {
                line: 0,
                character: 0,
            },
        },
        severity: 4, // Hint (non-intrusive)
        code: Some("inactive-cfg".to_owned()),
        source: "rsym",
        message: format!(
            "File is inactive under the current Cargo config in crate `{}` (gated by `#[cfg({})]`). {hint_tail}",
            info.crate_name, info.cfg_expr
        ),
        related_information: Vec::new(),
        data: None,
    }
}

/// Recompute `#[cfg]`-inactive status for a single open document, updating `inactive_cfg_files`
/// and `inactive_cfg_diags` and returning `(changed, optional_one_time_log_message)`.
pub(super) fn refresh_inactive_cfg_for_doc(
    state: &mut ServerState,
    key: &Path,
) -> (bool, Option<String>) {
    let Some(doc) = state.docs.get(key) else {
        let removed_file = Arc::make_mut(&mut state.inactive_cfg_files)
            .remove(key)
            .is_some();
        state.inactive_cfg_logged.remove(key);
        return (removed_file, None);
    };
    let uri = doc.uri.clone();
    if !is_rust_source_path(&doc.path) {
        let removed = state.inactive_cfg_diags.remove(&uri).is_some()
            | Arc::make_mut(&mut state.inactive_cfg_files)
                .remove(key)
                .is_some();
        return (removed, None);
    }
    let next_info = state
        .engine
        .as_deref()
        .and_then(|eng| detect_inactive_cfg_for_file(eng, key));
    match next_info {
        Some(info) => {
            let prev_same = state.inactive_cfg_files.get(key) == Some(&info);
            if prev_same && state.inactive_cfg_diags.contains_key(&uri) {
                return (false, None);
            }
            let log_msg = if state.inactive_cfg_logged.get(key).map(String::as_str)
                != Some(info.cfg_expr.as_str())
            {
                state
                    .inactive_cfg_logged
                    .insert(key.to_path_buf(), info.cfg_expr.clone());
                Some(format!(
                    "rsym: {} is inactive under the current Cargo config in crate `{}` (gated by #[cfg({})])",
                    doc.path.display(),
                    info.crate_name,
                    info.cfg_expr
                ))
            } else {
                None
            };
            let diag = build_inactive_cfg_hint_diagnostic(&info);
            state.inactive_cfg_diags.insert(uri, vec![diag]);
            Arc::make_mut(&mut state.inactive_cfg_files).insert(key.to_path_buf(), info);
            (true, log_msg)
        }
        None => {
            let removed_diag = state.inactive_cfg_diags.remove(&uri).is_some();
            let removed_info = Arc::make_mut(&mut state.inactive_cfg_files)
                .remove(key)
                .is_some();
            state.inactive_cfg_logged.remove(key);
            (removed_diag || removed_info, None)
        }
    }
}

/// Refresh `#[cfg]`-inactive hints for all currently open documents (e.g. after world swap).
pub(super) fn refresh_all_open_inactive_cfg(connection: &Connection, state: &mut ServerState) {
    let keys: Vec<(PathBuf, String)> = state
        .docs
        .iter()
        .map(|(k, d)| (k.clone(), d.uri.clone()))
        .collect();
    for (key, uri) in keys {
        let (changed, log_msg) = refresh_inactive_cfg_for_doc(state, &key);
        if changed {
            publish_effective_for_uri(connection, state, &uri);
        }
        if let Some(msg) = log_msg {
            let _ = connection
                .sender
                .send(Message::Notification(Notification::new(
                    "window/logMessage".to_owned(),
                    json!({ "type": 3, "message": msg }),
                )));
        }
    }
}

pub(super) fn compute_syntax_diagnostics(src: &str, edition: Edition) -> Vec<Diagnostic> {
    let raw = rsym_resolve::syntax_diagnostics_in_source(src, edition, MAX_SYNTAX_DIAGS_PER_FILE);
    if raw.is_empty() {
        return Vec::new();
    }
    let idx = LineIndex::new(src);
    raw.into_iter()
        .map(|d| Diagnostic {
            range: byte_range_to_lsp(src, &idx, d.byte_start, d.byte_end),
            severity: 1,
            code: Some("syntax-error".to_owned()),
            source: "rsym",
            message: d.message,
            related_information: Vec::new(),
            data: None,
        })
        .collect()
}

pub(super) fn next_syntax_check_wait(
    pending: &FxHashMap<PathBuf, PendingSyntaxCheck>,
) -> Option<Duration> {
    if pending.is_empty() {
        return None;
    }
    let now = Instant::now();
    pending
        .values()
        .map(|entry| entry.due_at.saturating_duration_since(now))
        .min()
}

pub(super) fn dispatch_due_syntax_checks(
    state: &mut ServerState,
    scheduler: &QueryScheduler,
    has_active_requests: bool,
) {
    if !state.syntax_diagnostics_enabled || state.syntax_rt.pending.is_empty() {
        return;
    }
    let now = Instant::now();
    let interactive_busy = has_active_requests
        || state
            .syntax_rt
            .last_interactive_at
            .is_some_and(|t| now.duration_since(t) < SYNTAX_DIAG_INTERACTIVE_DEFER);

    let mut due_keys: Vec<PathBuf> = Vec::new();
    for (k, entry) in &mut state.syntax_rt.pending {
        if entry.due_at <= now {
            if interactive_busy && now.duration_since(entry.scheduled_at) < SYNTAX_DIAG_MAX_DEFER {
                entry.due_at = now + SYNTAX_DIAG_INTERACTIVE_DEFER;
            } else {
                due_keys.push(k.clone());
            }
        }
    }
    for key in due_keys {
        let Some(entry) = state.syntax_rt.pending.remove(&key) else {
            continue;
        };
        let Some(doc) = state.docs.get(&key) else {
            continue;
        };
        let edition = state
            .engine
            .as_ref()
            .map_or(Edition::Edition2021, |eng| eng.file_edition(&doc.path));
        let content_sig = (doc.text.len(), hash64_str(&doc.text), edition);
        if state.syntax_rt.last_checked_sig.get(&key) == Some(&content_sig) {
            continue;
        }
        let doc_ver = state.doc_versions.get(&key).copied().unwrap_or(0);
        let canceled = Arc::new(AtomicBool::new(false));
        if let Some(prev) = state
            .syntax_rt
            .active_cancels
            .insert(key.clone(), Arc::clone(&canceled))
        {
            prev.store(true, Ordering::Relaxed);
        }
        scheduler.push_syntax_check(SyntaxCheckTask {
            root_id: state.root_id,
            key,
            uri: entry.uri,
            doc_ver,
            edition,
            content_sig,
            text: Arc::clone(&doc.text),
            canceled,
        });
    }
}

pub(super) fn is_cargo_diag_stale_for_open_doc(state: &ServerState, uri: &str) -> bool {
    let Some(p) = uri_to_path(uri) else {
        return false;
    };
    let key = canonical_key(&p);
    let Some(doc) = state.docs.get(&key) else {
        return false;
    };
    let cur_ver = state.doc_versions.get(&key).copied().unwrap_or(0);
    let cargo_ver = state
        .cargo_diag_doc_versions
        .get(&key)
        .copied()
        .unwrap_or(0);
    if doc.is_dirty && cur_ver != cargo_ver {
        return true;
    }
    if let Some(&recorded_fp) = state.cargo_diag_fingerprints.get(uri)
        && recorded_fp != (0, 0)
        && (doc.text.len(), hash64_str(&doc.text)) != recorded_fp
    {
        return true;
    }
    false
}

pub(super) fn effective_diagnostics_for_uri(state: &ServerState, uri: &str) -> Vec<Diagnostic> {
    let syntax = state
        .syntax_diags
        .get(uri)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let cargo = state.cargo_diags.get(uri).map(Vec::as_slice).unwrap_or(&[]);
    let inactive = state
        .inactive_cfg_diags
        .get(uri)
        .map(Vec::as_slice)
        .unwrap_or(&[]);

    let doc_state = uri_to_path(uri).and_then(|p| {
        let key = canonical_key(&p);
        let doc = state.docs.get(&key)?;
        let cur_ver = state.doc_versions.get(&key).copied().unwrap_or(0);
        let cargo_ver = state
            .cargo_diag_doc_versions
            .get(&key)
            .copied()
            .unwrap_or(0);
        let fp_stale = state
            .cargo_diag_fingerprints
            .get(uri)
            .copied()
            .is_some_and(|fp| fp != (0, 0) && (doc.text.len(), hash64_str(&doc.text)) != fp);
        let ver_stale = doc.is_dirty && cur_ver != cargo_ver;
        Some((doc.is_dirty, ver_stale || fp_stale))
    });
    let primary = match doc_state {
        Some((_, true)) => {
            // Document content changed after the active Cargo run analyzed it (either unsaved
            // dirty edit or saved before a new Cargo run completed): suppress stale Cargo
            // diagnostics so outdated squiggles do not flash or hide valid syntax errors.
            syntax
        }
        Some((true, false)) => {
            if !syntax.is_empty() {
                syntax
            } else {
                cargo
            }
        }
        _ => {
            if !cargo.is_empty() {
                cargo
            } else {
                syntax
            }
        }
    };
    if inactive.is_empty() {
        return primary.to_vec();
    }
    let mut combined = Vec::with_capacity(primary.len() + inactive.len());
    combined.extend_from_slice(primary);
    combined.extend_from_slice(inactive);
    combined
}

pub(super) fn publish_effective_for_uri(
    connection: &Connection,
    state: &mut ServerState,
    uri: &str,
) {
    let eff = effective_diagnostics_for_uri(state, uri);
    if eff.is_empty() {
        if state.diag_uris.remove(uri) {
            let _ = connection
                .sender
                .send(Message::Notification(Notification::new(
                    "textDocument/publishDiagnostics".to_owned(),
                    PublishDiagnosticsParams {
                        uri: uri.to_owned(),
                        diagnostics: Vec::new(),
                    },
                )));
        }
    } else {
        state.diag_uris.insert(uri.to_owned());
        let _ = connection
            .sender
            .send(Message::Notification(Notification::new(
                "textDocument/publishDiagnostics".to_owned(),
                PublishDiagnosticsParams {
                    uri: uri.to_owned(),
                    diagnostics: eff,
                },
            )));
    }
}

pub(super) fn handle_syntax_check_result(
    connection: &Connection,
    state: &mut ServerState,
    res: SyntaxCheckResult,
) {
    let Some(doc) = state.docs.get(&res.key) else {
        return;
    };
    if doc.uri != res.uri {
        return;
    }
    let cur_ver = state.doc_versions.get(&res.key).copied().unwrap_or(0);
    // Accept the syntax result if EITHER the monotonic doc_ver still matches OR the live
    // document content & edition still match `res.content_sig`. This closes the `didSave` vs
    // index-publication race where `reconcile_docs_after_world_swap` resets `doc_versions[key]`
    // back to 0 (clean) while a syntax check dispatched for the saved content is still in flight!
    let cur_edition = state
        .engine
        .as_ref()
        .map_or(Edition::Edition2021, |eng| eng.file_edition(&doc.path));
    let live_sig = (doc.text.len(), hash64_str(&doc.text), cur_edition);
    let content_matches = live_sig.0 == res.content_sig.0
        && live_sig.1 == res.content_sig.1
        && live_sig.2 == res.content_sig.2;
    if cur_ver != res.doc_ver && !content_matches {
        return;
    }
    state
        .syntax_rt
        .last_checked_sig
        .insert(res.key.clone(), res.content_sig);
    state.syntax_rt.active_cancels.remove(&res.key);
    let is_dirty = doc.is_dirty;
    let had_syntax = state.syntax_diags.contains_key(&res.uri);
    if res.diagnostics.is_empty() {
        if !had_syntax {
            return;
        }
        state.syntax_diags.remove(&res.uri);
    } else {
        state.syntax_diags.insert(res.uri.clone(), res.diagnostics);
    }
    if !is_dirty
        && !is_cargo_diag_stale_for_open_doc(state, &res.uri)
        && state
            .cargo_diags
            .get(&res.uri)
            .is_some_and(|v| !v.is_empty())
    {
        return;
    }
    publish_effective_for_uri(connection, state, &res.uri);
}

pub(super) fn handle_cargo_diagnostics_batch(
    connection: &Connection,
    state: &mut ServerState,
    batch: DiagnosticsBatch,
) {
    state.last_diag_gen = batch.generation;
    state.cargo_diags = batch.per_uri;
    state.cargo_diag_doc_versions = batch.doc_versions_at_start;
    state.cargo_diag_client_versions = batch.client_versions_at_start;
    state.cargo_diag_fingerprints = batch.file_fingerprints;
    state.compiler_quick_fixes = Arc::new(batch.quick_fixes);

    // Build exact per-open-document version bindings for compiler quick fixes so edits
    // (including edits followed by revert or save before the next cargo run) NEVER offer stale fixes,
    // while clean save + world swap (which reconciles `doc_versions[key]` back to 0 without changing
    // document content or `client_version`) preserves valid quick fixes cleanly.
    let mut bindings: FxHashMap<PathBuf, QuickFixDocBinding> = FxHashMap::default();
    let mut normalized_cargo_keys: Vec<PathBuf> = Vec::new();
    for (key, doc) in &state.docs {
        let cur_doc_ver = state.doc_versions.get(key).copied().unwrap_or(0);
        let cur_client_ver = state.client_versions.get(key).copied();
        if let Some(&start_doc_ver) = state.cargo_diag_doc_versions.get(key) {
            let start_client_ver = state
                .cargo_diag_client_versions
                .get(key)
                .copied()
                .unwrap_or(None);
            let reconciled_unchanged = cur_doc_ver == 0
                && !doc.is_dirty
                && cur_client_ver == start_client_ver
                && state
                    .cargo_diag_fingerprints
                    .get(&doc.uri)
                    .copied()
                    .is_some_and(|fp| {
                        fp != (0, 0) && fp == (doc.text.len(), hash64_str(&doc.text))
                    });
            let effective_doc_ver = if reconciled_unchanged {
                normalized_cargo_keys.push(key.clone());
                0
            } else {
                start_doc_ver
            };
            bindings.insert(
                key.clone(),
                QuickFixDocBinding {
                    doc_version: effective_doc_ver,
                    client_version: start_client_ver,
                },
            );
        } else if let Some(&start_client_ver) = state.cargo_diag_client_versions.get(key) {
            // Document was open and clean (`doc_version == 0`) when Cargo started.
            bindings.insert(
                key.clone(),
                QuickFixDocBinding {
                    doc_version: 0,
                    client_version: start_client_ver,
                },
            );
        } else if !doc.is_dirty
            && let Some(&fp) = state.cargo_diag_fingerprints.get(&doc.uri)
            && fp != (0, 0)
            && fp == (doc.text.len(), hash64_str(&doc.text))
        {
            // Document was opened cleanly after Cargo started and matches the analyzed file bytes.
            bindings.insert(
                key.clone(),
                QuickFixDocBinding {
                    doc_version: cur_doc_ver,
                    client_version: cur_client_ver,
                },
            );
        }
    }
    for key in normalized_cargo_keys {
        state.cargo_diag_doc_versions.remove(&key);
    }
    state.compiler_quick_fix_bindings = Arc::new(bindings);

    let mut candidate_uris: FxHashSet<String> = state.diag_uris.clone();
    for uri in state.cargo_diags.keys() {
        candidate_uris.insert(uri.clone());
    }
    for uri in state.syntax_diags.keys() {
        candidate_uris.insert(uri.clone());
    }
    for uri in state.inactive_cfg_diags.keys() {
        candidate_uris.insert(uri.clone());
    }
    for uri in candidate_uris {
        publish_effective_for_uri(connection, state, &uri);
    }
}

#[inline]
fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b >= 0x80
}

/// Skip Rust comments, string literals, raw string literals, and char literals starting at `i`,
/// returning `Some(next_index)` if a non-code token was skipped.
fn skip_rust_non_code(bytes: &[u8], i: usize) -> Option<usize> {
    let n = bytes.len();
    if i >= n {
        return None;
    }
    match bytes[i] {
        b'/' if i + 1 < n && bytes[i + 1] == b'/' => {
            let mut j = i + 2;
            while j < n && bytes[j] != b'\n' {
                j += 1;
            }
            Some(j)
        }
        b'/' if i + 1 < n && bytes[i + 1] == b'*' => {
            let mut j = i + 2;
            let mut depth = 1u32;
            while j + 1 < n && depth > 0 {
                if bytes[j] == b'/' && bytes[j + 1] == b'*' {
                    depth += 1;
                    j += 2;
                } else if bytes[j] == b'*' && bytes[j + 1] == b'/' {
                    depth -= 1;
                    j += 2;
                } else {
                    j += 1;
                }
            }
            Some(j.min(n))
        }
        b'"' => {
            let mut j = i + 1;
            while j < n {
                if bytes[j] == b'\\' {
                    j += 2;
                } else if bytes[j] == b'"' {
                    return Some(j + 1);
                } else {
                    j += 1;
                }
            }
            Some(n)
        }
        b'r' | b'b' | b'c' => {
            if i > 0 && is_ident_byte(bytes[i - 1]) {
                return None;
            }
            let mut j = i;
            if bytes[j] == b'b' || bytes[j] == b'c' {
                j += 1;
                if j < n && bytes[j] == b'"' {
                    return skip_rust_non_code(bytes, j);
                }
                if j < n && bytes[j] == b'\'' && bytes[i] == b'b' {
                    return skip_rust_non_code(bytes, j);
                }
            }
            if j < n && bytes[j] == b'r' {
                let mut k = j + 1;
                let mut hashes = 0usize;
                while k < n && bytes[k] == b'#' {
                    hashes += 1;
                    k += 1;
                }
                if k < n && bytes[k] == b'"' {
                    k += 1;
                    while k < n {
                        if bytes[k] == b'"' {
                            let mut matched = 0usize;
                            while matched < hashes
                                && k + 1 + matched < n
                                && bytes[k + 1 + matched] == b'#'
                            {
                                matched += 1;
                            }
                            if matched == hashes {
                                return Some(k + 1 + hashes);
                            }
                        }
                        k += 1;
                    }
                    return Some(n);
                }
            }
            None
        }
        b'\'' => {
            // Distinguish char literals (`'a'`, `'\n'`, `'🦀'`) from lifetimes (`'a`).
            if i + 1 >= n {
                return None;
            }
            if bytes[i + 1] == b'\\' {
                let mut j = i + 2;
                while j < n && j < i + 16 {
                    if bytes[j] == b'\'' {
                        return Some(j + 1);
                    }
                    if bytes[j] == b'\n' {
                        return None;
                    }
                    j += 1;
                }
                return None;
            }
            // Single UTF-8 scalar followed immediately by `'`.
            if let Ok(rest) = std::str::from_utf8(&bytes[i + 1..])
                && let Some(ch) = rest.chars().next()
            {
                let close = i + 1 + ch.len_utf8();
                if close < n && bytes[close] == b'\'' {
                    return Some(close + 1);
                }
            }
            None
        }
        _ => None,
    }
}

/// Skip a balanced `{ ... }` block (e.g. a const-generic expression `{ 1 < 2 }` inside an `impl`
/// header's `<...>` or `[...]` clause) while respecting Rust comments/strings/chars so inner
/// `<`/`>`/`;` tokens never corrupt outer delimiter tracking.
fn skip_balanced_braces(bytes: &[u8], open_brace: usize) -> usize {
    let n = bytes.len();
    let mut j = open_brace + 1;
    let mut depth = 1u32;
    while j < n && depth > 0 {
        if let Some(next) = skip_rust_non_code(bytes, j) {
            j = next;
            continue;
        }
        match bytes[j] {
            b'{' => depth += 1,
            b'}' => depth -= 1,
            _ => {}
        }
        j += 1;
    }
    j
}

/// Scan a Rust file ONCE (zero AST allocation) to collect candidate `impl ... {` header byte
/// intervals `[impl_start, body_open_brace)` so `format_refs_response` skips syntax-tree builds
/// for hits outside any `impl` header.
pub(super) fn scan_impl_header_spans(src: &str) -> Vec<(u32, u32)> {
    if !src.contains("Self") || !src.contains("impl") {
        return Vec::new();
    }
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut headers = Vec::new();
    let mut i = 0usize;
    while i < n {
        if let Some(next) = skip_rust_non_code(bytes, i) {
            i = next;
            continue;
        }
        if bytes[i] == b'i'
            && i + 4 <= n
            && &bytes[i..i + 4] == b"impl"
            && (i == 0 || !is_ident_byte(bytes[i - 1]))
            && !(i >= 2 && bytes[i - 2] == b'r' && bytes[i - 1] == b'#')
            && (i + 4 == n || !is_ident_byte(bytes[i + 4]))
        {
            let impl_start = i;
            let mut j = i + 4;
            let mut paren = 0u32;
            let mut bracket = 0u32;
            let mut angle = 0u32;
            let mut first_brace: Option<usize> = None;
            let mut body_brace: Option<usize> = None;
            while j < n {
                if let Some(next) = skip_rust_non_code(bytes, j) {
                    j = next;
                    continue;
                }
                match bytes[j] {
                    b'(' => paren += 1,
                    b')' => {
                        if paren == 0 {
                            // E.g. `fn f(x: impl Trait)` closing parameter list.
                            break;
                        }
                        paren -= 1;
                    }
                    b'[' => bracket += 1,
                    b']' => {
                        if bracket == 0 {
                            break;
                        }
                        bracket -= 1;
                    }
                    b'<' => angle += 1,
                    b'>' => {
                        // Ignore `->` and `=>` arrows so return types / match arms don't skew `<...>`.
                        let prev = if j > 0 { bytes[j - 1] } else { 0 };
                        if prev != b'-' && prev != b'=' {
                            angle = angle.saturating_sub(1);
                        }
                    }
                    b';' if paren == 0 && bracket == 0 && angle == 0 => {
                        break;
                    }
                    b'{' => {
                        if first_brace.is_none() {
                            first_brace = Some(j);
                        }
                        if paren == 0 && bracket == 0 && angle == 0 {
                            body_brace = Some(j);
                            break;
                        }
                        // Skip balanced const-generic `{ ... }` block so internal `<`/`>`/`;`
                        // comparisons never corrupt outer `<...>` or `[...]` depth.
                        j = skip_balanced_braces(bytes, j);
                        continue;
                    }
                    _ => {}
                }
                j += 1;
            }
            if let Some(end) = body_brace.or(first_brace) {
                headers.push((impl_start as u32, end as u32));
            }
            i += 4;
            continue;
        }
        i += 1;
    }
    headers
}

pub(super) struct FileImplHeaderCache {
    headers: Vec<(u32, u32)>,
    max_prefix_end: Vec<u32>,
    resolved_headers: FxHashSet<usize>,
}

impl FileImplHeaderCache {
    pub(super) fn from_source(src: &str) -> Self {
        Self::from_headers(scan_impl_header_spans(src))
    }

    pub(super) fn from_headers(headers: Vec<(u32, u32)>) -> Self {
        let mut max_prefix_end = Vec::with_capacity(headers.len());
        let mut cur_max = 0u32;
        for &(_, e) in &headers {
            cur_max = cur_max.max(e);
            max_prefix_end.push(cur_max);
        }
        Self {
            headers,
            max_prefix_end,
            resolved_headers: FxHashSet::default(),
        }
    }

    pub(super) fn enclosing_header_idx(&self, byte_off: u32) -> Option<usize> {
        if self.headers.is_empty() {
            return None;
        }
        let pos = self.headers.partition_point(|&(s, _)| s <= byte_off);
        for idx in (0..pos).rev() {
            let (s, e) = self.headers[idx];
            if byte_off >= s && byte_off < e {
                return Some(idx);
            }
            if self.max_prefix_end[idx] <= byte_off {
                break;
            }
        }
        None
    }
}

/// Cursor directly on `Self` inside an `impl` block (matches rust-analyzer
/// `references::test_self_ty`): returns the `impl`'s self-type + all `Self` in that `impl`.
pub(super) fn try_impl_self_ty_refs_response(path: &Path, src: &str, offset: u32) -> Option<Value> {
    let self_spans = rsym_resolve::collect_impl_self_ty_refs_at_cursor(src, offset)?;
    let uri = path_to_uri(path)?;
    let idx = rsym_store::LineIndex::new(src);
    let locs: Vec<LspLocation> = self_spans
        .into_iter()
        .map(|(bs, bl)| LspLocation {
            uri: uri.clone(),
            range: byte_range_to_lsp(src, &idx, bs, bs.saturating_add(bl)),
        })
        .collect();
    Some(serde_json::to_value(locs).unwrap_or_else(|_| json!([])))
}

pub(super) fn format_refs_response(
    snap: &QuerySnapshot,
    report: &rsym_resolve::RefsReport,
    include_decl: bool,
    line_cache: &mut EphemeralLineCache,
) -> Value {
    let mut locs = Vec::with_capacity(report.hits.len() + 1);
    let mut seen_locs: FxHashSet<(String, Position, Position)> = FxHashSet::default();
    if include_decl
        && let Some(t) = &report.target
        && let Some(loc) = def_to_name_location(snap, t, line_cache)
    {
        seen_locs.insert((loc.uri.clone(), loc.range.start, loc.range.end));
        locs.push(loc);
    }
    let ident_utf16_len = report
        .target
        .as_ref()
        .map_or(1, |t| t.name.encode_utf16().count() as u32);
    let include_impl_self_ty = report
        .target
        .as_ref()
        .is_some_and(|t| matches!(t.kind.as_str(), "struct" | "enum" | "union"));
    // Cache per-file `impl` header spans & already-collected `impl` blocks within this single
    // `format_refs_response` call so we never re-parse a file's syntax tree for every hit.
    let mut file_impl_cache: FxHashMap<String, FileImplHeaderCache> = FxHashMap::default();
    for h in &report.hits {
        let hit_path = Path::new(&h.file);
        if (!snap.stale_disk_files.is_empty() || !snap.stale_crate_dirs.is_empty())
            && !snap
                .open_texts
                .contains_key(&canonical_key_tolerant(hit_path))
            && is_stale_disk_path(snap, &h.file)
        {
            continue;
        }
        if let Some(uri) = path_to_uri(hit_path) {
            let mut extra_self_locs: Vec<LspLocation> = Vec::new();
            let (start, end) = if let Some((text, idx)) = line_cache.get_or_load(&h.file) {
                let byte_off_opt = if h.byte_len > 0 {
                    Some(h.byte_start)
                } else {
                    idx.offset(h.line, h.col)
                };
                if let Some(byte_off) = byte_off_opt {
                    if include_impl_self_ty
                        && matches!(h.context.as_str(), "type" | "path" | "impl")
                    {
                        let entry = file_impl_cache
                            .entry(h.file.clone())
                            .or_insert_with(|| FileImplHeaderCache::from_source(text));
                        if let Some(header_idx) = entry.enclosing_header_idx(byte_off)
                            && !entry.resolved_headers.contains(&header_idx)
                        {
                            let self_tokens =
                                rsym_resolve::collect_impl_self_ty_tokens_for_header_hit(
                                    text, byte_off,
                                );
                            if !self_tokens.is_empty() {
                                entry.resolved_headers.insert(header_idx);
                                for (ss, sl) in self_tokens {
                                    extra_self_locs.push(LspLocation {
                                        uri: uri.clone(),
                                        range: byte_range_to_lsp(
                                            text,
                                            idx,
                                            ss,
                                            ss.saturating_add(sl),
                                        ),
                                    });
                                }
                            }
                        }
                    }
                    let (sl, sc) = idx.utf16_line_col(text, byte_off);
                    let (el, ec) = if h.byte_len > 0 {
                        idx.utf16_line_col(text, byte_off.saturating_add(h.byte_len))
                    } else {
                        (sl, sc.saturating_add(ident_utf16_len))
                    };
                    (
                        Position {
                            line: sl,
                            character: sc,
                        },
                        Position {
                            line: el,
                            character: ec,
                        },
                    )
                } else {
                    let line0 = h.line.saturating_sub(1);
                    let col0 = h.col.saturating_sub(1);
                    (
                        Position {
                            line: line0,
                            character: col0,
                        },
                        Position {
                            line: line0,
                            character: col0.saturating_add(ident_utf16_len),
                        },
                    )
                }
            } else {
                let line0 = h.line.saturating_sub(1);
                let col0 = h.col.saturating_sub(1);
                (
                    Position {
                        line: line0,
                        character: col0,
                    },
                    Position {
                        line: line0,
                        character: col0.saturating_add(ident_utf16_len),
                    },
                )
            };
            if seen_locs.insert((uri.clone(), start, end)) {
                locs.push(crate::proto::LspLocation {
                    uri,
                    range: Range { start, end },
                });
            }
            for ex in extra_self_locs {
                if seen_locs.insert((ex.uri.clone(), ex.range.start, ex.range.end)) {
                    locs.push(ex);
                }
            }
        }
    }
    serde_json::to_value(locs).unwrap_or_else(|_| json!([]))
}

pub(super) fn format_incoming_calls_response(
    snap: &QuerySnapshot,
    calls: &[rsym_resolve::IncomingCall],
    line_cache: &mut EphemeralLineCache,
) -> Value {
    let out: Vec<CallHierarchyIncomingCall> = calls
        .iter()
        .filter_map(|c| {
            let from = def_to_call_hierarchy_item(snap, &c.caller, line_cache)?;
            let from_ranges: Vec<Range> = c
                .call_sites
                .iter()
                .filter_map(|s| loc_to_lsp(snap, s, line_cache).map(|l| l.range))
                .collect();
            Some(CallHierarchyIncomingCall { from, from_ranges })
        })
        .collect();
    serde_json::to_value(out).unwrap_or_else(|_| json!([]))
}

pub(super) fn loc_to_lsp(
    snap: &QuerySnapshot,
    loc: &rsym_resolve::Location,
    line_cache: &mut EphemeralLineCache,
) -> Option<LspLocation> {
    let uri = path_to_uri(Path::new(&loc.file))?;
    if let Some((text, idx)) = line_cache.get_or_load(&loc.file) {
        return Some(LspLocation {
            uri,
            range: byte_range_to_lsp(
                text,
                idx,
                loc.byte_start,
                loc.byte_start.saturating_add(loc.byte_len),
            ),
        });
    }
    let key = canonical_key(Path::new(&loc.file));
    let overlay_src = snap.open_texts.get(&key).map(|s| s.as_ref());
    nav_location_to_lsp_with_src(loc, overlay_src)
}

pub(super) fn origin_token_range(
    path: &Path,
    byte_offset: u32,
    line_cache: &mut EphemeralLineCache,
) -> Option<Range> {
    let key_str = canonical_key(path).to_string_lossy().into_owned();
    let (text, idx) = line_cache.get_or_load(&key_str)?;
    let (bs, be) = rsym_resolve::token_byte_span_at(text, byte_offset)?;
    Some(byte_range_to_lsp(text, idx, bs, be))
}

pub(super) fn def_selection_range(
    loc: &LspLocation,
    nav_loc: &rsym_resolve::Location,
    name: &str,
    kind: &str,
    local_def: u32,
    line_cache: &mut EphemeralLineCache,
) -> Range {
    // Keep exact span for locals, generic type params, synthetic tuple fields, and whole-file crate/module targets.
    if kind == "local"
        || kind == "type_param"
        || kind == "crate"
        || local_def >= u32::MAX - 2
        || name.is_empty()
    {
        return loc.range;
    }
    if let Some((text, idx)) = line_cache.get_or_load(&nav_loc.file) {
        // Whole-file external module jump (`byte_start == 0` covering the file) stays full-file.
        if kind == "mod"
            && nav_loc.byte_start == 0
            && (nav_loc.byte_len == 0
                || nav_loc.byte_len as usize >= text.trim_end().len().saturating_sub(2))
        {
            return loc.range;
        }
        let span_opt = if kind == "impl" {
            rsym_resolve::find_impl_self_ty_byte_span(
                text,
                nav_loc.byte_start,
                nav_loc.byte_len,
                name,
            )
        } else {
            rsym_resolve::find_def_name_byte_span(text, nav_loc.byte_start, nav_loc.byte_len, name)
        };
        if let Some((ns, ne)) = span_opt {
            return clamp_selection_range(loc.range, byte_range_to_lsp(text, idx, ns, ne)).1;
        }
    }
    loc.range
}

pub(super) fn loc_narrowed_to_name(
    snap: &QuerySnapshot,
    nav_loc: &rsym_resolve::Location,
    name: &str,
    kind: &str,
    local_def: u32,
    line_cache: &mut EphemeralLineCache,
) -> Option<LspLocation> {
    let loc = loc_to_lsp(snap, nav_loc, line_cache)?;
    let sel = def_selection_range(&loc, nav_loc, name, kind, local_def, line_cache);
    Some(LspLocation {
        uri: loc.uri,
        range: sel,
    })
}

#[cold]
#[inline(never)]
pub(super) fn is_stale_disk_path_slow(snap: &QuerySnapshot, file: &str) -> bool {
    let key = canonical_key_tolerant(Path::new(file));
    if snap.stale_disk_files.contains(&key) {
        return true;
    }
    snap.stale_crate_dirs.iter().any(|dir| key.starts_with(dir))
}

#[inline]
pub(super) fn is_stale_disk_path(snap: &QuerySnapshot, file: &str) -> bool {
    if snap.stale_disk_files.is_empty() && snap.stale_crate_dirs.is_empty() {
        return false;
    }
    is_stale_disk_path_slow(snap, file)
}

#[inline]
pub(super) fn is_stale_disk_def(snap: &QuerySnapshot, def: &ResolvedDef) -> bool {
    if snap.stale_disk_files.is_empty() && snap.stale_crate_dirs.is_empty() {
        return false;
    }
    if is_overlay_def(def.local_def)
        || def.local_def == u32::MAX
        || matches!(def.kind.as_str(), "local" | "primitive" | "type_param")
    {
        return false;
    }
    is_stale_disk_path_slow(snap, &def.location.file)
}

#[cold]
#[inline(never)]
pub(super) fn is_stale_disk_completion_item(
    snap: &QuerySnapshot,
    engine: &NavEngine,
    it: &rsym_resolve::CompletionCandidate,
) -> bool {
    let Some(gid) = it.def_id else {
        return false;
    };
    if is_overlay_def(gid.local_def) || gid.local_def == u32::MAX {
        return false;
    }
    if let Some(shard) = engine.cache().get_shard(gid.crate_id) {
        let view = shard.view();
        if let Some(rec) = view.defs().get(gid.local_def as usize) {
            let fp = view.file_path(rec.file_id);
            if !fp.is_empty() && is_stale_disk_path(snap, fp) {
                return true;
            }
        }
    }
    false
}

pub(super) fn def_to_name_location(
    snap: &QuerySnapshot,
    def: &ResolvedDef,
    line_cache: &mut EphemeralLineCache,
) -> Option<LspLocation> {
    if is_stale_disk_def(snap, def) {
        return None;
    }
    loc_narrowed_to_name(
        snap,
        &def.location,
        &def.name,
        &def.kind,
        def.local_def,
        line_cache,
    )
}

pub(super) fn def_to_location_link(
    snap: &QuerySnapshot,
    def: &ResolvedDef,
    origin_selection_range: Option<Range>,
    line_cache: &mut EphemeralLineCache,
) -> Option<LspLocationLink> {
    if is_stale_disk_def(snap, def) {
        return None;
    }
    let loc = loc_to_lsp(snap, &def.location, line_cache)?;
    let sel = def_selection_range(
        &loc,
        &def.location,
        &def.name,
        &def.kind,
        def.local_def,
        line_cache,
    );
    let (target_range, target_selection_range) = clamp_selection_range(loc.range, sel);
    Some(LspLocationLink {
        origin_selection_range,
        target_uri: loc.uri,
        target_range,
        target_selection_range,
    })
}

pub(super) fn impl_selection_range(
    loc: &LspLocation,
    imp: &rsym_resolve::ImplInfo,
    line_cache: &mut EphemeralLineCache,
) -> Range {
    // Derived trait impls already point directly at the exact `#[derive(...)]` trait token span.
    if imp.signature.ends_with("/* derived */") {
        return loc.range;
    }
    if let Some((text, idx)) = line_cache.get_or_load(&imp.location.file) {
        let span_opt = if imp.signature.trim_start().starts_with("impl") {
            rsym_resolve::find_impl_self_ty_byte_span(
                text,
                imp.location.byte_start,
                imp.location.byte_len,
                &imp.self_type,
            )
        } else {
            // Method override or derived struct item: extract declared identifier name.
            let name = imp
                .signature
                .split('(')
                .next()
                .and_then(|lhs| lhs.split_whitespace().last())
                .map(|s| s.split('<').next().unwrap_or(s))
                .unwrap_or(&imp.self_type);
            rsym_resolve::find_def_name_byte_span(
                text,
                imp.location.byte_start,
                imp.location.byte_len,
                name,
            )
        };
        if let Some((ns, ne)) = span_opt {
            return clamp_selection_range(loc.range, byte_range_to_lsp(text, idx, ns, ne)).1;
        }
    }
    loc.range
}

pub(super) fn impl_to_name_location(
    snap: &QuerySnapshot,
    imp: &rsym_resolve::ImplInfo,
    line_cache: &mut EphemeralLineCache,
) -> Option<LspLocation> {
    if (!snap.stale_disk_files.is_empty() || !snap.stale_crate_dirs.is_empty())
        && !snap
            .open_texts
            .contains_key(&canonical_key_tolerant(Path::new(&imp.location.file)))
        && is_stale_disk_path(snap, &imp.location.file)
    {
        return None;
    }
    let loc = loc_to_lsp(snap, &imp.location, line_cache)?;
    let sel = impl_selection_range(&loc, imp, line_cache);
    Some(LspLocation {
        uri: loc.uri,
        range: sel,
    })
}

pub(super) fn impl_to_location_link(
    snap: &QuerySnapshot,
    imp: &rsym_resolve::ImplInfo,
    origin_selection_range: Option<Range>,
    line_cache: &mut EphemeralLineCache,
) -> Option<LspLocationLink> {
    if (!snap.stale_disk_files.is_empty() || !snap.stale_crate_dirs.is_empty())
        && !snap
            .open_texts
            .contains_key(&canonical_key_tolerant(Path::new(&imp.location.file)))
        && is_stale_disk_path(snap, &imp.location.file)
    {
        return None;
    }
    let loc = loc_to_lsp(snap, &imp.location, line_cache)?;
    let sel = impl_selection_range(&loc, imp, line_cache);
    let (target_range, target_selection_range) = clamp_selection_range(loc.range, sel);
    Some(LspLocationLink {
        origin_selection_range,
        target_uri: loc.uri,
        target_range,
        target_selection_range,
    })
}

pub(super) fn parse_params<T: serde::de::DeserializeOwned>(
    params: Value,
) -> Result<T, (ErrorCode, String)> {
    serde_json::from_value(params)
        .map_err(|e| (ErrorCode::InvalidParams, format!("invalid params: {e}")))
}

pub(super) fn canonical_key(path: &Path) -> PathBuf {
    canonical_key_tolerant(path)
}

/// Canonicalize `path`, walking up to the deepest existing ancestor when `path` itself does not
/// yet exist on disk (e.g. unsaved new files opened under a symlinked root such as `/tmp` vs
/// `/private/tmp` on macOS). Ensures `didOpen`/`didChange`/root-migration keys always align with
/// canonical workspace roots before and after saving!
pub(super) fn canonical_key_tolerant(path: &Path) -> PathBuf {
    if let Ok(canon) = fs::canonicalize(path) {
        return canonicalize_clean(&canon);
    }
    let mut missing: Vec<std::ffi::OsString> = Vec::new();
    let mut cur = path;
    while let Some(name) = cur.file_name() {
        missing.push(name.to_os_string());
        let Some(parent) = cur.parent() else {
            break;
        };
        if parent.as_os_str().is_empty() {
            break;
        }
        if let Ok(canon_parent) = fs::canonicalize(parent) {
            let mut resolved = canonicalize_clean(&canon_parent);
            for comp in missing.into_iter().rev() {
                resolved.push(comp);
            }
            return resolved;
        }
        cur = parent;
    }
    canonicalize_clean(path)
}

pub(super) fn resolve_doc_pos(
    snap: &QuerySnapshot,
    uri: &str,
    pos: Position,
    line_cache: &mut EphemeralLineCache,
) -> Option<(PathBuf, Arc<str>, u32)> {
    let path = uri_to_path(uri)?;
    let key = canonical_key(&path);
    let key_str = key.to_string_lossy().into_owned();
    let (src, byte_offset) = if let Some((text, idx)) = line_cache.get_or_load(&key_str) {
        let off = idx.offset_from_utf16(text, pos.line, pos.character)?;
        (Arc::clone(text), off)
    } else {
        let src: Arc<str> = if let Some(buf) = snap.open_texts.get(&key) {
            Arc::clone(buf)
        } else {
            Arc::from(fs::read_to_string(&path).ok()?)
        };
        let line_idx = LineIndex::new(&src);
        let byte_offset = line_idx.offset_from_utf16(&src, pos.line, pos.character)?;
        line_cache.insert_loaded(key_str, Arc::clone(&src), line_idx);
        (src, byte_offset)
    };
    Some((path, src, byte_offset))
}

pub(super) fn def_to_call_hierarchy_item(
    snap: &QuerySnapshot,
    def: &ResolvedDef,
    line_cache: &mut EphemeralLineCache,
) -> Option<CallHierarchyItem> {
    if is_stale_disk_def(snap, def) {
        return None;
    }
    let loc = loc_to_lsp(snap, &def.location, line_cache)?;
    let raw_selection = if let Some((text, idx)) = line_cache.get_or_load(&def.location.file)
        && let Some((name_s, name_e)) = rsym_resolve::find_def_name_byte_span(
            text,
            def.location.byte_start,
            def.location.byte_len,
            &def.name,
        ) {
        byte_range_to_lsp(text, idx, name_s, name_e)
    } else {
        let mut raw_end = Position {
            line: loc.range.start.line,
            character: loc
                .range
                .start
                .character
                .saturating_add(def.name.encode_utf16().count() as u32),
        };
        if let Some((text, idx)) = line_cache.get_or_load(&def.location.file)
            && let Some(line_end_off) = idx.offset_from_utf16(text, loc.range.start.line, u32::MAX)
        {
            let (el, ec) = idx.utf16_line_col(text, line_end_off);
            raw_end = raw_end.min(Position {
                line: el,
                character: ec,
            });
        }
        Range {
            start: loc.range.start,
            end: raw_end,
        }
    };
    let (range, selection_range) = clamp_selection_range(loc.range, raw_selection);
    let name = if def.name.is_empty() {
        "<unnamed>".to_owned()
    } else {
        def.name.clone()
    };
    let doc_ver = snap
        .doc_versions
        .get(&canonical_key(Path::new(&def.location.file)))
        .copied()
        .unwrap_or(0);
    let detail = if !def.signature.is_empty() {
        def.signature.clone()
    } else {
        format!("{}::{}", def.crate_name, def.module_path)
    };
    Some(CallHierarchyItem {
        name,
        kind: def_kind_to_lsp_symbol_kind(&def.kind),
        detail: Some(detail),
        uri: loc.uri,
        range,
        selection_range,
        data: Some(json!({
            "worldGen": snap.world_gen,
            "overlayGen": snap.overlay_gen,
            "docVersion": doc_ver,
            "crateId": def.crate_id,
            "localDef": def.local_def,
            "expectedName": def.name,
            "expectedKind": def.kind,
            "byteStart": def.location.byte_start
        })),
    })
}

pub(super) enum CallHierarchyTarget {
    Def(GlobalDefId),
    RawOffset(PathBuf, u32),
    Stale,
}

pub(super) fn resolve_call_hierarchy_item(
    snap: &QuerySnapshot,
    engine: &NavEngine,
    item: &CallHierarchyItem,
    overlay: Option<&DirtyOverlay>,
) -> CallHierarchyTarget {
    if let Some(data) = item.data.as_ref() {
        let Some(item_world_gen) = data.get("worldGen").and_then(Value::as_u64) else {
            return CallHierarchyTarget::Stale;
        };
        if item_world_gen != snap.world_gen {
            return CallHierarchyTarget::Stale;
        }
        let cur_doc_ver = uri_to_path(&item.uri)
            .and_then(|p| snap.doc_versions.get(&canonical_key(&p)).copied())
            .unwrap_or(0);
        if data.get("docVersion").and_then(Value::as_u64) != Some(cur_doc_ver) {
            return CallHierarchyTarget::Stale;
        }
        let Some(crate_id) = data.get("crateId").and_then(Value::as_u64) else {
            return CallHierarchyTarget::Stale;
        };
        let Some(local_def) = data.get("localDef").and_then(Value::as_u64) else {
            return CallHierarchyTarget::Stale;
        };
        let gid = GlobalDefId {
            crate_id: crate_id as u16,
            local_def: local_def as u32,
        };
        if gid.local_def == rsym_resolve::NESTED_FN_LOCAL_DEF {
            return match call_item_to_target(item) {
                Some((path, off)) => CallHierarchyTarget::RawOffset(path, off),
                None => CallHierarchyTarget::Stale,
            };
        }
        if is_overlay_def(gid.local_def)
            && data.get("overlayGen").and_then(Value::as_u64) != Some(snap.overlay_gen)
        {
            return CallHierarchyTarget::Stale;
        }
        let expected_name = data
            .get("expectedName")
            .and_then(Value::as_str)
            .unwrap_or(item.name.as_str());
        if !engine.validate_def_identity(gid, expected_name, overlay) {
            return CallHierarchyTarget::Stale;
        }
        return CallHierarchyTarget::Def(gid);
    }
    match call_item_to_target(item) {
        Some((path, off)) => CallHierarchyTarget::RawOffset(path, off),
        None => CallHierarchyTarget::Stale,
    }
}

pub(super) fn find_param_location_in_fn_def(
    def: &ResolvedDef,
    param_name: &str,
    line_cache: &mut EphemeralLineCache,
) -> Option<LspLocation> {
    let uri = path_to_uri(Path::new(&def.location.file))?;
    let (text, idx) = line_cache.get_or_load(&def.location.file)?;
    let (bs, be) = rsym_resolve::find_fn_param_name_byte_span(
        text,
        def.location.byte_start,
        def.location.byte_len,
        param_name,
    )?;
    Some(LspLocation {
        uri,
        range: byte_range_to_lsp(text, idx, bs, be),
    })
}

pub(super) fn find_owning_cargo_toml(file: &Path) -> Option<PathBuf> {
    let mut fallback: Option<PathBuf> = None;
    let mut cur = file.parent();
    for _ in 0..16 {
        let dir = cur?;
        let candidate = dir.join("Cargo.toml");
        if candidate.is_file() {
            if let Ok(text) = fs::read_to_string(&candidate)
                && text.contains("[package]")
            {
                return Some(candidate);
            }
            if fallback.is_none() {
                fallback = Some(candidate);
            }
        }
        cur = dir.parent();
    }
    fallback
}

pub(super) fn call_item_to_target(item: &CallHierarchyItem) -> Option<(PathBuf, u32)> {
    let path = uri_to_path(&item.uri)?;
    if let Some(bs) = item
        .data
        .as_ref()
        .and_then(|d| d.get("byteStart"))
        .and_then(Value::as_u64)
    {
        return Some((path, bs as u32));
    }
    let src = fs::read_to_string(&path).ok()?;
    let idx = LineIndex::new(&src);
    let off = idx.offset_from_utf16(
        &src,
        item.selection_range.start.line,
        item.selection_range.start.character,
    )?;
    Some((path, off))
}
