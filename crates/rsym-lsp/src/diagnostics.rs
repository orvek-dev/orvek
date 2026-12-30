//! Lock-isolated, single-flight `cargo check --message-format=json` diagnostics bridge.
//!
//! Runs `cargo check` into a dedicated `--target-dir <ws>/target/rsym-check` so it never
//! contends with the user's terminal `cargo build` / `cargo test`, cancels superseded runs
//! cleanly on new saves, and releases all child-process memory immediately upon completion.

use std::ffi::OsString;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use crossbeam_channel::Sender;
use rsym_index::CargoConfig;
use rsym_store::hash64_str;
use rustc_hash::{FxHashMap, FxHashSet};
use serde::Deserialize;

use crate::config::EffectiveCargoConfig;
use crate::proto::{
    Diagnostic, DiagnosticRelatedInformation, LspLocation, Position, Range, path_to_uri,
};

const MAX_QUICK_FIX_BYTES: usize = 256 * 1024;
/// Trailing debounce before spawning `cargo check`/`clippy` so save + watcher echoes coalesce
/// into a single Cargo invocation without killing and restarting a just-started process.
pub(crate) const DIAG_TRAILING_DEBOUNCE: Duration = Duration::from_millis(280);

/// Single verified replacement span extracted from `cargo check` / `cargo clippy` JSON output.
#[derive(Debug, Clone)]
pub struct CompilerFixEdit {
    pub range: Range,
    pub new_text: String,
    /// Exact original text at `range` on disk when the diagnostic ran (prevents stale edits).
    pub expected_original: String,
}

/// Complete, same-file `MachineApplicable` quick fix emitted by `rustc` / `clippy`.
#[derive(Debug, Clone)]
pub struct CompilerQuickFix {
    pub title: String,
    pub diag_range: Range,
    /// Exact `(byte_len, hash64)` content fingerprint of the file when this diagnostic ran
    /// (prevents offering stale fixes when edits elsewhere in the file invalidate the diagnostic).
    pub content_fingerprint: (usize, u64),
    pub edits: Vec<CompilerFixEdit>,
}

#[derive(Debug)]
pub struct DiagnosticsBatch {
    pub root_id: u64,
    pub generation: u64,
    pub per_uri: FxHashMap<String, Vec<Diagnostic>>,
    pub quick_fixes: FxHashMap<String, Vec<CompilerQuickFix>>,
    /// Exact `(byte_len, hash64)` content fingerprints of files on disk when Cargo diagnostics ran.
    pub file_fingerprints: FxHashMap<String, (usize, u64)>,
    /// Per-open-document monotonic versions observed when this Cargo run was triggered,
    /// used to suppress stale Cargo diagnostics on dirty documents edited after trigger time.
    pub doc_versions_at_start: FxHashMap<PathBuf, u64>,
    /// Per-open-document LSP client versions observed when this Cargo run was triggered,
    /// used to bind compiler quick fixes to the exact client document version.
    pub client_versions_at_start: FxHashMap<PathBuf, Option<i32>>,
}

/// Build the argument vector for lock-isolated `cargo check` / `cargo clippy`, propagating the
/// resolved [`EffectiveCargoConfig`] (`--target`, `--all-features`, `--no-default-features`,
/// `--features`) — including `--features auto` upgrades — while avoiding flag duplication with
/// explicit `RSYM_CHECK_ARGS`.
pub(crate) fn build_cargo_check_args_effective(
    check_cmd: &str,
    target_dir: &Path,
    effective_cfg: &EffectiveCargoConfig,
    extra_args: Option<&str>,
) -> Vec<OsString> {
    let extra_tokens: Vec<&str> = extra_args
        .map(|s| s.split_whitespace().collect())
        .unwrap_or_default();
    let extra_has_target = extra_tokens
        .iter()
        .any(|t| *t == "--target" || t.starts_with("--target="));
    let extra_has_features = extra_tokens.iter().any(|t| {
        matches!(
            *t,
            "--all-features" | "--no-default-features" | "--features" | "-F"
        ) || t.starts_with("--features=")
    });

    let mut args: Vec<OsString> = vec![
        OsString::from(check_cmd),
        OsString::from("--workspace"),
        OsString::from("--all-targets"),
        OsString::from("--message-format=json"),
        OsString::from("--quiet"),
        OsString::from("--target-dir"),
        target_dir.as_os_str().to_os_string(),
    ];

    effective_cfg.push_cargo_check_args(&mut args, extra_has_target, extra_has_features);

    for tok in extra_tokens {
        args.push(OsString::from(tok));
    }
    args
}

/// Convenience wrapper for unit tests constructing args from a raw [`CargoConfig`].
#[cfg(test)]
pub(crate) fn build_cargo_check_args(
    check_cmd: &str,
    target_dir: &Path,
    cargo_cfg: &CargoConfig,
    extra_args: Option<&str>,
) -> Vec<OsString> {
    let eff = EffectiveCargoConfig::from_cargo_config_only(cargo_cfg);
    build_cargo_check_args_effective(check_cmd, target_dir, &eff, extra_args)
}

/// Manages single-flight background `cargo check` / `cargo clippy` execution with a 280 ms
/// trailing debounce and atomic generation cancellation.
pub struct DiagnosticsRunner {
    root_id: u64,
    ws_root: PathBuf,
    target_dir: PathBuf,
    enabled: bool,
    check_cmd: String,
    effective_cfg: EffectiveCargoConfig,
    debounce: Duration,
    generation: Arc<AtomicU64>,
    debounce_wake: Arc<(Mutex<u64>, Condvar)>,
    active_child: Arc<Mutex<Option<(u64, Child)>>>,
    last_error_log: Arc<Mutex<Option<Instant>>>,
}

impl DiagnosticsRunner {
    pub fn new(ws_root: PathBuf, enabled: bool) -> Self {
        let cmd = resolve_default_check_cmd();
        Self::with_command_and_config(ws_root, enabled, &cmd, CargoConfig::default())
    }

    pub fn with_command(ws_root: PathBuf, enabled: bool, check_cmd: &str) -> Self {
        Self::with_command_and_config(ws_root, enabled, check_cmd, CargoConfig::default())
    }

    pub fn with_command_and_config(
        ws_root: PathBuf,
        enabled: bool,
        check_cmd: &str,
        cargo_cfg: CargoConfig,
    ) -> Self {
        let eff = EffectiveCargoConfig::from_requested(&ws_root, &cargo_cfg);
        Self::with_root_and_effective_config(0, ws_root, enabled, check_cmd, eff)
    }

    pub fn with_root_and_effective_config(
        root_id: u64,
        ws_root: PathBuf,
        enabled: bool,
        check_cmd: &str,
        effective_cfg: EffectiveCargoConfig,
    ) -> Self {
        let target_dir = ws_root.join("target").join("rsym-check");
        let normalized = normalize_check_cmd(check_cmd);
        Self {
            root_id,
            ws_root,
            target_dir,
            enabled,
            check_cmd: normalized,
            effective_cfg,
            debounce: DIAG_TRAILING_DEBOUNCE,
            generation: Arc::new(AtomicU64::new(0)),
            debounce_wake: Arc::new((Mutex::new(0), Condvar::new())),
            active_child: Arc::new(Mutex::new(None)),
            last_error_log: Arc::new(Mutex::new(None)),
        }
    }

    #[cfg(test)]
    pub(crate) fn with_debounce(mut self, debounce: Duration) -> Self {
        self.debounce = debounce;
        self
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
        if !enabled {
            self.cancel_active();
        }
    }

    pub fn check_cmd(&self) -> &str {
        &self.check_cmd
    }

    pub fn set_check_cmd(&mut self, check_cmd: &str) {
        self.check_cmd = normalize_check_cmd(check_cmd);
    }

    pub fn set_cargo_cfg(&mut self, cargo_cfg: CargoConfig) {
        self.effective_cfg = EffectiveCargoConfig::from_requested(&self.ws_root, &cargo_cfg);
    }

    pub fn set_effective_cargo_cfg(&mut self, effective_cfg: EffectiveCargoConfig) {
        self.effective_cfg = effective_cfg;
    }

    pub fn latest_requested_generation(&self) -> u64 {
        self.generation.load(Ordering::SeqCst)
    }

    /// Trigger a debounced single-flight `cargo check` / `cargo clippy`, killing any superseded in-flight run.
    pub fn trigger(&self, tx: Sender<DiagnosticsBatch>) {
        let _ = self.trigger_with_doc_state(tx, FxHashMap::default(), FxHashMap::default());
    }

    /// Trigger a debounced single-flight `cargo check` / `cargo clippy` capturing open document versions
    /// so stale batches can be suppressed on documents edited after this trigger.
    pub fn trigger_with_doc_versions(
        &self,
        tx: Sender<DiagnosticsBatch>,
        doc_versions_at_start: FxHashMap<PathBuf, u64>,
    ) -> Option<u64> {
        self.trigger_with_doc_state(tx, doc_versions_at_start, FxHashMap::default())
    }

    /// Trigger a debounced single-flight `cargo check` / `cargo clippy` capturing both server monotonic
    /// and LSP client document versions so stale diagnostics and quick fixes are strictly rejected.
    pub fn trigger_with_doc_state(
        &self,
        tx: Sender<DiagnosticsBatch>,
        doc_versions_at_start: FxHashMap<PathBuf, u64>,
        client_versions_at_start: FxHashMap<PathBuf, Option<i32>>,
    ) -> Option<u64> {
        if !self.enabled {
            return None;
        }
        let run_gen = self.generation.fetch_add(1, Ordering::SeqCst) + 1;
        // Wake any earlier debounced waiter so it exits immediately without spawning Cargo.
        if let Ok(mut guard) = self.debounce_wake.0.lock() {
            *guard = run_gen;
            self.debounce_wake.1.notify_all();
        }
        // Kill any previous in-flight `cargo check` immediately (outside the mutex) so we never pile up CPU/RAM.
        let prev_child = self
            .active_child
            .lock()
            .ok()
            .and_then(|mut guard| guard.take().map(|(_, c)| c));
        if let Some(mut old) = prev_child {
            let _ = old.kill();
            std::thread::spawn(move || {
                let _ = old.wait();
            });
        }

        let root_id = self.root_id;
        let ws_root = self.ws_root.clone();
        let target_dir = self.target_dir.clone();
        let check_cmd = self.check_cmd.clone();
        let effective_cfg = self.effective_cfg.clone();
        let debounce = self.debounce;
        let gen_counter = Arc::clone(&self.generation);
        let debounce_wake = Arc::clone(&self.debounce_wake);
        let active_child = Arc::clone(&self.active_child);
        let last_error_log = Arc::clone(&self.last_error_log);

        std::thread::Builder::new()
            .name("rsym-diag".into())
            .spawn(move || {
                if !debounce.is_zero() {
                    let deadline = Instant::now() + debounce;
                    if let Ok(mut guard) = debounce_wake.0.lock() {
                        while *guard == run_gen {
                            let rem = deadline.saturating_duration_since(Instant::now());
                            if rem.is_zero() {
                                break;
                            }
                            let Ok((g, _)) = debounce_wake.1.wait_timeout(guard, rem) else {
                                return;
                            };
                            guard = g;
                        }
                    }
                    if gen_counter.load(Ordering::SeqCst) != run_gen {
                        return;
                    }
                }

                let log_diag_error = |msg: &str| {
                    let should_log = if let Ok(mut guard) = last_error_log.lock() {
                        let now = Instant::now();
                        if guard.is_none_or(|t| now.duration_since(t) >= Duration::from_secs(30)) {
                            *guard = Some(now);
                            true
                        } else {
                            false
                        }
                    } else {
                        true
                    };
                    if should_log {
                        eprintln!("rsym-lsp: {msg}");
                    }
                };

                let extra = std::env::var("RSYM_CHECK_ARGS").ok();
                let args = build_cargo_check_args_effective(
                    &check_cmd,
                    &target_dir,
                    &effective_cfg,
                    extra.as_deref(),
                );
                let mut cmd = Command::new("cargo");
                cmd.current_dir(&ws_root).args(args);

                cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
                let mut child = match cmd.spawn() {
                    Ok(c) => c,
                    Err(e) => {
                        log_diag_error(&format!(
                            "failed to spawn `cargo {check_cmd}` for diagnostics: {e}"
                        ));
                        return;
                    }
                };
                let Some(stdout) = child.stdout.take() else {
                    let _ = child.kill();
                    let _ = child.wait();
                    return;
                };
                let stderr_handle = child.stderr.take().map(|mut stderr| {
                    std::thread::spawn(move || {
                        let mut snippet = Vec::with_capacity(512);
                        let _ = stderr.by_ref().take(4096).read_to_end(&mut snippet);
                        let _ = std::io::copy(&mut stderr, &mut std::io::sink());
                        String::from_utf8_lossy(&snippet).trim().to_owned()
                    })
                });

                let stale_child = if let Ok(mut guard) = active_child.lock() {
                    if gen_counter.load(Ordering::SeqCst) != run_gen {
                        Some(child)
                    } else {
                        *guard = Some((run_gen, child));
                        None
                    }
                } else {
                    Some(child)
                };
                if let Some(mut c) = stale_child {
                    let _ = c.kill();
                    let _ = c.wait();
                    return;
                }

                let mut per_uri: FxHashMap<String, Vec<Diagnostic>> = FxHashMap::default();
                let mut quick_fixes: FxHashMap<String, Vec<CompilerQuickFix>> = FxHashMap::default();
                let mut file_fingerprints: FxHashMap<String, (usize, u64)> = FxHashMap::default();
                let mut fix_bytes = 0usize;
                let mut dedup: FxHashSet<(String, u32, u32, String)> = FxHashSet::default();
                let mut file_cache: FxHashMap<PathBuf, Option<String>> = FxHashMap::default();
                let reader = BufReader::new(stdout);

                let mut saw_rustc_output = false;
                for line in reader.lines().map_while(Result::ok) {
                    if gen_counter.load(Ordering::SeqCst) != run_gen {
                        break;
                    }
                    if !line.starts_with('{') {
                        continue;
                    }
                    let Ok(msg) = serde_json::from_str::<CargoMessage>(&line) else {
                        continue;
                    };
                    if matches!(msg.reason.as_str(), "compiler-message" | "compiler-artifact") {
                        saw_rustc_output = true;
                    }
                    if msg.reason != "compiler-message" {
                        continue;
                    }
                    if let Some(diag) = msg.message {
                        collect_compiler_diagnostic(
                            &ws_root,
                            diag,
                            &mut per_uri,
                            &mut quick_fixes,
                            &mut file_fingerprints,
                            &mut fix_bytes,
                            &mut dedup,
                            &mut file_cache,
                        );
                    }
                }

                // Only reap our OWN generation's child process; never steal a newer run's `Child`!
                let own_child = active_child.lock().ok().and_then(|mut guard| {
                    if guard.as_ref().is_some_and(|(g, _)| *g == run_gen) {
                        guard.take().map(|(_, c)| c)
                    } else {
                        None
                    }
                });
                let exit_status = if let Some(mut c) = own_child {
                    if gen_counter.load(Ordering::SeqCst) != run_gen {
                        let _ = c.kill();
                    }
                    c.wait().ok()
                } else {
                    None
                };
                let stderr_text = stderr_handle
                    .and_then(|h| h.join().ok())
                    .unwrap_or_default();
                let exit_ok = exit_status.is_some_and(|s| s.success());

                // If `cargo` failed abnormally before producing any rustc artifact or compiler-message
                // (e.g. Cargo.toml syntax error, lock error, or missing toolchain — even if Cargo emitted
                // a status-only `build-finished` record), log an actionable warning on stderr and do NOT
                // wipe existing valid diagnostics!
                let abnormal_empty_failure = !exit_ok && per_uri.is_empty() && !saw_rustc_output;
                if gen_counter.load(Ordering::SeqCst) == run_gen {
                    if abnormal_empty_failure {
                        let status_s = exit_status
                            .map(|s| s.to_string())
                            .unwrap_or_else(|| "unknown status".to_owned());
                        let first_line = stderr_text.lines().next().unwrap_or("");
                        if first_line.is_empty() {
                            log_diag_error(&format!(
                                "`cargo {check_cmd}` exited ({status_s}) without JSON diagnostics"
                            ));
                        } else {
                            log_diag_error(&format!(
                                "`cargo {check_cmd}` exited ({status_s}) without JSON diagnostics: {first_line}"
                            ));
                        }
                    } else {
                        let _ = tx.send(DiagnosticsBatch {
                            root_id,
                            generation: run_gen,
                            per_uri,
                            quick_fixes,
                            file_fingerprints,
                            doc_versions_at_start,
                            client_versions_at_start,
                        });
                    }
                }
            })
            .ok();
        Some(run_gen)
    }

    pub fn cancel_active(&self) {
        let next_gen = self.generation.fetch_add(1, Ordering::SeqCst) + 1;
        if let Ok(mut guard) = self.debounce_wake.0.lock() {
            *guard = next_gen;
            self.debounce_wake.1.notify_all();
        }
        let prev_child = self
            .active_child
            .lock()
            .ok()
            .and_then(|mut guard| guard.take().map(|(_, c)| c));
        if let Some(mut old) = prev_child {
            let _ = old.kill();
            std::thread::spawn(move || {
                let _ = old.wait();
            });
        }
    }
}

impl Drop for DiagnosticsRunner {
    fn drop(&mut self) {
        self.cancel_active();
    }
}

#[derive(Deserialize)]
struct CargoMessage {
    reason: String,
    message: Option<RustcDiagnostic>,
}

#[derive(Deserialize)]
struct RustcDiagnostic {
    message: String,
    code: Option<RustcCode>,
    level: String,
    spans: Vec<RustcSpan>,
    #[serde(default)]
    children: Vec<RustcDiagnostic>,
}

#[derive(Deserialize)]
struct RustcCode {
    code: String,
}

#[derive(Deserialize)]
struct RustcSpanLine {
    text: String,
}

#[derive(Deserialize)]
struct RustcSpan {
    file_name: String,
    line_start: u32,
    line_end: u32,
    column_start: u32,
    column_end: u32,
    is_primary: bool,
    label: Option<String>,
    #[serde(default)]
    text: Vec<RustcSpanLine>,
    #[serde(default)]
    suggested_replacement: Option<String>,
    #[serde(default)]
    suggestion_applicability: Option<String>,
    #[serde(default)]
    expansion: Option<serde_json::Value>,
}

#[cold]
#[allow(clippy::too_many_arguments)]
fn collect_compiler_diagnostic(
    ws_root: &Path,
    raw: RustcDiagnostic,
    per_uri: &mut FxHashMap<String, Vec<Diagnostic>>,
    quick_fixes: &mut FxHashMap<String, Vec<CompilerQuickFix>>,
    file_fingerprints: &mut FxHashMap<String, (usize, u64)>,
    fix_bytes: &mut usize,
    dedup: &mut FxHashSet<(String, u32, u32, String)>,
    file_cache: &mut FxHashMap<PathBuf, Option<String>>,
) {
    let severity = match raw.level.as_str() {
        "error" | "error: internal compiler error" => 1,
        "warning" => 2,
        "note" => 3,
        "help" => 4,
        _ => return, // Skip "failure-note" summary noise.
    };

    let primary = raw
        .spans
        .iter()
        .find(|s| s.is_primary)
        .or_else(|| raw.spans.first());
    let Some(primary) = primary else {
        return;
    };

    let primary_path = resolve_span_path(ws_root, &primary.file_name);
    let Some(uri) = path_to_uri(&primary_path) else {
        return;
    };
    let range = span_to_range(&primary_path, primary, file_cache);

    let mut message = raw.message.clone();
    if let Some(lbl) = &primary.label
        && !lbl.is_empty()
        && lbl != &raw.message
    {
        message.push('\n');
        message.push_str(lbl);
    }
    for child in &raw.children {
        if matches!(child.level.as_str(), "note" | "help") && !child.message.is_empty() {
            message.push_str(&format!("\n{}: {}", child.level, child.message));
        }
    }

    let key = (
        uri.clone(),
        range.start.line,
        range.start.character,
        message.clone(),
    );
    if !dedup.insert(key) {
        return;
    }

    // Record exact content fingerprint of the diagnosed file so stale diagnostics and quick fixes
    // can be rejected immediately if the file is edited (even elsewhere in the file).
    let primary_fp = *file_fingerprints
        .entry(uri.clone())
        .or_insert_with(|| file_content_fingerprint(&primary_path, file_cache).unwrap_or((0, 0)));

    // Collect verified same-file `MachineApplicable` quick-fix suggestions (bounded to 256 KiB total).
    if *fix_bytes < MAX_QUICK_FIX_BYTES && primary_fp != (0, 0) {
        let mut try_collect_fix = |title: &str, spans: &[RustcSpan]| {
            if *fix_bytes >= MAX_QUICK_FIX_BYTES {
                return;
            }
            let sug_spans: Vec<&RustcSpan> = spans
                .iter()
                .filter(|s| s.suggested_replacement.is_some())
                .collect();
            if sug_spans.is_empty() {
                return;
            }
            // Reject any suggestion group containing non-MachineApplicable, macro-expanded,
            // cross-file, or outside-workspace edits.
            let mut edits: Vec<CompilerFixEdit> = Vec::with_capacity(sug_spans.len());
            for sp in sug_spans {
                if sp.suggestion_applicability.as_deref() != Some("MachineApplicable")
                    || sp.expansion.is_some()
                {
                    return;
                }
                let sp_path = resolve_span_path(ws_root, &sp.file_name);
                if !sp_path.starts_with(ws_root) {
                    return;
                }
                let Some(sp_uri) = path_to_uri(&sp_path) else {
                    return;
                };
                if sp_uri != uri {
                    return;
                }
                let edit_range = span_to_range(&sp_path, sp, file_cache);
                let Some(expected_original) =
                    extract_utf16_range_text(&sp_path, edit_range, file_cache)
                else {
                    return;
                };
                let new_text = sp.suggested_replacement.clone().unwrap_or_default();
                edits.push(CompilerFixEdit {
                    range: edit_range,
                    new_text,
                    expected_original,
                });
            }
            rsym_store::sort_unstable_by_cmp(&mut edits, |a, b| {
                (
                    a.range.start.line,
                    a.range.start.character,
                    a.range.end.line,
                    a.range.end.character,
                )
                    .cmp(&(
                        b.range.start.line,
                        b.range.start.character,
                        b.range.end.line,
                        b.range.end.character,
                    ))
            });
            // Reject overlapping multipart spans.
            for w in edits.windows(2) {
                if w[0].range.end > w[1].range.start {
                    return;
                }
            }
            let clean_title = if title.is_empty() {
                raw.message.clone()
            } else {
                title.to_owned()
            };
            let entry_bytes: usize = clean_title.len()
                + edits
                    .iter()
                    .map(|e| e.new_text.len() + e.expected_original.len() + 48)
                    .sum::<usize>();
            if *fix_bytes + entry_bytes > MAX_QUICK_FIX_BYTES {
                return;
            }
            *fix_bytes += entry_bytes;
            quick_fixes
                .entry(uri.clone())
                .or_default()
                .push(CompilerQuickFix {
                    title: clean_title,
                    diag_range: range,
                    content_fingerprint: primary_fp,
                    edits,
                });
        };

        try_collect_fix(&raw.message, &raw.spans);
        for child in &raw.children {
            if matches!(child.level.as_str(), "help" | "note") {
                try_collect_fix(&child.message, &child.spans);
            }
        }
    }

    let mut related = Vec::new();
    for sp in &raw.spans {
        if sp.is_primary {
            continue;
        }
        let sp_path = resolve_span_path(ws_root, &sp.file_name);
        if let Some(sp_uri) = path_to_uri(&sp_path) {
            related.push(DiagnosticRelatedInformation {
                location: LspLocation {
                    uri: sp_uri,
                    range: span_to_range(&sp_path, sp, file_cache),
                },
                message: sp.label.clone().unwrap_or_else(|| raw.message.clone()),
            });
        }
    }

    let code = raw.code.map(|c| c.code);
    let source = if code.as_deref().is_some_and(|c| c.starts_with("clippy::")) {
        "clippy"
    } else {
        "rustc"
    };

    per_uri.entry(uri).or_default().push(Diagnostic {
        range,
        severity,
        code,
        source,
        message,
        related_information: related,
        data: None,
    });
}

fn file_content_fingerprint(
    file_path: &Path,
    file_cache: &mut FxHashMap<PathBuf, Option<String>>,
) -> Option<(usize, u64)> {
    let text = file_cache
        .entry(file_path.to_path_buf())
        .or_insert_with(|| std::fs::read_to_string(file_path).ok())
        .as_deref()?;
    Some((text.len(), hash64_str(text)))
}

fn extract_utf16_range_text(
    file_path: &Path,
    range: Range,
    file_cache: &mut FxHashMap<PathBuf, Option<String>>,
) -> Option<String> {
    let text = file_cache
        .entry(file_path.to_path_buf())
        .or_insert_with(|| std::fs::read_to_string(file_path).ok())
        .as_deref()?;
    let (bs, be) = crate::proto::utf16_range_to_byte_offsets(text, range);
    text.get(bs..be).map(str::to_owned)
}

/// Resolve the default diagnostics subcommand (`"check"` or `"clippy"`) from environment.
pub fn resolve_default_check_cmd() -> String {
    if let Ok(cmd) = std::env::var("RSYM_CHECK_CMD")
        && !cmd.trim().is_empty()
    {
        return normalize_check_cmd(&cmd);
    }
    if let Ok(diag) = std::env::var("RSYM_DIAGNOSTICS")
        && diag.trim().eq_ignore_ascii_case("clippy")
    {
        return "clippy".to_owned();
    }
    "check".to_owned()
}

pub fn normalize_check_cmd(cmd: &str) -> String {
    let trimmed = cmd.trim();
    if trimmed.eq_ignore_ascii_case("clippy") {
        "clippy".to_owned()
    } else {
        "check".to_owned()
    }
}

fn resolve_span_path(ws_root: &Path, file_name: &str) -> PathBuf {
    let p = Path::new(file_name);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        ws_root.join(p)
    }
}

fn char_col_1based_to_utf16_0based(line: &str, col_1based: u32) -> u32 {
    let target_chars = col_1based.saturating_sub(1) as usize;
    line.chars()
        .take(target_chars)
        .map(|c| c.len_utf16() as u32)
        .sum()
}

fn span_line_col_to_utf16(
    path: &Path,
    sp: &RustcSpan,
    line_1based: u32,
    col_1based: u32,
    file_cache: &mut FxHashMap<PathBuf, Option<String>>,
) -> u32 {
    // 1. Prefer `rustc`'s inline `span.text` lines when they cover `line_1based` (0 disk I/O!).
    if !sp.text.is_empty() && line_1based >= sp.line_start {
        let expected_lines = sp.line_end.saturating_sub(sp.line_start) as usize + 1;
        let rel = (line_1based - sp.line_start) as usize;
        if (sp.text.len() == expected_lines || (rel == 0 && line_1based == sp.line_start))
            && let Some(line_entry) = sp.text.get(rel)
        {
            return char_col_1based_to_utf16_0based(&line_entry.text, col_1based);
        }
    }

    // 2. Fallback: read source file once per diagnostics batch to convert char col -> UTF-16.
    let cached = file_cache
        .entry(path.to_path_buf())
        .or_insert_with(|| std::fs::read_to_string(path).ok());
    if let Some(src) = cached.as_deref()
        && let Some(line_txt) = src.lines().nth(line_1based.saturating_sub(1) as usize)
    {
        return char_col_1based_to_utf16_0based(line_txt, col_1based);
    }

    col_1based.saturating_sub(1)
}

fn span_to_range(
    path: &Path,
    sp: &RustcSpan,
    file_cache: &mut FxHashMap<PathBuf, Option<String>>,
) -> Range {
    let start_char = span_line_col_to_utf16(path, sp, sp.line_start, sp.column_start, file_cache);
    let end_char = span_line_col_to_utf16(path, sp, sp.line_end, sp.column_end, file_cache);
    Range {
        start: Position {
            line: sp.line_start.saturating_sub(1),
            character: start_char,
        },
        end: Position {
            line: sp.line_end.saturating_sub(1),
            character: end_char,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn span_to_range_converts_char_columns_to_utf16_on_non_bmp_emoji_lines() {
        let mut cache = FxHashMap::default();
        // Matches exact `rustc --error-format=json` output for:
        // `    let _ = "🦀🦀"; let x: i32 = "bad";`
        // `rustc` reports 1-based Unicode scalar columns 32..37 for `"bad"`.
        // Each `🦀` is 1 char (scalar) but 2 UTF-16 code units -> UTF-16 0-based 33..38!
        let sp = RustcSpan {
            file_name: "src/lib.rs".to_owned(),
            line_start: 2,
            line_end: 2,
            column_start: 32,
            column_end: 37,
            is_primary: true,
            label: Some("expected `i32`, found `&str`".to_owned()),
            text: vec![RustcSpanLine {
                text: "    let _ = \"🦀🦀\"; let x: i32 = \"bad\";".to_owned(),
            }],
            suggested_replacement: None,
            suggestion_applicability: None,
            expansion: None,
        };
        let range = span_to_range(Path::new("/nonexistent/src/lib.rs"), &sp, &mut cache);
        assert_eq!(
            range.start,
            Position {
                line: 1,
                character: 33
            }
        );
        assert_eq!(
            range.end,
            Position {
                line: 1,
                character: 38
            }
        );

        // Tab + emoji (`\t` is 1 char & 1 UTF-16 unit; `🦀` is 1 char & 2 UTF-16 units):
        let tab_sp = RustcSpan {
            file_name: "src/lib.rs".to_owned(),
            line_start: 2,
            line_end: 2,
            column_start: 28,
            column_end: 33,
            is_primary: true,
            label: None,
            text: vec![RustcSpanLine {
                text: "\tlet _ = \"🦀\"; let x: i32 = \"bad\";".to_owned(),
            }],
            suggested_replacement: None,
            suggestion_applicability: None,
            expansion: None,
        };
        let tab_range = span_to_range(Path::new("/nonexistent/src/lib.rs"), &tab_sp, &mut cache);
        assert_eq!(
            tab_range.start,
            Position {
                line: 1,
                character: 28
            }
        );
        assert_eq!(
            tab_range.end,
            Position {
                line: 1,
                character: 33
            }
        );

        // Multi-line span + disk fallback when `sp.text` is empty:
        let tmp_path =
            std::env::temp_dir().join(format!("rsym-diag-utf16-{}.rs", std::process::id()));
        std::fs::write(
            &tmp_path,
            "fn demo() {\n    let a = \"🦀\"; let x = 1;\n    let b = \"中🦀\"; let y = 2;\n}\n",
        )
        .unwrap();
        let disk_sp = RustcSpan {
            file_name: tmp_path.to_string_lossy().into_owned(),
            line_start: 2,
            line_end: 3,
            column_start: 22, // 'x' on line 2 (1-based char col; after 1 emoji -> UTF-16 col 22)
            column_end: 24,   // after 'y' on line 3 (after '中'(1) + '🦀'(2) -> UTF-16 col 24)
            is_primary: true,
            label: None,
            text: Vec::new(),
            suggested_replacement: None,
            suggestion_applicability: None,
            expansion: None,
        };
        let disk_range = span_to_range(&tmp_path, &disk_sp, &mut cache);
        let _ = std::fs::remove_file(&tmp_path);
        assert_eq!(
            disk_range.start,
            Position {
                line: 1,
                character: 22
            }
        );
        assert_eq!(
            disk_range.end,
            Position {
                line: 2,
                character: 24
            }
        );

        // Multi-line CRLF file with elided `sp.text` (only line_start present, not line_end)
        // and non-BMP emoji on both start and end lines:
        let crlf_path =
            std::env::temp_dir().join(format!("rsym-diag-utf16-crlf-{}.rs", std::process::id()));
        std::fs::write(
            &crlf_path,
            "fn f() {\r\n    let _ = \"🦀🦀\"; let x = (\r\n        1 +\r\n        2\r\n    ); let _ = \"中🦀\"; let end_tok = 3;\r\n}\r\n",
        )
        .unwrap();
        let elided_sp = RustcSpan {
            file_name: crlf_path.to_string_lossy().into_owned(),
            line_start: 2,
            line_end: 5,
            column_start: 23, // 'x' on line 2 after two `🦀` (char 23 -> UTF-16 0-based 24)
            column_end: 28, // 'e' of `end_tok` on line 5 after '中'(1) + '🦀'(2) (char 28 -> UTF-16 0-based 28)
            is_primary: true,
            label: None,
            // Simulated elided `sp.text` (length 1 != expected 4 lines):
            text: vec![RustcSpanLine {
                text: "    let _ = \"🦀🦀\"; let x = (".to_owned(),
            }],
            suggested_replacement: None,
            suggestion_applicability: None,
            expansion: None,
        };
        let elided_range = span_to_range(&crlf_path, &elided_sp, &mut cache);
        let _ = std::fs::remove_file(&crlf_path);
        assert_eq!(
            elided_range.start,
            Position {
                line: 1,
                character: 24
            }
        );
        assert_eq!(
            elided_range.end,
            Position {
                line: 4,
                character: 28
            }
        );
    }

    #[test]
    fn collect_compiler_diagnostic_extracts_verified_machine_applicable_fixes_only() {
        let dir = std::env::temp_dir().join(format!("rsym-diag-qf-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("src")).unwrap();
        let lib_rs = dir.join("src/lib.rs");
        let other_rs = dir.join("src/other.rs");
        std::fs::write(
            &lib_rs,
            "fn demo() {\n    let mut x = 1;\n    let _ = x;\n}\n",
        )
        .unwrap();
        std::fs::write(&other_rs, "pub fn other() {}\n").unwrap();
        let lib_uri = path_to_uri(&lib_rs).unwrap();

        let mut per_uri = FxHashMap::default();
        let mut quick_fixes = FxHashMap::default();
        let mut file_fingerprints = FxHashMap::default();
        let mut fix_bytes = 0usize;
        let mut dedup = FxHashSet::default();
        let mut file_cache = FxHashMap::default();

        // 1. Valid same-file `MachineApplicable` suggestion (remove `mut `) + rejected `MaybeIncorrect`
        //    + rejected macro-expanded + rejected cross-file child suggestions.
        let raw = RustcDiagnostic {
            message: "variable does not need to be mutable".to_owned(),
            code: Some(RustcCode {
                code: "unused_mut".to_owned(),
            }),
            level: "warning".to_owned(),
            spans: vec![RustcSpan {
                file_name: "src/lib.rs".to_owned(),
                line_start: 2,
                line_end: 2,
                column_start: 9,
                column_end: 13,
                is_primary: true,
                label: None,
                text: vec![RustcSpanLine {
                    text: "    let mut x = 1;".to_owned(),
                }],
                suggested_replacement: None,
                suggestion_applicability: None,
                expansion: None,
            }],
            children: vec![
                RustcDiagnostic {
                    message: "remove this `mut`".to_owned(),
                    code: None,
                    level: "help".to_owned(),
                    spans: vec![RustcSpan {
                        file_name: "src/lib.rs".to_owned(),
                        line_start: 2,
                        line_end: 2,
                        column_start: 9,
                        column_end: 13,
                        is_primary: true,
                        label: None,
                        text: vec![RustcSpanLine {
                            text: "    let mut x = 1;".to_owned(),
                        }],
                        suggested_replacement: Some(String::new()),
                        suggestion_applicability: Some("MachineApplicable".to_owned()),
                        expansion: None,
                    }],
                    children: Vec::new(),
                },
                RustcDiagnostic {
                    message: "maybe incorrect suggestion".to_owned(),
                    code: None,
                    level: "help".to_owned(),
                    spans: vec![RustcSpan {
                        file_name: "src/lib.rs".to_owned(),
                        line_start: 2,
                        line_end: 2,
                        column_start: 13,
                        column_end: 14,
                        is_primary: true,
                        label: None,
                        text: Vec::new(),
                        suggested_replacement: Some("_x".to_owned()),
                        suggestion_applicability: Some("MaybeIncorrect".to_owned()),
                        expansion: None,
                    }],
                    children: Vec::new(),
                },
                RustcDiagnostic {
                    message: "macro expanded suggestion".to_owned(),
                    code: None,
                    level: "help".to_owned(),
                    spans: vec![RustcSpan {
                        file_name: "src/lib.rs".to_owned(),
                        line_start: 2,
                        line_end: 2,
                        column_start: 9,
                        column_end: 13,
                        is_primary: true,
                        label: None,
                        text: Vec::new(),
                        suggested_replacement: Some(String::new()),
                        suggestion_applicability: Some("MachineApplicable".to_owned()),
                        expansion: Some(serde_json::json!({ "macro_decl_name": "foo!" })),
                    }],
                    children: Vec::new(),
                },
                RustcDiagnostic {
                    message: "cross file suggestion".to_owned(),
                    code: None,
                    level: "help".to_owned(),
                    spans: vec![RustcSpan {
                        file_name: "src/other.rs".to_owned(),
                        line_start: 1,
                        line_end: 1,
                        column_start: 1,
                        column_end: 4,
                        is_primary: true,
                        label: None,
                        text: Vec::new(),
                        suggested_replacement: Some("".to_owned()),
                        suggestion_applicability: Some("MachineApplicable".to_owned()),
                        expansion: None,
                    }],
                    children: Vec::new(),
                },
            ],
        };
        collect_compiler_diagnostic(
            &dir,
            raw,
            &mut per_uri,
            &mut quick_fixes,
            &mut file_fingerprints,
            &mut fix_bytes,
            &mut dedup,
            &mut file_cache,
        );
        let fixes = quick_fixes
            .get(&lib_uri)
            .expect("expected verified quick fix");
        assert_eq!(
            fixes.len(),
            1,
            "only exact MachineApplicable same-file non-macro fix allowed: {fixes:?}"
        );
        assert_eq!(fixes[0].title, "remove this `mut`");
        let lib_src = std::fs::read_to_string(&lib_rs).unwrap();
        assert_eq!(
            fixes[0].content_fingerprint,
            (lib_src.len(), hash64_str(&lib_src))
        );
        assert_eq!(
            file_fingerprints.get(&lib_uri).copied(),
            Some((lib_src.len(), hash64_str(&lib_src)))
        );
        assert_eq!(fixes[0].edits.len(), 1);
        assert_eq!(fixes[0].edits[0].expected_original, "mut ");
        assert_eq!(fixes[0].edits[0].new_text, "");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn build_cargo_check_args_propagates_cargo_config_and_skips_auto_and_dups() {
        let target_dir = Path::new("/tmp/ws/target/rsym-check");
        let cfg = CargoConfig {
            target: Some("x86_64-unknown-linux-gnu".to_owned()),
            features: vec!["feat_a".to_owned(), "feat_b".to_owned()],
            no_default_features: true,
            all_features: false,
        };
        let args: Vec<String> = build_cargo_check_args("check", target_dir, &cfg, None)
            .into_iter()
            .map(|s| s.to_string_lossy().into_owned())
            .collect();
        assert!(
            args.windows(2)
                .any(|w| w == ["--target", "x86_64-unknown-linux-gnu"])
        );
        assert!(args.contains(&"--no-default-features".to_owned()));
        assert!(
            args.windows(2)
                .any(|w| w == ["--features", "feat_a,feat_b"])
        );
        assert!(
            args.windows(2)
                .any(|w| w == ["--target-dir", "/tmp/ws/target/rsym-check"])
        );

        // Synthetic `"auto"` feature sentinel must NEVER be passed to real `cargo check`.
        let auto_cfg = CargoConfig {
            features: vec!["auto".to_owned()],
            ..CargoConfig::default()
        };
        let auto_args: Vec<String> = build_cargo_check_args("clippy", target_dir, &auto_cfg, None)
            .into_iter()
            .map(|s| s.to_string_lossy().into_owned())
            .collect();
        assert!(!auto_args.contains(&"--features".to_owned()));
        assert!(!auto_args.contains(&"auto".to_owned()));

        // Explicit `all_features` propagates `--all-features`; explicit `RSYM_CHECK_ARGS` avoids duplicates.
        let all_cfg = CargoConfig {
            target: Some("aarch64-apple-darwin".to_owned()),
            all_features: true,
            ..CargoConfig::default()
        };
        let all_args: Vec<String> = build_cargo_check_args(
            "check",
            target_dir,
            &all_cfg,
            Some("--target custom --no-default-features"),
        )
        .into_iter()
        .map(|s| s.to_string_lossy().into_owned())
        .collect();
        assert_eq!(all_args.iter().filter(|a| *a == "--target").count(), 1);
        assert!(!all_args.contains(&"--all-features".to_owned()));
    }

    #[test]
    fn diagnostics_runner_debounces_burst_triggers_and_tracks_requested_generation() {
        let dir = std::env::temp_dir().join(format!("rsym-diag-debounce-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let (tx, rx) = crossbeam_channel::unbounded();
        let runner = DiagnosticsRunner::with_command_and_config(
            dir.clone(),
            true,
            "check",
            CargoConfig::default(),
        )
        .with_debounce(Duration::from_millis(120));

        let g1 = runner.trigger_with_doc_versions(tx.clone(), FxHashMap::default());
        let g2 = runner.trigger_with_doc_versions(tx, FxHashMap::default());
        assert_eq!(g1, Some(1));
        assert_eq!(g2, Some(2));
        assert_eq!(runner.latest_requested_generation(), 2);

        // Canceling during the debounce window wakes the timer immediately and prevents spawning Cargo.
        runner.cancel_active();
        assert_eq!(runner.latest_requested_generation(), 3);
        assert!(rx.recv_timeout(Duration::from_millis(180)).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
