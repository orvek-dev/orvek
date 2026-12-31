//! Dual-snapshot semantic diff between two immutable `NavEngine` worlds (`base` vs `head`).
//!
//! Exploits `rsym`'s immutable zero-copy `mmap` index architecture to open two independent
//! snapshots simultaneously (two git worktrees, two commits, or two Cargo feature/target
//! configurations such as default vs `--all-features`) without starting heavy IDE daemons:
//!
//! - Cross-snapshot logical symbol identity matching (`crate + module + kind + full owner chain
//!   + name`), explicitly flagging duplicate keys as `ambiguous_mappings` instead of guessing;
//! - Symmetric exclusion of workspace crates with missing shards so missing files never fabricate
//!   spurious additions or removals;
//! - Removed definitions (distinguishing absent-from-index vs physically deleted files) paired
//!   with their **original callers/references** resolved against the `base` snapshot;
//! - Added definitions, visibility/signature changes (token-normalized to ignore pure formatting
//!   whitespace), and multiset workspace `impl` surface changes (including generic bounds &
//!   `where` clauses, plus derived `ImplRecord` delta detection);
//! - **Enclosing-function-paired call-site dispatch rebinding detection**: pairs uniquely matched
//!   functions in shared files (never pairing across unrelated functions) and detects unchanged
//!   call sites whose resolved target changed (e.g., an added inherent method shadowing a trait
//!   method, or a changed `use a::run` -> `use b::run` import).

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::time::{Duration, Instant};

use rsym_store::{
    DefKind, DefRecord, ShardSliceView, Visibility, import_cfg_id, unpack_kind, unpack_vis,
};
use rustc_hash::{FxHashMap, FxHashSet};
use serde::Serialize;

use crate::engine::{EphemeralLineCache, NavEngine};
use crate::resolver::Resolver;
use crate::sig::{parse_impl_header, parse_type_expr, strip_raw_ident};
use crate::types::{GlobalDefId, ResolvedDef};

const DEFAULT_REFS_PER_REMOVED: usize = 16;
const DEFAULT_AFFECTED_FILES_CAP: usize = 16;
const MAX_REBOUND_SITES_PER_IDENT: usize = 64;
const MAX_SNIPPET_CHARS: usize = 200;
const SIG_TRUNCATION_THRESHOLD: usize = 1024;

/// Configuration & compute budget for [`compute_semantic_diff`].
#[derive(Clone, Debug)]
pub struct SemanticDiffOptions {
    /// Restrict diff to a single workspace crate (`-` / `_` normalized).
    pub crate_filter: Option<String>,
    /// Only report `pub` definitions in `removed_defs`, `added_defs`, and `signature_changed`.
    pub pub_only: bool,
    /// Maximum items retained per output section (`0` = unlimited).
    pub limit: usize,
    /// Optional wall-time budget in milliseconds.
    pub max_ms: Option<u64>,
    /// Optional cap on cross-snapshot reference & call-site verifications.
    pub max_candidates: Option<usize>,
    /// Skip source-dependent caller & rebind lookups on `base` (e.g. when `base` is stale or
    /// shares a workspace root with a different `head` snapshot).
    pub skip_base_live_source: bool,
    /// Skip source-dependent caller & rebind lookups on `head` (e.g. when `head` is stale or
    /// shares a workspace root with a different `base` snapshot).
    pub skip_head_live_source: bool,
}

impl Default for SemanticDiffOptions {
    fn default() -> Self {
        Self {
            crate_filter: None,
            pub_only: false,
            limit: 50,
            max_ms: None,
            max_candidates: None,
            skip_base_live_source: false,
            skip_head_live_source: false,
        }
    }
}

/// Logical identity key for matching definitions across two independent snapshots where
/// raw `GlobalDefId`s are not comparable.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LogicalDefKey {
    pub crate_name: String,
    pub module_path: String,
    pub kind: String,
    pub owner: String,
    pub name: String,
}

impl LogicalDefKey {
    pub fn display_path(&self) -> String {
        let mod_part = if self.module_path.is_empty() || self.module_path == "crate" {
            self.crate_name.clone()
        } else if let Some(rest) = self.module_path.strip_prefix("crate::") {
            format!("{}::{rest}", self.crate_name)
        } else {
            format!("{}::{}", self.crate_name, self.module_path)
        };
        if self.owner.is_empty() {
            format!("{mod_part}::{}", self.name)
        } else {
            format!("{mod_part}::<{}>::{}", self.owner, self.name)
        }
    }
}

/// Reference location in `base` (or `head`) attached to a removed or changed definition.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct SemanticDiffRef {
    pub file: String,
    pub line: u32,
    pub col: u32,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub enclosing_fn: String,
    pub context: String,
}

/// Definition present in `base` and absent (or cfg-inactive) in `head`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct RemovedDef {
    pub logical_path: String,
    pub crate_name: String,
    pub kind: String,
    pub visibility: String,
    pub signature: String,
    pub base_file: String,
    pub base_line: u32,
    /// `true` when the relative file is absent from `head`'s indexed workspace file table.
    pub absent_from_head_index: bool,
    /// `true` only when absent from `head`'s index AND verified absent on disk under `head`'s root.
    pub file_deleted: bool,
    /// Original reference count in `base` (`None` when enrichment was skipped due to budget/error).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub original_ref_count: Option<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub original_callers: Vec<SemanticDiffRef>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub callers_truncated: bool,
}

/// Definition present in `head` and absent (or cfg-inactive) in `base`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct AddedDef {
    pub logical_path: String,
    pub crate_name: String,
    pub kind: String,
    pub visibility: String,
    pub signature: String,
    pub head_file: String,
    pub head_line: u32,
}

/// Definition uniquely matched across `base` and `head` whose signature or visibility changed.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct SignatureChange {
    pub logical_path: String,
    pub crate_name: String,
    pub kind: String,
    pub base_visibility: String,
    pub head_visibility: String,
    pub base_signature: String,
    pub head_signature: String,
    pub head_file: String,
    pub head_line: u32,
    /// Reference count in `head` (`None` when enrichment was skipped due to budget/error).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub head_ref_count: Option<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub affected_files: Vec<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub affected_files_truncated: bool,
}

/// Workspace `impl` block added or removed between `base` and `head`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ImplChange {
    pub change: String,
    pub crate_name: String,
    pub module_path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trait_name: Option<String>,
    pub self_type: String,
    pub signature: String,
    pub file: String,
    pub line: u32,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub derived: bool,
}

/// Call site inside a uniquely paired function whose verified resolution target changed.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ReboundCall {
    pub file: String,
    pub line: u32,
    pub col: u32,
    pub ident: String,
    pub text_unchanged: bool,
    pub base_target: String,
    pub head_target: String,
    pub reason: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub snippet: String,
}

/// Duplicate logical key that could not be paired uniquely across `base` and `head`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct AmbiguousDefMapping {
    pub logical_path: String,
    pub kind: String,
    pub base_count: usize,
    pub head_count: usize,
}

/// Complete cross-snapshot semantic diff report.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct SemanticDiffReport {
    pub base_snapshot: String,
    pub head_snapshot: String,
    pub base_workspace_root: String,
    pub head_workspace_root: String,
    pub removed_defs: Vec<RemovedDef>,
    pub added_defs: Vec<AddedDef>,
    pub signature_changed: Vec<SignatureChange>,
    pub impl_changes: Vec<ImplChange>,
    pub rebound_calls: Vec<ReboundCall>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ambiguous_mappings: Vec<AmbiguousDefMapping>,
    pub truncated: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub truncation_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub incomplete: Vec<String>,
}

struct SnapshotDefEntry {
    gid: GlobalDefId,
    crate_name: String,
    kind: DefKind,
    vis: Visibility,
    signature: String,
    norm_signature: String,
    rel_file: String,
    abs_file: String,
    span_start: u32,
    span_len: u32,
}

struct SnapshotImplEntry {
    crate_name: String,
    module_path: String,
    trait_name: Option<String>,
    self_type: String,
    signature: String,
    rel_file: String,
    abs_file: String,
    span_start: u32,
    method_names: Vec<String>,
    derived: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct ImplIdentityKey {
    crate_name: String,
    module_path: String,
    norm_signature: String,
}

struct SnapshotSurface {
    defs: BTreeMap<LogicalDefKey, Vec<SnapshotDefEntry>>,
    impls: BTreeMap<ImplIdentityKey, Vec<SnapshotImplEntry>>,
    /// Active `(crate_name, module_path) -> set of (import_path, alias_name)` for detecting
    /// import-driven call rebindings (e.g. `use a::run;` -> `use b::run;`).
    imports: BTreeMap<(String, String), BTreeSet<(String, String)>>,
    ws_rel_files: BTreeMap<String, (u32, String)>,
    missing_crates: BTreeSet<String>,
}

struct DiffBudget {
    deadline: Option<Instant>,
    max_candidates: Option<usize>,
    used: usize,
    stop_reason: Option<&'static str>,
}

impl DiffBudget {
    fn new(opts: &SemanticDiffOptions) -> Self {
        Self {
            deadline: opts
                .max_ms
                .map(|ms| Instant::now() + Duration::from_millis(ms)),
            max_candidates: opts.max_candidates,
            used: 0,
            stop_reason: None,
        }
    }

    fn check_deadline(&mut self) -> bool {
        if self.stop_reason.is_some() {
            return false;
        }
        if let Some(dl) = self.deadline
            && Instant::now() >= dl
        {
            self.stop_reason = Some("compute_budget_time_exceeded");
            return false;
        }
        true
    }

    fn try_step(&mut self) -> bool {
        if !self.check_deadline() {
            return false;
        }
        if let Some(cap) = self.max_candidates
            && self.used >= cap
        {
            self.stop_reason = Some("compute_budget_candidates_exceeded");
            return false;
        }
        self.used += 1;
        true
    }

    fn remaining_candidates(&self) -> Option<usize> {
        self.max_candidates.map(|cap| cap.saturating_sub(self.used))
    }

    fn record_work(&mut self, n: usize) {
        self.used = self.used.saturating_add(n);
        if let Some(cap) = self.max_candidates
            && self.used >= cap
            && self.stop_reason.is_none()
        {
            self.stop_reason = Some("compute_budget_candidates_exceeded");
        }
    }
}

fn normalize_ws(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_space = true;
    for ch in s.chars() {
        if ch.is_whitespace() {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

/// Token-level signature normalization ignoring pure formatting whitespace around punctuation
/// while preserving string/char literals verbatim and keeping the semantically meaningful
/// 1-tuple trailing comma (`(u8,)` != `(u8)`).
fn normalize_sig_tokens(s: &str) -> String {
    let bytes = s.as_bytes();
    let is_word = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b >= 0x80;
    let mut out = String::with_capacity(s.len());
    let mut i = 0usize;
    let mut pending_space = false;
    let mut last_was_word = false;
    // Per open delimiter `(delim, drop_trailing_paren_comma)`: only marks `drop_trailing` on
    // the INNERMOST delimiter when it is `(` — so commas inside nested generics like
    // `(Result<u8, E>,)` never contaminate the outer 1-tuple parentheses!
    let mut delim_stack: Vec<(u8, bool)> = Vec::new();
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            pending_space = !out.is_empty();
            i += 1;
            continue;
        }
        // Preserve string literals verbatim.
        if b == b'"' {
            if pending_space && last_was_word {
                out.push(' ');
            }
            pending_space = false;
            out.push('"');
            i += 1;
            while i < bytes.len() {
                let c = bytes[i];
                out.push(c as char);
                i += 1;
                if c == b'\\' && i < bytes.len() {
                    out.push(bytes[i] as char);
                    i += 1;
                } else if c == b'"' {
                    break;
                }
            }
            last_was_word = true;
            continue;
        }
        // Keep single spaces only between adjacent word-like tokens or after keywords/colons/commas
        // when disambiguating identifiers (`pub fn`, `a: T`, `impl<T> A for B`), avoiding spurious
        // diffs from rustfmt line wraps (`foo(\n    x: u32,\n)` vs `foo(x: u32)`).
        if is_word(b) {
            if pending_space && last_was_word {
                out.push(' ');
            }
            pending_space = false;
            let start = i;
            while i < bytes.len() && is_word(bytes[i]) {
                i += 1;
            }
            let word = &s[start..i];
            let next_is_colon2 = bytes.get(i..).and_then(|rest| {
                let ws = rest.iter().take_while(|b| b.is_ascii_whitespace()).count();
                rest.get(ws..ws + 2)
            }) == Some(b"::");
            if word == "self"
                && !next_is_colon2
                && let Some((b'(', flag)) = delim_stack.last_mut()
            {
                *flag = true;
            }
            out.push_str(word);
            last_was_word = true;
            continue;
        }
        pending_space = false;
        // Emit multi-char operators intact so `::`, `->`, and `=>` are never confused with
        // parameter `:` or generic closing `>`.
        if let Some(pair) = bytes.get(i..i + 2)
            && matches!(pair, b"::" | b"->" | b"=>")
        {
            out.push(pair[0] as char);
            out.push(pair[1] as char);
            i += 2;
            last_was_word = false;
            continue;
        }
        if matches!(b, b'(' | b'<' | b'[' | b'{') {
            delim_stack.push((b, false));
            out.push(b as char);
            i += 1;
            last_was_word = false;
            continue;
        }
        if matches!(b, b')' | b'>' | b']' | b'}') {
            let expected = match b {
                b')' => b'(',
                b'>' => b'<',
                b']' => b'[',
                _ => b'{',
            };
            if delim_stack.last().is_some_and(|&(d, _)| d == expected) {
                delim_stack.pop();
            }
            out.push(b as char);
            i += 1;
            last_was_word = false;
            continue;
        }
        if b == b':' {
            if let Some((b'(', flag)) = delim_stack.last_mut() {
                *flag = true;
            }
            out.push(':');
            i += 1;
            last_was_word = false;
            continue;
        }
        // Skip formatting-only trailing commas before `]` / `>` / `}`, and before `)` ONLY when
        // the enclosing `(...)` cannot be a 1-tuple `(T,)`.
        if b == b',' {
            let mut k = i + 1;
            while k < bytes.len() && bytes[k].is_ascii_whitespace() {
                k += 1;
            }
            match bytes.get(k).copied() {
                Some(b')') => {
                    if matches!(delim_stack.last(), Some(&(b'(', true))) {
                        i += 1;
                        continue;
                    }
                }
                Some(b']' | b'>' | b'}') => {
                    i += 1;
                    continue;
                }
                _ => {
                    if let Some((b'(', flag)) = delim_stack.last_mut() {
                        *flag = true;
                    }
                }
            }
        }
        // Copy UTF-8 punctuation char.
        if let Some(ch) = s[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
        last_was_word = false;
    }
    out
}

/// Extract a comment-stripped, token-normalized declaration header directly from live source
/// when the indexed signature approached `MAX_SIG_BYTES` (`4096` bytes), avoiding false equality
/// from signature truncation on very long generic/where-clause declarations.
fn extract_live_header_norm(
    loc_cache: &mut EphemeralLineCache,
    abs_file: &str,
    span_start: u32,
    span_len: u32,
    stop_at_brace: bool,
) -> Option<String> {
    let (src, _) = loc_cache.get_or_load(abs_file)?;
    let start = (span_start as usize).min(src.len());
    let end = span_start.saturating_add(span_len).min(src.len() as u32) as usize;
    if start >= end {
        return None;
    }
    let slice = src.get(start..end)?;
    let bytes = slice.as_bytes();
    let mut cleaned = String::with_capacity(slice.len().min(8192));
    let mut i = 0usize;
    let mut paren_d = 0usize;
    let mut bracket_d = 0usize;
    while i < bytes.len() {
        if bytes.get(i..i + 2) == Some(b"//") {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            cleaned.push(' ');
            continue;
        }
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
            cleaned.push(' ');
            continue;
        }
        let b = bytes[i];
        if b == b'"' {
            cleaned.push('"');
            i += 1;
            while i < bytes.len() {
                let c = bytes[i];
                cleaned.push(c as char);
                i += 1;
                if c == b'\\' && i < bytes.len() {
                    cleaned.push(bytes[i] as char);
                    i += 1;
                } else if c == b'"' {
                    break;
                }
            }
            continue;
        }
        match b {
            b'(' => paren_d += 1,
            b')' => paren_d = paren_d.saturating_sub(1),
            b'[' => bracket_d += 1,
            b']' => bracket_d = bracket_d.saturating_sub(1),
            b'{' if stop_at_brace && paren_d == 0 && bracket_d == 0 => break,
            _ => {}
        }
        if let Some(ch) = slice[i..].chars().next() {
            cleaned.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    Some(normalize_sig_tokens(&cleaned))
}

fn normalize_crate_filter(name: &str) -> String {
    name.replace('-', "_")
}

fn rel_path_clean(ws_root: &str, abs_path: &str) -> String {
    let ws = ws_root.replace('\\', "/");
    let ws_trimmed = ws.trim_end_matches('/');
    let p = abs_path.replace('\\', "/");
    if !ws_trimmed.is_empty()
        && let Some(rest) = p.strip_prefix(ws_trimmed)
    {
        return rest.trim_start_matches('/').to_owned();
    }
    let ws_nopriv = ws_trimmed.strip_prefix("/private").unwrap_or(ws_trimmed);
    let p_nopriv = p.strip_prefix("/private").unwrap_or(&p);
    if !ws_nopriv.is_empty()
        && let Some(rest) = p_nopriv.strip_prefix(ws_nopriv)
    {
        return rest.trim_start_matches('/').to_owned();
    }
    p
}

/// Build the full non-module owner chain for a definition (e.g. `enum PatNode::variant Group`
/// rather than only `variant Group`), avoiding false cross-enum collisions.
fn owner_label_for_def(view: &ShardSliceView<'_>, defs: &[DefRecord], rec: &DefRecord) -> String {
    let mut parts: Vec<String> = Vec::new();
    let mut cur_parent = rec.parent_def;
    let mut hops = 0u8;
    while cur_parent != u32::MAX && hops < 8 {
        let Some(parent) = defs.get(cur_parent as usize) else {
            break;
        };
        let pkind = unpack_kind(parent.kind_flags);
        if pkind == DefKind::Module {
            break;
        }
        let seg = match pkind {
            DefKind::Impl => {
                let (_, psig) = view.def_sig(parent);
                let hdr = parse_impl_header(psig);
                let self_ty = normalize_ws(&hdr.self_type_display);
                if let Some(tr) = hdr.trait_display {
                    let t_norm = normalize_ws(&tr);
                    let neg = if hdr.is_negative && !t_norm.starts_with('!') {
                        "!"
                    } else {
                        ""
                    };
                    format!("impl {neg}{t_norm} for {self_ty}")
                } else {
                    format!("impl {self_ty}")
                }
            }
            _ => format!(
                "{} {}",
                pkind.as_str(),
                strip_raw_ident(view.def_name(parent))
            ),
        };
        parts.push(seg);
        cur_parent = parent.parent_def;
        hops += 1;
    }
    parts.reverse();
    parts.join("::")
}

fn import_leaf_ident(path: &str, alias: &str) -> Option<String> {
    if !alias.is_empty() && alias != "_" {
        return Some(strip_raw_ident(alias).to_owned());
    }
    let last = path.rsplit("::").next().unwrap_or(path).trim();
    if last.is_empty() || last == "*" || last == "self" || last == "super" || last == "crate" {
        return None;
    }
    Some(strip_raw_ident(last).to_owned())
}

fn truncate_snippet(s: &str) -> String {
    let trimmed = s.trim();
    if trimmed.len() <= MAX_SNIPPET_CHARS {
        return trimmed.to_owned();
    }
    let mut end = MAX_SNIPPET_CHARS;
    while end > 0 && !trimmed.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}...", &trimmed[..end])
}

fn collect_snapshot_surface(
    engine: &NavEngine,
    side_label: &str,
    crate_filter_norm: Option<&str>,
    allow_live_source: bool,
    loc_cache: &mut EphemeralLineCache,
    budget: &mut DiffBudget,
    incomplete: &mut BTreeSet<String>,
) -> SnapshotSurface {
    let world = engine.world();
    let ws_root = world.workspace_root();
    let mut defs_map: BTreeMap<LogicalDefKey, Vec<SnapshotDefEntry>> = BTreeMap::new();
    let mut impls_map: BTreeMap<ImplIdentityKey, Vec<SnapshotImplEntry>> = BTreeMap::new();
    let mut imports_map: BTreeMap<(String, String), BTreeSet<(String, String)>> = BTreeMap::new();
    let mut ws_rel_files: BTreeMap<String, (u32, String)> = BTreeMap::new();
    let mut missing_crates: BTreeSet<String> = BTreeSet::new();

    if !budget.check_deadline() {
        return SnapshotSurface {
            defs: defs_map,
            impls: impls_map,
            imports: imports_map,
            ws_rel_files,
            missing_crates,
        };
    }

    for (ws_fid, wf) in world.ws_files().iter().enumerate() {
        if (ws_fid & 63) == 0 && !budget.check_deadline() {
            break;
        }
        let abs = world.str_at(wf.path_off);
        let rel = rel_path_clean(ws_root, abs);
        ws_rel_files
            .entry(rel)
            .or_insert((ws_fid as u32, abs.to_owned()));
    }

    for crate_entry in world.crates() {
        if !budget.check_deadline() {
            break;
        }
        if crate_entry.is_workspace == 0 {
            continue;
        }
        let cid = crate_entry.crate_id;
        let cname = world.crate_name(cid);
        if let Some(filt) = crate_filter_norm
            && normalize_crate_filter(cname) != filt
        {
            continue;
        }
        let Some(shard) = engine.cache().get_shard(cid) else {
            missing_crates.insert(cname.to_owned());
            incomplete.insert(format!("missing_shard:{side_label}:{cname}"));
            continue;
        };
        let view = shard.view();
        let all_defs = view.defs();
        let file_count = view.files().len();
        let mut file_active_cache: Vec<Option<bool>> = vec![None; file_count];
        let mut mod_path_cache: FxHashMap<u32, String> = FxHashMap::default();
        let mut file_rel_cache: Vec<Option<String>> = vec![None; file_count];

        let mut is_file_active = |lfid: u16| -> bool {
            if let Some(slot) = file_active_cache.get_mut(lfid as usize) {
                if let Some(v) = *slot {
                    return v;
                }
                let v = engine.is_ws_file_cfg_active(cid, Some(lfid));
                *slot = Some(v);
                v
            } else {
                engine.is_ws_file_cfg_active(cid, Some(lfid))
            }
        };

        let mut get_mod_path = |owner_mod: u32| -> String {
            mod_path_cache
                .entry(owner_mod)
                .or_insert_with(|| Resolver::module_path_fast(&view, owner_mod))
                .clone()
        };

        // Collect active method names per impl def so added/removed impls seed rebind checks.
        let mut impl_methods: BTreeMap<u32, Vec<String>> = BTreeMap::new();
        for (idx, rec) in all_defs.iter().enumerate() {
            if (idx & 255) == 0 && !budget.check_deadline() {
                break;
            }
            let kind = unpack_kind(rec.kind_flags);
            if kind == DefKind::Fn && rec.parent_def != u32::MAX {
                let (cfg_id, _) = view.def_sig(rec);
                if world.is_cfg_active(cid, cfg_id) {
                    impl_methods
                        .entry(rec.parent_def)
                        .or_default()
                        .push(strip_raw_ident(view.def_name(rec)).to_owned());
                }
            }
        }

        // Collect active module imports to detect import-driven call rebindings.
        for (imp_idx, edge) in view.imports().iter().enumerate() {
            if (imp_idx & 63) == 0 && !budget.check_deadline() {
                break;
            }
            let cfg_id = import_cfg_id(edge.flags_cfg);
            if !world.is_cfg_active(cid, cfg_id) {
                continue;
            }
            let mpath = get_mod_path(edge.src_mod);
            let ipath = view.str_at(edge.path_off).to_owned();
            let ialias = view.str_at(edge.alias_name).to_owned();
            imports_map
                .entry((cname.to_owned(), mpath))
                .or_default()
                .insert((ipath, ialias));
        }

        // Track which local_def indices correspond to explicit `DefKind::Impl` blocks so we can
        // also detect derived `ImplRecord`s attached to `struct`/`enum`/`union` definitions.
        let mut explicit_impl_defs: BTreeSet<u32> = BTreeSet::new();

        for (local_idx, rec) in all_defs.iter().enumerate() {
            if (local_idx & 31) == 0 && !budget.check_deadline() {
                break;
            }
            let local_def = local_idx as u32;
            let kind = unpack_kind(rec.kind_flags);
            let (cfg_id, sig) = view.def_sig(rec);
            if !world.is_cfg_active(cid, cfg_id) {
                continue;
            }
            if !is_file_active(rec.file_id) {
                continue;
            }
            let abs_file = view.file_path(rec.file_id);
            let rel_file = if let Some(slot) = file_rel_cache.get_mut(rec.file_id as usize) {
                slot.get_or_insert_with(|| rel_path_clean(ws_root, abs_file))
                    .clone()
            } else {
                rel_path_clean(ws_root, abs_file)
            };

            let owner_mod = Resolver::def_owner_mod_fast(&view, local_def);
            let module_path = get_mod_path(owner_mod);

            if kind == DefKind::Impl {
                explicit_impl_defs.insert(local_def);
                let hdr = parse_impl_header(sig);
                let trait_name = hdr.trait_display.map(|t| {
                    let t_norm = normalize_ws(&t);
                    if hdr.is_negative && !t_norm.starts_with('!') {
                        format!("!{t_norm}")
                    } else {
                        t_norm
                    }
                });
                let self_type = normalize_ws(&hdr.self_type_display);
                let methods = impl_methods.remove(&local_def).unwrap_or_default();
                let norm_signature = if sig.len() >= SIG_TRUNCATION_THRESHOLD || rec.span_len > 4096
                {
                    if allow_live_source && budget.check_deadline() {
                        match extract_live_header_norm(
                            loc_cache,
                            abs_file,
                            rec.span_start,
                            rec.span_len,
                            true,
                        ) {
                            Some(full) => full,
                            None => {
                                incomplete.insert("truncated_signature_comparison".to_owned());
                                normalize_sig_tokens(sig)
                            }
                        }
                    } else {
                        incomplete.insert("truncated_signature_comparison".to_owned());
                        normalize_sig_tokens(sig)
                    }
                } else {
                    normalize_sig_tokens(sig)
                };
                let ikey = ImplIdentityKey {
                    crate_name: cname.to_owned(),
                    module_path: module_path.clone(),
                    norm_signature,
                };
                impls_map.entry(ikey).or_default().push(SnapshotImplEntry {
                    crate_name: cname.to_owned(),
                    module_path,
                    trait_name,
                    self_type,
                    signature: sig.to_owned(),
                    rel_file,
                    abs_file: abs_file.to_owned(),
                    span_start: rec.span_start,
                    method_names: methods,
                    derived: false,
                });
                continue;
            }

            let vis = unpack_vis(rec.kind_flags);
            let owner = owner_label_for_def(&view, all_defs, rec);
            let name = strip_raw_ident(view.def_name(rec)).to_owned();
            if name.is_empty() {
                continue;
            }
            let key = LogicalDefKey {
                crate_name: cname.to_owned(),
                module_path,
                kind: kind.as_str().to_owned(),
                owner,
                name,
            };
            defs_map.entry(key).or_default().push(SnapshotDefEntry {
                gid: GlobalDefId {
                    crate_id: cid,
                    local_def,
                },
                crate_name: cname.to_owned(),
                kind,
                vis,
                signature: sig.to_owned(),
                norm_signature: normalize_sig_tokens(sig),
                rel_file,
                abs_file: abs_file.to_owned(),
                span_start: rec.span_start,
                span_len: rec.span_len,
            });
        }

        // Also capture synthesized `#[derive(...)]` impl records whose `local_def` points at the
        // target `struct`/`enum`/`union` rather than an explicit `DefKind::Impl`.
        for (irec_idx, irec) in view.impls().iter().enumerate() {
            if (irec_idx & 63) == 0 && !budget.check_deadline() {
                break;
            }
            if !world.is_cfg_active(cid, irec.cfg_id()) {
                continue;
            }
            let ldef = irec.local_def_id();
            if explicit_impl_defs.contains(&ldef) {
                continue;
            }
            let Some(rec) = all_defs.get(ldef as usize) else {
                continue;
            };
            if !is_file_active(rec.file_id) {
                continue;
            }
            let self_name = strip_raw_ident(view.def_name(rec)).to_owned();
            if self_name.is_empty() {
                continue;
            }
            let owner_mod = Resolver::def_owner_mod_fast(&view, ldef);
            let module_path = get_mod_path(owner_mod);
            let abs_file = view.file_path(rec.file_id);
            let rel_file = rel_path_clean(ws_root, abs_file);
            let derive_tag = format!("derive(trait#{:016x})", irec.trait_key);
            let norm_sig = format!("impl {derive_tag} for {self_name}");
            let ikey = ImplIdentityKey {
                crate_name: cname.to_owned(),
                module_path: module_path.clone(),
                norm_signature: norm_sig.clone(),
            };
            impls_map.entry(ikey).or_default().push(SnapshotImplEntry {
                crate_name: cname.to_owned(),
                module_path,
                trait_name: Some(derive_tag),
                self_type: self_name,
                signature: norm_sig,
                rel_file,
                abs_file: abs_file.to_owned(),
                span_start: rec.span_start,
                method_names: Vec::new(),
                derived: true,
            });
        }
    }

    SnapshotSurface {
        defs: defs_map,
        impls: impls_map,
        imports: imports_map,
        ws_rel_files,
        missing_crates,
    }
}

fn line_at_offset(loc_cache: &mut EphemeralLineCache, abs_file: &str, offset: u32) -> u32 {
    loc_cache
        .get_or_load(abs_file)
        .map(|(_, idx)| idx.line_col(offset).0)
        .unwrap_or(1)
}

fn logical_target_for_resolved_def(engine: &NavEngine, def: &ResolvedDef) -> (String, bool, bool) {
    if let Some(shard) = engine.cache().get_shard(def.crate_id) {
        let view = shard.view();
        let all_defs = view.defs();
        if let Some(rec) = all_defs.get(def.local_def as usize) {
            let owner = owner_label_for_def(&view, all_defs, rec);
            let is_trait = owner.starts_with("trait ")
                || (owner.starts_with("impl ") && owner.contains(" for "));
            let is_inherent = owner.starts_with("impl ") && !owner.contains(" for ");
            let key = LogicalDefKey {
                crate_name: def.crate_name.clone(),
                module_path: def.module_path.clone(),
                kind: def.kind.clone(),
                owner,
                name: strip_raw_ident(&def.name).to_owned(),
            };
            return (key.display_path(), is_trait, is_inherent);
        }
    }
    let key = LogicalDefKey {
        crate_name: def.crate_name.clone(),
        module_path: def.module_path.clone(),
        kind: def.kind.clone(),
        owner: String::new(),
        name: strip_raw_ident(&def.name).to_owned(),
    };
    (key.display_path(), false, false)
}

/// Returns `true` when `rest` (the text immediately following a candidate identifier) begins
/// an actual call invocation: either `(...)` directly or a balanced turbofish `::<...>(...)`
/// (handling `->` / `=>`, nested `{ ... }` const generic expressions like `{8 >> 1}`, and
/// intervening comments like `pick::<u8> /* marker */ ()`, while rejecting function-item
/// values such as `let f = run::<u8>;`).
fn looks_like_call_after(rest: &str) -> bool {
    fn skip_ws_and_comments(s: &str) -> &str {
        let bytes = s.as_bytes();
        let mut i = 0usize;
        loop {
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if bytes.get(i..i + 2) == Some(b"/*") {
                i += 2;
                let mut d = 1usize;
                while i + 1 < bytes.len() && d > 0 {
                    if bytes[i] == b'/' && bytes[i + 1] == b'*' {
                        d += 1;
                        i += 2;
                    } else if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                        d -= 1;
                        i += 2;
                    } else {
                        i += 1;
                    }
                }
                continue;
            }
            if bytes.get(i..i + 2) == Some(b"//") {
                i += 2;
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
                continue;
            }
            break;
        }
        &s[i..]
    }
    let rest = skip_ws_and_comments(rest);
    if rest.starts_with('(') {
        return true;
    }
    if let Some(after_tf) = rest.strip_prefix("::<") {
        let bytes = after_tf.as_bytes();
        let mut angle_depth = 1usize;
        let mut brace_depth = 0usize;
        let mut paren_depth = 0usize;
        let mut bracket_depth = 0usize;
        let mut i = 0usize;
        while i < bytes.len() && angle_depth > 0 {
            if bytes.get(i..i + 2) == Some(b"/*") {
                i += 2;
                let mut d = 1usize;
                while i + 1 < bytes.len() && d > 0 {
                    if bytes[i] == b'/' && bytes[i + 1] == b'*' {
                        d += 1;
                        i += 2;
                    } else if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                        d -= 1;
                        i += 2;
                    } else {
                        i += 1;
                    }
                }
                continue;
            }
            if let Some(pair) = bytes.get(i..i + 2)
                && matches!(pair, b"->" | b"=>")
            {
                i += 2;
                continue;
            }
            match bytes[i] {
                b'{' => brace_depth += 1,
                b'}' => brace_depth = brace_depth.saturating_sub(1),
                b'(' => paren_depth += 1,
                b')' => paren_depth = paren_depth.saturating_sub(1),
                b'[' => bracket_depth += 1,
                b']' => bracket_depth = bracket_depth.saturating_sub(1),
                b'<' if brace_depth == 0 && paren_depth == 0 && bracket_depth == 0 => {
                    angle_depth += 1;
                }
                b'>' if brace_depth == 0 && paren_depth == 0 && bracket_depth == 0 => {
                    angle_depth -= 1;
                }
                _ => {}
            }
            i += 1;
        }
        if angle_depth == 0 {
            return skip_ws_and_comments(&after_tf[i..]).starts_with('(');
        }
    }
    false
}

fn type_alias_rhs_head(sig: &str) -> Option<String> {
    let (_, rhs) = sig.split_once('=')?;
    let rhs = rhs.trim().trim_end_matches(';').trim();
    let ty = parse_type_expr(rhs)?;
    ty.head_name().map(|h| strip_raw_ident(h).to_owned())
}

fn self_type_head_ident(self_type: &str) -> Option<String> {
    parse_type_expr(self_type).and_then(|t| t.head_name().map(|h| strip_raw_ident(h).to_owned()))
}

fn is_non_callable_rust_kw(ident: &str) -> bool {
    matches!(
        ident,
        "if" | "else"
            | "while"
            | "for"
            | "in"
            | "match"
            | "loop"
            | "return"
            | "break"
            | "continue"
            | "let"
            | "fn"
            | "pub"
            | "struct"
            | "enum"
            | "union"
            | "impl"
            | "trait"
            | "type"
            | "const"
            | "static"
            | "mod"
            | "use"
            | "where"
            | "unsafe"
            | "async"
            | "await"
            | "move"
            | "ref"
            | "mut"
            | "as"
            | "extern"
            | "crate"
            | "super"
            | "self"
            | "Self"
    )
}

/// Find identifier occurrences on `line` that are plausible call sites (ignoring comments,
/// string literals, `fn <ident>` declarations, and non-call turbofish values like `run::<u8>;`).
fn find_callable_ident_occurrences_in_line(line: &str, ident: &str) -> Vec<usize> {
    let bytes = line.as_bytes();
    let needle = ident.as_bytes();
    if needle.is_empty() || needle.len() > bytes.len() {
        return Vec::new();
    }
    let is_ident_byte = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b >= 0x80;
    let mut out = Vec::new();
    let mut i = 0usize;
    let mut in_str = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if b == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if b == b'"' {
            in_str = true;
            i += 1;
            continue;
        }
        if bytes.get(i..i + 2) == Some(b"//") {
            break;
        }
        if bytes.get(i..i + 2) == Some(b"/*") {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            continue;
        }
        if i + needle.len() <= bytes.len() && &bytes[i..i + needle.len()] == needle {
            let prev_ok = i == 0 || !is_ident_byte(bytes[i - 1]);
            let end = i + needle.len();
            let next_ok = end == bytes.len() || !is_ident_byte(bytes[end]);
            if prev_ok && next_ok {
                let prefix = line[..i].trim_end();
                let is_fn_decl = prefix.ends_with("fn")
                    && (prefix.len() == 2 || !is_ident_byte(prefix.as_bytes()[prefix.len() - 3]));
                if !is_fn_decl && looks_like_call_after(line[end..].trim_start()) {
                    out.push(i);
                }
            }
            i = end;
        } else {
            i += 1;
        }
    }
    out
}

/// Find ALL callable identifiers `(col0, ident)` on `line` (used for unchanged call lines inside
/// paired functions whose body changed, e.g. `let x = A;` -> `let x = B;` before `x.run()`).
fn find_all_callable_idents_in_line(line: &str) -> Vec<(usize, &str)> {
    let bytes = line.as_bytes();
    let is_ident_start = |b: u8| b.is_ascii_alphabetic() || b == b'_' || b >= 0x80;
    let is_ident_byte = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b >= 0x80;
    let mut out = Vec::new();
    let mut i = 0usize;
    let mut in_str = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if b == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if b == b'"' {
            in_str = true;
            i += 1;
            continue;
        }
        if bytes.get(i..i + 2) == Some(b"//") {
            break;
        }
        if bytes.get(i..i + 2) == Some(b"/*") {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            continue;
        }
        if is_ident_start(b) {
            let start = i;
            i += 1;
            while i < bytes.len() && is_ident_byte(bytes[i]) {
                i += 1;
            }
            let ident = &line[start..i];
            if !is_non_callable_rust_kw(ident) {
                let prefix = line[..start].trim_end();
                let is_fn_decl = prefix.ends_with("fn")
                    && (prefix.len() == 2 || !is_ident_byte(prefix.as_bytes()[prefix.len() - 3]));
                if !is_fn_decl && looks_like_call_after(line[i..].trim_start()) {
                    out.push((start, ident));
                }
            }
        } else {
            i += 1;
        }
    }
    out
}

/// Compare two independent indexed snapshots (`base` vs `head`) and report removed/added items,
/// original callers of deleted items, signature/visibility changes, workspace impl changes, and
/// enclosing-function-paired call-site dispatch rebindings.
pub fn compute_semantic_diff(
    base: &NavEngine,
    head: &NavEngine,
    opts: &SemanticDiffOptions,
) -> SemanticDiffReport {
    base.reset_missing_shard_count();
    head.reset_missing_shard_count();

    let crate_filter_norm = opts.crate_filter.as_deref().map(normalize_crate_filter);
    let mut incomplete: BTreeSet<String> = BTreeSet::new();
    let mut budget = DiffBudget::new(opts);

    let mut base_loc_cache = EphemeralLineCache::new();
    let mut head_loc_cache = EphemeralLineCache::new();

    let SnapshotSurface {
        defs: base_defs,
        impls: base_impls,
        imports: base_imports,
        ws_rel_files: _base_files,
        missing_crates: base_missing_crates,
    } = collect_snapshot_surface(
        base,
        "base",
        crate_filter_norm.as_deref(),
        !opts.skip_base_live_source,
        &mut base_loc_cache,
        &mut budget,
        &mut incomplete,
    );
    let SnapshotSurface {
        defs: head_defs,
        impls: head_impls,
        imports: head_imports,
        ws_rel_files: head_files,
        missing_crates: head_missing_crates,
    } = collect_snapshot_surface(
        head,
        "head",
        crate_filter_norm.as_deref(),
        !opts.skip_head_live_source,
        &mut head_loc_cache,
        &mut budget,
        &mut incomplete,
    );

    // Symmetrically exclude any crate whose shard was missing on EITHER side so missing shards
    // never fabricate fake additions or removals.
    let excluded_crates: BTreeSet<String> = base_missing_crates
        .union(&head_missing_crates)
        .cloned()
        .collect();

    let mut all_keys: BTreeSet<&LogicalDefKey> = BTreeSet::new();
    let mut removed_pending: Vec<(&LogicalDefKey, &SnapshotDefEntry)> = Vec::new();
    let mut added_defs: Vec<AddedDef> = Vec::new();
    let mut sig_changed_pending: Vec<(&LogicalDefKey, &SnapshotDefEntry, &SnapshotDefEntry)> =
        Vec::new();
    let mut ambiguous_mappings: Vec<AmbiguousDefMapping> = Vec::new();
    let mut rebind_candidate_names: BTreeSet<String> = BTreeSet::new();
    let mut changed_type_alias_names: BTreeSet<String> = BTreeSet::new();
    let mut changed_type_alias_targets: BTreeSet<String> = BTreeSet::new();
    let mut all_type_aliases: BTreeMap<String, Vec<String>> = BTreeMap::new();
    if budget.check_deadline() {
        'keys_collect: for def_map in [&base_defs, &head_defs] {
            for (i, (k, entries)) in def_map.iter().enumerate() {
                if (i & 63) == 0 && !budget.check_deadline() {
                    break 'keys_collect;
                }
                all_keys.insert(k);
                for (ei, e) in entries.iter().enumerate() {
                    if (ei & 63) == 0 && !budget.check_deadline() {
                        break 'keys_collect;
                    }
                    if e.kind == DefKind::TypeAlias
                        && let Some(rh) = type_alias_rhs_head(&e.signature)
                    {
                        all_type_aliases.entry(k.name.clone()).or_default().push(rh);
                    }
                }
            }
        }
    }
    // Uniquely paired functions in shared relative files for sound call-site rebind pairing.
    let mut paired_fns: Vec<(String, String, u32, u32, String, u32, u32)> = Vec::new();

    for (idx, key) in all_keys.into_iter().enumerate() {
        if (idx & 31) == 0 && !budget.check_deadline() {
            break;
        }
        if excluded_crates.contains(&key.crate_name) {
            continue;
        }
        let b_list = base_defs.get(key).map(Vec::as_slice).unwrap_or(&[]);
        let h_list = head_defs.get(key).map(Vec::as_slice).unwrap_or(&[]);

        if b_list.len() > 1 || h_list.len() > 1 {
            if b_list.len() != h_list.len()
                && (b_list.iter().any(|d| d.kind == DefKind::Fn)
                    || h_list.iter().any(|d| d.kind == DefKind::Fn))
            {
                rebind_candidate_names.insert(key.name.clone());
            }
            ambiguous_mappings.push(AmbiguousDefMapping {
                logical_path: key.display_path(),
                kind: key.kind.clone(),
                base_count: b_list.len(),
                head_count: h_list.len(),
            });
            continue;
        }

        match (b_list.first(), h_list.first()) {
            (Some(b), None) => {
                if b.kind == DefKind::Fn {
                    rebind_candidate_names.insert(key.name.clone());
                } else if b.kind == DefKind::TypeAlias {
                    changed_type_alias_names.insert(key.name.clone());
                    if let Some(rh) = type_alias_rhs_head(&b.signature) {
                        changed_type_alias_targets.insert(rh);
                    }
                }
                if opts.pub_only && b.vis != Visibility::Pub {
                    continue;
                }
                removed_pending.push((key, b));
            }
            (None, Some(h)) => {
                if h.kind == DefKind::Fn {
                    rebind_candidate_names.insert(key.name.clone());
                } else if h.kind == DefKind::TypeAlias {
                    changed_type_alias_names.insert(key.name.clone());
                    if let Some(rh) = type_alias_rhs_head(&h.signature) {
                        changed_type_alias_targets.insert(rh);
                    }
                }
                if opts.pub_only && h.vis != Visibility::Pub {
                    continue;
                }
                let head_line = if opts.skip_head_live_source || !budget.check_deadline() {
                    0
                } else {
                    line_at_offset(&mut head_loc_cache, &h.abs_file, h.span_start)
                };
                added_defs.push(AddedDef {
                    logical_path: key.display_path(),
                    crate_name: h.crate_name.clone(),
                    kind: h.kind.as_str().to_owned(),
                    visibility: h.vis.as_str().to_owned(),
                    signature: h.signature.clone(),
                    head_file: h.rel_file.clone(),
                    head_line,
                });
            }
            (Some(b), Some(h)) => {
                if b.kind == DefKind::Fn
                    && h.kind == DefKind::Fn
                    && b.rel_file == h.rel_file
                    && b.span_len > 0
                    && h.span_len > 0
                {
                    paired_fns.push((
                        b.rel_file.clone(),
                        b.abs_file.clone(),
                        b.span_start,
                        b.span_len,
                        h.abs_file.clone(),
                        h.span_start,
                        h.span_len,
                    ));
                }
                // Any item whose source span exceeds `MAX_SIG_BYTES` (4096) could have been
                // truncated by whole-token breaking in `extract::format_sig_text` even when the
                // stored prefix is shorter than `SIG_TRUNCATION_THRESHOLD` (e.g. a 4096-char ident).
                let sig_maybe_truncated = b.kind != DefKind::Module
                    && (b.signature.len() >= SIG_TRUNCATION_THRESHOLD
                        || h.signature.len() >= SIG_TRUNCATION_THRESHOLD
                        || b.span_len > 4096
                        || h.span_len > 4096);
                let sig_equal = if b.norm_signature != h.norm_signature {
                    false
                } else if sig_maybe_truncated {
                    if !opts.skip_base_live_source
                        && !opts.skip_head_live_source
                        && budget.check_deadline()
                    {
                        let stop_at_brace = matches!(
                            b.kind,
                            DefKind::Fn
                                | DefKind::Trait
                                | DefKind::Struct
                                | DefKind::Enum
                                | DefKind::Union
                                | DefKind::Impl
                        );
                        match (
                            extract_live_header_norm(
                                &mut base_loc_cache,
                                &b.abs_file,
                                b.span_start,
                                b.span_len,
                                stop_at_brace,
                            ),
                            extract_live_header_norm(
                                &mut head_loc_cache,
                                &h.abs_file,
                                h.span_start,
                                h.span_len,
                                stop_at_brace,
                            ),
                        ) {
                            (Some(bh), Some(hh)) => bh == hh,
                            _ => {
                                incomplete.insert("truncated_signature_comparison".to_owned());
                                true
                            }
                        }
                    } else {
                        incomplete.insert("truncated_signature_comparison".to_owned());
                        true
                    }
                } else {
                    true
                };
                if b.vis == h.vis && sig_equal {
                    continue;
                }
                if b.kind == DefKind::Fn {
                    rebind_candidate_names.insert(key.name.clone());
                } else if b.kind == DefKind::TypeAlias {
                    changed_type_alias_names.insert(key.name.clone());
                    if let Some(rh) = type_alias_rhs_head(&b.signature) {
                        changed_type_alias_targets.insert(rh);
                    }
                    if let Some(rh) = type_alias_rhs_head(&h.signature) {
                        changed_type_alias_targets.insert(rh);
                    }
                }
                if opts.pub_only && b.vis != Visibility::Pub && h.vis != Visibility::Pub {
                    continue;
                }
                sig_changed_pending.push((key, b, h));
            }
            (None, None) => {}
        }
    }

    // Transitively expand indirect type-alias chains (`type A1 = A; type A2 = A1;`) so changing
    // `A1` -> `B` expands both `changed_type_alias_names` (`{A1, A2}`) and
    // `changed_type_alias_targets` (`{A, B}`) before seeding methods from `impl A` / `impl B`.
    if (!changed_type_alias_names.is_empty() || !changed_type_alias_targets.is_empty())
        && budget.check_deadline()
    {
        'alias_expand: for _ in 0..8 {
            if !budget.check_deadline() {
                break;
            }
            let mut progressed = false;
            for (i, (aname, rhs_list)) in all_type_aliases.iter().enumerate() {
                if (i & 63) == 0 && !budget.check_deadline() {
                    break 'alias_expand;
                }
                if rhs_list
                    .iter()
                    .any(|r| changed_type_alias_names.contains(r))
                    && changed_type_alias_names.insert(aname.clone())
                {
                    progressed = true;
                }
            }
            let cur_targets: Vec<String> = changed_type_alias_targets.iter().cloned().collect();
            for (i, t) in cur_targets.into_iter().enumerate() {
                if (i & 63) == 0 && !budget.check_deadline() {
                    break 'alias_expand;
                }
                if let Some(rhs_list) = all_type_aliases.get(&t) {
                    for (ri, r) in rhs_list.iter().enumerate() {
                        if (ri & 63) == 0 && !budget.check_deadline() {
                            break 'alias_expand;
                        }
                        if changed_type_alias_targets.insert(r.clone()) {
                            progressed = true;
                        }
                    }
                }
            }
            if !progressed {
                break;
            }
        }
    }

    // Seed rebind candidate methods from changed `type Alias = A` -> `type Alias = B` targets so
    // unchanged callers like `fn caller(x: &Alias) { x.run() }` or `make_alias().run()` catch
    // silent dispatch rebinding even when both `impl A` and `impl B` already existed!
    if !changed_type_alias_targets.is_empty() && budget.check_deadline() {
        'impl_seed: for impl_map in [&base_impls, &head_impls] {
            for (i, entries) in impl_map.values().enumerate() {
                if (i & 63) == 0 && !budget.check_deadline() {
                    break 'impl_seed;
                }
                for (ei, ent) in entries.iter().enumerate() {
                    if (ei & 63) == 0 && !budget.check_deadline() {
                        break 'impl_seed;
                    }
                    if let Some(sh) = self_type_head_ident(&ent.self_type)
                        && changed_type_alias_targets.contains(&sh)
                    {
                        for (mi, m) in ent.method_names.iter().enumerate() {
                            if (mi & 63) == 0 && !budget.check_deadline() {
                                break 'impl_seed;
                            }
                            rebind_candidate_names.insert(m.clone());
                        }
                    }
                }
            }
        }
    }

    // Seed rebind candidate identifiers from changed imports (e.g. `use a::run;` -> `use b::run;`).
    let mut had_glob_import_change = false;
    if budget.check_deadline() {
        let mut all_import_scopes: BTreeSet<&(String, String)> = BTreeSet::new();
        'imp_keys: for imp_map in [&base_imports, &head_imports] {
            for (ki, k) in imp_map.keys().enumerate() {
                if (ki & 63) == 0 && !budget.check_deadline() {
                    break 'imp_keys;
                }
                all_import_scopes.insert(k);
            }
        }
        'imp_scopes: for (scope_idx, scope) in all_import_scopes.into_iter().enumerate() {
            if (scope_idx & 63) == 0 && !budget.check_deadline() {
                break;
            }
            if excluded_crates.contains(&scope.0) {
                continue;
            }
            let b_set = base_imports.get(scope);
            let h_set = head_imports.get(scope);
            if b_set == h_set {
                continue;
            }
            let empty = BTreeSet::new();
            let bs = b_set.unwrap_or(&empty);
            let hs = h_set.unwrap_or(&empty);
            for (di, (ipath, ialias)) in bs.symmetric_difference(hs).enumerate() {
                if (di & 63) == 0 && !budget.check_deadline() {
                    break 'imp_scopes;
                }
                if ipath.ends_with("::*") || ipath == "*" {
                    had_glob_import_change = true;
                } else if let Some(leaf) = import_leaf_ident(ipath, ialias) {
                    rebind_candidate_names.insert(leaf);
                }
            }
        }
    }
    if had_glob_import_change {
        incomplete.insert("glob_import_rebind_scope_unbounded".to_owned());
    }

    // Compare workspace impl surfaces by multiset of `(crate, module, normalized_full_signature)`.
    let mut impl_changes: Vec<ImplChange> = Vec::new();
    if budget.check_deadline() {
        let mut all_impl_keys: BTreeSet<&ImplIdentityKey> = BTreeSet::new();
        'impl_keys: for imp_map in [&base_impls, &head_impls] {
            for (ki, k) in imp_map.keys().enumerate() {
                if (ki & 63) == 0 && !budget.check_deadline() {
                    break 'impl_keys;
                }
                all_impl_keys.insert(k);
            }
        }
        'impl_cmp: for (ik_idx, ikey) in all_impl_keys.into_iter().enumerate() {
            if (ik_idx & 31) == 0 && !budget.check_deadline() {
                break;
            }
            if excluded_crates.contains(&ikey.crate_name) {
                continue;
            }
            let b_list = base_impls.get(ikey).map(Vec::as_slice).unwrap_or(&[]);
            let h_list = head_impls.get(ikey).map(Vec::as_slice).unwrap_or(&[]);
            if b_list.len() > h_list.len() {
                let delta = b_list.len() - h_list.len();
                for (di, b) in b_list.iter().take(delta).enumerate() {
                    if (di & 31) == 0 && !budget.check_deadline() {
                        break 'impl_cmp;
                    }
                    for (mi, m) in b.method_names.iter().enumerate() {
                        if (mi & 63) == 0 && !budget.check_deadline() {
                            break 'impl_cmp;
                        }
                        rebind_candidate_names.insert(m.clone());
                    }
                    let line = if opts.skip_base_live_source || !budget.check_deadline() {
                        0
                    } else {
                        line_at_offset(&mut base_loc_cache, &b.abs_file, b.span_start)
                    };
                    impl_changes.push(ImplChange {
                        change: "removed".to_owned(),
                        crate_name: b.crate_name.clone(),
                        module_path: b.module_path.clone(),
                        trait_name: b.trait_name.clone(),
                        self_type: b.self_type.clone(),
                        signature: b.signature.clone(),
                        file: b.rel_file.clone(),
                        line,
                        derived: b.derived,
                    });
                }
            } else if h_list.len() > b_list.len() {
                let delta = h_list.len() - b_list.len();
                for (di, h) in h_list.iter().take(delta).enumerate() {
                    if (di & 31) == 0 && !budget.check_deadline() {
                        break 'impl_cmp;
                    }
                    for (mi, m) in h.method_names.iter().enumerate() {
                        if (mi & 63) == 0 && !budget.check_deadline() {
                            break 'impl_cmp;
                        }
                        rebind_candidate_names.insert(m.clone());
                    }
                    let line = if opts.skip_head_live_source || !budget.check_deadline() {
                        0
                    } else {
                        line_at_offset(&mut head_loc_cache, &h.abs_file, h.span_start)
                    };
                    impl_changes.push(ImplChange {
                        change: "added".to_owned(),
                        crate_name: h.crate_name.clone(),
                        module_path: h.module_path.clone(),
                        trait_name: h.trait_name.clone(),
                        self_type: h.self_type.clone(),
                        signature: h.signature.clone(),
                        file: h.rel_file.clone(),
                        line,
                        derived: h.derived,
                    });
                }
            }
        }
    }

    // Apply `--limit` BEFORE expensive `find_refs` enrichment so large diffs stay fast and bounded.
    let mut truncated = budget.stop_reason.is_some();
    let mut truncation_reason = budget.stop_reason.map(str::to_owned);
    if opts.limit > 0 {
        let cap = opts.limit;
        if removed_pending.len() > cap {
            removed_pending.truncate(cap);
            truncated = true;
            truncation_reason.get_or_insert_with(|| "limit_reached".to_owned());
        }
        if sig_changed_pending.len() > cap {
            sig_changed_pending.truncate(cap);
            truncated = true;
            truncation_reason.get_or_insert_with(|| "limit_reached".to_owned());
        }
    }

    // Enrich retained `removed_defs` with original callers resolved from `base`.
    let head_ws_root = head.world().workspace_root();
    let base_ws_root = base.world().workspace_root();
    let mut any_callers_capped = false;
    let mut any_affected_files_capped = false;
    let mut removed_defs: Vec<RemovedDef> = Vec::with_capacity(removed_pending.len());
    for (key, b) in removed_pending {
        if !budget.check_deadline() {
            incomplete.insert("enrichment_stopped_budget".to_owned());
            break;
        }
        let base_line = if opts.skip_base_live_source {
            0
        } else {
            line_at_offset(&mut base_loc_cache, &b.abs_file, b.span_start)
        };
        let absent_from_head_index = !head_files.contains_key(&b.rel_file);
        let file_deleted = absent_from_head_index
            && !opts.skip_head_live_source
            && !Path::new(head_ws_root).join(&b.rel_file).exists();
        let mut original_callers = Vec::new();
        let mut original_ref_count = None;
        let mut callers_truncated = false;
        if opts.skip_base_live_source {
            callers_truncated = true;
            incomplete.insert("base_live_source_skipped_stale".to_owned());
        } else if budget.try_step() {
            let missing_before = base.missing_shard_count();
            let rem_cand = budget.remaining_candidates();
            match base.find_refs_for_def_with_budget(
                b.gid,
                0,
                false,
                budget.deadline,
                rem_cand,
                &mut base_loc_cache,
            ) {
                Ok(rep) => {
                    let missing_delta = base.missing_shard_count() > missing_before;
                    if missing_delta {
                        incomplete.insert("missing_external_shard:base".to_owned());
                    }
                    budget.record_work(rep.fns_parsed);
                    for inc in &rep.incomplete {
                        if inc == "compute_budget_time_exceeded" && budget.stop_reason.is_none() {
                            budget.stop_reason = Some("compute_budget_time_exceeded");
                        } else if inc == "compute_budget_candidates_exceeded"
                            && budget.stop_reason.is_none()
                        {
                            budget.stop_reason = Some("compute_budget_candidates_exceeded");
                        }
                        incomplete.insert(inc.clone());
                    }
                    let has_explain_audit_gaps = rep.evidence.as_ref().is_some_and(|ev| {
                        ev.unresolved_sites > 0
                            || ev.skipped_candidates > 0
                            || (rep.hits.is_empty() && !ev.audit_blockers.is_empty())
                    });
                    if rep.hits.is_empty()
                        && let Some(ref ev) = rep.evidence
                    {
                        for bl in &ev.audit_blockers {
                            incomplete.insert(format!("base_audit_blocker:{bl}"));
                        }
                    }
                    let is_partial = rep.truncated
                        || !rep.incomplete.is_empty()
                        || missing_delta
                        || has_explain_audit_gaps;
                    original_ref_count = if is_partial {
                        None
                    } else {
                        Some(rep.hits.len())
                    };
                    if rep.hits.len() > DEFAULT_REFS_PER_REMOVED {
                        callers_truncated = true;
                        any_callers_capped = true;
                    }
                    if is_partial {
                        callers_truncated = true;
                    }
                    for h in rep.hits.into_iter().take(DEFAULT_REFS_PER_REMOVED) {
                        original_callers.push(SemanticDiffRef {
                            file: rel_path_clean(base_ws_root, &h.file),
                            line: h.line,
                            col: h.col,
                            enclosing_fn: h.enclosing_fn,
                            context: h.context,
                        });
                    }
                }
                Err(_) => {
                    callers_truncated = true;
                    incomplete.insert("base_refs_lookup_failed".to_owned());
                }
            }
        } else {
            callers_truncated = true;
        }
        removed_defs.push(RemovedDef {
            logical_path: key.display_path(),
            crate_name: b.crate_name.clone(),
            kind: b.kind.as_str().to_owned(),
            visibility: b.vis.as_str().to_owned(),
            signature: b.signature.clone(),
            base_file: b.rel_file.clone(),
            base_line,
            absent_from_head_index,
            file_deleted,
            original_ref_count,
            original_callers,
            callers_truncated,
        });
    }

    // Enrich retained `signature_changed` items with `head` reference counts and affected files.
    let mut signature_changed: Vec<SignatureChange> = Vec::with_capacity(sig_changed_pending.len());
    for (key, b, h) in sig_changed_pending {
        if !budget.check_deadline() {
            incomplete.insert("enrichment_stopped_budget".to_owned());
            break;
        }
        let head_line = if opts.skip_head_live_source {
            0
        } else {
            line_at_offset(&mut head_loc_cache, &h.abs_file, h.span_start)
        };
        let mut head_ref_count = None;
        let mut affected_files_set: BTreeSet<String> = BTreeSet::new();
        let mut affected_files_truncated = false;
        if opts.skip_head_live_source {
            affected_files_truncated = true;
            incomplete.insert("head_live_source_skipped_stale".to_owned());
        } else if budget.try_step() {
            let missing_before = head.missing_shard_count();
            let rem_cand = budget.remaining_candidates();
            match head.find_refs_for_def_with_budget(
                h.gid,
                0,
                false,
                budget.deadline,
                rem_cand,
                &mut head_loc_cache,
            ) {
                Ok(rep) => {
                    let missing_delta = head.missing_shard_count() > missing_before;
                    if missing_delta {
                        incomplete.insert("missing_external_shard:head".to_owned());
                    }
                    budget.record_work(rep.fns_parsed);
                    for inc in &rep.incomplete {
                        if inc == "compute_budget_time_exceeded" && budget.stop_reason.is_none() {
                            budget.stop_reason = Some("compute_budget_time_exceeded");
                        } else if inc == "compute_budget_candidates_exceeded"
                            && budget.stop_reason.is_none()
                        {
                            budget.stop_reason = Some("compute_budget_candidates_exceeded");
                        }
                        incomplete.insert(inc.clone());
                    }
                    let has_explain_audit_gaps = rep.evidence.as_ref().is_some_and(|ev| {
                        ev.unresolved_sites > 0
                            || ev.skipped_candidates > 0
                            || (rep.hits.is_empty() && !ev.audit_blockers.is_empty())
                    });
                    if rep.hits.is_empty()
                        && let Some(ref ev) = rep.evidence
                    {
                        for bl in &ev.audit_blockers {
                            incomplete.insert(format!("head_audit_blocker:{bl}"));
                        }
                    }
                    let is_partial = rep.truncated
                        || !rep.incomplete.is_empty()
                        || missing_delta
                        || has_explain_audit_gaps
                        || budget.stop_reason.is_some();
                    head_ref_count = if is_partial {
                        None
                    } else {
                        Some(rep.hits.len())
                    };
                    if is_partial {
                        affected_files_truncated = true;
                    }
                    if budget.stop_reason.is_none() {
                        for (hi, hit) in rep.hits.into_iter().enumerate() {
                            if (hi & 63) == 0 && !budget.check_deadline() {
                                affected_files_truncated = true;
                                head_ref_count = None;
                                break;
                            }
                            affected_files_set.insert(rel_path_clean(head_ws_root, &hit.file));
                        }
                    }
                }
                Err(_) => {
                    affected_files_truncated = true;
                    incomplete.insert("head_refs_lookup_failed".to_owned());
                }
            }
        } else {
            affected_files_truncated = true;
        }
        if affected_files_set.len() > DEFAULT_AFFECTED_FILES_CAP {
            affected_files_truncated = true;
            any_affected_files_capped = true;
        }
        signature_changed.push(SignatureChange {
            logical_path: key.display_path(),
            crate_name: h.crate_name.clone(),
            kind: h.kind.as_str().to_owned(),
            base_visibility: b.vis.as_str().to_owned(),
            head_visibility: h.vis.as_str().to_owned(),
            base_signature: b.signature.clone(),
            head_signature: h.signature.clone(),
            head_file: h.rel_file.clone(),
            head_line,
            head_ref_count,
            affected_files: affected_files_set
                .into_iter()
                .take(DEFAULT_AFFECTED_FILES_CAP)
                .collect(),
            affected_files_truncated,
        });
    }

    // Detect call-site dispatch rebindings STRICTLY inside uniquely paired functions in shared
    // files (never pairing across unrelated functions, zero per-occurrence snippet allocation).
    let mut rebound_calls: Vec<ReboundCall> = Vec::new();
    let mut seen_rebinds: BTreeSet<(String, u32, u32)> = BTreeSet::new();
    let mut checked_per_ident: FxHashMap<String, usize> = FxHashMap::default();
    let mut hit_ident_cap = false;

    enum SiteIdent {
        Known(usize),
        Dynamic(String),
    }

    if opts.skip_base_live_source || opts.skip_head_live_source {
        if !paired_fns.is_empty() {
            incomplete.insert("rebound_check_skipped_stale".to_owned());
        }
    } else if !paired_fns.is_empty() && budget.check_deadline() {
        let candidate_idents: Vec<&str> =
            rebind_candidate_names.iter().map(String::as_str).collect();
        'fn_loop: for (rel, base_abs, b_start, b_len, head_abs, h_start, h_len) in &paired_fns {
            if !budget.check_deadline() {
                break;
            }
            if *b_len > 128 * 1024 || *h_len > 128 * 1024 {
                incomplete.insert("oversized_body_skipped".to_owned());
                continue;
            }
            // Collect compact offset pairs without cloning line strings.
            let mut candidate_sites: Vec<(SiteIdent, u32, u32, u32, u32)> = Vec::new();
            let mut deadline_hit_in_fn = false;
            {
                let Some((head_src, head_idx)) = head_loc_cache.get_or_load(head_abs) else {
                    incomplete.insert("rebind_source_unreadable".to_owned());
                    continue;
                };
                let Some((base_src, base_idx)) = base_loc_cache.get_or_load(base_abs) else {
                    incomplete.insert("rebind_source_unreadable".to_owned());
                    continue;
                };
                let h_end_raw = (*h_start as usize).saturating_add(*h_len as usize);
                let b_end_raw = (*b_start as usize).saturating_add(*b_len as usize);
                if h_end_raw > head_src.len() || b_end_raw > base_src.len() {
                    incomplete.insert("rebind_span_invalid".to_owned());
                    continue;
                }
                let h_end = h_end_raw as u32;
                let b_end = b_end_raw as u32;
                let Some(head_body_slice) = head_src.get(*h_start as usize..h_end_raw) else {
                    incomplete.insert("rebind_span_invalid".to_owned());
                    continue;
                };
                let Some(base_body_slice) = base_src.get(*b_start as usize..b_end_raw) else {
                    incomplete.insert("rebind_span_invalid".to_owned());
                    continue;
                };
                let body_changed = head_body_slice != base_body_slice;
                let mut mentions_changed_alias = false;
                if !body_changed {
                    for (ai, al) in changed_type_alias_names.iter().enumerate() {
                        if (ai & 31) == 0 && !budget.check_deadline() {
                            deadline_hit_in_fn = true;
                            break;
                        }
                        if head_body_slice.contains(al.as_str()) {
                            mentions_changed_alias = true;
                            break;
                        }
                    }
                    if deadline_hit_in_fn {
                        break 'fn_loop;
                    }
                }
                let scan_all_calls = body_changed || mentions_changed_alias;

                // Quick prefilter: if the function body itself is unchanged and does not mention
                // a changed type alias, only check candidate identifiers seeded by external
                // def/impl/import/alias-target changes; otherwise inspect all unchanged callable
                // lines inside this paired function.
                let mut matching_idents: Vec<usize> = Vec::new();
                if !scan_all_calls {
                    for (idx, id) in candidate_idents.iter().enumerate() {
                        if (idx & 31) == 0 && !budget.check_deadline() {
                            deadline_hit_in_fn = true;
                            break;
                        }
                        if head_body_slice.contains(id) {
                            matching_idents.push(idx);
                        }
                    }
                    if deadline_hit_in_fn {
                        break 'fn_loop;
                    }
                }
                if !scan_all_calls && matching_idents.is_empty() {
                    continue;
                }

                let (h_start_line, _) = head_idx.line_col(*h_start);
                let (h_end_line, _) = head_idx.line_col(h_end);
                let (b_start_line, _) = base_idx.line_col(*b_start);
                let (b_end_line, _) = base_idx.line_col(b_end);

                // Precompute unique trimmed lines INSIDE this paired `base_fn` AND counts inside
                // `head_fn` once (O(fn_lines)) so shifted fallback matching is strictly 1:1.
                let mut base_unique_trimmed: FxHashMap<&str, Option<u32>> = FxHashMap::default();
                for bl in b_start_line..=b_end_line {
                    if (bl & 63) == 0 && !budget.check_deadline() {
                        deadline_hit_in_fn = true;
                        break;
                    }
                    let tr = base_idx.line_slice(base_src, bl).trim();
                    if tr.len() >= 4 {
                        base_unique_trimmed
                            .entry(tr)
                            .and_modify(|slot| *slot = None)
                            .or_insert(Some(bl));
                    }
                }
                if deadline_hit_in_fn {
                    break 'fn_loop;
                }
                let mut head_trimmed_counts: FxHashMap<&str, usize> = FxHashMap::default();
                for hl in h_start_line..=h_end_line {
                    if (hl & 63) == 0 && !budget.check_deadline() {
                        deadline_hit_in_fn = true;
                        break;
                    }
                    let tr = head_idx.line_slice(head_src, hl).trim();
                    if tr.len() >= 4 {
                        *head_trimmed_counts.entry(tr).or_insert(0) += 1;
                    }
                }
                if deadline_hit_in_fn {
                    break 'fn_loop;
                }

                let mut used_base_lines: FxHashSet<u32> = FxHashSet::default();
                for h_line_no in h_start_line..=h_end_line {
                    if (h_line_no & 15) == 0 && !budget.check_deadline() {
                        deadline_hit_in_fn = true;
                        break;
                    }
                    let h_line_txt = head_idx.line_slice(head_src, h_line_no);
                    let h_trimmed = h_line_txt.trim();
                    let rel_line = h_line_no.saturating_sub(h_start_line);
                    let same_rel_b_line = b_start_line.saturating_add(rel_line);
                    let check_has_relevant_call = || -> bool {
                        if scan_all_calls {
                            !find_all_callable_idents_in_line(h_line_txt).is_empty()
                        } else {
                            matching_idents.iter().any(|&idx| {
                                let id = candidate_idents[idx];
                                h_line_txt.contains(id)
                                    && !find_callable_ident_occurrences_in_line(h_line_txt, id)
                                        .is_empty()
                            })
                        }
                    };
                    let b_line_no_opt = if same_rel_b_line <= b_end_line
                        && base_idx.line_slice(base_src, same_rel_b_line) == h_line_txt
                        && !used_base_lines.contains(&same_rel_b_line)
                    {
                        Some(same_rel_b_line)
                    } else {
                        match base_unique_trimmed.get(h_trimmed) {
                            Some(Some(bl)) => {
                                let head_unique =
                                    head_trimmed_counts.get(h_trimmed).copied().unwrap_or(0) == 1;
                                if head_unique && !used_base_lines.contains(bl) {
                                    Some(*bl)
                                } else {
                                    if check_has_relevant_call() {
                                        incomplete
                                            .insert("ambiguous_shifted_line_skipped".to_owned());
                                    }
                                    None
                                }
                            }
                            Some(None) => {
                                if check_has_relevant_call() {
                                    incomplete.insert("ambiguous_shifted_line_skipped".to_owned());
                                }
                                None
                            }
                            None => None,
                        }
                    };
                    let Some(b_line_no) = b_line_no_opt else {
                        continue;
                    };
                    used_base_lines.insert(b_line_no);
                    let b_line_txt = base_idx.line_slice(base_src, b_line_no);

                    if scan_all_calls {
                        let h_calls = find_all_callable_idents_in_line(h_line_txt);
                        if h_calls.is_empty() {
                            continue;
                        }
                        let b_calls = find_all_callable_idents_in_line(b_line_txt);
                        if h_calls.len() != b_calls.len() {
                            continue;
                        }
                        for ((h_col0, h_id), (b_col0, b_id)) in h_calls.into_iter().zip(b_calls) {
                            if h_id != b_id {
                                continue;
                            }
                            let h_col1 = (h_col0 + 1) as u32;
                            let b_col1 = (b_col0 + 1) as u32;
                            let Some(h_off) = head_idx.offset(h_line_no, h_col1) else {
                                continue;
                            };
                            let Some(b_off) = base_idx.offset(b_line_no, b_col1) else {
                                continue;
                            };
                            candidate_sites.push((
                                SiteIdent::Dynamic(h_id.to_owned()),
                                h_line_no,
                                h_col1,
                                h_off,
                                b_off,
                            ));
                        }
                    } else {
                        for (mi, &ident_idx) in matching_idents.iter().enumerate() {
                            if (mi & 15) == 0 && !budget.check_deadline() {
                                deadline_hit_in_fn = true;
                                break;
                            }
                            let ident = candidate_idents[ident_idx];
                            if !h_line_txt.contains(ident) {
                                continue;
                            }
                            let h_cols = find_callable_ident_occurrences_in_line(h_line_txt, ident);
                            if h_cols.is_empty() {
                                continue;
                            }
                            let b_cols = find_callable_ident_occurrences_in_line(b_line_txt, ident);
                            if h_cols.len() != b_cols.len() {
                                continue;
                            }
                            for (h_col0, b_col0) in h_cols.into_iter().zip(b_cols) {
                                let h_col1 = (h_col0 + 1) as u32;
                                let b_col1 = (b_col0 + 1) as u32;
                                let Some(h_off) = head_idx.offset(h_line_no, h_col1) else {
                                    continue;
                                };
                                let Some(b_off) = base_idx.offset(b_line_no, b_col1) else {
                                    continue;
                                };
                                candidate_sites.push((
                                    SiteIdent::Known(ident_idx),
                                    h_line_no,
                                    h_col1,
                                    h_off,
                                    b_off,
                                ));
                            }
                        }
                        if deadline_hit_in_fn {
                            break;
                        }
                    }
                }
            }
            if deadline_hit_in_fn {
                break 'fn_loop;
            }

            for (site_ident, line_no, h_col1, h_off, b_off) in candidate_sites {
                let ident: &str = match &site_ident {
                    SiteIdent::Known(idx) => candidate_idents[*idx],
                    SiteIdent::Dynamic(s) => s.as_str(),
                };
                let count = checked_per_ident.entry(ident.to_owned()).or_insert(0);
                if *count >= MAX_REBOUND_SITES_PER_IDENT {
                    hit_ident_cap = true;
                    continue;
                }
                if !budget.try_step() {
                    break 'fn_loop;
                }
                *count += 1;

                let Ok(b_res) = base.goto_def_with_overlay_cache(
                    Path::new(base_abs),
                    b_off,
                    None,
                    None,
                    &mut base_loc_cache,
                ) else {
                    incomplete.insert("unresolved_rebind_site".to_owned());
                    continue;
                };
                let Ok(h_res) = head.goto_def_with_overlay_cache(
                    Path::new(head_abs),
                    h_off,
                    None,
                    None,
                    &mut head_loc_cache,
                ) else {
                    incomplete.insert("unresolved_rebind_site".to_owned());
                    continue;
                };
                if b_res.len() != 1 || h_res.len() != 1 {
                    incomplete.insert("unresolved_rebind_site".to_owned());
                    continue;
                }
                if b_res[0].kind != "fn" && h_res[0].kind != "fn" {
                    continue;
                }
                let (b_logical, b_is_trait, b_is_inherent) =
                    logical_target_for_resolved_def(base, &b_res[0]);
                let (h_logical, h_is_trait, h_is_inherent) =
                    logical_target_for_resolved_def(head, &h_res[0]);
                if b_logical != h_logical && seen_rebinds.insert((rel.clone(), line_no, h_col1)) {
                    let reason = if b_is_trait && h_is_inherent {
                        "inherent_method_shadowed_trait"
                    } else if b_is_inherent && h_is_trait {
                        "trait_method_unshadowed"
                    } else {
                        "dispatch_target_changed"
                    };
                    let snippet = head_loc_cache
                        .get_or_load(head_abs)
                        .map(|(s, idx)| truncate_snippet(idx.line_slice(s, line_no)))
                        .unwrap_or_default();
                    rebound_calls.push(ReboundCall {
                        file: rel.clone(),
                        line: line_no,
                        col: h_col1,
                        ident: ident.to_owned(),
                        text_unchanged: true,
                        base_target: b_logical,
                        head_target: h_logical,
                        reason: reason.to_owned(),
                        snippet,
                    });
                }
            }
        }
    }

    if base.missing_shard_count() > 0 {
        incomplete.insert("missing_external_shard:base".to_owned());
    }
    if head.missing_shard_count() > 0 {
        incomplete.insert("missing_external_shard:head".to_owned());
    }

    if any_callers_capped {
        truncated = true;
        truncation_reason.get_or_insert_with(|| "callers_capped".to_owned());
        incomplete.insert("callers_capped".to_owned());
    }
    if any_affected_files_capped {
        truncated = true;
        truncation_reason.get_or_insert_with(|| "affected_files_capped".to_owned());
        incomplete.insert("affected_files_capped".to_owned());
    }
    if let Some(reason) = budget.stop_reason {
        truncated = true;
        truncation_reason = Some(reason.to_owned());
    } else if hit_ident_cap {
        truncated = true;
        truncation_reason.get_or_insert_with(|| "rebound_site_cap_reached".to_owned());
    }
    if removed_defs.iter().any(|r| r.callers_truncated)
        || signature_changed.iter().any(|s| s.affected_files_truncated)
    {
        truncated = true;
        truncation_reason.get_or_insert_with(|| "enrichment_truncated".to_owned());
    }

    if opts.limit > 0 {
        let cap = opts.limit;
        for len in [
            removed_defs.len(),
            added_defs.len(),
            signature_changed.len(),
            impl_changes.len(),
            rebound_calls.len(),
            ambiguous_mappings.len(),
        ] {
            if len > cap {
                truncated = true;
                truncation_reason.get_or_insert_with(|| "limit_reached".to_owned());
            }
        }
        removed_defs.truncate(cap);
        added_defs.truncate(cap);
        signature_changed.truncate(cap);
        impl_changes.truncate(cap);
        rebound_calls.truncate(cap);
        ambiguous_mappings.truncate(cap);
    }

    SemanticDiffReport {
        base_snapshot: base.snapshot_id(),
        head_snapshot: head.snapshot_id(),
        base_workspace_root: base.world().workspace_root().to_owned(),
        head_workspace_root: head.world().workspace_root().to_owned(),
        removed_defs,
        added_defs,
        signature_changed,
        impl_changes,
        rebound_calls,
        ambiguous_mappings,
        truncated,
        truncation_reason,
        incomplete: incomplete.into_iter().collect(),
    }
}
