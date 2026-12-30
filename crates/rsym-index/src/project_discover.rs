//! Shared `rust-analyzer`-compatible project manifest discovery for CLI and LSP.
//!
//! Discovery precedence (matching `rust-analyzer` `ProjectManifest::discover`):
//! 1. Explicit CLI `--manifest-path` (highest priority)
//! 2. Non-empty `linkedProjects` list (replaces automatic discovery; empty list restores auto-discovery)
//! 3. Search roots (`workspaceFolders`, falling back to `rootUri` / `rootPath` / `cwd`):
//!    - Walk upward from each root for `rust-project.json`, `.rust-project.json`, or `Cargo.toml`
//!      (coalescing Cargo workspace members to their enclosing `[workspace]` root without running
//!      `cargo metadata`).
//!    - If nothing is found upward, inspect ONLY immediate child directories (depth 1, sorted
//!      deterministically, skipping hidden/build directories) for manifests — never recursively
//!      scanning an entire repository.
//!    - Deduplicate discovered projects stably by canonical manifest path.

use std::fs;
use std::path::{Component, Path, PathBuf};

use rsym_store::canonicalize_clean;
use rustc_hash::FxHashSet;

/// Supported project manifest filenames in `rust-analyzer` precedence order within a directory.
pub const PROJECT_MANIFEST_NAMES: &[&str] =
    &["rust-project.json", ".rust-project.json", "Cargo.toml"];

/// A lightweight, lazily-activatable discovered Rust project root.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscoveredProject {
    /// Client-facing workspace root directory (parent of `manifest_path`, preserving user path
    /// aliases where possible).
    pub ws_root: PathBuf,
    /// Manifest file path (`rust-project.json`, `.rust-project.json`, or `Cargo.toml`).
    pub manifest_path: PathBuf,
    /// Canonicalized manifest path used for stable duplicate/symlink deduplication.
    pub canon_manifest: PathBuf,
}

/// Returns `true` iff `name` is a supported non-Cargo `rust-project.json` manifest filename.
#[inline]
pub fn is_rust_project_json_name(name: &str) -> bool {
    matches!(name, "rust-project.json" | ".rust-project.json")
}

/// Returns `true` iff `name` is a supported project manifest filename (`Cargo.toml`,
/// `rust-project.json`, or `.rust-project.json`).
#[inline]
pub fn is_project_manifest_name(name: &str) -> bool {
    name == "Cargo.toml" || is_rust_project_json_name(name)
}

/// Look for a manifest directly inside `dir`, preferring `rust-project.json` ->
/// `.rust-project.json` -> `Cargo.toml`.
pub fn manifest_in_dir(dir: &Path) -> Option<PathBuf> {
    for name in PROJECT_MANIFEST_NAMES {
        let cand = dir.join(name);
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

/// Resolve a manifest file path from either a manifest file or a workspace directory.
/// Falls back to `<dir>/Cargo.toml` when no manifest exists yet so callers have a deterministic path.
pub fn resolve_manifest_or_default(path: &Path) -> PathBuf {
    if path.is_dir() {
        manifest_in_dir(path).unwrap_or_else(|| path.join("Cargo.toml"))
    } else {
        path.to_path_buf()
    }
}

/// Normalize lexical `.` and `..` segments without resolving filesystem symlinks (preserving
/// editor/client-facing path aliases such as macOS `/tmp` or symlinked home paths).
pub fn normalize_lexical_path(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if matches!(out.components().next_back(), Some(Component::Normal(_))) {
                    out.pop();
                } else {
                    out.push(comp.as_os_str());
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    if out.as_os_str().is_empty() {
        PathBuf::from(".")
    } else {
        out
    }
}

/// Resolve a path while respecting filesystem symlinks BEFORE collapsing `..` components,
/// even when the final target file does not yet exist on disk.
fn resolve_parent_dirs_preserving_symlinks(path: &Path) -> PathBuf {
    let mut acc = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if !acc.as_os_str().is_empty() && acc.exists() {
                    acc = canonicalize_clean(&acc);
                }
                if matches!(acc.components().next_back(), Some(Component::Normal(_))) {
                    acc.pop();
                } else {
                    acc.push(comp.as_os_str());
                }
            }
            other => acc.push(other.as_os_str()),
        }
    }
    if acc.as_os_str().is_empty() {
        PathBuf::from(".")
    } else {
        acc
    }
}

fn preserve_symlink_safe_path(path: &Path) -> (PathBuf, PathBuf) {
    let resolved = resolve_parent_dirs_preserving_symlinks(path);
    let canon = canonicalize_clean(&resolved);
    let lexical = normalize_lexical_path(path);
    let has_parent_dir = path.components().any(|c| matches!(c, Component::ParentDir));
    let clean = if !has_parent_dir || (lexical.is_file() && canonicalize_clean(&lexical) == canon) {
        lexical
    } else {
        resolved
    };
    (clean, canon)
}

fn project_from_manifest(manifest_path: PathBuf) -> DiscoveredProject {
    // Resolve symlinks on the original path BEFORE collapsing `..` lexically so a path like
    // `symlink_to_deep_dir/../Cargo.toml` matches real filesystem resolution instead of picking
    // a different parent manifest.
    let (clean_manifest, canon_manifest) = preserve_symlink_safe_path(&manifest_path);
    let ws_root = clean_manifest
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    DiscoveredProject {
        ws_root,
        manifest_path: clean_manifest,
        canon_manifest,
    }
}

/// Resolve an explicit CLI `--manifest-path` (file or directory) into a single project.
pub fn resolve_explicit_manifest_project(explicit: &Path) -> DiscoveredProject {
    let abs = if explicit.is_absolute() {
        explicit.to_path_buf()
    } else {
        std::env::current_dir()
            .map(|cwd| cwd.join(explicit))
            .unwrap_or_else(|_| explicit.to_path_buf())
    };
    let manifest = resolve_manifest_or_default(&abs);
    project_from_manifest(manifest)
}

/// Resolve `rust-analyzer`-compatible `linkedProjects` path entries against `base_dir`,
/// coalescing linked Cargo workspace members to their enclosing `[workspace]` root, preserving
/// entry order, and deduplicating identical canonical manifests (including symlinks).
pub fn resolve_linked_projects(raw_entries: &[String], base_dir: &Path) -> Vec<DiscoveredProject> {
    let mut out = Vec::with_capacity(raw_entries.len());
    let mut seen: FxHashSet<PathBuf> = FxHashSet::default();
    for raw in raw_entries {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let p = Path::new(trimmed);
        let full = if p.is_absolute() {
            p.to_path_buf()
        } else {
            base_dir.join(p)
        };
        let manifest = resolve_manifest_or_default(&full);
        let resolved = if manifest.file_name().and_then(|n| n.to_str()) == Some("Cargo.toml")
            && manifest.is_file()
        {
            coalesce_cargo_workspace_manifest(&manifest)
        } else {
            manifest
        };
        let proj = project_from_manifest(resolved);
        if seen.insert(proj.canon_manifest.clone()) {
            out.push(proj);
        }
    }
    out
}

/// Walk upward from `start_dir` to locate the enclosing workspace manifest (`rust-project.json`,
/// `.rust-project.json`, or `Cargo.toml`, coalescing Cargo workspace members to their enclosing
/// `[workspace]` root without invoking `cargo metadata`).
pub fn find_enclosing_project_manifest(start_dir: &Path) -> Option<PathBuf> {
    let mut cur = Some(start_dir);
    while let Some(dir) = cur {
        if let Some(m) = manifest_in_dir(dir) {
            if m.file_name().and_then(|n| n.to_str()) == Some("Cargo.toml") {
                return Some(coalesce_cargo_workspace_manifest(&m));
            }
            return Some(preserve_symlink_safe_path(&m).0);
        }
        cur = dir.parent();
    }
    None
}

/// Discover Rust projects across `search_roots` using `rust-analyzer`'s shallow discovery model:
/// 1. Walk upward from each root for a manifest (coalescing Cargo workspace members).
/// 2. If nothing is found upward, inspect ONLY immediate child directories (`depth == 1`, sorted
///    deterministically by name, skipping hidden/build dirs) for manifests.
/// 3. Deduplicate stably by canonical manifest path.
pub fn discover_projects_for_search_roots(search_roots: &[PathBuf]) -> Vec<DiscoveredProject> {
    let mut out = Vec::new();
    let mut seen: FxHashSet<PathBuf> = FxHashSet::default();

    for root in search_roots {
        if let Some(manifest) = find_enclosing_project_manifest(root) {
            let proj = project_from_manifest(manifest);
            if seen.insert(proj.canon_manifest.clone()) {
                out.push(proj);
            }
            continue;
        }

        // No enclosing manifest found upward: check ONLY immediate child directories (depth 1).
        let Ok(rd) = fs::read_dir(root) else {
            continue;
        };
        let mut child_dirs: Vec<PathBuf> = rd
            .flatten()
            .filter_map(|ent| {
                let fname = ent.file_name();
                let name = fname.to_str()?;
                if should_skip_subdir(name) {
                    return None;
                }
                let path = ent.path();
                path.is_dir().then_some(path)
            })
            .collect();
        child_dirs.sort_by(|a, b| a.file_name().cmp(&b.file_name()));

        for sub in child_dirs {
            let Some(m) = manifest_in_dir(&sub) else {
                continue;
            };
            let resolved = if m.file_name().and_then(|n| n.to_str()) == Some("Cargo.toml") {
                coalesce_cargo_workspace_manifest(&m)
            } else {
                preserve_symlink_safe_path(&m).0
            };
            let proj = project_from_manifest(resolved);
            if seen.insert(proj.canon_manifest.clone()) {
                out.push(proj);
            }
        }
    }

    out
}

fn should_skip_subdir(name: &str) -> bool {
    name.starts_with('.')
        || matches!(
            name,
            "target" | "node_modules" | "dist" | "build" | "vendor" | "__pycache__"
        )
}

/// Lightweight, subprocess-free Cargo workspace member coalescing:
/// - If `cargo_toml` itself declares `[workspace]`, it is already a workspace root.
/// - If `cargo_toml` declares `[package] workspace = "<rel>"`, follow that explicit link.
/// - Otherwise walk upward looking for an enclosing `[workspace]` whose `members` matches this
///   package's relative path and whose `exclude` does NOT exclude it.
fn coalesce_cargo_workspace_manifest(cargo_toml: &Path) -> PathBuf {
    let (clean, canon) = preserve_symlink_safe_path(cargo_toml);
    let Ok(text) = fs::read_to_string(&clean) else {
        return clean;
    };
    let pkg_info = parse_cargo_toml_workspace_info(&text);
    if pkg_info.has_workspace_section {
        return clean;
    }
    let Some(pkg_dir) = clean.parent().filter(|p| !p.as_os_str().is_empty()) else {
        return clean;
    };
    if let Some(explicit_ws) = pkg_info.package_workspace_rel {
        let raw_target = pkg_dir.join(explicit_ws);
        let raw_manifest = if raw_target.is_dir() {
            raw_target.join("Cargo.toml")
        } else {
            raw_target
        };
        if raw_manifest.is_file() {
            return preserve_symlink_safe_path(&raw_manifest).0;
        }
    }

    enum EnclosingWs {
        Member(PathBuf),
        Excluded,
        None,
    }
    let find_enclosing_ws = |dir: &Path| -> EnclosingWs {
        let mut cur = dir.parent();
        while let Some(parent_dir) = cur {
            let parent_manifest = parent_dir.join("Cargo.toml");
            if parent_manifest.is_file()
                && let Ok(parent_text) = fs::read_to_string(&parent_manifest)
            {
                let parent_info = parse_cargo_toml_workspace_info(&parent_text);
                if parent_info.has_workspace_section
                    && let Ok(rel) = dir.strip_prefix(parent_dir)
                {
                    let rel_norm = path_to_slash_str(rel);
                    if matches_any_workspace_pattern(&rel_norm, &parent_info.exclude, true) {
                        return EnclosingWs::Excluded;
                    }
                    if matches_any_workspace_pattern(&rel_norm, &parent_info.members, false) {
                        return EnclosingWs::Member(preserve_symlink_safe_path(&parent_manifest).0);
                    }
                }
            }
            cur = parent_dir.parent();
        }
        EnclosingWs::None
    };

    // Preserve client-facing path aliases (e.g. macOS `/var/...`) when `pkg_dir` itself is a
    // member of its enclosing workspace; if not (including when a symlinked member alias sits
    // inside an unrelated outer workspace's `exclude` list), check the canonical directory so
    // aliased members still coalesce cleanly to their real enclosing Cargo `[workspace]` root.
    if let EnclosingWs::Member(found) = find_enclosing_ws(pkg_dir) {
        return found;
    }
    if let Some(canon_dir) = canon
        .parent()
        .filter(|p| !p.as_os_str().is_empty() && *p != pkg_dir)
        && let EnclosingWs::Member(found) = find_enclosing_ws(canon_dir)
    {
        return found;
    }
    clean
}

#[derive(Default)]
struct CargoWorkspaceInfo {
    has_workspace_section: bool,
    package_workspace_rel: Option<String>,
    members: Vec<String>,
    exclude: Vec<String>,
}

/// Minimal pure-Rust TOML section scanner extracting `[workspace]` (`members`, `exclude`) and
/// `[package]` (`workspace = "..."`) without adding a TOML parser dependency or spawning Cargo.
fn parse_cargo_toml_workspace_info(text: &str) -> CargoWorkspaceInfo {
    let mut info = CargoWorkspaceInfo::default();
    let mut section = String::new();
    let mut active_array: Option<&'static str> = None;

    for raw_line in text.lines() {
        let line = strip_toml_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }

        if let Some(arr_field) = active_array {
            extract_quoted_strings(
                line,
                if arr_field == "members" {
                    &mut info.members
                } else {
                    &mut info.exclude
                },
            );
            if line.contains(']') {
                active_array = None;
            }
            continue;
        }

        if line.starts_with('[') && !line.starts_with("[[") && line.ends_with(']') {
            section = line[1..line.len() - 1].trim().to_owned();
            if section == "workspace" || section.starts_with("workspace.") {
                info.has_workspace_section = true;
            }
            continue;
        }

        let Some((lhs, rhs)) = line.split_once('=') else {
            continue;
        };
        let key = lhs.trim();
        let val = rhs.trim();

        if section == "package" && key == "workspace" {
            let mut vals = Vec::new();
            extract_quoted_strings(val, &mut vals);
            if let Some(first) = vals.into_iter().next() {
                info.package_workspace_rel = Some(first);
            }
        } else if section == "workspace" && (key == "members" || key == "exclude") {
            let target = if key == "members" {
                &mut info.members
            } else {
                &mut info.exclude
            };
            extract_quoted_strings(val, target);
            if val.contains('[') && !val.contains(']') {
                active_array = Some(if key == "members" {
                    "members"
                } else {
                    "exclude"
                });
            }
        }
    }

    info
}

fn strip_toml_comment(line: &str) -> &str {
    let mut in_double = false;
    let mut in_single = false;
    let mut escaped = false;
    for (idx, ch) in line.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        match ch {
            '\\' if in_double => escaped = true,
            '"' if !in_single => in_double = !in_double,
            '\'' if !in_double => in_single = !in_single,
            '#' if !in_double && !in_single => return &line[..idx],
            _ => {}
        }
    }
    line
}

fn extract_quoted_strings(s: &str, out: &mut Vec<String>) {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'"' || bytes[i] == b'\'' {
            let quote = bytes[i];
            i += 1;
            let start = i;
            let mut buf = String::new();
            let mut escaped = false;
            while i < bytes.len() {
                let b = bytes[i];
                if quote == b'"' && escaped {
                    buf.push(b as char);
                    escaped = false;
                    i += 1;
                    continue;
                }
                if quote == b'"' && b == b'\\' {
                    escaped = true;
                    i += 1;
                    continue;
                }
                if b == quote {
                    break;
                }
                if let Some(ch) = s[i..].chars().next() {
                    buf.push(ch);
                    i += ch.len_utf8();
                } else {
                    break;
                }
            }
            if i > start || !buf.is_empty() {
                out.push(buf);
            }
            if i < bytes.len() && bytes[i] == quote {
                i += 1;
            }
        } else {
            i += 1;
        }
    }
}

fn path_to_slash_str(p: &Path) -> String {
    p.components()
        .filter_map(|c| match c {
            Component::Normal(s) => s.to_str(),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("/")
}

fn normalize_pattern(pat: &str) -> String {
    let s = pat.trim().replace('\\', "/");
    let s = s.trim_start_matches("./").trim_end_matches('/');
    s.to_owned()
}

fn matches_any_workspace_pattern(rel: &str, patterns: &[String], match_ancestors: bool) -> bool {
    for raw in patterns {
        let pat = normalize_pattern(raw);
        if pat.is_empty() {
            continue;
        }
        if glob_path_match(&pat, rel) {
            return true;
        }
        if match_ancestors {
            // In Cargo `exclude`, excluding `"tools"` also excludes `"tools/ctl"`.
            let mut prefix_end = rel.len();
            while let Some(slash) = rel[..prefix_end].rfind('/') {
                if glob_path_match(&pat, &rel[..slash]) {
                    return true;
                }
                prefix_end = slash;
            }
        }
    }
    false
}

/// Segment-aware glob matcher supporting `*` and `?` within path segments (and `**` across
/// segments), sufficient for Cargo `[workspace]` `members` / `exclude` patterns.
fn glob_path_match(pattern: &str, candidate: &str) -> bool {
    let p_segs: Vec<&str> = pattern.split('/').collect();
    let c_segs: Vec<&str> = candidate.split('/').collect();
    glob_segs_match(&p_segs, &c_segs)
}

fn glob_segs_match(p: &[&str], c: &[&str]) -> bool {
    match (p.first(), c.first()) {
        (None, None) => true,
        (Some(&"**"), _) => {
            glob_segs_match(&p[1..], c) || (!c.is_empty() && glob_segs_match(p, &c[1..]))
        }
        (Some(&ps), Some(&cs)) => glob_segment_match(ps, cs) && glob_segs_match(&p[1..], &c[1..]),
        _ => false,
    }
}

fn glob_segment_match(pat: &str, text: &str) -> bool {
    let p: Vec<char> = pat.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0, 0);
    let mut star_pi: Option<usize> = None;
    let mut star_ti = 0;

    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_pi = Some(pi);
            star_ti = ti;
            pi += 1;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_tmp(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "rsym-proj-disc-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn upward_and_workspace_member_coalescing_deduplicates_correctly() {
        let tmp = mk_tmp("coalesce");
        let ws = tmp.join("ws");
        let mem_a = ws.join("crates/a");
        let mem_b = ws.join("crates/b");
        let excluded = ws.join("examples/standalone");
        fs::create_dir_all(&mem_a).unwrap();
        fs::create_dir_all(&mem_b).unwrap();
        fs::create_dir_all(&excluded).unwrap();

        fs::write(
            ws.join("Cargo.toml"),
            "[workspace]\nmembers = [\n  \"crates/*\",\n]\nexclude = [\"examples\"]\n",
        )
        .unwrap();
        fs::write(
            mem_a.join("Cargo.toml"),
            "[package]\nname = \"a\"\nversion = \"0.1.0\"\n",
        )
        .unwrap();
        fs::write(
            mem_b.join("Cargo.toml"),
            "[package]\nname = \"b\"\nversion = \"0.1.0\"\n",
        )
        .unwrap();
        fs::write(
            excluded.join("Cargo.toml"),
            "[package]\nname = \"standalone\"\nversion = \"0.1.0\"\n",
        )
        .unwrap();

        // Opening both member directories coalesces to ONE workspace root.
        let found = discover_projects_for_search_roots(&[mem_a.clone(), mem_b.clone()]);
        assert_eq!(found.len(), 1);
        assert_eq!(
            found[0].canon_manifest,
            canonicalize_clean(&ws.join("Cargo.toml"))
        );

        // Excluded package stays independent!
        let found_ex = discover_projects_for_search_roots(std::slice::from_ref(&excluded));
        assert_eq!(found_ex.len(), 1);
        assert_eq!(
            found_ex[0].canon_manifest,
            canonicalize_clean(&excluded.join("Cargo.toml"))
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn shallow_depth_one_discovery_finds_direct_children_without_recursing() {
        let tmp = mk_tmp("shallow");
        let p_b = tmp.join("beta");
        let p_a = tmp.join("alpha");
        let deep = tmp.join("src/nested_deep");
        let hidden = tmp.join(".hidden_pkg");
        fs::create_dir_all(&p_b).unwrap();
        fs::create_dir_all(&p_a).unwrap();
        fs::create_dir_all(&deep).unwrap();
        fs::create_dir_all(&hidden).unwrap();
        fs::write(p_b.join("Cargo.toml"), "[package]\nname = \"beta\"\n").unwrap();
        fs::write(p_a.join(".rust-project.json"), "{}").unwrap();
        fs::write(deep.join("Cargo.toml"), "[package]\nname = \"deep\"\n").unwrap();
        fs::write(hidden.join("Cargo.toml"), "[package]\nname = \"hid\"\n").unwrap();

        let found = discover_projects_for_search_roots(std::slice::from_ref(&tmp));
        let names: Vec<_> = found
            .iter()
            .filter_map(|p| p.ws_root.file_name().and_then(|n| n.to_str()))
            .collect();
        assert_eq!(names, vec!["alpha", "beta"]);
        assert!(found[0].manifest_path.ends_with(".rust-project.json"));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn linked_projects_handles_relative_absolute_duplicates_spaces_and_symlinks() {
        let tmp = mk_tmp("linked");
        let spaced = tmp.join("src/my agent");
        let libs = tmp.join("src/libs");
        fs::create_dir_all(&spaced).unwrap();
        fs::create_dir_all(&libs).unwrap();
        fs::write(spaced.join("Cargo.toml"), "[package]\nname = \"a\"\n").unwrap();
        fs::write(libs.join("rust-project.json"), "{}").unwrap();

        let base_entries = vec![
            "./src/my agent/Cargo.toml".to_owned(),
            spaced.join("Cargo.toml").to_string_lossy().into_owned(),
            "./src/libs".to_owned(),
            "src/libs/rust-project.json".to_owned(),
        ];
        #[cfg(unix)]
        let entries = {
            let mut v = base_entries;
            let link = tmp.join("agent_link");
            std::os::unix::fs::symlink(&spaced, &link).unwrap();
            v.push("./agent_link/Cargo.toml".to_owned());
            v
        };
        #[cfg(not(unix))]
        let entries = base_entries;

        let resolved = resolve_linked_projects(&entries, &tmp);
        assert_eq!(
            resolved.len(),
            2,
            "must deduplicate dup/abs/symlink entries: {resolved:?}"
        );
        assert_eq!(
            resolved[0].canon_manifest,
            canonicalize_clean(&spaced.join("Cargo.toml"))
        );
        assert_eq!(
            resolved[1].canon_manifest,
            canonicalize_clean(&libs.join("rust-project.json"))
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn linked_projects_coalesces_cargo_workspace_members_and_preserves_symlink_parent_traversal() {
        let tmp = mk_tmp("linked-coalesce");
        let ws = tmp.join("cargo_ws");
        let m1 = ws.join("crates/m1");
        let m2 = ws.join("crates/m2");
        fs::create_dir_all(&m1).unwrap();
        fs::create_dir_all(&m2).unwrap();
        fs::write(
            ws.join("Cargo.toml"),
            "[workspace]\nmembers = [\"crates/*\"]\n",
        )
        .unwrap();
        fs::write(m1.join("Cargo.toml"), "[package]\nname = \"m1\"\n").unwrap();
        fs::write(m2.join("Cargo.toml"), "[package]\nname = \"m2\"\n").unwrap();

        let entries = vec![
            "./cargo_ws/crates/m1/Cargo.toml".to_owned(),
            "./cargo_ws/crates/m2/Cargo.toml".to_owned(),
        ];
        let resolved = resolve_linked_projects(&entries, &tmp);
        assert_eq!(
            resolved.len(),
            1,
            "linking two members of the same Cargo workspace must coalesce to 1 root: {resolved:?}"
        );
        assert_eq!(
            resolved[0].canon_manifest,
            canonicalize_clean(&ws.join("Cargo.toml"))
        );

        #[cfg(unix)]
        {
            // `symlink_to_sub/../Cargo.toml` must follow the real filesystem parent of `sub`
            // (which is `real_parent/Cargo.toml`), NOT lexically collapse to `tmp/Cargo.toml`!
            let real_parent = tmp.join("deep/real_parent");
            let real_sub = real_parent.join("sub");
            fs::create_dir_all(&real_sub).unwrap();
            fs::write(
                real_parent.join("Cargo.toml"),
                "[package]\nname = \"real_parent\"\n",
            )
            .unwrap();
            fs::write(tmp.join("Cargo.toml"), "[package]\nname = \"wrong_root\"\n").unwrap();
            let link = tmp.join("link_to_sub");
            std::os::unix::fs::symlink(&real_sub, &link).unwrap();
            let linked = resolve_linked_projects(&["./link_to_sub/../Cargo.toml".to_owned()], &tmp);
            assert_eq!(linked.len(), 1);
            assert_eq!(
                linked[0].canon_manifest,
                canonicalize_clean(&real_parent.join("Cargo.toml")),
                "symlink + `..` must resolve against real filesystem target, got: {linked:?}"
            );
        }

        let _ = fs::remove_dir_all(&tmp);
    }
}
