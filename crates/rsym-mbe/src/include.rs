//! `include!(...)` + `OUT_DIR` / `CARGO_MANIFEST_DIR` path resolution.
//!
//! Opportunistically discovers already-generated `OUT_DIR` directories under
//! `target/debug/build/<pkg>-*/out` and `target/rsym-check/debug/build/<pkg>-*/out`
//! with ZERO forced Cargo builds.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use crate::tt::{Leaf, Subtree, TokenTree, parse_tt};

/// Detailed outcome of analyzing an `include!(...)` argument expression.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IncludeResolution {
    /// Concrete existing file on disk, if resolved.
    pub resolved: Option<PathBuf>,
    /// Candidate paths checked when `resolved` is `None` (for missing-file staleness tracking).
    pub missing_candidates: Vec<PathBuf>,
    /// True iff the expression references `env!("OUT_DIR")` or `option_env!("OUT_DIR")`
    /// (whether `OUT_DIR` currently exists on disk or not).
    pub references_out_dir: bool,
}

/// Returns `true` iff an `include!(...)` argument expression references `env!("OUT_DIR")`
/// or `option_env!("OUT_DIR")`.
pub fn include_arg_references_out_dir(arg_src: &str) -> bool {
    if !arg_src.contains("OUT_DIR") && !arg_src.contains("env") {
        return false;
    }
    let st = parse_tt(arg_src);
    let inner = unwrap_outer_delim(&st.tokens);
    tokens_reference_out_dir(inner)
}

/// Analyze an `include!(...)` argument expression, returning the resolved file path (if present),
/// any missing candidate path(s) checked, and whether the expression references `OUT_DIR`.
pub fn analyze_include_arg(
    arg_src: &str,
    declaring_file: &Path,
    manifest_dir: &Path,
    out_dir: Option<&Path>,
) -> IncludeResolution {
    let st = parse_tt(arg_src);
    let inner = unwrap_outer_delim(&st.tokens);
    let references_out_dir = tokens_reference_out_dir(inner);
    let Some(evaluated) = eval_str_expr(inner, manifest_dir, out_dir) else {
        return IncludeResolution {
            resolved: None,
            missing_candidates: Vec::new(),
            references_out_dir,
        };
    };
    if evaluated.is_empty() {
        return IncludeResolution {
            resolved: None,
            missing_candidates: Vec::new(),
            references_out_dir,
        };
    }
    let p = PathBuf::from(&evaluated);
    if p.is_absolute() {
        if p.is_file() {
            IncludeResolution {
                resolved: Some(p),
                missing_candidates: Vec::new(),
                references_out_dir,
            }
        } else {
            IncludeResolution {
                resolved: None,
                missing_candidates: vec![p],
                references_out_dir,
            }
        }
    } else {
        let from_file = declaring_file.parent().unwrap_or(manifest_dir).join(&p);
        if from_file.is_file() {
            return IncludeResolution {
                resolved: Some(from_file),
                missing_candidates: Vec::new(),
                references_out_dir,
            };
        }
        let from_manifest = manifest_dir.join(&p);
        if from_manifest.is_file() {
            return IncludeResolution {
                resolved: Some(from_manifest),
                missing_candidates: Vec::new(),
                references_out_dir,
            };
        }
        let mut missing_candidates = vec![from_file];
        if missing_candidates[0] != from_manifest {
            missing_candidates.push(from_manifest);
        }
        IncludeResolution {
            resolved: None,
            missing_candidates,
            references_out_dir,
        }
    }
}

/// Resolve an `include!(...)` macro argument token string into a concrete `.rs` file path on disk.
///
/// Supports:
/// - `include!("foo.rs")`
/// - `include!(concat!(env!("OUT_DIR"), "/generated.rs"))`
/// - `include!(concat!(env!("CARGO_MANIFEST_DIR"), "/src/extra.rs"))`
/// - Nested `concat!(...)` and `env!(...)` combinations
pub fn resolve_include_path(
    arg_src: &str,
    declaring_file: &Path,
    manifest_dir: &Path,
    out_dir: Option<&Path>,
) -> Option<PathBuf> {
    analyze_include_arg(arg_src, declaring_file, manifest_dir, out_dir).resolved
}

/// Returns `true` when an `OUT_DIR` path matches Cargo's `.../build/<pkg>-<hash>/out` or
/// `.../build/<pkg>/<hash>/out` layout for a DIFFERENT package than `normalized_under`
/// (preventing e.g. `cargo test`'s build-script `OUT_DIR` for `rsym` from shadowing another
/// workspace crate's `OUT_DIR`).
fn env_out_dir_belongs_to_other_pkg(path: &Path, normalized_under: &str) -> bool {
    if path.file_name().and_then(|s| s.to_str()) != Some("out") {
        return false;
    }
    let Some(parent) = path.parent() else {
        return false;
    };
    let Some(parent_name) = parent.file_name().and_then(|s| s.to_str()) else {
        return false;
    };
    let Some(grandparent) = parent.parent() else {
        return false;
    };
    let gp_name = grandparent.file_name().and_then(|s| s.to_str());
    // Classic Cargo layout: `.../build/<pkg>-<hex>/out`
    if gp_name == Some("build")
        && let Some((pkg, hash)) = parent_name.rsplit_once('-')
        && hash.len() >= 8
        && hash.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return pkg.replace('-', "_") != normalized_under;
    }
    // Cargo 1.100+ v2 layout: `.../build/<pkg>/<hash>/out`
    if let Some(ggp) = grandparent.parent()
        && ggp.file_name().and_then(|s| s.to_str()) == Some("build")
        && parent_name.len() >= 8
        && parent_name.bytes().all(|b| b.is_ascii_hexdigit())
        && let Some(pkg) = gp_name
    {
        return pkg.replace('-', "_") != normalized_under;
    }
    false
}

fn discover_out_dir_in_target_dir(target_dir: &Path, normalized_under: &str) -> Option<PathBuf> {
    let search_roots = [
        target_dir.join("debug").join("build"),
        target_dir.join("rsym-check").join("debug").join("build"),
        target_dir.join("release").join("build"),
    ];

    let mut best: Option<(SystemTime, PathBuf)> = None;
    for root in &search_roots {
        let Ok(entries) = fs::read_dir(root) else {
            continue;
        };
        for entry in entries.flatten() {
            let fname = entry.file_name();
            let Some(name) = fname.to_str() else {
                continue;
            };
            // Classic Cargo layout: `target/<profile>/build/<pkg>-<hash>/out`
            // Compare the whole normalized package name so `demo` never matches
            // `demo-support-<hash>` while mixed `-`/`_` package names still match.
            let is_classic = name.rsplit_once('-').is_some_and(|(pkg, hash)| {
                pkg.replace('-', "_") == normalized_under
                    && hash.len() >= 8
                    && hash.bytes().all(|b| b.is_ascii_hexdigit())
            });
            if is_classic {
                let out = entry.path().join("out");
                if out.is_dir() {
                    let mtime = fs::metadata(&out)
                        .and_then(|m| m.modified())
                        .unwrap_or(SystemTime::UNIX_EPOCH);
                    if best.as_ref().is_none_or(|(bt, _)| mtime > *bt) {
                        best = Some((mtime, out));
                    }
                }
            }
            // Cargo 1.100+ layout: `target/<profile>/build/<pkg>/<hash>/out`
            // Note: Cargo 1.100+ stores build-script binary, compiled `.rmeta`, and build-script
            // run output (`OUT_DIR`) in separate `<hash>/` dirs under `build/<pkg>/`. Only the
            // actual build-script execution directory has a sibling `run/` directory!
            let is_v2 = name.replace('-', "_") == normalized_under;
            if is_v2 && let Ok(sub_entries) = fs::read_dir(entry.path()) {
                for sub in sub_entries.flatten() {
                    let sub_path = sub.path();
                    let out = sub_path.join("out");
                    let run_dir = sub_path.join("run");
                    if out.is_dir() && run_dir.is_dir() {
                        let mtime = fs::metadata(&out)
                            .and_then(|m| m.modified())
                            .unwrap_or(SystemTime::UNIX_EPOCH);
                        if best.as_ref().is_none_or(|(bt, _)| mtime > *bt) {
                            best = Some((mtime, out));
                        }
                    }
                }
            }
        }
    }
    best.map(|(_, p)| p)
}

fn discover_out_dir_from_env(normalized_under: &str) -> Option<PathBuf> {
    let explicit = std::env::var("OUT_DIR").ok()?;
    let p = PathBuf::from(explicit);
    if p.is_dir() && !env_out_dir_belongs_to_other_pkg(&p, normalized_under) {
        Some(p)
    } else {
        None
    }
}

/// Opportunistically discover an existing `OUT_DIR` for `pkg_name` under an explicit Cargo
/// `target_dir` (preferring newest mtime across `<target_dir>/debug/build`,
/// `<target_dir>/rsym-check/debug/build`, and `<target_dir>/release/build`).
pub fn discover_out_dir_in(target_dir: &Path, pkg_name: &str) -> Option<PathBuf> {
    let normalized_under = pkg_name.replace('-', "_");
    discover_out_dir_in_target_dir(target_dir, &normalized_under)
        .or_else(|| discover_out_dir_from_env(&normalized_under))
}

/// Opportunistically discover an existing `OUT_DIR` for `pkg_name` under `CARGO_TARGET_DIR`
/// (if set), then `ws_root/target`, before falling back to `$OUT_DIR`.
pub fn discover_out_dir(ws_root: &Path, pkg_name: &str) -> Option<PathBuf> {
    let normalized_under = pkg_name.replace('-', "_");
    if let Some(env_td) = std::env::var_os("CARGO_TARGET_DIR").filter(|v| !v.is_empty()) {
        let p = PathBuf::from(env_td);
        let td = if p.is_absolute() { p } else { ws_root.join(p) };
        if let Some(found) = discover_out_dir_in_target_dir(&td, &normalized_under) {
            return Some(found);
        }
    }
    discover_out_dir_in_target_dir(&ws_root.join("target"), &normalized_under)
        .or_else(|| discover_out_dir_from_env(&normalized_under))
}

fn unwrap_outer_delim(tokens: &[TokenTree]) -> &[TokenTree] {
    if tokens.len() == 1
        && let TokenTree::Subtree(Subtree { tokens: inner, .. }) = &tokens[0]
    {
        return inner;
    }
    tokens
}

fn first_macro_arg(tokens: &[TokenTree]) -> &[TokenTree] {
    match tokens.iter().position(|t| t.is_punct(',')) {
        Some(pos) => &tokens[..pos],
        None => tokens,
    }
}

fn tokens_reference_out_dir(tokens: &[TokenTree]) -> bool {
    for (i, tt) in tokens.iter().enumerate() {
        if tt.is_punct('!')
            && i > 0
            && let Some(prev_ident) = tokens[i - 1].as_ident()
            && matches!(prev_ident.text.as_str(), "env" | "option_env")
            && let Some(arg_sub) = tokens.get(i + 1).and_then(TokenTree::as_subtree)
            && eval_str_expr(first_macro_arg(&arg_sub.tokens), Path::new(""), None).as_deref()
                == Some("OUT_DIR")
        {
            return true;
        }
        if let TokenTree::Subtree(sub) = tt
            && tokens_reference_out_dir(&sub.tokens)
        {
            return true;
        }
    }
    false
}

fn eval_str_expr(
    tokens: &[TokenTree],
    manifest_dir: &Path,
    out_dir: Option<&Path>,
) -> Option<String> {
    if tokens.is_empty() {
        return None;
    }
    // Single string literal `"foo.rs"`
    if tokens.len() == 1
        && let TokenTree::Leaf(Leaf::Literal(lit)) = &tokens[0]
    {
        return Some(unescape_str(&lit.text));
    }
    // Macro call: `concat!(...)` or `env!(...)` or `std::concat!(...)` / `core::env!(...)`
    let mut bang_pos = None;
    for (i, tt) in tokens.iter().enumerate() {
        if tt.is_punct('!') {
            bang_pos = Some(i);
            break;
        }
    }
    let bp = bang_pos?;
    let macro_name = tokens[..bp]
        .iter()
        .rev()
        .find_map(|tt| tt.as_ident().map(|id| id.text.as_str()))?;
    let arg_sub = tokens.get(bp + 1)?.as_subtree()?;

    match macro_name {
        "env" | "option_env" => {
            let key = eval_str_expr(first_macro_arg(&arg_sub.tokens), manifest_dir, out_dir)?;
            match key.as_str() {
                "OUT_DIR" => out_dir.map(|p| p.to_string_lossy().into_owned()),
                "CARGO_MANIFEST_DIR" => Some(manifest_dir.to_string_lossy().into_owned()),
                other => std::env::var(other).ok(),
            }
        }
        "concat" => {
            let mut result = String::new();
            let mut start = 0;
            for i in 0..=arg_sub.tokens.len() {
                let at_end = i == arg_sub.tokens.len();
                if at_end || arg_sub.tokens[i].is_punct(',') {
                    let slice = &arg_sub.tokens[start..i];
                    if !slice.is_empty() {
                        let part = eval_str_expr(slice, manifest_dir, out_dir)?;
                        result.push_str(&part);
                    }
                    start = i + 1;
                }
            }
            Some(result)
        }
        _ => None,
    }
}

fn unescape_str(s: &str) -> String {
    if !s.contains('\\') {
        return s.to_owned();
    }
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some('\\') => out.push('\\'),
                Some('"') => out.push('"'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => break,
            }
        } else {
            out.push(c);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_out_dir_filter_rejects_other_packages_cargo_build_dirs() {
        assert!(env_out_dir_belongs_to_other_pkg(
            Path::new("/tmp/ws/target/debug/build/rsym-1234567890abcdef/out"),
            "gen_pkg"
        ));
        assert!(!env_out_dir_belongs_to_other_pkg(
            Path::new("/tmp/ws/target/debug/build/gen-pkg-1234567890abcdef/out"),
            "gen_pkg"
        ));
        assert!(env_out_dir_belongs_to_other_pkg(
            Path::new("/tmp/ws/target/debug/build/rsym/1234567890abcdef/out"),
            "gen_pkg"
        ));
        assert!(!env_out_dir_belongs_to_other_pkg(
            Path::new("/tmp/ws/target/debug/build/gen_pkg/1234567890abcdef/out"),
            "gen_pkg"
        ));
        assert!(!env_out_dir_belongs_to_other_pkg(
            Path::new("/tmp/custom_generated_dir"),
            "gen_pkg"
        ));
        assert!(!env_out_dir_belongs_to_other_pkg(
            Path::new("/tmp/build/myproj/gen/out"),
            "gen_pkg"
        ));
    }
}
