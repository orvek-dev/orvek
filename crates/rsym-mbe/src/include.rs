//! `include!(...)` + `OUT_DIR` / `CARGO_MANIFEST_DIR` path resolution.
//!
//! Opportunistically discovers already-generated `OUT_DIR` directories under
//! `target/debug/build/<pkg>-*/out` and `target/rsym-check/debug/build/<pkg>-*/out`
//! with ZERO forced Cargo builds.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use crate::tt::{Leaf, Subtree, TokenTree, parse_tt};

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
    let st = parse_tt(arg_src);
    let inner = unwrap_outer_delim(&st.tokens);
    let evaluated = eval_str_expr(inner, manifest_dir, out_dir)?;
    if evaluated.is_empty() {
        return None;
    }
    let p = PathBuf::from(&evaluated);
    if p.is_absolute() {
        if p.is_file() { Some(p) } else { None }
    } else {
        let from_file = declaring_file.parent().unwrap_or(manifest_dir).join(&p);
        if from_file.is_file() {
            return Some(from_file);
        }
        let from_manifest = manifest_dir.join(&p);
        if from_manifest.is_file() {
            return Some(from_manifest);
        }
        None
    }
}

/// Opportunistically discover an existing `OUT_DIR` for `pkg_name` under an explicit Cargo
/// `target_dir` (preferring newest mtime across `<target_dir>/debug/build`,
/// `<target_dir>/rsym-check/debug/build`, and `<target_dir>/release/build`).
pub fn discover_out_dir_in(target_dir: &Path, pkg_name: &str) -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("OUT_DIR") {
        let p = PathBuf::from(explicit);
        if p.is_dir() {
            return Some(p);
        }
    }

    let normalized_under = pkg_name.replace('-', "_");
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

/// Opportunistically discover an existing `OUT_DIR` for `pkg_name` under `CARGO_TARGET_DIR`
/// (if set) or `ws_root/target`.
pub fn discover_out_dir(ws_root: &Path, pkg_name: &str) -> Option<PathBuf> {
    if let Some(env_td) = std::env::var_os("CARGO_TARGET_DIR").filter(|v| !v.is_empty()) {
        let p = PathBuf::from(env_td);
        let td = if p.is_absolute() { p } else { ws_root.join(p) };
        if let Some(found) = discover_out_dir_in(&td, pkg_name) {
            return Some(found);
        }
    }
    discover_out_dir_in(&ws_root.join("target"), pkg_name)
}

fn unwrap_outer_delim(tokens: &[TokenTree]) -> &[TokenTree] {
    if tokens.len() == 1
        && let TokenTree::Subtree(Subtree { tokens: inner, .. }) = &tokens[0]
    {
        return inner;
    }
    tokens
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
            let key = eval_str_expr(&arg_sub.tokens, manifest_dir, out_dir)?;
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
