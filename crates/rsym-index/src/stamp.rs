//! Toolchain fingerprinting, `world.ridx.stamp` persistence/audit, and CAS shard verification.

use std::ffi::OsStr;
#[cfg(windows)]
use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::UNIX_EPOCH;

use rsym_store::{
    CasFileLock, DefRecord, FORMAT_VERSION, ImplRecord, ImportEdge, MmapWorld, SEMANTIC_VERSION,
    SHARD_KIND_WORKSPACE, SHARD_MAGIC, ShardFileEntry, ShardHeader, atomic_replace_file,
    canonicalize_clean, default_global_shards_dir, world_file_sig,
};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::discovery::{CargoConfig, DiscoveredWorkspace};
use crate::extract::normalize_path;
use crate::plan::{IndexPlan, PlanCrateStats};

pub const STAMP_VERSION: u32 = 1;
pub const STAMP_MAGIC: &str = "RSYM_STAMP_V1";

pub(crate) fn world_stamp_path(world_path: &Path) -> PathBuf {
    let mut os = world_path.as_os_str().to_os_string();
    os.push(".stamp");
    PathBuf::from(os)
}

pub(crate) use rsym_store::stat_file_sig;

pub(crate) fn stat_dir_sig(path: &Path) -> Option<(u64, u32)> {
    let md = fs::metadata(path).ok()?;
    if !md.is_dir() {
        return None;
    }
    let dur = md
        .modified()
        .ok()?
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    Some((dur.as_secs(), dur.subsec_nanos()))
}

static TC_CACHE_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn toolchain_cache_path() -> PathBuf {
    let shards = default_global_shards_dir();
    shards
        .parent()
        .map(|p| p.join("toolchain-fp-v1.cache"))
        .unwrap_or_else(|| std::env::temp_dir().join("rsym-toolchain-fp-v1.cache"))
}

fn find_rustc_on_path(rustc_cmd: &OsStr) -> Option<PathBuf> {
    let direct = Path::new(rustc_cmd);
    if direct.components().count() > 1 {
        return direct.is_file().then(|| direct.to_path_buf());
    }
    let path_env = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_env) {
        let cand = dir.join(rustc_cmd);
        if cand.is_file() {
            return Some(cand);
        }
        #[cfg(windows)]
        if Path::new(rustc_cmd).extension().is_none() {
            let mut exe = OsString::from(rustc_cmd);
            exe.push(".exe");
            let cand_exe = dir.join(exe);
            if cand_exe.is_file() {
                return Some(cand_exe);
            }
        }
    }
    None
}

pub(crate) fn find_ancestor_rust_toolchain(ws_dir: &Path) -> Option<(PathBuf, (u64, u64, u32))> {
    for dir in ws_dir.ancestors() {
        for name in ["rust-toolchain.toml", "rust-toolchain"] {
            let cand = dir.join(name);
            if let Some(sig) = stat_file_sig(&cand) {
                return Some((cand, sig));
            }
        }
    }
    None
}

pub(crate) fn parse_rustup_effective_selector(
    settings_text: &str,
    ws_dir: &Path,
    raw_dir: &Path,
) -> (Option<String>, Option<(String, String)>) {
    let mut default_tc: Option<String> = None;
    let mut in_overrides = false;
    let mut best_override: Option<(usize, String, String)> = None;
    let stripped_private = ws_dir
        .strip_prefix("/private")
        .ok()
        .map(|rel| Path::new("/").join(rel));

    for raw_line in settings_text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line.starts_with('[') {
            in_overrides = line == "[overrides]";
            continue;
        }
        if !in_overrides {
            if let Some(rest) = line.strip_prefix("default_toolchain")
                && let Some((_, val)) = rest.split_once('=')
            {
                default_tc = Some(val.trim().trim_matches('"').to_owned());
            }
        } else if let Some((k_raw, v_raw)) = line.split_once('=') {
            let k = k_raw.trim().trim_matches('"');
            let v = v_raw.trim().trim_matches('"');
            if k.is_empty() || v.is_empty() {
                continue;
            }
            let ov_path = Path::new(k);
            let matched = ws_dir.starts_with(ov_path)
                || raw_dir.starts_with(ov_path)
                || stripped_private
                    .as_deref()
                    .is_some_and(|p| p.starts_with(ov_path));
            if matched
                && best_override
                    .as_ref()
                    .is_none_or(|(best_len, _, _)| k.len() > *best_len)
            {
                best_override = Some((k.len(), k.to_owned(), v.to_owned()));
            }
        }
    }
    (default_tc, best_override.map(|(_, k, v)| (k, v)))
}

pub(crate) fn compute_toolchain_probe_key(
    ws_dir: &Path,
    raw_dir: &Path,
    rustc_cmd: &OsStr,
) -> String {
    let mut h = blake3::Hasher::new();
    h.update(b"rsym-tc-probe-v1\0");
    if let Ok(rc) = std::env::var("RUSTC") {
        h.update(b"RUSTC=");
        h.update(rc.as_bytes());
        h.update(b"\0");
    }
    if let Some(bin) = find_rustc_on_path(rustc_cmd) {
        h.update(b"BIN=");
        h.update(bin.to_string_lossy().as_bytes());
        if let Some((len, sec, nsec)) = stat_file_sig(&bin) {
            h.update(&len.to_le_bytes());
            h.update(&sec.to_le_bytes());
            h.update(&nsec.to_le_bytes());
        }
        h.update(b"\0");
    }
    let has_env_tc = if let Ok(tc) = std::env::var("RUSTUP_TOOLCHAIN")
        && !tc.is_empty()
    {
        h.update(b"ENV_TC=");
        h.update(tc.as_bytes());
        h.update(b"\0");
        true
    } else {
        false
    };
    let ancestor_tc = find_ancestor_rust_toolchain(ws_dir);
    if let Some((ref p, (len, sec, nsec))) = ancestor_tc {
        h.update(b"FILE_TC=");
        h.update(p.to_string_lossy().as_bytes());
        h.update(&len.to_le_bytes());
        h.update(&sec.to_le_bytes());
        h.update(&nsec.to_le_bytes());
        if let Ok(bytes) = fs::read(p) {
            h.update(b"\x01");
            h.update(&bytes);
        }
        h.update(b"\0");
    }
    // Always include rustup directory overrides & settings when `$RUSTUP_TOOLCHAIN` is unset:
    // rustup directory overrides take precedence over ancestor `rust-toolchain[.toml]` files!
    if !has_env_tc {
        let rustup_home = std::env::var_os("RUSTUP_HOME")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .or_else(|| {
                let home = std::env::var_os("HOME").filter(|v| !v.is_empty());
                #[cfg(windows)]
                let home =
                    home.or_else(|| std::env::var_os("USERPROFILE").filter(|v| !v.is_empty()));
                home.map(|h| PathBuf::from(h).join(".rustup"))
            });
        if let Some(rh) = rustup_home {
            let settings = rh.join("settings.toml");
            h.update(b"RUSTUP_HOME=");
            h.update(rh.to_string_lossy().as_bytes());
            h.update(b"\0");
            if let Some((len, sec, nsec)) = stat_file_sig(&settings) {
                h.update(b"RUSTUP_SETTINGS=");
                h.update(&len.to_le_bytes());
                h.update(&sec.to_le_bytes());
                h.update(&nsec.to_le_bytes());
                if let Ok(text) = fs::read_to_string(&settings) {
                    let (def_tc, ov) = parse_rustup_effective_selector(&text, ws_dir, raw_dir);
                    if let Some((ov_k, ov_v)) = ov {
                        h.update(b"OV=");
                        h.update(ov_k.as_bytes());
                        h.update(b"=");
                        h.update(ov_v.as_bytes());
                    } else if let Some(def) = def_tc {
                        h.update(b"DEF=");
                        h.update(def.as_bytes());
                    }
                }
                h.update(b"\0");
            }
        }
    }
    h.finalize().to_hex()[..32].to_owned()
}

pub(crate) fn lookup_cached_toolchain_fp(cache_path: &Path, probe_key: &str) -> Option<String> {
    let text = fs::read_to_string(cache_path).ok()?;
    for line in text.lines() {
        let mut parts = line.splitn(6, '\t');
        let (Some(k), Some(fp), Some(len_s), Some(sec_s), Some(nsec_s), Some(rustc_p)) = (
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
        ) else {
            continue;
        };
        if k != probe_key {
            continue;
        }
        let (Ok(len), Ok(sec), Ok(nsec)) = (
            len_s.parse::<u64>(),
            sec_s.parse::<u64>(),
            nsec_s.parse::<u32>(),
        ) else {
            continue;
        };
        if stat_file_sig(Path::new(rustc_p)) == Some((len, sec, nsec)) {
            return Some(fp.to_owned());
        }
    }
    None
}

pub(crate) fn store_cached_toolchain_fp(
    cache_path: &Path,
    probe_key: &str,
    tc_fp: &str,
    sysroot_rustc: &Path,
    rustc_sig: (u64, u64, u32),
) {
    let rustc_s = sysroot_rustc.to_string_lossy();
    if rustc_s.contains(['\t', '\n', '\r']) {
        return;
    }
    let _cache_lock = if let Some(parent) = cache_path.parent() {
        let _ = fs::create_dir_all(parent);
        CasFileLock::acquire(parent, "toolchain-fp-v1").ok()
    } else {
        None
    };
    let mut lines: Vec<String> = Vec::with_capacity(64);
    lines.push(format!(
        "{probe_key}\t{tc_fp}\t{}\t{}\t{}\t{rustc_s}",
        rustc_sig.0, rustc_sig.1, rustc_sig.2
    ));
    if let Ok(existing) = fs::read_to_string(cache_path) {
        for line in existing.lines() {
            if lines.len() >= 64 {
                break;
            }
            if !line.is_empty() && line.split('\t').next() != Some(probe_key) {
                lines.push(line.to_owned());
            }
        }
    }
    let mut out = lines.join("\n");
    out.push('\n');
    let seq = TC_CACHE_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = cache_path.with_extension(format!("cache.{}.{seq}.tmp", std::process::id()));
    if fs::write(&tmp, out.as_bytes()).is_ok() {
        let _ = atomic_replace_file(&tmp, cache_path);
    }
}

/// Compute a stable 16-hex-char BLAKE3 fingerprint of the active Rust toolchain
/// (`rustc -vV` + `rustc --print sysroot`) for `manifest_path`.
///
/// Uses a `stat()`-validated disk cache (`~/.cache/rsym/toolchain-fp-v1.cache`) keyed by
/// `RUSTC`, `RUSTUP_TOOLCHAIN`, ancestor `rust-toolchain[.toml]`, `rustup` overrides, and
/// `<sysroot>/bin/rustc` `(len, mtime)` so warm CLI one-shots and LSP startup stay `< 0.1 ms`
/// with zero `rustc` subprocess spawns and zero resident RAM.
pub fn current_toolchain_fingerprint(manifest_path: &Path) -> String {
    let raw_dir = if manifest_path.is_dir() {
        manifest_path
    } else {
        manifest_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
    };
    let ws_dir = canonicalize_clean(raw_dir);
    let rustc_env = std::env::var_os("RUSTC").filter(|v| !v.is_empty());
    let rustc_cmd: &OsStr = rustc_env.as_deref().unwrap_or_else(|| OsStr::new("rustc"));

    let probe_key = compute_toolchain_probe_key(&ws_dir, raw_dir, rustc_cmd);
    let cache_path = toolchain_cache_path();
    if let Some(cached) = lookup_cached_toolchain_fp(&cache_path, &probe_key) {
        return cached;
    }

    let mut ver_cmd = Command::new(rustc_cmd);
    ver_cmd.env("RUSTUP_AUTO_INSTALL", "0").arg("-vV");
    if ws_dir.is_dir() {
        ver_cmd.current_dir(&ws_dir);
    }
    let mut sys_cmd = Command::new(rustc_cmd);
    sys_cmd
        .env("RUSTUP_AUTO_INSTALL", "0")
        .args(["--print", "sysroot"]);
    if ws_dir.is_dir() {
        sys_cmd.current_dir(&ws_dir);
    }

    let (Ok(ver_out), Ok(sys_out)) = (ver_cmd.output(), sys_cmd.output()) else {
        return "unknown000000000".to_owned();
    };
    if !ver_out.status.success() || !sys_out.status.success() {
        return "unknown000000000".to_owned();
    }
    let ver_str = String::from_utf8_lossy(&ver_out.stdout);
    let sysroot = String::from_utf8_lossy(&sys_out.stdout).trim().to_owned();

    let mut h = blake3::Hasher::new();
    h.update(b"rsym-tc-fp-v1\0");
    h.update(ver_str.as_bytes());
    h.update(b"\0");
    h.update(sysroot.as_bytes());
    let tc_fp = h.finalize().to_hex()[..16].to_owned();

    let bin_name = if cfg!(windows) { "rustc.exe" } else { "rustc" };
    let sysroot_rustc = Path::new(&sysroot).join("bin").join(bin_name);
    if let Some(sig) = stat_file_sig(&sysroot_rustc) {
        store_cached_toolchain_fp(&cache_path, &probe_key, &tc_fp, &sysroot_rustc, sig);
    }
    tc_fp
}

fn collect_subdirs_bounded(
    dir: &Path,
    skip_names: &[&str],
    depth: usize,
    out: &mut FxHashSet<PathBuf>,
    budget: &mut usize,
) {
    if depth == 0 || *budget == 0 || !dir.is_dir() {
        return;
    }
    if out.insert(dir.to_path_buf()) {
        *budget = budget.saturating_sub(1);
    }
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        if *budget == 0 {
            break;
        }
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if name_str.starts_with('.') || skip_names.contains(&name_str) {
            continue;
        }
        if entry.file_type().is_ok_and(|ft| ft.is_dir()) {
            collect_subdirs_bounded(&entry.path(), skip_names, depth - 1, out, budget);
        }
    }
}

#[cold]
#[inline(never)]
pub(crate) fn collect_direct_path_dep_watch_files(
    discovered: &DiscoveredWorkspace,
    watched_files: &mut FxHashSet<PathBuf>,
    watched_dirs: &mut FxHashSet<PathBuf>,
) {
    const PATH_DEP_SKIP_DIRS: &[&str] =
        &["target", "tests", "benches", "examples", "vendor", ".git"];
    let ws_dirs: FxHashSet<PathBuf> = discovered
        .crates
        .iter()
        .filter(|c| c.is_workspace)
        .map(|c| canonicalize_clean(&c.root_dir))
        .collect();
    let mut seen_dep_dirs: FxHashSet<PathBuf> = FxHashSet::default();
    let empty_files: FxHashSet<PathBuf> = FxHashSet::default();
    let empty_dirs: FxHashSet<PathBuf> = FxHashSet::default();

    for snap in &discovered.ws_manifest_snapshot {
        for dep in &snap.direct_deps {
            if let Some(dep_dir_str) = dep.source_id.strip_prefix("path:") {
                let dep_dir = PathBuf::from(dep_dir_str);
                let canon_dep = canonicalize_clean(&dep_dir);
                if ws_dirs.contains(&canon_dep) {
                    // Workspace member manifests and `.rs` files are already tracked separately
                    // in `plan.crates`, preserving fast incremental refresh on member source edits.
                    continue;
                }
                if !seen_dep_dirs.insert(canon_dep.clone()) {
                    continue;
                }
                watched_files.insert(dep_dir.join("Cargo.toml"));
                if dep_dir.is_dir() {
                    watched_dirs.insert(dep_dir.clone());
                }
                let build_rs = dep_dir.join("build.rs");
                if build_rs.is_file() {
                    watched_files.insert(build_rs);
                }

                // Prefer already-discovered `.rs` files from `discovered.crates` (full builds);
                // fall back to walking from `dep.lib_root` when the path dep was excluded/degraded.
                let mut matched_crate = false;
                for c in &discovered.crates {
                    if !c.is_workspace && canonicalize_clean(&c.root_dir) == canon_dep {
                        matched_crate = true;
                        for f in &c.files {
                            watched_files.insert(f.clone());
                            if let Some(parent) = f.parent() {
                                watched_dirs.insert(parent.to_path_buf());
                            }
                        }
                        if let Some(src_dir) = c.root_file.parent() {
                            let mut budget = 256usize;
                            collect_subdirs_bounded(
                                src_dir,
                                PATH_DEP_SKIP_DIRS,
                                16,
                                watched_dirs,
                                &mut budget,
                            );
                        }
                    }
                }
                if !matched_crate && let Some(ref lr) = dep.lib_root {
                    watched_files.insert(lr.clone());
                    if lr.is_file() {
                        for f in crate::discovery::discover_crate_files(
                            lr,
                            false,
                            &empty_files,
                            &empty_dirs,
                        ) {
                            watched_files.insert(f.clone());
                            if let Some(parent) = f.parent() {
                                watched_dirs.insert(parent.to_path_buf());
                            }
                        }
                    }
                    if let Some(src_dir) = lr.parent() {
                        let mut budget = 256usize;
                        collect_subdirs_bounded(
                            src_dir,
                            PATH_DEP_SKIP_DIRS,
                            16,
                            watched_dirs,
                            &mut budget,
                        );
                    }
                }
            }
        }
    }
}

pub(crate) fn resolve_manifest_file(manifest_path: &Path) -> PathBuf {
    crate::resolve_manifest_or_default(manifest_path)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn write_world_stamp_with_sigs(
    world_path: &Path,
    manifest_path: &Path,
    discovered: &DiscoveredWorkspace,
    include_std: bool,
    allow_proc_macros: bool,
    cargo_cfg: &CargoConfig,
    toolchain_fp: &str,
    extracted_file_sigs: &FxHashMap<PathBuf, (u64, u64, u32)>,
    pre_dir_state: &FxHashMap<PathBuf, ((u64, u32), [u8; 32])>,
    crate_stats: &[PlanCrateStats],
) -> io::Result<()> {
    let Some((wlen, wsec, wnsec)) = world_file_sig(world_path) else {
        return Ok(());
    };
    let mut watched_files: FxHashSet<PathBuf> = FxHashSet::default();
    let mut watched_dirs: FxHashSet<PathBuf> = FxHashSet::default();

    let manifest = resolve_manifest_file(manifest_path);
    let is_rust_project = manifest
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(crate::is_rust_project_json_name);
    watched_files.insert(manifest);
    if !is_rust_project {
        watched_files.insert(discovered.workspace_root.join("Cargo.toml"));
        watched_files.insert(discovered.workspace_root.join("Cargo.lock"));
    }
    watched_files.insert(discovered.workspace_root.join(".rsym.toml"));
    watched_dirs.insert(discovered.workspace_root.clone());

    for c in &discovered.crates {
        if !c.is_workspace {
            continue;
        }
        if !is_rust_project {
            watched_files.insert(c.root_dir.join("Cargo.toml"));
        }
        watched_dirs.insert(c.root_dir.clone());
        for sub in ["src", "tests", "examples", "benches"] {
            let sd = c.root_dir.join(sub);
            if sd.is_dir() {
                watched_dirs.insert(sd);
            }
        }
        for f in &c.files {
            watched_files.insert(f.clone());
            if let Some(p) = f.parent() {
                watched_dirs.insert(p.to_path_buf());
            }
        }
    }
    collect_direct_path_dep_watch_files(discovered, &mut watched_files, &mut watched_dirs);

    let mut gen_files_map: FxHashMap<PathBuf, (u64, u64, u32)> = FxHashMap::default();
    let mut build_dirs_map: FxHashMap<PathBuf, (u64, u32)> = FxHashMap::default();
    let mut missing_gen_set: FxHashSet<PathBuf> = FxHashSet::default();
    for st in crate_stats {
        for (p, sig) in &st.included_files {
            if !watched_files.contains(p) {
                gen_files_map
                    .entry(p.clone())
                    .and_modify(|prev| {
                        if (sig.1, sig.2, sig.0) < (prev.1, prev.2, prev.0) {
                            *prev = *sig;
                        }
                    })
                    .or_insert(*sig);
            }
        }
        for (d, sig) in &st.out_dir_watch_dirs {
            if !watched_dirs.contains(d) {
                build_dirs_map
                    .entry(d.clone())
                    .and_modify(|prev| {
                        if *sig < *prev {
                            *prev = *sig;
                        }
                    })
                    .or_insert(*sig);
            }
        }
        for p in &st.missing_include_files {
            if !watched_files.contains(p) && !gen_files_map.contains_key(p) {
                missing_gen_set.insert(p.clone());
            }
        }
        for d in &st.missing_out_dir_roots {
            if !watched_dirs.contains(d) && !build_dirs_map.contains_key(d) {
                missing_gen_set.insert(d.clone());
            }
        }
    }

    let mut files_sorted: Vec<PathBuf> = watched_files.into_iter().collect();
    rsym_store::sort_unstable_by_cmp(&mut files_sorted, |a, b| a.cmp(b));
    let mut dirs_sorted: Vec<PathBuf> = watched_dirs.into_iter().collect();
    rsym_store::sort_unstable_by_cmp(&mut dirs_sorted, |a, b| a.cmp(b));
    let mut gen_sorted: Vec<(PathBuf, (u64, u64, u32))> = gen_files_map.into_iter().collect();
    rsym_store::sort_unstable_by_cmp(&mut gen_sorted, |a, b| a.0.cmp(&b.0));
    let mut build_dirs_sorted: Vec<(PathBuf, (u64, u32))> = build_dirs_map.into_iter().collect();
    rsym_store::sort_unstable_by_cmp(&mut build_dirs_sorted, |a, b| a.0.cmp(&b.0));
    let mut missing_gen_sorted: Vec<PathBuf> = missing_gen_set.into_iter().collect();
    rsym_store::sort_unstable_by_cmp(&mut missing_gen_sorted, |a, b| a.cmp(b));

    let cfg_fp = cargo_cfg.fingerprint_str();
    let mut buf = String::with_capacity(
        files_sorted.len() * 80
            + dirs_sorted.len() * 64
            + gen_sorted.len() * 80
            + build_dirs_sorted.len() * 64
            + missing_gen_sorted.len() * 64
            + 128,
    );
    buf.push_str(&format!(
        "{STAMP_MAGIC} {FORMAT_VERSION} {SEMANTIC_VERSION} {} {} {wlen} {wsec} {wnsec} {cfg_fp} {toolchain_fp}\n",
        u8::from(include_std),
        u8::from(allow_proc_macros),
    ));
    let mut entry_count = 0usize;
    for f in &files_sorted {
        let s = f.to_string_lossy();
        if s.contains('\n') || s.contains('\r') {
            return Ok(());
        }
        // Prefer the exact signature verified during extraction so concurrent edits after
        // extraction are NEVER stamped as fresh!
        let sig = extracted_file_sigs
            .get(f)
            .copied()
            .or_else(|| stat_file_sig(f));
        if let Some((len, sec, nsec)) = sig {
            buf.push_str(&format!("F {len} {sec} {nsec} {s}\n"));
        } else {
            buf.push_str(&format!("M {s}\n"));
        }
        entry_count += 1;
    }
    for d in &dirs_sorted {
        let s = d.to_string_lossy();
        if s.contains('\n') || s.contains('\r') {
            return Ok(());
        }
        let dir_sig = pre_dir_state
            .get(d)
            .map(|&(sig, _)| sig)
            .or_else(|| stat_dir_sig(d));
        if let Some((sec, nsec)) = dir_sig {
            buf.push_str(&format!("D {sec} {nsec} {s}\n"));
            entry_count += 1;
        }
    }
    for (g, (len, sec, nsec)) in &gen_sorted {
        let s = g.to_string_lossy();
        if s.contains('\n') || s.contains('\r') {
            return Ok(());
        }
        buf.push_str(&format!("G {len} {sec} {nsec} {s}\n"));
        entry_count += 1;
    }
    for (b, (sec, nsec)) in &build_dirs_sorted {
        let s = b.to_string_lossy();
        if s.contains('\n') || s.contains('\r') {
            return Ok(());
        }
        buf.push_str(&format!("B {sec} {nsec} {s}\n"));
        entry_count += 1;
    }
    for mg in &missing_gen_sorted {
        let s = mg.to_string_lossy();
        if s.contains('\n') || s.contains('\r') {
            return Ok(());
        }
        buf.push_str(&format!("MG {s}\n"));
        entry_count += 1;
    }
    buf.push_str(&format!("END {entry_count}\n"));

    let stamp_path = world_stamp_path(world_path);
    let tmp_path = world_path.with_extension(format!("stamp.{}.tmp", std::process::id()));
    fs::write(&tmp_path, buf.as_bytes())?;
    atomic_replace_file(&tmp_path, &stamp_path)?;
    Ok(())
}

/// Fast `stat()`-only freshness check for `world.ridx` on warm LSP startup.
///
/// Returns `true` ONLY when `world.ridx`, `Cargo.lock`, every workspace `Cargo.toml`,
/// every indexed workspace `.rs` file, and every watched workspace directory matches
/// the exact `(len, mtime_sec, mtime_nsec)` recorded when `world.ridx` was built.
pub fn is_world_fresh(world_path: &Path, manifest_path: &Path, include_std: bool) -> bool {
    is_world_fresh_for_opts(world_path, manifest_path, include_std, false)
}

/// Same as [`is_world_fresh`], and when `require_proc_macros` is `true`, also requires that
/// the existing `world.ridx` was built with proc-macro expansion enabled.
pub fn is_world_fresh_for_opts(
    world_path: &Path,
    manifest_path: &Path,
    include_std: bool,
    require_proc_macros: bool,
) -> bool {
    is_world_fresh_for_config(
        world_path,
        manifest_path,
        include_std,
        require_proc_macros,
        &CargoConfig::default(),
    )
}

pub(crate) fn write_world_stamp_from_plan(world_path: &Path, plan: &IndexPlan) -> io::Result<()> {
    let (wlen, wsec, wnsec) = plan.world_sig;
    if wlen == 0 && wsec == 0 && wnsec == 0 {
        return Ok(());
    }
    let mut files_map: rustc_hash::FxHashMap<&Path, Option<(u64, u64, u32)>> =
        rustc_hash::FxHashMap::default();
    let watched_dirs_set: FxHashSet<&Path> = plan
        .watched_dir_sigs
        .iter()
        .map(|(d, _)| d.as_path())
        .collect();
    for (p, sig) in &plan.manifest_sigs {
        files_map.insert(p.as_path(), *sig);
    }
    for c in &plan.crates {
        if c.is_workspace {
            for (f, len, sec, nsec) in &c.files {
                files_map.insert(f.as_path(), Some((*len, *sec, *nsec)));
            }
        }
    }
    let mut gen_files_map: FxHashMap<&Path, (u64, u64, u32)> = FxHashMap::default();
    let mut build_dirs_map: FxHashMap<&Path, (u64, u32)> = FxHashMap::default();
    let mut missing_gen_set: FxHashSet<&Path> = FxHashSet::default();
    for c in &plan.crates {
        if !c.is_workspace {
            continue;
        }
        for (p, sig) in &c.included_files {
            if !files_map.contains_key(p.as_path()) {
                gen_files_map
                    .entry(p.as_path())
                    .and_modify(|prev| {
                        if (sig.1, sig.2, sig.0) < (prev.1, prev.2, prev.0) {
                            *prev = *sig;
                        }
                    })
                    .or_insert(*sig);
            }
        }
        for (d, sig) in &c.out_dir_watch_dirs {
            if !watched_dirs_set.contains(d.as_path()) {
                build_dirs_map
                    .entry(d.as_path())
                    .and_modify(|prev| {
                        if *sig < *prev {
                            *prev = *sig;
                        }
                    })
                    .or_insert(*sig);
            }
        }
        for p in &c.missing_include_files {
            if !files_map.contains_key(p.as_path()) && !gen_files_map.contains_key(p.as_path()) {
                missing_gen_set.insert(p.as_path());
            }
        }
        for d in &c.missing_out_dir_roots {
            if !watched_dirs_set.contains(d.as_path()) && !build_dirs_map.contains_key(d.as_path())
            {
                missing_gen_set.insert(d.as_path());
            }
        }
    }

    let mut files_sorted: Vec<(&Path, Option<crate::plan::FileSig>)> =
        files_map.into_iter().collect();
    rsym_store::sort_unstable_by_cmp(&mut files_sorted, |a, b| a.0.cmp(b.0));
    let mut gen_sorted: Vec<(&Path, crate::plan::FileSig)> = gen_files_map.into_iter().collect();
    rsym_store::sort_unstable_by_cmp(&mut gen_sorted, |a, b| a.0.cmp(b.0));
    let mut build_dirs_sorted: Vec<(&Path, (u64, u32))> = build_dirs_map.into_iter().collect();
    rsym_store::sort_unstable_by_cmp(&mut build_dirs_sorted, |a, b| a.0.cmp(b.0));
    let mut missing_gen_sorted: Vec<&Path> = missing_gen_set.into_iter().collect();
    rsym_store::sort_unstable_by_cmp(&mut missing_gen_sorted, |a, b| a.cmp(b));

    use std::fmt::Write as _;
    let cfg_fp = plan.cargo_cfg.fingerprint_str();
    let mut buf = String::with_capacity(
        files_sorted.len() * 80
            + plan.watched_dir_sigs.len() * 64
            + gen_sorted.len() * 80
            + build_dirs_sorted.len() * 64
            + missing_gen_sorted.len() * 64
            + 128,
    );
    let _ = writeln!(
        buf,
        "{STAMP_MAGIC} {FORMAT_VERSION} {SEMANTIC_VERSION} {} {} {wlen} {wsec} {wnsec} {cfg_fp} {}",
        u8::from(plan.include_std),
        u8::from(plan.allow_proc_macros),
        plan.toolchain_fp,
    );
    let mut entry_count = 0usize;
    for (f, sig_opt) in &files_sorted {
        let s = f.to_string_lossy();
        if s.contains('\n') || s.contains('\r') {
            return Ok(());
        }
        if let Some((len, sec, nsec)) = sig_opt {
            let _ = writeln!(buf, "F {len} {sec} {nsec} {s}");
        } else {
            let _ = writeln!(buf, "M {s}");
        }
        entry_count += 1;
    }
    for (d, (sec, nsec)) in &plan.watched_dir_sigs {
        let s = d.to_string_lossy();
        if s.contains('\n') || s.contains('\r') {
            return Ok(());
        }
        let _ = writeln!(buf, "D {sec} {nsec} {s}");
        entry_count += 1;
    }
    for (g, (len, sec, nsec)) in &gen_sorted {
        let s = g.to_string_lossy();
        if s.contains('\n') || s.contains('\r') {
            return Ok(());
        }
        let _ = writeln!(buf, "G {len} {sec} {nsec} {s}");
        entry_count += 1;
    }
    for (b, (sec, nsec)) in &build_dirs_sorted {
        let s = b.to_string_lossy();
        if s.contains('\n') || s.contains('\r') {
            return Ok(());
        }
        let _ = writeln!(buf, "B {sec} {nsec} {s}");
        entry_count += 1;
    }
    for mg in &missing_gen_sorted {
        let s = mg.to_string_lossy();
        if s.contains('\n') || s.contains('\r') {
            return Ok(());
        }
        let _ = writeln!(buf, "MG {s}");
        entry_count += 1;
    }
    let _ = writeln!(buf, "END {entry_count}");

    let stamp_path = world_stamp_path(world_path);
    let tmp_path = world_path.with_extension(format!("stamp.{}.tmp", std::process::id()));
    fs::write(&tmp_path, buf.as_bytes())?;
    atomic_replace_file(&tmp_path, &stamp_path)?;
    Ok(())
}

/// Fast header-only structural shard validation (reads only the 128-byte `ShardHeader` + file len,
/// avoiding `mmap` / page-fault / `munmap` kernel VM lock overhead while checking the exact same
/// magic, version, BLAKE3, alignment, bounds, and section-count invariants as `ShardSliceView::parse`).
pub(crate) fn shard_file_valid(path: &Path, expected_blake3: &[u8; 32]) -> bool {
    let Ok(mut file) = File::open(path) else {
        return false;
    };
    let Ok(md) = file.metadata() else {
        return false;
    };
    if !md.is_file() {
        return false;
    }
    let file_len = md.len() as usize;
    let hdr_sz = std::mem::size_of::<ShardHeader>();
    if file_len < hdr_sz + 32 {
        return false;
    }
    let mut hdr_buf = [0u8; std::mem::size_of::<ShardHeader>()];
    if file.read_exact(&mut hdr_buf).is_err() {
        return false;
    }
    let Ok(hdr) = bytemuck::try_from_bytes::<ShardHeader>(&hdr_buf) else {
        return false;
    };
    if hdr.magic != SHARD_MAGIC
        || hdr.version != FORMAT_VERSION
        || &hdr.crate_blake3 != expected_blake3
    {
        return false;
    }
    let body_len = file_len - 32;
    let check_sec = |off: u32, len: u32, align: usize, elem_sz: usize| -> Option<usize> {
        let s = off as usize;
        let l = len as usize;
        let end = s.checked_add(l)?;
        if s < hdr_sz || end > body_len || !s.is_multiple_of(align) || !l.is_multiple_of(elem_sz) {
            return None;
        }
        Some(l / elem_sz)
    };
    let Some(n_files) = check_sec(
        hdr.files_off,
        hdr.files_len,
        std::mem::align_of::<ShardFileEntry>(),
        std::mem::size_of::<ShardFileEntry>(),
    ) else {
        return false;
    };
    let Some(n_defs) = check_sec(
        hdr.defs_off,
        hdr.defs_len,
        std::mem::align_of::<DefRecord>(),
        std::mem::size_of::<DefRecord>(),
    ) else {
        return false;
    };
    let Some(n_impls) = check_sec(
        hdr.impls_off,
        hdr.impls_len,
        std::mem::align_of::<ImplRecord>(),
        std::mem::size_of::<ImplRecord>(),
    ) else {
        return false;
    };
    let Some(n_imports) = check_sec(
        hdr.imports_off,
        hdr.imports_len,
        std::mem::align_of::<ImportEdge>(),
        std::mem::size_of::<ImportEdge>(),
    ) else {
        return false;
    };
    let Some(n_cfgs) = check_sec(
        hdr.cfgs_off,
        hdr.cfgs_len,
        std::mem::align_of::<u32>(),
        std::mem::size_of::<u32>(),
    ) else {
        return false;
    };
    if check_sec(hdr.str_pool_off, hdr.str_pool_len, 1, 1).is_none()
        || check_sec(hdr.sig_pool_off, hdr.sig_pool_len, 1, 1).is_none()
    {
        return false;
    }
    n_files == hdr.num_files as usize
        && n_defs == hdr.num_defs as usize
        && n_impls == hdr.num_impls as usize
        && n_imports == hdr.num_imports as usize
        && n_cfgs == hdr.num_cfgs as usize
}

/// Verify that every crate shard (workspace + external + sysroot) referenced by `world`
/// is present on disk and structurally valid with matching content hash.
pub fn world_required_shards_valid(world: &MmapWorld) -> bool {
    for (cid, c) in world.crates().iter().enumerate() {
        let Some(path) = world.shard_path_for(cid as u16) else {
            return false;
        };
        if !shard_file_valid(&path, &c.crate_blake3) {
            return false;
        }
    }
    true
}

/// Verify that every non-workspace (sysroot/external) CAS shard referenced by `world` is
/// actually present and valid in `world.shards_dir()` (prevents warm startup from reporting
/// `Ready` when an external shard cache directory was deleted, evicted, or corrupted).
pub fn world_non_ws_shards_present(world: &MmapWorld) -> bool {
    let shards_dir = Path::new(world.shards_dir());
    if !shards_dir.is_dir() {
        return world
            .crates()
            .iter()
            .all(|c| c.shard_kind == SHARD_KIND_WORKSPACE);
    }
    for c in world.crates() {
        if c.shard_kind == SHARD_KIND_WORKSPACE {
            continue;
        }
        let hex = blake3::Hash::from(c.crate_blake3).to_hex();
        if !shard_file_valid(&shards_dir.join(format!("{hex}.ridx")), &c.crate_blake3) {
            return false;
        }
    }
    true
}

/// Result of auditing `world.ridx.stamp` against the current filesystem without invoking Cargo.
#[derive(Debug, Default)]
pub struct WorldStampAudit {
    /// True iff header, toolchain, all watched files, all watched dirs, and missing entries match.
    pub is_fresh: bool,
    /// True iff `world.ridx.stamp` parsed with a matching format/semantic/config/world-sig header
    /// and valid `END` marker (even if some watched files or directories changed since build).
    pub stamp_valid: bool,
    /// Watched `F`/`M` paths whose disk signature changed (or appeared/disappeared) since build.
    pub changed_files: Vec<PathBuf>,
    /// Recorded `F` file signatures (`path -> (len, mtime_sec, mtime_nsec)`) from the stamp.
    pub recorded_file_sigs: rustc_hash::FxHashMap<PathBuf, (u64, u64, u32)>,
}

/// Audit `world.ridx.stamp` against the current filesystem, reporting both overall freshness
/// and the exact set of watched files whose on-disk signature changed since `world.ridx` was built.
pub fn audit_world_stamp(
    world_path: &Path,
    manifest_path: &Path,
    include_std: bool,
    require_proc_macros: bool,
    cargo_cfg: &CargoConfig,
) -> WorldStampAudit {
    audit_world_stamp_inner(
        world_path,
        manifest_path,
        include_std,
        require_proc_macros,
        cargo_cfg,
        false,
    )
}

/// Same as [`is_world_fresh_for_opts`], also verifying the active target/feature [`CargoConfig`].
pub fn is_world_fresh_for_config(
    world_path: &Path,
    manifest_path: &Path,
    include_std: bool,
    require_proc_macros: bool,
    cargo_cfg: &CargoConfig,
) -> bool {
    audit_world_stamp_inner(
        world_path,
        manifest_path,
        include_std,
        require_proc_macros,
        cargo_cfg,
        true,
    )
    .is_fresh
}

/// Parsed 10-field `RSYM_STAMP_V1` header line.
pub(crate) struct StampHeader<'a> {
    pub ver: &'a str,
    pub sem: &'a str,
    pub std_flag: &'a str,
    pub proc_macros: bool,
    pub world_len: &'a str,
    pub world_sec: &'a str,
    pub world_nsec: &'a str,
    pub cfg_fp: &'a str,
    pub toolchain_fp: &'a str,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum StampHeaderParseError {
    VersionMismatch(String),
    Malformed,
}

impl StampHeader<'_> {
    pub(crate) fn parse_with_error(hdr: &str) -> Result<StampHeader<'_>, StampHeaderParseError> {
        let mut parts = hdr.split_whitespace();
        let Some(magic) = parts.next() else {
            return Err(StampHeaderParseError::Malformed);
        };
        if magic != STAMP_MAGIC {
            if magic.starts_with("RSYM_STAMP_") {
                return Err(StampHeaderParseError::VersionMismatch(magic.to_owned()));
            }
            return Err(StampHeaderParseError::Malformed);
        }
        let (
            Some(ver),
            Some(sem),
            Some(std_flag),
            Some(pm_s),
            Some(world_len),
            Some(world_sec),
            Some(world_nsec),
            Some(cfg_fp),
            Some(toolchain_fp),
            None,
        ) = (
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
        )
        else {
            return Err(StampHeaderParseError::Malformed);
        };
        if !matches!(std_flag, "0" | "1") || !matches!(pm_s, "0" | "1") {
            return Err(StampHeaderParseError::Malformed);
        }
        Ok(StampHeader {
            ver,
            sem,
            std_flag,
            proc_macros: pm_s != "0",
            world_len,
            world_sec,
            world_nsec,
            cfg_fp,
            toolchain_fp,
        })
    }

    pub(crate) fn parse(hdr: &str) -> Option<StampHeader<'_>> {
        Self::parse_with_error(hdr).ok()
    }

    #[inline]
    pub(crate) fn include_std(&self) -> bool {
        self.std_flag != "0"
    }

    pub(crate) fn matches_world_sig(&self, sig: (u64, u64, u32)) -> bool {
        let (wlen, wsec, wnsec) = sig;
        self.world_len == wlen.to_string()
            && self.world_sec == wsec.to_string()
            && self.world_nsec == wnsec.to_string()
    }

    pub(crate) fn matches_config(
        &self,
        include_std: bool,
        require_proc_macros: bool,
        cfg_fp: &str,
    ) -> bool {
        self.ver == FORMAT_VERSION.to_string()
            && self.sem == SEMANTIC_VERSION.to_string()
            && self.std_flag == u8::from(include_std).to_string()
            && (!require_proc_macros || self.proc_macros)
            && self.cfg_fp == cfg_fp
    }
}

#[cold]
#[inline(never)]
fn audit_world_stamp_inner(
    world_path: &Path,
    manifest_path: &Path,
    include_std: bool,
    require_proc_macros: bool,
    cargo_cfg: &CargoConfig,
    stop_on_mismatch: bool,
) -> WorldStampAudit {
    let mut audit = WorldStampAudit::default();
    let Some(world_sig) = world_file_sig(world_path) else {
        return audit;
    };
    let Ok(text) = fs::read_to_string(world_stamp_path(world_path)) else {
        return audit;
    };
    let mut lines = text.lines();
    let Some(hdr) = lines.next().and_then(StampHeader::parse) else {
        return audit;
    };
    let expected_fp = cargo_cfg.fingerprint_str();
    if !hdr.matches_world_sig(world_sig)
        || !hdr.matches_config(include_std, require_proc_macros, &expected_fp)
    {
        return audit;
    }

    // Confirm requested manifest still exists and matches the indexed workspace root + semantic version.
    let manifest = resolve_manifest_file(manifest_path);
    if !manifest.is_file() {
        return audit;
    }
    let Ok(world) = MmapWorld::open(world_path) else {
        return audit;
    };
    if world.semantic_version() != SEMANTIC_VERSION {
        return audit;
    }
    if crate::compat::workspace_root_matches(&world, &manifest, None).is_err() {
        return audit;
    }
    drop(world);

    if hdr.toolchain_fp != current_toolchain_fingerprint(&manifest) {
        return audit;
    }

    let mut entry_count = 0usize;
    let mut saw_file_or_missing = false;
    let mut saw_end = false;
    let mut all_match = true;
    let manifest_fname = manifest.file_name();
    let canon_manifest = normalize_path(&canonicalize_clean(&manifest));
    let mut saw_expected_manifest = false;
    for line in lines {
        if saw_end {
            return WorldStampAudit::default();
        }
        if let Some(rest) = line.strip_prefix("F ") {
            let mut parts = rest.splitn(4, ' ');
            let (Some(len_s), Some(sec_s), Some(nsec_s), Some(path_s)) =
                (parts.next(), parts.next(), parts.next(), parts.next())
            else {
                return WorldStampAudit::default();
            };
            let (Ok(len), Ok(sec), Ok(nsec)) = (
                len_s.parse::<u64>(),
                sec_s.parse::<u64>(),
                nsec_s.parse::<u32>(),
            ) else {
                return WorldStampAudit::default();
            };
            let path = Path::new(path_s);
            if !saw_expected_manifest
                && path.file_name() == manifest_fname
                && normalize_path(&canonicalize_clean(path)) == canon_manifest
            {
                saw_expected_manifest = true;
            }
            if !stop_on_mismatch {
                audit
                    .recorded_file_sigs
                    .insert(path.to_path_buf(), (len, sec, nsec));
            }
            if stat_file_sig(path) != Some((len, sec, nsec)) {
                all_match = false;
                if stop_on_mismatch {
                    return WorldStampAudit::default();
                }
                audit.changed_files.push(path.to_path_buf());
            }
            entry_count += 1;
            saw_file_or_missing = true;
        } else if let Some(rest) = line.strip_prefix("G ") {
            let mut parts = rest.splitn(4, ' ');
            let (Some(len_s), Some(sec_s), Some(nsec_s), Some(path_s)) =
                (parts.next(), parts.next(), parts.next(), parts.next())
            else {
                return WorldStampAudit::default();
            };
            let (Ok(len), Ok(sec), Ok(nsec)) = (
                len_s.parse::<u64>(),
                sec_s.parse::<u64>(),
                nsec_s.parse::<u32>(),
            ) else {
                return WorldStampAudit::default();
            };
            let path = Path::new(path_s);
            if !saw_expected_manifest
                && path.file_name() == manifest_fname
                && normalize_path(&canonicalize_clean(path)) == canon_manifest
            {
                saw_expected_manifest = true;
            }
            if !stop_on_mismatch {
                audit
                    .recorded_file_sigs
                    .insert(path.to_path_buf(), (len, sec, nsec));
            }
            if stat_file_sig(path) != Some((len, sec, nsec)) {
                all_match = false;
                if stop_on_mismatch {
                    return WorldStampAudit::default();
                }
                audit.changed_files.push(path.to_path_buf());
            }
            entry_count += 1;
            saw_file_or_missing = true;
        } else if let Some(rest) = line.strip_prefix("D ") {
            let mut parts = rest.splitn(3, ' ');
            let (Some(sec_s), Some(nsec_s), Some(path_s)) =
                (parts.next(), parts.next(), parts.next())
            else {
                return WorldStampAudit::default();
            };
            let (Ok(sec), Ok(nsec)) = (sec_s.parse::<u64>(), nsec_s.parse::<u32>()) else {
                return WorldStampAudit::default();
            };
            if stat_dir_sig(Path::new(path_s)) != Some((sec, nsec)) {
                all_match = false;
                if stop_on_mismatch {
                    return WorldStampAudit::default();
                }
            }
            entry_count += 1;
        } else if let Some(rest) = line.strip_prefix("B ") {
            let mut parts = rest.splitn(3, ' ');
            let (Some(sec_s), Some(nsec_s), Some(path_s)) =
                (parts.next(), parts.next(), parts.next())
            else {
                return WorldStampAudit::default();
            };
            let (Ok(sec), Ok(nsec)) = (sec_s.parse::<u64>(), nsec_s.parse::<u32>()) else {
                return WorldStampAudit::default();
            };
            if stat_dir_sig(Path::new(path_s)) != Some((sec, nsec)) {
                all_match = false;
                if stop_on_mismatch {
                    return WorldStampAudit::default();
                }
            }
            entry_count += 1;
        } else if let Some(path_s) = line.strip_prefix("MG ") {
            let path = Path::new(path_s);
            if path.exists() {
                all_match = false;
                if stop_on_mismatch {
                    return WorldStampAudit::default();
                }
                audit.changed_files.push(path.to_path_buf());
            }
            entry_count += 1;
            saw_file_or_missing = true;
        } else if let Some(path_s) = line.strip_prefix("M ") {
            let path = Path::new(path_s);
            if path.exists() {
                all_match = false;
                if stop_on_mismatch {
                    return WorldStampAudit::default();
                }
                audit.changed_files.push(path.to_path_buf());
            }
            entry_count += 1;
            saw_file_or_missing = true;
        } else if let Some(count_s) = line.strip_prefix("END ") {
            let Ok(expected_count) = count_s.trim().parse::<usize>() else {
                return WorldStampAudit::default();
            };
            if expected_count != entry_count {
                return WorldStampAudit::default();
            }
            saw_end = true;
        } else {
            return WorldStampAudit::default();
        }
    }
    if saw_end && saw_file_or_missing && entry_count > 0 && saw_expected_manifest {
        audit.stamp_valid = true;
        audit.is_fresh = all_match;
        audit
    } else {
        WorldStampAudit::default()
    }
}
