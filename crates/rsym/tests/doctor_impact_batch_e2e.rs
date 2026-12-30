//! End-to-end tests for Track 4 CLI deliverables:
//! 1. `rsym doctor [--json]` and `rsym bugreport --redact`
//! 2. `rsym --format agent impact --diff <rev>`, `--changed-files`, and compute budget (`--max-ms` / `--max-candidates`)
//! 3. `rsym batch` mid-stream shard-repair generation honesty (`snapshot_changed: true` & `prev_snapshot`)
//! 4. Cache budget warnings (`ws_cache_warn_mb` / `cache_over_budget`) and workspace-local orphan GC.

use std::env;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::Value;

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn rsym_bin() -> &'static str {
    env!("CARGO_BIN_EXE_rsym")
}

fn fresh_temp_dir(label: &str) -> PathBuf {
    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = env::temp_dir().join(format!("rsym-track4-{label}-{}-{seq}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn run_rsym(cwd: &Path, args: &[&str]) -> (i32, String, String) {
    let out = Command::new(rsym_bin())
        .current_dir(cwd)
        .args(args)
        .output()
        .expect("spawn rsym");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn run_git(cwd: &Path, args: &[&str]) {
    let out = Command::new("git")
        .current_dir(cwd)
        .args(args)
        .output()
        .expect("spawn git");
    assert!(
        out.status.success(),
        "git {args:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn build_two_crate_workspace(root: &Path) -> (PathBuf, PathBuf) {
    let ws = root.join("ws_secret_proj_9912");
    let shards = root.join("global_shards");
    fs::create_dir_all(ws.join("core_a/src")).unwrap();
    fs::create_dir_all(ws.join("app_b/src")).unwrap();
    fs::create_dir_all(&shards).unwrap();

    fs::write(
        ws.join("Cargo.toml"),
        r#"[workspace]
members = ["core_a", "app_b"]
resolver = "2"
"#,
    )
    .unwrap();

    fs::write(
        ws.join("core_a/Cargo.toml"),
        r#"[package]
name = "core_a"
version = "0.1.0"
edition = "2024"
"#,
    )
    .unwrap();

    fs::write(
        ws.join("core_a/src/lib.rs"),
        r#"fn private_step(v: u32) -> u32 {
    v + 1
}

pub fn leaf_compute(x: u32) -> u32 {
    private_step(x) * 2
}

pub fn untouched_api() -> u32 {
    42
}
"#,
    )
    .unwrap();

    fs::write(
        ws.join("app_b/Cargo.toml"),
        r#"[package]
name = "app_b"
version = "0.1.0"
edition = "2024"

[dependencies]
core_a = { path = "../core_a" }
"#,
    )
    .unwrap();

    fs::write(
        ws.join("app_b/src/lib.rs"),
        r#"pub fn mid_layer(n: u32) -> u32 {
    core_a::leaf_compute(n) + 10
}

pub fn top_entry(n: u32) -> u32 {
    mid_layer(n) + mid_layer(n + 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_top_flow() {
        assert!(top_entry(3) > 0);
    }

    #[test]
    fn test_direct_leaf() {
        assert_eq!(core_a::leaf_compute(1), 4);
    }
}
"#,
    )
    .unwrap();

    (ws, shards)
}

#[test]
fn doctor_and_bugreport_redact_and_cache_over_budget_e2e() {
    let root = fresh_temp_dir("doctor-bugreport");
    let (ws, shards) = build_two_crate_workspace(&root);
    let shards_s = shards.to_string_lossy().into_owned();

    // Configure low ws_cache_warn_mb in `.rsym.toml` so we deterministically exercise over-budget detection!
    fs::write(
        ws.join(".rsym.toml"),
        r#"[cargo]
features = []

[cache]
ws_cache_warn_mb = 1
"#,
    )
    .unwrap();

    // 1. Before indexing: `rsym doctor --json` succeeds and reports missing index warning.
    let (rc0, out0, err0) = run_rsym(&ws, &["--cache-dir", &shards_s, "--json", "doctor"]);
    assert_eq!(rc0, 0, "doctor failed: {err0}");
    let v0: Value = serde_json::from_str(&out0).expect("valid doctor JSON");
    assert_eq!(v0["data"]["index"]["compatibility"]["status"], "missing");
    assert_eq!(v0["data"]["workspace"]["rsym_toml_present"], true);
    assert_eq!(v0["data"]["cache"]["ws_cache_warn_mb"], 1);

    // 2. Index workspace, then drop a 1.5 MiB orphan shard in active `.rsym/f1-s1/shards/` to trigger `cache_over_budget`.
    let (rci, _, erri) = run_rsym(&ws, &["index", "--no-std", "--cache-dir", &shards_s]);
    assert_eq!(rci, 0, "index failed: {erri}");

    let ws_shards_dir = ws
        .join(".rsym")
        .join(rsym_index::compat_dir_name())
        .join("shards");
    let orphan =
        ws_shards_dir.join("deadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeef.ridx");
    fs::write(&orphan, vec![0u8; 1_600_000]).unwrap();

    let (rc1, out1, err1) = run_rsym(&ws, &["--cache-dir", &shards_s, "--json", "doctor"]);
    assert_eq!(rc1, 0, "doctor after index failed: {err1}");
    let v1: Value = serde_json::from_str(&out1).expect("valid doctor JSON");
    let doc = &v1["data"];
    assert_eq!(doc["index"]["compatibility"]["status"], "fresh", "{doc}");
    assert_eq!(doc["cache"]["cache_over_budget"], true, "{doc}");
    assert!(
        doc["cache"]["ws_reclaimable_bytes"].as_u64().unwrap_or(0) >= 1_600_000,
        "expected reclaimable bytes >= 1.6MB: {doc}"
    );
    assert!(
        doc["cache"]["cache_budget_warning"]
            .as_str()
            .is_some_and(|w| w.contains("ws_cache_warn_mb=1")),
        "{doc}"
    );
    assert!(
        doc["checks"]
            .as_array()
            .unwrap()
            .iter()
            .any(|c| c["id"] == "cache_budget" && c["status"] == "warn"),
        "expected cache_budget warn check: {doc}"
    );

    // 3. `rsym cache info` also reports `cache_over_budget: true` and actionable warning text.
    let (rcc, outc, errc) = run_rsym(&ws, &["--cache-dir", &shards_s, "cache", "info"]);
    assert_eq!(rcc, 0, "cache info failed: {errc}");
    assert!(
        outc.contains("over_budget=true") && outc.contains("ws_cache_warn_mb=1"),
        "cache info text should warn about budget:\n{outc}"
    );

    // 4. `run_workspace_orphan_gc` safely removes the orphan shard without touching active shards or global CAS!
    let world_path = rsym_index::default_world_path(&ws);
    let gc_rep = rsym_index::run_workspace_orphan_gc(&world_path, 0).expect("orphan gc");
    assert_eq!(gc_rep.ws_shards_removed, 1);
    assert!(gc_rep.ws_shards_bytes_freed >= 1_600_000);
    assert_eq!(gc_rep.global_shards_removed, 0);
    assert!(!orphan.exists());

    // 5. `rsym bugreport --redact` (both Markdown and JSON) must scrub workspace name, HOME, and USER!
    let (rc_md, out_md, err_md) =
        run_rsym(&ws, &["--cache-dir", &shards_s, "bugreport", "--redact"]);
    assert_eq!(rc_md, 0, "bugreport markdown failed: {err_md}");
    assert!(out_md.contains("## rsym Bug Report Bundle"), "{out_md}");
    assert!(out_md.contains("redacted=true"), "{out_md}");
    assert!(out_md.contains("<WORKSPACE>"), "{out_md}");
    assert!(
        !out_md.contains("ws_secret_proj_9912"),
        "redacted markdown leaked workspace name:\n{out_md}"
    );
    if let Ok(home) = env::var("HOME")
        && home.len() > 2
    {
        assert!(
            !out_md.contains(&home),
            "redacted markdown leaked HOME `{home}`:\n{out_md}"
        );
    }
    if let Ok(user) = env::var("USER")
        && user.len() >= 3
    {
        assert!(
            !out_md.contains(&format!("/{user}/")) && !out_md.contains(&format!("/{user}\"")),
            "redacted markdown leaked USER `{user}` in path:\n{out_md}"
        );
    }

    let bundle_path = root.join("bundle.json");
    let bundle_s = bundle_path.to_string_lossy().into_owned();
    let (rc_js, _, err_js) = run_rsym(
        &ws,
        &[
            "--cache-dir",
            &shards_s,
            "--json",
            "bugreport",
            "--redact",
            "--output",
            &bundle_s,
        ],
    );
    assert_eq!(rc_js, 0, "bugreport json output failed: {err_js}");
    let bundle_raw = fs::read_to_string(&bundle_path).expect("read bundle file");
    assert!(
        !bundle_raw.contains("ws_secret_proj_9912"),
        "redacted json bundle leaked workspace path"
    );
    let bv: Value = serde_json::from_str(&bundle_raw).expect("valid bundle JSON");
    assert_eq!(bv["zero_telemetry"], true);
    assert_eq!(bv["redacted"], true);
    assert_eq!(bv["doctor"]["index"]["compatibility"]["status"], "fresh");

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn impact_diff_changed_files_and_compute_budget_e2e() {
    let root = fresh_temp_dir("impact-diff");
    let (ws, shards) = build_two_crate_workspace(&root);
    let shards_s = shards.to_string_lossy().into_owned();

    // Initialize git repository and commit clean baseline.
    run_git(&ws, &["init", "-q"]);
    run_git(&ws, &["config", "user.email", "test@example.com"]);
    run_git(&ws, &["config", "user.name", "Test User"]);
    run_git(&ws, &["add", "."]);
    run_git(&ws, &["commit", "-q", "-m", "initial"]);

    // Modify ONLY `private_step` inside `core_a/src/lib.rs` (a private fn called by `pub fn leaf_compute` -> `app_b::mid_layer` -> `app_b::top_entry` + tests!).
    fs::write(
        ws.join("core_a/src/lib.rs"),
        r#"fn private_step(v: u32) -> u32 {
    v + 2
}

pub fn leaf_compute(x: u32) -> u32 {
    private_step(x) * 2
}

pub fn untouched_api() -> u32 {
    42
}
"#,
    )
    .unwrap();

    let (rci, _, erri) = run_rsym(&ws, &["index", "--no-std", "--cache-dir", &shards_s]);
    assert_eq!(rci, 0, "index failed: {erri}");

    // 1. `rsym --format agent impact --diff HEAD --depth 3`
    let (rc1, out1, err1) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--max-bytes",
            "0",
            "--cache-dir",
            &shards_s,
            "impact",
            "--diff",
            "HEAD",
            "--depth",
            "3",
        ],
    );
    assert_eq!(rc1, 0, "impact --diff failed: {err1}");
    let v1: Value = serde_json::from_str(out1.trim()).expect("valid agent JSON");
    assert_eq!(v1["mode"], "diff", "{v1}");
    assert_eq!(v1["diff_rev"], "HEAD", "{v1}");
    let mod_paths: Vec<&str> = v1["modified_symbols"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|x| x["path"].as_str())
        .collect();
    assert!(
        mod_paths.contains(&"core_a::private_step"),
        "expected modified private_step: {v1}"
    );
    assert!(
        !mod_paths.contains(&"core_a::untouched_api"),
        "untouched_api must not be in modified_symbols: {v1}"
    );
    let pub_api_paths: Vec<&str> = v1["affected_public_apis"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|x| x["path"].as_str())
        .collect();
    assert!(
        pub_api_paths.contains(&"core_a::leaf_compute"),
        "expected leaf_compute promoted to affected_public_apis via caller: {v1}"
    );
    let test_names: Vec<&str> = v1["impacted_tests"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|x| x["name"].as_str())
        .collect();
    assert!(
        test_names.iter().any(|t| t.contains("test_direct_leaf")),
        "expected test_direct_leaf in impacted_tests: {v1}"
    );
    let blast_crates: Vec<&str> = v1["cross_crate_blast_radius"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|x| x["crate_name"].as_str())
        .collect();
    assert!(
        blast_crates.contains(&"core_a") && blast_crates.contains(&"app_b"),
        "expected cross-crate blast radius covering core_a and app_b: {v1}"
    );

    // 2. `rsym --format agent impact --changed-files core_a/src/lib.rs`
    let (rc2, out2, err2) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--max-bytes",
            "0",
            "--cache-dir",
            &shards_s,
            "impact",
            "--changed-files",
            "core_a/src/lib.rs",
        ],
    );
    assert_eq!(rc2, 0, "impact --changed-files failed: {err2}");
    let v2: Value = serde_json::from_str(out2.trim()).expect("valid changed-files JSON");
    assert_eq!(v2["mode"], "changed_files", "{v2}");
    assert!(
        v2["modified_symbols"]
            .as_array()
            .unwrap()
            .iter()
            .any(|x| x["path"] == "core_a::leaf_compute"),
        "{v2}"
    );

    // 3. Compute time budget truncation (`--max-ms 0`) stops early with explicit truncation reason!
    let (rc3, out3, err3) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--max-bytes",
            "0",
            "--cache-dir",
            &shards_s,
            "impact",
            "core_a::leaf_compute",
            "--max-ms",
            "0",
        ],
    );
    assert_eq!(rc3, 0, "impact --max-ms 0 failed: {err3}");
    let v3: Value = serde_json::from_str(out3.trim()).expect("valid budget JSON");
    assert_eq!(v3["truncated"], true, "{v3}");
    assert_eq!(v3["complete"], false, "{v3}");
    assert_eq!(
        v3["truncation_reason"], "compute_budget_time_exceeded",
        "{v3}"
    );
    assert!(
        v3["incomplete"]
            .as_array()
            .unwrap()
            .iter()
            .any(|x| x == "compute_budget_exceeded"),
        "{v3}"
    );

    // 4. Candidate verification cap (`--max-candidates 1`) truncates cleanly before unbounded expansion!
    let (rc4, out4, err4) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--max-bytes",
            "0",
            "--cache-dir",
            &shards_s,
            "impact",
            "core_a::leaf_compute",
            "--max-candidates",
            "1",
        ],
    );
    assert_eq!(rc4, 0, "impact --max-candidates 1 failed: {err4}");
    let v4: Value = serde_json::from_str(out4.trim()).expect("valid candidates-cap JSON");
    assert_eq!(v4["truncated"], true, "{v4}");
    assert_eq!(v4["complete"], false, "{v4}");
    assert_eq!(
        v4["truncation_reason"], "compute_budget_candidates_exceeded",
        "{v4}"
    );
    assert!(
        v4["incomplete"]
            .as_array()
            .unwrap()
            .iter()
            .any(|x| x == "compute_budget_exceeded"),
        "{v4}"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn batch_emits_snapshot_changed_and_rejects_old_handles_after_mid_stream_repair() {
    let root = fresh_temp_dir("batch-gen-honesty");
    let (ws, shards) = build_two_crate_workspace(&root);
    let shards_s = shards.to_string_lossy().into_owned();

    let (rci, _, erri) = run_rsym(&ws, &["index", "--no-std", "--cache-dir", &shards_s]);
    assert_eq!(rci, 0, "index failed: {erri}");

    let mut child = Command::new(rsym_bin())
        .current_dir(&ws)
        .args(["--fresh", "auto", "--cache-dir", &shards_s, "batch"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn batch");
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());

    // Query 1: resolve `core_a::leaf_compute` on snapshot generation 1.
    writeln!(
        stdin,
        r#"{{"id":"q1","cmd":"def","target":"core_a::leaf_compute"}}"#
    )
    .unwrap();
    stdin.flush().unwrap();
    let mut l1 = String::new();
    stdout.read_line(&mut l1).unwrap();
    let v1: Value = serde_json::from_str(l1.trim()).unwrap();
    assert_eq!(v1["resolution"], "unique", "{v1}");
    assert_eq!(v1["fresh"], true, "{v1}");
    assert!(v1.get("snapshot_changed").is_none(), "{v1}");
    let snap1 = v1["snapshot"].as_str().unwrap().to_owned();
    let handle_gen1 = v1["target"]["id"].as_str().unwrap().to_owned();
    assert!(handle_gen1.starts_with(&format!("@{snap1}.")));

    // Delete workspace shards AND edit `app_b/src/lib.rs` so mid-stream repair publishes a brand-new snapshot hash!
    let ws_shards_dir = ws
        .join(".rsym")
        .join(rsym_index::compat_dir_name())
        .join("shards");
    for ent in fs::read_dir(&ws_shards_dir).unwrap().flatten() {
        if ent.path().extension().and_then(|e| e.to_str()) == Some("ridx") {
            let _ = fs::remove_file(ent.path());
        }
    }
    std::thread::sleep(std::time::Duration::from_millis(20));
    fs::write(
        ws.join("app_b/src/lib.rs"),
        r#"pub fn mid_layer(n: u32) -> u32 {
    core_a::leaf_compute(n) + 20
}

pub fn new_gen_fn() -> u32 {
    99
}
"#,
    )
    .unwrap();

    // Query 2: triggers lazy shard miss on `app_b` -> auto repair -> new snapshot generation!
    writeln!(
        stdin,
        r#"{{"id":"q2","cmd":"def","target":"app_b::mid_layer"}}"#
    )
    .unwrap();
    stdin.flush().unwrap();
    let mut l2 = String::new();
    stdout.read_line(&mut l2).unwrap();
    let v2: Value = serde_json::from_str(l2.trim()).unwrap();
    assert_eq!(v2["resolution"], "unique", "{v2}");
    assert_eq!(v2["fresh"], true, "{v2}");
    assert_eq!(
        v2["snapshot_changed"], true,
        "must flag snapshot transition: {v2}"
    );
    assert_eq!(
        v2["prev_snapshot"], snap1,
        "must report prev_snapshot: {v2}"
    );
    let snap2 = v2["snapshot"].as_str().unwrap().to_owned();
    assert_ne!(
        snap2, snap1,
        "repaired world with edited source must have new snapshot id"
    );
    let handle_gen2 = v2["target"]["id"].as_str().unwrap().to_owned();

    // Query 3: reusing handle from generation 1 MUST fail honestly as stale (never silently mixed)!
    writeln!(
        stdin,
        "{{\"id\":\"q3\",\"cmd\":\"def\",\"target\":\"{handle_gen1}\"}}"
    )
    .unwrap();
    stdin.flush().unwrap();
    let mut l3 = String::new();
    stdout.read_line(&mut l3).unwrap();
    let v3: Value = serde_json::from_str(l3.trim()).unwrap();
    assert_eq!(
        v3["exit_code"], 4,
        "gen-1 handle must fail with EXIT_STALE_SNAPSHOT: {v3}"
    );
    assert_eq!(v3["expected_snapshot"], snap1, "{v3}");
    assert_eq!(v3["snapshot"], snap2, "{v3}");
    assert_eq!(v3["error"], "snapshot handle mismatch", "{v3}");
    assert!(
        v3.get("snapshot_changed").is_none(),
        "subsequent query must not repeat snapshot_changed: {v3}"
    );

    // Query 4: handle from generation 2 resolves cleanly!
    writeln!(
        stdin,
        "{{\"id\":\"q4\",\"cmd\":\"def\",\"target\":\"{handle_gen2}\"}}"
    )
    .unwrap();
    stdin.flush().unwrap();
    let mut l4 = String::new();
    stdout.read_line(&mut l4).unwrap();
    let v4: Value = serde_json::from_str(l4.trim()).unwrap();
    assert_eq!(v4["resolution"], "unique", "{v4}");
    assert_eq!(v4["snapshot"], snap2, "{v4}");
    assert!(v4.get("snapshot_changed").is_none(), "{v4}");

    drop(stdin);
    assert!(child.wait().unwrap().success());
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn impact_diff_same_module_impl_methods_by_global_def_id_e2e() {
    let root = fresh_temp_dir("impact-diff-same-mod-new");
    let ws = root.join("same_mod_ws");
    let shards = root.join("global_shards");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::create_dir_all(&shards).unwrap();
    let shards_s = shards.to_string_lossy().into_owned();

    fs::write(
        ws.join("Cargo.toml"),
        r#"[package]
name = "same_mod_demo"
version = "0.1.0"
edition = "2024"
"#,
    )
    .unwrap();
    fs::write(
        ws.join("src/lib.rs"),
        r#"pub struct A(pub u32);

impl A {
    pub fn new() -> Self {
        Self(1)
    }
}

pub struct B(pub A);

impl B {
    pub fn new() -> Self {
        Self(A::new())
    }
}
"#,
    )
    .unwrap();

    run_git(&ws, &["init", "-q"]);
    run_git(&ws, &["config", "user.email", "test@example.com"]);
    run_git(&ws, &["config", "user.name", "Test User"]);
    run_git(&ws, &["add", "."]);
    run_git(&ws, &["commit", "-q", "-m", "initial"]);

    // Modify ONLY `A::new` (same module & same method name as `B::new`).
    fs::write(
        ws.join("src/lib.rs"),
        r#"pub struct A(pub u32);

impl A {
    pub fn new() -> Self {
        Self(2)
    }
}

pub struct B(pub A);

impl B {
    pub fn new() -> Self {
        Self(A::new())
    }
}
"#,
    )
    .unwrap();

    let (rci, _, erri) = run_rsym(&ws, &["index", "--no-std", "--cache-dir", &shards_s]);
    assert_eq!(rci, 0, "index failed: {erri}");

    let (rc, out, err) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--max-bytes",
            "0",
            "--cache-dir",
            &shards_s,
            "impact",
            "--diff",
            "HEAD",
            "--depth",
            "2",
        ],
    );
    assert_eq!(rc, 0, "impact --diff failed: {err}");
    let v: Value = serde_json::from_str(out.trim()).expect("valid agent JSON");

    // Only `A::new` (line 4) is modified.
    let mod_syms = v["modified_symbols"].as_array().unwrap();
    assert_eq!(
        mod_syms.len(),
        1,
        "only A::new should be modified, got: {v}"
    );
    assert_eq!(mod_syms[0]["line"], 4, "{v}");

    // `B::new` (line 12) MUST NOT be excluded by string path collision; it MUST appear as both
    // a direct caller and an affected public API!
    let direct = v["direct_callers"].as_array().unwrap();
    assert!(
        direct.iter().any(|c| c["line"] == 12),
        "expected B::new (line 12) in direct_callers: {v}"
    );
    let pub_apis = v["affected_public_apis"].as_array().unwrap();
    assert!(
        pub_apis
            .iter()
            .any(|a| a["line"] == 4 && a["via"] == "modified"),
        "expected A::new (line 4) as modified public API: {v}"
    );
    assert!(
        pub_apis
            .iter()
            .any(|a| a["line"] == 12 && a["via"] == "caller"),
        "expected B::new (line 12) as affected caller public API: {v}"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn impact_diff_nested_git_repo_subdirectory_e2e() {
    let root = fresh_temp_dir("impact-diff-nested-git");
    let git_root = root.join("monorepo");
    let subpkg = git_root.join("services/api");
    let other_pkg = git_root.join("services/unrelated");
    let shards = root.join("global_shards");
    fs::create_dir_all(subpkg.join("src")).unwrap();
    fs::create_dir_all(other_pkg.join("src")).unwrap();
    fs::create_dir_all(&shards).unwrap();
    let shards_s = shards.to_string_lossy().into_owned();

    fs::write(git_root.join("README.md"), "# Monorepo\n").unwrap();
    fs::write(other_pkg.join("src/lib.rs"), "pub fn unrelated() {}\n").unwrap();
    fs::write(
        subpkg.join("Cargo.toml"),
        r#"[package]
name = "nested_api"
version = "0.1.0"
edition = "2024"
"#,
    )
    .unwrap();
    fs::write(
        subpkg.join("src/lib.rs"),
        r#"fn inner_calc(v: u32) -> u32 {
    v + 1
}

pub fn api_handler(x: u32) -> u32 {
    inner_calc(x) * 3
}
"#,
    )
    .unwrap();

    // Git repo lives at `git_root`, while the Cargo workspace lives in `git_root/services/api`.
    run_git(&git_root, &["init", "-q"]);
    run_git(&git_root, &["config", "user.email", "test@example.com"]);
    run_git(&git_root, &["config", "user.name", "Test User"]);
    run_git(&git_root, &["add", "."]);
    run_git(&git_root, &["commit", "-q", "-m", "initial monorepo"]);

    // Edit both the nested Cargo package and an unrelated file at the git root.
    fs::write(git_root.join("README.md"), "# Monorepo updated\n").unwrap();
    fs::write(
        subpkg.join("src/lib.rs"),
        r#"fn inner_calc(v: u32) -> u32 {
    v + 5
}

pub fn api_handler(x: u32) -> u32 {
    inner_calc(x) * 3
}
"#,
    )
    .unwrap();

    let (rci, _, erri) = run_rsym(&subpkg, &["index", "--no-std", "--cache-dir", &shards_s]);
    assert_eq!(rci, 0, "index nested subpkg failed: {erri}");

    let (rc, out, err) = run_rsym(
        &subpkg,
        &[
            "--format",
            "agent",
            "--max-bytes",
            "0",
            "--cache-dir",
            &shards_s,
            "impact",
            "--diff",
            "HEAD",
            "--depth",
            "2",
        ],
    );
    assert_eq!(rc, 0, "nested impact --diff failed: {err}");
    let v: Value = serde_json::from_str(out.trim()).expect("valid agent JSON");
    assert_eq!(v["changed_files"], serde_json::json!(["src/lib.rs"]), "{v}");
    let incomplete: Vec<&str> = v["incomplete"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert!(
        !incomplete.contains(&"changed_file_missing_on_disk"),
        "must not double-prefix nested repo paths: {v}"
    );
    assert!(
        v["modified_symbols"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| m["path"] == "nested_api::inner_calc"),
        "expected nested_api::inner_calc in modified_symbols: {v}"
    );
    assert!(
        v["affected_public_apis"]
            .as_array()
            .unwrap()
            .iter()
            .any(|a| a["path"] == "nested_api::api_handler"),
        "expected nested_api::api_handler in affected_public_apis: {v}"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn bugreport_redact_scrubs_cargo_target_dir_env_in_markdown_and_json_e2e() {
    let root = fresh_temp_dir("bugreport-redact-env");
    let (ws, shards) = build_two_crate_workspace(&root);
    let shards_s = shards.to_string_lossy().into_owned();
    let secret_target_dir = "/srv/example-project/build";

    let (rci, _, erri) = run_rsym(&ws, &["index", "--no-std", "--cache-dir", &shards_s]);
    assert_eq!(rci, 0, "index failed: {erri}");

    let out_md = Command::new(rsym_bin())
        .current_dir(&ws)
        .env("CARGO_TARGET_DIR", secret_target_dir)
        .args(["--cache-dir", &shards_s, "bugreport", "--redact"])
        .output()
        .expect("spawn bugreport markdown");
    assert!(
        out_md.status.success(),
        "bugreport markdown failed: {}",
        String::from_utf8_lossy(&out_md.stderr)
    );
    let md_str = String::from_utf8_lossy(&out_md.stdout);
    assert!(
        !md_str.contains(secret_target_dir) && !md_str.contains("example-project"),
        "redacted markdown leaked CARGO_TARGET_DIR:\n{md_str}"
    );
    assert!(
        md_str.contains("<REDACTED_PATH>"),
        "expected <REDACTED_PATH> placeholder in redacted markdown:\n{md_str}"
    );

    let out_json = Command::new(rsym_bin())
        .current_dir(&ws)
        .env("CARGO_TARGET_DIR", secret_target_dir)
        .args(["--cache-dir", &shards_s, "--json", "bugreport", "--redact"])
        .output()
        .expect("spawn bugreport json");
    assert!(
        out_json.status.success(),
        "bugreport json failed: {}",
        String::from_utf8_lossy(&out_json.stderr)
    );
    let json_str = String::from_utf8_lossy(&out_json.stdout);
    assert!(
        !json_str.contains(secret_target_dir) && !json_str.contains("example-project"),
        "redacted JSON leaked CARGO_TARGET_DIR:\n{json_str}"
    );
    let v: Value = serde_json::from_str(&json_str).expect("valid bugreport JSON");
    assert_eq!(
        v["data"]["doctor"]["editor_lsp"]["relevant_env"]["CARGO_TARGET_DIR"], "<REDACTED_PATH>",
        "{v}"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn impact_diff_nested_git_repo_with_mnemonic_prefix_e2e() {
    let root = fresh_temp_dir("impact-diff-mnemonic");
    let git_root = root.join("monorepo");
    let subpkg = git_root.join("services/api");
    let shards = root.join("global_shards");
    fs::create_dir_all(subpkg.join("src")).unwrap();
    fs::create_dir_all(&shards).unwrap();
    let shards_s = shards.to_string_lossy().into_owned();

    fs::write(
        subpkg.join("Cargo.toml"),
        "[package]\nname = \"mnemonic_api\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    fs::write(
        subpkg.join("src/lib.rs"),
        "fn helper(v: u32) -> u32 {\n    v + 1\n}\n\npub fn endpoint(x: u32) -> u32 {\n    helper(x) * 2\n}\n",
    )
    .unwrap();

    run_git(&git_root, &["init", "-q"]);
    run_git(&git_root, &["config", "user.email", "test@example.com"]);
    run_git(&git_root, &["config", "user.name", "Test User"]);
    // Enable mnemonic prefixes (`i/`, `w/`, `c/` instead of `a/`, `b/`) — rsym MUST still parse cleanly.
    run_git(&git_root, &["config", "diff.mnemonicPrefix", "true"]);
    run_git(&git_root, &["add", "."]);
    run_git(&git_root, &["commit", "-q", "-m", "init"]);

    fs::write(
        subpkg.join("src/lib.rs"),
        "fn helper(v: u32) -> u32 {\n    v + 9\n}\n\npub fn endpoint(x: u32) -> u32 {\n    helper(x) * 2\n}\n",
    )
    .unwrap();

    let (rci, _, erri) = run_rsym(&subpkg, &["index", "--no-std", "--cache-dir", &shards_s]);
    assert_eq!(rci, 0, "index failed: {erri}");

    let (rc, out, err) = run_rsym(
        &subpkg,
        &[
            "--format",
            "agent",
            "--max-bytes",
            "0",
            "--cache-dir",
            &shards_s,
            "impact",
            "--diff",
            "HEAD",
        ],
    );
    assert_eq!(rc, 0, "mnemonicPrefix impact --diff failed: {err}");
    let v: Value = serde_json::from_str(out.trim()).expect("valid agent JSON");
    assert_eq!(v["changed_files"], serde_json::json!(["src/lib.rs"]), "{v}");
    assert!(
        v["modified_symbols"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| m["path"] == "mnemonic_api::helper"),
        "expected mnemonic_api::helper in modified_symbols: {v}"
    );
    assert!(
        v["affected_public_apis"]
            .as_array()
            .unwrap()
            .iter()
            .any(|a| a["path"] == "mnemonic_api::endpoint"),
        "expected mnemonic_api::endpoint in affected_public_apis: {v}"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn bugreport_redact_scrubs_paths_with_spaces_in_markdown_and_json_e2e() {
    let root = fresh_temp_dir("bugreport-redact-spaces");
    let (ws, shards) = build_two_crate_workspace(&root);
    let shards_s = shards.to_string_lossy().into_owned();

    for (spaced_world, forbidden) in [
        (
            "/srv/Team Alpha/ProjectX/world.ridx",
            &["Team Alpha", "Alpha/ProjectX", "ProjectX"][..],
        ),
        (
            "/srv/Research and Development/ProjectX/world.ridx",
            &[
                "Research and Development",
                "Development/ProjectX",
                "ProjectX",
            ][..],
        ),
        (
            "C:\\Program Files (x86)\\My App\\world.ridx",
            &["Program Files", "(x86)", "My App"][..],
        ),
    ] {
        let out_md = Command::new(rsym_bin())
            .current_dir(&ws)
            .args([
                "--world",
                spaced_world,
                "--cache-dir",
                &shards_s,
                "bugreport",
                "--redact",
            ])
            .output()
            .expect("spawn bugreport markdown with spaced world");
        assert!(
            out_md.status.success(),
            "bugreport markdown failed: {}",
            String::from_utf8_lossy(&out_md.stderr)
        );
        let md_str = String::from_utf8_lossy(&out_md.stdout);
        for leak in forbidden {
            assert!(
                !md_str.contains(leak),
                "redacted markdown leaked `{leak}` for `{spaced_world}`:\n{md_str}"
            );
        }

        let out_json = Command::new(rsym_bin())
            .current_dir(&ws)
            .args([
                "--world",
                spaced_world,
                "--cache-dir",
                &shards_s,
                "--json",
                "bugreport",
                "--redact",
            ])
            .output()
            .expect("spawn bugreport json with spaced world");
        assert!(
            out_json.status.success(),
            "bugreport json failed: {}",
            String::from_utf8_lossy(&out_json.stderr)
        );
        let json_str = String::from_utf8_lossy(&out_json.stdout);
        for leak in forbidden {
            assert!(
                !json_str.contains(leak),
                "redacted JSON leaked `{leak}` for `{spaced_world}`:\n{json_str}"
            );
        }
    }

    let _ = fs::remove_dir_all(&root);
}
