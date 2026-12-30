//! End-to-end integration tests for the P3 AI-Agent CLI v1 contract:
//! - All 6 query command families (`symbols`, `def [--docs]`, `refs [--kind]`, `impls [--blanket]`,
//!   `calls in|out`, `outline [--pub-only]`)
//! - All 4 addressing modes (`@<snap8>.<c>.<d>`, `<file>:<line>:<col>`, qualified path, bare name)
//! - Ambiguity disambiguation (exit 3, never silently picking `ids[0]`)
//! - Stale snapshot handle mismatch & `--fresh=check` (exit 4)
//! - Offline `--fresh=auto` incremental refresh after edit (exit 0 + `fresh: true`)
//! - Strict `--max-bytes` valid single-line JSON truncation
//! - 5-way concurrent `--fresh=auto` `.rsym/index.lock` contention safety

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use serde_json::Value;

static SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);
impl TempDir {
    fn new(name: &str) -> Self {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("rsym-cli-e2e-{name}-{}-{id}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn rsym_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_rsym"))
}

fn run_rsym(cwd: &Path, args: &[&str]) -> (i32, String, String) {
    let out = Command::new(rsym_bin())
        .current_dir(cwd)
        .args(args)
        .output()
        .expect("spawn rsym binary");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn agent_cli_commands_addressing_honesty_budget_and_concurrent_lock() {
    let tmp = TempDir::new("agent-v1");
    let ws = tmp.0.join("ws");
    let shards = tmp.0.join("shards");
    fs::create_dir_all(ws.join("core_a/src")).unwrap();
    fs::create_dir_all(ws.join("app_b/src")).unwrap();

    fs::write(
        ws.join("Cargo.toml"),
        "[workspace]\nmembers = [\"core_a\", \"app_b\"]\nresolver = \"2\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("core_a/Cargo.toml"),
        "[package]\nname = \"core_a\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("core_a/src/lib.rs"),
        r#"/// Primary greeting trait.
pub trait Speak {
    fn speak(&self) -> u32;
}

/// Unique robot type with doc comment.
pub struct Robot {
    pub id: u32,
}

impl Robot {
    pub fn build(id: u32) -> Self {
        Self { id }
    }
}

impl Speak for Robot {
    fn speak(&self) -> u32 {
        self.id
    }
}

pub trait Tag {}
impl<T: Speak> Tag for T {}

pub struct SharedName;
"#,
    )
    .unwrap();

    fs::write(
        ws.join("app_b/Cargo.toml"),
        "[package]\nname = \"app_b\"\nversion = \"0.1.0\"\nedition = \"2024\"\n[dependencies]\ncore_a = { path = \"../core_a\" }\n",
    )
    .unwrap();
    fs::write(
        ws.join("app_b/src/lib.rs"),
        r#"use core_a::{Robot, Speak};

pub struct SharedName;

pub fn helper_fn() -> u32 {
    let r = Robot::build(7);
    r.speak()
}

pub fn entry_fn() -> u32 {
    helper_fn()
}
"#,
    )
    .unwrap();

    let shards_s = shards.to_string_lossy().into_owned();

    // 0. Initial index (`--no-std` for fast deterministic test).
    let (code, stdout, stderr) = run_rsym(&ws, &["index", "--no-std", "--cache-dir", &shards_s]);
    assert_eq!(code, 0, "index failed: stdout={stdout} stderr={stderr}");

    // 1. `symbols` under `--format agent`: single-line JSON + `@<snap8>.<c>.<d>` handle!
    let (code, out, err) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--cache-dir",
            &shards_s,
            "symbols",
            "Robot",
        ],
    );
    assert_eq!(code, 0, "symbols failed: {out} {err}");
    assert_eq!(
        out.trim().lines().count(),
        1,
        "agent output must be single-line JSON"
    );
    let v: Value = serde_json::from_str(out.trim()).expect("valid JSON");
    assert_eq!(v["v"], 1);
    assert_eq!(v["fresh"], true);
    assert_eq!(v["resolution"], "unique");
    let snap = v["snapshot"].as_str().expect("snapshot string").to_owned();
    assert_eq!(snap.len(), 8);
    let robot_handle = v["items"][0]["id"].as_str().expect("handle").to_owned();
    assert!(robot_handle.starts_with(&format!("@{snap}.")));
    assert_eq!(v["items"][0]["file"], "core_a/src/lib.rs");

    // 2. `def` with all 4 addressing modes:
    //    2a. Snapshot-bound handle + `--docs`
    let (code, out, _) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--cache-dir",
            &shards_s,
            "def",
            &robot_handle,
            "--docs",
        ],
    );
    assert_eq!(code, 0);
    let v: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(v["target"]["path"], "core_a::Robot");
    assert!(
        v["target"]["docs"]
            .as_str()
            .unwrap_or("")
            .contains("Unique robot type")
    );

    //    2b. Qualified path (`core_a::Robot::build`)
    let (code, out, _) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--cache-dir",
            &shards_s,
            "def",
            "core_a::Robot::build",
        ],
    );
    assert_eq!(code, 0, "qualified def failed: {out}");
    let v: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(v["resolution"], "unique");
    assert_eq!(v["target"]["kind"], "fn");

    //    2c. File:line:col position (from member subdir `app_b` -> unified workspace root discovery!)
    let (code, out, _) = run_rsym(
        &ws.join("app_b"),
        &[
            "--format",
            "agent",
            "--cache-dir",
            &shards_s,
            "def",
            "src/lib.rs:6:13",
        ],
    );
    assert_eq!(code, 0, "pos def from member subdir failed: {out}");
    let v: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(v["target"]["path"], "core_a::Robot");

    //    2d. Ambiguous bare name (`SharedName` exists in BOTH `core_a` and `app_b`) -> exit 3 + candidates!
    let (code, out, _) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--cache-dir",
            &shards_s,
            "def",
            "SharedName",
        ],
    );
    assert_eq!(
        code, 3,
        "ambiguous bare name must exit 3, got {code}: {out}"
    );
    let v: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(v["resolution"], "ambiguous");
    assert_eq!(v["candidates"].as_array().unwrap().len(), 2);

    //    2e. Stale snapshot handle -> exit 4!
    let (code, out, _) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--cache-dir",
            &shards_s,
            "def",
            "@00000000.0.0",
        ],
    );
    assert_eq!(
        code, 4,
        "stale snapshot handle must exit 4, got {code}: {out}"
    );
    let v: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(v["fresh"], false);

    // 3. `refs` via handle + `--kind import` filter!
    let (code, out, _) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--cache-dir",
            &shards_s,
            "refs",
            &robot_handle,
        ],
    );
    assert_eq!(code, 0, "refs by handle failed: {out}");
    let v: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(v["scope"], "workspace");
    let files = v["files"].as_array().unwrap();
    assert!(
        !files.is_empty(),
        "Robot should have references in app_b/src/lib.rs: {v}"
    );
    assert_eq!(files[0][0], "app_b/src/lib.rs");

    let (code, out_imp, _) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--cache-dir",
            &shards_s,
            "refs",
            &robot_handle,
            "--kind",
            "import",
        ],
    );
    assert_eq!(code, 0);
    let vi: Value = serde_json::from_str(out_imp.trim()).unwrap();
    assert_eq!(vi["files"][0][1][0][2], "import");

    // 4. `impls` with and without `--blanket` on `Tag` (which ONLY has `impl<T: Speak> Tag for T`)!
    let (code, out_no_b, _) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--cache-dir",
            &shards_s,
            "impls",
            "Tag",
        ],
    );
    assert_eq!(code, 0);
    let vb0: Value = serde_json::from_str(out_no_b.trim()).unwrap();
    assert_eq!(
        vb0["items"].as_array().unwrap().len(),
        0,
        "blanket impl excluded by default: {vb0}"
    );

    let (code, out_b, _) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--cache-dir",
            &shards_s,
            "impls",
            "Tag",
            "--blanket",
        ],
    );
    assert_eq!(code, 0);
    let vb1: Value = serde_json::from_str(out_b.trim()).unwrap();
    assert_eq!(
        vb1["items"].as_array().unwrap().len(),
        1,
        "blanket impl included with --blanket: {vb1}"
    );

    // 5. `calls in` and `calls out` (strict 1-hop) on `helper_fn`!
    let (code, out_in, _) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--cache-dir",
            &shards_s,
            "calls",
            "in",
            "helper_fn",
        ],
    );
    assert_eq!(code, 0, "calls in failed: {out_in}");
    let vin: Value = serde_json::from_str(out_in.trim()).unwrap();
    assert_eq!(vin["direction"], "in");
    assert_eq!(vin["items"][0]["path"], "app_b::entry_fn");

    let (code, out_out, _) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--cache-dir",
            &shards_s,
            "calls",
            "out",
            "helper_fn",
        ],
    );
    assert_eq!(code, 0, "calls out failed: {out_out}");
    let vout: Value = serde_json::from_str(out_out.trim()).unwrap();
    assert_eq!(vout["direction"], "out");
    let callees: Vec<&str> = vout["items"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|i| i["path"].as_str())
        .collect();
    assert!(
        callees.iter().any(|p| p.ends_with("build")),
        "expected build callee: {callees:?}"
    );
    assert!(
        callees.iter().any(|p| p.ends_with("speak")),
        "expected speak callee: {callees:?}"
    );

    // 6. `outline --pub-only` + strict `--max-bytes` valid-JSON truncation!
    let (code, out_ol, _) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--max-bytes",
            "220",
            "--cache-dir",
            &shards_s,
            "outline",
            "core_a/src/lib.rs",
            "--pub-only",
        ],
    );
    assert_eq!(code, 0, "outline failed: {out_ol}");
    let trimmed = out_ol.trim();
    assert!(
        trimmed.len() <= 220,
        "must strictly obey --max-bytes 220, got {} bytes: {trimmed}",
        trimmed.len()
    );
    let vol: Value =
        serde_json::from_str(trimmed).expect("truncated output must still be 100% valid JSON");
    assert_eq!(vol["truncated"], true);

    // 7. Edit a `.rs` file -> `--fresh=check` fails exit 4 -> 5 concurrent `--fresh=auto` agents
    //    all contend on `.rsym/index.lock` cleanly and converge on the EXACT same new snapshot!
    std::thread::sleep(Duration::from_millis(25));
    fs::write(
        ws.join("app_b/src/lib.rs"),
        r#"use core_a::{Robot, Speak};

pub struct SharedName;
pub struct NewlyAddedByAgent;

pub fn helper_fn() -> u32 {
    let r = Robot::build(9);
    r.speak()
}

pub fn entry_fn() -> u32 {
    helper_fn()
}
"#,
    )
    .unwrap();

    let (code, out_chk, _) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--fresh",
            "check",
            "--cache-dir",
            &shards_s,
            "symbols",
            "NewlyAddedByAgent",
        ],
    );
    assert_eq!(
        code, 4,
        "--fresh=check on edited file must exit 4, got {code}: {out_chk}"
    );

    let mut handles = Vec::new();
    for _ in 0..5 {
        let ws_c = ws.clone();
        let sh_c = shards_s.clone();
        handles.push(std::thread::spawn(move || {
            run_rsym(
                &ws_c,
                &[
                    "--format",
                    "agent",
                    "--fresh",
                    "auto",
                    "--cache-dir",
                    &sh_c,
                    "def",
                    "NewlyAddedByAgent",
                ],
            )
        }));
    }
    let mut seen_snaps = Vec::new();
    for h in handles {
        let (c, o, e) = h.join().unwrap();
        assert_eq!(c, 0, "concurrent --fresh=auto failed: out={o} err={e}");
        let vj: Value = serde_json::from_str(o.trim()).expect("valid JSON under concurrency");
        assert_eq!(vj["fresh"], true);
        assert_eq!(vj["target"]["path"], "app_b::NewlyAddedByAgent");
        seen_snaps.push(vj["snapshot"].as_str().unwrap().to_owned());
    }
    assert!(
        seen_snaps.iter().all(|s| s == &seen_snaps[0]),
        "all 5 concurrent agents must observe same snapshot: {seen_snaps:?}"
    );
    assert_ne!(seen_snaps[0], snap, "snapshot ID must advance after edit");
}

#[test]
fn agent_cli_edge_cases_json_errors_max_bytes_kind_and_calls() {
    let tmp = TempDir::new("agent-edge");
    let ws = tmp.0.join("ws");
    let shards = tmp.0.join("shards");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"edge_ws\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("src/sub.rs"),
        "/// Doc comment for EdgeType.\npub struct EdgeType;\npub fn leaf_fn() -> u32 { 1 }\n",
    )
    .unwrap();
    // Put multiple non-import usages BEFORE a nested `use` so pre-limit filtering would miss `import` if broken!
    fs::write(
        ws.join("src/lib.rs"),
        r#"pub mod sub;
pub fn use_types(a: sub::EdgeType, b: sub::EdgeType) -> sub::EdgeType {
    let _ = a;
    b
}
pub fn caller_a() -> u32 { sub::leaf_fn() }
pub fn caller_b() -> u32 { sub::leaf_fn() }
pub fn value_ref_only() -> fn() -> u32 { sub::leaf_fn }
pub mod nested {
    use crate::sub::EdgeType;
    pub fn takes(_e: EdgeType) {}
}
"#,
    )
    .unwrap();

    let shards_s = shards.to_string_lossy().into_owned();
    let (code, _, err) = run_rsym(&ws, &["index", "--no-std", "--cache-dir", &shards_s]);
    assert_eq!(code, 0, "index failed: {err}");

    // 1. Clap parse failure under `--format agent` emits valid single-line JSON + exit 2,
    //    including when a prior flag is missing its value (`--max-bytes --format agent`)!
    for bad_args in [
        vec!["--format", "agent", "refs", "--unknown-flag-xyz"],
        vec!["--max-bytes", "--format", "agent", "symbols", "EdgeType"],
        vec![
            "--format",
            "agent",
            "--max-bytes",
            "1",
            "symbols",
            "EdgeType",
        ],
    ] {
        let (code, out, _) = run_rsym(&ws, &bad_args);
        assert_eq!(
            code, 2,
            "clap/usage error for {bad_args:?} under --format agent must exit 2: {out}"
        );
        assert_eq!(
            out.trim().lines().count(),
            1,
            "must be single-line JSON: {out}"
        );
        let vj: Value = serde_json::from_str(out.trim()).expect("usage error must be valid JSON");
        assert_eq!(vj["v"], 1);
        assert_eq!(vj["exit_code"], 2);
        assert!(vj["error"].as_str().is_some_and(|s| !s.is_empty()));
    }

    // 2. Universal `--max-bytes 48` cap across `def --docs`, `unresolved`, `stale`, and `stats`!
    for args in [
        vec![
            "--format",
            "agent",
            "--max-bytes",
            "48",
            "--cache-dir",
            &shards_s,
            "def",
            "EdgeType",
            "--docs",
        ],
        vec![
            "--format",
            "agent",
            "--max-bytes",
            "48",
            "--cache-dir",
            &shards_s,
            "def",
            "NoSuchSymbolXYZ",
        ],
        vec![
            "--format",
            "agent",
            "--max-bytes",
            "48",
            "--cache-dir",
            &shards_s,
            "def",
            "@deadbeef.0.0",
        ],
        vec!["--format", "agent", "--max-bytes", "48", "stats"],
    ] {
        let (_c, o, _e) = run_rsym(&ws, &args);
        let trimmed = o.trim();
        assert!(
            trimmed.len() <= 48,
            "args {args:?} exceeded --max-bytes 48 ({} bytes): {trimmed}",
            trimmed.len()
        );
        let parsed: Value = serde_json::from_str(trimmed).expect("must remain valid JSON");
        assert_eq!(parsed["truncated"], true);
    }

    // 3. `refs --kind import --limit 1` must NOT drop the import behind earlier type refs!
    let (code, out, err) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--cache-dir",
            &shards_s,
            "refs",
            "EdgeType",
            "--kind",
            "import",
            "--limit",
            "1",
        ],
    );
    assert_eq!(code, 0, "refs --kind import failed: {out} {err}");
    let vr: Value = serde_json::from_str(out.trim()).unwrap();
    let files = vr["files"].as_array().expect("files array");
    assert!(
        !files.is_empty(),
        "refs --kind import --limit 1 must find import hit: {out}"
    );

    // 4. `calls in --limit 1` propagates `truncated: true` honestly!
    let (code, out, err) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--cache-dir",
            &shards_s,
            "calls",
            "in",
            "leaf_fn",
            "--limit",
            "1",
        ],
    );
    assert_eq!(code, 0, "calls in failed: {out} {err}");
    let vc: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(vc["items"].as_array().unwrap().len(), 1);
    assert_eq!(
        vc["truncated"], true,
        "calls in --limit 1 with 2 callers must set truncated=true: {out}"
    );

    // 5. `refs --kind call` excludes non-call function-value references (`value_ref_only`)!
    let (code, out, err) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--cache-dir",
            &shards_s,
            "refs",
            "leaf_fn",
            "--kind",
            "call",
        ],
    );
    assert_eq!(code, 0, "refs --kind call failed: {out} {err}");
    assert!(
        !out.contains("value_ref_only"),
        "refs --kind call must NOT classify function-value reference as call: {out}"
    );
    assert!(out.contains("caller_a") && out.contains("caller_b"));
}

#[test]
fn cli_ux_outline_partial_children_missing_index_cache_env_and_rust_src_warning() {
    let tmp = TempDir::new("cli-ux");
    let ws = tmp.0.join("ws");
    let env_cache = tmp.0.join("env-cas");
    let flag_cache = tmp.0.join("flag-cas");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"ux_ws\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();

    // Generate a file whose first `impl` block easily exceeds the default 4096-byte `--max-bytes`.
    let mut src = String::from("pub struct BigStream;\n\nimpl BigStream {\n");
    for i in 0..55 {
        src.push_str(&format!(
            "    pub fn operation_{i:02}(&self, payload: &[u8], timeout_ms: u64) -> Result<usize, u32> {{ let _ = (payload, timeout_ms); Ok({i}) }}\n"
        ));
    }
    src.push_str("}\n");
    fs::write(ws.join("src/lib.rs"), &src).unwrap();

    // 1. Missing `.rsym/world.ridx` under `--fresh=allow` gives an actionable `rsym index` error
    //    (exit 6, no raw `os error 2`) in BOTH text and `--format agent` modes!
    let (code_txt, _out_txt, err_txt) = run_rsym(&ws, &["--fresh", "allow", "def", "BigStream"]);
    assert_eq!(
        code_txt, 6,
        "missing index under --fresh=allow must exit 6: stderr={err_txt}"
    );
    assert!(
        err_txt.contains("rsym index") && err_txt.contains("world.ridx"),
        "missing index error must be actionable with path & hint, got: {err_txt}"
    );
    assert!(
        !err_txt.contains("os error 2"),
        "missing index error must not dump bare os error 2: {err_txt}"
    );

    let (code_ag, out_ag, _err_ag) = run_rsym(
        &ws,
        &["--format", "agent", "--fresh", "allow", "def", "BigStream"],
    );
    assert_eq!(code_ag, 6, "agent missing index must exit 6: {out_ag}");
    assert_eq!(out_ag.trim().lines().count(), 1);
    let vag: Value = serde_json::from_str(out_ag.trim()).expect("valid agent JSON error");
    assert_eq!(vag["v"], 1);
    assert_eq!(vag["exit_code"], 6);
    assert!(
        vag["error"]
            .as_str()
            .is_some_and(|s| s.contains("rsym index") && s.contains("world.ridx")),
        "agent JSON error must be actionable: {vag}"
    );

    // 2. `RSYM_CACHE_DIR` env var is honored when `--cache-dir` is omitted, and `--cache-dir` wins when both are set.
    let out_env = Command::new(rsym_bin())
        .current_dir(&ws)
        .env("RSYM_CACHE_DIR", &env_cache)
        .args(["index", "--no-std", "--format", "json"])
        .output()
        .expect("spawn rsym index with RSYM_CACHE_DIR");
    assert_eq!(
        out_env.status.code(),
        Some(0),
        "index with RSYM_CACHE_DIR failed: stderr={}",
        String::from_utf8_lossy(&out_env.stderr)
    );
    assert!(
        !String::from_utf8_lossy(&out_env.stderr).contains("rust-src"),
        "--no-std must not emit missing rust-src warning: {}",
        String::from_utf8_lossy(&out_env.stderr)
    );
    let venv: Value = serde_json::from_slice(&out_env.stdout).expect("valid index json");
    assert_eq!(
        venv["data"]["shards_dir"].as_str(),
        Some(env_cache.to_string_lossy().as_ref()),
        "RSYM_CACHE_DIR must control shards_dir: {venv}"
    );

    let flag_cache_s = flag_cache.to_string_lossy().into_owned();
    let out_flag = Command::new(rsym_bin())
        .current_dir(&ws)
        .env("RSYM_CACHE_DIR", &env_cache)
        .args([
            "index",
            "--no-std",
            "--format",
            "json",
            "--cache-dir",
            &flag_cache_s,
        ])
        .output()
        .expect("spawn rsym index with --cache-dir override");
    assert_eq!(out_flag.status.code(), Some(0));
    let vflag: Value = serde_json::from_slice(&out_flag.stdout).expect("valid override json");
    assert_eq!(
        vflag["data"]["shards_dir"].as_str(),
        Some(flag_cache_s.as_str()),
        "explicit --cache-dir must override RSYM_CACHE_DIR: {vflag}"
    );

    // 3. `outline --pub-only` on a file with a >4 KiB `impl` block returns non-empty partial `items`
    //    with `truncated: true` and strictly `<= 4096` bytes (and also obeys tiny `--max-bytes 24`)!
    let (code_ol, out_ol, err_ol) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--cache-dir",
            &flag_cache_s,
            "outline",
            "src/lib.rs",
            "--pub-only",
        ],
    );
    assert_eq!(code_ol, 0, "outline failed: out={out_ol} err={err_ol}");
    let trimmed = out_ol.trim();
    assert!(
        trimmed.len() <= 4096,
        "outline must stay <= default 4096 bytes, got {}",
        trimmed.len()
    );
    assert_eq!(trimmed.lines().count(), 1);
    let vol: Value = serde_json::from_str(trimmed).expect("valid JSON outline");
    assert_eq!(vol["truncated"], true);
    let items = vol["items"].as_array().expect("items array");
    assert!(
        !items.is_empty(),
        "outline must not return empty items on >4 KiB impl block: {trimmed}"
    );
    let impl_item = items
        .iter()
        .find(|it| it["kind"] == "impl")
        .expect("outline must retain enclosing impl header");
    let children = impl_item["children"]
        .as_array()
        .expect("enclosing impl must retain partial children");
    assert!(
        !children.is_empty() && children.len() < 55,
        "expected partial trimmed children (1..55), got {}: {trimmed}",
        children.len()
    );

    let (code_tiny, out_tiny, _) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--max-bytes",
            "24",
            "--cache-dir",
            &flag_cache_s,
            "outline",
            "src/lib.rs",
            "--pub-only",
        ],
    );
    assert_eq!(code_tiny, 0);
    let tiny = out_tiny.trim();
    assert!(tiny.len() <= 24, "tiny outline exceeded 24 bytes: {tiny}");
    let vtiny: Value = serde_json::from_str(tiny).expect("tiny outline must be valid JSON");
    assert_eq!(vtiny["truncated"], true);

    // 4. Missing `rust-src` warning on `rsym index` (without `--no-std`):
    //    emits warning strictly to stderr while keeping `--format agent` stdout valid single-line JSON!
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;

        let fake_bin = tmp.0.join("fake-bin");
        let empty_sysroot = tmp.0.join("empty-sysroot");
        fs::create_dir_all(&fake_bin).unwrap();
        fs::create_dir_all(&empty_sysroot).unwrap();

        let orig_path = std::env::var("PATH").unwrap_or_default();
        let real_rustc = std::env::split_paths(&orig_path)
            .map(|d| d.join("rustc"))
            .find(|p| p.is_file())
            .expect("rustc must exist in PATH");

        let shim = fake_bin.join("rustc");
        fs::write(
            &shim,
            format!(
                "#!/bin/sh\nif [ \"$1\" = \"--print\" ] && [ \"$2\" = \"sysroot\" ]; then\n  printf '%s\\n' '{}'\n  exit 0\nfi\nexec '{}' \"$@\"\n",
                empty_sysroot.display(),
                real_rustc.display()
            ),
        )
        .unwrap();
        fs::set_permissions(&shim, fs::Permissions::from_mode(0o755)).unwrap();

        let mut path_entries = vec![fake_bin];
        path_entries.extend(std::env::split_paths(&orig_path));
        let test_path = std::env::join_paths(path_entries).unwrap();

        let out_warn = Command::new(rsym_bin())
            .current_dir(&ws)
            .env("PATH", &test_path)
            .env("RUSTC", &shim)
            .env("XDG_CACHE_HOME", tmp.0.join("xdg"))
            .env("RSYM_CACHE_DIR", &env_cache)
            .args(["index", "--format", "agent"])
            .output()
            .expect("spawn rsym index with missing rust-src");
        assert_eq!(
            out_warn.status.code(),
            Some(0),
            "index with missing rust-src must exit 0: stderr={}",
            String::from_utf8_lossy(&out_warn.stderr)
        );
        let stdout_s = String::from_utf8_lossy(&out_warn.stdout);
        let stderr_s = String::from_utf8_lossy(&out_warn.stderr);
        assert_eq!(
            stdout_s.trim().lines().count(),
            1,
            "--format agent stdout must stay single-line JSON: {stdout_s}"
        );
        let vw: Value =
            serde_json::from_str(stdout_s.trim()).expect("agent index stdout must be valid JSON");
        assert_eq!(vw["data"]["sysroot_crates"], 0);
        assert!(
            stderr_s.contains("warning:") && stderr_s.contains("rustup component add rust-src"),
            "missing rust-src must warn on stderr, got: {stderr_s}"
        );
    }
}

#[test]
fn refs_on_unresolved_method_never_fabricates_unique_and_is_order_independent() {
    let tmp = TempDir::new("refs-honesty");
    let shards = tmp.0.join("shards");
    let shards_s = shards.to_string_lossy().into_owned();

    let src_ab = r#"pub struct A;
pub struct B;
impl A {
    pub fn measure(&self) {}
}
impl B {
    pub fn measure(&self) {}
}
pub fn call_a(a: &A) {
    a.measure();
}
pub fn call_b(b: &B) {
    b.measure();
}
pub fn editing() {
    pending.measure();
}
"#;
    let src_ba = r#"pub struct B;
pub struct A;
impl B {
    pub fn measure(&self) {}
}
impl A {
    pub fn measure(&self) {}
}
pub fn call_b(b: &B) {
    b.measure();
}
pub fn call_a(a: &A) {
    a.measure();
}
pub fn editing() {
    pending.measure();
}
"#;

    let mut outcomes = Vec::new();
    for (name, src) in [("ws_ab", src_ab), ("ws_ba", src_ba)] {
        let ws = tmp.0.join(name);
        fs::create_dir_all(ws.join("src")).unwrap();
        fs::write(
            ws.join("Cargo.toml"),
            format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2024\"\n"),
        )
        .unwrap();
        let lib_rs = ws.join("src/lib.rs");
        fs::write(&lib_rs, src).unwrap();

        let (code, _, err) = run_rsym(&ws, &["--cache-dir", &shards_s, "index", "--no-std"]);
        assert_eq!(code, 0, "index failed for {name}: {err}");

        // Find 1-based line:col of `measure` in `pending.measure()`.
        let pending_line = src
            .lines()
            .position(|l| l.contains("pending.measure()"))
            .unwrap()
            + 1;
        let pending_col = src
            .lines()
            .nth(pending_line - 1)
            .unwrap()
            .find("measure")
            .unwrap()
            + 1;
        let pos = format!("{}:{}:{}", lib_rs.display(), pending_line, pending_col);

        let (rc_def, out_def, _) = run_rsym(
            &ws,
            &["--format", "agent", "--cache-dir", &shards_s, "def", &pos],
        );
        assert_eq!(rc_def, 3, "{name} def must exit 3: {out_def}");
        let vdef: Value = serde_json::from_str(out_def.trim()).unwrap();
        assert_eq!(vdef["resolution"], "unresolved");

        let (rc_refs, out_refs, _) = run_rsym(
            &ws,
            &["--format", "agent", "--cache-dir", &shards_s, "refs", &pos],
        );
        assert_eq!(rc_refs, 3, "{name} refs must exit 3: {out_refs}");
        let vrefs: Value = serde_json::from_str(out_refs.trim()).unwrap();
        assert_eq!(vrefs["resolution"], "unresolved");
        assert_eq!(vrefs["confidence"], "fallback");
        assert!(vrefs["target"].is_null());
        assert!(vrefs["files"].as_array().unwrap().is_empty());
        let inc: Vec<String> = vrefs["incomplete"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_str().unwrap().to_owned())
            .collect();
        assert!(
            inc.contains(&"receiver_type_unresolved".to_owned()),
            "missing receiver_type_unresolved: {vrefs}"
        );
        outcomes.push((
            vrefs["resolution"].clone(),
            vrefs["confidence"].clone(),
            inc,
        ));

        // Positive control: `a.measure()` must still be unique + inferred!
        let a_line = src.lines().position(|l| l.contains("a.measure()")).unwrap() + 1;
        let a_col = src
            .lines()
            .nth(a_line - 1)
            .unwrap()
            .find("measure")
            .unwrap()
            + 1;
        let pos_a = format!("{}:{}:{}", lib_rs.display(), a_line, a_col);
        let (rc_a, out_a, _) = run_rsym(
            &ws,
            &[
                "--format",
                "agent",
                "--cache-dir",
                &shards_s,
                "refs",
                &pos_a,
            ],
        );
        assert_eq!(rc_a, 0, "{name} a.measure() refs must exit 0: {out_a}");
        let va: Value = serde_json::from_str(out_a.trim()).unwrap();
        assert_eq!(va["resolution"], "unique");
        assert_eq!(va["confidence"], "inferred");
        assert!(!va["files"].as_array().unwrap().is_empty());
    }
    assert_eq!(
        outcomes[0], outcomes[1],
        "unresolved refs must be independent of impl declaration order"
    );
}

#[test]
fn calls_out_reports_incomplete_and_unresolved_count_honestly() {
    let tmp = TempDir::new("calls-out-honesty");
    let ws = tmp.0.join("ws");
    let shards = tmp.0.join("shards");
    let shards_s = shards.to_string_lossy().into_owned();
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"calls_honesty\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("src/lib.rs"),
        r#"pub struct A;
impl A {
    pub fn measure(&self) {}
}
pub struct Pair(pub u32);
pub fn helper() {}
pub fn clean() {
    #[allow(unused)]
    let Pair(_) = Pair(1u32);
    helper();
}
pub fn editing() {
    pending.measure();
}
pub fn missing_free() {
    not_defined_anywhere();
}
"#,
    )
    .unwrap();

    let (code, _, err) = run_rsym(&ws, &["--cache-dir", &shards_s, "index", "--no-std"]);
    assert_eq!(code, 0, "index failed: {err}");

    // 1. Clean function: incomplete == [] and unresolved_count == 0.
    //    Verified callable tuple constructor `Pair(1u32)` IS included as a leaf callee (1 site),
    //    while pattern `let Pair(_)` is skipped!
    let (rc, out, err) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--cache-dir",
            &shards_s,
            "calls",
            "out",
            "calls_honesty::clean",
        ],
    );
    assert_eq!(rc, 0, "clean calls out failed: {out} {err}");
    let vc: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(vc["resolution"], "unique");
    assert!(vc["incomplete"].as_array().unwrap().is_empty());
    assert_eq!(vc["unresolved_count"], 0);
    let clean_items = vc["items"].as_array().unwrap();
    assert_eq!(
        clean_items.len(),
        2,
        "expected helper + verified tuple constructor Pair(1u32), got {clean_items:?}"
    );
    let pair_item = clean_items
        .iter()
        .find(|i| i["path"].as_str().is_some_and(|p| p.ends_with("::Pair")))
        .unwrap_or_else(|| panic!("expected Pair constructor callee, got {clean_items:?}"));
    assert_eq!(
        pair_item["sites"].as_array().map(Vec::len),
        Some(1),
        "only Pair(1u32) call site (not pattern Pair(_)) must be counted: {pair_item:?}"
    );
    assert!(
        clean_items
            .iter()
            .any(|i| i["path"].as_str().is_some_and(|p| p.ends_with("::helper"))),
        "expected helper callee: {clean_items:?}"
    );

    // 2. Editing function with unresolved receiver `pending.measure()`:
    //    items == [], unresolved_count == 1, incomplete contains `receiver_type_unresolved`!
    let (rc, out, err) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--cache-dir",
            &shards_s,
            "calls",
            "out",
            "calls_honesty::editing",
        ],
    );
    assert_eq!(rc, 0, "editing calls out failed: {out} {err}");
    let ve: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(ve["resolution"], "unique");
    assert!(ve["items"].as_array().unwrap().is_empty());
    assert_eq!(ve["unresolved_count"], 1);
    assert!(
        ve["incomplete"]
            .as_array()
            .unwrap()
            .iter()
            .any(|s| s == "receiver_type_unresolved"),
        "expected receiver_type_unresolved in incomplete: {ve}"
    );

    // 3. Unresolved free call `not_defined_anywhere()`:
    //    unresolved_count == 1, incomplete contains `unresolved_call`!
    let (rc, out, err) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--cache-dir",
            &shards_s,
            "calls",
            "out",
            "calls_honesty::missing_free",
        ],
    );
    assert_eq!(rc, 0, "missing_free calls out failed: {out} {err}");
    let vm: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(vm["unresolved_count"], 1);
    assert!(
        vm["incomplete"]
            .as_array()
            .unwrap()
            .iter()
            .any(|s| s == "unresolved_call"),
        "expected unresolved_call in incomplete: {vm}"
    );
}

#[test]
fn calls_and_impls_position_targets_enforce_resolution_confidence() {
    let tmp = TempDir::new("confidence-unified");
    let ws = tmp.0.join("ws");
    let shards = tmp.0.join("shards");
    let shards_s = shards.to_string_lossy().into_owned();
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"conf_ws\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    // Only ONE `unique_method` and ONE `UniqueOnlyType` exist in the workspace so FST fallback
    // returns `defs.len() == 1` — `calls in`, `calls out`, and `impls` MUST still refuse `Fallback`!
    let src = r#"pub mod hidden {
    pub struct UniqueOnlyType;
    impl UniqueOnlyType {
        pub fn unique_method(&self) {
            callee_leaf();
        }
    }
    pub fn callee_leaf() {}
}

pub fn exact_caller(u: &hidden::UniqueOnlyType) {
    u.unique_method();
}

pub fn fallback_sites() {
    pending.unique_method();
    let _x: UniqueOnlyType = todo!();
}
"#;
    let lib_rs = ws.join("src/lib.rs");
    fs::write(&lib_rs, src).unwrap();

    let (code, _, err) = run_rsym(&ws, &["--cache-dir", &shards_s, "index", "--no-std"]);
    assert_eq!(code, 0, "index failed: {err}");

    let pos_of = |needle_line: &str, token: &str| -> String {
        let line = src.lines().position(|l| l.contains(needle_line)).unwrap() + 1;
        let col = src.lines().nth(line - 1).unwrap().find(token).unwrap() + 1;
        format!("{}:{line}:{col}", lib_rs.display())
    };

    let fallback_method_pos = pos_of("pending.unique_method()", "unique_method");
    let fallback_type_pos = pos_of("let _x: UniqueOnlyType", "UniqueOnlyType");
    let inferred_method_pos = pos_of("u.unique_method()", "unique_method");
    let exact_type_pos = pos_of("pub struct UniqueOnlyType;", "UniqueOnlyType");

    // 1. Single-candidate Fallback on `pending.unique_method()`: BOTH `calls in` and `calls out` MUST exit 3!
    for dir in ["in", "out"] {
        let (rc, out, _) = run_rsym(
            &ws,
            &[
                "--format",
                "agent",
                "--cache-dir",
                &shards_s,
                "calls",
                dir,
                &fallback_method_pos,
            ],
        );
        assert_eq!(
            rc, 3,
            "calls {dir} on single-candidate Fallback must exit 3, got {rc}: {out}"
        );
        let v: Value = serde_json::from_str(out.trim()).unwrap();
        assert_eq!(v["resolution"], "unresolved");
        assert_eq!(v["confidence"], "fallback");
        assert!(
            v["incomplete"]
                .as_array()
                .unwrap()
                .iter()
                .any(|s| s == "receiver_type_unresolved"),
            "calls {dir} fallback must report receiver_type_unresolved: {v}"
        );
    }

    // 2. Single-candidate Fallback on unimported `UniqueOnlyType`: `impls` MUST exit 3!
    let (rc, out, _) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--cache-dir",
            &shards_s,
            "impls",
            &fallback_type_pos,
        ],
    );
    assert_eq!(
        rc, 3,
        "impls on single-candidate Fallback must exit 3, got {rc}: {out}"
    );
    let vi: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(vi["resolution"], "unresolved");
    assert_eq!(vi["confidence"], "fallback");

    // 3. Positive controls: Inferred `u.unique_method()` succeeds for `calls in` & `calls out` with confidence == "inferred",
    //    and Exact `UniqueOnlyType` succeeds for `impls` with confidence == "exact"!
    let (rc_in, out_in, _) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--cache-dir",
            &shards_s,
            "calls",
            "in",
            &inferred_method_pos,
        ],
    );
    assert_eq!(rc_in, 0, "inferred calls in failed: {out_in}");
    let vin: Value = serde_json::from_str(out_in.trim()).unwrap();
    assert_eq!(vin["resolution"], "unique");
    assert_eq!(vin["confidence"], "inferred");
    assert_eq!(vin["items"][0]["path"], "conf_ws::exact_caller");

    let (rc_out, out_out, _) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--cache-dir",
            &shards_s,
            "calls",
            "out",
            &inferred_method_pos,
        ],
    );
    assert_eq!(rc_out, 0, "inferred calls out failed: {out_out}");
    let vout: Value = serde_json::from_str(out_out.trim()).unwrap();
    assert_eq!(vout["resolution"], "unique");
    assert_eq!(vout["confidence"], "inferred");
    assert_eq!(vout["items"][0]["path"], "conf_ws::hidden::callee_leaf");

    let (rc_im, out_im, _) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--cache-dir",
            &shards_s,
            "impls",
            &exact_type_pos,
        ],
    );
    assert_eq!(rc_im, 0, "exact impls failed: {out_im}");
    let vim: Value = serde_json::from_str(out_im.trim()).unwrap();
    assert_eq!(vim["resolution"], "unique");
    assert_eq!(vim["confidence"], "exact");
    assert_eq!(vim["items"].as_array().unwrap().len(), 1);
}

#[test]
fn nested_fn_lexical_binding_unified_across_refs_calls_impls_def_and_hover() {
    let tmp = TempDir::new("nested-fn-unified");
    let ws = tmp.0.join("ws");
    let shards = tmp.0.join("shards");
    let shards_s = shards.to_string_lossy().into_owned();
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"nested_ws\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();

    let src = r#"fn target_a() {}
fn target_b() {}

fn outer() {
    fn inner() {
        target_a();
    }

    inner();
    crate::inner();
}

fn inner() {
    target_b();
}

fn sibling_scope() {
    {
        fn inner() {
            target_a();
        }
        inner();
    }
    inner();
}

fn closure_shadow() {
    let inner = || target_a();
    inner();
}

fn dup() {
    target_b();
}

fn ambiguous_nested() {
    #[cfg(unix)]
    fn dup() {
        target_a();
    }
    #[cfg(windows)]
    fn dup() {
        target_b();
    }
    dup();
}
"#;
    let lib_rs = ws.join("src/lib.rs");
    fs::write(&lib_rs, src).unwrap();

    let (code, _, err) = run_rsym(&ws, &["--cache-dir", &shards_s, "index", "--no-std"]);
    assert_eq!(code, 0, "index failed: {err}");

    let line_of = |needle: &str| -> usize {
        src.lines()
            .position(|l| l.contains(needle))
            .unwrap_or_else(|| panic!("line not found: {needle}"))
            + 1
    };
    let pos_at_line = |line_no: usize, token: &str| -> String {
        let col = src
            .lines()
            .nth(line_no - 1)
            .unwrap()
            .find(token)
            .unwrap_or_else(|| panic!("token `{token}` not found on line {line_no}"))
            + 1;
        format!("{}:{line_no}:{col}", lib_rs.display())
    };

    let nested_decl_line = line_of("    fn inner() {");
    let nested_call_line = src
        .lines()
        .enumerate()
        .find(|&(i, l)| i >= nested_decl_line && l.trim() == "inner();")
        .unwrap()
        .0
        + 1;
    let qualified_call_line = line_of("crate::inner();");
    let global_decl_line = src.lines().position(|l| l == "fn inner() {").unwrap() + 1;
    let outer_decl_line = line_of("fn outer() {");
    let sibling_outer_call_line = {
        let s_start = line_of("fn sibling_scope()");
        src.lines()
            .enumerate()
            .filter(|&(i, l)| i >= s_start && l.trim() == "inner();")
            .nth(1)
            .unwrap()
            .0
            + 1
    };
    let closure_call_line = {
        let c_start = line_of("fn closure_shadow()");
        src.lines()
            .enumerate()
            .find(|&(i, l)| i >= c_start && l.trim() == "inner();")
            .unwrap()
            .0
            + 1
    };
    let ambig_call_line = line_of("    dup();");

    let nested_call_pos = pos_at_line(nested_call_line, "inner");
    let qualified_call_pos = pos_at_line(qualified_call_line, "inner");
    let global_decl_pos = pos_at_line(global_decl_line, "inner");
    let outer_decl_pos = pos_at_line(outer_decl_line, "outer");
    let sibling_outer_call_pos = pos_at_line(sibling_outer_call_line, "inner");
    let closure_call_pos = pos_at_line(closure_call_line, "inner");
    let ambig_call_pos = pos_at_line(ambig_call_line, "dup");

    let run_agent = |args: &[&str]| -> (i32, Value) {
        let mut full = vec!["--format", "agent", "--cache-dir", &shards_s];
        full.extend_from_slice(args);
        let (rc, out, err) = run_rsym(&ws, &full);
        let v: Value = serde_json::from_str(out.trim())
            .unwrap_or_else(|e| panic!("invalid JSON for {args:?}: {e}\nout={out}\nerr={err}"));
        (rc, v)
    };

    // 1. All 5 query families on `outer`'s `inner()` call MUST bind to local nested `fn inner` (NOT global `fn inner`)!
    let (rc, v_refs) = run_agent(&["refs", &nested_call_pos]);
    assert_eq!(rc, 0, "refs failed: {v_refs}");
    assert_eq!(v_refs["resolution"], "unique");
    assert_eq!(v_refs["target"]["path"], "inner");
    assert_eq!(v_refs["target"]["line"], nested_decl_line);
    assert!(
        v_refs["target"].get("id").is_none(),
        "nested fn target must not emit synthetic handle id: {v_refs}"
    );

    let (rc, v_in) = run_agent(&["calls", "in", &nested_call_pos]);
    assert_eq!(rc, 0, "calls in failed: {v_in}");
    assert_eq!(v_in["resolution"], "unique");
    assert_eq!(v_in["confidence"], "exact");
    assert_eq!(v_in["target"]["path"], "inner");
    assert_eq!(v_in["target"]["line"], nested_decl_line);
    assert!(v_in["target"].get("id").is_none());
    let in_items = v_in["items"].as_array().unwrap();
    assert_eq!(in_items.len(), 1, "calls in items: {v_in}");
    assert_eq!(in_items[0]["path"], "nested_ws::outer");

    let (rc, v_out) = run_agent(&["calls", "out", &nested_call_pos]);
    assert_eq!(rc, 0, "calls out failed: {v_out}");
    assert_eq!(v_out["resolution"], "unique");
    assert_eq!(v_out["confidence"], "exact");
    assert_eq!(v_out["target"]["path"], "inner");
    assert_eq!(v_out["target"]["line"], nested_decl_line);
    assert!(v_out["target"].get("id").is_none());
    let out_items = v_out["items"].as_array().unwrap();
    assert_eq!(out_items.len(), 1, "calls out items: {v_out}");
    assert_eq!(out_items[0]["path"], "nested_ws::target_a");

    let (rc, v_impls) = run_agent(&["impls", &nested_call_pos]);
    assert_eq!(rc, 0, "impls failed: {v_impls}");
    assert_eq!(v_impls["resolution"], "unique");
    assert_eq!(v_impls["confidence"], "exact");
    assert_eq!(v_impls["target"]["path"], "inner");
    assert_eq!(v_impls["target"]["line"], nested_decl_line);
    assert!(v_impls["target"].get("id").is_none());
    assert!(v_impls["items"].as_array().unwrap().is_empty());

    let (rc, v_def) = run_agent(&["def", &nested_call_pos]);
    assert_eq!(rc, 0, "def failed: {v_def}");
    assert_eq!(v_def["target"]["path"], "inner");
    assert_eq!(v_def["target"]["line"], nested_decl_line);
    assert!(v_def["target"].get("id").is_none());

    // 2. `calls out` on `outer` must see BOTH nested `inner` (line 5, no bogus id) and global `nested_ws::inner` (line 13).
    let (rc, v_outer_out) = run_agent(&["calls", "out", &outer_decl_pos]);
    assert_eq!(rc, 0, "outer calls out failed: {v_outer_out}");
    let outer_callees = v_outer_out["items"].as_array().unwrap();
    assert!(
        outer_callees.iter().any(|c| c["path"] == "inner"
            && c["line"] == nested_decl_line
            && c.get("id").is_none()),
        "outer calls out must include local nested fn inner without synthetic id: {v_outer_out}"
    );
    assert!(
        outer_callees
            .iter()
            .any(|c| c["path"] == "nested_ws::inner" && c["line"] == global_decl_line),
        "outer calls out must also include qualified crate::inner(): {v_outer_out}"
    );

    // 3. Qualified `crate::inner()` inside `outer()` and unshadowed call after sibling block MUST bind to global `fn inner`.
    for pos in [
        &qualified_call_pos,
        &sibling_outer_call_pos,
        &global_decl_pos,
    ] {
        let (rc, v) = run_agent(&["calls", "out", pos]);
        assert_eq!(rc, 0, "global inner calls out failed for {pos}: {v}");
        assert_eq!(v["target"]["path"], "nested_ws::inner");
        assert_eq!(v["target"]["line"], global_decl_line);
        assert_eq!(v["items"][0]["path"], "nested_ws::target_b");
    }

    // 4. Local closure shadowing `inner()` MUST NOT bind to global `fn inner` (exit 3 unresolved).
    for cmd in [vec!["calls", "in"], vec!["calls", "out"], vec!["impls"]] {
        let mut args = cmd.clone();
        args.push(&closure_call_pos);
        let (rc, v) = run_agent(&args);
        assert_eq!(
            rc, 3,
            "closure-shadowed {cmd:?} must be unresolved (exit 3), never bind to global fn: {v}"
        );
        assert_eq!(v["resolution"], "unresolved");
    }

    // 5. Same-block duplicate nested `fn dup` MUST be `ambiguous` (exit 3), NEVER binding global `fn dup` as `unique`!
    for cmd in [
        vec!["refs"],
        vec!["calls", "in"],
        vec!["calls", "out"],
        vec!["impls"],
    ] {
        let mut args = cmd.clone();
        args.push(&ambig_call_pos);
        let (rc, v) = run_agent(&args);
        assert_eq!(
            rc, 3,
            "ambiguous nested fn {cmd:?} must exit 3, never mark global fn unique: {v}"
        );
        assert_eq!(v["resolution"], "ambiguous", "{cmd:?}: {v}");
    }
}

#[test]
fn impact_and_batch_e2e_and_compact_agent_schema() {
    let tmp = TempDir::new("impact-batch-compact");
    let ws = tmp.0.join("ws");
    let shards = tmp.0.join("shards");
    let shards_s = shards.to_string_lossy().into_owned();
    fs::create_dir_all(ws.join("core_a/src")).unwrap();
    fs::create_dir_all(ws.join("app_b/src")).unwrap();
    fs::create_dir_all(ws.join("app_b/tests")).unwrap();

    fs::write(
        ws.join("Cargo.toml"),
        "[workspace]\nmembers = [\"core_a\", \"app_b\"]\nresolver = \"2\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("core_a/Cargo.toml"),
        "[package]\nname = \"core_a\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("core_a/src/lib.rs"),
        r#"pub trait Speak {
    fn speak(&self) -> u32;
}

/// Compact doc for Widget.
pub struct Widget {
    pub val: u32,
}

impl Widget {
    pub fn make(val: u32) -> Self {
        Self { val }
    }
}

impl Speak for Widget {
    fn speak(&self) -> u32 {
        self.val
    }
}

pub fn leaf_compute(x: u32) -> u32 {
    x + 1
}

pub struct DupItem;
"#,
    )
    .unwrap();

    fs::write(
        ws.join("app_b/Cargo.toml"),
        "[package]\nname = \"app_b\"\nversion = \"0.1.0\"\nedition = \"2024\"\n[dependencies]\ncore_a = { path = \"../core_a\" }\n",
    )
    .unwrap();
    fs::write(
        ws.join("app_b/src/lib.rs"),
        r#"use core_a::{Speak, Widget, leaf_compute};

pub struct DupItem;

pub fn mid_layer(x: u32) -> u32 {
    let w = Widget::make(leaf_compute(x));
    w.speak()
}

pub fn top_layer(x: u32) -> u32 {
    mid_layer(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_direct_leaf() {
        assert_eq!(leaf_compute(1), 2);
    }

    #[test]
    fn test_transitive_mid() {
        assert_eq!(mid_layer(2), 3);
    }

    #[test]
    fn test_deep_top() {
        assert_eq!(top_layer(3), 4);
    }
}
"#,
    )
    .unwrap();
    fs::write(
        ws.join("app_b/tests/integ.rs"),
        r#"#[test]
fn integ_uses_mid() {
    assert_eq!(app_b::mid_layer(5), 6);
}
"#,
    )
    .unwrap();

    let (code, _, err) = run_rsym(&ws, &["index", "--no-std", "--cache-dir", &shards_s]);
    assert_eq!(code, 0, "index failed: {err}");

    let run_agent = |args: &[&str]| -> (i32, String, Value) {
        let mut full = vec!["--format", "agent", "--cache-dir", &shards_s];
        full.extend_from_slice(args);
        let (rc, out, err) = run_rsym(&ws, &full);
        assert_eq!(
            out.trim().lines().count(),
            1,
            "must be single-line JSON for {args:?}: out={out} err={err}"
        );
        let v: Value = serde_json::from_str(out.trim())
            .unwrap_or_else(|e| panic!("invalid JSON for {args:?}: {e}\nout={out}\nerr={err}"));
        (rc, out.trim().to_owned(), v)
    };

    // 1. Compact schema invariants across `impls`, `def`, `calls in`, `refs`:
    let (rc, _, vim_tr) = run_agent(&["impls", "--for-trait", "core_a::Speak"]);
    assert_eq!(rc, 0, "impls --for-trait failed: {vim_tr}");
    let tr_item = &vim_tr["items"][0];
    assert_eq!(tr_item["file"], "core_a/src/lib.rs");
    assert!(tr_item["line"].as_u64().is_some());
    assert_eq!(tr_item["for"], "Widget");
    assert!(
        tr_item.get("sig").is_none(),
        "compact impls omits dup sig: {vim_tr}"
    );
    assert!(
        tr_item.get("inherent").is_none(),
        "compact trait impl omits inherent:false: {vim_tr}"
    );
    assert!(
        vim_tr["target"].get("sig").is_none(),
        "compact echo target omits verbose sig: {vim_tr}"
    );

    let (rc, _, vim_ty) = run_agent(&["impls", "--for-type", "core_a::Widget"]);
    assert_eq!(rc, 0, "impls --for-type failed: {vim_ty}");
    let ty_items = vim_ty["items"].as_array().unwrap();
    assert_eq!(
        ty_items.len(),
        2,
        "expected 1 inherent + 1 trait impl: {vim_ty}"
    );
    assert!(ty_items.iter().any(|i| i["inherent"] == true));
    assert!(ty_items.iter().any(|i| i["trait"] == "Speak"));

    let (rc, _, vdef_m) = run_agent(&["def", "core_a::Widget::make"]);
    assert_eq!(rc, 0, "def method failed: {vdef_m}");
    assert!(
        vdef_m["target"].get("vis").is_none(),
        "pub already shown in sig, vis omitted: {vdef_m}"
    );
    assert!(
        vdef_m["target"].get("col").is_none(),
        "compact def omits redundant col: {vdef_m}"
    );

    let (rc, _, vcalls) = run_agent(&["calls", "in", "core_a::leaf_compute"]);
    assert_eq!(rc, 0, "calls in failed: {vcalls}");
    let first_caller = &vcalls["items"][0];
    assert!(
        first_caller.get("kind").is_none(),
        "default fn kind omitted on calls in: {vcalls}"
    );
    assert!(
        first_caller.get("file").is_none(),
        "duplicate file already in sites[0][0] omitted on calls in: {vcalls}"
    );

    // 2. `rsym impact` depth=1 vs depth=2 vs depth=3 on `leaf_compute`:
    let (rc, _, vimp1) = run_agent(&["impact", "core_a::leaf_compute", "--depth", "1"]);
    assert_eq!(rc, 0, "impact depth 1 failed: {vimp1}");
    assert_eq!(vimp1["v"], 1);
    assert_eq!(vimp1["fresh"], true);
    assert_eq!(vimp1["resolution"], "unique");
    assert_eq!(vimp1["confidence"], "exact");
    assert_eq!(vimp1["depth"], 1);
    assert_eq!(vimp1["truncated"], false);
    assert!(vimp1["incomplete"].is_array());
    assert!(
        vimp1.get("transitive_callers").is_none(),
        "depth 1 should have no transitive_callers: {vimp1}"
    );
    let direct_paths: Vec<&str> = vimp1["direct_callers"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|c| c["path"].as_str())
        .collect();
    assert!(
        direct_paths.iter().any(|p| p.ends_with("mid_layer")),
        "expected mid_layer direct caller: {vimp1}"
    );
    let ref_files: Vec<&str> = vimp1["refs_files"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|f| f[0].as_str())
        .collect();
    assert!(
        ref_files.contains(&"app_b/src/lib.rs"),
        "expected app_b/src/lib.rs in refs_files: {vimp1}"
    );
    let tests_d1: Vec<&str> = vimp1["impacted_tests"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|t| t["name"].as_str())
        .collect();
    assert!(
        tests_d1.iter().any(|n| n.ends_with("test_direct_leaf")),
        "expected test_direct_leaf at depth 1: {vimp1}"
    );
    assert!(
        !tests_d1.iter().any(|n| n.ends_with("test_transitive_mid")),
        "depth 1 must not reach hop-2 test_transitive_mid: {vimp1}"
    );

    // Default depth=2 reaches `top_layer`, `test_transitive_mid`, AND integration test `integ_uses_mid`!
    let (rc, _, vimp2) = run_agent(&["impact", "core_a::leaf_compute"]);
    assert_eq!(rc, 0, "impact default depth 2 failed: {vimp2}");
    assert_eq!(vimp2["depth"], 2);
    let trans_paths: Vec<&str> = vimp2["transitive_callers"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|c| c["path"].as_str())
        .collect();
    assert!(
        trans_paths.iter().any(|p| p.ends_with("top_layer")),
        "expected hop-2 top_layer caller: {vimp2}"
    );
    let tests_d2: Vec<&str> = vimp2["impacted_tests"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|t| t["name"].as_str())
        .collect();
    assert!(
        tests_d2.iter().any(|n| n.ends_with("test_direct_leaf")),
        "expected test_direct_leaf at depth 2: {vimp2}"
    );
    assert!(
        tests_d2.iter().any(|n| n.ends_with("test_transitive_mid")),
        "expected test_transitive_mid at depth 2: {vimp2}"
    );
    assert!(
        tests_d2.iter().any(|n| n.ends_with("integ_uses_mid")),
        "expected integration test integ_uses_mid at depth 2: {vimp2}"
    );

    // Depth=3 reaches hop-3 `test_deep_top`!
    let (rc, _, vimp3) = run_agent(&["impact", "core_a::leaf_compute", "--depth", "3"]);
    assert_eq!(rc, 0, "impact depth 3 failed: {vimp3}");
    let tests_d3: Vec<&str> = vimp3["impacted_tests"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|t| t["name"].as_str())
        .collect();
    assert!(
        tests_d3.iter().any(|n| n.ends_with("test_deep_top")),
        "expected hop-3 test_deep_top at depth 3: {vimp3}"
    );

    // Struct target (`Widget`) discovers referencing files AND transitive tests through `mid_layer`!
    let (rc, _, vimp_struct) = run_agent(&["impact", "core_a::Widget", "--depth", "2"]);
    assert_eq!(rc, 0, "impact on struct failed: {vimp_struct}");
    let struct_tests: Vec<&str> = vimp_struct["impacted_tests"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|t| t["name"].as_str())
        .collect();
    assert!(
        struct_tests
            .iter()
            .any(|n| n.ends_with("test_transitive_mid")),
        "impact on struct Widget must reach test_transitive_mid via mid_layer: {vimp_struct}"
    );

    // `impact` addressing error modes & strict `--max-bytes` caps!
    let (rc_amb, _, v_amb) = run_agent(&["impact", "DupItem"]);
    assert_eq!(rc_amb, 3, "ambiguous impact must exit 3: {v_amb}");
    assert_eq!(v_amb["resolution"], "ambiguous");

    let (rc_stale, _, v_stale) = run_agent(&["impact", "@00000000.0.0"]);
    assert_eq!(rc_stale, 4, "stale handle impact must exit 4: {v_stale}");
    assert_eq!(v_stale["fresh"], false);

    for budget in [220usize, 48, 24] {
        let bs = budget.to_string();
        let (rc, raw, v) = run_agent(&["--max-bytes", &bs, "impact", "core_a::leaf_compute"]);
        assert_eq!(rc, 0, "impact --max-bytes {budget} failed: {raw}");
        assert!(
            raw.len() <= budget,
            "impact exceeded --max-bytes {budget} ({} bytes): {raw}",
            raw.len()
        );
        assert_eq!(v["truncated"], true);
    }

    // Human text & `--json` modes on `impact`!
    let (rc_txt, out_txt, err_txt) = run_rsym(
        &ws,
        &["--cache-dir", &shards_s, "impact", "core_a::leaf_compute"],
    );
    assert_eq!(rc_txt, 0, "text impact failed: {err_txt}");
    assert!(out_txt.contains("Direct callers") && out_txt.contains("Impacted tests"));

    let (rc_js, out_js, err_js) = run_rsym(
        &ws,
        &[
            "--json",
            "--cache-dir",
            &shards_s,
            "impact",
            "core_a::leaf_compute",
        ],
    );
    assert_eq!(rc_js, 0, "json impact failed: {err_js}");
    let vjs: Value = serde_json::from_str(&out_js).expect("valid pretty JSON for impact");
    assert!(vjs["data"]["impacted_tests"].is_array());

    // 3. `rsym batch` — single process, single world open, mixed JSONL + CLI lines + error recovery!
    let leaf_handle = vimp1["target"]["id"].as_str().expect("handle").to_owned();
    let batch_input = format!(
        concat!(
            "{{\"id\":\"q1\",\"cmd\":\"symbols\",\"query\":\"Widget\",\"workspace_only\":true}}\n",
            "{{\"id\":\"q2\",\"cmd\":\"def\",\"target\":\"core_a::Widget\",\"docs\":true}}\n",
            "{{\"id\":\"q3\",\"cmd\":\"refs\",\"target\":\"{handle}\",\"kind\":\"call\"}}\n",
            "{{\"id\":\"q4\",\"cmd\":\"impls\",\"target\":\"core_a::Speak\",\"for_trait\":true}}\n",
            "calls in core_a::leaf_compute --limit 5\n",
            "[\"outline\",\"core_a/src/lib.rs\",\"--pub-only\"]\n",
            "{{\"id\":\"q7\",\"cmd\":\"impact\",\"target\":\"core_a::leaf_compute\",\"depth\":2}}\n",
            "{{\"id\":\"q8\",\"cmd\":\"def\",\"target\":\"DupItem\"}}\n",
            "{{bad json line\n",
            "{{\"id\":\"q10\",\"cmd\":\"impact\",\"target\":\"core_a::leaf_compute\",\"max_bytes\":48}}\n",
            "\n",
            "{{\"id\":\"q11\",\"cmd\":\"calls\",\"dir\":\"out\",\"target\":\"app_b::mid_layer\"}}\n"
        ),
        handle = leaf_handle
    );

    let mut child = Command::new(rsym_bin())
        .current_dir(&ws)
        .args(["--cache-dir", &shards_s, "batch"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn rsym batch");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(batch_input.as_bytes())
        .unwrap();
    let out = child.wait_with_output().expect("wait rsym batch");
    assert_eq!(
        out.status.code(),
        Some(0),
        "batch failed: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout_s = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<&str> = stdout_s.lines().collect();
    assert_eq!(
        lines.len(),
        11,
        "expected exactly 11 response lines (blank line skipped): {stdout_s}"
    );
    let parsed: Vec<Value> = lines
        .iter()
        .enumerate()
        .map(|(idx, l)| {
            serde_json::from_str(l)
                .unwrap_or_else(|e| panic!("batch line {idx} invalid JSON: {e}\nline={l}"))
        })
        .collect();

    assert_eq!(parsed[0]["id"], "q1");
    assert_eq!(parsed[0]["items"][0]["name"], "Widget");

    assert_eq!(parsed[1]["id"], "q2");
    assert!(
        parsed[1]["target"]["docs"]
            .as_str()
            .unwrap_or("")
            .contains("Compact doc for Widget")
    );

    assert_eq!(parsed[2]["id"], "q3");
    assert_eq!(parsed[2]["resolution"], "unique");
    assert!(!parsed[2]["files"].as_array().unwrap().is_empty());

    assert_eq!(parsed[3]["id"], "q4");
    assert_eq!(parsed[3]["items"][0]["for"], "Widget");

    assert_eq!(parsed[4]["direction"], "in");
    assert!(!parsed[4]["items"].as_array().unwrap().is_empty());

    assert_eq!(parsed[5]["target"], "core_a/src/lib.rs");
    assert!(!parsed[5]["items"].as_array().unwrap().is_empty());

    assert_eq!(parsed[6]["id"], "q7");
    assert!(
        parsed[6]["impacted_tests"]
            .as_array()
            .unwrap()
            .iter()
            .any(|t| t["name"]
                .as_str()
                .is_some_and(|n| n.ends_with("test_transitive_mid")))
    );

    assert_eq!(parsed[7]["id"], "q8");
    assert_eq!(parsed[7]["resolution"], "ambiguous");

    // Malformed line produces valid error JSON without killing the stream!
    assert_eq!(parsed[8]["v"], 1);
    assert_eq!(parsed[8]["exit_code"], 2);
    assert!(parsed[8]["error"].as_str().is_some());

    // Per-line `max_bytes: 48` strictly enforced!
    assert!(
        lines[9].len() <= 48,
        "batch per-line max_bytes=48 exceeded ({}B): {}",
        lines[9].len(),
        lines[9]
    );
    assert_eq!(parsed[9]["truncated"], true);

    // Subsequent line after error & truncation still executes cleanly!
    assert_eq!(parsed[10]["id"], "q11");
    assert_eq!(parsed[10]["direction"], "out");
    assert!(parsed[10]["items"].as_array().unwrap().iter().any(|i| {
        i["path"]
            .as_str()
            .is_some_and(|p| p.ends_with("leaf_compute"))
    }));
}

#[test]
fn impact_ref_sites_completeness_and_batch_op_alias_e2e() {
    let tmp = TempDir::new("w3-payload-ux");
    let ws = tmp.0.join("ws");
    let foreign_cwd = tmp.0.join("outside");
    let shards = tmp.0.join("shards");
    let shards_s = shards.to_string_lossy().into_owned();
    fs::create_dir_all(ws.join("core_a/src")).unwrap();
    fs::create_dir_all(ws.join("app_b/src")).unwrap();
    fs::create_dir_all(&foreign_cwd).unwrap();

    fs::write(
        ws.join("Cargo.toml"),
        "[workspace]\nmembers = [\"core_a\", \"app_b\"]\nresolver = \"2\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("core_a/Cargo.toml"),
        "[package]\nname = \"core_a\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("core_a/src/lib.rs"),
        r#"pub trait Speak {
    fn speak(&self) -> u32;
}

/// Widget doc for op alias def test.
pub struct Widget(pub u32);

impl Speak for Widget {
    fn speak(&self) -> u32 {
        self.0
    }
}

pub fn hot_leaf(x: u32) -> u32 {
    x + 1
}

pub fn local_caller(x: u32) -> u32 {
    hot_leaf(x) + hot_leaf(x + 1)
}
"#,
    )
    .unwrap();

    fs::write(
        ws.join("app_b/Cargo.toml"),
        "[package]\nname = \"app_b\"\nversion = \"0.1.0\"\nedition = \"2024\"\n[dependencies]\ncore_a = { path = \"../core_a\" }\n",
    )
    .unwrap();

    // Create a file with many distinct call lines so budget truncation on `ref_sites` is exercised
    // deterministically alongside an 8192-byte budget payload.
    let mut app_src = String::from(
        "use core_a::{Speak, Widget, hot_leaf};\n\npub fn caller_many(x: u32) -> u32 {\n    let mut acc = 0;\n",
    );
    for i in 0..40 {
        app_src.push_str(&format!("    acc += hot_leaf(x + {i});\n"));
    }
    app_src.push_str("    acc + Widget(x).speak()\n}\n\n#[cfg(test)]\nmod tests {\n    use super::*;\n    #[test]\n    fn test_hot_leaf() {\n        assert!(caller_many(1) > 0);\n    }\n}\n");
    fs::write(ws.join("app_b/src/lib.rs"), &app_src).unwrap();

    let (code, _, err) = run_rsym(&ws, &["index", "--no-std", "--cache-dir", &shards_s]);
    assert_eq!(code, 0, "index failed: {err}");

    // 1. Full 1-shot `impact` (8192-byte budget) emits deterministically sorted,
    //    deduped grouped `ref_sites` + `complete: true`!
    let (rc, out_full, err) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--max-bytes",
            "8192",
            "--cache-dir",
            &shards_s,
            "impact",
            "core_a::hot_leaf",
        ],
    );
    assert_eq!(rc, 0, "impact failed: out={out_full} err={err}");
    let full_trimmed = out_full.trim();
    assert_eq!(full_trimmed.lines().count(), 1);
    let vfull: Value = serde_json::from_str(full_trimmed).expect("valid JSON");
    assert_eq!(vfull["complete"], true);
    assert_eq!(vfull["truncated"], false);
    assert!(vfull["incomplete"].as_array().unwrap().is_empty());

    let ref_sites = vfull["ref_sites"]
        .as_array()
        .expect("impact must emit ref_sites array");
    let site_files: Vec<&str> = ref_sites
        .iter()
        .map(|entry| entry[0].as_str().expect("file string"))
        .collect();
    assert_eq!(
        site_files,
        vec!["app_b/src/lib.rs", "core_a/src/lib.rs"],
        "ref_sites must be sorted deterministically by workspace-relative file: {vfull}"
    );
    let app_lines: Vec<u64> = ref_sites[0][1]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| n.as_u64().unwrap())
        .collect();
    // 1 import on line 1 + 40 call lines (5..=44) = 41 strictly ascending deduped lines.
    assert_eq!(
        app_lines.len(),
        41,
        "expected 41 unique lines in app_b: {app_lines:?}"
    );
    assert!(
        app_lines.windows(2).all(|w| w[0] < w[1]),
        "lines must be strictly sorted & deduped"
    );
    assert_eq!(app_lines[0], 1);
    assert_eq!(app_lines[1], 5);
    assert_eq!(*app_lines.last().unwrap(), 44);

    // `core_a/src/lib.rs` line 19 calls `hot_leaf(x) + hot_leaf(x + 1)` twice on the SAME line ->
    // `refs_files` counts 2 hits while `ref_sites` deduplicates to `[19]`!
    let core_lines: Vec<u64> = ref_sites[1][1]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| n.as_u64().unwrap())
        .collect();
    assert_eq!(
        core_lines,
        vec![19],
        "same-line duplicate calls must be deduped in ref_sites: {vfull}"
    );
    assert_eq!(vfull["refs_files"][1][1], 2);

    // 2. Tight `--max-bytes` trims `ref_sites` cleanly, keeps valid single-line JSON, and flips
    //    `truncated: true` + `complete: false`!
    let tight_budget = full_trimmed.len() - 80;
    let tight_s = tight_budget.to_string();
    let (rc_t, out_t, _) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--max-bytes",
            &tight_s,
            "--cache-dir",
            &shards_s,
            "impact",
            "core_a::hot_leaf",
        ],
    );
    assert_eq!(rc_t, 0, "tight impact failed: {out_t}");
    let tight_trimmed = out_t.trim();
    assert!(
        tight_trimmed.len() <= tight_budget,
        "impact exceeded --max-bytes {tight_budget} ({}B): {tight_trimmed}",
        tight_trimmed.len()
    );
    let vt: Value = serde_json::from_str(tight_trimmed).expect("valid JSON");
    assert_eq!(vt["truncated"], true);
    assert_eq!(vt["complete"], false);
    assert!(
        !vt["direct_callers"].as_array().unwrap().is_empty(),
        "callers preserved while ref_sites trimmed: {vt}"
    );
    assert!(
        !vt["impacted_tests"].as_array().unwrap().is_empty(),
        "tests preserved while ref_sites trimmed: {vt}"
    );
    let kept_sites: usize = vt["ref_sites"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e[1].as_array().unwrap().len())
        .sum();
    assert!(
        kept_sites > 0 && kept_sites < 42,
        "expected partial ref_sites prefix under tight budget, got {kept_sites}: {vt}"
    );

    // 3. `refs` exposes `complete: true` when full and `complete: false` when truncated!
    let (rc_r1, out_r1, _) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--max-bytes",
            "8192",
            "--cache-dir",
            &shards_s,
            "refs",
            "--limit",
            "100",
            "core_a::hot_leaf",
        ],
    );
    assert_eq!(rc_r1, 0, "full refs failed: {out_r1}");
    let vr1: Value = serde_json::from_str(out_r1.trim()).unwrap();
    assert_eq!(vr1["complete"], true);
    assert_eq!(vr1["truncated"], false);

    let (rc_r2, out_r2, _) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--cache-dir",
            &shards_s,
            "refs",
            "--limit",
            "1",
            "core_a::hot_leaf",
        ],
    );
    assert_eq!(rc_r2, 0, "limited refs failed: {out_r2}");
    let vr2: Value = serde_json::from_str(out_r2.trim()).unwrap();
    assert_eq!(vr2["truncated"], true);
    assert_eq!(vr2["complete"], false);

    // 4. `rsym batch` accepts `"op"` alias (plus `depth`, `docs`, `kind`, `for_trait`, `for_type`,
    //    `blanket`, `all_crates`, `pub_only`, `limit`, `callers`) AND resolves workspace-relative
    //    paths cleanly even from a foreign CWD!
    let world_s = rsym_index::default_world_path(&ws)
        .to_string_lossy()
        .into_owned();
    let batch_input = concat!(
        "{\"id\":\"b1\",\"op\":\"impact\",\"target\":\"core_a::hot_leaf\",\"depth\":2,\"limit\":20}\n",
        "{\"id\":\"b2\",\"op\":\"def\",\"target\":\"core_a::Widget\",\"docs\":true}\n",
        "{\"id\":\"b3\",\"op\":\"refs\",\"target\":\"core_a::hot_leaf\",\"kind\":\"call\",\"limit\":5}\n",
        "{\"id\":\"b4\",\"op\":\"impls\",\"target\":\"core_a::Speak\",\"for_trait\":true,\"blanket\":false,\"all_crates\":false,\"limit\":10}\n",
        "{\"id\":\"b5\",\"op\":\"impls\",\"target\":\"core_a::Widget\",\"for_type\":true,\"limit\":10}\n",
        "{\"id\":\"b6\",\"op\":\"outline\",\"target\":\"core_a/src/lib.rs\",\"pub_only\":true}\n",
        "{\"id\":\"b7\",\"op\":\"callers\",\"target\":\"core_a::hot_leaf\",\"limit\":10}\n",
        "{\"id\":\"b8\",\"op\":\"def\",\"target\":\"core_a/src/lib.rs:14:8\"}\n",
    );

    let mut child = Command::new(rsym_bin())
        .current_dir(&foreign_cwd)
        .args([
            "--world",
            &world_s,
            "--cache-dir",
            &shards_s,
            "--max-bytes",
            "8192",
            "batch",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn rsym batch from foreign cwd");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(batch_input.as_bytes())
        .unwrap();
    let out_b = child.wait_with_output().expect("wait batch");
    assert_eq!(
        out_b.status.code(),
        Some(0),
        "batch op-alias failed: stderr={}",
        String::from_utf8_lossy(&out_b.stderr)
    );
    let b_lines: Vec<&str> = std::str::from_utf8(&out_b.stdout)
        .unwrap()
        .lines()
        .collect();
    assert_eq!(b_lines.len(), 8, "expected 8 batch responses: {b_lines:?}");
    let bp: Vec<Value> = b_lines
        .iter()
        .map(|l| serde_json::from_str(l).expect("valid batch JSON"))
        .collect();

    assert_eq!(bp[0]["id"], "b1");
    assert_eq!(bp[0]["complete"], true);
    assert_eq!(bp[0]["ref_sites"].as_array().unwrap().len(), 2);

    assert_eq!(bp[1]["id"], "b2");
    assert!(
        bp[1]["target"]["docs"]
            .as_str()
            .unwrap_or("")
            .contains("Widget doc for op alias")
    );

    assert_eq!(bp[2]["id"], "b3");
    assert_eq!(bp[2]["truncated"], true);
    assert_eq!(bp[2]["complete"], false);

    assert_eq!(bp[3]["id"], "b4");
    assert_eq!(bp[3]["items"][0]["for"], "Widget");

    assert_eq!(bp[4]["id"], "b5");
    assert_eq!(bp[4]["items"][0]["trait"], "Speak");

    assert_eq!(bp[5]["id"], "b6");
    assert_eq!(bp[5]["target"], "core_a/src/lib.rs");
    assert!(!bp[5]["items"].as_array().unwrap().is_empty());

    assert_eq!(bp[6]["id"], "b7");
    assert_eq!(bp[6]["direction"], "in");
    assert!(!bp[6]["items"].as_array().unwrap().is_empty());

    assert_eq!(bp[7]["id"], "b8");
    assert_eq!(bp[7]["target"]["path"], "core_a::hot_leaf");
}

#[test]
fn rsym_index_is_incremental_by_default_and_supports_force_rebuild() {
    let tmp = TempDir::new("index-incremental");
    let dir = &tmp.0;
    let ws = dir.join("ws");
    let shards = dir.join("shards");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"inc_demo\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("src/lib.rs"),
        "pub fn alpha(x: u32) -> u32 {\n    x + 1\n}\n",
    )
    .unwrap();

    let shards_s = shards.to_string_lossy().to_string();

    // 1. Initial index builds world.ridx cleanly.
    let (code, out1, err1) = run_rsym(
        &ws,
        &["--json", "index", "--no-std", "--cache-dir", &shards_s],
    );
    assert_eq!(code, 0, "initial index failed: {err1}");
    let j1: Value = serde_json::from_str(&out1).expect("valid index json");
    assert_eq!(j1["data"]["ws_crates"], 1);
    assert_eq!(j1["data"]["cas_misses"], 1);

    // 2. Second `rsym index` without edits takes the fast fresh path (0 cas_misses, all cas_hits).
    let (code, out2, err2) = run_rsym(
        &ws,
        &["--json", "index", "--no-std", "--cache-dir", &shards_s],
    );
    assert_eq!(code, 0, "repeat index failed: {err2}");
    let j2: Value = serde_json::from_str(&out2).expect("valid repeat index json");
    assert_eq!(j2["data"]["ws_crates"], 1);
    assert_eq!(j2["data"]["cas_misses"], 0);
    assert!(j2["data"]["cas_hits"].as_u64().unwrap_or(0) >= 1);

    // 3. Editing a `.rs` file triggers fast incremental refresh and indexes the new symbol.
    std::thread::sleep(std::time::Duration::from_millis(20));
    fs::write(
        ws.join("src/lib.rs"),
        "pub fn alpha(x: u32) -> u32 {\n    x + 1\n}\npub fn beta_added() -> u32 {\n    42\n}\n",
    )
    .unwrap();
    let (code, out3, err3) = run_rsym(
        &ws,
        &["--json", "index", "--no-std", "--cache-dir", &shards_s],
    );
    assert_eq!(code, 0, "incremental index failed: {err3}");
    let j3: Value = serde_json::from_str(&out3).expect("valid incremental index json");
    assert_eq!(j3["data"]["cas_misses"], 1);
    let (rc_def, out_def, _) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--fresh",
            "allow",
            "def",
            "inc_demo::beta_added",
        ],
    );
    assert_eq!(
        rc_def, 0,
        "new symbol missing after incremental index: {out_def}"
    );

    // 4. `--force` forces a full rebuild even when already fresh.
    let (code, out4, err4) = run_rsym(
        &ws,
        &[
            "--json",
            "index",
            "--force",
            "--no-std",
            "--cache-dir",
            &shards_s,
        ],
    );
    assert_eq!(code, 0, "force index failed: {err4}");
    let j4: Value = serde_json::from_str(&out4).expect("valid force index json");
    assert_eq!(j4["data"]["ws_crates"], 1);
    assert_eq!(
        j4["data"]["cas_misses"], 1,
        "`--force` must force full workspace rebuild even when fresh"
    );
}

#[test]
fn multicall_rsym_lsp_dispatch_and_mcp_removed() {
    let tmp = TempDir::new("multicall-lsp");
    let dir = &tmp.0;

    // 1. `rsym mcp` must no longer exist.
    let (code_mcp, _, _) = run_rsym(dir, &["mcp", "--help"]);
    assert_ne!(code_mcp, 0, "`rsym mcp` should be removed");

    // 1b. `rsym lsp --version` must succeed (used by Windows `rsym-lsp.exe` trampoline & CI smoke test).
    let (code_lsp_ver, out_lsp_ver, err_lsp_ver) = run_rsym(dir, &["lsp", "--version"]);
    assert_eq!(
        code_lsp_ver, 0,
        "`rsym lsp --version` failed: stderr={err_lsp_ver}"
    );
    assert!(
        out_lsp_ver.contains(env!("CARGO_PKG_VERSION")),
        "expected version in `rsym lsp --version`, got: {out_lsp_ver}"
    );

    // 2. Trampoline `rsym-lsp` binary works for `--version` and `--help`.
    let lsp_bin = env!("CARGO_BIN_EXE_rsym-lsp");
    let out_tramp = Command::new(lsp_bin)
        .arg("--version")
        .output()
        .expect("run rsym-lsp trampoline");
    assert!(
        out_tramp.status.success(),
        "rsym-lsp --version failed: {}",
        String::from_utf8_lossy(&out_tramp.stderr)
    );
    let ver_str = String::from_utf8_lossy(&out_tramp.stdout);
    assert!(
        ver_str.contains("rsym-lsp"),
        "expected rsym-lsp version banner, got: {ver_str}"
    );

    // 3. Direct OS symlink `rsym-lsp -> rsym` dispatches into LSP mode via argv[0].
    #[cfg(unix)]
    {
        let link_path = dir.join("rsym-lsp");
        std::os::unix::fs::symlink(rsym_bin(), &link_path).expect("create symlink");
        let out_sym = Command::new(&link_path)
            .arg("--help")
            .output()
            .expect("run symlinked rsym-lsp");
        assert!(
            out_sym.status.success(),
            "symlinked rsym-lsp --help failed: {}",
            String::from_utf8_lossy(&out_sym.stderr)
        );
        let help_str = String::from_utf8_lossy(&out_sym.stdout);
        assert!(
            help_str.contains("rsym Rust Navigation LSP server")
                && help_str.contains("--diagnostics")
                && help_str.contains("--features"),
            "symlinked rsym-lsp did not dispatch to LSP CLI: {help_str}"
        );
    }
}

#[test]
fn rust_project_json_and_rsym_toml_and_cfg_inactive_hint_e2e() {
    // 1. Non-Cargo `rust-project.json` workspace: index + cross-crate def + refs!
    let tmp_rp = TempDir::new("rust-project-json");
    let rp_ws = tmp_rp.0.join("ws");
    let rp_shards = tmp_rp.0.join("shards");
    fs::create_dir_all(rp_ws.join("core_m/src")).unwrap();
    fs::create_dir_all(rp_ws.join("app_m/src")).unwrap();
    fs::write(
        rp_ws.join("core_m/src/lib.rs"),
        "#[cfg(feature = \"turbo\")]\npub fn turbo_compute(v: u32) -> u32 { v * 2 }\n",
    )
    .unwrap();
    fs::write(
        rp_ws.join("app_m/src/main.rs"),
        "fn main() {\n    let _ = core_m::turbo_compute(21);\n}\n",
    )
    .unwrap();
    fs::write(
        rp_ws.join("rust-project.json"),
        r#"{
          "crates": [
            {
              "display_name": "core_m",
              "root_module": "core_m/src/lib.rs",
              "edition": "2024",
              "cfg": ["feature=\"turbo\""],
              "deps": [],
              "is_workspace_member": true
            },
            {
              "display_name": "app_m",
              "root_module": "app_m/src/main.rs",
              "edition": "2024",
              "deps": [{ "crate": 0, "name": "core_m" }],
              "is_workspace_member": true
            }
          ]
        }"#,
    )
    .unwrap();

    let rp_shards_s = rp_shards.to_string_lossy().to_string();
    let (code, _, err) = run_rsym(&rp_ws, &["index", "--no-std", "--cache-dir", &rp_shards_s]);
    assert_eq!(code, 0, "rust-project.json index failed: {err}");

    let (rc_def, out_def, _) = run_rsym(
        &rp_ws,
        &[
            "--format",
            "agent",
            "--fresh",
            "allow",
            "def",
            "app_m/src/main.rs:2:21",
        ],
    );
    assert_eq!(rc_def, 0, "rust-project.json def failed: {out_def}");
    let j_def: Value = serde_json::from_str(&out_def).expect("valid def json");
    assert_eq!(j_def["target"]["path"], "core_m::turbo_compute");

    let (rc_refs, out_refs, _) = run_rsym(
        &rp_ws,
        &[
            "--format",
            "agent",
            "--fresh",
            "allow",
            "refs",
            "core_m::turbo_compute",
        ],
    );
    assert_eq!(rc_refs, 0, "rust-project.json refs failed: {out_refs}");
    assert!(
        out_refs.contains("app_m/src/main.rs"),
        "expected cross-crate ref in app_m/src/main.rs, got: {out_refs}"
    );

    // 2. `default = []` crate emits cfg-inactive hint, and `.rsym.toml` (`features = "auto"`) activates it!
    let tmp_cfg = TempDir::new("rsym-toml-cfg");
    let cfg_ws = tmp_cfg.0.join("ws");
    let cfg_shards = tmp_cfg.0.join("shards");
    fs::create_dir_all(cfg_ws.join("src")).unwrap();
    fs::write(
        cfg_ws.join("Cargo.toml"),
        "[package]\nname = \"opt_ws\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n\
         [features]\ndefault = []\nfull = []\n",
    )
    .unwrap();
    fs::write(
        cfg_ws.join("src/lib.rs"),
        "#[cfg(feature = \"full\")] mod a;\n\
         #[cfg(feature = \"full\")] mod b;\n\
         #[cfg(feature = \"full\")] mod c;\n\
         pub fn always_on() -> u32 { 1 }\n",
    )
    .unwrap();
    fs::write(cfg_ws.join("src/a.rs"), "pub fn fa() -> u32 { 1 }\n").unwrap();
    fs::write(cfg_ws.join("src/b.rs"), "pub fn fb() -> u32 { 2 }\n").unwrap();
    fs::write(cfg_ws.join("src/c.rs"), "pub fn fc() -> u32 { 3 }\n").unwrap();

    let cfg_shards_s = cfg_shards.to_string_lossy().to_string();
    let (code, _, err_default) = run_rsym(
        &cfg_ws,
        &["index", "--no-std", "--cache-dir", &cfg_shards_s],
    );
    assert_eq!(code, 0, "default index failed: {err_default}");
    assert!(
        err_default.contains("workspace files are inactive under current Cargo features"),
        "expected cfg-inactive hint on stderr, got: {err_default}"
    );

    // Add `.rsym.toml` with `features = "auto"` -> re-index activates `full` and clears hint!
    fs::write(cfg_ws.join(".rsym.toml"), "[cargo]\nfeatures = \"auto\"\n").unwrap();
    let (code, _, err_auto) = run_rsym(
        &cfg_ws,
        &["index", "--no-std", "--cache-dir", &cfg_shards_s],
    );
    assert_eq!(code, 0, ".rsym.toml auto index failed: {err_auto}");
    assert!(
        !err_auto.contains("workspace files are inactive"),
        "hint should disappear once .rsym.toml enables features: {err_auto}"
    );
    let (rc_fa, out_fa, _) = run_rsym(
        &cfg_ws,
        &[
            "--format",
            "agent",
            "--fresh",
            "allow",
            "def",
            "opt_ws::a::fa",
        ],
    );
    assert_eq!(
        rc_fa, 0,
        "feature-gated symbol must resolve via .rsym.toml: {out_fa}"
    );
}

#[test]
fn custom_world_auto_refresh_from_foreign_cwd_never_overwrites_with_cwd_workspace() {
    let tmp = TempDir::new("custom-world-foreign-cwd");
    let ws_a = tmp.0.join("ws_a");
    let ws_b = tmp.0.join("ws_b");
    let custom_dir = tmp.0.join("custom_worlds").join("alpha");
    let shards = tmp.0.join("shards");
    fs::create_dir_all(ws_a.join("src")).unwrap();
    fs::create_dir_all(ws_b.join("src")).unwrap();
    fs::create_dir_all(&custom_dir).unwrap();

    fs::write(
        ws_a.join("Cargo.toml"),
        "[package]\nname = \"alpha_pkg\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    fs::write(ws_a.join("src/lib.rs"), "pub fn alpha_one() -> u32 { 1 }\n").unwrap();

    fs::write(
        ws_b.join("Cargo.toml"),
        "[package]\nname = \"beta_pkg\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    fs::write(ws_b.join("src/lib.rs"), "pub fn beta_only() -> u32 { 2 }\n").unwrap();

    let world_a = custom_dir.join("world.ridx");
    let world_a_s = world_a.to_string_lossy().to_string();
    let shards_s = shards.to_string_lossy().to_string();
    let manifest_a_s = ws_a.join("Cargo.toml").to_string_lossy().to_string();

    // Index `ws_a` into a custom `--world` path outside `<ws_a>/.rsym/`.
    let (code, _, err) = run_rsym(
        &ws_a,
        &[
            "index",
            "--no-std",
            "--manifest-path",
            &manifest_a_s,
            "--world",
            &world_a_s,
            "--cache-dir",
            &shards_s,
        ],
    );
    assert_eq!(code, 0, "initial custom-world index failed: {err}");

    // Modify `ws_a/src/lib.rs` so `world_a` becomes stale under `--fresh auto`.
    fs::write(
        ws_a.join("src/lib.rs"),
        "pub fn alpha_one() -> u32 { 1 }\npub fn alpha_two() -> u32 { 2 }\n",
    )
    .unwrap();

    // Run a default `--fresh auto` query against `--world <world_a>` from `ws_b` (foreign CWD)
    // WITHOUT passing `--manifest-path`. It must refresh `ws_a`, NEVER overwrite `world_a` with `ws_b`!
    let (rc, out, err) = run_rsym(
        &ws_b,
        &[
            "--format",
            "agent",
            "--world",
            &world_a_s,
            "--cache-dir",
            &shards_s,
            "symbols",
            "alpha_two",
        ],
    );
    assert_eq!(rc, 0, "foreign-CWD custom-world query failed: {err}");
    let j: Value = serde_json::from_str(&out).expect("valid agent json");
    assert_eq!(
        j["fresh"],
        Value::Bool(true),
        "expected fresh refresh of ws_a: {j}"
    );
    let items = j["items"].as_array().expect("items array");
    assert!(
        items.iter().any(|it| it["name"] == "alpha_two"),
        "custom --world must refresh its own workspace ws_a, not CWD ws_b: {j}"
    );

    // Double-check `beta_only` from `ws_b` was NOT indexed into `world_a`.
    let (rc2, out2, _) = run_rsym(
        &ws_b,
        &[
            "--format",
            "agent",
            "--fresh",
            "allow",
            "--world",
            &world_a_s,
            "symbols",
            "beta_only",
        ],
    );
    assert_eq!(
        rc2, 3,
        "ws_b symbol must remain absent (exit 3) in ws_a's custom world: {out2}"
    );
    let j2: Value = serde_json::from_str(&out2).expect("valid agent json");
    assert!(
        j2["items"].as_array().is_some_and(|a| a.is_empty()),
        "ws_b symbols must never leak into ws_a's custom world: {j2}"
    );

    // Even if `ws_a` is deleted so its manifest is gone, `--fresh auto` from `ws_b` must still
    // open the existing custom world read-only rather than overwriting it with `ws_b`!
    fs::remove_dir_all(&ws_a).unwrap();
    let (rc3, out3, err3) = run_rsym(
        &ws_b,
        &[
            "--format",
            "agent",
            "--world",
            &world_a_s,
            "symbols",
            "alpha_two",
        ],
    );
    assert_eq!(rc3, 0, "orphaned custom world must remain readable: {err3}");
    let j3: Value = serde_json::from_str(&out3).expect("valid agent json");
    assert!(
        j3["items"]
            .as_array()
            .is_some_and(|a| a.iter().any(|it| it["name"] == "alpha_two")),
        "orphaned custom world must not be overwritten with CWD ws_b: {j3}"
    );
}
