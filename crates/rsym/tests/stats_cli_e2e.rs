//! End-to-end CLI tests for `rsym [--json | --format agent] stats`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::Value;

static COUNTER: AtomicUsize = AtomicUsize::new(0);

fn rsym_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_rsym"))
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

fn create_fixture_ws() -> (PathBuf, PathBuf) {
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let root = std::env::temp_dir().join(format!("rsym-stats-cli-e2e-{}-{id}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(root.join("src")).unwrap();
    fs::write(
        root.join("Cargo.toml"),
        r#"[package]
name = "stats-cli-fixture"
version = "0.1.0"
edition = "2024"
"#,
    )
    .unwrap();
    fs::write(
        root.join("src/lib.rs"),
        r#"pub struct Item {
    pub count: u32,
}

impl Item {
    pub fn new(count: u32) -> Self {
        Self { count }
    }
    pub fn double(&self) -> u32 {
        self.count * 2
    }
}

macro_rules! mk_val {
    () => { 10u32 };
}

pub fn work() -> u32 {
    let it = Item::new(5);
    let d = it.double();
    let m = mk_val!();
    let _ = it.missing_method();
    let _ = m;
    d + it.count
}
"#,
    )
    .unwrap();
    let shards = root.join(".rsym-shards");
    let shards_s = shards.to_string_lossy().into_owned();
    let (code, out, err) = run_rsym(&root, &["--cache-dir", &shards_s, "index", "--no-std"]);
    assert_eq!(code, 0, "index failed: {out}\n{err}");
    (root, shards)
}

#[test]
fn cli_stats_json_agent_text_and_filters() {
    let (ws, shards) = create_fixture_ws();
    let shards_s = shards.to_string_lossy().into_owned();

    // 1. `--json stats --top 10 --samples 2 --crate stats-cli-fixture --limit-files 1`
    let (code, out, err) = run_rsym(
        &ws,
        &[
            "--json",
            "--fresh",
            "allow",
            "--cache-dir",
            &shards_s,
            "stats",
            "--crate",
            "stats-cli-fixture",
            "--top",
            "10",
            "--limit-files",
            "1",
            "--samples",
            "2",
        ],
    );
    assert_eq!(code, 0, "stats --json failed: {out}\n{err}");
    let v: Value = serde_json::from_str(&out).expect("valid JSON envelope");
    let data = &v["data"];
    assert_eq!(data["schema_version"], 1);
    assert_eq!(data["scope"]["crates_analyzed"], 1);
    assert_eq!(data["scope"]["files_analyzed"], 1);
    assert!(data["scope"]["functions_analyzed"].as_u64().unwrap() >= 3);
    assert!(data["types"]["known"].as_u64().unwrap() > 0);
    assert!(data["calls"]["method_calls"]["resolved"].as_u64().unwrap() >= 1);
    assert!(
        data["calls"]["method_calls"]["unresolved"]
            .as_u64()
            .unwrap()
            >= 1
    );
    assert!(data["paths"]["resolved"].as_u64().unwrap() > 0);
    assert!(data["telemetry"]["tier1_invocations"].as_u64().unwrap() > 0);
    assert!(data["telemetry"]["tier2_invocations"].as_u64().unwrap() >= 3);
    assert!(data["failures_total"].as_u64().unwrap() > 0);
    let failures = data["failures"].as_array().expect("failures array");
    assert!(!failures.is_empty());
    for f in failures {
        let samples = f["samples"].as_array().expect("samples array");
        assert!(samples.len() <= 2);
    }

    // 2. `--format agent stats` produces single-line JSON honoring `--max-bytes`
    let (code, out, err) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--fresh",
            "allow",
            "--cache-dir",
            &shards_s,
            "stats",
            "--top",
            "5",
        ],
    );
    assert_eq!(code, 0, "stats --format agent failed: {out}\n{err}");
    assert_eq!(out.trim().lines().count(), 1, "agent format must be 1 line");
    let va: Value = serde_json::from_str(out.trim()).expect("valid agent JSON");
    assert_eq!(va["v"], 1);
    assert!(va["data"]["types"]["total"].as_u64().unwrap() > 0);

    // 3. Human text output renders coverage and top failure reasons
    let (code, out, err) = run_rsym(
        &ws,
        &[
            "--fresh",
            "allow",
            "--cache-dir",
            &shards_s,
            "stats",
            "--top",
            "5",
        ],
    );
    assert_eq!(code, 0, "stats text failed: {out}\n{err}");
    assert!(out.contains("Semantic Coverage:"), "{out}");
    assert!(out.contains("Top "), "{out}");

    // 4. Unknown `--crate` exits with usage code 2
    let (code, _out, err) = run_rsym(
        &ws,
        &[
            "--fresh",
            "allow",
            "--cache-dir",
            &shards_s,
            "stats",
            "--crate",
            "nonexistent_crate_xyz",
        ],
    );
    assert_eq!(code, 2, "expected exit code 2 for unknown crate, err={err}");

    let _ = fs::remove_dir_all(&ws);
}
