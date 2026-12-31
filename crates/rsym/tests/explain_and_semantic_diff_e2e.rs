//! End-to-end tests for:
//! 1. Bet 1 — Auditable references (`rsym refs --explain`, `SearchEvidence`, `safe_to_assume_unused`,
//!    `audit_blockers`, `unverified_sites`, and `rsym batch` explain support).
//! 2. Bet 3 — Dual-snapshot semantic diff (`rsym impact --between <BASE> <HEAD>`), covering
//!    deleted files/definitions + original base callers, signature/visibility changes, impl surface
//!    changes, unchanged-text call-site dispatch rebinding, and feature-config comparison.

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
    let dir = env::temp_dir().join(format!("rsym-bet-{label}-{}-{seq}", std::process::id()));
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

#[test]
fn refs_explain_distinguishes_unused_from_used_filtered_truncated_stale_and_unresolved() {
    let root = fresh_temp_dir("refs-explain");
    let ws = root.join("ws");
    let shards = root.join("shards");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::create_dir_all(&shards).unwrap();

    fs::write(
        ws.join("Cargo.toml"),
        r#"[package]
name = "explain_demo"
version = "0.1.0"
edition = "2024"
"#,
    )
    .unwrap();

    fs::write(
        ws.join("src/lib.rs"),
        r#"fn dead_helper() -> u32 {
    42
}

pub fn pub_unused() -> u32 {
    99
}

pub struct Alpha;
impl Alpha {
    pub fn ping(&self) -> u32 {
        1
    }
}

pub struct Beta;
impl Beta {
    pub fn ping(&self) -> u32 {
        2
    }
}

pub struct UnresolvedTarget;
impl UnresolvedTarget {
    pub fn ghost_op(&self) -> u32 {
        7
    }
}

pub fn call_alpha_and_beta(a: &Alpha, b: &Beta) -> u32 {
    let x = a.ping();
    let y = a.ping();
    let z = a.ping();
    x + y + z + b.ping()
}

pub fn call_unresolved_receiver() -> u32 {
    let mystery = totally_unknown_external_ctor();
    mystery.ghost_op()
}
"#,
    )
    .unwrap();

    let shards_s = shards.to_string_lossy().into_owned();
    let (code, _out, err) = run_rsym(&ws, &["--cache-dir", &shards_s, "index", "--no-std"]);
    assert_eq!(code, 0, "index failed: {err}");

    // 1. Default mode (no `--explain`) keeps compact backwards-compatible schema.
    let (code, out, err) = run_rsym(
        &ws,
        &[
            "--cache-dir",
            &shards_s,
            "--format",
            "agent",
            "--fresh",
            "check",
            "refs",
            "dead_helper",
        ],
    );
    assert_eq!(code, 0, "refs dead_helper failed: {err}");
    let v_plain: Value = serde_json::from_str(out.trim()).expect("valid json");
    assert!(v_plain.get("coverage").is_none());
    assert!(v_plain.get("safe_to_assume_unused").is_none());

    // 2. Genuinely unused private fn with `--explain` => safe_to_assume_unused = true.
    let (code, out, err) = run_rsym(
        &ws,
        &[
            "--cache-dir",
            &shards_s,
            "--format",
            "agent",
            "--fresh",
            "check",
            "refs",
            "dead_helper",
            "--explain",
        ],
    );
    assert_eq!(code, 0, "refs dead_helper --explain failed: {err}");
    let v_dead: Value = serde_json::from_str(out.trim()).expect("valid json");
    assert_eq!(v_dead["files"].as_array().unwrap().len(), 0);
    assert_eq!(v_dead["safe_to_assume_unused"], true, "{out}");
    assert!(v_dead.get("audit_blockers").is_none(), "{out}");
    assert!(v_dead.get("public_visibility").is_none(), "{out}");
    assert_eq!(v_dead["coverage"]["verified"], 0);
    assert_eq!(v_dead["coverage"]["unverified"], 0);
    assert_eq!(v_dead["coverage"]["skipped"], 0);

    // 3. Unused `pub` fn reports `public_visibility: true` alongside workspace verdict.
    let (code, out, err) = run_rsym(
        &ws,
        &[
            "--cache-dir",
            &shards_s,
            "--format",
            "agent",
            "--fresh",
            "check",
            "refs",
            "pub_unused",
            "--explain",
        ],
    );
    assert_eq!(code, 0, "refs pub_unused --explain failed: {err}");
    let v_pub: Value = serde_json::from_str(out.trim()).expect("valid json");
    assert_eq!(v_pub["safe_to_assume_unused"], true, "{out}");
    assert_eq!(v_pub["public_visibility"], true, "{out}");

    // 4. `Alpha::ping` has 3 verified hits and rejects `Beta::ping` (same name!).
    let (code, out, err) = run_rsym(
        &ws,
        &[
            "--cache-dir",
            &shards_s,
            "--format",
            "agent",
            "--fresh",
            "check",
            "refs",
            "Alpha::ping",
            "--explain",
        ],
    );
    assert_eq!(code, 0, "refs Alpha::ping --explain failed: {err}");
    let v_alpha: Value = serde_json::from_str(out.trim()).expect("valid json");
    assert_eq!(v_alpha["safe_to_assume_unused"], false, "{out}");
    assert_eq!(v_alpha["coverage"]["verified"], 3, "{out}");
    assert!(
        v_alpha["coverage"]["rejected"].as_u64().unwrap_or(0) >= 1,
        "must record Beta::ping rejection: {out}"
    );
    let blockers = v_alpha["audit_blockers"].as_array().unwrap();
    assert!(blockers.iter().any(|b| b == "has_verified_hits"), "{out}");

    // 5. Filtering `--kind import` returns 0 hits, yet MUST refuse `safe_to_assume_unused`.
    let (code, out, err) = run_rsym(
        &ws,
        &[
            "--cache-dir",
            &shards_s,
            "--format",
            "agent",
            "--fresh",
            "check",
            "refs",
            "Alpha::ping",
            "--kind",
            "import",
            "--explain",
        ],
    );
    assert_eq!(code, 0, "refs --kind import --explain failed: {err}");
    let v_kind: Value = serde_json::from_str(out.trim()).expect("valid json");
    assert_eq!(v_kind["files"].as_array().unwrap().len(), 0);
    assert_eq!(v_kind["safe_to_assume_unused"], false, "{out}");
    let kb = v_kind["audit_blockers"].as_array().unwrap();
    assert!(kb.iter().any(|b| b == "kind_filtered"), "{out}");
    assert!(kb.iter().any(|b| b == "has_verified_hits"), "{out}");

    // 6. Unresolved receiver produces 0 verified hits, yet MUST set `safe_to_assume_unused = false`
    //    and pinpoint the unverified call site with `receiver_type_unresolved`!
    let (code, out, err) = run_rsym(
        &ws,
        &[
            "--cache-dir",
            &shards_s,
            "--format",
            "agent",
            "--fresh",
            "check",
            "refs",
            "UnresolvedTarget::ghost_op",
            "--explain",
        ],
    );
    assert_eq!(code, 0, "refs UnresolvedTarget::ghost_op failed: {err}");
    let v_unres: Value = serde_json::from_str(out.trim()).expect("valid json");
    assert_eq!(v_unres["files"].as_array().unwrap().len(), 0, "{out}");
    assert_eq!(v_unres["safe_to_assume_unused"], false, "{out}");
    assert!(
        v_unres["coverage"]["unverified"].as_u64().unwrap_or(0) >= 1,
        "{out}"
    );
    let sites = v_unres["unverified_sites"]
        .as_array()
        .expect("unverified_sites");
    assert!(!sites.is_empty(), "{out}");
    assert_eq!(sites[0]["file"], "src/lib.rs");
    assert_eq!(sites[0]["fn"], "call_unresolved_receiver");
    assert_eq!(sites[0]["reason"], "receiver_type_unresolved");
    let ub = v_unres["audit_blockers"].as_array().unwrap();
    assert!(ub.iter().any(|b| b == "unresolved_sites"), "{out}");

    // 7. Batch mode supports both JSON `explain: true` and CLI-line `--explain`.
    let mut child = Command::new(rsym_bin())
        .current_dir(&ws)
        .args(["--cache-dir", &shards_s, "--fresh", "check", "batch"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn batch");
    {
        let mut stdin = child.stdin.take().unwrap();
        writeln!(
            stdin,
            r#"{{"id":"q1","cmd":"refs","target":"dead_helper","explain":true}}"#
        )
        .unwrap();
        writeln!(stdin, "refs UnresolvedTarget::ghost_op --explain").unwrap();
    }
    let stdout = child.stdout.take().unwrap();
    let lines: Vec<String> = BufReader::new(stdout).lines().map(|l| l.unwrap()).collect();
    let status = child.wait().unwrap();
    assert!(status.success());
    assert_eq!(lines.len(), 2, "batch lines: {lines:?}");
    let b1: Value = serde_json::from_str(&lines[0]).unwrap();
    assert_eq!(b1["id"], "q1");
    assert_eq!(b1["safe_to_assume_unused"], true);
    let b2: Value = serde_json::from_str(&lines[1]).unwrap();
    assert_eq!(b2["safe_to_assume_unused"], false);
    assert!(
        b2["unverified_sites"]
            .as_array()
            .is_some_and(|a| !a.is_empty())
    );

    // 8. Text mode prints human-readable audit coverage & verdict.
    let (code, text_out, err) = run_rsym(
        &ws,
        &[
            "--cache-dir",
            &shards_s,
            "--format",
            "text",
            "--fresh",
            "check",
            "refs",
            "dead_helper",
            "--explain",
        ],
    );
    assert_eq!(code, 0, "text explain failed: {err}");
    assert!(text_out.contains("Audit coverage:"), "{text_out}");
    assert!(
        text_out.contains("Audit verdict: safe_to_assume_unused=true"),
        "{text_out}"
    );

    // 9. Modifying source and querying with `--fresh allow` MUST block `safe_to_assume_unused` via `stale_index`.
    let mut src = fs::read_to_string(ws.join("src/lib.rs")).unwrap();
    src.push_str("\n// trailing edit making index stale\n");
    fs::write(ws.join("src/lib.rs"), src).unwrap();
    let (code, out, err) = run_rsym(
        &ws,
        &[
            "--cache-dir",
            &shards_s,
            "--format",
            "agent",
            "--fresh",
            "allow",
            "refs",
            "dead_helper",
            "--explain",
        ],
    );
    assert_eq!(code, 0, "stale allow explain failed: {err}");
    let v_stale: Value = serde_json::from_str(out.trim()).expect("valid json");
    assert_eq!(v_stale["fresh"], false, "{out}");
    assert_eq!(v_stale["safe_to_assume_unused"], false, "{out}");
    let sb = v_stale["audit_blockers"].as_array().unwrap();
    assert!(sb.iter().any(|b| b == "stale_index"), "{out}");

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn semantic_diff_detects_deleted_file_callers_sig_changes_and_unchanged_text_rebind() {
    let root = fresh_temp_dir("semantic-diff");
    let base_ws = root.join("base_ws");
    let head_ws = root.join("head_ws");
    let shards = root.join("shards");
    fs::create_dir_all(base_ws.join("src")).unwrap();
    fs::create_dir_all(head_ws.join("src")).unwrap();
    fs::create_dir_all(&shards).unwrap();

    let manifest = r#"[package]
name = "diff_demo"
version = "0.1.0"
edition = "2024"
"#;
    fs::write(base_ws.join("Cargo.toml"), manifest).unwrap();
    fs::write(head_ws.join("Cargo.toml"), manifest).unwrap();

    // Base snapshot: `legacy.rs` defines `old_helper`, `Worker` only implements `Runner::run`,
    // and `compute` is `pub fn compute(x: u32) -> u32`.
    fs::write(
        base_ws.join("src/legacy.rs"),
        r#"pub fn old_helper(v: i32) -> i32 {
    v + 1
}
"#,
    )
    .unwrap();
    fs::write(
        base_ws.join("src/lib.rs"),
        r#"pub mod caller;
pub mod legacy;

pub trait Runner {
    fn run(&self) -> i32;
}

pub struct Worker;

impl Runner for Worker {
    fn run(&self) -> i32 {
        1
    }
}

pub fn compute(x: u32) -> u32 {
    x * 2
}
"#,
    )
    .unwrap();
    let caller_rs_base = r#"use crate::{Runner, Worker, compute, legacy::old_helper};

pub fn invoke_worker(w: &Worker) -> i32 {
    w.run()
}

pub fn use_compute() -> u32 {
    compute(10)
}

pub fn use_legacy() -> i32 {
    old_helper(5)
}
"#;
    fs::write(base_ws.join("src/caller.rs"), caller_rs_base).unwrap();

    // Head snapshot:
    // - `src/legacy.rs` DELETED (`old_helper` removed along with its file).
    // - `compute` signature & visibility changed to `pub(crate) fn compute(x: u64) -> u64`.
    // - Inherent `impl Worker { pub fn run(&self) -> i32 { 2 } }` ADDED, silently shadowing
    //   `Runner::run` at `w.run()` inside `src/caller.rs` even though `invoke_worker` text is unchanged!
    fs::write(
        head_ws.join("src/lib.rs"),
        r#"pub mod caller;

pub trait Runner {
    fn run(&self) -> i32;
}

pub struct Worker;

impl Runner for Worker {
    fn run(&self) -> i32 {
        1
    }
}

impl Worker {
    pub fn run(&self) -> i32 {
        2
    }
}

pub(crate) fn compute(x: u64) -> u64 {
    x * 2
}

pub fn brand_new_api() -> bool {
    true
}
"#,
    )
    .unwrap();
    let caller_rs_head = r#"use crate::{Runner, Worker, compute};

pub fn invoke_worker(w: &Worker) -> i32 {
    w.run()
}

pub fn use_compute() -> u64 {
    compute(10)
}
"#;
    fs::write(head_ws.join("src/caller.rs"), caller_rs_head).unwrap();

    let shards_s = shards.to_string_lossy().into_owned();
    let (c1, _, e1) = run_rsym(&base_ws, &["--cache-dir", &shards_s, "index", "--no-std"]);
    assert_eq!(c1, 0, "base index failed: {e1}");
    let (c2, _, e2) = run_rsym(&head_ws, &["--cache-dir", &shards_s, "index", "--no-std"]);
    assert_eq!(c2, 0, "head index failed: {e2}");

    let base_arg = base_ws.to_string_lossy().into_owned();
    let head_arg = head_ws.to_string_lossy().into_owned();
    let (code, out, err) = run_rsym(
        &head_ws,
        &[
            "--cache-dir",
            &shards_s,
            "--format",
            "agent",
            "--max-bytes",
            "0",
            "impact",
            "--between",
            &base_arg,
            &head_arg,
        ],
    );
    assert_eq!(code, 0, "semantic diff failed: {err}");
    let v: Value = serde_json::from_str(out.trim()).expect("valid semantic diff json");
    assert_eq!(v["mode"], "semantic_diff");

    // 1. Deleted file & `old_helper` recovered with original caller from base!
    let removed = v["removed_defs"].as_array().unwrap();
    let old_helper = removed
        .iter()
        .find(|d| {
            d["path"]
                .as_str()
                .is_some_and(|p| p.ends_with("::old_helper"))
        })
        .unwrap_or_else(|| panic!("missing removed old_helper: {out}"));
    assert_eq!(old_helper["file_deleted"], true, "{old_helper}");
    assert!(
        old_helper["orig_refs"].as_u64().unwrap_or(0) >= 1,
        "must recover base refs for deleted file item: {old_helper}"
    );
    let orig_callers = old_helper["orig_callers"].as_array().unwrap();
    assert!(
        orig_callers.iter().any(|c| c[0] == "src/caller.rs"),
        "must pinpoint src/caller.rs as original caller: {old_helper}"
    );

    // 2. Added definition `brand_new_api` and added inherent `impl Worker`.
    let added = v["added_defs"].as_array().unwrap();
    assert!(
        added.iter().any(|d| d["path"]
            .as_str()
            .is_some_and(|p| p.ends_with("::brand_new_api"))),
        "missing brand_new_api: {out}"
    );
    let impls = v["impl_changes"].as_array().unwrap();
    assert!(
        impls.iter().any(|ic| ic["change"] == "added"
            && ic["self_type"] == "Worker"
            && ic.get("trait").is_none()),
        "missing added inherent impl Worker: {out}"
    );

    // 3. Signature + visibility change on `compute`.
    let sigs = v["signature_changed"].as_array().unwrap();
    let comp = sigs
        .iter()
        .find(|s| s["path"].as_str().is_some_and(|p| p.ends_with("::compute")))
        .unwrap_or_else(|| panic!("missing compute signature change: {out}"));
    assert_eq!(comp["base_vis"], "pub");
    assert_eq!(comp["head_vis"], "pub(crate)");
    assert!(comp["head_refs"].as_u64().unwrap_or(0) >= 1, "{comp}");

    // 4. Unchanged-text call-site dispatch rebinding on `w.run()`!
    let rebounds = v["rebound_calls"].as_array().unwrap();
    let run_rebind = rebounds
        .iter()
        .find(|r| r["file"] == "src/caller.rs" && r["ident"] == "run")
        .unwrap_or_else(|| panic!("missing unchanged-text dispatch rebinding for w.run(): {out}"));
    assert_eq!(run_rebind["text_unchanged"], true);
    assert_eq!(run_rebind["reason"], "inherent_method_shadowed_trait");
    assert_ne!(run_rebind["base_target"], run_rebind["head_target"]);
    assert!(
        run_rebind["head_target"]
            .as_str()
            .unwrap()
            .contains("impl Worker"),
        "{run_rebind}"
    );

    // 5. Text output & `--max-bytes` budget enforcement both work cleanly.
    let (code_t, text_out, err_t) = run_rsym(
        &head_ws,
        &[
            "--cache-dir",
            &shards_s,
            "--format",
            "text",
            "impact",
            "--between",
            &base_arg,
            &head_arg,
        ],
    );
    assert_eq!(code_t, 0, "text semantic diff failed: {err_t}");
    assert!(text_out.contains("Rebound call sites"), "{text_out}");
    assert!(
        text_out.contains("inherent_method_shadowed_trait"),
        "{text_out}"
    );

    let (code_b, bud_out, err_b) = run_rsym(
        &head_ws,
        &[
            "--cache-dir",
            &shards_s,
            "--format",
            "agent",
            "--max-bytes",
            "512",
            "impact",
            "--between",
            &base_arg,
            &head_arg,
        ],
    );
    assert_eq!(code_b, 0, "budgeted semantic diff failed: {err_b}");
    let trimmed = bud_out.trim();
    assert!(trimmed.len() <= 512, "exceeded 512B: {}", trimmed.len());
    let vb: Value = serde_json::from_str(trimmed).expect("valid budgeted json");
    assert_eq!(vb["truncated"], true);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn semantic_diff_compares_default_vs_all_features_on_same_workspace() {
    let root = fresh_temp_dir("semantic-diff-features");
    let ws = root.join("ws");
    let shards = root.join("shards");
    let default_world = root.join("worlds/default/world.ridx");
    let all_world = root.join("worlds/all/world.ridx");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::create_dir_all(&shards).unwrap();

    fs::write(
        ws.join("Cargo.toml"),
        r#"[package]
name = "feat_demo"
version = "0.1.0"
edition = "2024"

[features]
default = []
experimental = []
"#,
    )
    .unwrap();
    fs::write(
        ws.join("src/lib.rs"),
        r#"pub fn stable_api() -> u32 {
    1
}

#[cfg(feature = "experimental")]
pub fn experimental_api() -> u32 {
    2
}
"#,
    )
    .unwrap();

    let shards_s = shards.to_string_lossy().into_owned();
    let def_w = default_world.to_string_lossy().into_owned();
    let all_w = all_world.to_string_lossy().into_owned();

    let (c1, _, e1) = run_rsym(
        &ws,
        &[
            "--cache-dir",
            &shards_s,
            "--world",
            &def_w,
            "index",
            "--no-std",
        ],
    );
    assert_eq!(c1, 0, "default index failed: {e1}");

    let (c2, _, e2) = run_rsym(
        &ws,
        &[
            "--cache-dir",
            &shards_s,
            "--world",
            &all_w,
            "index",
            "--no-std",
            "--all-features",
        ],
    );
    assert_eq!(c2, 0, "all-features index failed: {e2}");

    let (code, out, err) = run_rsym(
        &ws,
        &[
            "--cache-dir",
            &shards_s,
            "--format",
            "agent",
            "--max-bytes",
            "0",
            "impact",
            "--between",
            &def_w,
            &all_w,
            "--pub-only",
        ],
    );
    assert_eq!(code, 0, "feature semantic diff failed: {err}");
    let v: Value = serde_json::from_str(out.trim()).expect("valid json");
    let added = v["added_defs"].as_array().unwrap();
    assert!(
        added.iter().any(|d| d["path"]
            .as_str()
            .is_some_and(|p| p.ends_with("::experimental_api"))),
        "experimental_api must appear under --all-features diff: {out}"
    );
    assert_eq!(v["removed_defs"].as_array().unwrap().len(), 0, "{out}");

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn refs_explain_fail_closed_adversarial_p0_p1_regressions() {
    let root = fresh_temp_dir("refs-explain-adversarial");
    let ws = root.join("ws");
    let shards = root.join("shards");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::create_dir_all(&shards).unwrap();

    fs::write(
        ws.join("Cargo.toml"),
        r#"[package]
name = "adv_explain"
version = "0.1.0"
edition = "2024"
"#,
    )
    .unwrap();

    // Covers P0-1 (ctor brace), P0-2 (Drop/From/main/#[test]), P0-3 (turbofish/comment/r#),
    // P0-4 (format width$ & local macro_rules!), P0-5 (block-local alias record literal),
    // P0-6 (limit/mid-batch staleness), and P1-1 (tight max-bytes preserving audit verdict).
    let main_rs = r#"pub struct UsedType {
    pub x: u32,
}

pub fn takes_used(_v: &UsedType) {}

pub struct Guard;
impl Drop for Guard {
    fn drop(&mut self) {}
}

pub struct MyErr;
impl From<u32> for MyErr {
    fn from(_v: u32) -> Self {
        MyErr
    }
}

pub struct Factory;
impl Factory {
    pub fn make<T>() -> u32 {
        1
    }
    pub fn r#type() -> u32 {
        2
    }
}

pub fn call_qualified_forms() -> u32 {
    let a = Factory::make::<u8>();
    let b = Factory::/* comment */make::<u16>();
    let c = Factory::r#type();
    a + b + c
}

pub struct AliasedRec {
    pub f: u8,
}

pub fn build_via_local_alias() -> AliasedRec {
    type LocalAlias = AliasedRec;
    LocalAlias { f: 1 }
}

pub fn local_edge_cases() -> String {
    let width = 4usize;
    let formatted = format!("{:width$}", 1);
    let x = 42u32;
    macro_rules! read_x {
        () => {
            x
        };
    }
    let _ = read_x!();
    formatted
}

pub struct ManyUnres;
impl ManyUnres {
    pub fn boom(&self) -> u32 {
        0
    }
}

pub fn call_many_unres() -> u32 {
    let m0 = unknown_ctor_0();
    let m1 = unknown_ctor_1();
    let m2 = unknown_ctor_2();
    let m3 = unknown_ctor_3();
    let m4 = unknown_ctor_4();
    let m5 = unknown_ctor_5();
    let m6 = unknown_ctor_6();
    let m7 = unknown_ctor_7();
    m0.boom()
        + m1.boom()
        + m2.boom()
        + m3.boom()
        + m4.boom()
        + m5.boom()
        + m6.boom()
        + m7.boom()
}

fn dead_private_fn() -> u32 {
    7
}

#[test]
fn my_unit_test() {
    assert_eq!(1 + 1, 2);
}

fn main() {
    let _g = Guard;
}
"#;
    let main_path = ws.join("src/main.rs");
    fs::write(&main_path, main_rs).unwrap();

    let shards_s = shards.to_string_lossy().into_owned();
    let (c, _, e) = run_rsym(&ws, &["--cache-dir", &shards_s, "index", "--no-std"]);
    assert_eq!(c, 0, "index failed: {e}");

    let pos_of = |needle: &str, col_delta: usize| -> String {
        let idx = main_rs.find(needle).expect(needle) + col_delta;
        let prefix = &main_rs[..idx];
        let line = prefix.bytes().filter(|&b| b == b'\n').count() + 1;
        let col = prefix.rsplit('\n').next().unwrap().len() + 1;
        format!("src/main.rs:{line}:{col}")
    };

    // P0-1: Cursor on `{` of `pub struct UsedType {` must NEVER certify safe_to_assume_unused=true.
    let brace_pos = pos_of("pub struct UsedType {", "pub struct UsedType ".len());
    let (c, out, e) = run_rsym(
        &ws,
        &[
            "--cache-dir",
            &shards_s,
            "--format",
            "agent",
            "--fresh",
            "check",
            "refs",
            &brace_pos,
            "--explain",
        ],
    );
    assert_eq!(c, 0, "ctor brace explain failed: {e}");
    let v_brace: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(v_brace["safe_to_assume_unused"], false, "{out}");
    let bb = v_brace["audit_blockers"].as_array().unwrap();
    assert!(bb.iter().any(|b| b == "constructor_filtered"), "{out}");
    assert!(bb.iter().any(|b| b == "has_verified_hits"), "{out}");

    // P0-2: Drop::drop, From::from, fn main, and #[test] fn MUST all refuse safe_to_assume_unused.
    for (label, pos, expected_blocker) in [
        (
            "Drop::drop",
            pos_of("fn drop(&mut self)", 3),
            "trait_impl_member",
        ),
        (
            "From::from",
            pos_of("fn from(_v: u32)", 3),
            "trait_impl_member",
        ),
        ("fn main", pos_of("fn main()", 3), "entry_point_target"),
        (
            "#[test]",
            pos_of("fn my_unit_test()", 3),
            "compiler_or_ffi_entry_point",
        ),
    ] {
        let (c, out, e) = run_rsym(
            &ws,
            &[
                "--cache-dir",
                &shards_s,
                "--format",
                "agent",
                "--fresh",
                "check",
                "refs",
                &pos,
                "--explain",
            ],
        );
        assert_eq!(c, 0, "{label} explain failed: {e}");
        let v: Value = serde_json::from_str(out.trim()).unwrap();
        assert_eq!(
            v["safe_to_assume_unused"], false,
            "{label} must NEVER be safe_to_assume_unused: {out}"
        );
        let bl = v["audit_blockers"].as_array().unwrap();
        assert!(
            bl.iter().any(|b| b == expected_blocker),
            "{label} missing expected blocker {expected_blocker}: {out}"
        );
    }

    // P0-3: Turbofish `Factory::make::<u8>()`, `Factory::/* comment */make::<u16>()`, and `Factory::r#type()`.
    let (c, out, e) = run_rsym(
        &ws,
        &[
            "--cache-dir",
            &shards_s,
            "--format",
            "agent",
            "--fresh",
            "check",
            "refs",
            "Factory::make",
            "--explain",
        ],
    );
    assert_eq!(c, 0, "Factory::make explain failed: {e}");
    let v_make: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(v_make["safe_to_assume_unused"], false, "{out}");
    assert_eq!(
        v_make["coverage"]["verified"], 2,
        "must find both turbofish + comment calls: {out}"
    );

    let (c, out, e) = run_rsym(
        &ws,
        &[
            "--cache-dir",
            &shards_s,
            "--format",
            "agent",
            "--fresh",
            "check",
            "refs",
            &pos_of("pub fn r#type()", "pub fn ".len()),
            "--explain",
        ],
    );
    assert_eq!(c, 0, "Factory::r#type explain failed: {e}");
    let v_raw: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(v_raw["safe_to_assume_unused"], false, "{out}");
    assert!(
        v_raw["coverage"]["verified"].as_u64().unwrap_or(0) >= 1,
        "must find Factory::r#type() call: {out}"
    );

    // P0-4a: Format width capture `{:width$}` finds the local reference.
    let width_pos = pos_of("let width = 4usize;", 4);
    let (c, out, e) = run_rsym(
        &ws,
        &[
            "--cache-dir",
            &shards_s,
            "--format",
            "agent",
            "--fresh",
            "check",
            "refs",
            &width_pos,
            "--explain",
        ],
    );
    assert_eq!(c, 0, "width explain failed: {e}");
    let v_width: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(v_width["safe_to_assume_unused"], false, "{out}");
    assert!(
        v_width["coverage"]["verified"].as_u64().unwrap_or(0) >= 1,
        "format width$ capture must be found: {out}"
    );

    // P0-4b: Local captured inside `macro_rules!` must be blocked by `local_opaque_macro`.
    let x_pos = pos_of("let x = 42u32;", 4);
    let (c, out, e) = run_rsym(
        &ws,
        &[
            "--cache-dir",
            &shards_s,
            "--format",
            "agent",
            "--fresh",
            "check",
            "refs",
            &x_pos,
            "--explain",
        ],
    );
    assert_eq!(c, 0, "local macro x explain failed: {e}");
    let v_x: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(v_x["safe_to_assume_unused"], false, "{out}");
    assert!(
        v_x["audit_blockers"]
            .as_array()
            .unwrap()
            .iter()
            .any(|b| b == "local_opaque_macro"),
        "{out}"
    );

    // P0-5: Block-local type alias `LocalAlias { f: 1 }` must record `path_type_unresolved`
    // and refuse `safe_to_assume_unused`, NOT count it as a proven mismatch!
    let field_pos = pos_of("pub f: u8,", 4);
    let (c, out, e) = run_rsym(
        &ws,
        &[
            "--cache-dir",
            &shards_s,
            "--format",
            "agent",
            "--fresh",
            "check",
            "refs",
            &field_pos,
            "--explain",
        ],
    );
    assert_eq!(c, 0, "AliasedRec::f explain failed: {e}");
    let v_field: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(v_field["safe_to_assume_unused"], false, "{out}");
    assert!(
        v_field["coverage"]["unverified"].as_u64().unwrap_or(0) >= 1,
        "local alias record literal must be unverified, not silently rejected: {out}"
    );
    let fsites = v_field["unverified_sites"].as_array().unwrap();
    assert!(
        fsites.iter().any(|s| s["reason"] == "path_type_unresolved"),
        "{out}"
    );

    // P1-1: Tight `--max-bytes` with many `unverified_sites` trims `unverified_sites` while
    // preserving `id`, `snapshot`, `coverage`, `safe_to_assume_unused: false`, and `audit_blockers`.
    let (c, out, e) = run_rsym(
        &ws,
        &[
            "--cache-dir",
            &shards_s,
            "--format",
            "agent",
            "--fresh",
            "check",
            "--max-bytes",
            "640",
            "refs",
            "ManyUnres::boom",
            "--explain",
        ],
    );
    assert_eq!(c, 0, "tight budget ManyUnres::boom failed: {e}");
    let trimmed = out.trim();
    assert!(trimmed.len() <= 640, "exceeded 640B: {}", trimmed.len());
    let v_bud: Value = serde_json::from_str(trimmed).unwrap();
    assert_eq!(v_bud["safe_to_assume_unused"], false, "{out}");
    assert_eq!(v_bud["unverified_sites_truncated"], true, "{out}");
    assert!(
        v_bud.get("coverage").is_some(),
        "coverage must survive: {out}"
    );
    assert!(
        v_bud.get("snapshot").is_some(),
        "snapshot must survive: {out}"
    );

    // P0-6: Mid-batch source edit before `refs dead_private_fn --explain` under `--fresh check`
    // must detect staleness and NEVER emit a stale `safe_to_assume_unused: true`.
    let mut child = Command::new(rsym_bin())
        .current_dir(&ws)
        .args(["--cache-dir", &shards_s, "--fresh", "allow", "batch"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn batch");
    let mut stdin = child.stdin.take().unwrap();
    let stdout = child.stdout.take().unwrap();
    let mut reader = BufReader::new(stdout);

    writeln!(
        stdin,
        r#"{{"id":"before","cmd":"refs","target":"dead_private_fn","explain":true}}"#
    )
    .unwrap();
    stdin.flush().unwrap();
    let mut line1 = String::new();
    reader.read_line(&mut line1).unwrap();
    let b1: Value = serde_json::from_str(line1.trim()).unwrap();
    assert_eq!(b1["id"], "before");
    assert_eq!(b1["fresh"], true, "{line1}");
    assert_eq!(b1["safe_to_assume_unused"], true, "{line1}");

    // Mutate src/main.rs to add a real call to `dead_private_fn()` while batch is still open!
    let mut mutated = main_rs.to_owned();
    mutated.push_str("\npub fn newly_added_caller() -> u32 { dead_private_fn() }\n");
    fs::write(&main_path, mutated).unwrap();

    writeln!(
        stdin,
        r#"{{"id":"after","cmd":"refs","target":"dead_private_fn","explain":true}}"#
    )
    .unwrap();
    stdin.flush().unwrap();
    drop(stdin);
    let mut line2 = String::new();
    reader.read_line(&mut line2).unwrap();
    let status = child.wait().unwrap();
    assert!(status.success());
    let b2: Value = serde_json::from_str(line2.trim()).unwrap();
    assert_eq!(b2["id"], "after");
    assert_eq!(
        b2["fresh"], false,
        "mid-batch edit must flip fresh=false: {line2}"
    );
    assert_eq!(
        b2["safe_to_assume_unused"], false,
        "mid-batch edit must revoke safe_to_assume_unused: {line2}"
    );
    assert!(
        b2["audit_blockers"]
            .as_array()
            .unwrap()
            .iter()
            .any(|b| b == "stale_index"),
        "{line2}"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn semantic_diff_adversarial_freshness_shards_rebind_and_budget_regressions() {
    let root = fresh_temp_dir("semantic-diff-adv");
    let base_ws = root.join("base_ws");
    let head_ws = root.join("head_ws");
    let shards = root.join("shards");
    fs::create_dir_all(base_ws.join("src")).unwrap();
    fs::create_dir_all(head_ws.join("src")).unwrap();
    fs::create_dir_all(&shards).unwrap();

    let manifest = r#"[package]
name = "sdiff_adv"
version = "0.1.0"
edition = "2024"
"#;
    fs::write(base_ws.join("Cargo.toml"), manifest).unwrap();
    fs::write(head_ws.join("Cargo.toml"), manifest).unwrap();

    // Base:
    // - Two sibling enums sharing variant name `Group` with field `items` (tests full owner chain -> 0 ambiguity!).
    // - `use a::run;` in `caller_mod` -> calls `run()` (tests P1-6 import-driven rebind!).
    // - Two unrelated functions `fa` and `fb` that will swap order in `head` (tests P1-7 no cross-fn false rebind!).
    // - `impl<T: Copy> Marker for Wrap<T>` (tests P1-10 generic bound change detection!).
    fs::write(
        base_ws.join("src/lib.rs"),
        r#"pub enum E1 {
    Group { items: u8 },
}

pub enum E2 {
    Group { items: u8 },
}

pub mod a {
    pub fn run() -> u32 { 1 }
}

pub mod b {
    pub fn run() -> u32 { 2 }
}

pub mod caller_mod {
    use crate::a::run;
    pub fn call_imported() -> u32 {
        run()
    }
}

pub struct A;
impl A { pub fn step(&self) -> u32 { 1 } }
pub struct B;
impl B { pub fn step(&self) -> u32 { 2 } }

pub fn fa(x: &A) -> u32 {
    x.step()
}

pub fn fb(x: &B) -> u32 {
    x.step()
}

pub trait Marker {}
pub struct Wrap<T>(pub T);
impl<T: Copy> Marker for Wrap<T> {}
"#,
    )
    .unwrap();

    // Head:
    // - Switches `use crate::a::run;` -> `use crate::b::run;` (NO new fn added/removed!).
    // - Swaps `fa` and `fb` positions AND adds unrelated `C::step` to seed `step`.
    // - Changes `impl<T: Copy> Marker` -> `impl<T: Clone> Marker`.
    fs::write(
        head_ws.join("src/lib.rs"),
        r#"pub enum E1 {
    Group { items: u8 },
}

pub enum E2 {
    Group { items: u8 },
}

pub mod a {
    pub fn run() -> u32 { 1 }
}

pub mod b {
    pub fn run() -> u32 { 2 }
}

pub mod caller_mod {
    use crate::b::run;
    pub fn call_imported() -> u32 {
        run()
    }
}

pub struct A;
impl A { pub fn step(&self) -> u32 { 1 } }
pub struct B;
impl B { pub fn step(&self) -> u32 { 2 } }
pub struct C;
impl C { pub fn step(&self) -> u32 { 3 } }

pub fn fb(x: &B) -> u32 {
    x.step()
}

pub fn fa(x: &A) -> u32 {
    x.step()
}

pub trait Marker {}
pub struct Wrap<T>(pub T);
impl<T: Clone> Marker for Wrap<T> {}
"#,
    )
    .unwrap();

    let shards_s = shards.to_string_lossy().into_owned();
    let (c1, _, e1) = run_rsym(&base_ws, &["--cache-dir", &shards_s, "index", "--no-std"]);
    assert_eq!(c1, 0, "base index failed: {e1}");
    let (c2, _, e2) = run_rsym(&head_ws, &["--cache-dir", &shards_s, "index", "--no-std"]);
    assert_eq!(c2, 0, "head index failed: {e2}");

    let base_arg = base_ws.to_string_lossy().into_owned();
    let head_arg = head_ws.to_string_lossy().into_owned();

    // 1. Fresh diff verifies: 0 false ambiguous_mappings, import-driven rebind detected,
    //    NO false cross-fn rebinding for swapped `fa`/`fb`, and generic-bound impl change detected!
    let (c, out, e) = run_rsym(
        &root,
        &[
            "--cache-dir",
            &shards_s,
            "--format",
            "agent",
            "--fresh",
            "check",
            "--max-bytes",
            "0",
            "impact",
            "--between",
            &base_arg,
            &head_arg,
        ],
    );
    assert_eq!(c, 0, "fresh semantic diff failed: {e}");
    let v: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(v["base_fresh"], true, "{out}");
    assert_eq!(v["head_fresh"], true, "{out}");
    assert!(
        v.get("ambiguous_mappings").is_none(),
        "sibling enums with same variant name must NOT collide: {out}"
    );
    let rebinds = v["rebound_calls"].as_array().unwrap();
    assert!(
        rebinds.iter().any(|r| {
            r["ident"] == "run"
                && r["base_target"]
                    .as_str()
                    .is_some_and(|s| s.contains("a::run"))
                && r["head_target"]
                    .as_str()
                    .is_some_and(|s| s.contains("b::run"))
        }),
        "import-driven rebind `a::run` -> `b::run` must be detected: {out}"
    );
    assert!(
        !rebinds.iter().any(|r| r["ident"] == "step"),
        "swapped `fa`/`fb` functions must NOT produce fictitious cross-function rebinds: {out}"
    );
    let impls = v["impl_changes"].as_array().unwrap();
    assert!(
        impls.iter().any(|ic| ic["change"] == "removed"
            && ic["sig"].as_str().is_some_and(|s| s.contains("Copy")))
            && impls.iter().any(|ic| ic["change"] == "added"
                && ic["sig"].as_str().is_some_and(|s| s.contains("Clone"))),
        "generic bound impl change `Copy` -> `Clone` must be detected: {out}"
    );

    // 2. P1-9: `--max-ms 0` stops early with explicit compute_budget_time_exceeded & complete=false.
    let (c, out_ms, e) = run_rsym(
        &root,
        &[
            "--cache-dir",
            &shards_s,
            "--format",
            "agent",
            "--fresh",
            "check",
            "--max-bytes",
            "0",
            "impact",
            "--between",
            &base_arg,
            &head_arg,
            "--max-ms",
            "0",
        ],
    );
    assert_eq!(c, 0, "max-ms 0 diff failed: {e}");
    let vms: Value = serde_json::from_str(out_ms.trim()).unwrap();
    assert_eq!(vms["truncated"], true, "{out_ms}");
    assert_eq!(vms["complete"], false, "{out_ms}");
    assert_eq!(
        vms["truncation_reason"], "compute_budget_time_exceeded",
        "{out_ms}"
    );

    // 3. P1-4: Modifying `head_ws/src/lib.rs` makes `--fresh check` fail with exit 4!
    let mut head_src = fs::read_to_string(head_ws.join("src/lib.rs")).unwrap();
    head_src.push_str("\n// stale edit\n");
    fs::write(head_ws.join("src/lib.rs"), head_src).unwrap();
    let (c_stale, out_stale, _) = run_rsym(
        &root,
        &[
            "--cache-dir",
            &shards_s,
            "--format",
            "agent",
            "--fresh",
            "check",
            "impact",
            "--between",
            &base_arg,
            &head_arg,
        ],
    );
    assert_eq!(
        c_stale, 4,
        "stale head must fail under --fresh check: {out_stale}"
    );

    // 4. P1-5: Deleting `head`'s workspace shard under `--fresh allow` MUST NOT fabricate removals!
    let head_shards_dir = head_ws.join(".rsym/f1-s1/shards");
    for ent in fs::read_dir(&head_shards_dir).unwrap().flatten() {
        if ent.path().extension().and_then(|s| s.to_str()) == Some("ridx") {
            let _ = fs::remove_file(ent.path());
        }
    }
    let (c_ms, out_mshard, e_ms) = run_rsym(
        &root,
        &[
            "--cache-dir",
            &shards_s,
            "--format",
            "agent",
            "--fresh",
            "allow",
            "--max-bytes",
            "0",
            "impact",
            "--between",
            &base_arg,
            &head_arg,
        ],
    );
    assert_eq!(c_ms, 0, "missing shard allow diff failed: {e_ms}");
    let vm: Value = serde_json::from_str(out_mshard.trim()).unwrap();
    assert_eq!(vm["complete"], false, "{out_mshard}");
    assert_eq!(
        vm["removed_defs"].as_array().unwrap().len(),
        0,
        "missing head shard must NOT fabricate removed_defs: {out_mshard}"
    );
    assert!(
        vm["incomplete"].as_array().unwrap().iter().any(|s| s
            .as_str()
            .is_some_and(|t| t.starts_with("missing_shard:head:"))),
        "must report missing_shard:head:<crate> in incomplete: {out_mshard}"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn refs_explain_round2_false_safe_and_edge_case_regressions() {
    let root = fresh_temp_dir("refs-explain-r2");
    let ws = root.join("ws");
    let shards = root.join("shards");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::create_dir_all(&shards).unwrap();

    fs::write(
        ws.join("Cargo.toml"),
        r#"[package]
name = "explain_r2"
version = "0.1.0"
edition = "2024"
"#,
    )
    .unwrap();

    // Note: includes char literals `'"'`, `b'"'`, `'['`, `']'` before attributes/strings to
    // prove string/attribute auditing is immune to char-literal quote confusion, plus Unicode
    // U+0085 whitespace after `::`, `{:0padw$}`, and Unicode `{:宽$}` (no UTF-8 panic!).
    let lib_rs = concat!(
        "const FMT_ONLY_MSG: &str = \"missing rust-src\";\n",
        "\n",
        "fn char_literal_decoy() -> (char, u8, char, char) {\n",
        "    ('\"', b'\"', '[', ']')\n",
        "}\n",
        "\n",
        "pub fn emit_fmt_only() {\n",
        "    eprintln!(\"{FMT_ONLY_MSG}\");\n",
        "}\n",
        "\n",
        "fn is_zero_cb(v: &u32) -> bool {\n",
        "    *v == 0\n",
        "}\n",
        "\n",
        "pub struct SerdeHost {\n",
        "    #[serde(default, skip_serializing_if = \"is_zero_cb\")]\n",
        "    pub count: u32,\n",
        "    #[serde(skip_serializing_if = \"CfgHelper::skip_field\")]\n",
        "    pub flag: bool,\n",
        "}\n",
        "\n",
        "pub struct CfgHelper;\n",
        "impl CfgHelper {\n",
        "    fn skip_field(v: &bool) -> bool {\n",
        "        !*v\n",
        "    }\n",
        "}\n",
        "\n",
        "#[ test ]\n",
        "fn spaced_attr_test() {}\n",
        "\n",
        "#[unsafe(no_mangle)]\n",
        "pub extern fn bare_extern_hook() {}\n",
        "\n",
        "pub struct U85Fac;\n",
        "impl U85Fac {\n",
        "    pub fn make_u85() -> u32 {\n",
        "        1\n",
        "    }\n",
        "}\n",
        "\n",
        "pub fn call_u85() -> u32 {\n",
        "    U85Fac::\u{0085}make_u85()\n",
        "}\n",
        "\n",
        "pub fn local_fmt_edges() -> (String, String) {\n",
        "    let padw = 4usize;\n",
        "    let s1 = format!(\"{:0padw$}\", 1);\n",
        "    let 宽 = 4usize;\n",
        "    let s2 = format!(\"{:宽$}\", 2);\n",
        "    (s1, s2)\n",
        "}\n",
        "\n",
        "pub struct OwnerRec {\n",
        "    pub val: u8,\n",
        "}\n",
        "type OwnerAlias = OwnerRec;\n",
        "impl OwnerAlias {\n",
        "    pub fn mk() -> Self {\n",
        "        Self { val: 1 }\n",
        "    }\n",
        "}\n",
        "\n",
        "pub struct AssocTarget;\n",
        "impl AssocTarget {\n",
        "    pub fn build_it() -> u32 {\n",
        "        9\n",
        "    }\n",
        "}\n",
        "\n",
        "pub fn call_via_local_assoc_alias() -> u32 {\n",
        "    type LocalAssoc = AssocTarget;\n",
        "    LocalAssoc::build_it()\n",
        "}\n",
    );
    fs::write(ws.join("src/lib.rs"), lib_rs).unwrap();

    let shards_s = shards.to_string_lossy().into_owned();
    let (c, _, e) = run_rsym(&ws, &["--cache-dir", &shards_s, "index", "--no-std"]);
    assert_eq!(c, 0, "index failed: {e}");

    let pos_of = |needle: &str, col_delta: usize| -> String {
        let idx = lib_rs.find(needle).expect(needle) + col_delta;
        let prefix = &lib_rs[..idx];
        let line = prefix.bytes().filter(|&b| b == b'\n').count() + 1;
        let col = prefix.rsplit('\n').next().unwrap().len() + 1;
        format!("src/lib.rs:{line}:{col}")
    };

    // 1. Live P0 class: implicit format capture `{FMT_ONLY_MSG}`.
    let (c, out, e) = run_rsym(
        &ws,
        &[
            "--cache-dir",
            &shards_s,
            "--format",
            "agent",
            "--fresh",
            "check",
            "refs",
            &pos_of("const FMT_ONLY_MSG", "const ".len()),
            "--explain",
        ],
    );
    assert_eq!(c, 0, "FMT_ONLY_MSG failed: {e}");
    let v: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(v["safe_to_assume_unused"], false, "{out}");
    assert!(
        v["unverified_sites"]
            .as_array()
            .unwrap()
            .iter()
            .any(|s| s["reason"] == "format_string_reference_candidate"),
        "{out}"
    );

    // 2. Live P0 class: serde attribute callbacks (`is_zero_cb` and `CfgHelper::skip_field`).
    for sym in ["is_zero_cb", "CfgHelper::skip_field"] {
        let (c, out, e) = run_rsym(
            &ws,
            &[
                "--cache-dir",
                &shards_s,
                "--format",
                "agent",
                "--fresh",
                "check",
                "refs",
                sym,
                "--explain",
            ],
        );
        assert_eq!(c, 0, "{sym} failed: {e}");
        let v: Value = serde_json::from_str(out.trim()).unwrap();
        assert_eq!(v["safe_to_assume_unused"], false, "{sym}: {out}");
        assert!(
            v["unverified_sites"]
                .as_array()
                .unwrap()
                .iter()
                .any(|s| s["reason"] == "attr_string_reference_candidate"),
            "{sym}: {out}"
        );
    }

    // 3. P0-2: `#[ test ]` and `#[unsafe(no_mangle)] pub extern fn`.
    for (sym, expected_blocker) in [
        ("spaced_attr_test", "compiler_or_ffi_entry_point"),
        ("bare_extern_hook", "ffi_or_abi_entry_point"),
    ] {
        let (c, out, e) = run_rsym(
            &ws,
            &[
                "--cache-dir",
                &shards_s,
                "--format",
                "agent",
                "--fresh",
                "check",
                "refs",
                sym,
                "--explain",
            ],
        );
        assert_eq!(c, 0, "{sym} failed: {e}");
        let v: Value = serde_json::from_str(out.trim()).unwrap();
        assert_eq!(v["safe_to_assume_unused"], false, "{sym}: {out}");
        assert!(
            v["audit_blockers"]
                .as_array()
                .unwrap()
                .iter()
                .any(|b| b == expected_blocker),
            "{sym}: {out}"
        );
    }

    // 4. P0-3: Unicode U+0085 whitespace after `::`.
    let (c, out, e) = run_rsym(
        &ws,
        &[
            "--cache-dir",
            &shards_s,
            "--format",
            "agent",
            "--fresh",
            "check",
            "refs",
            "U85Fac::make_u85",
            "--explain",
        ],
    );
    assert_eq!(c, 0, "U85Fac::make_u85 failed: {e}");
    let v: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(v["safe_to_assume_unused"], false, "{out}");
    assert!(
        v["coverage"]["verified"].as_u64().unwrap_or(0) >= 1,
        "{out}"
    );

    // 5. P0-4: `{:0padw$}` and Unicode `{:宽$}` (must not panic and must find capture!).
    for (label, needle) in [("padw", "let padw = 4usize;"), ("宽", "let 宽 = 4usize;")] {
        let (c, out, e) = run_rsym(
            &ws,
            &[
                "--cache-dir",
                &shards_s,
                "--format",
                "agent",
                "--fresh",
                "check",
                "refs",
                &pos_of(needle, "let ".len()),
                "--explain",
            ],
        );
        assert_eq!(c, 0, "{label} failed: {e}");
        let v: Value = serde_json::from_str(out.trim()).unwrap();
        assert_eq!(v["safe_to_assume_unused"], false, "{label}: {out}");
        assert!(
            v["coverage"]["verified"].as_u64().unwrap_or(0) >= 1,
            "{label}: {out}"
        );
    }

    // 6. P0-5: `impl OwnerAlias { Self { val: 1 } }` and `LocalAssoc::build_it()`.
    let (c, out, e) = run_rsym(
        &ws,
        &[
            "--cache-dir",
            &shards_s,
            "--format",
            "agent",
            "--fresh",
            "check",
            "refs",
            &pos_of("pub val: u8,", "pub ".len()),
            "--explain",
        ],
    );
    assert_eq!(c, 0, "OwnerRec::val failed: {e}");
    let v: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(v["safe_to_assume_unused"], false, "{out}");
    assert!(
        v["coverage"]["verified"].as_u64().unwrap_or(0) >= 1,
        "{out}"
    );

    let (c, out, e) = run_rsym(
        &ws,
        &[
            "--cache-dir",
            &shards_s,
            "--format",
            "agent",
            "--fresh",
            "check",
            "refs",
            "AssocTarget::build_it",
            "--explain",
        ],
    );
    assert_eq!(c, 0, "AssocTarget::build_it failed: {e}");
    let v: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(v["safe_to_assume_unused"], false, "{out}");
    assert!(
        v["coverage"]["unverified"].as_u64().unwrap_or(0) >= 1,
        "local alias assoc call must be unverified, not silently rejected: {out}"
    );
    assert!(
        v["unverified_sites"]
            .as_array()
            .unwrap()
            .iter()
            .any(|s| s["reason"] == "path_type_unresolved"),
        "{out}"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn semantic_diff_round2_p1_regressions() {
    let root = fresh_temp_dir("semantic-diff-r2");
    let base_ws = root.join("base_ws");
    let head_ws = root.join("head_ws");
    let shards = root.join("shards");
    fs::create_dir_all(base_ws.join("src")).unwrap();
    fs::create_dir_all(head_ws.join("src")).unwrap();
    fs::create_dir_all(&shards).unwrap();

    let manifest = r#"[package]
name = "sdiff_r2"
version = "0.1.0"
edition = "2024"
"#;
    fs::write(base_ws.join("Cargo.toml"), manifest).unwrap();
    fs::write(head_ws.join("Cargo.toml"), manifest).unwrap();

    // Build 18 callers for `many_called_removed` (exceeds DEFAULT_REFS_PER_REMOVED=16) so P1-8
    // caller-cap propagation into top-level `complete=false` / `truncated=true` is tested directly!
    let mut many_callers = String::new();
    for i in 0..18 {
        many_callers.push_str(&format!(
            "pub fn caller_{i}() -> u32 {{ many_called_removed() }}\n"
        ));
    }

    let base_lib = format!(
        r#"pub struct A;
impl A {{
    pub fn run(&self) -> u32 {{ 1 }}
}}
pub struct B;
impl B {{
    pub fn run(&self) -> u32 {{ 2 }}
}}

pub fn rebind_via_binding() -> u32 {{
    let x = A;
    x.run()
}}

pub mod fa {{
    pub fn pick<T>() -> u32 {{ 1 }}
}}
pub mod fb {{
    pub fn pick<T>() -> u32 {{ 2 }}
}}
pub mod fn_val_mod {{
    use crate::fa::pick;
    pub fn take_fn_ptr() -> fn() -> u32 {{
        let f = pick::<u8>;
        f
    }}
}}

pub fn tup_sig() -> (u8) {{
    1
}}

pub fn many_called_removed() -> u32 {{
    7
}}
{many_callers}
pub fn shifted_dup_calls(a: &A) -> u32 {{
    let _ = a.run();
    let _ = a.run();
    1
}}
"#
    );

    let head_lib = r#"pub struct A;
impl A {
    pub fn run(&self) -> u32 { 1 }
}
pub struct B;
impl B {
    pub fn run(&self) -> u32 { 2 }
}

pub fn rebind_via_binding() -> u32 {
    let x = B;
    x.run()
}

pub mod fa {
    pub fn pick<T>() -> u32 { 1 }
}
pub mod fb {
    pub fn pick<T>() -> u32 { 2 }
}
pub mod fn_val_mod {
    use crate::fb::pick;
    pub fn take_fn_ptr() -> fn() -> u32 {
        let f = pick::<u8>;
        f
    }
}

pub fn tup_sig() -> (u8,) {
    (1,)
}

pub fn shifted_dup_calls(a: &A) -> u32 {
    // shift lines by 1
    let _ = a.run();
    let _ = a.run();
    1
}
"#;

    fs::write(base_ws.join("src/lib.rs"), &base_lib).unwrap();
    fs::write(head_ws.join("src/lib.rs"), head_lib).unwrap();

    let shards_s = shards.to_string_lossy().into_owned();
    let (c1, _, e1) = run_rsym(&base_ws, &["--cache-dir", &shards_s, "index", "--no-std"]);
    assert_eq!(c1, 0, "base index failed: {e1}");
    let (c2, _, e2) = run_rsym(&head_ws, &["--cache-dir", &shards_s, "index", "--no-std"]);
    assert_eq!(c2, 0, "head index failed: {e2}");

    let base_arg = base_ws.to_string_lossy().into_owned();
    let head_arg = head_ws.to_string_lossy().into_owned();

    // 1. P1-6, P1-7, P1-8, P1-10 on fresh diff.
    let (c, out, e) = run_rsym(
        &root,
        &[
            "--cache-dir",
            &shards_s,
            "--format",
            "agent",
            "--fresh",
            "check",
            "--max-bytes",
            "0",
            "impact",
            "--between",
            &base_arg,
            &head_arg,
        ],
    );
    assert_eq!(c, 0, "fresh r2 diff failed: {e}");
    let v: Value = serde_json::from_str(out.trim()).unwrap();

    // P1-6: `let x = A` -> `let x = B` rebinds unchanged `x.run()`.
    let rebinds = v["rebound_calls"].as_array().unwrap();
    assert!(
        rebinds.iter().any(|r| {
            r["ident"] == "run"
                && r["base_target"]
                    .as_str()
                    .is_some_and(|s| s.contains("impl A"))
                && r["head_target"]
                    .as_str()
                    .is_some_and(|s| s.contains("impl B"))
        }),
        "P1-6: let x = A -> B must detect rebound x.run(): {out}"
    );

    // P1-7: `let f = pick::<u8>;` is a function-item value, NOT a call!
    assert!(
        !rebinds.iter().any(|r| r["ident"] == "pick"),
        "P1-7: non-call `pick::<u8>;` must NOT be reported as a rebound call: {out}"
    );
    assert!(
        v["incomplete"]
            .as_array()
            .unwrap()
            .iter()
            .any(|x| x == "ambiguous_shifted_line_skipped"),
        "P1-7: repeated identical shifted call lines must record ambiguous_shifted_line_skipped: {out}"
    );

    // P1-10: `(u8)` -> `(u8,)` 1-tuple comma MUST be detected as a signature change!
    let sigs = v["signature_changed"].as_array().unwrap();
    assert!(
        sigs.iter()
            .any(|s| s["path"].as_str().is_some_and(|p| p.ends_with("::tup_sig"))),
        "P1-10: `(u8)` -> `(u8,)` must be reported in signature_changed: {out}"
    );

    // P1-8: 18 callers on `many_called_removed` caps callers at 16 AND marks top-level
    // `truncated: true`, `complete: false`, and `"callers_capped"` in `incomplete`!
    assert_eq!(v["truncated"], true, "P1-8: {out}");
    assert_eq!(v["complete"], false, "P1-8: {out}");
    assert!(
        v["incomplete"]
            .as_array()
            .unwrap()
            .iter()
            .any(|x| x == "callers_capped"),
        "P1-8: missing callers_capped: {out}"
    );

    // 2. P1-4: Nonexistent `--cache-dir` MUST fail with exit 4 under `--fresh check`, and
    //    report `base_fresh: false, head_fresh: false, complete: false` under `--fresh allow`!
    let bogus_cache = root
        .join("nonexistent-shards-dir")
        .to_string_lossy()
        .into_owned();
    let (c_bogus, out_bogus, _) = run_rsym(
        &root,
        &[
            "--cache-dir",
            &bogus_cache,
            "--format",
            "agent",
            "--fresh",
            "check",
            "impact",
            "--between",
            &base_arg,
            &head_arg,
        ],
    );
    assert_eq!(
        c_bogus, 4,
        "P1-4: nonexistent --cache-dir must fail --fresh check with exit 4: {out_bogus}"
    );

    let (c_bogus_a, out_bogus_a, e_ba) = run_rsym(
        &root,
        &[
            "--cache-dir",
            &bogus_cache,
            "--format",
            "agent",
            "--fresh",
            "allow",
            "--max-bytes",
            "0",
            "impact",
            "--between",
            &base_arg,
            &head_arg,
        ],
    );
    assert_eq!(c_bogus_a, 0, "allow bogus cache failed: {e_ba}");
    let vba: Value = serde_json::from_str(out_bogus_a.trim()).unwrap();
    assert_eq!(vba["base_fresh"], false, "{out_bogus_a}");
    assert_eq!(vba["head_fresh"], false, "{out_bogus_a}");
    assert_eq!(vba["complete"], false, "{out_bogus_a}");

    // 3. P1-4: Stale distinct `base_ws` suppresses base live-source enrichment under `--fresh allow`!
    let mut dirty_base = base_lib;
    dirty_base.push_str("\n// stale base edit\n");
    fs::write(base_ws.join("src/lib.rs"), dirty_base).unwrap();
    let (c_sb, out_sb, e_sb) = run_rsym(
        &root,
        &[
            "--cache-dir",
            &shards_s,
            "--format",
            "agent",
            "--fresh",
            "allow",
            "--max-bytes",
            "0",
            "impact",
            "--between",
            &base_arg,
            &head_arg,
        ],
    );
    assert_eq!(c_sb, 0, "stale base allow failed: {e_sb}");
    let vsb: Value = serde_json::from_str(out_sb.trim()).unwrap();
    assert_eq!(vsb["base_fresh"], false, "{out_sb}");
    assert_eq!(vsb["head_fresh"], true, "{out_sb}");
    assert_eq!(vsb["complete"], false, "{out_sb}");
    assert!(
        vsb["incomplete"]
            .as_array()
            .unwrap()
            .iter()
            .any(|x| x == "base_live_source_skipped_stale"),
        "P1-4: stale base distinct root must suppress live-source enrichment: {out_sb}"
    );
    let rem = vsb["removed_defs"]
        .as_array()
        .unwrap()
        .iter()
        .find(|d| {
            d["path"]
                .as_str()
                .is_some_and(|p| p.ends_with("::many_called_removed"))
        })
        .unwrap();
    assert!(
        rem.get("orig_refs").is_none(),
        "P1-4: stale base must NOT fabricate orig_refs from stale disk offsets: {rem}"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn refs_explain_and_semantic_diff_round3_regressions() {
    let root = fresh_temp_dir("round3-regressions");
    let base_ws = root.join("base_ws");
    let head_ws = root.join("head_ws");
    let shards = root.join("shards");
    fs::create_dir_all(base_ws.join("src")).unwrap();
    fs::create_dir_all(head_ws.join("src")).unwrap();
    fs::create_dir_all(&shards).unwrap();

    let manifest = r#"[package]
name = "r3_demo"
version = "0.1.0"
edition = "2024"
"#;
    fs::write(base_ws.join("Cargo.toml"), manifest).unwrap();
    fs::write(head_ws.join("Cargo.toml"), manifest).unwrap();

    let base_lib = concat!(
        "mod hex32 {\n",
        "    pub fn serialize() -> u32 { 1 }\n",
        "    pub fn deserialize() -> u32 { 2 }\n",
        "}\n",
        "\n",
        "pub struct Plan {\n",
        "    #[serde(with = \"hex32\")]\n",
        "    pub hash: [u8; 32],\n",
        "}\n",
        "\n",
        "#[derive(Default)]\n",
        "pub enum Mode {\n",
        "    #[default]\n",
        "    Idle,\n",
        "    Busy,\n",
        "}\n",
        "\n",
        "pub fn cfg_local_demo() -> u32 {\n",
        "    #[cfg(all())]\n",
        "    let active_v = 10u32;\n",
        "    #[cfg(any())]\n",
        "    let active_v = 20u32;\n",
        "    #[cfg(any())]\n",
        "    let other_plat = 30u32;\n",
        "    #[cfg(any())]\n",
        "    let _ = other_plat;\n",
        "    active_v + 1\n",
        "}\n",
        "\n",
        "#[test /* marker */]\n",
        "fn comment_in_test_attr() {}\n",
        "\n",
        "#[cfg_attr(all(), test)]\n",
        "fn cfg_attr_test_fn() {}\n",
        "\n",
        "pub struct U200EFac;\n",
        "impl U200EFac {\n",
        "    pub fn make_u200e() -> u32 { 1 }\n",
        "}\n",
        "pub fn call_u200e() -> u32 {\n",
        "    U200EFac::\u{200E}make_u200e()\n",
        "}\n",
        "\n",
        "pub struct SelfAliasTarget;\n",
        "impl SelfAliasTarget {\n",
        "    pub fn build_self() -> u32 { 1 }\n",
        "}\n",
        "type AliasToTarget = SelfAliasTarget;\n",
        "impl AliasToTarget {\n",
        "    pub fn via_self() -> u32 {\n",
        "        Self::build_self()\n",
        "    }\n",
        "}\n",
        "\n",
        "pub struct A;\n",
        "impl A { pub fn run(&self) -> u32 { 1 } }\n",
        "pub struct B;\n",
        "impl B { pub fn run(&self) -> u32 { 2 } }\n",
        "pub type TargetAlias = A;\n",
        "pub fn call_via_type_alias(x: &TargetAlias) -> u32 {\n",
        "    x.run()\n",
        "}\n",
        "\n",
        "pub mod fa { pub fn pick<T>() -> u32 { 1 } }\n",
        "pub mod fb { pub fn pick<T>() -> u32 { 2 } }\n",
        "pub mod arrow_tf {\n",
        "    use crate::fa::pick;\n",
        "    pub fn invoke() -> u32 {\n",
        "        pick::<fn() -> u8>()\n",
        "    }\n",
        "}\n",
        "\n",
        "pub fn generic_one_tuple() -> (Result<u8, u16>) {\n",
        "    Ok(1)\n",
        "}\n",
    );

    // Head:
    // - Removes `hex32::serialize` (tests NEW P1-A: must NOT report `orig_refs: 0`!)
    // - Changes `type TargetAlias = A` -> `B` (tests P1-6!)
    // - Changes `use crate::fa::pick` -> `fb::pick` on `pick::<fn() -> u8>()` (tests P1-7!)
    // - Changes `(Result<u8, u16>)` -> `(Result<u8, u16>,)` (tests P1-10!)
    let head_lib = r#"pub struct Plan {
    pub hash: [u8; 32],
}

pub struct A;
impl A { pub fn run(&self) -> u32 { 1 } }
pub struct B;
impl B { pub fn run(&self) -> u32 { 2 } }
pub type TargetAlias = B;
pub fn call_via_type_alias(x: &TargetAlias) -> u32 {
    x.run()
}

pub mod fa { pub fn pick<T>() -> u32 { 1 } }
pub mod fb { pub fn pick<T>() -> u32 { 2 } }
pub mod arrow_tf {
    use crate::fb::pick;
    pub fn invoke() -> u32 {
        pick::<fn() -> u8>()
    }
}

pub fn generic_one_tuple() -> (Result<u8, u16>,) {
    (Ok(1),)
}
"#;

    fs::write(base_ws.join("src/lib.rs"), base_lib).unwrap();
    fs::write(head_ws.join("src/lib.rs"), head_lib).unwrap();

    let shards_s = shards.to_string_lossy().into_owned();
    let (c1, _, e1) = run_rsym(&base_ws, &["--cache-dir", &shards_s, "index", "--no-std"]);
    assert_eq!(c1, 0, "base index failed: {e1}");
    let (c2, _, e2) = run_rsym(&head_ws, &["--cache-dir", &shards_s, "index", "--no-std"]);
    assert_eq!(c2, 0, "head index failed: {e2}");

    let pos_of = |needle: &str, col_delta: usize| -> String {
        let idx = base_lib.find(needle).expect(needle) + col_delta;
        let prefix = &base_lib[..idx];
        let line = prefix.bytes().filter(|&b| b == b'\n').count() + 1;
        let col = prefix.rsplit('\n').next().unwrap().len() + 1;
        format!("src/lib.rs:{line}:{col}")
    };

    // NEW P0-A: Serde `#[serde(with = "hex32")]` module callbacks (`serialize` & `deserialize`).
    for sym in ["hex32::serialize", "hex32::deserialize"] {
        let (c, out, e) = run_rsym(
            &base_ws,
            &[
                "--cache-dir",
                &shards_s,
                "--format",
                "agent",
                "--fresh",
                "check",
                "refs",
                sym,
                "--explain",
            ],
        );
        assert_eq!(c, 0, "{sym} failed: {e}");
        let v: Value = serde_json::from_str(out.trim()).unwrap();
        assert_eq!(v["safe_to_assume_unused"], false, "{sym}: {out}");
        assert!(
            v["unverified_sites"]
                .as_array()
                .unwrap()
                .iter()
                .any(|s| s["reason"] == "attr_string_reference_candidate"),
            "{sym}: {out}"
        );
    }

    // NEW P0-B: `#[default]` enum variant (`Mode::Idle`).
    let (c, out, e) = run_rsym(
        &base_ws,
        &[
            "--cache-dir",
            &shards_s,
            "--format",
            "agent",
            "--fresh",
            "check",
            "refs",
            &pos_of("    Idle,", 4),
            "--explain",
        ],
    );
    assert_eq!(c, 0, "Mode::Idle failed: {e}");
    let v: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(v["safe_to_assume_unused"], false, "{out}");
    assert!(
        v["audit_blockers"]
            .as_array()
            .unwrap()
            .iter()
            .any(|b| b == "implicit_derive_variant"),
        "{out}"
    );

    // NEW P0-C: Active `#[cfg(all())] let active_v = 10u32;` MUST find its use (not shadowed by
    // inactive `#[cfg(any())] let active_v = 20u32;`), and the inactive decl MUST refuse safe!
    let (c, out, e) = run_rsym(
        &base_ws,
        &[
            "--cache-dir",
            &shards_s,
            "--format",
            "agent",
            "--fresh",
            "check",
            "refs",
            &pos_of("let active_v = 10u32;", 4),
            "--explain",
        ],
    );
    assert_eq!(c, 0, "active cfg local failed: {e}");
    let v: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(v["safe_to_assume_unused"], false, "{out}");
    assert_eq!(
        v["coverage"]["verified"], 1,
        "active #[cfg] local must find its real use: {out}"
    );

    let (c, out, e) = run_rsym(
        &base_ws,
        &[
            "--cache-dir",
            &shards_s,
            "--format",
            "agent",
            "--fresh",
            "check",
            "refs",
            &pos_of("let active_v = 20u32;", 4),
            "--explain",
        ],
    );
    assert_eq!(c, 0, "inactive cfg local failed: {e}");
    let v: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(v["safe_to_assume_unused"], false, "{out}");

    let (c, out, e) = run_rsym(
        &base_ws,
        &[
            "--cache-dir",
            &shards_s,
            "--format",
            "agent",
            "--fresh",
            "check",
            "refs",
            &pos_of("let other_plat = 30u32;", 4),
            "--explain",
        ],
    );
    assert_eq!(c, 0, "other_plat cfg local failed: {e}");
    let v: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(v["safe_to_assume_unused"], false, "{out}");
    assert!(
        v["audit_blockers"]
            .as_array()
            .unwrap()
            .iter()
            .any(|b| b == "cfg_gated_local_binding"),
        "{out}"
    );

    // P0-2: `#[test /* marker */]` and `#[cfg_attr(all(), test)]`.
    for sym in ["comment_in_test_attr", "cfg_attr_test_fn"] {
        let (c, out, e) = run_rsym(
            &base_ws,
            &[
                "--cache-dir",
                &shards_s,
                "--format",
                "agent",
                "--fresh",
                "check",
                "refs",
                sym,
                "--explain",
            ],
        );
        assert_eq!(c, 0, "{sym} failed: {e}");
        let v: Value = serde_json::from_str(out.trim()).unwrap();
        assert_eq!(v["safe_to_assume_unused"], false, "{sym}: {out}");
        assert!(
            v["audit_blockers"]
                .as_array()
                .unwrap()
                .iter()
                .any(|b| b == "compiler_or_ffi_entry_point"),
            "{sym}: {out}"
        );
    }

    // P0-3: Unicode U+200E pattern whitespace after `::`.
    let (c, out, e) = run_rsym(
        &base_ws,
        &[
            "--cache-dir",
            &shards_s,
            "--format",
            "agent",
            "--fresh",
            "check",
            "refs",
            "U200EFac::make_u200e",
            "--explain",
        ],
    );
    assert_eq!(c, 0, "U200EFac::make_u200e failed: {e}");
    let v: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(v["safe_to_assume_unused"], false, "{out}");
    assert!(
        v["coverage"]["verified"].as_u64().unwrap_or(0) >= 1,
        "{out}"
    );

    // P0-5: `Self::build_self()` inside `impl AliasToTarget`.
    let (c, out, e) = run_rsym(
        &base_ws,
        &[
            "--cache-dir",
            &shards_s,
            "--format",
            "agent",
            "--fresh",
            "check",
            "refs",
            "SelfAliasTarget::build_self",
            "--explain",
        ],
    );
    assert_eq!(c, 0, "SelfAliasTarget::build_self failed: {e}");
    let v: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(v["safe_to_assume_unused"], false, "{out}");
    assert!(
        v["coverage"]["verified"].as_u64().unwrap_or(0) >= 1,
        "{out}"
    );

    // NEW P1-B: Nonexistent `--cache-dir` with `--fresh check` exits 4 consistently on `refs`!
    let bogus_cache = root.join("missing-cache-r3").to_string_lossy().into_owned();
    let (c_bad, out_bad, _) = run_rsym(
        &base_ws,
        &[
            "--cache-dir",
            &bogus_cache,
            "--format",
            "agent",
            "--fresh",
            "check",
            "refs",
            "hex32::serialize",
            "--explain",
        ],
    );
    assert_eq!(
        c_bad, 4,
        "NEW P1-B: nonexistent --cache-dir must fail refs --fresh check with exit 4: {out_bad}"
    );

    // Semantic diff Round 3 regressions: P1-5/NEW P1-A, P1-6 (type alias), P1-7 (`fn() -> u8`), P1-10 (`(Result<u8, u16>,)`).
    let base_arg = base_ws.to_string_lossy().into_owned();
    let head_arg = head_ws.to_string_lossy().into_owned();
    let (c, out, e) = run_rsym(
        &root,
        &[
            "--cache-dir",
            &shards_s,
            "--format",
            "agent",
            "--fresh",
            "check",
            "--max-bytes",
            "0",
            "impact",
            "--between",
            &base_arg,
            &head_arg,
        ],
    );
    assert_eq!(c, 0, "r3 semantic diff failed: {e}");
    let v: Value = serde_json::from_str(out.trim()).unwrap();

    // NEW P1-A: removed `hex32::serialize` must NOT report `orig_refs: 0`!
    let hex_ser = v["removed_defs"]
        .as_array()
        .unwrap()
        .iter()
        .find(|d| {
            d["path"]
                .as_str()
                .is_some_and(|p| p.ends_with("hex32::serialize"))
        })
        .unwrap_or_else(|| panic!("missing removed hex32::serialize: {out}"));
    assert!(
        hex_ser.get("orig_refs").is_none(),
        "NEW P1-A: Serde helper must NOT show numeric orig_refs=0: {hex_ser}"
    );
    assert_eq!(hex_ser["callers_truncated"], true, "{hex_ser}");

    // P1-6: `type TargetAlias = A` -> `B` rebinds unchanged `x.run()` inside `call_via_type_alias`.
    let rebinds = v["rebound_calls"].as_array().unwrap();
    assert!(
        rebinds.iter().any(|r| {
            r["ident"] == "run"
                && r["base_target"]
                    .as_str()
                    .is_some_and(|s| s.contains("impl A"))
                && r["head_target"]
                    .as_str()
                    .is_some_and(|s| s.contains("impl B"))
        }),
        "P1-6: type alias change must detect rebound x.run(): {out}"
    );

    // P1-7: `pick::<fn() -> u8>()` MUST be recognized as a call and detected as rebound!
    assert!(
        rebinds.iter().any(|r| {
            r["ident"] == "pick"
                && r["base_target"]
                    .as_str()
                    .is_some_and(|s| s.contains("fa::pick"))
                && r["head_target"]
                    .as_str()
                    .is_some_and(|s| s.contains("fb::pick"))
        }),
        "P1-7: turbofish containing `->` must detect rebound pick::<fn() -> u8>(): {out}"
    );

    // P1-10: `(Result<u8, u16>)` -> `(Result<u8, u16>,)` MUST be detected in `signature_changed`!
    assert!(
        v["signature_changed"]
            .as_array()
            .unwrap()
            .iter()
            .any(|s| s["path"]
                .as_str()
                .is_some_and(|p| p.ends_with("::generic_one_tuple"))),
        "P1-10: `(Result<u8, u16>)` -> `(Result<u8, u16>,)` must be detected: {out}"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn refs_explain_and_semantic_diff_round4_regressions() {
    let root = fresh_temp_dir("round4-regressions");
    let base_ws = root.join("base_ws");
    let head_ws = root.join("head_ws");
    let shards = root.join("shards");
    fs::create_dir_all(base_ws.join("src")).unwrap();
    fs::create_dir_all(head_ws.join("src")).unwrap();
    fs::create_dir_all(&shards).unwrap();

    let manifest = r#"[package]
name = "r4_demo"
version = "0.1.0"
edition = "2024"
"#;
    fs::write(base_ws.join("Cargo.toml"), manifest).unwrap();
    fs::write(head_ws.join("Cargo.toml"), manifest).unwrap();

    let huge_ident = "p".repeat(4100);
    let base_lib = format!(
        r#"pub struct LockGuard;
impl Drop for LockGuard {{
    fn drop(&mut self) {{}}
}}
pub struct TempDir;
impl Drop for TempDir {{
    fn drop(&mut self) {{}}
}}

pub fn raii_guards() {{
    let _writer_lock = LockGuard;
    let _tmp = TempDir;
    let held_guard = LockGuard;
}}

#[derive(Serialize, Deserialize)]
pub struct WireMsg {{
    pub trigger_kind: u32,
}}

#[derive(Serialize, Deserialize)]
pub enum WireResp {{
    SetConfig,
    Ack,
}}

#[test]
/* intervening block comment */
fn test_with_block_comment() {{}}

pub fn cfg_def_hover_refs_agreement() -> u32 {{
    #[cfg(all())]
    let chosen = 1u32;
    #[cfg_attr(all(), cfg /* comment */ (any()))]
    let chosen = 2u32;
    chosen + 1
}}

pub const MIXED_CONST: &str = "tag";
pub fn use_mixed_const() -> (usize, String) {{
    let n = MIXED_CONST.len();
    let s = format!("{{MIXED_CONST}}");
    (n, s)
}}

pub struct A;
impl A {{ pub fn run(&self) -> u32 {{ 1 }} }}
pub struct B;
impl B {{ pub fn run(&self) -> u32 {{ 2 }} }}
pub type A1 = A;
pub type A2 = A1;
pub fn indirect_alias_caller(x: &A2) -> u32 {{
    x.run()
}}

pub mod fa {{ pub fn pick<const N: usize>() -> u32 {{ 1 }} pub fn pick_ty<T>() -> u32 {{ 1 }} }}
pub mod fb {{ pub fn pick<const N: usize>() -> u32 {{ 2 }} pub fn pick_ty<T>() -> u32 {{ 2 }} }}
pub mod tf_edges {{
    use crate::fa::{{pick, pick_ty}};
    pub fn invoke() -> u32 {{
        let a = pick::<{{8 >> 1}}>();
        let b = pick_ty::<u8> /* marker */ ();
        a + b
    }}
}}

pub struct T;
pub fn self_path_one_tuple() -> (self::T) {{
    T
}}

pub fn huge_param_sig({huge_ident}: u8) -> u8 {{
    0
}}
"#
    );

    let head_lib = format!(
        r#"pub struct A;
impl A {{ pub fn run(&self) -> u32 {{ 1 }} }}
pub struct B;
impl B {{ pub fn run(&self) -> u32 {{ 2 }} }}
pub type A1 = B;
pub type A2 = A1;
pub fn indirect_alias_caller(x: &A2) -> u32 {{
    x.run()
}}

pub mod fa {{ pub fn pick<const N: usize>() -> u32 {{ 1 }} pub fn pick_ty<T>() -> u32 {{ 1 }} }}
pub mod fb {{ pub fn pick<const N: usize>() -> u32 {{ 2 }} pub fn pick_ty<T>() -> u32 {{ 2 }} }}
pub mod tf_edges {{
    use crate::fb::{{pick, pick_ty}};
    pub fn invoke() -> u32 {{
        let a = pick::<{{8 >> 1}}>();
        let b = pick_ty::<u8> /* marker */ ();
        a + b
    }}
}}

pub struct T;
pub fn self_path_one_tuple() -> (self::T,) {{
    (T,)
}}

pub fn huge_param_sig({huge_ident}: u16) -> u8 {{
    0
}}
"#
    );

    fs::write(base_ws.join("src/lib.rs"), &base_lib).unwrap();
    fs::write(head_ws.join("src/lib.rs"), &head_lib).unwrap();

    let shards_s = shards.to_string_lossy().into_owned();
    let (c1, _, e1) = run_rsym(&base_ws, &["--cache-dir", &shards_s, "index", "--no-std"]);
    assert_eq!(c1, 0, "base index failed: {e1}");
    let (c2, _, e2) = run_rsym(&head_ws, &["--cache-dir", &shards_s, "index", "--no-std"]);
    assert_eq!(c2, 0, "head index failed: {e2}");

    let pos_of = |needle: &str, col_delta: usize| -> String {
        let idx = base_lib.find(needle).expect(needle) + col_delta;
        let prefix = &base_lib[..idx];
        let line = prefix.bytes().filter(|&b| b == b'\n').count() + 1;
        let col = prefix.rsplit('\n').next().unwrap().len() + 1;
        format!("src/lib.rs:{line}:{col}")
    };
    let line_of = |needle: &str| -> u64 {
        let idx = base_lib.find(needle).expect(needle);
        (base_lib[..idx].bytes().filter(|&b| b == b'\n').count() + 1) as u64
    };

    // 1. P0: RAII drop-guard locals (`_writer_lock`, `_tmp`, `held_guard`) MUST NEVER return safe_to_assume_unused=true!
    for (needle, expected_blocker) in [
        ("let _writer_lock = LockGuard;", "raii_drop_guard_binding"),
        ("let _tmp = TempDir;", "raii_drop_guard_binding"),
        (
            "let held_guard = LockGuard;",
            "local_lifetime_or_drop_effect",
        ),
    ] {
        let (c, out, e) = run_rsym(
            &base_ws,
            &[
                "--cache-dir",
                &shards_s,
                "--format",
                "agent",
                "--fresh",
                "check",
                "refs",
                &pos_of(needle, 4),
                "--explain",
            ],
        );
        assert_eq!(c, 0, "{needle} failed: {e}");
        let v: Value = serde_json::from_str(out.trim()).unwrap();
        assert_eq!(v["safe_to_assume_unused"], false, "{needle}: {out}");
        assert!(
            v["audit_blockers"]
                .as_array()
                .unwrap()
                .iter()
                .any(|b| b == expected_blocker),
            "{needle}: {out}"
        );
    }

    // 2. Serde-derived fields & variants (`WireMsg::trigger_kind`, `WireResp::SetConfig`).
    for (needle, delta) in [("pub trigger_kind: u32,", 4), ("    SetConfig,", 4)] {
        let (c, out, e) = run_rsym(
            &base_ws,
            &[
                "--cache-dir",
                &shards_s,
                "--format",
                "agent",
                "--fresh",
                "check",
                "refs",
                &pos_of(needle, delta),
                "--explain",
            ],
        );
        assert_eq!(c, 0, "{needle} failed: {e}");
        let v: Value = serde_json::from_str(out.trim()).unwrap();
        assert_eq!(v["safe_to_assume_unused"], false, "{needle}: {out}");
        assert!(
            v["audit_blockers"]
                .as_array()
                .unwrap()
                .iter()
                .any(|b| b == "serde_derived_member"),
            "{needle}: {out}"
        );
    }

    // 3. P0-2: `#[test]` separated by intervening `/* block comment */` line.
    let (c, out, e) = run_rsym(
        &base_ws,
        &[
            "--cache-dir",
            &shards_s,
            "--format",
            "agent",
            "--fresh",
            "check",
            "refs",
            "test_with_block_comment",
            "--explain",
        ],
    );
    assert_eq!(c, 0, "block comment test attr failed: {e}");
    let v: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(v["safe_to_assume_unused"], false, "{out}");
    assert!(
        v["audit_blockers"]
            .as_array()
            .unwrap()
            .iter()
            .any(|b| b == "compiler_or_ffi_entry_point"),
        "{out}"
    );

    // 4. P1: `def`, `hover`, and `refs` MUST ALL agree on the active `#[cfg(all())]` declaration!
    let active_chosen_line = line_of("let chosen = 1u32;");
    let use_pos = pos_of("chosen + 1", 0);
    for cmd in ["def", "hover"] {
        let (c, out, e) = run_rsym(
            &base_ws,
            &[
                "--cache-dir",
                &shards_s,
                "--format",
                "agent",
                "--fresh",
                "check",
                cmd,
                &use_pos,
            ],
        );
        assert_eq!(c, 0, "{cmd} on chosen failed: {e}");
        let v: Value = serde_json::from_str(out.trim()).unwrap();
        assert_eq!(
            v["target"]["line"].as_u64(),
            Some(active_chosen_line),
            "{cmd} must select active #[cfg] declaration line {active_chosen_line}: {out}"
        );
    }

    // 5. P1: Mixed format-string target (`MIXED_CONST`) reports unverified format capture even
    //    when ordinary hits exist, AND semantic diff omits `orig_refs` instead of undercounting!
    let (c, out, e) = run_rsym(
        &base_ws,
        &[
            "--cache-dir",
            &shards_s,
            "--format",
            "agent",
            "--fresh",
            "check",
            "refs",
            "MIXED_CONST",
            "--explain",
        ],
    );
    assert_eq!(c, 0, "MIXED_CONST explain failed: {e}");
    let vm: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(
        vm["complete"], false,
        "mixed format target must not claim complete: {out}"
    );
    assert!(
        vm["unverified_sites"]
            .as_array()
            .unwrap()
            .iter()
            .any(|s| s["reason"] == "format_string_reference_candidate"),
        "{out}"
    );

    // 6. Semantic diff Round 4 regressions: mixed format undercount, indirect alias chain,
    //    const-generic `{8 >> 1}` + comment turbofish, `(self::T,)` 1-tuple, and 4100B ident sig!
    let base_arg = base_ws.to_string_lossy().into_owned();
    let head_arg = head_ws.to_string_lossy().into_owned();
    let (c, out, e) = run_rsym(
        &root,
        &[
            "--cache-dir",
            &shards_s,
            "--format",
            "agent",
            "--fresh",
            "check",
            "--max-bytes",
            "0",
            "impact",
            "--between",
            &base_arg,
            &head_arg,
        ],
    );
    assert_eq!(c, 0, "r4 semantic diff failed: {e}");
    let v: Value = serde_json::from_str(out.trim()).unwrap();

    let mixed_rem = v["removed_defs"]
        .as_array()
        .unwrap()
        .iter()
        .find(|d| {
            d["path"]
                .as_str()
                .is_some_and(|p| p.ends_with("::MIXED_CONST"))
        })
        .unwrap_or_else(|| panic!("missing MIXED_CONST removed: {out}"));
    assert!(
        mixed_rem.get("orig_refs").is_none(),
        "mixed format target must omit orig_refs instead of undercounting: {mixed_rem}"
    );
    assert_eq!(mixed_rem["callers_truncated"], true, "{mixed_rem}");

    let rebinds = v["rebound_calls"].as_array().unwrap();
    assert!(
        rebinds.iter().any(|r| r["ident"] == "run"
            && r["base_target"]
                .as_str()
                .is_some_and(|s| s.contains("impl A"))
            && r["head_target"]
                .as_str()
                .is_some_and(|s| s.contains("impl B"))),
        "P1-6: indirect alias chain A2 -> A1 -> A/B must detect rebound x.run(): {out}"
    );
    assert!(
        rebinds.iter().any(|r| r["ident"] == "pick"),
        "P1-7: const generic `pick::<{{8 >> 1}}>()` must be detected as rebound: {out}"
    );
    assert!(
        rebinds.iter().any(|r| r["ident"] == "pick_ty"),
        "P1-7: commented turbofish `pick_ty::<u8> /* marker */ ()` must be detected as rebound: {out}"
    );

    let sigs = v["signature_changed"].as_array().unwrap();
    assert!(
        sigs.iter().any(|s| s["path"]
            .as_str()
            .is_some_and(|p| p.ends_with("::self_path_one_tuple"))),
        "P1-10: `(self::T)` -> `(self::T,)` must be detected: {out}"
    );
    assert!(
        sigs.iter().any(|s| s["path"]
            .as_str()
            .is_some_and(|p| p.ends_with("::huge_param_sig"))),
        "P1-10: 4100-char param ident truncation (`u8` -> `u16`) must be detected: {out}"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn refs_explain_round5_inactive_local_turbofish_and_conservative_attr_scan() {
    let root = fresh_temp_dir("refs-explain-r5");
    let ws = root.join("ws");
    let shards = root.join("shards");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::create_dir_all(&shards).unwrap();

    fs::write(
        ws.join("Cargo.toml"),
        r#"[package]
name = "explain_r5"
version = "0.1.0"
edition = "2024"
"#,
    )
    .unwrap();

    let pad_comments: String = (0..265).map(|i| format!("// pad line {i}\n")).collect();
    let lib_rs = format!(
        r#"pub fn cfg_local_pair() -> u32 {{
    #[cfg(all())]
    let chosen = 1u32;
    #[cfg_attr(all(), cfg /* comment */ (any()))]
    let chosen = 2u32;
    # [cfg(any())]
    let chosen = 3u32;
    #[cfg_attr(all(), cfg_attr(all(), cfg_attr(all(), cfg_attr(all(), cfg_attr(all(), cfg(any()))))))]
    let chosen = 4u32;
    let _s = format!("{{chosen}}");
    chosen + 1
}}

pub struct Boxed;
impl Boxed {{
    pub fn method<T>(&self, _v: T) -> u32 {{
        1
    }}
}}

pub trait RunTrait {{
    fn tmethod<T>(&self, _v: T) -> u32;
}}

impl RunTrait for Boxed {{
    fn tmethod<T>(&self, _v: T) -> u32 {{
        2
    }}
}}

pub fn call_qualified_turbofish(b: &Boxed) -> u32 {{
    let x = Boxed::method::<u8>(b, 1u8);
    let y = <Boxed as RunTrait>::tmethod::<u8>(b, 2u8);
    x + y
}}

#[test]
/* note */ // detail
fn mixed_comment_test() {{}}

#[test]
/* multi-line
   See https://example.org */ // trailing detail
fn multiline_mixed_comment_test() {{}}

#[derive(serde::Serialize)]
/* multi-line
   See https://serde.rs/attributes.html */ // trailing detail
pub struct UrlCommentSerde {{
    pub wire_url: u32,
}}

#[test]
{pad_comments}fn far_away_test() {{}}

#[derive(serde::Serialize)]
{pad_comments}pub struct FarSerde {{
    pub wire_field: u32,
}}

/// Normal doc line 1.
/// Normal doc line 2.
pub fn normal_unused_pub() -> u32 {{
    42
}}
"#
    );
    fs::write(ws.join("src/lib.rs"), &lib_rs).unwrap();

    let shards_s = shards.to_string_lossy().into_owned();
    let (c, _, e) = run_rsym(&ws, &["--cache-dir", &shards_s, "index", "--no-std"]);
    assert_eq!(c, 0, "index failed: {e}");

    let pos_of = |needle: &str, col_delta: usize| -> String {
        let idx = lib_rs.find(needle).expect(needle) + col_delta;
        let prefix = &lib_rs[..idx];
        let line = prefix.bytes().filter(|&b| b == b'\n').count() + 1;
        let col = prefix.rsplit('\n').next().unwrap().len() + 1;
        format!("src/lib.rs:{line}:{col}")
    };
    let line_of = |needle: &str| -> u64 {
        let idx = lib_rs.find(needle).expect(needle);
        (lib_rs[..idx].bytes().filter(|&b| b == b'\n').count() + 1) as u64
    };

    // 1. All inactive `#[cfg]` local variants (`cfg_attr` with comment, `# [cfg(any())]`, and
    //    5-deep nested `cfg_attr`) MUST claim 0 active refs, mark `complete=false` with
    //    `incomplete: ["inactive_cfg"]`, and report `safe_to_assume_unused=false`!
    for inactive_decl in [
        "let chosen = 2u32;",
        "let chosen = 3u32;",
        "let chosen = 4u32;",
    ] {
        let (c, out, e) = run_rsym(
            &ws,
            &[
                "--cache-dir",
                &shards_s,
                "--format",
                "agent",
                "--fresh",
                "check",
                "--max-bytes",
                "0",
                "refs",
                &pos_of(inactive_decl, 4),
                "--explain",
            ],
        );
        assert_eq!(c, 0, "inactive local refs ({inactive_decl}) failed: {e}");
        let vi: Value = serde_json::from_str(out.trim()).unwrap();
        assert_eq!(
            vi["coverage"]["verified"].as_u64(),
            Some(0),
            "inactive local decl ({inactive_decl}) must NOT claim active references: {out}"
        );
        assert!(
            vi["files"].as_array().unwrap().is_empty(),
            "inactive local decl ({inactive_decl}) must return zero active ref files: {out}"
        );
        assert_eq!(
            vi["complete"], false,
            "inactive local decl ({inactive_decl}) must report complete=false: {out}"
        );
        assert!(
            vi["incomplete"]
                .as_array()
                .unwrap()
                .iter()
                .any(|s| s == "inactive_cfg"),
            "inactive local decl ({inactive_decl}) must include incomplete=inactive_cfg: {out}"
        );
        assert_eq!(vi["safe_to_assume_unused"], false, "{out}");
    }

    // Active `#[cfg(all())]` local declaration claims both `{chosen}` and `chosen + 1`!
    let active_chosen_line = line_of("let chosen = 1u32;");
    let (c, out, e) = run_rsym(
        &ws,
        &[
            "--cache-dir",
            &shards_s,
            "--format",
            "agent",
            "--fresh",
            "check",
            "--max-bytes",
            "0",
            "refs",
            &pos_of("let chosen = 1u32;", 4),
            "--explain",
        ],
    );
    assert_eq!(c, 0, "active local refs failed: {e}");
    let va: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(
        va["coverage"]["verified"].as_u64(),
        Some(2),
        "active local decl must find both format capture and expr use: {out}"
    );
    assert_eq!(va["complete"], true, "{out}");

    // `def` and `hover` on `{chosen}` inside `format!("{chosen}")` MUST point to active line 3!
    let fmt_chosen_pos = pos_of("\"{chosen}\"", 2);
    for cmd in ["def", "hover"] {
        let (c, out, e) = run_rsym(
            &ws,
            &[
                "--cache-dir",
                &shards_s,
                "--format",
                "agent",
                "--fresh",
                "check",
                cmd,
                &fmt_chosen_pos,
            ],
        );
        assert_eq!(c, 0, "{cmd} on format capture failed: {e}");
        let v: Value = serde_json::from_str(out.trim()).unwrap();
        assert_eq!(
            v["target"]["line"].as_u64(),
            Some(active_chosen_line),
            "{cmd} on {{chosen}} must resolve to active line {active_chosen_line}: {out}"
        );
    }

    // 2. Qualified turbofish receiver methods (`Boxed::method::<u8>(b, 1u8)` & UFCS trait
    //    `<Boxed as RunTrait>::tmethod::<u8>(b, 2u8)`) must return the EXACT call line on `f1-s1`!
    for (sym, call_needle) in [
        ("Boxed::method", "Boxed::method::<u8>(b, 1u8)"),
        (
            "RunTrait::tmethod",
            "<Boxed as RunTrait>::tmethod::<u8>(b, 2u8)",
        ),
    ] {
        let call_line = line_of(call_needle);
        let (c, out, e) = run_rsym(
            &ws,
            &[
                "--cache-dir",
                &shards_s,
                "--format",
                "agent",
                "--fresh",
                "check",
                "--max-bytes",
                "0",
                "refs",
                sym,
                "--explain",
            ],
        );
        assert_eq!(c, 0, "{sym} refs failed: {e}");
        let v: Value = serde_json::from_str(out.trim()).unwrap();
        let has_call_line = v["files"].as_array().unwrap().iter().any(|fg| {
            fg[1]
                .as_array()
                .is_some_and(|hits| hits.iter().any(|h| h[0].as_u64() == Some(call_line)))
        });
        assert!(
            has_call_line,
            "{sym} must find exact qualified turbofish call at line {call_line} on f1-s1 index: {out}"
        );
        assert_eq!(v["safe_to_assume_unused"], false, "{sym}: {out}");
    }

    // 3. Lexer-backed attribute scanner (P0-2): mixed `/* note */ // detail`, multiline comment
    //    containing `https://... */ // detail`, and >265 comment lines on both fn & Serde struct!
    for (target, expected_blocker) in [
        ("mixed_comment_test", "compiler_or_ffi_entry_point"),
        (
            "multiline_mixed_comment_test",
            "compiler_or_ffi_entry_point",
        ),
        ("UrlCommentSerde::wire_url", "serde_derived_member"),
        ("far_away_test", "compiler_or_ffi_entry_point"),
        ("FarSerde::wire_field", "serde_derived_member"),
    ] {
        let (c, out, e) = run_rsym(
            &ws,
            &[
                "--cache-dir",
                &shards_s,
                "--format",
                "agent",
                "--fresh",
                "check",
                "--max-bytes",
                "0",
                "refs",
                target,
                "--explain",
            ],
        );
        assert_eq!(c, 0, "{target} refs failed: {e}");
        let v: Value = serde_json::from_str(out.trim()).unwrap();
        assert_eq!(v["safe_to_assume_unused"], false, "{target}: {out}");
        assert!(
            v["audit_blockers"]
                .as_array()
                .unwrap()
                .iter()
                .any(|b| b == expected_blocker),
            "{target} missing blocker {expected_blocker}: {out}"
        );
    }

    // Normal function with ordinary doc comments must NOT spuriously trigger `preceding_attrs_unverified`.
    let (c, out, e) = run_rsym(
        &ws,
        &[
            "--cache-dir",
            &shards_s,
            "--format",
            "agent",
            "--fresh",
            "check",
            "--max-bytes",
            "0",
            "refs",
            "normal_unused_pub",
            "--explain",
        ],
    );
    assert_eq!(c, 0, "normal_unused_pub refs failed: {e}");
    let vn: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(
        vn["safe_to_assume_unused"], true,
        "normal unused pub fn must stay safe_to_assume_unused=true: {out}"
    );

    let _ = fs::remove_dir_all(&root);
}
