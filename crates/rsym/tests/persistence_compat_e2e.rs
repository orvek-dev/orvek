//! Comprehensive 22-scenario persistence, versioning, compatibility, and cache lifecycle
//! end-to-end integration test suite against the compiled `rsym` binary (CLI + `rsym lsp` stdio).

use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Read, Write};
use std::mem::offset_of;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use rsym_index::{
    PLAN_BIN_VERSION, PLAN_VERSION, PM_CACHE_VERSION, STAMP_MAGIC, STAMP_VERSION, compat_dir_name,
    default_world_path,
};
use rsym_store::{
    FORMAT_VERSION, HashingWriter, MmapWorld, SEMANTIC_VERSION, WorldHeader, inspect_world_header,
    resolve_world_data_path,
};
use serde_json::{Value, json};

static SEQ: AtomicU64 = AtomicU64::new(0);

const EXIT_OK: i32 = 0;
const EXIT_AMBIGUOUS_OR_UNRESOLVED: i32 = 3;
const EXIT_STALE_SNAPSHOT: i32 = 4;

struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> Self {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "rsym-persist-e2e-{name}-{}-{id}",
            std::process::id()
        ));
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

fn run_rsym_with_stdin(cwd: &Path, args: &[&str], stdin_data: &str) -> (i32, String, String) {
    let mut child = Command::new(rsym_bin())
        .current_dir(cwd)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn rsym with stdin");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(stdin_data.as_bytes())
        .unwrap();
    let out = child.wait_with_output().expect("wait rsym child");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn parse_json_line(out: &str) -> Value {
    let trimmed = out.trim();
    assert_eq!(
        trimmed.lines().count(),
        1,
        "expected single-line agent JSON, got:\n{out}"
    );
    serde_json::from_str(trimmed).unwrap_or_else(|e| panic!("invalid JSON `{trimmed}`: {e}"))
}

fn create_simple_ws(ws: &Path, pkg: &str, lib_src: &str) {
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        format!("[package]\nname = \"{pkg}\"\nversion = \"0.1.0\"\nedition = \"2024\"\n"),
    )
    .unwrap();
    fs::write(ws.join("src/lib.rs"), lib_src).unwrap();
}

fn copy_dir_recursive(src: &Path, dst: &Path) {
    fs::create_dir_all(dst).unwrap();
    for entry in fs::read_dir(src).unwrap() {
        let entry = entry.unwrap();
        let src_path = entry.path();
        let dst_path = dst.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_dir_recursive(&src_path, &dst_path);
        } else {
            fs::copy(&src_path, &dst_path).unwrap();
        }
    }
}

/// Patch a `u32` field inside `world.ridx`'s `WorldHeader` and recompute its trailing 32-byte
/// BLAKE3 checksum using `rsym_store::HashingWriter`.
fn patch_world_header_u32(world_path: &Path, byte_offset: usize, new_val: u32) {
    let data_path = resolve_world_data_path(world_path);
    let mut bytes = fs::read(&data_path).expect("read world.ridx");
    assert!(bytes.len() >= std::mem::size_of::<WorldHeader>() + 32);
    bytes[byte_offset..byte_offset + 4].copy_from_slice(&new_val.to_le_bytes());
    let body_len = bytes.len() - 32;
    let mut rebuilt = Vec::with_capacity(bytes.len());
    {
        let mut hw = HashingWriter::new(&mut rebuilt);
        hw.write_bytes(&bytes[..body_len]).unwrap();
        hw.finish_with_checksum().unwrap();
    }
    fs::write(&data_path, rebuilt).expect("write patched world.ridx");
}

struct LspProcClient {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    buffered_progress_ends: std::collections::VecDeque<String>,
}

impl LspProcClient {
    fn spawn(cwd: &Path, extra_args: &[&str]) -> Self {
        let mut cmd = Command::new(rsym_bin());
        cmd.current_dir(cwd)
            .arg("lsp")
            .args(extra_args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        let mut child = cmd.spawn().expect("spawn rsym lsp");
        let stdin = child.stdin.take().unwrap();
        let stdout = BufReader::new(child.stdout.take().unwrap());
        Self {
            child,
            stdin,
            stdout,
            buffered_progress_ends: std::collections::VecDeque::new(),
        }
    }

    fn send(&mut self, msg: &Value) {
        let body = serde_json::to_string(msg).unwrap();
        let hdr = format!("Content-Length: {}\r\n\r\n", body.len());
        self.stdin.write_all(hdr.as_bytes()).unwrap();
        self.stdin.write_all(body.as_bytes()).unwrap();
        self.stdin.flush().unwrap();
    }

    fn read_msg(&mut self) -> Value {
        let mut content_len: usize = 0;
        loop {
            let mut line = String::new();
            let n = self.stdout.read_line(&mut line).expect("read lsp header");
            assert!(n > 0, "unexpected EOF from rsym lsp");
            let trimmed = line.trim();
            if trimmed.is_empty() {
                break;
            }
            if let Some(rest) = trimmed.strip_prefix("Content-Length:") {
                content_len = rest.trim().parse().expect("parse Content-Length");
            }
        }
        assert!(content_len > 0, "missing Content-Length header");
        let mut buf = vec![0u8; content_len];
        self.stdout.read_exact(&mut buf).expect("read lsp body");
        serde_json::from_slice(&buf).expect("parse lsp JSON")
    }

    fn request(&mut self, id: i64, method: &str, params: Value) -> Value {
        self.send(&json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        }));
        loop {
            let msg = self.read_msg();
            if msg.get("id").and_then(Value::as_i64) == Some(id) {
                return msg["result"].clone();
            }
            if msg.get("method").and_then(Value::as_str) == Some("$/progress")
                && msg.pointer("/params/value/kind").and_then(Value::as_str) == Some("end")
            {
                let m = msg
                    .pointer("/params/value/message")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                self.buffered_progress_ends.push_back(m);
                continue;
            }
            if msg.get("method").is_some() && msg.get("id").is_some() {
                // Reply to server-to-client requests (e.g. workDoneProgress/create).
                self.send(&json!({
                    "jsonrpc": "2.0",
                    "id": msg["id"],
                    "result": Value::Null,
                }));
            }
        }
    }

    fn notify(&mut self, method: &str, params: Value) {
        self.send(&json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params,
        }));
    }

    fn wait_progress_end(&mut self) -> String {
        if let Some(m) = self.buffered_progress_ends.pop_front() {
            return m;
        }
        loop {
            let msg = self.read_msg();
            if msg.get("method").and_then(Value::as_str) == Some("$/progress")
                && msg.pointer("/params/value/kind").and_then(Value::as_str) == Some("end")
            {
                return msg
                    .pointer("/params/value/message")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
            }
            if msg.get("method").is_some() && msg.get("id").is_some() {
                self.send(&json!({
                    "jsonrpc": "2.0",
                    "id": msg["id"],
                    "result": Value::Null,
                }));
            }
        }
    }

    fn shutdown(mut self) {
        let _ = self.request(9999, "shutdown", Value::Null);
        self.notify("exit", Value::Null);
        let status = self.child.wait().expect("wait rsym lsp exit");
        assert!(status.success(), "rsym lsp exited with {status}");
    }
}

#[test]
fn version_and_verbose_version_flags_report_all_metadata() {
    let tmp = TempDir::new("version-verbose");

    // Plain `rsym --version` and `-V` preserve exact `rsym 0.1.0` contract.
    let (rc1, out1, err1) = run_rsym(&tmp.0, &["--version"]);
    assert_eq!(rc1, EXIT_OK, "stderr={err1}");
    assert_eq!(out1.trim(), format!("rsym {}", env!("CARGO_PKG_VERSION")));

    let (rc2, out2, _) = run_rsym(&tmp.0, &["-V"]);
    assert_eq!(rc2, EXIT_OK);
    assert_eq!(out2.trim(), format!("rsym {}", env!("CARGO_PKG_VERSION")));

    // `rsym lsp --version` preserves `rsym-lsp 0.1.0` contract.
    let (rc_lsp, out_lsp, _) = run_rsym(&tmp.0, &["lsp", "--version"]);
    assert_eq!(rc_lsp, EXIT_OK);
    assert_eq!(
        out_lsp.trim(),
        format!("rsym-lsp {}", env!("CARGO_PKG_VERSION"))
    );

    // `--version --verbose` and `-V -v` emit every required version & build metadata line.
    for args in [
        &["--version", "--verbose"][..],
        &["-V", "--verbose"][..],
        &["-V", "-v"][..],
        &["--verbose", "--version"][..],
    ] {
        let (rc, out, err) = run_rsym(&tmp.0, args);
        assert_eq!(rc, EXIT_OK, "args={args:?} stderr={err}");
        assert!(
            out.contains(&format!("rsym version: {}", env!("CARGO_PKG_VERSION"))),
            "{out}"
        );
        assert!(out.contains("git commit: "), "{out}");
        assert!(out.contains("build target: "), "{out}");
        assert!(
            out.contains(&format!("FORMAT_VERSION: {FORMAT_VERSION}")),
            "{out}"
        );
        assert!(
            out.contains(&format!("SEMANTIC_VERSION: {SEMANTIC_VERSION}")),
            "{out}"
        );
        assert!(
            out.contains(&format!("PLAN_VERSION: {PLAN_VERSION}")),
            "{out}"
        );
        assert!(
            out.contains(&format!("PLAN_BIN_VERSION: {PLAN_BIN_VERSION}")),
            "{out}"
        );
        assert!(
            out.contains(&format!("STAMP_VERSION: {STAMP_VERSION}")),
            "{out}"
        );
        assert!(
            out.contains(&format!("PM_CACHE_VERSION: {PM_CACHE_VERSION}")),
            "{out}"
        );
        assert!(
            out.contains(&format!("compat dir: {}", compat_dir_name())),
            "{out}"
        );
    }
}

/// Scenarios 1, 2, 3: Same version reuse, SemanticVersionMismatch, and BinaryFormatMismatch.
#[test]
fn scenario_01_02_03_reuse_semantic_mismatch_and_binary_format_mismatch() {
    let tmp = TempDir::new("s01-02-03");
    let ws = tmp.0.join("ws");
    let shards = tmp.0.join("shards");
    let shards_s = shards.to_string_lossy().into_owned();
    create_simple_ws(&ws, "ver_ws", "pub fn alpha_fn() -> u32 { 7 }\n");

    let world_path = default_world_path(&ws);
    assert!(
        world_path.ends_with(".rsym/f1-s1/world.ridx"),
        "expected version-isolated path, got {}",
        world_path.display()
    );

    // Scenario 1: Initial index -> warm reuse (`fresh=true`, repeat index is `cas_misses == 0`).
    let (rc, _, err) = run_rsym(&ws, &["index", "--no-std", "--cache-dir", &shards_s]);
    assert_eq!(rc, EXIT_OK, "index failed: {err}");
    assert!(world_path.is_file());

    let (rc_chk, out_chk, err_chk) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--fresh",
            "check",
            "--cache-dir",
            &shards_s,
            "def",
            "ver_ws::alpha_fn",
        ],
    );
    assert_eq!(rc_chk, EXIT_OK, "stderr={err_chk} out={out_chk}");
    let v1 = parse_json_line(&out_chk);
    assert_eq!(v1["fresh"], true);
    assert_eq!(v1["incomplete"], json!([]));
    let snap1 = v1["snapshot"].as_str().unwrap().to_owned();

    let (rc_rep, out_rep, err_rep) = run_rsym(
        &ws,
        &["--json", "index", "--no-std", "--cache-dir", &shards_s],
    );
    assert_eq!(rc_rep, EXIT_OK, "repeat index failed: {err_rep}");
    let vrep: Value = serde_json::from_str(&out_rep).unwrap();
    assert_eq!(vrep["data"]["cas_misses"], 0, "expected warm noop: {vrep}");

    // Scenario 2: Semantic version mismatch (`WorldHeader.semantic_version = SEMANTIC_VERSION + 1`).
    patch_world_header_u32(
        &world_path,
        offset_of!(WorldHeader, semantic_version),
        SEMANTIC_VERSION + 1,
    );
    assert_eq!(
        inspect_world_header(&world_path).unwrap().semantic_version,
        SEMANTIC_VERSION + 1
    );

    // 2a. `--fresh check` -> EXIT_STALE_SNAPSHOT (4) with `semantic_version_mismatch`.
    let (rc_sc, out_sc, _) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--fresh",
            "check",
            "--cache-dir",
            &shards_s,
            "def",
            "ver_ws::alpha_fn",
        ],
    );
    assert_eq!(rc_sc, EXIT_STALE_SNAPSHOT, "out={out_sc}");
    let vsc = parse_json_line(&out_sc);
    assert_eq!(vsc["fresh"], false);
    assert_eq!(vsc["reason"], "semantic_version_mismatch");
    assert!(
        vsc["incomplete"]
            .as_array()
            .unwrap()
            .iter()
            .any(|x| x == "semantic_version_mismatch"),
        "{vsc}"
    );

    // 2b. `--fresh allow` -> readable (FORMAT_VERSION still matches!) with `fresh=false` + `semantic_version_mismatch`.
    let (rc_sa, out_sa, err_sa) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--fresh",
            "allow",
            "--cache-dir",
            &shards_s,
            "def",
            "ver_ws::alpha_fn",
        ],
    );
    assert_eq!(rc_sa, EXIT_OK, "stderr={err_sa} out={out_sa}");
    let vsa = parse_json_line(&out_sa);
    assert_eq!(vsa["fresh"], false);
    assert!(
        vsa["incomplete"]
            .as_array()
            .unwrap()
            .iter()
            .any(|x| x == "semantic_version_mismatch"),
        "expected semantic_version_mismatch in incomplete: {vsa}"
    );

    // 2c. `--fresh auto` -> rebuilds cleanly to `SEMANTIC_VERSION` and returns `fresh=true`.
    let (rc_sauto, out_sauto, err_sauto) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--fresh",
            "auto",
            "--cache-dir",
            &shards_s,
            "def",
            "ver_ws::alpha_fn",
        ],
    );
    assert_eq!(rc_sauto, EXIT_OK, "stderr={err_sauto} out={out_sauto}");
    let vsauto = parse_json_line(&out_sauto);
    assert_eq!(vsauto["fresh"], true);
    assert_eq!(vsauto["incomplete"], json!([]));
    assert_eq!(
        inspect_world_header(&world_path).unwrap().semantic_version,
        SEMANTIC_VERSION
    );

    // Scenario 3: Binary `FORMAT_VERSION` mismatch (`WorldHeader.version = 99`).
    patch_world_header_u32(&world_path, offset_of!(WorldHeader, version), 99);
    assert_eq!(
        inspect_world_header(&world_path).unwrap().format_version,
        99
    );

    // 3a. `--fresh check` -> EXIT_STALE_SNAPSHOT (4) with actionable `binary_format_mismatch` + `rsym index`.
    let (rc_fc, out_fc, _) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--fresh",
            "check",
            "--cache-dir",
            &shards_s,
            "def",
            "ver_ws::alpha_fn",
        ],
    );
    assert_eq!(rc_fc, EXIT_STALE_SNAPSHOT, "out={out_fc}");
    let vfc = parse_json_line(&out_fc);
    assert_eq!(vfc["reason"], "binary_format_mismatch");
    assert!(
        vfc["error"].as_str().unwrap_or("").contains("rsym index"),
        "{vfc}"
    );

    // 3b. `--fresh allow` -> unified EXIT_STALE_SNAPSHOT (4) in both text and agent JSON!
    let (rc_fa_txt, _, err_fa_txt) = run_rsym(
        &ws,
        &[
            "--fresh",
            "allow",
            "--cache-dir",
            &shards_s,
            "def",
            "ver_ws::alpha_fn",
        ],
    );
    assert_eq!(rc_fa_txt, EXIT_STALE_SNAPSHOT, "stderr={err_fa_txt}");
    assert!(
        err_fa_txt.contains("binary format") && err_fa_txt.contains("rsym index"),
        "expected actionable format mismatch hint: {err_fa_txt}"
    );

    let (rc_fa_ag, out_fa_ag, _) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--fresh",
            "allow",
            "--cache-dir",
            &shards_s,
            "def",
            "ver_ws::alpha_fn",
        ],
    );
    assert_eq!(rc_fa_ag, EXIT_STALE_SNAPSHOT, "out={out_fa_ag}");
    let vfa = parse_json_line(&out_fa_ag);
    assert_eq!(vfa["reason"], "binary_format_mismatch");

    // 3c. `--fresh auto` -> automatically rebuilds and succeeds (`fresh=true`).
    let (rc_fauto, out_fauto, err_fauto) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--fresh",
            "auto",
            "--cache-dir",
            &shards_s,
            "def",
            "ver_ws::alpha_fn",
        ],
    );
    assert_eq!(rc_fauto, EXIT_OK, "stderr={err_fauto} out={out_fauto}");
    let vfauto = parse_json_line(&out_fauto);
    assert_eq!(vfauto["fresh"], true);
    assert_eq!(vfauto["snapshot"].as_str().unwrap(), snap1);
    assert_eq!(
        inspect_world_header(&world_path).unwrap().format_version,
        FORMAT_VERSION
    );
}

/// Scenarios 4, 5, 6, 7: Multi-version isolation, concurrent CLI+LSP versions,
/// concurrent multi-LSP + multi-CLI sharing, and upgrade+rollback preservation.
#[test]
fn scenario_04_05_06_07_version_isolation_concurrency_and_rollback() {
    let tmp = TempDir::new("s04-05-06-07");
    let ws = tmp.0.join("ws");
    let shards = tmp.0.join("shards");
    let shards_s = shards.to_string_lossy().into_owned();
    create_simple_ws(&ws, "iso_ws", "pub fn base_item() -> u32 { 1 }\n");

    // Scenario 4 & 7: Pre-populate legacy `.rsym/world.ridx`, simulated `.rsym/f1-s2/world.ridx`,
    // and rollback dir `.rsym/f1-s0/world.ridx`.
    let legacy_world = ws.join(".rsym/world.ridx");
    let future_world = ws.join(".rsym/f1-s2/world.ridx");
    let rollback_world = ws.join(".rsym/f1-s0/world.ridx");
    fs::create_dir_all(future_world.parent().unwrap()).unwrap();
    fs::create_dir_all(rollback_world.parent().unwrap()).unwrap();
    fs::write(&legacy_world, b"LEGACY_V0_BYTES").unwrap();
    fs::write(&future_world, b"FUTURE_F1_S2_BYTES").unwrap();

    // Build a real readable index inside `.rsym/f1-s0/world.ridx` to simulate a pre-upgrade version.
    let rb_s = rollback_world.to_string_lossy().into_owned();
    let (rc_rb, _, err_rb) = run_rsym(
        &ws,
        &[
            "index",
            "--no-std",
            "--world",
            &rb_s,
            "--cache-dir",
            &shards_s,
        ],
    );
    assert_eq!(rc_rb, EXIT_OK, "rollback world index failed: {err_rb}");
    let rollback_bytes_before = fs::read(resolve_world_data_path(&rollback_world)).unwrap();

    // Upgrade / default CLI indexes into `.rsym/f1-s1/world.ridx` without clobbering any sibling dir!
    let (rc_idx, _, err_idx) = run_rsym(&ws, &["index", "--no-std", "--cache-dir", &shards_s]);
    assert_eq!(rc_idx, EXIT_OK, "default index failed: {err_idx}");
    assert!(default_world_path(&ws).is_file());
    assert_eq!(fs::read(&legacy_world).unwrap(), b"LEGACY_V0_BYTES");
    assert_eq!(fs::read(&future_world).unwrap(), b"FUTURE_F1_S2_BYTES");
    assert_eq!(
        fs::read(resolve_world_data_path(&rollback_world)).unwrap(),
        rollback_bytes_before,
        "rollback version dir must stay intact after upgrade"
    );

    // Scenario 7 rollback read: old version's directory still answers queries cleanly.
    let (rc_rb_q, out_rb_q, err_rb_q) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--fresh",
            "allow",
            "--world",
            &rb_s,
            "--cache-dir",
            &shards_s,
            "def",
            "iso_ws::base_item",
        ],
    );
    assert_eq!(rc_rb_q, EXIT_OK, "rollback query failed: {err_rb_q}");
    let vrb = parse_json_line(&out_rb_q);
    assert_eq!(vrb["resolution"], "unique");

    // Scenario 5: Different CLI (`f1-s1`) and LSP (`f1-s0` simulated distinct version dir)
    // running concurrently on the same workspace never collide.
    let root_uri = rsym_lsp::proto::path_to_uri(&ws).unwrap();
    let mut lsp_old = LspProcClient::spawn(
        &ws,
        &[
            "--no-std",
            "--no-diagnostics",
            "--no-proc-macros",
            "--world",
            &rb_s,
            "--cache-dir",
            &shards_s,
        ],
    );
    let _ = lsp_old.request(
        1,
        "initialize",
        json!({ "rootUri": root_uri, "capabilities": {} }),
    );
    lsp_old.notify("initialized", json!({}));
    let _ = lsp_old.wait_progress_end();

    let (rc_cli, out_cli, err_cli) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--fresh",
            "check",
            "--cache-dir",
            &shards_s,
            "def",
            "iso_ws::base_item",
        ],
    );
    assert_eq!(rc_cli, EXIT_OK, "cli check failed: {err_cli}");
    assert_eq!(parse_json_line(&out_cli)["fresh"], true);

    let ws_syms = lsp_old.request(2, "workspace/symbol", json!({ "query": "base_item" }));
    assert!(
        ws_syms
            .as_array()
            .is_some_and(|a| a.iter().any(|s| s["name"] == "base_item")),
        "concurrent distinct-version LSP failed: {ws_syms}"
    );
    lsp_old.shutdown();
    assert_eq!(fs::read(&legacy_world).unwrap(), b"LEGACY_V0_BYTES");
    assert_eq!(fs::read(&future_world).unwrap(), b"FUTURE_F1_S2_BYTES");

    // Scenario 6: Multiple LSP + CLI instances sharing the same workspace concurrently.
    let mut lsp_a = LspProcClient::spawn(
        &ws,
        &[
            "--no-std",
            "--no-diagnostics",
            "--no-proc-macros",
            "--cache-dir",
            &shards_s,
        ],
    );
    let mut lsp_b = LspProcClient::spawn(
        &ws,
        &[
            "--no-std",
            "--no-diagnostics",
            "--no-proc-macros",
            "--cache-dir",
            &shards_s,
        ],
    );
    for lsp in [&mut lsp_a, &mut lsp_b] {
        let _ = lsp.request(
            1,
            "initialize",
            json!({ "rootUri": root_uri, "capabilities": {} }),
        );
        lsp.notify("initialized", json!({}));
        let _ = lsp.wait_progress_end();
    }

    std::thread::sleep(Duration::from_millis(25));
    fs::write(
        ws.join("src/lib.rs"),
        "pub fn base_item() -> u32 { 1 }\npub fn shared_concurrent_fn() -> u32 { 42 }\n",
    )
    .unwrap();

    let mut handles = Vec::new();
    for _ in 0..4 {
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
                    "iso_ws::shared_concurrent_fn",
                ],
            )
        }));
    }
    let mut snaps = Vec::new();
    for h in handles {
        let (rc, out, err) = h.join().unwrap();
        assert_eq!(rc, EXIT_OK, "concurrent CLI failed: stderr={err} out={out}");
        let v = parse_json_line(&out);
        assert_eq!(v["fresh"], true, "expected fresh=true: {v}");
        snaps.push(v["snapshot"].as_str().unwrap().to_owned());
    }
    assert!(snaps.iter().all(|s| s == &snaps[0]), "snaps={snaps:?}");

    // Both LSP servers auto-reload the new shared `.rsym/f1-s1/world.ridx` cleanly!
    for (idx, lsp) in [&mut lsp_a, &mut lsp_b].into_iter().enumerate() {
        let syms = lsp.request(
            10 + idx as i64,
            "workspace/symbol",
            json!({ "query": "shared_concurrent_fn" }),
        );
        assert!(
            syms.as_array()
                .is_some_and(|a| a.iter().any(|s| s["name"] == "shared_concurrent_fn")),
            "LSP {idx} did not reload shared world: {syms}"
        );
    }
    lsp_a.shutdown();
    lsp_b.shutdown();
}

/// Scenarios 8, 9, 10: Toolchain fingerprint change, cross-version CLI config preservation
/// without proc-macro elevation, and live `.rsym.toml` edits.
#[test]
fn scenario_08_09_10_toolchain_config_state_and_rsym_toml() {
    let tmp = TempDir::new("s08-09-10");
    let ws = tmp.0.join("ws");
    let shards = tmp.0.join("shards");
    let shards_s = shards.to_string_lossy().into_owned();
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"cfg_ws\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n\
         [features]\ndefault = [\"feat_def\"]\nfeat_def = []\nfeat_a = []\nfeat_b = []\n",
    )
    .unwrap();
    fs::write(
        ws.join("src/lib.rs"),
        "#[cfg(feature = \"feat_def\")]\npub fn only_default() -> u32 { 1 }\n\
         #[cfg(feature = \"feat_a\")]\npub fn only_feat_a() -> u32 { 2 }\n\
         #[cfg(feature = \"feat_b\")]\npub fn only_feat_b() -> u32 { 3 }\n\
         pub fn always_present() -> u32 { 0 }\n",
    )
    .unwrap();

    let world_path = default_world_path(&ws);
    let stamp_path = world_path.with_extension("ridx.stamp");

    // Scenario 9: Explicit `--no-std --no-default-features --features feat_a --proc-macros`
    // persists declarative config in `.rsym/config-state.json` WITHOUT `proc_macros`.
    let (rc, _, err) = run_rsym(
        &ws,
        &[
            "index",
            "--no-std",
            "--no-default-features",
            "--features",
            "feat_a",
            "--proc-macros",
            "--cache-dir",
            &shards_s,
        ],
    );
    assert_eq!(rc, EXIT_OK, "index failed: {err}");

    let cfg_state_path = ws.join(".rsym/config-state.json");
    let cfg_raw = fs::read_to_string(&cfg_state_path).expect("config-state.json must exist");
    assert!(
        !cfg_raw.contains("proc_macro"),
        "security invariant: config-state.json must NEVER persist proc_macros: {cfg_raw}"
    );
    let cfg_json: Value = serde_json::from_str(&cfg_raw).unwrap();
    assert_eq!(cfg_json["source"], "explicit_cli");
    assert_eq!(cfg_json["include_std"], false);
    assert_eq!(cfg_json["cargo_cfg"]["no_default_features"], true);
    assert_eq!(cfg_json["cargo_cfg"]["features"], json!(["feat_a"]));

    // Simulate version upgrade: delete `.rsym/f1-s1/` while keeping `.rsym/config-state.json`!
    fs::remove_dir_all(world_path.parent().unwrap()).unwrap();
    assert!(!world_path.exists());

    // Query with `--fresh auto` (no feature flags, no `--no-std`, no `--proc-macros`) ->
    // inherits `feat_a` + `--no-default-features` + `--no-std`, NEVER elevates `proc_macros`!
    let (rc_up, out_up, err_up) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--fresh",
            "auto",
            "--cache-dir",
            &shards_s,
            "def",
            "cfg_ws::only_feat_a",
        ],
    );
    assert_eq!(rc_up, EXIT_OK, "upgrade rebuild failed: {err_up} {out_up}");
    assert_eq!(parse_json_line(&out_up)["fresh"], true);

    let (rc_def_absent, _, _) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--fresh",
            "check",
            "--cache-dir",
            &shards_s,
            "def",
            "cfg_ws::only_default",
        ],
    );
    assert_eq!(
        rc_def_absent, EXIT_AMBIGUOUS_OR_UNRESOLVED,
        "no_default_features must be preserved across version upgrades"
    );

    let stamp_hdr = fs::read_to_string(&stamp_path)
        .unwrap()
        .lines()
        .next()
        .unwrap()
        .to_owned();
    let parts: Vec<&str> = stamp_hdr.split_whitespace().collect();
    assert_eq!(parts[0], STAMP_MAGIC);
    assert_eq!(
        parts[3], "0",
        "include_std=false must be preserved: {stamp_hdr}"
    );
    assert_eq!(
        parts[4], "0",
        "allow_proc_macros must NEVER be elevated across upgrades: {stamp_hdr}"
    );

    // Scenario 8: Toolchain fingerprint change triggers invalidation (`toolchain_changed`) & rebuild.
    let orig_stamp = fs::read_to_string(&stamp_path).unwrap();
    let mut lines: Vec<String> = orig_stamp.lines().map(str::to_owned).collect();
    let mut hdr_parts: Vec<&str> = lines[0].split_whitespace().collect();
    let orig_tc = hdr_parts[9].to_owned();
    hdr_parts[9] = "deadbeef00000000";
    lines[0] = hdr_parts.join(" ");
    fs::write(&stamp_path, format!("{}\n", lines.join("\n"))).unwrap();

    let (rc_tc_chk, out_tc_chk, _) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--fresh",
            "check",
            "--cache-dir",
            &shards_s,
            "def",
            "cfg_ws::only_feat_a",
        ],
    );
    assert_eq!(rc_tc_chk, EXIT_STALE_SNAPSHOT, "out={out_tc_chk}");
    assert_eq!(parse_json_line(&out_tc_chk)["reason"], "toolchain_changed");

    let (rc_tc_auto, out_tc_auto, err_tc_auto) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--fresh",
            "auto",
            "--cache-dir",
            &shards_s,
            "def",
            "cfg_ws::only_feat_a",
        ],
    );
    assert_eq!(
        rc_tc_auto, EXIT_OK,
        "toolchain rebuild failed: {err_tc_auto}"
    );
    assert_eq!(parse_json_line(&out_tc_auto)["fresh"], true);
    let new_tc = fs::read_to_string(&stamp_path)
        .unwrap()
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(9)
        .unwrap()
        .to_owned();
    assert_eq!(new_tc, orig_tc);

    // Scenario 10: Modifying `.rsym.toml` takes effect automatically on next `--fresh auto`.
    std::thread::sleep(Duration::from_millis(25));
    fs::write(
        ws.join(".rsym.toml"),
        "[cargo]\nno_default_features = true\nfeatures = [\"feat_b\"]\n",
    )
    .unwrap();

    let (rc_toml_chk, out_toml_chk, _) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--fresh",
            "check",
            "--cache-dir",
            &shards_s,
            "def",
            "cfg_ws::only_feat_a",
        ],
    );
    assert_eq!(rc_toml_chk, EXIT_STALE_SNAPSHOT, "out={out_toml_chk}");
    assert_eq!(
        parse_json_line(&out_toml_chk)["reason"],
        "cargo_config_changed"
    );

    let (rc_toml_auto, out_toml_auto, err_toml_auto) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--fresh",
            "auto",
            "--cache-dir",
            &shards_s,
            "def",
            "cfg_ws::only_feat_b",
        ],
    );
    assert_eq!(
        rc_toml_auto, EXIT_OK,
        ".rsym.toml auto rebuild failed: {err_toml_auto} {out_toml_auto}"
    );
    assert_eq!(parse_json_line(&out_toml_auto)["fresh"], true);
}

/// Scenarios 11 & 12: Copied workspace detection (`WorkspaceRootChanged`) and missing manifest
/// (`Cargo.toml` / `rust-project.json`) + explicit `--world` foreign-CWD protection.
#[test]
fn scenario_11_12_copied_workspace_and_missing_manifest() {
    let tmp = TempDir::new("s11-12");
    let ws_orig = tmp.0.join("ws_orig");
    let ws_copy = tmp.0.join("ws_copy");
    let ws_foreign = tmp.0.join("ws_foreign");
    let shards = tmp.0.join("shards");
    let shards_s = shards.to_string_lossy().into_owned();

    create_simple_ws(&ws_orig, "copy_pkg", "pub fn origin_sym() -> u32 { 11 }\n");
    create_simple_ws(
        &ws_foreign,
        "foreign_pkg",
        "pub fn foreign_sym() -> u32 { 99 }\n",
    );

    let (rc, _, err) = run_rsym(&ws_orig, &["index", "--no-std", "--cache-dir", &shards_s]);
    assert_eq!(rc, EXIT_OK, "orig index failed: {err}");

    // Scenario 11: Copy entire workspace + `.rsym/` to `ws_copy` while keeping `ws_orig` intact!
    copy_dir_recursive(&ws_orig, &ws_copy);

    let (rc_chk, out_chk, _) = run_rsym(
        &ws_copy,
        &[
            "--format",
            "agent",
            "--fresh",
            "check",
            "--cache-dir",
            &shards_s,
            "def",
            "copy_pkg::origin_sym",
        ],
    );
    assert_eq!(rc_chk, EXIT_STALE_SNAPSHOT, "out={out_chk}");
    let vchk = parse_json_line(&out_chk);
    assert_eq!(vchk["reason"], "workspace_root_changed");
    assert_eq!(vchk["fresh"], false);

    let (rc_allow, out_allow, err_allow) = run_rsym(
        &ws_copy,
        &[
            "--format",
            "agent",
            "--fresh",
            "allow",
            "--cache-dir",
            &shards_s,
            "def",
            "copy_pkg::origin_sym",
        ],
    );
    assert_eq!(rc_allow, EXIT_OK, "stderr={err_allow}");
    let vallow = parse_json_line(&out_allow);
    assert_eq!(vallow["fresh"], false);
    assert!(
        vallow["incomplete"]
            .as_array()
            .unwrap()
            .iter()
            .any(|x| x == "workspace_root_changed"),
        "{vallow}"
    );

    let (rc_auto, out_auto, err_auto) = run_rsym(
        &ws_copy,
        &[
            "--format",
            "agent",
            "--fresh",
            "auto",
            "--cache-dir",
            &shards_s,
            "def",
            "copy_pkg::origin_sym",
        ],
    );
    assert_eq!(rc_auto, EXIT_OK, "auto rebuild on copy failed: {err_auto}");
    let vauto = parse_json_line(&out_auto);
    assert_eq!(vauto["fresh"], true);
    assert_eq!(vauto["incomplete"], json!([]));
    let copy_world = MmapWorld::open(&default_world_path(&ws_copy)).unwrap();
    assert!(
        copy_world.workspace_root().ends_with("ws_copy"),
        "expected rebuilt ws_copy root, got {}",
        copy_world.workspace_root()
    );

    // Scenario 12a: Missing `Cargo.toml` (moved away) -> NEVER `fresh=true`!
    fs::rename(ws_copy.join("Cargo.toml"), tmp.0.join("Cargo.toml.moved")).unwrap();
    let (rc_mm_chk, out_mm_chk, _) = run_rsym(
        &ws_copy,
        &[
            "--format",
            "agent",
            "--fresh",
            "check",
            "--cache-dir",
            &shards_s,
            "def",
            "copy_pkg::origin_sym",
        ],
    );
    assert_eq!(rc_mm_chk, EXIT_STALE_SNAPSHOT, "out={out_mm_chk}");
    let vmm = parse_json_line(&out_mm_chk);
    assert_eq!(vmm["fresh"], false);
    assert_eq!(vmm["reason"], "missing_manifest");

    let (rc_mm_allow, out_mm_allow, err_mm_allow) = run_rsym(
        &ws_copy,
        &[
            "--format",
            "agent",
            "--fresh",
            "allow",
            "--cache-dir",
            &shards_s,
            "def",
            "copy_pkg::origin_sym",
        ],
    );
    assert_eq!(rc_mm_allow, EXIT_OK, "stderr={err_mm_allow}");
    let vmma = parse_json_line(&out_mm_allow);
    assert_eq!(vmma["fresh"], false);
    assert!(
        vmma["incomplete"]
            .as_array()
            .unwrap()
            .iter()
            .any(|x| x == "missing_manifest"),
        "{vmma}"
    );

    // Scenario 12b: Explicit `--world` pointing to `ws_copy`'s world queried from `ws_foreign`
    // MUST NEVER rebuild against `ws_foreign/Cargo.toml`!
    let copy_world_s = default_world_path(&ws_copy).to_string_lossy().into_owned();
    let (rc_for, out_for, err_for) = run_rsym(
        &ws_foreign,
        &[
            "--format",
            "agent",
            "--fresh",
            "auto",
            "--world",
            &copy_world_s,
            "--cache-dir",
            &shards_s,
            "def",
            "copy_pkg::origin_sym",
        ],
    );
    assert_eq!(rc_for, EXIT_OK, "stderr={err_for}");
    let vfor = parse_json_line(&out_for);
    assert_eq!(vfor["fresh"], false);
    assert_eq!(vfor["target"]["path"], "copy_pkg::origin_sym");

    // Scenario 12c: Missing `rust-project.json` -> unverifiable (`missing_manifest`).
    let rp_ws = tmp.0.join("rp_ws");
    fs::create_dir_all(rp_ws.join("src")).unwrap();
    fs::write(rp_ws.join("src/lib.rs"), "pub fn rp_fn() -> u32 { 5 }\n").unwrap();
    fs::write(
        rp_ws.join("rust-project.json"),
        json!({
            "crates": [{
                "display_name": "rp_pkg",
                "root_module": "src/lib.rs",
                "edition": "2024",
                "deps": [],
                "is_workspace_member": true
            }]
        })
        .to_string(),
    )
    .unwrap();
    let (rc_rp, _, err_rp) = run_rsym(&rp_ws, &["index", "--no-std", "--cache-dir", &shards_s]);
    assert_eq!(rc_rp, EXIT_OK, "rp index failed: {err_rp}");
    fs::remove_file(rp_ws.join("rust-project.json")).unwrap();

    let (rc_rp_chk, out_rp_chk, _) = run_rsym(
        &rp_ws,
        &[
            "--format",
            "agent",
            "--fresh",
            "check",
            "--cache-dir",
            &shards_s,
            "def",
            "rp_pkg::rp_fn",
        ],
    );
    assert_eq!(rc_rp_chk, EXIT_STALE_SNAPSHOT, "out={out_rp_chk}");
    assert_eq!(parse_json_line(&out_rp_chk)["reason"], "missing_manifest");

    let (rc_rp_allow, out_rp_allow, _) = run_rsym(
        &rp_ws,
        &[
            "--format",
            "agent",
            "--fresh",
            "allow",
            "--cache-dir",
            &shards_s,
            "def",
            "rp_pkg::rp_fn",
        ],
    );
    assert_eq!(rc_rp_allow, EXIT_OK);
    assert_eq!(parse_json_line(&out_rp_allow)["fresh"], false);
}

/// Scenarios 13 & 14: Deleted `plan.bin`, deleted `plan.json`, and deleted `world.ridx.stamp`.
#[test]
fn scenario_13_14_missing_plan_bin_plan_json_and_stamp_recovery() {
    let tmp = TempDir::new("s13-14");
    let ws = tmp.0.join("ws");
    let shards = tmp.0.join("shards");
    let shards_s = shards.to_string_lossy().into_owned();
    create_simple_ws(&ws, "plan_ws", "pub fn initial_sym() -> u32 { 1 }\n");

    let (rc, _, err) = run_rsym(&ws, &["index", "--no-std", "--cache-dir", &shards_s]);
    assert_eq!(rc, EXIT_OK, "index failed: {err}");

    let world_dir = default_world_path(&ws).parent().unwrap().to_path_buf();
    let plan_bin = world_dir.join("plan.bin");
    let plan_json = world_dir.join("plan.json");
    let stamp = world_dir.join("world.ridx.stamp");
    assert!(plan_bin.is_file());
    assert!(plan_json.is_file());
    assert!(stamp.is_file());

    // Scenario 13: Delete `plan.bin` -> transparently falls back to `plan.json` on edit!
    fs::remove_file(&plan_bin).unwrap();
    std::thread::sleep(Duration::from_millis(25));
    fs::write(
        ws.join("src/lib.rs"),
        "pub fn initial_sym() -> u32 { 1 }\npub fn after_plan_bin_del() -> u32 { 2 }\n",
    )
    .unwrap();
    let (rc13, out13, err13) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--fresh",
            "auto",
            "--cache-dir",
            &shards_s,
            "def",
            "plan_ws::after_plan_bin_del",
        ],
    );
    assert_eq!(rc13, EXIT_OK, "stderr={err13}");
    assert_eq!(parse_json_line(&out13)["fresh"], true);
    assert!(plan_bin.is_file(), "plan.bin should be recreated");

    // Scenario 14a: Delete `plan.json` -> recovers cleanly on `--fresh auto`.
    fs::remove_file(&plan_json).unwrap();
    fs::remove_file(&plan_bin).unwrap();
    std::thread::sleep(Duration::from_millis(25));
    fs::write(
        ws.join("src/lib.rs"),
        "pub fn initial_sym() -> u32 { 1 }\npub fn after_plan_json_del() -> u32 { 3 }\n",
    )
    .unwrap();
    let (rc14a, out14a, err14a) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--fresh",
            "auto",
            "--cache-dir",
            &shards_s,
            "def",
            "plan_ws::after_plan_json_del",
        ],
    );
    assert_eq!(rc14a, EXIT_OK, "stderr={err14a}");
    assert_eq!(parse_json_line(&out14a)["fresh"], true);
    assert!(plan_json.is_file(), "plan.json should be recreated");

    // Scenario 14b: Delete `world.ridx.stamp` -> `--fresh check` fails (`missing_stamp`),
    // `--fresh allow` reports `fresh=false`, `--fresh auto` recovers cleanly!
    fs::remove_file(&stamp).unwrap();
    let (rc_chk, out_chk, _) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--fresh",
            "check",
            "--cache-dir",
            &shards_s,
            "def",
            "plan_ws::after_plan_json_del",
        ],
    );
    assert_eq!(rc_chk, EXIT_STALE_SNAPSHOT, "out={out_chk}");
    assert_eq!(parse_json_line(&out_chk)["reason"], "missing_stamp");

    let (rc_allow, out_allow, _) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--fresh",
            "allow",
            "--cache-dir",
            &shards_s,
            "def",
            "plan_ws::after_plan_json_del",
        ],
    );
    assert_eq!(rc_allow, EXIT_OK);
    assert_eq!(parse_json_line(&out_allow)["fresh"], false);

    let (rc14b, out14b, err14b) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--fresh",
            "auto",
            "--cache-dir",
            &shards_s,
            "def",
            "plan_ws::after_plan_json_del",
        ],
    );
    assert_eq!(rc14b, EXIT_OK, "stderr={err14b}");
    assert_eq!(parse_json_line(&out14b)["fresh"], true);
    assert!(stamp.is_file(), "world.ridx.stamp should be recreated");
}

/// Scenarios 15 & 16: Deleted workspace shard AND deleted external dependency CAS shard.
#[test]
fn scenario_15_16_missing_workspace_and_external_cas_shards() {
    let tmp = TempDir::new("s15-16");
    let ext_dep = tmp.0.join("ext_dep");
    let ws = tmp.0.join("ws");
    let shards = tmp.0.join("shards");
    let shards_s = shards.to_string_lossy().into_owned();

    // Create external path dependency outside the workspace (stored in global CAS `shards_dir`!).
    create_simple_ws(&ext_dep, "ext_dep", "pub fn ext_magic() -> u32 { 77 }\n");

    // Create a 2-crate workspace (`crate_a` + `crate_b` depending on `ext_dep`).
    fs::create_dir_all(ws.join("crate_a/src")).unwrap();
    fs::create_dir_all(ws.join("crate_b/src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[workspace]\nmembers = [\"crate_a\", \"crate_b\"]\nresolver = \"2\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("crate_a/Cargo.toml"),
        "[package]\nname = \"crate_a\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("crate_a/src/lib.rs"),
        "pub fn alive_in_a() -> u32 { 1 }\n",
    )
    .unwrap();
    fs::write(
        ws.join("crate_b/Cargo.toml"),
        format!(
            "[package]\nname = \"crate_b\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\
             [dependencies]\next_dep = {{ path = \"{}\" }}\n",
            ext_dep.to_string_lossy().replace('\\', "/")
        ),
    )
    .unwrap();
    fs::write(
        ws.join("crate_b/src/lib.rs"),
        "pub fn target_in_b() -> u32 { ext_dep::ext_magic() }\n",
    )
    .unwrap();

    let (rc, _, err) = run_rsym(&ws, &["index", "--no-std", "--cache-dir", &shards_s]);
    assert_eq!(rc, EXIT_OK, "index failed: {err}");

    let world_path = default_world_path(&ws);
    let world = MmapWorld::open(&world_path).unwrap();
    let cid_b = world.find_crate_by_name("crate_b").expect("crate_b");
    let shard_b = world.shard_path_for(cid_b).expect("shard_b path");
    let cid_ext = world.find_crate_by_name("ext_dep").expect("ext_dep");
    let shard_ext = world.shard_path_for(cid_ext).expect("shard_ext path");
    assert!(shard_b.is_file());
    assert!(shard_ext.is_file());
    drop(world);

    // Scenario 15: Delete workspace shard `crate_b`!
    fs::remove_file(&shard_b).unwrap();

    // 15a. `--fresh check` -> EXIT_STALE_SNAPSHOT (4) with `"missing_shard"` (NOT exit 3!).
    let (rc_chk, out_chk, _) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--fresh",
            "check",
            "--cache-dir",
            &shards_s,
            "symbols",
            "target_in_b",
        ],
    );
    assert_eq!(rc_chk, EXIT_STALE_SNAPSHOT, "out={out_chk}");
    let vchk = parse_json_line(&out_chk);
    assert_eq!(vchk["reason"], "missing_shard");
    assert!(
        vchk["incomplete"]
            .as_array()
            .unwrap()
            .iter()
            .any(|x| x == "missing_shard"),
        "{vchk}"
    );

    // 15b. `--fresh allow` -> reads remaining crate A with `fresh=false` + `"missing_shard"`.
    let (rc_allow, out_allow, err_allow) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--fresh",
            "allow",
            "--cache-dir",
            &shards_s,
            "def",
            "crate_a::alive_in_a",
        ],
    );
    assert_eq!(rc_allow, EXIT_OK, "stderr={err_allow}");
    let vallow = parse_json_line(&out_allow);
    assert_eq!(vallow["fresh"], false);
    assert!(
        vallow["incomplete"]
            .as_array()
            .unwrap()
            .iter()
            .any(|x| x == "missing_shard"),
        "{vallow}"
    );

    // Also verify `batch --fresh allow` propagates `fresh=false` and `"missing_shard"`!
    let (rc_batch, out_batch, err_batch) = run_rsym_with_stdin(
        &ws,
        &["--fresh", "allow", "--cache-dir", &shards_s, "batch"],
        "{\"id\":\"m1\",\"cmd\":\"def\",\"target\":\"crate_a::alive_in_a\"}\n",
    );
    assert_eq!(rc_batch, EXIT_OK, "batch stderr={err_batch}");
    let vb = parse_json_line(&out_batch);
    assert_eq!(vb["fresh"], false);
    assert!(
        vb["incomplete"]
            .as_array()
            .unwrap()
            .iter()
            .any(|x| x == "missing_shard"),
        "batch must report missing_shard: {vb}"
    );

    // 15c. `--fresh auto` -> repairs missing workspace shard & returns `target_in_b` (`fresh=true`)!
    let (rc_auto, out_auto, err_auto) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--fresh",
            "auto",
            "--cache-dir",
            &shards_s,
            "def",
            "crate_b::target_in_b",
        ],
    );
    assert_eq!(
        rc_auto, EXIT_OK,
        "ws shard repair failed: {err_auto} {out_auto}"
    );
    let vauto = parse_json_line(&out_auto);
    assert_eq!(vauto["fresh"], true);
    assert_eq!(vauto["incomplete"], json!([]));
    assert!(shard_b.is_file(), "repaired workspace shard must exist");

    // Scenario 16: Delete external dependency CAS shard `ext_dep`!
    fs::remove_file(&shard_ext).unwrap();

    let (rc_echk, out_echk, _) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--fresh",
            "check",
            "--cache-dir",
            &shards_s,
            "def",
            "ext_dep::ext_magic",
        ],
    );
    assert_eq!(rc_echk, EXIT_STALE_SNAPSHOT, "out={out_echk}");
    assert_eq!(parse_json_line(&out_echk)["reason"], "missing_shard");

    let (rc_eauto, out_eauto, err_eauto) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--fresh",
            "auto",
            "--cache-dir",
            &shards_s,
            "def",
            "ext_dep::ext_magic",
        ],
    );
    assert_eq!(
        rc_eauto, EXIT_OK,
        "external CAS shard repair failed: {err_eauto} {out_eauto}"
    );
    let veauto = parse_json_line(&out_eauto);
    assert_eq!(veauto["fresh"], true);
    assert_eq!(veauto["incomplete"], json!([]));
    assert!(
        shard_ext.is_file(),
        "repaired external CAS shard must exist"
    );
}

/// Scenarios 17 & 18: `OUT_DIR/generated.rs` appear / modify / delete lifecycle, AND distinct CAS
/// shard keys (`<blake3>.ridx`) whenever `OUT_DIR/generated.rs` content changes.
#[test]
fn scenario_17_18_out_dir_generated_lifecycle_and_distinct_cas_keys() {
    let tmp = TempDir::new("s17-18");
    let ws = tmp.0.join("ws");
    let shards = tmp.0.join("shards");
    let shards_s = shards.to_string_lossy().into_owned();
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"gen_pkg\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    fs::write(ws.join("build.rs"), "fn main() {}\n").unwrap();
    fs::write(
        ws.join("src/lib.rs"),
        "include!(concat!(env!(\"OUT_DIR\"), \"/generated.rs\"));\npub fn host_fn() -> u32 { 1 }\n",
    )
    .unwrap();

    // 17a: Index BEFORE `OUT_DIR/generated.rs` exists.
    let (rc0, _, err0) = run_rsym(&ws, &["index", "--no-std", "--cache-dir", &shards_s]);
    assert_eq!(rc0, EXIT_OK, "initial index failed: {err0}");

    let (rc_miss, _, _) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--fresh",
            "check",
            "--cache-dir",
            &shards_s,
            "def",
            "gen_pkg::gen_sym_v1",
        ],
    );
    assert_eq!(rc_miss, EXIT_AMBIGUOUS_OR_UNRESOLVED);

    // Generated file appears under `target/debug/build/gen_pkg-<hex>/out/generated.rs`!
    let out_dir = ws.join("target/debug/build/gen_pkg-0123456789abcdef/out");
    fs::create_dir_all(&out_dir).unwrap();
    let gen_rs = out_dir.join("generated.rs");
    std::thread::sleep(Duration::from_millis(25));
    fs::write(&gen_rs, "pub fn gen_sym_v1() -> u32 { 10 }\n").unwrap();

    let (rc_chk1, out_chk1, _) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--fresh",
            "check",
            "--cache-dir",
            &shards_s,
            "def",
            "gen_pkg::gen_sym_v1",
        ],
    );
    assert_eq!(rc_chk1, EXIT_STALE_SNAPSHOT, "out={out_chk1}");
    assert_eq!(
        parse_json_line(&out_chk1)["reason"],
        "generated_file_changed"
    );

    let (rc_auto1, out_auto1, err_auto1) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--fresh",
            "auto",
            "--cache-dir",
            &shards_s,
            "def",
            "gen_pkg::gen_sym_v1",
        ],
    );
    assert_eq!(rc_auto1, EXIT_OK, "stderr={err_auto1} out={out_auto1}");
    assert_eq!(parse_json_line(&out_auto1)["fresh"], true);

    let world_path = default_world_path(&ws);
    let w1 = MmapWorld::open(&world_path).unwrap();
    let cid1 = w1.find_crate_by_name("gen_pkg").unwrap();
    let shard_v1 = w1.shard_path_for(cid1).unwrap();
    drop(w1);

    // 17b & 18: Modify `generated.rs` while `src/lib.rs` is UNTOUCHED!
    std::thread::sleep(Duration::from_millis(25));
    fs::write(&gen_rs, "pub fn gen_sym_v2() -> u32 { 20 }\n").unwrap();

    let (rc_chk2, out_chk2, _) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--fresh",
            "check",
            "--cache-dir",
            &shards_s,
            "def",
            "gen_pkg::gen_sym_v1",
        ],
    );
    assert_eq!(rc_chk2, EXIT_STALE_SNAPSHOT, "out={out_chk2}");
    assert_eq!(
        parse_json_line(&out_chk2)["reason"],
        "generated_file_changed"
    );

    let (rc_auto2, out_auto2, err_auto2) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--fresh",
            "auto",
            "--cache-dir",
            &shards_s,
            "def",
            "gen_pkg::gen_sym_v2",
        ],
    );
    assert_eq!(rc_auto2, EXIT_OK, "stderr={err_auto2} out={out_auto2}");
    assert_eq!(parse_json_line(&out_auto2)["fresh"], true);

    // Scenario 18: Two distinct `<blake3>.ridx` CAS keys for the two `generated.rs` contents!
    let w2 = MmapWorld::open(&world_path).unwrap();
    let cid2 = w2.find_crate_by_name("gen_pkg").unwrap();
    let shard_v2 = w2.shard_path_for(cid2).unwrap();
    drop(w2);
    assert_ne!(
        shard_v1.file_name(),
        shard_v2.file_name(),
        "CAS shard key must change when OUT_DIR/generated.rs changes: {shard_v1:?} vs {shard_v2:?}"
    );
    assert!(shard_v1.is_file() && shard_v2.is_file());

    // 17c: Delete `generated.rs` -> stale symbol removed!
    std::thread::sleep(Duration::from_millis(25));
    fs::remove_file(&gen_rs).unwrap();
    let (rc_chk3, out_chk3, _) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--fresh",
            "check",
            "--cache-dir",
            &shards_s,
            "def",
            "gen_pkg::gen_sym_v2",
        ],
    );
    assert_eq!(rc_chk3, EXIT_STALE_SNAPSHOT, "out={out_chk3}");
    assert_eq!(
        parse_json_line(&out_chk3)["reason"],
        "generated_file_changed"
    );

    let (rc_auto3, out_auto3, _) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--fresh",
            "auto",
            "--cache-dir",
            &shards_s,
            "def",
            "gen_pkg::gen_sym_v2",
        ],
    );
    assert_eq!(
        rc_auto3, EXIT_AMBIGUOUS_OR_UNRESOLVED,
        "deleted generated.rs symbol must be removed: {out_auto3}"
    );
    assert_eq!(parse_json_line(&out_auto3)["fresh"], true);
}

/// Scenarios 19 & 20: Stale `@<snap8>.<c>.<d>` handle rejection after rebuild, plus concurrent
/// readers during index publication and truncated interrupted stamp recovery.
#[test]
fn scenario_19_20_stale_handle_and_concurrent_readers_and_truncated_stamp() {
    let tmp = TempDir::new("s19-20");
    let ws = tmp.0.join("ws");
    let shards = tmp.0.join("shards");
    let shards_s = shards.to_string_lossy().into_owned();
    create_simple_ws(&ws, "snap_ws", "pub fn stable_fn() -> u32 { 1 }\n");

    let (rc, _, err) = run_rsym(&ws, &["index", "--no-std", "--cache-dir", &shards_s]);
    assert_eq!(rc, EXIT_OK, "index failed: {err}");

    // Scenario 19: Capture handle `@<snap1>.<c>.<d>`, rebuild -> reject old handle!
    let (rc_s, out_s, _) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--fresh",
            "check",
            "--cache-dir",
            &shards_s,
            "symbols",
            "stable_fn",
        ],
    );
    assert_eq!(rc_s, EXIT_OK);
    let vs = parse_json_line(&out_s);
    let old_handle = vs["items"][0]["id"].as_str().unwrap().to_owned();
    let snap1 = vs["snapshot"].as_str().unwrap().to_owned();

    std::thread::sleep(Duration::from_millis(25));
    fs::write(
        ws.join("src/lib.rs"),
        "pub fn stable_fn() -> u32 { 2 }\npub fn added_fn() -> u32 { 3 }\n",
    )
    .unwrap();
    let (rc_reb, out_reb, err_reb) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--fresh",
            "auto",
            "--cache-dir",
            &shards_s,
            "def",
            "snap_ws::added_fn",
        ],
    );
    assert_eq!(rc_reb, EXIT_OK, "rebuild failed: {err_reb}");
    let snap2 = parse_json_line(&out_reb)["snapshot"]
        .as_str()
        .unwrap()
        .to_owned();
    assert_ne!(snap1, snap2);

    let (rc_old, out_old, _) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--fresh",
            "check",
            "--cache-dir",
            &shards_s,
            "def",
            &old_handle,
        ],
    );
    assert_eq!(rc_old, EXIT_STALE_SNAPSHOT, "out={out_old}");
    let vold = parse_json_line(&out_old);
    assert_eq!(vold["expected_snapshot"], snap1);
    assert_eq!(vold["snapshot"], snap2);

    // Scenario 20a: Concurrent readers + writer publication never crash or corrupt JSON.
    let stop_at = Instant::now() + Duration::from_millis(400);
    let ws_r = ws.clone();
    let sh_r = shards_s.clone();
    let reader = std::thread::spawn(move || {
        let mut count = 0usize;
        while Instant::now() < stop_at || count < 3 {
            let (rc, out, err) = run_rsym(
                &ws_r,
                &[
                    "--format",
                    "agent",
                    "--fresh",
                    "allow",
                    "--cache-dir",
                    &sh_r,
                    "def",
                    "snap_ws::stable_fn",
                ],
            );
            assert_eq!(
                rc, EXIT_OK,
                "concurrent reader failed: stderr={err} out={out}"
            );
            let v = parse_json_line(&out);
            assert_eq!(v["target"]["path"], "snap_ws::stable_fn");
            count += 1;
        }
    });
    for i in 0..3u32 {
        std::thread::sleep(Duration::from_millis(25));
        fs::write(
            ws.join("src/lib.rs"),
            format!(
                "pub fn stable_fn() -> u32 {{ {} }}\npub fn gen_{i}() {{}}\n",
                i + 10
            ),
        )
        .unwrap();
        let (rc_w, _, err_w) = run_rsym(&ws, &["index", "--no-std", "--cache-dir", &shards_s]);
        assert_eq!(rc_w, EXIT_OK, "writer {i} failed: {err_w}");
    }
    reader.join().unwrap();

    // Scenario 20b: Truncated interrupted stamp leaves previous snapshot readable & auto-recovers.
    let stamp_path = default_world_path(&ws).with_extension("ridx.stamp");
    let full_stamp = fs::read_to_string(&stamp_path).unwrap();
    let half = full_stamp.len() / 2;
    fs::write(&stamp_path, &full_stamp[..half]).unwrap();

    let (rc_tc, out_tc, _) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--fresh",
            "check",
            "--cache-dir",
            &shards_s,
            "def",
            "snap_ws::stable_fn",
        ],
    );
    assert_eq!(rc_tc, EXIT_STALE_SNAPSHOT, "out={out_tc}");
    assert_eq!(parse_json_line(&out_tc)["reason"], "incomplete_publication");

    let (rc_ta, out_ta, err_ta) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--fresh",
            "allow",
            "--cache-dir",
            &shards_s,
            "def",
            "snap_ws::stable_fn",
        ],
    );
    assert_eq!(rc_ta, EXIT_OK, "stderr={err_ta}");
    assert_eq!(parse_json_line(&out_ta)["fresh"], false);

    let (rc_tauto, out_tauto, err_tauto) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--fresh",
            "auto",
            "--cache-dir",
            &shards_s,
            "def",
            "snap_ws::stable_fn",
        ],
    );
    assert_eq!(rc_tauto, EXIT_OK, "stderr={err_tauto}");
    assert_eq!(parse_json_line(&out_tauto)["fresh"], true);
}

/// Scenarios 21 & 22: `rsym index status`, `rsym cache info`, `rsym cache gc --dry-run` / `gc`,
/// preserving active shards, held locks, shared global CAS, AND `.orvek/` untouched isolation.
#[test]
fn scenario_21_22_cache_info_gc_index_status_and_orvek_isolation() {
    let tmp = TempDir::new("s21-22");
    let ws = tmp.0.join("ws");
    let shards = tmp.0.join("shards");
    let shards_s = shards.to_string_lossy().into_owned();
    create_simple_ws(&ws, "gc_ws", "pub fn gc_alive() -> u32 { 100 }\n");

    // Scenario 22: Pre-existing `.orvek/` directory in workspace must stay 100% untouched.
    let orvek_dir = ws.join(".orvek");
    fs::create_dir_all(&orvek_dir).unwrap();
    fs::write(orvek_dir.join("world.ridx"), b"ORVEK_LEGACY_WORLD").unwrap();
    fs::write(orvek_dir.join("sentinel.txt"), b"DO_NOT_TOUCH").unwrap();

    let (rc, _, err) = run_rsym(&ws, &["index", "--no-std", "--cache-dir", &shards_s]);
    assert_eq!(rc, EXIT_OK, "index failed: {err}");

    let world_path = default_world_path(&ws);
    let world_dir = world_path.parent().unwrap();
    let ws_shards_dir = world_dir.join("shards");
    let ws_locks_dir = ws_shards_dir.join(".locks");
    fs::create_dir_all(&ws_locks_dir).unwrap();

    // Plant 30 stale unreferenced workspace shards + 2 stale locks (1 held, 1 unheld)
    // + 1 inactive version dir `.rsym/f0-s0/` + 1 shared global CAS shard.
    for i in 0..30usize {
        fs::write(
            ws_shards_dir.join(format!("deadbeef{i:056}.ridx")),
            vec![0xAAu8; 512],
        )
        .unwrap();
    }
    let unheld_lock = ws_locks_dir.join("stale_unheld.lock");
    let held_lock_path = ws_locks_dir.join("active_reader.lock");
    fs::write(&unheld_lock, b"").unwrap();
    let held_lock_file = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(&held_lock_path)
        .unwrap();
    held_lock_file.lock().expect("acquire active lock");

    let inactive_dir = ws.join(".rsym/f0-s0");
    fs::create_dir_all(&inactive_dir).unwrap();
    fs::write(inactive_dir.join("world.ridx"), vec![0xBBu8; 1024]).unwrap();

    fs::create_dir_all(&shards).unwrap();
    let shared_global_shard =
        shards.join("cafebabe00000000000000000000000000000000000000000000000000000000.ridx");
    fs::write(&shared_global_shard, vec![0xCCu8; 1024]).unwrap();

    // 21a. `rsym index status --json` (and verify zero duplicate JSON keys!)
    let (rc_st, out_st, err_st) = run_rsym(
        &ws,
        &["index", "status", "--json", "--cache-dir", &shards_s],
    );
    assert_eq!(rc_st, EXIT_OK, "index status failed: {err_st}");
    // Verify `format_version`, `semantic_version`, `compat_dir` each appear once in the top-level
    // `data` object (never duplicated by `#[serde(flatten)]`).
    let data_section = out_st
        .split_once("\"compatibility\"")
        .map_or(out_st.as_str(), |(head, _)| head);
    for key in [
        "\"format_version\":",
        "\"semantic_version\":",
        "\"compat_dir\":",
    ] {
        assert_eq!(
            data_section.matches(key).count(),
            1,
            "duplicate key {key} in index status JSON:\n{out_st}"
        );
    }
    let vst: Value = serde_json::from_str(&out_st).expect("valid index status json");
    assert_eq!(vst["data"]["format_version"], FORMAT_VERSION);
    assert_eq!(vst["data"]["semantic_version"], SEMANTIC_VERSION);
    assert_eq!(vst["data"]["status"], "fresh");
    assert_eq!(vst["data"]["reason"], "fresh");
    assert!(vst["data"]["last_built_unix_secs"].as_u64().is_some());
    assert_eq!(vst["data"]["cache"]["ws_shards_reclaimable"], 30);
    assert!(
        vst["data"]["cache"]["ws_shards_referenced"]
            .as_u64()
            .unwrap()
            >= 1
    );

    // 21b. `rsym cache info --json`
    let (rc_ci, out_ci, err_ci) =
        run_rsym(&ws, &["cache", "info", "--json", "--cache-dir", &shards_s]);
    assert_eq!(rc_ci, EXIT_OK, "cache info failed: {err_ci}");
    let vci: Value = serde_json::from_str(&out_ci).expect("valid cache info json");
    assert_eq!(vci["data"]["ws_shards_reclaimable"], 30);
    assert_eq!(vci["data"]["ws_shards_referenced"], 1);
    assert_eq!(
        vci["data"]["inactive_version_dirs"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    assert!(vci["data"]["global_shards_total"].as_u64().unwrap() >= 1);

    // 21c. `rsym cache gc --dry-run --min-age-secs 0 --json`
    let (rc_dry, out_dry, err_dry) = run_rsym(
        &ws,
        &[
            "cache",
            "gc",
            "--dry-run",
            "--min-age-secs",
            "0",
            "--json",
            "--cache-dir",
            &shards_s,
        ],
    );
    assert_eq!(rc_dry, EXIT_OK, "cache gc dry-run failed: {err_dry}");
    let vdry: Value = serde_json::from_str(&out_dry).expect("valid dry-run json");
    assert_eq!(vdry["data"]["dry_run"], true);
    assert_eq!(vdry["data"]["ws_shards_removed"], 30);
    assert!(vdry["data"]["ws_locks_removed"].as_u64().unwrap() >= 1);
    assert_eq!(vdry["data"]["inactive_dirs_removed"], 1);
    assert_eq!(vdry["data"]["global_shards_removed"], 0);
    assert!(
        ws_shards_dir
            .join(format!("deadbeef{:056}.ridx", 0))
            .is_file(),
        "dry-run must NOT delete files"
    );

    // 21d. Real `rsym cache gc --min-age-secs 0 --json`
    let (rc_gc, out_gc, err_gc) = run_rsym(
        &ws,
        &[
            "cache",
            "gc",
            "--min-age-secs",
            "0",
            "--json",
            "--cache-dir",
            &shards_s,
        ],
    );
    assert_eq!(rc_gc, EXIT_OK, "cache gc failed: {err_gc}");
    let vgc: Value = serde_json::from_str(&out_gc).expect("valid gc json");
    assert_eq!(vgc["data"]["dry_run"], false);
    assert_eq!(vgc["data"]["ws_shards_removed"], 30);
    assert!(vgc["data"]["ws_locks_removed"].as_u64().unwrap() >= 1);
    assert_eq!(vgc["data"]["inactive_dirs_removed"], 1);
    assert_eq!(vgc["data"]["global_shards_removed"], 0);
    assert!(vgc["data"]["protected_active_shards"].as_u64().unwrap() >= 1);

    // Active shard, held lock, shared global CAS, markers, config-state, and `.orvek/` all intact!
    assert!(!unheld_lock.exists());
    assert!(held_lock_path.is_file(), "held lock must be preserved");
    assert!(
        !inactive_dir.exists(),
        "inactive version dir must be reclaimed"
    );
    assert!(
        shared_global_shard.is_file(),
        "shared global CAS must be preserved unless --global is passed"
    );
    assert!(ws.join(".rsym/config-state.json").is_file());
    assert!(ws.join(".rsym/.gitignore").is_file());
    assert!(ws.join(".rsym/CACHEDIR.TAG").is_file());
    drop(held_lock_file);

    // Index still verifies fresh and answers queries after GC!
    let (rc_after, out_after, err_after) = run_rsym(
        &ws,
        &[
            "--format",
            "agent",
            "--fresh",
            "check",
            "--cache-dir",
            &shards_s,
            "def",
            "gc_ws::gc_alive",
        ],
    );
    assert_eq!(rc_after, EXIT_OK, "stderr={err_after}");
    assert_eq!(parse_json_line(&out_after)["fresh"], true);

    // Scenario 22: Even with `--global`, `.orvek/` stays 100% untouched!
    let (rc_g2, _, err_g2) = run_rsym(
        &ws,
        &[
            "cache",
            "gc",
            "--global",
            "--min-age-secs",
            "0",
            "--cache-dir",
            &shards_s,
        ],
    );
    assert_eq!(rc_g2, EXIT_OK, "global gc failed: {err_g2}");
    assert_eq!(
        fs::read(orvek_dir.join("world.ridx")).unwrap(),
        b"ORVEK_LEGACY_WORLD"
    );
    assert_eq!(
        fs::read(orvek_dir.join("sentinel.txt")).unwrap(),
        b"DO_NOT_TOUCH"
    );
}

/// Regression: passing `--manifest <other_ws>/Cargo.toml` from inside an indexed workspace MUST
/// target `<other_ws>/.rsym/f1-s1/world.ridx` and NEVER inspect or overwrite CWD's index!
#[test]
fn explicit_manifest_from_another_indexed_workspace_never_clobbers_cwd_world() {
    let tmp = TempDir::new("explicit-manifest-iso");
    let ws_a = tmp.0.join("ws_a");
    let ws_b = tmp.0.join("ws_b");
    let shards = tmp.0.join("shards");
    let shards_s = shards.to_string_lossy().into_owned();
    create_simple_ws(&ws_a, "pkg_a", "pub fn fn_a() -> u32 { 1 }\n");
    create_simple_ws(&ws_b, "pkg_b", "pub fn fn_b() -> u32 { 2 }\n");

    let (rc_a, _, err_a) = run_rsym(&ws_a, &["index", "--no-std", "--cache-dir", &shards_s]);
    assert_eq!(rc_a, EXIT_OK, "index ws_a failed: {err_a}");
    let world_a = default_world_path(&ws_a);
    let world_b = default_world_path(&ws_b);
    assert!(world_a.is_file() && !world_b.exists());

    let manifest_b = ws_b.join("Cargo.toml").to_string_lossy().into_owned();

    // `index status --manifest <ws_b>` from CWD=ws_a reports ws_b as missing, NOT ws_a!
    let (rc_st, out_st, err_st) = run_rsym(
        &ws_a,
        &[
            "--manifest",
            &manifest_b,
            "index",
            "status",
            "--json",
            "--cache-dir",
            &shards_s,
        ],
    );
    assert_eq!(rc_st, EXIT_OK, "status stderr={err_st}");
    let vst: Value = serde_json::from_str(&out_st).unwrap();
    assert_eq!(vst["data"]["reason"], "missing");
    assert!(
        vst["data"]["world_path"].as_str().unwrap().contains("ws_b"),
        "expected ws_b world_path, got: {vst}"
    );

    // `--fresh auto def pkg_b::fn_b --manifest <ws_b>` from CWD=ws_a builds ws_b's world
    // and leaves ws_a's world 100% intact and fresh!
    let (rc_q, out_q, err_q) = run_rsym(
        &ws_a,
        &[
            "--manifest",
            &manifest_b,
            "--format",
            "agent",
            "--fresh",
            "auto",
            "--cache-dir",
            &shards_s,
            "def",
            "pkg_b::fn_b",
        ],
    );
    assert_eq!(rc_q, EXIT_OK, "query ws_b failed: {err_q} {out_q}");
    assert_eq!(parse_json_line(&out_q)["fresh"], true);
    assert!(world_b.is_file(), "ws_b world must be created");

    let (rc_chk_a, out_chk_a, err_chk_a) = run_rsym(
        &ws_a,
        &[
            "--format",
            "agent",
            "--fresh",
            "check",
            "--cache-dir",
            &shards_s,
            "def",
            "pkg_a::fn_a",
        ],
    );
    assert_eq!(
        rc_chk_a, EXIT_OK,
        "ws_a must stay fresh and uncorrupted: {err_chk_a} {out_chk_a}"
    );
    assert_eq!(parse_json_line(&out_chk_a)["fresh"], true);
}

/// Regression: `rsym lsp` preserves `config-state.json` `ExplicitCli` across version upgrades and
/// background indexing, AND auto-repairs mid-session lazy shard deletions!
#[test]
fn lsp_preserves_config_state_across_upgrade_and_repairs_mid_session_missing_shard() {
    let tmp = TempDir::new("lsp-cfg-and-lazy-shard");
    let ws = tmp.0.join("ws");
    let shards = tmp.0.join("shards");
    let shards_s = shards.to_string_lossy().into_owned();

    fs::create_dir_all(ws.join("crate_a/src")).unwrap();
    fs::create_dir_all(ws.join("crate_b/src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[workspace]\nmembers = [\"crate_a\", \"crate_b\"]\nresolver = \"2\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("crate_a/Cargo.toml"),
        "[package]\nname = \"crate_a\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n\
         [features]\ndefault = [\"feat_def\"]\nfeat_def = []\nfeat_a = []\n",
    )
    .unwrap();
    fs::write(
        ws.join("crate_a/src/lib.rs"),
        "#[cfg(feature = \"feat_def\")]\npub fn only_default_lsp() -> u32 { 1 }\n\
         #[cfg(feature = \"feat_a\")]\npub fn only_feat_a_lsp() -> u32 { 2 }\n",
    )
    .unwrap();
    fs::write(
        ws.join("crate_b/Cargo.toml"),
        "[package]\nname = \"crate_b\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("crate_b/src/lib.rs"),
        "pub fn lazy_target_b() -> u32 { 7 }\n",
    )
    .unwrap();

    // 1. Index via CLI with explicit `--no-std --no-default-features --features feat_a`.
    let (rc, _, err) = run_rsym(
        &ws,
        &[
            "index",
            "--no-std",
            "--no-default-features",
            "--features",
            "feat_a",
            "--cache-dir",
            &shards_s,
        ],
    );
    assert_eq!(rc, EXIT_OK, "cli index failed: {err}");

    // 2. Simulate version upgrade: delete `.rsym/f1-s1/` while keeping `.rsym/config-state.json`!
    let world_dir = default_world_path(&ws).parent().unwrap().to_path_buf();
    fs::remove_dir_all(&world_dir).unwrap();

    // 3. Launch `rsym lsp` WITHOUT `--features` or `--no-std` -> background indexer MUST preserve
    //    `feat_a` + `no_default_features` + `no-std` from `config-state.json`!
    let root_uri = rsym_lsp::proto::path_to_uri(&ws).unwrap();
    let mut lsp = LspProcClient::spawn(
        &ws,
        &[
            "--no-diagnostics",
            "--no-proc-macros",
            "--cache-dir",
            &shards_s,
        ],
    );
    let _ = lsp.request(
        1,
        "initialize",
        json!({ "rootUri": root_uri, "capabilities": {} }),
    );
    lsp.notify("initialized", json!({}));
    let _ = lsp.wait_progress_end();

    let syms_a = lsp.request(2, "workspace/symbol", json!({ "query": "only_feat_a_lsp" }));
    assert!(
        syms_a
            .as_array()
            .is_some_and(|a| a.iter().any(|s| s["name"] == "only_feat_a_lsp")),
        "LSP background index must preserve ExplicitCli features from config-state.json: {syms_a}"
    );
    let syms_def = lsp.request(
        3,
        "workspace/symbol",
        json!({ "query": "only_default_lsp" }),
    );
    assert!(
        syms_def.as_array().is_some_and(Vec::is_empty),
        "LSP must preserve no_default_features from config-state.json: {syms_def}"
    );

    // 4. Mid-session lazy shard deletion: delete all workspace shards while LSP is running,
    //    query unloaded `crate_b` -> LSP detects `missing_shard_count() > 0` and repairs!
    let ws_shards_dir = world_dir.join("shards");
    for entry in fs::read_dir(&ws_shards_dir).unwrap().flatten() {
        if entry.path().extension().and_then(|e| e.to_str()) == Some("ridx") {
            fs::remove_file(entry.path()).unwrap();
        }
    }
    let _ = lsp.request(4, "workspace/symbol", json!({ "query": "lazy_target_b" }));
    let _ = lsp.wait_progress_end();

    let syms_b = lsp.request(5, "workspace/symbol", json!({ "query": "lazy_target_b" }));
    assert!(
        syms_b
            .as_array()
            .is_some_and(|a| a.iter().any(|s| s["name"] == "lazy_target_b")),
        "LSP must recover deleted shard mid-session: {syms_b}"
    );
    // Verify `config-state.json` features ALSO survived the mid-session repair!
    let syms_a_after = lsp.request(6, "workspace/symbol", json!({ "query": "only_feat_a_lsp" }));
    assert!(
        syms_a_after
            .as_array()
            .is_some_and(|a| a.iter().any(|s| s["name"] == "only_feat_a_lsp")),
        "mid-session repair must preserve ExplicitCli features: {syms_a_after}"
    );
    lsp.shutdown();
}

/// Regression: `rsym batch` mid-stream lazy shard deletion repairs & retries once under
/// `--fresh auto`, and propagates sticky `fresh: false` + `missing_shard` under `--fresh allow`.
#[test]
fn batch_mid_stream_lazy_shard_repair_and_sticky_allow_honesty() {
    let tmp = TempDir::new("batch-lazy-shard");
    let ws = tmp.0.join("ws");
    let shards = tmp.0.join("shards");
    let shards_s = shards.to_string_lossy().into_owned();

    fs::create_dir_all(ws.join("crate_a/src")).unwrap();
    fs::create_dir_all(ws.join("crate_b/src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[workspace]\nmembers = [\"crate_a\", \"crate_b\"]\nresolver = \"2\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("crate_a/Cargo.toml"),
        "[package]\nname = \"crate_a\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("crate_a/src/lib.rs"),
        "pub fn batch_a() -> u32 { 1 }\n",
    )
    .unwrap();
    fs::write(
        ws.join("crate_b/Cargo.toml"),
        "[package]\nname = \"crate_b\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("crate_b/src/lib.rs"),
        "pub fn batch_b() -> u32 { 2 }\n",
    )
    .unwrap();

    let (rc, _, err) = run_rsym(&ws, &["index", "--no-std", "--cache-dir", &shards_s]);
    assert_eq!(rc, EXIT_OK, "index failed: {err}");
    let ws_shards_dir = default_world_path(&ws).parent().unwrap().join("shards");

    let remove_ws_shards = || {
        for entry in fs::read_dir(&ws_shards_dir).unwrap().flatten() {
            if entry.path().extension().and_then(|e| e.to_str()) == Some("ridx") {
                fs::remove_file(entry.path()).unwrap();
            }
        }
    };

    // 1. Under `--fresh allow`: mid-stream shard deletion marks BOTH the missing-crate line AND
    //    subsequent lines on the broken snapshot with `fresh: false` + `"missing_shard"`.
    {
        let mut child = Command::new(rsym_bin())
            .current_dir(&ws)
            .args(["--fresh", "allow", "--cache-dir", &shards_s, "batch"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let mut stdin = child.stdin.take().unwrap();
        let mut stdout = BufReader::new(child.stdout.take().unwrap());

        writeln!(
            stdin,
            "{{\"id\":\"a1\",\"cmd\":\"def\",\"target\":\"crate_a::batch_a\"}}"
        )
        .unwrap();
        stdin.flush().unwrap();
        let mut l1 = String::new();
        stdout.read_line(&mut l1).unwrap();
        let v1 = parse_json_line(&l1);
        assert_eq!(v1["fresh"], true);

        remove_ws_shards();

        writeln!(
            stdin,
            "{{\"id\":\"b1\",\"cmd\":\"def\",\"target\":\"crate_b::batch_b\"}}"
        )
        .unwrap();
        stdin.flush().unwrap();
        let mut l2 = String::new();
        stdout.read_line(&mut l2).unwrap();
        let v2 = parse_json_line(&l2);
        assert_eq!(v2["fresh"], false, "{v2}");
        assert!(
            v2["incomplete"]
                .as_array()
                .unwrap()
                .iter()
                .any(|x| x == "missing_shard"),
            "{v2}"
        );

        // Subsequent query on cached crate_a must STILL stay honestly `fresh: false` + `missing_shard`.
        writeln!(
            stdin,
            "{{\"id\":\"a2\",\"cmd\":\"def\",\"target\":\"crate_a::batch_a\"}}"
        )
        .unwrap();
        stdin.flush().unwrap();
        let mut l3 = String::new();
        stdout.read_line(&mut l3).unwrap();
        let v3 = parse_json_line(&l3);
        assert_eq!(v3["fresh"], false, "{v3}");
        assert!(
            v3["incomplete"]
                .as_array()
                .unwrap()
                .iter()
                .any(|x| x == "missing_shard"),
            "{v3}"
        );

        drop(stdin);
        assert!(child.wait().unwrap().success());
    }

    // Re-index cleanly so shards exist before testing `--fresh auto` mid-stream repair.
    let (rc_re, _, err_re) = run_rsym(&ws, &["index", "--no-std", "--cache-dir", &shards_s]);
    assert_eq!(rc_re, EXIT_OK, "reindex failed: {err_re}");

    // 2. Under `--fresh auto`: mid-stream shard deletion automatically repairs ONCE and resolves
    //    `crate_b::batch_b` cleanly with `fresh: true`!
    {
        let mut child = Command::new(rsym_bin())
            .current_dir(&ws)
            .args(["--fresh", "auto", "--cache-dir", &shards_s, "batch"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let mut stdin = child.stdin.take().unwrap();
        let mut stdout = BufReader::new(child.stdout.take().unwrap());

        writeln!(
            stdin,
            "{{\"id\":\"a1\",\"cmd\":\"def\",\"target\":\"crate_a::batch_a\"}}"
        )
        .unwrap();
        stdin.flush().unwrap();
        let mut l1 = String::new();
        stdout.read_line(&mut l1).unwrap();
        assert_eq!(parse_json_line(&l1)["fresh"], true);

        remove_ws_shards();

        writeln!(
            stdin,
            "{{\"id\":\"b1\",\"cmd\":\"def\",\"target\":\"crate_b::batch_b\"}}"
        )
        .unwrap();
        stdin.flush().unwrap();
        let mut l2 = String::new();
        stdout.read_line(&mut l2).unwrap();
        let v2 = parse_json_line(&l2);
        assert_eq!(v2["resolution"], "unique", "{v2}");
        assert_eq!(v2["fresh"], true, "{v2}");
        assert_eq!(v2["incomplete"], json!([]), "{v2}");
        assert_eq!(v2["target"]["path"], "crate_b::batch_b");

        drop(stdin);
        assert!(child.wait().unwrap().success());
    }
}
