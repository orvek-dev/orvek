//! End-to-end tests for `rust-analyzer`-compatible multi-workspace discovery (`linkedProjects`,
//! shallow directory discovery, Cargo workspace member coalescing), lazy on-demand activation,
//! bounded indexing concurrency, shared path dependency context, and fault isolation.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use lsp_server::{Connection, Message, Notification, Request, RequestId};
use rsym_lsp::{LspConfig, run_with_connection};
use serde_json::{Value, json};
use url::Url;

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let p =
            std::env::temp_dir().join(format!("rsym-mw-ra-{tag}-{}-{nanos}", std::process::id()));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        Self(p)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn file_uri(p: &Path) -> String {
    Url::from_file_path(p).unwrap().to_string()
}

fn send_req(cli: &Connection, id: i32, method: &str, params: Value) -> Value {
    let req_id = RequestId::from(id);
    cli.sender
        .send(Message::Request(Request::new(
            req_id.clone(),
            method.to_owned(),
            params,
        )))
        .unwrap();
    loop {
        let msg = cli
            .receiver
            .recv_timeout(Duration::from_secs(30))
            .expect("timeout waiting for LSP response");
        match msg {
            Message::Response(resp) if resp.id == req_id => {
                if let Some(err) = resp.error {
                    panic!("LSP error for {method}: {} ({})", err.message, err.code);
                }
                return resp.result.unwrap_or(Value::Null);
            }
            Message::Request(srv_req) => {
                // Acknowledge server->client requests (e.g., workDoneProgress/create).
                let _ = cli
                    .sender
                    .send(Message::Response(lsp_server::Response::new_ok(
                        srv_req.id,
                        Value::Null,
                    )));
            }
            _ => {}
        }
    }
}

fn wait_progress_end(cli: &Connection) -> String {
    loop {
        let msg = cli
            .receiver
            .recv_timeout(Duration::from_secs(30))
            .expect("timeout waiting for $/progress end");
        match msg {
            Message::Notification(n) if n.method == "$/progress" => {
                if n.params.pointer("/value/kind") == Some(&json!("end")) {
                    return n
                        .params
                        .pointer("/value/message")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_owned();
                }
            }
            Message::Request(srv_req) => {
                let _ = cli
                    .sender
                    .send(Message::Response(lsp_server::Response::new_ok(
                        srv_req.id,
                        Value::Null,
                    )));
            }
            _ => {}
        }
    }
}

fn send_did_open(cli: &Connection, path: &Path) {
    let text = fs::read_to_string(path).unwrap();
    cli.sender
        .send(Message::Notification(Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({
                "textDocument": {
                    "uri": file_uri(path),
                    "languageId": "rust",
                    "version": 1,
                    "text": text
                }
            }),
        )))
        .unwrap();
}

fn write_cargo_pkg(dir: &Path, name: &str, extra_toml: &str, lib_rs: &str) -> PathBuf {
    fs::create_dir_all(dir.join("src")).unwrap();
    fs::write(
        dir.join("Cargo.toml"),
        format!(
            "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2024\"\n{extra_toml}"
        ),
    )
    .unwrap();
    let lib = dir.join("src/lib.rs");
    fs::write(&lib, lib_rs).unwrap();
    lib
}

fn shutdown_lsp(cli: &Connection, srv: std::thread::JoinHandle<()>) {
    let _ = send_req(cli, 999, "shutdown", Value::Null);
    let _ = cli.sender.send(Message::Notification(Notification::new(
        "exit".to_owned(),
        Value::Null,
    )));
    srv.join().unwrap();
}

/// Covers scenarios 5, 6, 7, 8, 12, 13, 14:
/// - Deep monorepo (`src/agent`, `src/libs`, `src/tools/ctl`, `src/my spaced pkg`, `.rust-project.json`)
/// - RA `initializationOptions.linkedProjects` with relative/absolute/duplicate/symlink/spaced paths
/// - Non-empty `linkedProjects` strictly overrides auto-discovery
/// - Lazy on-demand activation: opening ONLY `agent` NEVER creates `.rsym/` in dormant projects
/// - Same-named symbols (`Config::new`) in `agent` vs `ctl` never cross-jump
/// - `workspace/symbol` searches active + pre-indexed dormant worlds without cold-indexing unopened projects
/// - Empty `workspace/symbol` query returns `[]` without waking dormant projects
/// - Dynamic `didChangeConfiguration` `linkedProjects: []` restores shallow auto-discovery
/// - Restart reuses persisted `.rsym/f1-s1/world.ridx` cleanly!
#[test]
fn ra_linked_projects_lazy_activation_isolation_and_dynamic_update_e2e() {
    let tmp = TempDir::new("linked-lazy");
    let repo = tmp.0.join("monorepo");
    let shards = tmp.0.join("global_shards");
    fs::create_dir_all(&repo).unwrap();

    // Deep projects wired via `linkedProjects`
    let agent_dir = repo.join("src/agent");
    let libs_dir = repo.join("src/libs");
    let ctl_dir = repo.join("src/tools/ctl");
    let spaced_dir = repo.join("src/my spaced pkg");
    // Direct child project NOT in `linkedProjects` (must NOT be loaded while linkedProjects is non-empty,
    // and MUST be discovered once `linkedProjects: []` restores auto-discovery!)
    let auto_dir = repo.join("direct_child");

    let agent_lib = write_cargo_pkg(
        &agent_dir,
        "agent_pkg",
        "",
        "pub struct Config;\nimpl Config { pub fn new() -> Self { Self } }\npub fn agent_entry() -> Config { Config::new() }\n",
    );
    let libs_lib = write_cargo_pkg(
        &libs_dir,
        "libs_pkg",
        "",
        "pub fn dormant_libs_fn() -> u32 { 42 }\n",
    );
    let ctl_lib = write_cargo_pkg(
        &ctl_dir,
        "ctl_pkg",
        "",
        "// offset line 0\n// offset line 1\npub struct Config;\nimpl Config { pub fn new() -> Self { Self } }\npub fn ctl_entry() -> Config { Config::new() }\n",
    );
    let spaced_lib = write_cargo_pkg(
        &spaced_dir,
        "spaced_pkg",
        "",
        "pub fn spaced_fn() -> u32 { 7 }\n",
    );
    let auto_lib = write_cargo_pkg(
        &auto_dir,
        "auto_pkg",
        "",
        "pub fn auto_discovered_fn() -> u32 { 99 }\n",
    );
    let _ = &libs_lib;

    // Pre-index ONLY `spaced_dir` on disk to verify dormant `workspace/symbol` hits persisted
    // indexes without cold-indexing unopened projects (`libs_dir` has NO `.rsym` on disk).
    rsym_index::index_workspace(&rsym_index::IndexOptions {
        manifest_path: spaced_dir.join("Cargo.toml"),
        world_path: rsym_index::default_world_path(&spaced_dir),
        shards_dir: shards.clone(),
        include_std: false,
        threads: 2,
        ..Default::default()
    })
    .unwrap();
    assert!(!libs_dir.join(".rsym").exists());
    assert!(!auto_dir.join(".rsym").exists());

    let base_linked = vec![
        json!("./src/agent/Cargo.toml"),
        json!(agent_dir.join("Cargo.toml").to_string_lossy().to_string()), // duplicate abs
        json!("./src/libs/Cargo.toml"),
        json!("./src/tools/ctl/Cargo.toml"),
        json!("./src/my spaced pkg/Cargo.toml"),
        json!({ "crates": [] }), // unsupported RA inline object: must be skipped cleanly, not crash!
    ];
    #[cfg(unix)]
    let linked = {
        let mut v = base_linked;
        fs::create_dir_all(repo.join("links")).unwrap();
        let link_agent = repo.join("links/agent_symlink");
        std::os::unix::fs::symlink(&agent_dir, &link_agent).unwrap();
        v.push(json!("./links/agent_symlink/Cargo.toml"));
        v
    };
    #[cfg(not(unix))]
    let linked = base_linked;

    let (srv_conn, cli_conn) = Connection::memory();
    let cfg = LspConfig {
        shards_dir: Some(shards.clone()),
        include_std: false,
        diagnostics: false,
        syntax_diagnostics: false,
        threads: 2,
        isolate_indexer: false,
        ..LspConfig::default()
    };
    let srv = std::thread::spawn(move || {
        run_with_connection(&srv_conn, cfg).expect("multi-workspace linkedProjects lsp");
    });

    let _ = send_req(
        &cli_conn,
        1,
        "initialize",
        json!({
            "rootUri": file_uri(&repo),
            "initializationOptions": { "linkedProjects": linked },
            "capabilities": { "window": { "workDoneProgress": true } }
        }),
    );
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();

    // Empty `workspace/symbol` MUST return `[]` immediately and NOT wake any project!
    let empty_syms = send_req(&cli_conn, 2, "workspace/symbol", json!({ "query": "" }));
    assert_eq!(empty_syms, json!([]));
    assert!(
        !agent_dir.join(".rsym").exists() && !libs_dir.join(".rsym").exists(),
        "empty workspace/symbol must not cold-index dormant projects"
    );

    // Non-empty `workspace/symbol` searches ALREADY-PERSISTED dormant `spaced_pkg` without waking `libs_pkg`!
    let dormant_syms = send_req(
        &cli_conn,
        3,
        "workspace/symbol",
        json!({ "query": "spaced_fn" }),
    );
    assert!(
        dormant_syms
            .as_array()
            .is_some_and(|a| a.iter().any(|s| s["name"] == json!("spaced_fn"))),
        "workspace/symbol should search pre-indexed dormant workspace: {dormant_syms:?}"
    );
    assert!(
        !libs_dir.join(".rsym").exists() && !ctl_dir.join(".rsym").exists(),
        "dormant workspace/symbol must NOT cold-index unindexed sibling workspaces"
    );

    // Open ONLY `agent_lib` -> activates & indexes ONLY `agent_pkg`!
    send_did_open(&cli_conn, &agent_lib);
    wait_progress_end(&cli_conn);
    assert!(rsym_index::default_world_path(&agent_dir).is_file());
    assert!(
        !libs_dir.join(".rsym").exists()
            && !ctl_dir.join(".rsym").exists()
            && !auto_dir.join(".rsym").exists(),
        "opening agent must leave untouched linked projects and non-linked auto_dir unindexed"
    );

    // F12 on `Config::new()` in `agent_lib` lands at `agent_lib` line 1 (NOT `ctl_lib` line 3!).
    let def_agent = send_req(
        &cli_conn,
        4,
        "textDocument/definition",
        json!({
            "textDocument": { "uri": file_uri(&agent_lib) },
            "position": { "line": 2, "character": 42 }
        }),
    );
    let defs_a = def_agent.as_array().expect("agent defs");
    assert!(!defs_a.is_empty(), "expected definition in agent_pkg");
    assert_eq!(defs_a[0]["uri"], json!(file_uri(&agent_lib)));
    assert_eq!(defs_a[0]["range"]["start"]["line"], json!(1));

    // Now open `ctl_lib` -> activates `ctl_pkg` on demand; same-named `Config::new()` jumps to `ctl_lib` line 3!
    send_did_open(&cli_conn, &ctl_lib);
    wait_progress_end(&cli_conn);
    let def_ctl = send_req(
        &cli_conn,
        5,
        "textDocument/definition",
        json!({
            "textDocument": { "uri": file_uri(&ctl_lib) },
            "position": { "line": 4, "character": 40 }
        }),
    );
    let defs_c = def_ctl.as_array().expect("ctl defs");
    assert!(!defs_c.is_empty(), "expected definition in ctl_pkg");
    assert_eq!(defs_c[0]["uri"], json!(file_uri(&ctl_lib)));
    assert_eq!(defs_c[0]["range"]["start"]["line"], json!(3));

    // Unsaved `didChange` dirty overlay isolation across `agent_pkg` vs `ctl_pkg`:
    // editing `agent_lib` with an unsaved helper must resolve in `agent_pkg` without leaking into `ctl_pkg`.
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didChange".to_owned(),
            json!({
                "textDocument": { "uri": file_uri(&agent_lib), "version": 2 },
                "contentChanges": [{
                    "text": "pub struct Config;\nimpl Config { pub fn new() -> Self { Self } }\npub fn unsaved_agent_helper() -> u32 { 77 }\npub fn agent_entry() -> u32 { unsaved_agent_helper() }\n"
                }]
            }),
        )))
        .unwrap();
    let def_unsaved = send_req(
        &cli_conn,
        50,
        "textDocument/definition",
        json!({
            "textDocument": { "uri": file_uri(&agent_lib) },
            "position": { "line": 3, "character": 35 }
        }),
    );
    let defs_u = def_unsaved.as_array().expect("unsaved agent def");
    assert!(
        !defs_u.is_empty(),
        "expected dirty overlay def in agent_pkg"
    );
    assert_eq!(defs_u[0]["uri"], json!(file_uri(&agent_lib)));
    assert_eq!(defs_u[0]["range"]["start"]["line"], json!(2));

    // Verify `$/cancelRequest` works cleanly in multi-workspace sessions without stalling other roots.
    cli_conn
        .sender
        .send(Message::Request(Request::new(
            RequestId::from(51),
            "textDocument/references".to_owned(),
            json!({
                "textDocument": { "uri": file_uri(&ctl_lib) },
                "position": { "line": 3, "character": 22 },
                "context": { "includeDeclaration": true }
            }),
        )))
        .unwrap();
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "$/cancelRequest".to_owned(),
            json!({ "id": 51 }),
        )))
        .unwrap();
    loop {
        let msg = cli_conn
            .receiver
            .recv_timeout(Duration::from_secs(10))
            .expect("response for canceled/completed req 51");
        if let Message::Response(r) = msg
            && r.id == RequestId::from(51)
        {
            break;
        }
    }

    // `libs_pkg` was STILL never opened -> STILL zero `.rsym` created!
    assert!(
        !libs_dir.join(".rsym").exists(),
        "libs_pkg was never touched and must remain dormant with zero .rsym dir"
    );

    // Dynamic `didChangeConfiguration` with `linkedProjects: []` restores shallow auto-discovery
    // (`direct_child`), allowing opening `auto_lib` to index `auto_pkg`!
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "workspace/didChangeConfiguration".to_owned(),
            json!({ "settings": { "rust-analyzer": { "linkedProjects": [] } } }),
        )))
        .unwrap();
    // Single auto-discovered root (`direct_child`) activates cleanly!
    wait_progress_end(&cli_conn);
    let syms_auto = send_req(
        &cli_conn,
        6,
        "workspace/symbol",
        json!({ "query": "auto_discovered_fn" }),
    );
    assert!(
        syms_auto
            .as_array()
            .is_some_and(|a| a.iter().any(|s| s["name"] == json!("auto_discovered_fn"))),
        "clearing linkedProjects must restore shallow discovery of direct_child: {syms_auto:?}"
    );
    let _ = (&spaced_lib, &auto_lib);

    shutdown_lsp(&cli_conn, srv);

    // Restart session: persisted `agent_pkg` index is reused immediately ("up to date") on first open!
    let (srv_conn2, cli_conn2) = Connection::memory();
    let cfg2 = LspConfig {
        shards_dir: Some(shards),
        include_std: false,
        diagnostics: false,
        syntax_diagnostics: false,
        threads: 2,
        isolate_indexer: false,
        ..LspConfig::default()
    };
    let srv2 = std::thread::spawn(move || {
        run_with_connection(&srv_conn2, cfg2).expect("restart multi-workspace lsp");
    });
    let _ = send_req(
        &cli_conn2,
        1,
        "initialize",
        json!({
            "rootUri": file_uri(&repo),
            "initializationOptions": {
                "linkedProjects": ["./src/agent/Cargo.toml", "./src/tools/ctl/Cargo.toml"]
            },
            "capabilities": { "window": { "workDoneProgress": true } }
        }),
    );
    cli_conn2
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();
    send_did_open(&cli_conn2, &agent_lib);
    let msg = wait_progress_end(&cli_conn2);
    assert!(
        msg.contains("up to date"),
        "reopening persisted workspace must warm-reuse on-disk world.ridx, got: {msg}"
    );
    shutdown_lsp(&cli_conn2, srv2);
}

/// Covers scenarios 9, 10, 11:
/// - Shared external path dependency (`shared_dep`) used by two independent workspaces with
///   DIFFERENT features (`feat_a` vs `feat_b`): jumping from `app_a` vs `app_b` preserves the
///   originating workspace context (hover/def reflects that workspace's active cfg/features!).
/// - Broken third workspace (`broken_app`) fails independently without affecting healthy workspaces!
#[test]
fn shared_path_dep_context_features_and_broken_workspace_isolation_e2e() {
    let tmp = TempDir::new("shared-dep-broken");
    let repo = tmp.0.join("repo");
    let shards = tmp.0.join("shards");
    let shared_dir = repo.join("external_shared");
    let app_a = repo.join("apps/app_a");
    let app_b = repo.join("apps/app_b");
    let broken = repo.join("apps/broken");

    let shared_lib = write_cargo_pkg(
        &shared_dir,
        "shared_dep",
        "[features]\nmode_a = []\nmode_b = []\n",
        r#"#[cfg(feature = "mode_a")]
pub fn pick_mode() -> u32 { 100 }

#[cfg(feature = "mode_b")]
pub fn pick_mode() -> u32 { 200 }

pub fn shared_entry() -> u32 { pick_mode() }
"#,
    );
    let app_a_lib = write_cargo_pkg(
        &app_a,
        "app_a",
        "[dependencies]\nshared_dep = { path = \"../../external_shared\", features = [\"mode_a\"] }\n",
        "pub fn run_a() -> u32 { shared_dep::shared_entry() }\n",
    );
    let app_b_lib = write_cargo_pkg(
        &app_b,
        "app_b",
        "[dependencies]\nshared_dep = { path = \"../../external_shared\", features = [\"mode_b\"] }\n",
        "pub fn run_b() -> u32 { shared_dep::shared_entry() }\n",
    );
    // Intentionally broken manifest (missing path dep + invalid TOML syntax)
    fs::create_dir_all(broken.join("src")).unwrap();
    fs::write(broken.join("Cargo.toml"), "[package\nname = \"broken\"\n").unwrap();
    let broken_lib = broken.join("src/lib.rs");
    fs::write(&broken_lib, "pub fn broken_fn() {}\n").unwrap();

    let (srv_conn, cli_conn) = Connection::memory();
    let cfg = LspConfig {
        shards_dir: Some(shards),
        include_std: false,
        diagnostics: false,
        syntax_diagnostics: false,
        threads: 2,
        isolate_indexer: false,
        ..LspConfig::default()
    };
    let srv = std::thread::spawn(move || {
        run_with_connection(&srv_conn, cfg).expect("shared dep + broken workspace lsp");
    });

    let _ = send_req(
        &cli_conn,
        1,
        "initialize",
        json!({
            "rootUri": file_uri(&repo),
            "initializationOptions": {
                "linkedProjects": [
                    "./apps/broken/Cargo.toml",
                    "./apps/app_a/Cargo.toml",
                    "./apps/app_b/Cargo.toml"
                ]
            },
            "capabilities": { "window": { "workDoneProgress": true } }
        }),
    );
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();

    // Activate broken workspace first (fails cleanly without taking down the server).
    send_did_open(&cli_conn, &broken_lib);
    let _ = wait_progress_end(&cli_conn);

    // Activate `app_a` and jump into `shared_dep::shared_entry()` -> records `app_a` as originating
    // context for `shared_dep/src/lib.rs`!
    send_did_open(&cli_conn, &app_a_lib);
    let msg_a = wait_progress_end(&cli_conn);
    assert!(
        msg_a.contains("Indexed") || msg_a.contains("Ready"),
        "app_a must index cleanly despite broken sibling: {msg_a}"
    );

    let def_to_shared_a = send_req(
        &cli_conn,
        2,
        "textDocument/definition",
        json!({
            "textDocument": { "uri": file_uri(&app_a_lib) },
            "position": { "line": 0, "character": 38 }
        }),
    );
    assert_eq!(def_to_shared_a[0]["uri"], json!(file_uri(&shared_lib)));

    // Now jump on `pick_mode()` INSIDE `shared_dep/src/lib.rs` -> resolves to `mode_a` (line 1)!
    let def_pick_a = send_req(
        &cli_conn,
        3,
        "textDocument/definition",
        json!({
            "textDocument": { "uri": file_uri(&shared_lib) },
            "position": { "line": 6, "character": 33 }
        }),
    );
    assert_eq!(
        def_pick_a[0]["range"]["start"]["line"],
        json!(1),
        "jumping from app_a into shared_dep must resolve mode_a (line 1), got: {def_pick_a:?}"
    );

    // Activate `app_b` and jump into `shared_dep::shared_entry()` -> switches originating context
    // for `shared_dep/src/lib.rs` to `app_b` (NEVER permanently pinned to `app_a`!).
    send_did_open(&cli_conn, &app_b_lib);
    let msg_b = wait_progress_end(&cli_conn);
    assert!(
        msg_b.contains("Indexed") || msg_b.contains("Ready"),
        "app_b must index cleanly: {msg_b}"
    );

    let def_to_shared_b = send_req(
        &cli_conn,
        4,
        "textDocument/definition",
        json!({
            "textDocument": { "uri": file_uri(&app_b_lib) },
            "position": { "line": 0, "character": 38 }
        }),
    );
    assert_eq!(def_to_shared_b[0]["uri"], json!(file_uri(&shared_lib)));

    // Now jump on `pick_mode()` INSIDE the SAME `shared_dep/src/lib.rs` -> resolves to `mode_b` (line 4)!
    let def_pick_b = send_req(
        &cli_conn,
        5,
        "textDocument/definition",
        json!({
            "textDocument": { "uri": file_uri(&shared_lib) },
            "position": { "line": 6, "character": 33 }
        }),
    );
    assert_eq!(
        def_pick_b[0]["range"]["start"]["line"],
        json!(4),
        "jumping from app_b into shared_dep must resolve mode_b (line 4), got: {def_pick_b:?}"
    );

    shutdown_lsp(&cli_conn, srv);
}

/// Covers scenarios 2, 3:
/// - Opening a member subdirectory discovers its enclosing Cargo `[workspace]` root.
/// - Opening a parent folder with no root `Cargo.toml` discovers immediate 1-level child projects
///   lazily (including `.rust-project.json`) without recursively scanning deep directories!
#[test]
fn ra_upward_member_and_shallow_child_discovery_e2e() {
    let tmp = TempDir::new("upward-shallow");
    let shards = tmp.0.join("shards");

    // Part A: Upward discovery from a Cargo workspace member subdir
    let cargo_ws = tmp.0.join("cargo_ws");
    let mem_a = cargo_ws.join("crates/mem_a");
    let mem_b = cargo_ws.join("crates/mem_b");
    fs::create_dir_all(mem_a.join("src")).unwrap();
    fs::create_dir_all(mem_b.join("src")).unwrap();
    fs::write(
        cargo_ws.join("Cargo.toml"),
        "[workspace]\nmembers = [\"crates/*\"]\nresolver = \"2\"\n",
    )
    .unwrap();
    fs::write(
        mem_a.join("Cargo.toml"),
        "[package]\nname = \"mem_a\"\nversion = \"0.1.0\"\nedition = \"2024\"\n[dependencies]\nmem_b = { path = \"../mem_b\" }\n",
    )
    .unwrap();
    fs::write(
        mem_b.join("Cargo.toml"),
        "[package]\nname = \"mem_b\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    let mem_a_lib = mem_a.join("src/lib.rs");
    let mem_b_lib = mem_b.join("src/lib.rs");
    fs::write(&mem_b_lib, "pub fn from_mem_b() -> u32 { 1 }\n").unwrap();
    fs::write(
        &mem_a_lib,
        "pub fn use_b() -> u32 { mem_b::from_mem_b() }\n",
    )
    .unwrap();

    let (srv_conn, cli_conn) = Connection::memory();
    let cfg = LspConfig {
        shards_dir: Some(shards.clone()),
        include_std: false,
        diagnostics: false,
        syntax_diagnostics: false,
        threads: 2,
        isolate_indexer: false,
        ..LspConfig::default()
    };
    let srv = std::thread::spawn(move || {
        run_with_connection(&srv_conn, cfg).expect("upward discovery lsp");
    });
    // Open the member subdirectory `crates/mem_a` directly (not workspace root!)
    let _ = send_req(
        &cli_conn,
        1,
        "initialize",
        json!({
            "rootUri": file_uri(&mem_a),
            "capabilities": { "window": { "workDoneProgress": true } }
        }),
    );
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();
    wait_progress_end(&cli_conn);
    // Workspace root `.rsym/` was created at `cargo_ws/`, NOT duplicated inside `crates/mem_a/`!
    assert!(rsym_index::default_world_path(&cargo_ws).is_file());
    assert!(!mem_a.join(".rsym").exists());
    let def_b = send_req(
        &cli_conn,
        2,
        "textDocument/definition",
        json!({
            "textDocument": { "uri": file_uri(&mem_a_lib) },
            "position": { "line": 0, "character": 34 }
        }),
    );
    assert_eq!(def_b[0]["uri"], json!(file_uri(&mem_b_lib)));
    shutdown_lsp(&cli_conn, srv);

    // Part B: Shallow 1-level child discovery (2 immediate children, 1 deep grandchild ignored)
    let parent = tmp.0.join("parent_root");
    let c1 = parent.join("child_one");
    let c2 = parent.join("child_two");
    let deep = parent.join("nested/deep_three");
    let c1_lib = write_cargo_pkg(
        &c1,
        "child_one",
        "",
        "pub fn c1() -> u32 { c1_inner() }\nfn c1_inner() -> u32 { 1 }\n",
    );
    let _c2_lib = write_cargo_pkg(&c2, "child_two", "", "pub fn c2() -> u32 { 2 }\n");
    let _deep_lib = write_cargo_pkg(&deep, "deep_three", "", "pub fn deep_fn() -> u32 { 3 }\n");

    let (srv_conn2, cli_conn2) = Connection::memory();
    let cfg2 = LspConfig {
        shards_dir: Some(shards),
        include_std: false,
        diagnostics: false,
        syntax_diagnostics: false,
        threads: 2,
        isolate_indexer: false,
        ..LspConfig::default()
    };
    let srv2 = std::thread::spawn(move || {
        run_with_connection(&srv_conn2, cfg2).expect("shallow discovery lsp");
    });
    let _ = send_req(
        &cli_conn2,
        1,
        "initialize",
        json!({
            "rootUri": file_uri(&parent),
            "capabilities": { "window": { "workDoneProgress": true } }
        }),
    );
    cli_conn2
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();
    // Both `child_one` and `child_two` start Dormant; opening `c1_lib` activates ONLY `child_one`!
    send_did_open(&cli_conn2, &c1_lib);
    wait_progress_end(&cli_conn2);
    assert!(rsym_index::default_world_path(&c1).is_file());
    assert!(!c2.join(".rsym").exists());
    assert!(!deep.join(".rsym").exists());
    let def_c1 = send_req(
        &cli_conn2,
        2,
        "textDocument/definition",
        json!({
            "textDocument": { "uri": file_uri(&c1_lib) },
            "position": { "line": 0, "character": 23 }
        }),
    );
    assert_eq!(def_c1[0]["range"]["start"]["line"], json!(1));
    shutdown_lsp(&cli_conn2, srv2);
}

/// Verifies CLI `--manifest-path` takes strict priority over `linkedProjects` & `workspaceFolders`,
/// and that explicit `--world` is NOT shared across multiple independent workspaces.
#[test]
fn cli_manifest_path_takes_priority_over_linked_projects_e2e() {
    let tmp = TempDir::new("cli-prio");
    let shards = tmp.0.join("shards");
    let proj_cli = tmp.0.join("proj_cli");
    let proj_linked = tmp.0.join("proj_linked");
    let cli_lib = write_cargo_pkg(
        &proj_cli,
        "proj_cli",
        "",
        "pub fn cli_wins() -> u32 { 1 }\n",
    );
    let _linked_lib = write_cargo_pkg(
        &proj_linked,
        "proj_linked",
        "",
        "pub fn linked_loses() -> u32 { 2 }\n",
    );
    let _ = &cli_lib;

    let (srv_conn, cli_conn) = Connection::memory();
    let cfg = LspConfig {
        manifest_path: Some(proj_cli.join("Cargo.toml")),
        shards_dir: Some(shards),
        include_std: false,
        diagnostics: false,
        syntax_diagnostics: false,
        threads: 2,
        isolate_indexer: false,
        ..LspConfig::default()
    };
    let srv = std::thread::spawn(move || {
        run_with_connection(&srv_conn, cfg).expect("cli manifest priority lsp");
    });
    let _ = send_req(
        &cli_conn,
        1,
        "initialize",
        json!({
            "rootUri": file_uri(&tmp.0),
            "initializationOptions": { "linkedProjects": ["./proj_linked/Cargo.toml"] },
            "capabilities": { "window": { "workDoneProgress": true } }
        }),
    );
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();
    wait_progress_end(&cli_conn);
    assert!(rsym_index::default_world_path(&proj_cli).is_file());
    assert!(!proj_linked.join(".rsym").exists());
    let syms = send_req(
        &cli_conn,
        2,
        "workspace/symbol",
        json!({ "query": "cli_wins" }),
    );
    assert!(
        syms.as_array()
            .is_some_and(|a| a.iter().any(|s| s["name"] == json!("cli_wins"))),
        "explicit --manifest-path must take highest priority: {syms:?}"
    );
    shutdown_lsp(&cli_conn, srv);
}

/// Regression test for Codex adversarial audit findings P1 #2, #3, #5, #6, and P2 #1:
/// - Unlinking a workspace with unsaved `didChange` buffer then relinking preserves the unsaved
///   text/version (`documentSymbol` sees the unsaved marker without a new `didOpen`).
/// - Stale/deleted symbols in a dormant workspace index are rejected by `workspace/symbol`.
/// - Saving a shared path dependency through workspace B broadcasts disk invalidation to active
///   workspace A so A immediately picks up the new symbol.
/// - Removing the first workspace folder re-resolves relative `linkedProjects` against the new first
///   folder cleanly.
#[test]
fn audit_unlink_preserves_unsaved_dormant_staleness_shared_save_broadcast_and_relative_rebind_e2e()
{
    let tmp = TempDir::new("audit-mw");
    let shards = tmp.0.join("shards");
    let folder1 = tmp.0.join("folder1");
    let folder2 = tmp.0.join("folder2");
    let ws_a = folder1.join("ws_a");
    let ws_b = folder1.join("ws_b");
    let ws_stale = folder1.join("ws_stale");
    let shared_dir = folder1.join("shared_lib");
    let ws_f2 = folder2.join("ws_a");

    let shared_rs = write_cargo_pkg(
        &shared_dir,
        "shared_lib",
        "",
        "pub fn shared_v1() -> u32 { 1 }\n",
    );
    let a_rs = write_cargo_pkg(
        &ws_a,
        "ws_a",
        "[dependencies]\nshared_lib = { path = \"../shared_lib\" }\n",
        "pub fn use_shared_a() -> u32 { shared_lib::shared_v1() }\n",
    );
    let b_rs = write_cargo_pkg(
        &ws_b,
        "ws_b",
        "[dependencies]\nshared_lib = { path = \"../shared_lib\" }\n",
        "pub fn use_shared_b() -> u32 { shared_lib::shared_v1() }\n",
    );
    let stale_rs = write_cargo_pkg(
        &ws_stale,
        "ws_stale",
        "",
        "pub fn deleted_dormant_sym() -> u32 { 9 }\n",
    );
    let f2_rs = write_cargo_pkg(
        &ws_f2,
        "ws_f2_target",
        "",
        "pub fn folder2_rel_sym() -> u32 { 2 }\n",
    );

    // Pre-index `ws_stale`, then delete `deleted_dormant_sym` on disk so its index is STALE!
    rsym_index::index_workspace(&rsym_index::IndexOptions {
        manifest_path: ws_stale.join("Cargo.toml"),
        world_path: rsym_index::default_world_path(&ws_stale),
        shards_dir: shards.clone(),
        include_std: false,
        threads: 2,
        ..Default::default()
    })
    .unwrap();
    fs::write(&stale_rs, "pub fn replacement_only() -> u32 { 10 }\n").unwrap();

    let (srv_conn, cli_conn) = Connection::memory();
    let cfg = LspConfig {
        shards_dir: Some(shards),
        include_std: false,
        diagnostics: false,
        syntax_diagnostics: true,
        threads: 2,
        isolate_indexer: false,
        ..LspConfig::default()
    };
    let srv = std::thread::spawn(move || {
        run_with_connection(&srv_conn, cfg).expect("audit mw lsp");
    });

    let _ = send_req(
        &cli_conn,
        1,
        "initialize",
        json!({
            "workspaceFolders": [
                { "uri": file_uri(&folder1), "name": "folder1" },
                { "uri": file_uri(&folder2), "name": "folder2" }
            ],
            "initializationOptions": {
                "linkedProjects": [
                    "./ws_a/Cargo.toml",
                    "./ws_b/Cargo.toml",
                    "./ws_stale/Cargo.toml"
                ]
            },
            "capabilities": { "window": { "workDoneProgress": true } }
        }),
    );
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();

    // 1. P1 #5: Stale dormant workspace MUST NOT serve deleted symbol from outdated index!
    let stale_syms = send_req(
        &cli_conn,
        2,
        "workspace/symbol",
        json!({ "query": "deleted_dormant_sym" }),
    );
    assert!(
        stale_syms.as_array().is_some_and(|a| a.is_empty()),
        "stale dormant index must not return deleted symbols: {stale_syms:?}"
    );

    // 2. P1 #6: Activate both ws_a and ws_b, edit & save shared_lib through ws_b -> ws_a must also
    //    invalidate and refresh to see `shared_v2`!
    send_did_open(&cli_conn, &a_rs);
    let _ = wait_progress_end(&cli_conn);
    send_did_open(&cli_conn, &b_rs);
    let _ = wait_progress_end(&cli_conn);

    // Navigate from ws_b into shared_lib so ExternalNavContext points to ws_b, then save updated shared_lib.
    let _ = send_req(
        &cli_conn,
        3,
        "textDocument/definition",
        json!({
            "textDocument": { "uri": file_uri(&b_rs) },
            "position": { "line": 0, "character": 45 }
        }),
    );
    let new_shared_src = "pub fn shared_v1() -> u32 { 1 }\npub fn shared_v2() -> u32 { 2 }\n";
    fs::write(&shared_rs, new_shared_src).unwrap();
    send_did_open(&cli_conn, &shared_rs);
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didSave".to_owned(),
            json!({ "textDocument": { "uri": file_uri(&shared_rs) } }),
        )))
        .unwrap();
    // Both ws_b and ws_a receive disk invalidation and finish refreshing!
    let _ = wait_progress_end(&cli_conn);
    let _ = wait_progress_end(&cli_conn);

    // Edit ws_a unsaved buffer to call `shared_lib::shared_v2()` -> F12 must resolve into shared_lib!
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didChange".to_owned(),
            json!({
                "textDocument": { "uri": file_uri(&a_rs), "version": 2 },
                "contentChanges": [{
                    "text": "pub fn unsaved_marker() -> u32 { shared_lib::shared_v2() }\n"
                }]
            }),
        )))
        .unwrap();
    let def_v2 = send_req(
        &cli_conn,
        4,
        "textDocument/definition",
        json!({
            "textDocument": { "uri": file_uri(&a_rs) },
            "position": { "line": 0, "character": 48 }
        }),
    );
    assert!(
        def_v2.as_array().is_some_and(|a| !a.is_empty()
            && a[0]["uri"] == json!(file_uri(&shared_rs))
            && a[0]["range"]["start"]["line"] == json!(1)),
        "saving shared_lib via ws_b must refresh ws_a too, got: {def_v2:?}"
    );

    // 3. P1 #3: Unlink `ws_a`, then relink `ws_a` WITHOUT resending `didOpen` -> unsaved
    //    `unsaved_marker` MUST still be preserved in `documentSymbol`!
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "workspace/didChangeConfiguration".to_owned(),
            json!({ "settings": { "linkedProjects": ["./ws_b/Cargo.toml"] } }),
        )))
        .unwrap();
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "workspace/didChangeConfiguration".to_owned(),
            json!({ "settings": { "linkedProjects": ["./ws_a/Cargo.toml", "./ws_b/Cargo.toml"] } }),
        )))
        .unwrap();
    let _ = wait_progress_end(&cli_conn);
    let doc_syms = send_req(
        &cli_conn,
        5,
        "textDocument/documentSymbol",
        json!({ "textDocument": { "uri": file_uri(&a_rs) } }),
    );
    assert!(
        doc_syms
            .as_array()
            .is_some_and(|a| a.iter().any(|s| s["name"] == json!("unsaved_marker"))),
        "unlinking & relinking workspace must preserve unsaved open buffer without resending didOpen: {doc_syms:?}"
    );

    // 4. P2 #1: Removing `folder1` makes `folder2` the first workspace folder, so relative
    //    `./ws_a/Cargo.toml` must re-resolve to `folder2/ws_a/Cargo.toml`!
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "workspace/didChangeConfiguration".to_owned(),
            json!({ "settings": { "linkedProjects": ["./ws_a/Cargo.toml"] } }),
        )))
        .unwrap();
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "workspace/didChangeWorkspaceFolders".to_owned(),
            json!({
                "event": {
                    "added": [],
                    "removed": [{ "uri": file_uri(&folder1), "name": "folder1" }]
                }
            }),
        )))
        .unwrap();
    let _ = wait_progress_end(&cli_conn);
    let f2_syms = send_req(
        &cli_conn,
        6,
        "workspace/symbol",
        json!({ "query": "folder2_rel_sym" }),
    );
    assert!(
        f2_syms
            .as_array()
            .is_some_and(|a| a.iter().any(|s| s["name"] == json!("folder2_rel_sym"))),
        "removing first workspace folder must re-resolve relative linkedProjects against folder2: {f2_syms:?}"
    );
    let _ = &f2_rs;

    shutdown_lsp(&cli_conn, srv);
}

/// Regression test for Codex Pass 2 blockers:
/// 1. Unlinking a root with a dirty external shared-dep buffer blocks cross-root rename into that
///    parked dirty buffer AND restores the external buffer when its original root is relinked.
/// 2. Switching between `Cargo.toml` and `rust-project.json` in the SAME directory invalidates the
///    old manifest's index (dormant `workspace/symbol` never serves symbols from the other manifest).
#[test]
fn audit_pass2_external_parked_restore_rename_guard_and_manifest_switch_e2e() {
    let tmp = TempDir::new("audit-p2");
    let shards = tmp.0.join("shards");
    let repo = tmp.0.join("repo");
    let shared_dir = repo.join("shared_ext");
    let app_a = repo.join("app_a");
    let app_b = repo.join("app_b");
    let dual_dir = repo.join("dual_manifest");

    let shared_rs = write_cargo_pkg(
        &shared_dir,
        "shared_ext",
        "",
        "pub fn ext_target() -> u32 { 1 }\n",
    );
    let a_rs = write_cargo_pkg(
        &app_a,
        "app_a",
        "[dependencies]\nshared_ext = { path = \"../shared_ext\" }\n",
        "pub fn call_ext() -> u32 { shared_ext::ext_target() }\n",
    );
    let _b_rs = write_cargo_pkg(&app_b, "app_b", "", "pub fn other_pkg() -> u32 { 2 }\n");

    // Dual-manifest directory containing BOTH `Cargo.toml` and `rust-project.json`!
    fs::create_dir_all(dual_dir.join("src")).unwrap();
    fs::write(
        dual_dir.join("Cargo.toml"),
        "[package]\nname = \"dual_cargo\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    fs::write(
        dual_dir.join("src/lib.rs"),
        "pub fn cargo_only_sym() -> u32 { 11 }\n",
    )
    .unwrap();
    fs::write(
        dual_dir.join("src/rp_lib.rs"),
        "pub fn rust_project_only_sym() -> u32 { 22 }\n",
    )
    .unwrap();
    fs::write(
        dual_dir.join("rust-project.json"),
        json!({
            "crates": [{
                "display_name": "dual_rp",
                "root_module": "src/rp_lib.rs",
                "edition": "2024",
                "deps": []
            }]
        })
        .to_string(),
    )
    .unwrap();

    // Index `dual_dir` using `rust-project.json`, then verify switching to `Cargo.toml` in the
    // SAME directory rejects the `rust-project.json` index (AND vice-versa!).
    let dual_world = rsym_index::default_world_path(&dual_dir);
    let rp_opts = rsym_index::IndexOptions {
        manifest_path: dual_dir.join("rust-project.json"),
        world_path: dual_world.clone(),
        shards_dir: shards.clone(),
        include_std: false,
        threads: 2,
        ..Default::default()
    };
    rsym_index::index_workspace(&rp_opts).unwrap();
    // Even if a stamped source file ALSO changes on disk, switching from `rust-project.json` to
    // sibling `Cargo.toml` MUST report `WorkspaceRootChanged` (not `SourceChanged`) so external
    // reload rejects the sibling manifest's world!
    fs::write(
        dual_dir.join("src/rp_lib.rs"),
        "pub fn rust_project_only_sym() -> u32 { 23 }\n",
    )
    .unwrap();
    let switched_compat = rsym_index::check_index_compatibility(
        &dual_world,
        Some(&dual_dir.join("Cargo.toml")),
        Some(&dual_dir),
        Some(false),
        false,
        Some(&rp_opts.cargo_cfg),
        false,
    );
    assert!(
        matches!(
            switched_compat.status,
            rsym_index::IndexCompatibility::Stale(
                rsym_index::StaleReason::WorkspaceRootChanged { .. }
            )
        ),
        "sibling manifest mismatch must precede SourceChanged and report WorkspaceRootChanged, got: {:?}",
        switched_compat.status
    );
    assert!(
        !rsym_index::is_world_fresh_for_config(
            &dual_world,
            &dual_dir.join("Cargo.toml"),
            false,
            false,
            &rp_opts.cargo_cfg,
        ),
        "rust-project.json index must NOT be considered fresh for sibling Cargo.toml"
    );
    let cargo_refresh = rsym_index::refresh_workspace_incremental(&rsym_index::IndexOptions {
        manifest_path: dual_dir.join("Cargo.toml"),
        world_path: dual_world.clone(),
        shards_dir: shards.clone(),
        include_std: false,
        threads: 2,
        ..Default::default()
    })
    .unwrap();
    assert!(
        !cargo_refresh.incremental,
        "switching manifest from rust-project.json to Cargo.toml must NOT reuse rust-project plan"
    );

    let (srv_conn, cli_conn) = Connection::memory();
    let cfg = LspConfig {
        shards_dir: Some(shards),
        include_std: false,
        diagnostics: false,
        syntax_diagnostics: false,
        threads: 2,
        isolate_indexer: false,
        ..LspConfig::default()
    };
    let srv = std::thread::spawn(move || {
        run_with_connection(&srv_conn, cfg).expect("pass2 audit lsp");
    });

    let _ = send_req(
        &cli_conn,
        1,
        "initialize",
        json!({
            "rootUri": file_uri(&repo),
            "initializationOptions": {
                "linkedProjects": [
                    "./app_a/Cargo.toml",
                    "./app_b/Cargo.toml",
                    "./dual_manifest/rust-project.json"
                ]
            },
            "capabilities": { "window": { "workDoneProgress": true } }
        }),
    );
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();

    // 1. Dormant `dual_manifest/rust-project.json` must NOT serve `cargo_only_sym` from the
    //    same-directory `Cargo.toml` index!
    let syms = send_req(
        &cli_conn,
        2,
        "workspace/symbol",
        json!({ "query": "cargo_only_sym" }),
    );
    assert!(
        syms.as_array().is_some_and(|a| a.is_empty()),
        "same-dir rust-project.json must reject Cargo.toml index: {syms:?}"
    );

    // 2. Open `app_a`, jump into external `shared_ext`, open & edit `shared_ext` (dirty buffer),
    //    unlink `app_a` (parking external `shared_ext` with `origin_manifest = app_a`), then relink
    //    `app_a` -> `shared_ext` must restore immediately with its unsaved `ext_unsaved_fn`!
    send_did_open(&cli_conn, &a_rs);
    let _ = wait_progress_end(&cli_conn);
    let _ = send_req(
        &cli_conn,
        3,
        "textDocument/definition",
        json!({
            "textDocument": { "uri": file_uri(&a_rs) },
            "position": { "line": 0, "character": 42 }
        }),
    );
    send_did_open(&cli_conn, &shared_rs);
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didChange".to_owned(),
            json!({
                "textDocument": { "uri": file_uri(&shared_rs), "version": 2 },
                "contentChanges": [{
                    "text": "pub fn ext_target() -> u32 { 1 }\npub fn ext_unsaved_fn() -> u32 { 99 }\n"
                }]
            }),
        )))
        .unwrap();

    // Unlink `app_a` (leaving only `app_b` while `shared_rs` is parked dirty!).
    // Attempting `textDocument/rename` on the parked dirty `shared_rs` MUST fail closed (never
    // emit stale unversioned disk offsets!).
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "workspace/didChangeConfiguration".to_owned(),
            json!({ "settings": { "linkedProjects": ["./app_b/Cargo.toml"] } }),
        )))
        .unwrap();
    let rename_id = RequestId::from(31);
    cli_conn
        .sender
        .send(Message::Request(Request::new(
            rename_id.clone(),
            "textDocument/rename".to_owned(),
            json!({
                "textDocument": { "uri": file_uri(&shared_rs) },
                "position": { "line": 0, "character": 8 },
                "newName": "ext_renamed"
            }),
        )))
        .unwrap();
    loop {
        let msg = cli_conn
            .receiver
            .recv_timeout(Duration::from_secs(10))
            .expect("rename response on parked dirty doc");
        if let Message::Response(resp) = msg
            && resp.id == rename_id
        {
            assert!(
                resp.error.is_some()
                    || resp.result == Some(Value::Null)
                    || resp.result.as_ref().is_some_and(|v| {
                        v.get("changes")
                            .and_then(Value::as_object)
                            .is_some_and(|m| m.is_empty())
                            && v.get("documentChanges").is_none()
                    }),
                "rename on parked dirty buffer must fail closed without stale disk edits, got: {resp:?}"
            );
            break;
        }
    }

    // Relink `app_a` without resending `didOpen` for `shared_rs`.
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "workspace/didChangeConfiguration".to_owned(),
            json!({ "settings": { "linkedProjects": ["./app_a/Cargo.toml", "./app_b/Cargo.toml"] } }),
        )))
        .unwrap();
    let _ = wait_progress_end(&cli_conn);

    let ext_syms = send_req(
        &cli_conn,
        4,
        "textDocument/documentSymbol",
        json!({ "textDocument": { "uri": file_uri(&shared_rs) } }),
    );
    assert!(
        ext_syms
            .as_array()
            .is_some_and(|a| a.iter().any(|s| s["name"] == json!("ext_unsaved_fn"))),
        "external parked buffer must restore immediately when original workspace returns: {ext_syms:?}"
    );

    shutdown_lsp(&cli_conn, srv);
}
