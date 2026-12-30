//! End-to-end in-memory LSP 3.17 JSON-RPC integration test covering:
//! initialize -> definition -> typeDefinition -> implementation -> hover ->
//! documentSymbol (including live unsaved dirty edit!) -> workspace/symbol ->
//! references -> callHierarchy (prepare + incoming + outgoing) -> shutdown -> exit.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use lsp_server::{Connection, Message, Notification, Request, RequestId};
use rsym_lsp::{LspConfig, run_with_connection};
use serde_json::{Value, json};
use url::Url;

static SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);
impl TempDir {
    fn new(name: &str) -> Self {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("rsym-lsp-e2e-{name}-{}-{id}", std::process::id()));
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

fn send_req_raw(conn: &Connection, id: i32, method: &str, params: Value) -> lsp_server::Response {
    conn.sender
        .send(Message::Request(Request::new(
            RequestId::from(id),
            method.to_owned(),
            params,
        )))
        .unwrap();
    loop {
        match conn.receiver.recv().unwrap() {
            Message::Response(resp) if resp.id == RequestId::from(id) => return resp,
            Message::Request(srv_req) => {
                let _ = conn
                    .sender
                    .send(Message::Response(lsp_server::Response::new_ok(
                        srv_req.id,
                        Value::Null,
                    )));
            }
            Message::Notification(_) | Message::Response(_) => {}
        }
    }
}

fn send_req(conn: &Connection, id: i32, method: &str, params: Value) -> Value {
    conn.sender
        .send(Message::Request(Request::new(
            RequestId::from(id),
            method.to_owned(),
            params,
        )))
        .unwrap();
    loop {
        match conn.receiver.recv().unwrap() {
            Message::Response(resp) if resp.id == RequestId::from(id) => {
                assert!(
                    resp.error.is_none(),
                    "LSP error for {method}: {:?}",
                    resp.error
                );
                return resp.result.unwrap_or(Value::Null);
            }
            Message::Request(srv_req) => {
                // Acknowledge server->client requests like `window/workDoneProgress/create`.
                let _ = conn
                    .sender
                    .send(Message::Response(lsp_server::Response::new_ok(
                        srv_req.id,
                        Value::Null,
                    )));
            }
            Message::Notification(_) | Message::Response(_) => {}
        }
    }
}

fn wait_index_done(conn: &Connection) {
    loop {
        match conn.receiver.recv().unwrap() {
            Message::Notification(n) if n.method == "$/progress" => {
                if n.params.pointer("/value/kind").and_then(Value::as_str) == Some("end") {
                    return;
                }
            }
            Message::Request(srv_req) => {
                let _ = conn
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

#[test]
fn full_lsp_navigation_and_dirty_overlay_e2e() {
    let tmp = TempDir::new("nav");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();

    fs::write(
        ws.join("Cargo.toml"),
        r#"[package]
name = "demo_app"
version = "0.1.0"
edition = "2024"
"#,
    )
    .unwrap();

    let model_src = r#"/// Core user record.
pub struct User {
    pub name: String,
}

pub trait Greeter {
    fn greet(&self) -> String;
}

impl User {
    pub fn create(name: String) -> Self {
        Self { name }
    }
}

impl Greeter for User {
    fn greet(&self) -> String {
        self.name.clone()
    }
}
"#;
    let lib_src = r#"pub mod model;
use crate::model::{Greeter, User};

pub fn make_greeting() -> String {
    let u: User = User::create(String::from("hi"));
    u.greet()
}

pub fn entry() -> String {
    make_greeting()
}
"#;

    let model_path = ws.join("src/model.rs");
    let lib_path = ws.join("src/lib.rs");
    fs::write(&model_path, model_src).unwrap();
    fs::write(&lib_path, lib_src).unwrap();

    let root_uri = Url::from_file_path(&ws).unwrap().to_string();
    let lib_uri = Url::from_file_path(&lib_path).unwrap().to_string();
    let model_uri = Url::from_file_path(&model_path).unwrap().to_string();

    let (server_conn, client_conn) = Connection::memory();
    let cfg = LspConfig {
        manifest_path: Some(ws.join("Cargo.toml")),
        world_path: Some(tmp.0.join("world.ridx")),
        shards_dir: Some(tmp.0.join("shards")),
        include_std: false,
        diagnostics: false,
        threads: 2,
        isolate_indexer: false,
        ..LspConfig::default()
    };

    let srv_handle = std::thread::spawn(move || {
        run_with_connection(&server_conn, cfg).expect("lsp server run");
    });

    // 1. Initialize handshake
    let init_res = send_req(
        &client_conn,
        1,
        "initialize",
        json!({ "rootUri": root_uri, "capabilities": {} }),
    );
    assert_eq!(
        init_res.pointer("/capabilities/definitionProvider"),
        Some(&json!(true))
    );
    assert_eq!(
        init_res.pointer("/capabilities/typeDefinitionProvider"),
        Some(&json!(true))
    );
    assert_eq!(
        init_res.pointer("/capabilities/implementationProvider"),
        Some(&json!(true))
    );
    assert_eq!(
        init_res.pointer("/capabilities/callHierarchyProvider"),
        Some(&json!(true))
    );
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();

    wait_index_done(&client_conn);

    // 2. textDocument/definition on `User::create` (line 4, col 24 in lib.rs)
    let def_res = send_req(
        &client_conn,
        2,
        "textDocument/definition",
        json!({
            "textDocument": { "uri": lib_uri },
            "position": { "line": 4, "character": 25 }
        }),
    );
    let defs = def_res.as_array().expect("definition array");
    assert!(!defs.is_empty(), "expected definition for User::create");
    assert!(
        defs[0]["uri"].as_str().unwrap().ends_with("src/model.rs"),
        "expected model.rs, got {:?}",
        defs
    );
    assert_eq!(defs[0]["range"]["start"]["line"], json!(10));

    // 3. textDocument/typeDefinition on local variable `u` (line 5, col 4 -> `u.greet()`)
    let ty_res = send_req(
        &client_conn,
        3,
        "textDocument/typeDefinition",
        json!({
            "textDocument": { "uri": lib_uri },
            "position": { "line": 5, "character": 4 }
        }),
    );
    let tys = ty_res.as_array().expect("typeDefinition array");
    assert!(!tys.is_empty(), "expected typeDefinition for local `u`");
    assert_eq!(tys[0]["range"]["start"]["line"], json!(1)); // `pub struct User`

    // 4. textDocument/implementation on `Greeter` trait (line 1, col 20 in lib.rs)
    let impl_res = send_req(
        &client_conn,
        4,
        "textDocument/implementation",
        json!({
            "textDocument": { "uri": lib_uri },
            "position": { "line": 1, "character": 20 }
        }),
    );
    let impls = impl_res.as_array().expect("implementation array");
    assert!(!impls.is_empty(), "expected impl Greeter for User");
    assert_eq!(impls[0]["range"]["start"]["line"], json!(15));

    // 5. textDocument/hover on `User` -> checks zero-copy `pread` docstring!
    let hover_res = send_req(
        &client_conn,
        5,
        "textDocument/hover",
        json!({
            "textDocument": { "uri": lib_uri },
            "position": { "line": 1, "character": 29 }
        }),
    );
    let md = hover_res
        .pointer("/contents/value")
        .and_then(Value::as_str)
        .unwrap_or("");
    assert!(
        md.contains("pub struct User"),
        "hover missing signature: {md}"
    );
    assert!(
        md.contains("Core user record."),
        "hover missing pread docstring: {md}"
    );

    // 6. Live unsaved dirty buffer edit (`didOpen` + `didChange`) -> `documentSymbol` reflects new fn immediately!
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({
                "textDocument": { "uri": lib_uri, "languageId": "rust", "version": 1, "text": lib_src }
            }),
        )))
        .unwrap();
    let edited_lib = format!("{lib_src}\npub fn unsaved_live_fn() {{}}\n");
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didChange".to_owned(),
            json!({
                "textDocument": { "uri": lib_uri, "version": 2 },
                "contentChanges": [{ "text": edited_lib }]
            }),
        )))
        .unwrap();
    let doc_syms = send_req(
        &client_conn,
        6,
        "textDocument/documentSymbol",
        json!({ "textDocument": { "uri": lib_uri } }),
    );
    let names: Vec<&str> = doc_syms
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|v| v["name"].as_str())
        .collect();
    assert!(
        names.contains(&"unsaved_live_fn"),
        "dirty buffer outline must include unsaved_live_fn, got {:?}",
        names
    );

    // 7. workspace/symbol FST search
    let ws_syms = send_req(
        &client_conn,
        7,
        "workspace/symbol",
        json!({ "query": "Greet" }),
    );
    assert!(
        ws_syms
            .as_array()
            .unwrap()
            .iter()
            .any(|s| s["name"] == "Greeter"),
        "workspace/symbol missing Greeter: {ws_syms}"
    );

    // 8. textDocument/references on `make_greeting`
    let refs = send_req(
        &client_conn,
        8,
        "textDocument/references",
        json!({
            "textDocument": { "uri": lib_uri },
            "position": { "line": 3, "character": 8 },
            "context": { "includeDeclaration": false }
        }),
    );
    assert!(
        refs.as_array()
            .unwrap()
            .iter()
            .any(|r| r["range"]["start"]["line"] == json!(9)),
        "references should find call in entry() at line 9, got {refs}"
    );

    // 9. Call Hierarchy: prepare + incomingCalls + outgoingCalls on `make_greeting`
    let prep = send_req(
        &client_conn,
        9,
        "textDocument/prepareCallHierarchy",
        json!({
            "textDocument": { "uri": lib_uri },
            "position": { "line": 3, "character": 8 }
        }),
    );
    let item = prep.as_array().unwrap()[0].clone();
    assert_eq!(item["name"], json!("make_greeting"));

    let incoming = send_req(
        &client_conn,
        10,
        "callHierarchy/incomingCalls",
        json!({ "item": item }),
    );
    assert!(
        incoming
            .as_array()
            .unwrap()
            .iter()
            .any(|c| c["from"]["name"] == json!("entry")),
        "incomingCalls should include `entry`, got {incoming}"
    );

    let outgoing = send_req(
        &client_conn,
        11,
        "callHierarchy/outgoingCalls",
        json!({ "item": item }),
    );
    let out_names: Vec<&str> = outgoing
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|c| c.pointer("/to/name").and_then(Value::as_str))
        .collect();
    assert!(
        out_names.contains(&"create") || out_names.contains(&"greet"),
        "outgoingCalls should include create/greet, got {outgoing}"
    );

    // 10. Clean LSP shutdown & exit
    let _ = send_req(&client_conn, 12, "shutdown", Value::Null);
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "exit".to_owned(),
            Value::Null,
        )))
        .unwrap();
    let _ = model_uri;
    srv_handle.join().expect("server thread clean exit");
}

#[test]
fn diagnostics_lifecycle_utf16_and_self_crate_jumps_e2e() {
    let tmp = TempDir::new("diag-utf16");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();

    fs::write(
        ws.join("Cargo.toml"),
        r#"[package]
name = "diag_demo"
version = "0.1.0"
edition = "2024"
"#,
    )
    .unwrap();

    let helper_src = r#"/// 用户助手 🦀
pub struct Helper {
    pub val: usize,
}

impl Helper {
    pub fn build(val: usize) -> Self {
        Self { val }
    }
    pub fn read(&self) -> usize {
        self.val
    }
}
"#;
    let lib_error = r#"pub mod helper;
use crate::helper::Helper;

pub fn broken() -> usize {
    let tag = "你好🦀世界"; let h = Helper::build(7);
    let _crabs = "🦀🦀"; let bad: usize = "mismatch";
    h.read() + bad
}
"#;
    let helper_path = ws.join("src/helper.rs");
    let lib_path = ws.join("src/lib.rs");
    fs::write(&helper_path, helper_src).unwrap();
    fs::write(&lib_path, lib_error).unwrap();

    let root_uri = Url::from_file_path(&ws).unwrap().to_string();
    let lib_uri = Url::from_file_path(&lib_path).unwrap().to_string();
    let helper_uri = Url::from_file_path(&helper_path).unwrap().to_string();

    let (server_conn, client_conn) = Connection::memory();
    let cfg = LspConfig {
        manifest_path: Some(ws.join("Cargo.toml")),
        world_path: Some(tmp.0.join("world.ridx")),
        shards_dir: Some(tmp.0.join("shards")),
        include_std: false,
        diagnostics: true,
        threads: 2,
        isolate_indexer: false,
        ..LspConfig::default()
    };

    let srv_handle = std::thread::spawn(move || {
        run_with_connection(&server_conn, cfg).expect("lsp server run");
    });

    let _ = send_req(
        &client_conn,
        1,
        "initialize",
        json!({ "rootUri": root_uri, "capabilities": {} }),
    );
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();

    // Wait for BOTH initial index completion AND real `cargo check` E0308 diagnostic!
    let line5 = lib_error.lines().nth(5).unwrap();
    let mismatch_byte = line5.find("\"mismatch\"").unwrap();
    let expected_err_u16_start = line5[..mismatch_byte].encode_utf16().count() as u64;
    let expected_err_u16_end = line5[..mismatch_byte + "\"mismatch\"".len()]
        .encode_utf16()
        .count() as u64;
    let mut saw_index = false;
    let mut saw_e0308 = false;
    while !(saw_index && saw_e0308) {
        match client_conn
            .receiver
            .recv_timeout(Duration::from_secs(20))
            .expect("timed out waiting for E0308 diagnostic")
        {
            Message::Request(srv_req) => {
                let _ = client_conn
                    .sender
                    .send(Message::Response(lsp_server::Response::new_ok(
                        srv_req.id,
                        Value::Null,
                    )));
            }
            Message::Notification(n) if n.method == "$/progress" => {
                if n.params.pointer("/value/kind").and_then(Value::as_str) == Some("end") {
                    saw_index = true;
                }
            }
            Message::Notification(n)
                if n.method == "textDocument/publishDiagnostics" && n.params["uri"] == lib_uri =>
            {
                if let Some(ds) = n.params["diagnostics"].as_array()
                    && let Some(err) = ds
                        .iter()
                        .find(|d| d["code"] == "E0308" && d["severity"] == 1)
                {
                    // Exact UTF-16 column conversion on a line with non-BMP emoji (`🦀🦀`):
                    assert_eq!(err["range"]["start"]["line"], json!(5));
                    assert_eq!(
                        err["range"]["start"]["character"].as_u64(),
                        Some(expected_err_u16_start),
                        "E0308 start col must be exact UTF-16 code units after 🦀🦀: {err:?}"
                    );
                    assert_eq!(
                        err["range"]["end"]["character"].as_u64(),
                        Some(expected_err_u16_end),
                        "E0308 end col must be exact UTF-16 code units after 🦀🦀: {err:?}"
                    );
                    saw_e0308 = true;
                }
            }
            _ => {}
        }
    }
    assert!(
        ws.join("target/rsym-check").is_dir(),
        "must use isolated target/rsym-check"
    );
    assert!(
        !ws.join("target/debug").exists(),
        "must not touch user target/debug"
    );

    // UTF-16 test: `build` on line 4 after `"你好🦀世界"` (UTF-16 col = 40!)
    let line4 = lib_error.lines().nth(4).unwrap();
    let build_byte = line4.find("build").unwrap();
    let build_utf16: u32 = line4[..build_byte].encode_utf16().count() as u32;
    let def_u16 = send_req(
        &client_conn,
        2,
        "textDocument/definition",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 4, "character": build_utf16 } }),
    );
    assert_eq!(
        def_u16.as_array().unwrap()[0]["range"]["start"]["line"],
        json!(6)
    );

    // Expression `self` inside `impl Helper` jumps to `&self` param (line 9, 1:1 with rust-analyzer),
    // while `textDocument/typeDefinition` jumps to `struct Helper` (line 1)!
    let def_self = send_req(
        &client_conn,
        3,
        "textDocument/definition",
        json!({ "textDocument": { "uri": helper_uri }, "position": { "line": 10, "character": 9 } }),
    );
    let self_defs = def_self.as_array().unwrap();
    assert!(!self_defs.is_empty());
    assert!(
        self_defs[0]["uri"]
            .as_str()
            .unwrap()
            .ends_with("src/helper.rs")
    );
    assert_eq!(self_defs[0]["range"]["start"]["line"], json!(9));

    let tydef_self = send_req(
        &client_conn,
        30,
        "textDocument/typeDefinition",
        json!({ "textDocument": { "uri": helper_uri }, "position": { "line": 10, "character": 9 } }),
    );
    let self_tydefs = tydef_self.as_array().unwrap();
    assert!(!self_tydefs.is_empty());
    assert!(
        self_tydefs[0]["uri"]
            .as_str()
            .unwrap()
            .ends_with("src/helper.rs")
    );
    assert_eq!(self_tydefs[0]["range"]["start"]["line"], json!(1));

    // `crate` keyword in `use crate::helper::Helper;` jumps to crate root `src/lib.rs:0:0`!
    let def_crate = send_req(
        &client_conn,
        4,
        "textDocument/definition",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 1, "character": 5 } }),
    );
    let crate_defs = def_crate.as_array().unwrap();
    assert!(!crate_defs.is_empty());
    assert!(
        crate_defs[0]["uri"]
            .as_str()
            .unwrap()
            .ends_with("src/lib.rs")
    );

    // Fix error -> leave only warning (`unused_var`), save -> verify warning appears & E0308 gone!
    let lib_warn = r#"pub mod helper;
use crate::helper::Helper;

pub fn fixed() -> usize {
    let unused_var = 123;
    let h = Helper::build(7);
    h.read()
}
"#;
    fs::write(&lib_path, lib_warn).unwrap();
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didSave".to_owned(),
            json!({ "textDocument": { "uri": lib_uri } }),
        )))
        .unwrap();

    loop {
        match client_conn
            .receiver
            .recv_timeout(Duration::from_secs(20))
            .expect("timed out waiting for warning diagnostic")
        {
            Message::Request(srv_req) => {
                let _ = client_conn
                    .sender
                    .send(Message::Response(lsp_server::Response::new_ok(
                        srv_req.id,
                        Value::Null,
                    )));
            }
            Message::Notification(n)
                if n.method == "textDocument/publishDiagnostics" && n.params["uri"] == lib_uri =>
            {
                let ds = n.params["diagnostics"].as_array().unwrap();
                let has_warn = ds.iter().any(|d| d["severity"] == 2);
                let has_err = ds.iter().any(|d| d["severity"] == 1);
                if has_warn && !has_err {
                    break;
                }
            }
            _ => {}
        }
    }

    // Fix warning too -> verify diagnostics CLEAR to `[]`!
    let lib_clean = r#"pub mod helper;
use crate::helper::Helper;

pub fn fixed() -> usize {
    let h = Helper::build(7);
    h.read()
}
"#;
    fs::write(&lib_path, lib_clean).unwrap();
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didSave".to_owned(),
            json!({ "textDocument": { "uri": lib_uri } }),
        )))
        .unwrap();

    loop {
        match client_conn
            .receiver
            .recv_timeout(Duration::from_secs(20))
            .expect("timed out waiting for warning diagnostic")
        {
            Message::Request(srv_req) => {
                let _ = client_conn
                    .sender
                    .send(Message::Response(lsp_server::Response::new_ok(
                        srv_req.id,
                        Value::Null,
                    )));
            }
            Message::Notification(n)
                if n.method == "textDocument/publishDiagnostics"
                    && n.params["uri"] == lib_uri
                    && n.params["diagnostics"].as_array().unwrap().is_empty() =>
            {
                break;
            }
            _ => {}
        }
    }

    let _ = send_req(&client_conn, 5, "shutdown", Value::Null);
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "exit".to_owned(),
            Value::Null,
        )))
        .unwrap();
    srv_handle.join().expect("server thread clean exit");
}

#[test]
fn tier2_dirty_overlay_and_inlay_lsp_protocol_e2e() {
    let tmp = TempDir::new("gaps");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();

    fs::write(
        ws.join("Cargo.toml"),
        r#"[package]
name = "gaps_lsp"
version = "0.1.0"
edition = "2024"
"#,
    )
    .unwrap();

    let types_src = r#"pub trait Greeter {
    fn greet(&self) -> u32;
}

pub struct User {
    pub id: u32,
}

impl Greeter for User {
    fn greet(&self) -> u32 {
        self.id
    }
}

pub struct UnimportedHelper {
    pub val: u32,
}
"#;

    // Deliberately triggers `clippy::needless_return` so clippy diagnostics test proves real clippy execution!
    let lib_src = r#"pub mod types;
use crate::types::{Greeter, User};

pub fn demo(u: &User) -> u32 {
    let x = u.greet();
    let mut acc = x + 1;
    acc += x;
    let x = x + acc;
    return x;
}
"#;

    let types_path = ws.join("src/types.rs");
    let lib_path = ws.join("src/lib.rs");
    fs::write(&types_path, types_src).unwrap();
    fs::write(&lib_path, lib_src).unwrap();

    let root_uri = Url::from_file_path(&ws).unwrap().to_string();
    let types_uri = Url::from_file_path(&types_path).unwrap().to_string();
    let lib_uri = Url::from_file_path(&lib_path).unwrap().to_string();

    let (server_conn, client_conn) = Connection::memory();
    let cfg = LspConfig {
        manifest_path: Some(ws.join("Cargo.toml")),
        world_path: Some(tmp.0.join("world.ridx")),
        shards_dir: Some(tmp.0.join("shards")),
        include_std: false,
        diagnostics: true,
        threads: 2,
        isolate_indexer: false,
        ..LspConfig::default()
    };

    let srv_handle = std::thread::spawn(move || {
        run_with_connection(&server_conn, cfg).expect("lsp server run");
    });

    // 1. Initialize with `check.command = "clippy"` and verify all new capabilities!
    let init_res = send_req(
        &client_conn,
        1,
        "initialize",
        json!({
            "rootUri": root_uri,
            "capabilities": {},
            "initializationOptions": {
                "check": { "command": "clippy" }
            }
        }),
    );
    assert_eq!(
        init_res.pointer("/capabilities/textDocumentSync/change"),
        Some(&json!(2))
    );
    assert_eq!(
        init_res.pointer("/capabilities/declarationProvider"),
        Some(&json!(true))
    );
    assert_eq!(
        init_res.pointer("/capabilities/documentHighlightProvider"),
        Some(&json!(true))
    );
    assert_eq!(
        init_res.pointer("/capabilities/inlayHintProvider"),
        Some(&json!({ "resolveProvider": true }))
    );

    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();

    // Wait for both initial indexing AND real `cargo clippy` diagnostic (`clippy::needless_return`)!
    let mut saw_index = false;
    let mut saw_clippy = false;
    while !saw_index || !saw_clippy {
        match client_conn
            .receiver
            .recv_timeout(Duration::from_secs(30))
            .expect("timed out waiting for index + clippy")
        {
            Message::Request(srv_req) => {
                let _ = client_conn
                    .sender
                    .send(Message::Response(lsp_server::Response::new_ok(
                        srv_req.id,
                        Value::Null,
                    )));
            }
            Message::Notification(n) if n.method == "$/progress" => {
                if n.params.pointer("/value/kind").and_then(Value::as_str) == Some("end") {
                    saw_index = true;
                }
            }
            Message::Notification(n)
                if n.method == "textDocument/publishDiagnostics"
                    && n.params["uri"] == lib_uri
                    && n.params["diagnostics"].as_array().is_some_and(|ds| {
                        ds.iter().any(|d| {
                            d["source"] == "clippy"
                                && d["code"]
                                    .as_str()
                                    .is_some_and(|c| c.starts_with("clippy::"))
                        })
                    }) =>
            {
                saw_clippy = true;
            }
            _ => {}
        }
    }

    // 2. textDocument/declaration AND textDocument/definition from `impl Greeter for User { fn greet }`
    //    -> `trait Greeter { fn greet }` (line 1)!
    let decl_impl = send_req(
        &client_conn,
        2,
        "textDocument/declaration",
        json!({
            "textDocument": { "uri": types_uri },
            "position": { "line": 9, "character": 8 }
        }),
    );
    assert_eq!(
        decl_impl.as_array().unwrap()[0]["range"]["start"]["line"],
        json!(1)
    );

    let def_impl = send_req(
        &client_conn,
        202,
        "textDocument/definition",
        json!({
            "textDocument": { "uri": types_uri },
            "position": { "line": 9, "character": 8 }
        }),
    );
    assert_eq!(
        def_impl.as_array().unwrap()[0]["range"]["start"]["line"],
        json!(1)
    );

    // Also textDocument/declaration from `u.greet()` call site -> `trait Greeter { fn greet }` (line 1)!
    let decl_call = send_req(
        &client_conn,
        3,
        "textDocument/declaration",
        json!({
            "textDocument": { "uri": lib_uri },
            "position": { "line": 4, "character": 15 }
        }),
    );
    assert_eq!(
        decl_call.as_array().unwrap()[0]["range"]["start"]["line"],
        json!(1)
    );

    // 3. textDocument/documentHighlight on first `x` (line 4, col 8): 1 Write + 3 Reads (NOT shadowed `let x` or `return x`)!
    let hl = send_req(
        &client_conn,
        4,
        "textDocument/documentHighlight",
        json!({
            "textDocument": { "uri": lib_uri },
            "position": { "line": 4, "character": 8 }
        }),
    );
    let hls = hl.as_array().expect("documentHighlight array");
    assert_eq!(
        hls.len(),
        4,
        "expected decl(Write) + 3 reads for first x, got {hls:?}"
    );
    assert_eq!(hls[0]["kind"], json!(3)); // Write
    assert_eq!(hls[1]["kind"], json!(2)); // Read (`x + 1`)
    assert_eq!(hls[2]["kind"], json!(2)); // Read (`acc += x`)
    assert_eq!(hls[3]["kind"], json!(2)); // Read (RHS of `let x = x + acc`)

    // 4. textDocument/references on shadowed `x` (`return x;` line 8, col 11) with includeDeclaration: false -> ONLY 1 ref (`return x;`)!
    let local_refs = send_req(
        &client_conn,
        5,
        "textDocument/references",
        json!({
            "textDocument": { "uri": lib_uri },
            "position": { "line": 8, "character": 11 },
            "context": { "includeDeclaration": false }
        }),
    );
    let lrefs = local_refs.as_array().expect("local references array");
    assert_eq!(
        lrefs.len(),
        1,
        "shadowed x should have 1 read reference, got {lrefs:?}"
    );
    assert_eq!(lrefs[0]["range"]["start"]["line"], json!(8));

    // 5. textDocument/inlayHint on viewport [0..10] -> shows `: u32` for `let x = u.greet();`!
    let hints = send_req(
        &client_conn,
        6,
        "textDocument/inlayHint",
        json!({
            "textDocument": { "uri": lib_uri },
            "range": {
                "start": { "line": 0, "character": 0 },
                "end": { "line": 10, "character": 0 }
            }
        }),
    );
    let hint_arr = hints.as_array().expect("inlayHint array");
    assert!(
        hint_arr
            .iter()
            .any(|h| h["label"] == json!(": u32") && h["kind"] == json!(1)),
        "expected `: u32` type inlay hint, got {hint_arr:?}"
    );

    // 6. Incremental `textDocument/didChange` (change: 2) with multi-edit UTF-16 ranges adding
    //    unsaved `use` + unsaved `struct LiveBuf` + `impl LiveBuf { fn ping }` BEFORE `didSave`!
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({
                "textDocument": { "uri": lib_uri, "languageId": "rust", "version": 1, "text": lib_src }
            }),
        )))
        .unwrap();

    // Two sequential incremental edits in one didChange notification:
    // Edit 1: Insert `use crate::types::UnimportedHelper;\n` at line 0, col 0.
    // Edit 2: Append a new function + struct + impl at EOF (line 11, col 0 after Edit 1).
    let appended = "\n/// Unsaved doc 🦀.\npub struct LiveBuf { pub n: u32 }\nimpl LiveBuf { pub fn ping(&self) -> u32 { self.n } }\npub fn use_live(h: UnimportedHelper, b: LiveBuf) -> u32 { h.val + b.ping() }\n";
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didChange".to_owned(),
            json!({
                "textDocument": { "uri": lib_uri, "version": 2 },
                "contentChanges": [
                    {
                        "range": {
                            "start": { "line": 0, "character": 0 },
                            "end": { "line": 0, "character": 0 }
                        },
                        "text": "use crate::types::UnimportedHelper;\n"
                    },
                    {
                        "range": {
                            "start": { "line": 11, "character": 0 },
                            "end": { "line": 11, "character": 0 }
                        },
                        "text": appended
                    }
                ]
            }),
        )))
        .unwrap();

    // Compute exact line of `pub fn use_live(h: UnimportedHelper, b: LiveBuf) -> u32 { h.val + b.ping() }`
    // Line 0: use crate::types::UnimportedHelper;
    // Lines 1..10: original 10 lines of lib_src
    // Line 11: empty
    // Line 12: /// Unsaved doc 🦀.
    // Line 13: pub struct LiveBuf ...
    // Line 14: impl LiveBuf ...
    // Line 15: pub fn use_live(h: UnimportedHelper, b: LiveBuf) -> u32 { h.val + b.ping() }
    let use_live_line =
        "pub fn use_live(h: UnimportedHelper, b: LiveBuf) -> u32 { h.val + b.ping() }";
    let uh_col = use_live_line.find("UnimportedHelper").unwrap() as u32;
    let ping_col = use_live_line.find("ping").unwrap() as u32;
    let lb_col = use_live_line.find("LiveBuf").unwrap() as u32;

    let def_uh = send_req(
        &client_conn,
        7,
        "textDocument/definition",
        json!({
            "textDocument": { "uri": lib_uri },
            "position": { "line": 15, "character": uh_col + 2 }
        }),
    );
    assert!(
        def_uh.as_array().unwrap()[0]["uri"]
            .as_str()
            .unwrap()
            .ends_with("src/types.rs"),
        "unsaved incremental `use` must resolve to types.rs: {def_uh}"
    );

    let def_ping = send_req(
        &client_conn,
        8,
        "textDocument/definition",
        json!({
            "textDocument": { "uri": lib_uri },
            "position": { "line": 15, "character": ping_col + 1 }
        }),
    );
    assert_eq!(
        def_ping.as_array().unwrap()[0]["range"]["start"]["line"],
        json!(14),
        "unsaved `b.ping()` must jump to line 14 `impl LiveBuf`: {def_ping}"
    );

    let hov_lb = send_req(
        &client_conn,
        9,
        "textDocument/hover",
        json!({
            "textDocument": { "uri": lib_uri },
            "position": { "line": 15, "character": lb_col + 1 }
        }),
    );
    let hov_md = hov_lb
        .pointer("/contents/value")
        .and_then(Value::as_str)
        .unwrap_or("");
    assert!(
        hov_md.contains("Unsaved doc 🦀."),
        "hover on unsaved LiveBuf missing doc: {hov_md}"
    );

    let _ = send_req(&client_conn, 10, "shutdown", Value::Null);
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "exit".to_owned(),
            Value::Null,
        )))
        .unwrap();
    srv_handle.join().expect("server thread clean exit");
}

#[test]
fn utf16_references_inlay_opt_out_and_rapid_didchange_didsave_clippy_race_e2e() {
    let tmp = TempDir::new("race-utf16");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();

    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"race_lsp\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();

    // Line 0: pub fn target_fn() -> u32 { 7 }
    // Line 1: pub fn caller() -> u32 { let _ = "🦀中文"; target_fn() }
    let lib_src = "pub fn target_fn() -> u32 { 7 }\r\npub fn caller() -> u32 { let _ = \"🦀中文\"; target_fn() }\r\n";
    let lib_path = ws.join("src/lib.rs");
    fs::write(&lib_path, lib_src).unwrap();

    let root_uri = Url::from_file_path(&ws).unwrap().to_string();
    let lib_uri = Url::from_file_path(&lib_path).unwrap().to_string();

    let (server_conn, client_conn) = Connection::memory();
    let cfg = LspConfig {
        manifest_path: Some(ws.join("Cargo.toml")),
        world_path: Some(tmp.0.join("world.ridx")),
        shards_dir: Some(tmp.0.join("shards")),
        include_std: false,
        diagnostics: true,
        threads: 2,
        isolate_indexer: false,
        ..LspConfig::default()
    };
    let srv_handle = std::thread::spawn(move || {
        run_with_connection(&server_conn, cfg).expect("lsp server run");
    });

    // 1. `initializationOptions.inlayHints = false` MUST advertise `inlayHintProvider: false` in `InitializeResult`!
    let init_res = send_req(
        &client_conn,
        1,
        "initialize",
        json!({
            "rootUri": root_uri,
            "capabilities": {},
            "initializationOptions": {
                "inlayHints": false,
                "check": { "command": "clippy" }
            }
        }),
    );
    assert_eq!(
        init_res.pointer("/capabilities/inlayHintProvider"),
        Some(&json!(false)),
        "inlayHintProvider must reflect initializationOptions.inlayHints=false: {init_res}"
    );
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();
    wait_index_done(&client_conn);

    // 2. UTF-16 `textDocument/references` on a line with emoji `"🦀"` (4 UTF-8 bytes, 2 UTF-16 units)
    //    and CJK `"中文"` (6 UTF-8 bytes, 2 UTF-16 units)!
    let line1 = "pub fn caller() -> u32 { let _ = \"🦀中文\"; target_fn() }";
    let prefix = &line1[..line1.find("target_fn").unwrap()];
    let expected_utf16_col = prefix.encode_utf16().count() as u64;
    let raw_byte_col = prefix.len() as u64;
    assert_ne!(
        expected_utf16_col, raw_byte_col,
        "sanity check: UTF-16 col != UTF-8 byte col"
    );

    let refs = send_req(
        &client_conn,
        2,
        "textDocument/references",
        json!({
            "textDocument": { "uri": lib_uri },
            "position": { "line": 0, "character": 7 },
            "context": { "includeDeclaration": false }
        }),
    );
    let arr = refs.as_array().expect("refs array");
    assert_eq!(arr.len(), 1, "expected 1 reference to target_fn: {refs}");
    assert_eq!(arr[0]["range"]["start"]["line"], json!(1));
    assert_eq!(
        arr[0]["range"]["start"]["character"],
        json!(expected_utf16_col),
        "references character must be exact UTF-16 column ({expected_utf16_col}), not byte offset ({raw_byte_col}): {refs}"
    );
    assert_eq!(
        arr[0]["range"]["end"]["character"],
        json!(expected_utf16_col + "target_fn".len() as u64),
    );

    // 3. Hammer rapid interleaved incremental UTF-16 `didChange` (with CRLF + emoji) + `didSave` +
    //    `cargo clippy` cancellation race!
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({
                "textDocument": {
                    "uri": lib_uri,
                    "languageId": "rust",
                    "version": 1,
                    "text": lib_src
                }
            }),
        )))
        .unwrap();

    // Introduce a clippy lint (`return 7;`), save, immediately edit again + save to cancel gen N with gen N+1!
    let bad_src = "pub fn target_fn() -> u32 { return 7; }\r\npub fn caller() -> u32 { let _ = \"🦀中文\"; target_fn() }\r\n";
    fs::write(&lib_path, bad_src).unwrap();
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didChange".to_owned(),
            json!({
                "textDocument": { "uri": lib_uri, "version": 2 },
                "contentChanges": [
                    {
                        "range": { "start": { "line": 0, "character": 28 }, "end": { "line": 0, "character": 29 } },
                        "text": "return 7;"
                    }
                ]
            }),
        )))
        .unwrap();
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didSave".to_owned(),
            json!({ "textDocument": { "uri": lib_uri } }),
        )))
        .unwrap();
    std::thread::sleep(Duration::from_millis(280)); // Let first clippy spawn so next save cancels it!

    // Immediately replace back to clean code via incremental UTF-16 edit + save!
    let clean_final = "pub fn target_fn() -> u32 { 42 }\r\npub fn caller() -> u32 { let _ = \"🦀中文\"; target_fn() }\r\n";
    fs::write(&lib_path, clean_final).unwrap();
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didChange".to_owned(),
            json!({
                "textDocument": { "uri": lib_uri, "version": 3 },
                "contentChanges": [
                    {
                        "range": { "start": { "line": 0, "character": 28 }, "end": { "line": 0, "character": 37 } },
                        "text": "42"
                    }
                ]
            }),
        )))
        .unwrap();
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didSave".to_owned(),
            json!({ "textDocument": { "uri": lib_uri } }),
        )))
        .unwrap();

    // Verify queries still work cleanly right during in-flight save/clippy cancellation!
    let def_res = send_req(
        &client_conn,
        3,
        "textDocument/definition",
        json!({
            "textDocument": { "uri": lib_uri },
            "position": { "line": 1, "character": expected_utf16_col + 2 }
        }),
    );
    assert_eq!(
        def_res.as_array().unwrap()[0]["range"]["start"]["line"],
        json!(0)
    );

    // Wait briefly and verify clean shutdown with zero panics or child leaks.
    let _ = send_req(&client_conn, 4, "shutdown", Value::Null);
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "exit".to_owned(),
            Value::Null,
        )))
        .unwrap();
    srv_handle
        .join()
        .expect("server thread clean exit after rapid clippy cancellation");
}

#[test]
fn deletion_shadowing_incremental_save_watched_files_and_external_reload_e2e() {
    let tmp = TempDir::new("lsp-incremental");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"p2_lsp\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    let sub_path = ws.join("src/sub.rs");
    fs::write(
        &sub_path,
        "pub struct KeepFromSub;\npub struct ImportedType;\n",
    )
    .unwrap();
    let lib_path = ws.join("src/lib.rs");
    let lib_v1 = concat!(
        "pub mod sub;\n",
        "use sub::ImportedType;\n",
        "pub struct GhostStruct;\n",
        "pub fn use_all(_a: GhostStruct, _b: ImportedType, _c: sub::KeepFromSub) {}\n",
    );
    fs::write(&lib_path, lib_v1).unwrap();

    let world_path = tmp.0.join("rsym").join("world.ridx");
    let shards_dir = tmp.0.join("shards");
    rsym_index::index_workspace(&rsym_index::IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: shards_dir.clone(),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .expect("initial index");

    let (client_conn, server_conn) = Connection::memory();
    let cfg = LspConfig {
        manifest_path: Some(ws.join("Cargo.toml")),
        world_path: Some(world_path.clone()),
        shards_dir: Some(shards_dir.clone()),
        include_std: false,
        diagnostics: false,
        threads: 2,
        isolate_indexer: false,
        ..LspConfig::default()
    };
    let srv_handle = std::thread::spawn(move || {
        rsym_lsp::run_with_connection(&server_conn, cfg).expect("run_with_connection");
    });

    let root_uri = Url::from_file_path(&ws).unwrap().to_string();
    let lib_uri = Url::from_file_path(&lib_path).unwrap().to_string();
    let _ = send_req(
        &client_conn,
        1,
        "initialize",
        json!({
            "rootUri": root_uri,
            "capabilities": {
                "workspace": { "didChangeWatchedFiles": { "dynamicRegistration": true } }
            }
        }),
    );
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();

    // 1. Clean `didOpen` (zero overlay parse!) + verify baseline defs resolve.
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({
                "textDocument": { "uri": lib_uri, "languageId": "rust", "version": 1, "text": lib_v1 }
            }),
        )))
        .unwrap();

    let def_ghost_v1 = send_req(
        &client_conn,
        2,
        "textDocument/definition",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 3, "character": 20 } }),
    );
    assert!(
        !def_ghost_v1.as_array().unwrap().is_empty(),
        "GhostStruct must resolve initially"
    );

    // 2. Unsaved `didChange` DELETING `GhostStruct` and `use sub::ImportedType;` while KEEPING `pub mod sub;`:
    //    Deletion shadowing must immediately hide `GhostStruct` and `ImportedType` while preserving `sub::KeepFromSub`!
    let lib_v2_unsaved = concat!(
        "pub mod sub;\n",
        "// deleted use ImportedType\n",
        "// deleted GhostStruct\n",
        "pub fn use_all(_a: GhostStruct, _b: ImportedType, _c: sub::KeepFromSub) {}\n",
    );
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didChange".to_owned(),
            json!({
                "textDocument": { "uri": lib_uri, "version": 2 },
                "contentChanges": [{ "text": lib_v2_unsaved }]
            }),
        )))
        .unwrap();

    let def_ghost_deleted = send_req(
        &client_conn,
        3,
        "textDocument/definition",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 3, "character": 20 } }),
    );
    assert!(
        def_ghost_deleted.as_array().unwrap().is_empty(),
        "deleted GhostStruct must be shadowed immediately in dirty overlay: {def_ghost_deleted}"
    );
    let def_sub_kept = send_req(
        &client_conn,
        4,
        "textDocument/definition",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 3, "character": 60 } }),
    );
    let sub_arr = def_sub_kept.as_array().unwrap();
    assert!(
        !sub_arr.is_empty(),
        "sub::KeepFromSub must still resolve when `pub mod sub;` is kept"
    );
    assert!(sub_arr[0]["uri"].as_str().unwrap().ends_with("src/sub.rs"));

    // 3. Immediate first-save incremental refresh (no 250ms debounce!) -> write new symbol & save!
    std::thread::sleep(Duration::from_millis(20));
    let lib_v3_saved = concat!(
        "pub mod sub;\n",
        "pub struct SavedFastStruct;\n",
        "pub fn check_saved(_s: SavedFastStruct) {}\n",
    );
    fs::write(&lib_path, lib_v3_saved).unwrap();
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didChange".to_owned(),
            json!({
                "textDocument": { "uri": lib_uri, "version": 3 },
                "contentChanges": [{ "text": lib_v3_saved }]
            }),
        )))
        .unwrap();
    let t_save = std::time::Instant::now();
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didSave".to_owned(),
            json!({ "textDocument": { "uri": lib_uri } }),
        )))
        .unwrap();

    // Wait for `$/progress` end notification carrying "Refreshed ...".
    let mut saw_refreshed = false;
    while t_save.elapsed() < Duration::from_secs(5) {
        match client_conn.receiver.recv_timeout(Duration::from_secs(5)) {
            Ok(Message::Request(srv_req)) => {
                let _ = client_conn
                    .sender
                    .send(Message::Response(lsp_server::Response::new_ok(
                        srv_req.id,
                        Value::Null,
                    )));
            }
            Ok(Message::Notification(n))
                if n.method == "$/progress" && n.params["value"]["kind"] == "end" =>
            {
                let msg = n.params["value"]["message"].as_str().unwrap_or("");
                if msg.starts_with("Refreshed ") {
                    saw_refreshed = true;
                    break;
                }
            }
            _ => {}
        }
    }
    assert!(
        saw_refreshed,
        "didSave should trigger immediate incremental refresh"
    );

    // 4. External CLI/agent publishes a new `world.ridx` behind LSP's back -> next query reloads automatically!
    std::thread::sleep(Duration::from_millis(20));
    fs::write(
        &sub_path,
        "pub struct KeepFromSub;\npub struct ExternalAgentAdded;\n",
    )
    .unwrap();
    let r_ext = rsym_index::refresh_workspace_incremental(&rsym_index::IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path,
        shards_dir,
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .expect("external incremental refresh");
    assert!(r_ext.incremental);

    let ws_syms = send_req(
        &client_conn,
        5,
        "workspace/symbol",
        json!({ "query": "ExternalAgentAdded" }),
    );
    let syms_arr = ws_syms.as_array().unwrap();
    assert!(
        syms_arr.iter().any(|s| s["name"] == "ExternalAgentAdded"),
        "LSP must automatically reload externally published world.ridx: {ws_syms}"
    );

    let _ = send_req(&client_conn, 6, "shutdown", Value::Null);
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "exit".to_owned(),
            Value::Null,
        )))
        .unwrap();
    srv_handle.join().expect("p2 server clean exit");
}

fn assert_doc_symbol_containment_recursive(sym: &Value) {
    let name = sym["name"].as_str().unwrap_or("");
    assert!(
        !name.is_empty(),
        "DocumentSymbol name must be non-empty: {sym}"
    );
    let pos = |p: &Value| {
        (
            p["line"].as_u64().expect("line") as u32,
            p["character"].as_u64().expect("character") as u32,
        )
    };
    let rs = pos(&sym["range"]["start"]);
    let re = pos(&sym["range"]["end"]);
    let ss = pos(&sym["selectionRange"]["start"]);
    let se = pos(&sym["selectionRange"]["end"]);
    assert!(
        rs <= ss && ss <= se && se <= re,
        "LSP 3.17 containment violated for `{name}`: range={rs:?}..{re:?}, selectionRange={ss:?}..{se:?}"
    );
    if let Some(children) = sym.get("children").and_then(Value::as_array) {
        for child in children {
            assert_doc_symbol_containment_recursive(child);
        }
    }
}

#[test]
fn document_symbol_utf16_ranges_and_strict_containment_e2e() {
    let tmp = TempDir::new("doc-sym-utf16");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();

    fs::write(
        ws.join("Cargo.toml"),
        r#"[package]
name = "outline_utf16_demo"
version = "0.1.0"
edition = "2024"
"#,
    )
    .unwrap();

    let helper_src = "pub fn assist() -> usize { 1 }\n";
    let lib_src = concat!(
        "pub mod helper;\n",
        "pub type Count = usize;\n",
        "pub struct User {\n",
        "    pub name: String,\n",
        "    pub count: Count,\n",
        "}\n",
        "pub enum Status {\n",
        "    Ready,\n",
        "    Busy(u32),\n",
        "}\n",
        "impl User {\n",
        "    pub fn new(name: String) -> Self {\n",
        "        Self { name, count: 0 }\n",
        "    }\n",
        "}\n",
        "pub fn 计算() -> usize { 42 }\n",
        "/* 🦀 */ pub fn 计数() -> usize { 7 }\n",
    );

    let helper_path = ws.join("src/helper.rs");
    let lib_path = ws.join("src/lib.rs");
    fs::write(&helper_path, helper_src).unwrap();
    fs::write(&lib_path, lib_src).unwrap();

    let root_uri = Url::from_file_path(&ws).unwrap().to_string();
    let lib_uri = Url::from_file_path(&lib_path).unwrap().to_string();

    let (server_conn, client_conn) = Connection::memory();
    let cfg = LspConfig {
        manifest_path: Some(ws.join("Cargo.toml")),
        world_path: Some(tmp.0.join("world.ridx")),
        shards_dir: Some(tmp.0.join("shards")),
        include_std: false,
        diagnostics: false,
        threads: 2,
        isolate_indexer: false,
        ..LspConfig::default()
    };

    let srv_handle = std::thread::spawn(move || {
        run_with_connection(&server_conn, cfg).expect("lsp server run");
    });

    let _ = send_req(
        &client_conn,
        1,
        "initialize",
        json!({ "rootUri": root_uri, "capabilities": {} }),
    );
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();
    wait_index_done(&client_conn);

    let check_outline = |syms: &[Value], label: &str| {
        assert!(
            syms.len() >= 7,
            "{label}: expected >= 7 symbols, got {syms:?}"
        );
        for s in syms {
            assert_doc_symbol_containment_recursive(s);
        }

        // Single-line `pub mod helper;`
        let mod_sym = syms
            .iter()
            .find(|s| s["name"] == "helper")
            .expect("missing mod helper");
        assert_eq!(
            mod_sym["range"],
            json!({"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 15}}),
            "{label}"
        );
        assert_eq!(
            mod_sym["selectionRange"],
            json!({"start": {"line": 0, "character": 8}, "end": {"line": 0, "character": 14}}),
            "{label}"
        );

        // Struct `User` + single-line fields `name`, `count`
        let user_sym = syms
            .iter()
            .find(|s| s["name"] == "User" && s["kind"] == 23)
            .expect("missing struct User");
        assert_eq!(
            user_sym["selectionRange"],
            json!({"start": {"line": 2, "character": 11}, "end": {"line": 2, "character": 15}}),
            "{label}"
        );
        let fields = user_sym["children"].as_array().expect("User fields");
        let name_field = fields
            .iter()
            .find(|f| f["name"] == "name")
            .expect("field name");
        assert_eq!(
            name_field["selectionRange"],
            json!({"start": {"line": 3, "character": 8}, "end": {"line": 3, "character": 12}}),
            "{label}"
        );
        let count_field = fields
            .iter()
            .find(|f| f["name"] == "count")
            .expect("field count");
        assert_eq!(
            count_field["selectionRange"],
            json!({"start": {"line": 4, "character": 8}, "end": {"line": 4, "character": 13}}),
            "{label}"
        );

        // `impl User` + method `new`
        let impl_sym = syms
            .iter()
            .find(|s| s["kind"] == 5)
            .expect("missing impl User");
        let methods = impl_sym["children"].as_array().expect("impl methods");
        let new_fn = methods.iter().find(|m| m["name"] == "new").expect("fn new");
        assert_eq!(
            new_fn["selectionRange"],
            json!({"start": {"line": 11, "character": 11}, "end": {"line": 11, "character": 14}}),
            "{label}"
        );

        // Unicode single-line `pub fn 计算() -> usize { 42 }` (UTF-16 col 7..9)
        let calc_fn = syms.iter().find(|s| s["name"] == "计算").expect("fn 计算");
        assert_eq!(
            calc_fn["selectionRange"],
            json!({"start": {"line": 15, "character": 7}, "end": {"line": 15, "character": 9}}),
            "{label}"
        );

        // Non-BMP prefix `/* 🦀 */ pub fn 计数() -> usize { 7 }` (`/* 🦀 */ ` = 9 UTF-16 units)
        let count_fn = syms.iter().find(|s| s["name"] == "计数").expect("fn 计数");
        assert_eq!(
            count_fn["range"]["start"],
            json!({"line": 16, "character": 9}),
            "{label}"
        );
        assert_eq!(
            count_fn["selectionRange"],
            json!({"start": {"line": 16, "character": 16}, "end": {"line": 16, "character": 18}}),
            "{label}"
        );
    };

    // 1. Indexed (closed file) path via `engine.outline_file`
    let indexed_syms = send_req(
        &client_conn,
        2,
        "textDocument/documentSymbol",
        json!({ "textDocument": { "uri": lib_uri } }),
    );
    check_outline(indexed_syms.as_array().unwrap(), "indexed outline_file");

    // 2. Open buffer path via `didOpen` -> `rsym_resolve::outline_source`
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({
                "textDocument": { "uri": lib_uri, "languageId": "rust", "version": 1, "text": lib_src }
            }),
        )))
        .unwrap();
    let open_syms = send_req(
        &client_conn,
        3,
        "textDocument/documentSymbol",
        json!({ "textDocument": { "uri": lib_uri } }),
    );
    check_outline(open_syms.as_array().unwrap(), "open_texts outline_source");

    // 3. Brand-new unindexed `.rs` file written on disk (not in `world.ridx`, not opened)
    let unindexed_path = ws.join("src/brand_new.rs");
    fs::write(&unindexed_path, "pub fn freshly_created() -> u32 { 9 }\n").unwrap();
    let unindexed_uri = Url::from_file_path(&unindexed_path).unwrap().to_string();
    let unindexed_syms = send_req(
        &client_conn,
        4,
        "textDocument/documentSymbol",
        json!({ "textDocument": { "uri": unindexed_uri } }),
    );
    let unindexed_arr = unindexed_syms.as_array().unwrap();
    assert_eq!(unindexed_arr.len(), 1);
    assert_eq!(unindexed_arr[0]["name"], json!("freshly_created"));
    assert_doc_symbol_containment_recursive(&unindexed_arr[0]);

    let _ = send_req(&client_conn, 5, "shutdown", Value::Null);
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "exit".to_owned(),
            Value::Null,
        )))
        .unwrap();
    srv_handle.join().expect("server clean exit");
}

#[test]
fn cold_start_document_symbol_before_index_completes_e2e() {
    let tmp = TempDir::new("cold-doc-sym");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();

    fs::write(
        ws.join("Cargo.toml"),
        r#"[package]
name = "cold_outline_demo"
version = "0.1.0"
edition = "2024"
"#,
    )
    .unwrap();

    let helper_src = "pub fn helper_fn() -> u32 { 1 }\n";
    let main_src = concat!(
        "mod helper;\n",
        "pub struct User {\n",
        "    pub name: String,\n",
        "}\n",
        "impl User {\n",
        "    pub fn new(name: String) -> Self {\n",
        "        Self { name }\n",
        "    }\n",
        "}\n",
        "fn main() {\n",
        "    let _ = User::new(String::new());\n",
        "    let _ = helper::helper_fn();\n",
        "}\n",
    );

    let helper_path = ws.join("src/helper.rs");
    let main_path = ws.join("src/main.rs");
    fs::write(&helper_path, helper_src).unwrap();
    fs::write(&main_path, main_src).unwrap();

    // Ensure NO pre-existing `.rsym/world.ridx` exists!
    let world_path = ws.join(".rsym/world.ridx");
    assert!(!world_path.exists());

    let root_uri = Url::from_file_path(&ws).unwrap().to_string();
    let main_uri = Url::from_file_path(&main_path).unwrap().to_string();
    let helper_uri = Url::from_file_path(&helper_path).unwrap().to_string();

    let (server_conn, client_conn) = Connection::memory();
    let cfg = LspConfig {
        manifest_path: Some(ws.join("Cargo.toml")),
        world_path: Some(world_path),
        shards_dir: Some(tmp.0.join("shards")),
        include_std: false,
        diagnostics: false,
        threads: 2,
        isolate_indexer: false,
        ..LspConfig::default()
    };

    let srv_handle = std::thread::spawn(move || {
        run_with_connection(&server_conn, cfg).expect("lsp server run");
    });

    let _ = send_req(
        &client_conn,
        1,
        "initialize",
        json!({ "rootUri": root_uri, "capabilities": {} }),
    );
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();

    // Do NOT wait for background indexing: immediately open `src/main.rs` and request `documentSymbol`!
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({
                "textDocument": { "uri": main_uri, "languageId": "rust", "version": 1, "text": main_src }
            }),
        )))
        .unwrap();

    let main_syms = send_req(
        &client_conn,
        2,
        "textDocument/documentSymbol",
        json!({ "textDocument": { "uri": main_uri } }),
    );
    let arr = main_syms
        .as_array()
        .expect("cold start documentSymbol array");
    let top_names: Vec<&str> = arr.iter().filter_map(|s| s["name"].as_str()).collect();
    assert!(
        top_names.contains(&"helper") && top_names.contains(&"User") && top_names.contains(&"main"),
        "cold-start documentSymbol must immediately return full outline, got {top_names:?}"
    );
    let impl_sym = arr
        .iter()
        .find(|s| s["kind"] == 5)
        .expect("missing impl User");
    let impl_methods: Vec<&str> = impl_sym["children"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|m| m["name"].as_str())
        .collect();
    assert!(
        impl_methods.contains(&"new"),
        "cold-start impl outline missing `new`: {impl_methods:?}"
    );
    for s in arr {
        assert_doc_symbol_containment_recursive(s);
    }

    // Also verify cold-start closed-file `documentSymbol` (disk fallback) immediately succeeds!
    let helper_syms = send_req(
        &client_conn,
        3,
        "textDocument/documentSymbol",
        json!({ "textDocument": { "uri": helper_uri } }),
    );
    let helper_arr = helper_syms.as_array().unwrap();
    assert_eq!(helper_arr.len(), 1);
    assert_eq!(helper_arr[0]["name"], json!("helper_fn"));
    assert_doc_symbol_containment_recursive(&helper_arr[0]);

    let _ = send_req(&client_conn, 4, "shutdown", Value::Null);
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "exit".to_owned(),
            Value::Null,
        )))
        .unwrap();
    srv_handle.join().expect("cold-start server clean exit");
}

#[test]
fn signature_help_method_assoc_refuses_fallback() {
    let tmp = TempDir::new("lsp-sighelp");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"w4a_sighelp\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    let lib_src = concat!(
        "pub struct Svc;\n",
        "impl Svc {\n",
        "    /// Run an operation.\n",
        "    pub fn run(&self, id: u32, addr: u64) -> bool { id > 0 && addr > 0 }\n",
        "    pub fn create(name: &str, flag: bool) -> Self { let _ = (name, flag); Self }\n",
        "}\n",
        "pub fn demo(s: &Svc) {\n",
        "    let _ = s.run(1, 0x2000);\n",
        "    let _ = Svc::create(\"a\", true);\n",
        "}\n",
    );
    let lib_path = ws.join("src/lib.rs");
    fs::write(&lib_path, lib_src).unwrap();

    let world_path = tmp.0.join("rsym").join("world.ridx");
    let shards_dir = tmp.0.join("shards");
    rsym_index::index_workspace(&rsym_index::IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: shards_dir.clone(),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();

    let (client_conn, server_conn) = Connection::memory();
    let cfg = LspConfig {
        manifest_path: Some(ws.join("Cargo.toml")),
        world_path: Some(world_path),
        shards_dir: Some(shards_dir),
        include_std: false,
        diagnostics: false,
        threads: 2,
        isolate_indexer: false,
        ..LspConfig::default()
    };
    let srv_handle = std::thread::spawn(move || {
        rsym_lsp::run_with_connection(&server_conn, cfg).expect("run_with_connection");
    });

    let root_uri = Url::from_file_path(&ws).unwrap().to_string();
    let lib_uri = Url::from_file_path(&lib_path).unwrap().to_string();
    let init_res = send_req(
        &client_conn,
        1,
        "initialize",
        json!({ "rootUri": root_uri, "capabilities": {} }),
    );
    assert!(
        init_res["capabilities"]["signatureHelpProvider"].is_object(),
        "signatureHelpProvider must be advertised: {init_res}"
    );
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({ "textDocument": { "uri": lib_uri, "languageId": "rust", "version": 1, "text": lib_src } }),
        )))
        .unwrap();

    // Line 7: `    let _ = s.run(1, 0x2000);` -> col 21 is `0x2000` (activeParameter = 1).
    let res1 = send_req(
        &client_conn,
        2,
        "textDocument/signatureHelp",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 7, "character": 21 } }),
    );
    assert_eq!(res1["activeParameter"], json!(1), "res1={res1}");
    let label1 = res1["signatures"][0]["label"].as_str().unwrap_or("");
    assert!(label1.contains("run"), "label1={label1}");
    let params1 = res1["signatures"][0]["parameters"].as_array().unwrap();
    assert_eq!(params1.len(), 2, "params1={params1:?}");

    // Line 8: `    let _ = Svc::create("a", true);` -> col 29 is `true` (activeParameter = 1).
    let res2 = send_req(
        &client_conn,
        3,
        "textDocument/signatureHelp",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 8, "character": 29 } }),
    );
    assert_eq!(res2["activeParameter"], json!(1), "res2={res2}");
    let label2 = res2["signatures"][0]["label"].as_str().unwrap_or("");
    assert!(label2.contains("create"), "label2={label2}");

    let _ = send_req(&client_conn, 4, "shutdown", Value::Null);
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "exit".to_owned(),
            Value::Null,
        )))
        .unwrap();
    srv_handle.join().expect("server clean exit");
}

#[test]
fn optional_parameter_name_inlay_hints() {
    let tmp = TempDir::new("lsp-param-hints");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"w4b_param_hints\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    let lib_src = concat!(
        "pub struct Svc { pub id: u32 }\n",
        "impl Svc {\n",
        "    pub fn configure(&self, id: u32, boot_addr: u64) -> bool { id > 0 && boot_addr > 0 }\n",
        "    pub fn boot(&self) { let _ok = self.configure(self.id, 0x1000); }\n",
        "}\n",
    );
    let lib_path = ws.join("src/lib.rs");
    fs::write(&lib_path, lib_src).unwrap();

    let world_path = tmp.0.join("rsym").join("world.ridx");
    let shards_dir = tmp.0.join("shards");
    rsym_index::index_workspace(&rsym_index::IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: shards_dir.clone(),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();

    let (client_conn, server_conn) = Connection::memory();
    let cfg = LspConfig {
        manifest_path: Some(ws.join("Cargo.toml")),
        world_path: Some(world_path),
        shards_dir: Some(shards_dir),
        include_std: false,
        diagnostics: false,
        threads: 2,
        isolate_indexer: false,
        ..LspConfig::default()
    };
    let srv_handle = std::thread::spawn(move || {
        rsym_lsp::run_with_connection(&server_conn, cfg).expect("run_with_connection");
    });

    let root_uri = Url::from_file_path(&ws).unwrap().to_string();
    let lib_uri = Url::from_file_path(&lib_path).unwrap().to_string();
    let _ = send_req(
        &client_conn,
        1,
        "initialize",
        json!({
            "rootUri": root_uri,
            "capabilities": {},
            "initializationOptions": { "inlayHints": { "parameterNames": true } }
        }),
    );
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({ "textDocument": { "uri": lib_uri, "languageId": "rust", "version": 1, "text": lib_src } }),
        )))
        .unwrap();

    let res = send_req(
        &client_conn,
        2,
        "textDocument/inlayHint",
        json!({
            "textDocument": { "uri": lib_uri },
            "range": { "start": { "line": 0, "character": 0 }, "end": { "line": 5, "character": 0 } }
        }),
    );
    let arr = res.as_array().expect("inlayHint array");
    let param_hints: Vec<&Value> = arr.iter().filter(|h| h["kind"] == json!(2)).collect();
    assert!(
        param_hints
            .iter()
            .any(|h| h["label"].as_str().unwrap_or("").contains("boot_addr")),
        "expected boot_addr parameter hint (kind=2), got: {arr:?}"
    );

    let _ = send_req(&client_conn, 3, "shutdown", Value::Null);
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "exit".to_owned(),
            Value::Null,
        )))
        .unwrap();
    srv_handle.join().expect("server clean exit");
}

#[test]
fn completion_dot_prefix_and_resolve() {
    let tmp = TempDir::new("lsp-completion");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"w4c_completion\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    let lib_src = concat!(
        "pub trait Vcpu {\n",
        "    /// Configure the vcpu.\n",
        "    fn configure(&self, id: u32) -> bool;\n",
        "    fn id(&self) -> u32;\n",
        "}\n",
        "/// Disk configuration.\n",
        "pub struct DiskConfig { pub path: String }\n",
        "pub fn demo(v: &dyn Vcpu) {\n",
        "    let _ = v.configure(1);\n",
        "    let _ = DiskConfig { path: String::new() };\n",
        "}\n",
    );
    let lib_path = ws.join("src/lib.rs");
    fs::write(&lib_path, lib_src).unwrap();

    let world_path = tmp.0.join("rsym").join("world.ridx");
    let shards_dir = tmp.0.join("shards");
    rsym_index::index_workspace(&rsym_index::IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: shards_dir.clone(),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();

    let (client_conn, server_conn) = Connection::memory();
    let cfg = LspConfig {
        manifest_path: Some(ws.join("Cargo.toml")),
        world_path: Some(world_path),
        shards_dir: Some(shards_dir),
        include_std: false,
        diagnostics: false,
        threads: 2,
        isolate_indexer: false,
        ..LspConfig::default()
    };
    let srv_handle = std::thread::spawn(move || {
        rsym_lsp::run_with_connection(&server_conn, cfg).expect("run_with_connection");
    });

    let root_uri = Url::from_file_path(&ws).unwrap().to_string();
    let lib_uri = Url::from_file_path(&lib_path).unwrap().to_string();
    let init_res = send_req(
        &client_conn,
        1,
        "initialize",
        json!({ "rootUri": root_uri, "capabilities": {} }),
    );
    assert_eq!(
        init_res["capabilities"]["completionProvider"]["resolveProvider"],
        json!(true),
        "completionProvider must advertise resolveProvider: {init_res}"
    );
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({ "textDocument": { "uri": lib_uri, "languageId": "rust", "version": 1, "text": lib_src } }),
        )))
        .unwrap();

    // 1. Dot-member completion at `    let _ = v.|configure(1);` (line 8, col 14).
    let dot_res = send_req(
        &client_conn,
        2,
        "textDocument/completion",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 8, "character": 14 } }),
    );
    let dot_items = dot_res["items"].as_array().expect("dot items array");
    let dot_labels: Vec<&str> = dot_items
        .iter()
        .filter_map(|i| i["label"].as_str())
        .collect();
    assert!(
        dot_labels.contains(&"configure") && dot_labels.contains(&"id"),
        "expected configure & id, got: {dot_labels:?}"
    );

    // 2. Prefix completion at `    let _ = DiskC|onfig` (line 9, col 17) + `completionItem/resolve`.
    let pfx_res = send_req(
        &client_conn,
        3,
        "textDocument/completion",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 9, "character": 17 } }),
    );
    let pfx_items = pfx_res["items"].as_array().expect("prefix items array");
    let disk_item = pfx_items
        .iter()
        .find(|i| i["label"] == json!("DiskConfig"))
        .expect("DiskConfig item")
        .clone();
    let resolved = send_req(&client_conn, 4, "completionItem/resolve", disk_item);
    assert!(
        resolved["detail"]
            .as_str()
            .unwrap_or("")
            .contains("DiskConfig"),
        "resolved={resolved}"
    );
    assert!(
        resolved["documentation"]["value"]
            .as_str()
            .unwrap_or("")
            .contains("Disk configuration"),
        "resolved={resolved}"
    );

    let _ = send_req(&client_conn, 5, "shutdown", Value::Null);
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "exit".to_owned(),
            Value::Null,
        )))
        .unwrap();
    srv_handle.join().expect("server clean exit");
}

#[test]
fn local_rename_and_non_local_refusal() {
    let tmp = TempDir::new("lsp-local-rename");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"w4d_local_rename\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    let lib_src = concat!(
        "pub struct DiskConfig { pub path: String }\n",
        "pub fn local_rename_probe(base_count: u32) -> u32 {\n",
        "    let local_val = base_count + 1;\n",
        "    let doubled = local_val * 2;\n",
        "    doubled + local_val\n",
        "}\n",
    );
    let lib_path = ws.join("src/lib.rs");
    fs::write(&lib_path, lib_src).unwrap();

    let world_path = tmp.0.join("rsym").join("world.ridx");
    let shards_dir = tmp.0.join("shards");
    rsym_index::index_workspace(&rsym_index::IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: shards_dir.clone(),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();

    let (client_conn, server_conn) = Connection::memory();
    let cfg = LspConfig {
        manifest_path: Some(ws.join("Cargo.toml")),
        world_path: Some(world_path),
        shards_dir: Some(shards_dir),
        include_std: false,
        diagnostics: false,
        threads: 2,
        isolate_indexer: false,
        ..LspConfig::default()
    };
    let srv_handle = std::thread::spawn(move || {
        rsym_lsp::run_with_connection(&server_conn, cfg).expect("run_with_connection");
    });

    let root_uri = Url::from_file_path(&ws).unwrap().to_string();
    let lib_uri = Url::from_file_path(&lib_path).unwrap().to_string();
    let init_res = send_req(
        &client_conn,
        1,
        "initialize",
        json!({ "rootUri": root_uri, "capabilities": {} }),
    );
    assert_eq!(
        init_res["capabilities"]["renameProvider"]["prepareProvider"],
        json!(true),
        "renameProvider.prepareProvider must be advertised: {init_res}"
    );
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({ "textDocument": { "uri": lib_uri, "languageId": "rust", "version": 1, "text": lib_src } }),
        )))
        .unwrap();

    // 1. `prepareRename` on `let |local_val` (line 2, col 8).
    let prep = send_req(
        &client_conn,
        2,
        "textDocument/prepareRename",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 2, "character": 8 } }),
    );
    assert_eq!(prep["placeholder"], json!("local_val"), "prep={prep}");

    // 2. `rename` to `"renamed_val"` -> exact 3 edits!
    let ren = send_req(
        &client_conn,
        3,
        "textDocument/rename",
        json!({
            "textDocument": { "uri": lib_uri },
            "position": { "line": 2, "character": 8 },
            "newName": "renamed_val"
        }),
    );
    let edits = ren["changes"][&lib_uri].as_array().expect("edits array");
    assert_eq!(edits.len(), 3, "expected 3 edits, got: {edits:?}");
    assert!(edits.iter().all(|e| e["newText"] == json!("renamed_val")));

    // 3. `prepareRename` on workspace `pub struct |DiskConfig` (line 0, col 11) succeeds with placeholder!
    let ws_struct = send_req(
        &client_conn,
        4,
        "textDocument/prepareRename",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 0, "character": 11 } }),
    );
    assert_eq!(
        ws_struct["placeholder"],
        json!("DiskConfig"),
        "workspace struct must prepare cleanly for cross-file rename: {ws_struct}"
    );

    // 4. `prepareRename` on non-workspace builtin `pub path: |String` (line 0, col 35) -> JSON null!
    let ext_type = send_req(
        &client_conn,
        5,
        "textDocument/prepareRename",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 0, "character": 35 } }),
    );
    assert!(
        ext_type.is_null(),
        "external/builtin type must be cleanly refused with null: {ext_type}"
    );

    let _ = send_req(&client_conn, 6, "shutdown", Value::Null);
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "exit".to_owned(),
            Value::Null,
        )))
        .unwrap();
    srv_handle.join().expect("server clean exit");
}

#[test]
fn lsp_stale_completion_resolve_and_call_hierarchy_protected_across_overlay_edits() {
    let tmp = TempDir::new("stale-handles");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"stale_demo\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    let base_src = "/// First symbol\npub struct NavOriginal;\n\npub fn caller_a() {\n    helper_a();\n}\npub fn helper_a() {}\npub fn caller_b() {\n    helper_b();\n}\npub fn helper_b() {}\n\npub fn probe() {\n    let _ = NavOriginal;\n}\n";
    let lib_path = ws.join("src/lib.rs");
    fs::write(&lib_path, base_src).unwrap();

    let world_path = tmp.0.join("world.ridx");
    let shards_dir = tmp.0.join("shards");
    rsym_index::index_workspace(&rsym_index::IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: shards_dir.clone(),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();

    let (client_conn, server_conn) = Connection::memory();
    let cfg = LspConfig {
        manifest_path: Some(ws.join("Cargo.toml")),
        world_path: Some(world_path),
        shards_dir: Some(shards_dir),
        include_std: false,
        diagnostics: false,
        threads: 2,
        isolate_indexer: false,
        ..LspConfig::default()
    };
    let srv_handle = std::thread::spawn(move || {
        rsym_lsp::run_with_connection(&server_conn, cfg).expect("run_with_connection");
    });

    let root_uri = Url::from_file_path(&ws).unwrap().to_string();
    let lib_uri = Url::from_file_path(&lib_path).unwrap().to_string();
    let _ = send_req(
        &client_conn,
        1,
        "initialize",
        json!({ "rootUri": root_uri, "capabilities": {} }),
    );
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();

    // Open dirty buffer so OverlayDef indices are active.
    let dirty_v1 = format!(
        "{}\n",
        base_src.replace("let _ = NavOriginal;", "let _ = NavOrig;")
    );
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({ "textDocument": { "uri": lib_uri, "languageId": "rust", "version": 1, "text": dirty_v1 } }),
        )))
        .unwrap();

    // 1. Fresh completion + resolve on `NavOriginal`
    let comp_line = dirty_v1
        .lines()
        .position(|l| l.contains("let _ = NavOrig;"))
        .unwrap() as u32;
    let comp = send_req(
        &client_conn,
        2,
        "textDocument/completion",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": comp_line, "character": 19 } }),
    );
    let orig_item = comp["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["label"] == json!("NavOriginal"))
        .expect("NavOriginal completion item")
        .clone();
    let fresh_res = send_req(&client_conn, 3, "completionItem/resolve", orig_item.clone());
    assert!(
        fresh_res["detail"]
            .as_str()
            .unwrap_or("")
            .contains("NavOriginal")
            && fresh_res
                .pointer("/documentation/value")
                .and_then(Value::as_str)
                .unwrap_or("")
                .contains("First symbol"),
        "fresh resolve failed: {fresh_res}"
    );

    // 2. Prepend `NavInserted` above `NavOriginal` -> shifts OverlayDef index 0!
    let dirty_v2 = format!("/// Second symbol\npub struct NavInserted;\n{dirty_v1}");
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didChange".to_owned(),
            json!({
                "textDocument": { "uri": lib_uri, "version": 2 },
                "contentChanges": [{ "text": dirty_v2 }]
            }),
        )))
        .unwrap();
    let stale_res = send_req(&client_conn, 4, "completionItem/resolve", orig_item);
    assert!(
        !stale_res["detail"]
            .as_str()
            .unwrap_or("")
            .contains("NavInserted")
            && !stale_res
                .pointer("/documentation/value")
                .and_then(Value::as_str)
                .unwrap_or("")
                .contains("Second symbol"),
        "stale completionItem/resolve leaked NavInserted: {stale_res}"
    );

    // 3. Stale `callHierarchy/outgoingCalls` after prepending a function above `caller_a`!
    let ca_line = dirty_v2
        .lines()
        .position(|l| l.contains("pub fn caller_a()"))
        .unwrap() as u32;
    let prep = send_req(
        &client_conn,
        5,
        "textDocument/prepareCallHierarchy",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": ca_line, "character": 7 } }),
    );
    let old_ch = prep.as_array().unwrap()[0].clone();
    let dirty_v3 = dirty_v2.replace(
        "pub fn caller_a()",
        "pub fn inserted_fn() {\n    helper_b();\n}\npub fn caller_a()",
    );
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didChange".to_owned(),
            json!({
                "textDocument": { "uri": lib_uri, "version": 3 },
                "contentChanges": [{ "text": dirty_v3 }]
            }),
        )))
        .unwrap();
    let out_calls = send_req(
        &client_conn,
        6,
        "callHierarchy/outgoingCalls",
        json!({ "item": old_ch }),
    );
    assert_eq!(
        out_calls.as_array().unwrap().len(),
        0,
        "stale callHierarchy/outgoingCalls must not resolve shifted inserted_fn: {out_calls}"
    );

    let _ = send_req(&client_conn, 7, "shutdown", Value::Null);
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "exit".to_owned(),
            Value::Null,
        )))
        .unwrap();
    srv_handle.join().expect("server clean exit");
}

#[test]
fn lsp_outline_cold_clean_dirty_consistency_for_active_and_all_modes() {
    let tmp = TempDir::new("outline-cfg-modes");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"outline_cfg\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    let src = "pub fn main() {}\n\npub fn sample() {}\n\n#[cfg(target_arch = \"aarch64\")]\npub fn arm_only() {}\n\n#[cfg(target_arch = \"x86_64\")]\npub fn x86_only() {}\n";
    let lib_path = ws.join("src/lib.rs");
    fs::write(&lib_path, src).unwrap();

    let world_path = tmp.0.join("world.ridx");
    let shards_dir = tmp.0.join("shards");
    rsym_index::index_workspace(&rsym_index::IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: shards_dir.clone(),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();

    let expected_active: Vec<&str> = if cfg!(target_arch = "aarch64") {
        vec!["main", "sample", "arm_only"]
    } else {
        vec!["main", "sample", "x86_only"]
    };
    let expected_all = vec!["main", "sample", "arm_only", "x86_only"];

    for (mode, expected) in [("active", expected_active), ("all", expected_all)] {
        let root_uri = Url::from_file_path(&ws).unwrap().to_string();
        let lib_uri = Url::from_file_path(&lib_path).unwrap().to_string();
        let init_opts = json!({ "outline": { "mode": mode } });

        // 1. Cold (no world.ridx -> engine == None)
        let (cold_c, cold_s) = Connection::memory();
        let cold_cfg = LspConfig {
            manifest_path: Some(tmp.0.join("missing/Cargo.toml")),
            world_path: Some(tmp.0.join("missing/world.ridx")),
            shards_dir: Some(shards_dir.clone()),
            include_std: false,
            diagnostics: false,
            threads: 2,
            isolate_indexer: false,
            ..LspConfig::default()
        };
        let cold_h = std::thread::spawn(move || {
            rsym_lsp::run_with_connection(&cold_s, cold_cfg).expect("cold lsp");
        });
        let _ = send_req(
            &cold_c,
            1,
            "initialize",
            json!({ "rootUri": root_uri, "capabilities": {}, "initializationOptions": init_opts }),
        );
        cold_c
            .sender
            .send(Message::Notification(Notification::new(
                "initialized".to_owned(),
                json!({}),
            )))
            .unwrap();
        let cold_syms = send_req(
            &cold_c,
            2,
            "textDocument/documentSymbol",
            json!({ "textDocument": { "uri": lib_uri } }),
        );
        let _ = send_req(&cold_c, 3, "shutdown", Value::Null);
        cold_c
            .sender
            .send(Message::Notification(Notification::new(
                "exit".to_owned(),
                Value::Null,
            )))
            .unwrap();
        cold_h.join().unwrap();

        // 2. Clean indexed + 3. Dirty overlay
        let (idx_c, idx_s) = Connection::memory();
        let idx_cfg = LspConfig {
            manifest_path: Some(ws.join("Cargo.toml")),
            world_path: Some(world_path.clone()),
            shards_dir: Some(shards_dir.clone()),
            include_std: false,
            diagnostics: false,
            threads: 2,
            isolate_indexer: false,
            ..LspConfig::default()
        };
        let idx_h = std::thread::spawn(move || {
            rsym_lsp::run_with_connection(&idx_s, idx_cfg).expect("indexed lsp");
        });
        let _ = send_req(
            &idx_c,
            1,
            "initialize",
            json!({ "rootUri": root_uri, "capabilities": {}, "initializationOptions": init_opts }),
        );
        idx_c
            .sender
            .send(Message::Notification(Notification::new(
                "initialized".to_owned(),
                json!({}),
            )))
            .unwrap();
        let clean_syms = send_req(
            &idx_c,
            2,
            "textDocument/documentSymbol",
            json!({ "textDocument": { "uri": lib_uri } }),
        );
        idx_c
            .sender
            .send(Message::Notification(Notification::new(
                "textDocument/didOpen".to_owned(),
                json!({ "textDocument": { "uri": lib_uri, "languageId": "rust", "version": 1, "text": src } }),
            )))
            .unwrap();
        idx_c
            .sender
            .send(Message::Notification(Notification::new(
                "textDocument/didChange".to_owned(),
                json!({
                    "textDocument": { "uri": lib_uri, "version": 2 },
                    "contentChanges": [{ "text": format!("{src}\n// trailing edit\n") }]
                }),
            )))
            .unwrap();
        let dirty_syms = send_req(
            &idx_c,
            3,
            "textDocument/documentSymbol",
            json!({ "textDocument": { "uri": lib_uri } }),
        );
        let _ = send_req(&idx_c, 4, "shutdown", Value::Null);
        idx_c
            .sender
            .send(Message::Notification(Notification::new(
                "exit".to_owned(),
                Value::Null,
            )))
            .unwrap();
        idx_h.join().unwrap();

        let names_of = |v: &Value| -> Vec<String> {
            v.as_array()
                .unwrap()
                .iter()
                .map(|x| x["name"].as_str().unwrap().to_owned())
                .collect()
        };
        assert_eq!(names_of(&clean_syms), expected, "mode={mode} clean names");
        assert_eq!(cold_syms, clean_syms, "mode={mode} cold != clean");
        assert_eq!(clean_syms, dirty_syms, "mode={mode} clean != dirty");
    }
}

#[test]
fn unicode_refs_runnables_call_hierarchy_selection_and_clean_did_open_e2e() {
    let tmp = TempDir::new("unicode-zed-e2e");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"unicode_zed\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    let callee_src = "pub fn target() {}\n";
    let lib_src = concat!(
        "pub mod callee;\n",
        "pub fn 测量() {}\n",
        "pub fn run测量() {}\n",
        "pub fn r#type() {}\n",
        "pub fn caller() {\n",
        "    /* 😀汉字 */ 测量(); run测量(); r#type();\n",
        "    #[allow(unused)] callee::target();\n",
        "    #[cfg(all())] callee::target();\n",
        "    #[cfg(any())] { callee::target(); }\n",
        "}\n",
    );
    let lib_path = ws.join("src/lib.rs");
    let callee_path = ws.join("src/callee.rs");
    fs::write(&lib_path, lib_src).unwrap();
    fs::write(&callee_path, callee_src).unwrap();

    let world_path = tmp.0.join("world.ridx");
    let shards_dir = tmp.0.join("shards");
    rsym_index::index_workspace(&rsym_index::IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: shards_dir.clone(),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .expect("index unicode_zed");

    let (server_conn, client_conn) = Connection::memory();
    let cfg = LspConfig {
        manifest_path: Some(ws.join("Cargo.toml")),
        world_path: Some(world_path),
        shards_dir: Some(shards_dir),
        include_std: false,
        diagnostics: false,
        threads: 2,
        isolate_indexer: false,
        ..LspConfig::default()
    };
    let srv = std::thread::spawn(move || {
        rsym_lsp::run_with_connection(&server_conn, cfg).expect("lsp run");
    });

    let root_uri = Url::from_file_path(&ws).unwrap().to_string();
    let lib_uri = Url::from_file_path(&lib_path).unwrap().to_string();
    let callee_uri = Url::from_file_path(&callee_path).unwrap().to_string();
    let _ = send_req(
        &client_conn,
        1,
        "initialize",
        json!({ "rootUri": root_uri, "capabilities": {} }),
    );
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({ "textDocument": { "uri": lib_uri, "languageId": "rust", "version": 1, "text": lib_src } }),
        )))
        .unwrap();

    // 1. Zed `experimental/runnables` returns empty array cleanly without MethodNotFound error.
    let runnables = send_req(
        &client_conn,
        2,
        "experimental/runnables",
        json!({ "textDocument": { "uri": lib_uri }, "position": null }),
    );
    assert_eq!(
        runnables,
        json!([]),
        "experimental/runnables must return []"
    );

    // 2. Unicode/CJK `测量`, `run测量`, and raw `r#type` references + highlights must not panic and
    //    must span exact UTF-16 ranges (`测量` = 2, `run测量` = 5, `r#type` = 6).
    let refs_cjk = send_req(
        &client_conn,
        3,
        "textDocument/references",
        json!({
            "textDocument": { "uri": lib_uri },
            "position": { "line": 1, "character": 7 },
            "context": { "includeDeclaration": true }
        }),
    );
    let cjk_arr = refs_cjk.as_array().expect("refs array for 测量");
    assert_eq!(
        cjk_arr.len(),
        2,
        "expected decl + call for 测量: {refs_cjk}"
    );
    let call_hit = cjk_arr
        .iter()
        .find(|l| l["range"]["start"]["line"] == 5)
        .expect("call site on line 5");
    assert_eq!(
        call_hit["range"]["end"]["character"].as_u64().unwrap()
            - call_hit["range"]["start"]["character"].as_u64().unwrap(),
        2,
        "测量 UTF-16 width must be 2: {call_hit}"
    );

    let refs_mix = send_req(
        &client_conn,
        4,
        "textDocument/references",
        json!({
            "textDocument": { "uri": lib_uri },
            "position": { "line": 2, "character": 7 },
            "context": { "includeDeclaration": true }
        }),
    );
    let mix_arr = refs_mix.as_array().expect("refs array for run测量");
    let mix_call = mix_arr
        .iter()
        .find(|l| l["range"]["start"]["line"] == 5)
        .expect("run测量 call site");
    assert_eq!(
        mix_call["range"]["end"]["character"].as_u64().unwrap()
            - mix_call["range"]["start"]["character"].as_u64().unwrap(),
        5,
        "run测量 UTF-16 width must be 5: {mix_call}"
    );

    let hl_cjk = send_req(
        &client_conn,
        5,
        "textDocument/documentHighlight",
        json!({
            "textDocument": { "uri": lib_uri },
            "position": { "line": 1, "character": 7 }
        }),
    );
    assert_eq!(
        hl_cjk.as_array().unwrap().len(),
        2,
        "documentHighlight for 测量: {hl_cjk}"
    );

    // 3. Call hierarchy selectionRange lands on `target` (col 7..13), NOT `pub fn` (col 0..6),
    //    AND clean `didOpen` of callee.rs does NOT invalidate the existing CallHierarchyItem!
    let prep_target = send_req(
        &client_conn,
        6,
        "textDocument/prepareCallHierarchy",
        json!({
            "textDocument": { "uri": lib_uri },
            "position": { "line": 6, "character": 31 }
        }),
    );
    let target_item = prep_target.as_array().unwrap()[0].clone();
    assert_eq!(target_item["name"], "target");
    assert_eq!(
        target_item["selectionRange"]["start"]["character"], 7,
        "selectionRange must start at `target`, not `pub fn`: {target_item}"
    );
    assert_eq!(
        target_item["selectionRange"]["end"]["character"], 13,
        "selectionRange must end after `target`: {target_item}"
    );

    // Open unmodified callee.rs cleanly, then query incomingCalls using the previously prepared item.
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({ "textDocument": { "uri": callee_uri, "languageId": "rust", "version": 1, "text": callee_src } }),
        )))
        .unwrap();
    let incoming = send_req(
        &client_conn,
        7,
        "callHierarchy/incomingCalls",
        json!({ "item": target_item }),
    );
    let incoming_arr = incoming
        .as_array()
        .expect("incoming calls after clean didOpen");
    assert_eq!(
        incoming_arr.len(),
        1,
        "clean didOpen must NOT invalidate CallHierarchyItem: {incoming}"
    );

    // 4. Outgoing calls from `caller` must include attributed calls (`#[allow(unused)]` and `#[cfg(all())]`)
    //    and skip inactive `#[cfg(any())] { callee::target(); }` -> exactly 2 call sites for `target`!
    let prep_caller = send_req(
        &client_conn,
        8,
        "textDocument/prepareCallHierarchy",
        json!({
            "textDocument": { "uri": lib_uri },
            "position": { "line": 4, "character": 7 }
        }),
    );
    let caller_item = prep_caller.as_array().unwrap()[0].clone();
    let outgoing = send_req(
        &client_conn,
        9,
        "callHierarchy/outgoingCalls",
        json!({ "item": caller_item }),
    );
    let target_edge = outgoing
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["to"]["name"] == "target")
        .expect("outgoing call edge to target");
    assert_eq!(
        target_edge["fromRanges"].as_array().unwrap().len(),
        2,
        "expected 2 active call sites (allow + cfg(all)), skipping cfg(any): {target_edge}"
    );

    let _ = send_req(&client_conn, 10, "shutdown", Value::Null);
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "exit".to_owned(),
            Value::Null,
        )))
        .unwrap();
    srv.join().unwrap();
}

#[test]
fn completion_resolve_rejects_stale_source_doc_version_e2e() {
    let tmp = TempDir::new("comp-resolve-source-ver");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"switch_demo\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    let lib_path = ws.join("src/lib.rs");
    let other_path = ws.join("src/other.rs");
    let second_path = ws.join("src/second.rs");
    let probe_path = ws.join("src/probe.rs");
    fs::write(
        &lib_path,
        "pub mod other;\npub mod second;\npub mod probe;\n",
    )
    .unwrap();
    fs::write(&other_path, "/// First\npub struct NavOriginal;\n").unwrap();
    fs::write(&second_path, "/// Second\npub struct NavOriginal;\n").unwrap();
    let probe_v1 = "pub fn probe() { let _ = crate::other::NavOriginal; }\n";
    fs::write(&probe_path, probe_v1).unwrap();

    let world_path = tmp.0.join("world.ridx");
    let shards_dir = tmp.0.join("shards");
    rsym_index::index_workspace(&rsym_index::IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: shards_dir.clone(),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .expect("index switch_demo");

    let root_uri = Url::from_file_path(&ws).unwrap().to_string();
    let probe_uri = Url::from_file_path(&probe_path).unwrap().to_string();
    let (server_conn, client_conn) = Connection::memory();
    let cfg = LspConfig {
        manifest_path: Some(ws.join("Cargo.toml")),
        world_path: Some(world_path),
        shards_dir: Some(shards_dir),
        include_std: false,
        diagnostics: false,
        threads: 2,
        isolate_indexer: false,
        ..LspConfig::default()
    };
    let srv = std::thread::spawn(move || {
        run_with_connection(&server_conn, cfg).expect("lsp server run");
    });

    let _ = send_req(
        &client_conn,
        1,
        "initialize",
        json!({ "rootUri": root_uri, "capabilities": {} }),
    );
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();

    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({ "textDocument": { "uri": probe_uri, "languageId": "rust", "version": 1, "text": probe_v1 } }),
        )))
        .unwrap();

    let comp1 = send_req(
        &client_conn,
        2,
        "textDocument/completion",
        json!({ "textDocument": { "uri": probe_uri }, "position": { "line": 0, "character": 46 } }),
    );
    let old_item = comp1["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["label"] == "NavOriginal")
        .expect("old NavOriginal completion")
        .clone();
    let resolved_before = send_req(&client_conn, 3, "completionItem/resolve", old_item.clone());
    assert!(
        resolved_before["documentation"]["value"]
            .as_str()
            .unwrap_or("")
            .contains("First"),
        "expected First before edit: {resolved_before}"
    );

    // Edit probe.rs from `::other::` to `::second::` -> bumps calling-document docVersion!
    let probe_v2 = "pub fn probe() { let _ = crate::second::NavOriginal; }\n";
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didChange".to_owned(),
            json!({
                "textDocument": { "uri": probe_uri, "version": 2 },
                "contentChanges": [{ "text": probe_v2 }]
            }),
        )))
        .unwrap();

    let comp2 = send_req(
        &client_conn,
        4,
        "textDocument/completion",
        json!({ "textDocument": { "uri": probe_uri }, "position": { "line": 0, "character": 47 } }),
    );
    let fresh_item = comp2["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["label"] == "NavOriginal")
        .expect("fresh NavOriginal completion")
        .clone();
    let resolved_fresh = send_req(&client_conn, 5, "completionItem/resolve", fresh_item);
    assert!(
        resolved_fresh["documentation"]["value"]
            .as_str()
            .unwrap_or("")
            .contains("Second"),
        "expected Second on fresh item: {resolved_fresh}"
    );

    // Resolving the OLD item from version 1 MUST be rejected cleanly (no `documentation` attached!).
    let resolved_old = send_req(&client_conn, 6, "completionItem/resolve", old_item);
    assert!(
        resolved_old.get("documentation").is_none() || resolved_old["documentation"].is_null(),
        "stale completion item from previous source docVersion must not attach docs: {resolved_old}"
    );

    let _ = send_req(&client_conn, 7, "shutdown", Value::Null);
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "exit".to_owned(),
            Value::Null,
        )))
        .unwrap();
    srv.join().unwrap();
}

#[test]
fn multi_client_world_isolation_and_active_outline_cfg_parity_e2e() {
    let tmp = TempDir::new("world-outline");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        r#"[package]
name = "outline_parity_demo"
version = "0.1.0"
edition = "2021"

[features]
default = ["foo"]
foo = ["bar"]
bar = []
extra = []
"#,
    )
    .unwrap();
    let (host_os, other_os) = if cfg!(windows) {
        ("windows", "unix")
    } else {
        ("unix", "windows")
    };
    let lib_path = ws.join("src/lib.rs");
    let win_path = ws.join("src/windows_file.rs");
    let lib_src = format!(
        r#"pub fn baseline() {{}}
#[cfg(target_os = "macos")] pub fn mac() {{}}
#[cfg(target_os = "linux")] pub fn linux() {{}}
#[cfg(feature="foo")] pub fn foo() {{}}
#[cfg(feature="bar")] pub fn bar() {{}}
#[cfg(feature="extra")] pub fn extra() {{}}
#[cfg_attr({host_os}, cfg({other_os}))] pub fn excluded_attr() {{}}
#[cfg_attr({other_os}, cfg({other_os}))] pub fn included_attr() {{}}
pub mod excluded_inner {{ #![cfg({other_os})] pub fn excluded_child() {{}} }}
#[cfg({other_os})] pub mod windows_file;
"#
    );
    let win_src = "pub fn win_from_file() {}\n";
    fs::write(&lib_path, &lib_src).unwrap();
    fs::write(&win_path, win_src).unwrap();

    let world_path = ws.join(".rsym").join("world.ridx");
    let shards_dir = tmp.0.join("shards");
    rsym_index::index_workspace(&rsym_index::IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: shards_dir.clone(),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .expect("index host");

    let flatten = |val: &Value| -> Vec<String> {
        fn rec(arr: &[Value], out: &mut Vec<String>) {
            for x in arr {
                if let Some(n) = x["name"].as_str() {
                    out.push(n.to_owned());
                }
                if let Some(ch) = x.get("children").and_then(Value::as_array) {
                    rec(ch, out);
                }
            }
        }
        let mut out = Vec::new();
        if let Some(arr) = val.as_array() {
            rec(arr, &mut out);
        }
        out
    };

    let root_uri = Url::from_file_path(&ws).unwrap().to_string();
    let lib_uri = Url::from_file_path(&lib_path).unwrap().to_string();
    let win_uri = Url::from_file_path(&win_path).unwrap().to_string();

    // 1. Host LSP checks indexed + dirty active outline parity (cfg whitespace, inactive submodule, cfg_attr + inline inner cfg).
    let (server_conn, client_conn) = Connection::memory();
    let host_cfg = LspConfig {
        manifest_path: Some(ws.join("Cargo.toml")),
        world_path: Some(world_path.clone()),
        shards_dir: Some(shards_dir.clone()),
        include_std: false,
        diagnostics: false,
        threads: 2,
        isolate_indexer: false,
        ..LspConfig::default()
    };
    let host_srv = std::thread::spawn(move || {
        run_with_connection(&server_conn, host_cfg).expect("host lsp run");
    });
    let _ = send_req(
        &client_conn,
        1,
        "initialize",
        json!({ "rootUri": root_uri, "capabilities": {} }),
    );
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();

    let clean_lib = flatten(&send_req(
        &client_conn,
        2,
        "textDocument/documentSymbol",
        json!({ "textDocument": { "uri": lib_uri } }),
    ));
    assert!(clean_lib.contains(&"foo".to_owned()) && clean_lib.contains(&"bar".to_owned()));
    assert!(!clean_lib.contains(&"extra".to_owned()));
    assert!(
        !clean_lib.contains(&"excluded_attr".to_owned())
            && !clean_lib.contains(&"excluded_inner".to_owned())
            && !clean_lib.contains(&"excluded_child".to_owned()),
        "indexed active outline must hide cfg_attr(unix,cfg(windows)) and #![cfg(windows)] inline mod: {clean_lib:?}"
    );
    assert!(clean_lib.contains(&"included_attr".to_owned()));

    // Inserting whitespace into `feature="foo"` and adding `all(<host_os>, feature="bar")` MUST keep both active!
    let dirty_lib = format!(
        "{}\n#[cfg(all({host_os}, feature = \"bar\"))] pub fn dirty_all_bar() {{}}\n",
        lib_src.replace("feature=\"foo\"", "feature =\"foo\"")
    );
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({ "textDocument": { "uri": lib_uri, "languageId": "rust", "version": 1, "text": dirty_lib } }),
        )))
        .unwrap();
    let dirty_lib_syms = flatten(&send_req(
        &client_conn,
        3,
        "textDocument/documentSymbol",
        json!({ "textDocument": { "uri": lib_uri } }),
    ));
    assert!(
        dirty_lib_syms.contains(&"foo".to_owned())
            && dirty_lib_syms.contains(&"dirty_all_bar".to_owned()),
        "dirty active outline lost feature-gated items after whitespace edit: {dirty_lib_syms:?}"
    );

    // Editing `windows_file.rs` under inactive `#[cfg(windows)] pub mod windows_file;` MUST stay empty in active mode!
    let dirty_win = format!("{win_src}pub fn win_added() {{}}\n");
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({ "textDocument": { "uri": win_uri, "languageId": "rust", "version": 1, "text": dirty_win } }),
        )))
        .unwrap();
    let dirty_win_syms = flatten(&send_req(
        &client_conn,
        4,
        "textDocument/documentSymbol",
        json!({ "textDocument": { "uri": win_uri } }),
    ));
    assert!(
        dirty_win_syms.is_empty(),
        "dirty submodule under inactive #[cfg(windows)] mod must remain empty: {dirty_win_syms:?}"
    );

    // External CLI publishes a Linux/extra world AND removes plan.json -> host LSP MUST NOT adopt Linux world!
    rsym_index::index_workspace(&rsym_index::IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path,
        shards_dir,
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        cargo_cfg: rsym_index::CargoConfig {
            target: Some("x86_64-unknown-linux-gnu".to_owned()),
            features: vec!["extra".to_owned()],
            no_default_features: true,
            all_features: false,
        },
    })
    .expect("index linux external");
    let _ = fs::remove_file(ws.join(".rsym").join("plan.json"));
    let host_after_ext = flatten(&send_req(
        &client_conn,
        5,
        "textDocument/documentSymbol",
        json!({ "textDocument": { "uri": lib_uri } }),
    ));
    assert!(
        host_after_ext.contains(&"foo".to_owned()) && !host_after_ext.contains(&"extra".to_owned()),
        "host LSP must NOT adopt foreign Linux world after external CLI publish/plan deletion: {host_after_ext:?}"
    );

    let _ = send_req(&client_conn, 6, "shutdown", Value::Null);
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "exit".to_owned(),
            Value::Null,
        )))
        .unwrap();
    host_srv.join().unwrap();
}

#[test]
fn dot_method_completion_resolve_label_details_and_snippets() {
    let tmp = TempDir::new("lsp-comp-resolve");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"a1_demo\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    let lib_src = r#"/// A 2D point.
pub struct Point {
    /// Horizontal coordinate.
    pub x: i32,
}

impl Point {
    /// Scale by factor and bias.
    pub fn scale(&self, factor: i32, bias: i32) -> Point {
        Point { x: self.x * factor + bias }
    }

    /// Return zero-arg norm.
    pub fn norm(&self) -> i32 {
        self.x
    }
}

pub fn check(p: Point) -> Point {
    let _ = p.scale(2, 3);
    p
}
"#;
    let lib_path = ws.join("src/lib.rs");
    fs::write(&lib_path, lib_src).unwrap();
    let root_uri = Url::from_file_path(&ws).unwrap().to_string();
    let lib_uri = Url::from_file_path(&lib_path).unwrap().to_string();

    let (server_conn, client_conn) = Connection::memory();
    let cfg = LspConfig {
        manifest_path: Some(ws.join("Cargo.toml")),
        world_path: Some(tmp.0.join("world.ridx")),
        shards_dir: Some(tmp.0.join("shards")),
        include_std: false,
        diagnostics: false,
        threads: 2,
        isolate_indexer: false,
        ..LspConfig::default()
    };
    let srv = std::thread::spawn(move || {
        run_with_connection(&server_conn, cfg).expect("lsp server run");
    });

    let init_res = send_req(
        &client_conn,
        1,
        "initialize",
        json!({
            "rootUri": root_uri,
            "capabilities": {
                "textDocument": {
                    "completion": {
                        "completionItem": {
                            "snippetSupport": true,
                            "labelDetailsSupport": true
                        }
                    }
                }
            }
        }),
    );
    assert_eq!(
        init_res.pointer("/capabilities/completionProvider/completionItem/labelDetailsSupport"),
        Some(&json!(true))
    );
    assert_eq!(init_res.pointer("/serverInfo/name"), Some(&json!("rsym")));
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();
    wait_index_done(&client_conn);

    // 1. Existing call `p.|scale(2, 3)`: NO call snippet (already followed by `(`),
    //    HAS `labelDetails.description`, and `completionItem/resolve` returns full sig + doc!
    let comp_call = send_req(
        &client_conn,
        2,
        "textDocument/completion",
        json!({
            "textDocument": { "uri": lib_uri },
            "position": { "line": 19, "character": 14 }
        }),
    );
    let scale_existing = comp_call["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["label"] == "scale")
        .expect("scale dot completion")
        .clone();
    assert_eq!(scale_existing["kind"], json!(2), "Method kind");
    assert!(
        scale_existing.get("insertText").is_none(),
        "must not emit call snippet when already followed by `(`: {scale_existing}"
    );
    assert!(
        scale_existing["labelDetails"]["description"]
            .as_str()
            .unwrap_or("")
            .contains("factor: i32"),
        "expected concise labelDetails.description: {scale_existing}"
    );
    let resolved_scale = send_req(&client_conn, 3, "completionItem/resolve", scale_existing);
    assert!(
        resolved_scale["detail"]
            .as_str()
            .unwrap_or("")
            .contains("pub fn scale(&self, factor: i32, bias: i32) -> Point"),
        "dot method resolve must return signature detail: {resolved_scale}"
    );
    assert!(
        resolved_scale["documentation"]["value"]
            .as_str()
            .unwrap_or("")
            .contains("Scale by factor and bias."),
        "dot method resolve must return doc comment: {resolved_scale}"
    );

    // 2. Open dot `p.;` (not followed by `(`): emits snippet `scale(${1:factor}, ${2:bias})$0` & `norm()$0`!
    let dirty_open = lib_src.replace("let _ = p.scale(2, 3);", "let _ = p.;");
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({
                "textDocument": {
                    "uri": lib_uri,
                    "languageId": "rust",
                    "version": 1,
                    "text": dirty_open
                }
            }),
        )))
        .unwrap();
    let comp_open = send_req(
        &client_conn,
        4,
        "textDocument/completion",
        json!({
            "textDocument": { "uri": lib_uri },
            "position": { "line": 19, "character": 14 }
        }),
    );
    let items_open = comp_open["items"].as_array().unwrap();
    let scale_open = items_open
        .iter()
        .find(|i| i["label"] == "scale")
        .expect("scale on open dot")
        .clone();
    assert_eq!(
        scale_open["insertText"],
        json!("scale(${1:factor}, ${2:bias})$0")
    );
    assert_eq!(scale_open["insertTextFormat"], json!(2));
    assert_eq!(scale_open["filterText"], json!("scale"));
    let norm_open = items_open
        .iter()
        .find(|i| i["label"] == "norm")
        .expect("norm on open dot");
    assert_eq!(norm_open["insertText"], json!("norm()$0"));

    // 3. Resolve on dirty dot method also succeeds cleanly!
    let resolved_dirty = send_req(
        &client_conn,
        5,
        "completionItem/resolve",
        scale_open.clone(),
    );
    assert!(
        resolved_dirty["documentation"]["value"]
            .as_str()
            .unwrap_or("")
            .contains("Scale by factor and bias."),
        "dirty dot method resolve must return doc comment: {resolved_dirty}"
    );

    // 4. Stale resolve after edit still rejected cleanly!
    let dirty_v2 = format!("// edit\n{dirty_open}");
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didChange".to_owned(),
            json!({
                "textDocument": { "uri": lib_uri, "version": 2 },
                "contentChanges": [{ "text": dirty_v2 }]
            }),
        )))
        .unwrap();
    let resolved_stale = send_req(&client_conn, 6, "completionItem/resolve", scale_open);
    assert!(
        resolved_stale.get("documentation").is_none(),
        "stale dot method resolve must remain rejected: {resolved_stale}"
    );

    let _ = send_req(&client_conn, 7, "shutdown", Value::Null);
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "exit".to_owned(),
            Value::Null,
        )))
        .unwrap();
    srv.join().unwrap();
}

#[test]
fn definition_location_link_name_spans_and_hover_range() {
    let tmp = TempDir::new("lsp-loclink-hover");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"a2_demo\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    let lib_src = r#"/// A 2D point.
pub struct Point {
    pub x: i32,
}

impl Point {
    /// Scale by factor.
    pub fn scale(&self, factor: i32) -> Point {
        Point { x: self.x * factor }
    }
}

pub fn use_point(p: Point) -> Point {
    p.scale(2)
}
"#;
    let lib_path = ws.join("src/lib.rs");
    fs::write(&lib_path, lib_src).unwrap();
    let root_uri = Url::from_file_path(&ws).unwrap().to_string();
    let lib_uri = Url::from_file_path(&lib_path).unwrap().to_string();

    let (server_conn, client_conn) = Connection::memory();
    let cfg = LspConfig {
        manifest_path: Some(ws.join("Cargo.toml")),
        world_path: Some(tmp.0.join("world.ridx")),
        shards_dir: Some(tmp.0.join("shards")),
        include_std: false,
        diagnostics: false,
        threads: 2,
        isolate_indexer: false,
        ..LspConfig::default()
    };
    let srv = std::thread::spawn(move || {
        run_with_connection(&server_conn, cfg).expect("lsp server run");
    });

    let _ = send_req(
        &client_conn,
        1,
        "initialize",
        json!({
            "rootUri": root_uri,
            "capabilities": {
                "textDocument": {
                    "definition": { "linkSupport": true }
                }
            }
        }),
    );
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();
    wait_index_done(&client_conn);

    // 1. F12 on `p.scale(2)` (line 13, char 7) -> LocationLink with exact targetSelectionRange on `scale` (line 7, char 11..16)!
    let def = send_req(
        &client_conn,
        2,
        "textDocument/definition",
        json!({
            "textDocument": { "uri": lib_uri },
            "position": { "line": 13, "character": 7 }
        }),
    );
    let links = def.as_array().expect("LocationLink array");
    assert_eq!(links.len(), 1, "expected 1 LocationLink: {def}");
    let link = &links[0];
    assert_eq!(link["targetUri"], json!(lib_uri));
    assert_eq!(
        link["originSelectionRange"],
        json!({
            "start": { "line": 13, "character": 6 },
            "end": { "line": 13, "character": 11 }
        })
    );
    assert_eq!(
        link["targetSelectionRange"],
        json!({
            "start": { "line": 7, "character": 11 },
            "end": { "line": 7, "character": 16 }
        }),
        "targetSelectionRange must land on `scale`, not `pub`: {link}"
    );
    assert_eq!(link["targetRange"]["start"]["line"], json!(7));
    assert_eq!(link["targetRange"]["end"]["line"], json!(9));

    // 2. Immediately hover at `targetSelectionRange.start` (real Zed post-F12 flow!) -> MUST return hover + exact `range`!
    let hover = send_req(
        &client_conn,
        3,
        "textDocument/hover",
        json!({
            "textDocument": { "uri": lib_uri },
            "position": link["targetSelectionRange"]["start"]
        }),
    );
    assert!(
        hover["contents"]["value"]
            .as_str()
            .unwrap_or("")
            .contains("Scale by factor."),
        "hover after F12 must resolve scale doc: {hover}"
    );
    assert_eq!(
        hover["range"],
        json!({
            "start": { "line": 7, "character": 11 },
            "end": { "line": 7, "character": 16 }
        }),
        "hover.range must cover the hovered token: {hover}"
    );

    // 3. Hover at call site `p.scale(2)` also includes exact `hover.range`!
    let call_hover = send_req(
        &client_conn,
        4,
        "textDocument/hover",
        json!({
            "textDocument": { "uri": lib_uri },
            "position": { "line": 13, "character": 7 }
        }),
    );
    assert_eq!(
        call_hover["range"],
        json!({
            "start": { "line": 13, "character": 6 },
            "end": { "line": 13, "character": 11 }
        })
    );

    // 4. `textDocument/references` declaration hit is narrowed to `scale` identifier span (char 11..16)!
    let refs = send_req(
        &client_conn,
        5,
        "textDocument/references",
        json!({
            "textDocument": { "uri": lib_uri },
            "position": { "line": 13, "character": 7 },
            "context": { "includeDeclaration": true }
        }),
    );
    let ref_arr = refs.as_array().expect("refs array");
    let decl_hit = ref_arr
        .iter()
        .find(|r| r["range"]["start"]["line"] == json!(7))
        .expect("declaration ref hit");
    assert_eq!(
        decl_hit["range"],
        json!({
            "start": { "line": 7, "character": 11 },
            "end": { "line": 7, "character": 16 }
        })
    );

    let _ = send_req(&client_conn, 6, "shutdown", Value::Null);
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "exit".to_owned(),
            Value::Null,
        )))
        .unwrap();
    srv.join().unwrap();
}

#[test]
fn outline_mod_split_super_refs_shorthand_and_self_decl() {
    let tmp = TempDir::new("lsp-mod-shorthand");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"a3_a7_demo\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    let foo_src = r#"pub fn helper() -> i32 { 1 }
pub mod child {
    pub fn upward() -> i32 { super::helper() }
}
"#;
    let lib_src = r#"pub mod foo;

pub struct Point {
    pub x: i32,
    pub y: i32,
}

impl Point {
    pub fn run(&self, delta: i32) -> i32 {
        self.x + self.y + delta
    }
}

pub fn use_shorthand(param: i32) -> i32 {
    let x = param;
    let p = Point { x, y: 2 };
    let Point { x, y: yy } = p;
    foo::helper() + x + yy
}
"#;
    let foo_path = ws.join("src/foo.rs");
    let lib_path = ws.join("src/lib.rs");
    fs::write(&foo_path, foo_src).unwrap();
    fs::write(&lib_path, lib_src).unwrap();
    let root_uri = Url::from_file_path(&ws).unwrap().to_string();
    let lib_uri = Url::from_file_path(&lib_path).unwrap().to_string();
    let foo_uri = Url::from_file_path(&foo_path).unwrap().to_string();

    let (server_conn, client_conn) = Connection::memory();
    let cfg = LspConfig {
        manifest_path: Some(ws.join("Cargo.toml")),
        world_path: Some(tmp.0.join("world.ridx")),
        shards_dir: Some(tmp.0.join("shards")),
        include_std: false,
        diagnostics: false,
        threads: 2,
        isolate_indexer: false,
        ..LspConfig::default()
    };
    let srv = std::thread::spawn(move || {
        run_with_connection(&server_conn, cfg).expect("lsp server run");
    });
    let _ = send_req(
        &client_conn,
        1,
        "initialize",
        json!({ "rootUri": root_uri, "capabilities": {} }),
    );
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();
    wait_index_done(&client_conn);

    // 1. `definition` on `pub mod foo;` -> `src/foo.rs`, `declaration` -> `src/lib.rs` line 0 col 8..11!
    let def_mod = send_req(
        &client_conn,
        2,
        "textDocument/definition",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 0, "character": 9 } }),
    );
    assert_eq!(def_mod[0]["uri"], json!(foo_uri), "def_mod={def_mod}");
    assert_eq!(def_mod[0]["range"]["start"]["line"], json!(0));

    let decl_mod = send_req(
        &client_conn,
        3,
        "textDocument/declaration",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 0, "character": 9 } }),
    );
    assert_eq!(decl_mod[0]["uri"], json!(lib_uri), "decl_mod={decl_mod}");
    assert_eq!(
        decl_mod[0]["range"],
        json!({ "start": { "line": 0, "character": 8 }, "end": { "line": 0, "character": 11 } })
    );

    // 2. `references` on `mod foo` includes `super` inside `src/foo.rs`!
    let refs_mod = send_req(
        &client_conn,
        4,
        "textDocument/references",
        json!({
            "textDocument": { "uri": lib_uri },
            "position": { "line": 0, "character": 9 },
            "context": { "includeDeclaration": true }
        }),
    );
    let mod_hits = refs_mod.as_array().unwrap();
    assert!(
        mod_hits
            .iter()
            .any(|h| h["uri"] == json!(foo_uri) && h["range"]["start"]["line"] == json!(2)),
        "expected super:: ref in foo.rs: {refs_mod}"
    );

    // 3. `definition` on shorthand `Point { x, y: 2 }` returns BOTH local `x` (line 14) AND field `Point::x` (line 3)!
    let def_shorthand = send_req(
        &client_conn,
        5,
        "textDocument/definition",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 15, "character": 20 } }),
    );
    let sh_lines: Vec<u64> = def_shorthand
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|l| l["range"]["start"]["line"].as_u64())
        .collect();
    assert!(
        sh_lines.contains(&14) && sh_lines.contains(&3),
        "expected both local x (line 14) and field x (line 3): {def_shorthand}"
    );

    // 4. `definition` on pattern shorthand `let Point { x, y: yy }` returns BOTH binding `x` (line 16) AND field `Point::x` (line 3)!
    let def_pat = send_req(
        &client_conn,
        6,
        "textDocument/definition",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 16, "character": 16 } }),
    );
    let pat_lines: Vec<u64> = def_pat
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|l| l["range"]["start"]["line"].as_u64())
        .collect();
    assert!(
        pat_lines.contains(&16) && pat_lines.contains(&3),
        "expected both pattern binding x (line 16) and field x (line 3): {def_pat}"
    );

    // 5. `definition` on `yy` binding decl (`let Point { x, y: yy }`) returns `yy` (line 16)!
    let def_bind = send_req(
        &client_conn,
        7,
        "textDocument/definition",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 16, "character": 22 } }),
    );
    assert_eq!(def_bind[0]["range"]["start"]["line"], json!(16));
    assert_eq!(def_bind[0]["range"]["start"]["character"], json!(22));

    // 6. `&self` param declaration (`line 8, char 17`) returns 3 references (decl + 2 uses) and definition -> self!
    let def_self = send_req(
        &client_conn,
        8,
        "textDocument/definition",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 8, "character": 17 } }),
    );
    assert_eq!(def_self[0]["range"]["start"]["line"], json!(8));
    let refs_self = send_req(
        &client_conn,
        9,
        "textDocument/references",
        json!({
            "textDocument": { "uri": lib_uri },
            "position": { "line": 8, "character": 17 },
            "context": { "includeDeclaration": true }
        }),
    );
    assert_eq!(
        refs_self.as_array().unwrap().len(),
        3,
        "expected 3 refs for &self param decl: {refs_self}"
    );

    let _ = send_req(&client_conn, 10, "shutdown", Value::Null);
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "exit".to_owned(),
            Value::Null,
        )))
        .unwrap();
    srv.join().unwrap();
}

#[test]
fn trait_method_impls_override_def_decl_strict_refs_and_derives() {
    let tmp = TempDir::new("lsp-trait-impls");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"a4_demo\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    let lib_src = r#"pub trait Measure {
    fn measure(&self, offset: i32) -> i32;
    fn base(&self) -> i32 { 0 }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Point {
    pub x: i32,
}

pub struct Scene {
    pub count: i32,
}

impl Measure for Point {
    fn measure(&self, offset: i32) -> i32 { self.x + offset }
}

impl Measure for Scene {
    fn measure(&self, offset: i32) -> i32 { self.count + offset }
}

pub fn dispatch(obj: &dyn Measure) -> i32 {
    obj.measure(5)
}

pub fn use_point(p: Point) -> i32 {
    let a = p.measure(1);
    let b = Measure::measure(&p, 2);
    a + b
}
"#;
    let lib_path = ws.join("src/lib.rs");
    fs::write(&lib_path, lib_src).unwrap();
    let root_uri = Url::from_file_path(&ws).unwrap().to_string();
    let lib_uri = Url::from_file_path(&lib_path).unwrap().to_string();

    let (server_conn, client_conn) = Connection::memory();
    let cfg = LspConfig {
        manifest_path: Some(ws.join("Cargo.toml")),
        world_path: Some(tmp.0.join("world.ridx")),
        shards_dir: Some(tmp.0.join("shards")),
        include_std: false,
        diagnostics: false,
        threads: 2,
        isolate_indexer: false,
        ..LspConfig::default()
    };
    let srv = std::thread::spawn(move || {
        run_with_connection(&server_conn, cfg).expect("lsp server run");
    });
    let _ = send_req(
        &client_conn,
        1,
        "initialize",
        json!({ "rootUri": root_uri, "capabilities": {} }),
    );
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();
    wait_index_done(&client_conn);

    // 1. implementation on trait method `Measure::measure` (line 1, char 9) -> 2 overriding method defs (lines 15, 19), NOT impl blocks!
    let impl_decl = send_req(
        &client_conn,
        2,
        "textDocument/implementation",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 1, "character": 9 } }),
    );
    let mut lines: Vec<u64> = impl_decl
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|l| l["range"]["start"]["line"].as_u64())
        .collect();
    lines.sort();
    assert_eq!(lines, vec![15, 19], "impl_decl={impl_decl}");

    // 2. implementation on concrete receiver call `p.measure(1)` (line 27, char 16) -> same 2 overrides!
    let impl_call = send_req(
        &client_conn,
        3,
        "textDocument/implementation",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 27, "character": 16 } }),
    );
    let mut call_lines: Vec<u64> = impl_call
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|l| l["range"]["start"]["line"].as_u64())
        .collect();
    call_lines.sort();
    assert_eq!(call_lines, vec![15, 19], "impl_call={impl_call}");

    // 3. implementation on un-overridden default method `Measure::base` (line 2, char 9) -> empty `[]`!
    let impl_default = send_req(
        &client_conn,
        4,
        "textDocument/implementation",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 2, "character": 9 } }),
    );
    assert_eq!(impl_default, json!([]), "impl_default={impl_default}");

    // 4. implementation on `#[derive(Debug, Clone, PartialEq)] pub struct Point` (line 6, char 12)
    //    -> distinct derive token spans on line 5 (`Debug`, `Clone`, `PartialEq`) + impl on line 14!
    let impl_point = send_req(
        &client_conn,
        5,
        "textDocument/implementation",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 6, "character": 12 } }),
    );
    let derive_chars: Vec<u64> = impl_point
        .as_array()
        .unwrap()
        .iter()
        .filter(|l| l["range"]["start"]["line"] == json!(5))
        .filter_map(|l| l["range"]["start"]["character"].as_u64())
        .collect();
    assert_eq!(
        derive_chars.len(),
        3,
        "expected 3 distinct derive spans on line 5: {impl_point}"
    );

    // 5. refs on trait decl `Measure::measure` includes overriding impl defs (lines 15 & 19) + all 3 call sites (lines 23, 27, 28) + decl (line 1) = 6!
    let refs_trait = send_req(
        &client_conn,
        6,
        "textDocument/references",
        json!({
            "textDocument": { "uri": lib_uri },
            "position": { "line": 1, "character": 9 },
            "context": { "includeDeclaration": true }
        }),
    );
    let mut tr_lines: Vec<u64> = refs_trait
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|l| l["range"]["start"]["line"].as_u64())
        .collect();
    tr_lines.sort();
    assert_eq!(
        tr_lines,
        vec![1, 15, 19, 23, 27, 28],
        "refs_trait={refs_trait}"
    );

    // 6. refs on concrete `Scene::measure` (line 19, char 9) MUST NOT claim `dyn Measure` call (line 23) or `Measure::measure(&p, 2)` (line 28)!
    let refs_scene = send_req(
        &client_conn,
        7,
        "textDocument/references",
        json!({
            "textDocument": { "uri": lib_uri },
            "position": { "line": 19, "character": 9 },
            "context": { "includeDeclaration": true }
        }),
    );
    let sc_lines: Vec<u64> = refs_scene
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|l| l["range"]["start"]["line"].as_u64())
        .collect();
    assert_eq!(
        sc_lines,
        vec![19],
        "refs_scene must only contain its own decl: {refs_scene}"
    );

    // 7. refs on concrete `Point::measure` (line 27, char 16) includes `p.measure(1)` (27) and `Measure::measure(&p, 2)` (28) + decl (15), NOT `obj.measure(5)` (23)!
    let refs_point = send_req(
        &client_conn,
        8,
        "textDocument/references",
        json!({
            "textDocument": { "uri": lib_uri },
            "position": { "line": 27, "character": 16 },
            "context": { "includeDeclaration": true }
        }),
    );
    let mut pt_lines: Vec<u64> = refs_point
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|l| l["range"]["start"]["line"].as_u64())
        .collect();
    pt_lines.sort();
    assert_eq!(pt_lines, vec![15, 27, 28], "refs_point={refs_point}");

    let _ = send_req(&client_conn, 9, "shutdown", Value::Null);
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "exit".to_owned(),
            Value::Null,
        )))
        .unwrap();
    srv.join().unwrap();
}

#[test]
fn record_fields_mod_visibility_reexports_and_dirty_assoc() {
    let tmp = TempDir::new("lsp-record-vis-comp");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("shapes/src")).unwrap();
    fs::create_dir_all(ws.join("app/src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[workspace]\nmembers = [\"shapes\", \"app\"]\nresolver = \"2\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("shapes/Cargo.toml"),
        "[package]\nname = \"shapes\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("shapes/src/lib.rs"),
        "pub mod geo;\npub use geo::{Point, make};\n",
    )
    .unwrap();
    fs::write(
        ws.join("shapes/src/geo.rs"),
        r#"/// A point.
pub struct Point {
    /// Horizontal coord.
    pub x: i32,
    pub y: i32,
}
pub fn make(x: i32, y: i32) -> Point { Point { x, y } }
"#,
    )
    .unwrap();
    fs::write(
        ws.join("app/Cargo.toml"),
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[dependencies]\nshapes = { path = \"../shapes\" }\n",
    )
    .unwrap();
    let foo_src = r#"pub fn helper() -> i32 { 1 }
fn hidden_here() -> i32 { 2 }
pub mod child {
    pub fn upward() -> i32 { super::helper() }
}
"#;
    let app_src = r#"pub mod foo;
use shapes::Point;

pub struct Scene {
    pub origin: Point,
    pub count: i32,
}

impl Scene {
    pub const NAME: &'static str = "scene";
    pub fn root() -> Self {
        Self { origin: Point { x: 0, y: 0 }, count: 1 }
    }
}

pub fn probe(p: Point) {
    let _a = Point { x: 1, y: 2 };
    let Point { x: _px, y: _py } = p;
    let _b = foo::helper();
}
"#;
    let foo_path = ws.join("app/src/foo.rs");
    let app_path = ws.join("app/src/lib.rs");
    fs::write(&foo_path, foo_src).unwrap();
    fs::write(&app_path, app_src).unwrap();

    let root_uri = Url::from_file_path(&ws).unwrap().to_string();
    let app_uri = Url::from_file_path(&app_path).unwrap().to_string();
    let foo_uri = Url::from_file_path(&foo_path).unwrap().to_string();

    let (server_conn, client_conn) = Connection::memory();
    let cfg = LspConfig {
        manifest_path: Some(ws.join("Cargo.toml")),
        world_path: Some(tmp.0.join("world.ridx")),
        shards_dir: Some(tmp.0.join("shards")),
        include_std: false,
        diagnostics: false,
        threads: 2,
        isolate_indexer: false,
        ..LspConfig::default()
    };
    let srv = std::thread::spawn(move || {
        run_with_connection(&server_conn, cfg).expect("lsp server run");
    });
    let _ = send_req(
        &client_conn,
        1,
        "initialize",
        json!({ "rootUri": root_uri, "capabilities": {} }),
    );
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();
    wait_index_done(&client_conn);

    // 1. `use shapes::|` includes `pub use` re-exports (`Point`, `make`) + `geo`!
    let comp_use = send_req(
        &client_conn,
        2,
        "textDocument/completion",
        json!({ "textDocument": { "uri": app_uri }, "position": { "line": 1, "character": 12 } }),
    );
    let use_labels: Vec<&str> = comp_use["items"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|i| i["label"].as_str())
        .collect();
    assert!(
        use_labels.contains(&"Point")
            && use_labels.contains(&"make")
            && use_labels.contains(&"geo"),
        "use shapes:: must include pub use re-exports: {use_labels:?}"
    );

    // 2. `foo::|` from app/src/lib.rs MUST NOT leak private `hidden_here`!
    let comp_foo = send_req(
        &client_conn,
        3,
        "textDocument/completion",
        json!({ "textDocument": { "uri": app_uri }, "position": { "line": 18, "character": 18 } }),
    );
    let foo_labels: Vec<&str> = comp_foo["items"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|i| i["label"].as_str())
        .collect();
    assert!(
        foo_labels.contains(&"helper") && !foo_labels.contains(&"hidden_here"),
        "sibling foo:: must hide private hidden_here: {foo_labels:?}"
    );

    // 3. `super::|` inside `foo::child` MUST allow private `hidden_here`!
    let comp_super = send_req(
        &client_conn,
        4,
        "textDocument/completion",
        json!({ "textDocument": { "uri": foo_uri }, "position": { "line": 3, "character": 36 } }),
    );
    let super_labels: Vec<&str> = comp_super["items"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|i| i["label"].as_str())
        .collect();
    assert!(
        super_labels.contains(&"helper") && super_labels.contains(&"hidden_here"),
        "child super:: must see parent private hidden_here: {super_labels:?}"
    );

    // 4. Struct literal with all fields filled returns 0 items; missing field `Point { x: 1, | }` returns ONLY `[y]`!
    let comp_full = send_req(
        &client_conn,
        5,
        "textDocument/completion",
        json!({ "textDocument": { "uri": app_uri }, "position": { "line": 16, "character": 21 } }),
    );
    assert_eq!(
        comp_full["items"].as_array().unwrap().len(),
        0,
        "filled struct literal must return 0 items: {comp_full}"
    );

    let dirty_app = app_src
        .replace(
            "let _a = Point { x: 1, y: 2 };",
            "let _a = Point { x: 1,  };",
        )
        .replace(
            "let Point { x: _px, y: _py } = p;",
            "let Point { x: _px,  } = p;",
        )
        .replace(
            "pub fn root() -> Self {",
            "pub fn added_unsaved() -> i32 { 7 }\n    pub fn root() -> Self {",
        )
        .replace("let _b = foo::helper();", "let _b = Scene::;");
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({
                "textDocument": { "uri": app_uri, "languageId": "rust", "version": 1, "text": dirty_app }
            }),
        )))
        .unwrap();

    // Missing literal field -> ONLY `y` (line shifted +1 due to `added_unsaved`!)
    let comp_miss = send_req(
        &client_conn,
        6,
        "textDocument/completion",
        json!({ "textDocument": { "uri": app_uri }, "position": { "line": 17, "character": 27 } }),
    );
    let miss_labels: Vec<&str> = comp_miss["items"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|i| i["label"].as_str())
        .collect();
    assert_eq!(miss_labels, vec!["y"], "comp_miss={comp_miss}");

    // Missing pattern field -> `y`, `ref`, `mut`
    let comp_pat = send_req(
        &client_conn,
        7,
        "textDocument/completion",
        json!({ "textDocument": { "uri": app_uri }, "position": { "line": 18, "character": 24 } }),
    );
    let pat_labels: Vec<&str> = comp_pat["items"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|i| i["label"].as_str())
        .collect();
    assert!(
        pat_labels.contains(&"y")
            && pat_labels.contains(&"ref")
            && pat_labels.contains(&"mut")
            && !pat_labels.contains(&"x"),
        "comp_pat={pat_labels:?}"
    );

    // 5. Dirty overlay inherent assoc completion `Scene::|` includes `added_unsaved` AND resolves cleanly!
    let comp_scene = send_req(
        &client_conn,
        8,
        "textDocument/completion",
        json!({ "textDocument": { "uri": app_uri }, "position": { "line": 19, "character": 20 } }),
    );
    let scene_items = comp_scene["items"].as_array().unwrap();
    let added_item = scene_items
        .iter()
        .find(|i| i["label"] == "added_unsaved")
        .expect("Scene:: must include unsaved DirtyOverlay inherent method added_unsaved")
        .clone();
    let resolved_added = send_req(&client_conn, 9, "completionItem/resolve", added_item);
    assert!(
        resolved_added["detail"]
            .as_str()
            .unwrap_or("")
            .contains("pub fn added_unsaved() -> i32"),
        "dirty assoc method resolve must succeed: {resolved_added}"
    );

    let _ = send_req(&client_conn, 10, "shutdown", Value::Null);
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "exit".to_owned(),
            Value::Null,
        )))
        .unwrap();
    srv.join().unwrap();
}

#[test]
fn generic_param_tuple_fields_nested_tydef_and_sig_help() {
    let tmp = TempDir::new("lsp-generics-tuples-sighelp");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"a89_demo\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();

    // Line-by-line deterministic layout:
    //  0: pub struct Point { pub x: i32, pub y: i32 }
    //  1: pub struct Pair(pub i32, pub u8);
    //  2: pub struct Envelope<T> { pub value: T }
    //  3: impl<T> Envelope<T> {
    //  4:     pub fn combine<U>(&self, other: T, extra: U) -> (T, U) { (other, extra) }
    //  5: }
    //  6: pub fn identity<T: Copy>(arg: T) -> T {
    //  7:     let temp: T = arg;
    //  8:     temp
    //  9: }
    // 10: pub fn inner(a: i32, b: i32) -> i32 { a + b }
    // 11: pub fn caller(p: Point, pair: Pair, opt: Option<Point>, param: i32) {
    // 12:     let tup = (pair.0, pair.1);
    // 13:     let _t0 = tup.0;
    // 14:     let env = Envelope { value: p };
    // 15:     let _out = env.combine(p, 1u8);
    // 16:     let _id = identity(param);
    // 17:     let _o = opt;
    // 18:     let f = |a: i32, b: &str| { a };
    // 19:     let _fc = f(1, "ab");
    // 20:     let q = |u: i32| inner(u, 1);
    // 21:     let _qc = q(7);
    // 22: }
    let src = concat!(
        "pub struct Point { pub x: i32, pub y: i32 }\n",
        "pub struct Pair(pub i32, pub u8);\n",
        "pub struct Envelope<T> { pub value: T }\n",
        "impl<T> Envelope<T> {\n",
        "    pub fn combine<U>(&self, other: T, extra: U) -> (T, U) { (other, extra) }\n",
        "}\n",
        "pub fn identity<T: Copy>(arg: T) -> T {\n",
        "    let temp: T = arg;\n",
        "    temp\n",
        "}\n",
        "pub fn inner(a: i32, b: i32) -> i32 { a + b }\n",
        "pub fn caller(p: Point, pair: Pair, opt: Option<Point>, param: i32) {\n",
        "    let tup = (pair.0, pair.1);\n",
        "    let _t0 = tup.0;\n",
        "    let env = Envelope { value: p };\n",
        "    let _out = env.combine(p, 1u8);\n",
        "    let _id = identity(param);\n",
        "    let _o = opt;\n",
        "    let f = |a: i32, b: &str| { a };\n",
        "    let _fc = f(1, \"ab\");\n",
        "    let q = |u: i32| inner(u, 1);\n",
        "    let _qc = q(7);\n",
        "}\n",
    );
    let lib_path = ws.join("src/lib.rs");
    fs::write(&lib_path, src).unwrap();

    let world_path = tmp.0.join("world.ridx");
    let shards_dir = tmp.0.join("shards");
    rsym_index::index_workspace(&rsym_index::IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: shards_dir.clone(),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();

    let (client_conn, server_conn) = Connection::memory();
    let cfg = LspConfig {
        manifest_path: Some(ws.join("Cargo.toml")),
        world_path: Some(world_path),
        shards_dir: Some(shards_dir),
        include_std: false,
        diagnostics: false,
        threads: 2,
        isolate_indexer: false,
        ..LspConfig::default()
    };
    let srv = std::thread::spawn(move || {
        rsym_lsp::run_with_connection(&server_conn, cfg).expect("run_with_connection");
    });

    let root_uri = Url::from_file_path(&ws).unwrap().to_string();
    let lib_uri = Url::from_file_path(&lib_path).unwrap().to_string();
    let _ = send_req(
        &client_conn,
        1,
        "initialize",
        json!({
            "rootUri": root_uri,
            "capabilities": {
                "textDocument": { "definition": { "linkSupport": true } }
            }
        }),
    );
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({ "textDocument": { "uri": lib_uri, "languageId": "rust", "version": 1, "text": src } }),
        )))
        .unwrap();

    // 1. Generic `T` definition, hover, references, and highlight.
    let def_t_body = send_req(
        &client_conn,
        2,
        "textDocument/definition",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 7, "character": 14 } }),
    );
    assert_eq!(
        def_t_body[0]["targetSelectionRange"]["start"],
        json!({ "line": 6, "character": 16 }),
        "def_t_body={def_t_body}"
    );
    let hover_t = send_req(
        &client_conn,
        3,
        "textDocument/hover",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 6, "character": 30 } }),
    );
    assert!(
        hover_t
            .pointer("/contents/value")
            .and_then(Value::as_str)
            .unwrap_or("")
            .contains("T: Copy"),
        "hover_t={hover_t}"
    );
    let refs_t_incl = send_req(
        &client_conn,
        4,
        "textDocument/references",
        json!({
            "textDocument": { "uri": lib_uri },
            "position": { "line": 6, "character": 16 },
            "context": { "includeDeclaration": true }
        }),
    );
    assert_eq!(
        refs_t_incl.as_array().unwrap().len(),
        4,
        "refs_t_incl={refs_t_incl}"
    );
    let refs_t_excl = send_req(
        &client_conn,
        5,
        "textDocument/references",
        json!({
            "textDocument": { "uri": lib_uri },
            "position": { "line": 6, "character": 16 },
            "context": { "includeDeclaration": false }
        }),
    );
    assert_eq!(
        refs_t_excl.as_array().unwrap().len(),
        3,
        "refs_t_excl={refs_t_excl}"
    );
    let hl_t = send_req(
        &client_conn,
        6,
        "textDocument/documentHighlight",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 7, "character": 14 } }),
    );
    assert_eq!(hl_t.as_array().unwrap().len(), 4, "hl_t={hl_t}");

    // 2. Tuple struct `.0` / `.1` def & hover; anonymous tuple `.0` has hover and NO fake def.
    let def_pair0 = send_req(
        &client_conn,
        7,
        "textDocument/definition",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 12, "character": 20 } }),
    );
    assert_eq!(
        def_pair0[0]["targetSelectionRange"],
        json!({ "start": { "line": 1, "character": 16 }, "end": { "line": 1, "character": 23 } }),
        "def_pair0={def_pair0}"
    );
    let def_pair1 = send_req(
        &client_conn,
        8,
        "textDocument/definition",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 12, "character": 28 } }),
    );
    assert_eq!(
        def_pair1[0]["targetSelectionRange"],
        json!({ "start": { "line": 1, "character": 25 }, "end": { "line": 1, "character": 31 } }),
        "def_pair1={def_pair1}"
    );
    let hover_pair0 = send_req(
        &client_conn,
        9,
        "textDocument/hover",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 12, "character": 20 } }),
    );
    assert!(
        hover_pair0
            .pointer("/contents/value")
            .and_then(Value::as_str)
            .unwrap_or("")
            .contains("pub 0: i32"),
        "hover_pair0={hover_pair0}"
    );
    let def_tup0 = send_req(
        &client_conn,
        10,
        "textDocument/definition",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 13, "character": 18 } }),
    );
    assert_eq!(
        def_tup0.as_array().unwrap().len(),
        0,
        "anonymous tuple must not fabricate definition: {def_tup0}"
    );
    let hover_tup0 = send_req(
        &client_conn,
        11,
        "textDocument/hover",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 13, "character": 18 } }),
    );
    assert!(
        hover_tup0
            .pointer("/contents/value")
            .and_then(Value::as_str)
            .unwrap_or("")
            .contains("0: i32"),
        "hover_tup0={hover_tup0}"
    );

    // 3. Nested `typeDefinition` on `(Point, u8)` and `Option<Point>`.
    let tydef_comb = send_req(
        &client_conn,
        12,
        "textDocument/typeDefinition",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 15, "character": 20 } }),
    );
    assert!(
        tydef_comb
            .as_array()
            .unwrap()
            .iter()
            .any(|loc| loc["range"]["start"]["line"] == 0),
        "expected Point in typeDefinition for (Point, u8): {tydef_comb}"
    );
    let tydef_opt = send_req(
        &client_conn,
        13,
        "textDocument/typeDefinition",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 17, "character": 13 } }),
    );
    assert!(
        tydef_opt
            .as_array()
            .unwrap()
            .iter()
            .any(|loc| loc["range"]["start"]["line"] == 0),
        "expected inner Point in typeDefinition for Option<Point>: {tydef_opt}"
    );

    // 4. Instantiated generic method/fn signatureHelp & hover + local closure signatureHelp.
    let sig_comb = send_req(
        &client_conn,
        14,
        "textDocument/signatureHelp",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 15, "character": 31 } }),
    );
    let comb_label = sig_comb["signatures"][0]["label"].as_str().unwrap_or("");
    assert!(
        comb_label.contains("other: Point")
            && comb_label.contains("extra: u8")
            && comb_label.contains("-> (Point, u8)"),
        "sig_comb={sig_comb}"
    );
    assert_eq!(sig_comb["activeParameter"], json!(1), "sig_comb={sig_comb}");
    let hover_comb = send_req(
        &client_conn,
        15,
        "textDocument/hover",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 15, "character": 20 } }),
    );
    assert!(
        hover_comb
            .pointer("/contents/value")
            .and_then(Value::as_str)
            .unwrap_or("")
            .contains("extra: u8"),
        "hover_comb must show instantiated U = u8: {hover_comb}"
    );
    let sig_id = send_req(
        &client_conn,
        16,
        "textDocument/signatureHelp",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 16, "character": 24 } }),
    );
    let id_label = sig_id["signatures"][0]["label"].as_str().unwrap_or("");
    assert!(
        id_label.contains("arg: i32") && id_label.contains("-> i32"),
        "sig_id={sig_id}"
    );
    let sig_closure = send_req(
        &client_conn,
        17,
        "textDocument/signatureHelp",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 19, "character": 20 } }),
    );
    assert_eq!(
        sig_closure["signatures"][0]["label"],
        json!("impl Fn(a: i32, b: &str) -> i32"),
        "sig_closure={sig_closure}"
    );
    assert_eq!(sig_closure["activeParameter"], json!(1));
    let sig_q = send_req(
        &client_conn,
        18,
        "textDocument/signatureHelp",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 21, "character": 16 } }),
    );
    assert_eq!(
        sig_q["signatures"][0]["label"],
        json!("impl Fn(u: i32) -> i32"),
        "sig_q={sig_q}"
    );

    // 5. Tuple & tuple-struct dot completion (`pair.` and `(p, pair).`) in dirty buffer.
    let dirty_src = src
        .replace("let _t0 = tup.0;", "let _t0 = pair.;")
        .replace("let _o = opt;", "let _o = (p, pair).;");
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didChange".to_owned(),
            json!({
                "textDocument": { "uri": lib_uri, "version": 2 },
                "contentChanges": [{ "text": dirty_src }]
            }),
        )))
        .unwrap();
    let comp_pair = send_req(
        &client_conn,
        19,
        "textDocument/completion",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 13, "character": 19 } }),
    );
    let pair_labels: Vec<&str> = comp_pair["items"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|i| i["label"].as_str())
        .collect();
    assert!(
        pair_labels.contains(&"0") && pair_labels.contains(&"1"),
        "comp_pair={pair_labels:?}"
    );
    let comp_tup = send_req(
        &client_conn,
        20,
        "textDocument/completion",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 17, "character": 23 } }),
    );
    let tup_labels: Vec<&str> = comp_tup["items"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|i| i["label"].as_str())
        .collect();
    assert!(
        tup_labels.contains(&"0") && tup_labels.contains(&"1"),
        "comp_tup={tup_labels:?}"
    );

    let _ = send_req(&client_conn, 21, "shutdown", Value::Null);
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "exit".to_owned(),
            Value::Null,
        )))
        .unwrap();
    srv.join().unwrap();
}

#[test]
fn completion_context_field_writes_and_workspace_symbol() {
    let tmp = TempDir::new("lsp-comp-hl-ws-sym");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"a101214_demo\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("src/foo.rs"),
        concat!(
            "pub struct NearEdge;\n",
            "pub struct NetEngine;\n",
            "pub struct NetworkEntry;\n",
            "pub struct NetworkEvent;\n",
            "pub fn helper() -> i32 { 1 }\n",
        ),
    )
    .unwrap();
    let lib_src = concat!(
        "pub mod foo;\n",
        "pub struct Point { pub x: i32, pub y: i32 }\n",
        "pub trait Source {\n",
        "    type Output;\n",
        "    const LIMIT: u32;\n",
        "    fn spawn() -> Self;\n",
        "}\n",
        "impl Source for Point {\n",
        "    type Output = i32;\n",
        "    const LIMIT: u32 = 5;\n",
        "    fn spawn() -> Self { Point { x: 0, y: 0 } }\n",
        "}\n",
        "impl Point {\n",
        "    pub const ORIGIN: Self = Point { x: 0, y: 0 };\n",
        "    pub fn scale(&self, factor: i32) -> Point { Point { x: self.x * factor, y: self.y } }\n",
        "}\n",
        "pub async fn async_fn() -> Point { Point::ORIGIN }\n",
        "pub async fn wait() {\n",
        "    let _r = async_fn().await;\n",
        "}\n",
        "pub fn probe() {\n",
        "    let mut q = Point { x: 0, y: 1 };\n",
        "    q.x = 9;\n",
        "    q.x += 3;\n",
        "    let _rd = q.x;\n",
        "    let _ufcs = <Point as Source>::LIMIT;\n",
        "    let _p = Point::ORIGIN;\n",
        "    let _kw = 1;\n",
        "}\n",
    );
    let lib_path = ws.join("src/lib.rs");
    fs::write(&lib_path, lib_src).unwrap();

    let world_path = tmp.0.join("world.ridx");
    let shards_dir = tmp.0.join("shards");
    rsym_index::index_workspace(&rsym_index::IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: shards_dir.clone(),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();

    let (client_conn, server_conn) = Connection::memory();
    let cfg = LspConfig {
        manifest_path: Some(ws.join("Cargo.toml")),
        world_path: Some(world_path),
        shards_dir: Some(shards_dir),
        include_std: false,
        diagnostics: false,
        threads: 2,
        isolate_indexer: false,
        ..LspConfig::default()
    };
    let srv = std::thread::spawn(move || {
        rsym_lsp::run_with_connection(&server_conn, cfg).expect("run_with_connection");
    });

    let root_uri = Url::from_file_path(&ws).unwrap().to_string();
    let lib_uri = Url::from_file_path(&lib_path).unwrap().to_string();
    let _ = send_req(
        &client_conn,
        1,
        "initialize",
        json!({ "rootUri": root_uri, "capabilities": {} }),
    );
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({ "textDocument": { "uri": lib_uri, "languageId": "rust", "version": 1, "text": lib_src } }),
        )))
        .unwrap();

    // 1. `.await` completion on async fn call inside `async fn wait()`.
    // Line 18: `    let _r = async_fn().await;` -> col 24 right after `.`
    let comp_await = send_req(
        &client_conn,
        2,
        "textDocument/completion",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 18, "character": 26 } }),
    );
    let await_labels: Vec<&str> = comp_await["items"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|i| i["label"].as_str())
        .collect();
    assert!(
        await_labels.contains(&"await"),
        "expected .await in async fn dot completion: {await_labels:?}"
    );

    // 2. UFCS `<Point as Source>::|` -> `Output`, `LIMIT`, `spawn`.
    // Line 25: `    let _ufcs = <Point as Source>::LIMIT;` -> col 35 right after `::`
    let comp_ufcs = send_req(
        &client_conn,
        3,
        "textDocument/completion",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 25, "character": 35 } }),
    );
    let ufcs_labels: Vec<&str> = comp_ufcs["items"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|i| i["label"].as_str())
        .collect();
    assert!(
        ufcs_labels.contains(&"LIMIT")
            && ufcs_labels.contains(&"Output")
            && ufcs_labels.contains(&"spawn"),
        "expected UFCS Source assoc items: {ufcs_labels:?}"
    );

    // 3. `Point::|` includes BOTH inherent (`ORIGIN`, `scale`) AND in-scope trait (`LIMIT`, `spawn`)!
    // Line 26: `    let _p = Point::ORIGIN;` -> col 20 right after `::`
    let comp_point = send_req(
        &client_conn,
        4,
        "textDocument/completion",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 26, "character": 20 } }),
    );
    let point_labels: Vec<&str> = comp_point["items"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|i| i["label"].as_str())
        .collect();
    assert!(
        point_labels.contains(&"ORIGIN")
            && point_labels.contains(&"scale")
            && point_labels.contains(&"LIMIT")
            && point_labels.contains(&"spawn"),
        "expected inherent + trait assoc items on Point::: {point_labels:?}"
    );

    // 4. Keyword completion (`ret` -> `return` kind=14).
    let dirty_kw = lib_src.replace("let _kw = 1;", "ret");
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didChange".to_owned(),
            json!({
                "textDocument": { "uri": lib_uri, "version": 2 },
                "contentChanges": [{ "text": dirty_kw }]
            }),
        )))
        .unwrap();
    let comp_ret = send_req(
        &client_conn,
        5,
        "textDocument/completion",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 27, "character": 7 } }),
    );
    assert!(
        comp_ret["items"]
            .as_array()
            .unwrap()
            .iter()
            .any(|i| i["label"] == "return" && i["kind"] == 14),
        "expected keyword `return` (kind=14): {comp_ret}"
    );

    // 5. Field write `documentHighlight` (`q.x = 9` & `q.x += 3` -> Write=3; `let _rd = q.x` -> Read=2).
    // Line 22: `    q.x = 9;` -> `x` at col 6
    let hl_x = send_req(
        &client_conn,
        6,
        "textDocument/documentHighlight",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 22, "character": 6 } }),
    );
    let hl_arr = hl_x.as_array().unwrap();
    assert!(
        hl_arr
            .iter()
            .any(|h| h["range"]["start"]["line"] == 22 && h["kind"] == 3),
        "q.x = 9 must be Write (3): {hl_arr:?}"
    );
    assert!(
        hl_arr
            .iter()
            .any(|h| h["range"]["start"]["line"] == 23 && h["kind"] == 3),
        "q.x += 3 must be Write (3): {hl_arr:?}"
    );
    assert!(
        hl_arr
            .iter()
            .any(|h| h["range"]["start"]["line"] == 24 && h["kind"] == 2),
        "let _rd = q.x must be Read (2): {hl_arr:?}"
    );

    // 6. `workspace/symbol` camelCase (`NE`), subsequence (`NtwkEvt`, `scle`),
    //    case-insensitive (`Origin`), qualified (`foo::helper`), containerName (`Point`),
    //    invalid query (`Point #`), and live DirtyOverlay symbol (`pending_unsaved`).
    let sym_ne = send_req(
        &client_conn,
        7,
        "workspace/symbol",
        json!({ "query": "NE" }),
    );
    let ne_names: Vec<&str> = sym_ne
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|s| s["name"].as_str())
        .collect();
    assert_eq!(
        ne_names,
        vec!["NearEdge", "NetEngine", "NetworkEntry", "NetworkEvent"],
        "sym_ne={ne_names:?}"
    );
    let sym_ntwk = send_req(
        &client_conn,
        8,
        "workspace/symbol",
        json!({ "query": "NtwkEvt" }),
    );
    assert_eq!(
        sym_ntwk[0]["name"],
        json!("NetworkEvent"),
        "sym_ntwk={sym_ntwk}"
    );
    let sym_scle = send_req(
        &client_conn,
        9,
        "workspace/symbol",
        json!({ "query": "scle" }),
    );
    assert_eq!(sym_scle[0]["name"], json!("scale"), "sym_scle={sym_scle}");
    assert_eq!(
        sym_scle[0]["containerName"],
        json!("Point"),
        "scale containerName must be Point: {sym_scle}"
    );
    let sym_orig = send_req(
        &client_conn,
        10,
        "workspace/symbol",
        json!({ "query": "Origin" }),
    );
    assert_eq!(sym_orig[0]["name"], json!("ORIGIN"), "sym_orig={sym_orig}");
    let sym_qual = send_req(
        &client_conn,
        11,
        "workspace/symbol",
        json!({ "query": "foo::helper" }),
    );
    assert_eq!(sym_qual.as_array().unwrap().len(), 1, "sym_qual={sym_qual}");
    assert_eq!(sym_qual[0]["name"], json!("helper"));
    let sym_bad = send_req(
        &client_conn,
        12,
        "workspace/symbol",
        json!({ "query": "Point #" }),
    );
    assert_eq!(sym_bad.as_array().unwrap().len(), 0, "sym_bad={sym_bad}");

    // Dirty overlay symbol appears immediately in workspace/symbol!
    let dirty_sym = format!("{lib_src}\npub fn pending_unsaved() -> i32 {{ 42 }}\n");
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didChange".to_owned(),
            json!({
                "textDocument": { "uri": lib_uri, "version": 3 },
                "contentChanges": [{ "text": dirty_sym }]
            }),
        )))
        .unwrap();
    let sym_dirty = send_req(
        &client_conn,
        13,
        "workspace/symbol",
        json!({ "query": "pending_unsaved" }),
    );
    assert_eq!(
        sym_dirty[0]["name"],
        json!("pending_unsaved"),
        "expected dirty overlay symbol in workspace/symbol: {sym_dirty}"
    );

    let _ = send_req(&client_conn, 14, "shutdown", Value::Null);
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "exit".to_owned(),
            Value::Null,
        )))
        .unwrap();
    srv.join().unwrap();
}

#[test]
fn inlay_resolve_outline_nested_hover_and_ops() {
    let tmp = TempDir::new("lsp-inlay-nested-hover-ops");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"a1116_demo\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("src/foo.rs"),
        "//! Module foo inner doc.\npub fn helper() -> i32 { 1 }\n",
    )
    .unwrap();
    let lib_src = concat!(
        "//! Crate root. See [Point] and [foo::helper].\n",
        "pub mod foo;\n",
        "pub struct Point { pub x: i32, pub y: i32 }\n",
        "pub trait Measure {\n",
        "    /// Measure with an **offset**.\n",
        "    fn measure(&self, offset: i32) -> i32;\n",
        "}\n",
        "impl Measure for Point {\n",
        "    fn measure(&self, offset: i32) -> i32 { self.x + offset }\n",
        "}\n",
        "impl Point {\n",
        "    pub fn scale(&self, factor: i32) -> Point { Point { x: self.x * factor, y: self.y } }\n",
        "}\n",
        "pub enum Msg { Text { value: String }, Stop }\n",
        "pub fn make(horizontal: i32, vertical: i32) -> Point { Point { x: horizontal, y: vertical } }\n",
        "pub fn caller(param: i32) -> i32 {\n",
        "    fn nested(n: i32) -> i32 { n + 1 }\n",
        "    let f = |a: i32| a + 1;\n",
        "    let p = make(1, 2);\n",
        "    let _m = p.measure(3);\n",
        "    let _t = Msg::Text { value: String::new() };\n",
        "    let _s = p.scale(2)\n",
        "        .scale(3);\n",
        "    f(param) + nested(param)\n",
        "}\n",
    );
    let lib_path = ws.join("src/lib.rs");
    fs::write(&lib_path, lib_src).unwrap();

    let world_path = tmp.0.join("world.ridx");
    let shards_dir = tmp.0.join("shards");
    rsym_index::index_workspace(&rsym_index::IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: shards_dir.clone(),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();

    let (client_conn, server_conn) = Connection::memory();
    let cfg = LspConfig {
        manifest_path: Some(ws.join("Cargo.toml")),
        world_path: Some(world_path),
        shards_dir: Some(shards_dir),
        include_std: false,
        diagnostics: false,
        threads: 2,
        isolate_indexer: false,
        ..LspConfig::default()
    };
    let srv = std::thread::spawn(move || {
        rsym_lsp::run_with_connection(&server_conn, cfg).expect("run_with_connection");
    });

    let root_uri = Url::from_file_path(&ws).unwrap().to_string();
    let lib_uri = Url::from_file_path(&lib_path).unwrap().to_string();
    let init = send_req(
        &client_conn,
        1,
        "initialize",
        json!({
            "rootUri": root_uri,
            "initializationOptions": { "inlayHints": { "parameterNames": true } },
            "capabilities": {
                "textDocument": {
                    "inlayHint": { "resolveSupport": { "properties": ["label.location"] } }
                }
            }
        }),
    );
    assert_eq!(
        init.pointer("/capabilities/inlayHintProvider"),
        Some(&json!({ "resolveProvider": true })),
        "init={init}"
    );
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({ "textDocument": { "uri": lib_uri, "languageId": "rust", "version": 1, "text": lib_src } }),
        )))
        .unwrap();

    // 1. `inlayHint` emits type hints + param hints + multi-line chaining hint, AND `inlayHint/resolve` attaches location!
    let hints = send_req(
        &client_conn,
        2,
        "textDocument/inlayHint",
        json!({
            "textDocument": { "uri": lib_uri },
            "range": { "start": { "line": 15, "character": 0 }, "end": { "line": 25, "character": 0 } }
        }),
    );
    let hint_arr = hints.as_array().unwrap();
    // Every hint has boolean paddingLeft & paddingRight.
    assert!(
        hint_arr
            .iter()
            .all(|h| h["paddingLeft"].is_boolean() && h["paddingRight"].is_boolean()),
        "hints={hint_arr:?}"
    );
    // Multi-line chaining hint on line 21 (`let _s = p.scale(2)`) has `paddingLeft == true`!
    assert!(
        hint_arr
            .iter()
            .any(|h| h["position"]["line"] == 21 && h["paddingLeft"] == true),
        "expected multi-line chaining hint on line 21: {hint_arr:?}"
    );
    let point_hint = hint_arr
        .iter()
        .find(|h| h["label"] == ": Point")
        .expect("type hint `: Point`")
        .clone();
    let resolved_hint = send_req(&client_conn, 3, "inlayHint/resolve", point_hint);
    let parts = resolved_hint["label"]
        .as_array()
        .expect("resolved label parts");
    assert!(
        parts
            .iter()
            .any(|p| p["value"] == "Point" && p["location"]["range"]["start"]["line"] == 2),
        "resolved type inlay hint must link to struct Point: {resolved_hint}"
    );
    let param_hint = hint_arr
        .iter()
        .find(|h| h["label"] == "horizontal:")
        .expect("param hint `horizontal:`")
        .clone();
    let resolved_param = send_req(&client_conn, 4, "inlayHint/resolve", param_hint);
    assert!(
        resolved_param["label"]
            .as_array()
            .unwrap()
            .iter()
            .any(|p| p["value"] == "horizontal" && p["location"]["range"]["start"]["line"] == 14),
        "resolved param inlay hint must link to horizontal param: {resolved_param}"
    );

    // 2. Outline includes nested `fn nested` under `caller` (clean == dirty),
    //    `prepareCallHierarchy` rejects `let f = |...|` closure decl, and accepts `fn nested`!
    let outline_clean = send_req(
        &client_conn,
        5,
        "textDocument/documentSymbol",
        json!({ "textDocument": { "uri": lib_uri } }),
    );
    let caller_sym = outline_clean
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["name"] == "caller")
        .expect("caller outline symbol");
    assert!(
        caller_sym["children"]
            .as_array()
            .unwrap()
            .iter()
            .any(|c| c["name"] == "nested"),
        "caller outline must include nested fn: {caller_sym}"
    );
    // Line 17: `    let f = |a: i32| a + 1;` -> `f` at col 8 must return null (NOT caller!)
    let ch_closure = send_req(
        &client_conn,
        6,
        "textDocument/prepareCallHierarchy",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 17, "character": 8 } }),
    );
    assert!(
        ch_closure.is_null(),
        "closure local binding must not return caller in prepareCallHierarchy: {ch_closure}"
    );
    // Line 16: `    fn nested(n: i32) -> i32 { n + 1 }` -> `nested` at col 8
    let ch_nested = send_req(
        &client_conn,
        7,
        "textDocument/prepareCallHierarchy",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 16, "character": 8 } }),
    );
    assert_eq!(
        ch_nested[0]["name"],
        json!("nested"),
        "ch_nested={ch_nested}"
    );

    // 3. Trait doc fallback, struct variant fields, param vs let, primitive hover,
    //    module `//!` inner doc, intra-doc links, and `experimental/hoverRange`!
    // Line 19: `    let _m = p.measure(3);` -> `measure` at col 16 inherits trait doc!
    let hover_trait_m = send_req(
        &client_conn,
        8,
        "textDocument/hover",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 19, "character": 16 } }),
    );
    assert!(
        hover_trait_m
            .pointer("/contents/value")
            .and_then(Value::as_str)
            .unwrap_or("")
            .contains("Measure with an **offset**."),
        "concrete trait impl method must fall back to trait doc: {hover_trait_m}"
    );
    // Line 20: `    let _t = Msg::Text { value: String::new() };` -> `Text` at col 19 shows field!
    let hover_variant = send_req(
        &client_conn,
        9,
        "textDocument/hover",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 20, "character": 19 } }),
    );
    assert!(
        hover_variant
            .pointer("/contents/value")
            .and_then(Value::as_str)
            .unwrap_or("")
            .contains("value: String"),
        "struct variant hover must expand fields: {hover_variant}"
    );
    // Line 15: `pub fn caller(param: i32) -> i32 {` -> `param` at col 15 -> `param: i32` (not `let param`)
    let hover_param = send_req(
        &client_conn,
        10,
        "textDocument/hover",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 15, "character": 15 } }),
    );
    let p_md = hover_param
        .pointer("/contents/value")
        .and_then(Value::as_str)
        .unwrap_or("");
    assert!(
        p_md.contains("param: i32") && !p_md.contains("let param"),
        "param hover must omit `let`: {hover_param}"
    );
    // Line 15: `i32` at col 22 -> builtin primitive hover!
    let hover_prim = send_req(
        &client_conn,
        11,
        "textDocument/hover",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 15, "character": 22 } }),
    );
    assert!(
        hover_prim
            .pointer("/contents/value")
            .and_then(Value::as_str)
            .unwrap_or("")
            .contains("i32"),
        "primitive i32 hover: {hover_prim}"
    );
    // Line 1: `pub mod foo;` -> `foo` at col 9 shows `Module foo inner doc.` from `foo.rs`!
    let hover_mod = send_req(
        &client_conn,
        12,
        "textDocument/hover",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 1, "character": 9 } }),
    );
    assert!(
        hover_mod
            .pointer("/contents/value")
            .and_then(Value::as_str)
            .unwrap_or("")
            .contains("Module foo inner doc."),
        "mod hover must include target file //! inner doc: {hover_mod}"
    );
    // Line 0: `//! Crate root. See [Point] and [foo::helper].` -> `[Point]` at col 22!
    let def_doc = send_req(
        &client_conn,
        13,
        "textDocument/definition",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 0, "character": 22 } }),
    );
    assert_eq!(
        def_doc[0]["range"]["start"]["line"],
        json!(2),
        "intra-doc link [Point] must jump to struct Point: {def_doc}"
    );
    // Range hover (`experimental/hoverRange`) over `make(1, 2)` on line 18 (cols 12..22) -> `Point`!
    let hover_range = send_req(
        &client_conn,
        14,
        "textDocument/hover",
        json!({
            "textDocument": { "uri": lib_uri },
            "position": {
                "start": { "line": 18, "character": 12 },
                "end": { "line": 18, "character": 22 }
            }
        }),
    );
    assert!(
        hover_range
            .pointer("/contents/value")
            .and_then(Value::as_str)
            .unwrap_or("")
            .contains("Point"),
        "range hover over make(1, 2) must infer Point: {hover_range}"
    );

    let _ = send_req(&client_conn, 15, "shutdown", Value::Null);
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "exit".to_owned(),
            Value::Null,
        )))
        .unwrap();
    srv.join().unwrap();
}

#[test]
fn lightweight_editor_capabilities_and_extensions() {
    let tmp = TempDir::new("lsp-editor-ext");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("app/src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[workspace]\nmembers = [\"app\"]\nresolver = \"2\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("app/Cargo.toml"),
        "[package]\nname = \"app\"\nversion = \"0.2.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    let foo_src = concat!(
        "//! Submodule.\n",
        "pub fn helper() -> i32 { 1 }\n",
        "pub mod child {\n",
        "    pub fn upward() -> i32 { super::helper() }\n",
        "}\n",
    );
    let lib_src = concat!(
        "pub mod foo;\n",
        "use std::fmt;\n",
        "use std::io;\n",
        "pub struct Point { pub x: i32 }\n",
        "impl Point {\n",
        "    pub fn scale(&self, f: i32) -> Point {\n",
        "        Point { x: self.x * f }\n",
        "    }\n",
        "}\n",
        "pub fn demo(p: Point) -> Point {\n",
        "    p.scale(2)\n",
        "}\n",
    );
    let lib_path = ws.join("app/src/lib.rs");
    let foo_path = ws.join("app/src/foo.rs");
    fs::write(&lib_path, lib_src).unwrap();
    fs::write(&foo_path, foo_src).unwrap();

    let world_path = tmp.0.join("world.ridx");
    let shards_dir = tmp.0.join("shards");
    rsym_index::index_workspace(&rsym_index::IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: shards_dir.clone(),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();

    let (client_conn, server_conn) = Connection::memory();
    let cfg = LspConfig {
        manifest_path: Some(ws.join("Cargo.toml")),
        world_path: Some(world_path),
        shards_dir: Some(shards_dir),
        include_std: false,
        diagnostics: false,
        threads: 2,
        isolate_indexer: false,
        ..LspConfig::default()
    };
    let srv = std::thread::spawn(move || {
        rsym_lsp::run_with_connection(&server_conn, cfg).expect("run_with_connection");
    });

    let root_uri = Url::from_file_path(&ws).unwrap().to_string();
    let lib_uri = Url::from_file_path(&lib_path).unwrap().to_string();
    let foo_uri = Url::from_file_path(&foo_path).unwrap().to_string();
    let init = send_req(
        &client_conn,
        1,
        "initialize",
        json!({ "rootUri": root_uri, "capabilities": {} }),
    );
    assert_eq!(
        init.pointer("/capabilities/foldingRangeProvider"),
        Some(&json!(true))
    );
    assert_eq!(
        init.pointer("/capabilities/selectionRangeProvider"),
        Some(&json!(true))
    );
    assert_eq!(
        init.pointer("/capabilities/experimental/hoverRange"),
        Some(&json!(true))
    );
    assert_eq!(
        init.pointer("/capabilities/experimental/matchingBrace"),
        Some(&json!(true))
    );
    assert_eq!(
        init.pointer("/capabilities/experimental/parentModule"),
        Some(&json!(true))
    );
    assert_eq!(
        init.pointer("/capabilities/experimental/childModules"),
        Some(&json!(true))
    );
    assert_eq!(
        init.pointer("/capabilities/experimental/openCargoToml"),
        Some(&json!(true))
    );
    assert_eq!(
        init.pointer("/capabilities/experimental/externalDocs"),
        Some(&json!(true))
    );
    assert_eq!(
        init.pointer("/capabilities/codeLensProvider/resolveProvider"),
        Some(&json!(true))
    );
    assert_eq!(
        init.pointer("/capabilities/codeActionProvider/resolveProvider"),
        Some(&json!(true))
    );
    assert_eq!(
        init.pointer("/capabilities/experimental/runnables"),
        Some(&json!(true))
    );

    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();
    for (uri, txt) in [(&lib_uri, lib_src), (&foo_uri, foo_src)] {
        client_conn
            .sender
            .send(Message::Notification(Notification::new(
                "textDocument/didOpen".to_owned(),
                json!({ "textDocument": { "uri": uri, "languageId": "rust", "version": 1, "text": txt } }),
            )))
            .unwrap();
    }

    // 1. foldingRange (includes `imports` fold on lines 1..2 + block folds)
    let folds = send_req(
        &client_conn,
        2,
        "textDocument/foldingRange",
        json!({ "textDocument": { "uri": lib_uri } }),
    );
    let fold_arr = folds.as_array().unwrap();
    assert!(
        fold_arr
            .iter()
            .any(|f| f["kind"] == "imports" && f["startLine"] == 1 && f["endLine"] == 2),
        "expected imports folding range on lines 1..2: {fold_arr:?}"
    );
    assert!(
        fold_arr.len() >= 4,
        "expected block folds too: {fold_arr:?}"
    );

    // 2. selectionRange (nested chain growing outward to whole file)
    let sels = send_req(
        &client_conn,
        3,
        "textDocument/selectionRange",
        json!({
            "textDocument": { "uri": lib_uri },
            "positions": [{ "line": 10, "character": 8 }]
        }),
    );
    let mut depth = 0usize;
    let mut cur = &sels[0];
    while cur.is_object() {
        depth += 1;
        cur = &cur["parent"];
    }
    assert!(
        depth >= 4,
        "expected multi-level selectionRange chain: {sels}"
    );

    // 3. experimental/matchingBrace (`impl Point {` on line 4 col 11 -> `}` on line 8 col 0)
    let brace = send_req(
        &client_conn,
        4,
        "experimental/matchingBrace",
        json!({
            "textDocument": { "uri": lib_uri },
            "positions": [{ "line": 4, "character": 11 }]
        }),
    );
    assert_eq!(
        brace[0],
        json!({ "line": 8, "character": 0 }),
        "brace={brace}"
    );

    // 4. experimental/parentModule (out-of-line foo.rs -> lib.rs `mod foo;`, inline `child` -> `mod child`)
    let parent_file = send_req(
        &client_conn,
        5,
        "experimental/parentModule",
        json!({ "textDocument": { "uri": foo_uri }, "position": { "line": 1, "character": 8 } }),
    );
    assert_eq!(
        parent_file[0]["uri"],
        json!(lib_uri),
        "parent_file={parent_file}"
    );
    assert_eq!(parent_file[0]["range"]["start"]["line"], json!(0));
    let parent_inline = send_req(
        &client_conn,
        6,
        "experimental/parentModule",
        json!({ "textDocument": { "uri": foo_uri }, "position": { "line": 3, "character": 12 } }),
    );
    assert_eq!(
        parent_inline[0]["uri"],
        json!(foo_uri),
        "parent_inline={parent_inline}"
    );
    assert_eq!(parent_inline[0]["range"]["start"]["line"], json!(2));

    // 5. experimental/childModules (on `mod foo;` in lib.rs -> `child` in foo.rs)
    let children = send_req(
        &client_conn,
        7,
        "experimental/childModules",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 0, "character": 9 } }),
    );
    assert_eq!(children[0]["uri"], json!(foo_uri), "children={children}");
    assert_eq!(children[0]["range"]["start"]["line"], json!(2));

    // 6. experimental/openCargoToml -> `app/Cargo.toml` (package manifest, NOT virtual workspace root!)
    let cargo = send_req(
        &client_conn,
        8,
        "experimental/openCargoToml",
        json!({ "textDocument": { "uri": lib_uri } }),
    );
    assert!(
        cargo["uri"]
            .as_str()
            .unwrap_or("")
            .ends_with("/app/Cargo.toml"),
        "expected package app/Cargo.toml: {cargo}"
    );

    // 7. experimental/externalDocs on `p.scale(2)` -> `https://docs.rs/app/0.2.0/app/struct.Point.html#method.scale`
    let ext = send_req(
        &client_conn,
        9,
        "experimental/externalDocs",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 10, "character": 8 } }),
    );
    assert_eq!(
        ext["web"],
        json!("https://docs.rs/app/0.2.0/app/struct.Point.html#method.scale"),
        "ext={ext}"
    );

    let _ = send_req(&client_conn, 10, "shutdown", Value::Null);
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "exit".to_owned(),
            Value::Null,
        )))
        .unwrap();
    srv.join().unwrap();
}

#[test]
fn local_vec_shadow_nested_fn_closure_point_output_and_dirty_derive() {
    let dir = TempDir::new("rsym_local_vec_nested");
    let ws = dir.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"local_vec_nested\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    let lib_src = r#"pub trait Source {
    type Output;
    const LIMIT: u32;
}

#[derive(Clone, Copy)]
pub struct Point {
    pub x: i32,
}

impl Source for Point {
    type Output = i32;
    const LIMIT: u32 = 4;
}

impl Point {
    pub const ORIGIN: Self = Point { x: 0 };
    pub fn scale(&self, k: i32) -> Point { Point { x: self.x * k } }
}

pub struct Vec;
pub struct Cursor;
impl Vec {
    pub fn into_iter(self) -> Cursor { Cursor }
}
impl Cursor {
    pub fn next(&mut self) -> Option<u8> { Some(7) }
}
pub fn shadow(v: Vec) -> Option<u8> {
    v.into_iter().next()
}

pub fn outer(n: i32) -> i32 {
    fn nested(x: i32) -> i32 { x + 1 }
    nested(n)
}

pub fn probe(p: Point) -> Point {
    let src = Point::ORIGIN;
    let _ = <Point as Source>::LIMIT;
    p.scale(src.x)
}
"#;
    let lib_p = ws.join("src/lib.rs");
    fs::write(&lib_p, lib_src).unwrap();

    let world_path = dir.0.join("world.ridx");
    let shards_dir = dir.0.join("shards");
    rsym_index::index_workspace(&rsym_index::IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: shards_dir.clone(),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();

    let (client_conn, server_conn) = Connection::memory();
    let cfg = LspConfig {
        manifest_path: Some(ws.join("Cargo.toml")),
        world_path: Some(world_path),
        shards_dir: Some(shards_dir),
        include_std: false,
        diagnostics: false,
        threads: 2,
        isolate_indexer: false,
        ..LspConfig::default()
    };
    let srv = std::thread::spawn(move || {
        rsym_lsp::run_with_connection(&server_conn, cfg).expect("run_with_connection");
    });

    let root_uri = Url::from_file_path(&ws).unwrap().to_string();
    let uri = Url::from_file_path(&lib_p).unwrap().to_string();
    let _ = send_req(
        &client_conn,
        1,
        "initialize",
        json!({
            "rootUri": root_uri,
            "capabilities": {
                "textDocument": {
                    "definition": { "linkSupport": true },
                    "completion": { "completionItem": { "snippetSupport": true, "labelDetailsSupport": true } }
                }
            }
        }),
    );
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({ "textDocument": { "uri": uri, "languageId": "rust", "version": 1, "text": lib_src } }),
        )))
        .unwrap();

    let pos_of = |text: &str, needle: &str, sub: &str| -> (u32, u32) {
        let base = text.find(needle).unwrap();
        let off = base + needle.find(sub).unwrap();
        let line = text[..off].bytes().filter(|&b| b == b'\n').count() as u32;
        let col = text[..off]
            .rsplit('\n')
            .next()
            .unwrap()
            .encode_utf16()
            .count() as u32;
        (line, col)
    };
    let mut rid = 2i32;
    let mut next_id = || {
        let id = rid;
        rid += 1;
        id
    };

    // 1. Local `struct Vec;` MUST resolve `v.into_iter().next()` to local `Cursor::next`!
    let (nl, nc) = pos_of(lib_src, "v.into_iter().next()", "next");
    let def_next = send_req(
        &client_conn,
        next_id(),
        "textDocument/definition",
        json!({ "textDocument": { "uri": uri }, "position": { "line": nl, "character": nc } }),
    );
    let links = def_next.as_array().unwrap();
    assert_eq!(
        links.len(),
        1,
        "local Vec::into_iter().next() def: {def_next}"
    );
    assert!(
        links[0]["targetUri"]
            .as_str()
            .unwrap()
            .ends_with("src/lib.rs"),
        "local Vec MUST jump to Cursor::next in src/lib.rs: {def_next}"
    );
    let (cl, _) = pos_of(lib_src, "pub fn next(&mut self)", "next");
    assert_eq!(links[0]["targetSelectionRange"]["start"]["line"], cl);

    // 2. Nested `fn nested` complete closure at BOTH decl and call!
    for (needle, sub) in [("fn nested(x: i32)", "nested"), ("nested(n)", "nested")] {
        let (gl, gc) = pos_of(lib_src, needle, sub);
        let refs = send_req(
            &client_conn,
            next_id(),
            "textDocument/references",
            json!({
                "textDocument": { "uri": uri },
                "position": { "line": gl, "character": gc },
                "context": { "includeDeclaration": true }
            }),
        );
        assert_eq!(
            refs.as_array().map(Vec::len),
            Some(2),
            "nested fn refs at {needle}: {refs}"
        );
        let hl = send_req(
            &client_conn,
            next_id(),
            "textDocument/documentHighlight",
            json!({ "textDocument": { "uri": uri }, "position": { "line": gl, "character": gc } }),
        );
        assert_eq!(
            hl.as_array().map(Vec::len),
            Some(2),
            "nested fn highlights at {needle}: {hl}"
        );
        let prep = send_req(
            &client_conn,
            next_id(),
            "textDocument/prepareCallHierarchy",
            json!({ "textDocument": { "uri": uri }, "position": { "line": gl, "character": gc } }),
        );
        let item = prep[0].clone();
        assert_eq!(item["name"], "nested");
        assert!(
            !item["detail"].as_str().unwrap_or("").contains('{'),
            "nested detail must not include fn body: {item}"
        );
        let inc = send_req(
            &client_conn,
            next_id(),
            "callHierarchy/incomingCalls",
            json!({ "item": item }),
        );
        let inc_arr = inc.as_array().unwrap();
        assert_eq!(inc_arr.len(), 1, "nested incomingCalls at {needle}: {inc}");
        assert_eq!(inc_arr[0]["from"]["name"], "outer");
    }
    let (ol, oc) = pos_of(lib_src, "pub fn outer(n: i32)", "outer");
    let prep_outer = send_req(
        &client_conn,
        next_id(),
        "textDocument/prepareCallHierarchy",
        json!({ "textDocument": { "uri": uri }, "position": { "line": ol, "character": oc } }),
    );
    let out_outer = send_req(
        &client_conn,
        next_id(),
        "callHierarchy/outgoingCalls",
        json!({ "item": prep_outer[0] }),
    );
    let out_names: Vec<&str> = out_outer
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|c| c["to"]["name"].as_str())
        .collect();
    assert!(
        out_names.contains(&"nested"),
        "outer outgoingCalls must include nested: {out_outer}"
    );

    // 3. Value position `Point::|` omits `Output` (E0599), UFCS `<Point as Source>::|` keeps `Output`!
    let (pl, pc) = pos_of(lib_src, "Point::ORIGIN", "ORIGIN");
    let comp_val = send_req(
        &client_conn,
        next_id(),
        "textDocument/completion",
        json!({ "textDocument": { "uri": uri }, "position": { "line": pl, "character": pc } }),
    );
    let val_labels: Vec<&str> = comp_val["items"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|i| i["label"].as_str())
        .collect();
    assert!(val_labels.contains(&"ORIGIN"), "val labels: {val_labels:?}");
    assert!(
        !val_labels.contains(&"Output"),
        "value position Point:: must NOT emit associated type Output (E0599): {val_labels:?}"
    );
    let (ul, uc) = pos_of(lib_src, "<Point as Source>::LIMIT", "LIMIT");
    let comp_ufcs = send_req(
        &client_conn,
        next_id(),
        "textDocument/completion",
        json!({ "textDocument": { "uri": uri }, "position": { "line": ul, "character": uc } }),
    );
    let ufcs_labels: Vec<&str> = comp_ufcs["items"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|i| i["label"].as_str())
        .collect();
    assert!(
        ufcs_labels.contains(&"Output"),
        "UFCS <Point as Source>:: must keep Output: {ufcs_labels:?}"
    );

    // 4. `let src = Point::ORIGIN;` inlay hint shows `: Point` (NOT `: Self`)!
    let hints = send_req(
        &client_conn,
        next_id(),
        "textDocument/inlayHint",
        json!({
            "textDocument": { "uri": uri },
            "range": { "start": { "line": 0, "character": 0 }, "end": { "line": 45, "character": 0 } }
        }),
    );
    let src_hint = hints
        .as_array()
        .unwrap()
        .iter()
        .find(|h| h["position"]["line"] == pl)
        .expect("inlay hint on `let src = Point::ORIGIN`");
    assert_eq!(
        src_hint["label"], ": Point",
        "associated const Self must substitute to Point: {src_hint}"
    );

    let _ = send_req(&client_conn, next_id(), "shutdown", Value::Null);
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "exit".to_owned(),
            Value::Null,
        )))
        .unwrap();
    srv.join().unwrap();
}

#[test]
fn multi_client_unsaved_new_cfg_expr_isolated_after_second_client_overwrites_plan_e2e() {
    let tmp = TempDir::new("multi-client-cfg-repro");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        r#"[package]
name = "multi_cfg_repro"
version = "0.1.0"
edition = "2024"

[features]
default = ["regular"]
regular = []
extra = []
"#,
    )
    .unwrap();
    let lib_path = ws.join("src/lib.rs");
    let disk_src = r#"#[cfg(feature = "regular")]
pub fn regular_only() {}

#[cfg(feature = "extra")]
pub fn extra_only() {}
"#;
    fs::write(&lib_path, disk_src).unwrap();

    let world_path = ws.join(".rsym").join("world.ridx");
    let shards_dir = tmp.0.join("shards");
    let root_uri = Url::from_file_path(&ws).unwrap().to_string();
    let lib_uri = Url::from_file_path(&lib_path).unwrap().to_string();

    // Pre-index with Client A's default features (`regular` enabled, `extra` disabled).
    rsym_index::index_workspace(&rsym_index::IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: shards_dir.clone(),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        cargo_cfg: rsym_index::CargoConfig::default(),
    })
    .expect("index for client A");

    let flatten = |val: &Value| -> Vec<String> {
        let mut out = Vec::new();
        if let Some(arr) = val.as_array() {
            for x in arr {
                if let Some(n) = x["name"].as_str() {
                    out.push(n.to_owned());
                }
            }
        }
        out
    };

    // 1. Start Client A (default features) and query CLEAN `lib.rs` (NO dirty edits yet!).
    let (srv_a_conn, cli_a_conn) = Connection::memory();
    let cfg_a = LspConfig {
        manifest_path: Some(ws.join("Cargo.toml")),
        world_path: Some(world_path.clone()),
        shards_dir: Some(shards_dir.clone()),
        include_std: false,
        diagnostics: false,
        threads: 2,
        isolate_indexer: false,
        ..LspConfig::default()
    };
    let srv_a = std::thread::spawn(move || {
        run_with_connection(&srv_a_conn, cfg_a).expect("client A lsp");
    });
    let _ = send_req(
        &cli_a_conn,
        1,
        "initialize",
        json!({ "rootUri": root_uri, "capabilities": {} }),
    );
    cli_a_conn
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();
    cli_a_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({ "textDocument": { "uri": lib_uri, "languageId": "rust", "version": 1, "text": disk_src } }),
        )))
        .unwrap();
    let a_clean = flatten(&send_req(
        &cli_a_conn,
        2,
        "textDocument/documentSymbol",
        json!({ "textDocument": { "uri": lib_uri } }),
    ));
    assert_eq!(a_clean, vec!["regular_only".to_owned()]);

    // 2. Start Client B (`--no-default-features --features extra`) on the SAME workspace + `world.ridx`,
    //    which re-indexes and overwrites `.rsym/world.ridx` + `.rsym/plan.json`!
    std::thread::sleep(std::time::Duration::from_millis(20));
    let (srv_b_conn, cli_b_conn) = Connection::memory();
    let cfg_b = LspConfig {
        manifest_path: Some(ws.join("Cargo.toml")),
        world_path: Some(world_path.clone()),
        shards_dir: Some(shards_dir.clone()),
        include_std: false,
        diagnostics: false,
        threads: 2,
        isolate_indexer: false,
        cargo_cfg: rsym_index::CargoConfig {
            target: None,
            features: vec!["extra".to_owned()],
            no_default_features: true,
            all_features: false,
        },
        ..LspConfig::default()
    };
    let srv_b = std::thread::spawn(move || {
        run_with_connection(&srv_b_conn, cfg_b).expect("client B lsp");
    });
    let _ = send_req(
        &cli_b_conn,
        1,
        "initialize",
        json!({ "rootUri": root_uri, "capabilities": {} }),
    );
    cli_b_conn
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();
    let mut b_ready = false;
    for attempt in 0..80 {
        let syms = flatten(&send_req(
            &cli_b_conn,
            10 + attempt,
            "textDocument/documentSymbol",
            json!({ "textDocument": { "uri": lib_uri } }),
        ));
        if syms == vec!["extra_only".to_owned()] {
            b_ready = true;
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(25));
    }
    assert!(
        b_ready,
        "Client B never finished indexing with extra feature"
    );

    // 3. NOW Client A edits `lib.rs` (unsaved!) adding a brand-new combined cfg expression:
    //    `#[cfg(all(feature = "regular", not(feature = "extra")))] pub fn edited_here() {}`
    //    Client A MUST evaluate it under Client A's OWN retained config (NOT Client B's plan.json!).
    let edited_src = format!(
        "{disk_src}\n#[cfg(all(feature = \"regular\", not(feature = \"extra\")))]\npub fn edited_here() {{}}\n\n#[cfg(all(feature = \"extra\", not(feature = \"regular\")))]\npub fn edited_for_b() {{}}\n"
    );
    cli_a_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didChange".to_owned(),
            json!({
                "textDocument": { "uri": lib_uri, "version": 2 },
                "contentChanges": [{ "text": edited_src }]
            }),
        )))
        .unwrap();
    let a_dirty = flatten(&send_req(
        &cli_a_conn,
        3,
        "textDocument/documentSymbol",
        json!({ "textDocument": { "uri": lib_uri } }),
    ));
    assert!(
        a_dirty.contains(&"regular_only".to_owned()) && a_dirty.contains(&"edited_here".to_owned()),
        "Client A must keep `edited_here` active even after Client B overwrote plan.json: {a_dirty:?}"
    );
    assert!(
        !a_dirty.contains(&"extra_only".to_owned())
            && !a_dirty.contains(&"edited_for_b".to_owned()),
        "Client A must NOT leak Client B's `extra` feature items: {a_dirty:?}"
    );

    // 4. Mirror check in Client B with the exact same unsaved buffer.
    cli_b_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({ "textDocument": { "uri": lib_uri, "languageId": "rust", "version": 1, "text": edited_src } }),
        )))
        .unwrap();
    let b_dirty = flatten(&send_req(
        &cli_b_conn,
        200,
        "textDocument/documentSymbol",
        json!({ "textDocument": { "uri": lib_uri } }),
    ));
    assert!(
        b_dirty.contains(&"extra_only".to_owned()) && b_dirty.contains(&"edited_for_b".to_owned()),
        "Client B must see extra_only and edited_for_b: {b_dirty:?}"
    );
    assert!(
        !b_dirty.contains(&"regular_only".to_owned())
            && !b_dirty.contains(&"edited_here".to_owned()),
        "Client B must hide Client A's regular items: {b_dirty:?}"
    );

    for (conn, srv) in [(cli_a_conn, srv_a), (cli_b_conn, srv_b)] {
        let _ = send_req(&conn, 999, "shutdown", Value::Null);
        conn.sender
            .send(Message::Notification(Notification::new(
                "exit".to_owned(),
                Value::Null,
            )))
            .unwrap();
        srv.join().unwrap();
    }
}

#[test]
fn lsp_completion_param_cfg_auto_import_fuzzy_and_postfix_e2e() {
    let tmp = TempDir::new("lsp-comp-round2");
    let ws = tmp.0.join("ws");
    let dep_dir = ws.join("ignore_like");
    let app_dir = ws.join("app");
    fs::create_dir_all(dep_dir.join("src")).unwrap();
    fs::create_dir_all(app_dir.join("src")).unwrap();

    fs::write(
        ws.join("Cargo.toml"),
        "[workspace]\nmembers = [\"ignore_like\", \"app\"]\nresolver = \"2\"\n",
    )
    .unwrap();
    fs::write(
        dep_dir.join("Cargo.toml"),
        "[package]\nname = \"ignore_like\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    fs::write(
        dep_dir.join("src/lib.rs"),
        "pub use crate::walk::WalkState;\nmod walk;\n",
    )
    .unwrap();
    fs::write(
        dep_dir.join("src/walk.rs"),
        "/// Walk control enum.\npub enum WalkState { Continue, Quit }\n",
    )
    .unwrap();

    fs::write(
        app_dir.join("Cargo.toml"),
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2024\"\n[dependencies]\nignore_like = { path = \"../ignore_like\" }\n",
    )
    .unwrap();
    let app_lib = app_dir.join("src/lib.rs");
    let disk_src = concat!(
        "use ignore_like::WalkState;\n\n",
        "pub struct HiArgs;\n",
        "impl HiArgs {\n",
        "    pub fn haystack_builder(&self) {}\n",
        "}\n",
        "pub fn search_parallel(\n",
        "    #[cfg(target_os = \"never_os\")] win_only: bool,\n",
        "    args: &HiArgs,\n",
        "    mode: u32,\n",
        ") {}\n",
        "pub fn run(args: &HiArgs) {\n",
        "    let _ = WalkState::Continue;\n",
        "    args.haystack_builder();\n",
        "}\n",
    );
    fs::write(&app_lib, disk_src).unwrap();

    let root_uri = Url::from_file_path(&ws).unwrap().to_string();
    let lib_uri = Url::from_file_path(&app_lib).unwrap().to_string();
    let (srv_conn, cli_conn) = Connection::memory();
    let cfg = LspConfig {
        manifest_path: Some(ws.join("Cargo.toml")),
        world_path: Some(tmp.0.join("world.ridx")),
        shards_dir: Some(tmp.0.join("shards")),
        include_std: false,
        diagnostics: false,
        threads: 2,
        isolate_indexer: false,
        ..LspConfig::default()
    };
    let srv = std::thread::spawn(move || {
        run_with_connection(&srv_conn, cfg).expect("lsp server run");
    });

    let _ = send_req(
        &cli_conn,
        1,
        "initialize",
        json!({
            "rootUri": root_uri,
            "capabilities": {
                "textDocument": {
                    "completion": {
                        "completionItem": {
                            "snippetSupport": true,
                            "labelDetailsSupport": true,
                            "resolveSupport": { "properties": ["documentation", "detail", "additionalTextEdits"] }
                        }
                    }
                }
            }
        }),
    );
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();

    // Wait for initial indexing to finish via a clean workspace/symbol probe.
    let mut ready = false;
    for attempt in 0..400 {
        let syms = send_req(
            &cli_conn,
            10 + attempt,
            "workspace/symbol",
            json!({ "query": "WalkState" }),
        );
        if syms.as_array().is_some_and(|a| !a.is_empty()) {
            ready = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(25));
    }
    assert!(
        ready,
        "initial background indexing did not finish within 10s"
    );

    // Unsaved edit: remove `use ignore_like::WalkState;`, trigger param-cfg snippet, auto-import, fuzzy, and postfix!
    let edited = concat!(
        "pub struct HiArgs;\n",
        "impl HiArgs {\n",
        "    pub fn haystack_builder(&self) {}\n",
        "}\n",
        "pub fn search_parallel(\n",
        "    #[cfg(target_os = \"never_os\")] win_only: bool,\n",
        "    args: &HiArgs,\n",
        "    mode: u32,\n",
        ") {}\n",
        "pub fn run(args: &HiArgs) {\n",
        "    search_pa\n",
        "    let _ = WalkSta::Continue;\n",
        "    args.hsb();\n",
        "    let _ = args.dbg;\n",
        "}\n",
    );
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({
                "textDocument": {
                    "uri": lib_uri,
                    "languageId": "rust",
                    "version": 1,
                    "text": edited
                }
            }),
        )))
        .unwrap();

    // 1. Param-cfg snippet on `search_pa` (line 10, char 13)
    let c1 = send_req(
        &cli_conn,
        200,
        "textDocument/completion",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 10, "character": 13 } }),
    );
    let sp = c1["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["label"] == "search_parallel")
        .expect("search_parallel");
    assert_eq!(
        sp["insertText"].as_str(),
        Some("search_parallel(${1:args}, ${2:mode})$0")
    );

    // 2. Lazy auto-import via `completionItem/resolve` on `WalkSta` (line 11, char 19)
    let c2 = send_req(
        &cli_conn,
        201,
        "textDocument/completion",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 11, "character": 19 } }),
    );
    let ws_item = c2["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["label"] == "WalkState")
        .expect("WalkState")
        .clone();
    assert!(
        ws_item.get("additionalTextEdits").is_none(),
        "Phase 1 completion must NOT eagerly compute additionalTextEdits"
    );
    let resolved = send_req(&cli_conn, 202, "completionItem/resolve", ws_item.clone());
    let edits = resolved["additionalTextEdits"]
        .as_array()
        .expect("Phase 2 resolve must return additionalTextEdits");
    assert_eq!(
        edits[0]["newText"].as_str(),
        Some("use ignore_like::WalkState;\n")
    );
    assert_eq!(edits[0]["range"]["start"]["line"].as_u64(), Some(0));

    // 3. Fuzzy match `args.hsb()` (line 12, char 12)
    let c3 = send_req(
        &cli_conn,
        203,
        "textDocument/completion",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 12, "character": 12 } }),
    );
    assert!(
        c3["items"]
            .as_array()
            .unwrap()
            .iter()
            .any(|i| i["label"] == "haystack_builder"),
        "fuzzy completion must return haystack_builder: {c3}"
    );

    // 4. Static postfix `args.dbg` (line 13, char 20)
    let c4 = send_req(
        &cli_conn,
        204,
        "textDocument/completion",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 13, "character": 20 } }),
    );
    let dbg = c4["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["label"] == "dbg")
        .expect("dbg postfix item");
    assert_eq!(dbg["textEdit"]["newText"].as_str(), Some("dbg!(args)"));
    assert_eq!(dbg["textEdit"]["range"]["start"]["line"].as_u64(), Some(13));
    assert_eq!(
        dbg["textEdit"]["range"]["start"]["character"].as_u64(),
        Some(12)
    );
    assert_eq!(
        dbg["textEdit"]["range"]["end"]["character"].as_u64(),
        Some(20)
    );

    // 5. Stale `docVersion` guard: after a `didChange`, resolving the old `ws_item` must NOT emit edits!
    let edited_v2 = format!("// changed\n{edited}");
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didChange".to_owned(),
            json!({
                "textDocument": { "uri": lib_uri, "version": 2 },
                "contentChanges": [{ "text": edited_v2 }]
            }),
        )))
        .unwrap();
    let stale_resolved = send_req(&cli_conn, 205, "completionItem/resolve", ws_item);
    assert!(
        stale_resolved.get("additionalTextEdits").is_none(),
        "stale docVersion must NOT emit additionalTextEdits: {stale_resolved}"
    );

    let _ = send_req(&cli_conn, 999, "shutdown", Value::Null);
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "exit".to_owned(),
            Value::Null,
        )))
        .unwrap();
    srv.join().unwrap();
}

#[test]
fn lsp_e2e_visibility_nested_cfg_attr_fuzzy_ystb_and_negative_send_bound() {
    let tmp = TempDir::new("lsp-e2e-reg-guard");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"reg_lsp\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    let inner_p = ws.join("src/inner.rs");
    fs::write(
        &inner_p,
        concat!(
            "pub(crate) struct HiArgs {\n",
            "    binary: bool,\n",
            "    mode: u8,\n",
            "    pub(crate) public_flag: bool,\n",
            "}\n",
            "impl HiArgs {\n",
            "    pub(crate) fn mode(&self) -> u8 { self.mode }\n",
            "    pub(crate) fn haystack_builder(&self) -> bool { self.public_flag }\n",
            "}\n",
        ),
    )
    .unwrap();
    let lib_p = ws.join("src/lib.rs");
    let lib_disk = concat!(
        "mod inner;\n",
        "use crate::inner::HiArgs;\n",
        "pub struct NotSend;\n",
        "impl !Send for NotSend {}\n",
        "pub struct Probe<T>(T);\n",
        "impl<T: Send> Probe<T> { pub fn send_only(&self) {} }\n",
        "pub fn run_task(\n",
        "    #[cfg_attr(all(), cfg(any()))]\n",
        "    hidden_param: bool,\n",
        "    args: &HiArgs,\n",
        ") {\n",
        "    let _ = args.mode();\n",
        "}\n",
    );
    fs::write(&lib_p, lib_disk).unwrap();

    let world_p = ws.join(".rsym").join("world.ridx");
    let shards_dir = tmp.0.join("shards");
    rsym_index::index_workspace(&rsym_index::IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_p.clone(),
        shards_dir: shards_dir.clone(),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();

    let (cli_conn, srv_conn) = Connection::memory();
    let cfg = LspConfig {
        manifest_path: Some(ws.join("Cargo.toml")),
        world_path: Some(world_p),
        shards_dir: Some(shards_dir),
        include_std: false,
        diagnostics: false,
        threads: 2,
        isolate_indexer: false,
        ..LspConfig::default()
    };
    let srv = std::thread::spawn(move || {
        run_with_connection(&srv_conn, cfg).expect("lsp server run");
    });

    let root_uri = Url::from_file_path(&ws).unwrap().to_string();
    let lib_uri = Url::from_file_path(&lib_p).unwrap().to_string();
    let _ = send_req(
        &cli_conn,
        1,
        "initialize",
        json!({
            "rootUri": root_uri,
            "capabilities": {
                "textDocument": {
                    "completion": {
                        "completionItem": {
                            "snippetSupport": true,
                            "resolveSupport": { "properties": ["detail", "documentation", "additionalTextEdits"] }
                        }
                    }
                }
            }
        }),
    );
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();

    let edited = format!(
        "{lib_disk}\n\
         fn probe(args: &HiArgs, ok: Probe<u32>, bad: Probe<NotSend>) {{\n\
         \x20   let _ = args.;\n\
         \x20   let _ = args.mo;\n\
         \x20   let _ = args.bin;\n\
         \x20   let _ = args.ystb;\n\
         \x20   let _ = run_ta;\n\
         \x20   ok.sen;\n\
         \x20   bad.sen;\n\
         }}\n"
    );
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({
                "textDocument": { "uri": lib_uri, "languageId": "rust", "version": 1, "text": edited }
            }),
        )))
        .unwrap();

    let pos_before_semi = |needle: &str| -> (u32, u32) {
        for (ln, line) in edited.lines().enumerate() {
            if let Some(c) = line.find(needle) {
                return (ln as u32, (c + needle.len() - 1) as u32);
            }
        }
        panic!("needle not found: {needle}");
    };

    // 1. `args.` has zero private fields and ranks `haystack_builder` cleanly.
    let (l1, c1) = pos_before_semi("args.;");
    let r1 = send_req(
        &cli_conn,
        10,
        "textDocument/completion",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": l1, "character": c1 } }),
    );
    let items1 = r1["items"].as_array().unwrap();
    assert!(
        !items1.iter().any(|i| i["label"] == "binary"),
        "binary leaked: {r1}"
    );
    assert!(
        !items1
            .iter()
            .any(|i| i["label"] == "mode" && i["kind"] == 5),
        "private field mode leaked: {r1}"
    );
    assert!(
        items1
            .iter()
            .any(|i| i["label"] == "haystack_builder" && i["kind"] == 2)
    );

    // 2. `args.mo` returns method `mode` (kind 2), not private field (kind 5).
    let (l2, c2) = pos_before_semi("args.mo;");
    let r2 = send_req(
        &cli_conn,
        11,
        "textDocument/completion",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": l2, "character": c2 } }),
    );
    let mode_it = r2["items"]
        .as_array()
        .unwrap()
        .first()
        .expect("args.mo item");
    assert_eq!(mode_it["label"], json!("mode"));
    assert_eq!(mode_it["kind"], json!(2));

    // 3. `args.bin` does not suggest private field `binary`.
    let (l3, c3) = pos_before_semi("args.bin;");
    let r3 = send_req(
        &cli_conn,
        12,
        "textDocument/completion",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": l3, "character": c3 } }),
    );
    assert!(
        !r3["items"]
            .as_array()
            .unwrap()
            .iter()
            .any(|i| i["label"] == "binary")
    );

    // 4. `args.ystb` fuzzy-matches `haystack_builder`.
    let (l4, c4) = pos_before_semi("args.ystb;");
    let r4 = send_req(
        &cli_conn,
        13,
        "textDocument/completion",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": l4, "character": c4 } }),
    );
    assert!(
        r4["items"]
            .as_array()
            .unwrap()
            .iter()
            .any(|i| i["label"] == "haystack_builder")
    );

    // 5. `run_ta` snippet excludes nested `#[cfg_attr(all(), cfg(any()))] hidden_param`.
    let (l5, c5) = pos_before_semi("run_ta;");
    let r5 = send_req(
        &cli_conn,
        14,
        "textDocument/completion",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": l5, "character": c5 } }),
    );
    let rt = r5["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["label"] == "run_task")
        .expect("run_task");
    assert_eq!(rt["insertText"], json!("run_task(${1:args})$0"));

    // 6. `ok.sen` includes `send_only`, `bad.sen` excludes `send_only`.
    let (l6, c6) = pos_before_semi("ok.sen;");
    let r6 = send_req(
        &cli_conn,
        15,
        "textDocument/completion",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": l6, "character": c6 } }),
    );
    assert!(
        r6["items"]
            .as_array()
            .unwrap()
            .iter()
            .any(|i| i["label"] == "send_only")
    );

    let (l7, c7) = pos_before_semi("bad.sen;");
    let r7 = send_req(
        &cli_conn,
        16,
        "textDocument/completion",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": l7, "character": c7 } }),
    );
    assert!(
        !r7["items"]
            .as_array()
            .unwrap()
            .iter()
            .any(|i| i["label"] == "send_only")
    );

    let _ = send_req(&cli_conn, 999, "shutdown", Value::Null);
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "exit".to_owned(),
            Value::Null,
        )))
        .unwrap();
    srv.join().unwrap();
}

#[test]
fn lsp_e2e_turbofish_nested_auto_import_custom_send_and_context_ranking() {
    let tmp = TempDir::new("lsp-e2e-rg-feedback");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"rg_fb_lsp\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(ws.join("src/ext.rs"), "pub struct RemoteSym;\n").unwrap();
    let lib_p = ws.join("src/lib.rs");
    let lib_src = concat!(
        "mod ext;\n",
        "pub struct Collector;\n",
        "impl Collector {\n",
        "    pub fn alpha(&self) -> u32 { 0 }\n",
        "    pub fn collect<T>(&self) -> u32 { 0 }\n",
        "    pub fn haystack_builder(&self) -> u32 { 0 }\n",
        "}\n",
        "pub fn demo(c: &Collector) {\n",
        "    let _ = c.col::<Vec<u32>>();\n",
        "    let _ = c.col;\n",
        "    let haystack_builder = c.();\n",
        "}\n",
        "mod rg_nested { fn show(_: RemoteS) {} }\n",
    );
    fs::write(&lib_p, lib_src).unwrap();

    let world_p = tmp.0.join("world.ridx");
    let shards_dir = tmp.0.join("shards");
    rsym_index::index_workspace(&rsym_index::IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_p.clone(),
        shards_dir: shards_dir.clone(),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();

    let (cli_conn, srv_conn) = Connection::memory();
    let cfg = LspConfig {
        manifest_path: Some(ws.join("Cargo.toml")),
        world_path: Some(world_p),
        shards_dir: Some(shards_dir),
        include_std: false,
        diagnostics: false,
        threads: 2,
        isolate_indexer: false,
        ..LspConfig::default()
    };
    let srv = std::thread::spawn(move || {
        run_with_connection(&srv_conn, cfg).expect("lsp server run");
    });

    let root_uri = Url::from_file_path(&ws).unwrap().to_string();
    let lib_uri = Url::from_file_path(&lib_p).unwrap().to_string();
    let _ = send_req(
        &cli_conn,
        1,
        "initialize",
        json!({
            "rootUri": root_uri,
            "capabilities": {
                "textDocument": {
                    "completion": {
                        "completionItem": {
                            "snippetSupport": true,
                            "resolveSupport": { "properties": ["detail", "documentation", "additionalTextEdits"] }
                        }
                    }
                }
            }
        }),
    );
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({
                "textDocument": {
                    "uri": lib_uri,
                    "languageId": "rust",
                    "version": 1,
                    "text": lib_src,
                }
            }),
        )))
        .unwrap();

    let pos_after = |src: &str, needle: &str, advance: usize| -> (u32, u32) {
        let idx = src.find(needle).unwrap() + advance;
        let line = src[..idx].bytes().filter(|&b| b == b'\n').count() as u32;
        let line_start = src[..idx].rfind('\n').map_or(0, |p| p + 1);
        let col = src[line_start..idx].encode_utf16().count() as u32;
        (line, col)
    };

    // 1. Turbofish: `c.col|::<Vec<u32>>()` must NOT attach `insertText: "collect()$0"`.
    let (l1, c1) = pos_after(lib_src, "c.col::<Vec<u32>>();", "c.col".len());
    let r1 = send_req(
        &cli_conn,
        10,
        "textDocument/completion",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": l1, "character": c1 } }),
    );
    let col_tf = r1["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["label"] == "collect")
        .expect("collect candidate");
    assert!(
        col_tf.get("insertText").is_none(),
        "turbofish call must not emit snippet parens: {col_tf:?}"
    );
    // Plain `c.col;` MUST still emit `collect()$0`.
    let (l2, c2) = pos_after(lib_src, "c.col;", "c.col".len());
    let r2 = send_req(
        &cli_conn,
        11,
        "textDocument/completion",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": l2, "character": c2 } }),
    );
    let col_plain = r2["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["label"] == "collect")
        .expect("collect candidate");
    assert_eq!(col_plain["insertText"], json!("collect()$0"));

    // 2. Context-aware ranking: `let haystack_builder = c.();` ranks `haystack_builder` #1.
    let (l3, c3) = pos_after(
        lib_src,
        "let haystack_builder = c.();",
        "let haystack_builder = c.".len(),
    );
    let r3 = send_req(
        &cli_conn,
        12,
        "textDocument/completion",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": l3, "character": c3 } }),
    );
    assert_eq!(
        r3["items"].as_array().unwrap()[0]["label"],
        json!("haystack_builder")
    );

    // 3. Nested inline-mod auto-import via `byteOffset` in `data` and exact column in `additionalTextEdits`.
    let (l4, c4) = pos_after(lib_src, "RemoteS) {}", "RemoteS".len());
    let r4 = send_req(
        &cli_conn,
        13,
        "textDocument/completion",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": l4, "character": c4 } }),
    );
    let remote_item = r4["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["label"] == "RemoteSym")
        .expect("RemoteSym candidate")
        .clone();
    assert!(
        remote_item["data"].get("byteOffset").is_some(),
        "needsImport item must carry byteOffset: {remote_item:?}"
    );
    let resolved = send_req(&cli_conn, 14, "completionItem/resolve", remote_item.clone());
    let edits = resolved["additionalTextEdits"]
        .as_array()
        .expect("additionalTextEdits inside rg_nested");
    assert_eq!(edits.len(), 1);
    assert_eq!(edits[0]["range"]["start"]["line"], json!(l4));
    let expected_col = "mod rg_nested {".len() as u32;
    assert_eq!(edits[0]["range"]["start"]["character"], json!(expected_col));
    assert_eq!(edits[0]["newText"], json!(" use crate::ext::RemoteSym;"));

    // 4. Stale resolve after document edit must NOT emit outdated additionalTextEdits!
    // Use a genuinely `!std::marker::Send` struct (`*const u8` field) that implements the local
    // custom `trait Send {}`, so the test remains valid Rust while strictly verifying that custom
    // `trait Send` is not conflated with `std::marker::Send`.
    let modified_src = format!(
        "{lib_src}\nmod unsaved_custom {{\n    trait Send {{}}\n    struct NotSend(*const u8);\n    impl Send for NotSend {{}}\n    struct P<T>(T);\n    impl<T: Send> P<T> {{ fn local_only(&self) {{}} }}\n    fn f(v: P<NotSend>) {{ v.local_o; }}\n}}\n"
    );
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didChange".to_owned(),
            json!({
                "textDocument": { "uri": lib_uri, "version": 2 },
                "contentChanges": [{ "text": modified_src }]
            }),
        )))
        .unwrap();
    let stale_resolved = send_req(&cli_conn, 15, "completionItem/resolve", remote_item);
    assert!(
        stale_resolved.get("additionalTextEdits").is_none(),
        "stale resolve after docVersion change must not emit additionalTextEdits"
    );

    // 5. Unsaved custom `trait Send` in inline module preserves `local_only`.
    let (l5, c5) = pos_after(&modified_src, "v.local_o;", "v.local_o".len());
    let r5 = send_req(
        &cli_conn,
        16,
        "textDocument/completion",
        json!({ "textDocument": { "uri": lib_uri }, "position": { "line": l5, "character": c5 } }),
    );
    assert!(
        r5["items"]
            .as_array()
            .unwrap()
            .iter()
            .any(|i| i["label"] == "local_only"),
        "custom trait Send in unsaved inline module must keep local_only: {r5:?}"
    );

    let _ = send_req(&cli_conn, 999, "shutdown", Value::Null);
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "exit".to_owned(),
            Value::Null,
        )))
        .unwrap();
    srv.join().unwrap();
}

fn recv_publish_diagnostics_for(
    conn: &Connection,
    expected_uri: &str,
    timeout: Duration,
    predicate: impl Fn(&[Value]) -> bool,
) -> Vec<Value> {
    let deadline = std::time::Instant::now() + timeout;
    loop {
        let rem = deadline.saturating_duration_since(std::time::Instant::now());
        assert!(
            !rem.is_zero(),
            "timed out waiting for publishDiagnostics on {expected_uri}"
        );
        match conn.receiver.recv_timeout(rem).expect("recv timeout") {
            Message::Notification(n) if n.method == "textDocument/publishDiagnostics" => {
                if n.params.get("uri").and_then(Value::as_str) == Some(expected_uri) {
                    let diags = n
                        .params
                        .get("diagnostics")
                        .and_then(Value::as_array)
                        .cloned()
                        .unwrap_or_default();
                    if predicate(&diags) {
                        return diags;
                    }
                }
            }
            Message::Request(srv_req) => {
                let _ = conn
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

#[test]
fn realtime_syntax_diagnostics_in_untrusted_mode_and_close_cleanup_e2e() {
    let tmp = TempDir::new("syntax-diag");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    let manifest = ws.join("Cargo.toml");
    let cargo_toml_src =
        "[package]\nname = \"syn_demo\"\nversion = \"0.1.0\"\nedition = \"2024\"\n";
    fs::write(&manifest, cargo_toml_src).unwrap();
    let lib_path = ws.join("src/lib.rs");
    let valid_src = "pub fn ok() -> u32 {\n    42\n}\n";
    fs::write(&lib_path, valid_src).unwrap();

    let root_uri = Url::from_file_path(&ws).unwrap().to_string();
    let lib_uri = Url::from_file_path(&lib_path).unwrap().to_string();
    let cargo_uri = Url::from_file_path(&manifest).unwrap().to_string();

    let (srv_conn, cli_conn) = Connection::memory();
    let cfg = LspConfig {
        manifest_path: Some(manifest),
        world_path: Some(tmp.0.join("world.ridx")),
        shards_dir: Some(tmp.0.join("shards")),
        include_std: false,
        diagnostics: false, // Untrusted default mode!
        threads: 2,
        isolate_indexer: false,
        ..LspConfig::default()
    };
    let srv = std::thread::spawn(move || {
        run_with_connection(&srv_conn, cfg).expect("lsp server");
    });

    let _ = send_req(
        &cli_conn,
        1,
        "initialize",
        json!({ "rootUri": root_uri, "capabilities": {} }),
    );
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();
    wait_index_done(&cli_conn);

    // 1. Open valid `.rs` and non-Rust `Cargo.toml` -> neither should emit syntax errors.
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({ "textDocument": { "uri": cargo_uri, "languageId": "toml", "version": 1, "text": cargo_toml_src } }),
        )))
        .unwrap();
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({ "textDocument": { "uri": lib_uri, "languageId": "rust", "version": 1, "text": valid_src } }),
        )))
        .unwrap();

    // 2. Introduce unsaved syntax error -> debounced `rsym` syntax diagnostic arrives cleanly.
    let broken_src = "pub fn broken( {\n    let x = ;\n}\n";
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didChange".to_owned(),
            json!({
                "textDocument": { "uri": lib_uri, "version": 2 },
                "contentChanges": [{ "text": broken_src }]
            }),
        )))
        .unwrap();
    let diags = recv_publish_diagnostics_for(&cli_conn, &lib_uri, Duration::from_secs(5), |d| {
        !d.is_empty()
    });
    assert!(
        diags
            .iter()
            .all(|d| d["source"] == "rsym" && d["severity"] == 1 && d["code"] == "syntax-error"),
        "expected rsym syntax-error diagnostics, got {diags:?}"
    );

    // 3. Fix syntax -> diagnostics clear to `[]`.
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didChange".to_owned(),
            json!({
                "textDocument": { "uri": lib_uri, "version": 3 },
                "contentChanges": [{ "text": valid_src }]
            }),
        )))
        .unwrap();
    let cleared = recv_publish_diagnostics_for(&cli_conn, &lib_uri, Duration::from_secs(5), |d| {
        d.is_empty()
    });
    assert!(cleared.is_empty());

    // 4. Break again, then `didClose` without fixing -> diagnostics clear to `[]`.
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didChange".to_owned(),
            json!({
                "textDocument": { "uri": lib_uri, "version": 4 },
                "contentChanges": [{ "text": broken_src }]
            }),
        )))
        .unwrap();
    let _ = recv_publish_diagnostics_for(&cli_conn, &lib_uri, Duration::from_secs(5), |d| {
        !d.is_empty()
    });
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didClose".to_owned(),
            json!({ "textDocument": { "uri": lib_uri } }),
        )))
        .unwrap();
    let closed_clear =
        recv_publish_diagnostics_for(&cli_conn, &lib_uri, Duration::from_secs(5), |d| {
            d.is_empty()
        });
    assert!(closed_clear.is_empty());

    let _ = send_req(&cli_conn, 99, "shutdown", Value::Null);
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "exit".to_owned(),
            Value::Null,
        )))
        .unwrap();
    srv.join().unwrap();
}

#[test]
fn compiler_quick_fixes_and_structural_code_actions_e2e() {
    let tmp = TempDir::new("code-actions");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"ca_demo\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    let widgets_src = r#"pub struct RemoteWidget;
pub struct PrivateBox {
    pub public_id: u32,
    secret_token: u64,
}
impl PrivateBox {
    pub fn make() -> Self {
        Self { public_id: 1, secret_token: 2 }
    }
}
"#;
    let lib_src = r#"pub mod widgets;

pub struct Config {
    pub host: String,
    pub port: u16,
}

pub fn unused_mut_demo() -> u32 {
    let mut val = 10u32;
    val
}

pub fn make_cfg() -> Config {
    Config { host: String::new(), }
}

pub fn make_cfg_rest(base: Config) -> Config {
    Config { host: String::new(), ..base }
}

pub fn make_private() -> crate::widgets::PrivateBox {
    crate::widgets::PrivateBox { public_id: 1, }
}

pub fn needs_import(_w: RemoteWidget) {}
"#;
    fs::write(ws.join("src/widgets.rs"), widgets_src).unwrap();
    let lib_path = ws.join("src/lib.rs");
    fs::write(&lib_path, lib_src).unwrap();

    let root_uri = Url::from_file_path(&ws).unwrap().to_string();
    let lib_uri = Url::from_file_path(&lib_path).unwrap().to_string();

    let (srv_conn, cli_conn) = Connection::memory();
    let cfg = LspConfig {
        manifest_path: Some(ws.join("Cargo.toml")),
        world_path: Some(tmp.0.join("world.ridx")),
        shards_dir: Some(tmp.0.join("shards")),
        include_std: false,
        diagnostics: true, // Trusted mode: runs `cargo check` for compiler quick fixes
        threads: 2,
        isolate_indexer: false,
        ..LspConfig::default()
    };
    let srv = std::thread::spawn(move || {
        run_with_connection(&srv_conn, cfg).expect("lsp server");
    });

    let init = send_req(
        &cli_conn,
        1,
        "initialize",
        json!({
            "rootUri": root_uri,
            "capabilities": {
                "workspace": {
                    "workspaceEdit": { "documentChanges": true }
                }
            }
        }),
    );
    assert_eq!(
        init.pointer("/capabilities/codeActionProvider/resolveProvider"),
        Some(&json!(true))
    );
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();

    // Open `src/lib.rs` with client version 7 so `documentChanges` carries version 7!
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({ "textDocument": { "uri": lib_uri, "languageId": "rust", "version": 7, "text": lib_src } }),
        )))
        .unwrap();

    // Wait for `cargo check` diagnostics batch containing `unused_mut` warning!
    let rustc_diags =
        recv_publish_diagnostics_for(&cli_conn, &lib_uri, Duration::from_secs(30), |d| {
            d.iter()
                .any(|x| x["source"] == "rustc" && x["code"] == "unused_mut")
        });
    let mut_diag = rustc_diags
        .iter()
        .find(|x| x["code"] == "unused_mut")
        .expect("unused_mut diagnostic");
    let mut_range = mut_diag["range"].clone();

    let line_col_of = |src: &str, needle: &str, delta: usize| -> (u32, u32) {
        let off = src.find(needle).unwrap() + delta;
        let prefix = &src[..off];
        let line = prefix.bytes().filter(|&b| b == b'\n').count() as u32;
        let col = prefix.rsplit('\n').next().unwrap_or("").len() as u32;
        (line, col)
    };

    // 1. Compiler `MachineApplicable` Quick Fix for `unused_mut` with versioned `documentChanges`!
    let ca_mut = send_req(
        &cli_conn,
        10,
        "textDocument/codeAction",
        json!({
            "textDocument": { "uri": lib_uri },
            "range": mut_range,
            "context": { "only": ["quickfix"] }
        }),
    );
    let mut_arr = ca_mut.as_array().expect("codeAction array");
    let fix_mut = mut_arr
        .iter()
        .find(|a| a["kind"] == "quickfix" && a["isPreferred"] == true)
        .unwrap_or_else(|| {
            panic!("expected preferred compiler quickfix for unused_mut, got {mut_arr:?}")
        });
    assert_eq!(
        fix_mut.pointer("/edit/documentChanges/0/textDocument/version"),
        Some(&json!(7)),
        "expected versioned documentChanges carrying client version 7: {fix_mut:?}"
    );
    assert_eq!(
        fix_mut.pointer("/edit/documentChanges/0/edits/0/newText"),
        Some(&json!(""))
    );

    // 2. Structural Auto-Import on `RemoteWidget` (poll briefly in case background index finishes just after cargo check).
    let (imp_l, imp_c) = line_col_of(lib_src, "RemoteWidget)", 2);
    let mut imp_actions = Vec::new();
    for attempt in 0..40 {
        let res = send_req(
            &cli_conn,
            20 + attempt,
            "textDocument/codeAction",
            json!({
                "textDocument": { "uri": lib_uri },
                "range": { "start": { "line": imp_l, "character": imp_c }, "end": { "line": imp_l, "character": imp_c } }
            }),
        );
        imp_actions = res.as_array().cloned().unwrap_or_default();
        if imp_actions.iter().any(|a| {
            a["title"]
                .as_str()
                .is_some_and(|t| t.contains("RemoteWidget"))
        }) {
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    let imp_act = imp_actions
        .iter()
        .find(|a| {
            a["title"]
                .as_str()
                .is_some_and(|t| t.contains("RemoteWidget"))
        })
        .unwrap_or_else(|| {
            panic!("expected auto-import code action for RemoteWidget, got {imp_actions:?}")
        });
    assert_eq!(
        imp_act.pointer("/edit/documentChanges/0/textDocument/version"),
        Some(&json!(7))
    );
    let resolved_act = send_req(&cli_conn, 70, "codeAction/resolve", imp_act.clone());
    assert_eq!(resolved_act["title"], imp_act["title"]);

    // 3. Structural Fill Struct Fields on `Config { host: String::new(), }` -> inserts `port: todo!()`.
    let (cfg_l, cfg_c) = line_col_of(
        lib_src,
        "Config { host: String::new(), }",
        "Config { ".len(),
    );
    let ca_cfg = send_req(
        &cli_conn,
        71,
        "textDocument/codeAction",
        json!({
            "textDocument": { "uri": lib_uri },
            "range": { "start": { "line": cfg_l, "character": cfg_c }, "end": { "line": cfg_l, "character": cfg_c } }
        }),
    );
    let fill_act = ca_cfg
        .as_array()
        .unwrap()
        .iter()
        .find(|a| {
            a["title"]
                .as_str()
                .is_some_and(|t| t.starts_with("Fill missing fields"))
        })
        .unwrap_or_else(|| panic!("expected Fill missing fields action, got {ca_cfg:?}"));
    let fill_text = fill_act
        .pointer("/edit/documentChanges/0/edits/0/newText")
        .and_then(Value::as_str)
        .unwrap_or("");
    assert!(
        fill_text.contains("port: todo!()"),
        "expected missing `port: todo!()` in fill edit: {fill_text:?}"
    );

    // 4. Soundness guard: `..base` struct update syntax MUST NOT offer `Fill missing fields`.
    let (rest_l, rest_c) = line_col_of(
        lib_src,
        "Config { host: String::new(), ..base }",
        "Config { ".len(),
    );
    let ca_rest = send_req(
        &cli_conn,
        72,
        "textDocument/codeAction",
        json!({
            "textDocument": { "uri": lib_uri },
            "range": { "start": { "line": rest_l, "character": rest_c }, "end": { "line": rest_l, "character": rest_c } }
        }),
    );
    assert!(
        !ca_rest.as_array().unwrap().iter().any(|a| {
            a["title"]
                .as_str()
                .is_some_and(|t| t.starts_with("Fill missing fields"))
        }),
        "must not offer Fill missing fields when `..base` is present: {ca_rest:?}"
    );

    // 5. Soundness guard: struct in another module with private fields MUST NOT offer `Fill missing fields`.
    let (priv_l, priv_c) = line_col_of(
        lib_src,
        "PrivateBox { public_id: 1, }",
        "PrivateBox { ".len(),
    );
    let ca_priv = send_req(
        &cli_conn,
        73,
        "textDocument/codeAction",
        json!({
            "textDocument": { "uri": lib_uri },
            "range": { "start": { "line": priv_l, "character": priv_c }, "end": { "line": priv_l, "character": priv_c } }
        }),
    );
    assert!(
        !ca_priv.as_array().unwrap().iter().any(|a| {
            a["title"]
                .as_str()
                .is_some_and(|t| t.starts_with("Fill missing fields"))
        }),
        "must not offer Fill missing fields on struct with inaccessible private fields: {ca_priv:?}"
    );

    // 6. Stale compiler quick-fix rejection: edit `let mut val` -> `let val` (version 8),
    //    then re-query codeAction at `mut_range` -> stale `unused_mut` fix must be rejected!
    let edited_lib = lib_src.replace("let mut val = 10u32;", "let val = 10u32;");
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didChange".to_owned(),
            json!({
                "textDocument": { "uri": lib_uri, "version": 8 },
                "contentChanges": [{ "text": edited_lib }]
            }),
        )))
        .unwrap();
    let ca_stale = send_req(
        &cli_conn,
        74,
        "textDocument/codeAction",
        json!({
            "textDocument": { "uri": lib_uri },
            "range": mut_range,
            "context": { "only": ["quickfix"] }
        }),
    );
    assert!(
        !ca_stale
            .as_array()
            .unwrap()
            .iter()
            .any(|a| a["isPreferred"] == true),
        "stale compiler quickfix must be rejected after buffer text drifts: {ca_stale:?}"
    );

    let _ = send_req(&cli_conn, 99, "shutdown", Value::Null);
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "exit".to_owned(),
            Value::Null,
        )))
        .unwrap();
    srv.join().unwrap();
}

#[test]
fn runnables_and_code_lens_resolve_without_cargo_metadata_e2e() {
    let tmp = TempDir::new("runnables-codelens");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::create_dir_all(ws.join("examples")).unwrap();
    fs::create_dir_all(ws.join("tests")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"run_pkg\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    let main_src = r#"fn main() {}

#[test]
fn top_test() {}

#[tokio::test]
async fn async_test() {}

#[cfg(test)]
mod unit_tests {
    #[test]
    fn nested_case() {}
}
"#;
    let ex_src = "fn main() {}\n";
    let it_src = "#[test]\nfn integ_case() {}\n";
    let main_path = ws.join("src/main.rs");
    let ex_path = ws.join("examples/demo.rs");
    let it_path = ws.join("tests/it.rs");
    fs::write(&main_path, main_src).unwrap();
    fs::write(&ex_path, ex_src).unwrap();
    fs::write(&it_path, it_src).unwrap();

    let root_uri = Url::from_file_path(&ws).unwrap().to_string();
    let main_uri = Url::from_file_path(&main_path).unwrap().to_string();
    let ex_uri = Url::from_file_path(&ex_path).unwrap().to_string();
    let it_uri = Url::from_file_path(&it_path).unwrap().to_string();

    let (srv_conn, cli_conn) = Connection::memory();
    let cfg = LspConfig {
        manifest_path: Some(ws.join("Cargo.toml")),
        world_path: Some(tmp.0.join("world.ridx")),
        shards_dir: Some(tmp.0.join("shards")),
        include_std: false,
        diagnostics: false,
        threads: 2,
        isolate_indexer: false,
        ..LspConfig::default()
    };
    let srv = std::thread::spawn(move || {
        run_with_connection(&srv_conn, cfg).expect("lsp server");
    });

    let _ = send_req(
        &cli_conn,
        1,
        "initialize",
        json!({ "rootUri": root_uri, "capabilities": {} }),
    );
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();

    // 1. `experimental/runnables` on `src/main.rs` (works immediately via pure-text snapshot!)
    let runnables = send_req(
        &cli_conn,
        2,
        "experimental/runnables",
        json!({ "textDocument": { "uri": main_uri }, "position": null }),
    );
    let r_arr = runnables.as_array().expect("runnables array");
    let labels: Vec<&str> = r_arr.iter().filter_map(|r| r["label"].as_str()).collect();
    assert!(
        labels.contains(&"run run_pkg")
            && labels.contains(&"test top_test")
            && labels.contains(&"test async_test")
            && labels.contains(&"test-mod unit_tests")
            && labels.contains(&"test nested_case"),
        "expected all 5 runnables, got {labels:?}"
    );
    let nested = r_arr
        .iter()
        .find(|r| r["label"] == "test nested_case")
        .unwrap();
    let nested_args: Vec<&str> = nested
        .pointer("/args/cargoArgs")
        .unwrap()
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert!(
        nested_args.contains(&"--package")
            && nested_args.contains(&"run_pkg")
            && nested_args.contains(&"--bin")
            && nested_args.contains(&"unit_tests::nested_case")
            && nested_args.contains(&"--exact"),
        "unexpected cargoArgs for nested_case: {nested_args:?}"
    );

    // 2. Position-filtered `experimental/runnables` at line 3 (`top_test`) returns only `top_test`.
    let pos_runnables = send_req(
        &cli_conn,
        3,
        "experimental/runnables",
        json!({ "textDocument": { "uri": main_uri }, "position": { "line": 3, "character": 5 } }),
    );
    let pr = pos_runnables.as_array().unwrap();
    assert_eq!(pr.len(), 1);
    assert_eq!(pr[0]["label"], json!("test top_test"));

    // 3. `examples/demo.rs` -> `--example demo`, `tests/it.rs` -> `--test it`.
    let ex_runs = send_req(
        &cli_conn,
        4,
        "experimental/runnables",
        json!({ "textDocument": { "uri": ex_uri } }),
    );
    assert_eq!(ex_runs[0]["label"], json!("run demo"));
    assert!(
        ex_runs[0]["args"]["cargoArgs"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "--example")
    );
    let it_runs = send_req(
        &cli_conn,
        5,
        "experimental/runnables",
        json!({ "textDocument": { "uri": it_uri } }),
    );
    assert_eq!(it_runs[0]["label"], json!("test integ_case"));
    assert!(
        it_runs[0]["args"]["cargoArgs"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "--test")
    );

    // 4. `textDocument/codeLens` + `codeLens/resolve`
    let lenses = send_req(
        &cli_conn,
        6,
        "textDocument/codeLens",
        json!({ "textDocument": { "uri": main_uri } }),
    );
    let l_arr = lenses.as_array().expect("codeLens array");
    assert_eq!(l_arr.len(), 5);
    assert!(
        l_arr[0].get("command").is_none(),
        "initial codeLens must defer command until codeLens/resolve"
    );
    let resolved_lens = send_req(&cli_conn, 7, "codeLens/resolve", l_arr[0].clone());
    assert_eq!(
        resolved_lens.pointer("/command/command"),
        Some(&json!("rust-analyzer.runSingle"))
    );
    assert_eq!(
        resolved_lens.pointer("/command/arguments/0/label"),
        Some(&json!("run run_pkg"))
    );

    let _ = send_req(&cli_conn, 99, "shutdown", Value::Null);
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "exit".to_owned(),
            Value::Null,
        )))
        .unwrap();
    srv.join().unwrap();
}

#[test]
fn folding_enhancements_selection_range_and_postfix_snippets_e2e() {
    let tmp = TempDir::new("fold-sel-postfix");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"fsp_demo\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    let lib_src = r#"pub enum Shape {
    Rect { w: u32, h: u32 },
    Circle(u32),
}

// region demo
#[allow(dead_code)]
#[inline]
pub fn complex<T>(v: Option<T>) -> &'static str
where
    T: Copy,
    T: Send,
{
    if let Some(_x) = v {
        let _s = "hello
world";
    }
    let _c = [1, 2, 3]
        .iter()
        .copied()
        .count();
    let _sh = Shape::R;
    let flag = true;
    flag.if
}
// endregion
"#;
    let lib_path = ws.join("src/lib.rs");
    fs::write(&lib_path, lib_src).unwrap();
    let root_uri = Url::from_file_path(&ws).unwrap().to_string();
    let lib_uri = Url::from_file_path(&lib_path).unwrap().to_string();

    let run_session = |snippet_support: bool, line_folding_only: bool| {
        let (srv_conn, cli_conn) = Connection::memory();
        let cfg = LspConfig {
            manifest_path: Some(ws.join("Cargo.toml")),
            world_path: Some(tmp.0.join("world.ridx")),
            shards_dir: Some(tmp.0.join("shards")),
            include_std: false,
            diagnostics: false,
            threads: 2,
            isolate_indexer: false,
            ..LspConfig::default()
        };
        let srv = std::thread::spawn(move || {
            run_with_connection(&srv_conn, cfg).expect("lsp server");
        });
        let _ = send_req(
            &cli_conn,
            1,
            "initialize",
            json!({
                "rootUri": root_uri,
                "capabilities": {
                    "textDocument": {
                        "foldingRange": { "lineFoldingOnly": line_folding_only },
                        "completion": { "completionItem": { "snippetSupport": snippet_support } }
                    }
                }
            }),
        );
        cli_conn
            .sender
            .send(Message::Notification(Notification::new(
                "initialized".to_owned(),
                json!({}),
            )))
            .unwrap();
        wait_index_done(&cli_conn);
        cli_conn
            .sender
            .send(Message::Notification(Notification::new(
                "textDocument/didOpen".to_owned(),
                json!({ "textDocument": { "uri": lib_uri, "languageId": "rust", "version": 1, "text": lib_src } }),
            )))
            .unwrap();

        let folds = send_req(
            &cli_conn,
            2,
            "textDocument/foldingRange",
            json!({ "textDocument": { "uri": lib_uri } }),
        );
        let sel = send_req(
            &cli_conn,
            3,
            "textDocument/selectionRange",
            json!({
                "textDocument": { "uri": lib_uri },
                "positions": [
                    { "line": 14, "character": 20 },
                    { "line": 22, "character": 16 }
                ]
            }),
        );
        let comp_if = send_req(
            &cli_conn,
            4,
            "textDocument/completion",
            json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 23, "character": 11 } }),
        );
        let comp_rect = send_req(
            &cli_conn,
            5,
            "textDocument/completion",
            json!({ "textDocument": { "uri": lib_uri }, "position": { "line": 21, "character": 22 } }),
        );

        let _ = send_req(&cli_conn, 99, "shutdown", Value::Null);
        cli_conn
            .sender
            .send(Message::Notification(Notification::new(
                "exit".to_owned(),
                Value::Null,
            )))
            .unwrap();
        srv.join().unwrap();
        (folds, sel, comp_if, comp_rect)
    };

    let (folds, sel, comp_if_snip, comp_rect_snip) = run_session(true, true);
    let fold_arr = folds.as_array().expect("foldingRange array");
    // 1. `lineFoldingOnly: true` omits `startCharacter` & `endCharacter`.
    assert!(
        fold_arr
            .iter()
            .all(|f| f.get("startCharacter").is_none() && f.get("endCharacter").is_none()),
        "lineFoldingOnly must omit startCharacter/endCharacter: {fold_arr:?}"
    );
    // 2. Includes `// region`..`// endregion` (kind: "region"), contiguous attrs (6..7),
    //    `where` clause (9..11), multi-line string (14..15), and method chain (18..20).
    assert!(
        fold_arr
            .iter()
            .any(|f| f["kind"] == "region" && f["startLine"] == 5 && f["endLine"] == 25),
        "missing region fold: {fold_arr:?}"
    );
    assert!(
        fold_arr
            .iter()
            .any(|f| f["startLine"] == 6 && f["endLine"] == 7),
        "missing contiguous attribute fold: {fold_arr:?}"
    );
    assert!(
        fold_arr
            .iter()
            .any(|f| f["startLine"] == 9 && f["endLine"] == 11),
        "missing where-clause fold: {fold_arr:?}"
    );
    assert!(
        fold_arr
            .iter()
            .any(|f| f["startLine"] == 14 && f["endLine"] == 15),
        "missing multi-line string fold: {fold_arr:?}"
    );
    assert!(
        fold_arr
            .iter()
            .any(|f| f["startLine"] == 18 && f["endLine"] == 19),
        "missing method-chain fold: {fold_arr:?}"
    );

    // 3. Multi-cursor `selectionRange`: cursor 0 starts at cursor point, expands to inner text of `"hello\nworld"`, then full string!
    let sel_arr = sel.as_array().expect("selectionRange array");
    assert_eq!(sel_arr.len(), 2);
    assert_eq!(
        sel_arr[0]["range"]["start"],
        json!({ "line": 14, "character": 20 })
    );
    assert_eq!(
        sel_arr[0]["range"]["end"],
        json!({ "line": 14, "character": 20 })
    );
    assert_eq!(
        sel_arr[0]["parent"]["range"]["start"],
        json!({ "line": 14, "character": 18 })
    );
    assert_eq!(
        sel_arr[0]["parent"]["range"]["end"],
        json!({ "line": 15, "character": 5 })
    );
    assert_eq!(
        sel_arr[0]["parent"]["parent"]["range"]["start"],
        json!({ "line": 14, "character": 17 })
    );

    // 4. Postfix `.if` snippet with `snippetSupport: true`: `insertTextFormat: 2` + `$0`.
    let if_item = comp_if_snip["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["label"] == "if")
        .expect("postfix `if` completion");
    assert_eq!(if_item["insertTextFormat"], json!(2));
    assert!(
        if_item
            .pointer("/textEdit/newText")
            .and_then(Value::as_str)
            .is_some_and(|s| s.starts_with("if flag {") && s.contains("$0")),
        "unexpected postfix .if snippet: {if_item:?}"
    );

    // 5. Record enum variant `Shape::Rect` emits `{ ${1:w}, ${2:h} }$0` snippet!
    let rect_item = comp_rect_snip["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["label"] == "Rect")
        .expect("Rect variant completion");
    assert_eq!(rect_item["insertTextFormat"], json!(2));
    assert_eq!(rect_item["insertText"], json!("Rect { ${1:w}, ${2:h} }$0"));

    // 6. With `snippetSupport: false`, postfix `.if` strips `$0` and omits `insertTextFormat: 2`!
    let (_, _, comp_if_plain, _) = run_session(false, false);
    let if_plain = comp_if_plain["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["label"] == "if")
        .expect("plain postfix `if` completion");
    assert!(
        if_plain.get("insertTextFormat").is_none(),
        "must not emit insertTextFormat=2 when snippetSupport is false: {if_plain:?}"
    );
    assert!(
        if_plain
            .pointer("/textEdit/newText")
            .and_then(Value::as_str)
            .is_some_and(|s| s.starts_with("if flag {") && !s.contains("$0")),
        "plain postfix .if must strip snippet placeholders: {if_plain:?}"
    );
}

#[test]
fn syntax_diagnostics_toggle_and_edition_2021_gen_e2e() {
    let tmp = TempDir::new("syntax-diag-ed2021");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    let manifest = ws.join("Cargo.toml");
    fs::write(
        &manifest,
        "[package]\nname = \"ed2021_demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    let lib_path = ws.join("src/lib.rs");
    let gen_src = "pub fn gen() -> u32 {\n    1\n}\n";
    fs::write(&lib_path, gen_src).unwrap();

    let root_uri = Url::from_file_path(&ws).unwrap().to_string();
    let lib_uri = Url::from_file_path(&lib_path).unwrap().to_string();

    // Part 1: Edition 2021 workspace with syntax diagnostics enabled must accept `fn gen() {}`
    // without emitting `syntax-error: expected a name`, while genuine broken syntax still reports.
    {
        let (srv_conn, cli_conn) = Connection::memory();
        let cfg = LspConfig {
            manifest_path: Some(manifest.clone()),
            world_path: Some(tmp.0.join("world.ridx")),
            shards_dir: Some(tmp.0.join("shards")),
            include_std: false,
            diagnostics: false,
            threads: 2,
            isolate_indexer: false,
            ..LspConfig::default()
        };
        let srv = std::thread::spawn(move || {
            run_with_connection(&srv_conn, cfg).expect("lsp server");
        });
        let _ = send_req(
            &cli_conn,
            1,
            "initialize",
            json!({ "rootUri": root_uri, "capabilities": {} }),
        );
        cli_conn
            .sender
            .send(Message::Notification(Notification::new(
                "initialized".to_owned(),
                json!({}),
            )))
            .unwrap();
        wait_index_done(&cli_conn);
        cli_conn
            .sender
            .send(Message::Notification(Notification::new(
                "textDocument/didOpen".to_owned(),
                json!({
                    "textDocument": {
                        "uri": lib_uri,
                        "languageId": "rust",
                        "version": 1,
                        "text": gen_src
                    }
                }),
            )))
            .unwrap();
        // Trigger immediate syntax check via didSave and verify no syntax-error is published.
        cli_conn
            .sender
            .send(Message::Notification(Notification::new(
                "textDocument/didSave".to_owned(),
                json!({ "textDocument": { "uri": lib_uri } }),
            )))
            .unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(700);
        let mut saw_gen_error = false;
        while std::time::Instant::now() < deadline {
            if let Ok(Message::Notification(n)) = cli_conn
                .receiver
                .recv_timeout(std::time::Duration::from_millis(40))
                && n.method == "textDocument/publishDiagnostics"
                && n.params.get("uri").and_then(Value::as_str) == Some(lib_uri.as_str())
                && n.params
                    .get("diagnostics")
                    .and_then(Value::as_array)
                    .is_some_and(|arr| !arr.is_empty())
            {
                saw_gen_error = true;
            }
        }
        assert!(
            !saw_gen_error,
            "Edition 2021 `fn gen()` must NOT trigger syntax-error diagnostics"
        );
        let _ = send_req(&cli_conn, 99, "shutdown", Value::Null);
        cli_conn
            .sender
            .send(Message::Notification(Notification::new(
                "exit".to_owned(),
                Value::Null,
            )))
            .unwrap();
        srv.join().unwrap();
    }

    // Part 2: `initializationOptions.syntaxDiagnostics.enable = false` suppresses all syntax checks.
    {
        let (srv_conn, cli_conn) = Connection::memory();
        let cfg = LspConfig {
            manifest_path: Some(manifest),
            world_path: Some(tmp.0.join("world.ridx")),
            shards_dir: Some(tmp.0.join("shards")),
            include_std: false,
            diagnostics: false,
            threads: 2,
            isolate_indexer: false,
            ..LspConfig::default()
        };
        let srv = std::thread::spawn(move || {
            run_with_connection(&srv_conn, cfg).expect("lsp server");
        });
        let _ = send_req(
            &cli_conn,
            1,
            "initialize",
            json!({
                "rootUri": root_uri,
                "capabilities": {},
                "initializationOptions": { "syntaxDiagnostics": { "enable": false } }
            }),
        );
        cli_conn
            .sender
            .send(Message::Notification(Notification::new(
                "initialized".to_owned(),
                json!({}),
            )))
            .unwrap();
        wait_index_done(&cli_conn);
        cli_conn
            .sender
            .send(Message::Notification(Notification::new(
                "textDocument/didOpen".to_owned(),
                json!({
                    "textDocument": {
                        "uri": lib_uri,
                        "languageId": "rust",
                        "version": 1,
                        "text": "pub fn broken( { let x = ;\n"
                    }
                }),
            )))
            .unwrap();
        cli_conn
            .sender
            .send(Message::Notification(Notification::new(
                "textDocument/didSave".to_owned(),
                json!({ "textDocument": { "uri": lib_uri } }),
            )))
            .unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(600);
        let mut saw_diag = false;
        while std::time::Instant::now() < deadline {
            if let Ok(Message::Notification(n)) = cli_conn
                .receiver
                .recv_timeout(std::time::Duration::from_millis(40))
                && n.method == "textDocument/publishDiagnostics"
                && n.params
                    .get("diagnostics")
                    .and_then(Value::as_array)
                    .is_some_and(|arr| !arr.is_empty())
            {
                saw_diag = true;
            }
        }
        assert!(
            !saw_diag,
            "syntaxDiagnostics.enable=false must suppress syntax diagnostics even on broken syntax"
        );
        let _ = send_req(&cli_conn, 99, "shutdown", Value::Null);
        cli_conn
            .sender
            .send(Message::Notification(Notification::new(
                "exit".to_owned(),
                Value::Null,
            )))
            .unwrap();
        srv.join().unwrap();
    }
}

#[test]
fn semantic_completion_bounds_postfix_inlay_and_dirty_root_submodule_e2e() {
    let tmp = TempDir::new("p1-p2-sem-e2e");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    let manifest = ws.join("Cargo.toml");
    fs::write(
        &manifest,
        "[package]\nname = \"sem_demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    let sub_path = ws.join("src/sub.rs");
    let sub_src = concat!(
        "use crate::Stats;\n",
        "pub struct Item { pub v: u32 }\n",
        "pub struct Holder;\n",
        "impl Holder {\n",
        "    pub fn get_item(&self) -> Item { Item { v: 1 } }\n",
        "    pub fn read_stats(&self, s: &Stats) -> usize { s.hits }\n",
        "}\n",
    );
    fs::write(&sub_path, sub_src).unwrap();

    let lib_path = ws.join("src/lib.rs");
    let lib_src = concat!(
        "mod sub;\n",
        "pub struct Stats { pub hits: usize }\n",
        "pub struct Value(pub u32);\n",
        "pub struct Wrapper<T>(pub T);\n",
        "impl<T: Copy> Wrapper<T> { pub fn copy_only(&self) {} }\n",
        "impl<T: Sized> Wrapper<T> { pub fn sized_only(&self) {} }\n",
        "pub enum Event {\n",
        "    WithDepth { depth: usize, code: u32 },\n",
        "}\n",
        "pub fn check_ref_mut(mut stats: Option<Stats>) {\n",
        "    if let Some(ref mut stats) = stats {\n",
        "        let _ = stats.hits;\n",
        "    }\n",
        "}\n",
        "pub fn check_copy_shared_mut(v: Wrapper<& &mut u8>) { v.copy_o }\n",
        "pub fn check_copy_mut_ptr(v: Wrapper<&mut *const u8>) { v.copy_o }\n",
        "pub fn check_copy_plain_struct(v: Wrapper<Value>) { v.copy_o }\n",
        "pub fn check_sized_array(v: Wrapper<[u8; 4]>) { v.sized_o }\n",
        "pub fn check_postfix_u32_if(x: u32) { x.if }\n",
        "pub fn check_postfix_u32_while(x: u32) { x.while }\n",
        "pub fn check_postfix_bool_if(x: bool) { x.if }\n",
        "pub fn check_existing_brace(depth: usize, code: u32) -> Event {\n",
        "    Event::WithDe { depth, code }\n",
        "}\n",
        "pub fn check_sub(h: sub::Holder) -> u32 { h.get_item().v }\n",
    );
    fs::write(&lib_path, lib_src).unwrap();

    let root_uri = Url::from_file_path(&ws).unwrap().to_string();
    let lib_uri = Url::from_file_path(&lib_path).unwrap().to_string();
    let sub_uri = Url::from_file_path(&sub_path).unwrap().to_string();

    let (srv_conn, cli_conn) = Connection::memory();
    let cfg = LspConfig {
        manifest_path: Some(manifest),
        world_path: Some(tmp.0.join("world.ridx")),
        shards_dir: Some(tmp.0.join("shards")),
        include_std: false,
        diagnostics: false,
        syntax_diagnostics: false,
        syntax_diagnostics_forced_off: true,
        threads: 2,
        isolate_indexer: false,
        ..LspConfig::default()
    };
    let srv = std::thread::spawn(move || {
        run_with_connection(&srv_conn, cfg).expect("lsp server");
    });

    let _ = send_req(
        &cli_conn,
        1,
        "initialize",
        json!({
            "rootUri": root_uri,
            "capabilities": {
                "textDocument": {
                    "completion": { "completionItem": { "snippetSupport": true } }
                }
            }
        }),
    );
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();
    wait_index_done(&cli_conn);
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({ "textDocument": { "uri": lib_uri, "languageId": "rust", "version": 1, "text": lib_src } }),
        )))
        .unwrap();
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({ "textDocument": { "uri": sub_uri, "languageId": "rust", "version": 1, "text": sub_src } }),
        )))
        .unwrap();

    let lines: Vec<&str> = lib_src.lines().collect();
    let mut req_id = 10i32;
    let mut complete_at = |needle: &str, token: &str| -> Vec<Value> {
        let ln = lines
            .iter()
            .position(|l| l.contains(needle))
            .expect("needle line");
        let col = lines[ln].find(token).expect("token") + token.len();
        req_id += 1;
        let resp = send_req(
            &cli_conn,
            req_id,
            "textDocument/completion",
            json!({
                "textDocument": { "uri": lib_uri },
                "position": { "line": ln, "character": col }
            }),
        );
        resp["items"].as_array().cloned().unwrap_or_default()
    };

    // 1. Copy bounds on nested refs/raw ptrs & plain non-Copy struct
    assert!(
        complete_at("check_copy_shared_mut", "v.copy_o")
            .iter()
            .any(|i| i["label"] == "copy_only"),
        "& &mut u8 is Copy"
    );
    assert!(
        !complete_at("check_copy_mut_ptr", "v.copy_o")
            .iter()
            .any(|i| i["label"] == "copy_only"),
        "&mut *const u8 is NOT Copy"
    );
    assert!(
        !complete_at("check_copy_plain_struct", "v.copy_o")
            .iter()
            .any(|i| i["label"] == "copy_only"),
        "plain workspace struct Value without #[derive(Copy)] is NOT Copy"
    );

    // 2. Fixed-size array [u8; 4] satisfies Sized
    assert!(
        complete_at("check_sized_array", "v.sized_o")
            .iter()
            .any(|i| i["label"] == "sized_only"),
        "[u8; 4] must satisfy Sized"
    );

    // 3. Postfix template receiver type filtering
    assert!(
        !complete_at("check_postfix_u32_if", "x.if")
            .iter()
            .any(|i| i["label"] == "if"),
        "u32 must not offer .if postfix template"
    );
    assert!(
        !complete_at("check_postfix_u32_while", "x.while")
            .iter()
            .any(|i| i["label"] == "while"),
        "u32 must not offer .while postfix template"
    );
    assert!(
        complete_at("check_postfix_bool_if", "x.if")
            .iter()
            .any(|i| i["label"] == "if"),
        "bool must offer .if postfix template"
    );

    // 4. Existing record brace suppresses duplicate `{ depth, code }` snippet
    let ev_items = complete_at("Event::WithDe { depth, code }", "WithDe");
    let wd = ev_items
        .iter()
        .find(|i| i["label"] == "WithDepth")
        .expect("WithDepth candidate");
    let wd_ins = wd
        .get("insertText")
        .and_then(Value::as_str)
        .unwrap_or(wd["label"].as_str().unwrap_or(""));
    assert_eq!(
        wd_ins, "WithDepth",
        "existing record brace must suppress duplicate field snippet: {wd:?}"
    );

    // 5. Inlay hint preserves `&mut Stats` for `if let Some(ref mut stats) = stats`
    req_id += 1;
    let inlays = send_req(
        &cli_conn,
        req_id,
        "textDocument/inlayHint",
        json!({
            "textDocument": { "uri": lib_uri },
            "range": {
                "start": { "line": 9, "character": 0 },
                "end": { "line": 14, "character": 0 }
            }
        }),
    );
    let has_mut_stats = inlays.as_array().is_some_and(|arr| {
        arr.iter().any(|h| {
            let lbl = h["label"].as_str().map(str::to_owned).unwrap_or_else(|| {
                h["label"]
                    .as_array()
                    .map(|parts| {
                        parts
                            .iter()
                            .filter_map(|p| p["value"].as_str())
                            .collect::<String>()
                    })
                    .unwrap_or_default()
            });
            lbl.contains("&mut Stats")
        })
    });
    assert!(
        has_mut_stats,
        "expected `&mut Stats` inlay hint on `ref mut stats`: {inlays:?}"
    );

    // 6. Unsaved enum record variant generates `{ ${1:key}, ${2:value} }$0` even in DirtyOverlay,
    //    AND dirtying `lib.rs` must NOT shadow submodule `sub.rs` imports/resolution!
    let dirty_lib = format!(
        "{lib_src}\nenum LiveEvt {{ Insert {{ key: u32, value: u32 }} }}\nfn mk() -> LiveEvt {{ LiveEvt::Ins }}\n"
    );
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didChange".to_owned(),
            json!({
                "textDocument": { "uri": lib_uri, "version": 2 },
                "contentChanges": [{ "text": dirty_lib }]
            }),
        )))
        .unwrap();
    let dlines: Vec<&str> = dirty_lib.lines().collect();
    let dln = dlines.len() - 1;
    let dcol = dlines[dln].find("Ins").unwrap() + 3;
    req_id += 1;
    let live_comp = send_req(
        &cli_conn,
        req_id,
        "textDocument/completion",
        json!({
            "textDocument": { "uri": lib_uri },
            "position": { "line": dln, "character": dcol }
        }),
    );
    let ins_item = live_comp["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["label"] == "Insert")
        .expect("unsaved LiveEvt::Insert candidate");
    assert_eq!(
        ins_item["insertText"],
        json!("Insert { ${1:key}, ${2:value} }$0"),
        "unsaved overlay enum record variant must expand field snippet: {ins_item:?}"
    );

    // 7. Dirtying `lib.rs` must NOT shadow `use crate::Stats;` inside out-of-line `sub.rs`!
    let sub_lines: Vec<&str> = sub_src.lines().collect();
    let sln = sub_lines
        .iter()
        .position(|l| l.contains("read_stats"))
        .unwrap();
    let scol = sub_lines[sln].find("Stats").unwrap() + 1;
    req_id += 1;
    let sub_def = send_req(
        &cli_conn,
        req_id,
        "textDocument/definition",
        json!({
            "textDocument": { "uri": sub_uri },
            "position": { "line": sln, "character": scol }
        }),
    );
    let sub_def_arr = sub_def.as_array().expect("sub.rs Stats def array");
    assert_eq!(
        sub_def_arr.len(),
        1,
        "dirtying lib.rs must not shadow sub.rs imports: {sub_def:?}"
    );
    assert_eq!(
        sub_def_arr[0]["uri"],
        json!(lib_uri),
        "Stats in sub.rs must resolve to lib.rs even when lib.rs is dirty: {sub_def:?}"
    );

    let _ = send_req(&cli_conn, 999, "shutdown", Value::Null);
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "exit".to_owned(),
            Value::Null,
        )))
        .unwrap();
    srv.join().unwrap();
}

#[test]
fn conditional_auto_import_strict_resolve_insert_replace_mid_ident_utf16_crlf_e2e() {
    let tmp = TempDir::new("lsp-cond-auto-import");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"cond_imp_demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    let lib_path = ws.join("src/lib.rs");
    let base_src = "pub mod target { pub trait Display {} }\n";
    fs::write(&lib_path, base_src).unwrap();

    let root_uri = Url::from_file_path(&ws).unwrap().to_string();
    let lib_uri = Url::from_file_path(&lib_path).unwrap().to_string();

    for insert_replace_support in [true, false] {
        let (srv_conn, cli_conn) = Connection::memory();
        let cfg = LspConfig {
            manifest_path: Some(ws.join("Cargo.toml")),
            world_path: Some(tmp.0.join(format!("world_{insert_replace_support}.ridx"))),
            shards_dir: Some(tmp.0.join(format!("shards_{insert_replace_support}"))),
            include_std: false,
            diagnostics: false,
            threads: 2,
            isolate_indexer: false,
            ..LspConfig::default()
        };
        let srv = std::thread::spawn(move || {
            run_with_connection(&srv_conn, cfg).expect("lsp server");
        });

        // Strict client: declares resolveSupport WITHOUT `textEdit`!
        let _ = send_req(
            &cli_conn,
            1,
            "initialize",
            json!({
                "rootUri": root_uri,
                "capabilities": {
                    "general": { "positionEncodings": ["utf-16"] },
                    "textDocument": {
                        "completion": {
                            "contextSupport": true,
                            "completionItem": {
                                "snippetSupport": true,
                                "labelDetailsSupport": true,
                                "insertReplaceSupport": insert_replace_support,
                                "resolveSupport": {
                                    "properties": ["detail", "documentation", "additionalTextEdits", "command"]
                                }
                            }
                        }
                    }
                }
            }),
        );
        cli_conn
            .sender
            .send(Message::Notification(Notification::new(
                "initialized".to_owned(),
                json!({}),
            )))
            .unwrap();
        wait_index_done(&cli_conn);

        // Case 1: Inactive #[cfg(any())] + CRLF + non-BMP UTF-16 comment + mid-identifier `Displa|y`
        let crlf_mid = "pub mod target { pub trait Display {} }\r\nmod example {\r\n    #[cfg(any())]\r\n    use crate::target::Display;\r\n    /* 列🧩 */ fn show<T: Display>() {}\r\n}\r\n";
        cli_conn
            .sender
            .send(Message::Notification(Notification::new(
                "textDocument/didOpen".to_owned(),
                json!({
                    "textDocument": {
                        "uri": lib_uri,
                        "languageId": "rust",
                        "version": 1,
                        "text": crlf_mid
                    }
                }),
            )))
            .unwrap();
        let line4 = crlf_mid.split("\r\n").nth(4).unwrap();
        let byte_cur = line4.find("Display").unwrap() + "Displa".len();
        let utf16_cur: usize = line4[..byte_cur].encode_utf16().count();
        let utf16_start: usize = line4[..line4.find("Display").unwrap()]
            .encode_utf16()
            .count();
        let utf16_end: usize = line4[..line4.find("Display").unwrap() + "Display".len()]
            .encode_utf16()
            .count();

        let comp = send_req(
            &cli_conn,
            2,
            "textDocument/completion",
            json!({
                "textDocument": { "uri": lib_uri },
                "position": { "line": 4, "character": utf16_cur }
            }),
        );
        let disp = comp["items"]
            .as_array()
            .unwrap()
            .iter()
            .find(|i| i["label"] == "Display")
            .expect("Display candidate under inactive cfg");
        let te = disp
            .get("textEdit")
            .expect("initial CompletionItem MUST carry primary textEdit for inactive cfg");
        assert_eq!(te["newText"], json!("crate::target::Display"));
        if insert_replace_support {
            assert_eq!(
                te["insert"],
                json!({
                    "start": { "line": 4, "character": utf16_start },
                    "end": { "line": 4, "character": utf16_cur }
                })
            );
            assert_eq!(
                te["replace"],
                json!({
                    "start": { "line": 4, "character": utf16_start },
                    "end": { "line": 4, "character": utf16_end }
                })
            );
        } else {
            assert_eq!(
                te["range"],
                json!({
                    "start": { "line": 4, "character": utf16_start },
                    "end": { "line": 4, "character": utf16_end }
                })
            );
        }

        // Case 2: CRLF normal auto-import preserves `\r\n` (no bare `\n`)
        let crlf_plain = "pub mod target { pub trait Display {} }\r\nmod plain {\r\n    fn show<T: Displa>() {}\r\n}\r\n";
        cli_conn
            .sender
            .send(Message::Notification(Notification::new(
                "textDocument/didChange".to_owned(),
                json!({
                    "textDocument": { "uri": lib_uri, "version": 2 },
                    "contentChanges": [{ "text": crlf_plain }]
                }),
            )))
            .unwrap();
        let p_line2 = crlf_plain.split("\r\n").nth(2).unwrap();
        let p_col = p_line2.find("Displa").unwrap() + "Displa".len();
        let comp2 = send_req(
            &cli_conn,
            3,
            "textDocument/completion",
            json!({
                "textDocument": { "uri": lib_uri },
                "position": { "line": 2, "character": p_col }
            }),
        );
        let disp2 = comp2["items"]
            .as_array()
            .unwrap()
            .iter()
            .find(|i| i["label"] == "Display")
            .expect("Display candidate in plain CRLF mod");
        let resolved2 = send_req(&cli_conn, 4, "completionItem/resolve", disp2.clone());
        let add_edits = resolved2["additionalTextEdits"]
            .as_array()
            .expect("additionalTextEdits for CRLF auto-import");
        assert_eq!(add_edits.len(), 1);
        let nt = add_edits[0]["newText"].as_str().unwrap();
        assert!(
            nt.contains("use crate::target::Display;") && nt.ends_with("\r\n"),
            "CRLF document auto-import must preserve CRLF: {nt:?}"
        );
        assert!(
            !nt.replace("\r\n", "").contains('\n'),
            "CRLF auto-import must not contain bare LF: {nt:?}"
        );

        let _ = send_req(&cli_conn, 99, "shutdown", Value::Null);
        cli_conn
            .sender
            .send(Message::Notification(Notification::new(
                "exit".to_owned(),
                Value::Null,
            )))
            .unwrap();
        srv.join().unwrap();
    }
}

#[test]
fn cold_start_degraded_lexical_fallback_recovery_and_isolation() {
    let wait_progress_end = |cli: &Connection| -> String {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while std::time::Instant::now() < deadline {
            if let Ok(msg) = cli
                .receiver
                .recv_timeout(std::time::Duration::from_millis(100))
            {
                match msg {
                    Message::Request(r) => {
                        let _ = cli
                            .sender
                            .send(Message::Response(lsp_server::Response::new_ok(
                                r.id,
                                Value::Null,
                            )));
                    }
                    Message::Notification(n)
                        if n.method == "$/progress"
                            && n.params.pointer("/value/kind").and_then(Value::as_str)
                                == Some("end") =>
                    {
                        return n
                            .params
                            .pointer("/value/message")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_owned();
                    }
                    _ => {}
                }
            }
        }
        panic!("timed out waiting for $/progress end");
    };

    // 1. Broken TOML: lexical local-variable F12 handles shadowing, params, destructuring,
    //    CRLF, non-BMP UTF-16, comments, strings, unsaved edits, and typeDefinition stays null!
    {
        let tmp = TempDir::new("lsp-broken-toml-lexical");
        let ws = tmp.0.join("ws");
        fs::create_dir_all(ws.join("src")).unwrap();
        fs::write(
            ws.join("Cargo.toml"),
            "[package]\nname = \"bad\"\n[broken\n",
        )
        .unwrap();
        let src = "struct Pair { b: u32 }\r\nfn demo(p: u32, pair: Pair) -> u32 {\r\n    let n = 1u32;\r\n    let n = n + p;\r\n    let (a, Pair { b }) = (n, pair);\r\n    /* 🚀 */ let _s = \"n\"; // n\r\n    /* 🚀 */ a + b + n + helper::n\r\n}\r\n";
        let lib_rs = ws.join("src/lib.rs");
        fs::write(&lib_rs, src).unwrap();

        let (srv_conn, cli_conn) = Connection::memory();
        let cfg = LspConfig {
            manifest_path: Some(ws.join("Cargo.toml")),
            world_path: Some(tmp.0.join("world.ridx")),
            shards_dir: Some(tmp.0.join("shards")),
            include_std: false,
            threads: 2,
            ..LspConfig::default()
        };
        let srv = std::thread::spawn(move || run_with_connection(&srv_conn, cfg).unwrap());
        let _ = send_req(
            &cli_conn,
            1,
            "initialize",
            json!({
                "rootUri": rsym_lsp::proto::path_to_uri(&ws).unwrap(),
                "capabilities": { "textDocument": { "definition": { "linkSupport": true } } }
            }),
        );
        cli_conn
            .sender
            .send(Message::Notification(Notification::new(
                "initialized".to_owned(),
                json!({}),
            )))
            .unwrap();
        let end_msg = wait_progress_end(&cli_conn);
        assert!(
            end_msg.to_ascii_lowercase().contains("manifest"),
            "broken TOML must report manifest error: {end_msg}"
        );

        let lib_uri = rsym_lsp::proto::path_to_uri(&lib_rs).unwrap();
        cli_conn
            .sender
            .send(Message::Notification(Notification::new(
                "textDocument/didOpen".to_owned(),
                json!({ "textDocument": { "uri": lib_uri, "languageId": "rust", "version": 1, "text": src } }),
            )))
            .unwrap();

        let utf16_of = |text: &str, needle: &str, tok: &str| -> (u32, u32) {
            let base = text.find(needle).unwrap();
            let off = base + needle.find(tok).unwrap();
            let pre = &text[..off];
            let line = pre.bytes().filter(|&b| b == b'\n').count() as u32;
            let line_start = pre.rfind('\n').map(|i| i + 1).unwrap_or(0);
            let col = text[line_start..off].encode_utf16().count() as u32;
            (line, col)
        };

        // Shadowed `n` on last line points to second `let n` (line 3), NOT first `let n` (line 2)!
        let (ln, cn) = utf16_of(src, "a + b + n + helper::n", "n + helper");
        let res_n = send_req(
            &cli_conn,
            2,
            "textDocument/definition",
            json!({ "textDocument": { "uri": lib_uri }, "position": { "line": ln, "character": cn } }),
        );
        assert_eq!(res_n[0]["targetSelectionRange"]["start"]["line"], 3);

        // Parameter `p` on line 3 points to param `p` on line 1!
        let (lp, cp) = utf16_of(src, "let n = n + p;", "p;");
        let res_p = send_req(
            &cli_conn,
            3,
            "textDocument/definition",
            json!({ "textDocument": { "uri": lib_uri }, "position": { "line": lp, "character": cp } }),
        );
        assert_eq!(res_p[0]["targetSelectionRange"]["start"]["line"], 1);

        // Destructured `b` on line 6 (after non-BMP emoji `🚀` and CRLF!) points to line 4!
        let (lb, cb) = utf16_of(src, "a + b + n", "b + n");
        let res_b = send_req(
            &cli_conn,
            4,
            "textDocument/definition",
            json!({ "textDocument": { "uri": lib_uri }, "position": { "line": lb, "character": cb } }),
        );
        assert_eq!(res_b[0]["targetSelectionRange"]["start"]["line"], 4);

        // `typeDefinition` MUST NEVER return a local variable declaration!
        let res_td = send_req(
            &cli_conn,
            5,
            "textDocument/typeDefinition",
            json!({ "textDocument": { "uri": lib_uri }, "position": { "line": ln, "character": cn } }),
        );
        assert!(
            res_td.is_null(),
            "typeDefinition must stay null without engine: {res_td:?}"
        );

        // Qualified `helper::n`, string `"n"`, and comment `// n` MUST return empty!
        for (req_id, needle, tok) in [(6, "helper::n", "n"), (7, "\"n\"", "n"), (8, "// n", "n")] {
            let (l, c) = utf16_of(src, needle, tok);
            let r = send_req(
                &cli_conn,
                req_id,
                "textDocument/definition",
                json!({ "textDocument": { "uri": lib_uri }, "position": { "line": l, "character": c } }),
            );
            assert!(
                r.is_null() || r.as_array().is_some_and(Vec::is_empty),
                "non-local `{needle}` must return empty: {r:?}"
            );
        }

        // Unsaved edit adds `let live_var = 7; live_var`: lexical F12 immediately resolves it!
        let unsaved =
            format!("{src}fn live() -> u32 {{\r\n    let live_var = 7;\r\n    live_var\r\n}}\r\n");
        cli_conn
            .sender
            .send(Message::Notification(Notification::new(
                "textDocument/didChange".to_owned(),
                json!({
                    "textDocument": { "uri": lib_uri, "version": 2 },
                    "contentChanges": [{ "text": unsaved }]
                }),
            )))
            .unwrap();
        let (ll, cl) = utf16_of(&unsaved, "\n    live_var\r\n", "live_var");
        let res_live = send_req(
            &cli_conn,
            9,
            "textDocument/definition",
            json!({ "textDocument": { "uri": lib_uri }, "position": { "line": ll, "character": cl } }),
        );
        assert_eq!(
            res_live[0]["targetSelectionRange"]["start"]["line"],
            ll - 1,
            "unsaved local binding must resolve lexically: {res_live:?}"
        );

        let _ = send_req(&cli_conn, 99, "shutdown", Value::Null);
        cli_conn
            .sender
            .send(Message::Notification(Notification::new(
                "exit".to_owned(),
                Value::Null,
            )))
            .unwrap();
        srv.join().unwrap();
    }

    // 2. Cold-start missing dep -> degraded 4/5 -> unsaved edit + repair -> full 5/5 ->
    //    warm dep-removal invalidates stale member edge + two-window degraded isolation!
    {
        let tmp = TempDir::new("lsp-degraded-recovery-2win");
        let ws = tmp.0.join("ws");
        for d in ["app/src", "helper/src", "extra/src"] {
            fs::create_dir_all(ws.join(d)).unwrap();
        }
        fs::write(
            ws.join("Cargo.toml"),
            "[workspace]\nmembers = [\"app\", \"helper\"]\nexclude = [\"extra\"]\nresolver = \"2\"\n",
        )
        .unwrap();
        fs::write(
            ws.join("helper/Cargo.toml"),
            "[package]\nname = \"helper\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        fs::write(
            ws.join("helper/src/lib.rs"),
            "pub fn other() -> u32 { 3 }\n",
        )
        .unwrap();
        fs::write(
            ws.join("extra/Cargo.toml"),
            "[package]\nname = \"extra\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        fs::write(
            ws.join("extra/src/lib.rs"),
            "pub fn outside() -> u32 { 4 }\n",
        )
        .unwrap();
        let healthy_app_toml = "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nhelper = { path = \"../helper\" }\nextra = { path = \"../extra\" }\n";
        let broken_app_toml = format!("{healthy_app_toml}rsym-fixture-ghost-dep = \"=0.0.0\"\n");
        fs::write(ws.join("app/Cargo.toml"), &broken_app_toml).unwrap();
        let app_src = "mod inner;\nfn same() -> u32 { 1 }\npub fn run() -> u32 { let n = 1u32; n + same() + inner::value() + helper::other() + extra::outside() }\n";
        let app_lib = ws.join("app/src/lib.rs");
        fs::write(&app_lib, app_src).unwrap();
        fs::write(ws.join("app/src/inner.rs"), "pub fn value() -> u32 { 2 }\n").unwrap();

        let world_path = ws.join(".rsym/world.ridx");
        let shards_dir = tmp.0.join("shards");

        // Launch Window 1 & Window 2 concurrently on the broken workspace!
        let start_window = |ws: PathBuf, world_path: PathBuf, shards_dir: PathBuf| {
            let (srv_conn, cli_conn) = Connection::memory();
            let cfg = LspConfig {
                manifest_path: Some(ws.join("Cargo.toml")),
                world_path: Some(world_path),
                shards_dir: Some(shards_dir),
                include_std: false,
                threads: 2,
                ..LspConfig::default()
            };
            let srv = std::thread::spawn(move || run_with_connection(&srv_conn, cfg).unwrap());
            let _ = send_req(
                &cli_conn,
                1,
                "initialize",
                json!({ "rootUri": rsym_lsp::proto::path_to_uri(&ws).unwrap(), "capabilities": {} }),
            );
            cli_conn
                .sender
                .send(Message::Notification(Notification::new(
                    "initialized".to_owned(),
                    json!({}),
                )))
                .unwrap();
            let msg = wait_progress_end(&cli_conn);
            (cli_conn, srv, msg)
        };

        let (cli1, srv1, msg1) = start_window(ws.clone(), world_path.clone(), shards_dir.clone());
        let (cli2, srv2, msg2) = start_window(ws.clone(), world_path.clone(), shards_dir.clone());
        assert!(msg1.contains("Workspace-only"), "win1 degraded: {msg1}");
        assert!(msg2.contains("Workspace-only"), "win2 degraded: {msg2}");
        assert!(
            !world_path.exists(),
            "degraded startup must NOT create canonical world.ridx"
        );

        // Shut down Window 1 and verify Window 2 still resolves 4/5 cleanly!
        let _ = send_req(&cli1, 99, "shutdown", Value::Null);
        cli1.sender
            .send(Message::Notification(Notification::new(
                "exit".to_owned(),
                Value::Null,
            )))
            .unwrap();
        srv1.join().unwrap();

        let app_uri = rsym_lsp::proto::path_to_uri(&app_lib).unwrap();
        cli2.sender
            .send(Message::Notification(Notification::new(
                "textDocument/didOpen".to_owned(),
                json!({ "textDocument": { "uri": app_uri, "languageId": "rust", "version": 1, "text": app_src } }),
            )))
            .unwrap();

        let probe_key = |cli: &Connection, id: i32, text: &str, key: &str| -> Option<String> {
            let line2 = text.lines().nth(2).unwrap();
            let col = (line2.find(key).unwrap() + if key == "n +" { 0 } else { 2 }) as u32;
            let r = send_req(
                cli,
                id,
                "textDocument/definition",
                json!({ "textDocument": { "uri": app_uri }, "position": { "line": 2, "character": col } }),
            );
            r.as_array()
                .and_then(|a| a.first())
                .and_then(|loc| loc["uri"].as_str())
                .map(str::to_owned)
        };

        assert!(probe_key(&cli2, 10, app_src, "n +").is_some());
        assert!(probe_key(&cli2, 11, app_src, "same").is_some());
        assert!(probe_key(&cli2, 12, app_src, "value").is_some_and(|u| u.ends_with("inner.rs")));
        assert!(
            probe_key(&cli2, 13, app_src, "other")
                .is_some_and(|u| u.ends_with("helper/src/lib.rs"))
        );
        assert!(probe_key(&cli2, 14, app_src, "outside").is_none());

        // Add unsaved edit in Window 2, repair Cargo.toml, and invoke `rsym.retryIndex`!
        let dirty_src = format!(
            "{app_src}fn unsaved_only() -> u32 {{ 9 }}\nfn call_u() -> u32 {{ unsaved_only() }}\n"
        );
        cli2.sender
            .send(Message::Notification(Notification::new(
                "textDocument/didChange".to_owned(),
                json!({
                    "textDocument": { "uri": app_uri, "version": 2 },
                    "contentChanges": [{ "text": dirty_src }]
                }),
            )))
            .unwrap();
        fs::write(ws.join("app/Cargo.toml"), healthy_app_toml).unwrap();
        let _ = send_req(
            &cli2,
            15,
            "workspace/executeCommand",
            json!({ "command": "rsym.retryIndex" }),
        );
        let rec_msg = wait_progress_end(&cli2);
        assert!(
            rec_msg.contains("Indexed"),
            "recovery must produce full index: {rec_msg}"
        );
        assert!(
            world_path.is_file(),
            "recovery must publish canonical world.ridx"
        );

        // All 5 + unsaved function MUST resolve in the same process!
        assert!(
            probe_key(&cli2, 16, &dirty_src, "outside")
                .is_some_and(|u| u.ends_with("extra/src/lib.rs"))
        );
        let u_line = dirty_src.lines().count() as u32 - 1;
        let u_col = dirty_src
            .lines()
            .last()
            .unwrap()
            .find("unsaved_only")
            .unwrap() as u32
            + 2;
        let u_res = send_req(
            &cli2,
            17,
            "textDocument/definition",
            json!({ "textDocument": { "uri": app_uri }, "position": { "line": u_line, "character": u_col } }),
        );
        assert_eq!(u_res[0]["range"]["start"]["line"], u_line - 1);

        // Now REMOVE `helper` dependency while adding a broken dep -> stale `helper` edge MUST NOT masquerade!
        let removed_helper_toml = "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nextra = { path = \"../extra\" }\nrsym-fixture-ghost-dep = \"=0.0.0\"\n";
        fs::write(ws.join("app/Cargo.toml"), removed_helper_toml).unwrap();
        cli2.sender
            .send(Message::Notification(Notification::new(
                "workspace/didChangeWatchedFiles".to_owned(),
                json!({ "changes": [{ "uri": rsym_lsp::proto::path_to_uri(&ws.join("app/Cargo.toml")).unwrap(), "type": 2 }] }),
            )))
            .unwrap();
        let deg2 = wait_progress_end(&cli2);
        assert!(
            deg2.contains("Workspace-only"),
            "changed member deps must drop stale full engine: {deg2}"
        );
        assert!(
            probe_key(&cli2, 18, &dirty_src, "other").is_none(),
            "removed helper dependency must NOT keep stale jump"
        );

        let _ = send_req(&cli2, 99, "shutdown", Value::Null);
        cli2.sender
            .send(Message::Notification(Notification::new(
                "exit".to_owned(),
                Value::Null,
            )))
            .unwrap();
        srv2.join().unwrap();
    }
}

#[test]
fn cross_file_dirty_overlay_method_add_undo_redo_and_world_swap() {
    let tmp = TempDir::new("nav_overlay_add_undo_redo");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"overlay_nav\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    let main_base = "mod hiargs;\nuse hiargs::HiArgs;\nfn main() { let _ = HiArgs::new(); }\n";
    let hiargs_base = "pub struct HiArgs;\nimpl HiArgs { pub fn new() -> Self { Self } }\n";
    let main_rs = ws.join("src/main.rs");
    let hiargs_rs = ws.join("src/hiargs.rs");
    fs::write(&main_rs, main_base).unwrap();
    fs::write(&hiargs_rs, hiargs_base).unwrap();

    let (cli, srv_conn) = Connection::memory();
    let cfg = LspConfig {
        manifest_path: Some(ws.join("Cargo.toml")),
        world_path: Some(tmp.0.join(".rsym/world.ridx")),
        shards_dir: Some(tmp.0.join(".rsym/shards")),
        include_std: false,
        diagnostics: false,
        threads: 2,
        isolate_indexer: false,
        ..LspConfig::default()
    };
    let srv = std::thread::spawn(move || {
        run_with_connection(&srv_conn, cfg).expect("lsp server run");
    });

    let root_uri = rsym_lsp::proto::path_to_uri(&ws).unwrap();
    let main_uri = rsym_lsp::proto::path_to_uri(&main_rs).unwrap();
    let hiargs_uri = rsym_lsp::proto::path_to_uri(&hiargs_rs).unwrap();
    let _ = send_req(
        &cli,
        1,
        "initialize",
        json!({
            "rootUri": root_uri,
            "capabilities": { "window": { "workDoneProgress": true } }
        }),
    );
    cli.sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();
    wait_index_done(&cli);

    let main_dirty = format!(
        "{main_base}\nfn nav_overlay_use(args: &HiArgs) -> bool {{ args.nav_overlay_probe() }}\n"
    );
    let hiargs_added = format!(
        "{hiargs_base}\nimpl HiArgs {{ pub(crate) fn nav_overlay_probe(&self) -> bool {{ true }} }}\n"
    );
    let hiargs_added_v2 = format!(
        "{hiargs_base}\n// shifted line after swap\nimpl HiArgs {{ pub(crate) fn nav_overlay_probe(&self) -> bool {{ true }} }}\n"
    );

    cli.sender
        .send(Message::Notification(Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({ "textDocument": { "uri": main_uri, "languageId": "rust", "version": 1, "text": main_dirty } }),
        )))
        .unwrap();
    cli.sender
        .send(Message::Notification(Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({ "textDocument": { "uri": hiargs_uri, "languageId": "rust", "version": 1, "text": hiargs_base } }),
        )))
        .unwrap();

    let probe_line = main_dirty.lines().count() as u32 - 1;
    let probe_col = main_dirty
        .lines()
        .last()
        .unwrap()
        .find("nav_overlay_probe")
        .unwrap() as u32
        + 3;

    let mut req_id = 10;
    let mut check_state = |expect_present: bool, expect_def_line: Option<u32>, label: &str| {
        req_id += 1;
        let def = send_req(
            &cli,
            req_id,
            "textDocument/definition",
            json!({ "textDocument": { "uri": main_uri }, "position": { "line": probe_line, "character": probe_col } }),
        );
        req_id += 1;
        let hov = send_req(
            &cli,
            req_id,
            "textDocument/hover",
            json!({ "textDocument": { "uri": main_uri }, "position": { "line": probe_line, "character": probe_col } }),
        );
        let has_def = def.as_array().is_some_and(|a| !a.is_empty());
        let has_hov = !hov.is_null();
        assert_eq!(has_def, expect_present, "{label}: def={def:?}");
        assert_eq!(has_hov, expect_present, "{label}: hov={hov:?}");
        if let Some(exp_line) = expect_def_line {
            let loc = &def.as_array().unwrap()[0];
            let got_line = loc
                .pointer("/targetSelectionRange/start/line")
                .or_else(|| loc.pointer("/range/start/line"))
                .and_then(Value::as_u64)
                .unwrap() as u32;
            assert_eq!(
                got_line, exp_line,
                "{label}: def target line mismatch: {loc:?}"
            );
            let htext = hov
                .pointer("/contents/value")
                .and_then(Value::as_str)
                .unwrap_or("");
            assert!(
                htext.contains("nav_overlay_probe"),
                "{label}: hover must name nav_overlay_probe: {htext}"
            );
        }
    };

    let set_hiargs = |ver: i32, text: &str| {
        cli.sender
            .send(Message::Notification(Notification::new(
                "textDocument/didChange".to_owned(),
                json!({
                    "textDocument": { "uri": hiargs_uri, "version": ver },
                    "contentChanges": [{ "text": text }]
                }),
            )))
            .unwrap();
    };

    // Round 1: none -> add -> undo -> redo (pure dirty overlay).
    check_state(false, None, "r1_none");
    set_hiargs(2, &hiargs_added);
    check_state(true, Some(3), "r1_add");
    set_hiargs(3, hiargs_base);
    check_state(false, None, "r1_undo");
    set_hiargs(4, &hiargs_added);
    check_state(true, Some(3), "r1_redo");

    // Round 2: trigger a full world swap while both files remain unsaved/dirty, then verify
    // none -> add (shifted line) -> undo -> redo reflect latest unsaved text cleanly.
    fs::write(
        ws.join("src/extra.rs"),
        "pub fn extra_trigger() -> u32 { 1 }\n",
    )
    .unwrap();
    fs::write(&main_rs, format!("{main_base}mod extra;\n")).unwrap();
    cli.sender
        .send(Message::Notification(Notification::new(
            "workspace/didChangeWatchedFiles".to_owned(),
            json!({ "changes": [{ "uri": main_uri, "type": 2 }] }),
        )))
        .unwrap();
    wait_index_done(&cli);

    check_state(true, Some(3), "r2_after_swap_kept");
    set_hiargs(5, hiargs_base);
    check_state(false, None, "r2_undo_after_swap");
    set_hiargs(6, &hiargs_added_v2);
    check_state(true, Some(4), "r2_redo_shifted_after_swap");
    set_hiargs(7, hiargs_base);
    check_state(false, None, "r2_undo2_after_swap");
    set_hiargs(8, &hiargs_added_v2);
    check_state(true, Some(4), "r2_redo2_after_swap");

    let _ = send_req(&cli, 999, "shutdown", Value::Null);
    cli.sender
        .send(Message::Notification(Notification::new(
            "exit".to_owned(),
            Value::Null,
        )))
        .unwrap();
    srv.join().unwrap();
}

#[test]
fn warm_degrade_invalidates_changed_external_deps_and_lib_root_without_dual_targets() {
    let run_mode = |mode: &str| {
        let tmp = TempDir::new(&format!("warm_degrade_{mode}"));
        let ws = tmp.0.join("ws");
        fs::create_dir_all(ws.join("app/src")).unwrap();
        fs::create_dir_all(ws.join("helper/src")).unwrap();
        fs::create_dir_all(ws.join("extra/src")).unwrap();
        fs::write(
            ws.join("Cargo.toml"),
            "[workspace]\nmembers=[\"app\",\"helper\"]\nexclude=[\"extra\",\"alt\"]\nresolver=\"2\"\n",
        )
        .unwrap();
        let pkg =
            |n: &str| format!("[package]\nname=\"{n}\"\nversion=\"0.1.0\"\nedition=\"2021\"\n");
        fs::write(ws.join("helper/Cargo.toml"), pkg("helper")).unwrap();
        fs::write(ws.join("extra/Cargo.toml"), pkg("extra")).unwrap();
        let helper_dep = "helper={path=\"../helper\"}\n";
        let extra_dep = "extra={path=\"../extra\"}\n";
        let mut app_toml = format!("{}[dependencies]\n{helper_dep}{extra_dep}", pkg("app"));
        let manifest = ws.join("app/Cargo.toml");
        fs::write(&manifest, &app_toml).unwrap();
        let src = "mod inner;\nfn same() -> u32 { 1 }\npub fn run() -> u32 { let n = 1u32; n + same() + inner::value() + helper::other() + extra::outside() }\n";
        let app_rs = ws.join("app/src/lib.rs");
        fs::write(&app_rs, src).unwrap();
        fs::write(ws.join("app/src/inner.rs"), "pub fn value() -> u32 { 2 }\n").unwrap();
        fs::write(
            ws.join("helper/src/lib.rs"),
            "pub fn other() -> u32 { 3 }\n",
        )
        .unwrap();
        fs::write(
            ws.join("extra/src/lib.rs"),
            "pub fn outside() -> u32 { 4 }\n",
        )
        .unwrap();

        let (cli, srv_conn) = Connection::memory();
        let cfg = LspConfig {
            manifest_path: Some(ws.join("Cargo.toml")),
            world_path: Some(tmp.0.join(".rsym/world.ridx")),
            shards_dir: Some(tmp.0.join(".rsym/shards")),
            include_std: false,
            diagnostics: false,
            threads: 2,
            isolate_indexer: false,
            ..LspConfig::default()
        };
        let srv = std::thread::spawn(move || {
            run_with_connection(&srv_conn, cfg).expect("lsp server run");
        });

        let root_uri = rsym_lsp::proto::path_to_uri(&ws).unwrap();
        let app_uri = rsym_lsp::proto::path_to_uri(&app_rs).unwrap();
        let _ = send_req(
            &cli,
            1,
            "initialize",
            json!({
                "rootUri": root_uri,
                "capabilities": { "window": { "workDoneProgress": true } }
            }),
        );
        cli.sender
            .send(Message::Notification(Notification::new(
                "initialized".to_owned(),
                json!({}),
            )))
            .unwrap();
        wait_index_done(&cli);

        cli.sender
            .send(Message::Notification(Notification::new(
                "textDocument/didOpen".to_owned(),
                json!({ "textDocument": { "uri": app_uri, "languageId": "rust", "version": 1, "text": src } }),
            )))
            .unwrap();

        let mut req_id = 10;
        let mut def_uris = |token: &str| -> Vec<String> {
            req_id += 1;
            let col = src.lines().nth(2).unwrap().find(token).unwrap() as u32 + 2;
            let resp = send_req(
                &cli,
                req_id,
                "textDocument/definition",
                json!({ "textDocument": { "uri": app_uri }, "position": { "line": 2, "character": col } }),
            );
            resp.as_array()
                .map(|a| {
                    a.iter()
                        .filter_map(|x| {
                            x.get("targetUri")
                                .or_else(|| x.get("uri"))
                                .and_then(Value::as_str)
                                .map(str::to_owned)
                        })
                        .collect()
                })
                .unwrap_or_default()
        };

        // Init: all healthy (5/5).
        assert_eq!(def_uris("other").len(), 1);
        assert!(def_uris("other")[0].ends_with("helper/src/lib.rs"));
        assert_eq!(def_uris("outside").len(), 1);
        assert!(def_uris("outside")[0].ends_with("extra/src/lib.rs"));

        let missing = "rsym-fixture-ghost-dep=\"=0.0.0\"\n";
        match mode {
            "warm" => {}
            "rmext" => app_toml = app_toml.replace(extra_dep, ""),
            "rename" => {
                app_toml =
                    app_toml.replace(extra_dep, "renamed={package=\"extra\",path=\"../extra\"}\n")
            }
            "swapext" => {
                fs::create_dir_all(ws.join("alt/src")).unwrap();
                fs::write(
                    ws.join("alt/Cargo.toml"),
                    format!("{}[workspace]\n", pkg("extra")),
                )
                .unwrap();
                fs::write(
                    ws.join("alt/src/lib.rs"),
                    "pub fn outside() -> u32 { 88 }\n",
                )
                .unwrap();
                app_toml = app_toml.replace("../extra", "../alt");
            }
            "rootchange" => {
                fs::write(
                    ws.join("helper/src/newlib.rs"),
                    "pub fn other() -> u32 { 87 }\n",
                )
                .unwrap();
                fs::write(
                    ws.join("helper/Cargo.toml"),
                    format!("{}[lib]\npath=\"src/newlib.rs\"\n", pkg("helper")),
                )
                .unwrap();
            }
            _ => unreachable!(),
        }

        // Degrade phase.
        fs::write(&manifest, format!("{app_toml}{missing}")).unwrap();
        cli.sender
            .send(Message::Notification(Notification::new(
                "workspace/didChangeWatchedFiles".to_owned(),
                json!({ "changes": [{ "uri": rsym_lsp::proto::path_to_uri(&manifest).unwrap(), "type": 2 }] }),
            )))
            .unwrap();
        wait_index_done(&cli);

        let deg_other = def_uris("other");
        let deg_outside = def_uris("outside");
        match mode {
            "warm" => {
                assert_eq!(deg_other.len(), 1);
                assert!(deg_other[0].ends_with("helper/src/lib.rs"));
                assert_eq!(deg_outside.len(), 1);
                assert!(deg_outside[0].ends_with("extra/src/lib.rs"));
            }
            "rmext" | "rename" | "swapext" => {
                assert_eq!(deg_other.len(), 1);
                assert!(
                    deg_outside.is_empty(),
                    "{mode} degrade must drop stale extra: {deg_outside:?}"
                );
            }
            "rootchange" => {
                assert_eq!(
                    deg_other.len(),
                    1,
                    "rootchange degrade must have 1 target: {deg_other:?}"
                );
                assert!(
                    deg_other[0].ends_with("helper/src/newlib.rs"),
                    "rootchange degrade must point to newlib.rs: {deg_other:?}"
                );
                assert!(
                    ws.join("helper/src/lib.rs").is_file(),
                    "old lib.rs must still exist on disk"
                );
            }
            _ => unreachable!(),
        }

        // Recover phase.
        fs::write(&manifest, &app_toml).unwrap();
        cli.sender
            .send(Message::Notification(Notification::new(
                "workspace/didChangeWatchedFiles".to_owned(),
                json!({ "changes": [{ "uri": rsym_lsp::proto::path_to_uri(&manifest).unwrap(), "type": 2 }] }),
            )))
            .unwrap();
        wait_index_done(&cli);

        let rec_other = def_uris("other");
        let rec_outside = def_uris("outside");
        match mode {
            "warm" => {
                assert_eq!(rec_outside.len(), 1);
                assert!(rec_outside[0].ends_with("extra/src/lib.rs"));
            }
            "rmext" | "rename" => {
                assert!(
                    rec_outside.is_empty(),
                    "{mode} recover must stay empty: {rec_outside:?}"
                );
            }
            "swapext" => {
                assert_eq!(
                    rec_outside.len(),
                    1,
                    "swapext recover must hit alt: {rec_outside:?}"
                );
                assert!(rec_outside[0].ends_with("alt/src/lib.rs"));
            }
            "rootchange" => {
                assert_eq!(
                    rec_other.len(),
                    1,
                    "rootchange recover must NOT return dual targets: {rec_other:?}"
                );
                assert!(
                    rec_other[0].ends_with("helper/src/newlib.rs"),
                    "rootchange recover must point ONLY to newlib.rs: {rec_other:?}"
                );
                assert!(ws.join("helper/src/lib.rs").is_file());
            }
            _ => unreachable!(),
        }

        let _ = send_req(&cli, 999, "shutdown", Value::Null);
        cli.sender
            .send(Message::Notification(Notification::new(
                "exit".to_owned(),
                Value::Null,
            )))
            .unwrap();
        srv.join().unwrap();
    };

    for mode in ["warm", "rmext", "rename", "swapext", "rootchange"] {
        run_mode(mode);
    }
}

#[test]
fn legacy_semantic_cache_and_stamp_invalidated_and_rebuilt_e2e() {
    use rsym_index::{
        IncompatibleReason, IndexCompatibility, IndexOptions, STAMP_MAGIC, WorldIdentityCheck,
        check_index_compatibility, check_world_identity, default_world_path, index_workspace,
        is_world_fresh_for_config,
    };
    use rsym_store::{
        FORMAT_VERSION, HashingWriter, SEMANTIC_VERSION, WorldHeader, inspect_world_header,
        resolve_world_data_path,
    };

    assert_eq!(FORMAT_VERSION, 1);
    assert_eq!(SEMANTIC_VERSION, 1);
    assert_eq!(STAMP_MAGIC, "RSYM_STAMP_V1");
    let current = u64::from(SEMANTIC_VERSION);
    let prefix = format!("{STAMP_MAGIC} {FORMAT_VERSION} {SEMANTIC_VERSION} ");

    let tmp = TempDir::new("sem-upgrade");
    let ws = tmp.0.join("ws");
    let shards_dir = tmp.0.join("shards");
    let world_path = default_world_path(&ws);
    let legacy_world_path = ws.join(".rsym").join("world.ridx");
    let manifest = ws.join("Cargo.toml");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::create_dir_all(ws.join(".rsym")).unwrap();
    fs::write(&legacy_world_path, b"LEGACY_V0_WORLD_SENTINEL").unwrap();
    fs::write(
        &manifest,
        "[package]\nname = \"sem_upgrade_app\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    let lib_path = ws.join("src/lib.rs");
    let lib_src =
        "pub struct Widget { pub count: u32 }\npub fn make() -> Widget { Widget { count: 1 } }\n";
    fs::write(&lib_path, lib_src).unwrap();

    // 1. Initial index builds a fresh world, stamp, and plan.json under `.rsym/f1-s1/`.
    let opts = IndexOptions {
        manifest_path: manifest.clone(),
        world_path: world_path.clone(),
        shards_dir: shards_dir.clone(),
        include_std: false,
        allow_proc_macros: false,
        threads: 2,
        cargo_cfg: Default::default(),
    };
    let report = index_workspace(&opts).expect("initial index");
    assert_eq!(report.ws_crates, 1);

    let stamp_path = world_path.with_extension("ridx.stamp");
    let plan_path = world_path.parent().unwrap().join("plan.json");
    let stamp = fs::read_to_string(&stamp_path).expect("stamp written");
    let header = stamp.lines().next().unwrap();
    assert!(
        header.starts_with(&prefix),
        "expected v{current} stamp header, got: {header}"
    );
    let plan = fs::read_to_string(&plan_path).expect("plan.json written");
    let plan_json: Value = serde_json::from_str(&plan).unwrap();
    assert_eq!(plan_json["semantic_version"].as_u64(), Some(current));

    // 2a. Reject legacy `RSYM_STAMP_V4` + `old_sem = 0` even when binary layout is unchanged.
    {
        let legacy_stamp =
            stamp.replacen(&prefix, &format!("RSYM_STAMP_V4 {FORMAT_VERSION} 0 "), 1);
        fs::write(&stamp_path, &legacy_stamp).unwrap();
        let mut old_plan_json = plan_json.clone();
        old_plan_json["semantic_version"] = json!(0);
        fs::write(&plan_path, serde_json::to_vec(&old_plan_json).unwrap()).unwrap();

        assert!(
            !is_world_fresh_for_config(&world_path, &manifest, false, false, &opts.cargo_cfg),
            "legacy RSYM_STAMP_V4 stamp must be rejected as stale"
        );
        assert!(
            matches!(
                check_world_identity(&world_path, &manifest, false, false, &opts.cargo_cfg),
                WorldIdentityCheck::Incompatible { .. }
            ),
            "legacy plan.json + stamp must be flagged Incompatible"
        );
        let rep = check_index_compatibility(
            &world_path,
            Some(&manifest),
            Some(&ws),
            Some(false),
            false,
            Some(&opts.cargo_cfg),
            false,
        );
        assert!(
            matches!(
                rep.status,
                IndexCompatibility::Incompatible(IncompatibleReason::StampVersionMismatch)
            ),
            "expected StampVersionMismatch for legacy RSYM_STAMP_V4, got: {rep:?}"
        );
    }

    // 2b. Reject tampered `semantic_version = SEMANTIC_VERSION + 1` in stamp, plan.json, and WorldHeader.
    {
        let next_sem = SEMANTIC_VERSION + 1;
        let data_path = resolve_world_data_path(&world_path);
        let mut world_bytes = fs::read(&data_path).unwrap();
        let sem_off = std::mem::offset_of!(WorldHeader, semantic_version);
        world_bytes[sem_off..sem_off + 4].copy_from_slice(&next_sem.to_le_bytes());
        let body_len = world_bytes.len() - 32;
        let mut patched = Vec::with_capacity(world_bytes.len());
        {
            let mut hw = HashingWriter::new(&mut patched);
            hw.write_bytes(&world_bytes[..body_len]).unwrap();
            hw.finish_with_checksum().unwrap();
        }
        fs::write(&data_path, &patched).unwrap();
        assert_eq!(
            inspect_world_header(&world_path).unwrap().semantic_version,
            next_sem
        );
        let bad_stamp = stamp.replacen(
            &prefix,
            &format!("{STAMP_MAGIC} {FORMAT_VERSION} {next_sem} "),
            1,
        );
        fs::write(&stamp_path, &bad_stamp).unwrap();
        let mut bad_plan_json = plan_json.clone();
        bad_plan_json["semantic_version"] = json!(next_sem);
        fs::write(&plan_path, serde_json::to_vec(&bad_plan_json).unwrap()).unwrap();

        assert!(
            !is_world_fresh_for_config(&world_path, &manifest, false, false, &opts.cargo_cfg),
            "s{next_sem} stamp must be rejected as stale under SEMANTIC_VERSION={current}"
        );
        assert!(
            matches!(
                check_world_identity(&world_path, &manifest, false, false, &opts.cargo_cfg),
                WorldIdentityCheck::Incompatible { .. }
            ),
            "s{next_sem} plan.json + stamp must be flagged Incompatible"
        );
        let rep = check_index_compatibility(
            &world_path,
            Some(&manifest),
            Some(&ws),
            Some(false),
            false,
            Some(&opts.cargo_cfg),
            false,
        );
        assert!(
            matches!(
                rep.status,
                IndexCompatibility::Incompatible(IncompatibleReason::SemanticVersionMismatch {
                    found,
                    expected
                }) if found == next_sem && expected == SEMANTIC_VERSION
            ),
            "expected SemanticVersionMismatch, got: {rep:?}"
        );
    }

    // 3. The LSP (using default version-isolated path `.rsym/f1-s1/world.ridx`) must rebuild
    //    the mismatched snapshot, preserve legacy `.rsym/world.ridx` untouched, and answer F12.
    let (srv_conn, cli_conn) = Connection::memory();
    let cfg = LspConfig {
        manifest_path: Some(manifest.clone()),
        world_path: None,
        shards_dir: Some(shards_dir.clone()),
        include_std: false,
        diagnostics: false,
        diagnostics_forced_off: true,
        syntax_diagnostics: false,
        syntax_diagnostics_forced_off: true,
        allow_proc_macros: false,
        proc_macros_forced_off: true,
        threads: 2,
        isolate_indexer: false,
        cargo_cfg: Default::default(),
    };
    let srv = std::thread::spawn(move || run_with_connection(&srv_conn, cfg).unwrap());

    let root_uri = Url::from_file_path(&ws).unwrap().to_string();
    let _ = send_req(
        &cli_conn,
        1,
        "initialize",
        json!({ "rootUri": root_uri, "capabilities": {} }),
    );
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();
    wait_index_done(&cli_conn);

    // Verify legacy `.rsym/world.ridx` was NOT clobbered.
    assert_eq!(
        fs::read(&legacy_world_path).unwrap(),
        b"LEGACY_V0_WORLD_SENTINEL",
        "LSP on .rsym/f1-s1/world.ridx must never overwrite legacy .rsym/world.ridx"
    );

    // Verify that WorldHeader, stamp, and plan.json under `.rsym/f1-s1/` now carry the current semantic version.
    assert_eq!(
        inspect_world_header(&world_path).unwrap().semantic_version,
        SEMANTIC_VERSION
    );
    let rebuilt_stamp = fs::read_to_string(&stamp_path).unwrap();
    let rebuilt_hdr = rebuilt_stamp.lines().next().unwrap();
    assert!(
        rebuilt_hdr.starts_with(&prefix),
        "LSP must rebuild stale stamp to v{current}, got: {rebuilt_hdr}"
    );
    let rebuilt_plan: Value =
        serde_json::from_str(&fs::read_to_string(&plan_path).unwrap()).unwrap();
    assert_eq!(
        rebuilt_plan["semantic_version"].as_u64(),
        Some(current),
        "LSP must rebuild stale plan.json to v{current}"
    );

    // Verify navigation works cleanly against the rebuilt world.
    let lib_uri = Url::from_file_path(&lib_path).unwrap().to_string();
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({
                "textDocument": {
                    "uri": lib_uri,
                    "languageId": "rust",
                    "version": 1,
                    "text": lib_src,
                }
            }),
        )))
        .unwrap();
    // Line 1: `pub fn make() -> Widget { Widget { count: 1 } }` -> `Widget` return type at col 17.
    let def_res = send_req(
        &cli_conn,
        2,
        "textDocument/definition",
        json!({
            "textDocument": { "uri": lib_uri },
            "position": { "line": 1, "character": 18 }
        }),
    );
    let arr = def_res.as_array().expect("definition array");
    assert_eq!(arr.len(), 1, "expected 1 definition for Widget: {arr:?}");
    assert_eq!(arr[0]["range"]["start"]["line"].as_u64(), Some(0));

    let _ = send_req(&cli_conn, 99, "shutdown", Value::Null);
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "exit".to_owned(),
            Value::Null,
        )))
        .unwrap();
    srv.join().unwrap();
}

#[test]
fn p0_3_stale_full_and_reopen_never_return_stale_coordinates() {
    let parse_targets = |val: &Value| -> Vec<(String, u64, u64)> {
        let arr = match val {
            Value::Array(v) => v.clone(),
            Value::Object(_) => vec![val.clone()],
            _ => Vec::new(),
        };
        arr.into_iter()
            .filter_map(|item| {
                let uri = item
                    .get("targetUri")
                    .or_else(|| item.get("uri"))
                    .and_then(Value::as_str)?;
                let start = item
                    .pointer("/targetSelectionRange/start")
                    .or_else(|| item.pointer("/targetRange/start"))
                    .or_else(|| item.pointer("/range/start"))?;
                let line = start.get("line").and_then(Value::as_u64)?;
                let ch = start.get("character").and_then(Value::as_u64)?;
                let path = Url::parse(uri).ok()?.to_file_path().ok()?;
                Some((path.to_string_lossy().replace('\\', "/"), line, ch))
            })
            .collect()
    };

    for mode in ["live", "keep", "two", "bad", "full", "reopen"] {
        let tmp = TempDir::new(&format!("p0_3_{mode}"));
        let ws = tmp.0.join("ws");
        fs::create_dir_all(ws.join("app/src")).unwrap();
        fs::create_dir_all(ws.join("helper/src")).unwrap();
        fs::write(
            ws.join("Cargo.toml"),
            "[workspace]\nmembers = [\"app\", \"helper\"]\nresolver = \"2\"\n",
        )
        .unwrap();
        let good = "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\
                    [dependencies]\nhelper = { path = \"../helper\" }\n";
        let broken = if mode == "bad" {
            format!("{good}[broken\n")
        } else {
            format!("{good}rsym-fixture-ghost-dep = \"=0.0.0\"\n")
        };
        let app_toml = ws.join("app/Cargo.toml");
        fs::write(&app_toml, good).unwrap();
        fs::write(
            ws.join("helper/Cargo.toml"),
            "[package]\nname = \"helper\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        let app_rs = ws.join("app/src/lib.rs");
        let app_src = "pub fn run() -> u32 { helper::kept() }\n";
        fs::write(&app_rs, app_src).unwrap();
        let helper_rs = ws.join("helper/src/lib.rs");
        fs::write(&helper_rs, "pub fn kept() -> u32 { 3 }\n").unwrap();

        let world_path = ws.join(".rsym/world.ridx");
        let shards_dir = tmp.0.join("shards");
        let root_uri = Url::from_file_path(&ws).unwrap().to_string();
        let app_uri = Url::from_file_path(&app_rs).unwrap().to_string();
        let app_toml_uri = Url::from_file_path(&app_toml).unwrap().to_string();
        let helper_uri = Url::from_file_path(&helper_rs).unwrap().to_string();
        let kept_col = app_src.find("kept").unwrap() as u64 + 1;

        let start_srv = || {
            let (srv_conn, cli_conn) = Connection::memory();
            let cfg = LspConfig {
                manifest_path: Some(ws.join("Cargo.toml")),
                world_path: Some(world_path.clone()),
                shards_dir: Some(shards_dir.clone()),
                include_std: false,
                diagnostics: false,
                threads: 2,
                isolate_indexer: false,
                ..LspConfig::default()
            };
            let handle = std::thread::spawn(move || {
                run_with_connection(&srv_conn, cfg).expect("lsp run");
            });
            let _ = send_req(
                &cli_conn,
                1,
                "initialize",
                json!({ "rootUri": root_uri, "capabilities": { "textDocument": { "definition": { "linkSupport": true } } } }),
            );
            cli_conn
                .sender
                .send(Message::Notification(Notification::new(
                    "initialized".to_owned(),
                    json!({}),
                )))
                .unwrap();
            cli_conn
                .sender
                .send(Message::Notification(Notification::new(
                    "textDocument/didOpen".to_owned(),
                    json!({ "textDocument": { "uri": app_uri, "languageId": "rust", "version": 1, "text": app_src } }),
                )))
                .unwrap();
            (cli_conn, handle)
        };
        let query_kept = |cli: &Connection, id: i32| {
            let res = send_req(
                cli,
                id,
                "textDocument/definition",
                json!({ "textDocument": { "uri": app_uri }, "position": { "line": 0, "character": kept_col } }),
            );
            parse_targets(&res)
        };
        let shutdown = |cli: Connection, srv: std::thread::JoinHandle<()>| {
            let _ = send_req(&cli, 999, "shutdown", Value::Null);
            let _ = cli.sender.send(Message::Notification(Notification::new(
                "exit".to_owned(),
                Value::Null,
            )));
            srv.join().unwrap();
        };
        let move_helper = || {
            std::thread::sleep(Duration::from_millis(20));
            fs::write(
                &helper_rs,
                "// function moved to line three\n\npub fn kept() -> u32 { 4 }\n",
            )
            .unwrap();
        };

        let (cli, srv) = start_srv();
        wait_index_done(&cli);
        let seed = query_kept(&cli, 10);
        assert!(
            seed.len() == 1
                && seed[0].0.ends_with("helper/src/lib.rs")
                && seed[0].1 == 0
                && seed[0].2 == 7,
            "{mode} seed: {seed:?}"
        );

        if matches!(mode, "live" | "keep" | "two" | "bad") {
            fs::write(&app_toml, &broken).unwrap();
            if mode == "two" {
                cli.sender
                    .send(Message::Notification(Notification::new(
                        "workspace/didChangeWatchedFiles".to_owned(),
                        json!({ "changes": [{ "uri": app_toml_uri, "type": 2 }] }),
                    )))
                    .unwrap();
                wait_index_done(&cli);
                let deg = query_kept(&cli, 11);
                assert!(
                    deg.len() == 1 && deg[0].1 == 0 && deg[0].2 == 7,
                    "two degraded before source move: {deg:?}"
                );
            }
            if mode != "keep" {
                move_helper();
            }
            cli.sender
                .send(Message::Notification(Notification::new(
                    "workspace/didChangeWatchedFiles".to_owned(),
                    json!({ "changes": [
                        { "uri": app_toml_uri, "type": 2 },
                        { "uri": helper_uri, "type": 2 }
                    ] }),
                )))
                .unwrap();
            wait_index_done(&cli);
            let changed = query_kept(&cli, 12);
            if mode == "keep" {
                assert!(
                    changed.len() == 1 && changed[0].1 == 0 && changed[0].2 == 7,
                    "keep must preserve unchanged @0:7: {changed:?}"
                );
            } else {
                assert!(
                    changed.is_empty()
                        || (changed.len() == 1
                            && changed[0].0.ends_with("helper/src/lib.rs")
                            && changed[0].1 == 2
                            && changed[0].2 == 7),
                    "{mode} changed must be empty or @2:7 (never stale @0:0/@0:7): {changed:?}"
                );
            }

            // Repair
            fs::write(&app_toml, good).unwrap();
            cli.sender
                .send(Message::Notification(Notification::new(
                    "workspace/didChangeWatchedFiles".to_owned(),
                    json!({ "changes": [{ "uri": app_toml_uri, "type": 2 }] }),
                )))
                .unwrap();
            wait_index_done(&cli);
            let repaired = query_kept(&cli, 13);
            let want_line = if mode == "keep" { 0 } else { 2 };
            assert!(
                repaired.len() == 1
                    && repaired[0].0.ends_with("helper/src/lib.rs")
                    && repaired[0].1 == want_line
                    && repaired[0].2 == 7,
                "{mode} repaired: {repaired:?}"
            );
            shutdown(cli, srv);
        } else {
            shutdown(cli, srv);
            if mode == "reopen" {
                fs::write(&app_toml, &broken).unwrap();
            }
            move_helper();
            let (cli2, srv2) = start_srv();
            // Immediate first query BEFORE waiting for index end!
            let first = query_kept(&cli2, 20);
            assert!(
                first.is_empty()
                    || (first.len() == 1
                        && first[0].0.ends_with("helper/src/lib.rs")
                        && first[0].1 == 2
                        && first[0].2 == 7),
                "{mode} first must never return stale coords: {first:?}"
            );
            wait_index_done(&cli2);
            let settled = query_kept(&cli2, 21);
            if mode == "full" {
                assert!(
                    settled.len() == 1
                        && settled[0].0.ends_with("helper/src/lib.rs")
                        && settled[0].1 == 2
                        && settled[0].2 == 7,
                    "full settled: {settled:?}"
                );
            } else {
                assert!(
                    settled.is_empty()
                        || (settled.len() == 1
                            && settled[0].0.ends_with("helper/src/lib.rs")
                            && settled[0].1 == 2
                            && settled[0].2 == 7),
                    "reopen settled must never return stale coords: {settled:?}"
                );
                fs::write(&app_toml, good).unwrap();
                cli2.sender
                    .send(Message::Notification(Notification::new(
                        "workspace/didChangeWatchedFiles".to_owned(),
                        json!({ "changes": [{ "uri": app_toml_uri, "type": 2 }] }),
                    )))
                    .unwrap();
                wait_index_done(&cli2);
                let repaired = query_kept(&cli2, 22);
                assert!(
                    repaired.len() == 1
                        && repaired[0].0.ends_with("helper/src/lib.rs")
                        && repaired[0].1 == 2
                        && repaired[0].2 == 7,
                    "reopen repaired: {repaired:?}"
                );
            }
            shutdown(cli2, srv2);
        }
    }
}

#[test]
fn p0_4_excluded_path_dep_lib_entry_change_healthy_reopen_quoted() {
    let parse_targets = |val: &Value| -> Vec<(String, u64, u64)> {
        let arr = match val {
            Value::Array(v) => v.clone(),
            Value::Object(_) => vec![val.clone()],
            _ => Vec::new(),
        };
        arr.into_iter()
            .filter_map(|item| {
                let uri = item
                    .get("targetUri")
                    .or_else(|| item.get("uri"))
                    .and_then(Value::as_str)?;
                let start = item
                    .pointer("/targetSelectionRange/start")
                    .or_else(|| item.pointer("/targetRange/start"))
                    .or_else(|| item.pointer("/range/start"))?;
                let line = start.get("line").and_then(Value::as_u64)?;
                let ch = start.get("character").and_then(Value::as_u64)?;
                let path = Url::parse(uri).ok()?.to_file_path().ok()?;
                Some((path.to_string_lossy().replace('\\', "/"), line, ch))
            })
            .collect()
    };

    for mode in ["healthy", "reopen", "quoted"] {
        let tmp = TempDir::new(&format!("p0_4_{mode}"));
        let ws = tmp.0.join("ws");
        fs::create_dir_all(ws.join("app/src")).unwrap();
        fs::create_dir_all(ws.join("other/src")).unwrap();
        fs::write(
            ws.join("Cargo.toml"),
            "[workspace]\nmembers = [\"app\"]\nexclude = [\"other\"]\nresolver = \"2\"\n",
        )
        .unwrap();
        let good = "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\
                    [dependencies]\nother = { path = \"../other\" }\n";
        let app_toml = ws.join("app/Cargo.toml");
        fs::write(&app_toml, good).unwrap();
        let other_toml = ws.join("other/Cargo.toml");
        let other_base = "[package]\nname = \"other\"\nversion = \"0.1.0\"\nedition = \"2021\"\n";
        fs::write(&other_toml, other_base).unwrap();
        fs::write(ws.join("other/src/lib.rs"), "pub fn external()->u32{1}\n").unwrap();
        fs::write(
            ws.join("other/src/new.rs"),
            "// new root\npub fn external()->u32{2}\n",
        )
        .unwrap();
        let app_rs = ws.join("app/src/lib.rs");
        let app_src = "pub fn run()->u32{other::external()}\n";
        fs::write(&app_rs, app_src).unwrap();

        let world_path = ws.join(".rsym/world.ridx");
        let shards_dir = tmp.0.join("shards");
        let root_uri = Url::from_file_path(&ws).unwrap().to_string();
        let app_uri = Url::from_file_path(&app_rs).unwrap().to_string();
        let app_toml_uri = Url::from_file_path(&app_toml).unwrap().to_string();
        let other_toml_uri = Url::from_file_path(&other_toml).unwrap().to_string();
        let ext_col = app_src.find("external").unwrap() as u64 + 1;

        let start_srv = || {
            let (srv_conn, cli_conn) = Connection::memory();
            let cfg = LspConfig {
                manifest_path: Some(ws.join("Cargo.toml")),
                world_path: Some(world_path.clone()),
                shards_dir: Some(shards_dir.clone()),
                include_std: false,
                diagnostics: false,
                threads: 2,
                isolate_indexer: false,
                ..LspConfig::default()
            };
            let handle = std::thread::spawn(move || {
                run_with_connection(&srv_conn, cfg).expect("lsp run");
            });
            let _ = send_req(
                &cli_conn,
                1,
                "initialize",
                json!({ "rootUri": root_uri, "capabilities": { "textDocument": { "definition": { "linkSupport": true } } } }),
            );
            cli_conn
                .sender
                .send(Message::Notification(Notification::new(
                    "initialized".to_owned(),
                    json!({}),
                )))
                .unwrap();
            cli_conn
                .sender
                .send(Message::Notification(Notification::new(
                    "textDocument/didOpen".to_owned(),
                    json!({ "textDocument": { "uri": app_uri, "languageId": "rust", "version": 1, "text": app_src } }),
                )))
                .unwrap();
            (cli_conn, handle)
        };
        let query_ext = |cli: &Connection, id: i32| {
            let res = send_req(
                cli,
                id,
                "textDocument/definition",
                json!({ "textDocument": { "uri": app_uri }, "position": { "line": 0, "character": ext_col } }),
            );
            parse_targets(&res)
        };
        let shutdown = |cli: Connection, srv: std::thread::JoinHandle<()>| {
            let _ = send_req(&cli, 999, "shutdown", Value::Null);
            let _ = cli.sender.send(Message::Notification(Notification::new(
                "exit".to_owned(),
                Value::Null,
            )));
            srv.join().unwrap();
        };

        let (cli, srv) = start_srv();
        wait_index_done(&cli);
        let seed = query_ext(&cli, 10);
        assert!(
            seed.len() == 1 && seed[0].0.ends_with("other/src/lib.rs") && seed[0].1 == 0,
            "{mode} seed: {seed:?}"
        );

        let key = if mode == "quoted" { "\"path\"" } else { "path" };
        let new_other_toml = format!("{other_base}[lib]\n{key}=\"src/new.rs\"\n");

        if mode == "reopen" {
            shutdown(cli, srv);
            std::thread::sleep(Duration::from_millis(20));
            fs::write(&other_toml, &new_other_toml).unwrap();
            let (cli2, srv2) = start_srv();
            let first = query_ext(&cli2, 20);
            assert!(
                first.is_empty()
                    || (first.len() == 1
                        && first[0].0.ends_with("other/src/new.rs")
                        && first[0].1 == 1
                        && first[0].2 == 7),
                "reopen first must not jump to old lib.rs: {first:?}"
            );
            wait_index_done(&cli2);
            let settled = query_ext(&cli2, 21);
            assert!(
                settled.len() == 1
                    && settled[0].0.ends_with("other/src/new.rs")
                    && settled[0].1 == 1
                    && settled[0].2 == 7,
                "reopen settled must jump to new.rs@1:7: {settled:?}"
            );
            shutdown(cli2, srv2);
        } else {
            std::thread::sleep(Duration::from_millis(20));
            fs::write(&other_toml, &new_other_toml).unwrap();
            let mut changes = vec![json!({ "uri": other_toml_uri, "type": 2 })];
            if mode == "quoted" {
                fs::write(
                    &app_toml,
                    format!("{good}rsym-fixture-ghost-dep = \"=0.0.0\"\n"),
                )
                .unwrap();
                changes.push(json!({ "uri": app_toml_uri, "type": 2 }));
            }
            cli.sender
                .send(Message::Notification(Notification::new(
                    "workspace/didChangeWatchedFiles".to_owned(),
                    json!({ "changes": changes }),
                )))
                .unwrap();
            wait_index_done(&cli);
            let updated = query_ext(&cli, 11);
            if mode == "healthy" {
                assert!(
                    updated.len() == 1
                        && updated[0].0.ends_with("other/src/new.rs")
                        && updated[0].1 == 1
                        && updated[0].2 == 7,
                    "healthy updated must jump to new.rs@1:7: {updated:?}"
                );
            } else {
                assert!(
                    updated.is_empty()
                        || (updated.len() == 1
                            && updated[0].0.ends_with("other/src/new.rs")
                            && updated[0].1 == 1
                            && updated[0].2 == 7),
                    "quoted degraded must be empty or new.rs@1:7 (never old lib.rs): {updated:?}"
                );
                fs::write(&app_toml, good).unwrap();
                cli.sender
                    .send(Message::Notification(Notification::new(
                        "workspace/didChangeWatchedFiles".to_owned(),
                        json!({ "changes": [{ "uri": app_toml_uri, "type": 2 }] }),
                    )))
                    .unwrap();
                wait_index_done(&cli);
                let repaired = query_ext(&cli, 12);
                assert!(
                    repaired.len() == 1
                        && repaired[0].0.ends_with("other/src/new.rs")
                        && repaired[0].1 == 1
                        && repaired[0].2 == 7,
                    "quoted repaired must jump to new.rs@1:7: {repaired:?}"
                );
            }
            shutdown(cli, srv);
        }
    }
}

#[test]
fn cross_file_rename_and_fail_closed_refusals() {
    let tmp = TempDir::new("cross-file-rename");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("core_lib/src")).unwrap();
    fs::create_dir_all(ws.join("app_bin/src")).unwrap();

    fs::write(
        ws.join("Cargo.toml"),
        "[workspace]\nmembers = [\"core_lib\", \"app_bin\"]\nresolver = \"2\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("core_lib/Cargo.toml"),
        "[package]\nname = \"core_lib\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    fs::write(
        ws.join("app_bin/Cargo.toml"),
        "[package]\nname = \"app_bin\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\
         [dependencies]\ncore_lib = { path = \"../core_lib\" }\n",
    )
    .unwrap();

    let core_lib_src = concat!(
        "pub mod helper;\n",
        "pub struct ExistingConflict;\n",
        "pub struct Widget {\n",
        "    pub width: u32,\n",
        "}\n",
        "pub trait Greeter {\n",
        "    fn greet(&self) -> u32;\n",
        "}\n",
        "impl Greeter for Widget {\n",
        "    fn greet(&self) -> u32 {\n",
        "        self.width\n",
        "    }\n",
        "}\n",
        "macro_rules! make_val { () => { 1 }; }\n",
        "pub fn use_macro() -> u32 { make_val!() }\n",
    );
    let helper_src = concat!(
        "use crate::Widget;\n",
        "pub fn make_widget(width: u32) -> Widget {\n",
        "    Widget { width }\n",
        "}\n",
    );
    let app_src = concat!(
        "use core_lib::{Greeter, Widget};\n",
        "fn main() {\n",
        "    let w = Widget { width: 10 };\n",
        "    let _ = w.greet() + w.width;\n",
        "}\n",
    );
    let core_lib_path = ws.join("core_lib/src/lib.rs");
    let helper_path = ws.join("core_lib/src/helper.rs");
    let app_path = ws.join("app_bin/src/main.rs");
    fs::write(&core_lib_path, core_lib_src).unwrap();
    fs::write(&helper_path, helper_src).unwrap();
    fs::write(&app_path, app_src).unwrap();

    let world_path = tmp.0.join("world.ridx");
    let shards_dir = tmp.0.join("shards");
    rsym_index::index_workspace(&rsym_index::IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: shards_dir.clone(),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();

    let (client_conn, server_conn) = Connection::memory();
    let cfg = LspConfig {
        manifest_path: Some(ws.join("Cargo.toml")),
        world_path: Some(world_path),
        shards_dir: Some(shards_dir),
        include_std: false,
        diagnostics: false,
        threads: 2,
        isolate_indexer: false,
        ..LspConfig::default()
    };
    let srv_handle = std::thread::spawn(move || {
        rsym_lsp::run_with_connection(&server_conn, cfg).expect("run_with_connection");
    });

    let root_uri = Url::from_file_path(&ws).unwrap().to_string();
    let core_uri = Url::from_file_path(&core_lib_path).unwrap().to_string();
    let helper_uri = Url::from_file_path(&helper_path).unwrap().to_string();
    let app_uri = Url::from_file_path(&app_path).unwrap().to_string();

    let _ = send_req(
        &client_conn,
        1,
        "initialize",
        json!({ "rootUri": root_uri, "capabilities": {} }),
    );
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({ "textDocument": { "uri": core_uri, "languageId": "rust", "version": 1, "text": core_lib_src } }),
        )))
        .unwrap();

    // 1. Cross-crate struct rename: `Widget` -> `Gadget` across core_lib/lib.rs, core_lib/helper.rs, app_bin/main.rs.
    let ren_widget = send_req(
        &client_conn,
        2,
        "textDocument/rename",
        json!({
            "textDocument": { "uri": core_uri },
            "position": { "line": 2, "character": 11 },
            "newName": "Gadget"
        }),
    );
    let changes = ren_widget["changes"].as_object().expect("changes map");
    assert_eq!(
        changes.len(),
        3,
        "Widget rename must edit all 3 files across 2 crates: {ren_widget}"
    );
    let total_edits: usize = changes
        .values()
        .map(|v| v.as_array().map_or(0, Vec::len))
        .sum();
    assert!(
        total_edits >= 7,
        "expected >= 7 Widget occurrences across 3 files, got {total_edits}: {ren_widget}"
    );

    // 2. Cross-crate trait method rename: `Greeter::greet` -> `salute` updates trait decl, impl override, and call site.
    let ren_trait_m = send_req(
        &client_conn,
        3,
        "textDocument/rename",
        json!({
            "textDocument": { "uri": core_uri },
            "position": { "line": 6, "character": 7 },
            "newName": "salute"
        }),
    );
    let tm_changes = ren_trait_m["changes"]
        .as_object()
        .expect("trait method changes");
    assert_eq!(
        tm_changes.len(),
        2,
        "trait method rename must update core_lib/lib.rs and app_bin/main.rs: {ren_trait_m}"
    );
    assert!(
        tm_changes
            .get(&core_uri)
            .and_then(Value::as_array)
            .map_or(0, Vec::len)
            >= 2,
        "core_lib must rename both trait decl and impl override: {ren_trait_m}"
    );
    assert!(
        tm_changes
            .get(&app_uri)
            .and_then(Value::as_array)
            .map_or(0, Vec::len)
            >= 1,
        "app_bin must rename call site w.greet(): {ren_trait_m}"
    );

    // 3. Struct field rename with shorthand rewriting: `width` -> `span_w` turns `Widget { width }` into `Widget { span_w: width }`.
    let ren_field = send_req(
        &client_conn,
        4,
        "textDocument/rename",
        json!({
            "textDocument": { "uri": core_uri },
            "position": { "line": 3, "character": 8 },
            "newName": "span_w"
        }),
    );
    let f_changes = ren_field["changes"].as_object().expect("field changes");
    assert_eq!(
        f_changes.len(),
        3,
        "field rename must touch all 3 files: {ren_field}"
    );
    let helper_edits = f_changes
        .get(&helper_uri)
        .and_then(Value::as_array)
        .expect("helper.rs field edit");
    assert!(
        helper_edits
            .iter()
            .any(|e| e["newText"] == json!("span_w: width")),
        "struct literal shorthand `Widget {{ width }}` must rewrite to `span_w: width`: {helper_edits:?}"
    );

    // 4. Fail-closed: name collision with `ExistingConflict` returns LSP error!
    let err_collide = send_req_raw(
        &client_conn,
        5,
        "textDocument/rename",
        json!({
            "textDocument": { "uri": core_uri },
            "position": { "line": 2, "character": 11 },
            "newName": "ExistingConflict"
        }),
    );
    assert!(
        err_collide.error.is_some(),
        "scope collision rename must fail closed with error: {err_collide:?}"
    );

    // 5. Fail-closed: out-of-line module `pub mod |helper;` refused!
    let prep_mod = send_req(
        &client_conn,
        6,
        "textDocument/prepareRename",
        json!({ "textDocument": { "uri": core_uri }, "position": { "line": 0, "character": 8 } }),
    );
    assert!(
        prep_mod.is_null(),
        "out-of-line module must refuse prepareRename: {prep_mod}"
    );
    let err_mod = send_req_raw(
        &client_conn,
        7,
        "textDocument/rename",
        json!({
            "textDocument": { "uri": core_uri },
            "position": { "line": 0, "character": 8 },
            "newName": "helper2"
        }),
    );
    assert!(
        err_mod.error.is_some(),
        "out-of-line module rename must fail closed: {err_mod:?}"
    );

    // 6. Fail-closed: `macro_rules! make_val` refused!
    let err_mac = send_req_raw(
        &client_conn,
        8,
        "textDocument/rename",
        json!({
            "textDocument": { "uri": core_uri },
            "position": { "line": 13, "character": 13 },
            "newName": "make_val2"
        }),
    );
    assert!(
        err_mac.error.is_some(),
        "macro_rules! rename must fail closed: {err_mac:?}"
    );

    let _ = send_req(&client_conn, 9, "shutdown", Value::Null);
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "exit".to_owned(),
            Value::Null,
        )))
        .unwrap();
    srv_handle.join().expect("server clean exit");
}

#[test]
fn structural_code_actions_implement_trait_members_and_fill_match_arms() {
    let tmp = TempDir::new("struct-actions-trait-match");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"actions_demo\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    let lib_src = concat!(
        "pub trait Runner {\n",
        "    type Output;\n",
        "    const MAX: usize;\n",
        "    fn run(&self, n: u32) -> Self::Output;\n",
        "    fn label(&self) -> &'static str { \"default\" }\n",
        "}\n",
        "pub struct Worker;\n",
        "impl Runner for Worker {\n",
        "}\n",
        "pub enum Color {\n",
        "    Red,\n",
        "    Rgb(u8, u8, u8),\n",
        "    Named { name: &'static str },\n",
        "}\n",
        "pub fn describe(c: Color) -> u32 {\n",
        "    match c {\n",
        "        Color::Red => 1,\n",
        "    }\n",
        "}\n",
    );
    let lib_path = ws.join("src/lib.rs");
    fs::write(&lib_path, lib_src).unwrap();

    let world_path = tmp.0.join("world.ridx");
    let shards_dir = tmp.0.join("shards");
    rsym_index::index_workspace(&rsym_index::IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: shards_dir.clone(),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();

    let (client_conn, server_conn) = Connection::memory();
    let cfg = LspConfig {
        manifest_path: Some(ws.join("Cargo.toml")),
        world_path: Some(world_path),
        shards_dir: Some(shards_dir),
        include_std: false,
        diagnostics: false,
        threads: 2,
        isolate_indexer: false,
        ..LspConfig::default()
    };
    let srv_handle = std::thread::spawn(move || {
        rsym_lsp::run_with_connection(&server_conn, cfg).expect("run_with_connection");
    });

    let root_uri = Url::from_file_path(&ws).unwrap().to_string();
    let lib_uri = Url::from_file_path(&lib_path).unwrap().to_string();
    let _ = send_req(
        &client_conn,
        1,
        "initialize",
        json!({ "rootUri": root_uri, "capabilities": {} }),
    );
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({ "textDocument": { "uri": lib_uri, "languageId": "rust", "version": 1, "text": lib_src } }),
        )))
        .unwrap();

    // 1. Code action inside `impl Runner for Worker {}` (line 7, col 5) offers "Implement missing members".
    let impl_acts = send_req(
        &client_conn,
        2,
        "textDocument/codeAction",
        json!({
            "textDocument": { "uri": lib_uri },
            "range": {
                "start": { "line": 7, "character": 5 },
                "end": { "line": 7, "character": 5 }
            },
            "context": { "diagnostics": [] }
        }),
    );
    let impl_arr = impl_acts.as_array().expect("impl actions array");
    let impl_act = impl_arr
        .iter()
        .find(|a| a["title"] == json!("Implement missing members"))
        .unwrap_or_else(|| panic!("missing Implement missing members action: {impl_acts}"));
    let impl_new_text = impl_act["edit"]["changes"][&lib_uri][0]["newText"]
        .as_str()
        .expect("impl newText");
    assert!(
        impl_new_text.contains("type Output = ();")
            && impl_new_text.contains("const MAX: usize = todo!();")
            && impl_new_text.contains("fn run(&self, n: u32) -> Self::Output")
            && !impl_new_text.contains("fn label"),
        "expected required members without default method: {impl_new_text}"
    );

    // 2. Code action inside `match c { Color::Red => 1, }` (line 15, col 6) offers "Fill match arms".
    let match_acts = send_req(
        &client_conn,
        3,
        "textDocument/codeAction",
        json!({
            "textDocument": { "uri": lib_uri },
            "range": {
                "start": { "line": 15, "character": 6 },
                "end": { "line": 15, "character": 6 }
            },
            "context": { "diagnostics": [] }
        }),
    );
    let match_arr = match_acts.as_array().expect("match actions array");
    let match_act = match_arr
        .iter()
        .find(|a| a["title"] == json!("Fill match arms"))
        .unwrap_or_else(|| panic!("missing Fill match arms action: {match_acts}"));
    let match_new_text = match_act["edit"]["changes"][&lib_uri][0]["newText"]
        .as_str()
        .expect("match newText");
    assert!(
        match_new_text.contains("Color::Rgb(..) => todo!(),")
            && match_new_text.contains("Color::Named { .. } => todo!(),")
            && !match_new_text.contains("Color::Red"),
        "expected missing tuple and struct variants only: {match_new_text}"
    );

    // 3. Edge cases via dirty overlay:
    //    - GAT with `=` inside trait bound + `#[doc = "..."] const` remain REQUIRED (not default!),
    //    - `match make_color(other_enum)` resolves `Color` (NOT `OtherEnum` argument!),
    //    - arm without trailing comma gets `,` inserted automatically,
    //    - multi-line guard does not count as exhaustive,
    //    - catch-all binding `other => 0` suppresses Fill match arms.
    let edge_src = concat!(
        "pub trait AdvTrait {\n",
        "    type Item<'a>: IntoIterator<Item = u8>;\n",
        "    #[doc = \"limit = 8\"]\n",
        "    const LIMIT: usize;\n",
        "}\n",
        "pub struct AdvImpl;\n",
        "impl AdvTrait for AdvImpl {\n",
        "}\n",
        "pub enum Color { Red, Green, Blue }\n",
        "pub enum OtherEnum { X, Y }\n",
        "pub fn make_color(_o: OtherEnum) -> Color { Color::Red }\n",
        "pub fn no_comma_and_call(o: OtherEnum, flag: bool) -> u32 {\n",
        "    let _a = match make_color(o) {\n",
        "        Color::Red\n",
        "            if flag => 1,\n",
        "        Color::Green => 2\n",
        "    };\n",
        "    match Color::Red {\n",
        "        other => 0,\n",
        "    }\n",
        "}\n",
    );
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didChange".to_owned(),
            json!({
                "textDocument": { "uri": lib_uri, "version": 2 },
                "contentChanges": [{ "text": edge_src }]
            }),
        )))
        .unwrap();

    let adv_acts = send_req(
        &client_conn,
        4,
        "textDocument/codeAction",
        json!({
            "textDocument": { "uri": lib_uri },
            "range": {
                "start": { "line": 6, "character": 5 },
                "end": { "line": 6, "character": 5 }
            },
            "context": { "diagnostics": [] }
        }),
    );
    let adv_act = adv_acts
        .as_array()
        .expect("adv actions")
        .iter()
        .find(|a| a["title"] == json!("Implement missing members"))
        .unwrap_or_else(|| {
            panic!("expected Implement missing members for GAT+doc const: {adv_acts}")
        });
    let adv_text = adv_act["edit"]["changes"][&lib_uri][0]["newText"]
        .as_str()
        .expect("adv newText");
    assert!(
        adv_text.contains("type Item<'a> = ();")
            && adv_text.contains("const LIMIT: usize = todo!();"),
        "expected GAT header preserved and doc-const classified as required: {adv_text}"
    );

    let call_match_acts = send_req(
        &client_conn,
        5,
        "textDocument/codeAction",
        json!({
            "textDocument": { "uri": lib_uri },
            "range": {
                "start": { "line": 12, "character": 15 },
                "end": { "line": 12, "character": 15 }
            },
            "context": { "diagnostics": [] }
        }),
    );
    let cm_act = call_match_acts
        .as_array()
        .expect("call match actions")
        .iter()
        .find(|a| a["title"] == json!("Fill match arms"))
        .unwrap_or_else(|| {
            panic!("expected Fill match arms for call scrutinee: {call_match_acts}")
        });
    let cm_text = cm_act["edit"]["changes"][&lib_uri][0]["newText"]
        .as_str()
        .expect("cm newText");
    assert!(
        cm_text.starts_with(",\n")
            && cm_text.contains("Color::Red => todo!(),")
            && cm_text.contains("Color::Blue => todo!(),")
            && !cm_text.contains("Color::Green")
            && !cm_text.contains("OtherEnum"),
        "expected comma insertion, Color (not OtherEnum), and multi-line guarded Red still missing: {cm_text:?}"
    );

    let catchall_acts = send_req(
        &client_conn,
        6,
        "textDocument/codeAction",
        json!({
            "textDocument": { "uri": lib_uri },
            "range": {
                "start": { "line": 17, "character": 6 },
                "end": { "line": 17, "character": 6 }
            },
            "context": { "diagnostics": [] }
        }),
    );
    assert!(
        !catchall_acts
            .as_array()
            .unwrap_or(&Vec::new())
            .iter()
            .any(|a| a["title"] == json!("Fill match arms")),
        "catch-all binding arm `other => 0` must suppress Fill match arms: {catchall_acts}"
    );

    let _ = send_req(&client_conn, 7, "shutdown", Value::Null);
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "exit".to_owned(),
            Value::Null,
        )))
        .unwrap();
    srv_handle.join().expect("server clean exit");
}

#[test]
fn cross_file_rename_hardening_and_live_rsym_toml() {
    let tmp = TempDir::new("rename-hardening-and-rsym-toml");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"hardening_demo\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n\
         [features]\ndefault = []\nextra_api = []\n",
    )
    .unwrap();
    let lib_src = concat!(
        "#[doc = \"handles { braces }\"]\n",
        "pub mod sub;\n",
        "pub struct r#type { pub x: u32 }\n",
        "pub trait Greeter { fn greet(&self) -> u32; }\n",
        "pub struct Bot { pub width: u32 }\n",
        "impl Greeter for Bot {\n",
        "    fn greet(&self) -> u32 { self.width }\n",
        "}\n",
        "impl UnknownExternalTrait for Bot {\n",
        "    fn foreign_op(&self) {}\n",
        "}\n",
        "impl Bot { pub fn alpha(&self) {} }\n",
        "impl Bot { pub fn beta(&self) {} }\n",
        "pub fn call_it(b: &Bot, _t: r#type) -> u32 { b.greet() }\n",
        "#[cfg(feature = \"extra_api\")]\n",
        "pub fn gated_fn() -> u32 { 42 }\n",
    );
    let sub_src = concat!(
        "use crate::Bot as BotAlias;\n",
        "pub fn use_alias(b: BotAlias) -> u32 {\n",
        "    let BotAlias { mut /* comment */ width } = b;\n",
        "    width\n",
        "}\n",
        "pub fn use_trait(b: &crate::Bot) -> u32 {\n",
        "    use crate::Greeter;\n",
        "    b.greet()\n",
        "}\n",
    );
    let lib_path = ws.join("src/lib.rs");
    let sub_path = ws.join("src/sub.rs");
    fs::write(&lib_path, lib_src).unwrap();
    fs::write(&sub_path, sub_src).unwrap();

    let world_path = tmp.0.join("world.ridx");
    let shards_dir = tmp.0.join("shards");
    rsym_index::index_workspace(&rsym_index::IndexOptions {
        manifest_path: ws.join("Cargo.toml"),
        world_path: world_path.clone(),
        shards_dir: shards_dir.clone(),
        include_std: false,
        threads: 2,
        allow_proc_macros: false,
        ..Default::default()
    })
    .unwrap();

    let (client_conn, server_conn) = Connection::memory();
    let cfg = LspConfig {
        manifest_path: Some(ws.join("Cargo.toml")),
        world_path: Some(world_path),
        shards_dir: Some(shards_dir),
        include_std: false,
        diagnostics: false,
        threads: 2,
        isolate_indexer: false,
        ..LspConfig::default()
    };
    let srv_handle = std::thread::spawn(move || {
        rsym_lsp::run_with_connection(&server_conn, cfg).expect("run_with_connection");
    });

    let root_uri = Url::from_file_path(&ws).unwrap().to_string();
    let lib_uri = Url::from_file_path(&lib_path).unwrap().to_string();
    let sub_uri = Url::from_file_path(&sub_path).unwrap().to_string();

    let _ = send_req(
        &client_conn,
        1,
        "initialize",
        json!({ "rootUri": root_uri, "capabilities": {} }),
    );
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({ "textDocument": { "uri": lib_uri, "languageId": "rust", "version": 1, "text": lib_src } }),
        )))
        .unwrap();
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({ "textDocument": { "uri": sub_uri, "languageId": "rust", "version": 1, "text": sub_src } }),
        )))
        .unwrap();

    // 1. Renaming a workspace trait method FROM INSIDE `impl Greeter for Bot { fn |greet }` (line 6, col 7)
    //    must succeed and update trait decl, impl override, and both callers across files!
    let ren_from_impl = send_req(
        &client_conn,
        2,
        "textDocument/rename",
        json!({
            "textDocument": { "uri": lib_uri },
            "position": { "line": 6, "character": 7 },
            "newName": "salute"
        }),
    );
    let impl_changes = ren_from_impl["changes"]
        .as_object()
        .expect("trait method rename from impl block must succeed");
    assert_eq!(
        impl_changes.len(),
        2,
        "must edit lib.rs and sub.rs: {ren_from_impl}"
    );
    assert!(
        impl_changes[&lib_uri].as_array().unwrap().len() >= 3,
        "lib.rs must rename trait decl, impl override, and call_it: {ren_from_impl}"
    );
    assert!(
        !impl_changes[&sub_uri].as_array().unwrap().is_empty(),
        "sub.rs must rename b.greet(): {ren_from_impl}"
    );

    // 2. Fail-closed on unresolved/external trait impl (`impl UnknownExternalTrait for Bot { fn |foreign_op }`, line 9, col 7).
    let err_unknown_tr = send_req_raw(
        &client_conn,
        3,
        "textDocument/rename",
        json!({
            "textDocument": { "uri": lib_uri },
            "position": { "line": 9, "character": 7 },
            "newName": "renamed_op"
        }),
    );
    assert!(
        err_unknown_tr.error.is_some(),
        "unresolved trait impl method rename must fail closed: {err_unknown_tr:?}"
    );

    // 3. Out-of-line module with `{` inside `#[doc = "handles { braces }"]` (line 1, col 8) must still be refused!
    let err_attr_mod = send_req_raw(
        &client_conn,
        4,
        "textDocument/rename",
        json!({
            "textDocument": { "uri": lib_uri },
            "position": { "line": 1, "character": 8 },
            "newName": "sub2"
        }),
    );
    assert!(
        err_attr_mod.error.is_some(),
        "out-of-line mod with braces in attribute must fail closed: {err_attr_mod:?}"
    );

    // 4. Raw identifier `pub struct |r#type` (line 2, col 11) must be renameable!
    let ren_raw = send_req(
        &client_conn,
        5,
        "textDocument/rename",
        json!({
            "textDocument": { "uri": lib_uri },
            "position": { "line": 2, "character": 11 },
            "newName": "KindTag"
        }),
    );
    let raw_edits = ren_raw["changes"][&lib_uri]
        .as_array()
        .expect("raw ident rename edits");
    assert_eq!(
        raw_edits.len(),
        2,
        "expected both r#type decl and usage renamed: {ren_raw}"
    );

    // 5. Split inherent impl collision: renaming `Bot::alpha` (line 11, col 18) -> `beta` must refuse!
    let err_split_impl = send_req_raw(
        &client_conn,
        6,
        "textDocument/rename",
        json!({
            "textDocument": { "uri": lib_uri },
            "position": { "line": 11, "character": 18 },
            "newName": "beta"
        }),
    );
    assert!(
        err_split_impl.error.is_some(),
        "collision across split inherent impl blocks must fail closed: {err_split_impl:?}"
    );

    // 6. Field shorthand with comment inside modifier (`mut /* comment */ width`) must refuse!
    let err_mod_field = send_req_raw(
        &client_conn,
        7,
        "textDocument/rename",
        json!({
            "textDocument": { "uri": lib_uri },
            "position": { "line": 4, "character": 21 },
            "newName": "span_w"
        }),
    );
    assert!(
        err_mod_field.error.is_some(),
        "field shorthand `mut /* comment */ width` must refuse rename: {err_mod_field:?}"
    );

    // 7. Renaming `Bot` (line 4, col 11) updates `use crate::Bot as BotAlias;` cleanly, while cursor on `BotAlias` refuses!
    let ren_bot = send_req(
        &client_conn,
        8,
        "textDocument/rename",
        json!({
            "textDocument": { "uri": lib_uri },
            "position": { "line": 4, "character": 11 },
            "newName": "Robot"
        }),
    );
    assert!(
        ren_bot["changes"].as_object().is_some_and(|m| m.len() == 2),
        "renaming Bot with `use crate::Bot as BotAlias` must edit lib.rs and sub.rs cleanly: {ren_bot}"
    );
    let err_alias_cursor = send_req_raw(
        &client_conn,
        9,
        "textDocument/rename",
        json!({
            "textDocument": { "uri": sub_uri },
            "position": { "line": 1, "character": 21 },
            "newName": "OtherAlias"
        }),
    );
    assert!(
        err_alias_cursor.error.is_some(),
        "cursor on alias `BotAlias` must refuse cross-file rename: {err_alias_cursor:?}"
    );

    // 7b. Dirty multi-file overlay rename: shift lines in BOTH `lib.rs` (trait + impl) and `sub.rs`
    //     (caller) via unsaved `didChange`, then rename `b.greet()` from `sub.rs` and verify the
    //     emitted LSP ranges land on the shifted dirty line numbers (not stale on-disk lines)!
    let shifted_lib = format!("// extra 1\n// extra 2\n{lib_src}");
    let shifted_sub = format!("// shift 1\n// shift 2\n// shift 3\n{sub_src}");
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didChange".to_owned(),
            json!({
                "textDocument": { "uri": lib_uri, "version": 2 },
                "contentChanges": [{ "text": shifted_lib }]
            }),
        )))
        .unwrap();
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didChange".to_owned(),
            json!({
                "textDocument": { "uri": sub_uri, "version": 2 },
                "contentChanges": [{ "text": shifted_sub }]
            }),
        )))
        .unwrap();
    // `b.greet()` moved from line 7 -> line 10 (col 6) in `shifted_sub`;
    // `trait Greeter` moved from line 3 -> line 5 and `impl Greeter` from line 6 -> line 8 in `shifted_lib`.
    let ren_dirty = send_req(
        &client_conn,
        10,
        "textDocument/rename",
        json!({
            "textDocument": { "uri": sub_uri },
            "position": { "line": 10, "character": 6 },
            "newName": "cheer"
        }),
    );
    let dirty_lib_lines: Vec<u64> = ren_dirty["changes"][&lib_uri]
        .as_array()
        .expect("dirty lib edits")
        .iter()
        .filter_map(|e| e["range"]["start"]["line"].as_u64())
        .collect();
    let dirty_sub_lines: Vec<u64> = ren_dirty["changes"][&sub_uri]
        .as_array()
        .expect("dirty sub edits")
        .iter()
        .filter_map(|e| e["range"]["start"]["line"].as_u64())
        .collect();
    assert!(
        dirty_lib_lines.contains(&5) && dirty_lib_lines.contains(&8),
        "dirty multi-file rename must use shifted lib.rs lines (5 and 8): {dirty_lib_lines:?}"
    );
    assert!(
        dirty_sub_lines.contains(&10),
        "dirty multi-file rename must use shifted sub.rs line (10): {dirty_sub_lines:?}"
    );

    // 8. Live `.rsym.toml` edit while `rsym-lsp` is running activates `extra_api` without restart!
    let rsym_toml_path = ws.join(".rsym.toml");
    fs::write(&rsym_toml_path, "[cargo]\nfeatures = [\"extra_api\"]\n").unwrap();
    let toml_uri = Url::from_file_path(&rsym_toml_path).unwrap().to_string();
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "workspace/didChangeWatchedFiles".to_owned(),
            json!({ "changes": [{ "uri": toml_uri, "type": 1 }] }),
        )))
        .unwrap();
    let mut found_gated = false;
    for attempt in 0..40 {
        let syms = send_req(
            &client_conn,
            100 + attempt,
            "workspace/symbol",
            json!({ "query": "gated_fn" }),
        );
        if syms
            .as_array()
            .is_some_and(|arr| arr.iter().any(|s| s["name"] == json!("gated_fn")))
        {
            found_gated = true;
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    assert!(
        found_gated,
        "live `.rsym.toml` edit must reload cargo features and expose `gated_fn` without LSP restart"
    );

    let _ = send_req(&client_conn, 200, "shutdown", Value::Null);
    client_conn
        .sender
        .send(Message::Notification(Notification::new(
            "exit".to_owned(),
            Value::Null,
        )))
        .unwrap();
    srv_handle.join().expect("server clean exit");
}

#[test]
fn stale_compiler_quick_fix_rejected_after_edit_elsewhere_in_file_e2e() {
    let tmp = TempDir::new("stale-qf-elsewhere");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"stale_qf_demo\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    let lib_src = "pub fn demo() -> u32 {\n    let mut x = 1u32;\n    let _ = x;\n    x\n}\n";
    let lib_path = ws.join("src/lib.rs");
    fs::write(&lib_path, lib_src).unwrap();

    let root_uri = Url::from_file_path(&ws).unwrap().to_string();
    let lib_uri = Url::from_file_path(&lib_path).unwrap().to_string();

    let (srv_conn, cli_conn) = Connection::memory();
    let cfg = LspConfig {
        manifest_path: Some(ws.join("Cargo.toml")),
        world_path: Some(tmp.0.join("world.ridx")),
        shards_dir: Some(tmp.0.join("shards")),
        include_std: false,
        diagnostics: true,
        threads: 2,
        isolate_indexer: false,
        ..LspConfig::default()
    };
    let srv = std::thread::spawn(move || {
        run_with_connection(&srv_conn, cfg).expect("lsp server");
    });

    let _ = send_req(
        &cli_conn,
        1,
        "initialize",
        json!({ "rootUri": root_uri, "capabilities": {} }),
    );
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({ "textDocument": { "uri": lib_uri, "languageId": "rust", "version": 1, "text": lib_src } }),
        )))
        .unwrap();

    let rustc_diags =
        recv_publish_diagnostics_for(&cli_conn, &lib_uri, Duration::from_secs(30), |d| {
            d.iter()
                .any(|x| x["source"] == "rustc" && x["code"] == "unused_mut")
        });
    let mut_range = rustc_diags
        .iter()
        .find(|x| x["code"] == "unused_mut")
        .unwrap()["range"]
        .clone();

    // 1. Untouched file offers preferred quickfix ("remove this `mut`").
    let before = send_req(
        &cli_conn,
        2,
        "textDocument/codeAction",
        json!({
            "textDocument": { "uri": lib_uri },
            "range": mut_range,
            "context": { "only": ["quickfix"] }
        }),
    );
    assert!(
        before
            .as_array()
            .unwrap()
            .iter()
            .any(|a| a["kind"] == "quickfix" && a["isPreferred"] == true),
        "expected compiler quickfix before edit: {before:?}"
    );

    // 2. Edit line 2 to add `x += 1;` while leaving line 1 (`let mut x = 1u32;`) untouched!
    //    Span text `"mut "` STILL matches, but content fingerprint + doc version changed -> MUST reject!
    let edited = "pub fn demo() -> u32 {\n    let mut x = 1u32;\n    x += 1;\n    x\n}\n";
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didChange".to_owned(),
            json!({
                "textDocument": { "uri": lib_uri, "version": 2 },
                "contentChanges": [{ "text": edited }]
            }),
        )))
        .unwrap();
    let after = send_req(
        &cli_conn,
        3,
        "textDocument/codeAction",
        json!({
            "textDocument": { "uri": lib_uri },
            "range": mut_range,
            "context": { "only": ["quickfix"] }
        }),
    );
    assert!(
        !after
            .as_array()
            .unwrap()
            .iter()
            .any(|a| a["isPreferred"] == true),
        "stale compiler quickfix MUST be rejected after adding `x += 1;` elsewhere: {after:?}"
    );

    let _ = send_req(&cli_conn, 99, "shutdown", Value::Null);
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "exit".to_owned(),
            Value::Null,
        )))
        .unwrap();
    srv.join().unwrap();
}

#[test]
fn didsave_with_syntax_error_preserves_syntax_diagnostics_after_index_e2e() {
    let tmp = TempDir::new("didsave-syn-race-e2e");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"syn_save\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    let lib_path = ws.join("src/lib.rs");
    let clean_src = "pub fn ok() -> u32 { 1 }\n";
    fs::write(&lib_path, clean_src).unwrap();

    let root_uri = Url::from_file_path(&ws).unwrap().to_string();
    let lib_uri = Url::from_file_path(&lib_path).unwrap().to_string();

    let (srv_conn, cli_conn) = Connection::memory();
    let cfg = LspConfig {
        manifest_path: Some(ws.join("Cargo.toml")),
        world_path: Some(tmp.0.join("world.ridx")),
        shards_dir: Some(tmp.0.join("shards")),
        include_std: false,
        diagnostics: false,
        threads: 2,
        isolate_indexer: false,
        ..LspConfig::default()
    };
    let srv = std::thread::spawn(move || {
        run_with_connection(&srv_conn, cfg).expect("lsp server");
    });

    let _ = send_req(
        &cli_conn,
        1,
        "initialize",
        json!({ "rootUri": root_uri, "capabilities": {} }),
    );
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();
    wait_index_done(&cli_conn);

    // Open clean file, immediately introduce syntax error AND save before the 300ms didChange debounce fires!
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({ "textDocument": { "uri": lib_uri, "languageId": "rust", "version": 1, "text": clean_src } }),
        )))
        .unwrap();
    let broken_src = "pub fn broken( {\n";
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didChange".to_owned(),
            json!({
                "textDocument": { "uri": lib_uri, "version": 2 },
                "contentChanges": [{ "text": broken_src }]
            }),
        )))
        .unwrap();
    fs::write(&lib_path, broken_src).unwrap();
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didSave".to_owned(),
            json!({ "textDocument": { "uri": lib_uri } }),
        )))
        .unwrap();

    // Must receive syntax-error diagnostic cleanly even as fast incremental reindex completes!
    let diags = recv_publish_diagnostics_for(&cli_conn, &lib_uri, Duration::from_secs(10), |d| {
        d.iter()
            .any(|x| x["source"] == "rsym" && x["code"] == "syntax-error")
    });
    assert!(
        diags.iter().any(|x| x["code"] == "syntax-error"),
        "expected syntax-error diagnostic after didSave: {diags:?}"
    );

    let _ = send_req(&cli_conn, 99, "shutdown", Value::Null);
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "exit".to_owned(),
            Value::Null,
        )))
        .unwrap();
    srv.join().unwrap();
}

#[test]
fn cfg_inactive_file_hint_and_enable_feature_action_e2e() {
    let tmp = TempDir::new("cfg-inactive-hint");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"gpu_demo\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[features]\ndefault = []\ngpu = []\n",
    )
    .unwrap();
    let lib_path = ws.join("src/lib.rs");
    let gpu_path = ws.join("src/gpu.rs");
    fs::write(
        &lib_path,
        "#[cfg(feature = \"gpu\")]\npub mod gpu;\npub fn base() {}\n",
    )
    .unwrap();
    let gpu_src = "pub fn launch_kernel() -> u32 { 42 }\n";
    fs::write(&gpu_path, gpu_src).unwrap();

    let root_uri = Url::from_file_path(&ws).unwrap().to_string();
    let gpu_uri = Url::from_file_path(&gpu_path).unwrap().to_string();

    let (srv_conn, cli_conn) = Connection::memory();
    let cfg = LspConfig {
        manifest_path: Some(ws.join("Cargo.toml")),
        world_path: Some(tmp.0.join("world.ridx")),
        shards_dir: Some(tmp.0.join("shards")),
        include_std: false,
        diagnostics: false,
        threads: 2,
        isolate_indexer: false,
        ..LspConfig::default()
    };
    let srv = std::thread::spawn(move || {
        run_with_connection(&srv_conn, cfg).expect("lsp server");
    });

    let init = send_req(
        &cli_conn,
        1,
        "initialize",
        json!({ "rootUri": root_uri, "capabilities": {} }),
    );
    let cmds = init
        .pointer("/capabilities/executeCommandProvider/commands")
        .and_then(Value::as_array)
        .expect("executeCommandProvider.commands");
    assert!(
        cmds.iter().any(|c| c == "rsym.enableFeature"),
        "expected rsym.enableFeature in advertised commands: {cmds:?}"
    );
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();
    wait_index_done(&cli_conn);

    // 1. Open `src/gpu.rs` while feature `gpu` is inactive -> receives non-spammy Hint diagnostic!
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({ "textDocument": { "uri": gpu_uri, "languageId": "rust", "version": 1, "text": gpu_src } }),
        )))
        .unwrap();
    let hint_diags =
        recv_publish_diagnostics_for(&cli_conn, &gpu_uri, Duration::from_secs(10), |d| {
            d.iter()
                .any(|x| x["source"] == "rsym" && x["code"] == "inactive-cfg" && x["severity"] == 4)
        });
    let msg = hint_diags[0]["message"].as_str().unwrap_or("");
    assert!(
        msg.contains("feature = \"gpu\"") && msg.contains("gpu_demo"),
        "inactive-cfg hint must explain gating feature and crate: {msg}"
    );

    // 2. Request `textDocument/codeAction` on line 0 -> offers `rsym.enableFeature` action!
    let actions = send_req(
        &cli_conn,
        2,
        "textDocument/codeAction",
        json!({
            "textDocument": { "uri": gpu_uri },
            "range": { "start": { "line": 0, "character": 0 }, "end": { "line": 0, "character": 0 } },
            "context": { "only": ["quickfix"] }
        }),
    );
    let enable_act = actions
        .as_array()
        .unwrap()
        .iter()
        .find(|a| a.pointer("/command/command") == Some(&json!("rsym.enableFeature")))
        .unwrap_or_else(|| panic!("expected rsym.enableFeature code action, got {actions:?}"));
    let cmd_args = enable_act.pointer("/command/arguments").cloned().unwrap();

    // 3. Execute `rsym.enableFeature` -> reindexes with `gpu` active, clears hint, activates `launch_kernel`!
    let exec_res = send_req(
        &cli_conn,
        3,
        "workspace/executeCommand",
        json!({ "command": "rsym.enableFeature", "arguments": cmd_args }),
    );
    assert_eq!(exec_res["status"], json!("scheduled"));

    let cleared = recv_publish_diagnostics_for(&cli_conn, &gpu_uri, Duration::from_secs(20), |d| {
        !d.iter().any(|x| x["code"] == "inactive-cfg")
    });
    assert!(
        cleared.is_empty(),
        "inactive-cfg hint must clear once gpu feature is enabled"
    );

    let syms = send_req(
        &cli_conn,
        4,
        "workspace/symbol",
        json!({ "query": "launch_kernel" }),
    );
    assert!(
        syms.as_array()
            .is_some_and(|a| a.iter().any(|s| s["name"] == json!("launch_kernel"))),
        "launch_kernel must become indexed after enabling gpu feature: {syms:?}"
    );

    let _ = send_req(&cli_conn, 99, "shutdown", Value::Null);
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "exit".to_owned(),
            Value::Null,
        )))
        .unwrap();
    srv.join().unwrap();
}

#[test]
fn multi_root_workspace_folders_isolation_same_name_crates_codelens_and_dynamic_add_remove_e2e() {
    let tmp = TempDir::new("multi-root-e2e");
    let root_a = tmp.0.join("root_a");
    let root_b = tmp.0.join("root_b");
    let root_c = tmp.0.join("root_c");
    for r in [&root_a, &root_b, &root_c] {
        fs::create_dir_all(r.join("src")).unwrap();
    }

    // Both `root_a` and `root_b` intentionally use the EXACT SAME package name `shared_pkg`
    // AND independent `.rsym.toml` feature sets!
    fs::write(
        root_a.join("Cargo.toml"),
        "[package]\nname = \"shared_pkg\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[features]\ndefault = []\nfeat_a = []\n",
    )
    .unwrap();
    fs::write(
        root_a.join(".rsym.toml"),
        "[cargo]\nfeatures = [\"feat_a\"]\n",
    )
    .unwrap();
    let lib_a_src = concat!(
        "pub fn common_fn() -> u32 { 100 }\n",
        "#[cfg(feature = \"feat_a\")]\n",
        "pub fn alpha_only() -> u32 { common_fn() }\n",
        "#[test]\n",
        "fn smoke_test() {}\n",
    );
    let lib_a_path = root_a.join("src/lib.rs");
    fs::write(&lib_a_path, lib_a_src).unwrap();

    fs::write(
        root_b.join("Cargo.toml"),
        "[package]\nname = \"shared_pkg\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[features]\ndefault = []\nfeat_b = []\n",
    )
    .unwrap();
    fs::write(
        root_b.join(".rsym.toml"),
        "[cargo]\nfeatures = [\"feat_b\"]\n",
    )
    .unwrap();
    let lib_b_src = concat!(
        "// extra header line so common_fn is on a different line than root_a!\n",
        "// second header line\n",
        "pub fn common_fn() -> &'static str { \"from_b\" }\n",
        "#[cfg(feature = \"feat_b\")]\n",
        "pub fn beta_only() -> &'static str { common_fn() }\n",
        "#[test]\n",
        "fn smoke_test() {}\n",
    );
    let lib_b_path = root_b.join("src/lib.rs");
    fs::write(&lib_b_path, lib_b_src).unwrap();

    fs::write(
        root_c.join("Cargo.toml"),
        "[package]\nname = \"gamma_pkg\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    let lib_c_src = "pub fn gamma_only() -> u32 { 3 }\n#[test]\nfn gamma_test() {}\n";
    let lib_c_path = root_c.join("src/lib.rs");
    fs::write(&lib_c_path, lib_c_src).unwrap();

    let uri_a_root = Url::from_file_path(&root_a).unwrap().to_string();
    let uri_b_root = Url::from_file_path(&root_b).unwrap().to_string();
    let uri_c_root = Url::from_file_path(&root_c).unwrap().to_string();
    let uri_a_lib = Url::from_file_path(&lib_a_path).unwrap().to_string();
    let uri_b_lib = Url::from_file_path(&lib_b_path).unwrap().to_string();
    let uri_c_lib = Url::from_file_path(&lib_c_path).unwrap().to_string();

    let (srv_conn, cli_conn) = Connection::memory();
    let cfg = LspConfig {
        manifest_path: None,
        world_path: None,
        shards_dir: Some(tmp.0.join("shards")),
        include_std: false,
        diagnostics: false,
        threads: 2,
        isolate_indexer: false,
        ..LspConfig::default()
    };
    let srv = std::thread::spawn(move || {
        run_with_connection(&srv_conn, cfg).expect("multi-root lsp server");
    });

    // 1. Initialize with two workspaceFolders + portable `rsym.runSingle` command capability.
    let init = send_req(
        &cli_conn,
        1,
        "initialize",
        json!({
            "workspaceFolders": [
                { "uri": uri_a_root, "name": "root_a" },
                { "uri": uri_b_root, "name": "root_b" }
            ],
            "capabilities": {
                "experimental": {
                    "commands": { "commands": ["rsym.runSingle"] }
                }
            }
        }),
    );
    assert_eq!(
        init.pointer("/capabilities/workspace/workspaceFolders/supported"),
        Some(&json!(true)),
        "initialize must advertise workspace.workspaceFolders.supported = true"
    );
    assert_eq!(
        init.pointer("/capabilities/workspace/workspaceFolders/changeNotifications"),
        Some(&json!(true)),
        "initialize must advertise workspace.workspaceFolders.changeNotifications = true"
    );
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();

    // Multi-root startup is lazy: open files in root_a and root_b to activate both on demand.
    for (uri, path) in [
        (&uri_a_lib, &root_a.join("src/lib.rs")),
        (&uri_b_lib, &root_b.join("src/lib.rs")),
    ] {
        cli_conn
            .sender
            .send(Message::Notification(Notification::new(
                "textDocument/didOpen".to_owned(),
                json!({
                    "textDocument": {
                        "uri": uri,
                        "languageId": "rust",
                        "version": 1,
                        "text": fs::read_to_string(path).unwrap()
                    }
                }),
            )))
            .unwrap();
    }
    wait_index_done(&cli_conn);
    wait_index_done(&cli_conn);

    // 2. Same-named crate isolation: `common_fn()` in `root_a` jumps to `root_a/src/lib.rs:0`,
    //    while `common_fn()` in `root_b` jumps to `root_b/src/lib.rs:2`!
    let def_a = send_req(
        &cli_conn,
        2,
        "textDocument/definition",
        json!({
            "textDocument": { "uri": uri_a_lib },
            "position": { "line": 2, "character": 31 }
        }),
    );
    let defs_a = def_a.as_array().expect("defs_a");
    assert!(
        !defs_a.is_empty(),
        "expected definition in root_a: {defs_a:?}"
    );
    assert_eq!(defs_a[0]["uri"], json!(uri_a_lib));
    assert_eq!(defs_a[0]["range"]["start"]["line"], json!(0));

    let def_b = send_req(
        &cli_conn,
        3,
        "textDocument/definition",
        json!({
            "textDocument": { "uri": uri_b_lib },
            "position": { "line": 4, "character": 39 }
        }),
    );
    let defs_b = def_b.as_array().expect("defs_b");
    assert!(
        !defs_b.is_empty(),
        "expected definition in root_b: {defs_b:?}"
    );
    assert_eq!(defs_b[0]["uri"], json!(uri_b_lib));
    assert_eq!(defs_b[0]["range"]["start"]["line"], json!(2));

    // 3. Independent features + workspace/symbol across BOTH roots!
    let syms_all = send_req(
        &cli_conn,
        4,
        "workspace/symbol",
        json!({ "query": "_only" }),
    );
    let sym_names: Vec<&str> = syms_all
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|s| s["name"].as_str())
        .collect();
    assert!(
        sym_names.contains(&"alpha_only") && sym_names.contains(&"beta_only"),
        "workspace/symbol must search both roots with independent features: {sym_names:?}"
    );

    // 4. CodeLens + runnables workspaceRoot & active-feature isolation (NEVER leak root_a onto root_b!).
    let lenses_a = send_req(
        &cli_conn,
        5,
        "textDocument/codeLens",
        json!({ "textDocument": { "uri": uri_a_lib } }),
    );
    let res_a = send_req(&cli_conn, 6, "codeLens/resolve", lenses_a[0].clone());
    assert_eq!(
        res_a.pointer("/command/command"),
        Some(&json!("rsym.runSingle"))
    );
    assert_eq!(
        res_a.pointer("/command/arguments/0/args/workspaceRoot"),
        Some(&json!(root_a.to_string_lossy()))
    );
    let args_a: Vec<&str> = res_a
        .pointer("/command/arguments/0/args/cargoArgs")
        .unwrap()
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert!(
        args_a.windows(2).any(|w| w == ["--features", "feat_a"]),
        "root_a runnable must carry root_a's feat_a: {args_a:?}"
    );

    let lenses_b = send_req(
        &cli_conn,
        7,
        "textDocument/codeLens",
        json!({ "textDocument": { "uri": uri_b_lib } }),
    );
    let res_b = send_req(&cli_conn, 8, "codeLens/resolve", lenses_b[0].clone());
    assert_eq!(
        res_b.pointer("/command/command"),
        Some(&json!("rsym.runSingle"))
    );
    assert_eq!(
        res_b.pointer("/command/arguments/0/args/workspaceRoot"),
        Some(&json!(root_b.to_string_lossy())),
        "root_b runnable MUST use root_b workspaceRoot (never leak root_a!)"
    );
    let args_b: Vec<&str> = res_b
        .pointer("/command/arguments/0/args/cargoArgs")
        .unwrap()
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert!(
        args_b.windows(2).any(|w| w == ["--features", "feat_b"]),
        "root_b runnable must carry root_b's feat_b: {args_b:?}"
    );

    // 5. Dynamic workspace folder ADD (`root_c`) via `workspace/didChangeWorkspaceFolders`
    //    (added lazily as Dormant in multi-root mode; opening `uri_c_lib` activates it on demand).
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "workspace/didChangeWorkspaceFolders".to_owned(),
            json!({
                "event": {
                    "added": [{ "uri": uri_c_root, "name": "root_c" }],
                    "removed": []
                }
            }),
        )))
        .unwrap();
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({
                "textDocument": {
                    "uri": uri_c_lib,
                    "languageId": "rust",
                    "version": 1,
                    "text": fs::read_to_string(root_c.join("src/lib.rs")).unwrap()
                }
            }),
        )))
        .unwrap();
    wait_index_done(&cli_conn);

    let syms_gamma = send_req(
        &cli_conn,
        9,
        "workspace/symbol",
        json!({ "query": "gamma_only" }),
    );
    assert!(
        syms_gamma
            .as_array()
            .is_some_and(|a| a.iter().any(|s| s["name"] == json!("gamma_only"))),
        "dynamically added root_c must appear in workspace/symbol: {syms_gamma:?}"
    );
    let lenses_c = send_req(
        &cli_conn,
        10,
        "textDocument/codeLens",
        json!({ "textDocument": { "uri": uri_c_lib } }),
    );
    let res_c = send_req(&cli_conn, 11, "codeLens/resolve", lenses_c[0].clone());
    assert_eq!(
        res_c.pointer("/command/arguments/0/args/workspaceRoot"),
        Some(&json!(root_c.to_string_lossy()))
    );

    // 6. Dynamic workspace folder REMOVE (`root_b`): symbols from `root_b` disappear while
    //    `root_a` and `root_c` keep serving cleanly!
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "workspace/didChangeWorkspaceFolders".to_owned(),
            json!({
                "event": {
                    "added": [],
                    "removed": [{ "uri": uri_b_root, "name": "root_b" }]
                }
            }),
        )))
        .unwrap();

    let syms_after_rm = send_req(
        &cli_conn,
        12,
        "workspace/symbol",
        json!({ "query": "_only" }),
    );
    let names_after: Vec<&str> = syms_after_rm
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|s| s["name"].as_str())
        .collect();
    assert!(
        names_after.contains(&"alpha_only")
            && names_after.contains(&"gamma_only")
            && !names_after.contains(&"beta_only"),
        "removed root_b must disappear from workspace/symbol while root_a & root_c stay live: {names_after:?}"
    );

    let _ = send_req(&cli_conn, 99, "shutdown", Value::Null);
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "exit".to_owned(),
            Value::Null,
        )))
        .unwrap();
    srv.join().unwrap();
}

#[test]
fn nested_workspace_root_removal_preserves_unsaved_open_docs_and_incremental_edits_e2e() {
    let tmp = TempDir::new("nested-root-remove-open-doc");
    let parent = tmp.0.join("parent_ws");
    let nested = parent.join("nested_crate");
    fs::create_dir_all(parent.join("src")).unwrap();
    fs::create_dir_all(nested.join("src")).unwrap();
    fs::write(
        parent.join("Cargo.toml"),
        "[package]\nname = \"parent_pkg\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    fs::write(
        parent.join("src/lib.rs"),
        "pub fn parent_fn() -> u32 { 1 }\n",
    )
    .unwrap();
    fs::write(
        nested.join("Cargo.toml"),
        "[package]\nname = \"nested_pkg\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    let nested_lib = nested.join("src/lib.rs");
    let disk_src = "pub fn disk_item() -> u32 { 1 }\n";
    fs::write(&nested_lib, disk_src).unwrap();

    let parent_uri = Url::from_file_path(&parent).unwrap().to_string();
    let nested_uri = Url::from_file_path(&nested).unwrap().to_string();
    let nested_lib_uri = Url::from_file_path(&nested_lib).unwrap().to_string();

    let (srv_conn, cli_conn) = Connection::memory();
    let cfg = LspConfig {
        manifest_path: None,
        world_path: None,
        shards_dir: Some(tmp.0.join("shards")),
        include_std: false,
        diagnostics: false,
        threads: 2,
        isolate_indexer: false,
        ..LspConfig::default()
    };
    let srv = std::thread::spawn(move || {
        run_with_connection(&srv_conn, cfg).expect("nested multi-root lsp server");
    });

    let _ = send_req(
        &cli_conn,
        1,
        "initialize",
        json!({
            "workspaceFolders": [
                { "uri": parent_uri, "name": "parent_ws" },
                { "uri": nested_uri, "name": "nested_crate" }
            ],
            "capabilities": {}
        }),
    );
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();

    // 1. Open nested file (activating nested root lazily) and make an UNSAVED edit adding `unsaved_item`.
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({
                "textDocument": {
                    "uri": nested_lib_uri,
                    "languageId": "rust",
                    "version": 1,
                    "text": disk_src
                }
            }),
        )))
        .unwrap();
    wait_index_done(&cli_conn);
    let unsaved_src = "pub fn disk_item() -> u32 { 1 }\npub fn unsaved_item() -> u32 { 2 }\n";
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didChange".to_owned(),
            json!({
                "textDocument": { "uri": nested_lib_uri, "version": 2 },
                "contentChanges": [{ "text": unsaved_src }]
            }),
        )))
        .unwrap();

    let syms_before = send_req(
        &cli_conn,
        2,
        "textDocument/documentSymbol",
        json!({ "textDocument": { "uri": nested_lib_uri } }),
    );
    assert!(
        syms_before
            .as_array()
            .is_some_and(|a| a.iter().any(|s| s["name"] == json!("unsaved_item"))),
        "expected unsaved_item before nested root removal: {syms_before:?}"
    );

    // 2. Remove the nested workspace root via `workspace/didChangeWorkspaceFolders`.
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "workspace/didChangeWorkspaceFolders".to_owned(),
            json!({
                "event": {
                    "added": [],
                    "removed": [{ "uri": nested_uri, "name": "nested_crate" }]
                }
            }),
        )))
        .unwrap();

    // 3. `documentSymbol` MUST still return `unsaved_item` from the migrated buffer!
    let syms_after_rm = send_req(
        &cli_conn,
        3,
        "textDocument/documentSymbol",
        json!({ "textDocument": { "uri": nested_lib_uri } }),
    );
    assert!(
        syms_after_rm
            .as_array()
            .is_some_and(|a| a.iter().any(|s| s["name"] == json!("unsaved_item"))),
        "removing nested root MUST migrate unsaved open doc into parent root: {syms_after_rm:?}"
    );

    // 4. Subsequent INCREMENTAL `didChange` (range edit at line 2) MUST apply cleanly against the
    //    migrated unsaved text (NOT fall back to 1-line disk content!).
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didChange".to_owned(),
            json!({
                "textDocument": { "uri": nested_lib_uri, "version": 3 },
                "contentChanges": [{
                    "range": {
                        "start": { "line": 2, "character": 0 },
                        "end": { "line": 2, "character": 0 }
                    },
                    "text": "pub fn incremental_after_remove() -> u32 { 3 }\n"
                }]
            }),
        )))
        .unwrap();

    let syms_after_inc = send_req(
        &cli_conn,
        4,
        "textDocument/documentSymbol",
        json!({ "textDocument": { "uri": nested_lib_uri } }),
    );
    let names_after_inc: Vec<&str> = syms_after_inc
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|s| s["name"].as_str())
        .collect();
    assert!(
        names_after_inc.contains(&"unsaved_item")
            && names_after_inc.contains(&"incremental_after_remove"),
        "incremental didChange after nested root removal must preserve unsaved buffer and apply cleanly: {names_after_inc:?}"
    );

    let _ = send_req(&cli_conn, 99, "shutdown", Value::Null);
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "exit".to_owned(),
            Value::Null,
        )))
        .unwrap();
    srv.join().unwrap();
}

#[test]
fn dynamically_added_root_inherits_cargo_target_and_all_features_e2e() {
    let tmp = TempDir::new("dyn-root-cargo-cfg");
    let root_a = tmp.0.join("root_a");
    let root_b = tmp.0.join("root_b");
    let root_c = tmp.0.join("root_c");
    for (r, pkg, sym) in [
        (&root_a, "pkg_a", "extra_a"),
        (&root_b, "pkg_b", "extra_b"),
        (&root_c, "pkg_c", "extra_c"),
    ] {
        fs::create_dir_all(r.join("src")).unwrap();
        fs::write(
            r.join("Cargo.toml"),
            format!(
                "[package]\nname = \"{pkg}\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[features]\ndefault = []\nextra = []\n"
            ),
        )
        .unwrap();
        fs::write(
            r.join("src/lib.rs"),
            format!(
                "#[cfg(feature = \"extra\")]\npub fn {sym}() -> u32 {{ 1 }}\n#[test]\nfn smoke_test() {{}}\n"
            ),
        )
        .unwrap();
    }

    let uri_a = Url::from_file_path(&root_a).unwrap().to_string();
    let uri_b = Url::from_file_path(&root_b).unwrap().to_string();
    let uri_c = Url::from_file_path(&root_c).unwrap().to_string();
    let uri_b_lib = Url::from_file_path(root_b.join("src/lib.rs"))
        .unwrap()
        .to_string();
    let uri_c_lib = Url::from_file_path(root_c.join("src/lib.rs"))
        .unwrap()
        .to_string();

    let (srv_conn, cli_conn) = Connection::memory();
    let cfg = LspConfig {
        manifest_path: None,
        world_path: None,
        shards_dir: Some(tmp.0.join("shards")),
        include_std: false,
        diagnostics: false,
        threads: 2,
        isolate_indexer: false,
        cargo_cfg: rsym_index::CargoConfig {
            target: Some("x86_64-unknown-linux-gnu".to_owned()),
            all_features: true,
            ..rsym_index::CargoConfig::default()
        },
        ..LspConfig::default()
    };
    let srv = std::thread::spawn(move || {
        run_with_connection(&srv_conn, cfg).expect("dyn-root cargo cfg lsp server");
    });

    let _ = send_req(
        &cli_conn,
        1,
        "initialize",
        json!({
            "workspaceFolders": [{ "uri": uri_a, "name": "root_a" }],
            "capabilities": {
                "experimental": {
                    "commands": { "commands": ["rsym.runSingle"] }
                }
            }
        }),
    );
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();
    wait_index_done(&cli_conn);

    // 1. Dynamically add `root_b` -> opening its file activates it lazily & inherits `--target` / `--all-features`!
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "workspace/didChangeWorkspaceFolders".to_owned(),
            json!({
                "event": {
                    "added": [{ "uri": uri_b, "name": "root_b" }],
                    "removed": []
                }
            }),
        )))
        .unwrap();
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({
                "textDocument": {
                    "uri": uri_b_lib,
                    "languageId": "rust",
                    "version": 1,
                    "text": fs::read_to_string(root_b.join("src/lib.rs")).unwrap()
                }
            }),
        )))
        .unwrap();
    wait_index_done(&cli_conn);

    let lenses_b = send_req(
        &cli_conn,
        2,
        "textDocument/codeLens",
        json!({ "textDocument": { "uri": uri_b_lib } }),
    );
    let res_b = send_req(&cli_conn, 3, "codeLens/resolve", lenses_b[0].clone());
    let args_b: Vec<&str> = res_b
        .pointer("/command/arguments/0/args/cargoArgs")
        .unwrap()
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert!(
        args_b.contains(&"--all-features"),
        "dynamically added root_b runnable must inherit --all-features: {args_b:?}"
    );
    assert!(
        args_b
            .windows(2)
            .any(|w| w == ["--target", "x86_64-unknown-linux-gnu"]),
        "dynamically added root_b runnable must inherit --target: {args_b:?}"
    );
    let syms_b = send_req(
        &cli_conn,
        4,
        "workspace/symbol",
        json!({ "query": "extra_b" }),
    );
    assert!(
        syms_b
            .as_array()
            .is_some_and(|a| a.iter().any(|s| s["name"] == json!("extra_b"))),
        "dynamically added root_b indexing must inherit --all-features: {syms_b:?}"
    );

    // 2. Live `didChangeConfiguration` updates target -> dynamically added `root_c` inherits it too!
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "workspace/didChangeConfiguration".to_owned(),
            json!({
                "settings": {
                    "rsym": {
                        "cargo": {
                            "target": "aarch64-unknown-linux-gnu",
                            "allFeatures": true
                        }
                    }
                }
            }),
        )))
        .unwrap();
    // Both existing roots (`root_a`, `root_b`) reindex for the new target.
    wait_index_done(&cli_conn);
    wait_index_done(&cli_conn);

    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "workspace/didChangeWorkspaceFolders".to_owned(),
            json!({
                "event": {
                    "added": [{ "uri": uri_c, "name": "root_c" }],
                    "removed": []
                }
            }),
        )))
        .unwrap();
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({
                "textDocument": {
                    "uri": uri_c_lib,
                    "languageId": "rust",
                    "version": 1,
                    "text": fs::read_to_string(root_c.join("src/lib.rs")).unwrap()
                }
            }),
        )))
        .unwrap();
    wait_index_done(&cli_conn);

    let lenses_c = send_req(
        &cli_conn,
        5,
        "textDocument/codeLens",
        json!({ "textDocument": { "uri": uri_c_lib } }),
    );
    let res_c = send_req(&cli_conn, 6, "codeLens/resolve", lenses_c[0].clone());
    let args_c: Vec<&str> = res_c
        .pointer("/command/arguments/0/args/cargoArgs")
        .unwrap()
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert!(
        args_c.contains(&"--all-features"),
        "dynamically added root_c runnable must inherit live didChangeConfiguration --all-features: {args_c:?}"
    );
    assert!(
        args_c
            .windows(2)
            .any(|w| w == ["--target", "aarch64-unknown-linux-gnu"]),
        "dynamically added root_c runnable must inherit live didChangeConfiguration --target: {args_c:?}"
    );

    let _ = send_req(&cli_conn, 99, "shutdown", Value::Null);
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "exit".to_owned(),
            Value::Null,
        )))
        .unwrap();
    srv.join().unwrap();
}

#[test]
fn compiler_quick_fix_survives_clean_save_and_world_swap_e2e() {
    let tmp = TempDir::new("qf-clean-save-swap-e2e");
    let ws = tmp.0.join("ws");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"qf_save_swap\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    let lib_path = ws.join("src/lib.rs");
    let initial_src = "pub fn demo() -> u32 {\n    1\n}\n";
    fs::write(&lib_path, initial_src).unwrap();

    let root_uri = Url::from_file_path(&ws).unwrap().to_string();
    let lib_uri = Url::from_file_path(&lib_path).unwrap().to_string();

    let (srv_conn, cli_conn) = Connection::memory();
    let cfg = LspConfig {
        manifest_path: Some(ws.join("Cargo.toml")),
        world_path: Some(tmp.0.join("world.ridx")),
        shards_dir: Some(tmp.0.join("shards")),
        include_std: false,
        diagnostics: true,
        threads: 2,
        isolate_indexer: false,
        ..LspConfig::default()
    };
    let srv = std::thread::spawn(move || {
        run_with_connection(&srv_conn, cfg).expect("qf save swap lsp server");
    });

    let _ = send_req(
        &cli_conn,
        1,
        "initialize",
        json!({ "rootUri": root_uri, "capabilities": {} }),
    );
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();
    wait_index_done(&cli_conn);

    // 1. Open clean file (version 1).
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({
                "textDocument": {
                    "uri": lib_uri,
                    "languageId": "rust",
                    "version": 1,
                    "text": initial_src
                }
            }),
        )))
        .unwrap();

    // 2. Edit (version 2) to introduce `unused_mut` and save to disk (`didSave`).
    //    Incremental index publishes a new world.ridx (resetting `doc_versions[key]` to 0)
    //    while `cargo check` runs for version 2!
    let saved_src = "pub fn demo() -> u32 {\n    let mut x = 1u32;\n    let _ = x;\n    x\n}\n";
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didChange".to_owned(),
            json!({
                "textDocument": { "uri": lib_uri, "version": 2 },
                "contentChanges": [{ "text": saved_src }]
            }),
        )))
        .unwrap();
    fs::write(&lib_path, saved_src).unwrap();
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didSave".to_owned(),
            json!({ "textDocument": { "uri": lib_uri } }),
        )))
        .unwrap();

    let rustc_diags =
        recv_publish_diagnostics_for(&cli_conn, &lib_uri, Duration::from_secs(30), |d| {
            d.iter()
                .any(|x| x["source"] == "rustc" && x["code"] == "unused_mut")
        });
    let mut_range = rustc_diags
        .iter()
        .find(|x| x["code"] == "unused_mut")
        .unwrap()["range"]
        .clone();

    // Also force an explicit reload/world-swap cycle to be 100% certain reconciliation has run.
    let _ = send_req(
        &cli_conn,
        2,
        "workspace/executeCommand",
        json!({ "command": "rsym.reloadWorkspace", "arguments": [lib_uri] }),
    );
    wait_index_done(&cli_conn);

    // 3. Valid Quick Fix MUST still be offered after clean save + world swap!
    let after_save_swap = send_req(
        &cli_conn,
        3,
        "textDocument/codeAction",
        json!({
            "textDocument": { "uri": lib_uri },
            "range": mut_range,
            "context": { "only": ["quickfix"] }
        }),
    );
    assert!(
        after_save_swap
            .as_array()
            .unwrap()
            .iter()
            .any(|a| a["kind"] == "quickfix" && a["isPreferred"] == true),
        "valid compiler quickfix must remain available after clean save + world swap: {after_save_swap:?}"
    );

    // 4. Subsequent edit changing content (`x += 1;`) MUST still reject the stale Quick Fix!
    let edited_src = "pub fn demo() -> u32 {\n    let mut x = 1u32;\n    x += 1;\n    x\n}\n";
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didChange".to_owned(),
            json!({
                "textDocument": { "uri": lib_uri, "version": 3 },
                "contentChanges": [{ "text": edited_src }]
            }),
        )))
        .unwrap();
    let after_edit = send_req(
        &cli_conn,
        4,
        "textDocument/codeAction",
        json!({
            "textDocument": { "uri": lib_uri },
            "range": mut_range,
            "context": { "only": ["quickfix"] }
        }),
    );
    assert!(
        !after_edit
            .as_array()
            .unwrap()
            .iter()
            .any(|a| a["isPreferred"] == true),
        "stale quickfix must STILL be rejected after editing to add `x += 1;`: {after_edit:?}"
    );

    let _ = send_req(&cli_conn, 99, "shutdown", Value::Null);
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "exit".to_owned(),
            Value::Null,
        )))
        .unwrap();
    srv.join().unwrap();
}

#[test]
fn empty_workspace_folders_no_underflow_panic_and_dynamic_add_e2e() {
    let tmp = TempDir::new("empty-ws-folders-e2e");
    let later_ws = tmp.0.join("later_ws");
    fs::create_dir_all(later_ws.join("src")).unwrap();
    fs::write(
        later_ws.join("Cargo.toml"),
        "[package]\nname = \"later_pkg\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[features]\ndefault = []\nextra = []\n",
    )
    .unwrap();
    let later_lib = later_ws.join("src/lib.rs");
    fs::write(
        &later_lib,
        "#[cfg(feature = \"extra\")]\npub fn later_extra() -> u32 { 7 }\n#[test]\nfn later_test() {}\n",
    )
    .unwrap();
    let later_uri = Url::from_file_path(&later_ws).unwrap().to_string();
    let later_lib_uri = Url::from_file_path(&later_lib).unwrap().to_string();

    let (srv_conn, cli_conn) = Connection::memory();
    let cfg = LspConfig {
        manifest_path: None,
        world_path: None,
        shards_dir: Some(tmp.0.join("shards")),
        include_std: false,
        diagnostics: false,
        threads: 2,
        isolate_indexer: false,
        ..LspConfig::default()
    };
    let srv = std::thread::spawn(move || {
        run_with_connection(&srv_conn, cfg).expect("empty workspaceFolders lsp server");
    });

    // 1. Initialize with explicitly empty `workspaceFolders: []` (no rootUri/rootPath).
    let _ = send_req(
        &cli_conn,
        1,
        "initialize",
        json!({ "workspaceFolders": [], "capabilities": {} }),
    );
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "initialized".to_owned(),
            json!({}),
        )))
        .unwrap();

    // 2. Notifications & commands with empty `roots` MUST NOT underflow-panic in debug builds!
    let orphan_uri = Url::from_file_path(later_ws.join("src/orphan.rs"))
        .unwrap()
        .to_string();
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({
                "textDocument": {
                    "uri": orphan_uri,
                    "languageId": "rust",
                    "version": 1,
                    "text": "pub fn orphan() {}\n"
                }
            }),
        )))
        .unwrap();
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didClose".to_owned(),
            json!({ "textDocument": { "uri": orphan_uri } }),
        )))
        .unwrap();
    let enable_resp = send_req(
        &cli_conn,
        2,
        "workspace/executeCommand",
        json!({ "command": "rsym.enableFeature", "arguments": ["extra"] }),
    );
    assert_eq!(enable_resp["status"], json!("no_workspace"));

    let empty_syms = send_req(
        &cli_conn,
        3,
        "workspace/symbol",
        json!({ "query": "later" }),
    );
    assert_eq!(empty_syms, json!([]));

    // 3. `didChangeConfiguration` while `roots` is empty must STILL update `SessionDefaults`
    //    so a workspace folder added later inherits `--target` & `--all-features`!
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "workspace/didChangeConfiguration".to_owned(),
            json!({
                "settings": {
                    "rsym": {
                        "cargo": {
                            "target": "x86_64-unknown-linux-gnu",
                            "allFeatures": true
                        }
                    }
                }
            }),
        )))
        .unwrap();
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "workspace/didChangeWorkspaceFolders".to_owned(),
            json!({
                "event": {
                    "added": [{ "uri": later_uri, "name": "later_ws" }],
                    "removed": []
                }
            }),
        )))
        .unwrap();
    wait_index_done(&cli_conn);

    let syms = send_req(
        &cli_conn,
        4,
        "workspace/symbol",
        json!({ "query": "later_extra" }),
    );
    assert!(
        syms.as_array()
            .is_some_and(|a| a.iter().any(|s| s["name"] == json!("later_extra"))),
        "added root after empty workspaceFolders must inherit allFeatures from didChangeConfiguration: {syms:?}"
    );
    let lenses = send_req(
        &cli_conn,
        5,
        "textDocument/codeLens",
        json!({ "textDocument": { "uri": later_lib_uri } }),
    );
    let resolved = send_req(&cli_conn, 6, "codeLens/resolve", lenses[0].clone());
    let args: Vec<&str> = resolved
        .pointer("/command/arguments/0/args/cargoArgs")
        .unwrap()
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert!(
        args.contains(&"--all-features")
            && args
                .windows(2)
                .any(|w| w == ["--target", "x86_64-unknown-linux-gnu"]),
        "runnable on dynamically added root must inherit target & allFeatures: {args:?}"
    );

    let _ = send_req(&cli_conn, 99, "shutdown", Value::Null);
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "exit".to_owned(),
            Value::Null,
        )))
        .unwrap();
    srv.join().unwrap();
}

#[cfg(unix)]
#[test]
fn symlinked_nested_workspace_root_removal_preserves_unsaved_nonexistent_doc_e2e() {
    use std::os::unix::fs::symlink;

    let tmp = TempDir::new("symlink-nested-unsaved-doc");
    let real_parent = tmp.0.join("real_parent");
    let real_child = real_parent.join("sub");
    fs::create_dir_all(real_parent.join("src")).unwrap();
    fs::create_dir_all(real_child.join("src")).unwrap();
    fs::write(
        real_parent.join("Cargo.toml"),
        "[package]\nname = \"sym_parent\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    fs::write(real_parent.join("src/lib.rs"), "pub fn parent_fn() {}\n").unwrap();
    fs::write(
        real_child.join("Cargo.toml"),
        "[package]\nname = \"sym_child\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    fs::write(real_child.join("src/lib.rs"), "pub fn child_fn() {}\n").unwrap();

    // Access the workspace through a symlinked alias directory (mirroring macOS `/tmp` -> `/private/tmp`).
    let link_parent = tmp.0.join("link_parent");
    symlink(&real_parent, &link_parent).unwrap();
    let link_child = link_parent.join("sub");
    let unsaved_via_link = link_child.join("src/unsaved_new.rs");
    assert!(
        !unsaved_via_link.exists(),
        "unsaved buffer must not exist on disk"
    );

    let parent_uri = Url::from_file_path(&link_parent).unwrap().to_string();
    let child_uri = Url::from_file_path(&link_child).unwrap().to_string();
    let unsaved_uri = Url::from_file_path(&unsaved_via_link).unwrap().to_string();

    let (srv_conn, cli_conn) = Connection::memory();
    let cfg = LspConfig {
        manifest_path: None,
        world_path: None,
        shards_dir: Some(tmp.0.join("shards")),
        include_std: false,
        diagnostics: false,
        syntax_diagnostics: false,
        threads: 2,
        isolate_indexer: false,
        ..LspConfig::default()
    };
    let srv = std::thread::spawn(move || {
        run_with_connection(&srv_conn, cfg).expect("symlink nested unsaved doc lsp server");
    });

    let _ = send_req(
        &cli_conn,
        1,
        "initialize",
        json!({
            "processId": null,
            "rootUri": parent_uri,
            "workspaceFolders": [
                { "uri": parent_uri, "name": "parent" },
                { "uri": child_uri, "name": "child" }
            ],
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

    // Open an unsaved non-existent file through the symlinked alias path (activates child lazily).
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didOpen".to_owned(),
            json!({
                "textDocument": {
                    "uri": unsaved_uri,
                    "languageId": "rust",
                    "version": 1,
                    "text": "pub fn before() {}\n"
                }
            }),
        )))
        .unwrap();
    wait_index_done(&cli_conn);

    let syms_before = send_req(
        &cli_conn,
        2,
        "textDocument/documentSymbol",
        json!({ "textDocument": { "uri": unsaved_uri } }),
    );
    assert!(
        syms_before
            .as_array()
            .is_some_and(|a| a.iter().any(|s| s["name"] == json!("before"))),
        "expected `before` before child root removal: {syms_before:?}"
    );

    // Remove nested child root; buffer MUST migrate cleanly to surviving parent root despite symlink alias.
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "workspace/didChangeWorkspaceFolders".to_owned(),
            json!({
                "event": {
                    "added": [],
                    "removed": [{ "uri": child_uri, "name": "child" }]
                }
            }),
        )))
        .unwrap();

    let syms_after_remove = send_req(
        &cli_conn,
        3,
        "textDocument/documentSymbol",
        json!({ "textDocument": { "uri": unsaved_uri } }),
    );
    assert!(
        syms_after_remove
            .as_array()
            .is_some_and(|a| a.iter().any(|s| s["name"] == json!("before"))),
        "unsaved buffer through symlink alias must survive nested root removal: {syms_after_remove:?}"
    );

    // Apply incremental edit inserting `after()` on line 1; BOTH `before` and `after` must be present.
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "textDocument/didChange".to_owned(),
            json!({
                "textDocument": { "uri": unsaved_uri, "version": 2 },
                "contentChanges": [{
                    "range": {
                        "start": { "line": 1, "character": 0 },
                        "end": { "line": 1, "character": 0 }
                    },
                    "text": "pub fn after() {}\n"
                }]
            }),
        )))
        .unwrap();

    let syms_after_edit = send_req(
        &cli_conn,
        4,
        "textDocument/documentSymbol",
        json!({ "textDocument": { "uri": unsaved_uri } }),
    );
    let names: Vec<&str> = syms_after_edit
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|s| s["name"].as_str())
        .collect();
    assert!(
        names.contains(&"before") && names.contains(&"after"),
        "incremental edit after symlinked root removal must preserve both `before` and `after`, got: {names:?}"
    );

    let _ = send_req(&cli_conn, 99, "shutdown", Value::Null);
    cli_conn
        .sender
        .send(Message::Notification(Notification::new(
            "exit".to_owned(),
            Value::Null,
        )))
        .unwrap();
    srv.join().unwrap();
}
