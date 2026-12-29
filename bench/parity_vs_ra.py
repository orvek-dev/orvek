#!/usr/bin/env python3
"""
3-Way Differential Parity & Resource Benchmark:
  `rsym-lsp` vs `rust-analyzer` (reference oracle) vs `rust-glancer` (optional)

Runs ALL servers on the EXACT same workspaces and EXACT same LSP requests covering
every LSP capability in rsym's supported subset:
  - textDocument/definition
  - textDocument/declaration
  - textDocument/typeDefinition
  - textDocument/implementation
  - textDocument/hover
  - textDocument/references
  - textDocument/documentSymbol
  - textDocument/documentHighlight
  - workspace/symbol
  - textDocument/inlayHint
  - textDocument/prepareCallHierarchy + incomingCalls + outgoingCalls
  - Unsaved live edits (didOpen -> didChange -> query -> didClose)
  - textDocument/publishDiagnostics (on deliberate type error)

Corpora:
  1. Synthetic Rust 2024 multi-crate parity suite (generics, traits, blanket impls,
     Deref/AutoDeref, Arc, GAT, RPITIT, AFIT, macro_rules!, #[derive], pub use/glob,
     destructuring, closures, `?`, same-name method disambiguation, unsaved edit).
  2. Real workspace `rsym` itself (129-130 crates + integration tests / 1.27M LOC) +
     direct side-by-side startup time, query latency, and memory comparison!
  3. Live `publishDiagnostics` parity on a deliberate type-error crate.

Usage:
  python3 bench/parity_vs_ra.py --label macos_arm64
  python3 bench/parity_vs_ra.py --label ubuntu_kvm --glancer-bin ~/rsym-bench-tools/rust-glancer
"""

import argparse
import json
import os
import platform
import re
import select
import shutil
import subprocess
import sys
import time
import urllib.parse
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = str(Path(__file__).resolve().parent.parent)
RSYM_BIN = os.path.join(REPO_ROOT, "target", "release", "rsym")
LSP_BIN = os.path.join(REPO_ROOT, "target", "release", "rsym-lsp")
RESULTS_DIR = os.path.join(REPO_ROOT, "bench", "results")

sys.path.insert(0, os.path.dirname(__file__))
from run_bench import find_utf16_pos, measure_pid_memory, percentile  # noqa: E402


def file_uri(path: str) -> str:
    return "file://" + urllib.parse.quote(os.path.abspath(path))


def uri_to_realpath(uri: str) -> str:
    parsed = urllib.parse.urlparse(uri)
    path = urllib.parse.unquote(parsed.path)
    return os.path.realpath(path)


def find_ra_binary(explicit: str | None = None) -> str:
    env_bin = os.environ.get("RSYM_RA_BIN")
    for cand in (explicit, env_bin):
        if cand and os.path.isfile(cand):
            return cand
    for cmd in [
        ["rustup", "which", "rust-analyzer"],
        ["rustup", "+1.100.1", "which", "rust-analyzer"],
    ]:
        try:
            p = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
            if p and os.path.isfile(p):
                ver = subprocess.check_output([p, "--version"], text=True, stderr=subprocess.DEVNULL).strip()
                if "rust-analyzer" in ver:
                    return p
        except Exception:
            continue
    which_ra = shutil.which("rust-analyzer")
    if which_ra and os.path.isfile(which_ra):
        try:
            ver = subprocess.check_output([which_ra, "--version"], text=True, stderr=subprocess.DEVNULL).strip()
            if "rust-analyzer" in ver:
                return which_ra
        except Exception:
            pass
    sys.exit("Could not locate a working rust-analyzer binary (set RSYM_RA_BIN or install via rustup)")


def find_glancer_binary(explicit: str | None = None) -> str | None:
    candidates = []
    if explicit:
        candidates.append(explicit)
    env_bin = os.environ.get("RSYM_BENCH_GLANCER_BIN")
    if env_bin:
        candidates.append(env_bin)
    candidates.append(os.path.expanduser("~/rsym-bench-tools/rust-glancer"))
    w = shutil.which("rust-glancer")
    if w:
        candidates.append(w)
    for p in candidates:
        if p and os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return None


class GenericLspClient:
    """Unbuffered JSON-RPC / LSP 3.17 client compatible with rsym-lsp, rust-analyzer, and rust-glancer."""

    def __init__(self, cmd: list[str], cwd: str | None = None, env: dict | None = None):
        self.cmd = cmd
        self.proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        self.req_id = 0
        self.notifications: list[dict] = []
        self._buf = bytearray()
        self.quiescent = False
        self.glancer_ready = False
        self.diagnostics: dict[str, list[dict]] = {}
        self.capabilities: dict = {}

    def send(self, obj: dict):
        body = json.dumps(obj).encode("utf-8")
        self.proc.stdin.write(f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body)
        self.proc.stdin.flush()

    def _fill(self, deadline: float):
        fd = self.proc.stdout.fileno()
        rem = max(0.05, deadline - time.time())
        r, _, _ = select.select([fd], [], [], rem)
        if not r:
            raise TimeoutError(f"LSP recv timed out ({self.cmd[0]})")
        chunk = os.read(fd, 65536)
        if not chunk:
            err = self.proc.stderr.read().decode("utf-8", errors="replace")
            raise EOFError(f"LSP stdout closed ({self.cmd[0]}): {err[:400]!r}")
        self._buf.extend(chunk)

    def recv(self, timeout: float = 60.0) -> dict:
        deadline = time.time() + timeout
        while True:
            sep = self._buf.find(b"\r\n\r\n")
            if sep >= 0:
                break
            self._fill(deadline)
        hdr_raw = bytes(self._buf[:sep]).decode("ascii")
        del self._buf[: sep + 4]
        headers = {}
        for line in hdr_raw.split("\r\n"):
            if ":" in line:
                k, v = line.split(":", 1)
                headers[k.lower().strip()] = v.strip()
        need = int(headers["content-length"])
        while len(self._buf) < need:
            self._fill(deadline)
        body = bytes(self._buf[:need])
        del self._buf[:need]
        return json.loads(body.decode("utf-8"))

    def _handle_incoming(self, msg: dict):
        if "method" in msg and "id" in msg:
            self.send({"jsonrpc": "2.0", "id": msg["id"], "result": None})
            return
        method = msg.get("method")
        if method == "experimental/serverStatus":
            params = msg.get("params") or {}
            self.quiescent = bool(params.get("quiescent"))
        elif method == "rust-glancer/activeWorkspaceChanged":
            params = msg.get("params") or {}
            if params.get("state") == "ready":
                self.glancer_ready = True
            elif params.get("state") == "indexing":
                self.glancer_ready = False
        elif method == "textDocument/publishDiagnostics":
            params = msg.get("params") or {}
            uri = params.get("uri", "")
            if uri:
                self.diagnostics[uri_to_realpath(uri)] = params.get("diagnostics") or []
        self.notifications.append(msg)

    def request(self, method: str, params, timeout: float = 60.0) -> tuple[dict, float]:
        self.req_id += 1
        my_id = self.req_id
        t0 = time.perf_counter()
        self.send({"jsonrpc": "2.0", "id": my_id, "method": method, "params": params})
        while True:
            msg = self.recv(timeout=timeout)
            if msg.get("id") == my_id and "method" not in msg:
                return msg, (time.perf_counter() - t0) * 1000.0
            self._handle_incoming(msg)

    def notify(self, method: str, params):
        self.send({"jsonrpc": "2.0", "method": method, "params": params})

    def wait_rsym_ready(self, timeout: float = 60.0):
        for i, n in enumerate(self.notifications):
            if (
                n.get("method") == "$/progress"
                and n.get("params", {}).get("value", {}).get("kind") == "end"
            ):
                self.notifications.pop(i)
                return
        deadline = time.time() + timeout
        while time.time() < deadline:
            msg = self.recv(timeout=max(0.1, deadline - time.time()))
            self._handle_incoming(msg)
            if (
                msg.get("method") == "$/progress"
                and msg.get("params", {}).get("value", {}).get("kind") == "end"
            ):
                return
        raise TimeoutError("wait_rsym_ready timed out")

    def wait_ra_quiescent(self, timeout: float = 180.0):
        deadline = time.time() + timeout
        while not self.quiescent and time.time() < deadline:
            msg = self.recv(timeout=max(0.2, deadline - time.time()))
            self._handle_incoming(msg)
        if not self.quiescent:
            raise TimeoutError("wait_ra_quiescent timed out")
        settle_until = time.time() + 0.8
        while time.time() < settle_until:
            fd = self.proc.stdout.fileno()
            rem = max(0.05, settle_until - time.time())
            r, _, _ = select.select([fd], [], [], rem)
            if r:
                msg = self.recv(timeout=5.0)
                self._handle_incoming(msg)
                if not self.quiescent:
                    while not self.quiescent and time.time() < deadline:
                        msg = self.recv(timeout=max(0.2, deadline - time.time()))
                        self._handle_incoming(msg)
                    settle_until = time.time() + 0.8

    def wait_glancer_ready(self, timeout: float = 180.0):
        deadline = time.time() + timeout
        while not self.glancer_ready and time.time() < deadline:
            msg = self.recv(timeout=max(0.2, deadline - time.time()))
            self._handle_incoming(msg)
        if not self.glancer_ready:
            raise TimeoutError("wait_glancer_ready timed out")
        # Brief drain for any trailing notifications
        settle_until = time.time() + 0.3
        while time.time() < settle_until:
            fd = self.proc.stdout.fileno()
            r, _, _ = select.select([fd], [], [], max(0.05, settle_until - time.time()))
            if r:
                msg = self.recv(timeout=5.0)
                self._handle_incoming(msg)

    def wait_diagnostics(self, target_realpath: str, min_count: int = 1, timeout: float = 45.0) -> list[dict]:
        deadline = time.time() + timeout
        while time.time() < deadline:
            cur = self.diagnostics.get(target_realpath, [])
            if len(cur) >= min_count:
                return cur
            fd = self.proc.stdout.fileno()
            r, _, _ = select.select([fd], [], [], min(0.5, max(0.05, deadline - time.time())))
            if r:
                msg = self.recv(timeout=5.0)
                self._handle_incoming(msg)
        return self.diagnostics.get(target_realpath, [])

    def close(self):
        try:
            self.request("shutdown", None, timeout=5.0)
            self.notify("exit", None)
            self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


def normalize_locations(res) -> list[tuple[str, int]]:
    if not res:
        return []
    items = res if isinstance(res, list) else [res]
    out = set()
    for it in items:
        if not isinstance(it, dict):
            continue
        if "targetUri" in it:
            uri = it["targetUri"]
            rng = it.get("targetSelectionRange") or it.get("targetRange") or {}
        else:
            uri = it.get("uri")
            rng = it.get("range") or {}
        if uri:
            line = rng.get("start", {}).get("line", -1)
            out.add((uri_to_realpath(uri), line))
    return sorted(out)


_LOCAL_ABS_PATH_RE = re.compile(
    r"(?:file://)?/(?:Users|Volumes|home)/[^\s\"'`,;)\]}>]+|[A-Za-z]:\\Users\\[^\s\"'`,;)\]}>]+"
)


def _sanitize_parity_path(p: str, ws_root: str = REPO_ROOT) -> str:
    if p.startswith("file://"):
        return "file://" + _sanitize_parity_path(p[len("file://") :], ws_root)
    ws_real = os.path.realpath(ws_root)
    if p.startswith(ws_real + os.sep):
        return os.path.relpath(p, ws_real).replace(os.sep, "/")
    if p == ws_real:
        return "."
    if "/library/" in p:
        return "sysroot:" + p.split("/library/", 1)[1].replace(os.sep, "/")
    if "/.cargo/registry/src/" in p:
        parts = p.split("/.cargo/registry/src/", 1)[1].split(os.sep, 1)
        return "crates.io:" + (parts[1] if len(parts) > 1 else parts[0]).replace(os.sep, "/")
    if os.path.isabs(p) or p.startswith("/") or re.match(r"^[A-Za-z]:[\\/]", p):
        return os.path.basename(p.replace("\\", "/").rstrip("/")) or "<path>"
    return p


def sanitize_parity_payload(obj, ws_root: str = REPO_ROOT):
    if isinstance(obj, dict):
        return {k: sanitize_parity_payload(v, ws_root) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_parity_payload(x, ws_root) for x in obj]
    if isinstance(obj, str) and _LOCAL_ABS_PATH_RE.search(obj):
        return _LOCAL_ABS_PATH_RE.sub(lambda m: _sanitize_parity_path(m.group(0), ws_root), obj)
    return obj


def rel_loc(loc: tuple[str, int], ws_root: str) -> str:
    p, line = loc
    p = _sanitize_parity_path(p, ws_root)
    return f"{p}:{line + 1}"


def extract_hover_text(res) -> str:
    if not res:
        return ""
    c = res.get("contents")
    if isinstance(c, str):
        return c
    if isinstance(c, dict):
        return c.get("value", "")
    if isinstance(c, list):
        parts = []
        for x in c:
            if isinstance(x, str):
                parts.append(x)
            elif isinstance(x, dict):
                parts.append(x.get("value", ""))
        return "\n".join(parts)
    return ""


def flatten_doc_symbols(res) -> set[str]:
    names = set()
    if not isinstance(res, list):
        return names
    def walk(nodes):
        for n in nodes:
            if isinstance(n, dict):
                name = n.get("name", "")
                if name:
                    names.add(name)
                if "children" in n and isinstance(n["children"], list):
                    walk(n["children"])
    walk(res)
    return names


def extract_highlight_lines(res) -> set[int]:
    if not isinstance(res, list):
        return set()
    return {h["range"]["start"]["line"] for h in res if isinstance(h, dict) and "range" in h}


def extract_inlay_type_hints(res) -> dict[int, list[str]]:
    out: dict[int, list[str]] = defaultdict(list)
    if not isinstance(res, list):
        return out
    for h in res:
        if not isinstance(h, dict):
            continue
        if h.get("kind") != 1:
            continue
        line = h.get("position", {}).get("line", -1)
        lbl = h.get("label", "")
        if isinstance(lbl, list):
            lbl = "".join(p.get("value", "") for p in lbl if isinstance(p, dict))
        lbl = re.sub(r"\s+", " ", str(lbl)).strip()
        if lbl.startswith(":"):
            lbl = lbl[1:].strip()
        if lbl:
            out[line].append(lbl)
    return out


def normalize_type_str(s: str) -> str:
    s = re.sub(r"\s+", "", s)
    s = re.sub(r"'[a-zA-Z_][a-zA-Z0-9_]*", "'_", s)
    s = re.sub(r"\b(?:[a-z_][a-z0-9_]*::)+([A-Z][A-Za-z0-9_]*)", r"\1", s)
    return s


def create_synthetic_workspace(root: str) -> dict[str, str]:
    os.makedirs(os.path.join(root, "crate_core", "src"), exist_ok=True)
    os.makedirs(os.path.join(root, "crate_app", "src"), exist_ok=True)

    with open(os.path.join(root, "Cargo.toml"), "w") as f:
        f.write(
            '[workspace]\n'
            'members = ["crate_core", "crate_app"]\n'
            'resolver = "2"\n'
        )

    with open(os.path.join(root, "crate_core", "Cargo.toml"), "w") as f:
        f.write(
            '[package]\n'
            'name = "crate_core"\n'
            'version = "0.1.0"\n'
            'edition = "2024"\n'
        )

    with open(os.path.join(root, "crate_app", "Cargo.toml"), "w") as f:
        f.write(
            '[package]\n'
            'name = "crate_app"\n'
            'version = "0.1.0"\n'
            'edition = "2024"\n'
            '\n'
            '[dependencies]\n'
            'crate_core = { path = "../crate_core" }\n'
        )

    core_model = os.path.join(root, "crate_core", "src", "model.rs")
    with open(core_model, "w") as f:
        f.write(
            '''use std::fmt;
use std::ops::Deref;

/// Core domain record with documentation for Hover verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Widget {
    pub id: u64,
    pub label: String,
}

impl Widget {
    /// Construct a new widget.
    pub fn new(id: u64, label: &str) -> Self {
        Self { id, label: label.to_string() }
    }

    pub fn score(&self) -> u64 {
        self.id * 10
    }
}

/// A separate struct with the SAME method name `run` to test method-reference disambiguation.
pub struct AlphaRunner {
    pub tag: &'static str,
}

impl AlphaRunner {
    pub fn run(&self) -> u64 {
        1
    }
}

pub struct BetaRunner {
    pub tag: &'static str,
}

impl BetaRunner {
    pub fn run(&self) -> u64 {
        2
    }
}

/// Trait with GAT, RPITIT, and AFIT (modern Rust 2024 semantics).
pub trait Pipeline {
    type Output<'a> where Self: 'a;

    fn process<'a>(&'a self) -> Self::Output<'a>;
    fn summary(&self) -> impl fmt::Display;
    #[allow(async_fn_in_trait)]
    async fn fetch_async(&self) -> Result<Widget, CoreError>;
}

#[derive(Debug)]
pub struct CoreError {
    pub code: i32,
}

pub struct WidgetPipeline {
    pub widget: Widget,
}

impl Pipeline for WidgetPipeline {
    type Output<'a> = &'a Widget where Self: 'a;

    fn process<'a>(&'a self) -> Self::Output<'a> {
        &self.widget
    }

    fn summary(&self) -> impl fmt::Display {
        self.widget.label.clone()
    }

    async fn fetch_async(&self) -> Result<Widget, CoreError> {
        Ok(self.widget.clone())
    }
}

/// Blanket trait impl test.
pub trait Marker {}
pub trait MarkerExt {
    fn mark_id(&self) -> u32;
}

impl<T: Marker> MarkerExt for T {
    fn mark_id(&self) -> u32 {
        77
    }
}

impl Marker for Widget {}

/// Wrapper demonstrating Deref -> Widget.
pub struct WidgetBox {
    inner: Widget,
}

impl WidgetBox {
    pub fn wrap(inner: Widget) -> Self {
        Self { inner }
    }
}

impl Deref for WidgetBox {
    type Target = Widget;
    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}
'''
        )

    core_lib = os.path.join(root, "crate_core", "src", "lib.rs")
    with open(core_lib, "w") as f:
        f.write(
            '''pub mod model;

pub use model::{
    AlphaRunner, BetaRunner, CoreError, Marker, MarkerExt, Pipeline, Widget, WidgetBox,
    WidgetPipeline,
};

/// Declarative macro generating a struct and method.
#[macro_export]
macro_rules! define_metric {
    ($name:ident, $val:expr) => {
        pub struct $name {
            pub count: u64,
        }
        impl $name {
            pub fn baseline() -> u64 {
                $val
            }
            pub fn total(&self) -> u64 {
                self.count + Self::baseline()
            }
        }
    };
}

define_metric!(LatencyMetric, 42);

pub fn helper_leaf(w: &Widget) -> u64 {
    w.score()
}

pub fn helper_mid(w: &Widget) -> u64 {
    helper_leaf(w) + 1
}
'''
        )

    app_main = os.path.join(root, "crate_app", "src", "main.rs")
    with open(app_main, "w") as f:
        f.write(
            '''use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use crate_core::{
    AlphaRunner, BetaRunner, CoreError, LatencyMetric, MarkerExt, Pipeline, Widget, WidgetBox,
    WidgetPipeline, helper_mid,
};

fn build_widget(id: u64) -> Result<Widget, CoreError> {
    if id == 0 {
        return Err(CoreError { code: -1 });
    }
    Ok(Widget::new(id, "demo"))
}

fn compute_pipeline(id: u64) -> Result<u64, CoreError> {
    let w = build_widget(id)?;
    let cloned = w.clone();
    let boxed = WidgetBox::wrap(cloned);
    let arc_boxed = Arc::new(boxed);
    let deref_score = arc_boxed.score();

    let pipe = WidgetPipeline { widget: w };
    let out_ref = pipe.process();
    let mid_val = helper_mid(out_ref);
    let mark = out_ref.mark_id();

    let metric = LatencyMetric { count: 5 };
    let total = metric.total();

    let alpha = AlphaRunner { tag: "a" };
    let beta = BetaRunner { tag: "b" };
    let a_res = alpha.run();
    let b_res = beta.run();

    let scorer = |item: &Widget| item.score();
    let cl_res = scorer(out_ref);

    let Widget { id: extracted_id, label: _ } = Widget::new(9, "x");
    let mut map: HashMap<u64, PathBuf> = HashMap::new();
    map.insert(extracted_id, PathBuf::from("/tmp"));

    let shadow = 10u32;
    let shadow = Widget::new(shadow as u64, "shadowed");
    let shadow_score = shadow.score();

    Ok(deref_score + mid_val + (mark as u64) + total + a_res + b_res + cl_res + shadow_score)
}

fn main() {
    let res = compute_pipeline(7).unwrap();
    let alpha2 = AlphaRunner { tag: "a2" };
    let _ = alpha2.run();
    println!("{res}");
}
'''
        )

    return {
        "root": root,
        "core_lib": core_lib,
        "core_model": core_model,
        "app_main": app_main,
    }


def build_synthetic_probes(files: dict[str, str]) -> list[dict]:
    core_model = files["core_model"]
    core_lib = files["core_lib"]
    app_main = files["app_main"]

    model_src = open(core_model).read()
    lib_src = open(core_lib).read()
    main_src = open(app_main).read()

    p_widget_new = find_utf16_pos(main_src, "Widget::new(id", 0, delta_chars=8)
    p_widget_ty = find_utf16_pos(main_src, "Result<Widget, CoreError>", 0, delta_chars=7)
    p_pathbuf = find_utf16_pos(main_src, "PathBuf::from", 0)
    p_hashmap = find_utf16_pos(main_src, "HashMap::new", 0)
    p_try_w = find_utf16_pos(main_src, "let w = build_widget", 0, delta_chars=4)
    p_clone = find_utf16_pos(main_src, "w.clone()", 0, delta_chars=2)
    p_deref_score = find_utf16_pos(main_src, "arc_boxed.score()", 0, delta_chars=10)
    p_pipe_proc = find_utf16_pos(main_src, "pipe.process()", 0, delta_chars=5)
    p_out_ref = find_utf16_pos(main_src, "let out_ref = pipe.process()", 0, delta_chars=4)
    p_mark_id = find_utf16_pos(main_src, "out_ref.mark_id()", 0, delta_chars=8)
    p_macro_ty = find_utf16_pos(main_src, "LatencyMetric { count", 0)
    p_macro_meth = find_utf16_pos(main_src, "metric.total()", 0, delta_chars=7)
    p_alpha_run = find_utf16_pos(main_src, "alpha.run()", 0, delta_chars=6)
    p_beta_run = find_utf16_pos(main_src, "beta.run()", 0, delta_chars=5)
    p_closure_score = find_utf16_pos(main_src, "item.score()", 0, delta_chars=5)
    p_shadow_score = find_utf16_pos(main_src, "shadow.score()", 0, delta_chars=7)
    p_extracted_id = find_utf16_pos(main_src, "map.insert(extracted_id", 0, delta_chars=11)
    p_impl_proc = find_utf16_pos(model_src, "fn process<'a>(&'a self) -> Self::Output<'a> {", 0, delta_chars=3)
    p_pipeline_trait = find_utf16_pos(model_src, "pub trait Pipeline", 0, delta_chars=10)
    p_widget_def = find_utf16_pos(model_src, "pub struct Widget", 0, delta_chars=11)
    p_alpha_def_run = find_utf16_pos(model_src, "pub fn run(&self) -> u64 {\n        1", 0, delta_chars=7)
    p_helper_mid = find_utf16_pos(lib_src, "pub fn helper_mid", 0, delta_chars=7)
    p_comp_fn = find_utf16_pos(main_src, "fn compute_pipeline", 0, delta_chars=3)

    probes = [
        {"id": "def_cross_crate_fn", "category": "definition", "method": "textDocument/definition",
         "params": {"textDocument": {"uri": file_uri(app_main)}, "position": {"line": p_widget_new[0], "character": p_widget_new[1]}}},
        {"id": "def_cross_crate_type", "category": "definition", "method": "textDocument/definition",
         "params": {"textDocument": {"uri": file_uri(app_main)}, "position": {"line": p_widget_ty[0], "character": p_widget_ty[1]}}},
        {"id": "def_std_pathbuf", "category": "definition", "method": "textDocument/definition",
         "params": {"textDocument": {"uri": file_uri(app_main)}, "position": {"line": p_pathbuf[0], "character": p_pathbuf[1]}}},
        {"id": "def_std_hashmap", "category": "definition", "method": "textDocument/definition",
         "params": {"textDocument": {"uri": file_uri(app_main)}, "position": {"line": p_hashmap[0], "character": p_hashmap[1]}}},
        {"id": "def_arc_deref_chain_method", "category": "definition", "method": "textDocument/definition",
         "params": {"textDocument": {"uri": file_uri(app_main)}, "position": {"line": p_deref_score[0], "character": p_deref_score[1]}}},
        {"id": "def_trait_gat_method", "category": "definition", "method": "textDocument/definition",
         "params": {"textDocument": {"uri": file_uri(app_main)}, "position": {"line": p_pipe_proc[0], "character": p_pipe_proc[1]}}},
        {"id": "def_blanket_impl_method", "category": "definition", "method": "textDocument/definition",
         "params": {"textDocument": {"uri": file_uri(app_main)}, "position": {"line": p_mark_id[0], "character": p_mark_id[1]}}},
        {"id": "def_derive_clone_method", "category": "definition", "method": "textDocument/definition",
         "params": {"textDocument": {"uri": file_uri(app_main)}, "position": {"line": p_clone[0], "character": p_clone[1]}}},
        {"id": "def_macro_rules_struct", "category": "definition", "method": "textDocument/definition",
         "params": {"textDocument": {"uri": file_uri(app_main)}, "position": {"line": p_macro_ty[0], "character": p_macro_ty[1]}}},
        {"id": "def_macro_rules_method", "category": "definition", "method": "textDocument/definition",
         "params": {"textDocument": {"uri": file_uri(app_main)}, "position": {"line": p_macro_meth[0], "character": p_macro_meth[1]}}},
        {"id": "def_same_name_alpha_run", "category": "definition", "method": "textDocument/definition",
         "params": {"textDocument": {"uri": file_uri(app_main)}, "position": {"line": p_alpha_run[0], "character": p_alpha_run[1]}}},
        {"id": "def_same_name_beta_run", "category": "definition", "method": "textDocument/definition",
         "params": {"textDocument": {"uri": file_uri(app_main)}, "position": {"line": p_beta_run[0], "character": p_beta_run[1]}}},
        {"id": "def_closure_param_method", "category": "definition", "method": "textDocument/definition",
         "params": {"textDocument": {"uri": file_uri(app_main)}, "position": {"line": p_closure_score[0], "character": p_closure_score[1]}}},
        {"id": "def_shadowed_local_method", "category": "definition", "method": "textDocument/definition",
         "params": {"textDocument": {"uri": file_uri(app_main)}, "position": {"line": p_shadow_score[0], "character": p_shadow_score[1]}}},
        {"id": "def_destructured_local", "category": "definition", "method": "textDocument/definition",
         "params": {"textDocument": {"uri": file_uri(app_main)}, "position": {"line": p_extracted_id[0], "character": p_extracted_id[1]}}},
        {"id": "decl_impl_trait_method", "category": "declaration", "method": "textDocument/declaration",
         "params": {"textDocument": {"uri": file_uri(core_model)}, "position": {"line": p_impl_proc[0], "character": p_impl_proc[1]}}},
        {"id": "typedef_try_local_w", "category": "typeDefinition", "method": "textDocument/typeDefinition",
         "params": {"textDocument": {"uri": file_uri(app_main)}, "position": {"line": p_try_w[0], "character": p_try_w[1]}}},
        {"id": "typedef_gat_return_out_ref", "category": "typeDefinition", "method": "textDocument/typeDefinition",
         "params": {"textDocument": {"uri": file_uri(app_main)}, "position": {"line": p_out_ref[0], "character": p_out_ref[1]}}},
        {"id": "impl_trait_pipeline", "category": "implementation", "method": "textDocument/implementation",
         "params": {"textDocument": {"uri": file_uri(core_model)}, "position": {"line": p_pipeline_trait[0], "character": p_pipeline_trait[1]}}},
        {"id": "impl_struct_widget", "category": "implementation", "method": "textDocument/implementation",
         "params": {"textDocument": {"uri": file_uri(core_model)}, "position": {"line": p_widget_def[0], "character": p_widget_def[1]}}},
        {"id": "hover_widget_struct_doc", "category": "hover", "method": "textDocument/hover",
         "params": {"textDocument": {"uri": file_uri(app_main)}, "position": {"line": p_widget_ty[0], "character": p_widget_ty[1]}},
         "expect_tokens": ["Widget", "Core domain record"]},
        {"id": "hover_try_local_w", "category": "hover", "method": "textDocument/hover",
         "params": {"textDocument": {"uri": file_uri(app_main)}, "position": {"line": p_try_w[0], "character": p_try_w[1]}},
         "expect_tokens": ["Widget"]},
        {"id": "hover_gat_local_out_ref", "category": "hover", "method": "textDocument/hover",
         "params": {"textDocument": {"uri": file_uri(app_main)}, "position": {"line": p_out_ref[0], "character": p_out_ref[1]}},
         "expect_tokens": ["Widget"]},
        {"id": "hover_std_pathbuf_doc", "category": "hover", "method": "textDocument/hover",
         "params": {"textDocument": {"uri": file_uri(app_main)}, "position": {"line": p_pathbuf[0], "character": p_pathbuf[1]}},
         "expect_tokens": ["PathBuf"]},
        {"id": "refs_alpha_run_disambig", "category": "references", "method": "textDocument/references",
         "params": {"textDocument": {"uri": file_uri(core_model)}, "position": {"line": p_alpha_def_run[0], "character": p_alpha_def_run[1]},
                    "context": {"includeDeclaration": False}}},
        {"id": "refs_helper_mid", "category": "references", "method": "textDocument/references",
         "params": {"textDocument": {"uri": file_uri(core_lib)}, "position": {"line": p_helper_mid[0], "character": p_helper_mid[1]},
                    "context": {"includeDeclaration": False}}},
        {"id": "docsym_core_model", "category": "documentSymbol", "method": "textDocument/documentSymbol",
         "params": {"textDocument": {"uri": file_uri(core_model)}}},
        {"id": "highlight_local_out_ref", "category": "documentHighlight", "method": "textDocument/documentHighlight",
         "params": {"textDocument": {"uri": file_uri(app_main)}, "position": {"line": p_out_ref[0], "character": p_out_ref[1]}}},
        {"id": "ws_sym_widget_pipeline", "category": "workspace/symbol", "method": "workspace/symbol",
         "params": {"query": "WidgetPipeline"}, "expect_name": "WidgetPipeline"},
        {"id": "inlay_compute_pipeline", "category": "inlayHint", "method": "textDocument/inlayHint",
         "params": {"textDocument": {"uri": file_uri(app_main)},
                    "range": {"start": {"line": p_comp_fn[0], "character": 0}, "end": {"line": p_comp_fn[0] + 35, "character": 0}}}},
        {"id": "call_hierarchy_helper_mid", "category": "callHierarchy", "action": "callHierarchy",
         "params": {"textDocument": {"uri": file_uri(core_lib)}, "position": {"line": p_helper_mid[0], "character": p_helper_mid[1]}}},
        {"action": "didOpen", "file": app_main},
        {"action": "didChange", "file": app_main, "version": 2,
         "changes": [{"text": main_src + "\nfn live_added_helper() -> u64 { 99 }\nfn live_caller() -> u64 { live_added_helper() }\n"}]},
        {"id": "unsaved_def_live_added_fn", "category": "definition", "method": "textDocument/definition",
         "params": {"textDocument": {"uri": file_uri(app_main)},
                    "position": find_utf16_pos(
                        main_src + "\nfn live_added_helper() -> u64 { 99 }\nfn live_caller() -> u64 { live_added_helper() }\n",
                        "live_added_helper()", 1)}},
        {"action": "didClose", "file": app_main},
    ]
    for p in probes:
        if "params" in p and isinstance(p["params"].get("position"), tuple):
            ln, ch = p["params"]["position"]
            p["params"]["position"] = {"line": ln, "character": ch}
    return probes


def build_rsym_real_probes() -> list[dict]:
    cli_main = os.path.join(REPO_ROOT, "crates/rsym/src/main.rs")
    store_world = os.path.join(REPO_ROOT, "crates/rsym-store/src/world.rs")
    resolve_eng = os.path.join(REPO_ROOT, "crates/rsym-resolve/src/engine/mod.rs")
    lsp_srv = os.path.join(REPO_ROOT, "crates/rsym-lsp/src/server/lifecycle.rs")

    for req_file in (cli_main, store_world, resolve_eng, lsp_srv):
        if not os.path.isfile(req_file):
            raise FileNotFoundError(f"Parity probe file missing: {req_file}")

    cli_src = open(cli_main, encoding="utf-8").read()
    world_src = open(store_world, encoding="utf-8").read()
    eng_src = open(resolve_eng, encoding="utf-8").read()
    srv_src = open(lsp_srv, encoding="utf-8").read()

    l_open, c_open = find_utf16_pos(cli_src, "NavEngine::open", 0, delta_chars=11)
    l_path, c_path = find_utf16_pos(cli_src, "PathBuf", 0)
    l_mmap_crate, c_mmap_crate = find_utf16_pos(world_src, "memmap2::Mmap", 0)
    l_mmap_ty, c_mmap_ty = find_utf16_pos(world_src, "memmap2::Mmap", 0, delta_chars=9)
    l_self, c_self = find_utf16_pos(world_src, "self.header", 0)
    l_mw, c_mw = find_utf16_pos(world_src, "pub struct MmapWorld", 0, delta_chars=11)
    l_field, c_field = find_utf16_pos(world_src, "self.header", 0, delta_chars=5)
    l_deref, c_deref = find_utf16_pos(world_src, "self.world.shard_path_for", 0, delta_chars=11)
    l_try, c_try = find_utf16_pos(cli_src, "engine.goto_def", 0, delta_chars=7)
    l_eng_open, c_eng_open = find_utf16_pos(eng_src, "pub fn open(world_path", 0, delta_chars=7)
    l_cli_main, _ = find_utf16_pos(cli_src, "fn main()", 0)
    l_srv_not, _ = find_utf16_pos(srv_src, "fn handle_notification", 0)

    return [
        {"id": "rsym_def_navengine_open", "category": "definition", "method": "textDocument/definition",
         "params": {"textDocument": {"uri": file_uri(cli_main)}, "position": {"line": l_open, "character": c_open}}},
        {"id": "rsym_def_std_pathbuf", "category": "definition", "method": "textDocument/definition",
         "params": {"textDocument": {"uri": file_uri(cli_main)}, "position": {"line": l_path, "character": c_path}}},
        {"id": "rsym_hover_std_pathbuf", "category": "hover", "method": "textDocument/hover",
         "params": {"textDocument": {"uri": file_uri(cli_main)}, "position": {"line": l_path, "character": c_path}},
         "expect_tokens": ["PathBuf"]},
        {"id": "rsym_def_memmap2_crate", "category": "definition", "method": "textDocument/definition",
         "params": {"textDocument": {"uri": file_uri(store_world)}, "position": {"line": l_mmap_crate, "character": c_mmap_crate}}},
        {"id": "rsym_def_memmap2_mmap", "category": "definition", "method": "textDocument/definition",
         "params": {"textDocument": {"uri": file_uri(store_world)}, "position": {"line": l_mmap_ty, "character": c_mmap_ty}}},
        {"id": "rsym_def_expr_self", "category": "definition", "method": "textDocument/definition",
         "params": {"textDocument": {"uri": file_uri(store_world)}, "position": {"line": l_self, "character": c_self}}},
        {"id": "rsym_typedef_expr_self", "category": "typeDefinition", "method": "textDocument/typeDefinition",
         "params": {"textDocument": {"uri": file_uri(store_world)}, "position": {"line": l_self, "character": c_self}}},
        {"id": "rsym_def_self_header_field", "category": "definition", "method": "textDocument/definition",
         "params": {"textDocument": {"uri": file_uri(store_world)}, "position": {"line": l_field, "character": c_field}}},
        {"id": "rsym_def_arc_deref_method", "category": "definition", "method": "textDocument/definition",
         "params": {"textDocument": {"uri": file_uri(store_world)}, "position": {"line": l_deref, "character": c_deref}}},
        {"id": "rsym_def_try_local_method", "category": "definition", "method": "textDocument/definition",
         "params": {"textDocument": {"uri": file_uri(cli_main)}, "position": {"line": l_try, "character": c_try}}},
        {"id": "rsym_typedef_engine_local", "category": "typeDefinition", "method": "textDocument/typeDefinition",
         "params": {"textDocument": {"uri": file_uri(cli_main)}, "position": {"line": l_try, "character": c_try - 7}}},
        {"id": "rsym_impl_mmapworld", "category": "implementation", "method": "textDocument/implementation",
         "params": {"textDocument": {"uri": file_uri(store_world)}, "position": {"line": l_mw, "character": c_mw}}},
        {"id": "rsym_refs_navengine_open", "category": "references", "method": "textDocument/references",
         "params": {"textDocument": {"uri": file_uri(resolve_eng)}, "position": {"line": l_eng_open, "character": c_eng_open},
                    "context": {"includeDeclaration": False}}},
        {"id": "rsym_docsym_world_rs", "category": "documentSymbol", "method": "textDocument/documentSymbol",
         "params": {"textDocument": {"uri": file_uri(store_world)}}},
        {"id": "rsym_highlight_self_header", "category": "documentHighlight", "method": "textDocument/documentHighlight",
         "params": {"textDocument": {"uri": file_uri(store_world)}, "position": {"line": l_field, "character": c_field}}},
        {"id": "rsym_ws_sym_mmapworld", "category": "workspace/symbol", "method": "workspace/symbol",
         "params": {"query": "MmapWorld"}, "expect_name": "MmapWorld"},
        {"id": "rsym_inlay_cli_main", "category": "inlayHint", "method": "textDocument/inlayHint",
         "params": {"textDocument": {"uri": file_uri(cli_main)},
                    "range": {"start": {"line": l_cli_main, "character": 0}, "end": {"line": l_cli_main + 80, "character": 0}}}},
        {"id": "rsym_inlay_lsp_server", "category": "inlayHint", "method": "textDocument/inlayHint",
         "params": {"textDocument": {"uri": file_uri(lsp_srv)},
                    "range": {"start": {"line": l_srv_not, "character": 0}, "end": {"line": l_srv_not + 80, "character": 0}}}},
        {"id": "rsym_call_hierarchy_open", "category": "callHierarchy", "action": "callHierarchy",
         "params": {"textDocument": {"uri": file_uri(resolve_eng)}, "position": {"line": l_eng_open, "character": c_eng_open}}},
    ]


def server_supports(caps: dict, method: str) -> bool:
    cap_map = {
        "textDocument/definition": "definitionProvider",
        "textDocument/declaration": "declarationProvider",
        "textDocument/typeDefinition": "typeDefinitionProvider",
        "textDocument/implementation": "implementationProvider",
        "textDocument/hover": "hoverProvider",
        "textDocument/references": "referencesProvider",
        "textDocument/documentSymbol": "documentSymbolProvider",
        "textDocument/documentHighlight": "documentHighlightProvider",
        "workspace/symbol": "workspaceSymbolProvider",
        "textDocument/inlayHint": "inlayHintProvider",
        "textDocument/prepareCallHierarchy": "callHierarchyProvider",
    }
    key = cap_map.get(method)
    if not key:
        return True
    val = caps.get(key)
    return bool(val)


def run_probes_on_server(
    client: GenericLspClient,
    probes: list[dict],
    preopen_files: list[str] | None = None,
    already_opened: set[str] | None = None,
) -> tuple[dict[str, dict], list[float], dict[str, list[float]]]:
    results = {}
    all_lats = []
    by_method = defaultdict(list)
    opened: set[str] = set(already_opened or set())

    for f in (preopen_files or []):
        rf = os.path.realpath(f)
        if rf not in opened and os.path.isfile(f):
            client.notify(
                "textDocument/didOpen",
                {"textDocument": {"uri": file_uri(f), "languageId": "rust", "version": 1, "text": open(f, encoding="utf-8").read()}},
            )
            opened.add(rf)

    for p in probes:
        action = p.get("action", "request")
        if action == "didOpen":
            rf = os.path.realpath(p["file"])
            if rf not in opened:
                txt = open(p["file"], "r", encoding="utf-8").read()
                client.notify(
                    "textDocument/didOpen",
                    {"textDocument": {"uri": file_uri(p["file"]), "languageId": "rust", "version": 1, "text": txt}},
                )
                opened.add(rf)
            continue
        if action == "didChange":
            client.notify(
                "textDocument/didChange",
                {"textDocument": {"uri": file_uri(p["file"]), "version": p["version"]}, "contentChanges": p["changes"]},
            )
            time.sleep(0.08)
            continue
        if action == "didClose":
            rf = os.path.realpath(p["file"])
            client.notify("textDocument/didClose", {"textDocument": {"uri": file_uri(p["file"])}})
            opened.discard(rf)
            continue
        if action == "callHierarchy":
            if not server_supports(client.capabilities, "textDocument/prepareCallHierarchy"):
                results[p["id"]] = {"ms": 0.0, "unsupported": True}
                continue
            prep_msg, prep_ms = client.request("textDocument/prepareCallHierarchy", p["params"])
            if prep_msg.get("error"):
                results[p["id"]] = {"ms": round(prep_ms, 3), "unsupported": True, "error": prep_msg["error"]}
                continue
            items = prep_msg.get("result") or []
            all_lats.append(prep_ms)
            by_method["textDocument/prepareCallHierarchy"].append(prep_ms)
            inc, outc = [], []
            in_ms, out_ms = 0.0, 0.0
            if items:
                item = items[0]
                in_msg, in_ms = client.request("callHierarchy/incomingCalls", {"item": item})
                inc = in_msg.get("result") or []
                all_lats.append(in_ms)
                by_method["callHierarchy/incomingCalls"].append(in_ms)
                out_msg, out_ms = client.request("callHierarchy/outgoingCalls", {"item": item})
                outc = out_msg.get("result") or []
                all_lats.append(out_ms)
                by_method["callHierarchy/outgoingCalls"].append(out_ms)
            results[p["id"]] = {"ms": round(prep_ms + in_ms + out_ms, 3), "prepare": items, "incoming": inc, "outgoing": outc}
            continue

        method = p["method"]
        if not server_supports(client.capabilities, method):
            results[p["id"]] = {"ms": 0.0, "unsupported": True}
            continue
        msg, ms = client.request(method, p["params"])
        if msg.get("error") and msg["error"].get("code") == -32601:
            results[p["id"]] = {"ms": round(ms, 3), "unsupported": True, "error": msg["error"]}
            continue
        all_lats.append(ms)
        by_method[method].append(ms)
        results[p["id"]] = {"ms": round(ms, 3), "result": msg.get("result"), "error": msg.get("error")}

    return results, all_lats, by_method


def compare_probe(probe: dict, cand_entry: dict, ra_entry: dict, ws_root: str) -> dict:
    cat = probe["category"]
    pid = probe["id"]
    cand_ms = cand_entry["ms"]
    ra_ms = ra_entry["ms"]

    if cand_entry.get("unsupported"):
        return {"id": pid, "category": cat, "status": "UNSUPPORTED", "cand_ms": cand_ms, "ra_ms": ra_ms, "note": "capability not implemented"}

    if cat in ("definition", "declaration", "typeDefinition"):
        l_locs = normalize_locations(cand_entry.get("result"))
        r_locs = normalize_locations(ra_entry.get("result"))
        l_set, r_set = set(l_locs), set(r_locs)
        if l_set == r_set and l_set:
            status = "EXACT_MATCH"
            note = f"both -> {[rel_loc(x, ws_root) for x in l_locs]}"
        elif l_set & r_set:
            status = "MATCH_OVERLAP"
            note = f"cand={[rel_loc(x, ws_root) for x in l_locs]} vs ra={[rel_loc(x, ws_root) for x in r_locs]}"
        elif l_locs and r_locs and l_locs[0][0] == r_locs[0][0] and abs(l_locs[0][1] - r_locs[0][1]) <= 2:
            status = "LINE_DELTA"
            note = f"same file ±{abs(l_locs[0][1] - r_locs[0][1])}L: cand={rel_loc(l_locs[0], ws_root)} vs ra={rel_loc(r_locs[0], ws_root)}"
        elif l_locs and r_locs and l_locs[0][0] == r_locs[0][0]:
            status = "SAME_FILE_DIFF_LINE"
            note = f"cand={[rel_loc(x, ws_root) for x in l_locs]} vs ra={[rel_loc(x, ws_root) for x in r_locs]}"
        else:
            status = "MISMATCH"
            note = f"cand={[rel_loc(x, ws_root) for x in l_locs]} vs ra={[rel_loc(x, ws_root) for x in r_locs]}"
        return {"id": pid, "category": cat, "status": status, "cand_ms": cand_ms, "ra_ms": ra_ms, "note": note}

    if cat in ("implementation", "references"):
        l_set = set(normalize_locations(cand_entry.get("result")))
        r_set = set(normalize_locations(ra_entry.get("result")))
        if l_set == r_set:
            status = "EXACT_MATCH"
            note = f"exact set ({len(l_set)} hits)"
        else:
            common = l_set & r_set
            only_l = sorted(l_set - r_set)
            only_r = sorted(r_set - l_set)
            recall = (len(common) / len(r_set)) if r_set else (1.0 if not l_set else 0.0)
            prec = (len(common) / len(l_set)) if l_set else (1.0 if not r_set else 0.0)
            status = "PARTIAL" if common else "MISMATCH"
            note = (
                f"cand={len(l_set)} ra={len(r_set)} common={len(common)} "
                f"(P={prec:.2f} R={recall:.2f}) "
                f"only_cand={[rel_loc(x, ws_root) for x in only_l[:4]]} "
                f"only_ra={[rel_loc(x, ws_root) for x in only_r[:4]]}"
            )
        return {"id": pid, "category": cat, "status": status, "cand_ms": cand_ms, "ra_ms": ra_ms, "note": note}

    if cat == "hover":
        lt = extract_hover_text(cand_entry.get("result"))
        rt = extract_hover_text(ra_entry.get("result"))
        toks = probe.get("expect_tokens", [])
        l_ok = bool(lt) and all(t in lt for t in toks)
        r_ok = bool(rt) and all(t in rt for t in toks)
        if l_ok and r_ok:
            status = "EXACT_MATCH"
        elif bool(lt) and bool(rt):
            status = "PARTIAL"
        else:
            status = "MISMATCH"
        lt_clean = re.sub(r"\s+", " ", lt)[:72]
        rt_clean = re.sub(r"\s+", " ", rt)[:72]
        note = f"cand={lt_clean!r} | ra={rt_clean!r}"
        return {"id": pid, "category": cat, "status": status, "cand_ms": cand_ms, "ra_ms": ra_ms, "note": note}

    if cat == "documentSymbol":
        ls = flatten_doc_symbols(cand_entry.get("result"))
        rs = flatten_doc_symbols(ra_entry.get("result"))
        l_ident = {x for x in ls if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", x)}
        r_ident = {x for x in rs if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", x)}
        if l_ident == r_ident and l_ident:
            status = "EXACT_MATCH"
            note = f"all {len(l_ident)} named symbols match 1:1 (total nodes cand={len(ls)} ra={len(rs)})"
        elif r_ident and len(l_ident & r_ident) / len(r_ident) >= 0.85:
            status = "PARTIAL"
            note = f"named overlap {len(l_ident & r_ident)}/{len(r_ident)} only_cand={sorted(l_ident - r_ident)[:5]} only_ra={sorted(r_ident - l_ident)[:5]}"
        else:
            status = "MISMATCH"
            note = f"cand={len(l_ident)} ra={len(r_ident)} only_ra={sorted(r_ident - l_ident)[:6]}"
        return {"id": pid, "category": cat, "status": status, "cand_ms": cand_ms, "ra_ms": ra_ms, "note": note}

    if cat == "documentHighlight":
        ll = extract_highlight_lines(cand_entry.get("result"))
        rl = extract_highlight_lines(ra_entry.get("result"))
        if ll == rl and ll:
            status = "EXACT_MATCH"
            note = f"exact lines ({len(ll)} lines)"
        elif ll & rl:
            status = "PARTIAL"
            note = f"cand={len(ll)}L ra={len(rl)}L only_cand={[x+1 for x in sorted(ll-rl)[:5]]} only_ra={[x+1 for x in sorted(rl-ll)[:5]]}"
        else:
            status = "MISMATCH"
            note = f"cand={[x + 1 for x in sorted(ll)]} vs ra={[x + 1 for x in sorted(rl)]}"
        return {"id": pid, "category": cat, "status": status, "cand_ms": cand_ms, "ra_ms": ra_ms, "note": note}

    if cat == "workspace/symbol":
        target = probe["expect_name"]
        l_names = {x.get("name") for x in (cand_entry.get("result") or [])}
        r_names = {x.get("name") for x in (ra_entry.get("result") or [])}
        if target in l_names and target in r_names:
            status = "EXACT_MATCH"
            note = f"both found `{target}` (hits cand={len(l_names)} ra={len(r_names)})"
        else:
            status = "MISMATCH"
            note = f"cand_found={target in l_names} ra_found={target in r_names}"
        return {"id": pid, "category": cat, "status": status, "cand_ms": cand_ms, "ra_ms": ra_ms, "note": note}

    if cat == "inlayHint":
        lh = extract_inlay_type_hints(cand_entry.get("result"))
        rh = extract_inlay_type_hints(ra_entry.get("result"))
        shared_lines = sorted(set(lh) & set(rh))
        matched = 0
        diffs = []
        for ln in shared_lines:
            l_norm = [normalize_type_str(x) for x in lh[ln]]
            r_norm = [normalize_type_str(x) for x in rh[ln]]
            if set(l_norm) & set(r_norm):
                matched += 1
            else:
                diffs.append(f"L{ln + 1}: cand={lh[ln]} vs ra={rh[ln]}")
        ra_total = len(rh)
        if ra_total == 0 and len(lh) == 0:
            status = "EXACT_MATCH"
        elif ra_total > 0 and matched == ra_total and len(lh) == ra_total:
            status = "EXACT_MATCH"
        elif matched > 0:
            status = "PARTIAL"
        else:
            status = "MISMATCH"
        note = f"type_hints lines cand={len(lh)} ra={ra_total} exact_type_match={matched}/{len(shared_lines)} diffs={diffs[:3]}"
        return {"id": pid, "category": cat, "status": status, "cand_ms": cand_ms, "ra_ms": ra_ms, "note": note}

    if cat == "callHierarchy":
        l_prep = [x.get("name") for x in cand_entry.get("prepare", [])]
        r_prep = [x.get("name") for x in ra_entry.get("prepare", [])]
        l_in = sorted({x.get("from", {}).get("name") for x in cand_entry.get("incoming", [])})
        r_in = sorted({x.get("from", {}).get("name") for x in ra_entry.get("incoming", [])})
        l_out = sorted({x.get("to", {}).get("name") for x in cand_entry.get("outgoing", [])})
        r_out = sorted({x.get("to", {}).get("name") for x in ra_entry.get("outgoing", [])})
        if set(l_prep) == set(r_prep) and set(l_in) == set(r_in) and set(l_out) == set(r_out) and l_prep:
            status = "EXACT_MATCH"
        elif l_prep and (set(l_in) & set(r_in) or set(l_out) & set(r_out)):
            status = "PARTIAL"
        else:
            status = "MISMATCH"
        note = f"prep(C={l_prep},RA={r_prep}) in(C={len(l_in)},RA={len(r_in)},diff_ra={sorted(set(r_in)-set(l_in))[:3]}) out(C={l_out},RA={r_out})"
        return {"id": pid, "category": cat, "status": status, "cand_ms": cand_ms, "ra_ms": ra_ms, "note": note}

    return {"id": pid, "category": cat, "status": "MISMATCH", "cand_ms": cand_ms, "ra_ms": ra_ms, "note": "unknown"}


def dir_size_mb(path: str) -> float:
    total = 0
    if not os.path.isdir(path):
        return 0.0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return round(total / (1024.0 * 1024.0), 2)


def run_corpus_parity(
    corpus_name: str,
    ws_root: str,
    probes: list[dict],
    ra_bin: str,
    glancer_bin: str | None,
    tmp_dir: str,
    trigger_file: str,
) -> dict:
    manifest = os.path.join(ws_root, "Cargo.toml")
    world_path = os.path.join(tmp_dir, f"{corpus_name}.world.ridx")
    cas_dir = os.path.join(tmp_dir, f"{corpus_name}-shards")

    # 1. Cold-index rsym
    t0 = time.perf_counter()
    subprocess.check_output(
        [RSYM_BIN, "--json", "index", "--manifest-path", manifest, "--world", world_path, "--cache-dir", cas_dir],
        text=True,
    )
    rsym_cold_index_ms = (time.perf_counter() - t0) * 1000.0

    # 2. Start rsym-lsp (warm)
    t_rsym_start = time.perf_counter()
    rsym_client = GenericLspClient(
        [LSP_BIN, "--manifest-path", manifest, "--world", world_path, "--cache-dir", cas_dir, "--no-diagnostics"]
    )
    rsym_init_msg, rsym_init_ms = rsym_client.request("initialize", {"rootUri": file_uri(ws_root), "capabilities": {}})
    rsym_client.capabilities = rsym_init_msg.get("result", {}).get("capabilities", {})
    rsym_client.notify("initialized", {})
    rsym_client.wait_rsym_ready(timeout=60.0)
    rsym_ready_ms = (time.perf_counter() - t_rsym_start) * 1000.0

    rsym_res, rsym_lats, _ = run_probes_on_server(rsym_client, probes)
    rsym_mem = measure_pid_memory(rsym_client.proc.pid)
    rsym_client.close()

    # 3. Start rust-analyzer (reference oracle)
    t_ra_start = time.perf_counter()
    ra_client = GenericLspClient([ra_bin], cwd=ws_root)
    ra_caps = {
        "window": {"workDoneProgress": True},
        "experimental": {"serverStatusNotification": True},
        "textDocument": {
            "definition": {"linkSupport": False},
            "declaration": {"linkSupport": False},
            "typeDefinition": {"linkSupport": False},
            "implementation": {"linkSupport": False},
            "hover": {"contentFormat": ["markdown", "plaintext"]},
            "documentSymbol": {"hierarchicalDocumentSymbolSupport": True},
        },
    }
    ra_init_msg, ra_init_ms = ra_client.request(
        "initialize",
        {
            "rootUri": file_uri(ws_root),
            "capabilities": ra_caps,
            "initializationOptions": {
                "checkOnSave": False,
                "cargo": {"buildScripts": {"enable": True}},
                "procMacro": {"enable": True},
            },
        },
    )
    ra_client.capabilities = ra_init_msg.get("result", {}).get("capabilities", {})
    ra_client.notify("initialized", {})
    ra_client.wait_ra_quiescent(timeout=240.0)
    ra_ready_ms = (time.perf_counter() - t_ra_start) * 1000.0

    ra_res, ra_lats, _ = run_probes_on_server(ra_client, probes)
    ra_mem = measure_pid_memory(ra_client.proc.pid)
    ra_client.close()

    # 4. Start rust-glancer (clean cold pass + warm restart pass + disk cache measurement!)
    glancer_section = None
    glancer_comps = None
    glancer_counts = None
    if glancer_bin:
        gl_target_cache = os.path.join(ws_root, "target", "rust_glancer")
        shutil.rmtree(gl_target_cache, ignore_errors=True)
        gl_env = os.environ.copy()
        # Collect ALL unique probe files so rust-glancer has every file opened before querying
        # (matches real editor behavior; didChange works cleanly on already-opened files!).
        preopen = []
        seen_pre = set()
        for f in [trigger_file] + [
            uri_to_realpath(p["params"]["textDocument"]["uri"])
            for p in probes
            if "params" in p and isinstance(p["params"], dict) and "textDocument" in p["params"]
        ]:
            rf = os.path.realpath(f)
            if rf not in seen_pre and os.path.isfile(rf):
                seen_pre.add(rf)
                preopen.append(rf)

        # Pass A: TRUE Cold rust-glancer indexing
        t_gl_cold = time.perf_counter()
        gl_client = GenericLspClient([glancer_bin, "lsp"], cwd=ws_root, env=gl_env)
        gl_init_msg, gl_init_ms = gl_client.request(
            "initialize",
            {
                "rootUri": file_uri(ws_root),
                "workspaceFolders": [{"uri": file_uri(ws_root), "name": corpus_name}],
                "capabilities": {
                    "window": {"workDoneProgress": True},
                    "textDocument": {
                        "definition": {"linkSupport": False},
                        "typeDefinition": {"linkSupport": False},
                        "implementation": {"linkSupport": False},
                        "hover": {"contentFormat": ["markdown", "plaintext"]},
                        "documentSymbol": {"hierarchicalDocumentSymbolSupport": True},
                    },
                },
            },
        )
        gl_client.capabilities = gl_init_msg.get("result", {}).get("capabilities", {})
        gl_client.notify("initialized", {})
        # Open trigger file so rust-glancer starts indexing the workspace
        gl_client.notify(
            "textDocument/didOpen",
            {
                "textDocument": {
                    "uri": file_uri(trigger_file),
                    "languageId": "rust",
                    "version": 1,
                    "text": open(trigger_file, encoding="utf-8").read(),
                }
            },
        )
        gl_client.wait_glancer_ready(timeout=240.0)
        gl_cold_ready_ms = (time.perf_counter() - t_gl_cold) * 1000.0
        gl_mem_cold = measure_pid_memory(gl_client.proc.pid)
        gl_cache_mb = dir_size_mb(gl_target_cache)

        # Run probes on rust-glancer (preopen remaining files, tracking trigger_file as already opened)
        gl_res, gl_lats, _ = run_probes_on_server(
            gl_client,
            probes,
            preopen_files=preopen,
            already_opened={os.path.realpath(trigger_file)},
        )
        gl_mem_post = measure_pid_memory(gl_client.proc.pid)
        gl_client.close()

        # Pass B: TRUE Warm restart rust-glancer (reusing its saved frozen cache!)
        t_gl_warm = time.perf_counter()
        gl_warm = GenericLspClient([glancer_bin, "lsp"], cwd=ws_root, env=gl_env)
        gl_warm.request(
            "initialize",
            {
                "rootUri": file_uri(ws_root),
                "workspaceFolders": [{"uri": file_uri(ws_root), "name": corpus_name}],
                "capabilities": {"window": {"workDoneProgress": True}},
            },
        )
        gl_warm.notify("initialized", {})
        gl_warm.notify(
            "textDocument/didOpen",
            {
                "textDocument": {
                    "uri": file_uri(trigger_file),
                    "languageId": "rust",
                    "version": 1,
                    "text": open(trigger_file, encoding="utf-8").read(),
                }
            },
        )
        gl_warm.wait_glancer_ready(timeout=120.0)
        gl_warm_ready_ms = (time.perf_counter() - t_gl_warm) * 1000.0
        gl_mem_warm = measure_pid_memory(gl_warm.proc.pid)
        gl_warm.close()
        shutil.rmtree(gl_target_cache, ignore_errors=True)

        glancer_comps = []
        glancer_counts = defaultdict(int)
        for p in probes:
            if "id" not in p:
                continue
            c = compare_probe(p, gl_res[p["id"]], ra_res[p["id"]], ws_root)
            glancer_comps.append(c)
            glancer_counts[c["status"]] += 1

        glancer_section = {
            "init_ms": round(gl_init_ms, 2),
            "cold_ready_ms": round(gl_cold_ready_ms, 1),
            "warm_ready_ms": round(gl_warm_ready_ms, 1),
            "cache_disk_mb": gl_cache_mb,
            "p50_ms": percentile(gl_lats, 50),
            "p95_ms": percentile(gl_lats, 95),
            "max_ms": round(max(gl_lats), 2) if gl_lats else 0.0,
            "mem_post_cold_ready": gl_mem_cold,
            "mem_post_soak": gl_mem_post,
            "mem_post_warm_ready": gl_mem_warm,
            "summary_counts": dict(glancer_counts),
            "comparisons": glancer_comps,
        }

    # 5. Diff rsym vs RA
    rsym_comps = []
    rsym_counts = defaultdict(int)
    for p in probes:
        if "id" not in p:
            continue
        c = compare_probe(p, rsym_res[p["id"]], ra_res[p["id"]], ws_root)
        rsym_comps.append(c)
        rsym_counts[c["status"]] += 1

    return {
        "corpus": corpus_name,
        "total_probes": len(rsym_comps),
        "rsym": {
            "cold_index_ms": round(rsym_cold_index_ms, 1),
            "warm_init_ms": round(rsym_init_ms, 2),
            "ready_ms": round(rsym_ready_ms, 1),
            "p50_ms": percentile(rsym_lats, 50),
            "p95_ms": percentile(rsym_lats, 95),
            "max_ms": round(max(rsym_lats), 2) if rsym_lats else 0.0,
            "mem": rsym_mem,
            "summary_counts": dict(rsym_counts),
            "comparisons": rsym_comps,
        },
        "rust_analyzer": {
            "init_ms": round(ra_init_ms, 2),
            "ready_ms": round(ra_ready_ms, 1),
            "p50_ms": percentile(ra_lats, 50),
            "p95_ms": percentile(ra_lats, 95),
            "max_ms": round(max(ra_lats), 2) if ra_lats else 0.0,
            "mem": ra_mem,
        },
        "rust_glancer": glancer_section,
    }


def run_diagnostics_parity(ra_bin: str, glancer_bin: str | None, tmp_dir: str) -> dict:
    dws = os.path.join(tmp_dir, "diag_ws")
    os.makedirs(os.path.join(dws, "src"), exist_ok=True)
    with open(os.path.join(dws, "Cargo.toml"), "w") as f:
        f.write('[package]\nname = "diag_ws"\nversion = "0.1.0"\nedition = "2024"\n')
    lib_rs = os.path.join(dws, "src", "lib.rs")
    lib_src = 'pub fn broken() -> u32 {\n    let x: u32 = "not_a_number";\n    x\n}\n'
    with open(lib_rs, "w") as f:
        f.write(lib_src)
    lib_real = os.path.realpath(lib_rs)

    # rsym diagnostics (explicitly opt in via `--diagnostics` for trusted fixture workspace)
    world = os.path.join(tmp_dir, "diag.world.ridx")
    cas = os.path.join(tmp_dir, "diag-shards")
    lc = GenericLspClient([
        LSP_BIN,
        "--manifest-path", os.path.join(dws, "Cargo.toml"),
        "--world", world,
        "--cache-dir", cas,
        "--diagnostics",
    ])
    lc.request("initialize", {"rootUri": file_uri(dws), "capabilities": {}})
    lc.notify("initialized", {})
    l_diags = lc.wait_diagnostics(lib_real, min_count=1, timeout=60.0)
    lc.close()

    # RA diagnostics
    rc = GenericLspClient([ra_bin], cwd=dws)
    rc.request(
        "initialize",
        {
            "rootUri": file_uri(dws),
            "capabilities": {"experimental": {"serverStatusNotification": True}},
            "initializationOptions": {"checkOnSave": True},
        },
    )
    rc.notify("initialized", {})
    rc.wait_ra_quiescent(timeout=60.0)
    r_diags = rc.wait_diagnostics(lib_real, min_count=1, timeout=30.0)
    rc.close()

    # Glancer diagnostics (wait after didOpen + didSave)
    g_lines = None
    g_msg = ""
    g_status = None
    if glancer_bin:
        gl_cache = os.path.join(tmp_dir, "diag-glancer-cache")
        os.makedirs(gl_cache, exist_ok=True)
        gl_env = os.environ.copy()
        gl_env["XDG_CACHE_HOME"] = gl_cache
        gc = GenericLspClient([glancer_bin, "lsp"], cwd=dws, env=gl_env)
        gc.request(
            "initialize",
            {
                "rootUri": file_uri(dws),
                "workspaceFolders": [{"uri": file_uri(dws), "name": "diag_ws"}],
                "capabilities": {"window": {"workDoneProgress": True}},
            },
        )
        gc.notify("initialized", {})
        gc.notify("textDocument/didOpen", {"textDocument": {"uri": file_uri(lib_rs), "languageId": "rust", "version": 1, "text": lib_src}})
        gc.wait_glancer_ready(timeout=60.0)
        gc.notify("textDocument/didSave", {"textDocument": {"uri": file_uri(lib_rs)}, "text": lib_src})
        g_diags = gc.wait_diagnostics(lib_real, min_count=1, timeout=15.0)
        gc.close()
        g_lines = sorted({d["range"]["start"]["line"] + 1 for d in g_diags if d.get("severity") == 1})
        g_msg = g_diags[0].get("message", "")[:100] if g_diags else ""

    l_lines = sorted({d["range"]["start"]["line"] + 1 for d in l_diags if d.get("severity") == 1})
    r_lines = sorted({d["range"]["start"]["line"] + 1 for d in r_diags if d.get("severity") == 1})
    l_status = "EXACT_MATCH" if (l_lines == r_lines and l_lines) else ("PARTIAL" if set(l_lines) & set(r_lines) else "MISMATCH")
    if g_lines is not None:
        g_status = "EXACT_MATCH" if (g_lines == r_lines and g_lines) else ("PARTIAL" if set(g_lines) & set(r_lines) else "MISMATCH")

    return {
        "id": "diagnostics_type_mismatch",
        "category": "publishDiagnostics",
        "rsym_status": l_status,
        "glancer_status": g_status,
        "rsym_error_lines": l_lines,
        "glancer_error_lines": g_lines,
        "ra_error_lines": r_lines,
        "rsym_msg": l_diags[0].get("message", "")[:100] if l_diags else "",
        "glancer_msg": g_msg,
        "ra_msg": r_diags[0].get("message", "")[:100] if r_diags else "",
    }


def print_report(report: dict):
    print(f"\n================ 3-WAY PARITY REPORT ({report['label']}) ================")
    print(
        f"Platform: {report['platform']['system']} {report['platform']['machine']} | "
        f"RA: {report['ra_version']} | Glancer: {report.get('glancer_version') or 'N/A'}"
    )
    for sec in [report["synthetic"], report["rsym_workspace"]]:
        print(f"\n--- Corpus: {sec['corpus']} ({sec['total_probes']} probes) ---")
        lm, rm, gm = sec["rsym"], sec["rust_analyzer"], sec.get("rust_glancer")
        print(f"  rsym-lsp      counts={lm['summary_counts']}")
        print(
            f"                cold_idx={lm['cold_index_ms']} ms | warm_ready={lm['ready_ms']} ms | "
            f"P50={lm['p50_ms']} ms | P95={lm['p95_ms']} ms | mem={lm['mem']}"
        )
        if gm:
            print(f"  rust-glancer  counts={gm['summary_counts']}")
            print(
                f"                cold_ready={gm['cold_ready_ms']} ms | warm_ready={gm['warm_ready_ms']} ms | "
                f"cache={gm.get('cache_disk_mb', 0)} MB | P50={gm['p50_ms']} ms | P95={gm['p95_ms']} ms | "
                f"mem_cold={gm['mem_post_cold_ready']} | mem_soak={gm['mem_post_soak']}"
            )
        print(
            f"  rust-analyzer ready={rm['ready_ms']} ms | "
            f"P50={rm['p50_ms']} ms | P95={rm['p95_ms']} ms | mem={rm['mem']}"
        )
        print("\n  [rsym-lsp vs rust-analyzer]:")
        for c in lm["comparisons"]:
            print(f"    [{c['status']:19s}] {c['id']:30s} (L={c['cand_ms']:5.1f}ms RA={c['ra_ms']:5.1f}ms) {c['note']}")
        if gm:
            print("\n  [rust-glancer vs rust-analyzer]:")
            for c in gm["comparisons"]:
                print(f"    [{c['status']:19s}] {c['id']:30s} (G={c['cand_ms']:5.1f}ms RA={c['ra_ms']:5.1f}ms) {c['note']}")

    dg = report["diagnostics"]
    print(
        f"\n--- Diagnostics Parity ---\n"
        f"  rsym={dg['rsym_status']} lines={dg['rsym_error_lines']} msg={dg['rsym_msg']!r}\n"
        f"  glancer={dg['glancer_status']} lines={dg['glancer_error_lines']} msg={dg['glancer_msg']!r}\n"
        f"  ra lines={dg['ra_error_lines']} msg={dg['ra_msg']!r}"
    )


def main():
    parser = argparse.ArgumentParser(description="3-way differential parity harness: rsym-lsp vs rust-analyzer vs rust-glancer")
    parser.add_argument("--label", required=True, help="Snapshot label (e.g. macos_arm64, ubuntu_kvm)")
    parser.add_argument("--ra-bin", default=None, help="Explicit path to rust-analyzer binary")
    parser.add_argument("--glancer-bin", default=None, help="Explicit path to rust-glancer binary")
    parser.add_argument("--skip-glancer", action="store_true", help="Skip rust-glancer even if found")
    parser.add_argument("--out", default=None, help="Output JSON path (default bench/results/parity_<label>.json)")
    args = parser.parse_args()

    if not os.path.isfile(RSYM_BIN) or not os.path.isfile(LSP_BIN):
        sys.exit("Release binaries missing; run `cargo build --release -p rsym` first.")

    ra_bin = find_ra_binary(args.ra_bin)
    ra_ver = subprocess.check_output([ra_bin, "--version"], text=True).strip()
    glancer_bin = None if args.skip_glancer else find_glancer_binary(args.glancer_bin)
    glancer_ver = None
    if glancer_bin:
        glancer_ver = subprocess.check_output([glancer_bin, "--version"], text=True).strip()
    print(f"Using rust-analyzer: {ra_bin} ({ra_ver})")
    print(f"Using rust-glancer : {glancer_bin} ({glancer_ver})")

    tmp_dir = f"/tmp/rsym-parity-{args.label}-{os.getpid()}"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    os.makedirs(tmp_dir, exist_ok=True)
    # Canonicalize tmp_dir (important on macOS where /tmp -> /private/tmp!) so all servers see identical URIs.
    tmp_dir = os.path.realpath(tmp_dir)
    try:
        print("\n[1/3] Running synthetic Rust 2024 multi-crate parity corpus...")
        syn_files = create_synthetic_workspace(os.path.join(tmp_dir, "syn_ws"))
        syn_probes = build_synthetic_probes(syn_files)
        syn_res = run_corpus_parity("synthetic_rust2024", syn_files["root"], syn_probes, ra_bin, glancer_bin, tmp_dir, syn_files["core_lib"])

        print("\n[2/3] Running real `rsym` workspace (129-130 crates / 1.27M LOC) parity corpus...")
        rsym_probes = build_rsym_real_probes()
        rsym_res = run_corpus_parity(
            "rsym_workspace",
            REPO_ROOT,
            rsym_probes,
            ra_bin,
            glancer_bin,
            tmp_dir,
            os.path.join(REPO_ROOT, "crates/rsym/src/main.rs"),
        )

        print("\n[3/3] Running live publishDiagnostics parity test...")
        diag_res = run_diagnostics_parity(ra_bin, glancer_bin, tmp_dir)

        report = {
            "label": args.label,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "platform": {
                "system": platform.system(),
                "machine": platform.machine(),
                "release": platform.release(),
            },
            "ra_version": ra_ver,
            "glancer_version": glancer_ver,
            "synthetic": syn_res,
            "rsym_workspace": rsym_res,
            "diagnostics": diag_res,
        }
        report = sanitize_parity_payload(report, REPO_ROOT)
        print_report(report)

        os.makedirs(RESULTS_DIR, exist_ok=True)
        out_path = args.out or os.path.join(RESULTS_DIR, f"parity_{args.label}.json")
        with open(out_path, "w") as f:
            json.dump(report, f, indent=2)
        print(f"\nSaved parity report to: {out_path}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
