//! Sysroot `rust-analyzer-proc-macro-srv` NDJSON IPC client with:
//! - Opportunistic discovery of existing `target/debug/deps` & `target/rsym-check/debug/deps` dylibs
//! - Content-addressed disk skeleton cache (`~/.cache/rsym/pm-cache/<blake3>.rs`)
//! - Automatic idle child-process reaping (default 15s + immediate drop on shutdown)
//!   so steady-state process-tree RSS stays strictly `< 15–30 MB`.
//! - L1 zero-compilation cold-start rules for common ecosystem macros (`serde`, `thiserror`, `tokio`, `async_trait`).

use std::collections::VecDeque;
use std::fs::{self, File};
#[cfg(any(not(unix), test))]
use std::io::BufRead;
#[cfg(not(unix))]
use std::io::BufReader;
use std::io::{self, Read, Write};
#[cfg(unix)]
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
#[cfg(unix)]
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
#[cfg(not(unix))]
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime};

use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

use crate::tt::{
    DelimiterKind, Ident, Leaf, LitKind, Literal, Punct, Spacing, Subtree, TokenTree, parse_tt,
    tt_to_source,
};

/// Version of the content-addressed proc-macro expansion disk cache key (`rsym-pm-v1:`).
pub const PM_CACHE_VERSION: u32 = 1;

const ENCODE_CLOSE_SPAN_VERSION: u32 = 2;
const HAS_GLOBAL_SPANS: u32 = 3;
const EXTENDED_LEAF_DATA: u32 = 5;
const PM_ROUNDTRIP_TIMEOUT_MS: u64 = 10_000;
const PM_MAX_RESPONSE_BYTES: usize = 16 * 1024 * 1024;

static PM_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ProcMacroKind {
    CustomDerive,
    Attr,
    #[serde(alias = "Bang")]
    #[serde(rename(serialize = "FuncLike", deserialize = "FuncLike"))]
    Bang,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct FlatTree {
    pub subtree: Vec<u32>,
    pub literal: Vec<u32>,
    pub punct: Vec<u32>,
    pub ident: Vec<u32>,
    pub token_tree: Vec<u32>,
    pub text: Vec<String>,
}

#[derive(Debug, Serialize, Deserialize)]
enum Request {
    ApiVersionCheck {},
    ListMacros { dylib_path: String },
    ExpandMacro(Box<ExpandMacroReq>),
}

#[derive(Debug, Serialize, Deserialize)]
struct ExpandMacroReq {
    lib: String,
    env: Vec<(String, String)>,
    current_dir: Option<String>,
    macro_body: FlatTree,
    macro_name: String,
    attributes: Option<FlatTree>,
    #[serde(skip_serializing_if = "ExpnGlobals::skip_serializing_if")]
    #[serde(default)]
    has_global_spans: ExpnGlobals,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    #[serde(default)]
    span_data_table: Vec<u32>,
}

#[derive(Copy, Clone, Default, Debug, Serialize, Deserialize)]
struct ExpnGlobals {
    #[serde(skip_serializing)]
    #[serde(default)]
    serialize: bool,
    def_site: usize,
    call_site: usize,
    mixed_site: usize,
}

impl ExpnGlobals {
    fn skip_serializing_if(&self) -> bool {
        !self.serialize
    }
}

#[derive(Debug, Deserialize)]
enum Response {
    ApiVersionCheck(u32),
    ListMacros(Result<Vec<(String, ProcMacroKind)>, String>),
    ExpandMacro(Result<FlatTree, PanicMessage>),
    ExpandMacroExtended(Result<ExpandMacroExtended, PanicMessage>),
    #[allow(dead_code)]
    SetConfig(serde_json::Value),
}

#[derive(Debug, Deserialize)]
struct ExpandMacroExtended {
    tree: FlatTree,
    #[allow(dead_code)]
    span_data_table: Vec<u32>,
}

#[derive(Debug, Deserialize)]
struct PanicMessage(String);

/// Default content-addressed proc-macro disk cache directory
/// (`$XDG_CACHE_HOME/rsym/pm-cache`, `%LOCALAPPDATA%\rsym\pm-cache` on Windows, or `~/.cache/rsym/pm-cache`).
pub fn default_pm_cache_dir() -> PathBuf {
    if let Ok(explicit) = std::env::var("RSYM_PM_CACHE_DIR")
        && !explicit.is_empty()
    {
        return PathBuf::from(explicit);
    }
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME")
        && !xdg.is_empty()
    {
        return PathBuf::from(xdg).join("rsym").join("pm-cache");
    }
    #[cfg(windows)]
    if let Ok(local) = std::env::var("LOCALAPPDATA")
        && !local.is_empty()
    {
        return PathBuf::from(local).join("rsym").join("pm-cache");
    }
    if let Ok(home) = std::env::var("HOME")
        && !home.is_empty()
    {
        return PathBuf::from(home)
            .join(".cache")
            .join("rsym")
            .join("pm-cache");
    }
    #[cfg(windows)]
    if let Ok(profile) = std::env::var("USERPROFILE")
        && !profile.is_empty()
    {
        return PathBuf::from(profile)
            .join(".cache")
            .join("rsym")
            .join("pm-cache");
    }
    std::env::temp_dir().join("rsym-cache").join("pm-cache")
}

/// Locate toolchain sysroot `rust-analyzer-proc-macro-srv` binary for the current directory.
pub fn find_sysroot_proc_macro_srv() -> Option<PathBuf> {
    find_sysroot_proc_macro_srv_in(None)
}

/// Locate toolchain sysroot `rust-analyzer-proc-macro-srv` binary resolving `rust-toolchain.toml`
/// relative to `workspace_dir` (so ABI always matches proc-macro dylibs compiled in that workspace).
pub fn find_sysroot_proc_macro_srv_in(workspace_dir: Option<&Path>) -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("RSYM_PROC_MACRO_SRV")
        && !explicit.is_empty()
    {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            return Some(p);
        }
    }
    let mut cmd = Command::new("rustc");
    cmd.args(["--print", "sysroot"]);
    if let Some(dir) = workspace_dir
        && dir.is_dir()
    {
        cmd.current_dir(dir);
    }
    let out = cmd.output().ok()?;
    if !out.status.success() {
        return None;
    }
    let sysroot = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim());
    let exe_suffix = if cfg!(windows) { ".exe" } else { "" };
    let candidates = [
        sysroot
            .join("libexec")
            .join(format!("rust-analyzer-proc-macro-srv{exe_suffix}")),
        sysroot
            .join("bin")
            .join(format!("rust-analyzer-proc-macro-srv{exe_suffix}")),
    ];
    candidates.into_iter().find(|p| p.is_file())
}

/// Opportunistically discover already-compiled proc-macro dylibs under an explicit Cargo
/// `target_dir`.
///
/// Maps normalized crate name (e.g. `serde_derive`, `my_macros`) -> newest compiled dylib path.
/// Never triggers `cargo build`.
pub fn discover_proc_macro_dylibs_in(target_dir: &Path) -> FxHashMap<String, PathBuf> {
    let mut found: FxHashMap<String, (SystemTime, PathBuf)> = FxHashMap::default();
    let deps_dirs = [
        target_dir.join("debug").join("deps"),
        target_dir.join("rsym-check").join("debug").join("deps"),
        target_dir.join("release").join("deps"),
    ];
    let ext = if cfg!(target_os = "macos") {
        "dylib"
    } else if cfg!(windows) {
        "dll"
    } else {
        "so"
    };

    let mut record_dylib = |path: PathBuf| {
        if path.extension().and_then(|s| s.to_str()) != Some(ext) {
            return;
        }
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            return;
        };
        let trimmed = if cfg!(windows) {
            stem
        } else {
            stem.strip_prefix("lib").unwrap_or(stem)
        };
        let crate_name = match trimmed.rsplit_once('-') {
            Some((base, hash))
                if hash.len() >= 8 && hash.chars().all(|c| c.is_ascii_hexdigit()) =>
            {
                base
            }
            _ => trimmed,
        };
        let crate_key = crate_name.replace('-', "_");
        let mtime = fs::metadata(&path)
            .and_then(|m| m.modified())
            .unwrap_or(SystemTime::UNIX_EPOCH);
        if found.get(&crate_key).is_none_or(|(bt, _)| mtime > *bt) {
            found.insert(crate_key, (mtime, path));
        }
    };

    // 1. Classic Cargo `deps/` layout
    for dir in &deps_dirs {
        let Ok(entries) = fs::read_dir(dir) else {
            continue;
        };
        for entry in entries.flatten() {
            record_dylib(entry.path());
        }
    }

    // 2. Cargo 1.100+ `build/<pkg>/<hash>/out/lib<crate>-<hash>.dylib` layout
    let build_dirs = [
        target_dir.join("debug").join("build"),
        target_dir.join("rsym-check").join("debug").join("build"),
        target_dir.join("release").join("build"),
    ];
    for bdir in &build_dirs {
        let Ok(pkgs) = fs::read_dir(bdir) else {
            continue;
        };
        for pkg in pkgs.flatten() {
            let Ok(hashes) = fs::read_dir(pkg.path()) else {
                continue;
            };
            for h in hashes.flatten() {
                let out_dir = h.path().join("out");
                let Ok(files) = fs::read_dir(&out_dir) else {
                    continue;
                };
                for f in files.flatten() {
                    record_dylib(f.path());
                }
            }
        }
    }

    found.into_iter().map(|(k, (_, p))| (k, p)).collect()
}

/// Opportunistically discover already-compiled proc-macro dylibs in `CARGO_TARGET_DIR` (if set)
/// or `<ws_root>/target/`.
pub fn discover_proc_macro_dylibs(ws_root: &Path) -> FxHashMap<String, PathBuf> {
    let default_target = ws_root.join("target");
    if let Some(env_td) = std::env::var_os("CARGO_TARGET_DIR").filter(|v| !v.is_empty()) {
        let p = PathBuf::from(env_td);
        let td = if p.is_absolute() { p } else { ws_root.join(p) };
        let mut out = discover_proc_macro_dylibs_in(&td);
        if td != default_target {
            for (k, v) in discover_proc_macro_dylibs_in(&default_target) {
                out.entry(k).or_insert(v);
            }
        }
        return out;
    }
    discover_proc_macro_dylibs_in(&default_target)
}

/// Information about an active child `rust-analyzer-proc-macro-srv` process.
struct ProcMacroProcess {
    child: Child,
    stdin: ChildStdin,
    #[cfg(unix)]
    stdout: ChildStdout,
    #[cfg(not(unix))]
    stdout_rx: std::sync::mpsc::Receiver<io::Result<Option<String>>>,
    api_version: u32,
    #[cfg(unix)]
    pending_stdout: Vec<u8>,
}

/// Read a single newline-delimited UTF-8 IPC response from a Unix fd/pipe while strictly
/// enforcing BOTH a whole-response `deadline` (so a partial stalled response cannot hang past
/// the timeout holding the client mutex) AND a `max_bytes` payload limit.
#[cfg(unix)]
fn read_line_bounded_unix<R: Read + AsRawFd>(
    reader: &mut R,
    pending: &mut Vec<u8>,
    deadline: Instant,
    max_bytes: usize,
) -> io::Result<String> {
    const MAX_RETAINED_PENDING_CAP: usize = 64 * 1024;
    let mut chunk = [0u8; 8192];
    let mut scan_from = 0usize;
    loop {
        if let Some(rel_nl) = pending[scan_from..].iter().position(|&b| b == b'\n') {
            let nl = scan_from + rel_nl;
            if nl > max_bytes {
                pending.clear();
                pending.shrink_to_fit();
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("proc-macro-srv response exceeded {max_bytes} byte limit"),
                ));
            }
            let line_bytes = pending[..nl].to_vec();
            pending.drain(..=nl);
            if pending.is_empty() && pending.capacity() > MAX_RETAINED_PENDING_CAP {
                pending.shrink_to_fit();
            }
            return String::from_utf8(line_bytes).map_err(|e| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("proc-macro-srv response is not valid UTF-8: {e}"),
                )
            });
        }
        scan_from = pending.len();
        if pending.len() > max_bytes {
            pending.clear();
            pending.shrink_to_fit();
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("proc-macro-srv response exceeded {max_bytes} byte limit"),
            ));
        }

        let now = Instant::now();
        if now >= deadline {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "proc-macro-srv response timed out",
            ));
        }
        let rem_ms = deadline
            .saturating_duration_since(now)
            .as_millis()
            .clamp(1, i32::MAX as u128) as i32;

        let mut pfd = libc::pollfd {
            fd: reader.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        let rc = unsafe { libc::poll(&mut pfd, 1, rem_ms) };
        if rc == 0 {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "proc-macro-srv response timed out",
            ));
        }
        if rc < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
        if (pfd.revents & libc::POLLNVAL) != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "proc-macro-srv stdout descriptor invalid",
            ));
        }

        // `poll` confirmed readability or EOF/HUP, so a single `read()` returns immediately
        // with whatever bytes are available without blocking for a full newline.
        let max_read = chunk
            .len()
            .min(max_bytes.saturating_sub(pending.len()).saturating_add(1));
        match reader.read(&mut chunk[..max_read]) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    if pending.is_empty() {
                        "proc-macro-srv closed stdout"
                    } else {
                        "proc-macro-srv closed stdout mid-response"
                    },
                ));
            }
            Ok(n) => pending.extend_from_slice(&chunk[..n]),
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
}

/// Read one newline-delimited UTF-8 line from a `BufRead` with a strict `max_bytes` cap
/// (used by the non-Unix reader thread and unit-tested across all platforms).
#[cfg(any(not(unix), test))]
fn read_line_bounded_bufread<R: BufRead>(
    reader: &mut R,
    max_bytes: usize,
) -> io::Result<Option<String>> {
    let mut line_bytes = Vec::new();
    loop {
        let buf = reader.fill_buf()?;
        if buf.is_empty() {
            if line_bytes.is_empty() {
                return Ok(None);
            }
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "proc-macro-srv closed stdout mid-response",
            ));
        }
        if let Some(nl) = buf.iter().position(|&b| b == b'\n') {
            if line_bytes.len().saturating_add(nl) > max_bytes {
                reader.consume(nl + 1);
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("proc-macro-srv response exceeded {max_bytes} byte limit"),
                ));
            }
            line_bytes.extend_from_slice(&buf[..nl]);
            reader.consume(nl + 1);
            return String::from_utf8(line_bytes).map(Some).map_err(|e| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("proc-macro-srv response is not valid UTF-8: {e}"),
                )
            });
        }
        let avail = buf.len();
        if line_bytes.len().saturating_add(avail) > max_bytes {
            reader.consume(avail);
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("proc-macro-srv response exceeded {max_bytes} byte limit"),
            ));
        }
        line_bytes.extend_from_slice(buf);
        reader.consume(avail);
    }
}

impl ProcMacroProcess {
    fn spawn(srv_path: &Path) -> io::Result<Self> {
        let mut child = Command::new(srv_path)
            .env("RUST_ANALYZER_INTERNALS_DO_NOT_USE", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()?;

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| io::Error::other("proc-macro-srv missing stdin"))?;
        let raw_stdout = child
            .stdout
            .take()
            .ok_or_else(|| io::Error::other("proc-macro-srv missing stdout"))?;

        #[cfg(unix)]
        let mut proc = Self {
            child,
            stdin,
            stdout: raw_stdout,
            api_version: 0,
            pending_stdout: Vec::new(),
        };
        #[cfg(not(unix))]
        let mut proc = {
            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::Builder::new()
                .name("rsym-pm-stdout".to_owned())
                .spawn(move || {
                    let mut reader = BufReader::new(raw_stdout);
                    loop {
                        match read_line_bounded_bufread(&mut reader, PM_MAX_RESPONSE_BYTES) {
                            Ok(None) => {
                                let _ = tx.send(Ok(None));
                                break;
                            }
                            Ok(Some(line)) => {
                                if tx.send(Ok(Some(line))).is_err() {
                                    break;
                                }
                            }
                            Err(e) => {
                                let _ = tx.send(Err(e));
                                break;
                            }
                        }
                    }
                })?;
            Self {
                child,
                stdin,
                stdout_rx: rx,
                api_version: 0,
            }
        };
        let resp = proc.roundtrip(&Request::ApiVersionCheck {})?;
        if let Response::ApiVersionCheck(ver) = resp {
            proc.api_version = ver;
        }
        Ok(proc)
    }

    fn roundtrip(&mut self, req: &Request) -> io::Result<Response> {
        let mut json = serde_json::to_string(req)
            .map_err(|e| io::Error::other(format!("serialize proc-macro req: {e}")))?;
        json.push('\n');
        self.stdin.write_all(json.as_bytes())?;
        self.stdin.flush()?;

        let deadline = Instant::now() + Duration::from_millis(PM_ROUNDTRIP_TIMEOUT_MS);

        #[cfg(unix)]
        let owned_line: String = read_line_bounded_unix(
            &mut self.stdout,
            &mut self.pending_stdout,
            deadline,
            PM_MAX_RESPONSE_BYTES,
        )?;
        #[cfg(not(unix))]
        let owned_line: String = match self
            .stdout_rx
            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
        {
            Ok(Ok(None)) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "proc-macro-srv closed stdout",
                ));
            }
            Ok(Ok(Some(line))) => line,
            Ok(Err(e)) => return Err(e),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "proc-macro-srv response timed out",
                ));
            }
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "proc-macro-srv closed stdout",
                ));
            }
        };
        let raw_line: &str = owned_line.trim();

        serde_json::from_str::<Response>(raw_line).map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("decode proc-macro resp: {e} (raw: {raw_line})"),
            )
        })
    }
}

impl Drop for ProcMacroProcess {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

type DylibMacroEntry = ([u8; 32], Vec<(String, ProcMacroKind)>);

/// Cached, idle-reaping client to sysroot `rust-analyzer-proc-macro-srv`.
pub struct ProcMacroClient {
    srv_path: Option<PathBuf>,
    cache_dir: PathBuf,
    idle_timeout: Duration,
    process: Option<ProcMacroProcess>,
    last_used: Instant,
    /// Cached `dylib_path -> (dylib_blake3, Vec<(macro_name, kind)>)`
    dylib_meta: FxHashMap<PathBuf, DylibMacroEntry>,
}

impl ProcMacroClient {
    pub fn new(cache_dir: Option<PathBuf>, idle_timeout: Duration) -> Self {
        Self::new_in(None, cache_dir, idle_timeout)
    }

    pub fn new_in(
        workspace_dir: Option<&Path>,
        cache_dir: Option<PathBuf>,
        idle_timeout: Duration,
    ) -> Self {
        Self {
            srv_path: find_sysroot_proc_macro_srv_in(workspace_dir),
            cache_dir: cache_dir.unwrap_or_else(default_pm_cache_dir),
            idle_timeout,
            process: None,
            last_used: Instant::now(),
            dylib_meta: FxHashMap::default(),
        }
    }

    pub fn is_available(&self) -> bool {
        self.srv_path.is_some()
    }

    pub fn is_process_alive(&self) -> bool {
        self.process.is_some()
    }

    pub fn api_version(&self) -> Option<u32> {
        self.process.as_ref().map(|p| p.api_version)
    }

    /// Reap the child `rust-analyzer-proc-macro-srv` process if idle beyond `idle_timeout`.
    /// Returns `true` if a running child process was reaped.
    pub fn reap_if_idle(&mut self) -> bool {
        if self.process.is_some() && self.last_used.elapsed() >= self.idle_timeout {
            self.process = None;
            return true;
        }
        false
    }

    /// Force immediate shutdown of the child `rust-analyzer-proc-macro-srv` process.
    pub fn shutdown(&mut self) {
        self.process = None;
    }

    fn ensure_process(&mut self) -> io::Result<&mut ProcMacroProcess> {
        self.last_used = Instant::now();
        if self.process.is_none() {
            let srv = self.srv_path.as_ref().ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::NotFound,
                    "sysroot rust-analyzer-proc-macro-srv not found",
                )
            })?;
            self.process = Some(ProcMacroProcess::spawn(srv)?);
        }
        Ok(self.process.as_mut().unwrap())
    }

    /// Query the exported proc-macro names & kinds from `dylib_path` (with disk cache).
    pub fn list_macros(&mut self, dylib_path: &Path) -> io::Result<Vec<(String, ProcMacroKind)>> {
        if let Some((_, list)) = self.dylib_meta.get(dylib_path) {
            return Ok(list.clone());
        }
        let hash = hash_file_blake3(dylib_path)?;
        let cache_key = blake3::hash(&[&b"list_macros:"[..], &hash[..]].concat()).to_hex();
        let cache_file = self.cache_dir.join(format!("list-{cache_key}.json"));
        if let Ok(cached) = fs::read_to_string(&cache_file)
            && let Ok(list) = serde_json::from_str::<Vec<(String, ProcMacroKind)>>(&cached)
        {
            self.dylib_meta
                .insert(dylib_path.to_path_buf(), (hash, list.clone()));
            return Ok(list);
        }

        let proc = self.ensure_process()?;
        let resp = match proc.roundtrip(&Request::ListMacros {
            dylib_path: dylib_path.to_string_lossy().into_owned(),
        }) {
            Ok(r) => r,
            Err(e) => {
                // Kill potentially hung/desynced child process before propagating error.
                self.process = None;
                return Err(e);
            }
        };
        match resp {
            Response::ListMacros(Ok(list)) => {
                let _ = fs::create_dir_all(&self.cache_dir);
                if let Ok(json) = serde_json::to_string(&list) {
                    let _ = atomic_write_file(&cache_file, json.as_bytes());
                }
                self.dylib_meta
                    .insert(dylib_path.to_path_buf(), (hash, list.clone()));
                Ok(list)
            }
            Response::ListMacros(Err(msg)) => {
                Err(io::Error::other(format!("ListMacros failed: {msg}")))
            }
            other => Err(io::Error::other(format!(
                "unexpected ListMacros response: {other:?}"
            ))),
        }
    }

    /// Expand a procedural macro (derive / attribute / function-like) with content-addressed disk cache.
    ///
    /// For `ProcMacroKind::Bang` invocations, `item_src` may include the outer `(...)`/`{...}`/`[...]`
    /// delimiter which is unwrapped automatically so the macro receives inner tokens (matching `rustc`).
    /// Returns the expanded Rust source text; all `TokenTree`s are dropped immediately.
    pub fn expand_macro(
        &mut self,
        dylib_path: &Path,
        macro_name: &str,
        item_src: &str,
        attr_src: Option<&str>,
        current_dir: Option<&Path>,
        env: &[(String, String)],
    ) -> io::Result<String> {
        self.expand_macro_with_kind(
            dylib_path,
            macro_name,
            None,
            item_src,
            attr_src,
            current_dir,
            env,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn expand_macro_with_kind(
        &mut self,
        dylib_path: &Path,
        macro_name: &str,
        kind: Option<ProcMacroKind>,
        item_src: &str,
        attr_src: Option<&str>,
        current_dir: Option<&Path>,
        env: &[(String, String)],
    ) -> io::Result<String> {
        let dylib_hash = if let Some((h, _)) = self.dylib_meta.get(dylib_path) {
            *h
        } else {
            hash_file_blake3(dylib_path)?
        };

        // Content-addressed disk cache lookup (zero proc-macro-srv spawn on hit!).
        // Include `current_dir` and `env` so macros reading `OUT_DIR`/`CARGO_MANIFEST_DIR`
        // never poison cache entries across different packages or git worktrees.
        let cache_key = compute_pm_cache_key(
            &dylib_hash,
            macro_name,
            item_src,
            attr_src,
            current_dir,
            env,
        );
        let cache_file = self.cache_dir.join(format!("{cache_key}.rs"));
        if let Ok(cached) = fs::read_to_string(&cache_file) {
            return Ok(cached);
        }

        let mut body_tt = parse_tt(item_src);
        // For function-like `#[proc_macro]` bang calls, unwrap the outer `(...)`/`{...}`/`[...]`
        // delimiter so the proc-macro receives the inner token stream (not a single outer Group!).
        if kind == Some(ProcMacroKind::Bang)
            && body_tt.tokens.len() == 1
            && matches!(body_tt.tokens[0], TokenTree::Subtree(_))
            && let Some(TokenTree::Subtree(inner)) = body_tt.tokens.pop()
        {
            body_tt = Subtree {
                delimiter: DelimiterKind::Invisible,
                tokens: inner.tokens,
            };
        }
        let attr_tt = attr_src.map(parse_tt);

        let proc = self.ensure_process()?;
        let version = proc.api_version;
        let flat_body = subtree_to_flat_tree(&body_tt, version);
        let flat_attr = attr_tt.as_ref().map(|a| subtree_to_flat_tree(a, version));

        let req = Request::ExpandMacro(Box::new(ExpandMacroReq {
            lib: dylib_path.to_string_lossy().into_owned(),
            env: env.to_vec(),
            current_dir: current_dir.map(|p| p.to_string_lossy().into_owned()),
            macro_body: flat_body,
            macro_name: macro_name.to_owned(),
            attributes: flat_attr,
            has_global_spans: ExpnGlobals {
                serialize: version >= HAS_GLOBAL_SPANS,
                def_site: 0,
                call_site: 0,
                mixed_site: 0,
            },
            span_data_table: Vec::new(),
        }));

        let resp = match proc.roundtrip(&req) {
            Ok(r) => r,
            Err(e) => {
                // Kill potentially hung/desynced child process before propagating error.
                self.process = None;
                return Err(e);
            }
        };
        let expanded_flat = match resp {
            Response::ExpandMacro(Ok(tree)) => tree,
            Response::ExpandMacroExtended(Ok(ext)) => ext.tree,
            Response::ExpandMacro(Err(PanicMessage(msg)))
            | Response::ExpandMacroExtended(Err(PanicMessage(msg))) => {
                return Err(io::Error::other(format!(
                    "proc-macro `{macro_name}` panicked: {msg}"
                )));
            }
            other => {
                return Err(io::Error::other(format!(
                    "unexpected ExpandMacro response for `{macro_name}`: {other:?}"
                )));
            }
        };

        let expanded_tt = flat_tree_to_subtree(expanded_flat, version);
        let expanded_src = tt_to_source(&expanded_tt);
        drop(expanded_tt);

        let _ = fs::create_dir_all(&self.cache_dir);
        let _ = atomic_write_file(&cache_file, expanded_src.as_bytes());
        Ok(expanded_src)
    }
}

impl Drop for ProcMacroClient {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// L1 cold-start well-known proc-macro derive trait mapping (zero compilation needed at T=0!).
/// Maps a derive attribute name (e.g. `Serialize`, `Error`, `Parser`, `Component`) to
/// guaranteed synthesized trait impl names.
pub fn cold_start_derive_traits(derive_name: &str) -> &'static [&'static str] {
    match derive_name {
        // serde / serde_repr
        "Serialize" | "Serialize_repr" => &["Serialize"],
        "Deserialize" | "Deserialize_repr" => &["Deserialize"],
        // thiserror / snafu / derive_more
        "Error" => &["Error", "Display"],
        "Display" => &["Display"],
        "From" => &["From"],
        "Into" => &["Into"],
        "FromStr" => &["FromStr"],
        "Deref" => &["Deref"],
        "DerefMut" => &["DerefMut"],
        // clap (Parser/Subcommand/Args always implement their core super-traits)
        "Parser" => &["Parser", "FromArgMatches", "CommandFactory"],
        "Subcommand" => &["Subcommand", "FromArgMatches"],
        "Args" => &["Args", "FromArgMatches"],
        "ValueEnum" => &["ValueEnum"],
        // bevy_ecs / bevy_reflect / bevy_asset / bevy_state
        "Component" => &["Component"],
        "Resource" => &["Resource"],
        "Event" => &["Event"],
        "Bundle" => &["Bundle"],
        "States" => &["States"],
        "SystemParam" => &["SystemParam"],
        "SystemSet" => &["SystemSet"],
        "Reflect" => &["Reflect", "TypePath"],
        "Asset" => &["Asset", "TypePath"],
        "QueryData" => &["QueryData"],
        "QueryFilter" => &["QueryFilter"],
        // axum / axum-macros
        "FromRef" => &["FromRef"],
        "FromRequest" => &["FromRequest"],
        "FromRequestParts" => &["FromRequestParts"],
        // prost / tonic
        "Message" => &["Message"],
        "Oneof" => &["Oneof"],
        "Enumeration" => &["Enumeration"],
        // bytemuck / zerocopy / arbitrary / schemars / strum
        "Pod" => &["Pod"],
        "Zeroable" => &["Zeroable"],
        "FromBytes" => &["FromBytes"],
        "IntoBytes" => &["IntoBytes"],
        "Immutable" => &["Immutable"],
        "Arbitrary" => &["Arbitrary"],
        "JsonSchema" => &["JsonSchema"],
        "EnumIter" => &["IntoEnumIterator"],
        "EnumString" => &["FromStr"],
        "AsRefStr" => &["AsRef"],
        _ => &[],
    }
}

fn compute_pm_cache_key(
    dylib_hash: &[u8; 32],
    macro_name: &str,
    item_src: &str,
    attr_src: Option<&str>,
    current_dir: Option<&Path>,
    env: &[(String, String)],
) -> String {
    const _: () = assert!(PM_CACHE_VERSION == 1);
    let mut h = blake3::Hasher::new();
    h.update(b"rsym-pm-v1:");
    h.update(dylib_hash);
    h.update(&(macro_name.len() as u32).to_le_bytes());
    h.update(macro_name.as_bytes());
    h.update(&(item_src.len() as u32).to_le_bytes());
    h.update(item_src.as_bytes());
    if let Some(a) = attr_src {
        h.update(&1u8.to_le_bytes());
        h.update(&(a.len() as u32).to_le_bytes());
        h.update(a.as_bytes());
    } else {
        h.update(&0u8.to_le_bytes());
    }
    if let Some(cd) = current_dir {
        let s = cd.to_string_lossy();
        h.update(&1u8.to_le_bytes());
        h.update(&(s.len() as u32).to_le_bytes());
        h.update(s.as_bytes());
    } else {
        h.update(&0u8.to_le_bytes());
    }
    let mut sorted_env: Vec<(&str, &str)> =
        env.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    sorted_env.sort_unstable();
    h.update(&(sorted_env.len() as u32).to_le_bytes());
    for (k, v) in sorted_env {
        h.update(&(k.len() as u32).to_le_bytes());
        h.update(k.as_bytes());
        h.update(&(v.len() as u32).to_le_bytes());
        h.update(v.as_bytes());
    }
    h.finalize().to_hex().to_string()
}

fn hash_file_blake3(path: &Path) -> io::Result<[u8; 32]> {
    let mut f = File::open(path)?;
    let mut h = blake3::Hasher::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(*h.finalize().as_bytes())
}

fn atomic_write_file(dest: &Path, bytes: &[u8]) -> io::Result<()> {
    let seq = PM_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = dest.with_extension(format!("tmp.{}.{seq}", std::process::id()));
    fs::write(&tmp, bytes)?;
    #[cfg(not(windows))]
    {
        fs::rename(&tmp, dest)?;
        Ok(())
    }
    #[cfg(windows)]
    {
        if dest.is_file() {
            let _ = fs::remove_file(&tmp);
            return Ok(());
        }
        let mut last_err = None;
        for attempt in 0..8u32 {
            match fs::rename(&tmp, dest) {
                Ok(()) => return Ok(()),
                Err(e)
                    if matches!(
                        e.kind(),
                        io::ErrorKind::PermissionDenied | io::ErrorKind::AlreadyExists
                    ) || matches!(e.raw_os_error(), Some(5 | 32 | 183)) =>
                {
                    if dest.is_file() {
                        let _ = fs::remove_file(&tmp);
                        return Ok(());
                    }
                    last_err = Some(e);
                    std::thread::sleep(Duration::from_millis(2u64 << attempt.min(5)));
                }
                Err(e) => {
                    let _ = fs::remove_file(&tmp);
                    return Err(e);
                }
            }
        }
        let _ = fs::remove_file(&tmp);
        Err(last_err.unwrap_or_else(|| io::Error::other("atomic pm-cache write failed")))
    }
}

// ============================================================================
// FlatTree <-> Subtree Codec (compatible with proc-macro-srv API v0..=v6)
// ============================================================================

pub fn subtree_to_flat_tree(root: &Subtree, version: u32) -> FlatTree {
    let mut subtree_raw: Vec<(u32, u32, u32, u32, u32)> = Vec::new(); // (open, close, kind, lo, hi)
    let mut literal_raw: Vec<(u32, u32, u16, u32)> = Vec::new();
    let mut punct_raw: Vec<(u32, u32, u32)> = Vec::new();
    let mut ident_raw: Vec<(u32, u32, u32)> = Vec::new();
    let mut token_tree: Vec<u32> = Vec::new();
    let mut text: Vec<String> = Vec::new();
    let mut str_map: FxHashMap<String, u32> = FxHashMap::default();

    let mut intern = |s: String| -> u32 {
        if let Some(&idx) = str_map.get(&s) {
            return idx;
        }
        let idx = text.len() as u32;
        str_map.insert(s.clone(), idx);
        text.push(s);
        idx
    };

    let mut work: VecDeque<(usize, &Subtree)> = VecDeque::new();
    let delim_code = |d: DelimiterKind| -> u32 {
        match d {
            DelimiterKind::Invisible => 0,
            DelimiterKind::Parenthesis => 1,
            DelimiterKind::Brace => 2,
            DelimiterKind::Bracket => 3,
        }
    };

    subtree_raw.push((0, 0, delim_code(root.delimiter), !0, !0));
    work.push_back((0, root));

    while let Some((st_idx, st)) = work.pop_front() {
        let first_tt = token_tree.len();
        let n = st.tokens.len();
        token_tree.resize(first_tt + n, !0);
        subtree_raw[st_idx].3 = first_tt as u32;
        subtree_raw[st_idx].4 = (first_tt + n) as u32;

        for (offset, child) in st.tokens.iter().enumerate() {
            let idx_tag = match child {
                TokenTree::Subtree(child_st) => {
                    let idx = subtree_raw.len();
                    subtree_raw.push((0, 0, delim_code(child_st.delimiter), !0, !0));
                    work.push_back((idx, child_st));
                    (idx as u32) << 2
                }
                TokenTree::Leaf(Leaf::Literal(lit)) => {
                    let idx = literal_raw.len() as u32;
                    let (t_idx, suf_idx) = if version >= EXTENDED_LEAF_DATA {
                        let t = intern(lit.text.clone());
                        let s = if lit.suffix.is_empty() {
                            !0
                        } else {
                            intern(lit.suffix.clone())
                        };
                        (t, s)
                    } else {
                        (intern(lit.to_string()), !0)
                    };
                    let kind_code = u16::from_le_bytes(match lit.kind {
                        LitKind::Err => [0, 0],
                        LitKind::Byte => [1, 0],
                        LitKind::Char => [2, 0],
                        LitKind::Integer => [3, 0],
                        LitKind::Float => [4, 0],
                        LitKind::Str => [5, 0],
                        LitKind::StrRaw(r) => [6, r],
                        LitKind::ByteStr => [7, 0],
                        LitKind::ByteStrRaw(r) => [8, r],
                        LitKind::CStr => [9, 0],
                        LitKind::CStrRaw(r) => [10, r],
                    });
                    literal_raw.push((0, t_idx, kind_code, suf_idx));
                    (idx << 2) | 0b01
                }
                TokenTree::Leaf(Leaf::Punct(p)) => {
                    let idx = punct_raw.len() as u32;
                    let sp = match p.spacing {
                        Spacing::Alone => 0,
                        Spacing::Joint => 1,
                    };
                    punct_raw.push((0, p.char as u32, sp));
                    (idx << 2) | 0b10
                }
                TokenTree::Leaf(Leaf::Ident(id)) => {
                    let idx = ident_raw.len() as u32;
                    let t_idx = if version >= EXTENDED_LEAF_DATA {
                        intern(id.text.clone())
                    } else if id.is_raw {
                        intern(format!("r#{}", id.text))
                    } else {
                        intern(id.text.clone())
                    };
                    ident_raw.push((0, t_idx, u32::from(id.is_raw)));
                    (idx << 2) | 0b11
                }
            };
            token_tree[first_tt + offset] = idx_tag;
        }
    }

    let mut subtree = Vec::new();
    for (open, close, kind, lo, hi) in subtree_raw {
        if version >= ENCODE_CLOSE_SPAN_VERSION {
            subtree.extend_from_slice(&[open, close, kind, lo, hi]);
        } else {
            subtree.extend_from_slice(&[open, kind, lo, hi]);
        }
    }

    let mut literal = Vec::new();
    for (id, t_idx, kind, suf) in literal_raw {
        if version >= EXTENDED_LEAF_DATA {
            literal.extend_from_slice(&[id, t_idx, kind as u32, suf]);
        } else {
            literal.extend_from_slice(&[id, t_idx]);
        }
    }

    let mut punct = Vec::new();
    for (id, ch, sp) in punct_raw {
        punct.extend_from_slice(&[id, ch, sp]);
    }

    let mut ident = Vec::new();
    for (id, t_idx, is_raw) in ident_raw {
        if version >= EXTENDED_LEAF_DATA {
            ident.extend_from_slice(&[id, t_idx, is_raw]);
        } else {
            ident.extend_from_slice(&[id, t_idx]);
        }
    }

    FlatTree {
        subtree,
        literal,
        punct,
        ident,
        token_tree,
        text,
    }
}

pub fn flat_tree_to_subtree(flat: FlatTree, version: u32) -> Subtree {
    let decode_delim = |k: u32| -> DelimiterKind {
        match k {
            1 => DelimiterKind::Parenthesis,
            2 => DelimiterKind::Brace,
            3 => DelimiterKind::Bracket,
            _ => DelimiterKind::Invisible,
        }
    };

    let subtrees: Vec<(DelimiterKind, usize, usize)> = if version >= ENCODE_CLOSE_SPAN_VERSION {
        flat.subtree
            .as_chunks::<5>()
            .0
            .iter()
            .map(|c| (decode_delim(c[2]), c[3] as usize, c[4] as usize))
            .collect()
    } else {
        flat.subtree
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| (decode_delim(c[1]), c[2] as usize, c[3] as usize))
            .collect()
    };

    if subtrees.is_empty() {
        return Subtree {
            delimiter: DelimiterKind::Invisible,
            tokens: Vec::new(),
        };
    }

    let lit_stride = if version >= EXTENDED_LEAF_DATA { 4 } else { 2 };
    let ident_stride = if version >= EXTENDED_LEAF_DATA { 3 } else { 2 };

    let mut built: Vec<Option<Subtree>> = (0..subtrees.len()).map(|_| None).collect();
    for i in (0..subtrees.len()).rev() {
        let (delim, lo, hi) = subtrees[i];
        let hi = hi.min(flat.token_tree.len());
        let lo = lo.min(hi);
        let mut tokens = Vec::with_capacity(hi - lo);
        for &idx_tag in &flat.token_tree[lo..hi] {
            let tag = idx_tag & 0b11;
            let idx = (idx_tag >> 2) as usize;
            match tag {
                0b00 => {
                    if let Some(Some(child_st)) = built.get_mut(idx).map(Option::take) {
                        tokens.push(TokenTree::Subtree(child_st));
                    }
                }
                0b01 => {
                    let base = idx * lit_stride;
                    if base + lit_stride <= flat.literal.len() {
                        let text_idx = flat.literal[base + 1] as usize;
                        let raw_text = flat.text.get(text_idx).map(String::as_str).unwrap_or("");
                        let lit = if version >= EXTENDED_LEAF_DATA {
                            let kind_u16 = flat.literal[base + 2] as u16;
                            let suf_idx = flat.literal[base + 3];
                            let suffix = if suf_idx != !0 {
                                flat.text.get(suf_idx as usize).cloned().unwrap_or_default()
                            } else {
                                String::new()
                            };
                            let kind = match kind_u16.to_le_bytes() {
                                [1, _] => LitKind::Byte,
                                [2, _] => LitKind::Char,
                                [3, _] => LitKind::Integer,
                                [4, _] => LitKind::Float,
                                [5, _] => LitKind::Str,
                                [6, r] => LitKind::StrRaw(r),
                                [7, _] => LitKind::ByteStr,
                                [8, r] => LitKind::ByteStrRaw(r),
                                [9, _] => LitKind::CStr,
                                [10, r] => LitKind::CStrRaw(r),
                                _ => LitKind::Err,
                            };
                            Literal {
                                text: raw_text.to_owned(),
                                kind,
                                suffix,
                            }
                        } else {
                            Literal::from_raw_str(raw_text)
                        };
                        tokens.push(TokenTree::Leaf(Leaf::Literal(lit)));
                    }
                }
                0b10 => {
                    let base = idx * 3;
                    if base + 3 <= flat.punct.len()
                        && let Some(ch) = char::from_u32(flat.punct[base + 1])
                    {
                        let spacing = if flat.punct[base + 2] == 1 {
                            Spacing::Joint
                        } else {
                            Spacing::Alone
                        };
                        tokens.push(TokenTree::Leaf(Leaf::Punct(Punct { char: ch, spacing })));
                    }
                }
                0b11 => {
                    let base = idx * ident_stride;
                    if base + ident_stride <= flat.ident.len() {
                        let text_idx = flat.ident[base + 1] as usize;
                        let raw_text = flat.text.get(text_idx).map(String::as_str).unwrap_or("");
                        let (is_raw, text) = if version >= EXTENDED_LEAF_DATA {
                            (flat.ident[base + 2] == 1, raw_text.to_owned())
                        } else if let Some(rest) = raw_text.strip_prefix("r#") {
                            (true, rest.to_owned())
                        } else {
                            (false, raw_text.to_owned())
                        };
                        tokens.push(TokenTree::Leaf(Leaf::Ident(Ident { text, is_raw })));
                    }
                }
                _ => {}
            }
        }
        built[i] = Some(Subtree {
            delimiter: delim,
            tokens,
        });
    }

    built[0].take().unwrap_or(Subtree {
        delimiter: DelimiterKind::Invisible,
        tokens: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_bufread_enforces_max_response_bytes_and_handles_split_lines() {
        let mut cursor = io::Cursor::new(b"{\"ApiVersionCheck\":5}\n{\"second\":true}\n".to_vec());
        assert_eq!(
            read_line_bounded_bufread(&mut cursor, 64).unwrap(),
            Some("{\"ApiVersionCheck\":5}".to_owned())
        );
        assert_eq!(
            read_line_bounded_bufread(&mut cursor, 64).unwrap(),
            Some("{\"second\":true}".to_owned())
        );
        assert_eq!(read_line_bounded_bufread(&mut cursor, 64).unwrap(), None);

        // Oversized line (with and without newline) must fail with InvalidData.
        let mut big_with_nl = io::Cursor::new(format!("{}\n", "x".repeat(128)).into_bytes());
        let err = read_line_bounded_bufread(&mut big_with_nl, 64).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);

        let mut big_no_nl = io::Cursor::new(vec![b'a'; 128]);
        let err2 = read_line_bounded_bufread(&mut big_no_nl, 64).unwrap_err();
        assert_eq!(err2.kind(), io::ErrorKind::InvalidData);
    }

    #[cfg(unix)]
    #[test]
    fn unix_ipc_reader_enforces_whole_response_deadline_and_size_limit() {
        use std::os::unix::net::UnixStream;

        // 1. Partial stalled response: writer sends opening bytes without `\n` and stalls.
        //    Whole-response deadline must fire cleanly instead of blocking forever.
        let (mut reader, mut writer) = UnixStream::pair().unwrap();
        writer.write_all(b"{\"ApiVersionCheck\":").unwrap();
        writer.flush().unwrap();
        let mut pending = Vec::new();
        let start = Instant::now();
        let err = read_line_bounded_unix(
            &mut reader,
            &mut pending,
            start + Duration::from_millis(80),
            1024,
        )
        .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::TimedOut);
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "partial response stall must terminate at deadline"
        );
        drop(writer);

        // 2. Multi-chunk valid response + coalesced follow-up response.
        let (mut reader2, mut writer2) = UnixStream::pair().unwrap();
        let handle = std::thread::spawn(move || {
            writer2.write_all(b"{\"Api").unwrap();
            writer2.flush().unwrap();
            std::thread::sleep(Duration::from_millis(20));
            writer2
                .write_all(b"VersionCheck\":5}\n{\"ApiVersionCheck\":6}\n")
                .unwrap();
            writer2.flush().unwrap();
        });
        let mut pending2 = Vec::new();
        let line1 = read_line_bounded_unix(
            &mut reader2,
            &mut pending2,
            Instant::now() + Duration::from_secs(2),
            1024,
        )
        .unwrap();
        assert_eq!(line1, "{\"ApiVersionCheck\":5}");
        let line2 = read_line_bounded_unix(
            &mut reader2,
            &mut pending2,
            Instant::now() + Duration::from_secs(2),
            1024,
        )
        .unwrap();
        assert_eq!(line2, "{\"ApiVersionCheck\":6}");
        handle.join().unwrap();

        // 3. Oversized streaming response without newline must fail immediately with InvalidData.
        let (mut reader3, mut writer3) = UnixStream::pair().unwrap();
        writer3.write_all(&vec![b'z'; 256]).unwrap();
        writer3.flush().unwrap();
        let mut pending3 = Vec::new();
        let err3 = read_line_bounded_unix(
            &mut reader3,
            &mut pending3,
            Instant::now() + Duration::from_secs(2),
            64,
        )
        .unwrap_err();
        assert_eq!(err3.kind(), io::ErrorKind::InvalidData);
        assert_eq!(pending3.capacity(), 0);

        // 4. Exact `max_bytes` payload + `\n` succeeds, and large drained pending buffers release capacity.
        let (mut reader4, mut writer4) = UnixStream::pair().unwrap();
        let big_payload_len = 128 * 1024;
        let handle4 = std::thread::spawn(move || {
            let mut payload = vec![b'a'; big_payload_len];
            payload.push(b'\n');
            writer4.write_all(&payload).unwrap();
            writer4.flush().unwrap();
        });
        let mut pending4 = Vec::new();
        let got_big = read_line_bounded_unix(
            &mut reader4,
            &mut pending4,
            Instant::now() + Duration::from_secs(2),
            big_payload_len,
        )
        .unwrap();
        assert_eq!(got_big.len(), big_payload_len);
        assert!(
            pending4.is_empty() && pending4.capacity() <= 64 * 1024,
            "large pending stdout buffer must shrink after draining"
        );
        handle4.join().unwrap();
    }
}
