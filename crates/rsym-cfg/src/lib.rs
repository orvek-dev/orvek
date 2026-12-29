//! Rust `#[cfg(...)]` expression parser and evaluator.
//!
//! Supports full Rust cfg grammar:
//! - bare atoms: `unix`, `windows`, `test`, `debug_assertions`, `doctest`
//! - key-value atoms: `feature = "rt"`, `target_os = "macos"`, `target_arch = "aarch64"`
//! - boolean combinators: `all(...)`, `any(...)`, `not(...)`
//! - raw attributes like `#[cfg(...)]` or `cfg(...)` or `cfg_attr(cond, ...)` (extracts `cond`)
//! - host toolchain discovery via `rustc --print cfg`

use std::ffi::OsStr;
use std::path::Path;
use std::process::Command;

use rustc_hash::{FxHashMap, FxHashSet};

/// Parsed Rust `#[cfg(...)]` expression AST.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CfgExpr {
    /// Always true (e.g. empty cfg or unparseable permissive fallback).
    True,
    /// Always false.
    False,
    /// Bare predicate like `unix`, `test`, `debug_assertions`.
    Atom(String),
    /// Key-value predicate like `feature = "full"`, `target_os = "macos"`.
    KeyValue { key: String, value: String },
    /// `all(e1, e2, ...)` — empty `all()` is `true` per Rust reference.
    All(Vec<CfgExpr>),
    /// `any(e1, e2, ...)` — empty `any()` is `false` per Rust reference.
    Any(Vec<CfgExpr>),
    /// `not(e)`
    Not(Box<CfgExpr>),
}

/// Active `cfg` environment for a single crate (target triple atoms + Cargo features).
#[derive(Debug, Clone, Default)]
pub struct CfgOptions {
    atoms: FxHashSet<String>,
    key_values: FxHashMap<String, FxHashSet<String>>,
}

impl CfgOptions {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert_atom(&mut self, atom: impl Into<String>) {
        self.atoms.insert(atom.into());
    }

    pub fn insert_key_value(&mut self, key: impl Into<String>, value: impl Into<String>) {
        self.key_values
            .entry(key.into())
            .or_default()
            .insert(value.into());
    }

    pub fn insert_feature(&mut self, feat: impl Into<String>) {
        self.insert_key_value("feature", feat);
    }

    pub fn has_atom(&self, atom: &str) -> bool {
        self.atoms.contains(atom)
    }

    pub fn has_key_value(&self, key: &str, value: &str) -> bool {
        self.key_values
            .get(key)
            .is_some_and(|vals| vals.contains(value))
    }

    /// Populate from `rustc --print cfg` output (one entry per line, e.g. `unix` or `target_os="macos"`).
    pub fn from_rustc_print_cfg(output: &str) -> Self {
        let mut opts = Self::new();
        for raw_line in output.lines() {
            let line = raw_line.trim();
            if line.is_empty() {
                continue;
            }
            if let Some((k, v)) = line.split_once('=') {
                let key = k.trim();
                let val = unquote(v.trim());
                opts.insert_key_value(key, val);
            } else {
                opts.insert_atom(line);
            }
        }
        // Standard dev profile defaults for navigation (enable debug_assertions, disable doctest).
        opts.insert_atom("debug_assertions");
        // In Rust 1.99+ `core::sync::atomic`, `AtomicBool` and integer atomics are gated on
        // `#[cfg(target_has_atomic_load_store = "8" | ...)]`, which `rustc --print cfg` omits
        // without `-Z unstable-options`. Any width with full `target_has_atomic` always supports
        // `target_has_atomic_load_store` (and `target_has_atomic_equal_alignment`).
        if let Some(widths) = opts.key_values.get("target_has_atomic").cloned() {
            opts.insert_atom("target_has_atomic");
            opts.insert_atom("target_has_atomic_load_store");
            for w in widths {
                opts.insert_key_value("target_has_atomic_load_store", w.clone());
                opts.insert_key_value("target_has_atomic_equal_alignment", w);
            }
        }
        opts
    }

    /// Probe raw `rustc --print cfg [--target <triple>]` text using an explicit compiler binary
    /// and optional working directory (so `rust-toolchain[.toml]` / rustup directory overrides
    /// are resolved relative to the workspace manifest directory, not the caller's cwd).
    /// Disables rustup auto-installation so probing never triggers network downloads.
    pub fn detect_target_raw_in(
        rustc_bin: Option<&OsStr>,
        target: Option<&str>,
        cwd: Option<&Path>,
    ) -> Option<String> {
        let bin = rustc_bin.unwrap_or_else(|| OsStr::new("rustc"));
        let mut cmd = Command::new(bin);
        cmd.env("RUSTUP_AUTO_INSTALL", "0").args(["--print", "cfg"]);
        if let Some(dir) = cwd
            && dir.is_dir()
        {
            cmd.current_dir(dir);
        }
        if let Some(triple) = target.map(str::trim).filter(|s| !s.is_empty()) {
            cmd.args(["--target", triple]);
        }
        let out = cmd.output().ok()?;
        if out.status.success() {
            Some(String::from_utf8_lossy(&out.stdout).into_owned())
        } else {
            None
        }
    }

    /// Probe raw `rustc --print cfg [--target <triple>]` text (for caching in discardable `.rsym/plan.json`).
    /// Disables rustup auto-installation so probing never triggers network downloads.
    pub fn detect_target_raw(rustc_bin: Option<&str>, target: Option<&str>) -> Option<String> {
        Self::detect_target_raw_in(rustc_bin.map(OsStr::new), target, None)
    }

    /// Probe raw host `rustc --print cfg` text (for caching in discardable `.rsym/plan.json`).
    /// Disables rustup auto-installation so probing never triggers network downloads.
    pub fn detect_host_raw(rustc_bin: Option<&str>) -> Option<String> {
        Self::detect_target_raw(rustc_bin, None)
    }

    /// Probe active host `rustc --print cfg` once (falls back to compile-time host target if rustc fails).
    pub fn detect_host(rustc_bin: Option<&str>) -> Self {
        if let Some(text) = Self::detect_host_raw(rustc_bin) {
            return Self::from_rustc_print_cfg(&text);
        }
        Self::host_fallback()
    }

    /// Synthesize basic target cfg predicates from a target triple when `rustc --print cfg --target`
    /// is unavailable (avoids silently falling back to the wrong host OS/arch!).
    pub fn target_fallback(triple: &str) -> Self {
        let mut opts = Self::new();
        opts.insert_atom("debug_assertions");
        let parts: Vec<&str> = triple.split('-').collect();
        if let Some(&arch) = parts.first()
            && !arch.is_empty()
        {
            opts.insert_key_value("target_arch", arch);
            let ptr_w = if arch.contains("64") { "64" } else { "32" };
            opts.insert_key_value("target_pointer_width", ptr_w);
        }
        if triple.contains("windows") {
            opts.insert_atom("windows");
            opts.insert_key_value("target_family", "windows");
            opts.insert_key_value("target_os", "windows");
            opts.insert_key_value("target_vendor", "pc");
        } else if triple.contains("linux") {
            opts.insert_atom("unix");
            opts.insert_key_value("target_family", "unix");
            opts.insert_key_value("target_os", "linux");
            opts.insert_key_value("target_vendor", "unknown");
        } else if triple.contains("darwin") || triple.contains("apple") {
            opts.insert_atom("unix");
            opts.insert_key_value("target_family", "unix");
            opts.insert_key_value("target_os", "macos");
            opts.insert_key_value("target_vendor", "apple");
        } else if triple.contains("freebsd") {
            opts.insert_atom("unix");
            opts.insert_key_value("target_family", "unix");
            opts.insert_key_value("target_os", "freebsd");
            opts.insert_key_value("target_vendor", "unknown");
        }
        if triple.ends_with("gnu") {
            opts.insert_key_value("target_env", "gnu");
        } else if triple.ends_with("musl") {
            opts.insert_key_value("target_env", "musl");
        } else if triple.ends_with("msvc") {
            opts.insert_key_value("target_env", "msvc");
        }
        opts.insert_key_value("target_endian", "little");
        opts
    }

    /// Compile-time fallback matching the host platform if `rustc` cannot be spawned.
    pub fn host_fallback() -> Self {
        let mut opts = Self::new();
        opts.insert_atom("debug_assertions");
        if cfg!(unix) {
            opts.insert_atom("unix");
            opts.insert_key_value("target_family", "unix");
        }
        if cfg!(windows) {
            opts.insert_atom("windows");
            opts.insert_key_value("target_family", "windows");
        }
        opts.insert_key_value("target_os", std::env::consts::OS);
        opts.insert_key_value("target_arch", std::env::consts::ARCH);
        if cfg!(target_vendor = "apple") {
            opts.insert_key_value("target_vendor", "apple");
        } else if cfg!(target_vendor = "pc") {
            opts.insert_key_value("target_vendor", "pc");
        } else if cfg!(target_vendor = "unknown") {
            opts.insert_key_value("target_vendor", "unknown");
        }
        opts.insert_key_value(
            "target_pointer_width",
            if cfg!(target_pointer_width = "64") {
                "64"
            } else {
                "32"
            },
        );
        opts.insert_key_value(
            "target_endian",
            if cfg!(target_endian = "little") {
                "little"
            } else {
                "big"
            },
        );
        opts
    }

    /// Clone host options and add crate-specific Cargo features (+ optional `test` cfg for workspace crates).
    pub fn with_crate_features<'a>(
        &self,
        features: impl IntoIterator<Item = &'a str>,
        enable_test: bool,
    ) -> Self {
        let mut out = self.clone();
        for f in features {
            out.insert_feature(f);
        }
        if enable_test {
            out.insert_atom("test");
        }
        out
    }

    /// Evaluate a parsed `CfgExpr`.
    pub fn eval(&self, expr: &CfgExpr) -> bool {
        self.eval_with_extra_features(expr, &[], false)
    }

    /// Evaluate a parsed `CfgExpr` with additional per-crate Cargo features and optional `test` atom
    /// (zero cloning of the base `CfgOptions`).
    pub fn eval_with_extra_features(
        &self,
        expr: &CfgExpr,
        extra_features: &[String],
        enable_test: bool,
    ) -> bool {
        match expr {
            CfgExpr::True => true,
            CfgExpr::False => false,
            CfgExpr::Atom(a) => (enable_test && a == "test") || self.has_atom(a),
            CfgExpr::KeyValue { key, value } => {
                if key == "feature" && extra_features.iter().any(|f| f == value) {
                    return true;
                }
                self.has_key_value(key, value)
            }
            CfgExpr::All(list) => list
                .iter()
                .all(|e| self.eval_with_extra_features(e, extra_features, enable_test)),
            CfgExpr::Any(list) => list
                .iter()
                .any(|e| self.eval_with_extra_features(e, extra_features, enable_test)),
            CfgExpr::Not(inner) => {
                !self.eval_with_extra_features(inner, extra_features, enable_test)
            }
        }
    }

    /// Parse and evaluate a raw cfg string (including `;`-joined stacked cfgs) against `self`
    /// plus per-crate `extra_features` and `enable_test` without cloning `CfgOptions`.
    pub fn eval_str_with_extra_features(
        &self,
        raw: &str,
        extra_features: &[String],
        enable_test: bool,
    ) -> bool {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return true;
        }
        for part in split_top_level_semicolons(trimmed) {
            let expr = parse_cfg(part);
            if !self.eval_with_extra_features(&expr, extra_features, enable_test) {
                return false;
            }
        }
        true
    }

    /// Three-valued partial evaluation for pre-index (cold) state where full `rustc --print cfg`
    /// atoms (`target_has_atomic`, `target_feature`) and Cargo resolved features are not yet known.
    ///
    /// Returns `Some(true)` / `Some(false)` for definitively known platform predicates
    /// (`unix`, `windows`, `target_os`, `target_arch`, `target_family`, `target_vendor`,
    /// `target_pointer_width`, `target_endian`, `target_env` when known, `debug_assertions`,
    /// `test`, `doctest`), and `None` for unresolved predicates (`feature` not explicitly set,
    /// `target_has_atomic`, `target_feature`, custom cfgs).
    pub fn eval_partial(&self, expr: &CfgExpr) -> Option<bool> {
        match expr {
            CfgExpr::True => Some(true),
            CfgExpr::False => Some(false),
            CfgExpr::Atom(a) => {
                if self.has_atom(a) {
                    Some(true)
                } else if matches!(
                    a.as_str(),
                    "unix" | "windows" | "test" | "debug_assertions" | "doctest"
                ) {
                    Some(false)
                } else {
                    None
                }
            }
            CfgExpr::KeyValue { key, value } => {
                if self.has_key_value(key, value) {
                    Some(true)
                } else if matches!(
                    key.as_str(),
                    "target_os"
                        | "target_arch"
                        | "target_family"
                        | "target_vendor"
                        | "target_pointer_width"
                        | "target_endian"
                        | "target_env"
                ) && self.key_values.contains_key(key)
                {
                    Some(false)
                } else {
                    None
                }
            }
            CfgExpr::All(list) => {
                let mut all_true = true;
                for e in list {
                    match self.eval_partial(e) {
                        Some(false) => return Some(false),
                        Some(true) => {}
                        None => all_true = false,
                    }
                }
                if all_true { Some(true) } else { None }
            }
            CfgExpr::Any(list) => {
                let mut all_false = true;
                for e in list {
                    match self.eval_partial(e) {
                        Some(true) => return Some(true),
                        Some(false) => {}
                        None => all_false = false,
                    }
                }
                if all_false { Some(false) } else { None }
            }
            CfgExpr::Not(inner) => self.eval_partial(inner).map(|b| !b),
        }
    }

    /// Cold (pre-index) active predicate: hides items proved inactive (`Some(false)`), while
    /// preserving undetermined items (`None`, e.g. Cargo default/implied features or
    /// `target_has_atomic`) until indexing finishes.
    pub fn eval_str_cold_active(&self, raw: &str) -> bool {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return true;
        }
        for part in split_top_level_semicolons(trimmed) {
            let expr = parse_cfg(part);
            if self.eval_partial(&expr) == Some(false) {
                return false;
            }
        }
        true
    }

    /// Parse and evaluate a raw cfg string (supports `#[cfg(...)]`, `cfg(...)`, or bare inner expression).
    /// Multiple combined cfg strings separated by `;` (from stacked `#[cfg(...)]` attributes) are AND-ed.
    pub fn eval_str(&self, raw: &str) -> bool {
        self.eval_str_with_extra_features(raw, &[], false)
    }
}

/// Check whether two raw cfg strings (including `;`-joined stacked cfgs) parse to identical
/// `CfgExpr` sequences regardless of formatting/whitespace (e.g. `feature="foo"` vs `feature = "foo"`).
pub fn cfg_strs_equivalent(a: &str, b: &str) -> bool {
    let pa = split_top_level_semicolons(a.trim());
    let pb = split_top_level_semicolons(b.trim());
    pa.len() == pb.len()
        && pa
            .iter()
            .zip(pb.iter())
            .all(|(sa, sb)| parse_cfg(sa) == parse_cfg(sb))
}

/// Evaluate a raw cfg string statically when its truth value does not depend on any target/feature
/// atoms (e.g. `all()` -> `Some(true)`, `any()` -> `Some(false)`, `not(any())` -> `Some(true)`).
/// Returns `None` if evaluation depends on platform/feature predicates.
pub fn eval_cfg_str_const(raw: &str) -> Option<bool> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Some(true);
    }
    let mut all_known_true = true;
    for part in split_top_level_semicolons(trimmed) {
        match parse_cfg(part).eval_const() {
            Some(false) => return Some(false),
            Some(true) => {}
            None => all_known_true = false,
        }
    }
    if all_known_true { Some(true) } else { None }
}

/// Returns `true` iff a raw `;`-joined stacked cfg string can ONLY be satisfied under
/// `cfg(doc)` / `cfg(doctest)` (e.g. `doc`, `all(doc, not(target_arch = "wasm32"))`,
/// `doc; not(any(...))`). Returns `false` for `not(doc)` or `any(doc, unix)`.
pub fn cfg_str_is_doc_only(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return false;
    }
    split_top_level_semicolons(trimmed)
        .into_iter()
        .any(|part| parse_cfg(part).is_doc_only())
}

impl CfgExpr {
    /// Returns `true` iff this `#[cfg(...)]` expression evaluates to `false` whenever
    /// `doc` and `doctest` are disabled (independent of all other target/feature flags).
    pub fn is_doc_only(&self) -> bool {
        fn eval_no_doc(expr: &CfgExpr) -> Option<bool> {
            match expr {
                CfgExpr::True => Some(true),
                CfgExpr::False => Some(false),
                CfgExpr::Atom(a) if matches!(a.as_str(), "doc" | "doctest") => Some(false),
                CfgExpr::Atom(_) | CfgExpr::KeyValue { .. } => None,
                CfgExpr::All(list) => {
                    let mut all_true = true;
                    for e in list {
                        match eval_no_doc(e) {
                            Some(false) => return Some(false),
                            Some(true) => {}
                            None => all_true = false,
                        }
                    }
                    all_true.then_some(true)
                }
                CfgExpr::Any(list) => {
                    let mut all_false = true;
                    for e in list {
                        match eval_no_doc(e) {
                            Some(true) => return Some(true),
                            Some(false) => {}
                            None => all_false = false,
                        }
                    }
                    all_false.then_some(false)
                }
                CfgExpr::Not(inner) => eval_no_doc(inner).map(|b| !b),
            }
        }
        eval_no_doc(self) == Some(false)
    }

    /// Statically evaluate expressions whose result is independent of target/feature flags.
    pub fn eval_const(&self) -> Option<bool> {
        match self {
            CfgExpr::True => Some(true),
            CfgExpr::False => Some(false),
            CfgExpr::Atom(_) | CfgExpr::KeyValue { .. } => None,
            CfgExpr::All(list) => {
                let mut all_true = true;
                for e in list {
                    match e.eval_const() {
                        Some(false) => return Some(false),
                        Some(true) => {}
                        None => all_true = false,
                    }
                }
                if all_true { Some(true) } else { None }
            }
            CfgExpr::Any(list) => {
                let mut all_false = true;
                for e in list {
                    match e.eval_const() {
                        Some(true) => return Some(true),
                        Some(false) => {}
                        None => all_false = false,
                    }
                }
                if all_false { Some(false) } else { None }
            }
            CfgExpr::Not(inner) => inner.eval_const().map(|b| !b),
        }
    }
}

/// Split by `;` outside quotes and parentheses.
pub fn split_top_level_semicolons(s: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let bytes = s.as_bytes();
    let mut depth = 0i32;
    let mut in_str = false;
    let mut escaped = false;
    let mut start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        if in_str {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'(' => depth += 1,
            b')' => depth = (depth - 1).max(0),
            b';' if depth == 0 => {
                let seg = s[start..i].trim();
                if !seg.is_empty() {
                    parts.push(seg);
                }
                start = i + 1;
            }
            _ => {}
        }
    }
    let tail = s[start..].trim();
    if !tail.is_empty() {
        parts.push(tail);
    }
    parts
}

/// Parse a `#[cfg(...)]`, `cfg(...)`, or inner cfg expression into `CfgExpr`.
pub fn parse_cfg(raw: &str) -> CfgExpr {
    let mut s = raw.trim();
    if s.is_empty() {
        return CfgExpr::True;
    }
    // Strip optional outer `#[...]` or `#![...]`
    if let Some(rest) = s.strip_prefix("#![") {
        s = rest.strip_suffix(']').unwrap_or(rest).trim();
    } else if let Some(rest) = s.strip_prefix("#[") {
        s = rest.strip_suffix(']').unwrap_or(rest).trim();
    }
    // Strip optional `cfg(...)`
    if let Some(rest) = s.strip_prefix("cfg") {
        let rest = rest.trim_start();
        if let Some(inner) = rest.strip_prefix('(').and_then(|r| r.strip_suffix(')')) {
            s = inner.trim();
        }
    }
    let tokens = tokenize(s);
    if tokens.is_empty() {
        return CfgExpr::True;
    }
    let mut parser = Parser {
        tokens: &tokens,
        pos: 0,
    };
    parser.parse_expr().unwrap_or(CfgExpr::True)
}

fn unquote(s: &str) -> String {
    let s = s.trim();
    if s.len() >= 2 && s.starts_with('"') && s.ends_with('"') {
        let inner = &s[1..s.len() - 1];
        let mut out = String::with_capacity(inner.len());
        let mut chars = inner.chars();
        while let Some(c) = chars.next() {
            if c == '\\' {
                if let Some(next) = chars.next() {
                    out.push(next);
                }
            } else {
                out.push(c);
            }
        }
        out
    } else {
        s.to_owned()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Tok {
    Ident(String),
    Str(String),
    LParen,
    RParen,
    Eq,
    Comma,
}

fn tokenize(s: &str) -> Vec<Tok> {
    let mut toks = Vec::new();
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        match b {
            b'(' => {
                toks.push(Tok::LParen);
                i += 1;
            }
            b')' => {
                toks.push(Tok::RParen);
                i += 1;
            }
            b'=' => {
                toks.push(Tok::Eq);
                i += 1;
            }
            b',' => {
                toks.push(Tok::Comma);
                i += 1;
            }
            b'"' => {
                let start = i;
                i += 1;
                let mut esc = false;
                while i < bytes.len() {
                    let c = bytes[i];
                    i += 1;
                    if esc {
                        esc = false;
                    } else if c == b'\\' {
                        esc = true;
                    } else if c == b'"' {
                        break;
                    }
                }
                toks.push(Tok::Str(unquote(&s[start..i])));
            }
            _ if b.is_ascii_alphabetic() || b == b'_' => {
                let start = i;
                i += 1;
                while i < bytes.len()
                    && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'-')
                {
                    i += 1;
                }
                toks.push(Tok::Ident(s[start..i].to_owned()));
            }
            _ => {
                i += 1;
            }
        }
    }
    toks
}

struct Parser<'a> {
    tokens: &'a [Tok],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<&'a Tok> {
        self.tokens.get(self.pos)
    }

    fn bump(&mut self) -> Option<&'a Tok> {
        let t = self.tokens.get(self.pos);
        if t.is_some() {
            self.pos += 1;
        }
        t
    }

    fn parse_expr(&mut self) -> Option<CfgExpr> {
        let ident = match self.bump()? {
            Tok::Ident(id) => id.as_str(),
            _ => return None,
        };
        match self.peek() {
            Some(Tok::LParen) => {
                self.bump();
                let mut args = Vec::new();
                while let Some(t) = self.peek() {
                    if *t == Tok::RParen {
                        self.bump();
                        break;
                    }
                    if *t == Tok::Comma {
                        self.bump();
                        continue;
                    }
                    if let Some(sub) = self.parse_expr() {
                        args.push(sub);
                    } else {
                        // Skip unexpected token to prevent infinite loop.
                        self.bump();
                    }
                }
                match ident {
                    "all" => Some(CfgExpr::All(args)),
                    "any" => Some(CfgExpr::Any(args)),
                    "not" => {
                        let inner = args.into_iter().next().unwrap_or(CfgExpr::False);
                        Some(CfgExpr::Not(Box::new(inner)))
                    }
                    _ => Some(CfgExpr::True),
                }
            }
            Some(Tok::Eq) => {
                self.bump();
                let val = match self.bump() {
                    Some(Tok::Str(v)) | Some(Tok::Ident(v)) => v.clone(),
                    _ => String::new(),
                };
                Some(CfgExpr::KeyValue {
                    key: ident.to_owned(),
                    value: val,
                })
            }
            _ => match ident {
                "true" => Some(CfgExpr::True),
                "false" => Some(CfgExpr::False),
                _ => Some(CfgExpr::Atom(ident.to_owned())),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eval_complex_cfg_expressions() {
        let sample_rustc = r#"
debug_assertions
target_arch="aarch64"
target_endian="little"
target_env=""
target_family="unix"
target_os="macos"
target_pointer_width="64"
target_vendor="apple"
unix
"#;
        let base = CfgOptions::from_rustc_print_cfg(sample_rustc);
        let opts = base.with_crate_features(["rt", "macros", "net"], false);

        assert!(opts.eval_str("unix"));
        assert!(!opts.eval_str("windows"));
        assert!(opts.eval_str(r#"#[cfg(all(unix, target_os = "macos", not(feature = "wasm")))]"#));
        assert!(opts.eval_str(r#"cfg(any(feature = "rt", feature = "full"))"#));
        assert!(!opts.eval_str(r#"all(feature = "rt", feature = "fs")"#));
        assert!(!opts.eval_str("test"));
        assert!(opts.eval_str("all()"));
        assert!(!opts.eval_str("any()"));
        assert!(opts.eval_str(r#"unix; feature = "net""#));
        assert!(!opts.eval_str(r#"unix; feature = "missing""#));
    }

    #[test]
    fn partial_cold_eval_extra_features_and_cfg_equivalence() {
        let linux_cold = CfgOptions::target_fallback("x86_64-unknown-linux-gnu");
        // Known platform atoms evaluate definitively
        assert!(linux_cold.eval_str_cold_active(r#"target_os = "linux""#));
        assert!(!linux_cold.eval_str_cold_active(r#"target_os = "macos""#));
        assert!(!linux_cold.eval_str_cold_active(r#"target_vendor = "apple""#));
        assert!(!linux_cold.eval_str_cold_active("windows"));
        assert!(!linux_cold.eval_str_cold_active("any(not(unix), windows)"));
        assert!(linux_cold.eval_str_cold_active("any(not(windows), windows)"));
        // Undetermined atoms/features are kept in cold state rather than dropped
        assert!(linux_cold.eval_str_cold_active(r#"target_has_atomic = "64""#));
        assert!(linux_cold.eval_str_cold_active(r#"feature = "default_or_implied""#));
        assert!(!linux_cold.eval_str_cold_active(r#"all(windows, feature = "foo")"#));

        // Zero-clone extra features evaluator
        let feats = vec!["foo".to_owned(), "bar".to_owned()];
        assert!(linux_cold.eval_str_with_extra_features(
            r#"all(unix, feature = "bar")"#,
            &feats,
            true
        ));
        assert!(!linux_cold.eval_str_with_extra_features(r#"feature = "extra""#, &feats, true));
        assert!(linux_cold.eval_str_with_extra_features("test", &feats, true));
        assert!(!linux_cold.eval_str_with_extra_features("test", &feats, false));

        // Formatting-insensitive cfg AST equivalence
        assert!(cfg_strs_equivalent(
            r#"feature="foo""#,
            r#"feature = "foo""#
        ));
        assert!(cfg_strs_equivalent(
            r#"all(unix,feature="bar")"#,
            r#"all(unix, feature = "bar")"#
        ));
        assert!(!cfg_strs_equivalent(r#"feature="foo""#, r#"feature="bar""#));
    }

    #[test]
    fn rustc_print_cfg_derives_target_has_atomic_load_store() {
        let sample = r#"
target_arch="aarch64"
target_has_atomic="8"
target_has_atomic="ptr"
target_os="macos"
unix
"#;
        let opts = CfgOptions::from_rustc_print_cfg(sample);
        assert!(opts.eval_str(r#"target_has_atomic = "8""#));
        assert!(opts.eval_str(r#"target_has_atomic_load_store = "8""#));
        assert!(opts.eval_str(r#"target_has_atomic_load_store = "ptr""#));
        assert!(opts.eval_str("target_has_atomic_load_store"));
        assert!(!opts.eval_str(r#"target_has_atomic_load_store = "128""#));
    }
}
