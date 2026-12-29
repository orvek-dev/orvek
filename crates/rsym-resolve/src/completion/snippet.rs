//! Signature parameter filtering, call/record snippets, and macro label formatting.

use super::*;

/// Strip leading `#[...]` attributes (such as stdlib `#[stable(...)]`) from a signature fragment.
pub(crate) fn strip_leading_rust_attrs(mut s: &str) -> &str {
    loop {
        s = s.trim_start();
        if !s.starts_with("#[") {
            return s;
        }
        let Some(close) = crate::text_scan::find_matching_delim_byte(
            s.as_bytes(),
            1,
            b'[',
            b']',
            false,
            true,
            usize::MAX,
        ) else {
            return s;
        };
        s = &s[close + 1..];
    }
}

pub(super) fn split_top_level_commas(s: &str) -> Vec<&str> {
    crate::text_scan::split_top_level_byte(
        s,
        b',',
        crate::text_scan::TopLevelScanOpts {
            track_angles: true,
            skip_arrows: true,
            trim_non_empty: true,
            ..Default::default()
        },
    )
}

pub(super) fn is_self_param_fragment(param: &str) -> bool {
    let p = strip_leading_rust_attrs(param).trim();
    if p == "self" || p == "mut self" || p.starts_with("self:") || p.starts_with("mut self:") {
        return true;
    }
    if let Some(after_amp) = p.strip_prefix('&') {
        let mut r = after_amp.trim_start();
        if r.starts_with('\'') {
            r = r
                .trim_start_matches(|c: char| c == '\'' || c.is_ascii_alphanumeric() || c == '_')
                .trim_start();
        }
        if let Some(after_mut) = r.strip_prefix("mut")
            && after_mut.starts_with(char::is_whitespace)
        {
            r = after_mut.trim_start();
        }
        return r == "self" || r.starts_with("self:");
    }
    false
}

pub(super) fn escape_snippet_placeholder(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        if matches!(ch, '\\' | '$' | '}') {
            out.push('\\');
        }
        out.push(ch);
    }
    out
}

pub(super) fn param_placeholder_name(param: &str, idx: usize) -> String {
    let p = strip_leading_rust_attrs(param).trim();
    if is_self_param_fragment(p) {
        return "self".to_owned();
    }
    let pat = p.split(':').next().unwrap_or(p).trim();
    let pat = pat
        .strip_prefix("mut ")
        .or_else(|| pat.strip_prefix("ref mut "))
        .or_else(|| pat.strip_prefix("ref "))
        .unwrap_or(pat)
        .trim();
    let clean = strip_raw_ident(pat);
    if !clean.is_empty()
        && clean != "_"
        && clean.chars().all(|c| c.is_alphanumeric() || c == '_')
        && !clean.chars().next().is_some_and(|c| c.is_ascii_digit())
    {
        escape_snippet_placeholder(pat)
    } else {
        format!("arg{idx}")
    }
}

/// Split comma-separated attribute arguments at nesting depth 0, respecting `"..."` strings
/// and `()` / `[]` / `{}` delimiters without heap-allocating item strings.
pub(super) fn split_top_level_attr_commas(s: &str) -> Vec<&str> {
    crate::text_scan::split_top_level_byte(
        s,
        b',',
        crate::text_scan::TopLevelScanOpts {
            track_quotes: true,
            trim_non_empty: true,
            ..Default::default()
        },
    )
}

/// Evaluate an attribute inner body (e.g. `cfg(windows)`, `cfg_attr(unix, cfg(windows))`,
/// nested `cfg_attr(unix, cfg_attr(all(), cfg(windows)))`, or `core::cfg(...)`) against `is_cfg_active`.
pub(super) fn attr_inner_is_active(
    inner: &str,
    is_cfg_active: &dyn Fn(&str) -> bool,
    depth: u8,
) -> bool {
    if depth > 8 {
        return true;
    }
    let s = inner.trim();
    let Some(lp) = s.find('(') else {
        return true;
    };
    let Some(rp) = s.rfind(')') else {
        return true;
    };
    if rp <= lp || !s[rp + 1..].trim().is_empty() {
        return true;
    }
    let attr_path = s[..lp].trim();
    let attr_name = attr_path.rsplit("::").next().unwrap_or(attr_path).trim();
    let args = s[lp + 1..rp].trim();
    match attr_name {
        "cfg" => is_cfg_active(args),
        "cfg_attr" => {
            let parts = split_top_level_attr_commas(args);
            let Some((&cond, nested_attrs)) = parts.split_first() else {
                return true;
            };
            if !is_cfg_active(cond.trim()) {
                return true;
            }
            for &nested in nested_attrs {
                if !attr_inner_is_active(nested, is_cfg_active, depth + 1) {
                    return false;
                }
            }
            true
        }
        _ => true,
    }
}

/// Check whether a single parameter fragment's leading `#[cfg(...)]` and `#[cfg_attr(...)]`
/// attributes (including arbitrarily nested `cfg_attr`) are all active.
/// Fast path: returns `true` in O(1) with zero heap allocations when `"cfg"` is absent.
pub(super) fn param_fragment_is_active(param: &str, is_cfg_active: &dyn Fn(&str) -> bool) -> bool {
    if !param.contains("cfg") {
        return true;
    }
    let mut s = param;
    loop {
        s = s.trim_start();
        if !s.starts_with("#[") {
            return true;
        }
        let Some(close) = crate::text_scan::find_matching_delim_byte(
            s.as_bytes(),
            1,
            b'[',
            b']',
            false,
            true,
            usize::MAX,
        ) else {
            return true;
        };
        let inner = s[2..close].trim();
        if !attr_inner_is_active(inner, is_cfg_active, 0) {
            return false;
        }
        s = &s[close + 1..];
    }
}

/// Skip leading ASCII whitespace and Rust `//` / `/* ... */` comments.
pub(super) fn skip_ws_and_comments(s: &str) -> &str {
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i].is_ascii_whitespace() {
            i += 1;
        } else if let Some(next) = crate::text_scan::skip_rust_comment(bytes, i) {
            i = next;
        } else {
            break;
        }
    }
    &s[i..]
}

/// Locate the byte span `(fn_idx, open_paren, close_paren)` of a `fn` signature's parameter list.
pub(super) fn find_fn_param_parens(sig: &str) -> Option<(usize, usize, usize)> {
    let bytes = sig.as_bytes();
    let mut fn_pos = None;
    let mut paren_depth = 0i32;
    let mut i = 0usize;
    while i + 2 < bytes.len() {
        if let Some(next) = crate::text_scan::skip_rust_comment_or_string(bytes, i) {
            i = next;
            continue;
        }
        match bytes[i] {
            b'(' => paren_depth += 1,
            b')' => paren_depth = (paren_depth - 1).max(0),
            b'f' if paren_depth == 0
                && bytes[i + 1] == b'n'
                && (bytes[i + 2].is_ascii_whitespace() || bytes[i + 2] == b'(')
                && (i == 0 || !is_ident_byte(bytes[i - 1])) =>
            {
                fn_pos = Some(i);
                break;
            }
            _ => {}
        }
        i += 1;
    }
    let fn_idx = fn_pos?;
    let mut i = fn_idx + 2;
    let mut angle = 0i32;
    let mut brace = 0i32;
    let mut open_paren = None;
    while i < bytes.len() {
        if let Some(next) = crate::text_scan::skip_rust_comment_or_string(bytes, i) {
            i = next;
            continue;
        }
        match bytes[i] {
            b'-' if bytes.get(i + 1) == Some(&b'>') => {
                i += 2;
                continue;
            }
            b'{' => brace += 1,
            b'}' => brace = (brace - 1).max(0),
            b'<' if brace == 0 => angle += 1,
            b'>' if brace == 0 && angle > 0 => angle -= 1,
            b'(' if angle == 0 && brace == 0 => {
                open_paren = Some(i);
                break;
            }
            _ => {}
        }
        i += 1;
    }
    let lp = open_paren?;
    let close_paren =
        crate::text_scan::find_matching_delim_byte(bytes, lp, b'(', b')', false, true, usize::MAX)?;
    Some((fn_idx, lp, close_paren))
}

/// Filter out inactive `#[cfg(...)]`-gated parameters from a `fn` signature string (reused across
/// completion, `signatureHelp`, hover, and Tier 2 call matching). Returns `None` with zero heap
/// allocations on the common fast path when no parameter contains `cfg`.
pub(crate) fn filter_active_fn_sig_params(
    sig: &str,
    is_cfg_active: &dyn Fn(&str) -> bool,
) -> Option<String> {
    if !sig.contains("cfg") {
        return None;
    }
    let (_, lp, rp) = find_fn_param_parens(sig)?;
    let params_raw = &sig[lp + 1..rp];
    if !params_raw.contains("cfg") {
        return None;
    }
    let mut kept: Vec<String> = Vec::new();
    for part in split_top_level_commas(params_raw) {
        if !param_fragment_is_active(part, is_cfg_active) {
            continue;
        }
        let clean = strip_leading_rust_attrs(part)
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        if !clean.is_empty() {
            kept.push(clean);
        }
    }
    Some(format!(
        "{}({}){}",
        &sig[..lp],
        kept.join(", "),
        &sig[rp + 1..]
    ))
}

/// Extract a concise single-line completion detail (`fn(&self, ...) -> Ret`, field type, etc.)
/// and an optional LSP snippet (`scale(${1:factor}, ${2:bias})$0`) directly from an already
/// in-memory definition signature (ZERO disk reads!).
pub(crate) fn completion_detail_and_snippet(
    kind: &str,
    name: &str,
    sig: &str,
    allow_snippet: bool,
    is_dot_member: bool,
) -> (Option<String>, Option<String>) {
    completion_detail_and_snippet_with_cfg(kind, name, sig, allow_snippet, is_dot_member, None)
}

/// Same as `completion_detail_and_snippet`, filtering out inactive `#[cfg(...)]` function
/// parameters when `is_cfg_active` is supplied (zero extra overhead when `"cfg"` is absent).
pub(crate) fn completion_detail_and_snippet_with_cfg(
    kind: &str,
    name: &str,
    sig: &str,
    allow_snippet: bool,
    is_dot_member: bool,
    is_cfg_active: Option<&dyn Fn(&str) -> bool>,
) -> (Option<String>, Option<String>) {
    let sig = strip_leading_rust_attrs(sig).trim();
    if sig.is_empty() {
        return (None, None);
    }
    match kind {
        "method" | "fn" => {
            let Some((_, lp, rp)) = find_fn_param_parens(sig) else {
                return (Some(sig.to_owned()), None);
            };
            let params_raw = &sig[lp + 1..rp];
            let after_rp = skip_ws_and_comments(&sig[rp + 1..]);
            let ret_clean = after_rp
                .split(" where ")
                .next()
                .unwrap_or(after_rp)
                .trim_end_matches(['{', ';'])
                .trim();
            let has_param_cfg = is_cfg_active.is_some() && params_raw.contains("cfg");
            let active_parts: Option<Vec<&str>> = if has_param_cfg {
                let eval = is_cfg_active.unwrap();
                Some(
                    split_top_level_commas(params_raw)
                        .into_iter()
                        .filter(|p| param_fragment_is_active(p, eval))
                        .collect(),
                )
            } else {
                None
            };
            let params_clean: std::borrow::Cow<'_, str> = if let Some(ref parts) = active_parts {
                std::borrow::Cow::Owned(
                    parts
                        .iter()
                        .map(|p| {
                            strip_leading_rust_attrs(p)
                                .split_whitespace()
                                .collect::<Vec<_>>()
                                .join(" ")
                        })
                        .filter(|s| !s.is_empty())
                        .collect::<Vec<_>>()
                        .join(", "),
                )
            } else {
                let trimmed = params_raw.trim();
                let needs_norm = trimmed
                    .as_bytes()
                    .iter()
                    .any(|&b| matches!(b, b'\n' | b'\r' | b'\t'))
                    || trimmed.contains("  ");
                if needs_norm {
                    std::borrow::Cow::Owned(
                        trimmed.split_whitespace().collect::<Vec<_>>().join(" "),
                    )
                } else {
                    std::borrow::Cow::Borrowed(trimmed)
                }
            };
            let detail = if ret_clean.is_empty() {
                format!("fn({params_clean})")
            } else {
                format!("fn({params_clean}) {ret_clean}")
            };

            let snippet = if allow_snippet && !name.is_empty() {
                let raw_parts = active_parts.unwrap_or_else(|| split_top_level_commas(params_raw));
                let mut placeholders: Vec<String> = Vec::new();
                for part in raw_parts {
                    if is_dot_member && is_self_param_fragment(part) {
                        continue;
                    }
                    let idx = placeholders.len() + 1;
                    let pname = param_placeholder_name(part, idx);
                    placeholders.push(format!("${{{idx}:{pname}}}"));
                }
                if placeholders.is_empty() {
                    Some(format!("{name}()$0"))
                } else {
                    Some(format!("{name}({})$0", placeholders.join(", ")))
                }
            } else {
                None
            };
            (Some(detail), snippet)
        }
        "field" => {
            let ty = sig
                .split_once(':')
                .map(|(_, rhs)| rhs.trim())
                .unwrap_or(sig);
            let ty = ty.trim_end_matches(',').trim();
            ((!ty.is_empty()).then(|| ty.to_owned()), None)
        }
        "variant" => {
            if let Some(lp) = sig.find('(')
                && let Some(rp) = sig.rfind(')')
                && rp > lp
            {
                let inner = &sig[lp + 1..rp];
                let clean_args: Vec<String> = split_top_level_commas(inner)
                    .into_iter()
                    .map(|a| strip_leading_rust_attrs(a).trim().to_owned())
                    .collect();
                let detail = format!("{}({})", name, clean_args.join(", "));
                let snippet = if allow_snippet && !name.is_empty() {
                    let ph: Vec<String> = clean_args
                        .iter()
                        .enumerate()
                        .map(|(idx, _)| format!("${{{}:_}}", idx + 1))
                        .collect();
                    Some(format!("{name}({})$0", ph.join(", ")))
                } else {
                    None
                };
                (Some(detail), snippet)
            } else if let Some(lb) = sig.find('{')
                && let Some(rb) = sig.rfind('}')
                && rb > lb
            {
                let inner = &sig[lb + 1..rb];
                let mut field_names: Vec<String> = Vec::new();
                for part in split_top_level_commas(inner) {
                    let clean = strip_leading_rust_attrs(part).trim();
                    let fname = clean
                        .split(':')
                        .next()
                        .unwrap_or("")
                        .trim()
                        .trim_start_matches("pub ")
                        .trim();
                    if !fname.is_empty()
                        && fname != "..."
                        && fname
                            .chars()
                            .all(|c| c.is_alphanumeric() || c == '_' || c == '#')
                    {
                        field_names.push(fname.to_owned());
                    }
                }
                if field_names.is_empty() {
                    let snippet =
                        (allow_snippet && !name.is_empty()).then(|| format!("{name} {{ $0 }}"));
                    (Some(sig.to_owned()), snippet)
                } else {
                    let detail = format!("{} {{ {} }}", name, field_names.join(", "));
                    let snippet = (allow_snippet && !name.is_empty()).then(|| {
                        let ph: Vec<String> = field_names
                            .iter()
                            .enumerate()
                            .map(|(idx, f)| format!("${{{}:{f}}}", idx + 1))
                            .collect();
                        format!("{name} {{ {} }}$0", ph.join(", "))
                    });
                    (Some(detail), snippet)
                }
            } else {
                (Some(sig.to_owned()), None)
            }
        }
        "const" | "static" | "type" => (Some(sig.to_owned()), None),
        _ => (None, None),
    }
}

/// Detect `#[rustc_builtin_macro]` derive/attribute macros (`pub macro Clone {}`) which are NOT
/// valid function-like macros in expression, type, or pattern completion positions.
pub(super) fn is_rustc_builtin_non_fn_macro(
    kind: DefKind,
    name: &str,
    sig: &str,
    before_win: Option<&str>,
) -> bool {
    if kind != DefKind::MacroDef {
        return false;
    }
    let has_builtin_attr = sig.contains("rustc_builtin_macro")
        || before_win.is_some_and(|w| w.contains("rustc_builtin_macro"));
    if !has_builtin_attr {
        return false;
    }
    name.chars().next().is_some_and(char::is_uppercase)
}

/// Format a function-like macro completion label (`name!(…)` or `name!` for brace-style macros)
/// and snippet (`name!($0)` or `name! {$0}` when `#[rust_analyzer::macro_style(braces)]` is present).
pub(super) fn format_fn_macro_completion(
    name: &str,
    allow_snippet: bool,
    before_win: Option<&str>,
) -> (String, Option<String>) {
    let braces = before_win.is_some_and(|w| w.contains("macro_style(braces)"));
    let label = if braces {
        format!("{name}!")
    } else {
        format!("{name}!(…)")
    };
    let snippet = allow_snippet.then(|| {
        if braces {
            format!("{name}! {{$0}}")
        } else {
            format!("{name}!($0)")
        }
    });
    (label, snippet)
}

/// Strip RA/LSP macro display suffixes (`!(…)`, `!()`, `!{}`, `!`) when checking `expected_name`.
pub(super) fn strip_macro_label_suffix(s: &str) -> &str {
    for suf in ["!(…)", "!()", "!{}", "![]", "!"] {
        if let Some(base) = s.strip_suffix(suf)
            && !base.is_empty()
        {
            return base;
        }
    }
    s
}
