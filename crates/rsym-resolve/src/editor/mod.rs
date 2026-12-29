//! Strictly ephemeral, zero-resident-memory editor capabilities:
//! - `textDocument/foldingRange` (`folding`)
//! - `textDocument/selectionRange` & `experimental/matchingBrace` (`selection`)
//! - `textDocument/codeAction`, `experimental/parentModule`, `experimental/childModules`, `experimental/externalDocs` (`actions`)

mod actions;
mod folding;
mod selection;

pub use folding::{folding_ranges_in_source, folding_ranges_in_source_with_line_index};
pub use selection::{matching_braces_in_source, selection_ranges_in_source};

use std::path::PathBuf;

use rsym_parser::{Edition, LexedStr, StrStep, SyntaxKind, TopEntryPoint};
use rustc_hash::FxHashSet;

use crate::sig::strip_raw_ident;
/// Single folding region (`textDocument/foldingRange`) in UTF-8 byte coordinates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FoldingSpan {
    pub start_byte: u32,
    pub end_byte: u32,
    pub kind: Option<&'static str>,
}

/// Resolved documentation URLs (`experimental/externalDocs`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExternalDocsTarget {
    pub web: Option<String>,
    pub local: Option<(PathBuf, String)>,
}

/// Pure-parser syntax diagnostic (`byte_start..byte_end` in UTF-8 bytes, zero resident RAM).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SyntaxDiag {
    pub byte_start: u32,
    pub byte_end: u32,
    pub message: String,
}

/// Pure-skeleton runnable item kind (`experimental/runnables` & `textDocument/codeLens`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum RunnableKind {
    BinMain,
    TestFn,
    TestMod,
    BenchFn,
}

/// Discovered runnable target inside a Rust source file (zero Cargo metadata / execution).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunnableItem {
    pub kind: RunnableKind,
    pub name: String,
    pub module_path: Vec<String>,
    pub name_start: u32,
    pub name_end: u32,
    pub item_start: u32,
    pub item_end: u32,
}

/// Single byte-addressed text replacement edit for structural Code Actions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuickActionEdit {
    pub byte_start: u32,
    pub byte_end: u32,
    pub new_text: String,
}

/// Ephemeral single-cursor structural Code Action (Auto-Import, Fill Struct Fields).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StructuralAction {
    pub title: String,
    pub kind: &'static str,
    pub edits: Vec<QuickActionEdit>,
}

/// Compute pure lexer + parser syntax diagnostics directly from `src` under `edition` without
/// building a `SyntaxTree` or touching the index (bounded to 2 MiB and `max_errors`, zero resident RAM).
#[inline(never)]
fn sort_syntax_diags(out: &mut [SyntaxDiag]) {
    rsym_store::sort_unstable_by_cmp(out, |a, b| {
        (a.byte_start, a.byte_end).cmp(&(b.byte_start, b.byte_end))
    });
}

pub fn syntax_diagnostics_in_source(
    src: &str,
    edition: Edition,
    max_errors: usize,
) -> Vec<SyntaxDiag> {
    if src.is_empty() || src.len() > 2 * 1024 * 1024 || max_errors == 0 {
        return Vec::new();
    }
    let lexed = LexedStr::new(edition, src);
    let mut out: Vec<SyntaxDiag> = Vec::new();
    let mut seen: FxHashSet<(u32, String)> = FxHashSet::default();
    let src_len = src.len() as u32;

    // 1. Lexer errors (unterminated string/comment/literal, invalid escape/token).
    for (tok_idx, err_msg) in lexed.errors() {
        if out.len() >= max_errors {
            return out;
        }
        let r = lexed.text_range(tok_idx);
        let bs = (r.start as u32).min(src_len);
        let be = (r.end as u32).min(src_len).max(bs);
        let msg = err_msg.to_owned();
        if seen.insert((bs, msg.clone())) {
            out.push(SyntaxDiag {
                byte_start: bs,
                byte_end: be,
                message: msg,
            });
        }
    }

    // 2. Full source-file parser errors streamed directly via `intersperse_trivia` (0 AST).
    //    When the file parses with zero errors, `parse_if_errors` skips `Output` construction
    //    and `intersperse_trivia` completely!
    let input = lexed.to_input(edition);
    let Some(output) = TopEntryPoint::SourceFile.parse_if_errors(&input) else {
        sort_syntax_diags(&mut out);
        return out;
    };
    let n_toks = lexed.len();
    let find_tok_end_at = |pos: usize| -> u32 {
        // Binary search `lexed.text_start(i)` for the token at `pos`.
        let mut lo = 0usize;
        let mut hi = n_toks;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if lexed.text_start(mid) < pos {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo < n_toks && lexed.text_start(lo) == pos {
            let r = lexed.text_range(lo);
            if r.end > r.start {
                return (r.end as u32).min(src_len);
            }
        }
        if pos < src.len()
            && let Some(ch) = src[pos..].chars().next()
        {
            return ((pos + ch.len_utf8()) as u32).min(src_len);
        }
        (pos as u32).min(src_len)
    };

    lexed.intersperse_trivia(&output, |step| {
        if out.len() >= max_errors {
            return;
        }
        if let StrStep::Error { msg, pos } = step {
            let bs = (pos as u32).min(src_len);
            let be = find_tok_end_at(pos);
            let msg_owned = msg.to_owned();
            if seen.insert((bs, msg_owned.clone())) {
                out.push(SyntaxDiag {
                    byte_start: bs,
                    byte_end: be.max(bs),
                    message: msg_owned,
                });
            }
        }
    });

    sort_syntax_diags(&mut out);
    out
}

/// Discover runnable targets (`fn main`, `#[test]`, `#[bench]`, `#[cfg(test)] mod ...`) in a
/// single pass over `LexedStr` (zero Cargo metadata, zero AST allocation, `< 0.5 ms`).
pub fn runnables_in_source(src: &str) -> Vec<RunnableItem> {
    if src.is_empty() || src.len() > 4 * 1024 * 1024 {
        return Vec::new();
    }
    let lexed = LexedStr::new(Edition::Edition2024, src);
    let n = lexed.len();
    let mut out: Vec<RunnableItem> = Vec::new();

    // Stack of open inline modules: `(brace_depth_inside_mod, mod_name, is_cfg_test)`.
    let mut mod_stack: Vec<(u32, String, bool)> = Vec::new();
    let mut brace_depth: u32 = 0;

    // Pending outer attributes attached to the next item at current module depth.
    let mut pending_attr_start: Option<u32> = None;
    let mut pending_test = false;
    let mut pending_bench = false;
    let mut pending_cfg_test = false;

    let mut i = 0usize;
    while i < n {
        let kind = lexed.kind(i);
        if kind == SyntaxKind::EOF {
            break;
        }
        if kind.is_trivia() {
            i += 1;
            continue;
        }

        let current_mod_depth = mod_stack.last().map_or(0, |m| m.0);
        if brace_depth > current_mod_depth {
            // Inside a function, impl, trait, struct, or enum body: fast-skip tokens!
            match kind {
                SyntaxKind::L_CURLY => brace_depth += 1,
                SyntaxKind::R_CURLY => {
                    brace_depth = brace_depth.saturating_sub(1);
                }
                _ => {}
            }
            i += 1;
            continue;
        }

        // At active module item level (`brace_depth == current_mod_depth`):
        match kind {
            SyntaxKind::R_CURLY => {
                brace_depth = brace_depth.saturating_sub(1);
                while mod_stack.last().is_some_and(|m| m.0 > brace_depth) {
                    mod_stack.pop();
                }
                pending_attr_start = None;
                pending_test = false;
                pending_bench = false;
                pending_cfg_test = false;
                i += 1;
            }
            SyntaxKind::POUND => {
                // Outer `#[...]` or inner `#![...]` attribute.
                let attr_start = lexed.text_range(i).start as u32;
                let mut j = i + 1;
                while j < n && lexed.kind(j).is_trivia() {
                    j += 1;
                }
                let is_inner = j < n && lexed.kind(j) == SyntaxKind::BANG;
                if is_inner {
                    j += 1;
                    while j < n && lexed.kind(j).is_trivia() {
                        j += 1;
                    }
                }
                if j < n && lexed.kind(j) == SyntaxKind::L_BRACK {
                    let b_start = lexed.text_range(j).start;
                    let mut bdepth = 1u32;
                    j += 1;
                    while j < n && bdepth > 0 {
                        match lexed.kind(j) {
                            SyntaxKind::L_BRACK => bdepth += 1,
                            SyntaxKind::R_BRACK => bdepth = bdepth.saturating_sub(1),
                            _ => {}
                        }
                        j += 1;
                    }
                    let b_end = lexed.text_range(j.saturating_sub(1)).end;
                    if !is_inner && let Some(raw_attr) = src.get(b_start..b_end) {
                        let inner = raw_attr
                            .trim()
                            .strip_prefix('[')
                            .and_then(|s| s.strip_suffix(']'))
                            .unwrap_or("")
                            .trim();
                        if pending_attr_start.is_none() {
                            pending_attr_start = Some(attr_start);
                        }
                        if is_test_attr_body(inner) {
                            pending_test = true;
                        }
                        if is_bench_attr_body(inner) {
                            pending_bench = true;
                        }
                        if is_cfg_test_attr_body(inner) {
                            pending_cfg_test = true;
                        }
                    }
                    i = j;
                } else {
                    i += 1;
                }
            }
            SyntaxKind::PUB_KW
            | SyntaxKind::ASYNC_KW
            | SyntaxKind::UNSAFE_KW
            | SyntaxKind::CONST_KW
            | SyntaxKind::EXTERN_KW
            | SyntaxKind::DEFAULT_KW => {
                // Modifiers before `fn` or `mod`: preserve pending attributes (skip `pub(...)` / `extern "C"`).
                if pending_attr_start.is_none() {
                    pending_attr_start = Some(lexed.text_range(i).start as u32);
                }
                if kind == SyntaxKind::PUB_KW {
                    let mut j = i + 1;
                    while j < n && lexed.kind(j).is_trivia() {
                        j += 1;
                    }
                    if j < n && lexed.kind(j) == SyntaxKind::L_PAREN {
                        let mut pdepth = 1u32;
                        j += 1;
                        while j < n && pdepth > 0 {
                            match lexed.kind(j) {
                                SyntaxKind::L_PAREN => pdepth += 1,
                                SyntaxKind::R_PAREN => pdepth = pdepth.saturating_sub(1),
                                _ => {}
                            }
                            j += 1;
                        }
                        i = j;
                        continue;
                    }
                } else if kind == SyntaxKind::EXTERN_KW {
                    let mut j = i + 1;
                    while j < n && lexed.kind(j).is_trivia() {
                        j += 1;
                    }
                    if j < n && lexed.kind(j) == SyntaxKind::STRING {
                        i = j + 1;
                        continue;
                    }
                }
                i += 1;
            }
            SyntaxKind::MOD_KW => {
                let item_start = pending_attr_start.unwrap_or(lexed.text_range(i).start as u32);
                let cfg_test_here = pending_cfg_test;
                pending_attr_start = None;
                pending_test = false;
                pending_bench = false;
                pending_cfg_test = false;

                let mut j = i + 1;
                while j < n && lexed.kind(j).is_trivia() {
                    j += 1;
                }
                if j < n && lexed.kind(j) == SyntaxKind::IDENT {
                    let name_r = lexed.text_range(j);
                    let mod_name = strip_raw_ident(lexed.text(j)).to_owned();
                    let mut k = j + 1;
                    while k < n && lexed.kind(k).is_trivia() {
                        k += 1;
                    }
                    if k < n && lexed.kind(k) == SyntaxKind::L_CURLY {
                        let parent_cfg_test = mod_stack.last().is_some_and(|m| m.2);
                        let is_cfg_test = cfg_test_here || parent_cfg_test;
                        if cfg_test_here {
                            let mod_path: Vec<String> =
                                mod_stack.iter().map(|m| m.1.clone()).collect();
                            let mod_end = find_matching_curly_end(&lexed, k);
                            out.push(RunnableItem {
                                kind: RunnableKind::TestMod,
                                name: mod_name.clone(),
                                module_path: mod_path,
                                name_start: name_r.start as u32,
                                name_end: name_r.end as u32,
                                item_start,
                                item_end: mod_end,
                            });
                        }
                        brace_depth += 1;
                        mod_stack.push((brace_depth, mod_name, is_cfg_test));
                        i = k + 1;
                        continue;
                    }
                }
                i += 1;
            }
            SyntaxKind::FN_KW => {
                let item_start = pending_attr_start.unwrap_or(lexed.text_range(i).start as u32);
                let is_test = pending_test;
                let is_bench = pending_bench;
                let cfg_test_here = pending_cfg_test || mod_stack.last().is_some_and(|m| m.2);
                pending_attr_start = None;
                pending_test = false;
                pending_bench = false;
                pending_cfg_test = false;

                let mut j = i + 1;
                while j < n && lexed.kind(j).is_trivia() {
                    j += 1;
                }
                if j < n && lexed.kind(j) == SyntaxKind::IDENT {
                    let name_r = lexed.text_range(j);
                    let fn_name = strip_raw_ident(lexed.text(j)).to_owned();
                    // Find opening `{` or `;` of this function signature.
                    let mut k = j + 1;
                    let mut pdepth = 0u32;
                    let mut bdepth = 0u32;
                    let mut body_open = None;
                    while k < n {
                        match lexed.kind(k) {
                            SyntaxKind::L_PAREN => pdepth += 1,
                            SyntaxKind::R_PAREN => pdepth = pdepth.saturating_sub(1),
                            SyntaxKind::L_BRACK => bdepth += 1,
                            SyntaxKind::R_BRACK => bdepth = bdepth.saturating_sub(1),
                            SyntaxKind::L_CURLY if pdepth == 0 && bdepth == 0 => {
                                body_open = Some(k);
                                break;
                            }
                            SyntaxKind::SEMICOLON if pdepth == 0 && bdepth == 0 => {
                                break;
                            }
                            _ => {}
                        }
                        k += 1;
                    }
                    if let Some(open_idx) = body_open {
                        let item_end = find_matching_curly_end(&lexed, open_idx);
                        let mod_path: Vec<String> = mod_stack.iter().map(|m| m.1.clone()).collect();
                        if is_test {
                            out.push(RunnableItem {
                                kind: RunnableKind::TestFn,
                                name: fn_name,
                                module_path: mod_path,
                                name_start: name_r.start as u32,
                                name_end: name_r.end as u32,
                                item_start,
                                item_end,
                            });
                        } else if is_bench {
                            out.push(RunnableItem {
                                kind: RunnableKind::BenchFn,
                                name: fn_name,
                                module_path: mod_path,
                                name_start: name_r.start as u32,
                                name_end: name_r.end as u32,
                                item_start,
                                item_end,
                            });
                        } else if fn_name == "main" && mod_stack.is_empty() && !cfg_test_here {
                            out.push(RunnableItem {
                                kind: RunnableKind::BinMain,
                                name: fn_name,
                                module_path: mod_path,
                                name_start: name_r.start as u32,
                                name_end: name_r.end as u32,
                                item_start,
                                item_end,
                            });
                        }
                        brace_depth += 1;
                        i = open_idx + 1;
                        continue;
                    }
                }
                i += 1;
            }
            SyntaxKind::L_CURLY => {
                // Non-module block (`impl`, `trait`, `struct`, `enum`, macro block): clear attrs & enter body.
                pending_attr_start = None;
                pending_test = false;
                pending_bench = false;
                pending_cfg_test = false;
                brace_depth += 1;
                i += 1;
            }
            SyntaxKind::SEMICOLON => {
                pending_attr_start = None;
                pending_test = false;
                pending_bench = false;
                pending_cfg_test = false;
                i += 1;
            }
            _ => {
                i += 1;
            }
        }
    }
    out
}

fn find_matching_curly_end(lexed: &LexedStr<'_>, open_idx: usize) -> u32 {
    let n = lexed.len();
    let mut depth = 1u32;
    let mut k = open_idx + 1;
    while k < n && depth > 0 {
        match lexed.kind(k) {
            SyntaxKind::L_CURLY => depth += 1,
            SyntaxKind::R_CURLY => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return lexed.text_range(k).end as u32;
                }
            }
            _ => {}
        }
        k += 1;
    }
    lexed.text_range(open_idx).end as u32
}

fn is_test_attr_body(inner: &str) -> bool {
    let head = inner
        .split(['(', '='])
        .next()
        .unwrap_or("")
        .trim()
        .trim_start_matches("::");
    head == "test"
        || head == "rstest"
        || head.ends_with("::test")
        || head.ends_with("::rstest")
        || head == "test_case"
        || head.ends_with("::test_case")
}

fn is_bench_attr_body(inner: &str) -> bool {
    let head = inner
        .split(['(', '='])
        .next()
        .unwrap_or("")
        .trim()
        .trim_start_matches("::");
    head == "bench" || head.ends_with("::bench")
}

fn is_cfg_test_attr_body(inner: &str) -> bool {
    let Some(rest) = inner.strip_prefix("cfg") else {
        return false;
    };
    let rest = rest.trim_start();
    let Some(args) = rest.strip_prefix('(').and_then(|s| s.strip_suffix(')')) else {
        return false;
    };
    let trimmed = args.trim();
    if trimmed == "test" {
        return true;
    }
    if let Some(all_inner) = trimmed
        .strip_prefix("all")
        .map(str::trim_start)
        .and_then(|s| s.strip_prefix('('))
        .and_then(|s| s.strip_suffix(')'))
    {
        return all_inner.split(',').any(|p| p.trim() == "test");
    }
    false
}
