#!/usr/bin/env python3
"""
Full-scenario real-world differential parity harness:
  `rsym-lsp` vs `rust-analyzer` on `BurntSushi/ripgrep` (pinned tag `14.1.1`).

Covers 16 LSP 3.17 capability families on production Rust code:
  1.  textDocument/definition          (workspace, cross-crate, stdlib, external dep, field, local, chained Deref/generic)
  2.  textDocument/declaration         (trait impl -> trait decl, external mod decl)
  3.  textDocument/typeDefinition      (locals, method returns, cross-crate types)
  4.  textDocument/implementation      (workspace traits & structs)
  5.  textDocument/hover               (signatures, docs, stdlib, inferred locals)
  6.  textDocument/references          (workspace & cross-crate references)
  7.  textDocument/documentSymbol      (multi-file outlines)
  8.  textDocument/documentHighlight   (in-file local read/write highlights)
  9.  workspace/symbol                 (workspace-wide symbol search)
  10. textDocument/inlayHint           (viewport inferred type hints)
  11. textDocument/signatureHelp       (free fn, method, cross-crate associated fn)
  12. textDocument/completion + resolve (dot member, enum variant, cross-crate path, auto-import)
  13. textDocument/prepareRename + rename (strictly-local variable rename edits)
  14. textDocument/foldingRange        (structural code folding)
  15. textDocument/selectionRange      (nested smart selection chain)
  16. textDocument/callHierarchy       (prepare + incomingCalls + outgoingCalls)
  +   Live unsaved buffer edits (`didChange` -> definition / hover / documentSymbol)

Usage:
  python3 bench/ripgrep_ra_parity.py \
    --ripgrep-root /path/to/ripgrep-14.1.1 \
    --bin-dir target/release \
    --fail-on-regression
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any

BENCH_DIR = str(pathlib.Path(__file__).resolve().parent)
REPO_ROOT = str(pathlib.Path(__file__).resolve().parent.parent)
sys.path.insert(0, BENCH_DIR)

from parity_vs_ra import (  # noqa: E402
    GenericLspClient,
    compare_probe as base_compare_probe,
    file_uri,
    find_ra_binary,
    find_utf16_pos,
    measure_pid_memory,
    normalize_locations,
    percentile,
    rel_loc,
    sanitize_parity_payload,
    uri_to_realpath,
)


def locate_in_line(src: str, line_needle: str, token: str, token_occ: int = 0) -> tuple[int, int]:
    """Return 0-based (line, utf16_col) of `token` within the first line containing `line_needle`."""
    for ln, line in enumerate(src.splitlines()):
        if line_needle in line:
            start = 0
            idx = -1
            for _ in range(token_occ + 1):
                idx = line.find(token, start)
                if idx < 0:
                    raise ValueError(f"token {token!r} (occ={token_occ}) not found in line {line!r}")
                start = idx + 1
            col_u16 = len(line[:idx].encode("utf-16-le")) // 2
            return ln, col_u16
    raise ValueError(f"line needle {line_needle!r} not found")


def build_ripgrep_probes(rg_root: str) -> tuple[list[dict[str, Any]], list[str]]:
    """Build ~48 deterministic probes covering all 16 LSP families on ripgrep 14.1.1."""
    core_main = os.path.join(rg_root, "crates/core/main.rs")
    core_flags_mod = os.path.join(rg_root, "crates/core/flags/mod.rs")
    core_flags_defs = os.path.join(rg_root, "crates/core/flags/defs.rs")
    core_hiargs = os.path.join(rg_root, "crates/core/flags/hiargs.rs")
    ignore_dir = os.path.join(rg_root, "crates/ignore/src/dir.rs")
    globset_lib = os.path.join(rg_root, "crates/globset/src/lib.rs")
    searcher_sink = os.path.join(rg_root, "crates/searcher/src/sink.rs")

    files = [
        core_main,
        core_flags_mod,
        core_flags_defs,
        core_hiargs,
        ignore_dir,
        globset_lib,
        searcher_sink,
    ]
    srcs = {f: open(f, encoding="utf-8").read() for f in files}

    main_src = srcs[core_main]
    flags_mod_src = srcs[core_flags_mod]
    defs_src = srcs[core_flags_defs]
    hiargs_src = srcs[core_hiargs]
    glob_src = srcs[globset_lib]
    sink_src = srcs[searcher_sink]

    # Exact 0-based (line, utf16_col) coordinates via resilient line needles
    l_hiargs, c_hiargs = locate_in_line(main_src, "fn search(args: &HiArgs, mode: SearchMode)", "HiArgs")
    l_smode, c_smode = locate_in_line(main_src, "fn search(args: &HiArgs, mode: SearchMode)", "SearchMode")
    l_search_fn, c_search_fn = locate_in_line(main_src, "fn search(args: &HiArgs, mode: SearchMode)", "search")
    l_search_par, c_search_par = locate_in_line(main_src, "fn search_parallel(args: &HiArgs, mode: SearchMode)", "search_parallel")
    l_hay_m, c_hay_m = locate_in_line(main_src, "let haystack_builder = args.haystack_builder();", "haystack_builder", 1)
    l_args_var, c_args_var = locate_in_line(main_src, "let haystack_builder = args.haystack_builder();", "args")
    l_hay_use, c_hay_use = locate_in_line(main_src, ".filter_map(|result| haystack_builder.build_from_result(result));", "haystack_builder")
    l_build_par, c_build_par = locate_in_line(main_src, "args.walk_builder()?.build_parallel().run(|| {", "build_parallel")
    l_ws_cont, c_ws_cont = locate_in_line(main_src, "None => return WalkState::Continue,", "Continue")
    l_inst, c_inst = locate_in_line(main_src, "let started_at = std::time::Instant::now();", "Instant")
    l_inst_now, c_inst_now = locate_in_line(main_src, "let started_at = std::time::Instant::now();", "now")
    l_anyhow_res, c_anyhow_res = locate_in_line(main_src, "fn search(args: &HiArgs, mode: SearchMode) -> anyhow::Result<bool>", "Result")
    l_mod_flags, c_mod_flags = locate_in_line(main_src, "mod flags;", "flags")
    l_clear, c_clear = locate_in_line(main_src, "searcher.printer().get_mut().clear();", "clear")
    l_bufwtr, c_bufwtr = locate_in_line(main_src, "args.printer(mode, bufwtr.buffer()),", "bufwtr")
    l_matched, c_matched = locate_in_line(main_src, "matched = matched || search_result.has_match();", "matched", 0)
    l_started_at, c_started_at = locate_in_line(main_src, "let started_at = std::time::Instant::now();", "started_at")
    l_searched, c_searched = locate_in_line(main_src, "let mut searched = false;", "searched")
    l_print_stats, c_print_stats = locate_in_line(main_src, "let _ = print_stats(mode, stats, started_at, wtr);", "stats", 1)
    l_printer_call, c_printer_call = locate_in_line(main_src, "args.printer(mode, args.stdout()),", "mode")

    l_low_col, c_low_col = locate_in_line(hiargs_src, "let column = low.column.unwrap_or(low.vimgrep);", "column", 1)
    l_wb_new, c_wb_new = locate_in_line(hiargs_src, "let mut builder = ignore::WalkBuilder::new(&self.paths.paths[0]);", "&self")

    l_decl_sw, c_decl_sw = locate_in_line(defs_src, "fn is_switch(&self) -> bool {", "is_switch")
    l_trait_flag, c_trait_flag = locate_in_line(flags_mod_src, "trait Flag: Debug + Send + Sync", "Flag")
    l_trait_sink, c_trait_sink = locate_in_line(sink_src, "pub trait Sink {", "Sink")
    l_globset, c_globset = locate_in_line(glob_src, "pub struct GlobSet {", "GlobSet")
    l_glob_cand, c_glob_cand = locate_in_line(glob_src, "pub fn is_match_candidate(&self, path: &Candidate<'_>) -> bool {", "is_match_candidate")

    # Precompute unsaved live-edit version of crates/core/main.rs
    unsaved_anchor = "    let started_at = std::time::Instant::now();\n"
    unsaved_call_line = "    let _live_q = live_unsaved_probe_helper(args);\n"
    unsaved_helper_fn = (
        "\n/// Ephemeral unsaved parity helper.\n"
        "fn live_unsaved_probe_helper(args: &HiArgs) -> bool {\n"
        "    args.quiet()\n"
        "}\n"
    )
    assert unsaved_anchor in main_src
    unsaved_main = main_src.replace(unsaved_anchor, unsaved_anchor + unsaved_call_line, 1) + unsaved_helper_fn
    l_unsaved_call, c_unsaved_call = locate_in_line(unsaved_main, "live_unsaved_probe_helper(args)", "live_unsaved_probe_helper")

    # Completion edit specs (edit line -> complete -> optional resolve -> restore line)
    l_comp_hay, c_comp_hay = locate_in_line(main_src, "let haystack_builder = args.haystack_builder();", "haystack_builder", 1)
    l_comp_ws, c_comp_ws = locate_in_line(main_src, "None => return WalkState::Continue,", "Continue")
    l_comp_wb, c_comp_wb = locate_in_line(hiargs_src, "let mut builder = ignore::WalkBuilder::new(&self.paths.paths[0]);", "WalkBuilder")

    # Auto-import completion appended cleanly to main.rs
    auto_imp_src = main_src + "\nfn _rsym_parity_auto_import<T: Displa>() {}\n"
    l_auto_imp = len(auto_imp_src.splitlines()) - 1
    c_auto_imp = auto_imp_src.splitlines()[l_auto_imp].index("Displa") + len("Displa")

    probes: list[dict[str, Any]] = [
        # --- 1. Definition (10) ---
        {"id": "rg_def_hiargs_type", "category": "definition", "method": "textDocument/definition",
         "params": {"textDocument": {"uri": file_uri(core_main)}, "position": {"line": l_hiargs, "character": c_hiargs}}},
        {"id": "rg_def_haystack_builder_method", "category": "definition", "method": "textDocument/definition",
         "params": {"textDocument": {"uri": file_uri(core_main)}, "position": {"line": l_hay_m, "character": c_hay_m}}},
        {"id": "rg_def_walk_build_parallel", "category": "definition", "method": "textDocument/definition",
         "params": {"textDocument": {"uri": file_uri(core_main)}, "position": {"line": l_build_par, "character": c_build_par}}},
        {"id": "rg_def_walkstate_continue", "category": "definition", "method": "textDocument/definition",
         "params": {"textDocument": {"uri": file_uri(core_main)}, "position": {"line": l_ws_cont, "character": c_ws_cont}}},
        {"id": "rg_def_std_instant_now", "category": "definition", "method": "textDocument/definition",
         "params": {"textDocument": {"uri": file_uri(core_main)}, "position": {"line": l_inst_now, "character": c_inst_now}}},
        {"id": "rg_def_external_anyhow_result", "category": "definition", "method": "textDocument/definition",
         "params": {"textDocument": {"uri": file_uri(core_main)}, "position": {"line": l_anyhow_res, "character": c_anyhow_res}}},
        {"id": "rg_def_mod_flags", "category": "definition", "method": "textDocument/definition",
         "params": {"textDocument": {"uri": file_uri(core_main)}, "position": {"line": l_mod_flags, "character": c_mod_flags}}},
        {"id": "rg_def_local_haystack_builder", "category": "definition", "method": "textDocument/definition",
         "params": {"textDocument": {"uri": file_uri(core_main)}, "position": {"line": l_hay_use, "character": c_hay_use}}},
        {"id": "rg_def_struct_field_low_column", "category": "definition", "method": "textDocument/definition",
         "params": {"textDocument": {"uri": file_uri(core_hiargs)}, "position": {"line": l_low_col, "character": c_low_col}}},
        {"id": "rg_def_chained_printer_clear", "category": "definition", "method": "textDocument/definition",
         "params": {"textDocument": {"uri": file_uri(core_main)}, "position": {"line": l_clear, "character": c_clear}}},

        # --- 2. Declaration (2) ---
        {"id": "rg_decl_trait_flag_is_switch", "category": "declaration", "method": "textDocument/declaration",
         "params": {"textDocument": {"uri": file_uri(core_flags_defs)}, "position": {"line": l_decl_sw, "character": c_decl_sw}}},
        {"id": "rg_decl_mod_flags", "category": "declaration", "method": "textDocument/declaration",
         "params": {"textDocument": {"uri": file_uri(core_main)}, "position": {"line": l_mod_flags, "character": c_mod_flags}}},

        # --- 3. Type Definition (3) ---
        {"id": "rg_tydef_local_args", "category": "typeDefinition", "method": "textDocument/typeDefinition",
         "params": {"textDocument": {"uri": file_uri(core_main)}, "position": {"line": l_args_var, "character": c_args_var}}},
        {"id": "rg_tydef_local_haystack_builder", "category": "typeDefinition", "method": "textDocument/typeDefinition",
         "params": {"textDocument": {"uri": file_uri(core_main)}, "position": {"line": l_hay_use, "character": c_hay_use}}},
        {"id": "rg_tydef_local_bufwtr", "category": "typeDefinition", "method": "textDocument/typeDefinition",
         "params": {"textDocument": {"uri": file_uri(core_main)}, "position": {"line": l_bufwtr, "character": c_bufwtr}}},

        # --- 4. Implementation (3) ---
        {"id": "rg_impl_trait_flag", "category": "implementation", "method": "textDocument/implementation",
         "params": {"textDocument": {"uri": file_uri(core_flags_mod)}, "position": {"line": l_trait_flag, "character": c_trait_flag}}},
        {"id": "rg_impl_trait_sink", "category": "implementation", "method": "textDocument/implementation",
         "params": {"textDocument": {"uri": file_uri(searcher_sink)}, "position": {"line": l_trait_sink, "character": c_trait_sink}}},
        {"id": "rg_impl_struct_globset", "category": "implementation", "method": "textDocument/implementation",
         "params": {"textDocument": {"uri": file_uri(globset_lib)}, "position": {"line": l_globset, "character": c_globset}}},

        # --- 5. Hover (4) ---
        {"id": "rg_hover_hiargs", "category": "hover", "method": "textDocument/hover",
         "params": {"textDocument": {"uri": file_uri(core_main)}, "position": {"line": l_hiargs, "character": c_hiargs}},
         "expect_tokens": ["HiArgs"]},
        {"id": "rg_hover_search_parallel", "category": "hover", "method": "textDocument/hover",
         "params": {"textDocument": {"uri": file_uri(core_main)}, "position": {"line": l_search_par, "character": c_search_par}},
         "expect_tokens": ["search_parallel", "HiArgs"]},
        {"id": "rg_hover_local_haystack_builder", "category": "hover", "method": "textDocument/hover",
         "params": {"textDocument": {"uri": file_uri(core_main)}, "position": {"line": l_hay_use, "character": c_hay_use}},
         "expect_tokens": ["HaystackBuilder"]},
        {"id": "rg_hover_std_instant", "category": "hover", "method": "textDocument/hover",
         "params": {"textDocument": {"uri": file_uri(core_main)}, "position": {"line": l_inst, "character": c_inst}},
         "expect_tokens": ["Instant"]},

        # --- 6. References (3) ---
        {"id": "rg_refs_search_fn", "category": "references", "method": "textDocument/references",
         "params": {"textDocument": {"uri": file_uri(core_main)}, "position": {"line": l_search_fn, "character": c_search_fn},
                    "context": {"includeDeclaration": False}}},
        {"id": "rg_refs_search_mode", "category": "references", "method": "textDocument/references",
         "params": {"textDocument": {"uri": file_uri(core_main)}, "position": {"line": l_smode, "character": c_smode},
                    "context": {"includeDeclaration": False}}},
        {"id": "rg_refs_globset_is_match_cand", "category": "references", "method": "textDocument/references",
         "params": {"textDocument": {"uri": file_uri(globset_lib)}, "position": {"line": l_glob_cand, "character": c_glob_cand},
                    "context": {"includeDeclaration": False}}},

        # --- 7. Document Symbols (3) ---
        {"id": "rg_docsym_core_main", "category": "documentSymbol", "method": "textDocument/documentSymbol",
         "params": {"textDocument": {"uri": file_uri(core_main)}}},
        {"id": "rg_docsym_globset_lib", "category": "documentSymbol", "method": "textDocument/documentSymbol",
         "params": {"textDocument": {"uri": file_uri(globset_lib)}}},
        {"id": "rg_docsym_ignore_dir", "category": "documentSymbol", "method": "textDocument/documentSymbol",
         "params": {"textDocument": {"uri": file_uri(ignore_dir)}}},

        # --- 8. Document Highlight (2) ---
        {"id": "rg_hl_local_matched", "category": "documentHighlight", "method": "textDocument/documentHighlight",
         "params": {"textDocument": {"uri": file_uri(core_main)}, "position": {"line": l_matched, "character": c_matched}}},
        {"id": "rg_hl_local_started_at", "category": "documentHighlight", "method": "textDocument/documentHighlight",
         "params": {"textDocument": {"uri": file_uri(core_main)}, "position": {"line": l_started_at, "character": c_started_at}}},

        # --- 9. Workspace Symbol (2) ---
        {"id": "rg_wssym_hiargs", "category": "workspace/symbol", "method": "workspace/symbol",
         "params": {"query": "HiArgs"}, "expect_name": "HiArgs"},
        {"id": "rg_wssym_globset_builder", "category": "workspace/symbol", "method": "workspace/symbol",
         "params": {"query": "GlobSetBuilder"}, "expect_name": "GlobSetBuilder"},

        # --- 10. Inlay Hints (2) ---
        {"id": "rg_inlay_search", "category": "inlayHint", "method": "textDocument/inlayHint",
         "params": {"textDocument": {"uri": file_uri(core_main)},
                    "range": {"start": {"line": l_search_fn, "character": 0}, "end": {"line": l_search_fn + 50, "character": 0}}}},
        {"id": "rg_inlay_search_parallel", "category": "inlayHint", "method": "textDocument/inlayHint",
         "params": {"textDocument": {"uri": file_uri(core_main)},
                    "range": {"start": {"line": l_search_par, "character": 0}, "end": {"line": l_search_par + 70, "character": 0}}}},

        # --- 11. Signature Help (3) ---
        {"id": "rg_sighelp_print_stats", "category": "signatureHelp", "method": "textDocument/signatureHelp",
         "params": {"textDocument": {"uri": file_uri(core_main)}, "position": {"line": l_print_stats, "character": c_print_stats}}},
        {"id": "rg_sighelp_args_printer", "category": "signatureHelp", "method": "textDocument/signatureHelp",
         "params": {"textDocument": {"uri": file_uri(core_main)}, "position": {"line": l_printer_call, "character": c_printer_call}}},
        {"id": "rg_sighelp_walkbuilder_new", "category": "signatureHelp", "method": "textDocument/signatureHelp",
         "params": {"textDocument": {"uri": file_uri(core_hiargs)}, "position": {"line": l_wb_new, "character": c_wb_new}}},

        # --- 12. Completion + completionItem/resolve (4) ---
        {"id": "rg_comp_dot_haystack", "category": "completion", "action": "completion_edit",
         "file": core_main, "line": l_comp_hay, "col": c_comp_hay, "ident": "haystack_builder", "keep": 3,
         "expect_label": "haystack_builder", "resolve": True},
        {"id": "rg_comp_enum_walkstate", "category": "completion", "action": "completion_edit",
         "file": core_main, "line": l_comp_ws, "col": c_comp_ws, "ident": "Continue", "keep": 3,
         "expect_label": "Continue", "resolve": True},
        {"id": "rg_comp_cross_crate_walkbuilder", "category": "completion", "action": "completion_edit",
         "file": core_hiargs, "line": l_comp_wb, "col": c_comp_wb, "ident": "WalkBuilder", "keep": 5,
         "expect_label": "WalkBuilder", "resolve": True},
        {"id": "rg_comp_auto_import_display", "category": "completion", "action": "completion_full_text",
         "file": core_main, "edited_text": auto_imp_src, "restore_text": main_src,
         "line": l_auto_imp, "col": c_auto_imp, "expect_label": "Display", "expect_kind": 8,
         "resolve": True, "expect_import": "std::fmt::Display"},

        # --- 13. PrepareRename + Rename (2) ---
        {"id": "rg_rename_local_started_at", "category": "rename", "action": "rename",
         "params": {"textDocument": {"uri": file_uri(core_main)}, "position": {"line": l_started_at, "character": c_started_at},
                    "newName": "search_started_at"}},
        {"id": "rg_rename_local_searched", "category": "rename", "action": "rename",
         "params": {"textDocument": {"uri": file_uri(core_main)}, "position": {"line": l_searched, "character": c_searched},
                    "newName": "did_search"}},

        # --- 14. FoldingRange & SelectionRange (2) ---
        {"id": "rg_folding_core_main", "category": "foldingRange", "method": "textDocument/foldingRange",
         "params": {"textDocument": {"uri": file_uri(core_main)}}},
        {"id": "rg_selection_core_main", "category": "selectionRange", "method": "textDocument/selectionRange",
         "params": {"textDocument": {"uri": file_uri(core_main)}, "positions": [{"line": l_hay_use, "character": c_hay_use}]}},

        # --- 15. Call Hierarchy (2) ---
        {"id": "rg_callhier_search", "category": "callHierarchy", "action": "callHierarchy",
         "params": {"textDocument": {"uri": file_uri(core_main)}, "position": {"line": l_search_fn, "character": c_search_fn}}},
        {"id": "rg_callhier_search_parallel", "category": "callHierarchy", "action": "callHierarchy",
         "params": {"textDocument": {"uri": file_uri(core_main)}, "position": {"line": l_search_par, "character": c_search_par}}},

        # --- 16. Live Unsaved Buffer Edits (didChange -> def / hover / documentSymbol) ---
        {"action": "didChangeFull", "file": core_main, "text": unsaved_main},
        {"id": "rg_unsaved_def_helper", "category": "definition", "method": "textDocument/definition",
         "params": {"textDocument": {"uri": file_uri(core_main)}, "position": {"line": l_unsaved_call, "character": c_unsaved_call}}},
        {"id": "rg_unsaved_hover_helper", "category": "hover", "method": "textDocument/hover",
         "params": {"textDocument": {"uri": file_uri(core_main)}, "position": {"line": l_unsaved_call, "character": c_unsaved_call}},
         "expect_tokens": ["live_unsaved_probe_helper", "HiArgs"]},
        {"id": "rg_unsaved_docsym_helper", "category": "documentSymbol", "method": "textDocument/documentSymbol",
         "params": {"textDocument": {"uri": file_uri(core_main)}}},
        {"action": "didChangeFull", "file": core_main, "text": main_src},
    ]

    return probes, files


def run_extended_probes(
    client: GenericLspClient,
    probes: list[dict[str, Any]],
    preopen_files: list[str],
    is_ra: bool = False,
) -> tuple[dict[str, dict[str, Any]], list[float], dict[str, list[float]]]:
    """Run all 16 LSP capability families cleanly on either rsym-lsp or rust-analyzer."""
    results: dict[str, dict[str, Any]] = {}
    all_lats: list[float] = []
    by_method: dict[str, list[float]] = defaultdict(list)
    versions: dict[str, int] = {}

    for f in preopen_files:
        rf = os.path.realpath(f)
        if rf not in versions and os.path.isfile(f):
            versions[rf] = 1
            client.notify(
                "textDocument/didOpen",
                {
                    "textDocument": {
                        "uri": file_uri(f),
                        "languageId": "rust",
                        "version": 1,
                        "text": open(f, encoding="utf-8").read(),
                    }
                },
            )
    if is_ra:
        time.sleep(0.25)

    for p in probes:
        action = p.get("action", "request")

        if action == "didChangeFull":
            rf = os.path.realpath(p["file"])
            versions[rf] = versions.get(rf, 1) + 1
            client.notify(
                "textDocument/didChange",
                {
                    "textDocument": {"uri": file_uri(p["file"]), "version": versions[rf]},
                    "contentChanges": [{"text": p["text"]}],
                },
            )
            if is_ra:
                time.sleep(0.15)
            continue

        if action == "completion_edit":
            f = p["file"]
            rf = os.path.realpath(f)
            ln, col, ident, keep = p["line"], p["col"], p["ident"], p["keep"]
            del_start = col + keep
            removed = ident[keep:]
            versions[rf] = versions.get(rf, 1) + 1
            client.notify(
                "textDocument/didChange",
                {
                    "textDocument": {"uri": file_uri(f), "version": versions[rf]},
                    "contentChanges": [
                        {
                            "range": {
                                "start": {"line": ln, "character": del_start},
                                "end": {"line": ln, "character": col + len(ident)},
                            },
                            "text": "",
                        }
                    ],
                },
            )
            if is_ra:
                time.sleep(0.05)
            msg, ms = client.request(
                "textDocument/completion",
                {"textDocument": {"uri": file_uri(f)}, "position": {"line": ln, "character": del_start}},
            )
            res = msg.get("result")
            items = res.get("items", []) if isinstance(res, dict) else (res or [])
            resolved_item = None
            resolve_ms = 0.0
            if p.get("resolve"):
                target = _find_completion_item(items, p["expect_label"], p.get("expect_kind"))
                if target is not None:
                    r_msg, resolve_ms = client.request("completionItem/resolve", target)
                    resolved_item = r_msg.get("result") or target
            # Restore line immediately
            versions[rf] = versions.get(rf, 1) + 1
            client.notify(
                "textDocument/didChange",
                {
                    "textDocument": {"uri": file_uri(f), "version": versions[rf]},
                    "contentChanges": [
                        {
                            "range": {
                                "start": {"line": ln, "character": del_start},
                                "end": {"line": ln, "character": del_start},
                            },
                            "text": removed,
                        }
                    ],
                },
            )
            if is_ra:
                time.sleep(0.05)
            all_lats.append(ms)
            by_method["textDocument/completion"].append(ms)
            results[p["id"]] = {
                "ms": round(ms, 3),
                "resolve_ms": round(resolve_ms, 3),
                "items": items,
                "resolved": resolved_item,
            }
            continue

        if action == "completion_full_text":
            f = p["file"]
            rf = os.path.realpath(f)
            versions[rf] = versions.get(rf, 1) + 1
            client.notify(
                "textDocument/didChange",
                {
                    "textDocument": {"uri": file_uri(f), "version": versions[rf]},
                    "contentChanges": [{"text": p["edited_text"]}],
                },
            )
            if is_ra:
                time.sleep(0.12)
            msg, ms = client.request(
                "textDocument/completion",
                {"textDocument": {"uri": file_uri(f)}, "position": {"line": p["line"], "character": p["col"]}},
            )
            res = msg.get("result")
            items = res.get("items", []) if isinstance(res, dict) else (res or [])
            resolved_item = None
            resolve_ms = 0.0
            if p.get("resolve"):
                target = _find_completion_item(items, p["expect_label"], p.get("expect_kind"))
                if target is not None:
                    r_msg, resolve_ms = client.request("completionItem/resolve", target)
                    resolved_item = r_msg.get("result") or target
            versions[rf] = versions.get(rf, 1) + 1
            client.notify(
                "textDocument/didChange",
                {
                    "textDocument": {"uri": file_uri(f), "version": versions[rf]},
                    "contentChanges": [{"text": p["restore_text"]}],
                },
            )
            if is_ra:
                time.sleep(0.10)
            all_lats.append(ms)
            by_method["textDocument/completion"].append(ms)
            results[p["id"]] = {
                "ms": round(ms, 3),
                "resolve_ms": round(resolve_ms, 3),
                "items": items,
                "resolved": resolved_item,
            }
            continue

        if action == "rename":
            prep_params = {
                "textDocument": p["params"]["textDocument"],
                "position": p["params"]["position"],
            }
            p_msg, p_ms = client.request("textDocument/prepareRename", prep_params)
            r_msg, r_ms = client.request("textDocument/rename", p["params"])
            all_lats.append(p_ms)
            all_lats.append(r_ms)
            by_method["textDocument/prepareRename"].append(p_ms)
            by_method["textDocument/rename"].append(r_ms)
            results[p["id"]] = {
                "ms": round(p_ms + r_ms, 3),
                "prepare": p_msg.get("result"),
                "prepare_error": p_msg.get("error"),
                "rename": r_msg.get("result"),
                "rename_error": r_msg.get("error"),
            }
            continue

        if action == "callHierarchy":
            prep_msg, prep_ms = client.request("textDocument/prepareCallHierarchy", p["params"])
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
            results[p["id"]] = {
                "ms": round(prep_ms + in_ms + out_ms, 3),
                "prepare": items,
                "incoming": inc,
                "outgoing": outc,
            }
            continue

        method = p["method"]
        msg, ms = client.request(method, p["params"])
        all_lats.append(ms)
        by_method[method].append(ms)
        results[p["id"]] = {
            "ms": round(ms, 3),
            "result": msg.get("result"),
            "error": msg.get("error"),
        }

    return results, all_lats, by_method


def _completion_base_label(item: dict[str, Any]) -> str:
    """Normalize RA labels like `haystack_builder()` / `Display (use std::fmt::Display)` -> `haystack_builder` / `Display`."""
    lbl = item.get("filterText") or item.get("label") or ""
    lbl = lbl.split("(")[0].strip()
    return lbl


def _find_completion_item(
    items: list[dict[str, Any]],
    expect_label: str,
    expect_kind: int | None = None,
) -> dict[str, Any] | None:
    for it in items:
        if _completion_base_label(it) == expect_label:
            if expect_kind is None or it.get("kind") == expect_kind:
                return it
    return None


_LSP_LINE_RE = re.compile(r"[^\r\n]*(?:\r\n|\r|\n|$)")
_USE_TOKEN_RE = re.compile(r"\s*(?:(::)|(\{|\}|,|\*)|(r#[A-Za-z_][A-Za-z0-9_]*|[A-Za-z_][A-Za-z0-9_]*)|(\S))")
_USE_RESERVED_SEGS = frozenset(
    {
        "as", "use", "pub", "fn", "struct", "enum", "trait", "impl", "mod",
        "const", "static", "type", "let", "where", "for", "in", "if", "else",
        "match", "while", "loop", "return",
    }
)
_SCAN_TOKEN_RE = re.compile(r"::|->|=>|r#[A-Za-z_][A-Za-z0-9_]*|[A-Za-z_][A-Za-z0-9_]*|[{}()\[\];.<>]")
_ITEM_MODIFIER_KWS = frozenset({"pub", "unsafe", "async", "const", "default", "auto", "extern"})
_NO_USE_BLOCK_KWS = frozenset({"impl", "trait", "struct", "enum", "union", "match"})
_ITEM_START_KWS = frozenset(
    {"fn", "struct", "enum", "union", "trait", "impl", "mod", "use", "pub", "const", "static", "type", "extern"}
)


def _split_lsp_lines(text: str) -> list[str]:
    lines: list[str] = []
    pos = 0
    n = len(text)
    while pos < n:
        m = _LSP_LINE_RE.match(text, pos)
        assert m is not None
        lines.append(m.group(0))
        pos = m.end()
    return lines


def _utf16_line_col_to_offset(text: str, line: Any, col_utf16: Any) -> int | None:
    if (
        isinstance(line, bool)
        or isinstance(col_utf16, bool)
        or not isinstance(line, int)
        or not isinstance(col_utf16, int)
        or line < 0
        or col_utf16 < 0
    ):
        return None
    lines = _split_lsp_lines(text)
    if line == len(lines):
        if col_utf16 == 0 and (not lines or lines[-1].endswith(("\n", "\r"))):
            return len(text)
        return None
    if line > len(lines):
        return None
    line_start = sum(len(l) for l in lines[:line])
    line_body = lines[line].rstrip("\r\n")
    u16 = line_body.encode("utf-16-le")
    if col_utf16 > len(u16) // 2:
        return None
    try:
        prefix = u16[: col_utf16 * 2].decode("utf-16-le")
    except UnicodeDecodeError:
        return None
    return line_start + len(prefix)


def _resolve_lsp_text_edits(
    text: str,
    edits: list[dict[str, Any]],
) -> list[tuple[int, int, int, str]] | None:
    if not isinstance(edits, list):
        return None
    resolved: list[tuple[int, int, int, str]] = []
    for idx, edit in enumerate(edits):
        if not isinstance(edit, dict):
            return None
        rng = edit.get("range")
        new_text = edit.get("newText")
        if not isinstance(rng, dict) or not isinstance(new_text, str):
            return None
        st = rng.get("start")
        en = rng.get("end")
        if not isinstance(st, dict) or not isinstance(en, dict):
            return None
        s_off = _utf16_line_col_to_offset(text, st.get("line"), st.get("character"))
        e_off = _utf16_line_col_to_offset(text, en.get("line"), en.get("character"))
        if s_off is None or e_off is None or s_off > e_off:
            return None
        resolved.append((s_off, e_off, idx, new_text))

    ordered = sorted(resolved, key=lambda x: (x[0], x[1], x[2]))
    for a, b in zip(ordered, ordered[1:]):
        if a[1] > b[0]:
            return None
    return ordered


def _apply_lsp_text_edits(
    text: str,
    edits: list[dict[str, Any]],
    track_offset: int | None = None,
) -> tuple[str, int | None] | None:
    ordered = _resolve_lsp_text_edits(text, edits)
    if ordered is None:
        return None

    new_track = track_offset
    if new_track is not None:
        delta = 0
        for s_off, e_off, _idx, new_text in ordered:
            if e_off <= track_offset:
                delta += len(new_text) - (e_off - s_off)
            elif s_off < track_offset < e_off:
                delta += (s_off - track_offset) + len(new_text)
        new_track = track_offset + delta

    out = text
    for s_off, e_off, _idx, new_text in reversed(ordered):
        out = out[:s_off] + new_text + out[e_off:]
    return out, new_track


def _strip_rust_comments_and_literals(src: str) -> str:
    """Replace Rust comments and string/char literals with spaces, preserving length and newlines."""
    out: list[str] = []
    n = len(src)
    i = 0

    def is_ident_char(ch: str) -> bool:
        return ch == "_" or ch.isalnum()

    while i < n:
        ch = src[i]
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            depth = 1
            out.extend([" ", " "])
            i += 2
            while i < n and depth > 0:
                if src[i] == "/" and i + 1 < n and src[i + 1] == "*":
                    depth += 1
                    out.extend([" ", " "])
                    i += 2
                elif src[i] == "*" and i + 1 < n and src[i + 1] == "/":
                    depth -= 1
                    out.extend([" ", " "])
                    i += 2
                else:
                    out.append("\n" if src[i] == "\n" else " ")
                    i += 1
            continue
        raw_prefix = 0
        if i == 0 or not is_ident_char(src[i - 1]):
            if ch == "r":
                raw_prefix = 1
            elif ch in ("b", "c") and i + 1 < n and src[i + 1] == "r":
                raw_prefix = 2
        if raw_prefix:
            j = i + raw_prefix
            hashes = 0
            while j < n and src[j] == "#":
                hashes += 1
                j += 1
            if j < n and src[j] == '"':
                j += 1
                closing = '"' + "#" * hashes
                end = src.find(closing, j)
                end = n if end < 0 else end + len(closing)
                for k in range(i, end):
                    out.append("\n" if src[k] == "\n" else " ")
                i = end
                continue
        str_prefix = 0
        if ch == '"':
            str_prefix = 1
        elif ch in ("b", "c") and (i == 0 or not is_ident_char(src[i - 1])) and i + 1 < n and src[i + 1] == '"':
            str_prefix = 2
        if str_prefix:
            out.extend([" "] * str_prefix)
            i += str_prefix
            while i < n:
                if src[i] == "\\" and i + 1 < n:
                    out.append(" ")
                    out.append("\n" if src[i + 1] == "\n" else " ")
                    i += 2
                elif src[i] == '"':
                    out.append(" ")
                    i += 1
                    break
                else:
                    out.append("\n" if src[i] == "\n" else " ")
                    i += 1
            continue
        chr_prefix = 0
        if ch == "'":
            chr_prefix = 1
        elif ch == "b" and (i == 0 or not is_ident_char(src[i - 1])) and i + 1 < n and src[i + 1] == "'":
            chr_prefix = 2
        if chr_prefix:
            j = i + chr_prefix
            end = -1
            if j < n and src[j] == "\\":
                k = j + 1
                if k < n and src[k] == "u" and k + 1 < n and src[k + 1] == "{":
                    close_b = src.find("}", k + 2)
                    if close_b != -1 and close_b + 1 < n and src[close_b + 1] == "'":
                        end = close_b + 2
                elif k < n and src[k] == "x" and k + 3 < n and src[k + 3] == "'":
                    end = k + 4
                elif k + 1 < n and src[k + 1] == "'":
                    end = k + 2
            elif j + 1 < n and src[j] not in ("'", "\n", "\r") and src[j + 1] == "'":
                end = j + 2
            if end != -1:
                for k in range(i, end):
                    out.append("\n" if src[k] == "\n" else " ")
                i = end
                continue
        out.append(ch)
        i += 1

    return "".join(out)


def _parse_use_tree(tree_str: str) -> set[str] | None:
    """Expand a Rust `use` tree into canonical imported paths, returning None on syntax errors."""
    tokens: list[str] = []
    pos = 0
    n = len(tree_str)
    while pos < n:
        m = _USE_TOKEN_RE.match(tree_str, pos)
        if not m:
            break
        if m.group(4) is not None:
            return None
        tok = m.group(1) or m.group(2) or m.group(3)
        if tok is not None:
            tokens.append(tok)
        pos = m.end()
    if not tokens:
        return None

    idx = 0

    def is_path_ident(tok: str) -> bool:
        return tok not in ("::", "{", "}", ",", "*", "_") and tok not in _USE_RESERVED_SEGS

    def is_alias_ident(tok: str) -> bool:
        return tok == "_" or (is_path_ident(tok) and tok not in ("self", "super", "crate"))

    def parse_node(prefix: list[str], allow_leading_colon: bool, in_group: bool) -> set[str] | None:
        nonlocal idx
        if idx >= len(tokens):
            return None
        if allow_leading_colon and tokens[idx] == "::":
            idx += 1
            if idx >= len(tokens):
                return None
        tok = tokens[idx]
        if tok == "*":
            if not prefix:
                return None
            idx += 1
            return {"::".join(prefix + ["*"])}
        if tok == "{":
            idx += 1
            out: set[str] = set()
            while idx < len(tokens) and tokens[idx] != "}":
                sub = parse_node(prefix, allow_leading_colon=(not prefix), in_group=True)
                if sub is None:
                    return None
                out.update(sub)
                if idx < len(tokens) and tokens[idx] == ",":
                    idx += 1
                elif idx < len(tokens) and tokens[idx] == "}":
                    break
                else:
                    return None
            if idx >= len(tokens) or tokens[idx] != "}":
                return None
            idx += 1
            return out
        if not is_path_ident(tok):
            return None
        idx += 1
        if idx < len(tokens) and tokens[idx] == "::":
            if tok == "self" and prefix:
                return None
            if tok == "crate" and prefix:
                return None
            if tok == "super" and any(p != "super" for p in prefix):
                return None
            idx += 1
            return parse_node(prefix + [tok], allow_leading_colon=False, in_group=False)
        if tok in ("crate", "super"):
            return None
        if tok == "self":
            if not (in_group and prefix):
                return None
            base = prefix
        else:
            base = prefix + [tok]
        if not base:
            return None
        if idx < len(tokens) and tokens[idx] == "as":
            idx += 1
            if idx >= len(tokens) or not is_alias_ident(tokens[idx]):
                return None
            alias = tokens[idx]
            idx += 1
            return {f"{'::'.join(base)} as {alias}"}
        return {"::".join(base)}

    result = parse_node([], allow_leading_colon=True, in_group=False)
    if result is None or idx != len(tokens):
        return None
    return result


def _classify_brace_block(toks: list[re.Match[str]], t: int) -> str:
    """Classify the Rust brace block opened at token index `t` as `'mod'`, `'no_use'`, or `'block'`."""
    header_rev: list[str] = []
    p_depth = 0
    b_depth = 0
    k = t - 1
    while k >= 0:
        tok = toks[k].group(0)
        if tok == ")":
            p_depth += 1
        elif tok == "(":
            if p_depth == 0:
                break
            p_depth -= 1
        elif tok == "]":
            b_depth += 1
        elif tok == "[":
            if b_depth == 0:
                break
            b_depth -= 1
        elif p_depth == 0 and b_depth == 0:
            if tok in (";", "{", "}"):
                break
            header_rev.append(tok)
        k -= 1
    header = list(reversed(header_rev))
    i = 0
    saw_extern = False
    while i < len(header) and header[i] in _ITEM_MODIFIER_KWS:
        if header[i] == "extern":
            saw_extern = True
        i += 1
    if i >= len(header):
        return "no_use" if saw_extern else "block"
    kw = header[i]
    if kw == "mod":
        return "mod"
    if kw in _NO_USE_BLOCK_KWS:
        return "no_use"
    return "block"


def _preceding_use_modifiers(cleaned: str, toks: list[re.Match[str]], t: int) -> tuple[bool, bool]:
    """Return `(is_cfg_gated, is_pub)` for a `use` keyword at token index `t`."""
    is_pub = False
    is_cfg = False
    k = t - 1
    if k >= 0 and toks[k].group(0) == ")":
        depth = 1
        j = k - 1
        while j >= 0 and depth > 0:
            tj = toks[j].group(0)
            if tj == ")":
                depth += 1
            elif tj == "(":
                depth -= 1
            j -= 1
        if depth == 0 and j >= 0 and toks[j].group(0) == "pub":
            is_pub = True
            k = j - 1
    elif k >= 0 and toks[k].group(0) == "pub":
        is_pub = True
        k -= 1

    while k >= 0 and toks[k].group(0) == "]":
        depth = 1
        j = k - 1
        while j >= 0 and depth > 0:
            tj = toks[j].group(0)
            if tj == "]":
                depth += 1
            elif tj == "[":
                depth -= 1
            j -= 1
        if depth != 0:
            break
        b_open = j + 1
        p = toks[b_open].start() - 1
        while p >= 0 and cleaned[p].isspace():
            p -= 1
        if p < 0 or cleaned[p] != "#":
            break
        if b_open + 1 < k and toks[b_open + 1].group(0) in ("cfg", "cfg_attr"):
            is_cfg = True
        k = b_open - 1

    return is_cfg, is_pub


def _scan_use_context(src: str, target_offset: int | None = None) -> dict[str, Any]:
    """Analyze Rust `use` statements visible at `target_offset` along with non-`use` skeleton & spans."""
    cleaned = _strip_rust_comments_and_literals(src)
    toks = list(_SCAN_TOKEN_RE.finditer(cleaned))
    block_stack: list[tuple[int, str]] = []
    block_close: dict[int, int] = {}
    block_kind: dict[int, str] = {}
    mod_blocks: set[int] = set()
    all_blocks: list[int] = []
    # Each entry: (enclosing_opens, tree_str_or_none, is_cfg, is_pub, span_start, span_end)
    use_stmts: list[tuple[list[int], str | None, bool, bool, int, int]] = []
    paren_depth = 0
    bracket_depth = 0

    t = 0
    ntoks = len(toks)
    while t < ntoks:
        m = toks[t]
        tok = m.group(0)
        if tok == "(":
            paren_depth += 1
        elif tok == ")":
            paren_depth = max(0, paren_depth - 1)
        elif tok == "[":
            bracket_depth += 1
        elif tok == "]":
            bracket_depth = max(0, bracket_depth - 1)
        elif tok == "{":
            kind = _classify_brace_block(toks, t)
            block_stack.append((m.start(), kind))
            block_kind[m.start()] = kind
            all_blocks.append(m.start())
            if kind == "mod":
                mod_blocks.add(m.start())
        elif tok == "}":
            if block_stack:
                open_pos, _ = block_stack.pop()
                block_close[open_pos] = m.end()
        elif (
            tok == "use"
            and paren_depth == 0
            and bracket_depth == 0
            and (t == 0 or toks[t - 1].group(0) not in (".", "::"))
            and (t + 1 >= ntoks or toks[t + 1].group(0) != "<")
        ):
            is_cfg, is_pub = _preceding_use_modifiers(cleaned, toks, t)
            scan = m.end()
            use_braces = 0
            semi_pos = -1
            end_pos = -1
            while scan < len(cleaned):
                c = cleaned[scan]
                if c == "{":
                    use_braces += 1
                elif c == "}":
                    if use_braces == 0:
                        end_pos = scan
                        break
                    use_braces -= 1
                elif c == ";":
                    semi_pos = scan
                    break
                scan += 1
            enclosing = [b[0] for b in block_stack]
            if semi_pos < 0 or use_braces != 0:
                use_stmts.append((enclosing, None, is_cfg, is_pub, m.start(), -1))
                # Advance up to the earliest enclosing `}` / next item keyword so subsequent blocks stay balanced.
                stop_pos = end_pos if end_pos >= 0 else (semi_pos + 1 if semi_pos >= 0 else len(cleaned))
                next_t = t + 1
                while next_t < ntoks and toks[next_t].start() < stop_pos:
                    if toks[next_t].group(0) in _ITEM_START_KWS:
                        break
                    next_t += 1
                t = next_t
                continue
            use_stmts.append((enclosing, cleaned[m.end() : semi_pos], is_cfg, is_pub, m.start(), semi_pos + 1))
            while t < ntoks and toks[t].start() <= semi_pos:
                t += 1
            continue
        t += 1

    min_mod_open: int | None = None
    if target_offset is not None:
        for open_pos in all_blocks:
            close_pos = block_close.get(open_pos, len(cleaned) + 1)
            if open_pos in mod_blocks and open_pos < target_offset < close_pos:
                min_mod_open = open_pos

    imports: set[str] = set()
    cfg_imports: set[str] = set()
    pub_imports: set[str] = set()
    invalid_count = 0
    editable_use_spans: list[tuple[int, int]] = []
    skeleton_blank_spans: list[tuple[int, int]] = []

    for enclosing, tree_str, is_cfg, is_pub, span_start, span_end in use_stmts:
        if target_offset is None:
            if enclosing:
                continue
        else:
            if any(not (op < target_offset < block_close.get(op, len(cleaned) + 1)) for op in enclosing):
                continue
            if min_mod_open is not None and min_mod_open not in enclosing:
                continue
        # `use` items are illegal directly inside `impl` / `trait` / `struct` / `enum` / `union` / `match` / `extern`.
        if enclosing and block_kind.get(enclosing[-1]) == "no_use":
            invalid_count += 1
            continue
        if tree_str is None:
            invalid_count += 1
            continue
        parsed = _parse_use_tree(tree_str)
        if parsed is None:
            invalid_count += 1
            continue
        if is_pub:
            pub_imports.update(parsed)
        if is_cfg:
            cfg_imports.update(parsed)
        else:
            imports.update(parsed)
        if not is_cfg and not is_pub:
            editable_use_spans.append((span_start, span_end))
            skeleton_blank_spans.append((span_start, span_end))

    def _blank_spans(text: str, spans: list[tuple[int, int]]) -> str:
        if not spans:
            return text
        buf = list(text)
        for s_pos, e_pos in spans:
            for i in range(s_pos, e_pos):
                if buf[i] != "\n":
                    buf[i] = " "
        return "".join(buf)

    skeleton_tokens = _blank_spans(cleaned, skeleton_blank_spans).split()
    raw_blanked = _blank_spans(src, editable_use_spans)
    return {
        "imports": imports,
        "cfg_imports": cfg_imports,
        "pub_imports": pub_imports,
        "invalid_count": invalid_count,
        "skeleton_tokens": skeleton_tokens,
        "raw_blanked": raw_blanked,
    }


def _extract_imported_paths(src: str, target_offset: int | None = None) -> tuple[set[str], bool]:
    """Return `(imported_paths, all_in_scope_uses_valid)` for unconditional `use` items visible at `target_offset`."""
    ctx = _scan_use_context(src, target_offset=target_offset)
    return ctx["imports"], ctx["invalid_count"] == 0


def _probe_completion_context(probe: dict[str, Any]) -> tuple[str | None, int | None, int | None]:
    if "edited_text" in probe:
        return probe["edited_text"], probe.get("line"), probe.get("col")
    if probe.get("action") == "completion_edit" and probe.get("file") and os.path.isfile(probe["file"]):
        src = open(probe["file"], encoding="utf-8").read()
        ln, col, ident, keep = probe["line"], probe["col"], probe["ident"], probe["keep"]
        del_start = col + keep
        applied = _apply_lsp_text_edits(
            src,
            [
                {
                    "range": {
                        "start": {"line": ln, "character": del_start},
                        "end": {"line": ln, "character": col + len(ident)},
                    },
                    "newText": "",
                }
            ],
        )
        if applied is not None:
            return applied[0], ln, del_start
    return None, probe.get("line"), probe.get("col")


def _verify_auto_import_edits(
    import_req: str,
    edits: list[dict[str, Any]],
    base_text: str | None = None,
    cursor_line: int | None = None,
    cursor_col: int | None = None,
) -> bool:
    """Verify `additionalTextEdits` semantically introduces `import_req` (plain or grouped `use` merge)."""
    norm_req = import_req.strip()
    if norm_req.startswith("::"):
        norm_req = norm_req[2:]
    if not norm_req or not edits:
        return False

    if base_text is not None:
        if (cursor_line is None) != (cursor_col is None):
            return False
        before_cursor = (
            _utf16_line_col_to_offset(base_text, cursor_line, cursor_col)
            if cursor_line is not None and cursor_col is not None
            else None
        )
        if cursor_line is not None and before_cursor is None:
            return False
        ordered = _resolve_lsp_text_edits(base_text, edits)
        if ordered is None:
            return False
        applied = _apply_lsp_text_edits(base_text, edits, track_offset=before_cursor)
        if applied is None:
            return False
        after_text, after_cursor = applied
        before_ctx = _scan_use_context(base_text, target_offset=before_cursor)
        after_ctx = _scan_use_context(after_text, target_offset=after_cursor)
        if after_ctx["invalid_count"] > before_ctx["invalid_count"]:
            return False
        # Every replaced slice in `base_text` may only span whitespace or in-scope private non-cfg `use` items.
        raw_blanked = before_ctx["raw_blanked"]
        for s_off, e_off, _idx, _nt in ordered:
            if s_off < e_off and raw_blanked[s_off:e_off].strip():
                return False
        # Non-`use` code outside in-scope private non-cfg `use` statements must remain untouched.
        if before_ctx["skeleton_tokens"] != after_ctx["skeleton_tokens"]:
            return False
        if not before_ctx["imports"].issubset(after_ctx["imports"]):
            return False
        if before_ctx["cfg_imports"] != after_ctx["cfg_imports"]:
            return False
        if before_ctx["pub_imports"] != after_ctx["pub_imports"]:
            return False
        return norm_req in (after_ctx["imports"] - before_ctx["imports"])

    for edit in edits:
        if not isinstance(edit, dict):
            continue
        new_text = edit.get("newText")
        if not isinstance(new_text, str):
            continue
        ctx = _scan_use_context(new_text)
        if (
            ctx["invalid_count"] == 0
            and not ctx["skeleton_tokens"]
            and not ctx["cfg_imports"]
            and not ctx["pub_imports"]
            and norm_req in ctx["imports"]
        ):
            return True
    return False


def _extract_rename_edits(ws_edit: dict[str, Any] | None) -> set[tuple[str, int, int, int, int, str]]:
    edits: set[tuple[str, int, int, int, int, str]] = set()
    if not isinstance(ws_edit, dict):
        return edits
    changes = ws_edit.get("changes")
    if isinstance(changes, dict):
        for uri, text_edits in changes.items():
            rp = uri_to_realpath(uri)
            for te in text_edits or []:
                r = te["range"]
                edits.add((rp, r["start"]["line"], r["start"]["character"], r["end"]["line"], r["end"]["character"], te["newText"]))
    doc_changes = ws_edit.get("documentChanges")
    if isinstance(doc_changes, list):
        for dc in doc_changes:
            if isinstance(dc, dict) and "textDocument" in dc and "edits" in dc:
                rp = uri_to_realpath(dc["textDocument"]["uri"])
                for te in dc["edits"] or []:
                    r = te["range"]
                    edits.add((rp, r["start"]["line"], r["start"]["character"], r["end"]["line"], r["end"]["character"], te["newText"]))
    return edits


def _unpack_selection_chain(sr: dict[str, Any] | None) -> list[tuple[int, int, int, int]]:
    out: list[tuple[int, int, int, int]] = []
    cur = sr
    seen = 0
    while isinstance(cur, dict) and "range" in cur and seen < 64:
        r = cur["range"]
        out.append((r["start"]["line"], r["start"]["character"], r["end"]["line"], r["end"]["character"]))
        cur = cur.get("parent")
        seen += 1
    return out


def _is_monotonic_chain(chain: list[tuple[int, int, int, int]]) -> bool:
    for a, b in zip(chain, chain[1:]):
        if (b[0], b[1]) > (a[0], a[1]) or (b[2], b[3]) < (a[2], a[3]):
            return False
    return bool(chain)


def compare_extended_probe(
    probe: dict[str, Any],
    cand_entry: dict[str, Any],
    ra_entry: dict[str, Any],
    ws_root: str,
) -> dict[str, Any]:
    cat = probe["category"]
    pid = probe["id"]
    cand_ms = cand_entry["ms"]
    ra_ms = ra_entry["ms"]

    if cat == "signatureHelp":
        lr = cand_entry.get("result") or {}
        rr = ra_entry.get("result") or {}
        l_sigs = lr.get("signatures") or []
        r_sigs = rr.get("signatures") or []
        l_sig = l_sigs[lr.get("activeSignature", 0)] if l_sigs else None
        r_sig = r_sigs[rr.get("activeSignature", 0)] if r_sigs else None
        l_params = len(l_sig.get("parameters") or []) if l_sig else 0
        r_params = len(r_sig.get("parameters") or []) if r_sig else 0
        l_ap = lr.get("activeParameter", 0)
        r_ap = rr.get("activeParameter", 0)
        if l_sig and r_sig and l_params == r_params and l_ap == r_ap:
            status = "EXACT_MATCH"
        elif l_sig and r_sig and l_params == r_params:
            status = "PARTIAL"
        else:
            status = "MISMATCH"
        l_lbl = (l_sig or {}).get("label", "")[:60]
        r_lbl = (r_sig or {}).get("label", "")[:60]
        note = f"params(C={l_params},RA={r_params}) active(C={l_ap},RA={r_ap}) C={l_lbl!r} | RA={r_lbl!r}"
        return {"id": pid, "category": cat, "status": status, "cand_ms": cand_ms, "ra_ms": ra_ms, "note": note}

    if cat == "completion":
        exp = probe["expect_label"]
        exp_kind = probe.get("expect_kind")
        l_items = cand_entry.get("items") or []
        r_items = ra_entry.get("items") or []
        l_idx = next((i for i, it in enumerate(l_items) if _completion_base_label(it) == exp and (exp_kind is None or it.get("kind") == exp_kind)), None)
        r_idx = next((i for i, it in enumerate(r_items) if _completion_base_label(it) == exp and (exp_kind is None or it.get("kind") == exp_kind)), None)
        import_req = probe.get("expect_import")
        imp_ok = True
        if import_req:
            l_res = cand_entry.get("resolved") or {}
            l_edits = l_res.get("additionalTextEdits") or []
            base_text, cursor_line, cursor_col = _probe_completion_context(probe)
            imp_ok = _verify_auto_import_edits(
                import_req,
                l_edits,
                base_text=base_text,
                cursor_line=cursor_line,
                cursor_col=cursor_col,
            )
        if l_idx is not None and r_idx is not None and l_idx < 5 and imp_ok:
            status = "EXACT_MATCH"
        elif l_idx is not None and imp_ok:
            status = "PARTIAL"
        else:
            status = "MISMATCH"
        note = f"expect={exp!r} rank(C={l_idx},RA={r_idx}) count(C={len(l_items)},RA={len(r_items)})"
        if import_req:
            note += f" auto_import={imp_ok}"
        return {"id": pid, "category": cat, "status": status, "cand_ms": cand_ms, "ra_ms": ra_ms, "note": note}

    if cat == "rename":
        l_edits = _extract_rename_edits(cand_entry.get("rename"))
        r_edits = _extract_rename_edits(ra_entry.get("rename"))
        l_prep_ok = cand_entry.get("prepare") is not None and cand_entry.get("prepare_error") is None
        r_prep_ok = ra_entry.get("prepare") is not None and ra_entry.get("prepare_error") is None
        if l_prep_ok and r_prep_ok and l_edits == r_edits and l_edits:
            status = "EXACT_MATCH"
            note = f"prepare=ok, exact {len(l_edits)} edits match 1:1"
        elif l_edits & r_edits:
            status = "PARTIAL"
            note = f"edits(C={len(l_edits)},RA={len(r_edits)},common={len(l_edits & r_edits)})"
        else:
            status = "MISMATCH"
            note = f"prep(C={l_prep_ok},RA={r_prep_ok}) edits(C={len(l_edits)},RA={len(r_edits)})"
        return {"id": pid, "category": cat, "status": status, "cand_ms": cand_ms, "ra_ms": ra_ms, "note": note}

    if cat == "foldingRange":
        l_ranges = {(x["startLine"], x["endLine"]) for x in (cand_entry.get("result") or []) if "startLine" in x and "endLine" in x}
        r_ranges = {(x["startLine"], x["endLine"]) for x in (ra_entry.get("result") or []) if "startLine" in x and "endLine" in x}
        # Compare multi-line structural folds (>= 2 lines)
        l_big = {p for p in l_ranges if p[1] - p[0] >= 2}
        r_big = {p for p in r_ranges if p[1] - p[0] >= 2}
        common = l_big & r_big
        recall = (len(common) / len(r_big)) if r_big else 1.0
        if l_ranges == r_ranges and l_ranges:
            status = "EXACT_MATCH"
        elif recall >= 0.70 and l_big:
            status = "MATCH_OVERLAP"
        elif common:
            status = "PARTIAL"
        else:
            status = "MISMATCH"
        note = f"folds(C={len(l_ranges)},RA={len(r_ranges)}) big_overlap={len(common)}/{len(r_big)} (R={recall:.2f})"
        return {"id": pid, "category": cat, "status": status, "cand_ms": cand_ms, "ra_ms": ra_ms, "note": note}

    if cat == "selectionRange":
        l_arr = cand_entry.get("result") or []
        r_arr = ra_entry.get("result") or []
        l_chain = _unpack_selection_chain(l_arr[0] if l_arr else None)
        r_chain = _unpack_selection_chain(r_arr[0] if r_arr else None)
        mono = _is_monotonic_chain(l_chain)
        common = set(l_chain) & set(r_chain)
        same_inner = bool(l_chain and r_chain and l_chain[0] == r_chain[0])
        if mono and same_inner and len(common) >= min(3, len(r_chain)):
            status = "EXACT_MATCH"
        elif mono and common:
            status = "MATCH_OVERLAP"
        else:
            status = "MISMATCH"
        note = f"levels(C={len(l_chain)},RA={len(r_chain)}) mono={mono} same_inner={same_inner} shared={len(common)}"
        return {"id": pid, "category": cat, "status": status, "cand_ms": cand_ms, "ra_ms": ra_ms, "note": note}

    return base_compare_probe(probe, cand_entry, ra_entry, ws_root)


def format_markdown(report: dict[str, Any]) -> str:
    o = report["rsym"]
    ra = report["rust_analyzer"]
    counts = o["summary_counts"]
    total = report["total_probes"]
    exact = counts.get("EXACT_MATCH", 0)
    acceptable = exact + counts.get("MATCH_OVERLAP", 0) + counts.get("LINE_DELTA", 0) + counts.get("PARTIAL", 0)
    mismatches = counts.get("MISMATCH", 0) + counts.get("SAME_FILE_DIFF_LINE", 0) + counts.get("UNSUPPORTED", 0)

    lines: list[str] = []
    lines.append("## Real-World Parity Guard: `rsym-lsp` vs `rust-analyzer` on `ripgrep 14.1.1`\n")
    lines.append(
        f"- Platform: `{report['platform']['system']} {report['platform']['machine']}` · "
        f"Reference Oracle: `{report['ra_version']}`"
    )
    lines.append(
        f"- Probes: `{total}` across 16 LSP capability families · "
        f"Exact: `{exact}/{total}` ({exact / total * 100:.1f}%) · "
        f"Exact+Overlap+Partial: `{acceptable}/{total}` · Mismatches: `{mismatches}`\n"
    )

    lines.append("### Server Performance & Memory (`ripgrep 14.1.1`)\n")
    lines.append("| Server | Cold Index (ms) | Warm Ready (ms) | Query P50 (ms) | Query P95 (ms) | Active RSS (MiB) |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
    lines.append(
        f"| `rsym-lsp` | {o['cold_index_ms']:.1f} | {o['ready_ms']:.1f} | {o['p50_ms']:.2f} | "
        f"{o['p95_ms']:.2f} | {o['mem'].get('ps_rss_mb', 0.0):.2f} |"
    )
    lines.append(
        f"| `rust-analyzer` | — | {ra['ready_ms']:.1f} | {ra['p50_ms']:.2f} | "
        f"{ra['p95_ms']:.2f} | {ra['mem'].get('ps_rss_mb', 0.0):.2f} |"
    )

    # Per-category breakdown
    by_cat: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for c in o["comparisons"]:
        by_cat[c["category"]][c["status"]] += 1

    lines.append("\n### Per-Capability Parity Summary\n")
    lines.append("| Capability | Total | Exact | Overlap/Partial | Mismatch |")
    lines.append("| :--- | ---: | ---: | ---: | ---: |")
    for cat, st_map in by_cat.items():
        ctot = sum(st_map.values())
        cex = st_map.get("EXACT_MATCH", 0)
        cov = st_map.get("MATCH_OVERLAP", 0) + st_map.get("LINE_DELTA", 0) + st_map.get("PARTIAL", 0)
        cmis = st_map.get("MISMATCH", 0) + st_map.get("SAME_FILE_DIFF_LINE", 0) + st_map.get("UNSUPPORTED", 0)
        lines.append(f"| `{cat}` | {ctot} | {cex} | {cov} | {cmis} |")

    non_exact = [c for c in o["comparisons"] if c["status"] != "EXACT_MATCH"]
    if non_exact:
        lines.append("\n### Non-Exact Probe Details\n")
        for c in non_exact:
            lines.append(f"- `[{c['status']}]` `{c['id']}` (rsym {c['cand_ms']:.1f}ms vs RA {c['ra_ms']:.1f}ms): {c['note']}")

    failures = report.get("gate_failures") or []
    if failures:
        lines.append("\n### Parity Gate Failures\n")
        for f in failures:
            lines.append(f"- {f}")

    lines.append(f"\n**Parity Verdict: {'FAIL' if failures else 'PASS'}**\n")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Full-scenario ripgrep 14.1.1 parity guard: rsym-lsp vs rust-analyzer")
    ap.add_argument(
        "--ripgrep-root",
        type=pathlib.Path,
        default=pathlib.Path(os.environ["RSYM_BENCH_RIPGREP_ROOT"]) if os.environ.get("RSYM_BENCH_RIPGREP_ROOT") else None,
        required=not bool(os.environ.get("RSYM_BENCH_RIPGREP_ROOT")),
        help="Path to BurntSushi/ripgrep 14.1.1 checkout",
    )
    ap.add_argument(
        "--bin-dir",
        type=pathlib.Path,
        default=pathlib.Path(REPO_ROOT) / "target/release",
        help="Directory containing `rsym` and `rsym-lsp` binaries",
    )
    ap.add_argument("--ra-bin", default=None, help="Explicit path to rust-analyzer binary")
    ap.add_argument("--max-mismatches", type=int, default=0, help="Maximum allowed MISMATCH/UNSUPPORTED probes (default: 0)")
    ap.add_argument("--min-exact-matches", type=int, default=40, help="Minimum required EXACT_MATCH probes (default: 40)")
    ap.add_argument("--min-inlay-exact-types", type=int, default=25, help="Minimum total exact inferred inlay type hints across ripgrep probes (default: 25)")
    ap.add_argument("--max-rsym-rss-mib", type=float, default=90.0, help="Hard ceiling for rsym-lsp active RSS on ripgrep (default: 90 MiB)")
    ap.add_argument("--max-rsym-p95-ms", type=float, default=60.0, help="Hard ceiling for rsym-lsp P95 query latency (default: 60 ms)")
    ap.add_argument("--fail-on-regression", action="store_true", help="Exit non-zero if any parity or budget gate fails")
    ap.add_argument("--json-out", type=pathlib.Path, default=None, help="Write full JSON report")
    ap.add_argument("--markdown-out", type=pathlib.Path, default=None, help="Write Markdown summary")
    args = ap.parse_args()

    rg_root = str(args.ripgrep_root.resolve())
    rsym_bin = str((args.bin_dir / "rsym").resolve())
    lsp_bin = str((args.bin_dir / "rsym-lsp").resolve())
    if not os.path.isfile(rsym_bin) or not os.path.isfile(lsp_bin):
        print(f"ERROR: missing rsym / rsym-lsp in {args.bin_dir}", file=sys.stderr)
        return 2

    ra_bin = find_ra_binary(args.ra_bin)
    ra_ver = subprocess.check_output([ra_bin, "--version"], text=True).strip()
    probes, preopen_files = build_ripgrep_probes(rg_root)

    client_caps = {
        "window": {"workDoneProgress": True},
        "experimental": {"serverStatusNotification": True},
        "textDocument": {
            "definition": {"linkSupport": False},
            "declaration": {"linkSupport": False},
            "typeDefinition": {"linkSupport": False},
            "implementation": {"linkSupport": False},
            "hover": {"contentFormat": ["markdown", "plaintext"]},
            "documentSymbol": {"hierarchicalDocumentSymbolSupport": True},
            "completion": {
                "completionItem": {
                    "snippetSupport": True,
                    "resolveSupport": {"properties": ["documentation", "detail", "additionalTextEdits"]},
                }
            },
            "signatureHelp": {"signatureInformation": {"parameterInformation": {"labelOffsetSupport": True}}},
            "rename": {"prepareSupport": True},
            "foldingRange": {"lineFoldingOnly": True},
            "selectionRange": {},
            "inlayHint": {},
            "callHierarchy": {},
        },
    }

    with tempfile.TemporaryDirectory(prefix="rsym-rg-parity-") as td:
        tmp_dir = os.path.realpath(td)
        manifest = os.path.join(rg_root, "Cargo.toml")
        world_path = os.path.join(tmp_dir, "ripgrep.world.ridx")
        cas_dir = os.path.join(tmp_dir, "shards")

        # 1. Cold-index ripgrep with rsym
        t0 = time.perf_counter()
        subprocess.check_output(
            [rsym_bin, "--json", "index", "--manifest-path", manifest, "--world", world_path, "--cache-dir", cas_dir],
            text=True,
        )
        rsym_cold_ms = (time.perf_counter() - t0) * 1000.0

        # 2. Run all 16 capability families on rsym-lsp
        t_rsym = time.perf_counter()
        rsym_client = GenericLspClient(
            [lsp_bin, "--manifest-path", manifest, "--world", world_path, "--cache-dir", cas_dir, "--no-diagnostics", "--no-proc-macros"]
        )
        try:
            o_init, o_init_ms = rsym_client.request("initialize", {"rootUri": file_uri(rg_root), "capabilities": client_caps})
            rsym_client.capabilities = o_init.get("result", {}).get("capabilities", {})
            rsym_client.notify("initialized", {})
            rsym_client.wait_rsym_ready(timeout=60.0)
            rsym_ready_ms = (time.perf_counter() - t_rsym) * 1000.0
            rsym_res, rsym_lats, _ = run_extended_probes(rsym_client, probes, preopen_files, is_ra=False)
            rsym_mem = measure_pid_memory(rsym_client.proc.pid)
        finally:
            rsym_client.close()

        # 3. Run the exact same 16 capability families on rust-analyzer
        t_ra = time.perf_counter()
        ra_client = GenericLspClient([ra_bin], cwd=rg_root)
        try:
            ra_init, ra_init_ms = ra_client.request(
                "initialize",
                {
                    "rootUri": file_uri(rg_root),
                    "capabilities": client_caps,
                    "initializationOptions": {
                        "checkOnSave": False,
                        "cargo": {"buildScripts": {"enable": True}},
                        "procMacro": {"enable": True},
                    },
                },
            )
            ra_client.capabilities = ra_init.get("result", {}).get("capabilities", {})
            ra_client.notify("initialized", {})
            ra_client.wait_ra_quiescent(timeout=240.0)
            ra_ready_ms = (time.perf_counter() - t_ra) * 1000.0
            ra_res, ra_lats, _ = run_extended_probes(ra_client, probes, preopen_files, is_ra=True)
            ra_mem = measure_pid_memory(ra_client.proc.pid)
        finally:
            ra_client.close()

    comps: list[dict[str, Any]] = []
    counts: dict[str, int] = defaultdict(int)
    for p in probes:
        if "id" not in p:
            continue
        c = compare_extended_probe(p, rsym_res[p["id"]], ra_res[p["id"]], rg_root)
        comps.append(c)
        counts[c["status"]] += 1

    mismatches = counts.get("MISMATCH", 0) + counts.get("SAME_FILE_DIFF_LINE", 0) + counts.get("UNSUPPORTED", 0)
    exact = counts.get("EXACT_MATCH", 0)
    rsym_rss = float(rsym_mem.get("ps_rss_mb", 0.0))
    rsym_p95 = percentile(rsym_lats, 95)

    # Guard fine-grained quality inside PARTIAL probes too (inlayHint exact types & callHierarchy incoming).
    inlay_exact_types = 0
    for c in comps:
        if c["category"] == "inlayHint":
            m = re.search(r"exact_type_match=(\d+)/", c.get("note", ""))
            if m:
                inlay_exact_types += int(m.group(1))

    gate_failures: list[str] = []
    if mismatches > args.max_mismatches:
        gate_failures.append(f"Mismatches {mismatches} > allowed {args.max_mismatches}")
    if exact < args.min_exact_matches:
        gate_failures.append(f"Exact matches {exact}/{len(comps)} < required {args.min_exact_matches}")
    if inlay_exact_types < args.min_inlay_exact_types:
        gate_failures.append(f"Inlay exact type matches {inlay_exact_types} < required {args.min_inlay_exact_types}")
    if rsym_rss > args.max_rsym_rss_mib:
        gate_failures.append(f"rsym active RSS {rsym_rss:.2f} MiB > ceiling {args.max_rsym_rss_mib:.1f} MiB")
    if rsym_p95 > args.max_rsym_p95_ms:
        gate_failures.append(f"rsym query P95 {rsym_p95:.2f} ms > ceiling {args.max_rsym_p95_ms:.1f} ms")

    report = {
        "corpus": "ripgrep_14.1.1",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "platform": {"system": platform.system(), "machine": platform.machine(), "release": platform.release()},
        "ra_version": ra_ver,
        "total_probes": len(comps),
        "gate_failures": gate_failures,
        "rsym": {
            "cold_index_ms": round(rsym_cold_ms, 1),
            "warm_init_ms": round(o_init_ms, 2),
            "ready_ms": round(rsym_ready_ms, 1),
            "p50_ms": percentile(rsym_lats, 50),
            "p95_ms": rsym_p95,
            "max_ms": round(max(rsym_lats), 2) if rsym_lats else 0.0,
            "mem": rsym_mem,
            "summary_counts": dict(counts),
            "comparisons": comps,
        },
        "rust_analyzer": {
            "init_ms": round(ra_init_ms, 2),
            "ready_ms": round(ra_ready_ms, 1),
            "p50_ms": percentile(ra_lats, 50),
            "p95_ms": percentile(ra_lats, 95),
            "max_ms": round(max(ra_lats), 2) if ra_lats else 0.0,
            "mem": ra_mem,
        },
    }

    report = sanitize_parity_payload(report, rg_root)
    md = sanitize_parity_payload(format_markdown(report), rg_root)
    print(md)

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.markdown_out:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(md, encoding="utf-8")

    if args.fail_on_regression and gate_failures:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
