#!/usr/bin/env python3
"""
Full-codebase differential oracle benchmark:
  rsym (`rsym-lsp` + `rsym refs`) vs `rust-analyzer scip` ground truth.

Zero external Python dependencies: includes a pure-Python Protobuf wire decoder
for the SCIP schema (`Index`, `Metadata`, `ToolInfo`, `Document`, `Occurrence`,
`SymbolInformation`, `Relationship`).

Metrics captured per repository:
  1. Go-to-Definition (`textDocument/definition` via persistent `rsym-lsp`):
     - `exact_match_rate`: exact file + 0-based line match to SCIP definition
     - `same_file_diff_line_rate`: same file, within enclosing item span or +/-5 lines
     - `honest_unresolved_rate`: rsym returned empty/null (no hallucination)
     - `wrong_target_rate`: CRITICAL soundness guardrail (wrong file, or wrong item in same file)
     - Latency P50 / P95 (ms) and server RSS / Physical footprint (MiB)
  2. Find References (`rsym --json --fresh allow refs --limit 0`):
     - Micro & Macro Precision, Recall, F1 against SCIP workspace ground truth
     - Explicit honesty split for misses:
       * `honest_incomplete_miss`: rsym emitted non-empty `incomplete` or `truncated=true`
       * `target_unresolved_miss`: rsym failed to resolve the definition cursor (`target=null`)
       * `silent_miss`: CRITICAL guardrail — rsym claimed complete yet missed ground-truth refs!
     - Top concrete failure examples (`file:line:symbol`) per category.

Usage:
  python3 bench/scip_parity.py --def-samples 500 --ref-samples 100
  python3 bench/scip_parity.py --repos ripgrep-14.1.1 --verify-decoder
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BENCH_DIR = str(Path(__file__).resolve().parent)
REPO_ROOT = str(Path(__file__).resolve().parent.parent)
sys.path.insert(0, BENCH_DIR)

from parity_vs_ra import (  # noqa: E402
    GenericLspClient,
    file_uri,
    measure_pid_memory,
    percentile,
    uri_to_realpath,
)


def discover_ra_bin() -> str:
    env_bin = os.environ.get("RSYM_RA_BIN")
    if env_bin and os.path.isfile(env_bin):
        return env_bin
    for cmd in (["rustup", "which", "rust-analyzer"], ["rustup", "+1.100.1", "which", "rust-analyzer"]):
        try:
            out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
            if out and os.path.isfile(out):
                return out
        except Exception:
            continue
    return shutil.which("rust-analyzer") or "rust-analyzer"


def discover_toolchain_bin() -> str:
    for cmd in (["rustup", "which", "rustc"], ["rustup", "+1.100.1", "which", "rustc"]):
        try:
            out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
            if out and os.path.isfile(out):
                return str(Path(out).parent)
        except Exception:
            continue
    rustc = shutil.which("rustc")
    return str(Path(rustc).parent) if rustc else ""


DEFAULT_CORPORA_DIR = os.environ.get("RSYM_CORPORA_DIR") or str(Path(REPO_ROOT).parent / "rsym-corpora")
DEFAULT_RA_ROOT = (
    os.environ.get("RSYM_RA_ROOT")
    or os.environ.get("RSYM_BENCH_RA_ROOT")
    or str(Path(REPO_ROOT).parent / "rust-analyzer")
)
DEFAULT_SCIP_CACHE = os.path.join(DEFAULT_CORPORA_DIR, ".scip-cache")
DEFAULT_WORLDS_DIR = os.path.join(DEFAULT_CORPORA_DIR, ".rsym-worlds")
DEFAULT_CARGO_TARGETS = os.path.join(DEFAULT_CORPORA_DIR, ".cargo-targets")
HOLDOUT_CORPORA_DIR = os.path.join(DEFAULT_CORPORA_DIR, "holdout")
HOLDOUT_SCIP_CACHE = os.path.join(DEFAULT_SCIP_CACHE, "holdout")
HOLDOUT_WORLDS_DIR = os.path.join(DEFAULT_WORLDS_DIR, "holdout")
HOLDOUT_CARGO_TARGETS = os.path.join(tempfile.gettempdir(), "rsym-holdout-cargo-targets")
APPSTACK_CORPORA_DIR = os.path.join(DEFAULT_CORPORA_DIR, "appstack")
APPSTACK_SCIP_CACHE = os.path.join(DEFAULT_SCIP_CACHE, "appstack")
APPSTACK_WORLDS_DIR = os.path.join(DEFAULT_WORLDS_DIR, "appstack")
ALL_FEATURES_SCIP_CACHE = os.path.join(DEFAULT_SCIP_CACHE, "all-features")
ALL_FEATURES_WORLDS_DIR = os.path.join(DEFAULT_WORLDS_DIR, "all-features")
DEFAULT_RA_BIN = discover_ra_bin()
DEFAULT_TOOLCHAIN_BIN = discover_toolchain_bin()
DEFAULT_RSYM_BIN = os.path.join(REPO_ROOT, "target", "release", "rsym")
DEFAULT_LSP_BIN = os.path.join(REPO_ROOT, "target", "release", "rsym-lsp")
DEFAULT_OUT_PATH = os.path.join(REPO_ROOT, "bench", "results", "corpus_scip_parity.json")
HOLDOUT_OUT_PATH = os.path.join(REPO_ROOT, "bench", "results", "holdout_scip_parity.json")
APPSTACK_OUT_PATH = os.path.join(REPO_ROOT, "bench", "results", "appstack_scip_parity.json")
ALL_FEATURES_OUT_PATH = os.path.join(REPO_ROOT, "bench", "results", "all_features_scip_parity.json")
PROC_MACRO_COMPARE_OUT_PATH = os.path.join(REPO_ROOT, "bench", "results", "proc_macro_compare.json")

_LOCAL_ABS_PATH_RE = re.compile(
    r"(?:file://)?/(?:Users|Volumes|home)/[^\s\"'`,;)\]}>]+|[A-Za-z]:\\Users\\[^\s\"'`,;)\]}>]+"
)


def sanitize_output_path(
    value: str | None,
    *,
    repo_root: str = REPO_ROOT,
    corpora_dir: str = DEFAULT_CORPORA_DIR,
    ra_root: str = DEFAULT_RA_ROOT,
) -> str | None:
    """Convert any local filesystem path or file:// URI into a portable repo-relative or logical label."""
    if value is None:
        return None
    s = str(value)
    if not s:
        return s
    if s.startswith("catalog:"):
        rest = sanitize_output_path(
            s[len("catalog:") :],
            repo_root=repo_root,
            corpora_dir=corpora_dir,
            ra_root=ra_root,
        )
        return f"catalog:{rest}"
    if s.startswith("file://"):
        rest = sanitize_output_path(
            s[len("file://") :],
            repo_root=repo_root,
            corpora_dir=corpora_dir,
            ra_root=ra_root,
        )
        return f"file://{rest}"
    if not os.path.isabs(s) and not s.startswith("/") and not re.match(r"^[A-Za-z]:[\\/]", s):
        return s.replace("\\", "/")

    def _rel_under(path_str: str, root_str: str) -> str | None:
        if not root_str:
            return None
        for p_cand, r_cand in (
            (os.path.abspath(path_str), os.path.abspath(root_str)),
            (os.path.realpath(path_str), os.path.realpath(root_str)),
        ):
            try:
                if os.path.commonpath([p_cand, r_cand]) == r_cand:
                    rel = os.path.relpath(p_cand, r_cand)
                    return "." if rel == "." else rel.replace(os.sep, "/")
            except ValueError:
                continue
        return None

    rel_repo = _rel_under(s, repo_root)
    if rel_repo is not None:
        return rel_repo
    rel_corp = _rel_under(s, corpora_dir)
    if rel_corp is not None:
        return "<corpora>" if rel_corp == "." else f"<corpora>/{rel_corp}"
    rel_ra = _rel_under(s, ra_root)
    if rel_ra is not None:
        return "<rust-analyzer>" if rel_ra == "." else f"<rust-analyzer>/{rel_ra}"
    if "/.cache/rsym/" in s:
        return "<cache>/rsym/" + s.split("/.cache/rsym/", 1)[1].replace(os.sep, "/")
    for marker, prefix in (
        ("/holdout/", "<corpora>/holdout/"),
        ("/appstack/", "<corpora>/appstack/"),
        ("/.cargo-targets/", "<corpora>/.cargo-targets/"),
        ("/.scip-cache/", "<corpora>/.scip-cache/"),
        ("/.rsym-worlds/", "<corpora>/.rsym-worlds/"),
    ):
        if marker in s:
            return prefix + s.split(marker, 1)[1].replace(os.sep, "/")

    # Fallback for absolute paths outside known roots: never leak machine prefixes
    base = os.path.basename(s.replace("\\", "/").rstrip("/"))
    return base or "<path>"


_PATH_LIKE_KEYS = frozenset(
    {
        "rsym_bin",
        "rsym_lsp_bin",
        "lsp_bin",
        "ra_bin",
        "ra_source_root",
        "workspace_root",
        "ws_root",
        "world_path",
        "shards_dir",
        "project_root",
        "proc_macro_target_dir",
        "repo_path",
        "scip_file",
        "bin_dir",
        "baseline",
        "baseline_path",
    }
)


def sanitize_json_payload(
    obj: Any,
    *,
    repo_root: str = REPO_ROOT,
    corpora_dir: str = DEFAULT_CORPORA_DIR,
    ra_root: str = DEFAULT_RA_ROOT,
) -> Any:
    """Recursively scrub local machine absolute paths before serializing benchmark JSON."""
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if isinstance(v, str) and (
                k in _PATH_LIKE_KEYS
                or (k == "path" and (os.path.isabs(v) or v.startswith("/") or bool(re.match(r"^[A-Za-z]:[\\/]", v))))
            ):
                out[k] = sanitize_output_path(
                    v, repo_root=repo_root, corpora_dir=corpora_dir, ra_root=ra_root
                )
            else:
                out[k] = sanitize_json_payload(
                    v, repo_root=repo_root, corpora_dir=corpora_dir, ra_root=ra_root
                )
        return out
    if isinstance(obj, list):
        return [
            sanitize_json_payload(x, repo_root=repo_root, corpora_dir=corpora_dir, ra_root=ra_root)
            for x in obj
        ]
    if isinstance(obj, str) and _LOCAL_ABS_PATH_RE.search(obj):
        return _LOCAL_ABS_PATH_RE.sub(
            lambda m: sanitize_output_path(
                m.group(0), repo_root=repo_root, corpora_dir=corpora_dir, ra_root=ra_root
            )
            or "<path>",
            obj,
        )
    return obj

DEFAULT_REPOS = [
    {"name": "rsym", "path": REPO_ROOT, "tier": "L1", "ref": "HEAD"},
    {"name": "ripgrep-14.1.1", "path": os.path.join(DEFAULT_CORPORA_DIR, "ripgrep-14.1.1"), "tier": "L2", "ref": "14.1.1"},
    {"name": "serde-1.0.228", "path": os.path.join(DEFAULT_CORPORA_DIR, "serde-1.0.228"), "tier": "L2", "ref": "v1.0.228"},
    {"name": "clap-4.5.60", "path": os.path.join(DEFAULT_CORPORA_DIR, "clap-4.5.60"), "tier": "L2", "ref": "v4.5.60"},
    {"name": "tokio-1.54.2", "path": os.path.join(DEFAULT_CORPORA_DIR, "tokio-1.54.2"), "tier": "L3", "ref": "tokio-1.54.2"},
]

HOLDOUT_REPOS = [
    {"name": "tower-0.5.3", "path": os.path.join(HOLDOUT_CORPORA_DIR, "tower-0.5.3"), "tier": "H1", "ref": "tower-0.5.3"},
    {"name": "hyper-1.9.0", "path": os.path.join(HOLDOUT_CORPORA_DIR, "hyper-1.9.0"), "tier": "H1", "ref": "v1.9.0"},
    {"name": "rust-analyzer", "path": DEFAULT_RA_ROOT, "tier": "H2", "ref": "5964147a2155"},
]

APPSTACK_REPOS = [
    {"name": "axum-0.7.9", "path": os.path.join(APPSTACK_CORPORA_DIR, "axum-0.7.9"), "tier": "A1", "ref": "axum-v0.7.9"},
    {"name": "tonic-0.12.3", "path": os.path.join(APPSTACK_CORPORA_DIR, "tonic-0.12.3"), "tier": "A1", "ref": "v0.12.3"},
    {"name": "sqlx-0.8.3", "path": os.path.join(APPSTACK_CORPORA_DIR, "sqlx-0.8.3"), "tier": "A1", "ref": "v0.8.3"},
]

ALL_FEATURES_REPOS = [
    {"name": "tower-0.5.3", "path": os.path.join(HOLDOUT_CORPORA_DIR, "tower-0.5.3"), "tier": "AF", "ref": "tower-0.5.3"},
    {"name": "hyper-1.9.0", "path": os.path.join(HOLDOUT_CORPORA_DIR, "hyper-1.9.0"), "tier": "AF", "ref": "v1.9.0"},
    {"name": "tokio-1.54.2", "path": os.path.join(DEFAULT_CORPORA_DIR, "tokio-1.54.2"), "tier": "AF", "ref": "tokio-1.54.2"},
]

# SCIP SymbolRole bitflags
ROLE_DEFINITION = 1
ROLE_IMPORT = 2
ROLE_WRITE_ACCESS = 4
ROLE_READ_ACCESS = 8
ROLE_GENERATED = 16
ROLE_TEST = 32
ROLE_FORWARD_DEFINITION = 64

# SCIP PositionEncoding values
POS_UNSPECIFIED = 0
POS_UTF8 = 1
POS_UTF16 = 2
POS_UTF32 = 3

SCIP_KIND_NAMES: dict[int, str] = {
    0: "Unspecified",
    3: "AssociatedType",
    4: "Attribute",
    8: "Constant",
    9: "Constructor",
    11: "Enum",
    12: "EnumMember",
    15: "Field",
    16: "File",
    17: "Function",
    25: "Macro",
    26: "Method",
    29: "Module",
    30: "Namespace",
    35: "Package",
    37: "Parameter",
    41: "Property",
    44: "SelfParameter",
    49: "Struct",
    53: "Trait",
    54: "Type",
    55: "TypeAlias",
    58: "TypeParameter",
    59: "Union",
    60: "Value",
    61: "Variable",
    66: "AbstractMethod",
    70: "TraitMethod",
    80: "StaticMethod",
    82: "StaticVariable",
}

IDENT_RE = re.compile(r"^(?:r#)?[A-Za-z_][A-Za-z0-9_]*$")
IMPL_TRAIT_MEMBER_RE = re.compile(r"impl#\[(?:`[^`]*`|[^\]]*)\]\[(?:`([^`<]+)(?:<[^`]*>)?`|([^\]]+))\](.+)$")
TRAIT_MEMBER_RE = re.compile(r"(?:^|[/ ])([A-Za-z_][A-Za-z0-9_]*)#([^/]+)$")
SCIP_CARGO_PKG_RE = re.compile(r"^rust-analyzer cargo ([^\s]+) ([^\s]+) ")
SKIP_QUERY_KEYWORDS = frozenset({"self", "super", "crate"})


# ---------------------------------------------------------------------------
# Pure-Python Protobuf Wire Decoder for SCIP
# ---------------------------------------------------------------------------


@dataclass
class ScipToolInfo:
    name: str = ""
    version: str = ""
    arguments: list[str] = field(default_factory=list)


@dataclass
class ScipMetadata:
    version: int = 0
    tool_info: ScipToolInfo = field(default_factory=ScipToolInfo)
    project_root: str = ""
    text_document_encoding: int = 0


@dataclass
class ScipRelationship:
    symbol: str = ""
    is_reference: bool = False
    is_implementation: bool = False
    is_type_definition: bool = False
    is_definition: bool = False


@dataclass
class ScipSymbolInfo:
    symbol: str = ""
    kind: int = 0
    display_name: str = ""
    enclosing_symbol: str = ""
    relationships: list[ScipRelationship] = field(default_factory=list)


@dataclass
class ScipOccurrence:
    range: list[int]
    symbol: str
    symbol_roles: int
    enclosing_range: list[int]


@dataclass
class ScipDocument:
    relative_path: str = ""
    language: str = ""
    position_encoding: int = POS_UTF8
    occurrences: list[ScipOccurrence] = field(default_factory=list)
    symbols: list[ScipSymbolInfo] = field(default_factory=list)


@dataclass
class ScipIndex:
    metadata: ScipMetadata = field(default_factory=ScipMetadata)
    documents: list[ScipDocument] = field(default_factory=list)
    external_symbols: list[ScipSymbolInfo] = field(default_factory=list)


def _read_varint(buf: memoryview, pos: int, end: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while pos < end:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7
        if shift > 70:
            raise ValueError(f"Malformed varint at byte offset {pos}")
    raise ValueError("Truncated varint in protobuf stream")


def _to_int32(val: int) -> int:
    val &= 0xFFFFFFFF
    return val - 0x100000000 if val >= 0x80000000 else val


def _skip_field(buf: memoryview, pos: int, end: int, wire_type: int) -> int:
    if wire_type == 0:  # Varint
        _, pos = _read_varint(buf, pos, end)
        return pos
    if wire_type == 1:  # 64-bit
        if pos + 8 > end:
            raise ValueError("Truncated 64-bit field")
        return pos + 8
    if wire_type == 2:  # Length-delimited
        length, pos = _read_varint(buf, pos, end)
        if pos + length > end:
            raise ValueError("Truncated length-delimited field")
        return pos + length
    if wire_type == 3:  # Start group (deprecated proto2)
        while pos < end:
            tag, pos = _read_varint(buf, pos, end)
            wt = tag & 0x7
            if wt == 4:
                return pos
            pos = _skip_field(buf, pos, end, wt)
        raise ValueError("Unterminated group in protobuf stream")
    if wire_type == 5:  # 32-bit
        if pos + 4 > end:
            raise ValueError("Truncated 32-bit field")
        return pos + 4
    raise ValueError(f"Unsupported protobuf wire type {wire_type} at offset {pos}")


def _read_packed_int32(buf: memoryview, start: int, end: int) -> list[int]:
    out: list[int] = []
    pos = start
    while pos < end:
        v, pos = _read_varint(buf, pos, end)
        out.append(_to_int32(v))
    return out


def _decode_str(buf: memoryview, start: int, end: int) -> str:
    return bytes(buf[start:end]).decode("utf-8", errors="replace")


def _parse_tool_info(buf: memoryview, start: int, end: int) -> ScipToolInfo:
    info = ScipToolInfo()
    pos = start
    while pos < end:
        tag, pos = _read_varint(buf, pos, end)
        fn = tag >> 3
        wt = tag & 0x7
        if fn == 1 and wt == 2:
            ln, pos = _read_varint(buf, pos, end)
            info.name = _decode_str(buf, pos, pos + ln)
            pos += ln
        elif fn == 2 and wt == 2:
            ln, pos = _read_varint(buf, pos, end)
            info.version = _decode_str(buf, pos, pos + ln)
            pos += ln
        elif fn == 3 and wt == 2:
            ln, pos = _read_varint(buf, pos, end)
            info.arguments.append(_decode_str(buf, pos, pos + ln))
            pos += ln
        else:
            pos = _skip_field(buf, pos, end, wt)
    return info


def _parse_metadata(buf: memoryview, start: int, end: int) -> ScipMetadata:
    meta = ScipMetadata()
    pos = start
    while pos < end:
        tag, pos = _read_varint(buf, pos, end)
        fn = tag >> 3
        wt = tag & 0x7
        if fn == 1 and wt == 0:
            v, pos = _read_varint(buf, pos, end)
            meta.version = _to_int32(v)
        elif fn == 2 and wt == 2:
            ln, pos = _read_varint(buf, pos, end)
            meta.tool_info = _parse_tool_info(buf, pos, pos + ln)
            pos += ln
        elif fn == 3 and wt == 2:
            ln, pos = _read_varint(buf, pos, end)
            meta.project_root = _decode_str(buf, pos, pos + ln)
            pos += ln
        elif fn == 4 and wt == 0:
            v, pos = _read_varint(buf, pos, end)
            meta.text_document_encoding = _to_int32(v)
        else:
            pos = _skip_field(buf, pos, end, wt)
    return meta


def _parse_relationship(buf: memoryview, start: int, end: int) -> ScipRelationship:
    rel = ScipRelationship()
    pos = start
    while pos < end:
        tag, pos = _read_varint(buf, pos, end)
        fn = tag >> 3
        wt = tag & 0x7
        if fn == 1 and wt == 2:
            ln, pos = _read_varint(buf, pos, end)
            rel.symbol = _decode_str(buf, pos, pos + ln)
            pos += ln
        elif fn == 2 and wt == 0:
            v, pos = _read_varint(buf, pos, end)
            rel.is_reference = bool(v)
        elif fn == 3 and wt == 0:
            v, pos = _read_varint(buf, pos, end)
            rel.is_implementation = bool(v)
        elif fn == 4 and wt == 0:
            v, pos = _read_varint(buf, pos, end)
            rel.is_type_definition = bool(v)
        elif fn == 5 and wt == 0:
            v, pos = _read_varint(buf, pos, end)
            rel.is_definition = bool(v)
        else:
            pos = _skip_field(buf, pos, end, wt)
    return rel


def _parse_symbol_info(buf: memoryview, start: int, end: int) -> ScipSymbolInfo:
    sym = ScipSymbolInfo()
    pos = start
    while pos < end:
        tag, pos = _read_varint(buf, pos, end)
        fn = tag >> 3
        wt = tag & 0x7
        if fn == 1 and wt == 2:
            ln, pos = _read_varint(buf, pos, end)
            sym.symbol = _decode_str(buf, pos, pos + ln)
            pos += ln
        elif fn == 4 and wt == 2:
            ln, pos = _read_varint(buf, pos, end)
            sym.relationships.append(_parse_relationship(buf, pos, pos + ln))
            pos += ln
        elif fn == 5 and wt == 0:
            v, pos = _read_varint(buf, pos, end)
            sym.kind = _to_int32(v)
        elif fn == 6 and wt == 2:
            ln, pos = _read_varint(buf, pos, end)
            sym.display_name = _decode_str(buf, pos, pos + ln)
            pos += ln
        elif fn == 8 and wt == 2:
            ln, pos = _read_varint(buf, pos, end)
            sym.enclosing_symbol = _decode_str(buf, pos, pos + ln)
            pos += ln
        else:
            pos = _skip_field(buf, pos, end, wt)
    return sym


def _parse_occurrence(buf: memoryview, start: int, end: int) -> ScipOccurrence:
    rng: list[int] = []
    symbol = ""
    roles = 0
    encl: list[int] = []
    pos = start
    while pos < end:
        tag, pos = _read_varint(buf, pos, end)
        fn = tag >> 3
        wt = tag & 0x7
        if fn == 1 and wt == 2:  # packed range
            ln, pos = _read_varint(buf, pos, end)
            rng.extend(_read_packed_int32(buf, pos, pos + ln))
            pos += ln
        elif fn == 1 and wt == 0:  # unpacked range
            v, pos = _read_varint(buf, pos, end)
            rng.append(_to_int32(v))
        elif fn == 2 and wt == 2:
            ln, pos = _read_varint(buf, pos, end)
            symbol = _decode_str(buf, pos, pos + ln)
            pos += ln
        elif fn == 3 and wt == 0:
            v, pos = _read_varint(buf, pos, end)
            roles = _to_int32(v)
        elif fn == 7 and wt == 2:  # packed enclosing_range
            ln, pos = _read_varint(buf, pos, end)
            encl.extend(_read_packed_int32(buf, pos, pos + ln))
            pos += ln
        elif fn == 7 and wt == 0:  # unpacked enclosing_range
            v, pos = _read_varint(buf, pos, end)
            encl.append(_to_int32(v))
        else:
            pos = _skip_field(buf, pos, end, wt)
    return ScipOccurrence(range=rng, symbol=symbol, symbol_roles=roles, enclosing_range=encl)


def _parse_document(buf: memoryview, start: int, end: int) -> ScipDocument:
    doc = ScipDocument()
    pos = start
    while pos < end:
        tag, pos = _read_varint(buf, pos, end)
        fn = tag >> 3
        wt = tag & 0x7
        if fn == 1 and wt == 2:
            ln, pos = _read_varint(buf, pos, end)
            doc.relative_path = _decode_str(buf, pos, pos + ln)
            pos += ln
        elif fn == 2 and wt == 2:
            ln, pos = _read_varint(buf, pos, end)
            doc.occurrences.append(_parse_occurrence(buf, pos, pos + ln))
            pos += ln
        elif fn == 3 and wt == 2:
            ln, pos = _read_varint(buf, pos, end)
            doc.symbols.append(_parse_symbol_info(buf, pos, pos + ln))
            pos += ln
        elif fn == 4 and wt == 2:
            ln, pos = _read_varint(buf, pos, end)
            doc.language = _decode_str(buf, pos, pos + ln)
            pos += ln
        elif fn == 6 and wt == 0:
            v, pos = _read_varint(buf, pos, end)
            doc.position_encoding = _to_int32(v)
        else:
            pos = _skip_field(buf, pos, end, wt)
    return doc


def parse_scip_file(path: str, parse_external: bool = False) -> ScipIndex:
    raw = open(path, "rb").read()
    buf = memoryview(raw)
    end = len(buf)
    idx = ScipIndex()
    pos = 0
    while pos < end:
        tag, pos = _read_varint(buf, pos, end)
        fn = tag >> 3
        wt = tag & 0x7
        if fn == 1 and wt == 2:
            ln, pos = _read_varint(buf, pos, end)
            idx.metadata = _parse_metadata(buf, pos, pos + ln)
            pos += ln
        elif fn == 2 and wt == 2:
            ln, pos = _read_varint(buf, pos, end)
            idx.documents.append(_parse_document(buf, pos, pos + ln))
            pos += ln
        elif fn == 3 and wt == 2:
            ln, pos = _read_varint(buf, pos, end)
            if parse_external:
                idx.external_symbols.append(_parse_symbol_info(buf, pos, pos + ln))
            pos += ln
        else:
            pos = _skip_field(buf, pos, end, wt)
    return idx


# ---------------------------------------------------------------------------
# Coordinate Conversion (SCIP UTF-8/UTF-16/UTF-32 <-> LSP UTF-16 <-> CLI UTF-8)
# ---------------------------------------------------------------------------


class FileLineTable:
    """Strict `\n`-delimited line byte table matching Rust's LineIndex."""

    def __init__(self) -> None:
        self._cache: dict[str, list[bytes]] = {}

    def get_lines(self, path: str) -> list[bytes]:
        lines = self._cache.get(path)
        if lines is None:
            data = open(path, "rb").read()
            lines = data.split(b"\n")
            self._cache[path] = lines
        return lines

    def decode_line(self, path: str, line_0: int) -> str:
        lines = self.get_lines(path)
        if 0 <= line_0 < len(lines):
            return lines[line_0].rstrip(b"\r").decode("utf-8", errors="replace")
        return ""


def _col_to_byte_and_utf16(line_bytes: bytes, col: int, pos_encoding: int) -> tuple[int, int] | None:
    if col < 0:
        return None
    if pos_encoding in (POS_UNSPECIFIED, POS_UTF8):
        if col > len(line_bytes):
            return None
        prefix_str = line_bytes[:col].decode("utf-8", errors="replace")
        u16 = len(prefix_str.encode("utf-16-le")) // 2
        return col, u16
    if pos_encoding == POS_UTF16:
        line_str = line_bytes.decode("utf-8", errors="replace")
        u16_bytes = line_str.encode("utf-16-le")
        if col * 2 > len(u16_bytes):
            return None
        prefix_str = u16_bytes[: col * 2].decode("utf-16-le", errors="replace")
        return len(prefix_str.encode("utf-8")), col
    if pos_encoding == POS_UTF32:
        line_str = line_bytes.decode("utf-8", errors="replace")
        if col > len(line_str):
            return None
        prefix_str = line_str[:col]
        return len(prefix_str.encode("utf-8")), len(prefix_str.encode("utf-16-le")) // 2
    return None


@dataclass(frozen=True)
class ResolvedOcc:
    realpath: str
    rel_path: str
    line_0: int
    end_line_0: int
    byte_col_0: int
    byte_end_col_0: int
    utf16_col_0: int
    token_text: str
    symbol: str
    symbol_roles: int
    encl_start_line: int
    encl_end_line: int


def unpack_scip_range(rng: list[int]) -> tuple[int, int, int, int] | None:
    if len(rng) == 3:
        return rng[0], rng[1], rng[0], rng[2]
    if len(rng) == 4:
        return rng[0], rng[1], rng[2], rng[3]
    return None


def decode_occurrence(
    lines: list[bytes],
    realpath: str,
    rel_path: str,
    occ: ScipOccurrence,
    pos_encoding: int,
) -> ResolvedOcc | None:
    unpacked = unpack_scip_range(occ.range)
    if unpacked is None:
        return None
    sl, sc, el, ec = unpacked
    if sl < 0 or sl >= len(lines) or el < sl or el >= len(lines):
        return None
    start_conv = _col_to_byte_and_utf16(lines[sl], sc, pos_encoding)
    if start_conv is None:
        return None
    start_byte, start_u16 = start_conv
    if sl == el:
        end_conv = _col_to_byte_and_utf16(lines[sl], ec, pos_encoding)
        if end_conv is None or end_conv[0] < start_byte:
            return None
        end_byte = end_conv[0]
        token_text = lines[sl][start_byte:end_byte].decode("utf-8", errors="replace")
    else:
        end_byte = start_byte
        token_text = ""

    encl_u = unpack_scip_range(occ.enclosing_range) if occ.enclosing_range else None
    encl_sl = encl_u[0] if encl_u else -1
    encl_el = encl_u[2] if encl_u else -1

    return ResolvedOcc(
        realpath=realpath,
        rel_path=rel_path,
        line_0=sl,
        end_line_0=el,
        byte_col_0=start_byte,
        byte_end_col_0=end_byte,
        utf16_col_0=start_u16,
        token_text=token_text,
        symbol=occ.symbol,
        symbol_roles=occ.symbol_roles,
        encl_start_line=encl_sl,
        encl_end_line=encl_el,
    )


def infer_symbol_kind_from_scip(symbol: str, sym_info: ScipSymbolInfo | None) -> str:
    if sym_info and sym_info.kind and sym_info.kind in SCIP_KIND_NAMES:
        return SCIP_KIND_NAMES[sym_info.kind]
    if symbol.endswith("()."):
        return "FunctionOrMethod"
    if symbol.endswith("#"):
        return "Type"
    if symbol.endswith("/"):
        return "Module"
    if symbol.endswith("!"):
        return "Macro"
    if symbol.endswith("."):
        return "TermOrField"
    return "Other"


def is_non_indexed_target_relpath(rel_path: str) -> bool:
    """True for Cargo target kinds rsym intentionally excludes (examples, benches, build.rs)."""
    norm = rel_path.replace("\\", "/").lstrip("/")
    while norm.startswith("./"):
        norm = norm[2:]
    parts = [p for p in norm.split("/") if p and p != "."]
    if not parts:
        return False
    if any(p in ("examples", "benches", "fuzz") for p in parts[:-1]):
        return True
    if parts[-1] == "build.rs":
        return True
    return False


def _detect_dual_ws_registry_packages(repo_path: str) -> set[tuple[str, str]]:
    """
    Detect `(package_name, version)` pairs in `Cargo.lock` that appear BOTH as a local
    workspace member (no `source`) AND as a crates.io registry copy (`source = "registry+..."`).

    SCIP symbol monikers (`rust-analyzer cargo <pkg> <ver> ...`) omit package source, so when
    a workspace like `rust-analyzer` declares `lib/<pkg>` as a workspace member while
    `[workspace.dependencies]` resolves `<pkg> <ver>` from crates.io, SCIP conflates the two.
    """
    lock_path = os.path.join(repo_path, "Cargo.lock")
    if not os.path.isfile(lock_path):
        return set()
    try:
        txt = open(lock_path, "r", encoding="utf-8", errors="replace").read()
    except OSError:
        return set()
    seen: dict[tuple[str, str], set[str]] = defaultdict(set)
    for blk in txt.split("[[package]]")[1:]:
        m_n = re.search(r'^name\s*=\s*"([^"]+)"', blk, re.M)
        m_v = re.search(r'^version\s*=\s*"([^"]+)"', blk, re.M)
        if not (m_n and m_v):
            continue
        m_s = re.search(r'^source\s*=\s*"([^"]+)"', blk, re.M)
        key = (m_n.group(1), m_v.group(1))
        if m_s and m_s.group(1).startswith("registry+"):
            seen[key].add("reg")
        elif not m_s:
            seen[key].add("ws")
    return {k for k, kinds in seen.items() if "ws" in kinds and "reg" in kinds}


def _is_scip_ws_registry_collision(
    symbol: str,
    target_defs: list[ResolvedOcc],
    got: list[tuple[str, int, int]],
    dual_pkgs: set[tuple[str, str]],
) -> bool:
    """
    Return True ONLY when a Go-to-Def mismatch is provably a dual workspace-vs-registry
    same-version SCIP moniker collision:
      1. SCIP symbol package `(pkg, ver)` exists as BOTH workspace & registry in `Cargo.lock`,
      2. rsym resolved to `/.cargo/registry/src/<idx>/<pkg>-<ver>/<subpath>`, AND
      3. SCIP expected the matching `<subpath>` and line (exact or within enclosing span / +/-5)
         inside the local workspace member copy.
    """
    if not dual_pkgs or not got or not target_defs:
        return False
    m = SCIP_CARGO_PKG_RE.match(symbol)
    if not m:
        return False
    scip_pkg, scip_ver = m.group(1), m.group(2)
    matched_pkg: str | None = None
    for pkg, ver in dual_pkgs:
        if ver == scip_ver and (pkg == scip_pkg or pkg.replace("-", "_") == scip_pkg.replace("-", "_")):
            matched_pkg = pkg
            break
    if matched_pkg is None:
        return False

    reg_marker = "/.cargo/registry/src/"
    pkg_dir_prefix = f"{matched_pkg}-{scip_ver}/"
    for gr, gl, _ in got:
        gr_norm = gr.replace("\\", "/")
        idx = gr_norm.find(reg_marker)
        if idx < 0:
            continue
        after_reg = gr_norm[idx + len(reg_marker) :]
        # Format: <registry-hash>/<pkg>-<ver>/<subpath>
        parts = after_reg.split("/", 1)
        if len(parts) != 2 or not parts[1].startswith(pkg_dir_prefix):
            continue
        subpath = parts[1][len(pkg_dir_prefix) :]
        for d in target_defs:
            d_rel = d.rel_path.replace("\\", "/")
            if not (d_rel == subpath or d_rel.endswith("/" + subpath)):
                continue
            if (
                gl == d.line_0
                or (d.encl_start_line >= 0 and d.encl_start_line <= gl <= d.encl_end_line)
                or abs(gl - d.line_0) <= 5
            ):
                return True
            # Workspace copy and published crates.io copy of the same (pkg, version) can drift
            # by a small line offset (e.g. extra doc lines); verify the exact definition token
            # appears on the resolved registry line within a bounded line delta.
            if abs(gl - d.line_0) <= 50 and d.token_text and os.path.isfile(gr):
                try:
                    with open(gr, "rb") as rf:
                        rlines = rf.read().split(b"\n")
                    if 0 <= gl < len(rlines):
                        line_txt = rlines[gl].decode("utf-8", errors="replace")
                        if re.search(rf"\b{re.escape(d.token_text)}\b", line_txt):
                            return True
                except OSError:
                    pass
    return False


def make_repo_rng(seed: int, *tags: str) -> random.Random:
    h = hashlib.sha256((f"{seed}:" + ":".join(tags)).encode("utf-8")).digest()
    return random.Random(int.from_bytes(h[:8], "big"))


# ---------------------------------------------------------------------------
# Workspace Setup Helpers (SCIP cache + rsym world)
# ---------------------------------------------------------------------------


def toolchain_env() -> dict[str, str]:
    env = os.environ.copy()
    env["RUSTUP_TOOLCHAIN"] = "1.100.1"
    if os.path.isdir(DEFAULT_TOOLCHAIN_BIN):
        env["PATH"] = DEFAULT_TOOLCHAIN_BIN + os.pathsep + env.get("PATH", "")
    return env


def newest_source_mtime(repo_path: str) -> float:
    """Return latest mtime of any `.rs`, `Cargo.toml`, or `Cargo.lock` in `repo_path`."""
    newest = 0.0
    skip_dirs = {".git", "target", ".rsym", "vendor", "node_modules"}
    for root, dirs, files in os.walk(repo_path):
        dirs[:] = [d for d in dirs if d not in skip_dirs and not d.startswith(".")]
        for fn in files:
            if fn.endswith(".rs") or fn in ("Cargo.toml", "Cargo.lock"):
                try:
                    mt = os.path.getmtime(os.path.join(root, fn))
                    if mt > newest:
                        newest = mt
                except OSError:
                    pass
    return newest


def ensure_scip_index(
    repo_name: str,
    repo_path: str,
    scip_cache_dir: str,
    ra_bin: str,
    generate_missing: bool,
    threads: int = 4,
    refresh_stale: bool = True,
    cargo_targets_dir: str = DEFAULT_CARGO_TARGETS,
    cleanup_tmp_target: bool = False,
    all_features: bool = False,
) -> str:
    os.makedirs(scip_cache_dir, exist_ok=True)
    scip_path = os.path.join(scip_cache_dir, f"{repo_name}.scip")
    exists = os.path.isfile(scip_path) and os.path.getsize(scip_path) > 0
    is_stale = False
    if exists:
        scip_mtime = os.path.getmtime(scip_path)
        src_mtime = newest_source_mtime(repo_path)
        if src_mtime > scip_mtime + 1e-3:
            is_stale = True
            if not refresh_stale:
                raise RuntimeError(
                    f"SCIP cache {scip_path} is stale (source mtime newer by "
                    f"{src_mtime - scip_mtime:.1f}s); re-run without --no-refresh-stale."
                )
            print(
                f"[scip] {scip_path} is stale (sources modified {src_mtime - scip_mtime:.1f}s later); regenerating...",
                flush=True,
            )
    if exists and not is_stale:
        return scip_path
    if not exists and not generate_missing:
        raise FileNotFoundError(f"SCIP index missing at {scip_path} (pass --generate-scip to create)")
    tmp_path = scip_path + ".tmp"
    env = toolchain_env()
    target_dir = os.path.join(cargo_targets_dir, repo_name)
    env["CARGO_TARGET_DIR"] = target_dir
    os.makedirs(target_dir, exist_ok=True)
    print(
        f"[scip] generating {scip_path} via rust-analyzer scip "
        f"(CARGO_TARGET_DIR={target_dir}, all_features={all_features}) ...",
        flush=True,
    )
    t0 = time.perf_counter()
    cfg_path: str | None = None
    try:
        ra_cmd = [ra_bin, "scip", "--num-threads", str(threads), "--output", tmp_path]
        if all_features:
            cfg_path = scip_path + ".ra-all-features.json"
            with open(cfg_path, "w", encoding="utf-8") as cf:
                json.dump({"cargo": {"features": "all"}}, cf)
            ra_cmd.extend(["--config-path", cfg_path])
        ra_cmd.append(repo_path)
        subprocess.run(
            ra_cmd,
            env=env,
            check=True,
        )
        os.replace(tmp_path, scip_path)
    finally:
        if cfg_path and os.path.exists(cfg_path):
            try:
                os.remove(cfg_path)
            except OSError:
                pass
        if cleanup_tmp_target and target_dir.startswith("/tmp/"):
            import shutil

            shutil.rmtree(target_dir, ignore_errors=True)
    print(f"[scip] generated {scip_path} in {time.perf_counter() - t0:.1f}s", flush=True)
    return scip_path


def resolve_proc_macro_target_dir(repo_name: str, repo_path: str, cargo_targets_dir: str) -> str | None:
    """Return a directory containing compiled proc-macro dylibs for `repo_name`, if available."""
    candidates = [
        os.path.join(cargo_targets_dir, repo_name),
        os.path.join(repo_path, "target"),
    ]
    for cand in candidates:
        if not os.path.isdir(cand):
            continue
        for root, _, files in os.walk(cand):
            for fn in files:
                if fn.startswith("lib") and (fn.endswith(".dylib") or fn.endswith(".so")):
                    return cand
    return None


def ensure_rsym_world(
    repo_name: str,
    repo_path: str,
    worlds_dir: str,
    rsym_bin: str,
    force_reindex: bool = False,
    proc_macros: bool = False,
    cargo_targets_dir: str = DEFAULT_CARGO_TARGETS,
    all_features: bool = False,
) -> tuple[str, dict[str, Any]]:
    suffix = ""
    if all_features:
        suffix += "-all"
    if proc_macros:
        suffix += "-pm"
    world_sub = f"{repo_name}{suffix}"
    world_dir = os.path.join(worlds_dir, world_sub)
    os.makedirs(world_dir, exist_ok=True)
    world_path = os.path.join(world_dir, "world.ridx")
    manifest_path = os.path.join(repo_path, "Cargo.toml")
    world_exists = os.path.isfile(world_path) and os.path.getsize(world_path) > 0
    world_mtime = os.path.getmtime(world_path) if world_exists else 0.0
    bin_mtime = os.path.getmtime(rsym_bin) if os.path.isfile(rsym_bin) else 0.0
    binary_updated = bin_mtime > world_mtime + 1e-3
    if not force_reindex and world_exists and not binary_updated:
        src_mtime = newest_source_mtime(repo_path)
        if src_mtime <= world_mtime + 1e-3:
            return world_path, {"cached_world": True}
    env = toolchain_env()
    cmd = [
        rsym_bin,
        "--json",
        "index",
        "--manifest-path",
        manifest_path,
        "--world",
        world_path,
    ]
    if all_features:
        cmd.append("--all-features")
    if force_reindex or binary_updated:
        cmd.append("--force")
    pm_target = None
    if proc_macros:
        cmd.append("--proc-macros")
        pm_target = resolve_proc_macro_target_dir(repo_name, repo_path, cargo_targets_dir)
        if pm_target:
            env["CARGO_TARGET_DIR"] = pm_target
    out = subprocess.check_output(cmd, env=env, text=True)
    payload = json.loads(out)
    data = payload.get("data", {})
    if isinstance(data, dict):
        data["proc_macros_enabled"] = proc_macros
        if pm_target:
            data["proc_macro_target_dir"] = pm_target
    return world_path, data


# ---------------------------------------------------------------------------
# Ground Truth Extraction & Stratified Sampling
# ---------------------------------------------------------------------------


@dataclass
class RepoGroundTruth:
    repo_name: str
    repo_path: str
    scip_path: str
    scip_meta: dict[str, Any]
    total_docs: int
    rs_docs_in_scope: int
    excluded_non_indexed_docs: int
    total_raw_occurrences: int
    oob_occurrences_skipped: int
    nonlocal_workspace_symbols: int
    defs_by_symbol: dict[str, list[ResolvedOcc]]
    refs_by_symbol: dict[str, list[ResolvedOcc]]
    sym_info: dict[str, ScipSymbolInfo]
    line_table: FileLineTable
    preferred_relpath_by_realpath: dict[str, str] = field(default_factory=dict)
    dual_ws_registry_pkgs: set[tuple[str, str]] = field(default_factory=set)


def build_ground_truth(
    repo_name: str,
    repo_path: str,
    scip_path: str,
    include_examples: bool = False,
) -> RepoGroundTruth:
    t0 = time.perf_counter()
    scip_idx = parse_scip_file(scip_path, parse_external=False)
    repo_real = os.path.realpath(repo_path)
    line_table = FileLineTable()

    defs_by_symbol: dict[str, list[ResolvedOcc]] = defaultdict(list)
    refs_by_symbol: dict[str, list[ResolvedOcc]] = defaultdict(list)
    sym_info_map: dict[str, ScipSymbolInfo] = {}
    preferred_relpath_by_realpath: dict[str, str] = {}

    rs_docs_in_scope = 0
    excluded_non_indexed_docs = 0
    total_raw_occurrences = 0
    oob_occurrences_skipped = 0

    for doc in scip_idx.documents:
        rel = doc.relative_path.replace("\\", "/")
        if not rel.endswith(".rs"):
            continue
        abs_path = os.path.join(repo_real, rel)
        if not os.path.isfile(abs_path):
            continue
        realpath = os.path.realpath(abs_path)
        if not (realpath == repo_real or realpath.startswith(repo_real + os.sep)):
            continue

        is_non_idx = is_non_indexed_target_relpath(rel)
        if realpath not in preferred_relpath_by_realpath or (
            not is_non_idx and is_non_indexed_target_relpath(preferred_relpath_by_realpath[realpath])
        ):
            preferred_relpath_by_realpath[realpath] = rel
        if is_non_idx:
            excluded_non_indexed_docs += 1
        else:
            rs_docs_in_scope += 1

        for si in doc.symbols:
            if si.symbol and si.symbol not in sym_info_map:
                sym_info_map[si.symbol] = si

        lines = line_table.get_lines(realpath)
        pos_enc = doc.position_encoding
        total_raw_occurrences += len(doc.occurrences)

        for occ in doc.occurrences:
            sym = occ.symbol
            if not sym or sym.startswith("local ") or sym.endswith(" crate/"):
                continue
            rocc = decode_occurrence(lines, realpath, rel, occ, pos_enc)
            if rocc is None:
                oob_occurrences_skipped += 1
                continue
            # Require clickable single-line Rust identifier occurrence
            if rocc.line_0 != rocc.end_line_0 or rocc.byte_end_col_0 <= rocc.byte_col_0:
                continue
            if not IDENT_RE.match(rocc.token_text):
                continue

            if rocc.symbol_roles & ROLE_DEFINITION:
                defs_by_symbol[sym].append(rocc)
            else:
                refs_by_symbol[sym].append(rocc)

    # Deduplicate refs that overlap a definition at exact (realpath, line_0, byte_col_0)
    for sym, defs in defs_by_symbol.items():
        def_coords = {(d.realpath, d.line_0, d.byte_col_0) for d in defs}
        if sym in refs_by_symbol:
            refs_by_symbol[sym] = [
                r for r in refs_by_symbol[sym] if (r.realpath, r.line_0, r.byte_col_0) not in def_coords
            ]

    meta = {
        "tool": scip_idx.metadata.tool_info.name,
        "tool_version": scip_idx.metadata.tool_info.version,
        "project_root": scip_idx.metadata.project_root,
        "decode_sec": round(time.perf_counter() - t0, 3),
    }

    return RepoGroundTruth(
        repo_name=repo_name,
        repo_path=repo_real,
        scip_path=scip_path,
        scip_meta=meta,
        total_docs=len(scip_idx.documents),
        rs_docs_in_scope=rs_docs_in_scope,
        excluded_non_indexed_docs=excluded_non_indexed_docs,
        total_raw_occurrences=total_raw_occurrences,
        oob_occurrences_skipped=oob_occurrences_skipped,
        nonlocal_workspace_symbols=len(defs_by_symbol),
        defs_by_symbol=dict(defs_by_symbol),
        refs_by_symbol=dict(refs_by_symbol),
        sym_info=sym_info_map,
        line_table=line_table,
        preferred_relpath_by_realpath=preferred_relpath_by_realpath,
        dual_ws_registry_pkgs=_detect_dual_ws_registry_packages(repo_real),
    )


def sample_goto_def_sites(
    gt: RepoGroundTruth,
    n_samples: int,
    seed: int,
    include_examples: bool = False,
) -> list[tuple[ResolvedOcc, list[ResolvedOcc], str]]:
    """Deterministic stratified sampling of (ref_occ, target_defs, stratum) across files & symbols."""
    rng = make_repo_rng(seed, gt.repo_name, "goto_def")

    cross_by_file: dict[str, list[tuple[ResolvedOcc, list[ResolvedOcc], str]]] = defaultdict(list)
    infile_by_file: dict[str, list[tuple[ResolvedOcc, list[ResolvedOcc], str]]] = defaultdict(list)

    for sym, defs in gt.defs_by_symbol.items():
        # Filter to clean workspace definitions (exclude RA SCIP cross-file moniker collisions
        # such as multiple integration test crates sharing a package moniker, while keeping
        # same-file #[cfg] defs).
        valid_defs = [
            d for d in defs if include_examples or not is_non_indexed_target_relpath(d.rel_path)
        ]
        if not valid_defs:
            continue
        def_files = {d.realpath for d in valid_defs}
        if len(def_files) > 1:
            continue
        refs = gt.refs_by_symbol.get(sym, [])
        for r in refs:
            if r.token_text in SKIP_QUERY_KEYWORDS:
                continue
            if not include_examples and is_non_indexed_target_relpath(r.rel_path):
                continue
            if r.realpath in def_files:
                infile_by_file[r.rel_path].append((r, valid_defs, "in_file"))
            else:
                cross_by_file[r.rel_path].append((r, valid_defs, "cross_file"))

    def round_robin_sample(
        by_file: dict[str, list[tuple[ResolvedOcc, list[ResolvedOcc], str]]],
        quota: int,
        max_per_sym: int = 4,
    ) -> list[tuple[ResolvedOcc, list[ResolvedOcc], str]]:
        files = sorted(by_file.keys())
        rng.shuffle(files)
        buckets: dict[str, list[tuple[ResolvedOcc, list[ResolvedOcc], str]]] = {}
        for f in files:
            items = list(by_file[f])
            # Sort deterministically before shuffling
            items.sort(key=lambda x: (x[0].line_0, x[0].byte_col_0, x[0].symbol))
            rng.shuffle(items)
            buckets[f] = items
        picked: list[tuple[ResolvedOcc, list[ResolvedOcc], str]] = []
        sym_counts: Counter[str] = Counter()
        active = list(files)
        while active and len(picked) < quota:
            next_active: list[str] = []
            for f in active:
                if len(picked) >= quota:
                    break
                b = buckets[f]
                chosen = None
                while b:
                    cand = b.pop()
                    if sym_counts[cand[0].symbol] < max_per_sym:
                        chosen = cand
                        break
                if chosen is not None:
                    sym_counts[chosen[0].symbol] += 1
                    picked.append(chosen)
                    if b:
                        next_active.append(f)
            active = next_active
        return picked

    cross_quota = int(round(n_samples * 0.70))
    infile_quota = n_samples - cross_quota

    cross_picked = round_robin_sample(cross_by_file, cross_quota)
    infile_picked = round_robin_sample(infile_by_file, infile_quota)

    # Top up from the other stratum if one stratum had fewer candidates than its quota
    shortfall = n_samples - (len(cross_picked) + len(infile_picked))
    if shortfall > 0:
        if len(cross_picked) < cross_quota:
            infile_picked = round_robin_sample(infile_by_file, infile_quota + shortfall)
        else:
            cross_picked = round_robin_sample(cross_by_file, cross_quota + shortfall)

    combined = cross_picked + infile_picked
    combined.sort(key=lambda x: (x[0].rel_path, x[0].line_0, x[0].byte_col_0))
    return combined[:n_samples]


def sample_find_refs_symbols(
    gt: RepoGroundTruth,
    n_samples: int,
    seed: int,
    include_examples: bool = False,
) -> list[tuple[str, ResolvedOcc, list[ResolvedOcc], str]]:
    """Deterministic stratified sampling of workspace-defined symbols for Find References."""
    rng = make_repo_rng(seed, gt.repo_name, "find_refs")

    # Bucket by fanout tier (low: 1..3, med: 4..15, high: 16+)
    buckets: dict[str, list[tuple[str, ResolvedOcc, list[ResolvedOcc], str]]] = {
        "low_1_3": [],
        "med_4_15": [],
        "high_16_plus": [],
    }

    for sym in sorted(gt.defs_by_symbol.keys()):
        defs = gt.defs_by_symbol[sym]
        # Require unique workspace definition so cursor uniquely identifies the SCIP symbol
        if len(defs) != 1:
            continue
        d = defs[0]
        if d.token_text in SKIP_QUERY_KEYWORDS:
            continue
        if not include_examples and is_non_indexed_target_relpath(d.rel_path):
            continue
        refs = gt.refs_by_symbol.get(sym, [])
        # Filter refs to those inside indexed scope for fanout bucketing (we still pass all ws refs!)
        in_scope_refs = [
            r for r in refs if include_examples or not is_non_indexed_target_relpath(r.rel_path)
        ]
        if not in_scope_refs:
            continue
        # Count distinct (file, line) ref sites
        distinct_lines = {(r.realpath, r.line_0) for r in in_scope_refs}
        n_refs = len(distinct_lines)
        kind = infer_symbol_kind_from_scip(sym, gt.sym_info.get(sym))
        entry = (sym, d, refs, kind)
        if n_refs <= 3:
            buckets["low_1_3"].append(entry)
        elif n_refs <= 15:
            buckets["med_4_15"].append(entry)
        else:
            buckets["high_16_plus"].append(entry)

    # Spread across kinds and files within each fanout bucket
    def sample_bucket(
        items: list[tuple[str, ResolvedOcc, list[ResolvedOcc], str]],
        quota: int,
    ) -> list[tuple[str, ResolvedOcc, list[ResolvedOcc], str]]:
        by_kind: dict[str, list[tuple[str, ResolvedOcc, list[ResolvedOcc], str]]] = defaultdict(list)
        for it in items:
            by_kind[it[3]].append(it)
        kinds = sorted(by_kind.keys())
        rng.shuffle(kinds)
        for k in kinds:
            rng.shuffle(by_kind[k])
        picked: list[tuple[str, ResolvedOcc, list[ResolvedOcc], str]] = []
        active = list(kinds)
        while active and len(picked) < quota:
            next_active = []
            for k in active:
                if len(picked) >= quota:
                    break
                if by_kind[k]:
                    picked.append(by_kind[k].pop())
                    if by_kind[k]:
                        next_active.append(k)
            active = next_active
        return picked

    quotas = {
        "low_1_3": int(round(n_samples * 0.40)),
        "med_4_15": int(round(n_samples * 0.40)),
        "high_16_plus": n_samples - int(round(n_samples * 0.40)) * 2,
    }
    picked: list[tuple[str, ResolvedOcc, list[ResolvedOcc], str]] = []
    picked_syms: set[str] = set()
    for bname, q in quotas.items():
        s = sample_bucket(buckets[bname], q)
        picked.extend(s)
        picked_syms.update(x[0] for x in s)

    if len(picked) < n_samples:
        rem_pool = [
            x
            for b in buckets.values()
            for x in b
            if x[0] not in picked_syms
        ]
        rng.shuffle(rem_pool)
        picked.extend(rem_pool[: n_samples - len(picked)])

    picked.sort(key=lambda x: (x[1].rel_path, x[1].line_0, x[1].byte_col_0))
    return picked[:n_samples]


# ---------------------------------------------------------------------------
# Benchmark Runners
# ---------------------------------------------------------------------------


def extract_lsp_locations(res: Any) -> list[tuple[str, int, int]]:
    """Return deduplicated list of (realpath, line_0, utf16_col_0) from LSP definition response."""
    if not res:
        return []
    items = res if isinstance(res, list) else [res]
    seen: set[tuple[str, int, int]] = set()
    out: list[tuple[str, int, int]] = []
    for it in items:
        if not isinstance(it, dict):
            continue
        if "targetUri" in it:
            uri = it["targetUri"]
            rng = it.get("targetSelectionRange") or it.get("targetRange") or {}
        else:
            uri = it.get("uri")
            rng = it.get("range") or {}
        if not uri:
            continue
        start = rng.get("start") or {}
        ln = int(start.get("line", -1))
        ch = int(start.get("character", 0))
        rp = uri_to_realpath(uri)
        key = (rp, ln, ch)
        if key not in seen:
            seen.add(key)
            out.append(key)
    return out


def run_goto_def_bench(
    gt: RepoGroundTruth,
    samples: list[tuple[ResolvedOcc, list[ResolvedOcc], str]],
    world_path: str,
    lsp_bin: str,
    proc_macros: bool = False,
    cargo_targets_dir: str = DEFAULT_CARGO_TARGETS,
    all_features: bool = False,
) -> dict[str, Any]:
    if not samples:
        return {
            "total_sampled": 0,
            "files_touched": 0,
            "exact_match_count": 0,
            "exact_match_rate": 0.0,
            "same_file_diff_line_count": 0,
            "same_file_diff_line_rate": 0.0,
            "honest_unresolved_count": 0,
            "honest_unresolved_rate": 0.0,
            "wrong_target_count": 0,
            "wrong_target_rate": 0.0,
            "wrong_target_same_file_count": 0,
            "wrong_target_diff_file_count": 0,
            "scip_ws_registry_collision_count": 0,
            "wrong_target_excl_scip_collisions_count": 0,
            "wrong_target_excl_scip_collisions_rate": 0.0,
            "dual_ws_registry_packages": sorted(f"{p}@{v}" for p, v in gt.dual_ws_registry_pkgs),
            "by_stratum": {},
            "by_kind": {},
            "init_ms": 0.0,
            "latency_ms": {"p50": 0.0, "p95": 0.0, "mean": 0.0, "max": 0.0},
            "server_memory_post_init": {},
            "server_memory_post_soak": {},
            "top_failures": {"wrong_target": [], "honest_unresolved": [], "same_file_diff_line": []},
        }
    manifest_path = os.path.join(gt.repo_path, "Cargo.toml")
    cmd = [
        lsp_bin,
        "--manifest-path",
        manifest_path,
        "--world",
        world_path,
        "--no-diagnostics",
    ]
    env = toolchain_env()
    if all_features:
        cmd.append("--all-features")
    if proc_macros:
        cmd.append("--proc-macros")
        pm_target = resolve_proc_macro_target_dir(gt.repo_name, gt.repo_path, cargo_targets_dir)
        if pm_target:
            env["CARGO_TARGET_DIR"] = pm_target
    client = GenericLspClient(cmd, env=env)

    t_init0 = time.perf_counter()
    client.request("initialize", {"rootUri": file_uri(gt.repo_path), "capabilities": {}})
    client.notify("initialized", {})
    client.wait_rsym_ready(timeout=60.0)
    init_ms = round((time.perf_counter() - t_init0) * 1000.0, 2)
    mem_post_init = measure_pid_memory(client.proc.pid)

    # Group samples by file so we open/close each file cleanly once
    by_file: dict[str, list[tuple[ResolvedOcc, list[ResolvedOcc], str]]] = defaultdict(list)
    for item in samples:
        by_file[item[0].realpath].append(item)

    counts = Counter()
    by_stratum: dict[str, Counter[str]] = defaultdict(Counter)
    by_kind: dict[str, Counter[str]] = defaultdict(Counter)
    latencies: list[float] = []
    failures: dict[str, list[dict[str, Any]]] = {
        "wrong_target": [],
        "honest_unresolved": [],
        "same_file_diff_line": [],
    }

    try:
        for realpath in sorted(by_file.keys()):
            src_text = open(realpath, "r", encoding="utf-8", errors="replace").read()
            uri = file_uri(realpath)
            client.notify(
                "textDocument/didOpen",
                {
                    "textDocument": {
                        "uri": uri,
                        "languageId": "rust",
                        "version": 1,
                        "text": src_text,
                    }
                },
            )
            for ref_occ, target_defs, stratum in by_file[realpath]:
                kind = infer_symbol_kind_from_scip(ref_occ.symbol, gt.sym_info.get(ref_occ.symbol))
                resp, ms = client.request(
                    "textDocument/definition",
                    {
                        "textDocument": {"uri": uri},
                        "position": {"line": ref_occ.line_0, "character": ref_occ.utf16_col_0},
                    },
                    timeout=30.0,
                )
                latencies.append(ms)
                got = extract_lsp_locations(resp.get("result"))

                if not got:
                    verdict = "honest_unresolved"
                else:
                    is_exact = False
                    is_same_file_near = False
                    is_same_file_any = False
                    for gr, gl, _ in got:
                        for d in target_defs:
                            if gr == d.realpath:
                                is_same_file_any = True
                                if gl == d.line_0:
                                    is_exact = True
                                    break
                                if (
                                    (d.encl_start_line >= 0 and d.encl_start_line <= gl <= d.encl_end_line)
                                    or abs(gl - d.line_0) <= 5
                                ):
                                    is_same_file_near = True
                        if is_exact:
                            break
                    is_ws_reg_collision = False
                    if is_exact:
                        verdict = "exact_match"
                    elif is_same_file_near:
                        verdict = "same_file_diff_line"
                    else:
                        verdict = "wrong_target"
                        if is_same_file_any:
                            counts["wrong_target_same_file"] += 1
                        else:
                            counts["wrong_target_diff_file"] += 1
                        if _is_scip_ws_registry_collision(
                            ref_occ.symbol, target_defs, got, gt.dual_ws_registry_pkgs
                        ):
                            is_ws_reg_collision = True
                            counts["scip_ws_registry_collision"] += 1

                counts[verdict] += 1
                by_stratum[stratum][verdict] += 1
                by_kind[kind][verdict] += 1

                if verdict in failures and len(failures[verdict]) < 20:
                    prim_def = target_defs[0]
                    got_fmt = [
                        f"{os.path.relpath(gr, gt.repo_path) if gr.startswith(gt.repo_path) else gr}:{gl + 1}"
                        for gr, gl, _ in got[:3]
                    ]
                    fail_rec: dict[str, Any] = {
                        "file": ref_occ.rel_path,
                        "line": ref_occ.line_0 + 1,
                        "col_byte": ref_occ.byte_col_0 + 1,
                        "token": ref_occ.token_text,
                        "symbol": ref_occ.symbol,
                        "kind": kind,
                        "stratum": stratum,
                        "expected": f"{prim_def.rel_path}:{prim_def.line_0 + 1}",
                        "got": got_fmt,
                        "snippet": gt.line_table.decode_line(ref_occ.realpath, ref_occ.line_0).strip()[:140],
                    }
                    if verdict == "wrong_target":
                        fail_rec["scip_ws_registry_collision"] = is_ws_reg_collision
                    failures[verdict].append(fail_rec)

            client.notify("textDocument/didClose", {"textDocument": {"uri": uri}})
        mem_post_soak = measure_pid_memory(client.proc.pid)
    finally:
        client.close()

    total = len(samples)
    assert (
        counts["exact_match"]
        + counts["same_file_diff_line"]
        + counts["honest_unresolved"]
        + counts["wrong_target"]
        == total
    ), "Go-to-Def classification invariant violated"

    def rate(c: int, denom: int) -> float:
        return round(c / denom, 6) if denom > 0 else 0.0

    def summarize_counter(ctr: Counter[str]) -> dict[str, Any]:
        n = ctr["exact_match"] + ctr["same_file_diff_line"] + ctr["honest_unresolved"] + ctr["wrong_target"]
        return {
            "total": n,
            "exact_match": ctr["exact_match"],
            "exact_match_rate": rate(ctr["exact_match"], n),
            "same_file_diff_line": ctr["same_file_diff_line"],
            "same_file_diff_line_rate": rate(ctr["same_file_diff_line"], n),
            "honest_unresolved": ctr["honest_unresolved"],
            "honest_unresolved_rate": rate(ctr["honest_unresolved"], n),
            "wrong_target": ctr["wrong_target"],
            "wrong_target_rate": rate(ctr["wrong_target"], n),
        }

    wrong_excl_coll = max(0, counts["wrong_target"] - counts["scip_ws_registry_collision"])
    return {
        "total_sampled": total,
        "files_touched": len(by_file),
        "exact_match_count": counts["exact_match"],
        "exact_match_rate": rate(counts["exact_match"], total),
        "same_file_diff_line_count": counts["same_file_diff_line"],
        "same_file_diff_line_rate": rate(counts["same_file_diff_line"], total),
        "honest_unresolved_count": counts["honest_unresolved"],
        "honest_unresolved_rate": rate(counts["honest_unresolved"], total),
        "wrong_target_count": counts["wrong_target"],
        "wrong_target_rate": rate(counts["wrong_target"], total),
        "wrong_target_same_file_count": counts["wrong_target_same_file"],
        "wrong_target_diff_file_count": counts["wrong_target_diff_file"],
        "scip_ws_registry_collision_count": counts["scip_ws_registry_collision"],
        "wrong_target_excl_scip_collisions_count": wrong_excl_coll,
        "wrong_target_excl_scip_collisions_rate": rate(wrong_excl_coll, total),
        "dual_ws_registry_packages": sorted(f"{p}@{v}" for p, v in gt.dual_ws_registry_pkgs),
        "by_stratum": {k: summarize_counter(v) for k, v in sorted(by_stratum.items())},
        "by_kind": {k: summarize_counter(v) for k, v in sorted(by_kind.items())},
        "init_ms": init_ms,
        "latency_ms": {
            "p50": percentile(latencies, 50),
            "p95": percentile(latencies, 95),
            "mean": round(sum(latencies) / len(latencies), 3) if latencies else 0.0,
            "max": round(max(latencies), 3) if latencies else 0.0,
        },
        "server_memory_post_init": mem_post_init,
        "server_memory_post_soak": mem_post_soak,
        "top_failures": failures,
    }


def _build_trait_impl_lookup(gt: RepoGroundTruth) -> tuple[dict[tuple[str, str], set[tuple[str, int]]], set[str]]:
    """
    Map `(trait_name, member_suffix)` -> workspace SCIP `(realpath, line_0)` definitions of
    `impl#[...][Trait]member` items, plus the set of trait short names that are unambiguous
    within the workspace.
    """
    trait_symbols_by_name: dict[str, set[str]] = defaultdict(set)
    for sym, info in gt.sym_info.items():
        if SCIP_KIND_NAMES.get(info.kind) == "Trait":
            # Extract trailing `<TraitName>#`
            m = re.search(r"(?:^|/)([A-Za-z_][A-Za-z0-9_]*)#$", sym)
            if m:
                trait_symbols_by_name[m.group(1)].add(sym)
    unique_trait_names = {nm for nm, syms in trait_symbols_by_name.items() if len(syms) == 1}

    impl_defs: dict[tuple[str, str], set[tuple[str, int]]] = defaultdict(set)
    for sym, defs in gt.defs_by_symbol.items():
        m = IMPL_TRAIT_MEMBER_RE.search(sym)
        if not m:
            continue
        trait_name = (m.group(1) or m.group(2) or "").split("::")[-1].strip()
        member_suffix = m.group(3)
        if not trait_name or not member_suffix:
            continue
        for d in defs:
            impl_defs[(trait_name, member_suffix)].add((d.realpath, d.line_0))
    return dict(impl_defs), unique_trait_names


def _trait_impl_defs_for_symbol(
    sym: str,
    gt: RepoGroundTruth,
    impl_lookup: dict[tuple[str, str], set[tuple[str, int]]],
    unique_trait_names: set[str],
) -> set[tuple[str, int]]:
    """If `sym` is a workspace trait member (`Trait#member`), return its SCIP `impl` def sites."""
    if "impl#[" in sym:
        return set()
    si = gt.sym_info.get(sym)
    kind_name = infer_symbol_kind_from_scip(sym, si)
    if kind_name not in ("TraitMethod", "AbstractMethod", "Method", "AssociatedType", "Constant"):
        return set()
    m = TRAIT_MEMBER_RE.search(sym)
    if not m:
        return set()
    trait_name, member_suffix = m.group(1), m.group(2)
    # Verify enclosing symbol (or derived trait symbol) is genuinely a Trait
    encl = si.enclosing_symbol if si else ""
    encl_info = gt.sym_info.get(encl) if encl else None
    is_trait_member = (
        kind_name in ("TraitMethod", "AbstractMethod", "AssociatedType")
        or (encl_info is not None and SCIP_KIND_NAMES.get(encl_info.kind) == "Trait")
    )
    if not is_trait_member or trait_name not in unique_trait_names:
        return set()
    return impl_lookup.get((trait_name, member_suffix), set())


def _build_trait_impl_members_lookup(
    gt: RepoGroundTruth,
) -> tuple[
    dict[tuple[str, str], set[str]],
    dict[str, set[str]],
    set[str],
]:
    """
    Build verified `impl#[T][Trait]member` symbol indices for workspace trait members:
      1. `by_name[(trait_name, member_suffix)] -> set[impl_sym]` (for unambiguous workspace trait names)
      2. `by_trait_sym[trait_member_sym] -> set[impl_sym]` (exact SCIP `is_implementation` relationships)
      3. `unique_trait_names`: workspace trait short names with a unique workspace definition.
    """
    trait_symbols_by_name: dict[str, set[str]] = defaultdict(set)
    for sym, info in gt.sym_info.items():
        if SCIP_KIND_NAMES.get(info.kind) == "Trait":
            m = re.search(r"(?:^|[/ ])([A-Za-z_][A-Za-z0-9_]*)#$", sym)
            if m:
                trait_symbols_by_name[m.group(1)].add(sym)
    unique_trait_names = {nm for nm, syms in trait_symbols_by_name.items() if len(syms) == 1}

    by_name: dict[tuple[str, str], set[str]] = defaultdict(set)
    by_trait_sym: dict[str, set[str]] = defaultdict(set)

    all_impl_syms: set[str] = set()
    for sym in gt.defs_by_symbol.keys():
        if "impl#[" in sym:
            all_impl_syms.add(sym)
    for sym in gt.refs_by_symbol.keys():
        if "impl#[" in sym:
            all_impl_syms.add(sym)

    for sym in all_impl_syms:
        si = gt.sym_info.get(sym)
        if si:
            for rel in si.relationships:
                if rel.is_implementation and rel.symbol:
                    by_trait_sym[rel.symbol].add(sym)
        m = IMPL_TRAIT_MEMBER_RE.search(sym)
        if not m:
            continue
        trait_name = (m.group(1) or m.group(2) or "").split("::")[-1].strip()
        member_suffix = m.group(3)
        if trait_name and member_suffix:
            by_name[(trait_name, member_suffix)].add(sym)

    return dict(by_name), dict(by_trait_sym), unique_trait_names


def _trait_impl_sites_for_symbol(
    sym: str,
    gt: RepoGroundTruth,
    impl_by_name: dict[tuple[str, str], set[str]],
    impl_by_trait_sym: dict[str, set[str]],
    unique_trait_names: set[str],
) -> tuple[set[tuple[str, int]], set[tuple[str, int]], set[tuple[str, int]], set[tuple[str, int]]]:
    """
    If `sym` is a workspace trait member (`Trait#member`), return:
      `(impl_def_sites, impl_def_indexed_sites, impl_call_ref_sites, impl_call_ref_indexed_sites)`
    covering BOTH `impl#[T][Trait]member` definitions AND verified concrete calls to those
    `impl` symbols (`gt.refs_by_symbol[impl_sym]`), matching standard LSP Find References semantics.
    """
    if "impl#[" in sym:
        return set(), set(), set(), set()
    matched_impl_syms: set[str] = set(impl_by_trait_sym.get(sym, set()))

    si = gt.sym_info.get(sym)
    kind_name = infer_symbol_kind_from_scip(sym, si)
    if kind_name in (
        "TraitMethod",
        "AbstractMethod",
        "Method",
        "StaticMethod",
        "AssociatedType",
        "Constant",
    ):
        m = TRAIT_MEMBER_RE.search(sym)
        if m:
            trait_name, member_suffix = m.group(1), m.group(2)
            encl = si.enclosing_symbol if si else ""
            encl_info = gt.sym_info.get(encl) if encl else None
            if encl_info is None and "#" in sym:
                encl_info = gt.sym_info.get(sym.rsplit("#", 1)[0] + "#")
            is_trait_member = (
                kind_name in ("TraitMethod", "AbstractMethod", "AssociatedType")
                or (encl_info is not None and SCIP_KIND_NAMES.get(encl_info.kind) == "Trait")
            )
            if is_trait_member and trait_name in unique_trait_names:
                matched_impl_syms.update(impl_by_name.get((trait_name, member_suffix), set()))

    if not matched_impl_syms:
        return set(), set(), set(), set()

    impl_defs: set[tuple[str, int]] = set()
    impl_defs_idx: set[tuple[str, int]] = set()
    impl_calls: set[tuple[str, int]] = set()
    impl_calls_idx: set[tuple[str, int]] = set()
    for isym in matched_impl_syms:
        for d in gt.defs_by_symbol.get(isym, []):
            site = (d.realpath, d.line_0)
            impl_defs.add(site)
            if not is_non_indexed_target_relpath(d.rel_path):
                impl_defs_idx.add(site)
        for r in gt.refs_by_symbol.get(isym, []):
            site = (r.realpath, r.line_0)
            impl_calls.add(site)
            if not is_non_indexed_target_relpath(r.rel_path):
                impl_calls_idx.add(site)
    impl_calls -= impl_defs
    impl_calls_idx -= impl_defs_idx
    return impl_defs, impl_defs_idx, impl_calls, impl_calls_idx


def run_find_refs_bench(
    gt: RepoGroundTruth,
    samples: list[tuple[str, ResolvedOcc, list[ResolvedOcc], str]],
    world_path: str,
    rsym_bin: str,
) -> dict[str, Any]:
    env = toolchain_env()
    impl_by_name, impl_by_trait_sym, unique_trait_names = _build_trait_impl_members_lookup(gt)

    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_gt_refs = 0

    # Strict SCIP-occurrence-only micro counters (excluding SCIP impl#[...][Trait]member defs & calls)
    strict_tp = 0
    strict_fp = 0
    strict_fn = 0

    # Secondary exact-column micro counters (strict SCIP occurrences)
    col_tp = 0
    col_fp = 0
    col_fn = 0

    # Indexed-scope-only micro counters (excluding examples/benches/build.rs)
    idx_tp = 0
    idx_fp = 0
    idx_fn = 0
    fn_outside_indexed_targets = 0
    verified_trait_impl_def_hits = 0
    verified_trait_impl_call_hits = 0

    macro_precs: list[float] = []
    macro_recs: list[float] = []
    macro_f1s: list[float] = []
    latencies: list[float] = []
    peak_rss_mb = 0.0
    peak_phys_mb = 0.0

    exact_complete_symbols = 0
    honest_incomplete_miss_symbols = 0
    honest_incomplete_miss_fn_count = 0
    target_unresolved_symbols = 0
    target_unresolved_fn_count = 0
    silent_miss_symbols = 0
    silent_miss_fn_count = 0
    silent_miss_in_indexed_symbols = 0
    silent_miss_in_indexed_fn_count = 0

    failures: dict[str, list[dict[str, Any]]] = {
        "silent_miss": [],
        "false_positive": [],
        "honest_incomplete_miss": [],
        "target_unresolved": [],
    }
    by_kind_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for sym, def_occ, all_scip_refs, kind in samples:
        target_arg = f"{def_occ.realpath}:{def_occ.line_0 + 1}:{def_occ.byte_col_0 + 1}"
        cmd = [
            rsym_bin,
            "--json",
            "--fresh",
            "allow",
            "--world",
            world_path,
            "refs",
            "--limit",
            "0",
            target_arg,
        ]
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        wall_ms = (time.perf_counter() - t0) * 1000.0

        try:
            payload = json.loads(proc.stdout)
        except json.JSONDecodeError:
            payload = {"elapsed_ms": wall_ms, "rss_mb": 0.0, "phys_mb": 0.0, "data": {"target": None, "hits": [], "truncated": False}}

        elapsed_ms = float(payload.get("elapsed_ms", wall_ms))
        latencies.append(elapsed_ms)
        peak_rss_mb = max(peak_rss_mb, float(payload.get("rss_mb", 0.0)))
        peak_phys_mb = max(peak_phys_mb, float(payload.get("phys_mb", 0.0)))

        data = payload.get("data") or {}
        target_obj = data.get("target")
        hits = data.get("hits") or []
        truncated = bool(data.get("truncated", False))
        incomplete = data.get("incomplete") or []

        def_exact = (def_occ.realpath, def_occ.line_0, def_occ.byte_col_0)

        # Ground-truth workspace reference sets (excluding exact definition span)
        gt_strict_line_set: set[tuple[str, int]] = set()
        gt_col_set: set[tuple[str, int, int]] = set()
        gt_indexed_line_set: set[tuple[str, int]] = set()
        for r in all_scip_refs:
            c_key = (r.realpath, r.line_0, r.byte_col_0)
            if c_key == def_exact:
                continue
            l_key = (r.realpath, r.line_0)
            gt_strict_line_set.add(l_key)
            gt_col_set.add(c_key)
            if not is_non_indexed_target_relpath(r.rel_path):
                gt_indexed_line_set.add(l_key)

        # For workspace trait members, LSP references include BOTH `impl Trait for T { fn member }`
        # definitions AND concrete calls `concrete.member()` to those impl methods, which SCIP emits
        # under separate `impl#[T][Trait]member` symbols. Union both while reporting `scip_strict_micro`
        # verbatim for full transparency.
        (
            scip_trait_impl_defs,
            scip_trait_impl_defs_idx,
            scip_trait_impl_calls,
            scip_trait_impl_calls_idx,
        ) = _trait_impl_sites_for_symbol(
            sym, gt, impl_by_name, impl_by_trait_sym, unique_trait_names
        )
        scip_trait_impl_defs.discard((def_occ.realpath, def_occ.line_0))
        scip_trait_impl_defs_idx.discard((def_occ.realpath, def_occ.line_0))
        scip_trait_impl_calls.discard((def_occ.realpath, def_occ.line_0))
        scip_trait_impl_calls_idx.discard((def_occ.realpath, def_occ.line_0))
        gt_line_set = gt_strict_line_set | scip_trait_impl_defs | scip_trait_impl_calls
        gt_indexed_with_impl = gt_indexed_line_set | scip_trait_impl_defs_idx | scip_trait_impl_calls_idx

        # Predicted rsym reference sets (excluding exact definition span if ever included)
        pred_line_set: set[tuple[str, int]] = set()
        pred_col_set: set[tuple[str, int, int]] = set()
        for h in hits:
            hf = h.get("file", "")
            if not hf:
                continue
            hrp = os.path.realpath(hf)
            hl0 = int(h.get("line", 1)) - 1
            hc0 = int(h.get("col", 1)) - 1
            if (hrp, hl0, hc0) == def_exact:
                continue
            pred_line_set.add((hrp, hl0))
            pred_col_set.add((hrp, hl0, hc0))

        verified_trait_impl_def_hits += len(pred_line_set & scip_trait_impl_defs)
        verified_trait_impl_call_hits += len(pred_line_set & (scip_trait_impl_calls - gt_strict_line_set))

        tp = len(pred_line_set & gt_line_set)
        fp = len(pred_line_set - gt_line_set)
        fn_set = gt_line_set - pred_line_set
        fn = len(fn_set)

        total_tp += tp
        total_fp += fp
        total_fn += fn
        total_gt_refs += len(gt_line_set)

        strict_tp += len(pred_line_set & gt_strict_line_set)
        strict_fp += len(pred_line_set - gt_strict_line_set)
        strict_fn += len(gt_strict_line_set - pred_line_set)

        col_tp += len(pred_col_set & gt_col_set)
        col_fp += len(pred_col_set - gt_col_set)
        col_fn += len(gt_col_set - pred_col_set)

        idx_fn_set = gt_indexed_with_impl - pred_line_set
        idx_tp += len(pred_line_set & gt_indexed_with_impl)
        idx_fp += len(pred_line_set - gt_indexed_with_impl)
        idx_fn += len(idx_fn_set)
        fn_outside_indexed_targets += len(fn_set - gt_indexed_with_impl)

        prec_i = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if len(gt_line_set) == 0 else 0.0)
        rec_i = tp / (tp + fn) if (tp + fn) > 0 else 1.0
        f1_i = (2 * prec_i * rec_i / (prec_i + rec_i)) if (prec_i + rec_i) > 0 else 0.0
        macro_precs.append(prec_i)
        macro_recs.append(rec_i)
        macro_f1s.append(f1_i)

        bk = by_kind_counts[kind]
        bk["symbols"] += 1
        bk["tp"] += tp
        bk["fp"] += fp
        bk["fn"] += fn

        if fp == 0 and fn == 0:
            exact_complete_symbols += 1

        is_honest_incomplete = bool(incomplete) or truncated
        is_target_unresolved = target_obj is None

        if fn > 0:
            def _fmt_site(rp: str, l0: int) -> str:
                rel = gt.preferred_relpath_by_realpath.get(rp)
                if rel is None:
                    rel = os.path.relpath(rp, gt.repo_path) if rp.startswith(gt.repo_path) else rp
                return f"{rel}:{l0 + 1}"

            sample_missed = [_fmt_site(rp, l0) for rp, l0 in sorted(fn_set)[:5]]
            if is_honest_incomplete:
                honest_incomplete_miss_symbols += 1
                honest_incomplete_miss_fn_count += fn
                bk["honest_incomplete_miss_symbols"] += 1
                if len(failures["honest_incomplete_miss"]) < 15:
                    failures["honest_incomplete_miss"].append(
                        {
                            "file": def_occ.rel_path,
                            "line": def_occ.line_0 + 1,
                            "token": def_occ.token_text,
                            "symbol": sym,
                            "kind": kind,
                            "gt_count": len(gt_line_set),
                            "pred_count": len(pred_line_set),
                            "missed_count": fn,
                            "incomplete": incomplete,
                            "truncated": truncated,
                            "missed_sample": sample_missed,
                        }
                    )
            elif is_target_unresolved:
                target_unresolved_symbols += 1
                target_unresolved_fn_count += fn
                bk["target_unresolved_symbols"] += 1
                if len(failures["target_unresolved"]) < 15:
                    failures["target_unresolved"].append(
                        {
                            "file": def_occ.rel_path,
                            "line": def_occ.line_0 + 1,
                            "token": def_occ.token_text,
                            "symbol": sym,
                            "kind": kind,
                            "gt_count": len(gt_line_set),
                            "snippet": gt.line_table.decode_line(def_occ.realpath, def_occ.line_0).strip()[:140],
                        }
                    )
            else:
                silent_miss_symbols += 1
                silent_miss_fn_count += fn
                bk["silent_miss_symbols"] += 1
                if len(idx_fn_set) > 0:
                    silent_miss_in_indexed_symbols += 1
                    silent_miss_in_indexed_fn_count += len(idx_fn_set)
                if len(failures["silent_miss"]) < 20:
                    failures["silent_miss"].append(
                        {
                            "file": def_occ.rel_path,
                            "line": def_occ.line_0 + 1,
                            "token": def_occ.token_text,
                            "symbol": sym,
                            "kind": kind,
                            "gt_count": len(gt_line_set),
                            "pred_count": len(pred_line_set),
                            "tp": tp,
                            "fp": fp,
                            "fn": fn,
                            "fn_in_indexed": len(idx_fn_set),
                            "missed_sample": sample_missed,
                        }
                    )

        if fp > 0 and len(failures["false_positive"]) < 15:
            fp_sites = [
                f"{os.path.relpath(rp, gt.repo_path) if rp.startswith(gt.repo_path) else rp}:{l0 + 1}"
                for rp, l0 in sorted(pred_line_set - gt_line_set)[:5]
            ]
            failures["false_positive"].append(
                {
                    "file": def_occ.rel_path,
                    "line": def_occ.line_0 + 1,
                    "token": def_occ.token_text,
                    "symbol": sym,
                    "kind": kind,
                    "gt_count": len(gt_line_set),
                    "pred_count": len(pred_line_set),
                    "fp_count": fp,
                    "fp_sample": fp_sites,
                }
            )

    def prf(tp_: int, fp_: int, fn_: int) -> tuple[float, float, float]:
        p = tp_ / (tp_ + fp_) if (tp_ + fp_) > 0 else 0.0
        r = tp_ / (tp_ + fn_) if (tp_ + fn_) > 0 else 0.0
        f = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        return round(p, 6), round(r, 6), round(f, 6)

    micro_p, micro_r, micro_f1 = prf(total_tp, total_fp, total_fn)
    strict_p, strict_r, strict_f1 = prf(strict_tp, strict_fp, strict_fn)
    col_p, col_r, col_f1 = prf(col_tp, col_fp, col_fn)
    idx_p, idx_r, idx_f1 = prf(idx_tp, idx_fp, idx_fn)

    n = len(samples)
    macro_p = round(sum(macro_precs) / n, 6) if n else 0.0
    macro_r = round(sum(macro_recs) / n, 6) if n else 0.0
    macro_f1 = round(sum(macro_f1s) / n, 6) if n else 0.0

    by_kind_out = {}
    for k, d in sorted(by_kind_counts.items()):
        kp, kr, kf = prf(d["tp"], d["fp"], d["fn"])
        by_kind_out[k] = {
            "symbols": d["symbols"],
            "tp": d["tp"],
            "fp": d["fp"],
            "fn": d["fn"],
            "micro_precision": kp,
            "micro_recall": kr,
            "micro_f1": kf,
            "silent_miss_symbols": d["silent_miss_symbols"],
            "honest_incomplete_miss_symbols": d["honest_incomplete_miss_symbols"],
            "target_unresolved_symbols": d["target_unresolved_symbols"],
        }

    return {
        "total_sampled": n,
        "total_gt_refs": total_gt_refs,
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "micro_precision": micro_p,
        "micro_recall": micro_r,
        "micro_f1": micro_f1,
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f1,
        "scip_strict_micro": {
            "tp": strict_tp,
            "fp": strict_fp,
            "fn": strict_fn,
            "precision": strict_p,
            "recall": strict_r,
            "f1": strict_f1,
            "verified_trait_impl_hits": verified_trait_impl_def_hits + verified_trait_impl_call_hits,
            "verified_trait_impl_def_hits": verified_trait_impl_def_hits,
            "verified_trait_impl_call_hits": verified_trait_impl_call_hits,
        },
        "exact_col_micro": {"precision": col_p, "recall": col_r, "f1": col_f1},
        "indexed_scope_micro": {
            "precision": idx_p,
            "recall": idx_r,
            "f1": idx_f1,
            "fn_outside_indexed_targets": fn_outside_indexed_targets,
        },
        "exact_complete_match_symbols": exact_complete_symbols,
        "exact_complete_match_rate": round(exact_complete_symbols / n, 6) if n else 0.0,
        "honest_incomplete_miss_symbols": honest_incomplete_miss_symbols,
        "honest_incomplete_miss_symbol_rate": round(honest_incomplete_miss_symbols / n, 6) if n else 0.0,
        "honest_incomplete_miss_fn_count": honest_incomplete_miss_fn_count,
        "honest_incomplete_miss_occ_rate": round(honest_incomplete_miss_fn_count / total_gt_refs, 6) if total_gt_refs else 0.0,
        "target_unresolved_symbols": target_unresolved_symbols,
        "target_unresolved_symbol_rate": round(target_unresolved_symbols / n, 6) if n else 0.0,
        "target_unresolved_fn_count": target_unresolved_fn_count,
        "silent_miss_symbols": silent_miss_symbols,
        "silent_miss_symbol_rate": round(silent_miss_symbols / n, 6) if n else 0.0,
        "silent_miss_fn_count": silent_miss_fn_count,
        "silent_miss_occ_rate": round(silent_miss_fn_count / total_gt_refs, 6) if total_gt_refs else 0.0,
        "silent_miss_in_indexed_symbols": silent_miss_in_indexed_symbols,
        "silent_miss_in_indexed_fn_count": silent_miss_in_indexed_fn_count,
        "by_kind": by_kind_out,
        "latency_ms": {
            "p50": percentile(latencies, 50),
            "p95": percentile(latencies, 95),
            "mean": round(sum(latencies) / len(latencies), 3) if latencies else 0.0,
            "max": round(max(latencies), 3) if latencies else 0.0,
        },
        "cli_peak_rss_mb": round(peak_rss_mb, 2),
        "cli_peak_phys_mb": round(peak_phys_mb, 2),
        "top_failures": failures,
    }


def verify_decoder_spotcheck(gt: RepoGroundTruth, count: int = 10) -> None:
    """Print deterministic spot-check of decoded SCIP definitions & refs against source lines."""
    rng = make_repo_rng(12345, gt.repo_name, "verify")
    syms = [s for s, ds in gt.defs_by_symbol.items() if len(ds) == 1 and gt.refs_by_symbol.get(s)]
    rng.shuffle(syms)
    print(f"=== SCIP Decoder Spot-Check: {gt.repo_name} ({gt.total_docs} docs, {gt.nonlocal_workspace_symbols} ws symbols) ===")
    for sym in syms[:count]:
        d = gt.defs_by_symbol[sym][0]
        r = gt.refs_by_symbol[sym][0]
        d_line = gt.line_table.decode_line(d.realpath, d.line_0)
        r_line = gt.line_table.decode_line(r.realpath, r.line_0)
        kind = infer_symbol_kind_from_scip(sym, gt.sym_info.get(sym))
        print(f"  [{kind}] {sym}")
        print(f"    DEF {d.rel_path}:{d.line_0 + 1}:{d.byte_col_0 + 1} (u16={d.utf16_col_0}) tok={d.token_text!r} | {d_line.strip()[:90]}")
        print(f"    REF {r.rel_path}:{r.line_0 + 1}:{r.byte_col_0 + 1} (u16={r.utf16_col_0}) tok={r.token_text!r} | {r_line.strip()[:90]}")


def aggregate_repos(repo_results: list[dict[str, Any]]) -> dict[str, Any]:
    def_total = sum(r["goto_def"]["total_sampled"] for r in repo_results)
    def_exact = sum(r["goto_def"]["exact_match_count"] for r in repo_results)
    def_sf = sum(r["goto_def"]["same_file_diff_line_count"] for r in repo_results)
    def_unres = sum(r["goto_def"]["honest_unresolved_count"] for r in repo_results)
    def_wrong = sum(r["goto_def"]["wrong_target_count"] for r in repo_results)
    def_ws_reg_coll = sum(r["goto_def"].get("scip_ws_registry_collision_count", 0) for r in repo_results)
    def_wrong_excl_coll = max(0, def_wrong - def_ws_reg_coll)

    ref_syms = sum(r["find_refs"]["total_sampled"] for r in repo_results)
    ref_gt = sum(r["find_refs"]["total_gt_refs"] for r in repo_results)
    ref_tp = sum(r["find_refs"]["tp"] for r in repo_results)
    ref_fp = sum(r["find_refs"]["fp"] for r in repo_results)
    ref_fn = sum(r["find_refs"]["fn"] for r in repo_results)
    ref_honest_sym = sum(r["find_refs"]["honest_incomplete_miss_symbols"] for r in repo_results)
    ref_honest_fn = sum(r["find_refs"]["honest_incomplete_miss_fn_count"] for r in repo_results)
    ref_unres_sym = sum(r["find_refs"]["target_unresolved_symbols"] for r in repo_results)
    ref_unres_fn = sum(r["find_refs"]["target_unresolved_fn_count"] for r in repo_results)
    ref_silent_sym = sum(r["find_refs"]["silent_miss_symbols"] for r in repo_results)
    ref_silent_fn = sum(r["find_refs"]["silent_miss_fn_count"] for r in repo_results)

    mp = ref_tp / (ref_tp + ref_fp) if (ref_tp + ref_fp) else 0.0
    mr = ref_tp / (ref_tp + ref_fn) if (ref_tp + ref_fn) else 0.0
    mf1 = (2 * mp * mr / (mp + mr)) if (mp + mr) else 0.0

    def r6(a: int, b: int) -> float:
        return round(a / b, 6) if b else 0.0

    return {
        "repos_count": len(repo_results),
        "goto_def": {
            "total_sampled": def_total,
            "exact_match_count": def_exact,
            "exact_match_rate": r6(def_exact, def_total),
            "same_file_diff_line_count": def_sf,
            "same_file_diff_line_rate": r6(def_sf, def_total),
            "honest_unresolved_count": def_unres,
            "honest_unresolved_rate": r6(def_unres, def_total),
            "wrong_target_count": def_wrong,
            "wrong_target_rate": r6(def_wrong, def_total),
            "scip_ws_registry_collision_count": def_ws_reg_coll,
            "wrong_target_excl_scip_collisions_count": def_wrong_excl_coll,
            "wrong_target_excl_scip_collisions_rate": r6(def_wrong_excl_coll, def_total),
            "max_p95_ms": max((r["goto_def"]["latency_ms"]["p95"] for r in repo_results), default=0.0),
            "max_server_rss_mb": max(
                (r["goto_def"]["server_memory_post_soak"].get("ps_rss_mb", 0.0) for r in repo_results),
                default=0.0,
            ),
            "max_server_phys_mb": max(
                (r["goto_def"]["server_memory_post_soak"].get("phys_footprint_mb", 0.0) for r in repo_results),
                default=0.0,
            ),
        },
        "find_refs": {
            "total_sampled": ref_syms,
            "total_gt_refs": ref_gt,
            "tp": ref_tp,
            "fp": ref_fp,
            "fn": ref_fn,
            "micro_precision": round(mp, 6),
            "micro_recall": round(mr, 6),
            "micro_f1": round(mf1, 6),
            "macro_f1_mean": round(
                sum(r["find_refs"]["macro_f1"] for r in repo_results) / len(repo_results), 6
            )
            if repo_results
            else 0.0,
            "honest_incomplete_miss_symbols": ref_honest_sym,
            "honest_incomplete_miss_symbol_rate": r6(ref_honest_sym, ref_syms),
            "honest_incomplete_miss_fn_count": ref_honest_fn,
            "honest_incomplete_miss_occ_rate": r6(ref_honest_fn, ref_gt),
            "target_unresolved_symbols": ref_unres_sym,
            "target_unresolved_symbol_rate": r6(ref_unres_sym, ref_syms),
            "target_unresolved_fn_count": ref_unres_fn,
            "silent_miss_symbols": ref_silent_sym,
            "silent_miss_symbol_rate": r6(ref_silent_sym, ref_syms),
            "silent_miss_fn_count": ref_silent_fn,
            "silent_miss_occ_rate": r6(ref_silent_fn, ref_gt),
            "max_p95_ms": max((r["find_refs"]["latency_ms"]["p95"] for r in repo_results), default=0.0),
        },
    }


def run_rsym_stats_snapshot(rsym_bin: str, world_path: str) -> dict[str, Any]:
    """Run `rsym --json stats --top 20 --fresh allow` against `world_path` and extract key metrics."""
    out = subprocess.check_output(
        [rsym_bin, "--json", "stats", "--top", "20", "--world", world_path, "--fresh", "allow"],
        env=toolchain_env(),
        text=True,
    )
    raw = json.loads(out)
    data = raw.get("data") or {}
    types = data.get("types") or {}
    calls = data.get("calls") or {}
    paths = data.get("paths") or {}
    telem = data.get("telemetry") or {}
    pm_disabled = 0
    for item in data.get("failures") or []:
        if item.get("reason") == "proc_macro_disabled":
            pm_disabled = int(item.get("count", 0) or 0)
            break
    t_tot = int(types.get("total", 0) or 0)
    t_kn = int(types.get("known", 0) or 0)
    c_tot = int(calls.get("total", 0) or 0)
    c_res = int(calls.get("resolved", 0) or 0)
    p_tot = int(paths.get("total", 0) or 0)
    p_res = int(paths.get("resolved", 0) or 0)
    return {
        "types_known": t_kn,
        "types_total": t_tot,
        "types_known_rate": round(t_kn / t_tot, 6) if t_tot else 0.0,
        "calls_resolved": c_res,
        "calls_total": c_tot,
        "calls_resolved_rate": round(c_res / c_tot, 6) if c_tot else 0.0,
        "paths_resolved": p_res,
        "paths_total": p_tot,
        "paths_resolved_rate": round(p_res / p_tot, 6) if p_tot else 0.0,
        "failures_total": int(data.get("failures_total", 0) or 0),
        "proc_macro_disabled_failures": pm_disabled,
        "elapsed_ms": round(float(telem.get("elapsed_ms", raw.get("elapsed_ms", 0.0)) or 0.0), 2),
        "peak_phys_mb": round(float(telem.get("peak_phys_mb", raw.get("phys_mb", 0.0)) or 0.0), 2),
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="SCIP differential parity benchmark for rsym")
    ap.add_argument(
        "--corpus",
        choices=["dev", "holdout", "appstack", "all-features"],
        default="dev",
        help="Select Dev, Holdout, Application-Stack Holdout (`appstack`), or `--all-features` corpus",
    )
    ap.add_argument("--all-features", action="store_true", help="Index and query with --all-features")
    ap.add_argument("--repos", nargs="*", help="Filter repo names (default: all available corpora in selected set)")
    ap.add_argument("--repo", action="append", default=[], help="Extra repo spec name=path")
    ap.add_argument("--scip-cache", default=None)
    ap.add_argument("--worlds-dir", default=None)
    ap.add_argument("--cargo-targets-dir", default=None)
    ap.add_argument("--ra-bin", default=DEFAULT_RA_BIN)
    ap.add_argument("--bin-dir", default=None, help="Directory containing `rsym` and `rsym-lsp` binaries (overrides --rsym-bin/--lsp-bin)")
    ap.add_argument("--rsym-bin", default=DEFAULT_RSYM_BIN)
    ap.add_argument("--lsp-bin", default=DEFAULT_LSP_BIN)
    ap.add_argument("--def-samples", type=int, default=500)
    ap.add_argument("--ref-samples", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--generate-scip", action="store_true", help="Generate missing .scip files via rust-analyzer scip")
    ap.add_argument("--no-refresh-stale", action="store_true", help="Fail instead of auto-regenerating stale .scip files")
    ap.add_argument("--force-reindex", action="store_true", help="Force re-indexing rsym worlds")
    ap.add_argument("--include-examples", action="store_true", help="Include examples/benches/build.rs in query samples")
    ap.add_argument("--proc-macros", action="store_true", help="Opt-in: index and query with --proc-macros using pre-compiled dylibs")
    ap.add_argument(
        "--proc-macros-compare",
        action="store_true",
        help="Run side-by-side Untrusted Default vs Opt-In --proc-macros comparison (stats + SCIP Def + SCIP Refs)",
    )
    ap.add_argument("--verify-decoder", action="store_true", help="Print decoded SCIP spot-check and exit")
    ap.add_argument("--output", default=None)
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    is_holdout = args.corpus == "holdout"
    is_appstack = args.corpus == "appstack"
    is_all_features = args.corpus == "all-features"
    if is_all_features:
        args.all_features = True
    if args.scip_cache is None:
        if is_holdout:
            args.scip_cache = HOLDOUT_SCIP_CACHE
        elif is_appstack:
            args.scip_cache = APPSTACK_SCIP_CACHE
        elif is_all_features:
            args.scip_cache = ALL_FEATURES_SCIP_CACHE
        else:
            args.scip_cache = DEFAULT_SCIP_CACHE
    if args.worlds_dir is None:
        if is_holdout:
            args.worlds_dir = HOLDOUT_WORLDS_DIR
        elif is_appstack:
            args.worlds_dir = APPSTACK_WORLDS_DIR
        elif is_all_features:
            args.worlds_dir = ALL_FEATURES_WORLDS_DIR
        else:
            args.worlds_dir = DEFAULT_WORLDS_DIR
    if args.cargo_targets_dir is None:
        args.cargo_targets_dir = HOLDOUT_CARGO_TARGETS if (is_holdout or is_appstack or is_all_features) else DEFAULT_CARGO_TARGETS
    if args.output is None:
        if args.proc_macros_compare:
            args.output = PROC_MACRO_COMPARE_OUT_PATH
        elif is_holdout:
            args.output = HOLDOUT_OUT_PATH
        elif is_appstack:
            args.output = APPSTACK_OUT_PATH
        elif is_all_features:
            args.output = ALL_FEATURES_OUT_PATH
        else:
            args.output = DEFAULT_OUT_PATH

    if args.bin_dir:
        args.rsym_bin = os.path.join(os.path.abspath(args.bin_dir), "rsym")
        args.lsp_bin = os.path.join(os.path.abspath(args.bin_dir), "rsym-lsp")
        for b in (args.rsym_bin, args.lsp_bin):
            if not os.path.isfile(b):
                sys.exit(f"Binary not found in --bin-dir: {b}")

    if is_holdout:
        repo_specs = list(HOLDOUT_REPOS)
    elif is_appstack:
        repo_specs = list(APPSTACK_REPOS)
    elif is_all_features:
        repo_specs = list(ALL_FEATURES_REPOS)
    else:
        repo_specs = list(DEFAULT_REPOS)
    for spec in args.repo:
        if "=" not in spec:
            sys.exit(f"Invalid --repo {spec!r}, expected name=path")
        nm, p = spec.split("=", 1)
        repo_specs.append({"name": nm, "path": os.path.abspath(p), "tier": "custom", "ref": "local"})

    if args.repos:
        want = set(args.repos)
        repo_specs = [r for r in repo_specs if r["name"] in want]
    else:
        repo_specs = [r for r in repo_specs if os.path.isdir(r["path"])]

    if not repo_specs:
        sys.exit("No matching corpus repositories found")

    if args.verify_decoder:
        for spec in repo_specs:
            scip_path = ensure_scip_index(
                spec["name"],
                spec["path"],
                args.scip_cache,
                args.ra_bin,
                args.generate_scip,
                refresh_stale=not args.no_refresh_stale,
                cargo_targets_dir=args.cargo_targets_dir,
                cleanup_tmp_target=is_holdout,
            )
            gt = build_ground_truth(spec["name"], spec["path"], scip_path, args.include_examples)
            verify_decoder_spotcheck(gt, count=8)
        return 0

    rsym_ver = subprocess.check_output([args.rsym_bin, "--version"], text=True).strip()
    ra_ver = subprocess.check_output([args.ra_bin, "--version"], text=True).strip()

    if args.proc_macros_compare:
        t_cmp = time.perf_counter()
        cmp_repos: list[dict[str, Any]] = []
        for spec in repo_specs:
            name = spec["name"]
            path = os.path.realpath(spec["path"])
            pm_dir = resolve_proc_macro_target_dir(name, path, args.cargo_targets_dir)
            if not pm_dir:
                print(f"[proc-macros-compare] skipping {name}: no compiled proc-macro dylibs found", flush=True)
                continue
            print(f"\n=== [proc-macros-compare: {name}] dylibs={pm_dir} ===", flush=True)
            scip_path = ensure_scip_index(
                name,
                path,
                args.scip_cache,
                args.ra_bin,
                args.generate_scip,
                refresh_stale=not args.no_refresh_stale,
                cargo_targets_dir=args.cargo_targets_dir,
                cleanup_tmp_target=is_holdout,
            )
            gt = build_ground_truth(name, path, scip_path, args.include_examples)
            def_samples = sample_goto_def_sites(gt, args.def_samples, args.seed, args.include_examples) if args.def_samples > 0 else []
            ref_samples = sample_find_refs_symbols(gt, args.ref_samples, args.seed, args.include_examples) if args.ref_samples > 0 else []

            modes_out: dict[str, Any] = {}
            for mode_key, pm_flag in (("untrusted_default", False), ("opt_in_proc_macros", True)):
                w_path, idx_info = ensure_rsym_world(
                    name,
                    path,
                    args.worlds_dir,
                    args.rsym_bin,
                    force_reindex=True,
                    proc_macros=pm_flag,
                    cargo_targets_dir=args.cargo_targets_dir,
                )
                st_snap = run_rsym_stats_snapshot(args.rsym_bin, w_path)
                def_r = run_goto_def_bench(
                    gt,
                    def_samples,
                    w_path,
                    args.lsp_bin,
                    proc_macros=pm_flag,
                    cargo_targets_dir=args.cargo_targets_dir,
                )
                ref_r = run_find_refs_bench(gt, ref_samples, w_path, args.rsym_bin)
                modes_out[mode_key] = {
                    "index": {
                        "wall_ms": idx_info.get("wall_ms"),
                        "defs": idx_info.get("defs"),
                        "impls": idx_info.get("impls"),
                        "world_bytes": idx_info.get("world_bytes"),
                        "mem_peak_phys_mb": round(float(idx_info.get("mem_peak_phys_mb", 0.0) or 0.0), 2),
                    },
                    "stats": st_snap,
                    "goto_def": {
                        "total_sampled": def_r["total_sampled"],
                        "exact_match_count": def_r["exact_match_count"],
                        "exact_match_rate": def_r["exact_match_rate"],
                        "honest_unresolved_rate": def_r["honest_unresolved_rate"],
                        "wrong_target_count": def_r["wrong_target_count"],
                        "wrong_target_rate": def_r["wrong_target_rate"],
                        "p95_ms": def_r["latency_ms"]["p95"],
                        "phys_mb": def_r["server_memory_post_soak"].get("phys_footprint_mb", 0.0),
                    },
                    "find_refs": {
                        "total_sampled": ref_r["total_sampled"],
                        "micro_precision": ref_r["micro_precision"],
                        "micro_recall": ref_r["micro_recall"],
                        "micro_f1": ref_r["micro_f1"],
                        "silent_miss_symbols": ref_r["silent_miss_symbols"],
                        "p95_ms": ref_r["latency_ms"]["p95"],
                    },
                }
                print(
                    f"  [{mode_key:18s}] types={st_snap['types_known_rate']*100:.2f}% "
                    f"pm_disabled={st_snap['proc_macro_disabled_failures']} fails={st_snap['failures_total']} | "
                    f"def={def_r['exact_match_rate']*100:.1f}% (wrong={def_r['wrong_target_count']}) | "
                    f"refs F1={ref_r['micro_f1']*100:.1f}% | idx={idx_info.get('wall_ms')}ms",
                    flush=True,
                )

            u, p = modes_out["untrusted_default"], modes_out["opt_in_proc_macros"]
            cmp_repos.append(
                {
                    "name": name,
                    "tier": spec["tier"],
                    "ref": spec["ref"],
                    "proc_macro_target_dir": sanitize_output_path(pm_dir),
                    "untrusted_default": u,
                    "opt_in_proc_macros": p,
                    "deltas": {
                        "types_known_pp": round((p["stats"]["types_known_rate"] - u["stats"]["types_known_rate"]) * 100.0, 2),
                        "calls_resolved_pp": round((p["stats"]["calls_resolved_rate"] - u["stats"]["calls_resolved_rate"]) * 100.0, 2),
                        "failures_delta": p["stats"]["failures_total"] - u["stats"]["failures_total"],
                        "proc_macro_disabled_delta": p["stats"]["proc_macro_disabled_failures"] - u["stats"]["proc_macro_disabled_failures"],
                        "goto_def_exact_pp": round((p["goto_def"]["exact_match_rate"] - u["goto_def"]["exact_match_rate"]) * 100.0, 2),
                        "goto_def_wrong_delta": p["goto_def"]["wrong_target_count"] - u["goto_def"]["wrong_target_count"],
                        "find_refs_f1_pp": round((p["find_refs"]["micro_f1"] - u["find_refs"]["micro_f1"]) * 100.0, 2),
                    },
                }
            )

        def _agg_mode(key: str) -> dict[str, Any]:
            tk = sum(r[key]["stats"]["types_known"] for r in cmp_repos)
            tt = sum(r[key]["stats"]["types_total"] for r in cmp_repos)
            cr = sum(r[key]["stats"]["calls_resolved"] for r in cmp_repos)
            ct = sum(r[key]["stats"]["calls_total"] for r in cmp_repos)
            ft = sum(r[key]["stats"]["failures_total"] for r in cmp_repos)
            pmd = sum(r[key]["stats"]["proc_macro_disabled_failures"] for r in cmp_repos)
            de = sum(r[key]["goto_def"]["exact_match_count"] for r in cmp_repos)
            dt = sum(r[key]["goto_def"]["total_sampled"] for r in cmp_repos)
            dw = sum(r[key]["goto_def"]["wrong_target_count"] for r in cmp_repos)
            return {
                "types_known_rate": round(tk / tt, 6) if tt else 0.0,
                "calls_resolved_rate": round(cr / ct, 6) if ct else 0.0,
                "failures_total": ft,
                "proc_macro_disabled_failures": pmd,
                "goto_def_exact_rate": round(de / dt, 6) if dt else 0.0,
                "goto_def_wrong_count": dw,
                "goto_def_total_sampled": dt,
                "max_lsp_phys_mb": max((r[key]["goto_def"]["phys_mb"] for r in cmp_repos), default=0.0),
                "max_def_p95_ms": max((r[key]["goto_def"]["p95_ms"] for r in cmp_repos), default=0.0),
            }

        cmp_payload = {
            "schema_version": 1,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "platform": f"{platform.system().lower()}_{platform.machine().lower()}",
            "rsym_version": rsym_ver,
            "ra_version": ra_ver,
            "elapsed_sec": round(time.perf_counter() - t_cmp, 2),
            "repos_count": len(cmp_repos),
            "summary": {
                "untrusted_default": _agg_mode("untrusted_default"),
                "opt_in_proc_macros": _agg_mode("opt_in_proc_macros"),
            },
            "repos": cmp_repos,
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(sanitize_json_payload(cmp_payload), f, indent=2)
        print(f"\nWrote proc-macro comparison report to {args.output} ({cmp_payload['elapsed_sec']}s)", flush=True)
        return 0

    t_all = time.perf_counter()
    repo_results: list[dict[str, Any]] = []

    for spec in repo_specs:
        name = spec["name"]
        path = os.path.realpath(spec["path"])
        print(f"\n=== [{name}] ({spec['tier']}) {path} ===", flush=True)
        scip_path = ensure_scip_index(
            name,
            path,
            args.scip_cache,
            args.ra_bin,
            args.generate_scip,
            refresh_stale=not args.no_refresh_stale,
            cargo_targets_dir=args.cargo_targets_dir,
            cleanup_tmp_target=is_holdout,
            all_features=args.all_features,
        )
        gt = build_ground_truth(name, path, scip_path, args.include_examples)
        print(
            f"  SCIP decoded in {gt.scip_meta['decode_sec']}s: {gt.rs_docs_in_scope} in-scope .rs docs "
            f"({gt.excluded_non_indexed_docs} examples/benches/build.rs), "
            f"{gt.nonlocal_workspace_symbols} ws symbols, {gt.total_raw_occurrences} raw occs "
            f"(oob_skipped={gt.oob_occurrences_skipped})",
            flush=True,
        )

        world_path, index_info = ensure_rsym_world(
            name,
            path,
            args.worlds_dir,
            args.rsym_bin,
            force_reindex=args.force_reindex,
            proc_macros=args.proc_macros,
            cargo_targets_dir=args.cargo_targets_dir,
            all_features=args.all_features,
        )

        def_samples = sample_goto_def_sites(gt, args.def_samples, args.seed, args.include_examples) if args.def_samples > 0 else []
        if def_samples:
            print(f"  Running Go-to-Def ({len(def_samples)} sampled sites) via rsym-lsp...", flush=True)
        def_res = run_goto_def_bench(
            gt,
            def_samples,
            world_path,
            args.lsp_bin,
            proc_macros=args.proc_macros,
            cargo_targets_dir=args.cargo_targets_dir,
            all_features=args.all_features,
        )
        if def_samples:
            coll_n = def_res.get("scip_ws_registry_collision_count", 0)
            coll_suffix = (
                f" [excl {coll_n} SCIP ws/reg collisions: {def_res['wrong_target_excl_scip_collisions_rate']*100:.2f}%]"
                if coll_n > 0
                else ""
            )
            print(
                f"    Def: exact={def_res['exact_match_rate']*100:.1f}% "
                f"same_file={def_res['same_file_diff_line_rate']*100:.1f}% "
                f"unresolved={def_res['honest_unresolved_rate']*100:.1f}% "
                f"WRONG={def_res['wrong_target_rate']*100:.2f}%{coll_suffix} "
                f"(P95={def_res['latency_ms']['p95']:.1f}ms, RSS={def_res['server_memory_post_soak'].get('ps_rss_mb', 0):.1f}MB)",
                flush=True,
            )

        ref_samples = sample_find_refs_symbols(gt, args.ref_samples, args.seed, args.include_examples) if args.ref_samples > 0 else []
        if ref_samples:
            print(f"  Running Find-Refs ({len(ref_samples)} sampled symbols) via rsym refs...", flush=True)
        ref_res = run_find_refs_bench(gt, ref_samples, world_path, args.rsym_bin)
        if ref_samples:
            print(
                f"    Refs: micro P={ref_res['micro_precision']*100:.1f}% R={ref_res['micro_recall']*100:.1f}% "
                f"F1={ref_res['micro_f1']*100:.1f}% | macro F1={ref_res['macro_f1']*100:.1f}% | "
                f"honest_inc_sym={ref_res['honest_incomplete_miss_symbols']} "
                f"unres_sym={ref_res['target_unresolved_symbols']} "
                f"SILENT_MISS_SYM={ref_res['silent_miss_symbols']}/{ref_res['total_sampled']} "
                f"(P95={ref_res['latency_ms']['p95']:.1f}ms)",
                flush=True,
            )

        repo_results.append(
            {
                "name": name,
                "tier": spec["tier"],
                "ref": spec["ref"],
                "path": sanitize_output_path(path),
                "scip_file": sanitize_output_path(scip_path),
                "scip_meta": gt.scip_meta,
                "corpus_stats": {
                    "total_scip_docs": gt.total_docs,
                    "rs_docs_in_scope": gt.rs_docs_in_scope,
                    "excluded_non_indexed_docs": gt.excluded_non_indexed_docs,
                    "total_raw_occurrences": gt.total_raw_occurrences,
                    "oob_occurrences_skipped": gt.oob_occurrences_skipped,
                    "nonlocal_workspace_symbols": gt.nonlocal_workspace_symbols,
                },
                "rsym_index": index_info,
                "goto_def": def_res,
                "find_refs": ref_res,
            }
        )

    payload = {
        "schema_version": 1,
        "corpus": args.corpus,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "platform": f"{platform.system().lower()}_{platform.machine().lower()}",
        "rsym_version": rsym_ver,
        "rsym_bin": sanitize_output_path(args.rsym_bin),
        "lsp_bin": sanitize_output_path(args.lsp_bin),
        "ra_version": ra_ver,
        "config": {
            "corpus": args.corpus,
            "proc_macros": args.proc_macros,
            "seed": args.seed,
            "def_samples_per_repo": args.def_samples,
            "ref_samples_per_repo": args.ref_samples,
            "include_examples": args.include_examples,
        },
        "elapsed_sec": round(time.perf_counter() - t_all, 2),
        "summary": aggregate_repos(repo_results),
        "repos": repo_results,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(sanitize_json_payload(payload), f, indent=2)
    print(f"\nWrote SCIP parity report to {args.output} ({payload['elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
