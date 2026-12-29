# Third-Party Licenses and Provenance

rsym is dual-licensed under the [MIT License](LICENSE-MIT) or the [Apache License, Version 2.0](LICENSE-APACHE), at your option.

This document records the provenance of derived/adapted code in this repository and license notices for third-party dependencies.

---

## Derived & Adapted Source Code

### 1. `crates/rsym-parser` — Derived from `rust-analyzer` (`crates/parser` and `crates/edition`)

- **Upstream project**: [rust-lang/rust-analyzer](https://github.com/rust-lang/rust-analyzer) (`crates/parser`, plus `crates/edition/src/lib.rs` adapted in `crates/rsym-parser/src/edition.rs`)
- **Public upstream base**: [`5964147a21552c9ac2d67144e90ec8af8c068829`](https://github.com/rust-lang/rust-analyzer/commit/5964147a21552c9ac2d67144e90ec8af8c068829)
- **Intermediate modified snapshot**: `1d49649b88591a484f40d7ca817c0fc6877f0233` (9 local commits on top of `5964147a21552c9ac2d67144e90ec8af8c068829`, modifying 7 files in `crates/parser/src/` for packed parser `Input`, lexing/event allocation reductions, and shortcut adjustments)
- **Upstream license**: `MIT OR Apache-2.0`
- **Copyright**: The rust-analyzer developers
- **Modifications in rsym**:
  - Standalone integration outside the `rust-analyzer` workspace: inlined `crates/edition/src/lib.rs` as `crates/rsym-parser/src/edition.rs` and removed/replaced internal workspace helper dependencies (`stdx`, `tracing`).
  - Added `ParseMode::SkeletonOnly` single-pass body skipping, token-stream slicing, raw-string literal unescaping helpers, and lightweight streaming event output tailored for zero-AST indexing.
  - Modified files carry their changes within `crates/rsym-parser/src/`.

### 2. `crates/rsym-parser/src/frontmatter.rs` — Copied from `rust-lang/cargo`

- **Upstream project**: [rust-lang/cargo](https://github.com/rust-lang/cargo) (`src/cargo/util/frontmatter.rs`, propagated via `rust-analyzer`)
- **Upstream base commit**: [`367fd9f213750cd40317803dd0a5a3ce3f0c676d`](https://github.com/rust-lang/cargo/commit/367fd9f213750cd40317803dd0a5a3ce3f0c676d)
- **Upstream license**: `MIT OR Apache-2.0`
- **Copyright**: The Rust Project Developers

### 3. Conformance Test Fixtures & Harness (`bench/conformance/catalog.json`, `bench/ra_conformance.py`)

- **Upstream project**: [rust-lang/rust-analyzer](https://github.com/rust-lang/rust-analyzer) (37 upstream test source files under `crates/ide*`, plus fixture-parsing utilities in `crates/stdx`, `crates/test-utils`, and `crates/test-fixture`)
- **Public upstream base**: [`5964147a21552c9ac2d67144e90ec8af8c068829`](https://github.com/rust-lang/rust-analyzer/commit/5964147a21552c9ac2d67144e90ec8af8c068829) (all 37 test source files were verified byte-identical across the intermediate snapshot `1d49649b88591a484f40d7ca817c0fc6877f0233`)
- **Upstream license**: `MIT OR Apache-2.0`
- **Copyright**: The rust-analyzer developers
- **Included & adapted material**:
  - `bench/conformance/catalog.json`: 1,173 test fixture entries (977 in-scope with extracted fixtures and check specifications, 192 out-of-scope, 4 harness-skipped) extracted from 37 upstream test source files across 11 LSP capability families.
  - `bench/ra_conformance.py`: Contains an adapted copy of `BASE_ITEMS_FIXTURE` and Python port of `concat_fixture` (from `crates/ide-completion/src/tests.rs`), `trim_indent` (from `crates/stdx`), and Python ports of `rust-analyzer`'s fixture, cursor (`$0`), annotation (`//^^^`), and tag (`<fold>`) parsing helpers (`extract_line_annotations`, `extract_annotations`, `extract_tags`, and `parse_ra_fixture` from `crates/test-utils` / `crates/test-fixture`).

---

## Original rsym Crates Interoperating with Upstream Components

- **`crates/rsym-mbe`**: Original rsym implementation of declarative `macro_rules!` expansion, `include!()` / `OUT_DIR` resolution, and a JSON-RPC IPC client for the toolchain's `rust-analyzer-proc-macro-srv`. It does not vendor `ra_ap_mbe` or `rust-analyzer`'s `proc-macro-api`.
- **`crates/rsym-ty`**: Original rsym ephemeral `bumpalo` arena (`ArenaInterner`) implementing `rustc_type_ir::Interner` to invoke the published `ra-ap-rustc_next_trait_solver` crate (`MIT OR Apache-2.0`) directly without Salsa or Rowan.

---

## Third-Party Crate Dependencies (`Cargo.lock`)

All locked Rust dependencies in `Cargo.lock` use permissive open-source licenses (`MIT`, `MIT OR Apache-2.0`, `CC0-1.0 OR Apache-2.0 OR Apache-2.0 WITH LLVM-exception`, `CC0-1.0 OR MIT-0 OR Apache-2.0`, `Unlicense OR MIT`, `Zlib`, `Zlib OR Apache-2.0 OR MIT`, `(MIT OR Apache-2.0) AND Unicode-3.0`, and `Unicode-3.0`). No GPL, AGPL, LGPL, or MPL dependencies are used.

Release archives built by `.github/workflows/release.yml` bundle `LICENSE-MIT`, `LICENSE-APACHE`, and this `THIRD_PARTY_LICENSES.md` file alongside the `rsym` and `rsym-lsp` binaries. When installing from source (`cargo install`) or via installer scripts, full license notices remain available in this repository and in the corresponding GitHub Release archive.

Notable third-party components linked into `rsym` / `rsym-lsp` binaries:

- **`ra-ap-rustc_next_trait_solver`, `ra-ap-rustc_type_ir`, `ra-ap-rustc_ast_ir`, `ra-ap-rustc_abi`, `ra-ap-rustc_hashes`, `ra-ap-rustc_index`, `ra-ap-rustc_lexer`**: Published rustc / rust-analyzer crates (`MIT OR Apache-2.0`).
- **`mimalloc` / `libmimalloc-sys`**: Rust allocator wrapper (`MIT`, `Copyright 2019 Octavian Oncescu`) bundling Microsoft `mimalloc` v2 (`MIT`, `Copyright (c) 2018-2025 Microsoft Corporation, Daan Leijen`).
- **`foldhash`**: Fast hashing crate (`Zlib`, `Copyright (c) 2024 Orson Peters`).
- **`fst`**: Finite State Transducer library (`Unlicense OR MIT`).
- **`unicode-ident` & `unicode-properties`**: Unicode identifier and property tables (`(MIT OR Apache-2.0) AND Unicode-3.0`; `unicode-ident`: `Copyright © 1991-2023 Unicode, Inc.`; `unicode-properties`: `Copyright © 1991-2026 Unicode, Inc.` and `Copyright (c) 2015 The Rust Project Developers`).
- **Unicode / ICU4X crates** (`icu_*`, `litemap`, `potential_utf`, `tinystr`, `writeable`, `yoke`, `zerofrom`, `zerotrie`, `zerovec`, pulled transitively via `url`/`idna`): Licensed under `Unicode-3.0` (`Copyright © 2020-2024 Unicode, Inc.`).

Verbatim `Unicode-3.0` license notice covering `unicode-ident`, `unicode-properties`, and locked ICU4X packages:

```text
UNICODE LICENSE V3

COPYRIGHT AND PERMISSION NOTICE

Copyright © 1991-2026 Unicode, Inc.
(unicode-ident: Copyright © 1991-2023 Unicode, Inc.;
 unicode-properties: Copyright © 1991-2026 Unicode, Inc.;
 ICU4X crates: Copyright © 2020-2024 Unicode, Inc.)

NOTICE TO USER: Carefully read the following legal agreement. BY
DOWNLOADING, INSTALLING, COPYING OR OTHERWISE USING DATA FILES, AND/OR
SOFTWARE, YOU UNEQUIVOCALLY ACCEPT, AND AGREE TO BE BOUND BY, ALL OF THE
TERMS AND CONDITIONS OF THIS AGREEMENT. IF YOU DO NOT AGREE, DO NOT
DOWNLOAD, INSTALL, COPY, DISTRIBUTE OR USE THE DATA FILES OR SOFTWARE.

Permission is hereby granted, free of charge, to any person obtaining a
copy of data files and any associated documentation (the "Data Files") or
software and any associated documentation (the "Software") to deal in the
Data Files or Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, and/or sell
copies of the Data Files or Software, and to permit persons to whom the
Data Files or Software are furnished to do so, provided that either (a)
this copyright and permission notice appear with all copies of the Data
Files or Software, or (b) this copyright and permission notice appear in
associated Documentation.

THE DATA FILES AND SOFTWARE ARE PROVIDED "AS IS", WITHOUT WARRANTY OF ANY
KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT OF
THIRD PARTY RIGHTS.

IN NO EVENT SHALL THE COPYRIGHT HOLDER OR HOLDERS INCLUDED IN THIS NOTICE
BE LIABLE FOR ANY CLAIM, OR ANY SPECIAL INDIRECT OR CONSEQUENTIAL DAMAGES,
OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS,
WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION,
ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THE DATA
FILES OR SOFTWARE.

Except as contained in this notice, the name of a copyright holder shall
not be used in advertising or otherwise to promote the sale, use or other
dealings in these Data Files or Software without prior written
authorization of the copyright holder.

SPDX-License-Identifier: Unicode-3.0

—

Portions of ICU4X may have been adapted from ICU4C and/or ICU4J.
ICU 1.8.1 to ICU 57.1 © 1995-2016 International Business Machines Corporation and others.
```
