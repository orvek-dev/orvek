<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/rsym-banner-dark.svg" />
  <img src="docs/assets/rsym-banner-light.svg" alt="rsym — Rust code navigation for editors and agents" width="100%" />
</picture>

**rsym** is a Rust semantic navigation engine built around an immutable, memory-mapped index.

Index a workspace once, then navigate it from your editor (`rsym lsp`), your terminal, or multiple independent coding agents (`rsym --format agent`). Published snapshots are read without an inter-process reader lock, and on-demand type inference runs inside a temporary per-query [`ra-ap-rustc_next_trait_solver`](docs/architecture.md) arena (no Salsa, no resident syntax trees).

> **Limitations & Non-Goals:** rsym prioritizes fast cross-crate navigation, low resident memory, and multi-process sharing — not full IDE feature parity. Complex proc-macros, deeply nested trait/type inference, and single-active-config feature selection (`--target` / `--features` / `--all-features` / `.rsym.toml`) can leave inactive `#[cfg]` files or unexpanded macro sites incomplete. Multi-root LSP sessions isolate each `workspaceFolder` independently (cross-root navigation between separate Cargo workspaces is not linked), and semantic highlighting, formatting, resident AST/Salsa databases, and giant hand-maintained proc-macro rule registries are explicitly out of scope. `rust-analyzer` remains the recommended choice for a full Rust IDE experience.

<p align="center">
  <a href="#quick-start">Quick start</a> · <a href="#how-rsym-compares">How it compares</a> · <a href="#editor-setup">Editors</a> ·
  <a href="#agent-cli">CLI</a> · <a href="#benchmarks--semantic-evaluation">Benchmarks</a> · <a href="#architecture">Architecture</a> · <a href="#workspace-trust">Workspace trust</a>
</p>

## Quick start

### Prebuilt binaries (macOS arm64, Linux x86_64 glibc/musl, Linux aarch64, Windows x86_64)

```sh
# macOS / Linux (installs both `rsym` and `rsym-lsp` to ~/.local/bin)
curl -fsSL https://raw.githubusercontent.com/rsym-dev/rsym/main/scripts/install.sh | sh
rustup component add rust-src
```

```powershell
# Windows (PowerShell, x86_64)
irm https://raw.githubusercontent.com/rsym-dev/rsym/main/scripts/install.ps1 | iex
rustup component add rust-src
```

- **VS Code**: install directly from the [VS Code Marketplace (`rsym-dev.rsym`)](https://marketplace.visualstudio.com/items?itemName=rsym-dev.rsym) (bundles platform binaries; no separate CLI install needed).
- **Release archives & checksums**: download directly from [GitHub Releases](https://github.com/rsym-dev/rsym/releases).
- **Build from source** (requires Rust 1.96+): `cargo install --git https://github.com/rsym-dev/rsym rsym --locked`.

From a Rust workspace (for example, an rsym checkout), build the index and run queries:

```sh
rsym index
rsym def NavEngine::open
rsym refs NavEngine::snapshot_id --explain
rsym calls in NavEngine::open --limit 3
```

Initial `rsym index` invokes `cargo metadata` (trying `--offline` first, with online fallback unless `CARGO_NET_OFFLINE=true` is set) and `rustc --print cfg`, while build scripts (`build.rs`) and procedural macro dylibs remain disabled by default. Navigation queries run offline. rsym writes `.rsym/.gitignore` and `CACHEDIR.TAG` automatically so `.rsym/` stays out of `git status`. In an rsym checkout, `NavEngine::open` resolves to [`engine/mod.rs`](crates/rsym-resolve/src/engine/mod.rs).

## How rsym compares

Different tools optimize for different ownership models of Rust semantic state:

| Tool | Architecture & State Ownership | Best fit |
| --- | --- | --- |
| **[`rust-analyzer`](https://github.com/rust-lang/rust-analyzer)** | Pure in-memory Salsa incremental DB (1–4 GiB RAM on large repos) | Full Rust IDE experience, complex proc-macros, semantic highlighting, formatting, broad assists |
| **[`rust-glancer`](https://github.com/rust-glancer/rust-glancer)** | Persistent incremental query engine (`ajika` on `redb`), per-workspace engine subprocess (`<100 MiB` idle target), declarative proc-macro registry | Low-memory full-IDE editor experience (including semantic highlighting, formatting, and live unsaved trait-impl analysis) |
| **Tree-sitter / search CLIs (`rg`, `ast-grep`, `probe`, `codanna`)** | Fast syntactic/text/BM25/vector scanning without a Rust trait solver | Multi-language search, literal/comment grep, zero-index exploration |
| **`rsym`** | Immutable zero-copy `mmap` index (`world.ridx` + per-crate CAS shards) + ephemeral per-query trait solver arena | **One index shared lock-free across your editor (`rsym lsp`), terminal, multi-worktree repos, and parallel offline coding agents (`rsym --format agent`, `refs --explain`, `impact --between`)** |

You can keep `rust-analyzer` (or `rust-glancer`) in your editor and use rsym’s CLI alongside it.

## Editor setup

Configure your editor to start `rsym lsp` over stdio (or use `rsym-lsp` if it expects a single executable). All examples below use rsym’s untrusted-safe default (no `cargo check` / `build.rs` execution and no compiled proc-macro loading). You can run `rsym index` ahead of time or let `rsym lsp` build the index in the background. See the [editor guide](docs/editors.md) for LSP options and how to opt into diagnostics and proc-macros on trusted workspaces.

rsym supports navigation, hover, completion (including postfix templates), signature help, inlay hints, outlines, folding, selection range, local and fail-closed cross-file rename, real-time syntax diagnostics, version-bound compiler and structural quick fixes (auto-import, fill struct fields, implement missing trait members, fill match arms), runnable CodeLens (`rsym.runSingle` with `rust-analyzer.runSingle` fallback), multi-root `workspaceFolders` isolation, Cargo `examples/` & `benches/`, `.rsym.toml` / `--features auto`, non-Cargo `rust-project.json` workspaces, and unsaved buffers. First-class editor extensions live in [`editors/zed/`](editors/zed/) and [`editors/vscode/`](editors/vscode/). Semantic highlighting and formatting are out of scope.

<details><summary><strong>Zed</strong> · <code>editors/zed/</code> extension or <code>~/.config/zed/settings.json</code></summary>

With the `rsym` Zed extension (`editors/zed/`, extension `id = "rsym"`), enable `rsym` cleanly without hijacking `rust-analyzer`:

```json
{
  "languages": {
    "Rust": {
      "language_servers": ["rsym", "!rust-analyzer"]
    }
  },
  "lsp": {
    "rsym": {
      "binary": {
        "path": "/absolute/path/to/rsym",
        "arguments": ["lsp"]
      }
    }
  }
}
```

Or drop into Zed's `rust-analyzer` slot without the extension (see [`docs/editors.md`](docs/editors.md)). Replace `"/absolute/path/to/rsym"` with the output of `command -v rsym`.

</details>

<details><summary><strong>Neovim 0.11+</strong> · <code>~/.config/nvim/init.lua</code></summary>

```lua
vim.lsp.config("rsym", {
  cmd = { "rsym", "lsp" },
  filetypes = { "rust" },
  root_markers = { "Cargo.toml", ".git" },
})
vim.lsp.enable("rsym")
```

</details>

<details><summary><strong>Helix</strong> · <code>~/.config/helix/languages.toml</code></summary>

```toml
[language-server.rsym]
command = "rsym"
args = ["lsp"]

[[language]]
name = "rust"
language-servers = ["rsym"]
```

</details>

<details><summary><strong>VS Code</strong> · <code>editors/vscode/</code> extension (<code>rsym-dev.rsym</code>) or drop-in <code>settings.json</code></summary>

Install the dedicated `rsym` VS Code extension (`editors/vscode/`, settings under `rsym.*`, runnable command `rsym.runSingle`, feature selector, and opt-in trust prompt), or use the legacy `rust-analyzer` binary override:

```json
{ "rust-analyzer.server.path": "rsym-lsp" }
```

</details>

<details><summary><strong>Claude Code and OpenCode</strong> · LSP for coding agents</summary>

For Claude Code, set `ENABLE_LSP_TOOL=1` and add a plugin `.lsp.json`.

```json
{
  "rust": {
    "command": "rsym",
    "args": ["lsp", "--no-diagnostics", "--no-proc-macros"],
    "extensionToLanguage": { ".rs": "rust" },
    "initializationOptions": { "inlayHints": false }
  }
}
```

For OpenCode, add the server to `opencode.json`.

```json
{
  "lsp": {
    "rust": {
      "command": ["rsym", "lsp", "--no-diagnostics", "--no-proc-macros"],
      "extensions": [".rs"],
      "initialization": { "inlayHints": false }
    }
  }
}
```

</details>

## Agent CLI

Each `--format agent` query runs offline, prints one line of JSON, and exits with no background server required. The default output budget is 4,096 bytes (`--max-bytes`).

Find callers of `NavEngine::open` in an rsym checkout:

```sh
rsym --format agent calls in NavEngine::open --limit 3 |
  jq -c '{first_caller:.items[0].path,fresh,confidence,truncated,incomplete}'
```

```json
{"first_caller":"rsym_lsp::server::lifecycle::open_verified_engine","fresh":true,"confidence":"exact","truncated":true,"incomplete":[]}
```

Here the target resolved exactly against a fresh index and the caller list was capped by `--limit 3`:

| Field | Meaning |
| --- | --- |
| `fresh` | Whether the index passed freshness checks (`--fresh auto` attempts an offline refresh and may return `fresh: false` on failure; `--fresh check` fails on stale indexes) |
| `confidence` | Target resolution confidence, emitted on commands that resolve call/impl/reference targets or ambiguous lookups |
| `truncated` | A `--limit` or `--max-bytes` output cap was reached |
| `incomplete` | Known reasons results may be missing (an empty array does not guarantee exhaustive coverage) |

<details><summary><strong>Reusing snapshot-bound symbol handles across queries</strong></summary>

Capture a symbol handle (`@<snap8>.<crate_id>.<def_id>`) from `symbols` and reuse it across follow-up queries. Handles expire when the index snapshot changes; run `symbols` again after a refresh.

```sh
id=$(rsym --format agent symbols NavEngine --workspace-only | jq -er '.items[0].id')
rsym --format agent def "$id" --docs
rsym --format agent refs "$id" --kind type --limit 20
rsym --format agent --max-bytes 16384 calls in NavEngine::open --limit 100
```

</details>

The [agent guide](SKILL.md) documents all 8 query families (`symbols`, `def` / `hover` alias, auditable `refs` with `--explain` coverage & `safe_to_assume_unused`, `impls`, `calls`, `outline`, `impact` including `--diff <rev>`, `--changed-files <paths...>`, dual-snapshot semantic diff `--between <BASE> <HEAD>` for deleted-file callers & unchanged-text dispatch rebinding, and `--max-ms` / `--max-candidates` compute budgets, plus generation-honest `batch` for single-world-open stdin JSONL queries), addressing modes, and exit codes.

## Benchmarks & Semantic Evaluation

rsym is evaluated against `rust-analyzer` SCIP indexes, upstream `rust-analyzer` `$0` conformance tests, `cargo check` refactoring verification, and broken-syntax editing probes. A refreshed public baseline is maintained in [`docs/SCORECARD.md`](docs/SCORECARD.md) and the [live scorecard dashboard](https://rsym-dev.github.io/rsym/) (offline copy: [`docs/scorecard/index.html`](docs/scorecard/index.html), [`docs/scorecard/history.json`](docs/scorecard/history.json)).

> **Snapshot note:** Current multi-repository semantic, latency, and memory baselines are tracked in [`docs/SCORECARD.md`](docs/SCORECARD.md) and [https://rsym-dev.github.io/rsym/](https://rsym-dev.github.io/rsym/).

### Find All References in Zed

Single-symbol interactive measurement on `SourceRoot` (`crates/base-db/src/input.rs:93:14`) inside a modified `rust-analyzer` source snapshot (`1d49649b8859`, based on `5964147a2155`). Medians across 5 alternating runs, timed **after indexing completed** (startup and indexing excluded), with background checks, build scripts, and procedural macros disabled on both servers. Both servers returned 35 matching reference locations across 10 files plus 1 declaration location (with differing selection ranges on line 93). See [Methodology](bench/README.md#find-all-references-in-zed) and [Raw measurements (CSV)](bench/results/zed-references.csv).

| Metric (median of 5 runs, single symbol `SourceRoot`) | rsym 0.1.0 | rust-analyzer 1.100.1 |
| --- | ---: | ---: |
| First search (time to visible results) | 61 ms | 2,766 ms |
| Repeat search (time to visible results) | 52 ms | 110 ms |
| Server RSS after repeat search | 12.0 MiB | 2,032.4 MiB |

### Multi-Repository Semantic Evaluation

Evaluation spans three repository sets (plus `--all-features` runs on `tower`, `hyper`, and `tokio` — 14 corpus configurations total, pinned in [`bench/corpora.toml`](bench/corpora.toml)):

- **Development corpus** (5 repos): `rsym`, `ripgrep 14.1.1`, `serde 1.0.228`, `clap 4.5.60`, `tokio 1.54.2`
- **Extended regression corpus** (3 repos): `tower 0.5.3`, `hyper 1.9.0`, `rust-analyzer`
- **Application corpus** (3 repos): `axum 0.7.9`, `tonic 0.12.3`, `sqlx 0.8.3`

| Yardstick | Result | Denominator & Methodology Notes |
| --- | :--- | :--- |
| **RA `$0` Conformance** | **974/977** in-scope (`99.7%`) | `192` out-of-scope and `4` harness-skipped of `1,173` upstream tests (`bench/ra_conformance.py`) |
| **SCIP Go-to-Def (Development corpus)** | **98.2%** exact (`2,455/2,500`) | `3/2,500` wrong targets (`0.12%`), `1.7%` honest-unresolved; max P95 `13.0 ms`, max `6.4 MiB` LSP phys (`7.8 MiB` across Dev SCIP/Completion; `8.16 MiB` under broken-syntax stress) |
| **SCIP Go-to-Def (Extended regression corpus)** | **94.8%** exact (`1,211/1,277`) | **`16/1,277` (`1.25%`) raw wrong targets** (`0/1,277` excluding 16 dual workspace-vs-registry `Cargo.lock` SCIP collisions on `rust-analyzer`); max P95 `14.4 ms`, max `6.6 MiB` LSP phys (`7.0 MiB` on `rust-analyzer` across Extended benchmarks) |
| **SCIP Go-to-Def (Application corpus)** | **98.9%** exact (`1,484/1,500`) | `2/1,500` wrong targets (`0.13%`), `0.9%` honest-unresolved (`axum`, `tonic`, `sqlx`); max P95 `6.6 ms`, max `6.0 MiB` Go-to-Def LSP phys (`7.03 MiB` across all App benchmarks) |
| **SCIP Find-Refs (Development corpus)** | **98.4%** Micro F1 | Precision `97.8%`, **Recall `98.9%`**, Macro F1 `97.8%` across `500` symbols (`9,739` GT refs); `26` symbols flagged `incomplete`, **`0/500` silent misses** on Dev (`10/1,386` silent misses across all 14 corpus configs: `0/500` Dev, `4/286` extended, `2/300` application, `4/300` `--all-features`) |
| **Masked Completion (0-Prefix)** | **96.0%** R@All (Dev) | `2,000` sites: R@5 `90.3%`, R@1 `62.7%`, MRR `0.744`, max P95 `16.6 ms`; Extended regression corpus `79.5%` default (`93.5%` on `rust-analyzer`); Application corpus `94.2%` (`96.2%` across `--all-features`) |
| **Compile-Verified Rename** | **57/72** applied, **57/57** compiled | `15` fail-closed refusals (`0` broken builds) + **`21/21` adversarial refusals** across `ripgrep`, `rsym`, `axum` |
| **Structural Code Actions** | **97/98** (`99.0%`) offered, **97/97** (`100.0%`) compiled | Closed-loop `cargo check` (`0` broken builds) across `fill_struct_fields`, `fill_match_arms`, `implement_missing_members`, `auto_import` |
| **Broken Syntax & Live `DirtyOverlay`** | **640/650** (`98.5%`) recovery | `100.0%` retention vs clean (`640/640`) across 8 mid-typing scenarios (`rsym`, `ripgrep`); `0` crashes, `0` disk mutations, max P95 `9.7 ms` |
| **Agent CLI vs Fair `rg` (30 tasks)** | **94.7%** vs `41.2%` Micro F1 | **`68.6%` fewer estimated tokens (`ceil(bytes / 4)`: `4,743` vs `15,123`)**, `3.15x` SNR, P95 `62.7 ms`, `30/30` JSON contract |

*Multi-step agent evaluation:* In a 12-task deterministic multi-step protocol replay (`bench/agent_e2e_ab.py --mode protocol-replay`), `rsym` CLI (`impact`/`batch`) scored `96.3%` Combined Micro F1 vs `27.5%` for scoped `rg` + bounded reads, using `96.3%` fewer estimated tokens (`11,614` vs `316,497`) and `13` vs `821` tool calls; full per-workflow tables are in [`docs/SCORECARD.md`](docs/SCORECARD.md).

**Pull-request regression checks:** On PRs touching Rust crates or benchmark harnesses, [`.github/workflows/pr-bench.yml`](.github/workflows/pr-bench.yml) runs three parallel jobs on `ubuntu-latest`: (1) an alternating A/B performance, memory, and semantic guard (`bench/regression_guard.py`) on `rsym` and `ripgrep 14.1.1`, (2) a 50-probe, 16-capability parity suite against `rust-analyzer` on `ripgrep 14.1.1` (`bench/ripgrep_ra_parity.py`), and (3) the `rust-analyzer` `$0` conformance ratchet (`bench/ra_conformance.py --from-catalog --ratchet`).

<details><summary><strong>LSP comparison & indexing snapshots (macOS arm64 public baseline)</strong></summary>

These unloaded `macOS arm64` snapshots were captured on `2026-12-29` against the `rsym` workspace (`254,118` workspace Rust LOC; `1,460,505` indexed LOC across `132` crates including dependencies & sysroot) and a `308`-crate `rust-analyzer` tree (`2,753,018` indexed LOC). Raw JSON: [`bench/results/parity_macos_arm64.json`](bench/results/parity_macos_arm64.json) · [`bench/results/baseline_macos_arm64.json`](bench/results/baseline_macos_arm64.json).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/bench-compare-dark.svg" />
  <img src="docs/assets/bench-compare-light.svg" alt="rsym and rust-analyzer 1.100.1 active memory and query latency comparison on the rsym workspace (macOS arm64)" width="100%" />
</picture>

**Configuration note:** In the 2-way LSP timing table below, `rsym-lsp` opened a prebuilt index with Cargo diagnostics (`--no-diagnostics`) and procedural macros disabled, whereas `rust-analyzer 1.100.1` ran with build scripts and procedural macros enabled. Both servers ran 19 probes comprising 21 timed requests after initialization; startup waited for rsym’s `$/progress` end event or for `rust-analyzer` to remain idle for 800 ms with check-on-save disabled.

### Language server comparison (`macOS arm64`, differing feature configs)

| Server | OS | Ready (ms) | P50 (ms) | P95 (ms) | RSS (MiB) | Phys (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| rsym-lsp (pre-indexed, checks & proc-macros off) | macOS arm64 | 12.5 | 1.323 | 19.335 | 25.55 | 5.08 |
| rust-analyzer 1.100.1 (build scripts & proc-macros on) | macOS arm64 | 13,326.5 | 6.275 | 436.973 | 1,030.48 | 800.60 |

16 of 19 probes matched exactly under the harness’s comparison rules, and 3 matched partially (`22/25` and `18/20` exact inlay type hints in two sampled ranges, and `100` capped incoming calls vs `121` in `rust-analyzer` with exact outgoing calls), plus `1/1` diagnostics test matched.

### rsym indexing and memory (`macOS arm64`)

| Source tree | OS | Crates | Lines | Cold / warm (ms) | Peak RSS (MiB) | Disk (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| rsym | macOS arm64 | 132 | 1,460,505 | 2,036 / 2 | 131.25 | 18.5 |
| rust-analyzer | macOS arm64 | 308 | 2,753,018 | 3,124 / 6 | 173.20 | 34.3 |

| Source tree | OS | Checks | P50 / P95 (ms) | Active RSS / Phys (MiB) | Idle RSS / Phys (MiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| rsym | macOS arm64 | 21/21 | 2.521 / 19.599 | 27.86 / 5.25 | — |
| rust-analyzer | macOS arm64 | 36/36 | 6.020 / 47.338 | 39.97 / 6.58 | 27.81 / 3.73 |

### One-shot CLI queries (`macOS arm64`, wall time in ms)

| Source tree | OS | `symbols` | `def --docs` | `refs` | `impls` | `outline --pub-only` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| rsym | macOS arm64 | 6.07 | 5.14 | 9.56 | 9.66 | 7.76 |
| rust-analyzer | macOS arm64 | 7.79 | 8.01 | 12.51 | 30.74 | 10.02 |

[Full scorecard](docs/SCORECARD.md) · [Reproduce the runs](bench/README.md)

</details>

## Architecture

rsym indexes signatures up front and parses function bodies on demand. Symbol lookups read the [index](docs/architecture.md) directly. When a query needs the trait solver, rsym allocates a temporary arena and frees it when the query ends.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg" />
  <img src="docs/assets/architecture-light.svg" alt="One .ridx shard per crate feeds direct symbol lookups or a temporary trait solver. The editor and CLI share both query paths." width="100%" />
</picture>

- **Each workspace** keeps its own version-isolated index and shards in `.rsym/f1-s1/` (`.rsym/f<FORMAT_VERSION>-s<SEMANTIC_VERSION>/`, allowing clean upgrades, rollbacks, and concurrent CLI/LSP versions — see [Upgrading & Cache Lifecycle](docs/upgrading.md)). Worktrees share a per-user content-addressed cache of dependencies and standard library crates in `$XDG_CACHE_HOME/rsym/shards/` (falling back to `~/.cache/rsym/shards/`, or `%LOCALAPPDATA%\rsym\shards` on Windows).
- **Reference searches** use an inverted index to narrow the search to candidate functions. rsym verifies candidate bodies on demand and can load full files for additional context.
- **Unsaved edits** overlay the index. On a body-only save, rsym rebuilds the affected crate, reuses symbol and implementation tables, and atomically replaces `.rsym/f1-s1/world.ridx`.
- **Diagnose & maintain caches** with `rsym doctor [--json]`, `rsym bugreport --redact`, `rsym --version --verbose`, `rsym index status`, `rsym cache info`, and `rsym cache gc [--dry-run] [--global]` (with configurable `[cache] ws_cache_warn_mb` over-budget warnings in `.rsym.toml`).

## Workspace trust

Initial `rsym index` invokes `cargo metadata` (trying `--offline` first, with online fallback unless `CARGO_NET_OFFLINE=true` is set) and `rustc --print cfg` to discover the crate graph and active `#[cfg]` flags. Cargo build scripts (`build.rs`, invoked by `cargo check` / `cargo clippy`) and compiled procedural macro dylibs remain disabled by default and require [explicit trust](SECURITY.md).

| Capability | Default | Opt in |
| --- | --- | --- |
| Navigation, real-time syntax diagnostics, skeleton runnable CodeLens, `macro_rules!`, existing `OUT_DIR` sources | Enabled | None needed |
| Background Cargo diagnostics in `target/rsym-check` | Off | `rsym lsp --diagnostics` or `RSYM_DIAGNOSTICS=clippy` |
| Already compiled procedural macros | Off | `rsym index --proc-macros` or `rsym lsp --proc-macros` |

`rsym lsp --trust-workspace` enables both opt-in features. The LSP flags `--no-diagnostics` and `--no-proc-macros` override environment variables and editor settings. Agent CLI queries (`--format agent --fresh=auto`) run strictly offline and always leave both off.

## License

[Apache-2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT), at your option. [Third-party licenses](THIRD_PARTY_LICENSES.md) · [Contributing](CONTRIBUTING.md) · [Code of Conduct](CODE_OF_CONDUCT.md)
