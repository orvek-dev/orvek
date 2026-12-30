# Editor & AI Agent Setup Guide (`rsym lsp` / `rsym-lsp`)

## 1. Install `rsym` and `rsym-lsp`

Install from source (requires Rust 1.96 or newer):

```bash
cargo install --git https://github.com/rsym-dev/rsym rsym --locked
rustup component add rust-src
```

From a local checkout, you can also run `cargo install --path crates/rsym --locked`. This installs both `~/.cargo/bin/rsym` and the zero-argument drop-in LSP binary `~/.cargo/bin/rsym-lsp`.

> **Prebuilt installers & `cargo-binstall`:** [`scripts/install.sh`](../scripts/install.sh) (Linux `x86_64` glibc + static `musl` auto-detection/fallback, Linux `aarch64`, and macOS `arm64` into `~/.local/bin`), [`scripts/install.ps1`](../scripts/install.ps1) (Windows `x86_64` into `%LOCALAPPDATA%\rsym\bin`, overridable with `RSYM_INSTALL_DIR`), and `cargo binstall rsym` (`[package.metadata.binstall]` dual-binary discovery) download release archives from GitHub Releases once `v0.1.0+` is published.

### Workspace Trust Defaults

By default, `rsym lsp` and `rsym-lsp` run in **untrusted-safe mode**:
- Initial indexing (`rsym index` or background indexing in `rsym lsp`) invokes `cargo metadata` (trying `--offline` first, with online fallback unless `CARGO_NET_OFFLINE=true` is set) and `rustc --print cfg` to discover the crate graph and active `#[cfg]` flags.
- Pure-Rust navigation, real-time syntax diagnostics, skeleton-based runnable CodeLens, declarative `macro_rules!`, and existing `include!(OUT_DIR)` sources work without enabling workspace trust.
- Background `cargo check` / `cargo clippy` diagnostics (which execute `build.rs` build scripts) and compiled proc-macro dylib expansion (`target/**/lib*.so|.dylib|*.dll`) are **disabled by default**.

See [Enabling diagnostics and proc-macros on trusted workspaces](#enabling-diagnostics-and-proc-macros-on-trusted-workspaces) below once you are working in a repository you trust.

> Explicit CLI `--no-diagnostics` and `--no-proc-macros` are hard overrides that cannot be re-enabled by environment variables or `initializationOptions`.

### Supported LSP 3.17 Capabilities

All LSP positions use standard **0-based line, 0-based UTF-16 code unit column** (`positionEncoding: "utf-16"`). (Note: the standalone `rsym` CLI uses **1-based line, 1-based UTF-8 byte column**.)

- `textDocument/definition` — cross-crate, locals, `impl Trait` item -> `trait` declaration jump, crate-root `extern crate`, `macro_rules!`, and opt-in proc-macro items
- `textDocument/declaration` — jumps from `impl Trait` items and trait-impl method calls straight to `trait` declarations across super-traits
- `textDocument/typeDefinition` — ephemeral Tier 2 `ra-ap-rustc_next_trait_solver` inference
- `textDocument/implementation` — trait & inherent impls with `where`-clause and blanket impl filtering
- `textDocument/references` — workspace references via function-level inverted pruning, arity pre-filtering, Tier 2 receiver verification, and lexical shadowing
- `textDocument/documentHighlight` — read/write local-variable and in-file symbol highlights
- `textDocument/hover` — exact signature, module path, zero-copy `pread` doc comments, and Tier 2 instantiated generic/closure local types
- `textDocument/completion` + `completionItem/resolve` — dot member, associated item, path, record field, postfix templates (`.if`, `.while`, `.match`, `.let`, `.letm`, `.ref`, `.refm`, `.not`, `.dbg`, `.some`, `.ok`, `.err`, `.box`), record enum variant snippets, and scope completion with visibility/trait-bound filtering, lazy doc/signature resolution, and lazy auto-import (`additionalTextEdits`)
- `textDocument/codeAction` + `codeAction/resolve` — verified same-file `MachineApplicable` quick fixes from `cargo check` / `cargo clippy` (when diagnostics are enabled) plus structural actions (auto-import unresolved symbols, fill missing struct fields, implement missing/default trait members, and fill missing match arms) with versioned `documentChanges`
- `workspace.workspaceFolders` (`supported: true`, `changeNotifications: true`) & RA-compatible `linkedProjects` — multi-root workspace isolation (per-root `.rsym/` index, effective Cargo config, overlay, diagnostics, watcher, and CodeLens `workspaceRoot`), RA-style shallow 1-level auto-discovery with Cargo workspace member coalescing, lazy on-demand workspace activation (dormant projects incur zero indexing/mmap until opened), bounded indexing concurrency (`RSYM_MAX_CONCURRENT_INDEXERS`), originating-context routing for shared path dependencies / registry / sysroot files, and dynamic `workspace/didChangeWorkspaceFolders` + `linkedProjects` updates
- `textDocument/codeLens` + `codeLens/resolve` — skeleton-based runnable lenses (`fn main`, `#[test]`, `#[tokio::test]`, `#[rstest]`, `#[bench]`, `#[cfg(test)] mod`), negotiating `rsym.runSingle` (preserving `rust-analyzer.runSingle` fallback for legacy drop-in clients) and passing active `--features` / `--target` and owning `workspaceRoot`
- `textDocument/signatureHelp` — function, method, associated function, and closure parameter hints
- `textDocument/inlayHint` + `inlayHint/resolve` — viewport-scoped read-only type, multi-line chaining, and optional parameter-name hints with clickable type/parameter locations (opt out via `initializationOptions.inlayHints = false` or `RSYM_INLAY_HINTS=off`)
- `textDocument/documentSymbol` — live outline (works on unsaved buffers, active-cfg or all-cfg mode)
- `workspace/symbol` — zero-copy FST workspace symbol search
- `textDocument/prepareRename` + `textDocument/rename` — binding-preserving local variable rename within a function plus fail-closed cross-file workspace symbol rename (refuses external/sysroot/macro-generated items, incomplete reference sets, and owning-scope collisions; rewrites field shorthands safely)
- `textDocument/foldingRange` + `textDocument/selectionRange` — ephemeral syntax folding (blocks, imports, comments, `where` clauses, multi-line strings, contiguous attributes, `// region`, method chains, `lineFoldingOnly`) and smart multi-cursor selection expansion
- `textDocument/prepareCallHierarchy` + `incomingCalls` + `outgoingCalls` (including verified callable tuple constructors)
- `textDocument/publishDiagnostics` — debounced real-time pure-parser syntax diagnostics for open buffers (works in untrusted mode) seamlessly merged with opt-in lock-isolated `cargo check` / `cargo clippy` into `target/rsym-check` with exact UTF-16 spans and version+fingerprint-bound quick fixes
- `experimental/*` extensions — `hoverRange`, `matchingBrace`, `parentModule`, `childModules`, `openCargoToml`, `externalDocs`, and `runnables`
- `rsym doctor [--json]` and `rsym bugreport --redact` — diagnose toolchain / `rust-src`, workspace config, index health, missing `OUT_DIR` generated sources, cache budget (`ws_cache_warn_mb`), and editor/LSP binary resolution

---

## 2. Neovim (0.11+ Native `vim.lsp.config`)

Add to `~/.config/nvim/init.lua`:

```lua
vim.lsp.config("rsym", {
  cmd = { "rsym", "lsp" },
  filetypes = { "rust" },
  root_markers = { "Cargo.toml", ".git" },
})
vim.lsp.enable("rsym")
```

Or with legacy `nvim-lspconfig`:

```lua
local lspconfig = require("lspconfig")
local configs = require("lspconfig.configs")
if not configs.rsym then
  configs.rsym = {
    default_config = {
      cmd = { "rsym", "lsp" },
      filetypes = { "rust" },
      root_dir = lspconfig.util.root_pattern("Cargo.toml", ".git"),
      settings = {},
    },
  }
end
lspconfig.rsym.setup({})
```

---

## 3. Zed

### Option A — First-class `rsym` Zed extension (`editors/zed/`)

The in-tree Zed extension (`editors/zed/`, extension `id = "rsym"`) registers `rsym` as a dedicated Rust language server without hijacking `rust-analyzer`. Configure `~/.config/zed/settings.json`:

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
      },
      "initialization_options": {
        "linkedProjects": [],
        "trustWorkspace": false,
        "diagnostics": "off",
        "syntaxDiagnostics": true,
        "procMacros": false,
        "inlayHints": { "enabled": true, "parameterNames": false },
        "outline": { "mode": "active" },
        "idleGc": true,
        "cargo": {
          "features": [],
          "allFeatures": false,
          "noDefaultFeatures": false
        }
      }
    }
  }
}
```

### Option B — Legacy drop-in via Zed's `rust-analyzer` slot

Without the `rsym` extension installed, point Zed's `rust-analyzer` slot at `rsym lsp` (`"lsp": { "rust-analyzer": { "binary": { "path": "/absolute/path/to/rsym", "arguments": ["lsp"] } } }`).

> Tip: Replace `"/absolute/path/to/rsym"` with the output of `command -v rsym` (for example `~/.cargo/bin/rsym` from `cargo install`, or `~/.local/bin/rsym` from `scripts/install.sh`).

---

## 4. Helix

Add to `~/.config/helix/languages.toml`:

```toml
[language-server.rsym]
command = "rsym"
args = ["lsp"]

[[language]]
name = "rust"
language-servers = ["rsym"]
```

---

## 5. VS Code

### Option A — First-class `rsym` VS Code extension (`editors/vscode/`)

The in-tree VS Code extension (`editors/vscode/`, `rsym-dev.rsym`) provides a status bar indicator, Cargo feature selector, opt-in workspace trust / diagnostics prompt, and portable runnable execution without hijacking `rust-analyzer`:

- **Commands**: `rsym.runSingle`, `rsym.reloadWorkspace`, `rsym.retryIndex`, `rsym.enableFeature`, `rsym.selectFeatures`, `rsym.enableWorkspaceTrust`, `rsym.restartServer`
- **Settings (`rsym.*`)**: `rsym.server.path`, `rsym.server.extraArgs`, `rsym.server.extraEnv`, `rsym.linkedProjects`, `rsym.trustWorkspace` (`false`), `rsym.diagnostics` (`"off"|"check"|"clippy"`, default `"off"`), `rsym.syntaxDiagnostics` (`true`), `rsym.procMacros` (`false`), `rsym.inlayHints.enabled`, `rsym.inlayHints.parameterNames`, `rsym.outline.mode` (`"active"|"all"`), `rsym.cargo.{target,features,allFeatures,noDefaultFeatures}`, `rsym.idleGc` (`true`).

### Option B — Drop-in via `rust-analyzer` binary override

With `rust-lang.rust-analyzer` installed, point `rust-analyzer.server.path` at the zero-argument `rsym-lsp` binary in `settings.json`:

```json
{
  "rust-analyzer.server.path": "rsym-lsp"
}
```

### Option C — Generic LSP client extension

Point the `rust` language ID to command `rsym` with arguments `["lsp"]`.

---

## Enabling diagnostics and proc-macros on trusted workspaces

All default configurations above keep `cargo check` / `cargo clippy` (which run `build.rs`) and compiled procedural macro dylib loading disabled. For workspaces you trust, opt in using any of the following methods:

### Via CLI flags

Pass `--trust-workspace` to enable both background diagnostics and compiled proc-macros, or enable them individually (`--diagnostics`, `--proc-macros`):

```json
{
  "command": "rsym",
  "args": ["lsp", "--trust-workspace"]
}
```

### Via environment variables

Set `RSYM_TRUST_WORKSPACE=1` (and optionally `RSYM_DIAGNOSTICS=clippy` to run `cargo clippy` instead of `cargo check`). For example, in VS Code workspace `settings.json`:

```json
{
  "rust-analyzer.server.path": "rsym-lsp",
  "rust-analyzer.server.extraEnv": {
    "RSYM_TRUST_WORKSPACE": "1",
    "RSYM_DIAGNOSTICS": "clippy"
  }
}
```

To enable only one feature via environment variables, use `RSYM_DIAGNOSTICS=check` (or `clippy`) or `RSYM_PROC_MACROS=1` without `RSYM_TRUST_WORKSPACE=1`.

### Via LSP `initializationOptions`

Pass `{ "trustWorkspace": true }` (or individual `"diagnostics": "check"|"clippy"`, `"procMacros": true`) in your editor's per-workspace `initializationOptions`. Note that CLI `--no-diagnostics` and `--no-proc-macros` are hard overrides that take precedence over environment variables and `initializationOptions`.

---

## 6. AI Coding Agents (Claude Code & OpenCode)

For shell-capable AI agents, prefer the stateless CLI (`rsym --format agent ...`, see [`SKILL.md`](../SKILL.md)): it uses zero resident daemon memory, enforces offline-only pure parsing (never runs `build.rs` or proc-macros), and returns compact single-line JSON with explicit honesty metadata (`fresh`, `truncated`, `incomplete`).

Agents that also support native LSP tools can attach `rsym lsp --no-diagnostics --no-proc-macros` (leaving compilation checks to explicit `cargo check` calls):

### Claude Code (`ENABLE_LSP_TOOL=1` + plugin `.lsp.json`)

```json
{
  "rust": {
    "command": "rsym",
    "args": ["lsp", "--no-diagnostics", "--no-proc-macros"],
    "extensionToLanguage": {
      ".rs": "rust"
    },
    "initializationOptions": {
      "inlayHints": false
    }
  }
}
```

### OpenCode (`opencode.json`)

```json
{
  "$schema": "https://opencode.ai/config.json",
  "lsp": {
    "rust": {
      "command": ["rsym", "lsp", "--no-diagnostics", "--no-proc-macros"],
      "extensions": [".rs"],
      "initialization": {
        "inlayHints": false
      }
    }
  }
}
```

---

## Initialization Options (`initializationOptions`)

Editors can pass `initializationOptions` in the LSP `initialize` request (subject to CLI `--no-diagnostics` / `--no-proc-macros` hard overrides):

```json
{
  "linkedProjects": ["./src/agent/Cargo.toml", "./src/libs/Cargo.toml"],
  "trustWorkspace": true,
  "diagnostics": "clippy",
  "syntaxDiagnostics": true,
  "procMacros": true,
  "idleGc": true,
  "check": { "command": "clippy" },
  "inlayHints": { "enabled": true, "parameterNames": true },
  "outline": { "mode": "active" },
  "cargo": {
    "target": "x86_64-unknown-linux-gnu",
    "features": ["my-feature"],
    "allFeatures": false,
    "noDefaultFeatures": false
  }
}
```

- `linkedProjects`: RA-compatible list of manifest file paths (`Cargo.toml`, `rust-project.json`, or `.rust-project.json`; relative paths resolve from the first workspace folder). Non-empty `linkedProjects` replaces automatic project discovery; an empty list `[]` restores automatic upward + 1-level shallow discovery (also accepts `rust-analyzer.linkedProjects` / `rsym.linkedProjects` via `didChangeConfiguration`). Multi-workspace projects load lazily on demand and isolate indexes under each workspace's `.rsym/`.
- `trustWorkspace`: `true` enables both `diagnostics` and `procMacros` (unless hard-disabled by CLI flags).
- `diagnostics`: `false` / `"off"` disables diagnostics; `true` / `"check"` / `"clippy"` enables and selects the command.
- `syntaxDiagnostics`: `true` (default) / `false` controls real-time pure-parser syntax diagnostics for open buffers.
- `procMacros`: `true` / `{ "enable": true }` enables loading already-compiled proc-macro dylibs from `target/`.
- `idleGc`: `true` (default) / `false` controls safe idle workspace-local orphan shard/lock cleanup inside the active version directory.
- `check.command` (or `checkOnSave.command`): `"check"` (default) or `"clippy"`.
- `inlayHints`: `false` or `{ "enabled": false }` disables `textDocument/inlayHint` (also stops advertising `inlayHintProvider`); `{ "parameterNames": true }` enables optional parameter-name hints.
- `outline.mode` (or `outlineMode`): `"active"` (default, hides inactive `#[cfg]` items) or `"all"`.
- `cargo` (`target`, `features`, `allFeatures`, `noDefaultFeatures`; also accepted as top-level keys): single-active-config indexing options (CLI flags `--target`, `--features`, `--all-features`, `--no-default-features` take precedence).

---

## Environment Variables

- `RSYM_TRUST_WORKSPACE=1` — opt into both `diagnostics` and `proc-macros` for trusted workspaces.
- `RSYM_DIAGNOSTICS=off|check|clippy` — explicitly disable (`off`/`0`/`false`) or enable (`check`/`clippy`) lock-isolated diagnostics.
- `RSYM_PROC_MACROS=0|1` — explicitly disable or enable compiled proc-macro dylib loading.
- `RSYM_CHECK_CMD=check|clippy` — choose `cargo check` (default) or `cargo clippy` when diagnostics are enabled.
- `RSYM_CHECK_ARGS="--all-features"` — pass extra flags to the lock-isolated `cargo check` / `cargo clippy` runner.
- `RSYM_INLAY_HINTS=off` — disable viewport-scoped `textDocument/inlayHint` globally.
- `RSYM_PM_CACHE_DIR=/path/to/cache` — override the content-addressed proc-macro expansion disk cache (default `~/.cache/rsym/pm-cache`, or `%LOCALAPPDATA%\rsym\pm-cache` on Windows).
- `RSYM_PROC_MACRO_SRV=/path/to/rust-analyzer-proc-macro-srv` — override automatic toolchain sysroot `rust-analyzer-proc-macro-srv` discovery.
- `RSYM_MAX_CONCURRENT_INDEXERS=2` — maximum concurrent background workspace indexers in multi-workspace LSP sessions (default `2`, clamped to `1..=8`).
- `CARGO_NET_OFFLINE=true` — prevent `rsym index` / `rsym lsp` from falling back to networked `cargo metadata` when offline metadata resolution fails.
