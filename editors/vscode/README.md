# rsym for Visual Studio Code

Thin, zero-bloat VS Code extension connecting VS Code to **`rsym lsp`** with first-class multi-root workspace support, Cargo feature selection, opt-in diagnostics/trust controls, and portable runnable CodeLens (`rsym.runSingle`).

## Prerequisites

Install `rsym` (and `rust-src` for stdlib navigation):

```bash
cargo install --git https://github.com/rsym-dev/rsym rsym --locked
rustup component add rust-src
```

Or install prebuilt release binaries via `scripts/install.sh` / `scripts/install.ps1`.

## Features

- **Status Bar Indicator**: displays active Cargo feature mode (`default`, `auto`, `all-features`, or explicit features) and trust/diagnostics mode (`safe`, `check`, `clippy`). Click it for quick actions.
- **Interactive Feature Selector (`rsym.selectFeatures`)**: switch between default features, `--features auto`, `--all-features`, or individual features discovered from `Cargo.toml` without restarting the server.
- **Untrusted-by-Default Security (`rsym.enableWorkspaceTrust`)**: pure-Rust navigation, real-time syntax diagnostics, outline, and folding work in untrusted workspaces. Background `cargo check` / `cargo clippy` diagnostics and compiled proc-macro dylib loading require VS Code Workspace Trust **and** explicit opt-in.
- **Portable Runnables (`rsym.runSingle`)**: runs `fn main`, `#[test]`, `#[tokio::test]`, `#[rstest]`, `#[bench]`, and `#[cfg(test)] mod` directly via VS Code `ProcessExecution` tasks with each workspace folder's owning `workspaceRoot` and active Cargo features/target.
- **Multi-root Workspaces**: supports multiple Cargo workspaces in one VS Code window, including dynamic folder add/remove via `workspace/didChangeWorkspaceFolders`.

## Commands

| Command | Description |
| --- | --- |
| `rsym.runSingle` | Execute a CodeLens / runnable Cargo target in its owning workspace root |
| `rsym.selectFeatures` | Choose active Cargo features (`default`, `auto`, `all`, or custom) |
| `rsym.enableWorkspaceTrust` | Opt into `cargo check` / `cargo clippy` diagnostics or proc-macros |
| `rsym.reloadWorkspace` | Force workspace index reload |
| `rsym.retryIndex` | Retry a failed or degraded workspace index |
| `rsym.restartServer` | Restart the `rsym` language server process |

## Key Settings

| Setting | Default | Description |
| --- | --- | --- |
| `rsym.server.path` | `""` | Custom path to `rsym` or `rsym-lsp` (defaults to `PATH` lookup) |
| `rsym.trustWorkspace` | `false` | Opt into both Cargo diagnostics and proc-macro loading (trusted workspaces only) |
| `rsym.diagnostics` | `"off"` | Background Cargo diagnostics: `"off"`, `"check"`, or `"clippy"` |
| `rsym.syntaxDiagnostics` | `true` | Real-time pure-parser syntax diagnostics for open buffers |
| `rsym.procMacros` | `false` | Load compiled proc-macro dylibs from `target/` |
| `rsym.inlayHints.enabled` | `true` | Enable viewport-scoped type and chaining inlay hints |
| `rsym.inlayHints.parameterNames` | `false` | Show call-site parameter name hints |
| `rsym.outline.mode` | `"active"` | Hide `#[cfg]`-inactive items (`"active"`) or show all (`"all"`) |
| `rsym.cargo.target` | `""` | Explicit target triple (e.g. `x86_64-unknown-linux-gnu`) |
| `rsym.cargo.features` | `[]` | Explicit Cargo features (or `["auto"]`) |
| `rsym.cargo.allFeatures` | `false` | Enable `--all-features` |
| `rsym.cargo.noDefaultFeatures` | `false` | Pass `--no-default-features` |
| `rsym.idleGc` | `true` | Run safe workspace-local orphan shard/lock cleanup while idle |

## Building & Packaging Locally

```bash
cd editors/vscode
npm install
npm run compile
# Optional: package .vsix
npx @vscode/vsce package
```
