# rsym for Visual Studio Code

Thin, zero-bloat VS Code extension connecting VS Code to **`rsym lsp`** with first-class multi-root workspace support, Cargo feature selection, opt-in diagnostics/trust controls, and portable runnable CodeLens (`rsym.runSingle`).

## Installation

- **VS Code Marketplace / Open VSX**: install `rsym-dev.rsym` (Platform-Specific `.vsix` bundles the `rsym` binary for `darwin-arm64`, `linux-x64`, `linux-arm64`, `alpine-x64`, and `win32-x64` — zero manual install required).
- **Universal `.vsix` / Custom Binary**: falls back to `rsym.server.path` or `rsym` / `rsym-lsp` on `PATH` (install from source via `cargo install --git https://github.com/rsym-dev/rsym rsym --locked`).
- Run `rustup component add rust-src` for standard library (`std`/`core`/`alloc`) navigation.

## Features

- **Status Bar Indicator**: displays active Cargo feature mode (`default`, `auto`, `all-features`, or explicit features) and trust/diagnostics mode (`safe`, `check`, `clippy`). Click it for quick actions.
- **Interactive Feature Selector (`rsym.selectFeatures`)**: switch between default features, `--features auto`, `--all-features`, or individual features discovered from `Cargo.toml` without restarting the server.
- **Untrusted-by-Default Security (`rsym.enableWorkspaceTrust`)**: pure-Rust navigation, real-time syntax diagnostics, outline, and folding work in untrusted workspaces. Background `cargo check` / `cargo clippy` diagnostics and compiled proc-macro dylib loading require VS Code Workspace Trust **and** explicit opt-in.
- **Portable Runnables (`rsym.runSingle`)**: runs `fn main`, `#[test]`, `#[tokio::test]`, `#[rstest]`, `#[bench]`, and `#[cfg(test)] mod` directly via VS Code `ProcessExecution` tasks with each workspace folder's owning `workspaceRoot` and active Cargo features/target.
- **Multi-Workspace & RA `linkedProjects`**: supports multiple independent Cargo workspaces in one window via `workspaceFolders` or `rsym.linkedProjects` with lazy on-demand indexing and dynamic folder/config updates.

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
| `rsym.server.path` | `""` | Custom path to `rsym` or `rsym-lsp` (overrides bundled VSIX binary and `PATH`) |
| `rsym.linkedProjects` | `[]` | RA-compatible manifest paths (`Cargo.toml` / `rust-project.json` / `.rust-project.json`) for multi-workspace monorepos |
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
npm ci
npm run typecheck
npm run package-bundle
# Optional: package .vsix (bundle bin/rsym for platform-specific VSIX)
npx @vscode/vsce package
```
