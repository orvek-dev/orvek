# rsym for Zed

First-class Zed extension registering **`rsym`** (`rsym lsp`) as a standalone Rust language server — without hijacking or replacing Zed's built-in `rust-analyzer` slot.

## Features

- Ultra-low-memory Rust navigation (`definition`, `declaration`, `typeDefinition`, `implementation`, `references`, `hover`, `completion`, `inlayHint`, `codeAction`, `codeLens`, `documentSymbol`, `workspace/symbol`, `callHierarchy`, `rename`, `foldingRange`, `selectionRange`).
- Multi-workspace support (`linkedProjects`, `workspaceFolders`, shallow 1-level auto-discovery, lazy on-demand indexing, and dynamic add/remove).
- **Untrusted-by-default security model**: pure-Rust navigation, real-time syntax diagnostics, and skeleton runnables work out of the box without running `build.rs` or loading proc-macro dylibs.
- Automatic binary resolution:
  1. Explicit `lsp.rsym.binary.path` in Zed settings
  2. `rsym` or `rsym-lsp` on `PATH`
  3. Automatic download from GitHub Releases (`rsym-dev/rsym`)

## Installation

### From Zed Extensions (once published)

Open **Zed → Extensions**, search for **`rsym`**, and click **Install**.

### Local Dev Extension

1. Install `rsym` (optional if using release auto-download):
   ```bash
   cargo install --path crates/rsym --locked
   rustup component add rust-src
   ```
2. In Zed, run **Extensions → Install Dev Extension** and select this `editors/zed` directory.

## Configuration

Enable `rsym` for Rust files in `~/.config/zed/settings.json` (use `"!rust-analyzer"` to avoid running both servers simultaneously):

```json
{
  "languages": {
    "Rust": {
      "language_servers": ["rsym", "!rust-analyzer"]
    }
  }
}
```

### Opt-in Diagnostics, Proc-Macros, & Cargo Features

By default, `rsym` keeps `cargo check`/`clippy` diagnostics and compiled proc-macro loading **off**. For workspaces you trust, enable them in `.zed/settings.json` (or global `settings.json`):

```json
{
  "lsp": {
    "rsym": {
      "initialization_options": {
        "linkedProjects": [],
        "trustWorkspace": true,
        "diagnostics": "clippy",
        "syntaxDiagnostics": true,
        "procMacros": true,
        "inlayHints": {
          "enabled": true,
          "parameterNames": false
        },
        "outline": {
          "mode": "active"
        },
        "cargo": {
          "features": ["auto"],
          "allFeatures": false,
          "noDefaultFeatures": false
        },
        "idleGc": true
      }
    }
  }
}
```

### Multi-Workspace Monorepos (`linkedProjects`)

Pass `rust-analyzer`-compatible `linkedProjects` in `.zed/settings.json` for repositories containing multiple independent Cargo workspaces (untouched projects stay dormant with zero indexing until opened):

```json
{
  "lsp": {
    "rsym": {
      "initialization_options": {
        "linkedProjects": [
          "./src/agent/Cargo.toml",
          "./src/libs/Cargo.toml",
          "./src/tools/ctl/Cargo.toml"
        ]
      }
    }
  }
}
```

### Custom Binary Override

```json
{
  "lsp": {
    "rsym": {
      "binary": {
        "path": "/absolute/path/to/rsym",
        "arguments": ["lsp"],
        "env": {
          "RSYM_CHECK_CMD": "clippy"
        }
      }
    }
  }
}
```
