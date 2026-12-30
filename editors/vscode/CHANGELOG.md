# Changelog

All notable changes to the **rsym** Visual Studio Code extension are documented here.

## [0.1.0] - Unreleased

### Added
- First-class `rsym` VS Code extension (`rsym-dev.rsym`) bundled with `esbuild` and supporting Platform-Specific `.vsix` packages (bundled `rsym` binary with `rsym.server.path` and `PATH` fallback).
- Rust-analyzer-compatible `rsym.linkedProjects` setting for multi-workspace monorepos with lazy on-demand project loading.
- Interactive status bar badge and Cargo feature picker (`rsym.selectFeatures`).
- Untrusted-by-default Workspace Trust enforcement (`rsym.enableWorkspaceTrust`), passing hard `--no-diagnostics --no-proc-macros` CLI guards on untrusted workspaces.
- Portable CodeLens runnable execution (`rsym.runSingle`) via VS Code `ProcessExecution` tasks.
- One-time non-intrusive coexistence notice when `rust-lang.rust-analyzer` is also installed.
