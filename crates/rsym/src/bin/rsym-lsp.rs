//! Zero-argument drop-in `rsym-lsp` trampoline for `cargo install` / local builds.
//!
//! `rsym` is a single multi-call binary that dispatches into LSP mode whenever `argv[0]`
//! has the stem `rsym-lsp` (e.g. via symlink from `install.sh` or hardlink from `install.ps1`).
//! This tiny `std`-only binary exists so `cargo install --path crates/rsym` and local
//! `target/release/rsym-lsp` continue to work out of the box without duplicating the ~9.5 MiB
//! engine payload: on Unix it `exec`s the sibling `rsym` binary in-place (zero extra process
//! or memory overhead); on Windows it forwards transparently to sibling `rsym.exe lsp`.

use std::ffi::OsString;
use std::path::PathBuf;
use std::process::{Command, ExitCode};

fn resolve_sibling_rsym() -> PathBuf {
    let exe_name = format!("rsym{}", std::env::consts::EXE_SUFFIX);
    if let Ok(self_exe) = std::env::current_exe()
        && let Some(dir) = self_exe.parent()
    {
        let sibling = dir.join(&exe_name);
        if sibling.is_file() {
            return sibling;
        }
    }
    PathBuf::from(exe_name)
}

fn main() -> ExitCode {
    let target = resolve_sibling_rsym();
    let mut args = std::env::args_os();
    let argv0 = args
        .next()
        .unwrap_or_else(|| OsString::from(format!("rsym-lsp{}", std::env::consts::EXE_SUFFIX)));

    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        let mut cmd = Command::new(&target);
        cmd.arg0(argv0);
        cmd.args(args);
        let err = cmd.exec();
        eprintln!(
            "rsym-lsp error: failed to exec sibling `{}`: {err}",
            target.display()
        );
        ExitCode::FAILURE
    }

    #[cfg(not(unix))]
    {
        let _ = argv0;
        let mut cmd = Command::new(&target);
        cmd.arg("lsp");
        cmd.args(args);
        match cmd.status() {
            Ok(status) => match status.code() {
                Some(code) => ExitCode::from(code.clamp(0, 255) as u8),
                None => ExitCode::FAILURE,
            },
            Err(err) => {
                eprintln!(
                    "rsym-lsp error: failed to launch sibling `{}`: {err}",
                    target.display()
                );
                ExitCode::FAILURE
            }
        }
    }
}
