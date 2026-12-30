use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn resolve_repo_git_dir() -> Option<PathBuf> {
    let dot_git = Path::new("../../.git");
    if dot_git.is_dir() {
        return Some(dot_git.to_path_buf());
    }
    if dot_git.is_file() {
        println!("cargo:rerun-if-changed=../../.git");
        let content = fs::read_to_string(dot_git).ok()?;
        let raw = content.trim().strip_prefix("gitdir:")?.trim();
        if raw.is_empty() {
            return None;
        }
        let p = PathBuf::from(raw);
        let resolved = if p.is_absolute() {
            p
        } else {
            Path::new("../..").join(p)
        };
        if resolved.is_dir() {
            return Some(resolved);
        }
    }
    None
}

fn main() {
    let target = std::env::var("TARGET").unwrap_or_else(|_| "unknown".to_owned());
    println!("cargo:rustc-env=RSYM_BUILD_TARGET={target}");

    let git_commit = if let Some(git_dir) = resolve_repo_git_dir() {
        let git_head = git_dir.join("HEAD");
        if git_head.is_file() {
            println!("cargo:rerun-if-changed={}", git_head.display());
            if let Ok(head_contents) = fs::read_to_string(&git_head)
                && let Some(ref_rel) = head_contents.trim().strip_prefix("ref:")
            {
                let ref_rel = ref_rel.trim();
                if !ref_rel.is_empty() {
                    let ref_path = git_dir.join(ref_rel);
                    if ref_path.is_file() {
                        println!("cargo:rerun-if-changed={}", ref_path.display());
                    } else if let Ok(commondir) = fs::read_to_string(git_dir.join("commondir")) {
                        let common = commondir.trim();
                        if !common.is_empty() {
                            let common_dir = git_dir.join(common);
                            let common_ref = common_dir.join(ref_rel);
                            if common_ref.is_file() {
                                println!("cargo:rerun-if-changed={}", common_ref.display());
                            }
                            let packed = common_dir.join("packed-refs");
                            if packed.is_file() {
                                println!("cargo:rerun-if-changed={}", packed.display());
                            }
                        }
                    } else {
                        let packed = git_dir.join("packed-refs");
                        if packed.is_file() {
                            println!("cargo:rerun-if-changed={}", packed.display());
                        }
                    }
                }
            }
        }

        Command::new("git")
            .arg("--git-dir")
            .arg(&git_dir)
            .args(["rev-parse", "--short=12", "HEAD"])
            .output()
            .ok()
            .filter(|out| out.status.success())
            .and_then(|out| String::from_utf8(out.stdout).ok())
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "unknown".to_owned())
    } else {
        "unknown".to_owned()
    };

    println!("cargo:rustc-env=RSYM_GIT_COMMIT={git_commit}");
}
