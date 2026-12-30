use std::fs;
use zed_extension_api::{self as zed, settings::LspSettings, LanguageServerId, Result};

const GITHUB_REPO: &str = "rsym-dev/rsym";

struct RsymBinary {
    path: String,
    args: Vec<String>,
    env: Vec<(String, String)>,
}

struct RsymExtension {
    cached_binary_path: Option<String>,
}

impl RsymExtension {
    fn resolve_binary(
        &mut self,
        language_server_id: &LanguageServerId,
        worktree: &zed::Worktree,
    ) -> Result<RsymBinary> {
        let lsp_settings = LspSettings::for_worktree(language_server_id.as_ref(), worktree).ok();
        let binary_settings = lsp_settings.as_ref().and_then(|s| s.binary.as_ref());

        let env: Vec<(String, String)> = binary_settings
            .and_then(|b| b.env.as_ref())
            .map(|map| map.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
            .unwrap_or_default();

        // 1. Explicit `lsp.rsym.binary.path` override in Zed settings.
        if let Some(path) = binary_settings.and_then(|b| b.path.clone()) {
            let args = binary_settings
                .and_then(|b| b.arguments.clone())
                .unwrap_or_else(|| default_args_for_binary(&path));
            return Ok(RsymBinary { path, args, env });
        }

        let explicit_args = binary_settings.and_then(|b| b.arguments.clone());

        // 2. Local `rsym` or `rsym-lsp` on PATH (e.g. `~/.cargo/bin` or `~/.local/bin`).
        if let Some(path) = worktree.which("rsym") {
            let args = explicit_args.unwrap_or_else(|| vec!["lsp".to_string()]);
            return Ok(RsymBinary { path, args, env });
        }
        if let Some(path) = worktree.which("rsym-lsp") {
            let args = explicit_args.unwrap_or_default();
            return Ok(RsymBinary { path, args, env });
        }

        // 3. Previously downloaded release binary cached in extension workdir.
        if let Some(path) = &self.cached_binary_path {
            if fs::metadata(path).map_or(false, |stat| stat.is_file()) {
                let args = explicit_args.unwrap_or_else(|| vec!["lsp".to_string()]);
                return Ok(RsymBinary {
                    path: path.clone(),
                    args,
                    env,
                });
            }
        }

        // 4. Download prebuilt release archive from GitHub Releases (`rsym-dev/rsym`).
        zed::set_language_server_installation_status(
            language_server_id,
            &zed::LanguageServerInstallationStatus::CheckingForUpdate,
        );
        let release = zed::latest_github_release(
            GITHUB_REPO,
            zed::GithubReleaseOptions {
                require_assets: true,
                pre_release: false,
            },
        )?;

        let (platform, arch) = zed::current_platform();
        let (target_triple, archive_ext, file_type, bin_ext) = match (platform, arch) {
            (zed::Os::Mac, zed::Architecture::Aarch64) => (
                "aarch64-apple-darwin",
                "tar.gz",
                zed::DownloadedFileType::GzipTar,
                "",
            ),
            (zed::Os::Linux, zed::Architecture::X8664) => (
                "x86_64-unknown-linux-gnu",
                "tar.gz",
                zed::DownloadedFileType::GzipTar,
                "",
            ),
            (zed::Os::Linux, zed::Architecture::Aarch64) => (
                "aarch64-unknown-linux-gnu",
                "tar.gz",
                zed::DownloadedFileType::GzipTar,
                "",
            ),
            (zed::Os::Windows, zed::Architecture::X8664) => (
                "x86_64-pc-windows-msvc",
                "zip",
                zed::DownloadedFileType::Zip,
                ".exe",
            ),
            _ => {
                return Err(format!(
                    "no prebuilt rsym binary for {platform:?}/{arch:?}; install via `cargo install --git https://github.com/{GITHUB_REPO} rsym --locked` and ensure `rsym` is on PATH"
                ));
            }
        };

        let asset_name = format!("rsym-{target_triple}.{archive_ext}");
        let asset = release
            .assets
            .iter()
            .find(|a| a.name == asset_name)
            .ok_or_else(|| format!("release {} missing asset `{asset_name}`", release.version))?;

        let version_dir = format!("rsym-{}", release.version);
        let binary_path = format!("{version_dir}/rsym-{target_triple}/rsym{bin_ext}");

        if !fs::metadata(&binary_path).map_or(false, |stat| stat.is_file()) {
            zed::set_language_server_installation_status(
                language_server_id,
                &zed::LanguageServerInstallationStatus::Downloading,
            );
            zed::download_file(&asset.download_url, &version_dir, file_type)
                .map_err(|e| format!("failed to download `{asset_name}`: {e}"))?;
            zed::make_file_executable(&binary_path)?;

            if let Ok(entries) = fs::read_dir(".") {
                for entry in entries.flatten() {
                    let name = entry.file_name();
                    if name.to_string_lossy().starts_with("rsym-")
                        && name.to_str() != Some(version_dir.as_str())
                    {
                        let _ = fs::remove_dir_all(entry.path());
                    }
                }
            }
        }

        self.cached_binary_path = Some(binary_path.clone());
        let args = explicit_args.unwrap_or_else(|| vec!["lsp".to_string()]);
        Ok(RsymBinary {
            path: binary_path,
            args,
            env,
        })
    }
}

fn default_args_for_binary(path: &str) -> Vec<String> {
    let lower = path.to_ascii_lowercase();
    if lower.ends_with("rsym-lsp") || lower.ends_with("rsym-lsp.exe") {
        Vec::new()
    } else {
        vec!["lsp".to_string()]
    }
}

impl zed::Extension for RsymExtension {
    fn new() -> Self {
        Self {
            cached_binary_path: None,
        }
    }

    fn language_server_command(
        &mut self,
        language_server_id: &LanguageServerId,
        worktree: &zed::Worktree,
    ) -> Result<zed::Command> {
        let bin = self.resolve_binary(language_server_id, worktree)?;
        Ok(zed::Command {
            command: bin.path,
            args: bin.args,
            env: bin.env,
        })
    }

    fn language_server_initialization_options(
        &mut self,
        language_server_id: &LanguageServerId,
        worktree: &zed::Worktree,
    ) -> Result<Option<zed::serde_json::Value>> {
        let settings = LspSettings::for_worktree(language_server_id.as_ref(), worktree)
            .ok()
            .and_then(|s| s.initialization_options);
        Ok(settings)
    }

    fn language_server_workspace_configuration(
        &mut self,
        language_server_id: &LanguageServerId,
        worktree: &zed::Worktree,
    ) -> Result<Option<zed::serde_json::Value>> {
        let settings = LspSettings::for_worktree(language_server_id.as_ref(), worktree)
            .ok()
            .and_then(|s| s.settings);
        Ok(settings)
    }
}

zed::register_extension!(RsymExtension);
