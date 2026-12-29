$ErrorActionPreference = 'Stop'

$Repo = 'rsym-dev/rsym'
$InstallDir = if ($env:RSYM_INSTALL_DIR) {
    $env:RSYM_INSTALL_DIR
} elseif ($env:LOCALAPPDATA) {
    Join-Path $env:LOCALAPPDATA 'rsym\bin'
} else {
    Join-Path $HOME '.local\bin'
}

$Arch = [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture.ToString().ToUpperInvariant()
if ($Arch -ne 'X64' -and $Arch -ne 'AMD64') {
    Write-Error "Unsupported Windows architecture: $Arch. Prebuilt Windows binaries currently target x86_64 (x64). Build from source with: cargo install --git https://github.com/$Repo rsym --locked"
    exit 1
}

$Target = 'x86_64-pc-windows-msvc'
$Archive = "rsym-$Target.zip"

if ($env:RSYM_VERSION) {
    $BaseUrl = "https://github.com/$Repo/releases/download/$($env:RSYM_VERSION)"
    Write-Host "Downloading rsym $($env:RSYM_VERSION) ($Target) from GitHub Releases..."
} else {
    $BaseUrl = "https://github.com/$Repo/releases/latest/download"
    Write-Host "Downloading rsym ($Target) from GitHub Releases..."
}

$TmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("rsym-install-" + [System.Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Force -Path $TmpDir | Out-Null

try {
    $ArchivePath = Join-Path $TmpDir $Archive
    $SumsPath = Join-Path $TmpDir 'SHA256SUMS.txt'

    Invoke-WebRequest -UseBasicParsing -Uri "$BaseUrl/$Archive" -OutFile $ArchivePath
    Invoke-WebRequest -UseBasicParsing -Uri "$BaseUrl/SHA256SUMS.txt" -OutFile $SumsPath

    $Expected = $null
    foreach ($Line in Get-Content -Path $SumsPath) {
        if ($Line -match '^([0-9a-fA-F]{64})\s+\*?(.+)$') {
            if ($Matches[2].Trim() -eq $Archive) {
                $Expected = $Matches[1].ToLowerInvariant()
                break
            }
        }
    }
    if (-not $Expected) {
        throw "Missing SHA256 checksum entry for $Archive in SHA256SUMS.txt"
    }

    $Actual = (Get-FileHash -Algorithm SHA256 -Path $ArchivePath).Hash.ToLowerInvariant()
    if ($Expected -ne $Actual) {
        throw "Checksum mismatch for $Archive! Expected: $Expected, Actual: $Actual"
    }

    $ExtractRoot = Join-Path $TmpDir 'extract'
    Expand-Archive -Path $ArchivePath -DestinationPath $ExtractRoot -Force

    $ExtractedDir = Get-ChildItem -Path $ExtractRoot -Directory -Filter 'rsym-*' | Select-Object -First 1
    if (-not $ExtractedDir) {
        throw 'Failed to locate extracted rsym directory.'
    }

    New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
    $SrcRsymExe = Join-Path $ExtractedDir.FullName 'rsym.exe'
    $SrcRsymLspExe = Join-Path $ExtractedDir.FullName 'rsym-lsp.exe'
    if (-not (Test-Path $SrcRsymExe)) {
        throw 'Archive is missing rsym.exe.'
    }
    if (-not (Test-Path $SrcRsymLspExe)) {
        throw 'Archive is missing rsym-lsp.exe.'
    }
    $RsymExe = Join-Path $InstallDir 'rsym.exe'
    $RsymLspExe = Join-Path $InstallDir 'rsym-lsp.exe'
    Copy-Item -Path $SrcRsymExe -Destination $RsymExe -Force
    Copy-Item -Path $SrcRsymLspExe -Destination $RsymLspExe -Force

    Write-Host "Installed rsym.exe and rsym-lsp.exe to $InstallDir"
    $PathEntries = ($env:PATH -split ';') | ForEach-Object { $_.Trim().TrimEnd('\') }
    if ($PathEntries -notcontains $InstallDir.TrimEnd('\')) {
        Write-Host "Add $InstallDir to your user PATH:"
        Write-Host "  [Environment]::SetEnvironmentVariable('Path', `"$InstallDir;`" + [Environment]::GetEnvironmentVariable('Path', 'User'), 'User')"
    }
    Write-Host 'Tip: install stdlib sources for std/core jumps: rustup component add rust-src'
} finally {
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $TmpDir
}
