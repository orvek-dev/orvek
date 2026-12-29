#!/usr/bin/env sh
set -eu

REPO="rsym-dev/rsym"
INSTALL_DIR="${RSYM_INSTALL_DIR:-$HOME/.local/bin}"

OS="$(uname -s)"
ARCH="$(uname -m)"

case "${OS}:${ARCH}" in
  Darwin:arm64|Darwin:aarch64)
    TARGET="aarch64-apple-darwin"
    ;;
  Linux:x86_64|Linux:amd64)
    TARGET="x86_64-unknown-linux-gnu"
    ;;
  *)
    echo "Unsupported platform for install.sh: ${OS}/${ARCH}" >&2
    echo "Prebuilt targets: macOS arm64, Linux x86_64 (install.sh), and Windows x86_64 (scripts/install.ps1)." >&2
    echo "You can also build from source: cargo install --git https://github.com/${REPO} rsym --locked" >&2
    exit 1
    ;;
esac

ARCHIVE="rsym-${TARGET}.tar.gz"
if [ -n "${RSYM_VERSION:-}" ]; then
  BASE_URL="https://github.com/${REPO}/releases/download/${RSYM_VERSION}"
else
  BASE_URL="https://github.com/${REPO}/releases/latest/download"
fi

TMPDIR_WORK="$(mktemp -d)"
cleanup() {
  rm -rf "${TMPDIR_WORK}"
}
trap cleanup EXIT
trap 'cleanup; exit 130' INT
trap 'cleanup; exit 143' TERM

if [ -n "${RSYM_VERSION:-}" ]; then
  echo "Downloading rsym ${RSYM_VERSION} (${TARGET}) from GitHub Releases..."
else
  echo "Downloading rsym (${TARGET}) from GitHub Releases..."
fi
curl -fsSL "${BASE_URL}/${ARCHIVE}" -o "${TMPDIR_WORK}/${ARCHIVE}"
curl -fsSL "${BASE_URL}/SHA256SUMS.txt" -o "${TMPDIR_WORK}/SHA256SUMS.txt"

EXPECTED="$(awk -v f="${ARCHIVE}" '$2 == f { print $1; exit }' "${TMPDIR_WORK}/SHA256SUMS.txt")"
if [ -z "${EXPECTED}" ]; then
  echo "Missing SHA256 checksum entry for ${ARCHIVE} in SHA256SUMS.txt!" >&2
  exit 1
fi

if command -v shasum >/dev/null 2>&1; then
  ACTUAL="$(shasum -a 256 "${TMPDIR_WORK}/${ARCHIVE}" | awk '{print $1}')"
elif command -v sha256sum >/dev/null 2>&1; then
  ACTUAL="$(sha256sum "${TMPDIR_WORK}/${ARCHIVE}" | awk '{print $1}')"
else
  echo "Neither shasum nor sha256sum found; cannot verify archive integrity." >&2
  exit 1
fi

if [ "${EXPECTED}" != "${ACTUAL}" ]; then
  echo "Checksum mismatch for ${ARCHIVE}!" >&2
  echo "  expected: ${EXPECTED}" >&2
  echo "  actual  : ${ACTUAL}" >&2
  exit 1
fi

tar -xzf "${TMPDIR_WORK}/${ARCHIVE}" -C "${TMPDIR_WORK}"
mkdir -p "${INSTALL_DIR}"
EXTRACTED_DIR="$(find "${TMPDIR_WORK}" -mindepth 1 -maxdepth 1 -type d -name 'rsym-*' | head -n 1)"
if [ -z "${EXTRACTED_DIR}" ]; then
  echo "Failed to locate extracted rsym directory." >&2
  exit 1
fi

install -m 755 "${EXTRACTED_DIR}/rsym" "${INSTALL_DIR}/rsym"
ln -sf rsym "${INSTALL_DIR}/rsym-lsp"

echo "Installed rsym and rsym-lsp (symlink -> rsym) to ${INSTALL_DIR}"
case ":${PATH}:" in
  *":${INSTALL_DIR}:"*) ;;
  *)
    echo "Add ${INSTALL_DIR} to your PATH:"
    echo "  export PATH=\"${INSTALL_DIR}:\$PATH\""
    ;;
esac
echo "Tip: install stdlib sources for std/core jumps: rustup component add rust-src"
