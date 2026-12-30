#!/usr/bin/env sh
set -eu

REPO="rsym-dev/rsym"
INSTALL_DIR="${RSYM_INSTALL_DIR:-$HOME/.local/bin}"

OS="$(uname -s)"
ARCH="$(uname -m)"

# Detect whether a Linux x86_64 host should prefer the static musl build
# (Alpine/musl distros, older glibc < 2.35, or explicit RSYM_LIBC=musl).
prefer_linux_x86_64_musl() {
  case "${RSYM_LIBC:-}" in
    musl) return 0 ;;
    gnu|glibc) return 1 ;;
  esac

  if [ -f /etc/alpine-release ]; then
    return 0
  fi

  if command -v ldd >/dev/null 2>&1; then
    LDD_OUT="$(ldd --version 2>&1 || true)"
    case "${LDD_OUT}" in
      *[Mm][Uu][Ss][Ll]*)
        return 0
        ;;
    esac
    # ubuntu-22.04 glibc target requires glibc >= 2.35; select static musl on older distros.
    GLIBC_VER="$(printf '%s\n' "${LDD_OUT}" | head -n 1 | sed -n 's/.* \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p')"
    if [ -n "${GLIBC_VER}" ]; then
      GLIBC_MAJ="${GLIBC_VER%%.*}"
      GLIBC_MIN="${GLIBC_VER#*.}"
      if [ "${GLIBC_MAJ}" -lt 2 ] || { [ "${GLIBC_MAJ}" -eq 2 ] && [ "${GLIBC_MIN}" -lt 35 ]; }; then
        return 0
      fi
    fi
  elif [ -e /lib/ld-musl-x86_64.so.1 ]; then
    return 0
  fi

  return 1
}

FALLBACK_TARGET=""
if [ -n "${RSYM_TARGET:-}" ]; then
  TARGET="${RSYM_TARGET}"
else
  case "${OS}:${ARCH}" in
    Darwin:arm64|Darwin:aarch64)
      TARGET="aarch64-apple-darwin"
      ;;
    Linux:x86_64|Linux:amd64)
      if prefer_linux_x86_64_musl; then
        TARGET="x86_64-unknown-linux-musl"
      else
        TARGET="x86_64-unknown-linux-gnu"
        FALLBACK_TARGET="x86_64-unknown-linux-musl"
      fi
      ;;
    Linux:aarch64|Linux:arm64)
      TARGET="aarch64-unknown-linux-gnu"
      ;;
    *)
      echo "Unsupported platform for install.sh: ${OS}/${ARCH}" >&2
      echo "Prebuilt targets: macOS arm64, Linux x86_64 (glibc + static musl), Linux aarch64 (install.sh), and Windows x86_64 (scripts/install.ps1)." >&2
      echo "You can also build from source: cargo install --git https://github.com/${REPO} rsym --locked" >&2
      exit 1
      ;;
  esac
fi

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

sha256_file() {
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print $1}'
  elif command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  else
    echo "Neither shasum nor sha256sum found; cannot verify archive integrity." >&2
    exit 1
  fi
}

download_and_extract() {
  CUR_TARGET="$1"
  ARCHIVE="rsym-${CUR_TARGET}.tar.gz"
  EXTRACTED_DIR=""
  STAGE_SUB="$(mktemp -d "${TMPDIR_WORK}/extract-${CUR_TARGET}.XXXXXX")" || return 1

  if [ -n "${RSYM_VERSION:-}" ]; then
    echo "Downloading rsym ${RSYM_VERSION} (${CUR_TARGET}) from GitHub Releases..."
  else
    echo "Downloading rsym (${CUR_TARGET}) from GitHub Releases..."
  fi
  curl -fsSL "${BASE_URL}/${ARCHIVE}" -o "${TMPDIR_WORK}/${ARCHIVE}" || return 1
  curl -fsSL "${BASE_URL}/SHA256SUMS.txt" -o "${TMPDIR_WORK}/SHA256SUMS.txt" || return 1

  EXPECTED="$(awk -v f="${ARCHIVE}" '$2 == f { print $1; exit }' "${TMPDIR_WORK}/SHA256SUMS.txt")"
  if [ -z "${EXPECTED}" ]; then
    echo "Missing SHA256 checksum entry for ${ARCHIVE} in SHA256SUMS.txt!" >&2
    return 1
  fi

  ACTUAL="$(sha256_file "${TMPDIR_WORK}/${ARCHIVE}")" || return 1
  if [ "${EXPECTED}" != "${ACTUAL}" ]; then
    echo "Checksum mismatch for ${ARCHIVE}!" >&2
    echo "  expected: ${EXPECTED}" >&2
    echo "  actual  : ${ACTUAL}" >&2
    return 1
  fi

  if ! tar -xzf "${TMPDIR_WORK}/${ARCHIVE}" -C "${STAGE_SUB}"; then
    echo "Failed to extract ${ARCHIVE}." >&2
    rm -rf "${STAGE_SUB}"
    return 1
  fi
  EXTRACTED_DIR="$(find "${STAGE_SUB}" -mindepth 1 -maxdepth 1 -type d -name 'rsym-*' | head -n 1)"
  if [ -z "${EXTRACTED_DIR}" ] || [ ! -f "${EXTRACTED_DIR}/rsym" ]; then
    echo "Failed to locate extracted rsym binary for ${CUR_TARGET}." >&2
    rm -rf "${STAGE_SUB}"
    EXTRACTED_DIR=""
    return 1
  fi
  return 0
}

ACTIVE_TARGET="${TARGET}"
if ! download_and_extract "${ACTIVE_TARGET}"; then
  if [ -n "${FALLBACK_TARGET}" ]; then
    echo "Falling back to static target ${FALLBACK_TARGET}..." >&2
    ACTIVE_TARGET="${FALLBACK_TARGET}"
    download_and_extract "${ACTIVE_TARGET}" || exit 1
  else
    exit 1
  fi
fi

# Verify binary executes cleanly on Linux x86_64 glibc; fall back to static musl if glibc mismatch occurs.
if [ -n "${FALLBACK_TARGET}" ] && [ "${ACTIVE_TARGET}" != "${FALLBACK_TARGET}" ]; then
  if ! "${EXTRACTED_DIR}/rsym" --version >/dev/null 2>&1; then
    echo "Downloaded ${ACTIVE_TARGET} binary failed runtime check; falling back to static ${FALLBACK_TARGET}..." >&2
    ACTIVE_TARGET="${FALLBACK_TARGET}"
    download_and_extract "${ACTIVE_TARGET}" || exit 1
  fi
fi

if [ -z "${EXTRACTED_DIR:-}" ] || [ ! -f "${EXTRACTED_DIR}/rsym" ]; then
  echo "Extraction did not produce a valid rsym binary; aborting install." >&2
  exit 1
fi

mkdir -p "${INSTALL_DIR}"
install -m 755 "${EXTRACTED_DIR}/rsym" "${INSTALL_DIR}/rsym"
ln -sf rsym "${INSTALL_DIR}/rsym-lsp"

echo "Installed rsym and rsym-lsp (symlink -> rsym) [${ACTIVE_TARGET}] to ${INSTALL_DIR}"
case ":${PATH}:" in
  *":${INSTALL_DIR}:"*) ;;
  *)
    echo "Add ${INSTALL_DIR} to your PATH:"
    echo "  export PATH=\"${INSTALL_DIR}:\$PATH\""
    ;;
esac
echo "Tip: install stdlib sources for std/core jumps: rustup component add rust-src"
