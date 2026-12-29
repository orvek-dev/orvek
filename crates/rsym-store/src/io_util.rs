//! Streaming checksum writer, advisory CAS `flock`, zero-copy `pread` doc comment reader,
//! and fast on-demand `LineIndex`.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::format::DefRecord;

const WORLD_POINTER_MAGIC: &[u8] = b"RSYM_PTR\n";
const WORLD_POINTER_MAX_BYTES: u64 = 256;
static PTR_SNAP_SEQ: AtomicU64 = AtomicU64::new(0);

#[inline]
pub fn align_up(pos: usize, align: usize) -> usize {
    let rem = pos & (align - 1);
    if rem == 0 { pos } else { pos + (align - rem) }
}

/// Streaming writer that updates a running `blake3::Hasher` and tracks exact byte offset.
pub struct HashingWriter<W: Write> {
    inner: W,
    hasher: blake3::Hasher,
    written: usize,
}

impl<W: Write> HashingWriter<W> {
    pub fn new(inner: W) -> Self {
        Self {
            inner,
            hasher: blake3::Hasher::new(),
            written: 0,
        }
    }

    #[inline]
    pub fn pos(&self) -> usize {
        self.written
    }

    pub fn write_bytes(&mut self, bytes: &[u8]) -> io::Result<()> {
        self.inner.write_all(bytes)?;
        self.hasher.update(bytes);
        self.written += bytes.len();
        Ok(())
    }

    pub fn align_to(&mut self, align: usize) -> io::Result<()> {
        let rem = self.written & (align - 1);
        if rem != 0 {
            let pad = align - rem;
            const ZEROS: [u8; 4096] = [0u8; 4096];
            let mut left = pad;
            while left > 0 {
                let n = left.min(ZEROS.len());
                self.write_bytes(&ZEROS[..n])?;
                left -= n;
            }
        }
        Ok(())
    }

    pub fn finish_with_checksum(mut self) -> io::Result<u64> {
        let hash = self.hasher.finalize();
        self.inner.write_all(hash.as_bytes())?;
        self.inner.flush()?;
        Ok((self.written + 32) as u64)
    }
}

/// Cross-platform exclusive advisory file lock guard (`File::lock()`: `flock(LOCK_EX)` on Unix,
/// `LockFileEx(LOCKFILE_EXCLUSIVE_LOCK)` on Windows) preventing thundering-herd concurrent builds.
pub struct CasFileLock {
    _file: File,
}

impl CasFileLock {
    pub fn acquire(locks_dir: &Path, key: &str) -> io::Result<Self> {
        fs::create_dir_all(locks_dir)?;
        let lock_path = locks_dir.join(format!("{key}.lock"));
        let file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&lock_path)?;
        file.lock()?;
        Ok(Self { _file: file })
    }
}

/// Strip Windows verbatim extended-length prefixes (`\\?\C:\...` -> `C:\...`,
/// `\\?\UNC\server\share` -> `\\server\share`) so canonicalized paths match normal
/// Cargo / LSP `file://` paths cleanly. Zero-cost no-op on non-Windows platforms.
#[inline]
pub fn strip_windows_verbatim(path: PathBuf) -> PathBuf {
    #[cfg(windows)]
    {
        let stripped = {
            let s = path.to_string_lossy();
            if let Some(unc) = s.strip_prefix(r"\\?\UNC\") {
                Some(PathBuf::from(format!(r"\\{unc}")))
            } else if let Some(rest) = s.strip_prefix(r"\\?\")
                && rest.len() >= 2
                && rest.as_bytes()[0].is_ascii_alphabetic()
                && rest.as_bytes()[1] == b':'
            {
                Some(PathBuf::from(rest))
            } else {
                None
            }
        };
        stripped.unwrap_or(path)
    }
    #[cfg(not(windows))]
    {
        path
    }
}

/// Canonicalize `path` while stripping any Windows `\\?\` verbatim prefix.
pub fn canonicalize_clean(path: &Path) -> PathBuf {
    fs::canonicalize(path)
        .map(strip_windows_verbatim)
        .unwrap_or_else(|_| strip_windows_verbatim(path.to_path_buf()))
}

/// Replace `dest` with `tmp_path` atomically (direct `fs::rename` on Unix; bounded retry on
/// Windows for transient sharing violations on small non-`mmap` metadata files).
pub fn atomic_replace_file(tmp_path: &Path, dest: &Path) -> io::Result<()> {
    #[cfg(not(windows))]
    {
        fs::rename(tmp_path, dest)
    }
    #[cfg(windows)]
    {
        let mut last_err = None;
        for attempt in 0..8u32 {
            match fs::rename(tmp_path, dest) {
                Ok(()) => return Ok(()),
                Err(e)
                    if matches!(
                        e.kind(),
                        io::ErrorKind::PermissionDenied | io::ErrorKind::AlreadyExists
                    ) || matches!(e.raw_os_error(), Some(5 | 32 | 183)) =>
                {
                    if e.kind() == io::ErrorKind::AlreadyExists || e.raw_os_error() == Some(183) {
                        let _ = fs::remove_file(dest);
                    }
                    last_err = Some(e);
                    std::thread::sleep(std::time::Duration::from_millis(2u64 << attempt.min(5)));
                }
                Err(e) => return Err(e),
            }
        }
        Err(last_err.unwrap_or_else(|| io::Error::other("atomic replace failed")))
    }
}

/// Verify that an existing CAS shard file at `path` is structurally valid, passes its trailing
/// BLAKE3 checksum, and matches its content-addressed filename stem.
#[cfg(any(windows, test))]
fn is_valid_existing_cas_shard(path: &Path) -> bool {
    let Ok(bytes) = fs::read(path) else {
        return false;
    };
    let Ok(view) = crate::ShardSliceView::parse(&bytes) else {
        return false;
    };
    if !view.verify_checksum() {
        return false;
    }
    let expected = blake3::Hash::from(view.header().crate_blake3).to_hex();
    path.file_stem()
        .and_then(|s| s.to_str())
        .is_some_and(|stem| stem == expected.as_str())
}

/// Publish an immutable content-addressed `.ridx` shard file.
/// Because shards are keyed by full BLAKE3 content hash, an already-present valid `final_path`
/// has identical bytes (avoids failing on Windows when an active reader has it `mmap`'d).
/// Corrupted or truncated files at `final_path` are replaced so shard repair always succeeds.
pub fn publish_cas_shard(tmp_path: &Path, final_path: &Path) -> io::Result<()> {
    #[cfg(not(windows))]
    {
        fs::rename(tmp_path, final_path)
    }
    #[cfg(windows)]
    {
        if final_path.is_file() {
            if is_valid_existing_cas_shard(final_path) {
                let _ = fs::remove_file(tmp_path);
                return Ok(());
            }
            let _ = fs::remove_file(final_path);
        }
        match atomic_replace_file(tmp_path, final_path) {
            Ok(()) => Ok(()),
            Err(e) => {
                if final_path.is_file() && is_valid_existing_cas_shard(final_path) {
                    let _ = fs::remove_file(tmp_path);
                    Ok(())
                } else {
                    Err(e)
                }
            }
        }
    }
}

fn parse_world_pointer_target(world_path: &Path, bytes: &[u8]) -> Option<PathBuf> {
    let rest = bytes.strip_prefix(WORLD_POINTER_MAGIC)?;
    let line = std::str::from_utf8(rest).ok()?.lines().next()?.trim();
    if line.is_empty() || line.contains(['/', '\\']) {
        return None;
    }
    let rel = Path::new(line);
    let mut comps = rel.components();
    match (comps.next(), comps.next()) {
        (Some(Component::Normal(_)), None) => {
            let parent = world_path.parent().unwrap_or_else(|| Path::new("."));
            Some(parent.join(rel))
        }
        _ => None,
    }
}

/// Resolve the underlying immutable `.ridx` data file for `world_path`.
///
/// - On Unix, `world.ridx` itself is atomically replaced via `rename(2)`, so normal binary files
///   (`> 256` bytes) return `world_path` without opening the file.
/// - On Windows, `world.ridx` is published as a tiny `RSYM_PTR\n<snap>.ridx\n` pointer file
///   referencing an immutable sibling snapshot so live `mmap` readers never block republishing.
pub fn resolve_world_data_path(world_path: &Path) -> PathBuf {
    let Ok(md) = fs::metadata(world_path) else {
        return world_path.to_path_buf();
    };
    if md.len() == 0 || md.len() > WORLD_POINTER_MAX_BYTES {
        return world_path.to_path_buf();
    }
    let Ok(f) = File::open(world_path) else {
        return world_path.to_path_buf();
    };
    let mut buf = Vec::with_capacity(md.len() as usize);
    if f.take(WORLD_POINTER_MAX_BYTES)
        .read_to_end(&mut buf)
        .is_err()
    {
        return world_path.to_path_buf();
    }
    parse_world_pointer_target(world_path, &buf).unwrap_or_else(|| world_path.to_path_buf())
}

/// Publish a newly written `world.ridx` temporary file to `world_path`.
/// - On Unix: direct atomic `fs::rename(tmp_path, world_path)`.
/// - On Windows: publishes an immutable sibling snapshot and flips a tiny pointer file at
///   `world_path` so concurrent `mmap` readers (e.g. `rsym-lsp`) never trigger sharing errors,
///   then best-effort prunes stale unmapped snapshots.
pub fn publish_world_atomic(tmp_path: &Path, world_path: &Path) -> io::Result<()> {
    #[cfg(not(windows))]
    {
        fs::rename(tmp_path, world_path)
    }
    #[cfg(windows)]
    {
        publish_world_via_pointer(tmp_path, world_path)
    }
}

/// Pointer-indirected immutable snapshot publish (used automatically on Windows and directly
/// unit-tested across all platforms).
pub fn publish_world_via_pointer(tmp_path: &Path, world_path: &Path) -> io::Result<()> {
    let parent = world_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let stem = world_path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("world");
    let seq = PTR_SNAP_SEQ.fetch_add(1, Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or(0);
    let snap_name = format!("{stem}.{}.{seq}.{nanos}.snap.ridx", std::process::id());
    let snap_path = parent.join(&snap_name);
    fs::rename(tmp_path, &snap_path)?;

    let ptr_tmp = parent.join(format!("{stem}.{}.{seq}.ptr.tmp", std::process::id()));
    let ptr_body = format!("RSYM_PTR\n{snap_name}\n");
    fs::write(&ptr_tmp, ptr_body.as_bytes())?;
    if let Err(e) = atomic_replace_file(&ptr_tmp, world_path) {
        let _ = fs::remove_file(&ptr_tmp);
        return Err(e);
    }

    // Best-effort cleanup of older snapshots no longer mapped by active readers.
    let prefix = format!("{stem}.");
    if let Ok(entries) = fs::read_dir(parent) {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(name_str) = name.to_str() else {
                continue;
            };
            if name_str != snap_name
                && name_str.starts_with(&prefix)
                && name_str.ends_with(".snap.ridx")
            {
                let _ = fs::remove_file(entry.path());
            }
        }
    }
    Ok(())
}

/// Metadata signature `(byte_len, mtime_secs, mtime_nanos)` of the active `world.ridx` data file
/// (transparently follows pointer-indirected snapshots on Windows; single `stat` on Unix).
pub fn world_file_sig(world_path: &Path) -> Option<(u64, u64, u32)> {
    let md = fs::metadata(world_path).ok()?;
    if md.len() > 0 && md.len() <= WORLD_POINTER_MAX_BYTES {
        let data_path = resolve_world_data_path(world_path);
        if data_path != world_path {
            let (len, sec, nsec) = stat_file_sig(&data_path)?;
            // Mix snapshot filename hash into `nsec` so back-to-back snapshots of identical byte
            // size published within the same coarse Windows timer tick still produce distinct sigs.
            let mut h: u32 = 2166136261;
            if let Some(name) = data_path.file_name().and_then(|n| n.to_str()) {
                for b in name.as_bytes() {
                    h ^= u32::from(*b);
                    h = h.wrapping_mul(16777619);
                }
            }
            return Some((len, sec, nsec ^ h));
        }
    }
    let dur = md
        .modified()
        .ok()?
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    Some((md.len(), dur.as_secs(), dur.subsec_nanos()))
}

/// Read raw doc comments directly from the original `.rs` source file via zero-copy `pread`
/// (using `DefRecord.doc_ptr`), then clean leading `///` / `//!` / `/** */` markers into Markdown.
pub fn read_doc_comment(file_path: &Path, def: &DefRecord) -> Option<String> {
    let (start, len) = def.doc_range()?;
    let len = (len as usize).min(256 * 1024);
    let file = File::open(file_path).ok()?;
    let mut buf = vec![0u8; len];
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(&mut buf, start as u64).ok()?;
    }
    #[cfg(not(unix))]
    {
        use std::io::{Seek, SeekFrom};
        let mut f = file;
        f.seek(SeekFrom::Start(start as u64)).ok()?;
        f.read_exact(&mut buf).ok()?;
    }
    let raw = String::from_utf8_lossy(&buf);
    Some(clean_rust_doc(&raw))
}

/// Read an arbitrary byte slice from a source file using `pread`.
pub fn read_file_slice(file_path: &Path, start: u32, len: u32) -> io::Result<String> {
    let file = File::open(file_path)?;
    let mut buf = vec![0u8; len as usize];
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(&mut buf, start as u64)?;
    }
    #[cfg(not(unix))]
    {
        use std::io::{Seek, SeekFrom};
        let mut f = file;
        f.seek(SeekFrom::Start(start as u64))?;
        f.read_exact(&mut buf)?;
    }
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

/// Strip Rust doc-comment delimiters (`///`, `//!`, `/** ... */`, `#[doc = "..."]`) into clean Markdown.
pub fn clean_rust_doc(raw: &str) -> String {
    let mut lines = Vec::new();
    for raw_line in raw.lines() {
        let trimmed = raw_line.trim();
        if let Some(rest) = trimmed.strip_prefix("///") {
            lines.push(rest.strip_prefix(' ').unwrap_or(rest));
        } else if let Some(rest) = trimmed.strip_prefix("//!") {
            lines.push(rest.strip_prefix(' ').unwrap_or(rest));
        } else if let Some(rest) = trimmed.strip_prefix("/**") {
            let rest = rest.strip_suffix("*/").unwrap_or(rest).trim();
            if !rest.is_empty() {
                lines.push(rest);
            }
        } else if trimmed == "*/" {
            continue;
        } else if let Some(rest) = trimmed.strip_prefix('*') {
            lines.push(rest.strip_prefix(' ').unwrap_or(rest));
        } else if trimmed.starts_with("#[doc") || trimmed.starts_with("#![doc") {
            if let Some(q1) = trimmed.find('"')
                && let Some(q2) = trimmed.rfind('"')
                && q2 > q1
            {
                lines.push(&trimmed[q1 + 1..q2]);
            }
        } else if trimmed.starts_with("#[") {
            // Interleaved non-doc attribute (e.g. `#[inline]`, `#[cfg(...)]`) between doc lines.
            continue;
        } else if let Some(unquoted) = trimmed.strip_prefix('"').and_then(|s| s.strip_suffix('"'))
            && !unquoted.contains('"')
        {
            lines.push(unquoted);
        } else if !trimmed.is_empty() {
            lines.push(trimmed);
        }
    }
    lines.join("\n").trim().to_owned()
}

/// Fast on-demand line-start offset table (`byte_offset <-> 1-based (line, col)`).
/// Computed ephemerally only for the 1–few files touched by a query (never persisted in RAM).
pub struct LineIndex {
    line_starts: Vec<u32>,
    text_len: u32,
}

impl LineIndex {
    pub fn new(text: &str) -> Self {
        let mut line_starts = Vec::with_capacity(text.len() / 32 + 16);
        line_starts.push(0);
        for (i, &b) in text.as_bytes().iter().enumerate() {
            if b == b'\n' {
                line_starts.push((i + 1) as u32);
            }
        }
        Self {
            line_starts,
            text_len: text.len() as u32,
        }
    }

    /// Convert a byte offset into 1-based `(line, col)` (byte column on that line, 1-based).
    pub fn line_col(&self, byte_offset: u32) -> (u32, u32) {
        let off = byte_offset.min(self.text_len);
        let idx = match self.line_starts.binary_search(&off) {
            Ok(i) => i,
            Err(i) => i.saturating_sub(1),
        };
        let line_start = self.line_starts[idx];
        (idx as u32 + 1, off.saturating_sub(line_start) + 1)
    }

    /// Convert 1-based `(line, col)` into a byte offset.
    pub fn offset(&self, line_1based: u32, col_1based: u32) -> Option<u32> {
        if line_1based == 0 {
            return None;
        }
        let idx = (line_1based - 1) as usize;
        let line_start = *self.line_starts.get(idx)?;
        let line_end = self
            .line_starts
            .get(idx + 1)
            .copied()
            .unwrap_or(self.text_len);
        let col_off = col_1based.saturating_sub(1);
        Some((line_start + col_off).min(line_end))
    }

    /// Return the O(1) slice of a 1-based line (without trailing `\r`/`\n`).
    pub fn line_slice<'a>(&self, text: &'a str, line_1based: u32) -> &'a str {
        if line_1based == 0 {
            return "";
        }
        let idx = (line_1based - 1) as usize;
        let Some(&start) = self.line_starts.get(idx) else {
            return "";
        };
        let end = self
            .line_starts
            .get(idx + 1)
            .copied()
            .unwrap_or(self.text_len);
        let s = (start as usize).min(text.len());
        let e = (end as usize).min(text.len());
        if s > e || !text.is_char_boundary(s) || !text.is_char_boundary(e) {
            return "";
        }
        text[s..e].trim_end_matches(['\r', '\n'])
    }

    /// Convert a byte offset into 0-based LSP `(line, utf16_col)` using `text` for exact UTF-16 code units.
    pub fn utf16_line_col(&self, text: &str, byte_offset: u32) -> (u32, u32) {
        let mut off = (byte_offset as usize).min(text.len());
        while off > 0 && !text.is_char_boundary(off) {
            off -= 1;
        }
        let idx = match self.line_starts.binary_search(&(off as u32)) {
            Ok(i) => i,
            Err(i) => i.saturating_sub(1),
        };
        let mut line_start = (self.line_starts[idx] as usize).min(off);
        while line_start > 0 && !text.is_char_boundary(line_start) {
            line_start -= 1;
        }
        let slice = &text[line_start..off];
        if slice.is_ascii() {
            return (idx as u32, slice.len() as u32);
        }
        let mut utf16 = 0u32;
        for ch in slice.chars() {
            utf16 += ch.len_utf16() as u32;
        }
        (idx as u32, utf16)
    }

    /// Convert 0-based LSP `(line, utf16_col)` into a byte offset inside `text`.
    pub fn offset_from_utf16(&self, text: &str, line_0based: u32, utf16_col: u32) -> Option<u32> {
        let idx = line_0based as usize;
        let mut line_start = (*self.line_starts.get(idx)? as usize).min(text.len());
        while line_start > 0 && !text.is_char_boundary(line_start) {
            line_start -= 1;
        }
        let mut line_end = (self
            .line_starts
            .get(idx + 1)
            .copied()
            .unwrap_or(self.text_len) as usize)
            .min(text.len())
            .max(line_start);
        while line_end > line_start && !text.is_char_boundary(line_end) {
            line_end -= 1;
        }
        let line_slice = &text[line_start..line_end];
        let trimmed = line_slice.trim_end_matches(['\r', '\n']);
        if trimmed.is_ascii() {
            let col = (utf16_col as usize).min(trimmed.len());
            return Some((line_start + col) as u32);
        }
        let mut cur_utf16 = 0u32;
        for (byte_i, ch) in trimmed.char_indices() {
            if cur_utf16 >= utf16_col {
                return Some((line_start + byte_i) as u32);
            }
            cur_utf16 += ch.len_utf16() as u32;
        }
        Some((line_start + trimmed.len()) as u32)
    }

    pub fn line_count(&self) -> u32 {
        self.line_starts.len() as u32
    }
}

/// Resolve the default global CAS cache directory
/// (`$XDG_CACHE_HOME/rsym/shards`, `%LOCALAPPDATA%\rsym\shards` on Windows, or `~/.cache/rsym/shards`).
pub fn default_global_shards_dir() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME")
        && !xdg.is_empty()
    {
        return PathBuf::from(xdg).join("rsym").join("shards");
    }
    #[cfg(windows)]
    if let Ok(local) = std::env::var("LOCALAPPDATA")
        && !local.is_empty()
    {
        return PathBuf::from(local).join("rsym").join("shards");
    }
    if let Ok(home) = std::env::var("HOME")
        && !home.is_empty()
    {
        return PathBuf::from(home)
            .join(".cache")
            .join("rsym")
            .join("shards");
    }
    #[cfg(windows)]
    if let Ok(profile) = std::env::var("USERPROFILE")
        && !profile.is_empty()
    {
        return PathBuf::from(profile)
            .join(".cache")
            .join("rsym")
            .join("shards");
    }
    std::env::temp_dir().join("rsym-cache").join("shards")
}

/// Fast metadata signature `(byte_len, mtime_secs, mtime_nanos)` for staleness checks.
pub fn stat_file_sig(path: &Path) -> Option<(u64, u64, u32)> {
    let md = fs::metadata(path).ok()?;
    let dur = md
        .modified()
        .ok()?
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    Some((md.len(), dur.as_secs(), dur.subsec_nanos()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn line_index_roundtrip() {
        let src = "fn main() {\n    let x = 1;\n}\n";
        let idx = LineIndex::new(src);
        assert_eq!(idx.line_col(0), (1, 1));
        assert_eq!(idx.line_col(12), (2, 1));
        assert_eq!(idx.line_col(16), (2, 5));
        assert_eq!(idx.offset(2, 5), Some(16));
        assert_eq!(idx.line_col(27), (3, 1));

        // Non-ASCII UTF-16 test: '🦀' is 4 UTF-8 bytes, 2 UTF-16 code units; '中' is 3 UTF-8 bytes, 1 UTF-16 unit.
        let uni = "// 🦀中\nlet x = 1;\n";
        let uidx = LineIndex::new(uni);
        let pos_zhong = uni.find('中').unwrap() as u32;
        assert_eq!(uidx.utf16_line_col(uni, pos_zhong), (0, 5)); // "// " (3) + "🦀" (2)
        assert_eq!(uidx.offset_from_utf16(uni, 0, 5), Some(pos_zhong));
        let pos_let = uni.find("let").unwrap() as u32;
        assert_eq!(uidx.utf16_line_col(uni, pos_let), (1, 0));
        assert_eq!(uidx.offset_from_utf16(uni, 1, 4), Some(pos_let + 4));

        // Mid-UTF-8 byte offsets inside multi-byte characters must never panic.
        let pos_crab = uni.find('🦀').unwrap() as u32;
        assert_eq!(uidx.utf16_line_col(uni, pos_crab + 1), (0, 3));
        assert_eq!(uidx.utf16_line_col(uni, pos_zhong + 1), (0, 5));
        assert_eq!(uidx.utf16_line_col(uni, pos_zhong + 2), (0, 5));
    }

    #[test]
    fn clean_doc_strips_markers() {
        let raw = "    /// First line\n    /// Second line\n    #[inline]\n    /// Third";
        assert_eq!(clean_rust_doc(raw), "First line\nSecond line\nThird");
    }

    #[test]
    fn line_slice_o1_lf_crlf_and_eof() {
        let lf = "alpha\n  beta 🦀\ngamma";
        let idx = LineIndex::new(lf);
        assert_eq!(idx.line_slice(lf, 0), "");
        assert_eq!(idx.line_slice(lf, 1), "alpha");
        assert_eq!(idx.line_slice(lf, 2), "  beta 🦀");
        assert_eq!(idx.line_slice(lf, 3), "gamma");
        assert_eq!(idx.line_slice(lf, 4), "");

        let crlf = "one\r\ntwo\r\n";
        let cidx = LineIndex::new(crlf);
        assert_eq!(cidx.line_slice(crlf, 1), "one");
        assert_eq!(cidx.line_slice(crlf, 2), "two");
        assert_eq!(cidx.line_slice(crlf, 3), "");
    }

    #[test]
    fn pointer_world_publish_resolves_and_prunes_stale_snapshots() {
        let dir = std::env::temp_dir().join(format!(
            "rsym-ptr-publish-{}-{}",
            std::process::id(),
            PTR_SNAP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).unwrap();
        let world_path = dir.join("world.ridx");

        let tmp1 = dir.join("tmp1.ridx");
        fs::write(&tmp1, vec![0xAAu8; 512]).unwrap();
        publish_world_via_pointer(&tmp1, &world_path).unwrap();
        assert!(world_path.is_file());
        let snap1 = resolve_world_data_path(&world_path);
        assert_ne!(snap1, world_path);
        assert!(snap1.is_file());
        let sig1 = world_file_sig(&world_path).unwrap();
        assert_eq!(sig1.0, 512);

        // Publish a second snapshot while keeping an open handle to snap1, verify pointer switches.
        let tmp2 = dir.join("tmp2.ridx");
        fs::write(&tmp2, vec![0xBBu8; 768]).unwrap();
        publish_world_via_pointer(&tmp2, &world_path).unwrap();
        let snap2 = resolve_world_data_path(&world_path);
        assert_ne!(snap2, snap1);
        assert_eq!(world_file_sig(&world_path).unwrap().0, 768);
        assert!(!snap1.exists(), "stale unmapped snapshot should be pruned");

        // Reject path-traversal attempts inside pointer files.
        assert!(parse_world_pointer_target(&world_path, b"RSYM_PTR\n../escape.ridx\n").is_none());
        assert!(parse_world_pointer_target(&world_path, b"RSYM_PTR\nsub/file.ridx\n").is_none());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn publish_cas_shard_replaces_corrupt_shard_and_validates_existing() {
        let dir = std::env::temp_dir().join(format!(
            "rsym-cas-publish-{}-{}",
            std::process::id(),
            PTR_SNAP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).unwrap();

        let crate_hash = *blake3::hash(b"test-crate").as_bytes();
        let hex = blake3::Hash::from(crate_hash).to_hex();
        let final_path = dir.join(format!("{hex}.ridx"));
        let tmp_path = dir.join(format!("{hex}.tmp"));

        let hdr_sz = std::mem::size_of::<crate::ShardHeader>() as u32;
        let header = crate::ShardHeader {
            magic: crate::SHARD_MAGIC,
            version: crate::FORMAT_VERSION,
            flags: 0,
            crate_blake3: crate_hash,
            crate_name_off: 0,
            num_files: 0,
            num_defs: 0,
            num_impls: 0,
            num_imports: 0,
            num_cfgs: 0,
            files_off: hdr_sz,
            files_len: 0,
            defs_off: hdr_sz,
            defs_len: 0,
            impls_off: hdr_sz,
            impls_len: 0,
            imports_off: hdr_sz,
            imports_len: 0,
            cfgs_off: hdr_sz,
            cfgs_len: 0,
            str_pool_off: hdr_sz,
            str_pool_len: 0,
            sig_pool_off: hdr_sz,
            sig_pool_len: 0,
        };
        let mut valid_bytes = bytemuck::bytes_of(&header).to_vec();
        let checksum = blake3::hash(&valid_bytes);
        valid_bytes.extend_from_slice(checksum.as_bytes());

        // Corrupted file at `final_path` must be rejected and replaced by `publish_cas_shard`.
        fs::write(&final_path, b"CORRUPTED_SHARD_HEADER").unwrap();
        assert!(!is_valid_existing_cas_shard(&final_path));
        fs::write(&tmp_path, &valid_bytes).unwrap();
        publish_cas_shard(&tmp_path, &final_path).unwrap();
        assert!(is_valid_existing_cas_shard(&final_path));
        assert!(!tmp_path.exists());

        // Bit-flipped checksum must fail validation.
        let mut bad_crc = valid_bytes.clone();
        let last = bad_crc.len() - 1;
        bad_crc[last] ^= 0xFF;
        fs::write(&final_path, &bad_crc).unwrap();
        assert!(!is_valid_existing_cas_shard(&final_path));

        // Wrong stem must fail validation even with valid bytes.
        let wrong_name = dir.join("0000000000000000.ridx");
        fs::write(&wrong_name, &valid_bytes).unwrap();
        assert!(!is_valid_existing_cas_shard(&wrong_name));

        let _ = fs::remove_dir_all(&dir);
    }
}
