mod core;
mod incremental;
mod lifecycle;

use super::*;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use rsym_store::{
    DEF_FLAG_OUTLINE_MOD, DefKind, FILE_FLAG_CRATE_ROOT, FILE_FLAG_MOD_RS,
    IMPORT_FLAG_EXTERN_CRATE, MmapShard, MmapWorld, hash64_str, unpack_kind,
};

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

pub(super) struct TempDirGuard(PathBuf);

impl TempDirGuard {
    pub(super) fn new(prefix: &str) -> Self {
        let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "rsym-index-test-{prefix}-{}-{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp test dir");
        Self(dir)
    }

    pub(super) fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub(super) fn write_test_file(path: &Path, content: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create parent dirs");
    }
    fs::write(path, content).expect("write test file");
}
