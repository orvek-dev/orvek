//! Compact binary sidecar (`.rsym/plan.bin`) for `IndexPlan`.
//!
//! Avoids 169 KiB `serde_json` parse + hex decode + serialize on hot `.rs`-only `didSave`
//! refreshes while staying strictly bound to companion `.rsym/plan.json` via `base_plan_json_sig`
//! (deleting or modifying `plan.json` immediately invalidates `plan.bin` and falls back cleanly).

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use rsym_mbe::ProcMacroKind;
use rsym_store::{FORMAT_VERSION, SEMANTIC_VERSION, atomic_replace_file, hash64};

use crate::discovery::{CargoConfig, DirectDepSpec, WsCrateManifestSnapshot};
use crate::plan::{
    FileSig, IndexPlan, PLAN_VERSION, PlanCrate, PlanCrateFeaturesOnly, PlanIdentityHeader,
};

const PLAN_BIN_MAGIC: &[u8; 4] = b"RSYB";
pub const PLAN_BIN_VERSION: u32 = 2;

pub(crate) fn plan_bin_path_for(world_path: &Path) -> PathBuf {
    world_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
        .join("plan.bin")
}

struct Writer {
    buf: Vec<u8>,
}

impl Writer {
    fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
        }
    }

    #[inline]
    fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    #[inline]
    fn bool(&mut self, v: bool) {
        self.buf.push(if v { 1 } else { 0 });
    }

    #[inline]
    fn u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn file_sig(&mut self, s: FileSig) {
        self.u64(s.0);
        self.u64(s.1);
        self.u32(s.2);
    }

    fn str(&mut self, s: &str) {
        self.u32(s.len() as u32);
        self.buf.extend_from_slice(s.as_bytes());
    }

    fn opt_str(&mut self, s: Option<&str>) {
        match s {
            Some(v) => {
                self.u8(1);
                self.str(v);
            }
            None => self.u8(0),
        }
    }

    fn path(&mut self, p: &Path) -> Option<()> {
        let s = p.to_str()?;
        self.str(s);
        Some(())
    }

    fn opt_path(&mut self, p: Option<&Path>) -> Option<()> {
        match p {
            Some(v) => {
                self.u8(1);
                self.path(v)?;
            }
            None => self.u8(0),
        }
        Some(())
    }

    fn str_vec(&mut self, items: &[String]) {
        self.u32(items.len() as u32);
        for s in items {
            self.str(s);
        }
    }

    fn cargo_cfg(&mut self, cfg: &CargoConfig) {
        self.opt_str(cfg.target.as_deref());
        self.str_vec(&cfg.features);
        self.bool(cfg.no_default_features);
        self.bool(cfg.all_features);
    }

    fn ws_manifest_snapshot(&mut self, snaps: &[WsCrateManifestSnapshot]) -> Option<()> {
        self.u32(snaps.len() as u32);
        for s in snaps {
            self.str(&s.crate_name);
            self.str(&s.target_kind);
            self.path(&s.pkg_dir)?;
            self.path(&s.root_file)?;
            self.u32(s.direct_deps.len() as u32);
            for d in &s.direct_deps {
                self.str(&d.extern_name);
                self.str(&d.pkg_name);
                self.str(&d.source_id);
                self.str(&d.kind);
                self.bool(d.active);
                self.opt_path(d.lib_root.as_deref())?;
                self.opt_str(d.lib_name.as_deref());
            }
        }
        Some(())
    }
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(n)?;
        if end > self.buf.len() {
            return None;
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Some(s)
    }

    #[inline]
    fn u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }

    #[inline]
    fn bool(&mut self) -> Option<bool> {
        match self.u8()? {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        }
    }

    #[inline]
    fn u16(&mut self) -> Option<u16> {
        Some(u16::from_le_bytes(self.take(2)?.try_into().ok()?))
    }

    #[inline]
    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }

    #[inline]
    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }

    #[inline]
    fn file_sig(&mut self) -> Option<FileSig> {
        Some((self.u64()?, self.u64()?, self.u32()?))
    }

    fn str(&mut self) -> Option<String> {
        let len = self.u32()? as usize;
        let bytes = self.take(len)?;
        std::str::from_utf8(bytes).ok().map(str::to_owned)
    }

    fn opt_str(&mut self) -> Option<Option<String>> {
        match self.u8()? {
            0 => Some(None),
            1 => Some(Some(self.str()?)),
            _ => None,
        }
    }

    fn path(&mut self) -> Option<PathBuf> {
        Some(PathBuf::from(self.str()?))
    }

    fn opt_path(&mut self) -> Option<Option<PathBuf>> {
        match self.u8()? {
            0 => Some(None),
            1 => Some(Some(self.path()?)),
            _ => None,
        }
    }

    fn str_vec(&mut self) -> Option<Vec<String>> {
        let n = self.u32()? as usize;
        let mut out = Vec::with_capacity(n.min(4096));
        for _ in 0..n {
            out.push(self.str()?);
        }
        Some(out)
    }

    fn cargo_cfg(&mut self) -> Option<CargoConfig> {
        Some(CargoConfig {
            target: self.opt_str()?,
            features: self.str_vec()?,
            no_default_features: self.bool()?,
            all_features: self.bool()?,
        })
    }

    fn ws_manifest_snapshot(&mut self) -> Option<Vec<WsCrateManifestSnapshot>> {
        let n = self.u32()? as usize;
        let mut out = Vec::with_capacity(n.min(1024));
        for _ in 0..n {
            let crate_name = self.str()?;
            let target_kind = self.str()?;
            let pkg_dir = self.path()?;
            let root_file = self.path()?;
            let dn = self.u32()? as usize;
            let mut direct_deps = Vec::with_capacity(dn.min(256));
            for _ in 0..dn {
                direct_deps.push(DirectDepSpec {
                    extern_name: self.str()?,
                    pkg_name: self.str()?,
                    source_id: self.str()?,
                    kind: self.str()?,
                    active: self.bool()?,
                    lib_root: self.opt_path()?,
                    lib_name: self.opt_str()?,
                });
            }
            out.push(WsCrateManifestSnapshot {
                crate_name,
                target_kind,
                pkg_dir,
                root_file,
                direct_deps,
            });
        }
        Some(out)
    }
}

pub(crate) fn plan_json_content_hash(json_bytes: &[u8]) -> u64 {
    let digest = blake3::hash(json_bytes);
    let b = digest.as_bytes();
    u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

pub(crate) fn encode_plan(
    plan: &IndexPlan,
    base_plan_json_sig: FileSig,
    base_plan_json_hash: u64,
) -> Option<Vec<u8>> {
    let mut w = Writer::with_capacity(48 * 1024);
    w.buf.extend_from_slice(PLAN_BIN_MAGIC);
    w.u32(PLAN_BIN_VERSION);
    w.file_sig(base_plan_json_sig);
    w.u64(base_plan_json_hash);

    // Identity header prefix (read directly by `load_identity` without parsing full plan body).
    w.u32(plan.plan_version);
    w.u32(plan.format_version);
    w.u32(plan.semantic_version);
    w.str(&plan.toolchain_fp);
    w.bool(plan.include_std);
    w.bool(plan.allow_proc_macros);
    w.cargo_cfg(&plan.cargo_cfg);
    w.file_sig(plan.world_sig);
    w.path(&plan.workspace_root)?;
    w.opt_str(plan.host_cfg_raw.as_deref());
    w.ws_manifest_snapshot(&plan.ws_manifest_snapshot)?;

    let ws_feats: Vec<(u16, &[String])> = plan
        .crates
        .iter()
        .filter(|c| c.is_workspace)
        .map(|c| (c.crate_id, c.features.as_slice()))
        .collect();
    w.u32(ws_feats.len() as u32);
    for (cid, feats) in ws_feats {
        w.u16(cid);
        w.str_vec(feats);
    }

    // Body (skipped by `load_identity`, decoded by `load_plan`).
    w.path(&plan.target_directory)?;
    w.u32(plan.num_ws_crates as u32);
    w.u32(plan.num_ext_crates as u32);
    w.u32(plan.num_sysroot_crates as u32);

    w.u32(plan.manifest_sigs.len() as u32);
    for (p, sig) in &plan.manifest_sigs {
        w.path(p)?;
        match sig {
            Some(s) => {
                w.u8(1);
                w.file_sig(*s);
            }
            None => w.u8(0),
        }
    }

    w.u32(plan.watched_dir_sigs.len() as u32);
    for (p, (sec, nsec)) in &plan.watched_dir_sigs {
        w.path(p)?;
        w.u64(*sec);
        w.u32(*nsec);
    }

    w.u32(plan.watched_dir_digests.len() as u32);
    for d in &plan.watched_dir_digests {
        w.buf.extend_from_slice(d);
    }

    w.buf.extend_from_slice(&plan.ws_macro_fingerprint);

    w.u32(plan.exported_macro_sources.len() as u32);
    for (a, b, c, p) in &plan.exported_macro_sources {
        w.str(a);
        w.str(b);
        w.str(c);
        w.path(p)?;
    }

    w.u32(plan.pm_dylib_sigs.len() as u32);
    for (cname, p, len, sec, nsec) in &plan.pm_dylib_sigs {
        w.str(cname);
        w.path(p)?;
        w.file_sig((*len, *sec, *nsec));
    }

    w.u32(plan.pm_macros.len() as u32);
    for (cname, entries) in &plan.pm_macros {
        w.str(cname);
        w.u32(entries.len() as u32);
        for (mname, p, kind) in entries {
            w.str(mname);
            w.path(p)?;
            w.u8(match kind {
                ProcMacroKind::CustomDerive => 0,
                ProcMacroKind::Attr => 1,
                ProcMacroKind::Bang => 2,
            });
        }
    }

    w.u32(plan.crates.len() as u32);
    for c in &plan.crates {
        w.u16(c.crate_id);
        w.str(&c.name);
        w.u32(c.shard_kind);
        w.bool(c.is_workspace);
        w.u16(c.edition);
        w.path(&c.root_dir)?;
        w.path(&c.root_file)?;
        w.u32(c.files.len() as u32);
        for (p, len, sec, nsec) in &c.files {
            w.path(p)?;
            w.file_sig((*len, *sec, *nsec));
        }
        w.u32(c.file_hashes.len() as u32);
        for h in &c.file_hashes {
            w.buf.extend_from_slice(h);
        }
        w.str_vec(&c.features);
        w.u32(c.deps.len() as u32);
        for (dn, dcid) in &c.deps {
            w.str(dn);
            w.u16(*dcid);
        }
        w.u32(c.rev_deps.len() as u32);
        for &rcid in &c.rev_deps {
            w.u16(rcid);
        }
        w.u64(c.shard_bytes);
        w.u64(c.num_lines);
        w.u32(c.num_imports);
        w.u32(c.included_files.len() as u32);
        for (p, sig) in &c.included_files {
            w.path(p)?;
            w.file_sig(*sig);
        }
        w.u32(c.missing_include_files.len() as u32);
        for p in &c.missing_include_files {
            w.path(p)?;
        }
        w.u32(c.out_dir_watch_dirs.len() as u32);
        for (p, (sec, nsec)) in &c.out_dir_watch_dirs {
            w.path(p)?;
            w.u64(*sec);
            w.u32(*nsec);
        }
        w.u32(c.missing_out_dir_roots.len() as u32);
        for p in &c.missing_out_dir_roots {
            w.path(p)?;
        }
    }

    let csum = hash64(&w.buf);
    w.u64(csum);
    Some(w.buf)
}

fn verify_and_open<'a>(
    bytes: &'a [u8],
    expected_json_sig: FileSig,
    expected_json_hash: u64,
) -> Option<Reader<'a>> {
    if bytes.len() < 4 + 4 + 20 + 8 + 8 {
        return None;
    }
    let payload_len = bytes.len() - 8;
    let stored_csum = u64::from_le_bytes(bytes[payload_len..].try_into().ok()?);
    if hash64(&bytes[..payload_len]) != stored_csum {
        return None;
    }
    let mut r = Reader::new(&bytes[..payload_len]);
    if r.take(4)? != PLAN_BIN_MAGIC {
        return None;
    }
    if r.u32()? != PLAN_BIN_VERSION {
        return None;
    }
    if r.file_sig()? != expected_json_sig {
        return None;
    }
    if r.u64()? != expected_json_hash {
        return None;
    }
    Some(r)
}

fn read_identity_prefix(r: &mut Reader<'_>) -> Option<PlanIdentityHeader> {
    let plan_version = r.u32()?;
    let format_version = r.u32()?;
    let semantic_version = r.u32()?;
    if plan_version != PLAN_VERSION
        || format_version != FORMAT_VERSION
        || semantic_version != SEMANTIC_VERSION
    {
        return None;
    }
    let toolchain_fp = r.str()?;
    let include_std = r.bool()?;
    let allow_proc_macros = r.bool()?;
    let cargo_cfg = r.cargo_cfg()?;
    let world_sig = r.file_sig()?;
    let workspace_root = r.path()?;
    let host_cfg_raw = r.opt_str()?;
    let ws_manifest_snapshot = r.ws_manifest_snapshot()?;
    let n_ws = r.u32()? as usize;
    let mut crates = Vec::with_capacity(n_ws.min(1024));
    for _ in 0..n_ws {
        let crate_id = r.u16()?;
        let features = r.str_vec()?;
        crates.push(PlanCrateFeaturesOnly {
            crate_id,
            is_workspace: true,
            features,
        });
    }
    Some(PlanIdentityHeader {
        plan_version,
        format_version,
        semantic_version,
        toolchain_fp,
        include_std,
        allow_proc_macros,
        cargo_cfg,
        world_sig,
        workspace_root,
        host_cfg_raw,
        ws_manifest_snapshot,
        crates,
    })
}

pub(crate) fn load_identity(
    world_path: &Path,
    expected_json_sig: FileSig,
    expected_json_hash: u64,
) -> Option<PlanIdentityHeader> {
    let bytes = fs::read(plan_bin_path_for(world_path)).ok()?;
    let mut r = verify_and_open(&bytes, expected_json_sig, expected_json_hash)?;
    read_identity_prefix(&mut r)
}

pub(crate) fn load_plan(
    world_path: &Path,
    expected_json_sig: FileSig,
    expected_json_hash: u64,
) -> Option<IndexPlan> {
    let bytes = fs::read(plan_bin_path_for(world_path)).ok()?;
    let mut r = verify_and_open(&bytes, expected_json_sig, expected_json_hash)?;
    let hdr = read_identity_prefix(&mut r)?;

    let target_directory = r.path()?;
    let num_ws_crates = r.u32()? as usize;
    let num_ext_crates = r.u32()? as usize;
    let num_sysroot_crates = r.u32()? as usize;

    let n_man = r.u32()? as usize;
    let mut manifest_sigs = Vec::with_capacity(n_man.min(4096));
    for _ in 0..n_man {
        let p = r.path()?;
        let sig = match r.u8()? {
            0 => None,
            1 => Some(r.file_sig()?),
            _ => return None,
        };
        manifest_sigs.push((p, sig));
    }

    let n_dir = r.u32()? as usize;
    let mut watched_dir_sigs = Vec::with_capacity(n_dir.min(4096));
    for _ in 0..n_dir {
        let p = r.path()?;
        let sec = r.u64()?;
        let nsec = r.u32()?;
        watched_dir_sigs.push((p, (sec, nsec)));
    }

    let n_dir_dig = r.u32()? as usize;
    if n_dir_dig != n_dir {
        return None;
    }
    let mut watched_dir_digests = Vec::with_capacity(n_dir_dig.min(4096));
    for _ in 0..n_dir_dig {
        let mut d = [0u8; 32];
        d.copy_from_slice(r.take(32)?);
        watched_dir_digests.push(d);
    }

    let mut ws_macro_fingerprint = [0u8; 32];
    ws_macro_fingerprint.copy_from_slice(r.take(32)?);

    let n_exp = r.u32()? as usize;
    let mut exported_macro_sources = Vec::with_capacity(n_exp.min(4096));
    for _ in 0..n_exp {
        exported_macro_sources.push((r.str()?, r.str()?, r.str()?, r.path()?));
    }

    let n_pm_d = r.u32()? as usize;
    let mut pm_dylib_sigs = Vec::with_capacity(n_pm_d.min(1024));
    for _ in 0..n_pm_d {
        let cname = r.str()?;
        let p = r.path()?;
        let (len, sec, nsec) = r.file_sig()?;
        pm_dylib_sigs.push((cname, p, len, sec, nsec));
    }

    let n_pm_m = r.u32()? as usize;
    let mut pm_macros = Vec::with_capacity(n_pm_m.min(1024));
    for _ in 0..n_pm_m {
        let cname = r.str()?;
        let ne = r.u32()? as usize;
        let mut entries = Vec::with_capacity(ne.min(1024));
        for _ in 0..ne {
            let mname = r.str()?;
            let p = r.path()?;
            let kind = match r.u8()? {
                0 => ProcMacroKind::CustomDerive,
                1 => ProcMacroKind::Attr,
                2 => ProcMacroKind::Bang,
                _ => return None,
            };
            entries.push((mname, p, kind));
        }
        pm_macros.push((cname, entries));
    }

    let n_crates = r.u32()? as usize;
    let mut crates = Vec::with_capacity(n_crates.min(4096));
    for _ in 0..n_crates {
        let crate_id = r.u16()?;
        let name = r.str()?;
        let shard_kind = r.u32()?;
        let is_workspace = r.bool()?;
        let edition = r.u16()?;
        let root_dir = r.path()?;
        let root_file = r.path()?;
        let nf = r.u32()? as usize;
        let mut files = Vec::with_capacity(nf.min(8192));
        for _ in 0..nf {
            let p = r.path()?;
            let (len, sec, nsec) = r.file_sig()?;
            files.push((p, len, sec, nsec));
        }
        let nh = r.u32()? as usize;
        let mut file_hashes = Vec::with_capacity(nh.min(8192));
        for _ in 0..nh {
            let mut h = [0u8; 32];
            h.copy_from_slice(r.take(32)?);
            file_hashes.push(h);
        }
        let features = r.str_vec()?;
        let nd = r.u32()? as usize;
        let mut deps = Vec::with_capacity(nd.min(1024));
        for _ in 0..nd {
            deps.push((r.str()?, r.u16()?));
        }
        let nr = r.u32()? as usize;
        let mut rev_deps = Vec::with_capacity(nr.min(1024));
        for _ in 0..nr {
            rev_deps.push(r.u16()?);
        }
        let shard_bytes = r.u64()?;
        let num_lines = r.u64()?;
        let num_imports = r.u32()?;
        let n_inc = r.u32()? as usize;
        let mut included_files = Vec::with_capacity(n_inc.min(1024));
        for _ in 0..n_inc {
            let p = r.path()?;
            let sig = r.file_sig()?;
            included_files.push((p, sig));
        }
        let n_minc = r.u32()? as usize;
        let mut missing_include_files = Vec::with_capacity(n_minc.min(1024));
        for _ in 0..n_minc {
            missing_include_files.push(r.path()?);
        }
        let n_odw = r.u32()? as usize;
        let mut out_dir_watch_dirs = Vec::with_capacity(n_odw.min(1024));
        for _ in 0..n_odw {
            let p = r.path()?;
            let sec = r.u64()?;
            let nsec = r.u32()?;
            out_dir_watch_dirs.push((p, (sec, nsec)));
        }
        let n_modr = r.u32()? as usize;
        let mut missing_out_dir_roots = Vec::with_capacity(n_modr.min(1024));
        for _ in 0..n_modr {
            missing_out_dir_roots.push(r.path()?);
        }
        crates.push(PlanCrate {
            crate_id,
            name,
            shard_kind,
            is_workspace,
            edition,
            root_dir,
            root_file,
            files,
            file_hashes,
            features,
            deps,
            rev_deps,
            shard_bytes,
            num_lines,
            num_imports,
            included_files,
            missing_include_files,
            out_dir_watch_dirs,
            missing_out_dir_roots,
        });
    }

    if r.pos != r.buf.len() {
        return None;
    }

    Some(IndexPlan {
        plan_version: hdr.plan_version,
        format_version: hdr.format_version,
        semantic_version: hdr.semantic_version,
        toolchain_fp: hdr.toolchain_fp,
        include_std: hdr.include_std,
        allow_proc_macros: hdr.allow_proc_macros,
        cargo_cfg: hdr.cargo_cfg,
        world_sig: hdr.world_sig,
        workspace_root: hdr.workspace_root,
        target_directory,
        host_cfg_raw: hdr.host_cfg_raw,
        num_ws_crates,
        num_ext_crates,
        num_sysroot_crates,
        manifest_sigs,
        watched_dir_sigs,
        watched_dir_digests,
        ws_macro_fingerprint,
        exported_macro_sources,
        pm_dylib_sigs,
        pm_macros,
        ws_manifest_snapshot: hdr.ws_manifest_snapshot,
        crates,
    })
}

pub(crate) fn save_plan(
    plan: &IndexPlan,
    world_path: &Path,
    base_plan_json_sig: FileSig,
    base_plan_json_hash: u64,
) -> io::Result<bool> {
    let Some(bytes) = encode_plan(plan, base_plan_json_sig, base_plan_json_hash) else {
        return Ok(false);
    };
    let dest = plan_bin_path_for(world_path);
    let tmp = dest.with_extension(format!("bin.{}.tmp", std::process::id()));
    fs::write(&tmp, bytes)?;
    atomic_replace_file(&tmp, &dest)?;
    Ok(true)
}
