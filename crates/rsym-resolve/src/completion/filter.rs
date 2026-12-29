//! Anti-leakage attribute/visibility scanning and `AttrCheckCache`.

use super::*;

/// Ephemeral attribute flags parsed on-demand from outer `#[...]` attributes immediately
/// preceding (or starting at) a definition's source span. Zero resident memory.
#[derive(Copy, Clone, Debug, Default)]
pub(super) struct DefAttrFlags {
    pub(super) doc_hidden: bool,
    pub(super) unstable: bool,
    pub(super) deprecated: bool,
    pub(super) ignore_flyimport: bool,
    pub(super) ignore_flyimport_methods: bool,
}

impl DefAttrFlags {
    #[inline]
    pub(super) fn merge_from(&mut self, other: Self) {
        self.doc_hidden |= other.doc_hidden;
        self.unstable |= other.unstable;
        self.deprecated |= other.deprecated;
        self.ignore_flyimport |= other.ignore_flyimport;
        self.ignore_flyimport_methods |= other.ignore_flyimport_methods;
    }
}

/// Inspect a single `#[...]` outer attribute inner body (without `#` and `[...]`).
pub(super) fn inspect_attr_body(inner: &str, flags: &mut DefAttrFlags, saw_stable: &mut bool) {
    let s = inner.trim();
    if s.is_empty() {
        return;
    }
    // Extract leading path before `(`, `=`, or whitespace.
    let head_end = s
        .find(|c: char| c == '(' || c == '=' || c.is_ascii_whitespace())
        .unwrap_or(s.len());
    let head = s[..head_end].trim();
    let tail = s[head_end..].trim();
    let short = head.rsplit("::").next().unwrap_or(head);

    match short {
        "doc" => {
            if let Some(args) = tail.strip_prefix('(').and_then(|t| t.strip_suffix(')')) {
                for part in split_top_level_attr_commas(args) {
                    if part.trim() == "hidden" {
                        flags.doc_hidden = true;
                    }
                }
            }
        }
        "unstable" => {
            flags.unstable = true;
        }
        "stable" => {
            *saw_stable = true;
        }
        "deprecated" => {
            flags.deprecated = true;
        }
        "completions" if head.contains("rust_analyzer") || head == "completions" => {
            if let Some(args) = tail.strip_prefix('(').and_then(|t| t.strip_suffix(')')) {
                for part in split_top_level_attr_commas(args) {
                    match part.trim() {
                        "ignore_flyimport" => flags.ignore_flyimport = true,
                        "ignore_flyimport_methods" | "ignore_methods" => {
                            flags.ignore_flyimport_methods = true;
                        }
                        _ => {}
                    }
                }
            }
        }
        _ => {}
    }
}

/// Scan contiguous outer `#[...]` attributes immediately BEFORE `before_slice.len()`
/// (stopping at any non-comment, non-whitespace, non-attribute token).
pub(super) fn scan_outer_attrs_backward(before_slice: &str) -> DefAttrFlags {
    let mut flags = DefAttrFlags::default();
    let mut saw_stable = false;
    let bytes = before_slice.as_bytes();
    let mut pos = bytes.len();

    loop {
        // Skip trailing whitespace and comments (`//...` line comments and `/* ... */` block comments).
        loop {
            while pos > 0 && bytes[pos - 1].is_ascii_whitespace() {
                pos -= 1;
            }
            // Check for block comment ending with `*/`.
            if pos >= 2 && bytes[pos - 1] == b'/' && bytes[pos - 2] == b'*' {
                let mut p = pos - 2;
                let mut depth = 1i32;
                while p >= 2 && depth > 0 {
                    if bytes[p - 1] == b'/' && bytes[p - 2] == b'*' {
                        depth += 1;
                        p -= 2;
                    } else if bytes[p - 1] == b'*' && bytes[p - 2] == b'/' {
                        depth -= 1;
                        p -= 2;
                    } else {
                        p -= 1;
                    }
                }
                if depth == 0 {
                    pos = p;
                    continue;
                }
                break;
            }
            // Check if the current line ends with a `//` line comment (only if `//` starts
            // before `pos` on the same line, not inside a string literal).
            let line_start = before_slice[..pos].rfind('\n').map_or(0, |n| n + 1);
            let line_seg = &before_slice[line_start..pos];
            if let Some(cmt_rel) = find_line_comment_start(line_seg) {
                pos = line_start + cmt_rel;
                continue;
            }
            break;
        }

        if pos == 0 || bytes[pos - 1] != b']' {
            break;
        }
        // Match balanced `[ ... ]` backward, respecting `"..."` strings.
        let close_brack = pos - 1;
        let mut i = close_brack;
        let mut depth = 1i32;
        let mut in_str = false;
        let mut open_brack = None;
        while i > 0 {
            i -= 1;
            let b = bytes[i];
            if in_str {
                if b == b'"' {
                    // Count preceding backslashes to distinguish escaped `\"`.
                    let mut bs = 0usize;
                    let mut k = i;
                    while k > 0 && bytes[k - 1] == b'\\' {
                        bs += 1;
                        k -= 1;
                    }
                    if bs.is_multiple_of(2) {
                        in_str = false;
                    }
                }
                continue;
            }
            match b {
                b'"' => in_str = true,
                b']' => depth += 1,
                b'[' => {
                    depth -= 1;
                    if depth == 0 {
                        open_brack = Some(i);
                        break;
                    }
                }
                _ => {}
            }
        }
        let Some(ob) = open_brack else {
            break;
        };
        let mut pound = ob;
        while pound > 0 && bytes[pound - 1].is_ascii_whitespace() {
            pound -= 1;
        }
        // Must be outer `#[...]` (preceded by `#`, NOT `#!`).
        if pound == 0 || bytes[pound - 1] != b'#' {
            break;
        }
        let inner = &before_slice[ob + 1..close_brack];
        inspect_attr_body(inner, &mut flags, &mut saw_stable);
        pos = pound - 1;
    }

    if saw_stable {
        flags.unstable = false;
    }
    flags
}

/// Scan leading outer `#[...]` attributes starting AT the beginning of `forward_slice`.
pub(super) fn scan_outer_attrs_forward(forward_slice: &str) -> DefAttrFlags {
    let mut flags = DefAttrFlags::default();
    let mut saw_stable = false;
    let bytes = forward_slice.as_bytes();
    let mut pos = 0usize;
    loop {
        let rem = bytes.len().saturating_sub(pos);
        skip_ws_and_comments_bounded(bytes, &mut pos, true, rem);
        if pos + 1 >= bytes.len() || bytes[pos] != b'#' {
            break;
        }
        let mut j = pos + 1;
        let rem_j = bytes.len().saturating_sub(j);
        skip_ws_and_comments_bounded(bytes, &mut j, true, rem_j);
        if j >= bytes.len() || bytes[j] != b'[' {
            break;
        }
        let ob = j;
        let Some(cb) = crate::text_scan::find_matching_delim_byte(
            bytes,
            ob,
            b'[',
            b']',
            false,
            true,
            usize::MAX,
        ) else {
            break;
        };
        inspect_attr_body(&forward_slice[ob + 1..cb], &mut flags, &mut saw_stable);
        pos = cb + 1;
    }
    if saw_stable {
        flags.unstable = false;
    }
    flags
}

#[inline]
pub(super) fn find_line_comment_start(line: &str) -> Option<usize> {
    let bytes = line.as_bytes();
    let mut in_str = false;
    let mut esc = false;
    let mut i = 0usize;
    while i + 1 < bytes.len() {
        let b = bytes[i];
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if b == b'"' {
            in_str = true;
            i += 1;
            continue;
        }
        if b == b'/' && bytes[i + 1] == b'/' {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Request-scoped ephemeral outer-attribute cache (ZERO resident memory; dropped when
/// `complete_with_overlay_cancel` returns). Opens each external source file at most once and
/// reads only a bounded stack window around `span_start` via `pread`.
#[derive(Default)]
pub(super) struct AttrCheckCache {
    pub(super) files: FxHashMap<(u16, u16), Option<fs::File>>,
    pub(super) def_flags: FxHashMap<GlobalDefId, DefAttrFlags>,
}

impl AttrCheckCache {
    pub(super) fn read_window_around(
        file: &mut fs::File,
        span_start: u32,
        buf: &mut [u8; 1024],
    ) -> (usize, usize) {
        // Read up to 768 bytes before `span_start` and up to 256 bytes starting at `span_start`.
        let before_len = (span_start as usize).min(768);
        let read_start = span_start as u64 - before_len as u64;
        let to_read = (before_len + 256).min(buf.len());
        #[cfg(unix)]
        let n = {
            use std::os::unix::fs::FileExt;
            let mut total = 0usize;
            while total < to_read {
                match file.read_at(&mut buf[total..to_read], read_start + total as u64) {
                    Ok(0) | Err(_) => break,
                    Ok(k) => total += k,
                }
            }
            total
        };
        #[cfg(not(unix))]
        let n = {
            use std::io::{Read, Seek, SeekFrom};
            let mut total = 0usize;
            if file.seek(SeekFrom::Start(read_start)).is_ok() {
                while total < to_read {
                    match file.read(&mut buf[total..to_read]) {
                        Ok(0) | Err(_) => break,
                        Ok(k) => total += k,
                    }
                }
            }
            total
        };
        (before_len.min(n), n)
    }

    /// Read up to 768 bytes immediately preceding a shard definition's `span_start`, reusing
    /// this request's cached `fs::File` handles.
    pub(super) fn read_before_window_for_shard_def(
        &mut self,
        engine: &NavEngine,
        gid: GlobalDefId,
    ) -> Option<String> {
        let sh = engine.cache.get_shard(gid.crate_id)?;
        let view = sh.view();
        let rec = view.defs().get(gid.local_def as usize)?;
        let key = (gid.crate_id, rec.file_id);
        let file_entry = self.files.entry(key).or_insert_with(|| {
            let fpath = view.file_path(rec.file_id);
            if fpath.is_empty() {
                None
            } else {
                fs::File::open(fpath).ok()
            }
        });
        file_entry.as_mut().and_then(|file| {
            let mut buf = [0u8; 1024];
            let (piv, _) = Self::read_window_around(file, rec.span_start, &mut buf);
            (piv > 0).then(|| String::from_utf8_lossy(&buf[..piv]).into_owned())
        })
    }

    /// Uncached single-shot variant of `read_before_window_for_shard_def` for Phase 2
    /// (`compute_auto_import_edit_at_resolved`) where no `AttrCheckCache` is threaded.
    pub(super) fn read_before_window_uncached(
        engine: &NavEngine,
        gid: GlobalDefId,
    ) -> Option<String> {
        let sh = engine.cache.get_shard(gid.crate_id)?;
        let view = sh.view();
        let rec = view.defs().get(gid.local_def as usize)?;
        let fpath = view.file_path(rec.file_id);
        if fpath.is_empty() {
            return None;
        }
        let mut f = fs::File::open(fpath).ok()?;
        let mut buf = [0u8; 1024];
        let (piv, _) = Self::read_window_around(&mut f, rec.span_start, &mut buf);
        (piv > 0).then(|| String::from_utf8_lossy(&buf[..piv]).into_owned())
    }

    pub(super) fn attrs_for_def(
        &mut self,
        engine: &NavEngine,
        gid: GlobalDefId,
        overlay: Option<&DirtyOverlay>,
    ) -> DefAttrFlags {
        if gid.local_def == MOD_ROOT {
            return DefAttrFlags::default();
        }
        if let Some(&cached) = self.def_flags.get(&gid) {
            return cached;
        }

        let mut flags = DefAttrFlags::default();
        if is_overlay_def(gid.local_def) {
            if let Some((of, odef)) = overlay.and_then(|ov| ov.get_def(gid)) {
                let backing: &str = if odef.source_file_idx == 0 {
                    &of.src
                } else {
                    of.included_sources
                        .get((odef.source_file_idx - 1) as usize)
                        .map(|(_, s)| s.as_ref())
                        .unwrap_or(&of.src)
                };
                let s = (odef.span_start as usize).min(backing.len());
                let mut ns = (odef.name_start as usize).clamp(s, backing.len());
                while ns < backing.len() && !backing.is_char_boundary(ns) {
                    ns += 1;
                }
                let mut s_clamped = s;
                while s_clamped > 0 && !backing.is_char_boundary(s_clamped) {
                    s_clamped -= 1;
                }
                if s_clamped > 0 {
                    let mut b_start = s_clamped.saturating_sub(768);
                    while b_start < s_clamped && !backing.is_char_boundary(b_start) {
                        b_start += 1;
                    }
                    flags.merge_from(scan_outer_attrs_backward(&backing[b_start..s_clamped]));
                }
                if ns > s_clamped {
                    flags.merge_from(scan_outer_attrs_forward(&backing[s_clamped..ns]));
                }
            }
        } else if let Some(sh) = engine.cache.get_shard(gid.crate_id) {
            let view = sh.view();
            if let Some(rec) = view.defs().get(gid.local_def as usize) {
                let key = (gid.crate_id, rec.file_id);
                let file_entry = self.files.entry(key).or_insert_with(|| {
                    let fpath = view.file_path(rec.file_id);
                    if fpath.is_empty() {
                        None
                    } else {
                        fs::File::open(fpath).ok()
                    }
                });
                if let Some(file) = file_entry.as_mut() {
                    let mut buf = [0u8; 1024];
                    let (pivot, n) = Self::read_window_around(file, rec.span_start, &mut buf);
                    if n > 0 {
                        if pivot > 0 {
                            let before_str = String::from_utf8_lossy(&buf[..pivot]);
                            flags.merge_from(scan_outer_attrs_backward(&before_str));
                        }
                        if pivot < n {
                            let after_str = String::from_utf8_lossy(&buf[pivot..n]);
                            flags.merge_from(scan_outer_attrs_forward(&after_str));
                        }
                    }
                }
            }
        }

        self.def_flags.insert(gid, flags);
        flags
    }

    /// Returns `true` if `gid` should be hidden from completion in `from_crate` due to external
    /// `#[doc(hidden)]` or external `#[unstable]` (on stable crates), checking the item itself,
    /// its immediate parent (`impl`/`enum`/`trait`), and optionally its external ancestor module
    /// chain (honoring non-hidden `pub use` re-exports at ancestor modules).
    pub(super) fn is_hidden_or_unstable(
        &mut self,
        engine: &NavEngine,
        from_crate: u16,
        gid: GlobalDefId,
        allow_unstable: bool,
        overlay: Option<&DirtyOverlay>,
        check_mod_chain: bool,
    ) -> bool {
        if gid.crate_id == from_crate || gid.local_def == MOD_ROOT {
            return false;
        }
        let own = self.attrs_for_def(engine, gid, overlay);
        if own.doc_hidden || (!allow_unstable && own.unstable) {
            return true;
        }
        // Check immediate non-module parent (e.g., `#[unstable]` / `#[doc(hidden)]` `impl` block
        // or `enum`). Module parents are checked below so public re-exports (`pub use hidden::X;`)
        // above a hidden module stay visible!
        if let Some(info) = engine.resolver.def_info(gid, overlay)
            && let Some(parent) = info.parent_def
            && parent.local_def != MOD_ROOT
            && engine
                .resolver
                .def_info(parent, overlay)
                .is_none_or(|pi| pi.kind != DefKind::Module)
        {
            let pf = self.attrs_for_def(engine, parent, overlay);
            if pf.doc_hidden || (!allow_unstable && pf.unstable) {
                return true;
            }
        }
        if !check_mod_chain || is_overlay_def(gid.local_def) {
            return false;
        }
        // Walk owning module chain in `gid.crate_id` up to `MOD_ROOT`.
        let Some(sh) = engine.cache.get_shard(gid.crate_id) else {
            return false;
        };
        let view = sh.view();
        let Some(rec) = view.defs().get(gid.local_def as usize) else {
            return false;
        };
        let item_name = strip_raw_ident(view.def_name(rec)).to_owned();
        let owner_mod = Resolver::def_owner_mod_fast(&view, gid.local_def);
        if owner_mod == MOD_ROOT {
            return false;
        }
        let Some(mt) = engine.resolver.get_mod_tree(gid.crate_id) else {
            return false;
        };
        let mut chain: Vec<u32> = Vec::new();
        let mut cur = owner_mod;
        for _ in 0..32 {
            if cur == MOD_ROOT {
                break;
            }
            chain.push(cur);
            let Some(&parent) = mt.mod_parent.get(&cur) else {
                break;
            };
            if parent == cur {
                break;
            }
            cur = parent;
        }
        let mut hidden_depth: Option<usize> = None;
        for (idx, &mid) in chain.iter().enumerate() {
            let mf = self.attrs_for_def(
                engine,
                GlobalDefId {
                    crate_id: gid.crate_id,
                    local_def: mid,
                },
                overlay,
            );
            if mf.doc_hidden || (!allow_unstable && mf.unstable) {
                hidden_depth = Some(idx);
            }
        }
        let Some(hd) = hidden_depth else {
            return false;
        };
        // Check if any ancestor module strictly ABOVE the outermost hidden module (including
        // `MOD_ROOT`) publicly re-exports `gid` under `item_name`.
        let mut visible_ancestors: Vec<u32> = Vec::new();
        for &mid in &chain[hd + 1..] {
            visible_ancestors.push(mid);
        }
        visible_ancestors.push(MOD_ROOT);
        for anc_mod in visible_ancestors {
            for imp in mt.mod_imports(anc_mod) {
                if !imp.is_pub {
                    continue;
                }
                if imp.is_glob || imp.local_name() == Some(item_name.as_str()) {
                    let segs = imp.path_refs();
                    let resolved = engine.resolver.resolve_path_with_overlay(
                        gid.crate_id,
                        anc_mod,
                        &[],
                        None,
                        &segs,
                        imp.is_global,
                        0,
                        overlay,
                    );
                    if resolved.contains(&gid) {
                        return false;
                    }
                }
            }
        }
        true
    }

    pub(super) fn is_flyimport_ignored(
        &mut self,
        engine: &NavEngine,
        gid: GlobalDefId,
        is_method: bool,
        overlay: Option<&DirtyOverlay>,
    ) -> bool {
        let own = self.attrs_for_def(engine, gid, overlay);
        if own.ignore_flyimport || (is_method && own.ignore_flyimport_methods) {
            return true;
        }
        if let Some(info) = engine.resolver.def_info(gid, overlay)
            && let Some(parent) = info.parent_def
            && parent.local_def != MOD_ROOT
        {
            let pf = self.attrs_for_def(engine, parent, overlay);
            if pf.ignore_flyimport || (is_method && pf.ignore_flyimport_methods) {
                return true;
            }
            // When `gid` is a method inside `impl Trait for T`, also check attributes on `Trait`!
            if let Some(pinfo) = engine.resolver.def_info(parent, overlay)
                && pinfo.kind == DefKind::Impl
                && let Some(ref tr_ty) = crate::sig::parse_full_impl(&pinfo.signature).trait_ty
            {
                let (pmod, pinline): (u32, Vec<String>) = if is_overlay_def(parent.local_def) {
                    overlay
                        .and_then(|ov| ov.get_def(parent))
                        .map(|(of, odef)| (of.owning_mod, odef.inline_mod_path.clone()))
                        .unwrap_or((MOD_ROOT, Vec::new()))
                } else {
                    let tm = engine
                        .cache
                        .get_shard(parent.crate_id)
                        .map(|sh| Resolver::def_owner_mod_fast(&sh.view(), parent.local_def))
                        .unwrap_or(MOD_ROOT);
                    (tm, Vec::new())
                };
                for tgid in engine.resolver.resolve_type_expr_with_overlay(
                    parent.crate_id,
                    pmod,
                    &pinline,
                    None,
                    tr_ty,
                    0,
                    overlay,
                ) {
                    let tf = self.attrs_for_def(engine, tgid, overlay);
                    if tf.ignore_flyimport || (is_method && tf.ignore_flyimport_methods) {
                        return true;
                    }
                }
            }
        }
        false
    }
}

/// Fast zero-I/O check whether the current file enables nightly `#![feature(...)]` attributes.
#[inline]
pub(super) fn file_allows_unstable(src: &str) -> bool {
    let head = &src[..src.floor_char_boundary(src.len().min(4096))];
    head.contains("#![feature(")
}

/// Check if a candidate method's enclosing `impl` block lives inside a function body
/// (used for `test_local_impls` anti-leakage).
pub(super) fn is_fn_local_impl_method(
    engine: &NavEngine,
    gid: GlobalDefId,
    overlay: Option<&DirtyOverlay>,
) -> bool {
    if is_overlay_def(gid.local_def) {
        let Some((of, odef)) = overlay.and_then(|ov| ov.get_def(gid)) else {
            return false;
        };
        let Some(pidx) = odef.parent_overlay else {
            return false;
        };
        let Some(pdef) = of.defs.get(pidx as usize) else {
            return false;
        };
        if pdef.kind != DefKind::Impl {
            return false;
        }
        let imp_start = pdef.span_start;
        return of.defs.iter().any(|d| {
            d.kind == DefKind::Fn
                && d.span_start < imp_start
                && imp_start < d.span_start.saturating_add(d.span_len)
        });
    }
    let Some(sh) = engine.cache.get_shard(gid.crate_id) else {
        return false;
    };
    let view = sh.view();
    let defs = view.defs();
    let Some(rec) = defs.get(gid.local_def as usize) else {
        return false;
    };
    if rec.parent_def == u32::MAX {
        return false;
    }
    let Some(prec) = defs.get(rec.parent_def as usize) else {
        return false;
    };
    if unpack_kind(prec.kind_flags) != DefKind::Impl {
        return false;
    }
    let imp_file = prec.file_id;
    let imp_start = prec.span_start;
    // Check if `prec` lies strictly inside any `DefKind::Fn` span in the same file.
    defs.iter().any(|d| {
        d.file_id == imp_file
            && unpack_kind(d.kind_flags) == DefKind::Fn
            && d.span_start < imp_start
            && imp_start < d.span_start.saturating_add(d.span_len)
    })
}
