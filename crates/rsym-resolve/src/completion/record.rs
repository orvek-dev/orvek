//! Record literal/pattern field completion and functional update (`..`).

use super::*;

pub(crate) struct RecordFieldContext {
    pub(crate) path: Vec<String>,
    pub(crate) is_global: bool,
    pub(crate) is_pattern: bool,
    pub(crate) existing_fields: FxHashSet<String>,
    pub(crate) open_brace: usize,
    pub(crate) close_brace: usize,
    pub(crate) has_closing_brace: bool,
    pub(crate) has_dotdot: bool,
}

/// Classify whether the record `{ ... }` starting at `open_brace` is a pattern (`RECORD_PAT`)
/// or an expression (`RECORD_EXPR`) by inspecting the ephemeral `SyntaxTree` parent chain.
/// Returns `Some(true)` for record patterns (including deeply nested patterns like
/// `Some(Foo { a }) =>`, `(Foo { a }, _) =>`, `let Some(Foo { a }) = ...`), `Some(false)` for
/// record expressions, or `None` when the syntax tree cannot classify the brace unambiguously.
pub(crate) fn classify_record_brace_is_pattern(
    tree: &crate::syntax_tree::SyntaxTree,
    open_brace: usize,
) -> Option<bool> {
    use rsym_parser::SyntaxKind;
    let tok_id = tree.find_token_at(open_brace as u32)?;
    if tree.tokens[tok_id as usize].kind != SyntaxKind::L_CURLY {
        return None;
    }
    for anc in tree.ancestors(tree.tokens[tok_id as usize].parent) {
        match tree.nodes[anc as usize].kind {
            SyntaxKind::RECORD_PAT | SyntaxKind::RECORD_PAT_FIELD_LIST => return Some(true),
            SyntaxKind::RECORD_EXPR | SyntaxKind::RECORD_EXPR_FIELD_LIST => return Some(false),
            _ => {}
        }
    }
    None
}

/// Detect whether `after_close` (starting immediately after the record's closing `}`) is followed
/// by a pattern separator, including through nested closing tuple/variant/slice delimiters such
/// as `Some(Foo { a }) =>`, `Ok((Foo { a }, _)) =>`, or `let Some(Foo { a }) = ...`.
fn trailing_tokens_indicate_pattern(after_close: &str) -> bool {
    let mut rest = after_close.trim_start();
    // Direct separator immediately after `}` (`Foo { a } =>`, `let Foo { a } =`, `Foo { a } |`).
    let direct = (rest.starts_with('=') && !rest.starts_with("=="))
        || rest.starts_with("=>")
        || rest.starts_with(':')
        || (rest.starts_with('|') && !rest.starts_with("||"))
        || rest.starts_with("in ")
        || rest.starts_with("if ");
    if direct {
        return true;
    }
    // Walk out of enclosing pattern delimiters `)` / `]` (and sibling tuple/slice elements
    // `, pat)` that are followed by a closing `)` / `]`), bounded to 256 bytes.
    // Never cross expression operators (`.`, `;`, `{`, `?`, `!`, ...) or an unclosed `,`
    // (such as a match-arm RHS `A => Some(Foo { a }),\n B => ...`).
    let limit = rest.floor_char_boundary(rest.len().min(256));
    rest = &rest[..limit];
    let bytes = rest.as_bytes();
    let mut i = 0usize;
    let mut depth = 0i32;
    let mut saw_closing_delim = false;
    let mut needs_enclosing_close = false;
    while i < bytes.len() {
        let b = bytes[i];
        match b {
            b' ' | b'\t' | b'\r' | b'\n' => i += 1,
            b')' | b']' => {
                if depth == 0 {
                    saw_closing_delim = true;
                    needs_enclosing_close = false;
                } else {
                    depth -= 1;
                }
                i += 1;
            }
            b'(' | b'[' => {
                depth += 1;
                i += 1;
            }
            b',' if depth == 0 => {
                // After a comma at depth 0, another closing `)` or `]` MUST appear before any
                // pattern separator (distinguishing `(Foo { a }, b) =>` from `A => Some(Foo { a }), B =>`).
                needs_enclosing_close = true;
                i += 1;
            }
            b'.' if depth == 0 => {
                if bytes.get(i + 1) == Some(&b'.') {
                    i += 2;
                } else {
                    return false;
                }
            }
            b';' | b'{' | b'?' | b'!' | b'<' | b'>' | b'+' | b'-' | b'*' | b'/' | b'%' | b'^'
                if depth == 0 =>
            {
                return false;
            }
            b':' if depth == 0 && saw_closing_delim && !needs_enclosing_close => {
                if bytes.get(i + 1) != Some(&b':') {
                    return true;
                }
                return false;
            }
            b'=' if depth == 0 => {
                if !saw_closing_delim || needs_enclosing_close {
                    return false;
                }
                let prev = i.checked_sub(1).and_then(|p| bytes.get(p).copied());
                let next = bytes.get(i + 1).copied();
                if matches!(
                    prev,
                    Some(
                        b'!' | b'<'
                            | b'>'
                            | b'+'
                            | b'-'
                            | b'*'
                            | b'/'
                            | b'%'
                            | b'&'
                            | b'|'
                            | b'^'
                            | b'='
                    )
                ) {
                    return false;
                }
                return next == Some(b'>') || next != Some(b'=');
            }
            b'|' if depth == 0 => {
                if !saw_closing_delim || needs_enclosing_close {
                    return false;
                }
                return bytes.get(i + 1) != Some(&b'|');
            }
            _ if depth == 0 && saw_closing_delim && !needs_enclosing_close => {
                let tail = &rest[i..];
                if tail.starts_with("if ") || tail.starts_with("in ") {
                    return true;
                }
                // After closing `)` / `]` with no comma, only another `)` / `]` / `,` / separator
                // is legal in a pattern; an arbitrary identifier like `let x =` means an expr!
                return false;
            }
            _ => i += 1,
        }
    }
    false
}

/// Detect whether `prefix_start` lies in a struct literal or struct pattern field-name slot
/// (`Point { | }`, `Point { x: 1, | }`, `let Point { x: px, | } = p;`), skipping value slots
/// after `:` (`Point { x: | }`).
pub(crate) fn detect_record_field_context(
    src: &str,
    prefix_start: usize,
) -> Option<RecordFieldContext> {
    let bytes = src.as_bytes();
    let end = prefix_start.min(bytes.len());

    // 1. Check the immediate non-whitespace token before `prefix_start`:
    //    must be `{`, `,`, or `ref` / `mut` (pattern modifiers preceded by `{` or `,`).
    let mut prev = end;
    while prev > 0 && bytes[prev - 1].is_ascii_whitespace() {
        prev -= 1;
    }
    if prev == 0 {
        return None;
    }
    // Strip optional preceding `mut` / `ref` modifiers in pattern position.
    let mut scan = prev;
    for _ in 0..2 {
        let kw_end = scan;
        let mut kw_start = scan;
        while kw_start > 0 && is_ident_byte(bytes[kw_start - 1]) {
            kw_start -= 1;
        }
        let kw = &src[kw_start..kw_end];
        if matches!(kw, "ref" | "mut") && (kw_start == 0 || !is_ident_byte(bytes[kw_start - 1])) {
            scan = kw_start;
            while scan > 0 && bytes[scan - 1].is_ascii_whitespace() {
                scan -= 1;
            }
        } else {
            break;
        }
    }
    if scan == 0 || !matches!(bytes[scan - 1], b'{' | b',') {
        return None;
    }

    // 2. Scan backward (bounded to 8 KiB) to locate the enclosing unmatched `{`.
    let floor = scan.saturating_sub(8192);
    let mut i = scan;
    let mut curly = 0i32;
    let mut paren = 0i32;
    let mut brack = 0i32;
    let mut open_brace = None;
    while i > floor {
        i -= 1;
        match bytes[i] {
            b'}' => curly += 1,
            b'{' => {
                if curly == 0 && paren == 0 && brack == 0 {
                    open_brace = Some(i);
                    break;
                }
                curly -= 1;
            }
            b')' => paren += 1,
            b'(' => paren -= 1,
            b']' => brack += 1,
            b'[' => brack -= 1,
            b';' if curly == 0 && paren == 0 && brack == 0 => return None,
            _ => {}
        }
    }
    let open_brace = open_brace?;

    // 3. Extract the struct / variant path immediately before `open_brace`.
    let (path, is_global) = extract_path_before_colons(src, open_brace);
    if path.is_empty() {
        return None;
    }
    let last = path.last().map(String::as_str).unwrap_or("");
    if matches!(
        last,
        "if" | "else"
            | "loop"
            | "while"
            | "for"
            | "match"
            | "unsafe"
            | "async"
            | "move"
            | "const"
            | "fn"
            | "struct"
            | "enum"
            | "trait"
            | "impl"
            | "mod"
            | "union"
            | "extern"
            | "use"
            | "where"
    ) {
        return None;
    }

    // Find the byte start of the path before `open_brace` to reject item defs (`struct Point {`)
    // and distinguish pattern vs expression contexts (`let Point { ... } = ...`).
    let mut pstart = open_brace;
    while pstart > 0 && bytes[pstart - 1].is_ascii_whitespace() {
        pstart -= 1;
    }
    // Walk back across path segments, `::`, and `<...>`.
    let mut angle = 0i32;
    while pstart > 0 {
        let b = bytes[pstart - 1];
        if b == b'>' {
            angle += 1;
            pstart -= 1;
        } else if b == b'<' && angle > 0 {
            angle -= 1;
            pstart -= 1;
        } else if angle > 0 || is_ident_byte(b) || b == b':' || b == b'#' {
            pstart -= 1;
        } else {
            break;
        }
    }
    let mut before_path = pstart;
    while before_path > 0 && bytes[before_path - 1].is_ascii_whitespace() {
        before_path -= 1;
    }
    // Reject function return types (`fn root() -> Self { ... }`) — the `{` opens a fn body!
    if before_path >= 2 && bytes[before_path - 1] == b'>' && bytes[before_path - 2] == b'-' {
        return None;
    }
    let prev_word_end = before_path;
    let mut prev_word_start = prev_word_end;
    while prev_word_start > 0 && is_ident_byte(bytes[prev_word_start - 1]) {
        prev_word_start -= 1;
    }
    let prev_word = &src[prev_word_start..prev_word_end];
    if matches!(
        prev_word,
        "struct" | "enum" | "union" | "trait" | "impl" | "mod" | "fn" | "use" | "for"
    ) {
        return None;
    }
    // Reject `use shapes::{ ... }` where `::` sits right before `{`.
    let mut pre_brace = open_brace;
    while pre_brace > 0 && bytes[pre_brace - 1].is_ascii_whitespace() {
        pre_brace -= 1;
    }
    if pre_brace >= 2 && bytes[pre_brace - 1] == b':' && bytes[pre_brace - 2] == b':' {
        return None;
    }

    // 4. Find matching `}` forward (bounded to 8 KiB) to collect existing fields and detect pattern context.
    let matched_close = crate::text_scan::find_matching_delim_byte(
        bytes, open_brace, b'{', b'}', false, true, 8193,
    );
    let has_closing_brace = matched_close.is_some_and(|pos| bytes.get(pos) == Some(&b'}'));
    let close_brace = matched_close
        .unwrap_or_else(|| src.floor_char_boundary((open_brace + 1 + 8192).min(bytes.len())));

    let after_close = src[close_brace.min(bytes.len())..]
        .strip_prefix('}')
        .unwrap_or("")
        .trim_start();
    let followed_by_pat_sep = trailing_tokens_indicate_pattern(after_close);
    let is_pattern = matches!(prev_word, "let" | "for" | "mut" | "ref") || followed_by_pat_sep;

    // 5. Collect existing field names at top-level depth inside `{ ... }` using `LexedStr`
    //    so strings, comments, `1 << 10`, and `a < b` never distort comma splitting!
    let body = src.get(open_brace + 1..close_brace).unwrap_or("");
    let mut existing_fields: FxHashSet<String> = FxHashSet::default();
    let mut has_dotdot = false;
    {
        let lexed = rsym_parser::LexedStr::new(rsym_parser::Edition::Edition2024, body);
        let mut depth_paren = 0i32;
        let mut depth_brack = 0i32;
        let mut depth_brace = 0i32;
        let mut entry_start = 0usize;
        let mut process_entry = |slice: &str| {
            let mut s = strip_leading_rust_attrs(slice).trim();
            // Strip leading `//` and `/* ... */` comments so commented fields aren't missed.
            loop {
                if let Some(rest) = s.strip_prefix("//") {
                    s = rest.find('\n').map_or("", |nl| rest[nl + 1..].trim_start());
                } else if let Some(rest) = s.strip_prefix("/*") {
                    s = rest
                        .find("*/")
                        .map_or("", |end| rest[end + 2..].trim_start());
                } else {
                    break;
                }
            }
            let mut s = strip_leading_rust_attrs(s).trim();
            if s.starts_with("..") {
                has_dotdot = true;
                return;
            }
            loop {
                if let Some(rest) = s
                    .strip_prefix("ref")
                    .filter(|r| r.starts_with(char::is_whitespace))
                {
                    s = rest.trim_start();
                } else if let Some(rest) = s
                    .strip_prefix("mut")
                    .filter(|r| r.starts_with(char::is_whitespace))
                {
                    s = rest.trim_start();
                } else {
                    break;
                }
            }
            let field_tok = s.split(':').next().unwrap_or(s).trim();
            let field_clean = strip_raw_ident(field_tok);
            if !field_clean.is_empty()
                && field_clean.chars().all(|c| c.is_alphanumeric() || c == '_')
            {
                existing_fields.insert(field_clean.to_owned());
            }
        };
        for i in 0..lexed.len() {
            use rsym_parser::SyntaxKind as SK;
            match lexed.kind(i) {
                SK::L_PAREN => depth_paren += 1,
                SK::R_PAREN => depth_paren = (depth_paren - 1).max(0),
                SK::L_BRACK => depth_brack += 1,
                SK::R_BRACK => depth_brack = (depth_brack - 1).max(0),
                SK::L_CURLY => depth_brace += 1,
                SK::R_CURLY => depth_brace = (depth_brace - 1).max(0),
                SK::COMMA if depth_paren == 0 && depth_brack == 0 && depth_brace == 0 => {
                    let r = lexed.text_range(i);
                    if entry_start < r.start {
                        process_entry(&body[entry_start..r.start]);
                    }
                    entry_start = r.end;
                }
                _ => {}
            }
        }
        if entry_start < body.len() {
            process_entry(&body[entry_start..]);
        }
    }

    Some(RecordFieldContext {
        path,
        is_global,
        is_pattern,
        existing_fields,
        open_brace,
        close_brace,
        has_closing_brace,
        has_dotdot,
    })
}

/// Detect an enclosing or immediately-following struct literal / struct pattern `{ ... }`
/// at ANY cursor offset inside it (used by the single-cursor "Fill struct fields" quick fix).
pub(crate) fn detect_record_context_anywhere(
    src: &str,
    byte_offset: usize,
) -> Option<RecordFieldContext> {
    let bytes = src.as_bytes();
    let off = byte_offset.min(bytes.len());
    // Case A: cursor sits right on the struct name before `{` (`Point| { ... }`).
    let mut fwd = off;
    while fwd < bytes.len()
        && (is_ident_byte(bytes[fwd]) || bytes[fwd] == b':' || bytes[fwd].is_ascii_whitespace())
    {
        fwd += 1;
    }
    if fwd < bytes.len()
        && bytes[fwd] == b'{'
        && let Some(ctx) = detect_record_field_context(src, fwd + 1)
    {
        return Some(ctx);
    }
    // Case B: walk backward to enclosing `{` within 8 KiB, then probe right after `{`.
    let floor = off.saturating_sub(8192);
    let mut i = off;
    let mut depth = 0i32;
    while i > floor {
        i -= 1;
        match bytes[i] {
            b'}' => depth += 1,
            b'{' => {
                if depth == 0 {
                    return detect_record_field_context(src, i + 1);
                }
                depth -= 1;
            }
            _ => {}
        }
    }
    None
}

impl NavEngine {
    /// Detect `Foo { thing, .$0 }` (single dot after `{` or `,` inside a struct literal) and
    /// emit `..Default::default()` (if `Foo: Default`) and `..` functional update completions.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_complete_record_functional_update(
        &self,
        from_crate: u16,
        from_mod: u32,
        inline_path: &[String],
        enclosing_item: Option<u32>,
        src: &str,
        dot_byte: u32,
        byte_offset: u32,
        overlay: Option<&DirtyOverlay>,
    ) -> Option<CompletionResult> {
        let dot = dot_byte as usize;
        let ctx = detect_record_field_context(src, dot)?;
        if ctx.is_pattern || ctx.has_dotdot {
            return None;
        }
        let segs: Vec<&str> = ctx.path.iter().map(String::as_str).collect();
        let resolved = self.resolver.resolve_path_with_overlay(
            from_crate,
            from_mod,
            inline_path,
            enclosing_item,
            &segs,
            ctx.is_global,
            0,
            overlay,
        );
        let mut target_gid = None;
        for gid in resolved {
            let u = self
                .resolver
                .unwrap_type_alias_with_overlay(gid, 0, overlay);
            if self
                .resolver
                .def_info(u, overlay)
                .is_some_and(|i| i.kind == DefKind::Struct)
            {
                target_gid = Some(u);
                break;
            }
        }
        let target_gid = target_gid?;
        let mut items = Vec::new();
        if self.type_implements_default(target_gid, overlay) {
            items.push(CompletionCandidate {
                label: "..Default::default()".to_owned(),
                kind: "field".to_owned(),
                detail: Some("..Default::default()".to_owned()),
                label_detail: None,
                insert_snippet: None,
                sort_tier: 0,
                def_id: None,
                needs_import: false,
                text_edit: Some(CompletionTextEdit {
                    byte_start: dot_byte,
                    byte_end: byte_offset,
                    new_text: "..Default::default()".to_owned(),
                    is_snippet: false,
                }),
            });
        }
        items.push(CompletionCandidate {
            label: "..".to_owned(),
            kind: "snippet".to_owned(),
            detail: Some("..".to_owned()),
            label_detail: None,
            insert_snippet: None,
            sort_tier: 1,
            def_id: None,
            needs_import: false,
            text_edit: Some(CompletionTextEdit {
                byte_start: dot_byte,
                byte_end: byte_offset,
                new_text: "..".to_owned(),
                is_snippet: false,
            }),
        });
        Some(CompletionResult {
            items,
            is_incomplete: false,
        })
    }

    /// Check whether a struct `target_gid` has an active `impl Default for Struct` (or `#[derive(Default)]`).
    pub(super) fn type_implements_default(
        &self,
        target_gid: GlobalDefId,
        overlay: Option<&DirtyOverlay>,
    ) -> bool {
        let Some(tinfo) = self.resolver.def_info(target_gid, overlay) else {
            return false;
        };
        let head = strip_raw_ident(&tinfo.name);
        if head.is_empty() {
            return false;
        }
        if let Some(ov) = overlay {
            for of in ov.all_files() {
                if of.crate_id != target_gid.crate_id {
                    continue;
                }
                for imp in &of.impls {
                    if !imp.is_inherent
                        && imp.self_type_head == head
                        && imp.trait_head.as_deref() == Some("Default")
                    {
                        return true;
                    }
                }
            }
        }
        let default_key = hash64_str("Default");
        for rec in self.world.impls_for_self_ty(hash64_str(head)) {
            if rec.trait_key == default_key
                && rec.crate_idx() == target_gid.crate_id
                && self.world.is_cfg_active(rec.crate_idx(), rec.cfg_id())
            {
                return true;
            }
        }
        false
    }

    /// Detect and complete missing fields inside a struct literal (`Point { | }`,
    /// `Point { x: 1, | }`) or struct pattern (`let Point { | } = p;`, `let Point { x: px, | } = p;`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_complete_record_fields(
        &self,
        from_crate: u16,
        from_mod: u32,
        inline_path: &[String],
        enclosing_item: Option<u32>,
        src: &str,
        prefix_start: u32,
        prefix: &str,
        allow_unstable: bool,
        attr_cache: &mut AttrCheckCache,
        overlay: Option<&DirtyOverlay>,
        limit: usize,
    ) -> Option<CompletionResult> {
        let ctx = detect_record_field_context(src, prefix_start as usize)?;
        let segs: Vec<&str> = ctx.path.iter().map(String::as_str).collect();
        let resolved = self.resolver.resolve_path_with_overlay(
            from_crate,
            from_mod,
            inline_path,
            enclosing_item,
            &segs,
            ctx.is_global,
            0,
            overlay,
        );
        let mut target_gid = None;
        let mut target_kind = DefKind::Struct;
        for gid in resolved {
            let unwrapped = self
                .resolver
                .unwrap_type_alias_with_overlay(gid, 0, overlay);
            if let Some(info) = self.resolver.def_info(unwrapped, overlay)
                && matches!(
                    info.kind,
                    DefKind::Struct | DefKind::Union | DefKind::Variant
                )
            {
                target_gid = Some(unwrapped);
                target_kind = info.kind;
                break;
            }
        }
        // Fallback for generic identity type aliases like `type Wrap<T> = T; Wrap::<X>::A { $0 }`:
        // extract turbofish type argument `<X>` before `::A` and resolve `X::A`!
        if target_gid.is_none()
            && ctx.path.len() >= 2
            && let Some(raw_head) = src
                .get(ctx.open_brace.saturating_sub(128)..ctx.open_brace)
                .map(str::trim_end)
            && let Some(lt) = raw_head.rfind("::<")
            && let Some(gt_rel) = raw_head[lt + 3..].find('>')
        {
            let inner_ty = raw_head[lt + 3..lt + 3 + gt_rel].trim();
            let after_gt = raw_head[lt + 3 + gt_rel + 1..].trim();
            if !inner_ty.is_empty() && after_gt.starts_with("::") {
                let mut alt_segs: Vec<String> = inner_ty
                    .split("::")
                    .map(|s| strip_raw_ident(s.trim()).to_owned())
                    .filter(|s| !s.is_empty())
                    .collect();
                for tail in after_gt.trim_start_matches("::").split("::") {
                    let s = strip_raw_ident(tail.trim());
                    if !s.is_empty() {
                        alt_segs.push(s.to_owned());
                    }
                }
                let alt_refs: Vec<&str> = alt_segs.iter().map(String::as_str).collect();
                for gid in self.resolver.resolve_path_with_overlay(
                    from_crate,
                    from_mod,
                    inline_path,
                    enclosing_item,
                    &alt_refs,
                    inner_ty.starts_with("::"),
                    0,
                    overlay,
                ) {
                    let unwrapped = self
                        .resolver
                        .unwrap_type_alias_with_overlay(gid, 0, overlay);
                    if let Some(info) = self.resolver.def_info(unwrapped, overlay)
                        && matches!(
                            info.kind,
                            DefKind::Struct | DefKind::Union | DefKind::Variant
                        )
                    {
                        target_gid = Some(unwrapped);
                        target_kind = info.kind;
                        break;
                    }
                }
            }
        }
        let target_gid = target_gid?;

        // A Rust `union` initializer can specify AT MOST ONE field (`Union { foo: 1, $0 }` -> empty).
        if target_kind == DefKind::Union && !ctx.existing_fields.is_empty() {
            return Some(CompletionResult::default());
        }

        // Collect all named `DefKind::Field` children of `target_gid`.
        let mut all_fields: Vec<(GlobalDefId, String, Visibility, String)> = Vec::new();
        for child in self.resolver.direct_children_fast(target_gid, overlay) {
            if let Some(fi) = self.resolver.def_info(child, overlay)
                && fi.kind == DefKind::Field
                && !fi.name.is_empty()
            {
                all_fields.push((child, fi.name, fi.vis, fi.signature));
            }
        }
        if all_fields.is_empty() {
            return None;
        }

        let (target_mod, target_inline): (u32, Vec<String>) =
            if crate::overlay::is_overlay_def(target_gid.local_def) {
                overlay
                    .and_then(|ov| ov.get_def(target_gid))
                    .map(|(of, odef)| (of.owning_mod, odef.inline_mod_path.clone()))
                    .unwrap_or((MOD_ROOT, Vec::new()))
            } else {
                let tm = self
                    .cache
                    .get_shard(target_gid.crate_id)
                    .map(|sh| Resolver::def_owner_mod_fast(&sh.view(), target_gid.local_def))
                    .unwrap_or(MOD_ROOT);
                (tm, Vec::new())
            };
        let mut items: Vec<CompletionCandidate> = Vec::new();
        let mut seen: FxHashSet<String> = FxHashSet::default();

        for (fgid, fname, fvis, fsig) in all_fields {
            if ctx.existing_fields.contains(&fname) {
                continue;
            }
            if attr_cache.is_hidden_or_unstable(
                self,
                from_crate,
                fgid,
                allow_unstable,
                overlay,
                false,
            ) {
                continue;
            }
            if !self.resolver.item_visible_from(
                from_crate,
                from_mod,
                inline_path,
                target_gid.crate_id,
                target_mod,
                &target_inline,
                fvis,
                None,
                (fvis == Visibility::PubIn).then_some(fsig.as_str()),
                overlay,
            ) {
                continue;
            }
            if !prefix_matches(&fname, prefix) || !seen.insert(fname.clone()) {
                continue;
            }
            let (label_detail, _) =
                completion_detail_and_snippet("field", &fname, &fsig, false, false);
            items.push(CompletionCandidate {
                label: fname,
                kind: "field".to_owned(),
                detail: label_detail.clone(),
                label_detail,
                insert_snippet: None,
                sort_tier: 0,
                def_id: Some(fgid),
                needs_import: false,
                text_edit: None,
            });
            if items.len() >= limit {
                break;
            }
        }

        if !ctx.is_pattern
            && !ctx.has_dotdot
            && prefix.is_empty()
            && target_kind == DefKind::Struct
            && self.type_implements_default(target_gid, overlay)
            && items.len() < limit
        {
            items.insert(
                0,
                make_candidate_parts(
                    "..Default::default()".to_owned(),
                    "field",
                    Some("..Default::default()".to_owned()),
                    None,
                    None,
                    0,
                    None,
                ),
            );
        }

        if ctx.is_pattern {
            let prefix_is_existing = !prefix.is_empty() && ctx.existing_fields.contains(prefix);
            for kw in ["ref", "mut"] {
                if (prefix_matches(kw, prefix) || prefix_is_existing) && items.len() < limit {
                    items.push(make_candidate(
                        kw.to_owned(),
                        "keyword",
                        None,
                        None,
                        1,
                        None,
                    ));
                }
            }
        }

        Some(CompletionResult {
            items,
            is_incomplete: false,
        })
    }
}
