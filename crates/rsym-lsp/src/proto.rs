//! Minimal, zero-bloat LSP 3.17 protocol types & URI / UTF-16 range conversion helpers.

use std::fs;
use std::path::{Path, PathBuf};

use rsym_resolve::{CompletionResult, Location as NavLocation, OutlineNode, SignatureHelpInfo};
use rsym_store::{LineIndex, strip_windows_verbatim};
use serde::{Deserialize, Serialize};
use url::Url;

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub struct Position {
    pub line: u32,
    pub character: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct Range {
    pub start: Position,
    pub end: Position,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LspLocation {
    pub uri: String,
    pub range: Range,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LspLocationLink {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub origin_selection_range: Option<Range>,
    pub target_uri: String,
    pub target_range: Range,
    pub target_selection_range: Range,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TextDocumentIdentifier {
    pub uri: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TextDocumentOnlyParams {
    pub text_document: TextDocumentIdentifier,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PositionsParams {
    pub text_document: TextDocumentIdentifier,
    pub positions: Vec<Position>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OptionalPositionParams {
    pub text_document: TextDocumentIdentifier,
    #[serde(default)]
    pub position: Option<Position>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct FoldingRange {
    pub start_line: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub start_character: Option<u32>,
    pub end_line: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub end_character: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kind: Option<&'static str>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SelectionRange {
    pub range: Range,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent: Option<Box<SelectionRange>>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TextDocumentPositionParams {
    pub text_document: TextDocumentIdentifier,
    pub position: Position,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum HoverPosition {
    Position(Position),
    Range(Range),
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HoverParams {
    pub text_document: TextDocumentIdentifier,
    pub position: HoverPosition,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RenameParams {
    pub text_document: TextDocumentIdentifier,
    pub position: Position,
    pub new_name: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct PrepareRenameResult {
    pub range: Range,
    pub placeholder: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TextEdit {
    pub range: Range,
    pub new_text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InsertReplaceEdit {
    pub new_text: String,
    pub insert: Range,
    pub replace: Range,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum CompletionItemTextEdit {
    Edit(TextEdit),
    InsertReplace(InsertReplaceEdit),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OptionalVersionedTextDocumentIdentifier {
    pub uri: String,
    pub version: Option<i32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TextDocumentEdit {
    pub text_document: OptionalVersionedTextDocumentIdentifier,
    pub edits: Vec<TextEdit>,
}

#[derive(Debug, Clone, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct WorkspaceEdit {
    #[serde(skip_serializing_if = "std::collections::HashMap::is_empty")]
    pub changes: std::collections::HashMap<String, Vec<TextEdit>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub document_changes: Option<Vec<TextDocumentEdit>>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TextDocumentItem {
    pub uri: String,
    #[serde(default)]
    pub version: Option<i32>,
    pub text: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VersionedTextDocumentIdentifier {
    pub uri: String,
    #[serde(default)]
    pub version: Option<i32>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DidOpenTextDocumentParams {
    pub text_document: TextDocumentItem,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TextDocumentContentChangeEvent {
    #[serde(default)]
    pub range: Option<Range>,
    pub text: String,
}

/// Apply an LSP `TextDocumentContentChangeEvent` (either incremental UTF-16 `range` replacement
/// or full-document sync when `range` is `None`) to `doc`.
pub fn apply_content_change(doc: &str, change: &TextDocumentContentChangeEvent) -> String {
    let Some(range) = change.range else {
        return change.text.clone();
    };
    let (start, end) = utf16_range_to_clamped_bytes(doc, range);
    let mut out = String::with_capacity(doc.len().saturating_sub(end - start) + change.text.len());
    out.push_str(&doc[..start]);
    out.push_str(&change.text);
    out.push_str(&doc[end..]);
    out
}

/// Apply an incremental or full-document LSP content change directly to `doc` in-place.
pub fn apply_content_change_in_place(doc: &mut String, change: TextDocumentContentChangeEvent) {
    let Some(range) = change.range else {
        *doc = change.text;
        return;
    };
    let (start, end) = utf16_range_to_clamped_bytes(doc, range);
    doc.replace_range(start..end, &change.text);
}

/// Apply a batch of LSP `TextDocumentContentChangeEvent`s without cloning `initial` up front
/// and without allocating a full-file `LineIndex`.
pub fn apply_content_changes(
    initial: Option<&str>,
    changes: Vec<TextDocumentContentChangeEvent>,
) -> String {
    if changes.is_empty() {
        return initial.unwrap_or("").to_owned();
    }
    if let Some(last_full_idx) = changes.iter().rposition(|c| c.range.is_none()) {
        let mut iter = changes.into_iter().skip(last_full_idx);
        let mut buf = iter.next().map(|c| c.text).unwrap_or_default();
        for change in iter {
            apply_content_change_in_place(&mut buf, change);
        }
        return buf;
    }
    let mut iter = changes.into_iter();
    let first = iter.next().expect("non-empty changes");
    let mut buf = apply_content_change(initial.unwrap_or(""), &first);
    for change in iter {
        apply_content_change_in_place(&mut buf, change);
    }
    buf
}

fn utf16_col_in_line(line_slice: &str, line_start: usize, utf16_col: u32) -> usize {
    let trimmed = line_slice.trim_end_matches(['\r', '\n']);
    if trimmed.is_ascii() {
        return line_start + (utf16_col as usize).min(trimmed.len());
    }
    let mut cur_utf16 = 0u32;
    for (byte_i, ch) in trimmed.char_indices() {
        if cur_utf16 >= utf16_col {
            return line_start + byte_i;
        }
        cur_utf16 += ch.len_utf16() as u32;
    }
    line_start + trimmed.len()
}

/// Resolve both endpoints of an LSP UTF-16 `Range` into clamped UTF-8 byte offsets in `doc`.
pub fn utf16_range_to_byte_offsets(doc: &str, range: Range) -> (usize, usize) {
    utf16_range_to_clamped_bytes(doc, range)
}

/// Resolve both endpoints of an LSP UTF-16 `Range` in a single zero-allocation forward scan
/// that stops as soon as `max(start.line, end.line)` is reached.
fn utf16_range_to_clamped_bytes(doc: &str, range: Range) -> (usize, usize) {
    let max_line = range.start.line.max(range.end.line);
    let bytes = doc.as_bytes();
    let mut start_off: Option<usize> = None;
    let mut end_off: Option<usize> = None;
    let mut cur_line = 0u32;
    let mut line_start = 0usize;

    loop {
        let line_end = match bytes[line_start..].iter().position(|&b| b == b'\n') {
            Some(rel) => line_start + rel + 1,
            None => doc.len(),
        };
        if cur_line == range.start.line {
            start_off = Some(utf16_col_in_line(
                &doc[line_start..line_end],
                line_start,
                range.start.character,
            ));
        }
        if cur_line == range.end.line {
            end_off = Some(utf16_col_in_line(
                &doc[line_start..line_end],
                line_start,
                range.end.character,
            ));
        }
        if cur_line >= max_line || line_end == doc.len() {
            break;
        }
        cur_line += 1;
        line_start = line_end;
    }

    let start = start_off.unwrap_or(doc.len()).min(doc.len());
    let end = end_off.unwrap_or(doc.len()).min(doc.len()).max(start);
    (start, end)
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DidChangeTextDocumentParams {
    pub text_document: VersionedTextDocumentIdentifier,
    pub content_changes: Vec<TextDocumentContentChangeEvent>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DidSaveTextDocumentParams {
    pub text_document: TextDocumentIdentifier,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DidCloseTextDocumentParams {
    pub text_document: TextDocumentIdentifier,
}

#[derive(Debug, Clone, Deserialize)]
pub struct FileEvent {
    pub uri: String,
    #[serde(default)]
    pub r#type: u8,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DidChangeWatchedFilesParams {
    pub changes: Vec<FileEvent>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CancelParams {
    pub id: lsp_server::RequestId,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DocumentSymbolParams {
    pub text_document: TextDocumentIdentifier,
}

#[derive(Debug, Clone, Deserialize)]
pub struct WorkspaceSymbolParams {
    pub query: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ReferenceContext {
    #[serde(default)]
    pub include_declaration: bool,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ReferenceParams {
    pub text_document: TextDocumentIdentifier,
    pub position: Position,
    #[serde(default)]
    pub context: Option<ReferenceContext>,
}

#[derive(Debug, Clone, Serialize)]
pub struct MarkupContent {
    pub kind: &'static str,
    pub value: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct Hover {
    pub contents: MarkupContent,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub range: Option<Range>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ParameterInformation {
    /// `[start, end]` UTF-16 offsets inside `SignatureInformation.label` (LSP 3.17).
    pub label: [u32; 2],
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SignatureInformation {
    pub label: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub documentation: Option<MarkupContent>,
    pub parameters: Vec<ParameterInformation>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_parameter: Option<u32>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SignatureHelp {
    pub signatures: Vec<SignatureInformation>,
    pub active_signature: u32,
    pub active_parameter: u32,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CompletionItemLabelDetails {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

#[inline]
fn is_false(v: &bool) -> bool {
    !*v
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CompletionItemData {
    pub world_gen: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub overlay_gen: Option<u64>,
    pub doc_version: u64,
    pub source_uri: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub byte_offset: Option<u32>,
    pub crate_id: u16,
    pub local_def: u32,
    pub expected_kind: &'static str,
    #[serde(skip_serializing_if = "is_false")]
    pub needs_import: bool,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CompletionItem {
    pub label: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label_details: Option<CompletionItemLabelDetails>,
    pub kind: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sort_text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub filter_text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub insert_text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub insert_text_format: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text_edit: Option<CompletionItemTextEdit>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub additional_text_edits: Option<Vec<TextEdit>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<CompletionItemData>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CompletionList {
    pub is_incomplete: bool,
    pub items: Vec<CompletionItem>,
}

/// Standard LSP 3.17 `CompletionItemKind` numeric values.
pub fn def_kind_to_completion_kind(kind: &str) -> u32 {
    match kind {
        "method" => 2,                             // Method
        "fn" => 3,                                 // Function
        "field" => 5,                              // Field
        "local" => 6,                              // Variable
        "trait" => 8,                              // Interface
        "mod" | "crate" => 9,                      // Module
        "enum" => 13,                              // Enum
        "keyword" => 14,                           // Keyword
        "variant" => 20,                           // EnumMember
        "const" | "static" => 21,                  // Constant
        "struct" | "union" => 22,                  // Struct
        "type" => 25,                              // TypeParameter
        "macro_rules" | "macro" | "snippet" => 15, // Snippet
        _ => 1,                                    // Text
    }
}

/// Convert a lightweight Phase 1 `CompletionResult` into an LSP 3.17 `CompletionList`.
#[allow(clippy::too_many_arguments)]
pub fn completion_result_to_lsp(
    res: CompletionResult,
    world_gen: u64,
    overlay_gen: u64,
    doc_version: u64,
    source_uri: &str,
    byte_offset: u32,
    snippet_support: bool,
    label_details_support: bool,
    insert_replace_support: bool,
    doc_line_idx: Option<(&str, &LineIndex)>,
) -> CompletionList {
    let ident_span = doc_line_idx.map(|(text, lidx)| {
        let (id_s, cur_b, id_e) = rsym_resolve::ident_span_at(text, byte_offset);
        let (sl, sc) = lidx.utf16_line_col(text, id_s);
        let (cl, cc) = lidx.utf16_line_col(text, cur_b);
        let (el, ec) = lidx.utf16_line_col(text, id_e);
        let insert_range = Range {
            start: Position {
                line: sl,
                character: sc,
            },
            end: Position {
                line: cl,
                character: cc,
            },
        };
        let replace_range = Range {
            start: Position {
                line: sl,
                character: sc,
            },
            end: Position {
                line: el,
                character: ec,
            },
        };
        (id_s, cur_b, id_e, insert_range, replace_range)
    });
    let mid_ident = ident_span.as_ref().is_some_and(|(_, c, e, _, _)| *e > *c);

    let items: Vec<CompletionItem> = res
        .items
        .into_iter()
        .enumerate()
        .map(|(idx, c)| {
            // Normalize display `"method"` to underlying `DefKind::Fn` (`"fn"`) for strict
            // `completionItem/resolve` identity verification while preserving Method kind (2).
            let canonical_expected_kind: &'static str = match c.kind.as_str() {
                "method" | "fn" => "fn",
                "field" => "field",
                "local" => "local",
                "trait" => "trait",
                "mod" => "mod",
                "crate" => "crate",
                "enum" => "enum",
                "variant" => "variant",
                "const" => "const",
                "static" => "static",
                "struct" => "struct",
                "union" => "union",
                "type" => "type",
                "macro_rules" => "macro_rules",
                "macro" => "macro",
                "keyword" => "keyword",
                "snippet" => "snippet",
                _ => "",
            };
            let data = c.def_id.map(|gid| CompletionItemData {
                world_gen,
                overlay_gen: rsym_resolve::is_overlay_def(gid.local_def).then_some(overlay_gen),
                doc_version,
                source_uri: source_uri.to_owned(),
                byte_offset: c.needs_import.then_some(byte_offset),
                crate_id: gid.crate_id,
                local_def: gid.local_def,
                expected_kind: canonical_expected_kind,
                needs_import: c.needs_import,
            });
            let label_details = if label_details_support {
                c.label_detail.map(|desc| CompletionItemLabelDetails {
                    detail: None,
                    description: Some(desc),
                })
            } else {
                None
            };
            let mut is_snippet_edit = c.text_edit.as_ref().is_some_and(|te| te.is_snippet);
            let text_edit = if let Some(te) = c.text_edit {
                doc_line_idx.map(|(text, lidx)| {
                    let new_text = if te.is_snippet && !snippet_support {
                        strip_lsp_snippet_placeholders(&te.new_text)
                    } else {
                        te.new_text
                    };
                    if insert_replace_support
                        && let Some((id_s, _, id_e, ref ins_r, ref rep_r)) = ident_span
                        && te.byte_start == id_s
                        && te.byte_end == id_e
                    {
                        CompletionItemTextEdit::InsertReplace(InsertReplaceEdit {
                            new_text,
                            insert: *ins_r,
                            replace: *rep_r,
                        })
                    } else {
                        CompletionItemTextEdit::Edit(TextEdit {
                            range: byte_range_to_lsp(text, lidx, te.byte_start, te.byte_end),
                            new_text,
                        })
                    }
                })
            } else if mid_ident && let Some((_, _, _, ref ins_r, ref rep_r)) = ident_span {
                let new_text = if snippet_support && let Some(ref snip) = c.insert_snippet {
                    is_snippet_edit = true;
                    snip.clone()
                } else {
                    c.label.clone()
                };
                Some(if insert_replace_support {
                    CompletionItemTextEdit::InsertReplace(InsertReplaceEdit {
                        new_text,
                        insert: *ins_r,
                        replace: *rep_r,
                    })
                } else {
                    CompletionItemTextEdit::Edit(TextEdit {
                        range: *rep_r,
                        new_text,
                    })
                })
            } else {
                None
            };
            let chained_filter = c
                .label
                .strip_prefix("await.")
                .or_else(|| c.label.strip_prefix("iter()."))
                .or_else(|| c.label.strip_prefix("into_iter()."))
                .map(str::to_owned);
            let (insert_text, insert_text_format, filter_text) = if text_edit.is_some() {
                let fmt = if is_snippet_edit && snippet_support {
                    Some(2u8)
                } else {
                    None
                };
                (None, fmt, chained_filter.or_else(|| Some(c.label.clone())))
            } else if snippet_support && let Some(snip) = c.insert_snippet {
                (
                    Some(snip),
                    Some(2u8),
                    chained_filter.or_else(|| Some(c.label.clone())),
                )
            } else {
                (None, None, chained_filter)
            };
            CompletionItem {
                label: c.label,
                label_details,
                kind: def_kind_to_completion_kind(&c.kind),
                detail: c.detail,
                sort_text: Some(format!("{:01}_{:04}", c.sort_tier, idx)),
                filter_text,
                insert_text,
                insert_text_format,
                text_edit,
                additional_text_edits: None,
                data,
            }
        })
        .collect();
    CompletionList {
        is_incomplete: res.is_incomplete,
        items,
    }
}

fn strip_lsp_snippet_placeholders(snippet: &str) -> String {
    let mut out = String::with_capacity(snippet.len());
    let bytes = snippet.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            out.push(bytes[i + 1] as char);
            i += 2;
            continue;
        }
        if bytes[i] == b'$' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'{' {
                // `${1:name}` -> `name`
                if let Some(close) = snippet[i + 2..].find('}') {
                    let inner = &snippet[i + 2..i + 2 + close];
                    if let Some((_, default_txt)) = inner.split_once(':') {
                        out.push_str(default_txt);
                    }
                    i = i + 2 + close + 1;
                    continue;
                }
            } else if i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit() {
                i += 2;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                continue;
            }
        }
        if let Some(ch) = snippet[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    out
}

fn str_byte_to_utf16(s: &str, byte_off: u32) -> u32 {
    let clamped = (byte_off as usize).min(s.len());
    let safe = s.floor_char_boundary(clamped);
    s[..safe].encode_utf16().count() as u32
}

/// Convert `rsym_resolve::SignatureHelpInfo` into an LSP 3.17 `SignatureHelp` payload.
pub fn signature_help_to_lsp(info: SignatureHelpInfo) -> SignatureHelp {
    let parameters: Vec<ParameterInformation> = info
        .parameters
        .iter()
        .map(|p| ParameterInformation {
            label: [
                str_byte_to_utf16(&info.label, p.byte_start),
                str_byte_to_utf16(&info.label, p.byte_end),
            ],
        })
        .collect();
    let documentation = info.doc.map(|value| MarkupContent {
        kind: "markdown",
        value,
    });
    let active_parameter = info.active_parameter;
    SignatureHelp {
        signatures: vec![SignatureInformation {
            label: info.label,
            documentation,
            parameters,
            active_parameter: Some(active_parameter),
        }],
        active_signature: 0,
        active_parameter,
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct DocumentHighlight {
    pub range: Range,
    pub kind: u8,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InlayHintParams {
    pub text_document: TextDocumentIdentifier,
    pub range: Range,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InlayHintLabelPart {
    pub value: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub location: Option<LspLocation>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum InlayHintLabel {
    Text(String),
    Parts(Vec<InlayHintLabelPart>),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InlayHint {
    pub position: Position,
    pub label: InlayHintLabel,
    pub kind: u8,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub padding_left: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub padding_right: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DocumentSymbol {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    pub kind: u32,
    pub range: Range,
    pub selection_range: Range,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub children: Vec<DocumentSymbol>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SymbolInformation {
    pub name: String,
    pub kind: u32,
    pub location: LspLocation,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub container_name: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CallHierarchyItem {
    pub name: String,
    pub kind: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    pub uri: String,
    pub range: Range,
    pub selection_range: Range,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CallHierarchyIncomingCallsParams {
    pub item: CallHierarchyItem,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CallHierarchyIncomingCall {
    pub from: CallHierarchyItem,
    pub from_ranges: Vec<Range>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CallHierarchyOutgoingCallsParams {
    pub item: CallHierarchyItem,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CallHierarchyOutgoingCall {
    pub to: CallHierarchyItem,
    pub from_ranges: Vec<Range>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DiagnosticRelatedInformation {
    pub location: LspLocation,
    pub message: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Diagnostic {
    pub range: Range,
    pub severity: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
    pub source: &'static str,
    pub message: String,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub related_information: Vec<DiagnosticRelatedInformation>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CodeActionContext {
    #[serde(default)]
    pub only: Option<Vec<String>>,
    #[serde(default)]
    pub trigger_kind: Option<u32>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CodeActionParams {
    pub text_document: TextDocumentIdentifier,
    pub range: Range,
    #[serde(default)]
    pub context: Option<CodeActionContext>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CodeAction {
    pub title: String,
    pub kind: &'static str,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub is_preferred: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub edit: Option<WorkspaceEdit>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LspCommand {
    pub title: String,
    pub command: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub arguments: Vec<serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CodeLens {
    pub range: Range,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub command: Option<LspCommand>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Serialize)]
pub struct PublishDiagnosticsParams {
    pub uri: String,
    pub diagnostics: Vec<Diagnostic>,
}

/// Standard LSP 3.17 `SymbolKind` numeric values.
pub fn def_kind_to_lsp_symbol_kind(kind: &str) -> u32 {
    match kind {
        "mod" => 2,      // Module
        "struct" => 23,  // Struct
        "enum" => 10,    // Enum
        "union" => 23,   // Struct
        "trait" => 11,   // Interface
        "fn" => 12,      // Function
        "const" => 14,   // Constant
        "static" => 13,  // Variable
        "type" => 26,    // TypeParameter / TypeAlias
        "field" => 8,    // Field
        "variant" => 22, // EnumMember
        "impl" => 5,     // Class
        "macro_rules" | "macro" => 12,
        _ => 13,
    }
}

pub fn path_to_uri(path: &Path) -> Option<String> {
    let abs = if path.is_absolute() {
        strip_windows_verbatim(path.to_path_buf())
    } else {
        strip_windows_verbatim(std::env::current_dir().ok()?.join(path))
    };
    Url::from_file_path(&abs).ok().map(|u| u.to_string())
}

pub fn uri_to_path(uri: &str) -> Option<PathBuf> {
    Url::parse(uri)
        .ok()?
        .to_file_path()
        .ok()
        .map(strip_windows_verbatim)
}

#[inline]
pub(crate) fn byte_range_to_lsp(src: &str, idx: &LineIndex, start: u32, end: u32) -> Range {
    let (sl, sc) = idx.utf16_line_col(src, start);
    let (el, ec) = idx.utf16_line_col(src, end);
    Range {
        start: Position {
            line: sl,
            character: sc,
        },
        end: Position {
            line: el,
            character: ec,
        },
    }
}

/// Convert a `rsym-resolve` byte-addressed `Location` into an exact UTF-16 `LspLocation`,
/// using `src_override` when the target file is an open unsaved editor buffer.
pub fn nav_location_to_lsp_with_src(
    loc: &NavLocation,
    src_override: Option<&str>,
) -> Option<LspLocation> {
    let path = Path::new(&loc.file);
    let uri = path_to_uri(path)?;
    let owned;
    let src_opt: Option<&str> = match src_override {
        Some(s) => Some(s),
        None => match fs::read_to_string(path) {
            Ok(s) => {
                owned = s;
                Some(&owned)
            }
            Err(_) => None,
        },
    };
    let range = if let Some(src) = src_opt {
        let idx = LineIndex::new(src);
        let end_byte = loc.byte_start.saturating_add(loc.byte_len);
        byte_range_to_lsp(src, &idx, loc.byte_start, end_byte)
    } else {
        Range {
            start: Position {
                line: loc.line.saturating_sub(1),
                character: loc.col.saturating_sub(1),
            },
            end: Position {
                line: loc.end_line.saturating_sub(1),
                character: loc.end_col.saturating_sub(1),
            },
        }
    };
    Some(LspLocation { uri, range })
}

/// Normalize `range` so `range.start <= range.end`, and clamp `selection_range` so LSP 3.17's
/// strict containment invariant `range.start <= selection_range.start <= selection_range.end <= range.end`
/// holds unconditionally.
pub fn clamp_selection_range(range: Range, selection_range: Range) -> (Range, Range) {
    let range = Range {
        start: range.start,
        end: range.end.max(range.start),
    };
    let sel_start = selection_range.start.clamp(range.start, range.end);
    let sel_end = selection_range.end.clamp(sel_start, range.end);
    (
        range,
        Range {
            start: sel_start,
            end: sel_end,
        },
    )
}

fn utf16_pos_at_byte(src: &str, idx: &LineIndex, byte_offset: u32) -> Position {
    let clamped = (byte_offset as usize).min(src.len());
    let safe = src.floor_char_boundary(clamped) as u32;
    let (line, character) = idx.utf16_line_col(src, safe);
    Position { line, character }
}

/// Convert a `rsym-resolve` `OutlineNode` tree into an LSP 3.17 `DocumentSymbol` hierarchy
/// without source text (fallback mode using UTF-16 name width and strict range containment).
pub fn outline_to_document_symbol(node: &OutlineNode) -> DocumentSymbol {
    outline_to_document_symbol_with_src(node, None, None)
}

fn compute_outline_ranges(
    node: &OutlineNode,
    src: Option<&str>,
    line_idx: Option<&LineIndex>,
) -> (Range, Range) {
    let (raw_range, raw_selection_range) = if let (Some(src), Some(idx)) = (src, line_idx)
        && node.span_end > node.span_start
        && (node.span_end as usize) <= src.len()
    {
        let range = Range {
            start: utf16_pos_at_byte(src, idx, node.span_start),
            end: utf16_pos_at_byte(src, idx, node.span_end),
        };
        let name_end = node.name_start.saturating_add(node.name_len);
        let selection_range =
            if node.name_len > 0 && node.name_start >= node.span_start && name_end <= node.span_end
            {
                Range {
                    start: utf16_pos_at_byte(src, idx, node.name_start),
                    end: utf16_pos_at_byte(src, idx, name_end),
                }
            } else {
                let line_end = idx
                    .offset_from_utf16(src, range.start.line, u32::MAX)
                    .map(|off| utf16_pos_at_byte(src, idx, off))
                    .unwrap_or(range.start);
                Range {
                    start: range.start,
                    end: line_end.min(range.end),
                }
            };
        (range, selection_range)
    } else {
        let start_line = node.line.saturating_sub(1);
        let end_line = node.end_line.saturating_sub(1).max(start_line);
        let name_width = node.name.encode_utf16().count() as u32;
        let range = Range {
            start: Position {
                line: start_line,
                character: 0,
            },
            end: Position {
                line: end_line,
                character: if start_line == end_line {
                    name_width
                } else {
                    0
                },
            },
        };
        let selection_range = Range {
            start: Position {
                line: start_line,
                character: 0,
            },
            end: Position {
                line: start_line,
                character: name_width,
            },
        };
        (range, selection_range)
    };
    clamp_selection_range(raw_range, raw_selection_range)
}

/// Convert a `rsym-resolve` `OutlineNode` tree into an LSP 3.17 `DocumentSymbol` hierarchy,
/// computing exact UTF-16 `range` and `selection_range` when `src` and `line_idx` are provided.
///
/// Guarantees `range.start <= selection_range.start <= selection_range.end <= range.end`
/// unconditionally on every returned symbol and child.
pub fn outline_to_document_symbol_with_src(
    node: &OutlineNode,
    src: Option<&str>,
    line_idx: Option<&LineIndex>,
) -> DocumentSymbol {
    let name = if node.name.is_empty() {
        "<unnamed>".to_owned()
    } else {
        node.name.clone()
    };
    let (range, selection_range) = compute_outline_ranges(node, src, line_idx);

    DocumentSymbol {
        name,
        detail: (!node.signature.is_empty()).then(|| node.signature.clone()),
        kind: def_kind_to_lsp_symbol_kind(&node.kind),
        range,
        selection_range,
        children: node
            .children
            .iter()
            .map(|c| outline_to_document_symbol_with_src(c, src, line_idx))
            .collect(),
    }
}

/// Owned variant of [`outline_to_document_symbol_with_src`] that moves `name`, `signature`, and
/// `children` out of `node` without cloning strings per outline node.
pub fn outline_into_document_symbol_with_src(
    node: OutlineNode,
    src: Option<&str>,
    line_idx: Option<&LineIndex>,
) -> DocumentSymbol {
    let (range, selection_range) = compute_outline_ranges(&node, src, line_idx);
    let kind = def_kind_to_lsp_symbol_kind(&node.kind);
    let name = if node.name.is_empty() {
        "<unnamed>".to_owned()
    } else {
        node.name
    };
    let detail = (!node.signature.is_empty()).then_some(node.signature);
    let children = node
        .children
        .into_iter()
        .map(|c| outline_into_document_symbol_with_src(c, src, line_idx))
        .collect();

    DocumentSymbol {
        name,
        detail,
        kind,
        range,
        selection_range,
        children,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_strict_containment(sym: &DocumentSymbol) {
        assert!(!sym.name.is_empty(), "symbol name must be non-empty");
        assert!(
            sym.range.start <= sym.selection_range.start,
            "selection_range.start {:?} before range.start {:?} for `{}`",
            sym.selection_range.start,
            sym.range.start,
            sym.name
        );
        assert!(
            sym.selection_range.start <= sym.selection_range.end,
            "selection_range inverted {:?}..{:?} for `{}`",
            sym.selection_range.start,
            sym.selection_range.end,
            sym.name
        );
        assert!(
            sym.selection_range.end <= sym.range.end,
            "selection_range.end {:?} exceeds range.end {:?} for `{}`",
            sym.selection_range.end,
            sym.range.end,
            sym.name
        );
        for child in &sym.children {
            assert_strict_containment(child);
        }
    }

    #[test]
    fn outline_document_symbol_exact_utf16_ranges_and_containment() {
        let src = concat!(
            "pub mod helper;\n",
            "pub type Alias = u32;\n",
            "pub fn 计算() -> usize { 42 }\n",
            "/* 🦀 */ pub fn 计数() {}\n",
            "pub struct User {\n",
            "    pub name: String,\n",
            "    pub age: u32,\n",
            "}\n",
            "impl User {\n",
            "    pub fn new(name: String) -> Self {\n",
            "        Self { name, age: 0 }\n",
            "    }\n",
            "}\n",
        );
        let nodes = rsym_resolve::outline_source(src, false);
        let line_idx = LineIndex::new(src);
        let syms: Vec<DocumentSymbol> = nodes
            .iter()
            .map(|n| outline_to_document_symbol_with_src(n, Some(src), Some(&line_idx)))
            .collect();

        assert!(
            syms.len() >= 6,
            "expected all top-level items, got {syms:?}"
        );
        for sym in &syms {
            assert_strict_containment(sym);
        }

        // Single-line `pub mod helper;` -> full range (0,0)..(0,15), selection on `helper` (0,8)..(0,14).
        let mod_sym = syms.iter().find(|s| s.name == "helper").unwrap();
        assert_eq!(
            mod_sym.range,
            Range {
                start: Position {
                    line: 0,
                    character: 0
                },
                end: Position {
                    line: 0,
                    character: 15
                },
            }
        );
        assert_eq!(
            mod_sym.selection_range,
            Range {
                start: Position {
                    line: 0,
                    character: 8
                },
                end: Position {
                    line: 0,
                    character: 14
                },
            }
        );

        // Single-line Unicode `pub fn 计算() -> usize { 42 }`: `计算` is 6 UTF-8 bytes, 2 UTF-16 code units.
        let calc_sym = syms.iter().find(|s| s.name == "计算").unwrap();
        assert_eq!(
            calc_sym.selection_range,
            Range {
                start: Position {
                    line: 2,
                    character: 7
                },
                end: Position {
                    line: 2,
                    character: 9
                },
            }
        );
        assert_eq!(
            calc_sym.range,
            Range {
                start: Position {
                    line: 2,
                    character: 0
                },
                end: Position {
                    line: 2,
                    character: 27
                },
            }
        );

        // Non-BMP emoji before item on same line: `/* 🦀 */ ` is 9 UTF-16 units (`🦀` = 2 units).
        let count_sym = syms.iter().find(|s| s.name == "计数").unwrap();
        assert_eq!(
            count_sym.range,
            Range {
                start: Position {
                    line: 3,
                    character: 9
                },
                end: Position {
                    line: 3,
                    character: 23
                },
            }
        );
        assert_eq!(
            count_sym.selection_range,
            Range {
                start: Position {
                    line: 3,
                    character: 16
                },
                end: Position {
                    line: 3,
                    character: 18
                },
            }
        );

        // Multi-line struct with single-line fields.
        let user_sym = syms
            .iter()
            .find(|s| s.name == "User" && s.kind == 23)
            .unwrap();
        assert_eq!(
            user_sym.selection_range,
            Range {
                start: Position {
                    line: 4,
                    character: 11
                },
                end: Position {
                    line: 4,
                    character: 15
                },
            }
        );
        let field_name = user_sym.children.iter().find(|c| c.name == "name").unwrap();
        assert_eq!(
            field_name.selection_range,
            Range {
                start: Position {
                    line: 5,
                    character: 8
                },
                end: Position {
                    line: 5,
                    character: 12
                },
            }
        );

        // Multi-line `impl User` (name_len == 0 -> header line selection) + child method `new`.
        let impl_sym = syms.iter().find(|s| s.kind == 5).unwrap();
        assert_eq!(
            impl_sym.range,
            Range {
                start: Position {
                    line: 8,
                    character: 0
                },
                end: Position {
                    line: 12,
                    character: 1
                },
            }
        );
        assert_eq!(
            impl_sym.selection_range,
            Range {
                start: Position {
                    line: 8,
                    character: 0
                },
                end: Position {
                    line: 8,
                    character: 11
                },
            }
        );
        let new_sym = impl_sym.children.iter().find(|c| c.name == "new").unwrap();
        assert_eq!(
            new_sym.selection_range,
            Range {
                start: Position {
                    line: 9,
                    character: 11
                },
                end: Position {
                    line: 9,
                    character: 14
                },
            }
        );
    }

    #[test]
    fn outline_document_symbol_fallback_without_src_and_degenerate_spans() {
        // Single-line item fallback: range.end.character == UTF-16 name width.
        let single_ascii = OutlineNode {
            name: "helper".to_owned(),
            kind: "mod".to_owned(),
            visibility: "pub".to_owned(),
            signature: "pub mod helper".to_owned(),
            line: 1,
            end_line: 1,
            ..Default::default()
        };
        let sym_ascii = outline_to_document_symbol(&single_ascii);
        assert_strict_containment(&sym_ascii);
        assert_eq!(sym_ascii.range.end.character, 6);
        assert_eq!(sym_ascii.selection_range.end.character, 6);

        // Single-line Unicode fallback: `计算` is 2 UTF-16 code units (not 6 UTF-8 bytes!).
        let single_unicode = OutlineNode {
            name: "计算".to_owned(),
            kind: "fn".to_owned(),
            visibility: "pub".to_owned(),
            signature: "pub fn 计算()".to_owned(),
            line: 3,
            end_line: 3,
            ..Default::default()
        };
        let sym_uni = outline_to_document_symbol(&single_unicode);
        assert_strict_containment(&sym_uni);
        assert_eq!(
            sym_uni.range,
            Range {
                start: Position {
                    line: 2,
                    character: 0
                },
                end: Position {
                    line: 2,
                    character: 2
                },
            }
        );
        assert_eq!(sym_uni.selection_range, sym_uni.range);

        // Multi-line fallback: range.end = (end_line-1, 0), selection_range strictly contained.
        let multi = OutlineNode {
            name: "User".to_owned(),
            kind: "struct".to_owned(),
            visibility: "pub".to_owned(),
            signature: "pub struct User".to_owned(),
            line: 5,
            end_line: 9,
            ..Default::default()
        };
        let sym_multi = outline_to_document_symbol(&multi);
        assert_strict_containment(&sym_multi);
        assert_eq!(
            sym_multi.range,
            Range {
                start: Position {
                    line: 4,
                    character: 0
                },
                end: Position {
                    line: 8,
                    character: 0
                },
            }
        );
        assert_eq!(
            sym_multi.selection_range,
            Range {
                start: Position {
                    line: 4,
                    character: 0
                },
                end: Position {
                    line: 4,
                    character: 4
                },
            }
        );

        // Degenerate empty-name / inverted spans with src provided: never panics, always contained.
        let degenerate = OutlineNode {
            name: String::new(),
            kind: "impl".to_owned(),
            visibility: String::new(),
            signature: String::new(),
            line: 5,
            end_line: 2,
            span_start: 10,
            span_end: 5,
            name_start: 99,
            name_len: 50,
            children: Vec::new(),
        };
        let src = "fn a() {}\n";
        let idx = LineIndex::new(src);
        let sym_deg = outline_to_document_symbol_with_src(&degenerate, Some(src), Some(&idx));
        assert_eq!(sym_deg.name, "<unnamed>");
        assert_strict_containment(&sym_deg);
    }

    #[test]
    fn clamp_selection_range_enforces_lsp_containment() {
        let zero = Range {
            start: Position {
                line: 4,
                character: 2,
            },
            end: Position {
                line: 4,
                character: 2,
            },
        };
        let wide = Range {
            start: Position {
                line: 4,
                character: 0,
            },
            end: Position {
                line: 4,
                character: 20,
            },
        };
        let (r, s) = clamp_selection_range(zero, wide);
        assert_eq!(r, zero);
        assert_eq!(s, zero);

        let inverted = Range {
            start: Position {
                line: 5,
                character: 10,
            },
            end: Position {
                line: 3,
                character: 1,
            },
        };
        let (r2, s2) = clamp_selection_range(inverted, wide);
        assert!(r2.start <= s2.start && s2.start <= s2.end && s2.end <= r2.end);
    }

    #[test]
    fn outline_node_serde_skips_byte_spans() {
        let node = OutlineNode {
            name: "helper".to_owned(),
            kind: "mod".to_owned(),
            visibility: "pub".to_owned(),
            signature: "pub mod helper".to_owned(),
            line: 1,
            end_line: 1,
            span_start: 0,
            span_end: 15,
            name_start: 8,
            name_len: 6,
            children: Vec::new(),
        };
        let val = serde_json::to_value(&node).expect("serialize OutlineNode");
        let obj = val.as_object().expect("JSON object");
        assert_eq!(
            obj.len(),
            7,
            "byte-span fields must be #[serde(skip)]: {val}"
        );
        assert!(!obj.contains_key("span_start"));
        assert!(!obj.contains_key("span_end"));
        assert!(!obj.contains_key("name_start"));
        assert!(!obj.contains_key("name_len"));
    }

    #[test]
    fn apply_content_changes_matches_line_index_across_crlf_utf16_multi_edit_and_full_sync() {
        let docs = [
            "",
            "abc",
            "abc\n",
            "line0\r\nline1\r\n\r\nline3",
            "let a = \"🚀🦀\";\nlet b = \"日本語\";\r\nfn end() {}\n",
        ];
        for doc in docs {
            let idx = LineIndex::new(doc);
            let old_pos = |pos: Position| -> usize {
                if let Some(off) = idx.offset_from_utf16(doc, pos.line, pos.character) {
                    return (off as usize).min(doc.len());
                }
                doc.len()
            };
            for sl in 0..=5 {
                for sc in [0, 1, 2, 5, 9, 10, 11, 12, 13, 50] {
                    for el in [sl, sl + 1, 5] {
                        for ec in [0, 1, 3, 11, 50] {
                            let range = Range {
                                start: Position {
                                    line: sl,
                                    character: sc,
                                },
                                end: Position {
                                    line: el,
                                    character: ec,
                                },
                            };
                            let exp_start = old_pos(range.start);
                            let exp_end = old_pos(range.end).max(exp_start);
                            assert_eq!(
                                utf16_range_to_clamped_bytes(doc, range),
                                (exp_start, exp_end),
                                "mismatch on doc={doc:?} range={range:?}"
                            );
                        }
                    }
                }
            }
        }

        // Multi-edit incremental batch (including UTF-16 surrogate pair replacement).
        let init = "let x = \"🚀\";\nfn f() {}\n";
        let batch = vec![
            TextDocumentContentChangeEvent {
                range: Some(Range {
                    start: Position {
                        line: 0,
                        character: 9,
                    },
                    end: Position {
                        line: 0,
                        character: 11,
                    },
                }),
                text: "🦀!".to_owned(),
            },
            TextDocumentContentChangeEvent {
                range: Some(Range {
                    start: Position {
                        line: 1,
                        character: 3,
                    },
                    end: Position {
                        line: 1,
                        character: 4,
                    },
                }),
                text: "renamed".to_owned(),
            },
        ];
        let out = apply_content_changes(Some(init), batch);
        assert_eq!(out, "let x = \"🦀!\";\nfn renamed() {}\n");

        // Full-document sync overrides earlier edits and applies subsequent incremental edits.
        let full_batch = vec![
            TextDocumentContentChangeEvent {
                range: Some(Range {
                    start: Position {
                        line: 0,
                        character: 0,
                    },
                    end: Position {
                        line: 0,
                        character: 3,
                    },
                }),
                text: "ignored".to_owned(),
            },
            TextDocumentContentChangeEvent {
                range: None,
                text: "fn base() {}".to_owned(),
            },
            TextDocumentContentChangeEvent {
                range: Some(Range {
                    start: Position {
                        line: 0,
                        character: 3,
                    },
                    end: Position {
                        line: 0,
                        character: 7,
                    },
                }),
                text: "next".to_owned(),
            },
        ];
        assert_eq!(
            apply_content_changes(Some(init), full_batch),
            "fn next() {}"
        );
    }
}
