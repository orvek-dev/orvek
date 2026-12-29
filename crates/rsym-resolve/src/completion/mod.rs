//! Signature parameter filtering, call snippets, and dot-member candidate matching helpers.

mod rank;
mod snippet;

pub(crate) use rank::{match_dot_member_rank, prefix_matches};
pub(crate) use snippet::{completion_detail_and_snippet_with_cfg, filter_active_fn_sig_params};

use rsym_store::DefKind;

use crate::sig::strip_raw_ident;

#[inline]
fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}
