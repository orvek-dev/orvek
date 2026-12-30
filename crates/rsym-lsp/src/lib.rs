//! Minimal, ultra-low-memory Rust navigation LSP server (`rsym lsp`).

pub mod config;
pub mod diagnostics;
pub mod proto;
pub mod server;

pub use config::EffectiveCargoConfig;
pub use server::{
    LspConfig, run_internal_index, run_internal_index_for_lsp, run_stdio, run_with_connection,
};
