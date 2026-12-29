# rsym

rsym is an experimental, low-memory Rust language server and command-line code navigation tool.

It uses an immutable memory-mapped index (`.ridx`) for fast cross-crate navigation, on-demand arena-backed type inference, and a structured CLI for editors and coding agents.

## Workspace

This repository is organized as a Cargo workspace under `crates/`.

## License

Dual-licensed under [Apache-2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT).
See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) for upstream attributions.
