//! `naiwa-offload`: edge heterogeneous MoE and sparse KV offloading engine.
//!
//! Strict 3-layer unidirectional DAG (+ cross-cutting `config` / `stats`):
//! - `transport` (L1): tensor-agnostic hardware async primitives (`cuda_ops`, `copy_stream`,
//!   `device_mem`, `pinned`, unified `mapped`, `doorbell`, `activation_channel`, `executor`, `spin_pool`).
//! - `memory`    (L2): general VRAM/host building blocks (`slab`, `host_arena`, `page_table`,
//!   `host_pin`) and symmetric domain memory subsystems (`memory::moe`, `memory::attn`).
//! - `pipeline`  (L3): symmetric staged execution pipelines:
//!   - `pipeline::moe`  — MoE Decode (`stages/`) & Prefill (`prefill/`) + `provider/`.
//!   - `pipeline::attn` — Sparse KV Attention offload (`channel`, `stages/`, `cache`, `snapshot`),
//!     also re-exported at `crate::kv`.

pub mod config;
pub mod memory;
pub mod pipeline;
pub mod stats;
pub mod transport;

/// Convenience alias for [`pipeline::attn`] (sparse KV offloading pipeline).
pub use pipeline::attn as kv;

/// `NAIWA_STREAM_DBG=1`: the prefill stream's per-layer DMA wait against its compute, so a slow
/// prefill chunk can be attributed instead of guessed at.
pub(crate) fn dbg_note(site: &str, msg: &str) {
    if config::diag().stream_dbg {
        eprintln!("STREAM_DBG {site}: {msg}");
    }
}
