//! `naiwa-offload`: edge heterogeneous MoE and sparse KV offloading engine.
//!
//! Strict 3-layer unidirectional DAG (+ cross-cutting `config` / `stats`):
//! - `transport` (L1): hardware async primitives (copy stream, pinned/mapped host buffers, mapped
//!   doorbells, CPU executor, spin pool).
//! - `memory`    (L2): general VRAM/host building blocks (`slab`, `host_arena`, `page_table`,
//!   `host_weights`) and domain memory subsystems (`moe` expert cache, staging rings, drafter pool).
//! - `pipeline`  (L3): staged execution pipelines sharing `cuda_ops`:
//!   - `pipeline::moe`  — MoE Decode (`stages/`) & Prefill (`prefill/`) pipelines + provider factory.
//!   - `pipeline::attn` — Sparse KV Attention offload pipeline (`stages/`, `cache`, `snapshot`),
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
