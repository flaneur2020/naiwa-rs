//! `naiwa-offload`: edge heterogeneous MoE and sparse KV offloading engine.
//!
//! Strict 3-layer unidirectional DAG (+ cross-cutting `config` / `stats`):
//! - `transport` (L1): hardware async primitives (copy stream, pinned/mapped host buffers, mapped
//!   doorbells, CPU executor, spin pool).
//! - `memory`    (L2): general VRAM/host building blocks (`slab`, `host_arena`, `page_table`,
//!   `host_weights`) and domain memory subsystems (`moe` expert cache, staging rings, drafter pool).
//! - `pipeline`  (L3): mutually-exclusive MoE Decode & Prefill execution pipelines + provider factory.
//! - `kv`        (L3): sparse KV cache offloading orchestration composing L1 `transport` and L2 `memory`.

pub mod config;
pub mod kv;
pub mod memory;
pub mod pipeline;
pub mod stats;
pub mod transport;

/// `NAIWA_STREAM_DBG=1`: the prefill stream's per-layer DMA wait against its compute, so a slow
/// prefill chunk can be attributed instead of guessed at.
pub(crate) fn dbg_note(site: &str, msg: &str) {
    if config::diag().stream_dbg {
        eprintln!("STREAM_DBG {site}: {msg}");
    }
}
