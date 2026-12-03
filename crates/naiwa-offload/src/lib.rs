//! `naiwa-offload`: edge heterogeneous MoE and sparse KV offloading engine.
//!
//! Strict layered unidirectional DAG (+ cross-cutting `config` / `stats`):
//! - `transport` (L1): minimal hardware async I/O facade (`DmaEngine`, `DeviceSpan`, `Fence`,
//!   `HostBuf`, and mapped doorbells; all submodules private).
//! - `task`      (L2): deep crate-private CPU execution runtime (`executor`, `spin_pool`) — owns
//!   foreground FIFO, bounded idle-gap lane, quiescing, and CUDA `ResultDoorbell` delivery.
//! - `memory`    (L2): general VRAM/host building blocks (`vram`, `slab`, `host_arena`, `page_table`,
//!   `host_pin`) and symmetric domain memory subsystems (`memory::moe`, `memory::attn`).
//! - `pipeline`  (L3): symmetric staged execution pipelines:
//!   - `pipeline::moe`  — MoE Decode (`stages/`) & Prefill (`prefill/`) + `provider/`.
//!   - `pipeline::attn` — Sparse KV Attention offload (`channel`, `stages/`, `forward`, `cache`,
//!     `snapshot`), also re-exported at `crate::kv`.

pub mod config;
pub mod memory;
pub mod pipeline;
pub mod stats;
pub(crate) mod task;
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
