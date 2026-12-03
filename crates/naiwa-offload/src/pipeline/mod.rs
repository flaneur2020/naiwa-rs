//! Layer 3 (`pipeline`): staged GPU/PCIe offload execution pipelines.
//!
//! Organized into two symmetric domain pipelines sharing Layer 3 [`cuda_ops`], Layer 2
//! (`memory`), and Layer 1 (`transport`):
//! - [`moe`]: MoE Decode (`stages/{preload, route, dma_miss, cpu_miss, gpu}`) and whole-chunk
//!   Prefill (`prefill/`) pipelines + [`GpuCacheMoeProvider`].
//! - [`attn`]: Sparse KV Attention offload pipeline (`stages/{prepare, stage_miss, post_step}`,
//!   `cache`, `snapshot`).

pub mod attn;
#[cfg(feature = "cuda")]
pub(crate) mod cuda_ops;
pub mod moe;

// Backwards-compatible top-level MoE pipeline exports.
pub use moe::prefill;
pub use moe::GpuCacheMoeProvider;
