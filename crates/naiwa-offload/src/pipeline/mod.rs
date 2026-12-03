//! Layer 3 (`pipeline`): staged GPU/PCIe offload execution pipelines.
//!
//! Organized into two symmetric domain pipelines composing Layer 1 (`transport`) and Layer 2
//! (`memory`):
//! - [`moe`]: MoE Decode (`stages/{preload, route, dma_miss, cpu_miss, gpu}`) and whole-chunk
//!   Prefill (`prefill/`) pipelines + [`GpuCacheMoeProvider`].
//! - [`attn`]: Sparse KV Attention offload pipeline (`stages/{prepare, stage_miss, post_step}`,
//!   `cache`, `snapshot`).

pub mod attn;
pub mod moe;

// Backwards-compatible top-level MoE pipeline exports.
pub use moe::prefill;
pub use moe::GpuCacheMoeProvider;
