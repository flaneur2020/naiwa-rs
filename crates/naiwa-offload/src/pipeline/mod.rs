//! Layer 3 (`pipeline`): staged MoE (`moe/`) and sparse KV attention (`attn/`) offload pipelines.

pub mod attn;
pub mod moe;

pub use moe::prefill;
pub use moe::GpuCacheMoeProvider;
