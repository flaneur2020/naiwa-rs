//! Sparse KV attention VRAM/host memory subsystem (L2 `memory::attn`).
//!
//! Mirrors [`crate::memory::moe`], composing Layer 1 (`transport::{CopyStream, PinnedHostBuf,
//! cuda_ops}`) and general Layer 2 primitives (`HostPageArena`, `PageSlotTable`) into:
//! - [`config`]: model-agnostic [`KvGeometry`], [`KvOffloadConfig`], and atomic [`KvOffloadStats`].
//! - [`layer_pool`]: per-layer GPU resident KV pool (`KvLayerPool`).
//! - [`staging_pool`]: unified GPU KV staging pool, pinned TX/RX DMA buffers, and shared `CopyStream`.

pub mod config;
#[cfg(feature = "cuda")]
mod layer_pool;
#[cfg(feature = "cuda")]
mod staging_pool;

pub use config::{
    KvGeometry, KvOffloadConfig, KvOffloadStats, KvOffloadStatsSnapshot, DEFAULT_GPU_KV_MB,
    DEFAULT_MAX_STAGE_PAGES, KV_PAGE_TOKENS,
};

#[cfg(feature = "cuda")]
pub(crate) use layer_pool::KvLayerPool;
#[cfg(feature = "cuda")]
pub(crate) use staging_pool::{KvStagingPool, PendingD2h, D2H_RX_PAGES};
