//! Layer 3 (`kv`): Host-RAM sparse KV cache offloading (`--kv-offload`) with parallel
//! GPU-resident compute and staged PCIe streaming over a dedicated non-blocking CUDA copy stream.
//!
//! Composes Layer 1 (`transport::{PinnedHostBuf, MappedHostBuf, cu_check}`) and Layer 2
//! (`memory::{HostPageArena, PageSlotTable}`):
//! - [`config`]: model-agnostic [`KvGeometry`], [`KvOffloadConfig`], and atomic [`KvOffloadStats`].
//! - [`channel`]: KV-specific mapped doorbell and zero-sync command ring over `MappedHostBuf`.
//! - [`layer`]: per-layer GPU resident KV pool binding `PageSlotTable` and `HostPageArena`.
//! - [`shared`]: unified GPU staging pool, dedicated copy stream, events, and pinned buffers.
//! - [`manager`]: per-step write preparation, doorbell-driven H2D miss staging, and post-attention D2D/D2H.
//! - [`snapshot`]: host-RAM prefix snapshot & restore integration.

#[cfg(feature = "cuda")]
mod channel;
pub mod config;
#[cfg(feature = "cuda")]
mod layer;
#[cfg(feature = "cuda")]
mod manager;
#[cfg(feature = "cuda")]
mod shared;
#[cfg(feature = "cuda")]
mod snapshot;
#[cfg(not(feature = "cuda"))]
mod stub;

pub use config::{
    KvGeometry, KvOffloadConfig, KvOffloadStats, KvOffloadStatsSnapshot, DEFAULT_GPU_KV_MB,
    DEFAULT_MAX_STAGE_PAGES, KV_PAGE_TOKENS,
};

#[cfg(feature = "cuda")]
pub use manager::{KvOffloadCache, PreparedKvStep, StagedMissBatch};

#[cfg(not(feature = "cuda"))]
pub use stub::KvOffloadCache;
