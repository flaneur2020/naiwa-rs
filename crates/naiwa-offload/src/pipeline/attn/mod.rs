//! Layer 3 (`pipeline::attn`): Host-RAM sparse KV cache offloading (`--kv-offload`) with
//! parallel GPU-resident compute and staged PCIe streaming over a dedicated non-blocking copy stream.
//!
//! Follows the same stage-oriented pipeline layout as [`super::moe`], composing Layer 1
//! (`transport::{PinnedHostBuf, MappedHostBuf, cu_check}`), Layer 2
//! (`memory::{HostPageArena, PageSlotTable}`), and shared Layer 3 [`super::cuda_ops`]:
//! - [`config`]: model-agnostic [`KvGeometry`], [`KvOffloadConfig`], and atomic [`KvOffloadStats`].
//! - [`channel`]: KV-specific mapped doorbell and zero-sync command ring over `MappedHostBuf`.
//! - [`layer`]: per-layer GPU resident KV pool binding `PageSlotTable` and `HostPageArena`.
//! - [`shared`]: unified GPU staging pool, dedicated copy stream, events, and pinned buffers.
//! - [`stages`]: step stages (`prepare`, `stage_miss`, `post_step`).
//! - [`cache`]: thin [`KvOffloadCache`] orchestrator over `stages/`.
//! - [`snapshot`]: host-RAM prefix snapshot & restore integration.

#[cfg(feature = "cuda")]
mod cache;
#[cfg(feature = "cuda")]
mod channel;
pub mod config;
#[cfg(feature = "cuda")]
mod layer;
#[cfg(feature = "cuda")]
mod shared;
#[cfg(feature = "cuda")]
mod snapshot;
#[cfg(feature = "cuda")]
mod stages;
#[cfg(not(feature = "cuda"))]
mod stub;

pub use config::{
    KvGeometry, KvOffloadConfig, KvOffloadStats, KvOffloadStatsSnapshot, DEFAULT_GPU_KV_MB,
    DEFAULT_MAX_STAGE_PAGES, KV_PAGE_TOKENS,
};

#[cfg(feature = "cuda")]
pub use cache::KvOffloadCache;
#[cfg(feature = "cuda")]
pub use stages::{PreparedKvStep, StagedMissBatch};

#[cfg(not(feature = "cuda"))]
pub use stub::KvOffloadCache;
