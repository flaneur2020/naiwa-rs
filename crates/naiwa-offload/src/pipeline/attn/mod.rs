//! Layer 3 (`pipeline::attn`): Host-RAM sparse KV cache offloading (`--kv-offload`) with
//! parallel GPU-resident compute and staged PCIe streaming over a dedicated non-blocking copy stream.
//!
//! Follows the same stage-oriented pipeline layout as [`super::moe`], composing Layer 1
//! (`transport::{CopyStream, MappedHostBuf, cuda_ops}`) and Layer 2 (`memory::attn::{KvLayerPool,
//! KvStagingPool}`):
//! - [`channel`]: KV-specific mapped doorbell and zero-sync command ring (`KvChannel`).
//! - [`stages`]: step stages (`prepare`, `stage_miss`, `post_step`).
//! - [`cache`]: thin [`KvOffloadCache`] orchestrator over `stages/`.
//! - [`snapshot`]: host-RAM prefix snapshot & restore integration.

#[cfg(feature = "cuda")]
mod cache;
#[cfg(feature = "cuda")]
mod channel;
#[cfg(feature = "cuda")]
mod snapshot;
#[cfg(feature = "cuda")]
mod stages;
#[cfg(not(feature = "cuda"))]
mod stub;

pub use crate::memory::attn::config;
pub use crate::memory::attn::{
    KvGeometry, KvOffloadConfig, KvOffloadStats, KvOffloadStatsSnapshot, DEFAULT_GPU_KV_MB,
    DEFAULT_MAX_STAGE_PAGES, KV_PAGE_TOKENS,
};

#[cfg(feature = "cuda")]
pub use cache::KvOffloadCache;
#[cfg(feature = "cuda")]
pub use stages::{PreparedKvStep, StagedMissBatch};

#[cfg(not(feature = "cuda"))]
pub use stub::KvOffloadCache;
