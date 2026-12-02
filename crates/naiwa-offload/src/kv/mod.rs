//! Host-RAM sparse KV cache offloading (`--kv-offload`) with parallel GPU-resident compute
//! and staged PCIe streaming over a dedicated non-blocking CUDA copy stream.
//!
//! Component layout:
//! - [`config`]: model-agnostic [`KvGeometry`], [`KvOffloadConfig`], and atomic [`KvOffloadStats`].
//! - [`arena`]: lazy 8 MiB pageable host-RAM slabs ([`HostKvArena`]).
//! - [`transport`]: CUDA pinned buffers, mapped host doorbell, and zero-sync mapped command ring.
//! - [`layer`]: per-layer GPU resident KV pool, page table, pin epochs, and CLOCK eviction.
//! - [`shared`]: unified 16 MiB GPU staging pool, dedicated copy stream, and CUDA synchronization events.
//! - [`manager`]: per-step write preparation, doorbell-driven H2D miss staging, and post-attention D2D/D2H.
//! - [`snapshot`]: host-RAM prefix snapshot & restore integration.

mod arena;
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
#[cfg(feature = "cuda")]
mod transport;

pub use config::{
    KvGeometry, KvOffloadConfig, KvOffloadStats, KvOffloadStatsSnapshot, DEFAULT_GPU_KV_MB,
    DEFAULT_MAX_STAGE_PAGES, KV_PAGE_TOKENS,
};

#[cfg(feature = "cuda")]
pub use manager::{KvOffloadCache, PreparedKvStep, StagedMissBatch};

#[cfg(not(feature = "cuda"))]
pub use stub::KvOffloadCache;
