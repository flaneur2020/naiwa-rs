//! Layer 3 (`pipeline::attn`): host-RAM sparse KV cache offloading (`--kv-offload`).

#[cfg(feature = "cuda")]
mod cache;
#[cfg(feature = "cuda")]
mod forward;
#[cfg(feature = "cuda")]
mod stages;

pub use crate::memory::attn::{
    KvGeometry, KvOffloadConfig, KvOffloadStats, KvOffloadStatsSnapshot, DEFAULT_GPU_KV_MB,
    DEFAULT_MAX_STAGE_PAGES, KV_PAGE_TOKENS,
};

#[cfg(feature = "cuda")]
pub use {cache::KvOffloadCache, forward::AttnOffloadRequest, stages::{PreparedKvStep, StagedMissBatch}};
#[cfg(not(feature = "cuda"))]
pub use stub::KvOffloadCache;

#[cfg(not(feature = "cuda"))]
mod stub {
    use std::sync::Arc;
    use candle_core::{DType, Device, Error, Result, Tensor};
    use super::{KvGeometry, KvOffloadConfig, KvOffloadStats};

    pub struct KvOffloadCache { stats: Arc<KvOffloadStats> }
    impl KvOffloadCache {
        pub fn new(_: &KvGeometry, _: KvOffloadConfig, _: DType, _: &Device) -> Result<Self> {
            Err(Error::Msg("kv-offload requires CUDA feature".into()))
        }
        pub fn stats(&self) -> &Arc<KvOffloadStats> { &self.stats }
        pub fn invalidate_blocks(&self, _: &[u32]) {}
        pub fn snapshot_blocks_to_cpu(&self, _: &[u32]) -> Result<Vec<(usize, Tensor, Tensor)>> { Ok(Vec::new()) }
        pub fn restore_blocks_from_cpu(&self, _: &[u32], _: &[(usize, Tensor, Tensor)]) -> Result<()> { Ok(()) }
    }
}
