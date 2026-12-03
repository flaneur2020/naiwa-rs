//! Non-CUDA stub for [`KvOffloadCache`] so CPU-only workspace builds stay warning-free.

use std::sync::Arc;

use candle_core::{DType, Device, Result, Tensor};

use super::config::{KvGeometry, KvOffloadConfig, KvOffloadStats};

pub struct KvOffloadCache {
    config: KvOffloadConfig,
    stats: Arc<KvOffloadStats>,
}

impl KvOffloadCache {
    pub fn new(
        _geom: &KvGeometry,
        _offload_cfg: KvOffloadConfig,
        _dtype: DType,
        _device: &Device,
    ) -> Result<Self> {
        candle_core::bail!("`--kv-offload` requires a CUDA-enabled build of naiwa-rs")
    }

    pub fn config(&self) -> KvOffloadConfig {
        self.config
    }

    pub fn stats(&self) -> &Arc<KvOffloadStats> {
        &self.stats
    }

    pub fn invalidate_blocks(&self, _blocks: &[u32]) {}

    pub fn snapshot_blocks_to_cpu(
        &self,
        _block_table: &[u32],
    ) -> Result<Vec<(usize, Tensor, Tensor)>> {
        Ok(Vec::new())
    }

    pub fn restore_blocks_from_cpu(
        &self,
        _block_table: &[u32],
        _kv_layers: &[(usize, Tensor, Tensor)],
    ) -> Result<()> {
        Ok(())
    }
}
