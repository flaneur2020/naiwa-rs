//! Thin Qwen4-Exp geometry adapter over [`naiwa_offload::kv`] (with a minimal non-CUDA stub so
//! CPU-only builds do not pull in CUDA-only `naiwa-offload`).

#[cfg(feature = "cuda")]
pub use naiwa_offload::kv::{
    AttnOffloadRequest, KvGeometry, KvOffloadCache, KvOffloadConfig, KvOffloadStats,
    KvOffloadStatsSnapshot, PreparedKvStep, StagedMissBatch, DEFAULT_GPU_KV_MB,
    DEFAULT_MAX_STAGE_PAGES, KV_PAGE_TOKENS,
};

#[cfg(not(feature = "cuda"))]
mod cpu_stub {
    use std::sync::Arc;

    use candle_core::{DType, Device, Result, Tensor};

    pub const DEFAULT_GPU_KV_MB: usize = 256;
    pub const DEFAULT_MAX_STAGE_PAGES: usize = 2048;

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct KvGeometry {
        pub attn_layer_mask: Vec<bool>,
        pub num_kv_heads: usize,
        pub head_dim: usize,
        pub qsa_head_dim: usize,
        pub rotary_dim: usize,
        pub block_size: usize,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct KvOffloadConfig {
        pub gpu_kv_mb: usize,
        pub max_stage_pages: usize,
    }

    impl Default for KvOffloadConfig {
        fn default() -> Self {
            Self {
                gpu_kv_mb: DEFAULT_GPU_KV_MB,
                max_stage_pages: DEFAULT_MAX_STAGE_PAGES,
            }
        }
    }

    impl KvOffloadConfig {
        pub fn with_gpu_kv_mb(gpu_kv_mb: usize) -> Self {
            Self {
                gpu_kv_mb: gpu_kv_mb.max(16),
                max_stage_pages: DEFAULT_MAX_STAGE_PAGES,
            }
        }

        pub fn gpu_slots_per_layer(&self, _geom: &KvGeometry, _dtype: DType) -> usize {
            64
        }

        pub fn estimate_kv_vram_bytes(
            &self,
            _geom: &KvGeometry,
            _num_blocks: usize,
            _max_seqs: usize,
            _dtype: DType,
        ) -> usize {
            self.gpu_kv_mb * 1024 * 1024
        }
    }

    #[derive(Clone, Copy, Debug, Default)]
    pub struct KvOffloadStatsSnapshot {
        pub hits: u64,
        pub misses: u64,
        pub staged_bytes: u64,
        pub d2h_bytes: u64,
        pub promotions: u64,
        pub evictions: u64,
        pub overflow_splits: u64,
    }

    impl KvOffloadStatsSnapshot {
        pub fn hit_rate(&self) -> f64 {
            1.0
        }
    }

    #[derive(Default)]
    pub struct KvOffloadStats;

    impl KvOffloadStats {
        pub fn snapshot(&self) -> KvOffloadStatsSnapshot {
            KvOffloadStatsSnapshot::default()
        }
    }

    pub struct KvOffloadCache {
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
}

#[cfg(not(feature = "cuda"))]
pub use cpu_stub::{
    KvGeometry, KvOffloadCache, KvOffloadConfig, KvOffloadStats, KvOffloadStatsSnapshot,
    DEFAULT_GPU_KV_MB, DEFAULT_MAX_STAGE_PAGES,
};

use crate::qwen4_exp::config::{LayerType, Qwen4ExpConfig};

/// Build model-agnostic [`KvGeometry`] for a [`Qwen4ExpConfig`] (+ optional MTP QSA layer).
pub fn qwen4_kv_geometry(
    cfg: &Qwen4ExpConfig,
    has_mtp: bool,
    block_size: usize,
) -> KvGeometry {
    let mut attn_layer_mask: Vec<bool> = cfg
        .layer_types
        .iter()
        .map(|t| matches!(t, LayerType::FullAttention))
        .collect();
    if has_mtp {
        attn_layer_mask.push(true);
    }
    KvGeometry {
        attn_layer_mask,
        num_kv_heads: cfg.num_key_value_heads,
        head_dim: cfg.head_dim,
        qsa_head_dim: cfg.qsa.head_dim,
        rotary_dim: cfg.rotary_dim,
        block_size,
    }
}
