//! Configuration, model-agnostic KV geometry, and atomic telemetry for sparse KV offloading.

use std::sync::atomic::{AtomicU64, Ordering};

use candle_core::DType;

/// Default GPU resident KV pool budget across all offloaded attention layers (MiB).
pub const DEFAULT_GPU_KV_MB: usize = 256;

/// Default unified GPU KV staging pool capacity in 4-token pages (`2048 * 8 KiB = 16 MiB` shared).
pub const DEFAULT_MAX_STAGE_PAGES: usize = 2048;

/// QSA compression ratio (tokens per contiguous interleaved KV page).
pub const KV_PAGE_TOKENS: usize = 4;

/// Model-agnostic KV cache geometry passed by a model crate into [`super::KvOffloadCache`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvGeometry {
    /// Per-layer mask indicating which layers carry an offloaded full-attention KV cache
    /// (`true` = FullAttention / MTP layer, `false` = linear-attention/GDN layer).
    pub attn_layer_mask: Vec<bool>,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub qsa_head_dim: usize,
    pub rotary_dim: usize,
    pub block_size: usize,
}

impl KvGeometry {
    /// Number of attention layers that participate in sparse KV offloading.
    pub fn num_attn_layers(&self) -> usize {
        self.attn_layer_mask.iter().filter(|&&b| b).count()
    }

    /// Contiguous byte size of one interleaved 4-token KV page (`[2, n_kv_heads, 4, head_dim]`).
    pub fn page_bytes(&self, dtype: DType) -> usize {
        2 * self.num_kv_heads * KV_PAGE_TOKENS * self.head_dim * dtype.size_in_bytes()
    }
}

/// Configuration for host-RAM sparse KV cache offloading (`--kv-offload`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvOffloadConfig {
    /// Total GPU resident KV pool budget across all offloaded attention layers (MiB).
    pub gpu_kv_mb: usize,
    /// Shared GPU staging pool capacity in 4-token pages (`>= 512`, default `2048`).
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

    /// Compute GPU resident 4-token slots per offloaded attention layer.
    pub fn gpu_slots_per_layer(&self, geom: &KvGeometry, dtype: DType) -> usize {
        let attn_layers = geom.num_attn_layers().max(1);
        let page_bytes = geom.page_bytes(dtype).max(1);
        let total_bytes = self.gpu_kv_mb * 1024 * 1024;
        let per_layer_bytes = total_bytes / attn_layers;
        (per_layer_bytes / page_bytes).max(64)
    }

    /// Estimate fixed GPU VRAM bytes consumed by offloaded KV pools, shared staging pool,
    /// dynamic `block_keys` reserve, slot tables, and O(1) per-sequence `aux_ring` buffers.
    pub fn estimate_kv_vram_bytes(
        &self,
        geom: &KvGeometry,
        num_blocks: usize,
        max_seqs: usize,
        dtype: DType,
    ) -> usize {
        let elem = dtype.size_in_bytes();
        let attn_layers = geom.num_attn_layers();
        let page_bytes = geom.page_bytes(dtype);
        let gpu_slots = self.gpu_slots_per_layer(geom, dtype);
        let resident_bytes = attn_layers * gpu_slots * page_bytes;
        let stage_bytes = self.max_stage_pages * page_bytes;
        // Reserve GPU `block_keys` up to min(requested context, 64K tokens) plus slot tables & O(1) aux rings.
        let total_pages = (num_blocks * geom.block_size) / KV_PAGE_TOKENS;
        let reserve_pages = total_pages.min(16_384);
        let bk_bytes = attn_layers * reserve_pages * geom.qsa_head_dim * elem;
        let slot_table_bytes = attn_layers * total_pages.max(4096) * 4;
        let aux_ring_bytes =
            attn_layers * max_seqs.max(1) * 32 * (geom.qsa_head_dim + geom.rotary_dim) * elem;
        resident_bytes + stage_bytes + bk_bytes + slot_table_bytes + aux_ring_bytes
    }
}

/// Snapshot of runtime KV offload counters for telemetry and logging.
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
        let total = self.hits + self.misses;
        if total == 0 {
            1.0
        } else {
            self.hits as f64 / total as f64
        }
    }
}

/// Atomic telemetry counters shared across all offloaded attention layers.
#[derive(Default)]
pub struct KvOffloadStats {
    pub hits: AtomicU64,
    pub misses: AtomicU64,
    pub staged_bytes: AtomicU64,
    pub d2h_bytes: AtomicU64,
    pub promotions: AtomicU64,
    pub evictions: AtomicU64,
    pub overflow_splits: AtomicU64,
}

impl KvOffloadStats {
    pub fn snapshot(&self) -> KvOffloadStatsSnapshot {
        KvOffloadStatsSnapshot {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            staged_bytes: self.staged_bytes.load(Ordering::Relaxed),
            d2h_bytes: self.d2h_bytes.load(Ordering::Relaxed),
            promotions: self.promotions.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
            overflow_splits: self.overflow_splits.load(Ordering::Relaxed),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_slots_and_vram_estimate_match_qwen4_geometry() {
        let mut mask = vec![false; 49];
        for i in (3..48).step_by(4) {
            mask[i] = true;
        }
        mask[48] = true; // MTP QSA layer -> 13 layers total
        let geom = KvGeometry {
            attn_layer_mask: mask,
            num_kv_heads: 2,
            head_dim: 256,
            qsa_head_dim: 128,
            rotary_dim: 64,
            block_size: 32,
        };
        assert_eq!(geom.num_attn_layers(), 13);
        assert_eq!(geom.page_bytes(DType::BF16), 8192);

        let cfg = KvOffloadConfig::with_gpu_kv_mb(256);
        let slots = cfg.gpu_slots_per_layer(&geom, DType::BF16);
        assert_eq!(slots, 2520); // 10,080 resident tokens/layer

        let est = cfg.estimate_kv_vram_bytes(&geom, 2048, 2, DType::BF16);
        // 256 MiB resident + 16 MiB staging + 52 MiB block_keys + ~0.8 MiB slot tables/aux rings
        assert!(est > 300 * 1024 * 1024 && est < 350 * 1024 * 1024, "est={est}");
    }
}
