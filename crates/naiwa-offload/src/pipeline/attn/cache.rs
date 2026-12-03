//! Thin orchestrator for [`KvOffloadCache`], delegating each step phase to [`super::stages`]:
//!
//! 1. [`PrepareWrite`]: prepare GPU resident slots, pin sinks/tail, flush `gpu_slot_of` patches.
//! 2. [`StageMiss`]: wait mapped doorbell, pack + async H2D stage missed pages, fence tile reads.
//! 3. [`PostStep`]: fence compute→copy, async 2-hit D2D promotions, async D2H write-through mirrors.

use std::sync::{Arc, Mutex, MutexGuard};

use candle_core::{DType, Device, Result};
use naiwa_attn::PagedAttnMeta;

use crate::memory::attn::{
    KvGeometry, KvLayerPool, KvOffloadConfig, KvOffloadStats, KvStagingPool, KV_PAGE_TOKENS,
};

use super::channel::KvChannel;
use super::forward::{self, AttnOffloadRequest};
use super::stages::{PostStep, PrepareWrite, PreparedKvStep, StageMiss, StagedMissBatch};

pub(crate) struct KvOffloadInner {
    pub(crate) pool: KvStagingPool,
    pub(crate) channel: KvChannel,
    pub(crate) layers: Vec<Option<KvLayerPool>>,
    pub(crate) block_size: usize,
}

impl KvOffloadInner {
    pub(crate) fn drain_pending_d2h(&mut self) -> Result<()> {
        PostStep::drain_pending_d2h(self)
    }
}

/// Thread-safe host-RAM sparse KV offload pipeline manager shared across attention layers.
pub struct KvOffloadCache {
    config: KvOffloadConfig,
    inner: Mutex<KvOffloadInner>,
    stats: Arc<KvOffloadStats>,
    gpu_slots_per_layer: usize,
}

impl KvOffloadCache {
    pub fn new(
        geom: &KvGeometry,
        offload_cfg: KvOffloadConfig,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        if !geom.block_size.is_multiple_of(KV_PAGE_TOKENS) {
            candle_core::bail!(
                "kv-offload requires block_size ({}) divisible by {KV_PAGE_TOKENS}",
                geom.block_size
            );
        }
        let pool = KvStagingPool::new(geom, offload_cfg, dtype, device)?;
        let channel = KvChannel::alloc(pool.max_stage_pages)?;
        let stats = Arc::clone(&pool.stats);
        let gpu_slots = offload_cfg.gpu_slots_per_layer(geom, dtype);
        let page_bytes = pool.page_bytes;

        let mut layers = Vec::with_capacity(geom.attn_layer_mask.len());
        for &is_attn in &geom.attn_layer_mask {
            if is_attn {
                layers.push(Some(KvLayerPool::new(
                    geom, gpu_slots, page_bytes, dtype, device,
                )?));
            } else {
                layers.push(None);
            }
        }

        Ok(Self {
            config: offload_cfg,
            inner: Mutex::new(KvOffloadInner {
                pool,
                channel,
                layers,
                block_size: geom.block_size,
            }),
            stats,
            gpu_slots_per_layer: gpu_slots,
        })
    }

    pub(crate) fn lock_inner(&self) -> MutexGuard<'_, KvOffloadInner> {
        self.inner.lock().expect("KvOffloadCache poisoned")
    }

    pub fn config(&self) -> KvOffloadConfig {
        self.config
    }

    pub fn gpu_slots_per_layer(&self) -> usize {
        self.gpu_slots_per_layer
    }

    pub fn stats(&self) -> &Arc<KvOffloadStats> {
        &self.stats
    }

    pub fn max_stage_pages(&self) -> usize {
        self.config.max_stage_pages.max(512)
    }

    /// Free all GPU slots and host flags belonging to recycled logical KV blocks.
    pub fn invalidate_blocks(&self, blocks: &[u32]) {
        if blocks.is_empty() {
            return;
        }
        let mut inner = self.lock_inner();
        let _ = inner.drain_pending_d2h();
        let pages_per_blk = inner.block_size / KV_PAGE_TOKENS;
        for layer in inner.layers.iter_mut().flatten() {
            for &blk in blocks {
                layer
                    .table
                    .invalidate_pages(blk as usize * pages_per_blk, pages_per_blk);
            }
        }
    }

    /// Allocate a monotonically increasing doorbell sequence token.
    pub fn next_doorbell_seq(&self) -> u32 {
        self.lock_inner().channel.alloc_doorbell_seq()
    }

    /// High-level pipeline entrypoint (mirroring `pipeline::moe::decode::forward`): runs
    /// `PrepareWrite` → overlapped decode or tiled prefill attention + `StageMiss` → `PostStep`.
    pub fn forward<C>(
        &self,
        req: &AttnOffloadRequest<'_>,
        project_qkv: impl FnOnce() -> Result<(candle_core::Tensor, candle_core::Tensor, candle_core::Tensor, C)>,
    ) -> Result<(candle_core::Tensor, C)> {
        forward::forward(self, req, project_qkv)
    }

    /// Stage 1: prepare GPU write slots, pin sinks + recent tail, and flush page-table patches.
    pub fn prepare_write(
        &self,
        layer_idx: usize,
        meta: &PagedAttnMeta,
    ) -> Result<PreparedKvStep> {
        let mut inner = self.lock_inner();
        PrepareWrite::submit(&mut inner, layer_idx, meta)
    }

    /// Stage 2: wait mapped doorbell, pack missed pages from host arena, and async H2D stage them.
    pub fn stream_misses_and_stage(
        &self,
        layer_idx: usize,
        target_seq: u32,
    ) -> Result<StagedMissBatch> {
        let mut inner = self.lock_inner();
        StageMiss::submit(&mut inner, layer_idx, target_seq)
    }

    /// Stage 2b: fence compute-stream reads of `kv_stage` before `copy_stream` overwrites a tile.
    pub fn fence_tile_stage_read(&self) -> Result<()> {
        let inner = self.lock_inner();
        StageMiss::fence_tile_read(&inner)
    }

    /// Stage 3: fence compute→copy, schedule async 2-hit D2D promotions and D2H mirrors.
    pub fn post_attention(
        &self,
        layer_idx: usize,
        completed_pages: &[(usize, usize)],
        unique_miss_ids: &[i32],
        enable_promotions: bool,
    ) -> Result<()> {
        let mut inner = self.lock_inner();
        PostStep::submit(
            &mut inner,
            layer_idx,
            completed_pages,
            unique_miss_ids,
            enable_promotions,
        )
    }
}
