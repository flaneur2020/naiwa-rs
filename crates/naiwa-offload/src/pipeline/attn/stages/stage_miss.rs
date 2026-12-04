//! Stage 2 (`StageMiss`): doorbell-driven PCIe H2D miss staging and tile read fencing.

use std::sync::atomic::Ordering;
use candle_core::{Error, Result, Tensor};

use crate::transport::DmaLane;
use super::super::cache::KvOffloadInner;

pub struct StagedMissBatch {
    pub n_unique: usize,
    pub overflow: bool,
    pub kv_stage: Tensor,
    pub unique_page_ids: Vec<i32>,
}

pub(crate) struct StageMiss;

impl StageMiss {
    pub(crate) fn submit(inner: &mut KvOffloadInner, layer_idx: usize, target_seq: u32, want_ids: bool) -> Result<StagedMissBatch> {
        inner.pool.dma.kick(DmaLane::Compute)?;
        let (n_unique, overflow, total_hits) = inner.doorbell.wait_seq(target_seq);
        inner.pool.stats.hits.fetch_add(total_hits as u64, Ordering::Relaxed);
        if overflow {
            inner.pool.stats.overflow_splits.fetch_add(1, Ordering::Relaxed);
        }
        if overflow || n_unique == 0 {
            return Ok(StagedMissBatch { n_unique: 0, overflow, kv_stage: inner.pool.kv_stage.clone(), unique_page_ids: Vec::new() });
        }

        let mut page_ids = std::mem::take(&mut inner.pool.miss_ids_scratch);
        inner.doorbell.read_pages(n_unique, &mut page_ids);
        let pb = inner.pool.page_bytes;
        {
            let layer = inner.layers[layer_idx]
                .as_ref()
                .ok_or_else(|| Error::Msg(format!("missing offload KV layer {layer_idx}")))?;
            let tx = inner.pool.pinned_tx.as_mut_slice();
            for (i, &pid) in page_ids.iter().enumerate() {
                let dst = &mut tx[i * pb..(i + 1) * pb];
                match layer.host_arena.get_page(pid as usize) {
                    Some(src) => dst.copy_from_slice(src),
                    None => dst.fill(0),
                }
            }
        }

        let total_bytes = n_unique * pb;
        unsafe { inner.pool.dma.h2d(DmaLane::Copy, inner.pool.kv_stage_ptr, inner.pool.pinned_tx.host_ptr(), total_bytes)? };
        inner.pool.dma.handoff(DmaLane::Copy)?;
        inner.pool.stats.misses.fetch_add(n_unique as u64, Ordering::Relaxed);
        inner.pool.stats.staged_bytes.fetch_add(total_bytes as u64, Ordering::Relaxed);

        let unique_page_ids = if want_ids { page_ids.clone() } else { Vec::new() };
        inner.pool.miss_ids_scratch = page_ids;
        Ok(StagedMissBatch { n_unique, overflow: false, kv_stage: inner.pool.kv_stage.clone(), unique_page_ids })
    }

    pub(crate) fn fence_tile_read(inner: &KvOffloadInner) -> Result<()> {
        inner.pool.dma.handoff(DmaLane::Compute)
    }
}
