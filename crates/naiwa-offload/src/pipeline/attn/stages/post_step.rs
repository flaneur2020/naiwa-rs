//! Stage 3 (`PostStep`): compute→copy fence, async 2-hit D2D promotions, and D2H mirrors.

use std::sync::atomic::Ordering;
use candle_core::{Error, Result};

use crate::memory::attn::{PendingD2h, D2H_RX_PAGES};
use crate::transport::DmaLane;
use super::super::cache::KvOffloadInner;

const MAX_PROMOTIONS_PER_STEP: usize = 16;

pub(crate) struct PostStep;

impl PostStep {
    pub(crate) fn drain_pending_d2h(inner: &mut KvOffloadInner) -> Result<()> {
        if inner.pool.pending_d2h.is_empty() { return Ok(()); }
        if let Some(done) = inner.pool.d2h_done.take() {
            done.wait_host()?;
        }
        let (pb, rx) = (inner.pool.page_bytes, inner.pool.pinned_rx.as_slice());
        for p in inner.pool.pending_d2h.drain(..) {
            if let Some(Some(layer)) = inner.layers.get_mut(p.layer_idx) {
                layer.host_arena.ensure_page_mut(p.page_id).copy_from_slice(&rx[p.rx_idx * pb..(p.rx_idx + 1) * pb]);
                layer.table.mark_mirrored(p.page_id);
            }
        }
        Ok(())
    }

    pub(crate) fn submit(
        inner: &mut KvOffloadInner,
        layer_idx: usize,
        completed_pages: &[(usize, usize)],
        unique_miss_ids: &[i32],
        enable_promotions: bool,
    ) -> Result<()> {
        let need_promote = enable_promotions && !unique_miss_ids.is_empty();
        // Skip eager background D2H mirroring while the GPU KV resident pool has plenty of free
        // slots (> 64 pages = 256 tokens): no eviction is imminent, so avoiding per-step D2H
        // eliminates 10x compute->copy handoffs and host wait barriers per decode cycle. Any
        // unmirrored pages are mirrored lazily before eviction or in batched chunks on prefix
        // snapshot.
        let free_slots = inner
            .layers
            .get(layer_idx)
            .and_then(|l| l.as_ref())
            .map(|l| l.table.free_slot_count())
            .unwrap_or(0);
        let need_mirror = !completed_pages.is_empty() && free_slots <= 64;
        if !need_promote && !need_mirror {
            return Ok(());
        }

        inner.pool.dma.handoff(DmaLane::Compute)?;
        let pb = inner.pool.page_bytes;

        if need_promote {
            let KvOffloadInner { pool, layers, .. } = inner;
            let layer = layers[layer_idx]
                .as_mut()
                .ok_or_else(|| Error::Msg(format!("missing offload KV layer {layer_idx}")))?;
            let mut promoted = 0usize;
            for (stage_idx, &pid_i32) in unique_miss_ids.iter().enumerate() {
                let pid = pid_i32 as usize;
                let Some(streak) = layer.table.record_miss(pid) else { continue };
                if !(layer.table.has_free_slots() || streak >= 2) || promoted >= MAX_PROMOTIONS_PER_STEP { continue; }
                let Some((dst_slot, evicted)) = layer.table.acquire_slot(false) else { break };
                if evicted.is_some() { pool.stats.evictions.fetch_add(1, Ordering::Relaxed); }
                unsafe { pool.dma.d2d(DmaLane::Copy, layer.gpu_pool_ptr + (dst_slot * pb) as u64, pool.kv_stage_ptr + (stage_idx * pb) as u64, pb)? };
                layer.table.bind_slot(pid, dst_slot);
                layer.table.unpin_slot(dst_slot);
                promoted += 1;
            }
            if promoted > 0 {
                layer.promo_done = Some(pool.dma.mark(DmaLane::Copy)?);
                pool.stats.promotions.fetch_add(promoted as u64, Ordering::Relaxed);
            }
        }

        if need_mirror {
            Self::drain_pending_d2h(inner)?;
            let chunks = completed_pages.chunks(D2H_RX_PAGES);
            let num_chunks = chunks.len();
            for (c_idx, chunk) in chunks.enumerate() {
                let pool_ptr = inner.layers[layer_idx]
                    .as_ref()
                    .ok_or_else(|| Error::Msg(format!("missing offload KV layer {layer_idx}")))?
                    .gpu_pool_ptr;
                let rx_base = inner.pool.pinned_rx.host_ptr();
                for (i, &(page_id, gpu_slot)) in chunk.iter().enumerate() {
                    unsafe {
                        inner.pool.dma.d2h(DmaLane::Copy, rx_base.add(i * pb), pool_ptr + (gpu_slot * pb) as u64, pb)?;
                    }
                    inner.pool.pending_d2h.push(PendingD2h { layer_idx, page_id, rx_idx: i });
                }
                inner.pool.d2h_done = Some(inner.pool.dma.mark(DmaLane::Copy)?);
                inner.pool.stats.d2h_bytes.fetch_add((chunk.len() * pb) as u64, Ordering::Relaxed);
                if c_idx + 1 < num_chunks {
                    Self::drain_pending_d2h(inner)?;
                }
            }
        }
        Ok(())
    }
}
