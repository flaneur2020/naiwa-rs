//! Stage 3 (`PostStep`): fence compute→copy after layer attention, schedule async 2-hit D2D
//! promotions into `gpu_pool`, schedule async D2H write-through mirroring into `pinned_rx`, and
//! drain completed D2H mirrors into [`HostPageArena`](crate::memory::HostPageArena).

use std::sync::atomic::Ordering;
use std::sync::Arc;

use candle_core::{Error, Result};

use crate::pipeline::cuda_ops;

use super::super::cache::KvOffloadInner;
use super::super::shared::{PendingD2h, D2H_RX_PAGES};

/// Maximum 2-hit host->GPU promotions scheduled per attention layer step.
const MAX_PROMOTIONS_PER_STEP: usize = 16;

pub(crate) struct PostStep;

impl PostStep {
    /// Wait for any in-flight D2H write-through mirrors on `copy_stream` and copy them from
    /// `pinned_rx` into their owning layer's `HostPageArena`.
    pub(crate) fn drain_pending_d2h(inner: &mut KvOffloadInner) -> Result<()> {
        if inner.shared.pending_d2h.is_empty() {
            return Ok(());
        }
        cuda_ops::bind_stream_ctx(&inner.shared.copy_stream)?;
        inner.shared.d2h_done.synchronize().map_err(Error::wrap)?;
        let page_bytes = inner.shared.page_bytes;
        let rx = inner.shared.pinned_rx.as_slice();
        for p in inner.shared.pending_d2h.drain(..) {
            if let Some(Some(layer)) = inner.layers.get_mut(p.layer_idx) {
                let src = &rx[p.rx_idx * page_bytes..(p.rx_idx + 1) * page_bytes];
                let dst = layer.host_arena.ensure_page_mut(p.page_id);
                dst.copy_from_slice(src);
                layer.table.mark_mirrored(p.page_id);
            }
        }
        Ok(())
    }

    /// After a layer's attention finishes on `compute_stream`:
    /// 1. Order `copy_stream` after `compute_stream`'s KV reads/writes.
    /// 2. Schedule async 2-hit promotions (D2D `kv_stage -> gpu_pool`) on `copy_stream`.
    /// 3. Schedule async D2H write-through mirroring of newly completed 4-token pages on `copy_stream`.
    pub(crate) fn submit(
        inner: &mut KvOffloadInner,
        layer_idx: usize,
        completed_pages: &[(usize, usize)],
        unique_miss_ids: &[i32],
        enable_promotions: bool,
    ) -> Result<()> {
        let compute_stream = cuda_ops::bind_compute_stream(&inner.shared.device)?;
        cuda_ops::handoff(
            &compute_stream,
            &inner.shared.copy_stream,
            &inner.shared.compute_layer_done,
        )?;

        let page_bytes = inner.shared.page_bytes;
        let kv_stage_ptr = inner.shared.kv_stage_ptr;
        let stats = Arc::clone(&inner.shared.stats);

        // 1) Async 2-hit promotion (D2D kv_stage -> victim GPU slot).
        if enable_promotions && !unique_miss_ids.is_empty() {
            let copy_stream = Arc::clone(&inner.shared.copy_stream);
            let layer = inner.layers[layer_idx]
                .as_mut()
                .ok_or_else(|| Error::Msg(format!("missing offload KV layer {layer_idx}")))?;
            let mut promoted = 0usize;
            for (stage_idx, &pid_i32) in unique_miss_ids.iter().enumerate() {
                let pid = pid_i32 as usize;
                let Some(streak) = layer.table.record_miss(pid) else {
                    continue;
                };
                let should_promote = layer.table.has_free_slots() || streak >= 2;
                if !should_promote || promoted >= MAX_PROMOTIONS_PER_STEP {
                    continue;
                }
                let Some((dst_slot, evicted)) = layer.table.acquire_slot(false) else {
                    break;
                };
                if evicted.is_some() {
                    stats.evictions.fetch_add(1, Ordering::Relaxed);
                }
                let src_ptr = kv_stage_ptr + (stage_idx * page_bytes) as u64;
                let dst_ptr = layer.gpu_pool_ptr + (dst_slot * page_bytes) as u64;
                unsafe {
                    cuda_ops::memcpy_d2d_async(
                        dst_ptr,
                        src_ptr,
                        page_bytes,
                        &copy_stream,
                        "cuMemcpyDtoDAsync_v2(promote)",
                    )?;
                }
                layer.table.bind_slot(pid, dst_slot);
                layer.table.unpin_slot(dst_slot);
                promoted += 1;
            }
            if promoted > 0 {
                layer
                    .promo_done
                    .record(&copy_stream)
                    .map_err(Error::wrap)?;
                layer.has_pending_promo = true;
                stats.promotions.fetch_add(promoted as u64, Ordering::Relaxed);
            }
        }

        // 2) Async D2H write-through mirroring of completed 4-token pages to `pinned_rx`.
        if !completed_pages.is_empty() {
            Self::drain_pending_d2h(inner)?;
            let chunks = completed_pages.chunks(D2H_RX_PAGES);
            let num_chunks = chunks.len();
            for (c_idx, chunk) in chunks.enumerate() {
                let layer_pool_ptr = inner.layers[layer_idx].as_ref().unwrap().gpu_pool_ptr;
                let rx_base = inner.shared.pinned_rx.raw_ptr();
                for (i, &(page_id, gpu_slot)) in chunk.iter().enumerate() {
                    let src_ptr = layer_pool_ptr + (gpu_slot * page_bytes) as u64;
                    let dst_ptr = unsafe { rx_base.add(i * page_bytes) };
                    unsafe {
                        cuda_ops::memcpy_d2h_async(
                            dst_ptr,
                            src_ptr,
                            page_bytes,
                            &inner.shared.copy_stream,
                            "cuMemcpyDtoHAsync_v2(write_through)",
                        )?;
                    }
                    inner.shared.pending_d2h.push(PendingD2h {
                        layer_idx,
                        page_id,
                        rx_idx: i,
                    });
                }
                inner
                    .shared
                    .d2h_done
                    .record(&inner.shared.copy_stream)
                    .map_err(Error::wrap)?;
                inner.shared.stats.d2h_bytes.fetch_add(
                    (chunk.len() * page_bytes) as u64,
                    Ordering::Relaxed,
                );
                if c_idx + 1 < num_chunks {
                    Self::drain_pending_d2h(inner)?;
                }
            }
        }

        Ok(())
    }
}
