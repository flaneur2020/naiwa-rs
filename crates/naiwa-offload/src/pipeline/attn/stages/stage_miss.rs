//! Stage 2 (`StageMiss`): doorbell-driven PCIe H2D miss staging overlapping resident hit
//! attention on `compute_stream`, plus tile-level stage read fencing.

use std::sync::atomic::Ordering;

use candle_core::{Error, Result, Tensor};

use crate::pipeline::cuda_ops;

use super::super::cache::KvOffloadInner;

/// Result of waiting on the mapped doorbell and streaming unique missed KV pages over PCIe.
pub struct StagedMissBatch {
    pub n_unique: usize,
    pub overflow: bool,
    pub kv_stage: Tensor,
    pub unique_page_ids: Vec<i32>,
}

pub(crate) struct StageMiss;

impl StageMiss {
    /// Flush the compute stream pushbuffer, wait on the mapped doorbell published by
    /// `qsa_partition_hits_misses`, pack unique missed pages from `HostPageArena` into
    /// `pinned_tx`, fire 1 single `cuMemcpyHtoDAsync` on `copy_stream`, and insert a
    /// GPU-side wait (`cuStreamWaitEvent`) on `compute_stream`.
    pub(crate) fn submit(
        inner: &mut KvOffloadInner,
        layer_idx: usize,
        target_seq: u32,
    ) -> Result<StagedMissBatch> {
        let compute_stream = cuda_ops::bind_compute_stream(&inner.shared.device)?;

        // Kick the CUDA pushbuffer so `partition_hits_misses` + `Q/K/V` + `hit_attn` start immediately.
        cuda_ops::kick_stream(&compute_stream);

        let (n_unique, overflow, total_hits) = inner.shared.doorbell.wait_seq(target_seq);
        inner
            .shared
            .stats
            .hits
            .fetch_add(total_hits as u64, Ordering::Relaxed);
        if overflow {
            inner
                .shared
                .stats
                .overflow_splits
                .fetch_add(1, Ordering::Relaxed);
            return Ok(StagedMissBatch {
                n_unique: 0,
                overflow: true,
                kv_stage: inner.shared.kv_stage.clone(),
                unique_page_ids: Vec::new(),
            });
        }

        if n_unique == 0 {
            return Ok(StagedMissBatch {
                n_unique: 0,
                overflow: false,
                kv_stage: inner.shared.kv_stage.clone(),
                unique_page_ids: Vec::new(),
            });
        }

        let mut page_ids = std::mem::take(&mut inner.shared.miss_ids_scratch);
        inner.shared.doorbell.read_pages(n_unique, &mut page_ids);
        let page_bytes = inner.shared.page_bytes;

        {
            let layer = inner.layers[layer_idx]
                .as_ref()
                .ok_or_else(|| Error::Msg(format!("missing offload KV layer {layer_idx}")))?;
            let tx = inner.shared.pinned_tx.as_mut_slice();
            for (i, &pid) in page_ids.iter().enumerate() {
                let dst = &mut tx[i * page_bytes..(i + 1) * page_bytes];
                if let Some(src) = layer.host_arena.get_page(pid as usize) {
                    dst.copy_from_slice(src);
                } else {
                    dst.fill(0);
                }
            }
        }

        let total_bytes = n_unique * page_bytes;
        unsafe {
            cuda_ops::memcpy_h2d_async(
                inner.shared.kv_stage_ptr,
                inner.shared.pinned_tx.raw_ptr(),
                total_bytes,
                &inner.shared.copy_stream,
                "cuMemcpyHtoDAsync_v2(kv_stage)",
            )?;
        }
        cuda_ops::handoff(
            &inner.shared.copy_stream,
            &compute_stream,
            &inner.shared.kv_stage_done,
        )?;

        inner
            .shared
            .stats
            .misses
            .fetch_add(n_unique as u64, Ordering::Relaxed);
        inner
            .shared
            .stats
            .staged_bytes
            .fetch_add(total_bytes as u64, Ordering::Relaxed);

        let out_ids = page_ids.clone();
        inner.shared.miss_ids_scratch = page_ids;
        Ok(StagedMissBatch {
            n_unique,
            overflow: false,
            kv_stage: inner.shared.kv_stage.clone(),
            unique_page_ids: out_ids,
        })
    }

    /// Record compute-stream completion of a staging tile so `copy_stream` will not overwrite
    /// `kv_stage` before `attention_partial(misses)` finishes reading it.
    pub(crate) fn fence_tile_read(inner: &KvOffloadInner) -> Result<()> {
        let compute_stream = inner.shared.device.as_cuda_device()?.cuda_stream();
        cuda_ops::handoff(
            &compute_stream,
            &inner.shared.copy_stream,
            &inner.shared.compute_layer_done,
        )
    }
}
