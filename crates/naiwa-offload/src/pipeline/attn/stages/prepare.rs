//! Stage 1 (`PrepareWrite`): prepare GPU resident slots for tokens written in this step, pin
//! sink + recent tail pages, upload reopened mid-block host pages, and flush `gpu_slot_of` patches.

use std::sync::atomic::Ordering;
use std::sync::Arc;

use candle_core::{Error, Result, Tensor};
use naiwa_attn::qwen4_exp as kernels;
use naiwa_attn::PagedAttnMeta;

use crate::memory::attn::KV_PAGE_TOKENS;
use crate::transport::cuda_ops;

use super::super::cache::KvOffloadInner;
use super::PostStep;

/// Sink pages pinned at the beginning of every active sequence (`4 * 4 = 16` tokens).
const PIN_SINK_PAGES: usize = 4;
/// Recent tail window pinned at the end of every active sequence (`64 * 4 = 256` tokens).
const PIN_TAIL_PAGES: usize = 64;

/// Prepared GPU tensors & write schedule returned by [`PrepareWrite::submit`].
pub struct PreparedKvStep {
    pub write_slots_4_dev: *const i32,
    /// Keeps fallback device tensor alive when `total_q > MappedCmdRing::MAX_WRITE_SLOTS`.
    pub _write_slots_4_guard: Option<Tensor>,
    pub gpu_pool: Tensor,
    pub gpu_slot_of: Tensor,
    pub completed_pages: Vec<(usize, usize)>,
    pub doorbell_hdr_dev: *mut u32,
    pub doorbell_pages_dev: *mut i32,
    pub max_stage_pages: usize,
}

pub(crate) struct PrepareWrite;

impl PrepareWrite {
    pub(crate) fn submit(
        inner: &mut KvOffloadInner,
        layer_idx: usize,
        meta: &PagedAttnMeta,
    ) -> Result<PreparedKvStep> {
        PostStep::drain_pending_d2h(inner)?;
        let block_size = inner.block_size;
        let pages_per_blk = block_size / KV_PAGE_TOKENS;
        let device = inner.pool.device.clone();
        let page_bytes = inner.pool.page_bytes;
        let stats = Arc::clone(&inner.pool.stats);

        let compute_stream = cuda_ops::bind_compute_stream(&device)?;

        // Wait on any prior async D2D promotion into this layer's gpu_pool before reading/writing it.
        {
            let layer = inner.layers[layer_idx]
                .as_mut()
                .ok_or_else(|| Error::Msg(format!("missing offload KV layer {layer_idx}")))?;
            if layer.has_pending_promo {
                compute_stream.wait(&layer.promo_done).map_err(Error::wrap)?;
                layer.has_pending_promo = false;
            }
        }

        let mut max_blk = 0usize;
        for bt in &meta.host_block_tables {
            for &b in bt {
                max_blk = max_blk.max(b as usize);
            }
        }
        let needed_pages = (max_blk + 1) * pages_per_blk;

        let total_q: usize = meta.host_query_lens.iter().sum();
        let mut write_slots_4 = Vec::with_capacity(total_q);
        let mut completed_pages: Vec<(usize, usize)> = Vec::new();
        let mut reopen_uploads: Vec<(usize, usize)> = Vec::new();

        {
            let layer = inner.layers[layer_idx].as_mut().unwrap();
            layer.ensure_page_capacity(needed_pages, &device)?;
            layer.table.next_pin_epoch();

            // 1) Pin sink pages + recent tail window (bounded to keep headroom for writes).
            let tail_pin_budget = PIN_TAIL_PAGES.min(layer.table.num_slots() / 4);
            for (seq_idx, bt) in meta.host_block_tables.iter().enumerate() {
                let kv_len = meta.host_context_lens[seq_idx];
                let total_seq_pages = kv_len.div_ceil(KV_PAGE_TOKENS);
                let sink_end = total_seq_pages.min(PIN_SINK_PAGES);
                for p in 0..sink_end {
                    let tok = p * KV_PAGE_TOKENS;
                    let blk = bt[tok / block_size] as usize;
                    let page_id = blk * pages_per_blk + (tok % block_size) / KV_PAGE_TOKENS;
                    layer.table.pin_page(page_id);
                }
                let tail_start = total_seq_pages.saturating_sub(tail_pin_budget);
                for p in tail_start..total_seq_pages {
                    let tok = p * KV_PAGE_TOKENS;
                    let blk = bt[tok / block_size] as usize;
                    let page_id = blk * pages_per_blk + (tok % block_size) / KV_PAGE_TOKENS;
                    layer.table.pin_page(page_id);
                }
            }

            // 2) Ensure every page being written in this step has a pinned GPU slot.
            for (seq_idx, bt) in meta.host_block_tables.iter().enumerate() {
                let kv_len = meta.host_context_lens[seq_idx];
                let q_len = meta.host_query_lens[seq_idx];
                let start_pos = kv_len - q_len;
                for pos in start_pos..kv_len {
                    let blk = bt[pos / block_size] as usize;
                    let off_blk = pos % block_size;
                    let page_id = blk * pages_per_blk + off_blk / KV_PAGE_TOKENS;
                    let off4 = off_blk % KV_PAGE_TOKENS;

                    let gpu_slot = if let Some(s) = layer.table.slot_of(page_id) {
                        layer.table.pin_slot(s);
                        s
                    } else {
                        let gpu_slot = if let Some((s, evicted)) = layer.table.acquire_slot(false) {
                            if evicted.is_some() {
                                stats.evictions.fetch_add(1, Ordering::Relaxed);
                            }
                            s
                        } else {
                            // All unpinned slots are unmirrored: evict one and synchronously mirror it first.
                            let (s, evicted) = layer
                                .table
                                .acquire_slot(true)
                                .ok_or_else(|| {
                                    Error::Msg(format!(
                                        "kv-offload: GPU resident pool exhausted ({} slots) during write of {total_q} tokens; increase --gpu-kv-mb or lower --max-prefill-chunk-tokens",
                                        layer.table.num_slots()
                                    ))
                                })?;
                            if let Some(ev_pid) = evicted {
                                stats.evictions.fetch_add(1, Ordering::Relaxed);
                                let src_ptr = layer.gpu_pool_ptr + (s * page_bytes) as u64;
                                let dst = layer.host_arena.ensure_page_mut(ev_pid);
                                unsafe {
                                    cuda_ops::memcpy_d2h_async(
                                        dst.as_mut_ptr(),
                                        src_ptr,
                                        page_bytes,
                                        &compute_stream,
                                        "cuMemcpyDtoHAsync_v2(evict_unmirrored)",
                                    )?;
                                }
                                compute_stream.synchronize().map_err(Error::wrap)?;
                                layer.table.mark_mirrored(ev_pid);
                                stats
                                    .d2h_bytes
                                    .fetch_add(page_bytes as u64, Ordering::Relaxed);
                            }
                            s
                        };
                        layer.table.bind_slot(page_id, gpu_slot);
                        if off4 != 0 && layer.table.is_mirrored(page_id) {
                            reopen_uploads.push((page_id, gpu_slot));
                        }
                        gpu_slot
                    };

                    write_slots_4.push(((gpu_slot as i32) << 2) | (off4 as i32));
                    if off4 == KV_PAGE_TOKENS - 1 {
                        completed_pages.push((page_id, gpu_slot));
                    }
                }
            }

            let cmd_ring = &mut inner.channel.cmd_ring;
            layer.flush_patches(&device, |dirty, tbl| cmd_ring.write_patches(dirty, tbl))?;
        }

        // Upload any reopened mid-block host pages on compute_stream BEFORE `kv_write_paged4`.
        if !reopen_uploads.is_empty() {
            let layer = inner.layers[layer_idx].as_ref().unwrap();
            for &(page_id, gpu_slot) in &reopen_uploads {
                if let Some(src) = layer.host_arena.get_page(page_id) {
                    let dst_ptr = layer.gpu_pool_ptr + (gpu_slot * page_bytes) as u64;
                    unsafe {
                        cuda_ops::memcpy_h2d_async(
                            dst_ptr,
                            src.as_ptr(),
                            page_bytes,
                            &compute_stream,
                            "cuMemcpyHtoDAsync_v2(reopen_page)",
                        )?;
                    }
                }
            }
            compute_stream.synchronize().map_err(Error::wrap)?;
        }

        let (write_slots_4_dev, _write_slots_4_guard) =
            if let Some(dev_ptr) = inner.channel.cmd_ring.write_slots(&write_slots_4) {
                (dev_ptr, None)
            } else {
                let t = Tensor::from_vec(write_slots_4, (total_q,), &device)?;
                let p = kernels::dev_ptr(&t)? as *const i32;
                (p, Some(t))
            };
        let layer = inner.layers[layer_idx].as_ref().unwrap();
        Ok(PreparedKvStep {
            write_slots_4_dev,
            _write_slots_4_guard,
            gpu_pool: layer.gpu_pool.clone(),
            gpu_slot_of: layer.gpu_slot_of.clone(),
            completed_pages,
            doorbell_hdr_dev: inner.channel.doorbell.hdr_dev_ptr(),
            doorbell_pages_dev: inner.channel.doorbell.pages_dev_ptr(),
            max_stage_pages: inner.pool.max_stage_pages,
        })
    }
}
