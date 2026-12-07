//! Stage 1 (`PrepareWrite`): prepare GPU resident slots, pin sinks/tail, and flush patches.

use std::sync::atomic::Ordering;
use candle_core::{Error, Result, Tensor};
use naiwa_attn::{qwen4_exp as kernels, PagedAttnMeta};

use crate::memory::attn::KV_PAGE_TOKENS;
use crate::transport::DmaLane;
use super::super::cache::KvOffloadInner;

const PIN_SINK_PAGES: usize = 4; // 16 tokens
const PIN_TAIL_PAGES: usize = 64; // 256 tokens

pub struct PreparedKvStep {
    pub write_slots_4_dev: *const i32,
    pub _write_slots_4_guard: Option<Tensor>,
    pub gpu_pool: Tensor,
    pub gpu_slot_of: Tensor,
    pub completed_pages: Vec<(usize, usize)>,
    pub doorbell_hdr_dev: *mut u32,
    pub doorbell_pages_dev: *mut i32,
    pub max_stage_pages: usize,
    pub all_resident: bool,
}

pub(crate) struct PrepareWrite;

impl PrepareWrite {
    pub(crate) fn submit(inner: &mut KvOffloadInner, layer_idx: usize, meta: &PagedAttnMeta) -> Result<PreparedKvStep> {
        inner.drain_pending_d2h()?;
        let (bs, pb) = (inner.block_size, inner.pool.page_bytes);
        let (ppb, device) = (bs / KV_PAGE_TOKENS, inner.pool.device.clone());
        let max_blk = meta.host_block_tables.iter().flatten().copied().max().unwrap_or(0) as usize;
        let total_q: usize = meta.host_query_lens.iter().sum();
        let (mut write_slots_4, mut completed_pages, mut reopen_uploads) =
            (Vec::with_capacity(total_q), Vec::new(), Vec::new());

        let KvOffloadInner { pool, cmd_ring, layers, .. } = inner;
        let layer = layers[layer_idx]
            .as_mut()
            .ok_or_else(|| Error::Msg(format!("missing offload KV layer {layer_idx}")))?;
        if let Some(done) = layer.promo_done.take() {
            done.wait(DmaLane::Compute)?;
        }
        layer.ensure_page_capacity((max_blk + 1) * ppb, &device)?;
        layer.table.next_pin_epoch();

        // 1) Pin sink pages + recent tail window.
        let tail_budget = PIN_TAIL_PAGES.min(layer.table.num_slots() / 4);
        for (bt, &kv_len) in meta.host_block_tables.iter().zip(&meta.host_context_lens) {
            let total = kv_len.div_ceil(KV_PAGE_TOKENS);
            let sink_end = total.min(PIN_SINK_PAGES);
            let tail_start = total.saturating_sub(tail_budget).max(sink_end);
            for p in (0..sink_end).chain(tail_start..total) {
                let tok = p * KV_PAGE_TOKENS;
                layer.table.pin_page(bt[tok / bs] as usize * ppb + (tok % bs) / KV_PAGE_TOKENS);
            }
        }

        // 2) Ensure every written page has a pinned GPU slot.
        for ((bt, &kv_len), &q_len) in meta.host_block_tables.iter().zip(&meta.host_context_lens).zip(&meta.host_query_lens) {
            for pos in (kv_len - q_len)..kv_len {
                let (off_blk, off4) = (pos % bs, (pos % bs) % KV_PAGE_TOKENS);
                let page_id = bt[pos / bs] as usize * ppb + off_blk / KV_PAGE_TOKENS;
                let gpu_slot = if let Some(s) = layer.table.slot_of(page_id) {
                    layer.table.pin_slot(s);
                    s
                } else {
                    let s = if let Some((s, ev)) = layer.table.acquire_slot(false) {
                        if ev.is_some() { pool.stats.evictions.fetch_add(1, Ordering::Relaxed); }
                        s
                    } else {
                        let (s, ev) = layer.table.acquire_slot(true).ok_or_else(|| {
                            Error::Msg(format!(
                                "kv-offload: GPU resident pool exhausted ({} slots) during write of {total_q} tokens; increase --gpu-kv-mb or lower --max-prefill-chunk-tokens",
                                layer.table.num_slots()
                            ))
                        })?;
                        if let Some(ev_pid) = ev {
                            pool.stats.evictions.fetch_add(1, Ordering::Relaxed);
                            KvOffloadInner::sync_mirror_page(pool, layer, ev_pid, s)?;
                        }
                        s
                    };
                    layer.table.bind_slot(page_id, s);
                    if off4 != 0 && layer.table.is_mirrored(page_id) {
                        reopen_uploads.push((page_id, s));
                    }
                    s
                };
                write_slots_4.push(((gpu_slot as i32) << 2) | (off4 as i32));
                if off4 == KV_PAGE_TOKENS - 1 {
                    completed_pages.push((page_id, gpu_slot));
                }
            }
        }

        layer.flush_patches(&device, |dirty, tbl| cmd_ring.write_patches(dirty, tbl))?;
        if !reopen_uploads.is_empty() {
            for &(page_id, gpu_slot) in &reopen_uploads {
                if let Some(src) = layer.host_arena.get_page(page_id) {
                    unsafe { pool.dma.h2d(DmaLane::Compute, layer.gpu_pool_ptr + (gpu_slot * pb) as u64, src.as_ptr(), pb)? };
                }
            }
            pool.dma.sync(DmaLane::Compute)?;
        }

        let (write_slots_4_dev, _write_slots_4_guard) = match cmd_ring.write_slots(&write_slots_4) {
            Some(p) => (p, None),
            None => {
                let t = Tensor::from_vec(write_slots_4, (total_q,), &device)?;
                (kernels::dev_ptr(&t)? as *const i32, Some(t))
            }
        };
        let mut all_resident = true;
        'res_check: for (bt, &kv_len) in meta.host_block_tables.iter().zip(&meta.host_context_lens) {
            let total = kv_len.div_ceil(KV_PAGE_TOKENS);
            if total > layer.table.num_slots() {
                all_resident = false;
                break;
            }
            for p in 0..total {
                let tok = p * KV_PAGE_TOKENS;
                let pid = bt[tok / bs] as usize * ppb + (tok % bs) / KV_PAGE_TOKENS;
                if layer.table.slot_of(pid).is_none() {
                    all_resident = false;
                    break 'res_check;
                }
            }
        }

        Ok(PreparedKvStep {
            write_slots_4_dev, _write_slots_4_guard,
            gpu_pool: layer.gpu_pool.clone(), gpu_slot_of: layer.gpu_slot_of.clone(),
            completed_pages, doorbell_hdr_dev: inner.doorbell.hdr_dev_ptr(),
            doorbell_pages_dev: inner.doorbell.pages_dev_ptr(), max_stage_pages: pool.max_stage_pages,
            all_resident,
        })
    }
}
