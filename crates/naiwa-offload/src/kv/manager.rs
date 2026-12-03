//! Step-level orchestration for [`KvOffloadCache`]: write preparation, doorbell-driven H2D miss
//! streaming, tile fencing, async 2-hit promotion, and write-through D2H mirroring.

use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, MutexGuard};

use candle_core::cuda::cudarc::driver::sys;
use candle_core::{DType, Device, Error, Result, Tensor};
use naiwa_attn::qwen4_exp as kernels;
use naiwa_attn::PagedAttnMeta;

use crate::transport::cu_check;

use super::config::{KvGeometry, KvOffloadConfig, KvOffloadStats, KV_PAGE_TOKENS};
use super::layer::KvLayerOffload;
use super::shared::{KvOffloadShared, PendingD2h, D2H_RX_PAGES};

/// Maximum 2-hit host->GPU promotions scheduled per attention layer step.
const MAX_PROMOTIONS_PER_STEP: usize = 16;
/// Sink pages pinned at the beginning of every active sequence (`4 * 4 = 16` tokens).
const PIN_SINK_PAGES: usize = 4;
/// Recent tail window pinned at the end of every active sequence (`64 * 4 = 256` tokens).
const PIN_TAIL_PAGES: usize = 64;

pub(crate) struct KvOffloadInner {
    pub(crate) shared: KvOffloadShared,
    pub(crate) layers: Vec<Option<KvLayerOffload>>,
    pub(crate) block_size: usize,
}

impl KvOffloadInner {
    /// Wait for any in-flight D2H write-through mirrors on `copy_stream` and copy them from
    /// `pinned_rx` into their owning layer's `HostKvArena`.
    pub(crate) fn drain_pending_d2h(&mut self) -> Result<()> {
        if self.shared.pending_d2h.is_empty() {
            return Ok(());
        }
        self.shared
            .copy_stream
            .context()
            .bind_to_thread()
            .map_err(Error::wrap)?;
        self.shared.d2h_done.synchronize().map_err(Error::wrap)?;
        let page_bytes = self.shared.page_bytes;
        let rx = self.shared.pinned_rx.as_slice();
        for p in self.shared.pending_d2h.drain(..) {
            if let Some(Some(layer)) = self.layers.get_mut(p.layer_idx) {
                let src = &rx[p.rx_idx * page_bytes..(p.rx_idx + 1) * page_bytes];
                let dst = layer.host_arena.ensure_page_mut(p.page_id);
                dst.copy_from_slice(src);
                layer.table.mark_mirrored(p.page_id);
            }
        }
        Ok(())
    }
}

/// Prepared GPU tensors & write schedule returned by [`KvOffloadCache::prepare_write`].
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

/// Result of waiting on the mapped doorbell and streaming unique missed KV pages over PCIe.
pub struct StagedMissBatch {
    pub n_unique: usize,
    pub overflow: bool,
    pub kv_stage: Tensor,
    pub unique_page_ids: Vec<i32>,
}

/// Thread-safe host-RAM sparse KV offload manager shared across attention layers.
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
        let shared = KvOffloadShared::new(geom, offload_cfg, dtype, device)?;
        let stats = Arc::clone(&shared.stats);
        let gpu_slots = offload_cfg.gpu_slots_per_layer(geom, dtype);
        let page_bytes = shared.page_bytes;

        let mut layers = Vec::with_capacity(geom.attn_layer_mask.len());
        for &is_attn in &geom.attn_layer_mask {
            if is_attn {
                layers.push(Some(KvLayerOffload::new(
                    geom, gpu_slots, page_bytes, dtype, device,
                )?));
            } else {
                layers.push(None);
            }
        }

        Ok(Self {
            config: offload_cfg,
            inner: Mutex::new(KvOffloadInner {
                shared,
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
        let mut inner = self.lock_inner();
        inner.shared.alloc_doorbell_seq()
    }

    /// Prepare GPU resident slots for all tokens being written in this step, pin sinks + recent
    /// tail window, upload any reopened partial page from host RAM, and flush `gpu_slot_of` patches.
    pub fn prepare_write(
        &self,
        layer_idx: usize,
        meta: &PagedAttnMeta,
    ) -> Result<PreparedKvStep> {
        let mut inner = self.lock_inner();
        inner.drain_pending_d2h()?;
        let block_size = inner.block_size;
        let pages_per_blk = block_size / KV_PAGE_TOKENS;
        let device = inner.shared.device.clone();
        let page_bytes = inner.shared.page_bytes;
        let stats = Arc::clone(&inner.shared.stats);

        let cuda_dev = device.as_cuda_device()?;
        let compute_stream = cuda_dev.cuda_stream();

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
            let inner_ref = &mut *inner;
            let layer = inner_ref.layers[layer_idx].as_mut().unwrap();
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
                                compute_stream
                                    .context()
                                    .bind_to_thread()
                                    .map_err(Error::wrap)?;
                                let src_ptr = layer.gpu_pool_ptr + (s * page_bytes) as u64;
                                let dst = layer.host_arena.ensure_page_mut(ev_pid);
                                let rc = unsafe {
                                    sys::cuMemcpyDtoHAsync_v2(
                                        dst.as_mut_ptr() as *mut core::ffi::c_void,
                                        src_ptr,
                                        page_bytes,
                                        compute_stream.cu_stream(),
                                    )
                                };
                                cu_check(rc, "cuMemcpyDtoHAsync_v2(evict_unmirrored)")?;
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

            layer.flush_patches(&mut inner_ref.shared.cmd_ring, &device)?;
        }

        // Upload any reopened mid-block host pages on compute_stream BEFORE `kv_write_paged4`.
        if !reopen_uploads.is_empty() {
            compute_stream
                .context()
                .bind_to_thread()
                .map_err(Error::wrap)?;
            let layer = inner.layers[layer_idx].as_ref().unwrap();
            for &(page_id, gpu_slot) in &reopen_uploads {
                if let Some(src) = layer.host_arena.get_page(page_id) {
                    let dst_ptr = layer.gpu_pool_ptr + (gpu_slot * page_bytes) as u64;
                    let rc = unsafe {
                        sys::cuMemcpyHtoDAsync_v2(
                            dst_ptr,
                            src.as_ptr() as *const core::ffi::c_void,
                            page_bytes,
                            compute_stream.cu_stream(),
                        )
                    };
                    cu_check(rc, "cuMemcpyHtoDAsync_v2(reopen_page)")?;
                }
            }
            compute_stream.synchronize().map_err(Error::wrap)?;
        }

        let (write_slots_4_dev, _write_slots_4_guard) =
            if let Some(dev_ptr) = inner.shared.cmd_ring.write_slots(&write_slots_4) {
                (dev_ptr, None)
            } else {
                let t = Tensor::from_vec(write_slots_4, (total_q,), &device)?;
                let p = kernels::dev_ptr(&t)? as *const i32;
                (p, Some(t))
            };
        let layer = inner.layers[layer_idx].as_ref().unwrap();
        let gpu_pool = layer.gpu_pool.clone();
        let gpu_slot_of = layer.gpu_slot_of.clone();
        let doorbell_hdr_dev = inner.shared.doorbell.hdr_dev_ptr();
        let doorbell_pages_dev = inner.shared.doorbell.pages_dev_ptr();
        let max_stage_pages = inner.shared.max_stage_pages;

        Ok(PreparedKvStep {
            write_slots_4_dev,
            _write_slots_4_guard,
            gpu_pool,
            gpu_slot_of,
            completed_pages,
            doorbell_hdr_dev,
            doorbell_pages_dev,
            max_stage_pages,
        })
    }

    /// Flush the compute stream pushbuffer, wait on the mapped doorbell published by
    /// `qsa_partition_hits_misses`, pack unique missed pages from `HostKvArena` into
    /// `pinned_tx`, fire 1 single `cuMemcpyHtoDAsync` on `copy_stream`, and insert a
    /// GPU-side wait (`cuStreamWaitEvent`) on `compute_stream`.
    pub fn stream_misses_and_stage(
        &self,
        layer_idx: usize,
        target_seq: u32,
    ) -> Result<StagedMissBatch> {
        let mut inner = self.lock_inner();
        let cuda_dev = inner.shared.device.as_cuda_device()?;
        let compute_stream = cuda_dev.cuda_stream();
        compute_stream
            .context()
            .bind_to_thread()
            .map_err(Error::wrap)?;

        // Kick the CUDA pushbuffer so `partition_hits_misses` + `Q/K/V` + `hit_attn` start immediately.
        let _ = unsafe { sys::cuStreamQuery(compute_stream.cu_stream()) };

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
            let inner_ref = &mut *inner;
            let layer = inner_ref.layers[layer_idx]
                .as_ref()
                .ok_or_else(|| Error::Msg(format!("missing offload KV layer {layer_idx}")))?;
            let tx = inner_ref.shared.pinned_tx.as_mut_slice();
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
        let rc = unsafe {
            sys::cuMemcpyHtoDAsync_v2(
                inner.shared.kv_stage_ptr,
                inner.shared.pinned_tx.raw_ptr() as *const core::ffi::c_void,
                total_bytes,
                inner.shared.copy_stream.cu_stream(),
            )
        };
        cu_check(rc, "cuMemcpyHtoDAsync_v2(kv_stage)")?;
        inner
            .shared
            .kv_stage_done
            .record(&inner.shared.copy_stream)
            .map_err(Error::wrap)?;
        compute_stream
            .wait(&inner.shared.kv_stage_done)
            .map_err(Error::wrap)?;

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
    pub fn fence_tile_stage_read(&self) -> Result<()> {
        let inner = self.lock_inner();
        let cuda_dev = inner.shared.device.as_cuda_device()?;
        let compute_stream = cuda_dev.cuda_stream();
        inner
            .shared
            .compute_layer_done
            .record(&compute_stream)
            .map_err(Error::wrap)?;
        inner
            .shared
            .copy_stream
            .wait(&inner.shared.compute_layer_done)
            .map_err(Error::wrap)?;
        Ok(())
    }

    /// After a layer's attention finishes on `compute_stream`:
    /// 1. Order `copy_stream` after `compute_stream`'s KV reads/writes.
    /// 2. Schedule async 2-hit promotions (D2D `kv_stage -> gpu_pool`) on `copy_stream`.
    /// 3. Schedule async D2H write-through mirroring of newly completed 4-token pages on `copy_stream`.
    pub fn post_attention(
        &self,
        layer_idx: usize,
        completed_pages: &[(usize, usize)],
        unique_miss_ids: &[i32],
        enable_promotions: bool,
    ) -> Result<()> {
        let mut inner = self.lock_inner();
        let cuda_dev = inner.shared.device.as_cuda_device()?;
        let compute_stream = cuda_dev.cuda_stream();
        compute_stream
            .context()
            .bind_to_thread()
            .map_err(Error::wrap)?;

        inner
            .shared
            .compute_layer_done
            .record(&compute_stream)
            .map_err(Error::wrap)?;
        inner
            .shared
            .copy_stream
            .wait(&inner.shared.compute_layer_done)
            .map_err(Error::wrap)?;

        let page_bytes = inner.shared.page_bytes;
        let kv_stage_ptr = inner.shared.kv_stage_ptr;
        let copy_stream_raw = inner.shared.copy_stream.cu_stream();
        let stats = Arc::clone(&inner.shared.stats);

        // 1) Async 2-hit promotion (D2D kv_stage -> victim GPU slot).
        if enable_promotions && !unique_miss_ids.is_empty() {
            let inner_ref = &mut *inner;
            let layer = inner_ref.layers[layer_idx]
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
                let rc = unsafe {
                    sys::cuMemcpyDtoDAsync_v2(dst_ptr, src_ptr, page_bytes, copy_stream_raw)
                };
                cu_check(rc, "cuMemcpyDtoDAsync_v2(promote)")?;
                layer.table.bind_slot(pid, dst_slot);
                layer.table.unpin_slot(dst_slot);
                promoted += 1;
            }
            if promoted > 0 {
                layer
                    .promo_done
                    .record(&inner_ref.shared.copy_stream)
                    .map_err(Error::wrap)?;
                layer.has_pending_promo = true;
                stats.promotions.fetch_add(promoted as u64, Ordering::Relaxed);
            }
        }

        // 2) Async D2H write-through mirroring of completed 4-token pages to `pinned_rx`.
        if !completed_pages.is_empty() {
            inner.drain_pending_d2h()?;
            let chunks = completed_pages.chunks(D2H_RX_PAGES);
            let num_chunks = chunks.len();
            for (c_idx, chunk) in chunks.enumerate() {
                let layer_pool_ptr = inner.layers[layer_idx].as_ref().unwrap().gpu_pool_ptr;
                let rx_base = inner.shared.pinned_rx.raw_ptr();
                let cs_raw = inner.shared.copy_stream.cu_stream();
                for (i, &(page_id, gpu_slot)) in chunk.iter().enumerate() {
                    let src_ptr = layer_pool_ptr + (gpu_slot * page_bytes) as u64;
                    let dst_ptr =
                        unsafe { rx_base.add(i * page_bytes) } as *mut core::ffi::c_void;
                    let rc = unsafe {
                        sys::cuMemcpyDtoHAsync_v2(dst_ptr, src_ptr, page_bytes, cs_raw)
                    };
                    cu_check(rc, "cuMemcpyDtoHAsync_v2(write_through)")?;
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
                    inner.drain_pending_d2h()?;
                }
            }
        }

        Ok(())
    }
}
