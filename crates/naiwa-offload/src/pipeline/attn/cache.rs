//! Sparse KV offload cache state, mapped command ring, and prefix snapshot/restore.

use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, MutexGuard};

use candle_core::{DType, Device, Result, Tensor};

use crate::memory::attn::{
    KvGeometry, KvLayerPool, KvOffloadConfig, KvOffloadStats, KvStagingPool, D2H_RX_PAGES,
    KV_PAGE_TOKENS,
};
use crate::transport::{DmaLane, HostBuf, KvMissDoorbell};

use super::forward::{self, AttnOffloadRequest};
use super::stages::PostStep;

/// Lock-free 32-slot mapped pinned ring for zero-sync `write_slots_4` and `gpu_slot_of` patches.
pub(crate) struct MappedCmdRing {
    buf: HostBuf,
    cursor: usize,
}

impl MappedCmdRing {
    const SLOTS: usize = 32;
    const MAX_WRITE_SLOTS: usize = 2048;
    const MAX_PATCHES: usize = 1024;
    const INTS_PER_SLOT: usize = Self::MAX_WRITE_SLOTS + 2 * Self::MAX_PATCHES;

    fn alloc() -> Result<Self> {
        let bytes = Self::SLOTS * Self::INTS_PER_SLOT * std::mem::size_of::<i32>();
        Ok(Self { buf: HostBuf::alloc_mapped(bytes, "kv-offload cmd_ring")?, cursor: 0 })
    }

    fn claim_ptrs(&mut self, sub_off: usize) -> (*mut i32, *const i32) {
        let base = self.cursor * Self::INTS_PER_SLOT + sub_off;
        self.cursor = (self.cursor + 1) % Self::SLOTS;
        let host = unsafe { (self.buf.host_ptr() as *mut i32).add(base) };
        let dev = (self.buf.dev_ptr() + (base * std::mem::size_of::<i32>()) as u64) as *const i32;
        (host, dev)
    }

    pub(crate) fn write_slots(&mut self, slots: &[i32]) -> Option<*const i32> {
        if slots.len() > Self::MAX_WRITE_SLOTS { return None; }
        let (host, dev) = self.claim_ptrs(0);
        unsafe { std::slice::from_raw_parts_mut(host, slots.len()).copy_from_slice(slots) };
        std::sync::atomic::fence(Ordering::Release);
        Some(dev)
    }

    pub(crate) fn write_patches(&mut self, pids: &[i32], host_table: &[i32]) -> Option<(*const i32, *const i32)> {
        let n = pids.len();
        if n > Self::MAX_PATCHES { return None; }
        let (p_host, p_dev) = self.claim_ptrs(Self::MAX_WRITE_SLOTS);
        let (v_host, v_dev) = unsafe { (p_host.add(Self::MAX_PATCHES), p_dev.add(Self::MAX_PATCHES)) };
        unsafe {
            let (dp, dv) = (std::slice::from_raw_parts_mut(p_host, n), std::slice::from_raw_parts_mut(v_host, n));
            for (i, &pid) in pids.iter().enumerate() {
                (dp[i], dv[i]) = (pid, host_table[pid as usize]);
            }
        }
        std::sync::atomic::fence(Ordering::Release);
        Some((p_dev, v_dev))
    }
}

pub(crate) struct KvOffloadInner {
    pub(crate) pool: KvStagingPool,
    pub(crate) doorbell: KvMissDoorbell,
    pub(crate) cmd_ring: MappedCmdRing,
    next_doorbell_seq: u32,
    pub(crate) layers: Vec<Option<KvLayerPool>>,
    pub(crate) block_size: usize,
}

impl KvOffloadInner {
    pub(crate) fn alloc_doorbell_seq(&mut self) -> u32 {
        self.next_doorbell_seq = self.next_doorbell_seq.wrapping_add(1).max(1);
        self.next_doorbell_seq
    }
    pub(crate) fn drain_pending_d2h(&mut self) -> Result<()> { PostStep::drain_pending_d2h(self) }

    /// Synchronously copy one GPU page into `HostPageArena` via `pinned_rx` (after draining D2H).
    pub(crate) fn sync_mirror_page(pool: &KvStagingPool, layer: &mut KvLayerPool, page_id: usize, slot: usize) -> Result<()> {
        let pb = pool.page_bytes;
        let src_ptr = layer.gpu_pool_ptr + (slot * pb) as u64;
        unsafe { pool.dma.d2h(DmaLane::Compute, pool.pinned_rx.host_ptr(), src_ptr, pb)? };
        pool.dma.sync(DmaLane::Compute)?;
        layer.host_arena.ensure_page_mut(page_id).copy_from_slice(&pool.pinned_rx.as_slice()[..pb]);
        layer.table.mark_mirrored(page_id);
        pool.stats.d2h_bytes.fetch_add(pb as u64, Ordering::Relaxed);
        Ok(())
    }
}

fn block_pages(block_table: &[u32], pages_per_blk: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
    block_table
        .iter()
        .flat_map(move |&blk| (0..pages_per_blk).map(move |p| blk as usize * pages_per_blk + p))
        .enumerate()
}

/// Thread-safe host-RAM sparse KV offload pipeline manager shared across attention layers.
pub struct KvOffloadCache {
    inner: Mutex<KvOffloadInner>,
    stats: Arc<KvOffloadStats>,
    gpu_slots_per_layer: usize,
}

impl KvOffloadCache {
    pub fn new(geom: &KvGeometry, offload_cfg: KvOffloadConfig, dtype: DType, device: &Device) -> Result<Self> {
        if !geom.block_size.is_multiple_of(KV_PAGE_TOKENS) {
            candle_core::bail!("kv-offload requires block_size ({}) divisible by {KV_PAGE_TOKENS}", geom.block_size);
        }
        let pool = KvStagingPool::new(geom, offload_cfg, dtype, device)?;
        let (doorbell, cmd_ring) = (KvMissDoorbell::alloc(pool.max_stage_pages)?, MappedCmdRing::alloc()?);
        let (stats, gpu_slots) = (Arc::clone(&pool.stats), offload_cfg.gpu_slots_per_layer(geom, dtype));
        let layers = geom.attn_layer_mask.iter()
            .map(|&on| on.then(|| KvLayerPool::new(geom, gpu_slots, pool.page_bytes, dtype, device)).transpose())
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            inner: Mutex::new(KvOffloadInner { pool, doorbell, cmd_ring, next_doorbell_seq: 0, layers, block_size: geom.block_size }),
            stats, gpu_slots_per_layer: gpu_slots,
        })
    }

    pub(crate) fn lock_inner(&self) -> MutexGuard<'_, KvOffloadInner> { self.inner.lock().expect("KvOffloadCache poisoned") }
    pub fn gpu_slots_per_layer(&self) -> usize { self.gpu_slots_per_layer }
    pub fn stats(&self) -> &Arc<KvOffloadStats> { &self.stats }
    pub fn forward<C>(&self, req: &AttnOffloadRequest<'_>, project_qkv: impl FnOnce() -> Result<(Tensor, Tensor, Tensor, C)>) -> Result<(Tensor, C)> {
        forward::forward(self, req, project_qkv)
    }

    pub fn invalidate_blocks(&self, blocks: &[u32]) {
        if blocks.is_empty() { return; }
        let mut inner = self.lock_inner();
        let _ = inner.drain_pending_d2h();
        let ppb = inner.block_size / KV_PAGE_TOKENS;
        for layer in inner.layers.iter_mut().flatten() {
            for &blk in blocks {
                layer.table.invalidate_pages(blk as usize * ppb, ppb);
            }
        }
    }

    pub fn snapshot_blocks_to_cpu(&self, block_table: &[u32]) -> Result<Vec<(usize, Tensor, Tensor)>> {
        let mut inner = self.lock_inner();
        inner.drain_pending_d2h()?;
        let (ppb, pb) = (inner.block_size / KV_PAGE_TOKENS, inner.pool.page_bytes);
        let total = block_table.len() * ppb;
        let KvOffloadInner { pool, layers, .. } = &mut *inner;
        let mut out = Vec::new();
        for (layer_idx, layer) in layers.iter_mut().enumerate().filter_map(|(i, l)| l.as_mut().map(|l| (i, l))) {
            // Batch all unmirrored pages into D2H_RX_PAGES-sized async chunks so a 6K-16K prefix
            // snapshot does ~60 batched syncs instead of 4,000+ per-page syncs.
            let unmirrored: Vec<(usize, usize)> = block_pages(block_table, ppb)
                .filter_map(|(_, pid)| {
                    layer
                        .table
                        .slot_of(pid)
                        .filter(|_| !layer.table.is_mirrored(pid))
                        .map(|slot| (pid, slot))
                })
                .collect();
            let rx_base = pool.pinned_rx.host_ptr();
            for chunk in unmirrored.chunks(D2H_RX_PAGES) {
                for (i, &(_pid, slot)) in chunk.iter().enumerate() {
                    let src_ptr = layer.gpu_pool_ptr + (slot * pb) as u64;
                    unsafe {
                        pool.dma.d2h(DmaLane::Compute, rx_base.add(i * pb), src_ptr, pb)?;
                    }
                }
                pool.dma.sync(DmaLane::Compute)?;
                let rx_slice = pool.pinned_rx.as_slice();
                for (i, &(pid, _slot)) in chunk.iter().enumerate() {
                    layer
                        .host_arena
                        .ensure_page_mut(pid)
                        .copy_from_slice(&rx_slice[i * pb..(i + 1) * pb]);
                    layer.table.mark_mirrored(pid);
                }
                pool.stats
                    .d2h_bytes
                    .fetch_add((chunk.len() * pb) as u64, Ordering::Relaxed);
            }
            let mut buf = vec![0u8; total * pb];
            for (idx, pid) in block_pages(block_table, ppb) {
                if let Some(src) = layer.host_arena.get_page(pid) {
                    buf[idx * pb..(idx + 1) * pb].copy_from_slice(src);
                }
            }
            out.push((layer_idx, Tensor::from_vec(buf, (total, pb), &Device::Cpu)?, Tensor::zeros((1,), DType::U8, &Device::Cpu)?));
        }
        Ok(out)
    }

    pub fn restore_blocks_from_cpu(&self, block_table: &[u32], kv_layers: &[(usize, Tensor, Tensor)]) -> Result<()> {
        let mut inner = self.lock_inner();
        inner.drain_pending_d2h()?;
        let (ppb, pb, dev) = (inner.block_size / KV_PAGE_TOKENS, inner.pool.page_bytes, inner.pool.device.clone());
        let needed = (block_table.iter().copied().max().unwrap_or(0) as usize + 1) * ppb;
        let cu_stream = dev.as_cuda_device()?.cuda_stream().cu_stream();
        let KvOffloadInner { pool, cmd_ring, layers, .. } = &mut *inner;
        for (layer_idx, raw_cpu, _) in kv_layers {
            let Some(Some(layer)) = layers.get_mut(*layer_idx) else { continue };
            layer.ensure_page_capacity(needed, &dev)?;
            let bytes = raw_cpu.flatten_all()?.to_vec1::<u8>()?;
            // Keep 64 GPU resident slots free for incoming decode tokens; upload as many restored
            // pages directly into the GPU resident pool as fit (prioritizing sinks + recent tail)
            // so turn 2+ after a prefix-cache hit runs with 100% GPU KV hits instead of PCIe misses.
            let pages: Vec<(usize, usize)> = block_pages(block_table, ppb)
                .filter(|&(idx, _)| (idx + 1) * pb <= bytes.len())
                .collect();
            let warm_budget = layer.table.num_slots().saturating_sub(64);
            let sink_keep = if pages.len() > warm_budget {
                16.min(warm_budget)
            } else {
                0
            };
            let warm_start = pages.len().saturating_sub(warm_budget.saturating_sub(sink_keep));
            layer.table.next_pin_epoch();
            let mut uploaded = false;
            for (pos, &(idx, pid)) in pages.iter().enumerate() {
                let slice = &bytes[idx * pb..(idx + 1) * pb];
                layer.host_arena.ensure_page_mut(pid).copy_from_slice(slice);
                layer.table.reset_for_restore(pid);
                if pos < sink_keep || pos >= warm_start {
                    if let Some((slot, _)) = layer.table.acquire_slot(false) {
                        let dst_ptr = layer.gpu_pool_ptr + (slot * pb) as u64;
                        // SAFETY: `dst_ptr` points to a valid `pb`-byte resident GPU slot; we sync
                        // `Compute` before `bytes` is dropped.
                        unsafe {
                            candle_core::cuda_backend::cudarc::driver::result::memcpy_htod_async(
                                dst_ptr, slice, cu_stream,
                            )
                            .map_err(|e| candle_core::Error::Msg(format!("kv restore h2d: {e:?}")))?;
                        }
                        layer.table.bind_slot(pid, slot);
                        layer.table.mark_mirrored(pid);
                        uploaded = true;
                    }
                }
            }
            if uploaded {
                pool.dma.sync(DmaLane::Compute)?;
            }
            layer.flush_patches(&dev, |dirty, tbl| cmd_ring.write_patches(dirty, tbl))?;
        }
        Ok(())
    }
}
