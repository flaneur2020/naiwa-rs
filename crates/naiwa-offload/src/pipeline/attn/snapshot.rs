//! Prefix-cache snapshot and restore helpers for [`KvOffloadCache`].

use std::sync::atomic::Ordering;

use candle_core::{DType, Device, Error, Result, Tensor};

use crate::memory::attn::KV_PAGE_TOKENS;
use crate::transport::cuda_ops;

use super::cache::{KvOffloadCache, KvOffloadInner};

impl KvOffloadInner {
    /// Copy a single page synchronously from GPU `gpu_pool[slot]` into `HostPageArena[page_id]`
    /// (used when capturing a prefix snapshot's unmirrored open tail page).
    fn sync_mirror_single_page(
        &mut self,
        layer_idx: usize,
        page_id: usize,
        slot: usize,
    ) -> Result<()> {
        self.drain_pending_d2h()?;
        let compute_stream = cuda_ops::bind_compute_stream(&self.pool.device)?;
        let page_bytes = self.pool.page_bytes;
        let layer = self.layers[layer_idx]
            .as_mut()
            .ok_or_else(|| Error::Msg(format!("missing offload KV layer {layer_idx}")))?;
        let src_ptr = layer.gpu_pool_ptr + (slot * page_bytes) as u64;
        unsafe {
            cuda_ops::memcpy_d2h_async(
                self.pool.pinned_rx.raw_ptr(),
                src_ptr,
                page_bytes,
                &compute_stream,
                "cuMemcpyDtoHAsync_v2(sync_single)",
            )?;
        }
        compute_stream.synchronize().map_err(Error::wrap)?;
        let src = &self.pool.pinned_rx.as_slice()[..page_bytes];
        layer.host_arena.ensure_page_mut(page_id).copy_from_slice(src);
        layer.table.mark_mirrored(page_id);
        self.pool
            .stats
            .d2h_bytes
            .fetch_add(page_bytes as u64, Ordering::Relaxed);
        Ok(())
    }
}

impl KvOffloadCache {
    /// Snapshot all 4-token KV pages belonging to `block_table` into CPU tensors (zero VRAM),
    /// flushing any open tail page from GPU into `HostPageArena` first.
    pub fn snapshot_blocks_to_cpu(
        &self,
        block_table: &[u32],
    ) -> Result<Vec<(usize, Tensor, Tensor)>> {
        let mut inner = self.lock_inner();
        inner.drain_pending_d2h()?;
        let pages_per_blk = inner.block_size / KV_PAGE_TOKENS;
        let page_bytes = inner.pool.page_bytes;
        let total_pages = block_table.len() * pages_per_blk;

        let mut unmirrored = Vec::new();
        for (layer_idx, layer_opt) in inner.layers.iter().enumerate() {
            if let Some(layer) = layer_opt {
                for &blk in block_table {
                    let base = blk as usize * pages_per_blk;
                    for p in 0..pages_per_blk {
                        let pid = base + p;
                        if let Some(slot) = layer.table.slot_of(pid) {
                            if !layer.table.is_mirrored(pid) {
                                unmirrored.push((layer_idx, pid, slot));
                            }
                        }
                    }
                }
            }
        }
        for (layer_idx, pid, slot) in unmirrored {
            inner.sync_mirror_single_page(layer_idx, pid, slot)?;
        }

        let mut out = Vec::new();
        for (layer_idx, layer_opt) in inner.layers.iter().enumerate() {
            let Some(layer) = layer_opt else {
                continue;
            };
            let mut buf = vec![0u8; total_pages * page_bytes];
            let mut idx = 0usize;
            for &blk in block_table {
                let base = blk as usize * pages_per_blk;
                for p in 0..pages_per_blk {
                    let pid = base + p;
                    if let Some(src) = layer.host_arena.get_page(pid) {
                        buf[idx * page_bytes..(idx + 1) * page_bytes].copy_from_slice(src);
                    }
                    idx += 1;
                }
            }
            let raw_t = Tensor::from_vec(buf, (total_pages, page_bytes), &Device::Cpu)?;
            let dummy = Tensor::zeros((1,), DType::U8, &Device::Cpu)?;
            out.push((layer_idx, raw_t, dummy));
        }
        Ok(out)
    }

    /// Restore a host-RAM prefix snapshot's 4-token pages into `HostPageArena` for `block_table`.
    pub fn restore_blocks_from_cpu(
        &self,
        block_table: &[u32],
        kv_layers: &[(usize, Tensor, Tensor)],
    ) -> Result<()> {
        let mut inner = self.lock_inner();
        inner.drain_pending_d2h()?;
        let pages_per_blk = inner.block_size / KV_PAGE_TOKENS;
        let page_bytes = inner.pool.page_bytes;
        let device = inner.pool.device.clone();

        let max_blk = block_table.iter().copied().max().unwrap_or(0) as usize;
        let needed_pages = (max_blk + 1) * pages_per_blk;

        for (layer_idx, raw_cpu, _) in kv_layers {
            let inner_ref = &mut *inner;
            let Some(Some(layer)) = inner_ref.layers.get_mut(*layer_idx) else {
                continue;
            };
            layer.ensure_page_capacity(needed_pages, &device)?;
            let bytes = raw_cpu.flatten_all()?.to_vec1::<u8>()?;
            let mut idx = 0usize;
            for &blk in block_table {
                let base = blk as usize * pages_per_blk;
                for p in 0..pages_per_blk {
                    let pid = base + p;
                    let off = idx * page_bytes;
                    if off + page_bytes <= bytes.len() {
                        layer
                            .host_arena
                            .ensure_page_mut(pid)
                            .copy_from_slice(&bytes[off..off + page_bytes]);
                        layer.table.reset_for_restore(pid);
                    }
                    idx += 1;
                }
            }
            let cmd_ring = &mut inner_ref.channel.cmd_ring;
            layer.flush_patches(&device, |dirty, tbl| cmd_ring.write_patches(dirty, tbl))?;
        }
        Ok(())
    }
}
