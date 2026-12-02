//! Prefix-cache snapshot and restore helpers for [`KvOffloadCache`].

use std::sync::atomic::Ordering;

use candle_core::cuda::cudarc::driver::sys;
use candle_core::{DType, Device, Error, Result, Tensor};

use super::config::KV_PAGE_TOKENS;
use super::manager::{KvOffloadCache, KvOffloadInner};
use super::transport::cu_check;

impl KvOffloadInner {
    /// Copy a single page synchronously from GPU `gpu_pool[slot]` into `HostKvArena[page_id]`
    /// (used when capturing a prefix snapshot's unmirrored open tail page).
    fn sync_mirror_single_page(
        &mut self,
        layer_idx: usize,
        page_id: usize,
        slot: usize,
    ) -> Result<()> {
        self.drain_pending_d2h()?;
        let cuda_dev = self.shared.device.as_cuda_device()?;
        let compute_stream = cuda_dev.cuda_stream();
        compute_stream
            .context()
            .bind_to_thread()
            .map_err(Error::wrap)?;
        let page_bytes = self.shared.page_bytes;
        let layer = self.layers[layer_idx]
            .as_mut()
            .ok_or_else(|| Error::Msg(format!("missing offload KV layer {layer_idx}")))?;
        let src_ptr = layer.gpu_pool_ptr + (slot * page_bytes) as u64;
        let rx_ptr = self.shared.pinned_rx.raw_ptr() as *mut core::ffi::c_void;
        let rc = unsafe {
            sys::cuMemcpyDtoHAsync_v2(rx_ptr, src_ptr, page_bytes, compute_stream.cu_stream())
        };
        cu_check(rc, "cuMemcpyDtoHAsync_v2(sync_single)")?;
        compute_stream.synchronize().map_err(Error::wrap)?;
        let src = &self.shared.pinned_rx.as_slice()[..page_bytes];
        layer.host_arena.ensure_page_mut(page_id).copy_from_slice(src);
        if page_id < layer.page_in_host.len() {
            layer.page_in_host[page_id] = true;
        }
        self.shared
            .stats
            .d2h_bytes
            .fetch_add(page_bytes as u64, Ordering::Relaxed);
        Ok(())
    }
}

impl KvOffloadCache {
    /// Snapshot all 4-token KV pages belonging to `block_table` into CPU tensors (zero VRAM),
    /// flushing any open tail page from GPU into `HostKvArena` first.
    pub fn snapshot_blocks_to_cpu(
        &self,
        block_table: &[u32],
    ) -> Result<Vec<(usize, Tensor, Tensor)>> {
        let mut inner = self.lock_inner();
        inner.drain_pending_d2h()?;
        let pages_per_blk = inner.block_size / KV_PAGE_TOKENS;
        let page_bytes = inner.shared.page_bytes;
        let total_pages = block_table.len() * pages_per_blk;

        let mut unmirrored = Vec::new();
        for (layer_idx, layer_opt) in inner.layers.iter().enumerate() {
            if let Some(layer) = layer_opt {
                for &blk in block_table {
                    let base = blk as usize * pages_per_blk;
                    for p in 0..pages_per_blk {
                        let pid = base + p;
                        if pid < layer.host_gpu_slot_of.len()
                            && layer.host_gpu_slot_of[pid] >= 0
                            && !layer.page_in_host[pid]
                        {
                            unmirrored.push((
                                layer_idx,
                                pid,
                                layer.host_gpu_slot_of[pid] as usize,
                            ));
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

    /// Restore a host-RAM prefix snapshot's 4-token pages into `HostKvArena` for `block_table`.
    pub fn restore_blocks_from_cpu(
        &self,
        block_table: &[u32],
        kv_layers: &[(usize, Tensor, Tensor)],
    ) -> Result<()> {
        let mut inner = self.lock_inner();
        inner.drain_pending_d2h()?;
        let pages_per_blk = inner.block_size / KV_PAGE_TOKENS;
        let page_bytes = inner.shared.page_bytes;
        let device = inner.shared.device.clone();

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
                        let old_s = layer.host_gpu_slot_of[pid];
                        if old_s >= 0 {
                            let su = old_s as usize;
                            layer.host_gpu_slot_of[pid] = -1;
                            layer.dirty_pages.push(pid as i32);
                            layer.slot_owner[su] = -1;
                            layer.slot_ref[su] = 0;
                            layer.slot_pin_epoch[su] = 0;
                            layer.free_slots.push(su);
                        }
                        layer
                            .host_arena
                            .ensure_page_mut(pid)
                            .copy_from_slice(&bytes[off..off + page_bytes]);
                        layer.page_in_host[pid] = true;
                        layer.miss_streak[pid] = 0;
                    }
                    idx += 1;
                }
            }
            layer.flush_patches(&mut inner_ref.shared.cmd_ring, &device)?;
        }
        Ok(())
    }
}
