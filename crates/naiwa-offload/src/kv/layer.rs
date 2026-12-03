//! Per-layer GPU resident KV pool binding Layer 2 [`PageSlotTable`] and [`HostPageArena`]
//! to device tensors (`gpu_pool`, `gpu_slot_of`) and async promotion synchronization.

use candle_core::cuda::cudarc::driver::{sys, CudaEvent};
use candle_core::{DType, Device, Error, Result, Tensor};
use naiwa_attn::qwen4_exp as kernels;

use crate::memory::{HostPageArena, PageSlotTable};

use super::channel::MappedCmdRing;
use super::config::{KvGeometry, KV_PAGE_TOKENS};

/// Initial per-layer `gpu_slot_of` table capacity in 4-token pages (16,384 tokens = 16 KiB).
const INITIAL_PAGE_TABLE_CAP: usize = 4096;

pub(crate) struct KvLayerOffload {
    /// Resident GPU KV pool `[gpu_slots, 2, n_kv_heads, 4, head_dim]`.
    pub(crate) gpu_pool: Tensor,
    pub(crate) gpu_pool_ptr: sys::CUdeviceptr,
    /// GPU slot lookup table `[cap_pages]` I32 (`-1` = host-only, `>= 0` = GPU slot).
    pub(crate) gpu_slot_of: Tensor,
    /// Host page-slot directory, CLOCK eviction state, pin epochs, and dirty patch queue.
    pub(crate) table: PageSlotTable,
    /// Signaled on `copy_stream` when async D2D promotions into `gpu_pool` finish.
    pub(crate) promo_done: CudaEvent,
    pub(crate) has_pending_promo: bool,
    /// Pageable host RAM KV arena for this layer.
    pub(crate) host_arena: HostPageArena,
}

impl KvLayerOffload {
    pub(crate) fn new(
        geom: &KvGeometry,
        gpu_slots: usize,
        page_bytes: usize,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        let cuda_dev = device.as_cuda_device()?;
        let cstream = cuda_dev.cuda_stream();
        let ctx = cstream.context();
        let promo_done = ctx
            .new_event(Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING))
            .map_err(Error::wrap)?;
        let gpu_pool = Tensor::zeros(
            (
                gpu_slots,
                2,
                geom.num_kv_heads,
                KV_PAGE_TOKENS,
                geom.head_dim,
            ),
            dtype,
            device,
        )?;
        let gpu_pool_ptr = kernels::dev_ptr(&gpu_pool)? as sys::CUdeviceptr;
        let table = PageSlotTable::new(gpu_slots, INITIAL_PAGE_TABLE_CAP);
        let gpu_slot_of = Tensor::from_slice(
            table.host_slot_table(),
            (INITIAL_PAGE_TABLE_CAP,),
            device,
        )?;

        Ok(Self {
            gpu_pool,
            gpu_pool_ptr,
            gpu_slot_of,
            table,
            promo_done,
            has_pending_promo: false,
            host_arena: HostPageArena::new(page_bytes),
        })
    }

    pub(crate) fn ensure_page_capacity(&mut self, needed_pages: usize, device: &Device) -> Result<()> {
        if self.table.ensure_capacity(needed_pages) {
            let host_tbl = self.table.host_slot_table();
            self.gpu_slot_of = Tensor::from_slice(host_tbl, (host_tbl.len(),), device)?;
        }
        Ok(())
    }

    pub(crate) fn flush_patches(
        &mut self,
        cmd_ring: &mut MappedCmdRing,
        device: &Device,
    ) -> Result<()> {
        let (dirty, host_tbl) = self.table.dedup_dirty_with_table();
        if dirty.is_empty() {
            return Ok(());
        }
        let n = dirty.len();
        if let Some((p_dev, v_dev)) = cmd_ring.write_patches(dirty, host_tbl) {
            self.table.clear_dirty();
            unsafe { kernels::kv_patch_table_raw(&self.gpu_slot_of, p_dev, v_dev, n) }
        } else {
            // Bulk invalidation (>1024 pages): upload full host mirror in one shot.
            let cap = host_tbl.len();
            self.gpu_slot_of = Tensor::from_slice(host_tbl, (cap,), device)?;
            self.table.clear_dirty();
            Ok(())
        }
    }
}
