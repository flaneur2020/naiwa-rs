//! Unified GPU KV staging pool, pinned TX/RX DMA buffers, dedicated L1 [`DmaEngine`], and
//! D2H completion [`Fence`].

use std::sync::Arc;

use candle_core::cuda::cudarc::driver::sys;
use candle_core::{DType, Device, Error, Result, Tensor};
use naiwa_attn::qwen4_exp as kernels;

use crate::transport::{DmaEngine, Fence, HostBuf};

use super::config::{KvGeometry, KvOffloadConfig, KvOffloadStats, KV_PAGE_TOKENS};

/// Capacity of the shared pinned D2H receive buffer in 4-token pages (`512 * 8 KiB = 4 MiB`).
pub(crate) const D2H_RX_PAGES: usize = 512;

pub(crate) struct PendingD2h {
    pub(crate) layer_idx: usize,
    pub(crate) page_id: usize,
    pub(crate) rx_idx: usize,
}

pub(crate) struct KvStagingPool {
    pub(crate) device: Device,
    pub(crate) page_bytes: usize,
    pub(crate) max_stage_pages: usize,
    /// Unified GPU staging pool `[max_stage_pages, 2, n_kv_heads, 4, head_dim]`.
    pub(crate) kv_stage: Tensor,
    pub(crate) kv_stage_ptr: sys::CUdeviceptr,
    /// Page-locked H2D staging buffer (`max_stage_pages * page_bytes`).
    pub(crate) pinned_tx: HostBuf,
    /// Page-locked D2H write-through receive buffer (`D2H_RX_PAGES * page_bytes`).
    pub(crate) pinned_rx: HostBuf,
    /// Dedicated non-blocking L1 DMA engine overlapping KV PCIe/D2D transfers with compute.
    pub(crate) dma: DmaEngine,
    /// Recorded on `dma` when pending D2H mirrors into `pinned_rx` finish.
    pub(crate) d2h_done: Fence,
    /// In-flight D2H page copies waiting to be drained from `pinned_rx` into `HostPageArena`.
    pub(crate) pending_d2h: Vec<PendingD2h>,
    /// Reusable scratch for reading unique miss page IDs from the doorbell.
    pub(crate) miss_ids_scratch: Vec<i32>,
    pub(crate) stats: Arc<KvOffloadStats>,
}

impl KvStagingPool {
    pub(crate) fn new(
        geom: &KvGeometry,
        offload_cfg: KvOffloadConfig,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        let dma = DmaEngine::new(device)?
            .ok_or_else(|| Error::Msg("kv-offload requires a CUDA device".into()))?;
        let d2h_done = Fence::new(device)?;

        let max_stage_pages = offload_cfg.max_stage_pages.max(512);
        let page_bytes = geom.page_bytes(dtype);
        let kv_stage = Tensor::zeros(
            (
                max_stage_pages,
                2,
                geom.num_kv_heads,
                KV_PAGE_TOKENS,
                geom.head_dim,
            ),
            dtype,
            device,
        )?;
        let kv_stage_ptr = kernels::dev_ptr(&kv_stage)? as sys::CUdeviceptr;
        let pinned_tx = HostBuf::alloc_pinned(max_stage_pages * page_bytes)?;
        let pinned_rx = HostBuf::alloc_pinned(D2H_RX_PAGES * page_bytes)?;

        Ok(Self {
            device: device.clone(),
            page_bytes,
            max_stage_pages,
            kv_stage,
            kv_stage_ptr,
            pinned_tx,
            pinned_rx,
            dma,
            d2h_done,
            pending_d2h: Vec::new(),
            miss_ids_scratch: Vec::with_capacity(max_stage_pages),
            stats: Arc::new(KvOffloadStats::default()),
        })
    }
}
