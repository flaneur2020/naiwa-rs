//! Shared GPU KV staging pool, dedicated non-blocking copy stream, events, and pinned buffers.

use std::sync::Arc;

use candle_core::cuda::cudarc::driver::{sys, CudaEvent, CudaStream};
use candle_core::{DType, Device, Error, Result, Tensor};
use naiwa_attn::qwen4_exp as kernels;

use crate::transport::PinnedHostBuf;

use super::channel::{MappedCmdRing, MappedDoorbell};
use super::config::{KvGeometry, KvOffloadConfig, KvOffloadStats, KV_PAGE_TOKENS};

/// Capacity of the shared pinned D2H receive buffer in 4-token pages (`512 * 8 KiB = 4 MiB`).
pub(crate) const D2H_RX_PAGES: usize = 512;

pub(crate) struct PendingD2h {
    pub(crate) layer_idx: usize,
    pub(crate) page_id: usize,
    pub(crate) rx_idx: usize,
}

pub(crate) struct KvOffloadShared {
    pub(crate) device: Device,
    pub(crate) page_bytes: usize,
    pub(crate) max_stage_pages: usize,
    /// Unified GPU staging pool `[max_stage_pages, 2, n_kv_heads, 4, head_dim]`.
    pub(crate) kv_stage: Tensor,
    pub(crate) kv_stage_ptr: sys::CUdeviceptr,
    /// Page-locked H2D staging buffer (`max_stage_pages * page_bytes`).
    pub(crate) pinned_tx: PinnedHostBuf,
    /// Page-locked D2H write-through receive buffer (`D2H_RX_PAGES * page_bytes`).
    pub(crate) pinned_rx: PinnedHostBuf,
    /// Mapped host doorbell shared across attention layers.
    pub(crate) doorbell: MappedDoorbell,
    /// Mapped zero-sync command ring for `write_slots_4` and `gpu_slot_of` patches.
    pub(crate) cmd_ring: MappedCmdRing,
    next_doorbell_seq: u32,
    /// Dedicated non-blocking copy stream overlapping PCIe DMA with compute.
    pub(crate) copy_stream: Arc<CudaStream>,
    /// Signaled on `copy_stream` when H2D miss staging into `kv_stage` finishes.
    pub(crate) kv_stage_done: CudaEvent,
    /// Signaled on `compute_stream` when `kv_stage` reads and `gpu_pool` reads/writes finish.
    pub(crate) compute_layer_done: CudaEvent,
    /// Signaled on `copy_stream` when pending D2H mirrors into `pinned_rx` finish.
    pub(crate) d2h_done: CudaEvent,
    /// In-flight D2H page copies waiting to be drained from `pinned_rx` into `HostKvArena`.
    pub(crate) pending_d2h: Vec<PendingD2h>,
    /// Reusable scratch for reading unique miss page IDs from the doorbell.
    pub(crate) miss_ids_scratch: Vec<i32>,
    pub(crate) stats: Arc<KvOffloadStats>,
}

impl KvOffloadShared {
    pub(crate) fn new(
        geom: &KvGeometry,
        offload_cfg: KvOffloadConfig,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        let cuda_dev = device.as_cuda_device()?;
        let cstream = cuda_dev.cuda_stream();
        let ctx = cstream.context();
        ctx.bind_to_thread().map_err(Error::wrap)?;
        let copy_stream = ctx.new_stream().map_err(Error::wrap)?;
        let ev_flags = Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING);
        let kv_stage_done = ctx.new_event(ev_flags).map_err(Error::wrap)?;
        let compute_layer_done = ctx.new_event(ev_flags).map_err(Error::wrap)?;
        let d2h_done = ctx.new_event(ev_flags).map_err(Error::wrap)?;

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
        let pinned_tx = PinnedHostBuf::alloc(max_stage_pages * page_bytes)?;
        let pinned_rx = PinnedHostBuf::alloc(D2H_RX_PAGES * page_bytes)?;
        let doorbell = MappedDoorbell::alloc(max_stage_pages)?;
        let cmd_ring = MappedCmdRing::alloc()?;

        Ok(Self {
            device: device.clone(),
            page_bytes,
            max_stage_pages,
            kv_stage,
            kv_stage_ptr,
            pinned_tx,
            pinned_rx,
            doorbell,
            cmd_ring,
            next_doorbell_seq: 0,
            copy_stream,
            kv_stage_done,
            compute_layer_done,
            d2h_done,
            pending_d2h: Vec::new(),
            miss_ids_scratch: Vec::with_capacity(max_stage_pages),
            stats: Arc::new(KvOffloadStats::default()),
        })
    }

    pub(crate) fn alloc_doorbell_seq(&mut self) -> u32 {
        self.next_doorbell_seq = self.next_doorbell_seq.wrapping_add(1).max(1);
        self.next_doorbell_seq
    }
}
