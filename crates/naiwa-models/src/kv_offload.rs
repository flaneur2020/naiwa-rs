//! Host-RAM sparse KV cache offloading (`--kv-offload`) with parallel GPU-resident compute
//! and staged PCIe streaming over a dedicated non-blocking CUDA copy stream.
//!
//! Each QSA 4-token compressed block is stored as a contiguous `8 KiB` interleaved KV page
//! (`[2, n_kv_heads, 4, head_dim]` BF16/F16) so every H2D miss transfer, D2H write-through
//! mirror, and D2D promotion executes as a single DMA operation while keeping 128-bit vectorized
//! loads for both K and V in the CUDA attention kernels.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

#[cfg(feature = "cuda")]
use std::sync::Mutex;

use candle_core::{DType, Device, Result, Tensor};

use crate::qwen4_exp::config::{LayerType, Qwen4ExpConfig};

/// Default GPU resident KV pool budget across all QSA layers (MiB) when `--kv-offload` is enabled.
pub const DEFAULT_GPU_KV_MB: usize = 256;

/// Default unified GPU KV staging pool capacity in 4-token pages (`2048 * 8 KiB = 16 MiB` shared).
pub const DEFAULT_MAX_STAGE_PAGES: usize = 2048;

/// QSA compression ratio (tokens per KV page).
pub const KV_PAGE_TOKENS: usize = 4;

/// Configuration for host-RAM sparse KV cache offloading.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvOffloadConfig {
    /// Total GPU resident KV pool budget across all QSA layers (MiB).
    pub gpu_kv_mb: usize,
    /// Shared GPU staging pool capacity in 4-token pages (`>= 512`, default `2048`).
    pub max_stage_pages: usize,
}

impl Default for KvOffloadConfig {
    fn default() -> Self {
        Self {
            gpu_kv_mb: DEFAULT_GPU_KV_MB,
            max_stage_pages: DEFAULT_MAX_STAGE_PAGES,
        }
    }
}

impl KvOffloadConfig {
    pub fn with_gpu_kv_mb(gpu_kv_mb: usize) -> Self {
        Self {
            gpu_kv_mb: gpu_kv_mb.max(16),
            max_stage_pages: DEFAULT_MAX_STAGE_PAGES,
        }
    }

    /// Compute GPU resident 4-token slots per QSA layer for this config and model geometry.
    pub fn gpu_slots_per_layer(
        &self,
        cfg: &Qwen4ExpConfig,
        has_mtp: bool,
        dtype: DType,
    ) -> usize {
        let qsa_layers = cfg
            .layer_types
            .iter()
            .filter(|t| matches!(t, LayerType::FullAttention))
            .count()
            + usize::from(has_mtp);
        let page_bytes =
            2 * cfg.num_key_value_heads * KV_PAGE_TOKENS * cfg.head_dim * dtype.size_in_bytes();
        let total_bytes = self.gpu_kv_mb * 1024 * 1024;
        let per_layer_bytes = total_bytes / qsa_layers.max(1);
        (per_layer_bytes / page_bytes.max(1)).max(64)
    }

    /// Estimate fixed GPU VRAM bytes consumed by offloaded KV pools, shared staging pool,
    /// dynamic `block_keys` budget, and slot tables.
    pub fn estimate_kv_vram_bytes(
        &self,
        cfg: &Qwen4ExpConfig,
        has_mtp: bool,
        num_blocks: usize,
        block_size: usize,
        max_seqs: usize,
        dtype: DType,
    ) -> usize {
        let elem = dtype.size_in_bytes();
        let qsa_layers = cfg
            .layer_types
            .iter()
            .filter(|t| matches!(t, LayerType::FullAttention))
            .count()
            + usize::from(has_mtp);
        let page_bytes = 2 * cfg.num_key_value_heads * KV_PAGE_TOKENS * cfg.head_dim * elem;
        let gpu_slots = self.gpu_slots_per_layer(cfg, has_mtp, dtype);
        let resident_bytes = qsa_layers * gpu_slots * page_bytes;
        let stage_bytes = self.max_stage_pages * page_bytes;
        // Reserve GPU `block_keys` up to min(requested context, 64K tokens) plus slot tables & O(1) aux rings.
        let total_pages = (num_blocks * block_size) / KV_PAGE_TOKENS;
        let reserve_pages = total_pages.min(16_384);
        let bk_bytes = qsa_layers * reserve_pages * cfg.qsa.head_dim * elem;
        let slot_table_bytes = qsa_layers * total_pages.max(4096) * 4;
        let aux_ring_bytes =
            qsa_layers * max_seqs.max(1) * 32 * (cfg.qsa.head_dim + cfg.rotary_dim) * elem;
        resident_bytes + stage_bytes + bk_bytes + slot_table_bytes + aux_ring_bytes
    }
}

/// Snapshot of runtime KV offload counters for telemetry / logging.
#[derive(Clone, Copy, Debug, Default)]
pub struct KvOffloadStatsSnapshot {
    pub hits: u64,
    pub misses: u64,
    pub staged_bytes: u64,
    pub d2h_bytes: u64,
    pub promotions: u64,
    pub evictions: u64,
    pub overflow_splits: u64,
}

impl KvOffloadStatsSnapshot {
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            1.0
        } else {
            self.hits as f64 / total as f64
        }
    }
}

/// Atomic telemetry counters shared across all QSA layers.
#[derive(Default)]
pub struct KvOffloadStats {
    pub hits: AtomicU64,
    pub misses: AtomicU64,
    pub staged_bytes: AtomicU64,
    pub d2h_bytes: AtomicU64,
    pub promotions: AtomicU64,
    pub evictions: AtomicU64,
    pub overflow_splits: AtomicU64,
}

impl KvOffloadStats {
    pub fn snapshot(&self) -> KvOffloadStatsSnapshot {
        KvOffloadStatsSnapshot {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            staged_bytes: self.staged_bytes.load(Ordering::Relaxed),
            d2h_bytes: self.d2h_bytes.load(Ordering::Relaxed),
            promotions: self.promotions.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
            overflow_splits: self.overflow_splits.load(Ordering::Relaxed),
        }
    }
}

/// Host-RAM paged KV arena backed by lazily-allocated 8 MiB slabs of normal pageable memory.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) struct HostKvArena {
    slabs: Vec<Option<Vec<u8>>>,
    page_bytes: usize,
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
impl HostKvArena {
    const SLAB_PAGES: usize = 1024;

    pub(crate) fn new(page_bytes: usize) -> Self {
        Self {
            slabs: Vec::new(),
            page_bytes,
        }
    }

    pub(crate) fn ensure_page_mut(&mut self, page_id: usize) -> &mut [u8] {
        let slab_idx = page_id / Self::SLAB_PAGES;
        let off = (page_id % Self::SLAB_PAGES) * self.page_bytes;
        if slab_idx >= self.slabs.len() {
            self.slabs.resize_with(slab_idx + 1, || None);
        }
        let slab = self.slabs[slab_idx]
            .get_or_insert_with(|| vec![0u8; Self::SLAB_PAGES * self.page_bytes]);
        &mut slab[off..off + self.page_bytes]
    }

    pub(crate) fn get_page(&self, page_id: usize) -> Option<&[u8]> {
        let slab_idx = page_id / Self::SLAB_PAGES;
        let off = (page_id % Self::SLAB_PAGES) * self.page_bytes;
        let slab = self.slabs.get(slab_idx)?.as_ref()?;
        Some(&slab[off..off + self.page_bytes])
    }

    #[allow(dead_code)]
    pub(crate) fn allocated_bytes(&self) -> usize {
        self.slabs
            .iter()
            .filter_map(|s| s.as_ref().map(Vec::len))
            .sum()
    }
}

#[cfg(feature = "cuda")]
mod cuda_impl {
    use super::*;
    use candle_core::cuda::cudarc::driver::{sys, CudaEvent, CudaStream};
    use candle_core::Error;
    use naiwa_attn::qwen4_exp as kernels;
    use naiwa_attn::PagedAttnMeta;

    /// Capacity of the shared pinned D2H receive buffer in 4-token pages (`512 * 8 KiB = 4 MiB`).
    const D2H_RX_PAGES: usize = 512;
    /// Maximum 2-hit host->GPU promotions scheduled per QSA layer step.
    const MAX_PROMOTIONS_PER_STEP: usize = 16;
    /// Initial per-layer `gpu_slot_of` table capacity in 4-token pages (16,384 tokens = 16 KiB).
    const INITIAL_PAGE_TABLE_CAP: usize = 4096;
    /// Sink pages pinned at the beginning of every active sequence (`4 * 4 = 16` tokens).
    const PIN_SINK_PAGES: usize = 4;
    /// Recent tail window pinned at the end of every active sequence (`64 * 4 = 256` tokens).
    const PIN_TAIL_PAGES: usize = 64;

    fn cu_check(rc: sys::CUresult, ctx: &str) -> Result<()> {
        if rc == sys::CUresult::CUDA_SUCCESS {
            Ok(())
        } else {
            candle_core::bail!("kv-offload CUDA driver error in {ctx}: {rc:?}")
        }
    }

    /// Page-locked host buffer allocated via `cuMemHostAlloc`.
    struct PinnedHostBuf {
        ptr: *mut u8,
        len: usize,
    }

    // SAFETY: Exclusively accessed under `KvOffloadCache`'s mutex, ordered against CUDA streams by events.
    unsafe impl Send for PinnedHostBuf {}
    unsafe impl Sync for PinnedHostBuf {}

    impl PinnedHostBuf {
        fn alloc(len: usize) -> Result<Self> {
            let mut raw: *mut core::ffi::c_void = std::ptr::null_mut();
            let rc = unsafe {
                sys::cuMemHostAlloc(&mut raw, len, sys::CU_MEMHOSTALLOC_PORTABLE)
            };
            cu_check(rc, "cuMemHostAlloc(pinned)")?;
            unsafe { std::ptr::write_bytes(raw, 0, len) };
            Ok(Self {
                ptr: raw.cast(),
                len,
            })
        }

        fn as_mut_slice(&mut self) -> &mut [u8] {
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
        }

        fn as_slice(&self) -> &[u8] {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    impl Drop for PinnedHostBuf {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                let _ = unsafe { sys::cuMemFreeHost(self.ptr.cast()) };
            }
        }
    }

    /// Mapped pinned doorbell buffer (`[seq, n_unique, overflow, total_hits]` + `page_ids[max_stage]`).
    struct MappedDoorbell {
        host: *mut u8,
        dev: sys::CUdeviceptr,
        max_stage_pages: usize,
    }

    unsafe impl Send for MappedDoorbell {}
    unsafe impl Sync for MappedDoorbell {}

    impl MappedDoorbell {
        const HEADER_BYTES: usize = 16;

        fn alloc(max_stage_pages: usize) -> Result<Self> {
            let len = Self::HEADER_BYTES + max_stage_pages * std::mem::size_of::<i32>();
            let mut raw: *mut core::ffi::c_void = std::ptr::null_mut();
            let flags = sys::CU_MEMHOSTALLOC_DEVICEMAP | sys::CU_MEMHOSTALLOC_PORTABLE;
            let rc = unsafe { sys::cuMemHostAlloc(&mut raw, len, flags) };
            cu_check(rc, "cuMemHostAlloc(doorbell)")?;
            let mut dev: sys::CUdeviceptr = 0;
            let rc2 = unsafe { sys::cuMemHostGetDevicePointer_v2(&mut dev, raw, 0) };
            if rc2 != sys::CUresult::CUDA_SUCCESS {
                let _ = unsafe { sys::cuMemFreeHost(raw) };
                cu_check(rc2, "cuMemHostGetDevicePointer_v2")?;
            }
            unsafe { std::ptr::write_bytes(raw, 0, len) };
            Ok(Self {
                host: raw.cast(),
                dev,
                max_stage_pages,
            })
        }

        fn hdr_dev_ptr(&self) -> *mut u32 {
            self.dev as *mut u32
        }

        fn pages_dev_ptr(&self) -> *mut i32 {
            (self.dev + Self::HEADER_BYTES as u64) as *mut i32
        }

        /// Spin-wait until the partition kernel publishes `seq >= target_seq`.
        /// Returns `(n_unique_misses, overflow, total_hits)`.
        fn wait_seq(&self, target_seq: u32) -> (usize, bool, u32) {
            let seq_ptr = self.host as *const u32;
            let mut spins = 0u32;
            loop {
                let cur = unsafe { std::ptr::read_volatile(seq_ptr) };
                if cur >= target_seq {
                    break;
                }
                if spins < 200_000 {
                    spins += 1;
                    std::hint::spin_loop();
                } else {
                    std::thread::sleep(std::time::Duration::from_micros(5));
                }
            }
            std::sync::atomic::fence(Ordering::Acquire);
            let hdr = self.host as *const u32;
            let n_unique = unsafe { std::ptr::read_volatile(hdr.add(1)) } as usize;
            let overflow = unsafe { std::ptr::read_volatile(hdr.add(2)) } != 0;
            let total_hits = unsafe { std::ptr::read_volatile(hdr.add(3)) };
            (n_unique.min(self.max_stage_pages), overflow, total_hits)
        }

        fn read_pages(&self, n_unique: usize, dst: &mut Vec<i32>) {
            dst.clear();
            if n_unique == 0 {
                return;
            }
            let src = unsafe {
                std::slice::from_raw_parts(
                    self.host.add(Self::HEADER_BYTES) as *const i32,
                    n_unique,
                )
            };
            dst.extend_from_slice(src);
        }
    }

    impl Drop for MappedDoorbell {
        fn drop(&mut self) {
            if !self.host.is_null() {
                let _ = unsafe { sys::cuMemFreeHost(self.host.cast()) };
            }
        }
    }

    /// Lock-free 32-slot ring of mapped pinned host buffers for zero-sync `write_slots_4` and
    /// `gpu_slot_of` patches (eliminates ~26-39 `cuStreamSynchronize` stalls per decode step).
    struct MappedCmdRing {
        host: *mut i32,
        dev: sys::CUdeviceptr,
        cursor: usize,
    }

    unsafe impl Send for MappedCmdRing {}
    unsafe impl Sync for MappedCmdRing {}

    impl MappedCmdRing {
        const SLOTS: usize = 32;
        const MAX_WRITE_SLOTS: usize = 2048;
        const MAX_PATCHES: usize = 1024;
        const INTS_PER_SLOT: usize = Self::MAX_WRITE_SLOTS + 2 * Self::MAX_PATCHES;

        fn alloc() -> Result<Self> {
            let total_bytes = Self::SLOTS * Self::INTS_PER_SLOT * std::mem::size_of::<i32>();
            let mut raw: *mut core::ffi::c_void = std::ptr::null_mut();
            let flags = sys::CU_MEMHOSTALLOC_DEVICEMAP | sys::CU_MEMHOSTALLOC_PORTABLE;
            let rc = unsafe { sys::cuMemHostAlloc(&mut raw, total_bytes, flags) };
            cu_check(rc, "cuMemHostAlloc(cmd_ring)")?;
            let mut dev: sys::CUdeviceptr = 0;
            let rc2 = unsafe { sys::cuMemHostGetDevicePointer_v2(&mut dev, raw, 0) };
            if rc2 != sys::CUresult::CUDA_SUCCESS {
                let _ = unsafe { sys::cuMemFreeHost(raw) };
                cu_check(rc2, "cuMemHostGetDevicePointer_v2(cmd_ring)")?;
            }
            unsafe { std::ptr::write_bytes(raw, 0, total_bytes) };
            Ok(Self {
                host: raw.cast(),
                dev,
                cursor: 0,
            })
        }

        /// Claim the next ring slot and copy `write_slots_4` into it (returns device pointer).
        fn write_slots(&mut self, slots: &[i32]) -> Option<*const i32> {
            if slots.len() > Self::MAX_WRITE_SLOTS {
                return None;
            }
            let slot = self.cursor;
            self.cursor = (self.cursor + 1) % Self::SLOTS;
            let base_ints = slot * Self::INTS_PER_SLOT;
            unsafe {
                let dst = std::slice::from_raw_parts_mut(self.host.add(base_ints), slots.len());
                dst.copy_from_slice(slots);
            }
            std::sync::atomic::fence(Ordering::Release);
            let dev_ptr = self.dev + (base_ints * std::mem::size_of::<i32>()) as u64;
            Some(dev_ptr as *const i32)
        }

        /// Claim the next ring slot and write `(pids, vals)` into it (returns device pointers).
        fn write_patches(
            &mut self,
            pids: &[i32],
            host_table: &[i32],
        ) -> Option<(*const i32, *const i32)> {
            let n = pids.len();
            if n > Self::MAX_PATCHES {
                return None;
            }
            let slot = self.cursor;
            self.cursor = (self.cursor + 1) % Self::SLOTS;
            let pid_off = slot * Self::INTS_PER_SLOT + Self::MAX_WRITE_SLOTS;
            let val_off = pid_off + Self::MAX_PATCHES;
            unsafe {
                let dst_p = std::slice::from_raw_parts_mut(self.host.add(pid_off), n);
                let dst_v = std::slice::from_raw_parts_mut(self.host.add(val_off), n);
                for (i, &pid) in pids.iter().enumerate() {
                    dst_p[i] = pid;
                    dst_v[i] = host_table[pid as usize];
                }
            }
            std::sync::atomic::fence(Ordering::Release);
            let p_dev = (self.dev + (pid_off * std::mem::size_of::<i32>()) as u64) as *const i32;
            let v_dev = (self.dev + (val_off * std::mem::size_of::<i32>()) as u64) as *const i32;
            Some((p_dev, v_dev))
        }
    }

    impl Drop for MappedCmdRing {
        fn drop(&mut self) {
            if !self.host.is_null() {
                let _ = unsafe { sys::cuMemFreeHost(self.host.cast()) };
            }
        }
    }

    struct PendingD2h {
        layer_idx: usize,
        page_id: usize,
        rx_idx: usize,
    }

    struct KvOffloadShared {
        device: Device,
        page_bytes: usize,
        max_stage_pages: usize,
        /// Unified GPU staging pool `[max_stage_pages, 2, n_kv_heads, 4, head_dim]`.
        kv_stage: Tensor,
        kv_stage_ptr: sys::CUdeviceptr,
        /// Page-locked H2D staging buffer (`max_stage_pages * page_bytes`).
        pinned_tx: PinnedHostBuf,
        /// Page-locked D2H write-through receive buffer (`D2H_RX_PAGES * page_bytes`).
        pinned_rx: PinnedHostBuf,
        /// Mapped host doorbell shared across QSA layers.
        doorbell: MappedDoorbell,
        /// Mapped zero-sync command ring for `write_slots_4` and `gpu_slot_of` patches.
        cmd_ring: MappedCmdRing,
        next_doorbell_seq: u32,
        /// Dedicated non-blocking copy stream overlapping PCIe DMA with compute.
        copy_stream: Arc<CudaStream>,
        /// Signaled on `copy_stream` when H2D miss staging into `kv_stage` finishes.
        kv_stage_done: CudaEvent,
        /// Signaled on `compute_stream` when `kv_stage` reads and `gpu_pool` reads/writes finish.
        compute_layer_done: CudaEvent,
        /// Signaled on `copy_stream` when pending D2H mirrors into `pinned_rx` finish.
        d2h_done: CudaEvent,
        /// In-flight D2H page copies waiting to be drained from `pinned_rx` into `HostKvArena`.
        pending_d2h: Vec<PendingD2h>,
        /// Reusable scratch for reading unique miss page IDs from the doorbell.
        miss_ids_scratch: Vec<i32>,
        stats: Arc<KvOffloadStats>,
    }

    impl KvOffloadShared {
        fn new(
            cfg: &Qwen4ExpConfig,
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
            let page_bytes =
                2 * cfg.num_key_value_heads * KV_PAGE_TOKENS * cfg.head_dim * dtype.size_in_bytes();
            let kv_stage = Tensor::zeros(
                (
                    max_stage_pages,
                    2,
                    cfg.num_key_value_heads,
                    KV_PAGE_TOKENS,
                    cfg.head_dim,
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

        fn alloc_doorbell_seq(&mut self) -> u32 {
            self.next_doorbell_seq = self.next_doorbell_seq.wrapping_add(1).max(1);
            self.next_doorbell_seq
        }
    }

    struct KvLayerOffload {
        /// Resident GPU KV pool `[gpu_slots, 2, n_kv_heads, 4, head_dim]`.
        gpu_pool: Tensor,
        gpu_pool_ptr: sys::CUdeviceptr,
        gpu_slots: usize,
        /// GPU slot lookup table `[cap_pages]` I32 (`-1` = host-only, `>= 0` = GPU slot).
        gpu_slot_of: Tensor,
        /// Authoritative host mirror of `gpu_slot_of`.
        host_gpu_slot_of: Vec<i32>,
        /// Which logical `page_id` occupies GPU slot `s` (`-1` = free).
        slot_owner: Vec<i32>,
        /// CLOCK second-chance reference bits per GPU slot.
        slot_ref: Vec<u8>,
        /// Current step pin epoch per GPU slot (slots with `slot_pin_epoch == pin_epoch` cannot be evicted).
        slot_pin_epoch: Vec<u32>,
        pin_epoch: u32,
        /// Free GPU slot indices.
        free_slots: Vec<usize>,
        /// CLOCK eviction hand.
        clock_hand: usize,
        /// Whether `page_id` has an up-to-date copy in `host_arena`.
        page_in_host: Vec<bool>,
        /// Consecutive miss counter for 2-hit promotion filter.
        miss_streak: Vec<u8>,
        /// Dirty logical `page_id`s whose `host_gpu_slot_of[pid]` must be synced to GPU.
        /// Deduplicated before launch so `kv_patch_table` never has parallel-write races.
        dirty_pages: Vec<i32>,
        /// Signaled on `copy_stream` when async D2D promotions into `gpu_pool` finish.
        promo_done: CudaEvent,
        has_pending_promo: bool,
        /// Pageable host RAM KV arena for this layer.
        host_arena: HostKvArena,
    }

    impl KvLayerOffload {
        fn new(
            cfg: &Qwen4ExpConfig,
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
                    cfg.num_key_value_heads,
                    KV_PAGE_TOKENS,
                    cfg.head_dim,
                ),
                dtype,
                device,
            )?;
            let gpu_pool_ptr = kernels::dev_ptr(&gpu_pool)? as sys::CUdeviceptr;
            let host_gpu_slot_of = vec![-1i32; INITIAL_PAGE_TABLE_CAP];
            let gpu_slot_of =
                Tensor::from_slice(&host_gpu_slot_of, (INITIAL_PAGE_TABLE_CAP,), device)?;

            Ok(Self {
                gpu_pool,
                gpu_pool_ptr,
                gpu_slots,
                gpu_slot_of,
                host_gpu_slot_of,
                slot_owner: vec![-1i32; gpu_slots],
                slot_ref: vec![0u8; gpu_slots],
                slot_pin_epoch: vec![0u32; gpu_slots],
                pin_epoch: 1,
                free_slots: (0..gpu_slots).rev().collect(),
                clock_hand: 0,
                page_in_host: vec![false; INITIAL_PAGE_TABLE_CAP],
                miss_streak: vec![0u8; INITIAL_PAGE_TABLE_CAP],
                dirty_pages: Vec::new(),
                promo_done,
                has_pending_promo: false,
                host_arena: HostKvArena::new(page_bytes),
            })
        }

        fn ensure_page_capacity(&mut self, needed_pages: usize, device: &Device) -> Result<()> {
            if needed_pages <= self.host_gpu_slot_of.len() {
                return Ok(());
            }
            let new_cap = (self.host_gpu_slot_of.len() * 2)
                .max(needed_pages)
                .next_multiple_of(1024);
            self.host_gpu_slot_of.resize(new_cap, -1);
            self.page_in_host.resize(new_cap, false);
            self.miss_streak.resize(new_cap, 0);
            // Upload full updated host mirror and clear dirty list (all reflected in new table).
            self.gpu_slot_of = Tensor::from_slice(&self.host_gpu_slot_of, (new_cap,), device)?;
            self.dirty_pages.clear();
            Ok(())
        }

        fn flush_patches(&mut self, cmd_ring: &mut MappedCmdRing, device: &Device) -> Result<()> {
            if self.dirty_pages.is_empty() {
                return Ok(());
            }
            // Deduplicate so every GPU thread writes to a distinct `gpu_slot_of[pid]` with its
            // authoritative latest value from `host_gpu_slot_of` (zero parallel-write races!).
            self.dirty_pages.sort_unstable();
            self.dirty_pages.dedup();
            let n = self.dirty_pages.len();
            if let Some((p_dev, v_dev)) = cmd_ring.write_patches(&self.dirty_pages, &self.host_gpu_slot_of) {
                self.dirty_pages.clear();
                unsafe { kernels::kv_patch_table_raw(&self.gpu_slot_of, p_dev, v_dev, n) }
            } else {
                // Bulk invalidation (>1024 pages): upload full host mirror in one shot.
                self.dirty_pages.clear();
                let cap = self.host_gpu_slot_of.len();
                self.gpu_slot_of = Tensor::from_slice(&self.host_gpu_slot_of, (cap,), device)?;
                Ok(())
            }
        }

        fn next_pin_epoch(&mut self) -> u32 {
            self.pin_epoch = self.pin_epoch.wrapping_add(1);
            if self.pin_epoch == 0 {
                self.slot_pin_epoch.fill(0);
                self.pin_epoch = 1;
            }
            self.pin_epoch
        }

        fn pin_page(&mut self, page_id: usize) {
            if page_id < self.host_gpu_slot_of.len() {
                let s = self.host_gpu_slot_of[page_id];
                if s >= 0 {
                    let s = s as usize;
                    self.slot_pin_epoch[s] = self.pin_epoch;
                    self.slot_ref[s] = 1;
                }
            }
        }

        /// Acquire a GPU slot (free list first, else CLOCK evict an unpinned, host-mirrored slot).
        /// Returns `Some((slot, evicted_page_id))` or `None` if all slots are pinned/unmirrored.
        fn acquire_slot(
            &mut self,
            allow_evict_unmirrored: bool,
            stats: &KvOffloadStats,
        ) -> Option<(usize, Option<usize>)> {
            if let Some(s) = self.free_slots.pop() {
                return Some((s, None));
            }
            let n = self.gpu_slots;
            // Two sweeps for CLOCK second-chance
            for _ in 0..(2 * n) {
                let s = self.clock_hand;
                self.clock_hand = (s + 1) % n;
                if self.slot_pin_epoch[s] == self.pin_epoch {
                    continue;
                }
                let owner = self.slot_owner[s];
                if owner < 0 {
                    return Some((s, None));
                }
                let owner_u = owner as usize;
                if !allow_evict_unmirrored && !self.page_in_host[owner_u] {
                    continue;
                }
                if self.slot_ref[s] != 0 {
                    self.slot_ref[s] = 0;
                    continue;
                }
                // Evict `owner_u` from GPU slot `s`
                self.host_gpu_slot_of[owner_u] = -1;
                self.dirty_pages.push(owner);
                self.slot_owner[s] = -1;
                stats.evictions.fetch_add(1, Ordering::Relaxed);
                return Some((s, Some(owner_u)));
            }
            None
        }

        fn bind_slot(&mut self, page_id: usize, slot: usize) {
            self.host_gpu_slot_of[page_id] = slot as i32;
            self.slot_owner[slot] = page_id as i32;
            self.slot_ref[slot] = 1;
            self.slot_pin_epoch[slot] = self.pin_epoch;
            self.miss_streak[page_id] = 0;
            self.dirty_pages.push(page_id as i32);
        }

        fn invalidate_pages(&mut self, start_page: usize, count: usize) {
            let end = (start_page + count).min(self.host_gpu_slot_of.len());
            for pid in start_page..end {
                let s = self.host_gpu_slot_of[pid];
                if s >= 0 {
                    let su = s as usize;
                    self.host_gpu_slot_of[pid] = -1;
                    self.dirty_pages.push(pid as i32);
                    self.slot_owner[su] = -1;
                    self.slot_ref[su] = 0;
                    self.slot_pin_epoch[su] = 0;
                    self.free_slots.push(su);
                }
                self.page_in_host[pid] = false;
                self.miss_streak[pid] = 0;
            }
        }
    }

    struct KvOffloadInner {
        shared: KvOffloadShared,
        layers: Vec<Option<KvLayerOffload>>,
        block_size: usize,
    }

    impl KvOffloadInner {
        /// Wait for any in-flight D2H write-through mirrors on `copy_stream` and copy them from
        /// `pinned_rx` into their owning layer's `HostKvArena`.
        fn drain_pending_d2h(&mut self) -> Result<()> {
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
                    if p.page_id < layer.page_in_host.len() {
                        layer.page_in_host[p.page_id] = true;
                    }
                }
            }
            Ok(())
        }

        /// Copy a single page synchronously from GPU `gpu_pool[slot]` into `HostKvArena[page_id]`
        /// (used only when evicting an unmirrored page or capturing a prefix snapshot's open tail).
        fn sync_mirror_single_page(&mut self, layer_idx: usize, page_id: usize, slot: usize) -> Result<()> {
            self.drain_pending_d2h()?;
            let cuda_dev = self.shared.device.as_cuda_device()?;
            let compute_stream = cuda_dev.cuda_stream();
            compute_stream.context().bind_to_thread().map_err(Error::wrap)?;
            let page_bytes = self.shared.page_bytes;
            let layer = self.layers[layer_idx]
                .as_mut()
                .ok_or_else(|| Error::Msg(format!("missing offload KV layer {layer_idx}")))?;
            let src_ptr = layer.gpu_pool_ptr + (slot * page_bytes) as u64;
            let rx_ptr = self.shared.pinned_rx.ptr as *mut core::ffi::c_void;
            let rc = unsafe {
                sys::cuMemcpyDtoHAsync_v2(
                    rx_ptr,
                    src_ptr,
                    page_bytes,
                    compute_stream.cu_stream(),
                )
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

    /// Thread-safe host-RAM sparse KV offload manager shared by `HybridCache` and `QsaAttention`.
    pub struct KvOffloadCache {
        config: KvOffloadConfig,
        inner: Mutex<KvOffloadInner>,
        stats: Arc<KvOffloadStats>,
        gpu_slots_per_layer: usize,
    }

    impl KvOffloadCache {
        pub fn new(
            cfg: &Qwen4ExpConfig,
            has_mtp: bool,
            block_size: usize,
            offload_cfg: KvOffloadConfig,
            dtype: DType,
            device: &Device,
        ) -> Result<Self> {
            if !block_size.is_multiple_of(KV_PAGE_TOKENS) {
                candle_core::bail!(
                    "kv-offload requires block_size ({block_size}) divisible by {KV_PAGE_TOKENS}"
                );
            }
            let shared = KvOffloadShared::new(cfg, offload_cfg, dtype, device)?;
            let stats = Arc::clone(&shared.stats);
            let gpu_slots = offload_cfg.gpu_slots_per_layer(cfg, has_mtp, dtype);
            let page_bytes = shared.page_bytes;

            let total_layers = cfg.num_hidden_layers + usize::from(has_mtp);
            let mut layers = Vec::with_capacity(total_layers);
            for layer_idx in 0..cfg.num_hidden_layers {
                match cfg.layer_types[layer_idx] {
                    LayerType::FullAttention => {
                        layers.push(Some(KvLayerOffload::new(
                            cfg, gpu_slots, page_bytes, dtype, device,
                        )?));
                    }
                    LayerType::LinearAttention => layers.push(None),
                }
            }
            if has_mtp {
                layers.push(Some(KvLayerOffload::new(
                    cfg, gpu_slots, page_bytes, dtype, device,
                )?));
            }

            Ok(Self {
                config: offload_cfg,
                inner: Mutex::new(KvOffloadInner {
                    shared,
                    layers,
                    block_size,
                }),
                stats,
                gpu_slots_per_layer: gpu_slots,
            })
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
            let mut inner = self.inner.lock().expect("KvOffloadCache poisoned");
            let _ = inner.drain_pending_d2h();
            let pages_per_blk = inner.block_size / KV_PAGE_TOKENS;
            for layer in inner.layers.iter_mut().flatten() {
                for &blk in blocks {
                    layer.invalidate_pages(blk as usize * pages_per_blk, pages_per_blk);
                }
            }
        }

        /// Allocate a monotonically increasing doorbell sequence token.
        pub fn next_doorbell_seq(&self) -> u32 {
            let mut inner = self.inner.lock().expect("KvOffloadCache poisoned");
            inner.shared.alloc_doorbell_seq()
        }

        /// Prepare GPU resident slots for all tokens being written in this step, pin sinks + recent
        /// tail window, upload any reopened partial page from host RAM, and flush `gpu_slot_of` patches.
        pub fn prepare_write(
            &self,
            layer_idx: usize,
            meta: &PagedAttnMeta,
        ) -> Result<PreparedKvStep> {
            let mut inner = self.inner.lock().expect("KvOffloadCache poisoned");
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

            // Determine max logical page_id referenced by any active sequence in this batch.
            let mut max_blk = 0usize;
            for bt in &meta.host_block_tables {
                for &b in bt {
                    max_blk = max_blk.max(b as usize);
                }
            }
            let needed_pages = (max_blk + 1) * pages_per_blk;

            let mut total_q = 0usize;
            for &ql in &meta.host_query_lens {
                total_q += ql;
            }
            let mut write_slots_4 = Vec::with_capacity(total_q);
            let mut completed_pages: Vec<(usize, usize)> = Vec::new();
            let mut reopen_uploads: Vec<(usize, usize)> = Vec::new();

            {
                let inner_ref = &mut *inner;
                let layer = inner_ref.layers[layer_idx].as_mut().unwrap();
                layer.ensure_page_capacity(needed_pages, &device)?;
                layer.next_pin_epoch();

                // 1) Pin sink pages + recent tail window (bounded so we always keep headroom for writes)
                let tail_pin_budget = PIN_TAIL_PAGES.min(layer.gpu_slots / 4);
                for (seq_idx, bt) in meta.host_block_tables.iter().enumerate() {
                    let kv_len = meta.host_context_lens[seq_idx];
                    let total_seq_pages = kv_len.div_ceil(KV_PAGE_TOKENS);
                    let sink_end = total_seq_pages.min(PIN_SINK_PAGES);
                    for p in 0..sink_end {
                        let tok = p * KV_PAGE_TOKENS;
                        let blk = bt[tok / block_size] as usize;
                        let page_id = blk * pages_per_blk + (tok % block_size) / KV_PAGE_TOKENS;
                        layer.pin_page(page_id);
                    }
                    let tail_start = total_seq_pages.saturating_sub(tail_pin_budget);
                    for p in tail_start..total_seq_pages {
                        let tok = p * KV_PAGE_TOKENS;
                        let blk = bt[tok / block_size] as usize;
                        let page_id = blk * pages_per_blk + (tok % block_size) / KV_PAGE_TOKENS;
                        layer.pin_page(page_id);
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

                        let gpu_slot = if layer.host_gpu_slot_of[page_id] >= 0 {
                            let s = layer.host_gpu_slot_of[page_id] as usize;
                            layer.slot_pin_epoch[s] = layer.pin_epoch;
                            layer.slot_ref[s] = 1;
                            s
                        } else {
                            let gpu_slot = if let Some((s, _)) = layer.acquire_slot(false, &stats) {
                                s
                            } else {
                                // All unpinned slots are unmirrored (e.g. paused sequences' open tail pages):
                                // evict one and synchronously mirror it to HostKvArena before reusing it.
                                let (s, evicted) = layer
                                    .acquire_slot(true, &stats)
                                    .ok_or_else(|| {
                                        Error::Msg(format!(
                                            "kv-offload: GPU resident pool exhausted ({} slots) during write of {total_q} tokens; increase --gpu-kv-mb or lower --max-prefill-chunk-tokens",
                                            layer.gpu_slots
                                        ))
                                    })?;
                                if let Some(ev_pid) = evicted {
                                    // Copy `gpu_pool[s]` -> `host_arena[ev_pid]` synchronously on compute_stream.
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
                                    layer.page_in_host[ev_pid] = true;
                                    stats.d2h_bytes.fetch_add(page_bytes as u64, Ordering::Relaxed);
                                }
                                s
                            };
                            layer.bind_slot(page_id, gpu_slot);
                            // If appending mid-page (pos % 4 != 0) to a page that exists in host RAM,
                            // restore its earlier offsets before writing this token.
                            if off4 != 0 && layer.page_in_host[page_id] {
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
                // `src` is pageable host memory; synchronize so `src` isn't mutated while DMA reads.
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

        /// Flush the compute stream pushbuffer, spin-wait on the mapped doorbell published by
        /// `qsa_partition_hits_misses`, pack unique missed pages from `HostKvArena` into
        /// `pinned_tx`, fire 1 single `cuMemcpyHtoDAsync` on `copy_stream`, and insert a
        /// GPU-side wait (`cuStreamWaitEvent`) on `compute_stream`.
        pub fn stream_misses_and_stage(
            &self,
            layer_idx: usize,
            target_seq: u32,
        ) -> Result<StagedMissBatch> {
            let mut inner = self.inner.lock().expect("KvOffloadCache poisoned");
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

            // Read unique missed page IDs from mapped doorbell.
            let mut page_ids = std::mem::take(&mut inner.shared.miss_ids_scratch);
            inner.shared.doorbell.read_pages(n_unique, &mut page_ids);
            let page_bytes = inner.shared.page_bytes;

            // Gather unique missed pages from HostKvArena into page-locked `pinned_tx`.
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

            // Fire 1 single H2D DMA on `copy_stream` (overlaps compute stream's QKV + hit attention!).
            let total_bytes = n_unique * page_bytes;
            let rc = unsafe {
                sys::cuMemcpyHtoDAsync_v2(
                    inner.shared.kv_stage_ptr,
                    inner.shared.pinned_tx.ptr as *const core::ffi::c_void,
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
            // Compute stream waits on `kv_stage_done` right before `attention_partial(misses)`.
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
            let inner = self.inner.lock().expect("KvOffloadCache poisoned");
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
            let mut inner = self.inner.lock().expect("KvOffloadCache poisoned");
            let cuda_dev = inner.shared.device.as_cuda_device()?;
            let compute_stream = cuda_dev.cuda_stream();
            compute_stream
                .context()
                .bind_to_thread()
                .map_err(Error::wrap)?;

            // Order copy_stream after compute_stream's writes + hit/miss attention reads.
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

            // 1) Async 2-hit promotion (D2D kv_stage -> victim GPU slot) while kv_stage still holds this layer's misses.
            if enable_promotions && !unique_miss_ids.is_empty() {
                let inner_ref = &mut *inner;
                let layer = inner_ref.layers[layer_idx]
                    .as_mut()
                    .ok_or_else(|| Error::Msg(format!("missing offload KV layer {layer_idx}")))?;
                let mut promoted = 0usize;
                for (stage_idx, &pid_i32) in unique_miss_ids.iter().enumerate() {
                    let pid = pid_i32 as usize;
                    if pid >= layer.miss_streak.len() || layer.host_gpu_slot_of[pid] >= 0 {
                        continue;
                    }
                    let streak = layer.miss_streak[pid].saturating_add(1);
                    layer.miss_streak[pid] = streak;
                    // Promote immediately if free slots exist, or after 2 misses (2-hit scan filter).
                    let should_promote = !layer.free_slots.is_empty() || streak >= 2;
                    if !should_promote || promoted >= MAX_PROMOTIONS_PER_STEP {
                        continue;
                    }
                    let Some((dst_slot, _evicted)) = layer.acquire_slot(false, &stats) else {
                        break;
                    };
                    let src_ptr = kv_stage_ptr + (stage_idx * page_bytes) as u64;
                    let dst_ptr = layer.gpu_pool_ptr + (dst_slot * page_bytes) as u64;
                    let rc = unsafe {
                        sys::cuMemcpyDtoDAsync_v2(dst_ptr, src_ptr, page_bytes, copy_stream_raw)
                    };
                    cu_check(rc, "cuMemcpyDtoDAsync_v2(promote)")?;
                    layer.bind_slot(pid, dst_slot);
                    // Clear pin on promoted slot so it participates in normal CLOCK eviction.
                    layer.slot_pin_epoch[dst_slot] = 0;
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
                // Drain any prior layer's D2H before reusing `pinned_rx`.
                inner.drain_pending_d2h()?;
                let chunks = completed_pages.chunks(D2H_RX_PAGES);
                let num_chunks = chunks.len();
                for (c_idx, chunk) in chunks.enumerate() {
                    let layer_pool_ptr = inner.layers[layer_idx]
                        .as_ref()
                        .unwrap()
                        .gpu_pool_ptr;
                    let rx_base = inner.shared.pinned_rx.ptr;
                    let cs_raw = inner.shared.copy_stream.cu_stream();
                    for (i, &(page_id, gpu_slot)) in chunk.iter().enumerate() {
                        let src_ptr = layer_pool_ptr + (gpu_slot * page_bytes) as u64;
                        let dst_ptr = unsafe { rx_base.add(i * page_bytes) } as *mut core::ffi::c_void;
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
                    // If a huge prefill chunk spans multiple rx batches, drain all but the last batch now.
                    if c_idx + 1 < num_chunks {
                        inner.drain_pending_d2h()?;
                    }
                }
            }

            Ok(())
        }

        /// Snapshot all 4-token KV pages belonging to `block_table` into CPU tensors (zero VRAM),
        /// flushing any open tail page from GPU into `HostKvArena` first.
        pub fn snapshot_blocks_to_cpu(
            &self,
            block_table: &[u32],
        ) -> Result<Vec<(usize, Tensor, Tensor)>> {
            let mut inner = self.inner.lock().expect("KvOffloadCache poisoned");
            inner.drain_pending_d2h()?;
            let pages_per_blk = inner.block_size / KV_PAGE_TOKENS;
            let page_bytes = inner.shared.page_bytes;
            let total_pages = block_table.len() * pages_per_blk;

            // Ensure any GPU-only open tail pages in `block_table` are mirrored to host first.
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
            let mut inner = self.inner.lock().expect("KvOffloadCache poisoned");
            inner.drain_pending_d2h()?;
            let pages_per_blk = inner.block_size / KV_PAGE_TOKENS;
            let page_bytes = inner.shared.page_bytes;
            let device = inner.shared.device.clone();

            let mut max_blk = 0usize;
            for &b in block_table {
                max_blk = max_blk.max(b as usize);
            }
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
                            // Clear any stale GPU mapping for this recycled page.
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
}

#[cfg(feature = "cuda")]
pub use cuda_impl::{KvOffloadCache, PreparedKvStep, StagedMissBatch};

#[cfg(not(feature = "cuda"))]
pub struct KvOffloadCache {
    config: KvOffloadConfig,
    stats: Arc<KvOffloadStats>,
}

#[cfg(not(feature = "cuda"))]
impl KvOffloadCache {
    pub fn new(
        _cfg: &Qwen4ExpConfig,
        _has_mtp: bool,
        _block_size: usize,
        _offload_cfg: KvOffloadConfig,
        _dtype: DType,
        _device: &Device,
    ) -> Result<Self> {
        candle_core::bail!("`--kv-offload` requires a CUDA-enabled build of naiwa-rs")
    }

    pub fn config(&self) -> KvOffloadConfig {
        self.config
    }

    pub fn stats(&self) -> &Arc<KvOffloadStats> {
        &self.stats
    }

    pub fn invalidate_blocks(&self, _blocks: &[u32]) {}

    pub fn snapshot_blocks_to_cpu(
        &self,
        _block_table: &[u32],
    ) -> Result<Vec<(usize, Tensor, Tensor)>> {
        Ok(Vec::new())
    }

    pub fn restore_blocks_from_cpu(
        &self,
        _block_table: &[u32],
        _kv_layers: &[(usize, Tensor, Tensor)],
    ) -> Result<()> {
        Ok(())
    }
}
