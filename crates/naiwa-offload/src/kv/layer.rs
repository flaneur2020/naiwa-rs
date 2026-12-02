//! Per-layer GPU resident KV pool, page-table directory, CLOCK eviction, and HostKvArena owner.

use std::sync::atomic::Ordering;

use candle_core::cuda::cudarc::driver::{sys, CudaEvent};
use candle_core::{DType, Device, Error, Result, Tensor};
use naiwa_attn::qwen4_exp as kernels;

use super::arena::HostKvArena;
use super::config::{KvGeometry, KvOffloadStats, KV_PAGE_TOKENS};
use super::transport::MappedCmdRing;

/// Initial per-layer `gpu_slot_of` table capacity in 4-token pages (16,384 tokens = 16 KiB).
const INITIAL_PAGE_TABLE_CAP: usize = 4096;

pub(crate) struct KvLayerOffload {
    /// Resident GPU KV pool `[gpu_slots, 2, n_kv_heads, 4, head_dim]`.
    pub(crate) gpu_pool: Tensor,
    pub(crate) gpu_pool_ptr: sys::CUdeviceptr,
    pub(crate) gpu_slots: usize,
    /// GPU slot lookup table `[cap_pages]` I32 (`-1` = host-only, `>= 0` = GPU slot).
    pub(crate) gpu_slot_of: Tensor,
    /// Authoritative host mirror of `gpu_slot_of`.
    pub(crate) host_gpu_slot_of: Vec<i32>,
    /// Which logical `page_id` occupies GPU slot `s` (`-1` = free).
    pub(crate) slot_owner: Vec<i32>,
    /// CLOCK second-chance reference bits per GPU slot.
    pub(crate) slot_ref: Vec<u8>,
    /// Current step pin epoch per GPU slot (slots with `slot_pin_epoch == pin_epoch` cannot be evicted).
    pub(crate) slot_pin_epoch: Vec<u32>,
    pub(crate) pin_epoch: u32,
    /// Free GPU slot indices.
    pub(crate) free_slots: Vec<usize>,
    /// CLOCK eviction hand.
    clock_hand: usize,
    /// Whether `page_id` has an up-to-date copy in `host_arena`.
    pub(crate) page_in_host: Vec<bool>,
    /// Consecutive miss counter for 2-hit promotion filter.
    pub(crate) miss_streak: Vec<u8>,
    /// Dirty logical `page_id`s whose `host_gpu_slot_of[pid]` must be synced to GPU.
    /// Deduplicated before launch so `kv_patch_table` never has parallel-write races.
    pub(crate) dirty_pages: Vec<i32>,
    /// Signaled on `copy_stream` when async D2D promotions into `gpu_pool` finish.
    pub(crate) promo_done: CudaEvent,
    pub(crate) has_pending_promo: bool,
    /// Pageable host RAM KV arena for this layer.
    pub(crate) host_arena: HostKvArena,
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

    pub(crate) fn ensure_page_capacity(&mut self, needed_pages: usize, device: &Device) -> Result<()> {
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

    pub(crate) fn flush_patches(
        &mut self,
        cmd_ring: &mut MappedCmdRing,
        device: &Device,
    ) -> Result<()> {
        if self.dirty_pages.is_empty() {
            return Ok(());
        }
        // Deduplicate so every GPU thread writes to a distinct `gpu_slot_of[pid]` with its
        // authoritative latest value from `host_gpu_slot_of` (zero parallel-write races).
        self.dirty_pages.sort_unstable();
        self.dirty_pages.dedup();
        let n = self.dirty_pages.len();
        if let Some((p_dev, v_dev)) = cmd_ring.write_patches(&self.dirty_pages, &self.host_gpu_slot_of)
        {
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

    pub(crate) fn next_pin_epoch(&mut self) -> u32 {
        self.pin_epoch = self.pin_epoch.wrapping_add(1);
        if self.pin_epoch == 0 {
            self.slot_pin_epoch.fill(0);
            self.pin_epoch = 1;
        }
        self.pin_epoch
    }

    pub(crate) fn pin_page(&mut self, page_id: usize) {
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
    pub(crate) fn acquire_slot(
        &mut self,
        allow_evict_unmirrored: bool,
        stats: &KvOffloadStats,
    ) -> Option<(usize, Option<usize>)> {
        if let Some(s) = self.free_slots.pop() {
            return Some((s, None));
        }
        let n = self.gpu_slots;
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
            self.host_gpu_slot_of[owner_u] = -1;
            self.dirty_pages.push(owner);
            self.slot_owner[s] = -1;
            stats.evictions.fetch_add(1, Ordering::Relaxed);
            return Some((s, Some(owner_u)));
        }
        None
    }

    pub(crate) fn bind_slot(&mut self, page_id: usize, slot: usize) {
        self.host_gpu_slot_of[page_id] = slot as i32;
        self.slot_owner[slot] = page_id as i32;
        self.slot_ref[slot] = 1;
        self.slot_pin_epoch[slot] = self.pin_epoch;
        self.miss_streak[page_id] = 0;
        self.dirty_pages.push(page_id as i32);
    }

    pub(crate) fn invalidate_pages(&mut self, start_page: usize, count: usize) {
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
