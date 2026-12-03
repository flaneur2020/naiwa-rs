//! KV-specific zero-sync mapped host/GPU protocols layered over [`crate::transport::MappedHostBuf`].
//!
//! - [`MappedDoorbell`]: GPU→CPU publication channel (`[seq, n_unique, overflow, total_hits]` +
//!   `page_ids[max_stage]`) written by `qsa_partition_hits_misses`.
//! - [`MappedCmdRing`]: 32-slot CPU→GPU command ring for `write_slots_4` and `gpu_slot_of` patches.

use std::sync::atomic::Ordering;

use candle_core::Result;

use crate::transport::MappedHostBuf;

/// Device-mapped pinned doorbell (`[seq, n_unique, overflow, total_hits]` + `page_ids[max_stage]`).
pub(crate) struct MappedDoorbell {
    buf: MappedHostBuf,
    max_stage_pages: usize,
}

impl MappedDoorbell {
    const HEADER_BYTES: usize = 16;

    pub(crate) fn alloc(max_stage_pages: usize) -> Result<Self> {
        let len = Self::HEADER_BYTES + max_stage_pages * std::mem::size_of::<i32>();
        let buf = MappedHostBuf::alloc(len, "kv-offload doorbell")?;
        Ok(Self {
            buf,
            max_stage_pages,
        })
    }

    pub(crate) fn hdr_dev_ptr(&self) -> *mut u32 {
        self.buf.dev_ptr() as *mut u32
    }

    pub(crate) fn pages_dev_ptr(&self) -> *mut i32 {
        (self.buf.dev_ptr() + Self::HEADER_BYTES as u64) as *mut i32
    }

    /// Spin-wait until the partition kernel publishes `seq >= target_seq`.
    /// Returns `(n_unique_misses, overflow, total_hits)`.
    pub(crate) fn wait_seq(&self, target_seq: u32) -> (usize, bool, u32) {
        let host = self.buf.host_ptr();
        let seq_ptr = host as *const u32;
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
        let hdr = host as *const u32;
        let n_unique = unsafe { std::ptr::read_volatile(hdr.add(1)) } as usize;
        let overflow = unsafe { std::ptr::read_volatile(hdr.add(2)) } != 0;
        let total_hits = unsafe { std::ptr::read_volatile(hdr.add(3)) };
        (n_unique.min(self.max_stage_pages), overflow, total_hits)
    }

    pub(crate) fn read_pages(&self, n_unique: usize, dst: &mut Vec<i32>) {
        dst.clear();
        if n_unique == 0 {
            return;
        }
        let src = unsafe {
            std::slice::from_raw_parts(
                self.buf.host_ptr().add(Self::HEADER_BYTES) as *const i32,
                n_unique,
            )
        };
        dst.extend_from_slice(src);
    }
}

/// Lock-free 32-slot ring of mapped pinned host buffers for zero-sync `write_slots_4` and
/// `gpu_slot_of` patches (eliminates ~26-39 `cuStreamSynchronize` stalls per decode step).
pub(crate) struct MappedCmdRing {
    buf: MappedHostBuf,
    cursor: usize,
}

impl MappedCmdRing {
    const SLOTS: usize = 32;
    const MAX_WRITE_SLOTS: usize = 2048;
    const MAX_PATCHES: usize = 1024;
    const INTS_PER_SLOT: usize = Self::MAX_WRITE_SLOTS + 2 * Self::MAX_PATCHES;

    pub(crate) fn alloc() -> Result<Self> {
        let total_bytes = Self::SLOTS * Self::INTS_PER_SLOT * std::mem::size_of::<i32>();
        let buf = MappedHostBuf::alloc(total_bytes, "kv-offload cmd_ring")?;
        Ok(Self { buf, cursor: 0 })
    }

    /// Claim the next ring slot and copy `write_slots_4` into it (returns device pointer).
    pub(crate) fn write_slots(&mut self, slots: &[i32]) -> Option<*const i32> {
        if slots.len() > Self::MAX_WRITE_SLOTS {
            return None;
        }
        let slot = self.cursor;
        self.cursor = (self.cursor + 1) % Self::SLOTS;
        let base_ints = slot * Self::INTS_PER_SLOT;
        let host = self.buf.host_ptr() as *mut i32;
        unsafe {
            let dst = std::slice::from_raw_parts_mut(host.add(base_ints), slots.len());
            dst.copy_from_slice(slots);
        }
        std::sync::atomic::fence(Ordering::Release);
        let dev_ptr = self.buf.dev_ptr() + (base_ints * std::mem::size_of::<i32>()) as u64;
        Some(dev_ptr as *const i32)
    }

    /// Claim the next ring slot and write `(pids, host_table[pid])` into it (returns device pointers).
    pub(crate) fn write_patches(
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
        let host = self.buf.host_ptr() as *mut i32;
        unsafe {
            let dst_p = std::slice::from_raw_parts_mut(host.add(pid_off), n);
            let dst_v = std::slice::from_raw_parts_mut(host.add(val_off), n);
            for (i, &pid) in pids.iter().enumerate() {
                dst_p[i] = pid;
                dst_v[i] = host_table[pid as usize];
            }
        }
        std::sync::atomic::fence(Ordering::Release);
        let base_dev = self.buf.dev_ptr();
        let p_dev = (base_dev + (pid_off * std::mem::size_of::<i32>()) as u64) as *const i32;
        let v_dev = (base_dev + (val_off * std::mem::size_of::<i32>()) as u64) as *const i32;
        Some((p_dev, v_dev))
    }
}
