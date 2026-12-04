//! KV-specific zero-sync mapped host/GPU protocols layered over [`crate::transport`].
//!
//! - [`KvMissDoorbell`]: GPU→CPU publication channel (`[seq, n_unique, overflow, total_hits]` +
//!   `page_ids[max_stage]`) written by `qsa_partition_hits_misses`.
//! - [`MappedCmdRing`]: 32-slot CPU→GPU command ring for `write_slots_4` and `gpu_slot_of` patches.

use std::sync::atomic::Ordering;

use candle_core::Result;

use crate::transport::{HostBuf, KvMissDoorbell};

/// Combined mapped doorbell + command ring channel owned by [`KvOffloadInner`](super::cache::KvOffloadInner).
pub(crate) struct KvChannel {
    pub(crate) doorbell: KvMissDoorbell,
    pub(crate) cmd_ring: MappedCmdRing,
    next_doorbell_seq: u32,
}

impl KvChannel {
    pub(crate) fn alloc(max_stage_pages: usize) -> Result<Self> {
        Ok(Self {
            doorbell: KvMissDoorbell::alloc(max_stage_pages)?,
            cmd_ring: MappedCmdRing::alloc()?,
            next_doorbell_seq: 0,
        })
    }

    pub(crate) fn alloc_doorbell_seq(&mut self) -> u32 {
        self.next_doorbell_seq = self.next_doorbell_seq.wrapping_add(1).max(1);
        self.next_doorbell_seq
    }
}

/// Lock-free 32-slot ring of mapped pinned host buffers for zero-sync `write_slots_4` and
/// `gpu_slot_of` patches (eliminates ~26-39 `cuStreamSynchronize` stalls per decode step).
pub(crate) struct MappedCmdRing {
    buf: HostBuf,
    cursor: usize,
}

impl MappedCmdRing {
    const SLOTS: usize = 32;
    const MAX_WRITE_SLOTS: usize = 2048;
    const MAX_PATCHES: usize = 1024;
    const INTS_PER_SLOT: usize = Self::MAX_WRITE_SLOTS + 2 * Self::MAX_PATCHES;

    pub(crate) fn alloc() -> Result<Self> {
        let total_bytes = Self::SLOTS * Self::INTS_PER_SLOT * std::mem::size_of::<i32>();
        let buf = HostBuf::alloc_mapped(total_bytes, "kv-offload cmd_ring")?;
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
