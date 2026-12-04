//! GPU→CPU depth-1 KV-offload miss partition doorbell written by `qsa_partition_hits_misses`.

use std::time::Duration;

use candle_core::Result;

use super::inner::{DoorbellInner, SEQ_OFF};

const KV_MISS_HEADER_BYTES: usize = 16; // [seq, n_unique, overflow, total_hits]
const KV_MISS_SPIN_BUDGET: u32 = 200_000;

/// Device-mapped pinned doorbell (`[seq, n_unique, overflow, total_hits]` + `page_ids[max_stage]`).
pub(crate) struct KvMissDoorbell(DoorbellInner);

impl KvMissDoorbell {
    pub(crate) fn alloc(max_stage_pages: usize) -> Result<Self> {
        Ok(Self(DoorbellInner::alloc_mapped(
            KV_MISS_HEADER_BYTES,
            1,
            std::mem::size_of::<i32>(),
            max_stage_pages,
            "kv-offload doorbell",
        )?))
    }

    pub(crate) fn hdr_dev_ptr(&self) -> *mut u32 {
        self.0.buf().dev_ptr() as *mut u32
    }

    pub(crate) fn pages_dev_ptr(&self) -> *mut i32 {
        (self.0.buf().dev_ptr() + self.0.header_bytes() as u64) as *mut i32
    }

    /// Spin-wait until the partition kernel publishes `seq >= target_seq`.
    /// Returns `(n_unique_misses, overflow, total_hits)`.
    pub(crate) fn wait_seq(&self, target_seq: u32) -> (usize, bool, u32) {
        let buf = self.0.buf();
        let _ = buf.wait_u32(
            SEQ_OFF,
            target_seq,
            KV_MISS_SPIN_BUDGET,
            None,
            Duration::from_micros(5),
        );
        let n_unique = buf.read_volatile::<u32>(4) as usize;
        let overflow = buf.read_volatile::<u32>(8) != 0;
        let total_hits = buf.read_volatile::<u32>(12);
        (n_unique.min(self.0.capacity()), overflow, total_hits)
    }

    pub(crate) fn read_pages(&self, n_unique: usize, dst: &mut Vec<i32>) {
        dst.clear();
        if n_unique == 0 {
            return;
        }
        let n = n_unique.min(self.0.capacity());
        // SAFETY: `slot_host(0)` points to `capacity()` mapped `i32`s already published by the GPU.
        let src = unsafe { std::slice::from_raw_parts(self.0.slot_host(0).cast::<i32>(), n) };
        dst.extend_from_slice(src);
    }

    #[cfg(test)]
    pub(crate) fn write_test_publish(&self, seq: u32, pages: &[i32], overflow: bool, hits: u32) {
        assert!(pages.len() <= self.0.capacity());
        let dst = self.0.slot_host(0).cast::<i32>();
        // SAFETY: `pages.len() <= capacity()`.
        unsafe { std::ptr::copy_nonoverlapping(pages.as_ptr(), dst, pages.len()) };
        let buf = self.0.buf();
        buf.write_release_u32(4, pages.len() as u32);
        buf.write_release_u32(8, u32::from(overflow));
        buf.write_release_u32(12, hits);
        buf.write_release_u32(SEQ_OFF, seq);
    }
}
