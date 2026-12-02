//! Low-level CUDA pinned & device-mapped host memory primitives for zero-sync KV offloading.

use std::sync::atomic::Ordering;

use candle_core::cuda::cudarc::driver::sys;
use candle_core::Result;

pub(crate) fn cu_check(rc: sys::CUresult, ctx: &str) -> Result<()> {
    if rc == sys::CUresult::CUDA_SUCCESS {
        Ok(())
    } else {
        candle_core::bail!("kv-offload CUDA driver error in {ctx}: {rc:?}")
    }
}

/// Page-locked host buffer allocated via `cuMemHostAlloc`.
pub(crate) struct PinnedHostBuf {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: Exclusively accessed under `KvOffloadCache`'s mutex, ordered against CUDA streams by events.
unsafe impl Send for PinnedHostBuf {}
unsafe impl Sync for PinnedHostBuf {}

impl PinnedHostBuf {
    pub(crate) fn alloc(len: usize) -> Result<Self> {
        let mut raw: *mut core::ffi::c_void = std::ptr::null_mut();
        let rc = unsafe { sys::cuMemHostAlloc(&mut raw, len, sys::CU_MEMHOSTALLOC_PORTABLE) };
        cu_check(rc, "cuMemHostAlloc(pinned)")?;
        unsafe { std::ptr::write_bytes(raw, 0, len) };
        Ok(Self {
            ptr: raw.cast(),
            len,
        })
    }

    pub(crate) fn raw_ptr(&self) -> *mut u8 {
        self.ptr
    }

    pub(crate) fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    pub(crate) fn as_slice(&self) -> &[u8] {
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

/// Device-mapped pinned doorbell (`[seq, n_unique, overflow, total_hits]` + `page_ids[max_stage]`).
pub(crate) struct MappedDoorbell {
    host: *mut u8,
    dev: sys::CUdeviceptr,
    max_stage_pages: usize,
}

unsafe impl Send for MappedDoorbell {}
unsafe impl Sync for MappedDoorbell {}

impl MappedDoorbell {
    const HEADER_BYTES: usize = 16;

    pub(crate) fn alloc(max_stage_pages: usize) -> Result<Self> {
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

    pub(crate) fn hdr_dev_ptr(&self) -> *mut u32 {
        self.dev as *mut u32
    }

    pub(crate) fn pages_dev_ptr(&self) -> *mut i32 {
        (self.dev + Self::HEADER_BYTES as u64) as *mut i32
    }

    /// Spin-wait until the partition kernel publishes `seq >= target_seq`.
    /// Returns `(n_unique_misses, overflow, total_hits)`.
    pub(crate) fn wait_seq(&self, target_seq: u32) -> (usize, bool, u32) {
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

    pub(crate) fn read_pages(&self, n_unique: usize, dst: &mut Vec<i32>) {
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
pub(crate) struct MappedCmdRing {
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

    pub(crate) fn alloc() -> Result<Self> {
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
    pub(crate) fn write_slots(&mut self, slots: &[i32]) -> Option<*const i32> {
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
