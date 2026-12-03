//! CUDA driver page-locked and device-mapped host memory primitives.
//!
//! Reusable Layer 1 transport allocations backed directly by `cuMemHostAlloc` / `cuMemFreeHost`
//! (portable across CUDA contexts, zeroed on creation, freed on drop):
//! - [`PinnedHostBuf`]: page-locked host buffer for async H2D / D2H DMA over copy streams.
//! - [`MappedHostBuf`]: device-mapped (`CU_MEMHOSTALLOC_DEVICEMAP`) pinned buffer exposing both a
//!   host pointer and a GPU device pointer for zero-sync doorbells and command rings.

use candle_core::cuda::cudarc::driver::sys;
use candle_core::Result;

/// Convert a CUDA driver return code into a `candle_core::Result`.
pub(crate) fn cu_check(rc: sys::CUresult, ctx: &str) -> Result<()> {
    if rc == sys::CUresult::CUDA_SUCCESS {
        Ok(())
    } else {
        candle_core::bail!("CUDA driver error in {ctx}: {rc:?}")
    }
}

/// Page-locked host buffer allocated via `cuMemHostAlloc(CU_MEMHOSTALLOC_PORTABLE)`.
pub(crate) struct PinnedHostBuf {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: Access is serialized by the owning subsystem's lock and ordered against CUDA streams via events.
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

    #[inline]
    pub(crate) fn raw_ptr(&self) -> *mut u8 {
        self.ptr
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub(crate) fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    #[inline]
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

/// Device-mapped pinned host buffer (`CU_MEMHOSTALLOC_DEVICEMAP | CU_MEMHOSTALLOC_PORTABLE`)
/// exposing coherent host and GPU device pointers to the same backing bytes.
pub(crate) struct MappedHostBuf {
    host: *mut u8,
    dev: sys::CUdeviceptr,
    len: usize,
}

// SAFETY: Mapped pinned memory shared with CUDA; callers enforce single-writer / fence protocols.
unsafe impl Send for MappedHostBuf {}
unsafe impl Sync for MappedHostBuf {}

impl MappedHostBuf {
    pub(crate) fn alloc(len: usize, label: &str) -> Result<Self> {
        let mut raw: *mut core::ffi::c_void = std::ptr::null_mut();
        let flags = sys::CU_MEMHOSTALLOC_DEVICEMAP | sys::CU_MEMHOSTALLOC_PORTABLE;
        let rc = unsafe { sys::cuMemHostAlloc(&mut raw, len, flags) };
        cu_check(rc, label)?;
        let mut dev: sys::CUdeviceptr = 0;
        let rc2 = unsafe { sys::cuMemHostGetDevicePointer_v2(&mut dev, raw, 0) };
        if rc2 != sys::CUresult::CUDA_SUCCESS {
            let _ = unsafe { sys::cuMemFreeHost(raw) };
            cu_check(rc2, label)?;
        }
        unsafe { std::ptr::write_bytes(raw, 0, len) };
        Ok(Self {
            host: raw.cast(),
            dev,
            len,
        })
    }

    #[inline]
    pub(crate) fn host_ptr(&self) -> *mut u8 {
        self.host
    }

    #[inline]
    pub(crate) fn dev_ptr(&self) -> sys::CUdeviceptr {
        self.dev
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn len(&self) -> usize {
        self.len
    }
}

impl Drop for MappedHostBuf {
    fn drop(&mut self) {
        if !self.host.is_null() {
            let _ = unsafe { sys::cuMemFreeHost(self.host.cast()) };
        }
    }
}
