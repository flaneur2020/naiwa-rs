//! CUDA driver page-locked host memory primitive (`PinnedHostBuf`) and error checking (`cu_check`).
//!
//! For device-mapped pinned buffers (`CU_MEMHOSTALLOC_DEVICEMAP`), see [`super::mapped::MappedHostBuf`].

use candle_core::cuda::cudarc::driver::sys;
use candle_core::Result;

/// Convert a CUDA driver return code into a `candle_core::Result`.
#[inline]
pub(crate) fn cu_check(rc: sys::CUresult, ctx: &str) -> Result<()> {
    if rc == sys::CUresult::CUDA_SUCCESS {
        Ok(())
    } else {
        candle_core::bail!("CUDA driver error in {ctx}: {rc:?}")
    }
}

/// Page-locked host buffer allocated via `cuMemHostAlloc(CU_MEMHOSTALLOC_PORTABLE)`
/// for asynchronous H2D / D2H DMA transfers over copy streams.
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
