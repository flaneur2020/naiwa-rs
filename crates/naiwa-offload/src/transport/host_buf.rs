//! Unified CUDA page-locked host buffer (`HostBuf`: pinned DMA or device-mapped) with
//! volatile/fenced polling methods.

use std::ffi::c_void;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use candle_core::cuda::cudarc::driver::sys;
use candle_core::{Device, Result};

use super::cuda_ops::cu_check;

/// Page-locked CUDA host buffer (`cuMemHostAlloc` / `cuMemFreeHost`), optionally device-mapped
/// (`dev != 0`) for coherent GPU↔CPU doorbells and command rings.
pub(crate) struct HostBuf {
    host: *mut u8,
    dev: sys::CUdeviceptr,
    len: usize,
}

// SAFETY: Access is serialized by owning protocols and ordered against CUDA streams via fences.
unsafe impl Send for HostBuf {}
unsafe impl Sync for HostBuf {}

impl HostBuf {
    fn alloc_raw(len: usize, mapped: bool, label: &str) -> Result<Self> {
        let mut raw: *mut c_void = std::ptr::null_mut();
        let flags = if mapped {
            sys::CU_MEMHOSTALLOC_DEVICEMAP | sys::CU_MEMHOSTALLOC_PORTABLE
        } else {
            sys::CU_MEMHOSTALLOC_PORTABLE
        };
        cu_check(unsafe { sys::cuMemHostAlloc(&mut raw, len, flags) }, label)?;
        let mut dev: sys::CUdeviceptr = 0;
        if mapped {
            let rc = unsafe { sys::cuMemHostGetDevicePointer_v2(&mut dev, raw, 0) };
            if rc != sys::CUresult::CUDA_SUCCESS {
                let _ = unsafe { sys::cuMemFreeHost(raw) };
                cu_check(rc, label)?;
            }
        }
        // SAFETY: freshly allocated `len` bytes.
        unsafe { std::ptr::write_bytes(raw, 0, len) };
        Ok(Self {
            host: raw.cast(),
            dev,
            len,
        })
    }

    /// Allocate `len` zeroed bytes of portable page-locked host memory for async DMA.
    pub(crate) fn alloc_pinned(len: usize) -> Result<Self> {
        Self::alloc_raw(len, false, "cuMemHostAlloc(pinned)")
    }

    /// Allocate `len` zeroed bytes of device-mapped portable pinned memory.
    pub(crate) fn alloc_mapped(len: usize, label: &str) -> Result<Self> {
        Self::alloc_raw(len, true, label)
    }

    /// Best-effort mapped allocation bound to `device`'s CUDA context (`Ok(None)` off CUDA or on failure).
    pub(crate) fn alloc_mapped_opt(device: &Device, len: usize) -> Result<Option<Self>> {
        let Device::Cuda(cdev) = device else {
            return Ok(None);
        };
        if len == 0 || cdev.cuda_stream().context().bind_to_thread().is_err() {
            return Ok(None);
        }
        Ok(Self::alloc_mapped(len, "mapped doorbell").ok())
    }

    #[inline]
    pub(crate) fn host_ptr(&self) -> *mut u8 {
        self.host
    }

    #[inline]
    pub(crate) fn dev_ptr(&self) -> sys::CUdeviceptr {
        debug_assert!(self.dev != 0, "dev_ptr called on non-mapped HostBuf");
        self.dev
    }

    #[inline]
    pub(crate) fn dev(&self, byte_offset: usize) -> *mut c_void {
        debug_assert!(self.dev != 0 && byte_offset <= self.len);
        (self.dev + byte_offset as u64) as *mut c_void
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.host, self.len) }
    }

    #[inline]
    pub(crate) fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.host, self.len) }
    }

    /// Volatile host read of `T` at `byte_offset`.
    #[inline]
    pub(crate) fn read_volatile<T: Copy>(&self, byte_offset: usize) -> T {
        debug_assert!(byte_offset + std::mem::size_of::<T>() <= self.len);
        // SAFETY: mapped memory inside bounds; caller's protocol orders access against the writer.
        unsafe { std::ptr::read_volatile(self.host.add(byte_offset).cast::<T>()) }
    }

    /// Host publication: release fence, then volatile `u32` store at `byte_offset`.
    #[inline]
    pub(crate) fn write_release_u32(&self, byte_offset: usize, value: u32) {
        debug_assert!(byte_offset + 4 <= self.len);
        std::sync::atomic::fence(Ordering::Release);
        // SAFETY: mapped memory inside bounds; release fence orders payload stores before write.
        unsafe { std::ptr::write_volatile(self.host.add(byte_offset).cast::<u32>(), value) };
    }

    /// Spin for `spin_budget` iterations, then sleep-poll until the `u32` at `byte_offset` reaches
    /// `target`, issuing an `Acquire` fence before returning `true`. `timeout == None` waits forever.
    pub(crate) fn wait_u32(
        &self,
        byte_offset: usize,
        target: u32,
        spin_budget: u32,
        timeout: Option<Duration>,
        poll: Duration,
    ) -> bool {
        let deadline = timeout.map(|t| Instant::now() + t);
        let mut spins: u32 = 0;
        loop {
            if self.read_volatile::<u32>(byte_offset) >= target {
                std::sync::atomic::fence(Ordering::Acquire);
                return true;
            }
            if deadline.is_some_and(|d| Instant::now() >= d) {
                return false;
            }
            if spins < spin_budget {
                spins += 1;
                std::hint::spin_loop();
            } else {
                std::thread::sleep(poll);
            }
        }
    }
}

impl Drop for HostBuf {
    fn drop(&mut self) {
        if !self.host.is_null() {
            let rc = unsafe { sys::cuMemFreeHost(self.host.cast()) };
            if rc != sys::CUresult::CUDA_SUCCESS {
                tracing::debug!("cuMemFreeHost failed: {rc:?}");
            }
        }
    }
}
