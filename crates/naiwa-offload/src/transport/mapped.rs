//! Unified device-mapped pinned host memory owner and volatile host-polling helpers.
//!
//! Used by every zero-sync GPU↔CPU mapped channel in `naiwa-offload`:
//! - MoE doorbells (`TopkDoorbell`, `ActivationDoorbell`, `ResultDoorbell`, `PayloadRing`)
//! - Attention KV offload channels (`MappedDoorbell`, `MappedCmdRing`)

use std::ffi::c_void;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use candle_core::cuda::cudarc::driver::sys;
use candle_core::{Device, Result};

use super::pinned::cu_check;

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
    /// Allocate `len` zeroed bytes of device-mapped portable pinned memory.
    /// Fails with a `candle_core::Error` if CUDA allocation or device-pointer lookup fails.
    pub(crate) fn alloc(len: usize, label: &str) -> Result<Self> {
        let mut raw: *mut c_void = std::ptr::null_mut();
        let flags = sys::CU_MEMHOSTALLOC_DEVICEMAP | sys::CU_MEMHOSTALLOC_PORTABLE;
        let rc = unsafe { sys::cuMemHostAlloc(&mut raw, len, flags) };
        cu_check(rc, label)?;
        let mut dev: sys::CUdeviceptr = 0;
        let rc2 = unsafe { sys::cuMemHostGetDevicePointer_v2(&mut dev, raw, 0) };
        if rc2 != sys::CUresult::CUDA_SUCCESS {
            let _ = unsafe { sys::cuMemFreeHost(raw) };
            cu_check(rc2, label)?;
        }
        // SAFETY: inside the freshly allocated `len` bytes.
        unsafe { std::ptr::write_bytes(raw, 0, len) };
        Ok(Self {
            host: raw.cast(),
            dev,
            len,
        })
    }

    /// Best-effort mapped allocation bound to `device`'s CUDA context.
    /// Returns `Ok(None)` off CUDA, for `len == 0`, or when mapped allocation fails so callers
    /// can keep their fallback path.
    pub(crate) fn alloc_zeroed(device: &Device, len: usize) -> Result<Option<Self>> {
        let Device::Cuda(cdev) = device else {
            return Ok(None);
        };
        if len == 0 {
            return Ok(None);
        }
        if cdev.cuda_stream().context().bind_to_thread().is_err() {
            return Ok(None);
        }
        Ok(Self::alloc(len, "mapped doorbell").ok())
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
    pub(crate) fn dev(&self, offset: usize) -> *mut c_void {
        debug_assert!(offset <= self.len);
        (self.dev + offset as u64) as *mut c_void
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// Host view of a `u32` word at byte `offset`.
    #[inline]
    pub(crate) fn host_u32(&self, offset: usize) -> *mut u32 {
        debug_assert!(offset + 4 <= self.len);
        // SAFETY: `offset` is inside the allocation.
        unsafe { self.host.add(offset).cast() }
    }
}

impl Drop for MappedHostBuf {
    fn drop(&mut self) {
        if !self.host.is_null() {
            // SAFETY: allocated by cuMemHostAlloc, freed nowhere else.
            let rc = unsafe { sys::cuMemFreeHost(self.host.cast()) };
            if rc != sys::CUresult::CUDA_SUCCESS {
                // Benign at process exit when statics outlive the CUDA context.
                tracing::debug!("cuMemFreeHost failed on a mapped buffer: {rc:?}");
            }
        }
    }
}

#[inline]
pub(crate) fn load_u32(word: *const u32) -> u32 {
    // SAFETY: mapped memory; the caller's protocol orders it against the writer.
    unsafe { std::ptr::read_volatile(word) }
}

#[inline]
pub(crate) fn load_f32(word: *const f32) -> f32 {
    // SAFETY: as `load_u32`.
    unsafe { std::ptr::read_volatile(word) }
}

/// Host publication: payload stores first, then the release fence, then the volatile counter.
#[inline]
pub(crate) fn store_release_u32(word: *mut u32, value: u32) {
    std::sync::atomic::fence(Ordering::Release);
    // SAFETY: mapped memory; the release fence orders the payload stores before this write.
    unsafe { std::ptr::write_volatile(word, value) };
}

/// Spin for `spin_budget` iterations, then sleep-poll until `*word >= target`, issuing an
/// `Acquire` fence before returning `true`. `timeout == None` never gives up.
pub(crate) fn wait_host_ge_spin(
    word: *const u32,
    target: u32,
    spin_budget: u32,
    timeout: Option<Duration>,
    poll: Duration,
) -> bool {
    let deadline = timeout.map(|t| Instant::now() + t);
    let mut spins: u32 = 0;
    loop {
        if load_u32(word) >= target {
            std::sync::atomic::fence(Ordering::Acquire);
            return true;
        }
        if let Some(deadline) = deadline {
            if Instant::now() >= deadline {
                return false;
            }
        }
        if spins < spin_budget {
            spins += 1;
            std::hint::spin_loop();
        } else {
            std::thread::sleep(poll);
        }
    }
}

/// Default spin-then-poll helper (`spin_budget = 2000`) for MoE doorbells.
#[inline]
pub(crate) fn wait_host_ge(
    word: *const u32,
    target: u32,
    timeout: Option<Duration>,
    poll: Duration,
) -> bool {
    wait_host_ge_spin(word, target, 2000, timeout, poll)
}
