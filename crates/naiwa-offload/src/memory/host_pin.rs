//! General host-memory placement primitives: Linux 2 MiB transparent huge-page advice and
//! generic CUDA `cuMemHostRegister` RAII registration (`PinnedHostReg<T>`).
//!
//! Both operations are best-effort: huge pages come first because pinned pages can no longer be
//! collapsed by `khugepaged` / `MADV_COLLAPSE`.

const HUGE_PAGE: usize = 2 << 20;

/// The whole huge pages inside `[addr, addr + len)`, as `(start, len)`.
fn huge_page_span(addr: usize, len: usize) -> Option<(usize, usize)> {
    let start = addr.checked_next_multiple_of(HUGE_PAGE)?;
    let end = addr.checked_add(len)? / HUGE_PAGE * HUGE_PAGE;
    (end > start).then(|| (start, end - start))
}

/// Ask the kernel to back `bytes` with 2 MiB huge pages and collapse pages already populated.
/// Only whole huge pages inside `bytes` are touched. Returns bytes advised (0 off Linux or on refusal).
pub fn advise_huge_pages(bytes: &[u8]) -> usize {
    let Some((start, len)) = huge_page_span(bytes.as_ptr() as usize, bytes.len()) else {
        return 0;
    };
    #[cfg(target_os = "linux")]
    {
        // The kernel ABI value (Linux 6.1+); libc only defines it for glibc.
        const MADV_COLLAPSE: libc::c_int = 25;
        let ptr = start as *mut libc::c_void;
        // SAFETY: [start, start + len) lies inside `bytes`, and neither advice changes contents.
        unsafe {
            if libc::madvise(ptr, len, libc::MADV_HUGEPAGE) != 0 {
                return 0;
            }
            // Older kernels refuse; khugepaged then collapses the range in the background.
            libc::madvise(ptr, len, MADV_COLLAPSE);
        }
        len
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = start;
        let _ = len;
        0
    }
}

#[cfg(feature = "cuda")]
mod cuda {
    use std::ffi::c_void;
    use std::sync::Arc;

    use candle_core::cuda::cudarc::driver::{sys, CudaContext};
    use candle_core::{Device, Error, Result};

    /// RAII guard for a `cuMemHostRegister_v2(PORTABLE)` host memory registration.
    /// Keeps `_owner` alive until after `cuMemHostUnregister` runs on drop.
    pub struct PinnedHostReg<T> {
        ctx: Arc<CudaContext>,
        ptr: *mut c_void,
        len: usize,
        _owner: T,
    }

    // SAFETY: `ptr` is only handed back to the driver on drop; `_owner` keeps the backing memory alive.
    unsafe impl<T: Send> Send for PinnedHostReg<T> {}
    unsafe impl<T: Sync> Sync for PinnedHostReg<T> {}

    impl<T> PinnedHostReg<T> {
        /// Page-lock `[ptr, ptr + len)` owned by `owner` for async DMA on `device`.
        /// Returns `Ok(None)` off CUDA, for empty ranges, or when already registered.
        ///
        /// # Safety
        /// `[ptr, ptr + len)` must remain valid and immobile for the lifetime of `owner`.
        pub unsafe fn register(
            device: &Device,
            ptr: *const u8,
            len: usize,
            owner: T,
        ) -> Result<Option<Self>> {
            let Device::Cuda(dev) = device else {
                return Ok(None);
            };
            if len == 0 {
                return Ok(None);
            }
            let ctx = dev.cuda_stream().context().clone();
            ctx.bind_to_thread().map_err(Error::wrap)?;
            let raw = ptr as *mut c_void;
            let r = sys::cuMemHostRegister_v2(raw, len, sys::CU_MEMHOSTREGISTER_PORTABLE);
            if r == sys::CUresult::CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED {
                return Ok(None);
            }
            r.result().map_err(Error::wrap)?;
            Ok(Some(Self {
                ctx,
                ptr: raw,
                len,
                _owner: owner,
            }))
        }

        #[inline]
        pub fn len(&self) -> usize {
            self.len
        }
    }

    impl<T> Drop for PinnedHostReg<T> {
        fn drop(&mut self) {
            if self.ctx.bind_to_thread().is_ok() {
                // SAFETY: `ptr` was registered by `Self::register`, and `_owner` is still alive.
                unsafe {
                    let _ = sys::cuMemHostUnregister(self.ptr);
                }
            }
        }
    }
}

#[cfg(feature = "cuda")]
pub use cuda::PinnedHostReg;

#[cfg(not(feature = "cuda"))]
pub struct PinnedHostReg<T> {
    _owner: std::marker::PhantomData<T>,
}

#[cfg(not(feature = "cuda"))]
impl<T> PinnedHostReg<T> {
    /// # Safety
    /// See CUDA implementation.
    pub unsafe fn register(
        _device: &candle_core::Device,
        _ptr: *const u8,
        _len: usize,
        _owner: T,
    ) -> candle_core::Result<Option<Self>> {
        Ok(None)
    }

    pub fn len(&self) -> usize {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn huge_page_span_keeps_whole_pages_inside_the_range() {
        let h = HUGE_PAGE;
        assert_eq!(huge_page_span(4 * h, 2 * h + h / 2), Some((4 * h, 2 * h)));
        assert_eq!(huge_page_span(4 * h + 1, 3 * h), Some((5 * h, 2 * h)));
        assert_eq!(huge_page_span(4 * h, h - 1), None);
        assert_eq!(huge_page_span(4 * h + 1, h), None);
        assert_eq!(huge_page_span(usize::MAX - 10, 100), None);
    }
}

#[cfg(all(test, feature = "cuda"))]
mod h2d_probe {
    //! `cargo test --release h2d_bandwidth -- --nocapture`: host-to-device copy bandwidth probe
    //! comparing registered (`cuMemHostRegister`) vs plain pageable memory.

    use candle_core::cuda::cudarc::driver::sys;

    const MIB: usize = 512;

    fn rate(label: &str, bytes: &[u8], registered: bool) {
        let device = candle_core::Device::new_cuda(0).expect("cuda device");
        let cuda = device.as_cuda_device().expect("cuda");
        let stream = cuda.cuda_stream();
        let mut dst = unsafe { cuda.alloc::<u8>(bytes.len()) }.expect("device buffer");
        if registered {
            unsafe {
                let r = sys::cuMemHostRegister_v2(
                    bytes.as_ptr() as *mut std::ffi::c_void,
                    bytes.len(),
                    sys::CU_MEMHOSTREGISTER_PORTABLE,
                );
                assert_eq!(r, sys::CUresult::CUDA_SUCCESS, "host register");
            }
        }
        stream.memcpy_htod(bytes, &mut dst).expect("warmup copy");
        stream.synchronize().expect("sync");
        let start = std::time::Instant::now();
        const ROUNDS: usize = 4;
        for _ in 0..ROUNDS {
            stream.memcpy_htod(bytes, &mut dst).expect("copy");
        }
        stream.synchronize().expect("sync");
        let elapsed = start.elapsed().as_secs_f64() / ROUNDS as f64;
        let gbs = bytes.len() as f64 / elapsed / 1e9;
        eprintln!(
            "H2D {label:10} {:4} MiB: {:.1} ms, {gbs:.1} GB/s",
            bytes.len() >> 20,
            elapsed * 1e3
        );
        if registered {
            unsafe {
                sys::cuMemHostUnregister(bytes.as_ptr() as *mut std::ffi::c_void);
            }
        }
    }

    fn rate_parts(label: &str, parts: &[Vec<u8>], registered: bool, advise_huge: bool) {
        let device = candle_core::Device::new_cuda(0).expect("cuda device");
        let cuda = device.as_cuda_device().expect("cuda");
        let stream = cuda.cuda_stream();
        let mut dsts: Vec<_> = parts
            .iter()
            .map(|p| unsafe { cuda.alloc::<u8>(p.len()) }.expect("device buffer"))
            .collect();
        let total: usize = parts.iter().map(|p| p.len()).sum();
        if advise_huge {
            for p in parts {
                super::advise_huge_pages(p);
            }
        }
        if registered {
            for p in parts {
                unsafe {
                    let r = sys::cuMemHostRegister_v2(
                        p.as_ptr() as *mut std::ffi::c_void,
                        p.len(),
                        sys::CU_MEMHOSTREGISTER_PORTABLE,
                    );
                    assert_eq!(r, sys::CUresult::CUDA_SUCCESS, "host register");
                }
            }
        }
        let copy = |dsts: &mut Vec<_>| {
            for (dst, src) in dsts.iter_mut().zip(parts) {
                stream.memcpy_htod(src, dst).expect("copy");
            }
            stream.synchronize().expect("sync");
        };
        copy(&mut dsts);
        let start = std::time::Instant::now();
        const ROUNDS: usize = 4;
        for _ in 0..ROUNDS {
            copy(&mut dsts);
        }
        let elapsed = start.elapsed().as_secs_f64() / ROUNDS as f64;
        eprintln!(
            "H2D {label:22} {:4} MiB x {}: {:.1} ms, {:.1} GB/s",
            total >> 20,
            parts.len(),
            elapsed * 1e3,
            total as f64 / elapsed / 1e9
        );
        if registered {
            for p in parts {
                unsafe {
                    sys::cuMemHostUnregister(p.as_ptr() as *mut std::ffi::c_void);
                }
            }
        }
    }

    #[test]
    #[ignore = "instrument: cargo test h2d_ -- --ignored --nocapture"]
    fn h2d_second_stream() {
        let device = candle_core::Device::new_cuda(0).expect("cuda device");
        let cuda = device.as_cuda_device().expect("cuda");
        let third = (MIB << 20) / 3;
        let parts: Vec<Vec<u8>> = (0..3).map(|_| vec![7u8; third]).collect();
        for p in &parts {
            unsafe {
                let r = sys::cuMemHostRegister_v2(
                    p.as_ptr() as *mut std::ffi::c_void,
                    p.len(),
                    sys::CU_MEMHOSTREGISTER_PORTABLE,
                );
                assert_eq!(r, sys::CUresult::CUDA_SUCCESS, "host register");
            }
        }
        let mut dsts: Vec<_> = parts
            .iter()
            .map(|p| unsafe { cuda.alloc::<u8>(p.len()) }.expect("device buffer"))
            .collect();
        let second = cuda.cuda_stream().context().new_stream().expect("second stream");
        let total: usize = parts.iter().map(|p| p.len()).sum();
        let default = cuda.cuda_stream().clone();
        for (label, stream) in [("default", &default), ("second", &second)] {
            let copy = |dsts: &mut Vec<_>| {
                for (dst, src) in dsts.iter_mut().zip(&parts) {
                    stream.memcpy_htod(src, dst).expect("copy");
                }
                stream.synchronize().expect("sync");
            };
            copy(&mut dsts);
            let start = std::time::Instant::now();
            const ROUNDS: usize = 4;
            for _ in 0..ROUNDS {
                copy(&mut dsts);
            }
            let elapsed = start.elapsed().as_secs_f64() / ROUNDS as f64;
            eprintln!(
                "H2D {label:8} stream {:4} MiB x 3: {:.1} ms, {:.1} GB/s",
                total >> 20,
                elapsed * 1e3,
                total as f64 / elapsed / 1e9
            );
        }
        for p in &parts {
            unsafe {
                sys::cuMemHostUnregister(p.as_ptr() as *mut std::ffi::c_void);
            }
        }
    }

    #[test]
    #[ignore = "instrument: cargo test h2d_ -- --ignored --nocapture"]
    fn h2d_three_parts() {
        let third = (MIB << 20) / 3;
        let parts: Vec<Vec<u8>> = (0..3).map(|_| vec![7u8; third]).collect();
        rate_parts("3 parts pageable", &parts, false, false);
        rate_parts("3 parts registered", &parts, true, false);
        rate_parts("3 parts reg+huge", &parts, true, true);
    }

    #[test]
    #[ignore = "instrument: cargo test h2d_ -- --ignored --nocapture"]
    fn h2d_bandwidth() {
        let pageable = vec![7u8; MIB << 20];
        rate("pageable", &pageable, false);
        drop(pageable);
        let mut pinned = vec![7u8; MIB << 20];
        rate("registered", &pinned, true);
        pinned.fill(9);
        rate("registered2", &pinned, true);
    }
}
