//! Minimal asynchronous DMA engine ([`DmaEngine`]): 6 methods over [`DmaLane`] and [`DmaTask`].
//!
//! Deep module: callers never touch raw `CudaStream`, `CudaEvent`, or CUDA driver FFI.
//! [`DmaEngine`] owns a non-blocking copy stream, candle's compute stream, and reusable
//! bidirectional handoff events (`handoff(DmaLane::Copy | DmaLane::Compute)`).

use crate::transport::fence::Fence;

/// A contiguous writable device memory range (`ptr`, `len`) for asynchronous DMA.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DeviceSpan {
    pub(crate) ptr: u64,
    pub(crate) len: usize,
}

/// Which GPU stream executes a [`DmaTask`], handoff, or host sync.
#[derive(Clone, Copy, Debug)]
pub(crate) enum DmaLane {
    /// Dedicated non-blocking copy stream overlapping PCIe/D2D transfers with compute.
    Copy,
    /// Candle's default compute stream on the same device.
    Compute,
}

/// Hardware DMA operation submitted to [`DmaEngine::submit`].
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) enum DmaTask<'a> {
    /// Host-to-device copy (`src` -> `dst`).
    H2d {
        dst: u64,
        src: *const u8,
        bytes: usize,
    },
    /// Device-to-host copy (`src` -> `dst`).
    D2h {
        dst: *mut u8,
        src: u64,
        bytes: usize,
    },
    /// Device-to-device copy (`src` -> `dst`).
    D2d { dst: u64, src: u64, bytes: usize },
    /// Zero-fill `bytes` at `dst`.
    Zero { dst: u64, bytes: usize },
    /// Batched host-slice uploads into device spans, ordered after `after` and optionally
    /// recording `done` (including `NAIWA_COPY_TIME` timing when `done` was created timed).
    UploadSpans {
        after: &'a Fence,
        parts: &'a [(DeviceSpan, &'a [u8])],
        done: Option<&'a Fence>,
        exact: bool,
    },
}

#[cfg(feature = "cuda")]
mod cuda {
    use std::sync::{Arc, Mutex};

    use candle_core::cuda::cudarc::driver::{result, CudaEvent, CudaStream};
    use candle_core::{Device, Error, Result};

    use super::{DmaLane, DmaTask};
    use crate::transport::cuda_ops;

    /// Non-blocking CUDA DMA engine overlapping PCIe/D2D transfers with compute.
    pub(crate) struct DmaEngine {
        stream: Arc<CudaStream>,
        compute: Arc<CudaStream>,
        to_compute: CudaEvent,
        from_compute: CudaEvent,
    }

    impl DmaEngine {
        /// Create a dedicated non-blocking copy stream paired with `device`'s compute stream.
        /// Returns `Ok(None)` off CUDA.
        pub(crate) fn new(device: &Device) -> Result<Option<Self>> {
            let Device::Cuda(dev) = device else {
                return Ok(None);
            };
            let compute = dev.cuda_stream();
            cuda_ops::bind_stream_ctx(&compute)?;
            let stream = compute.context().new_stream().map_err(Error::wrap)?;
            let to_compute = cuda_ops::new_event(&compute)?;
            let from_compute = cuda_ops::new_event(&compute)?;
            Ok(Some(Self {
                stream,
                compute,
                to_compute,
                from_compute,
            }))
        }

        /// Return the shared per-device DMA engine (created on first use; `None` off CUDA or on error).
        pub(crate) fn for_device(device: &Device) -> Option<Arc<Self>> {
            let Device::Cuda(dev) = device else {
                return None;
            };
            static ENGINES: Mutex<Vec<(usize, Arc<DmaEngine>)>> = Mutex::new(Vec::new());
            let ordinal = dev.cuda_stream().context().ordinal();
            let mut guard = ENGINES.lock().unwrap();
            if let Some((_, dma)) = guard.iter().find(|(ord, _)| *ord == ordinal) {
                return Some(Arc::clone(dma));
            }
            match Self::new(device) {
                Ok(Some(dma)) => {
                    let dma = Arc::new(dma);
                    guard.push((ordinal, Arc::clone(&dma)));
                    Some(dma)
                }
                Ok(None) => None,
                Err(e) => {
                    tracing::warn!(
                        "no CUDA DMA engine ({e}); expert uploads will not overlap compute"
                    );
                    None
                }
            }
        }

        #[inline]
        pub(in crate::transport) fn stream(&self) -> &CudaStream {
            &self.stream
        }

        #[inline]
        fn lane_stream(&self, lane: DmaLane) -> &CudaStream {
            match lane {
                DmaLane::Copy => &self.stream,
                DmaLane::Compute => &self.compute,
            }
        }

        /// Enqueue `task` asynchronously on `lane` (automatically binds CUDA context).
        ///
        /// # Safety
        /// All host and device memory referenced by `task` must remain valid (and unaliased for
        /// writes) until `lane` finishes executing `task`.
        pub(crate) unsafe fn submit(&self, lane: DmaLane, task: DmaTask<'_>) -> Result<()> {
            let stream = self.lane_stream(lane);
            cuda_ops::bind_stream_ctx(stream)?;
            match task {
                DmaTask::H2d { dst, src, bytes } => {
                    cuda_ops::memcpy_h2d_async(dst, src, bytes, stream, "DmaTask::H2d")
                }
                DmaTask::D2h { dst, src, bytes } => {
                    cuda_ops::memcpy_d2h_async(dst, src, bytes, stream, "DmaTask::D2h")
                }
                DmaTask::D2d { dst, src, bytes } => {
                    cuda_ops::memcpy_d2d_async(dst, src, bytes, stream, "DmaTask::D2d")
                }
                DmaTask::Zero { dst, bytes } => {
                    cuda_ops::memset_d8_async(dst, 0, bytes, stream, "DmaTask::Zero")
                }
                DmaTask::UploadSpans {
                    after,
                    parts,
                    done,
                    exact,
                } => {
                    debug_assert!(
                        matches!(lane, DmaLane::Copy),
                        "UploadSpans runs on DmaLane::Copy"
                    );
                    if let Some((start, _)) = done.and_then(|d| d.timing()) {
                        start.record(&self.stream).map_err(Error::wrap)?;
                    }
                    after.wait_copy(self)?;
                    for (dst, src) in parts {
                        let bad = if exact {
                            src.len() != dst.len
                        } else {
                            src.len() > dst.len
                        };
                        if bad {
                            candle_core::bail!(
                                "slot upload of {} bytes into a {}-byte slot",
                                src.len(),
                                dst.len
                            );
                        }
                        result::memcpy_htod_async(dst.ptr, src, self.stream.cu_stream())
                            .map_err(Error::wrap)?;
                    }
                    if let Some((_, stop)) = done.and_then(|d| d.timing()) {
                        stop.record(&self.stream).map_err(Error::wrap)?;
                    }
                    if let Some(done) = done {
                        done.record_copy(self)?;
                    }
                    Ok(())
                }
            }
        }

        /// GPU-side barrier from `from` lane to the other lane (`Copy -> Compute` or `Compute -> Copy`).
        #[inline]
        pub(crate) fn handoff(&self, from: DmaLane) -> Result<()> {
            cuda_ops::bind_stream_ctx(&self.compute)?;
            match from {
                DmaLane::Copy => cuda_ops::handoff(&self.stream, &self.compute, &self.to_compute),
                DmaLane::Compute => {
                    cuda_ops::handoff(&self.compute, &self.stream, &self.from_compute)
                }
            }
        }

        /// Wait on the host for all queued work on `lane` to complete.
        #[inline]
        pub(crate) fn sync(&self, lane: DmaLane) -> Result<()> {
            self.lane_stream(lane).synchronize().map_err(Error::wrap)
        }

        /// Flush the compute stream's pushbuffer so queued kernels launch while the CPU polls.
        #[inline]
        pub(crate) fn kick_compute(&self) -> Result<()> {
            cuda_ops::bind_stream_ctx(&self.compute)?;
            cuda_ops::kick_stream(&self.compute);
            Ok(())
        }
    }
}

#[cfg(feature = "cuda")]
pub(crate) use cuda::DmaEngine;

#[cfg(not(feature = "cuda"))]
mod stub {
    use std::sync::Arc;

    use candle_core::{Device, Result};

    use super::{DmaLane, DmaTask};

    pub(crate) enum DmaEngine {}

    impl DmaEngine {
        pub(crate) fn for_device(_device: &Device) -> Option<Arc<Self>> {
            None
        }
        /// # Safety
        /// See the CUDA version.
        pub(crate) unsafe fn submit(&self, _lane: DmaLane, _task: DmaTask<'_>) -> Result<()> {
            match *self {}
        }
        pub(crate) fn handoff(&self, _from: DmaLane) -> Result<()> {
            match *self {}
        }
        pub(crate) fn sync(&self, _lane: DmaLane) -> Result<()> {
            match *self {}
        }
    }
}

#[cfg(not(feature = "cuda"))]
pub(crate) use stub::DmaEngine;
