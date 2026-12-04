//! Minimal asynchronous DMA engine ([`DmaEngine`]) over 4 pure hardware primitives ([`DmaTask`]).
//!
//! Deep module: owns a non-blocking copy stream, candle's compute stream, and reusable
//! bidirectional handoff events. Zero dependency on [`Fence`](super::Fence) or timing diagnostics.

/// Pure hardware DMA operation submitted to [`DmaEngine::submit`] or [`DmaEngine::submit_compute`].
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) enum DmaTask {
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
}

#[cfg(feature = "cuda")]
mod cuda {
    use std::ffi::c_void;
    use std::sync::{Arc, Mutex};

    use candle_core::cuda::cudarc::driver::{sys, CudaEvent, CudaStream};
    use candle_core::{Device, Error, Result};

    use super::DmaTask;
    use crate::transport::{bind_stream_ctx, cu_check, handoff, new_event};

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
            bind_stream_ctx(&compute)?;
            let stream = compute.context().new_stream().map_err(Error::wrap)?;
            let to_compute = new_event(&compute)?;
            let from_compute = new_event(&compute)?;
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

        /// Enqueue `task` asynchronously on the copy stream.
        ///
        /// # Safety
        /// All host/device memory referenced by `task` must remain valid until the copy stream finishes.
        #[inline]
        pub(crate) unsafe fn submit(&self, task: DmaTask) -> Result<()> {
            Self::run_on(&self.stream, task)
        }

        /// Enqueue `task` asynchronously on candle's compute stream.
        ///
        /// # Safety
        /// All host/device memory referenced by `task` must remain valid until the compute stream finishes.
        #[inline]
        pub(crate) unsafe fn submit_compute(&self, task: DmaTask) -> Result<()> {
            Self::run_on(&self.compute, task)
        }

        unsafe fn run_on(stream: &CudaStream, task: DmaTask) -> Result<()> {
            bind_stream_ctx(stream)?;
            let raw = stream.cu_stream();
            match task {
                DmaTask::H2d { dst, src, bytes } => cu_check(
                    sys::cuMemcpyHtoDAsync_v2(dst, src as *const c_void, bytes, raw),
                    "DmaTask::H2d",
                ),
                DmaTask::D2h { dst, src, bytes } => cu_check(
                    sys::cuMemcpyDtoHAsync_v2(dst as *mut c_void, src, bytes, raw),
                    "DmaTask::D2h",
                ),
                DmaTask::D2d { dst, src, bytes } => cu_check(
                    sys::cuMemcpyDtoDAsync_v2(dst, src, bytes, raw),
                    "DmaTask::D2d",
                ),
                DmaTask::Zero { dst, bytes } => {
                    cu_check(sys::cuMemsetD8Async(dst, 0, bytes, raw), "DmaTask::Zero")
                }
            }
        }

        /// GPU-side barrier: order subsequent compute work after everything queued on the copy stream.
        #[inline]
        pub(crate) fn handoff_to_compute(&self) -> Result<()> {
            bind_stream_ctx(&self.compute)?;
            handoff(&self.stream, &self.compute, &self.to_compute)
        }

        /// GPU-side barrier: order subsequent copy work after everything queued on the compute stream.
        #[inline]
        pub(crate) fn handoff_from_compute(&self) -> Result<()> {
            bind_stream_ctx(&self.compute)?;
            handoff(&self.compute, &self.stream, &self.from_compute)
        }

        /// Wait on the host for all transfers queued on the copy stream.
        #[inline]
        pub(crate) fn sync_copy(&self) -> Result<()> {
            self.stream.synchronize().map_err(Error::wrap)
        }

        /// Wait on the host for all work queued on the compute stream.
        #[inline]
        pub(crate) fn sync_compute(&self) -> Result<()> {
            self.compute.synchronize().map_err(Error::wrap)
        }

        /// Flush the compute stream's pushbuffer so queued kernels launch while the CPU polls.
        #[inline]
        pub(crate) fn kick_compute(&self) -> Result<()> {
            bind_stream_ctx(&self.compute)?;
            let _ = unsafe { sys::cuStreamQuery(self.compute.cu_stream()) };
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

    use super::DmaTask;

    pub(crate) enum DmaEngine {}

    impl DmaEngine {
        pub(crate) fn for_device(_device: &Device) -> Option<Arc<Self>> {
            None
        }
        /// # Safety
        /// See the CUDA version.
        pub(crate) unsafe fn submit(&self, _task: DmaTask) -> Result<()> {
            match *self {}
        }
        pub(crate) fn handoff_from_compute(&self) -> Result<()> {
            match *self {}
        }
        pub(crate) fn sync_copy(&self) -> Result<()> {
            match *self {}
        }
    }
}

#[cfg(not(feature = "cuda"))]
pub(crate) use stub::DmaEngine;
