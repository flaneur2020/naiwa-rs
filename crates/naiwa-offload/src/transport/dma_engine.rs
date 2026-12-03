//! Unified asynchronous DMA engine ([`DmaEngine`]) and device target descriptor ([`DeviceSpan`]).
//!
//! Deep module: callers never touch raw `CudaStream`, `CudaEvent`, or CUDA driver FFI.
//! [`DmaEngine`] owns a non-blocking copy stream, candle's compute stream, and reusable
//! bidirectional handoff events (`handoff_to_compute` / `handoff_from_compute`).

/// A contiguous writable device memory range (`ptr`, `len`) for asynchronous DMA.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DeviceSpan {
    pub(crate) ptr: u64,
    pub(crate) len: usize,
}

#[cfg(feature = "cuda")]
mod cuda {
    use std::sync::{Arc, Mutex};

    use candle_core::cuda::cudarc::driver::{result, sys, CudaEvent, CudaStream};
    use candle_core::{Device, Error, Result};

    use super::DeviceSpan;
    use crate::transport::cuda_ops;
    use crate::transport::fence::Fence;

    /// Dedicated non-blocking CUDA DMA engine overlapping PCIe/D2D transfers with compute.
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

        /// Wait on the host for all transfers queued on the copy stream.
        pub(crate) fn synchronize(&self) -> Result<()> {
            self.stream.synchronize().map_err(Error::wrap)
        }

        /// Wait on the host for all work queued on the compute stream.
        pub(crate) fn sync_compute(&self) -> Result<()> {
            self.compute.synchronize().map_err(Error::wrap)
        }

        /// Wait on the host for `fence` to complete, ensuring CUDA context is bound.
        pub(crate) fn sync_fence(&self, fence: &Fence) -> Result<()> {
            cuda_ops::bind_stream_ctx(&self.stream)?;
            if let Some(event) = fence.event() {
                event.lock().unwrap().synchronize().map_err(Error::wrap)?;
            }
            Ok(())
        }

        /// Flush the compute stream's pushbuffer so queued kernels launch while the CPU polls.
        #[inline]
        pub(crate) fn kick_compute(&self) -> Result<()> {
            cuda_ops::bind_stream_ctx(&self.compute)?;
            cuda_ops::kick_stream(&self.compute);
            Ok(())
        }

        /// GPU-side barrier: order subsequent compute work after everything queued on the copy stream.
        #[inline]
        pub(crate) fn handoff_to_compute(&self) -> Result<()> {
            cuda_ops::bind_stream_ctx(&self.compute)?;
            cuda_ops::handoff(&self.stream, &self.compute, &self.to_compute)
        }

        /// GPU-side barrier: order subsequent copy work after everything queued on the compute stream.
        #[inline]
        pub(crate) fn handoff_from_compute(&self) -> Result<()> {
            cuda_ops::bind_stream_ctx(&self.compute)?;
            cuda_ops::handoff(&self.compute, &self.stream, &self.from_compute)
        }

        /// Bind context and order subsequent copy work after `fence` (GPU-side wait).
        pub(crate) fn wait_fence(&self, fence: &Fence) -> Result<()> {
            cuda_ops::bind_stream_ctx(&self.stream)?;
            if let Some(event) = fence.event() {
                self.stream
                    .wait(&event.lock().unwrap())
                    .map_err(Error::wrap)?;
            }
            Ok(())
        }

        /// Enqueue an async H2D copy on the copy stream.
        ///
        /// # Safety
        /// `src_host` must stay valid until completion; `dst_dev` must cover `bytes`.
        #[inline]
        pub(crate) unsafe fn h2d_async(
            &self,
            dst_dev: sys::CUdeviceptr,
            src_host: *const u8,
            bytes: usize,
            label: &str,
        ) -> Result<()> {
            cuda_ops::memcpy_h2d_async(dst_dev, src_host, bytes, &self.stream, label)
        }

        /// Enqueue an async D2H copy on the copy stream.
        ///
        /// # Safety
        /// `dst_host` must stay valid and unaliased until completion; `src_dev` must cover `bytes`.
        #[inline]
        pub(crate) unsafe fn d2h_async(
            &self,
            dst_host: *mut u8,
            src_dev: sys::CUdeviceptr,
            bytes: usize,
            label: &str,
        ) -> Result<()> {
            cuda_ops::memcpy_d2h_async(dst_host, src_dev, bytes, &self.stream, label)
        }

        /// Enqueue an async D2D copy on the copy stream.
        ///
        /// # Safety
        /// `src_dev` and `dst_dev` must each cover `bytes` of device memory.
        #[inline]
        pub(crate) unsafe fn d2d_async(
            &self,
            dst_dev: sys::CUdeviceptr,
            src_dev: sys::CUdeviceptr,
            bytes: usize,
            label: &str,
        ) -> Result<()> {
            cuda_ops::memcpy_d2d_async(dst_dev, src_dev, bytes, &self.stream, label)
        }

        /// Zero `bytes` of device memory asynchronously on the copy stream.
        ///
        /// # Safety
        /// `dst_dev` must cover `bytes` of writable device memory.
        #[inline]
        pub(crate) unsafe fn memset_zero_async(
            &self,
            dst_dev: sys::CUdeviceptr,
            bytes: usize,
            label: &str,
        ) -> Result<()> {
            cuda_ops::memset_d8_async(dst_dev, 0, bytes, &self.stream, label)
        }

        /// Enqueue an async H2D copy on the compute stream.
        ///
        /// # Safety
        /// `src_host` must stay valid until completion; `dst_dev` must cover `bytes`.
        #[inline]
        pub(crate) unsafe fn compute_h2d_async(
            &self,
            dst_dev: sys::CUdeviceptr,
            src_host: *const u8,
            bytes: usize,
            label: &str,
        ) -> Result<()> {
            cuda_ops::bind_stream_ctx(&self.compute)?;
            cuda_ops::memcpy_h2d_async(dst_dev, src_host, bytes, &self.compute, label)
        }

        /// Copy `bytes` from device to host on the compute stream and wait for completion.
        ///
        /// # Safety
        /// `dst_host` and `src_dev` must each cover `bytes`.
        #[inline]
        pub(crate) unsafe fn compute_d2h_sync(
            &self,
            dst_host: *mut u8,
            src_dev: sys::CUdeviceptr,
            bytes: usize,
            label: &str,
        ) -> Result<()> {
            cuda_ops::bind_stream_ctx(&self.compute)?;
            cuda_ops::memcpy_d2h_async(dst_host, src_dev, bytes, &self.compute, label)?;
            self.compute.synchronize().map_err(Error::wrap)
        }

        /// Enqueue a stream-ordered D2D copy on the compute stream.
        ///
        /// # Safety
        /// `src_dev` and `dst_dev` must each cover `bytes` of device memory.
        #[inline]
        pub(crate) unsafe fn compute_d2d_async(
            &self,
            dst_dev: sys::CUdeviceptr,
            src_dev: sys::CUdeviceptr,
            bytes: usize,
            label: &str,
        ) -> Result<()> {
            cuda_ops::memcpy_d2d_async(dst_dev, src_dev, bytes, &self.compute, label)
        }

        /// Queue async copies (`src.len() <= dst.len`) after `fence`, then record `done`.
        ///
        /// # Safety
        /// Every `src` must be page-locked and live until `done` completes.
        pub(crate) unsafe fn upload_async(
            &self,
            fence: &Fence,
            parts: &[(DeviceSpan, &[u8])],
            done: &Fence,
        ) -> Result<()> {
            if let Some((start, _)) = done.timing() {
                start.record(&self.stream).map_err(Error::wrap)?;
            }
            self.queue_copies(fence, parts, false)?;
            if let Some((_, stop)) = done.timing() {
                stop.record(&self.stream).map_err(Error::wrap)?;
            }
            done.record_copy(self)
        }

        /// Queue exact-size async copies after `fence` without recording a completion fence.
        ///
        /// # Safety
        /// As [`Self::upload_async`], minus the fence: caller must record one after the last copy.
        pub(crate) unsafe fn queue_async(
            &self,
            fence: &Fence,
            parts: &[(DeviceSpan, &[u8])],
        ) -> Result<()> {
            self.queue_copies(fence, parts, true)
        }

        /// Copy each `src` into its exact-size `dst` after `fence`, then synchronize.
        pub(crate) fn upload(&self, fence: &Fence, parts: &[(DeviceSpan, &[u8])]) -> Result<()> {
            self.queue_copies(fence, parts, true)?;
            self.stream.synchronize().map_err(Error::wrap)
        }

        fn queue_copies(
            &self,
            fence: &Fence,
            parts: &[(DeviceSpan, &[u8])],
            exact: bool,
        ) -> Result<()> {
            self.wait_fence(fence)?;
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
                // SAFETY: caller guarantees `dst` and `src` stay live until completion.
                unsafe { result::memcpy_htod_async(dst.ptr, src, self.stream.cu_stream()) }
                    .map_err(Error::wrap)?;
            }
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

    use super::DeviceSpan;
    use crate::transport::fence::Fence;

    pub(crate) enum DmaEngine {}

    impl DmaEngine {
        pub(crate) fn for_device(_device: &Device) -> Option<Arc<Self>> {
            None
        }
        pub(crate) fn synchronize(&self) -> Result<()> {
            match *self {}
        }
        pub(crate) fn handoff_from_compute(&self) -> Result<()> {
            match *self {}
        }
        pub(crate) fn upload(&self, _fence: &Fence, _parts: &[(DeviceSpan, &[u8])]) -> Result<()> {
            match *self {}
        }
        /// # Safety
        /// See the CUDA version.
        pub(crate) unsafe fn upload_async(
            &self,
            _fence: &Fence,
            _parts: &[(DeviceSpan, &[u8])],
            _done: &Fence,
        ) -> Result<()> {
            match *self {}
        }
        /// # Safety
        /// See the CUDA version.
        pub(crate) unsafe fn queue_async(
            &self,
            _fence: &Fence,
            _parts: &[(DeviceSpan, &[u8])],
        ) -> Result<()> {
            match *self {}
        }
    }
}

#[cfg(not(feature = "cuda"))]
pub(crate) use stub::DmaEngine;
