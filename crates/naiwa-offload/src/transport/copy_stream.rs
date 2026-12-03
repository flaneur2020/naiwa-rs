//! Asynchronous CUDA copy stream, completion events, and read fences shared by both MoE and
//! Attention offload engines.
//!
//! Strictly tensor-format-agnostic (L1 `transport`): operates on raw device byte spans
//! ([`DeviceSpan`]), host byte slices, CUDA events, and streams. Quantized tensor / bank views
//! live in Layer 2 (`memory::moe::slot::SlotMemory`).

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;
use std::time::Duration;

pub use super::device_mem::{free_bytes, trim_device_pool};

/// A contiguous writable device memory range (`ptr`, `len`) for asynchronous copy-stream DMA.
#[derive(Clone, Copy, Debug)]
pub struct DeviceSpan {
    pub ptr: u64,
    pub len: usize,
}

/// Block until `owner` is the only reference to its value, i.e. every reader that captured a
/// clone has finished with it (and recorded its [`ReadFence`]).
pub fn wait_for_readers<T>(owner: &Arc<T>) {
    while Arc::strong_count(owner) > 1 {
        std::thread::sleep(Duration::from_micros(50));
    }
}

/// One copy stream per CUDA device, created on first use and shared by its layers.
#[derive(Default)]
pub struct CopyStreams(std::sync::Mutex<Vec<(candle_core::Device, Arc<CopyStream>)>>);

impl CopyStreams {
    /// `None` off CUDA, or when the stream cannot be created (logged once per device).
    pub fn get(&self, device: &candle_core::Device) -> Option<Arc<CopyStream>> {
        let mut streams = self.0.lock().unwrap();
        if let Some((_, cs)) = streams.iter().find(|(d, _)| d.same_device(device)) {
            return Some(Arc::clone(cs));
        }
        match CopyStream::new(device) {
            Ok(Some(cs)) => {
                let cs = Arc::new(cs);
                streams.push((device.clone(), Arc::clone(&cs)));
                Some(cs)
            }
            Ok(None) => None,
            Err(e) => {
                tracing::warn!(
                    "no CUDA copy stream ({e}); expert uploads will not overlap compute"
                );
                None
            }
        }
    }
}

#[cfg(feature = "cuda")]
mod cuda {
    use std::sync::{Arc, Mutex};

    use candle_core::cuda::cudarc::driver::{result, sys, CudaEvent, CudaStream};
    use candle_core::{Device, Error, Result};

    use super::DeviceSpan;
    use crate::transport::cuda_ops;

    /// Marks the point on candle's stream after which a slot is no longer read.
    pub struct ReadFence {
        /// `None` on non-CUDA devices and for slots that are never overwritten.
        event: Mutex<Option<CudaEvent>>,
    }

    impl ReadFence {
        pub fn new(device: &Device) -> Result<Self> {
            let event = match device {
                Device::Cuda(dev) => Some(cuda_ops::new_event(&dev.cuda_stream())?),
                _ => None,
            };
            Ok(Self {
                event: Mutex::new(event),
            })
        }

        pub fn none() -> Self {
            Self {
                event: Mutex::new(None),
            }
        }

        /// Call after enqueueing every kernel that reads the slot. Recording under the lock keeps
        /// the stored event the latest one, whatever order concurrent readers arrive in.
        pub fn record_reads(&self, device: &Device) -> Result<()> {
            let event = self.event.lock().unwrap();
            if let (Some(event), Device::Cuda(dev)) = (event.as_ref(), device) {
                event.record(&dev.cuda_stream()).map_err(Error::wrap)?;
            }
            Ok(())
        }
    }

    /// Dedicated non-blocking CUDA copy stream overlapping PCIe DMA with compute.
    pub struct CopyStream {
        stream: Arc<CudaStream>,
        device: Device,
    }

    impl CopyStream {
        /// `None` when `device` is not CUDA.
        pub fn new(device: &Device) -> Result<Option<Self>> {
            let Device::Cuda(dev) = device else {
                return Ok(None);
            };
            let cstream = dev.cuda_stream();
            cuda_ops::bind_stream_ctx(&cstream)?;
            let stream = cstream.context().new_stream().map_err(Error::wrap)?;
            Ok(Some(Self {
                stream,
                device: device.clone(),
            }))
        }

        #[inline]
        #[allow(dead_code)]
        pub fn device(&self) -> &Device {
            &self.device
        }

        /// Wait for everything queued on this stream so far.
        pub fn synchronize(&self) -> Result<()> {
            self.stream.synchronize().map_err(Error::wrap)
        }

        /// Bind this stream's CUDA context to the calling thread.
        #[inline]
        pub(crate) fn bind_ctx(&self) -> Result<()> {
            cuda_ops::bind_stream_ctx(&self.stream)
        }

        /// The raw `CudaStream`, for diagnostics and low-level interop.
        #[inline]
        pub fn cuda_stream(&self) -> &Arc<CudaStream> {
            &self.stream
        }

        /// Order this stream after everything already queued on candle's stream.
        pub fn after_device_work(&self) -> Result<()> {
            let Device::Cuda(dev) = &self.device else {
                return Ok(());
            };
            let done = dev.cuda_stream().record_event(None).map_err(Error::wrap)?;
            self.stream.wait(&done).map_err(Error::wrap)
        }

        /// Record `event` on this copy stream and make `compute` wait on it (GPU-side barrier).
        #[inline]
        pub(crate) fn handoff_to(&self, compute: &CudaStream, event: &CudaEvent) -> Result<()> {
            cuda_ops::handoff(&self.stream, compute, event)
        }

        /// Record `event` on `compute` and make this copy stream wait on it (GPU-side barrier).
        #[inline]
        pub(crate) fn handoff_from(&self, compute: &CudaStream, event: &CudaEvent) -> Result<()> {
            cuda_ops::handoff(compute, &self.stream, event)
        }

        /// Record `event` on this copy stream.
        #[inline]
        pub(crate) fn record_event(&self, event: &CudaEvent) -> Result<()> {
            event.record(&self.stream).map_err(Error::wrap)
        }

        /// Order subsequent work on this copy stream after `fence` (GPU-side event wait, no host sync).
        pub fn wait_fence(&self, fence: &ReadFence) -> Result<()> {
            cuda_ops::bind_stream_ctx(&self.stream)?;
            if let Some(event) = fence.event.lock().unwrap().as_ref() {
                self.stream.wait(event).map_err(Error::wrap)?;
            }
            Ok(())
        }

        /// Enqueue an async H2D copy on this copy stream.
        ///
        /// # Safety
        /// `src_host` must stay valid until this copy completes; `dst_dev` must cover `bytes`.
        #[inline]
        pub(crate) unsafe fn memcpy_h2d_async(
            &self,
            dst_dev: sys::CUdeviceptr,
            src_host: *const u8,
            bytes: usize,
            label: &str,
        ) -> Result<()> {
            cuda_ops::memcpy_h2d_async(dst_dev, src_host, bytes, &self.stream, label)
        }

        /// Enqueue an async D2H copy on this copy stream.
        ///
        /// # Safety
        /// `dst_host` must stay valid and unaliased until this copy completes; `src_dev` must cover `bytes`.
        #[inline]
        pub(crate) unsafe fn memcpy_d2h_async(
            &self,
            dst_host: *mut u8,
            src_dev: sys::CUdeviceptr,
            bytes: usize,
            label: &str,
        ) -> Result<()> {
            cuda_ops::memcpy_d2h_async(dst_host, src_dev, bytes, &self.stream, label)
        }

        /// Enqueue an async D2D copy on this copy stream.
        ///
        /// # Safety
        /// `src_dev` and `dst_dev` must each cover at least `bytes` of device memory.
        #[inline]
        pub(crate) unsafe fn memcpy_d2d_async(
            &self,
            dst_dev: sys::CUdeviceptr,
            src_dev: sys::CUdeviceptr,
            bytes: usize,
            label: &str,
        ) -> Result<()> {
            cuda_ops::memcpy_d2d_async(dst_dev, src_dev, bytes, &self.stream, label)
        }

        /// Queue async copies of each `src` into its `dst` once prior readers finish (`fence`),
        /// then record `done`. Allows `src.len() <= dst.len` for padded borrowed buffers.
        ///
        /// # Safety
        /// Every `src` must be page-locked and must stay alive and unmodified until `done` completes.
        pub unsafe fn upload_async(
            &self,
            fence: &ReadFence,
            parts: &[(DeviceSpan, &[u8])],
            done: &CopyDone,
        ) -> Result<()> {
            done.start_timing(self)?;
            self.queue_copies_bounded(fence, parts)?;
            done.stop_timing(self)?;
            done.event.record(&self.stream).map_err(Error::wrap)
        }

        /// Queue the copies and return at once without recording a completion event.
        ///
        /// # Safety
        /// As [`Self::upload_async`], minus the event: the caller must record one after the last copy.
        pub unsafe fn queue_async(
            &self,
            fence: &ReadFence,
            parts: &[(DeviceSpan, &[u8])],
        ) -> Result<()> {
            self.queue_copies(fence, parts)
        }

        /// Copy each `src` into its `dst` once prior readers finish (`fence`), then synchronize.
        pub fn upload(&self, fence: &ReadFence, parts: &[(DeviceSpan, &[u8])]) -> Result<()> {
            self.queue_copies(fence, parts)?;
            self.stream.synchronize().map_err(Error::wrap)
        }

        fn queue_copies_bounded(
            &self,
            fence: &ReadFence,
            parts: &[(DeviceSpan, &[u8])],
        ) -> Result<()> {
            self.wait_fence(fence)?;
            for (dst, src) in parts {
                if src.len() > dst.len {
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

        fn queue_copies(&self, fence: &ReadFence, parts: &[(DeviceSpan, &[u8])]) -> Result<()> {
            self.wait_fence(fence)?;
            for (dst, src) in parts {
                if src.len() != dst.len {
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

    /// Completion of an asynchronous upload, recorded on the copy stream.
    pub struct CopyDone {
        event: CudaEvent,
        timing: Option<Mutex<(CudaEvent, CudaEvent)>>,
    }

    impl CopyDone {
        pub fn new(cs: &CopyStream) -> Result<Self> {
            let event = cuda_ops::new_event(&cs.stream)?;
            let timing = if crate::config::diag().copy_time {
                let ctx = cs.stream.context();
                let ev = || {
                    ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))
                        .map_err(Error::wrap)
                };
                Some(Mutex::new((ev()?, ev()?)))
            } else {
                None
            };
            Ok(Self { event, timing })
        }

        pub fn record(&self, cs: &CopyStream) -> Result<()> {
            cuda_ops::bind_stream_ctx(&cs.stream)?;
            self.event.record(&cs.stream).map_err(Error::wrap)
        }

        pub fn wait_on(&self, device: &Device) -> Result<()> {
            let Device::Cuda(dev) = device else {
                return Ok(());
            };
            dev.cuda_stream().wait(&self.event).map_err(Error::wrap)
        }

        pub fn micros(&self) -> Option<f32> {
            let t = self.timing.as_ref()?;
            let (start, stop) = &*t.lock().unwrap();
            match start.elapsed_ms(stop) {
                Ok(ms) => Some(ms * 1e3),
                Err(e) => {
                    eprintln!("COPY_TIME: elapsed failed: {e:?}");
                    None
                }
            }
        }

        fn start_timing(&self, cs: &CopyStream) -> Result<()> {
            if let Some(t) = self.timing.as_ref() {
                let (start, _) = &*t.lock().unwrap();
                start.record(&cs.stream).map_err(Error::wrap)?;
            }
            Ok(())
        }

        fn stop_timing(&self, cs: &CopyStream) -> Result<()> {
            if let Some(t) = self.timing.as_ref() {
                let (_, stop) = &*t.lock().unwrap();
                stop.record(&cs.stream).map_err(Error::wrap)?;
            }
            Ok(())
        }
    }
}

#[cfg(feature = "cuda")]
pub use cuda::{CopyDone, CopyStream, ReadFence};

#[cfg(not(feature = "cuda"))]
mod stub {
    use candle_core::{Device, Result};

    use super::DeviceSpan;

    pub struct ReadFence;

    impl ReadFence {
        pub fn new(_device: &Device) -> Result<Self> {
            Ok(Self)
        }

        pub fn none() -> Self {
            Self
        }

        pub fn record_reads(&self, _device: &Device) -> Result<()> {
            Ok(())
        }
    }

    pub enum CopyDone {}

    impl CopyDone {
        pub fn new(cs: &CopyStream) -> Result<Self> {
            match *cs {}
        }

        pub fn record(&self, _cs: &CopyStream) -> Result<()> {
            match *self {}
        }

        pub fn wait_on(&self, _device: &Device) -> Result<()> {
            match *self {}
        }

        pub fn micros(&self) -> Option<f32> {
            match *self {}
        }
    }

    pub enum CopyStream {}

    impl CopyStream {
        pub fn synchronize(&self) -> Result<()> {
            match *self {}
        }

        /// # Safety
        /// See the CUDA version.
        pub unsafe fn upload_async(
            &self,
            _fence: &ReadFence,
            _parts: &[(DeviceSpan, &[u8])],
            _done: &CopyDone,
        ) -> Result<()> {
            match *self {}
        }

        /// # Safety
        /// See the CUDA version.
        pub unsafe fn queue_async(
            &self,
            _fence: &ReadFence,
            _parts: &[(DeviceSpan, &[u8])],
        ) -> Result<()> {
            match *self {}
        }

        pub fn new(_device: &Device) -> Result<Option<Self>> {
            Ok(None)
        }

        pub fn after_device_work(&self) -> Result<()> {
            match *self {}
        }

        pub fn upload(&self, _fence: &ReadFence, _parts: &[(DeviceSpan, &[u8])]) -> Result<()> {
            match *self {}
        }
    }
}

#[cfg(not(feature = "cuda"))]
pub use stub::{CopyDone, CopyStream, ReadFence};

/// Cross-thread completion handoff: pairs one persistent [`CopyDone`] event with a monotonic
/// claim counter so the consumer waits for whatever completion was most recently recorded.
pub struct PassCell {
    done: Arc<CopyDone>,
    claims: AtomicU32,
}

impl PassCell {
    pub fn new(done: Arc<CopyDone>) -> Self {
        Self {
            done,
            claims: AtomicU32::new(0),
        }
    }

    /// Producer: record completion of every copy queued on `cs` so far, then publish the claim.
    pub fn claim(&self, cs: &CopyStream) -> candle_core::Result<u32> {
        self.done.record(cs)?;
        Ok(self.claims.fetch_add(1, Ordering::AcqRel).wrapping_add(1))
    }

    /// Consumer: enqueue a GPU-side wait on `device`'s stream for the latest claim (no-op if none).
    pub fn wait_latest(&self, device: &candle_core::Device) -> candle_core::Result<Option<u32>> {
        let claims = self.claims.load(Ordering::Acquire);
        if claims == 0 {
            return Ok(None);
        }
        self.done.wait_on(device)?;
        Ok(Some(claims))
    }

    #[cfg(all(test, feature = "cuda"))]
    pub fn claimed(&self) -> u32 {
        self.claims.load(Ordering::Acquire)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use super::wait_for_readers;

    #[test]
    fn wait_for_readers_returns_once_clones_are_dropped() {
        let owner = Arc::new(());
        let reader = Arc::clone(&owner);
        let t = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            drop(reader);
        });
        let start = Instant::now();
        wait_for_readers(&owner);
        assert!(start.elapsed() >= Duration::from_millis(15));
        assert_eq!(Arc::strong_count(&owner), 1);
        t.join().unwrap();
        wait_for_readers(&owner);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn pass_cell_hands_the_latest_claim_to_the_consumer() {
        use super::{CopyDone, CopyStream, PassCell};
        use candle_core::Device;

        let Ok(dev) = Device::new_cuda(0) else {
            return;
        };
        let Ok(Some(cs)) = CopyStream::new(&dev) else {
            return;
        };
        let cell = PassCell::new(Arc::new(CopyDone::new(&cs).unwrap()));
        assert_eq!(cell.wait_latest(&dev).unwrap(), None, "no claim, no CUDA work");

        assert_eq!(cell.claim(&cs).unwrap(), 1);
        dev.synchronize().unwrap();
        assert_eq!(cell.wait_latest(&dev).unwrap(), Some(1));

        assert_eq!(cell.claim(&cs).unwrap(), 2);
        assert_eq!(cell.claimed(), 2);
        dev.synchronize().unwrap();
        assert_eq!(cell.wait_latest(&dev).unwrap(), Some(2));
    }
}
