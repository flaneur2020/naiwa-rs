//! Asynchronous DMA engine ([`DmaEngine`]) over [`DmaLane`] (`Copy` / `Compute`) and its pooled
//! completion handle ([`DmaHandle`]).
//!
//! Callers never construct or manage CUDA events directly:
//! - Transfers & control target a [`DmaLane`]: `h2d`, `d2h`, `d2d`, `zero`, `mark`, `sync`, `kick`.
//! - One-shot stream barriers read like English: `copy_before_compute()`, `compute_before_copy()`.
//! - `mark(lane)` and `timed_copy(|| ...)` return a cheaply `Clone`-able [`DmaHandle`] whose
//!   underlying `CudaEvent` recycles back into the engine's pool on `Drop` (zero steady-state
//!   `cuEventCreate` / `cuEventDestroy` overhead).

/// Which GPU stream lane executes a [`DmaEngine`] operation.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) enum DmaLane {
    /// Dedicated non-blocking copy stream overlapping PCIe/D2D transfers with compute.
    Copy,
    /// Candle's default compute stream on the same device.
    Compute,
}

#[cfg(feature = "cuda")]
mod cuda {
    use std::ffi::c_void;
    use std::sync::{Arc, Mutex, Weak};

    use candle_core::cuda::cudarc::driver::{sys, CudaEvent, CudaStream};
    use candle_core::{Device, Error, Result};

    use super::DmaLane;
    use crate::transport::{bind_stream_ctx, cu_check, handoff, new_event};

    #[derive(Default)]
    struct EventPool {
        events: Mutex<Vec<CudaEvent>>,
        timing: Mutex<Vec<(CudaEvent, CudaEvent)>>,
    }

    impl EventPool {
        fn take_event(&self, stream: &CudaStream) -> Result<CudaEvent> {
            if let Some(ev) = self.events.lock().unwrap().pop() {
                return Ok(ev);
            }
            new_event(stream)
        }

        fn take_timing(&self, stream: &CudaStream) -> Result<(CudaEvent, CudaEvent)> {
            if let Some(pair) = self.timing.lock().unwrap().pop() {
                return Ok(pair);
            }
            let ctx = stream.context();
            let ev = || {
                ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))
                    .map_err(Error::wrap)
            };
            Ok((ev()?, ev()?))
        }
    }

    struct HandleInner {
        event: Option<CudaEvent>,
        timing: Option<(CudaEvent, CudaEvent)>,
        compute: Arc<CudaStream>,
        pool: Weak<EventPool>,
    }

    impl Drop for HandleInner {
        fn drop(&mut self) {
            if let Some(pool) = self.pool.upgrade() {
                if let Some(ev) = self.event.take() {
                    pool.events.lock().unwrap().push(ev);
                }
                if let Some(pair) = self.timing.take() {
                    pool.timing.lock().unwrap().push(pair);
                }
            }
        }
    }

    /// Completion handle returned by [`DmaEngine::mark`] or [`DmaEngine::timed_copy`].
    /// Cheaply `Clone`-able; recycles its CUDA event back into the engine's pool on final drop.
    #[derive(Clone)]
    pub(crate) struct DmaHandle(Arc<HandleInner>);

    impl DmaHandle {
        /// Order the compute stream after this handle (GPU-side wait).
        #[inline]
        pub(crate) fn wait_on_compute(&self) -> Result<()> {
            if let Some(ev) = &self.0.event {
                self.0.compute.wait(ev).map_err(Error::wrap)?;
            }
            Ok(())
        }

        /// Order `dma`'s copy stream after this handle (GPU-side wait; binds copy stream context).
        #[inline]
        pub(crate) fn wait_on_copy(&self, dma: &DmaEngine) -> Result<()> {
            bind_stream_ctx(&dma.stream)?;
            if let Some(ev) = &self.0.event {
                dma.stream.wait(ev).map_err(Error::wrap)?;
            }
            Ok(())
        }

        /// Block the host until this handle completes on the GPU.
        #[inline]
        pub(crate) fn wait_host(&self) -> Result<()> {
            if let Some(ev) = &self.0.event {
                ev.synchronize().map_err(Error::wrap)?;
            }
            Ok(())
        }

        /// Elapsed copy time in microseconds when created via [`DmaEngine::timed_copy`] with
        /// `NAIWA_COPY_TIME`.
        #[inline]
        pub(crate) fn micros(&self) -> Option<f32> {
            let (start, stop) = self.0.timing.as_ref()?;
            start
                .elapsed_ms(stop)
                .map(|ms| ms * 1e3)
                .map_err(|e| eprintln!("COPY_TIME: elapsed failed: {e:?}"))
                .ok()
        }
    }

    /// Non-blocking CUDA DMA engine overlapping PCIe/D2D transfers with compute.
    pub(crate) struct DmaEngine {
        stream: Arc<CudaStream>,
        compute: Arc<CudaStream>,
        to_compute: CudaEvent,
        from_compute: CudaEvent,
        pool: Arc<EventPool>,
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
                pool: Arc::new(EventPool::default()),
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
        fn lane_stream(&self, lane: DmaLane) -> &CudaStream {
            match lane {
                DmaLane::Copy => &self.stream,
                DmaLane::Compute => &self.compute,
            }
        }

        /// Enqueue an async host-to-device copy (`src` -> `dst`) on `lane`.
        ///
        /// # Safety
        /// `src` and `dst` must cover `bytes` and remain valid until `lane` completes.
        #[inline]
        pub(crate) unsafe fn h2d(
            &self,
            lane: DmaLane,
            dst: u64,
            src: *const u8,
            bytes: usize,
        ) -> Result<()> {
            let stream = self.lane_stream(lane);
            bind_stream_ctx(stream)?;
            cu_check(
                sys::cuMemcpyHtoDAsync_v2(dst, src as *const c_void, bytes, stream.cu_stream()),
                "DmaEngine::h2d",
            )
        }

        /// Enqueue an async device-to-host copy (`src` -> `dst`) on `lane`.
        ///
        /// # Safety
        /// `dst` and `src` must cover `bytes` and remain valid/unaliased until `lane` completes.
        #[inline]
        pub(crate) unsafe fn d2h(
            &self,
            lane: DmaLane,
            dst: *mut u8,
            src: u64,
            bytes: usize,
        ) -> Result<()> {
            let stream = self.lane_stream(lane);
            bind_stream_ctx(stream)?;
            cu_check(
                sys::cuMemcpyDtoHAsync_v2(dst as *mut c_void, src, bytes, stream.cu_stream()),
                "DmaEngine::d2h",
            )
        }

        /// Enqueue an async device-to-device copy (`src` -> `dst`) on `lane`.
        ///
        /// # Safety
        /// `dst` and `src` must each cover `bytes` of valid device memory.
        #[inline]
        pub(crate) unsafe fn d2d(
            &self,
            lane: DmaLane,
            dst: u64,
            src: u64,
            bytes: usize,
        ) -> Result<()> {
            let stream = self.lane_stream(lane);
            bind_stream_ctx(stream)?;
            cu_check(
                sys::cuMemcpyDtoDAsync_v2(dst, src, bytes, stream.cu_stream()),
                "DmaEngine::d2d",
            )
        }

        /// Enqueue an async zero-fill of `bytes` at `dst` on `lane`.
        ///
        /// # Safety
        /// `dst` must cover `bytes` of writable device memory.
        #[inline]
        pub(crate) unsafe fn zero(&self, lane: DmaLane, dst: u64, bytes: usize) -> Result<()> {
            let stream = self.lane_stream(lane);
            bind_stream_ctx(stream)?;
            cu_check(
                sys::cuMemsetD8Async(dst, 0, bytes, stream.cu_stream()),
                "DmaEngine::zero",
            )
        }

        /// Record a non-blocking completion marker on `lane` and return a recyclable [`DmaHandle`].
        #[inline]
        pub(crate) fn mark(&self, lane: DmaLane) -> Result<DmaHandle> {
            let stream = self.lane_stream(lane);
            bind_stream_ctx(stream)?;
            let ev = self.pool.take_event(stream)?;
            ev.record(stream).map_err(Error::wrap)?;
            Ok(DmaHandle(Arc::new(HandleInner {
                event: Some(ev),
                timing: None,
                compute: Arc::clone(&self.compute),
                pool: Arc::downgrade(&self.pool),
            })))
        }

        /// Run `f` on `DmaLane::Copy` wrapped with optional `NAIWA_COPY_TIME` timestamps and
        /// return a completion [`DmaHandle`] carrying the elapsed timing.
        pub(crate) fn timed_copy(&self, f: impl FnOnce() -> Result<()>) -> Result<DmaHandle> {
            let timing = if crate::config::diag().copy_time {
                bind_stream_ctx(&self.stream)?;
                let pair = self.pool.take_timing(&self.stream)?;
                pair.0.record(&self.stream).map_err(Error::wrap)?;
                Some(pair)
            } else {
                None
            };
            f()?;
            if let Some((_, stop)) = &timing {
                stop.record(&self.stream).map_err(Error::wrap)?;
            }
            bind_stream_ctx(&self.stream)?;
            let ev = self.pool.take_event(&self.stream)?;
            ev.record(&self.stream).map_err(Error::wrap)?;
            Ok(DmaHandle(Arc::new(HandleInner {
                event: Some(ev),
                timing,
                compute: Arc::clone(&self.compute),
                pool: Arc::downgrade(&self.pool),
            })))
        }

        /// Wait on the host for all work queued on `lane`.
        #[inline]
        pub(crate) fn sync(&self, lane: DmaLane) -> Result<()> {
            self.lane_stream(lane).synchronize().map_err(Error::wrap)
        }

        /// Flush `lane`'s pushbuffer so queued kernels launch while the CPU polls a doorbell.
        #[inline]
        pub(crate) fn kick(&self, lane: DmaLane) -> Result<()> {
            let stream = self.lane_stream(lane);
            bind_stream_ctx(stream)?;
            let _ = unsafe { sys::cuStreamQuery(stream.cu_stream()) };
            Ok(())
        }

        /// GPU-side barrier: queued copy work finishes before subsequent compute work starts.
        #[inline]
        pub(crate) fn copy_before_compute(&self) -> Result<()> {
            bind_stream_ctx(&self.compute)?;
            handoff(&self.stream, &self.compute, &self.to_compute)
        }

        /// GPU-side barrier: queued compute work finishes before subsequent copy work starts.
        #[inline]
        pub(crate) fn compute_before_copy(&self) -> Result<()> {
            bind_stream_ctx(&self.compute)?;
            handoff(&self.compute, &self.stream, &self.from_compute)
        }
    }
}

#[cfg(feature = "cuda")]
pub(crate) use cuda::{DmaEngine, DmaHandle};

#[cfg(not(feature = "cuda"))]
mod stub {
    use std::sync::Arc;

    use candle_core::{Device, Result};

    use super::DmaLane;

    #[derive(Clone)]
    pub(crate) enum DmaHandle {}

    impl DmaHandle {
        pub(crate) fn wait_on_compute(&self) -> Result<()> {
            match *self {}
        }
        pub(crate) fn wait_on_copy(&self, _dma: &DmaEngine) -> Result<()> {
            match *self {}
        }
        pub(crate) fn micros(&self) -> Option<f32> {
            match *self {}
        }
    }

    pub(crate) enum DmaEngine {}

    impl DmaEngine {
        pub(crate) fn for_device(_device: &Device) -> Option<Arc<Self>> {
            None
        }
        /// # Safety
        /// See the CUDA version.
        pub(crate) unsafe fn h2d(
            &self,
            _lane: DmaLane,
            _dst: u64,
            _src: *const u8,
            _bytes: usize,
        ) -> Result<()> {
            match *self {}
        }
        pub(crate) fn mark(&self, _lane: DmaLane) -> Result<DmaHandle> {
            match *self {}
        }
        pub(crate) fn timed_copy(&self, _f: impl FnOnce() -> Result<()>) -> Result<DmaHandle> {
            match *self {}
        }
        pub(crate) fn sync(&self, _lane: DmaLane) -> Result<()> {
            match *self {}
        }
        pub(crate) fn compute_before_copy(&self) -> Result<()> {
            match *self {}
        }
    }
}

#[cfg(not(feature = "cuda"))]
pub(crate) use stub::{DmaEngine, DmaHandle};

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use candle_core::Device;

    use super::{DmaEngine, DmaLane};

    #[test]
    fn dma_handle_marks_wait_and_recycle_pooled_events() {
        let Ok(dev) = Device::new_cuda(0) else {
            return;
        };
        let Ok(Some(dma)) = DmaEngine::new(&dev) else {
            return;
        };

        let h1 = dma.mark(DmaLane::Copy).unwrap();
        let h1_clone = h1.clone();
        h1.wait_host().unwrap();
        h1_clone.wait_on_compute().unwrap();
        drop((h1, h1_clone));

        let h2 = dma.mark(DmaLane::Compute).unwrap();
        h2.wait_on_copy(&dma).unwrap();
        dma.sync(DmaLane::Copy).unwrap();

        let timed = dma.timed_copy(|| Ok(())).unwrap();
        timed.wait_on_compute().unwrap();
        dev.synchronize().unwrap();
    }
}
