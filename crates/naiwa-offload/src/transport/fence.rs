//! Unified GPU stream synchronization barrier ([`Fence`]) between compute stream, DMA stream,
//! and host.

#[cfg(feature = "cuda")]
mod cuda {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Mutex;

    use candle_core::cuda::cudarc::driver::{sys, CudaEvent};
    use candle_core::{Device, Error, Result};

    use crate::transport::dma_engine::DmaEngine;
    use crate::transport::{bind_stream_ctx, new_event};

    /// Unified GPU stream synchronization barrier between compute stream, copy stream, and host.
    ///
    /// `event == None` off CUDA or for [`Fence::noop`] (zero mutex or driver overhead).
    pub(crate) struct Fence {
        event: Option<Mutex<CudaEvent>>,
        armed: AtomicBool,
        timing: Option<(CudaEvent, CudaEvent)>,
    }

    impl Fence {
        pub(crate) fn new(device: &Device) -> Result<Self> {
            let event = match device {
                Device::Cuda(dev) => Some(Mutex::new(new_event(&dev.cuda_stream())?)),
                _ => None,
            };
            Ok(Self {
                event,
                armed: AtomicBool::new(false),
                timing: None,
            })
        }

        pub(crate) fn noop() -> Self {
            Self {
                event: None,
                armed: AtomicBool::new(false),
                timing: None,
            }
        }

        /// Completion fence with optional `NAIWA_COPY_TIME` elapsed timing pair.
        pub(crate) fn timed(dma: &DmaEngine) -> Result<Self> {
            let event = Some(Mutex::new(new_event(dma.stream())?));
            let timing = if crate::config::diag().copy_time {
                let ctx = dma.stream().context();
                let ev = || {
                    ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))
                        .map_err(Error::wrap)
                };
                Some((ev()?, ev()?))
            } else {
                None
            };
            Ok(Self {
                event,
                armed: AtomicBool::new(false),
                timing,
            })
        }

        /// Record the start timestamp on `dma`'s copy stream (no-op unless `NAIWA_COPY_TIME`).
        pub(crate) fn start_timing(&self, dma: &DmaEngine) -> Result<()> {
            if let Some((start, _)) = &self.timing {
                bind_stream_ctx(dma.stream())?;
                start.record(dma.stream()).map_err(Error::wrap)?;
            }
            Ok(())
        }

        /// Record the stop timestamp on `dma`'s copy stream (no-op unless `NAIWA_COPY_TIME`).
        pub(crate) fn stop_timing(&self, dma: &DmaEngine) -> Result<()> {
            if let Some((_, stop)) = &self.timing {
                stop.record(dma.stream()).map_err(Error::wrap)?;
            }
            Ok(())
        }

        /// Record this fence on `device`'s compute stream (e.g. after launching slot readers).
        pub(crate) fn record_compute(&self, device: &Device) -> Result<()> {
            if let (Some(event), Device::Cuda(dev)) = (&self.event, device) {
                event
                    .lock()
                    .unwrap()
                    .record(&dev.cuda_stream())
                    .map_err(Error::wrap)?;
            }
            Ok(())
        }

        /// Record this fence on `dma`'s copy stream and arm it for cross-thread consumers.
        pub(crate) fn record_copy(&self, dma: &DmaEngine) -> Result<()> {
            if let Some(event) = &self.event {
                bind_stream_ctx(dma.stream())?;
                event
                    .lock()
                    .unwrap()
                    .record(dma.stream())
                    .map_err(Error::wrap)?;
                self.armed.store(true, Ordering::Release);
            }
            Ok(())
        }

        /// Order `dma`'s copy stream after this fence (GPU-side wait; binds copy stream context).
        pub(crate) fn wait_copy(&self, dma: &DmaEngine) -> Result<()> {
            bind_stream_ctx(dma.stream())?;
            if let Some(event) = &self.event {
                dma.stream()
                    .wait(&event.lock().unwrap())
                    .map_err(Error::wrap)?;
            }
            Ok(())
        }

        /// Order `device`'s compute stream after this fence (GPU-side wait).
        pub(crate) fn wait_compute(&self, device: &Device) -> Result<()> {
            if let (Some(event), Device::Cuda(dev)) = (&self.event, device) {
                dev.cuda_stream()
                    .wait(&event.lock().unwrap())
                    .map_err(Error::wrap)?;
            }
            Ok(())
        }

        /// Order `device`'s compute stream after this fence if it has been recorded by a producer.
        /// Returns `true` if a wait was enqueued, `false` if never armed.
        pub(crate) fn wait_compute_if_armed(&self, device: &Device) -> Result<bool> {
            if !self.armed.load(Ordering::Acquire) {
                return Ok(false);
            }
            self.wait_compute(device)?;
            Ok(true)
        }

        /// Wait on the host until this fence completes on the GPU.
        pub(crate) fn sync_host(&self) -> Result<()> {
            if let Some(event) = &self.event {
                event.lock().unwrap().synchronize().map_err(Error::wrap)?;
            }
            Ok(())
        }

        /// Elapsed copy time in microseconds when created via [`Fence::timed`] with `NAIWA_COPY_TIME`.
        pub(crate) fn micros(&self) -> Option<f32> {
            let (start, stop) = self.timing.as_ref()?;
            start
                .elapsed_ms(stop)
                .map(|ms| ms * 1e3)
                .map_err(|e| eprintln!("COPY_TIME: elapsed failed: {e:?}"))
                .ok()
        }
    }
}

#[cfg(feature = "cuda")]
pub(crate) use cuda::Fence;

#[cfg(not(feature = "cuda"))]
mod stub {
    use candle_core::{Device, Result};

    use crate::transport::dma_engine::DmaEngine;

    pub(crate) struct Fence;

    impl Fence {
        pub(crate) fn new(_device: &Device) -> Result<Self> {
            Ok(Self)
        }
        pub(crate) fn noop() -> Self {
            Self
        }
        pub(crate) fn timed(dma: &DmaEngine) -> Result<Self> {
            match *dma {}
        }
        pub(crate) fn start_timing(&self, dma: &DmaEngine) -> Result<()> {
            match *dma {}
        }
        pub(crate) fn stop_timing(&self, dma: &DmaEngine) -> Result<()> {
            match *dma {}
        }
        pub(crate) fn record_compute(&self, _device: &Device) -> Result<()> {
            Ok(())
        }
        pub(crate) fn record_copy(&self, dma: &DmaEngine) -> Result<()> {
            match *dma {}
        }
        pub(crate) fn wait_copy(&self, dma: &DmaEngine) -> Result<()> {
            match *dma {}
        }
        pub(crate) fn wait_compute(&self, _device: &Device) -> Result<()> {
            Ok(())
        }
        pub(crate) fn wait_compute_if_armed(&self, _device: &Device) -> Result<bool> {
            Ok(false)
        }
        pub(crate) fn micros(&self) -> Option<f32> {
            None
        }
    }
}

#[cfg(not(feature = "cuda"))]
pub(crate) use stub::Fence;

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use candle_core::Device;

    use crate::transport::dma_engine::DmaEngine;

    use super::Fence;

    #[test]
    fn fence_arms_on_record_copy_and_waits_on_compute() {
        let Ok(dev) = Device::new_cuda(0) else {
            return;
        };
        let Ok(Some(dma)) = DmaEngine::new(&dev) else {
            return;
        };
        let fence = Fence::new(&dev).unwrap();
        assert!(
            !fence.wait_compute_if_armed(&dev).unwrap(),
            "unarmed fence does no CUDA work"
        );

        fence.record_copy(&dma).unwrap();
        fence.sync_host().unwrap();
        assert!(fence.wait_compute_if_armed(&dev).unwrap());

        fence.record_copy(&dma).unwrap();
        dev.synchronize().unwrap();
        assert!(fence.wait_compute_if_armed(&dev).unwrap());
    }
}
