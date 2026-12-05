//! Layer 1 (`transport`): minimal hardware async I/O facade.
//!
//! All submodules are private; callers interact exclusively through:
//! - [`DmaEngine`] (+ [`DmaLane`], [`DmaHandle`]): async DMA transfers on `Copy` / `Compute`
//!   lanes, stream handoffs, and pooled `mark()` completion handles.
//! - [`HostBuf`]: page-locked / device-mapped host buffer with volatile polling.
//! - [`TopkDoorbell`], [`ActivationDoorbell`], [`CpuResultDoorbell`], [`KvMissDoorbell`]:
//!   zero-sync GPU↔CPU mapped ring doorbells sharing a private `DoorbellInner`.

mod dma_engine;
mod doorbell;
#[cfg(feature = "cuda")]
mod host_buf;

pub(crate) use dma_engine::{DmaEngine, DmaHandle, DmaLane};
pub(crate) use doorbell::{ActivationDoorbell, HostAct, TopkDoorbell, TopkPublish};
#[cfg(feature = "cuda")]
pub(crate) use doorbell::{CpuResultDoorbell, KvMissDoorbell};
#[cfg(feature = "cuda")]
pub(crate) use host_buf::HostBuf;

/// Backwards-compatible re-export of [`crate::task::spin_pool`].
pub use crate::task::spin_pool;

#[cfg(feature = "cuda")]
#[inline]
pub(self) fn cu_check(
    rc: candle_core::cuda::cudarc::driver::sys::CUresult,
    ctx: &str,
) -> candle_core::Result<()> {
    if rc == candle_core::cuda::cudarc::driver::sys::CUresult::CUDA_SUCCESS {
        Ok(())
    } else {
        candle_core::bail!("CUDA driver error in {ctx}: {rc:?}")
    }
}

#[cfg(feature = "cuda")]
#[inline]
pub(self) fn bind_stream_ctx(
    stream: &candle_core::cuda::cudarc::driver::CudaStream,
) -> candle_core::Result<()> {
    stream
        .context()
        .bind_to_thread()
        .map_err(candle_core::Error::wrap)
}

#[cfg(feature = "cuda")]
#[inline]
pub(self) fn new_event(
    stream: &candle_core::cuda::cudarc::driver::CudaStream,
) -> candle_core::Result<candle_core::cuda::cudarc::driver::CudaEvent> {
    stream
        .context()
        .new_event(Some(
            candle_core::cuda::cudarc::driver::sys::CUevent_flags::CU_EVENT_DISABLE_TIMING,
        ))
        .map_err(candle_core::Error::wrap)
}

#[cfg(feature = "cuda")]
#[inline]
pub(self) fn handoff(
    src: &candle_core::cuda::cudarc::driver::CudaStream,
    dst: &candle_core::cuda::cudarc::driver::CudaStream,
    event: &candle_core::cuda::cudarc::driver::CudaEvent,
) -> candle_core::Result<()> {
    event.record(src).map_err(candle_core::Error::wrap)?;
    dst.wait(event).map_err(candle_core::Error::wrap)
}
