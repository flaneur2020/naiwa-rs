//! Shared Layer 3 CUDA stream-coordination and async DMA helpers used by both
//! [`super::moe`] and [`super::attn`] offload pipelines.

use std::sync::Arc;

use candle_core::cuda::cudarc::driver::{sys, CudaEvent, CudaStream};
use candle_core::{Device, Error, Result};

use crate::transport::cu_check;

/// Return `device`'s default compute stream with its CUDA context bound to the current thread.
#[inline]
pub(crate) fn bind_compute_stream(device: &Device) -> Result<Arc<CudaStream>> {
    let stream = device.as_cuda_device()?.cuda_stream();
    stream.context().bind_to_thread().map_err(Error::wrap)?;
    Ok(stream)
}

/// Ensure `stream`'s CUDA context is bound to the current thread.
#[inline]
pub(crate) fn bind_stream_ctx(stream: &CudaStream) -> Result<()> {
    stream.context().bind_to_thread().map_err(Error::wrap)
}

/// Allocate a non-timing `CudaEvent` on `stream`'s context for cross-stream GPU-side ordering.
#[inline]
pub(crate) fn new_event(stream: &CudaStream) -> Result<CudaEvent> {
    stream
        .context()
        .new_event(Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING))
        .map_err(Error::wrap)
}

/// Record `event` on `src` and enqueue a non-blocking GPU-side wait for it on `dst`.
#[inline]
pub(crate) fn handoff(src: &CudaStream, dst: &CudaStream, event: &CudaEvent) -> Result<()> {
    event.record(src).map_err(Error::wrap)?;
    dst.wait(event).map_err(Error::wrap)
}

/// Flush the CUDA driver pushbuffer for `stream` so queued kernels launch immediately while
/// the CPU spins on a mapped doorbell.
#[inline]
pub(crate) fn kick_stream(stream: &CudaStream) {
    let _ = unsafe { sys::cuStreamQuery(stream.cu_stream()) };
}

/// Enqueue an asynchronous host-to-device copy on `stream`.
///
/// # Safety
/// `src_host` must remain valid until `stream` completes the copy, and `dst_dev` must point to
/// at least `bytes` of writable device memory.
#[inline]
pub(crate) unsafe fn memcpy_h2d_async(
    dst_dev: sys::CUdeviceptr,
    src_host: *const u8,
    bytes: usize,
    stream: &CudaStream,
    label: &str,
) -> Result<()> {
    let rc = sys::cuMemcpyHtoDAsync_v2(
        dst_dev,
        src_host as *const core::ffi::c_void,
        bytes,
        stream.cu_stream(),
    );
    cu_check(rc, label)
}

/// Enqueue an asynchronous device-to-host copy on `stream`.
///
/// # Safety
/// `dst_host` must remain valid and unaliased until `stream` completes the copy, and `src_dev`
/// must point to at least `bytes` of readable device memory.
#[inline]
pub(crate) unsafe fn memcpy_d2h_async(
    dst_host: *mut u8,
    src_dev: sys::CUdeviceptr,
    bytes: usize,
    stream: &CudaStream,
    label: &str,
) -> Result<()> {
    let rc = sys::cuMemcpyDtoHAsync_v2(
        dst_host as *mut core::ffi::c_void,
        src_dev,
        bytes,
        stream.cu_stream(),
    );
    cu_check(rc, label)
}

/// Enqueue an asynchronous device-to-device copy on `stream`.
///
/// # Safety
/// `src_dev` and `dst_dev` must each cover at least `bytes` of valid device memory.
#[inline]
pub(crate) unsafe fn memcpy_d2d_async(
    dst_dev: sys::CUdeviceptr,
    src_dev: sys::CUdeviceptr,
    bytes: usize,
    stream: &CudaStream,
    label: &str,
) -> Result<()> {
    let rc = sys::cuMemcpyDtoDAsync_v2(dst_dev, src_dev, bytes, stream.cu_stream());
    cu_check(rc, label)
}

/// Enqueue an asynchronous bytewise device memset on `stream`.
///
/// # Safety
/// `dst_dev` must point to at least `bytes` of writable device memory.
#[inline]
pub(crate) unsafe fn memset_d8_async(
    dst_dev: sys::CUdeviceptr,
    value: u8,
    bytes: usize,
    stream: &CudaStream,
    label: &str,
) -> Result<()> {
    let rc = sys::cuMemsetD8Async(dst_dev, value, bytes, stream.cu_stream());
    cu_check(rc, label)
}
