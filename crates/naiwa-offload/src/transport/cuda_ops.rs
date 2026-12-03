//! Private CUDA driver helpers shared across `transport::{dma, host_buf, doorbell}`.

use candle_core::cuda::cudarc::driver::{sys, CudaEvent, CudaStream};
use candle_core::{Error, Result};

#[inline]
pub(super) fn cu_check(rc: sys::CUresult, ctx: &str) -> Result<()> {
    if rc == sys::CUresult::CUDA_SUCCESS {
        Ok(())
    } else {
        candle_core::bail!("CUDA driver error in {ctx}: {rc:?}")
    }
}

#[inline]
pub(super) fn bind_stream_ctx(stream: &CudaStream) -> Result<()> {
    stream.context().bind_to_thread().map_err(Error::wrap)
}

#[inline]
pub(super) fn new_event(stream: &CudaStream) -> Result<CudaEvent> {
    stream
        .context()
        .new_event(Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING))
        .map_err(Error::wrap)
}

#[inline]
pub(super) fn handoff(src: &CudaStream, dst: &CudaStream, event: &CudaEvent) -> Result<()> {
    event.record(src).map_err(Error::wrap)?;
    dst.wait(event).map_err(Error::wrap)
}

#[inline]
pub(super) fn kick_stream(stream: &CudaStream) {
    let _ = unsafe { sys::cuStreamQuery(stream.cu_stream()) };
}

#[inline]
pub(super) unsafe fn memcpy_h2d_async(
    dst_dev: sys::CUdeviceptr,
    src_host: *const u8,
    bytes: usize,
    stream: &CudaStream,
    label: &str,
) -> Result<()> {
    cu_check(
        sys::cuMemcpyHtoDAsync_v2(
            dst_dev,
            src_host as *const core::ffi::c_void,
            bytes,
            stream.cu_stream(),
        ),
        label,
    )
}

#[inline]
pub(super) unsafe fn memcpy_d2h_async(
    dst_host: *mut u8,
    src_dev: sys::CUdeviceptr,
    bytes: usize,
    stream: &CudaStream,
    label: &str,
) -> Result<()> {
    cu_check(
        sys::cuMemcpyDtoHAsync_v2(
            dst_host as *mut core::ffi::c_void,
            src_dev,
            bytes,
            stream.cu_stream(),
        ),
        label,
    )
}

#[inline]
pub(super) unsafe fn memcpy_d2d_async(
    dst_dev: sys::CUdeviceptr,
    src_dev: sys::CUdeviceptr,
    bytes: usize,
    stream: &CudaStream,
    label: &str,
) -> Result<()> {
    cu_check(
        sys::cuMemcpyDtoDAsync_v2(dst_dev, src_dev, bytes, stream.cu_stream()),
        label,
    )
}

#[inline]
pub(super) unsafe fn memset_d8_async(
    dst_dev: sys::CUdeviceptr,
    value: u8,
    bytes: usize,
    stream: &CudaStream,
    label: &str,
) -> Result<()> {
    cu_check(
        sys::cuMemsetD8Async(dst_dev, value, bytes, stream.cu_stream()),
        label,
    )
}
