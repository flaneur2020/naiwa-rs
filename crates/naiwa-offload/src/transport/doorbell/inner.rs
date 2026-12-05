//! Shared mapped-memory ring buffer and CUDA kernel FFI backing all concrete doorbells.

use std::ffi::c_void;
use std::sync::atomic::AtomicU32;
use std::sync::{Arc, Mutex};

use candle_core::cuda_backend::cudarc::driver::{CudaEvent, CudaStream, DevicePtr, DeviceRepr};
use candle_core::cuda_backend::CudaDType;
use candle_core::{Device, Result, Tensor};

use crate::transport::host_buf::HostBuf;
use crate::transport::new_event;

pub(super) const HEADER_BYTES: usize = 8; // [seq: u32][consumed: u32]
pub(super) const SEQ_OFF: usize = 0;
pub(super) const CONSUMED_OFF: usize = 4;
pub(super) const RING_DEPTH: usize = 8;
pub(super) const SPIN_BUDGET: u32 = 200_000;

mod ffi {
    use std::ffi::c_void;

    extern "C" {
        pub(super) fn doorbell_d2h(
            d_seq: *mut c_void,
            dst0: *mut c_void,
            src0: *const c_void,
            n0: i32,
            dst1: *mut c_void,
            src1: *const c_void,
            n1: i32,
            dst2: *mut c_void,
            src2: *const c_void,
            n2: i32,
            stream: i64,
        );
        pub(super) fn doorbell_h2d(
            d_seq: *mut c_void,
            target: u32,
            d_payload: *mut c_void,
            d_consumed: *mut c_void,
            dst: *mut c_void,
            n: i32,
            stream: i64,
        );
    }
}

/// Extract a CUDA tensor's device pointer while keeping cudarc's `SyncOnDrop` guard alive for `f`.
pub(super) fn with_cuda_ptr<T: DeviceRepr + CudaDType, R>(
    tensor: &Tensor,
    stream: &CudaStream,
    label: &str,
    f: impl FnOnce(*const c_void) -> R,
) -> Result<R> {
    let (storage, layout) = tensor.storage_and_layout();
    let candle_core::Storage::Cuda(s) = &*storage else {
        candle_core::bail!("{label}: tensor is not on CUDA");
    };
    let slice = s.as_cuda_slice::<T>()?;
    let view = slice.slice(layout.start_offset()..);
    let (ptr, _guard) = view.device_ptr(stream);
    Ok(f(ptr as *const c_void))
}

/// Shared non-blocking side stream per CUDA device so advisory GPU→CPU publishes never queue
/// behind the main stream's `doorbell_h2d` result-wait kernels or `DmaEngine`'s weight uploads.
fn shared_side_stream(main: &CudaStream) -> Option<Arc<CudaStream>> {
    static STREAMS: Mutex<Vec<(usize, Arc<CudaStream>)>> = Mutex::new(Vec::new());
    let ordinal = main.context().ordinal();
    let mut guard = STREAMS.lock().unwrap();
    if let Some((_, s)) = guard.iter().find(|(ord, _)| *ord == ordinal) {
        return Some(Arc::clone(s));
    }
    let s = main.context().new_stream().ok()?;
    guard.push((ordinal, Arc::clone(&s)));
    Some(s)
}

/// Non-generic mapped ring buffer shared by all concrete doorbell types.
pub(super) struct DoorbellInner {
    buf: HostBuf,
    header_bytes: usize,
    depth: usize,
    slot_bytes: usize,
    max_n: usize,
    next_seq: AtomicU32,
    consumed: AtomicU32,
    side: Option<(Arc<CudaStream>, CudaEvent)>,
}

impl DoorbellInner {
    /// Allocate a device-mapped doorbell ring, returning `Ok(None)` off CUDA or if mapped host
    /// memory / side-stream allocation is unavailable.
    pub(super) fn alloc_opt(
        device: &Device,
        header_bytes: usize,
        depth: usize,
        elem_bytes: usize,
        max_n: usize,
        with_side: bool,
    ) -> Result<Option<Self>> {
        if depth == 0 || elem_bytes == 0 || max_n == 0 {
            return Ok(None);
        }
        let Some(slot_bytes) = max_n.checked_mul(elem_bytes) else {
            return Ok(None);
        };
        let Some(bytes) = depth
            .checked_mul(slot_bytes)
            .and_then(|n| n.checked_add(header_bytes))
        else {
            return Ok(None);
        };
        let Some(buf) = HostBuf::alloc_mapped_opt(device, bytes)? else {
            return Ok(None);
        };
        let side = if with_side {
            let main = device.as_cuda_device()?.cuda_stream();
            let (Some(s), Ok(ev)) = (shared_side_stream(&main), new_event(&main)) else {
                return Ok(None);
            };
            Some((s, ev))
        } else {
            None
        };
        Ok(Some(Self {
            buf,
            header_bytes,
            depth,
            slot_bytes,
            max_n,
            next_seq: AtomicU32::new(0),
            consumed: AtomicU32::new(0),
            side,
        }))
    }

    /// Allocate a required mapped doorbell ring on the current CUDA context.
    pub(super) fn alloc_mapped(
        header_bytes: usize,
        depth: usize,
        elem_bytes: usize,
        max_n: usize,
        label: &str,
    ) -> Result<Self> {
        let slot_bytes = max_n
            .checked_mul(elem_bytes)
            .ok_or_else(|| candle_core::Error::Msg(format!("{label}: slot size overflow")))?;
        let bytes = depth
            .checked_mul(slot_bytes)
            .and_then(|n| n.checked_add(header_bytes))
            .ok_or_else(|| candle_core::Error::Msg(format!("{label}: buffer size overflow")))?;
        let buf = HostBuf::alloc_mapped(bytes, label)?;
        Ok(Self {
            buf,
            header_bytes,
            depth,
            slot_bytes,
            max_n,
            next_seq: AtomicU32::new(0),
            consumed: AtomicU32::new(0),
            side: None,
        })
    }

    #[inline]
    pub(super) fn capacity(&self) -> usize {
        self.max_n
    }

    #[inline]
    pub(super) fn depth(&self) -> usize {
        self.depth
    }

    #[inline]
    pub(super) fn header_bytes(&self) -> usize {
        self.header_bytes
    }

    #[inline]
    pub(super) fn buf(&self) -> &HostBuf {
        &self.buf
    }

    #[inline]
    pub(super) fn next_seq(&self) -> &AtomicU32 {
        &self.next_seq
    }

    #[inline]
    pub(super) fn consumed(&self) -> &AtomicU32 {
        &self.consumed
    }

    #[inline]
    pub(super) fn side(&self) -> Option<&(Arc<CudaStream>, CudaEvent)> {
        self.side.as_ref()
    }

    #[inline]
    pub(super) fn slot_offset(&self, seq: u32) -> usize {
        self.header_bytes + (seq as usize % self.depth) * self.slot_bytes
    }

    #[inline]
    pub(super) fn slot_host(&self, seq: u32) -> *mut u8 {
        let off = self.slot_offset(seq);
        debug_assert!(off + self.slot_bytes <= self.buf.len());
        // SAFETY: `off` lies inside the live mapped allocation.
        unsafe { self.buf.host_ptr().add(off) }
    }

    #[inline]
    pub(super) fn slot_dev(&self, seq: u32) -> *mut c_void {
        let off = self.slot_offset(seq);
        debug_assert!(off + self.slot_bytes <= self.buf.len());
        self.buf.dev(off)
    }

    /// Launch `doorbell_d2h` on `stream` to copy 1..3 contiguous 32-bit word spans and bump `seq`.
    ///
    /// # Safety
    /// Device pointers must remain valid until `stream` completes; mapped destinations must fit
    /// `n0`, `n1`, and `n2` 32-bit words respectively.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn launch_d2h3(
        &self,
        dst0: *mut c_void,
        src0: *const c_void,
        n0: usize,
        dst1: *mut c_void,
        src1: *const c_void,
        n1: usize,
        dst2: *mut c_void,
        src2: *const c_void,
        n2: usize,
        stream: &CudaStream,
    ) {
        ffi::doorbell_d2h(
            self.buf.dev(SEQ_OFF),
            dst0,
            src0,
            n0 as i32,
            dst1,
            src1,
            n1 as i32,
            dst2,
            src2,
            n2 as i32,
            stream.cu_stream() as i64,
        );
    }

    /// Launch `doorbell_d2h` on `stream` to copy 1 or 2 contiguous 32-bit word spans and bump `seq`.
    ///
    /// # Safety
    /// Device pointers must remain valid until `stream` completes; mapped destinations must fit
    /// `n0` and `n1` 32-bit words respectively.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn launch_d2h(
        &self,
        dst0: *mut c_void,
        src0: *const c_void,
        n0: usize,
        dst1: *mut c_void,
        src1: *const c_void,
        n1: usize,
        stream: &CudaStream,
    ) {
        self.launch_d2h3(
            dst0,
            src0,
            n0,
            dst1,
            src1,
            n1,
            std::ptr::null_mut(),
            std::ptr::null(),
            0,
            stream,
        );
    }

    /// Launch `doorbell_h2d` on `stream` to spin until `seq >= target`, copy `n` 32-bit words
    /// into `dst`, and publish `consumed = target`.
    ///
    /// # Safety
    /// `dst` must point to a live CUDA allocation of at least `n` 32-bit words.
    pub(super) unsafe fn launch_h2d(
        &self,
        target: u32,
        slot_dev: *mut c_void,
        dst: *mut c_void,
        n: usize,
        stream: &CudaStream,
    ) {
        ffi::doorbell_h2d(
            self.buf.dev(SEQ_OFF),
            target,
            slot_dev,
            self.buf.dev(CONSUMED_OFF),
            dst,
            n as i32,
            stream.cu_stream() as i64,
        );
    }
}
