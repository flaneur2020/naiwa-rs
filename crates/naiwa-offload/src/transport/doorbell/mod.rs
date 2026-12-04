//! Unified GPU↔CPU mapped-memory [`Doorbell`] over [`HostBuf`].
//!
//! Single ring layout (`[seq u32][consumed u32][depth * slot_bytes]`), two CUDA kernels
//! (`doorbell_d2h` / `doorbell_h2d`), and one rule: **payload first, system fence, then volatile
//! counter update**. Covers all three zero-sync channels:
//! - [`Doorbell::topk`]:       GPU→CPU depth-1 router `(ids, weights)` read without D2H sync.
//! - [`Doorbell::activation`]: GPU→CPU depth-8 advisory lookahead ring over a shared side stream.
//! - [`Doorbell::result`]:     CPU→GPU depth-8 expert result ring with `consumed` backpressure.

#[cfg(all(test, feature = "cuda"))]
mod tests;

#[cfg(feature = "cuda")]
mod cuda {
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use candle_core::cuda_backend::cudarc::driver::{CudaEvent, CudaStream, DevicePtr, DeviceRepr};
use candle_core::cuda_backend::CudaDType;
use candle_core::{DType, Device, Result, Tensor};

use crate::transport::host_buf::HostBuf;
use crate::transport::{handoff, new_event};

const HEADER_BYTES: usize = 8; // [seq: u32][consumed: u32]
const SEQ_OFF: usize = 0;
const CONSUMED_OFF: usize = 4;
const RING_DEPTH: usize = 8;
const SPIN_BUDGET: u32 = 2_000;
const RESULT_SLOT_WAIT: Duration = Duration::from_millis(2);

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
fn with_cuda_ptr<T: DeviceRepr + CudaDType, R>(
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

/// Shared non-blocking side stream per CUDA device so lookahead activation publishes never queue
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

/// Unified zero-sync GPU↔CPU mapped ring doorbell.
pub(crate) struct Doorbell {
    buf: HostBuf,
    depth: usize,
    slot_bytes: usize,
    next_seq: AtomicU32,
    consumed: AtomicU32,
    side: Option<(Arc<CudaStream>, CudaEvent)>,
}

impl Doorbell {
    fn alloc(
        device: &Device,
        depth: usize,
        slot_bytes: usize,
        with_side: bool,
    ) -> Result<Option<Self>> {
        if depth == 0 || slot_bytes == 0 {
            return Ok(None);
        }
        let Some(bytes) = depth
            .checked_mul(slot_bytes)
            .and_then(|n| n.checked_add(HEADER_BYTES))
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
            depth,
            slot_bytes,
            next_seq: AtomicU32::new(0),
            consumed: AtomicU32::new(0),
            side,
        }))
    }

    /// GPU→CPU depth-1 top-k doorbell holding up to `max_n` `(u32, f32)` pairs.
    pub(crate) fn topk(device: &Device, max_n: usize) -> Result<Option<Self>> {
        let Some(slot_bytes) = max_n.checked_mul(8) else {
            return Ok(None);
        };
        Self::alloc(device, 1, slot_bytes, false)
    }

    /// GPU→CPU depth-8 advisory lookahead activation doorbell holding `max_n` `f32`s per slot.
    pub(crate) fn activation(device: &Device, max_n: usize) -> Result<Option<Arc<Self>>> {
        let Some(slot_bytes) = max_n.checked_mul(4) else {
            return Ok(None);
        };
        Ok(Self::alloc(device, RING_DEPTH, slot_bytes, true)?.map(Arc::new))
    }

    /// CPU→GPU depth-8 expert result doorbell holding `max_n` `f32`s per slot.
    pub(crate) fn result(device: &Device, max_n: usize) -> Result<Option<Arc<Self>>> {
        let Some(slot_bytes) = max_n.checked_mul(4) else {
            return Ok(None);
        };
        Ok(Self::alloc(device, RING_DEPTH, slot_bytes, false)?.map(Arc::new))
    }

    #[inline]
    pub(crate) fn max_n(&self) -> usize {
        self.slot_bytes / 4
    }

    #[inline]
    pub(crate) fn depth(&self) -> usize {
        self.depth
    }

    #[inline]
    fn slot_offset(&self, seq: u32) -> usize {
        HEADER_BYTES + (seq as usize % self.depth) * self.slot_bytes
    }

    #[inline]
    fn slot_host(&self, seq: u32) -> *mut u8 {
        let off = self.slot_offset(seq);
        debug_assert!(off + self.slot_bytes <= self.buf.len());
        // SAFETY: `off` lies inside the live mapped allocation.
        unsafe { self.buf.host_ptr().add(off) }
    }

    #[inline]
    fn slot_dev(&self, seq: u32) -> *mut c_void {
        let off = self.slot_offset(seq);
        debug_assert!(off + self.slot_bytes <= self.buf.len());
        self.buf.dev(off)
    }

    /// Queue a stream-ordered GPU→CPU publish of `n` router `(ids, weights)` and spin-read them.
    pub(crate) fn publish_and_read(
        &self,
        ids: &Tensor,
        weights: &Tensor,
        n: usize,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        let max_n = self.slot_bytes / 8;
        if n > max_n {
            candle_core::bail!("top-k doorbell publish of {n} exceeds slot capacity ({max_n})");
        }
        let last_seq = self.buf.read_volatile::<u32>(SEQ_OFF);
        let stream = ids.device().as_cuda_device()?.cuda_stream();
        let ids32 = ids.to_dtype(DType::U32)?.contiguous()?;
        let w32 = weights.to_dtype(DType::F32)?.contiguous()?;

        let ids_dev = self.slot_dev(0);
        let w_dev = self.buf.dev(HEADER_BYTES + max_n * 4);
        with_cuda_ptr::<u32, _>(&ids32, &stream, "top-k doorbell ids", |ids_ptr| {
            with_cuda_ptr::<f32, _>(&w32, &stream, "top-k doorbell weights", |w_ptr| {
                // SAFETY: device pointers stay valid under `with_cuda_ptr`; mapped destinations fit `n`.
                unsafe {
                    ffi::doorbell_d2h(
                        self.buf.dev(SEQ_OFF),
                        ids_dev,
                        ids_ptr,
                        n as i32,
                        w_dev,
                        w_ptr,
                        n as i32,
                        stream.cu_stream() as i64,
                    );
                }
            })
        })??;

        let _ = self.buf.wait_u32(
            SEQ_OFF,
            last_seq.wrapping_add(1),
            SPIN_BUDGET,
            None,
            Duration::from_micros(50),
        );
        let got_ids = (0..n)
            .map(|i| self.buf.read_volatile::<u32>(HEADER_BYTES + i * 4))
            .collect();
        let w_base = HEADER_BYTES + max_n * 4;
        let got_ws = (0..n)
            .map(|i| self.buf.read_volatile::<f32>(w_base + i * 4))
            .collect();
        Ok((got_ids, got_ws))
    }

    /// Queue an advisory GPU→CPU publish of `n` f32s on the side stream (`Ok(None)` under backpressure).
    pub(crate) fn publish_activation(
        self: &Arc<Self>,
        src: &Tensor,
        n: usize,
    ) -> Result<Option<(Arc<Self>, u32)>> {
        if n > self.max_n() {
            candle_core::bail!(
                "activation doorbell publish of {n} f32 exceeds slot capacity ({})",
                self.max_n()
            );
        }
        let Some((side, ready)) = &self.side else {
            candle_core::bail!("publish_activation requires a side-stream doorbell");
        };
        let next = self.next_seq.load(Ordering::Relaxed);
        let consumed = self.consumed.load(Ordering::Relaxed);
        if next.wrapping_sub(consumed) >= (self.depth as u32).saturating_sub(1) {
            return Ok(None);
        }
        let src = src.to_dtype(DType::F32)?.contiguous()?;
        let main = src.device().as_cuda_device()?.cuda_stream();
        handoff(&main, side, ready)?;

        with_cuda_ptr::<f32, _>(&src, &main, "activation doorbell", |ptr| {
            // SAFETY: `src` is ordered before `ready`; `side` waits on `ready`.
            unsafe {
                ffi::doorbell_d2h(
                    self.buf.dev(SEQ_OFF),
                    self.slot_dev(next),
                    ptr,
                    n as i32,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    0,
                    side.cu_stream() as i64,
                );
            }
        })?;
        self.next_seq.store(next.wrapping_add(1), Ordering::Relaxed);
        Ok(Some((Arc::clone(self), next)))
    }

    /// Wait for advisory job `seq`, returning `None` if superseded or on 250 ms timeout.
    pub(crate) fn read_activation(&self, seq: u32, n: usize) -> Option<Vec<f32>> {
        if n > self.max_n() {
            return None;
        }
        let want = seq.wrapping_add(1);
        if self.next_seq.load(Ordering::Relaxed) > want {
            self.consumed.fetch_max(want, Ordering::Relaxed);
            return None;
        }
        if !self.buf.wait_u32(
            SEQ_OFF,
            want,
            SPIN_BUDGET,
            Some(Duration::from_millis(250)),
            Duration::from_micros(100),
        ) {
            self.consumed.fetch_max(want, Ordering::Relaxed);
            return None;
        }
        let base = self.slot_offset(seq);
        let out = (0..n)
            .map(|i| self.buf.read_volatile::<f32>(base + i * 4))
            .collect();
        self.consumed.fetch_max(want, Ordering::Relaxed);
        Some(out)
    }

    /// Allocate the next 1-based sequence number for a CPU→GPU result job.
    #[inline]
    pub(crate) fn next_seq(&self) -> u32 {
        self.next_seq.fetch_add(1, Ordering::Relaxed).wrapping_add(1)
    }

    /// Host side: write `values` into slot `seq % depth` (waiting briefly for `consumed` if full),
    /// then publish `seq` with a release fence. Returns `false` if dropped under backpressure.
    pub(crate) fn publish_result(&self, values: Option<&[f32]>, seq: u32) -> bool {
        let mut written = true;
        if let Some(v) = values {
            assert!(
                v.len() <= self.max_n(),
                "result doorbell publish of {} f32 exceeds slot capacity ({})",
                v.len(),
                self.max_n()
            );
            let depth = self.depth as u32;
            let ready = seq <= depth
                || self.buf.wait_u32(
                    CONSUMED_OFF,
                    seq - depth,
                    SPIN_BUDGET,
                    Some(RESULT_SLOT_WAIT),
                    Duration::from_micros(50),
                );
            if ready {
                let p = self.slot_host(seq).cast::<f32>();
                // SAFETY: slot covers `max_n` f32s; length checked above.
                unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), p, v.len()) };
            } else {
                written = false;
            }
        }
        self.buf.write_release_u32(SEQ_OFF, seq);
        written
    }

    /// Stream side: queue a wait+copy kernel into `dst` that publishes `consumed = seq` when done.
    pub(crate) fn wait_copy(&self, seq: u32, len: usize, dst: &Tensor) -> Result<()> {
        if len > self.max_n() {
            candle_core::bail!(
                "result doorbell copy of {len} f32 exceeds slot capacity ({})",
                self.max_n()
            );
        }
        let stream = dst.device().as_cuda_device()?.cuda_stream();
        with_cuda_ptr::<f32, _>(dst, &stream, "result doorbell dst", |ptr| {
            // SAFETY: destination is a live CUDA tensor of at least `len` f32s.
            unsafe {
                ffi::doorbell_h2d(
                    self.buf.dev(SEQ_OFF),
                    seq,
                    self.slot_dev(seq),
                    self.buf.dev(CONSUMED_OFF),
                    ptr as *mut c_void,
                    len as i32,
                    stream.cu_stream() as i64,
                );
            }
        })
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn consumed(&self) -> u32 {
        self.buf.read_volatile::<u32>(CONSUMED_OFF)
    }
}
}

#[cfg(feature = "cuda")]
pub(crate) use cuda::Doorbell;

#[cfg(not(feature = "cuda"))]
mod stub {
    use std::sync::Arc;

    use candle_core::{Device, Result, Tensor};

    pub(crate) enum Doorbell {}

    impl Doorbell {
        pub(crate) fn topk(_device: &Device, _max_n: usize) -> Result<Option<Self>> {
            Ok(None)
        }
        pub(crate) fn activation(_device: &Device, _max_n: usize) -> Result<Option<Arc<Self>>> {
            Ok(None)
        }
        pub(crate) fn max_n(&self) -> usize {
            match *self {}
        }
        pub(crate) fn publish_and_read(
            &self,
            _ids: &Tensor,
            _weights: &Tensor,
            _n: usize,
        ) -> Result<(Vec<u32>, Vec<f32>)> {
            match *self {}
        }
        pub(crate) fn publish_activation(
            self: &Arc<Self>,
            _src: &Tensor,
            _n: usize,
        ) -> Result<Option<(Arc<Self>, u32)>> {
            match **self {}
        }
        pub(crate) fn read_activation(&self, _seq: u32, _n: usize) -> Option<Vec<f32>> {
            match *self {}
        }
    }
}

#[cfg(not(feature = "cuda"))]
pub(crate) use stub::Doorbell;
