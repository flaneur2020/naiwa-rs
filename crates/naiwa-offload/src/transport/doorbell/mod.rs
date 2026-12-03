//! Minimal mapped-memory doorbell primitives: GPU↔CPU zero-sync handoff over [`MappedHostBuf`].
//!
//! All three doorbells share one layout ([`MappedRing`]: `[seq u32][consumed u32][depth * slot]`),
//! one CUDA tensor pointer helper ([`with_cuda_ptr`]), two CUDA kernels (`doorbell_d2h` /
//! `doorbell_h2d`), and one rule: **payload first, system fence, then volatile counter update**.
//! Every doorbell owns its own sequence counter:
//! - [`TopkDoorbell`]       (GPU→CPU, depth 1): router top-k `(ids, weights)` read without D2H sync.
//! - [`ActivationDoorbell`] (GPU→CPU, depth 8): advisory lookahead activations over a shared side stream.
//! - [`ResultDoorbell`]     (CPU→GPU, depth 8): CPU expert results with device `consumed` backpressure.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use candle_core::cuda_backend::cudarc::driver::{CudaEvent, CudaStream, DevicePtr, DeviceRepr};
use candle_core::cuda_backend::CudaDType;
use candle_core::{DType, Device, Result, Tensor};

use crate::transport::cuda_ops;
use crate::transport::mapped::{load_f32, load_u32, store_release_u32, wait_host_ge, MappedHostBuf};

#[cfg(all(test, feature = "cuda"))]
mod tests;

const HEADER_BYTES: usize = 8; // [seq: u32][consumed: u32]
const SEQ_OFF: usize = 0;
const CONSUMED_OFF: usize = 4;
const RING_DEPTH: usize = 8;

/// Longest host wait for the GPU to consume a ring lap before dropping a result payload.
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

/// Shared non-blocking side stream per CUDA device for lookahead activation publishes so they
/// never queue behind the main stream's `doorbell_h2d` result-wait kernels.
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

/// Unified mapped ring backing every doorbell: `[seq u32][consumed u32][depth * slot_bytes]`.
struct MappedRing {
    buf: MappedHostBuf,
    depth: usize,
    slot_bytes: usize,
}

impl MappedRing {
    fn acquire(device: &Device, depth: usize, slot_bytes: usize) -> Result<Option<Self>> {
        if depth == 0 || slot_bytes == 0 {
            return Ok(None);
        }
        let Some(bytes) = depth
            .checked_mul(slot_bytes)
            .and_then(|n| n.checked_add(HEADER_BYTES))
        else {
            return Ok(None);
        };
        Ok(MappedHostBuf::alloc_zeroed(device, bytes)?.map(|buf| Self {
            buf,
            depth,
            slot_bytes,
        }))
    }

    #[inline]
    fn seq_host(&self) -> *mut u32 {
        self.buf.host_u32(SEQ_OFF)
    }

    #[inline]
    fn seq_dev(&self) -> *mut c_void {
        self.buf.dev(SEQ_OFF)
    }

    #[inline]
    fn consumed_host(&self) -> *mut u32 {
        self.buf.host_u32(CONSUMED_OFF)
    }

    #[inline]
    fn consumed_dev(&self) -> *mut c_void {
        self.buf.dev(CONSUMED_OFF)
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
}

/// GPU→CPU top-k doorbell (depth 1): `[seq][pad][ids: max_n u32][weights: max_n f32]`.
pub struct TopkDoorbell {
    ring: MappedRing,
    max_n: usize,
}

impl TopkDoorbell {
    pub fn acquire(device: &Device, max_n: usize) -> Result<Option<Self>> {
        let Some(slot_bytes) = max_n.checked_mul(8) else {
            return Ok(None);
        };
        Ok(MappedRing::acquire(device, 1, slot_bytes)?.map(|ring| Self { ring, max_n }))
    }

    /// Queue a stream-ordered publish of `n` router `(ids, weights)` and spin-read the result.
    pub fn publish_and_read(
        &self,
        ids: &Tensor,
        weights: &Tensor,
        n: usize,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        if n > self.max_n {
            candle_core::bail!(
                "top-k doorbell publish of {n} exceeds slot capacity ({})",
                self.max_n
            );
        }
        let last_seq = load_u32(self.ring.seq_host());
        let stream = ids.device().as_cuda_device()?.cuda_stream();
        let ids32 = ids.to_dtype(DType::U32)?.contiguous()?;
        let w32 = weights.to_dtype(DType::F32)?.contiguous()?;

        let ids_dev = self.ring.slot_dev(0);
        let w_dev = self.ring.buf.dev(HEADER_BYTES + self.max_n * 4);
        with_cuda_ptr::<u32, _>(&ids32, &stream, "top-k doorbell ids", |ids_ptr| {
            with_cuda_ptr::<f32, _>(&w32, &stream, "top-k doorbell weights", |w_ptr| {
                // SAFETY: device pointers stay valid under `with_cuda_ptr`; mapped destinations fit `n`.
                unsafe {
                    ffi::doorbell_d2h(
                        self.ring.seq_dev(),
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

        let _ = wait_host_ge(
            self.ring.seq_host(),
            last_seq.wrapping_add(1),
            None,
            Duration::from_micros(50),
        );
        let base = self.ring.slot_host(0);
        let ids_host = base.cast::<u32>();
        let w_host = unsafe { base.add(self.max_n * 4).cast::<f32>() };
        let got_ids = (0..n).map(|i| load_u32(unsafe { ids_host.add(i) })).collect();
        let got_ws = (0..n).map(|i| load_f32(unsafe { w_host.add(i) })).collect();
        Ok((got_ids, got_ws))
    }
}

/// Advisory GPU→CPU lookahead activation doorbell (depth 8) over a shared device side stream.
///
/// Predictions are skipped under backpressure or dropped when superseded by a newer publish.
pub struct ActivationDoorbell {
    ring: MappedRing,
    max_n: usize,
    side: Arc<CudaStream>,
    ready: CudaEvent,
    /// Next publish job id (touched only by the token thread).
    next_seq: AtomicU32,
    /// Highest device counter (`job_id + 1`) already consumed or skipped by the lookahead worker.
    consumed: AtomicU32,
}

impl ActivationDoorbell {
    /// Allocate a lookahead activation doorbell covering at least `max_rows.max(16)` rows.
    pub fn for_lookahead(
        device: &Device,
        max_rows: usize,
        hidden: usize,
    ) -> Result<Option<Arc<Self>>> {
        Self::acquire(device, max_rows.max(16) * hidden)
    }

    pub fn acquire(device: &Device, max_n: usize) -> Result<Option<Arc<Self>>> {
        let Some(slot_bytes) = max_n.checked_mul(4) else {
            return Ok(None);
        };
        let Some(ring) = MappedRing::acquire(device, RING_DEPTH, slot_bytes)? else {
            return Ok(None);
        };
        let main = device.as_cuda_device()?.cuda_stream();
        let Some(side) = shared_side_stream(&main) else {
            return Ok(None);
        };
        let Ok(ready) = cuda_ops::new_event(&main) else {
            return Ok(None);
        };
        Ok(Some(Arc::new(Self {
            ring,
            max_n,
            side,
            ready,
            next_seq: AtomicU32::new(0),
            consumed: AtomicU32::new(0),
        })))
    }

    #[inline]
    pub fn max_n(&self) -> usize {
        self.max_n
    }

    /// Queue a publish of `n` f32s on the side stream after `src`'s producers.
    /// Returns `Ok(None)` under backpressure.
    pub fn publish(
        self: &Arc<Self>,
        src: &Tensor,
        n: usize,
    ) -> Result<Option<(Arc<Self>, u32)>> {
        if n > self.max_n {
            candle_core::bail!(
                "activation doorbell publish of {n} f32 exceeds slot capacity ({})",
                self.max_n
            );
        }
        let next = self.next_seq.load(Ordering::Relaxed);
        let consumed = self.consumed.load(Ordering::Relaxed);
        if next.wrapping_sub(consumed) >= (RING_DEPTH as u32).saturating_sub(1) {
            return Ok(None);
        }
        let src = src.to_dtype(DType::F32)?.contiguous()?;
        let main = src.device().as_cuda_device()?.cuda_stream();
        cuda_ops::handoff(&main, &self.side, &self.ready)?;

        with_cuda_ptr::<f32, _>(&src, &main, "activation doorbell", |ptr| {
            // SAFETY: `src` is ordered before `self.ready`; `side` waits on `self.ready`.
            unsafe {
                ffi::doorbell_d2h(
                    self.ring.seq_dev(),
                    self.ring.slot_dev(next),
                    ptr,
                    n as i32,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    0,
                    self.side.cu_stream() as i64,
                );
            }
        })?;
        self.next_seq.store(next.wrapping_add(1), Ordering::Relaxed);
        Ok(Some((Arc::clone(self), next)))
    }

    /// Wait for job `seq`, returning `None` if superseded by a newer publish or on 250 ms timeout.
    pub fn read(&self, seq: u32, n: usize) -> Option<Vec<f32>> {
        if n > self.max_n {
            return None;
        }
        let want = seq.wrapping_add(1);
        if self.next_seq.load(Ordering::Relaxed) > want {
            self.consumed.fetch_max(want, Ordering::Relaxed);
            return None;
        }
        if !wait_host_ge(
            self.ring.seq_host(),
            want,
            Some(Duration::from_millis(250)),
            Duration::from_micros(100),
        ) {
            self.consumed.fetch_max(want, Ordering::Relaxed);
            return None;
        }
        let p = self.ring.slot_host(seq).cast::<f32>();
        let out = (0..n).map(|i| load_f32(unsafe { p.add(i) })).collect();
        self.consumed.fetch_max(want, Ordering::Relaxed);
        Some(out)
    }
}

/// CPU→GPU result doorbell (depth 8): host writes a slot and bumps `seq`; device wait+copy kernel
/// reads it into `dst` and writes `consumed = seq` for backpressure.
pub struct ResultDoorbell {
    ring: MappedRing,
    max_n: usize,
    next_seq: AtomicU32,
}

impl ResultDoorbell {
    pub fn acquire(device: &Device, max_n: usize) -> Result<Option<Arc<Self>>> {
        let Some(slot_bytes) = max_n.checked_mul(4) else {
            return Ok(None);
        };
        Ok(MappedRing::acquire(device, RING_DEPTH, slot_bytes)?.map(|ring| {
            Arc::new(Self {
                ring,
                max_n,
                next_seq: AtomicU32::new(0),
            })
        }))
    }

    #[inline]
    pub fn max_n(&self) -> usize {
        self.max_n
    }

    #[inline]
    pub fn depth(&self) -> usize {
        RING_DEPTH
    }

    /// Allocate the next 1-based sequence number for a CPU→GPU result job.
    #[inline]
    pub fn next_seq(&self) -> u32 {
        self.next_seq.fetch_add(1, Ordering::Relaxed).wrapping_add(1)
    }

    /// Host side: write `values` into slot `seq % DEPTH` (waiting briefly for `consumed` if the
    /// ring is full), then publish `seq` with a release fence. Returns `false` if dropped.
    pub fn publish(&self, values: Option<&[f32]>, seq: u32) -> bool {
        let mut written = true;
        if let Some(v) = values {
            assert!(
                v.len() <= self.max_n,
                "result doorbell publish of {} f32 exceeds slot capacity ({})",
                v.len(),
                self.max_n
            );
            if self.reserve(seq) {
                let p = self.ring.slot_host(seq).cast::<f32>();
                // SAFETY: slot covers `max_n` f32s; length checked above.
                unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), p, v.len()) };
            } else {
                written = false;
            }
        }
        store_release_u32(self.ring.seq_host(), seq);
        written
    }

    fn reserve(&self, seq: u32) -> bool {
        let depth = RING_DEPTH as u32;
        if seq <= depth {
            return true;
        }
        wait_host_ge(
            self.ring.consumed_host(),
            seq - depth,
            Some(RESULT_SLOT_WAIT),
            Duration::from_micros(50),
        )
    }

    /// Stream side: queue a wait+copy kernel into `dst` that publishes `consumed = seq` when done.
    pub fn wait_copy(&self, seq: u32, len: usize, dst: &Tensor) -> Result<()> {
        if len > self.max_n {
            candle_core::bail!(
                "result doorbell copy of {len} f32 exceeds slot capacity ({})",
                self.max_n
            );
        }
        let stream = dst.device().as_cuda_device()?.cuda_stream();
        with_cuda_ptr::<f32, _>(dst, &stream, "result doorbell dst", |ptr| {
            // SAFETY: destination is a live CUDA tensor of at least `len` f32s.
            unsafe {
                ffi::doorbell_h2d(
                    self.ring.seq_dev(),
                    seq,
                    self.ring.slot_dev(seq),
                    self.ring.consumed_dev(),
                    ptr as *mut c_void,
                    len as i32,
                    stream.cu_stream() as i64,
                );
            }
        })
    }

    #[cfg(all(test, feature = "cuda"))]
    pub fn consumed(&self) -> u32 {
        load_u32(self.ring.consumed_host())
    }
}
