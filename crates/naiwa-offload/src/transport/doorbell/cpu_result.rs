//! CPU→GPU depth-8 expert result doorbell with `consumed` backpressure.

use std::ffi::c_void;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;

use candle_core::{Device, Result, Tensor};

use super::inner::{
    with_cuda_ptr, DoorbellInner, CONSUMED_OFF, HEADER_BYTES, RING_DEPTH, SEQ_OFF, SPIN_BUDGET,
};

const RESULT_SLOT_WAIT: Duration = Duration::from_millis(2);

/// CPU→GPU depth-8 expert result doorbell holding `max_n` `f32`s per slot.
pub(crate) struct CpuResultDoorbell(DoorbellInner);

impl CpuResultDoorbell {
    pub(crate) fn new(device: &Device, max_n: usize) -> Result<Option<Arc<Self>>> {
        Ok(
            DoorbellInner::alloc_opt(device, HEADER_BYTES, RING_DEPTH, 4, max_n, false)?
                .map(|inner| Arc::new(Self(inner))),
        )
    }

    #[inline]
    pub(crate) fn capacity(&self) -> usize {
        self.0.capacity()
    }

    #[inline]
    pub(crate) fn depth(&self) -> usize {
        self.0.depth()
    }

    /// Allocate the next 1-based sequence number for a CPU→GPU result job.
    #[inline]
    pub(crate) fn next_seq(&self) -> u32 {
        self.0
            .next_seq()
            .fetch_add(1, Ordering::Relaxed)
            .wrapping_add(1)
    }

    /// Host side: write `values` into slot `seq % depth` (waiting briefly for `consumed` if full),
    /// then publish `seq` with a release fence. Returns `false` if dropped under backpressure.
    pub(crate) fn publish(&self, values: Option<&[f32]>, seq: u32) -> bool {
        let mut written = true;
        if let Some(v) = values {
            assert!(
                v.len() <= self.capacity(),
                "result doorbell publish of {} f32 exceeds slot capacity ({})",
                v.len(),
                self.capacity()
            );
            let depth = self.depth() as u32;
            let ready = seq <= depth
                || self.0.buf().wait_u32(
                    CONSUMED_OFF,
                    seq - depth,
                    SPIN_BUDGET,
                    Some(RESULT_SLOT_WAIT),
                    Duration::from_micros(50),
                );
            if ready {
                let p = self.0.slot_host(seq).cast::<f32>();
                // SAFETY: slot covers `capacity()` f32s; length checked above.
                unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), p, v.len()) };
            } else {
                written = false;
            }
        }
        self.0.buf().write_release_u32(SEQ_OFF, seq);
        written
    }

    /// Stream side: queue a wait+copy kernel into `dst` that publishes `consumed = seq` when done.
    pub(crate) fn wait_copy(&self, seq: u32, len: usize, dst: &Tensor) -> Result<()> {
        if len > self.capacity() {
            candle_core::bail!(
                "result doorbell copy of {len} f32 exceeds slot capacity ({})",
                self.capacity()
            );
        }
        let stream = dst.device().as_cuda_device()?.cuda_stream();
        with_cuda_ptr::<f32, _>(dst, &stream, "result doorbell dst", |ptr| {
            // SAFETY: destination is a live CUDA tensor of at least `len` f32s.
            unsafe {
                self.0
                    .launch_h2d(seq, self.0.slot_dev(seq), ptr as *mut c_void, len, &stream);
            }
        })
    }

    #[cfg(test)]
    pub(crate) fn consumed(&self) -> u32 {
        self.0.buf().read_volatile::<u32>(CONSUMED_OFF)
    }
}
