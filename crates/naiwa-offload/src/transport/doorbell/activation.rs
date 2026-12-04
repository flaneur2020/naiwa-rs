//! GPU→CPU depth-8 advisory lookahead activation doorbell over a shared side stream.

#[cfg(feature = "cuda")]
mod cuda {
    use std::sync::atomic::Ordering;
    use std::sync::Arc;
    use std::time::Duration;

    use candle_core::{DType, Device, Result, Tensor};

    use crate::transport::handoff;

    use super::super::inner::{
        with_cuda_ptr, DoorbellInner, HEADER_BYTES, RING_DEPTH, SEQ_OFF, SPIN_BUDGET,
    };

    /// GPU→CPU depth-8 advisory lookahead activation doorbell holding `max_n` `f32`s per slot.
    pub(crate) struct ActivationDoorbell(DoorbellInner);

    impl ActivationDoorbell {
        pub(crate) fn new(device: &Device, max_n: usize) -> Result<Option<Arc<Self>>> {
            Ok(
                DoorbellInner::alloc_opt(device, HEADER_BYTES, RING_DEPTH, 4, max_n, true)?
                    .map(|inner| Arc::new(Self(inner))),
            )
        }

        #[inline]
        pub(crate) fn capacity(&self) -> usize {
            self.0.capacity()
        }

        /// Queue an advisory GPU→CPU publish of `n` f32s on the side stream (`Ok(None)` under backpressure).
        pub(crate) fn publish(
            self: &Arc<Self>,
            src: &Tensor,
            n: usize,
        ) -> Result<Option<(Arc<Self>, u32)>> {
            if n > self.capacity() {
                candle_core::bail!(
                    "activation doorbell publish of {n} f32 exceeds slot capacity ({})",
                    self.capacity()
                );
            }
            let (side, ready) = self
                .0
                .side()
                .expect("ActivationDoorbell is always allocated with a side stream");
            let next = self.0.next_seq().load(Ordering::Relaxed);
            let consumed = self.0.consumed().load(Ordering::Relaxed);
            if next.wrapping_sub(consumed) >= (self.0.depth() as u32).saturating_sub(1) {
                return Ok(None);
            }
            let src = src.to_dtype(DType::F32)?.contiguous()?;
            let main = src.device().as_cuda_device()?.cuda_stream();
            handoff(&main, side, ready)?;

            with_cuda_ptr::<f32, _>(&src, &main, "activation doorbell", |ptr| {
                // SAFETY: `src` is ordered before `ready`; `side` waits on `ready`.
                unsafe {
                    self.0.launch_d2h(
                        self.0.slot_dev(next),
                        ptr,
                        n,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        0,
                        side,
                    );
                }
            })?;
            self.0
                .next_seq()
                .store(next.wrapping_add(1), Ordering::Relaxed);
            Ok(Some((Arc::clone(self), next)))
        }

        /// Wait for advisory job `seq`, returning `None` if superseded or on 250 ms timeout.
        pub(crate) fn read(&self, seq: u32, n: usize) -> Option<Vec<f32>> {
            if n > self.capacity() {
                return None;
            }
            let want = seq.wrapping_add(1);
            if self.0.next_seq().load(Ordering::Relaxed) > want {
                self.0.consumed().fetch_max(want, Ordering::Relaxed);
                return None;
            }
            let buf = self.0.buf();
            if !buf.wait_u32(
                SEQ_OFF,
                want,
                SPIN_BUDGET,
                Some(Duration::from_millis(250)),
                Duration::from_micros(100),
            ) {
                self.0.consumed().fetch_max(want, Ordering::Relaxed);
                return None;
            }
            let base = self.0.slot_offset(seq);
            let out = (0..n)
                .map(|i| buf.read_volatile::<f32>(base + i * 4))
                .collect();
            self.0.consumed().fetch_max(want, Ordering::Relaxed);
            Some(out)
        }
    }
}

#[cfg(feature = "cuda")]
pub(crate) use cuda::ActivationDoorbell;

#[cfg(not(feature = "cuda"))]
mod stub {
    use std::sync::Arc;

    use candle_core::{Device, Result, Tensor};

    pub(crate) enum ActivationDoorbell {}

    impl ActivationDoorbell {
        pub(crate) fn new(_device: &Device, _max_n: usize) -> Result<Option<Arc<Self>>> {
            Ok(None)
        }
        pub(crate) fn capacity(&self) -> usize {
            match *self {}
        }
        pub(crate) fn publish(
            self: &Arc<Self>,
            _src: &Tensor,
            _n: usize,
        ) -> Result<Option<(Arc<Self>, u32)>> {
            match **self {}
        }
        pub(crate) fn read(&self, _seq: u32, _n: usize) -> Option<Vec<f32>> {
            match *self {}
        }
    }
}

#[cfg(not(feature = "cuda"))]
pub(crate) use stub::ActivationDoorbell;
