//! GPU→CPU depth-1 top-k router doorbell (`(u32, f32)` pairs without D2H stream sync).

#[cfg(feature = "cuda")]
mod cuda {
    use std::time::Duration;

    use candle_core::{DType, Device, Result, Tensor};

    use super::super::inner::{with_cuda_ptr, DoorbellInner, HEADER_BYTES, SEQ_OFF, SPIN_BUDGET};

    /// GPU→CPU depth-1 router top-k doorbell holding up to `max_n` `(u32, f32)` pairs.
    pub(crate) struct TopkDoorbell(DoorbellInner);

    impl TopkDoorbell {
        pub(crate) fn new(device: &Device, max_n: usize) -> Result<Option<Self>> {
            Ok(DoorbellInner::alloc_opt(device, HEADER_BYTES, 1, 8, max_n, false)?.map(Self))
        }

        /// Queue a stream-ordered GPU→CPU publish of `n` router `(ids, weights)` and spin-read them.
        pub(crate) fn publish_and_read(
            &self,
            ids: &Tensor,
            weights: &Tensor,
            n: usize,
        ) -> Result<(Vec<u32>, Vec<f32>)> {
            let max_n = self.0.capacity();
            if n > max_n {
                candle_core::bail!(
                    "top-k doorbell publish of {n} exceeds slot capacity ({max_n})"
                );
            }
            let buf = self.0.buf();
            let last_seq = buf.read_volatile::<u32>(SEQ_OFF);
            let stream = ids.device().as_cuda_device()?.cuda_stream();
            let ids32 = ids.to_dtype(DType::U32)?.contiguous()?;
            let w32 = weights.to_dtype(DType::F32)?.contiguous()?;

            let ids_dev = self.0.slot_dev(0);
            let w_base = HEADER_BYTES + max_n * 4;
            let w_dev = buf.dev(w_base);
            with_cuda_ptr::<u32, _>(&ids32, &stream, "top-k doorbell ids", |ids_ptr| {
                with_cuda_ptr::<f32, _>(&w32, &stream, "top-k doorbell weights", |w_ptr| {
                    // SAFETY: device pointers stay valid under `with_cuda_ptr`; mapped slots fit `n`.
                    unsafe {
                        self.0
                            .launch_d2h(ids_dev, ids_ptr, n, w_dev, w_ptr, n, &stream);
                    }
                })
            })??;

            let _ = buf.wait_u32(
                SEQ_OFF,
                last_seq.wrapping_add(1),
                SPIN_BUDGET,
                None,
                Duration::from_micros(50),
            );
            let got_ids = (0..n)
                .map(|i| buf.read_volatile::<u32>(HEADER_BYTES + i * 4))
                .collect();
            let got_ws = (0..n)
                .map(|i| buf.read_volatile::<f32>(w_base + i * 4))
                .collect();
            Ok((got_ids, got_ws))
        }
    }
}

#[cfg(feature = "cuda")]
pub(crate) use cuda::TopkDoorbell;

#[cfg(not(feature = "cuda"))]
mod stub {
    use candle_core::{Device, Result, Tensor};

    pub(crate) enum TopkDoorbell {}

    impl TopkDoorbell {
        pub(crate) fn new(_device: &Device, _max_n: usize) -> Result<Option<Self>> {
            Ok(None)
        }
        pub(crate) fn publish_and_read(
            &self,
            _ids: &Tensor,
            _weights: &Tensor,
            _n: usize,
        ) -> Result<(Vec<u32>, Vec<f32>)> {
            match *self {}
        }
    }
}

#[cfg(not(feature = "cuda"))]
pub(crate) use stub::TopkDoorbell;
