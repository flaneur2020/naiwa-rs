//! GPU→CPU depth-1 top-k router doorbell (`(u32, f32)` pairs + optional activation piggyback
//! without D2H stream sync).

use candle_core::DType;

/// Raw host-side activation snapshot captured via `TopkDoorbell` alongside router `(ids, weights)`,
/// eliminating a synchronous `x2d.to_device(Cpu)` stall on the main CUDA stream during CPU misses.
#[derive(Clone)]
pub(crate) struct HostAct {
    pub(crate) raw: Vec<u32>,
    pub(crate) dtype: DType,
    pub(crate) elems: usize,
}

impl HostAct {
    /// Convert the raw packed 32-bit words into `f32` on the CPU worker thread.
    pub(crate) fn into_f32_vec(self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.elems);
        match self.dtype {
            DType::BF16 => {
                for w in self.raw {
                    out.push(f32::from_bits((w & 0xFFFF) << 16));
                    out.push(f32::from_bits(w & 0xFFFF_0000));
                }
                out.truncate(self.elems);
            }
            DType::F16 => {
                for w in self.raw {
                    out.push(half::f16::from_bits((w & 0xFFFF) as u16).to_f32());
                    out.push(half::f16::from_bits((w >> 16) as u16).to_f32());
                }
                out.truncate(self.elems);
            }
            DType::F32 => {
                for w in self.raw {
                    out.push(f32::from_bits(w));
                }
                out.truncate(self.elems);
            }
            _ => unreachable!("HostAct only constructed for BF16/F16/F32"),
        }
        out
    }
}

#[cfg(feature = "cuda")]
mod cuda {
    use std::ffi::c_void;
    use std::time::Duration;

    use candle_core::{DType, Device, Result, Storage, Tensor};

    use super::HostAct;
    use super::super::inner::{with_cuda_ptr, DoorbellInner, HEADER_BYTES, SEQ_OFF, SPIN_BUDGET};

    /// Opaque keep-alive + metadata returned by [`TopkDoorbell::publish`].
    pub(crate) struct TopkPublish {
        pub(crate) expected_seq: u32,
        _keep_ids: Tensor,
        _keep_ws: Tensor,
        _keep_x: Option<Tensor>,
        pub(crate) x_meta: Option<(usize, DType, usize)>, // (x_words, dtype, elems)
    }

    /// GPU→CPU depth-1 router top-k doorbell holding up to `max_n` `(u32, f32)` pairs plus an
    /// optional activation piggyback (`max_x_words` 32-bit words).
    pub(crate) struct TopkDoorbell {
        inner: DoorbellInner,
        max_n: usize,
        max_x_words: usize,
    }

    fn cuda_raw_ptr(
        tensor: &Tensor,
        stream: &candle_core::cuda_backend::cudarc::driver::CudaStream,
    ) -> Result<Option<(*const c_void, usize)>> {
        if !tensor.is_contiguous() {
            return Ok(None);
        }
        let elem_bytes = match tensor.dtype() {
            DType::BF16 | DType::F16 => 2usize,
            DType::F32 => 4usize,
            _ => return Ok(None),
        };
        let byte_len = tensor.elem_count() * elem_bytes;
        if byte_len == 0 || !byte_len.is_multiple_of(4) {
            return Ok(None);
        }
        let (storage, layout) = tensor.storage_and_layout();
        let Storage::Cuda(s) = &*storage else {
            return Ok(None);
        };
        let off = layout.start_offset();
        let ptr = match tensor.dtype() {
            DType::BF16 => {
                naiwa_quant::utils::slice_ptr_on_stream(s.as_cuda_slice::<half::bf16>()?, off, stream).0
            }
            DType::F16 => {
                naiwa_quant::utils::slice_ptr_on_stream(s.as_cuda_slice::<half::f16>()?, off, stream).0
            }
            DType::F32 => {
                naiwa_quant::utils::slice_ptr_on_stream(s.as_cuda_slice::<f32>()?, off, stream).0
            }
            _ => return Ok(None),
        };
        Ok(Some((ptr as *const c_void, byte_len / 4)))
    }

    impl TopkDoorbell {
        pub(crate) fn new(
            device: &Device,
            max_n: usize,
            max_x_words: usize,
        ) -> Result<Option<Self>> {
            let total_words = max_n.saturating_mul(2).saturating_add(max_x_words);
            Ok(
                DoorbellInner::alloc_opt(device, HEADER_BYTES, 1, 4, total_words, false)?.map(
                    |inner| Self {
                        inner,
                        max_n,
                        max_x_words,
                    },
                ),
            )
        }

        /// Queue a stream-ordered GPU→CPU publish of `n` router `(ids, weights)` and an optional
        /// contiguous activation tensor `x2d` without waiting.
        pub(crate) fn publish(
            &self,
            ids: &Tensor,
            weights: &Tensor,
            x2d: Option<&Tensor>,
            n: usize,
        ) -> Result<TopkPublish> {
            if n > self.max_n {
                candle_core::bail!(
                    "top-k doorbell publish of {n} exceeds slot capacity ({})",
                    self.max_n
                );
            }
            let buf = self.inner.buf();
            let last_seq = buf.read_volatile::<u32>(SEQ_OFF);
            let stream = ids.device().as_cuda_device()?.cuda_stream();
            let ids32 = if ids.dtype() == DType::U32 && ids.is_contiguous() {
                ids.clone()
            } else {
                ids.to_dtype(DType::U32)?.contiguous()?
            };
            let w32 = if weights.dtype() == DType::F32 && weights.is_contiguous() {
                weights.clone()
            } else {
                weights.to_dtype(DType::F32)?.contiguous()?
            };

            let ids_dev = self.inner.slot_dev(0);
            let w_base = HEADER_BYTES + self.max_n * 4;
            let w_dev = buf.dev(w_base);
            let x_base = HEADER_BYTES + self.max_n * 8;
            let x_dev = buf.dev(x_base);

            let (x_ptr, x_words, keep_x, x_meta) = if let Some(x) = x2d {
                match cuda_raw_ptr(x, &stream)? {
                    Some((ptr, words)) if words <= self.max_x_words => {
                        (ptr, words, Some(x.clone()), Some((words, x.dtype(), x.elem_count())))
                    }
                    _ => (std::ptr::null(), 0, None, None),
                }
            } else {
                (std::ptr::null(), 0, None, None)
            };

            with_cuda_ptr::<u32, _>(&ids32, &stream, "top-k doorbell ids", |ids_ptr| {
                with_cuda_ptr::<f32, _>(&w32, &stream, "top-k doorbell weights", |w_ptr| {
                    // SAFETY: device pointers stay valid via keep tensors; mapped slots fit spans.
                    unsafe {
                        self.inner.launch_d2h3(
                            ids_dev,
                            ids_ptr,
                            n,
                            w_dev,
                            w_ptr,
                            n,
                            x_dev,
                            x_ptr,
                            x_words,
                            &stream,
                        );
                    }
                })
            })??;
            Ok(TopkPublish {
                expected_seq: last_seq.wrapping_add(1),
                _keep_ids: ids32,
                _keep_ws: w32,
                _keep_x: keep_x,
                x_meta,
            })
        }

        /// Arm a `TopkPublish` right BEFORE launching a `pre_moe` CUDA graph that already
        /// captured `doorbell_d2h_kernel` on `(ids, weights, x2d)`.
        pub(crate) fn arm_prepublished(
            &self,
            ids: &Tensor,
            weights: &Tensor,
            x2d: Option<&Tensor>,
            n: usize,
        ) -> Option<TopkPublish> {
            if n > self.max_n {
                return None;
            }
            let buf = self.inner.buf();
            let last_seq = buf.read_volatile::<u32>(SEQ_OFF);
            let x_meta = x2d.and_then(|x| {
                if !x.is_contiguous() {
                    return None;
                }
                let eb = match x.dtype() {
                    DType::BF16 | DType::F16 => 2usize,
                    DType::F32 => 4usize,
                    _ => return None,
                };
                let bytes = x.elem_count() * eb;
                if bytes == 0 || !bytes.is_multiple_of(4) || bytes / 4 > self.max_x_words {
                    return None;
                }
                Some((bytes / 4, x.dtype(), x.elem_count()))
            });
            Some(TopkPublish {
                expected_seq: last_seq.wrapping_add(1),
                _keep_ids: ids.clone(),
                _keep_ws: weights.clone(),
                _keep_x: x2d.cloned(),
                x_meta,
            })
        }

        /// Wait for a previously queued `publish` and read back `n` `(ids, weights)` pairs.
        pub(crate) fn wait_and_read(
            &self,
            pub_state: TopkPublish,
            n: usize,
        ) -> Result<(Vec<u32>, Vec<f32>, Option<(usize, DType, usize)>)> {
            let w_base = HEADER_BYTES + self.max_n * 4;
            let buf = self.inner.buf();
            let _ = buf.wait_u32(
                SEQ_OFF,
                pub_state.expected_seq,
                SPIN_BUDGET,
                None,
                Duration::from_micros(5),
            );
            let got_ids = (0..n)
                .map(|i| buf.read_volatile::<u32>(HEADER_BYTES + i * 4))
                .collect();
            let got_ws = (0..n)
                .map(|i| buf.read_volatile::<f32>(w_base + i * 4))
                .collect();
            Ok((got_ids, got_ws, pub_state.x_meta))
        }

        /// Snapshot the piggybacked activation payload from mapped host RAM after `wait_and_read`
        /// (called only when there is at least one CPU miss, so 100%-hit layers pay zero copy cost).
        pub(crate) fn read_x(&self, x_meta: (usize, DType, usize)) -> HostAct {
            let (x_words, dtype, elems) = x_meta;
            let x_base = HEADER_BYTES + self.max_n * 8;
            let buf = self.inner.buf();
            let mut raw = Vec::<u32>::with_capacity(x_words);
            // SAFETY: `wait_and_read` issued an Acquire fence after GPU `__threadfence_system()`;
            // mapped buffer fits `max_x_words >= x_words` u32s at `x_base`.
            unsafe {
                let src = buf.host_ptr().add(x_base).cast::<u32>();
                std::ptr::copy_nonoverlapping(src, raw.as_mut_ptr(), x_words);
                raw.set_len(x_words);
            }
            HostAct { raw, dtype, elems }
        }

        /// Queue a stream-ordered GPU→CPU publish of `n` router `(ids, weights)` and spin-read them.
        #[allow(dead_code)]
        pub(crate) fn publish_and_read(
            &self,
            ids: &Tensor,
            weights: &Tensor,
            n: usize,
        ) -> Result<(Vec<u32>, Vec<f32>)> {
            let pub_state = self.publish(ids, weights, None, n)?;
            let (got_ids, got_ws, _) = self.wait_and_read(pub_state, n)?;
            Ok((got_ids, got_ws))
        }
    }
}

#[cfg(feature = "cuda")]
pub(crate) use cuda::{TopkDoorbell, TopkPublish};

#[cfg(not(feature = "cuda"))]
mod stub {
    use candle_core::{DType, Device, Result, Tensor};

    use super::HostAct;

    pub(crate) enum TopkPublish {}
    pub(crate) enum TopkDoorbell {}

    impl TopkDoorbell {
        pub(crate) fn new(
            _device: &Device,
            _max_n: usize,
            _max_x_words: usize,
        ) -> Result<Option<Self>> {
            Ok(None)
        }
        pub(crate) fn publish(
            &self,
            _ids: &Tensor,
            _weights: &Tensor,
            _x2d: Option<&Tensor>,
            _n: usize,
        ) -> Result<TopkPublish> {
            match *self {}
        }
        pub(crate) fn arm_prepublished(
            &self,
            _ids: &Tensor,
            _weights: &Tensor,
            _x2d: Option<&Tensor>,
            _n: usize,
        ) -> Option<TopkPublish> {
            match *self {}
        }
        pub(crate) fn wait_and_read(
            &self,
            _pub_state: TopkPublish,
            _n: usize,
        ) -> Result<(Vec<u32>, Vec<f32>, Option<(usize, DType, usize)>)> {
            match *self {}
        }
        pub(crate) fn read_x(&self, _x_meta: (usize, DType, usize)) -> HostAct {
            match *self {}
        }
        #[allow(dead_code)]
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
pub(crate) use stub::{TopkDoorbell, TopkPublish};
