//! GPU expert compute: fused decode over resident/staged banks or per-expert fallback.

use candle_core::quantized::QMatMul;
use candle_core::{DType, Module, Tensor};
use naiwa_quant::Activation;

use crate::memory::{CachedLayer, SlotData};
use super::Hit;

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn fused_decode(
    bank: &crate::memory::Bank,
    x2d: &Tensor,
    ids: Vec<u32>,
    weights: Vec<f32>,
    rows: usize,
    act_type: i32,
    x_q8_ready: &mut bool,
    before_down: Option<&dyn Fn() -> candle_core::Result<()>>,
) -> candle_core::Result<Tensor> {
    use candle_core::cuda::cudarc::driver::DevicePtr;
    let (dev, topk) = (x2d.device().as_cuda_device()?, ids.len() / rows);
    if let Some(out) = unsafe {
        naiwa_quant::indexed_moe_fused_decode_small_with_down_wait(
            &bank.proj.gate,
            &bank.proj.up,
            &bank.proj.down,
            x2d,
            &ids,
            &weights,
            rows,
            topk,
            act_type,
            *x_q8_ready,
            before_down,
            dev,
        )?
    } {
        *x_q8_ready = true;
        return Ok(out);
    }
    if let Some(wait_down) = before_down {
        wait_down()?;
    }
    let (ids, weights) = (Tensor::new(ids, x2d.device())?, Tensor::new(weights, x2d.device())?);
    let ((ids_st, _), (w_st, _)) = (ids.storage_and_layout(), weights.storage_and_layout());
    let (candle_core::Storage::Cuda(ids_cu), candle_core::Storage::Cuda(w_cu)) = (&*ids_st, &*w_st) else {
        candle_core::bail!("expert cache: fused decode tensors are not on CUDA");
    };
    let w_slice = w_cu.as_cuda_slice::<f32>()?;
    let w_ptr = w_slice.device_ptr(w_slice.stream()).0 as *const f32;
    unsafe {
        naiwa_quant::indexed_moe_fused_decode(
            &bank.proj.gate, &bank.proj.up, &bank.proj.down,
            x2d, ids_cu.as_cuda_slice::<u32>()?, w_ptr, rows, topk, act_type, dev,
        )
    }
}

pub(crate) struct Gpu;

impl Gpu {
    #[allow(dead_code)]
    pub(crate) fn submit(
        layer: &CachedLayer,
        hits: &[Vec<Hit>],
        x2d: &Tensor,
        act: Activation,
        x_q8_ready: &mut bool,
    ) -> candle_core::Result<Tensor> {
        Self::submit_with_down_wait(layer, hits, x2d, act, x_q8_ready, None)
    }

    pub(crate) fn submit_with_down_wait(
        layer: &CachedLayer,
        hits: &[Vec<Hit>],
        x2d: &Tensor,
        act: Activation,
        #[allow(unused_variables)] x_q8_ready: &mut bool,
        #[allow(unused_variables)] before_down: Option<&dyn Fn() -> candle_core::Result<()>>,
    ) -> candle_core::Result<Tensor> {
        let rows = hits.len();
        #[cfg(feature = "cuda")]
        {
            let act_type = match act {
                Activation::Silu | Activation::Swish => Some(naiwa_quant::ACT_SILU),
                Activation::GeluPytorchTanh => Some(naiwa_quant::ACT_GELU_PYTORCH_TANH),
                _ => None,
            };
            if let (Some(act_type), true) = (act_type, hits.iter().flatten().all(|(b, _, _)| matches!(b.data, SlotData::Banked { .. }))) {
                let mut groups: Vec<(&std::sync::Arc<crate::memory::Bank>, Vec<Vec<(u32, f32)>>)> = Vec::new();
                for (t, row) in hits.iter().enumerate() {
                    for (buf, slot, w) in row {
                        let SlotData::Banked { bank, .. } = &buf.data else { unreachable!() };
                        let i = groups.iter().position(|(b, _)| std::sync::Arc::ptr_eq(b, bank)).unwrap_or_else(|| {
                            groups.push((bank, vec![Vec::new(); rows]));
                            groups.len() - 1
                        });
                        groups[i].1[t].push(((slot - bank.first) as u32, *w));
                    }
                }
                let mut acc: Option<Tensor> = None;
                for (bank, per_row) in groups {
                    let (ids, ws, _) = super::pack_padded_rows(&per_row);
                    let y = fused_decode(
                        bank,
                        x2d,
                        ids,
                        ws,
                        rows,
                        act_type,
                        x_q8_ready,
                        before_down,
                    )?;
                    acc = Some(match acc { Some(a) => (a + y)?, None => y });
                }
                return match acc {
                    Some(acc) => Ok(acc),
                    None => Tensor::zeros((rows, layer.hidden()), DType::F32, layer.slot_device()),
                };
            }
        }

        let mut out = Vec::with_capacity(rows);
        for (t, row) in hits.iter().enumerate() {
            let x = x2d.narrow(0, t, 1)?;
            let mut sum = Tensor::zeros((1, layer.hidden()), DType::F32, layer.slot_device())?;
            for (buf, _, w) in row {
                let SlotData::Owned(proj) = &buf.data else { candle_core::bail!("expert cache: slot has no weights to run") };
                let g = QMatMul::QTensor(proj.gate.clone()).forward(&x)?;
                let u = QMatMul::QTensor(proj.up.clone()).forward(&x)?;
                let y = QMatMul::QTensor(proj.down.clone()).forward(&(act.forward(&g)? * u)?)?;
                sum = (sum + (y.to_dtype(DType::F32)? * *w as f64)?)?;
            }
            out.push(sum);
        }
        Tensor::cat(&out, 0)
    }
}
