//! Hyper-Connection low-rank gated residual mixer (`GatedResidual`) for Qwen3.8-Flash-Next.

use candle_core::{DType, Result, Tensor, D};
use naiwa_attn::grouped_rms_norm;
use naiwa_quant::QLinear;

use crate::probe;

/// Low-rank gated mixer over `hc` parallel residual streams (replaces standard RMSNorm + residual).
pub(crate) struct GatedResidual {
    /// Already-shifted `(1 + w)` F32 norm weight of shape `[hc * hidden]`.
    pub(crate) norm_weight: Tensor,
    pub(crate) down: QLinear,
    pub(crate) up: QLinear,
    pub(crate) inject: Option<QLinear>,
    pub(crate) hc: usize,
    pub(crate) hidden: usize,
    pub(crate) eps: f64,
}

impl GatedResidual {
    pub(crate) fn norm(&self, res: &Tensor) -> Result<Tensor> {
        #[cfg(feature = "cuda")]
        if res.device().is_cuda() {
            return naiwa_attn::qwen4_exp::hc_norm(res, &self.norm_weight, self.hc, self.eps);
        }
        grouped_rms_norm(res, &self.norm_weight, self.hc, self.eps)
    }

    /// Block input: mean over streams of `xn * sigmoid(up(silu(down(xn) / hc)))`.
    pub(crate) fn mix(&self, xn: &Tensor) -> Result<Tensor> {
        #[cfg(feature = "cuda")]
        if xn.device().is_cuda() && matches!(xn.dtype(), DType::BF16 | DType::F16 | DType::F32) {
            let width = xn.dim(D::Minus1)?;
            let tokens = xn.elem_count() / width.max(1);
            if tokens > 0 && tokens <= naiwa_attn::qwen4_exp::HC_FUSED_MAX_TOKENS {
                let lo = self.fused_down_act(xn, None, width)?;
                if let Some((lo, _)) = lo {
                    probe::boundary(&lo, usize::MAX, "mix_down");
                    probe::boundary(&lo, usize::MAX, "mix_act");
                    if let Some(out) = self.fused_up_mix(xn, &lo)? {
                        probe::boundary(&out, usize::MAX, "mix_up");
                        return Ok(out);
                    }
                    let gate = self.up.forward(&lo)?;
                    probe::boundary(&gate, usize::MAX, "mix_up");
                    return naiwa_attn::qwen4_exp::hc_mix(xn, &gate, self.hc);
                }
            }
        }
        let lo = self.down.forward(xn)?;
        probe::boundary(&lo, usize::MAX, "mix_down");
        let lo = candle_nn::ops::silu(&(lo / self.hc as f64)?)?;
        probe::boundary(&lo, usize::MAX, "mix_act");
        let gate = self.up.forward(&lo)?;
        probe::boundary(&gate, usize::MAX, "mix_up");
        #[cfg(feature = "cuda")]
        if xn.device().is_cuda() {
            return naiwa_attn::qwen4_exp::hc_mix(xn, &gate, self.hc);
        }
        let mut shape = xn.dims().to_vec();
        let last = shape.len() - 1;
        shape[last] = self.hc;
        shape.push(self.hidden);
        let gated = (xn * candle_nn::ops::sigmoid(&gate)?)?.reshape(shape)?;
        gated
            .to_dtype(DType::F32)?
            .mean(D::Minus2)?
            .to_dtype(xn.dtype())
    }

    /// Fused `(mix(xn), inject(xn))` — on CUDA for `tokens <= 8`, reads `xn` once across
    /// `down + silu + inject` (1 launch instead of 4) and fuses `up + hc_mix` (1 launch instead of 2),
    /// for both dense (BF16/F16/F32) and quantized (`Q8_0`/`Q6_K`/`Q5_K`) hyper-connection weights.
    pub(crate) fn mix_and_inject(&self, xn: &Tensor) -> Result<(Tensor, Tensor)> {
        #[cfg(feature = "cuda")]
        if xn.device().is_cuda() && matches!(xn.dtype(), DType::BF16 | DType::F16 | DType::F32) {
            let width = xn.dim(D::Minus1)?;
            let tokens = xn.elem_count() / width.max(1);
            if tokens > 0 && tokens <= naiwa_attn::qwen4_exp::HC_FUSED_MAX_TOKENS {
                if let Some((lo, inj)) = self.fused_down_act(xn, self.inject.as_ref(), width)? {
                    probe::boundary(&lo, usize::MAX, "mix_down");
                    probe::boundary(&lo, usize::MAX, "mix_act");
                    let out = match self.fused_up_mix(xn, &lo)? {
                        Some(out) => {
                            probe::boundary(&out, usize::MAX, "mix_up");
                            out
                        }
                        None => {
                            let gate = self.up.forward(&lo)?;
                            probe::boundary(&gate, usize::MAX, "mix_up");
                            naiwa_attn::qwen4_exp::hc_mix(xn, &gate, self.hc)?
                        }
                    };
                    return Ok((out, inj.expect("inject was requested")));
                }
            }
        }
        let h = self.mix(xn)?;
        let inject = self.inject(xn)?;
        Ok((h, inject))
    }

    /// Same as [`Self::mix_and_inject`], writing `h` and `inject` directly into static caller
    /// buffers `h_dst` / `inject_dst` when the fused quantized CUDA path applies (returns `true`
    /// if written directly, `false` if caller should fall back to `mix_and_inject` + copy).
    #[cfg(feature = "cuda")]
    pub(crate) fn mix_and_inject_into(
        &self,
        xn: &Tensor,
        h_dst: &Tensor,
        inject_dst: &Tensor,
    ) -> Result<bool> {
        if !xn.device().is_cuda() || !matches!(xn.dtype(), DType::BF16 | DType::F16) {
            return Ok(false);
        }
        let width = xn.dim(D::Minus1)?;
        let tokens = xn.elem_count() / width.max(1);
        if tokens == 0 || tokens > naiwa_attn::qwen4_exp::HC_FUSED_MAX_TOKENS {
            return Ok(false);
        }
        let (Some(wq_down), Some(wq_up), Some(inj_layer)) = (
            self.down.qtensor(),
            self.up.qtensor(),
            self.inject.as_ref(),
        ) else {
            return Ok(false);
        };
        let Some(wq_inj) = inj_layer.qtensor() else {
            return Ok(false);
        };
        if wq_inj.dtype() != wq_down.dtype()
            || naiwa_attn::qwen4_exp::hc_down_quant_code(wq_down.dtype(), width).is_none()
        {
            return Ok(false);
        }
        let rank = wq_up.shape().dims2()?.1;
        if naiwa_attn::qwen4_exp::hc_up_quant_code(wq_up.dtype(), rank).is_none() {
            return Ok(false);
        }
        let (lo, _) = naiwa_attn::qwen4_exp::hc_down_inject_act_quant_into(
            xn,
            wq_down.as_ref(),
            Some(wq_inj.as_ref()),
            self.hc,
            Some(inject_dst),
        )?;
        naiwa_attn::qwen4_exp::hc_up_mix_quant_into(xn, &lo, wq_up.as_ref(), self.hc, h_dst)?;
        Ok(true)
    }

    #[cfg(feature = "cuda")]
    fn fused_down_act(
        &self,
        xn: &Tensor,
        inject: Option<&QLinear>,
        width: usize,
    ) -> Result<Option<(Tensor, Option<Tensor>)>> {
        if let Some(w_down) = self.down.dense_weight() {
            let w_inj = match inject {
                Some(l) => match l.dense_weight() {
                    Some(w) if w.dtype() == xn.dtype() => Some(w),
                    _ => return Ok(None),
                },
                None => None,
            };
            if w_down.dtype() == xn.dtype() {
                return naiwa_attn::qwen4_exp::hc_down_inject_act(xn, w_down, w_inj, self.hc)
                    .map(Some);
            }
        }
        if let Some(wq_down) = self.down.qtensor() {
            if naiwa_attn::qwen4_exp::hc_down_quant_code(wq_down.dtype(), width).is_some() {
                let wq_inj = match inject {
                    Some(l) => match l.qtensor() {
                        Some(w) if w.dtype() == wq_down.dtype() => Some(w.as_ref()),
                        _ => return Ok(None),
                    },
                    None => None,
                };
                return naiwa_attn::qwen4_exp::hc_down_inject_act_quant(
                    xn,
                    wq_down.as_ref(),
                    wq_inj,
                    self.hc,
                )
                .map(Some);
            }
        }
        Ok(None)
    }

    #[cfg(feature = "cuda")]
    fn fused_up_mix(&self, xn: &Tensor, lo: &Tensor) -> Result<Option<Tensor>> {
        if let Some(w_up) = self.up.dense_weight() {
            if w_up.dtype() == xn.dtype() {
                return naiwa_attn::qwen4_exp::hc_up_mix(xn, lo, w_up, self.hc).map(Some);
            }
        }
        if let Some(wq_up) = self.up.qtensor() {
            let rank = wq_up.shape().dims2()?.1;
            if naiwa_attn::qwen4_exp::hc_up_quant_code(wq_up.dtype(), rank).is_some() {
                return naiwa_attn::qwen4_exp::hc_up_mix_quant(xn, lo, wq_up.as_ref(), self.hc)
                    .map(Some);
            }
        }
        Ok(None)
    }

    /// Raw per-stream injection logits `[.., hc]`.
    pub(crate) fn inject(&self, xn: &Tensor) -> Result<Tensor> {
        self.inject
            .as_ref()
            .expect("final hyper-connection mixer has no injection")
            .forward(xn)
    }

    /// Fused `gated_add(routed, shared, gate)` + `combine_into` in one CUDA kernel launch.
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn combine_gated_add_into(
        &self,
        res: &Tensor,
        routed: &Tensor,
        shared: &Tensor,
        gate: &Tensor,
        inject: &Tensor,
        next: Option<&GatedResidual>,
        res_dst: &Tensor,
        xn_dst: Option<&Tensor>,
    ) -> Result<()> {
        let next = next.filter(|n| n.norm_weight.device().same_device(res.device()));
        naiwa_attn::qwen4_exp::gated_add_hc_combine_into(
            res,
            routed,
            shared,
            gate,
            inject,
            next.map(|n| &n.norm_weight),
            self.hc,
            self.eps,
            res_dst,
            xn_dst,
        )
    }

    /// Like [`Self::combine`], writing directly into caller-owned `res_dst` and optional `xn_dst`
    /// on CUDA (zero allocation, populates `HC_Q8_SCRATCH` for `xn_dst`).
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn combine_into(
        &self,
        res: &Tensor,
        out: &Tensor,
        inject: &Tensor,
        next: Option<&GatedResidual>,
        res_dst: &Tensor,
        xn_dst: Option<&Tensor>,
    ) -> Result<()> {
        let next = next.filter(|n| n.norm_weight.device().same_device(res.device()));
        naiwa_attn::qwen4_exp::hc_combine_into(
            res,
            out,
            inject,
            next.map(|n| &n.norm_weight),
            self.hc,
            self.eps,
            res_dst,
            xn_dst,
        )
    }

    /// `res + out * 2 * sigmoid(inject / hc)` per stream, optionally fused with `next.norm()`.
    pub(crate) fn combine(
        &self,
        res: &Tensor,
        out: &Tensor,
        inject: &Tensor,
        next: Option<&GatedResidual>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let next = next.filter(|n| n.norm_weight.device().same_device(res.device()));
        #[cfg(feature = "cuda")]
        if res.device().is_cuda() {
            return naiwa_attn::qwen4_exp::hc_combine(
                res,
                out,
                inject,
                next.map(|n| &n.norm_weight),
                self.hc,
                self.eps,
            );
        }
        let dims = res.dims().to_vec();
        let mut stream_shape = dims.clone();
        let last = stream_shape.len() - 1;
        stream_shape[last] = self.hc;
        stream_shape.push(self.hidden);
        let weights =
            (candle_nn::ops::sigmoid(&(inject.to_dtype(DType::F32)? / self.hc as f64)?)? * 2.0)?;
        let injection = out
            .to_dtype(DType::F32)?
            .unsqueeze(D::Minus2)?
            .broadcast_mul(&weights.unsqueeze(D::Minus1)?)?;
        let res = (res.to_dtype(DType::F32)?.reshape(stream_shape)? + injection)?
            .reshape(dims)?
            .to_dtype(res.dtype())?;
        let xn = next.map(|n| n.norm(&res)).transpose()?;
        Ok((res, xn))
    }
}
