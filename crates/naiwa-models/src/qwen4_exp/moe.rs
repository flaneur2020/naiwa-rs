//! Sparse MoE block with softmax top-k routing, pluggable `RoutedExperts`, and gated shared expert.

use std::sync::Arc;

use candle_core::{DType, Result, Tensor};
use naiwa_quant::{QLinear, RoutedExperts};

use crate::probe;

pub(crate) struct SharedMlp {
    pub(crate) gate_proj: QLinear,
    pub(crate) up_proj: QLinear,
    pub(crate) down_proj: QLinear,
}

impl SharedMlp {
    pub(crate) fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        #[cfg(feature = "cuda")]
        if xs.device().is_cuda() {
            if let (Some(gq), Some(uq), Some(dq)) = (
                self.gate_proj.qtensor(),
                self.up_proj.qtensor(),
                self.down_proj.qtensor(),
            ) {
                let k = xs.dim(xs.rank() - 1)?;
                let rows = xs.elem_count() / k.max(1);
                if rows <= 8 {
                    let dev = xs.device().as_cuda_device()?;
                    if let Some(out) = unsafe {
                        naiwa_quant::shared_mlp_fused_decode_small(
                            gq,
                            uq,
                            dq,
                            xs,
                            naiwa_quant::ACT_SILU,
                            dev,
                        )?
                    } {
                        return Ok(out);
                    }
                }
            }
            if let (Some(gq), Some(uq)) = (self.gate_proj.qtensor(), self.up_proj.qtensor()) {
                let k = xs.dim(xs.rank() - 1)?;
                let rows = xs.elem_count() / k.max(1);
                if gq.dtype() == uq.dtype()
                    && rows <= naiwa_quant::gguf::fast_mmvq::MMVQ_MAX_BATCH
                    && naiwa_quant::gguf::fast_mmvq::supports_fused_glu(xs.dtype(), gq.dtype())
                {
                    let inter = naiwa_quant::gguf::fast_mmvq::fused_glu(
                        gq,
                        uq,
                        xs,
                        naiwa_quant::GluActivationType::Silu,
                    )?;
                    return self.down_proj.forward(&inter);
                }
            }
        }
        let gate = self.gate_proj.forward(xs)?;
        let up = self.up_proj.forward(xs)?;
        let inter = naiwa_quant::fused_glu(&gate, &up, naiwa_quant::GluActivationType::Silu)?;
        self.down_proj.forward(&inter)
    }
}

pub(crate) struct SparseMoeBlock {
    pub(crate) gate: QLinear,
    pub(crate) experts: Arc<dyn RoutedExperts>,
    pub(crate) shared_expert: SharedMlp,
    pub(crate) shared_expert_gate: QLinear,
    pub(crate) num_experts_per_tok: usize,
    pub(crate) norm_topk_prob: bool,
}

impl SparseMoeBlock {
    /// Pure-GPU routing stage: computes `(topk_weights, topk_ids, optional precomputed shared_expert_gate)`.
    pub(crate) fn route_and_shexp_gate(
        &self,
        xs_flat: &Tensor,
    ) -> Result<(Tensor, Tensor, Option<Tensor>)> {
        #[cfg(feature = "cuda")]
        let (n_tokens, hidden_dim) = xs_flat.dims2()?;
        #[cfg(feature = "cuda")]
        let fused_gates = if xs_flat.device().is_cuda()
            && n_tokens <= 8
            && hidden_dim.is_multiple_of(8)
        {
            match (self.gate.dense_weight(), self.shared_expert_gate.dense_weight()) {
                (Some(wr), Some(ws))
                    if wr.dtype() == xs_flat.dtype() && ws.dtype() == xs_flat.dtype() =>
                {
                    Some(naiwa_attn::qwen4_exp::router_and_shexp_gate_gemv(xs_flat, wr, ws)?)
                }
                _ => None,
            }
        } else {
            None
        };
        #[cfg(not(feature = "cuda"))]
        let fused_gates: Option<(Tensor, Tensor)> = None;

        let (router_logits, precomputed_shexp_gate) = match fused_gates {
            Some((rl, sg)) => (rl, Some(sg)),
            None => (self.gate.forward(xs_flat)?, None),
        };
        let (topk_weights, topk_ids) =
            router_softmax_topk(&router_logits, self.num_experts_per_tok, self.norm_topk_prob)?;
        Ok((topk_weights, topk_ids, precomputed_shexp_gate))
    }

    /// Zero-copy routing stage for CUDA graph capture: writes `topk_weights`, `topk_ids`, and
    /// `shexp_gate` directly into static caller buffers (eliminates 3 D2D memcpys per layer!).
    #[cfg(feature = "cuda")]
    pub(crate) fn route_and_shexp_gate_into(
        &self,
        xs_flat: &Tensor,
        topk_weights_dst: &Tensor,
        topk_ids_dst: &Tensor,
        shexp_gate_dst: &Tensor,
    ) -> Result<bool> {
        let (n_tokens, hidden_dim) = xs_flat.dims2()?;
        if !xs_flat.device().is_cuda() || n_tokens > 8 || !hidden_dim.is_multiple_of(8) {
            return Ok(false);
        }
        let (Some(wr), Some(ws)) = (self.gate.dense_weight(), self.shared_expert_gate.dense_weight())
        else {
            return Ok(false);
        };
        if wr.dtype() != xs_flat.dtype() || ws.dtype() != xs_flat.dtype() {
            return Ok(false);
        }
        let router_logits =
            naiwa_attn::qwen4_exp::router_and_shexp_gate_gemv_into(xs_flat, wr, ws, shexp_gate_dst)?;
        naiwa_attn::qwen4_exp::router_softmax_topk_into(
            &router_logits,
            self.num_experts_per_tok,
            self.norm_topk_prob,
            topk_weights_dst,
            topk_ids_dst,
        )?;
        Ok(true)
    }

    /// Run routed experts (overlapped with shared expert) and return raw `(routed, shared, gate)`
    /// so the caller can fuse `gated_add + mlp_hc.combine_into` into one CUDA kernel launch.
    #[cfg(feature = "cuda")]
    #[allow(dead_code)]
    pub(crate) fn forward_routed_and_shared_parts(
        &self,
        xs: &Tensor,
        xs_flat: &Tensor,
        topk_weights: Tensor,
        topk_ids: &Tensor,
        mut precomputed_shexp_gate: Option<Tensor>,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let block_start = std::time::Instant::now();
        let (b_size, seq_len, hidden_dim) = xs.dims3()?;
        let hook_start = std::time::Instant::now();
        let mut shared_pair: Option<(Tensor, Tensor)> = None;
        let y = self
            .experts
            .forward_with_side_raw(xs, topk_weights, topk_ids, &mut || {
                let gate_logits = match precomputed_shexp_gate.take() {
                    Some(sg) => sg,
                    None => self.shared_expert_gate.forward(xs_flat)?,
                };
                let shared_raw = self.shared_expert.forward(xs)?;
                shared_pair = Some((shared_raw, gate_logits));
                Ok(())
            })?
            .reshape((b_size, seq_len, hidden_dim))?;
        let hook_nanos = hook_start.elapsed().as_nanos() as usize;
        let block_nanos = block_start.elapsed().as_nanos() as usize;
        moe_block_probe(block_nanos, hook_nanos);
        let (shared_raw, gate_logits) = shared_pair.expect("forward_with_side invokes side closure");
        Ok((y, shared_raw, gate_logits))
    }

    /// Run routed experts (overlapped with shared expert) and fuse `routed + shared * sigmoid(gate)`.
    pub(crate) fn forward_routed_and_shared(
        &self,
        xs: &Tensor,
        xs_flat: &Tensor,
        topk_weights: Tensor,
        topk_ids: &Tensor,
        mut precomputed_shexp_gate: Option<Tensor>,
    ) -> Result<Tensor> {
        let block_start = std::time::Instant::now();
        let (b_size, seq_len, hidden_dim) = xs.dims3()?;
        let hook_start = std::time::Instant::now();
        let mut shared_pair: Option<(Tensor, Tensor)> = None;
        let use_fused_add = cfg!(feature = "cuda")
            && xs.device().is_cuda()
            && matches!(xs.dtype(), DType::BF16 | DType::F16 | DType::F32);
        let y = if use_fused_add {
            self.experts.forward_with_side_raw(xs, topk_weights, topk_ids, &mut || {
                let gate_logits = match precomputed_shexp_gate.take() {
                    Some(sg) => sg,
                    None => self.shared_expert_gate.forward(xs_flat)?,
                };
                let shared_raw = self.shared_expert.forward(xs)?;
                shared_pair = Some((shared_raw, gate_logits));
                Ok(())
            })?
        } else {
            self.experts.forward_with_side(xs, topk_weights, topk_ids, &mut || {
                let gate_logits = match precomputed_shexp_gate.take() {
                    Some(sg) => sg,
                    None => self.shared_expert_gate.forward(xs_flat)?,
                };
                let shared_raw = self.shared_expert.forward(xs)?;
                shared_pair = Some((shared_raw, gate_logits));
                Ok(())
            })?
        }
        .reshape((b_size, seq_len, hidden_dim))?;
        probe::boundary(&y, usize::MAX, "routed_end");
        let hook_nanos = hook_start.elapsed().as_nanos() as usize;
        let block_nanos = block_start.elapsed().as_nanos() as usize;
        moe_block_probe(block_nanos, hook_nanos);

        let (shared_raw, gate_logits) = shared_pair.expect("forward_with_side invokes side closure");
        #[cfg(feature = "cuda")]
        if use_fused_add {
            let out = naiwa_attn::qwen4_exp::gated_add(&y, &shared_raw, &gate_logits)?;
            probe::boundary(&out, usize::MAX, "shared_end");
            return Ok(out);
        }
        let shared_gate = candle_nn::ops::sigmoid(&gate_logits)?.reshape((b_size, seq_len, 1))?;
        let shared_out = shared_raw.broadcast_mul(&shared_gate)?;
        probe::boundary(&shared_out, usize::MAX, "shared_end");
        y + shared_out
    }

    pub(crate) fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (_b_size, _seq_len, hidden_dim) = xs.dims3()?;
        let xs_flat = xs.reshape(((), hidden_dim))?;
        let (topk_weights, topk_ids, precomputed_shexp_gate) =
            self.route_and_shexp_gate(&xs_flat)?;
        self.forward_routed_and_shared(
            xs,
            &xs_flat,
            topk_weights,
            &topk_ids,
            precomputed_shexp_gate,
        )
    }
}

/// F32 softmax + descending top-k selection with deterministic ascending-index tie-breaking
/// (+ optional renormalization).
/// Returns `(topk_weights: F32 [tokens, k], topk_ids: U32 [tokens, k])`.
pub(crate) fn router_softmax_topk(
    logits: &Tensor,
    top_k: usize,
    renormalize: bool,
) -> Result<(Tensor, Tensor)> {
    #[cfg(feature = "cuda")]
    if logits.device().is_cuda() {
        return naiwa_attn::qwen4_exp::router_softmax_topk(logits, top_k, renormalize);
    }
    let probs = candle_nn::ops::softmax_last_dim(&logits.to_dtype(DType::F32)?)?;
    let (rows, n_experts) = probs.dims2()?;
    let data = probs.flatten_all()?.to_vec1::<f32>()?;
    let mut out_vals = Vec::with_capacity(rows * top_k);
    let mut out_ids = Vec::with_capacity(rows * top_k);
    let mut scratch: Vec<(u32, f32)> = Vec::with_capacity(n_experts);
    for r in 0..rows {
        scratch.clear();
        let row = &data[r * n_experts..(r + 1) * n_experts];
        for (i, &v) in row.iter().enumerate() {
            scratch.push((i as u32, v));
        }
        scratch.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let sum: f32 = if renormalize {
            scratch[..top_k].iter().map(|(_, v)| *v).sum::<f32>().max(1e-30)
        } else {
            1.0
        };
        for &(id, v) in &scratch[..top_k] {
            out_ids.push(id);
            out_vals.push(v / sum);
        }
    }
    let vals = Tensor::from_vec(out_vals, (rows, top_k), logits.device())?;
    let ids = Tensor::from_vec(out_ids, (rows, top_k), logits.device())?;
    Ok((vals, ids))
}

fn moe_block_probe(block_nanos: usize, hook_nanos: usize) {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("MOE_DBG").is_some()) {
        return;
    }
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    static BLOCK_NS: AtomicUsize = AtomicUsize::new(0);
    static HOOK_NS: AtomicUsize = AtomicUsize::new(0);
    let n = CALLS.fetch_add(1, Relaxed) + 1;
    BLOCK_NS.fetch_add(block_nanos, Relaxed);
    HOOK_NS.fetch_add(hook_nanos, Relaxed);
    if n % 480 == 0 {
        let block = BLOCK_NS.load(Relaxed) as f64 / 1e6;
        let hook = HOOK_NS.load(Relaxed) as f64 / 1e6;
        eprintln!(
            "MoE probe: {n} calls, cumulative block {block:.1} ms (experts {hook:.1} ms), {:.3} ms/call block",
            block / n as f64 * 1000.0,
        );
    }
}
