//! Layer 3 (`pipeline::moe`): mutually-exclusive MoE Decode and Prefill execution regimes.

pub(crate) mod decode;
mod observer;
pub mod prefill;
pub(crate) mod provider;
pub(crate) mod stages;

use std::sync::Arc;
use candle_core::{DType, Device, Tensor};
use naiwa_quant::{Activation, MoEExperts, RoutedExperts};

use crate::memory::expert::fused_decode;
use crate::memory::host_weights::PinnedStack;
use crate::memory::slab::Slab;
use crate::memory::CachedLayer;

const FUSED_MAX_TOKENS: usize = 16;

pub use provider::GpuCacheMoeProvider;

#[inline]
pub(super) fn mib(bytes: usize) -> f64 { bytes as f64 / (1u64 << 20) as f64 }

pub(crate) struct CachedExperts {
    pub(crate) layer: Arc<CachedLayer>,
    pub(crate) prefill: Option<Arc<prefill::PrefillStream>>,
}

impl CachedExperts {
    fn forward_inner(
        &self,
        xs: &Tensor,
        topk_weights: Tensor,
        topk_ids: &Tensor,
        side: Option<&mut dyn FnMut() -> candle_core::Result<()>>,
        keep_f32: bool,
    ) -> candle_core::Result<Tensor> {
        let layer = &self.layer;
        let (batch, seq, hidden_dim) = xs.dims3()?;
        crate::dbg_note("moe_forward", &format!("layer {}: batch {batch} seq {seq}", layer.weights.layer));
        debug_assert_eq!(hidden_dim, layer.weights.hidden);
        let (num_tokens, threshold) = (batch * seq, crate::config::runtime().prefill_threshold);

        if layer.weights.layer == 0 && crate::config::diag().layer_dbg {
            eprintln!(
                "LAYER_DBG rows={num_tokens} prefill_threshold={threshold} slab_borrowed={} prefill_engine={}",
                layer.cache.borrow_gate.borrowed(), self.prefill.is_some(),
            );
        }
        if num_tokens > threshold {
            // Only accumulate prefill routing counts when `spawn_fill` is active (non-borrowing).
            // During borrowing `--prefill-stream`, adding thousands of prompt tokens into
            // `hit_counts` locks out decode-time LFU promotion and disables cold single-row CPU
            // absorption (`max_hits < 3`) for the remainder of the session.
            if !Slab::borrowing() {
                let ids_vec = topk_ids.flatten_all()?.to_vec1::<u32>()?;
                {
                    let mut st = layer.cache.state.lock().unwrap();
                    for &id in &ids_vec { st.hit_counts[id as usize] += 1; }
                }
                if !crate::config::runtime().no_prefill_fill {
                    if let Some(next) = layer.cache.layers.get(layer.weights.layer + 1) { next.spawn_fill(); }
                    layer.spawn_fill();
                }
            }
            let out = if let Some(ps) = &self.prefill {
                if let Some(out) = ps.forward(layer.weights.layer, xs, &topk_weights, topk_ids)? {
                    out
                } else {
                    layer.weights.cpu
                        .forward(&xs.to_device(&Device::Cpu)?, topk_weights.to_device(&Device::Cpu)?, &topk_ids.to_device(&Device::Cpu)?)?
                        .to_device(&layer.weights.slot_device)?
                }
            } else {
                layer.weights.cpu
                    .forward(&xs.to_device(&Device::Cpu)?, topk_weights.to_device(&Device::Cpu)?, &topk_ids.to_device(&Device::Cpu)?)?
                    .to_device(&layer.weights.slot_device)?
            };
            if let Some(run_side) = side {
                run_side()?;
            }
            return Ok(out);
        }

        layer.cache.borrow_gate.set_borrowed(false);
        if layer.weights.layer == 0 {
            crate::task::quiesce_idle(false);
            if layer.cache.layers.refill_lent() > 0 {
                crate::dbg_note("prefill_borrow", "the loan was given back");
            }
        }
        decode::forward(layer, xs, &topk_weights, topk_ids, layer.weights.act, side, keep_f32)
    }
}

impl RoutedExperts for CachedExperts {
    fn forward(&self, xs: &Tensor, topk_weights: Tensor, topk_ids: &Tensor) -> candle_core::Result<Tensor> {
        self.forward_inner(xs, topk_weights, topk_ids, None, false)
    }

    fn forward_with_side(
        &self,
        xs: &Tensor,
        topk_weights: Tensor,
        topk_ids: &Tensor,
        side: &mut dyn FnMut() -> candle_core::Result<()>,
    ) -> candle_core::Result<Tensor> {
        self.forward_inner(xs, topk_weights, topk_ids, Some(side), false)
    }

    fn forward_with_side_raw(
        &self,
        xs: &Tensor,
        topk_weights: Tensor,
        topk_ids: &Tensor,
        side: &mut dyn FnMut() -> candle_core::Result<()>,
    ) -> candle_core::Result<Tensor> {
        self.forward_inner(xs, topk_weights, topk_ids, Some(side), true)
    }

    fn forward_raw(
        &self,
        xs: &Tensor,
        topk_weights: Tensor,
        topk_ids: &Tensor,
    ) -> candle_core::Result<Tensor> {
        self.forward_inner(xs, topk_weights, topk_ids, None, true)
    }

    fn record_route_doorbell(
        &self,
        topk_ids: &Tensor,
        topk_weights: &Tensor,
        x2d: &Tensor,
    ) -> candle_core::Result<bool> {
        let rows = topk_ids.dim(0)?;
        let n = rows * self.layer.top_k();
        if !topk_ids.device().is_cuda() || n == 0 {
            return Ok(false);
        }
        let db = self.layer.state().lock().unwrap().doorbell.clone();
        let Some(db) = db else {
            return Ok(false);
        };
        let _ = db.publish(topk_ids, topk_weights, Some(x2d), n)?;
        Ok(true)
    }

    fn begin_prepublished_route(
        &self,
        topk_ids: &Tensor,
        topk_weights: &Tensor,
        x2d: &Tensor,
        rows: usize,
    ) {
        let n = rows * self.layer.top_k();
        let db = self.layer.state().lock().unwrap().doorbell.clone();
        if let Some(db) = db {
            if let Some(pub_state) = db.arm_prepublished(topk_ids, topk_weights, Some(x2d), n) {
                self.layer.set_prepublished_route((db, pub_state, n));
            }
        }
    }
}

pub(crate) struct CpuExperts {
    _pinned: Vec<PinnedStack>,
    experts: Arc<MoEExperts>,
    act: Activation,
    layer_device: Device,
    layer: usize,
    prefill: Option<Arc<prefill::PrefillStream>>,
}

impl CpuExperts {
    pub(crate) fn new(
        experts: MoEExperts, act: Activation, layer_device: Device, layer: usize,
        prefill: Option<Arc<prefill::PrefillStream>>, pinned: Vec<PinnedStack>,
    ) -> Self {
        Self { _pinned: pinned, experts: Arc::new(experts), act, layer_device, layer, prefill }
    }
}

impl RoutedExperts for CpuExperts {
    fn forward(&self, xs: &Tensor, topk_weights: Tensor, topk_ids: &Tensor) -> candle_core::Result<Tensor> {
        if let Some(ps) = &self.prefill {
            if let Some(ys) = ps.forward(self.layer, xs, &topk_weights, topk_ids)? { return Ok(ys); }
        }
        let (xs_cpu, weights_cpu, ids_cpu) = (xs.to_device(&Device::Cpu)?, topk_weights.to_device(&Device::Cpu)?, topk_ids.to_device(&Device::Cpu)?);
        let (batch, seq, hidden) = xs.dims3()?;
        let tokens = batch * seq;
        if tokens > FUSED_MAX_TOKENS {
            return self.experts.forward(&xs_cpu, weights_cpu, &ids_cpu)?.to_device(&self.layer_device);
        }
        let (experts, act) = (Arc::clone(&self.experts), self.act);
        let run = move || -> candle_core::Result<Vec<f32>> {
            let x = xs_cpu.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let ids = ids_cpu.to_dtype(DType::U32)?.flatten_all()?.to_vec1::<u32>()?;
            let ws = weights_cpu.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            if let Some(ys) = fused_decode(&experts, act, &x, &ids, &ws, ids.len() / tokens)? { return Ok(ys); }
            experts.forward(&xs_cpu, weights_cpu, &ids_cpu)?.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()
        };
        if seq == 1 && self.layer_device.is_cuda() {
            let ys = crate::task::submit_result(&self.layer_device, (batch, hidden), None, run)?.upload()?;
            return ys.reshape((batch, seq, hidden))?.to_dtype(xs.dtype());
        }
        Tensor::from_vec(run()?, (batch, seq, hidden), &Device::Cpu)?.to_dtype(xs.dtype())?.to_device(&self.layer_device)
    }
}
