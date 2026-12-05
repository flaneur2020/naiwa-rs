//! Linear decode pipeline for one MoE layer:
//! `Preload` → `Route` → `DmaMiss` + `CpuMiss` → resident `Gpu` → staged `Gpu` + promote → combine.

use std::sync::Arc;

use candle_core::Tensor;
use naiwa_quant::Activation;

use super::observer::DecodeObserver;
use super::stages::{CpuMiss, CpuPending, DmaMiss, Gpu, Hit, Preload, Route};
use crate::memory::CachedLayer;

/// Submit GPU expert compute for `hits`, record a read fence on every `SlotBuf`, and drop `hits`
/// only after fencing.
#[inline]
fn run_and_fence_gpu(
    layer: &CachedLayer,
    hits: Vec<Vec<Hit>>,
    x2d: &Tensor,
    act: Activation,
    x_q8_ready: &mut bool,
) -> candle_core::Result<Tensor> {
    let out = Gpu::submit(layer, &hits, x2d, act, x_q8_ready);
    let fenced = match layer.dma() {
        Some(dma) => dma.mark(crate::transport::DmaLane::Compute).map(|done| {
            for (buf, _, _) in hits.iter().flatten() {
                *buf.read_done.lock() = Some(done.clone());
            }
        }),
        None => Ok(()),
    };
    if fenced.is_err() {
        let _ = layer.slot_device().synchronize();
    }
    drop(hits);
    let out = out?;
    fenced?;
    Ok(out)
}

pub(crate) fn forward(
    layer: &Arc<CachedLayer>,
    xs: &Tensor,
    topk_weights: &Tensor,
    topk_ids: &Tensor,
    act: Activation,
    side: Option<&mut dyn FnMut() -> candle_core::Result<()>>,
    keep_f32: bool,
) -> candle_core::Result<Tensor> {
    let (batch, seq, hidden) = xs.dims3()?;
    let rows = batch * seq;
    let x2d = xs.reshape((rows, hidden))?;
    let mut obs = DecodeObserver::begin(layer, &x2d, rows);

    Preload::submit(layer, &x2d, rows, hidden)?;

    let pending_route = Route::publish(layer, topk_ids, topk_weights, Some(&x2d), rows)?;
    // Queue independent GPU side work (e.g. shared expert) right behind the async doorbell write
    // so the GPU stays busy while the host spins on the doorbell, routes, and launches DMA/CPU.
    if let Some(run_side) = side {
        run_side()?;
    }
    let mut plan = Route::finish(layer, topk_ids, topk_weights, rows, pending_route)?;
    obs.on_route(layer, &plan)?;

    let route_ready = obs.route_ready();
    let mut host_x = plan.host_x.take();
    let mut cpu_early: Option<Option<CpuPending>> = None;
    let staged_candidates = if !layer.staging_enabled() {
        Vec::new()
    } else if crate::config::runtime().cpu_before_dma {
        DmaMiss::submit(layer, &mut plan, Some(&mut |misses, chosen| {
            let cpu_misses: Vec<Vec<(u32, f32)>> = misses.iter()
                .map(|r| r.iter().copied().filter(|(id, _)| !chosen.contains(id)).collect())
                .collect();
            cpu_early = Some(CpuMiss::submit(layer, &cpu_misses, &x2d, host_x.take(), rows, route_ready)?);
            Ok(())
        }))?
    } else {
        DmaMiss::submit(layer, &mut plan, None)?
    };
    obs.on_dma_enqueued(&mut plan)?;

    let cpu = match cpu_early {
        Some(pending) => pending,
        None => CpuMiss::submit(layer, &plan.misses, &x2d, host_x.take(), rows, route_ready)?,
    };
    obs.on_cpu_submitted();

    #[cfg(feature = "cuda")]
    layer.wait_preload()?;
    obs.gpu_mark("preload_ready");

    #[cfg(feature = "cuda")]
    let split = layer.staging_enabled();
    #[cfg(not(feature = "cuda"))]
    let split = false;

    let mut x_q8_ready = false;
    let resident_out = split.then(|| run_and_fence_gpu(layer, std::mem::take(&mut plan.resident), &x2d, act, &mut x_q8_ready)).transpose()?;
    obs.gpu_mark("resident_end");
    #[cfg(feature = "cuda")]
    layer.wait_staging()?;
    obs.gpu_mark("staging_ready");

    let gpu_out = if let Some(resident_out) = resident_out {
        let staged_out = (!plan.staged.iter().all(Vec::is_empty))
            .then(|| run_and_fence_gpu(layer, plan.staged, &x2d, act, &mut x_q8_ready))
            .transpose()?;
        obs.gpu_mark("staged_end");
        #[cfg(feature = "cuda")]
        if !staged_candidates.is_empty() {
            if let Err(e) = layer.promote_staged(staged_candidates) { tracing::warn!("promote_on_stage: {e}"); }
        }
        #[cfg(not(feature = "cuda"))]
        drop(staged_candidates);
        match staged_out { Some(s) => (resident_out + s)?, None => resident_out }
    } else {
        drop((staged_candidates, plan.staged));
        let out = run_and_fence_gpu(layer, plan.resident, &x2d, act, &mut x_q8_ready)?;
        obs.gpu_mark("staged_end");
        out
    };

    obs.gpu_mark("promotion_end");
    let cpu_out = cpu.map(|p| p.upload()).transpose();
    obs.gpu_mark("cpu_ready");
    let sum = match cpu_out? { None => gpu_out, Some(c) => (gpu_out + c)? };
    let out = if keep_f32 {
        sum.reshape((batch, seq, hidden))?
    } else {
        sum.to_dtype(xs.dtype())?.reshape((batch, seq, hidden))?
    };
    obs.gpu_mark("combine_end");
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::{LayerCache, LayerState, LayerTransport, LayerWeights, Slot};
    use candle_core::quantized::{GgmlDType, QTensor};
    use candle_core::Device;
    use naiwa_quant::MoEExperts;
    use std::sync::atomic::AtomicBool;
    use std::sync::{Arc, Mutex};

    fn assert_split_matches_cpu<const R: usize>(ids: &[[u32; 2]; R], ws: &[[f32; 2]; R], label: &str) {
        let (e, slots, hidden, inter) = (8, 4, 64, 32);
        let q = |n: usize, k: usize, seed: f32| {
            let data: Vec<f32> = (0..e * n * k).map(|i| ((i as f32 * 0.37 + seed).sin()) * 0.5).collect();
            Arc::new(QTensor::quantize(&Tensor::from_vec(data, (e, n, k), &Device::Cpu).unwrap(), GgmlDType::Q8_0).unwrap())
        };
        let cpu = MoEExperts::from_qtensors(q(inter, hidden, 0.1), q(inter, hidden, 0.7), q(hidden, inter, 1.3), e, 2, Activation::Silu);
        let layer = Arc::new(CachedLayer {
            weights: LayerWeights { _pinned: Vec::new(), cpu, slot_device: Device::Cpu, layer: 0, hidden, num_experts: e, top_k: 2, act: Activation::Silu, router: None },
            cache: LayerCache {
                state: Mutex::new(LayerState { doorbell: None, slots: (0..slots).map(|_| Slot::empty()).collect(), hit_counts: vec![0; e], tick: 0, usable: slots }),
                layers: Arc::default(), borrow_gate: Arc::default(), filling: AtomicBool::new(false),
            },
            transport: LayerTransport { dma: None, staging: Arc::default(), staging_enabled: false, staging_done: parking_lot::Mutex::new(None), preload: parking_lot::Mutex::new(None), lookahead_chan: None, pcie_frac: 0.0, lookahead_swaps: 2, lookahead: true },
        });
        for ex in [0, 2] {
            assert!(layer.admit(ex, true).unwrap().is_some());
        }
        let xs = Tensor::from_vec((0..R * hidden).map(|i| (i as f32 * 0.11).cos()).collect(), (1, R, hidden), &Device::Cpu).unwrap();
        let (ids_t, ws_t) = (Tensor::new(ids, &Device::Cpu).unwrap(), Tensor::new(ws, &Device::Cpu).unwrap());
        let got = forward(&layer, &xs, &ws_t, &ids_t, Activation::Silu, None, false).unwrap();
        let want = layer.cpu().forward(&xs, ws_t, &ids_t).unwrap();
        assert_eq!(got.dims(), want.dims());
        let diff = (got - want).unwrap().abs().unwrap().flatten_all().unwrap().max(0).unwrap().to_scalar::<f32>().unwrap();
        assert!(diff < 2e-2, "{label} diverges by {diff}");
    }

    #[test]
    fn decode_split_matches_running_every_expert_on_the_cpu() {
        assert_split_matches_cpu(&[[0, 3]], &[[0.6, 0.4]], "hit/miss split");
    }

    #[test]
    fn verify_rows_split_matches_running_every_expert_on_the_cpu() {
        assert_split_matches_cpu(&[[0, 3], [2, 0], [3, 5]], &[[0.6, 0.4], [0.7, 0.3], [0.5, 0.5]], "verify-row split");
    }
}
