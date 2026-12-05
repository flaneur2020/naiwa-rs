//! CPU miss experts: fused decode, CPU executor submission, and result doorbell upload.

use std::sync::Arc;
use std::time::Instant;
use candle_core::{DType, Device, Result, Tensor};

use crate::memory::expert::fused_decode;
use crate::memory::CachedLayer;
use crate::task::{self, PendingTensor};
use crate::transport::HostAct;
use super::pack_padded_rows;

pub(crate) struct CpuPending {
    inner: PendingTensor,
    timeline: Option<(Instant, usize, u64)>,
}

impl CpuPending {
    pub(crate) fn upload(self) -> Result<Tensor> {
        if let Some((origin, layer, tick)) = self.timeline {
            eprintln!("CPU_UPLOAD layer={layer} tick={tick} host_enqueue_us={}", origin.elapsed().as_micros());
        }
        self.inner.upload()
    }
}

pub(crate) struct CpuMiss;

impl CpuMiss {
    pub(crate) fn submit(
        layer: &Arc<CachedLayer>,
        misses: &[Vec<(u32, f32)>],
        x2d: &Tensor,
        host_x: Option<HostAct>,
        rows: usize,
        route_ready: Option<Instant>,
    ) -> Result<Option<CpuPending>> {
        if misses.iter().all(Vec::is_empty) { return Ok(None); }
        let sched_on = crate::stats::schedule::enabled();
        let sched_tick = if sched_on { layer.state().lock().unwrap().tick } else { 0 };
        let sched_layer = layer.layer();
        let timeline = route_ready.map(|origin| (origin, sched_layer, layer.state().lock().unwrap().tick));
        let us = |t: Option<Instant>| t.map_or(0, |o| o.elapsed().as_micros());
        let enter_us = us(route_ready);

        let (ids, ws, width) = pack_padded_rows(misses);
        let copy_begin_us = us(route_ready);
        let xs_cpu = if host_x.is_some() {
            None
        } else {
            Some(x2d.unsqueeze(0)?.to_device(&Device::Cpu)?)
        };
        crate::stats::schedule::event(sched_layer, sched_tick, "cpu_submit");
        let submit_us = us(route_ready);

        let (n, this) = (rows * layer.hidden(), Arc::clone(layer));
        let job = move || {
            crate::stats::schedule::event(sched_layer, sched_tick, "cpu_worker");
            let worker_us = route_ready.map_or(0, |o| o.elapsed().as_micros());
            let x = match host_x {
                Some(h) => h.into_f32_vec(),
                None => xs_cpu
                    .expect("xs_cpu populated when host_x is None")
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?,
            };
            let started = crate::config::diag().cpu_layer_trace.then(Instant::now);
            let result = fused_decode(this.cpu(), this.act(), &x, &ids, &ws, width)?;
            if let Some(started) = started {
                let elapsed_us = started.elapsed().as_micros();
                let active: Vec<_> = ids.iter().zip(&ws).filter(|(_, w)| **w != 0.0).map(|(&id, _)| id).collect();
                let mut distinct = active.clone();
                distinct.sort_unstable();
                distinct.dedup();
                let dtype = this.cpu().expert_qtensors().map(|(g, _, _)| g.dtype());
                eprintln!("CPU_IDS layer={} rows={} ids={active:?}", this.layer(), rows);
                eprintln!("CPU_LAYER layer={} rows={} pairs={} experts={} us={elapsed_us} dtype={dtype:?} fused={}", this.layer(), rows, active.len(), distinct.len(), result.is_some());
            }
            if let Some((origin, layer, tick)) = timeline {
                let wbits: Vec<_> = ws.iter().map(|w| w.to_bits()).collect();
                eprintln!(
                    "CPU_TASK layer={layer} tick={tick} rows={rows} enter_us={enter_us} copy_begin_us={copy_begin_us} \
                     submit_us={submit_us} worker_us={worker_us} compute_return_us={} fused={} ids={ids:?} weights={wbits:?}",
                    origin.elapsed().as_micros(), result.is_some()
                );
            }
            if let Some(ys) = result {
                crate::stats::schedule::event(sched_layer, sched_tick, "cpu_compute_return");
                return Ok(ys);
            }
            let (xs_t, w_t, ids_t) = (
                Tensor::from_vec(x, (1, rows, n / rows.max(1)), &Device::Cpu)?,
                Tensor::from_vec(ws, (rows, width), &Device::Cpu)?,
                Tensor::from_vec(ids, (rows, width), &Device::Cpu)?,
            );
            this.cpu().forward(&xs_t, w_t, &ids_t)?.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()
        };
        let pending = task::submit_result(layer.slot_device(), (rows, layer.hidden()), sched_on.then_some((sched_layer, sched_tick)), job)?;
        Ok(Some(CpuPending { inner: pending, timeline }))
    }
}
