//! Preload: publish this layer's activation for the next layer's advisory lookahead prediction.

use std::sync::Arc;
use candle_core::{DType, Device, Result, Tensor};
use tracing::debug;

use crate::memory::CachedLayer;
use crate::{stats, task};

pub(crate) struct Preload;

impl Preload {
    pub(crate) fn submit(layer: &Arc<CachedLayer>, x2d: &Tensor, rows: usize, hidden: usize) -> Result<()> {
        let Some(next) = layer.layers().get(layer.layer() + 1).filter(|n| n.router().is_some() && layer.lookahead()) else {
            return Ok(());
        };
        let run = |next: Arc<CachedLayer>, v: Vec<f32>, r: usize| {
            let x = Tensor::from_vec(v, (r, next.hidden()), &Device::Cpu);
            if let Err(e) = x.and_then(|x| next.prefetch_predicted(&x)) {
                debug!("expert cache: layer {} lookahead failed: {e}", next.layer());
            }
        };
        let spawn = |job: task::Task| if !task::spawn_idle(job) { stats::record_cache_lookahead_dropped(); };
        if layer.slot_device().is_cuda() {
            if let Some(chan) = layer.lookahead_chan() {
                let n = rows * hidden;
                if n <= chan.capacity() {
                    if let Some((bell, seq)) = chan.publish(x2d, n)? {
                        spawn(Box::new(move || if let Some(v) = bell.read(seq, n) { run(next, v, rows); }));
                    }
                }
                return Ok(());
            }
        }
        let v = x2d.to_device(&Device::Cpu)?.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let r = v.len() / next.hidden().max(1);
        spawn(Box::new(move || run(next, v, r)));
        Ok(())
    }
}
