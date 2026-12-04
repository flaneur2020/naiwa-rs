//! Preload: publish this layer's activation for the next layer's advisory lookahead prediction.
//!
//! Thread scheduling, idle-gap gating, backpressure, and prefill quiescing are delegated to
//! [`crate::task`] (`spawn_idle` / `quiesce_idle`).

use std::sync::Arc;

use candle_core::{DType, Device, Result, Tensor};
use tracing::debug;

use crate::memory::CachedLayer;
use crate::{stats, task};

pub(crate) struct Preload;

impl Preload {
    pub(crate) fn submit(
        layer: &Arc<CachedLayer>,
        x2d: &Tensor,
        rows: usize,
        hidden: usize,
    ) -> Result<()> {
        let Some(next) = layer.layers().get(layer.layer() + 1) else {
            return Ok(());
        };
        if next.router().is_none() || !layer.lookahead() {
            return Ok(());
        }

        if !layer.slot_device().is_cuda() {
            // Non-CUDA slot device: cheap host copy, same idle-gap job shape.
            let x = x2d.to_device(&Device::Cpu)?.to_dtype(DType::F32)?;
            let x = x.flatten_all()?.to_vec1::<f32>()?;
            schedule_prediction(Box::new(move || {
                let r = x.len() / next.hidden().max(1);
                let x = Tensor::from_vec(x, (r, next.hidden()), &Device::Cpu);
                if let Err(e) = x.and_then(|x| next.prefetch_predicted(&x)) {
                    debug!(
                        "expert cache: layer {} lookahead failed: {e}",
                        next.layer()
                    );
                }
            }));
        } else if let Some(chan) = layer.lookahead_chan() {
            let n = rows * hidden;
            // Advisory: skip prompt-chunk tails wider than the mapped verify window.
            if n <= chan.max_n() {
                if let Some((bell, last_seq)) = chan.publish_activation(x2d, n)? {
                    schedule_prediction(Box::new(move || {
                        if let Some(v) = bell.read_activation(last_seq, n) {
                            let x = Tensor::from_vec(v, (rows, next.hidden()), &Device::Cpu);
                            if let Err(e) = x.and_then(|x| next.prefetch_predicted(&x)) {
                                debug!(
                                    "expert cache: layer {} lookahead failed: {e}",
                                    next.layer()
                                );
                            }
                        }
                    }));
                }
            }
        } else {
            // CUDA without mapped activation doorbell: fallback to host copy on token thread.
            let x_clone = x2d.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            schedule_prediction(Box::new(move || {
                let x = Tensor::from_vec(x_clone, (rows, next.hidden()), &Device::Cpu);
                if let Err(e) = x.and_then(|x| next.prefetch_predicted(&x)) {
                    debug!(
                        "expert cache: layer {} lookahead failed: {e}",
                        next.layer()
                    );
                }
            }));
        }

        Ok(())
    }
}

#[inline]
fn schedule_prediction(job: task::Task) {
    if !task::spawn_idle(job) {
        stats::record_cache_lookahead_dropped();
    }
}
