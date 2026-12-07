//! Route: top-k doorbell read and hit/miss split.

use std::sync::Arc;
use candle_core::{DType, Result, Tensor};

use crate::memory::CachedLayer;
use crate::transport::{HostAct, TopkDoorbell, TopkPublish};
use super::Hit;

pub(crate) struct RoutePlan {
    pub resident: Vec<Vec<Hit>>,
    pub staged: Vec<Vec<Hit>>,
    pub misses: Vec<Vec<(u32, f32)>>,
    pub host_x: Option<HostAct>,
    pub work_trace: Option<serde_json::Value>,
}

pub(crate) struct PendingRoute {
    pub(crate) db: Arc<TopkDoorbell>,
    pub(crate) pub_state: TopkPublish,
    pub(crate) n: usize,
}

pub(crate) struct Route;

impl Route {
    /// Enqueue the stream-ordered GPU→CPU top-k doorbell write (plus optional activation piggyback)
    /// without blocking the host. Allows the caller to queue independent GPU work (e.g. shared
    /// expert) right behind the doorbell before calling [`Self::finish`].
    pub(crate) fn publish(
        layer: &CachedLayer,
        topk_ids: &Tensor,
        topk_weights: &Tensor,
        x2d: Option<&Tensor>,
        rows: usize,
    ) -> Result<Option<PendingRoute>> {
        let n = rows * layer.top_k();
        if !topk_ids.device().is_cuda() || n == 0 {
            return Ok(None);
        }
        let db = layer.state().lock().unwrap().doorbell.clone();
        let Some(db) = db else {
            return Ok(None);
        };
        let pub_state = db.publish(topk_ids, topk_weights, x2d, n)?;
        Ok(Some(PendingRoute { db, pub_state, n }))
    }

    pub(crate) fn finish(
        layer: &CachedLayer,
        topk_ids: &Tensor,
        topk_weights: &Tensor,
        rows: usize,
        pending: Option<PendingRoute>,
    ) -> Result<RoutePlan> {
        let top_k = layer.top_k();
        let n = rows * top_k;
        let (ids_flat, weights_flat, x_bell): (
            Vec<u32>,
            Vec<f32>,
            Option<(Arc<TopkDoorbell>, (usize, DType, usize))>,
        ) = if let Some(p) = pending {
            let (ids, ws, x_meta) = p.db.wait_and_read(p.pub_state, p.n)?;
            if ids.iter().any(|&id| id as usize >= layer.num_experts()) {
                let bad: Vec<u32> = ids.iter().copied().filter(|id| *id as usize >= layer.num_experts()).take(8).collect();
                candle_core::bail!(
                    "doorbell garbage: layer {} n {} rows {} top_k {} ids_shape {:?} bad_ids {:x?}",
                    layer.layer(), n, rows, top_k, topk_ids.shape(), bad
                );
            }
            (ids, ws, x_meta.map(|m| (p.db, m)))
        } else {
            (
                topk_ids.reshape((n,))?.to_vec1::<u32>()?,
                topk_weights.reshape((n,))?.to_dtype(DType::F32)?.to_vec1::<f32>()?,
                None,
            )
        };

        let mut resident: Vec<Vec<Hit>> = (0..rows).map(|_| Vec::with_capacity(top_k)).collect();
        let staged: Vec<Vec<Hit>> = (0..rows).map(|_| Vec::new()).collect();
        let mut misses: Vec<Vec<(u32, f32)>> = (0..rows).map(|_| Vec::new()).collect();
        let mut work_trace = None;
        {
            let mut st = layer.state().lock().unwrap();
            st.tick += 1;
            let tick = st.tick;
            // TinyLFU exponential aging: halve hit_counts every 128 decode steps (~600 tokens)
            // so phase transitions (e.g. `<think>` prose -> codegen, or switching files/languages
            // after long multi-thousand-token turns) never suffer stale-frequency LFU lock-out.
            if tick.is_multiple_of(128) {
                for c in &mut st.hit_counts {
                    *c >>= 1;
                }
            }
            if crate::config::diag().work_trace {
                let ids_rows: Vec<Vec<u32>> = ids_flat.chunks(top_k).map(<[u32]>::to_vec).collect();
                let weight_rows: Vec<Vec<f32>> = weights_flat.chunks(top_k).map(<[f32]>::to_vec).collect();
                let residency: Vec<_> = st.slots.iter().enumerate().filter(|(_, s)| s.buf.is_some()).filter_map(|(slot, s)| s.expert.map(|id| (slot, id))).collect();
                work_trace = Some(serde_json::json!({
                    "schema": 1, "layer": layer.layer(), "tick": tick, "rows": rows, "ids": ids_rows,
                    "weight_bits": weight_rows.iter().map(|r| r.iter().map(|w| w.to_bits()).collect::<Vec<_>>()).collect::<Vec<_>>(),
                    "residency": residency,
                }));
            }
            if crate::config::diag().cpu_layer_trace || crate::config::diag().route_ids {
                use std::sync::atomic::{AtomicU64, Ordering};
                static SEQ: AtomicU64 = AtomicU64::new(0);
                let seq = SEQ.fetch_add(1, Ordering::Relaxed);
                let ids_rows: Vec<Vec<u32>> = ids_flat.chunks(top_k).map(<[u32]>::to_vec).collect();
                let res_ids: Vec<_> = st.slots.iter().filter(|s| s.buf.is_some()).filter_map(|s| s.expert).collect();
                eprintln!("ROUTE_IDS seq={seq} layer={} rows={} ids={:?} resident={:?}", layer.layer(), rows, ids_rows, res_ids);
            }
            // Build a fast O(1) stack LUT (avoids 24x linear scans over 120 slots per layer!).
            let n_exp = layer.num_experts();
            if n_exp <= 512 {
                let mut lut = [-1i16; 512];
                for (slot, s) in st.slots.iter().enumerate() {
                    if let (Some(e), Some(_)) = (s.expert, &s.buf) {
                        if e < 512 {
                            lut[e] = slot as i16;
                        }
                    }
                }
                for t in 0..rows {
                    let base = t * top_k;
                    for j in 0..top_k {
                        let id = ids_flat[base + j];
                        let w = weights_flat[base + j];
                        st.hit_counts[id as usize] += 1;
                        let slot_i = lut[id as usize];
                        if slot_i >= 0 {
                            let slot = slot_i as usize;
                            let buf = parking_lot::RwLock::read_arc_recursive(st.slots[slot].buf.as_ref().unwrap());
                            st.slots[slot].last_use = tick;
                            crate::stats::schedule::detail(layer.layer(), tick, "resident_use", 0, Some(id as usize), Some(slot));
                            resident[t].push((buf, slot, w));
                        } else {
                            misses[t].push((id, w));
                        }
                    }
                }
            } else {
                for t in 0..rows {
                    let base = t * top_k;
                    for j in 0..top_k {
                        let id = ids_flat[base + j];
                        let w = weights_flat[base + j];
                        st.hit_counts[id as usize] += 1;
                        if let Some(slot) = st.slots.iter().position(|s| s.expert == Some(id as usize) && s.buf.is_some()) {
                            let buf = parking_lot::RwLock::read_arc_recursive(st.slots[slot].buf.as_ref().unwrap());
                            st.slots[slot].last_use = tick;
                            crate::stats::schedule::detail(layer.layer(), tick, "resident_use", 0, Some(id as usize), Some(slot));
                            resident[t].push((buf, slot, w));
                        } else {
                            misses[t].push((id, w));
                        }
                    }
                }
            }
        }

        #[cfg(feature = "cuda")]
        if crate::config::runtime().gpu_only_experts {
            let full = { let st = layer.state().lock().unwrap(); st.slots[..st.usable].iter().all(|s| s.expert.is_some()) };
            if full { misses.iter_mut().for_each(Vec::clear); }
        }

        let host_x = if misses.iter().all(Vec::is_empty) {
            None
        } else {
            x_bell.map(|(db, meta)| db.read_x(meta))
        };

        Ok(RoutePlan { resident, staged, misses, host_x, work_trace })
    }
}
