//! DMA miss: stage misses into the PCIe staging ring and record its completion event.

use std::collections::HashMap;
use std::sync::Arc;

use crate::memory::{
    expert_range, staging_key, staging_ring_slots, streamed_misses_ranked, CachedLayer, SlotData,
    SlotHandle, SlotRead, STAGING_RING_FIRST,
};
use crate::stats;
use crate::transport::{DmaEngine, DmaLane};
use super::{Hit, RoutePlan};

pub(crate) type BeforeDmaHook<'a> = &'a mut dyn FnMut(&[Vec<(u32, f32)>], &[u32]) -> candle_core::Result<()>;

pub(crate) struct DmaMiss;

impl DmaMiss {
    /// Pure CPU selection of which distinct miss expert IDs to stage over PCIe (`< 0.5 us`),
    /// allowing `decode.rs` to dispatch `CpuMiss` and launch `resident` GPU MoE BEFORE paying
    /// host `cuMemcpyHtoDAsync` driver overhead.
    pub(crate) fn choose(layer: &CachedLayer, misses: &[Vec<(u32, f32)>]) -> Vec<u32> {
        if misses.iter().all(Vec::is_empty) || !layer.staging_enabled() || layer.dma().is_none() {
            return Vec::new();
        }
        let st = layer.state().lock().unwrap();
        streamed_misses_ranked(misses, &st.hit_counts, layer.pcie_frac(), staging_ring_slots())
    }

    /// Enqueue PCIe H2D staging for pre-selected `chosen` expert IDs and record `staging_done`.
    pub(crate) fn enqueue(
        layer: &Arc<CachedLayer>,
        plan: &mut RoutePlan,
        chosen: Vec<u32>,
    ) -> candle_core::Result<Vec<(u32, SlotRead)>> {
        if chosen.is_empty() {
            return Ok(Vec::new());
        }
        let Some(dma) = layer.dma().filter(|_| layer.staging_enabled()) else {
            return Ok(Vec::new());
        };
        let staged = stage_chosen(layer, dma, &mut plan.misses, &mut plan.staged, chosen)?;
        if !staged.is_empty() || !plan.staged.iter().all(Vec::is_empty) {
            layer.set_staging_done(dma.mark(DmaLane::Copy)?);
        }
        Ok(staged)
    }

    #[allow(dead_code)]
    pub(crate) fn submit(
        layer: &Arc<CachedLayer>,
        plan: &mut RoutePlan,
        before_dma: Option<BeforeDmaHook<'_>>,
    ) -> candle_core::Result<Vec<(u32, SlotRead)>> {
        if plan.misses.iter().all(Vec::is_empty) {
            return Ok(Vec::new());
        }
        let Some(dma) = layer.dma().filter(|_| layer.staging_enabled()) else { return Ok(Vec::new()) };
        let chosen = Self::choose(layer, &plan.misses);
        if let Some(hook) = before_dma { hook(&plan.misses, &chosen)?; }
        let staged = stage_chosen(layer, dma, &mut plan.misses, &mut plan.staged, chosen)?;
        if !staged.is_empty() || !plan.staged.iter().all(Vec::is_empty) {
            layer.set_staging_done(dma.mark(DmaLane::Copy)?);
        }
        Ok(staged)
    }
}

fn stage_chosen(
    layer: &Arc<CachedLayer>,
    dma: &Arc<DmaEngine>,
    misses: &mut [Vec<(u32, f32)>],
    hits: &mut [Vec<Hit>],
    chosen: Vec<u32>,
) -> candle_core::Result<Vec<(u32, SlotRead)>> {
    let Some((gate, up, down)) = layer.cpu().expert_qtensors() else { return Ok(Vec::new()) };
    let stacks = (Arc::clone(&gate), Arc::clone(&up), Arc::clone(&down));
    let key = staging_key(&stacks);
    let Some(ring) = layer.staging().ring(dma, &stacks, layer.slot_device())? else { return Ok(Vec::new()) };

    if crate::config::diag().stage_trace {
        let tick = layer.state().lock().unwrap().tick;
        if tick <= 12 {
            let mut ids = chosen.clone();
            ids.sort_unstable();
            eprintln!("STAGE tick={tick} layer={} rows={} n={} chosen={ids:?}", layer.layer(), misses.len(), ids.len());
        }
    }
    if crate::config::diag().admission_trace {
        let mut weights: HashMap<u32, f32> = HashMap::new();
        for &(id, w) in misses.iter().flatten() { *weights.entry(id).or_default() += w; }
        let mut ranked: Vec<_> = weights.into_iter().collect();
        ranked.sort_by(|(a, wa), (b, wb)| wb.total_cmp(wa).then(a.cmp(b)));
        eprintln!("ADMISSION layer={} rows={} ranked={ranked:?} chosen={chosen:?}", layer.layer(), misses.len());
    }
    if chosen.is_empty() { return Ok(Vec::new()); }

    layer.staging().wait_cross_shape(key)?;
    let promote = layer.promoting();
    let (slot_of, promote_candidates, used_start) = {
        let mut ring = ring.lock().unwrap();
        let (len, start) = (ring.len(), ring.acquire(chosen.len()));
        let projs = [(&gate, gate.data()?), (&up, up.data()?), (&down, down.data()?)];
        let mut slot_of: HashMap<u32, (SlotHandle, usize)> = HashMap::with_capacity(chosen.len());
        let mut down_jobs: Vec<(SlotHandle, std::ops::Range<usize>)> =
            Vec::with_capacity(chosen.len());
        let ring_slots = ring.take(start, chosen.len());
        for (i, staging) in ring_slots.into_iter().enumerate() {
            let (expert, pos) = (chosen[i], (start + i) % len);
            let buf = staging.write();
            let SlotData::Banked { memory, .. } = &buf.data else {
                unreachable!("staging ring slots are banked")
            };
            let r_gate = expert_range(projs[0].0, expert as usize)?;
            let r_up = expert_range(projs[1].0, expert as usize)?;
            let r_down = expert_range(projs[2].0, expert as usize)?;
            let bytes = r_gate.len() + r_up.len() + r_down.len();
            if let Some(done) = buf.read_done.lock().take() {
                done.wait(DmaLane::Copy)?;
            }
            unsafe {
                memory[0].upload_async(dma, &projs[0].1[r_gate], true)?;
                memory[1].upload_async(dma, &projs[1].1[r_up], true)?;
            }
            drop(buf);
            down_jobs.push((Arc::clone(staging), r_down));
            stats::record_cache_pcie(bytes as u64);
            if stats::schedule::enabled() {
                stats::schedule::bytes(
                    layer.layer(),
                    layer.state().lock().unwrap().tick,
                    "staged_h2d",
                    bytes as u64,
                );
            }
            slot_of.insert(expert, (Arc::clone(staging), pos));
        }
        layer.set_staging_gu_done(dma.mark(DmaLane::Copy)?);
        for (staging, r_down) in down_jobs {
            let buf = staging.read();
            let SlotData::Banked { memory, .. } = &buf.data else {
                unreachable!("staging ring slots are banked")
            };
            unsafe {
                memory[2].upload_async(dma, &projs[2].1[r_down], true)?;
            }
        }
        let cands = if promote {
            slot_of.iter().map(|(id, (h, _))| (*id, parking_lot::RwLock::read_arc_recursive(h))).collect()
        } else {
            Vec::new()
        };
        (slot_of, cands, start)
    };
    layer.staging().record_used(key, used_start, chosen.len());

    for (row_misses, row_hits) in misses.iter_mut().zip(hits.iter_mut()) {
        row_misses.retain(|(id, w)| match slot_of.get(id) {
            Some((handle, slot)) => {
                row_hits.push((parking_lot::RwLock::read_arc_recursive(handle), STAGING_RING_FIRST + slot, *w));
                false
            }
            None => true,
        });
    }
    Ok(promote_candidates)
}
