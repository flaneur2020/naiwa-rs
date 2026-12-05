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
    pub(crate) fn submit(
        layer: &Arc<CachedLayer>,
        plan: &mut RoutePlan,
        before_dma: Option<BeforeDmaHook<'_>>,
    ) -> candle_core::Result<Vec<(u32, SlotRead)>> {
        if plan.misses.iter().all(Vec::is_empty) {
            return Ok(Vec::new());
        }
        let Some(dma) = layer.dma().filter(|_| layer.staging_enabled()) else { return Ok(Vec::new()) };
        let staged = stage_misses(layer, dma, &mut plan.misses, &mut plan.staged, before_dma)?;
        if !staged.is_empty() || !plan.staged.iter().all(Vec::is_empty) {
            layer.set_staging_done(dma.mark(DmaLane::Copy)?);
        }
        Ok(staged)
    }
}

fn stage_misses(
    layer: &Arc<CachedLayer>,
    dma: &Arc<DmaEngine>,
    misses: &mut [Vec<(u32, f32)>],
    hits: &mut [Vec<Hit>],
    before_dma: Option<BeforeDmaHook<'_>>,
) -> candle_core::Result<Vec<(u32, SlotRead)>> {
    let Some((gate, up, down)) = layer.cpu().expert_qtensors() else { return Ok(Vec::new()) };
    let stacks = (Arc::clone(&gate), Arc::clone(&up), Arc::clone(&down));
    let key = staging_key(&stacks);
    let Some(ring) = layer.staging().ring(dma, &stacks, layer.slot_device())? else { return Ok(Vec::new()) };
    let chosen = {
        let st = layer.state().lock().unwrap();
        streamed_misses_ranked(misses, &st.hit_counts, layer.pcie_frac(), staging_ring_slots())
    };
    if let Some(hook) = before_dma { hook(misses, &chosen)?; }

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
        for (i, staging) in ring.take(start, chosen.len()).into_iter().enumerate() {
            let (expert, pos) = (chosen[i], (start + i) % len);
            let buf = staging.write();
            let SlotData::Banked { memory, .. } = &buf.data else { unreachable!("staging ring slots are banked") };
            let ranges = [expert_range(projs[0].0, expert as usize)?, expert_range(projs[1].0, expert as usize)?, expert_range(projs[2].0, expert as usize)?];
            let bytes: usize = ranges.iter().map(|r| r.len()).sum();
            if let Some(done) = buf.read_done.lock().take() { done.wait(DmaLane::Copy)?; }
            for ((mem, (_, data)), r) in memory.iter().zip(&projs).zip(ranges) {
                unsafe { mem.upload_async(dma, &data[r], true)? };
            }
            drop(buf);
            stats::record_cache_pcie(bytes as u64);
            if stats::schedule::enabled() {
                stats::schedule::bytes(layer.layer(), layer.state().lock().unwrap().tick, "staged_h2d", bytes as u64);
            }
            slot_of.insert(expert, (Arc::clone(staging), pos));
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
