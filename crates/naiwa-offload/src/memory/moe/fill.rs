//! Cache slot admission, LRU replacement, lookahead prediction, and background fill paths on
//! [`CachedLayer`].

use std::sync::atomic::Ordering;
use std::sync::Arc;

use candle_core::{DType, Tensor};
use tracing::debug;

use crate::stats;
use crate::transport::{DmaEngine, DmaLane, DmaTask, Fence};

use super::cache_policy::{fill_candidate, lru_victim, top_k_ids, union_by_votes};
use super::{
    expert_qtensor_on_device, expert_range, CachedLayer, Projections, SlotBuf, SlotData, SlotHandle,
};

impl CachedLayer {
    /// Byte-slice expert `expert_id` out of the CPU stacks onto the slot device — never
    /// dequantized. `None` when the backend holds no `QTensor`s.
    fn expert_weights(&self, expert_id: usize) -> candle_core::Result<Option<Projections>> {
        let Some((gate, up, down)) = self.weights.cpu.expert_qtensors() else {
            return Ok(None);
        };
        Ok(Some(Projections {
            gate: expert_qtensor_on_device(&gate, expert_id, &self.weights.slot_device)?,
            up: expert_qtensor_on_device(&up, expert_id, &self.weights.slot_device)?,
            down: expert_qtensor_on_device(&down, expert_id, &self.weights.slot_device)?,
        }))
    }

    /// Put `expert_id` into an empty slot. The slot is reserved under the lock before the copy
    /// and published only after it. `None`: already resident or no empty slot.
    pub(crate) fn admit(&self, expert_id: usize, sync: bool) -> candle_core::Result<Option<usize>> {
        if self.cache.borrow_gate.borrowed() {
            return Ok(None);
        }
        let slot = {
            let mut st = self.cache.state.lock().unwrap();
            if st.slots.iter().any(|s| s.expert == Some(expert_id)) {
                return Ok(None);
            }
            let usable = st.usable;
            let Some(slot) = st.slots[..usable].iter().position(|s| s.expert.is_none()) else {
                return Ok(None);
            };
            st.slots[slot].expert = Some(expert_id);
            slot
        };
        self.load_reserved(expert_id, slot, sync)
    }

    /// Replace the least-recently-used resident outside `protect` with `expert_id`.
    pub(crate) fn replace(
        &self,
        expert_id: usize,
        protect: &[usize],
        sync: bool,
    ) -> candle_core::Result<Option<usize>> {
        if self.cache.borrow_gate.borrowed() {
            return Ok(None);
        }
        let slot = {
            let mut st = self.cache.state.lock().unwrap();
            if st.slots.iter().any(|s| s.expert == Some(expert_id)) {
                return Ok(None);
            }
            let Some((_victim, slot)) = lru_victim(&st.slots, protect) else {
                return Ok(None);
            };
            st.slots[slot].expert = Some(expert_id);
            st.slots[slot].buf = None;
            slot
        };
        self.load_reserved(expert_id, slot, sync)
    }

    /// Copy `expert_id` into reserved `slot` under `borrow_gate.lock_access()`, then publish.
    fn load_reserved(
        &self,
        expert_id: usize,
        slot: usize,
        sync: bool,
    ) -> candle_core::Result<Option<usize>> {
        // Lock order: `access -> state -> storage`.
        let _access = self.cache.borrow_gate.lock_access();
        if self.cache.borrow_gate.borrowed() {
            self.cache.state.lock().unwrap().slots[slot].expert = None;
            return Ok(None);
        }
        let loaded = match &self.transport.dma {
            Some(dma) => self.upload_in_place(dma, expert_id, slot, sync),
            None => self.expert_weights(expert_id).map(|w| {
                w.map(|proj| {
                    Arc::new(parking_lot::RwLock::new(SlotBuf {
                        data: SlotData::Owned(proj),
                        fence: Fence::noop(),
                    }))
                })
            }),
        };
        let mut st = self.cache.state.lock().unwrap();
        if self.cache.borrow_gate.borrowed() {
            st.slots[slot].expert = None;
            return Ok(None);
        }
        match loaded {
            Ok(Some(_)) if slot >= st.usable => {
                st.slots[slot].expert = None;
                Ok(None)
            }
            Ok(Some(buf)) => {
                let tick = st.tick;
                let s = &mut st.slots[slot];
                s.buf = Some(buf);
                s.last_use = tick;
                crate::stats::schedule::detail(
                    self.weights.layer,
                    tick,
                    "fill_publish",
                    0,
                    Some(expert_id),
                    Some(slot),
                );
                Ok(Some(slot))
            }
            Ok(None) => {
                st.slots[slot].expert = None;
                Ok(None)
            }
            Err(e) => {
                st.slots[slot].expert = None;
                Err(e)
            }
        }
    }

    /// Overwrite `slot`'s device memory with `expert_id` on the DMA stream.
    fn upload_in_place(
        &self,
        dma: &DmaEngine,
        expert_id: usize,
        slot: usize,
        sync: bool,
    ) -> candle_core::Result<Option<SlotHandle>> {
        let Some((gate, up, down)) = self.weights.cpu.expert_qtensors() else {
            return Ok(None);
        };
        let storage = {
            let st = self.cache.state.lock().unwrap();
            Arc::clone(&st.slots[slot].storage)
        };
        let entry = storage.lock();
        let Some(handle) = entry.as_ref() else {
            return Ok(None); // lent
        };
        let buf = handle.write();
        let SlotData::Banked { memory, .. } = &buf.data else {
            return Ok(None);
        };
        let (g, u, d) = (gate.data()?, up.data()?, down.data()?);
        let parts = [
            (memory[0].span(), &g[expert_range(&gate, expert_id)?]),
            (memory[1].span(), &u[expert_range(&up, expert_id)?]),
            (memory[2].span(), &d[expert_range(&down, expert_id)?]),
        ];
        if self.cache.borrow_gate.borrowed() {
            return Ok(None);
        }
        // SAFETY: sources are page-locked stacks outliving the copies (or synced immediately below).
        unsafe {
            dma.submit(
                DmaLane::Copy,
                DmaTask::UploadSpans {
                    after: &buf.fence,
                    parts: &parts,
                    done: None,
                    exact: true,
                },
            )?;
        }
        if sync {
            dma.sync(DmaLane::Copy)?;
        }
        drop(buf);
        if crate::stats::schedule::enabled() {
            let bytes = parts.iter().map(|(_, src)| src.len() as u64).sum();
            let tick = self.cache.state.lock().unwrap().tick;
            crate::stats::schedule::detail(
                self.weights.layer,
                tick,
                "cache_fill_h2d",
                bytes,
                Some(expert_id),
                Some(slot),
            );
        }
        Ok(Some(Arc::clone(handle)))
    }

    /// Predict this layer's routed experts for CPU activation `x` (`[rows, hidden]`).
    fn predict(&self, x: &Tensor) -> candle_core::Result<Vec<usize>> {
        let Some(router) = &self.weights.router else {
            return Ok(Vec::new());
        };
        let rows = x.dims().first().copied().unwrap_or(0);
        let x = x.to_dtype(DType::F32)?.reshape((rows, self.weights.hidden))?;
        let logits = x.matmul(&router.t()?)?;
        Ok(union_by_votes(
            logits
                .to_vec2::<f32>()?
                .iter()
                .map(|row| top_k_ids(row, self.weights.top_k)),
        ))
    }

    /// Queue asynchronous copies for predicted experts, record one completion event, and claim it.
    pub(crate) fn prefetch_predicted(&self, x: &Tensor) -> candle_core::Result<()> {
        let rows = x.dims().first().copied().unwrap_or(0);
        let predicted = self.predict(x)?;
        let Some(dma) = &self.transport.dma else {
            return Ok(());
        };
        let max_swaps = self.transport.lookahead_swaps * rows;
        let mut swaps = 0;
        for &e in &predicted {
            if e >= self.weights.num_experts {
                continue;
            }
            if self.admit(e, false)?.is_some() {
                stats::record_cache_lookahead_load();
                continue;
            }
            if swaps < max_swaps && self.replace(e, &predicted, false)?.is_some() {
                swaps += 1;
                stats::record_cache_swap();
            }
        }
        if let Some(fence) = &self.transport.preload {
            fence.record_copy(dma)?;
        }
        Ok(())
    }

    /// The next expert to fill into this layer, if a slot is still empty.
    pub(super) fn next_fill_candidate(&self) -> Option<usize> {
        let st = self.cache.state.lock().unwrap();
        fill_candidate(&st.slots[..st.usable], &st.hit_counts)
    }

    /// Fill every empty slot of this layer on a background thread and return immediately.
    pub(crate) fn spawn_fill(self: &Arc<Self>) {
        if self.next_fill_candidate().is_none() {
            return;
        }
        if self
            .cache
            .filling
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }
        let this = Arc::clone(self);
        std::thread::spawn(move || {
            while let Some(e) = this.next_fill_candidate() {
                match this.admit(e, true) {
                    Ok(Some(_)) => {}
                    Ok(None) => break,
                    Err(err) => {
                        debug!(
                            "expert cache: layer {} fill stopped: {err}",
                            this.weights.layer
                        );
                        break;
                    }
                }
            }
            this.cache.filling.store(false, Ordering::Release);
        });
    }
}
