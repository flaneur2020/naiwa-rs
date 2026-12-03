//! Token-thread staged-to-cache promotion (`CachedLayer::promote_staged`).
//!
//! Copies hot staged experts from the shared staging ring directly into resident cache slots via
//! stream-ordered D2D copies on candle's compute stream.

use std::sync::Arc;

use crate::stats;
use crate::transport::{DmaLane, DmaTask};

use super::{CachedLayer, SlotData, SlotHandle, SlotRead};

impl CachedLayer {
    #[inline]
    fn promote_cap() -> usize {
        crate::config::runtime().promote_max
    }

    /// Whether promotion is switched on at all.
    #[inline]
    pub(crate) fn promoting(&self) -> bool {
        Self::promote_cap() > 0
    }

    /// Promote this step's staged experts into the cache, up to `NAIWA_PROMOTE_MAX` per layer per step.
    ///
    /// Consumes `staged` by value so every staging-ring [`SlotRead`] lease is dropped before the
    /// step returns (making cross-step lease retention impossible by construction).
    pub(crate) fn promote_staged(
        &self,
        mut staged: Vec<(u32, SlotRead)>,
    ) -> candle_core::Result<usize> {
        let cap = Self::promote_cap();
        // Sort by expert id so promotion is a deterministic function of demand.
        staged.sort_unstable_by_key(|(id, _)| *id);
        if crate::config::diag().promote_trace {
            eprintln!(
                "PROMOTE_ENTER layer {} cap {} staged {} promoting {}",
                self.weights.layer,
                cap,
                staged.len(),
                self.promoting()
            );
        }
        if cap == 0 || staged.is_empty() {
            return Ok(0);
        }
        let Some(dma) = &self.transport.dma else {
            return Ok(0);
        };
        // Never block the token thread here: the lookahead holds `access` while waiting for our readers.
        let Some(_access) = self.cache.borrow_gate.try_lock_access() else {
            return Ok(0);
        };
        if self.cache.borrow_gate.borrowed() {
            return Ok(0);
        }
        let min_sightings = crate::config::runtime().promote_min_hits;
        let mut promoted = 0usize;
        let mut skipped = 0usize;
        let mut cold = 0usize;
        let mut seen: Vec<u32> = Vec::with_capacity(cap);
        for (expert, src_buf) in staged.iter() {
            if promoted >= cap {
                break;
            }
            if seen.contains(expert) {
                skipped += 1;
                continue;
            }
            seen.push(*expert);
            let expert = *expert as usize;
            let slot = {
                let mut st = self.cache.state.lock().unwrap();
                if st.slots.iter().any(|s| s.expert == Some(expert)) {
                    skipped += 1;
                    continue;
                }
                if st.hit_counts[expert] < min_sightings {
                    cold += 1;
                    continue;
                }
                // Empty slot first, then LRU with `last_use < tick` (never a slot this step touched).
                let usable = st.usable;
                let tick = st.tick;
                let empty = st.slots[..usable].iter().position(|s| s.expert.is_none());
                let victim = st.slots[..usable]
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| s.expert.is_some() && s.buf.is_some() && s.last_use < tick)
                    .min_by_key(|(slot, s)| (s.last_use, *slot))
                    .map(|(slot, _)| slot);
                let Some(slot) = empty.or(victim) else {
                    skipped += 1;
                    continue;
                };
                st.slots[slot].expert = Some(expert);
                st.slots[slot].buf = None;
                slot
            };
            let storage = {
                let st = self.cache.state.lock().unwrap();
                Arc::clone(&st.slots[slot].storage)
            };
            let copied: candle_core::Result<Option<SlotHandle>> = 'copy: {
                let entry = storage.lock();
                let Some(dst_handle) = entry.as_ref() else {
                    break 'copy Ok(None);
                };
                let dst = dst_handle.write();
                match (&dst.data, &src_buf.data) {
                    (
                        SlotData::Banked { memory: dmem, .. },
                        SlotData::Banked { memory: smem, .. },
                    ) => {
                        for (d, s2) in [
                            (&dmem[0], &smem[0]),
                            (&dmem[1], &smem[1]),
                            (&dmem[2], &smem[2]),
                        ] {
                            if s2.len() < d.len() {
                                candle_core::bail!(
                                    "promotion of {} bytes into a {}-byte slot",
                                    s2.len(),
                                    d.len()
                                );
                            }
                            // SAFETY: both are live device allocations; copy is stream-ordered on compute stream.
                            unsafe {
                                dma.submit(
                                    DmaLane::Compute,
                                    DmaTask::D2d {
                                        dst: d.ptr(),
                                        src: s2.ptr(),
                                        bytes: d.len(),
                                    },
                                )?;
                            }
                        }
                        dst.fence.record_compute(&self.weights.slot_device)?;
                        Ok(Some(Arc::clone(dst_handle)))
                    }
                    _ => Ok(None),
                }
            };
            let mut st = self.cache.state.lock().unwrap();
            match copied {
                Ok(Some(buf)) => {
                    let tick = st.tick;
                    let s = &mut st.slots[slot];
                    s.buf = Some(buf);
                    s.last_use = tick;
                    crate::stats::schedule::detail(
                        self.weights.layer,
                        tick,
                        "promotion_publish",
                        0,
                        Some(expert),
                        Some(slot),
                    );
                    promoted += 1;
                }
                Ok(None) => {
                    st.slots[slot].expert = None;
                }
                Err(e) => {
                    st.slots[slot].expert = None;
                    return Err(e);
                }
            }
        }
        if promoted > 0 {
            stats::record_promotions(promoted);
        }
        if crate::config::diag().promote_trace {
            eprintln!(
                "PROMOTE layer {} staged {} promoted {} skipped {} cold {} filled {}",
                self.weights.layer,
                staged.len(),
                promoted,
                skipped,
                cold,
                self.cache
                    .state
                    .lock()
                    .unwrap()
                    .slots
                    .iter()
                    .filter(|s| s.expert.is_some())
                    .count()
            );
        }
        Ok(promoted)
    }
}
