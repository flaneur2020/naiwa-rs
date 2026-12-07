//! Pure expert-cache selection, ranking, and victim-choice functions.
//!
//! Marked `#[inline]` so cross-module calls from `decode`, `dma_miss`, and `cache_updates`
//! inline identically to single-file definitions.

use std::collections::HashMap;

use super::Slot;

/// The most-routed expert not in (or reserved for) a slot, ties to the lowest id; `None` when
/// every slot is taken.
#[inline]
pub(super) fn fill_candidate(slots: &[Slot], hit_counts: &[u64]) -> Option<usize> {
    if slots.iter().all(|s| s.expert.is_some()) {
        return None;
    }
    let mut taken = vec![false; hit_counts.len()];
    for e in slots.iter().filter_map(|s| s.expert) {
        taken[e] = true;
    }
    (0..hit_counts.len())
        .filter(|&e| !taken[e])
        .max_by_key(|&e| (hit_counts[e], std::cmp::Reverse(e)))
}

/// Indices of the `k` largest `logits`, largest first (ties: lowest index).
#[inline]
pub(super) fn top_k_ids(logits: &[f32], k: usize) -> Vec<usize> {
    let mut ids: Vec<usize> = (0..logits.len()).collect();
    ids.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
    ids.truncate(k);
    ids
}

/// Every expert in `rankings` once, ordered by how many rankings list it, then by its best rank,
/// then by id.
#[inline]
pub(super) fn union_by_votes(rankings: impl IntoIterator<Item = Vec<usize>>) -> Vec<usize> {
    let mut seen: HashMap<usize, (usize, usize)> = HashMap::new(); // expert -> (votes, best rank)
    for ranking in rankings {
        for (rank, e) in ranking.into_iter().enumerate() {
            let entry = seen.entry(e).or_insert((0, rank));
            entry.0 += 1;
            entry.1 = entry.1.min(rank);
        }
    }
    let mut union: Vec<(usize, (usize, usize))> = seen.into_iter().collect();
    union.sort_by(|(a, (va, ra)), (b, (vb, rb))| vb.cmp(va).then(ra.cmp(rb)).then(a.cmp(b)));
    union.into_iter().map(|(e, _)| e).collect()
}

/// The misses to stream over PCIe (`--pcie-frac`): the distinct experts a step missed, ranked by
/// the total router weight routed to them, truncated to `cap`.
#[cfg(test)]
#[inline]
pub(crate) fn streamed_misses(misses: &[Vec<(u32, f32)>], frac: f32, cap: usize) -> Vec<u32> {
    streamed_misses_ranked(misses, &[], frac, cap)
}

/// Choose up to `ceil(frac * unique_misses).min(cap)` misses to stage over PCIe, prioritizing
/// experts with higher observed routing counts (so hot misses get promoted into VRAM) and breaking
/// ties by router weight.
pub(crate) fn streamed_misses_ranked(
    misses: &[Vec<(u32, f32)>],
    hit_counts: &[u64],
    frac: f32,
    cap: usize,
) -> Vec<u32> {
    if frac <= 0.0 || cap == 0 {
        return Vec::new();
    }
    let mut stats: HashMap<u32, (usize, f32)> = HashMap::new();
    for (id, w) in misses.iter().flatten() {
        let entry = stats.entry(*id).or_insert((0, 0.0));
        entry.0 += 1;
        entry.1 += *w;
    }
    let multi_row_verify = misses.len() >= 4;
    if multi_row_verify && stats.len() <= 2 {
        // For speculative verify (batch >= 4), CPU absorbs 1-2 cold single-row misses (~118-195 us)
        // behind resident GPU MoE compute (~180 us) with zero PCIe traffic or extra staged GPU launches.
        let max_rc = stats.values().map(|&(rc, _)| rc).max().unwrap_or(0);
        let max_hits = stats
            .keys()
            .map(|&id| hit_counts.get(id as usize).copied().unwrap_or(0))
            .max()
            .unwrap_or(0);
        if max_rc == 1 && max_hits < 3 {
            return Vec::new();
        }
    }
    let base_take = (frac * stats.len() as f32).ceil() as usize;
    let take = if multi_row_verify && stats.len() >= 4 {
        // Balance heavy-miss layers (~42% PCIe / 58% CPU) to minimize max(T_pcie, T_cpu).
        base_take.max((stats.len() * 42) / 100).min(cap)
    } else {
        base_take.min(cap)
    };
    let mut ranked: Vec<(u32, usize, u64, f32)> = stats
        .into_iter()
        .map(|(id, (rc, w))| (id, rc, hit_counts.get(id as usize).copied().unwrap_or(0), w))
        .collect();
    if multi_row_verify {
        // Prioritize multi-row misses first (PCIe H2D is O(1) in row count vs O(rows) on CPU),
        // then historical hit count (hot expert promotion), then router weight.
        ranked.sort_by(|(a, ra, ha, wa), (b, rb, hb, wb)| {
            rb.cmp(ra)
                .then_with(|| hb.cmp(ha))
                .then_with(|| wb.total_cmp(wa))
                .then(a.cmp(b))
        });
    } else {
        ranked.sort_by(|(a, _, ha, wa), (b, _, hb, wb)| {
            hb.cmp(ha).then_with(|| wb.total_cmp(wa)).then(a.cmp(b))
        });
    }
    ranked.truncate(take);
    ranked.into_iter().map(|(id, _, _, _)| id).collect()
}

/// The least-recently-used published resident that is not in `protect`, as `(expert, slot)`.
#[inline]
pub(super) fn lru_victim(slots: &[Slot], protect: &[usize]) -> Option<(usize, usize)> {
    slots
        .iter()
        .enumerate()
        .filter_map(|(slot, s)| {
            let expert = s.expert?;
            (s.buf.is_some() && !protect.contains(&expert)).then_some((expert, slot))
        })
        .min_by_key(|(expert, slot)| (slots[*slot].last_use, *expert))
}
