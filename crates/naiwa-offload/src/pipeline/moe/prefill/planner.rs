//! Pure VRAM budget planning for `--prefill-stream`.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;
use tracing::info;

use super::super::mib;
use super::PrefillStream;

pub const DEFAULT_MIN_TOKENS: usize = 1024;
pub const DEFAULT_DEPTH: usize = 2;
pub(crate) const MAX_DEPTH: usize = 4;
pub(super) const MAX_HEADROOM: usize = 512 << 20;
pub(crate) const CHUNK_HEAD: usize = 256 << 20;
pub(super) const PLAN_GRID: usize = 256;
pub(crate) const SUB_ROWS: usize = 256;

static PROMPT_STEP_CEILING: AtomicUsize = AtomicUsize::new(0);
static PROMPT_STEP_PUBLISHER: OnceLock<fn(usize)> = OnceLock::new();

pub fn set_prompt_step_publisher(publisher: fn(usize)) {
    let _ = PROMPT_STEP_PUBLISHER.set(publisher);
}
pub(super) fn publish_prompt_step_ceiling(tokens: usize) {
    if let Some(p) = PROMPT_STEP_PUBLISHER.get() {
        p(tokens);
    }
}
pub fn set_prompt_step_ceiling(tokens: usize) {
    PROMPT_STEP_CEILING.store(tokens, Ordering::Release);
}
pub(super) fn prompt_step_ceiling() -> usize {
    match PROMPT_STEP_CEILING.load(Ordering::Acquire) {
        0 => DEFAULT_MIN_TOKENS * 8,
        n => n,
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(crate) struct Plan {
    pub stride: usize,
    pub chunk: usize,
}

pub(crate) fn chunk_scratch(rows: usize) -> usize {
    let cfg = crate::config::runtime();
    cfg.chunk_fixed_bytes + cfg.chunk_per_row_bytes * rows
}

pub(crate) fn activation_bytes(chunk: usize) -> usize {
    (160 << 20) + (680 << 20) * chunk.min(SUB_ROWS) / 1024 + chunk * (24 << 10)
}

/// Largest prompt step on the 256-token grid that fits, paired with the deepest buffer stride.
pub(crate) fn plan_budget(
    free: usize,
    layer_bytes: usize,
    ceiling: usize,
    borrowing: bool,
    kv_reserve: usize,
    lend_bytes: usize,
    max_depth: usize,
) -> Option<(usize, usize)> {
    let free = free.saturating_sub(kv_reserve);
    let slack_override = crate::config::runtime().prefill_slack_bytes;
    let fits = |chunk: usize, stride: usize| {
        let head = slack_override.unwrap_or_else(|| MAX_HEADROOM.max(free / 8));
        let base = if borrowing { head.min(CHUNK_HEAD) } else { stride * layer_bytes + head };
        free >= base + chunk_scratch(chunk)
    };
    let (mut lo, mut hi, mut best) = (1usize, (ceiling.min(8192) / PLAN_GRID).max(1), 0usize);
    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        if fits(mid * PLAN_GRID, 1) {
            best = mid * PLAN_GRID;
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    if best == 0 {
        return None;
    }
    let cfg = crate::config::runtime();
    let depth_max = max_depth.clamp(1, MAX_DEPTH);
    let stride = if borrowing {
        (lend_bytes / layer_bytes.max(1)).clamp(1, depth_max.min(cfg.depth_cap))
    } else {
        (2..=depth_max)
            .rev()
            .find(|&d| {
                fits(best, d)
                    && free.saturating_sub(d * layer_bytes + chunk_scratch(best) + MAX_HEADROOM) >= cfg.decode_reserve_bytes
            })
            .unwrap_or(1)
    };
    Some((stride, best))
}

pub(super) fn log_plan(stream: &PrefillStream, plan: Plan, free: usize, when: &str) {
    let (layer, borrows) = (stream.layer_bytes(), stream.borrows());
    let (buffers, scratch, head) = if borrows {
        (0, chunk_scratch(plan.chunk), MAX_HEADROOM / 2)
    } else {
        (plan.stride * layer, chunk_scratch(plan.chunk), MAX_HEADROOM)
    };
    let buf_desc = if borrows {
        format!(", {} layer buffer(s) loaned from the cache", plan.stride)
    } else {
        format!(", {} x {:.0} MiB layer buffer(s)", plan.stride, mib(layer))
    };
    info!(
        "prefill ({when}): chunk {}{buf_desc} + {:.0} MiB chunk scratch + {:.0} MiB headroom = {:.0} MiB of {:.0} MiB free",
        plan.chunk, mib(scratch), mib(head), mib(buffers + scratch + head), mib(free),
    );
    if let Some(slab) = stream.slab.as_ref() {
        let layout = slab.layout();
        let full = if layout.end() == slab.bytes() { " (exactly full)" } else { "" };
        info!(
            "prefill ({when}): cache pool {:.0} MiB of {:.0} MiB carved in {} ranges{full} of the {:.0} MiB slab",
            mib(layout.end()), mib(slab.bytes()), layout.count(), mib(slab.bytes()),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(free: usize, layer: usize, ceil: usize, borrow: bool) -> Option<(usize, usize)> {
        plan_budget(free, layer, ceil, borrow, 0, 0, 2)
    }

    #[test]
    fn the_chunk_line_is_the_two_points_that_were_measured() {
        assert_eq!((chunk_scratch(288) >> 20, chunk_scratch(1216) >> 20), (131, 452));
        assert!(chunk_scratch(1216) > activation_bytes(1216) && chunk_scratch(1216) < 1346 << 20);
    }

    #[test]
    fn plan_spends_memory_on_the_chunk_before_the_second_buffer() {
        let (layer, gb) = (650 << 20, |g: usize| g << 30);
        assert_eq!(activation_bytes(8192) - activation_bytes(SUB_ROWS), (8192 - SUB_ROWS) * (24 << 10));
        for (free, ceil, borrow, want) in [
            (gb(12), 8192, false, Some((2, 8192))),
            (2049 << 20, 8192, true, Some((1, 4864))),
            (2049 << 20, 8192, false, Some((1, 2304))),
            (2400 << 20, 8192, false, Some((1, 3328))),
            (3034 << 20, 8192, false, Some((1, 5120))),
            (gb(8), 8192, false, Some((2, 8192))),
            (layer, 1024, false, None),
        ] {
            assert_eq!(p(free, layer, ceil, borrow), want);
        }
        assert_eq!(p(gb(12), layer, 512, false).unwrap().1, 512);
        assert_eq!(plan_budget(2049 << 20, layer, 8192, true, 0, 1536 << 20, 2), Some((2, 4864)));
        assert_eq!(plan_budget(gb(12), layer, 8192, true, 0, (1300 << 20) - 1, 2).unwrap().0, 1);
        assert_eq!(plan_budget(2049 << 20, layer, 8192, false, 0, 1536 << 20, 2).unwrap().0, 1);
        let (lent, owned) = (p(2049 << 20, layer, 8192, true).unwrap().1, p(2049 << 20, layer, 8192, false).unwrap().1);
        assert!(owned < lent && chunk_scratch(lent) + CHUNK_HEAD <= 2049 << 20);
    }

    #[test]
    fn the_kv_reserve_is_not_spendable() {
        let (layer, free) = (650 << 20, 1300 << 20);
        assert!(plan_budget(free, layer, 8192, false, 384 << 20, 0, 2).is_none());
        assert!(plan_budget(free, layer, 8192, false, 0, 0, 2).is_some());
        assert!(plan_budget(2498 << 20, layer, 8192, false, 384 << 20, 0, 2).is_some_and(|(_, c)| c >= 2048));
    }
}
