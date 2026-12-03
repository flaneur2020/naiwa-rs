//! CPU task execution, GPU result handoff, and parallel compute pool (`task`).
//!
//! Deep crate-private facade: callers see 4 operations and one opaque [`PendingTensor`], while
//! two-lane thread execution, idle-gap gating, quiescing, and CUDA `ResultDoorbell` delivery live
//! privately inside [`executor::Executor`].

mod executor;
pub mod spin_pool;

use std::sync::OnceLock;

use candle_core::{Device, Result};

pub(crate) use executor::PendingTensor;

/// A unit of host work submitted to the task executor.
pub(crate) type Task = Box<dyn FnOnce() + Send + 'static>;

const IDLE_QUEUE_CAPACITY: usize = 64;

fn global() -> &'static executor::Executor {
    static EXECUTOR: OnceLock<executor::Executor> = OnceLock::new();
    EXECUTOR.get_or_init(|| executor::Executor::new(IDLE_QUEUE_CAPACITY))
}

/// Size the CUDA CPU→GPU result channel at warmup so the decode hot path never allocates.
#[inline]
pub(crate) fn warmup(device: &Device, max_elements: usize) -> Result<()> {
    global().warmup_results(device, max_elements)
}

/// Submit a foreground CPU computation whose `[rows, cols]` F32 output is delivered to `device`.
#[inline]
pub(crate) fn submit_result<F>(
    device: &Device,
    shape: (usize, usize),
    trace_tag: Option<(usize, u64)>,
    compute: F,
) -> Result<PendingTensor>
where
    F: FnOnce() -> Result<Vec<f32>> + Send + 'static,
{
    global().submit_result(device, shape, trace_tag, compute)
}

/// Enqueue an advisory background task that runs only when foreground is idle and not quiesced.
/// Returns `false` if dropped due to queue backpressure or active quiescing.
#[inline]
pub(crate) fn spawn_idle(task: Task) -> bool {
    global().submit_idle(task)
}

/// Pause (`true`) or resume (`false`) the idle-gap lane; pausing immediately drains pending work.
#[inline]
pub(crate) fn quiesce_idle(on: bool) {
    global().quiesce_idle(on);
}
