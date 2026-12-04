//! Minimal two-lane CPU executor + CUDA `ResultDoorbell` bridge.
//!
//! State design:
//! - [`Queue`]: one `Mutex` + two `Condvar`s (`fg_cv`, `idle_cv`) holding 5 plain fields
//!   (`fg`, `idle`, `fg_running`, `quiesced`, `shutdown`). Zero atomics, zero `park_timeout`
//!   polling, zero missed-wakeup races.
//! - [`bridge::ResultState`] (`cuda`): one `Mutex` holding 3 plain fields (`bell`, `retired`,
//!   `error`), plus a 1-field RAII `ResultGuard(Option<...>)` guaranteeing `seq` publication on
//!   panic/error.
//! - [`PendingTensor`]: flat 2-variant enum (`Inline` vs `Doorbell`), making invalid device
//!   states unrepresentable.

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex};

use candle_core::{Device, Result, Tensor};

use super::Task;

struct Queue {
    fg: VecDeque<Task>,
    idle: VecDeque<Task>,
    fg_running: bool,
    quiesced: bool,
    shutdown: bool,
}

impl Queue {
    #[inline]
    fn fg_busy(&self) -> bool {
        self.fg_running || !self.fg.is_empty()
    }
}

struct Shared {
    q: Mutex<Queue>,
    fg_cv: Condvar,
    idle_cv: Condvar,
    idle_cap: usize,
}

/// Opaque handle to a foreground CPU computation returning a `[rows, cols]` F32 tensor.
pub(crate) enum PendingTensor {
    Inline {
        device: Device,
        shape: (usize, usize),
        data: Vec<f32>,
    },
    #[cfg(feature = "cuda")]
    Doorbell {
        dev: candle_core::cuda_backend::CudaDevice,
        shape: (usize, usize),
        bell: Arc<crate::transport::CpuResultDoorbell>,
        seq: u32,
    },
}

impl PendingTensor {
    /// Materialize the `[rows, cols]` F32 tensor on its target device (non-blocking on CUDA).
    pub(crate) fn upload(self) -> Result<Tensor> {
        match self {
            Self::Inline {
                device,
                shape,
                data,
            } => Tensor::from_vec(data, shape, &device),
            #[cfg(feature = "cuda")]
            Self::Doorbell {
                dev,
                shape: (rows, cols),
                bell,
                seq,
            } => {
                // SAFETY: fully overwritten by `doorbell_h2d` before any downstream kernel reads it.
                let out = unsafe {
                    Tensor::empty((rows, cols), candle_core::DType::F32, &Device::Cuda(dev))?
                };
                bell.wait_copy(seq, rows * cols, &out)?;
                Ok(out)
            }
        }
    }
}

/// Self-contained two-lane CPU executor + CUDA result bridge.
pub(super) struct Executor {
    shared: Arc<Shared>,
    #[cfg(feature = "cuda")]
    bridge: Arc<Mutex<bridge::ResultState>>,
}

impl Executor {
    pub(super) fn new(idle_cap: usize) -> Self {
        let shared = Arc::new(Shared {
            q: Mutex::new(Queue {
                fg: VecDeque::new(),
                idle: VecDeque::new(),
                fg_running: false,
                quiesced: false,
                shutdown: false,
            }),
            fg_cv: Condvar::new(),
            idle_cv: Condvar::new(),
            idle_cap,
        });
        spawn_thread("cpu-experts", Arc::clone(&shared), run_fg);
        spawn_thread("lookahead", Arc::clone(&shared), run_idle);
        Self {
            shared,
            #[cfg(feature = "cuda")]
            bridge: Arc::new(Mutex::new(bridge::ResultState::default())),
        }
    }

    pub(super) fn warmup_results(&self, device: &Device, max_elements: usize) -> Result<()> {
        #[cfg(feature = "cuda")]
        if let Device::Cuda(dev) = device {
            return bridge::ensure_bell(&self.bridge, dev, max_elements).map(|_| ());
        }
        let _ = (device, max_elements);
        Ok(())
    }

    pub(super) fn submit_result<F>(
        &self,
        device: &Device,
        shape: (usize, usize),
        trace_tag: Option<(usize, u64)>,
        compute: F,
    ) -> Result<PendingTensor>
    where
        F: FnOnce() -> Result<Vec<f32>> + Send + 'static,
    {
        #[cfg(feature = "cuda")]
        if let Device::Cuda(dev) = device {
            let len = shape.0 * shape.1;
            let bell = bridge::prepare_submit(&self.bridge, dev, len)?;
            let seq = bell.next_seq();
            let mut guard = bridge::ResultGuard::new(Arc::clone(&bell), seq);
            let state = Arc::clone(&self.bridge);
            self.submit_foreground(Box::new(move || {
                let result = compute();
                if let Some((layer, tick)) = trace_tag {
                    crate::stats::schedule::event(layer, tick, "result_publish_begin");
                }
                match result {
                    Ok(v) if v.len() == len => guard.publish(Some(&v)),
                    Ok(v) => {
                        bridge::record_error(
                            &state,
                            format!("returned {} values, expected {len}", v.len()),
                        );
                        guard.publish(None);
                    }
                    Err(e) => {
                        bridge::record_error(&state, e.to_string());
                        guard.publish(None);
                    }
                }
                if let Some((layer, tick)) = trace_tag {
                    crate::stats::schedule::event(layer, tick, "result_publish_return");
                }
            }));
            return Ok(PendingTensor::Doorbell {
                dev: dev.clone(),
                shape,
                bell,
                seq,
            });
        }
        let _ = trace_tag;
        Ok(PendingTensor::Inline {
            device: device.clone(),
            shape,
            data: compute()?,
        })
    }

    pub(super) fn submit_foreground(&self, task: Task) {
        let mut q = self.shared.q.lock().unwrap();
        q.fg.push_back(task);
        self.shared.fg_cv.notify_one();
    }

    pub(super) fn submit_idle(&self, task: Task) -> bool {
        let mut q = self.shared.q.lock().unwrap();
        if q.quiesced || q.idle.len() >= self.shared.idle_cap {
            return false;
        }
        q.idle.push_back(task);
        if !q.fg_busy() {
            self.shared.idle_cv.notify_one();
        }
        true
    }

    pub(super) fn quiesce_idle(&self, on: bool) {
        let mut q = self.shared.q.lock().unwrap();
        q.quiesced = on;
        if on {
            q.idle.clear();
        } else if !q.fg_busy() && !q.idle.is_empty() {
            self.shared.idle_cv.notify_one();
        }
    }
}

impl Drop for Executor {
    fn drop(&mut self) {
        let mut q = self.shared.q.lock().unwrap();
        q.shutdown = true;
        self.shared.fg_cv.notify_all();
        self.shared.idle_cv.notify_all();
    }
}

fn spawn_thread(name: &'static str, shared: Arc<Shared>, entry: fn(Arc<Shared>)) {
    if let Err(e) = std::thread::Builder::new()
        .name(name.into())
        .spawn(move || entry(shared))
    {
        tracing::warn!("no {name} thread ({e}); tasks will not run");
    }
}

fn run_fg(shared: Arc<Shared>) {
    let mut q = shared.q.lock().unwrap();
    loop {
        while let Some(task) = q.fg.pop_front() {
            q.fg_running = true;
            drop(q);
            task();
            q = shared.q.lock().unwrap();
        }
        q.fg_running = false;
        if !q.idle.is_empty() && !q.quiesced {
            shared.idle_cv.notify_one();
        }
        if q.shutdown {
            break;
        }
        q = shared.fg_cv.wait(q).unwrap();
    }
}

fn run_idle(shared: Arc<Shared>) {
    let mut q = shared.q.lock().unwrap();
    loop {
        while !q.shutdown && (q.fg_busy() || q.quiesced || q.idle.is_empty()) {
            q = shared.idle_cv.wait(q).unwrap();
        }
        if q.shutdown {
            break;
        }
        let Some(task) = q.idle.pop_front() else {
            continue;
        };
        drop(q);
        task();
        q = shared.q.lock().unwrap();
    }
}

#[cfg(feature = "cuda")]
mod bridge {
    use std::sync::{Arc, Mutex};

    use candle_core::cuda_backend::CudaDevice;
    use candle_core::{Device, Error, Result};

    use crate::transport::CpuResultDoorbell;

    #[derive(Default)]
    pub(super) struct ResultState {
        bell: Option<Arc<CpuResultDoorbell>>,
        retired: Vec<Arc<CpuResultDoorbell>>,
        error: Option<String>,
    }

    pub(super) fn record_error(state: &Mutex<ResultState>, message: String) {
        state.lock().unwrap().error = Some(message);
    }

    pub(super) fn ensure_bell(
        state: &Mutex<ResultState>,
        dev: &CudaDevice,
        min_n: usize,
    ) -> Result<Arc<CpuResultDoorbell>> {
        let mut s = state.lock().unwrap();
        ensure_bell_locked(&mut s, dev, min_n)
    }

    pub(super) fn prepare_submit(
        state: &Mutex<ResultState>,
        dev: &CudaDevice,
        min_n: usize,
    ) -> Result<Arc<CpuResultDoorbell>> {
        let mut s = state.lock().unwrap();
        if let Some(err) = s.error.take() {
            return Err(Error::Msg(format!("CPU experts failed: {err}")));
        }
        ensure_bell_locked(&mut s, dev, min_n)
    }

    fn ensure_bell_locked(
        s: &mut ResultState,
        dev: &CudaDevice,
        min_n: usize,
    ) -> Result<Arc<CpuResultDoorbell>> {
        if let Some(current) = &s.bell {
            if current.capacity() >= min_n {
                return Ok(Arc::clone(current));
            }
            tracing::debug!(
                "CPU-result window {min_n} f32 exceeds ring capacity {}; growing",
                current.capacity()
            );
        }
        let want = min_n.max(s.bell.as_ref().map_or(0, |b| 2 * b.capacity()));
        let bell = CpuResultDoorbell::new(&Device::Cuda(dev.clone()), want)?
            .ok_or_else(|| Error::Msg("no mapped memory for the CPU-result doorbell".into()))?;
        if let Some(old) = s.bell.replace(bell) {
            s.retired.push(old);
        }
        Ok(Arc::clone(s.bell.as_ref().expect("just set")))
    }

    /// Single-use RAII publisher: guarantees `seq` is always published once (even on panic/error).
    pub(super) struct ResultGuard(Option<(Arc<CpuResultDoorbell>, u32)>);

    impl ResultGuard {
        pub(super) fn new(bell: Arc<CpuResultDoorbell>, seq: u32) -> Self {
            Self(Some((bell, seq)))
        }

        pub(super) fn publish(&mut self, values: Option<&[f32]>) {
            let Some((bell, seq)) = self.0.take() else {
                return;
            };
            if !bell.publish(values, seq) {
                crate::stats::record_cache_result_stall();
                static WARNED: std::sync::Once = std::sync::Once::new();
                WARNED.call_once(|| {
                    tracing::warn!(
                        "CPU-result doorbell: the stream fell {} jobs behind; dropping a result \
                         payload (the model output is wrong for that expert)",
                        bell.depth()
                    )
                });
            }
        }
    }

    impl Drop for ResultGuard {
        fn drop(&mut self) {
            self.publish(None);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Barrier, Mutex};
    use std::time::{Duration, Instant};

    use super::Executor;

    fn wait_until(cond: impl Fn() -> bool) {
        let deadline = Instant::now() + Duration::from_secs(2);
        while !cond() {
            assert!(Instant::now() < deadline, "timed out waiting for executor");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn foreground_runs_strictly_fifo() {
        let exec = Executor::new(8);
        let log = Arc::new(Mutex::new(Vec::new()));
        for i in 0..8usize {
            let log = Arc::clone(&log);
            exec.submit_foreground(Box::new(move || log.lock().unwrap().push(i)));
        }
        wait_until(|| log.lock().unwrap().len() == 8);
        assert_eq!(*log.lock().unwrap(), (0..8).collect::<Vec<_>>());
    }

    #[test]
    fn idle_lane_waits_for_foreground_idle_and_respects_quiesce_and_bound() {
        let exec = Executor::new(2);
        let fg_started = Arc::new(Barrier::new(2));
        let fg_release = Arc::new(Barrier::new(2));
        let idle_ran = Arc::new(AtomicUsize::new(0));

        {
            let s = Arc::clone(&fg_started);
            let r = Arc::clone(&fg_release);
            exec.submit_foreground(Box::new(move || {
                s.wait();
                r.wait();
            }));
        }
        fg_started.wait();

        let c1 = Arc::clone(&idle_ran);
        let c2 = Arc::clone(&idle_ran);
        let c3 = Arc::clone(&idle_ran);
        assert!(exec.submit_idle(Box::new(move || {
            c1.fetch_add(1, Ordering::SeqCst);
        })));
        assert!(exec.submit_idle(Box::new(move || {
            c2.fetch_add(1, Ordering::SeqCst);
        })));
        assert!(!exec.submit_idle(Box::new(move || {
            c3.fetch_add(1, Ordering::SeqCst);
        })));

        std::thread::sleep(Duration::from_millis(10));
        assert_eq!(idle_ran.load(Ordering::SeqCst), 0);

        fg_release.wait();
        wait_until(|| idle_ran.load(Ordering::SeqCst) == 2);

        exec.quiesce_idle(true);
        let skipped = Arc::new(AtomicBool::new(false));
        let sk = Arc::clone(&skipped);
        assert!(!exec.submit_idle(Box::new(move || sk.store(true, Ordering::SeqCst))));
        assert!(!skipped.load(Ordering::SeqCst));

        exec.quiesce_idle(false);
        let resumed = Arc::new(AtomicBool::new(false));
        let rs = Arc::clone(&resumed);
        assert!(exec.submit_idle(Box::new(move || rs.store(true, Ordering::SeqCst))));
        wait_until(|| resumed.load(Ordering::SeqCst));
    }
}
