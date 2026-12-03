//! Minimal spin-wait CPU task pool with borrowed stack callbacks and optional core pinning.
//!
//! Safety invariant: `Pool::run` holds `serial` and waits until every worker increments `done`
//! before returning, guaranteeing the stack-allocated `Job` outlives all worker dereferences.

use std::any::Any;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering::*};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

pub type Callback<'a> = &'a (dyn Fn(usize) + Sync + Send);
type Panic = Box<dyn Any + Send>;

struct Job<'a> {
    n: usize,
    f: Callback<'a>,
}

struct Shared {
    epoch: AtomicUsize,         // Release/Acquire generation fencing `job`, `next`, `done`
    job: AtomicUsize,           // `*const Job<'_>` as usize, or 0 for shutdown
    next: AtomicUsize,          // work-stealing item cursor
    done: AtomicUsize,          // workers finished with current epoch
    lock: Mutex<Option<Panic>>, // guards Condvar sleep and records first panic
    wake: Condvar,
}

impl Shared {
    fn publish(&self, job: usize) {
        self.job.store(job, Relaxed);
        self.epoch.fetch_add(1, Release);
        let _g = self.lock.lock().unwrap();
        self.wake.notify_all();
    }
}

struct Pool {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
    serial: Mutex<()>,
    pin_cores: bool,
}

impl Pool {
    fn new(workers: usize, spin: Option<Duration>, pin_cores: bool) -> Self {
        assert!(workers > 0);
        let shared = Arc::new(Shared {
            epoch: AtomicUsize::new(0),
            job: AtomicUsize::new(0),
            next: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            lock: Mutex::new(None),
            wake: Condvar::new(),
        });
        let workers = (0..workers)
            .map(|id| {
                let s = Arc::clone(&shared);
                thread::Builder::new()
                    .name(format!("moe-spin-{id}"))
                    .spawn(move || {
                        if pin_cores {
                            pin(id + 1);
                        }
                        let mut seen = 0;
                        loop {
                            seen = wait_epoch(&s, seen, spin);
                            let ptr = s.job.load(Relaxed);
                            if ptr == 0 {
                                return;
                            }
                            // SAFETY: `run()` keeps `Job` alive until `done == workers.len()`.
                            drain(&s, unsafe { &*(ptr as *const Job<'_>) });
                            s.done.fetch_add(1, Release);
                        }
                    })
                    .expect("spawn CPU spin worker")
            })
            .collect();
        Self {
            shared,
            workers,
            serial: Mutex::new(()),
            pin_cores,
        }
    }

    fn run(&self, n: usize, f: Callback<'_>) {
        if n == 0 {
            return;
        }
        let guard = self.serial.lock().unwrap();
        if self.pin_cores {
            thread_local! { static PINNED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }
            PINNED.with(|p| {
                if !p.replace(true) {
                    pin(0);
                }
            });
        }
        let job = Job { n, f };
        let s = &self.shared;
        s.next.store(0, Relaxed);
        s.done.store(0, Relaxed);
        s.publish((&job as *const Job<'_>) as usize);
        if self.pin_cores {
            drain(s, &job);
        }
        while s.done.load(Acquire) != self.workers.len() {
            std::hint::spin_loop();
        }
        let failure = s.lock.lock().unwrap().take();
        drop(guard);
        if let Some(panic) = failure {
            resume_unwind(panic);
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.publish(0);
        for w in self.workers.drain(..) {
            w.join().unwrap();
        }
    }
}

fn wait_epoch(s: &Shared, seen: usize, spin: Option<Duration>) -> usize {
    let deadline = spin.map(|limit| Instant::now() + limit);
    let mut polls = 0usize;
    loop {
        let e = s.epoch.load(Acquire);
        if e != seen {
            return e;
        }
        polls = polls.wrapping_add(1);
        if polls & 1023 == 0 && deadline.is_some_and(|d| Instant::now() >= d) {
            let mut g = s.lock.lock().unwrap();
            loop {
                let e = s.epoch.load(Acquire);
                if e != seen {
                    return e;
                }
                g = s.wake.wait(g).unwrap();
            }
        }
        std::hint::spin_loop();
    }
}

fn drain(s: &Shared, job: &Job<'_>) {
    let res = catch_unwind(AssertUnwindSafe(|| loop {
        let i = s.next.fetch_add(1, Relaxed);
        if i >= job.n {
            break;
        }
        (job.f)(i);
    }));
    if let Err(panic) = res {
        let mut slot = s.lock.lock().unwrap();
        if slot.is_none() {
            *slot = Some(panic);
        }
    }
}

fn pin(cpu: usize) {
    #[cfg(target_os = "linux")]
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        libc::CPU_SET(cpu, &mut set);
        assert_eq!(
            libc::sched_setaffinity(0, std::mem::size_of_val(&set), &set),
            0,
            "pin CPU {cpu}: {}",
            std::io::Error::last_os_error()
        );
    }
    #[cfg(not(target_os = "linux"))]
    let _ = cpu;
}

pub fn dispatch(n: usize, f: Callback<'_>) {
    static POOL: OnceLock<Pool> = OnceLock::new();
    POOL.get_or_init(|| {
        let cfg = crate::config::runtime();
        let workers = cfg.cpu_moe_threads;
        if cfg.cpu_physical_layout {
            assert_eq!(workers, 5, "physical layout requires five workers plus caller");
        }
        Pool::new(workers, cfg.spin_budget(), cfg.cpu_physical_layout)
    })
    .run(n, f);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "isolated dispatcher installation; run this test alone"]
    fn fused_quantized_output_matches_rayon_bits() {
        use candle_core::{
            quantized::{GgmlDType, QTensor},
            Device, Tensor,
        };
        use naiwa_quant::gguf::fused_cpu::{fused_moe_decode, install_task_dispatcher};
        let mk = |n, k, seed: f32| {
            let v: Vec<_> = (0..4 * n * k)
                .map(|i| (i as f32 * seed).sin() * 0.1)
                .collect();
            QTensor::quantize(
                &Tensor::from_vec(v, (4, n, k), &Device::Cpu).unwrap(),
                GgmlDType::Q4_0,
            )
            .unwrap()
        };
        let (g, u, d) = (mk(64, 256, 0.01), mk(64, 256, 0.02), mk(256, 64, 0.03));
        let x: Vec<_> = (0..3 * 256).map(|i| (i as f32 * 0.015).cos()).collect();
        let ids = [0, 1, 2, 1, 3, 0, 2, 3, 1];
        let weights = [0.5, 0.3, 0.2, 0.4, 0.6, 0.0, 0.2, 0.3, 0.5];
        let reference = fused_moe_decode(&g, &u, &d, &x, &ids, &weights, 3)
            .unwrap()
            .unwrap();
        install_task_dispatcher(Some(dispatch));
        for _ in 0..100 {
            let actual = fused_moe_decode(&g, &u, &d, &x, &ids, &weights, 3)
                .unwrap()
                .unwrap();
            assert_eq!(
                actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                reference.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn repeated_borrowed_batches_exactly_once() {
        for spin in [Some(Duration::ZERO), Some(Duration::from_micros(1000)), None] {
            let pool = Pool::new(4, spin, false);
            for batch in 0..200 {
                let values: Vec<_> = (0..batch % 37).map(|_| AtomicUsize::new(0)).collect();
                pool.run(values.len(), &|i| {
                    values[i].fetch_add(1, Relaxed);
                });
                assert!(values.iter().all(|v| v.load(Relaxed) == 1));
                if batch % 50 == 0 {
                    thread::sleep(Duration::from_millis(2));
                }
            }
        }
    }

    #[test]
    fn panic_waits_for_workers_and_pool_remains_usable() {
        let pool = Pool::new(4, Some(Duration::from_micros(50)), false);
        assert!(catch_unwind(AssertUnwindSafe(|| pool.run(20, &|i| {
            if i == 3 {
                panic!("test")
            }
        })))
        .is_err());
        let done = AtomicUsize::new(0);
        pool.run(25, &|_| {
            done.fetch_add(1, Relaxed);
        });
        assert_eq!(done.load(Relaxed), 25);
    }
}
