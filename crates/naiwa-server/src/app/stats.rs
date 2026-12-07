//! Live server telemetry: NVML GPU polling, MoE offload snapshots, tracing log ring buffer,
//! and the JSON schema served by `GET /v1/stats` (consumed by both `serve --tui` and `top`).

use std::collections::VecDeque;
use std::fmt;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use chrono::Local;
use naiwa_runtime::{EngineHandle, EngineStatsSnapshot};
use parking_lot::{Mutex, RwLock};
use serde::{Deserialize, Serialize};
use tracing::field::{Field, Visit};
use tracing::{Event, Subscriber};
use tracing_subscriber::layer::Context;
use tracing_subscriber::Layer;

/// Hardware GPU metrics sampled asynchronously via NVML (never touches CUDA streams).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct GpuStats {
    pub available: bool,
    pub device_index: u32,
    pub name: String,
    pub vram_used_bytes: u64,
    pub vram_total_bytes: u64,
    pub process_vram_bytes: Option<u64>,
    pub gpu_util_pct: u32,
    pub mem_util_pct: u32,
    pub temperature_c: u32,
    pub power_w: Option<f64>,
    pub power_limit_w: Option<f64>,
    pub sm_clock_mhz: Option<u32>,
    pub mem_clock_mhz: Option<u32>,
    pub fan_pct: Option<u32>,
    pub pcie_rx_kbps: Option<u32>,
    pub pcie_tx_kbps: Option<u32>,
}

/// Snapshot of hybrid CPU/PCIe/GPU MoE expert-cache counters from `naiwa-offload`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MoeCacheMetric {
    pub installed: bool,
    pub hits: u64,
    pub misses: u64,
    pub staged: u64,
    pub promotions: u64,
    pub pcie_misses: u64,
    pub pcie_bytes: u64,
    pub lookahead_loads: u64,
    pub swaps: u64,
    pub lookahead_dropped: u64,
    pub sync_waits: u64,
    pub result_stalls: u64,
    pub hit_rate: f64,
}

/// Full structured telemetry payload returned by `GET /v1/stats` and rendered by the TUI.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ServerStatsSnapshot {
    pub model_id: String,
    pub max_model_len: usize,
    pub listen_addr: String,
    pub pid: u32,
    pub timestamp_unix_ms: u64,
    pub engine: EngineStatsSnapshot,
    pub moe_cache: MoeCacheMetric,
    pub gpu: GpuStats,
    pub logs: Vec<String>,
}

/// Thread-safe bounded ring buffer capturing `tracing` log lines for the TUI and `/v1/stats`.
#[derive(Clone)]
pub struct LogRingBuffer {
    cap: usize,
    lines: Arc<Mutex<VecDeque<String>>>,
    echo_stderr: Arc<AtomicBool>,
}

impl LogRingBuffer {
    pub fn new(cap: usize, echo_stderr: bool) -> Self {
        Self {
            cap: cap.max(16),
            lines: Arc::new(Mutex::new(VecDeque::with_capacity(cap.min(512)))),
            echo_stderr: Arc::new(AtomicBool::new(echo_stderr)),
        }
    }

    /// Stop echoing captured log lines to stderr (called right before entering TUI alternate screen).
    pub fn mute_stderr(&self) {
        self.echo_stderr.store(false, Ordering::Relaxed);
    }

    pub fn push(&self, line: String) {
        if self.echo_stderr.load(Ordering::Relaxed) {
            eprintln!("{line}");
        }
        let mut guard = self.lines.lock();
        if guard.len() >= self.cap {
            guard.pop_front();
        }
        guard.push_back(line);
    }

    pub fn tail(&self, n: usize) -> Vec<String> {
        let guard = self.lines.lock();
        let skip = guard.len().saturating_sub(n);
        guard.iter().skip(skip).cloned().collect()
    }
}

struct MessageVisitor {
    message: Option<String>,
    fields: Vec<(String, String)>,
}

impl MessageVisitor {
    fn new() -> Self {
        Self {
            message: None,
            fields: Vec::new(),
        }
    }

    fn finish(self) -> String {
        let mut out = self.message.unwrap_or_default();
        for (k, v) in self.fields {
            if !out.is_empty() {
                out.push(' ');
            }
            out.push_str(&k);
            out.push('=');
            out.push_str(&v);
        }
        out
    }
}

impl Visit for MessageVisitor {
    fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
        if field.name() == "message" {
            self.message = Some(format!("{value:?}"));
        } else {
            self.fields
                .push((field.name().to_string(), format!("{value:?}")));
        }
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        if field.name() == "message" {
            self.message = Some(value.to_string());
        } else {
            self.fields
                .push((field.name().to_string(), value.to_string()));
        }
    }
}

/// `tracing_subscriber::Layer` that appends formatted log lines into a [`LogRingBuffer`].
pub struct LogRingLayer {
    buf: LogRingBuffer,
}

impl LogRingLayer {
    pub fn new(buf: LogRingBuffer) -> Self {
        Self { buf }
    }
}

impl<S: Subscriber> Layer<S> for LogRingLayer {
    fn on_event(&self, event: &Event<'_>, _ctx: Context<'_, S>) {
        let mut visitor = MessageVisitor::new();
        event.record(&mut visitor);
        let msg = visitor.finish();
        if msg.is_empty() {
            return;
        }
        let ts = Local::now().format("%H:%M:%S");
        let level = *event.metadata().level();
        let line = format!("{ts} {:>5} {msg}", level.as_str());
        self.buf.push(line);
    }
}

/// Background NVML poller keeping a fresh [`GpuStats`] snapshot at 2 Hz with zero CUDA sync.
#[derive(Clone)]
pub struct GpuMonitor {
    latest: Arc<RwLock<GpuStats>>,
    stop: Arc<AtomicBool>,
}

impl GpuMonitor {
    pub fn start(device_index: u32) -> Self {
        let latest = Arc::new(RwLock::new(GpuStats {
            device_index,
            ..GpuStats::default()
        }));
        let stop = Arc::new(AtomicBool::new(false));
        let latest_bg = Arc::clone(&latest);
        let stop_bg = Arc::clone(&stop);
        let pid = std::process::id();

        let _ = std::thread::Builder::new()
            .name("naiwa-nvml".to_string())
            .spawn(move || poll_nvml_loop(device_index, pid, latest_bg, stop_bg));

        Self { latest, stop }
    }

    pub fn snapshot(&self) -> GpuStats {
        self.latest.read().clone()
    }

    pub fn shutdown(&self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

fn resolve_nvml_device_index(logical_index: u32) -> u32 {
    if let Ok(vis) = std::env::var("CUDA_VISIBLE_DEVICES") {
        let entries: Vec<&str> = vis
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if let Some(entry) = entries.get(logical_index as usize) {
            if let Ok(phys) = entry.parse::<u32>() {
                return phys;
            }
        }
    }
    logical_index
}

fn poll_nvml_loop(
    logical_index: u32,
    pid: u32,
    latest: Arc<RwLock<GpuStats>>,
    stop: Arc<AtomicBool>,
) {
    use nvml_wrapper::enum_wrappers::device::{Clock, PcieUtilCounter, TemperatureSensor};
    use nvml_wrapper::enums::device::UsedGpuMemory;
    use nvml_wrapper::Nvml;

    let Ok(nvml) = Nvml::init() else {
        return;
    };
    let phys_index = resolve_nvml_device_index(logical_index);
    let Ok(device) = nvml.device_by_index(phys_index) else {
        return;
    };
    let name = device.name().unwrap_or_else(|_| format!("GPU #{phys_index}"));
    let power_limit_w = device
        .power_management_limit()
        .ok()
        .map(|mw| mw as f64 / 1000.0);

    while !stop.load(Ordering::Relaxed) {
        let mut stats = GpuStats {
            available: true,
            device_index: phys_index,
            name: name.clone(),
            power_limit_w,
            ..GpuStats::default()
        };
        if let Ok(mem) = device.memory_info() {
            stats.vram_used_bytes = mem.used;
            stats.vram_total_bytes = mem.total;
        }
        if let Ok(util) = device.utilization_rates() {
            stats.gpu_util_pct = util.gpu;
            stats.mem_util_pct = util.memory;
        }
        if let Ok(temp) = device.temperature(TemperatureSensor::Gpu) {
            stats.temperature_c = temp;
        }
        if let Ok(mw) = device.power_usage() {
            stats.power_w = Some(mw as f64 / 1000.0);
        }
        if let Ok(mhz) = device.clock_info(Clock::SM) {
            stats.sm_clock_mhz = Some(mhz);
        }
        if let Ok(mhz) = device.clock_info(Clock::Memory) {
            stats.mem_clock_mhz = Some(mhz);
        }
        if let Ok(fan) = device.fan_speed(0) {
            stats.fan_pct = Some(fan);
        }
        if let Ok(rx) = device.pcie_throughput(PcieUtilCounter::Receive) {
            stats.pcie_rx_kbps = Some(rx);
        }
        if let Ok(tx) = device.pcie_throughput(PcieUtilCounter::Send) {
            stats.pcie_tx_kbps = Some(tx);
        }
        if let Ok(procs) = device.running_compute_processes() {
            for p in procs {
                if p.pid == pid {
                    if let UsedGpuMemory::Used(bytes) = p.used_gpu_memory {
                        stats.process_vram_bytes = Some(bytes);
                    }
                    break;
                }
            }
        }

        *latest.write() = stats;

        for _ in 0..5 {
            if stop.load(Ordering::Relaxed) {
                break;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }
}

/// Snapshot MoE offload counters non-destructively (returns `installed: false` on CPU-only builds).
pub fn snapshot_moe_cache() -> MoeCacheMetric {
    #[cfg(feature = "cuda")]
    {
        let s = naiwa_offload::stats::snapshot_cache_stats();
        let total = s.hits + s.misses + s.staged;
        let hit_rate = if total > 0 {
            s.hits as f64 / total as f64
        } else {
            0.0
        };
        MoeCacheMetric {
            installed: s.installed,
            hits: s.hits,
            misses: s.misses,
            staged: s.staged,
            promotions: s.promotions,
            pcie_misses: s.pcie_misses,
            pcie_bytes: s.pcie_bytes,
            lookahead_loads: s.lookahead_loads,
            swaps: s.swaps,
            lookahead_dropped: s.lookahead_dropped,
            sync_waits: s.sync_waits,
            result_stalls: s.result_stalls,
            hit_rate,
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        MoeCacheMetric::default()
    }
}

/// Collect a complete [`ServerStatsSnapshot`] for `GET /v1/stats` and in-process `--tui`.
pub fn collect_server_stats(
    engine: &EngineHandle,
    gpu: &GpuMonitor,
    logs: &LogRingBuffer,
    listen_addr: &str,
    log_tail: usize,
) -> ServerStatsSnapshot {
    let timestamp_unix_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64);
    ServerStatsSnapshot {
        model_id: engine.model_id().to_string(),
        max_model_len: engine.max_model_len(),
        listen_addr: listen_addr.to_string(),
        pid: std::process::id(),
        timestamp_unix_ms,
        engine: engine.metrics().snapshot(),
        moe_cache: snapshot_moe_cache(),
        gpu: gpu.snapshot(),
        logs: logs.tail(log_tail),
    }
}
