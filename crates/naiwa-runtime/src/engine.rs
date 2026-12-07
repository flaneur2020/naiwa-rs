//! Continuous-batching + chunked-prefill + Built-in MTP async inference engine.
//!
//! Runs a dedicated synchronous CUDA worker thread owning `Qwen4ExpModel`, `HybridCache`, and
//! `BlockManager`, driven by async HTTP handlers over `tokio::sync::mpsc` channels.

use std::collections::VecDeque;
use std::sync::{
    atomic::{AtomicU64, AtomicUsize, Ordering},
    Arc, Mutex,
};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use candle_core::Tensor;
use naiwa_dflash2::{DFlash2DraftModel, DFlash2PrefixSnapshot};
use naiwa_models::{
    ForwardInput, ForwardKind, HybridCache, HybridPrefixSnapshot, KvOffloadConfig, KvOffloadStats,
    KvOffloadStatsSnapshot, Qwen4ExpModel,
};
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;

use crate::block_manager::{BlockManager, DEFAULT_BLOCK_SIZE};
use crate::dflash::{dflash_draft_block, dflash_verify_block, DFlashSeqState};
use crate::mtp::{
    mtp_chain_drafts, mtp_warmup_chunk, verify_drafts, MtpConfig, MtpSeqState, MtpStats,
};
use crate::sampler::{Sampler, SamplingParams};
use crate::tokenizer::{GgufTokenizer, StreamDecoder};

pub const DEFAULT_MAX_NUM_BATCHED_TOKENS: usize = 4096;
pub const DEFAULT_MAX_PREFILL_CHUNK_TOKENS: usize = 2048;
pub const DEFAULT_MAX_DECODE_STEPS_BEFORE_PREFILL: usize = 4;

/// Runtime configuration for the inference engine.
#[derive(Clone, Debug)]
pub struct EngineConfig {
    pub max_seqs: usize,
    pub max_num_batched_tokens: usize,
    pub max_prefill_chunk_tokens: usize,
    pub max_decode_steps_before_prefill: usize,
    pub num_blocks: usize,
    pub block_size: usize,
    pub default_seed: u64,
    pub mtp: Option<MtpConfig>,
    /// Optional DFlash2 draft block size override (defaults to draft checkpoint `block_size`).
    pub dflash_block_size: Option<usize>,
    /// Maximum number of host-RAM hybrid prompt prefix snapshots (`0` disables prefix caching).
    pub prefix_cache_n: usize,
    /// Optional live prompt-chunk ceiling updated by `naiwa-offload::PrefillStreams`.
    pub prompt_step_ceiling: Option<Arc<AtomicUsize>>,
    /// Optional host-RAM sparse KV offload configuration (`--kv-offload`).
    pub kv_offload: Option<KvOffloadConfig>,
    /// Optional runtime context length cap (`--max-model-len`).
    pub max_model_len: Option<usize>,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            max_seqs: 4,
            max_num_batched_tokens: DEFAULT_MAX_NUM_BATCHED_TOKENS,
            max_prefill_chunk_tokens: DEFAULT_MAX_PREFILL_CHUNK_TOKENS,
            max_decode_steps_before_prefill: DEFAULT_MAX_DECODE_STEPS_BEFORE_PREFILL,
            num_blocks: 128,
            block_size: DEFAULT_BLOCK_SIZE,
            default_seed: 0,
            mtp: None,
            dflash_block_size: None,
            prefix_cache_n: 0,
            prompt_step_ceiling: None,
            kv_offload: None,
            max_model_len: None,
        }
    }
}

/// Reason a sequence finished generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
}

impl FinishReason {
    pub fn as_openai_str(self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
        }
    }

    pub fn as_anthropic_str(self) -> &'static str {
        match self {
            Self::Stop => "end_turn",
            Self::Length => "max_tokens",
        }
    }
}

/// Streamed events emitted from the engine worker back to an HTTP request handler.
#[derive(Debug, Clone)]
pub enum StreamEvent {
    Token {
        id: u32,
        text: String,
    },
    Done {
        finish_reason: FinishReason,
        prompt_tokens: usize,
        completion_tokens: usize,
        ttft_ms: f64,
        total_ms: f64,
    },
    Error(String),
}

/// Request submitted to [`EngineHandle::generate`].
pub struct GenerationRequest {
    pub prompt_tokens: Vec<u32>,
    pub sampling: SamplingParams,
}

/// Serializable KV-offload counter snapshot for `/v1/stats` and TUI.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct KvOffloadMetric {
    pub hits: u64,
    pub misses: u64,
    pub staged_bytes: u64,
    pub d2h_bytes: u64,
    pub promotions: u64,
    pub evictions: u64,
    pub overflow_splits: u64,
    pub hit_rate: f64,
}

/// Summary of one completed inference request for rolling history & percentile calculation.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RequestMetric {
    pub id: u64,
    pub prompt_tokens: usize,
    pub cached_prompt_tokens: usize,
    pub completion_tokens: usize,
    pub ttft_ms: f64,
    pub tpot_ms: f64,
    pub decode_tps: f64,
    pub prefill_tps: f64,
    pub total_ms: f64,
    pub spec_steps: u64,
    pub spec_drafted: u64,
    pub spec_accepted: u64,
    pub finish_reason: String,
    pub finished_at_unix_ms: u64,
}

/// Live status of an in-flight request (prefilling or decoding).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ActiveRequestMetric {
    pub id: u64,
    pub phase: String,
    pub prompt_tokens: usize,
    pub prompt_cursor: usize,
    pub generated_tokens: usize,
    pub max_tokens: usize,
    pub elapsed_ms: f64,
    pub live_tps: f64,
}

/// Point-in-time structured snapshot of engine metrics for `/v1/stats` and the TUI.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct EngineStatsSnapshot {
    pub uptime_secs: f64,
    pub spec_mode: String,
    pub requests_total: u64,
    pub requests_active: u64,
    pub requests_queued: u64,
    pub prompt_tokens_total: u64,
    pub completion_tokens_total: u64,
    pub live_generated_tokens: u64,
    pub kv_blocks_used: u64,
    pub kv_blocks_total: u64,
    pub kv_block_size: usize,
    pub prefix_cache_hits: u64,
    pub prefix_cache_misses: u64,
    pub prefix_cache_slots_used: u64,
    pub prefix_cache_slots_total: u64,
    pub spec_steps: u64,
    pub spec_drafted: u64,
    pub spec_accepted: u64,
    pub spec_accept_rate: f64,
    pub spec_mean_accept_len: f64,
    pub spec_verify_ms_avg: f64,
    pub spec_draft_ms_avg: f64,
    pub last_ttft_ms: f64,
    pub last_tpot_ms: f64,
    pub last_decode_tps: f64,
    pub last_prefill_tps: f64,
    pub p50_ttft_ms: f64,
    pub p95_ttft_ms: f64,
    pub p50_tpot_ms: f64,
    pub kv_offload: Option<KvOffloadMetric>,
    pub active_requests: Vec<ActiveRequestMetric>,
    pub recent_requests: Vec<RequestMetric>,
}

const RECENT_REQUEST_HISTORY_CAP: usize = 32;

fn store_f64_atomic(cell: &AtomicU64, val: f64) {
    cell.store(val.to_bits(), Ordering::Relaxed);
}

fn load_f64_atomic(cell: &AtomicU64) -> f64 {
    f64::from_bits(cell.load(Ordering::Relaxed))
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn unix_ms_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

/// Lightweight Prometheus-compatible counters and live telemetry maintained by the engine.
pub struct EngineMetrics {
    pub started_at: Instant,
    pub spec_mode: String,
    pub kv_block_size: usize,
    pub requests_total: AtomicU64,
    pub requests_active: AtomicU64,
    pub requests_queued: AtomicU64,
    pub prompt_tokens_total: AtomicU64,
    pub completion_tokens_total: AtomicU64,
    pub live_generated_tokens: AtomicU64,
    pub kv_blocks_used: AtomicU64,
    pub kv_blocks_total: AtomicU64,
    pub prefix_cache_hits: AtomicU64,
    pub prefix_cache_misses: AtomicU64,
    pub prefix_cache_slots_used: AtomicU64,
    pub prefix_cache_slots_total: AtomicU64,
    pub mtp: MtpStats,
    pub spec_verify_us_total: AtomicU64,
    pub spec_draft_us_total: AtomicU64,
    pub last_ttft_ms_bits: AtomicU64,
    pub last_tpot_ms_bits: AtomicU64,
    pub last_decode_tps_bits: AtomicU64,
    pub last_prefill_tps_bits: AtomicU64,
    pub kv_offload: Option<Arc<KvOffloadStats>>,
    recent_requests: Mutex<VecDeque<RequestMetric>>,
    active_requests: Mutex<Vec<ActiveRequestMetric>>,
}

impl Default for EngineMetrics {
    fn default() -> Self {
        Self {
            started_at: Instant::now(),
            spec_mode: "none".to_string(),
            kv_block_size: DEFAULT_BLOCK_SIZE,
            requests_total: AtomicU64::new(0),
            requests_active: AtomicU64::new(0),
            requests_queued: AtomicU64::new(0),
            prompt_tokens_total: AtomicU64::new(0),
            completion_tokens_total: AtomicU64::new(0),
            live_generated_tokens: AtomicU64::new(0),
            kv_blocks_used: AtomicU64::new(0),
            kv_blocks_total: AtomicU64::new(0),
            prefix_cache_hits: AtomicU64::new(0),
            prefix_cache_misses: AtomicU64::new(0),
            prefix_cache_slots_used: AtomicU64::new(0),
            prefix_cache_slots_total: AtomicU64::new(0),
            mtp: MtpStats::default(),
            spec_verify_us_total: AtomicU64::new(0),
            spec_draft_us_total: AtomicU64::new(0),
            last_ttft_ms_bits: AtomicU64::new(0.0_f64.to_bits()),
            last_tpot_ms_bits: AtomicU64::new(0.0_f64.to_bits()),
            last_decode_tps_bits: AtomicU64::new(0.0_f64.to_bits()),
            last_prefill_tps_bits: AtomicU64::new(0.0_f64.to_bits()),
            kv_offload: None,
            recent_requests: Mutex::new(VecDeque::with_capacity(RECENT_REQUEST_HISTORY_CAP)),
            active_requests: Mutex::new(Vec::new()),
        }
    }
}

impl EngineMetrics {
    pub fn record_request(&self, metric: RequestMetric) {
        store_f64_atomic(&self.last_ttft_ms_bits, metric.ttft_ms);
        if metric.tpot_ms > 0.0 {
            store_f64_atomic(&self.last_tpot_ms_bits, metric.tpot_ms);
            store_f64_atomic(&self.last_decode_tps_bits, metric.decode_tps);
        }
        if metric.prefill_tps > 0.0 {
            store_f64_atomic(&self.last_prefill_tps_bits, metric.prefill_tps);
        }
        let mut hist = self
            .recent_requests
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if hist.len() >= RECENT_REQUEST_HISTORY_CAP {
            hist.pop_front();
        }
        hist.push_back(metric);
    }

    /// Reset cumulative session counters and request history while preserving live gauges.
    pub fn reset_session_stats(&self) {
        self.requests_total.store(0, Ordering::Relaxed);
        self.prompt_tokens_total.store(0, Ordering::Relaxed);
        self.completion_tokens_total.store(0, Ordering::Relaxed);
        self.live_generated_tokens.store(0, Ordering::Relaxed);
        self.prefix_cache_hits.store(0, Ordering::Relaxed);
        self.prefix_cache_misses.store(0, Ordering::Relaxed);
        self.mtp.steps.store(0, Ordering::Relaxed);
        self.mtp.drafted_tokens.store(0, Ordering::Relaxed);
        self.mtp.accepted_tokens.store(0, Ordering::Relaxed);
        self.spec_verify_us_total.store(0, Ordering::Relaxed);
        self.spec_draft_us_total.store(0, Ordering::Relaxed);
        store_f64_atomic(&self.last_ttft_ms_bits, 0.0);
        store_f64_atomic(&self.last_tpot_ms_bits, 0.0);
        store_f64_atomic(&self.last_decode_tps_bits, 0.0);
        store_f64_atomic(&self.last_prefill_tps_bits, 0.0);
        self.recent_requests
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }

    /// Point-in-time structured metrics snapshot for `/v1/stats` and the TUI.
    pub fn snapshot(&self) -> EngineStatsSnapshot {
        let spec_steps = self.mtp.steps.load(Ordering::Relaxed);
        let spec_drafted = self.mtp.drafted_tokens.load(Ordering::Relaxed);
        let spec_accepted = self.mtp.accepted_tokens.load(Ordering::Relaxed);
        let spec_accept_rate = if spec_drafted > 0 {
            spec_accepted as f64 / spec_drafted as f64
        } else {
            0.0
        };
        let spec_mean_accept_len = if spec_steps > 0 {
            1.0 + (spec_accepted as f64 / spec_steps as f64)
        } else {
            0.0
        };
        let spec_verify_ms_avg = if spec_steps > 0 {
            (self.spec_verify_us_total.load(Ordering::Relaxed) as f64 / spec_steps as f64) / 1000.0
        } else {
            0.0
        };
        let spec_draft_ms_avg = if spec_steps > 0 {
            (self.spec_draft_us_total.load(Ordering::Relaxed) as f64 / spec_steps as f64) / 1000.0
        } else {
            0.0
        };

        let recent_requests: Vec<RequestMetric> = self
            .recent_requests
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .cloned()
            .collect();
        let active_requests: Vec<ActiveRequestMetric> = self
            .active_requests
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();

        let mut ttfts: Vec<f64> = recent_requests
            .iter()
            .map(|r| r.ttft_ms)
            .filter(|v| v.is_finite() && *v > 0.0)
            .collect();
        ttfts.sort_by(|a, b| a.total_cmp(b));
        let mut tpots: Vec<f64> = recent_requests
            .iter()
            .map(|r| r.tpot_ms)
            .filter(|v| v.is_finite() && *v > 0.0)
            .collect();
        tpots.sort_by(|a, b| a.total_cmp(b));

        let kv_offload = self.kv_offload.as_ref().map(|s| {
            let snap = s.snapshot();
            KvOffloadMetric {
                hits: snap.hits,
                misses: snap.misses,
                staged_bytes: snap.staged_bytes,
                d2h_bytes: snap.d2h_bytes,
                promotions: snap.promotions,
                evictions: snap.evictions,
                overflow_splits: snap.overflow_splits,
                hit_rate: snap.hit_rate(),
            }
        });

        EngineStatsSnapshot {
            uptime_secs: self.started_at.elapsed().as_secs_f64(),
            spec_mode: self.spec_mode.clone(),
            requests_total: self.requests_total.load(Ordering::Relaxed),
            requests_active: self.requests_active.load(Ordering::Relaxed),
            requests_queued: self.requests_queued.load(Ordering::Relaxed),
            prompt_tokens_total: self.prompt_tokens_total.load(Ordering::Relaxed),
            completion_tokens_total: self.completion_tokens_total.load(Ordering::Relaxed),
            live_generated_tokens: self.live_generated_tokens.load(Ordering::Relaxed),
            kv_blocks_used: self.kv_blocks_used.load(Ordering::Relaxed),
            kv_blocks_total: self.kv_blocks_total.load(Ordering::Relaxed),
            kv_block_size: self.kv_block_size,
            prefix_cache_hits: self.prefix_cache_hits.load(Ordering::Relaxed),
            prefix_cache_misses: self.prefix_cache_misses.load(Ordering::Relaxed),
            prefix_cache_slots_used: self.prefix_cache_slots_used.load(Ordering::Relaxed),
            prefix_cache_slots_total: self.prefix_cache_slots_total.load(Ordering::Relaxed),
            spec_steps,
            spec_drafted,
            spec_accepted,
            spec_accept_rate,
            spec_mean_accept_len,
            spec_verify_ms_avg,
            spec_draft_ms_avg,
            last_ttft_ms: load_f64_atomic(&self.last_ttft_ms_bits),
            last_tpot_ms: load_f64_atomic(&self.last_tpot_ms_bits),
            last_decode_tps: load_f64_atomic(&self.last_decode_tps_bits),
            last_prefill_tps: load_f64_atomic(&self.last_prefill_tps_bits),
            p50_ttft_ms: percentile_sorted(&ttfts, 0.50),
            p95_ttft_ms: percentile_sorted(&ttfts, 0.95),
            p50_tpot_ms: percentile_sorted(&tpots, 0.50),
            kv_offload,
            active_requests,
            recent_requests,
        }
    }

    /// Render lightweight Prometheus text exposition for `GET /metrics`.
    pub fn render_prometheus(&self) -> String {
        let reqs = self.requests_total.load(Ordering::Relaxed);
        let active = self.requests_active.load(Ordering::Relaxed);
        let ptok = self.prompt_tokens_total.load(Ordering::Relaxed);
        let ctok = self.completion_tokens_total.load(Ordering::Relaxed);
        let used = self.kv_blocks_used.load(Ordering::Relaxed);
        let total = self.kv_blocks_total.load(Ordering::Relaxed);
        let mtp_steps = self.mtp.steps.load(Ordering::Relaxed);
        let mtp_draft = self.mtp.drafted_tokens.load(Ordering::Relaxed);
        let mtp_acc = self.mtp.accepted_tokens.load(Ordering::Relaxed);
        let mut s = format!(
            "# HELP naiwa_requests_total Total inference requests received\n\
             # TYPE naiwa_requests_total counter\n\
             naiwa_requests_total {reqs}\n\
             # HELP naiwa_requests_active Currently running or queued requests\n\
             # TYPE naiwa_requests_active gauge\n\
             naiwa_requests_active {active}\n\
             # HELP naiwa_prompt_tokens_total Total prompt tokens processed\n\
             # TYPE naiwa_prompt_tokens_total counter\n\
             naiwa_prompt_tokens_total {ptok}\n\
             # HELP naiwa_completion_tokens_total Total completion tokens generated\n\
             # TYPE naiwa_completion_tokens_total counter\n\
             naiwa_completion_tokens_total {ctok}\n\
             # HELP naiwa_kv_blocks_used Currently allocated paged KV blocks\n\
             # TYPE naiwa_kv_blocks_used gauge\n\
             naiwa_kv_blocks_used {used}\n\
             # HELP naiwa_kv_blocks_total Total paged KV blocks in pool\n\
             # TYPE naiwa_kv_blocks_total gauge\n\
             naiwa_kv_blocks_total {total}\n\
             # HELP naiwa_mtp_steps_total Total Built-in MTP verify steps\n\
             # TYPE naiwa_mtp_steps_total counter\n\
             naiwa_mtp_steps_total {mtp_steps}\n\
             # HELP naiwa_mtp_drafted_tokens_total Total MTP drafted tokens\n\
             # TYPE naiwa_mtp_drafted_tokens_total counter\n\
             naiwa_mtp_drafted_tokens_total {mtp_draft}\n\
             # HELP naiwa_mtp_accepted_tokens_total Total MTP accepted draft tokens\n\
             # TYPE naiwa_mtp_accepted_tokens_total counter\n\
             naiwa_mtp_accepted_tokens_total {mtp_acc}\n"
        );
        if let Some(kv) = &self.kv_offload {
            let snap = kv.snapshot();
            s.push_str(&format!(
                "# HELP naiwa_kv_offload_hits_total GPU-resident QSA block hits\n\
                 # TYPE naiwa_kv_offload_hits_total counter\n\
                 naiwa_kv_offload_hits_total {}\n\
                 # HELP naiwa_kv_offload_misses_total Unique host-RAM QSA block misses streamed over PCIe\n\
                 # TYPE naiwa_kv_offload_misses_total counter\n\
                 naiwa_kv_offload_misses_total {}\n\
                 # HELP naiwa_kv_offload_staged_bytes_total PCIe H2D bytes streamed for KV misses\n\
                 # TYPE naiwa_kv_offload_staged_bytes_total counter\n\
                 naiwa_kv_offload_staged_bytes_total {}\n\
                 # HELP naiwa_kv_offload_promotions_total Host-to-GPU 2-hit KV page promotions\n\
                 # TYPE naiwa_kv_offload_promotions_total counter\n\
                 naiwa_kv_offload_promotions_total {}\n",
                snap.hits, snap.misses, snap.staged_bytes, snap.promotions
            ));
        }
        s
    }
}

struct SubmittedRequest {
    req_id: u64,
    prompt_tokens: Vec<u32>,
    sampling: SamplingParams,
    tx: mpsc::UnboundedSender<StreamEvent>,
    created_at: Instant,
}

/// Cloneable async handle to the running inference engine.
#[derive(Clone)]
pub struct EngineHandle {
    model_id: String,
    tokenizer: Arc<GgufTokenizer>,
    metrics: Arc<EngineMetrics>,
    tx: mpsc::UnboundedSender<SubmittedRequest>,
    max_model_len: usize,
}

impl EngineHandle {
    /// Spawn the synchronous GPU worker thread and return an async [`EngineHandle`].
    pub fn spawn(
        model_id: String,
        model: Qwen4ExpModel,
        tokenizer: Arc<GgufTokenizer>,
        cfg: EngineConfig,
    ) -> Result<Self> {
        Self::spawn_with_dflash(model_id, model, None, tokenizer, cfg)
    }

    /// Spawn the synchronous GPU worker thread with an optional [`DFlash2DraftModel`].
    pub fn spawn_with_dflash(
        model_id: String,
        model: Qwen4ExpModel,
        dflash: Option<Arc<DFlash2DraftModel>>,
        tokenizer: Arc<GgufTokenizer>,
        cfg: EngineConfig,
    ) -> Result<Self> {
        let has_mtp = dflash.is_none() && cfg.mtp.is_some() && model.has_mtp();
        if dflash.is_none() && cfg.mtp.is_some() && !model.has_mtp() {
            anyhow::bail!("MTP enabled in EngineConfig, but model has no loaded MTP head");
        }
        let max_model_len = cfg
            .max_model_len
            .map_or(model.config().max_position_embeddings, |cap| {
                cap.min(model.config().max_position_embeddings)
            });
        let mtp_lanes = if let Some(df) = &dflash {
            cfg.dflash_block_size
                .unwrap_or(df.config().block_size)
                .clamp(2, 8)
        } else {
            cfg.mtp.as_ref().map_or(1, |m| (m.n_predict + 1).max(2))
        };
        let cache = HybridCache::new_with_options(
            model.config(),
            has_mtp,
            mtp_lanes,
            cfg.num_blocks,
            cfg.block_size,
            cfg.max_seqs,
            model.dtype(),
            model.device(),
            cfg.kv_offload,
        )
        .context("failed to allocate HybridCache")?;
        model
            .warm_aux_caches(&cache)
            .context("failed to pre-allocate QSA aux caches")?;
        let block_manager = BlockManager::new(cfg.num_blocks, cfg.block_size);

        let spec_mode = if let Some(df) = &dflash {
            let blk = cfg
                .dflash_block_size
                .unwrap_or(df.config().block_size)
                .clamp(2, 8);
            format!("dflash2 (b={blk})")
        } else if let Some(mtp) = &cfg.mtp {
            format!("mtp-{}", mtp.n_predict)
        } else {
            "none".to_string()
        };
        let kv_offload_stats = cache.kv_offload().map(|o| Arc::clone(o.stats()));
        let metrics = Arc::new(EngineMetrics {
            spec_mode,
            kv_block_size: cfg.block_size,
            kv_offload: kv_offload_stats,
            ..EngineMetrics::default()
        });
        metrics
            .kv_blocks_total
            .store(cfg.num_blocks as u64, Ordering::Relaxed);
        metrics
            .prefix_cache_slots_total
            .store(cfg.prefix_cache_n as u64, Ordering::Relaxed);

        let (tx, rx) = mpsc::unbounded_channel();
        let tok_worker = Arc::clone(&tokenizer);
        let met_worker = Arc::clone(&metrics);
        let worker_cfg = cfg.clone();

        std::thread::Builder::new()
            .name("naiwa-engine".to_string())
            .spawn(move || {
                let mut worker = EngineWorker {
                    model,
                    dflash,
                    cache,
                    bm: block_manager,
                    tokenizer: tok_worker,
                    cfg: worker_cfg,
                    metrics: met_worker,
                    waiting: VecDeque::new(),
                    prefilling: Vec::new(),
                    decoding: Vec::new(),
                    decode_steps_since_prefill: 0,
                    prefix_cache: VecDeque::new(),
                    dflash_prefix_cache: VecDeque::new(),
                };
                worker.run(rx);
            })
            .context("failed to spawn naiwa-engine thread")?;

        Ok(Self {
            model_id,
            tokenizer,
            metrics,
            tx,
            max_model_len,
        })
    }

    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    pub fn tokenizer(&self) -> &Arc<GgufTokenizer> {
        &self.tokenizer
    }

    pub fn metrics(&self) -> &Arc<EngineMetrics> {
        &self.metrics
    }

    pub fn kv_offload_stats(&self) -> Option<KvOffloadStatsSnapshot> {
        self.metrics.kv_offload.as_ref().map(|s| s.snapshot())
    }

    pub fn max_model_len(&self) -> usize {
        self.max_model_len
    }

    /// Submit a generation request and receive a stream of [`StreamEvent`]s.
    pub fn generate(
        &self,
        req: GenerationRequest,
    ) -> Result<mpsc::UnboundedReceiver<StreamEvent>> {
        let (tx, rx) = mpsc::unbounded_channel();
        let req_id = self.metrics.requests_total.fetch_add(1, Ordering::Relaxed) + 1;
        self.metrics.requests_active.fetch_add(1, Ordering::Relaxed);
        self.tx
            .send(SubmittedRequest {
                req_id,
                prompt_tokens: req.prompt_tokens,
                sampling: req.sampling,
                tx,
                created_at: Instant::now(),
            })
            .map_err(|_| anyhow::anyhow!("inference engine worker has exited"))?;
        Ok(rx)
    }
}

struct ActiveSequence {
    req_id: u64,
    prompt_tokens: Vec<u32>,
    cached_prompt_tokens: usize,
    prompt_cursor: usize,
    kv_len: usize,
    cache_slot: usize,
    block_table: Vec<u32>,
    sampler: Sampler,
    decoder: StreamDecoder,
    tx: mpsc::UnboundedSender<StreamEvent>,
    created_at: Instant,
    first_token_at: Option<Instant>,
    generated_tokens: Vec<u32>,
    emitted_text: String,
    last_token: u32,
    spec_steps: u64,
    spec_drafted: u64,
    spec_accepted: u64,
    mtp: MtpSeqState,
    dflash: Option<DFlashSeqState>,
    /// Populated on exact prompt prefix-cache hit: `(last_final_hidden, last_spec_hidden)` on device.
    cached_exact: Option<(Tensor, Option<Tensor>)>,
}

impl ActiveSequence {
    fn is_client_gone(&self) -> bool {
        self.tx.is_closed()
    }

    fn emit_token(&mut self, tokenizer: &GgufTokenizer, token_id: u32) -> Result<Option<FinishReason>> {
        if self.first_token_at.is_none() {
            self.first_token_at = Some(Instant::now());
        }
        let params = self.sampler.params();
        let is_eos = !params.ignore_eos
            && (tokenizer.is_stop_token(token_id) || params.stop_token_ids.contains(&token_id));
        if is_eos {
            let tail = self.decoder.flush(tokenizer)?;
            if !tail.is_empty() {
                self.emitted_text.push_str(&tail);
                let _ = self.tx.send(StreamEvent::Token {
                    id: token_id,
                    text: tail,
                });
            }
            return Ok(Some(FinishReason::Stop));
        }

        self.generated_tokens.push(token_id);
        self.last_token = token_id;
        let delta = self.decoder.push(tokenizer, token_id)?;
        let is_think_boundary = tokenizer.think_end_token_id() == Some(token_id)
            || tokenizer.think_start_token_id() == Some(token_id);
        if !delta.is_empty() || is_think_boundary {
            if !delta.is_empty() {
                self.emitted_text.push_str(&delta);
                // Check string stop sequences
                if !params.stop.is_empty() {
                    for stop in &params.stop {
                        if !stop.is_empty() && self.emitted_text.ends_with(stop.as_str()) {
                            let keep_delta_len = delta.len().saturating_sub(stop.len());
                            if keep_delta_len > 0 {
                                let _ = self.tx.send(StreamEvent::Token {
                                    id: token_id,
                                    text: delta[..keep_delta_len].to_string(),
                                });
                            }
                            return Ok(Some(FinishReason::Stop));
                        }
                    }
                }
            }
            let _ = self.tx.send(StreamEvent::Token {
                id: token_id,
                text: delta,
            });
        }
        if self.generated_tokens.len() >= params.max_tokens {
            let tail = self.decoder.flush(tokenizer)?;
            if !tail.is_empty() {
                let _ = self.tx.send(StreamEvent::Token {
                    id: token_id,
                    text: tail,
                });
            }
            return Ok(Some(FinishReason::Length));
        }
        Ok(None)
    }

    fn finish(self, reason: FinishReason, metrics: &EngineMetrics) {
        let total_ms = self.created_at.elapsed().as_secs_f64() * 1000.0;
        let ttft_ms = self
            .first_token_at
            .map_or(total_ms, |t| t.duration_since(self.created_at).as_secs_f64() * 1000.0);
        let prompt_tokens = self.prompt_tokens.len();
        let completion_tokens = self.generated_tokens.len();
        let decode_ms = (total_ms - ttft_ms).max(0.0);
        let (tpot_ms, decode_tps) = if completion_tokens > 1 && decode_ms > 0.0 {
            let tpot = decode_ms / (completion_tokens - 1) as f64;
            (tpot, 1000.0 / tpot)
        } else {
            (0.0, 0.0)
        };
        let prefill_toks = prompt_tokens.saturating_sub(self.cached_prompt_tokens);
        let prefill_tps = if prefill_toks > 0 && ttft_ms > 0.0 {
            prefill_toks as f64 / (ttft_ms / 1000.0)
        } else {
            0.0
        };
        metrics
            .prompt_tokens_total
            .fetch_add(prompt_tokens as u64, Ordering::Relaxed);
        metrics
            .completion_tokens_total
            .fetch_add(completion_tokens as u64, Ordering::Relaxed);
        metrics.requests_active.fetch_sub(1, Ordering::Relaxed);
        metrics.record_request(RequestMetric {
            id: self.req_id,
            prompt_tokens,
            cached_prompt_tokens: self.cached_prompt_tokens,
            completion_tokens,
            ttft_ms,
            tpot_ms,
            decode_tps,
            prefill_tps,
            total_ms,
            spec_steps: self.spec_steps,
            spec_drafted: self.spec_drafted,
            spec_accepted: self.spec_accepted,
            finish_reason: reason.as_openai_str().to_string(),
            finished_at_unix_ms: unix_ms_now(),
        });
        let _ = self.tx.send(StreamEvent::Done {
            finish_reason: reason,
            prompt_tokens,
            completion_tokens,
            ttft_ms,
            total_ms,
        });
    }

    fn fail(self, msg: String, metrics: &EngineMetrics) {
        metrics.requests_active.fetch_sub(1, Ordering::Relaxed);
        let _ = self.tx.send(StreamEvent::Error(msg));
    }
}

struct EngineWorker {
    model: Qwen4ExpModel,
    dflash: Option<Arc<DFlash2DraftModel>>,
    cache: HybridCache,
    bm: BlockManager,
    tokenizer: Arc<GgufTokenizer>,
    cfg: EngineConfig,
    metrics: Arc<EngineMetrics>,
    waiting: VecDeque<SubmittedRequest>,
    prefilling: Vec<ActiveSequence>,
    decoding: Vec<ActiveSequence>,
    decode_steps_since_prefill: usize,
    prefix_cache: VecDeque<HybridPrefixSnapshot>,
    dflash_prefix_cache: VecDeque<Option<DFlash2PrefixSnapshot>>,
}

impl EngineWorker {
    fn run(&mut self, mut rx: mpsc::UnboundedReceiver<SubmittedRequest>) {
        loop {
            // 1. Drain any newly arrived requests (blocking if idle)
            if self.waiting.is_empty() && self.prefilling.is_empty() && self.decoding.is_empty() {
                match rx.blocking_recv() {
                    Some(req) => self.waiting.push_back(req),
                    None => break,
                }
            }
            while let Ok(req) = rx.try_recv() {
                self.waiting.push_back(req);
            }

            // 2. Drop disconnected clients early
            self.reap_disconnected();

            // 3. Admit waiting requests up to max_seqs
            self.admit_waiting();

            // 4. Pick step: chunked prefill vs decode/MTP
            let has_prefill = !self.prefilling.is_empty();
            let has_decode = !self.decoding.is_empty();

            let do_prefill = has_prefill
                && (!has_decode
                    || self.decode_steps_since_prefill >= self.cfg.max_decode_steps_before_prefill);

            if do_prefill {
                self.decode_steps_since_prefill = 0;
                self.step_prefill();
            } else if has_decode {
                self.decode_steps_since_prefill += 1;
                if self.dflash.is_some() {
                    self.step_decode_dflash();
                } else if self.cfg.mtp.is_some() {
                    self.step_decode_mtp();
                } else {
                    self.step_decode_standard();
                }
            }

            self.metrics
                .kv_blocks_used
                .store(self.bm.used_count() as u64, Ordering::Relaxed);
            self.metrics
                .requests_queued
                .store(self.waiting.len() as u64, Ordering::Relaxed);
            self.metrics
                .prefix_cache_slots_used
                .store(self.prefix_cache.len() as u64, Ordering::Relaxed);
            self.publish_active_requests();
        }
    }

    fn publish_active_requests(&self) {
        if let Ok(mut guard) = self.metrics.active_requests.try_lock() {
            guard.clear();
            for seq in &self.prefilling {
                guard.push(ActiveRequestMetric {
                    id: seq.req_id,
                    phase: "prefill".to_string(),
                    prompt_tokens: seq.prompt_tokens.len(),
                    prompt_cursor: seq.prompt_cursor,
                    generated_tokens: seq.generated_tokens.len(),
                    max_tokens: seq.sampler.params().max_tokens,
                    elapsed_ms: seq.created_at.elapsed().as_secs_f64() * 1000.0,
                    live_tps: 0.0,
                });
            }
            for seq in &self.decoding {
                let gen = seq.generated_tokens.len();
                let live_tps = seq
                    .first_token_at
                    .map(|t| {
                        let secs = t.elapsed().as_secs_f64();
                        if gen > 1 && secs > 1e-4 {
                            (gen - 1) as f64 / secs
                        } else {
                            0.0
                        }
                    })
                    .unwrap_or(0.0);
                guard.push(ActiveRequestMetric {
                    id: seq.req_id,
                    phase: "decode".to_string(),
                    prompt_tokens: seq.prompt_tokens.len(),
                    prompt_cursor: seq.prompt_tokens.len(),
                    generated_tokens: gen,
                    max_tokens: seq.sampler.params().max_tokens,
                    elapsed_ms: seq.created_at.elapsed().as_secs_f64() * 1000.0,
                    live_tps,
                });
            }
        }
    }

    fn free_seq_blocks(&mut self, block_table: &mut Vec<u32>) {
        let freed = self.bm.free_all_collecting(block_table);
        self.cache.invalidate_blocks(&freed);
    }

    fn truncate_seq_blocks(&mut self, block_table: &mut Vec<u32>, keep_tokens: usize) {
        let freed = self.bm.truncate_collecting(block_table, keep_tokens);
        self.cache.invalidate_blocks(&freed);
    }

    fn reap_disconnected(&mut self) {
        let mut i = 0;
        while i < self.prefilling.len() {
            if self.prefilling[i].is_client_gone() {
                let mut seq = self.prefilling.swap_remove(i);
                self.free_seq_blocks(&mut seq.block_table);
                self.cache.free_slot(seq.cache_slot);
                self.metrics.requests_active.fetch_sub(1, Ordering::Relaxed);
            } else {
                i += 1;
            }
        }
        let mut i = 0;
        while i < self.decoding.len() {
            if self.decoding[i].is_client_gone() {
                let mut seq = self.decoding.swap_remove(i);
                self.free_seq_blocks(&mut seq.block_table);
                self.cache.free_slot(seq.cache_slot);
                self.metrics.requests_active.fetch_sub(1, Ordering::Relaxed);
            } else {
                i += 1;
            }
        }
    }

    fn admit_waiting(&mut self) {
        while self.prefilling.len() + self.decoding.len() < self.cfg.max_seqs {
            let Some(req) = self.waiting.front() else {
                break;
            };
            if req.prompt_tokens.is_empty() {
                let req = self.waiting.pop_front().unwrap();
                self.metrics.requests_active.fetch_sub(1, Ordering::Relaxed);
                let _ = req.tx.send(StreamEvent::Error("empty prompt".to_string()));
                continue;
            }
            let max_kv = self.bm.num_blocks() * self.bm.block_size();
            if req.prompt_tokens.len() >= max_kv {
                let req = self.waiting.pop_front().unwrap();
                self.metrics.requests_active.fetch_sub(1, Ordering::Relaxed);
                let _ = req.tx.send(StreamEvent::Error(format!(
                    "prompt length {} exceeds KV cache capacity {max_kv}",
                    req.prompt_tokens.len()
                )));
                continue;
            }
            let first_chunk_len = req.prompt_tokens.len().min(self.effective_prefill_chunk());
            let matched_idx = if self.cfg.prefix_cache_n > 0 {
                self.prefix_cache
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| {
                        s.tokens.len() <= req.prompt_tokens.len()
                            && req.prompt_tokens.starts_with(&s.tokens)
                    })
                    .max_by_key(|(_, s)| s.tokens.len())
                    .map(|(i, _)| i)
            } else {
                None
            };
            let need_init_tokens = matched_idx
                .map(|i| self.prefix_cache[i].tokens.len())
                .unwrap_or(0)
                .max(first_chunk_len);
            let mut block_table = Vec::new();
            if !self.bm.ensure_capacity(&mut block_table, need_init_tokens) {
                break; // wait for running seqs to free KV blocks
            }
            let slot = match self.cache.alloc_slot() {
                Ok(Some(s)) => s,
                Ok(None) => {
                    self.free_seq_blocks(&mut block_table);
                    break;
                }
                Err(e) => {
                    self.free_seq_blocks(&mut block_table);
                    let req = self.waiting.pop_front().unwrap();
                    self.metrics.requests_active.fetch_sub(1, Ordering::Relaxed);
                    let _ = req.tx.send(StreamEvent::Error(format!("cache alloc failed: {e}")));
                    continue;
                }
            };
            let req = self.waiting.pop_front().unwrap();
            let mut sampler = Sampler::new(req.sampling, self.cfg.default_seed);
            let mut prompt_cursor = 0usize;
            let mut kv_len = 0usize;
            let mut cached_exact = None;
            let mut dflash_state = match &self.dflash {
                Some(df) => match DFlashSeqState::new(df) {
                    Ok(s) => Some(s),
                    Err(e) => {
                        self.free_seq_blocks(&mut block_table);
                        self.cache.free_slot(slot);
                        self.metrics.requests_active.fetch_sub(1, Ordering::Relaxed);
                        let _ = req
                            .tx
                            .send(StreamEvent::Error(format!("DFlash2 KV alloc failed: {e}")));
                        continue;
                    }
                },
                None => None,
            };

            if let Some(idx) = matched_idx {
                let dev = self.model.device().clone();
                let snap = &self.prefix_cache[idx];
                let df_snap = self.dflash_prefix_cache.get(idx).and_then(|s| s.as_ref());
                let snap_len = snap.tokens.len();
                let restore_res = (|| -> candle_core::Result<()> {
                    self.model
                        .restore_prefix(&mut self.cache, slot, &block_table, snap)?;
                    if let Some(df_st) = dflash_state.as_mut() {
                        if let Some(s) = df_snap {
                            df_st.kv_cache.restore_from_cpu(s)?;
                        } else {
                            candle_core::bail!("missing DFlash2 prefix snapshot");
                        }
                    }
                    if req.prompt_tokens.len() == snap_len {
                        let fh = snap.last_final_hidden.to_device(&dev)?;
                        let sh = snap
                            .last_spec_hidden
                            .as_ref()
                            .map(|t| t.to_device(&dev))
                            .transpose()?;
                        cached_exact = Some((fh, sh));
                    } else if self.dflash.is_none() {
                        if let (Some(mtp_cfg), Some(spec_cpu)) =
                            (&self.cfg.mtp, &snap.last_spec_hidden)
                        {
                            // Extension match (`P' > P`): overwrite MTP KV slot `P - 1` with the true
                            // shifted next prompt token `prompt[P]` before prefilling `P..P'`.
                            let spec_dev = spec_cpu.to_device(&dev)?;
                            let next_tok = [req.prompt_tokens[snap_len]];
                            let _ = mtp_warmup_chunk(
                                &self.model,
                                &self.cache,
                                &self.bm,
                                slot,
                                &block_table,
                                &spec_dev,
                                &next_tok,
                                snap_len - 1,
                                false,
                                self.model.config().vocab_size,
                                &mut sampler,
                                mtp_cfg,
                                &dev,
                            )?;
                        }
                    }
                    Ok(())
                })();
                match restore_res {
                    Ok(()) => {
                        prompt_cursor = snap_len;
                        kv_len = snap_len;
                        self.metrics
                            .prefix_cache_hits
                            .fetch_add(1, Ordering::Relaxed);
                        tracing::debug!(
                            reused = snap_len,
                            total = req.prompt_tokens.len(),
                            exact = req.prompt_tokens.len() == snap_len,
                            "Hybrid prefix cache hit"
                        );
                    }
                    Err(e) => {
                        self.metrics
                            .prefix_cache_misses
                            .fetch_add(1, Ordering::Relaxed);
                        tracing::warn!("Hybrid prefix cache restore failed, falling back to cold prefill: {e}");
                        let _ = self.cache.reset_slot(slot);
                        if let Some(df_st) = dflash_state.as_mut() {
                            df_st.kv_cache.reset();
                        }
                        cached_exact = None;
                    }
                }
            } else if self.cfg.prefix_cache_n > 0 {
                self.metrics
                    .prefix_cache_misses
                    .fetch_add(1, Ordering::Relaxed);
            }

            self.prefilling.push(ActiveSequence {
                req_id: req.req_id,
                prompt_tokens: req.prompt_tokens,
                cached_prompt_tokens: prompt_cursor,
                prompt_cursor,
                kv_len,
                cache_slot: slot,
                block_table,
                sampler,
                decoder: StreamDecoder::new(),
                tx: req.tx,
                created_at: req.created_at,
                first_token_at: None,
                generated_tokens: Vec::new(),
                emitted_text: String::new(),
                last_token: 0,
                spec_steps: 0,
                spec_drafted: 0,
                spec_accepted: 0,
                mtp: MtpSeqState::default(),
                dflash: dflash_state,
                cached_exact,
            });
        }
    }

    fn effective_prefill_chunk(&self) -> usize {
        #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
        let mut base = self
            .cfg
            .max_prefill_chunk_tokens
            .min(self.cfg.max_num_batched_tokens)
            .max(1);
        #[cfg(feature = "cuda")]
        if let Some(offload) = self.cache.kv_offload() {
            // Ensure a single prefill chunk never writes more 4-token pages than half the GPU
            // resident pool, keeping plenty of headroom for pinned sinks and recent tails.
            let max_kv_chunk = (offload.gpu_slots_per_layer() / 2).max(16) * 4;
            base = base.min(max_kv_chunk);
        }
        if let Some(ceiling) = &self.cfg.prompt_step_ceiling {
            let live = ceiling.load(Ordering::Relaxed);
            if live > 0 {
                return base.min(live).max(1);
            }
        }
        base
    }

    fn step_prefill(&mut self) {
        if self.prefilling.is_empty() {
            return;
        }
        // Process the front prefilling sequence chunk (keeps QSA/GDN/PLE chunking super clean and
        // maximizes prefill-stream batch length for that prompt!).
        let chunk_budget = self.effective_prefill_chunk();
        let mut seq = self.prefilling.remove(0);

        // Fast path: exact prompt prefix-cache hit (`prompt_cursor == prompt_tokens.len()`).
        if let Some((final_h, spec_h)) = seq.cached_exact.take() {
            let dev = self.model.device().clone();
            let logits = if seq.sampler.is_greedy() {
                self.model.lm_head_forward_raw(&final_h)
            } else {
                self.model.lm_head_forward(&final_h)
            };
            let first_tok = match logits.and_then(|l| seq.sampler.sample_row(&l)) {
                Ok(t) => t,
                Err(e) => {
                    self.free_seq_blocks(&mut seq.block_table);
                    self.cache.free_slot(seq.cache_slot);
                    seq.fail(format!("prefix-cache lm_head/sample failed: {e}"), &self.metrics);
                    return;
                }
            };
            let finish = match seq.emit_token(&self.tokenizer, first_tok) {
                Ok(f) => {
                    self.metrics
                        .live_generated_tokens
                        .fetch_add(1, Ordering::Relaxed);
                    f
                }
                Err(e) => {
                    self.free_seq_blocks(&mut seq.block_table);
                    self.cache.free_slot(seq.cache_slot);
                    seq.fail(format!("decode token failed: {e}"), &self.metrics);
                    return;
                }
            };
            if let Some(reason) = finish {
                self.free_seq_blocks(&mut seq.block_table);
                self.cache.free_slot(seq.cache_slot);
                seq.finish(reason, &self.metrics);
                return;
            }
            if let (Some(dflash), Some(df_st)) = (&self.dflash, seq.dflash.as_mut()) {
                let full_vocab = self.model.config().vocab_size;
                df_st.observe_tokens(&seq.prompt_tokens, full_vocab);
                df_st.observe_tokens(&[first_tok], full_vocab);
                let eff_blk = self
                    .cfg
                    .dflash_block_size
                    .unwrap_or(dflash.config().block_size)
                    .clamp(2, 8);
                let remaining_budget = seq
                    .sampler
                    .params()
                    .max_tokens
                    .saturating_sub(seq.generated_tokens.len());
                let n_draft = (eff_blk - 1).min(remaining_budget.saturating_sub(1));
                match dflash_draft_block(&self.model, dflash, df_st, first_tok, seq.kv_len, eff_blk, n_draft)
                {
                    Ok(drafts) => df_st.pending_drafts = drafts,
                    Err(e) => {
                        self.free_seq_blocks(&mut seq.block_table);
                        self.cache.free_slot(seq.cache_slot);
                        seq.fail(format!("DFlash2 prefix-cache draft failed: {e}"), &self.metrics);
                        return;
                    }
                }
            } else if let (Some(mtp_cfg), Some(spec_h)) = (self.cfg.mtp.clone(), spec_h) {
                let full_vocab = self.model.config().vocab_size;
                seq.mtp.observe_tokens(&seq.prompt_tokens, full_vocab);
                let draft_vocab = seq.mtp.observe_tokens(&[first_tok], full_vocab);
                let last_pos = seq.kv_len - 1;
                let warmup = mtp_warmup_chunk(
                    &self.model,
                    &self.cache,
                    &self.bm,
                    seq.cache_slot,
                    &seq.block_table,
                    &spec_h,
                    &[first_tok],
                    last_pos,
                    true,
                    draft_vocab,
                    &mut seq.sampler,
                    &mtp_cfg,
                    &dev,
                );
                match warmup {
                    Ok(Some((d0, chain_h))) => {
                        let remaining_budget = seq
                            .sampler
                            .params()
                            .max_tokens
                            .saturating_sub(seq.generated_tokens.len());
                        let k = mtp_cfg.n_predict.min(remaining_budget.saturating_sub(1));
                        if k == 0 {
                            seq.mtp.pending_drafts.clear();
                            seq.mtp.tree_parents.clear();
                        } else {
                            match mtp_chain_drafts(
                                &self.model,
                                &self.cache,
                                &mut self.bm,
                                seq.cache_slot,
                                &mut seq.block_table,
                                d0,
                                chain_h,
                                last_pos,
                                k,
                                draft_vocab,
                                Some((&seq.prompt_tokens, &seq.generated_tokens)),
                                &mut seq.sampler,
                                &mtp_cfg,
                                &dev,
                            ) {
                                Ok((drafts, parents)) => {
                                    seq.mtp.pending_drafts = drafts;
                                    seq.mtp.tree_parents = parents;
                                }
                                Err(e) => {
                                    self.free_seq_blocks(&mut seq.block_table);
                                    self.cache.free_slot(seq.cache_slot);
                                    seq.fail(format!("MTP draft chain failed: {e}"), &self.metrics);
                                    return;
                                }
                            }
                        }
                    }
                    Ok(None) => {}
                    Err(e) => {
                        self.free_seq_blocks(&mut seq.block_table);
                        self.cache.free_slot(seq.cache_slot);
                        seq.fail(format!("MTP prefix-cache warmup failed: {e}"), &self.metrics);
                        return;
                    }
                }
            }
            self.decoding.push(seq);
            return;
        }

        let start = seq.prompt_cursor;
        let remaining = seq.prompt_tokens.len() - start;
        let chunk_len = remaining.min(chunk_budget);
        let end = start + chunk_len;
        let is_final_chunk = end == seq.prompt_tokens.len();

        if !self.bm.ensure_capacity(&mut seq.block_table, end) {
            // Put back and let decode finish to free blocks
            self.prefilling.insert(0, seq);
            if !self.decoding.is_empty() {
                if self.dflash.is_some() {
                    self.step_decode_dflash();
                } else if self.cfg.mtp.is_some() {
                    self.step_decode_mtp();
                } else {
                    self.step_decode_standard();
                }
            }
            return;
        }

        let dev = self.model.device().clone();
        let chunk_ids = &seq.prompt_tokens[start..end];
        let pos_vec: Vec<u32> = (start as u32..end as u32).collect();
        let mtp_enabled = self.dflash.is_none() && self.cfg.mtp.is_some();

        let step_res = (|| -> candle_core::Result<_> {
            let input_ids = Tensor::from_slice(chunk_ids, (1, chunk_len), &dev)?;
            let position_ids = Tensor::from_slice(&pos_vec, (1, chunk_len), &dev)?;
            let meta = self.bm.build_meta(
                &[seq.block_table.as_slice()],
                &[end],
                &[chunk_len],
                false,
                &dev,
            )?;
            let last_idx = [(chunk_len - 1) as u32];
            self.model.forward(
                &ForwardInput {
                    tokens_host: chunk_ids,
                    input_ids: &input_ids,
                    position_ids: &position_ids,
                    cache_slots: &[seq.cache_slot],
                    seq_spans: &[(0, chunk_len)],
                    kv_lens: &[end],
                    paged_meta: &meta,
                    kind: ForwardKind::Prefill,
                    logit_indices: Some(if is_final_chunk { &last_idx[..] } else { &[] }),
                    capture_spec_hidden: mtp_enabled,
                    capture_verify_stash: false,
                    logits_raw: seq.sampler.is_greedy(),
                },
                &mut self.cache,
            )
        })();

        let out = match step_res {
            Ok(o) => o,
            Err(e) => {
                self.free_seq_blocks(&mut seq.block_table);
                self.cache.free_slot(seq.cache_slot);
                seq.fail(format!("prefill forward failed: {e}"), &self.metrics);
                return;
            }
        };

        seq.prompt_cursor = end;
        seq.kv_len = end;

        // Ingest target hidden taps for this prefill chunk into DFlash2's sliding-window KV cache.
        if let (Some(dflash), Some(df_st), Some(aux_h)) =
            (&self.dflash, seq.dflash.as_mut(), &out.aux_hidden)
        {
            if let Err(e) = dflash.ingest_target_hidden(aux_h, start, &mut df_st.kv_cache) {
                self.free_seq_blocks(&mut seq.block_table);
                self.cache.free_slot(seq.cache_slot);
                seq.fail(format!("DFlash2 prefill ingest failed: {e}"), &self.metrics);
                return;
            }
        }

        if !is_final_chunk {
            // Warm up MTP KV cache for this intermediate chunk using known next tokens prompt[start+1..end+1]
            if let (Some(mtp_cfg), Some(spec_h)) = (&self.cfg.mtp, &out.spec_hidden) {
                let shifted = &seq.prompt_tokens[start + 1..end + 1];
                if let Err(e) = mtp_warmup_chunk(
                    &self.model,
                    &self.cache,
                    &self.bm,
                    seq.cache_slot,
                    &seq.block_table,
                    spec_h,
                    shifted,
                    start,
                    false,
                    self.model.config().vocab_size,
                    &mut seq.sampler,
                    mtp_cfg,
                    &dev,
                ) {
                    self.free_seq_blocks(&mut seq.block_table);
                    self.cache.free_slot(seq.cache_slot);
                    seq.fail(format!("MTP chunk warmup failed: {e}"), &self.metrics);
                    return;
                }
            }
            self.prefilling.insert(0, seq);
            return;
        }

        // Final chunk: sample the first generated token!
        let first_tok = match seq.sampler.sample_row(&out.logits) {
            Ok(t) => t,
            Err(e) => {
                self.free_seq_blocks(&mut seq.block_table);
                self.cache.free_slot(seq.cache_slot);
                seq.fail(format!("sampling failed: {e}"), &self.metrics);
                return;
            }
        };

        let finish = match seq.emit_token(&self.tokenizer, first_tok) {
            Ok(f) => {
                self.metrics
                    .live_generated_tokens
                    .fetch_add(1, Ordering::Relaxed);
                f
            }
            Err(e) => {
                self.free_seq_blocks(&mut seq.block_table);
                self.cache.free_slot(seq.cache_slot);
                seq.fail(format!("decode token failed: {e}"), &self.metrics);
                return;
            }
        };
        if let Some(reason) = finish {
            self.free_seq_blocks(&mut seq.block_table);
            self.cache.free_slot(seq.cache_slot);
            seq.finish(reason, &self.metrics);
            return;
        }

        // If MTP is enabled, warm up final chunk (fills MTP_KV[0..P-1]) before snapshotting prefix,
        // then snapshot to host RAM (0 VRAM), then chain initial k drafts!
        let mut first_draft_and_chain = None;
        if let (Some(mtp_cfg), Some(spec_h)) = (self.cfg.mtp.clone(), &out.spec_hidden) {
            let full_vocab = self.model.config().vocab_size;
            seq.mtp.observe_tokens(&seq.prompt_tokens, full_vocab);
            let draft_vocab = seq.mtp.observe_tokens(&[first_tok], full_vocab);
            let mut shifted = Vec::with_capacity(chunk_len);
            if chunk_len > 1 {
                shifted.extend_from_slice(&seq.prompt_tokens[start + 1..end]);
            }
            shifted.push(first_tok);
            match mtp_warmup_chunk(
                &self.model,
                &self.cache,
                &self.bm,
                seq.cache_slot,
                &seq.block_table,
                spec_h,
                &shifted,
                start,
                true,
                draft_vocab,
                &mut seq.sampler,
                &mtp_cfg,
                &dev,
            ) {
                Ok(pair) => first_draft_and_chain = pair.map(|p| (mtp_cfg, p)),
                Err(e) => {
                    self.free_seq_blocks(&mut seq.block_table);
                    self.cache.free_slot(seq.cache_slot);
                    seq.fail(format!("MTP final warmup failed: {e}"), &self.metrics);
                    return;
                }
            }
        }

        // Snapshot completed prompt prefix into host-RAM LRU cache (after `first_tok` was already
        // streamed to the client and before draft tokens advance the KV blocks).
        if self.cfg.prefix_cache_n > 0
            && seq.prompt_tokens.len() >= 2
            && !self
                .prefix_cache
                .iter()
                .any(|s| s.tokens == seq.prompt_tokens)
        {
            if let Some(last_final_h) = &out.last_final_hidden {
                let last_spec_h = out
                    .spec_hidden
                    .as_ref()
                    .and_then(|h| h.narrow(1, chunk_len - 1, 1).ok());
                match self.model.snapshot_prefix(
                    &self.cache,
                    seq.cache_slot,
                    &seq.block_table,
                    seq.prompt_tokens.clone(),
                    last_final_h,
                    last_spec_h.as_ref(),
                ) {
                    Ok(snap) => {
                        let df_snap = seq
                            .dflash
                            .as_ref()
                            .and_then(|st| st.kv_cache.snapshot_to_cpu().ok());
                        while self.prefix_cache.len() >= self.cfg.prefix_cache_n {
                            self.prefix_cache.pop_front();
                            self.dflash_prefix_cache.pop_front();
                        }
                        self.prefix_cache.push_back(snap);
                        self.dflash_prefix_cache.push_back(df_snap);
                    }
                    Err(e) => {
                        tracing::warn!("Hybrid prefix cache snapshot failed: {e}");
                    }
                }
            }
        }

        if let Some((mtp_cfg, (d0, chain_h))) = first_draft_and_chain {
            let remaining_budget = seq
                .sampler
                .params()
                .max_tokens
                .saturating_sub(seq.generated_tokens.len());
            let k = mtp_cfg.n_predict.min(remaining_budget.saturating_sub(1));
            if k == 0 {
                seq.mtp.pending_drafts.clear();
                seq.mtp.tree_parents.clear();
            } else {
                let draft_vocab = seq.mtp.draft_vocab;
                match mtp_chain_drafts(
                    &self.model,
                    &self.cache,
                    &mut self.bm,
                    seq.cache_slot,
                    &mut seq.block_table,
                    d0,
                    chain_h,
                    end - 1,
                    k,
                    draft_vocab,
                    Some((&seq.prompt_tokens, &seq.generated_tokens)),
                    &mut seq.sampler,
                    &mtp_cfg,
                    &dev,
                ) {
                    Ok((drafts, parents)) => {
                        seq.mtp.pending_drafts = drafts;
                        seq.mtp.tree_parents = parents;
                    }
                    Err(e) => {
                        self.free_seq_blocks(&mut seq.block_table);
                        self.cache.free_slot(seq.cache_slot);
                        seq.fail(format!("MTP draft chain failed: {e}"), &self.metrics);
                        return;
                    }
                }
            }
        }

        if let (Some(dflash), Some(df_st)) = (&self.dflash, seq.dflash.as_mut()) {
            let full_vocab = self.model.config().vocab_size;
            df_st.observe_tokens(&seq.prompt_tokens, full_vocab);
            df_st.observe_tokens(&[first_tok], full_vocab);
            let eff_blk = self
                .cfg
                .dflash_block_size
                .unwrap_or(dflash.config().block_size)
                .clamp(2, 8);
            let remaining_budget = seq
                .sampler
                .params()
                .max_tokens
                .saturating_sub(seq.generated_tokens.len());
            let n_draft = (eff_blk - 1).min(remaining_budget.saturating_sub(1));
            match dflash_draft_block(&self.model, dflash, df_st, first_tok, seq.kv_len, eff_blk, n_draft) {
                Ok(drafts) => df_st.pending_drafts = drafts,
                Err(e) => {
                    self.free_seq_blocks(&mut seq.block_table);
                    self.cache.free_slot(seq.cache_slot);
                    seq.fail(format!("DFlash2 initial draft failed: {e}"), &self.metrics);
                    return;
                }
            }
        }

        self.decoding.push(seq);
    }

    /// Standard batched single-token decode step across all active decoding sequences.
    fn step_decode_standard(&mut self) {
        if self.decoding.is_empty() {
            return;
        }
        let dev = self.model.device().clone();

        // Ensure every active sequence has KV capacity for +1 token (finish with Length if KV full).
        let mut ready_indices = Vec::with_capacity(self.decoding.len());
        let mut oom_indices = Vec::new();
        for (idx, seq) in self.decoding.iter_mut().enumerate() {
            let next_len = seq.kv_len + 1;
            if next_len > self.model.config().max_position_embeddings
                || !self.bm.ensure_capacity(&mut seq.block_table, next_len)
            {
                oom_indices.push(idx);
            } else {
                ready_indices.push(idx);
            }
        }
        for idx in oom_indices.into_iter().rev() {
            let mut seq = self.decoding.remove(idx);
            self.free_seq_blocks(&mut seq.block_table);
            self.cache.free_slot(seq.cache_slot);
            seq.finish(FinishReason::Length, &self.metrics);
        }
        if self.decoding.is_empty() {
            return;
        }

        let b = self.decoding.len();
        let tokens_host: Vec<u32> = self.decoding.iter().map(|s| s.last_token).collect();
        let pos_vec: Vec<u32> = self.decoding.iter().map(|s| s.kv_len as u32).collect();
        let slots: Vec<usize> = self.decoding.iter().map(|s| s.cache_slot).collect();
        let spans: Vec<(usize, usize)> = (0..b).map(|i| (i, 1)).collect();
        let kv_lens: Vec<usize> = self.decoding.iter().map(|s| s.kv_len + 1).collect();
        let query_lens = vec![1usize; b];
        let bt_refs: Vec<&[u32]> = self
            .decoding
            .iter()
            .map(|s| s.block_table.as_slice())
            .collect();

        let logits_raw = self.decoding.iter().all(|s| s.sampler.is_greedy());
        let fwd = (|| -> candle_core::Result<_> {
            if b == 1 && slots[0] == 0 {
                if let Some(out) = self.model.forward_decode_graphed_host(
                    &tokens_host,
                    self.decoding[0].kv_len,
                    bt_refs[0],
                    &mut self.cache,
                    false,
                    false,
                    logits_raw,
                    None,
                )? {
                    return Ok(out);
                }
            }
            let input_ids = Tensor::from_slice(&tokens_host, (b, 1), &dev)?;
            let position_ids = Tensor::from_slice(&pos_vec, (b, 1), &dev)?;
            let meta = self
                .bm
                .build_meta(&bt_refs, &kv_lens, &query_lens, true, &dev)?;
            self.model.forward(
                &ForwardInput {
                    tokens_host: &tokens_host,
                    input_ids: &input_ids,
                    position_ids: &position_ids,
                    cache_slots: &slots,
                    seq_spans: &spans,
                    kv_lens: &kv_lens,
                    paged_meta: &meta,
                    kind: ForwardKind::Decode,
                    logit_indices: None,
                    capture_spec_hidden: false,
                    capture_verify_stash: false,
                    logits_raw,
                },
                &mut self.cache,
            )
        })();

        let out = match fwd {
            Ok(o) => o,
            Err(e) => {
                let msg = format!("decode forward failed: {e}");
                for mut seq in self.decoding.drain(..) {
                    let freed = self.bm.free_all_collecting(&mut seq.block_table);
                    self.cache.invalidate_blocks(&freed);
                    self.cache.free_slot(seq.cache_slot);
                    seq.fail(msg.clone(), &self.metrics);
                }
                return;
            }
        };

        // Fast path: if all sequences are greedy, run ONE GPU argmax(1) across the whole batch
        let all_greedy = self.decoding.iter().all(|s| s.sampler.is_greedy());
        let next_tokens: Vec<u32> = if all_greedy {
            match Sampler::sample_batch_greedy(&out.logits) {
                Ok(v) => v,
                Err(e) => {
                    let msg = format!("batch greedy sample failed: {e}");
                    for mut seq in self.decoding.drain(..) {
                        let freed = self.bm.free_all_collecting(&mut seq.block_table);
                        self.cache.invalidate_blocks(&freed);
                        self.cache.free_slot(seq.cache_slot);
                        seq.fail(msg.clone(), &self.metrics);
                    }
                    return;
                }
            }
        } else {
            let mut v = Vec::with_capacity(b);
            for (i, seq) in self.decoding.iter_mut().enumerate() {
                let row = out.logits.narrow(0, i, 1);
                match row.and_then(|r| seq.sampler.sample_row(&r)) {
                    Ok(t) => v.push(t),
                    Err(_) => v.push(self.tokenizer.eos_token_id()),
                }
            }
            v
        };

        let mut finished = Vec::new();
        for (i, &tok) in next_tokens.iter().enumerate() {
            let seq = &mut self.decoding[i];
            seq.kv_len += 1;
            match seq.emit_token(&self.tokenizer, tok) {
                Ok(Some(reason)) => {
                    self.metrics
                        .live_generated_tokens
                        .fetch_add(1, Ordering::Relaxed);
                    finished.push((i, Ok(reason)));
                }
                Ok(None) => {
                    self.metrics
                        .live_generated_tokens
                        .fetch_add(1, Ordering::Relaxed);
                }
                Err(e) => finished.push((i, Err(e.to_string()))),
            }
        }
        for (idx, res) in finished.into_iter().rev() {
            let mut seq = self.decoding.remove(idx);
            self.free_seq_blocks(&mut seq.block_table);
            self.cache.free_slot(seq.cache_slot);
            match res {
                Ok(reason) => seq.finish(reason, &self.metrics),
                Err(msg) => seq.fail(msg, &self.metrics),
            }
        }
    }

    /// Built-in MTP speculative verify + refresh + draft step.
    fn step_decode_mtp(&mut self) {
        if self.decoding.is_empty() {
            return;
        }
        let mtp_cfg = self.cfg.mtp.clone().expect("MTP config");
        let dev = self.model.device().clone();

        // Step one sequence per MTP verify call (or fall back to standard decode if no pending drafts).
        // When max_seqs > 1, round-robin through active decoding sequences.
        let mut seq = self.decoding.remove(0);

        if seq.mtp.pending_drafts.is_empty() {
            // Final single-token step (e.g., remaining_budget == 1)
            self.decoding.insert(0, seq);
            self.step_decode_standard();
            return;
        }

        let mut drafts = std::mem::take(&mut seq.mtp.pending_drafts);
        let mut tree_parents = std::mem::take(&mut seq.mtp.tree_parents);
        if tree_parents.len() != drafts.len() + 1 {
            tree_parents = (-1..drafts.len() as i8).collect();
        }
        let mut k = drafts.len();
        let mut verify_len = k + 1;
        let prev_kv_len = seq.kv_len;
        let mut verify_end_kv = prev_kv_len + verify_len;

        if verify_end_kv > self.model.config().max_position_embeddings
            || !self.bm.ensure_capacity(&mut seq.block_table, verify_end_kv)
        {
            self.free_seq_blocks(&mut seq.block_table);
            self.cache.free_slot(seq.cache_slot);
            seq.finish(FinishReason::Length, &self.metrics);
            return;
        }

        // 1. Target parallel verify over [last_token, d_0, ..., d_{k-1}]
        let t_mtp_verify0 = Instant::now();
        let mut verify_tokens = Vec::with_capacity(verify_len);
        verify_tokens.push(seq.last_token);
        for d in &drafts {
            verify_tokens.push(d.token_id);
        }

        let fwd = (|| -> candle_core::Result<_> {
            let logits_raw = seq.sampler.is_greedy();
            if seq.cache_slot == 0 {
                if let Some(out) = self.model.forward_decode_graphed_host(
                    &verify_tokens,
                    prev_kv_len,
                    seq.block_table.as_slice(),
                    &mut self.cache,
                    true,
                    true,
                    logits_raw,
                    Some(&tree_parents),
                )? {
                    return Ok(out);
                }
            }
            // Eager fallback (step 0 warmup or Sparse QSA > 4096): supports linear chains only,
            // so truncate any non-chain tree branches to the longest linear prefix from root 0.
            let mut lin_len = 1usize;
            while lin_len < verify_len && tree_parents[lin_len] == (lin_len as i8 - 1) {
                lin_len += 1;
            }
            if lin_len < verify_len {
                verify_len = lin_len;
                k = verify_len - 1;
                verify_end_kv = prev_kv_len + verify_len;
                verify_tokens.truncate(verify_len);
                drafts.truncate(k);
                tree_parents.truncate(verify_len);
            }
            let pos_vec: Vec<u32> = (prev_kv_len as u32..verify_end_kv as u32).collect();
            let input_ids = Tensor::from_slice(&verify_tokens, (1, verify_len), &dev)?;
            let position_ids = Tensor::from_slice(&pos_vec, (1, verify_len), &dev)?;
            let meta = self.bm.build_meta(
                &[seq.block_table.as_slice()],
                &[verify_end_kv],
                &[verify_len],
                false,
                &dev,
            )?;
            self.model.forward(
                &ForwardInput {
                    tokens_host: &verify_tokens,
                    input_ids: &input_ids,
                    position_ids: &position_ids,
                    cache_slots: &[seq.cache_slot],
                    seq_spans: &[(0, verify_len)],
                    kv_lens: &[verify_end_kv],
                    paged_meta: &meta,
                    kind: ForwardKind::Verify,
                    logit_indices: None,
                    capture_spec_hidden: true,
                    capture_verify_stash: true,
                    logits_raw,
                },
                &mut self.cache,
            )
        })();

        let out = match fwd {
            Ok(o) => o,
            Err(e) => {
                self.free_seq_blocks(&mut seq.block_table);
                self.cache.free_slot(seq.cache_slot);
                seq.fail(format!("MTP verify forward failed: {e}"), &self.metrics);
                return;
            }
        };

        // 2. Verify drafts against target logits[0..k+1]
        let outcome = match verify_drafts(&out.logits, &drafts, &tree_parents, &mut seq.sampler) {
            Ok(o) => o,
            Err(e) => {
                self.free_seq_blocks(&mut seq.block_table);
                self.cache.free_slot(seq.cache_slot);
                seq.fail(format!("MTP verify sampling failed: {e}"), &self.metrics);
                return;
            }
        };

        self.metrics
            .mtp
            .record(k, outcome.accepted_drafts.len());
        self.metrics
            .spec_verify_us_total
            .fetch_add(t_mtp_verify0.elapsed().as_micros() as u64, Ordering::Relaxed);
        seq.spec_steps += 1;
        seq.spec_drafted += k as u64;
        seq.spec_accepted += outcome.accepted_drafts.len() as u64;

        // 3. Commit accepted prefix or tree branch bit-exactly (MUST compact KV before truncating blocks!)
        let keep = outcome.keep_rows;
        let is_contiguous_prefix = outcome
            .accepted_nodes
            .iter()
            .enumerate()
            .all(|(i, &n)| i == n);
        seq.kv_len = prev_kv_len + keep;
        if !is_contiguous_prefix {
            if let Some(stash) = &out.verify_stash {
                if let Err(e) = self.model.commit_tree_branch(
                    &mut self.cache,
                    stash,
                    &seq.block_table,
                    prev_kv_len,
                    &outcome.accepted_nodes,
                ) {
                    self.free_seq_blocks(&mut seq.block_table);
                    self.cache.free_slot(seq.cache_slot);
                    seq.fail(format!("MTP tree branch commit failed: {e}"), &self.metrics);
                    return;
                }
            }
            if keep < verify_len {
                self.truncate_seq_blocks(&mut seq.block_table, seq.kv_len);
            }
        } else if keep < verify_len {
            self.truncate_seq_blocks(&mut seq.block_table, seq.kv_len);
            if let Some(stash) = &out.verify_stash {
                if let Err(e) = self
                    .model
                    .rollback_recurrent_prefixes(&mut self.cache, stash, &[(0, keep)])
                {
                    self.free_seq_blocks(&mut seq.block_table);
                    self.cache.free_slot(seq.cache_slot);
                    seq.fail(format!("MTP recurrent rollback failed: {e}"), &self.metrics);
                    return;
                }
            }
        }

        // 4. Overlap async `blk.40` MTP refresh launch BEFORE detokenizing + streaming `emitted`
        //    so ~114 us of CPU tokenizer decode & SSE runs completely in parallel behind `blk.40`!
        let mut emitted = Vec::with_capacity(keep);
        emitted.extend_from_slice(&outcome.accepted_drafts);
        emitted.push(outcome.bonus_token);

        let proj_gen_len = seq.generated_tokens.len() + emitted.len();
        let proj_rem = seq.sampler.params().max_tokens.saturating_sub(proj_gen_len);
        let proj_next_k = mtp_cfg.n_predict.min(proj_rem.saturating_sub(1));
        let has_fast_eos = {
            let params = seq.sampler.params();
            !params.ignore_eos
                && emitted
                    .iter()
                    .any(|&t| self.tokenizer.is_stop_token(t) || params.stop_token_ids.contains(&t))
        };
        let mut pending_warmup = None;
        if proj_next_k > 0
            && !has_fast_eos
            && seq.cache_slot == 0
            && seq.sampler.is_greedy()
            && (1..=4).contains(&emitted.len())
            && std::env::var_os("NAIWA_MTP_TOPK_PROBE").is_none()
        {
            if let Some(spec_h) = &out.spec_hidden {
                let full_vocab = self.model.config().vocab_size;
                let draft_vocab = seq.mtp.observe_tokens(&emitted, full_vocab);
                let launch_res = (|| -> candle_core::Result<_> {
                    let keep_hidden = if is_contiguous_prefix {
                        if keep == verify_len {
                            spec_h.clone()
                        } else {
                            spec_h.narrow(1, 0, keep)?
                        }
                    } else {
                        let mut rows = Vec::with_capacity(outcome.accepted_nodes.len());
                        for &node_idx in &outcome.accepted_nodes {
                            rows.push(spec_h.narrow(1, node_idx, 1)?);
                        }
                        if rows.len() == 1 {
                            rows.pop().unwrap()
                        } else {
                            Tensor::cat(&rows, 1)?
                        }
                    };
                    self.model.launch_mtp_draft_greedy_host(
                        &emitted,
                        &keep_hidden,
                        prev_kv_len,
                        &seq.block_table,
                        &self.cache,
                        draft_vocab,
                    )
                })();
                match launch_res {
                    Ok(p) => pending_warmup = p,
                    Err(e) => {
                        self.free_seq_blocks(&mut seq.block_table);
                        self.cache.free_slot(seq.cache_slot);
                        seq.fail(format!("MTP async refresh failed: {e}"), &self.metrics);
                        return;
                    }
                }
            }
        }

        for &tok in &emitted {
            match seq.emit_token(&self.tokenizer, tok) {
                Ok(Some(reason)) => {
                    self.metrics
                        .live_generated_tokens
                        .fetch_add(1, Ordering::Relaxed);
                    self.free_seq_blocks(&mut seq.block_table);
                    self.cache.free_slot(seq.cache_slot);
                    seq.finish(reason, &self.metrics);
                    return;
                }
                Ok(None) => {
                    self.metrics
                        .live_generated_tokens
                        .fetch_add(1, Ordering::Relaxed);
                }
                Err(e) => {
                    self.free_seq_blocks(&mut seq.block_table);
                    self.cache.free_slot(seq.cache_slot);
                    seq.fail(format!("MTP emit token failed: {e}"), &self.metrics);
                    return;
                }
            }
        }

        // 5. Complete overlapped `blk.40` refresh (or run synchronous fallback) and chain next k drafts!
        let remaining_budget = seq
            .sampler
            .params()
            .max_tokens
            .saturating_sub(seq.generated_tokens.len());
        let next_k = mtp_cfg.n_predict.min(remaining_budget.saturating_sub(1));
        if next_k > 0 {
            let t_mtp_draft0 = Instant::now();
            if let Some(spec_h) = &out.spec_hidden {
                let full_vocab = self.model.config().vocab_size;
                let draft_vocab = if pending_warmup.is_some() {
                    seq.mtp.draft_vocab
                } else {
                    seq.mtp.observe_tokens(&emitted, full_vocab)
                };
                let res = (|| -> candle_core::Result<()> {
                    let first_pair = if let Some(pending) = pending_warmup.take() {
                        let (top3, chain_h) = pending.finish()?;
                        Some((
                            crate::mtp::DraftProposal {
                                token_id: top3[0].0,
                                top1_prob: top3[0].1,
                                top3,
                                probs: None,
                                probe_top4: None,
                            },
                            chain_h,
                        ))
                    } else {
                        let keep_hidden = if is_contiguous_prefix {
                            if keep == verify_len {
                                spec_h.clone()
                            } else {
                                spec_h.narrow(1, 0, keep)?
                            }
                        } else {
                            let mut rows = Vec::with_capacity(outcome.accepted_nodes.len());
                            for &node_idx in &outcome.accepted_nodes {
                                rows.push(spec_h.narrow(1, node_idx, 1)?);
                            }
                            if rows.len() == 1 {
                                rows.pop().unwrap()
                            } else {
                                Tensor::cat(&rows, 1)?
                            }
                        };
                        mtp_warmup_chunk(
                            &self.model,
                            &self.cache,
                            &self.bm,
                            seq.cache_slot,
                            &seq.block_table,
                            &keep_hidden,
                            &emitted,
                            prev_kv_len,
                            true,
                            draft_vocab,
                            &mut seq.sampler,
                            &mtp_cfg,
                            &dev,
                        )?
                    };
                    if let Some((d0, chain_h)) = first_pair {
                        let (next_drafts, next_parents) = mtp_chain_drafts(
                            &self.model,
                            &self.cache,
                            &mut self.bm,
                            seq.cache_slot,
                            &mut seq.block_table,
                            d0,
                            chain_h,
                            seq.kv_len - 1,
                            next_k,
                            draft_vocab,
                            Some((&seq.prompt_tokens, &seq.generated_tokens)),
                            &mut seq.sampler,
                            &mtp_cfg,
                            &dev,
                        )?;
                        seq.mtp.pending_drafts = next_drafts;
                        seq.mtp.tree_parents = next_parents;
                    }
                    Ok(())
                })();
                if let Err(e) = res {
                    self.free_seq_blocks(&mut seq.block_table);
                    self.cache.free_slot(seq.cache_slot);
                    seq.fail(format!("MTP refresh/draft failed: {e}"), &self.metrics);
                    return;
                }
                self.metrics
                    .spec_draft_us_total
                    .fetch_add(t_mtp_draft0.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
        }

        self.decoding.push(seq);
    }

    /// DFlash2 block-diffusion speculative verify + target-tap ingest + parallel draft step.
    fn step_decode_dflash(&mut self) {
        if self.decoding.is_empty() {
            return;
        }
        let dflash = Arc::clone(self.dflash.as_ref().expect("DFlash2 model"));
        let dev = self.model.device().clone();
        let mut seq = self.decoding.remove(0);

        let drafts = seq
            .dflash
            .as_mut()
            .map(|st| std::mem::take(&mut st.pending_drafts))
            .unwrap_or_default();
        if drafts.is_empty() {
            self.decoding.insert(0, seq);
            self.step_decode_standard();
            return;
        }

        let k = drafts.len();
        let verify_len = k + 1;
        let prev_kv_len = seq.kv_len;
        let verify_end_kv = prev_kv_len + verify_len;

        if verify_end_kv > self.model.config().max_position_embeddings
            || !self.bm.ensure_capacity(&mut seq.block_table, verify_end_kv)
        {
            self.free_seq_blocks(&mut seq.block_table);
            self.cache.free_slot(seq.cache_slot);
            seq.finish(FinishReason::Length, &self.metrics);
            return;
        }

        // 1. Target parallel verify over [anchor, d_0, ..., d_{k-1}] (seq_len = k + 1 <= 8).
        let prof = std::env::var("NAIWA_DFLASH_PROFILE").as_deref() == Ok("1");
        let t_df_verify0 = Instant::now();
        let t_step0 = prof.then_some(t_df_verify0);
        let mut verify_tokens = Vec::with_capacity(verify_len);
        verify_tokens.push(seq.last_token);
        verify_tokens.extend_from_slice(&drafts);

        let mut used_graph = false;
        let fwd = (|| -> candle_core::Result<_> {
            // Keep BF16 raw logits for both greedy and stochastic verification: halves lm_head
            // output / D2H bandwidth and shares one CUDA graph slot across sampling modes.
            let logits_raw = true;
            if seq.cache_slot == 0 {
                if let Some(out) = self.model.forward_decode_graphed_host(
                    &verify_tokens,
                    prev_kv_len,
                    seq.block_table.as_slice(),
                    &mut self.cache,
                    false,
                    true,
                    logits_raw,
                    None,
                )? {
                    used_graph = true;
                    return Ok(out);
                }
            }
            let pos_vec: Vec<u32> = (prev_kv_len as u32..verify_end_kv as u32).collect();
            let input_ids = Tensor::from_slice(&verify_tokens, (1, verify_len), &dev)?;
            let position_ids = Tensor::from_slice(&pos_vec, (1, verify_len), &dev)?;
            let meta = self.bm.build_meta(
                &[seq.block_table.as_slice()],
                &[verify_end_kv],
                &[verify_len],
                false,
                &dev,
            )?;
            self.model.forward(
                &ForwardInput {
                    tokens_host: &verify_tokens,
                    input_ids: &input_ids,
                    position_ids: &position_ids,
                    cache_slots: &[seq.cache_slot],
                    seq_spans: &[(0, verify_len)],
                    kv_lens: &[verify_end_kv],
                    paged_meta: &meta,
                    kind: ForwardKind::Verify,
                    logit_indices: None,
                    capture_spec_hidden: false,
                    capture_verify_stash: true,
                    logits_raw,
                },
                &mut self.cache,
            )
        })();

        let out = match fwd {
            Ok(o) => o,
            Err(e) => {
                self.free_seq_blocks(&mut seq.block_table);
                self.cache.free_slot(seq.cache_slot);
                seq.fail(format!("DFlash2 verify forward failed: {e}"), &self.metrics);
                return;
            }
        };

        // 2. Verify proposed linear block against target logits.
        let outcome = match dflash_verify_block(&out.logits, &drafts, &mut seq.sampler) {
            Ok(o) => o,
            Err(e) => {
                self.free_seq_blocks(&mut seq.block_table);
                self.cache.free_slot(seq.cache_slot);
                seq.fail(format!("DFlash2 verify sampling failed: {e}"), &self.metrics);
                return;
            }
        };

        let t_after_verify = prof.then(|| {
            let _ = dev.synchronize();
            Instant::now()
        });

        let accepted_count = outcome.accepted_drafts.len();
        let keep = outcome.keep_rows;
        self.metrics.mtp.record(k, accepted_count);
        self.metrics
            .spec_verify_us_total
            .fetch_add(t_df_verify0.elapsed().as_micros() as u64, Ordering::Relaxed);
        seq.spec_steps += 1;
        seq.spec_drafted += k as u64;
        seq.spec_accepted += accepted_count as u64;

        // 3. Roll back rejected suffix across paged KV, QSA, GDN, and PLE states.
        let new_kv_len = prev_kv_len + keep;
        if keep < verify_len {
            self.truncate_seq_blocks(&mut seq.block_table, new_kv_len);
            if let Some(stash) = out.verify_stash.as_ref() {
                if let Err(e) =
                    self.model
                        .rollback_recurrent_prefixes(&mut self.cache, stash, &[(0, keep)])
                {
                    self.free_seq_blocks(&mut seq.block_table);
                    self.cache.free_slot(seq.cache_slot);
                    seq.fail(format!("DFlash2 verify rollback failed: {e}"), &self.metrics);
                    return;
                }
            }
        }
        seq.kv_len = new_kv_len;

        // 4. Emit accepted drafts + bonus token.
        let mut emitted = Vec::with_capacity(keep);
        emitted.extend_from_slice(&outcome.accepted_drafts);
        emitted.push(outcome.bonus_token);

        for &tok in &emitted {
            match seq.emit_token(&self.tokenizer, tok) {
                Ok(Some(reason)) => {
                    self.metrics
                        .live_generated_tokens
                        .fetch_add(1, Ordering::Relaxed);
                    self.free_seq_blocks(&mut seq.block_table);
                    self.cache.free_slot(seq.cache_slot);
                    seq.finish(reason, &self.metrics);
                    return;
                }
                Ok(None) => {
                    self.metrics
                        .live_generated_tokens
                        .fetch_add(1, Ordering::Relaxed);
                }
                Err(e) => {
                    self.free_seq_blocks(&mut seq.block_table);
                    self.cache.free_slot(seq.cache_slot);
                    seq.fail(format!("DFlash2 emit token failed: {e}"), &self.metrics);
                    return;
                }
            }
        }

        // 5. Ingest accepted target hidden taps [0..keep] and propose next parallel block!
        let remaining_budget = seq
            .sampler
            .params()
            .max_tokens
            .saturating_sub(seq.generated_tokens.len());
        let eff_blk = self
            .cfg
            .dflash_block_size
            .unwrap_or(dflash.config().block_size)
            .clamp(2, 8);
        let next_k = (eff_blk - 1).min(remaining_budget.saturating_sub(1));
        if let (Some(df_st), Some(aux_h)) = (seq.dflash.as_mut(), &out.aux_hidden) {
            let t_df_draft0 = Instant::now();
            let full_vocab = self.model.config().vocab_size;
            df_st.observe_tokens(&emitted, full_vocab);
            let res = (|| -> candle_core::Result<()> {
                let keep_aux = if keep == verify_len {
                    aux_h.clone()
                } else {
                    aux_h.narrow(0, 0, keep)?.contiguous()?
                };
                let t_ing0 = prof.then(Instant::now);
                dflash.ingest_target_hidden(&keep_aux, prev_kv_len, &mut df_st.kv_cache)?;
                let t_dr0 = prof.then(|| {
                    let _ = dev.synchronize();
                    Instant::now()
                });
                if next_k > 0 {
                    df_st.pending_drafts = dflash_draft_block(
                        &self.model,
                        &dflash,
                        df_st,
                        outcome.bonus_token,
                        seq.kv_len,
                        eff_blk,
                        next_k,
                    )?;
                }
                if let (Some(t0), Some(tv), Some(ti), Some(td)) = (t_step0, t_after_verify, t_ing0, t_dr0) {
                    let _ = dev.synchronize();
                    let tend = Instant::now();
                    eprintln!(
                        "DFLASH_PROF graph={} vlen={} keep={} | verify={:.2}ms ingest={:.2}ms draft={:.2}ms tot={:.2}ms",
                        used_graph,
                        verify_len,
                        keep,
                        tv.duration_since(t0).as_secs_f64() * 1000.0,
                        td.duration_since(ti).as_secs_f64() * 1000.0,
                        tend.duration_since(td).as_secs_f64() * 1000.0,
                        tend.duration_since(t0).as_secs_f64() * 1000.0,
                    );
                }
                Ok(())
            })();
            if let Err(e) = res {
                self.free_seq_blocks(&mut seq.block_table);
                self.cache.free_slot(seq.cache_slot);
                seq.fail(format!("DFlash2 ingest/draft failed: {e}"), &self.metrics);
                return;
            }
            self.metrics
                .spec_draft_us_total
                .fetch_add(t_df_draft0.elapsed().as_micros() as u64, Ordering::Relaxed);
        }

        self.decoding.push(seq);
    }
}
