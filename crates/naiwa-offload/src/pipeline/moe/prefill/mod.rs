//! `--prefill-stream`: GPU-streamed prefill over pinned host stacks / loaned cache-slab spans.

mod planner;

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use candle_core::quantized::QTensor;
use candle_core::{DType, Device, Shape, Tensor};
use naiwa_quant::{Activation, ExpertLoadRequest, MoEExperts};
use parking_lot::RwLock;
use tracing::{debug, info, warn};

use crate::memory::slab::{BorrowGate, Slab};
use crate::memory::{free_bytes, trim_device_pool, Layers, SlotMemory};
use crate::transport::{DmaEngine, DmaHandle, DmaLane};

use super::mib;
use self::planner::{
    activation_bytes, chunk_scratch, log_plan, plan_budget, prompt_step_ceiling,
    publish_prompt_step_ceiling, Plan, CHUNK_HEAD, MAX_DEPTH, MAX_HEADROOM, PLAN_GRID,
};

pub use self::planner::{
    set_prompt_step_ceiling, set_prompt_step_publisher, DEFAULT_DEPTH, DEFAULT_MIN_TOKENS,
};

#[derive(Default)]
struct LayerBuf {
    loaded: Option<usize>,
    queued: Option<Instant>,
    bytes: usize,
    memory: Option<[SlotMemory; 3]>,
    experts: Option<MoEExperts>,
    released: Option<DmaHandle>,
    ready: Option<DmaHandle>,
}

#[derive(Default, Clone)]
struct Peak {
    free_at_start: usize,
    min_free: usize,
    low_layer: usize,
    trace: Vec<(usize, usize)>,
    layers: usize,
    rows: usize,
}

pub struct PrefillStream {
    device: Device,
    copy: Arc<DmaEngine>,
    num_experts: usize,
    top_k: usize,
    split: usize,
    act: Activation,
    layers: RwLock<Vec<Option<[Arc<QTensor>; 3]>>>,
    bufs: Vec<Mutex<LayerBuf>>,
    plan: Mutex<Option<Plan>>,
    refused: AtomicBool,
    checked: AtomicBool,
    min_tokens: usize,
    peak: Mutex<Peak>,
    last_entry: Mutex<Option<Instant>>,
    pub(super) slab: Option<Arc<Slab>>,
    cache: Option<Arc<Layers>>,
    borrow_gate: Arc<BorrowGate>,
}

impl PrefillStream {
    pub fn register(&self, layer: usize, experts: &MoEExperts) {
        let Some((g, u, d)) = experts.expert_qtensors() else { return };
        let mut layers = self.layers.write();
        if layers.len() <= layer { layers.resize_with(layer + 1, || None); }
        layers[layer] = Some([g, u, d]);
    }

    fn stacks(&self, layer: usize) -> Option<[Arc<QTensor>; 3]> {
        self.layers.read().get(layer).and_then(|s| s.clone())
    }

    pub(super) fn layer_bytes(&self) -> usize {
        const ROW_PADDING_MARGIN: usize = 4 << 20;
        self.layers.read().iter().flatten()
            .map(|s| s.iter().map(|t| t.storage_size_in_bytes()).sum::<usize>() + ROW_PADDING_MARGIN)
            .max().unwrap_or(0)
    }

    fn aligned_span(&self) -> usize { (self.layer_bytes() + (2 << 20) - 1) & !((2 << 20) - 1) }
    pub(super) fn borrows(&self) -> bool { Slab::borrowing() && self.slab.is_some() && self.cache.is_some() }
    fn current(&self) -> Plan { self.plan.lock().unwrap().unwrap_or_default() }

    fn decide(&self, reserve: usize) -> Option<(Plan, usize)> {
        let free = free_bytes(&self.device).unwrap_or(0);
        let lend = if self.borrows() { self.slab.as_ref().map_or(0, |s| s.bytes()) } else { 0 };
        let (stride, chunk) = plan_budget(free, self.layer_bytes(), prompt_step_ceiling(), self.borrows(), reserve, lend, self.bufs.len())?;
        Some((Plan { stride, chunk }, free))
    }

    fn apply_plan(&self, reserve: usize, label: &str) -> Option<usize> {
        let (decision, free) = self.decide(reserve)?;
        *self.plan.lock().unwrap() = Some(decision);
        log_plan(self, decision, free, label);
        Some(decision.chunk)
    }

    fn borrow_buffers(&self, layer: usize, buf: usize, stacks: &[Arc<QTensor>; 3]) -> candle_core::Result<[SlotMemory; 3]> {
        let (slab, span) = (self.slab.as_ref().expect("borrows"), self.aligned_span());
        let mut offset = buf * span;
        let mut out = Vec::with_capacity(3);
        for stack in stacks {
            let padded = stack.shape().elem_count() + candle_core::quantized::cuda::MATRIX_ROW_PADDING;
            let storage = slab.borrow_at(offset, padded, stack.dtype(), &self.device)?;
            offset = (offset + storage.allocated_bytes() + 255) & !255;
            out.push(SlotMemory::from_storage(stack, storage)?);
        }
        if crate::config::diag().layer_dbg {
            let used = offset - buf * span;
            let kinds: Vec<_> = stacks.iter().map(|s| format!("{:?}/{}el/{}b", s.dtype(), s.shape().elem_count(), s.storage_size_in_bytes())).collect();
            eprintln!("LAYOUT layer={layer} buf={buf} span={span} used={used} over={} pad={} {}", used as i64 - span as i64, candle_core::quantized::cuda::MATRIX_ROW_PADDING, kinds.join(" "));
        }
        Ok([out.remove(0), out.remove(0), out.remove(0)])
    }

    fn begin_chunk(&self, layer: usize) -> candle_core::Result<()> {
        if !self.borrows() || layer != 0 { return Ok(()); }
        let (Some(slab), Some(cache)) = (self.slab.as_ref(), self.cache.as_ref()) else { return Ok(()) };
        let stride = self.current().stride.max(1);
        let loaned = stride * self.aligned_span();
        crate::task::quiesce_idle(true);
        { let _g = self.borrow_gate.lock_access(); self.borrow_gate.set_borrowed(true); }
        let base = slab.base()?;
        self.copy.handoff(DmaLane::Compute)?;
        let zeroed = loaned.min(slab.bytes());
        #[cfg(feature = "cuda")]
        unsafe { self.copy.zero(DmaLane::Copy, base, zeroed)?; }
        let emptied = cache.empty_range(base, base + zeroed as u64);
        self.copy.sync(DmaLane::Copy)?;
        crate::dbg_note("prefill_borrow", &format!("chunk: borrowed {:.0} MiB of the pool in {stride} range(s), {emptied} slots emptied", mib(loaned)));
        Ok(())
    }

    fn reserve(&self) -> candle_core::Result<usize> {
        if self.checked.swap(true, Ordering::AcqRel) { return Ok(self.current().stride); }
        let _ = trim_device_pool(&self.device);
        let prev = self.current();
        if let Some((now, free)) = self.decide(0) {
            let decision = Plan { stride: now.stride.min(prev.stride.max(1)), chunk: now.chunk.min(if prev.chunk == 0 { now.chunk } else { prev.chunk }) };
            *self.plan.lock().unwrap() = Some(decision);
            log_plan(self, decision, free, "first chunk");
            if decision.chunk < prev.chunk {
                publish_prompt_step_ceiling(decision.chunk);
                info!("prefill: the prompt step drops from {} to {} tokens for the rest of the session", prev.chunk, decision.chunk);
            }
            return Ok(decision.stride);
        }
        let (free, borrows, lb) = (free_bytes(&self.device).unwrap_or(0), self.borrows(), self.layer_bytes());
        let head = if borrows { CHUNK_HEAD } else { MAX_HEADROOM };
        let floor = (if borrows { 0 } else { lb }) + chunk_scratch(PLAN_GRID) + head;
        let give_up = (0..4096usize).step_by(64).map(|m| m << 20)
            .find(|&r| plan_budget(free + r, lb, prompt_step_ceiling(), borrows, 0, 0, 2).is_some())
            .unwrap_or(4096 << 20);
        let buf_msg = if borrows { "no layer buffer (the pool lends them)".into() } else { format!("one {:.0} MiB layer buffer", mib(lb)) };
        warn!(
            "prefill stream: off ({buf_msg} + {:.0} MiB chunk scratch for a {}-row chunk + {:.0} MiB headroom = {:.0} MiB does not fit in {:.0} MiB free). \
             The whole prompt then runs on the CPU, 41x slower: drop --expert-cache-gb by at least {:.2} GB (or drop --prefill-stream, or set NAIWA_PREFILL_ALLOW_CPU=1 to accept the slow path)",
            mib(chunk_scratch(prev.chunk.max(PLAN_GRID))), prev.chunk.max(PLAN_GRID), mib(head), mib(floor), mib(free), (give_up as f64) / (1u64 << 30) as f64,
        );
        let cfg = crate::config::runtime();
        if !cfg.prefill_allow_cpu {
            self.refused.store(true, Ordering::Release);
            candle_core::bail!("prefill stream does not fit - see the warning above for the --expert-cache-gb to drop to. Set NAIWA_PREFILL_ALLOW_CPU=1 to run the prompt on the CPU anyway (41x slower), or drop --prefill-stream");
        }
        if cfg.prefill_strict {
            candle_core::bail!(
                "prefill stream: off (one {:.0} MiB layer buffer + {:.0} MiB activations + {:.0} MiB headroom does not fit in {:.0} MiB free), \
                 and NAIWA_PREFILL_STRICT is set. Lower --expert-cache-gb to leave room for the stream, or unset NAIWA_PREFILL_STRICT to let the CPU take the chunk (33x slower)",
                mib(lb), mib(activation_bytes(prev.chunk.max(256))), mib(MAX_HEADROOM), mib(free),
            );
        }
        *self.plan.lock().unwrap() = Some(Plan::default());
        Ok(0)
    }

    fn downgrade(&self, stride: usize) -> candle_core::Result<()> {
        if crate::config::runtime().prefill_strict {
            candle_core::bail!("prefill stream: a buffer was refused with CUDA OOM (stride {stride}) and NAIWA_PREFILL_STRICT is set; the stream would otherwise continue with fewer buffers");
        }
        let next = stride.saturating_sub(1);
        *self.plan.lock().unwrap() = Some(Plan { stride: next, chunk: self.current().chunk });
        for buf in &self.bufs {
            let mut b = buf.lock().unwrap();
            (b.loaded, b.experts, b.memory) = (None, None, None);
        }
        trim_device_pool(&self.device)?;
        warn!("prefill stream: out of device memory with {stride} layer buffer(s); continuing with {next} — this chunk's remaining layers and the next chunk's first layers stay on the CPU");
        Ok(())
    }

    fn load(&self, layer: usize, stride: usize) -> candle_core::Result<bool> {
        let Some(stacks) = self.stacks(layer) else { return Ok(false) };
        let mut buf = self.bufs[layer % stride.max(1)].lock().unwrap();
        if buf.loaded == Some(layer) { return Ok(true); }
        buf.loaded = None;
        let fits = buf.memory.as_ref().is_some_and(|m| {
            m.iter().zip(&stacks).all(|(m, s)| m.tensor().dtype() == s.dtype() && m.tensor().shape() == s.shape())
        });
        if !fits {
            let t_realloc = Instant::now();
            if buf.memory.is_some() {
                crate::dbg_note("prefill_load", &format!("layer {layer}: waiting for the old upload"));
                if let Some(ready) = buf.ready.take() { ready.wait(DmaLane::Compute)?; }
                crate::dbg_note("prefill_load", &format!("layer {layer}: old upload settled"));
            }
            (buf.experts, buf.memory) = (None, None);
            let bytes: usize = stacks.iter().map(|s| s.storage_size_in_bytes()).sum();
            if tracing::enabled!(tracing::Level::DEBUG) {
                debug!("prefill stream: {:.0} MiB buffer for layer {layer} ({:.0} MiB free before it)", mib(bytes), free_bytes(&self.device).map_or(-1.0, mib));
            }
            crate::dbg_note("prefill_load", &format!("layer {layer}: allocating ({} bytes/stack)", stacks[0].storage_size_in_bytes()));
            let memory = if self.borrows() {
                self.borrow_buffers(layer, layer % self.current().stride.max(1), &stacks)?
            } else {
                [SlotMemory::alloc_like(&self.device, &stacks[0])?, SlotMemory::alloc_like(&self.device, &stacks[1])?, SlotMemory::alloc_like(&self.device, &stacks[2])?]
            };
            self.copy.handoff(DmaLane::Compute)?;
            debug!("prefill stream: {} MiB buffer for layer {layer}'s experts", bytes >> 20);
            buf.experts = Some(MoEExperts::from_qtensors(Arc::clone(memory[0].tensor()), Arc::clone(memory[1].tensor()), Arc::clone(memory[2].tensor()), self.num_experts, self.top_k, self.act));
            buf.memory = Some(memory);
            crate::dbg_note("prefill_realloc", &format!("layer {layer} shape change took {:?}", t_realloc.elapsed()));
        }
        let data = [stacks[0].data()?, stacks[1].data()?, stacks[2].data()?];
        buf.bytes = data.iter().map(|d| d.len()).sum();
        let queued = Instant::now();
        crate::dbg_note("prefill_load", &format!("layer {layer}: queueing {} bytes", buf.bytes));
        let released = buf.released.take();
        buf.ready = Some(self.copy.timed_mark(DmaLane::Copy, || {
            if let Some(rel) = released { rel.wait(DmaLane::Copy)?; }
            for (mem, src) in buf.memory.as_ref().expect("allocated").iter().zip(&data) {
                unsafe { mem.upload_async(&self.copy, src, false)? };
            }
            Ok(())
        })?);
        (buf.queued, buf.loaded) = (Some(queued), Some(layer));
        Ok(true)
    }

    fn dispatch(&self, experts: &MoEExperts, buf: &LayerBuf, xs: &Tensor, topk_weights: &Tensor, topk_ids: &Tensor) -> candle_core::Result<Tensor> {
        let whole = || experts.forward(xs, topk_weights.clone(), topk_ids);
        let g = self.split;
        static LOGGED: OnceLock<()> = OnceLock::new();
        if LOGGED.set(()).is_ok() { crate::dbg_note("prefill_split", &format!("dispatch: g={g} experts={}", self.num_experts)); }
        if g <= 1 || self.num_experts % g != 0 { return whole(); }
        let Some(memory) = buf.memory.as_ref() else { return whole() };
        match self.dispatch_split(experts, memory, xs, topk_weights, topk_ids, g, self.num_experts / g) {
            Ok(out) => Ok(out),
            Err(e) => {
                static WARNED: OnceLock<()> = OnceLock::new();
                if WARNED.set(()).is_ok() { warn!("prefill split {g}: {e}; the chunk runs its experts as whole layers from here"); }
                whole()
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_split(&self, experts: &MoEExperts, memory: &[SlotMemory; 3], xs: &Tensor, topk_weights: &Tensor, topk_ids: &Tensor, g: usize, per: usize) -> candle_core::Result<Tensor> {
        let (dev, id_shape, ids_f32) = (self.device.as_cuda_device()?, topk_ids.shape(), topk_ids.to_dtype(DType::F32)?);
        let mut acc: Option<Tensor> = None;
        for k in 0..g {
            let a = k * per;
            let mut views = Vec::with_capacity(3);
            for mem in memory {
                let dims = mem.tensor().shape().dims();
                if dims[0] != self.num_experts || a + per > dims[0] {
                    crate::dbg_note("prefill_split", &format!("no view: rows {} against {} experts, range {a}+{per}", dims[0], self.num_experts));
                    return experts.forward(xs, topk_weights.clone(), topk_ids);
                }
                let (cols, dt) = (dims[1..].iter().product::<usize>(), mem.tensor().dtype());
                let per_row = cols.div_ceil(dt.block_size()) * dt.type_size();
                let mut shape = dims.to_vec();
                shape[0] = per;
                match mem.sub_view(a * per_row, per * cols, Shape::from_dims(&shape), dev) {
                    Ok(v) => views.push(Arc::new(v)),
                    Err(e) => {
                        crate::dbg_note("prefill_split", &format!("no view at {a}+{per} rows ({per_row} B/row, {cols} cols): {e}"));
                        return experts.forward(xs, topk_weights.clone(), topk_ids);
                    }
                }
            }
            let sub = MoEExperts::from_qtensors(views.remove(0), views.remove(0), views.remove(0), per, self.top_k, self.act);
            let (lo, hi) = (Tensor::full(a as f32, id_shape, topk_ids.device())?, Tensor::full((a + per) as f32, id_shape, topk_ids.device())?);
            let inside = ids_f32.broadcast_ge(&lo)?.to_dtype(DType::F32)?.mul(&ids_f32.broadcast_lt(&hi)?.to_dtype(DType::F32)?)?;
            let w = topk_weights.to_dtype(DType::F32)?.mul(&inside)?.to_dtype(topk_weights.dtype())?;
            let local = ids_f32.broadcast_sub(&lo)?.mul(&inside)?.to_dtype(topk_ids.dtype())?;
            let part = sub.forward(xs, w, &local)?;
            acc = Some(match acc { None => part, Some(prev) => prev.add(&part)? });
        }
        Ok(acc.expect("at least one sub-range"))
    }

    fn sample_peak(&self, layer: usize, rows: usize) {
        if !crate::config::diag().prefill_peak { return; }
        let Some(free) = free_bytes(&self.device) else { return };
        let total = self.layers.read().len();
        let mut peak = self.peak.lock().unwrap();
        if layer == 0 || peak.free_at_start == 0 {
            *peak = Peak { free_at_start: free, min_free: free, low_layer: layer, trace: Vec::with_capacity(total), layers: 0, rows };
            if layer != 0 { return; }
        }
        if peak.min_free > free { (peak.low_layer, peak.min_free) = (layer, free); }
        peak.trace.push((layer, free));
        peak.layers += 1;
        if total == 0 || peak.layers < total { return; }
        let plan = self.current();
        info!(
            "prefill peak (low water at layer {}): chunk {} rows, {} layers, {:.0} MiB used ({:.0} MiB free at start, {:.0} MiB low water); layer buffer {:.0} MiB, planner estimate {:.0} MiB (act {:.0})",
            peak.low_layer, peak.rows, peak.layers, mib(peak.free_at_start.saturating_sub(peak.min_free)),
            mib(peak.free_at_start), mib(peak.min_free), mib(self.layer_bytes() * plan.stride),
            mib(activation_bytes(plan.chunk) + MAX_HEADROOM), mib(activation_bytes(plan.chunk)),
        );
        let trace: Vec<_> = peak.trace.iter().map(|(l, f)| format!("{l}:{}", peak.free_at_start.saturating_sub(*f) >> 20)).collect();
        info!("prefill peak trace (layer: MiB used): {}", trace.join(" "));
        let (live, retired) = naiwa_quant::moe_workspace_bytes();
        info!("prefill peak: MoE workspaces {:.0} MiB live + {:.0} MiB retired (freed only when a graph may hold them)", mib(live), mib(retired));
        peak.free_at_start = 0;
    }

    fn note_req_time(&self, layer: usize) {
        if !crate::config::diag().req_time { return; }
        static FIRST: AtomicU64 = AtomicU64::new(0);
        let now_us = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_micros() as u64);
        if layer == 0 { FIRST.store(now_us, Ordering::Relaxed); }
        if self.layers.read().iter().rposition(|l| l.is_some()) == Some(layer) {
            let first = FIRST.load(Ordering::Relaxed);
            crate::dbg_note("req_time", &format!("submit_us={first} first_layer_us={first} last_layer_us={now_us} layers_us={}", now_us - first));
        }
    }

    pub fn forward(&self, layer: usize, xs: &Tensor, topk_weights: &Tensor, topk_ids: &Tensor) -> candle_core::Result<Option<Tensor>> {
        let (batch, seq, _) = xs.dims3()?;
        if seq == 1 { return Ok(None); }
        if self.refused.load(Ordering::Acquire) {
            candle_core::bail!("prefill stream refused: it did not fit at startup and NAIWA_PREFILL_ALLOW_CPU was not set, so this prompt cannot run (drop --expert-cache-gb, see the startup warning)");
        }
        let rows = batch * seq;
        if rows < self.min_tokens || self.stacks(layer).is_none() {
            crate::dbg_note("prefill_stream", &format!("layer {layer}: {rows} rows below the {}-row stream threshold - CPU path", self.min_tokens));
            if rows >= self.min_tokens {
                crate::dbg_note("prefill_stream", &format!("layer {layer}: declined {rows} rows - no host stacks registered (registered: {})", self.layers.read().iter().flatten().count()));
            }
            return Ok(None);
        }

        self.note_req_time(layer);
        let entry = Instant::now();
        let gap = {
            let mut last = self.last_entry.lock().unwrap();
            let prev = if layer == 0 { None } else { *last };
            *last = Some(entry);
            prev.map(|p| entry.duration_since(p))
        };
        self.sample_peak(layer, rows);

        let mut stride = self.reserve()?;
        if stride == 0 { return Ok(None); }
        if layer == 0 && !self.borrows() { crate::task::quiesce_idle(true); }
        self.begin_chunk(layer)?;

        let loaded = match self.load(layer, stride) {
            Ok(loaded) => loaded,
            Err(e) if e.to_string().contains("OUT_OF_MEMORY") || e.to_string().contains("out of memory") => {
                self.downgrade(stride)?;
                stride = stride.saturating_sub(1);
                if stride == 0 { return Ok(None); }
                self.load(layer, stride)?
            }
            Err(e) => return Err(e),
        };
        if !loaded { return Ok(None); }

        let prefetch = if stride > 1 {
            let t = Instant::now();
            for ahead in 1..stride {
                if let Err(e) = self.load(layer + ahead, stride) { warn!("prefill stream: could not prefetch layer {}: {e}", layer + ahead); }
            }
            t.elapsed()
        } else {
            Duration::ZERO
        };

        let mut buf = self.bufs[layer % stride].lock().unwrap();
        let (t_wait, ready) = (Instant::now(), buf.ready.take());
        if let Some(ready) = &ready { ready.wait(DmaLane::Compute)?; }
        let waited = t_wait.elapsed();
        if let Some(us) = ready.as_ref().and_then(|r| r.micros()) {
            crate::dbg_note("prefill_copy", &format!("layer {layer}: {} MiB in {:.1} ms, {:.1} GB/s (own), queue-to-consumer {:?}", buf.bytes >> 20, us / 1e3, buf.bytes as f64 / (us as f64 * 1e3) * 1e9, buf.queued.map(|q| q.elapsed()).unwrap_or_default()));
        }

        let t_compute = Instant::now();
        let out = self.dispatch(buf.experts.as_ref().expect("loaded"), &buf, xs, topk_weights, topk_ids);
        let transport = buf.queued.map(|q| {
            let copy = q.elapsed();
            format!(" copy={copy:?} {:.1} GB/s {} MiB x 3", buf.bytes as f64 / copy.as_secs_f64().max(1e-9) / 1e9, buf.bytes >> 20)
        });
        crate::dbg_note("prefill_stream", &format!("layer {layer} rows {rows} stride {stride} gap={gap:?} pf={prefetch:?} dma_wait={waited:?} compute={:?}{}", t_compute.elapsed(), transport.unwrap_or_default()));
        buf.released = Some(self.copy.mark(DmaLane::Compute)?);
        if self.borrows() && layer + 1 >= self.layers.read().len() {
            self.copy.handoff(DmaLane::Compute)?;
            self.copy.sync(DmaLane::Copy)?;
        }
        out.map(Some)
    }
}

impl Drop for PrefillStream {
    fn drop(&mut self) { let _ = self.copy.sync(DmaLane::Copy); }
}

pub struct PrefillStreams {
    streams: Mutex<Vec<(Device, Arc<PrefillStream>)>>,
    min_tokens: usize,
    depth: usize,
    split: usize,
}

impl PrefillStreams {
    pub fn new(min_tokens: usize, depth: usize, split: usize) -> Self {
        Self { streams: Mutex::default(), min_tokens, depth, split }
    }

    fn plan_inner(&self, reserve: usize, label: &str) -> Option<usize> {
        let chunk = self.streams.lock().unwrap().iter().filter_map(|(_, s)| s.apply_plan(reserve, label)).min()?;
        publish_prompt_step_ceiling(chunk);
        Some(chunk)
    }

    pub fn plan(&self) -> Option<usize> {
        let chunk = self.plan_inner(crate::config::runtime().kv_reserve_bytes, "warmup")?;
        info!("prefill: the scheduler's prompt step is capped at {chunk} tokens (from --max-num-batched-tokens/--max-prefill-chunk-tokens {})", prompt_step_ceiling());
        Some(chunk)
    }

    pub fn plan_after_kv(&self) -> Option<usize> {
        // Reserve 160 MiB for lazy cuBLAS/MMQ/MoE scratch workspaces allocated on the first
        // forward pass (measured ~114 MiB on RTX 4070) so the first prefill chunk never
        // over-commits above actual runtime free VRAM without unnecessarily halving 1024 -> 512.
        let chunk = self.plan_inner(160 << 20, "post-kv")?;
        info!("prefill: post-KV prompt step capped at {chunk} tokens");
        Some(chunk)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attach(
        &self, ctx: &ExpertLoadRequest<'_>, experts: &MoEExperts, pinned: bool,
        slab: Option<Arc<Slab>>, cache: Option<Arc<Layers>>, borrow_gate: Arc<BorrowGate>,
    ) -> candle_core::Result<Option<Arc<PrefillStream>>> {
        if ctx.site.is_mtp || !pinned || experts.expert_qtensors().is_none() { return Ok(None); }
        let device = ctx.layer_device;
        let mut streams = self.streams.lock().unwrap();
        let stream = match streams.iter().find(|(d, _)| d.same_device(device)) {
            Some((_, ps)) => Arc::clone(ps),
            None => {
                let Some(copy) = DmaEngine::for_device(device) else { return Ok(None) };
                let depth = self.depth.clamp(1, MAX_DEPTH);
                let ps = Arc::new(PrefillStream {
                    device: device.clone(), copy, num_experts: ctx.config.num_experts,
                    top_k: ctx.config.num_experts_per_tok, split: self.split.clamp(1, 8), act: ctx.act,
                    layers: RwLock::default(), bufs: (0..depth).map(|_| Mutex::default()).collect(),
                    plan: Mutex::new(None), refused: AtomicBool::new(false), checked: AtomicBool::new(false),
                    min_tokens: self.min_tokens, peak: Mutex::default(), last_entry: Mutex::new(None),
                    slab, cache, borrow_gate,
                });
                streams.push((device.clone(), Arc::clone(&ps)));
                ps
            }
        };
        stream.register(ctx.site.layer, experts);
        Ok(Some(stream))
    }
}
