//! `GpuCacheMoeProvider`: builds one cached layer per MoE block and runs post-load warmup.

use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex, Once, OnceLock};

use candle_core::{DType, Device};
use naiwa_quant::{ExpertLoadRequest, MoEExperts, RoutedExperts, RoutedExpertsProvider};
use tracing::{debug, info, warn};

use crate::memory::host_weights::{self, PinnedStack};
use crate::memory::profile::Profile;
use crate::memory::slab::{BorrowGate, Slab};
use crate::memory::{
    alloc_bank_in, expert_range, free_bytes, resident, slot_bytes_from_stack, trim_device_pool,
    CachedLayer, LayerCache, LayerState, LayerTransport, LayerWeights, Layers, Slot, StagingRings,
    MAX_DECODE_ROWS,
};
use crate::stats;
use crate::transport::{ActivationDoorbell, DmaEngine, DmaLane};

use super::prefill::PrefillStreams;
use super::{mib, CachedExperts, CpuExperts};

struct ProviderInner {
    remaining_bytes: u64,
    bytes_per_layer: Option<u64>,
}

pub struct GpuCacheMoeProvider {
    cache_gb: f64,
    inner: Mutex<ProviderInner>,
    layers: Arc<Layers>,
    staging: Arc<StagingRings>,
    prefill: Option<PrefillStreams>,
    pcie_frac: f32,
    lookahead_swaps: usize,
    lookahead: bool,
    profile: Option<Arc<Profile>>,
    planned_layer_slots: Option<Vec<usize>>,
    num_layers: Option<usize>,
    slab: OnceLock<Option<Arc<Slab>>>,
    borrow_gate: Arc<BorrowGate>,
}

impl GpuCacheMoeProvider {
    pub fn new(
        cache_gb: f64,
        prefill: Option<PrefillStreams>,
        pcie_frac: f32,
        lookahead_swaps: usize,
        lookahead: bool,
        profile: Option<Arc<Profile>>,
    ) -> Self {
        stats::record_cache_installed();
        Self {
            cache_gb,
            inner: Mutex::new(ProviderInner { remaining_bytes: (cache_gb * (1u64 << 30) as f64) as u64, bytes_per_layer: None }),
            layers: Arc::default(), staging: Arc::default(), prefill, pcie_frac, lookahead_swaps,
            lookahead, profile, planned_layer_slots: None, num_layers: None, slab: OnceLock::new(), borrow_gate: Arc::default(),
        }
    }

    pub fn with_layer_slots(mut self, slots: Vec<usize>) -> Self {
        self.planned_layer_slots = Some(slots);
        self
    }

    pub fn with_num_layers(mut self, num_layers: usize) -> Self {
        self.num_layers = Some(num_layers.max(1));
        self
    }

    pub fn replan_prefill_after_kv(&self) {
        if let Some(prefill) = &self.prefill {
            prefill.plan_after_kv();
        }
    }

    fn slab(&self, device: &Device) -> Option<Arc<Slab>> {
        self.slab.get_or_init(|| {
            if !Slab::enabled() { return None; }
            let (ceiling, min) = (crate::config::runtime().slab_mib, crate::config::runtime().slab_min_mib);
            let mut mib_try = ceiling;
            loop {
                match Slab::new(device, mib_try << 20) {
                    Ok(slab) => {
                        let slab = Arc::new(slab);
                        let note = if mib_try < ceiling { format!(" - {mib_try} of {ceiling} MiB, the rest did not fit") } else { String::new() };
                        info!(
                            "expert cache: a {:.2} GiB lending window, carved out of the {:.1} GB budget (two layer buffers where it fits; the banks fill it first){note}",
                            slab.bytes() as f64 / (1u64 << 30) as f64, self.cache_gb,
                        );
                        return Some(slab);
                    }
                    Err(e) if mib_try > min => {
                        warn!("expert cache: a {mib_try} MiB lending window did not fit ({e}); trying {} MiB", mib_try / 2);
                        mib_try /= 2;
                    }
                    Err(e) => {
                        warn!("expert cache: no lending window ({e}); banks allocate individually, and the prompt path keeps its own buffers");
                        return None;
                    }
                }
            }
        }).clone()
    }

    /// Trim CUDA pool, seed `--expert-profile`, allocate doorbells/result ring, plan prefill,
    /// and materialize the unified staging pool. Returns `(0, rings)`.
    pub fn warmup(&self) -> candle_core::Result<(usize, usize)> {
        let layers = self.layers.all();
        #[cfg(feature = "cuda")]
        if let Some(first) = layers.first() {
            let before = free_bytes(first.slot_device()).unwrap_or(0);
            info!("expert cache: warmup sees {:.0} MiB free before the pool trim", mib(before));
            trim_device_pool(first.slot_device())?;
            let after = free_bytes(first.slot_device()).unwrap_or(0);
            info!("warmup: device pool trimmed, {:.0} -> {:.0} MiB free (+{:.0})", mib(before), mib(after), mib(after.saturating_sub(before)));
            if let Some(profile) = &self.profile {
                let (t0, share) = (std::time::Instant::now(), crate::config::runtime().profile_fill);
                let mut filled = 0usize;
                for layer in &layers {
                    let budget = ((layer.state().lock().unwrap().usable as f64) * share).round() as usize;
                    for &expert in profile.layer(layer.layer()).iter().take(budget) {
                        match layer.admit(expert, true) {
                            Ok(Some(_)) => filled += 1,
                            Ok(None) => {}
                            Err(e) => warn!("expert profile: layer {} expert {expert}: {e}", layer.layer()),
                        }
                    }
                }
                first.slot_device().as_cuda_device()?.cuda_stream().synchronize().map_err(candle_core::Error::wrap)?;
                let (slots, usable) = layers.iter().fold((0, 0), |(s, u), l| {
                    let st = l.state().lock().unwrap();
                    (s + st.slots.iter().filter(|x| x.expert.is_some()).count(), u + st.usable)
                });
                info!(
                    "expert profile: {} -> seeded {filled} of {usable} slots in {:.2} s; {slots} resident ({} were warm already, NAIWA_PROFILE_FILL={share})",
                    profile.source, t0.elapsed().as_secs_f64(), slots.saturating_sub(filled)
                );
            }
            for layer in &layers {
                layer.warmup_doorbell()?;
            }
            crate::task::warmup(first.slot_device(), MAX_DECODE_ROWS * first.hidden())?;
        }
        if let Some(prefill) = &self.prefill {
            prefill.plan();
        }
        #[cfg(feature = "cuda")]
        if let Some(free) = layers.first().and_then(|l| free_bytes(l.slot_device())) {
            info!("expert cache: {:.0} MiB free with the rings and mapped buffers built", mib(free));
        }
        let mut rings = 0usize;
        if self.pcie_frac > 0.0 {
            if let Some(first) = layers.first() {
                let mut max_proj = [0usize; 3];
                for (g, u, d) in layers.iter().filter_map(|l| l.cpu().expert_qtensors()) {
                    for (i, s) in [g, u, d].iter().enumerate() {
                        if let Ok(r) = expert_range(s, 0) { max_proj[i] = max_proj[i].max(r.len()); }
                    }
                }
                self.staging.warmup_pool(max_proj, first.slot_device())?;
            }
            for layer in &layers { layer.warmup_staging_ring()?; }
            rings = self.staging.creations();
        }
        Ok((0, rings))
    }
}

impl RoutedExpertsProvider for GpuCacheMoeProvider {
    fn build(&self, ctx: ExpertLoadRequest<'_>) -> candle_core::Result<Option<Arc<dyn RoutedExperts>>> {
        if ctx.layer_device.is_cpu() {
            return Ok(None);
        }
        let (gate, up, down) = (ctx.load_stacks)(&Device::Cpu)?;
        let cpu_experts = MoEExperts::from_qtensors(gate, up, down, ctx.config.num_experts, ctx.config.num_experts_per_tok, ctx.act);
        let huge_bytes = host_weights::advise_expert_stacks(&cpu_experts)?;

        if ctx.site.is_mtp {
            return Ok(Some(match resident::build(&cpu_experts, ctx.layer_device, ctx.config.num_experts, ctx.config.num_experts_per_tok, ctx.act)? {
                Some(pool) => pool,
                None => Arc::new(CpuExperts::new(cpu_experts, ctx.act, ctx.layer_device.clone(), ctx.site.layer, None, Vec::new())),
            }));
        }

        let (num_experts, layer_idx) = (ctx.config.num_experts, ctx.site.layer);
        let (slot_bytes, is_quantized) = match cpu_experts.expert_qtensors().as_ref().and_then(slot_bytes_from_stack) {
            Some(sb) => (sb, true),
            None => (3u64 * ctx.config.hidden_size as u64 * ctx.config.moe_intermediate_size as u64 * 2, false),
        };

        let mut inner = self.inner.lock().unwrap();
        if inner.bytes_per_layer.is_none() {
            let est_layers = self.num_layers.unwrap_or(48) as u64;
            if let Some(free) = free_bytes(&ctx.layer_device) {
                info!("expert cache: layer 0 budget decision, {:.0} MiB device free now, {:.0} MiB requested", mib(free), self.cache_gb * 1024.0);
            }
            let per_layer = inner.remaining_bytes / est_layers;
            inner.bytes_per_layer = Some(per_layer);
            if let Some(plan) = &self.planned_layer_slots {
                let total: usize = plan.iter().sum();
                info!(
                    "expert cache: {:.2} GiB total, {total} planned slots across {} layers (global profile-weighted: min={}, max={}, avg={:.1}/layer)",
                    self.cache_gb, plan.len(), plan.iter().copied().min().unwrap_or(0), plan.iter().copied().max().unwrap_or(0),
                    total as f64 / plan.len().max(1) as f64,
                );
            } else {
                info!(
                    "expert cache: {:.1} GB total, ~{} slots/layer (estimated {est_layers} layers, {slot_bytes} bytes/slot for layer 0; \
                     every layer's slots are priced from its own three projections, so the count varies by layer)",
                    self.cache_gb, per_layer / slot_bytes.max(1),
                );
            }
        }
        let num_slots = match self.planned_layer_slots.as_ref().and_then(|p| p.get(layer_idx).copied()) {
            Some(planned) => planned.min(num_experts).min((inner.remaining_bytes / slot_bytes.max(1)) as usize),
            None => ((inner.bytes_per_layer.unwrap() / slot_bytes.max(1)) as usize).min(num_experts),
        };
        let remaining_before = inner.remaining_bytes;
        if num_slots > 0 {
            inner.remaining_bytes = inner.remaining_bytes.saturating_sub(slot_bytes * num_slots as u64);
        }
        drop(inner);

        let slot_device = ctx.layer_device.clone();
        let slab = self.slab(&slot_device);
        let (pinned, pin_failed) = if num_slots > 0 || self.prefill.is_some() {
            host_weights::pin_expert_stacks(&cpu_experts, &slot_device)
        } else {
            (Vec::new(), 0)
        };
        let prefill = match &self.prefill {
            Some(streams) => streams.attach(&ctx, &cpu_experts, pin_failed == 0, slab.clone(), Some(Arc::clone(&self.layers)), Arc::clone(&self.borrow_gate))?,
            None => None,
        };
        if num_slots == 0 {
            debug!("expert cache: layer {layer_idx} gets 0 slots ({slot_bytes} bytes/slot, remaining {remaining_before} B); skipping");
            return Ok(Some(Arc::new(CpuExperts::new(cpu_experts, ctx.act, slot_device, layer_idx, prefill, pinned))));
        }

        debug!("expert cache: layer {layer_idx} → {num_slots} GPU slots / {num_experts} experts ({}, {slot_bytes} B/slot)", if is_quantized { "quantized" } else { "dense" });
        debug!("expert cache: layer {layer_idx} stacks: {} MiB on huge pages, {} MiB pinned", huge_bytes >> 20, pinned.iter().map(PinnedStack::len).sum::<usize>() >> 20);
        if pin_failed > 0 {
            static WARNED: Once = Once::new();
            WARNED.call_once(|| warn!("expert cache: some expert stacks could not be pinned; their slot fills copy from pageable memory (slower). Run with -v for details"));
        }

        let hidden = ctx.config.hidden_size;
        let router = ctx.router_weight.and_then(|w| {
            w.to_device(&Device::Cpu).and_then(|t| t.to_dtype(DType::F32))
                .map_err(|e| debug!("expert cache: layer {layer_idx} router transfer failed: {e}")).ok()
        });
        let lookahead_chan = if slot_device.is_cuda() && router.is_some() {
            match ActivationDoorbell::new(&slot_device, 16 * hidden) {
                Ok(Some(c)) => Some(c),
                Ok(None) => { debug!("expert cache: no mapped memory for the lookahead doorbell"); None }
                Err(e) => { debug!("expert cache: lookahead doorbell failed: {e}"); None }
            }
        } else { None };

        let mut dma = DmaEngine::for_device(&slot_device);
        let slots: Vec<Slot> = (0..num_slots).map(|_| Slot::empty()).collect();
        if let (Some(dma), Some(stacks)) = (&dma, cpu_experts.expert_qtensors()) {
            for (i, buf) in alloc_bank_in(dma, slab.as_deref(), &stacks, 0, num_slots, &slot_device)?.into_iter().enumerate() {
                *slots[i].storage.lock() = Some(buf);
            }
            dma.handoff(DmaLane::Compute)?;
        }
        if slots.iter().all(|s| s.storage.lock().is_none()) { dma = None; }
        let cached = Arc::new(CachedLayer {
            weights: LayerWeights {
                _pinned: pinned, cpu: cpu_experts, slot_device, layer: layer_idx, hidden,
                num_experts, top_k: ctx.config.num_experts_per_tok, act: ctx.act, router,
            },
            cache: LayerCache {
                state: Mutex::new(LayerState { doorbell: None, slots, hit_counts: vec![0; num_experts], tick: 0, usable: num_slots }),
                layers: Arc::clone(&self.layers), borrow_gate: Arc::clone(&self.borrow_gate), filling: AtomicBool::new(false),
            },
            transport: LayerTransport {
                staging_enabled: dma.is_some() && self.pcie_frac > 0.0, dma, staging: Arc::clone(&self.staging),
                staging_gu_done: parking_lot::Mutex::new(None), staging_done: parking_lot::Mutex::new(None), prepublished_route: parking_lot::Mutex::new(None), preload: parking_lot::Mutex::new(None),
                lookahead_chan, pcie_frac: self.pcie_frac, lookahead_swaps: self.lookahead_swaps, lookahead: self.lookahead,
            },
        });
        self.layers.insert(layer_idx, &cached);
        Ok(Some(Arc::new(CachedExperts { layer: cached, prefill })))
    }
}
