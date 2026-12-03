//! `RoutedExpertsProvider::build` implementation for [`GpuCacheMoeProvider`].

use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

use candle_core::{DType, Device};
use naiwa_quant::{ExpertLoadRequest, MoEExperts, RoutedExperts, RoutedExpertsProvider};
use tracing::{debug, info, warn};

use crate::memory::host_weights::{self, PinnedStack};
use crate::memory::resident;
use crate::memory::{
    alloc_bank_in, slot_bytes_from_stack, CachedLayer, LayerCache, LayerState, LayerTransport,
    LayerWeights, Slot,
};
use crate::transport::{ActivationDoorbell, CopyDone, PassCell};

use super::super::{CachedExperts, CpuExperts};
use super::{attach_prefill, GpuCacheMoeProvider};

impl RoutedExpertsProvider for GpuCacheMoeProvider {
    fn build(
        &self,
        ctx: ExpertLoadRequest<'_>,
    ) -> candle_core::Result<Option<Arc<dyn RoutedExperts>>> {
        if ctx.layer_device.is_cpu() {
            return Ok(None);
        }
        let load_cpu = || -> candle_core::Result<MoEExperts> {
            let (gate, up, down) = (ctx.load_stacks)(&Device::Cpu)?;
            Ok(MoEExperts::from_qtensors(
                gate,
                up,
                down,
                ctx.config.num_experts,
                ctx.config.num_experts_per_tok,
                ctx.act,
            ))
        };

        // MTP drafter head: compress all 512 experts to Q2_0 and keep resident on GPU.
        if ctx.site.is_mtp {
            let experts = load_cpu()?;
            host_weights::advise_expert_stacks(&experts)?;
            let resident = resident::build(
                &experts,
                ctx.layer_device,
                ctx.config.num_experts,
                ctx.config.num_experts_per_tok,
                ctx.act,
            )?;
            drop(experts);
            return match resident {
                Some(pool) => Ok(Some(pool)),
                None => {
                    let experts = load_cpu()?;
                    host_weights::advise_expert_stacks(&experts)?;
                    Ok(Some(Arc::new(CpuExperts::new(
                        experts,
                        ctx.act,
                        ctx.layer_device.clone(),
                        ctx.site.layer,
                        None,
                        Vec::new(),
                    ))))
                }
            };
        }

        let cpu_experts = load_cpu()?;
        let huge_bytes = host_weights::advise_expert_stacks(&cpu_experts)?;
        let num_experts = ctx.config.num_experts;

        let (slot_bytes, is_quantized) = {
            let qt_opt = cpu_experts.expert_qtensors();
            match qt_opt.as_ref().and_then(slot_bytes_from_stack) {
                Some(sb) => (sb, true),
                None => {
                    let sb = 3u64
                        * ctx.config.hidden_size as u64
                        * ctx.config.moe_intermediate_size as u64
                        * 2;
                    (sb, false)
                }
            }
        };

        let mut inner = self.inner.lock().unwrap();
        if inner.bytes_per_layer.is_none() {
            let estimated_layers = 48u64;
            if let Some(free) = crate::transport::device_mem::free_bytes(&ctx.layer_device) {
                info!(
                    "expert cache: layer 0 budget decision, {:.0} MiB device free now, {:.0} MiB requested",
                    free as f64 / (1u64 << 20) as f64,
                    (self.cache_gb * 1024.0 * 1024.0 * 1024.0) / (1u64 << 20) as f64
                );
            }
            let per_layer = inner.remaining_bytes / estimated_layers;
            inner.bytes_per_layer = Some(per_layer);
            if let Some(plan) = &self.planned_layer_slots {
                let total: usize = plan.iter().sum();
                let min_s = plan.iter().copied().min().unwrap_or(0);
                let max_s = plan.iter().copied().max().unwrap_or(0);
                info!(
                    "expert cache: {:.2} GiB total, {} planned slots across {} layers \
                     (global profile-weighted: min={}, max={}, avg={:.1}/layer)",
                    self.cache_gb,
                    total,
                    plan.len(),
                    min_s,
                    max_s,
                    total as f64 / plan.len().max(1) as f64,
                );
            } else {
                info!(
                    "expert cache: {:.1} GB total, ~{} slots/layer (estimated {} layers, {} bytes/slot for layer 0; \
                     every layer's slots are priced from its own three projections, so the count varies by layer)",
                    self.cache_gb,
                    per_layer / slot_bytes.max(1),
                    estimated_layers,
                    slot_bytes,
                );
            }
        }

        let num_slots = if let Some(planned) = self
            .planned_layer_slots
            .as_ref()
            .and_then(|p| p.get(ctx.site.layer).copied())
        {
            let max_by_rem = (inner.remaining_bytes / slot_bytes.max(1)) as usize;
            planned.min(num_experts).min(max_by_rem)
        } else {
            let per_layer_budget = inner.bytes_per_layer.unwrap();
            ((per_layer_budget / slot_bytes.max(1)) as usize).min(num_experts)
        };

        if num_slots == 0 {
            debug!(
                "expert cache: layer {} gets 0 slots ({} bytes/slot, remaining {} B); skipping",
                ctx.site.layer, slot_bytes, inner.remaining_bytes
            );
            drop(inner);
            let (pinned, prefill) = attach_prefill(
                &self.prefill,
                &ctx,
                &cpu_experts,
                &self.copy_streams,
                self.slab(&ctx.layer_device),
                Some(Arc::clone(&self.layers)),
                Arc::clone(&self.borrow_gate),
            )?;
            return Ok(Some(Arc::new(CpuExperts::new(
                cpu_experts,
                ctx.act,
                ctx.layer_device.clone(),
                ctx.site.layer,
                prefill,
                pinned,
            ))));
        }

        let layer_idx = ctx.site.layer;
        debug!(
            "expert cache: layer {} → {} GPU slots / {} experts ({}, {} B/slot)",
            layer_idx,
            num_slots,
            num_experts,
            if is_quantized { "quantized" } else { "dense" },
            slot_bytes,
        );

        let charged = slot_bytes * num_slots as u64;
        inner.remaining_bytes = inner.remaining_bytes.saturating_sub(charged);
        let hidden = ctx.config.hidden_size;
        let slot_device = ctx.layer_device.clone();
        drop(inner);

        let slab = self.slab(&slot_device);
        let (pinned, pin_failed) = host_weights::pin_expert_stacks(&cpu_experts, &slot_device);
        let pinned_bytes: usize = pinned.iter().map(PinnedStack::len).sum();
        debug!(
            "expert cache: layer {layer_idx} stacks: {} MiB on huge pages, {} MiB pinned",
            huge_bytes >> 20,
            pinned_bytes >> 20,
        );
        if pin_failed > 0 {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| {
                warn!(
                    "expert cache: some expert stacks could not be pinned; their slot fills \
                     copy from pageable memory (slower). Run with -v for details"
                )
            });
        }

        let prefill = match &self.prefill {
            Some(streams) => streams.attach(
                &ctx,
                &cpu_experts,
                pin_failed == 0,
                &self.copy_streams,
                slab.clone(),
                Some(Arc::clone(&self.layers)),
                Arc::clone(&self.borrow_gate),
            )?,
            None => None,
        };

        let router = match ctx.router_weight {
            Some(w) => match w.to_device(&Device::Cpu).and_then(|t| t.to_dtype(DType::F32)) {
                Ok(w) => Some(w),
                Err(e) => {
                    debug!("expert cache: layer {layer_idx} router transfer failed: {e}");
                    None
                }
            },
            None => None,
        };
        let lookahead_chan = if slot_device.is_cuda() && router.is_some() {
            match ActivationDoorbell::for_lookahead(&slot_device, 5, hidden) {
                Ok(Some(c)) => Some(c),
                Ok(None) => {
                    debug!("expert cache: no mapped memory for the lookahead doorbell");
                    None
                }
                Err(e) => {
                    debug!("expert cache: lookahead doorbell failed: {e}");
                    None
                }
            }
        } else {
            None
        };

        let mut copy_stream = self.copy_streams.get(&slot_device);
        let slots: Vec<Slot> = (0..num_slots).map(|_| Slot::empty()).collect();
        if let (Some(cs), Some(stacks)) = (&copy_stream, cpu_experts.expert_qtensors()) {
            for (i, buf) in
                alloc_bank_in(cs, slab.as_deref(), &stacks, 0, num_slots, &slot_device)?
                    .into_iter()
                    .enumerate()
            {
                *slots[i].storage.lock() = Some(buf);
            }
            cs.after_device_work()?;
        }
        if slots.iter().all(|s| s.storage.lock().is_none()) {
            copy_stream = None;
        }

        let staging_done = match (&copy_stream, self.pcie_frac > 0.0) {
            (Some(cs), true) => Some(Arc::new(CopyDone::new(cs)?)),
            _ => None,
        };
        let preload = match &copy_stream {
            Some(cs) => Some(PassCell::new(Arc::new(CopyDone::new(cs)?))),
            None => None,
        };

        let cached = Arc::new(CachedLayer {
            weights: LayerWeights {
                _pinned: pinned,
                cpu: cpu_experts,
                slot_device,
                layer: layer_idx,
                hidden,
                num_experts,
                top_k: ctx.config.num_experts_per_tok,
                act: ctx.act,
                router,
            },
            cache: LayerCache {
                state: Mutex::new(LayerState {
                    doorbell: None,
                    slots,
                    hit_counts: vec![0u64; num_experts],
                    tick: 0,
                    usable: num_slots,
                }),
                layers: Arc::clone(&self.layers),
                borrow_gate: Arc::clone(&self.borrow_gate),
                filling: AtomicBool::new(false),
            },
            transport: LayerTransport {
                copy_stream,
                staging: Arc::clone(&self.staging),
                staging_done,
                preload,
                lookahead_chan,
                pcie_frac: self.pcie_frac,
                lookahead_swaps: self.lookahead_swaps,
                lookahead: self.lookahead,
            },
        });
        self.layers.insert(layer_idx, &cached);
        Ok(Some(Arc::new(CachedExperts {
            layer: cached,
            prefill,
        })))
    }
}
