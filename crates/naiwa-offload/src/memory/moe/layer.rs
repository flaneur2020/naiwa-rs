//! Core `CachedLayer` state, split by lifecycle into three inline views:
//! - [`LayerWeights`] — immutable host weights, router, and geometry fixed at model load.
//! - [`LayerCache`] — mutable slot directory, hit counters, and VRAM borrow coordination.
//! - [`LayerTransport`] — async DMA/doorbell endpoints (`copy_stream`, `staging`, `preload`, `lookahead_chan`).
//!
//! Companion modules:
//! - [`super::layer_registry`] — model-wide `Layers` registry and loan empty/refill.
//! - [`super::cache_policy`] — pure selection/ranking/victim functions (`#[inline]`).
//! - [`super::fill`] — `admit`, `replace`, `prefetch_predicted`, `spawn_fill`.
//! - [`super::promotion`] — `promote_staged` (token-thread D2D staging-to-cache promotion).

use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

use candle_core::{Device, Tensor};
use naiwa_quant::{Activation, MoEExperts};

use crate::stats;
use crate::transport::{ActivationDoorbell, DmaEngine, DmaHandle, DmaLane, TopkDoorbell};

use crate::memory::host_weights::PinnedStack;
use crate::memory::slab::BorrowGate;
use super::layer_registry::Layers;
use super::{Slot, StagingRings};

/// The largest row count the *decode split* may be asked to take, i.e. what every warmup-sized
/// mapped buffer and the CPU-result ring must cover. Ceiling for `NAIWA_PREFILL_THRESHOLD`.
pub(crate) const MAX_DECODE_ROWS: usize = 256;

/// Mutable per-layer decode state: doorbell, slots, and LRU/hit counters.
pub(crate) struct LayerState {
    pub(crate) doorbell: Option<Arc<TopkDoorbell>>,
    pub(crate) slots: Vec<Slot>,
    pub(crate) hit_counts: Vec<u64>,
    /// Decode steps seen by this layer.
    pub(crate) tick: u64,
    /// Slots `[0, usable)` are in service; the rest are lent to the prefill stream.
    pub(crate) usable: usize,
}

/// Immutable host weights, router, and tensor geometry fixed at model load.
pub(crate) struct LayerWeights {
    /// Page-locked registrations of `cpu`'s stacks; keeps each stack alive while registered.
    pub(crate) _pinned: Vec<PinnedStack>,
    pub(crate) cpu: MoEExperts,
    pub(crate) slot_device: Device,
    pub(crate) layer: usize,
    pub(crate) hidden: usize,
    pub(crate) num_experts: usize,
    pub(crate) top_k: usize,
    pub(crate) act: Activation,
    /// `[num_experts, hidden]` F32 on the CPU; `None` disables lookahead for this layer.
    pub(crate) router: Option<Tensor>,
}

/// Mutable cache directory and VRAM loan coordination for one layer.
pub(crate) struct LayerCache {
    pub(crate) state: Mutex<LayerState>,
    pub(crate) layers: Arc<Layers>,
    pub(crate) borrow_gate: Arc<BorrowGate>,
    /// A background fill of this layer is running; at most one at a time.
    pub(crate) filling: AtomicBool,
}

/// Async DMA and doorbell transport endpoints for one layer.
pub(crate) struct LayerTransport {
    /// Uploads fills alongside compute; `None` off CUDA.
    pub(crate) dma: Option<Arc<DmaEngine>>,
    pub(crate) staging: Arc<StagingRings>,
    /// True when `--pcie-frac > 0` and a DMA engine is active for this layer.
    pub(crate) staging_enabled: bool,
    /// Gate+up staging DMA completion handle so `staged moe_gu` overlaps with `down` H2D!
    pub(crate) staging_gu_done: parking_lot::Mutex<Option<DmaHandle>>,
    /// Latest staging DMA completion handle on the DMA engine.
    pub(crate) staging_done: parking_lot::Mutex<Option<DmaHandle>>,
    /// Pre-armed doorbell state when `doorbell_d2h_kernel` was captured inside `pre_moe` graph.
    pub(crate) prepublished_route: parking_lot::Mutex<Option<(Arc<crate::transport::TopkDoorbell>, crate::transport::TopkPublish, usize)>>,
    /// Latest preload completion handle between the lookahead thread and the token thread.
    pub(crate) preload: parking_lot::Mutex<Option<DmaHandle>>,
    /// Advisory GPU -> host activation doorbell for lookahead prediction.
    pub(crate) lookahead_chan: Option<Arc<ActivationDoorbell>>,
    pub(crate) pcie_frac: f32,
    pub(crate) lookahead_swaps: usize,
    pub(crate) lookahead: bool,
}

pub(crate) struct CachedLayer {
    pub(crate) weights: LayerWeights,
    pub(crate) cache: LayerCache,
    pub(crate) transport: LayerTransport,
}

impl CachedLayer {
    #[inline]
    pub(crate) fn state(&self) -> &Mutex<LayerState> {
        &self.cache.state
    }

    #[inline]
    pub(crate) fn cpu(&self) -> &MoEExperts {
        &self.weights.cpu
    }

    #[inline]
    pub(crate) fn slot_device(&self) -> &Device {
        &self.weights.slot_device
    }

    #[inline]
    pub(crate) fn hidden(&self) -> usize {
        self.weights.hidden
    }

    #[inline]
    pub(crate) fn num_experts(&self) -> usize {
        self.weights.num_experts
    }

    #[inline]
    pub(crate) fn top_k(&self) -> usize {
        self.weights.top_k
    }

    #[inline]
    pub(crate) fn act(&self) -> Activation {
        self.weights.act
    }

    #[inline]
    pub(crate) fn router(&self) -> Option<&Tensor> {
        self.weights.router.as_ref()
    }

    #[inline]
    pub(crate) fn lookahead(&self) -> bool {
        self.transport.lookahead
    }

    #[inline]
    pub(crate) fn lookahead_chan(&self) -> Option<&Arc<ActivationDoorbell>> {
        self.transport.lookahead_chan.as_ref()
    }

    #[inline]
    pub(crate) fn dma(&self) -> Option<&Arc<DmaEngine>> {
        self.transport.dma.as_ref()
    }

    #[inline]
    pub(crate) fn pcie_frac(&self) -> f32 {
        self.transport.pcie_frac
    }

    #[inline]
    pub(crate) fn set_staging_gu_done(&self, handle: DmaHandle) {
        *self.transport.staging_gu_done.lock() = Some(handle);
    }

    #[inline]
    pub(crate) fn set_staging_done(&self, handle: DmaHandle) {
        *self.transport.staging_done.lock() = Some(handle);
    }

    #[inline]
    pub(crate) fn set_prepublished_route(
        &self,
        pending: (Arc<crate::transport::TopkDoorbell>, crate::transport::TopkPublish, usize),
    ) {
        *self.transport.prepublished_route.lock() = Some(pending);
    }

    #[inline]
    pub(crate) fn take_prepublished_route(
        &self,
    ) -> Option<(Arc<crate::transport::TopkDoorbell>, crate::transport::TopkPublish, usize)> {
        self.transport.prepublished_route.lock().take()
    }

    #[inline]
    pub(crate) fn layers(&self) -> &Arc<Layers> {
        &self.cache.layers
    }

    #[inline]
    pub(crate) fn staging(&self) -> &StagingRings {
        &self.transport.staging
    }

    #[inline]
    pub(crate) fn layer(&self) -> usize {
        self.weights.layer
    }

    /// True only when staging copies are enabled (`--pcie-frac > 0` with an active DMA engine).
    #[inline]
    pub(crate) fn staging_enabled(&self) -> bool {
        self.transport.staging_enabled
    }

    /// Wait on the compute stream for this layer's staged `gate + up` DMA, if any.
    #[inline]
    pub(crate) fn wait_staging_gu(&self) -> candle_core::Result<()> {
        if let Some(done) = self.transport.staging_gu_done.lock().take() {
            stats::record_cache_sync_wait();
            done.wait(DmaLane::Compute)?;
        }
        Ok(())
    }

    /// Wait on the compute stream for this layer's latest staging DMA, if any.
    #[inline]
    pub(crate) fn wait_staging(&self) -> candle_core::Result<()> {
        if let Some(done) = self.transport.staging_done.lock().take() {
            stats::record_cache_sync_wait();
            done.wait(DmaLane::Compute)?;
        }
        Ok(())
    }

    /// Wait on the compute stream for the latest preload checkpoint, if any.
    #[inline]
    pub(crate) fn wait_preload(&self) -> candle_core::Result<()> {
        if let Some(done) = self.transport.preload.lock().take() {
            stats::record_cache_sync_wait();
            done.wait(DmaLane::Compute)?;
        }
        Ok(())
    }

    /// Create this layer's top-k doorbell at warmup, sized for the largest decode window.
    pub(crate) fn warmup_doorbell(&self) -> candle_core::Result<()> {
        let cap = MAX_DECODE_ROWS * self.weights.top_k;
        // Piggyback up to `MAX_DECODE_ROWS` rows of BF16/F16/F32 activations alongside router ids/weights.
        let max_x_words = MAX_DECODE_ROWS * self.weights.hidden;
        if let Some(bell) = TopkDoorbell::new(&self.weights.slot_device, cap, max_x_words)? {
            self.cache.state.lock().unwrap().doorbell = Some(Arc::new(bell));
        }
        Ok(())
    }

    /// Create this layer's staging ring at warmup so all ring addresses stay fixed across decode.
    pub(crate) fn warmup_staging_ring(&self) -> candle_core::Result<()> {
        let Some(dma) = &self.transport.dma else {
            return Ok(());
        };
        let Some((gate, up, down)) = self.weights.cpu.expert_qtensors() else {
            return Ok(());
        };
        self.transport.staging.ring(
            dma,
            &(Arc::clone(&gate), Arc::clone(&up), Arc::clone(&down)),
            &self.weights.slot_device,
        )?;
        Ok(())
    }
}
