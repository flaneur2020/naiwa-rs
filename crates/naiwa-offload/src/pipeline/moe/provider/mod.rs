//! The `RoutedExpertsProvider` that builds one cached layer per MoE block.
//!
//! Component layout:
//! - [`GpuCacheMoeProvider`] (`mod.rs`): provider state, lending slab setup, and post-KV prefill replanning.
//! - [`warmup`]: post-load pool trim, `--expert-profile` seeding, doorbell & unified staging pool warmup.
//! - [`build`]: `RoutedExpertsProvider::build` implementation (MTP Q2_0 drafter, budget charging, layer wiring).

mod build;
mod warmup;

use std::sync::{Arc, Mutex};

use tracing::{info, warn};

use crate::memory::host_weights::{pin_expert_stacks, PinnedStack};
use crate::memory::profile::Profile;
use crate::memory::slab::{BorrowGate, Slab};
use crate::memory::{Layers, StagingRings};
use crate::stats;
use crate::transport::CopyStreams;
use naiwa_quant::{ExpertLoadRequest, MoEExperts};

use super::prefill::{PrefillStream, PrefillStreams};

/// With `--prefill-stream`, pin `experts`' stacks and attach the layer to its device's prefill
/// stream. The pinned registrations must live as long as the layer.
#[allow(clippy::too_many_arguments)]
pub(super) fn attach_prefill(
    prefill: &Option<PrefillStreams>,
    ctx: &ExpertLoadRequest<'_>,
    experts: &MoEExperts,
    copy_streams: &CopyStreams,
    slab: Option<Arc<Slab>>,
    cache: Option<Arc<Layers>>,
    borrow_gate: Arc<BorrowGate>,
) -> candle_core::Result<(Vec<PinnedStack>, Option<Arc<PrefillStream>>)> {
    let Some(streams) = prefill else {
        return Ok((Vec::new(), None));
    };
    let (pinned, failed) = pin_expert_stacks(experts, ctx.layer_device);
    let stream = streams.attach(
        ctx,
        experts,
        failed == 0,
        copy_streams,
        slab,
        cache,
        borrow_gate,
    )?;
    Ok((pinned, stream))
}

pub(super) struct ProviderInner {
    /// Total budget remaining in bytes.
    pub(super) remaining_bytes: u64,
    /// Per-layer slot quota (bytes), determined on first `build()` call.
    pub(super) bytes_per_layer: Option<u64>,
}

/// GPU expert cache provider.
///
/// Installed once before the model loads; `build()` is called once per MoE block during weight
/// loading. Decoder layers fill their quota from the total budget; the MTP head uses a Q2_0
/// resident drafter pool.
pub struct GpuCacheMoeProvider {
    pub(super) cache_gb: f64,
    pub(super) inner: Mutex<ProviderInner>,
    pub(super) layers: Arc<Layers>,
    pub(super) staging: Arc<StagingRings>,
    pub(super) copy_streams: CopyStreams,
    /// `--prefill-stream`: run long prefill chunks' experts on the GPU.
    pub(super) prefill: Option<PrefillStreams>,
    /// `--pcie-frac`: share of decode misses to DMA into staging slots and run on the GPU.
    pub(super) pcie_frac: f32,
    /// `--lookahead-swaps`: how many predicted experts may displace residents per row and pass.
    pub(super) lookahead_swaps: usize,
    /// `--no-lookahead`: the provider's prediction is off (tests only).
    pub(super) lookahead: bool,
    /// `--expert-profile`: the experts to put in the cache before the first token (strata's ranking).
    pub(super) profile: Option<Arc<Profile>>,
    /// Optional per-layer slot counts precomputed from the global `--expert-profile` ranking.
    pub(super) planned_layer_slots: Option<Vec<usize>>,
    /// `NAIWA_CACHE_SLAB=1`: lending VRAM slab carved by layer banks and borrowed by prefill.
    slab: std::sync::OnceLock<Option<Arc<Slab>>>,
    /// Per-provider gate coordinating cache slot fills against prefill-stream slab borrows.
    pub(super) borrow_gate: Arc<BorrowGate>,
}

impl GpuCacheMoeProvider {
    /// Lending window slab carved out of the cache budget for the prefill stream's double buffer.
    pub(super) fn slab(&self, device: &candle_core::Device) -> Option<Arc<Slab>> {
        self.slab
            .get_or_init(|| {
                if !Slab::enabled() {
                    return None;
                }
                let ceiling = crate::config::runtime().slab_mib;
                let min = crate::config::runtime().slab_min_mib;
                let mut mib = ceiling;
                loop {
                    match Slab::new(device, mib << 20) {
                        Ok(slab) => {
                            let slab = Arc::new(slab);
                            info!(
                                "expert cache: a {:.2} GiB lending window, carved out of the {:.1} GB budget \
                                 (two layer buffers where it fits; the banks fill it first){}",
                                slab.bytes() as f64 / (1u64 << 30) as f64,
                                self.cache_gb,
                                if mib < ceiling {
                                    format!(" - {mib} of {ceiling} MiB, the rest did not fit")
                                } else {
                                    String::new()
                                }
                            );
                            return Some(slab);
                        }
                        Err(e) if mib > min => {
                            warn!(
                                "expert cache: a {mib} MiB lending window did not fit ({e}); trying {} MiB",
                                mib / 2
                            );
                            mib /= 2;
                        }
                        Err(e) => {
                            warn!(
                                "expert cache: no lending window ({e}); banks allocate individually, and the \
                                 prompt path keeps its own buffers"
                            );
                            return None;
                        }
                    }
                }
            })
            .clone()
    }

    pub fn new(
        cache_gb: f64,
        prefill: Option<PrefillStreams>,
        pcie_frac: f32,
        lookahead_swaps: usize,
        lookahead: bool,
        profile: Option<Arc<Profile>>,
    ) -> Self {
        stats::record_cache_installed();
        let total_bytes = (cache_gb * 1024.0 * 1024.0 * 1024.0) as u64;
        Self {
            cache_gb,
            inner: Mutex::new(ProviderInner {
                remaining_bytes: total_bytes,
                bytes_per_layer: None,
            }),
            layers: Arc::default(),
            staging: Arc::default(),
            copy_streams: CopyStreams::default(),
            prefill,
            pcie_frac,
            lookahead_swaps,
            lookahead,
            profile,
            planned_layer_slots: None,
            slab: std::sync::OnceLock::new(),
            borrow_gate: Arc::new(BorrowGate::default()),
        }
    }

    /// Supply precomputed per-layer slot counts (e.g. from global profile frequency ranking).
    pub fn with_layer_slots(mut self, slots: Vec<usize>) -> Self {
        self.planned_layer_slots = Some(slots);
        self
    }

    /// Re-plan `--prefill-stream` after `HybridCache` is allocated so chunk sizing uses actual
    /// post-KV free VRAM instead of subtracting `kv_reserve()` twice.
    pub fn replan_prefill_after_kv(&self) {
        if let Some(prefill) = &self.prefill {
            prefill.plan_after_kv();
        }
    }
}
