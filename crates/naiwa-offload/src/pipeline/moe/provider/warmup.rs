//! Post-load warmup for [`GpuCacheMoeProvider`]: CUDA pool trim, `--expert-profile` slot seeding,
//! doorbell & CPU-result channel allocation, prefill planning, and unified staging pool warmup.

use tracing::{info, warn};

use crate::memory::MAX_DECODE_ROWS;

use super::GpuCacheMoeProvider;

impl GpuCacheMoeProvider {
    /// Materialize fixed-address post-load resources before the first decode: trim load-time CUDA
    /// memory pools, seed slots from `--expert-profile`, allocate mapped doorbells & result ring,
    /// plan `--prefill-stream`, and materialize the unified `--pcie-frac` staging pool.
    /// Returns `(captures, rings)`.
    pub fn warmup(&self) -> candle_core::Result<(usize, usize)> {
        let layers = self.layers.all();
        #[cfg(feature = "cuda")]
        if let Some(first) = layers.first() {
            let before = crate::transport::device_mem::free_bytes(first.slot_device()).unwrap_or(0);
            info!(
                "expert cache: warmup sees {:.0} MiB free before the pool trim",
                before as f64 / (1u64 << 20) as f64
            );
            crate::transport::device_mem::trim_device_pool(first.slot_device())?;
            let after = crate::transport::device_mem::free_bytes(first.slot_device()).unwrap_or(0);
            info!(
                "warmup: device pool trimmed, {:.0} -> {:.0} MiB free (+{:.0})",
                (before as f64) / (1u64 << 20) as f64,
                (after as f64) / (1u64 << 20) as f64,
                ((after.saturating_sub(before)) as f64) / (1u64 << 20) as f64,
            );
        }
        #[cfg(feature = "cuda")]
        if let Some(profile) = &self.profile {
            let t0 = std::time::Instant::now();
            let share: f64 = crate::config::runtime().profile_fill;
            let mut filled = 0usize;
            for layer in &layers {
                let budget =
                    ((layer.state().lock().unwrap().usable as f64) * share).round() as usize;
                for &expert in profile.layer(layer.layer()).iter().take(budget) {
                    match layer.admit(expert, true) {
                        Ok(Some(_)) => filled += 1,
                        Ok(None) => {}
                        Err(e) => {
                            warn!("expert profile: layer {} expert {expert}: {e}", layer.layer())
                        }
                    }
                }
            }
            if let Some(first) = layers.first() {
                first
                    .slot_device()
                    .as_cuda_device()?
                    .cuda_stream()
                    .synchronize()
                    .map_err(candle_core::Error::wrap)?;
            }
            let (mut slots, mut usable) = (0usize, 0usize);
            for l in &layers {
                let st = l.state().lock().unwrap();
                slots += st.slots.iter().filter(|s| s.expert.is_some()).count();
                usable += st.usable;
            }
            info!(
                "expert profile: {} -> seeded {filled} of {usable} slots in {:.2} s; {slots} resident \
                 ({} were warm already, NAIWA_PROFILE_FILL={share})",
                profile.source,
                t0.elapsed().as_secs_f64(),
                slots.saturating_sub(filled)
            );
        }
        #[cfg(feature = "cuda")]
        if let Some(first) = layers.first() {
            for layer in &layers {
                layer.warmup_doorbell()?;
            }
            crate::transport::executor::warmup_result_channel(
                first.slot_device(),
                MAX_DECODE_ROWS * first.hidden(),
            )?;
        }
        if let Some(prefill) = &self.prefill {
            prefill.plan();
        }
        #[cfg(feature = "cuda")]
        if let Some(first) = layers.first() {
            if let Some(free) = crate::transport::device_mem::free_bytes(first.slot_device()) {
                info!(
                    "expert cache: {:.0} MiB free with the rings and mapped buffers built",
                    free as f64 / (1u64 << 20) as f64
                );
            }
        }
        let captures = 0usize;
        let mut rings = 0usize;
        if self.pcie_frac > 0.0 {
            if let Some(first) = layers.first() {
                let mut max_proj = [0usize; 3];
                for layer in &layers {
                    if let Some((g, u, d)) = layer.cpu().expert_qtensors() {
                        let stacks = [g, u, d];
                        for (i, s) in stacks.iter().enumerate() {
                            if let Ok(r) = crate::memory::expert_range(s, 0) {
                                max_proj[i] = max_proj[i].max(r.len());
                            }
                        }
                    }
                }
                self.staging.warmup_pool(max_proj, first.slot_device())?;
            }
            for layer in &layers {
                layer.warmup_staging_ring()?;
            }
            rings = self.staging.creations();
        }
        Ok((captures, rings))
    }
}
