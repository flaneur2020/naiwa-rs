//! MoE expert-cache VRAM/host memory subsystem.
//!
//! Composes general Layer 2 primitives ([`crate::memory::slab`], [`crate::memory::host_weights`])
//! into per-layer GPU expert cache directories, cross-layer staging rings, expert profiles, and
//! the Q2_0 resident drafter pool.

mod cache_policy;
pub(crate) mod expert;
mod fill;
pub(crate) mod host_weights;
mod layer;
mod layer_registry;
pub(crate) mod profile;
mod promotion;
pub(crate) mod resident;
mod slot;
mod staging;
#[cfg(test)]
mod tests;

pub(crate) use cache_policy::streamed_misses_ranked;
#[cfg(test)]
pub(in crate::memory::moe) use cache_policy::{
    fill_candidate, lru_victim, streamed_misses, top_k_ids, union_by_votes,
};
pub(crate) use expert::{expert_qtensor_on_device, expert_range};
pub(crate) use layer::{
    CachedLayer, LayerCache, LayerState, LayerTransport, LayerWeights, MAX_DECODE_ROWS,
};
pub(crate) use layer_registry::Layers;
pub use profile::Profile;
#[cfg(test)]
pub(in crate::memory::moe) use slot::slot_bytes_from_qtensor;
pub(crate) use slot::{
    slot_bytes_from_stack, Bank, Projections, Slot, SlotBuf, SlotData, SlotHandle, SlotMemory,
    SlotRead,
};
pub(crate) use staging::{
    alloc_bank_in, staging_key, staging_ring_slots, StagingRings, STAGING_RING_FIRST,
};
