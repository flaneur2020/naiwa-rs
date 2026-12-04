//! Layer 2 (`memory`): cross-domain VRAM & host memory ownership.
//!
//! Organized into **general building blocks** and **domain memory subsystems**:
//! - General primitives:
//!   - [`vram`]: device VRAM availability queries (`free_bytes`) and pool trimming (`trim_device_pool`).
//!   - [`slab`]: bump-carved single VRAM allocation (`Slab`), span offset map (`Layout`), and
//!     prefill-borrow synchronization gate (`BorrowGate`).
//!   - [`host_arena`]: lazy pageable host-RAM slab arena for fixed-size offloaded pages (`HostPageArena`).
//!   - [`page_table`]: pure host CLOCK-eviction + pin-epoch resident page-slot directory (`PageSlotTable`).
//!   - [`host_pin`]: Linux 2 MiB huge-page advice and generic CUDA `cuMemHostRegister` guard (`PinnedHostReg`).
//!   - [`HostBuf`]: re-exported L1 page-locked / device-mapped host buffer (`cuMemHostAlloc`).
//! - Domain memory:
//!   - [`moe`]: per-layer GPU expert cache directories, cross-layer staging rings, expert profiles,
//!     and the Q2_0 resident drafter pool.
//!   - [`attn`]: per-layer GPU resident KV pools, unified KV staging pool, and KV offload geometry/stats.
//!
//! Strictly depends only on Layer 1 (`transport`) and cross-cutting `config` / `stats`.
//!
//! # Lock Ordering & Synchronization Invariants (MoE cache)
//!
//! 1. **Lock hierarchy (strict DAG):**
//!    `BorrowGate::access` → `Layers::lent` → `LayerCache::state` → `Slot::storage` → `RwLock<SlotBuf>`.
//!    - `StagingRing` is independent and must never be acquired while holding `LayerCache::state`.
//!    - Writers (`SlotHandle::write`) must **never** acquire write access while holding `LayerCache::state`
//!      (they clear `slot.buf = None` first, drop `state`, then acquire `write()`).
//!    - Token-thread callers (`promote_staged`) must use `BorrowGate::try_lock_access()` and stand
//!      down if contended, never blocking behind a lookahead fill.
//! 2. **Stream ordering:**
//!    - Preload completion (`DmaHandle::wait(DmaLane::Compute)`) is waited before resident compute.
//!    - Resident experts run before `wait_staging`; staged experts run after `wait_staging`.
//!    - Compute read markers (`dma.mark(DmaLane::Compute)`) are recorded after kernels reading
//!      a slot are enqueued and before any [`SlotRead`] lease is dropped.

pub mod attn;
pub(crate) mod host_arena;
pub(crate) mod host_pin;
pub(crate) mod moe;
pub(crate) mod page_table;
pub(crate) mod slab;
mod vram;

#[cfg_attr(not(feature = "cuda"), allow(unused_imports))]
pub(crate) use host_arena::HostPageArena;
#[cfg_attr(not(feature = "cuda"), allow(unused_imports))]
pub(crate) use page_table::PageSlotTable;
#[cfg(feature = "cuda")]
#[allow(unused_imports)]
pub(crate) use crate::transport::HostBuf;
pub use vram::free_bytes;
pub(crate) use vram::trim_device_pool;

// Public & crate-internal MoE cache facade re-exports.
pub use moe::Profile;
pub(crate) use moe::{
    alloc_bank_in, expert, expert_range, host_weights, profile, resident, slot_bytes_from_stack,
    staging_key, staging_ring_slots, streamed_misses, Bank, CachedLayer, LayerCache, LayerState,
    LayerTransport, LayerWeights, Layers, Projections, Slot, SlotData, SlotHandle, SlotMemory,
    SlotRead, StagingRings, MAX_DECODE_ROWS, STAGING_RING_FIRST,
};
