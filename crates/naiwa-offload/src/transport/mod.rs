//! Layer 1 (`transport`): deep, minimal hardware async I/O facade.
//!
//! All submodules are private; callers interact exclusively through 4 concepts:
//! - [`DmaEngine`] (+ [`DmaLane`], [`DmaTask`], [`DeviceSpan`]): 6-method async DMA & handoff engine.
//! - [`Fence`]: unified GPU↔GPU and GPU→Host stream synchronization barrier.
//! - [`HostBuf`]: page-locked / device-mapped host buffer with volatile polling.
//! - Doorbells ([`TopkDoorbell`], [`ActivationDoorbell`], [`ResultDoorbell`]): zero-sync GPU↔CPU rings.

#[cfg(feature = "cuda")]
mod cuda_ops;
mod dma_engine;
#[cfg(feature = "cuda")]
mod doorbell;
mod fence;
#[cfg(feature = "cuda")]
mod host_buf;

pub(crate) use dma_engine::{DeviceSpan, DmaEngine, DmaLane, DmaTask};
#[cfg(feature = "cuda")]
pub(crate) use doorbell::{ActivationDoorbell, ResultDoorbell, TopkDoorbell};
pub(crate) use fence::Fence;
#[cfg(feature = "cuda")]
pub(crate) use host_buf::HostBuf;

/// Backwards-compatible re-export of [`crate::task::spin_pool`].
pub use crate::task::spin_pool;
