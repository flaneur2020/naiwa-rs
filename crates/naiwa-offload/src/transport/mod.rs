//! Layer 1 (`transport`): hardware asynchronous I/O primitives (CUDA stream/DMA ops, copy
//! streams, device VRAM pool queries, pinned & device-mapped host buffers, and mapped doorbells).
//!
//! Strictly depends only on cross-cutting `config` / `stats`; contains no tensor-format, CPU
//! scheduling, MoE cache, KV, or pipeline logic.

pub(crate) mod copy_stream;
#[cfg(feature = "cuda")]
pub(crate) mod cuda_ops;
pub(crate) mod device_mem;
#[cfg(feature = "cuda")]
pub(crate) mod doorbell;
#[cfg(feature = "cuda")]
pub(crate) mod mapped;
#[cfg(feature = "cuda")]
pub(crate) mod pinned;

pub(crate) use copy_stream::{CopyDone, CopyStream, CopyStreams, DeviceSpan, PassCell};
#[cfg(feature = "cuda")]
pub use device_mem::free_bytes;
#[cfg(feature = "cuda")]
pub(crate) use doorbell::{ActivationDoorbell, TopkDoorbell};
#[cfg(feature = "cuda")]
pub(crate) use pinned::PinnedHostBuf;

/// Backwards-compatible re-export of [`crate::task::spin_pool`].
pub use crate::task::spin_pool;
