//! Layer 1 (`transport`): hardware asynchronous primitives (CUDA stream/DMA ops, copy streams,
//! device VRAM pool queries, pinned & device-mapped host buffers, mapped doorbells, single-thread
//! CPU FIFO executor, and spin-wait parallel pool).
//!
//! Strictly depends only on cross-cutting `config` / `stats`; contains no tensor-format, MoE
//! cache, KV, or pipeline logic.

pub(crate) mod copy_stream;
#[cfg(feature = "cuda")]
pub(crate) mod cuda_ops;
pub(crate) mod device_mem;
#[cfg(feature = "cuda")]
pub(crate) mod doorbell;
pub(crate) mod executor;
#[cfg(feature = "cuda")]
pub(crate) mod mapped;
#[cfg(feature = "cuda")]
pub(crate) mod pinned;
pub mod spin_pool;

pub(crate) use copy_stream::{CopyDone, CopyStream, CopyStreams, DeviceSpan, PassCell};
#[cfg(feature = "cuda")]
pub use device_mem::free_bytes;
#[cfg(feature = "cuda")]
pub(crate) use doorbell::{ActivationDoorbell, TopkDoorbell};
#[cfg(feature = "cuda")]
pub(crate) use pinned::PinnedHostBuf;
