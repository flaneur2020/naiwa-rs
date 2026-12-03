//! Layer 1 (`transport`): hardware asynchronous primitives (CUDA copy streams, pinned & mapped
//! host buffers, mapped doorbells, advisory activation channels, single-thread CPU FIFO executor,
//! and spin-wait parallel pool).
//!
//! Strictly depends only on cross-cutting `config` / `stats`; contains no MoE cache, KV, or
//! pipeline logic.

pub(crate) mod activation_channel;
pub(crate) mod copy_stream;
pub(crate) mod doorbell;
pub(crate) mod executor;
#[cfg(feature = "cuda")]
pub(crate) mod pinned;
pub mod spin_pool;

pub(crate) use activation_channel::LookaheadChannel;
pub(crate) use copy_stream::{CopyDone, CopyStream, CopyStreams};
#[cfg(feature = "cuda")]
pub use copy_stream::free_bytes;
pub(crate) use doorbell::{PassCell, TopkDoorbell};
#[cfg(feature = "cuda")]
pub(crate) use pinned::{cu_check, MappedHostBuf, PinnedHostBuf};
