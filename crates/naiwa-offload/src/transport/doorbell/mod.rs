//! Zero-sync GPU↔CPU mapped-memory doorbells layered over a shared private `DoorbellInner`.
//!
//! Single protocol in both directions: **payload first, system fence, then volatile counter
//! update**. Concrete content kinds reuse `DoorbellInner` without duplicating ring/FFI plumbing:
//! - [`TopkDoorbell`]:       GPU→CPU depth-1 router `(ids, weights)` read without D2H sync.
//! - [`ActivationDoorbell`]: GPU→CPU depth-8 advisory lookahead ring over a shared side stream.
//! - [`CpuResultDoorbell`]:  CPU→GPU depth-8 expert result ring with `consumed` backpressure.
//! - [`KvMissDoorbell`]:     GPU→CPU depth-1 KV-offload miss-partition header + page IDs.

mod activation;
#[cfg(feature = "cuda")]
mod cpu_result;
#[cfg(feature = "cuda")]
mod inner;
#[cfg(feature = "cuda")]
mod kv_miss;
mod topk;

#[cfg(all(test, feature = "cuda"))]
mod tests;

pub(crate) use activation::ActivationDoorbell;
#[cfg(feature = "cuda")]
pub(crate) use cpu_result::CpuResultDoorbell;
#[cfg(feature = "cuda")]
pub(crate) use kv_miss::KvMissDoorbell;
pub(crate) use topk::{HostAct, TopkDoorbell, TopkPublish};
