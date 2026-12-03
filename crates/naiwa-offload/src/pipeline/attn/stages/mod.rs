//! Attention KV-offload pipeline stages: prepare, stage-miss, and post-step.
//!
//! Mirrors [`crate::pipeline::moe::stages`]: each stage is a standalone unit-struct with focused
//! entrypoints, orchestrated by [`super::cache::KvOffloadCache`].

mod post_step;
mod prepare;
mod stage_miss;

pub(crate) use post_step::PostStep;
pub(crate) use prepare::PrepareWrite;
pub use prepare::PreparedKvStep;
pub(crate) use stage_miss::StageMiss;
pub use stage_miss::StagedMissBatch;
