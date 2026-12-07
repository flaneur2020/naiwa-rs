//! `naiwa-quant`: GGUF archive reading, IQ/Q2_0/MMQ/MMVQ/MoE kernels, single-device `QLinear`,
//! and `RoutedExperts` offloading traits built directly on `candle-core`.

#[cfg(feature = "cuda")]
pub mod gemv;
pub mod gguf;
pub mod linear;
pub mod moe;
pub mod utils;

pub use gguf::{dequant_qtensor_cpu, is_custom_iq_dtype, qtensor_matmul, GgufArchive};
#[cfg(feature = "cuda")]
pub use gguf::{
    clear_moe_q8_cache, indexed_moe_fused_decode, indexed_moe_fused_decode_small,
    indexed_moe_fused_decode_small_with_down_wait, moe_workspace_bytes,
    qtensor_indexed_moe_forward, shared_mlp_fused_decode_small, ACT_GELU_PYTORCH_TANH, ACT_SILU,
};
pub use gguf::{fused_moe_decode, install_task_dispatcher};
pub use linear::QLinear;
pub use moe::{
    Activation, ExpertLoadRequest, ExpertSite, MoEExperts, MoEExpertsConfig, RoutedExperts,
    RoutedExpertsProvider,
};
pub use utils::{fused_glu, GluActivationType};
