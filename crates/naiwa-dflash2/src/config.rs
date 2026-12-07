//! Configuration schema for HuggingFace `DFlash2DraftModel` checkpoints
//! (e.g. `RadixArk/Qwen4-35B-A3B-Dflash2`).

use std::fs;
use std::path::Path;

use anyhow::{Context, Result};
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct DFlashInnerConfig {
    pub block_size: Option<usize>,
    pub target_layer_ids: Option<Vec<usize>>,
    pub mask_token_id: Option<u32>,
    pub mask_token: Option<String>,
    #[serde(default)]
    pub conv_kernel_size: usize,
    #[serde(default)]
    pub conv_group_size: usize,
    #[serde(default)]
    pub selector_rank: usize,
    #[serde(default)]
    pub selector_top_k: usize,
    #[serde(default = "default_one")]
    pub output_multiplier: f32,
    pub final_logit_softcapping: Option<f32>,
    pub attention_value_scale: Option<f32>,
}

fn default_one() -> f32 {
    1.0
}

fn default_true() -> bool {
    true
}

fn default_rms_eps() -> f64 {
    1e-6
}

fn default_rope_theta() -> f64 {
    10_000_000.0
}

#[derive(Debug, Clone, Deserialize)]
struct RawConfig {
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: Option<usize>,
    head_dim: Option<usize>,
    vocab_size: usize,
    #[serde(default = "default_rms_eps")]
    rms_norm_eps: f64,
    #[serde(default = "default_true")]
    is_causal: bool,
    sliding_window: Option<usize>,
    #[serde(default = "default_rope_theta")]
    rope_theta: f64,
    #[serde(default = "default_one")]
    partial_rotary_factor: f32,
    block_size: Option<usize>,
    dflash_config: Option<DFlashInnerConfig>,
}

/// Resolved DFlash2 draft model configuration.
#[derive(Debug, Clone)]
pub struct DFlash2Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f64,
    pub is_causal: bool,
    pub sliding_window: usize,
    pub rope_theta: f64,
    pub rotary_dim: usize,
    pub block_size: usize,
    pub target_layer_ids: Vec<usize>,
    pub mask_token_id: u32,
    pub conv_kernel_size: usize,
    pub conv_group_size: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub output_multiplier: f32,
    pub final_logit_softcapping: Option<f32>,
    pub attention_value_scale: Option<f32>,
}

impl DFlash2Config {
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let raw_str =
            fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
        Self::from_json_str(&raw_str)
    }

    pub fn from_json_str(s: &str) -> Result<Self> {
        let raw: RawConfig = serde_json::from_str(s).context("parsing DFlash2 config.json")?;
        let head_dim = raw
            .head_dim
            .unwrap_or(raw.hidden_size / raw.num_attention_heads);
        let num_kv_heads = raw.num_key_value_heads.unwrap_or(raw.num_attention_heads);
        let rotary_dim = ((head_dim as f32) * raw.partial_rotary_factor).round() as usize;
        let inner = raw.dflash_config.as_ref();
        let block_size = inner
            .and_then(|c| c.block_size)
            .or(raw.block_size)
            .unwrap_or(8);
        let target_layer_ids = inner
            .and_then(|c| c.target_layer_ids.clone())
            .unwrap_or_else(|| vec![19, 23, 27, 31, 35]);
        let mask_token_id = inner.and_then(|c| c.mask_token_id).unwrap_or(248_077);
        let conv_kernel_size = inner.map_or(0, |c| c.conv_kernel_size);
        let conv_group_size = inner.map_or(0, |c| c.conv_group_size);
        let selector_rank = inner.map_or(0, |c| c.selector_rank);
        let selector_top_k = inner.map_or(16, |c| c.selector_top_k.max(1));
        let output_multiplier = inner.map_or(1.0, |c| c.output_multiplier);
        let final_logit_softcapping = inner.and_then(|c| c.final_logit_softcapping);
        let attention_value_scale = inner.and_then(|c| c.attention_value_scale);

        anyhow::ensure!(block_size >= 2, "DFlash2 block_size must be >= 2, got {block_size}");
        anyhow::ensure!(
            !target_layer_ids.is_empty(),
            "DFlash2 target_layer_ids must be non-empty"
        );
        if conv_kernel_size > 0 {
            anyhow::ensure!(
                conv_group_size > 0 && raw.hidden_size.is_multiple_of(conv_group_size),
                "conv_group_size ({conv_group_size}) must divide hidden_size ({})",
                raw.hidden_size
            );
        }

        Ok(Self {
            hidden_size: raw.hidden_size,
            intermediate_size: raw.intermediate_size,
            num_hidden_layers: raw.num_hidden_layers,
            num_attention_heads: raw.num_attention_heads,
            num_key_value_heads: num_kv_heads,
            head_dim,
            vocab_size: raw.vocab_size,
            rms_norm_eps: raw.rms_norm_eps,
            is_causal: raw.is_causal,
            sliding_window: raw.sliding_window.unwrap_or(2048),
            rope_theta: raw.rope_theta,
            rotary_dim,
            block_size,
            target_layer_ids,
            mask_token_id,
            conv_kernel_size,
            conv_group_size,
            selector_rank,
            selector_top_k,
            output_multiplier,
            final_logit_softcapping,
            attention_value_scale,
        })
    }

    /// Map HF `target_layer_ids` (0-based post-layer output indices) to the layer indices
    /// whose `attn_hc.mix` inputs should be captured in `Qwen4ExpModel` (`target_layer_id + offset`).
    ///
    /// In SGLang's Qwen4-Exp DFlash2 tap hook (`#55681`), `offset = 1`, so `[19, 23, 27, 31, 35]`
    /// captures `attn_in` at layers `[20, 24, 28, 32, 36]`. Override with `NAIWA_DFLASH_TAP_OFFSET`.
    pub fn capture_layer_ids(&self, num_target_layers: usize) -> Vec<usize> {
        let offset = std::env::var("NAIWA_DFLASH_TAP_OFFSET")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(1);
        self.target_layer_ids
            .iter()
            .map(|&id| (id + offset).min(num_target_layers.saturating_sub(1)))
            .collect()
    }

    pub fn num_conv_groups(&self) -> usize {
        if self.conv_group_size == 0 {
            0
        } else {
            self.hidden_size / self.conv_group_size
        }
    }
}
