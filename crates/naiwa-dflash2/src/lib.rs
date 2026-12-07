//! Standalone DFlash2 block-diffusion speculative drafter crate.
//!
//! Implements `DFlash2DraftModel` (e.g. `RadixArk/Qwen4-35B-A3B-Dflash2`):
//! - Zero-copy mmap safetensors loader with BF16 / Q8_0 / Q4_K GPU linear quantization.
//! - Sliding-window ring KV cache (`5,120 B/tok` at BF16 for Qwen4-35B-A3B-Dflash2).
//! - Grouped dynamic 2-tap depthwise convolutions (`DFlashGroupedConv`).
//! - Host-resident bilinear `CandidateSelector` keeping the 254 MiB codebooks off VRAM.

pub mod cache;
pub mod config;
pub mod model;
pub mod safetensors;
pub mod selector;

pub use cache::{DFlash2KvCache, DFlash2PrefixSnapshot};
pub use config::DFlash2Config;
pub use model::DFlash2DraftModel;
pub use safetensors::DFlash2Quant;
pub use selector::HostCandidateSelector;

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device, Tensor};

    #[test]
    fn config_parses_radixark_qwen4_dflash2_schema() {
        let json = r#"{
            "hidden_size": 2048,
            "vocab_size": 248320,
            "num_hidden_layers": 5,
            "intermediate_size": 6144,
            "rms_norm_eps": 1e-6,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "is_causal": true,
            "sliding_window": 2048,
            "rope_theta": 10000000,
            "partial_rotary_factor": 1.0,
            "block_size": 8,
            "dflash_config": {
                "block_size": 8,
                "target_layer_ids": [19, 23, 27, 31, 35],
                "mask_token_id": 248077,
                "conv_kernel_size": 2,
                "conv_group_size": 16,
                "selector_rank": 256,
                "selector_top_k": 16,
                "output_multiplier": 1.0
            }
        }"#;
        let cfg = DFlash2Config::from_json_str(json).unwrap();
        assert_eq!(cfg.num_hidden_layers, 5);
        assert_eq!(cfg.block_size, 8);
        assert_eq!(cfg.mask_token_id, 248_077);
        assert_eq!(cfg.target_layer_ids, vec![19, 23, 27, 31, 35]);
        assert_eq!(cfg.capture_layer_ids(40), vec![20, 24, 28, 32, 36]);
        assert_eq!(cfg.num_conv_groups(), 128);
        assert_eq!(cfg.selector_rank, 256);
        assert_eq!(cfg.selector_top_k, 16);
    }

    #[test]
    fn greedy_selector_matches_full_lattice_argmax_walk() {
        let vocab = 32usize;
        let rank = 16usize;
        let k = 4usize;
        let slots = 7usize;
        let pred: Vec<f32> = (0..vocab * rank)
            .map(|i| ((i as f32) * 0.13).sin() * 0.5)
            .collect();
        let succ: Vec<f32> = (0..vocab * rank)
            .map(|i| ((i as f32) * 0.19).cos() * 0.5)
            .collect();
        let h_proj = Tensor::zeros((rank, 8), DType::BF16, &Device::Cpu).unwrap();
        let sel = HostCandidateSelector::from_in_memory(&pred, &succ, h_proj, vocab, rank, k);

        let proj_h: Vec<f32> = (0..slots * rank)
            .map(|i| ((i as f32) * 0.07).sin())
            .collect();
        let cand_ids: Vec<u32> = (0..slots * k)
            .map(|i| ((i * 7 + 3) % vocab) as u32)
            .collect();
        let unaries: Vec<f32> = (0..slots * k)
            .map(|i| ((i as f32) * 0.29).cos() * 2.0)
            .collect();
        let anchor = 5u32;

        let fast = sel.select_greedy(&cand_ids, &unaries, &proj_h, slots, k, anchor);
        let lattice = sel.build_lattice(&cand_ids, &unaries, &proj_h, slots, k, anchor);

        // Reference walk through the full [slots, k, k] lattice (matching SGLang _follow_maps).
        let argmax = |slice: &[f32]| -> usize {
            let mut best = f32::NEG_INFINITY;
            let mut idx = 0usize;
            for (i, &v) in slice.iter().enumerate() {
                if v > best {
                    best = v;
                    idx = i;
                }
            }
            idx
        };
        let mut p = argmax(&lattice[0..k]);
        let mut expected = vec![cand_ids[p]];
        for e in 1..slots {
            let row = &lattice[(e * k + p) * k..(e * k + p + 1) * k];
            p = argmax(row);
            expected.push(cand_ids[e * k + p]);
        }
        assert_eq!(fast, expected);
    }

    #[test]
    fn kv_cache_ring_handles_wraparound_and_rollback() {
        let json = r#"{
            "hidden_size": 32, "vocab_size": 64, "num_hidden_layers": 1,
            "intermediate_size": 64, "num_attention_heads": 2, "num_key_value_heads": 1,
            "head_dim": 16, "sliding_window": 8, "block_size": 4,
            "dflash_config": { "block_size": 4, "target_layer_ids": [0] }
        }"#;
        let cfg = DFlash2Config::from_json_str(json).unwrap();
        let mut cache = DFlash2KvCache::new(&cfg, DType::F32, &Device::Cpu).unwrap();
        let cap = cache.capacity();
        assert!(cap >= 12);

        // Fill past wrap-around (20 tokens), where each token's K/V holds its logical position.
        for pos in 0..20usize {
            let v = Tensor::full(pos as f32, (1, 1, 1, 16), &Device::Cpu).unwrap();
            cache.write_ctx(0, &v, &v, pos).unwrap();
            cache.advance_seq_len(pos + 1);
        }
        let (k, _) = cache.window_kv(0, 20, 8).unwrap().unwrap();
        let got: Vec<f32> = (0..8)
            .map(|t| k.narrow(2, t, 1).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap()[0])
            .collect();
        assert_eq!(got, vec![12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0]);

        // Rollback 3 tokens -> window shifts cleanly to 9..17.
        cache.truncate(17);
        let (k2, _) = cache.window_kv(0, 17, 8).unwrap().unwrap();
        let got2: Vec<f32> = (0..8)
            .map(|t| k2.narrow(2, t, 1).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap()[0])
            .collect();
        assert_eq!(got2, vec![9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0]);
    }
}
