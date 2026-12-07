//! Host-resident bilinear `CandidateSelector` for DFlash2.
//!
//! Keeps `predecessor_codebook [vocab, rank]` and `successor_codebook [vocab, rank]`
//! (254.3 MiB combined at BF16 for Qwen4-35B-A3B) directly in mmap'd host RAM — saving
//! ~254 MiB of precious VRAM for the target MoE expert cache — while keeping the tiny
//! `hidden_projection [rank, hidden_size]` (1.05 MiB) on GPU.
//!
//! Greedy path selection requires only `slots * top_k = 7 * 16 = 112` dot products of length
//! `rank = 256` (~28K FMAs, < 10 µs on CPU).

use std::sync::Arc;

use anyhow::{bail, Result};
use candle_core::{DType, Device, Tensor};
use half::bf16;

use crate::config::DFlash2Config;
use crate::safetensors::SafetensorsFile;

/// Host-backed codebook storage (either mmap'd safetensors or owned BF16 bytes for unit tests).
enum CodebookBacking {
    Mmap {
        file: Arc<SafetensorsFile>,
        pred_name: String,
        succ_name: String,
    },
    Owned {
        pred_bf16: Vec<u16>,
        succ_bf16: Vec<u16>,
    },
}

pub struct HostCandidateSelector {
    backing: CodebookBacking,
    /// `[state_rank, hidden_size]` BF16 weight on compute device (1.05 MiB).
    hidden_projection: Tensor,
    vocab_size: usize,
    state_rank: usize,
    top_k: usize,
    output_multiplier: f32,
    final_logit_softcapping: Option<f32>,
}

impl HostCandidateSelector {
    pub fn load(
        file: Arc<SafetensorsFile>,
        cfg: &DFlash2Config,
        device: &Device,
    ) -> Result<Self> {
        let pred_name = "candidate_selector.predecessor_codebook".to_string();
        let succ_name = "candidate_selector.successor_codebook".to_string();
        let pred_meta = file.meta(&pred_name)?;
        let succ_meta = file.meta(&succ_name)?;
        if pred_meta.dtype != "BF16" || succ_meta.dtype != "BF16" {
            bail!(
                "DFlash2 selector codebooks expected BF16, got {} / {}",
                pred_meta.dtype,
                succ_meta.dtype
            );
        }
        anyhow::ensure!(
            pred_meta.shape == [cfg.vocab_size, cfg.selector_rank]
                && succ_meta.shape == [cfg.vocab_size, cfg.selector_rank],
            "DFlash2 codebook shape mismatch: pred={:?} succ={:?} expected=[{}, {}]",
            pred_meta.shape,
            succ_meta.shape,
            cfg.vocab_size,
            cfg.selector_rank
        );
        let hidden_projection =
            file.load_tensor("candidate_selector.hidden_projection.weight", DType::BF16, device)?;
        Ok(Self {
            backing: CodebookBacking::Mmap {
                file,
                pred_name,
                succ_name,
            },
            hidden_projection,
            vocab_size: cfg.vocab_size,
            state_rank: cfg.selector_rank,
            top_k: cfg.selector_top_k,
            output_multiplier: cfg.output_multiplier,
            final_logit_softcapping: cfg.final_logit_softcapping,
        })
    }

    /// Construct an in-memory selector for unit tests.
    pub fn from_in_memory(
        pred_f32: &[f32],
        succ_f32: &[f32],
        hidden_projection: Tensor,
        vocab_size: usize,
        state_rank: usize,
        top_k: usize,
    ) -> Self {
        let pred_bf16: Vec<u16> = pred_f32
            .iter()
            .map(|&v| bf16::from_f32(v).to_bits())
            .collect();
        let succ_bf16: Vec<u16> = succ_f32
            .iter()
            .map(|&v| bf16::from_f32(v).to_bits())
            .collect();
        Self {
            backing: CodebookBacking::Owned {
                pred_bf16,
                succ_bf16,
            },
            hidden_projection,
            vocab_size,
            state_rank,
            top_k,
            output_multiplier: 1.0,
            final_logit_softcapping: None,
        }
    }

    pub fn top_k(&self) -> usize {
        self.top_k
    }

    pub fn state_rank(&self) -> usize {
        self.state_rank
    }

    pub fn vram_bytes(&self) -> usize {
        self.hidden_projection.elem_count() * self.hidden_projection.dtype().size_in_bytes()
    }

    /// Project `pred_hidden [slots, hidden_size]` -> device tensor `[slots, state_rank]`.
    pub fn project_hidden_tensor(&self, pred_hidden: &Tensor) -> candle_core::Result<Tensor> {
        pred_hidden
            .contiguous()?
            .matmul(&self.hidden_projection.t()?)
    }

    /// Project `pred_hidden [slots, hidden_size]` -> host `Vec<f32>` of length `slots * state_rank`.
    pub fn project_hidden(&self, pred_hidden: &Tensor) -> candle_core::Result<Vec<f32>> {
        self.project_hidden_tensor(pred_hidden)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()
    }

    #[inline]
    fn transform_unary(&self, v: f32) -> f32 {
        let mut x = v * self.output_multiplier;
        if let Some(cap) = self.final_logit_softcapping {
            x = (x / cap).tanh() * cap;
        }
        x
    }

    #[inline]
    fn row_bf16_bytes<'a>(&'a self, is_pred: bool, tok_id: u32) -> &'a [u8] {
        let row = (tok_id as usize).min(self.vocab_size.saturating_sub(1));
        let stride = self.state_rank * 2;
        let off = row * stride;
        match &self.backing {
            CodebookBacking::Mmap {
                file,
                pred_name,
                succ_name,
            } => {
                let name = if is_pred { pred_name } else { succ_name };
                let (_, bytes) = file.bytes(name).expect("validated codebook tensor");
                &bytes[off..off + stride]
            }
            CodebookBacking::Owned {
                pred_bf16,
                succ_bf16,
            } => {
                let slice = if is_pred { pred_bf16 } else { succ_bf16 };
                // SAFETY: u16 slice has exact 2-byte little-endian BF16 layout on LE hosts.
                let bytes = unsafe {
                    std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), slice.len() * 2)
                };
                &bytes[off..off + stride]
            }
        }
    }

    #[inline]
    fn decode_bf16_row(src: &[u8], dst: &mut [f32]) {
        for (chunk, out) in src.chunks_exact(2).zip(dst.iter_mut()) {
            *out = bf16::from_le_bytes([chunk[0], chunk[1]]).to_f32();
        }
    }

    #[inline]
    fn dot_f32_bf16(a: &[f32], b_bytes: &[u8]) -> f32 {
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        let mut i = 0usize;
        let n = a.len();
        while i + 4 <= n {
            let b0 = bf16::from_le_bytes([b_bytes[2 * i], b_bytes[2 * i + 1]]).to_f32();
            let b1 = bf16::from_le_bytes([b_bytes[2 * i + 2], b_bytes[2 * i + 3]]).to_f32();
            let b2 = bf16::from_le_bytes([b_bytes[2 * i + 4], b_bytes[2 * i + 5]]).to_f32();
            let b3 = bf16::from_le_bytes([b_bytes[2 * i + 6], b_bytes[2 * i + 7]]).to_f32();
            s0 = a[i].mul_add(b0, s0);
            s1 = a[i + 1].mul_add(b1, s1);
            s2 = a[i + 2].mul_add(b2, s2);
            s3 = a[i + 3].mul_add(b3, s3);
            i += 4;
        }
        let mut sum = (s0 + s1) + (s2 + s3);
        while i < n {
            let bi = bf16::from_le_bytes([b_bytes[2 * i], b_bytes[2 * i + 1]]).to_f32();
            sum = a[i].mul_add(bi, sum);
            i += 1;
        }
        sum
    }

    /// Exact greedy path walk matching SGLang `CandidateSelector::build_lattice` + greedy
    /// `sample_path`:
    /// `score[e, prev_tok, c] = unary[e, c] + <predecessor[prev_tok] * proj_h[e], successor[cand[e, c]]>`.
    ///
    /// - `candidate_ids`: flattened `[slots, k]` token IDs (where `k <= self.top_k`).
    /// - `unary_logits`: flattened `[slots, k]` raw unary logits from target `lm_head`.
    /// - `proj_hidden`: flattened `[slots, state_rank]` F32 from `project_hidden`.
    pub fn select_greedy(
        &self,
        candidate_ids: &[u32],
        unary_logits: &[f32],
        proj_hidden: &[f32],
        slots: usize,
        k: usize,
        anchor_token_id: u32,
    ) -> Vec<u32> {
        let r = self.state_rank;
        let mut out = Vec::with_capacity(slots);
        let mut pred_buf = vec![0.0f32; r];
        let mut prev_tok = anchor_token_id;
        for e in 0..slots {
            Self::decode_bf16_row(self.row_bf16_bytes(true, prev_tok), &mut pred_buf);
            let h_row = &proj_hidden[e * r..(e + 1) * r];
            for (p, &h) in pred_buf.iter_mut().zip(h_row.iter()) {
                *p *= h;
            }
            let cands = &candidate_ids[e * k..(e + 1) * k];
            let unaries = &unary_logits[e * k..(e + 1) * k];
            let mut best_score = f32::NEG_INFINITY;
            let mut best_idx = 0usize;
            for c in 0..k {
                let cid = cands[c];
                let score = self.transform_unary(unaries[c])
                    + Self::dot_f32_bf16(&pred_buf, self.row_bf16_bytes(false, cid));
                if score > best_score {
                    best_score = score;
                    best_idx = c;
                }
            }
            prev_tok = cands[best_idx];
            out.push(prev_tok);
        }
        out
    }

    /// Full `[slots, k, k]` lattice builder matching SGLang `_score_edges` (for stochastic
    /// sampling and unit-test verification against the fast greedy walk).
    pub fn build_lattice(
        &self,
        candidate_ids: &[u32],
        unary_logits: &[f32],
        proj_hidden: &[f32],
        slots: usize,
        k: usize,
        anchor_token_id: u32,
    ) -> Vec<f32> {
        let r = self.state_rank;
        let mut scores = vec![0.0f32; slots * k * k];
        let mut pred_buf = vec![0.0f32; r];
        for e in 0..slots {
            let h_row = &proj_hidden[e * r..(e + 1) * r];
            let cands = &candidate_ids[e * k..(e + 1) * k];
            let unaries = &unary_logits[e * k..(e + 1) * k];
            for p in 0..k {
                let prev_tok = if e == 0 {
                    anchor_token_id
                } else {
                    candidate_ids[(e - 1) * k + p]
                };
                Self::decode_bf16_row(self.row_bf16_bytes(true, prev_tok), &mut pred_buf);
                for (pv, &hv) in pred_buf.iter_mut().zip(h_row.iter()) {
                    *pv *= hv;
                }
                for c in 0..k {
                    let s = self.transform_unary(unaries[c])
                        + Self::dot_f32_bf16(&pred_buf, self.row_bf16_bytes(false, cands[c]));
                    scores[(e * k + p) * k + c] = s;
                }
            }
        }
        scores
    }
}
