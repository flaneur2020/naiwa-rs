//! DFlash2 block-diffusion speculative decoding driver for `EngineWorker`.
//!
//! Uses `naiwa_dflash2::DFlash2DraftModel` to propose `block_size - 1` (default 7) tokens in a
//! single parallel forward pass from target hidden-layer taps (`aux_hidden`), paired with target
//! `lm_head` + GPU `topk_rows` + host-resident bilinear `CandidateSelector`.

use candle_core::{DType, Result, Tensor};
use naiwa_dflash2::{DFlash2DraftModel, DFlash2KvCache};
use naiwa_models::Qwen4ExpModel;

use crate::mtp::VerifyOutcome;
#[cfg(feature = "cuda")]
use crate::sampler::filtered_probs_from_candidates;
use crate::sampler::{logits_to_filtered_probs, logits_to_filtered_probs_bf16, Sampler};

const DEFAULT_DFLASH_VOCAB: usize = 65_536;
const SPECIAL_TOKEN_FLOOR: u32 = 248_000;

fn env_dflash_vocab_override() -> Option<usize> {
    static V: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("NAIWA_DFLASH_VOCAB")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
    })
}

/// Per-sequence DFlash2 state maintained across prefill and decode steps.
pub struct DFlashSeqState {
    pub kv_cache: DFlash2KvCache,
    /// Draft tokens queued for the next target verify pass (`len == block_size - 1` typically).
    pub pending_drafts: Vec<u32>,
    /// Adaptive `lm_head` row limit for candidate generation (`NAIWA_DFLASH_VOCAB=0` forces full vocab).
    pub draft_vocab: usize,
    total_observed: u32,
    oob_hits: u32,
    oob_max: usize,
}

impl DFlashSeqState {
    pub fn new(dflash: &DFlash2DraftModel) -> Result<Self> {
        let kv_cache = dflash.alloc_kv_cache()?;
        let draft_vocab = match env_dflash_vocab_override() {
            Some(0) => usize::MAX,
            Some(n) => n,
            None => DEFAULT_DFLASH_VOCAB,
        };
        Ok(Self {
            kv_cache,
            pending_drafts: Vec::new(),
            draft_vocab,
            total_observed: 0,
            oob_hits: 0,
            oob_max: 0,
        })
    }

    pub fn observe_tokens(&mut self, tokens: &[u32], full_vocab: usize) -> usize {
        if let Some(ov) = env_dflash_vocab_override() {
            self.draft_vocab = if ov == 0 { full_vocab } else { ov.min(full_vocab) };
            return self.draft_vocab;
        }
        let mut limit = self.draft_vocab.min(full_vocab);
        for &tok in tokens {
            if tok < SPECIAL_TOKEN_FLOOR {
                self.total_observed = self.total_observed.saturating_add(1);
                if (tok as usize) >= limit {
                    self.oob_hits = self.oob_hits.saturating_add(1);
                    self.oob_max = self.oob_max.max(tok as usize);
                    if self.oob_hits >= 8 && self.oob_hits.saturating_mul(7) > self.total_observed {
                        let bumped = ((self.oob_max + 16_384 + 16_383) & !16_383).min(full_vocab);
                        limit = limit.max(bumped);
                        self.oob_hits = 0;
                        self.oob_max = 0;
                        self.total_observed = 0;
                    }
                }
            }
        }
        self.draft_vocab = limit;
        limit
    }
}

/// Extract per-row top-`k` `(ids, vals)` on GPU (`topk_rows`) or CPU fallback.
fn topk_candidates(logits: &Tensor, k: usize) -> Result<(Vec<u32>, Vec<f32>)> {
    let (rows, vocab) = logits.dims2()?;
    let eff_k = k.min(vocab);
    #[cfg(feature = "cuda")]
    if logits.device().is_cuda() && eff_k <= 32 && vocab <= 262_144 {
        let (ids_t, vals_t) = naiwa_attn::qwen4_exp::topk_rows(logits, eff_k)?;
        let ids = ids_t.flatten_all()?.to_vec1::<u32>()?;
        let vals = vals_t.flatten_all()?.to_vec1::<f32>()?;
        return Ok((ids, vals));
    }
    let flat = logits.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    let mut out_ids = Vec::with_capacity(rows * eff_k);
    let mut out_vals = Vec::with_capacity(rows * eff_k);
    for r in 0..rows {
        let row = &flat[r * vocab..(r + 1) * vocab];
        let mut pairs: Vec<(u32, f32)> = row
            .iter()
            .enumerate()
            .map(|(i, &v)| (i as u32, v))
            .collect();
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for &(id, val) in pairs.iter().take(eff_k) {
            out_ids.push(id);
            out_vals.push(val);
        }
    }
    Ok((out_ids, out_vals))
}

/// Propose `num_drafts` (`<= block_size - 1`) tokens in a single parallel DFlash2 block forward.
///
/// `anchor_token_id` is the latest verified/bonus token (placed at block slot 0), and `prefix_len`
/// is the committed KV length *before* `anchor_token_id` (i.e. `seq.kv_len`).
pub fn dflash_draft_block(
    target: &Qwen4ExpModel,
    dflash: &DFlash2DraftModel,
    state: &DFlashSeqState,
    anchor_token_id: u32,
    prefix_len: usize,
    configured_block_size: usize,
    num_drafts: usize,
) -> Result<Vec<u32>> {
    if num_drafts == 0 {
        return Ok(Vec::new());
    }
    let cfg = dflash.config();
    let max_proposals = cfg.block_size - 1;
    let take_n = num_drafts.min(max_proposals);
    // DFlash2 attention and 2-tap grouped conv are strictly causal (`is_causal = true`),
    // so running `eff_block_size = configured_block_size.clamp(2, cfg.block_size)` produces
    // bit-identical predictions for slots `1..eff_block_size` while keeping a single fixed
    // CUDA graph shape across all decode steps (including the final tail step).
    let eff_block_size = if cfg.is_causal {
        configured_block_size.clamp(2, cfg.block_size)
    } else {
        cfg.block_size
    };
    let eff_slots = eff_block_size - 1;

    let mut block_ids = vec![cfg.mask_token_id; eff_block_size];
    block_ids[0] = anchor_token_id;
    let block_embeds = target.embed_tokens_host(&block_ids, &[eff_block_size])?; // [eff_block_size, hidden]
    let (pred_hidden, proj_h_dev) =
        dflash.forward_block_with_proj(&block_embeds, prefix_len, &state.kv_cache)?;

    let eff_vocab = state.draft_vocab.min(target.config().vocab_size).max(1);
    let logits = target.lm_head_forward_shortlist_raw(&pred_hidden, eff_vocab)?;
    let top_k = dflash.selector().top_k().min(eff_vocab);
    let (cand_ids, unary_vals) = topk_candidates(&logits, top_k)?;
    let proj_h = proj_h_dev.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    let mut drafted = dflash.selector().select_greedy(
        &cand_ids,
        &unary_vals,
        &proj_h,
        eff_slots,
        top_k,
        anchor_token_id,
    );
    drafted.truncate(take_n);
    Ok(drafted)
}

/// Verify a linear DFlash2 draft block (`drafts.len() == k`) against target `logits [k + 1, vocab]`.
pub fn dflash_verify_block(
    logits: &Tensor,
    drafts: &[u32],
    sampler: &mut Sampler,
) -> Result<VerifyOutcome> {
    let k = drafts.len();
    if sampler.is_greedy() {
        let target_ids = Sampler::sample_batch_greedy(logits)?;
        let mut accepted_drafts = Vec::with_capacity(k);
        for i in 0..k {
            if target_ids[i] == drafts[i] {
                accepted_drafts.push(drafts[i]);
            } else {
                let keep_rows = accepted_drafts.len() + 1;
                return Ok(VerifyOutcome {
                    accepted_drafts,
                    accepted_nodes: (0..keep_rows).collect(),
                    bonus_token: target_ids[i],
                    keep_rows,
                });
            }
        }
        let keep_rows = k + 1;
        return Ok(VerifyOutcome {
            accepted_drafts,
            accepted_nodes: (0..keep_rows).collect(),
            bonus_token: target_ids[k],
            keep_rows,
        });
    }

    // Stochastic rejection sampling (greedy draft proposal -> point-mass q(d) = 1.0 -> accept w.p. p_target(d)).
    let params = sampler.params().clone();
    let row_probs: Vec<Vec<(u32, f32)>> = {
        #[cfg(feature = "cuda")]
        let gpu_topk = if logits.device().is_cuda()
            && params.top_k > 0
            && params.top_k <= 32
            && logits.dim(1)? <= 262_144
        {
            let eff_k = params.top_k.min(logits.dim(1)?);
            let (ids, vals) = topk_candidates(logits, eff_k)?;
            let rows = k + 1;
            let mut out = Vec::with_capacity(rows);
            for r in 0..rows {
                let cands: Vec<(u32, f32)> = (0..eff_k)
                    .map(|j| (ids[r * eff_k + j], vals[r * eff_k + j]))
                    .collect();
                out.push(filtered_probs_from_candidates(
                    cands,
                    params.temperature,
                    params.top_k,
                    params.top_p,
                ));
            }
            Some(out)
        } else {
            None
        };
        #[cfg(not(feature = "cuda"))]
        let gpu_topk: Option<Vec<Vec<(u32, f32)>>> = None;

        if let Some(out) = gpu_topk {
            out
        } else if logits.dtype() == DType::BF16 {
            let logits_bf16 = logits.to_vec2::<half::bf16>()?;
            logits_bf16
                .iter()
                .map(|row| {
                    logits_to_filtered_probs_bf16(
                        row,
                        params.temperature,
                        params.top_k,
                        params.top_p,
                    )
                })
                .collect()
        } else {
            let logits_f32 = logits.to_dtype(DType::F32)?.to_vec2::<f32>()?;
            logits_f32
                .iter()
                .map(|row| {
                    logits_to_filtered_probs(row, params.temperature, params.top_k, params.top_p)
                })
                .collect()
        }
    };

    let mut accepted_drafts = Vec::with_capacity(k);
    for (i, &d_tok) in drafts.iter().enumerate() {
        let pairs = &row_probs[i];
        let p_t = pairs
            .iter()
            .find(|&&(id, _)| id == d_tok)
            .map_or(0.0f32, |&(_, p)| p);
        if sampler.next_uniform() < p_t.min(1.0) {
            accepted_drafts.push(d_tok);
        } else {
            // Residual distribution max(0, p_target - 1_{id == d_tok}) simply zeros d_tok and renormalizes.
            let residual: Vec<(u32, f32)> = pairs
                .iter()
                .copied()
                .filter(|&(id, p)| id != d_tok && p > 0.0)
                .collect();
            let bonus_token = if residual.is_empty() {
                pairs.first().map_or(d_tok, |&(id, _)| id)
            } else {
                let sum: f32 = residual.iter().map(|(_, p)| *p).sum::<f32>().max(1e-30);
                let u = sampler.next_uniform();
                let mut acc = 0.0f32;
                let mut chosen = residual[0].0;
                for &(id, p) in &residual {
                    acc += p / sum;
                    if u <= acc {
                        chosen = id;
                        break;
                    }
                }
                chosen
            };
            let keep_rows = accepted_drafts.len() + 1;
            return Ok(VerifyOutcome {
                accepted_drafts,
                accepted_nodes: (0..keep_rows).collect(),
                bonus_token,
                keep_rows,
            });
        }
    }
    let bonus_token = sample_categorical_with_sampler(&row_probs[k], sampler);
    let keep_rows = k + 1;
    Ok(VerifyOutcome {
        accepted_drafts,
        accepted_nodes: (0..keep_rows).collect(),
        bonus_token,
        keep_rows,
    })
}

fn sample_categorical_with_sampler(probs: &[(u32, f32)], sampler: &mut Sampler) -> u32 {
    let u = sampler.next_uniform();
    let mut acc = 0.0f32;
    for &(id, p) in probs {
        acc += p;
        if u <= acc {
            return id;
        }
    }
    probs.first().map_or(0, |&(id, _)| id)
}
