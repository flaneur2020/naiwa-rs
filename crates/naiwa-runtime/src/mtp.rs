//! Built-in Multi-Token Prediction (MTP) speculative decoding driver for Qwen3.8-Flash-Next.
//!
//! Pure Rust/Tensor implementation (no CUDA graph capture, no `speculative_rejection.cu`):
//! - Chunk-by-chunk MTP KV cache warm-up during prefill (O(chunk) VRAM, never stores full prompt hidden).
//! - Fast GPU-argmax greedy drafting & verification (copies only `k+1` u32 token IDs per step).
//! - Exact stochastic Leviathan rejection sampling on CPU F32 when `temperature > 0`.
//! - Bit-exact KV + GDN + PLE rollback on partial draft rejection.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use candle_core::{DType, Device, IndexOp, Result, Tensor};
use naiwa_models::{MtpForwardInput, Qwen4ExpModel};

use crate::block_manager::BlockManager;
use crate::sampler::{logits_to_filtered_probs, sample_categorical, Sampler};

/// Draft sampling policy for Built-in MTP.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MtpDraftSampling {
    #[default]
    Auto,
    Greedy,
    Probabilistic,
}

/// Built-in MTP configuration.
#[derive(Clone, Debug)]
pub struct MtpConfig {
    /// Number of draft tokens proposed per target verify step (default 2).
    pub n_predict: usize,
    /// Draft sampling policy.
    pub draft_sampling: MtpDraftSampling,
}

impl Default for MtpConfig {
    fn default() -> Self {
        Self {
            n_predict: 2,
            draft_sampling: MtpDraftSampling::Auto,
        }
    }
}

/// Cumulative MTP acceptance counters (exposed on `/metrics`).
#[derive(Default)]
pub struct MtpStats {
    pub steps: AtomicU64,
    pub drafted_tokens: AtomicU64,
    pub accepted_tokens: AtomicU64,
}

impl MtpStats {
    pub fn record(&self, drafted: usize, accepted: usize) {
        self.steps.fetch_add(1, Ordering::Relaxed);
        self.drafted_tokens
            .fetch_add(drafted as u64, Ordering::Relaxed);
        self.accepted_tokens
            .fetch_add(accepted as u64, Ordering::Relaxed);
    }
}

/// One proposed draft token plus optional draft distribution (for stochastic rejection sampling).
#[derive(Clone)]
pub struct DraftProposal {
    pub token_id: u32,
    /// Top-1 draft softmax probability (used for confidence-adaptive speculation).
    pub top1_prob: f32,
    /// Top-3 draft `(token_id, softmax_prob)` candidates from `blk.40` (used for adaptive trees).
    pub top3: [(u32, f32); 3],
    /// Filtered draft probabilities (populated only when stochastic verification is active).
    pub probs: Option<HashMap<u32, f32>>,
    /// Diagnostic top-4 draft IDs (populated ONLY when `NAIWA_MTP_TOPK_PROBE=1`).
    pub probe_top4: Option<[u32; 4]>,
}

fn env_topk_probe() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NAIWA_MTP_TOPK_PROBE").as_deref() == Ok("1"))
}

/// Default initial shortlist size for `blk.40` greedy drafting (covers >98.5% of Latin/code BPE
/// tokens at 7.6× lower `lm_head` HBM bandwidth; auto-expands when OOB rate exceeds 14%).
const DEFAULT_DRAFT_VOCAB: usize = 32_768;
const SPECIAL_TOKEN_FLOOR: u32 = 248_000;

fn env_draft_vocab_override() -> Option<usize> {
    static V: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("NAIWA_MTP_DRAFT_VOCAB")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
    })
}

fn env_conf_min() -> f32 {
    static V: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("NAIWA_MTP_CONF_MIN")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .unwrap_or(0.0)
    })
}

fn env_suffix_draft_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NAIWA_SUFFIX_DRAFT").as_deref() != Ok("0"))
}

fn env_tree_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NAIWA_MTP_TREE").as_deref() != Ok("0"))
}

fn env_tree_fan() -> Option<f32> {
    static V: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("NAIWA_MTP_TREE_FAN")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
    })
}

fn env_tree_deep() -> f32 {
    static V: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("NAIWA_MTP_TREE_DEEP")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .unwrap_or(0.55)
    })
}

fn env_adaptive_len() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NAIWA_MTP_ADAPTIVE_LEN").as_deref() == Ok("1"))
}

fn env_tau2() -> f32 {
    static V: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("NAIWA_MTP_TAU_2")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .unwrap_or(0.28)
    })
}

fn env_tau3() -> f32 {
    static V: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("NAIWA_MTP_TAU_3")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .unwrap_or(0.42)
    })
}

fn linear_parents(n_drafts: usize) -> Vec<i8> {
    (-1..n_drafts as i8).collect()
}

/// Per-sequence MTP draft state maintained between target forward passes.
pub struct MtpSeqState {
    /// Draft tokens queued for the next target verify pass (`[d_0, ..., d_{k-1}]`).
    pub pending_drafts: Vec<DraftProposal>,
    /// Parent index per verify node (`len == pending_drafts.len() + 1`, `tree_parents[0] == -1`).
    pub tree_parents: Vec<i8>,
    /// Adaptive `blk.40` draft `lm_head` row limit (auto-expands to cover non-special tokens).
    pub draft_vocab: usize,
    /// Count & peak ID of non-special tokens observed above `draft_vocab` (rate-based hysteresis
    /// so occasional rare symbols in English/code never expand `blk.40` `lm_head` unnecessarily,
    /// while CJK/multilingual auto-expands within a few steps).
    total_observed: u32,
    oob_hits: u32,
    oob_max: usize,
}

impl Default for MtpSeqState {
    fn default() -> Self {
        Self {
            pending_drafts: Vec::new(),
            tree_parents: Vec::new(),
            draft_vocab: match env_draft_vocab_override() {
                Some(0) => usize::MAX,
                Some(n) => n,
                None => DEFAULT_DRAFT_VOCAB,
            },
            total_observed: 0,
            oob_hits: 0,
            oob_max: 0,
        }
    }
}

impl MtpSeqState {
    /// Expand `draft_vocab` in 16K increments when `>= 8` non-special tokens exceed the current
    /// limit AND their rate exceeds ~14% (handles CJK/multilingual cleanly while keeping English
    /// and code locked on the fast 32K shortlist).
    pub fn observe_tokens(&mut self, tokens: &[u32], full_vocab: usize) -> usize {
        if let Some(ov) = env_draft_vocab_override() {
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

/// Zero-cost suffix matcher: look for the longest exact 3..=6 token suffix ending in `d0`
/// earlier in `[prompt | generated]` and return up to `max_more` continuation tokens.
fn find_suffix_continuation(
    prompt: &[u32],
    generated: &[u32],
    d0: u32,
    max_more: usize,
) -> Option<Vec<u32>> {
    if max_more == 0 || !env_suffix_draft_enabled() {
        return None;
    }
    let total = prompt.len() + generated.len();
    if total < 8 {
        return None;
    }
    let get = |idx: usize| -> u32 {
        if idx < prompt.len() {
            prompt[idx]
        } else {
            generated[idx - prompt.len()]
        }
    };
    // Pattern to match: [tail_{m-2}, ..., tail_0, d0] of length m (prefer longer matches 5 -> 3).
    for pat_len in (3usize..=5).rev() {
        if total < pat_len + max_more {
            continue;
        }
        let prefix_len = pat_len - 1;
        let tail_start = total - prefix_len;
        // Scan backwards from the most recent possible position so local repetitions win first.
        let max_pos = total.saturating_sub(pat_len + 1);
        let min_pos = max_pos.saturating_sub(4096);
        for pos in (min_pos..=max_pos).rev() {
            if get(pos + prefix_len) != d0 {
                continue;
            }
            let mut matched = true;
            for j in 0..prefix_len {
                if get(pos + j) != get(tail_start + j) {
                    matched = false;
                    break;
                }
            }
            if matched {
                let cont_start = pos + pat_len;
                let avail = (total - cont_start).min(max_more);
                if avail > 0 {
                    let mut out = Vec::with_capacity(avail);
                    for j in 0..avail {
                        out.push(get(cont_start + j));
                    }
                    return Some(out);
                }
            }
        }
    }
    None
}

/// Outcome of verifying `k` draft tokens against target `logits[0..k+1]`.
pub struct VerifyOutcome {
    /// Accepted draft tokens (`0..=k`).
    pub accepted_drafts: Vec<u32>,
    /// Verify node indices kept along the accepted path (always starts with root `0`, length `keep_rows`).
    pub accepted_nodes: Vec<usize>,
    /// Bonus or correction token (`logits[last_accepted_node]`).
    pub bonus_token: u32,
    /// Total tokens kept from the target verify pass (`accepted_drafts.len() + 1`).
    pub keep_rows: usize,
}

/// Maximum tokens per `MtpHead::forward` sub-chunk during prompt warmup so MTP activations
/// stay under ~60 MiB VRAM even when prefilling long multi-turn prompts on 12 GB GPUs.
const MTP_WARMUP_SUBCHUNK: usize = 128;

/// Warm up the MTP KV cache on a prefill chunk (`start..start+len`) where the shifted next tokens
/// `shifted_tokens` (length `len`) are already known.
///
/// When `propose_first_draft` is `true` (the final prompt chunk), returns `(first_draft, chain_hidden)`
/// for the last row `len - 1`; otherwise returns `None`.
#[allow(clippy::too_many_arguments)]
pub fn mtp_warmup_chunk(
    model: &Qwen4ExpModel,
    cache: &naiwa_models::HybridCache,
    bm: &BlockManager,
    cache_slot: usize,
    block_table: &[u32],
    spec_hidden: &Tensor,
    shifted_tokens: &[u32],
    start_pos: usize,
    propose_first_draft: bool,
    draft_vocab: usize,
    sampler: &mut Sampler,
    mtp_cfg: &MtpConfig,
    device: &Device,
) -> Result<Option<(DraftProposal, Tensor)>> {
    let len = shifted_tokens.len();
    debug_assert_eq!(len, spec_hidden.dim(1)?);
    let greedy_draft = sampler.is_greedy() || mtp_cfg.draft_sampling == MtpDraftSampling::Greedy;

    // Fast path for post-verify refresh (`len in 1..=4`, `propose_first_draft`, greedy):
    // runs the entire `blk.40` + shortlist `lm_head` + `topk3_rows_with_prob` in 1 single CUDA graph!
    if propose_first_draft && greedy_draft && (1..=4).contains(&len) && !env_topk_probe() {
        let (top3, chain_hidden) = if cache_slot == 0 {
            if let Some(res) = model.forward_mtp_draft_greedy_host(
                shifted_tokens,
                spec_hidden,
                start_pos,
                block_table,
                cache,
                draft_vocab,
            )? {
                res
            } else {
                let end_kv_len = start_pos + len;
                let embeds = model.embed_tokens_host(shifted_tokens, &[1, len])?;
                let pos_vec: Vec<u32> = (start_pos as u32..end_kv_len as u32).collect();
                let pos_t = Tensor::from_slice(&pos_vec, (1, len), device)?;
                let is_single = len == 1;
                let meta = bm.build_meta(&[block_table], &[end_kv_len], &[len], is_single, device)?;
                let spans = [(0usize, len)];
                let kv_lens = [end_kv_len];
                model.forward_mtp_draft_greedy(
                    &MtpForwardInput {
                        input_embeds: &embeds,
                        target_hidden: spec_hidden,
                        position_ids: &pos_t,
                        cache_slots: &[cache_slot],
                        paged_meta: &meta,
                        chunk_spans: (!is_single).then_some((&spans[..], &kv_lens[..])),
                    },
                    cache,
                    draft_vocab,
                )?
            }
        } else {
            let end_kv_len = start_pos + len;
            let embeds = model.embed_tokens_host(shifted_tokens, &[1, len])?;
            let pos_vec: Vec<u32> = (start_pos as u32..end_kv_len as u32).collect();
            let pos_t = Tensor::from_slice(&pos_vec, (1, len), device)?;
            let is_single = len == 1;
            let meta = bm.build_meta(&[block_table], &[end_kv_len], &[len], is_single, device)?;
            let spans = [(0usize, len)];
            let kv_lens = [end_kv_len];
            model.forward_mtp_draft_greedy(
                &MtpForwardInput {
                    input_embeds: &embeds,
                    target_hidden: spec_hidden,
                    position_ids: &pos_t,
                    cache_slots: &[cache_slot],
                    paged_meta: &meta,
                    chunk_spans: (!is_single).then_some((&spans[..], &kv_lens[..])),
                },
                cache,
                draft_vocab,
            )?
        };
        let (token_id, top1_prob) = top3[0];
        let probs = if sampler.is_greedy() {
            None
        } else {
            let mut m = HashMap::with_capacity(1);
            m.insert(token_id, 1.0f32);
            Some(m)
        };
        return Ok(Some((
            DraftProposal {
                token_id,
                top1_prob,
                top3,
                probs,
                probe_top4: None,
            },
            chain_hidden,
        )));
    }

    let mut sub_start = 0usize;
    let mut last_out = None;
    while sub_start < len {
        let sub_len = MTP_WARMUP_SUBCHUNK.min(len - sub_start);
        let sub_pos = start_pos + sub_start;
        let end_kv_len = sub_pos + sub_len;
        let sub_tokens = &shifted_tokens[sub_start..sub_start + sub_len];
        let sub_hidden = if sub_start == 0 && sub_len == len {
            spec_hidden.clone()
        } else {
            spec_hidden.narrow(1, sub_start, sub_len)?.contiguous()?
        };

        let embeds = model.embed_tokens_host(sub_tokens, &[1, sub_len])?;
        let pos_vec: Vec<u32> = (sub_pos as u32..end_kv_len as u32).collect();
        let pos_t = Tensor::from_slice(&pos_vec, (1, sub_len), device)?;

        let is_single = sub_len == 1;
        let meta = bm.build_meta(&[block_table], &[end_kv_len], &[sub_len], is_single, device)?;
        let spans = [(0usize, sub_len)];
        let kv_lens = [end_kv_len];

        let out = model.forward_mtp(
            &MtpForwardInput {
                input_embeds: &embeds,
                target_hidden: &sub_hidden,
                position_ids: &pos_t,
                cache_slots: &[cache_slot],
                paged_meta: &meta,
                chunk_spans: (!is_single).then_some((&spans[..], &kv_lens[..])),
            },
            cache,
        )?;

        sub_start += sub_len;
        if sub_start == len {
            last_out = Some((out, sub_len));
        }
    }

    if !propose_first_draft {
        return Ok(None);
    }

    let (out, last_len) = last_out.expect("non-empty mtp_warmup_chunk");
    let last_logits_hidden = out.logits_hidden.i((0, last_len - 1))?.unsqueeze(0)?; // [1, hidden]
    let logits = if greedy_draft {
        model.lm_head_forward_shortlist_raw(&last_logits_hidden, draft_vocab)?
    } else {
        model.lm_head_forward(&last_logits_hidden)?
    };
    let mut proposal = sample_draft(&logits, sampler, mtp_cfg)?;
    if env_topk_probe() {
        let v = logits.to_dtype(DType::F32)?.squeeze(0)?.to_vec1::<f32>()?;
        let mut top = [(0u32, f32::NEG_INFINITY); 4];
        for (i, &x) in v.iter().enumerate() {
            if x > top[3].1 {
                top[3] = (i as u32, x);
                for j in (1..4).rev() {
                    if top[j].1 > top[j - 1].1 {
                        top.swap(j, j - 1);
                    }
                }
            }
        }
        proposal.probe_top4 = Some([top[0].0, top[1].0, top[2].0, top[3].0]);
    }
    let last_chain = out.chain_hidden.narrow(1, last_len - 1, 1)?.contiguous()?; // [1, 1, hc*hidden]
    Ok(Some((proposal, last_chain)))
}

#[allow(clippy::too_many_arguments)]
fn draft_one_greedy(
    model: &Qwen4ExpModel,
    cache: &naiwa_models::HybridCache,
    bm: &BlockManager,
    cache_slot: usize,
    block_table: &[u32],
    prev_tok: u32,
    chain_hidden: &Tensor,
    pos: usize,
    draft_vocab: usize,
    device: &Device,
) -> Result<([(u32, f32); 3], Tensor)> {
    let tok_arr = [prev_tok];
    if cache_slot == 0 {
        if let Some(res) = model.forward_mtp_draft_greedy_host(
            &tok_arr,
            chain_hidden,
            pos,
            block_table,
            cache,
            draft_vocab,
        )? {
            return Ok(res);
        }
    }
    let kv_len = pos + 1;
    let embeds = model.embed_tokens_host(&tok_arr, &[1, 1])?;
    let pos_t = Tensor::from_slice(&[pos as u32], (1, 1), device)?;
    let meta = bm.build_meta(&[block_table], &[kv_len], &[1], true, device)?;
    model.forward_mtp_draft_greedy(
        &MtpForwardInput {
            input_embeds: &embeds,
            target_hidden: chain_hidden,
            position_ids: &pos_t,
            cache_slots: &[cache_slot],
            paged_meta: &meta,
            chunk_spans: None,
        },
        cache,
        draft_vocab,
    )
}

fn plain_proposal(token_id: u32, prob: f32) -> DraftProposal {
    DraftProposal {
        token_id,
        top1_prob: prob,
        top3: [(token_id, prob), (0, 0.0), (0, 0.0)],
        probs: None,
        probe_top4: None,
    }
}

/// Propose up to `k` total drafts (and their tree parent array) given the already-computed first
/// draft `d_0` and `chain_hidden` (produced by `mtp_warmup_chunk` at `base_pos = P - 1`).
///
/// Uses zero-cost n-gram suffix continuation when matched; otherwise builds an adaptive 3- or
/// 4-node greedy tree (combining Top-2/Top-3 fanout on uncertain tokens with chained lookahead on
/// confident tokens) or a linear chain when `NAIWA_MTP_TREE=0` / stochastic sampling is active.
#[allow(clippy::too_many_arguments)]
pub fn mtp_chain_drafts(
    model: &Qwen4ExpModel,
    cache: &naiwa_models::HybridCache,
    bm: &mut BlockManager,
    cache_slot: usize,
    block_table: &mut Vec<u32>,
    first_draft: DraftProposal,
    mut chain_hidden: Tensor,
    base_pos: usize,
    k: usize,
    draft_vocab: usize,
    history: Option<(&[u32], &[u32])>,
    sampler: &mut Sampler,
    mtp_cfg: &MtpConfig,
    device: &Device,
) -> Result<(Vec<DraftProposal>, Vec<i8>)> {
    let mut drafts = Vec::with_capacity(k);
    let greedy_draft = sampler.is_greedy() || mtp_cfg.draft_sampling == MtpDraftSampling::Greedy;
    let d0_id = first_draft.token_id;
    let d0_top3 = first_draft.top3;
    let first_prob = first_draft.top1_prob;
    drafts.push(first_draft);

    if k <= 1 {
        let p = linear_parents(drafts.len());
        return Ok((drafts, p));
    }

    // Zero-cost n-gram suffix continuation: if a >= 3-token suffix ending in `d0` appeared
    // earlier in the prompt or generated history, propose its continuation at 0.00 ms GPU cost!
    if greedy_draft && sampler.is_greedy() {
        if let Some((prompt, generated)) = history {
            if let Some(cont) = find_suffix_continuation(prompt, generated, d0_id, k - 1) {
                for tok in cont {
                    drafts.push(plain_proposal(tok, 1.0));
                }
                let p = linear_parents(drafts.len());
                return Ok((drafts, p));
            }
        }
    }

    // Adaptive greedy Top-2/Top-3 tree (seq_len <= 4, slot 0, dense QSA):
    // dynamically picks between zero-cost root/child fanout and chained `blk.40` lookahead based
    // on exact softmax probabilities returned by `topk3_rows_with_prob`.
    if greedy_draft
        && sampler.is_greedy()
        && cache_slot == 0
        && env_tree_enabled()
        && k <= 3
        && d0_top3[1].1 > 0.0
    {
        let p0 = d0_top3[0].1;
        let (id0_2, p0_2) = d0_top3[1];
        let (id0_3, p0_3) = d0_top3[2];
        let p0_fan = env_tree_fan().unwrap_or(if k == 2 { 0.55 } else { 0.48 });
        let adaptive_len = env_adaptive_len();
        let tau2 = env_tau2();
        let tau3 = env_tau3();

        if k == 2 {
            // Node 0 = root, Node 1 = d0_top1. Pick Node 2: stop at seq_len=2, top2 fan, or chain d1.
            if p0 < p0_fan || p0_2 > p0 * 0.65 {
                if (!adaptive_len || p0_2 >= tau2) && id0_2 != d0_id {
                    drafts.push(plain_proposal(id0_2, p0_2));
                    return Ok((drafts, vec![-1, 0, 0]));
                }
                return Ok((drafts, vec![-1, 0]));
            }
            let pos = base_pos + 1;
            if bm.ensure_capacity(block_table, pos + 1) {
                let (top3_1, _) = draft_one_greedy(
                    model,
                    cache,
                    bm,
                    cache_slot,
                    block_table.as_slice(),
                    d0_id,
                    &chain_hidden,
                    pos,
                    draft_vocab,
                    device,
                )?;
                if !adaptive_len || p0 * top3_1[0].1 >= tau2 {
                    drafts.push(DraftProposal {
                        token_id: top3_1[0].0,
                        top1_prob: top3_1[0].1,
                        top3: top3_1,
                        probs: None,
                        probe_top4: None,
                    });
                } else if p0_2 >= tau2 && id0_2 != d0_id {
                    drafts.push(plain_proposal(id0_2, p0_2));
                    return Ok((drafts, vec![-1, 0, 0]));
                }
            }
            let p = linear_parents(drafts.len());
            return Ok((drafts, p));
        }

        // k == 3: cost-optimal variable-length adaptive tree (`seq_len` in {2, 3, 4}).
        // Each additional verify node costs ~+2.0 ms on offloaded MoE, so only add node 2 / node 3
        // when its expected token gain clears the marginal cost threshold (`tau2` / `tau3`).
        if p0 < p0_fan {
            if adaptive_len {
                if p0_2 >= tau2 && id0_2 != d0_id {
                    drafts.push(plain_proposal(id0_2, p0_2));
                    if p0_3 >= tau3 && id0_3 != d0_id && id0_3 != id0_2 {
                        drafts.push(plain_proposal(id0_3, p0_3));
                        return Ok((drafts, vec![-1, 0, 0, 0]));
                    }
                    return Ok((drafts, vec![-1, 0, 0]));
                }
                return Ok((drafts, vec![-1, 0]));
            }
            if id0_2 != d0_id && id0_3 != d0_id && id0_3 != id0_2 && p0_3 > 0.0 {
                drafts.push(plain_proposal(id0_2, p0_2));
                drafts.push(plain_proposal(id0_3, p0_3));
                return Ok((drafts, vec![-1, 0, 0, 0]));
            }
        }

        let pos1 = base_pos + 1;
        if bm.ensure_capacity(block_table, pos1 + 1) {
            let (top3_1, next_chain) = draft_one_greedy(
                model,
                cache,
                bm,
                cache_slot,
                block_table.as_slice(),
                d0_id,
                &chain_hidden,
                pos1,
                draft_vocab,
                device,
            )?;
            let (d1_id, p1) = top3_1[0];
            let (id1_2, p1_2) = top3_1[1];
            let p_joint = p0 * p1;
            let p_root2 = if id0_2 != d0_id { p0_2 } else { 0.0 };

            if adaptive_len && p_joint < tau2 && p_root2 < tau2 {
                // Both depth-2 and root-top2 below marginal threshold -> stay at fast `seq_len = 2`!
                return Ok((drafts, vec![-1, 0]));
            }
            if adaptive_len && p_root2 > p_joint && p_joint < tau3 {
                // Root top-2 beats depth-2 and depth-2 isn't worth a 4th slot -> `seq_len = 3` fan!
                drafts.push(plain_proposal(id0_2, p0_2));
                return Ok((drafts, vec![-1, 0, 0]));
            }

            drafts.push(DraftProposal {
                token_id: d1_id,
                top1_prob: p1,
                top3: top3_1,
                probs: None,
                probe_top4: None,
            });
            chain_hidden = next_chain;

            // Choose whether to add a 4th node (`seq_len = 4`, costs ~+2.0 ms):
            //   1. Depth-3 chain `[-1, 0, 1, 2]` (1 extra blk.40 call, est. prob = p0 * p1 * 0.68)
            //   2. Child top-2 `[-1, 0, 1, 1]` (0 extra blk.40 calls, joint prob = p0 * p1_2)
            //   3. Root top-2 `[-1, 0, 1, 0]` (0 extra blk.40 calls, prob = p0_2)
            let p_child2 = if id1_2 != d1_id { p0 * p1_2 } else { 0.0 };
            let p_deep = p_joint * 0.68;
            let p_deep_min = env_tree_deep();

            if p_joint >= p_deep_min
                && (!adaptive_len || p_deep >= tau3)
                && p_deep > p_root2
                && p_deep > p_child2
            {
                let pos2 = base_pos + 2;
                if bm.ensure_capacity(block_table, pos2 + 1) {
                    let (top3_2, _) = draft_one_greedy(
                        model,
                        cache,
                        bm,
                        cache_slot,
                        block_table.as_slice(),
                        d1_id,
                        &chain_hidden,
                        pos2,
                        draft_vocab,
                        device,
                    )?;
                    if !adaptive_len || p_joint * top3_2[0].1 >= tau3 * 0.75 {
                        drafts.push(DraftProposal {
                            token_id: top3_2[0].0,
                            top1_prob: top3_2[0].1,
                            top3: top3_2,
                            probs: None,
                            probe_top4: None,
                        });
                        return Ok((drafts, vec![-1, 0, 1, 2]));
                    }
                    // Depth-3 turned out low-confidence -> stay at fast `seq_len = 3`!
                    return Ok((drafts, vec![-1, 0, 1]));
                }
            }
            if p_child2 >= p_root2 && p_child2 > 0.0 && (!adaptive_len || p_child2 >= tau3) {
                drafts.push(plain_proposal(id1_2, p1_2));
                return Ok((drafts, vec![-1, 0, 1, 1]));
            }
            if p_root2 > 0.0 && (!adaptive_len || p_root2 >= tau3) {
                drafts.push(plain_proposal(id0_2, p0_2));
                return Ok((drafts, vec![-1, 0, 1, 0]));
            }
        }
        let p = linear_parents(drafts.len());
        return Ok((drafts, p));
    }

    let conf_min = env_conf_min();
    let mut cum_prob = first_prob;
    for step in 1..k {
        // Cumulative-probability confidence-adaptive early stop: `cum_prob` approximates the
        // joint probability that the prefix reaches `step`; skip tail drafts when unlikely.
        if greedy_draft && conf_min > 0.0 && cum_prob < conf_min {
            break;
        }
        let pos = base_pos + step;
        let kv_len = pos + 1;
        if !bm.ensure_capacity(block_table, kv_len) {
            break;
        }
        let prev_tok = drafts.last().unwrap().token_id;

        if greedy_draft {
            let (top3, next_chain) = draft_one_greedy(
                model,
                cache,
                bm,
                cache_slot,
                block_table.as_slice(),
                prev_tok,
                &chain_hidden,
                pos,
                draft_vocab,
                device,
            )?;
            let (token_id, top1_prob) = top3[0];
            let probs = if sampler.is_greedy() {
                None
            } else {
                let mut m = HashMap::with_capacity(1);
                m.insert(token_id, 1.0f32);
                Some(m)
            };
            cum_prob *= top1_prob;
            drafts.push(DraftProposal {
                token_id,
                top1_prob,
                top3,
                probs,
                probe_top4: None,
            });
            chain_hidden = next_chain;
        } else {
            let prev_arr = [prev_tok];
            let embeds = model.embed_tokens_host(&prev_arr, &[1, 1])?;
            let pos_t = Tensor::from_slice(&[pos as u32], (1, 1), device)?;
            let meta = bm.build_meta(&[block_table.as_slice()], &[kv_len], &[1], true, device)?;
            let out = model.forward_mtp(
                &MtpForwardInput {
                    input_embeds: &embeds,
                    target_hidden: &chain_hidden,
                    position_ids: &pos_t,
                    cache_slots: &[cache_slot],
                    paged_meta: &meta,
                    chunk_spans: None,
                },
                cache,
            )?;
            let logits_h = out.logits_hidden.reshape((1, model.config().hidden_size))?;
            let logits = model.lm_head_forward(&logits_h)?;
            let proposal = sample_draft(&logits, sampler, mtp_cfg)?;
            cum_prob *= proposal.top1_prob;
            drafts.push(proposal);
            chain_hidden = out.chain_hidden;
        }
    }

    let p = linear_parents(drafts.len());
    Ok((drafts, p))
}

/// Verify `drafts` (`len = k`) arranged in `tree_parents` (`len = k + 1`, `tree_parents[0] == -1`)
/// against target `logits` (`[k + 1, vocab]` F32).
pub fn verify_drafts(
    logits: &Tensor,
    drafts: &[DraftProposal],
    tree_parents: &[i8],
    sampler: &mut Sampler,
) -> Result<VerifyOutcome> {
    let k = drafts.len();
    if sampler.is_greedy() {
        // Fast GPU path: single argmax kernel, copy only k+1 u32s to CPU!
        let target_ids = Sampler::sample_batch_greedy(logits)?;
        if env_topk_probe() {
            if let Some(top4) = drafts.first().and_then(|d| d.probe_top4) {
                static N: AtomicU64 = AtomicU64::new(0);
                static H1: AtomicU64 = AtomicU64::new(0);
                static H2: AtomicU64 = AtomicU64::new(0);
                static H3: AtomicU64 = AtomicU64::new(0);
                static H4: AtomicU64 = AtomicU64::new(0);
                let tid = target_ids[0];
                let n = N.fetch_add(1, Ordering::Relaxed) + 1;
                let h1 = H1.fetch_add(u64::from(tid == top4[0]), Ordering::Relaxed) + u64::from(tid == top4[0]);
                let h2 = H2.fetch_add(u64::from(top4[..2].contains(&tid)), Ordering::Relaxed) + u64::from(top4[..2].contains(&tid));
                let h3 = H3.fetch_add(u64::from(top4[..3].contains(&tid)), Ordering::Relaxed) + u64::from(top4[..3].contains(&tid));
                let h4 = H4.fetch_add(u64::from(top4.contains(&tid)), Ordering::Relaxed) + u64::from(top4.contains(&tid));
                if n.is_multiple_of(32) {
                    eprintln!(
                        "MTP_TOPK_PROBE n={n} top1={:.1}% top2={:.1}% top3={:.1}% top4={:.1}%",
                        100.0 * h1 as f64 / n as f64,
                        100.0 * h2 as f64 / n as f64,
                        100.0 * h3 as f64 / n as f64,
                        100.0 * h4 as f64 / n as f64,
                    );
                }
            }
        }
        let mut accepted_drafts = Vec::with_capacity(k);
        let mut accepted_nodes = Vec::with_capacity(k + 1);
        accepted_nodes.push(0usize);
        let mut cur = 0usize;
        let use_tree = tree_parents.len() == k + 1;
        let bonus_token = loop {
            let want = target_ids[cur];
            let matched = if use_tree {
                (1..=k).find(|&child| {
                    tree_parents[child] == cur as i8 && drafts[child - 1].token_id == want
                })
            } else {
                let next = cur + 1;
                (next <= k && drafts[next - 1].token_id == want).then_some(next)
            };
            if let Some(child) = matched {
                accepted_drafts.push(want);
                accepted_nodes.push(child);
                cur = child;
            } else {
                break want;
            }
        };
        let keep_rows = accepted_nodes.len();
        return Ok(VerifyOutcome {
            accepted_drafts,
            accepted_nodes,
            bonus_token,
            keep_rows,
        });
    }

    // Stochastic Leviathan rejection sampling on CPU F32
    let logits_f32 = logits.to_dtype(DType::F32)?.to_vec2::<f32>()?;
    let params = sampler.params().clone();
    let mut accepted_drafts = Vec::with_capacity(k);
    for (i, d) in drafts.iter().enumerate() {
        let p_target_pairs = logits_to_filtered_probs(
            &logits_f32[i],
            params.temperature,
            params.top_k,
            params.top_p,
        );
        let p_t = p_target_pairs
            .iter()
            .find(|&&(id, _)| id == d.token_id)
            .map_or(0.0f32, |&(_, p)| p);
        let p_d = d
            .probs
            .as_ref()
            .and_then(|m| m.get(&d.token_id).copied())
            .unwrap_or(1.0f32);
        let accept_prob = if p_d <= 0.0 { 1.0 } else { (p_t / p_d).min(1.0) };
        if sampler.next_uniform() < accept_prob {
            accepted_drafts.push(d.token_id);
        } else {
            // Sample correction from normalized max(0, p_target - p_draft)
            let residual: Vec<(u32, f32)> = p_target_pairs
                .iter()
                .filter_map(|&(id, pt)| {
                    let pd = d
                        .probs
                        .as_ref()
                        .and_then(|m| m.get(&id).copied())
                        .unwrap_or(0.0f32);
                    let diff = (pt - pd).max(0.0);
                    (diff > 0.0).then_some((id, diff))
                })
                .collect();
            let bonus_token = if residual.is_empty() {
                sampler.sample_from_f32(&logits_f32[i])
            } else {
                let sum: f32 = residual.iter().map(|(_, p)| *p).sum::<f32>().max(1e-30);
                let norm: Vec<(u32, f32)> = residual.into_iter().map(|(id, p)| (id, p / sum)).collect();
                let u = sampler.next_uniform();
                let mut acc = 0.0f32;
                let mut chosen = norm[0].0;
                for &(id, p) in &norm {
                    acc += p;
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

    // All k drafts accepted: sample bonus token from logits[k]
    let bonus_token = sampler.sample_from_f32(&logits_f32[k]);
    let keep_rows = accepted_drafts.len() + 1;
    Ok(VerifyOutcome {
        accepted_drafts,
        accepted_nodes: (0..keep_rows).collect(),
        bonus_token,
        keep_rows,
    })
}

fn sample_draft(
    logits: &Tensor,
    sampler: &mut Sampler,
    mtp_cfg: &MtpConfig,
) -> Result<DraftProposal> {
    let greedy_draft = sampler.is_greedy() || mtp_cfg.draft_sampling == MtpDraftSampling::Greedy;
    if greedy_draft {
        let token_id = Sampler::sample_batch_greedy(logits)?[0];
        let probs = if sampler.is_greedy() {
            None
        } else {
            let mut m = HashMap::with_capacity(1);
            m.insert(token_id, 1.0f32);
            Some(m)
        };
        return Ok(DraftProposal {
            token_id,
            top1_prob: 1.0,
            top3: [(token_id, 1.0), (0, 0.0), (0, 0.0)],
            probs,
            probe_top4: None,
        });
    }
    let row = logits.squeeze(0)?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
    let p = sampler.params();
    let pairs = logits_to_filtered_probs(&row, p.temperature, p.top_k, p.top_p);
    let mut rng = rand::rngs::StdRng::seed_from_u64(
        sampler.next_uniform().to_bits() as u64 ^ 0x9E37_79B9_7F4A_7C15,
    );
    let token_id = sample_categorical(&pairs, &mut rng);
    let probs = pairs.into_iter().collect::<HashMap<u32, f32>>();
    let top1_prob = probs.get(&token_id).copied().unwrap_or(1.0);
    Ok(DraftProposal {
        token_id,
        top1_prob,
        top3: [(token_id, top1_prob), (0, 0.0), (0, 0.0)],
        probs: Some(probs),
        probe_top4: None,
    })
}

use rand::SeedableRng;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampler::SamplingParams;

    fn mk_draft(token_id: u32) -> DraftProposal {
        DraftProposal {
            token_id,
            top1_prob: 0.9,
            top3: [(token_id, 0.9), (0, 0.05), (0, 0.05)],
            probs: None,
            probe_top4: None,
        }
    }

    fn one_hot_logits(vocab: usize, argmaxes: &[usize]) -> Tensor {
        let mut data = vec![-10.0f32; argmaxes.len() * vocab];
        for (row, &tok) in argmaxes.iter().enumerate() {
            data[row * vocab + tok] = 10.0;
        }
        Tensor::from_vec(data, (argmaxes.len(), vocab), &Device::Cpu).unwrap()
    }

    #[test]
    fn verify_drafts_tree_walk_handles_branches_and_rejection() {
        let vocab = 16;
        let drafts = vec![mk_draft(3), mk_draft(7), mk_draft(9)];
        // Tree: root 0 -> child 1 (tok 3) -> child 3 (tok 9); root 0 -> child 2 (tok 7).
        let parents = vec![-1i8, 0, 0, 1];
        let mut sampler = Sampler::new(
            SamplingParams {
                temperature: 0.0,
                ..Default::default()
            },
            0,
        );

        // Case 1: Deep branch accepted (0 -> 1 -> 3), bonus from node 3 = 12.
        let logits = one_hot_logits(vocab, &[3, 9, 1, 12]);
        let out = verify_drafts(&logits, &drafts, &parents, &mut sampler).unwrap();
        assert_eq!(out.accepted_drafts, vec![3, 9]);
        assert_eq!(out.accepted_nodes, vec![0, 1, 3]);
        assert_eq!(out.bonus_token, 12);
        assert_eq!(out.keep_rows, 3);

        // Case 2: Alternate fan branch accepted (0 -> 2), bonus from node 2 = 14.
        let logits = one_hot_logits(vocab, &[7, 9, 14, 12]);
        let out = verify_drafts(&logits, &drafts, &parents, &mut sampler).unwrap();
        assert_eq!(out.accepted_drafts, vec![7]);
        assert_eq!(out.accepted_nodes, vec![0, 2]);
        assert_eq!(out.bonus_token, 14);
        assert_eq!(out.keep_rows, 2);

        // Case 3: Root disagrees with both children -> 0 accepted, bonus = 5.
        let logits = one_hot_logits(vocab, &[5, 9, 14, 12]);
        let out = verify_drafts(&logits, &drafts, &parents, &mut sampler).unwrap();
        assert!(out.accepted_drafts.is_empty());
        assert_eq!(out.accepted_nodes, vec![0]);
        assert_eq!(out.bonus_token, 5);
        assert_eq!(out.keep_rows, 1);
    }

    #[test]
    fn mtp_seq_state_draft_vocab_hysteresis() {
        if env_draft_vocab_override().is_some() {
            return;
        }
        let mut st = MtpSeqState::default();
        let full_vocab = 248_320;
        // Occasional rare tokens (< 14% OOB rate) keep the 32K shortlist intact.
        let mut english = vec![100u32; 60];
        english[5] = 40_000;
        english[25] = 45_000;
        assert_eq!(st.observe_tokens(&english, full_vocab), DEFAULT_DRAFT_VOCAB);

        // Sustained high-ID tokens (e.g. CJK) trigger 16K-aligned expansion.
        let cjk = vec![120_000u32; 16];
        let expanded = st.observe_tokens(&cjk, full_vocab);
        assert!(expanded >= 120_000 && expanded % 16_384 == 0);
    }
}
