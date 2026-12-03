//! Linear sparse-KV attention offload pipeline entrypoint, mirroring
//! [`crate::pipeline::moe::decode::forward`].
//!
//! Orchestrates [`super::stages`] (`PrepareWrite` → `StageMiss` → `PostStep`) across two regimes:
//! - **Decode / MTP verify (`n_tokens <= 4`)**: fires `qsa_partition_hits_misses` + mapped
//!   doorbell *before* invoking `project_qkv`, overlapping PCIe H2D miss staging with the full
//!   Q/K/V projection + RoPE + KV write + GPU-resident hit-attention compute window.
//! - **Prefill / larger batches (`n_tokens > 4`)**: runs `project_qkv` + KV write once, then
//!   executes 32-token tiles (auto-splitting `32 -> 4 -> 1` on staging overflow) with tile-level
//!   read fencing.

use candle_core::{DType, Device, Result, Tensor};
use naiwa_attn::qwen4_exp as kernels;
use naiwa_attn::PagedAttnMeta;

use super::cache::KvOffloadCache;
use super::stages::PreparedKvStep;

/// Threshold (inclusive) for the single-tile overlapped decode/verify fast path.
const DECODE_FAST_MAX_TOKENS: usize = 4;
/// Default tile size for prefill / large-batch offloaded attention.
const PREFILL_TILE_TOKENS: usize = 32;

/// Model-agnostic geometry and step metadata for [`forward`].
pub struct AttnOffloadRequest<'a> {
    pub layer_idx: usize,
    pub meta: &'a PagedAttnMeta,
    pub layout: &'a kernels::TokenLayout,
    pub paged: kernels::PagedView<'a>,
    pub shape: kernels::QsaShape,
    pub selected: Option<&'a Tensor>,
    pub n_selected: Option<&'a Tensor>,
    pub dense_mode: bool,
    pub n_tokens: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub softmax_scale: f32,
    pub dtype: DType,
    pub device: &'a Device,
}

struct StepBounds {
    hit_stride: usize,
    max_items_hit: usize,
    max_items_miss: usize,
}

impl StepBounds {
    fn from_req(req: &AttnOffloadRequest<'_>) -> Self {
        let hit_stride = if req.dense_mode {
            (req.meta.max_context_len / req.shape.ratio)
                .max(1)
                .min(req.shape.topk)
        } else {
            req.shape.topk
        };
        let max_items_hit = hit_stride * req.shape.ratio + req.shape.ratio - 1;
        let max_items_miss = hit_stride * req.shape.ratio;
        Self {
            hit_stride,
            max_items_hit,
            max_items_miss,
        }
    }
}

/// Run one host-offloaded sparse KV attention layer step.
///
/// `project_qkv` produces `(q_tok, k_tok, v_tok, carry)` where `carry` is returned untouched
/// alongside the merged attention output `[n_tokens, num_heads, head_dim]` (letting callers carry
/// model-specific state such as Qwen4-Exp's `q_gate` across the pipeline without duplicating
/// Q/K/V projection code between decode and prefill paths).
pub fn forward<C>(
    cache: &KvOffloadCache,
    req: &AttnOffloadRequest<'_>,
    project_qkv: impl FnOnce() -> Result<(Tensor, Tensor, Tensor, C)>,
) -> Result<(Tensor, C)> {
    // 1) Stage 1: prepare resident GPU write slots, pin sinks/tail, and flush page-table patches.
    let prep = cache.prepare_write(req.layer_idx, req.meta)?;
    let bounds = StepBounds::from_req(req);

    if req.n_tokens <= DECODE_FAST_MAX_TOKENS {
        forward_decode(cache, req, &prep, &bounds, project_qkv)
    } else {
        forward_prefill(cache, req, &prep, &bounds, project_qkv)
    }
}

/// Overlapped decode / MTP verify fast path (`n_tokens <= 4`).
fn forward_decode<C>(
    cache: &KvOffloadCache,
    req: &AttnOffloadRequest<'_>,
    prep: &PreparedKvStep,
    bounds: &StepBounds,
    project_qkv: impl FnOnce() -> Result<(Tensor, Tensor, Tensor, C)>,
) -> Result<(Tensor, C)> {
    // Fire partition + mapped doorbell BEFORE Q/K/V projections so the GPU compute window hides
    // PCIe H2D miss staging.
    let target_seq = cache.next_doorbell_seq();
    let part = kernels::qsa_partition_hits_misses(kernels::QsaPartitionArgs {
        selected: req.selected,
        n_selected: req.n_selected,
        gpu_slot_of: &prep.gpu_slot_of,
        layout: req.layout,
        paged: &req.paged,
        shape: &req.shape,
        dense_mode: req.dense_mode,
        hit_stride: bounds.hit_stride,
        max_stage_pages: prep.max_stage_pages,
        tok_offset: 0,
        tile_tokens: req.n_tokens,
        doorbell_hdr_dev: prep.doorbell_hdr_dev,
        doorbell_pages_dev: prep.doorbell_pages_dev,
        target_seq,
    })?;

    let (q_tok, k_tok, v_tok, carry) = project_qkv()?;

    unsafe {
        kernels::kv_write_paged4_raw(&k_tok, &v_tok, prep.write_slots_4_dev, &prep.gpu_pool)?;
    }

    let hits_out = kernels::qsa_attention_partial(kernels::QsaPartialAttnArgs {
        q: &q_tok,
        kv_pool: &prep.gpu_pool,
        layout: req.layout,
        paged: &req.paged,
        slot_list: &part.hit_slots,
        n_list: &part.n_hits,
        gpu_slot_of: Some(&prep.gpu_slot_of),
        slot_stride: bounds.hit_stride,
        ratio: req.shape.ratio,
        n_kv_heads: req.num_kv_heads,
        tok_offset: 0,
        tile_tokens: req.n_tokens,
        include_tail: true,
        max_items_hint: bounds.max_items_hit,
        scale: req.softmax_scale,
    })?;

    // 2) Stage 2: wait on doorbell & fire 1x async H2D DMA on copy_stream in parallel with compute.
    let staged = cache.stream_misses_and_stage(req.layer_idx, target_seq)?;
    let y_tok =
        kernels::empty_cuda(&[req.n_tokens, req.num_heads, req.head_dim], req.dtype, req.device)?;

    if staged.overflow {
        // Fallback if a custom small `max_stage_pages` overflowed: 1 token per tile.
        run_tiles(cache, req, &q_tok, prep, bounds, 0, req.n_tokens, 1, &y_tok)?;
        // 3) Stage 3: post-attention D2H mirroring (skip promotions after overflow split).
        cache.post_attention(req.layer_idx, &prep.completed_pages, &[], false)?;
    } else {
        let misses_out = if staged.n_unique > 0 {
            Some(kernels::qsa_attention_partial(kernels::QsaPartialAttnArgs {
                q: &q_tok,
                kv_pool: &staged.kv_stage,
                layout: req.layout,
                paged: &req.paged,
                slot_list: &part.miss_stage_idx,
                n_list: &part.n_misses,
                gpu_slot_of: None,
                slot_stride: bounds.hit_stride,
                ratio: req.shape.ratio,
                n_kv_heads: req.num_kv_heads,
                tok_offset: 0,
                tile_tokens: req.n_tokens,
                include_tail: false,
                max_items_hint: bounds.max_items_miss,
                scale: req.softmax_scale,
            })?)
        } else {
            None
        };
        kernels::qsa_merge_lse(
            &hits_out,
            misses_out.as_ref(),
            &y_tok,
            0,
            req.n_tokens * req.num_heads,
        )?;
        // 3) Stage 3: fence compute->copy, schedule async 2-hit D2D promotions & D2H mirrors.
        cache.post_attention(
            req.layer_idx,
            &prep.completed_pages,
            &staged.unique_page_ids,
            true,
        )?;
    }

    Ok((y_tok, carry))
}

/// Tiled prefill / large-batch path (`n_tokens > 4`).
fn forward_prefill<C>(
    cache: &KvOffloadCache,
    req: &AttnOffloadRequest<'_>,
    prep: &PreparedKvStep,
    bounds: &StepBounds,
    project_qkv: impl FnOnce() -> Result<(Tensor, Tensor, Tensor, C)>,
) -> Result<(Tensor, C)> {
    let (q_tok, k_tok, v_tok, carry) = project_qkv()?;

    unsafe {
        kernels::kv_write_paged4_raw(&k_tok, &v_tok, prep.write_slots_4_dev, &prep.gpu_pool)?;
    }

    let y_tok =
        kernels::empty_cuda(&[req.n_tokens, req.num_heads, req.head_dim], req.dtype, req.device)?;
    run_tiles(
        cache,
        req,
        &q_tok,
        prep,
        bounds,
        0,
        req.n_tokens,
        PREFILL_TILE_TOKENS,
        &y_tok,
    )?;
    cache.post_attention(req.layer_idx, &prep.completed_pages, &[], false)?;

    Ok((y_tok, carry))
}

#[allow(clippy::too_many_arguments)]
fn run_tiles(
    cache: &KvOffloadCache,
    req: &AttnOffloadRequest<'_>,
    q_tok: &Tensor,
    prep: &PreparedKvStep,
    bounds: &StepBounds,
    start_tok: usize,
    count: usize,
    tile_size: usize,
    y_tok: &Tensor,
) -> Result<()> {
    let mut offset = start_tok;
    let end = start_tok + count;
    while offset < end {
        let tile_len = tile_size.min(end - offset);
        let target_seq = cache.next_doorbell_seq();
        let part = kernels::qsa_partition_hits_misses(kernels::QsaPartitionArgs {
            selected: req.selected,
            n_selected: req.n_selected,
            gpu_slot_of: &prep.gpu_slot_of,
            layout: req.layout,
            paged: &req.paged,
            shape: &req.shape,
            dense_mode: req.dense_mode,
            hit_stride: bounds.hit_stride,
            max_stage_pages: prep.max_stage_pages,
            tok_offset: offset,
            tile_tokens: tile_len,
            doorbell_hdr_dev: prep.doorbell_hdr_dev,
            doorbell_pages_dev: prep.doorbell_pages_dev,
            target_seq,
        })?;
        let hits_out = kernels::qsa_attention_partial(kernels::QsaPartialAttnArgs {
            q: q_tok,
            kv_pool: &prep.gpu_pool,
            layout: req.layout,
            paged: &req.paged,
            slot_list: &part.hit_slots,
            n_list: &part.n_hits,
            gpu_slot_of: Some(&prep.gpu_slot_of),
            slot_stride: bounds.hit_stride,
            ratio: req.shape.ratio,
            n_kv_heads: req.num_kv_heads,
            tok_offset: offset,
            tile_tokens: tile_len,
            include_tail: true,
            max_items_hint: bounds.max_items_hit,
            scale: req.softmax_scale,
        })?;
        let staged = cache.stream_misses_and_stage(req.layer_idx, target_seq)?;
        if staged.overflow {
            if tile_len <= 1 {
                candle_core::bail!(
                    "kv-offload: single-token QSA tile overflowed max_stage_pages={}",
                    prep.max_stage_pages
                );
            }
            let next_tile = if tile_len > DECODE_FAST_MAX_TOKENS {
                DECODE_FAST_MAX_TOKENS
            } else {
                1
            };
            run_tiles(cache, req, q_tok, prep, bounds, offset, tile_len, next_tile, y_tok)?;
        } else {
            let misses_out = if staged.n_unique > 0 {
                Some(kernels::qsa_attention_partial(kernels::QsaPartialAttnArgs {
                    q: q_tok,
                    kv_pool: &staged.kv_stage,
                    layout: req.layout,
                    paged: &req.paged,
                    slot_list: &part.miss_stage_idx,
                    n_list: &part.n_misses,
                    gpu_slot_of: None,
                    slot_stride: bounds.hit_stride,
                    ratio: req.shape.ratio,
                    n_kv_heads: req.num_kv_heads,
                    tok_offset: offset,
                    tile_tokens: tile_len,
                    include_tail: false,
                    max_items_hint: bounds.max_items_miss,
                    scale: req.softmax_scale,
                })?)
            } else {
                None
            };
            kernels::qsa_merge_lse(
                &hits_out,
                misses_out.as_ref(),
                y_tok,
                offset * req.num_heads,
                tile_len * req.num_heads,
            )?;
            if staged.n_unique > 0 {
                cache.fence_tile_stage_read()?;
            }
        }
        offset += tile_len;
    }
    Ok(())
}
