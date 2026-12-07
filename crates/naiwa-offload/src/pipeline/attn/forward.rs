//! Linear sparse-KV attention offload pipeline entrypoint (`forward`).

use candle_core::{DType, Device, Result, Tensor};
use naiwa_attn::qwen4_exp as kernels;
use naiwa_attn::PagedAttnMeta;

use super::cache::KvOffloadCache;
use super::stages::{PostStep, PrepareWrite, PreparedKvStep, StageMiss, StagedMissBatch};

const DECODE_FAST_MAX_TOKENS: usize = 8;
const PREFILL_TILE_TOKENS: usize = 32;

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

struct TileRunner<'a> {
    cache: &'a KvOffloadCache,
    req: &'a AttnOffloadRequest<'a>,
    prep: &'a PreparedKvStep,
    hit_stride: usize,
    max_items_hit: usize,
    max_items_miss: usize,
}

impl<'a> TileRunner<'a> {
    fn new(cache: &'a KvOffloadCache, req: &'a AttnOffloadRequest<'a>, prep: &'a PreparedKvStep) -> Self {
        let hit_stride = if req.dense_mode {
            (req.meta.max_context_len / req.shape.ratio).max(1).min(req.shape.topk)
        } else {
            req.shape.topk
        };
        Self {
            cache, req, prep, hit_stride,
            max_items_hit: hit_stride * req.shape.ratio + req.shape.ratio - 1,
            max_items_miss: hit_stride * req.shape.ratio,
        }
    }

    fn partition(&self, tok_offset: usize, tile_tokens: usize) -> Result<(u32, kernels::QsaPartitionOutput)> {
        let target_seq = self.cache.lock_inner().alloc_doorbell_seq();
        let part = kernels::qsa_partition_hits_misses(kernels::QsaPartitionArgs {
            selected: self.req.selected, n_selected: self.req.n_selected, gpu_slot_of: &self.prep.gpu_slot_of,
            layout: self.req.layout, paged: &self.req.paged, shape: &self.req.shape,
            dense_mode: self.req.dense_mode, hit_stride: self.hit_stride,
            max_stage_pages: self.prep.max_stage_pages, tok_offset, tile_tokens,
            doorbell_hdr_dev: self.prep.doorbell_hdr_dev, doorbell_pages_dev: self.prep.doorbell_pages_dev, target_seq,
        })?;
        Ok((target_seq, part))
    }

    fn partial_attn(
        &self, q: &Tensor, kv_pool: &Tensor, slot_list: &Tensor, n_list: &Tensor,
        gpu_slot_of: Option<&Tensor>, tok_offset: usize, tile_tokens: usize, include_tail: bool,
    ) -> Result<kernels::QsaPartialOutput> {
        kernels::qsa_attention_partial(kernels::QsaPartialAttnArgs {
            q, kv_pool, layout: self.req.layout, paged: &self.req.paged, slot_list, n_list, gpu_slot_of,
            slot_stride: self.hit_stride, ratio: self.req.shape.ratio, n_kv_heads: self.req.num_kv_heads,
            tok_offset, tile_tokens, include_tail,
            max_items_hint: if include_tail { self.max_items_hit } else { self.max_items_miss },
            scale: self.req.softmax_scale,
        })
    }

    fn hits_attn(&self, q: &Tensor, part: &kernels::QsaPartitionOutput, off: usize, len: usize) -> Result<kernels::QsaPartialOutput> {
        self.partial_attn(q, &self.prep.gpu_pool, &part.hit_slots, &part.n_hits, Some(&self.prep.gpu_slot_of), off, len, true)
    }

    fn merge_tile(
        &self, q: &Tensor, part: &kernels::QsaPartitionOutput, hits: &kernels::QsaPartialOutput,
        staged: &StagedMissBatch, off: usize, len: usize, y: &Tensor,
    ) -> Result<()> {
        let misses = (staged.n_unique > 0)
            .then(|| self.partial_attn(q, &staged.kv_stage, &part.miss_stage_idx, &part.n_misses, None, off, len, false))
            .transpose()?;
        kernels::qsa_merge_lse(hits, misses.as_ref(), y, off * self.req.num_heads, len * self.req.num_heads)
    }

    fn run_tiles(&self, q: &Tensor, start: usize, count: usize, tile_size: usize, y: &Tensor) -> Result<()> {
        let (mut off, end) = (start, start + count);
        while off < end {
            let len = tile_size.min(end - off);
            let (seq, part) = self.partition(off, len)?;
            let hits = self.hits_attn(q, &part, off, len)?;
            let staged = StageMiss::submit(&mut self.cache.lock_inner(), self.req.layer_idx, seq, false)?;
            if staged.overflow {
                if len <= 1 {
                    candle_core::bail!("kv-offload: single-token QSA tile overflowed max_stage_pages={}", self.prep.max_stage_pages);
                }
                let next = if len > DECODE_FAST_MAX_TOKENS { DECODE_FAST_MAX_TOKENS } else { 1 };
                self.run_tiles(q, off, len, next, y)?;
            } else {
                self.merge_tile(q, &part, &hits, &staged, off, len, y)?;
                if staged.n_unique > 0 {
                    StageMiss::fence_tile_read(&self.cache.lock_inner())?;
                }
            }
            off += len;
        }
        Ok(())
    }
}

pub fn forward<C>(
    cache: &KvOffloadCache,
    req: &AttnOffloadRequest<'_>,
    project_qkv: impl FnOnce() -> Result<(Tensor, Tensor, Tensor, C)>,
) -> Result<(Tensor, C)> {
    let prep = PrepareWrite::submit(&mut cache.lock_inner(), req.layer_idx, req.meta)?;
    if prep.all_resident {
        let (q_tok, k_tok, v_tok, carry) = project_qkv()?;
        unsafe { kernels::kv_write_paged4_raw(&k_tok, &v_tok, prep.write_slots_4_dev, &prep.gpu_pool)? };
        let max_items_hint = if req.dense_mode {
            req.meta.max_context_len.max(1)
        } else {
            req.shape.topk * req.shape.ratio + req.shape.ratio - 1
        };
        let y_tok = kernels::qsa_attention_resident(kernels::QsaResidentAttnArgs {
            q: &q_tok,
            kv_pool: &prep.gpu_pool,
            layout: req.layout,
            paged: &req.paged,
            selected: req.selected,
            n_selected: req.n_selected,
            gpu_slot_of: &prep.gpu_slot_of,
            topk: req.shape.topk,
            ratio: req.shape.ratio,
            n_kv_heads: req.num_kv_heads,
            max_items_hint,
            scale: req.softmax_scale,
        })?;
        let approx_blocks = if req.dense_mode {
            req.meta.max_context_len / req.shape.ratio
        } else {
            req.shape.topk.min(req.meta.max_context_len / req.shape.ratio)
        };
        cache
            .stats()
            .hits
            .fetch_add((req.n_tokens * approx_blocks) as u64, std::sync::atomic::Ordering::Relaxed);
        PostStep::submit(&mut cache.lock_inner(), req.layer_idx, &prep.completed_pages, &[], false)?;
        return Ok((y_tok, carry));
    }

    let runner = TileRunner::new(cache, req, &prep);
    let early = (req.n_tokens <= DECODE_FAST_MAX_TOKENS)
        .then(|| runner.partition(0, req.n_tokens))
        .transpose()?;

    let (q_tok, k_tok, v_tok, carry) = project_qkv()?;
    unsafe { kernels::kv_write_paged4_raw(&k_tok, &v_tok, prep.write_slots_4_dev, &prep.gpu_pool)? };
    let y_tok = kernels::empty_cuda(&[req.n_tokens, req.num_heads, req.head_dim], req.dtype, req.device)?;

    let (miss_ids, promote) = if let Some((seq, part)) = early {
        let hits = runner.hits_attn(&q_tok, &part, 0, req.n_tokens)?;
        let staged = StageMiss::submit(&mut cache.lock_inner(), req.layer_idx, seq, true)?;
        if staged.overflow {
            runner.run_tiles(&q_tok, 0, req.n_tokens, 1, &y_tok)?;
            (Vec::new(), false)
        } else {
            runner.merge_tile(&q_tok, &part, &hits, &staged, 0, req.n_tokens, &y_tok)?;
            (staged.unique_page_ids, true)
        }
    } else {
        runner.run_tiles(&q_tok, 0, req.n_tokens, PREFILL_TILE_TOKENS, &y_tok)?;
        (Vec::new(), false)
    };
    PostStep::submit(&mut cache.lock_inner(), req.layer_idx, &prep.completed_pages, &miss_ids, promote)?;
    Ok((y_tok, carry))
}
