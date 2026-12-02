//! Block-sparse QSA (Query-Selected Attention) layer for Qwen3.8-Flash-Next, supporting both
//! resident paged KV caches and host-RAM sparse KV offloading (`--kv-offload`) with parallel
//! GPU-resident compute + staged PCIe streaming.

use std::sync::{Arc, Mutex};

#[cfg(feature = "cuda")]
use candle_core::{DType, Device};
use candle_core::{Result, Tensor, D};
use naiwa_attn::{PagedAttention, PagedAttnMeta, RotaryEmbedding};
use naiwa_quant::QLinear;

use crate::kv_offload::KvOffloadCache;
use crate::qwen4_exp::config::QsaConfig;

/// Per-token aux cache row width: `[indexer_key | cos | sin]`.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn aux_dim(qsa: &QsaConfig, half_rot: usize) -> usize {
    qsa.head_dim + 2 * half_rot
}

/// Execution mode for QSA layers decided once per step on the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum QsaMode {
    /// Every query sees <= budget + ratio - 1 tokens; dense attention keeps them all.
    Dense,
    /// Block-sparse attention; `max_blocks` bounds complete blocks for any query.
    Sparse { max_blocks: usize },
}

impl QsaMode {
    pub(crate) fn for_max_kv_len(qsa: &QsaConfig, max_kv_len: usize) -> Self {
        if max_kv_len <= qsa.max_selected_tokens() {
            Self::Dense
        } else {
            Self::Sparse {
                max_blocks: max_kv_len / qsa.compress_ratio,
            }
        }
    }
}

/// Backing KV storage passed into [`QsaAttention::forward`].
pub(crate) enum KvBackend<'a> {
    /// Standard GPU-resident paged `(key_cache, value_cache)` tensors.
    Standard(&'a (Tensor, Tensor)),
    /// Host-RAM sparse KV offload manager with fixed GPU resident pool + staged PCIe streaming.
    Offloaded {
        #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
        cache: &'a KvOffloadCache,
        #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
        layer_idx: usize,
        #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
        block_size: usize,
    },
}

/// Per-step QSA state shared across all full-attention layers.
pub(crate) struct QsaStep<'a> {
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub mode: QsaMode,
    #[cfg(feature = "cuda")]
    pub layout: Option<&'a naiwa_attn::qwen4_exp::TokenLayout>,
    /// Optional `[n_seqs]` I32 CUDA tensor of sequence cache slot IDs for O(1) `aux_ring`.
    #[cfg(feature = "cuda")]
    pub cache_slots_dev: Option<&'a Tensor>,
    /// Total sequence slot capacity (`HybridCache::max_seqs()`).
    #[cfg(feature = "cuda")]
    pub max_seqs: usize,
    #[cfg(not(feature = "cuda"))]
    pub _marker: std::marker::PhantomData<&'a ()>,
}

#[derive(Clone)]
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
struct QsaAuxCache {
    /// O(1) per-sequence ring `[max_seqs * QSA_AUX_RING_LEN, aux_dim]`.
    aux_ring: Tensor,
    /// Compressed 4-token block keys `[bk_cap_pages, qsa.head_dim]` (grown dynamically when offloaded).
    block_keys: Tensor,
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) struct QsaAttention {
    pub(crate) q_proj: QLinear,
    pub(crate) k_proj: QLinear,
    pub(crate) v_proj: QLinear,
    pub(crate) o_proj: QLinear,
    /// Already-shifted `(1 + w)` weights in model dtype `[head_dim]`.
    pub(crate) q_norm_weight: Tensor,
    pub(crate) k_norm_weight: Tensor,
    /// Separate GGUF indexer projections (`indexer.q_proj` and `indexer.k_proj`), avoiding concat overhead.
    pub(crate) index_q_proj: QLinear,
    pub(crate) index_k_proj: QLinear,
    /// Already-shifted `(1 + w)` weight in model dtype `[qsa.head_dim]`.
    pub(crate) index_q_norm_weight: Tensor,
    /// Already-shifted `(1 + w)` weight in F32 `[qsa.head_dim]` for fused `qsa_finalize`.
    pub(crate) index_k_norm_f32: Tensor,
    pub(crate) num_heads: usize,
    pub(crate) num_kv_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) half_rot: usize,
    pub(crate) qsa: QsaConfig,
    pub(crate) rotary_emb: Arc<RotaryEmbedding>,
    pub(crate) paged_attn: PagedAttention,
    pub(crate) eps: f64,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    aux_cache: Mutex<Option<QsaAuxCache>>,
}

impl QsaAttention {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        q_proj: QLinear,
        k_proj: QLinear,
        v_proj: QLinear,
        o_proj: QLinear,
        q_norm_weight: Tensor,
        k_norm_weight: Tensor,
        index_q_proj: QLinear,
        index_k_proj: QLinear,
        index_q_norm_weight: Tensor,
        index_k_norm_f32: Tensor,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        half_rot: usize,
        qsa: QsaConfig,
        rotary_emb: Arc<RotaryEmbedding>,
        eps: f64,
    ) -> Self {
        let softmax_scale = 1.0f32 / (head_dim as f32).sqrt();
        Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm_weight,
            k_norm_weight,
            index_q_proj,
            index_k_proj,
            index_q_norm_weight,
            index_k_norm_f32,
            num_heads,
            num_kv_heads,
            head_dim,
            half_rot,
            qsa,
            rotary_emb,
            paged_attn: PagedAttention::new(num_heads, num_kv_heads, head_dim, softmax_scale),
            eps,
            aux_cache: Mutex::new(None),
        }
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn warm_aux_cache(
        &self,
        initial_pages: usize,
        max_seqs: usize,
        dtype: DType,
        device: &Device,
        dynamic_grow: bool,
    ) -> Result<()> {
        if device.is_cuda() {
            let _ = self.aux_cache_for(initial_pages, max_seqs, dtype, device, dynamic_grow)?;
        }
        Ok(())
    }

    /// Snapshot O(1) `aux_ring` for `slot` and `block_keys` for `block_table` into host RAM.
    pub(crate) fn snapshot_aux_blocks(
        &self,
        slot: usize,
        block_table: &[u32],
        block_size: usize,
    ) -> Result<Option<(Tensor, Tensor)>> {
        #[cfg(feature = "cuda")]
        {
            use naiwa_attn::qwen4_exp::QSA_AUX_RING_LEN;

            let guard = self.aux_cache.lock().expect("QSA aux cache poisoned");
            let Some(aux) = guard.as_ref() else {
                return Ok(None);
            };
            if block_table.is_empty() {
                return Ok(None);
            }
            let ratio = self.qsa.compress_ratio;
            let bk_per_blk = block_size / ratio;
            let raw_cpu = aux
                .aux_ring
                .narrow(0, slot * QSA_AUX_RING_LEN, QSA_AUX_RING_LEN)?
                .to_device(&Device::Cpu)?;
            let bk_cpu = if block_table.len() == 1 {
                let b = block_table[0] as usize;
                aux.block_keys
                    .narrow(0, b * bk_per_blk, bk_per_blk)?
                    .to_device(&Device::Cpu)?
            } else if block_table.windows(2).all(|w| w[1] == w[0] + 1) {
                let start_b = block_table[0] as usize;
                aux.block_keys
                    .narrow(0, start_b * bk_per_blk, block_table.len() * bk_per_blk)?
                    .to_device(&Device::Cpu)?
            } else {
                // Gather all blocks on GPU in 1 launch, then 1 single D2H copy (instead of N sync D2H calls!).
                let dev = aux.block_keys.device();
                let cap_blocks = aux.block_keys.dim(0)? / bk_per_blk;
                let idx = Tensor::from_slice(block_table, (block_table.len(),), dev)?;
                aux.block_keys
                    .narrow(0, 0, cap_blocks * bk_per_blk)?
                    .reshape((cap_blocks, bk_per_blk, self.qsa.head_dim))?
                    .index_select(&idx, 0)?
                    .reshape((block_table.len() * bk_per_blk, self.qsa.head_dim))?
                    .to_device(&Device::Cpu)?
            };
            Ok(Some((raw_cpu, bk_cpu)))
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (slot, block_table, block_size);
            Ok(None)
        }
    }

    /// Restore host-RAM O(1) `aux_ring` for `slot` and `block_keys` into `block_table` on device.
    pub(crate) fn restore_aux_blocks(
        &self,
        slot: usize,
        block_table: &[u32],
        block_size: usize,
        raw_cpu: &Tensor,
        bk_cpu: &Tensor,
    ) -> Result<()> {
        #[cfg(feature = "cuda")]
        {
            use naiwa_attn::qwen4_exp::QSA_AUX_RING_LEN;

            let ratio = self.qsa.compress_ratio;
            let bk_per_blk = block_size / ratio;
            let max_blk = block_table.iter().copied().max().unwrap_or(0) as usize;
            let needed_pages = (max_blk + 1) * bk_per_blk;

            // Ensure aux_cache exists and has sufficient capacity for destination blocks.
            let aux = {
                let guard = self.aux_cache.lock().expect("QSA aux cache poisoned");
                let Some(existing) = guard.as_ref() else {
                    return Ok(());
                };
                let dev = existing.aux_ring.device().clone();
                let dtype = existing.aux_ring.dtype();
                let cur_seqs = existing.aux_ring.dim(0)? / QSA_AUX_RING_LEN;
                drop(guard);
                self.aux_cache_for(needed_pages, cur_seqs.max(slot + 1), dtype, &dev, true)?
            };
            let dev = aux.aux_ring.device();
            let raw_dev = raw_cpu.to_device(dev)?;
            let bk_dev = bk_cpu.to_device(dev)?;
            aux.aux_ring
                .slice_set(&raw_dev, 0, slot * QSA_AUX_RING_LEN)?;
            for (i, &blk) in block_table.iter().enumerate() {
                let b = blk as usize;
                aux.block_keys.slice_set(
                    &bk_dev.narrow(0, i * bk_per_blk, bk_per_blk)?,
                    0,
                    b * bk_per_blk,
                )?;
            }
            Ok(())
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (slot, block_table, block_size, raw_cpu, bk_cpu);
            Ok(())
        }
    }

    #[cfg(feature = "cuda")]
    fn aux_cache_for(
        &self,
        needed_pages: usize,
        max_seqs: usize,
        dtype: DType,
        device: &Device,
        dynamic_grow: bool,
    ) -> Result<QsaAuxCache> {
        use naiwa_attn::qwen4_exp::QSA_AUX_RING_LEN;

        let ring_rows = max_seqs.max(1) * QSA_AUX_RING_LEN;
        let width = aux_dim(&self.qsa, self.half_rot);
        let mut guard = self.aux_cache.lock().expect("QSA aux cache poisoned");

        if let Some(existing) = guard.as_ref() {
            let same_dev = existing.aux_ring.device().same_device(device);
            let ring_ok = existing.aux_ring.dim(0)? >= ring_rows;
            let bk_ok = existing.block_keys.dim(0)? >= needed_pages;
            if same_dev && ring_ok && bk_ok {
                return Ok(existing.clone());
            }
            if same_dev {
                let aux_ring = if ring_ok {
                    existing.aux_ring.clone()
                } else {
                    let new_r = Tensor::zeros((ring_rows, width), dtype, device)?;
                    new_r.slice_set(&existing.aux_ring, 0, 0)?;
                    new_r
                };
                let block_keys = if bk_ok {
                    existing.block_keys.clone()
                } else {
                    let old_cap = existing.block_keys.dim(0)?;
                    let new_cap = if dynamic_grow {
                        (old_cap * 2).max(needed_pages).next_multiple_of(1024)
                    } else {
                        needed_pages
                    };
                    let new_bk = Tensor::zeros((new_cap, self.qsa.head_dim), dtype, device)?;
                    new_bk.slice_set(&existing.block_keys, 0, 0)?;
                    new_bk
                };
                let updated = QsaAuxCache {
                    aux_ring,
                    block_keys,
                };
                *guard = Some(updated.clone());
                return Ok(updated);
            }
        }

        let bk_cap = if dynamic_grow {
            needed_pages.max(1024).next_multiple_of(1024)
        } else {
            needed_pages.max(1)
        };
        let cache = QsaAuxCache {
            aux_ring: Tensor::zeros((ring_rows, width), dtype, device)?,
            block_keys: Tensor::zeros((bk_cap, self.qsa.head_dim), dtype, device)?,
        };
        *guard = Some(cache.clone());
        Ok(cache)
    }

    /// Forward pass for `[b_sz, seq_len, hidden]` using either standard GPU paged KV caches
    /// or host-RAM sparse KV offloading.
    pub(crate) fn forward(
        &self,
        x: &Tensor,
        cos_sin: &(Tensor, Tensor),
        backend: KvBackend<'_>,
        meta: &PagedAttnMeta,
        step: &QsaStep<'_>,
    ) -> Result<Tensor> {
        let (b_sz, seq_len, _) = x.dims3()?;
        let n_tokens = b_sz * seq_len;

        #[cfg(feature = "cuda")]
        if x.device().is_cuda() && matches!(x.dtype(), DType::BF16 | DType::F16) {
            return match backend {
                KvBackend::Standard((key_cache, value_cache)) => self.forward_standard_cuda(
                    x,
                    cos_sin,
                    key_cache,
                    value_cache,
                    meta,
                    step,
                    b_sz,
                    seq_len,
                    n_tokens,
                ),
                KvBackend::Offloaded {
                    cache,
                    layer_idx,
                    block_size,
                } => self.forward_offloaded_cuda(
                    x,
                    cos_sin,
                    cache,
                    layer_idx,
                    block_size,
                    meta,
                    step,
                    b_sz,
                    seq_len,
                    n_tokens,
                ),
            };
        }

        #[cfg(not(feature = "cuda"))]
        let _ = step;

        let (key_cache, value_cache) = match backend {
            KvBackend::Standard(kv) => kv,
            KvBackend::Offloaded { .. } => {
                candle_core::bail!("`--kv-offload` requires CUDA BF16/F16 execution")
            }
        };

        // Generic / CPU fallback
        let q_gate = self.q_proj.forward(x)?.reshape((
            b_sz,
            seq_len,
            self.num_heads,
            self.head_dim * 2,
        ))?;
        let k_raw = self
            .k_proj
            .forward(x)?
            .reshape((b_sz, seq_len, self.num_kv_heads, self.head_dim))?;
        let v_tok = self
            .v_proj
            .forward(x)?
            .contiguous()?
            .reshape((n_tokens, self.num_kv_heads, self.head_dim))?;

        let q = q_gate.narrow(D::Minus1, 0, self.head_dim)?;
        let gate = q_gate
            .narrow(D::Minus1, self.head_dim, self.head_dim)?
            .reshape((b_sz, seq_len, self.num_heads * self.head_dim))?;

        let (q, k) = self.rotary_emb.forward_qk_norm(
            cos_sin,
            &q.transpose(1, 2)?,
            &k_raw.transpose(1, 2)?,
            &self.q_norm_weight,
            &self.k_norm_weight,
            self.eps,
            self.eps,
        )?;
        let q_tok = q
            .transpose(1, 2)?
            .contiguous()?
            .reshape((n_tokens, self.num_heads, self.head_dim))?;
        let k_tok = k
            .transpose(1, 2)?
            .contiguous()?
            .reshape((n_tokens, self.num_kv_heads, self.head_dim))?;

        let y_tok = self
            .paged_attn
            .forward(&q_tok, &k_tok, &v_tok, key_cache, value_cache, meta)?;

        let y = y_tok.reshape((b_sz, seq_len, self.num_heads * self.head_dim))?;
        let gate = candle_nn::ops::sigmoid(&gate.to_dtype(y.dtype())?)?;
        self.o_proj.forward(&y.broadcast_mul(&gate)?)
    }

    /// Standard GPU-resident paged KV path with Phase-1 O(1) `aux_ring` and early `index_q` ordering.
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn forward_standard_cuda(
        &self,
        x: &Tensor,
        cos_sin: &(Tensor, Tensor),
        key_cache: &Tensor,
        value_cache: &Tensor,
        meta: &PagedAttnMeta,
        step: &QsaStep<'_>,
        b_sz: usize,
        seq_len: usize,
        n_tokens: usize,
    ) -> Result<Tensor> {
        use naiwa_attn::qwen4_exp as kernels;

        let layout = step
            .layout
            .ok_or_else(|| candle_core::Error::msg("QSA requires a CUDA TokenLayout"))?;
        let block_size = value_cache.dim(3)?;
        if !block_size.is_multiple_of(self.qsa.compress_ratio) {
            candle_core::bail!(
                "QSA paged block_size {block_size} must be divisible by compress_ratio {}",
                self.qsa.compress_ratio
            );
        }
        let kv_lens = match &layout.kv_lens {
            Some(l) => l.clone(),
            None => meta.context_lens.clone(),
        };
        let paged = kernels::PagedView {
            block_tables: &meta.block_tables,
            kv_lens: &kv_lens,
            block_size,
        };
        let shape = kernels::QsaShape {
            ratio: self.qsa.compress_ratio,
            topk: self.qsa.block_topk(),
            half_rot: self.half_rot,
            n_index_heads: self.qsa.n_heads,
        };

        let cos_flat = cos_sin.0.reshape((n_tokens, self.half_rot))?;
        let sin_flat = cos_sin.1.reshape((n_tokens, self.half_rot))?;

        let total_pages = key_cache.dim(0)? * block_size / self.qsa.compress_ratio;
        let aux = self.aux_cache_for(total_pages, step.max_seqs, x.dtype(), x.device(), false)?;

        // Phase 1: run indexer key finalize + ring write and (when Sparse) index_q + select FIRST!
        let raw_key = self.index_k_proj.forward(x)?;
        kernels::qsa_finalize_and_write_ring(kernels::QsaFinalizeRingArgs {
            raw_key: &raw_key.reshape((n_tokens, self.qsa.head_dim))?,
            cos: &cos_flat,
            sin: &sin_flat,
            cache_slots: step.cache_slots_dev,
            aux_ring: &aux.aux_ring,
            block_keys: &aux.block_keys,
            layout,
            paged: &paged,
            norm_weight: &self.index_k_norm_f32,
            shape: &shape,
            ring_len: kernels::QSA_AUX_RING_LEN,
            eps: self.eps,
        })?;

        let sparse_sel = match step.mode {
            QsaMode::Dense => None,
            QsaMode::Sparse { max_blocks } => {
                let iq_raw = self.index_q_proj.forward(x)?;
                let iq = kernels::qk_norm_rope(
                    &iq_raw,
                    &self.index_q_norm_weight,
                    &cos_flat,
                    &sin_flat,
                    n_tokens,
                    self.qsa.n_heads,
                    self.qsa.head_dim,
                    self.qsa.head_dim,
                    self.half_rot,
                    self.eps,
                )?;
                Some(kernels::qsa_select(
                    &iq,
                    &aux.block_keys,
                    layout,
                    &paged,
                    &shape,
                    max_blocks,
                )?)
            }
        };

        // Q/K/V projections + fused QK-norm + partial NeoX RoPE
        let q_gate = self.q_proj.forward(x)?.reshape((
            b_sz,
            seq_len,
            self.num_heads,
            self.head_dim * 2,
        ))?;
        let k_raw = self
            .k_proj
            .forward(x)?
            .reshape((b_sz, seq_len, self.num_kv_heads, self.head_dim))?;
        let v_tok = self
            .v_proj
            .forward(x)?
            .contiguous()?
            .reshape((n_tokens, self.num_kv_heads, self.head_dim))?;

        let q_tok = kernels::qk_norm_rope(
            &q_gate,
            &self.q_norm_weight,
            &cos_flat,
            &sin_flat,
            n_tokens,
            self.num_heads,
            self.head_dim,
            self.head_dim * 2,
            self.half_rot,
            self.eps,
        )?;
        let k_tok = kernels::qk_norm_rope(
            &k_raw,
            &self.k_norm_weight,
            &cos_flat,
            &sin_flat,
            n_tokens,
            self.num_kv_heads,
            self.head_dim,
            self.head_dim,
            self.half_rot,
            self.eps,
        )?;

        let y_tok = match sparse_sel {
            None => self.paged_attn.forward(
                &q_tok,
                &k_tok,
                &v_tok,
                key_cache,
                value_cache,
                meta,
            )?,
            Some((selected, n_selected)) => {
                self.paged_attn.write_cache(
                    &k_tok,
                    &v_tok,
                    key_cache,
                    value_cache,
                    &meta.slot_mapping,
                )?;
                kernels::qsa_attention(kernels::QsaAttentionArgs {
                    q: &q_tok,
                    key_cache,
                    value_cache,
                    layout,
                    paged: &paged,
                    selected: &selected,
                    n_selected: &n_selected,
                    shape: &shape,
                    n_kv_heads: self.num_kv_heads,
                    scale: self.paged_attn.softmax_scale,
                })?
            }
        };

        let gated = kernels::qsa_gate_mul(
            &y_tok,
            &q_gate,
            b_sz,
            seq_len,
            self.num_heads,
            self.head_dim,
        )?;
        self.o_proj.forward(&gated)
    }

    /// Host-RAM sparse KV offload path with parallel GPU-resident compute + staged PCIe streaming.
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn forward_offloaded_cuda(
        &self,
        x: &Tensor,
        cos_sin: &(Tensor, Tensor),
        kv_offload: &KvOffloadCache,
        layer_idx: usize,
        block_size: usize,
        meta: &PagedAttnMeta,
        step: &QsaStep<'_>,
        b_sz: usize,
        seq_len: usize,
        n_tokens: usize,
    ) -> Result<Tensor> {
        use naiwa_attn::qwen4_exp as kernels;

        let layout = step
            .layout
            .ok_or_else(|| candle_core::Error::msg("QSA offload requires a CUDA TokenLayout"))?;
        if !block_size.is_multiple_of(self.qsa.compress_ratio) {
            candle_core::bail!(
                "QSA paged block_size {block_size} must be divisible by compress_ratio {}",
                self.qsa.compress_ratio
            );
        }

        // 1) Prepare resident GPU slots for writes + pin sinks/recent tail + flush slot_table patches.
        let prep = kv_offload.prepare_write(layer_idx, meta)?;

        let kv_lens = match &layout.kv_lens {
            Some(l) => l.clone(),
            None => meta.context_lens.clone(),
        };
        let paged = kernels::PagedView {
            block_tables: &meta.block_tables,
            kv_lens: &kv_lens,
            block_size,
        };
        let shape = kernels::QsaShape {
            ratio: self.qsa.compress_ratio,
            topk: self.qsa.block_topk(),
            half_rot: self.half_rot,
            n_index_heads: self.qsa.n_heads,
        };

        let pages_per_blk = block_size / self.qsa.compress_ratio;
        let max_blk = meta
            .host_block_tables
            .iter()
            .flat_map(|bt| bt.iter().copied())
            .max()
            .unwrap_or(0) as usize;
        let needed_pages = (max_blk + 1) * pages_per_blk;
        let aux = self.aux_cache_for(needed_pages, step.max_seqs, x.dtype(), x.device(), true)?;

        let cos_flat = cos_sin.0.reshape((n_tokens, self.half_rot))?;
        let sin_flat = cos_sin.1.reshape((n_tokens, self.half_rot))?;

        // 2) Indexer key finalize + O(1) ring write.
        let raw_key = self.index_k_proj.forward(x)?;
        kernels::qsa_finalize_and_write_ring(kernels::QsaFinalizeRingArgs {
            raw_key: &raw_key.reshape((n_tokens, self.qsa.head_dim))?,
            cos: &cos_flat,
            sin: &sin_flat,
            cache_slots: step.cache_slots_dev,
            aux_ring: &aux.aux_ring,
            block_keys: &aux.block_keys,
            layout,
            paged: &paged,
            norm_weight: &self.index_k_norm_f32,
            shape: &shape,
            ring_len: kernels::QSA_AUX_RING_LEN,
            eps: self.eps,
        })?;

        // 3) Run index_q + top-k selection BEFORE Q/K/V projections when in Sparse mode.
        let dense_mode = matches!(step.mode, QsaMode::Dense);
        let sparse_sel = match step.mode {
            QsaMode::Dense => None,
            QsaMode::Sparse { max_blocks } => {
                let iq_raw = self.index_q_proj.forward(x)?;
                let iq = kernels::qk_norm_rope(
                    &iq_raw,
                    &self.index_q_norm_weight,
                    &cos_flat,
                    &sin_flat,
                    n_tokens,
                    self.qsa.n_heads,
                    self.qsa.head_dim,
                    self.qsa.head_dim,
                    self.half_rot,
                    self.eps,
                )?;
                Some(kernels::qsa_select(
                    &iq,
                    &aux.block_keys,
                    layout,
                    &paged,
                    &shape,
                    max_blocks,
                )?)
            }
        };
        let (sel_ref, n_sel_ref) = match &sparse_sel {
            Some((s, ns)) => (Some(s), Some(ns)),
            None => (None, None),
        };
        let hit_stride = if dense_mode {
            (meta.max_context_len / self.qsa.compress_ratio)
                .max(1)
                .min(self.qsa.block_topk())
        } else {
            self.qsa.block_topk()
        };
        let max_items_hit = hit_stride * self.qsa.compress_ratio + self.qsa.compress_ratio - 1;
        let max_items_miss = hit_stride * self.qsa.compress_ratio;

        // Decode & MTP verify fast path (n_tokens <= 4):
        // Fire partition_hits_misses + doorbell FIRST, then immediately enqueue Q/K/V proj +
        // RoPE + kv_write + GPU-resident hit attention BEFORE waiting on the doorbell, hiding
        // PCIe H2D miss streaming behind the ~200-250 us GPU compute window!
        if n_tokens <= 4 {
            let target_seq = kv_offload.next_doorbell_seq();
            let part = kernels::qsa_partition_hits_misses(kernels::QsaPartitionArgs {
                selected: sel_ref,
                n_selected: n_sel_ref,
                gpu_slot_of: &prep.gpu_slot_of,
                layout,
                paged: &paged,
                shape: &shape,
                dense_mode,
                hit_stride,
                max_stage_pages: prep.max_stage_pages,
                tok_offset: 0,
                tile_tokens: n_tokens,
                doorbell_hdr_dev: prep.doorbell_hdr_dev,
                doorbell_pages_dev: prep.doorbell_pages_dev,
                target_seq,
            })?;

            // Enqueue the entire GPU compute window immediately (no sync!).
            let q_gate = self.q_proj.forward(x)?.reshape((
                b_sz,
                seq_len,
                self.num_heads,
                self.head_dim * 2,
            ))?;
            let k_raw = self
                .k_proj
                .forward(x)?
                .reshape((b_sz, seq_len, self.num_kv_heads, self.head_dim))?;
            let v_tok = self
                .v_proj
                .forward(x)?
                .contiguous()?
                .reshape((n_tokens, self.num_kv_heads, self.head_dim))?;

            let q_tok = kernels::qk_norm_rope(
                &q_gate,
                &self.q_norm_weight,
                &cos_flat,
                &sin_flat,
                n_tokens,
                self.num_heads,
                self.head_dim,
                self.head_dim * 2,
                self.half_rot,
                self.eps,
            )?;
            let k_tok = kernels::qk_norm_rope(
                &k_raw,
                &self.k_norm_weight,
                &cos_flat,
                &sin_flat,
                n_tokens,
                self.num_kv_heads,
                self.head_dim,
                self.head_dim,
                self.half_rot,
                self.eps,
            )?;

            unsafe {
                kernels::kv_write_paged4_raw(&k_tok, &v_tok, prep.write_slots_4_dev, &prep.gpu_pool)?;
            }

            let hits_out = kernels::qsa_attention_partial(kernels::QsaPartialAttnArgs {
                q: &q_tok,
                kv_pool: &prep.gpu_pool,
                layout,
                paged: &paged,
                slot_list: &part.hit_slots,
                n_list: &part.n_hits,
                gpu_slot_of: Some(&prep.gpu_slot_of),
                slot_stride: hit_stride,
                ratio: self.qsa.compress_ratio,
                n_kv_heads: self.num_kv_heads,
                tok_offset: 0,
                tile_tokens: n_tokens,
                include_tail: true,
                max_items_hint: max_items_hit,
                scale: self.paged_attn.softmax_scale,
            })?;

            // Wait on doorbell & fire 1x async H2D DMA on copy_stream in parallel with GPU compute!
            let staged = kv_offload.stream_misses_and_stage(layer_idx, target_seq)?;
            let y_tok =
                kernels::empty_cuda(&[n_tokens, self.num_heads, self.head_dim], q_tok.dtype(), x.device())?;

            if staged.overflow {
                // Fallback if a custom small `max_stage_pages` overflowed: 1 token per tile.
                self.run_offloaded_tiles(
                    kv_offload,
                    layer_idx,
                    &q_tok,
                    &prep,
                    sel_ref,
                    n_sel_ref,
                    layout,
                    &paged,
                    &shape,
                    dense_mode,
                    hit_stride,
                    max_items_hit,
                    max_items_miss,
                    0,
                    n_tokens,
                    1,
                    &y_tok,
                )?;
                kv_offload.post_attention(layer_idx, &prep.completed_pages, &[], false)?;
            } else {
                let misses_out = if staged.n_unique > 0 {
                    Some(kernels::qsa_attention_partial(kernels::QsaPartialAttnArgs {
                        q: &q_tok,
                        kv_pool: &staged.kv_stage,
                        layout,
                        paged: &paged,
                        slot_list: &part.miss_stage_idx,
                        n_list: &part.n_misses,
                        gpu_slot_of: None,
                        slot_stride: hit_stride,
                        ratio: self.qsa.compress_ratio,
                        n_kv_heads: self.num_kv_heads,
                        tok_offset: 0,
                        tile_tokens: n_tokens,
                        include_tail: false,
                        max_items_hint: max_items_miss,
                        scale: self.paged_attn.softmax_scale,
                    })?)
                } else {
                    None
                };
                kernels::qsa_merge_lse(
                    &hits_out,
                    misses_out.as_ref(),
                    &y_tok,
                    0,
                    n_tokens * self.num_heads,
                )?;
                kv_offload.post_attention(
                    layer_idx,
                    &prep.completed_pages,
                    &staged.unique_page_ids,
                    true,
                )?;
            }

            let gated = kernels::qsa_gate_mul(
                &y_tok,
                &q_gate,
                b_sz,
                seq_len,
                self.num_heads,
                self.head_dim,
            )?;
            return self.o_proj.forward(&gated);
        }

        // Prefill / larger batch path (n_tokens > 4):
        // Run Q/K/V projections + RoPE + KV write once for the full chunk, then tile partition +
        // PCIe staging + partial attention in 32-token tiles (auto-splitting to 4 on overflow).
        let q_gate = self.q_proj.forward(x)?.reshape((
            b_sz,
            seq_len,
            self.num_heads,
            self.head_dim * 2,
        ))?;
        let k_raw = self
            .k_proj
            .forward(x)?
            .reshape((b_sz, seq_len, self.num_kv_heads, self.head_dim))?;
        let v_tok = self
            .v_proj
            .forward(x)?
            .contiguous()?
            .reshape((n_tokens, self.num_kv_heads, self.head_dim))?;

        let q_tok = kernels::qk_norm_rope(
            &q_gate,
            &self.q_norm_weight,
            &cos_flat,
            &sin_flat,
            n_tokens,
            self.num_heads,
            self.head_dim,
            self.head_dim * 2,
            self.half_rot,
            self.eps,
        )?;
        let k_tok = kernels::qk_norm_rope(
            &k_raw,
            &self.k_norm_weight,
            &cos_flat,
            &sin_flat,
            n_tokens,
            self.num_kv_heads,
            self.head_dim,
            self.head_dim,
            self.half_rot,
            self.eps,
        )?;

        unsafe {
            kernels::kv_write_paged4_raw(&k_tok, &v_tok, prep.write_slots_4_dev, &prep.gpu_pool)?;
        }

        let y_tok =
            kernels::empty_cuda(&[n_tokens, self.num_heads, self.head_dim], q_tok.dtype(), x.device())?;
        self.run_offloaded_tiles(
            kv_offload,
            layer_idx,
            &q_tok,
            &prep,
            sel_ref,
            n_sel_ref,
            layout,
            &paged,
            &shape,
            dense_mode,
            hit_stride,
            max_items_hit,
            max_items_miss,
            0,
            n_tokens,
            32,
            &y_tok,
        )?;
        kv_offload.post_attention(layer_idx, &prep.completed_pages, &[], false)?;

        let gated = kernels::qsa_gate_mul(
            &y_tok,
            &q_gate,
            b_sz,
            seq_len,
            self.num_heads,
            self.head_dim,
        )?;
        self.o_proj.forward(&gated)
    }

    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn run_offloaded_tiles(
        &self,
        kv_offload: &KvOffloadCache,
        layer_idx: usize,
        q_tok: &Tensor,
        prep: &crate::kv_offload::PreparedKvStep,
        selected: Option<&Tensor>,
        n_selected: Option<&Tensor>,
        layout: &naiwa_attn::qwen4_exp::TokenLayout,
        paged: &naiwa_attn::qwen4_exp::PagedView<'_>,
        shape: &naiwa_attn::qwen4_exp::QsaShape,
        dense_mode: bool,
        hit_stride: usize,
        max_items_hit: usize,
        max_items_miss: usize,
        start_tok: usize,
        count: usize,
        tile_size: usize,
        y_tok: &Tensor,
    ) -> Result<()> {
        use naiwa_attn::qwen4_exp as kernels;

        let mut offset = start_tok;
        let end = start_tok + count;
        while offset < end {
            let tile_len = tile_size.min(end - offset);
            let target_seq = kv_offload.next_doorbell_seq();
            let part = kernels::qsa_partition_hits_misses(kernels::QsaPartitionArgs {
                selected,
                n_selected,
                gpu_slot_of: &prep.gpu_slot_of,
                layout,
                paged,
                shape,
                dense_mode,
                hit_stride,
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
                layout,
                paged,
                slot_list: &part.hit_slots,
                n_list: &part.n_hits,
                gpu_slot_of: Some(&prep.gpu_slot_of),
                slot_stride: hit_stride,
                ratio: self.qsa.compress_ratio,
                n_kv_heads: self.num_kv_heads,
                tok_offset: offset,
                tile_tokens: tile_len,
                include_tail: true,
                max_items_hint: max_items_hit,
                scale: self.paged_attn.softmax_scale,
            })?;
            let staged = kv_offload.stream_misses_and_stage(layer_idx, target_seq)?;
            if staged.overflow {
                if tile_len <= 1 {
                    candle_core::bail!(
                        "kv-offload: single-token QSA tile overflowed max_stage_pages={}",
                        prep.max_stage_pages
                    );
                }
                let next_tile = if tile_len > 4 { 4 } else { 1 };
                self.run_offloaded_tiles(
                    kv_offload,
                    layer_idx,
                    q_tok,
                    prep,
                    selected,
                    n_selected,
                    layout,
                    paged,
                    shape,
                    dense_mode,
                    hit_stride,
                    max_items_hit,
                    max_items_miss,
                    offset,
                    tile_len,
                    next_tile,
                    y_tok,
                )?;
            } else {
                let misses_out = if staged.n_unique > 0 {
                    Some(kernels::qsa_attention_partial(kernels::QsaPartialAttnArgs {
                        q: q_tok,
                        kv_pool: &staged.kv_stage,
                        layout,
                        paged,
                        slot_list: &part.miss_stage_idx,
                        n_list: &part.n_misses,
                        gpu_slot_of: None,
                        slot_stride: hit_stride,
                        ratio: self.qsa.compress_ratio,
                        n_kv_heads: self.num_kv_heads,
                        tok_offset: offset,
                        tile_tokens: tile_len,
                        include_tail: false,
                        max_items_hint: max_items_miss,
                        scale: self.paged_attn.softmax_scale,
                    })?)
                } else {
                    None
                };
                kernels::qsa_merge_lse(
                    &hits_out,
                    misses_out.as_ref(),
                    y_tok,
                    offset * self.num_heads,
                    tile_len * self.num_heads,
                )?;
                if staged.n_unique > 0 {
                    kv_offload.fence_tile_stage_read()?;
                }
            }
            offset += tile_len;
        }
        Ok(())
    }
}
