//! Top-level Qwen3.8-Flash-Next (`qwen4exp`) text model forward pass, MTP drafting, and rollback.

use std::path::Path;
use std::sync::Arc;
#[cfg(feature = "cuda")]
use std::sync::Mutex;

use candle_core::{DType, Device, Result, Tensor};
use naiwa_attn::{GatedDeltaNet, PagedAttnMeta, RotaryEmbedding};
use naiwa_quant::{GgufArchive, QLinear, RoutedExpertsProvider};

use crate::cache::{HybridCache, HybridPrefixSnapshot, RecurrentVerifyStash};
use crate::probe;
#[cfg(feature = "cuda")]
use crate::qwen4_exp::graph::{self, DecodeGraphCache, GraphSlotKey, SeqGraphSlot};
use crate::qwen4_exp::{
    config::Qwen4ExpConfig,
    hyper::GatedResidual,
    loader::{load_qwen4_exp_from_archive, open_gguf_archive},
    moe::SparseMoeBlock,
    mtp::{MtpForwardInput, MtpForwardOutput, Qwen4ExpMtpHead},
    ple::PleLayer,
    qsa::{KvBackend, QsaAttention, QsaMode, QsaStep},
};

pub(crate) enum Mixer {
    Attention(QsaAttention),
    Linear(GatedDeltaNet),
}

pub(crate) struct DecoderLayer {
    pub(crate) mixer: Mixer,
    pub(crate) ple: Option<PleLayer>,
    pub(crate) attn_hc: GatedResidual,
    pub(crate) mlp_hc: GatedResidual,
    pub(crate) moe: SparseMoeBlock,
}

/// Batch mode for [`Qwen4ExpModel::forward`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ForwardKind {
    /// Prefill (full or chunked prompt processing).
    Prefill,
    /// Single-token autoregressive decode (`seq_len == 1` per sequence).
    Decode,
    /// Multi-token MTP verification (`seq_len == k + 1` per sequence).
    Verify,
}

/// Inputs to one target-model forward pass (`Prefill`, `Decode`, or `Verify`).
pub struct ForwardInput<'a> {
    /// Flattened/rectangular token IDs on host (length `batch * seq_len`).
    pub tokens_host: &'a [u32],
    /// `[batch, seq_len]` U32 token IDs on device.
    pub input_ids: &'a Tensor,
    /// `[batch, seq_len]` U32 1D text positions on device.
    pub position_ids: &'a Tensor,
    /// Recurrent state slot index in [`HybridCache`] for each logical sequence.
    pub cache_slots: &'a [usize],
    /// `(start, len)` span of each logical sequence on the flattened token axis (`0..batch*seq_len`).
    pub seq_spans: &'a [(usize, usize)],
    /// Post-step KV length of each logical sequence.
    pub kv_lens: &'a [usize],
    /// Paged attention metadata for all `FullAttention` layers.
    pub paged_meta: &'a PagedAttnMeta,
    /// Step kind (`Prefill`, `Decode`, or `Verify`).
    pub kind: ForwardKind,
    /// Optional flattened indices (`0..batch*seq_len`) at which to compute logits.
    /// `None` computes logits for every token row.
    pub logit_indices: Option<&'a [u32]>,
    /// Capture the pre-final-mixer 4-stream residual (`[batch, seq_len, hc * hidden]`) for MTP.
    pub capture_spec_hidden: bool,
    /// Capture GDN + PLE rollback stashes so a rejected verify suffix can be undone bit-exactly.
    pub capture_verify_stash: bool,
    /// Return raw model-dtype logits (e.g. BF16) without converting `[rows, vocab]` to F32
    /// (bit-exact for GPU greedy `argmax`, saves ~3 MB VRAM bandwidth per step).
    pub logits_raw: bool,
}

/// Outputs of [`Qwen4ExpModel::forward`].
pub struct ForwardOutput {
    /// Logits `[num_selected_rows, vocab_size]` in F32 (or model dtype when `logits_raw == true`).
    pub logits: Tensor,
    /// Pre-final-mixer 4-stream residual `[batch, seq_len, hc * hidden]` when requested.
    pub spec_hidden: Option<Tensor>,
    /// Final collapsed hidden state `[1, hidden]` for the last logit row on `Prefill` (for prefix cache).
    pub last_final_hidden: Option<Tensor>,
    /// Concatenated target hidden-layer taps `[n_tokens, num_taps * hidden]` for DFlash2 when enabled.
    pub aux_hidden: Option<Tensor>,
    /// Recurrent rollback stash when `capture_verify_stash == true`.
    pub verify_stash: Option<RecurrentVerifyStash>,
}

/// Complete single-device Qwen3.8-Flash-Next (`qwen4exp`) text model.
pub struct Qwen4ExpModel {
    cfg: Qwen4ExpConfig,
    embed_tokens: QLinear,
    layers: Vec<DecoderLayer>,
    final_mixer: GatedResidual,
    lm_head: QLinear,
    rotary_emb: Arc<RotaryEmbedding>,
    mtp: Option<Qwen4ExpMtpHead>,
    /// Optional 0-based layer indices whose `attn_hc.mix` inputs are captured for DFlash2.
    dflash_capture_layers: Vec<usize>,
    device: Device,
    dtype: DType,
    #[cfg(feature = "cuda")]
    decode_graphs: Mutex<DecodeGraphCache>,
}

/// Handle for an in-flight asynchronous CUDA-graphed `blk.40` greedy draft step.
/// Call [`PendingMtpDraft::finish`] after overlapping CPU work (e.g., detokenization + SSE).
pub struct PendingMtpDraft {
    draft_out_u32: Tensor,
    chain_hidden: Tensor,
}

impl PendingMtpDraft {
    /// Synchronize only on the 24-byte `draft_out_u32` readout and return `(top3, chain_hidden)`.
    pub fn finish(self) -> Result<([(u32, f32); 3], Tensor)> {
        let v = self.draft_out_u32.to_vec1::<u32>()?;
        let top3 = [
            (v[0], f32::from_bits(v[1])),
            (v[2], f32::from_bits(v[3])),
            (v[4], f32::from_bits(v[5])),
        ];
        Ok((top3, self.chain_hidden))
    }
}

impl Qwen4ExpModel {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_parts(
        cfg: Qwen4ExpConfig,
        embed_tokens: QLinear,
        layers: Vec<DecoderLayer>,
        final_mixer: GatedResidual,
        lm_head: QLinear,
        rotary_emb: Arc<RotaryEmbedding>,
        mtp: Option<Qwen4ExpMtpHead>,
        device: Device,
        dtype: DType,
    ) -> Self {
        Self {
            cfg,
            embed_tokens,
            layers,
            final_mixer,
            lm_head,
            rotary_emb,
            mtp,
            dflash_capture_layers: Vec::new(),
            device,
            dtype,
            #[cfg(feature = "cuda")]
            decode_graphs: Mutex::new(DecodeGraphCache::new()),
        }
    }

    /// Open GGUF shards/components and load the model directly onto `device`.
    pub fn load_gguf<P: AsRef<Path>>(
        paths: &[P],
        device: &Device,
        dtype: DType,
        moe_provider: Option<Arc<dyn RoutedExpertsProvider>>,
        load_mtp: bool,
    ) -> anyhow::Result<(Self, Arc<GgufArchive>)> {
        let archive = open_gguf_archive(paths)?;
        let model = load_qwen4_exp_from_archive(
            Arc::clone(&archive),
            device,
            dtype,
            moe_provider,
            load_mtp,
        )?;
        Ok((model, archive))
    }

    /// Load from an already-opened [`GgufArchive`].
    pub fn load_from_archive(
        archive: Arc<GgufArchive>,
        device: &Device,
        dtype: DType,
        moe_provider: Option<Arc<dyn RoutedExpertsProvider>>,
        load_mtp: bool,
    ) -> anyhow::Result<Self> {
        load_qwen4_exp_from_archive(archive, device, dtype, moe_provider, load_mtp)
    }

    pub fn config(&self) -> &Qwen4ExpConfig {
        &self.cfg
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// Configure target layer indices whose `attn_hc.mix` inputs (`[n_tokens, hidden]`) are
    /// captured and concatenated into `ForwardOutput::aux_hidden` for DFlash2 drafting.
    pub fn set_dflash_capture_layers(&mut self, layers: Vec<usize>) {
        self.dflash_capture_layers = layers;
        #[cfg(feature = "cuda")]
        if let Ok(mut g) = self.decode_graphs.lock() {
            g.slots.clear();
        }
    }

    pub fn dflash_capture_layers(&self) -> &[usize] {
        &self.dflash_capture_layers
    }

    #[inline]
    fn dflash_tap_index(&self, layer_idx: usize) -> Option<usize> {
        self.dflash_capture_layers
            .iter()
            .position(|&l| l == layer_idx)
    }

    pub fn mtp_kv_layer_idx(&self) -> Option<usize> {
        self.mtp.as_ref().map(Qwen4ExpMtpHead::kv_layer_idx)
    }

    /// Pre-allocate QSA auxiliary caches for every FullAttention layer (plus MTP head) and
    /// warm up Candle CUDA PTX kernels / cuBLAS handles before HTTP serves requests.
    pub fn warm_aux_caches(&self, cache: &HybridCache) -> Result<()> {
        #[cfg(feature = "cuda")]
        if self.device.is_cuda() {
            let block_size = cache.block_size();
            let max_seqs = cache.max_seqs();
            let is_offload = cache.kv_offload().is_some();
            let initial_pages = if is_offload {
                1024
            } else {
                cache.num_blocks() * block_size / self.cfg.qsa.compress_ratio
            };
            for layer in &self.layers {
                if let Mixer::Attention(attn) = &layer.mixer {
                    attn.warm_aux_cache(
                        initial_pages,
                        max_seqs,
                        self.dtype,
                        &self.device,
                        is_offload,
                    )?;
                }
            }
            if let Some(mtp) = &self.mtp {
                mtp.attn.warm_aux_cache(
                    initial_pages,
                    max_seqs,
                    self.dtype,
                    &self.device,
                    is_offload,
                )?;
            }
            // Tiny dummy tensor ops pre-load Candle PTX modules & cuBLAS handles without touching
            // any model weights, KV cache, or `naiwa-offload` state.
            let a = Tensor::zeros((2, 16), self.dtype, &self.device)?;
            let b = Tensor::zeros((16, 16), self.dtype, &self.device)?;
            let w = Tensor::ones((16,), self.dtype, &self.device)?;
            let _ = a.matmul(&b)?;
            let _ = candle_nn::ops::silu(&a)?;
            let _ = candle_nn::ops::sigmoid(&a)?;
            let _ = candle_nn::ops::rms_norm(&a, &w, 1e-6)?;
            let _ = a.argmax(1)?;
            let af = a.to_dtype(DType::F32)?;
            let _ = af.cos()?;
            let _ = af.sin()?;
            let _ = af.argmax(1)?;
            let _ = (&a + &a)?;
            let _ = a.broadcast_mul(&w)?;
            let _ = a.repeat((1, 4))?;
            let _ = a.narrow(0, 0, 1)?.contiguous()?;
            self.device.synchronize()?;
        }
        #[cfg(not(feature = "cuda"))]
        let _ = cache;
        Ok(())
    }

    pub fn embed_tokens(&self, input_ids: &Tensor) -> Result<Tensor> {
        self.embed_tokens.embedding_forward(input_ids, self.dtype)
    }

    pub fn embed_tokens_host(&self, ids: &[u32], prefix_shape: &[usize]) -> Result<Tensor> {
        self.embed_tokens
            .embedding_forward_host_ids(ids, prefix_shape, self.dtype)
    }

    /// Project collapsed hidden states `[.., hidden]` through `lm_head` -> `[.., vocab]` in model dtype.
    pub fn lm_head_forward_raw(&self, hidden: &Tensor) -> Result<Tensor> {
        self.lm_head.forward(hidden)
    }

    /// Project collapsed hidden states `[.., hidden]` through the first `nrows_limit` rows of
    /// `lm_head` (zero-VRAM shortlist for speculative MTP drafting).
    pub fn lm_head_forward_shortlist_raw(&self, hidden: &Tensor, nrows_limit: usize) -> Result<Tensor> {
        #[cfg(feature = "cuda")]
        if hidden.device().is_cuda() && nrows_limit < self.cfg.vocab_size {
            if let Some(qt) = self.lm_head.qtensor() {
                let k = hidden.dim(hidden.rank() - 1)?;
                let b = hidden.elem_count() / k.max(1);
                if b >= 5 && nrows_limit >= 2048 && naiwa_quant::gguf::fast_mmq::supports(qt.dtype())
                {
                    return naiwa_quant::gguf::fast_mmq::plain_rows(qt, hidden, nrows_limit);
                }
                if b <= naiwa_quant::gguf::fast_mmvq::MMVQ_MAX_BATCH
                    && naiwa_quant::gguf::fast_mmvq::supports(qt.dtype())
                {
                    return naiwa_quant::gguf::fast_mmvq::plain_rows(qt, hidden, nrows_limit);
                }
            }
        }
        let _ = nrows_limit;
        self.lm_head.forward(hidden)
    }

    /// Project collapsed hidden states `[.., hidden]` through `lm_head` -> `[.., vocab]` in F32.
    pub fn lm_head_forward(&self, hidden: &Tensor) -> Result<Tensor> {
        self.lm_head.forward(hidden)?.to_dtype(DType::F32)
    }

    /// Run one target-model forward pass (`Prefill`, `Decode`, or `Verify`).
    pub fn forward(
        &self,
        input: &ForwardInput<'_>,
        cache: &mut HybridCache,
    ) -> Result<ForwardOutput> {
        let (batch, seq_len) = input.input_ids.dims2()?;
        let xs = self.embed_tokens_host(input.tokens_host, &[batch, seq_len])?; // [batch, seq_len, hidden]
        let n_tokens = batch * seq_len;

        let cos_sin = self.rotary_emb.compute_cos_sin(input.position_ids, self.dtype)?;

        #[cfg(feature = "cuda")]
        let rectangular = matches!(input.kind, ForwardKind::Decode | ForwardKind::Verify);
        let max_kv = input.kv_lens.iter().copied().max().unwrap_or(0);
        // Dense uses fused paged_attention_decode for both single-token Decode and small Verify
        // batches (via per-row virtual block tables), skipping index_q + qsa_select completely!
        let mode = QsaMode::for_max_kv_len(&self.cfg.qsa, max_kv);

        // Per-layer non-MoE CUDA Graph fast path for single-sequence Decode & Verify.
        #[cfg(feature = "cuda")]
        if self.device.is_cuda()
            && graph::graphs_enabled()
            && !self.device.as_cuda_device()?.cuda_stream().context().is_event_tracking()
            && !probe::enabled()
            && matches!(input.kind, ForwardKind::Decode | ForwardKind::Verify)
            && batch == 1
            && (1..=8).contains(&seq_len)
            && input.cache_slots == [0]
            && input.seq_spans == [(0, seq_len)]
            && input.logit_indices.is_none()
            && self.cfg.gdn.head_k_dim == 128
            && self.cfg.gdn.head_v_dim == 128
            && matches!(self.dtype, DType::BF16 | DType::F16)
        {
            if let Some(out) = self.try_forward_graphed(&xs, &cos_sin, input, cache, max_kv, mode)? {
                return Ok(out);
            }
        }

        #[cfg(feature = "cuda")]
        let layout = if self.device.is_cuda() {
            Some(if rectangular {
                naiwa_attn::qwen4_exp::TokenLayout::rectangular(batch, seq_len)
            } else {
                naiwa_attn::qwen4_exp::TokenLayout::from_host(
                    input.seq_spans,
                    input.kv_lens,
                    n_tokens,
                    &self.device,
                )?
            })
        } else {
            None
        };

        #[cfg(feature = "cuda")]
        let cache_slots_dev = if self.device.is_cuda()
            && !input.cache_slots.is_empty()
            && mode != QsaMode::Dense
        {
            let slots_i32: Vec<i32> = input.cache_slots.iter().map(|&s| s as i32).collect();
            Some(Tensor::from_vec(
                slots_i32,
                (input.cache_slots.len(),),
                &self.device,
            )?)
        } else {
            None
        };

        let qsa_step = QsaStep {
            mode,
            #[cfg(feature = "cuda")]
            layout: layout.as_ref(),
            #[cfg(feature = "cuda")]
            cache_slots_dev: cache_slots_dev.as_ref(),
            #[cfg(feature = "cuda")]
            max_seqs: cache.max_seqs(),
            #[cfg(not(feature = "cuda"))]
            _marker: std::marker::PhantomData,
        };

        let mut verify_stash = input.capture_verify_stash.then(|| RecurrentVerifyStash {
            slots: input.cache_slots.to_vec(),
            gdn_layers: Vec::new(),
            ple: None,
        });

        let mut res = xs.repeat((1, 1, self.cfg.hc_count))?;
        let mut pending_norm: Option<Tensor> = None;

        // Kick off Layer-1 PLE host mmap gather + IQ4_NL dequantization on a background thread
        // BEFORE Layer 0 runs so disk/page-cache latency is hidden behind Layer 0 (~1.6 ms).
        let mut ple_prefetch = self.cfg.ple.as_ref().and_then(|ple_cfg| {
            let ple_layer = self.layers.get(ple_cfg.layer_idx)?.ple.as_ref()?;
            let ple_states = cache.ple_states()?;
            ple_layer.begin_prefetch(input.tokens_host, input.seq_spans, input.cache_slots, ple_states)
        });

        let mut aux_taps: Vec<Option<Tensor>> = vec![None; self.dflash_capture_layers.len()];

        for (i, layer) in self.layers.iter().enumerate() {
            if i == 0 {
                probe::boundary(&res, i, "next_model");
            }
            probe::boundary(&res, i, "layer_start");

            if let Some(ple) = &layer.ple {
                let ple_states = cache
                    .ple_states_mut()
                    .ok_or_else(|| candle_core::Error::msg("HybridCache missing PLE states"))?;
                let mut ple_stash = None;
                res = ple.forward(
                    &res,
                    input.tokens_host,
                    input.seq_spans,
                    input.cache_slots,
                    ple_states,
                    verify_stash.as_ref().map(|_| &mut ple_stash),
                    ple_prefetch.take(),
                )?;
                if let (Some(vs), Some(ps)) = (verify_stash.as_mut(), ple_stash) {
                    vs.ple = Some(ps);
                }
                pending_norm = None;
            }

            let xn = match pending_norm.take() {
                Some(xn) => xn,
                None => layer.attn_hc.norm(&res)?,
            };
            probe::boundary(&xn, i, "attn_norm_end");
            let (h, inject) = layer.attn_hc.mix_and_inject(&xn)?;
            if let Some(tap_idx) = self.dflash_tap_index(i) {
                aux_taps[tap_idx] = Some(h.reshape((n_tokens, self.cfg.hidden_size))?.contiguous()?);
            }
            probe::boundary(&h, i, "attn_mix_end");
            probe::boundary(&h, i, "mixer_start");

            let out = match &layer.mixer {
                Mixer::Attention(attn) => {
                    let backend = if let Some(offload) = cache.kv_offload() {
                        KvBackend::Offloaded {
                            cache: offload,
                            layer_idx: i,
                            block_size: cache.block_size(),
                        }
                    } else {
                        let kv = cache.kv_layer(i).ok_or_else(|| {
                            candle_core::Error::Msg(format!(
                                "HybridCache missing KV cache for layer {i}"
                            ))
                        })?;
                        KvBackend::Standard(kv)
                    };
                    attn.forward(&h, &cos_sin, backend, input.paged_meta, &qsa_step)?
                }
                Mixer::Linear(gdn) => {
                    let layer_slots = cache.gdn_layer_mut(i).ok_or_else(|| {
                        candle_core::Error::Msg(format!("HybridCache missing GDN state for layer {i}"))
                    })?;
                    let mut seq_refs = HybridCache::collect_gdn_mut(layer_slots, input.cache_slots)?;
                    if let Some(vs) = verify_stash.as_mut() {
                        let mut stashes = Vec::with_capacity(input.cache_slots.len());
                        let y = gdn.forward_batch(
                            &h,
                            input.seq_spans,
                            &mut seq_refs,
                            Some(&mut stashes),
                        )?;
                        vs.gdn_layers.push((i, stashes));
                        y
                    } else {
                        gdn.forward_batch(&h, input.seq_spans, &mut seq_refs, None)?
                    }
                }
            };
            probe::boundary(&out, i, "mixer_end");

            let (next_res, xn) = layer
                .attn_hc
                .combine(&res, &out, &inject, Some(&layer.mlp_hc))?;
            res = next_res;
            let xn = match xn {
                Some(xn) => xn,
                None => layer.mlp_hc.norm(&res)?,
            };
            probe::boundary(&xn, i, "mlp_norm_end");
            let (h, inject) = layer.mlp_hc.mix_and_inject(&xn)?;
            probe::boundary(&h, i, "mlp_mix_end");
            probe::boundary(&h, i, "moe_start");

            let out = layer.moe.forward(&h)?;
            probe::boundary(&out, i, "moe_end");

            let next_hc = match self.layers.get(i + 1) {
                Some(next) if next.ple.is_none() => Some(&next.attn_hc),
                Some(_) => None,
                None => Some(&self.final_mixer),
            };
            let (next_res, xn) = layer.mlp_hc.combine(&res, &out, &inject, next_hc)?;
            res = next_res;
            pending_norm = xn;
            probe::boundary(&res, i, "layer_end");
        }

        let spec_hidden = input.capture_spec_hidden.then(|| res.clone());

        probe::boundary(&res, self.layers.len(), "tail_start");
        let (logits, last_final_hidden) = if matches!(input.logit_indices, Some([])) {
            let logits_dtype = if input.logits_raw { self.dtype } else { DType::F32 };
            (
                Tensor::zeros((0, self.cfg.vocab_size), logits_dtype, &self.device)?,
                None,
            )
        } else {
            let xn = match pending_norm {
                Some(xn) => xn,
                None => self.final_mixer.norm(&res)?,
            };
            let flat_xn = xn.reshape((n_tokens, self.cfg.hc_hidden_size()))?;
            let selected_xn = match input.logit_indices {
                Some(indices) => {
                    let idx_t = Tensor::from_slice(indices, (indices.len(),), &self.device)?;
                    flat_xn.index_select(&idx_t, 0)?
                }
                None => flat_xn,
            };
            let xs_final = self.final_mixer.mix(&selected_xn)?;
            let last_final_hidden =
                (input.kind == ForwardKind::Prefill && input.logit_indices.is_some())
                    .then(|| xs_final.clone());
            probe::boundary(&xs_final, self.layers.len(), "head_start");
            let logits = if input.logits_raw {
                self.lm_head_forward_raw(&xs_final)?
            } else {
                self.lm_head_forward(&xs_final)?
            };
            probe::boundary(&logits, self.layers.len(), "head_end");
            (logits, last_final_hidden)
        };

        let aux_hidden = if aux_taps.is_empty() {
            None
        } else {
            let parts: Vec<Tensor> = aux_taps
                .into_iter()
                .map(|t| {
                    t.ok_or_else(|| {
                        candle_core::Error::msg("missing DFlash2 target hidden tap during forward")
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            Some(Tensor::cat(&parts, 1)?)
        };

        Ok(ForwardOutput {
            logits,
            spec_hidden,
            last_final_hidden,
            aux_hidden,
            verify_stash,
        })
    }

    /// Zero-allocation host-driven CUDA-graphed forward for single-sequence Decode & Verify
    /// (`batch == 1, seq_len in 1..=4, cache_slot == 0, QsaMode::Dense, BF16`).
    ///
    /// Computes RoPE `cos/sin` and host-quantized embeddings directly on CPU and streams all
    /// inputs asynchronously into static device buffers — eliminating `bm.build_meta` GPU tensor
    /// allocations, `compute_cos_sin` GPU kernels, and `4x copy2d_bf16` HC expansion!
    /// Returns `Ok(None)` when the graphed path is ineligible or warming up on step 0.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_decode_graphed_host(
        &self,
        tokens_host: &[u32],
        start_pos: usize,
        block_table: &[u32],
        cache: &mut HybridCache,
        capture_spec_hidden: bool,
        capture_verify_stash: bool,
        logits_raw: bool,
        tree_parents: Option<&[i8]>,
    ) -> Result<Option<ForwardOutput>> {
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (
                tokens_host,
                start_pos,
                block_table,
                cache,
                capture_spec_hidden,
                capture_verify_stash,
                logits_raw,
                tree_parents,
            );
            return Ok(None);
        }
        #[cfg(feature = "cuda")]
        {
            let seq_len = tokens_host.len();
            let kv_len = start_pos + seq_len;
            let mode = QsaMode::for_max_kv_len(&self.cfg.qsa, kv_len);
            if !self.device.is_cuda()
                || !graph::graphs_enabled()
                || self.device.as_cuda_device()?.cuda_stream().context().is_event_tracking()
                || probe::enabled()
                || !(1..=8).contains(&seq_len)
                || (tree_parents.is_some() && (mode != QsaMode::Dense || cache.kv_offload().is_some()))
                || self.cfg.gdn.head_k_dim != 128
                || self.cfg.gdn.head_v_dim != 128
                || self.dtype != DType::BF16
            {
                return Ok(None);
            }
            let mut embeds_bf16 = Vec::new();
            if !self.embed_tokens.embedding_dequant_host_bf16(tokens_host, &mut embeds_bf16)? {
                return Ok(None);
            }

            let mut gdn_ptr = 0u64;
            let mut qsa_ptr = 0u64;
            let mut active_lane = 0u32;
            let mut gdn_checked = false;
            let has_kv_offload = cache.kv_offload().is_some();
            if has_kv_offload {
                qsa_ptr = 1;
            }
            for (i, layer) in self.layers.iter().enumerate() {
                match &layer.mixer {
                    Mixer::Linear(_) if !gdn_checked => {
                        let Some(slots) = cache.gdn_layer_mut(i) else {
                            return Ok(None);
                        };
                        let st = &slots[0];
                        if !st.value_major || seq_len > st.checkpoint_lanes {
                            return Ok(None);
                        }
                        gdn_ptr = graph::raw_tensor_ptr(&st.recurrent_state)?;
                        active_lane = st.active_lane as u32;
                        gdn_checked = true;
                    }
                    Mixer::Attention(_) if qsa_ptr == 0 => {
                        if let Some((kc, _)) = cache.kv_layer(i) {
                            qsa_ptr = graph::raw_tensor_ptr(kc)?;
                        }
                    }
                    _ => {}
                }
                if gdn_checked && qsa_ptr != 0 {
                    break;
                }
            }

            let key = GraphSlotKey { seq_len, logits_raw };
            let mut guard = self.decode_graphs.lock().unwrap();
            guard.check_cache_identity((gdn_ptr, qsa_ptr));
            let max_blocks = cache.num_blocks().max(1);
            let slot = match guard.slots.entry(key) {
                std::collections::hash_map::Entry::Occupied(o) => o.into_mut(),
                std::collections::hash_map::Entry::Vacant(v) => v.insert(SeqGraphSlot::new(
                    self.layers.len(),
                    seq_len,
                    self.cfg.hc_count,
                    self.cfg.hidden_size,
                    self.cfg.half_rot(),
                    self.cfg.num_experts_per_tok,
                    self.cfg.vocab_size,
                    self.dflash_capture_layers.len(),
                    max_blocks,
                    self.dtype,
                    logits_raw,
                    &self.device,
                )?),
            };
            if slot.warmed_steps == 0 {
                // Leave warmed_steps == 0 so the eager fallback runs step 0 and sets it.
                return Ok(None);
            }

            let kv_bucket = kv_len.saturating_sub(1) / 512;
            let is_sparse = mode != QsaMode::Dense;
            let qsa_key = (kv_bucket << 1) | usize::from(is_sparse);
            let graph_qsa_mode = if is_sparse {
                let bucket_max_ctx = ((kv_bucket + 1) * 512).min(cache.num_blocks() * cache.block_size());
                QsaMode::Sparse {
                    max_blocks: (bucket_max_ctx / self.cfg.qsa.compress_ratio)
                        .max(self.cfg.qsa.budget / self.cfg.qsa.compress_ratio + 1),
                }
            } else {
                QsaMode::Dense
            };
            let need_capture = slot.tail_graph.is_none()
                || self.layers.iter().enumerate().any(|(i, l)| match &l.mixer {
                    Mixer::Linear(_) => slot.gdn_graphs[i].is_none(),
                    Mixer::Attention(_) => {
                        !has_kv_offload
                            && !matches!(slot.qsa_graphs[i], Some((b, _, _)) if b == qsa_key)
                    }
                });

            let dev = self.device.as_cuda_device()?;
            let stream = dev.cuda_stream();
            if need_capture {
                self.device.synchronize()?;
                naiwa_attn::qwen4_exp::clear_hc_q8_cache();
                naiwa_quant::gguf::fast_mmvq::clear_q8_cache();
            }

            // Expand `[seq_len, hidden]` -> `[seq_len, hc * hidden]` on host (replaces 4x copy2d_bf16!).
            let hidden = self.cfg.hidden_size;
            let hc = self.cfg.hc_count;
            let mut res_bf16 = Vec::with_capacity(seq_len * hc * hidden);
            for t in 0..seq_len {
                let row = &embeds_bf16[t * hidden..(t + 1) * hidden];
                for _ in 0..hc {
                    res_bf16.extend_from_slice(row);
                }
            }
            let mut pos_host = [0u32; 8];
            if let Some(parents) = tree_parents.filter(|p| p.len() == seq_len) {
                let mut depth = [0u32; 8];
                for q in 0..seq_len {
                    let par = parents[q];
                    depth[q] = if par < 0 { 0 } else { depth[par as usize] + 1 };
                    pos_host[q] = start_pos as u32 + depth[q];
                }
            } else {
                for q in 0..seq_len {
                    pos_host[q] = (start_pos + q) as u32;
                }
            }
            let mut cos_bf16 = Vec::new();
            let mut sin_bf16 = Vec::new();
            self.rotary_emb
                .compute_cos_sin_host_bf16(&pos_host[..seq_len], &mut cos_bf16, &mut sin_bf16);

            slot.update_step_inputs_host(
                &res_bf16,
                &cos_bf16,
                &sin_bf16,
                start_pos,
                seq_len,
                block_table,
                cache.block_size(),
                active_lane,
                tree_parents,
                &stream,
            )?;

            let qsa_meta =
                slot.paged_meta_host(kv_len, seq_len, block_table, kv_bucket, cache.block_size());
            let spans = [(0usize, seq_len)];
            let slots_arr = [0usize];
            self.run_graphed_slot(
                slot,
                tokens_host,
                &spans,
                &slots_arr,
                &qsa_meta,
                qsa_key,
                graph_qsa_mode,
                seq_len,
                capture_spec_hidden,
                capture_verify_stash,
                logits_raw,
                tree_parents,
                cache,
                &stream,
            )
            .map(Some)
        }
    }

    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn run_graphed_slot(
        &self,
        slot: &mut SeqGraphSlot,
        tokens_host: &[u32],
        seq_spans: &[(usize, usize)],
        cache_slots: &[usize],
        qsa_meta: &PagedAttnMeta,
        qsa_key: usize,
        qsa_mode: QsaMode,
        seq_len: usize,
        capture_spec_hidden: bool,
        capture_verify_stash: bool,
        logits_raw: bool,
        tree_parents: Option<&[i8]>,
        cache: &mut HybridCache,
        stream: &Arc<candle_core::cuda_backend::cudarc::driver::CudaStream>,
    ) -> Result<ForwardOutput> {
        let qsa_cos_sin = (slot.cos.clone(), slot.sin.clone());
        let qsa_layout = naiwa_attn::qwen4_exp::TokenLayout::rectangular(1, seq_len);
        let qsa_step = QsaStep {
            mode: qsa_mode,
            layout: Some(&qsa_layout),
            cache_slots_dev: None,
            max_seqs: cache.max_seqs(),
        };

        let mut verify_stash = capture_verify_stash.then(|| RecurrentVerifyStash {
            slots: cache_slots.to_vec(),
            gdn_layers: Vec::new(),
            ple: None,
        });

        let mut ple_prefetch = self.cfg.ple.as_ref().and_then(|ple_cfg| {
            let ple_layer = self.layers.get(ple_cfg.layer_idx)?.ple.as_ref()?;
            let ple_states = cache.ple_states()?;
            ple_layer.begin_prefetch_tree(tokens_host, seq_spans, cache_slots, ple_states, tree_parents)
        });

        for (i, layer) in self.layers.iter().enumerate() {
            if let Some(ple) = &layer.ple {
                let ple_states = cache
                    .ple_states_mut()
                    .ok_or_else(|| candle_core::Error::msg("HybridCache missing PLE states"))?;
                let mut ple_stash = None;
                let ple_res = ple.forward_tree(
                    &slot.res,
                    tokens_host,
                    seq_spans,
                    cache_slots,
                    ple_states,
                    verify_stash.as_ref().map(|_| &mut ple_stash),
                    ple_prefetch.take(),
                    tree_parents,
                )?;
                if let (Some(vs), Some(ps)) = (verify_stash.as_mut(), ple_stash) {
                    vs.ple = Some(ps);
                }
                graph::copy_tensor_into(&ple_res, &slot.res, stream)?;
            }

            let has_pending_norm = i > 0 && layer.ple.is_none();
            match &layer.mixer {
                Mixer::Linear(gdn) => {
                    let gdn_slots = cache.gdn_layer_mut(i).ok_or_else(|| {
                        candle_core::Error::Msg(format!("HybridCache missing GDN state for layer {i}"))
                    })?;
                    let gdn_state = &mut gdn_slots[0];
                    if slot.gdn_graphs[i].is_none() {
                        let mut has_doorbell = false;
                        let g = graph::capture_segment(stream, || {
                            let xn = if has_pending_norm {
                                // Previous layer's `combine_gated_add_into` already populated
                                // `HC_Q8_SCRATCH` for `slot.attn_xn`: skip redundant quantize!
                                naiwa_attn::qwen4_exp::seed_hc_q8_key(&slot.attn_xn)?;
                                slot.attn_xn.clone()
                            } else {
                                layer.attn_hc.norm(&slot.res)?
                            };
                            let (h, attn_inject) = layer.attn_hc.mix_and_inject(&xn)?;
                            if let Some(tap_idx) = self.dflash_tap_index(i) {
                                graph::copy_tensor_into(&h, &slot.aux_taps[tap_idx], stream)?;
                            }
                            let mixer_out = gdn.forward_seq_with_lane_tensor(
                                &h,
                                gdn_state,
                                &slot.active_lane_u32,
                            )?;
                            layer.attn_hc.combine_into(
                                &slot.res,
                                &mixer_out,
                                &attn_inject,
                                Some(&layer.mlp_hc),
                                &slot.res_mid,
                                Some(&slot.mlp_xn),
                            )?;
                            if !layer.mlp_hc.mix_and_inject_into(
                                &slot.mlp_xn,
                                &slot.mlp_h,
                                &slot.mlp_inject,
                            )? {
                                let (mlp_h, mlp_inject) =
                                    layer.mlp_hc.mix_and_inject(&slot.mlp_xn)?;
                                graph::copy_tensor_into(&mlp_h, &slot.mlp_h, stream)?;
                                graph::copy_tensor_into(&mlp_inject, &slot.mlp_inject, stream)?;
                            }
                            let mlp_h_flat = slot.mlp_h.reshape((seq_len, self.cfg.hidden_size))?;
                            if !layer.moe.route_and_shexp_gate_into(
                                &mlp_h_flat,
                                &slot.topk_weights,
                                &slot.topk_ids,
                                &slot.shexp_gate,
                            )? {
                                let (topk_w, topk_i, shexp_g) =
                                    layer.moe.route_and_shexp_gate(&mlp_h_flat)?;
                                let shexp_g = match shexp_g {
                                    Some(sg) => sg,
                                    None => layer.moe.shared_expert_gate.forward(&mlp_h_flat)?,
                                };
                                graph::copy_tensor_into(&topk_i, &slot.topk_ids, stream)?;
                                graph::copy_tensor_into(&topk_w, &slot.topk_weights, stream)?;
                                graph::copy_tensor_into(&shexp_g, &slot.shexp_gate, stream)?;
                            }
                            has_doorbell = layer.moe.experts.record_route_doorbell(
                                &slot.topk_ids,
                                &slot.topk_weights,
                                &slot.mlp_h,
                            )?;
                            // Run shared expert INSIDE `pre_moe` graph right behind `doorbell_d2h`
                            // so host polls doorbell & dispatches CPU+DMA ~15 us earlier while GPU
                            // immediately executes shared expert with zero launch gap!
                            let shared_raw = layer.moe.shared_expert.forward(&slot.mlp_h)?;
                            graph::copy_tensor_into(&shared_raw, &slot.shared_out, stream)?;
                            Ok(())
                        })?;
                        slot.gdn_graphs[i] = Some((g, has_doorbell));
                    }
                    let (g, has_doorbell) = slot.gdn_graphs[i].as_ref().unwrap();
                    if *has_doorbell {
                        layer.moe.experts.begin_prepublished_route(
                            &slot.topk_ids,
                            &slot.topk_weights,
                            &slot.mlp_h,
                            seq_len,
                        );
                    }
                    graph::launch_graph(g)?;
                    gdn_state.active_lane = if capture_verify_stash {
                        seq_len - 1
                    } else {
                        0
                    };
                    if let Some(vs) = verify_stash.as_mut() {
                        vs.gdn_layers
                            .push((i, vec![naiwa_attn::GdnSeqStash::CheckpointLanes]));
                    }
                }
                Mixer::Attention(attn) => {
                    if let Some(offload) = cache.kv_offload() {
                        // Hybrid graphed path with `--kv-offload`: all 30 GDN layers + tail run in
                        // CUDA graphs, while the 10 offloaded QSA layers run eagerly with their
                        // host-orchestrated resident/staged KV pipeline.
                        let xn = if has_pending_norm {
                            naiwa_attn::qwen4_exp::seed_hc_q8_key(&slot.attn_xn)?;
                            slot.attn_xn.clone()
                        } else {
                            layer.attn_hc.norm(&slot.res)?
                        };
                        let (h, attn_inject) = layer.attn_hc.mix_and_inject(&xn)?;
                        if let Some(tap_idx) = self.dflash_tap_index(i) {
                            graph::copy_tensor_into(&h, &slot.aux_taps[tap_idx], stream)?;
                        }
                        let mixer_out = attn.forward(
                            &h,
                            &qsa_cos_sin,
                            KvBackend::Offloaded {
                                cache: offload,
                                layer_idx: i,
                                block_size: cache.block_size(),
                            },
                            qsa_meta,
                            &qsa_step,
                        )?;
                        layer.attn_hc.combine_into(
                            &slot.res,
                            &mixer_out,
                            &attn_inject,
                            Some(&layer.mlp_hc),
                            &slot.res_mid,
                            Some(&slot.mlp_xn),
                        )?;
                        if !layer.mlp_hc.mix_and_inject_into(
                            &slot.mlp_xn,
                            &slot.mlp_h,
                            &slot.mlp_inject,
                        )? {
                            let (mlp_h, mlp_inject) =
                                layer.mlp_hc.mix_and_inject(&slot.mlp_xn)?;
                            graph::copy_tensor_into(&mlp_h, &slot.mlp_h, stream)?;
                            graph::copy_tensor_into(&mlp_inject, &slot.mlp_inject, stream)?;
                        }
                        let mlp_h_flat = slot.mlp_h.reshape((seq_len, self.cfg.hidden_size))?;
                        if !layer.moe.route_and_shexp_gate_into(
                            &mlp_h_flat,
                            &slot.topk_weights,
                            &slot.topk_ids,
                            &slot.shexp_gate,
                        )? {
                            let (topk_w, topk_i, shexp_g) =
                                layer.moe.route_and_shexp_gate(&mlp_h_flat)?;
                            let shexp_g = match shexp_g {
                                Some(sg) => sg,
                                None => layer.moe.shared_expert_gate.forward(&mlp_h_flat)?,
                            };
                            graph::copy_tensor_into(&topk_i, &slot.topk_ids, stream)?;
                            graph::copy_tensor_into(&topk_w, &slot.topk_weights, stream)?;
                            graph::copy_tensor_into(&shexp_g, &slot.shexp_gate, stream)?;
                        }
                        layer.moe.experts.begin_prepublished_route(
                            &slot.topk_ids,
                            &slot.topk_weights,
                            &slot.mlp_h,
                            seq_len,
                        );
                        let _ = layer.moe.experts.record_route_doorbell(
                            &slot.topk_ids,
                            &slot.topk_weights,
                            &slot.mlp_h,
                        )?;
                        let shared_raw = layer.moe.shared_expert.forward(&slot.mlp_h)?;
                        graph::copy_tensor_into(&shared_raw, &slot.shared_out, stream)?;
                    } else {
                        let kv = cache.kv_layer(i).ok_or_else(|| {
                            candle_core::Error::Msg(format!("HybridCache missing KV cache for layer {i}"))
                        })?;
                        let valid = matches!(slot.qsa_graphs[i], Some((b, _, _)) if b == qsa_key);
                        if !valid {
                            let mut has_doorbell = false;
                            let g = graph::capture_segment(stream, || {
                                let xn = if has_pending_norm {
                                    naiwa_attn::qwen4_exp::seed_hc_q8_key(&slot.attn_xn)?;
                                    slot.attn_xn.clone()
                                } else {
                                    layer.attn_hc.norm(&slot.res)?
                                };
                                let (h, attn_inject) = layer.attn_hc.mix_and_inject(&xn)?;
                                if let Some(tap_idx) = self.dflash_tap_index(i) {
                                    graph::copy_tensor_into(&h, &slot.aux_taps[tap_idx], stream)?;
                                }
                                let mixer_out = attn.forward(
                                    &h,
                                    &qsa_cos_sin,
                                    KvBackend::Standard(kv),
                                    qsa_meta,
                                    &qsa_step,
                                )?;
                                layer.attn_hc.combine_into(
                                    &slot.res,
                                    &mixer_out,
                                    &attn_inject,
                                    Some(&layer.mlp_hc),
                                    &slot.res_mid,
                                    Some(&slot.mlp_xn),
                                )?;
                                if !layer.mlp_hc.mix_and_inject_into(
                                    &slot.mlp_xn,
                                    &slot.mlp_h,
                                    &slot.mlp_inject,
                                )? {
                                    let (mlp_h, mlp_inject) =
                                        layer.mlp_hc.mix_and_inject(&slot.mlp_xn)?;
                                    graph::copy_tensor_into(&mlp_h, &slot.mlp_h, stream)?;
                                    graph::copy_tensor_into(&mlp_inject, &slot.mlp_inject, stream)?;
                                }
                                let mlp_h_flat = slot.mlp_h.reshape((seq_len, self.cfg.hidden_size))?;
                                if !layer.moe.route_and_shexp_gate_into(
                                    &mlp_h_flat,
                                    &slot.topk_weights,
                                    &slot.topk_ids,
                                    &slot.shexp_gate,
                                )? {
                                    let (topk_w, topk_i, shexp_g) =
                                        layer.moe.route_and_shexp_gate(&mlp_h_flat)?;
                                    let shexp_g = match shexp_g {
                                        Some(sg) => sg,
                                        None => layer.moe.shared_expert_gate.forward(&mlp_h_flat)?,
                                    };
                                    graph::copy_tensor_into(&topk_i, &slot.topk_ids, stream)?;
                                    graph::copy_tensor_into(&topk_w, &slot.topk_weights, stream)?;
                                    graph::copy_tensor_into(&shexp_g, &slot.shexp_gate, stream)?;
                                }
                                has_doorbell = layer.moe.experts.record_route_doorbell(
                                    &slot.topk_ids,
                                    &slot.topk_weights,
                                    &slot.mlp_h,
                                )?;
                                let shared_raw = layer.moe.shared_expert.forward(&slot.mlp_h)?;
                                graph::copy_tensor_into(&shared_raw, &slot.shared_out, stream)?;
                                Ok(())
                            })?;
                            slot.qsa_graphs[i] = Some((qsa_key, g, has_doorbell));
                        }
                        let (_, g, has_doorbell) = slot.qsa_graphs[i].as_ref().unwrap();
                        if *has_doorbell {
                            layer.moe.experts.begin_prepublished_route(
                                &slot.topk_ids,
                                &slot.topk_weights,
                                &slot.mlp_h,
                                seq_len,
                            );
                        }
                        graph::launch_graph(g)?;
                    }
                }
            }

            // `slot.mlp_h` was overwritten in place by the graph above (`shared_expert` already
            // executed inside `pre_moe` graph right behind `doorbell_d2h` into `slot.shared_out`!).
            naiwa_quant::clear_moe_q8_cache();
            let routed = layer
                .moe
                .experts
                .forward_raw(&slot.mlp_h, slot.topk_weights.clone(), &slot.topk_ids)?
                .reshape((1, seq_len, self.cfg.hidden_size))?;

            let next_hc = match self.layers.get(i + 1) {
                Some(next) if next.ple.is_none() => Some(&next.attn_hc),
                Some(_) => None,
                None => Some(&self.final_mixer),
            };
            layer.mlp_hc.combine_gated_add_into(
                &slot.res_mid,
                &routed,
                &slot.shared_out,
                &slot.shexp_gate,
                &slot.mlp_inject,
                next_hc,
                &slot.res,
                next_hc.is_some().then_some(&slot.attn_xn),
            )?;
        }

        let spec_hidden = capture_spec_hidden.then(|| slot.res.clone());

        if slot.tail_graph.is_none() {
            let g = graph::capture_segment(stream, || {
                let flat_xn = slot.attn_xn.reshape((seq_len, self.cfg.hc_hidden_size()))?;
                naiwa_attn::qwen4_exp::seed_hc_q8_key(&flat_xn)?;
                let xs_final = self.final_mixer.mix(&flat_xn)?;
                let logits = if logits_raw {
                    self.lm_head_forward_raw(&xs_final)?
                } else {
                    self.lm_head_forward(&xs_final)?
                };
                graph::copy_tensor_into(&logits, &slot.logits, stream)?;
                Ok(())
            })?;
            slot.tail_graph = Some(g);
        }
        graph::launch_graph(slot.tail_graph.as_ref().unwrap())?;

        let aux_hidden = if slot.aux_taps.is_empty() {
            None
        } else {
            let parts: Vec<Tensor> = slot
                .aux_taps
                .iter()
                .map(|t| t.reshape((seq_len, self.cfg.hidden_size)))
                .collect::<Result<Vec<_>>>()?;
            Some(Tensor::cat(&parts, 1)?)
        };

        Ok(ForwardOutput {
            logits: slot.logits.clone(),
            spec_hidden,
            last_final_hidden: None,
            aux_hidden,
            verify_stash,
        })
    }

    #[cfg(feature = "cuda")]
    fn try_forward_graphed(
        &self,
        xs: &Tensor,
        cos_sin: &(Tensor, Tensor),
        input: &ForwardInput<'_>,
        cache: &mut HybridCache,
        max_kv: usize,
        mode: QsaMode,
    ) -> Result<Option<ForwardOutput>> {
        let (_, seq_len, _) = xs.dims3()?;
        // Verify first GDN layer has value-major state with enough checkpoint lanes, and grab
        // stable cache pointers for identity invalidation.
        let mut gdn_ptr = 0u64;
        let has_kv_offload = cache.kv_offload().is_some();
        let mut qsa_ptr = if has_kv_offload { 1u64 } else { 0u64 };
        let mut active_lane = 0u32;
        let mut gdn_checked = false;
        for (i, layer) in self.layers.iter().enumerate() {
            match &layer.mixer {
                Mixer::Linear(_) if !gdn_checked => {
                    let Some(slots) = cache.gdn_layer_mut(i) else {
                        return Ok(None);
                    };
                    let st = &slots[0];
                    if !st.value_major || seq_len > st.checkpoint_lanes {
                        return Ok(None);
                    }
                    gdn_ptr = graph::raw_tensor_ptr(&st.recurrent_state)?;
                    active_lane = st.active_lane as u32;
                    gdn_checked = true;
                }
                Mixer::Attention(_) if qsa_ptr == 0 => {
                    if let Some((kc, _)) = cache.kv_layer(i) {
                        qsa_ptr = graph::raw_tensor_ptr(kc)?;
                    }
                }
                _ => {}
            }
            if gdn_checked && qsa_ptr != 0 {
                break;
            }
        }

        let key = GraphSlotKey {
            seq_len,
            logits_raw: input.logits_raw,
        };
        let mut guard = self.decode_graphs.lock().unwrap();
        guard.check_cache_identity((gdn_ptr, qsa_ptr));
        let max_blocks = cache.num_blocks().max(1);
        let slot = match guard.slots.entry(key) {
            std::collections::hash_map::Entry::Occupied(o) => o.into_mut(),
            std::collections::hash_map::Entry::Vacant(v) => v.insert(SeqGraphSlot::new(
                self.layers.len(),
                seq_len,
                self.cfg.hc_count,
                self.cfg.hidden_size,
                self.cfg.half_rot(),
                self.cfg.num_experts_per_tok,
                self.cfg.vocab_size,
                self.dflash_capture_layers.len(),
                max_blocks,
                self.dtype,
                input.logits_raw,
                &self.device,
            )?),
        };
        if slot.warmed_steps == 0 {
            // Run step 0 eagerly so all workspaces (HC_Q8, fast_mmvq, paged_attn, aux_cache) are
            // allocated before the first stream capture.
            slot.warmed_steps = 1;
            return Ok(None);
        }

        let kv_bucket = max_kv.saturating_sub(1) / 512;
        let is_sparse = mode != QsaMode::Dense;
        let qsa_key = (kv_bucket << 1) | usize::from(is_sparse);
        let graph_qsa_mode = if is_sparse {
            let bucket_max_ctx = ((kv_bucket + 1) * 512).min(cache.num_blocks() * cache.block_size());
            QsaMode::Sparse {
                max_blocks: (bucket_max_ctx / self.cfg.qsa.compress_ratio)
                    .max(self.cfg.qsa.budget / self.cfg.qsa.compress_ratio + 1),
            }
        } else {
            QsaMode::Dense
        };
        let need_capture = slot.tail_graph.is_none()
            || self.layers.iter().enumerate().any(|(i, l)| match &l.mixer {
                Mixer::Linear(_) => slot.gdn_graphs[i].is_none(),
                Mixer::Attention(_) => {
                    !has_kv_offload
                        && !matches!(slot.qsa_graphs[i], Some((b, _, _)) if b == qsa_key)
                }
            });

        let dev = self.device.as_cuda_device()?;
        let stream = dev.cuda_stream();
        if need_capture {
            // Ensure no Copy-stream DMA is in flight and no refcount-1 external Tensor is
            // dropped inside stream capture (which would invoke cuMemFreeAsync on an external ptr).
            self.device.synchronize()?;
            naiwa_attn::qwen4_exp::clear_hc_q8_cache();
            naiwa_quant::gguf::fast_mmvq::clear_q8_cache();
        }

        // Upload dynamic per-step inputs into fixed static buffers once before Layer 0.
        slot.update_step_inputs(&cos_sin.0, &cos_sin.1, input.paged_meta, active_lane, &stream)?;
        let res0 = xs.repeat((1, 1, self.cfg.hc_count))?;
        graph::copy_tensor_into(&res0, &slot.res, &stream)?;

        let qsa_meta = slot.paged_meta_for(input.paged_meta, kv_bucket, cache.block_size());
        self.run_graphed_slot(
            slot,
            input.tokens_host,
            input.seq_spans,
            input.cache_slots,
            &qsa_meta,
            qsa_key,
            graph_qsa_mode,
            seq_len,
            input.capture_spec_hidden,
            input.capture_verify_stash,
            input.logits_raw,
            None,
            cache,
            &stream,
        )
        .map(Some)
    }

    /// Snapshot full hybrid state (`KV + QSA aux + GDN + PLE + MTP KV`) for a completed prompt
    /// into host CPU RAM (zero VRAM).
    pub fn snapshot_prefix(
        &self,
        cache: &HybridCache,
        slot: usize,
        block_table: &[u32],
        tokens: Vec<u32>,
        last_final_hidden: &Tensor,
        last_spec_hidden: Option<&Tensor>,
    ) -> Result<HybridPrefixSnapshot> {
        let t0 = std::time::Instant::now();
        let num_blocks = tokens.len().div_ceil(cache.block_size());
        let used_blocks = &block_table[..num_blocks.min(block_table.len())];
        let (kv_layers, gdn_layers, ple_state) = cache.snapshot_state_to_cpu(slot, used_blocks)?;
        let t1 = std::time::Instant::now();
        let mut qsa_aux_layers = Vec::new();
        for (i, layer) in self.layers.iter().enumerate() {
            if let Mixer::Attention(attn) = &layer.mixer {
                if let Some((raw, bk)) =
                    attn.snapshot_aux_blocks(slot, used_blocks, cache.block_size())?
                {
                    qsa_aux_layers.push((i, raw, bk));
                }
            }
        }
        if let Some(mtp) = &self.mtp {
            if let Some((raw, bk)) =
                mtp.attn
                    .snapshot_aux_blocks(slot, used_blocks, cache.block_size())?
            {
                qsa_aux_layers.push((mtp.kv_layer_idx(), raw, bk));
            }
        }
        let t2 = std::time::Instant::now();
        let snap = HybridPrefixSnapshot {
            tokens,
            num_blocks: used_blocks.len(),
            kv_layers,
            qsa_aux_layers,
            gdn_layers,
            ple_state,
            last_final_hidden: last_final_hidden.contiguous()?.to_device(&Device::Cpu)?,
            last_spec_hidden: last_spec_hidden
                .map(|t| t.contiguous()?.to_device(&Device::Cpu))
                .transpose()?,
        };
        let t3 = std::time::Instant::now();
        tracing::debug!(
            kv_gdn_ple_ms = format_args!("{:.1}", (t1 - t0).as_secs_f64() * 1000.0),
            qsa_aux_ms = format_args!("{:.1}", (t2 - t1).as_secs_f64() * 1000.0),
            hidden_ms = format_args!("{:.1}", (t3 - t2).as_secs_f64() * 1000.0),
            total_ms = format_args!("{:.1}", (t3 - t0).as_secs_f64() * 1000.0),
            blocks = used_blocks.len(),
            "Hybrid prefix snapshot captured"
        );
        Ok(snap)
    }

    /// Restore a host-RAM [`HybridPrefixSnapshot`] into `(slot, block_table)` on device.
    pub fn restore_prefix(
        &self,
        cache: &mut HybridCache,
        slot: usize,
        block_table: &[u32],
        snap: &HybridPrefixSnapshot,
    ) -> Result<()> {
        let dst_blocks = &block_table[..snap.num_blocks.min(block_table.len())];
        cache.restore_state_from_cpu(
            slot,
            dst_blocks,
            &snap.kv_layers,
            &snap.gdn_layers,
            snap.ple_state.as_ref(),
        )?;
        for (layer_idx, raw_cpu, bk_cpu) in &snap.qsa_aux_layers {
            if let Some(layer) = self.layers.get(*layer_idx) {
                if let Mixer::Attention(attn) = &layer.mixer {
                    attn.restore_aux_blocks(slot, dst_blocks, cache.block_size(), raw_cpu, bk_cpu)?;
                }
            } else if let Some(mtp) = &self.mtp {
                if *layer_idx == mtp.kv_layer_idx() {
                    mtp.attn.restore_aux_blocks(
                        slot,
                        dst_blocks,
                        cache.block_size(),
                        raw_cpu,
                        bk_cpu,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Run one Built-in MTP drafter step (warm-up chunk or chained draft token).
    pub fn forward_mtp(
        &self,
        input: &MtpForwardInput<'_>,
        cache: &HybridCache,
    ) -> Result<MtpForwardOutput> {
        #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
        let mtp = self
            .mtp
            .as_ref()
            .ok_or_else(|| candle_core::Error::msg("MTP head is not loaded"))?;
        let backend = if let Some(offload) = cache.kv_offload() {
            KvBackend::Offloaded {
                cache: offload,
                layer_idx: mtp.kv_layer_idx(),
                block_size: cache.block_size(),
            }
        } else {
            let kv = cache.kv_layer(mtp.kv_layer_idx()).ok_or_else(|| {
                candle_core::Error::msg("HybridCache missing KV cache for MTP head")
            })?;
            KvBackend::Standard(kv)
        };
        mtp.forward(input, backend, cache.max_seqs())
    }

    /// Zero-allocation host-driven CUDA-graphed greedy `blk.40` MTP draft step (`rows in 1..=4`,
    /// `cache_slot == 0`, `Dense` QSA mode, `BF16`): eliminates `bm.build_meta`, `pos_t`, `embeds`
    /// GPU allocs, `compute_cos_sin` GPU kernels, and 2nd D2H sync! Returns `Ok(None)` if ineligible
    /// or warming up on step 0.
    /// Launch a zero-allocation host-driven CUDA-graphed greedy `blk.40` MTP draft step
    /// asynchronously and return a [`PendingMtpDraft`] handle without blocking the host,
    /// allowing the caller to overlap CPU detokenization / SSE streaming behind GPU execution!
    #[allow(clippy::too_many_arguments)]
    pub fn launch_mtp_draft_greedy_host(
        &self,
        tokens_host: &[u32],
        target_hidden: &Tensor,
        start_pos: usize,
        block_table: &[u32],
        cache: &HybridCache,
        draft_vocab: usize,
    ) -> Result<Option<PendingMtpDraft>> {
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (tokens_host, target_hidden, start_pos, block_table, cache, draft_vocab);
            return Ok(None);
        }
        #[cfg(feature = "cuda")]
        {
            let Some(mtp) = self.mtp.as_ref() else {
                candle_core::bail!("MTP head is not loaded");
            };
            let rows = tokens_host.len();
            let kv_len = start_pos + rows;
            let eff_vocab = draft_vocab.min(self.cfg.vocab_size).max(1);
            let mode = QsaMode::for_max_kv_len(&mtp.qsa, kv_len);
            if !self.device.is_cuda()
                || !graph::graphs_enabled()
                || self.device.as_cuda_device()?.cuda_stream().context().is_event_tracking()
                || !(1..=4).contains(&rows)
                || mode != QsaMode::Dense
                || cache.kv_offload().is_some()
                || self.dtype != DType::BF16
            {
                return Ok(None);
            }
            let Some(kv) = cache.kv_layer(mtp.kv_layer_idx()) else {
                return Ok(None);
            };
            let mut embeds_bf16 = Vec::new();
            if !self.embed_tokens.embedding_dequant_host_bf16(tokens_host, &mut embeds_bf16)? {
                return Ok(None);
            }

            let mut gdn_ptr = 0u64;
            let mut qsa_ptr = 0u64;
            for (i, layer) in self.layers.iter().enumerate() {
                match &layer.mixer {
                    Mixer::Linear(_) if gdn_ptr == 0 => {
                        if let Some(st) = cache.gdn_layer(i).and_then(|s| s.first()) {
                            gdn_ptr = graph::raw_tensor_ptr(&st.recurrent_state)?;
                        }
                    }
                    Mixer::Attention(_) if qsa_ptr == 0 => {
                        if let Some((kc, _)) = cache.kv_layer(i) {
                            qsa_ptr = graph::raw_tensor_ptr(kc)?;
                        }
                    }
                    _ => {}
                }
                if gdn_ptr != 0 && qsa_ptr != 0 {
                    break;
                }
            }

            let mut guard = self.decode_graphs.lock().unwrap();
            guard.check_cache_identity((gdn_ptr, qsa_ptr));
            let key = graph::MtpGraphKey {
                rows,
                draft_vocab: eff_vocab,
            };
            let max_blocks = cache.num_blocks().max(1);
            let slot = match guard.mtp_slots.entry(key) {
                std::collections::hash_map::Entry::Occupied(o) => o.into_mut(),
                std::collections::hash_map::Entry::Vacant(v) => v.insert(
                    graph::MtpGraphSlot::new(
                        rows,
                        self.cfg.hc_count,
                        self.cfg.hidden_size,
                        self.cfg.half_rot(),
                        max_blocks,
                        self.dtype,
                        &self.device,
                    )?,
                ),
            };
            if slot.warmed_steps == 0 {
                // Let eager fallback warm workspaces once on step 0.
                return Ok(None);
            }

            let kv_bucket = kv_len.saturating_sub(1) / 512;
            let dev = self.device.as_cuda_device()?;
            let stream = dev.cuda_stream();
            let pos_host: [u32; 4] = [
                start_pos as u32,
                (start_pos + 1) as u32,
                (start_pos + 2) as u32,
                (start_pos + 3) as u32,
            ];
            let mut cos_bf16 = Vec::new();
            let mut sin_bf16 = Vec::new();
            mtp.rotary_emb
                .compute_cos_sin_host_bf16(&pos_host[..rows], &mut cos_bf16, &mut sin_bf16);
            slot.update_inputs_host(
                &embeds_bf16,
                target_hidden,
                &cos_bf16,
                &sin_bf16,
                start_pos,
                rows,
                block_table,
                cache.block_size(),
                &stream,
            )?;

            let valid = matches!(slot.graph, Some((b, _)) if b == kv_bucket);
            if !valid {
                let qsa_meta =
                    slot.paged_meta_host(kv_len, rows, block_table, kv_bucket, cache.block_size());
                let qsa_cos_sin = (slot.cos.clone(), slot.sin.clone());
                let dummy_pos = Tensor::zeros((1, rows), DType::U32, &self.device)?;
                let g = graph::capture_segment(&stream, || {
                    let mtp_in = MtpForwardInput {
                        input_embeds: &slot.input_embeds,
                        target_hidden: &slot.target_hidden,
                        position_ids: &dummy_pos,
                        cache_slots: &[0],
                        paged_meta: &qsa_meta,
                        chunk_spans: None,
                    };
                    let out = mtp.forward_with_cos_sin(
                        &mtp_in,
                        &qsa_cos_sin,
                        KvBackend::Standard(kv),
                        cache.max_seqs(),
                    )?;
                    let last_h = out
                        .logits_hidden
                        .narrow(1, rows - 1, 1)?
                        .reshape((1, self.cfg.hidden_size))?;
                    let logits = self.lm_head_forward_shortlist_raw(&last_h, eff_vocab)?;
                    let top3_t = naiwa_attn::qwen4_exp::topk3_rows_with_prob(&logits)?;
                    let last_chain = out.chain_hidden.narrow(1, rows - 1, 1)?;
                    graph::copy_tensor_into(&last_chain, &slot.chain_hidden, &stream)?;
                    graph::copy_tensor_into(&top3_t, &slot.draft_out_u32, &stream)?;
                    Ok(())
                })?;
                slot.graph = Some((kv_bucket, g));
            }
            graph::launch_graph(&slot.graph.as_ref().unwrap().1)?;
            Ok(Some(PendingMtpDraft {
                draft_out_u32: slot.draft_out_u32.clone(),
                chain_hidden: slot.chain_hidden.clone(),
            }))
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_mtp_draft_greedy_host(
        &self,
        tokens_host: &[u32],
        target_hidden: &Tensor,
        start_pos: usize,
        block_table: &[u32],
        cache: &HybridCache,
        draft_vocab: usize,
    ) -> Result<Option<([(u32, f32); 3], Tensor)>> {
        self.launch_mtp_draft_greedy_host(
            tokens_host,
            target_hidden,
            start_pos,
            block_table,
            cache,
            draft_vocab,
        )?
        .map(PendingMtpDraft::finish)
        .transpose()
    }

    /// Fast CUDA-graphed greedy `blk.40` MTP draft step (`rows in 1..=4`, `cache_slots == [0]`,
    /// `Dense` QSA mode): runs `blk.40` + shortlist `lm_head` (`draft_vocab` rows) +
    /// `topk3_rows_with_prob` in 1 single `cuGraphLaunch` (~0.30 ms!), returning
    /// `(top3_tokens_and_probs, last_chain_hidden)`.
    pub fn forward_mtp_draft_greedy(
        &self,
        input: &MtpForwardInput<'_>,
        cache: &HybridCache,
        draft_vocab: usize,
    ) -> Result<([(u32, f32); 3], Tensor)> {
        #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
        let mtp = self
            .mtp
            .as_ref()
            .ok_or_else(|| candle_core::Error::msg("MTP head is not loaded"))?;
        #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
        let (batch, rows, _) = input.input_embeds.dims3()?;
        let eff_vocab = draft_vocab.min(self.cfg.vocab_size).max(1);
        #[cfg(feature = "cuda")]
        let max_kv = match input.chunk_spans {
            Some((_, kv_lens)) => kv_lens.iter().copied().max().unwrap_or(0),
            None => input.paged_meta.max_context_len,
        };
        #[cfg(feature = "cuda")]
        let mode = QsaMode::for_max_kv_len(&mtp.qsa, max_kv);

        #[cfg(feature = "cuda")]
        if self.device.is_cuda()
            && graph::graphs_enabled()
            && !self.device.as_cuda_device()?.cuda_stream().context().is_event_tracking()
            && batch == 1
            && (1..=4).contains(&rows)
            && input.cache_slots == [0]
            && mode == QsaMode::Dense
            && cache.kv_offload().is_none()
            && matches!(self.dtype, DType::BF16 | DType::F16)
        {
            if let Some(kv) = cache.kv_layer(mtp.kv_layer_idx()) {
                let mut gdn_ptr = 0u64;
                let mut qsa_ptr = 0u64;
                for (i, layer) in self.layers.iter().enumerate() {
                    match &layer.mixer {
                        Mixer::Linear(_) if gdn_ptr == 0 => {
                            if let Some(st) = cache.gdn_layer(i).and_then(|s| s.first()) {
                                gdn_ptr = graph::raw_tensor_ptr(&st.recurrent_state)?;
                            }
                        }
                        Mixer::Attention(_) if qsa_ptr == 0 => {
                            if let Some((kc, _)) = cache.kv_layer(i) {
                                qsa_ptr = graph::raw_tensor_ptr(kc)?;
                            }
                        }
                        _ => {}
                    }
                    if gdn_ptr != 0 && qsa_ptr != 0 {
                        break;
                    }
                }
                let mut guard = self.decode_graphs.lock().unwrap();
                guard.check_cache_identity((gdn_ptr, qsa_ptr));
                let key = graph::MtpGraphKey {
                    rows,
                    draft_vocab: eff_vocab,
                };
                let max_blocks = cache.num_blocks().max(1);
                let slot = match guard.mtp_slots.entry(key) {
                    std::collections::hash_map::Entry::Occupied(o) => o.into_mut(),
                    std::collections::hash_map::Entry::Vacant(v) => v.insert(
                        graph::MtpGraphSlot::new(
                            rows,
                            self.cfg.hc_count,
                            self.cfg.hidden_size,
                            self.cfg.half_rot(),
                            max_blocks,
                            self.dtype,
                            &self.device,
                        )?,
                    ),
                };
                if slot.warmed_steps > 0 {
                    let kv_bucket = max_kv.saturating_sub(1) / 512;
                    let dev = self.device.as_cuda_device()?;
                    let stream = dev.cuda_stream();
                    let cos_sin = mtp
                        .rotary_emb
                        .compute_cos_sin(input.position_ids, self.dtype)?;
                    slot.update_inputs(
                        input.input_embeds,
                        input.target_hidden,
                        &cos_sin.0,
                        &cos_sin.1,
                        input.paged_meta,
                        &stream,
                    )?;
                    let valid = matches!(slot.graph, Some((b, _)) if b == kv_bucket);
                    if !valid {
                        let qsa_meta =
                            slot.paged_meta_for(input.paged_meta, kv_bucket, cache.block_size());
                        let qsa_cos_sin = (slot.cos.clone(), slot.sin.clone());
                        let g = graph::capture_segment(&stream, || {
                            let mtp_in = MtpForwardInput {
                                input_embeds: &slot.input_embeds,
                                target_hidden: &slot.target_hidden,
                                position_ids: input.position_ids,
                                cache_slots: &[0],
                                paged_meta: &qsa_meta,
                                chunk_spans: None,
                            };
                            let out = mtp.forward_with_cos_sin(
                                &mtp_in,
                                &qsa_cos_sin,
                                KvBackend::Standard(kv),
                                cache.max_seqs(),
                            )?;
                            let last_h = out
                                .logits_hidden
                                .narrow(1, rows - 1, 1)?
                                .reshape((1, self.cfg.hidden_size))?;
                            let logits = self.lm_head_forward_shortlist_raw(&last_h, eff_vocab)?;
                            let top3_t = naiwa_attn::qwen4_exp::topk3_rows_with_prob(&logits)?;
                            let last_chain = out.chain_hidden.narrow(1, rows - 1, 1)?;
                            graph::copy_tensor_into(&last_chain, &slot.chain_hidden, &stream)?;
                            graph::copy_tensor_into(&top3_t, &slot.draft_out_u32, &stream)?;
                            Ok(())
                        })?;
                        slot.graph = Some((kv_bucket, g));
                    }
                    graph::launch_graph(&slot.graph.as_ref().unwrap().1)?;
                    let v = slot.draft_out_u32.to_vec1::<u32>()?;
                    let top3 = [
                        (v[0], f32::from_bits(v[1])),
                        (v[2], f32::from_bits(v[3])),
                        (v[4], f32::from_bits(v[5])),
                    ];
                    return Ok((top3, slot.chain_hidden.clone()));
                }
                slot.warmed_steps = 1;
            }
        }

        // Eager fallback (also runs once on step 0 to warm workspaces before graph capture).
        let out = self.forward_mtp(input, cache)?;
        let last_h = out
            .logits_hidden
            .narrow(1, rows - 1, 1)?
            .reshape((1, self.cfg.hidden_size))?;
        let logits = self.lm_head_forward_shortlist_raw(&last_h, eff_vocab)?;
        #[cfg(feature = "cuda")]
        let top3 = if logits.device().is_cuda() {
            let v = naiwa_attn::qwen4_exp::topk3_rows_with_prob(&logits)?
                .flatten_all()?
                .to_vec1::<u32>()?;
            [
                (v[0], f32::from_bits(v[1])),
                (v[2], f32::from_bits(v[3])),
                (v[4], f32::from_bits(v[5])),
            ]
        } else {
            let v = logits.to_dtype(DType::F32)?.squeeze(0)?.to_vec1::<f32>()?;
            topk3_and_prob_cpu(&v)
        };
        #[cfg(not(feature = "cuda"))]
        let top3 = {
            let v = logits.to_dtype(DType::F32)?.squeeze(0)?.to_vec1::<f32>()?;
            topk3_and_prob_cpu(&v)
        };
        let last_chain = out.chain_hidden.narrow(1, rows - 1, 1)?.contiguous()?;
        Ok((top3, last_chain))
    }

    /// Bit-exact rollback of GDN + PLE recurrent states after partial MTP speculative rejection.
    ///
    /// `rows` contains `(batch_idx, keep_tokens)` pairs for sequences that rejected a suffix.
    pub fn rollback_recurrent_prefixes(
        &self,
        cache: &mut HybridCache,
        stash: &RecurrentVerifyStash,
        rows: &[(usize, usize)],
    ) -> Result<()> {
        if rows.is_empty() {
            return Ok(());
        }
        for (layer_idx, layer_stashes) in &stash.gdn_layers {
            let Mixer::Linear(gdn) = &self.layers[*layer_idx].mixer else {
                continue;
            };
            let layer_slots = cache.gdn_layer_mut(*layer_idx).ok_or_else(|| {
                candle_core::Error::Msg(format!(
                    "HybridCache missing GDN state for layer {layer_idx}"
                ))
            })?;
            for &(batch_idx, keep) in rows {
                let slot = stash.slots[batch_idx];
                gdn.replay_prefix(&mut layer_slots[slot], &layer_stashes[batch_idx], keep)?;
            }
        }
        if let (Some(ple_stash), Some(ple_cfg)) = (&stash.ple, &self.cfg.ple) {
            cache.rollback_ple(ple_stash, &stash.slots, rows, ple_cfg)?;
        }
        Ok(())
    }

    /// Commit an arbitrary accepted branch (`accepted_nodes`, e.g. `[0, 3]` or `[0, 1, 3]`) from
    /// a speculative tree verify step: selects the winning GDN checkpoint lane in O(1), compacts
    /// non-contiguous QSA KV slots in-place, and replays only the accepted nodes into PLE state.
    pub fn commit_tree_branch(
        &self,
        cache: &mut HybridCache,
        stash: &RecurrentVerifyStash,
        block_table: &[u32],
        prev_kv_len: usize,
        accepted_nodes: &[usize],
    ) -> Result<()> {
        let slot = stash.slots[0];
        let last_node = *accepted_nodes.last().unwrap_or(&0);
        for (layer_idx, _) in &stash.gdn_layers {
            if let Some(layer_slots) = cache.gdn_layer_mut(*layer_idx) {
                layer_slots[slot].active_lane = last_node;
            }
        }
        let block_size = cache.block_size();
        for (i, layer) in self.layers.iter().enumerate() {
            if matches!(layer.mixer, Mixer::Attention(_)) {
                if let Some((kc, vc)) = cache.kv_layer(i) {
                    for (pos_idx, &node_idx) in accepted_nodes.iter().enumerate() {
                        if node_idx != pos_idx {
                            let src_pos = prev_kv_len + node_idx;
                            let dst_pos = prev_kv_len + pos_idx;
                            let src_slot = block_table[src_pos / block_size] as i64
                                * block_size as i64
                                + (src_pos % block_size) as i64;
                            let dst_slot = block_table[dst_pos / block_size] as i64
                                * block_size as i64
                                + (dst_pos % block_size) as i64;
                            naiwa_attn::copy_kv_slot(kc, vc, src_slot, dst_slot)?;
                        }
                    }
                }
            }
        }
        if let (Some(ple_stash), Some(ple_cfg)) = (&stash.ple, &self.cfg.ple) {
            cache.commit_ple_tree_path(ple_stash, slot, accepted_nodes, ple_cfg)?;
        }
        Ok(())
    }
}

fn topk3_and_prob_cpu(v: &[f32]) -> [(u32, f32); 3] {
    let mut top = [(0u32, f32::NEG_INFINITY); 3];
    for (i, &x) in v.iter().enumerate() {
        if x > top[2].1 {
            top[2] = (i as u32, x);
            if top[2].1 > top[1].1 {
                top.swap(1, 2);
                if top[1].1 > top[0].1 {
                    top.swap(0, 1);
                }
            }
        }
    }
    let max_v = top[0].1;
    let sum: f32 = v.iter().map(|&x| (x - max_v).exp()).sum();
    let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
    [
        (top[0].0, (top[0].1 - max_v).exp() * inv),
        (top[1].0, (top[1].1 - max_v).exp() * inv),
        (top[2].0, (top[2].1 - max_v).exp() * inv),
    ]
}
