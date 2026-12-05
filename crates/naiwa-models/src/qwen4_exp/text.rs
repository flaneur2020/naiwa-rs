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
    device: Device,
    dtype: DType,
    #[cfg(feature = "cuda")]
    decode_graphs: Mutex<DecodeGraphCache>,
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
            && (1..=4).contains(&seq_len)
            && input.cache_slots == [0]
            && input.seq_spans == [(0, seq_len)]
            && mode == QsaMode::Dense
            && input.logit_indices.is_none()
            && cache.kv_offload().is_none()
            && self.cfg.gdn.head_k_dim == 128
            && self.cfg.gdn.head_v_dim == 128
            && matches!(self.dtype, DType::BF16 | DType::F16)
        {
            if let Some(out) = self.try_forward_graphed(&xs, &cos_sin, input, cache, max_kv)? {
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

        Ok(ForwardOutput {
            logits,
            spec_hidden,
            last_final_hidden,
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
    ) -> Result<Option<ForwardOutput>> {
        let (_, seq_len, _) = xs.dims3()?;
        // Verify first GDN layer has value-major state with enough checkpoint lanes, and grab
        // stable cache pointers for identity invalidation.
        let mut gdn_ptr = 0u64;
        let mut qsa_ptr = 0u64;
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
        let need_capture = slot.tail_graph.is_none()
            || self.layers.iter().enumerate().any(|(i, l)| match &l.mixer {
                Mixer::Linear(_) => slot.gdn_graphs[i].is_none(),
                Mixer::Attention(_) => {
                    !matches!(slot.qsa_graphs[i], Some((b, _)) if b == kv_bucket)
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
        let qsa_cos_sin = (slot.cos.clone(), slot.sin.clone());
        let qsa_layout = naiwa_attn::qwen4_exp::TokenLayout::rectangular(1, seq_len);
        let qsa_step = QsaStep {
            mode: QsaMode::Dense,
            layout: Some(&qsa_layout),
            cache_slots_dev: None,
            max_seqs: cache.max_seqs(),
        };

        let mut verify_stash = input.capture_verify_stash.then(|| RecurrentVerifyStash {
            slots: input.cache_slots.to_vec(),
            gdn_layers: Vec::new(),
            ple: None,
        });

        let mut ple_prefetch = self.cfg.ple.as_ref().and_then(|ple_cfg| {
            let ple_layer = self.layers.get(ple_cfg.layer_idx)?.ple.as_ref()?;
            let ple_states = cache.ple_states()?;
            ple_layer.begin_prefetch(input.tokens_host, input.seq_spans, input.cache_slots, ple_states)
        });

        for (i, layer) in self.layers.iter().enumerate() {
            if let Some(ple) = &layer.ple {
                let ple_states = cache
                    .ple_states_mut()
                    .ok_or_else(|| candle_core::Error::msg("HybridCache missing PLE states"))?;
                let mut ple_stash = None;
                let ple_res = ple.forward(
                    &slot.res,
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
                graph::copy_tensor_into(&ple_res, &slot.res, &stream)?;
            }

            let has_pending_norm = i > 0 && layer.ple.is_none();
            match &layer.mixer {
                Mixer::Linear(gdn) => {
                    let gdn_slots = cache.gdn_layer_mut(i).ok_or_else(|| {
                        candle_core::Error::Msg(format!("HybridCache missing GDN state for layer {i}"))
                    })?;
                    let gdn_state = &mut gdn_slots[0];
                    if slot.gdn_graphs[i].is_none() {
                        let g = graph::capture_segment(&stream, || {
                            let xn = if has_pending_norm {
                                slot.attn_xn.clone()
                            } else {
                                layer.attn_hc.norm(&slot.res)?
                            };
                            let (h, attn_inject) = layer.attn_hc.mix_and_inject(&xn)?;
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
                            let (mlp_h, mlp_inject) = layer.mlp_hc.mix_and_inject(&slot.mlp_xn)?;
                            let mlp_h_flat = mlp_h.reshape((seq_len, self.cfg.hidden_size))?;
                            let (topk_w, topk_i, shexp_g) =
                                layer.moe.route_and_shexp_gate(&mlp_h_flat)?;
                            let shexp_g = match shexp_g {
                                Some(sg) => sg,
                                None => layer.moe.shared_expert_gate.forward(&mlp_h_flat)?,
                            };
                            graph::copy_tensor_into(&mlp_h, &slot.mlp_h, &stream)?;
                            graph::copy_tensor_into(&mlp_inject, &slot.mlp_inject, &stream)?;
                            graph::copy_tensor_into(&topk_i, &slot.topk_ids, &stream)?;
                            graph::copy_tensor_into(&topk_w, &slot.topk_weights, &stream)?;
                            graph::copy_tensor_into(&shexp_g, &slot.shexp_gate, &stream)?;
                            Ok(())
                        })?;
                        slot.gdn_graphs[i] = Some(g);
                    }
                    graph::launch_graph(slot.gdn_graphs[i].as_ref().unwrap())?;
                    gdn_state.active_lane = if input.capture_verify_stash {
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
                    let kv = cache.kv_layer(i).ok_or_else(|| {
                        candle_core::Error::Msg(format!("HybridCache missing KV cache for layer {i}"))
                    })?;
                    let valid = matches!(slot.qsa_graphs[i], Some((b, _)) if b == kv_bucket);
                    if !valid {
                        let g = graph::capture_segment(&stream, || {
                            let xn = if has_pending_norm {
                                slot.attn_xn.clone()
                            } else {
                                layer.attn_hc.norm(&slot.res)?
                            };
                            let (h, attn_inject) = layer.attn_hc.mix_and_inject(&xn)?;
                            let mixer_out = attn.forward(
                                &h,
                                &qsa_cos_sin,
                                KvBackend::Standard(kv),
                                &qsa_meta,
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
                            let (mlp_h, mlp_inject) = layer.mlp_hc.mix_and_inject(&slot.mlp_xn)?;
                            let mlp_h_flat = mlp_h.reshape((seq_len, self.cfg.hidden_size))?;
                            let (topk_w, topk_i, shexp_g) =
                                layer.moe.route_and_shexp_gate(&mlp_h_flat)?;
                            let shexp_g = match shexp_g {
                                Some(sg) => sg,
                                None => layer.moe.shared_expert_gate.forward(&mlp_h_flat)?,
                            };
                            graph::copy_tensor_into(&mlp_h, &slot.mlp_h, &stream)?;
                            graph::copy_tensor_into(&mlp_inject, &slot.mlp_inject, &stream)?;
                            graph::copy_tensor_into(&topk_i, &slot.topk_ids, &stream)?;
                            graph::copy_tensor_into(&topk_w, &slot.topk_weights, &stream)?;
                            graph::copy_tensor_into(&shexp_g, &slot.shexp_gate, &stream)?;
                            Ok(())
                        })?;
                        slot.qsa_graphs[i] = Some((kv_bucket, g));
                    }
                    graph::launch_graph(&slot.qsa_graphs[i].as_ref().unwrap().1)?;
                }
            }

            // `slot.mlp_h` was overwritten in place by the graph above: invalidate MoE Q8 cache
            // so `shared_mlp` quantizes this layer's fresh activations and routed MoE reuses them.
            naiwa_quant::clear_moe_q8_cache();
            let mlp_h_flat = slot.mlp_h.reshape((seq_len, self.cfg.hidden_size))?;
            let moe_out = layer.moe.forward_routed_and_shared(
                &slot.mlp_h,
                &mlp_h_flat,
                slot.topk_weights.clone(),
                &slot.topk_ids,
                Some(slot.shexp_gate.clone()),
            )?;

            let next_hc = match self.layers.get(i + 1) {
                Some(next) if next.ple.is_none() => Some(&next.attn_hc),
                Some(_) => None,
                None => Some(&self.final_mixer),
            };
            layer.mlp_hc.combine_into(
                &slot.res_mid,
                &moe_out,
                &slot.mlp_inject,
                next_hc,
                &slot.res,
                next_hc.is_some().then_some(&slot.attn_xn),
            )?;
        }

        let spec_hidden = if input.capture_spec_hidden {
            Some(slot.res.copy()?)
        } else {
            None
        };

        if slot.tail_graph.is_none() {
            let g = graph::capture_segment(&stream, || {
                let flat_xn = slot.attn_xn.reshape((seq_len, self.cfg.hc_hidden_size()))?;
                let xs_final = self.final_mixer.mix(&flat_xn)?;
                let logits = if input.logits_raw {
                    self.lm_head_forward_raw(&xs_final)?
                } else {
                    self.lm_head_forward(&xs_final)?
                };
                graph::copy_tensor_into(&logits, &slot.logits, &stream)?;
                Ok(())
            })?;
            slot.tail_graph = Some(g);
        }
        graph::launch_graph(slot.tail_graph.as_ref().unwrap())?;

        Ok(Some(ForwardOutput {
            logits: slot.logits.clone(),
            spec_hidden,
            last_final_hidden: None,
            verify_stash,
        }))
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
}
