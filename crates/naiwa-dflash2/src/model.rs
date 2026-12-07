//! `DFlash2DraftModel`: 5-layer causal sliding-window GQA transformer with grouped dynamic
//! 2-tap convolutions (`DFlashGroupedConv`) and host-resident bilinear `CandidateSelector`.
//!
//! On CUDA, all 5 layers use fused kernels (`dflash_grouped_conv`, `fast_mmvq::fused_qkv`,
//! `dflash_qk_norm_rope_inplace`, `dflash_causal_gqa`, `dflash_add_rmsnorm`, `fast_mmvq::fused_glu`)
//! and are captured end-to-end (including `self.norm` and `selector.hidden_projection`) into a
//! single `CudaGraph` replayed with one `cuGraphLaunch`.

use std::path::Path;
use std::sync::Arc;
#[cfg(feature = "cuda")]
use std::sync::Mutex;

use anyhow::Result;
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::ops::{rms_norm, silu};
use naiwa_attn::{sdpa_forward, RotaryEmbedding, SdpaParams};
use naiwa_quant::QLinear;
use tracing::info;

use crate::cache::DFlash2KvCache;
use crate::config::DFlash2Config;
use crate::safetensors::{DFlash2Quant, SafetensorsFile};
use crate::selector::HostCandidateSelector;

/// Grouped dynamic K-tap depthwise convolution wrapping each DFlash2 sublayer.
///
/// Exact match to SGLang `DFlashGroupedConv`:
/// `out[t, g, r] = sum_{j=0..taps, j<=t} (base[side, j, g*GS+r] + delta[t, side, j, g]) * x[t - j, g, r]`.
struct GroupedConv {
    /// `[taps, num_groups, group_size]` in F32 (~16 KB per side).
    base_side0: Tensor,
    base_side1: Tensor,
    /// `[2 * taps * num_groups, hidden_size]`
    kernel_projection: QLinear,
    taps: usize,
    num_groups: usize,
    group_size: usize,
    vram_bytes: usize,
}

impl GroupedConv {
    fn load(
        file: &SafetensorsFile,
        prefix: &str,
        cfg: &DFlash2Config,
        quant: DFlash2Quant,
        device: &Device,
    ) -> Result<Self> {
        let taps = cfg.conv_kernel_size;
        let num_groups = cfg.num_conv_groups();
        let group_size = cfg.conv_group_size;
        let base = file.load_tensor(&format!("{prefix}.base_kernel"), DType::F32, device)?;
        let base = base.reshape((2, taps, num_groups, group_size))?;
        let base_side0 = base.i(0)?.contiguous()?;
        let base_side1 = base.i(1)?.contiguous()?;
        let (kernel_projection, proj_bytes) =
            file.load_linear(&format!("{prefix}.kernel_projection.weight"), quant, device)?;
        let base_bytes = 2 * taps * cfg.hidden_size * 4;
        Ok(Self {
            base_side0,
            base_side1,
            kernel_projection,
            taps,
            num_groups,
            group_size,
            vram_bytes: proj_bytes + base_bytes,
        })
    }

    fn convolve_cpu(
        &self,
        x: &Tensor,
        coeffs: &Tensor, // [M, 2 * taps * num_groups]
        base: &Tensor,   // [taps, num_groups, group_size] F32
        side: usize,
    ) -> candle_core::Result<Tensor> {
        let (m, h) = x.dims2()?;
        let dtype = x.dtype();
        let g = self.num_groups;
        let gs = self.group_size;
        let delta = coeffs
            .reshape((m, 2, self.taps, g))?
            .i((.., side, .., ..))?
            .contiguous()?;
        let x_f = x.to_dtype(DType::F32)?.reshape((m, g, gs))?;
        let d_f = delta.to_dtype(DType::F32)?.unsqueeze(3)?; // [M, taps, G, 1]
        let b0 = base.i(0)?.unsqueeze(0)?; // [1, G, GS]
        let d0 = d_f.i((.., 0, .., ..))?; // [M, G, 1]
        let mut acc = b0.broadcast_add(&d0)?.broadcast_mul(&x_f)?;
        for tap in 1..self.taps {
            if m <= tap {
                break;
            }
            let zeros = Tensor::zeros((tap, g, gs), DType::F32, x.device())?;
            let shifted = Tensor::cat(&[&zeros, &x_f.narrow(0, 0, m - tap)?], 0)?;
            let bt = base.i(tap)?.unsqueeze(0)?;
            let dt = d_f.i((.., tap, .., ..))?;
            acc = (acc + bt.broadcast_add(&dt)?.broadcast_mul(&shifted)?)?;
        }
        acc.reshape((m, h))?.to_dtype(dtype)
    }

    /// Convolve sublayer input (side 0) and return `(convolved_input, raw_coeffs)`.
    fn prepare(&self, x: &Tensor) -> candle_core::Result<(Tensor, Tensor)> {
        let coeffs = self.kernel_projection.forward(x)?;
        #[cfg(feature = "cuda")]
        if x.device().is_cuda() {
            let out = naiwa_attn::qwen4_exp::dflash_grouped_conv(
                x,
                &coeffs,
                &self.base_side0,
                self.taps,
                self.num_groups,
                self.group_size,
                0,
            )?;
            return Ok((out, coeffs));
        }
        let out = self.convolve_cpu(x, &coeffs, &self.base_side0, 0)?;
        Ok((out, coeffs))
    }

    /// Convolve sublayer output (side 1) with the raw coefficients produced by `prepare`.
    fn finish(&self, x: &Tensor, coeffs: &Tensor) -> candle_core::Result<Tensor> {
        #[cfg(feature = "cuda")]
        if x.device().is_cuda() {
            return naiwa_attn::qwen4_exp::dflash_grouped_conv(
                x,
                coeffs,
                &self.base_side1,
                self.taps,
                self.num_groups,
                self.group_size,
                1,
            );
        }
        self.convolve_cpu(x, coeffs, &self.base_side1, 1)
    }
}

struct DFlash2Attention {
    q_proj: QLinear,
    k_proj: QLinear,
    v_proj: QLinear,
    o_proj: QLinear,
    q_norm: Tensor, // [head_dim] BF16
    k_norm: Tensor, // [head_dim] BF16
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rms_eps: f32,
    v_scale: Option<f64>,
    sdpa_params: SdpaParams,
    vram_bytes: usize,
}

impl DFlash2Attention {
    fn load(
        file: &SafetensorsFile,
        prefix: &str,
        cfg: &DFlash2Config,
        quant: DFlash2Quant,
        device: &Device,
    ) -> Result<Self> {
        let (q_proj, qb) = file.load_linear(&format!("{prefix}.q_proj.weight"), quant, device)?;
        let (k_proj, kb) = file.load_linear(&format!("{prefix}.k_proj.weight"), quant, device)?;
        let (v_proj, vb) = file.load_linear(&format!("{prefix}.v_proj.weight"), quant, device)?;
        let (o_proj, ob) = file.load_linear(&format!("{prefix}.o_proj.weight"), quant, device)?;
        let q_norm = file.load_tensor(&format!("{prefix}.q_norm.weight"), DType::BF16, device)?;
        let k_norm = file.load_tensor(&format!("{prefix}.k_norm.weight"), DType::BF16, device)?;
        let sdpa_params = SdpaParams {
            n_kv_groups: cfg.num_attention_heads / cfg.num_key_value_heads,
            softmax_scale: (cfg.head_dim as f32).recip().sqrt(),
            softcap: None,
        };
        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            num_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            rms_eps: cfg.rms_norm_eps as f32,
            v_scale: cfg.attention_value_scale.map(f64::from),
            sdpa_params,
            vram_bytes: qb + kb + vb + ob + 2 * cfg.head_dim * 2,
        })
    }

    /// Project target context hidden states `[N, H]` and write directly into `cache` layer
    /// `layer_idx` at logical positions `start_pos .. start_pos + N`.
    #[allow(clippy::too_many_arguments)]
    fn ingest_ctx_kv(
        &self,
        ctx_hidden: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        rope: &RotaryEmbedding,
        layer_idx: usize,
        start_pos: usize,
        cache: &mut DFlash2KvCache,
    ) -> candle_core::Result<()> {
        let n = ctx_hidden.dim(0)?;
        #[cfg(feature = "cuda")]
        if ctx_hidden.device().is_cuda() && self.head_dim <= 256 {
            let k = self.k_proj.forward(ctx_hidden)?;
            let v = self.v_proj.forward(ctx_hidden)?;
            naiwa_attn::qwen4_exp::dflash_qk_norm_rope_inplace(
                None,
                &k,
                None,
                &self.k_norm,
                cos,
                sin,
                n,
                0,
                self.num_kv_heads,
                self.head_dim,
                rope.half_rotary_dim(),
                self.rms_eps,
            )?;
            let (k_ctx, v_ctx) = cache.layer_kv_raw(layer_idx);
            naiwa_attn::qwen4_exp::dflash_write_ctx_kv(
                &k,
                &v,
                k_ctx,
                v_ctx,
                n,
                self.num_kv_heads,
                self.head_dim,
                cache.capacity(),
                start_pos,
                self.v_scale.unwrap_or(1.0) as f32,
            )?;
            return Ok(());
        }

        let k = self
            .k_proj
            .forward(ctx_hidden)?
            .reshape((n * self.num_kv_heads, self.head_dim))?;
        let k = rms_norm(&k, &self.k_norm, self.rms_eps)?
            .reshape((1, n, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = rope.apply_bhsd(&k, cos, sin)?;
        let mut v = self
            .v_proj
            .forward(ctx_hidden)?
            .reshape((1, n, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        if let Some(sc) = self.v_scale {
            v = (v * sc)?;
        }
        cache.write_ctx(layer_idx, &k, &v, start_pos)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        h: &Tensor, // [M, H]
        cos: &Tensor,
        sin: &Tensor,
        rope: &RotaryEmbedding,
        layer_idx: usize,
        prefix_len_dev: Option<&Tensor>,
        prefix_len_val: usize,
        sliding_window: usize,
        is_causal: bool,
        cache: &DFlash2KvCache,
    ) -> candle_core::Result<Tensor> {
        let m = h.dim(0)?;
        #[cfg(feature = "cuda")]
        if h.device().is_cuda() && self.head_dim == 128 {
            let (q, k_blk, v_blk) = if let (Some(qq), Some(kq), Some(vq)) = (
                self.q_proj.qtensor(),
                self.k_proj.qtensor(),
                self.v_proj.qtensor(),
            ) {
                if qq.dtype() == kq.dtype()
                    && qq.dtype() == vq.dtype()
                    && m <= naiwa_quant::gguf::fast_mmvq::MMVQ_MAX_BATCH
                    && naiwa_quant::gguf::fast_mmvq::supports_fused_qkv(h.dtype(), qq.dtype())
                {
                    naiwa_quant::gguf::fast_mmvq::fused_qkv(qq, kq, vq, h)?
                } else {
                    (
                        self.q_proj.forward(h)?,
                        self.k_proj.forward(h)?,
                        self.v_proj.forward(h)?,
                    )
                }
            } else {
                (
                    self.q_proj.forward(h)?,
                    self.k_proj.forward(h)?,
                    self.v_proj.forward(h)?,
                )
            };

            naiwa_attn::qwen4_exp::dflash_qk_norm_rope_inplace(
                Some(&q),
                &k_blk,
                Some(&self.q_norm),
                &self.k_norm,
                cos,
                sin,
                m,
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                rope.half_rotary_dim(),
                self.rms_eps,
            )?;

            let (k_ctx, v_ctx) = cache.layer_kv_raw(layer_idx);
            let attn = naiwa_attn::qwen4_exp::dflash_causal_gqa(
                &q,
                k_ctx,
                v_ctx,
                &k_blk,
                &v_blk,
                prefix_len_dev,
                prefix_len_val,
                cache.capacity(),
                sliding_window,
                self.num_heads,
                self.num_kv_heads,
                is_causal,
                self.sdpa_params.softmax_scale,
                self.v_scale.unwrap_or(1.0) as f32,
            )?;
            return self.o_proj.forward(&attn);
        }

        let _ = prefix_len_dev;
        let q = self
            .q_proj
            .forward(h)?
            .reshape((m * self.num_heads, self.head_dim))?;
        let q = rms_norm(&q, &self.q_norm, self.rms_eps)?
            .reshape((1, m, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let q = rope.apply_bhsd(&q, cos, sin)?;

        let k_blk = self
            .k_proj
            .forward(h)?
            .reshape((m * self.num_kv_heads, self.head_dim))?;
        let k_blk = rms_norm(&k_blk, &self.k_norm, self.rms_eps)?
            .reshape((1, m, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k_blk = rope.apply_bhsd(&k_blk, cos, sin)?;

        let mut v_blk = self
            .v_proj
            .forward(h)?
            .reshape((1, m, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        if let Some(sc) = self.v_scale {
            v_blk = (v_blk * sc)?;
        }

        let max_ctx = sliding_window.saturating_sub(m);
        let (k_all, v_all) = match cache.window_kv(layer_idx, prefix_len_val, max_ctx)? {
            Some((k_ctx, v_ctx)) => (
                Tensor::cat(&[&k_ctx, &k_blk], 2)?,
                Tensor::cat(&[&v_ctx, &v_blk], 2)?,
            ),
            None => (k_blk, v_blk),
        };
        let attn = sdpa_forward(
            &q,
            &k_all,
            &v_all,
            None,
            is_causal && m > 1,
            self.sdpa_params,
        )?;
        let attn = attn
            .transpose(1, 2)?
            .contiguous()?
            .reshape((m, self.num_heads * self.head_dim))?;
        self.o_proj.forward(&attn)
    }
}

struct DFlash2Mlp {
    gate_proj: QLinear,
    up_proj: QLinear,
    down_proj: QLinear,
    vram_bytes: usize,
}

impl DFlash2Mlp {
    fn load(
        file: &SafetensorsFile,
        prefix: &str,
        quant: DFlash2Quant,
        device: &Device,
    ) -> Result<Self> {
        let (gate_proj, gb) =
            file.load_linear(&format!("{prefix}.gate_proj.weight"), quant, device)?;
        let (up_proj, ub) = file.load_linear(&format!("{prefix}.up_proj.weight"), quant, device)?;
        let (down_proj, db) =
            file.load_linear(&format!("{prefix}.down_proj.weight"), quant, device)?;
        Ok(Self {
            gate_proj,
            up_proj,
            down_proj,
            vram_bytes: gb + ub + db,
        })
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        #[cfg(feature = "cuda")]
        if x.device().is_cuda() {
            if let (Some(gq), Some(uq)) = (self.gate_proj.qtensor(), self.up_proj.qtensor()) {
                let m = x.dim(0)?;
                if gq.dtype() == uq.dtype()
                    && m <= naiwa_quant::gguf::fast_mmvq::MMVQ_MAX_BATCH
                    && naiwa_quant::gguf::fast_mmvq::supports_fused_glu(x.dtype(), gq.dtype())
                {
                    let mid = naiwa_quant::gguf::fast_mmvq::fused_glu(
                        gq,
                        uq,
                        x,
                        naiwa_quant::GluActivationType::Silu,
                    )?;
                    return self.down_proj.forward(&mid);
                }
            }
        }
        let g = silu(&self.gate_proj.forward(x)?)?;
        let u = self.up_proj.forward(x)?;
        self.down_proj.forward(&(g * u)?)
    }
}

struct DFlash2Layer {
    input_layernorm: Tensor,
    post_attention_layernorm: Tensor,
    attn_conv: Option<GroupedConv>,
    mlp_conv: Option<GroupedConv>,
    self_attn: DFlash2Attention,
    mlp: DFlash2Mlp,
    rms_eps: f32,
    vram_bytes: usize,
}

impl DFlash2Layer {
    fn load(
        file: &SafetensorsFile,
        layer_idx: usize,
        cfg: &DFlash2Config,
        quant: DFlash2Quant,
        device: &Device,
    ) -> Result<Self> {
        let prefix = format!("layers.{layer_idx}");
        let input_layernorm =
            file.load_tensor(&format!("{prefix}.input_layernorm.weight"), DType::BF16, device)?;
        let post_attention_layernorm = file.load_tensor(
            &format!("{prefix}.post_attention_layernorm.weight"),
            DType::BF16,
            device,
        )?;
        let attn_conv = if cfg.conv_kernel_size > 0 {
            Some(GroupedConv::load(
                file,
                &format!("{prefix}.attention_conv"),
                cfg,
                quant,
                device,
            )?)
        } else {
            None
        };
        let mlp_conv = if cfg.conv_kernel_size > 0 {
            Some(GroupedConv::load(
                file,
                &format!("{prefix}.mlp_conv"),
                cfg,
                quant,
                device,
            )?)
        } else {
            None
        };
        let self_attn =
            DFlash2Attention::load(file, &format!("{prefix}.self_attn"), cfg, quant, device)?;
        let mlp = DFlash2Mlp::load(file, &format!("{prefix}.mlp"), quant, device)?;
        let vram_bytes = self_attn.vram_bytes
            + mlp.vram_bytes
            + attn_conv.as_ref().map_or(0, |c| c.vram_bytes)
            + mlp_conv.as_ref().map_or(0, |c| c.vram_bytes)
            + 2 * cfg.hidden_size * 2;
        Ok(Self {
            input_layernorm,
            post_attention_layernorm,
            attn_conv,
            mlp_conv,
            self_attn,
            mlp,
            rms_eps: cfg.rms_norm_eps as f32,
            vram_bytes,
        })
    }

    /// Execute one layer given pre-computed `(res, normed_input)` and return `(res_after_attn, mlp_out)`
    /// so the caller can fuse `res + mlp_out` with the next layer's `input_layernorm` (or final `norm`).
    #[allow(clippy::too_many_arguments)]
    fn forward_fused_norm(
        &self,
        res: &Tensor,
        h_in: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        rope: &RotaryEmbedding,
        layer_idx: usize,
        prefix_len_dev: Option<&Tensor>,
        prefix_len_val: usize,
        sliding_window: usize,
        is_causal: bool,
        cache: &DFlash2KvCache,
    ) -> candle_core::Result<(Tensor, Tensor)> {
        let (h, attn_coeffs) = match &self.attn_conv {
            Some(conv) => {
                let (c, coeffs) = conv.prepare(h_in)?;
                (c, Some(coeffs))
            }
            None => (h_in.clone(), None),
        };
        let mut attn_out = self.self_attn.forward(
            &h,
            cos,
            sin,
            rope,
            layer_idx,
            prefix_len_dev,
            prefix_len_val,
            sliding_window,
            is_causal,
            cache,
        )?;
        if let (Some(conv), Some(coeffs)) = (&self.attn_conv, &attn_coeffs) {
            attn_out = conv.finish(&attn_out, coeffs)?;
        }

        let (res2, h2) = {
            #[cfg(feature = "cuda")]
            if res.device().is_cuda() {
                naiwa_attn::qwen4_exp::dflash_add_rmsnorm(
                    res,
                    Some(&attn_out),
                    &self.post_attention_layernorm,
                    self.rms_eps,
                )?
            } else {
                let r = (res + attn_out)?;
                let n = rms_norm(&r, &self.post_attention_layernorm, self.rms_eps)?;
                (r, n)
            }
            #[cfg(not(feature = "cuda"))]
            {
                let r = (res + attn_out)?;
                let n = rms_norm(&r, &self.post_attention_layernorm, self.rms_eps)?;
                (r, n)
            }
        };

        let (h2, mlp_coeffs) = match &self.mlp_conv {
            Some(conv) => {
                let (c, coeffs) = conv.prepare(&h2)?;
                (c, Some(coeffs))
            }
            None => (h2, None),
        };
        let mut mlp_out = self.mlp.forward(&h2)?;
        if let (Some(conv), Some(coeffs)) = (&self.mlp_conv, &mlp_coeffs) {
            mlp_out = conv.finish(&mlp_out, coeffs)?;
        }
        Ok((res2, mlp_out))
    }
}

#[cfg(feature = "cuda")]
mod cuda_graph {
    use std::sync::Arc;

    use candle_core::cuda_backend::cudarc::driver::{
        result as cu_result, sys, CudaContext, CudaGraph, CudaStream, DevicePtr,
    };
    use candle_core::{DType, Device, Result, Storage, Tensor};

    struct EventTrackingGuard {
        ctx: Arc<CudaContext>,
        was_enabled: bool,
    }

    impl EventTrackingGuard {
        fn pause(ctx: &Arc<CudaContext>) -> Self {
            let was_enabled = ctx.is_event_tracking();
            if was_enabled {
                // SAFETY: device is synchronized prior to capture; Drop always restores tracking.
                unsafe { ctx.disable_event_tracking() };
            }
            Self {
                ctx: Arc::clone(ctx),
                was_enabled,
            }
        }
    }

    impl Drop for EventTrackingGuard {
        fn drop(&mut self) {
            if self.was_enabled {
                // SAFETY: restores pre-capture event tracking state.
                unsafe { self.ctx.enable_event_tracking() };
            }
        }
    }

    pub(super) fn tensor_dev_ptr_and_bytes(t: &Tensor) -> Result<(u64, usize)> {
        let (storage, layout) = t.storage_and_layout();
        let Storage::Cuda(cu) = &*storage else {
            candle_core::bail!("dflash graph: expected CUDA tensor");
        };
        let off = layout.start_offset();
        let elems = t.elem_count();
        let stream = cu.device.cuda_stream();
        let (ptr, bpe) = match t.dtype() {
            DType::BF16 => (
                naiwa_quant::utils::slice_ptr_on_stream(
                    cu.as_cuda_slice::<half::bf16>()?,
                    off,
                    &stream,
                )
                .0,
                2,
            ),
            DType::F16 => (
                naiwa_quant::utils::slice_ptr_on_stream(
                    cu.as_cuda_slice::<half::f16>()?,
                    off,
                    &stream,
                )
                .0,
                2,
            ),
            DType::F32 => (
                naiwa_quant::utils::slice_ptr_on_stream(cu.as_cuda_slice::<f32>()?, off, &stream).0,
                4,
            ),
            DType::U32 => (
                naiwa_quant::utils::slice_ptr_on_stream(cu.as_cuda_slice::<u32>()?, off, &stream).0,
                4,
            ),
            other => candle_core::bail!("dflash graph: unsupported dtype {other:?}"),
        };
        Ok((ptr, elems * bpe))
    }

    pub(super) fn copy_tensor_dtod(src: &Tensor, dst: &Tensor, stream: &CudaStream) -> Result<()> {
        let (sp, sb) = tensor_dev_ptr_and_bytes(src)?;
        let (dp, db) = tensor_dev_ptr_and_bytes(dst)?;
        if sb != db {
            candle_core::bail!("dflash graph dtod size mismatch: src={sb} dst={db}");
        }
        unsafe {
            cu_result::memcpy_dtod_async(dp, sp, sb, stream.cu_stream())
                .map_err(|e| candle_core::Error::Msg(format!("cuMemcpyDtoDAsync failed: {e:?}")))?;
        }
        Ok(())
    }

    pub(super) fn upload_host_slice<T>(host: &[T], dst: &Tensor, stream: &CudaStream) -> Result<()> {
        let (dp, db) = tensor_dev_ptr_and_bytes(dst)?;
        let bytes = std::mem::size_of_val(host);
        if bytes > db {
            candle_core::bail!("dflash graph htod overflow: {bytes} > {db}");
        }
        let raw = unsafe { std::slice::from_raw_parts(host.as_ptr().cast::<u8>(), bytes) };
        unsafe {
            cu_result::memcpy_htod_async(dp, raw, stream.cu_stream())
                .map_err(|e| candle_core::Error::Msg(format!("cuMemcpyHtoDAsync failed: {e:?}")))?;
        }
        Ok(())
    }

    pub(super) fn raw_ptr(t: &Tensor) -> Result<u64> {
        let (storage, layout) = t.storage_and_layout();
        let Storage::Cuda(cu) = &*storage else {
            return Ok(0);
        };
        let stream = cu.device.cuda_stream();
        let off = layout.start_offset();
        Ok(match t.dtype() {
            DType::BF16 => {
                cu.as_cuda_slice::<half::bf16>()?.device_ptr(&stream).0 + (off * 2) as u64
            }
            DType::F16 => cu.as_cuda_slice::<half::f16>()?.device_ptr(&stream).0 + (off * 2) as u64,
            DType::F32 => cu.as_cuda_slice::<f32>()?.device_ptr(&stream).0 + (off * 4) as u64,
            _ => 0,
        })
    }

    pub(super) fn graphs_enabled() -> bool {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| {
            std::env::var_os("NAIWA_NO_DFLASH_GRAPH").is_none()
                && std::env::var_os("NAIWA_NO_DECODE_GRAPH").is_none()
        })
    }

    pub(super) struct DFlash2GraphSlot {
        pub(super) key: (usize, Vec<(u64, u64)>), // (block_size, all layers' (k_ptr, v_ptr))
        pub(super) g_embeds: Tensor,              // [B, hidden] BF16
        pub(super) g_cos: Tensor,     // [1, B, half_rot] BF16
        pub(super) g_sin: Tensor,     // [1, B, half_rot] BF16
        pub(super) g_prefix_len: Tensor, // [1] U32
        pub(super) g_pred_hidden: Tensor, // [B - 1, hidden] BF16
        pub(super) g_proj_h: Tensor,  // [B - 1, rank] F32
        pub(super) graph: CudaGraph,
    }

    // SAFETY: DFlash2GraphSlot is always guarded by a Mutex.
    unsafe impl Send for DFlash2GraphSlot {}

    impl DFlash2GraphSlot {
        pub(super) fn capture<F>(
            key: (usize, Vec<(u64, u64)>),
            block_size: usize,
            hidden: usize,
            half_rot: usize,
            rank: usize,
            device: &Device,
            mut run_body: F,
        ) -> Result<Self>
        where
            F: FnMut(&Tensor, &Tensor, &Tensor, &Tensor) -> Result<(Tensor, Tensor)>,
        {
            let cuda_dev = device.as_cuda_device()?;
            let stream = cuda_dev.cuda_stream();

            let g_embeds = Tensor::zeros((block_size, hidden), DType::BF16, device)?;
            let g_cos = Tensor::zeros((1, block_size, half_rot), DType::BF16, device)?;
            let g_sin = Tensor::zeros((1, block_size, half_rot), DType::BF16, device)?;
            let g_prefix_len = Tensor::zeros((1,), DType::U32, device)?;
            let g_pred_hidden = Tensor::zeros((block_size - 1, hidden), DType::BF16, device)?;
            let g_proj_h = Tensor::zeros((block_size - 1, rank), DType::F32, device)?;

            // Warm-up run outside capture so all lazy workspaces (fast_mmvq Q8_1, cuBLAS) are allocated.
            let (warm_pred, warm_proj) = run_body(&g_embeds, &g_cos, &g_sin, &g_prefix_len)?;
            copy_tensor_dtod(&warm_pred, &g_pred_hidden, &stream)?;
            copy_tensor_dtod(&warm_proj, &g_proj_h, &stream)?;
            stream
                .context()
                .synchronize()
                .map_err(|e| candle_core::Error::Msg(format!("dflash graph sync: {e:?}")))?;

            naiwa_quant::gguf::fast_mmvq::clear_q8_cache();
            let _guard = EventTrackingGuard::pause(stream.context());
            stream
                .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
                .map_err(|e| {
                    candle_core::Error::Msg(format!("dflash cuStreamBeginCapture failed: {e:?}"))
                })?;

            let res = (|| -> Result<()> {
                let (pred_out, proj_out) = run_body(&g_embeds, &g_cos, &g_sin, &g_prefix_len)?;
                copy_tensor_dtod(&pred_out, &g_pred_hidden, &stream)?;
                copy_tensor_dtod(&proj_out, &g_proj_h, &stream)?;
                Ok(())
            })();

            naiwa_quant::gguf::fast_mmvq::clear_q8_cache();
            let flags =
                sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH;
            let end = stream.end_capture(flags);
            res?;
            let graph = end
                .map_err(|e| {
                    candle_core::Error::Msg(format!("dflash cuStreamEndCapture failed: {e:?}"))
                })?
                .ok_or_else(|| {
                    candle_core::Error::Msg("dflash cuStreamEndCapture returned null".into())
                })?;
            graph
                .upload()
                .map_err(|e| candle_core::Error::Msg(format!("dflash cuGraphUpload failed: {e:?}")))?;

            Ok(Self {
                key,
                g_embeds,
                g_cos,
                g_sin,
                g_prefix_len,
                g_pred_hidden,
                g_proj_h,
                graph,
            })
        }
    }
}

/// Complete standalone DFlash2 block-diffusion draft model.
pub struct DFlash2DraftModel {
    cfg: DFlash2Config,
    fc: QLinear,
    hidden_norm: Tensor,
    layers: Vec<DFlash2Layer>,
    norm: Tensor,
    rope: RotaryEmbedding,
    selector: HostCandidateSelector,
    device: Device,
    vram_bytes: usize,
    #[cfg(feature = "cuda")]
    block_graph: Mutex<Option<cuda_graph::DFlash2GraphSlot>>,
}

impl DFlash2DraftModel {
    /// Load a `DFlash2DraftModel` from a HuggingFace checkpoint directory containing
    /// `config.json` and `model.safetensors`.
    pub fn load(dir: &Path, quant: DFlash2Quant, device: &Device) -> Result<Self> {
        let t0 = std::time::Instant::now();
        let cfg = DFlash2Config::from_dir(dir)?;
        let st_path = dir.join("model.safetensors");
        let file = SafetensorsFile::open(&st_path)?;

        let (fc, fc_bytes) = file.load_linear("fc.weight", quant, device)?;
        let hidden_norm = file.load_tensor("hidden_norm.weight", DType::BF16, device)?;
        let norm = file.load_tensor("norm.weight", DType::BF16, device)?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut layers_bytes = 0usize;
        for i in 0..cfg.num_hidden_layers {
            let layer = DFlash2Layer::load(&file, i, &cfg, quant, device)?;
            layers_bytes += layer.vram_bytes;
            layers.push(layer);
        }
        let rope = RotaryEmbedding::new(cfg.rope_theta, cfg.rotary_dim, device)?;
        let selector = HostCandidateSelector::load(Arc::clone(&file), &cfg, device)?;
        let vram_bytes = fc_bytes + layers_bytes + selector.vram_bytes() + 2 * cfg.hidden_size * 2;

        info!(
            "Loaded DFlash2DraftModel ({} layers, block_size={}, quant={:?}, GPU weights={:.1} MiB, host codebooks=254 MiB) in {:.2}s",
            cfg.num_hidden_layers,
            cfg.block_size,
            quant,
            vram_bytes as f64 / (1024.0 * 1024.0),
            t0.elapsed().as_secs_f64(),
        );

        Ok(Self {
            cfg,
            fc,
            hidden_norm,
            layers,
            norm,
            rope,
            selector,
            device: device.clone(),
            vram_bytes,
            #[cfg(feature = "cuda")]
            block_graph: Mutex::new(None),
        })
    }

    pub fn config(&self) -> &DFlash2Config {
        &self.cfg
    }

    pub fn selector(&self) -> &HostCandidateSelector {
        &self.selector
    }

    pub fn vram_bytes(&self) -> usize {
        self.vram_bytes
    }

    pub fn alloc_kv_cache(&self) -> candle_core::Result<DFlash2KvCache> {
        DFlash2KvCache::new(&self.cfg, DType::BF16, &self.device)
    }

    /// Project concatenated target hidden taps (`[N, num_taps * hidden_size]` BF16) through
    /// `hidden_norm(fc(.))` and append per-layer K/V into `cache` at `start_pos .. start_pos + N`.
    pub fn ingest_target_hidden(
        &self,
        target_hidden: &Tensor,
        start_pos: usize,
        cache: &mut DFlash2KvCache,
    ) -> candle_core::Result<()> {
        let n = target_hidden.dim(0)?;
        if n == 0 {
            return Ok(());
        }
        // Only the last `cache.capacity()` tokens can ever be read from the sliding-window ring.
        let (target_hidden, start_pos, n) = if n > cache.capacity() {
            let skip = n - cache.capacity();
            (
                target_hidden.narrow(0, skip, cache.capacity())?.contiguous()?,
                start_pos + skip,
                cache.capacity(),
            )
        } else {
            (target_hidden.contiguous()?, start_pos, n)
        };

        let proj = self.fc.forward(&target_hidden)?;
        let ctx_hidden = {
            #[cfg(feature = "cuda")]
            if proj.device().is_cuda() {
                naiwa_attn::qwen4_exp::dflash_add_rmsnorm(
                    &proj,
                    None,
                    &self.hidden_norm,
                    self.cfg.rms_norm_eps as f32,
                )?
                .1
            } else {
                rms_norm(&proj, &self.hidden_norm, self.cfg.rms_norm_eps as f32)?
            }
            #[cfg(not(feature = "cuda"))]
            {
                rms_norm(&proj, &self.hidden_norm, self.cfg.rms_norm_eps as f32)?
            }
        };

        let pos_vec: Vec<u32> = (start_pos as u32..(start_pos + n) as u32).collect();
        let half = self.rope.half_rotary_dim();
        let mut cos_host = Vec::with_capacity(n * half);
        let mut sin_host = Vec::with_capacity(n * half);
        self.rope
            .compute_cos_sin_host_bf16(&pos_vec, &mut cos_host, &mut sin_host);
        let cos = Tensor::from_slice(&cos_host, (1, n, half), &self.device)?;
        let sin = Tensor::from_slice(&sin_host, (1, n, half), &self.device)?;

        for (l, layer) in self.layers.iter().enumerate() {
            layer.self_attn.ingest_ctx_kv(
                &ctx_hidden,
                &cos,
                &sin,
                &self.rope,
                l,
                start_pos,
                cache,
            )?;
        }
        cache.advance_seq_len(start_pos + n);
        Ok(())
    }

    fn forward_block_eager_with_proj(
        &self,
        block_embeds: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        prefix_len_dev: Option<&Tensor>,
        prefix_len_val: usize,
        cache: &DFlash2KvCache,
    ) -> candle_core::Result<(Tensor, Tensor)> {
        let block_size = block_embeds.dim(0)?;
        let eps = self.cfg.rms_norm_eps as f32;
        let mut res = block_embeds.contiguous()?;
        let mut h_in = {
            #[cfg(feature = "cuda")]
            if res.device().is_cuda() {
                naiwa_attn::qwen4_exp::dflash_add_rmsnorm(
                    &res,
                    None,
                    &self.layers[0].input_layernorm,
                    eps,
                )?
                .1
            } else {
                rms_norm(&res, &self.layers[0].input_layernorm, eps)?
            }
            #[cfg(not(feature = "cuda"))]
            {
                rms_norm(&res, &self.layers[0].input_layernorm, eps)?
            }
        };

        let n_layers = self.layers.len();
        for (l, layer) in self.layers.iter().enumerate() {
            let (res_after_attn, mlp_out) = layer.forward_fused_norm(
                &res,
                &h_in,
                cos,
                sin,
                &self.rope,
                l,
                prefix_len_dev,
                prefix_len_val,
                self.cfg.sliding_window,
                self.cfg.is_causal,
                cache,
            )?;
            let next_norm_w = if l + 1 < n_layers {
                &self.layers[l + 1].input_layernorm
            } else {
                &self.norm
            };
            let (next_res, next_h) = {
                #[cfg(feature = "cuda")]
                if res_after_attn.device().is_cuda() {
                    naiwa_attn::qwen4_exp::dflash_add_rmsnorm(
                        &res_after_attn,
                        Some(&mlp_out),
                        next_norm_w,
                        eps,
                    )?
                } else {
                    let r = (&res_after_attn + &mlp_out)?;
                    let n = rms_norm(&r, next_norm_w, eps)?;
                    (r, n)
                }
                #[cfg(not(feature = "cuda"))]
                {
                    let r = (&res_after_attn + &mlp_out)?;
                    let n = rms_norm(&r, next_norm_w, eps)?;
                    (r, n)
                }
            };
            res = next_res;
            h_in = next_h;
        }

        let pred_hidden = h_in.narrow(0, 1, block_size - 1)?.contiguous()?;
        let proj_h = self
            .selector
            .project_hidden_tensor(&pred_hidden)?
            .to_dtype(DType::F32)?;
        Ok((pred_hidden, proj_h))
    }

    /// Run one parallel DFlash2 draft block forward pass on `block_embeds [block_size, hidden_size]`
    /// at positions `prefix_len .. prefix_len + block_size`, returning BOTH
    /// `(pred_hidden [block_size - 1, hidden_size] BF16, proj_h [block_size - 1, rank] F32)`.
    ///
    /// On CUDA (when graphs are enabled), replays a single end-to-end `CudaGraph` covering all
    /// 5 layers, final RMSNorm, and selector `hidden_projection`.
    pub fn forward_block_with_proj(
        &self,
        block_embeds: &Tensor,
        prefix_len: usize,
        cache: &DFlash2KvCache,
    ) -> candle_core::Result<(Tensor, Tensor)> {
        let block_size = block_embeds.dim(0)?;
        let pos_vec: Vec<u32> = (prefix_len as u32..(prefix_len + block_size) as u32).collect();
        let half = self.rope.half_rotary_dim();
        let mut cos_host = Vec::with_capacity(block_size * half);
        let mut sin_host = Vec::with_capacity(block_size * half);
        self.rope
            .compute_cos_sin_host_bf16(&pos_vec, &mut cos_host, &mut sin_host);

        #[cfg(feature = "cuda")]
        if self.device.is_cuda()
            && block_embeds.dtype() == DType::BF16
            && self.cfg.head_dim == 128
            && cuda_graph::graphs_enabled()
        {
            let mut kv_ptrs = Vec::with_capacity(self.layers.len());
            for l in 0..self.layers.len() {
                let (k_t, v_t) = cache.layer_kv_raw(l);
                kv_ptrs.push((cuda_graph::raw_ptr(k_t)?, cuda_graph::raw_ptr(v_t)?));
            }
            let key = (block_size, kv_ptrs);
            let cuda_dev = self.device.as_cuda_device()?;
            let stream = cuda_dev.cuda_stream();

            let mut guard = self.block_graph.lock().unwrap();
            let need_capture = guard.as_ref().is_none_or(|s| s.key != key);
            if need_capture {
                let slot = cuda_graph::DFlash2GraphSlot::capture(
                    key,
                    block_size,
                    self.cfg.hidden_size,
                    half,
                    self.selector.state_rank(),
                    &self.device,
                    |g_embeds, g_cos, g_sin, g_pl| {
                        self.forward_block_eager_with_proj(
                            g_embeds,
                            g_cos,
                            g_sin,
                            Some(g_pl),
                            0,
                            cache,
                        )
                    },
                )?;
                *guard = Some(slot);
            }
            let slot = guard.as_ref().unwrap();
            let embeds_c = block_embeds.contiguous()?;
            cuda_graph::copy_tensor_dtod(&embeds_c, &slot.g_embeds, &stream)?;
            cuda_graph::upload_host_slice(&cos_host, &slot.g_cos, &stream)?;
            cuda_graph::upload_host_slice(&sin_host, &slot.g_sin, &stream)?;
            cuda_graph::upload_host_slice(&[prefix_len as u32], &slot.g_prefix_len, &stream)?;
            slot.graph
                .launch()
                .map_err(|e| candle_core::Error::Msg(format!("dflash cuGraphLaunch failed: {e:?}")))?;
            // `slot.g_pred_hidden` is a static buffer overwritten in-place by the graph;
            // invalidate `fast_mmvq`'s pointer-keyed Q8_1 cache so the caller's `lm_head`
            // always re-quantizes the freshly computed hidden states.
            naiwa_quant::gguf::fast_mmvq::clear_q8_cache();
            return Ok((slot.g_pred_hidden.clone(), slot.g_proj_h.clone()));
        }

        let cos = Tensor::from_slice(&cos_host, (1, block_size, half), &self.device)?;
        let sin = Tensor::from_slice(&sin_host, (1, block_size, half), &self.device)?;
        self.forward_block_eager_with_proj(block_embeds, &cos, &sin, None, prefix_len, cache)
    }

    /// Run one parallel DFlash2 draft block forward pass returning `pred_hidden [block_size - 1, hidden_size]`.
    pub fn forward_block(
        &self,
        block_embeds: &Tensor,
        prefix_len: usize,
        cache: &DFlash2KvCache,
    ) -> candle_core::Result<Tensor> {
        Ok(self
            .forward_block_with_proj(block_embeds, prefix_len, cache)?
            .0)
    }
}
