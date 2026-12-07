//! Per-layer non-MoE CUDA Graph capture & replay for single-sequence Qwen4-Exp decode and
//! speculative verify (`batch == 1, seq_len in 1..=4, mode == QsaMode::Dense`).
//!
//! Each layer's non-MoE body (`attn_hc -> mixer (GDN/QSA) -> attn_hc.combine -> mlp_hc ->
//! router + shexp_gate + topk`) is captured once into a `CudaGraph` reading/writing fixed static
//! device buffers, replacing ~15–17 host launches + ~30 `cuMemAllocAsync`/`cuMemFreeAsync` calls
//! per layer with a single `cuGraphLaunch` (~2 us host time).

#![cfg(feature = "cuda")]

use std::collections::HashMap;
use std::sync::Arc;

use candle_core::cuda_backend::cudarc::driver::{
    result as cu_result, sys, CudaContext, CudaGraph, CudaStream, DevicePtr,
};
use candle_core::{DType, Device, Result, Storage, Tensor};
use naiwa_attn::PagedAttnMeta;

/// Disable cudarc's per-slice event tracking strictly during stream capture and always restore it.
pub(crate) struct EventTrackingGuard {
    ctx: Arc<CudaContext>,
    was_enabled: bool,
}

impl EventTrackingGuard {
    pub(crate) fn pause(ctx: &Arc<CudaContext>) -> Self {
        let was_enabled = ctx.is_event_tracking();
        if was_enabled {
            // SAFETY: caller synchronizes the device before capturing and re-enables on drop.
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
            // SAFETY: restores the exact pre-capture state.
            unsafe { self.ctx.enable_event_tracking() };
        }
    }
}

/// Raw device address + total byte size of a contiguous CUDA tensor.
pub(crate) fn tensor_dev_ptr_and_bytes(t: &Tensor) -> Result<(u64, usize)> {
    let (storage, layout) = t.storage_and_layout();
    let Storage::Cuda(cu) = &*storage else {
        candle_core::bail!("decode graph: expected CUDA tensor");
    };
    let off = layout.start_offset();
    let elems = t.elem_count();
    let stream = cu.device.cuda_stream();
    let (ptr, elem_bytes) = match t.dtype() {
        DType::BF16 => (
            naiwa_quant::utils::slice_ptr_on_stream(cu.as_cuda_slice::<half::bf16>()?, off, &stream)
                .0,
            2,
        ),
        DType::F16 => (
            naiwa_quant::utils::slice_ptr_on_stream(cu.as_cuda_slice::<half::f16>()?, off, &stream)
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
        DType::I64 => (
            naiwa_quant::utils::slice_ptr_on_stream(cu.as_cuda_slice::<i64>()?, off, &stream).0,
            8,
        ),
        other => candle_core::bail!("decode graph: unsupported tensor dtype {other:?}"),
    };
    Ok((ptr, elems * elem_bytes))
}

/// Upload raw host bytes into a static CUDA tensor at `byte_offset` via async HtoD copy
/// (small copies <= 64 KB are buffered inline by the CUDA driver without host-blocking).
pub(crate) fn upload_host_bytes(
    host: &[u8],
    dst: &Tensor,
    byte_offset: usize,
    stream: &CudaStream,
) -> Result<()> {
    if host.is_empty() {
        return Ok(());
    }
    let (dst_ptr, dst_bytes) = tensor_dev_ptr_and_bytes(dst)?;
    if byte_offset + host.len() > dst_bytes {
        candle_core::bail!(
            "decode graph host upload overflow: off={byte_offset} len={} dst={dst_bytes}",
            host.len()
        );
    }
    // SAFETY: `dst_ptr + byte_offset` is within `dst`'s valid device allocation; `host` has `host.len()` bytes.
    unsafe { cu_result::memcpy_htod_async(dst_ptr + byte_offset as u64, host, stream.cu_stream()) }
        .map_err(|e| candle_core::Error::Msg(format!("decode graph htod: {e:?}")))?;
    Ok(())
}

/// Upload a typed host slice (`Copy`) into a static CUDA tensor at `byte_offset`.
pub(crate) fn upload_host_slice<T: Copy>(
    host: &[T],
    dst: &Tensor,
    byte_offset: usize,
    stream: &CudaStream,
) -> Result<()> {
    let bytes = unsafe {
        std::slice::from_raw_parts(host.as_ptr().cast::<u8>(), std::mem::size_of_val(host))
    };
    upload_host_bytes(bytes, dst, byte_offset, stream)
}

/// Stream-ordered D2D copy from contiguous `src` into same-size `dst` (capture-safe).
pub(crate) fn copy_tensor_into(src: &Tensor, dst: &Tensor, stream: &CudaStream) -> Result<()> {
    let src = src.contiguous()?;
    let (src_ptr, src_bytes) = tensor_dev_ptr_and_bytes(&src)?;
    let (dst_ptr, dst_bytes) = tensor_dev_ptr_and_bytes(dst)?;
    if src_bytes != dst_bytes {
        candle_core::bail!("decode graph copy size mismatch: src={src_bytes} dst={dst_bytes}");
    }
    if src_ptr == dst_ptr || src_bytes == 0 {
        return Ok(());
    }
    // SAFETY: both pointers are valid CUDA allocations on the same device with `src_bytes` bytes.
    unsafe { cu_result::memcpy_dtod_async(dst_ptr, src_ptr, src_bytes, stream.cu_stream()) }
        .map_err(|e| candle_core::Error::Msg(format!("decode graph dtod copy: {e:?}")))?;
    Ok(())
}

/// Copy `[rows, src_cols]` U32 block table into wider `[rows, dst_cols]` static buffer.
pub(crate) fn copy_block_table_into(
    src: &Tensor,
    dst: &Tensor,
    stream: &CudaStream,
) -> Result<()> {
    let src = src.to_dtype(DType::U32)?.contiguous()?;
    let (rows, src_cols) = src.dims2()?;
    let (dst_rows, dst_cols) = dst.dims2()?;
    if rows != dst_rows || src_cols > dst_cols {
        candle_core::bail!(
            "decode graph block_table mismatch: src=({rows},{src_cols}) dst=({dst_rows},{dst_cols})"
        );
    }
    let (src_ptr, _) = tensor_dev_ptr_and_bytes(&src)?;
    let (dst_ptr, _) = tensor_dev_ptr_and_bytes(dst)?;
    let row_bytes = src_cols * 4;
    if src_cols == dst_cols {
        unsafe { cu_result::memcpy_dtod_async(dst_ptr, src_ptr, rows * row_bytes, stream.cu_stream()) }
            .map_err(|e| candle_core::Error::Msg(format!("decode graph bt copy: {e:?}")))?;
    } else {
        for r in 0..rows {
            let sp = src_ptr + (r * src_cols * 4) as u64;
            let dp = dst_ptr + (r * dst_cols * 4) as u64;
            unsafe { cu_result::memcpy_dtod_async(dp, sp, row_bytes, stream.cu_stream()) }
                .map_err(|e| candle_core::Error::Msg(format!("decode graph bt row copy: {e:?}")))?;
        }
    }
    Ok(())
}

/// Upload a single `u32` (GDN active checkpoint lane) into a static 1-element `U32` device tensor.
pub(crate) fn write_u32_scalar(val: u32, dst: &Tensor, stream: &CudaStream) -> Result<()> {
    let (storage, layout) = dst.storage_and_layout();
    let Storage::Cuda(cu) = &*storage else {
        candle_core::bail!("decode graph: expected CUDA u32 tensor");
    };
    let (dst_ptr, _g) =
        naiwa_quant::utils::slice_ptr_on_stream(cu.as_cuda_slice::<u32>()?, layout.start_offset(), stream);
    let host = [val];
    // SAFETY: 4-byte synchronous HtoD copy for a single u32 scalar (small async copies <= 64 KB
    // are buffered inline by the CUDA driver without host-blocking).
    unsafe { cu_result::memcpy_htod_async(dst_ptr, &host, stream.cu_stream()) }
        .map_err(|e| candle_core::Error::Msg(format!("decode graph u32 htod: {e:?}")))?;
    Ok(())
}

/// Key for a `SeqGraphSlot`: one static buffer set + captured graphs per `(seq_len, logits_raw)`.
#[derive(Clone, Copy, Eq, Hash, PartialEq)]
pub(crate) struct GraphSlotKey {
    pub(crate) seq_len: usize,
    pub(crate) logits_raw: bool,
}

/// Fixed device buffers + captured per-layer & tail graphs for one `(seq_len, logits_raw)` shape.
pub(crate) struct SeqGraphSlot {
    pub(crate) warmed_steps: usize,
    pub(crate) max_blocks: usize,

    // Shared residual / HC / MoE handoff buffers (process-stable addresses!)
    pub(crate) res: Tensor,
    pub(crate) attn_xn: Tensor,
    pub(crate) res_mid: Tensor,
    pub(crate) mlp_xn: Tensor,
    pub(crate) mlp_h: Tensor,
    pub(crate) mlp_inject: Tensor,
    pub(crate) topk_ids: Tensor,
    pub(crate) topk_weights: Tensor,
    pub(crate) shexp_gate: Tensor,
    pub(crate) shared_out: Tensor,
    pub(crate) logits: Tensor,
    /// Optional DFlash2 target hidden-tap buffers (`[1, seq_len, hidden]` each).
    pub(crate) aux_taps: Vec<Tensor>,

    // Per-step dynamic metadata copied once before Layer 0
    pub(crate) active_lane_u32: Tensor,
    pub(crate) cos: Tensor,
    pub(crate) sin: Tensor,
    pub(crate) slot_mapping: Tensor,
    pub(crate) block_tables: Tensor,
    pub(crate) context_lens: Tensor,
    pub(crate) cu_context_lens: Tensor,
    pub(crate) row_block_tables: Option<Tensor>,
    pub(crate) row_context_lens: Option<Tensor>,

    // Captured graphs: `(graph, has_doorbell)` / `(kv_bucket, graph, has_doorbell)`
    pub(crate) gdn_graphs: Vec<Option<(CudaGraph, bool)>>,
    pub(crate) qsa_graphs: Vec<Option<(usize, CudaGraph, bool)>>,
    pub(crate) tail_graph: Option<CudaGraph>,
}

impl SeqGraphSlot {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        num_layers: usize,
        seq_len: usize,
        hc: usize,
        hidden: usize,
        half_rot: usize,
        top_k: usize,
        vocab_size: usize,
        num_aux_taps: usize,
        max_blocks: usize,
        dtype: DType,
        logits_raw: bool,
        device: &Device,
    ) -> Result<Self> {
        let hc_hidden = hc * hidden;
        let logits_dtype = if logits_raw { dtype } else { DType::F32 };
        let mut aux_taps = Vec::with_capacity(num_aux_taps);
        for _ in 0..num_aux_taps {
            aux_taps.push(Tensor::zeros((1, seq_len, hidden), dtype, device)?);
        }
        let (row_block_tables, row_context_lens) = if seq_len > 1 {
            (
                Some(Tensor::zeros((seq_len, max_blocks), DType::U32, device)?),
                Some(Tensor::zeros((seq_len,), DType::U32, device)?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            warmed_steps: 0,
            max_blocks,
            res: Tensor::zeros((1, seq_len, hc_hidden), dtype, device)?,
            attn_xn: Tensor::zeros((1, seq_len, hc_hidden), dtype, device)?,
            res_mid: Tensor::zeros((1, seq_len, hc_hidden), dtype, device)?,
            mlp_xn: Tensor::zeros((1, seq_len, hc_hidden), dtype, device)?,
            mlp_h: Tensor::zeros((1, seq_len, hidden), dtype, device)?,
            mlp_inject: Tensor::zeros((1, seq_len, hc), dtype, device)?,
            topk_ids: Tensor::zeros((seq_len, top_k), DType::U32, device)?,
            topk_weights: Tensor::zeros((seq_len, top_k), DType::F32, device)?,
            shexp_gate: Tensor::zeros((seq_len, 1), dtype, device)?,
            shared_out: Tensor::zeros((1, seq_len, hidden), dtype, device)?,
            logits: Tensor::zeros((seq_len, vocab_size), logits_dtype, device)?,
            aux_taps,
            active_lane_u32: Tensor::zeros((1,), DType::U32, device)?,
            cos: Tensor::zeros((1, seq_len, half_rot), dtype, device)?,
            sin: Tensor::zeros((1, seq_len, half_rot), dtype, device)?,
            slot_mapping: Tensor::zeros((seq_len,), DType::I64, device)?,
            block_tables: Tensor::zeros((1, max_blocks), DType::U32, device)?,
            context_lens: Tensor::zeros((1,), DType::U32, device)?,
            cu_context_lens: Tensor::zeros((2,), DType::U32, device)?,
            row_block_tables,
            row_context_lens,
            gdn_graphs: (0..num_layers).map(|_| None).collect(),
            qsa_graphs: (0..num_layers).map(|_| None).collect(),
            tail_graph: None,
        })
    }

    /// Build a `PagedAttnMeta` referencing this slot's static device buffers with bucket-rounded
    /// `max_context_len` so one QSA graph covers every token inside a 512-token bucket.
    pub(crate) fn paged_meta_for(&self, src: &PagedAttnMeta, kv_bucket: usize, block_size: usize) -> PagedAttnMeta {
        let bucket_max_ctx = ((kv_bucket + 1) * 512).min(self.max_blocks * block_size);
        PagedAttnMeta {
            slot_mapping: self.slot_mapping.clone(),
            block_tables: self.block_tables.clone(),
            context_lens: self.context_lens.clone(),
            cu_context_lens: self.cu_context_lens.clone(),
            host_context_lens: src.host_context_lens.clone(),
            host_query_lens: src.host_query_lens.clone(),
            host_block_tables: src.host_block_tables.clone(),
            max_context_len: bucket_max_ctx,
            is_decode: src.is_decode,
            row_block_tables: self.row_block_tables.clone(),
            row_context_lens: self.row_context_lens.clone(),
        }
    }

    /// Build a `PagedAttnMeta` referencing this slot's static device buffers from host metadata alone.
    pub(crate) fn paged_meta_host(
        &self,
        kv_len: usize,
        seq_len: usize,
        block_table: &[u32],
        kv_bucket: usize,
        block_size: usize,
    ) -> PagedAttnMeta {
        let bucket_max_ctx = ((kv_bucket + 1) * 512).min(self.max_blocks * block_size);
        PagedAttnMeta {
            slot_mapping: self.slot_mapping.clone(),
            block_tables: self.block_tables.clone(),
            context_lens: self.context_lens.clone(),
            cu_context_lens: self.cu_context_lens.clone(),
            host_context_lens: vec![kv_len],
            host_query_lens: vec![seq_len],
            host_block_tables: vec![block_table.to_vec()],
            max_context_len: bucket_max_ctx,
            is_decode: seq_len == 1,
            row_block_tables: self.row_block_tables.clone(),
            row_context_lens: self.row_context_lens.clone(),
        }
    }

    /// Upload all dynamic per-step inputs directly from host slices via async HtoD copies
    /// (zero GPU tensor allocations, zero `htod_sync_copy` stalls, zero `compute_cos_sin` kernels!).
    /// When `tree_parents` specifies a non-chain tree (e.g. `[-1, 0, 1, 0]` or `[-1, 0, 0, 0]`),
    /// packs GDN parent bits into `active_lane_u32` and sibling skip counts into `row_context_lens`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn update_step_inputs_host(
        &self,
        res_bf16: &[half::bf16],
        cos_bf16: &[half::bf16],
        sin_bf16: &[half::bf16],
        start_pos: usize,
        seq_len: usize,
        block_table: &[u32],
        block_size: usize,
        active_lane: u32,
        tree_parents: Option<&[i8]>,
        stream: &CudaStream,
    ) -> Result<()> {
        let is_tree = tree_parents.is_some_and(|p| {
            p.len() == seq_len
                && p.len() <= 4
                && p.iter().enumerate().skip(1).any(|(i, &par)| par != (i as i8 - 1))
        });
        let lane_word = if is_tree {
            let mut mask = 0u32;
            for (i, &par) in tree_parents.unwrap().iter().enumerate().skip(1) {
                mask |= ((par.max(0) as u32) & 3) << (2 * i);
            }
            (active_lane & 0xff) | 0x8000_0000 | (mask << 8)
        } else {
            active_lane
        };
        upload_host_slice(&[lane_word], &self.active_lane_u32, 0, stream)?;
        upload_host_slice(res_bf16, &self.res, 0, stream)?;
        upload_host_slice(cos_bf16, &self.cos, 0, stream)?;
        upload_host_slice(sin_bf16, &self.sin, 0, stream)?;

        let kv_len = start_pos + seq_len;
        let mut slots = [0i64; 8];
        for q in 0..seq_len {
            let pos = start_pos + q;
            let blk = block_table[pos / block_size] as i64;
            slots[q] = blk * block_size as i64 + (pos % block_size) as i64;
        }
        upload_host_slice(&slots[..seq_len], &self.slot_mapping, 0, stream)?;
        upload_host_slice(block_table, &self.block_tables, 0, stream)?;
        upload_host_slice(&[kv_len as u32], &self.context_lens, 0, stream)?;

        if let (Some(dst_rbt), Some(dst_rcl)) = (&self.row_block_tables, &self.row_context_lens) {
            let mut rcl = [0u32; 8];
            let bt_stride = self.max_blocks * 4;
            for q in 0..seq_len {
                upload_host_slice(block_table, dst_rbt, q * bt_stride, stream)?;
                let skip_cnt: u32 = if is_tree && q > 0 {
                    let par = tree_parents.unwrap()[q].max(0) as usize;
                    (q - 1 - par) as u32
                } else {
                    0
                };
                rcl[q] = ((start_pos + q + 1) as u32 & 0x000f_ffff) | ((skip_cnt & 0x0f) << 24);
            }
            upload_host_slice(&rcl[..seq_len], dst_rcl, 0, stream)?;
        }
        Ok(())
    }

    /// Copy the current step's dynamic RoPE & paged-attention metadata into static buffers.
    pub(crate) fn update_step_inputs(
        &self,
        cos: &Tensor,
        sin: &Tensor,
        meta: &PagedAttnMeta,
        active_lane: u32,
        stream: &CudaStream,
    ) -> Result<()> {
        write_u32_scalar(active_lane, &self.active_lane_u32, stream)?;
        copy_tensor_into(cos, &self.cos, stream)?;
        copy_tensor_into(sin, &self.sin, stream)?;
        copy_tensor_into(&meta.slot_mapping.to_dtype(DType::I64)?, &self.slot_mapping, stream)?;
        copy_block_table_into(&meta.block_tables, &self.block_tables, stream)?;
        copy_tensor_into(&meta.context_lens.to_dtype(DType::U32)?, &self.context_lens, stream)?;
        if let (Some(src_rbt), Some(dst_rbt)) = (&meta.row_block_tables, &self.row_block_tables) {
            copy_block_table_into(src_rbt, dst_rbt, stream)?;
        }
        if let (Some(src_rcl), Some(dst_rcl)) = (&meta.row_context_lens, &self.row_context_lens) {
            copy_tensor_into(&src_rcl.to_dtype(DType::U32)?, dst_rcl, stream)?;
        }
        Ok(())
    }
}

/// Key for a captured `blk.40` MTP greedy draft graph.
#[derive(Clone, Copy, Eq, Hash, PartialEq)]
pub(crate) struct MtpGraphKey {
    pub(crate) rows: usize,
    pub(crate) draft_vocab: usize,
}

/// Fixed device buffers + bucketed CUDA graph for one `(rows, draft_vocab)` `blk.40` MTP shape.
pub(crate) struct MtpGraphSlot {
    pub(crate) warmed_steps: usize,
    pub(crate) max_blocks: usize,

    pub(crate) input_embeds: Tensor,
    pub(crate) target_hidden: Tensor,
    pub(crate) cos: Tensor,
    pub(crate) sin: Tensor,
    pub(crate) slot_mapping: Tensor,
    pub(crate) block_tables: Tensor,
    pub(crate) context_lens: Tensor,
    pub(crate) cu_context_lens: Tensor,
    pub(crate) row_block_tables: Option<Tensor>,
    pub(crate) row_context_lens: Option<Tensor>,

    pub(crate) chain_hidden: Tensor,
    /// Packed `[id0, p0_bits, id1, p1_bits, id2, p2_bits]` (24 bytes in one D2H read!).
    pub(crate) draft_out_u32: Tensor,
    pub(crate) graph: Option<(usize, CudaGraph)>, // (kv_bucket, graph)
}

impl MtpGraphSlot {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        rows: usize,
        hc: usize,
        hidden: usize,
        half_rot: usize,
        max_blocks: usize,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        let hc_hidden = hc * hidden;
        let (row_block_tables, row_context_lens) = if rows > 1 {
            (
                Some(Tensor::zeros((rows, max_blocks), DType::U32, device)?),
                Some(Tensor::zeros((rows,), DType::U32, device)?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            warmed_steps: 0,
            max_blocks,
            input_embeds: Tensor::zeros((1, rows, hidden), dtype, device)?,
            target_hidden: Tensor::zeros((1, rows, hc_hidden), dtype, device)?,
            cos: Tensor::zeros((1, rows, half_rot), dtype, device)?,
            sin: Tensor::zeros((1, rows, half_rot), dtype, device)?,
            slot_mapping: Tensor::zeros((rows,), DType::I64, device)?,
            block_tables: Tensor::zeros((1, max_blocks), DType::U32, device)?,
            context_lens: Tensor::zeros((1,), DType::U32, device)?,
            cu_context_lens: Tensor::zeros((2,), DType::U32, device)?,
            row_block_tables,
            row_context_lens,
            chain_hidden: Tensor::zeros((1, 1, hc_hidden), dtype, device)?,
            draft_out_u32: Tensor::zeros((6,), DType::U32, device)?,
            graph: None,
        })
    }

    pub(crate) fn paged_meta_host(
        &self,
        kv_len: usize,
        rows: usize,
        block_table: &[u32],
        kv_bucket: usize,
        block_size: usize,
    ) -> PagedAttnMeta {
        let bucket_max_ctx = ((kv_bucket + 1) * 512).min(self.max_blocks * block_size);
        PagedAttnMeta {
            slot_mapping: self.slot_mapping.clone(),
            block_tables: self.block_tables.clone(),
            context_lens: self.context_lens.clone(),
            cu_context_lens: self.cu_context_lens.clone(),
            host_context_lens: vec![kv_len],
            host_query_lens: vec![rows],
            host_block_tables: vec![block_table.to_vec()],
            max_context_len: bucket_max_ctx,
            is_decode: rows == 1,
            row_block_tables: self.row_block_tables.clone(),
            row_context_lens: self.row_context_lens.clone(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn update_inputs_host(
        &self,
        embeds_bf16: &[half::bf16],
        target_hidden: &Tensor,
        cos_bf16: &[half::bf16],
        sin_bf16: &[half::bf16],
        start_pos: usize,
        rows: usize,
        block_table: &[u32],
        block_size: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        upload_host_slice(embeds_bf16, &self.input_embeds, 0, stream)?;
        copy_tensor_into(target_hidden, &self.target_hidden, stream)?;
        upload_host_slice(cos_bf16, &self.cos, 0, stream)?;
        upload_host_slice(sin_bf16, &self.sin, 0, stream)?;

        let kv_len = start_pos + rows;
        let mut slots = [0i64; 8];
        for q in 0..rows {
            let pos = start_pos + q;
            let blk = block_table[pos / block_size] as i64;
            slots[q] = blk * block_size as i64 + (pos % block_size) as i64;
        }
        upload_host_slice(&slots[..rows], &self.slot_mapping, 0, stream)?;
        upload_host_slice(block_table, &self.block_tables, 0, stream)?;
        upload_host_slice(&[kv_len as u32], &self.context_lens, 0, stream)?;
        if let (Some(dst_rbt), Some(dst_rcl)) = (&self.row_block_tables, &self.row_context_lens) {
            let mut rcl = [0u32; 8];
            let bt_stride = self.max_blocks * 4;
            for q in 0..rows {
                upload_host_slice(block_table, dst_rbt, q * bt_stride, stream)?;
                rcl[q] = (start_pos + q + 1) as u32;
            }
            upload_host_slice(&rcl[..rows], dst_rcl, 0, stream)?;
        }
        Ok(())
    }

    pub(crate) fn paged_meta_for(
        &self,
        src: &PagedAttnMeta,
        kv_bucket: usize,
        block_size: usize,
    ) -> PagedAttnMeta {
        let bucket_max_ctx = ((kv_bucket + 1) * 512).min(self.max_blocks * block_size);
        PagedAttnMeta {
            slot_mapping: self.slot_mapping.clone(),
            block_tables: self.block_tables.clone(),
            context_lens: self.context_lens.clone(),
            cu_context_lens: self.cu_context_lens.clone(),
            host_context_lens: src.host_context_lens.clone(),
            host_query_lens: src.host_query_lens.clone(),
            host_block_tables: src.host_block_tables.clone(),
            max_context_len: bucket_max_ctx,
            is_decode: src.is_decode,
            row_block_tables: self.row_block_tables.clone(),
            row_context_lens: self.row_context_lens.clone(),
        }
    }

    pub(crate) fn update_inputs(
        &self,
        embeds: &Tensor,
        target_hidden: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        meta: &PagedAttnMeta,
        stream: &CudaStream,
    ) -> Result<()> {
        copy_tensor_into(embeds, &self.input_embeds, stream)?;
        copy_tensor_into(target_hidden, &self.target_hidden, stream)?;
        copy_tensor_into(cos, &self.cos, stream)?;
        copy_tensor_into(sin, &self.sin, stream)?;
        copy_tensor_into(&meta.slot_mapping.to_dtype(DType::I64)?, &self.slot_mapping, stream)?;
        copy_block_table_into(&meta.block_tables, &self.block_tables, stream)?;
        copy_tensor_into(&meta.context_lens.to_dtype(DType::U32)?, &self.context_lens, stream)?;
        if let (Some(src_rbt), Some(dst_rbt)) = (&meta.row_block_tables, &self.row_block_tables) {
            copy_block_table_into(src_rbt, dst_rbt, stream)?;
        }
        if let (Some(src_rcl), Some(dst_rcl)) = (&meta.row_context_lens, &self.row_context_lens) {
            copy_tensor_into(&src_rcl.to_dtype(DType::U32)?, dst_rcl, stream)?;
        }
        Ok(())
    }
}

/// Top-level graph cache owned by `Qwen4ExpModel` (serialized by an outer `Mutex`).
pub(crate) struct DecodeGraphCache {
    pub(crate) cache_identity: Option<(u64, u64)>,
    pub(crate) slots: HashMap<GraphSlotKey, SeqGraphSlot>,
    pub(crate) mtp_slots: HashMap<MtpGraphKey, MtpGraphSlot>,
}

// SAFETY: `DecodeGraphCache` is always stored inside a `Mutex`, ensuring strictly serialized
// access to all `CudaGraph` handles across threads.
unsafe impl Send for DecodeGraphCache {}

impl DecodeGraphCache {
    pub(crate) fn new() -> Self {
        Self {
            cache_identity: None,
            slots: HashMap::new(),
            mtp_slots: HashMap::new(),
        }
    }

    /// Invalidate all graphs if the underlying `HybridCache` allocations changed.
    pub(crate) fn check_cache_identity(&mut self, identity: (u64, u64)) {
        if self.cache_identity != Some(identity) {
            self.slots.clear();
            self.mtp_slots.clear();
            self.cache_identity = Some(identity);
        }
    }
}

/// Capture `body` on `stream` into an instantiated + pre-uploaded `CudaGraph`, ensuring
/// event tracking is restored and global Q8 caches drop any inside-capture tensor refs
/// before `end_capture`.
pub(crate) fn capture_segment<F>(stream: &Arc<CudaStream>, body: F) -> Result<CudaGraph>
where
    F: FnOnce() -> Result<()>,
{
    // Synchronize the context once before capturing (capture happens once per shape/bucket)
    // so no Copy-stream DMA is in flight while event tracking is briefly paused.
    stream
        .context()
        .synchronize()
        .map_err(|e| candle_core::Error::Msg(format!("cuCtxSynchronize before capture: {e:?}")))?;
    // Clear any stale Q8 keys before capture so behavior inside capture is 100% reproducible.
    naiwa_quant::gguf::fast_mmvq::clear_q8_cache();
    naiwa_quant::clear_moe_q8_cache();
    naiwa_attn::qwen4_exp::clear_hc_q8_cache();
    let _guard = EventTrackingGuard::pause(stream.context());
    stream
        .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
        .map_err(|e| candle_core::Error::Msg(format!("cuStreamBeginCapture failed: {e:?}")))?;
    let res = body();
    // Drop any inside-capture tensor clones held in global Q8 caches BEFORE end_capture.
    naiwa_quant::gguf::fast_mmvq::clear_q8_cache();
    naiwa_quant::clear_moe_q8_cache();
    naiwa_attn::qwen4_exp::clear_hc_q8_cache();
    let flags = sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH;
    let end = stream.end_capture(flags);
    res?;
    let graph = end
        .map_err(|e| candle_core::Error::Msg(format!("cuStreamEndCapture failed: {e:?}")))?
        .ok_or_else(|| candle_core::Error::Msg("cuStreamEndCapture returned null graph".into()))?;
    graph
        .upload()
        .map_err(|e| candle_core::Error::Msg(format!("cuGraphUpload failed: {e:?}")))?;
    Ok(graph)
}

/// Launch a previously captured graph on its stream.
#[inline]
pub(crate) fn launch_graph(graph: &CudaGraph) -> Result<()> {
    graph
        .launch()
        .map_err(|e| candle_core::Error::Msg(format!("cuGraphLaunch failed: {e:?}")))
}

/// Whether decode CUDA graphs are enabled (default: on, unless `NAIWA_NO_DECODE_GRAPH` is set).
#[inline]
pub(crate) fn graphs_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("NAIWA_NO_DECODE_GRAPH").is_none())
}

/// Helper to read raw pointer of a `Tensor` for `HybridCache` identity tracking.
pub(crate) fn raw_tensor_ptr(t: &Tensor) -> Result<u64> {
    let (storage, layout) = t.storage_and_layout();
    let Storage::Cuda(cu) = &*storage else {
        return Ok(0);
    };
    let stream = cu.device.cuda_stream();
    let off = layout.start_offset();
    Ok(match t.dtype() {
        DType::BF16 => cu.as_cuda_slice::<half::bf16>()?.device_ptr(&stream).0 + (off * 2) as u64,
        DType::F16 => cu.as_cuda_slice::<half::f16>()?.device_ptr(&stream).0 + (off * 2) as u64,
        DType::F32 => cu.as_cuda_slice::<f32>()?.device_ptr(&stream).0 + (off * 4) as u64,
        _ => 0,
    })
}
