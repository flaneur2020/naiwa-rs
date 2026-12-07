#![allow(dead_code)]
//! Launch wrappers for the Qwen4-Exp CUDA kernels in `qwen4_exp.cu`.
#![allow(clippy::cast_possible_truncation)]

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use candle_core::{
    cuda_backend::cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut},
    DType, Device, Result, Storage, Tensor,
};

pub const PLE_MAX_NGRAM: usize = 8;
pub const PLE_MAX_HEADS: usize = 64;
pub const QSA_HEAD_DIM: usize = 128;
pub const QSA_MAX_INDEX_HEADS: usize = 8;
pub const ATTN_HEAD_DIM: usize = 256;
const ATTN_TARGET_CTAS: usize = 256;
const ATTN_MIN_ITEMS_PER_SPLIT: usize = 64;
const ATTN_MAX_SPLITS: usize = 32;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q4Tokens {
    pub tok_seq: u64,
    pub tok_local: u64,
    pub seq_start: u64,
    pub seq_len: u64,
    pub n_tokens: i32,
    pub n_seqs: i32,
    pub q_len: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q4Paged {
    pub block_tables: u64,
    pub kv_lens: u64,
    pub max_blocks_per_seq: i32,
    pub block_size: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q4PleHashParams {
    pub multipliers: [u64; PLE_MAX_NGRAM],
    pub vocab_sizes: [u64; PLE_MAX_HEADS],
    pub offsets: [u64; PLE_MAX_HEADS],
    pub ngram_size: i32,
    pub heads_per_ngram: i32,
    pub num_heads: i32,
    pub eos: u32,
}

mod ffi {
    use super::{Q4Paged, Q4PleHashParams, Q4Tokens};
    use core::ffi::c_void;

    extern "C" {
        /// M33 §20.7: the m16n8k16 bf16 MMA score tile against a per-element reference. 0 = agree.
        #[link_name = "naiwa_qwen4_qsa_mma_check"]
        pub(super) fn qwen4_qsa_mma_check(head_dim: i32) -> i32;
        #[link_name = "naiwa_qwen4_router_softmax_topk"]
        pub(super) fn qwen4_router_softmax_topk(
            logits: *const c_void,
            out_vals: *mut f32,
            out_ids: *mut u32,
            n_tokens: i32,
            n_experts: i32,
            top_k: i32,
            renormalize: i32,
            dtype: i32,
            stream: i64,
        );
        #[link_name = "naiwa_qwen4_qk_norm_rope"]
        pub(super) fn qwen4_qk_norm_rope(
            x: *const c_void,
            weight: *const c_void,
            cos_buf: *const c_void,
            sin_buf: *const c_void,
            out: *mut c_void,
            n_tokens: i32,
            n_heads: i32,
            head_dim: i32,
            head_stride: i32,
            half_rot: i32,
            eps: f32,
            dtype: i32,
            stream: i64,
        );
        #[link_name = "naiwa_qwen4_qsa_gate_mul"]
        pub(super) fn qwen4_qsa_gate_mul(
            y: *const c_void,
            q_gate: *const c_void,
            out: *mut c_void,
            total_elems: i32,
            head_dim: i32,
            dtype: i32,
            stream: i64,
        );
        #[link_name = "naiwa_qwen4_hc_norm"]
        pub(super) fn qwen4_hc_norm(
            x: *const c_void,
            weight: *const f32,
            out: *mut c_void,
            rows: i32,
            hc: i32,
            hidden: i32,
            eps: f32,
            dtype: i32,
            stream: i64,
        );
        #[link_name = "naiwa_qwen4_hc_mix"]
        pub(super) fn qwen4_hc_mix(
            xn: *const c_void,
            gate: *const c_void,
            out: *mut c_void,
            tokens: i32,
            hc: i32,
            hidden: i32,
            dtype: i32,
            stream: i64,
        );
        #[link_name = "naiwa_qwen4_hc_down_inject_act"]
        pub(super) fn qwen4_hc_down_inject_act(
            xn: *const c_void,
            w_down: *const c_void,
            w_inject: *const c_void,
            lo_out: *mut c_void,
            inject_out: *mut c_void,
            tokens: i32,
            rank: i32,
            hc: i32,
            width: i32,
            dtype: i32,
            stream: i64,
        );
        #[link_name = "naiwa_qwen4_hc_up_mix"]
        pub(super) fn qwen4_hc_up_mix(
            xn: *const c_void,
            lo: *const c_void,
            w_up: *const c_void,
            out: *mut c_void,
            tokens: i32,
            rank: i32,
            hc: i32,
            hidden: i32,
            dtype: i32,
            stream: i64,
        );
        #[link_name = "naiwa_qwen4_hc_down_inject_act_quant"]
        pub(super) fn qwen4_hc_down_inject_act_quant(
            xn: *const c_void,
            w_down: *const c_void,
            w_inject: *const c_void,
            lo_out: *mut c_void,
            inject_out: *mut c_void,
            q8_scratch: *mut c_void,
            skip_quant: i32,
            tokens: i32,
            rank: i32,
            hc: i32,
            width: i32,
            dtype: i32,
            quant_type: i32,
            stream: i64,
        );
        #[link_name = "naiwa_qwen4_hc_up_mix_quant"]
        pub(super) fn qwen4_hc_up_mix_quant(
            xn: *const c_void,
            lo: *const c_void,
            w_up: *const c_void,
            out: *mut c_void,
            tokens: i32,
            rank: i32,
            hc: i32,
            hidden: i32,
            dtype: i32,
            quant_type: i32,
            stream: i64,
        );
        #[link_name = "naiwa_qwen4_gated_add"]
        pub(super) fn qwen4_gated_add(
            routed: *const c_void,
            shared: *const c_void,
            gate: *const c_void,
            out: *mut c_void,
            rows: i32,
            hidden: i32,
            dtype: i32,
            routed_is_f32: i32,
            stream: i64,
        );
        #[link_name = "naiwa_qwen4_router_and_shexp_gate_gemv"]
        pub(super) fn qwen4_router_and_shexp_gate_gemv(
            xs: *const c_void,
            w_router: *const c_void,
            w_shexp: *const c_void,
            router_out: *mut c_void,
            shexp_out: *mut c_void,
            n_tokens: i32,
            n_experts: i32,
            hidden: i32,
            dtype: i32,
            stream: i64,
        );
        #[link_name = "naiwa_qwen4_argmax_rows"]
        pub(super) fn qwen4_argmax_rows(
            logits: *const c_void,
            scratch: *mut c_void,
            out_ids: *mut u32,
            rows: i32,
            vocab: i32,
            dtype: i32,
            stream: i64,
        );
        #[link_name = "naiwa_qwen4_topk3_rows_with_prob"]
        pub(super) fn qwen4_topk3_rows_with_prob(
            logits: *const c_void,
            scratch: *mut c_void,
            out_packed6: *mut u32,
            rows: i32,
            vocab: i32,
            dtype: i32,
            stream: i64,
        );
        #[link_name = "naiwa_qwen4_topk_rows"]
        pub(super) fn qwen4_topk_rows(
            logits: *const c_void,
            scratch: *mut c_void,
            out_ids: *mut u32,
            out_vals: *mut f32,
            rows: i32,
            vocab: i32,
            k: i32,
            dtype: i32,
            stream: i64,
        );
        #[link_name = "naiwa_qwen4_dflash_grouped_conv"]
        pub(super) fn qwen4_dflash_grouped_conv(
            x: *const c_void,
            coeffs: *const c_void,
            base: *const f32,
            out: *mut c_void,
            m: i32,
            hidden: i32,
            taps: i32,
            num_groups: i32,
            group_size: i32,
            side: i32,
            dtype: i32,
            stream: i64,
        );
        #[link_name = "naiwa_qwen4_dflash_qk_norm_rope"]
        pub(super) fn qwen4_dflash_qk_norm_rope(
            q: *mut c_void,
            k: *mut c_void,
            q_norm_w: *const c_void,
            k_norm_w: *const c_void,
            cos: *const c_void,
            sin: *const c_void,
            m: i32,
            n_q_heads: i32,
            n_kv_heads: i32,
            head_dim: i32,
            half_rot: i32,
            eps: f32,
            dtype: i32,
            stream: i64,
        );
        #[link_name = "naiwa_qwen4_dflash_causal_gqa"]
        pub(super) fn qwen4_dflash_causal_gqa(
            q: *const c_void,
            k_ctx: *const c_void,
            v_ctx: *const c_void,
            k_blk: *const c_void,
            v_blk: *const c_void,
            prefix_len_dev: *const u32,
            out: *mut c_void,
            m: i32,
            prefix_len_val: i32,
            ring_cap: i32,
            sliding_window: i32,
            n_q_heads: i32,
            n_kv_heads: i32,
            is_causal: i32,
            scale: f32,
            v_scale: f32,
            dtype: i32,
            stream: i64,
        );
        #[link_name = "naiwa_qwen4_dflash_write_ctx_kv"]
        pub(super) fn qwen4_dflash_write_ctx_kv(
            k_in: *const c_void,
            v_in: *const c_void,
            k_ctx: *mut c_void,
            v_ctx: *mut c_void,
            n: i32,
            n_kv_heads: i32,
            head_dim: i32,
            ring_cap: i32,
            start_pos: i32,
            v_scale: f32,
            dtype: i32,
            stream: i64,
        );
        #[link_name = "naiwa_qwen4_dflash_add_rmsnorm"]
        pub(super) fn qwen4_dflash_add_rmsnorm(
            res: *const c_void,
            delta: *const c_void,
            weight: *const c_void,
            res_out: *mut c_void,
            norm_out: *mut c_void,
            m: i32,
            hidden: i32,
            eps: f32,
            dtype: i32,
            stream: i64,
        );
        #[link_name = "naiwa_qwen4_argmax_rows_with_prob"]
        pub(super) fn qwen4_argmax_rows_with_prob(
            logits: *const c_void,
            scratch: *mut c_void,
            out_ids: *mut u32,
            out_probs: *mut f32,
            rows: i32,
            vocab: i32,
            dtype: i32,
            stream: i64,
        );
        #[link_name = "naiwa_qwen4_broadcast_add_hc"]
        pub(super) fn qwen4_broadcast_add_hc(
            hidden: *const c_void,
            embeds: *const c_void,
            out: *mut c_void,
            rows: i32,
            hc: i32,
            hidden_dim: i32,
            dtype: i32,
            stream: i64,
        );
        #[link_name = "naiwa_qwen4_gated_add_hc_combine"]
        pub(super) fn qwen4_gated_add_hc_combine(
            res: *const c_void,
            routed: *const c_void,
            shared: *const c_void,
            gate: *const c_void,
            inject: *const c_void,
            res_out: *mut c_void,
            next_weight: *const f32,
            xn_out: *mut c_void,
            q8_out: *mut c_void,
            rows: i32,
            hc: i32,
            hidden: i32,
            eps: f32,
            dtype: i32,
            routed_is_f32: i32,
            stream: i64,
        );
        #[link_name = "naiwa_qwen4_hc_combine"]
        pub(super) fn qwen4_hc_combine(
            res: *const c_void,
            block_out: *const c_void,
            inject: *const c_void,
            res_out: *mut c_void,
            next_weight: *const f32,
            xn_out: *mut c_void,
            q8_out: *mut c_void,
            rows: i32,
            hc: i32,
            hidden: i32,
            eps: f32,
            dtype: i32,
            stream: i64,
        );
        #[link_name = "naiwa_qwen4_ple_hash"]
        pub(super) fn qwen4_ple_hash(
            tokens: *const u32,
            layout: Q4Tokens,
            hist_pool: *const f32,
            slots: *const u32,
            hist_len: i32,
            params: *const Q4PleHashParams,
            rows_out: *mut i64,
            stream: i64,
        );
        #[link_name = "naiwa_qwen4_ple_hist_update"]
        pub(super) fn qwen4_ple_hist_update(
            tokens: *const u32,
            layout: Q4Tokens,
            hist_pool: *mut f32,
            slots: *const u32,
            hist_len: i32,
            stream: i64,
        );
        #[link_name = "naiwa_qwen4_ple_gather"]
        pub(super) fn qwen4_ple_gather(
            rows: *const i64,
            n_lookups: i32,
            shard_ptrs: *const u64,
            shard_starts: *const i64,
            n_shards: i32,
            head_dim: i32,
            out: *mut c_void,
            stream: i64,
        );
        #[link_name = "naiwa_qwen4_ple_gather_quant"]
        pub(super) fn qwen4_ple_gather_quant(
            rows: *const i64,
            n_lookups: i32,
            data: *const u8,
            scales: *const c_void,
            head_dim: i32,
            format: i32,
            out: *mut c_void,
            stream: i64,
        );
        #[allow(dead_code)]
        #[link_name = "naiwa_qwen4_qsa_topk"]
        pub(super) fn qwen4_qsa_topk(
            scores: *const f32,
            score_stride: i32,
            layout: Q4Tokens,
            paged: Q4Paged,
            ratio: i32,
            topk: i32,
            selected: *mut i32,
            n_selected: *mut i32,
            stream: i64,
        );
        #[link_name = "naiwa_qwen4_ple_gate"]
        pub(super) fn qwen4_ple_gate(
            key: *const c_void,
            hidden_states: *const c_void,
            value: *const c_void,
            w_key: *const f32,
            w_query: *const f32,
            w_conv: *const f32,
            gated_out: *mut c_void,
            normed_out: *mut c_void,
            tokens: i32,
            hc: i32,
            hidden: i32,
            eps: f32,
            dtype: i32,
            stream: i64,
        );
        #[link_name = "naiwa_qwen4_ple_conv"]
        pub(super) fn qwen4_ple_conv(
            normed: *const c_void,
            gated: *const c_void,
            residual: *const c_void,
            weight: *const c_void,
            state_pool: *mut c_void,
            slots: *const u32,
            out: *mut c_void,
            layout: Q4Tokens,
            channels: i32,
            kernel_size: i32,
            dilation: i32,
            state_len: i32,
            dtype: i32,
            stream: i64,
        );
        #[link_name = "naiwa_qwen4_qsa_aux_write"]
        pub(super) fn qwen4_qsa_aux_write(
            raw_key: *const c_void,
            cos: *const c_void,
            sin: *const c_void,
            slot_mapping: *const i64,
            aux: *mut c_void,
            n_tokens: i32,
            key_dim: i32,
            half_rot: i32,
            aux_dim: i32,
            dtype: i32,
            stream: i64,
        );
        #[link_name = "naiwa_qwen4_qsa_finalize"]
        pub(super) fn qwen4_qsa_finalize(
            aux: *const c_void,
            block_keys: *mut c_void,
            layout: Q4Tokens,
            paged: Q4Paged,
            norm_weight: *const f32,
            ratio: i32,
            half_rot: i32,
            aux_dim: i32,
            eps: f32,
            dtype: i32,
            stream: i64,
        );
        #[link_name = "naiwa_qwen4_qsa_select"]
        pub(super) fn qwen4_qsa_select(
            q: *const c_void,
            block_keys: *const c_void,
            layout: Q4Tokens,
            paged: Q4Paged,
            scores: *mut f32,
            score_stride: i32,
            n_heads: i32,
            ratio: i32,
            topk: i32,
            key_dim: i32,
            selected: *mut i32,
            n_selected: *mut i32,
            dtype: i32,
            stream: i64,
        );
        #[link_name = "naiwa_qwen4_qsa_attention"]
        pub(super) fn qwen4_qsa_attention(
            q: *const c_void,
            k_cache: *const c_void,
            v_cache: *const c_void,
            layout: Q4Tokens,
            paged: Q4Paged,
            selected: *const i32,
            n_selected: *const i32,
            topk: i32,
            ratio: i32,
            n_q_heads: i32,
            n_kv_heads: i32,
            splits: i32,
            items_per_split: i32,
            scale: f32,
            flashinfer_layout: i32,
            out: *mut c_void,
            part_acc: *mut f32,
            part_ml: *mut f32,
            dtype: i32,
            stream: i64,
        );
        #[link_name = "naiwa_qwen4_qsa_finalize_and_write_ring"]
        pub(super) fn qwen4_qsa_finalize_and_write_ring(
            raw_key: *const c_void,
            cos: *const c_void,
            sin: *const c_void,
            cache_slots: *const i32,
            aux_ring: *mut c_void,
            block_keys: *mut c_void,
            layout: Q4Tokens,
            paged: Q4Paged,
            norm_weight: *const f32,
            ratio: i32,
            key_dim: i32,
            half_rot: i32,
            aux_dim: i32,
            ring_len: i32,
            eps: f32,
            dtype: i32,
            stream: i64,
        );
        #[link_name = "naiwa_qwen4_kv_write_paged4"]
        pub(super) fn qwen4_kv_write_paged4(
            k_tok: *const c_void,
            v_tok: *const c_void,
            write_slots_4: *const i32,
            kv_pool: *mut c_void,
            n_tokens: i32,
            n_kv_heads: i32,
            dtype: i32,
            stream: i64,
        );
        #[link_name = "naiwa_qwen4_kv_patch_table"]
        pub(super) fn qwen4_kv_patch_table(
            gpu_slot_of: *mut i32,
            page_ids: *const i32,
            new_slots: *const i32,
            n_patches: i32,
            stream: i64,
        );
        #[link_name = "naiwa_qwen4_qsa_partition_hits_misses"]
        pub(super) fn qwen4_qsa_partition_hits_misses(
            selected: *const i32,
            n_selected: *const i32,
            gpu_slot_of: *const i32,
            layout: Q4Tokens,
            paged: Q4Paged,
            topk: i32,
            ratio: i32,
            dense_mode: i32,
            hit_stride: i32,
            max_stage_pages: i32,
            tok_offset: i32,
            tile_tokens: i32,
            hit_slots: *mut i32,
            n_hits: *mut i32,
            miss_stage_idx: *mut i32,
            n_misses: *mut i32,
            doorbell_hdr: *mut u32,
            doorbell_pages: *mut i32,
            target_seq: u32,
            stream: i64,
        );
        #[link_name = "naiwa_qwen4_qsa_attention_partial"]
        pub(super) fn qwen4_qsa_attention_partial(
            q: *const c_void,
            kv_pool: *const c_void,
            layout: Q4Tokens,
            paged: Q4Paged,
            slot_list: *const i32,
            n_list: *const i32,
            gpu_slot_of: *const i32,
            slot_stride: i32,
            ratio: i32,
            n_q_heads: i32,
            n_kv_heads: i32,
            splits: i32,
            items_per_split: i32,
            tok_offset: i32,
            tile_tokens: i32,
            include_tail: i32,
            scale: f32,
            part_acc: *mut f32,
            part_ml: *mut f32,
            dtype: i32,
            stream: i64,
        );
        #[link_name = "naiwa_qwen4_qsa_attention_resident"]
        pub(super) fn qwen4_qsa_attention_resident(
            q: *const c_void,
            kv_pool: *const c_void,
            layout: Q4Tokens,
            paged: Q4Paged,
            selected: *const i32,
            n_selected: *const i32,
            gpu_slot_of: *const i32,
            topk: i32,
            ratio: i32,
            n_tokens: i32,
            n_q_heads: i32,
            n_kv_heads: i32,
            splits: i32,
            items_per_split: i32,
            scale: f32,
            out: *mut c_void,
            part_acc: *mut f32,
            part_ml: *mut f32,
            dtype: i32,
            stream: i64,
        );
        #[link_name = "naiwa_qwen4_qsa_merge_lse"]
        pub(super) fn qwen4_qsa_merge_lse(
            hit_acc: *const f32,
            hit_ml: *const f32,
            hit_splits: i32,
            miss_acc: *const f32,
            miss_ml: *const f32,
            miss_splits: i32,
            out: *mut c_void,
            out_row_offset: i32,
            num_rows: i32,
            dtype: i32,
            stream: i64,
        );
    }
}

/// Device address of a tensor's first element. The tensor must stay alive while it is used.
pub fn dev_ptr(t: &Tensor) -> Result<u64> {
    let (storage, layout) = t.storage_and_layout();
    let Storage::Cuda(storage) = &*storage else {
        candle_core::bail!("expected a CUDA tensor");
    };
    macro_rules! ptr {
        ($ty:ty) => {{
            let slice = storage.as_cuda_slice::<$ty>()?;
            slice
                .slice(layout.start_offset()..)
                .device_ptr(slice.stream())
                .0
        }};
    }
    Ok(match t.dtype() {
        DType::BF16 => ptr!(half::bf16),
        DType::F16 => ptr!(half::f16),
        DType::F32 => ptr!(f32),
        DType::U32 => ptr!(u32),
        DType::I32 => ptr!(i32),
        DType::I64 => ptr!(i64),
        DType::U8 => ptr!(u8),
        other => candle_core::bail!("unsupported dtype {other:?} for a raw device pointer"),
    })
}

fn opt_ptr(t: Option<&Tensor>) -> Result<u64> {
    t.map_or(Ok(0), dev_ptr)
}

fn stream(device: &Device) -> Result<i64> {
    Ok(device.as_cuda_device()?.cuda_stream().cu_stream() as i64)
}

fn dtype_code(dtype: DType) -> Result<i32> {
    match dtype {
        DType::F16 => Ok(0),
        DType::BF16 => Ok(1),
        DType::F32 => Ok(2),
        other => candle_core::bail!("Qwen4-Exp CUDA kernels do not support {other:?}"),
    }
}

fn half_dtype_code(dtype: DType) -> Result<i32> {
    match dtype {
        DType::F16 => Ok(0),
        DType::BF16 => Ok(1),
        other => candle_core::bail!("Qwen4-Exp QSA kernels require f16/bf16, got {other:?}"),
    }
}

fn empty(shape: &[usize], dtype: DType, device: &Device) -> Result<Tensor> {
    // Safety: every element is written by the kernel before it is read.
    unsafe { Tensor::empty(shape, dtype, device) }
}

/// Device-side token layout; `None` fields mean decode, where token `t` is sequence `t`'s new token.
#[derive(Clone)]
pub struct TokenLayout {
    pub tok_seq: Option<Tensor>,
    pub tok_local: Option<Tensor>,
    pub seq_start: Option<Tensor>,
    pub seq_len: Option<Tensor>,
    /// Kv length after this step per sequence; `None` means the paged metadata's own lengths.
    pub kv_lens: Option<Tensor>,
    pub n_tokens: usize,
    pub n_seqs: usize,
    // Tokens per sequence of the rectangular (tensor-free) layout
    pub q_len: usize,
}

impl TokenLayout {
    /// `q_len` consecutive new tokens per sequence (decode is `q_len` 1); kv lengths come from the paged
    /// metadata, so nothing is staged from the host and the layout is graph-safe.
    pub fn rectangular(n_seqs: usize, q_len: usize) -> Self {
        Self {
            tok_seq: None,
            tok_local: None,
            seq_start: None,
            seq_len: None,
            kv_lens: None,
            n_tokens: n_seqs * q_len,
            n_seqs,
            q_len,
        }
    }

    /// `seqs[i]` is `(start, len)` on the flattened token axis, `kv_lens[i]` its kv length after this step.
    pub fn from_host(
        seqs: &[(usize, usize)],
        kv_lens: &[usize],
        n_tokens: usize,
        device: &Device,
    ) -> Result<Self> {
        let mut tok_seq = vec![-1i32; n_tokens];
        let mut tok_local = vec![0i32; n_tokens];
        for (seq, &(start, len)) in seqs.iter().enumerate() {
            for local in 0..len {
                tok_seq[start + local] = seq as i32;
                tok_local[start + local] = local as i32;
            }
        }
        let starts = seqs.iter().map(|(s, _)| *s as i32).collect::<Vec<_>>();
        let lens = seqs.iter().map(|(_, l)| *l as i32).collect::<Vec<_>>();
        Ok(Self {
            tok_seq: Some(Tensor::from_vec(tok_seq, n_tokens, device)?),
            tok_local: Some(Tensor::from_vec(tok_local, n_tokens, device)?),
            seq_start: Some(Tensor::from_vec(starts, seqs.len(), device)?),
            seq_len: Some(Tensor::from_vec(lens, seqs.len(), device)?),
            kv_lens: Some(Tensor::from_vec(
                kv_lens.iter().map(|l| *l as u32).collect::<Vec<_>>(),
                kv_lens.len(),
                device,
            )?),
            n_tokens,
            n_seqs: seqs.len(),
            q_len: 1,
        })
    }

    fn ffi(&self) -> Result<Q4Tokens> {
        Ok(Q4Tokens {
            tok_seq: opt_ptr(self.tok_seq.as_ref())?,
            tok_local: opt_ptr(self.tok_local.as_ref())?,
            seq_start: opt_ptr(self.seq_start.as_ref())?,
            seq_len: opt_ptr(self.seq_len.as_ref())?,
            n_tokens: self.n_tokens as i32,
            n_seqs: self.n_seqs as i32,
            q_len: self.q_len as i32,
        })
    }
}

/// 32-bit `[seqs, max_blocks]` block tables and `[seqs]` kv lengths after this step.
pub struct PagedView<'a> {
    pub block_tables: &'a Tensor,
    pub kv_lens: &'a Tensor,
    pub block_size: usize,
}

impl PagedView<'_> {
    fn ffi(&self) -> Result<Q4Paged> {
        Ok(Q4Paged {
            block_tables: dev_ptr(self.block_tables)?,
            kv_lens: dev_ptr(self.kv_lens)?,
            max_blocks_per_seq: self.block_tables.dim(1)? as i32,
            block_size: self.block_size as i32,
        })
    }
}

/// Grouped RMSNorm over each of the `hc` streams of `x: [tokens, hc * hidden]`.
pub fn hc_norm(x: &Tensor, weight: &Tensor, hc: usize, eps: f64) -> Result<Tensor> {
    let x = x.contiguous()?;
    let width = x.dim(candle_core::D::Minus1)?;
    let rows = x.elem_count() / (width / hc);
    let out = empty(x.dims(), x.dtype(), x.device())?;
    unsafe {
        ffi::qwen4_hc_norm(
            dev_ptr(&x)? as *const _,
            dev_ptr(weight)? as *const f32,
            dev_ptr(&out)? as *mut _,
            rows as i32,
            hc as i32,
            (width / hc) as i32,
            eps as f32,
            dtype_code(x.dtype())?,
            stream(x.device())?,
        );
    }
    Ok(out)
}

/// Mean over streams of `xn * sigmoid(gate)`: `[.., hc * hidden] -> [.., hidden]`.
pub fn hc_mix(xn: &Tensor, gate: &Tensor, hc: usize) -> Result<Tensor> {
    let xn = xn.contiguous()?;
    let gate = gate.contiguous()?;
    let width = xn.dim(candle_core::D::Minus1)?;
    let hidden = width / hc;
    let tokens = xn.elem_count() / width;
    let mut shape = xn.dims().to_vec();
    *shape.last_mut().expect("rank >= 1") = hidden;
    let out = empty(&shape, xn.dtype(), xn.device())?;
    unsafe {
        ffi::qwen4_hc_mix(
            dev_ptr(&xn)? as *const _,
            dev_ptr(&gate)? as *const _,
            dev_ptr(&out)? as *mut _,
            tokens as i32,
            hc as i32,
            hidden as i32,
            dtype_code(xn.dtype())?,
            stream(xn.device())?,
        );
    }
    Ok(out)
}

/// Maximum token count handled by the fused small-batch Hyper-Connection kernels.
pub const HC_FUSED_MAX_TOKENS: usize = 8;

/// Fused `lo = silu((xn @ w_down^T) / hc)` and optional `inject = xn @ w_inject^T` for `tokens <= 8`.
pub fn hc_down_inject_act(
    xn: &Tensor,
    w_down: &Tensor,
    w_inject: Option<&Tensor>,
    hc: usize,
) -> Result<(Tensor, Option<Tensor>)> {
    let xn = xn.contiguous()?;
    let w_down = w_down.contiguous()?;
    let w_inject = w_inject.map(|w| w.contiguous()).transpose()?;
    let width = xn.dim(candle_core::D::Minus1)?;
    let (rank, w_in) = w_down.dims2()?;
    if w_in != width {
        candle_core::bail!("hc_down_inject_act: w_down in_dim {w_in} != xn width {width}");
    }
    let tokens = xn.elem_count() / width;
    if tokens == 0 || tokens > HC_FUSED_MAX_TOKENS {
        candle_core::bail!("hc_down_inject_act: tokens {tokens} not in 1..={HC_FUSED_MAX_TOKENS}");
    }
    let mut lo_shape = xn.dims().to_vec();
    *lo_shape.last_mut().expect("rank >= 1") = rank;
    let lo_out = empty(&lo_shape, xn.dtype(), xn.device())?;
    let inject_out = if w_inject.is_some() {
        let mut inj_shape = xn.dims().to_vec();
        *inj_shape.last_mut().expect("rank >= 1") = hc;
        Some(empty(&inj_shape, xn.dtype(), xn.device())?)
    } else {
        None
    };
    unsafe {
        ffi::qwen4_hc_down_inject_act(
            dev_ptr(&xn)? as *const _,
            dev_ptr(&w_down)? as *const _,
            opt_ptr(w_inject.as_ref())? as *const _,
            dev_ptr(&lo_out)? as *mut _,
            opt_ptr(inject_out.as_ref())? as *mut _,
            tokens as i32,
            rank as i32,
            hc as i32,
            width as i32,
            dtype_code(xn.dtype())?,
            stream(xn.device())?,
        );
    }
    Ok((lo_out, inject_out))
}

/// Fused `out[t, i] = mean_c(xn[t, c, i] * sigmoid((lo[t] @ w_up^T)[c, i]))` for `tokens <= 8`.
pub fn hc_up_mix(xn: &Tensor, lo: &Tensor, w_up: &Tensor, hc: usize) -> Result<Tensor> {
    let xn = xn.contiguous()?;
    let lo = lo.contiguous()?;
    let w_up = w_up.contiguous()?;
    let width = xn.dim(candle_core::D::Minus1)?;
    let hidden = width / hc;
    let (w_out, rank) = w_up.dims2()?;
    if w_out != width {
        candle_core::bail!("hc_up_mix: w_up out_dim {w_out} != xn width {width}");
    }
    let tokens = xn.elem_count() / width;
    if tokens == 0 || tokens > HC_FUSED_MAX_TOKENS {
        candle_core::bail!("hc_up_mix: tokens {tokens} not in 1..={HC_FUSED_MAX_TOKENS}");
    }
    let mut shape = xn.dims().to_vec();
    *shape.last_mut().expect("rank >= 1") = hidden;
    let out = empty(&shape, xn.dtype(), xn.device())?;
    unsafe {
        ffi::qwen4_hc_up_mix(
            dev_ptr(&xn)? as *const _,
            dev_ptr(&lo)? as *const _,
            dev_ptr(&w_up)? as *const _,
            dev_ptr(&out)? as *mut _,
            tokens as i32,
            rank as i32,
            hc as i32,
            hidden as i32,
            dtype_code(xn.dtype())?,
            stream(xn.device())?,
        );
    }
    Ok(out)
}

/// Supported quant dtype code for `hc_down_inject_act_quant` (`Q8_0=8`, `Q5_K=13`).
pub fn hc_down_quant_code(dtype: candle_core::quantized::GgmlDType, width: usize) -> Option<i32> {
    match dtype {
        candle_core::quantized::GgmlDType::Q8_0 if width.is_multiple_of(32) => Some(8),
        candle_core::quantized::GgmlDType::Q5K if width.is_multiple_of(256) => Some(13),
        _ => None,
    }
}

/// Supported quant dtype code for `hc_up_mix_quant` (`Q8_0=8`, `Q5_K=13`, `Q6_K=14`).
pub fn hc_up_quant_code(dtype: candle_core::quantized::GgmlDType, rank: usize) -> Option<i32> {
    match dtype {
        candle_core::quantized::GgmlDType::Q8_0 if rank.is_multiple_of(32) => Some(8),
        candle_core::quantized::GgmlDType::Q5K if rank.is_multiple_of(256) => Some(13),
        candle_core::quantized::GgmlDType::Q6K if rank.is_multiple_of(256) => Some(14),
        _ => None,
    }
}

struct HcQ8Key {
    /// Kept alive so the underlying CUDA allocation cannot be recycled while cached.
    _src: Tensor,
    ptr: u64,
    tokens: usize,
    width: usize,
    dtype: DType,
}

struct HcQ8Entry {
    buf: CudaSlice<u8>,
    buf_ptr: u64,
    key: Option<HcQ8Key>,
}

impl HcQ8Entry {
    fn alloc(dev: &candle_core::CudaDevice, bytes: usize) -> Result<Self> {
        let buf = unsafe { dev.alloc::<u8>(bytes)? };
        let stream = dev.cuda_stream();
        let buf_ptr = buf.device_ptr(&stream).0;
        Ok(Self {
            buf,
            buf_ptr,
            key: None,
        })
    }

    fn ensure(&mut self, dev: &candle_core::CudaDevice, bytes: usize) -> Result<u64> {
        if self.buf.len() < bytes {
            self.buf = unsafe { dev.alloc::<u8>(bytes)? };
            let stream = dev.cuda_stream();
            self.buf_ptr = self.buf.device_ptr(&stream).0;
            self.key = None;
        }
        Ok(self.buf_ptr)
    }
}

static HC_Q8_SCRATCH: OnceLock<Mutex<HashMap<usize, HcQ8Entry>>> = OnceLock::new();
static ARGMAX_SCRATCH: OnceLock<Mutex<HashMap<usize, CudaSlice<u8>>>> = OnceLock::new();

/// Drop any cached `HcQ8Key` tensor references without freeing the per-stream scratch buffers.
/// Call before `cuStreamEndCapture` so no inside-capture `Tensor` escapes.
pub fn clear_hc_q8_cache() {
    if let Some(map) = HC_Q8_SCRATCH.get() {
        for entry in map.lock().unwrap().values_mut() {
            entry.key = None;
        }
    }
}

/// Mark a static outside-capture `xn` buffer as already quantized into `HC_Q8_SCRATCH` on this
/// stream (written by the previous layer's `combine_gated_add_into`), so a captured CUDA graph
/// skips the redundant `q4_quantize_xn_q8_kernel` launch on every layer!
pub fn seed_hc_q8_key(xn: &Tensor) -> Result<()> {
    let width = xn.dim(candle_core::D::Minus1)?;
    let tokens = xn.elem_count() / width.max(1);
    if tokens == 0 || tokens > HC_FUSED_MAX_TOKENS || !width.is_multiple_of(32) {
        return Ok(());
    }
    let dev = xn.device().as_cuda_device()?;
    let cu_stream = dev.cuda_stream();
    let q8_bytes = (width / 32) * tokens * 48;
    let mut map = HC_Q8_SCRATCH
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap();
    let entry = match map.entry(cu_stream.cu_stream() as usize) {
        std::collections::hash_map::Entry::Occupied(o) => o.into_mut(),
        std::collections::hash_map::Entry::Vacant(v) => {
            v.insert(HcQ8Entry::alloc(dev, q8_bytes.max(128 * 1024))?)
        }
    };
    let _ = entry.ensure(dev, q8_bytes)?;
    entry.key = Some(HcQ8Key {
        _src: xn.clone(),
        ptr: dev_ptr(xn)?,
        tokens,
        width,
        dtype: xn.dtype(),
    });
    Ok(())
}

/// Fused quantized `lo = silu(down(xn) / hc)` + optional `inject(xn)` for `tokens <= 8`.
pub fn hc_down_inject_act_quant(
    xn: &Tensor,
    w_down: &candle_core::quantized::QTensor,
    w_inject: Option<&candle_core::quantized::QTensor>,
    hc: usize,
) -> Result<(Tensor, Option<Tensor>)> {
    hc_down_inject_act_quant_into(xn, w_down, w_inject, hc, None)
}

/// Same as [`hc_down_inject_act_quant`], optionally writing `inject` directly into `inject_dst`.
pub fn hc_down_inject_act_quant_into(
    xn: &Tensor,
    w_down: &candle_core::quantized::QTensor,
    w_inject: Option<&candle_core::quantized::QTensor>,
    hc: usize,
    inject_dst: Option<&Tensor>,
) -> Result<(Tensor, Option<Tensor>)> {
    let xn = xn.contiguous()?;
    let width = xn.dim(candle_core::D::Minus1)?;
    let (rank, w_in) = w_down.shape().dims2()?;
    if w_in != width {
        candle_core::bail!("hc_down_inject_act_quant: w_down in_dim {w_in} != xn width {width}");
    }
    let qcode = hc_down_quant_code(w_down.dtype(), width).ok_or_else(|| {
        candle_core::Error::Msg(format!(
            "hc_down_inject_act_quant: unsupported dtype {:?} for width {width}",
            w_down.dtype()
        ))
    })?;
    if let Some(wi) = w_inject {
        if wi.dtype() != w_down.dtype() {
            candle_core::bail!("hc_down_inject_act_quant: w_inject dtype mismatch");
        }
    }
    let tokens = xn.elem_count() / width;
    if tokens == 0 || tokens > HC_FUSED_MAX_TOKENS {
        candle_core::bail!("hc_down_inject_act_quant: tokens {tokens} not in 1..={HC_FUSED_MAX_TOKENS}");
    }
    let mut lo_shape = xn.dims().to_vec();
    *lo_shape.last_mut().expect("rank >= 1") = rank;
    let lo_out = empty(&lo_shape, xn.dtype(), xn.device())?;
    let inject_out = if w_inject.is_some() {
        if let Some(dst) = inject_dst {
            Some(dst.clone())
        } else {
            let mut inj_shape = xn.dims().to_vec();
            *inj_shape.last_mut().expect("rank >= 1") = hc;
            Some(empty(&inj_shape, xn.dtype(), xn.device())?)
        }
    } else {
        None
    };
    let dev = xn.device().as_cuda_device()?;
    let cu_stream = dev.cuda_stream();
    let wd_ptr = w_down.device_ptr()? as *const core::ffi::c_void;
    let wi_ptr = match w_inject {
        Some(wi) => wi.device_ptr()? as *const core::ffi::c_void,
        None => std::ptr::null(),
    };
    let xn_ptr = dev_ptr(&xn)?;
    let mut scratch_map = if qcode == 8 {
        Some(HC_Q8_SCRATCH.get_or_init(|| Mutex::new(HashMap::new())).lock().unwrap())
    } else {
        None
    };
    let q8_bytes = (width / 32) * tokens * 48;
    let mut skip_quant = 0i32;
    let q8_ptr = if let Some(ref mut map) = scratch_map {
        let entry = match map.entry(cu_stream.cu_stream() as usize) {
            std::collections::hash_map::Entry::Occupied(o) => o.into_mut(),
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert(HcQ8Entry::alloc(dev, q8_bytes.max(128 * 1024))?)
            }
        };
        let ptr = entry.ensure(dev, q8_bytes)?;
        if let Some(ref k) = entry.key {
            if k.ptr == xn_ptr && k.tokens == tokens && k.width == width && k.dtype == xn.dtype() {
                skip_quant = 1;
            }
        }
        if skip_quant == 0 {
            entry.key = Some(HcQ8Key {
                _src: xn.clone(),
                ptr: xn_ptr,
                tokens,
                width,
                dtype: xn.dtype(),
            });
        }
        ptr as *mut core::ffi::c_void
    } else {
        std::ptr::null_mut()
    };
    unsafe {
        ffi::qwen4_hc_down_inject_act_quant(
            xn_ptr as *const _,
            wd_ptr,
            wi_ptr,
            dev_ptr(&lo_out)? as *mut _,
            opt_ptr(inject_out.as_ref())? as *mut _,
            q8_ptr,
            skip_quant,
            tokens as i32,
            rank as i32,
            hc as i32,
            width as i32,
            dtype_code(xn.dtype())?,
            qcode,
            cu_stream.cu_stream() as i64,
        );
    }
    Ok((lo_out, inject_out))
}

/// Fused quantized `out = mean_c(xn[c] * sigmoid(up(lo)[c]))` for `tokens <= 8`.
pub fn hc_up_mix_quant(
    xn: &Tensor,
    lo: &Tensor,
    w_up: &candle_core::quantized::QTensor,
    hc: usize,
) -> Result<Tensor> {
    let mut shape = xn.dims().to_vec();
    let width = xn.dim(candle_core::D::Minus1)?;
    *shape.last_mut().expect("rank >= 1") = width / hc;
    let out = empty(&shape, xn.dtype(), xn.device())?;
    hc_up_mix_quant_into(xn, lo, w_up, hc, &out)?;
    Ok(out)
}

/// Same as [`hc_up_mix_quant`], writing directly into caller-provided `out_dst` (zero alloc/copy).
pub fn hc_up_mix_quant_into(
    xn: &Tensor,
    lo: &Tensor,
    w_up: &candle_core::quantized::QTensor,
    hc: usize,
    out_dst: &Tensor,
) -> Result<()> {
    let xn = xn.contiguous()?;
    let lo = lo.contiguous()?;
    let width = xn.dim(candle_core::D::Minus1)?;
    let hidden = width / hc;
    let (w_out, rank) = w_up.shape().dims2()?;
    if w_out != width {
        candle_core::bail!("hc_up_mix_quant: w_up out_dim {w_out} != xn width {width}");
    }
    let qcode = hc_up_quant_code(w_up.dtype(), rank).ok_or_else(|| {
        candle_core::Error::Msg(format!(
            "hc_up_mix_quant: unsupported dtype {:?} for rank {rank}",
            w_up.dtype()
        ))
    })?;
    let tokens = xn.elem_count() / width;
    if tokens == 0 || tokens > HC_FUSED_MAX_TOKENS {
        candle_core::bail!("hc_up_mix_quant: tokens {tokens} not in 1..={HC_FUSED_MAX_TOKENS}");
    }
    let dev = xn.device().as_cuda_device()?;
    let cu_stream = dev.cuda_stream();
    let wu_ptr = w_up.device_ptr()? as *const core::ffi::c_void;
    unsafe {
        ffi::qwen4_hc_up_mix_quant(
            dev_ptr(&xn)? as *const _,
            dev_ptr(&lo)? as *const _,
            wu_ptr,
            dev_ptr(out_dst)? as *mut _,
            tokens as i32,
            rank as i32,
            hc as i32,
            hidden as i32,
            dtype_code(xn.dtype())?,
            qcode,
            cu_stream.cu_stream() as i64,
        );
    }
    Ok(())
}

/// Fused `routed + shared * sigmoid(gate)` in a single CUDA launch.
/// Accepts `routed` in either `shared.dtype()` or `DType::F32` (skipping a separate `cast_f32_bf16`).
pub fn gated_add(routed: &Tensor, shared: &Tensor, gate: &Tensor) -> Result<Tensor> {
    let routed = routed.contiguous()?;
    let shared = shared.contiguous()?;
    let gate = gate.contiguous()?;
    let hidden = shared.dim(candle_core::D::Minus1)?;
    let rows = shared.elem_count() / hidden.max(1);
    let routed_is_f32 = if routed.dtype() == DType::F32 && shared.dtype() != DType::F32 {
        1
    } else if routed.dtype() == shared.dtype() {
        0
    } else {
        candle_core::bail!(
            "gated_add: unsupported routed dtype {:?} for shared dtype {:?}",
            routed.dtype(),
            shared.dtype()
        );
    };
    let out = empty(shared.dims(), shared.dtype(), shared.device())?;
    unsafe {
        ffi::qwen4_gated_add(
            dev_ptr(&routed)? as *const _,
            dev_ptr(&shared)? as *const _,
            dev_ptr(&gate)? as *const _,
            dev_ptr(&out)? as *mut _,
            rows as i32,
            hidden as i32,
            dtype_code(shared.dtype())?,
            routed_is_f32,
            stream(shared.device())?,
        );
    }
    Ok(out)
}

/// Fused MoE router GEMV (`[tokens, n_experts]`) + shared-expert scalar gate (`[tokens, 1]`)
/// in a single CUDA launch for dense weights matching `xs.dtype()`.
pub fn router_and_shexp_gate_gemv(
    xs: &Tensor,
    w_router: &Tensor,
    w_shexp: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let (n_tokens, _) = xs.dims2()?;
    let shexp_out = empty(&[n_tokens, 1], xs.dtype(), xs.device())?;
    let router_out = router_and_shexp_gate_gemv_into(xs, w_router, w_shexp, &shexp_out)?;
    Ok((router_out, shexp_out))
}

/// Same as [`router_and_shexp_gate_gemv`], writing `shexp_out` directly into `shexp_dst`.
pub fn router_and_shexp_gate_gemv_into(
    xs: &Tensor,
    w_router: &Tensor,
    w_shexp: &Tensor,
    shexp_dst: &Tensor,
) -> Result<Tensor> {
    let xs = xs.contiguous()?;
    let w_router = w_router.contiguous()?;
    let w_shexp = w_shexp.contiguous()?;
    let (n_tokens, hidden) = xs.dims2()?;
    let (n_experts, r_in) = w_router.dims2()?;
    if r_in != hidden || !hidden.is_multiple_of(8) {
        candle_core::bail!("router_and_shexp_gate_gemv: shape mismatch");
    }
    let router_out = empty(&[n_tokens, n_experts], xs.dtype(), xs.device())?;
    unsafe {
        ffi::qwen4_router_and_shexp_gate_gemv(
            dev_ptr(&xs)? as *const _,
            dev_ptr(&w_router)? as *const _,
            dev_ptr(&w_shexp)? as *const _,
            dev_ptr(&router_out)? as *mut _,
            dev_ptr(shexp_dst)? as *mut _,
            n_tokens as i32,
            n_experts as i32,
            hidden as i32,
            dtype_code(xs.dtype())?,
            stream(xs.device())?,
        );
    }
    Ok(router_out)
}

/// Fast 2-stage multi-block CUDA argmax over `[rows, vocab]` returning `U32 [rows]` (~5 us on 248K vocab).
pub fn argmax_rows(logits: &Tensor) -> Result<Tensor> {
    let logits = logits.contiguous()?;
    let (rows, vocab) = if logits.rank() == 1 {
        (1, logits.dim(0)?)
    } else {
        logits.dims2()?
    };
    let out = empty(&[rows], DType::U32, logits.device())?;
    let dev = logits.device().as_cuda_device()?;
    let cu_stream = dev.cuda_stream();
    let scratch_bytes = rows * 256 * 8;
    let mut map = ARGMAX_SCRATCH
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap();
    let buf = match map.entry(cu_stream.cu_stream() as usize) {
        std::collections::hash_map::Entry::Occupied(mut o) => {
            if o.get().len() < scratch_bytes {
                *o.get_mut() = unsafe { dev.alloc::<u8>(scratch_bytes)? };
            }
            o.into_mut()
        }
        std::collections::hash_map::Entry::Vacant(v) => {
            v.insert(unsafe { dev.alloc::<u8>(scratch_bytes.max(16 * 1024))? })
        }
    };
    let (scratch_ptr, _sg) = buf.device_ptr_mut(&cu_stream);
    unsafe {
        ffi::qwen4_argmax_rows(
            dev_ptr(&logits)? as *const _,
            scratch_ptr as *mut _,
            dev_ptr(&out)? as *mut u32,
            rows as i32,
            vocab as i32,
            dtype_code(logits.dtype())?,
            cu_stream.cu_stream() as i64,
        );
    }
    Ok(out)
}

/// Fast 2-stage multi-block CUDA top-K (`1 <= k <= 32`, `vocab <= 262_144`) over `[rows, vocab]`,
/// returning `(ids [rows, k] U32, vals [rows, k] F32)` in descending order (lowest-id tie-break).
pub fn topk_rows(logits: &Tensor, k: usize) -> Result<(Tensor, Tensor)> {
    let logits = logits.contiguous()?;
    let (rows, vocab) = if logits.rank() == 1 {
        (1, logits.dim(0)?)
    } else {
        logits.dims2()?
    };
    if k == 0 || k > 32 || vocab > 262_144 {
        candle_core::bail!("topk_rows supports 1 <= k <= 32 and vocab <= 262144, got k={k} vocab={vocab}");
    }
    let out_ids = empty(&[rows, k], DType::U32, logits.device())?;
    let out_vals = empty(&[rows, k], DType::F32, logits.device())?;
    let dev = logits.device().as_cuda_device()?;
    let cu_stream = dev.cuda_stream();
    let n_chunks = vocab.div_ceil(1024);
    let scratch_bytes = rows * n_chunks * k * 8;
    let mut map = ARGMAX_SCRATCH
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap();
    let key = cu_stream.cu_stream() as usize;
    let buf = match map.entry(key) {
        std::collections::hash_map::Entry::Occupied(mut e) => {
            if e.get().len() < scratch_bytes {
                *e.get_mut() = unsafe { dev.alloc::<u8>(scratch_bytes)? };
            }
            e.into_mut()
        }
        std::collections::hash_map::Entry::Vacant(v) => {
            v.insert(unsafe { dev.alloc::<u8>(scratch_bytes.max(32 * 1024))? })
        }
    };
    let (scratch_ptr, _sg) = buf.device_ptr_mut(&cu_stream);
    unsafe {
        ffi::qwen4_topk_rows(
            dev_ptr(&logits)? as *const _,
            scratch_ptr as *mut _,
            dev_ptr(&out_ids)? as *mut u32,
            dev_ptr(&out_vals)? as *mut f32,
            rows as i32,
            vocab as i32,
            k as i32,
            dtype_code(logits.dtype())?,
            cu_stream.cu_stream() as i64,
        );
    }
    Ok((out_ids, out_vals))
}

/// Fast 2-stage multi-block CUDA top-3 + exact softmax probabilities over `[rows, vocab]`,
/// returning `[rows, 6]` `U32` packed `[id0, p0_bits, id1, p1_bits, id2, p2_bits]`.
pub fn topk3_rows_with_prob(logits: &Tensor) -> Result<Tensor> {
    let logits = logits.contiguous()?;
    let (rows, vocab) = if logits.rank() == 1 {
        (1, logits.dim(0)?)
    } else {
        logits.dims2()?
    };
    let out = empty(&[rows, 6], DType::U32, logits.device())?;
    let dev = logits.device().as_cuda_device()?;
    let cu_stream = dev.cuda_stream();
    // sizeof(Q4Top3) = 3*4 + 3*4 + 4 = 28 bytes (rounded up to 32 bytes for alignment).
    let scratch_bytes = rows * 256 * 32;
    let mut map = ARGMAX_SCRATCH
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap();
    let buf = match map.entry(cu_stream.cu_stream() as usize) {
        std::collections::hash_map::Entry::Occupied(mut o) => {
            if o.get().len() < scratch_bytes {
                *o.get_mut() = unsafe { dev.alloc::<u8>(scratch_bytes)? };
            }
            o.into_mut()
        }
        std::collections::hash_map::Entry::Vacant(v) => {
            v.insert(unsafe { dev.alloc::<u8>(scratch_bytes.max(32 * 1024))? })
        }
    };
    let (scratch_ptr, _sg) = buf.device_ptr_mut(&cu_stream);
    unsafe {
        ffi::qwen4_topk3_rows_with_prob(
            dev_ptr(&logits)? as *const _,
            scratch_ptr as *mut _,
            dev_ptr(&out)? as *mut u32,
            rows as i32,
            vocab as i32,
            dtype_code(logits.dtype())?,
            cu_stream.cu_stream() as i64,
        );
    }
    Ok(out)
}

/// Fast 2-stage multi-block CUDA argmax + exact top-1 softmax probability over `[rows, vocab]`,
/// returning `(ids: [rows] U32, probs: [rows] F32)`.
pub fn argmax_rows_with_prob(logits: &Tensor) -> Result<(Tensor, Tensor)> {
    let logits = logits.contiguous()?;
    let (rows, vocab) = if logits.rank() == 1 {
        (1, logits.dim(0)?)
    } else {
        logits.dims2()?
    };
    let out_ids = empty(&[rows], DType::U32, logits.device())?;
    let out_probs = empty(&[rows], DType::F32, logits.device())?;
    let dev = logits.device().as_cuda_device()?;
    let cu_stream = dev.cuda_stream();
    let scratch_bytes = rows * 256 * 12;
    let mut map = ARGMAX_SCRATCH
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap();
    let buf = match map.entry(cu_stream.cu_stream() as usize) {
        std::collections::hash_map::Entry::Occupied(mut o) => {
            if o.get().len() < scratch_bytes {
                *o.get_mut() = unsafe { dev.alloc::<u8>(scratch_bytes)? };
            }
            o.into_mut()
        }
        std::collections::hash_map::Entry::Vacant(v) => {
            v.insert(unsafe { dev.alloc::<u8>(scratch_bytes.max(32 * 1024))? })
        }
    };
    let (scratch_ptr, _sg) = buf.device_ptr_mut(&cu_stream);
    unsafe {
        ffi::qwen4_argmax_rows_with_prob(
            dev_ptr(&logits)? as *const _,
            scratch_ptr as *mut _,
            dev_ptr(&out_ids)? as *mut u32,
            dev_ptr(&out_probs)? as *mut f32,
            rows as i32,
            vocab as i32,
            dtype_code(logits.dtype())?,
            cu_stream.cu_stream() as i64,
        );
    }
    Ok((out_ids, out_probs))
}

/// Capture-safe `out[r, c, d] = hidden[r, c, d] + embeds[r, d]`, returning `[batch, rows, hc * hidden]`.
pub fn broadcast_add_hc(hidden: &Tensor, embeds: &Tensor, hc: usize) -> Result<Tensor> {
    let hidden = hidden.contiguous()?;
    let embeds = embeds.contiguous()?;
    let (batch, rows, h_dim) = embeds.dims3()?;
    let total_rows = batch * rows;
    let out = empty(&[batch, rows, hc * h_dim], hidden.dtype(), hidden.device())?;
    unsafe {
        ffi::qwen4_broadcast_add_hc(
            dev_ptr(&hidden)? as *const _,
            dev_ptr(&embeds)? as *const _,
            dev_ptr(&out)? as *mut _,
            total_rows as i32,
            hc as i32,
            h_dim as i32,
            dtype_code(hidden.dtype())?,
            stream(hidden.device())?,
        );
    }
    Ok(out)
}

/// Fused `gated_add(routed, shared, gate)` + `hc_combine_into(res, ..., next_norm)` in one
/// kernel launch (zero intermediate `moe_out` allocation or global write/read).
#[allow(clippy::too_many_arguments)]
pub fn gated_add_hc_combine_into(
    res: &Tensor,
    routed: &Tensor,
    shared: &Tensor,
    gate: &Tensor,
    inject: &Tensor,
    next_norm: Option<&Tensor>,
    hc: usize,
    eps: f64,
    res_dst: &Tensor,
    xn_dst: Option<&Tensor>,
) -> Result<()> {
    let res = res.contiguous()?;
    let routed = routed.contiguous()?;
    let shared = shared.contiguous()?;
    let gate = gate.contiguous()?;
    let inject = inject.contiguous()?;
    let width = res.dim(candle_core::D::Minus1)?;
    let hidden = width / hc;
    let rows = res.elem_count() / hidden;
    let tokens = rows / hc.max(1);
    let dev = res.device().as_cuda_device()?;
    let cu_stream = dev.cuda_stream();
    let routed_is_f32 = i32::from(routed.dtype() == DType::F32 && res.dtype() != DType::F32);
    let write_q8 = xn_dst.is_some()
        && next_norm.is_some()
        && tokens > 0
        && tokens <= HC_FUSED_MAX_TOKENS
        && hidden.is_multiple_of(32);
    let mut scratch_map = if write_q8 {
        Some(HC_Q8_SCRATCH.get_or_init(|| Mutex::new(HashMap::new())).lock().unwrap())
    } else {
        None
    };
    let q8_bytes = (width / 32) * tokens * 48;
    let q8_ptr = if let (Some(ref mut map), Some(xn_t)) = (&mut scratch_map, xn_dst) {
        let entry = match map.entry(cu_stream.cu_stream() as usize) {
            std::collections::hash_map::Entry::Occupied(o) => o.into_mut(),
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert(HcQ8Entry::alloc(dev, q8_bytes.max(128 * 1024))?)
            }
        };
        let ptr = entry.ensure(dev, q8_bytes)?;
        entry.key = Some(HcQ8Key {
            _src: xn_t.clone(),
            ptr: dev_ptr(xn_t)?,
            tokens,
            width,
            dtype: xn_t.dtype(),
        });
        ptr as *mut core::ffi::c_void
    } else {
        std::ptr::null_mut()
    };
    unsafe {
        ffi::qwen4_gated_add_hc_combine(
            dev_ptr(&res)? as *const _,
            dev_ptr(&routed)? as *const _,
            dev_ptr(&shared)? as *const _,
            dev_ptr(&gate)? as *const _,
            dev_ptr(&inject)? as *const _,
            dev_ptr(res_dst)? as *mut _,
            opt_ptr(next_norm)? as *const f32,
            opt_ptr(xn_dst)? as *mut _,
            q8_ptr,
            rows as i32,
            hc as i32,
            hidden as i32,
            eps as f32,
            dtype_code(res.dtype())?,
            routed_is_f32,
            cu_stream.cu_stream() as i64,
        );
    }
    Ok(())
}

/// `res + block_out * 2 * sigmoid(inject / hc)` per stream, plus the next mixer's grouped norm.
/// Writes directly into caller-provided `res_dst` and optional `xn_dst` (zero allocation!) and
/// populates `HC_Q8_SCRATCH` for `xn_dst` when `tokens <= HC_FUSED_MAX_TOKENS`.
#[allow(clippy::too_many_arguments)]
pub fn hc_combine_into(
    res: &Tensor,
    block_out: &Tensor,
    inject: &Tensor,
    next_norm: Option<&Tensor>,
    hc: usize,
    eps: f64,
    res_dst: &Tensor,
    xn_dst: Option<&Tensor>,
) -> Result<()> {
    let res = res.contiguous()?;
    let block_out = block_out.contiguous()?;
    let inject = inject.contiguous()?;
    let width = res.dim(candle_core::D::Minus1)?;
    let hidden = width / hc;
    let rows = res.elem_count() / hidden;
    let tokens = rows / hc.max(1);
    let dev = res.device().as_cuda_device()?;
    let cu_stream = dev.cuda_stream();
    let write_q8 = xn_dst.is_some()
        && next_norm.is_some()
        && tokens > 0
        && tokens <= HC_FUSED_MAX_TOKENS
        && hidden.is_multiple_of(32);
    let mut scratch_map = if write_q8 {
        Some(HC_Q8_SCRATCH.get_or_init(|| Mutex::new(HashMap::new())).lock().unwrap())
    } else {
        None
    };
    let q8_bytes = (width / 32) * tokens * 48;
    let q8_ptr = if let (Some(ref mut map), Some(xn_t)) = (&mut scratch_map, xn_dst) {
        let entry = match map.entry(cu_stream.cu_stream() as usize) {
            std::collections::hash_map::Entry::Occupied(o) => o.into_mut(),
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert(HcQ8Entry::alloc(dev, q8_bytes.max(128 * 1024))?)
            }
        };
        let ptr = entry.ensure(dev, q8_bytes)?;
        entry.key = Some(HcQ8Key {
            _src: xn_t.clone(),
            ptr: dev_ptr(xn_t)?,
            tokens,
            width,
            dtype: xn_t.dtype(),
        });
        ptr as *mut core::ffi::c_void
    } else {
        std::ptr::null_mut()
    };
    unsafe {
        ffi::qwen4_hc_combine(
            dev_ptr(&res)? as *const _,
            dev_ptr(&block_out)? as *const _,
            dev_ptr(&inject)? as *const _,
            dev_ptr(res_dst)? as *mut _,
            opt_ptr(next_norm)? as *const f32,
            opt_ptr(xn_dst)? as *mut _,
            q8_ptr,
            rows as i32,
            hc as i32,
            hidden as i32,
            eps as f32,
            dtype_code(res.dtype())?,
            cu_stream.cu_stream() as i64,
        );
    }
    Ok(())
}

/// `res + block_out * 2 * sigmoid(inject / hc)` per stream, plus the next mixer's grouped norm.
/// When `next_norm` is set and `tokens <= HC_FUSED_MAX_TOKENS`, also populates the per-stream
/// `HC_Q8_SCRATCH` directly from warp registers so the following `hc_down_inject_act_quant` skips
/// launching a separate quantization kernel.
pub fn hc_combine(
    res: &Tensor,
    block_out: &Tensor,
    inject: &Tensor,
    next_norm: Option<&Tensor>,
    hc: usize,
    eps: f64,
) -> Result<(Tensor, Option<Tensor>)> {
    let out = empty(res.dims(), res.dtype(), res.device())?;
    let xn = next_norm
        .map(|_| empty(res.dims(), res.dtype(), res.device()))
        .transpose()?;
    hc_combine_into(res, block_out, inject, next_norm, hc, eps, &out, xn.as_ref())?;
    Ok((out, xn))
}

/// `[tokens, heads]` table rows from each token's n-gram context; also advances `hist_pool`.
pub fn ple_hash(
    tokens: &Tensor,
    layout: &TokenLayout,
    hist_pool: &Tensor,
    slots: &Tensor,
    params: &Q4PleHashParams,
) -> Result<Tensor> {
    let tokens = tokens.flatten_all()?.contiguous()?;
    let device = tokens.device();
    let hist_len = hist_pool.dim(1)?;
    let rows = empty(
        &[layout.n_tokens, params.num_heads as usize],
        DType::I64,
        device,
    )?;
    let ffi_layout = layout.ffi()?;
    unsafe {
        ffi::qwen4_ple_hash(
            dev_ptr(&tokens)? as *const u32,
            ffi_layout,
            dev_ptr(hist_pool)? as *const f32,
            dev_ptr(slots)? as *const u32,
            hist_len as i32,
            params as *const Q4PleHashParams,
            dev_ptr(&rows)? as *mut i64,
            stream(device)?,
        );
        ffi::qwen4_ple_hist_update(
            dev_ptr(&tokens)? as *const u32,
            ffi_layout,
            dev_ptr(hist_pool)? as *mut f32,
            dev_ptr(slots)? as *const u32,
            hist_len as i32,
            stream(device)?,
        );
    }
    Ok(rows)
}

/// Gather 16-bit rows from shard base addresses the device can dereference (ATS/HMM).
pub fn ple_gather(
    rows: &Tensor,
    shard_ptrs: &Tensor,
    shard_starts: &Tensor,
    head_dim: usize,
    dtype: DType,
) -> Result<Tensor> {
    let (tokens, heads) = rows.dims2()?;
    let out = empty(&[tokens, heads * head_dim], dtype, rows.device())?;
    unsafe {
        ffi::qwen4_ple_gather(
            dev_ptr(rows)? as *const i64,
            (tokens * heads) as i32,
            dev_ptr(shard_ptrs)? as *const u64,
            dev_ptr(shard_starts)? as *const i64,
            shard_ptrs.dim(0)? as i32,
            head_dim as i32,
            dev_ptr(&out)? as *mut _,
            stream(rows.device())?,
        );
    }
    Ok(out)
}

/// Row encodings of the device-resident n-gram table; values match `Q4_PLE_FMT_*`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PleTableFormat {
    Q8 = 0,
    Q4 = 1,
    Iq4Nl = 2,
}

/// Gather and dequantize rows from the device-resident table into `[tokens, heads * head_dim]` bf16.
pub fn ple_gather_quant(
    rows: &Tensor,
    data: &Tensor,
    scales: Option<&Tensor>,
    head_dim: usize,
    format: PleTableFormat,
) -> Result<Tensor> {
    let (tokens, heads) = rows.dims2()?;
    let out = empty(&[tokens, heads * head_dim], DType::BF16, rows.device())?;
    unsafe {
        ffi::qwen4_ple_gather_quant(
            dev_ptr(rows)? as *const i64,
            (tokens * heads) as i32,
            dev_ptr(data)? as *const u8,
            dev_ptr(scales.unwrap_or(data))? as *const _,
            head_dim as i32,
            format as i32,
            dev_ptr(&out)? as *mut _,
            stream(rows.device())?,
        );
    }
    Ok(out)
}

pub struct PleGateWeights<'a> {
    pub key: &'a Tensor,
    pub query: &'a Tensor,
    pub conv: &'a Tensor,
}

/// Returns `(gated, gated_normed)`, both `[tokens, hc * hidden]`.
pub fn ple_gate(
    key: &Tensor,
    hidden_states: &Tensor,
    value: &Tensor,
    weights: PleGateWeights<'_>,
    hc: usize,
    eps: f64,
) -> Result<(Tensor, Tensor)> {
    let key = key.contiguous()?;
    let hidden_states = hidden_states.contiguous()?;
    let value = value.contiguous()?;
    let hidden = value.dim(candle_core::D::Minus1)?;
    let tokens = value.elem_count() / hidden;
    let gated = empty(key.dims(), key.dtype(), key.device())?;
    let normed = empty(key.dims(), key.dtype(), key.device())?;
    unsafe {
        ffi::qwen4_ple_gate(
            dev_ptr(&key)? as *const _,
            dev_ptr(&hidden_states)? as *const _,
            dev_ptr(&value)? as *const _,
            dev_ptr(weights.key)? as *const f32,
            dev_ptr(weights.query)? as *const f32,
            dev_ptr(weights.conv)? as *const f32,
            dev_ptr(&gated)? as *mut _,
            dev_ptr(&normed)? as *mut _,
            tokens as i32,
            hc as i32,
            hidden as i32,
            eps as f32,
            dtype_code(key.dtype())?,
            stream(key.device())?,
        );
    }
    Ok((gated, normed))
}

pub struct PleConvArgs<'a> {
    pub normed: &'a Tensor,
    pub gated: &'a Tensor,
    pub residual: &'a Tensor,
    pub weight: &'a Tensor,
    pub state_pool: &'a Tensor,
    pub slots: &'a Tensor,
    pub layout: &'a TokenLayout,
    pub dilation: usize,
}

/// `residual + gated + silu(conv(normed))`, advancing the pooled conv state in place.
pub fn ple_conv(args: PleConvArgs<'_>) -> Result<Tensor> {
    let normed = args.normed.contiguous()?;
    let gated = args.gated.contiguous()?;
    let residual = args.residual.contiguous()?;
    let (channels, kernel_size) = args.weight.dims2()?;
    let state_len = args.state_pool.dim(2)?;
    let out = empty(residual.dims(), residual.dtype(), residual.device())?;
    unsafe {
        ffi::qwen4_ple_conv(
            dev_ptr(&normed)? as *const _,
            dev_ptr(&gated)? as *const _,
            dev_ptr(&residual)? as *const _,
            dev_ptr(args.weight)? as *const _,
            dev_ptr(args.state_pool)? as *mut _,
            dev_ptr(args.slots)? as *const u32,
            dev_ptr(&out)? as *mut _,
            args.layout.ffi()?,
            channels as i32,
            kernel_size as i32,
            args.dilation as i32,
            state_len as i32,
            dtype_code(residual.dtype())?,
            stream(residual.device())?,
        );
    }
    Ok(out)
}

/// Store `[raw key | cos | sin]` of every token at its slot of the aux cache.
pub fn qsa_aux_write(
    raw_key: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    slot_mapping: &Tensor,
    aux: &Tensor,
) -> Result<()> {
    let raw_key = raw_key.contiguous()?;
    let cos = cos.contiguous()?;
    let sin = sin.contiguous()?;
    if slot_mapping.dtype() != DType::I64 {
        candle_core::bail!(
            "QSA expects i64 slot mappings, got {:?}",
            slot_mapping.dtype()
        );
    }
    let slot_mapping = slot_mapping.flatten_all()?;
    let n_tokens = slot_mapping.dim(0)?;
    let key_dim = raw_key.elem_count() / n_tokens;
    let half_rot = cos.elem_count() / n_tokens;
    unsafe {
        ffi::qwen4_qsa_aux_write(
            dev_ptr(&raw_key)? as *const _,
            dev_ptr(&cos)? as *const _,
            dev_ptr(&sin)? as *const _,
            dev_ptr(&slot_mapping)? as *const i64,
            dev_ptr(aux)? as *mut _,
            n_tokens as i32,
            key_dim as i32,
            half_rot as i32,
            aux.dim(candle_core::D::Minus1)? as i32,
            half_dtype_code(aux.dtype())?,
            stream(aux.device())?,
        );
    }
    Ok(())
}

pub struct QsaShape {
    pub ratio: usize,
    pub topk: usize,
    pub half_rot: usize,
    pub n_index_heads: usize,
}

pub struct QsaFinalizeArgs<'a> {
    pub aux: &'a Tensor,
    pub block_keys: &'a Tensor,
    pub layout: &'a TokenLayout,
    pub paged: &'a PagedView<'a>,
    pub norm_weight: &'a Tensor,
    pub shape: &'a QsaShape,
    pub eps: f64,
}

/// Pool, normalize and rotate the key of every compressed block this step completes.
pub fn qsa_finalize(args: QsaFinalizeArgs<'_>) -> Result<()> {
    let QsaFinalizeArgs {
        aux,
        block_keys,
        layout,
        paged,
        norm_weight,
        shape,
        eps,
    } = args;
    unsafe {
        ffi::qwen4_qsa_finalize(
            dev_ptr(aux)? as *const _,
            dev_ptr(block_keys)? as *mut _,
            layout.ffi()?,
            paged.ffi()?,
            dev_ptr(norm_weight)? as *const f32,
            shape.ratio as i32,
            shape.half_rot as i32,
            aux.dim(candle_core::D::Minus1)? as i32,
            eps as f32,
            half_dtype_code(aux.dtype())?,
            stream(aux.device())?,
        );
    }
    Ok(())
}

/// Per-query top-k blocks as `(selected [tokens, topk], n_selected [tokens])`, both i32.
pub fn qsa_select(
    q: &Tensor,
    block_keys: &Tensor,
    layout: &TokenLayout,
    paged: &PagedView<'_>,
    shape: &QsaShape,
    max_blocks: usize,
) -> Result<(Tensor, Tensor)> {
    if shape.n_index_heads > QSA_MAX_INDEX_HEADS || q.dim(candle_core::D::Minus1)? != QSA_HEAD_DIM {
        candle_core::bail!(
            "QSA selection supports at most {QSA_MAX_INDEX_HEADS} indexer heads of dim {QSA_HEAD_DIM}"
        );
    }
    let q = q.contiguous()?;
    let device = q.device();
    let n_tokens = layout.n_tokens;
    let score_stride = max_blocks.max(shape.topk + 1);
    let scores = empty(&[n_tokens, score_stride], DType::F32, device)?;
    let selected = empty(&[n_tokens, shape.topk], DType::I32, device)?;
    let n_selected = empty(&[n_tokens], DType::I32, device)?;
    unsafe {
        ffi::qwen4_qsa_select(
            dev_ptr(&q)? as *const _,
            dev_ptr(block_keys)? as *const _,
            layout.ffi()?,
            paged.ffi()?,
            dev_ptr(&scores)? as *mut f32,
            score_stride as i32,
            shape.n_index_heads as i32,
            shape.ratio as i32,
            shape.topk as i32,
            block_keys.dim(candle_core::D::Minus1)? as i32,
            dev_ptr(&selected)? as *mut i32,
            dev_ptr(&n_selected)? as *mut i32,
            half_dtype_code(block_keys.dtype())?,
            stream(device)?,
        );
    }
    Ok((selected, n_selected))
}

/// cuTile scoring plus the CUDA top-k, for prefill layouts on devices with the tile JIT.
pub fn qsa_select_cutile(
    _q: &Tensor,
    _block_keys: &Tensor,
    _layout: &TokenLayout,
    _paged: &PagedView<'_>,
    _shape: &QsaShape,
) -> Result<Option<(Tensor, Tensor)>> {
    Ok(None)
}

/// cuTile sparse attention for prefill layouts on devices with the tile JIT.
pub fn qsa_attention_cutile(_args: &QsaAttentionArgs<'_>) -> Result<Option<Tensor>> {
    Ok(None)
}

pub struct QsaAttentionArgs<'a> {
    pub q: &'a Tensor,
    pub key_cache: &'a Tensor,
    pub value_cache: &'a Tensor,
    pub layout: &'a TokenLayout,
    pub paged: &'a PagedView<'a>,
    pub selected: &'a Tensor,
    pub n_selected: &'a Tensor,
    pub shape: &'a QsaShape,
    pub n_kv_heads: usize,
    pub scale: f32,
}

/// Attention of `q: [tokens, q_heads, 256]` over each query's selected blocks plus its tail.
/// Run the tensor-core score primitive's self-check (M33 §20.7). `NAIWA_QSA_MMA_CHECK=1` calls this
/// once at startup; it prints the difference it found and errors if the two paths disagree.
pub fn qsa_mma_check(head_dim: usize) -> Result<()> {
    let rc = unsafe { ffi::qwen4_qsa_mma_check(head_dim as i32) };
    match rc {
        0 => Ok(()),
        1 => candle_core::bail!("QSA_MMA_CHECK: the MMA score tile disagrees with the reference"),
        _ => candle_core::bail!("QSA_MMA_CHECK: the check could not run (rc={rc})"),
    }
}

pub fn qsa_attention(args: QsaAttentionArgs<'_>) -> Result<Tensor> {
    let q = args.q.contiguous()?;
    let (n_tokens, n_q_heads, head_dim) = q.dims3()?;
    if head_dim != ATTN_HEAD_DIM {
        candle_core::bail!("QSA attention requires head dim {ATTN_HEAD_DIM}, got {head_dim}");
    }
    let device = q.device();
    let flashinfer_layout = args.key_cache.rank() == 4;
    let max_items = args.shape.topk * args.shape.ratio + args.shape.ratio - 1;
    let ctas = n_tokens * args.n_kv_heads;
    let splits = ATTN_TARGET_CTAS
        .div_ceil(ctas.max(1))
        .min(max_items.div_ceil(ATTN_MIN_ITEMS_PER_SPLIT))
        .clamp(1, ATTN_MAX_SPLITS);
    // Align `items_per_split` to `args.shape.ratio` (4) so every split starts on a block boundary
    // and hits the cooperative coalesced `fast_qsa4` shared-memory path in `q4_qsa_attention_kernel`.
    let ratio_align = args.shape.ratio.max(1);
    let items_per_split = max_items.div_ceil(splits).div_ceil(ratio_align) * ratio_align;
    let out = empty(q.dims(), q.dtype(), device)?;
    let (part_acc, part_ml) = if splits > 1 {
        let rows = n_tokens * n_q_heads * splits;
        (
            Some(empty(&[rows, ATTN_HEAD_DIM], DType::F32, device)?),
            Some(empty(&[rows, 2], DType::F32, device)?),
        )
    } else {
        (None, None)
    };
    unsafe {
        ffi::qwen4_qsa_attention(
            dev_ptr(&q)? as *const _,
            dev_ptr(args.key_cache)? as *const _,
            dev_ptr(args.value_cache)? as *const _,
            args.layout.ffi()?,
            args.paged.ffi()?,
            dev_ptr(args.selected)? as *const i32,
            dev_ptr(args.n_selected)? as *const i32,
            args.shape.topk as i32,
            args.shape.ratio as i32,
            n_q_heads as i32,
            args.n_kv_heads as i32,
            splits as i32,
            items_per_split as i32,
            args.scale,
            i32::from(flashinfer_layout),
            dev_ptr(&out)? as *mut _,
            opt_ptr(part_acc.as_ref())? as *mut f32,
            opt_ptr(part_ml.as_ref())? as *mut f32,
            half_dtype_code(q.dtype())?,
            stream(device)?,
        );
    }
    Ok(out)
}

/// Dense causal Tensor-Core attention (`0..=pos`) directly over the paged KV cache for
/// `q: [tokens, q_heads, 256]`, avoiding O(N^2) score materialization during prefill.
pub fn qsa_dense_attention(
    q: &Tensor,
    key_cache: &Tensor,
    value_cache: &Tensor,
    layout: &TokenLayout,
    paged: &PagedView<'_>,
    n_kv_heads: usize,
    scale: f32,
) -> Result<Tensor> {
    let q = q.contiguous()?;
    let (_n_tokens, n_q_heads, head_dim) = q.dims3()?;
    if head_dim != ATTN_HEAD_DIM {
        candle_core::bail!("QSA dense attention requires head dim {ATTN_HEAD_DIM}, got {head_dim}");
    }
    let device = q.device();
    let flashinfer_layout = key_cache.rank() == 4;
    let out = empty(q.dims(), q.dtype(), device)?;
    unsafe {
        ffi::qwen4_qsa_attention(
            dev_ptr(&q)? as *const _,
            dev_ptr(key_cache)? as *const _,
            dev_ptr(value_cache)? as *const _,
            layout.ffi()?,
            paged.ffi()?,
            std::ptr::null(),
            std::ptr::null(),
            0,
            1,
            n_q_heads as i32,
            n_kv_heads as i32,
            1,
            i32::MAX,
            scale,
            i32::from(flashinfer_layout),
            dev_ptr(&out)? as *mut _,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            half_dtype_code(q.dtype())?,
            stream(device)?,
        );
    }
    Ok(out)
}

/// Fused MoE router F32 softmax + top-k with deterministic ascending-index tie-breaking.
///
/// `logits`: `[n_tokens, n_experts]` (`F16`, `BF16`, or `F32` on CUDA, `n_experts <= 1024`).
/// Returns `(topk_weights: F32 [n_tokens, top_k], topk_ids: U32 [n_tokens, top_k])`.
pub fn router_softmax_topk(
    logits: &Tensor,
    top_k: usize,
    renormalize: bool,
) -> Result<(Tensor, Tensor)> {
    let (n_tokens, _) = logits.dims2()?;
    let device = logits.device();
    let out_vals = empty(&[n_tokens, top_k], DType::F32, device)?;
    let out_ids = empty(&[n_tokens, top_k], DType::U32, device)?;
    router_softmax_topk_into(logits, top_k, renormalize, &out_vals, &out_ids)?;
    Ok((out_vals, out_ids))
}

/// Same as [`router_softmax_topk`], writing directly into `out_vals` (`F32`) and `out_ids` (`U32`).
pub fn router_softmax_topk_into(
    logits: &Tensor,
    top_k: usize,
    renormalize: bool,
    out_vals: &Tensor,
    out_ids: &Tensor,
) -> Result<()> {
    let logits = logits.contiguous()?;
    let (n_tokens, n_experts) = logits.dims2()?;
    if n_experts > 1024 {
        candle_core::bail!("router_softmax_topk supports at most 1024 experts, got {n_experts}");
    }
    if top_k == 0 || top_k > n_experts {
        candle_core::bail!("router_softmax_topk invalid top_k={top_k} for n_experts={n_experts}");
    }
    let dtype_code = match logits.dtype() {
        DType::F16 => 0,
        DType::BF16 => 1,
        DType::F32 => 2,
        other => candle_core::bail!("router_softmax_topk unsupported dtype {other:?}"),
    };
    let device = logits.device();
    unsafe {
        ffi::qwen4_router_softmax_topk(
            dev_ptr(&logits)? as *const _,
            dev_ptr(out_vals)? as *mut f32,
            dev_ptr(out_ids)? as *mut u32,
            n_tokens as i32,
            n_experts as i32,
            top_k as i32,
            i32::from(renormalize),
            dtype_code,
            stream(device)?,
        );
    }
    Ok(())
}

/// Fused per-head RMSNorm + partial NeoX RoPE on CUDA.
///
/// `x`: contiguous `[n_tokens, n_heads, head_stride]` (`head_stride >= head_dim`; pass
/// `head_stride = 2 * head_dim` to read Q directly out of interleaved `q_gate`).
/// `weight`: `[head_dim]` (same dtype as `x`), `cos`/`sin`: `[n_tokens, half_rot]` (same dtype).
/// Returns contiguous `[n_tokens, n_heads, head_dim]`.
#[allow(clippy::too_many_arguments)]
pub fn qk_norm_rope(
    x: &Tensor,
    weight: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    n_tokens: usize,
    n_heads: usize,
    head_dim: usize,
    head_stride: usize,
    half_rot: usize,
    eps: f64,
) -> Result<Tensor> {
    if head_dim > 512 {
        candle_core::bail!("qk_norm_rope supports head_dim <= 512, got {head_dim}");
    }
    let x = x.contiguous()?;
    let weight = weight.contiguous()?;
    let cos = cos.contiguous()?;
    let sin = sin.contiguous()?;
    let dtype = x.dtype();
    let device = x.device();
    let out = empty(&[n_tokens, n_heads, head_dim], dtype, device)?;
    unsafe {
        ffi::qwen4_qk_norm_rope(
            dev_ptr(&x)? as *const _,
            dev_ptr(&weight)? as *const _,
            dev_ptr(&cos)? as *const _,
            dev_ptr(&sin)? as *const _,
            dev_ptr(&out)? as *mut _,
            n_tokens as i32,
            n_heads as i32,
            head_dim as i32,
            head_stride as i32,
            half_rot as i32,
            eps as f32,
            half_dtype_code(dtype)?,
            stream(device)?,
        );
    }
    Ok(out)
}

/// Fused QSA output gating: `out[t, h, d] = y[t, h, d] * sigmoid(q_gate[t, h, head_dim + d])`.
///
/// `y`: contiguous `[n_tokens, n_heads, head_dim]`, `q_gate`: contiguous `[n_tokens, n_heads, 2 * head_dim]`.
/// Returns contiguous `[b_sz, seq_len, n_heads * head_dim]`.
pub fn qsa_gate_mul(
    y: &Tensor,
    q_gate: &Tensor,
    b_sz: usize,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
) -> Result<Tensor> {
    let y = y.contiguous()?;
    let q_gate = q_gate.contiguous()?;
    let dtype = y.dtype();
    let device = y.device();
    let total_elems = b_sz * seq_len * n_heads * head_dim;
    let out = empty(&[b_sz, seq_len, n_heads * head_dim], dtype, device)?;
    unsafe {
        ffi::qwen4_qsa_gate_mul(
            dev_ptr(&y)? as *const _,
            dev_ptr(&q_gate)? as *const _,
            dev_ptr(&out)? as *mut _,
            total_elems as i32,
            head_dim as i32,
            half_dtype_code(dtype)?,
            stream(device)?,
        );
    }
    Ok(out)
}

/// Persistent per-sequence ring length for O(1) QSA `aux.raw` (power of 2, supports >= 28-token MTP rollback).
pub const QSA_AUX_RING_LEN: usize = 32;

/// Maximum query tokens per partition tile (bounded by shared memory `smem_n_hits[64]`).
pub const QSA_PART_MAX_TILE: usize = 64;

pub struct QsaFinalizeRingArgs<'a> {
    pub raw_key: &'a Tensor,
    pub cos: &'a Tensor,
    pub sin: &'a Tensor,
    /// Optional `[n_seqs]` I32 cache slot IDs per batch sequence; `None` maps `seq -> seq`.
    pub cache_slots: Option<&'a Tensor>,
    /// Persistent per-sequence ring `[max_seqs * ring_len, aux_dim]`.
    pub aux_ring: &'a Tensor,
    pub block_keys: &'a Tensor,
    pub layout: &'a TokenLayout,
    pub paged: &'a PagedView<'a>,
    pub norm_weight: &'a Tensor,
    pub shape: &'a QsaShape,
    pub ring_len: usize,
    pub eps: f64,
}

/// Finalize any completed 4-token QSA block using current-step `(raw_key, cos, sin)` + O(1)
/// `aux_ring` for prior tokens, then persist the trailing `min(seq_len, ring_len)` tokens into
/// `aux_ring`.
pub fn qsa_finalize_and_write_ring(args: QsaFinalizeRingArgs<'_>) -> Result<()> {
    if !args.ring_len.is_power_of_two() || args.ring_len < args.shape.ratio {
        candle_core::bail!(
            "qsa_finalize_and_write_ring: ring_len ({}) must be a power of two >= ratio ({})",
            args.ring_len,
            args.shape.ratio
        );
    }
    let raw_key = args.raw_key.contiguous()?;
    let cos = args.cos.contiguous()?;
    let sin = args.sin.contiguous()?;
    let n_tokens = args.layout.n_tokens;
    if n_tokens == 0 {
        return Ok(());
    }
    let key_dim = raw_key.elem_count() / n_tokens;
    let aux_dim = args.aux_ring.dim(candle_core::D::Minus1)?;
    let device = args.aux_ring.device();
    unsafe {
        ffi::qwen4_qsa_finalize_and_write_ring(
            dev_ptr(&raw_key)? as *const _,
            dev_ptr(&cos)? as *const _,
            dev_ptr(&sin)? as *const _,
            opt_ptr(args.cache_slots)? as *const i32,
            dev_ptr(args.aux_ring)? as *mut _,
            dev_ptr(args.block_keys)? as *mut _,
            args.layout.ffi()?,
            args.paged.ffi()?,
            dev_ptr(args.norm_weight)? as *const f32,
            args.shape.ratio as i32,
            key_dim as i32,
            args.shape.half_rot as i32,
            aux_dim as i32,
            args.ring_len as i32,
            args.eps as f32,
            half_dtype_code(args.aux_ring.dtype())?,
            stream(device)?,
        );
    }
    Ok(())
}

/// Write `k_tok, v_tok` (`[n_tokens, n_kv_heads, 256]`) into an interleaved 4-token GPU KV pool
/// `[gpu_slots, 2, n_kv_heads, 4, 256]` using `write_slots_4` (`[n_tokens]` I32 packed as
/// `(gpu_slot << 2) | (pos & 3)`, negative values skipped).
pub fn kv_write_paged4(
    k_tok: &Tensor,
    v_tok: &Tensor,
    write_slots_4: &Tensor,
    kv_pool: &Tensor,
) -> Result<()> {
    let k_tok = k_tok.contiguous()?;
    let v_tok = v_tok.contiguous()?;
    let write_slots_4 = write_slots_4.contiguous()?;
    let (n_tokens, n_kv_heads, head_dim) = k_tok.dims3()?;
    if head_dim != ATTN_HEAD_DIM {
        candle_core::bail!("kv_write_paged4 requires head_dim={ATTN_HEAD_DIM}, got {head_dim}");
    }
    if n_tokens == 0 {
        return Ok(());
    }
    let device = kv_pool.device();
    unsafe {
        ffi::qwen4_kv_write_paged4(
            dev_ptr(&k_tok)? as *const _,
            dev_ptr(&v_tok)? as *const _,
            dev_ptr(&write_slots_4)? as *const i32,
            dev_ptr(kv_pool)? as *mut _,
            n_tokens as i32,
            n_kv_heads as i32,
            half_dtype_code(kv_pool.dtype())?,
            stream(device)?,
        );
    }
    Ok(())
}

/// Write `k_tok, v_tok` (`[n_tokens, n_kv_heads, 256]`) into an interleaved 4-token GPU KV pool
/// `[gpu_slots, 2, n_kv_heads, 4, 256]` using a raw device/mapped pointer `write_slots_4_dev`.
///
/// # Safety
/// `write_slots_4_dev` must point to at least `n_tokens` valid `i32`s accessible by `kv_pool.device()`
/// and remain unmodified until the compute stream completes this launch.
pub unsafe fn kv_write_paged4_raw(
    k_tok: &Tensor,
    v_tok: &Tensor,
    write_slots_4_dev: *const i32,
    kv_pool: &Tensor,
) -> Result<()> {
    let k_tok = k_tok.contiguous()?;
    let v_tok = v_tok.contiguous()?;
    let (n_tokens, n_kv_heads, head_dim) = k_tok.dims3()?;
    if head_dim != ATTN_HEAD_DIM {
        candle_core::bail!("kv_write_paged4 requires head_dim={ATTN_HEAD_DIM}, got {head_dim}");
    }
    if n_tokens == 0 {
        return Ok(());
    }
    let device = kv_pool.device();
    ffi::qwen4_kv_write_paged4(
        dev_ptr(&k_tok)? as *const _,
        dev_ptr(&v_tok)? as *const _,
        write_slots_4_dev,
        dev_ptr(kv_pool)? as *mut _,
        n_tokens as i32,
        n_kv_heads as i32,
        half_dtype_code(kv_pool.dtype())?,
        stream(device)?,
    );
    Ok(())
}

/// Apply scattered `(page_ids[i] -> new_slots[i])` updates into `gpu_slot_of` on CUDA.
pub fn kv_patch_table(
    gpu_slot_of: &Tensor,
    page_ids: &Tensor,
    new_slots: &Tensor,
) -> Result<()> {
    let n_patches = page_ids.elem_count();
    if n_patches == 0 {
        return Ok(());
    }
    let page_ids = page_ids.contiguous()?;
    let new_slots = new_slots.contiguous()?;
    unsafe {
        kv_patch_table_raw(
            gpu_slot_of,
            dev_ptr(&page_ids)? as *const i32,
            dev_ptr(&new_slots)? as *const i32,
            n_patches,
        )
    }
}

/// Apply scattered `(page_ids[i] -> new_slots[i])` updates using raw device/mapped pointers (zero sync).
///
/// # Safety
/// `page_ids_dev` and `new_slots_dev` must each point to at least `n_patches` valid `i32`s accessible
/// by `gpu_slot_of.device()` and remain unmodified until the compute stream completes this launch.
pub unsafe fn kv_patch_table_raw(
    gpu_slot_of: &Tensor,
    page_ids_dev: *const i32,
    new_slots_dev: *const i32,
    n_patches: usize,
) -> Result<()> {
    if n_patches == 0 {
        return Ok(());
    }
    let device = gpu_slot_of.device();
    ffi::qwen4_kv_patch_table(
        dev_ptr(gpu_slot_of)? as *mut i32,
        page_ids_dev,
        new_slots_dev,
        n_patches as i32,
        stream(device)?,
    );
    Ok(())
}

pub struct QsaPartitionArgs<'a> {
    /// `[n_tokens, topk]` I32 selected logical QSA blocks (ignored when `dense_mode == true`).
    pub selected: Option<&'a Tensor>,
    /// `[n_tokens]` I32 selected counts (ignored when `dense_mode == true`).
    pub n_selected: Option<&'a Tensor>,
    /// `[max_qsa_pages]` I32 mapping logical `page_id -> gpu_slot` (`-1` if host-only).
    pub gpu_slot_of: &'a Tensor,
    pub layout: &'a TokenLayout,
    pub paged: &'a PagedView<'a>,
    pub shape: &'a QsaShape,
    /// When true, selects all complete blocks `0..nb` per token without reading `selected`.
    pub dense_mode: bool,
    /// Row stride of output `hit_slots` / `miss_stage_idx` (`>= topk` and `>= max_dense_blocks`).
    pub hit_stride: usize,
    pub max_stage_pages: usize,
    pub tok_offset: usize,
    pub tile_tokens: usize,
    /// Device pointer to mapped host doorbell header `[4]` u32 (`[seq, n_unique, overflow, total_hits]`).
    pub doorbell_hdr_dev: *mut u32,
    /// Device pointer to mapped host doorbell payload `[max_stage_pages]` i32.
    pub doorbell_pages_dev: *mut i32,
    pub target_seq: u32,
}

pub struct QsaPartitionOutput {
    pub hit_slots: Tensor,
    pub n_hits: Tensor,
    pub miss_stage_idx: Tensor,
    pub n_misses: Tensor,
}

/// Partition each tile query's selected 4-token blocks into GPU-resident hit slots and deduplicated
/// host-only staging indices, publishing unique missed `page_id`s to the mapped doorbell.
pub fn qsa_partition_hits_misses(args: QsaPartitionArgs<'_>) -> Result<QsaPartitionOutput> {
    if args.tile_tokens == 0 || args.tile_tokens > QSA_PART_MAX_TILE {
        candle_core::bail!(
            "qsa_partition_hits_misses requires 1 <= tile_tokens <= {QSA_PART_MAX_TILE}, got {}",
            args.tile_tokens
        );
    }
    let device = args.gpu_slot_of.device();
    let hit_slots = empty(&[args.tile_tokens, args.hit_stride], DType::I32, device)?;
    let n_hits = empty(&[args.tile_tokens], DType::I32, device)?;
    let miss_stage_idx = empty(&[args.tile_tokens, args.hit_stride], DType::I32, device)?;
    let n_misses = empty(&[args.tile_tokens], DType::I32, device)?;
    unsafe {
        ffi::qwen4_qsa_partition_hits_misses(
            opt_ptr(args.selected)? as *const i32,
            opt_ptr(args.n_selected)? as *const i32,
            dev_ptr(args.gpu_slot_of)? as *const i32,
            args.layout.ffi()?,
            args.paged.ffi()?,
            args.shape.topk as i32,
            args.shape.ratio as i32,
            i32::from(args.dense_mode),
            args.hit_stride as i32,
            args.max_stage_pages as i32,
            args.tok_offset as i32,
            args.tile_tokens as i32,
            dev_ptr(&hit_slots)? as *mut i32,
            dev_ptr(&n_hits)? as *mut i32,
            dev_ptr(&miss_stage_idx)? as *mut i32,
            dev_ptr(&n_misses)? as *mut i32,
            args.doorbell_hdr_dev,
            args.doorbell_pages_dev,
            args.target_seq,
            stream(device)?,
        );
    }
    Ok(QsaPartitionOutput {
        hit_slots,
        n_hits,
        miss_stage_idx,
        n_misses,
    })
}

pub struct QsaPartialAttnArgs<'a> {
    pub q: &'a Tensor,
    /// Interleaved 4-token KV pool `[num_slots, 2, n_kv_heads, 4, 256]`.
    pub kv_pool: &'a Tensor,
    pub layout: &'a TokenLayout,
    pub paged: &'a PagedView<'a>,
    /// `[tile_tokens, slot_stride]` I32 physical slot indices inside `kv_pool`.
    pub slot_list: &'a Tensor,
    /// `[tile_tokens]` I32 valid counts per tile token.
    pub n_list: &'a Tensor,
    /// `[max_qsa_pages]` I32 mapping logical `page_id -> gpu_slot` (read only when `include_tail`).
    pub gpu_slot_of: Option<&'a Tensor>,
    pub slot_stride: usize,
    pub ratio: usize,
    pub n_kv_heads: usize,
    pub tok_offset: usize,
    pub tile_tokens: usize,
    pub include_tail: bool,
    /// Upper bound on items per token for choosing split-K parallelism.
    pub max_items_hint: usize,
    pub scale: f32,
}

pub struct QsaPartialOutput {
    pub part_acc: Tensor,
    pub part_ml: Tensor,
    pub splits: usize,
}

/// Split-K partial QSA attention over an interleaved 4-token KV pool (either GPU resident pool for
/// hits+tail, or GPU staging pool for streamed misses).
pub fn qsa_attention_partial(args: QsaPartialAttnArgs<'_>) -> Result<QsaPartialOutput> {
    let q = args.q.contiguous()?;
    let (_, n_q_heads, head_dim) = q.dims3()?;
    if head_dim != ATTN_HEAD_DIM {
        candle_core::bail!(
            "qsa_attention_partial requires head_dim={ATTN_HEAD_DIM}, got {head_dim}"
        );
    }
    if args.ratio != 4 {
        candle_core::bail!(
            "qsa_attention_partial requires ratio=4 for paged4 pool, got {}",
            args.ratio
        );
    }
    let device = q.device();
    let max_items = args.max_items_hint.max(1);
    let ctas = args.tile_tokens * args.n_kv_heads;
    let splits = ATTN_TARGET_CTAS
        .div_ceil(ctas.max(1))
        .min(max_items.div_ceil(ATTN_MIN_ITEMS_PER_SPLIT))
        .clamp(1, ATTN_MAX_SPLITS);
    let items_per_split = max_items.div_ceil(splits);
    let rows = args.tile_tokens * n_q_heads * splits;
    let part_acc = empty(&[rows, ATTN_HEAD_DIM], DType::F32, device)?;
    let part_ml = empty(&[rows, 2], DType::F32, device)?;
    unsafe {
        ffi::qwen4_qsa_attention_partial(
            dev_ptr(&q)? as *const _,
            dev_ptr(args.kv_pool)? as *const _,
            args.layout.ffi()?,
            args.paged.ffi()?,
            dev_ptr(args.slot_list)? as *const i32,
            dev_ptr(args.n_list)? as *const i32,
            opt_ptr(args.gpu_slot_of)? as *const i32,
            args.slot_stride as i32,
            args.ratio as i32,
            n_q_heads as i32,
            args.n_kv_heads as i32,
            splits as i32,
            items_per_split as i32,
            args.tok_offset as i32,
            args.tile_tokens as i32,
            i32::from(args.include_tail),
            args.scale,
            dev_ptr(&part_acc)? as *mut f32,
            dev_ptr(&part_ml)? as *mut f32,
            half_dtype_code(q.dtype())?,
            stream(device)?,
        );
    }
    Ok(QsaPartialOutput {
        part_acc,
        part_ml,
        splits,
    })
}

/// Arguments for [`qsa_attention_resident`].
pub struct QsaResidentAttnArgs<'a> {
    pub q: &'a Tensor,
    pub kv_pool: &'a Tensor,
    pub layout: &'a TokenLayout,
    pub paged: &'a PagedView<'a>,
    pub selected: Option<&'a Tensor>,
    pub n_selected: Option<&'a Tensor>,
    pub gpu_slot_of: &'a Tensor,
    pub topk: usize,
    pub ratio: usize,
    pub n_kv_heads: usize,
    pub max_items_hint: usize,
    pub scale: f32,
}

/// All-resident coalesced QSA attention over the interleaved 4-token GPU KV pool (`kv_pool` +
/// `gpu_slot_of`). Directly produces `[n_tokens, n_q_heads, head_dim]` without partitioning,
/// doorbell sync, or LSE merge.
pub fn qsa_attention_resident(args: QsaResidentAttnArgs<'_>) -> Result<Tensor> {
    let q = args.q.contiguous()?;
    let (n_tokens, n_q_heads, head_dim) = q.dims3()?;
    if head_dim != ATTN_HEAD_DIM {
        candle_core::bail!(
            "qsa_attention_resident requires head_dim={ATTN_HEAD_DIM}, got {head_dim}"
        );
    }
    if args.ratio != 4 {
        candle_core::bail!(
            "qsa_attention_resident requires ratio=4 for paged4 pool, got {}",
            args.ratio
        );
    }
    let device = q.device();
    let out = empty(&[n_tokens, n_q_heads, ATTN_HEAD_DIM], q.dtype(), device)?;
    if n_tokens == 0 {
        return Ok(out);
    }
    let max_items = args.max_items_hint.max(1);
    let ctas = n_tokens * args.n_kv_heads;
    let splits = ATTN_TARGET_CTAS
        .div_ceil(ctas.max(1))
        .min(max_items.div_ceil(ATTN_MIN_ITEMS_PER_SPLIT))
        .clamp(1, ATTN_MAX_SPLITS);
    // Align `items_per_split` to `ratio = 4` so every split starts on a 4-token page boundary
    // and hits the cooperative 128-thread uint4 shared-memory fast path.
    let items_per_split = max_items
        .div_ceil(splits)
        .div_ceil(args.ratio)
        * args.ratio;
    let (part_acc, part_ml) = if splits > 1 {
        let rows = n_tokens * n_q_heads * splits;
        (
            Some(empty(&[rows, ATTN_HEAD_DIM], DType::F32, device)?),
            Some(empty(&[rows, 2], DType::F32, device)?),
        )
    } else {
        (None, None)
    };
    unsafe {
        ffi::qwen4_qsa_attention_resident(
            dev_ptr(&q)? as *const _,
            dev_ptr(args.kv_pool)? as *const _,
            args.layout.ffi()?,
            args.paged.ffi()?,
            opt_ptr(args.selected)? as *const i32,
            opt_ptr(args.n_selected)? as *const i32,
            dev_ptr(args.gpu_slot_of)? as *const i32,
            args.topk as i32,
            args.ratio as i32,
            n_tokens as i32,
            n_q_heads as i32,
            args.n_kv_heads as i32,
            splits as i32,
            items_per_split as i32,
            args.scale,
            dev_ptr(&out)? as *mut _,
            opt_ptr(part_acc.as_ref())? as *mut f32,
            opt_ptr(part_ml.as_ref())? as *mut f32,
            half_dtype_code(q.dtype())?,
            stream(device)?,
        );
    }
    Ok(out)
}

/// Merge partial hit + optional miss split-K accumulators into `out` starting at `out_row_offset`
/// (`tile_tokens * n_q_heads` rows of width `ATTN_HEAD_DIM`).
pub fn qsa_merge_lse(
    hits: &QsaPartialOutput,
    misses: Option<&QsaPartialOutput>,
    out: &Tensor,
    out_row_offset: usize,
    num_rows: usize,
) -> Result<()> {
    let device = out.device();
    let (m_acc, m_ml, m_splits) = match misses {
        Some(m) => (dev_ptr(&m.part_acc)? as *const f32, dev_ptr(&m.part_ml)? as *const f32, m.splits as i32),
        None => (std::ptr::null(), std::ptr::null(), 0),
    };
    unsafe {
        ffi::qwen4_qsa_merge_lse(
            dev_ptr(&hits.part_acc)? as *const f32,
            dev_ptr(&hits.part_ml)? as *const f32,
            hits.splits as i32,
            m_acc,
            m_ml,
            m_splits,
            dev_ptr(out)? as *mut _,
            out_row_offset as i32,
            num_rows as i32,
            half_dtype_code(out.dtype())?,
            stream(device)?,
        );
    }
    Ok(())
}

/// Allocate an uninitialized CUDA tensor of `shape` and `dtype` (for writing tiled outputs).
pub fn empty_cuda(shape: &[usize], dtype: DType, device: &Device) -> Result<Tensor> {
    empty(shape, dtype, device)
}

/// Fused DFlash2 grouped dynamic K-tap depthwise convolution on CUDA.
///
/// `x`: `[M, hidden]`, `coeffs`: `[M, 2 * taps * num_groups]` (same dtype as `x`),
/// `base`: `[taps, num_groups, group_size]` F32, `side`: `0` (input) or `1` (output).
pub fn dflash_grouped_conv(
    x: &Tensor,
    coeffs: &Tensor,
    base: &Tensor,
    taps: usize,
    num_groups: usize,
    group_size: usize,
    side: usize,
) -> Result<Tensor> {
    let x = x.contiguous()?;
    let coeffs = coeffs.contiguous()?;
    let (m, hidden) = x.dims2()?;
    let out = empty(&[m, hidden], x.dtype(), x.device())?;
    unsafe {
        ffi::qwen4_dflash_grouped_conv(
            dev_ptr(&x)? as *const _,
            dev_ptr(&coeffs)? as *const _,
            dev_ptr(base)? as *const f32,
            dev_ptr(&out)? as *mut _,
            m as i32,
            hidden as i32,
            taps as i32,
            num_groups as i32,
            group_size as i32,
            side as i32,
            dtype_code(x.dtype())?,
            stream(x.device())?,
        );
    }
    Ok(out)
}

/// In-place per-head RMSNorm + NeoX RoPE for DFlash2 Q (`[M, n_q_heads * head_dim]`, optional)
/// and K (`[M, n_kv_heads * head_dim]`).
#[allow(clippy::too_many_arguments)]
pub fn dflash_qk_norm_rope_inplace(
    q: Option<&Tensor>,
    k: &Tensor,
    q_norm_w: Option<&Tensor>,
    k_norm_w: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    m: usize,
    n_q_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    half_rot: usize,
    eps: f32,
) -> Result<()> {
    let (q_ptr, q_nw_ptr, eff_q_heads) = match (q, q_norm_w) {
        (Some(qt), Some(qw)) if n_q_heads > 0 => (
            dev_ptr(qt)? as *mut _,
            dev_ptr(qw)? as *const _,
            n_q_heads as i32,
        ),
        _ => (std::ptr::null_mut(), std::ptr::null(), 0),
    };
    unsafe {
        ffi::qwen4_dflash_qk_norm_rope(
            q_ptr,
            dev_ptr(k)? as *mut _,
            q_nw_ptr,
            dev_ptr(k_norm_w)? as *const _,
            dev_ptr(cos)? as *const _,
            dev_ptr(sin)? as *const _,
            m as i32,
            eff_q_heads,
            n_kv_heads as i32,
            head_dim as i32,
            half_rot as i32,
            eps,
            dtype_code(k.dtype())?,
            stream(k.device())?,
        );
    }
    Ok(())
}

/// Fused DFlash2 sliding-window ring + block causal GQA (`head_dim == 128`).
///
/// Reads `k_ctx`/`v_ctx` `[1, n_kv_heads, ring_cap, 128]` and `k_blk`/`v_blk`
/// `[M, n_kv_heads * 128]` directly; returns `[M, n_q_heads * 128]`.
/// When `prefix_len_dev` is `Some(t)` (`[1]` U32 on device), reads `prefix_len` dynamically
/// on GPU (100% CUDA-graph capture-safe).
#[allow(clippy::too_many_arguments)]
pub fn dflash_causal_gqa(
    q: &Tensor,
    k_ctx: &Tensor,
    v_ctx: &Tensor,
    k_blk: &Tensor,
    v_blk: &Tensor,
    prefix_len_dev: Option<&Tensor>,
    prefix_len_val: usize,
    ring_cap: usize,
    sliding_window: usize,
    n_q_heads: usize,
    n_kv_heads: usize,
    is_causal: bool,
    scale: f32,
    v_scale: f32,
) -> Result<Tensor> {
    let m = q.dim(0)?;
    let out = empty(&[m, n_q_heads * 128], q.dtype(), q.device())?;
    let pl_ptr = match prefix_len_dev {
        Some(t) => dev_ptr(t)? as *const u32,
        None => std::ptr::null(),
    };
    unsafe {
        ffi::qwen4_dflash_causal_gqa(
            dev_ptr(q)? as *const _,
            dev_ptr(k_ctx)? as *const _,
            dev_ptr(v_ctx)? as *const _,
            dev_ptr(k_blk)? as *const _,
            dev_ptr(v_blk)? as *const _,
            pl_ptr,
            dev_ptr(&out)? as *mut _,
            m as i32,
            prefix_len_val as i32,
            ring_cap as i32,
            sliding_window as i32,
            n_q_heads as i32,
            n_kv_heads as i32,
            i32::from(is_causal),
            scale,
            v_scale,
            dtype_code(q.dtype())?,
            stream(q.device())?,
        );
    }
    Ok(out)
}

/// Write `[N, n_kv_heads * head_dim]` K/V directly into `[1, n_kv_heads, ring_cap, head_dim]`
/// ring cache slots `(start_pos + t) % ring_cap`, applying `v_scale` on the fly.
#[allow(clippy::too_many_arguments)]
pub fn dflash_write_ctx_kv(
    k_in: &Tensor,
    v_in: &Tensor,
    k_ctx: &Tensor,
    v_ctx: &Tensor,
    n: usize,
    n_kv_heads: usize,
    head_dim: usize,
    ring_cap: usize,
    start_pos: usize,
    v_scale: f32,
) -> Result<()> {
    unsafe {
        ffi::qwen4_dflash_write_ctx_kv(
            dev_ptr(k_in)? as *const _,
            dev_ptr(v_in)? as *const _,
            dev_ptr(k_ctx)? as *mut _,
            dev_ptr(v_ctx)? as *mut _,
            n as i32,
            n_kv_heads as i32,
            head_dim as i32,
            ring_cap as i32,
            start_pos as i32,
            v_scale,
            dtype_code(k_in.dtype())?,
            stream(k_in.device())?,
        );
    }
    Ok(())
}

/// Fused residual add + RMSNorm (`delta == Some(d)` updates `res_out = res + d` and computes
/// `norm_out = rms_norm(res_out, weight, eps)`; `delta == None` computes standalone RMSNorm).
pub fn dflash_add_rmsnorm(
    res: &Tensor,
    delta: Option<&Tensor>,
    weight: &Tensor,
    eps: f32,
) -> Result<(Tensor, Tensor)> {
    let (m, hidden) = res.dims2()?;
    let norm_out = empty(&[m, hidden], res.dtype(), res.device())?;
    let (delta_ptr, res_out_t, res_out_ptr) = match delta {
        Some(d) => {
            let ro = empty(&[m, hidden], res.dtype(), res.device())?;
            let rp = dev_ptr(&ro)? as *mut _;
            (dev_ptr(d)? as *const _, ro, rp)
        }
        None => (std::ptr::null(), res.clone(), std::ptr::null_mut()),
    };
    unsafe {
        ffi::qwen4_dflash_add_rmsnorm(
            dev_ptr(res)? as *const _,
            delta_ptr,
            dev_ptr(weight)? as *const _,
            res_out_ptr,
            dev_ptr(&norm_out)? as *mut _,
            m as i32,
            hidden as i32,
            eps,
            dtype_code(res.dtype())?,
            stream(res.device())?,
        );
    }
    Ok((res_out_t, norm_out))
}

#[cfg(test)]
mod tests {
    use super::*;

    const BLOCK_SIZE: usize = 4;
    const RATIO: usize = 4;
    const HALF_ROT: usize = 32;
    const TOKENS: usize = 8;
    const SLOTS: usize = 12;
    const REPLACED_TOKENS: usize = 2;

    #[test]
    #[ignore = "requires a CUDA device"]
    fn qsa_reopened_block_matches_fresh_prefill() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let dtype = DType::BF16;
        let aux_dim = QSA_HEAD_DIM + 2 * HALF_ROT;
        let head_dim = u32::try_from(QSA_HEAD_DIM).unwrap();
        let half_rot = u32::try_from(HALF_ROT).unwrap();
        let raw = (Tensor::arange(0u32, u32::try_from(TOKENS).unwrap() * head_dim, &device)?
            .to_dtype(DType::F32)?
            .reshape((TOKENS, QSA_HEAD_DIM))?
            / f64::from(head_dim))?
        .sin()?
        .to_dtype(dtype)?;
        let angles = (Tensor::arange(0u32, u32::try_from(TOKENS).unwrap() * half_rot, &device)?
            .to_dtype(DType::F32)?
            .reshape((TOKENS, HALF_ROT))?
            / f64::from(half_rot))?;
        let cos = angles.cos()?.to_dtype(dtype)?;
        let sin = angles.sin()?.to_dtype(dtype)?;
        let slots = Tensor::new(&[8i64, 9, 10, 11, 0, 1, 2, 3], &device)?;
        let tables = Tensor::new(&[[2u32, 0]], &device)?;
        let kv_lens = Tensor::new(&[TOKENS as u32], &device)?;
        let paged = PagedView {
            block_tables: &tables,
            kv_lens: &kv_lens,
            block_size: BLOCK_SIZE,
        };
        let shape = QsaShape {
            ratio: RATIO,
            topk: 1,
            half_rot: HALF_ROT,
            n_index_heads: 1,
        };
        let weight = Tensor::ones(QSA_HEAD_DIM, DType::F32, &device)?;
        let full_layout = TokenLayout::from_host(&[(0, TOKENS)], &[TOKENS], TOKENS, &device)?;
        let suffix_layout =
            TokenLayout::from_host(&[(0, REPLACED_TOKENS)], &[TOKENS], REPLACED_TOKENS, &device)?;
        let aux = Tensor::zeros((SLOTS, aux_dim), dtype, &device)?;
        let keys = Tensor::zeros((SLOTS / RATIO, QSA_HEAD_DIM), dtype, &device)?;
        let finalize = |aux: &Tensor, keys: &Tensor, layout: &TokenLayout| {
            qsa_finalize(QsaFinalizeArgs {
                aux,
                block_keys: keys,
                layout,
                paged: &paged,
                norm_weight: &weight,
                shape: &shape,
                eps: 1e-6,
            })
        };
        qsa_aux_write(&raw, &cos, &sin, &slots, &aux)?;
        let initial_aux = aux.to_dtype(DType::F32)?.to_vec2::<f32>()?;
        finalize(&aux, &keys, &full_layout)?;
        assert_eq!(aux.to_dtype(DType::F32)?.to_vec2::<f32>()?, initial_aux);

        let suffix_start = TOKENS - REPLACED_TOKENS;
        let replacement = raw.narrow(0, suffix_start, REPLACED_TOKENS)?.neg()?;
        qsa_aux_write(
            &replacement,
            &cos.narrow(0, suffix_start, REPLACED_TOKENS)?,
            &sin.narrow(0, suffix_start, REPLACED_TOKENS)?,
            &slots.narrow(0, suffix_start, REPLACED_TOKENS)?,
            &aux,
        )?;
        finalize(&aux, &keys, &suffix_layout)?;

        let fresh_aux = Tensor::zeros((SLOTS, aux_dim), dtype, &device)?;
        let fresh_keys = Tensor::zeros((SLOTS / RATIO, QSA_HEAD_DIM), dtype, &device)?;
        let accepted = Tensor::cat(&[raw.narrow(0, 0, suffix_start)?, replacement], 0)?;
        qsa_aux_write(&accepted, &cos, &sin, &slots, &fresh_aux)?;
        finalize(&fresh_aux, &fresh_keys, &full_layout)?;
        assert_eq!(
            keys.to_dtype(DType::F32)?.to_vec2::<f32>()?,
            fresh_keys.to_dtype(DType::F32)?.to_vec2::<f32>()?
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn hc_fused_matches_unfused_bf16() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let dtype = DType::BF16;
        let hc = 4usize;
        let hidden = 256usize;
        let width = hc * hidden;
        let rank = 64usize;
        for tokens in [1usize, 3usize] {
            let xn = (Tensor::arange(0u32, (tokens * width) as u32, &device)?
                .to_dtype(DType::F32)?
                .reshape((1, tokens, width))?
                * 0.013)?
                .sin()?
                .to_dtype(dtype)?;
            let w_down = (Tensor::arange(0u32, (rank * width) as u32, &device)?
                .to_dtype(DType::F32)?
                .reshape((rank, width))?
                * 0.007)?
                .cos()?
                .to_dtype(dtype)?;
            let w_up = (Tensor::arange(0u32, (width * rank) as u32, &device)?
                .to_dtype(DType::F32)?
                .reshape((width, rank))?
                * 0.011)?
                .sin()?
                .to_dtype(dtype)?;
            let w_inject = (Tensor::arange(0u32, (hc * width) as u32, &device)?
                .to_dtype(DType::F32)?
                .reshape((hc, width))?
                * 0.017)?
                .cos()?
                .to_dtype(dtype)?;

            // Unfused reference
            let xn2 = xn.reshape((tokens, width))?;
            let lo_ref = candle_nn::ops::silu(&(xn2.matmul(&w_down.t()?)? / hc as f64)?)?;
            let gate_ref = lo_ref.matmul(&w_up.t()?)?.reshape((1, tokens, width))?;
            let h_ref = hc_mix(&xn, &gate_ref, hc)?;
            let inj_ref = xn2.matmul(&w_inject.t()?)?.reshape((1, tokens, hc))?;

            // Fused kernels
            let (lo_fused, inj_fused) = hc_down_inject_act(&xn, &w_down, Some(&w_inject), hc)?;
            let inj_fused = inj_fused.expect("inject");
            let h_fused = hc_up_mix(&xn, &lo_fused, &w_up, hc)?;

            let diff_h: f32 = (&h_ref.to_dtype(DType::F32)? - &h_fused.to_dtype(DType::F32)?)?
                .abs()?
                .max_all()?
                .to_scalar()?;
            let diff_inj: f32 = (&inj_ref.to_dtype(DType::F32)? - &inj_fused.to_dtype(DType::F32)?)?
                .abs()?
                .max_all()?
                .to_scalar()?;
            assert!(diff_h < 0.05, "tokens={tokens} diff_h={diff_h}");
            assert!(diff_inj < 0.15, "tokens={tokens} diff_inj={diff_inj}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn qsa_ring_finalize_matches_full_aux_and_mtp_rollback() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let dtype = DType::BF16;
        let block_size = 32usize;
        let ratio = 4usize;
        let half_rot = 32usize;
        let aux_dim = QSA_HEAD_DIM + 2 * half_rot;
        let num_blocks = 20usize; // 640 token capacity (> 512 prefill chunk)
        let total_tokens = 523usize; // chunked: 515 prefill + 5 decode + 3 MTP verify -> rollback 2 -> 2 replacement

        let raw = (Tensor::arange(0u32, (total_tokens * QSA_HEAD_DIM) as u32, &device)?
            .to_dtype(DType::F32)?
            .reshape((total_tokens, QSA_HEAD_DIM))?
            * 0.013)?
            .sin()?
            .to_dtype(dtype)?;
        let angles = (Tensor::arange(0u32, (total_tokens * half_rot) as u32, &device)?
            .to_dtype(DType::F32)?
            .reshape((total_tokens, half_rot))?
            * 0.021)?;
        let cos = angles.cos()?.to_dtype(dtype)?;
        let sin = angles.sin()?.to_dtype(dtype)?;
        let weight = Tensor::ones(QSA_HEAD_DIM, DType::F32, &device)?;
        // Non-identity physical block order to test block_table indirection
        let bt_vec: Vec<u32> = (0..num_blocks as u32).rev().collect();
        let tables = Tensor::from_vec(bt_vec.clone(), (1, num_blocks), &device)?;
        let slot_of = |pos: usize| -> i64 {
            let blk = bt_vec[pos / block_size] as i64;
            blk * block_size as i64 + (pos % block_size) as i64
        };
        let shape = QsaShape {
            ratio,
            topk: 512,
            half_rot,
            n_index_heads: 4,
        };

        // Reference: full aux table
        let full_aux = Tensor::zeros((num_blocks * block_size, aux_dim), dtype, &device)?;
        let full_bk = Tensor::zeros((num_blocks * block_size / ratio, QSA_HEAD_DIM), dtype, &device)?;

        // Ring: O(1) per-sequence ring (slot 2 out of 4)
        let ring_aux = Tensor::zeros((4 * QSA_AUX_RING_LEN, aux_dim), dtype, &device)?;
        let ring_bk = Tensor::zeros((num_blocks * block_size / ratio, QSA_HEAD_DIM), dtype, &device)?;
        let cache_slots = Tensor::new(&[2i32], &device)?;

        let run_step = |start: usize, len: usize, r: &Tensor, c: &Tensor, s: &Tensor| -> Result<()> {
            let kv_len = start + len;
            let kv_lens = Tensor::new(&[kv_len as u32], &device)?;
            let paged = PagedView {
                block_tables: &tables,
                kv_lens: &kv_lens,
                block_size,
            };
            let layout = TokenLayout::from_host(&[(0, len)], &[kv_len], len, &device)?;
            let slot_vec: Vec<i64> = (start..kv_len).map(&slot_of).collect();
            let slots_t = Tensor::from_vec(slot_vec, (len,), &device)?;

            qsa_aux_write(r, c, s, &slots_t, &full_aux)?;
            qsa_finalize(QsaFinalizeArgs {
                aux: &full_aux,
                block_keys: &full_bk,
                layout: &layout,
                paged: &paged,
                norm_weight: &weight,
                shape: &shape,
                eps: 1e-6,
            })?;

            qsa_finalize_and_write_ring(QsaFinalizeRingArgs {
                raw_key: r,
                cos: c,
                sin: s,
                cache_slots: Some(&cache_slots),
                aux_ring: &ring_aux,
                block_keys: &ring_bk,
                layout: &layout,
                paged: &paged,
                norm_weight: &weight,
                shape: &shape,
                ring_len: QSA_AUX_RING_LEN,
                eps: 1e-6,
            })?;
            Ok(())
        };

        // 1) Large prefill chunk (515 tokens, ending mid-block at pos=514)
        run_step(
            0,
            515,
            &raw.narrow(0, 0, 515)?,
            &cos.narrow(0, 0, 515)?,
            &sin.narrow(0, 0, 515)?,
        )?;
        // 2) Single-token decodes across boundary (pos 515..520)
        for pos in 515..520 {
            run_step(
                pos,
                1,
                &raw.narrow(0, pos, 1)?,
                &cos.narrow(0, pos, 1)?,
                &sin.narrow(0, pos, 1)?,
            )?;
        }
        // 3) MTP-2 verify (3 tokens: 520, 521, 522) followed by rollback of last 2 tokens and replacement
        run_step(
            520,
            3,
            &raw.narrow(0, 520, 3)?,
            &cos.narrow(0, 520, 3)?,
            &sin.narrow(0, 520, 3)?,
        )?;
        let repl_raw = raw.narrow(0, 521, 2)?.neg()?;
        run_step(
            521,
            2,
            &repl_raw,
            &cos.narrow(0, 521, 2)?,
            &sin.narrow(0, 521, 2)?,
        )?;
        // Complete block at pos=523 (index 523 -> reuse raw[0] for 1 more token)
        let extra_raw = raw.narrow(0, 0, 1)?;
        let extra_cos = cos.narrow(0, 0, 1)?;
        let extra_sin = sin.narrow(0, 0, 1)?;
        run_step(523, 1, &extra_raw, &extra_cos, &extra_sin)?;

        let diff: f32 = (&full_bk.to_dtype(DType::F32)? - &ring_bk.to_dtype(DType::F32)?)?
            .abs()?
            .max_all()?
            .to_scalar()?;
        assert_eq!(diff, 0.0, "ring block_keys diverged from full aux reference");
        Ok(())
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn qsa_partial_attention_and_lse_merge_matches_monolithic() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let dtype = DType::BF16;
        let block_size = 32usize;
        let ratio = 4usize;
        let topk = 512usize;
        let n_q_heads = 24usize;
        let n_kv_heads = 2usize;
        let head_dim = ATTN_HEAD_DIM;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let num_blocks = 80usize; // 2560 token capacity (> 2048 QSA budget)
        let total_pages = num_blocks * block_size / ratio; // 640 pages

        // Non-identity physical block table
        let bt_vec: Vec<u32> = (0..num_blocks as u32).map(|b| (b * 37 + 11) % num_blocks as u32).collect();
        // Make sure it's a permutation (37 is coprime to 80!)
        let tables = Tensor::from_vec(bt_vec.clone(), (1, num_blocks), &device)?;

        // Build deterministic K, V for all 2560 positions
        let total_toks = num_blocks * block_size;
        let k_all = (Tensor::arange(0u32, (total_toks * n_kv_heads * head_dim) as u32, &device)?
            .to_dtype(DType::F32)?
            .reshape((total_toks, n_kv_heads, head_dim))?
            * 0.0031)?
            .sin()?
            .to_dtype(dtype)?;
        let v_all = (Tensor::arange(0u32, (total_toks * n_kv_heads * head_dim) as u32, &device)?
            .to_dtype(DType::F32)?
            .reshape((total_toks, n_kv_heads, head_dim))?
            * 0.0057)?
            .cos()?
            .to_dtype(dtype)?;

        // Populate monolithic flashinfer-layout KV cache: [num_blocks, n_kv_heads, block_size, head_dim]
        let mut k_fi_vec = vec![half::bf16::ZERO; num_blocks * n_kv_heads * block_size * head_dim];
        let mut v_fi_vec = vec![half::bf16::ZERO; num_blocks * n_kv_heads * block_size * head_dim];
        // Also populate a host paged4 array for all `total_pages` pages: [total_pages, 2, n_kv_heads, 4, head_dim]
        let page_elems = 2 * n_kv_heads * ratio * head_dim;
        let mut host_pages = vec![half::bf16::ZERO; total_pages * page_elems];

        let k_host = k_all.flatten_all()?.to_vec1::<half::bf16>()?;
        let v_host = v_all.flatten_all()?.to_vec1::<half::bf16>()?;
        for pos in 0..total_toks {
            let blk = bt_vec[pos / block_size] as usize;
            let off_blk = pos % block_size;
            let page_id = (blk * block_size + off_blk) / ratio;
            let off4 = off_blk % ratio;
            for h in 0..n_kv_heads {
                let src = (pos * n_kv_heads + h) * head_dim;
                let dst_fi = ((blk * n_kv_heads + h) * block_size + off_blk) * head_dim;
                k_fi_vec[dst_fi..dst_fi + head_dim].copy_from_slice(&k_host[src..src + head_dim]);
                v_fi_vec[dst_fi..dst_fi + head_dim].copy_from_slice(&v_host[src..src + head_dim]);

                let dst_k4 = page_id * page_elems + (h * ratio + off4) * head_dim;
                let dst_v4 = page_id * page_elems + ((n_kv_heads + h) * ratio + off4) * head_dim;
                host_pages[dst_k4..dst_k4 + head_dim].copy_from_slice(&k_host[src..src + head_dim]);
                host_pages[dst_v4..dst_v4 + head_dim].copy_from_slice(&v_host[src..src + head_dim]);
            }
        }
        let k_cache_fi = Tensor::from_vec(k_fi_vec, (num_blocks, n_kv_heads, block_size, head_dim), &device)?;
        let v_cache_fi = Tensor::from_vec(v_fi_vec, (num_blocks, n_kv_heads, block_size, head_dim), &device)?;

        // Test scenarios: (name, n_tokens, kv_len, hit_pattern: 0=mixed, 1=all_hits, 2=all_misses)
        let cases = [
            ("decode_tail0_mixed", 1usize, 2400usize, 0u8),
            ("decode_tail1_mixed", 1usize, 2401usize, 0u8),
            ("decode_tail2_all_hits", 1usize, 2402usize, 1u8),
            ("decode_tail3_all_misses", 1usize, 2403usize, 2u8),
            ("mtp3_verify_mixed", 3usize, 2403usize, 0u8),
        ];

        for (name, n_tokens, kv_len, pattern) in cases {
            let q = (Tensor::arange(0u32, (n_tokens * n_q_heads * head_dim) as u32, &device)?
                .to_dtype(DType::F32)?
                .reshape((n_tokens, n_q_heads, head_dim))?
                * 0.017)?
                .sin()?
                .to_dtype(dtype)?;
            let kv_lens = Tensor::new(&[kv_len as u32], &device)?;
            let paged = PagedView {
                block_tables: &tables,
                kv_lens: &kv_lens,
                block_size,
            };
            let layout = TokenLayout::rectangular(1, n_tokens);
            let shape = QsaShape {
                ratio,
                topk,
                half_rot: 32,
                n_index_heads: 4,
            };

            // Deterministic selected logical blocks for each query token (with overlap across MTP rows)
            let mut sel_vec = vec![0i32; n_tokens * topk];
            let mut n_sel_vec = vec![0i32; n_tokens];
            for t in 0..n_tokens {
                let pos = kv_len - n_tokens + t;
                let nb = (pos + 1) / ratio;
                let cnt = nb.min(topk);
                n_sel_vec[t] = cnt as i32;
                for k in 0..cnt {
                    // Pick mostly overlapping blocks + a few row-specific ones
                    let blk_logical = if k < cnt - 8 {
                        k
                    } else {
                        (nb - 1).saturating_sub(k - (cnt - 8) + t)
                    };
                    sel_vec[t * topk + k] = blk_logical as i32;
                }
            }
            let selected = Tensor::from_vec(sel_vec, (n_tokens, topk), &device)?;
            let n_selected = Tensor::from_vec(n_sel_vec, (n_tokens,), &device)?;

            // Monolithic reference
            let ref_out = qsa_attention(QsaAttentionArgs {
                q: &q,
                key_cache: &k_cache_fi,
                value_cache: &v_cache_fi,
                layout: &layout,
                paged: &paged,
                selected: &selected,
                n_selected: &n_selected,
                shape: &shape,
                n_kv_heads,
                scale,
            })?;

            // Build gpu_slot_of & GPU resident pool according to `pattern`
            let mut gpu_slot_of_host = vec![-1i32; total_pages];
            let mut gpu_pool_host: Vec<half::bf16> = Vec::new();
            let mut next_gpu_slot = 0i32;
            // Always pin any tail page of the active queries
            let mut pinned = vec![false; total_pages];
            for t in 0..n_tokens {
                let pos = kv_len - n_tokens + t;
                let tail_start = ((pos + 1) / ratio) * ratio;
                if pos + 1 > tail_start {
                    let blk = bt_vec[tail_start / block_size] as usize;
                    let page_id = (blk * block_size + (tail_start % block_size)) / ratio;
                    pinned[page_id] = true;
                }
            }
            for page_id in 0..total_pages {
                let resident = pinned[page_id]
                    || match pattern {
                        1 => true,
                        2 => false,
                        _ => (page_id * 17 + 3) % 3 != 0, // ~67% GPU hit rate
                    };
                if resident {
                    gpu_slot_of_host[page_id] = next_gpu_slot;
                    next_gpu_slot += 1;
                    gpu_pool_host.extend_from_slice(
                        &host_pages[page_id * page_elems..(page_id + 1) * page_elems],
                    );
                }
            }
            let gpu_slots = next_gpu_slot.max(1) as usize;
            if gpu_pool_host.is_empty() {
                gpu_pool_host.resize(page_elems, half::bf16::ZERO);
            }
            let gpu_pool = Tensor::from_vec(
                gpu_pool_host,
                (gpu_slots, 2, n_kv_heads, ratio, head_dim),
                &device,
            )?;
            let gpu_slot_of = Tensor::from_vec(gpu_slot_of_host, (total_pages,), &device)?;

            // Partition hits & misses using device doorbell buffers
            let max_stage = 2048usize;
            let db_hdr = Tensor::zeros((4,), DType::U32, &device)?;
            let db_pages = Tensor::zeros((max_stage,), DType::I32, &device)?;
            let part = qsa_partition_hits_misses(QsaPartitionArgs {
                selected: Some(&selected),
                n_selected: Some(&n_selected),
                gpu_slot_of: &gpu_slot_of,
                layout: &layout,
                paged: &paged,
                shape: &shape,
                dense_mode: false,
                hit_stride: topk,
                max_stage_pages: max_stage,
                tok_offset: 0,
                tile_tokens: n_tokens,
                doorbell_hdr_dev: dev_ptr(&db_hdr)? as *mut u32,
                doorbell_pages_dev: dev_ptr(&db_pages)? as *mut i32,
                target_seq: 1,
            })?;

            let hdr = db_hdr.to_vec1::<u32>()?;
            assert_eq!(hdr[0], 1, "{name}: doorbell seq");
            assert_eq!(hdr[2], 0, "{name}: unexpected overflow");
            let n_unique = hdr[1] as usize;

            // Partial attention over GPU hits + open tail
            let hits_out = qsa_attention_partial(QsaPartialAttnArgs {
                q: &q,
                kv_pool: &gpu_pool,
                layout: &layout,
                paged: &paged,
                slot_list: &part.hit_slots,
                n_list: &part.n_hits,
                gpu_slot_of: Some(&gpu_slot_of),
                slot_stride: topk,
                ratio,
                n_kv_heads,
                tok_offset: 0,
                tile_tokens: n_tokens,
                include_tail: true,
                max_items_hint: topk * ratio + ratio - 1,
                scale,
            })?;

            // Stage unique missed pages from host into kv_stage & run partial attention over misses
            let misses_out = if n_unique > 0 {
                let miss_ids = db_pages.narrow(0, 0, n_unique)?.to_vec1::<i32>()?;
                let mut stage_host = Vec::with_capacity(n_unique * page_elems);
                for &pid in &miss_ids {
                    let pid = pid as usize;
                    stage_host.extend_from_slice(
                        &host_pages[pid * page_elems..(pid + 1) * page_elems],
                    );
                }
                let kv_stage = Tensor::from_vec(
                    stage_host,
                    (n_unique, 2, n_kv_heads, ratio, head_dim),
                    &device,
                )?;
                Some(qsa_attention_partial(QsaPartialAttnArgs {
                    q: &q,
                    kv_pool: &kv_stage,
                    layout: &layout,
                    paged: &paged,
                    slot_list: &part.miss_stage_idx,
                    n_list: &part.n_misses,
                    gpu_slot_of: None,
                    slot_stride: topk,
                    ratio,
                    n_kv_heads,
                    tok_offset: 0,
                    tile_tokens: n_tokens,
                    include_tail: false,
                    max_items_hint: topk * ratio,
                    scale,
                })?)
            } else {
                None
            };

            // Merge via exact FlashDecoding LSE reduction
            let merged = empty_cuda(&[n_tokens, n_q_heads, head_dim], dtype, &device)?;
            qsa_merge_lse(
                &hits_out,
                misses_out.as_ref(),
                &merged,
                0,
                n_tokens * n_q_heads,
            )?;

            let max_diff: f32 = (&ref_out.to_dtype(DType::F32)? - &merged.to_dtype(DType::F32)?)?
                .abs()?
                .max_all()?
                .to_scalar()?;
            assert!(
                max_diff <= 1e-2,
                "{name}: partial+LSE diverged from monolithic QSA attention (max_diff={max_diff}, n_unique={n_unique})"
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn topk3_rows_with_prob_matches_cpu_softmax() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let rows = 3usize;
        let vocab = 2048usize;
        let mut host = vec![0.0f32; rows * vocab];
        for r in 0..rows {
            for c in 0..vocab {
                host[r * vocab + c] = ((r * 37 + c) as f32 * 0.013).sin() * 2.0;
            }
            // Plant distinct clear top-3 peaks per row.
            host[r * vocab + 17 + r * 100] = 9.5;
            host[r * vocab + 513 + r * 100] = 8.2;
            host[r * vocab + 1500 + r * 50] = 7.4;
        }
        let logits = Tensor::from_slice(&host, (rows, vocab), &device)?;
        let out = topk3_rows_with_prob(&logits)?.to_vec2::<u32>()?;
        for r in 0..rows {
            let slice = &host[r * vocab..(r + 1) * vocab];
            let max_v = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum_exp: f32 = slice.iter().map(|&v| (v - max_v).exp()).sum();
            let mut idx: Vec<usize> = (0..vocab).collect();
            idx.sort_by(|&a, &b| slice[b].total_cmp(&slice[a]));
            for k in 0..3 {
                let got_id = out[r][k * 2] as usize;
                let got_p = f32::from_bits(out[r][k * 2 + 1]);
                let want_p = (slice[idx[k]] - max_v).exp() / sum_exp;
                assert_eq!(got_id, idx[k], "row {r} top-{k} id mismatch");
                assert!(
                    (got_p - want_p).abs() <= 1e-4,
                    "row {r} top-{k} prob mismatch: got {got_p}, want {want_p}"
                );
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn gated_add_hc_combine_matches_unfused() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let dtype = DType::BF16;
        let (rows, hc, hidden) = (3usize, 4usize, 256usize);
        let mk = |n: usize, scale: f32| -> Result<Tensor> {
            (Tensor::arange(0u32, n as u32, &device)?
                .to_dtype(DType::F32)?
                * scale as f64)?
                .sin()?
                .to_dtype(dtype)
        };
        let res = mk(rows * hc * hidden, 0.017)?.reshape((1, rows, hc * hidden))?;
        let routed = mk(rows * hidden, 0.031)?.reshape((1, rows, hidden))?;
        let shared = mk(rows * hidden, 0.023)?.reshape((1, rows, hidden))?;
        let gate = mk(rows, 0.41)?.reshape((1, rows, 1))?;
        let inject = mk(rows * hc, 0.19)?.reshape((1, rows, hc))?;
        let norm_w = Tensor::ones((hc, hidden), DType::F32, &device)?;

        let res_dst = empty_cuda(&[1, rows, hc * hidden], dtype, &device)?;
        let xn_dst = empty_cuda(&[1, rows, hc * hidden], dtype, &device)?;
        gated_add_hc_combine_into(
            &res,
            &routed,
            &shared,
            &gate,
            &inject,
            Some(&norm_w),
            hc,
            1e-6,
            &res_dst,
            Some(&xn_dst),
        )?;

        // Unfused reference matching q4_gated_add_hc_combine_kernel:
        // b = routed + shared * sigmoid(gate), w = 2 * sigmoid(inject / hc), res_out = res + b * w.
        let sig = (gate.to_dtype(DType::F32)?.neg()?.exp()? + 1.0)?.recip()?;
        let combined = (&routed.to_dtype(DType::F32)?
            + shared.to_dtype(DType::F32)?.broadcast_mul(&sig)?)?;
        let res_f = res.to_dtype(DType::F32)?.reshape((rows, hc, hidden))?;
        let inj_scaled = (inject.to_dtype(DType::F32)?.reshape((rows, hc, 1))? / hc as f64)?;
        let w = ((inj_scaled.neg()?.exp()? + 1.0)?.recip()? * 2.0)?;
        let ref_res = (&res_f + combined.reshape((rows, 1, hidden))?.broadcast_mul(&w)?)?
            .reshape((1, rows, hc * hidden))?;
        let diff: f32 = (&res_dst.to_dtype(DType::F32)? - &ref_res)?
            .abs()?
            .max_all()?
            .to_scalar()?;
        assert!(diff <= 2e-2, "gated_add_hc_combine_into res diff {diff}");
        Ok(())
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn copy_kv_slot_moves_selected_token_slot() -> Result<()> {
        use candle_core::IndexOp;
        let device = Device::new_cuda(0)?;
        let dtype = DType::BF16;
        // [num_blocks=2, num_kv_heads=2, head_size/x=8, block_size=4, x=8] for K
        // [num_blocks=2, num_kv_heads=2, head_size=64, block_size=4] for V
        let k_cache = (Tensor::arange(0u32, (2 * 2 * 8 * 4 * 8) as u32, &device)?
            .to_dtype(DType::F32)?
            * 0.01)?
            .sin()?
            .to_dtype(dtype)?
            .reshape((2, 2, 8, 4, 8))?;
        let v_cache = (Tensor::arange(0u32, (2 * 2 * 64 * 4) as u32, &device)?
            .to_dtype(DType::F32)?
            * 0.013)?
            .cos()?
            .to_dtype(dtype)?
            .reshape((2, 2, 64, 4))?;
        // Copy slot 5 (block 1, offset 1) into slot 2 (block 0, offset 2).
        crate::paged::copy_kv_slot(&k_cache, &v_cache, 5, 2)?;
        let k_src = k_cache.i((1, .., .., 1, ..))?.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let k_dst = k_cache.i((0, .., .., 2, ..))?.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(k_src, k_dst);
        let v_src = v_cache.i((1, .., .., 1))?.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let v_dst = v_cache.i((0, .., .., 2))?.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(v_src, v_dst);
        Ok(())
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn cuda_topk_rows_matches_cpu_reference() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let (rows, vocab, k) = (6usize, 4099usize, 16usize);
        let data: Vec<f32> = (0..rows * vocab)
            .map(|i| ((i as f32) * 0.0173).sin() * 12.0 + ((i % 97) as f32) * 0.05)
            .collect();
        let logits = Tensor::from_vec(data.clone(), (rows, vocab), &device)?;
        let (ids_t, vals_t) = topk_rows(&logits, k)?;
        let got_ids = ids_t.flatten_all()?.to_vec1::<u32>()?;
        let got_vals = vals_t.flatten_all()?.to_vec1::<f32>()?;
        for r in 0..rows {
            let mut pairs: Vec<(u32, f32)> = data[r * vocab..(r + 1) * vocab]
                .iter()
                .enumerate()
                .map(|(i, &v)| (i as u32, v))
                .collect();
            pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            for j in 0..k {
                let idx = r * k + j;
                assert_eq!(got_ids[idx], pairs[j].0, "row {r} rank {j} id mismatch");
                assert!(
                    (got_vals[idx] - pairs[j].1).abs() < 1e-5,
                    "row {r} rank {j} val mismatch: {} vs {}",
                    got_vals[idx],
                    pairs[j].1
                );
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn cuda_dflash_grouped_conv_matches_cpu_reference() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let (m, taps, g, gs) = (6usize, 2usize, 16usize, 8usize);
        let hidden = g * gs;
        let x_vec: Vec<f32> = (0..m * hidden).map(|i| ((i as f32) * 0.07).sin()).collect();
        let c_vec: Vec<f32> = (0..m * 2 * taps * g)
            .map(|i| ((i as f32) * 0.11).cos() * 0.25)
            .collect();
        let b_vec: Vec<f32> = (0..taps * hidden)
            .map(|i| ((i as f32) * 0.13).sin() * 0.5)
            .collect();
        let x = Tensor::from_vec(x_vec, (m, hidden), &device)?.to_dtype(DType::BF16)?;
        let coeffs = Tensor::from_vec(c_vec, (m, 2 * taps * g), &device)?.to_dtype(DType::BF16)?;
        let base = Tensor::from_vec(b_vec.clone(), (taps, g, gs), &device)?;
        let x_f = x.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let c_f = coeffs.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        for side in 0..2 {
            let out = dflash_grouped_conv(&x, &coeffs, &base, taps, g, gs, side)?;
            let got = out.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            for t in 0..m {
                for ch in 0..hidden {
                    let grp = ch / gs;
                    let mut want = 0.0f32;
                    for tap in 0..taps {
                        if tap <= t {
                            let w = b_vec[tap * hidden + ch]
                                + c_f[((t * 2 + side) * taps + tap) * g + grp];
                            want += w * x_f[(t - tap) * hidden + ch];
                        }
                    }
                    let diff = (got[t * hidden + ch] - want).abs();
                    assert!(diff <= 2e-2, "side {side} t={t} c={ch}: got {} want {want}", got[t * hidden + ch]);
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn cuda_dflash_qk_norm_rope_and_causal_gqa_match_cpu() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let (m, ctx_n, ring_cap, sw) = (4usize, 10usize, 8usize, 16usize);
        let (n_qh, n_kvh, hd, half_rot) = (4usize, 2usize, 128usize, 64usize);
        let scale = (hd as f32).recip().sqrt();
        let v_scale = 0.75f32;

        let q = Tensor::from_vec(
            (0..m * n_qh * hd).map(|i| ((i as f32) * 0.03).sin()).collect::<Vec<f32>>(),
            (m, n_qh * hd),
            &device,
        )?
        .to_dtype(DType::BF16)?;
        let k_blk = Tensor::from_vec(
            (0..m * n_kvh * hd).map(|i| ((i as f32) * 0.05).cos()).collect::<Vec<f32>>(),
            (m, n_kvh * hd),
            &device,
        )?
        .to_dtype(DType::BF16)?;
        let v_blk = Tensor::from_vec(
            (0..m * n_kvh * hd).map(|i| ((i as f32) * 0.07).sin()).collect::<Vec<f32>>(),
            (m, n_kvh * hd),
            &device,
        )?
        .to_dtype(DType::BF16)?;
        let q_nw = Tensor::ones((hd,), DType::BF16, &device)?;
        let k_nw = Tensor::ones((hd,), DType::BF16, &device)?;
        let cos = Tensor::ones((1, m, half_rot), DType::BF16, &device)?;
        let sin = Tensor::zeros((1, m, half_rot), DType::BF16, &device)?;

        // Write `ctx_n > ring_cap` context tokens to exercise ring wrap-around.
        let k_ctx = Tensor::zeros((1, n_kvh, ring_cap, hd), DType::BF16, &device)?;
        let v_ctx = Tensor::zeros((1, n_kvh, ring_cap, hd), DType::BF16, &device)?;
        let k_in = Tensor::from_vec(
            (0..ctx_n * n_kvh * hd).map(|i| ((i as f32) * 0.02).sin()).collect::<Vec<f32>>(),
            (ctx_n, n_kvh * hd),
            &device,
        )?
        .to_dtype(DType::BF16)?;
        let v_in = Tensor::from_vec(
            (0..ctx_n * n_kvh * hd).map(|i| ((i as f32) * 0.04).cos()).collect::<Vec<f32>>(),
            (ctx_n, n_kvh * hd),
            &device,
        )?
        .to_dtype(DType::BF16)?;
        dflash_write_ctx_kv(&k_in, &v_in, &k_ctx, &v_ctx, ctx_n, n_kvh, hd, ring_cap, 0, v_scale)?;

        dflash_qk_norm_rope_inplace(
            Some(&q),
            &k_blk,
            Some(&q_nw),
            &k_nw,
            &cos,
            &sin,
            m,
            n_qh,
            n_kvh,
            hd,
            half_rot,
            1e-6,
        )?;
        let pl_dev = Tensor::from_slice(&[ctx_n as u32], (1,), &device)?;
        let out_dev = dflash_causal_gqa(
            &q,
            &k_ctx,
            &v_ctx,
            &k_blk,
            &v_blk,
            Some(&pl_dev),
            0,
            ring_cap,
            sw,
            n_qh,
            n_kvh,
            true,
            scale,
            v_scale,
        )?;
        let out_host = dflash_causal_gqa(
            &q,
            &k_ctx,
            &v_ctx,
            &k_blk,
            &v_blk,
            None,
            ctx_n,
            ring_cap,
            sw,
            n_qh,
            n_kvh,
            true,
            scale,
            v_scale,
        )?;
        let diff_pl: f32 = (&out_dev.to_dtype(DType::F32)? - &out_host.to_dtype(DType::F32)?)?
            .abs()?
            .max_all()?
            .to_scalar()?;
        assert_eq!(diff_pl, 0.0, "device vs host prefix_len mismatch");

        // Compare against exact CPU online-softmax reference over wrapped ring + causal block.
        let qf = q.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let kbf = k_blk.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let vbf = v_blk.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let kcf = k_ctx.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let vcf = v_ctx.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let got = out_dev.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let ctx_count = ctx_n.min(sw - m).min(ring_cap);
        let ctx_lo = ctx_n - ctx_count;
        for t in 0..m {
            for qh in 0..n_qh {
                let kvh = qh / (n_qh / n_kvh);
                let q_sl = &qf[(t * n_qh + qh) * hd..(t * n_qh + qh + 1) * hd];
                let mut scores = Vec::new();
                let mut vals: Vec<Vec<f32>> = Vec::new();
                for idx in 0..ctx_count {
                    let rp = (ctx_lo + idx) % ring_cap;
                    let k_sl = &kcf[(kvh * ring_cap + rp) * hd..(kvh * ring_cap + rp + 1) * hd];
                    let v_sl = &vcf[(kvh * ring_cap + rp) * hd..(kvh * ring_cap + rp + 1) * hd];
                    let s: f32 = q_sl.iter().zip(k_sl).map(|(a, b)| a * b).sum::<f32>() * scale;
                    scores.push(s);
                    vals.push(v_sl.to_vec());
                }
                for j in 0..=t {
                    let k_sl = &kbf[(j * n_kvh + kvh) * hd..(j * n_kvh + kvh + 1) * hd];
                    let v_sl = &vbf[(j * n_kvh + kvh) * hd..(j * n_kvh + kvh + 1) * hd];
                    let s: f32 = q_sl.iter().zip(k_sl).map(|(a, b)| a * b).sum::<f32>() * scale;
                    scores.push(s);
                    vals.push(v_sl.iter().map(|v| v * v_scale).collect());
                }
                let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
                let denom: f32 = exps.iter().sum();
                for d in 0..hd {
                    let want: f32 = exps.iter().zip(&vals).map(|(e, v)| e * v[d]).sum::<f32>() / denom;
                    let g = got[(t * n_qh + qh) * hd + d];
                    assert!((g - want).abs() <= 2e-2, "t={t} qh={qh} d={d}: got {g} want {want}");
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn cuda_dflash_add_rmsnorm_matches_cpu() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let (m, hidden) = (6usize, 2048usize);
        let res = Tensor::from_vec(
            (0..m * hidden).map(|i| ((i as f32) * 0.013).sin()).collect::<Vec<f32>>(),
            (m, hidden),
            &device,
        )?
        .to_dtype(DType::BF16)?;
        let delta = Tensor::from_vec(
            (0..m * hidden).map(|i| ((i as f32) * 0.019).cos()).collect::<Vec<f32>>(),
            (m, hidden),
            &device,
        )?
        .to_dtype(DType::BF16)?;
        let w = Tensor::from_vec(
            (0..hidden).map(|i| 0.5 + ((i as f32) * 0.05).sin() * 0.2).collect::<Vec<f32>>(),
            (hidden,),
            &device,
        )?
        .to_dtype(DType::BF16)?;
        let (res_out, norm_out) = dflash_add_rmsnorm(&res, Some(&delta), &w, 1e-6)?;
        let ref_res = (&res + &delta)?;
        let ref_norm = candle_nn::ops::rms_norm(&ref_res, &w, 1e-6)?;
        let d_res: f32 = (&res_out.to_dtype(DType::F32)? - &ref_res.to_dtype(DType::F32)?)?
            .abs()?
            .max_all()?
            .to_scalar()?;
        let d_norm: f32 = (&norm_out.to_dtype(DType::F32)? - &ref_norm.to_dtype(DType::F32)?)?
            .abs()?
            .max_all()?
            .to_scalar()?;
        assert!(d_res <= 1e-2, "dflash_add_rmsnorm res diff {d_res}");
        assert!(d_norm <= 2e-2, "dflash_add_rmsnorm norm diff {d_norm}");
        Ok(())
    }
}
