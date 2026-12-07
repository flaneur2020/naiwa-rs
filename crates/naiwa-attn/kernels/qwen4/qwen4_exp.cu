// Qwen4-Exp (Qwen3.8-Flash-Next) kernels: hyper-connections, hashed n-gram PLE
// and QSA sparse attention.
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>
#include <float.h>
#include <stdint.h>

#define Q4_PAD_SLOT 0xffffffffu
#define Q4_MAX_PLE_NGRAM 8
#define Q4_MAX_PLE_HEADS 64
#define Q4_MAX_CONV_STATE 16
#define Q4_QSA_MAX_INDEX_HEADS 8
#define Q4_QSA_HEAD_DIM 128
#define Q4_ATTN_HEAD_DIM 256
#define Q4_ATTN_WARPS 4
#define Q4_ATTN_MAX_HEADS_PER_WARP 4
#define Q4_ATTN_ITEMS 4

// The prompt attention kernel works on a 16-row tile (the GQA group is 12 heads, the mma is 16 rows)
// and stages its Q/K/V rows in shared memory with this stride: 256 dims plus 8 halves of padding so
// every row stays 16-byte aligned for the vector copies the staging does.
// Room for the padded head rows the MMA needs (the GQA group is 12, the tile is 16).
#define Q4_ATTN_MMA_ROWS 16
#define Q4_ATTN_QSTRIDE (Q4_ATTN_HEAD_DIM + 8)

// One 16x8x16 tile, f32 accumulate. A is 16 rows x 16 k (heads x dims), B is 16 k x 8 n (items x
// dims, i.e. column-major for the instruction's `.col`), C is 16 rows x 8 items.
template <typename T>
__device__ __forceinline__ void q4_mma16x8x16(float c[4], const unsigned int a[4],
                                              const unsigned int b[2]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if constexpr (std::is_same<T, __half>::value) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
  } else {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
  }
#else
  (void)c; (void)a; (void)b;
#endif
}

// Two T as one 32-bit register, low element first - the order a fragment expects.
template <typename T> __device__ __forceinline__ unsigned int q4_pack2t(T x, T y) {
  unsigned int lo = 0, hi = 0;
  memcpy(&lo, &x, 2);
  memcpy(&hi, &y, 2);
  return lo | (hi << 16);
}

template <typename T> __device__ __forceinline__ float q4_f(T v) {
  return (float)v;
}
template <typename T> __device__ __forceinline__ T q4_t(float v);
template <> __device__ __forceinline__ float q4_t<float>(float v) { return v; }
template <> __device__ __forceinline__ __half q4_t<__half>(float v) {
  return __float2half_rn(v);
}
template <>
__device__ __forceinline__ __nv_bfloat16 q4_t<__nv_bfloat16>(float v) {
  return __float2bfloat16_rn(v);
}

__device__ __forceinline__ float q4_sigmoid(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float q4_silu(float x) { return x * q4_sigmoid(x); }

__device__ __forceinline__ float q4_warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    v += __shfl_xor_sync(0xffffffff, v, o);
  }
  return v;
}

// All threads must call; blockDim.x must be a multiple of 32 and <= 1024.
__device__ __forceinline__ float q4_block_sum(float v, float *smem) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int warps = blockDim.x >> 5;
  v = q4_warp_sum(v);
  __syncthreads();
  if (lane == 0) {
    smem[warp] = v;
  }
  __syncthreads();
  v = threadIdx.x < warps ? smem[threadIdx.x] : 0.0f;
  if (warp == 0) {
    v = q4_warp_sum(v);
    if (lane == 0) {
      smem[0] = v;
    }
  }
  __syncthreads();
  return smem[0];
}

template <typename T> struct Q4Vec8 {
  T v[8];
};

template <typename T>
__device__ __forceinline__ void q4_load8(const T *__restrict__ p, float *out) {
  const Q4Vec8<T> vec = *reinterpret_cast<const Q4Vec8<T> *>(p);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    out[i] = q4_f(vec.v[i]);
  }
}

// Flattened token -> logical sequence mapping. A null tok_seq is the
// rectangular layout: every sequence has q_len consecutive new tokens (decode
// is q_len 1). tok_seq < 0 marks padding.
struct Q4Tokens {
  const int *tok_seq;
  const int *tok_local;
  const int *seq_start;
  const int *seq_len;
  int n_tokens;
  int n_seqs;
  int q_len;
};

__device__ __forceinline__ int q4_seq_of(const Q4Tokens &l, int t) {
  return l.tok_seq ? l.tok_seq[t] : t / l.q_len;
}
__device__ __forceinline__ int q4_local_of(const Q4Tokens &l, int t) {
  return l.tok_seq ? l.tok_local[t] : t % l.q_len;
}
__device__ __forceinline__ int q4_start_of(const Q4Tokens &l, int seq) {
  return l.seq_start ? l.seq_start[seq] : seq * l.q_len;
}
__device__ __forceinline__ int q4_len_of(const Q4Tokens &l, int seq) {
  return l.seq_len ? l.seq_len[seq] : l.q_len;
}

template <typename T>
static __global__ void
q4_hc_norm_kernel(const T *__restrict__ x, const float *__restrict__ weight,
                  T *__restrict__ out, int hc, int hidden, float eps) {
  __shared__ float smem[32];
  const size_t row = blockIdx.x;
  const int stream = row % hc;
  const T *xr = x + row * hidden;
  const float *wr = weight + (size_t)stream * hidden;
  T *orow = out + row * hidden;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
    const float v = q4_f(xr[i]);
    ss = fmaf(v, v, ss);
  }
  ss = q4_block_sum(ss, smem);
  const float inv = rsqrtf(ss / (float)hidden + eps);
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
    orow[i] = q4_t<T>(q4_f(xr[i]) * inv * wr[i]);
  }
}

template <typename T>
static __global__ void
q4_hc_mix_kernel(const T *__restrict__ xn, const T *__restrict__ gate,
                 T *__restrict__ out, size_t total, int hc, int hidden) {
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const size_t t = idx / hidden;
  const int i = idx - t * hidden;
  float acc = 0.0f;
  for (int c = 0; c < hc; ++c) {
    const size_t o = (t * hc + c) * hidden + i;
    acc = fmaf(q4_f(xn[o]), q4_sigmoid(q4_f(gate[o])), acc);
  }
  out[idx] = q4_t<T>(acc / (float)hc);
}

struct alignas(16) Q4BlockQ8 {
  int qs[8];
  float d;
  float _pad[3];
};

// res_out[t, c] = res[t, c] + block_out[t] * 2 * sigmoid(inject[t, c] / hc);
// when next_weight is set, xn_out is the grouped RMSNorm of res_out for the
// next mixer, and when q8_out is also set, writes pre-quantized Q4BlockQ8 blocks
// directly from warp registers (saving a separate quantize launch).
template <typename T>
static __global__ void
q4_hc_combine_kernel(const T *__restrict__ res, const T *__restrict__ block_out,
                     const T *__restrict__ inject, T *__restrict__ res_out,
                     const float *__restrict__ next_weight,
                     T *__restrict__ xn_out, Q4BlockQ8 *__restrict__ q8_out,
                     int hc, int hidden, float eps) {
  __shared__ float smem[32];
  const size_t row = blockIdx.x;
  const size_t t = row / hc;
  const int stream = row - t * hc;
  const float w = 2.0f * q4_sigmoid(q4_f(inject[row]) / (float)hc);
  const T *rr = res + row * hidden;
  const T *br = block_out + t * hidden;
  T *orow = res_out + row * hidden;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
    const T v = q4_t<T>(fmaf(q4_f(br[i]), w, q4_f(rr[i])));
    orow[i] = v;
    const float vf = q4_f(v);
    ss = fmaf(vf, vf, ss);
  }
  if (next_weight == nullptr) {
    return;
  }
  ss = q4_block_sum(ss, smem);
  const float inv = rsqrtf(ss / (float)hidden + eps);
  const float *wr = next_weight + (size_t)stream * hidden;
  T *xr = xn_out + row * hidden;
  if (q8_out != nullptr && (hidden & 31) == 0 && (blockDim.x & 31) == 0) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    const int nb_row = hidden >> 5;
    Q4BlockQ8 *qrow = q8_out + row * nb_row;
    for (int blk = warp; blk < nb_row; blk += warps) {
      const int i = (blk << 5) + lane;
      const float val = q4_f(orow[i]) * inv * wr[i];
      xr[i] = q4_t<T>(val);
      float amax = fabsf(val);
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, o));
      }
      const float d = amax / 127.0f;
      const int q = (amax > 0.0f) ? __float2int_rn(val * (127.0f / amax)) : 0;
      reinterpret_cast<int8_t *>(qrow[blk].qs)[lane] = (int8_t)q;
      if (lane == 0) {
        qrow[blk].d = d;
      }
    }
    return;
  }
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
    xr[i] = q4_t<T>(q4_f(orow[i]) * inv * wr[i]);
  }
}

// Fused MoE gated residual add + HC combine (+ optional next-mixer grouped RMSNorm & Q8 quant).
// Computes `block_out = T(routed + shared * sigmoid(gate[t]))` in registers and folds it straight
// into `res + block_out * 2 * sigmoid(inject / hc)`, eliminating 40 kernel launches + BF16 allocs!
template <typename T, typename RoutedT>
static __global__ void q4_gated_add_hc_combine_kernel(
    const T *__restrict__ res,
    const RoutedT *__restrict__ routed,
    const T *__restrict__ shared,
    const T *__restrict__ gate,
    const T *__restrict__ inject,
    T *__restrict__ res_out,
    const float *__restrict__ next_weight,
    T *__restrict__ xn_out,
    Q4BlockQ8 *__restrict__ q8_out,
    int hc, int hidden, float eps) {
  __shared__ float smem[32];
  const size_t row = blockIdx.x;
  const size_t t = row / hc;
  const int stream = row - t * hc;
  const float w = 2.0f * q4_sigmoid(q4_f(inject[row]) / (float)hc);
  const float g = q4_sigmoid(q4_f(gate[t]));
  const T *rr = res + row * hidden;
  const RoutedT *rtr = routed + t * hidden;
  const T *shr = shared + t * hidden;
  T *orow = res_out + row * hidden;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
    const T b_val = q4_t<T>(fmaf(q4_f(shr[i]), g, q4_f(rtr[i])));
    const T v = q4_t<T>(fmaf(q4_f(b_val), w, q4_f(rr[i])));
    orow[i] = v;
    const float vf = q4_f(v);
    ss = fmaf(vf, vf, ss);
  }
  if (next_weight == nullptr) {
    return;
  }
  ss = q4_block_sum(ss, smem);
  const float inv = rsqrtf(ss / (float)hidden + eps);
  const float *wr = next_weight + (size_t)stream * hidden;
  T *xr = xn_out + row * hidden;
  if (q8_out != nullptr && (hidden & 31) == 0 && (blockDim.x & 31) == 0) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    const int nb_row = hidden >> 5;
    Q4BlockQ8 *qrow = q8_out + row * nb_row;
    for (int blk = warp; blk < nb_row; blk += warps) {
      const int i = (blk << 5) + lane;
      const float val = q4_f(orow[i]) * inv * wr[i];
      xr[i] = q4_t<T>(val);
      float amax = fabsf(val);
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, o));
      }
      const float d = amax / 127.0f;
      const int q = (amax > 0.0f) ? __float2int_rn(val * (127.0f / amax)) : 0;
      reinterpret_cast<int8_t *>(qrow[blk].qs)[lane] = (int8_t)q;
      if (lane == 0) {
        qrow[blk].d = d;
      }
    }
    return;
  }
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
    xr[i] = q4_t<T>(q4_f(orow[i]) * inv * wr[i]);
  }
}

struct Q4PleHashParams {
  unsigned long long multipliers[Q4_MAX_PLE_NGRAM];
  unsigned long long vocab_sizes[Q4_MAX_PLE_HEADS];
  unsigned long long offsets[Q4_MAX_PLE_HEADS];
  int ngram_size;
  int heads_per_ngram;
  int num_heads;
  unsigned int eos;
};

// hist_pool rows hold the last `hist_len` token ids of each sequence, oldest
// first, stored as id + 1 so a zeroed slot reads as "no token" (EOS).
static __global__ void q4_ple_hash_kernel(const unsigned int *__restrict__ tokens,
                                   Q4Tokens l,
                                   const float *__restrict__ hist_pool,
                                   const unsigned int *__restrict__ slots,
                                   int hist_len, Q4PleHashParams p,
                                   long long *__restrict__ rows_out) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= l.n_tokens) {
    return;
  }
  long long *out = rows_out + (size_t)t * p.num_heads;
  const int seq = q4_seq_of(l, t);
  if (seq < 0) {
    for (int h = 0; h < p.num_heads; ++h) {
      out[h] = (long long)p.offsets[h];
    }
    return;
  }
  const int local = q4_local_of(l, t);
  const unsigned int slot = slots[seq];
  unsigned long long ctx[Q4_MAX_PLE_NGRAM];
  ctx[0] = tokens[t];
  bool cut = false;
  for (int s = 1; s < p.ngram_size; ++s) {
    const int j = local - s;
    bool none = false;
    unsigned int tok = p.eos;
    if (j >= 0) {
      tok = tokens[t - s];
    } else {
      const int h = hist_len + j;
      if (h < 0 || slot == Q4_PAD_SLOT) {
        none = true;
      } else {
        const float stored = hist_pool[(size_t)slot * hist_len + h];
        if (stored <= 0.0f) {
          none = true;
        } else {
          tok = (unsigned int)stored - 1u;
        }
      }
    }
    cut = cut || none || tok == p.eos;
    ctx[s] = cut ? p.eos : tok;
  }
  for (int n = 2; n <= p.ngram_size; ++n) {
    unsigned long long mixed = ctx[0] * p.multipliers[0];
    for (int j = 1; j < n; ++j) {
      mixed ^= ctx[j] * p.multipliers[j];
    }
    const int base = (n - 2) * p.heads_per_ngram;
    for (int g = 0; g < p.heads_per_ngram; ++g) {
      const int h = base + g;
      out[h] = (long long)(mixed % p.vocab_sizes[h] + p.offsets[h]);
    }
  }
}

// New history = last hist_len tokens of (history ++ this chunk), per sequence.
static __global__ void
q4_ple_hist_update_kernel(const unsigned int *__restrict__ tokens, Q4Tokens l,
                          float *__restrict__ hist_pool,
                          const unsigned int *__restrict__ slots,
                          int hist_len) {
  const int seq = blockIdx.x * blockDim.x + threadIdx.x;
  if (seq >= l.n_seqs) {
    return;
  }
  const unsigned int slot = slots[seq];
  if (slot == Q4_PAD_SLOT) {
    return;
  }
  const int start = q4_start_of(l, seq);
  const int len = q4_len_of(l, seq);
  float *h = hist_pool + (size_t)slot * hist_len;
  float next[Q4_MAX_PLE_NGRAM];
  for (int i = 0; i < hist_len; ++i) {
    const int e = len + i;
    next[i] = e < hist_len ? h[e] : (float)tokens[start + e - hist_len] + 1.0f;
  }
  for (int i = 0; i < hist_len; ++i) {
    h[i] = next[i];
  }
}

// One warp per (token, head): copy a 16-bit row of the n-gram table. The shards
// may be host memory the GPU reads through ATS/HMM.
static __global__ void
q4_ple_gather_kernel(const long long *__restrict__ rows, int n_lookups,
                     const unsigned long long *__restrict__ shard_ptrs,
                     const long long *__restrict__ shard_starts, int n_shards,
                     int head_dim, unsigned short *__restrict__ out) {
  const int lookup = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (lookup >= n_lookups) {
    return;
  }
  const long long r = rows[lookup];
  int lo = 0;
  int hi = n_shards - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (shard_starts[mid] <= r) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  const unsigned short *src =
      reinterpret_cast<const unsigned short *>(shard_ptrs[lo]) +
      (size_t)(r - shard_starts[lo]) * head_dim;
  unsigned short *dst = out + (size_t)lookup * head_dim;
  for (int i = lane; i < head_dim; i += 32) {
    dst[i] = src[i];
  }
}

// Gather from the device-resident quantized table. Q8/Q4: per row, symmetric
// int8 or offset-8 nibbles with one f16 scale per Q4_PLE_GROUP values in
// `scales`. IQ4_NL: ggml block_iq4_nl rows (f16 scale + 16 nibble bytes per
// Q4_PLE_GROUP values, low nibbles first) straight from a GGUF; `scales` unused.
#define Q4_PLE_GROUP 32
#define Q4_PLE_FMT_Q8 0
#define Q4_PLE_FMT_Q4 1
#define Q4_PLE_FMT_IQ4_NL 2
#define Q4_IQ4_NL_BLOCK_BYTES 18
__constant__ signed char q4_kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
static __global__ void
q4_ple_gather_quant_kernel(const long long *__restrict__ rows, int n_lookups,
                           const unsigned char *__restrict__ data,
                           const __half *__restrict__ scales, int head_dim,
                           int format, __nv_bfloat16 *__restrict__ out) {
  const int lookup = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (lookup >= n_lookups) {
    return;
  }
  const size_t r = (size_t)rows[lookup];
  const int groups = head_dim / Q4_PLE_GROUP;
  __nv_bfloat16 *dst = out + (size_t)lookup * head_dim;
  if (format == Q4_PLE_FMT_IQ4_NL) {
    const unsigned char *src =
        data + r * (size_t)groups * Q4_IQ4_NL_BLOCK_BYTES;
    for (int i = lane; i < head_dim; i += 32) {
      const unsigned char *blk =
          src + (size_t)(i / Q4_PLE_GROUP) * Q4_IQ4_NL_BLOCK_BYTES;
      const int j = i % Q4_PLE_GROUP;
      const unsigned char byte = blk[2 + (j & 15)];
      const int idx = j < 16 ? (byte & 15) : (byte >> 4);
      const float d = __half2float(*reinterpret_cast<const __half *>(blk));
      dst[i] = __float2bfloat16_rn(d * (float)q4_kvalues_iq4nl[idx]);
    }
    return;
  }
  const int bits = format == Q4_PLE_FMT_Q8 ? 8 : 4;
  const size_t row_bytes = (size_t)head_dim * bits / 8;
  const unsigned char *src = data + r * row_bytes;
  const __half *sc = scales + r * groups;
  for (int i = lane; i < head_dim; i += 32) {
    int q;
    if (bits == 8) {
      q = (int)(signed char)src[i];
    } else {
      const unsigned char byte = src[i >> 1];
      q = (int)((i & 1) ? (byte >> 4) : (byte & 15)) - 8;
    }
    dst[i] = __float2bfloat16_rn((float)q * __half2float(sc[i / Q4_PLE_GROUP]));
  }
}

// Per token: gate each hyper-connection stream by the normalized key/query dot
// product, scale the shared value, and RMS-normalize the gated value for the
// conv. One block per token.
template <typename T>
static __global__ void
q4_ple_gate_kernel(const T *__restrict__ key,
                   const T *__restrict__ hidden_states,
                   const T *__restrict__ value, const float *__restrict__ w_key,
                   const float *__restrict__ w_query,
                   const float *__restrict__ w_conv, T *__restrict__ gated_out,
                   T *__restrict__ normed_out, int hc, int hidden, float eps) {
  __shared__ float smem[32];
  __shared__ float stats[3 * 8 + 1];
  const size_t t = blockIdx.x;
  const T *kr = key + t * hc * hidden;
  const T *hr = hidden_states + t * hc * hidden;
  const T *vr = value + t * hidden;
  float vv = 0.0f;
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
    const float v = q4_f(vr[i]);
    vv = fmaf(v, v, vv);
  }
  vv = q4_block_sum(vv, smem);
  if (threadIdx.x == 0) {
    stats[3 * 8] = vv;
  }
  for (int c = 0; c < hc; ++c) {
    float kk = 0.0f, qq = 0.0f, kq = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
      const size_t o = (size_t)c * hidden + i;
      const float k = q4_f(kr[o]);
      const float q = q4_f(hr[o]);
      kk = fmaf(k, k, kk);
      qq = fmaf(q, q, qq);
      kq = fmaf(k * w_key[o], q * w_query[o], kq);
    }
    kk = q4_block_sum(kk, smem);
    qq = q4_block_sum(qq, smem);
    kq = q4_block_sum(kq, smem);
    if (threadIdx.x == 0) {
      stats[3 * c] = kk;
      stats[3 * c + 1] = qq;
      stats[3 * c + 2] = kq;
    }
  }
  __syncthreads();
  const float mean_vv = stats[3 * 8] / (float)hidden;
  for (int c = 0; c < hc; ++c) {
    const float inv_k = rsqrtf(stats[3 * c] / (float)hidden + eps);
    const float inv_q = rsqrtf(stats[3 * c + 1] / (float)hidden + eps);
    const float g = stats[3 * c + 2] * inv_k * inv_q * rsqrtf((float)hidden);
    const float mag = sqrtf(fmaxf(fabsf(g), 1e-6f));
    const float sig = q4_sigmoid(g > 0.0f ? mag : (g < 0.0f ? -mag : 0.0f));
    const float inv_g = rsqrtf(sig * sig * mean_vv + eps);
    T *gr = gated_out + (t * hc + c) * hidden;
    T *nr = normed_out + (t * hc + c) * hidden;
    const float *wc = w_conv + (size_t)c * hidden;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
      const float gv = sig * q4_f(vr[i]);
      gr[i] = q4_t<T>(gv);
      nr[i] = q4_t<T>(gv * inv_g * wc[i]);
    }
  }
}

// out = residual + gated + silu(dilated causal depthwise conv(normed)); history
// before the chunk comes from the pooled conv state `[slot, channels,
// state_len]` (oldest first).
template <typename T>
static __global__ void
q4_ple_conv_kernel(const T *__restrict__ normed, const T *__restrict__ gated,
                   const T *__restrict__ residual, const T *__restrict__ weight,
                   const T *__restrict__ state_pool,
                   const unsigned int *__restrict__ slots, T *__restrict__ out,
                   Q4Tokens l, int channels, int kernel_size, int dilation,
                   int state_len) {
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (size_t)l.n_tokens * channels) {
    return;
  }
  const int t = idx / channels;
  const int c = idx - (size_t)t * channels;
  const int seq = q4_seq_of(l, t);
  if (seq < 0) {
    out[idx] = residual[idx];
    return;
  }
  const int local = q4_local_of(l, t);
  const unsigned int slot = slots[seq];
  const bool is_tree = (((unsigned int)dilation) & 0x80000000u) != 0u;
  const int eff_dilation = dilation & 0xff;
  const unsigned int tree_parents = (((unsigned int)dilation) >> 8) & 0xffu;
  float acc = 0.0f;
  for (int k = 0; k < kernel_size; ++k) {
    const int back = (kernel_size - 1 - k) * eff_dilation;
    float x = 0.0f;
    if (is_tree && l.n_seqs == 1 && local < 4) {
      int cur = local;
      int rem = back;
      while (rem > 0 && cur > 0) {
        cur = (int)((tree_parents >> (2 * cur)) & 3u);
        --rem;
      }
      if (rem == 0) {
        x = q4_f(normed[(size_t)cur * channels + c]);
      } else if (slot != Q4_PAD_SLOT && state_len - rem >= 0) {
        x = q4_f(state_pool[((size_t)slot * channels + c) * state_len +
                            state_len - rem]);
      }
    } else {
      const int j = local - back;
      if (j >= 0) {
        x = q4_f(normed[(size_t)(t - (local - j)) * channels + c]);
      } else if (slot != Q4_PAD_SLOT && state_len + j >= 0) {
        x = q4_f(state_pool[((size_t)slot * channels + c) * state_len +
                            state_len + j]);
      }
    }
    acc = fmaf(q4_f(weight[(size_t)c * kernel_size + k]), x, acc);
  }
  out[idx] = q4_t<T>(q4_f(residual[idx]) + q4_f(gated[idx]) + q4_silu(acc));
}

template <typename T>
static __global__ void
q4_ple_conv_state_update_kernel(const T *__restrict__ normed,
                                T *__restrict__ state_pool,
                                const unsigned int *__restrict__ slots,
                                Q4Tokens l, int channels, int state_len) {
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (size_t)l.n_seqs * channels) {
    return;
  }
  const int seq = idx / channels;
  const int c = idx - (size_t)seq * channels;
  const unsigned int slot = slots[seq];
  if (slot == Q4_PAD_SLOT) {
    return;
  }
  const int start = q4_start_of(l, seq);
  const int len = q4_len_of(l, seq);
  T *s = state_pool + ((size_t)slot * channels + c) * state_len;
  float next[Q4_MAX_CONV_STATE];
  for (int i = 0; i < state_len; ++i) {
    const int e = len + i;
    next[i] =
        e < state_len
            ? q4_f(s[e])
            : q4_f(normed[(size_t)(start + e - state_len) * channels + c]);
  }
  for (int i = 0; i < state_len; ++i) {
    s[i] = q4_t<T>(next[i]);
  }
}

// QSA aux cache rows are [raw indexer key | cos | sin] per token slot; once a
// block completes, its first token's key becomes the pooled, rotated block key.

struct Q4Paged {
  const int *block_tables;
  const unsigned int *kv_lens;
  int max_blocks_per_seq;
  int block_size;
};

__device__ __forceinline__ long long q4_slot(const Q4Paged &pg, int seq,
                                             int pos) {
  const int blk = pg.block_tables[(size_t)seq * pg.max_blocks_per_seq +
                                  pos / pg.block_size];
  return (long long)blk * pg.block_size + pos % pg.block_size;
}

// Absolute kv position of flattened token t, or -1 for padding.
__device__ __forceinline__ int q4_pos_of(const Q4Tokens &l, const Q4Paged &pg,
                                         int t, int &seq) {
  seq = q4_seq_of(l, t);
  if (seq < 0) {
    return -1;
  }
  return (int)pg.kv_lens[seq] - q4_len_of(l, seq) + q4_local_of(l, t);
}

template <typename T>
static __global__ void q4_qsa_aux_write_kernel(
    const T *__restrict__ raw_key, const T *__restrict__ cos,
    const T *__restrict__ sin, const long long *__restrict__ slot_mapping,
    T *__restrict__ aux, int n_tokens, int key_dim, int half_rot, int aux_dim) {
  const int t = blockIdx.x;
  if (t >= n_tokens) {
    return;
  }
  const long long slot = slot_mapping[t];
  if (slot < 0) {
    return;
  }
  T *dst = aux + slot * aux_dim;
  for (int i = threadIdx.x; i < key_dim; i += blockDim.x) {
    dst[i] = raw_key[(size_t)t * key_dim + i];
  }
  for (int i = threadIdx.x; i < half_rot; i += blockDim.x) {
    dst[key_dim + i] = cos[(size_t)t * half_rot + i];
    dst[key_dim + half_rot + i] = sin[(size_t)t * half_rot + i];
  }
}

// One warp per token; the token that completes a block writes the block key.
// key_dim must be 128.
template <typename T>
static __global__ void
q4_qsa_finalize_kernel(const T *__restrict__ aux, T *__restrict__ block_keys,
                       Q4Tokens l, Q4Paged pg,
                       const float *__restrict__ norm_weight, int ratio,
                       int half_rot, int aux_dim, float eps) {
  const int t = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (t >= l.n_tokens) {
    return;
  }
  int seq;
  const int pos = q4_pos_of(l, pg, t, seq);
  if (pos < 0 || (pos + 1) % ratio != 0) {
    return;
  }
  const int start = pos + 1 - ratio;
  float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int m = 0; m < ratio; ++m) {
    const T *src = aux + q4_slot(pg, seq, start + m) * aux_dim;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      v[i] += q4_f(src[lane * 4 + i]);
    }
  }
  float ss = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    // HF pools in f32 and rounds to the checkpoint dtype before the norm
    v[i] = q4_f(q4_t<T>(v[i] / (float)ratio));
    ss = fmaf(v[i], v[i], ss);
  }
  ss = q4_warp_sum(ss);
  const float inv = rsqrtf(ss / (float)Q4_QSA_HEAD_DIM + eps);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[i] = q4_f(q4_t<T>(v[i] * inv * norm_weight[lane * 4 + i]));
  }
  const T *cs = aux + q4_slot(pg, seq, start) * aux_dim + Q4_QSA_HEAD_DIM;
  // Keep raw keys intact when speculative rollback reopens a completed block.
  T *dst = block_keys + q4_slot(pg, seq, start) / ratio * Q4_QSA_HEAD_DIM;
  const T *sn = cs + half_rot;
  float out[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    out[i] = v[i];
  }
  // rotate_half partner is half_rot dims away
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int d = lane * 4 + i;
    const float partner = __shfl_sync(
        0xffffffff, v[i],
        d < half_rot ? lane + half_rot / 4 : (lane - half_rot / 4) & 31);
    if (d < half_rot) {
      out[i] = v[i] * q4_f(cs[d]) - partner * q4_f(sn[d]);
    } else if (d < 2 * half_rot) {
      out[i] = v[i] * q4_f(cs[d - half_rot]) + partner * q4_f(sn[d - half_rot]);
    }
  }
  __syncwarp();
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    dst[lane * 4 + i] = q4_t<T>(out[i]);
  }
}

// scores[t, j] = sum_h relu(q[t, h] . block_key[j]) / sqrt(d) for rows with
// more complete blocks than the budget selects; other rows are skipped.
template <typename T>
static __global__ void
q4_qsa_score_kernel(const T *__restrict__ q, const T *__restrict__ block_keys,
                    Q4Tokens l, Q4Paged pg, float *__restrict__ scores,
                    int score_stride, int n_heads, int ratio, int topk,
                    int key_dim) {
  __shared__ float qs[Q4_QSA_MAX_INDEX_HEADS * Q4_QSA_HEAD_DIM];
  const int t = blockIdx.y;
  int seq;
  const int pos = q4_pos_of(l, pg, t, seq);
  const int nb = pos < 0 ? 0 : (pos + 1) / ratio;
  if (nb <= topk || (int)(blockIdx.x * blockDim.x) >= nb) {
    return;
  }
  for (int i = threadIdx.x; i < n_heads * Q4_QSA_HEAD_DIM; i += blockDim.x) {
    qs[i] = q4_f(q[(size_t)t * n_heads * Q4_QSA_HEAD_DIM + i]);
  }
  __syncthreads();
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= nb) {
    return;
  }
  const T *key = block_keys + q4_slot(pg, seq, j * ratio) / ratio * key_dim;
  float dots[Q4_QSA_MAX_INDEX_HEADS];
#pragma unroll
  for (int h = 0; h < Q4_QSA_MAX_INDEX_HEADS; ++h) {
    dots[h] = 0.0f;
  }
  for (int d = 0; d < Q4_QSA_HEAD_DIM; d += 8) {
    float k[8];
    q4_load8(key + d, k);
#pragma unroll
    for (int h = 0; h < Q4_QSA_MAX_INDEX_HEADS; ++h) {
      if (h < n_heads) {
        const float *qh = qs + h * Q4_QSA_HEAD_DIM + d;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          dots[h] = fmaf(qh[i], k[i], dots[h]);
        }
      }
    }
  }
  float total = 0.0f;
#pragma unroll
  for (int h = 0; h < Q4_QSA_MAX_INDEX_HEADS; ++h) {
    if (h < n_heads) {
      total += fmaxf(dots[h], 0.0f);
    }
  }
  scores[(size_t)t * score_stride + j] = total * rsqrtf((float)Q4_QSA_HEAD_DIM);
}

__device__ __forceinline__ unsigned int q4_ordered(float v) {
  if (v != v) {
    return 0u;
  }
  const unsigned int bits = __float_as_uint(v);
  return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

// Per query row: the indices of the topk largest scores among the first nb
// complete blocks (all of them when nb <= topk). Radix select over the
// order-preserving float bits.
static __global__ void q4_qsa_topk_kernel(const float *__restrict__ scores,
                                   int score_stride, Q4Tokens l, Q4Paged pg,
                                   int ratio, int topk,
                                   int *__restrict__ selected,
                                   int *__restrict__ n_selected) {
  __shared__ unsigned int hist[256];
  __shared__ unsigned int s_prefix, s_mask, s_remaining;
  __shared__ unsigned int s_gt, s_eq;
  const int t = blockIdx.x;
  int seq;
  const int pos = q4_pos_of(l, pg, t, seq);
  const int nb = pos < 0 ? 0 : (pos + 1) / ratio;
  int *out = selected + (size_t)t * topk;
  if (nb <= topk) {
    for (int i = threadIdx.x; i < nb; i += blockDim.x) {
      out[i] = i;
    }
    if (threadIdx.x == 0) {
      n_selected[t] = nb;
    }
    return;
  }
  const float *row = scores + (size_t)t * score_stride;
  if (threadIdx.x == 0) {
    s_prefix = 0u;
    s_mask = 0u;
    s_remaining = topk;
  }
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
      hist[i] = 0u;
    }
    __syncthreads();
    const unsigned int prefix = s_prefix;
    const unsigned int mask = s_mask;
    for (int j = threadIdx.x; j < nb; j += blockDim.x) {
      const unsigned int key = q4_ordered(row[j]);
      if ((key & mask) == prefix) {
        atomicAdd(&hist[(key >> shift) & 255u], 1u);
      }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      unsigned int remaining = s_remaining;
      unsigned int above = 0u;
      int digit = 255;
      for (; digit > 0; --digit) {
        if (above + hist[digit] >= remaining) {
          break;
        }
        above += hist[digit];
      }
      s_remaining = remaining - above;
      s_prefix = prefix | ((unsigned int)digit << shift);
      s_mask = mask | (255u << shift);
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    s_gt = 0u;
    s_eq = 0u;
  }
  __syncthreads();
  const unsigned int threshold = s_prefix;
  const unsigned int want_eq = s_remaining;
  const unsigned int n_gt = topk - want_eq;
  for (int j = threadIdx.x; j < nb; j += blockDim.x) {
    const unsigned int key = q4_ordered(row[j]);
    if (key > threshold) {
      out[atomicAdd(&s_gt, 1u)] = j;
    } else if (key == threshold) {
      const unsigned int e = atomicAdd(&s_eq, 1u);
      if (e < want_eq) {
        out[n_gt + e] = j;
      }
    }
  }
  if (threadIdx.x == 0) {
    n_selected[t] = topk;
  }
}

// Sparse GQA attention of each query over its selected blocks plus the
// incomplete tail. Grid: (tokens, kv_heads, splits); each split covers a
// contiguous chunk of the token's item list and writes partial (max, sum, acc)
// when splits > 1. Head dim is fixed at 256: each lane owns 8 dims.
// flashinfer_layout: K and V are [blocks, kv_heads, block_size, 256]; otherwise
// K is [blocks, kv_heads, 256/8, block_size, 8] and V is [blocks, kv_heads,
// 256, block_size].
template <typename T>
static __global__ void __launch_bounds__(Q4_ATTN_WARPS * 32) q4_qsa_attention_kernel(
    const T *__restrict__ q, const T *__restrict__ k_cache,
    const T *__restrict__ v_cache, Q4Tokens l, Q4Paged pg,
    const int *__restrict__ selected, const int *__restrict__ n_selected,
    int topk, int ratio, int n_q_heads, int n_kv_heads, int items_per_split,
    float scale, int flashinfer_layout, T *__restrict__ out,
    float *__restrict__ part_acc, float *__restrict__ part_ml) {
  const int t = blockIdx.x;
  const int g = blockIdx.y;
  const int split = blockIdx.z;
  const int splits = gridDim.z;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int group = n_q_heads / n_kv_heads;

  int seq;
  const int pos = q4_pos_of(l, pg, t, seq);
  int n_block_items = 0;
  int n_items = 0;
  int tail_start = 0;
  if (pos >= 0) {
    if (selected != nullptr) {
      const int nb = (pos + 1) / ratio;
      n_block_items = n_selected[t] * ratio;
      tail_start = nb * ratio;
      n_items = n_block_items + (pos + 1 - tail_start);
    } else {
      n_block_items = 0;
      tail_start = 0;
      n_items = pos + 1;
    }
  }
  const int begin = split * items_per_split;
  const int end = min(n_items, begin + items_per_split);

  float qv[Q4_ATTN_MAX_HEADS_PER_WARP][8];
  float acc[Q4_ATTN_MAX_HEADS_PER_WARP][8];
  float m[Q4_ATTN_MAX_HEADS_PER_WARP];
  float s[Q4_ATTN_MAX_HEADS_PER_WARP];
  int n_heads_here = 0;
#pragma unroll
  for (int hh = 0; hh < Q4_ATTN_MAX_HEADS_PER_WARP; ++hh) {
    const int h = warp + hh * Q4_ATTN_WARPS;
    m[hh] = -FLT_MAX;
    s[hh] = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc[hh][i] = 0.0f;
      qv[hh][i] = 0.0f;
    }
    if (h < group) {
      n_heads_here = hh + 1;
      const int qh = g * group + h;
      q4_load8(q + ((size_t)t * n_q_heads + qh) * Q4_ATTN_HEAD_DIM + lane * 8,
               qv[hh]);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        qv[hh][i] *= scale;
      }
    }
  }

  __shared__ uint4 sm_k[Q4_ATTN_ITEMS][Q4_ATTN_HEAD_DIM / 8];
  __shared__ uint2 sm_v[Q4_ATTN_HEAD_DIM];
  const int tid = threadIdx.x;

  const size_t head_stride_fi = (size_t)pg.block_size * Q4_ATTN_HEAD_DIM;
  for (int it0 = begin; it0 < end; it0 += Q4_ATTN_ITEMS) {
    float kf[Q4_ATTN_ITEMS][8];
    float vf[Q4_ATTN_ITEMS][8];
    const bool fast_qsa4 = !flashinfer_layout && (sizeof(T) == 2) &&
                           (ratio == Q4_ATTN_ITEMS) &&
                           ((pg.block_size & 3) == 0) &&
                           ((it0 & 3) == 0) &&
                           (it0 + Q4_ATTN_ITEMS <= n_block_items);
    if (fast_qsa4) {
      const int p0 = selected[(size_t)t * topk + (it0 >> 2)] * Q4_ATTN_ITEMS;
      const int blk = pg.block_tables[(size_t)seq * pg.max_blocks_per_seq +
                                      p0 / pg.block_size];
      const int off0 = p0 % pg.block_size;
      const size_t head_base = (size_t)blk * n_kv_heads + g;

      // Cooperative load across all 128 threads (4 warps):
      // K: 128 x 16B coalesced uint4 loads (4 consecutive off0..off0+3 = 64B line).
      const int d_grp = tid >> 2;
      const int j_k = tid & 3;
      const T *k_src =
          k_cache +
          (head_base * (Q4_ATTN_HEAD_DIM / 8) + d_grp) * pg.block_size * 8 +
          (size_t)(off0 + j_k) * 8;
      sm_k[j_k][d_grp] = *reinterpret_cast<const uint4 *>(k_src);

      // V: 256 x 8B coalesced uint2 loads along contiguous off0..off0+3 (16x fewer loads!).
      const size_t v_base =
          head_base * Q4_ATTN_HEAD_DIM * pg.block_size + off0;
      sm_v[tid] = *reinterpret_cast<const uint2 *>(
          v_cache + v_base + (size_t)tid * pg.block_size);
      sm_v[tid + 128] = *reinterpret_cast<const uint2 *>(
          v_cache + v_base + (size_t)(tid + 128) * pg.block_size);
      __syncthreads();

#pragma unroll
      for (int j = 0; j < Q4_ATTN_ITEMS; ++j) {
        q4_load8(reinterpret_cast<const T *>(&sm_k[j][lane]), kf[j]);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const uint2 v4 = sm_v[lane * 8 + i];
        const T *vp4 = reinterpret_cast<const T *>(&v4);
        vf[0][i] = q4_f(vp4[0]);
        vf[1][i] = q4_f(vp4[1]);
        vf[2][i] = q4_f(vp4[2]);
        vf[3][i] = q4_f(vp4[3]);
      }
      __syncthreads();
    } else {
      // Resolve and load a batch of items up front so the dependent loads overlap
      const T *kp[Q4_ATTN_ITEMS];
      const T *vp[Q4_ATTN_ITEMS];
#pragma unroll
      for (int j = 0; j < Q4_ATTN_ITEMS; ++j) {
        const int it = min(it0 + j, end - 1);
        int p;
        if (it < n_block_items) {
          p = selected[(size_t)t * topk + it / ratio] * ratio + it % ratio;
        } else {
          p = tail_start + (it - n_block_items);
        }
        const int blk = pg.block_tables[(size_t)seq * pg.max_blocks_per_seq +
                                        p / pg.block_size];
        const int off = p % pg.block_size;
        const size_t head_base = (size_t)blk * n_kv_heads + g;
        if (flashinfer_layout) {
          const size_t base = head_base * head_stride_fi +
                              (size_t)off * Q4_ATTN_HEAD_DIM + lane * 8;
          kp[j] = k_cache + base;
          vp[j] = v_cache + base;
        } else {
          kp[j] =
              k_cache +
              (head_base * (Q4_ATTN_HEAD_DIM / 8) + lane) * pg.block_size * 8 +
              (size_t)off * 8;
          vp[j] = v_cache +
                  (head_base * Q4_ATTN_HEAD_DIM + lane * 8) * pg.block_size +
                  off;
        }
      }
#pragma unroll
      for (int j = 0; j < Q4_ATTN_ITEMS; ++j) {
        q4_load8(kp[j], kf[j]);
        if (flashinfer_layout) {
          q4_load8(vp[j], vf[j]);
        } else {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            vf[j][i] = q4_f(vp[j][(size_t)i * pg.block_size]);
          }
        }
      }
    }
#pragma unroll
    for (int hh = 0; hh < Q4_ATTN_MAX_HEADS_PER_WARP; ++hh) {
      if (hh < n_heads_here) {
        float dot[Q4_ATTN_ITEMS];
#pragma unroll
        for (int j = 0; j < Q4_ATTN_ITEMS; ++j) {
          dot[j] = 0.0f;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            dot[j] = fmaf(qv[hh][i], kf[j][i], dot[j]);
          }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
          for (int j = 0; j < Q4_ATTN_ITEMS; ++j) {
            dot[j] += __shfl_xor_sync(0xffffffff, dot[j], o);
          }
        }
        float m_new = m[hh];
#pragma unroll
        for (int j = 0; j < Q4_ATTN_ITEMS; ++j) {
          if (it0 + j < end) {
            m_new = fmaxf(m_new, dot[j]);
          }
        }
        const float corr = __expf(m[hh] - m_new);
        float psum = 0.0f;
        float pj[Q4_ATTN_ITEMS];
#pragma unroll
        for (int j = 0; j < Q4_ATTN_ITEMS; ++j) {
          pj[j] = it0 + j < end ? __expf(dot[j] - m_new) : 0.0f;
          psum += pj[j];
        }
        s[hh] = s[hh] * corr + psum;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          float a = acc[hh][i] * corr;
#pragma unroll
          for (int j = 0; j < Q4_ATTN_ITEMS; ++j) {
            a = fmaf(pj[j], vf[j][i], a);
          }
          acc[hh][i] = a;
        }
        m[hh] = m_new;
      }
    }
  }

#pragma unroll
  for (int hh = 0; hh < Q4_ATTN_MAX_HEADS_PER_WARP; ++hh) {
    if (hh >= n_heads_here) {
      continue;
    }
    const int qh = g * (n_q_heads / n_kv_heads) + warp + hh * Q4_ATTN_WARPS;
    if (splits == 1) {
      const float inv = s[hh] > 0.0f ? 1.0f / s[hh] : 0.0f;
      T *o = out + ((size_t)t * n_q_heads + qh) * Q4_ATTN_HEAD_DIM + lane * 8;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        o[i] = q4_t<T>(acc[hh][i] * inv);
      }
    } else {
      const size_t row = ((size_t)t * n_q_heads + qh) * splits + split;
      float *a = part_acc + row * Q4_ATTN_HEAD_DIM + lane * 8;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        a[i] = acc[hh][i];
      }
      if (lane == 0) {
        part_ml[row * 2] = m[hh];
        part_ml[row * 2 + 1] = s[hh];
      }
    }
  }
}

template <typename T>
static __global__ void
q4_qsa_attention_reduce_kernel(const float *__restrict__ part_acc,
                               const float *__restrict__ part_ml, int splits,
                               T *__restrict__ out) {
  const size_t row = blockIdx.x;
  const int d = threadIdx.x;
  float m = -FLT_MAX;
  for (int sp = 0; sp < splits; ++sp) {
    const float ms = part_ml[(row * splits + sp) * 2];
    if (part_ml[(row * splits + sp) * 2 + 1] > 0.0f) {
      m = fmaxf(m, ms);
    }
  }
  float total = 0.0f;
  float acc = 0.0f;
  for (int sp = 0; sp < splits; ++sp) {
    const float ss = part_ml[(row * splits + sp) * 2 + 1];
    if (ss <= 0.0f) {
      continue;
    }
    const float w = __expf(part_ml[(row * splits + sp) * 2] - m);
    total = fmaf(ss, w, total);
    acc = fmaf(part_acc[(row * splits + sp) * Q4_ATTN_HEAD_DIM + d], w, acc);
  }
  out[row * Q4_ATTN_HEAD_DIM + d] = q4_t<T>(total > 0.0f ? acc / total : 0.0f);
}

// Launcher dtype codes: 0 = f16, 1 = bf16, 2 = f32.

#define Q4_DISPATCH(dtype, ...)                                                \
  do {                                                                         \
    if ((dtype) == 0) {                                                        \
      using scalar_t = __half;                                                 \
      __VA_ARGS__;                                                             \
    } else if ((dtype) == 1) {                                                 \
      using scalar_t = __nv_bfloat16;                                          \
      __VA_ARGS__;                                                             \
    } else {                                                                   \
      using scalar_t = float;                                                  \
      __VA_ARGS__;                                                             \
    }                                                                          \
  } while (0)

#define Q4_DISPATCH_HALF(dtype, ...)                                           \
  do {                                                                         \
    if ((dtype) == 0) {                                                        \
      using scalar_t = __half;                                                 \
      __VA_ARGS__;                                                             \
    } else {                                                                   \
      using scalar_t = __nv_bfloat16;                                          \
      __VA_ARGS__;                                                             \
    }                                                                          \
  } while (0)

static inline int q4_row_threads(int hidden) {
  int threads = 32;
  while (threads < 512 && threads * 4 < hidden) {
    threads <<= 1;
  }
  return threads;
}

extern "C" void naiwa_qwen4_hc_norm(const void *x, const float *weight, void *out,
                              int rows, int hc, int hidden, float eps,
                              int dtype, int64_t stream) {
  if (rows == 0) {
    return;
  }
  const cudaStream_t s = (cudaStream_t)stream;
  Q4_DISPATCH(dtype, q4_hc_norm_kernel<scalar_t>
              <<<rows, q4_row_threads(hidden), 0, s>>>((const scalar_t *)x,
                                                       weight, (scalar_t *)out,
                                                       hc, hidden, eps));
}

extern "C" void naiwa_qwen4_hc_mix(const void *xn, const void *gate, void *out,
                             int tokens, int hc, int hidden, int dtype,
                             int64_t stream) {
  const size_t total = (size_t)tokens * hidden;
  if (total == 0) {
    return;
  }
  const cudaStream_t s = (cudaStream_t)stream;
  const int threads = 256;
  const unsigned int blocks = (total + threads - 1) / threads;
  Q4_DISPATCH(dtype, q4_hc_mix_kernel<scalar_t><<<blocks, threads, 0, s>>>(
                         (const scalar_t *)xn, (const scalar_t *)gate,
                         (scalar_t *)out, total, hc, hidden));
}

extern "C" void naiwa_qwen4_gated_add_hc_combine(
    const void *res, const void *routed, const void *shared, const void *gate,
    const void *inject, void *res_out, const float *next_weight, void *xn_out,
    void *q8_out, int rows, int hc, int hidden, float eps, int dtype,
    int routed_is_f32, int64_t stream) {
  if (rows == 0) {
    return;
  }
  const cudaStream_t s = (cudaStream_t)stream;
  const int threads = q4_row_threads(hidden);
  if (routed_is_f32) {
    if (dtype == 0) {
      q4_gated_add_hc_combine_kernel<__half, float><<<rows, threads, 0, s>>>(
          (const __half *)res, (const float *)routed, (const __half *)shared,
          (const __half *)gate, (const __half *)inject, (__half *)res_out,
          next_weight, (__half *)xn_out, (Q4BlockQ8 *)q8_out, hc, hidden, eps);
    } else if (dtype == 1) {
      q4_gated_add_hc_combine_kernel<__nv_bfloat16, float><<<rows, threads, 0, s>>>(
          (const __nv_bfloat16 *)res, (const float *)routed,
          (const __nv_bfloat16 *)shared, (const __nv_bfloat16 *)gate,
          (const __nv_bfloat16 *)inject, (__nv_bfloat16 *)res_out, next_weight,
          (__nv_bfloat16 *)xn_out, (Q4BlockQ8 *)q8_out, hc, hidden, eps);
    } else {
      q4_gated_add_hc_combine_kernel<float, float><<<rows, threads, 0, s>>>(
          (const float *)res, (const float *)routed, (const float *)shared,
          (const float *)gate, (const float *)inject, (float *)res_out,
          next_weight, (float *)xn_out, (Q4BlockQ8 *)q8_out, hc, hidden, eps);
    }
  } else {
    if (dtype == 0) {
      q4_gated_add_hc_combine_kernel<__half, __half><<<rows, threads, 0, s>>>(
          (const __half *)res, (const __half *)routed, (const __half *)shared,
          (const __half *)gate, (const __half *)inject, (__half *)res_out,
          next_weight, (__half *)xn_out, (Q4BlockQ8 *)q8_out, hc, hidden, eps);
    } else if (dtype == 1) {
      q4_gated_add_hc_combine_kernel<__nv_bfloat16, __nv_bfloat16><<<rows, threads, 0, s>>>(
          (const __nv_bfloat16 *)res, (const __nv_bfloat16 *)routed,
          (const __nv_bfloat16 *)shared, (const __nv_bfloat16 *)gate,
          (const __nv_bfloat16 *)inject, (__nv_bfloat16 *)res_out, next_weight,
          (__nv_bfloat16 *)xn_out, (Q4BlockQ8 *)q8_out, hc, hidden, eps);
    } else {
      q4_gated_add_hc_combine_kernel<float, float><<<rows, threads, 0, s>>>(
          (const float *)res, (const float *)routed, (const float *)shared,
          (const float *)gate, (const float *)inject, (float *)res_out,
          next_weight, (float *)xn_out, (Q4BlockQ8 *)q8_out, hc, hidden, eps);
    }
  }
}

extern "C" void naiwa_qwen4_hc_combine(const void *res, const void *block_out,
                                 const void *inject, void *res_out,
                                 const float *next_weight, void *xn_out,
                                 void *q8_out, int rows, int hc, int hidden,
                                 float eps, int dtype, int64_t stream) {
  if (rows == 0) {
    return;
  }
  const cudaStream_t s = (cudaStream_t)stream;
  Q4_DISPATCH(dtype, q4_hc_combine_kernel<scalar_t>
              <<<rows, q4_row_threads(hidden), 0, s>>>(
                  (const scalar_t *)res, (const scalar_t *)block_out,
                  (const scalar_t *)inject, (scalar_t *)res_out, next_weight,
                  (scalar_t *)xn_out, (Q4BlockQ8 *)q8_out, hc, hidden, eps));
}

extern "C" void naiwa_qwen4_ple_hash(const unsigned int *tokens, Q4Tokens layout,
                               const float *hist_pool,
                               const unsigned int *slots, int hist_len,
                               const Q4PleHashParams *params,
                               long long *rows_out, int64_t stream) {
  if (layout.n_tokens == 0) {
    return;
  }
  const cudaStream_t s = (cudaStream_t)stream;
  const int threads = 128;
  q4_ple_hash_kernel<<<(layout.n_tokens + threads - 1) / threads, threads, 0,
                       s>>>(tokens, layout, hist_pool, slots, hist_len, *params,
                            rows_out);
}

extern "C" void naiwa_qwen4_ple_hist_update(const unsigned int *tokens,
                                      Q4Tokens layout, float *hist_pool,
                                      const unsigned int *slots, int hist_len,
                                      int64_t stream) {
  if (layout.n_seqs == 0) {
    return;
  }
  const cudaStream_t s = (cudaStream_t)stream;
  q4_ple_hist_update_kernel<<<(layout.n_seqs + 63) / 64, 64, 0, s>>>(
      tokens, layout, hist_pool, slots, hist_len);
}

extern "C" void naiwa_qwen4_ple_gather(const long long *rows, int n_lookups,
                                 const unsigned long long *shard_ptrs,
                                 const long long *shard_starts, int n_shards,
                                 int head_dim, void *out, int64_t stream) {
  if (n_lookups == 0) {
    return;
  }
  const cudaStream_t s = (cudaStream_t)stream;
  const int warps = 8;
  q4_ple_gather_kernel<<<(n_lookups + warps - 1) / warps, warps * 32, 0, s>>>(
      rows, n_lookups, shard_ptrs, shard_starts, n_shards, head_dim,
      (unsigned short *)out);
}

extern "C" void naiwa_qwen4_ple_gather_quant(const long long *rows, int n_lookups,
                                       const unsigned char *data,
                                       const void *scales, int head_dim,
                                       int format, void *out, int64_t stream) {
  if (n_lookups == 0) {
    return;
  }
  const cudaStream_t s = (cudaStream_t)stream;
  const int warps = 8;
  q4_ple_gather_quant_kernel<<<(n_lookups + warps - 1) / warps, warps * 32, 0,
                               s>>>(rows, n_lookups, data,
                                    (const __half *)scales, head_dim, format,
                                    (__nv_bfloat16 *)out);
}

extern "C" void naiwa_qwen4_ple_gate(const void *key, const void *hidden_states,
                               const void *value, const float *w_key,
                               const float *w_query, const float *w_conv,
                               void *gated_out, void *normed_out, int tokens,
                               int hc, int hidden, float eps, int dtype,
                               int64_t stream) {
  if (tokens == 0) {
    return;
  }
  const cudaStream_t s = (cudaStream_t)stream;
  Q4_DISPATCH(dtype, q4_ple_gate_kernel<scalar_t><<<tokens, 512, 0, s>>>(
                         (const scalar_t *)key, (const scalar_t *)hidden_states,
                         (const scalar_t *)value, w_key, w_query, w_conv,
                         (scalar_t *)gated_out, (scalar_t *)normed_out, hc,
                         hidden, eps));
}

extern "C" void naiwa_qwen4_ple_conv(const void *normed, const void *gated,
                               const void *residual, const void *weight,
                               void *state_pool, const unsigned int *slots,
                               void *out, Q4Tokens layout, int channels,
                               int kernel_size, int dilation, int state_len,
                               int dtype, int64_t stream) {
  if (layout.n_tokens == 0) {
    return;
  }
  const cudaStream_t s = (cudaStream_t)stream;
  const int threads = 256;
  const size_t total = (size_t)layout.n_tokens * channels;
  const unsigned int blocks = (total + threads - 1) / threads;
  const size_t state_total = (size_t)layout.n_seqs * channels;
  const unsigned int state_blocks = (state_total + threads - 1) / threads;
  Q4_DISPATCH(dtype, {
    q4_ple_conv_kernel<scalar_t><<<blocks, threads, 0, s>>>(
        (const scalar_t *)normed, (const scalar_t *)gated,
        (const scalar_t *)residual, (const scalar_t *)weight,
        (const scalar_t *)state_pool, slots, (scalar_t *)out, layout, channels,
        kernel_size, dilation, state_len);
    q4_ple_conv_state_update_kernel<scalar_t><<<state_blocks, threads, 0, s>>>(
        (const scalar_t *)normed, (scalar_t *)state_pool, slots, layout,
        channels, state_len);
  });
}

extern "C" void naiwa_qwen4_qsa_aux_write(const void *raw_key, const void *cos,
                                    const void *sin,
                                    const long long *slot_mapping, void *aux,
                                    int n_tokens, int key_dim, int half_rot,
                                    int aux_dim, int dtype, int64_t stream) {
  if (n_tokens == 0) {
    return;
  }
  const cudaStream_t s = (cudaStream_t)stream;
  Q4_DISPATCH_HALF(dtype,
                   q4_qsa_aux_write_kernel<scalar_t><<<n_tokens, 128, 0, s>>>(
                       (const scalar_t *)raw_key, (const scalar_t *)cos,
                       (const scalar_t *)sin, slot_mapping, (scalar_t *)aux,
                       n_tokens, key_dim, half_rot, aux_dim));
}

extern "C" void naiwa_qwen4_qsa_finalize(const void *aux, void *block_keys,
                                   Q4Tokens layout, Q4Paged paged,
                                   const float *norm_weight, int ratio,
                                   int half_rot, int aux_dim, float eps,
                                   int dtype, int64_t stream) {
  if (layout.n_tokens == 0) {
    return;
  }
  const cudaStream_t s = (cudaStream_t)stream;
  const int warps = 8;
  Q4_DISPATCH_HALF(
      dtype, q4_qsa_finalize_kernel<scalar_t>
      <<<(layout.n_tokens + warps - 1) / warps, warps * 32, 0, s>>>(
          (const scalar_t *)aux, (scalar_t *)block_keys, layout, paged,
          norm_weight, ratio, half_rot, aux_dim, eps));
}

extern "C" void naiwa_qwen4_qsa_select(const void *q, const void *block_keys,
                                 Q4Tokens layout, Q4Paged paged, float *scores,
                                 int score_stride, int n_heads, int ratio,
                                 int topk, int key_dim, int *selected,
                                 int *n_selected, int dtype, int64_t stream) {
  if (layout.n_tokens == 0) {
    return;
  }
  const cudaStream_t s = (cudaStream_t)stream;
  if (score_stride > topk) {
    const int threads = 128;
    const dim3 grid((score_stride + threads - 1) / threads, layout.n_tokens);
    Q4_DISPATCH_HALF(
        dtype, q4_qsa_score_kernel<scalar_t><<<grid, threads, 0, s>>>(
                   (const scalar_t *)q, (const scalar_t *)block_keys, layout,
                   paged, scores, score_stride, n_heads, ratio, topk, key_dim));
  }
  q4_qsa_topk_kernel<<<layout.n_tokens, 1024, 0, s>>>(
      scores, score_stride, layout, paged, ratio, topk, selected, n_selected);
}

// ---------------------------------------------------------------------------------------------------
// Prompt attention with the whole tile on tensor cores (M33 §20.9).
//
// The naive port in §20.8 was correct and 56% slower, and the accounting of why is the design brief
// here: it filled 4 of the tile's 8 item columns, re-staged K into shared memory every 4 items, and
// built fragments with per-element reads. This kernel does the opposite on all three counts:
//
//   * batches of 16 items - two 8-column n-tiles for the scores, and exactly the k the value phase
//     wants, so nothing is padding;
//   * K and V staged once per batch for the whole block (they are the same for every warp: same kv
//     head, same items), which also removes the 4x redundant KV read the scalar kernel does;
//   * Q staged once per token, and the score fragments handed to the value phase **without** going
//     through shared memory at all: the mma C layout (row g, g+8 x columns 2t, 2t+1) is exactly the
//     A layout the next mma reads (rows g, g+8 x columns 2t, 2t+1 and 2t+8, 2t+9), so p never leaves
//     the registers only the *value* half needs a dimension split - each warp owns HEAD_DIM/4 of the
//     output dims, which is what keeps the accumulator inside the register budget.
//
// That split is also why the softmax needs no cross-warp communication: every warp computes the same
// scores for the same items, so every warp derives the same row max, row sum and rescale factor, and
// each rescales its own quarter of the accumulator. The only block-wide barrier per batch guards the
// staged K/V buffers.
//
// Only used when `splits == 1` (the prompt shape); the split-K path keeps the scalar kernel.
// ---------------------------------------------------------------------------------------------------
#define Q4_ATTN_ITEMS_TILE 16
#define Q4_ATTN_DIMS_PER_WARP (Q4_ATTN_HEAD_DIM / Q4_ATTN_WARPS)
#define Q4_ATTN_MMA_SMEM                                                       \
  ((Q4_ATTN_MMA_ROWS + 2 * Q4_ATTN_ITEMS_TILE) * Q4_ATTN_QSTRIDE * 2)

// Whether to run the tile kernel at all. A one-word read of the environment per launch.
//
// **On by default since M35 §23**, and the reason is a measurement rather than a preference: on a 3 405-token cold
// prompt the tile kernel takes `q4_qsa_attention` from 512.7 ms to 185.5 ms (153 launches either way) and the whole
// kernel timeline from 2.30 s to 2.07 s, against strata's last capture of 1.97 s - so it moves this engine from +17% to
// +5% on the one number that does not depend on the host's memory pressure. Part of that 327 ms comes back as
// `doorbell_wait_copy` (129 -> 236 ms): the GPU stops waiting on attention and starts waiting on the CPU experts, which
// is the next thing to attack and is untouched by this switch.
//
// It does change the arithmetic order (see the header above), so the byte-exact oracle arm no longer matches its
// reference unless it is taken with `NAIWA_QSA_MMA_KERNEL=0` - the rule this repo adopted for exactly this case (worklog
// §20.8: an arithmetic reordering cannot pass a byte-identical gate, so it is gated by an equal-value probe plus the
// text prefix). `NAIWA_QSA_MMA_KERNEL=0` is the scalar arm, bit-for-bit what shipped before.
static bool q4_qsa_tile_enabled() {
  const char *e = getenv("NAIWA_QSA_MMA_KERNEL");
  if (e == nullptr) {
    return true;
  }
  return !(e[0] == '0' || e[0] == 'n' || e[0] == 'N' || e[0] == 'f' || e[0] == 'F');
}

static bool q4_qsa_tile_supported() {
  int major = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0) != cudaSuccess) {
    return false;
  }
  return major >= 8;
}

template <typename T>
static __global__ void __launch_bounds__(Q4_ATTN_WARPS * 32) q4_qsa_attention_tile_kernel(
    const T *__restrict__ q, const T *__restrict__ k_cache,
    const T *__restrict__ v_cache, Q4Tokens l, Q4Paged pg,
    const int *__restrict__ selected, const int *__restrict__ n_selected,
    int topk, int ratio, int n_q_heads, int n_kv_heads, float scale,
    int flashinfer_layout, T *__restrict__ out) {
  constexpr int ST = Q4_ATTN_QSTRIDE;
  constexpr int HW = Q4_ATTN_HEAD_DIM / 8;      // 16-byte vectors per row
  constexpr int NT = Q4_ATTN_DIMS_PER_WARP / 8; // value n-tiles per warp

  extern __shared__ __align__(16) char q4_tile_smem[];
  T *qs = reinterpret_cast<T *>(q4_tile_smem);            // [16][256] unscaled Q
  T *ks = qs + Q4_ATTN_MMA_ROWS * ST;                     // [16][256] K of this batch
  T *vs = ks + Q4_ATTN_ITEMS_TILE * ST;                   // [16][256] V of this batch

  const int t = blockIdx.x, gh = blockIdx.y;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int group = n_q_heads / n_kv_heads;
  // Fragment rows gr and gr+8, columns 2tc and 2tc+1 (the C, A and B layouts all agree on this).
  const int gr = lane >> 2, tc = lane & 3;

  int seq;
  const int pos = q4_pos_of(l, pg, t, seq);
  int n_block_items = 0, n_items = 0, tail_start = 0;
  if (pos >= 0) {
    if (selected != nullptr) {
      const int nb = (pos + 1) / ratio;
      n_block_items = n_selected[t] * ratio;
      tail_start = nb * ratio;
      n_items = n_block_items + (pos + 1 - tail_start);
    } else {
      n_block_items = 0;
      tail_start = 0;
      n_items = pos + 1;
    }
  }

  // Q, once per token. Staged **unscaled** so the f32 scale is applied to the score rather than
  // rounded into a bf16 operand; rows past the group stay zero and are simply never written out.
  for (int v = threadIdx.x; v < Q4_ATTN_MMA_ROWS * HW; v += blockDim.x) {
    const int row = v / HW, off = (v - row * HW) * 8;
    uint4 val = make_uint4(0u, 0u, 0u, 0u);
    if (row < group) {
      const size_t src =
          ((size_t)t * n_q_heads + gh * group + row) * Q4_ATTN_HEAD_DIM + off;
      val = *reinterpret_cast<const uint4 *>(q + src);
    }
    *reinterpret_cast<uint4 *>(qs + row * ST + off) = val;
  }

  // This warp's quarter of the output: 16 rows x Q4_ATTN_DIMS_PER_WARP dims, in NT n-tiles.
  float acc[NT][4];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[nt][i] = 0.0f;
  }
  float mrow[2] = {-INFINITY, -INFINITY}; // rows gr, gr+8
  float srow[2] = {0.0f, 0.0f};

  const size_t head_stride_fi = (size_t)pg.block_size * Q4_ATTN_HEAD_DIM;
  __syncthreads(); // Q is read by every warp, written by every warp

  for (int it0 = 0; it0 < n_items; it0 += Q4_ATTN_ITEMS_TILE) {
    // ---- stage this batch's K and V, once for the block ----
    for (int v = threadIdx.x; v < Q4_ATTN_ITEMS_TILE * HW; v += blockDim.x) {
      const int j = v / HW, off = (v - j * HW) * 8;
      const int it = min(it0 + j, n_items - 1);
      int p;
      if (it < n_block_items) {
        p = selected[(size_t)t * topk + it / ratio] * ratio + it % ratio;
      } else {
        p = tail_start + (it - n_block_items);
      }
      const int blk = pg.block_tables[(size_t)seq * pg.max_blocks_per_seq +
                                      p / pg.block_size];
      const int off_item = p % pg.block_size;
      const size_t head_base = (size_t)blk * n_kv_heads + gh;
      T *kd = ks + j * ST + off;
      T *vd = vs + j * ST + off;
      if (flashinfer_layout) {
        const size_t base =
            head_base * head_stride_fi + (size_t)off_item * Q4_ATTN_HEAD_DIM + off;
        *reinterpret_cast<uint4 *>(kd) =
            *reinterpret_cast<const uint4 *>(k_cache + base);
        *reinterpret_cast<uint4 *>(vd) =
            *reinterpret_cast<const uint4 *>(v_cache + base);
      } else {
        const T *kp = k_cache +
                      (head_base * (Q4_ATTN_HEAD_DIM / 8) + (off / 8)) *
                          pg.block_size * 8 +
                      (size_t)off_item * 8;
        const T *vp = v_cache +
                      (head_base * Q4_ATTN_HEAD_DIM + off) * pg.block_size +
                      off_item;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          kd[i] = kp[i];
          vd[i] = vp[(size_t)i * pg.block_size];
        }
      }
    }
    __syncthreads();

    // ---- scores: A = Q (16 heads x 256 dims), B = K (256 dims x 16 items) ----
    float c[2][4];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
      for (int i = 0; i < 4; ++i) c[nt][i] = 0.0f;
    }
    for (int base = 0; base < Q4_ATTN_HEAD_DIM; base += 16) {
      const int col = base + tc * 2;
      unsigned int a[4];
      a[0] = q4_pack2t<T>(qs[gr * ST + col], qs[gr * ST + col + 1]);
      a[1] = q4_pack2t<T>(qs[(gr + 8) * ST + col], qs[(gr + 8) * ST + col + 1]);
      a[2] = q4_pack2t<T>(qs[gr * ST + col + 8], qs[gr * ST + col + 9]);
      a[3] =
          q4_pack2t<T>(qs[(gr + 8) * ST + col + 8], qs[(gr + 8) * ST + col + 9]);
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const T *kb = ks + (nt * 8 + gr) * ST + col;
        unsigned int b[2];
        b[0] = q4_pack2t<T>(kb[0], kb[1]);
        b[1] = q4_pack2t<T>(kb[8], kb[9]);
        q4_mma16x8x16<T>(c[nt], a, b);
      }
    }

    // ---- online softmax, per row, inside the four lanes that share it ----
    // Scale and mask first: items past the end keep -inf, so their p is exactly zero and they
    // contribute nothing to the value phase.
    float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int j = nt * 8 + tc * 2 + (i & 1);
        c[nt][i] = (it0 + j < n_items) ? c[nt][i] * scale : -INFINITY;
        mx[i >> 1] = fmaxf(mx[i >> 1], c[nt][i]);
      }
    }
#pragma unroll
    for (int o = 1; o <= 2; o <<= 1) {
      mx[0] = fmaxf(mx[0], __shfl_xor_sync(0xffffffffu, mx[0], o));
      mx[1] = fmaxf(mx[1], __shfl_xor_sync(0xffffffffu, mx[1], o));
    }
    float corr[2], psum[2] = {0.0f, 0.0f};
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      // -inf stays -inf when a batch is all masked; exp(-inf - -inf) is NaN, so guard it.
      const float mn = fmaxf(mrow[r], mx[r]);
      corr[r] = (mrow[r] == -INFINITY) ? 0.0f : __expf(mrow[r] - mn);
      mrow[r] = mn;
    }
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int r = i >> 1;
        const float p = (c[nt][i] == -INFINITY) ? 0.0f : __expf(c[nt][i] - mrow[r]);
        c[nt][i] = p;
        psum[r] += p;
      }
    }
#pragma unroll
    for (int o = 1; o <= 2; o <<= 1) {
      psum[0] += __shfl_xor_sync(0xffffffffu, psum[0], o);
      psum[1] += __shfl_xor_sync(0xffffffffu, psum[1], o);
    }
    srow[0] = srow[0] * corr[0] + psum[0];
    srow[1] = srow[1] * corr[1] + psum[1];

    // ---- values: A = p, straight out of the score fragments (same layout), B = V ----
    // Clearing the accumulator's own rescale first, then accumulating, is the online-softmax
    // update: acc = acc * corr + p * V.
    unsigned int pa[4];
    pa[0] = q4_pack2t<T>(q4_t<T>(c[0][0]), q4_t<T>(c[0][1]));
    pa[1] = q4_pack2t<T>(q4_t<T>(c[0][2]), q4_t<T>(c[0][3]));
    pa[2] = q4_pack2t<T>(q4_t<T>(c[1][0]), q4_t<T>(c[1][1]));
    pa[3] = q4_pack2t<T>(q4_t<T>(c[1][2]), q4_t<T>(c[1][3]));
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int dim = warp * Q4_ATTN_DIMS_PER_WARP + nt * 8 + gr;
      unsigned int b[2];
      b[0] = q4_pack2t<T>(vs[(tc * 2) * ST + dim], vs[(tc * 2 + 1) * ST + dim]);
      b[1] = q4_pack2t<T>(vs[(tc * 2 + 8) * ST + dim],
                          vs[(tc * 2 + 9) * ST + dim]);
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[nt][i] *= corr[i >> 1];
      q4_mma16x8x16<T>(acc[nt], pa, b);
    }
    __syncthreads(); // the staged K/V are about to be overwritten
  }

  // ---- normalise and write out ----
  const int col0 = warp * Q4_ATTN_DIMS_PER_WARP + tc * 2;
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int row = gr + r * 8;
    if (row < group) {
      const float inv = srow[r] > 0.0f ? 1.0f / srow[r] : 0.0f;
      T *dst = out + ((size_t)t * n_q_heads + gh * group + row) * Q4_ATTN_HEAD_DIM +
               col0;
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        // Two adjacent dims are four bytes: one store, and a plain conversion at the end.
        const T pair[2] = {q4_t<T>(acc[nt][r * 2 + 0] * inv),
                           q4_t<T>(acc[nt][r * 2 + 1] * inv)};
        memcpy(dst + nt * 8, pair, 4);
      }
    }
  }
}

// Top-k over scores produced elsewhere (the cuTile scoring kernel).
extern "C" void naiwa_qwen4_qsa_topk(const float *scores, int score_stride,
                               Q4Tokens layout, Q4Paged paged, int ratio,
                               int topk, int *selected, int *n_selected,
                               int64_t stream) {
  if (layout.n_tokens == 0) {
    return;
  }
  q4_qsa_topk_kernel<<<layout.n_tokens, 1024, 0, (cudaStream_t)stream>>>(
      scores, score_stride, layout, paged, ratio, topk, selected, n_selected);
}

extern "C" void naiwa_qwen4_qsa_attention(
    const void *q, const void *k_cache, const void *v_cache, Q4Tokens layout,
    Q4Paged paged, const int *selected, const int *n_selected, int topk,
    int ratio, int n_q_heads, int n_kv_heads, int splits, int items_per_split,
    float scale, int flashinfer_layout, void *out, float *part_acc,
    float *part_ml, int dtype, int64_t stream) {
  if (layout.n_tokens == 0) {
    return;
  }
  const cudaStream_t s = (cudaStream_t)stream;
  // The tile kernel covers the prompt shape only: one split, one block per (token, kv head), the
  // group fitting the 16-row tile, and tensor cores to run it on.
  if (splits == 1 && n_q_heads / n_kv_heads <= Q4_ATTN_MMA_ROWS &&
      q4_qsa_tile_enabled() && q4_qsa_tile_supported()) {
    const dim3 tgrid(layout.n_tokens, n_kv_heads);
    Q4_DISPATCH_HALF(dtype, {
      q4_qsa_attention_tile_kernel<scalar_t>
          <<<tgrid, Q4_ATTN_WARPS * 32, Q4_ATTN_MMA_SMEM, s>>>(
              (const scalar_t *)q, (const scalar_t *)k_cache,
              (const scalar_t *)v_cache, layout, paged, selected, n_selected,
              topk, ratio, n_q_heads, n_kv_heads, scale, flashinfer_layout,
              (scalar_t *)out);
    });
    return;
  }
  const dim3 grid(layout.n_tokens, n_kv_heads, splits);
  Q4_DISPATCH_HALF(dtype, {
    q4_qsa_attention_kernel<scalar_t><<<grid, Q4_ATTN_WARPS * 32, 0, s>>>(
        (const scalar_t *)q, (const scalar_t *)k_cache,
        (const scalar_t *)v_cache, layout, paged, selected, n_selected, topk,
        ratio, n_q_heads, n_kv_heads, items_per_split, scale, flashinfer_layout,
        (scalar_t *)out, part_acc, part_ml);
    if (splits > 1) {
      q4_qsa_attention_reduce_kernel<scalar_t>
          <<<layout.n_tokens * n_q_heads, Q4_ATTN_HEAD_DIM, 0, s>>>(
              part_acc, part_ml, splits, (scalar_t *)out);
    }
  });
}

// ---------------------------------------------------------------------------------------------------
// Tensor-core primitives for the prompt path's attention (M33 §20.7).
//
// The scalar kernel spends the prompt's attention time on instruction issue, not on any one of its
// parts: five controlled experiments (worklog §20.6) could not move it by more than 13.6%, because
// one item costs 16 FMA a lane plus a five-step reduction, a max, an exp and a rescale. One
// `mma.sync.m16n8k16` is 2048 FMA in a single instruction - more than a whole item costs today.
//
// The risky part of that rewrite is not the loop structure, it is the fragment layout: get it wrong
// and the kernel still runs, just with quietly wrong numbers. So the primitive lives here with its
// own check (`qwen4_qsa_mma_check`), which computes the same 16x8 score tile two ways - this MMA and
// a plain per-element dot product - and prints the difference. `NAIWA_QSA_MMA_CHECK=1` runs it at
// startup.
// ---------------------------------------------------------------------------------------------------

namespace {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define Q4_HAS_MMA 1
#else
#define Q4_HAS_MMA 0
#endif

// D = A[16x16] * B[16x8] + C, bf16 inputs, f32 accumulate. A is row-major, B column-major (i.e. B is
// given k-major, which is what a [n][k] K tile is), C/D are f32.
__device__ __forceinline__ void q4_mma_m16n8k16_bf16(float c[4], const unsigned int a[4],
                                                     const unsigned int b[2]) {
#if Q4_HAS_MMA
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
  (void)c; (void)a; (void)b;
#endif
}

// Two bf16 as one 32-bit register, low half first (what the fragment expects).
__device__ __forceinline__ unsigned int q4_pack2(__nv_bfloat16 x, __nv_bfloat16 y) {
  __nv_bfloat162 h = __halves2bfloat162(x, y);
  return *reinterpret_cast<unsigned int *>(&h);
}

// One warp: scores[16][8] = Q[16][head_dim] * K[8][head_dim]^T, all head-dim steps accumulated.
//
// Fragment layouts, PTX ISA "mma.m16n8k16 with .f16/.bf16":
//   A: a0,a1 = (row g,   col 2t, 2t+1)     a2,a3 = (row g+8, col 2t, 2t+1)
//      a4,a5 = (row g,   col 2t+8, 2t+9)   a6,a7 = (row g+8, col 2t+8, 2t+9)
//   B: b0,b1 = (k 2t, 2t+1; col n=g)       b2,b3 = (k 2t+8, 2t+9; col n=g)
//   C: c0,c1 = (row g,   col 2t, 2t+1)     c2,c3 = (row g+8, col 2t, 2t+1)
// with g = lane >> 2 and t = lane & 3.
__device__ __forceinline__ void q4_qk_mma_warp(const __nv_bfloat16 *__restrict__ q,
                                               const __nv_bfloat16 *__restrict__ k, int head_dim,
                                               float *__restrict__ out /* [16][8] */) {
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int base = 0; base < head_dim; base += 16) {
    const int cA = base + t * 2;
    unsigned int a[4], b[2];
    a[0] = q4_pack2(q[(size_t)g * head_dim + cA], q[(size_t)g * head_dim + cA + 1]);
    a[1] = q4_pack2(q[(size_t)(g + 8) * head_dim + cA], q[(size_t)(g + 8) * head_dim + cA + 1]);
    a[2] = q4_pack2(q[(size_t)g * head_dim + cA + 8], q[(size_t)g * head_dim + cA + 9]);
    a[3] = q4_pack2(q[(size_t)(g + 8) * head_dim + cA + 8],
                    q[(size_t)(g + 8) * head_dim + cA + 9]);
    // The K tile is given as [n][k], i.e. row n = item, which is exactly the column-major B.
    b[0] = q4_pack2(k[(size_t)g * head_dim + cA], k[(size_t)g * head_dim + cA + 1]);
    b[1] = q4_pack2(k[(size_t)g * head_dim + cA + 8], k[(size_t)g * head_dim + cA + 9]);
    q4_mma_m16n8k16_bf16(c, a, b);
  }
  out[(size_t)g * 8 + t * 2 + 0] = c[0];
  out[(size_t)g * 8 + t * 2 + 1] = c[1];
  out[(size_t)(g + 8) * 8 + t * 2 + 0] = c[2];
  out[(size_t)(g + 8) * 8 + t * 2 + 1] = c[3];
}

// The reference: the same tile by plain per-element f32 dot products, one thread each.
static __global__ void q4_qk_ref_kernel(const __nv_bfloat16 *__restrict__ q,
                                 const __nv_bfloat16 *__restrict__ k, int head_dim,
                                 float *__restrict__ out) {
  const int r = threadIdx.x / 8, n = threadIdx.x % 8;
  float acc = 0.0f;
  for (int i = 0; i < head_dim; ++i) {
    acc = fmaf((float)q[(size_t)r * head_dim + i], (float)k[(size_t)n * head_dim + i], acc);
  }
  out[(size_t)r * 8 + n] = acc;
}

static __global__ void q4_qk_mma_kernel(const __nv_bfloat16 *__restrict__ q,
                                 const __nv_bfloat16 *__restrict__ k, int head_dim,
                                 float *__restrict__ out) {
  q4_qk_mma_warp(q, k, head_dim, out);
}

}  // namespace

// Returns 0 when the MMA and the reference agree, 1 otherwise. Prints the numbers either way.
extern "C" int naiwa_qwen4_qsa_mma_check(int head_dim) {
  const int rows = 16, items = 8;
  const size_t n_q = (size_t)rows * head_dim, n_k = (size_t)items * head_dim;
  __nv_bfloat16 *hq = (__nv_bfloat16 *)malloc(n_q * sizeof(__nv_bfloat16));
  __nv_bfloat16 *hk = (__nv_bfloat16 *)malloc(n_k * sizeof(__nv_bfloat16));
  float *href = (float *)malloc((size_t)rows * items * sizeof(float));
  float *hmma = (float *)malloc((size_t)rows * items * sizeof(float));
  if (!hq || !hk || !href || !hmma) {
    free(hq); free(hk); free(href); free(hmma);
    return 2;
  }
  // Exactly representable in bf16, so both paths see identical inputs and the only difference left
  // is the order the 256 products are summed in.
  for (int i = 0; i < rows; ++i)
    for (int d = 0; d < head_dim; ++d)
      hq[(size_t)i * head_dim + d] = __float2bfloat16((float)((i * 7 + d * 3) % 13 - 6) * 0.25f);
  for (int i = 0; i < items; ++i)
    for (int d = 0; d < head_dim; ++d)
      hk[(size_t)i * head_dim + d] = __float2bfloat16((float)((i * 5 + d * 11) % 17 - 8) * 0.125f);

  void *dq = nullptr, *dk = nullptr, *dref = nullptr, *dmma = nullptr;
  const int rc = (int)(cudaMalloc(&dq, n_q * sizeof(__nv_bfloat16)) ||
                       cudaMalloc(&dk, n_k * sizeof(__nv_bfloat16)) ||
                       cudaMalloc(&dref, (size_t)rows * items * sizeof(float)) ||
                       cudaMalloc(&dmma, (size_t)rows * items * sizeof(float)));
  if (rc) {
    fprintf(stderr, "QSA_MMA_CHECK: cudaMalloc failed\n");
    free(hq); free(hk); free(href); free(hmma);
    return 2;
  }
  cudaMemcpy(dq, hq, n_q * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
  cudaMemcpy(dk, hk, n_k * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
  q4_qk_ref_kernel<<<1, rows * items>>>((const __nv_bfloat16 *)dq, (const __nv_bfloat16 *)dk,
                                        head_dim, (float *)dref);
  q4_qk_mma_kernel<<<1, 32>>>((const __nv_bfloat16 *)dq, (const __nv_bfloat16 *)dk, head_dim,
                              (float *)dmma);
  const cudaError_t err = cudaDeviceSynchronize();
  if (err != cudaSuccess) {
    fprintf(stderr, "QSA_MMA_CHECK: kernel failed: %s\n", cudaGetErrorString(err));
    cudaFree(dq); cudaFree(dk); cudaFree(dref); cudaFree(dmma);
    free(hq); free(hk); free(href); free(hmma);
    return 2;
  }
  cudaMemcpy(href, dref, (size_t)rows * items * sizeof(float), cudaMemcpyDeviceToHost);
  cudaMemcpy(hmma, dmma, (size_t)rows * items * sizeof(float), cudaMemcpyDeviceToHost);
  double worst = 0.0, worst_rel = 0.0;
  int worst_r = 0, worst_n = 0;
  for (int r = 0; r < rows; ++r) {
    for (int n = 0; n < items; ++n) {
      const size_t i = (size_t)r * items + n;
      const double diff = fabs((double)hmma[i] - (double)href[i]);
      const double rel = diff / (fabs((double)href[i]) + 1e-6);
      if (diff > worst) { worst = diff; worst_rel = rel; worst_r = r; worst_n = n; }
    }
  }
  printf("QSA_MMA_CHECK head_dim=%d: worst |mma - ref| = %.6g (relative %.3g) at row %d item %d; "
         "ref[0][0] = %.6g, mma[0][0] = %.6g\n",
         head_dim, worst, worst_rel, worst_r, worst_n, (double)href[0], (double)hmma[0]);
  const int bad = worst > 1e-2 * (1.0 + fabs((double)href[(size_t)worst_r * items + worst_n]));
  // What the primitive is worth: the same kernel over many blocks, timed with events. Each block does
  // one 16x8 score tile of `head_dim` dims = 16 * 8 * head_dim * 2 flops.
  {
    const int blocks = 16384, iters = 8;
    cudaEvent_t t0, t1;
    cudaEventCreate(&t0);
    cudaEventCreate(&t1);
    for (int w = 0; w < 2; ++w) {  // one warm pass, then the timed one
      for (int i = 0; i < iters; ++i)
        q4_qk_mma_kernel<<<blocks, 32>>>((const __nv_bfloat16 *)dq, (const __nv_bfloat16 *)dk,
                                         head_dim, (float *)dmma);
    }
    cudaEventRecord(t0);
    for (int i = 0; i < iters; ++i)
      q4_qk_mma_kernel<<<blocks, 32>>>((const __nv_bfloat16 *)dq, (const __nv_bfloat16 *)dk,
                                       head_dim, (float *)dmma);
    cudaEventRecord(t1);
    cudaEventSynchronize(t1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, t0, t1);
    const double flops = (double)blocks * iters * 16.0 * 8.0 * (double)head_dim * 2.0;
    printf("QSA_MMA_CHECK throughput: %.2f TFLOP/s over %d tiles x %d iters (%.1f ms)\n",
           flops / (ms * 1e-3) / 1e12, blocks, iters, ms);
    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
  }
  cudaFree(dq); cudaFree(dk); cudaFree(dref); cudaFree(dmma);
  free(hq); free(hk); free(href); free(hmma);
  return bad;
}

// Fused MoE router softmax + top-k with deterministic ascending-index tie-breaking.
// Supports any n_experts <= 1024 and top_k <= 32, for F16 (dtype=0), BF16 (dtype=1), F32 (dtype=2).
template <typename T>
static __global__ void q4_router_softmax_topk_kernel(
    const T *__restrict__ logits,
    float *__restrict__ out_vals,
    unsigned int *__restrict__ out_ids,
    int n_experts,
    int top_k,
    int renormalize) {
  __shared__ float s_val[1024];
  __shared__ float s_red[32];
  __shared__ float s_best_v[8];
  __shared__ int s_best_i[8];

  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int warps = blockDim.x >> 5;
  const T *in = logits + (size_t)row * n_experts;

  // 1. Load row and find max
  float local_max = -FLT_MAX;
  for (int i = tid; i < n_experts; i += blockDim.x) {
    float v = q4_f(in[i]);
    s_val[i] = v;
    if (v > local_max) local_max = v;
  }
  for (int o = 16; o > 0; o >>= 1) {
    float other = __shfl_xor_sync(0xffffffff, local_max, o);
    if (other > local_max) local_max = other;
  }
  if (lane == 0) s_red[warp] = local_max;
  __syncthreads();
  if (warp == 0) {
    float v = (tid < warps) ? s_red[tid] : -FLT_MAX;
    for (int o = 16; o > 0; o >>= 1) {
      float other = __shfl_xor_sync(0xffffffff, v, o);
      if (other > v) v = other;
    }
    if (lane == 0) s_red[0] = v;
  }
  __syncthreads();
  const float row_max = s_red[0];

  // 2. Softmax denominator
  float local_sum = 0.0f;
  for (int i = tid; i < n_experts; i += blockDim.x) {
    float e = expf(s_val[i] - row_max);
    s_val[i] = e;
    local_sum += e;
  }
  const float denom = q4_block_sum(local_sum, s_red);
  const float inv_denom = 1.0f / denom;
  for (int i = tid; i < n_experts; i += blockDim.x) {
    s_val[i] *= inv_denom;
  }
  __syncthreads();

  // 3. Top-k passes with deterministic tie-breaking (smaller index wins on exact tie)
  float *ov = out_vals + (size_t)row * top_k;
  unsigned int *oi = out_ids + (size_t)row * top_k;
  float topk_sum = 0.0f;

  for (int r = 0; r < top_k; ++r) {
    float bv = -FLT_MAX;
    int bi = 0x7fffffff;
    for (int i = tid; i < n_experts; i += blockDim.x) {
      float v = s_val[i];
      if (v > bv || (v == bv && i < bi)) {
        bv = v;
        bi = i;
      }
    }
    for (int o = 16; o > 0; o >>= 1) {
      float ov2 = __shfl_xor_sync(0xffffffff, bv, o);
      int oi2 = __shfl_xor_sync(0xffffffff, bi, o);
      if (ov2 > bv || (ov2 == bv && oi2 < bi)) {
        bv = ov2;
        bi = oi2;
      }
    }
    if (lane == 0) {
      s_best_v[warp] = bv;
      s_best_i[warp] = bi;
    }
    __syncthreads();
    if (warp == 0) {
      float wv = (tid < warps) ? s_best_v[tid] : -FLT_MAX;
      int wi = (tid < warps) ? s_best_i[tid] : 0x7fffffff;
      for (int o = 16; o > 0; o >>= 1) {
        float ov2 = __shfl_xor_sync(0xffffffff, wv, o);
        int oi2 = __shfl_xor_sync(0xffffffff, wi, o);
        if (ov2 > wv || (ov2 == wv && oi2 < wi)) {
          wv = ov2;
          wi = oi2;
        }
      }
      if (lane == 0) {
        ov[r] = wv;
        oi[r] = (unsigned int)wi;
        s_val[wi] = -FLT_MAX;
        topk_sum += wv;
      }
    }
    __syncthreads();
  }

  if (renormalize && tid == 0 && topk_sum > 0.0f) {
    const float inv = 1.0f / topk_sum;
    for (int r = 0; r < top_k; ++r) {
      ov[r] *= inv;
    }
  }
}

extern "C" void naiwa_qwen4_router_softmax_topk(
    const void *logits,
    float *out_vals,
    unsigned int *out_ids,
    int n_tokens,
    int n_experts,
    int top_k,
    int renormalize,
    int dtype,
    int64_t stream) {
  if (n_tokens <= 0) return;
  const cudaStream_t s = (cudaStream_t)stream;
  const int threads = 256;
  if (dtype == 0) {
    q4_router_softmax_topk_kernel<__half><<<n_tokens, threads, 0, s>>>(
        (const __half *)logits, out_vals, out_ids, n_experts, top_k, renormalize);
  } else if (dtype == 1) {
    q4_router_softmax_topk_kernel<__nv_bfloat16><<<n_tokens, threads, 0, s>>>(
        (const __nv_bfloat16 *)logits, out_vals, out_ids, n_experts, top_k, renormalize);
  } else {
    q4_router_softmax_topk_kernel<float><<<n_tokens, threads, 0, s>>>(
        (const float *)logits, out_vals, out_ids, n_experts, top_k, renormalize);
  }
}

// ---------------------------------------------------------------------------
// Fused per-head RMSNorm + partial NeoX RoPE (supports strided head layout so
// Q can be read directly out of interleaved q_gate without narrow/transpose).
// ---------------------------------------------------------------------------
template <typename T>
static __global__ void q4_qk_norm_rope_kernel(
    const T *__restrict__ x,
    const T *__restrict__ weight,
    const T *__restrict__ cos_buf,
    const T *__restrict__ sin_buf,
    T *__restrict__ out,
    int n_tokens,
    int n_heads,
    int head_dim,
    int head_stride,
    int half_rot,
    float eps) {
  const int bh = blockIdx.x;
  const int t = bh / n_heads;
  const int h = bh - t * n_heads;
  if (t >= n_tokens) return;

  const int lane = threadIdx.x;
  const T *src = x + ((size_t)t * n_heads + h) * head_stride;
  T *dst = out + ((size_t)t * n_heads + h) * head_dim;

  __shared__ float s_norm[512];
  float sum_sq = 0.0f;
  for (int d = lane; d < head_dim; d += 32) {
    float v = q4_f(src[d]);
    s_norm[d] = v;
    sum_sq = __fmaf_rn(v, v, sum_sq);
  }
  for (int o = 16; o > 0; o >>= 1) {
    sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, o);
  }
  const float rstd = rsqrtf(sum_sq / (float)head_dim + eps);
  for (int d = lane; d < head_dim; d += 32) {
    s_norm[d] = s_norm[d] * rstd * q4_f(weight[d]);
  }
  __syncwarp();

  const T *c_row = cos_buf + (size_t)t * half_rot;
  const T *s_row = sin_buf + (size_t)t * half_rot;
  for (int i = lane; i < half_rot; i += 32) {
    float c = q4_f(c_row[i]);
    float s = q4_f(s_row[i]);
    float x1 = s_norm[i];
    float x2 = s_norm[i + half_rot];
    dst[i] = q4_t<T>(x1 * c - x2 * s);
    dst[i + half_rot] = q4_t<T>(x2 * c + x1 * s);
  }
  for (int d = 2 * half_rot + lane; d < head_dim; d += 32) {
    dst[d] = q4_t<T>(s_norm[d]);
  }
}

extern "C" void naiwa_qwen4_qk_norm_rope(
    const void *x,
    const void *weight,
    const void *cos_buf,
    const void *sin_buf,
    void *out,
    int n_tokens,
    int n_heads,
    int head_dim,
    int head_stride,
    int half_rot,
    float eps,
    int dtype,
    int64_t stream) {
  const int blocks = n_tokens * n_heads;
  if (blocks <= 0) return;
  const cudaStream_t s = (cudaStream_t)stream;
  if (dtype == 0) {
    q4_qk_norm_rope_kernel<__half><<<blocks, 32, 0, s>>>(
        (const __half *)x, (const __half *)weight, (const __half *)cos_buf,
        (const __half *)sin_buf, (__half *)out, n_tokens, n_heads, head_dim,
        head_stride, half_rot, eps);
  } else {
    q4_qk_norm_rope_kernel<__nv_bfloat16><<<blocks, 32, 0, s>>>(
        (const __nv_bfloat16 *)x, (const __nv_bfloat16 *)weight,
        (const __nv_bfloat16 *)cos_buf, (const __nv_bfloat16 *)sin_buf,
        (__nv_bfloat16 *)out, n_tokens, n_heads, head_dim, head_stride,
        half_rot, eps);
  }
}

// ---------------------------------------------------------------------------
// Fused QSA output gating: out[t, h, d] = y[t, h, d] * sigmoid(q_gate[t, h, head_dim + d])
// ---------------------------------------------------------------------------
template <typename T>
static __global__ void q4_qsa_gate_mul_kernel(
    const T *__restrict__ y,
    const T *__restrict__ q_gate,
    T *__restrict__ out,
    int total_elems,
    int head_dim) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total_elems) return;
  const int head_idx = idx / head_dim;
  const int d = idx - head_idx * head_dim;
  const float yv = q4_f(y[idx]);
  const float gv = q4_f(q_gate[(size_t)head_idx * (2 * head_dim) + head_dim + d]);
  out[idx] = q4_t<T>(yv * q4_sigmoid(gv));
}

extern "C" void naiwa_qwen4_qsa_gate_mul(
    const void *y,
    const void *q_gate,
    void *out,
    int total_elems,
    int head_dim,
    int dtype,
    int64_t stream) {
  if (total_elems <= 0) return;
  const cudaStream_t s = (cudaStream_t)stream;
  const int threads = 256;
  const int blocks = (total_elems + threads - 1) / threads;
  if (dtype == 0) {
    q4_qsa_gate_mul_kernel<__half><<<blocks, threads, 0, s>>>(
        (const __half *)y, (const __half *)q_gate, (__half *)out, total_elems, head_dim);
  } else {
    q4_qsa_gate_mul_kernel<__nv_bfloat16><<<blocks, threads, 0, s>>>(
        (const __nv_bfloat16 *)y, (const __nv_bfloat16 *)q_gate,
        (__nv_bfloat16 *)out, total_elems, head_dim);
  }
}

// ---------------------------------------------------------------------------
// Fused Hyper-Connection small-batch kernels (tokens <= 8):
//   1. q4_hc_down_inject_act_kernel:
//        lo[t, r]     = silu((xn[t] . W_down[r]) / hc)   for r in 0..rank
//        inject[t, c] = xn[t] . W_inject[c]              for c in 0..hc (optional)
//      Replaces 4 launches (down GEMM + div + silu + inject GEMM) with 1 launch,
//      reading xn once from L2 and each weight row once across all tokens.
//   2. q4_hc_up_mix_kernel:
//        out[t, i] = (1/hc) * sum_{c=0..hc-1} xn[t, c, i] * sigmoid(lo[t] . W_up[c*hidden+i])
//      Replaces 2 launches (up GEMM + hc_mix) with 1 launch, keeping lo in shared
//      memory and eliminating the intermediate gate[tokens, hc*hidden] global buffer.
// ---------------------------------------------------------------------------

#define Q4_HC_MAX_TOKENS 8

template <typename T, int TOKENS>
static __global__ void q4_hc_down_inject_act_kernel(
    const T *__restrict__ xn,
    const T *__restrict__ w_down,
    const T *__restrict__ w_inject,
    T *__restrict__ lo_out,
    T *__restrict__ inject_out,
    int tokens_rt,
    int rank,
    int hc,
    int width) {
  __shared__ float smem[Q4_HC_MAX_TOKENS * 8];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int warps = blockDim.x >> 5; // 8 warps (256 threads)
  const int nt = (TOKENS > 0) ? TOKENS : tokens_rt;
  const bool is_inject = (row >= rank);
  const T *w = is_inject
                   ? (w_inject + (size_t)(row - rank) * width)
                   : (w_down + (size_t)row * width);

  constexpr int CAP = (TOKENS > 0) ? TOKENS : Q4_HC_MAX_TOKENS;
  float acc[CAP];
#pragma unroll
  for (int t = 0; t < CAP; ++t) {
    acc[t] = 0.0f;
  }

  if ((width & 7) == 0) {
    const int step = blockDim.x * 8;
    for (int k = tid * 8; k < width; k += step) {
      float wv[8];
      q4_load8(w + k, wv);
      if constexpr (TOKENS > 0) {
#pragma unroll
        for (int t = 0; t < TOKENS; ++t) {
          float xv[8];
          q4_load8(xn + (size_t)t * width + k, xv);
          float s = acc[t];
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            s = fmaf(xv[j], wv[j], s);
          }
          acc[t] = s;
        }
      } else {
        for (int t = 0; t < nt; ++t) {
          float xv[8];
          q4_load8(xn + (size_t)t * width + k, xv);
          float s = acc[t];
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            s = fmaf(xv[j], wv[j], s);
          }
          acc[t] = s;
        }
      }
    }
  } else {
    for (int k = tid; k < width; k += blockDim.x) {
      const float wv = q4_f(w[k]);
      for (int t = 0; t < nt; ++t) {
        acc[t] = fmaf(q4_f(xn[(size_t)t * width + k]), wv, acc[t]);
      }
    }
  }

  // Single-barrier block reduction across all tokens simultaneously.
  if constexpr (TOKENS > 0) {
#pragma unroll
    for (int t = 0; t < TOKENS; ++t) {
      const float ws = q4_warp_sum(acc[t]);
      if (lane == 0) smem[t * 8 + warp] = ws;
    }
  } else {
    for (int t = 0; t < nt; ++t) {
      const float ws = q4_warp_sum(acc[t]);
      if (lane == 0) smem[t * 8 + warp] = ws;
    }
  }
  __syncthreads();

  if (warp == 0) {
    const float inv_hc = 1.0f / (float)hc;
    if constexpr (TOKENS > 0) {
#pragma unroll
      for (int t = 0; t < TOKENS; ++t) {
        float v = (lane < warps) ? smem[t * 8 + lane] : 0.0f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
          v += __shfl_xor_sync(0xffffffff, v, o);
        }
        if (lane == 0) {
          if (is_inject) {
            inject_out[(size_t)t * hc + (row - rank)] = q4_t<T>(v);
          } else {
            lo_out[(size_t)t * rank + row] = q4_t<T>(q4_silu(v * inv_hc));
          }
        }
      }
    } else {
      for (int t = 0; t < nt; ++t) {
        float v = (lane < warps) ? smem[t * 8 + lane] : 0.0f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
          v += __shfl_xor_sync(0xffffffff, v, o);
        }
        if (lane == 0) {
          if (is_inject) {
            inject_out[(size_t)t * hc + (row - rank)] = q4_t<T>(v);
          } else {
            lo_out[(size_t)t * rank + row] = q4_t<T>(q4_silu(v * inv_hc));
          }
        }
      }
    }
  }
}

// Sub-warp (8 threads) per output column `i` when rank is a multiple of 64 (320 = 5 * 64):
// each 8-thread group issues 5 exact 128-byte coalesced uint4 loads with 100% active lanes,
// 3-step shuffle reduction, and zero intermediate `gate` global memory traffic.
template <typename T, int TOKENS>
static __global__ void q4_hc_up_mix_sub8_kernel(
    const T *__restrict__ xn,
    const T *__restrict__ lo,
    const T *__restrict__ w_up,
    T *__restrict__ out,
    int tokens_rt,
    int rank,
    int hc,
    int hidden) {
  extern __shared__ float s_lo[];
  const int tid = threadIdx.x;
  const int nt = (TOKENS > 0) ? TOKENS : tokens_rt;
  const int total_lo = nt * rank;
  for (int idx = tid; idx < total_lo; idx += blockDim.x) {
    s_lo[idx] = q4_f(lo[idx]);
  }
  __syncthreads();

  const int group = tid >> 3; // 0..15 (16 columns per 128-thread block)
  const int sub = tid & 7;    // 0..7  (8 threads per column)
  const int cols_per_block = blockDim.x >> 3;
  const int i = blockIdx.x * cols_per_block + group;
  if (i >= hidden) {
    return;
  }

  constexpr int CAP = (TOKENS > 0) ? TOKENS : Q4_HC_MAX_TOKENS;
  float out_acc[CAP];
#pragma unroll
  for (int t = 0; t < CAP; ++t) {
    out_acc[t] = 0.0f;
  }

  for (int c = 0; c < hc; ++c) {
    const size_t o = (size_t)c * hidden + i;
    const T *w_row = w_up + o * rank;
    float g[CAP];
#pragma unroll
    for (int t = 0; t < CAP; ++t) {
      g[t] = 0.0f;
    }

    for (int r = sub * 8; r < rank; r += 64) {
      float wv[8];
      q4_load8(w_row + r, wv);
      if constexpr (TOKENS > 0) {
#pragma unroll
        for (int t = 0; t < TOKENS; ++t) {
          const float *lt = s_lo + t * rank + r;
          float s = g[t];
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            s = fmaf(lt[j], wv[j], s);
          }
          g[t] = s;
        }
      } else {
        for (int t = 0; t < nt; ++t) {
          const float *lt = s_lo + t * rank + r;
          float s = g[t];
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            s = fmaf(lt[j], wv[j], s);
          }
          g[t] = s;
        }
      }
    }

    if constexpr (TOKENS > 0) {
#pragma unroll
      for (int t = 0; t < TOKENS; ++t) {
        float gv = g[t];
        gv += __shfl_xor_sync(0xffffffff, gv, 4);
        gv += __shfl_xor_sync(0xffffffff, gv, 2);
        gv += __shfl_xor_sync(0xffffffff, gv, 1);
        if (sub == 0) {
          const size_t x_idx = ((size_t)t * hc + c) * hidden + i;
          out_acc[t] = fmaf(q4_f(xn[x_idx]), q4_sigmoid(gv), out_acc[t]);
        }
      }
    } else {
      for (int t = 0; t < nt; ++t) {
        float gv = g[t];
        gv += __shfl_xor_sync(0xffffffff, gv, 4);
        gv += __shfl_xor_sync(0xffffffff, gv, 2);
        gv += __shfl_xor_sync(0xffffffff, gv, 1);
        if (sub == 0) {
          const size_t x_idx = ((size_t)t * hc + c) * hidden + i;
          out_acc[t] = fmaf(q4_f(xn[x_idx]), q4_sigmoid(gv), out_acc[t]);
        }
      }
    }
  }

  if (sub == 0) {
    const float inv_hc = 1.0f / (float)hc;
    if constexpr (TOKENS > 0) {
#pragma unroll
      for (int t = 0; t < TOKENS; ++t) {
        out[(size_t)t * hidden + i] = q4_t<T>(out_acc[t] * inv_hc);
      }
    } else {
      for (int t = 0; t < nt; ++t) {
        out[(size_t)t * hidden + i] = q4_t<T>(out_acc[t] * inv_hc);
      }
    }
  }
}

template <typename T>
static __global__ void q4_hc_up_mix_generic_kernel(
    const T *__restrict__ xn,
    const T *__restrict__ lo,
    const T *__restrict__ w_up,
    T *__restrict__ out,
    int tokens,
    int rank,
    int hc,
    int hidden) {
  extern __shared__ float s_lo[];
  const int tid = threadIdx.x;
  const int total_lo = tokens * rank;
  for (int idx = tid; idx < total_lo; idx += blockDim.x) {
    s_lo[idx] = q4_f(lo[idx]);
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warps_per_block = blockDim.x >> 5;
  const int i = blockIdx.x * warps_per_block + warp;
  if (i >= hidden) return;

  float out_acc[Q4_HC_MAX_TOKENS];
#pragma unroll
  for (int t = 0; t < Q4_HC_MAX_TOKENS; ++t) out_acc[t] = 0.0f;

  for (int c = 0; c < hc; ++c) {
    const size_t o = (size_t)c * hidden + i;
    const T *w_row = w_up + o * rank;
    float g[Q4_HC_MAX_TOKENS];
#pragma unroll
    for (int t = 0; t < Q4_HC_MAX_TOKENS; ++t) g[t] = 0.0f;
    for (int r = lane; r < rank; r += 32) {
      const float w0 = q4_f(w_row[r]);
      for (int t = 0; t < tokens; ++t) {
        g[t] = fmaf(s_lo[t * rank + r], w0, g[t]);
      }
    }
    for (int t = 0; t < tokens; ++t) {
      const float gv = q4_warp_sum(g[t]);
      if (lane == 0) {
        const size_t x_idx = ((size_t)t * hc + c) * hidden + i;
        out_acc[t] = fmaf(q4_f(xn[x_idx]), q4_sigmoid(gv), out_acc[t]);
      }
    }
  }
  if (lane == 0) {
    const float inv_hc = 1.0f / (float)hc;
    for (int t = 0; t < tokens; ++t) {
      out[(size_t)t * hidden + i] = q4_t<T>(out_acc[t] * inv_hc);
    }
  }
}

template <typename T>
static void launch_hc_down_inject_act(
    const T *xn, const T *w_down, const T *w_inject, T *lo_out, T *inject_out,
    int tokens, int rank, int hc, int width, cudaStream_t s) {
  const int blocks = rank + (w_inject != nullptr ? hc : 0);
  const int threads = 256;
  switch (tokens) {
    case 1:
      q4_hc_down_inject_act_kernel<T, 1><<<blocks, threads, 0, s>>>(
          xn, w_down, w_inject, lo_out, inject_out, 1, rank, hc, width);
      break;
    case 2:
      q4_hc_down_inject_act_kernel<T, 2><<<blocks, threads, 0, s>>>(
          xn, w_down, w_inject, lo_out, inject_out, 2, rank, hc, width);
      break;
    case 3:
      q4_hc_down_inject_act_kernel<T, 3><<<blocks, threads, 0, s>>>(
          xn, w_down, w_inject, lo_out, inject_out, 3, rank, hc, width);
      break;
    case 4:
      q4_hc_down_inject_act_kernel<T, 4><<<blocks, threads, 0, s>>>(
          xn, w_down, w_inject, lo_out, inject_out, 4, rank, hc, width);
      break;
    default:
      q4_hc_down_inject_act_kernel<T, 0><<<blocks, threads, 0, s>>>(
          xn, w_down, w_inject, lo_out, inject_out, tokens, rank, hc, width);
      break;
  }
}

template <typename T>
static void launch_hc_up_mix(
    const T *xn, const T *lo, const T *w_up, T *out,
    int tokens, int rank, int hc, int hidden, cudaStream_t s) {
  const size_t smem = (size_t)tokens * (size_t)rank * sizeof(float);
  if ((rank & 63) == 0) {
    const int threads = 128; // 16 columns per block (8 threads/column)
    const int blocks = (hidden + 15) / 16;
    switch (tokens) {
      case 1:
        q4_hc_up_mix_sub8_kernel<T, 1><<<blocks, threads, smem, s>>>(
            xn, lo, w_up, out, 1, rank, hc, hidden);
        break;
      case 2:
        q4_hc_up_mix_sub8_kernel<T, 2><<<blocks, threads, smem, s>>>(
            xn, lo, w_up, out, 2, rank, hc, hidden);
        break;
      case 3:
        q4_hc_up_mix_sub8_kernel<T, 3><<<blocks, threads, smem, s>>>(
            xn, lo, w_up, out, 3, rank, hc, hidden);
        break;
      case 4:
        q4_hc_up_mix_sub8_kernel<T, 4><<<blocks, threads, smem, s>>>(
            xn, lo, w_up, out, 4, rank, hc, hidden);
        break;
      default:
        q4_hc_up_mix_sub8_kernel<T, 0><<<blocks, threads, smem, s>>>(
            xn, lo, w_up, out, tokens, rank, hc, hidden);
        break;
    }
  } else {
    const int threads = 128;
    const int blocks = (hidden + 3) / 4;
    q4_hc_up_mix_generic_kernel<T><<<blocks, threads, smem, s>>>(
        xn, lo, w_up, out, tokens, rank, hc, hidden);
  }
}

extern "C" void naiwa_qwen4_hc_down_inject_act(
    const void *xn,
    const void *w_down,
    const void *w_inject,
    void *lo_out,
    void *inject_out,
    int tokens,
    int rank,
    int hc,
    int width,
    int dtype,
    int64_t stream) {
  if (tokens <= 0 || tokens > Q4_HC_MAX_TOKENS) return;
  const cudaStream_t s = (cudaStream_t)stream;
  if (dtype == 0) {
    launch_hc_down_inject_act((const __half *)xn, (const __half *)w_down,
                              (const __half *)w_inject, (__half *)lo_out,
                              (__half *)inject_out, tokens, rank, hc, width, s);
  } else if (dtype == 1) {
    launch_hc_down_inject_act((const __nv_bfloat16 *)xn, (const __nv_bfloat16 *)w_down,
                              (const __nv_bfloat16 *)w_inject, (__nv_bfloat16 *)lo_out,
                              (__nv_bfloat16 *)inject_out, tokens, rank, hc, width, s);
  } else {
    launch_hc_down_inject_act((const float *)xn, (const float *)w_down,
                              (const float *)w_inject, (float *)lo_out,
                              (float *)inject_out, tokens, rank, hc, width, s);
  }
}

extern "C" void naiwa_qwen4_hc_up_mix(
    const void *xn,
    const void *lo,
    const void *w_up,
    void *out,
    int tokens,
    int rank,
    int hc,
    int hidden,
    int dtype,
    int64_t stream) {
  if (tokens <= 0 || tokens > Q4_HC_MAX_TOKENS) return;
  const cudaStream_t s = (cudaStream_t)stream;
  if (dtype == 0) {
    launch_hc_up_mix((const __half *)xn, (const __half *)lo, (const __half *)w_up,
                     (__half *)out, tokens, rank, hc, hidden, s);
  } else if (dtype == 1) {
    launch_hc_up_mix((const __nv_bfloat16 *)xn, (const __nv_bfloat16 *)lo,
                     (const __nv_bfloat16 *)w_up, (__nv_bfloat16 *)out,
                     tokens, rank, hc, hidden, s);
  } else {
    launch_hc_up_mix((const float *)xn, (const float *)lo, (const float *)w_up,
                     (float *)out, tokens, rank, hc, hidden, s);
  }
}

// ---------------------------------------------------------------------------
// Native Quantized Fused Hyper-Connection small-batch kernels (tokens <= 8):
//   Supports Q8_0 (8), Q5_K (13), and Q6_K (14) directly without BF16 dequant,
//   cutting HC memory bandwidth ~2x and eliminating ~480 launches/token on Qwen4-35B.
// ---------------------------------------------------------------------------

__device__ __forceinline__ void q4_q5k_scale_min(
    const uint8_t *scales, int j, uint8_t &sc, uint8_t &m) {
  if (j < 4) {
    sc = scales[j] & 63;
    m = scales[j + 4] & 63;
  } else {
    sc = (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4);
    m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
  }
}

template <typename T>
static __global__ void q4_quantize_xn_q8_kernel(
    const T *__restrict__ xn,
    Q4BlockQ8 *__restrict__ out,
    int tokens,
    int width) {
  const int nb = width >> 5;
  const int blk = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int t = blockIdx.y;
  if (blk >= nb || t >= tokens) return;

  const float xi = q4_f(xn[(size_t)t * width + (blk << 5) + lane]);
  float amax = fabsf(xi);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, o));
  }
  const float d = amax / 127.0f;
  const int q = (amax > 0.0f) ? __float2int_rn(xi * (127.0f / amax)) : 0;
  Q4BlockQ8 *dst = out + (size_t)t * nb + blk;
  reinterpret_cast<int8_t *>(dst->qs)[lane] = (int8_t)q;
  if (lane == 0) {
    dst->d = d;
  }
}

template <typename T, int TOKENS>
static __global__ void q4_hc_down_inject_act_q8_0_prequant_kernel(
    const Q4BlockQ8 *__restrict__ xn_q8,
    const uint8_t *__restrict__ w_down,
    const uint8_t *__restrict__ w_inject,
    T *__restrict__ lo_out,
    T *__restrict__ inject_out,
    int tokens_rt,
    int rank,
    int hc,
    int width) {
  __shared__ float smem[Q4_HC_MAX_TOKENS * 8];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int warps = blockDim.x >> 5;
  const int nt = (TOKENS > 0) ? TOKENS : tokens_rt;
  const int nb = width >> 5;
  const size_t row_bytes = (size_t)nb * 34;
  const bool is_inject = (row >= rank);
  const uint8_t *w_row = is_inject
                             ? (w_inject + (size_t)(row - rank) * row_bytes)
                             : (w_down + (size_t)row * row_bytes);

  constexpr int CAP = (TOKENS > 0) ? TOKENS : Q4_HC_MAX_TOKENS;
  float acc[CAP];
#pragma unroll
  for (int t = 0; t < CAP; ++t) acc[t] = 0.0f;

  // Coalesced Q8_0 walk: 4 threads per Q8_0 block (8 consecutive blocks = 272 contiguous bytes
  // per warp), each thread reads 8 int8s (4 uint16_t -> 2 int32_t) and issues 2x __dp4a.
  const int sub = lane & 3;
  const int blk_in_warp = lane >> 2; // 0..7
  const int blk_stride = warps << 3;
  for (int blk = (warp << 3) + blk_in_warp; blk < nb; blk += blk_stride) {
    const uint8_t *bp = w_row + (size_t)blk * 34;
    __half d_h;
    memcpy(&d_h, bp, 2);
    const float d = __half2float(d_h);
    const uint16_t *q16 = reinterpret_cast<const uint16_t *>(bp + 2 + sub * 8);
    const int w0 = (int)q16[0] | ((int)q16[1] << 16);
    const int w1 = (int)q16[2] | ((int)q16[3] << 16);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    if constexpr (TOKENS > 0) {
#pragma unroll
      for (int t = 0; t < TOKENS; ++t) {
        const Q4BlockQ8 *xb = xn_q8 + (size_t)t * nb + blk;
        const int2 x2 = *reinterpret_cast<const int2 *>(xb->qs + sub * 2);
        int isum = __dp4a(w0, x2.x, __dp4a(w1, x2.y, 0));
        acc[t] = fmaf(d * xb->d, (float)isum, acc[t]);
      }
    } else {
      for (int t = 0; t < nt; ++t) {
        const Q4BlockQ8 *xb = xn_q8 + (size_t)t * nb + blk;
        const int2 x2 = *reinterpret_cast<const int2 *>(xb->qs + sub * 2);
        int isum = __dp4a(w0, x2.x, __dp4a(w1, x2.y, 0));
        acc[t] = fmaf(d * xb->d, (float)isum, acc[t]);
      }
    }
#else
    const int8_t *qs = reinterpret_cast<const int8_t *>(bp + 2 + sub * 8);
    for (int t = 0; t < nt; ++t) {
      const Q4BlockQ8 *xb = xn_q8 + (size_t)t * nb + blk;
      const int8_t *xq = reinterpret_cast<const int8_t *>(xb->qs) + sub * 8;
      int isum = 0;
      for (int j = 0; j < 8; ++j) isum += (int)qs[j] * (int)xq[j];
      acc[t] = fmaf(d * xb->d, (float)isum, acc[t]);
    }
#endif
  }

  if constexpr (TOKENS > 0) {
#pragma unroll
    for (int t = 0; t < TOKENS; ++t) {
      const float ws = q4_warp_sum(acc[t]);
      if (lane == 0) smem[t * 8 + warp] = ws;
    }
  } else {
    for (int t = 0; t < nt; ++t) {
      const float ws = q4_warp_sum(acc[t]);
      if (lane == 0) smem[t * 8 + warp] = ws;
    }
  }
  __syncthreads();

  if (warp == 0) {
    const float inv_hc = 1.0f / (float)hc;
    if constexpr (TOKENS > 0) {
#pragma unroll
      for (int t = 0; t < TOKENS; ++t) {
        float v = (lane < warps) ? smem[t * 8 + lane] : 0.0f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
        if (lane == 0) {
          if (is_inject) inject_out[(size_t)t * hc + (row - rank)] = q4_t<T>(v);
          else lo_out[(size_t)t * rank + row] = q4_t<T>(q4_silu(v * inv_hc));
        }
      }
    } else {
      for (int t = 0; t < nt; ++t) {
        float v = (lane < warps) ? smem[t * 8 + lane] : 0.0f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
        if (lane == 0) {
          if (is_inject) inject_out[(size_t)t * hc + (row - rank)] = q4_t<T>(v);
          else lo_out[(size_t)t * rank + row] = q4_t<T>(q4_silu(v * inv_hc));
        }
      }
    }
  }
}

template <typename T, int TOKENS>
static __global__ void q4_hc_down_inject_act_q8_0_kernel(
    const T *__restrict__ xn,
    const uint8_t *__restrict__ w_down,
    const uint8_t *__restrict__ w_inject,
    T *__restrict__ lo_out,
    T *__restrict__ inject_out,
    int tokens_rt,
    int rank,
    int hc,
    int width) {
  __shared__ float smem[Q4_HC_MAX_TOKENS * 8];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int warps = blockDim.x >> 5;
  const int nt = (TOKENS > 0) ? TOKENS : tokens_rt;
  const int nb = width >> 5;
  const size_t row_bytes = (size_t)nb * 34;
  const bool is_inject = (row >= rank);
  const uint8_t *w_row = is_inject
                             ? (w_inject + (size_t)(row - rank) * row_bytes)
                             : (w_down + (size_t)row * row_bytes);

  constexpr int CAP = (TOKENS > 0) ? TOKENS : Q4_HC_MAX_TOKENS;
  float acc[CAP];
#pragma unroll
  for (int t = 0; t < CAP; ++t) acc[t] = 0.0f;

  for (int blk = tid; blk < nb; blk += blockDim.x) {
    const uint8_t *bp = w_row + (size_t)blk * 34;
    __half d_h;
    memcpy(&d_h, bp, 2);
    const float d = __half2float(d_h);
    // Load 32 int8 weights as 8 packed int32 words (2-byte aligned via uint16 loads).
    const uint16_t *q16 = reinterpret_cast<const uint16_t *>(bp + 2);
    int w32[8];
#pragma unroll
    for (int g = 0; g < 8; ++g) {
      w32[g] = (int)q16[2 * g] | ((int)q16[2 * g + 1] << 16);
    }
    const int k0 = blk << 5;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    if constexpr (TOKENS > 0) {
#pragma unroll
      for (int t = 0; t < TOKENS; ++t) {
        const T *xp = xn + (size_t)t * width + k0;
        float xv[32];
        q4_load8(xp + 0, xv + 0);
        q4_load8(xp + 8, xv + 8);
        q4_load8(xp + 16, xv + 16);
        q4_load8(xp + 24, xv + 24);
        float amax = 0.0f;
#pragma unroll
        for (int j = 0; j < 32; ++j) amax = fmaxf(amax, fabsf(xv[j]));
        if (amax > 0.0f) {
          const float dx = amax / 127.0f;
          const float inv_dx = 127.0f / amax;
          int isum = 0;
#pragma unroll
          for (int g = 0; g < 8; ++g) {
            const int b0 = __float2int_rn(xv[4 * g + 0] * inv_dx) & 0xFF;
            const int b1 = __float2int_rn(xv[4 * g + 1] * inv_dx) & 0xFF;
            const int b2 = __float2int_rn(xv[4 * g + 2] * inv_dx) & 0xFF;
            const int b3 = __float2int_rn(xv[4 * g + 3] * inv_dx) & 0xFF;
            const int x32 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            isum = __dp4a(w32[g], x32, isum);
          }
          acc[t] = fmaf(d * dx, (float)isum, acc[t]);
        }
      }
    } else {
      for (int t = 0; t < nt; ++t) {
        const T *xp = xn + (size_t)t * width + k0;
        float xv[32];
        q4_load8(xp + 0, xv + 0);
        q4_load8(xp + 8, xv + 8);
        q4_load8(xp + 16, xv + 16);
        q4_load8(xp + 24, xv + 24);
        float amax = 0.0f;
#pragma unroll
        for (int j = 0; j < 32; ++j) amax = fmaxf(amax, fabsf(xv[j]));
        if (amax > 0.0f) {
          const float dx = amax / 127.0f;
          const float inv_dx = 127.0f / amax;
          int isum = 0;
#pragma unroll
          for (int g = 0; g < 8; ++g) {
            const int b0 = __float2int_rn(xv[4 * g + 0] * inv_dx) & 0xFF;
            const int b1 = __float2int_rn(xv[4 * g + 1] * inv_dx) & 0xFF;
            const int b2 = __float2int_rn(xv[4 * g + 2] * inv_dx) & 0xFF;
            const int b3 = __float2int_rn(xv[4 * g + 3] * inv_dx) & 0xFF;
            const int x32 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            isum = __dp4a(w32[g], x32, isum);
          }
          acc[t] = fmaf(d * dx, (float)isum, acc[t]);
        }
      }
    }
#else
    const int8_t *qs = reinterpret_cast<const int8_t *>(bp + 2);
    for (int t = 0; t < nt; ++t) {
      const T *xp = xn + (size_t)t * width + k0;
      float s = 0.0f;
      for (int j = 0; j < 32; ++j) s = fmaf(q4_f(xp[j]), (float)qs[j], s);
      acc[t] = fmaf(d, s, acc[t]);
    }
#endif
  }

  if constexpr (TOKENS > 0) {
#pragma unroll
    for (int t = 0; t < TOKENS; ++t) {
      const float ws = q4_warp_sum(acc[t]);
      if (lane == 0) smem[t * 8 + warp] = ws;
    }
  } else {
    for (int t = 0; t < nt; ++t) {
      const float ws = q4_warp_sum(acc[t]);
      if (lane == 0) smem[t * 8 + warp] = ws;
    }
  }
  __syncthreads();

  if (warp == 0) {
    const float inv_hc = 1.0f / (float)hc;
    if constexpr (TOKENS > 0) {
#pragma unroll
      for (int t = 0; t < TOKENS; ++t) {
        float v = (lane < warps) ? smem[t * 8 + lane] : 0.0f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
        if (lane == 0) {
          if (is_inject) inject_out[(size_t)t * hc + (row - rank)] = q4_t<T>(v);
          else lo_out[(size_t)t * rank + row] = q4_t<T>(q4_silu(v * inv_hc));
        }
      }
    } else {
      for (int t = 0; t < nt; ++t) {
        float v = (lane < warps) ? smem[t * 8 + lane] : 0.0f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
        if (lane == 0) {
          if (is_inject) inject_out[(size_t)t * hc + (row - rank)] = q4_t<T>(v);
          else lo_out[(size_t)t * rank + row] = q4_t<T>(q4_silu(v * inv_hc));
        }
      }
    }
  }
}

template <typename T, int TOKENS>
static __global__ void q4_hc_down_inject_act_q5_k_kernel(
    const T *__restrict__ xn,
    const uint8_t *__restrict__ w_down,
    const uint8_t *__restrict__ w_inject,
    T *__restrict__ lo_out,
    T *__restrict__ inject_out,
    int tokens_rt,
    int rank,
    int hc,
    int width) {
  __shared__ float smem[Q4_HC_MAX_TOKENS * 8];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int warps = blockDim.x >> 5;
  const int nt = (TOKENS > 0) ? TOKENS : tokens_rt;
  const int nsb = width >> 8;
  const size_t row_bytes = (size_t)nsb * 176;
  const bool is_inject = (row >= rank);
  const uint8_t *w_row = is_inject
                             ? (w_inject + (size_t)(row - rank) * row_bytes)
                             : (w_down + (size_t)row * row_bytes);

  constexpr int CAP = (TOKENS > 0) ? TOKENS : Q4_HC_MAX_TOKENS;
  float acc[CAP];
#pragma unroll
  for (int t = 0; t < CAP; ++t) acc[t] = 0.0f;

  const int sub = tid & 7;
  const int c = sub >> 1;
  const int l_base = (sub & 1) << 4;
  const int sb_step = blockDim.x >> 3;
  const uint8_t u1 = (uint8_t)(1u << (2 * c));
  const uint8_t u2 = (uint8_t)(1u << (2 * c + 1));

  for (int sb = tid >> 3; sb < nsb; sb += sb_step) {
    const uint8_t *bp = w_row + (size_t)sb * 176;
    __half dh, mh;
    memcpy(&dh, bp, 2);
    memcpy(&mh, bp + 2, 2);
    const float d = __half2float(dh);
    const float dmin = __half2float(mh);
    const uint8_t *scales = bp + 4;
    const uint8_t *qh = bp + 16;
    const uint8_t *qs = bp + 48 + (c << 5);
    uint8_t sc0, m0, sc1, m1;
    q4_q5k_scale_min(scales, 2 * c, sc0, m0);
    q4_q5k_scale_min(scales, 2 * c + 1, sc1, m1);
    const float d0 = d * (float)sc0, min0 = dmin * (float)m0;
    const float d1 = d * (float)sc1, min1 = dmin * (float)m1;
    const int k_base = (sb << 8) + (c << 6) + l_base;
    float wl[16], wh[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int l = l_base + i;
      const uint8_t qb = qs[l];
      const uint8_t hb = qh[l];
      wl[i] = fmaf(d0, (float)((qb & 0xF) + ((hb & u1) ? 16 : 0)), -min0);
      wh[i] = fmaf(d1, (float)((qb >> 4) + ((hb & u2) ? 16 : 0)), -min1);
    }
    if constexpr (TOKENS > 0) {
#pragma unroll
      for (int t = 0; t < TOKENS; ++t) {
        const T *xp = xn + (size_t)t * width + k_base;
        float s = acc[t];
#pragma unroll
        for (int g = 0; g < 16; g += 8) {
          float xl[8], xh[8];
          q4_load8(xp + g, xl);
          q4_load8(xp + 32 + g, xh);
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            s = fmaf(xl[j], wl[g + j], s);
            s = fmaf(xh[j], wh[g + j], s);
          }
        }
        acc[t] = s;
      }
    } else {
      for (int t = 0; t < nt; ++t) {
        const T *xp = xn + (size_t)t * width + k_base;
        float s = acc[t];
#pragma unroll
        for (int g = 0; g < 16; g += 8) {
          float xl[8], xh[8];
          q4_load8(xp + g, xl);
          q4_load8(xp + 32 + g, xh);
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            s = fmaf(xl[j], wl[g + j], s);
            s = fmaf(xh[j], wh[g + j], s);
          }
        }
        acc[t] = s;
      }
    }
  }

  if constexpr (TOKENS > 0) {
#pragma unroll
    for (int t = 0; t < TOKENS; ++t) {
      const float ws = q4_warp_sum(acc[t]);
      if (lane == 0) smem[t * 8 + warp] = ws;
    }
  } else {
    for (int t = 0; t < nt; ++t) {
      const float ws = q4_warp_sum(acc[t]);
      if (lane == 0) smem[t * 8 + warp] = ws;
    }
  }
  __syncthreads();

  if (warp == 0) {
    const float inv_hc = 1.0f / (float)hc;
    if constexpr (TOKENS > 0) {
#pragma unroll
      for (int t = 0; t < TOKENS; ++t) {
        float v = (lane < warps) ? smem[t * 8 + lane] : 0.0f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
        if (lane == 0) {
          if (is_inject) inject_out[(size_t)t * hc + (row - rank)] = q4_t<T>(v);
          else lo_out[(size_t)t * rank + row] = q4_t<T>(q4_silu(v * inv_hc));
        }
      }
    } else {
      for (int t = 0; t < nt; ++t) {
        float v = (lane < warps) ? smem[t * 8 + lane] : 0.0f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
        if (lane == 0) {
          if (is_inject) inject_out[(size_t)t * hc + (row - rank)] = q4_t<T>(v);
          else lo_out[(size_t)t * rank + row] = q4_t<T>(q4_silu(v * inv_hc));
        }
      }
    }
  }
}

struct alignas(16) Q4LoQ8_16 {
  int32_t q[4];
  float d;
  int32_t s0;
  int32_t s1;
  int32_t _pad;
};

static __device__ __forceinline__ uint32_t q4_ld_u32_unaligned2(const uint8_t *p) {
  const uint16_t *p16 = reinterpret_cast<const uint16_t *>(p);
  return (uint32_t)p16[0] | ((uint32_t)p16[1] << 16);
}

template <typename T, int TOKENS>
static __global__ void q4_hc_up_mix_q6_k_kernel(
    const T *__restrict__ xn,
    const T *__restrict__ lo,
    const uint8_t *__restrict__ w_up,
    T *__restrict__ out,
    int tokens_rt,
    int rank,
    int hc,
    int hidden) {
  extern __shared__ uint8_t smem_raw[];
  Q4LoQ8_16 *s_lo_q8 = reinterpret_cast<Q4LoQ8_16 *>(smem_raw);
  const int tid = threadIdx.x;
  const int nt = (TOKENS > 0) ? TOKENS : tokens_rt;
  const int nb16 = rank >> 4;
  const int total_b16 = nt * nb16;
  const int lane16 = tid & 15;
  const int half_id = tid >> 4;
  const int halves_per_block = blockDim.x >> 4;

  // Quantize `lo` into 16-element Q8 blocks in shared memory so Q6_K uses 32-bit loads + __dp4a.
  for (int b16 = half_id; b16 < total_b16; b16 += halves_per_block) {
    const float v = q4_f(lo[(size_t)b16 * 16 + lane16]);
    float amax = fabsf(v);
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
    const float d = amax / 127.0f;
    const int q = (amax > 0.0f) ? __float2int_rn(v * (127.0f / amax)) : 0;
    reinterpret_cast<int8_t *>(s_lo_q8[b16].q)[lane16] = (int8_t)q;
    int s8 = q;
    s8 += __shfl_xor_sync(0xffffffff, s8, 4);
    s8 += __shfl_xor_sync(0xffffffff, s8, 2);
    s8 += __shfl_xor_sync(0xffffffff, s8, 1);
    if (lane16 == 0) {
      s_lo_q8[b16].d = d;
      s_lo_q8[b16].s0 = s8;
    } else if (lane16 == 8) {
      s_lo_q8[b16].s1 = s8;
    }
  }
  __syncthreads();

  const int group = tid >> 3;
  const int sub = tid & 7;
  const int cols_per_block = blockDim.x >> 3;
  const int i = blockIdx.x * cols_per_block + group;
  if (i >= hidden) return;

  const int nsb = rank >> 8;
  const size_t row_bytes = (size_t)nsb * 210;
  const int h = sub >> 2;
  const int l_base = (sub & 3) << 3;
  const int is = l_base >> 4;
  const int hi8 = (l_base >> 3) & 1;

  constexpr int CAP = (TOKENS > 0) ? TOKENS : Q4_HC_MAX_TOKENS;
  float out_acc[CAP];
#pragma unroll
  for (int t = 0; t < CAP; ++t) out_acc[t] = 0.0f;

  for (int c = 0; c < hc; ++c) {
    const size_t o = (size_t)c * hidden + i;
    const uint8_t *w_row = w_up + o * row_bytes;
    float g[CAP];
#pragma unroll
    for (int t = 0; t < CAP; ++t) g[t] = 0.0f;

    for (int sb = 0; sb < nsb; ++sb) {
      const uint8_t *bp = w_row + (size_t)sb * 210;
      const uint8_t *ql_h = bp + (h << 6) + l_base;
      const uint8_t *qh_h = bp + 128 + (h << 5) + l_base;
      const int8_t *sc_h = reinterpret_cast<const int8_t *>(bp + 192 + (h << 3));
      __half d_h;
      memcpy(&d_h, bp + 208, 2);
      const float d = __half2float(d_h);
      const float d0 = d * (float)sc_h[is + 0];
      const float d1 = d * (float)sc_h[is + 2];
      const float d2 = d * (float)sc_h[is + 4];
      const float d3 = d * (float)sc_h[is + 6];

      const uint32_t ql0_0 = q4_ld_u32_unaligned2(ql_h + 0);
      const uint32_t ql0_1 = q4_ld_u32_unaligned2(ql_h + 4);
      const uint32_t ql1_0 = q4_ld_u32_unaligned2(ql_h + 32);
      const uint32_t ql1_1 = q4_ld_u32_unaligned2(ql_h + 36);
      const uint32_t qh_0 = q4_ld_u32_unaligned2(qh_h + 0);
      const uint32_t qh_1 = q4_ld_u32_unaligned2(qh_h + 4);

      const int v0_0 = (int)((ql0_0 & 0x0F0F0F0Fu) | ((qh_0 & 0x03030303u) << 4));
      const int v0_1 = (int)((ql0_1 & 0x0F0F0F0Fu) | ((qh_1 & 0x03030303u) << 4));
      const int v1_0 = (int)((ql1_0 & 0x0F0F0F0Fu) | ((qh_0 & 0x0C0C0C0Cu) << 2));
      const int v1_1 = (int)((ql1_1 & 0x0F0F0F0Fu) | ((qh_1 & 0x0C0C0C0Cu) << 2));
      const int v2_0 = (int)(((ql0_0 >> 4) & 0x0F0F0F0Fu) | (qh_0 & 0x30303030u));
      const int v2_1 = (int)(((ql0_1 >> 4) & 0x0F0F0F0Fu) | (qh_1 & 0x30303030u));
      const int v3_0 = (int)(((ql1_0 >> 4) & 0x0F0F0F0Fu) | ((qh_0 & 0xC0C0C0C0u) >> 2));
      const int v3_1 = (int)(((ql1_1 >> 4) & 0x0F0F0F0Fu) | ((qh_1 & 0xC0C0C0C0u) >> 2));

      const int b16_base = (sb << 4) + (h << 3) + is;
      const int q_off = hi8 << 1;

      auto accum_tok = [&](int t) __attribute__((always_inline)) {
        const Q4LoQ8_16 *eb = s_lo_q8 + t * nb16 + b16_base;
        const Q4LoQ8_16 &e0 = eb[0];
        const Q4LoQ8_16 &e1 = eb[2];
        const Q4LoQ8_16 &e2 = eb[4];
        const Q4LoQ8_16 &e3 = eb[6];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
        const int dot0 = __dp4a(v0_0, e0.q[q_off], __dp4a(v0_1, e0.q[q_off + 1], 0)) - ((hi8 ? e0.s1 : e0.s0) << 5);
        const int dot1 = __dp4a(v1_0, e1.q[q_off], __dp4a(v1_1, e1.q[q_off + 1], 0)) - ((hi8 ? e1.s1 : e1.s0) << 5);
        const int dot2 = __dp4a(v2_0, e2.q[q_off], __dp4a(v2_1, e2.q[q_off + 1], 0)) - ((hi8 ? e2.s1 : e2.s0) << 5);
        const int dot3 = __dp4a(v3_0, e3.q[q_off], __dp4a(v3_1, e3.q[q_off + 1], 0)) - ((hi8 ? e3.s1 : e3.s0) << 5);
#else
        auto dot8 = [](int va, int vb, int xa, int xb, int sum_x) {
          int acc = 0;
          for (int k = 0; k < 4; ++k) {
            acc += ((va >> (k * 8)) & 0xFF) * (int)(int8_t)((xa >> (k * 8)) & 0xFF);
            acc += ((vb >> (k * 8)) & 0xFF) * (int)(int8_t)((xb >> (k * 8)) & 0xFF);
          }
          return acc - (sum_x << 5);
        };
        const int dot0 = dot8(v0_0, v0_1, e0.q[q_off], e0.q[q_off + 1], hi8 ? e0.s1 : e0.s0);
        const int dot1 = dot8(v1_0, v1_1, e1.q[q_off], e1.q[q_off + 1], hi8 ? e1.s1 : e1.s0);
        const int dot2 = dot8(v2_0, v2_1, e2.q[q_off], e2.q[q_off + 1], hi8 ? e2.s1 : e2.s0);
        const int dot3 = dot8(v3_0, v3_1, e3.q[q_off], e3.q[q_off + 1], hi8 ? e3.s1 : e3.s0);
#endif
        float s = g[t];
        s = fmaf(d0 * e0.d, (float)dot0, s);
        s = fmaf(d1 * e1.d, (float)dot1, s);
        s = fmaf(d2 * e2.d, (float)dot2, s);
        s = fmaf(d3 * e3.d, (float)dot3, s);
        g[t] = s;
      };

      if constexpr (TOKENS > 0) {
#pragma unroll
        for (int t = 0; t < TOKENS; ++t) accum_tok(t);
      } else {
        for (int t = 0; t < nt; ++t) accum_tok(t);
      }
    }

    if constexpr (TOKENS > 0) {
#pragma unroll
      for (int t = 0; t < TOKENS; ++t) {
        float gv = g[t];
        gv += __shfl_xor_sync(0xffffffff, gv, 4);
        gv += __shfl_xor_sync(0xffffffff, gv, 2);
        gv += __shfl_xor_sync(0xffffffff, gv, 1);
        if (sub == 0) {
          const size_t x_idx = ((size_t)t * hc + c) * hidden + i;
          out_acc[t] = fmaf(q4_f(xn[x_idx]), q4_sigmoid(gv), out_acc[t]);
        }
      }
    } else {
      for (int t = 0; t < nt; ++t) {
        float gv = g[t];
        gv += __shfl_xor_sync(0xffffffff, gv, 4);
        gv += __shfl_xor_sync(0xffffffff, gv, 2);
        gv += __shfl_xor_sync(0xffffffff, gv, 1);
        if (sub == 0) {
          const size_t x_idx = ((size_t)t * hc + c) * hidden + i;
          out_acc[t] = fmaf(q4_f(xn[x_idx]), q4_sigmoid(gv), out_acc[t]);
        }
      }
    }
  }

  if (sub == 0) {
    const float inv_hc = 1.0f / (float)hc;
    if constexpr (TOKENS > 0) {
#pragma unroll
      for (int t = 0; t < TOKENS; ++t) out[(size_t)t * hidden + i] = q4_t<T>(out_acc[t] * inv_hc);
    } else {
      for (int t = 0; t < nt; ++t) out[(size_t)t * hidden + i] = q4_t<T>(out_acc[t] * inv_hc);
    }
  }
}

template <typename T, int TOKENS>
static __global__ void q4_hc_up_mix_q8_0_kernel(
    const T *__restrict__ xn,
    const T *__restrict__ lo,
    const uint8_t *__restrict__ w_up,
    T *__restrict__ out,
    int tokens_rt,
    int rank,
    int hc,
    int hidden) {
  extern __shared__ float s_lo[];
  const int tid = threadIdx.x;
  const int nt = (TOKENS > 0) ? TOKENS : tokens_rt;
  const int total_lo = nt * rank;
  for (int idx = tid; idx < total_lo; idx += blockDim.x) {
    s_lo[idx] = q4_f(lo[idx]);
  }
  __syncthreads();

  const int group = tid >> 3;
  const int sub = tid & 7;
  const int cols_per_block = blockDim.x >> 3;
  const int i = blockIdx.x * cols_per_block + group;
  if (i >= hidden) return;

  const int nb = rank >> 5;
  const size_t row_bytes = (size_t)nb * 34;

  constexpr int CAP = (TOKENS > 0) ? TOKENS : Q4_HC_MAX_TOKENS;
  float out_acc[CAP];
#pragma unroll
  for (int t = 0; t < CAP; ++t) out_acc[t] = 0.0f;

  for (int c = 0; c < hc; ++c) {
    const size_t o = (size_t)c * hidden + i;
    const uint8_t *w_row = w_up + o * row_bytes;
    float g[CAP];
#pragma unroll
    for (int t = 0; t < CAP; ++t) g[t] = 0.0f;

    for (int blk = sub; blk < nb; blk += 8) {
      const uint8_t *bp = w_row + (size_t)blk * 34;
      __half d_h;
      memcpy(&d_h, bp, 2);
      const float d = __half2float(d_h);
      const int8_t *qs = reinterpret_cast<const int8_t *>(bp + 2);
      const int r0 = blk << 5;
      if constexpr (TOKENS > 0) {
#pragma unroll
        for (int t = 0; t < TOKENS; ++t) {
          const float *lt = s_lo + t * rank + r0;
          float s = 0.0f;
#pragma unroll
          for (int j = 0; j < 32; ++j) s = fmaf(lt[j], (float)qs[j], s);
          g[t] = fmaf(d, s, g[t]);
        }
      } else {
        for (int t = 0; t < nt; ++t) {
          const float *lt = s_lo + t * rank + r0;
          float s = 0.0f;
#pragma unroll
          for (int j = 0; j < 32; ++j) s = fmaf(lt[j], (float)qs[j], s);
          g[t] = fmaf(d, s, g[t]);
        }
      }
    }

    if constexpr (TOKENS > 0) {
#pragma unroll
      for (int t = 0; t < TOKENS; ++t) {
        float gv = g[t];
        gv += __shfl_xor_sync(0xffffffff, gv, 4);
        gv += __shfl_xor_sync(0xffffffff, gv, 2);
        gv += __shfl_xor_sync(0xffffffff, gv, 1);
        if (sub == 0) {
          const size_t x_idx = ((size_t)t * hc + c) * hidden + i;
          out_acc[t] = fmaf(q4_f(xn[x_idx]), q4_sigmoid(gv), out_acc[t]);
        }
      }
    } else {
      for (int t = 0; t < nt; ++t) {
        float gv = g[t];
        gv += __shfl_xor_sync(0xffffffff, gv, 4);
        gv += __shfl_xor_sync(0xffffffff, gv, 2);
        gv += __shfl_xor_sync(0xffffffff, gv, 1);
        if (sub == 0) {
          const size_t x_idx = ((size_t)t * hc + c) * hidden + i;
          out_acc[t] = fmaf(q4_f(xn[x_idx]), q4_sigmoid(gv), out_acc[t]);
        }
      }
    }
  }

  if (sub == 0) {
    const float inv_hc = 1.0f / (float)hc;
    if constexpr (TOKENS > 0) {
#pragma unroll
      for (int t = 0; t < TOKENS; ++t) out[(size_t)t * hidden + i] = q4_t<T>(out_acc[t] * inv_hc);
    } else {
      for (int t = 0; t < nt; ++t) out[(size_t)t * hidden + i] = q4_t<T>(out_acc[t] * inv_hc);
    }
  }
}

template <typename T, int TOKENS>
static __global__ void q4_hc_up_mix_q5_k_kernel(
    const T *__restrict__ xn,
    const T *__restrict__ lo,
    const uint8_t *__restrict__ w_up,
    T *__restrict__ out,
    int tokens_rt,
    int rank,
    int hc,
    int hidden) {
  extern __shared__ float s_lo[];
  const int tid = threadIdx.x;
  const int nt = (TOKENS > 0) ? TOKENS : tokens_rt;
  const int total_lo = nt * rank;
  for (int idx = tid; idx < total_lo; idx += blockDim.x) {
    s_lo[idx] = q4_f(lo[idx]);
  }
  __syncthreads();

  const int group = tid >> 3;
  const int sub = tid & 7;
  const int cols_per_block = blockDim.x >> 3;
  const int i = blockIdx.x * cols_per_block + group;
  if (i >= hidden) return;

  const int nsb = rank >> 8;
  const size_t row_bytes = (size_t)nsb * 176;
  const int cc = sub >> 1;
  const int l_base = (sub & 1) << 4;
  const uint8_t u1 = (uint8_t)(1u << (2 * cc));
  const uint8_t u2 = (uint8_t)(1u << (2 * cc + 1));

  constexpr int CAP = (TOKENS > 0) ? TOKENS : Q4_HC_MAX_TOKENS;
  float out_acc[CAP];
#pragma unroll
  for (int t = 0; t < CAP; ++t) out_acc[t] = 0.0f;

  for (int c = 0; c < hc; ++c) {
    const size_t o = (size_t)c * hidden + i;
    const uint8_t *w_row = w_up + o * row_bytes;
    float g[CAP];
#pragma unroll
    for (int t = 0; t < CAP; ++t) g[t] = 0.0f;

    for (int sb = 0; sb < nsb; ++sb) {
      const uint8_t *bp = w_row + (size_t)sb * 176;
      __half dh, mh;
      memcpy(&dh, bp, 2);
      memcpy(&mh, bp + 2, 2);
      const float d = __half2float(dh);
      const float dmin = __half2float(mh);
      const uint8_t *scales = bp + 4;
      const uint8_t *qh = bp + 16;
      const uint8_t *qs = bp + 48 + (cc << 5);
      uint8_t sc0, m0, sc1, m1;
      q4_q5k_scale_min(scales, 2 * cc, sc0, m0);
      q4_q5k_scale_min(scales, 2 * cc + 1, sc1, m1);
      const float d0 = d * (float)sc0, min0 = dmin * (float)m0;
      const float d1 = d * (float)sc1, min1 = dmin * (float)m1;
      const int r_base = (sb << 8) + (cc << 6) + l_base;

      float wl[16], wh[16];
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const int l = l_base + j;
        const uint8_t qb = qs[l];
        const uint8_t hb = qh[l];
        wl[j] = fmaf(d0, (float)((qb & 0xF) + ((hb & u1) ? 16 : 0)), -min0);
        wh[j] = fmaf(d1, (float)((qb >> 4) + ((hb & u2) ? 16 : 0)), -min1);
      }

      if constexpr (TOKENS > 0) {
#pragma unroll
        for (int t = 0; t < TOKENS; ++t) {
          const float *lt = s_lo + t * rank + r_base;
          float s = g[t];
#pragma unroll
          for (int j = 0; j < 16; ++j) {
            s = fmaf(lt[j], wl[j], s);
            s = fmaf(lt[32 + j], wh[j], s);
          }
          g[t] = s;
        }
      } else {
        for (int t = 0; t < nt; ++t) {
          const float *lt = s_lo + t * rank + r_base;
          float s = g[t];
#pragma unroll
          for (int j = 0; j < 16; ++j) {
            s = fmaf(lt[j], wl[j], s);
            s = fmaf(lt[32 + j], wh[j], s);
          }
          g[t] = s;
        }
      }
    }

    if constexpr (TOKENS > 0) {
#pragma unroll
      for (int t = 0; t < TOKENS; ++t) {
        float gv = g[t];
        gv += __shfl_xor_sync(0xffffffff, gv, 4);
        gv += __shfl_xor_sync(0xffffffff, gv, 2);
        gv += __shfl_xor_sync(0xffffffff, gv, 1);
        if (sub == 0) {
          const size_t x_idx = ((size_t)t * hc + c) * hidden + i;
          out_acc[t] = fmaf(q4_f(xn[x_idx]), q4_sigmoid(gv), out_acc[t]);
        }
      }
    } else {
      for (int t = 0; t < nt; ++t) {
        float gv = g[t];
        gv += __shfl_xor_sync(0xffffffff, gv, 4);
        gv += __shfl_xor_sync(0xffffffff, gv, 2);
        gv += __shfl_xor_sync(0xffffffff, gv, 1);
        if (sub == 0) {
          const size_t x_idx = ((size_t)t * hc + c) * hidden + i;
          out_acc[t] = fmaf(q4_f(xn[x_idx]), q4_sigmoid(gv), out_acc[t]);
        }
      }
    }
  }

  if (sub == 0) {
    const float inv_hc = 1.0f / (float)hc;
    if constexpr (TOKENS > 0) {
#pragma unroll
      for (int t = 0; t < TOKENS; ++t) out[(size_t)t * hidden + i] = q4_t<T>(out_acc[t] * inv_hc);
    } else {
      for (int t = 0; t < nt; ++t) out[(size_t)t * hidden + i] = q4_t<T>(out_acc[t] * inv_hc);
    }
  }
}

template <typename T>
static void launch_hc_down_inject_act_quant(
    const T *xn, const uint8_t *w_down, const uint8_t *w_inject,
    T *lo_out, T *inject_out, void *q8_scratch, int skip_quant, int tokens,
    int rank, int hc, int width, int quant_type, cudaStream_t s) {
  const int blocks = rank + (w_inject != nullptr ? hc : 0);
  const int threads = 256;
  if (quant_type == 8) {
    if (q8_scratch != nullptr) {
      Q4BlockQ8 *xn_q8 = reinterpret_cast<Q4BlockQ8 *>(q8_scratch);
      if (!skip_quant) {
        const int nb = width >> 5;
        dim3 qgrid((nb + 7) / 8, tokens, 1);
        q4_quantize_xn_q8_kernel<T><<<qgrid, 256, 0, s>>>(xn, xn_q8, tokens, width);
      }
      switch (tokens) {
        case 1: q4_hc_down_inject_act_q8_0_prequant_kernel<T, 1><<<blocks, threads, 0, s>>>(xn_q8, w_down, w_inject, lo_out, inject_out, 1, rank, hc, width); break;
        case 2: q4_hc_down_inject_act_q8_0_prequant_kernel<T, 2><<<blocks, threads, 0, s>>>(xn_q8, w_down, w_inject, lo_out, inject_out, 2, rank, hc, width); break;
        case 3: q4_hc_down_inject_act_q8_0_prequant_kernel<T, 3><<<blocks, threads, 0, s>>>(xn_q8, w_down, w_inject, lo_out, inject_out, 3, rank, hc, width); break;
        case 4: q4_hc_down_inject_act_q8_0_prequant_kernel<T, 4><<<blocks, threads, 0, s>>>(xn_q8, w_down, w_inject, lo_out, inject_out, 4, rank, hc, width); break;
        case 5: q4_hc_down_inject_act_q8_0_prequant_kernel<T, 5><<<blocks, threads, 0, s>>>(xn_q8, w_down, w_inject, lo_out, inject_out, 5, rank, hc, width); break;
        case 6: q4_hc_down_inject_act_q8_0_prequant_kernel<T, 6><<<blocks, threads, 0, s>>>(xn_q8, w_down, w_inject, lo_out, inject_out, 6, rank, hc, width); break;
        case 7: q4_hc_down_inject_act_q8_0_prequant_kernel<T, 7><<<blocks, threads, 0, s>>>(xn_q8, w_down, w_inject, lo_out, inject_out, 7, rank, hc, width); break;
        case 8: q4_hc_down_inject_act_q8_0_prequant_kernel<T, 8><<<blocks, threads, 0, s>>>(xn_q8, w_down, w_inject, lo_out, inject_out, 8, rank, hc, width); break;
        default: q4_hc_down_inject_act_q8_0_prequant_kernel<T, 0><<<blocks, threads, 0, s>>>(xn_q8, w_down, w_inject, lo_out, inject_out, tokens, rank, hc, width); break;
      }
      return;
    }
    switch (tokens) {
      case 1: q4_hc_down_inject_act_q8_0_kernel<T, 1><<<blocks, threads, 0, s>>>(xn, w_down, w_inject, lo_out, inject_out, 1, rank, hc, width); break;
      case 2: q4_hc_down_inject_act_q8_0_kernel<T, 2><<<blocks, threads, 0, s>>>(xn, w_down, w_inject, lo_out, inject_out, 2, rank, hc, width); break;
      case 3: q4_hc_down_inject_act_q8_0_kernel<T, 3><<<blocks, threads, 0, s>>>(xn, w_down, w_inject, lo_out, inject_out, 3, rank, hc, width); break;
      case 4: q4_hc_down_inject_act_q8_0_kernel<T, 4><<<blocks, threads, 0, s>>>(xn, w_down, w_inject, lo_out, inject_out, 4, rank, hc, width); break;
      case 5: q4_hc_down_inject_act_q8_0_kernel<T, 5><<<blocks, threads, 0, s>>>(xn, w_down, w_inject, lo_out, inject_out, 5, rank, hc, width); break;
      case 6: q4_hc_down_inject_act_q8_0_kernel<T, 6><<<blocks, threads, 0, s>>>(xn, w_down, w_inject, lo_out, inject_out, 6, rank, hc, width); break;
      case 7: q4_hc_down_inject_act_q8_0_kernel<T, 7><<<blocks, threads, 0, s>>>(xn, w_down, w_inject, lo_out, inject_out, 7, rank, hc, width); break;
      case 8: q4_hc_down_inject_act_q8_0_kernel<T, 8><<<blocks, threads, 0, s>>>(xn, w_down, w_inject, lo_out, inject_out, 8, rank, hc, width); break;
      default: q4_hc_down_inject_act_q8_0_kernel<T, 0><<<blocks, threads, 0, s>>>(xn, w_down, w_inject, lo_out, inject_out, tokens, rank, hc, width); break;
    }
  } else if (quant_type == 13) {
    switch (tokens) {
      case 1: q4_hc_down_inject_act_q5_k_kernel<T, 1><<<blocks, threads, 0, s>>>(xn, w_down, w_inject, lo_out, inject_out, 1, rank, hc, width); break;
      case 2: q4_hc_down_inject_act_q5_k_kernel<T, 2><<<blocks, threads, 0, s>>>(xn, w_down, w_inject, lo_out, inject_out, 2, rank, hc, width); break;
      case 3: q4_hc_down_inject_act_q5_k_kernel<T, 3><<<blocks, threads, 0, s>>>(xn, w_down, w_inject, lo_out, inject_out, 3, rank, hc, width); break;
      case 4: q4_hc_down_inject_act_q5_k_kernel<T, 4><<<blocks, threads, 0, s>>>(xn, w_down, w_inject, lo_out, inject_out, 4, rank, hc, width); break;
      case 5: q4_hc_down_inject_act_q5_k_kernel<T, 5><<<blocks, threads, 0, s>>>(xn, w_down, w_inject, lo_out, inject_out, 5, rank, hc, width); break;
      case 6: q4_hc_down_inject_act_q5_k_kernel<T, 6><<<blocks, threads, 0, s>>>(xn, w_down, w_inject, lo_out, inject_out, 6, rank, hc, width); break;
      case 7: q4_hc_down_inject_act_q5_k_kernel<T, 7><<<blocks, threads, 0, s>>>(xn, w_down, w_inject, lo_out, inject_out, 7, rank, hc, width); break;
      case 8: q4_hc_down_inject_act_q5_k_kernel<T, 8><<<blocks, threads, 0, s>>>(xn, w_down, w_inject, lo_out, inject_out, 8, rank, hc, width); break;
      default: q4_hc_down_inject_act_q5_k_kernel<T, 0><<<blocks, threads, 0, s>>>(xn, w_down, w_inject, lo_out, inject_out, tokens, rank, hc, width); break;
    }
  }
}

template <typename T>
static void launch_hc_up_mix_quant(
    const T *xn, const T *lo, const uint8_t *w_up, T *out,
    int tokens, int rank, int hc, int hidden, int quant_type, cudaStream_t s) {
  const size_t smem = (quant_type == 14)
      ? ((size_t)tokens * (size_t)(rank >> 4) * sizeof(Q4LoQ8_16))
      : ((size_t)tokens * (size_t)rank * sizeof(float));
  const int threads = 128;
  const int blocks = (hidden + 15) / 16;
  if (quant_type == 14) {
    switch (tokens) {
      case 1: q4_hc_up_mix_q6_k_kernel<T, 1><<<blocks, threads, smem, s>>>(xn, lo, w_up, out, 1, rank, hc, hidden); break;
      case 2: q4_hc_up_mix_q6_k_kernel<T, 2><<<blocks, threads, smem, s>>>(xn, lo, w_up, out, 2, rank, hc, hidden); break;
      case 3: q4_hc_up_mix_q6_k_kernel<T, 3><<<blocks, threads, smem, s>>>(xn, lo, w_up, out, 3, rank, hc, hidden); break;
      case 4: q4_hc_up_mix_q6_k_kernel<T, 4><<<blocks, threads, smem, s>>>(xn, lo, w_up, out, 4, rank, hc, hidden); break;
      case 5: q4_hc_up_mix_q6_k_kernel<T, 5><<<blocks, threads, smem, s>>>(xn, lo, w_up, out, 5, rank, hc, hidden); break;
      case 6: q4_hc_up_mix_q6_k_kernel<T, 6><<<blocks, threads, smem, s>>>(xn, lo, w_up, out, 6, rank, hc, hidden); break;
      case 7: q4_hc_up_mix_q6_k_kernel<T, 7><<<blocks, threads, smem, s>>>(xn, lo, w_up, out, 7, rank, hc, hidden); break;
      case 8: q4_hc_up_mix_q6_k_kernel<T, 8><<<blocks, threads, smem, s>>>(xn, lo, w_up, out, 8, rank, hc, hidden); break;
      default: q4_hc_up_mix_q6_k_kernel<T, 0><<<blocks, threads, smem, s>>>(xn, lo, w_up, out, tokens, rank, hc, hidden); break;
    }
  } else if (quant_type == 8) {
    switch (tokens) {
      case 1: q4_hc_up_mix_q8_0_kernel<T, 1><<<blocks, threads, smem, s>>>(xn, lo, w_up, out, 1, rank, hc, hidden); break;
      case 2: q4_hc_up_mix_q8_0_kernel<T, 2><<<blocks, threads, smem, s>>>(xn, lo, w_up, out, 2, rank, hc, hidden); break;
      case 3: q4_hc_up_mix_q8_0_kernel<T, 3><<<blocks, threads, smem, s>>>(xn, lo, w_up, out, 3, rank, hc, hidden); break;
      case 4: q4_hc_up_mix_q8_0_kernel<T, 4><<<blocks, threads, smem, s>>>(xn, lo, w_up, out, 4, rank, hc, hidden); break;
      case 5: q4_hc_up_mix_q8_0_kernel<T, 5><<<blocks, threads, smem, s>>>(xn, lo, w_up, out, 5, rank, hc, hidden); break;
      case 6: q4_hc_up_mix_q8_0_kernel<T, 6><<<blocks, threads, smem, s>>>(xn, lo, w_up, out, 6, rank, hc, hidden); break;
      case 7: q4_hc_up_mix_q8_0_kernel<T, 7><<<blocks, threads, smem, s>>>(xn, lo, w_up, out, 7, rank, hc, hidden); break;
      case 8: q4_hc_up_mix_q8_0_kernel<T, 8><<<blocks, threads, smem, s>>>(xn, lo, w_up, out, 8, rank, hc, hidden); break;
      default: q4_hc_up_mix_q8_0_kernel<T, 0><<<blocks, threads, smem, s>>>(xn, lo, w_up, out, tokens, rank, hc, hidden); break;
    }
  } else if (quant_type == 13) {
    switch (tokens) {
      case 1: q4_hc_up_mix_q5_k_kernel<T, 1><<<blocks, threads, smem, s>>>(xn, lo, w_up, out, 1, rank, hc, hidden); break;
      case 2: q4_hc_up_mix_q5_k_kernel<T, 2><<<blocks, threads, smem, s>>>(xn, lo, w_up, out, 2, rank, hc, hidden); break;
      case 3: q4_hc_up_mix_q5_k_kernel<T, 3><<<blocks, threads, smem, s>>>(xn, lo, w_up, out, 3, rank, hc, hidden); break;
      case 4: q4_hc_up_mix_q5_k_kernel<T, 4><<<blocks, threads, smem, s>>>(xn, lo, w_up, out, 4, rank, hc, hidden); break;
      case 5: q4_hc_up_mix_q5_k_kernel<T, 5><<<blocks, threads, smem, s>>>(xn, lo, w_up, out, 5, rank, hc, hidden); break;
      case 6: q4_hc_up_mix_q5_k_kernel<T, 6><<<blocks, threads, smem, s>>>(xn, lo, w_up, out, 6, rank, hc, hidden); break;
      case 7: q4_hc_up_mix_q5_k_kernel<T, 7><<<blocks, threads, smem, s>>>(xn, lo, w_up, out, 7, rank, hc, hidden); break;
      case 8: q4_hc_up_mix_q5_k_kernel<T, 8><<<blocks, threads, smem, s>>>(xn, lo, w_up, out, 8, rank, hc, hidden); break;
      default: q4_hc_up_mix_q5_k_kernel<T, 0><<<blocks, threads, smem, s>>>(xn, lo, w_up, out, tokens, rank, hc, hidden); break;
    }
  }
}

extern "C" void naiwa_qwen4_hc_down_inject_act_quant(
    const void *xn, const void *w_down, const void *w_inject,
    void *lo_out, void *inject_out, void *q8_scratch, int skip_quant,
    int tokens, int rank, int hc, int width, int dtype, int quant_type,
    int64_t stream) {
  if (tokens <= 0 || tokens > Q4_HC_MAX_TOKENS) return;
  const cudaStream_t s = (cudaStream_t)stream;
  if (dtype == 0) {
    launch_hc_down_inject_act_quant((const __half *)xn, (const uint8_t *)w_down,
        (const uint8_t *)w_inject, (__half *)lo_out, (__half *)inject_out,
        q8_scratch, skip_quant, tokens, rank, hc, width, quant_type, s);
  } else if (dtype == 1) {
    launch_hc_down_inject_act_quant((const __nv_bfloat16 *)xn, (const uint8_t *)w_down,
        (const uint8_t *)w_inject, (__nv_bfloat16 *)lo_out, (__nv_bfloat16 *)inject_out,
        q8_scratch, skip_quant, tokens, rank, hc, width, quant_type, s);
  } else {
    launch_hc_down_inject_act_quant((const float *)xn, (const uint8_t *)w_down,
        (const uint8_t *)w_inject, (float *)lo_out, (float *)inject_out,
        q8_scratch, skip_quant, tokens, rank, hc, width, quant_type, s);
  }
}

extern "C" void naiwa_qwen4_hc_up_mix_quant(
    const void *xn, const void *lo, const void *w_up, void *out,
    int tokens, int rank, int hc, int hidden,
    int dtype, int quant_type, int64_t stream) {
  if (tokens <= 0 || tokens > Q4_HC_MAX_TOKENS) return;
  const cudaStream_t s = (cudaStream_t)stream;
  if (dtype == 0) {
    launch_hc_up_mix_quant((const __half *)xn, (const __half *)lo,
        (const uint8_t *)w_up, (__half *)out, tokens, rank, hc, hidden, quant_type, s);
  } else if (dtype == 1) {
    launch_hc_up_mix_quant((const __nv_bfloat16 *)xn, (const __nv_bfloat16 *)lo,
        (const uint8_t *)w_up, (__nv_bfloat16 *)out, tokens, rank, hc, hidden, quant_type, s);
  } else {
    launch_hc_up_mix_quant((const float *)xn, (const float *)lo,
        (const uint8_t *)w_up, (float *)out, tokens, rank, hc, hidden, quant_type, s);
  }
}

// Fused shared-expert gated residual add: out[t, i] = routed[t, i] + shared[t, i] * sigmoid(gate[t]).
// Supports routed in either T or F32 (eliminating separate cast_f32_bf16 on MoE decode).
template <typename T, typename RoutedT>
static __global__ void q4_gated_add_kernel(
    const RoutedT *__restrict__ routed,
    const T *__restrict__ shared,
    const T *__restrict__ gate,
    T *__restrict__ out,
    int rows,
    int hidden) {
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t total = (size_t)rows * hidden;
  if (idx >= total) return;
  const int t = (int)(idx / hidden);
  const float g = q4_sigmoid(q4_f(gate[t]));
  out[idx] = q4_t<T>(fmaf(q4_f(shared[idx]), g, q4_f(routed[idx])));
}

extern "C" void naiwa_qwen4_gated_add(
    const void *routed, const void *shared, const void *gate, void *out,
    int rows, int hidden, int dtype, int routed_is_f32, int64_t stream) {
  const size_t total = (size_t)rows * hidden;
  if (total == 0) return;
  const int threads = 256;
  const int blocks = (int)((total + threads - 1) / threads);
  const cudaStream_t s = (cudaStream_t)stream;
  if (routed_is_f32) {
    if (dtype == 0) {
      q4_gated_add_kernel<__half, float><<<blocks, threads, 0, s>>>((const float *)routed, (const __half *)shared, (const __half *)gate, (__half *)out, rows, hidden);
    } else if (dtype == 1) {
      q4_gated_add_kernel<__nv_bfloat16, float><<<blocks, threads, 0, s>>>((const float *)routed, (const __nv_bfloat16 *)shared, (const __nv_bfloat16 *)gate, (__nv_bfloat16 *)out, rows, hidden);
    } else {
      q4_gated_add_kernel<float, float><<<blocks, threads, 0, s>>>((const float *)routed, (const float *)shared, (const float *)gate, (float *)out, rows, hidden);
    }
  } else {
    if (dtype == 0) {
      q4_gated_add_kernel<__half, __half><<<blocks, threads, 0, s>>>((const __half *)routed, (const __half *)shared, (const __half *)gate, (__half *)out, rows, hidden);
    } else if (dtype == 1) {
      q4_gated_add_kernel<__nv_bfloat16, __nv_bfloat16><<<blocks, threads, 0, s>>>((const __nv_bfloat16 *)routed, (const __nv_bfloat16 *)shared, (const __nv_bfloat16 *)gate, (__nv_bfloat16 *)out, rows, hidden);
    } else {
      q4_gated_add_kernel<float, float><<<blocks, threads, 0, s>>>((const float *)routed, (const float *)shared, (const float *)gate, (float *)out, rows, hidden);
    }
  }
}

// Fused MoE router GEMV + shared_expert_gate dot product in one launch (small batch <= 8).
// For `n_tokens <= 4`, reads each weight row ONCE across all tokens (3x less HBM traffic on MTP!).
template <typename T, int NTOK>
static __global__ void q4_router_and_shexp_gate_gemv_multi_kernel(
    const T *__restrict__ xs,
    const T *__restrict__ w_router,
    const T *__restrict__ w_shexp,
    T *__restrict__ router_out,
    T *__restrict__ shexp_out,
    int n_experts,
    int hidden) {
  __shared__ float smem[NTOK][4];
  const int row = blockIdx.x;
  const int tid = threadIdx.x; // 0..127
  const int lane = tid & 31;
  const int warp = tid >> 5;
  if (row > n_experts) return;

  const T *wp = (row < n_experts) ? (w_router + (size_t)row * hidden) : w_shexp;
  float acc[NTOK];
#pragma unroll
  for (int t = 0; t < NTOK; ++t) acc[t] = 0.0f;

  const int vec_n = hidden >> 3;
  for (int g = tid; g < vec_n; g += 128) {
    float wv[8];
    q4_load8(wp + (g << 3), wv);
#pragma unroll
    for (int t = 0; t < NTOK; ++t) {
      float xv[8];
      q4_load8(xs + (size_t)t * hidden + (g << 3), xv);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        acc[t] = fmaf(xv[i], wv[i], acc[t]);
      }
    }
  }
#pragma unroll
  for (int t = 0; t < NTOK; ++t) {
    acc[t] = q4_warp_sum(acc[t]);
    if (lane == 0) smem[t][warp] = acc[t];
  }
  __syncthreads();
  if (warp == 0) {
#pragma unroll
    for (int t = 0; t < NTOK; ++t) {
      float v = (lane < 4) ? smem[t][lane] : 0.0f;
      v += __shfl_xor_sync(0xffffffff, v, 2);
      v += __shfl_xor_sync(0xffffffff, v, 1);
      if (lane == 0) {
        if (row < n_experts) {
          router_out[(size_t)t * n_experts + row] = q4_t<T>(v);
        } else {
          shexp_out[t] = q4_t<T>(v);
        }
      }
    }
  }
}

template <typename T>
static __global__ void q4_router_and_shexp_gate_gemv_kernel(
    const T *__restrict__ xs,
    const T *__restrict__ w_router,
    const T *__restrict__ w_shexp,
    T *__restrict__ router_out,
    T *__restrict__ shexp_out,
    int n_tokens,
    int n_experts,
    int hidden) {
  __shared__ float smem[4];
  const int row = blockIdx.x;
  const int t = blockIdx.y;
  const int tid = threadIdx.x; // 0..127
  const int lane = tid & 31;
  const int warp = tid >> 5;
  if (t >= n_tokens || row > n_experts) return;

  const T *xp = xs + (size_t)t * hidden;
  const T *wp = (row < n_experts) ? (w_router + (size_t)row * hidden) : w_shexp;

  float acc = 0.0f;
  const int vec_n = hidden >> 3;
  for (int g = tid; g < vec_n; g += 128) {
    float xv[8], wv[8];
    q4_load8(xp + (g << 3), xv);
    q4_load8(wp + (g << 3), wv);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc = fmaf(xv[i], wv[i], acc);
    }
  }
  acc = q4_warp_sum(acc);
  if (lane == 0) smem[warp] = acc;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 4) ? smem[lane] : 0.0f;
    v += __shfl_xor_sync(0xffffffff, v, 2);
    v += __shfl_xor_sync(0xffffffff, v, 1);
    if (lane == 0) {
      if (row < n_experts) {
        router_out[(size_t)t * n_experts + row] = q4_t<T>(v);
      } else {
        shexp_out[t] = q4_t<T>(v);
      }
    }
  }
}

template <typename T>
static inline void launch_router_and_shexp(
    const T *xs, const T *w_router, const T *w_shexp,
    T *router_out, T *shexp_out, int n_tokens, int n_experts, int hidden,
    cudaStream_t s) {
  if (n_tokens == 1) {
    q4_router_and_shexp_gate_gemv_multi_kernel<T, 1><<<n_experts + 1, 128, 0, s>>>(
        xs, w_router, w_shexp, router_out, shexp_out, n_experts, hidden);
  } else if (n_tokens == 2) {
    q4_router_and_shexp_gate_gemv_multi_kernel<T, 2><<<n_experts + 1, 128, 0, s>>>(
        xs, w_router, w_shexp, router_out, shexp_out, n_experts, hidden);
  } else if (n_tokens == 3) {
    q4_router_and_shexp_gate_gemv_multi_kernel<T, 3><<<n_experts + 1, 128, 0, s>>>(
        xs, w_router, w_shexp, router_out, shexp_out, n_experts, hidden);
  } else if (n_tokens == 4) {
    q4_router_and_shexp_gate_gemv_multi_kernel<T, 4><<<n_experts + 1, 128, 0, s>>>(
        xs, w_router, w_shexp, router_out, shexp_out, n_experts, hidden);
  } else {
    dim3 grid(n_experts + 1, n_tokens, 1);
    q4_router_and_shexp_gate_gemv_kernel<T><<<grid, 128, 0, s>>>(
        xs, w_router, w_shexp, router_out, shexp_out, n_tokens, n_experts, hidden);
  }
}

extern "C" void naiwa_qwen4_router_and_shexp_gate_gemv(
    const void *xs, const void *w_router, const void *w_shexp,
    void *router_out, void *shexp_out, int n_tokens, int n_experts, int hidden,
    int dtype, int64_t stream) {
  if (n_tokens <= 0 || n_experts <= 0) return;
  const cudaStream_t s = (cudaStream_t)stream;
  if (dtype == 0) {
    launch_router_and_shexp<__half>(
        (const __half *)xs, (const __half *)w_router, (const __half *)w_shexp,
        (__half *)router_out, (__half *)shexp_out, n_tokens, n_experts, hidden, s);
  } else if (dtype == 1) {
    launch_router_and_shexp<__nv_bfloat16>(
        (const __nv_bfloat16 *)xs, (const __nv_bfloat16 *)w_router,
        (const __nv_bfloat16 *)w_shexp, (__nv_bfloat16 *)router_out,
        (__nv_bfloat16 *)shexp_out, n_tokens, n_experts, hidden, s);
  } else {
    launch_router_and_shexp<float>(
        (const float *)xs, (const float *)w_router, (const float *)w_shexp,
        (float *)router_out, (float *)shexp_out, n_tokens, n_experts, hidden, s);
  }
}

// Fast 2-stage multi-block argmax over [rows, vocab] with deterministic lowest-index tie-break.
// Runs in ~5 us on [1, 248320] BF16 (vs ~135 us single-block argmax).
#define Q4_ARGMAX_BLOCKS 256

template <typename T>
static __global__ void q4_argmax_stage1_kernel(
    const T *__restrict__ logits,
    float *__restrict__ part_val,
    unsigned int *__restrict__ part_idx,
    int vocab) {
  __shared__ float s_val[8];
  __shared__ unsigned int s_idx[8];
  const int row = blockIdx.y;
  const int blk = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const T *in = logits + (size_t)row * vocab;

  float bv = -FLT_MAX;
  unsigned int bi = 0xffffffffu;
  const int stride = Q4_ARGMAX_BLOCKS * 256;
  for (int i = blk * 256 + tid; i < vocab; i += stride) {
    const float v = q4_f(in[i]);
    const unsigned int ui = (unsigned int)i;
    if (v > bv || (v == bv && ui < bi)) {
      bv = v;
      bi = ui;
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffff, bv, o);
    const unsigned int oi = __shfl_xor_sync(0xffffffff, bi, o);
    if (ov > bv || (ov == bv && oi < bi)) {
      bv = ov;
      bi = oi;
    }
  }
  if (lane == 0) {
    s_val[warp] = bv;
    s_idx[warp] = bi;
  }
  __syncthreads();
  if (warp == 0) {
    float wv = (lane < 8) ? s_val[lane] : -FLT_MAX;
    unsigned int wi = (lane < 8) ? s_idx[lane] : 0xffffffffu;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffff, wv, o);
      const unsigned int oi = __shfl_xor_sync(0xffffffff, wi, o);
      if (ov > wv || (ov == wv && oi < wi)) {
        wv = ov;
        wi = oi;
      }
    }
    if (lane == 0) {
      part_val[(size_t)row * Q4_ARGMAX_BLOCKS + blk] = wv;
      part_idx[(size_t)row * Q4_ARGMAX_BLOCKS + blk] = wi;
    }
  }
}

static __global__ void q4_argmax_stage2_kernel(
    const float *__restrict__ part_val,
    const unsigned int *__restrict__ part_idx,
    unsigned int *__restrict__ out_ids) {
  __shared__ float s_val[8];
  __shared__ unsigned int s_idx[8];
  const int row = blockIdx.x;
  const int tid = threadIdx.x; // 0..255
  const int lane = tid & 31;
  const int warp = tid >> 5;
  float bv = part_val[(size_t)row * Q4_ARGMAX_BLOCKS + tid];
  unsigned int bi = part_idx[(size_t)row * Q4_ARGMAX_BLOCKS + tid];
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffff, bv, o);
    const unsigned int oi = __shfl_xor_sync(0xffffffff, bi, o);
    if (ov > bv || (ov == bv && oi < bi)) {
      bv = ov;
      bi = oi;
    }
  }
  if (lane == 0) {
    s_val[warp] = bv;
    s_idx[warp] = bi;
  }
  __syncthreads();
  if (warp == 0) {
    float wv = (lane < 8) ? s_val[lane] : -FLT_MAX;
    unsigned int wi = (lane < 8) ? s_idx[lane] : 0xffffffffu;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffff, wv, o);
      const unsigned int oi = __shfl_xor_sync(0xffffffff, wi, o);
      if (ov > wv || (ov == wv && oi < wi)) {
        wv = ov;
        wi = oi;
      }
    }
    if (lane == 0) {
      out_ids[row] = wi;
    }
  }
}

extern "C" void naiwa_qwen4_argmax_rows(
    const void *logits, void *scratch, unsigned int *out_ids,
    int rows, int vocab, int dtype, int64_t stream) {
  if (rows <= 0 || vocab <= 0) return;
  const cudaStream_t s = (cudaStream_t)stream;
  float *part_val = (float *)scratch;
  unsigned int *part_idx = (unsigned int *)(part_val + (size_t)rows * Q4_ARGMAX_BLOCKS);
  dim3 g1(Q4_ARGMAX_BLOCKS, rows, 1);
  if (dtype == 0) {
    q4_argmax_stage1_kernel<__half><<<g1, 256, 0, s>>>((const __half *)logits, part_val, part_idx, vocab);
  } else if (dtype == 1) {
    q4_argmax_stage1_kernel<__nv_bfloat16><<<g1, 256, 0, s>>>((const __nv_bfloat16 *)logits, part_val, part_idx, vocab);
  } else {
    q4_argmax_stage1_kernel<float><<<g1, 256, 0, s>>>((const float *)logits, part_val, part_idx, vocab);
  }
  q4_argmax_stage2_kernel<<<rows, 256, 0, s>>>(part_val, part_idx, out_ids);
}

// 2-stage multi-block argmax + exact top-1 softmax probability (`1 / sum(exp(x_i - max))`)
// in a single pass over `[rows, vocab]`, used for confidence-adaptive MTP speculative drafting.
template <typename T>
static __global__ void q4_argmax_prob_stage1_kernel(
    const T *__restrict__ logits,
    float *__restrict__ part_val,
    unsigned int *__restrict__ part_idx,
    float *__restrict__ part_sum,
    int vocab) {
  __shared__ float s_val[8];
  __shared__ unsigned int s_idx[8];
  __shared__ float s_sum[8];
  const int row = blockIdx.y;
  const int blk = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const T *in = logits + (size_t)row * vocab;

  float bv = -FLT_MAX;
  unsigned int bi = 0xffffffffu;
  float bs = 0.0f;
  const int stride = Q4_ARGMAX_BLOCKS * 256;
  for (int i = blk * 256 + tid; i < vocab; i += stride) {
    const float v = q4_f(in[i]);
    const unsigned int ui = (unsigned int)i;
    if (v > bv) {
      bs = (bv == -FLT_MAX) ? 1.0f : fmaf(bs, __expf(bv - v), 1.0f);
      bv = v;
      bi = ui;
    } else {
      bs += __expf(v - bv);
      if (v == bv && ui < bi) bi = ui;
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffff, bv, o);
    const unsigned int oi = __shfl_xor_sync(0xffffffff, bi, o);
    const float os = __shfl_xor_sync(0xffffffff, bs, o);
    if (ov == -FLT_MAX) {
      // keep bv, bi, bs
    } else if (bv == -FLT_MAX) {
      bv = ov; bi = oi; bs = os;
    } else if (ov > bv) {
      bs = fmaf(bs, __expf(bv - ov), os);
      bv = ov; bi = oi;
    } else {
      bs = fmaf(os, __expf(ov - bv), bs);
      if (ov == bv && oi < bi) bi = oi;
    }
  }
  if (lane == 0) {
    s_val[warp] = bv;
    s_idx[warp] = bi;
    s_sum[warp] = bs;
  }
  __syncthreads();
  if (warp == 0) {
    float wv = (lane < 8) ? s_val[lane] : -FLT_MAX;
    unsigned int wi = (lane < 8) ? s_idx[lane] : 0xffffffffu;
    float ws = (lane < 8) ? s_sum[lane] : 0.0f;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffff, wv, o);
      const unsigned int oi = __shfl_xor_sync(0xffffffff, wi, o);
      const float os = __shfl_xor_sync(0xffffffff, ws, o);
      if (ov == -FLT_MAX) {
      } else if (wv == -FLT_MAX) {
        wv = ov; wi = oi; ws = os;
      } else if (ov > wv) {
        ws = fmaf(ws, __expf(wv - ov), os);
        wv = ov; wi = oi;
      } else {
        ws = fmaf(os, __expf(ov - wv), ws);
        if (ov == wv && oi < wi) wi = oi;
      }
    }
    if (lane == 0) {
      part_val[(size_t)row * Q4_ARGMAX_BLOCKS + blk] = wv;
      part_idx[(size_t)row * Q4_ARGMAX_BLOCKS + blk] = wi;
      part_sum[(size_t)row * Q4_ARGMAX_BLOCKS + blk] = ws;
    }
  }
}

static __global__ void q4_argmax_prob_stage2_kernel(
    const float *__restrict__ part_val,
    const unsigned int *__restrict__ part_idx,
    const float *__restrict__ part_sum,
    unsigned int *__restrict__ out_ids,
    float *__restrict__ out_probs) {
  __shared__ float s_val[8];
  __shared__ unsigned int s_idx[8];
  __shared__ float s_sum[8];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  float bv = part_val[(size_t)row * Q4_ARGMAX_BLOCKS + tid];
  unsigned int bi = part_idx[(size_t)row * Q4_ARGMAX_BLOCKS + tid];
  float bs = part_sum[(size_t)row * Q4_ARGMAX_BLOCKS + tid];
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffff, bv, o);
    const unsigned int oi = __shfl_xor_sync(0xffffffff, bi, o);
    const float os = __shfl_xor_sync(0xffffffff, bs, o);
    if (ov == -FLT_MAX) {
    } else if (bv == -FLT_MAX) {
      bv = ov; bi = oi; bs = os;
    } else if (ov > bv) {
      bs = fmaf(bs, __expf(bv - ov), os);
      bv = ov; bi = oi;
    } else {
      bs = fmaf(os, __expf(ov - bv), bs);
      if (ov == bv && oi < bi) bi = oi;
    }
  }
  if (lane == 0) {
    s_val[warp] = bv;
    s_idx[warp] = bi;
    s_sum[warp] = bs;
  }
  __syncthreads();
  if (warp == 0) {
    float wv = (lane < 8) ? s_val[lane] : -FLT_MAX;
    unsigned int wi = (lane < 8) ? s_idx[lane] : 0xffffffffu;
    float ws = (lane < 8) ? s_sum[lane] : 0.0f;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffff, wv, o);
      const unsigned int oi = __shfl_xor_sync(0xffffffff, wi, o);
      const float os = __shfl_xor_sync(0xffffffff, ws, o);
      if (ov == -FLT_MAX) {
      } else if (wv == -FLT_MAX) {
        wv = ov; wi = oi; ws = os;
      } else if (ov > wv) {
        ws = fmaf(ws, __expf(wv - ov), os);
        wv = ov; wi = oi;
      } else {
        ws = fmaf(os, __expf(ov - wv), ws);
        if (ov == wv && oi < wi) wi = oi;
      }
    }
    if (lane == 0) {
      out_ids[row] = wi;
      out_probs[row] = (ws > 0.0f) ? (1.0f / ws) : 0.0f;
    }
  }
}

extern "C" void naiwa_qwen4_argmax_rows_with_prob(
    const void *logits, void *scratch, unsigned int *out_ids, float *out_probs,
    int rows, int vocab, int dtype, int64_t stream) {
  cudaStream_t s = (cudaStream_t)stream;
  float *part_val = (float *)scratch;
  unsigned int *part_idx = (unsigned int *)(part_val + (size_t)rows * Q4_ARGMAX_BLOCKS);
  float *part_sum = (float *)(part_idx + (size_t)rows * Q4_ARGMAX_BLOCKS);
  dim3 g1(Q4_ARGMAX_BLOCKS, rows, 1);
  if (dtype == 0) {
    q4_argmax_prob_stage1_kernel<__half><<<g1, 256, 0, s>>>(
        (const __half *)logits, part_val, part_idx, part_sum, vocab);
  } else if (dtype == 1) {
    q4_argmax_prob_stage1_kernel<__nv_bfloat16><<<g1, 256, 0, s>>>(
        (const __nv_bfloat16 *)logits, part_val, part_idx, part_sum, vocab);
  } else {
    q4_argmax_prob_stage1_kernel<float><<<g1, 256, 0, s>>>(
        (const float *)logits, part_val, part_idx, part_sum, vocab);
  }
  q4_argmax_prob_stage2_kernel<<<rows, 256, 0, s>>>(
      part_val, part_idx, part_sum, out_ids, out_probs);
}

// 2-stage multi-block top-3 + exact softmax probabilities (`exp(v_k - v0) / sum_exp`) in one
// pass over `[rows, vocab]`, powering zero-extra-draft Top-2/Top-3 Tree Speculation on `blk.40`.
struct Q4Top3 {
  float v[3];
  unsigned int idx[3];
  float sum; // sum(exp(x - v[0]))
};

static __device__ __forceinline__ bool q4_better(float va, unsigned int ia, float vb, unsigned int ib) {
  return (va > vb) || (va == vb && ia < ib);
}

static __device__ __forceinline__ void q4_top3_insert(Q4Top3 &t, float v, unsigned int idx) {
  if (idx == 0xffffffffu || v == -FLT_MAX) return;
  if (q4_better(v, idx, t.v[0], t.idx[0])) {
    t.v[2] = t.v[1]; t.idx[2] = t.idx[1];
    t.v[1] = t.v[0]; t.idx[1] = t.idx[0];
    t.v[0] = v;      t.idx[0] = idx;
  } else if (q4_better(v, idx, t.v[1], t.idx[1])) {
    t.v[2] = t.v[1]; t.idx[2] = t.idx[1];
    t.v[1] = v;      t.idx[1] = idx;
  } else if (q4_better(v, idx, t.v[2], t.idx[2])) {
    t.v[2] = v;      t.idx[2] = idx;
  }
}

static __device__ __forceinline__ Q4Top3 q4_top3_merge(Q4Top3 a, const Q4Top3 &b) {
  if (b.v[0] == -FLT_MAX) return a;
  if (a.v[0] == -FLT_MAX) return b;
  const float old_max_a = a.v[0];
  const float old_max_b = b.v[0];
  const float new_max = fmaxf(old_max_a, old_max_b);
  const float new_sum = fmaf(a.sum, __expf(old_max_a - new_max), b.sum * __expf(old_max_b - new_max));
  q4_top3_insert(a, b.v[0], b.idx[0]);
  q4_top3_insert(a, b.v[1], b.idx[1]);
  q4_top3_insert(a, b.v[2], b.idx[2]);
  a.sum = new_sum;
  return a;
}

static __device__ __forceinline__ Q4Top3 q4_top3_shfl_xor(const Q4Top3 &t, int offset) {
  Q4Top3 o;
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    o.v[k] = __shfl_xor_sync(0xffffffff, t.v[k], offset);
    o.idx[k] = __shfl_xor_sync(0xffffffff, t.idx[k], offset);
  }
  o.sum = __shfl_xor_sync(0xffffffff, t.sum, offset);
  return o;
}

template <typename T>
static __global__ void q4_topk3_prob_stage1_kernel(
    const T *__restrict__ logits,
    Q4Top3 *__restrict__ parts,
    int vocab) {
  __shared__ Q4Top3 smem[8];
  const int row = blockIdx.y;
  const int blk = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const T *in = logits + (size_t)row * vocab;

  Q4Top3 cur;
  cur.v[0] = cur.v[1] = cur.v[2] = -FLT_MAX;
  cur.idx[0] = cur.idx[1] = cur.idx[2] = 0xffffffffu;
  cur.sum = 0.0f;

  const int stride = Q4_ARGMAX_BLOCKS * 256;
  for (int i = blk * 256 + tid; i < vocab; i += stride) {
    const float v = q4_f(in[i]);
    const unsigned int ui = (unsigned int)i;
    if (v > cur.v[0]) {
      cur.sum = (cur.v[0] == -FLT_MAX) ? 1.0f : fmaf(cur.sum, __expf(cur.v[0] - v), 1.0f);
    } else {
      cur.sum += __expf(v - cur.v[0]);
    }
    q4_top3_insert(cur, v, ui);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    cur = q4_top3_merge(cur, q4_top3_shfl_xor(cur, o));
  }
  if (lane == 0) smem[warp] = cur;
  __syncthreads();
  if (warp == 0) {
    Q4Top3 w;
    if (lane < 8) {
      w = smem[lane];
    } else {
      w.v[0] = w.v[1] = w.v[2] = -FLT_MAX;
      w.idx[0] = w.idx[1] = w.idx[2] = 0xffffffffu;
      w.sum = 0.0f;
    }
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
      w = q4_top3_merge(w, q4_top3_shfl_xor(w, o));
    }
    if (lane == 0) {
      parts[(size_t)row * Q4_ARGMAX_BLOCKS + blk] = w;
    }
  }
}

static __global__ void q4_topk3_prob_stage2_kernel(
    const Q4Top3 *__restrict__ parts,
    unsigned int *__restrict__ out_packed6) {
  __shared__ Q4Top3 smem[8];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  Q4Top3 cur = parts[(size_t)row * Q4_ARGMAX_BLOCKS + tid];
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    cur = q4_top3_merge(cur, q4_top3_shfl_xor(cur, o));
  }
  if (lane == 0) smem[warp] = cur;
  __syncthreads();
  if (warp == 0) {
    Q4Top3 w;
    if (lane < 8) {
      w = smem[lane];
    } else {
      w.v[0] = w.v[1] = w.v[2] = -FLT_MAX;
      w.idx[0] = w.idx[1] = w.idx[2] = 0xffffffffu;
      w.sum = 0.0f;
    }
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
      w = q4_top3_merge(w, q4_top3_shfl_xor(w, o));
    }
    if (lane == 0) {
      const float inv = (w.sum > 0.0f) ? (1.0f / w.sum) : 0.0f;
      unsigned int *dst = out_packed6 + (size_t)row * 6;
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        const float pk = (w.v[k] > -1e30f) ? (__expf(w.v[k] - w.v[0]) * inv) : 0.0f;
        dst[2 * k + 0] = w.idx[k];
        dst[2 * k + 1] = __float_as_uint(pk);
      }
    }
  }
}

extern "C" void naiwa_qwen4_topk3_rows_with_prob(
    const void *logits, void *scratch, unsigned int *out_packed6,
    int rows, int vocab, int dtype, int64_t stream) {
  cudaStream_t s = (cudaStream_t)stream;
  Q4Top3 *parts = (Q4Top3 *)scratch;
  dim3 g1(Q4_ARGMAX_BLOCKS, rows, 1);
  if (dtype == 0) {
    q4_topk3_prob_stage1_kernel<__half><<<g1, 256, 0, s>>>((const __half *)logits, parts, vocab);
  } else if (dtype == 1) {
    q4_topk3_prob_stage1_kernel<__nv_bfloat16><<<g1, 256, 0, s>>>((const __nv_bfloat16 *)logits, parts, vocab);
  } else {
    q4_topk3_prob_stage1_kernel<float><<<g1, 256, 0, s>>>((const float *)logits, parts, vocab);
  }
  q4_topk3_prob_stage2_kernel<<<rows, 256, 0, s>>>(parts, out_packed6);
}

// Fast 2-stage multi-block top-K (k <= 32) over [rows, vocab] returning sorted descending
// (ids [rows, k] u32, vals [rows, k] f32) with lowest-id tie breaking.
static constexpr int Q4_TOPK_MAX_CHUNKS = 256;

static __device__ __forceinline__ bool q4_kv_better(
    float av, unsigned int ai, float bv, unsigned int bi) {
  return (av > bv) || (av == bv && ai < bi);
}

static __device__ __forceinline__ void q4_block_argmax_256(
    float val, unsigned int idx, float *sv, unsigned int *si,
    float &out_val, unsigned int &out_idx) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, val, o);
    unsigned int oi = __shfl_xor_sync(0xffffffffu, idx, o);
    if (q4_kv_better(ov, oi, val, idx)) {
      val = ov;
      idx = oi;
    }
  }
  if (lane == 0) {
    sv[warp] = val;
    si[warp] = idx;
  }
  __syncthreads();
  if (warp == 0) {
    float wv = (lane < 8) ? sv[lane] : -FLT_MAX;
    unsigned int wi = (lane < 8) ? si[lane] : 0xffffffffu;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, wv, o);
      unsigned int oi = __shfl_xor_sync(0xffffffffu, wi, o);
      if (q4_kv_better(ov, oi, wv, wi)) {
        wv = ov;
        wi = oi;
      }
    }
    if (lane == 0) {
      sv[0] = wv;
      si[0] = wi;
    }
  }
  __syncthreads();
  out_val = sv[0];
  out_idx = si[0];
}

template <typename T>
static __global__ void q4_topk_stage1_reg4_kernel(
    const T *__restrict__ logits,
    float *__restrict__ part_vals,
    unsigned int *__restrict__ part_ids,
    int vocab,
    int k,
    int n_chunks) {
  __shared__ float sv[8];
  __shared__ unsigned int si[8];
  const int chunk = blockIdx.x;
  const int row = blockIdx.y;
  const int tid = threadIdx.x;
  const T *in = logits + (size_t)row * vocab;
  const int base = chunk * 1024;
  float rv[4];
  unsigned int ri[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int pos = base + j * 256 + tid;
    if (pos < vocab) {
      rv[j] = q4_f(in[pos]);
      ri[j] = (unsigned int)pos;
    } else {
      rv[j] = -FLT_MAX;
      ri[j] = 0xffffffffu;
    }
  }
  const size_t out_off = ((size_t)row * n_chunks + chunk) * k;
  for (int t = 0; t < k; ++t) {
    float bv = rv[0];
    unsigned int bi = ri[0];
#pragma unroll
    for (int j = 1; j < 4; ++j) {
      if (q4_kv_better(rv[j], ri[j], bv, bi)) {
        bv = rv[j];
        bi = ri[j];
      }
    }
    float gv;
    unsigned int gi;
    q4_block_argmax_256(bv, bi, sv, si, gv, gi);
    if (tid == 0) {
      part_vals[out_off + t] = gv;
      part_ids[out_off + t] = gi;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (ri[j] == gi) {
        rv[j] = -FLT_MAX;
        ri[j] = 0xffffffffu;
      }
    }
  }
}

static __global__ void q4_topk_stage2_kernel(
    const float *__restrict__ part_vals,
    const unsigned int *__restrict__ part_ids,
    unsigned int *__restrict__ out_ids,
    float *__restrict__ out_vals,
    int total_cands,
    int k) {
  __shared__ float sv[8];
  __shared__ unsigned int si[8];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const float *pv = part_vals + (size_t)row * total_cands;
  const unsigned int *pi = part_ids + (size_t)row * total_cands;
  // Each thread holds up to 32 candidates in registers (256 * 32 = 8192 >= 256 * 32).
  float rv[32];
  unsigned int ri[32];
  int cnt = 0;
  for (int pos = tid; pos < total_cands && cnt < 32; pos += 256) {
    rv[cnt] = pv[pos];
    ri[cnt] = pi[pos];
    cnt++;
  }
  const size_t out_off = (size_t)row * k;
  for (int t = 0; t < k; ++t) {
    float bv = -FLT_MAX;
    unsigned int bi = 0xffffffffu;
    for (int j = 0; j < cnt; ++j) {
      if (q4_kv_better(rv[j], ri[j], bv, bi)) {
        bv = rv[j];
        bi = ri[j];
      }
    }
    float gv;
    unsigned int gi;
    q4_block_argmax_256(bv, bi, sv, si, gv, gi);
    if (tid == 0) {
      out_ids[out_off + t] = gi;
      out_vals[out_off + t] = gv;
    }
    for (int j = 0; j < cnt; ++j) {
      if (ri[j] == gi) {
        rv[j] = -FLT_MAX;
        ri[j] = 0xffffffffu;
      }
    }
  }
}

extern "C" void naiwa_qwen4_topk_rows(
    const void *logits, void *scratch, unsigned int *out_ids, float *out_vals,
    int rows, int vocab, int k, int dtype, int64_t stream) {
  if (rows <= 0 || vocab <= 0 || k <= 0) return;
  cudaStream_t s = (cudaStream_t)stream;
  const int n_chunks = (vocab + 1023) / 1024;
  const int total_cands = n_chunks * k;
  float *part_vals = (float *)scratch;
  unsigned int *part_ids = (unsigned int *)(part_vals + (size_t)rows * total_cands);
  dim3 g1(n_chunks, rows, 1);
  if (dtype == 0) {
    q4_topk_stage1_reg4_kernel<__half><<<g1, 256, 0, s>>>(
        (const __half *)logits, part_vals, part_ids, vocab, k, n_chunks);
  } else if (dtype == 1) {
    q4_topk_stage1_reg4_kernel<__nv_bfloat16><<<g1, 256, 0, s>>>(
        (const __nv_bfloat16 *)logits, part_vals, part_ids, vocab, k, n_chunks);
  } else {
    q4_topk_stage1_reg4_kernel<float><<<g1, 256, 0, s>>>(
        (const float *)logits, part_vals, part_ids, vocab, k, n_chunks);
  }
  q4_topk_stage2_kernel<<<rows, 256, 0, s>>>(
      part_vals, part_ids, out_ids, out_vals, total_cands, k);
}

// Capture-safe `out[r, c, d] = hidden[r, c, d] + embeds[r, d]` (replaces Candle `broadcast_add`
// which records stack-allocated `dims_and_strides` H2D copies unsafe for CUDA graph replay).
template <typename T>
static __global__ void q4_broadcast_add_hc_kernel(
    const T *__restrict__ hidden,
    const T *__restrict__ embeds,
    T *__restrict__ out,
    int total,
    int hc,
    int hidden_dim) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int d = idx % hidden_dim;
  const int r = idx / (hc * hidden_dim);
  out[idx] = q4_t<T>(q4_f(hidden[idx]) + q4_f(embeds[(size_t)r * hidden_dim + d]));
}

extern "C" void naiwa_qwen4_broadcast_add_hc(
    const void *hidden, const void *embeds, void *out,
    int rows, int hc, int hidden_dim, int dtype, int64_t stream) {
  const int total = rows * hc * hidden_dim;
  const int blocks = (total + 255) / 256;
  cudaStream_t s = (cudaStream_t)stream;
  if (dtype == 0) {
    q4_broadcast_add_hc_kernel<__half><<<blocks, 256, 0, s>>>(
        (const __half *)hidden, (const __half *)embeds, (__half *)out, total, hc, hidden_dim);
  } else if (dtype == 1) {
    q4_broadcast_add_hc_kernel<__nv_bfloat16><<<blocks, 256, 0, s>>>(
        (const __nv_bfloat16 *)hidden, (const __nv_bfloat16 *)embeds, (__nv_bfloat16 *)out, total, hc, hidden_dim);
  } else {
    q4_broadcast_add_hc_kernel<float><<<blocks, 256, 0, s>>>(
        (const float *)hidden, (const float *)embeds, (float *)out, total, hc, hidden_dim);
  }
}

// ===================================================================================================
// Phase 1: O(1) per-sequence ring QSA aux cache (finalize + ring write).
// ===================================================================================================

// Finalize any compressed 4-token QSA block completed by this step.
// Tokens inside the current step are read directly from (raw_key, cos, sin); tokens from earlier
// steps are read from the O(1) per-sequence ring buffer `aux_ring[slot, pos & (ring_len - 1)]`.
template <typename T>
static __global__ void q4_qsa_finalize_ring_kernel(
    const T *__restrict__ raw_key, const T *__restrict__ cos,
    const T *__restrict__ sin, const T *__restrict__ aux_ring,
    const int *__restrict__ cache_slots, T *__restrict__ block_keys,
    Q4Tokens l, Q4Paged pg, const float *__restrict__ norm_weight, int ratio,
    int half_rot, int aux_dim, int ring_len, float eps) {
  const int t = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (t >= l.n_tokens) {
    return;
  }
  int seq;
  const int pos = q4_pos_of(l, pg, t, seq);
  if (pos < 0 || (pos + 1) % ratio != 0) {
    return;
  }
  const int start = pos + 1 - ratio;
  const int seq_len = q4_len_of(l, seq);
  const int step_start = (int)pg.kv_lens[seq] - seq_len;
  const int seq_tok_base = q4_start_of(l, seq);
  const int slot = cache_slots ? cache_slots[seq] : seq;
  const int ring_mask = ring_len - 1;

  float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int m = 0; m < ratio; ++m) {
    const int p = start + m;
    const T *src;
    if (p >= step_start) {
      const int tm = seq_tok_base + (p - step_start);
      src = raw_key + (size_t)tm * Q4_QSA_HEAD_DIM;
    } else {
      src = aux_ring +
            ((size_t)slot * ring_len + (p & ring_mask)) * aux_dim;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      v[i] += q4_f(src[lane * 4 + i]);
    }
  }
  float ss = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[i] = q4_f(q4_t<T>(v[i] / (float)ratio));
    ss = fmaf(v[i], v[i], ss);
  }
  ss = q4_warp_sum(ss);
  const float inv = rsqrtf(ss / (float)Q4_QSA_HEAD_DIM + eps);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[i] = q4_f(q4_t<T>(v[i] * inv * norm_weight[lane * 4 + i]));
  }

  const T *cs;
  const T *sn;
  if (start >= step_start) {
    const int t0 = seq_tok_base + (start - step_start);
    cs = cos + (size_t)t0 * half_rot;
    sn = sin + (size_t)t0 * half_rot;
  } else {
    cs = aux_ring +
         ((size_t)slot * ring_len + (start & ring_mask)) * aux_dim +
         Q4_QSA_HEAD_DIM;
    sn = cs + half_rot;
  }

  T *dst = block_keys + (q4_slot(pg, seq, start) / ratio) * Q4_QSA_HEAD_DIM;
  float out[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    out[i] = v[i];
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int d = lane * 4 + i;
    const float partner = __shfl_sync(
        0xffffffff, v[i],
        d < half_rot ? lane + half_rot / 4 : (lane - half_rot / 4) & 31);
    if (d < half_rot) {
      out[i] = v[i] * q4_f(cs[d]) - partner * q4_f(sn[d]);
    } else if (d < 2 * half_rot) {
      out[i] = v[i] * q4_f(cs[d - half_rot]) + partner * q4_f(sn[d - half_rot]);
    }
  }
  __syncwarp();
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    dst[lane * 4 + i] = q4_t<T>(out[i]);
  }
}

// Persist the trailing `min(seq_len, ring_len)` tokens of each sequence into `aux_ring`.
// Must run AFTER `q4_qsa_finalize_ring_kernel` so prefill chunks never clobber open-block tokens.
template <typename T>
static __global__ void q4_qsa_aux_write_ring_kernel(
    const T *__restrict__ raw_key, const T *__restrict__ cos,
    const T *__restrict__ sin, const int *__restrict__ cache_slots,
    T *__restrict__ aux_ring, Q4Tokens l, Q4Paged pg, int key_dim,
    int half_rot, int aux_dim, int ring_len) {
  const int t = blockIdx.x;
  if (t >= l.n_tokens) {
    return;
  }
  int seq;
  const int pos = q4_pos_of(l, pg, t, seq);
  if (pos < 0) {
    return;
  }
  const int kv_len = (int)pg.kv_lens[seq];
  if (pos < kv_len - ring_len) {
    return;
  }
  const int slot = cache_slots ? cache_slots[seq] : seq;
  const int ring_mask = ring_len - 1;
  T *dst = aux_ring + ((size_t)slot * ring_len + (pos & ring_mask)) * aux_dim;
  for (int i = threadIdx.x; i < key_dim; i += blockDim.x) {
    dst[i] = raw_key[(size_t)t * key_dim + i];
  }
  for (int i = threadIdx.x; i < half_rot; i += blockDim.x) {
    dst[key_dim + i] = cos[(size_t)t * half_rot + i];
    dst[key_dim + half_rot + i] = sin[(size_t)t * half_rot + i];
  }
}

extern "C" void naiwa_qwen4_qsa_finalize_and_write_ring(
    const void *raw_key, const void *cos, const void *sin,
    const int *cache_slots, void *aux_ring, void *block_keys, Q4Tokens layout,
    Q4Paged paged, const float *norm_weight, int ratio, int key_dim,
    int half_rot, int aux_dim, int ring_len, float eps, int dtype,
    int64_t stream) {
  if (layout.n_tokens == 0) {
    return;
  }
  const cudaStream_t s = (cudaStream_t)stream;
  const int warps = 8;
  Q4_DISPATCH_HALF(dtype, {
    q4_qsa_finalize_ring_kernel<scalar_t>
        <<<(layout.n_tokens + warps - 1) / warps, warps * 32, 0, s>>>(
            (const scalar_t *)raw_key, (const scalar_t *)cos,
            (const scalar_t *)sin, (const scalar_t *)aux_ring, cache_slots,
            (scalar_t *)block_keys, layout, paged, norm_weight, ratio, half_rot,
            aux_dim, ring_len, eps);
    q4_qsa_aux_write_ring_kernel<scalar_t><<<layout.n_tokens, 128, 0, s>>>(
        (const scalar_t *)raw_key, (const scalar_t *)cos,
        (const scalar_t *)sin, cache_slots, (scalar_t *)aux_ring, layout, paged,
        key_dim, half_rot, aux_dim, ring_len);
  });
}

// ===================================================================================================
// Phase 2: Host-offloaded sparse KV cache kernels:
//   - q4_kv_write_paged4: write K,V into interleaved 4-token GPU KV pool [slots, 2, kv_heads, 4, 256]
//   - q4_kv_patch_table:  apply scattered (page_id -> gpu_slot) updates on GPU
//   - q4_qsa_partition_hits_misses: split selected blocks into GPU hits + deduplicated host misses
//     and ring a mapped host doorbell
//   - q4_qsa_attention_partial: split-K attention over interleaved 4-token pool (hits+tail or misses)
//   - q4_qsa_merge_lse: exact FlashDecoding LSE merge of hit + miss partial accumulators
// ===================================================================================================

template <typename T>
static __global__ void q4_kv_write_paged4_kernel(
    const T *__restrict__ k_tok, const T *__restrict__ v_tok,
    const int *__restrict__ write_slots_4, T *__restrict__ kv_pool,
    int n_tokens, int n_kv_heads) {
  const int t = blockIdx.x;
  const int h = blockIdx.y;
  const int lane = threadIdx.x; // 0..31, each copies 8 elements = 256 total
  if (t >= n_tokens || h >= n_kv_heads) {
    return;
  }
  const int packed = write_slots_4[t];
  if (packed < 0) {
    return;
  }
  const int gpu_slot = packed >> 2;
  const int off = packed & 3;
  const size_t page_stride = (size_t)2 * n_kv_heads * 4 * Q4_ATTN_HEAD_DIM;
  const size_t src_off = ((size_t)t * n_kv_heads + h) * Q4_ATTN_HEAD_DIM + lane * 8;
  const size_t k_dst_off = (size_t)gpu_slot * page_stride +
                           ((size_t)h * 4 + off) * Q4_ATTN_HEAD_DIM + lane * 8;
  const size_t v_dst_off = (size_t)gpu_slot * page_stride +
                           ((size_t)(n_kv_heads + h) * 4 + off) * Q4_ATTN_HEAD_DIM + lane * 8;
  *reinterpret_cast<Q4Vec8<T> *>(kv_pool + k_dst_off) =
      *reinterpret_cast<const Q4Vec8<T> *>(k_tok + src_off);
  *reinterpret_cast<Q4Vec8<T> *>(kv_pool + v_dst_off) =
      *reinterpret_cast<const Q4Vec8<T> *>(v_tok + src_off);
}

static __global__ void q4_kv_patch_table_kernel(int *__restrict__ gpu_slot_of,
                                                const int *__restrict__ page_ids,
                                                const int *__restrict__ new_slots,
                                                int n_patches) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n_patches) {
    gpu_slot_of[page_ids[i]] = new_slots[i];
  }
}

#define Q4_PART_HASH_CAP 4096
#define Q4_PART_HASH_MASK (Q4_PART_HASH_CAP - 1)
#define Q4_PART_MAX_TILE 64

static __global__ void q4_qsa_partition_hits_misses_kernel(
    const int *__restrict__ selected, const int *__restrict__ n_selected,
    const int *__restrict__ gpu_slot_of, Q4Tokens l, Q4Paged pg, int topk,
    int ratio, int dense_mode, int hit_stride, int max_stage_pages,
    int tok_offset, int tile_tokens, int *__restrict__ hit_slots,
    int *__restrict__ n_hits, int *__restrict__ miss_stage_idx,
    int *__restrict__ n_misses, unsigned int *__restrict__ doorbell_hdr,
    int *__restrict__ doorbell_pages, unsigned int target_seq) {
  __shared__ int smem_keys[Q4_PART_HASH_CAP];
  __shared__ int smem_vals[Q4_PART_HASH_CAP];
  __shared__ int smem_n_hits[Q4_PART_MAX_TILE];
  __shared__ int smem_n_misses[Q4_PART_MAX_TILE];
  __shared__ int smem_n_unique;
  __shared__ int smem_overflow;
  __shared__ int smem_total_hits;

  const int tid = threadIdx.x;
  for (int i = tid; i < Q4_PART_HASH_CAP; i += blockDim.x) {
    smem_keys[i] = -1;
    smem_vals[i] = -1;
  }
  if (tid < tile_tokens) {
    smem_n_hits[tid] = 0;
    smem_n_misses[tid] = 0;
  }
  if (tid == 0) {
    smem_n_unique = 0;
    smem_overflow = 0;
    smem_total_hits = 0;
  }
  __syncthreads();

  const int total_work = tile_tokens * hit_stride;
  // Phase A: partition GPU hits and deduplicate unique missed page_ids in shared hash table.
  for (int idx = tid; idx < total_work; idx += blockDim.x) {
    const int t_local = idx / hit_stride;
    const int k = idx % hit_stride;
    const int t = tok_offset + t_local;
    int seq;
    const int pos = q4_pos_of(l, pg, t, seq);
    if (pos < 0) {
      continue;
    }
    const int nb = (pos + 1) / ratio;
    const int count = dense_mode ? nb : n_selected[t];
    if (k >= count) {
      continue;
    }
    const int logical_blk = dense_mode ? k : selected[(size_t)t * topk + k];
    const int page_id = (int)(q4_slot(pg, seq, logical_blk * ratio) / ratio);
    const int slot = gpu_slot_of[page_id];
    if (slot >= 0) {
      const int h_idx = atomicAdd(&smem_n_hits[t_local], 1);
      hit_slots[(size_t)t_local * hit_stride + h_idx] = slot;
      atomicAdd(&smem_total_hits, 1);
    } else if (!smem_overflow) {
      unsigned int h = ((unsigned int)page_id * 2654435761u) & Q4_PART_HASH_MASK;
      bool placed = false;
      for (int probe = 0; probe < Q4_PART_HASH_CAP; ++probe) {
        const int cur = smem_keys[h];
        if (cur == page_id) {
          placed = true;
          break;
        }
        if (cur == -1) {
          const int prev = atomicCAS(&smem_keys[h], -1, page_id);
          if (prev == -1) {
            const int st = atomicAdd(&smem_n_unique, 1);
            if (st < max_stage_pages) {
              smem_vals[h] = st;
              if (doorbell_pages) {
                doorbell_pages[st] = page_id;
              }
            } else {
              atomicExch(&smem_overflow, 1);
              smem_vals[h] = -2;
            }
            placed = true;
            break;
          }
          if (prev == page_id) {
            placed = true;
            break;
          }
        }
        h = (h + 1u) & Q4_PART_HASH_MASK;
      }
      if (!placed) {
        atomicExch(&smem_overflow, 1);
      }
    }
  }
  __syncthreads();

  // Phase B: assign per-token miss_stage_idx from the populated shared hash table (race-free).
  if (smem_n_unique > 0 && smem_overflow == 0) {
    for (int idx = tid; idx < total_work; idx += blockDim.x) {
      const int t_local = idx / hit_stride;
      const int k = idx % hit_stride;
      const int t = tok_offset + t_local;
      int seq;
      const int pos = q4_pos_of(l, pg, t, seq);
      if (pos < 0) {
        continue;
      }
      const int nb = (pos + 1) / ratio;
      const int count = dense_mode ? nb : n_selected[t];
      if (k >= count) {
        continue;
      }
      const int logical_blk = dense_mode ? k : selected[(size_t)t * topk + k];
      const int page_id = (int)(q4_slot(pg, seq, logical_blk * ratio) / ratio);
      if (gpu_slot_of[page_id] < 0) {
        unsigned int h = ((unsigned int)page_id * 2654435761u) & Q4_PART_HASH_MASK;
        int st = -1;
        for (int probe = 0; probe < Q4_PART_HASH_CAP; ++probe) {
          if (smem_keys[h] == page_id) {
            st = smem_vals[h];
            break;
          }
          h = (h + 1u) & Q4_PART_HASH_MASK;
        }
        const int m_idx = atomicAdd(&smem_n_misses[t_local], 1);
        miss_stage_idx[(size_t)t_local * hit_stride + m_idx] = st;
      }
    }
  }
  __syncthreads();

  if (tid < tile_tokens) {
    n_hits[tid] = smem_n_hits[tid];
    n_misses[tid] = smem_n_misses[tid];
  }
  __syncthreads();

  if (tid == 0 && doorbell_hdr != nullptr) {
    const int n_u = smem_n_unique < max_stage_pages ? smem_n_unique : max_stage_pages;
    doorbell_hdr[1] = (unsigned int)n_u;
    doorbell_hdr[2] = (unsigned int)smem_overflow;
    doorbell_hdr[3] = (unsigned int)smem_total_hits;
    __threadfence_system();
    *((volatile unsigned int *)&doorbell_hdr[0]) = target_seq;
  }
}

// Split-K partial attention over interleaved 4-token KV pool [num_slots, 2, n_kv_heads, 4, 256].
// Always writes (part_acc, part_ml) so hit + miss passes can be merged via `q4_qsa_merge_lse`.
template <typename T>
static __global__ void __launch_bounds__(Q4_ATTN_WARPS * 32)
q4_qsa_attention_partial_kernel(
    const T *__restrict__ q, const T *__restrict__ kv_pool, Q4Tokens l,
    Q4Paged pg, const int *__restrict__ slot_list,
    const int *__restrict__ n_list, const int *__restrict__ gpu_slot_of,
    int slot_stride, int ratio, int n_q_heads, int n_kv_heads,
    int items_per_split, int tok_offset, int include_tail, float scale,
    float *__restrict__ part_acc, float *__restrict__ part_ml) {
  const int t_local = blockIdx.x;
  const int t = tok_offset + t_local;
  const int g = blockIdx.y;
  const int split = blockIdx.z;
  const int splits = gridDim.z;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int group = n_q_heads / n_kv_heads;

  int seq;
  const int pos = q4_pos_of(l, pg, t, seq);
  int n_block_items = 0;
  int n_items = 0;
  int tail_gpu_slot = -1;
  if (pos >= 0) {
    const int nb = (pos + 1) / ratio;
    n_block_items = n_list[t_local] * ratio;
    const int tail_len = include_tail ? (pos + 1 - nb * ratio) : 0;
    if (tail_len > 0) {
      const int tail_page_id = (int)(q4_slot(pg, seq, nb * ratio) / ratio);
      tail_gpu_slot = gpu_slot_of[tail_page_id];
    }
    n_items = n_block_items + tail_len;
  }
  const int begin = split * items_per_split;
  const int end = min(n_items, begin + items_per_split);

  float qv[Q4_ATTN_MAX_HEADS_PER_WARP][8];
  float acc[Q4_ATTN_MAX_HEADS_PER_WARP][8];
  float m[Q4_ATTN_MAX_HEADS_PER_WARP];
  float s[Q4_ATTN_MAX_HEADS_PER_WARP];
  int n_heads_here = 0;
#pragma unroll
  for (int hh = 0; hh < Q4_ATTN_MAX_HEADS_PER_WARP; ++hh) {
    const int h = warp + hh * Q4_ATTN_WARPS;
    m[hh] = -FLT_MAX;
    s[hh] = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc[hh][i] = 0.0f;
      qv[hh][i] = 0.0f;
    }
    if (h < group) {
      n_heads_here = hh + 1;
      const int qh = g * group + h;
      q4_load8(q + ((size_t)t * n_q_heads + qh) * Q4_ATTN_HEAD_DIM + lane * 8,
               qv[hh]);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        qv[hh][i] *= scale;
      }
    }
  }

  const size_t page_stride = (size_t)2 * n_kv_heads * 4 * Q4_ATTN_HEAD_DIM;
  const size_t k_head_off = (size_t)g * 4 * Q4_ATTN_HEAD_DIM + lane * 8;
  const size_t v_head_off = (size_t)(n_kv_heads + g) * 4 * Q4_ATTN_HEAD_DIM + lane * 8;

  for (int it0 = begin; it0 < end; it0 += Q4_ATTN_ITEMS) {
    const T *kp[Q4_ATTN_ITEMS];
    const T *vp[Q4_ATTN_ITEMS];
#pragma unroll
    for (int j = 0; j < Q4_ATTN_ITEMS; ++j) {
      const int it = min(it0 + j, end - 1);
      int slot;
      int off;
      if (it < n_block_items) {
        slot = slot_list[(size_t)t_local * slot_stride + it / ratio];
        off = it % ratio;
      } else {
        slot = tail_gpu_slot;
        off = it - n_block_items;
      }
      const size_t page_base = (size_t)slot * page_stride + (size_t)off * Q4_ATTN_HEAD_DIM;
      kp[j] = kv_pool + page_base + k_head_off;
      vp[j] = kv_pool + page_base + v_head_off;
    }
    float kf[Q4_ATTN_ITEMS][8];
    float vf[Q4_ATTN_ITEMS][8];
#pragma unroll
    for (int j = 0; j < Q4_ATTN_ITEMS; ++j) {
      q4_load8(kp[j], kf[j]);
      q4_load8(vp[j], vf[j]);
    }
#pragma unroll
    for (int hh = 0; hh < Q4_ATTN_MAX_HEADS_PER_WARP; ++hh) {
      if (hh < n_heads_here) {
        float dot[Q4_ATTN_ITEMS];
#pragma unroll
        for (int j = 0; j < Q4_ATTN_ITEMS; ++j) {
          dot[j] = 0.0f;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            dot[j] = fmaf(qv[hh][i], kf[j][i], dot[j]);
          }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
          for (int j = 0; j < Q4_ATTN_ITEMS; ++j) {
            dot[j] += __shfl_xor_sync(0xffffffff, dot[j], o);
          }
        }
        float m_new = m[hh];
#pragma unroll
        for (int j = 0; j < Q4_ATTN_ITEMS; ++j) {
          if (it0 + j < end) {
            m_new = fmaxf(m_new, dot[j]);
          }
        }
        const float corr = __expf(m[hh] - m_new);
        float psum = 0.0f;
        float pj[Q4_ATTN_ITEMS];
#pragma unroll
        for (int j = 0; j < Q4_ATTN_ITEMS; ++j) {
          pj[j] = it0 + j < end ? __expf(dot[j] - m_new) : 0.0f;
          psum += pj[j];
        }
        s[hh] = s[hh] * corr + psum;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          float a = acc[hh][i] * corr;
#pragma unroll
          for (int j = 0; j < Q4_ATTN_ITEMS; ++j) {
            a = fmaf(pj[j], vf[j][i], a);
          }
          acc[hh][i] = a;
        }
        m[hh] = m_new;
      }
    }
  }

#pragma unroll
  for (int hh = 0; hh < Q4_ATTN_MAX_HEADS_PER_WARP; ++hh) {
    if (hh >= n_heads_here) {
      continue;
    }
    const int qh = g * (n_q_heads / n_kv_heads) + warp + hh * Q4_ATTN_WARPS;
    const size_t row = ((size_t)t_local * n_q_heads + qh) * splits + split;
    float *a = part_acc + row * Q4_ATTN_HEAD_DIM + lane * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      a[i] = acc[hh][i];
    }
    if (lane == 0) {
      part_ml[row * 2] = m[hh];
      part_ml[row * 2 + 1] = s[hh];
    }
  }
}

// Merge partial hit + miss split-K accumulators via exact online-softmax LSE reduction.
template <typename T>
static __global__ void q4_qsa_merge_lse_kernel(
    const float *__restrict__ hit_acc, const float *__restrict__ hit_ml,
    int hit_splits, const float *__restrict__ miss_acc,
    const float *__restrict__ miss_ml, int miss_splits,
    T *__restrict__ out, int out_row_offset) {
  const size_t row = blockIdx.x;
  const int d = threadIdx.x;
  float m = -FLT_MAX;
  for (int sp = 0; sp < hit_splits; ++sp) {
    const float ss = hit_ml[(row * hit_splits + sp) * 2 + 1];
    if (ss > 0.0f) {
      m = fmaxf(m, hit_ml[(row * hit_splits + sp) * 2]);
    }
  }
  for (int sp = 0; sp < miss_splits; ++sp) {
    const float ss = miss_ml[(row * miss_splits + sp) * 2 + 1];
    if (ss > 0.0f) {
      m = fmaxf(m, miss_ml[(row * miss_splits + sp) * 2]);
    }
  }
  float total = 0.0f;
  float acc = 0.0f;
  for (int sp = 0; sp < hit_splits; ++sp) {
    const float ss = hit_ml[(row * hit_splits + sp) * 2 + 1];
    if (ss <= 0.0f) {
      continue;
    }
    const float w = __expf(hit_ml[(row * hit_splits + sp) * 2] - m);
    total = fmaf(ss, w, total);
    acc = fmaf(hit_acc[(row * hit_splits + sp) * Q4_ATTN_HEAD_DIM + d], w, acc);
  }
  for (int sp = 0; sp < miss_splits; ++sp) {
    const float ss = miss_ml[(row * miss_splits + sp) * 2 + 1];
    if (ss <= 0.0f) {
      continue;
    }
    const float w = __expf(miss_ml[(row * miss_splits + sp) * 2] - m);
    total = fmaf(ss, w, total);
    acc = fmaf(miss_acc[(row * miss_splits + sp) * Q4_ATTN_HEAD_DIM + d], w, acc);
  }
  out[((size_t)out_row_offset + row) * Q4_ATTN_HEAD_DIM + d] =
      q4_t<T>(total > 0.0f ? acc / total : 0.0f);
}

extern "C" void naiwa_qwen4_kv_write_paged4(
    const void *k_tok, const void *v_tok, const int *write_slots_4,
    void *kv_pool, int n_tokens, int n_kv_heads, int dtype, int64_t stream) {
  if (n_tokens <= 0 || n_kv_heads <= 0) {
    return;
  }
  const cudaStream_t s = (cudaStream_t)stream;
  const dim3 grid(n_tokens, n_kv_heads);
  Q4_DISPATCH_HALF(dtype, {
    q4_kv_write_paged4_kernel<scalar_t><<<grid, 32, 0, s>>>(
        (const scalar_t *)k_tok, (const scalar_t *)v_tok, write_slots_4,
        (scalar_t *)kv_pool, n_tokens, n_kv_heads);
  });
}

extern "C" void naiwa_qwen4_kv_patch_table(int *gpu_slot_of,
                                           const int *page_ids,
                                           const int *new_slots, int n_patches,
                                           int64_t stream) {
  if (n_patches <= 0) {
    return;
  }
  const cudaStream_t s = (cudaStream_t)stream;
  q4_kv_patch_table_kernel<<<(n_patches + 127) / 128, 128, 0, s>>>(
      gpu_slot_of, page_ids, new_slots, n_patches);
}

extern "C" void naiwa_qwen4_qsa_partition_hits_misses(
    const int *selected, const int *n_selected, const int *gpu_slot_of,
    Q4Tokens layout, Q4Paged paged, int topk, int ratio, int dense_mode,
    int hit_stride, int max_stage_pages, int tok_offset, int tile_tokens,
    int *hit_slots, int *n_hits, int *miss_stage_idx, int *n_misses,
    unsigned int *doorbell_hdr, int *doorbell_pages, unsigned int target_seq,
    int64_t stream) {
  if (tile_tokens <= 0) {
    return;
  }
  const cudaStream_t s = (cudaStream_t)stream;
  q4_qsa_partition_hits_misses_kernel<<<1, 512, 0, s>>>(
      selected, n_selected, gpu_slot_of, layout, paged, topk, ratio, dense_mode,
      hit_stride, max_stage_pages, tok_offset, tile_tokens, hit_slots, n_hits,
      miss_stage_idx, n_misses, doorbell_hdr, doorbell_pages, target_seq);
}

extern "C" void naiwa_qwen4_qsa_attention_partial(
    const void *q, const void *kv_pool, Q4Tokens layout, Q4Paged paged,
    const int *slot_list, const int *n_list, const int *gpu_slot_of,
    int slot_stride, int ratio, int n_q_heads, int n_kv_heads, int splits,
    int items_per_split, int tok_offset, int tile_tokens, int include_tail,
    float scale, float *part_acc, float *part_ml, int dtype, int64_t stream) {
  if (tile_tokens <= 0 || splits <= 0) {
    return;
  }
  const cudaStream_t s = (cudaStream_t)stream;
  const dim3 grid(tile_tokens, n_kv_heads, splits);
  Q4_DISPATCH_HALF(dtype, {
    q4_qsa_attention_partial_kernel<scalar_t><<<grid, Q4_ATTN_WARPS * 32, 0, s>>>(
        (const scalar_t *)q, (const scalar_t *)kv_pool, layout, paged, slot_list,
        n_list, gpu_slot_of, slot_stride, ratio, n_q_heads, n_kv_heads,
        items_per_split, tok_offset, include_tail, scale, part_acc, part_ml);
  });
}

// Fast all-resident QSA attention over the interleaved 4-token GPU KV pool (`kv_pool` + `gpu_slot_of`).
// Skips hit/miss partitioning, host doorbell round-trip, and LSE merge when all pages are GPU-resident.
// Uses cooperative 128-thread uint4 loads into 4 KB shared memory so all 4 warps share a single
// coalesced load of each 4-token page's K and V vectors.
template <typename T>
static __global__ void __launch_bounds__(Q4_ATTN_WARPS * 32)
q4_qsa_attention_resident_kernel(
    const T *__restrict__ q, const T *__restrict__ kv_pool, Q4Tokens l,
    Q4Paged pg, const int *__restrict__ selected,
    const int *__restrict__ n_selected, const int *__restrict__ gpu_slot_of,
    int topk, int ratio, int n_q_heads, int n_kv_heads, int items_per_split,
    float scale, T *__restrict__ out, float *__restrict__ part_acc,
    float *__restrict__ part_ml) {
  const int t = blockIdx.x;
  const int g = blockIdx.y;
  const int split = blockIdx.z;
  const int splits = gridDim.z;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group = n_q_heads / n_kv_heads;

  int seq;
  const int pos = q4_pos_of(l, pg, t, seq);
  int n_block_items = 0;
  int n_items = 0;
  int tail_gpu_slot = -1;
  if (pos >= 0) {
    const int nb = (pos + 1) / ratio;
    const int tail_start = nb * ratio;
    const int tail_len = pos + 1 - tail_start;
    n_block_items = (selected != nullptr) ? (n_selected[t] * ratio) : tail_start;
    if (tail_len > 0) {
      const int tail_page_id = (int)(q4_slot(pg, seq, tail_start) / ratio);
      tail_gpu_slot = gpu_slot_of[tail_page_id];
    }
    n_items = n_block_items + tail_len;
  }
  const int begin = split * items_per_split;
  const int end = min(n_items, begin + items_per_split);

  float qv[Q4_ATTN_MAX_HEADS_PER_WARP][8];
  float acc[Q4_ATTN_MAX_HEADS_PER_WARP][8];
  float m[Q4_ATTN_MAX_HEADS_PER_WARP];
  float s[Q4_ATTN_MAX_HEADS_PER_WARP];
  int n_heads_here = 0;
#pragma unroll
  for (int hh = 0; hh < Q4_ATTN_MAX_HEADS_PER_WARP; ++hh) {
    const int h = warp + hh * Q4_ATTN_WARPS;
    m[hh] = -FLT_MAX;
    s[hh] = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc[hh][i] = 0.0f;
      qv[hh][i] = 0.0f;
    }
    if (h < group) {
      n_heads_here = hh + 1;
      const int qh = g * group + h;
      q4_load8(q + ((size_t)t * n_q_heads + qh) * Q4_ATTN_HEAD_DIM + lane * 8,
               qv[hh]);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        qv[hh][i] *= scale;
      }
    }
  }

  __shared__ uint4 sm_k[Q4_ATTN_ITEMS][Q4_ATTN_HEAD_DIM / 8];
  __shared__ uint4 sm_v[Q4_ATTN_ITEMS][Q4_ATTN_HEAD_DIM / 8];

  const size_t page_stride = (size_t)2 * n_kv_heads * 4 * Q4_ATTN_HEAD_DIM;
  const size_t k_head_base = (size_t)g * 4 * Q4_ATTN_HEAD_DIM;
  const size_t v_head_base = (size_t)(n_kv_heads + g) * 4 * Q4_ATTN_HEAD_DIM;
  const int j_load = tid >> 5;   // 0..3
  const int d_load = tid & 31;   // 0..31

  for (int it0 = begin; it0 < end; it0 += Q4_ATTN_ITEMS) {
    float kf[Q4_ATTN_ITEMS][8];
    float vf[Q4_ATTN_ITEMS][8];
    const bool full_page =
        (sizeof(T) == 2) && (ratio == Q4_ATTN_ITEMS) && ((it0 & 3) == 0) &&
        (it0 + Q4_ATTN_ITEMS <= n_block_items);
    if (full_page) {
      const int blk_idx = (selected != nullptr)
                              ? selected[(size_t)t * topk + (it0 >> 2)]
                              : (it0 >> 2);
      const int page_id = (int)(q4_slot(pg, seq, blk_idx * Q4_ATTN_ITEMS) >> 2);
      const int slot = gpu_slot_of[page_id];
      const size_t base = (size_t)slot * page_stride;
      sm_k[j_load][d_load] = *reinterpret_cast<const uint4 *>(
          kv_pool + base + k_head_base + (size_t)j_load * Q4_ATTN_HEAD_DIM +
          d_load * 8);
      sm_v[j_load][d_load] = *reinterpret_cast<const uint4 *>(
          kv_pool + base + v_head_base + (size_t)j_load * Q4_ATTN_HEAD_DIM +
          d_load * 8);
      __syncthreads();
#pragma unroll
      for (int j = 0; j < Q4_ATTN_ITEMS; ++j) {
        q4_load8(reinterpret_cast<const T *>(&sm_k[j][lane]), kf[j]);
        q4_load8(reinterpret_cast<const T *>(&sm_v[j][lane]), vf[j]);
      }
      __syncthreads();
    } else {
      const T *kp[Q4_ATTN_ITEMS];
      const T *vp[Q4_ATTN_ITEMS];
#pragma unroll
      for (int j = 0; j < Q4_ATTN_ITEMS; ++j) {
        const int it = min(it0 + j, end - 1);
        int slot;
        int off;
        if (it < n_block_items) {
          const int blk_idx = (selected != nullptr)
                                  ? selected[(size_t)t * topk + it / ratio]
                                  : (it / ratio);
          const int page_id = (int)(q4_slot(pg, seq, blk_idx * ratio) / ratio);
          slot = gpu_slot_of[page_id];
          off = it % ratio;
        } else {
          slot = tail_gpu_slot;
          off = it - n_block_items;
        }
        const size_t page_base =
            (size_t)slot * page_stride + (size_t)off * Q4_ATTN_HEAD_DIM + lane * 8;
        kp[j] = kv_pool + page_base + k_head_base;
        vp[j] = kv_pool + page_base + v_head_base;
      }
#pragma unroll
      for (int j = 0; j < Q4_ATTN_ITEMS; ++j) {
        q4_load8(kp[j], kf[j]);
        q4_load8(vp[j], vf[j]);
      }
    }

#pragma unroll
    for (int hh = 0; hh < Q4_ATTN_MAX_HEADS_PER_WARP; ++hh) {
      if (hh < n_heads_here) {
        float dot[Q4_ATTN_ITEMS];
#pragma unroll
        for (int j = 0; j < Q4_ATTN_ITEMS; ++j) {
          dot[j] = 0.0f;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            dot[j] = fmaf(qv[hh][i], kf[j][i], dot[j]);
          }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
          for (int j = 0; j < Q4_ATTN_ITEMS; ++j) {
            dot[j] += __shfl_xor_sync(0xffffffff, dot[j], o);
          }
        }
        float m_new = m[hh];
#pragma unroll
        for (int j = 0; j < Q4_ATTN_ITEMS; ++j) {
          if (it0 + j < end) {
            m_new = fmaxf(m_new, dot[j]);
          }
        }
        const float corr = __expf(m[hh] - m_new);
        float psum = 0.0f;
        float pj[Q4_ATTN_ITEMS];
#pragma unroll
        for (int j = 0; j < Q4_ATTN_ITEMS; ++j) {
          pj[j] = it0 + j < end ? __expf(dot[j] - m_new) : 0.0f;
          psum += pj[j];
        }
        s[hh] = s[hh] * corr + psum;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          float a = acc[hh][i] * corr;
#pragma unroll
          for (int j = 0; j < Q4_ATTN_ITEMS; ++j) {
            a = fmaf(pj[j], vf[j][i], a);
          }
          acc[hh][i] = a;
        }
        m[hh] = m_new;
      }
    }
  }

#pragma unroll
  for (int hh = 0; hh < Q4_ATTN_MAX_HEADS_PER_WARP; ++hh) {
    if (hh >= n_heads_here) {
      continue;
    }
    const int qh = g * group + warp + hh * Q4_ATTN_WARPS;
    if (splits == 1) {
      const float inv = s[hh] > 0.0f ? 1.0f / s[hh] : 0.0f;
      T *o = out + ((size_t)t * n_q_heads + qh) * Q4_ATTN_HEAD_DIM + lane * 8;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        o[i] = q4_t<T>(acc[hh][i] * inv);
      }
    } else {
      const size_t row = ((size_t)t * n_q_heads + qh) * splits + split;
      float *a = part_acc + row * Q4_ATTN_HEAD_DIM + lane * 8;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        a[i] = acc[hh][i];
      }
      if (lane == 0) {
        part_ml[row * 2] = m[hh];
        part_ml[row * 2 + 1] = s[hh];
      }
    }
  }
}

extern "C" void naiwa_qwen4_qsa_attention_resident(
    const void *q, const void *kv_pool, Q4Tokens layout, Q4Paged paged,
    const int *selected, const int *n_selected, const int *gpu_slot_of,
    int topk, int ratio, int n_tokens, int n_q_heads, int n_kv_heads,
    int splits, int items_per_split, float scale, void *out, float *part_acc,
    float *part_ml, int dtype, int64_t stream) {
  if (n_tokens <= 0 || splits <= 0) {
    return;
  }
  const cudaStream_t s = (cudaStream_t)stream;
  const dim3 grid(n_tokens, n_kv_heads, splits);
  Q4_DISPATCH_HALF(dtype, {
    q4_qsa_attention_resident_kernel<scalar_t><<<grid, Q4_ATTN_WARPS * 32, 0, s>>>(
        (const scalar_t *)q, (const scalar_t *)kv_pool, layout, paged, selected,
        n_selected, gpu_slot_of, topk, ratio, n_q_heads, n_kv_heads,
        items_per_split, scale, (scalar_t *)out, part_acc, part_ml);
    if (splits > 1) {
      q4_qsa_attention_reduce_kernel<scalar_t>
          <<<(size_t)n_tokens * n_q_heads, Q4_ATTN_HEAD_DIM, 0, s>>>(
              part_acc, part_ml, splits, (scalar_t *)out);
    }
  });
}

extern "C" void naiwa_qwen4_qsa_merge_lse(
    const float *hit_acc, const float *hit_ml, int hit_splits,
    const float *miss_acc, const float *miss_ml, int miss_splits, void *out,
    int out_row_offset, int num_rows, int dtype, int64_t stream) {
  if (num_rows <= 0) {
    return;
  }
  const cudaStream_t s = (cudaStream_t)stream;
  Q4_DISPATCH_HALF(dtype, {
    q4_qsa_merge_lse_kernel<scalar_t><<<num_rows, Q4_ATTN_HEAD_DIM, 0, s>>>(
        hit_acc, hit_ml, hit_splits, miss_acc, miss_ml, miss_splits,
        (scalar_t *)out, out_row_offset);
  });
}

// ---------------------------------------------------------------------------
// Fused DFlash2 block-diffusion drafter kernels (capture-safe for CUDA graphs)
// ---------------------------------------------------------------------------

// Grouped dynamic K-tap depthwise conv:
// out[t, c] = sum_{tap=0..min(taps, t+1)} (base[tap, c] + coeffs[t, side, tap, c/gs]) * x[t - tap, c]
template <typename T>
static __global__ void q4_dflash_grouped_conv_kernel(
    const T *__restrict__ x, const T *__restrict__ coeffs,
    const float *__restrict__ base, T *__restrict__ out, int m, int hidden,
    int taps, int num_groups, int group_size, int side) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= m * hidden) return;
  const int t = idx / hidden;
  const int c = idx - t * hidden;
  const int g = c / group_size;
  float acc = 0.0f;
  const int coeff_base = (t * 2 + side) * taps * num_groups + g;
  for (int tap = 0; tap < taps; ++tap) {
    if (tap > t) break;
    const float w =
        base[tap * hidden + c] + q4_f(coeffs[coeff_base + tap * num_groups]);
    acc = fmaf(w, q4_f(x[(t - tap) * hidden + c]), acc);
  }
  out[idx] = q4_t<T>(acc);
}

// In-place per-head RMSNorm + NeoX RoPE on contiguous [M, n_q_heads, head_dim] Q
// and [M, n_kv_heads, head_dim] K (q may be nullptr when n_q_heads == 0).
template <typename T>
static __global__ void q4_dflash_qk_norm_rope_kernel(
    T *__restrict__ q, T *__restrict__ k, const T *__restrict__ q_norm_w,
    const T *__restrict__ k_norm_w, const T *__restrict__ cos,
    const T *__restrict__ sin, int m, int n_q_heads, int n_kv_heads,
    int head_dim, int half_rot, float eps) {
  const int h_global = blockIdx.x;
  const int t = blockIdx.y;
  const int lane = threadIdx.x; // 0..31
  if (t >= m || h_global >= n_q_heads + n_kv_heads) return;

  const bool is_q = h_global < n_q_heads;
  const int h = is_q ? h_global : (h_global - n_q_heads);
  const int stride_t = (is_q ? n_q_heads : n_kv_heads) * head_dim;
  T *row = (is_q ? q : k) + (size_t)t * stride_t + (size_t)h * head_dim;
  const T *nw = is_q ? q_norm_w : k_norm_w;

  __shared__ float sh[256];
  float ss = 0.0f;
  for (int d = lane; d < head_dim; d += 32) {
    const float v = q4_f(row[d]);
    sh[d] = v;
    ss = fmaf(v, v, ss);
  }
  ss = q4_warp_sum(ss);
  const float inv = rsqrtf(ss / (float)head_dim + eps);
  for (int d = lane; d < head_dim; d += 32) {
    // Round through T to match standalone BF16 rms_norm -> RoPE bit-for-bit.
    sh[d] = q4_f(q4_t<T>(sh[d] * inv * q4_f(nw[d])));
  }
  __syncwarp();

  const T *c_row = cos + (size_t)t * half_rot;
  const T *s_row = sin + (size_t)t * half_rot;
  for (int d = lane; d < half_rot; d += 32) {
    const float x1 = sh[d];
    const float x2 = sh[d + half_rot];
    const float cv = q4_f(c_row[d]);
    const float sv = q4_f(s_row[d]);
    row[d] = q4_t<T>(x1 * cv - x2 * sv);
    row[d + half_rot] = q4_t<T>(x1 * sv + x2 * cv);
  }
  for (int d = 2 * half_rot + lane; d < head_dim; d += 32) {
    row[d] = q4_t<T>(sh[d]);
  }
}

// Fused DFlash2 sliding-window ring + block causal GQA (head_dim == 128).
// Reads k_ctx/v_ctx [n_kv_heads, ring_cap, 128] + k_blk/v_blk [M, n_kv_heads, 128]
// directly without cat/repeat/transpose; prefix_len_dev enables CUDA-graph capture.
template <typename T>
static __global__ void q4_dflash_causal_gqa_kernel(
    const T *__restrict__ q, const T *__restrict__ k_ctx,
    const T *__restrict__ v_ctx, const T *__restrict__ k_blk,
    const T *__restrict__ v_blk, const unsigned int *__restrict__ prefix_len_dev,
    T *__restrict__ out, int m, int prefix_len_val, int ring_cap,
    int sliding_window, int n_q_heads, int n_kv_heads, int is_causal,
    float scale, float v_scale) {
  constexpr int D = 128;
  constexpr int NWARPS = 4;
  const int t = blockIdx.x;
  const int qh = blockIdx.y;
  if (t >= m || qh >= n_q_heads) return;

  const int warp = threadIdx.y; // 0..3
  const int lane = threadIdx.x; // 0..31
  const int gqa_ratio = n_q_heads / n_kv_heads;
  const int kvh = qh / gqa_ratio;

  const int prefix_len =
      prefix_len_dev != nullptr ? (int)(*prefix_len_dev) : prefix_len_val;
  const int max_ctx = sliding_window > m ? (sliding_window - m) : 0;
  int ctx_count = prefix_len < max_ctx ? prefix_len : max_ctx;
  if (ctx_count > ring_cap) ctx_count = ring_cap;
  const int ctx_lo = prefix_len - ctx_count;
  const int blk_end = is_causal ? (t + 1) : m;
  const int total_kv = ctx_count + blk_end;

  const T *q_ptr = q + ((size_t)t * n_q_heads + qh) * D + lane * 4;
  float qr[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) qr[i] = q4_f(q_ptr[i]);

  float mw = -FLT_MAX;
  float sw = 0.0f;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  const T *k_ctx_h = k_ctx + (size_t)kvh * ring_cap * D;
  const T *v_ctx_h = v_ctx + (size_t)kvh * ring_cap * D;

  for (int idx = warp; idx < total_kv; idx += NWARPS) {
    const T *kp;
    const T *vp;
    float vs;
    if (idx < ctx_count) {
      const int rp = (ctx_lo + idx) % ring_cap;
      kp = k_ctx_h + (size_t)rp * D + lane * 4;
      vp = v_ctx_h + (size_t)rp * D + lane * 4;
      vs = 1.0f;
    } else {
      const int j = idx - ctx_count;
      const size_t off = ((size_t)j * n_kv_heads + kvh) * D + lane * 4;
      kp = k_blk + off;
      vp = v_blk + off;
      vs = v_scale;
    }
    float kv[4];
    float vv[4];
    if constexpr (sizeof(T) == 2) {
      const uint2 kraw = *reinterpret_cast<const uint2 *>(kp);
      const uint2 vraw = *reinterpret_cast<const uint2 *>(vp);
      const T *ks = reinterpret_cast<const T *>(&kraw);
      const T *vs_p = reinterpret_cast<const T *>(&vraw);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        kv[i] = q4_f(ks[i]);
        vv[i] = q4_f(vs_p[i]);
      }
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        kv[i] = q4_f(kp[i]);
        vv[i] = q4_f(vp[i]);
      }
    }
    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) dot = fmaf(qr[i], kv[i], dot);
    dot = q4_warp_sum(dot) * scale;
    const float m_new = fmaxf(mw, dot);
    const float corr = (sw > 0.0f) ? __expf(mw - m_new) : 0.0f;
    const float p = __expf(dot - m_new);
    sw = sw * corr + p;
    const float pv = p * vs;
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] = fmaf(pv, vv[i], acc[i] * corr);
    mw = m_new;
  }

  __shared__ float sm_m[NWARPS];
  __shared__ float sm_s[NWARPS];
  __shared__ float sm_acc[NWARPS][D];

  if (lane == 0) {
    sm_m[warp] = mw;
    sm_s[warp] = sw;
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) sm_acc[warp][lane * 4 + i] = acc[i];
  __syncthreads();

  if (warp == 0) {
    float gm = -FLT_MAX;
#pragma unroll
    for (int w = 0; w < NWARPS; ++w) {
      if (sm_s[w] > 0.0f) gm = fmaxf(gm, sm_m[w]);
    }
    float gs = 0.0f;
    float w_corr[NWARPS];
#pragma unroll
    for (int w = 0; w < NWARPS; ++w) {
      if (sm_s[w] > 0.0f) {
        w_corr[w] = __expf(sm_m[w] - gm);
        gs = fmaf(sm_s[w], w_corr[w], gs);
      } else {
        w_corr[w] = 0.0f;
      }
    }
    const float inv_s = gs > 0.0f ? (1.0f / gs) : 0.0f;
    T *o_ptr = out + ((size_t)t * n_q_heads + qh) * D + lane * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < NWARPS; ++w) {
        sum = fmaf(sm_acc[w][lane * 4 + i], w_corr[w], sum);
      }
      o_ptr[i] = q4_t<T>(sum * inv_s);
    }
  }
}

// GQA-grouped DFlash2 causal attention: 1 CTA per (t, kvh) shares every K/V load across all
// `GQA` Q-heads in the group (4x lower HBM traffic over the 2048-token sliding window ring).
template <typename T, int GQA>
static __global__ void __launch_bounds__(256) q4_dflash_causal_gqa_grouped_kernel(
    const T *__restrict__ q, const T *__restrict__ k_ctx,
    const T *__restrict__ v_ctx, const T *__restrict__ k_blk,
    const T *__restrict__ v_blk, const unsigned int *__restrict__ prefix_len_dev,
    T *__restrict__ out, int m, int prefix_len_val, int ring_cap,
    int sliding_window, int n_q_heads, int n_kv_heads, int is_causal,
    float scale, float v_scale) {
  constexpr int D = 128;
  constexpr int NWARPS = 8;
  const int t = blockIdx.x;
  const int gqa_chunk = blockIdx.y;
  const int qh_base = gqa_chunk * GQA;
  if (t >= m || qh_base + GQA > n_q_heads) return;
  const int gqa_ratio = n_q_heads / n_kv_heads;
  const int kvh = qh_base / gqa_ratio;

  const int warp = threadIdx.y; // 0..7
  const int lane = threadIdx.x; // 0..31

  const int prefix_len =
      prefix_len_dev != nullptr ? (int)(*prefix_len_dev) : prefix_len_val;
  const int max_ctx = sliding_window > m ? (sliding_window - m) : 0;
  int ctx_count = prefix_len < max_ctx ? prefix_len : max_ctx;
  if (ctx_count > ring_cap) ctx_count = ring_cap;
  const int ctx_lo = prefix_len - ctx_count;
  const int blk_end = is_causal ? (t + 1) : m;
  const int total_kv = ctx_count + blk_end;

  float qr[GQA][4];
  float mw[GQA];
  float sw[GQA];
  float acc[GQA][4];
#pragma unroll
  for (int g = 0; g < GQA; ++g) {
    const int qh = qh_base + g;
    const T *q_ptr = q + ((size_t)t * n_q_heads + qh) * D + lane * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      qr[g][i] = q4_f(q_ptr[i]) * scale;
      acc[g][i] = 0.0f;
    }
    mw[g] = -FLT_MAX;
    sw[g] = 0.0f;
  }

  const T *k_ctx_h = k_ctx + (size_t)kvh * ring_cap * D;
  const T *v_ctx_h = v_ctx + (size_t)kvh * ring_cap * D;

  int rp = (ctx_lo % ring_cap) + warp;
  if (rp >= ring_cap) rp -= ring_cap;
  for (int idx = warp; idx < ctx_count; idx += NWARPS) {
    const T *kp = k_ctx_h + (size_t)rp * D + lane * 4;
    const T *vp = v_ctx_h + (size_t)rp * D + lane * 4;
    rp += NWARPS;
    if (rp >= ring_cap) rp -= ring_cap;
    float kv[4];
    float vv[4];
    if constexpr (sizeof(T) == 2) {
      const uint2 kraw = *reinterpret_cast<const uint2 *>(kp);
      const uint2 vraw = *reinterpret_cast<const uint2 *>(vp);
      const T *ks = reinterpret_cast<const T *>(&kraw);
      const T *vs_p = reinterpret_cast<const T *>(&vraw);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        kv[i] = q4_f(ks[i]);
        vv[i] = q4_f(vs_p[i]);
      }
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        kv[i] = q4_f(kp[i]);
        vv[i] = q4_f(vp[i]);
      }
    }
#pragma unroll
    for (int g = 0; g < GQA; ++g) {
      float dot = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) dot = fmaf(qr[g][i], kv[i], dot);
      dot = q4_warp_sum(dot);
      const float m_new = fmaxf(mw[g], dot);
      const float corr = (sw[g] > 0.0f) ? __expf(mw[g] - m_new) : 0.0f;
      const float p = __expf(dot - m_new);
      sw[g] = sw[g] * corr + p;
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[g][i] = fmaf(p, vv[i], acc[g][i] * corr);
      mw[g] = m_new;
    }
  }
  for (int idx = ctx_count + warp; idx < total_kv; idx += NWARPS) {
    const int j = idx - ctx_count;
    const size_t off = ((size_t)j * n_kv_heads + kvh) * D + lane * 4;
    const T *kp = k_blk + off;
    const T *vp = v_blk + off;
    float kv[4];
    float vv[4];
    if constexpr (sizeof(T) == 2) {
      const uint2 kraw = *reinterpret_cast<const uint2 *>(kp);
      const uint2 vraw = *reinterpret_cast<const uint2 *>(vp);
      const T *ks = reinterpret_cast<const T *>(&kraw);
      const T *vs_p = reinterpret_cast<const T *>(&vraw);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        kv[i] = q4_f(ks[i]);
        vv[i] = q4_f(vs_p[i]);
      }
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        kv[i] = q4_f(kp[i]);
        vv[i] = q4_f(vp[i]);
      }
    }
#pragma unroll
    for (int g = 0; g < GQA; ++g) {
      float dot = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) dot = fmaf(qr[g][i], kv[i], dot);
      dot = q4_warp_sum(dot);
      const float m_new = fmaxf(mw[g], dot);
      const float corr = (sw[g] > 0.0f) ? __expf(mw[g] - m_new) : 0.0f;
      const float p = __expf(dot - m_new);
      sw[g] = sw[g] * corr + p;
      const float pv = p * v_scale;
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[g][i] = fmaf(pv, vv[i], acc[g][i] * corr);
      mw[g] = m_new;
    }
  }

  __shared__ float sm_m[GQA][NWARPS];
  __shared__ float sm_s[GQA][NWARPS];
  __shared__ float sm_acc[GQA][NWARPS][D];

#pragma unroll
  for (int g = 0; g < GQA; ++g) {
    if (lane == 0) {
      sm_m[g][warp] = mw[g];
      sm_s[g][warp] = sw[g];
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) sm_acc[g][warp][lane * 4 + i] = acc[g][i];
  }
  __syncthreads();

  if (warp < GQA) {
    const int g = warp;
    float gm = -FLT_MAX;
#pragma unroll
    for (int w = 0; w < NWARPS; ++w) {
      if (sm_s[g][w] > 0.0f) gm = fmaxf(gm, sm_m[g][w]);
    }
    float gs = 0.0f;
    float w_corr[NWARPS];
#pragma unroll
    for (int w = 0; w < NWARPS; ++w) {
      if (sm_s[g][w] > 0.0f) {
        w_corr[w] = __expf(sm_m[g][w] - gm);
        gs = fmaf(sm_s[g][w], w_corr[w], gs);
      } else {
        w_corr[w] = 0.0f;
      }
    }
    const float inv_s = gs > 0.0f ? (1.0f / gs) : 0.0f;
    const int qh = qh_base + g;
    T *o_ptr = out + ((size_t)t * n_q_heads + qh) * D + lane * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < NWARPS; ++w) {
        sum = fmaf(sm_acc[g][w][lane * 4 + i], w_corr[w], sum);
      }
      o_ptr[i] = q4_t<T>(sum * inv_s);
    }
  }
}

// Write [N, n_kv_heads, head_dim] K/V directly into [n_kv_heads, ring_cap, head_dim] ring
// at logical positions `start_pos .. start_pos + N`, fusing `v_scale`.
template <typename T>
static __global__ void q4_dflash_write_ctx_kv_kernel(
    const T *__restrict__ k_in, const T *__restrict__ v_in,
    T *__restrict__ k_ctx, T *__restrict__ v_ctx, int n, int n_kv_heads,
    int head_dim, int ring_cap, int start_pos, float v_scale) {
  const int t = blockIdx.x;
  const int h = blockIdx.y;
  const int d = threadIdx.x;
  if (t >= n || h >= n_kv_heads || d >= head_dim) return;
  const size_t src = ((size_t)t * n_kv_heads + h) * head_dim + d;
  const int rp = (start_pos + t) % ring_cap;
  const size_t dst = ((size_t)h * ring_cap + rp) * head_dim + d;
  k_ctx[dst] = k_in[src];
  v_ctx[dst] =
      (v_scale == 1.0f) ? v_in[src] : q4_t<T>(q4_f(v_in[src]) * v_scale);
}

// Fused residual add + RMSNorm (or standalone RMSNorm when delta == nullptr).
template <typename T>
static __global__ void q4_dflash_add_rmsnorm_kernel(
    const T *__restrict__ res, const T *__restrict__ delta,
    const T *__restrict__ weight, T *__restrict__ res_out,
    T *__restrict__ norm_out, int m, int hidden, float eps) {
  const int t = blockIdx.x;
  if (t >= m) return;
  const int tid = threadIdx.x;
  const size_t row_off = (size_t)t * hidden;
  float ss = 0.0f;
  for (int c = tid; c < hidden; c += blockDim.x) {
    float v = q4_f(res[row_off + c]);
    if (delta != nullptr) {
      v = q4_f(q4_t<T>(v + q4_f(delta[row_off + c])));
      if (res_out != nullptr) res_out[row_off + c] = q4_t<T>(v);
    }
    ss = fmaf(v, v, ss);
  }
  __shared__ float sm[8];
  const int warp = tid >> 5;
  const int lane = tid & 31;
  ss = q4_warp_sum(ss);
  if (lane == 0) sm[warp] = ss;
  __syncthreads();
  if (warp == 0) {
    float total = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
    total = q4_warp_sum(total);
    if (lane == 0) sm[0] = rsqrtf(total / (float)hidden + eps);
  }
  __syncthreads();
  const float inv = sm[0];
  for (int c = tid; c < hidden; c += blockDim.x) {
    float v = (delta != nullptr && res_out != nullptr)
                  ? q4_f(res_out[row_off + c])
                  : (delta != nullptr
                         ? q4_f(q4_t<T>(q4_f(res[row_off + c]) +
                                        q4_f(delta[row_off + c])))
                         : q4_f(res[row_off + c]));
    norm_out[row_off + c] = q4_t<T>(v * inv * q4_f(weight[c]));
  }
}

extern "C" void naiwa_qwen4_dflash_grouped_conv(
    const void *x, const void *coeffs, const float *base, void *out, int m,
    int hidden, int taps, int num_groups, int group_size, int side, int dtype,
    int64_t stream) {
  if (m <= 0 || hidden <= 0) return;
  const cudaStream_t s = (cudaStream_t)stream;
  const int total = m * hidden;
  const int grid = (total + 255) / 256;
  Q4_DISPATCH(dtype, {
    q4_dflash_grouped_conv_kernel<scalar_t><<<grid, 256, 0, s>>>(
        (const scalar_t *)x, (const scalar_t *)coeffs, base, (scalar_t *)out, m,
        hidden, taps, num_groups, group_size, side);
  });
}

extern "C" void naiwa_qwen4_dflash_qk_norm_rope(
    void *q, void *k, const void *q_norm_w, const void *k_norm_w,
    const void *cos, const void *sin, int m, int n_q_heads, int n_kv_heads,
    int head_dim, int half_rot, float eps, int dtype, int64_t stream) {
  if (m <= 0 || (n_q_heads + n_kv_heads) <= 0) return;
  const cudaStream_t s = (cudaStream_t)stream;
  const dim3 grid(n_q_heads + n_kv_heads, m, 1);
  Q4_DISPATCH(dtype, {
    q4_dflash_qk_norm_rope_kernel<scalar_t><<<grid, 32, 0, s>>>(
        (scalar_t *)q, (scalar_t *)k, (const scalar_t *)q_norm_w,
        (const scalar_t *)k_norm_w, (const scalar_t *)cos,
        (const scalar_t *)sin, m, n_q_heads, n_kv_heads, head_dim, half_rot,
        eps);
  });
}

extern "C" void naiwa_qwen4_dflash_causal_gqa(
    const void *q, const void *k_ctx, const void *v_ctx, const void *k_blk,
    const void *v_blk, const unsigned int *prefix_len_dev, void *out, int m,
    int prefix_len_val, int ring_cap, int sliding_window, int n_q_heads,
    int n_kv_heads, int is_causal, float scale, float v_scale, int dtype,
    int64_t stream) {
  if (m <= 0 || n_q_heads <= 0) return;
  const cudaStream_t s = (cudaStream_t)stream;
  if (n_kv_heads > 0 && (n_q_heads % n_kv_heads) == 0 &&
      ((n_q_heads / n_kv_heads) % 4) == 0) {
    const dim3 grid(m, n_q_heads / 4, 1);
    const dim3 block(32, 8, 1);
    Q4_DISPATCH(dtype, {
      q4_dflash_causal_gqa_grouped_kernel<scalar_t, 4><<<grid, block, 0, s>>>(
          (const scalar_t *)q, (const scalar_t *)k_ctx, (const scalar_t *)v_ctx,
          (const scalar_t *)k_blk, (const scalar_t *)v_blk, prefix_len_dev,
          (scalar_t *)out, m, prefix_len_val, ring_cap, sliding_window,
          n_q_heads, n_kv_heads, is_causal, scale, v_scale);
    });
    return;
  }
  const dim3 grid(m, n_q_heads, 1);
  const dim3 block(32, 4, 1);
  Q4_DISPATCH(dtype, {
    q4_dflash_causal_gqa_kernel<scalar_t><<<grid, block, 0, s>>>(
        (const scalar_t *)q, (const scalar_t *)k_ctx, (const scalar_t *)v_ctx,
        (const scalar_t *)k_blk, (const scalar_t *)v_blk, prefix_len_dev,
        (scalar_t *)out, m, prefix_len_val, ring_cap, sliding_window, n_q_heads,
        n_kv_heads, is_causal, scale, v_scale);
  });
}

extern "C" void naiwa_qwen4_dflash_write_ctx_kv(
    const void *k_in, const void *v_in, void *k_ctx, void *v_ctx, int n,
    int n_kv_heads, int head_dim, int ring_cap, int start_pos, float v_scale,
    int dtype, int64_t stream) {
  if (n <= 0 || n_kv_heads <= 0) return;
  const cudaStream_t s = (cudaStream_t)stream;
  const dim3 grid(n, n_kv_heads, 1);
  Q4_DISPATCH(dtype, {
    q4_dflash_write_ctx_kv_kernel<scalar_t><<<grid, head_dim, 0, s>>>(
        (const scalar_t *)k_in, (const scalar_t *)v_in, (scalar_t *)k_ctx,
        (scalar_t *)v_ctx, n, n_kv_heads, head_dim, ring_cap, start_pos,
        v_scale);
  });
}

extern "C" void naiwa_qwen4_dflash_add_rmsnorm(
    const void *res, const void *delta, const void *weight, void *res_out,
    void *norm_out, int m, int hidden, float eps, int dtype, int64_t stream) {
  if (m <= 0 || hidden <= 0) return;
  const cudaStream_t s = (cudaStream_t)stream;
  Q4_DISPATCH(dtype, {
    q4_dflash_add_rmsnorm_kernel<scalar_t><<<m, 256, 0, s>>>(
        (const scalar_t *)res, (const scalar_t *)delta,
        (const scalar_t *)weight, (scalar_t *)res_out, (scalar_t *)norm_out, m,
        hidden, eps);
  });
}
