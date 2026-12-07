// Minimal mapped-memory doorbell kernels (zero stream syncs, zero host callbacks).
//
// Single protocol in both directions:
//   payload stores -> __threadfence_system() -> volatile counter update.
//
// 1. doorbell_d2h: GPU -> CPU copy of 1 or 2 contiguous 32-bit word spans (covers both
//    TopkDoorbell [ids + weights] and ActivationDoorbell [f32 activations]), then *d_seq += 1.
// 2. doorbell_h2d: CPU -> GPU spin on *d_seq >= target, copy n 32-bit words to device dst, then
//    publish *d_consumed = target for host ring backpressure.
#include <cuda_runtime.h>
#include <stdint.h>

__device__ __forceinline__ void copy_u32_span_vec(
    volatile uint32_t* dst,
    const uint32_t* src,
    int n)
{
    if (n <= 0) return;
    // Use 16-byte uint4 stores over PCIe when both pointers are 16-byte aligned (4x fewer TLPs).
    if (n >= 4 && (((uintptr_t)dst | (uintptr_t)src) & 15u) == 0) {
        const int n4 = n >> 2;
        uint4* dst4 = (uint4*)dst;
        const uint4* src4 = (const uint4*)src;
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            dst4[i] = src4[i];
        }
        const int tail = n4 << 2;
        for (int i = tail + threadIdx.x; i < n; i += blockDim.x) {
            dst[i] = src[i];
        }
    } else {
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            dst[i] = src[i];
        }
    }
}

__global__ void doorbell_d2h_kernel(
    volatile uint32_t* d_seq,
    volatile uint32_t* dst0,
    const uint32_t* src0,
    int n0,
    volatile uint32_t* dst1,
    const uint32_t* src1,
    int n1,
    volatile uint32_t* dst2,
    const uint32_t* src2,
    int n2)
{
    copy_u32_span_vec(dst0, src0, n0);
    copy_u32_span_vec(dst1, src1, n1);
    copy_u32_span_vec(dst2, src2, n2);
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        *d_seq = *d_seq + 1u;
    }
}

extern "C" void doorbell_d2h(
    void* d_seq,
    void* dst0,
    const void* src0,
    int n0,
    void* dst1,
    const void* src1,
    int n1,
    void* dst2,
    const void* src2,
    int n2,
    int64_t stream)
{
    doorbell_d2h_kernel<<<1, 256, 0, (cudaStream_t)stream>>>(
        (volatile uint32_t*)d_seq,
        (volatile uint32_t*)dst0, (const uint32_t*)src0, n0,
        (volatile uint32_t*)dst1, (const uint32_t*)src1, n1,
        (volatile uint32_t*)dst2, (const uint32_t*)src2, n2);
}

// Unbounded spin on purpose: the producer is a host worker that always publishes (even on error),
// and silently dropping a payload would corrupt the model output.
__global__ void doorbell_h2d_kernel(
    const volatile uint32_t* d_seq,
    uint32_t target,
    const volatile uint32_t* d_payload,
    volatile uint32_t* d_consumed,
    uint32_t* dst,
    int n)
{
    if (threadIdx.x == 0) {
        while (*d_seq < target) {
#if __CUDA_ARCH__ >= 700
            __nanosleep(200);
#endif
        }
        __threadfence_system();
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        dst[i] = d_payload[i];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        *d_consumed = target;
    }
}

extern "C" void doorbell_h2d(
    void* d_seq,
    uint32_t target,
    void* d_payload,
    void* d_consumed,
    void* dst,
    int n,
    int64_t stream)
{
    doorbell_h2d_kernel<<<1, 128, 0, (cudaStream_t)stream>>>(
        (const volatile uint32_t*)d_seq,
        target,
        (const volatile uint32_t*)d_payload,
        (volatile uint32_t*)d_consumed,
        (uint32_t*)dst,
        n);
}
