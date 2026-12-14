// The greedy pick on the card: every row's first maximum of f32 logits, as
// `decode::pick::first_max` picks it on the host, so the host reads one u32 a
// row instead of the row. Its own NVRTC unit (`inkling::pick_cuda`), behind
// the lever `Levers::device_pick`.
//
// The key of element i of value v orders as first_max's choice: the larger
// value, and on equal values the smaller index. v is mapped to an unsigned
// order (sign flipped for positives, every bit for negatives) with -0 taken as
// +0, the index is stored as 0xFFFFFFFF - i under it, and a NaN takes key 0,
// below every number (first_max's `x > best` is false for it). Every thread
// starts from the key of -inf at index 0, first_max's own start, so a row of
// -inf and NaN picks 0. The host replay is `pick_cuda::key`.

typedef unsigned int u32;
typedef unsigned long long u64;

__device__ __forceinline__ u64 pk_key(float v, u32 i)
{
    if (v != v) return 0ull;
    u32 b = __float_as_uint(v);
    if (b == 0x80000000u) b = 0u;
    const u32 o = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
    return ((u64)o << 32) | (u64)(0xFFFFFFFFu - i);
}

// One block of 1024 threads a row of x [rows, cols] (f32); out u32 [rows].
extern "C" __global__ void pk_first_max(const float* __restrict__ x, u32* __restrict__ out, u32 cols)
{
    __shared__ u64 warp_best[32];
    const float* r = x + (size_t)blockIdx.x * cols;
    u64 best = pk_key(__uint_as_float(0xFF800000u), 0u);
    for (u32 i = threadIdx.x; i < cols; i += blockDim.x) {
        const u64 k = pk_key(r[i], i);
        best = k > best ? k : best;
    }
    for (u32 s = 16u; s > 0u; s >>= 1) {
        const u64 o = __shfl_xor_sync(0xFFFFFFFFu, best, s);
        best = o > best ? o : best;
    }
    const u32 lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    if (lane == 0u) warp_best[warp] = best;
    __syncthreads();
    if (warp == 0u) {
        best = lane < (blockDim.x >> 5) ? warp_best[lane] : 0ull;
        for (u32 s = 16u; s > 0u; s >>= 1) {
            const u64 o = __shfl_xor_sync(0xFFFFFFFFu, best, s);
            best = o > best ? o : best;
        }
        if (lane == 0u) out[blockIdx.x] = 0xFFFFFFFFu - (u32)(best & 0xFFFFFFFFull);
    }
}
