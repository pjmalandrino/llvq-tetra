// tv_emb_q4_xf: `tv_emb_q4_h` reading an f32 activation and storing f32, the
// int4 g64 output head of a model that runs in f32 (Inkling 2 Mini), CUDA
// twin of `tv_emb_q4_metal_xf`. The staging, the lane order, the
// dequantization and the reduction are `tv_emb_q4_h`'s; only the types of `x`
// and `y` change, so neither the hidden state nor a logit is narrowed to f16.
//
// Composition: llvq_slot.cuh, matvec.cu, emb_q4.cu (e4_deq), then this file.
// The host owes `d * 4` bytes of shared memory and a row count that fills
// whole blocks.
extern "C" __global__ void tv_emb_q4_xf(const u32* __restrict__ wq,
                                        const unsigned short* __restrict__ scales,
                                        const unsigned short* __restrict__ biases,
                                        const float* __restrict__ x,
                                        float* __restrict__ y,
                                        u32 d, u32 gpr, u32 x_off, u32 y_off)
{
    extern __shared__ float xs[];
    u32 lane = threadIdx.x & 31u;
    u32 row  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    for (u32 i = threadIdx.x; i < d; i += blockDim.x) xs[i] = x[x_off + i];
    __syncthreads();

    u32 nwords = d >> 3;
    u32 w0 = row * nwords;
    u32 s0 = row * gpr;
    float acc = 0.0f;
    for (u32 wi = lane; wi < nwords; wi += 32u) {
        u32 p = wq[w0 + wi];
        u32 c = wi << 3;
        u32 sb = scales[s0 + (c >> 6)];
        u32 bb = biases[s0 + (c >> 6)];
#pragma unroll
        for (u32 k = 0; k < 8u; ++k)
            acc = __fmaf_rn(e4_deq((p >> (4u * k)) & 0xfu, sb, bb), xs[c + k], acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) y[y_off + row] = acc;
}

// The same head for up to HEAD_ROWS_MAX rows in one launch (2026-12-12): the
// verification rows of `--spec` launched `tv_emb_q4_xf` once a row, and the
// L4 census put four rows at 4.55 ms of a 66.8 ms pass, the table read four
// times. Here a warp reads its vocabulary row's words once and keeps one sum a
// row. Row t's sum takes `tv_emb_q4_xf`'s words in its lane order, each weight
// dequantized by the same `e4_deq` and fused into the sum in column order, the
// same `warp_sum`: each row's logits are the one-row launch's, bit for bit.
// Row t's activation is read at x + x_off + t * d as two 16-byte loads a word
// (the host owes x_off % 4 == 0 and a 16-byte-aligned x), not staged in shared
// memory, so the block's footprint does not grow with the rows. Row t's
// logits go to y + y_off + t * vocab, vocab = the rows of the table.
#define HEAD_ROWS_MAX 8u

extern "C" __global__ void tv_emb_q4_xf_rows(const u32* __restrict__ wq,
                                             const unsigned short* __restrict__ scales,
                                             const unsigned short* __restrict__ biases,
                                             const float* __restrict__ x,
                                             float* __restrict__ y,
                                             u32 d, u32 gpr, u32 x_off, u32 y_off, u32 nrows, u32 vocab)
{
    u32 lane = threadIdx.x & 31u;
    u32 row  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    u32 nwords = d >> 3;
    u32 w0 = row * nwords;
    u32 s0 = row * gpr;
    float acc[HEAD_ROWS_MAX];
#pragma unroll
    for (u32 t = 0; t < HEAD_ROWS_MAX; ++t) acc[t] = 0.0f;
    for (u32 wi = lane; wi < nwords; wi += 32u) {
        u32 p = wq[w0 + wi];
        u32 c = wi << 3;
        u32 sb = scales[s0 + (c >> 6)];
        u32 bb = biases[s0 + (c >> 6)];
        float wv[8];
#pragma unroll
        for (u32 k = 0; k < 8u; ++k) wv[k] = e4_deq((p >> (4u * k)) & 0xfu, sb, bb);
#pragma unroll
        for (u32 t = 0; t < HEAD_ROWS_MAX; ++t) {
            if (t < nrows) {
                const float4* xp = reinterpret_cast<const float4*>(x + x_off + (unsigned long long)t * d + c);
                const float4 u = xp[0];
                const float4 v = xp[1];
                const float xs8[8] = { u.x, u.y, u.z, u.w, v.x, v.y, v.z, v.w };
#pragma unroll
                for (u32 k = 0; k < 8u; ++k) acc[t] = __fmaf_rn(wv[k], xs8[k], acc[t]);
            }
        }
    }
#pragma unroll
    for (u32 t = 0; t < HEAD_ROWS_MAX; ++t) {
        if (t < nrows) {
            float a = warp_sum(acc[t]);
            if (lane == 0) y[y_off + (unsigned long long)t * vocab + row] = a;
        }
    }
}
