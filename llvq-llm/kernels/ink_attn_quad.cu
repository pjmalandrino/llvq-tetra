// ink_attn_quad: the int8 g64 attention rows of Inkling 2 Mini, four weight
// rows a warp. Lever `Levers::attn_quad` (`docs/plan-noyau-attention-2026-12-13.md`),
// off by default. Appended after `ink_attn.cu`, `ink_attn_q8.cu` and
// `ink_attn_rows_q8.cu` in a unit of its own (`AttnUnit::Quad`): no served
// unit changes.
//
// What changes, and what does not. Today's kernels (`ad_products_q8`,
// `ad_out_q8`, `ad_products_rows_q8w`, `ad_out_rows_q8w`) give a warp one
// weight row: each lane reads the sixteen activations of each of its chunks,
// lanes 64 bytes apart, so a warp's activation load touches sixteen 128-byte
// lines. That read is paid once per weight row and activation row, and it is
// what grows with the rows of a pass (the plan, section 2). Here a warp takes
// four consecutive weight rows: the activations of a chunk are read once and
// feed the four rows' chains. The plain products also read the activation by
// 16-byte loads where it starts on 16 bytes, four where today's kernel issues
// sixteen four-byte loads.
//
// Every row's value is today's, bit for bit: for weight row r and activation
// row t, lane l takes the 16-weight chunks l, l + 32, ... in ascending order,
// each through the same `q8_dot16` (fma(s, q, b), then fma into the chain, in
// index order), then the same `wsum`. Only which warp computes the row, and
// how the operands reach the registers, differ. Replayed byte for byte against
// today's kernels by `llvq-cuda/tests/ink_attn_quad_matches_q8.rs`.
//
// Launch: QUAD_TG threads a block, QUAD_R weight rows a warp, so a block
// covers QUAD_TG / 32 * QUAD_R weight rows: grid = rows / 16 rounded up.

#define QUAD_R 4u
#define QUAD_TG 128u

// Sixteen activations from p, by four 16-byte loads when `al` (p on 16 bytes),
// else by sixteen four-byte loads. The same values either way.
__device__ __forceinline__ void quad_x16(const float* p, bool al, float x[16])
{
    if (al) {
        x16_load(p, x);
    } else {
#pragma unroll
        for (u32 u = 0; u < 16u; u++) { x[u] = p[u]; }
    }
}

// The first weight row of this warp; rows past `rows` are clamped onto it and
// never written.
__device__ __forceinline__ u32 quad_r0()
{
    return (blockIdx.x * (QUAD_TG / 32u) + (threadIdx.x >> 5)) * QUAD_R;
}

// The chunk i of the warp's four weight rows and the pair of its group, all
// loaded before any is used.
__device__ __forceinline__ void quad_load(const uint4* const wr[QUAD_R], const u32* const pr[QUAD_R], u32 i, uint4 w[QUAD_R], u32 p[QUAD_R])
{
#pragma unroll
    for (u32 a = 0; a < QUAD_R; a++) {
        w[a] = wr[a][i];
        p[a] = pr[a][i >> 2];
    }
}

// `ad_products_q8`, four weight rows a warp: out[r] = x(r) . w[r]. Rows below
// q_rows read the query input, the next k_rows the key input, the rest the
// value input.
extern "C" __global__ void ad_products_q8q(
    const float* xq, const float* xk, const float* xv,
    const u32* codes,
    const u32* pairs,
    float* out,
    u32 h, u32 rows, u32 q_rows, u32 k_rows)
{
    const u32 lane = threadIdx.x & 31u;
    const u32 r0 = quad_r0();
    if (r0 >= rows) { return; }
    const u32 nr = rows - r0 < QUAD_R ? rows - r0 : QUAD_R;
    const u32 n16 = h / 16u;
    const uint4* wr[QUAD_R];
    const u32* pr[QUAD_R];
    const float* xr[QUAD_R];
#pragma unroll
    for (u32 a = 0; a < QUAD_R; a++) {
        const u32 r = r0 + (a < nr ? a : 0u);
        wr[a] = reinterpret_cast<const uint4*>(codes + (unsigned long long)r * (h / 4u));
        pr[a] = pairs + (unsigned long long)r * (h / 64u);
        xr[a] = r < q_rows ? xq : (r < q_rows + k_rows ? xk : xv);
    }
    // One input for the warp's rows unless they straddle a boundary.
    const bool same = xr[0] == xr[nr - 1u];
    bool al = true;
#pragma unroll
    for (u32 a = 0; a < QUAD_R; a++) { al = al && (((unsigned long long)xr[a] & 15ull) == 0ull); }
    float acc[QUAD_R];
#pragma unroll
    for (u32 a = 0; a < QUAD_R; a++) { acc[a] = 0.0f; }
    for (u32 i = lane; i < n16; i += 32u) {
        uint4 w[QUAD_R];
        u32 p[QUAD_R];
        quad_load(wr, pr, i, w, p);
        if (same) {
            float xs[16];
            quad_x16(xr[0] + 16u * i, al, xs);
#pragma unroll
            for (u32 a = 0; a < QUAD_R; a++) { acc[a] = q8_dot16(w[a], p[a], xs, acc[a]); }
        } else {
#pragma unroll
            for (u32 a = 0; a < QUAD_R; a++) {
                float xs[16];
                quad_x16(xr[a] + 16u * i, al, xs);
                acc[a] = q8_dot16(w[a], p[a], xs, acc[a]);
            }
        }
    }
#pragma unroll
    for (u32 a = 0; a < QUAD_R; a++) {
        const float s = wsum(acc[a]);
        if (lane == 0u && a < nr) { out[r0 + a] = s; }
    }
}

// `ad_out_q8`, four weight rows a warp: out[r] = (a * gate) . wo[r]. The gate
// product is formed by the same `__fmul_rn` and staged in shared memory once a
// block, as a float4 array so the 16-byte reads are aligned.
extern "C" __global__ void ad_out_q8q(
    const float* av,
    const float* gate,
    const u32* codes,
    const u32* pairs,
    float* out,
    u32 din, u32 rows)
{
    __shared__ float4 XQ4[Q8_MAX_DIN / 4u];
    float* XQ = reinterpret_cast<float*>(XQ4);
    for (u32 c = threadIdx.x; c < din; c += blockDim.x) { XQ[c] = __fmul_rn(av[c], gate[c]); }
    __syncthreads();
    const u32 lane = threadIdx.x & 31u;
    const u32 r0 = quad_r0();
    if (r0 >= rows) { return; }
    const u32 nr = rows - r0 < QUAD_R ? rows - r0 : QUAD_R;
    const u32 n16 = din / 16u;
    const uint4* wr[QUAD_R];
    const u32* pr[QUAD_R];
#pragma unroll
    for (u32 a = 0; a < QUAD_R; a++) {
        const u32 r = r0 + (a < nr ? a : 0u);
        wr[a] = reinterpret_cast<const uint4*>(codes + (unsigned long long)r * (din / 4u));
        pr[a] = pairs + (unsigned long long)r * (din / 64u);
    }
    float acc[QUAD_R];
#pragma unroll
    for (u32 a = 0; a < QUAD_R; a++) { acc[a] = 0.0f; }
    for (u32 i = lane; i < n16; i += 32u) {
        uint4 w[QUAD_R];
        u32 p[QUAD_R];
        quad_load(wr, pr, i, w, p);
        float xs[16];
        x16_load(XQ + 16u * i, xs);
#pragma unroll
        for (u32 a = 0; a < QUAD_R; a++) { acc[a] = q8_dot16(w[a], p[a], xs, acc[a]); }
    }
#pragma unroll
    for (u32 a = 0; a < QUAD_R; a++) {
        const float s = wsum(acc[a]);
        if (lane == 0u && a < nr) { out[r0 + a] = s; }
    }
}

// `ad_products_rows_q8w`, four weight rows a warp, on the rows packed by
// `ad_pack_rows`: out[t * rows + r] = x_t(r) . w[r]. Row t's inputs start at
// x + t * x_stride: the query at 0, the key at xk_off, the value at xv_off.
extern "C" __global__ void ad_products_rows_q8q(
    const float* x,
    const u32* codes,
    const u32* pairs,
    float* out,
    u32 h, u32 rows, u32 q_rows, u32 k_rows,
    u32 nrows, u32 x_stride, u32 xk_off, u32 xv_off)
{
    const u32 lane = threadIdx.x & 31u;
    const u32 r0 = quad_r0();
    if (r0 >= rows) { return; }
    const u32 nr = rows - r0 < QUAD_R ? rows - r0 : QUAD_R;
    const u32 n16 = h / 16u;
    const uint4* wr[QUAD_R];
    const u32* pr[QUAD_R];
    u32 xo[QUAD_R];
#pragma unroll
    for (u32 a = 0; a < QUAD_R; a++) {
        const u32 r = r0 + (a < nr ? a : 0u);
        wr[a] = reinterpret_cast<const uint4*>(codes + (unsigned long long)r * (h / 4u));
        pr[a] = pairs + (unsigned long long)r * (h / 64u);
        xo[a] = r < q_rows ? 0u : (r < q_rows + k_rows ? xk_off : xv_off);
    }
    const bool same = xo[0] == xo[nr - 1u];
    float acc[QUAD_R][Q8_ROWS_MAX];
#pragma unroll
    for (u32 a = 0; a < QUAD_R; a++) {
#pragma unroll
        for (u32 t = 0; t < Q8_ROWS_MAX; t++) { acc[a][t] = 0.0f; }
    }
    for (u32 i = lane; i < n16; i += 32u) {
        uint4 w[QUAD_R];
        u32 p[QUAD_R];
        quad_load(wr, pr, i, w, p);
#pragma unroll
        for (u32 t = 0; t < Q8_ROWS_MAX; t++) {
            if (t < nrows) {
                const float* xt = x + (unsigned long long)t * x_stride + 16u * i;
                if (same) {
                    float xs[16];
                    x16_load(xt + xo[0], xs);
#pragma unroll
                    for (u32 a = 0; a < QUAD_R; a++) { acc[a][t] = q8_dot16(w[a], p[a], xs, acc[a][t]); }
                } else {
#pragma unroll
                    for (u32 a = 0; a < QUAD_R; a++) {
                        float xs[16];
                        x16_load(xt + xo[a], xs);
                        acc[a][t] = q8_dot16(w[a], p[a], xs, acc[a][t]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (u32 a = 0; a < QUAD_R; a++) {
#pragma unroll
        for (u32 t = 0; t < Q8_ROWS_MAX; t++) {
            if (t < nrows) {
                const float s = wsum(acc[a][t]);
                if (lane == 0u && a < nr) { out[(unsigned long long)t * rows + r0 + a] = s; }
            }
        }
    }
}

// `ad_out_rows_q8w`, four weight rows a warp, on the packed gated rows
// xg [nrows, din]: out[t * rows + r] = xg_t . wo[r].
extern "C" __global__ void ad_out_rows_q8q(
    const float* xg,
    const u32* codes,
    const u32* pairs,
    float* out,
    u32 din, u32 rows, u32 nrows)
{
    const u32 lane = threadIdx.x & 31u;
    const u32 r0 = quad_r0();
    if (r0 >= rows) { return; }
    const u32 nr = rows - r0 < QUAD_R ? rows - r0 : QUAD_R;
    const u32 n16 = din / 16u;
    const uint4* wr[QUAD_R];
    const u32* pr[QUAD_R];
#pragma unroll
    for (u32 a = 0; a < QUAD_R; a++) {
        const u32 r = r0 + (a < nr ? a : 0u);
        wr[a] = reinterpret_cast<const uint4*>(codes + (unsigned long long)r * (din / 4u));
        pr[a] = pairs + (unsigned long long)r * (din / 64u);
    }
    float acc[QUAD_R][Q8_ROWS_MAX];
#pragma unroll
    for (u32 a = 0; a < QUAD_R; a++) {
#pragma unroll
        for (u32 t = 0; t < Q8_ROWS_MAX; t++) { acc[a][t] = 0.0f; }
    }
    for (u32 i = lane; i < n16; i += 32u) {
        uint4 w[QUAD_R];
        u32 p[QUAD_R];
        quad_load(wr, pr, i, w, p);
#pragma unroll
        for (u32 t = 0; t < Q8_ROWS_MAX; t++) {
            if (t < nrows) {
                float xs[16];
                x16_load(xg + (unsigned long long)t * din + 16u * i, xs);
#pragma unroll
                for (u32 a = 0; a < QUAD_R; a++) { acc[a][t] = q8_dot16(w[a], p[a], xs, acc[a][t]); }
            }
        }
    }
#pragma unroll
    for (u32 a = 0; a < QUAD_R; a++) {
#pragma unroll
        for (u32 t = 0; t < Q8_ROWS_MAX; t++) {
            if (t < nrows) {
                const float s = wsum(acc[a][t]);
                if (lane == 0u && a < nr) { out[(unsigned long long)t * rows + r0 + a] = s; }
            }
        }
    }
}
