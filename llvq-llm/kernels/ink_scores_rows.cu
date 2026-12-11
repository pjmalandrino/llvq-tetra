// ink_scores_rows: the scores of T decoded attention rows in one launch, for
// stage fT of the draft route on CUDA. NVRTC sees it after a copy of
// `ink_scores.cu` whose `attn_row` became `attn_row_body(bx_, ...)`
// (`llvq_cuda::bodies::kernel_bodies`).
//
// Grid nh * T: block (t, head) runs the served body for row t at position
// pos0 + t over the keys and values the cache holds, its own keys and the
// keys of the rows before it included, and none after it: the positions it
// sees are those of `attn_scores::visible`, so its output is the one-row
// launch's, bit for bit. Row t's query, relative logits and sinks start at
// t * q_stride, t * rel_stride, t * s_stride; its output and scratch at
// t * out_stride, which holds nh * hd + nh * nvis of the last row.

extern "C" __global__ void attn_rows(
    const float* q,
    const float* rel,
    const float* sinks,
    const float* kb,
    const float* vb,
    float* out,
    u32 nh, u32 nkv, u32 hd, u32 extent,
    u32 pos0, u32 window,
    u32 ks_h, u32 ks_p, u32 ks_d,
    u32 vs_h, u32 vs_p, u32 vs_d,
    float scale,
    u32 q_stride, u32 rel_stride, u32 s_stride, u32 out_stride)
{
    const u32 t = blockIdx.x / nh;
    const u32 bx = blockIdx.x % nh;
    const u32 pos = pos0 + t;
    // attn_scores::visible: lo = pos + 1 - window when the window is shorter, else 0.
    const u32 lo = (window != 0u && pos + 1u > window) ? pos + 1u - window : 0u;
    const u32 nvis = pos + 1u - lo;
    attn_row_body(bx, q + (unsigned long long)t * q_stride, rel + (unsigned long long)t * rel_stride,
                  sinks + (unsigned long long)t * s_stride, kb, vb, out + (unsigned long long)t * out_stride, nh, nkv,
                  hd, extent, pos, lo, nvis, ks_h, ks_p, ks_d, vs_h, vs_p, vs_d, scale);
}
