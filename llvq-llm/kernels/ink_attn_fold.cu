// ink_attn_fold: fold A3 of `docs/mesures/inkling-visite-etude-2026-12-11.txt`
// (section 3). `ad_finish_kv` is `ad_finish` of `ink_attn.cu`, line for line,
// and a key or value block also stores its row in the slot's cache buffers at
// position `at`: the key [kv, d, cap] at (head, channel, at), the value
// [kv, cap, d] at (head, at, channel). Those are the two `slice_set` copies of
// `SlotCache::append_kv`, which move the same bits; the host makes room and
// passes the buffers before the launch, and counts the position after it.
//
// NVRTC has no filesystem: the host appends this file after `ink_attn.cu`, in
// a unit of its own; the unit of the served attention does not change.

extern "C" __global__ void ad_finish_kv(
    const float* P,
    const u16* small,
    float* ring_k,
    float* ring_v,
    float* out,
    float* kc,
    float* vc,
    u32 nh, u32 nkv, u32 hd, u32 dr, u32 ext, u32 taps, u32 dyn, u32 has_tau, u32 pos_k, u32 pos_v,
    u32 off_r, u32 off_s, u32 off_g, u32 off_k, u32 off_pk, u32 off_v, u32 off_pv,
    u32 so_rs, u32 so_rp, u32 so_kc, u32 so_vc,
    u32 oo_k, u32 oo_v, u32 oo_rel, u32 oo_s, u32 oo_g,
    float qk_thr, float rel_thr, float clip_eps, float eps, float inv_hd, float tau, float conv_scale,
    u32 cap, u32 at)
{
    __shared__ float X[MAX_HD];
    __shared__ float SQ[MAX_HD];
    __shared__ float R[MAX_DREL];
    __shared__ float RS[MAX_DREL];
    __shared__ float FAC[2];
    const u32 g = blockIdx.x;
    const u32 tid = threadIdx.x;
    if (g < nh) {
        const u32 h = g;
        for (u32 c = tid; c < hd; c += FIN_TG) {
            float v = P[h * hd + c] * bfv(small, h * hd + c);
            X[c] = v;
            SQ[c] = v * v;
        }
        for (u32 j = tid; j < dr; j += FIN_TG) {
            float v = P[off_r + h * dr + j] * bfv(small, so_rs + h * dr + j);
            R[j] = v;
            RS[j] = v * v;
        }
        __syncthreads();
        if (tid == 0u) {
            FAC[0] = clip_factor(SQ, hd, qk_thr, clip_eps);
            FAC[1] = clip_factor(RS, dr, rel_thr, clip_eps);
        }
        __syncthreads();
        for (u32 c = tid; c < hd; c += FIN_TG) {
            float q = X[c] * FAC[0];
            if (has_tau != 0u) { q = q * tau; }
            out[h * hd + c] = q;
        }
        for (u32 j = tid; j < dr; j += FIN_TG) {
            float r = R[j] * FAC[1];
            if (has_tau != 0u) { r = r * tau; }
            R[j] = r;
        }
        __syncthreads();
        for (u32 e = tid; e < ext; e += FIN_TG) {
            float acc = 0.0f;
            for (u32 j = 0; j < dr; j++) {
                acc = acc + R[j] * bfv(small, so_rp + j * ext + e);
            }
            out[oo_rel + h * ext + e] = acc;
        }
        if (tid == 0u) { out[oo_s + h] = P[off_s + h]; }
        for (u32 c = tid; c < hd; c += FIN_TG) {
            float v = P[off_g + h * hd + c];
            float z = expf(-v) + 1.0f;
            out[oo_g + h * hd + c] = 1.0f / z;
        }
        return;
    }
    const bool is_k = g < nh + nkv;
    const u32 hh = is_k ? g - nh : g - nh - nkv;
    const u32 C = nkv * hd;
    float* ring = is_k ? ring_k : ring_v;
    const u32 pos = is_k ? pos_k : pos_v;
    const u32 off = is_k ? off_k : off_v;
    const u32 offp = is_k ? off_pk : off_pv;
    const u32 so = is_k ? so_kc : so_vc;
    for (u32 c = tid; c < hd; c += FIN_TG) {
        const u32 ch = hh * hd + c;
        float x = P[off + ch];
        float y = dyn != 0u
            ? conv_dyn(ring, small, so, P + offp + hh * taps, x, ch, C, taps, pos, conv_scale)
            : conv_static(ring, small, so, x, ch, C, taps, pos, conv_scale);
        X[c] = y;
        SQ[c] = y * y;
    }
    __syncthreads();
    if (tid == 0u) {
        if (is_k) {
            FAC[0] = clip_factor(SQ, hd, qk_thr, clip_eps);
        } else {
            // layers::rms_unweighted: recip(sqrt(mean(x^2) + eps)).
            float ms = cpu_sum(SQ, hd) * inv_hd + eps;
            FAC[0] = 1.0f / sqrtf(ms);
        }
    }
    __syncthreads();
    const u32 oo = is_k ? oo_k : oo_v;
    for (u32 c = tid; c < hd; c += FIN_TG) {
        float y = X[c] * FAC[0];
        out[oo + hh * hd + c] = y;
        if (is_k) {
            kc[((unsigned long long)(hh * hd + c)) * cap + at] = y;
        } else {
            vc[((unsigned long long)hh * cap + at) * hd + c] = y;
        }
    }
}
