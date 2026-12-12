// Runs the drafter kernels of Inkling 2 Mini (`llvq-llm/kernels/ink_draft.cu`,
// lever `fused` of `inkrun --draft-levers`) on the CPU through host_grid.h
// (real 32-lane warps, real barriers and shuffles, one CTA at a time) and, on
// the same inputs, a transcription of the candle op chains each kernel
// replaces (`inkling::draft`, candle 0.9.2's `reduce.cu`, `affine.cu`,
// `binary.cu`, `unary.cu` and `candle_nn::rotary_emb::rope`): op by op, each
// candle reduction in its block and tree order, each bf16 operation rounded
// once. A harness, not a reference model of the card: `tanhf`, `expf` and
// `sqrtf` are the host's on both sides, so they cancel; the card's check of
// `inkrun --draft-levers` (draft identity) is what tests them against candle.
// Built with -ffp-contract=off, so the transcription's `x * mul + add` is two
// rounded operations where the kernel writes one fma.
//
// stdin : one command, a u8 tag then its arguments, little-endian
//   'R' u32 n, rows, has_d; f32 inv_n, eps; u16 h[rows*n], d[rows*n]; f32 w[n]
//   'Q' u32 nh, kvh, hd, t; f32 inv_hd, eps; u16 q[t*nh*hd], k[t*kvh*hd],
//       v[t*kvh*hd]; f32 qw[hd], kw[hd]; u16 cs[t*hd/2], sn[t*hd/2]
//   'S' u32 rows, n; f32 mul; u16 s[rows*n]
//   'I' u32 r, hh, vocab, prev; u16 state[r], w1[vocab*r], row[hh], frnn[hh]
//   'B' u32 n; u16 p[n], b[n]
//   'G' u32 r; u16 pb[3r], g[r], st[r]
//   'O' u32 n; u16 delta[n], hob[n], row[n]
//   'P' u32 n, npad; f32 inv_cap, cap; f32 l[npad]
// stdout: u64 the kernel output's words still holding the poison, u64 the
//         output's byte length L, then the kernel's L bytes, then the
//         transcription's L bytes.

#include "host_grid.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#undef __shared__
#define __shared__ static
namespace dk {
#include "../../llvq-llm/kernels/ink_draft.cu"
}  // namespace dk
#undef __shared__
#define __shared__

typedef unsigned int U32;
typedef unsigned short U16;

static const U32 POISON32 = 0x7fc0deadu;
static const U16 POISON16 = 0x7fdeu;

template <class T>
static std::vector<T> rd(size_t n) {
    std::vector<T> v(n);
    if (n && std::fread(v.data(), sizeof(T), n, stdin) != n) {
        std::fprintf(stderr, "short read\n");
        std::exit(2);
    }
    return v;
}

template <class T>
static T rd1() {
    return rd<T>(1)[0];
}

// ---- the transcription: candle's semantics, written apart from the kernel ----

static float tf(U16 b) {
    U32 u = (U32)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// `__float2bfloat16`: round to nearest, ties to even; a NaN is 0x7fff.
static U16 tb(float f) {
    U32 u;
    std::memcpy(&u, &f, 4);
    if (std::isnan(f)) return 0x7fff;
    const U32 lsb = (u >> 16) & 1u;
    return (U16)((u + 0x7fffu + lsb) >> 16);
}

// bf16 operators of cuda_bf16.hpp on sm_80 and later: one correctly rounded result.
static U16 badd(U16 a, U16 b) { return tb(tf(a) + tf(b)); }
static U16 bmul(U16 a, U16 b) { return tb(tf(a) * tf(b)); }
static U16 bsub(U16 a, U16 b) { return tb(tf(a) - tf(b)); }

static size_t block_of(size_t n) {
    size_t b = std::min<size_t>(1024, n), p = 1;
    while (p < b) p <<= 1;
    return p;
}

// reduce.cu `fast_sum` over one row.
static float fast_sum(const std::vector<float>& x) {
    const size_t nb = block_of(x.size());
    std::vector<float> shr(nb, 0.0f);
    for (size_t t = 0; t < nb; t++)
        for (size_t i = t; i < x.size(); i += nb) shr[t] += x[i];
    for (size_t s = nb / 2; s > 0; s >>= 1)
        for (size_t t = 0; t < s; t++) shr[t] += shr[t + s];
    return shr[0];
}

// reduce.cu `fast_max` over one row (maxg = fmaxf).
static float fast_max(const std::vector<float>& x) {
    const size_t nb = block_of(x.size());
    std::vector<float> shr(nb, -INFINITY);
    for (size_t t = 0; t < nb; t++)
        for (size_t i = t; i < x.size(); i += nb) shr[t] = std::fmax(shr[t], x[i]);
    for (size_t s = nb / 2; s > 0; s >>= 1)
        for (size_t t = 0; t < s; t++) shr[t] = std::fmax(shr[t], shr[t + s]);
    return shr[0];
}

// reduce.cu `fast_argmax` over one row.
static U32 fast_argmax(const std::vector<float>& x) {
    const size_t nb = block_of(x.size());
    std::vector<float> shr(nb, -INFINITY);
    std::vector<U32> idx(nb, 0xffffffffu);
    for (size_t t = 0; t < nb; t++) {
        bool not_set = true;
        for (size_t i = t; i < x.size(); i += nb) {
            if (not_set || x[i] > shr[t]) {
                shr[t] = x[i];
                idx[t] = (U32)i;
                not_set = false;
            }
        }
    }
    for (size_t s = nb / 2; s > 0; s >>= 1)
        for (size_t t = 0; t < s; t++)
            if (shr[t + s] > shr[t]) {
                shr[t] = shr[t + s];
                idx[t] = idx[t + s];
            }
    return idx[0];
}

// `inkling::draft::rms` on one bf16 row: to_dtype(F32), sqr, mean_keepdim
// (fast_sum then affine(1/n, 0)), affine(1, eps), sqrt, broadcast_div,
// broadcast_mul by the f32 weight, to_dtype(BF16).
static std::vector<U16> rms_row(const U16* x, size_t n, const float* w, float eps) {
    std::vector<float> x32(n), sq(n);
    for (size_t i = 0; i < n; i++) {
        x32[i] = tf(x[i]);
        sq[i] = x32[i] * x32[i];
    }
    const float mul = (float)(1.0 / (double)n);
    const float ms = fast_sum(sq) * mul + 0.0f;
    const float sd = std::sqrt(ms * 1.0f + eps);
    std::vector<U16> y(n);
    for (size_t i = 0; i < n; i++) y[i] = tb((x32[i] / sd) * w[i]);
    return y;
}

// candle_nn's `rope` (half split) on one row of hd bf16 values.
static void rope_row(const U16* x, const U16* c, const U16* s, size_t hd, U16* dst) {
    const size_t h = hd / 2;
    for (size_t i = 0; i < h; i++) {
        dst[i] = bsub(bmul(x[i], c[i]), bmul(x[i + h], s[i]));
        dst[i + h] = badd(bmul(x[i], s[i]), bmul(x[i + h], c[i]));
    }
}

// ---- driving ----

static void emit(const void* kernel, const void* ref, size_t bytes, unsigned long long poisoned) {
    const unsigned long long len = bytes;
    std::fwrite(&poisoned, 8, 1, stdout);
    std::fwrite(&len, 8, 1, stdout);
    std::fwrite(kernel, 1, bytes, stdout);
    std::fwrite(ref, 1, bytes, stdout);
}

static unsigned long long count16(const std::vector<U16>& v) {
    return (unsigned long long)std::count(v.begin(), v.end(), POISON16);
}

static unsigned long long count32(const std::vector<float>& v) {
    unsigned long long n = 0;
    for (float f : v) {
        U32 b;
        std::memcpy(&b, &f, 4);
        n += b == POISON32;
    }
    return n;
}

static std::vector<float> poisoned32(size_t n) {
    std::vector<float> v(n);
    for (auto& f : v) std::memcpy(&f, &POISON32, 4);
    return v;
}

int main() {
    const unsigned char tag = rd1<unsigned char>();
    if (tag == 'R') {
        const U32 n = rd1<U32>(), rows = rd1<U32>(), has_d = rd1<U32>();
        const float inv_n = rd1<float>(), eps = rd1<float>();
        auto h = rd<U16>((size_t)rows * n), d = rd<U16>((size_t)rows * n);
        auto w = rd<float>(n);
        std::vector<U16> out((size_t)2 * rows * n, POISON16);
        hostgrid::launch_seq(rows, (unsigned)block_of(n),
                             [&] { dk::dr_add_rms(h.data(), d.data(), w.data(), out.data(), n, rows, has_d, inv_n, eps); });
        std::vector<U16> ref((size_t)2 * rows * n);
        for (U32 r = 0; r < rows; r++) {
            U16* hp = ref.data() + (size_t)r * n;
            for (U32 i = 0; i < n; i++) hp[i] = has_d ? badd(h[(size_t)r * n + i], d[(size_t)r * n + i]) : h[(size_t)r * n + i];
            auto y = rms_row(hp, n, w.data(), eps);
            std::copy(y.begin(), y.end(), ref.begin() + (size_t)rows * n + (size_t)r * n);
        }
        emit(out.data(), ref.data(), out.size() * 2, count16(out));
    } else if (tag == 'Q') {
        const U32 nh = rd1<U32>(), kvh = rd1<U32>(), hd = rd1<U32>(), t = rd1<U32>();
        const float inv_hd = rd1<float>(), eps = rd1<float>();
        auto q = rd<U16>((size_t)t * nh * hd), k = rd<U16>((size_t)t * kvh * hd), v = rd<U16>((size_t)t * kvh * hd);
        auto qw = rd<float>(hd), kw = rd<float>(hd);
        auto cs = rd<U16>((size_t)t * hd / 2), sn = rd<U16>((size_t)t * hd / 2);
        const size_t total = (size_t)(nh + 2 * kvh) * t * hd;
        std::vector<U16> out(total, POISON16);
        hostgrid::launch_seq((nh + 2 * kvh) * t, hd, [&] {
            dk::dr_qkv(q.data(), k.data(), v.data(), qw.data(), kw.data(), cs.data(), sn.data(), out.data(), nh, kvh, hd, t,
                       inv_hd, eps);
        });
        std::vector<U16> ref(total);
        // q and k: [t, heads, hd] normed per head, transposed to [heads, t, hd], rotated.
        auto qk = [&](const std::vector<U16>& src, U32 heads, const std::vector<float>& w, size_t at) {
            for (U32 hh = 0; hh < heads; hh++)
                for (U32 r = 0; r < t; r++) {
                    auto y = rms_row(src.data() + ((size_t)r * heads + hh) * hd, hd, w.data(), eps);
                    rope_row(y.data(), cs.data() + (size_t)r * hd / 2, sn.data() + (size_t)r * hd / 2, hd,
                             ref.data() + at + ((size_t)hh * t + r) * hd);
                }
        };
        qk(q, nh, qw, 0);
        qk(k, kvh, kw, (size_t)nh * t * hd);
        for (U32 hh = 0; hh < kvh; hh++)
            for (U32 r = 0; r < t; r++)
                for (U32 i = 0; i < hd; i++)
                    ref[(size_t)(nh + kvh) * t * hd + ((size_t)hh * t + r) * hd + i] = v[((size_t)r * kvh + hh) * hd + i];
        emit(out.data(), ref.data(), total * 2, count16(out));
    } else if (tag == 'S') {
        const U32 rows = rd1<U32>(), n = rd1<U32>();
        const float mul = rd1<float>();
        auto s = rd<U16>((size_t)rows * n);
        std::vector<U16> out((size_t)rows * n, POISON16);
        hostgrid::launch_seq(rows, 32, [&] { dk::dr_softmax(s.data(), out.data(), n, mul); });
        std::vector<U16> ref((size_t)rows * n);
        const U16 mb = tb(mul), zero = tb(0.0f);
        for (U32 r = 0; r < rows; r++) {
            std::vector<float> x(n);
            // the bf16 affine (x * mul, then + 0, two bf16 operations), then to_dtype(F32)
            for (U32 i = 0; i < n; i++) x[i] = tf(badd(bmul(s[(size_t)r * n + i], mb), zero));
            // candle's softmax: one warp, lanes strided, butterflies
            float mx[32], tmp[32];
            for (int l = 0; l < 32; l++) {
                mx[l] = -INFINITY;
                for (U32 c = l; c < n; c += 32) mx[l] = std::fmax(mx[l], x[c]);
            }
            for (int m = 16; m > 0; m >>= 1) {
                float nx[32];
                for (int l = 0; l < 32; l++) nx[l] = std::fmax(mx[l], mx[l ^ m]);
                std::memcpy(mx, nx, sizeof mx);
            }
            for (int l = 0; l < 32; l++) {
                tmp[l] = 0.0f;
                for (U32 c = l; c < n; c += 32) tmp[l] += std::exp(x[c] - mx[l]);
            }
            for (int m = 16; m > 0; m >>= 1) {
                float nt[32];
                for (int l = 0; l < 32; l++) nt[l] = tmp[l] + tmp[l ^ m];
                std::memcpy(tmp, nt, sizeof tmp);
            }
            for (int l = 0; l < 32; l++) {
                const float inv = (float)(1.0 / (double)tmp[l]);
                for (U32 c = l; c < n; c += 32) ref[(size_t)r * n + c] = tb(std::exp(x[c] - mx[l]) * inv);
            }
        }
        emit(out.data(), ref.data(), out.size() * 2, count16(out));
    } else if (tag == 'I') {
        const U32 r = rd1<U32>(), hh = rd1<U32>(), vocab = rd1<U32>(), prev = rd1<U32>();
        auto st = rd<U16>(r), w1 = rd<U16>((size_t)vocab * r), row = rd<U16>(hh), fr = rd<U16>(hh);
        const size_t n = 2 * (size_t)r + 2 * (size_t)hh;
        std::vector<U16> out(n, POISON16);
        hostgrid::launch_seq((unsigned)((n + 255) / 256), 256,
                             [&] { dk::dr_rnn_in(st.data(), w1.data(), row.data(), fr.data(), out.data(), r, hh, prev); });
        std::vector<U16> ref;
        ref.insert(ref.end(), st.begin(), st.end());
        ref.insert(ref.end(), w1.begin() + (size_t)prev * r, w1.begin() + (size_t)(prev + 1) * r);
        ref.insert(ref.end(), row.begin(), row.end());
        ref.insert(ref.end(), fr.begin(), fr.end());
        emit(out.data(), ref.data(), n * 2, count16(out));
    } else if (tag == 'B') {
        const U32 n = rd1<U32>();
        auto p = rd<U16>(n), b = rd<U16>(n);
        std::vector<U16> out(n, POISON16), ref(n);
        hostgrid::launch_seq((n + 255) / 256, 256, [&] { dk::dr_bias(p.data(), b.data(), out.data(), n); });
        for (U32 i = 0; i < n; i++) ref[i] = badd(p[i], b[i]);
        emit(out.data(), ref.data(), (size_t)n * 2, count16(out));
    } else if (tag == 'G') {
        const U32 r = rd1<U32>();
        auto pb = rd<U16>((size_t)3 * r), g = rd<U16>(r), st = rd<U16>(r);
        std::vector<U16> out((size_t)2 * r, POISON16), ref((size_t)2 * r);
        hostgrid::launch_seq((r + 255) / 256, 256, [&] { dk::dr_gate(pb.data(), g.data(), st.data(), out.data(), r); });
        const U16 m1 = tb(-1.0f), one = tb(1.0f);
        for (U32 i = 0; i < r; i++) {
            const U16 cc = tb(std::tanh(tf(pb[r + i])));
            const U16 o = tb(std::tanh(tf(pb[2 * r + i])));
            const U16 omg = badd(bmul(g[i], m1), one);  // (1.0 - g): g.affine(-1, 1) in bf16
            ref[i] = badd(bmul(g[i], st[i]), bmul(omg, cc));
            ref[r + i] = o;
        }
        emit(out.data(), ref.data(), (size_t)2 * r * 2, count16(out));
    } else if (tag == 'O') {
        const U32 n = rd1<U32>();
        auto dl = rd<U16>(n), hob = rd<U16>(n), row = rd<U16>(n);
        auto out = poisoned32(n);
        std::vector<float> ref(n);
        hostgrid::launch_seq((n + 255) / 256, 256, [&] { dk::dr_out(dl.data(), hob.data(), row.data(), out.data(), n); });
        for (U32 i = 0; i < n; i++) ref[i] = tf(badd(row[i], badd(dl[i], hob[i])));
        emit(out.data(), ref.data(), (size_t)n * 4, count32(out));
    } else if (tag == 'P') {
        const U32 n = rd1<U32>(), npad = rd1<U32>();
        const float inv_cap = rd1<float>(), cap = rd1<float>();
        auto l = rd<float>(npad);
        auto out = poisoned32(2), scratch = poisoned32(n);
        hostgrid::launch_seq(1, 1024, [&] { dk::dr_pick(l.data(), scratch.data(), out.data(), n, inv_cap, cap); });
        // (logits / cap).tanh() * cap: affine(1/cap, 0), tanh, affine(cap, 0); then
        // max_keepdim, broadcast_sub, exp, sum_keepdim, argmax_keepdim.
        std::vector<float> c(n), e(n);
        for (U32 i = 0; i < n; i++) c[i] = std::tanh(l[i] * inv_cap + 0.0f) * cap + 0.0f;
        const float m = fast_max(c);
        for (U32 i = 0; i < n; i++) e[i] = std::exp(c[i] - m);
        std::vector<float> ref(2);
        ref[0] = (float)fast_argmax(c);
        ref[1] = fast_sum(e);
        emit(out.data(), ref.data(), ref.size() * 4, count32(out));
    } else {
        std::fprintf(stderr, "unknown command %c\n", tag);
        return 2;
    }
    return 0;
}
