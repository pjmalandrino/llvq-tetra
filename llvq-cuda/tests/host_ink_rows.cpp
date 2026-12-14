// Drives the several-row step of the Inkling decode (stage fT of the draft
// route on CUDA) against T successive one-row steps of the served kernels, on
// the CPU through host_grid.h, on the same inputs, and writes both outputs.
// `tests/ink_rows_matches_served.rs` compares them byte for byte.
//
// The served side runs the served files as they are, one row after the
// other, each convolution ring advancing one row a launch, each key and value
// appended before the next row's scores. The rows side runs the rows
// launches once for T rows, on the rewritten copies of the served files the
// test generates beside this file (`gen_*.cu`, `llvq_cuda::bodies`) and the
// `*_rows.cu` files, then the commits of the first n rows. Built with
// -ffp-contract=off: it proves the order of the operations and the indexing,
// not what NVRTC contracts (the card gate compares the logits).
//
// stdin : u32 rows[4096], u8 pref[128], u16 br[1024], u8 suf[128], f32 invnorm[32]
//         then one command (u32 tag, then its arguments); `K` (the commit of a
//         pass in one launch, `ink_commit.cu`) compares ring copies, not rows.
// stdout: u64 count of the rows output's words still holding the poison,
//         u64 bytes of the served output, the served output, the rows output.

#include "host_grid.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

#define TILE_BLOCKS 64u
#define TETRA48_ROWS 4u
#define TETRA48_TILE 32u

// ---- the experts: `extern __shared__` arrays are globals -------------------
#include "../kernels/llvq_slot.cuh"
#include "../kernels/matvec.cu"
#include "../kernels/llvq_rot.cuh"
#include "../kernels/rotate.cu"
#include "../kernels/llvq_f1rank.cuh"
#include "../kernels/llvq_f1rank_v3.cuh"
#include "../kernels/llvq_tetra48.cuh"
#include "../../llvq-llm/kernels/tv_tetra48_h.cu"
#include "../../llvq-llm/kernels/moe_tetra.cu"
#include "../../llvq-llm/kernels/emb_q4.cu"
#include "../../llvq-llm/kernels/ink_head.cu"
namespace rm {
#include "gen_moe_tetra.cu"
#include "../../llvq-llm/kernels/moe_rows_step.cu"
#include "../../llvq-llm/kernels/moe_lead.cu"
float xs[32768];
float s[32768];
}  // namespace rm
float xs[32768];
float s[32768];

// ---- attention, scores and glue: static `__shared__` arrays, one CTA at a time
#undef __shared__
#define __shared__ static
#define MV_TG 256u
#define FIN_TG 128u
namespace ia {
#include "../../llvq-llm/kernels/ink_attn.cu"
#include "../../llvq-llm/kernels/ink_attn_rows.cu"
}  // namespace ia
// The attention rows' bound: 8 in the served text, 16 in the 16-row text (`llvq-llm/src/inkling/rows16.rs`), whose
// finish takes sixteen log scales.
#if ROWS_MAX == 16u
#define HOST_ROWS 16u
#else
#define HOST_ROWS 8u
#endif
#undef NSG
#undef MAX_HD
#undef MAX_DREL
#undef ROWS_MAX

#define ATTN_TG 128u
namespace sc {
#include "../../llvq-llm/kernels/ink_scores.cu"
}  // namespace sc
namespace sr {
#include "gen_ink_scores.cu"
#include "../../llvq-llm/kernels/ink_scores_rows.cu"
}  // namespace sr
#undef NSG
#undef MAX_HD
#undef COLS

#define GLUE_TG 256u
namespace gl {
#include "../../llvq-llm/kernels/ink_glue.cu"
}  // namespace gl
namespace gr {
#include "gen_ink_glue.cu"
#include "../../llvq-llm/kernels/ink_glue_rows.cu"
}  // namespace gr
#undef __shared__
#define __shared__

// ---- the commit of a pass in one launch (lead C, 2026-12-13) ----------------
namespace cm {
#include "../../llvq-llm/kernels/ink_commit.cu"
}  // namespace cm

// ---- I/O --------------------------------------------------------------------
template <typename T>
static std::vector<T> rd(size_t n) {
    std::vector<T> v(n);
    if (n && std::fread(v.data(), sizeof(T), n, stdin) != n) {
        std::fprintf(stderr, "host_ink_rows: truncated input\n");
        std::exit(2);
    }
    return v;
}
template <typename T>
static T rd1() {
    return rd<T>(1)[0];
}

struct Out {
    std::vector<unsigned char> served, rows;
    uint64_t unwritten = 0;
    template <typename T>
    void s(const std::vector<T>& v) {
        const unsigned char* p = reinterpret_cast<const unsigned char*>(v.data());
        served.insert(served.end(), p, p + v.size() * sizeof(T));
    }
    template <typename T>
    void r(const std::vector<T>& v) {
        const unsigned char* p = reinterpret_cast<const unsigned char*>(v.data());
        rows.insert(rows.end(), p, p + v.size() * sizeof(T));
    }
    void ro(const std::vector<float>& v) {
        for (float x : v) unwritten += __float_as_uint(x) == 0xffffffffu;
        r(v);
    }
    void ro(const std::vector<u32>& v) {
        for (u32 x : v) unwritten += x == 0xffffffffu;
        r(v);
    }
    void emit() {
        uint64_t n = served.size();
        std::fwrite(&unwritten, 8, 1, stdout);
        std::fwrite(&n, 8, 1, stdout);
        std::fwrite(served.data(), 1, served.size(), stdout);
        std::fwrite(rows.data(), 1, rows.size(), stdout);
    }
};

static std::vector<float> poison_f(size_t n) { return std::vector<float>(n, __uint_as_float(0xffffffffu)); }

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {}
    uint64_t next() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return s * 0x2545F4914F6CDD1Dull;
    }
    unsigned short h16(unsigned lo, unsigned hi) {
        uint64_t r = next();
        unsigned e = lo + (unsigned)((r >> 20) % (hi - lo + 1));
        return (unsigned short)(((r >> 40) & 1u) << 15 | e << 10 | (r & 0x3ffu));
    }
    float f32(unsigned lo, unsigned hi, bool sign) {
        uint64_t r = next();
        unsigned e = lo + (unsigned)((r >> 32) % (hi - lo + 1));
        unsigned b = (sign ? (unsigned)((r >> 60) & 1u) << 31 : 0u) | e << 23 | (unsigned)(r & 0x7fffffu);
        return __uint_as_float(b);
    }
    std::vector<float> vec(size_t n, unsigned lo, unsigned hi, bool sign) {
        std::vector<float> v(n);
        for (auto& x : v) x = f32(lo, hi, sign);
        return v;
    }
    unsigned short bf(unsigned lo, unsigned hi) {
        uint64_t r = next();
        unsigned e = lo + (unsigned)((r >> 20) % (hi - lo + 1));
        return (unsigned short)(((r >> 40) & 1u) << 15 | e << 7 | (r & 0x7fu));
    }
};

static const float EPS = 1e-5f;
static const float BAR_EPS = 1e-6f;

// A ring [k1, c] in logical order from physical row `pos`.
static std::vector<float> logical(const std::vector<float>& ring, u32 k1, u32 c, u32 pos) {
    std::vector<float> v((size_t)k1 * c);
    for (u32 j = 0; j < k1; ++j)
        for (u32 ch = 0; ch < c; ++ch) v[(size_t)j * c + ch] = ring[(size_t)((pos + j) % k1) * c + ch];
    return v;
}

// ---- 'P': the messages, the attention inputs and their gates ----------------
// h, n_states, nq (0, 1 or 3), has_msg (0 or 2), n_pstates, rank, T, seed.
// Served, row after row: glue_msg, glue_pre and, with messages, the three
// gate launches on the query, key and value rows. Rows: the rows forms.
static void cmd_pre(Out& o) {
    const u32 h = rd1<u32>(), n_states = rd1<u32>(), nq = rd1<u32>(), has_msg = rd1<u32>(), n_pstates = rd1<u32>();
    const u32 rank = rd1<u32>(), T = rd1<u32>();
    const uint64_t seed = rd1<uint64_t>();
    Rng r(seed);
    const u32 nm = 4, per = 16;
    const u32 nout = (nq == 3 || has_msg) ? 3 : 1;
    const u32 n_norms = nq == 3 ? 3 : 1;
    auto hin = r.vec((size_t)T * h, 122, 128, true);
    std::vector<std::vector<float>> st(6), pst(6);
    for (u32 i = 0; i < 6; ++i) st[i] = r.vec((size_t)T * h, 120, 129, true);
    for (u32 i = 0; i < 6; ++i) pst[i] = r.vec((size_t)T * h, 120, 129, true);
    auto queries = r.vec((size_t)(nq ? nq : 1) * h, 118, 126, true);
    auto partial = r.vec((size_t)T * h, 122, 128, true);
    auto mq = r.vec((size_t)nm * h, 118, 126, true);
    auto norm = r.vec(3 * (size_t)h, 125, 127, false);
    std::vector<std::vector<float>> down(3), forget(3), gain(3);
    for (u32 j = 0; j < 3; ++j) {
        down[j] = r.vec((size_t)rank * 2 * h, 116, 122, true);
        forget[j] = r.vec((size_t)h * rank, 116, 123, true);
        gain[j] = r.vec((size_t)h * rank, 116, 123, true);
    }
    const float inv_h = (float)(1.0 / h), bar_scale = (float)std::pow((double)h, -0.5);
    const u32 out_stride = has_msg ? nout * h + 2 * nout : nout * h;
    // served
    std::vector<float> s_msg, s_pre, s_x;
    for (u32 t = 0; t < T; ++t) {
        auto row = [&](std::vector<float>& v) { return v.data() + (size_t)t * h; };
        auto msg = poison_f((size_t)nm * h);
        hostgrid::launch_seq(nm, GLUE_TG, [&] {
            gl::glue_msg(row(partial), row(pst[0]), row(pst[1]), row(pst[2]), row(pst[3]), row(pst[4]), row(pst[5]),
                         mq.data(), msg.data(), h, n_pstates, nm, 0u, 0u, 0u, 0.0f, BAR_EPS, inv_h, bar_scale);
        });
        s_msg.insert(s_msg.end(), msg.begin(), msg.end());
        const float* m0 = msg.data();
        auto pre = poison_f(out_stride);
        hostgrid::launch_seq(nout, GLUE_TG, [&] {
            gl::glue_pre(row(hin), row(st[0]), row(st[1]), row(st[2]), row(st[3]), row(st[4]), row(st[5]),
                         queries.data(), norm.data(), norm.data() + h, norm.data() + 2 * h, m0, m0 + h, m0 + 2 * h,
                         down[0].data(), forget[0].data(), gain[0].data(), down[1].data(), forget[1].data(),
                         gain[1].data(), down[2].data(), forget[2].data(), gain[2].data(), pre.data(), h, n_states, nq,
                         has_msg, n_norms, rank, EPS, BAR_EPS, inv_h, bar_scale);
        });
        s_pre.insert(s_pre.end(), pre.begin(), pre.end());
        if (has_msg) {
            auto g = poison_f((size_t)nout * rank);
            hostgrid::launch_seq(nout * rank, 32, [&] {
                gl::glue_gate_down(pre.data(), m0, m0 + h, m0 + 2 * h, down[0].data(), down[1].data(),
                                   down[2].data(), g.data(), h, rank, nout, n_norms, EPS, inv_h, per);
            });
            const u32 groups = (h + per - 1) / per;
            auto x = poison_f((size_t)nout * h);
            hostgrid::launch_seq(nout * groups, 32, [&] {
                gl::glue_gate_apply(pre.data(), g.data(), m0, m0 + h, m0 + 2 * h, forget[0].data(), forget[1].data(),
                                    forget[2].data(), gain[0].data(), gain[1].data(), gain[2].data(), x.data(), h,
                                    rank, nout, n_norms, EPS, inv_h, per);
            });
            auto y = poison_f((size_t)nout * h);
            hostgrid::launch_seq(nout, GLUE_TG, [&] {
                gl::glue_gate_norm(x.data(), norm.data(), norm.data() + h, norm.data() + 2 * h, y.data(), h, rank,
                                   nout, n_norms, EPS, inv_h, per);
            });
            s_x.insert(s_x.end(), y.begin(), y.end());
        }
    }
    o.s(s_msg);
    o.s(s_pre);
    o.s(s_x);
    // rows
    auto msg = poison_f((size_t)T * nm * h);
    hostgrid::launch_seq(nm * T, GLUE_TG, [&] {
        gr::glue_msg_rows(partial.data(), pst[0].data(), pst[1].data(), pst[2].data(), pst[3].data(), pst[4].data(),
                          pst[5].data(), mq.data(), msg.data(), h, n_pstates, nm, 0u, 0u, 0u, 0.0f, BAR_EPS, inv_h,
                          bar_scale);
    });
    o.ro(msg);
    const float* m0 = msg.data();
    auto pre = poison_f((size_t)T * out_stride);
    hostgrid::launch_seq(nout * T, GLUE_TG, [&] {
        gr::glue_pre_rows(hin.data(), st[0].data(), st[1].data(), st[2].data(), st[3].data(), st[4].data(),
                          st[5].data(), queries.data(), norm.data(), norm.data() + h, norm.data() + 2 * h, m0, m0 + h,
                          m0 + 2 * h, down[0].data(), forget[0].data(), gain[0].data(), down[1].data(),
                          forget[1].data(), gain[1].data(), down[2].data(), forget[2].data(), gain[2].data(),
                          pre.data(), h, n_states, nq, has_msg, n_norms, rank, EPS, BAR_EPS, inv_h, bar_scale, nout,
                          nm * h, out_stride);
    });
    o.ro(pre);
    if (has_msg) {
        auto g = poison_f((size_t)T * nout * rank);
        hostgrid::launch_seq(nout * rank * T, 32, [&] {
            gr::glue_gate_down_rows(pre.data(), m0, m0 + h, m0 + 2 * h, down[0].data(), down[1].data(),
                                    down[2].data(), g.data(), h, rank, nout, n_norms, EPS, inv_h, per, out_stride,
                                    nm * h);
        });
        const u32 groups = (h + per - 1) / per;
        auto x = poison_f((size_t)T * nout * h);
        hostgrid::launch_seq(nout * groups * T, 32, [&] {
            gr::glue_gate_apply_rows(pre.data(), g.data(), m0, m0 + h, m0 + 2 * h, forget[0].data(),
                                     forget[1].data(), forget[2].data(), gain[0].data(), gain[1].data(),
                                     gain[2].data(), x.data(), h, rank, nout, n_norms, EPS, inv_h, per, out_stride,
                                     nm * h);
        });
        auto y = poison_f((size_t)T * nout * h);
        hostgrid::launch_seq(nout * T, GLUE_TG, [&] {
            gr::glue_gate_norm_rows(x.data(), norm.data(), norm.data() + h, norm.data() + 2 * h, y.data(), h, rank,
                                    nout, n_norms, EPS, inv_h, per);
        });
        o.ro(y);
    }
}

// ---- 'C': the post-attention half -------------------------------------------
// h, n_states, boundary, has_msg (0 or 2), rank, e, k_sel, k (taps), pos, T,
// n (rows committed), seed. Served, row after row: glue_post_attn (its ring
// advancing), with a message the MLP gate (n = 1), glue_router, glue_top8,
// glue_sel, then glue_post_mlp on a given MoE output (its ring advancing).
// Rows: the rows forms, then the two ring commits of the first n rows,
// compared with the served rings after n rows, both in logical order.
static void cmd_post(Out& o) {
    const u32 h = rd1<u32>(), n_states = rd1<u32>(), boundary = rd1<u32>(), has_msg = rd1<u32>(), rank = rd1<u32>();
    const u32 e = rd1<u32>(), ksel = rd1<u32>(), k = rd1<u32>(), pos = rd1<u32>(), T = rd1<u32>(), n = rd1<u32>();
    const uint64_t seed = rd1<uint64_t>();
    Rng r(seed);
    const u32 k1 = k - 1, per = 16, nm = 4;
    auto attn = r.vec((size_t)T * h, 120, 127, true);
    auto ring0 = r.vec((size_t)k1 * h, 120, 128, true);
    auto conv_w = r.vec((size_t)h * k, 120, 126, true);
    auto hin = r.vec((size_t)T * h, 122, 128, true);
    std::vector<std::vector<float>> st(6);
    for (u32 i = 0; i < 6; ++i) st[i] = r.vec((size_t)T * h, 120, 129, true);
    auto mlp_q = r.vec(h, 118, 126, true);
    auto msgs = r.vec((size_t)T * nm * h, 120, 128, true);
    auto down = r.vec((size_t)rank * 2 * h, 116, 122, true);
    auto forget = r.vec((size_t)h * rank, 116, 123, true);
    auto gain = r.vec((size_t)h * rank, 116, 123, true);
    auto norm = r.vec(h, 125, 127, false);
    auto router = r.vec((size_t)e * h, 115, 121, true);
    auto bias = r.vec(e, 118, 123, true);
    auto moe = r.vec((size_t)T * h, 120, 127, true);
    auto ring0m = r.vec((size_t)k1 * h, 120, 128, true);
    auto conv_wm = r.vec((size_t)h * k, 120, 126, true);
    const float inv_h = (float)(1.0 / h), bar_scale = (float)std::pow((double)h, -0.5);
    const float conv_scale = (float)(1.0 / std::sqrt((double)(k + 1)));
    const float scale = 2.5f;
    const u32 npost = 2 * h + (has_msg ? 2 : 0);
    const u32 ntop = e + 2 * ksel + 1;
    // served
    auto ring_s = ring0, ring_m = ring0m;
    std::vector<float> s_post, s_xn, s_scores, s_top, s_mlp, ring_s_n, ring_m_n;
    std::vector<u32> s_sel;
    for (u32 t = 0; t < T; ++t) {
        if (t == n) {
            ring_s_n = logical(ring_s, k1, h, (pos + t) % k1);
            ring_m_n = logical(ring_m, k1, h, (pos + t) % k1);
        }
        auto row = [&](std::vector<float>& v) { return v.data() + (size_t)t * h; };
        const float* m3 = msgs.data() + ((size_t)t * nm + 3) * h;
        auto post = poison_f(npost);
        hostgrid::launch_seq(1, GLUE_TG, [&] {
            gl::glue_post_attn(row(attn), ring_s.data(), conv_w.data(), row(hin), row(st[0]), row(st[1]), row(st[2]),
                               row(st[3]), row(st[4]), row(st[5]), mlp_q.data(), m3, down.data(), forget.data(),
                               gain.data(), norm.data(), router.data(), post.data(), h, n_states, boundary, has_msg,
                               rank, 0u, k, (pos + t) % k1, EPS, BAR_EPS, inv_h, bar_scale, conv_scale);
        });
        s_post.insert(s_post.end(), post.begin(), post.end());
        std::vector<float> xn(post.begin() + h, post.begin() + 2 * h);
        if (has_msg) {
            const float* xa = post.data() + h;
            auto g = poison_f(rank);
            hostgrid::launch_seq(rank, 32, [&] {
                gl::glue_gate_down(xa, m3, m3, m3, down.data(), down.data(), down.data(), g.data(), h, rank, 1u, 1u,
                                   EPS, inv_h, per);
            });
            auto x = poison_f(h);
            hostgrid::launch_seq((h + per - 1) / per, 32, [&] {
                gl::glue_gate_apply(xa, g.data(), m3, m3, m3, forget.data(), forget.data(), forget.data(),
                                    gain.data(), gain.data(), gain.data(), x.data(), h, rank, 1u, 1u, EPS, inv_h, per);
            });
            hostgrid::launch_seq(1, GLUE_TG, [&] {
                gl::glue_gate_norm(x.data(), norm.data(), norm.data(), norm.data(), xn.data(), h, rank, 1u, 1u, EPS,
                                   inv_h, per);
            });
        }
        s_xn.insert(s_xn.end(), xn.begin(), xn.end());
        auto scores = poison_f(e);
        hostgrid::launch_seq(e, 32, [&] { gl::glue_router(xn.data(), router.data(), scores.data(), h, e); });
        s_scores.insert(s_scores.end(), scores.begin(), scores.end());
        auto top = poison_f(ntop);
        hostgrid::launch_seq(1, GLUE_TG, [&] { gl::glue_top8(scores.data(), bias.data(), top.data(), e, ksel, scale); });
        s_top.insert(s_top.end(), top.begin(), top.end());
        std::vector<u32> sel(2 * ksel, 0xffffffffu);
        hostgrid::launch_seq(1, 256, [&] { gl::glue_sel(top.data(), sel.data(), e, ksel, 0.0f); });
        s_sel.insert(s_sel.end(), sel.begin(), sel.end());
        auto mo = poison_f(h);
        hostgrid::launch_seq((h + 255) / 256, 256, [&] {
            gl::glue_post_mlp(row(moe), ring_m.data(), conv_wm.data(), post.data(), mo.data(), h, k, (pos + t) % k1,
                              conv_scale);
        });
        s_mlp.insert(s_mlp.end(), mo.begin(), mo.end());
    }
    if (n == T) {
        ring_s_n = logical(ring_s, k1, h, (pos + T) % k1);
        ring_m_n = logical(ring_m, k1, h, (pos + T) % k1);
    }
    // the routing as the rows launches read it, from the served one
    std::vector<u32> s_flat(4 * (size_t)T * ksel);
    for (u32 t = 0; t < T; ++t)
        for (u32 j = 0; j < ksel; ++j) {
            const u32 i = t * ksel + j;
            s_flat[i] = s_sel[2 * ksel * t + j];
            s_flat[(size_t)T * ksel + i] = s_sel[2 * ksel * t + ksel + j];
            s_flat[2 * (size_t)T * ksel + 2 * ksel * t + j] = s_sel[2 * ksel * t + j];
            s_flat[2 * (size_t)T * ksel + 2 * ksel * t + ksel + j] = s_sel[2 * ksel * t + ksel + j];
        }
    o.s(s_post);
    o.s(s_xn);
    o.s(s_scores);
    o.s(s_top);
    o.s(s_flat);
    o.s(s_mlp);
    o.s(ring_s_n);
    o.s(ring_m_n);
    // rows
    const float* m3 = msgs.data() + 3 * (size_t)h;
    auto post = poison_f((size_t)T * npost);
    hostgrid::launch_seq(T, GLUE_TG, [&] {
        gr::glue_post_attn_rows(attn.data(), ring0.data(), conv_w.data(), hin.data(), st[0].data(), st[1].data(),
                                st[2].data(), st[3].data(), st[4].data(), st[5].data(), mlp_q.data(), m3, down.data(),
                                forget.data(), gain.data(), norm.data(), router.data(), post.data(), h, n_states,
                                boundary, has_msg, rank, 0u, k, pos, EPS, BAR_EPS, inv_h, bar_scale, conv_scale,
                                nm * h, npost);
    });
    o.ro(post);
    const float* xn = post.data() + h;
    u32 xn_stride = npost;
    std::vector<float> xg;
    if (has_msg) {
        auto g = poison_f((size_t)T * rank);
        hostgrid::launch_seq(rank * T, 32, [&] {
            gr::glue_gate_down_rows(post.data() + h, m3, m3, m3, down.data(), down.data(), down.data(), g.data(), h,
                                    rank, 1u, 1u, EPS, inv_h, per, npost, nm * h);
        });
        auto x = poison_f((size_t)T * h);
        hostgrid::launch_seq((h + per - 1) / per * T, 32, [&] {
            gr::glue_gate_apply_rows(post.data() + h, g.data(), m3, m3, m3, forget.data(), forget.data(),
                                     forget.data(), gain.data(), gain.data(), gain.data(), x.data(), h, rank, 1u, 1u,
                                     EPS, inv_h, per, npost, nm * h);
        });
        xg = poison_f((size_t)T * h);
        hostgrid::launch_seq(T, GLUE_TG, [&] {
            gr::glue_gate_norm_rows(x.data(), norm.data(), norm.data(), norm.data(), xg.data(), h, rank, 1u, 1u, EPS,
                                    inv_h, per);
        });
        xn = xg.data();
        xn_stride = h;
    }
    std::vector<float> r_xn((size_t)T * h);
    for (u32 t = 0; t < T; ++t)
        std::copy(xn + (size_t)t * xn_stride, xn + (size_t)t * xn_stride + h, r_xn.begin() + (size_t)t * h);
    o.ro(r_xn);
    auto scores = poison_f((size_t)T * e);
    hostgrid::launch_seq(e, 32, [&] { gr::glue_router_rows(xn, router.data(), scores.data(), h, e, T, xn_stride); });
    o.ro(scores);
    auto top = poison_f((size_t)T * ntop);
    hostgrid::launch_seq(T, GLUE_TG, [&] { gr::glue_top8_rows(scores.data(), bias.data(), top.data(), e, ksel, scale); });
    o.ro(top);
    std::vector<u32> sel(4 * (size_t)T * ksel, 0xffffffffu);
    hostgrid::launch_seq((T * ksel + 255) / 256, 256, [&] { gr::glue_sel_rows(top.data(), sel.data(), e, ksel, T); });
    o.ro(sel);
    auto mo = poison_f((size_t)T * h);
    hostgrid::launch_seq((T * h + 255) / 256, 256, [&] {
        gr::glue_post_mlp_rows(moe.data(), ring0m.data(), conv_wm.data(), post.data(), mo.data(), h, k, pos,
                               conv_scale, T, npost);
    });
    o.ro(mo);
    auto ra = ring0, rmm = ring0m;
    hostgrid::launch_seq((h + 255) / 256, 256, [&] { gr::glue_ring_commit(ra.data(), attn.data(), h, k, pos, n); });
    hostgrid::launch_seq((h + 255) / 256, 256, [&] { gr::glue_ring_commit(rmm.data(), moe.data(), h, k, pos, n); });
    o.ro(ra);
    o.ro(rmm);
    // the wide router: a warp a (row, expert) pair, the same scores
    auto scores_w = poison_f((size_t)T * e);
    hostgrid::launch_seq(e * T, 32, [&] { gr::glue_router_rows_w(xn, router.data(), scores_w.data(), h, e, T, xn_stride); });
    o.s(scores);
    o.ro(scores_w);
}

// ---- 'A': the attention -------------------------------------------------------
// h, nh, nkv, hd, dr, ext, taps, dyn, has_tau, nout (1 or 3), held (positions
// in the cache before the call), window (0: none), T, n, seed. Served, row
// after row: ad_products, ad_finish (its rings advancing), the key and value
// stored at the next position, attn_row over the cache, ad_out. Rows:
// ad_products_rows, ad_finish_rows, the T keys and values stored, attn_rows,
// ad_out_rows, then the two ring commits of the first n rows.
static void cmd_attn(Out& o) {
    const u32 h = rd1<u32>(), nh = rd1<u32>(), nkv = rd1<u32>(), hd = rd1<u32>(), dr = rd1<u32>(), ext = rd1<u32>();
    const u32 taps = rd1<u32>(), dyn = rd1<u32>(), has_tau = rd1<u32>(), nout = rd1<u32>(), held = rd1<u32>();
    const u32 window = rd1<u32>(), T = rd1<u32>(), n = rd1<u32>();
    const uint64_t seed = rd1<uint64_t>();
    Rng r(seed);
    const u32 C = nkv * hd, k1 = taps - 1, din = nh * hd;
    // launch-1 rows: q | rel | sinks | gate | k | k weights | v | v weights
    const u32 q_rows = nh * hd, off_r = q_rows, off_s = off_r + nh * dr, off_g = off_s + nh;
    const u32 off_k = off_g + nh * hd, off_pk = off_k + C, off_v = off_pk + (dyn ? nkv * taps : 0);
    const u32 off_pv = off_v + C, rows = off_pv + (dyn ? nkv * taps : 0);
    const u32 k_rows = off_v - off_k;
    const u32 so_rs = nh * hd, so_rp = so_rs + nh * dr, so_kc = so_rp + dr * ext, so_vc = so_kc + C * taps;
    const u32 nsmall = so_vc + C * taps;
    const u32 oo_k = nh * hd, oo_v = oo_k + C, oo_rel = oo_v + C, oo_s = oo_rel + nh * ext, oo_g = oo_s + nh;
    const u32 nfin = oo_g + nh * hd;
    auto x = r.vec((size_t)T * nout * h, 120, 128, true);
    std::vector<u32> w((size_t)rows * h / 2);
    for (auto& v : w) v = (u32)r.bf(118, 124) | (u32)r.bf(118, 124) << 16;
    std::vector<u32> wo((size_t)h * din / 2);
    for (auto& v : wo) v = (u32)r.bf(118, 124) | (u32)r.bf(118, 124) << 16;
    std::vector<unsigned short> small(nsmall);
    for (auto& v : small) v = r.bf(120, 127);
    auto rk0 = r.vec((size_t)k1 * C, 120, 128, true);
    auto rv0 = r.vec((size_t)k1 * C, 120, 128, true);
    const u32 cap = held + T + 3;
    auto kc0 = r.vec((size_t)C * cap, 120, 128, true);
    auto vc0 = r.vec((size_t)C * cap, 120, 128, true);
    std::vector<float> taus(HOST_ROWS);
    for (u32 t = 0; t < HOST_ROWS; ++t) taus[t] = r.f32(126, 127, false);
    const float conv_scale = (float)(1.0 / std::sqrt((double)((dyn ? 2 : 1) * taps + 1)));
    const float qk = 1.5f, rel = 2.5f, scale = (float)std::pow((double)hd, -0.5);
    const u32 xk = nout == 3 ? h : 0, xv = nout == 3 ? 2 * h : 0;
    // keys [nkv, hd, cap], values [nkv, cap, hd]
    const u32 ks_h = hd * cap, ks_p = 1, ks_d = cap, vs_h = cap * hd, vs_p = hd, vs_d = 1;
    auto vis = [&](u32 p, u32& lo, u32& nvis) {
        lo = (window != 0 && p + 1 > window) ? p + 1 - window : 0;
        nvis = p + 1 - lo;
    };
    // served
    auto rk = rk0, rv = rv0, kc = kc0, vc = vc0;
    std::vector<float> s_p, s_fin, s_a, s_out, rk_n, rv_n;
    for (u32 t = 0; t < T; ++t) {
        if (t == n) {
            rk_n = logical(rk, k1, C, (1 + t) % k1);
            rv_n = logical(rv, k1, C, (k1 - 1 + t) % k1);
        }
        const float* xt = x.data() + (size_t)t * nout * h;
        auto P = poison_f(rows);
        hostgrid::launch_seq((rows + 7) / 8, MV_TG, [&] {
            ia::ad_products(xt, xt + xk, xt + xv, w.data(), P.data(), h, rows, q_rows, k_rows);
        });
        s_p.insert(s_p.end(), P.begin(), P.end());
        auto fin = poison_f(nfin);
        hostgrid::launch_seq(nh + 2 * nkv, FIN_TG, [&] {
            ia::ad_finish(P.data(), small.data(), rk.data(), rv.data(), fin.data(), nh, nkv, hd, dr, ext, taps, dyn,
                          has_tau, (1 + t) % k1, (k1 - 1 + t) % k1, off_r, off_s, off_g, off_k, off_pk, off_v, off_pv,
                          so_rs, so_rp, so_kc, so_vc, oo_k, oo_v, oo_rel, oo_s, oo_g, qk, rel, 1e-6f, EPS,
                          (float)(1.0 / hd), taus[t], conv_scale);
        });
        s_fin.insert(s_fin.end(), fin.begin(), fin.end());
        const u32 at = held + t;
        for (u32 hh = 0; hh < nkv; ++hh)
            for (u32 c = 0; c < hd; ++c) {
                kc[(size_t)(hh * hd + c) * cap + at] = fin[oo_k + hh * hd + c];
                vc[((size_t)hh * cap + at) * hd + c] = fin[oo_v + hh * hd + c];
            }
        u32 lo, nvis;
        vis(at, lo, nvis);
        auto a = poison_f((size_t)nh * hd + (size_t)nh * nvis);
        hostgrid::launch_seq(nh, ATTN_TG, [&] {
            sc::attn_row(fin.data(), fin.data() + oo_rel, fin.data() + oo_s, kc.data(), vc.data(), a.data(), nh, nkv,
                         hd, ext, at, lo, nvis, ks_h, ks_p, ks_d, vs_h, vs_p, vs_d, scale);
        });
        s_a.insert(s_a.end(), a.begin(), a.begin() + (size_t)nh * hd);
        auto y = poison_f(h);
        hostgrid::launch_seq((h + 7) / 8, MV_TG, [&] { ia::ad_out(a.data(), fin.data() + oo_g, wo.data(), y.data(), din, h); });
        s_out.insert(s_out.end(), y.begin(), y.end());
    }
    if (n == T) {
        rk_n = logical(rk, k1, C, (1 + T) % k1);
        rv_n = logical(rv, k1, C, (k1 - 1 + T) % k1);
    }
    o.s(s_p);
    o.s(s_fin);
    o.s(kc);
    o.s(vc);
    o.s(s_a);
    o.s(s_out);
    o.s(rk_n);
    o.s(rv_n);
    // rows
    auto P = poison_f((size_t)T * rows);
    hostgrid::launch_seq((rows + 7) / 8, MV_TG, [&] {
        ia::ad_products_rows(x.data(), w.data(), P.data(), h, rows, q_rows, k_rows, T, nout * h, xk, xv);
    });
    o.ro(P);
    auto fin = poison_f((size_t)T * nfin);
    hostgrid::launch_seq((nh + 2 * nkv) * T, FIN_TG, [&] {
        ia::ad_finish_rows(P.data(), small.data(), rk0.data(), rv0.data(), fin.data(), nh, nkv, hd, dr, ext, taps, dyn,
                           has_tau, 1 % k1, (k1 - 1) % k1, off_r, off_s, off_g, off_k, off_pk, off_v, off_pv, so_rs,
                           so_rp, so_kc, so_vc, oo_k, oo_v, oo_rel, oo_s, oo_g, qk, rel, 1e-6f, EPS,
                           (float)(1.0 / hd), conv_scale, rows, nfin, taus[0], taus[1], taus[2], taus[3], taus[4],
                           taus[5], taus[6], taus[7]
#if HOST_ROWS == 16u
                           , taus[8], taus[9], taus[10], taus[11], taus[12], taus[13], taus[14], taus[15]
#endif
                           );
    });
    o.ro(fin);
    auto kc2 = kc0, vc2 = vc0;
    for (u32 t = 0; t < T; ++t)
        for (u32 hh = 0; hh < nkv; ++hh)
            for (u32 c = 0; c < hd; ++c) {
                kc2[(size_t)(hh * hd + c) * cap + held + t] = fin[(size_t)t * nfin + oo_k + hh * hd + c];
                vc2[((size_t)hh * cap + held + t) * hd + c] = fin[(size_t)t * nfin + oo_v + hh * hd + c];
            }
    o.r(kc2);
    o.r(vc2);
    u32 lo, nvis_max;
    vis(held + T - 1, lo, nvis_max);
    const u32 a_stride = nh * hd + nh * nvis_max;
    auto a = poison_f((size_t)T * a_stride);
    hostgrid::launch_seq(nh * T, ATTN_TG, [&] {
        sr::attn_rows(fin.data(), fin.data() + oo_rel, fin.data() + oo_s, kc2.data(), vc2.data(), a.data(), nh, nkv,
                      hd, ext, held, window, ks_h, ks_p, ks_d, vs_h, vs_p, vs_d, scale, nfin, nfin, nfin, a_stride);
    });
    std::vector<float> r_a;
    for (u32 t = 0; t < T; ++t)
        r_a.insert(r_a.end(), a.begin() + (size_t)t * a_stride, a.begin() + (size_t)t * a_stride + (size_t)nh * hd);
    o.ro(r_a);
    auto y = poison_f((size_t)T * h);
    hostgrid::launch_seq((h + 7) / 8, MV_TG, [&] {
        ia::ad_out_rows(a.data(), fin.data() + oo_g, wo.data(), y.data(), din, h, T, a_stride, nfin);
    });
    o.ro(y);
    auto rk2 = rk0, rv2 = rv0;
    hostgrid::launch_seq((C + 255) / 256, 256, [&] { ia::ad_kv_commit(rk2.data(), P.data(), C, taps, 1 % k1, n, rows, off_k); });
    hostgrid::launch_seq((C + 255) / 256, 256, [&] { ia::ad_kv_commit(rv2.data(), P.data(), C, taps, (k1 - 1) % k1, n, rows, off_v); });
    o.ro(rk2);
    o.ro(rv2);
    // the wide forms: each row's activation packed (the gate product formed by
    // the pack), then the products and the output projection on 16-byte loads
    auto xw = poison_f((size_t)T * nout * h);
    hostgrid::launch_seq((T * nout * h + 255) / 256, 256, [&] {
        ia::ad_pack_rows(x.data(), x.data(), xw.data(), nout * h, T, nout * h, 0u, 0u);
    });
    auto Pw = poison_f((size_t)T * rows);
    hostgrid::launch_seq((rows + 7) / 8, MV_TG, [&] {
        ia::ad_products_rows_w(xw.data(), w.data(), Pw.data(), h, rows, q_rows, k_rows, T, nout * h, xk, xv);
    });
    o.s(s_p);
    o.ro(Pw);
    auto xg = poison_f((size_t)T * din);
    hostgrid::launch_seq((T * din + 255) / 256, 256, [&] {
        ia::ad_pack_rows(a.data(), fin.data() + oo_g, xg.data(), din, T, a_stride, nfin, 1u);
    });
    auto yw = poison_f((size_t)T * h);
    hostgrid::launch_seq((h + 7) / 8, MV_TG, [&] { ia::ad_out_rows_w(xg.data(), wo.data(), yw.data(), din, h, T); });
    o.s(s_out);
    o.ro(yw);
}

// ---- 'H': the int4 g64 head of an f32 model -----------------------------------
// d, vocab, T, seed. Served: tv_emb_q4_xf once a row. Rows: tv_emb_q4_xf_rows
// once for the T rows.
static void cmd_head(Out& o) {
    const u32 d = rd1<u32>(), vocab = rd1<u32>(), T = rd1<u32>();
    const uint64_t seed = rd1<uint64_t>();
    Rng r(seed);
    const u32 gpr = d / 64;
    std::vector<u32> wq((size_t)vocab * d / 8);
    for (auto& v : wq) v = (u32)r.next();
    std::vector<unsigned short> sc((size_t)vocab * gpr), bi((size_t)vocab * gpr);
    for (auto& v : sc) v = r.h16(9, 13);
    for (auto& v : bi) v = r.h16(9, 13);
    auto x = r.vec((size_t)T * d, 120, 128, true);
    auto ys = poison_f((size_t)T * vocab);
    for (u32 t = 0; t < T; ++t) {
        hostgrid::launch_seq(vocab / 8, 256, [&] {
            tv_emb_q4_xf(wq.data(), sc.data(), bi.data(), x.data(), ys.data(), d, gpr, t * d, t * vocab);
        });
    }
    o.s(ys);
    auto yr = poison_f((size_t)T * vocab);
    hostgrid::launch_seq(vocab / 8, 256, [&] {
        tv_emb_q4_xf_rows(wq.data(), sc.data(), bi.data(), x.data(), yr.data(), d, gpr, 0u, 0u, T, vocab);
    });
    o.ro(yr);
}

// ---- 'M': the routed experts ---------------------------------------------------
static std::vector<u32> g_rows;
static std::vector<unsigned char> g_pref, g_suf;
static std::vector<unsigned short> g_br;
static std::vector<float> g_inv;
static F1rTables tables() { return F1rTables{g_rows.data(), g_pref.data(), g_br.data(), g_suf.data()}; }

struct TMat {
    u32 d_out, nblocks, tail_w, stride;
    std::vector<u32> words;
    std::vector<float> rscale, gscale;
    std::vector<unsigned short> tail;
};
static TMat tmat(u32 d_out, u32 d_in, uint64_t seed) {
    Rng r(seed);
    TMat m;
    m.d_out = d_out;
    m.nblocks = d_in / 24;
    m.tail_w = d_in % 24;
    m.stride = (6 * m.nblocks + 7) / 8 * 2;
    m.words.resize((size_t)d_out * m.stride);
    for (auto& w : m.words) w = (u32)r.next();
    m.rscale.resize(d_out);
    for (auto& v : m.rscale) v = r.f32(119, 123, false);
    m.gscale = {r.f32(126, 126, false), r.f32(127, 127, false)};
    m.tail.resize((size_t)d_out * m.tail_w);
    for (auto& v : m.tail) v = r.h16(7, 12);
    return m;
}

struct RotIn {
    u32 n, m, k, threads;
    float inv;
    std::vector<u32> signs;
    std::vector<float> small;
};
static RotIn rd_rot() {
    RotIn t;
    t.n = rd1<u32>();
    t.m = rd1<u32>();
    t.k = rd1<u32>();
    t.inv = rd1<float>();
    t.threads = rd1<u32>();
    t.signs = rd<u32>((t.n + 31) / 32);
    t.small = rd<float>(LLVQ_ROT_KMAX * LLVQ_ROT_KMAX);
    return t;
}

// Rotations for hidden and inter, then hidden, inter, nexp, k (experts a
// row), T, seed. Each row routes k distinct experts, ascending; rows may share
// experts. Served, row after row: the cast is the input, moe_rot,
// moe_tetra_gu, moe_act, moe_rot (down), moe_tetra_down. Rows: moe_rot_rows,
// the served moe_tetra_gu, moe_act and moe_rot on the T * k slots, then
// moe_tetra_down_rows.
static void cmd_moe(Out& o) {
    const RotIn ri = rd_rot(), rdn = rd_rot();
    const u32 hidden = rd1<u32>(), inter = rd1<u32>(), nexp = rd1<u32>(), k = rd1<u32>(), T = rd1<u32>();
    const uint64_t seed = rd1<uint64_t>();
    if (ri.n != hidden || rdn.n != inter) {
        std::fprintf(stderr, "host_ink_rows: rotations of %u and %u for %u and %u\n", ri.n, rdn.n, hidden, inter);
        std::exit(2);
    }
    std::vector<TMat> mats;
    for (u32 e = 0; e < nexp; ++e) {
        mats.push_back(tmat(inter, hidden, seed * 1000 + 3 * e));
        mats.push_back(tmat(inter, hidden, seed * 1000 + 3 * e + 1));
        mats.push_back(tmat(hidden, inter, seed * 1000 + 3 * e + 2));
    }
    std::vector<MoePtr> ptr;
    for (u32 e = 0; e < nexp; ++e) {
        MoePtr p;
        for (u32 m = 0; m < 3; ++m) {
            const TMat& t = mats[3 * e + m];
            p.words[m] = t.words.data();
            p.rscale[m] = t.rscale.data();
            p.gscale[m] = t.gscale.data();
            p.tail[m] = t.tail.data();
        }
        p.sign_in = ri.signs.data();
        p.small_in = ri.small.data();
        p.sign_down = rdn.signs.data();
        p.small_down = rdn.small.data();
        ptr.push_back(p);
    }
    const rm::MoePtr* rptr = reinterpret_cast<const rm::MoePtr*>(ptr.data());
    Rng r(seed ^ 0xabc);
    // each row's routing: k distinct ids ascending, then the weights' bits
    std::vector<std::vector<u32>> sel(T);
    for (u32 t = 0; t < T; ++t) {
        std::vector<u32> ids(nexp);
        std::iota(ids.begin(), ids.end(), 0u);
        for (size_t i = nexp; i > 1; --i) std::swap(ids[i - 1], ids[r.next() % i]);
        ids.resize(k);
        std::sort(ids.begin(), ids.end());
        sel[t] = ids;
        for (u32 i = 0; i < k; ++i) sel[t].push_back(__float_as_uint(r.f32(122, 125, false)));
    }
    std::vector<u32> flat(2 * (size_t)T * k), tok;
    for (u32 t = 0; t < T; ++t) {
        for (u32 j = 0; j < k; ++j) {
            flat[t * k + j] = sel[t][j];
            flat[(size_t)T * k + t * k + j] = sel[t][k + j];
        }
        tok.insert(tok.end(), sel[t].begin(), sel[t].end());
    }
    std::vector<unsigned short> xh((size_t)T * hidden);
    for (auto& v : xh) v = f2h(r.f32(118, 129, true));
    const F1rTables tb = tables();
    const u32 rpb = 256 / 32;
    const TMat& m0 = mats[0];
    const TMat& m2 = mats[2];
    const float cap_g = 10.0f, cap_u = 30.0f, inv_g = (float)(1.0 / 10.0), inv_u = (float)(1.0 / 30.0);
    // served
    std::vector<float> s_xr, s_gu, s_ar, s_y;
    std::vector<unsigned short> s_act;
    for (u32 t = 0; t < T; ++t) {
        auto xr = poison_f((size_t)k * hidden);
        hostgrid::launch_seq(k, ri.threads, [&] {
            moe_rot(xh.data(), ptr.data(), sel[t].data(), xr.data(), hidden, ri.m, ri.k, ri.inv, t * hidden, 0u, 0u);
        });
        s_xr.insert(s_xr.end(), xr.begin(), xr.end());
        auto gu = poison_f(2 * (size_t)k * inter);
        hostgrid::launch_seq(2 * k * inter / rpb, 256, [&] {
            moe_tetra_gu(ptr.data(), sel[t].data(), m0.stride, tb.rows, tb.prefixes, tb.branches, tb.suffixes,
                         g_inv.data(), xr.data(), gu.data(), m0.nblocks, m0.tail_w, inter, k);
        });
        // [2, k, inter] of a row: gate rows then up rows; the flat call's are [2, T*k, inter]
        s_gu.insert(s_gu.end(), gu.begin(), gu.end());
        std::vector<unsigned short> act((size_t)k * inter, 0xffffu);
        const u32 na = k * inter;
        hostgrid::launch_seq((na + 255) / 256, 256, [&] { moe_act(gu.data(), act.data(), na, inv_g, cap_g, inv_u, cap_u); });
        s_act.insert(s_act.end(), act.begin(), act.end());
        auto ar = poison_f((size_t)k * inter);
        hostgrid::launch_seq(k, rdn.threads, [&] {
            moe_rot(act.data(), ptr.data(), sel[t].data(), ar.data(), inter, rdn.m, rdn.k, rdn.inv, 0u, inter, 1u);
        });
        s_ar.insert(s_ar.end(), ar.begin(), ar.end());
        auto y = poison_f(hidden);
        hostgrid::launch_seq(hidden / rpb, 256, [&] {
            moe_tetra_down(ptr.data(), sel[t].data(), m2.stride, tb.rows, tb.prefixes, tb.branches, tb.suffixes,
                           g_inv.data(), ar.data(), y.data(), m2.nblocks, m2.tail_w, k);
        });
        s_y.insert(s_y.end(), y.begin(), y.end());
    }
    // the flat gate/up output in the served rows' order
    std::vector<float> s_gu_flat(2 * (size_t)T * k * inter);
    for (u32 t = 0; t < T; ++t)
        for (u32 mat = 0; mat < 2; ++mat)
            std::copy(s_gu.begin() + ((size_t)t * 2 + mat) * k * inter, s_gu.begin() + ((size_t)t * 2 + mat + 1) * k * inter,
                      s_gu_flat.begin() + ((size_t)mat * T + t) * k * inter);
    o.s(s_xr);
    o.s(s_gu_flat);
    o.s(s_ar);
    o.s(s_y);
    // rows
    const u32 nsel = T * k;
    auto xr = poison_f((size_t)nsel * hidden);
    hostgrid::launch_seq(nsel, ri.threads, [&] {
        rm::moe_rot_rows(xh.data(), rptr, flat.data(), xr.data(), hidden, ri.m, ri.k, ri.inv, k, hidden, 0u);
    });
    o.ro(xr);
    auto gu = poison_f(2 * (size_t)nsel * inter);
    hostgrid::launch_seq(2 * nsel * inter / rpb, 256, [&] {
        moe_tetra_gu(ptr.data(), flat.data(), m0.stride, tb.rows, tb.prefixes, tb.branches, tb.suffixes, g_inv.data(),
                     xr.data(), gu.data(), m0.nblocks, m0.tail_w, inter, nsel);
    });
    o.ro(gu);
    std::vector<unsigned short> act((size_t)nsel * inter, 0xffffu);
    const u32 na = nsel * inter;
    hostgrid::launch_seq((na + 255) / 256, 256, [&] { moe_act(gu.data(), act.data(), na, inv_g, cap_g, inv_u, cap_u); });
    auto ar = poison_f((size_t)nsel * inter);
    hostgrid::launch_seq(nsel, rdn.threads, [&] {
        moe_rot(act.data(), ptr.data(), flat.data(), ar.data(), inter, rdn.m, rdn.k, rdn.inv, 0u, inter, 1u);
    });
    o.ro(ar);
    auto y = poison_f((size_t)T * hidden);
    hostgrid::launch_seq(hidden / rpb * T, 256, [&] {
        rm::moe_tetra_down_rows(rptr, tok.data(), m2.stride, tb.rows, tb.prefixes, tb.branches, tb.suffixes,
                                g_inv.data(), ar.data(), y.data(), m2.nblocks, m2.tail_w, k, hidden);
    });
    o.ro(y);
    // The union table holds eight slots an expert (`UNION_MAX_ROWS`): a pass of more rows runs the wide kernels
    // only (`llvq_llm::fused::moe_rows_fit`), so the union and shared parts are left out past eight rows.
    const bool union_fits = T <= 8;
    std::vector<u32> utab(1 + (size_t)nsel * (2 + 8), 0xdeadbeefu);
    if (union_fits) {
        // the union: each expert read once for the slots that name it; gate and up
        // against the served flat call, each row's output against the served rows
        hostgrid::launch_seq(1, 32, [&] { rm::moe_union_build(flat.data(), nsel, utab.data()); });
        auto gu_u = poison_f(2 * (size_t)nsel * inter);
        hostgrid::launch_seq(2 * nsel * inter / rpb, 256, [&] {
            rm::moe_union_gu(rptr, utab.data(), m0.stride, tb.rows, tb.prefixes, tb.branches, tb.suffixes, g_inv.data(),
                             xr.data(), gu_u.data(), m0.nblocks, m0.tail_w, inter, nsel);
        });
        o.s(s_gu_flat);
        o.ro(gu_u);
        auto yd = poison_f((size_t)nsel * hidden);
        hostgrid::launch_seq(nsel * hidden / rpb, 256, [&] {
            rm::moe_union_down(rptr, utab.data(), m2.stride, tb.rows, tb.prefixes, tb.branches, tb.suffixes, g_inv.data(),
                               ar.data(), yd.data(), m2.nblocks, m2.tail_w, hidden, nsel);
        });
        auto y_u = poison_f((size_t)T * hidden);
        hostgrid::launch_seq((T * hidden + 255) / 256, 256, [&] { rm::moe_union_combine(yd.data(), tok.data(), y_u.data(), k, hidden, T); });
        o.s(s_y);
        o.ro(y_u);
    }
    // the wide kernels: gate and up over every slot in one launch, then down a
    // slot and the combine, against the served flat call and the served rows
    auto gu_w = poison_f(2 * (size_t)nsel * inter);
    hostgrid::launch_seq((2 * nsel * inter + 15) / 16, 256, [&] {
        rm::moe_slots_wide(rptr, flat.data(), m0.stride, tb.rows, tb.prefixes, tb.branches, tb.suffixes, g_inv.data(),
                           xr.data(), gu_w.data(), m0.nblocks, m0.tail_w, inter, nsel, 0u, 2u);
    });
    o.s(s_gu_flat);
    o.ro(gu_w);
    auto yd_w = poison_f((size_t)nsel * hidden);
    hostgrid::launch_seq((nsel * hidden + 15) / 16, 256, [&] {
        rm::moe_slots_wide(rptr, flat.data(), m2.stride, tb.rows, tb.prefixes, tb.branches, tb.suffixes, g_inv.data(),
                           ar.data(), yd_w.data(), m2.nblocks, m2.tail_w, hidden, nsel, 2u, 1u);
    });
    auto y_w = poison_f((size_t)T * hidden);
    hostgrid::launch_seq((T * hidden + 255) / 256, 256, [&] { rm::moe_union_combine(yd_w.data(), tok.data(), y_w.data(), k, hidden, T); });
    o.s(s_y);
    o.ro(y_w);
    if (!union_fits) {
        (void)s_act;
        return;
    }
    // the wide kernels with each union expert read once: the same outputs
    auto gu_s = poison_f(2 * (size_t)nsel * inter);
    hostgrid::launch_seq((2 * nsel * inter + 15) / 16, 256, [&] {
        rm::moe_shared_wide(rptr, utab.data(), m0.stride, tb.rows, tb.prefixes, tb.branches, tb.suffixes, g_inv.data(),
                            xr.data(), gu_s.data(), m0.nblocks, m0.tail_w, inter, nsel, 0u, 2u);
    });
    o.s(s_gu_flat);
    o.ro(gu_s);
    auto yd_s = poison_f((size_t)nsel * hidden);
    hostgrid::launch_seq((nsel * hidden + 15) / 16, 256, [&] {
        rm::moe_shared_wide(rptr, utab.data(), m2.stride, tb.rows, tb.prefixes, tb.branches, tb.suffixes, g_inv.data(),
                            ar.data(), yd_s.data(), m2.nblocks, m2.tail_w, hidden, nsel, 2u, 1u);
    });
    auto y_s = poison_f((size_t)T * hidden);
    hostgrid::launch_seq((T * hidden + 255) / 256, 256, [&] { rm::moe_union_combine(yd_s.data(), tok.data(), y_s.data(), k, hidden, T); });
    o.s(s_y);
    o.ro(y_s);
    (void)s_act;
}

// `L`: the lever `--experts-lead` (`docs/plan-noyau-experts-2026-12-14.md`).
// hidden, inter, nexp, k (experts a row), T, mode, G, seed. The routing of
// mode 0: each row k distinct experts at random; 1: every row the same
// experts; 2: rows pairwise disjoint (nexp >= T * k); 3: expert 0 in every
// row, the others at random. Activations at random, rotated rows of gate/up
// [T*k, hidden] and of down [T*k, inter]: the rotations and the activation
// are not what the lever changes. Served, row after row: the one-row step's
// `moe_tetra_gu` and `moe_tetra_down`. Rows, one launch a matrix kind for
// the T rows: G = 1 the plain form (`moe_slots_wide`), G = 2 or 4 the lead
// kernels (`moe_lead_wide2`, `moe_lead_wide4`); then `moe_union_combine`.
static void cmd_lead(Out& o) {
    const u32 hidden = rd1<u32>(), inter = rd1<u32>(), nexp = rd1<u32>(), k = rd1<u32>(), T = rd1<u32>();
    const u32 mode = rd1<u32>(), G = rd1<u32>();
    const uint64_t seed = rd1<uint64_t>();
    if (k > nexp || (mode == 2 && T * k > nexp) || (G != 1 && G != 2 && G != 4) || T * k > 64) {
        std::fprintf(stderr, "host_ink_rows: L with %u experts of %u, %u rows, mode %u, G %u\n", k, nexp, T, mode, G);
        std::exit(2);
    }
    std::vector<TMat> mats;
    for (u32 e = 0; e < nexp; ++e) {
        mats.push_back(tmat(inter, hidden, seed * 1000 + 3 * e));
        mats.push_back(tmat(inter, hidden, seed * 1000 + 3 * e + 1));
        mats.push_back(tmat(hidden, inter, seed * 1000 + 3 * e + 2));
    }
    std::vector<MoePtr> ptr;
    for (u32 e = 0; e < nexp; ++e) {
        MoePtr p{};
        for (u32 m = 0; m < 3; ++m) {
            const TMat& t = mats[3 * e + m];
            p.words[m] = t.words.data();
            p.rscale[m] = t.rscale.data();
            p.gscale[m] = t.gscale.data();
            p.tail[m] = t.tail.data();
        }
        ptr.push_back(p);
    }
    const rm::MoePtr* rptr = reinterpret_cast<const rm::MoePtr*>(ptr.data());
    Rng r(seed ^ 0x1ead);
    std::vector<u32> shuffled(nexp);
    std::iota(shuffled.begin(), shuffled.end(), 0u);
    for (size_t i = nexp; i > 1; --i) std::swap(shuffled[i - 1], shuffled[r.next() % i]);
    std::vector<std::vector<u32>> sel(T);
    for (u32 t = 0; t < T; ++t) {
        std::vector<u32> ids;
        if (mode == 1) {
            ids.assign(shuffled.begin(), shuffled.begin() + k);
        } else if (mode == 2) {
            ids.assign(shuffled.begin() + t * k, shuffled.begin() + (t + 1) * k);
        } else {
            std::vector<u32> pool(nexp);
            std::iota(pool.begin(), pool.end(), 0u);
            for (size_t i = nexp; i > 1; --i) std::swap(pool[i - 1], pool[r.next() % i]);
            if (mode == 3) {
                ids.push_back(0u);
                for (u32 e : pool) {
                    if (ids.size() == k) break;
                    if (e != 0u) ids.push_back(e);
                }
            } else {
                ids.assign(pool.begin(), pool.begin() + k);
            }
        }
        std::sort(ids.begin(), ids.end());
        sel[t] = ids;
        for (u32 i = 0; i < k; ++i) sel[t].push_back(__float_as_uint(r.f32(122, 125, false)));
    }
    const u32 nsel = T * k;
    std::vector<u32> flat(2 * (size_t)nsel), tok;
    for (u32 t = 0; t < T; ++t) {
        for (u32 j = 0; j < k; ++j) {
            flat[t * k + j] = sel[t][j];
            flat[(size_t)nsel + t * k + j] = sel[t][k + j];
        }
        tok.insert(tok.end(), sel[t].begin(), sel[t].end());
    }
    const std::vector<float> xr = r.vec((size_t)nsel * hidden, 118, 129, true);
    const std::vector<float> ar = r.vec((size_t)nsel * inter, 118, 129, true);
    const F1rTables tb = tables();
    const u32 rpb = 256 / 32;
    const TMat& m0 = mats[0];
    const TMat& m2 = mats[2];
    // served: the one-row step's kernels, a row at a time
    std::vector<float> s_gu(2 * (size_t)nsel * inter), s_y;
    for (u32 t = 0; t < T; ++t) {
        auto gu = poison_f(2 * (size_t)k * inter);
        hostgrid::launch_seq(2 * k * inter / rpb, 256, [&] {
            moe_tetra_gu(ptr.data(), sel[t].data(), m0.stride, tb.rows, tb.prefixes, tb.branches, tb.suffixes,
                         g_inv.data(), xr.data() + (size_t)t * k * hidden, gu.data(), m0.nblocks, m0.tail_w, inter, k);
        });
        for (u32 mat = 0; mat < 2; ++mat)
            std::copy(gu.begin() + (size_t)mat * k * inter, gu.begin() + (size_t)(mat + 1) * k * inter,
                      s_gu.begin() + ((size_t)mat * nsel + (size_t)t * k) * inter);
        auto y = poison_f(hidden);
        hostgrid::launch_seq(hidden / rpb, 256, [&] {
            moe_tetra_down(ptr.data(), sel[t].data(), m2.stride, tb.rows, tb.prefixes, tb.branches, tb.suffixes,
                           g_inv.data(), ar.data() + (size_t)t * k * inter, y.data(), m2.nblocks, m2.tail_w, k);
        });
        s_y.insert(s_y.end(), y.begin(), y.end());
    }
    o.s(s_gu);
    o.s(s_y);
    // rows: one launch a matrix kind for the T rows, then each row's slots added
    auto wide = [&](const TMat& m, const float* x, float* out, u32 d_out, u32 mat0, u32 nmat) {
        hostgrid::launch_seq((nmat * nsel * d_out + 15) / 16, 256, [&] {
            if (G == 1) {
                rm::moe_slots_wide(rptr, flat.data(), m.stride, tb.rows, tb.prefixes, tb.branches, tb.suffixes,
                                   g_inv.data(), x, out, m.nblocks, m.tail_w, d_out, nsel, mat0, nmat);
            } else if (G == 2) {
                rm::moe_lead_wide2(rptr, flat.data(), m.stride, tb.rows, tb.prefixes, tb.branches, tb.suffixes,
                                   g_inv.data(), x, out, m.nblocks, m.tail_w, d_out, nsel, mat0, nmat);
            } else {
                rm::moe_lead_wide4(rptr, flat.data(), m.stride, tb.rows, tb.prefixes, tb.branches, tb.suffixes,
                                   g_inv.data(), x, out, m.nblocks, m.tail_w, d_out, nsel, mat0, nmat);
            }
        });
    };
    auto gu = poison_f(2 * (size_t)nsel * inter);
    wide(m0, xr.data(), gu.data(), inter, 0u, 2u);
    o.ro(gu);
    auto yd = poison_f((size_t)nsel * hidden);
    wide(m2, ar.data(), yd.data(), hidden, 2u, 1u);
    auto y = poison_f((size_t)T * hidden);
    hostgrid::launch_seq((T * hidden + 255) / 256, 256, [&] { rm::moe_union_combine(yd.data(), tok.data(), y.data(), k, hidden, T); });
    o.ro(y);
}

// `K`: the commit of a rows pass. The served side runs, in the list's order,
// one `ad_kv_commit` or `glue_ring_commit` a ring, with the arguments the
// served commit gives them; the rows side runs `ink_ring_commit` once over the
// table (`inkling::commit_table::plan`), whose addresses are byte offsets into
// the arena, relocated here onto the rows side's copy. Both arenas are written.
//
// u32 arena floats, f32 arena[..]; u32 launches, then each: u32 kind (0 the
// attention's ad_kv_commit, 1 the glue's glue_ring_commit), ring offset, source
// offset (floats), c, taps, pos, n, stride, off; u32 table words, the words;
// u32 blocks a copy.
static void cmd_commit(Out& o) {
    const u32 nf = rd1<u32>();
    const auto arena = rd<float>(nf);
    const u32 nl = rd1<u32>();
    auto served = arena;
    for (u32 i = 0; i < nl; i++) {
        const auto a = rd<u32>(9);
        const u32 kind = a[0], c = a[3], taps = a[4], pos = a[5], n = a[6], stride = a[7], off = a[8];
        float* ring = served.data() + a[1];
        const float* src = served.data() + a[2];
        if (kind == 0) {
            hostgrid::launch_seq((c + 255) / 256, 256, [&] { ia::ad_kv_commit(ring, src, c, taps, pos, n, stride, off); });
        } else {
            if (stride != c || off != 0) {
                std::fprintf(stderr, "host_ink_rows: a glue commit reads rows of its width from 0\n");
                std::exit(2);
            }
            hostgrid::launch_seq((c + 255) / 256, 256, [&] { gr::glue_ring_commit(ring, src, c, taps, pos, n); });
        }
    }
    const u32 nw = rd1<u32>();
    auto words = rd<u32>(nw);
    const u32 bpe = rd1<u32>();
    auto rows = arena;
    const unsigned long long base = (unsigned long long)(uintptr_t)rows.data();
    for (u32 d = 0; d + 10 <= nw; d += 10) {
        for (u32 w = 0; w < 4; w += 2) {
            const unsigned long long at = base + ((unsigned long long)words[d + w + 1] << 32 | words[d + w]);
            words[d + w] = (u32)at;
            words[d + w + 1] = (u32)(at >> 32);
        }
    }
    const u32 entries = nw / 10;
    if (entries) {
        hostgrid::launch_seq(entries * bpe, 256, [&] { cm::ink_ring_commit(words.data(), entries, bpe); });
    }
    o.s(served);
    o.r(rows);
}

int main() {
    g_rows = rd<u32>(4096);
    g_pref = rd<unsigned char>(128);
    g_br = rd<unsigned short>(1024);
    g_suf = rd<unsigned char>(128);
    g_inv = rd<float>(32);
    const u32 tag = rd1<u32>();
    Out o;
    switch (tag) {
        case 'P': cmd_pre(o); break;
        case 'C': cmd_post(o); break;
        case 'A': cmd_attn(o); break;
        case 'M': cmd_moe(o); break;
        case 'H': cmd_head(o); break;
        case 'K': cmd_commit(o); break;
        case 'L': cmd_lead(o); break;
        default:
            std::fprintf(stderr, "host_ink_rows: unknown command %u\n", tag);
            return 2;
    }
    o.emit();
    return 0;
}
