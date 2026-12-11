// Drives the folded kernels of stage A (`llvq-llm/kernels/ink_visit.cu`,
// `ink_attn_fold.cu`, `moe_tetra_fold.cu`) and the served launches each one
// replaces, on the CPU through host_grid.h, on the same inputs, and writes
// both outputs. `tests/ink_visit_matches_served.rs` compares them byte for
// byte. Built once, with -ffp-contract=off: both sides run their text as
// written, so the comparison proves the order of the operations and the
// indexing, and the tickets under permuted CTA orders. It does not prove
// what NVRTC contracts, nor memory ordering between SMs (the card gate does).
//
// The served kernels run one CTA at a time (`hostgrid::launch_seq`), their
// static `__shared__` arrays as function statics. A folded kernel with a
// ticket runs either one CTA at a time in an order the seed permutes (mode 0,
// the model's shapes), or with every CTA resident and the warps drifting
// apart (mode 1, `hostgrid::launch_coop`, smaller shapes: every thread is a
// fiber with its own stack). Its shared arrays go through IV_SHARED, a slice
// of the CTA's own buffer.
//
// stdin : u32 rows[4096], u8 pref[128], u16 br[1024], u8 suf[128], f32 invnorm[32]
//         then one command (u32 tag, then its arguments)
// stdout: u64 count of the folded output's words still holding the poison,
//         u64 bytes of the served output, the served output, the folded output.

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

// ---- the experts: `extern __shared__` arrays are the globals below ---------
#include "../kernels/llvq_slot.cuh"
#include "../kernels/matvec.cu"
#include "../kernels/llvq_rot.cuh"
#include "../kernels/rotate.cu"
#include "../kernels/llvq_f1rank.cuh"
#include "../kernels/llvq_f1rank_v3.cuh"
#include "../kernels/llvq_tetra48.cuh"
#include "../../llvq-llm/kernels/tv_tetra48_h.cu"
#include "../../llvq-llm/kernels/moe_tetra.cu"
#include "../../llvq-llm/kernels/moe_tetra_fold.cu"

// ---- attention and glue: static `__shared__` arrays, one CTA at a time -----
#undef __shared__
#define __shared__ static
#define MV_TG 256u
#define FIN_TG 128u
namespace ia {
#include "../../llvq-llm/kernels/ink_attn.cu"
#include "../../llvq-llm/kernels/ink_attn_fold.cu"
}  // namespace ia
#undef NSG

// IV_SHARED: a slice of the current CTA's buffer, the same offsets in every
// thread of the CTA (each thread takes the same slices in the same order).
static std::vector<size_t> g_iv_off;
static inline void iv_smem_begin() {
    if (g_iv_off.size() < hostgrid::fibers.size()) g_iv_off.resize(hostgrid::fibers.size());
    g_iv_off[hostgrid::current] = 0;
}
static inline void* iv_smem_take(size_t bytes) {
    size_t& o = g_iv_off[hostgrid::current];
    unsigned char* p = hostgrid_smem() + o;
    o += (bytes + 15) & ~(size_t)15;
    return p;
}
#define IV_SMEM_BEGIN iv_smem_begin();
#define IV_SHARED(type, name, n) type* name = (type*)iv_smem_take(sizeof(type) * (n))
#define IV_SMEM_BYTES 65536
// Tails run by the ticket kernels of a launch: one a ticket, never more.
static u32 g_iv_tails = 0;
#define IV_TAIL_HOOK if (threadIdx.x == 0u) { ++g_iv_tails; }

#define GLUE_TG 1024u
#include "../../llvq-llm/kernels/ink_glue.cu"
#include "../../llvq-llm/kernels/ink_visit.cu"
#undef __shared__
#define __shared__

float xs[32768];
float s[32768];

// ---- launchers --------------------------------------------------------------
// CTAs one after the other in an order `seed` permutes (0: ascending), the
// threads of a CTA resumed in an order the seed shuffles at every pass. Each
// CTA starts on poisoned shared memory.
template <class F>
static void launch_perm(unsigned grid, unsigned threads, size_t smem_bytes, uint64_t seed, F body) {
    using namespace hostgrid;
    gridDim = {grid, 1, 1};
    setup(1, threads, smem_bytes);
    rng = seed ? seed : 1;
    std::vector<unsigned> order(grid);
    std::iota(order.begin(), order.end(), 0u);
    if (seed)
        for (size_t i = grid; i > 1; --i) std::swap(order[i - 1], order[next_rand() % i]);
    const std::function<void()> fn = body;
    body_fn = &fn;
    std::vector<unsigned> fo(threads);
    std::iota(fo.begin(), fo.end(), 0u);
    for (unsigned c : order) {
        for (unsigned t = 0; t < threads; ++t) {
            fibers[t].cta = 0;
            fibers[t].tid = t;
            make_fiber(fibers[t]);
        }
        cta_bar[0] = Barrier{(int)threads, 0, 0};
        for (auto& w : warp_bar) w = Barrier{32, 0, 0};
        std::fill(smem[0].begin(), smem[0].end(), (unsigned char)0xA5);
        unsigned left = threads;
        while (left > 0) {
            if (seed)
                for (size_t i = fo.size(); i > 1; --i) std::swap(fo[i - 1], fo[next_rand() % i]);
            bool progressed = false;
            for (unsigned t : fo) {
                Fiber& f = fibers[t];
                if (f.done) continue;
                if (f.waiting_on && f.waiting_on->gen == f.waiting_gen) continue;
                f.waiting_on = nullptr;
                current = (int)t;
                threadIdx = {t, 0, 0};
                blockIdx = {c, 0, 0};
                to_fiber(f);
                progressed = true;
                if (f.done) --left;
            }
            if (!progressed) {
                std::fprintf(stderr, "host_ink_visit: CTA %u: no thread can run\n", c);
                std::abort();
            }
        }
    }
    body_fn = nullptr;
}

// A folded kernel: mode 0 one CTA at a time in a permuted order, mode 1 every
// CTA resident at once.
template <class F>
static void launch_fold(unsigned mode, unsigned grid, unsigned threads, uint64_t seed, F body) {
    if (mode == 0) {
        launch_perm(grid, threads, IV_SMEM_BYTES, seed, body);
    } else {
        hostgrid::launch_coop(grid, threads, IV_SMEM_BYTES, seed, body);
    }
}

// ---- I/O --------------------------------------------------------------------
template <typename T>
static std::vector<T> rd(size_t n) {
    std::vector<T> v(n);
    if (n && std::fread(v.data(), sizeof(T), n, stdin) != n) {
        std::fprintf(stderr, "host_ink_visit: truncated input\n");
        std::exit(2);
    }
    return v;
}
template <typename T>
static T rd1() {
    return rd<T>(1)[0];
}

struct Out {
    std::vector<unsigned char> served, folded;
    uint64_t unwritten = 0;
    template <typename T>
    void s(const std::vector<T>& v) {
        const unsigned char* p = reinterpret_cast<const unsigned char*>(v.data());
        served.insert(served.end(), p, p + v.size() * sizeof(T));
    }
    template <typename T>
    void f(const std::vector<T>& v) {
        const unsigned char* p = reinterpret_cast<const unsigned char*>(v.data());
        folded.insert(folded.end(), p, p + v.size() * sizeof(T));
    }
    // a folded output: also count the words it left at the poison
    void fo(const std::vector<float>& v) {
        for (float x : v) unwritten += __float_as_uint(x) == 0xffffffffu;
        f(v);
    }
    void fo(const std::vector<u32>& v) {
        for (u32 x : v) unwritten += x == 0xffffffffu;
        f(v);
    }
    void fo(const std::vector<unsigned short>& v) {
        for (unsigned short x : v) unwritten += x == 0xffffu;
        f(v);
    }
    void emit() {
        uint64_t n = served.size();
        std::fwrite(&unwritten, 8, 1, stdout);
        std::fwrite(&n, 8, 1, stdout);
        std::fwrite(served.data(), 1, served.size(), stdout);
        std::fwrite(folded.data(), 1, folded.size(), stdout);
    }
};

static std::vector<float> poison_f(size_t n) { return std::vector<float>(n, __uint_as_float(0xffffffffu)); }

// ---- fixtures, by bit construction -------------------------------------------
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
    // BF16 bits with an exponent field in [lo, hi]
    unsigned short bf(unsigned lo, unsigned hi) {
        uint64_t r = next();
        unsigned e = lo + (unsigned)((r >> 20) % (hi - lo + 1));
        return (unsigned short)(((r >> 40) & 1u) << 15 | e << 7 | (r & 0x7fu));
    }
};

static std::vector<u32> g_rows;
static std::vector<unsigned char> g_pref, g_suf;
static std::vector<unsigned short> g_br;
static std::vector<float> g_inv;

// One Tetra matrix of the served stream (the generator of host_pers.cpp).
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

// `nexp` experts of gate, up and down records and one rotation pair, their
// address table, and `nsel` distinct ids ascending with their weights.
struct Experts {
    std::vector<TMat> mats;  // 3 a expert
    std::vector<u32> sign_in, sign_down;
    std::vector<float> small_in, small_down;
    std::vector<MoePtr> ptr;
    std::vector<u32> sel;
};
static Experts experts(u32 hidden, u32 inter, u32 nexp, u32 nsel, uint64_t seed, const std::vector<u32>& sign_in,
                       const std::vector<float>& small_in, const std::vector<u32>& sign_down,
                       const std::vector<float>& small_down) {
    Experts x;
    x.sign_in = sign_in;
    x.small_in = small_in;
    x.sign_down = sign_down;
    x.small_down = small_down;
    for (u32 e = 0; e < nexp; ++e) {
        x.mats.push_back(tmat(inter, hidden, seed * 1000 + 3 * e));
        x.mats.push_back(tmat(inter, hidden, seed * 1000 + 3 * e + 1));
        x.mats.push_back(tmat(hidden, inter, seed * 1000 + 3 * e + 2));
    }
    for (u32 e = 0; e < nexp; ++e) {
        MoePtr p;
        for (u32 m = 0; m < 3; ++m) {
            const TMat& t = x.mats[3 * e + m];
            p.words[m] = t.words.data();
            p.rscale[m] = t.rscale.data();
            p.gscale[m] = t.gscale.data();
            p.tail[m] = t.tail.data();
        }
        p.sign_in = x.sign_in.data();
        p.small_in = x.small_in.data();
        p.sign_down = x.sign_down.data();
        p.small_down = x.small_down.data();
        x.ptr.push_back(p);
    }
    Rng r(seed ^ 0x5e1);
    std::vector<u32> ids(nexp);
    std::iota(ids.begin(), ids.end(), 0u);
    for (size_t i = nexp; i > 1; --i) std::swap(ids[i - 1], ids[r.next() % i]);
    ids.resize(nsel);
    std::sort(ids.begin(), ids.end());
    x.sel = ids;
    for (u32 i = 0; i < nsel; ++i) x.sel.push_back(__float_as_uint(r.f32(122, 125, false)));
    return x;
}

// Not the model's (both are 1e-6 there): two values, so a fold that takes one for the other shows.
static const float EPS = 1e-5f;
static const float BAR_EPS = 1e-6f;

// ---- commands -------------------------------------------------------------------

// 'P': glue_msg then stage A of glue_pre, against iv_msg_pre_a (fold A6).
static void cmd_msg_pre(Out& o) {
    const u32 h = rd1<u32>(), n_states = rd1<u32>(), nq = rd1<u32>(), n_pstates = rd1<u32>();
    const uint64_t seed = rd1<uint64_t>();
    const u32 mode = rd1<u32>();
    const u32 nm = 4, nout = 3;
    Rng r(seed);
    auto hin = r.vec(h, 122, 128, true);
    std::vector<std::vector<float>> st(6), pst(6);
    for (u32 i = 0; i < 6; ++i) st[i] = r.vec(h, 120, 129, true);
    for (u32 i = 0; i < 6; ++i) pst[i] = r.vec(h, 120, 129, true);
    auto queries = r.vec((size_t)(nq ? nq : 1) * h, 118, 126, true);
    auto partial = r.vec(h, 122, 128, true);
    auto mq = r.vec((size_t)nm * h, 118, 126, true);
    auto norm = r.vec(3 * (size_t)h, 125, 127, false);
    const float inv_h = (float)(1.0 / h), bar_scale = (float)std::pow((double)h, -0.5);
    auto S = [&](std::vector<std::vector<float>>& v, u32 i) { return v[i].data(); };
    // served: one launch for the messages, then stage A of the pre
    auto msg = poison_f((size_t)nm * h);
    hostgrid::launch_seq(nm, GLUE_TG, [&] {
        glue_msg(partial.data(), S(pst, 0), S(pst, 1), S(pst, 2), S(pst, 3), S(pst, 4), S(pst, 5), mq.data(),
                 msg.data(), h, n_pstates, nm, 0u, 0u, 0u, 0.0f, BAR_EPS, inv_h, bar_scale);
    });
    auto pre = poison_f((size_t)nout * h + 2 * nout);
    const float* m0 = msg.data();
    hostgrid::launch_seq(nout, GLUE_TG, [&] {
        glue_pre(hin.data(), S(st, 0), S(st, 1), S(st, 2), S(st, 3), S(st, 4), S(st, 5), queries.data(), norm.data(),
                 norm.data() + h, norm.data() + 2 * h, m0, m0 + h, m0 + 2 * h, hin.data(), hin.data(), hin.data(),
                 hin.data(), hin.data(), hin.data(), hin.data(), hin.data(), hin.data(), pre.data(), h, n_states, nq,
                 2u, 3u, 0u, EPS, BAR_EPS, inv_h, bar_scale);
    });
    o.s(msg);
    o.s(pre);
    auto out = poison_f((size_t)nm * h + (size_t)nout * h + 2 * nout);
    launch_fold(mode, nm + nout, GLUE_TG, seed | 1, [&] {
        iv_msg_pre_a(hin.data(), S(st, 0), S(st, 1), S(st, 2), S(st, 3), S(st, 4), S(st, 5), queries.data(),
                     partial.data(), S(pst, 0), S(pst, 1), S(pst, 2), S(pst, 3), S(pst, 4), S(pst, 5), mq.data(),
                     out.data(), h, n_states, nq, nout, nm, n_pstates, EPS, BAR_EPS, inv_h, bar_scale);
    });
    o.fo(out);
}

// 'G': glue_gate_down, glue_gate_apply, glue_gate_norm, against iv_gates (fold A7).
static void cmd_gates(Out& o) {
    const u32 h = rd1<u32>(), rank = rd1<u32>(), n = rd1<u32>(), n_norms = rd1<u32>(), per = rd1<u32>();
    const uint64_t seed = rd1<uint64_t>();
    const u32 mode = rd1<u32>();
    Rng r(seed);
    auto xa = r.vec((size_t)n * h + 2 * n, 120, 128, true);
    for (u32 j = 0; j < n; ++j) {
        xa[(size_t)n * h + 2 * j] = r.f32(124, 128, false);
        xa[(size_t)n * h + 2 * j + 1] = r.f32(124, 128, false);
    }
    std::vector<std::vector<float>> msg(3), down(3), forget(3), gain(3), norm(3);
    for (u32 j = 0; j < 3; ++j) {
        msg[j] = r.vec(h, 120, 128, true);
        down[j] = r.vec((size_t)rank * 2 * h, 116, 122, true);
        forget[j] = r.vec((size_t)h * rank, 116, 123, true);
        gain[j] = r.vec((size_t)h * rank, 116, 123, true);
        norm[j] = r.vec(h, 125, 127, false);
    }
    const float inv_h = (float)(1.0 / h);
    auto at = [&](std::vector<std::vector<float>>& v, u32 i) { return v[std::min(i, n - 1)].data(); };
    auto nm = [&](u32 i) { return norm[i % n_norms].data(); };
    auto g = poison_f((size_t)n * rank);
    hostgrid::launch_seq(n * rank, 32, [&] {
        glue_gate_down(xa.data(), at(msg, 0), at(msg, 1), at(msg, 2), at(down, 0), at(down, 1), at(down, 2), g.data(),
                       h, rank, n, n_norms, EPS, inv_h, per);
    });
    const u32 groups = (h + per - 1) / per;
    auto x = poison_f((size_t)n * h);
    hostgrid::launch_seq(n * groups, 32, [&] {
        glue_gate_apply(xa.data(), g.data(), at(msg, 0), at(msg, 1), at(msg, 2), at(forget, 0), at(forget, 1),
                        at(forget, 2), at(gain, 0), at(gain, 1), at(gain, 2), x.data(), h, rank, n, n_norms, EPS,
                        inv_h, per);
    });
    auto y = poison_f((size_t)n * h);
    hostgrid::launch_seq(n, GLUE_TG, [&] {
        glue_gate_norm(x.data(), nm(0), nm(1), nm(2), y.data(), h, rank, n, n_norms, EPS, inv_h, per);
    });
    o.s(y);
    o.s(x);
    const u32 bpg = (groups + NSG - 1) / NSG;
    auto out = poison_f(2 * (size_t)n * h);
    std::vector<u32> ticket(3, 0u);
    launch_fold(mode, n * bpg, GLUE_TG, seed | 1, [&] {
        iv_gates(xa.data(), at(msg, 0), at(msg, 1), at(msg, 2), at(down, 0), at(down, 1), at(down, 2), at(forget, 0),
                 at(forget, 1), at(forget, 2), at(gain, 0), at(gain, 1), at(gain, 2), nm(0), nm(1), nm(2), out.data(),
                 ticket.data(), h, rank, n, n_norms, EPS, inv_h, per, bpg);
    });
    o.fo(out);
    // the counters are back at zero for the next launch, and one tail ran a gate
    o.s(std::vector<u32>(3, 0u));
    o.f(ticket);
    o.s(std::vector<u32>(1, n));
    o.f(std::vector<u32>(1, g_iv_tails));
}

// 'T': glue_router, glue_top8 and glue_sel, against iv_router_top8 (folds A8, A1).
// `dup` experts repeat the router row and the bias of another: ties.
static void cmd_router(Out& o) {
    const u32 h = rd1<u32>(), e = rd1<u32>(), k = rd1<u32>(), dup = rd1<u32>();
    const float scale = rd1<float>();
    const uint64_t seed = rd1<uint64_t>();
    const u32 mode = rd1<u32>();
    Rng r(seed);
    auto xn = r.vec(h, 122, 128, true);
    auto w = r.vec((size_t)e * h, 115, 121, true);
    auto bias = r.vec(e, 118, 123, true);
    // `dup >= e`: every expert ties with expert 0, and the index decides
    for (u32 d = 0; d < (dup >= e ? e - 1 : dup); ++d) {
        u32 a = dup >= e ? d + 1 : (u32)(r.next() % e), b = dup >= e ? 0u : (u32)(r.next() % e);
        std::copy(w.begin() + (size_t)b * h, w.begin() + (size_t)(b + 1) * h, w.begin() + (size_t)a * h);
        bias[a] = bias[b];
    }
    auto scores = poison_f(e);
    hostgrid::launch_seq(e, 32, [&] { glue_router(xn.data(), w.data(), scores.data(), h, e); });
    auto top = poison_f(e + 2 * k + 1);
    hostgrid::launch_seq(1, GLUE_TG, [&] { glue_top8(scores.data(), bias.data(), top.data(), e, k, scale); });
    std::vector<u32> sel(2 * k, 0xffffffffu);
    hostgrid::launch_seq(1, 256, [&] { glue_sel(top.data(), sel.data(), e, k, 0.0f); });
    o.s(sel);
    o.s(scores);
    o.s(top);
    std::vector<u32> out(2 * k + e + e + 2 * k + 1, 0xffffffffu);
    std::vector<u32> ticket(1, 0u);
    launch_fold(mode, e, 32, seed | 1, [&] {
        iv_router_top8(xn.data(), w.data(), bias.data(), out.data(), ticket.data(), h, e, k, scale);
    });
    o.fo(out);
    o.s(std::vector<u32>(1, 0u));
    o.f(ticket);
    o.s(std::vector<u32>(1, 1u));
    o.f(std::vector<u32>(1, g_iv_tails));
}

// 'O': ad_out then glue_post_attn, against iv_out_post_attn (fold A9).
static void cmd_out_post(Out& o) {
    const u32 h = rd1<u32>(), din = rd1<u32>(), n_states = rd1<u32>(), boundary = rd1<u32>(), has_msg = rd1<u32>();
    const u32 k = rd1<u32>(), pos = rd1<u32>();
    const uint64_t seed = rd1<uint64_t>();
    const u32 mode = rd1<u32>();
    Rng r(seed);
    auto av = r.vec(din, 120, 127, true);
    auto gate = r.vec(din, 122, 126, false);
    std::vector<u32> wo((size_t)h * din / 2);
    for (auto& v : wo) v = (u32)r.bf(118, 124) | (u32)r.bf(118, 124) << 16;
    auto ring0 = r.vec((size_t)(k - 1) * h, 120, 128, true);
    auto conv_w = r.vec((size_t)h * k, 120, 126, true);
    auto hin = r.vec(h, 122, 128, true);
    std::vector<std::vector<float>> st(6);
    for (u32 i = 0; i < 6; ++i) st[i] = r.vec(h, 120, 129, true);
    auto mlp_q = r.vec(h, 118, 126, true);
    auto msg = r.vec(h, 120, 128, true);
    auto norm = r.vec(h, 125, 127, false);
    const float inv_h = (float)(1.0 / h), bar_scale = (float)std::pow((double)h, -0.5);
    const float conv_scale = (float)(1.0 / std::sqrt((double)(k + 1)));
    auto S = [&](u32 i) { return st[i].data(); };
    const u32 npost = 2 * h + (has_msg ? 2 : 0);
    auto attn = poison_f(h);
    hostgrid::launch_seq((h + 7) / 8, 256, [&] { ia::ad_out(av.data(), gate.data(), wo.data(), attn.data(), din, h); });
    auto ring_s = ring0;
    auto post = poison_f(npost);
    hostgrid::launch_seq(1, GLUE_TG, [&] {
        glue_post_attn(attn.data(), ring_s.data(), conv_w.data(), hin.data(), S(0), S(1), S(2), S(3), S(4), S(5),
                       mlp_q.data(), msg.data(), hin.data(), hin.data(), hin.data(), norm.data(), hin.data(),
                       post.data(), h, n_states, boundary, has_msg ? 2u : 0u, 0u, 0u, k, pos, EPS, BAR_EPS, inv_h,
                       bar_scale, conv_scale);
    });
    o.s(attn);
    o.s(post);
    o.s(ring_s);
    auto ring_f = ring0;
    auto out = poison_f(h + npost);
    std::vector<u32> ticket(1, 0u);
    launch_fold(mode, (h + NSG - 1) / NSG, GLUE_TG, seed | 1, [&] {
        iv_out_post_attn(av.data(), gate.data(), wo.data(), ring_f.data(), conv_w.data(), hin.data(), S(0), S(1),
                         S(2), S(3), S(4), S(5), mlp_q.data(), msg.data(), norm.data(), out.data(), ticket.data(), din,
                         h, h, n_states, boundary, has_msg, k, pos, EPS, BAR_EPS, inv_h, bar_scale, conv_scale);
    });
    o.fo(out);
    o.f(ring_f);
    o.s(std::vector<u32>(1, 0u));
    o.f(ticket);
    o.s(std::vector<u32>(1, 1u));
    o.f(std::vector<u32>(1, g_iv_tails));
}

// 'F': ad_finish then the two slice_set copies of SlotCache::append_kv,
// against ad_finish_kv (fold A3).
static void cmd_finish_kv(Out& o) {
    const u32 nh = rd1<u32>(), nkv = rd1<u32>(), hd = rd1<u32>(), dr = rd1<u32>(), ext = rd1<u32>();
    const u32 taps = rd1<u32>(), dyn = rd1<u32>(), has_tau = rd1<u32>(), pos_k = rd1<u32>(), pos_v = rd1<u32>();
    const u32 cap = rd1<u32>(), at = rd1<u32>();
    const uint64_t seed = rd1<uint64_t>();
    Rng r(seed);
    const u32 C = nkv * hd;
    // P: q | rel | sinks | gate | k | k weights | v | v weights
    const u32 off_r = nh * hd, off_s = off_r + nh * dr, off_g = off_s + nh, off_k = off_g + nh * hd;
    const u32 off_pk = off_k + C, off_v = off_pk + nkv * taps, off_pv = off_v + C, np = off_pv + nkv * taps;
    // small: q scale | rel scale | rel proj | key conv | value conv
    const u32 so_rs = nh * hd, so_rp = so_rs + nh * dr, so_kc = so_rp + dr * ext, so_vc = so_kc + C * taps;
    const u32 nsmall = so_vc + C * taps;
    // out: q | k | v | rel | sinks | gate
    const u32 oo_k = nh * hd, oo_v = oo_k + C, oo_rel = oo_v + C, oo_s = oo_rel + nh * ext, oo_g = oo_s + nh;
    const u32 nout = oo_g + nh * hd;
    auto P = r.vec(np, 118, 128, true);
    std::vector<unsigned short> small(nsmall);
    for (auto& v : small) v = r.bf(120, 127);
    auto rk0 = r.vec((size_t)(taps - 1) * C, 120, 128, true);
    auto rv0 = r.vec((size_t)(taps - 1) * C, 120, 128, true);
    auto kc0 = r.vec((size_t)C * cap, 120, 128, true);
    auto vc0 = r.vec((size_t)C * cap, 120, 128, true);
    const float tau = r.f32(126, 127, false);
    const float conv_scale = (float)(1.0 / std::sqrt((double)((dyn ? 2 : 1) * taps + 1)));
    const float qk = 1.5f, rel = 2.5f;
    auto rk = rk0, rv = rv0, kc = kc0, vc = vc0;
    auto out = poison_f(nout);
    hostgrid::launch_seq(nh + 2 * nkv, FIN_TG, [&] {
        ia::ad_finish(P.data(), small.data(), rk.data(), rv.data(), out.data(), nh, nkv, hd, dr, ext, taps, dyn,
                      has_tau, pos_k, pos_v, off_r, off_s, off_g, off_k, off_pk, off_v, off_pv, so_rs, so_rp, so_kc,
                      so_vc, oo_k, oo_v, oo_rel, oo_s, oo_g, qk, rel, 1e-6f, EPS, (float)(1.0 / hd), tau, conv_scale);
    });
    // kb.slice_set(k.transpose(1, 2), 2, at) and vb.slice_set(v, 1, at)
    for (u32 hh = 0; hh < nkv; ++hh)
        for (u32 c = 0; c < hd; ++c) {
            kc[(size_t)(hh * hd + c) * cap + at] = out[oo_k + hh * hd + c];
            vc[((size_t)hh * cap + at) * hd + c] = out[oo_v + hh * hd + c];
        }
    o.s(out);
    o.s(rk);
    o.s(rv);
    o.s(kc);
    o.s(vc);
    auto rk2 = rk0, rv2 = rv0, kc2 = kc0, vc2 = vc0;
    auto out2 = poison_f(nout);
    hostgrid::launch_seq(nh + 2 * nkv, FIN_TG, [&] {
        ia::ad_finish_kv(P.data(), small.data(), rk2.data(), rv2.data(), out2.data(), kc2.data(), vc2.data(), nh, nkv,
                         hd, dr, ext, taps, dyn, has_tau, pos_k, pos_v, off_r, off_s, off_g, off_k, off_pk, off_v,
                         off_pv, so_rs, so_rp, so_kc, so_vc, oo_k, oo_v, oo_rel, oo_s, oo_g, qk, rel, 1e-6f, EPS,
                         (float)(1.0 / hd), tau, conv_scale, cap, at);
    });
    o.fo(out2);
    o.f(rk2);
    o.f(rv2);
    o.f(kc2);
    o.f(vc2);
}

// The rotation tables of one width, as the Rust side sends them.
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

static F1rTables tables() { return F1rTables{g_rows.data(), g_pref.data(), g_br.data(), g_suf.data()}; }

// 'M': the experts' launches. Rotations for `hidden` and `inter`, then
// hidden, inter, nexp, nsel, taps, pos, seed. The served side runs the cast,
// moe_rot, moe_tetra_gu, moe_act, moe_rot, moe_tetra_down and glue_post_mlp;
// the folded side moe_rot_in_f32 (A2), moe_tetra_gu_act (A5), the same
// moe_rot, and moe_tetra_down_post (A4). Each stage is compared on its own
// inputs, so a fault shows where it is.
static void cmd_moe(Out& o) {
    const RotIn ri = rd_rot(), rdn = rd_rot();
    const u32 hidden = rd1<u32>(), inter = rd1<u32>(), nexp = rd1<u32>(), nsel = rd1<u32>();
    const u32 taps = rd1<u32>(), pos = rd1<u32>();
    const uint64_t seed = rd1<uint64_t>();
    if (ri.n != hidden || rdn.n != inter) {
        std::fprintf(stderr, "host_ink_visit: rotations of %u and %u for %u and %u\n", ri.n, rdn.n, hidden, inter);
        std::exit(2);
    }
    Experts ex = experts(hidden, inter, nexp, nsel, seed, ri.signs, ri.small, rdn.signs, rdn.small);
    const F1rTables t = tables();
    Rng r(seed ^ 0xabc);
    const u32 rpb = 256 / 32;
    // A2: the input rotation
    auto x = r.vec(hidden, 118, 129, true);
    std::vector<unsigned short> xh(hidden);
    for (u32 i = 0; i < hidden; ++i) xh[i] = f2h(x[i]);
    auto xr = poison_f((size_t)nsel * hidden);
    hostgrid::launch_seq(nsel, ri.threads, [&] {
        moe_rot(xh.data(), ex.ptr.data(), ex.sel.data(), xr.data(), hidden, ri.m, ri.k, ri.inv, 0u, 0u, 0u);
    });
    o.s(xr);
    auto xr2 = poison_f((size_t)nsel * hidden);
    hostgrid::launch_seq(nsel, ri.threads, [&] {
        moe_rot_in_f32(x.data(), ex.ptr.data(), ex.sel.data(), xr2.data(), hidden, ri.m, ri.k, ri.inv, 0u);
    });
    o.fo(xr2);
    // A5: gate and up and the activation, on the served rotation's rows
    const TMat& m0 = ex.mats[0];
    const float cap_g = 10.0f, cap_u = 30.0f;
    const float inv_g = (float)(1.0 / 10.0), inv_u = (float)(1.0 / 30.0);
    auto gu = poison_f(2 * (size_t)nsel * inter);
    hostgrid::launch_seq(2 * nsel * inter / rpb, 256, [&] {
        moe_tetra_gu(ex.ptr.data(), ex.sel.data(), m0.stride, t.rows, t.prefixes, t.branches, t.suffixes,
                     g_inv.data(), xr.data(), gu.data(), m0.nblocks, m0.tail_w, inter, nsel);
    });
    std::vector<unsigned short> act((size_t)nsel * inter, 0xffffu);
    const u32 na = nsel * inter;
    hostgrid::launch_seq((na + 255) / 256, 256, [&] { moe_act(gu.data(), act.data(), na, inv_g, cap_g, inv_u, cap_u); });
    o.s(act);
    std::vector<unsigned short> act2((size_t)nsel * inter, 0xffffu);
    hostgrid::launch_seq(nsel * inter / rpb, 256, [&] {
        moe_tetra_gu_act(ex.ptr.data(), ex.sel.data(), m0.stride, t.rows, t.prefixes, t.branches, t.suffixes,
                         g_inv.data(), xr.data(), act2.data(), m0.nblocks, m0.tail_w, inter, nsel, inv_g, cap_g, inv_u,
                         cap_u);
    });
    o.fo(act2);
    // the down rotation (unchanged), then A4: down, the weighted sum, the post-MLP convolution and the residual
    auto ar = poison_f((size_t)nsel * inter);
    hostgrid::launch_seq(nsel, rdn.threads, [&] {
        moe_rot(act.data(), ex.ptr.data(), ex.sel.data(), ar.data(), inter, rdn.m, rdn.k, rdn.inv, 0u, inter, 1u);
    });
    const TMat& m2 = ex.mats[2];
    auto ring0 = r.vec((size_t)(taps - 1) * hidden, 120, 128, true);
    auto conv_w = r.vec((size_t)hidden * taps, 120, 126, true);
    auto residual = r.vec(hidden, 122, 128, true);
    const float conv_scale = (float)(1.0 / std::sqrt((double)(taps + 1)));
    auto y = poison_f(hidden);
    hostgrid::launch_seq(hidden / rpb, 256, [&] {
        moe_tetra_down(ex.ptr.data(), ex.sel.data(), m2.stride, t.rows, t.prefixes, t.branches, t.suffixes,
                       g_inv.data(), ar.data(), y.data(), m2.nblocks, m2.tail_w, nsel);
    });
    auto ring_s = ring0;
    auto post = poison_f(hidden);
    hostgrid::launch_seq((hidden + 255) / 256, 256, [&] {
        glue_post_mlp(y.data(), ring_s.data(), conv_w.data(), residual.data(), post.data(), hidden, taps, pos,
                      conv_scale);
    });
    o.s(post);
    o.s(ring_s);
    auto ring_f = ring0;
    auto post2 = poison_f(hidden);
    hostgrid::launch_seq(hidden / rpb, 256, [&] {
        moe_tetra_down_post(ex.ptr.data(), ex.sel.data(), m2.stride, t.rows, t.prefixes, t.branches, t.suffixes,
                            g_inv.data(), ar.data(), post2.data(), m2.nblocks, m2.tail_w, nsel, ring_f.data(),
                            conv_w.data(), residual.data(), hidden, taps, pos, conv_scale);
    });
    o.fo(post2);
    o.f(ring_f);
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
        case 'P': cmd_msg_pre(o); break;
        case 'G': cmd_gates(o); break;
        case 'T': cmd_router(o); break;
        case 'O': cmd_out_post(o); break;
        case 'F': cmd_finish_kv(o); break;
        case 'M': cmd_moe(o); break;
        default:
            std::fprintf(stderr, "host_ink_visit: unknown command %u\n", tag);
            return 2;
    }
    o.emit();
    return 0;
}
