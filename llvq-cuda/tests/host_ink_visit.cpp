// Drives the phase 1 and phase 2 kernels of the decode step
// (`llvq-llm/kernels/ink_p1.cu`, `moe_tetra_p1.cu`) and the served launches
// each one replaces, on the CPU through host_grid.h, on the same inputs, and
// writes both outputs. `tests/ink_visit_matches_served.rs` compares them byte
// for byte. Built once, with -ffp-contract=off: both sides run their text as
// written, so the comparison proves the order of the operations and the
// indexing. It does not prove what NVRTC contracts (the card gate does). The
// folds of stage A this file also drove were removed on 2026-12-12 with their
// kernels; the name stays, the preregs cite it.
//
// The kernels run one CTA at a time (`hostgrid::launch_seq`), their static
// `__shared__` arrays as function statics.
//
// stdin : u32 rows[4096], u8 pref[128], u16 br[1024], u8 suf[128], f32 invnorm[32]
//         then one command (u32 tag, then its arguments)
// stdout: u64 count of the lever's output words still holding the poison,
//         u64 bytes of the served output, the served output, the lever's output.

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
// Phase 1: every prefetched line is recorded, so a command can check the
// lines asked lie in the declared ranges and cover them.
static std::vector<unsigned long long> g_pf;
static inline void p1_pf_record(unsigned long long a) { g_pf.push_back(a); }
#define P1_PF_HOOK(a) p1_pf_record(a)
#include "../../llvq-llm/kernels/moe_tetra_p1.cu"

// ---- the glue: static `__shared__` arrays, one CTA at a time ---------------
#undef __shared__
#define __shared__ static
#define GLUE_TG 1024u
#include "../../llvq-llm/kernels/ink_glue.cu"
#include "../../llvq-llm/kernels/ink_p1.cu"
#undef __shared__
#define __shared__

float xs[32768];
float s[32768];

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

static u32 pf_check(size_t start, const std::vector<std::pair<unsigned long long, unsigned long long>>& ranges) {
    std::vector<unsigned long long> want, got(g_pf.begin() + (long)start, g_pf.end());
    for (auto& r : ranges) {
        if (r.second == 0) continue;
        for (unsigned long long a = r.first & ~127ull; a < r.first + r.second; a += 128) want.push_back(a);
    }
    std::sort(want.begin(), want.end());
    std::sort(got.begin(), got.end());
    return want == got ? 1u : 0u;
}

// Four prefetch ranges: odd sizes, one empty, none on a line boundary.
struct PfRanges {
    std::vector<unsigned char> buf;
    const void* p[4];
    unsigned long long b[4];
    PfRanges() : buf(400000) {
        const unsigned long long sz[4] = {5000, 4, 0, 300001};
        size_t off = 4;
        for (int i = 0; i < 4; ++i) {
            p[i] = buf.data() + off;
            b[i] = sz[i];
            off += sz[i] + 52;
        }
    }
    std::vector<std::pair<unsigned long long, unsigned long long>> list() const {
        std::vector<std::pair<unsigned long long, unsigned long long>> v;
        for (int i = 0; i < 4; ++i) v.push_back({(unsigned long long)p[i], b[i]});
        return v;
    }
};

// 'Q': glue_pre, glue_post_attn or glue_msg against p1_pre, p1_post_attn or
// p1_msg with `flags` (bit 0 bar, bit 1 prefetch) and `npf` prefetch blocks.
// kind 0 pre, 1 post, 2 msg; `msg` is has_msg (pre: 0 or 2, post: 0 or 2).
static void cmd_p1_glue(Out& o) {
    const u32 kind = rd1<u32>(), flags = rd1<u32>(), npf = rd1<u32>(), h = rd1<u32>(), n_states = rd1<u32>();
    const u32 nq = rd1<u32>(), msg = rd1<u32>(), boundary = rd1<u32>();
    const uint64_t seed = rd1<uint64_t>();
    Rng r(seed);
    auto hin = r.vec(h, 122, 128, true);
    std::vector<std::vector<float>> st(6);
    for (u32 i = 0; i < 6; ++i) st[i] = r.vec(h, 120, 129, true);
    auto queries = r.vec((size_t)4 * h, 118, 126, true);
    auto norm = r.vec(3 * (size_t)h, 125, 127, false);
    auto msgs = r.vec(3 * (size_t)h, 120, 128, true);
    const float inv_h = (float)(1.0 / h), bar_scale = (float)std::pow((double)h, -0.5);
    auto S = [&](u32 i) { return st[i].data(); };
    PfRanges pf;
    const size_t pf0 = g_pf.size();
    if (kind == 0) {
        const u32 nout = nq == 3 || msg ? 3 : 1;
        const size_t n = (size_t)nout * h + (msg ? 2 * nout : 0);
        const float* m = msgs.data();
        auto a = poison_f(n), b = poison_f(n);
        hostgrid::launch_seq(nout, GLUE_TG, [&] {
            glue_pre(hin.data(), S(0), S(1), S(2), S(3), S(4), S(5), queries.data(), norm.data(), norm.data() + h,
                     norm.data() + 2 * h, m, m + h, m + 2 * h, hin.data(), hin.data(), hin.data(), hin.data(),
                     hin.data(), hin.data(), hin.data(), hin.data(), hin.data(), a.data(), h, n_states, nq, msg,
                     nq == 3 ? 3u : 1u, 0u, EPS, BAR_EPS, inv_h, bar_scale);
        });
        hostgrid::launch_seq(nout + npf, GLUE_TG, [&] {
            p1_pre(hin.data(), S(0), S(1), S(2), S(3), S(4), S(5), queries.data(), norm.data(), norm.data() + h,
                   norm.data() + 2 * h, m, m + h, m + 2 * h, hin.data(), hin.data(), hin.data(), hin.data(),
                   hin.data(), hin.data(), hin.data(), hin.data(), hin.data(), b.data(), pf.p[0], pf.p[1], pf.p[2],
                   pf.p[3], pf.b[0], pf.b[1], pf.b[2], pf.b[3], h, n_states, nq, msg, nq == 3 ? 3u : 1u, 0u, EPS,
                   BAR_EPS, inv_h, bar_scale, flags, nout);
        });
        o.s(a);
        o.fo(b);
    } else if (kind == 1) {
        const u32 k = 4, pos = (u32)(seed % 3);
        auto attn = r.vec(h, 120, 128, true);
        auto ring0 = r.vec((size_t)(k - 1) * h, 120, 128, true);
        auto conv_w = r.vec((size_t)h * k, 120, 126, true);
        const float conv_scale = (float)(1.0 / std::sqrt((double)(k + 1)));
        const size_t n = 2 * (size_t)h + (msg ? 2 : 0);
        auto ra = ring0, rb = ring0;
        auto a = poison_f(n), b = poison_f(n);
        hostgrid::launch_seq(1, GLUE_TG, [&] {
            glue_post_attn(attn.data(), ra.data(), conv_w.data(), hin.data(), S(0), S(1), S(2), S(3), S(4), S(5),
                           queries.data(), msgs.data(), hin.data(), hin.data(), hin.data(), norm.data(), hin.data(),
                           a.data(), h, n_states, boundary, msg, 0u, 0u, k, pos, EPS, BAR_EPS, inv_h, bar_scale,
                           conv_scale);
        });
        hostgrid::launch_seq(1 + npf, GLUE_TG, [&] {
            p1_post_attn(attn.data(), rb.data(), conv_w.data(), hin.data(), S(0), S(1), S(2), S(3), S(4), S(5),
                         queries.data(), msgs.data(), hin.data(), hin.data(), hin.data(), norm.data(), hin.data(),
                         b.data(), pf.p[0], pf.p[1], pf.p[2], pf.p[3], pf.b[0], pf.b[1], pf.b[2], pf.b[3], h, n_states,
                         boundary, msg, 0u, 0u, k, pos, EPS, BAR_EPS, inv_h, bar_scale, conv_scale, flags);
        });
        o.s(a);
        o.s(ra);
        o.fo(b);
        o.f(rb);
    } else {
        const u32 nm = 4;
        auto a = poison_f((size_t)nm * h), b = poison_f((size_t)nm * h);
        hostgrid::launch_seq(nm, GLUE_TG, [&] {
            glue_msg(hin.data(), S(0), S(1), S(2), S(3), S(4), S(5), queries.data(), a.data(), h, n_states, nm, 0u,
                     0u, 0u, 0.0f, BAR_EPS, inv_h, bar_scale);
        });
        hostgrid::launch_seq(nm, GLUE_TG, [&] {
            p1_msg(hin.data(), S(0), S(1), S(2), S(3), S(4), S(5), queries.data(), b.data(), h, n_states, nm, 0u,
                   0u, 0u, 0.0f, BAR_EPS, inv_h, bar_scale, flags);
        });
        o.s(a);
        o.fo(b);
    }
    // the prefetch blocks asked for every line of the four ranges and nothing else (none without them)
    o.s(std::vector<u32>(1, 1u));
    o.f(std::vector<u32>(1, npf ? pf_check(pf0, pf.list()) : (u32)(g_pf.size() == pf0)));
}

// 'H': the messages of the 12 loop layers of a pass, one `glue_msg` launch a
// layer (4 queries each), against one launch of 4 * nl queries (lever msghoist).
static void cmd_p1_hoist(Out& o) {
    const u32 h = rd1<u32>(), n_states = rd1<u32>(), nl = rd1<u32>();
    const uint64_t seed = rd1<uint64_t>();
    Rng r(seed);
    auto partial = r.vec(h, 122, 128, true);
    std::vector<std::vector<float>> st(6);
    for (u32 i = 0; i < 6; ++i) st[i] = r.vec(h, 120, 129, true);
    auto queries = r.vec((size_t)4 * nl * h, 118, 126, true);
    const float inv_h = (float)(1.0 / h), bar_scale = (float)std::pow((double)h, -0.5);
    auto S = [&](u32 i) { return st[i].data(); };
    std::vector<float> a;
    for (u32 l = 0; l < nl; ++l) {
        auto m = poison_f((size_t)4 * h);
        hostgrid::launch_seq(4, GLUE_TG, [&] {
            glue_msg(partial.data(), S(0), S(1), S(2), S(3), S(4), S(5), queries.data() + (size_t)4 * l * h, m.data(),
                     h, n_states, 4u, 0u, 0u, 0u, 0.0f, BAR_EPS, inv_h, bar_scale);
        });
        a.insert(a.end(), m.begin(), m.end());
    }
    auto b = poison_f((size_t)4 * nl * h);
    hostgrid::launch_seq(4 * nl, GLUE_TG, [&] {
        glue_msg(partial.data(), S(0), S(1), S(2), S(3), S(4), S(5), queries.data(), b.data(), h, n_states, 4 * nl,
                 0u, 0u, 0u, 0.0f, BAR_EPS, inv_h, bar_scale);
    });
    o.s(a);
    o.fo(b);
}

// 'R': glue_top8 against p1_top8 (lever top8); `dup` scores repeat another's
// value and bias, so ties decide by the index.
static void cmd_p1_top8(Out& o) {
    const u32 e = rd1<u32>(), k = rd1<u32>(), dup = rd1<u32>();
    const float scale = rd1<float>();
    const uint64_t seed = rd1<uint64_t>();
    Rng r(seed);
    auto scores = r.vec(e, 118, 126, false);
    auto bias = r.vec(e, 118, 123, true);
    for (u32 d = 0; d < (dup >= e ? e - 1 : dup); ++d) {
        u32 a = dup >= e ? d + 1 : (u32)(r.next() % e), b = dup >= e ? 0u : (u32)(r.next() % e);
        scores[a] = scores[b];
        bias[a] = bias[b];
    }
    auto x = poison_f(e + 2 * k + 1), y = poison_f(e + 2 * k + 1);
    hostgrid::launch_seq(1, GLUE_TG, [&] { glue_top8(scores.data(), bias.data(), x.data(), e, k, scale); });
    hostgrid::launch_seq(1, GLUE_TG, [&] { p1_top8(scores.data(), bias.data(), y.data(), e, k, scale); });
    o.s(x);
    o.fo(y);
}

// BF16 words with their f32 widening.
static void bf_pair(Rng& r, size_t n, std::vector<unsigned short>& w, std::vector<float>& f) {
    w.resize(n);
    f.resize(n);
    for (size_t i = 0; i < n; ++i) {
        w[i] = r.bf(116, 122);
        f[i] = __uint_as_float((u32)w[i] << 16);
    }
}

// 'B': the gate and router kernels on f32 weights (the served copies) against
// the BF16 ones (lever bf16w) at grain `per_b`; mode 1 compares glue_gate_apply
// at grain 16 with itself at grain `per_b` (lever gate1).
static void cmd_p1_bf(Out& o) {
    const u32 h = rd1<u32>(), rank = rd1<u32>(), n = rd1<u32>(), e = rd1<u32>(), per_b = rd1<u32>(), mode = rd1<u32>();
    const uint64_t seed = rd1<uint64_t>();
    Rng r(seed);
    auto xa = r.vec((size_t)n * h + 2 * n, 120, 128, true);
    for (u32 j = 0; j < n; ++j) {
        xa[(size_t)n * h + 2 * j] = r.f32(124, 128, false);
        xa[(size_t)n * h + 2 * j + 1] = r.f32(124, 128, false);
    }
    std::vector<std::vector<float>> msg(3), fd(3), ff(3), fg(3);
    std::vector<std::vector<unsigned short>> wd(3), wf(3), wg(3);
    for (u32 j = 0; j < 3; ++j) {
        msg[j] = r.vec(h, 120, 128, true);
        bf_pair(r, (size_t)rank * 2 * h, wd[j], fd[j]);
        bf_pair(r, (size_t)h * rank, wf[j], ff[j]);
        bf_pair(r, (size_t)h * rank, wg[j], fg[j]);
    }
    std::vector<unsigned short> wr;
    std::vector<float> fr;
    bf_pair(r, (size_t)e * h, wr, fr);
    auto xn = r.vec(h, 122, 128, true);
    const float inv_h = (float)(1.0 / h);
    auto F = [&](std::vector<std::vector<float>>& v, u32 i) { return v[std::min(i, n - 1)].data(); };
    auto W = [&](std::vector<std::vector<unsigned short>>& v, u32 i) { return v[std::min(i, n - 1)].data(); };
    auto g = poison_f((size_t)n * rank);
    hostgrid::launch_seq(n * rank, 32, [&] {
        glue_gate_down(xa.data(), F(msg, 0), F(msg, 1), F(msg, 2), F(fd, 0), F(fd, 1), F(fd, 2), g.data(), h, rank, n,
                       1u, EPS, inv_h, 16u);
    });
    auto x16 = poison_f((size_t)n * h);
    hostgrid::launch_seq(n * ((h + 15) / 16), 32, [&] {
        glue_gate_apply(xa.data(), g.data(), F(msg, 0), F(msg, 1), F(msg, 2), F(ff, 0), F(ff, 1), F(ff, 2), F(fg, 0),
                        F(fg, 1), F(fg, 2), x16.data(), h, rank, n, 1u, EPS, inv_h, 16u);
    });
    if (mode == 1) {
        auto xp = poison_f((size_t)n * h);
        hostgrid::launch_seq(n * ((h + per_b - 1) / per_b), 32, [&] {
            glue_gate_apply(xa.data(), g.data(), F(msg, 0), F(msg, 1), F(msg, 2), F(ff, 0), F(ff, 1), F(ff, 2),
                            F(fg, 0), F(fg, 1), F(fg, 2), xp.data(), h, rank, n, 1u, EPS, inv_h, per_b);
        });
        o.s(x16);
        o.fo(xp);
        return;
    }
    auto sc = poison_f(e);
    hostgrid::launch_seq(e, 32, [&] { glue_router(xn.data(), fr.data(), sc.data(), h, e); });
    o.s(g);
    o.s(x16);
    o.s(sc);
    auto g2 = poison_f((size_t)n * rank);
    hostgrid::launch_seq(n * rank, 32, [&] {
        p1_gate_down_bf(xa.data(), F(msg, 0), F(msg, 1), F(msg, 2), W(wd, 0), W(wd, 1), W(wd, 2), g2.data(), h, rank,
                        n, 1u, EPS, inv_h, 16u);
    });
    auto x2 = poison_f((size_t)n * h);
    hostgrid::launch_seq(n * ((h + per_b - 1) / per_b), 32, [&] {
        p1_gate_apply_bf(xa.data(), g2.data(), F(msg, 0), F(msg, 1), F(msg, 2), W(wf, 0), W(wf, 1), W(wf, 2),
                         W(wg, 0), W(wg, 1), W(wg, 2), x2.data(), h, rank, n, 1u, EPS, inv_h, per_b);
    });
    auto sc2 = poison_f(e);
    hostgrid::launch_seq(e, 32, [&] { p1_router_bf(xn.data(), wr.data(), sc2.data(), h, e); });
    o.fo(g2);
    o.fo(x2);
    o.fo(sc2);
}

// 'W': moe_rot against moe_rot_p1 (levers rotreg and prefetch), for the input
// rotation (`which` 0, one f16 row for every slot) and the down one (1, a row
// a slot). Rotation tables first, then which, nsel, reg, npf, seed.
static void cmd_p1_rot(Out& o) {
    const RotIn ri = rd_rot();
    const u32 which = rd1<u32>(), nsel = rd1<u32>(), reg = rd1<u32>(), npf = rd1<u32>();
    const uint64_t seed = rd1<uint64_t>();
    const u32 n = ri.n;
    Experts ex = experts(n, 48, nsel + 3, nsel, seed, ri.signs, ri.small, ri.signs, ri.small);
    Rng r(seed ^ 0x77);
    const u32 rows = which ? nsel : 1, stride = which ? n : 0;
    std::vector<unsigned short> xh((size_t)rows * n + 5);
    for (auto& v : xh) v = r.h16(10, 17);
    auto a = poison_f((size_t)nsel * n), b = poison_f((size_t)nsel * n);
    hostgrid::launch_seq(nsel, ri.threads, [&] {
        moe_rot(xh.data(), ex.ptr.data(), ex.sel.data(), a.data(), n, ri.m, ri.k, ri.inv, 5u, stride, which);
    });
    const u32 threads = reg ? 32 * ri.k : ri.threads;
    const u32 lo = which ? 2u : 0u, hi = which ? 3u : 2u;
    const unsigned long long bytes = 4000 + 4 * (unsigned long long)ex.mats[0].stride;
    // The prefetch reads only the word addresses: start them off a line, as a card allocation never is.
    std::vector<MoePtr> ptr = ex.ptr;
    for (auto& q : ptr)
        for (u32 m = 0; m < 3; ++m) q.words[m] += 29 + (seed % 3);
    const size_t pf0 = g_pf.size();
    hostgrid::launch_seq(nsel + npf, threads, [&] {
        moe_rot_p1(xh.data(), ptr.data(), ex.sel.data(), b.data(), n, ri.m, ri.k, ri.inv, 5u, stride, which, reg,
                   nsel, lo, hi, bytes);
    });
    o.s(a);
    o.fo(b);
    std::vector<std::pair<unsigned long long, unsigned long long>> want;
    for (u32 kk = 0; kk < nsel && npf; ++kk)
        for (u32 m = lo; m < hi; ++m) want.push_back({(unsigned long long)ptr[ex.sel[kk]].words[m], bytes});
    o.s(std::vector<u32>(1, 1u));
    o.f(std::vector<u32>(1, npf ? pf_check(pf0, want) : (u32)(g_pf.size() == pf0)));
}

// 'D': moe_tetra_down against moe_tetra_down_slot (lever downslot).
static void cmd_p1_down(Out& o) {
    const u32 hidden = rd1<u32>(), inter = rd1<u32>(), nsel = rd1<u32>(), rpb = rd1<u32>();
    const uint64_t seed = rd1<uint64_t>();
    std::vector<u32> signs(1, 0);
    std::vector<float> small(1, 0.0f);
    Experts ex = experts(hidden, inter, nsel + 4, nsel, seed, signs, small, signs, small);
    const F1rTables t = tables();
    Rng r(seed ^ 0xd0);
    auto ar = r.vec((size_t)nsel * inter, 118, 128, true);
    const TMat& m2 = ex.mats[2];
    const u32 rpbs = 256 / 32;
    auto a = poison_f(hidden), b = poison_f(hidden);
    hostgrid::launch_seq(hidden / rpbs, 256, [&] {
        moe_tetra_down(ex.ptr.data(), ex.sel.data(), m2.stride, t.rows, t.prefixes, t.branches, t.suffixes,
                       g_inv.data(), ar.data(), a.data(), m2.nblocks, m2.tail_w, nsel);
    });
    hostgrid::launch_seq((hidden + rpb - 1) / rpb, 32 * nsel, [&] {
        moe_tetra_down_slot(ex.ptr.data(), ex.sel.data(), m2.stride, t.rows, t.prefixes, t.branches, t.suffixes,
                            g_inv.data(), ar.data(), b.data(), m2.nblocks, m2.tail_w, nsel, hidden, rpb);
    });
    o.s(a);
    o.fo(b);
}

// 'E': moe_tetra_gu against moe_tetra_gu2, moe_tetra_down against
// moe_tetra_down2 (levers gu2 and down2), on the same rotated rows.
static void cmd_p2_expert(Out& o) {
    const u32 hidden = rd1<u32>(), inter = rd1<u32>(), nsel = rd1<u32>();
    const uint64_t seed = rd1<uint64_t>();
    std::vector<u32> signs(1, 0);
    std::vector<float> small(1, 0.0f);
    Experts ex = experts(hidden, inter, nsel + 4, nsel, seed, signs, small, signs, small);
    const F1rTables t = tables();
    Rng r(seed ^ 0xe2);
    const u32 rpb = 256 / 32;
    auto xr = r.vec((size_t)nsel * hidden, 118, 129, true);
    const TMat& m0 = ex.mats[0];
    auto a = poison_f(2 * (size_t)nsel * inter), b = poison_f(2 * (size_t)nsel * inter);
    hostgrid::launch_seq(2 * nsel * inter / rpb, 256, [&] {
        moe_tetra_gu(ex.ptr.data(), ex.sel.data(), m0.stride, t.rows, t.prefixes, t.branches, t.suffixes,
                     g_inv.data(), xr.data(), a.data(), m0.nblocks, m0.tail_w, inter, nsel);
    });
    hostgrid::launch_seq(2 * nsel * inter / (2 * rpb), 256, [&] {
        moe_tetra_gu2(ex.ptr.data(), ex.sel.data(), m0.stride, t.rows, t.prefixes, t.branches, t.suffixes,
                      g_inv.data(), xr.data(), b.data(), m0.nblocks, m0.tail_w, inter, nsel);
    });
    o.s(a);
    o.fo(b);
    auto ar = r.vec((size_t)nsel * inter, 118, 128, true);
    const TMat& m2 = ex.mats[2];
    auto c = poison_f(hidden), d = poison_f(hidden);
    hostgrid::launch_seq(hidden / rpb, 256, [&] {
        moe_tetra_down(ex.ptr.data(), ex.sel.data(), m2.stride, t.rows, t.prefixes, t.branches, t.suffixes,
                       g_inv.data(), ar.data(), c.data(), m2.nblocks, m2.tail_w, nsel);
    });
    hostgrid::launch_seq(hidden / rpb, 256, [&] {
        moe_tetra_down2(ex.ptr.data(), ex.sel.data(), m2.stride, t.rows, t.prefixes, t.branches, t.suffixes,
                        g_inv.data(), ar.data(), d.data(), m2.nblocks, m2.tail_w, nsel);
    });
    o.s(c);
    o.fo(d);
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
        case 'Q': cmd_p1_glue(o); break;
        case 'H': cmd_p1_hoist(o); break;
        case 'R': cmd_p1_top8(o); break;
        case 'B': cmd_p1_bf(o); break;
        case 'W': cmd_p1_rot(o); break;
        case 'D': cmd_p1_down(o); break;
        case 'E': cmd_p2_expert(o); break;
        default:
            std::fprintf(stderr, "host_ink_visit: unknown command %u\n", tag);
            return 2;
    }
    o.emit();
    return 0;
}
