// The chained glue of `kernels/ink_glue_chain.cu` against the launches of
// `kernels/ink_glue.cu` it replaces, both run as host C++ through
// `llvq-cuda/tests/host_grid.h`: every block of every launch on the host, one
// fiber a thread, real barriers, real warp shuffles, one block at a time in an
// order a seed permutes (so the last block of a ticket is not always the one
// of the last id).
//
// The two arms start from the same inputs and write into output buffers filled
// with two different patterns, so a word one arm leaves unwritten cannot match.
// Compared bit for bit: the stage A rows and factors, the four messages, the
// gate projection, the gated rows and their norm, the router's scores, the
// output of glue_top8 and the routing words of glue_sel. The ticket must be 0
// after every chained launch.
//
// Driven by `tests/inkling_glue_chain.rs`. Input on the command line:
//   h rank experts top_k n_states n_prev full seed order_seed tie
// `full` 1 is a full-attention visit (3 queries, 3 norms), 0 a sliding one.
// `tie` 1 makes router rows 5 and 9 equal, so two scores tie.
// Prints "MATCH" or the first difference.

// First: it sets _XOPEN_SOURCE before any system header.
#include "../../llvq-cuda/tests/host_grid.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// The glue kernels name static shared arrays; host_grid.h gives `__shared__`
// no meaning (its persistent kernels have none). One block runs at a time here
// (launch_seq_order), so a static array is the block's shared memory.
#undef __shared__
#define __shared__ static

typedef unsigned int u32;

#define GLUE_TG 1024u
#include "ink_glue.cu"
#include "ink_glue_chain.cu"

namespace {

constexpr u32 TG = GLUE_TG;
constexpr u32 SPLIT_PER = 16;  // GATE_CHANNELS of glue.rs, the served split
constexpr u32 CHAIN_PER = 4;   // GATE_TAIL_CHANNELS of glue.rs

struct Rng {
    unsigned long long s;
    unsigned long long next() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return s * 0x2545F4914F6CDD1DULL;
    }
    double unif() { return ((double)(next() >> 11) + 0.5) / (double)(1ULL << 53); }
    float normal() {
        double u = unif(), v = unif();
        return (float)(std::sqrt(-2.0 * std::log(u)) * std::cos(2.0 * 3.14159265358979323846 * v));
    }
    std::vector<float> vec(size_t n, float mean, float sigma) {
        std::vector<float> v(n);
        for (auto& x : v) x = mean + sigma * normal();
        return v;
    }
};

std::vector<unsigned> order_of(u32 grid, unsigned long long seed) {
    std::vector<unsigned> o(grid);
    for (u32 i = 0; i < grid; ++i) o[i] = i;
    if (seed == 0) return o;
    Rng r{seed};
    for (size_t i = grid; i > 1; --i) std::swap(o[i - 1], o[r.next() % i]);
    return o;
}

unsigned long long g_order_seed = 0;
unsigned long long g_launch = 0;

// One launch of `grid` blocks of `threads`, in a permuted order.
template <class F>
void launch(u32 grid, u32 threads, F body) {
    g_launch++;
    hostgrid::launch_seq_order(grid, threads, order_of(grid, g_order_seed ? g_order_seed + g_launch : 0), body);
}

std::vector<float> filled(size_t n, u32 pattern) {
    std::vector<float> v(n);
    for (auto& x : v) std::memcpy(&x, &pattern, 4);
    return v;
}

bool same(const char* what, const void* a, const void* b, size_t words) {
    const u32* x = (const u32*)a;
    const u32* y = (const u32*)b;
    for (size_t i = 0; i < words; ++i) {
        if (x[i] != y[i]) {
            float fa, fb;
            std::memcpy(&fa, &x[i], 4);
            std::memcpy(&fb, &y[i], 4);
            std::printf("DIFF %s word %zu: served %08x (%g), chained %08x (%g)\n", what, i, x[i], fa, y[i], fb);
            return false;
        }
    }
    return true;
}

struct GateW {
    std::vector<float> down, forget, gain;
};

}  // namespace

int main(int argc, char** argv) {
    if (argc != 11) {
        std::fprintf(stderr, "usage: h rank experts top_k n_states n_prev full seed order_seed tie\n");
        return 2;
    }
    const u32 h = (u32)std::atoi(argv[1]);
    const u32 rank = (u32)std::atoi(argv[2]);
    const u32 e = (u32)std::atoi(argv[3]);
    const u32 k = (u32)std::atoi(argv[4]);
    const u32 n_states = (u32)std::atoi(argv[5]);
    const u32 n_prev = (u32)std::atoi(argv[6]);
    const bool full = std::atoi(argv[7]) != 0;
    const unsigned long long seed = std::strtoull(argv[8], nullptr, 10);
    g_order_seed = std::strtoull(argv[9], nullptr, 10);
    const bool tie = std::atoi(argv[10]) != 0;
    if (h > MAX_H || e > MAX_EXPERTS || n_states > MAX_STATES || n_prev > MAX_STATES || k == 0 || k >= e) {
        std::fprintf(stderr, "dimensions out of the kernels' range\n");
        return 2;
    }
    if (tie && e < 10u) {
        std::fprintf(stderr, "the tie copies router row 5 onto row 9: it needs 10 experts or more\n");
        return 2;
    }
    Rng r{seed * 2654435761ULL + 1};
    const float eps = 1e-6f, bar_eps = 1e-6f;
    const float inv_h = (float)(1.0 / (double)h), bar_scale = (float)std::pow((double)h, -0.5);
    const u32 nq = full ? 3u : 1u, n_norms = full ? 3u : 1u, nout = 3u;
    const u32 taps = 4u, pos = 1u;
    const float conv_scale = (float)(1.0 / std::sqrt((double)(taps + 1)));

    // The visit: layer input, block states, queries, norms.
    std::vector<float> hin = r.vec(h, 0.0f, 1.0f);
    std::vector<std::vector<float>> states(MAX_STATES);
    for (u32 i = 0; i < n_states; ++i) states[i] = r.vec(h, 0.1f * (float)i, 1.0f + 0.3f * (float)i);
    std::vector<float> queries = r.vec((size_t)nq * h, 0.0f, 0.05f);
    std::vector<std::vector<float>> norms(3);
    for (u32 i = 0; i < 3; ++i) norms[i] = r.vec(h, 1.0f, 0.1f);
    // The previous pass: its block states, its hidden state, the four message queries.
    std::vector<std::vector<float>> prev(MAX_STATES);
    for (u32 i = 0; i < n_prev; ++i) prev[i] = r.vec(h, -0.05f * (float)i, 1.0f + 0.2f * (float)i);
    std::vector<float> partial = r.vec(h, 0.0f, 1.5f);
    std::vector<float> mqueries = r.vec(4u * (size_t)h, 0.0f, 0.05f);
    // The four message gates: query, key, value, MLP.
    std::vector<GateW> gates(4);
    for (auto& g : gates) {
        g.down = r.vec((size_t)rank * 2u * h, 0.0f, (float)(1.0 / std::sqrt(2.0 * h)));
        g.forget = r.vec((size_t)h * rank, 0.0f, (float)(1.5 / std::sqrt((double)rank)));
        g.gain = r.vec((size_t)h * rank, 0.0f, (float)(1.5 / std::sqrt((double)rank)));
    }
    // Post-attention: the attention output, the convolution and its ring, the MLP query, the router.
    std::vector<float> attn = r.vec(h, 0.0f, 1.0f);
    std::vector<float> conv_w = r.vec((size_t)h * taps, 0.0f, 0.5f);
    std::vector<float> ring0 = r.vec((size_t)(taps - 1u) * h, 0.0f, 1.0f);
    std::vector<float> mlp_q = r.vec(h, 0.0f, 0.05f);
    std::vector<float> norm_w = r.vec(h, 1.0f, 0.1f);
    std::vector<float> router_w = r.vec((size_t)e * h, 0.0f, (float)(2.0 / std::sqrt((double)h)));
    std::vector<float> bias = r.vec(e, 0.0f, 0.02f);
    if (tie) {
        std::memcpy(&router_w[9u * (size_t)h], &router_w[5u * (size_t)h], 4u * h);
        bias[9] = bias[5];
    }
    const float route_scale = 2.5f;

    const float* pin = hin.data();
    auto st = [&](const std::vector<std::vector<float>>& v, u32 i, const float* fill) {
        return v[i].empty() ? fill : v[i].data();
    };
    std::vector<u32> ticket(1, 0u);
    bool ok = true;
    auto ticket_zero = [&](const char* what) {
        if (ticket[0] != 0u) {
            std::printf("DIFF ticket left at %u after %s\n", ticket[0], what);
            ok = false;
        }
    };

    // ---- The pre half of a visit with messages ----
    // Served: glue_msg, glue_pre (stage A), glue_gate_down, glue_gate_apply, glue_gate_norm.
    std::vector<float> msgs_a = filled(4u * (size_t)h, 0xAAAAAAAAu);
    launch(4, TG, [&] {
        glue_msg(partial.data(), st(prev, 0, partial.data()), st(prev, 1, partial.data()), st(prev, 2, partial.data()),
                 st(prev, 3, partial.data()), st(prev, 4, partial.data()), st(prev, 5, partial.data()), mqueries.data(),
                 msgs_a.data(), h, n_prev, 4u, 0u, 0u, 0u, 0.0f, bar_eps, inv_h, bar_scale);
    });
    std::vector<float> xa_a = filled((size_t)nout * h + 2u * nout, 0xAAAAAAAAu);
    const float* m_a[3] = {msgs_a.data(), msgs_a.data() + h, msgs_a.data() + 2u * h};
    launch(nout, TG, [&] {
        glue_pre(pin, st(states, 0, pin), st(states, 1, pin), st(states, 2, pin), st(states, 3, pin), st(states, 4, pin),
                 st(states, 5, pin), queries.data(), norms[0].data(), norms[1 % n_norms].data(),
                 norms[2 % n_norms].data(), m_a[0], m_a[1], m_a[2], gates[0].down.data(), gates[0].forget.data(),
                 gates[0].gain.data(), gates[1].down.data(), gates[1].forget.data(), gates[1].gain.data(),
                 gates[2].down.data(), gates[2].forget.data(), gates[2].gain.data(), xa_a.data(), h, n_states, nq, 2u,
                 n_norms, rank, eps, bar_eps, inv_h, bar_scale);
    });
    auto split_gates = [&](const float* xa, u32 n, const float* const* m, const GateW* const* gw,
                           const float* const* nw, u32 nn, std::vector<float>& g_out, std::vector<float>& x_out,
                           std::vector<float>& y_out) {
        auto at = [&](u32 i) { return i < n ? i : n - 1u; };
        launch(n * rank, 32, [&] {
            glue_gate_down(xa, m[at(0)], m[at(1)], m[at(2)], gw[at(0)]->down.data(), gw[at(1)]->down.data(),
                           gw[at(2)]->down.data(), g_out.data(), h, rank, n, nn, eps, inv_h, SPLIT_PER);
        });
        launch(n * ((h + SPLIT_PER - 1u) / SPLIT_PER), 32, [&] {
            glue_gate_apply(xa, g_out.data(), m[at(0)], m[at(1)], m[at(2)], gw[at(0)]->forget.data(),
                            gw[at(1)]->forget.data(), gw[at(2)]->forget.data(), gw[at(0)]->gain.data(),
                            gw[at(1)]->gain.data(), gw[at(2)]->gain.data(), x_out.data(), h, rank, n, nn, eps, inv_h,
                            SPLIT_PER);
        });
        launch(n, TG, [&] {
            glue_gate_norm(x_out.data(), nw[0], nw[1 % nn], nw[2 % nn], y_out.data(), h, rank, n, nn, eps, inv_h,
                           SPLIT_PER);
        });
    };
    auto chain_gates = [&](const float* xa, u32 n, const float* const* m, const GateW* const* gw,
                           const float* const* nw, u32 nn, std::vector<float>& g_out, std::vector<float>& yx_out) {
        auto at = [&](u32 i) { return i < n ? i : n - 1u; };
        launch(n * rank, 32, [&] {
            glue_gate_down(xa, m[at(0)], m[at(1)], m[at(2)], gw[at(0)]->down.data(), gw[at(1)]->down.data(),
                           gw[at(2)]->down.data(), g_out.data(), h, rank, n, nn, eps, inv_h, SPLIT_PER);
        });
        const u32 warps = n * ((h + CHAIN_PER - 1u) / CHAIN_PER);
        launch((warps + TG / 32u - 1u) / (TG / 32u), TG, [&] {
            glue_gate_tail(xa, g_out.data(), m[at(0)], m[at(1)], m[at(2)], gw[at(0)]->forget.data(),
                           gw[at(1)]->forget.data(), gw[at(2)]->forget.data(), gw[at(0)]->gain.data(),
                           gw[at(1)]->gain.data(), gw[at(2)]->gain.data(), nw[0], nw[1 % nn], nw[2 % nn],
                           ticket.data(), yx_out.data(), h, rank, n, nn, eps, inv_h, CHAIN_PER);
        });
        ticket_zero("glue_gate_tail");
    };
    const GateW* gw3[3] = {&gates[0], &gates[1], &gates[2]};
    const float* nw3[3] = {norms[0].data(), norms[1 % n_norms].data(), norms[2 % n_norms].data()};
    std::vector<float> g_a = filled((size_t)nout * rank, 0xAAAAAAAAu);
    std::vector<float> x_a = filled((size_t)nout * h, 0xAAAAAAAAu);
    std::vector<float> y_a = filled((size_t)nout * h, 0xAAAAAAAAu);
    split_gates(xa_a.data(), nout, m_a, gw3, nw3, n_norms, g_a, x_a, y_a);

    // Chained: glue_pre_msg, glue_gate_down, glue_gate_tail.
    std::vector<float> pm_b = filled((size_t)nout * h + 2u * nout + 4u * h, 0x55555555u);
    launch(4, TG, [&] {
        glue_pre_msg(pin, st(states, 0, pin), st(states, 1, pin), st(states, 2, pin), st(states, 3, pin),
                     st(states, 4, pin), st(states, 5, pin), queries.data(), partial.data(),
                     st(prev, 0, partial.data()), st(prev, 1, partial.data()), st(prev, 2, partial.data()),
                     st(prev, 3, partial.data()), st(prev, 4, partial.data()), st(prev, 5, partial.data()),
                     mqueries.data(), pm_b.data(), h, n_states, nq, n_prev, eps, bar_eps, inv_h, bar_scale);
    });
    const float* msgs_b = pm_b.data() + (size_t)nout * h + 2u * nout;
    const float* m_b[3] = {msgs_b, msgs_b + h, msgs_b + 2u * h};
    std::vector<float> g_b = filled((size_t)nout * rank, 0x55555555u);
    std::vector<float> yx_b = filled(2u * (size_t)nout * h, 0x55555555u);
    chain_gates(pm_b.data(), nout, m_b, gw3, nw3, n_norms, g_b, yx_b);

    ok = ok && same("stage A rows and factors", xa_a.data(), pm_b.data(), (size_t)nout * h + 2u * nout);
    ok = ok && same("messages", msgs_a.data(), msgs_b, 4u * (size_t)h);
    ok = ok && same("gate projection (pre)", g_a.data(), g_b.data(), (size_t)nout * rank);
    ok = ok && same("gated rows (pre)", x_a.data(), yx_b.data() + (size_t)nout * h, (size_t)nout * h);
    ok = ok && same("normed attention inputs", y_a.data(), yx_b.data(), (size_t)nout * h);

    // ---- The post-attention half, its MLP gate, the router and the routing ----
    // glue_post_attn is the same launch in both arms: run once, on its own ring.
    for (int gated = 1; gated >= 0 && ok; --gated) {
        std::vector<float> ring = ring0;
        const u32 pa_n = gated ? 2u * h + 2u : 2u * h;
        std::vector<float> pa = filled(pa_n, 0xAAAAAAAAu);
        const float* mlp_msg = msgs_a.data() + 3u * h;
        launch(1, TG, [&] {
            glue_post_attn(attn.data(), ring.data(), conv_w.data(), pin, st(states, 0, pin), st(states, 1, pin),
                           st(states, 2, pin), st(states, 3, pin), st(states, 4, pin), st(states, 5, pin),
                           mlp_q.data(), gated ? mlp_msg : pin, gated ? gates[3].down.data() : pin,
                           gated ? gates[3].forget.data() : pin, gated ? gates[3].gain.data() : pin, norm_w.data(),
                           router_w.data(), pa.data(), h, n_states, 0u, gated ? 2u : 0u, gated ? rank : 0u, 0u,
                           taps, pos, eps, bar_eps, inv_h, bar_scale, conv_scale);
        });
        const float* m1[3] = {mlp_msg, mlp_msg, mlp_msg};
        const GateW* gw1[3] = {&gates[3], &gates[3], &gates[3]};
        const float* nw1[3] = {norm_w.data(), norm_w.data(), norm_w.data()};
        std::vector<float> xn_a(h), xn_b(h);
        if (gated) {
            std::vector<float> g1a = filled(rank, 0xAAAAAAAAu), x1a = filled(h, 0xAAAAAAAAu), y1a = filled(h, 0xAAAAAAAAu);
            split_gates(pa.data() + h, 1, m1, gw1, nw1, 1, g1a, x1a, y1a);
            std::vector<float> g1b = filled(rank, 0x55555555u), yx1b = filled(2u * (size_t)h, 0x55555555u);
            chain_gates(pa.data() + h, 1, m1, gw1, nw1, 1, g1b, yx1b);
            ok = ok && same("gate projection (MLP)", g1a.data(), g1b.data(), rank);
            ok = ok && same("gated row (MLP)", x1a.data(), yx1b.data() + h, h);
            ok = ok && same("normed MLP input", y1a.data(), yx1b.data(), h);
            xn_a = y1a;
            xn_b.assign(yx1b.begin(), yx1b.begin() + h);
        } else {
            xn_a.assign(pa.begin() + h, pa.begin() + 2u * h);
            xn_b = xn_a;
        }
        // Served: glue_router, glue_top8, glue_sel.
        std::vector<float> sc_a = filled(e, 0xAAAAAAAAu);
        launch(e, 32, [&] { glue_router(xn_a.data(), router_w.data(), sc_a.data(), h, e); });
        std::vector<float> top_a = filled(e + 2u * k + 1u, 0xAAAAAAAAu);
        launch(1, TG, [&] { glue_top8(sc_a.data(), bias.data(), top_a.data(), e, k, route_scale); });
        std::vector<u32> sel_a(2u * k, 0xAAAAAAAAu);
        launch((2u * k + 255u) / 256u, 256, [&] { glue_sel(top_a.data(), sel_a.data(), e, k, route_scale); });
        // Chained: glue_route.
        std::vector<u32> rt_b(2u * k + e + e + 2u * k + 1u, 0x55555555u);
        launch(e, 32, [&] {
            glue_route(xn_b.data(), router_w.data(), bias.data(), ticket.data(), rt_b.data(), h, e, k, route_scale);
        });
        ticket_zero("glue_route");
        ok = ok && same("routing words", sel_a.data(), rt_b.data(), 2u * k);
        ok = ok && same("router scores", sc_a.data(), rt_b.data() + 2u * k, e);
        ok = ok && same("top8 output", top_a.data(), rt_b.data() + 2u * k + e, e + 2u * k + 1u);
        if (ok && tie) {
            // The tie must be one: equal scores on rows 5 and 9.
            if (sc_a[5] != sc_a[9]) {
                std::printf("DIFF the tie case has no tie: %g against %g\n", sc_a[5], sc_a[9]);
                ok = false;
            }
        }
    }
    if (ok) std::printf("MATCH %llu launches\n", g_launch);
    return ok ? 0 : 1;
}
