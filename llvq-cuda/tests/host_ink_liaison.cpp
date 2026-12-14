// Drives the tree-order glue kernels (`llvq-llm/kernels/ink_glue_tree.cu`,
// lever `--glue-sums tree`) on the CPU through host_grid.h, beside their
// scalar twin (`twin_glue_tree.h`) and the served chain-order kernels of
// `ink_glue.cu`, and writes two outputs a command.
// `tests/ink_liaison_matches_twin.rs` reads them. Built once, with
// -ffp-contract=off: every side runs its text as written.
//
// stdin : one command: u32 tag, u32 mode, then its arguments.
//   mode 0: the tree kernel's one-row launches (A) against the twin (B).
//   mode 1: the tree kernel's one-row launches, T of them, a ring advancing
//           one row a launch (A), against the tree kernel's rows launch (B).
//   mode 2: the served kernel's one-row launches (A) against the tree
//           kernel's (B): the class B difference, read on the Rust side.
//   mode 3 (router only): served top8 on the served scores (A) and on the
//           tree scores (B), for the flip count, each row [E + 2k + 1].
// stdout: u64 count of B's words left at the poison (modes 0, 1) or A's and
//         B's (2, 3), u64 bytes of A, A, B.

#include "host_grid.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

// NVRTC's correctly rounded square root; std::sqrt of a float is too.
__attribute__((noinline, unused)) static float __fsqrt_rn(float x) { return std::sqrt(x); }

#undef __shared__
#define __shared__ static
#define GLUE_TG 1024u
#include "../../llvq-llm/kernels/ink_glue.cu"
#include "../../llvq-llm/kernels/ink_glue_tree.cu"
#undef __shared__
#define __shared__

#include "twin_glue_tree.h"

typedef unsigned long long u64;

template <typename T>
static std::vector<T> rd(size_t n) {
    std::vector<T> v(n);
    if (n && std::fread(v.data(), sizeof(T), n, stdin) != n) {
        std::fprintf(stderr, "host_ink_liaison: truncated input\n");
        std::exit(2);
    }
    return v;
}
static u32 rdu() { return rd<u32>(1)[0]; }

// ---- fixtures -------------------------------------------------------------------
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {}
    uint64_t next() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return s * 0x2545F4914F6CDD1Dull;
    }
    double uni() { return ((next() >> 11) + 0.5) * (1.0 / 9007199254740992.0); }
    // a normal deviate (Box-Muller)
    float gauss() { return (float)(std::sqrt(-2.0 * std::log(uni())) * std::cos(6.283185307179586 * uni())); }
    // activations: N(0, s), one channel in 97 ten times larger (the outliers of a hidden state)
    std::vector<float> act(size_t n, float s) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = gauss() * s * (i % 97 == 13 ? 10.0f : 1.0f);
        return v;
    }
    std::vector<float> normal(size_t n, float mean, float s) {
        std::vector<float> v(n);
        for (auto& x : v) x = mean + gauss() * s;
        return v;
    }
};

static const float POISON = __uint_as_float(0xffffffffu);
static std::vector<float> poison(size_t n) { return std::vector<float>(n, POISON); }
static u64 unwritten(const std::vector<float>& v) {
    u64 n = 0;
    for (float x : v) n += __float_as_uint(x) == 0xffffffffu;
    return n;
}

static void emit(u64 bad, const std::vector<float>& a, const std::vector<float>& b) {
    u64 n = a.size() * 4;
    std::fwrite(&bad, 8, 1, stdout);
    std::fwrite(&n, 8, 1, stdout);
    std::fwrite(a.data(), 4, a.size(), stdout);
    std::fwrite(b.data(), 4, b.size(), stdout);
}

static void launch(unsigned grid, unsigned threads, const std::function<void()>& f) { hostgrid::launch_seq(grid, threads, f); }

// ---- R: the router ---------------------------------------------------------------
// h, e, T, seed. xn: T rows (stride h). Outputs [T, e] scores (mode 3: top8 rows).
static void cmd_router(u32 mode) {
    const u32 h = rdu(), e = rdu(), T = rdu(), seed = rdu();
    Rng r(seed);
    std::vector<float> w = r.normal((size_t)e * h, 0.0f, 0.02f);
    std::vector<float> xn = r.act((size_t)T * h, 1.0f);
    std::vector<float> bias = r.normal(e, 0.0f, 0.01f);
    std::vector<float> A = poison((size_t)T * e), B = poison((size_t)T * e);
    auto tree_plain = [&](std::vector<float>& out) {
        for (u32 t = 0; t < T; ++t) {
            const float* x = xn.data() + (size_t)t * h;
            float* o = out.data() + (size_t)t * e;
            launch(e, LT, [&] { gt_router(x, w.data(), o, h, e); });
        }
    };
    auto served_plain = [&](std::vector<float>& out) {
        for (u32 t = 0; t < T; ++t) {
            const float* x = xn.data() + (size_t)t * h;
            float* o = out.data() + (size_t)t * e;
            launch(e, 32, [&] { glue_router(x, w.data(), o, h, e); });
        }
    };
    if (mode == 0) {
        tree_plain(A);
        for (u32 t = 0; t < T; ++t)
            for (u32 k = 0; k < e; ++k) B[(size_t)t * e + k] = twin::router(w.data() + (size_t)k * h, xn.data() + (size_t)t * h, h);
        emit(unwritten(A), A, B);
    } else if (mode == 1) {
        tree_plain(A);
        launch(e * T, LT, [&] { gt_router_rows(xn.data(), w.data(), B.data(), h, e, T, h); });
        emit(unwritten(B), A, B);
    } else if (mode == 2) {
        served_plain(A);
        tree_plain(B);
        emit(unwritten(A) + unwritten(B), A, B);
    } else {
        // top8 of both, with the bias, k = 8, scale 2.5 (the served tie rule in glue_top8)
        std::vector<float> sa = poison((size_t)T * e), sb = poison((size_t)T * e);
        served_plain(sa);
        tree_plain(sb);
        const u32 k = 8, n = e + 2 * k + 1;
        std::vector<float> ta = poison((size_t)T * n), tb = poison((size_t)T * n);
        for (u32 t = 0; t < T; ++t) {
            launch(1, GLUE_TG, [&] { glue_top8(sa.data() + (size_t)t * e, bias.data(), ta.data() + (size_t)t * n, e, k, 2.5f); });
            launch(1, GLUE_TG, [&] { glue_top8(sb.data() + (size_t)t * e, bias.data(), tb.data() + (size_t)t * n, e, k, 2.5f); });
        }
        emit(unwritten(ta) + unwritten(tb), ta, tb);
    }
}

// ---- T: the served top8 on given scores, for the tie rule --------------------------
// e, k, rows, then rows * e scores and e biases (f32). Output A: the top8 rows; B: empty.
static void cmd_top8() {
    const u32 e = rdu(), k = rdu(), T = rdu();
    std::vector<float> s = rd<float>((size_t)T * e), bias = rd<float>(e);
    const u32 n = e + 2 * k + 1;
    std::vector<float> A = poison((size_t)T * n), B;
    for (u32 t = 0; t < T; ++t)
        launch(1, GLUE_TG, [&] { glue_top8(s.data() + (size_t)t * e, bias.data(), A.data() + (size_t)t * n, e, k, 2.5f); });
    emit(unwritten(A), A, B);
}

// ---- gate fixtures: T rows of n gates ------------------------------------------------
struct Gates {
    u32 h, rank, n, T;
    std::vector<float> xa;                   // T rows of [n h + 2 n]
    std::vector<float> msg[3];               // T rows of h each
    std::vector<float> down[3], fgt[3], gain[3];
    std::vector<float> g;                    // T rows of [n rank]
};
static Gates gates(u32 h, u32 rank, u32 n, u32 T, u32 seed) {
    Gates G{h, rank, n, T, {}, {}, {}, {}, {}, {}};
    Rng r(seed);
    const u32 xs = n * h + 2 * n;
    G.xa.resize((size_t)T * xs);
    for (u32 t = 0; t < T; ++t) {
        std::vector<float> x = r.act((size_t)n * h, 1.0f);
        for (u32 i = 0; i < n * h; ++i) G.xa[(size_t)t * xs + i] = x[i];
        for (u32 j = 0; j < n; ++j) {
            G.xa[(size_t)t * xs + n * h + 2 * j] = 0.8f + 0.4f * (float)r.uni();
            G.xa[(size_t)t * xs + n * h + 2 * j + 1] = 0.8f + 0.4f * (float)r.uni();
        }
    }
    for (u32 j = 0; j < 3; ++j) {
        G.msg[j] = r.act((size_t)T * h, 1.0f);
        G.down[j] = r.normal((size_t)rank * 2 * h, 0.0f, 0.02f);
        G.fgt[j] = r.normal((size_t)h * rank, 0.0f, 0.1f);
        G.gain[j] = r.normal((size_t)h * rank, 0.0f, 0.1f);
    }
    G.g = r.normal((size_t)T * n * rank, 0.0f, 1.0f);
    return G;
}

// D: step 1 of the gates. h, rank, n, T, seed. Output [T, n rank].
static void cmd_gate_down(u32 mode) {
    const u32 h = rdu(), rank = rdu(), n = rdu(), T = rdu(), seed = rdu();
    Gates G = gates(h, rank, n, T, seed);
    const u32 xs = n * h + 2 * n, gx = n * rank;
    std::vector<float> A = poison((size_t)T * gx), B = poison((size_t)T * gx);
    auto plain = [&](std::vector<float>& out, bool tree) {
        for (u32 t = 0; t < T; ++t) {
            const float* xa = G.xa.data() + (size_t)t * xs;
            const float* m0 = G.msg[0].data() + (size_t)t * h;
            const float* m1 = G.msg[1].data() + (size_t)t * h;
            const float* m2 = G.msg[2].data() + (size_t)t * h;
            float* o = out.data() + (size_t)t * gx;
            if (tree)
                launch(gx, LT, [&] { gt_gate_down(xa, m0, m1, m2, G.down[0].data(), G.down[1].data(), G.down[2].data(), o, h, rank, n, 0, 0.0f, 0.0f, 16); });
            else
                launch(gx, 32, [&] { glue_gate_down(xa, m0, m1, m2, G.down[0].data(), G.down[1].data(), G.down[2].data(), o, h, rank, n, 0, 0.0f, 0.0f, 16); });
        }
    };
    if (mode == 0) {
        plain(A, true);
        for (u32 t = 0; t < T; ++t)
            for (u32 s = 0; s < gx; ++s) {
                const u32 j = s / rank, rr = s % rank;
                const float* xa = G.xa.data() + (size_t)t * xs;
                B[(size_t)t * gx + s] = twin::gate_down(G.down[j].data() + (size_t)rr * 2 * h, xa + (size_t)j * h, xa[n * h + 2 * j],
                                                        G.msg[j].data() + (size_t)t * h, xa[n * h + 2 * j + 1], h);
            }
        emit(unwritten(A), A, B);
    } else if (mode == 1) {
        plain(A, true);
        launch(T * gx, LT, [&] {
            gt_gate_down_rows(G.xa.data(), G.msg[0].data(), G.msg[1].data(), G.msg[2].data(), G.down[0].data(), G.down[1].data(),
                              G.down[2].data(), B.data(), h, rank, n, 0, 0.0f, 0.0f, 16, xs, h);
        });
        emit(unwritten(B), A, B);
    } else {
        plain(A, false);
        plain(B, true);
        emit(unwritten(A) + unwritten(B), A, B);
    }
}

// A: step 2 of the gates. h, rank, n, T, seed. Output [T, n h].
static void cmd_gate_apply(u32 mode) {
    const u32 h = rdu(), rank = rdu(), n = rdu(), T = rdu(), seed = rdu();
    Gates G = gates(h, rank, n, T, seed);
    const u32 xs = n * h + 2 * n;
    std::vector<float> A = poison((size_t)T * n * h), B = poison((size_t)T * n * h);
    auto plain = [&](std::vector<float>& out, bool tree) {
        for (u32 t = 0; t < T; ++t) {
            const float* xa = G.xa.data() + (size_t)t * xs;
            const float* g = G.g.data() + (size_t)t * n * rank;
            const float* m0 = G.msg[0].data() + (size_t)t * h;
            const float* m1 = G.msg[1].data() + (size_t)t * h;
            const float* m2 = G.msg[2].data() + (size_t)t * h;
            float* o = out.data() + (size_t)t * n * h;
            if (tree)
                launch(n * ((h + 31) / 32), LT, [&] {
                    gt_gate_apply(xa, g, m0, m1, m2, G.fgt[0].data(), G.fgt[1].data(), G.fgt[2].data(), G.gain[0].data(), G.gain[1].data(),
                                  G.gain[2].data(), o, h, rank, n, 0, 0.0f, 0.0f, 16);
                });
            else
                launch(n * ((h + 15) / 16), 32, [&] {
                    glue_gate_apply(xa, g, m0, m1, m2, G.fgt[0].data(), G.fgt[1].data(), G.fgt[2].data(), G.gain[0].data(), G.gain[1].data(),
                                    G.gain[2].data(), o, h, rank, n, 0, 0.0f, 0.0f, 16);
                });
        }
    };
    if (mode == 0) {
        plain(A, true);
        for (u32 t = 0; t < T; ++t)
            for (u32 j = 0; j < n; ++j)
                for (u32 c = 0; c < h; ++c) {
                    const float* xa = G.xa.data() + (size_t)t * xs;
                    B[(size_t)t * n * h + (size_t)j * h + c] =
                        twin::gate_apply(G.fgt[j].data() + (size_t)c * rank, G.gain[j].data() + (size_t)c * rank,
                                         G.g.data() + (size_t)t * n * rank + (size_t)j * rank, rank, xa[(size_t)j * h + c],
                                         G.msg[j][(size_t)t * h + c]);
                }
        emit(unwritten(A), A, B);
    } else if (mode == 1) {
        plain(A, true);
        launch(T * n * ((h + 31) / 32), LT, [&] {
            gt_gate_apply_rows(G.xa.data(), G.g.data(), G.msg[0].data(), G.msg[1].data(), G.msg[2].data(), G.fgt[0].data(),
                               G.fgt[1].data(), G.fgt[2].data(), G.gain[0].data(), G.gain[1].data(), G.gain[2].data(), B.data(), h,
                               rank, n, 0, 0.0f, 0.0f, 16, xs, h);
        });
        emit(unwritten(B), A, B);
    } else {
        plain(A, false);
        plain(B, true);
        emit(unwritten(A) + unwritten(B), A, B);
    }
}

// ---- the block residual kernels --------------------------------------------------
struct Bar {
    u32 h, T;
    std::vector<float> states[6];  // T rows each
    std::vector<float> hin, queries, msg[3], norm[3];
};
static Bar bars(u32 h, u32 T, u32 nqueries, u32 seed) {
    Bar b;
    b.h = h;
    b.T = T;
    Rng r(seed);
    for (auto& s : b.states) s = r.act((size_t)T * h, 2.0f);
    b.hin = r.act((size_t)T * h, 2.0f);
    b.queries = r.normal((size_t)(nqueries ? nqueries : 1) * h, 0.0f, 1.0f);
    for (auto& m : b.msg) m = r.act((size_t)T * h, 1.0f);
    for (auto& w : b.norm) w = r.normal(h, 1.0f, 0.1f);
    return b;
}

static const float EPS = 1e-6f, BAR_EPS = 1e-6f;

// P: glue_pre. h, n_states, nq, has_msg (0 or 2), n_norms, T, seed.
static void cmd_pre(u32 mode) {
    const u32 h = rdu(), ns = rdu(), nq = rdu(), has_msg = rdu(), n_norms = rdu(), T = rdu(), seed = rdu();
    Bar b = bars(h, T, nq, seed);
    const u32 nout = (n_norms == 1 && has_msg == 0) ? 1 : 3;
    const u32 os = has_msg ? nout * h + 2 * nout : nout * h;
    const float inv_h = (float)(1.0 / h), scale = (float)std::pow((double)h, -0.5);
    std::vector<float> A = poison((size_t)T * os), B = poison((size_t)T * os);
    const float* d = b.hin.data();  // the gate weights the kernel never reads
    auto plain = [&](std::vector<float>& out, bool tree) {
        for (u32 t = 0; t < T; ++t) {
            const size_t o = (size_t)t * h;
            const float* S[6];
            for (int i = 0; i < 6; ++i) S[i] = b.states[i].data() + o;
            float* dst = out.data() + (size_t)t * os;
            const float* q = nq ? b.queries.data() : b.hin.data() + o;
            if (tree)
                launch(nout, LT, [&] {
                    gt_pre(b.hin.data() + o, S[0], S[1], S[2], S[3], S[4], S[5], q, b.norm[0].data(), b.norm[1].data(), b.norm[2].data(),
                           b.msg[0].data() + o, b.msg[1].data() + o, b.msg[2].data() + o, d, d, d, d, d, d, d, d, d, dst, h, ns, nq,
                           has_msg, n_norms, 0, EPS, BAR_EPS, inv_h, scale);
                });
            else
                launch(nout, GLUE_TG, [&] {
                    glue_pre(b.hin.data() + o, S[0], S[1], S[2], S[3], S[4], S[5], q, b.norm[0].data(), b.norm[1].data(), b.norm[2].data(),
                             b.msg[0].data() + o, b.msg[1].data() + o, b.msg[2].data() + o, d, d, d, d, d, d, d, d, d, dst, h, ns, nq,
                             has_msg, n_norms, 0, EPS, BAR_EPS, inv_h, scale);
                });
        }
    };
    if (mode == 0) {
        plain(A, true);
        for (u32 t = 0; t < T; ++t) {
            const size_t o = (size_t)t * h;
            for (u32 j = 0; j < nout; ++j) {
                std::vector<const float*> src;
                if (nq) {
                    for (u32 i = 0; i < ns; ++i) src.push_back(b.states[i].data() + o);
                    src.push_back(b.hin.data() + o);
                } else {
                    src.push_back(b.hin.data() + o);
                }
                const u32 qi = nq == 3 ? j : 0;
                float ix = 0, im = 0;
                const float* m = has_msg ? b.msg[j].data() + o : nullptr;
                std::vector<float> X = twin::bar(b.queries.data() + (size_t)qi * h, src, nq != 0, m, h, inv_h, BAR_EPS, EPS, scale, &ix, &im);
                float* dst = B.data() + (size_t)t * os;
                if (has_msg) {
                    for (u32 c = 0; c < h; ++c) dst[(size_t)j * h + c] = X[c];
                    dst[3 * h + 2 * j] = ix;
                    dst[3 * h + 2 * j + 1] = im;
                } else {
                    const float* w = b.norm[n_norms == 3 ? j : 0].data();
                    for (u32 c = 0; c < h; ++c) dst[(size_t)j * h + c] = (X[c] * ix) * w[c];
                }
            }
        }
        emit(unwritten(A), A, B);
    } else if (mode == 1) {
        plain(A, true);
        const float* q = nq ? b.queries.data() : b.hin.data();
        launch(nout * T, LT, [&] {
            gt_pre_rows(b.hin.data(), b.states[0].data(), b.states[1].data(), b.states[2].data(), b.states[3].data(), b.states[4].data(),
                        b.states[5].data(), q, b.norm[0].data(), b.norm[1].data(), b.norm[2].data(), b.msg[0].data(), b.msg[1].data(),
                        b.msg[2].data(), d, d, d, d, d, d, d, d, d, B.data(), h, ns, nq, has_msg, n_norms, 0, EPS, BAR_EPS, inv_h, scale,
                        nout, h, os);
        });
        emit(unwritten(B), A, B);
    } else {
        plain(A, false);
        plain(B, true);
        emit(unwritten(A) + unwritten(B), A, B);
    }
}

// M: glue_msg. h, n_states, nq, T, seed.
static void cmd_msg(u32 mode) {
    const u32 h = rdu(), ns = rdu(), nq = rdu(), T = rdu(), seed = rdu();
    Bar b = bars(h, T, nq, seed);
    const float inv_h = (float)(1.0 / h), scale = (float)std::pow((double)h, -0.5);
    std::vector<float> A = poison((size_t)T * nq * h), B = poison((size_t)T * nq * h);
    auto plain = [&](std::vector<float>& out, bool tree) {
        for (u32 t = 0; t < T; ++t) {
            const size_t o = (size_t)t * h;
            const float* S[6];
            for (int i = 0; i < 6; ++i) S[i] = b.states[i].data() + o;
            float* dst = out.data() + (size_t)t * nq * h;
            if (tree)
                launch(nq, LT, [&] { gt_msg(b.hin.data() + o, S[0], S[1], S[2], S[3], S[4], S[5], b.queries.data(), dst, h, ns, nq, 0, 0, 0, 0.0f, BAR_EPS, inv_h, scale); });
            else
                launch(nq, GLUE_TG, [&] { glue_msg(b.hin.data() + o, S[0], S[1], S[2], S[3], S[4], S[5], b.queries.data(), dst, h, ns, nq, 0, 0, 0, 0.0f, BAR_EPS, inv_h, scale); });
        }
    };
    if (mode == 0) {
        plain(A, true);
        for (u32 t = 0; t < T; ++t) {
            const size_t o = (size_t)t * h;
            for (u32 j = 0; j < nq; ++j) {
                std::vector<const float*> src;
                for (u32 i = 0; i < ns; ++i) src.push_back(b.states[i].data() + o);
                src.push_back(b.hin.data() + o);
                float ix = 0, im = 0;
                std::vector<float> X = twin::bar(b.queries.data() + (size_t)j * h, src, true, nullptr, h, inv_h, BAR_EPS, 0.0f, scale, &ix, &im);
                for (u32 c = 0; c < h; ++c) B[(size_t)t * nq * h + (size_t)j * h + c] = X[c];
            }
        }
        emit(unwritten(A), A, B);
    } else if (mode == 1) {
        plain(A, true);
        launch(nq * T, LT, [&] {
            gt_msg_rows(b.hin.data(), b.states[0].data(), b.states[1].data(), b.states[2].data(), b.states[3].data(), b.states[4].data(),
                        b.states[5].data(), b.queries.data(), B.data(), h, ns, nq, 0, 0, 0, 0.0f, BAR_EPS, inv_h, scale);
        });
        emit(unwritten(B), A, B);
    } else {
        plain(A, false);
        plain(B, true);
        emit(unwritten(A) + unwritten(B), A, B);
    }
}

// O: glue_post_attn. h, n_states, boundary, has_msg (0 or 2), k (taps), pos, T, seed.
// Output: each row's [2h] or [2h + 2] (the residual, then the MLP input or the gate's stage A).
static void cmd_post(u32 mode) {
    const u32 h = rdu(), ns = rdu(), boundary = rdu(), has_msg = rdu(), k = rdu(), pos0 = rdu(), T = rdu(), seed = rdu();
    Bar b = bars(h, T, 1, seed);
    Rng r(seed + 77);
    const u32 k1 = k - 1;
    std::vector<float> attn = r.act((size_t)T * h, 1.0f);
    std::vector<float> conv = r.normal((size_t)h * k, 0.0f, 0.3f);
    std::vector<float> ring0 = r.act((size_t)k1 * h, 1.0f);
    const float inv_h = (float)(1.0 / h), scale = (float)std::pow((double)h, -0.5), cs = 0.5f;
    const u32 os = has_msg ? 2 * h + 2 : 2 * h;
    std::vector<float> A = poison((size_t)T * os), B = poison((size_t)T * os);
    const float* d = b.hin.data();
    auto plain = [&](std::vector<float>& out, bool tree) {
        std::vector<float> ring = ring0;
        u32 pos = pos0;
        for (u32 t = 0; t < T; ++t) {
            const size_t o = (size_t)t * h;
            const float* S[6];
            for (int i = 0; i < 6; ++i) S[i] = b.states[i].data() + o;
            float* dst = out.data() + (size_t)t * os;
            if (tree)
                launch(1, LT, [&] {
                    gt_post_attn(attn.data() + o, ring.data(), conv.data(), b.hin.data() + o, S[0], S[1], S[2], S[3], S[4], S[5],
                                 b.queries.data(), b.msg[0].data() + o, d, d, d, b.norm[0].data(), d, dst, h, ns, boundary, has_msg, 0, 0, k,
                                 pos, EPS, BAR_EPS, inv_h, scale, cs);
                });
            else
                launch(1, GLUE_TG, [&] {
                    glue_post_attn(attn.data() + o, ring.data(), conv.data(), b.hin.data() + o, S[0], S[1], S[2], S[3], S[4], S[5],
                                   b.queries.data(), b.msg[0].data() + o, d, d, d, b.norm[0].data(), d, dst, h, ns, boundary, has_msg, 0, 0,
                                   k, pos, EPS, BAR_EPS, inv_h, scale, cs);
                });
            pos = (pos + 1) % k1;
        }
    };
    if (mode == 0) {
        plain(A, true);
        // The twin: the served convolution (exact operations, its own text in ink_glue.cu), then twin::bar.
        std::vector<float> ring = ring0;
        u32 pos = pos0;
        for (u32 t = 0; t < T; ++t) {
            const size_t o = (size_t)t * h;
            float* dst = B.data() + (size_t)t * os;
            for (u32 c = 0; c < h; ++c) {
                float v = conv_ring(ring.data(), conv.data(), attn[o + c], c, h, k, pos, cs);
                dst[c] = boundary ? v : b.hin[o + c] + v;
            }
            std::vector<const float*> src;
            for (u32 i = 0; i < ns; ++i) src.push_back(b.states[i].data() + o);
            if (boundary) src.push_back(b.hin.data() + o);
            src.push_back(dst);
            float ix = 0, im = 0;
            std::vector<float> X = twin::bar(b.queries.data(), src, true, has_msg ? b.msg[0].data() + o : nullptr, h, inv_h, BAR_EPS, EPS,
                                             scale, &ix, &im);
            if (has_msg) {
                for (u32 c = 0; c < h; ++c) dst[h + c] = X[c];
                dst[2 * h] = ix;
                dst[2 * h + 1] = im;
            } else {
                for (u32 c = 0; c < h; ++c) dst[h + c] = (X[c] * ix) * b.norm[0][c];
            }
            pos = (pos + 1) % k1;
        }
        emit(unwritten(A), A, B);
    } else if (mode == 1) {
        plain(A, true);
        launch(T, LT, [&] {
            gt_post_attn_rows(attn.data(), ring0.data(), conv.data(), b.hin.data(), b.states[0].data(), b.states[1].data(),
                              b.states[2].data(), b.states[3].data(), b.states[4].data(), b.states[5].data(), b.queries.data(),
                              b.msg[0].data(), d, d, d, b.norm[0].data(), d, B.data(), h, ns, boundary, has_msg, 0, 0, k, pos0, EPS,
                              BAR_EPS, inv_h, scale, cs, h, os);
        });
        emit(unwritten(B), A, B);
    } else {
        plain(A, false);
        plain(B, true);
        emit(unwritten(A) + unwritten(B), A, B);
    }
}

int main() {
    const u32 tag = rdu();
    if (tag == 'T') {
        cmd_top8();
        return 0;
    }
    const u32 mode = rdu();
    switch (tag) {
        case 'R': cmd_router(mode); break;
        case 'D': cmd_gate_down(mode); break;
        case 'A': cmd_gate_apply(mode); break;
        case 'P': cmd_pre(mode); break;
        case 'M': cmd_msg(mode); break;
        case 'O': cmd_post(mode); break;
        default: std::fprintf(stderr, "host_ink_liaison: unknown command %u\n", tag); return 2;
    }
    return 0;
}
