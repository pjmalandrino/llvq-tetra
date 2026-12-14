// The scalar twin of `llvq-llm/kernels/ink_glue_tree.cu`: its reduction
// contract (the file's header) written as plain loops over the thread, warp
// and slot indices, with no block, no warp and no shuffle. It shares no line
// with the kernels: `host_ink_liaison.cpp` runs both on the same inputs and
// `tests/ink_liaison_matches_twin.rs` requires the same bytes.
//
// What the twin and the kernels share: the host's `expf`, `tanhf` and
// `std::sqrt`, and `std::fma` for `__fmaf_rn`. So equality proves the order
// of the operations and the indexing, not the card's transcendentals.

#ifndef LLVQ_TWIN_GLUE_TREE_H
#define LLVQ_TWIN_GLUE_TREE_H

#include <cmath>
#include <vector>

namespace twin {

constexpr unsigned kThreads = 256;
constexpr unsigned kWarps = kThreads / 32;

// The butterfly of 32 values, as every lane ends with it: at offset o the
// value of lane l becomes v[l] + v[l + o] for l < o (lanes l >= o hold the
// same sum, the addition commutes).
inline float tree32(float* v) {
    for (unsigned o = 16; o > 0; o >>= 1)
        for (unsigned l = 0; l < o; ++l) v[l] = v[l] + v[l + o];
    return v[0];
}

// Steps 2 and 3: kThreads partials, warp trees, then the 32 slots.
inline float block(const std::vector<float>& part) {
    float slots[32] = {};
    for (unsigned w = 0; w < kWarps; ++w) {
        float v[32];
        for (unsigned l = 0; l < 32; ++l) v[l] = part[32 * w + l];
        slots[w] = tree32(v);
    }
    return tree32(slots);
}

// Step 1 for a dot product x . y over n terms, then the block.
inline float dot(const float* x, const float* y, unsigned n) {
    std::vector<float> part(kThreads, 0.0f);
    for (unsigned p = 0; p < kThreads; ++p) {
        float a = 0.0f;
        for (unsigned c = p; c < n; c += kThreads) a = std::fma(x[c], y[c], a);
        part[p] = a;
    }
    return block(part);
}

inline float inv_rms(float ss, float inv_n, float eps) {
    float ms = ss * inv_n;
    ms = ms + eps;
    return 1.0f / std::sqrt(ms);
}

inline float router(const float* row, const float* xn, unsigned h) {
    float s = dot(row, xn, h);
    float z = std::exp(-s) + 1.0f;
    return 1.0f / z;
}

// g = down_row . [X * ix, m * im]: one accumulator a thread, the X half first.
inline float gate_down(const float* row, const float* X, float ix, const float* m, float im, unsigned h) {
    std::vector<float> part(kThreads, 0.0f);
    for (unsigned p = 0; p < kThreads; ++p) {
        float a = 0.0f;
        for (unsigned c = p; c < h; c += kThreads) a = std::fma(row[c], X[c] * ix, a);
        for (unsigned c = p; c < h; c += kThreads) a = std::fma(row[h + c], m[c] * im, a);
        part[p] = a;
    }
    return block(part);
}

// One channel's rank sum over eight sub-lanes, then their butterfly (4, 2, 1).
inline float rank8(const float* wr, const float* G, unsigned rank) {
    float s[8];
    for (unsigned sub = 0; sub < 8; ++sub) {
        float a = 0.0f;
        for (unsigned b = 0; b < rank; b += 32)
            for (unsigned q = 0; q < 4; ++q) a = std::fma(wr[b + 4 * sub + q], G[b + 4 * sub + q], a);
        s[sub] = a;
    }
    for (unsigned o = 4; o > 0; o >>= 1)
        for (unsigned l = 0; l < o; ++l) s[l] = s[l] + s[l + o];
    return s[0];
}

inline float gate_apply(const float* fr, const float* gr, const float* G, unsigned rank, float x, float m) {
    float f = std::tanh(rank8(fr, G, rank));
    float g = std::tanh(rank8(gr, G, rank));
    float keep = 1.0f - f;
    float p = keep * x;
    float q = g * m;
    return p + q;
}

// The block residual of query q over the sources, then 1 / rms(X) (eps) and
// 1 / rms(msg) when msg is given. Returns X; ix, im through the pointers.
inline std::vector<float> bar(const float* q, const std::vector<const float*>& src, bool attn, const float* msg,
                              unsigned h, float inv_h, float bar_eps, float eps, float scale, float* ix, float* im) {
    const unsigned n = (unsigned)src.size();
    std::vector<float> a(n, 0.0f);
    if (attn) {
        std::vector<float> ss(n), dt(n), w(n);
        for (unsigned i = 0; i < n; ++i) {
            ss[i] = dot(src[i], src[i], h);
            dt[i] = dot(q, src[i], h);
        }
        if (msg) *im = inv_rms(dot(msg, msg, h), inv_h, eps);
        float mx = 0.0f;
        for (unsigned i = 0; i < n; ++i) {
            a[i] = inv_rms(ss[i], inv_h, bar_eps);
            w[i] = (dt[i] * a[i]) * scale;
            mx = i == 0 ? w[i] : std::fmax(mx, w[i]);
        }
        float z = 0.0f;
        for (unsigned i = 0; i < n; ++i) {
            w[i] = std::exp(w[i] - mx);
            z = z + w[i];
        }
        for (unsigned i = 0; i < n; ++i) a[i] = (w[i] / z) * a[i];
    } else if (msg) {
        *im = inv_rms(dot(msg, msg, h), inv_h, eps);
    }
    std::vector<float> X(h);
    for (unsigned c = 0; c < h; ++c) {
        if (attn) {
            float x = 0.0f;
            for (unsigned i = 0; i < n; ++i) x = std::fma(a[i], src[i][c], x);
            X[c] = x;
        } else {
            X[c] = src[0][c];
        }
    }
    *ix = inv_rms(dot(X.data(), X.data(), h), inv_h, eps);
    return X;
}

}  // namespace twin

#endif  // LLVQ_TWIN_GLUE_TREE_H
