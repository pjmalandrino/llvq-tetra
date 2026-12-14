// ink_commit: the commit of a rows pass of Inkling 2 Mini in one launch (lead C,
// 2026-12-13), a unit of its own (`inkling::commit_cuda`): no served unit changes.
//
// A rows pass leaves four convolution rings a visit unmoved; the served commit
// moves each past the n rows kept with one launch a ring (`ad_kv_commit`,
// `ink_attn_rows.cu`; `glue_ring_commit`, `ink_glue_rows.cu`): 192 launches a
// pass of 48 visits. Each is the same copy, here run for every ring of a
// table at once: logical row j of the new ring is S[n + j], where S is the
// ring in logical order (k1 rows from pos), then the pass's rows, row t at
// t * stride + off of its source. One thread a channel reads its k1 values,
// then writes them, as each served launch does. The rings of a table are
// distinct and none is a source (`inkling::commit_table` refuses otherwise),
// so the copies do not see each other: the rings end with the bits the 192
// launches leave. Replayed on the host against those launches by
// `llvq-cuda/tests/ink_commit_matches_served.rs`.
//
// The table: COMMIT_WORDS words a copy, the ring's address (low, high), the
// source's address (low, high), then c, k1, pos, n, stride, off. Grid:
// entries * bpe blocks of blockDim threads, block b on copy b / bpe.

#define COMMIT_WORDS 10u
#define COMMIT_K1_MAX 16u

extern "C" __global__ void ink_ring_commit(const unsigned int* table, unsigned int entries, unsigned int bpe)
{
    const unsigned int d = blockIdx.x / bpe;
    if (d >= entries) { return; }
    const unsigned int* e = table + (unsigned long long)d * COMMIT_WORDS;
    const unsigned int c = e[4];
    const unsigned int ch = (blockIdx.x % bpe) * blockDim.x + threadIdx.x;
    if (ch >= c) { return; }
    float* ring = reinterpret_cast<float*>(((unsigned long long)e[1] << 32) | (unsigned long long)e[0]);
    const float* src = reinterpret_cast<const float*>(((unsigned long long)e[3] << 32) | (unsigned long long)e[2]);
    const unsigned int k1 = e[5];
    const unsigned int pos = e[6];
    const unsigned int n = e[7];
    const unsigned int stride = e[8];
    const unsigned int off = e[9];
    float v[COMMIT_K1_MAX];
    for (unsigned int j = 0; j < k1; j++) {
        const unsigned int s = n + j;
        v[j] = s < k1 ? ring[(unsigned long long)((pos + s) % k1) * c + ch]
                      : src[(unsigned long long)(s - k1) * stride + off + ch];
    }
    for (unsigned int j = 0; j < k1; j++) { ring[(unsigned long long)j * c + ch] = v[j]; }
}
