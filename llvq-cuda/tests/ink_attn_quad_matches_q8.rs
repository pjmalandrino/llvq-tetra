//! The lever `attn_quad` of Inkling 2 Mini on the Mac (`docs/plan-noyau-attention-2026-12-13.md`): the
//! four-rows-a-warp int8 attention kernels (`llvq-llm/kernels/ink_attn_quad.cu`) write the bytes today's int8
//! kernels write, on the same inputs: `ad_products_q8q` those of `ad_products_q8`, `ad_out_q8q` those of
//! `ad_out_q8` (the plain step), `ad_products_rows_q8q` those of `ad_products_rows_q8w` and `ad_out_rows_q8q` those
//! of `ad_out_rows_q8w` (the rows of a pass, every row count 1 to 8). Both sides are also checked against a replay
//! written here in Rust from the stated order (lane l takes the 16-weight chunks l, l + 32, ...; each weight
//! fma(s, q, b); one fma chain; then the butterfly of `wsum`), so a fault shared by both kernels still turns red.
//!
//! `tests/host_ink_attn_quad.cpp` runs both sides on the CPU through `tests/host_grid.h` (32-lane warps, real
//! shuffles, `-ffp-contract=off`). The cases hold the model's widths (2,304 and 3,072), weight rows not a multiple of
//! four or sixteen, warps whose four rows straddle the query/key/value boundary, a tail chunk, lanes with no chunk,
//! an input off 16 bytes (the four-byte path), groups at codes 0 and 255, and groups with no grade (scale 1, codes 0:
//! the bias alone). A row length not a multiple of 64 does not exist in this format (`attn_q8::pack` refuses it).
//! What it does not establish: what NVRTC contracts, the card's `cvt.f32.f16`, timing. Every mutant is applied to a
//! copy with an exactly-once count (`common::mutant_tree`) and must turn a case red.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;

mod common;
use common::repo;

/// The model's hidden width and `wo` input width.
const H: u32 = 2304;
const DIN: u32 = 3072;

fn build(root: &Path, tag: &str) -> PathBuf {
    let args = common::strings(&[
        "-std=c++17",
        "-O2",
        "-ffp-contract=off",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-Wno-unused-parameter",
        "-Wno-unused-function",
        "-Wno-unused-variable",
    ]);
    common::compile_ok(root, &args, &root.join("llvq-cuda/tests/host_ink_attn_quad.cpp"), &format!("host_ink_attn_quad.cpp ({tag})"))
}

fn served() -> &'static Path {
    static B: OnceLock<PathBuf> = OnceLock::new();
    B.get_or_init(|| build(&repo(), "repository"))
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 11
    }
    fn unit(&mut self) -> f64 {
        self.next() as f64 / (1u64 << 53) as f64
    }
}

/// A matrix in int8 g64: codes over the full byte range, one binary16 (scale, bias) pair a group of 64. Scales of
/// 2^-14 to 2^-5 with a few subnormal ones; biases of either sign; and the corners: a group with no grade (scale 1,
/// codes 0), a group at code 255 throughout, a group at code 0 throughout.
struct Q8 {
    cols: usize,
    codes: Vec<u8>,
    pairs: Vec<u32>,
}

const F16_ONE: u16 = 0x3c00;

impl Q8 {
    fn random(rows: u32, cols: u32, seed: u64) -> Self {
        let mut r = Rng(seed);
        let (rows, cols) = (rows as usize, cols as usize);
        let mut codes: Vec<u8> = (0..rows * cols).map(|_| (r.next() & 0xff) as u8).collect();
        let mut pairs = Vec::with_capacity(rows * cols / 64);
        for g in 0..rows * cols / 64 {
            let mut s: u16 = if r.next().is_multiple_of(13) { 1 + (r.next() % 1000) as u16 } else { (((1 + r.next() % 10) << 10) | (r.next() % 1024)) as u16 };
            let b: u16 = (((r.next() & 1) << 15) | ((1 + r.next() % 9) << 10) | (r.next() % 1024)) as u16;
            let group = &mut codes[g * 64..(g + 1) * 64];
            match g % 7 {
                3 => {
                    s = F16_ONE;
                    group.fill(0);
                }
                4 => group.fill(255),
                5 => group.fill(0),
                _ => {}
            }
            pairs.push(s as u32 | (b as u32) << 16);
        }
        Q8 { cols, codes, pairs }
    }

    fn bytes(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.codes);
        u32s(&self.pairs, out);
    }

    /// Row r as the kernels form each weight: fma(s, q, b), s and b widened from binary16.
    fn row(&self, r: usize) -> Vec<f32> {
        (0..self.cols)
            .map(|c| {
                let p = self.pairs[(r * self.cols + c) / 64];
                let s = llvq_artifact::f16_to_f32(p as u16);
                let b = llvq_artifact::f16_to_f32((p >> 16) as u16);
                s.mul_add(self.codes[r * self.cols + c] as f32, b)
            })
            .collect()
    }
}

fn floats(n: usize, seed: u64, map: impl Fn(f64) -> f64) -> Vec<f32> {
    let mut r = Rng(seed);
    (0..n).map(|i| map((r.unit() - 0.5) * if i % 61 == 0 { 40.0 } else { 2.0 }) as f32).collect()
}

fn f32s(v: &[f32], out: &mut Vec<u8>) {
    for x in v {
        out.extend(x.to_le_bytes());
    }
}

fn u32s(v: &[u32], out: &mut Vec<u8>) {
    for x in v {
        out.extend(x.to_le_bytes());
    }
}

/// The stated order: lane l takes chunks l, l + 32, ... of 16 weights, one fma chain; then `wsum`'s butterfly over
/// xor 16, 8, 4, 2, 1.
fn replay_row(w: &[f32], x: &[f32]) -> u32 {
    let n16 = w.len() / 16;
    let mut v = [0f32; 32];
    for (l, acc) in v.iter_mut().enumerate() {
        let mut i = l;
        while i < n16 {
            for j in 16 * i..16 * i + 16 {
                *acc = w[j].mul_add(x[j], *acc);
            }
            i += 32;
        }
    }
    for o in [16usize, 8, 4, 2, 1] {
        let prev = v;
        for l in 0..32 {
            v[l] = prev[l] + prev[l ^ o];
        }
    }
    v[0].to_bits()
}

struct Case {
    name: String,
    cmd: Vec<u8>,
    /// The replay's bits, `t * rows` words, row t's at `t * rows`.
    want: Vec<u32>,
}

/// Which input weight row r reads: 0 query, 1 key, 2 value.
fn input_of(r: u32, q_rows: u32, k_rows: u32) -> usize {
    if r < q_rows {
        0
    } else if r < q_rows + k_rows {
        1
    } else {
        2
    }
}

/// The plain products, the inputs read from element `xoff` of their buffers.
fn products(h: u32, rows: u32, q_rows: u32, k_rows: u32, xoff: u32, seed: u64) -> Case {
    let q = Q8::random(rows, h, seed);
    let xs: Vec<Vec<f32>> = (0..3).map(|k| floats(h as usize, seed + 1 + k, |v| v)).collect();
    let mut cmd = vec![b'P'];
    u32s(&[h, rows, q_rows, k_rows, xoff], &mut cmd);
    for x in &xs {
        f32s(&vec![0.0; xoff as usize], &mut cmd);
        f32s(x, &mut cmd);
    }
    q.bytes(&mut cmd);
    let want = (0..rows).map(|r| replay_row(&q.row(r as usize), &xs[input_of(r, q_rows, k_rows)])).collect();
    Case { name: format!("products h {h} rows {rows} q {q_rows} k {k_rows} xoff {xoff}"), cmd, want }
}

/// The plain output projection: the gate product formed first, one rounding.
fn out(din: u32, rows: u32, seed: u64) -> Case {
    let q = Q8::random(rows, din, seed);
    let av = floats(din as usize, seed + 1, |v| v);
    let gate = floats(din as usize, seed + 2, |v| 1.0 / (1.0 + (-v).exp()));
    let mut cmd = vec![b'O'];
    u32s(&[din, rows], &mut cmd);
    f32s(&av, &mut cmd);
    f32s(&gate, &mut cmd);
    q.bytes(&mut cmd);
    let x: Vec<f32> = av.iter().zip(&gate).map(|(a, g)| a * g).collect();
    let want = (0..rows).map(|r| replay_row(&q.row(r as usize), &x)).collect();
    Case { name: format!("out din {din} rows {rows}"), cmd, want }
}

/// `t` rows of products, three inputs a row (`nout` 3) or one (`nout` 1).
fn products_rows(h: u32, rows: u32, q_rows: u32, k_rows: u32, t: u32, nout: u32, seed: u64) -> Case {
    let q = Q8::random(rows, h, seed);
    let (xk, xv) = if nout == 3 { (h, 2 * h) } else { (0, 0) };
    let stride = nout * h;
    let x = floats((t * stride) as usize, seed + 1, |v| v);
    let mut cmd = vec![b'p'];
    u32s(&[h, rows, q_rows, k_rows, t, stride, xk, xv], &mut cmd);
    f32s(&x, &mut cmd);
    q.bytes(&mut cmd);
    let mut want = vec![];
    for tt in 0..t as usize {
        for r in 0..rows {
            let off = [0, xk, xv][input_of(r, q_rows, k_rows)] as usize + tt * stride as usize;
            want.push(replay_row(&q.row(r as usize), &x[off..off + h as usize]));
        }
    }
    Case { name: format!("products rows h {h} rows {rows} q {q_rows} k {k_rows} t {t} nout {nout}"), cmd, want }
}

/// `t` rows of the output projection, the attention outputs and the gates at their own strides.
fn out_rows(din: u32, rows: u32, t: u32, av_stride: u32, g_stride: u32, seed: u64) -> Case {
    let q = Q8::random(rows, din, seed);
    let av = floats((t * av_stride) as usize, seed + 1, |v| v);
    let gate = floats((t * g_stride) as usize, seed + 2, |v| 1.0 / (1.0 + (-v).exp()));
    let mut cmd = vec![b'o'];
    u32s(&[din, rows, t, av_stride, g_stride], &mut cmd);
    f32s(&av, &mut cmd);
    f32s(&gate, &mut cmd);
    q.bytes(&mut cmd);
    let mut want = vec![];
    for tt in 0..t as usize {
        let x: Vec<f32> = (0..din as usize).map(|c| av[tt * av_stride as usize + c] * gate[tt * g_stride as usize + c]).collect();
        for r in 0..rows {
            want.push(replay_row(&q.row(r as usize), &x));
        }
    }
    Case { name: format!("out rows din {din} rows {rows} t {t} strides {av_stride} {g_stride}"), cmd, want }
}

/// (poisoned quad words, poisoned today words, quad output, today's output)
type Outs = (u64, u64, Vec<u32>, Vec<u32>);

fn run(bin: &Path, cmd: &[u8]) -> Result<Outs, String> {
    let mut child = Command::new(bin).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    let _ = child.stdin.take().unwrap().write_all(cmd);
    let o = child.wait_with_output().unwrap();
    if !o.status.success() {
        return Err(format!("{} failed ({}): {}", bin.display(), o.status, String::from_utf8_lossy(&o.stderr)));
    }
    let b = o.stdout;
    if b.len() < 16 || !(b.len() - 16).is_multiple_of(8) {
        return Err(format!("{} wrote {} bytes", bin.display(), b.len()));
    }
    let a = u64::from_le_bytes(b[0..8].try_into().unwrap());
    let c = u64::from_le_bytes(b[8..16].try_into().unwrap());
    let w: Vec<u32> = b[16..].chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let half = w.len() / 2;
    Ok((a, c, w[..half].to_vec(), w[half..].to_vec()))
}

fn first_diff(a: &[u32], b: &[u32]) -> Option<usize> {
    (0..a.len().min(b.len())).find(|&i| a[i] != b[i]).or(if a.len() != b.len() { Some(a.len().min(b.len())) } else { None })
}

fn check(c: &Case) {
    let (a, b, quad, today) = run(served(), &c.cmd).unwrap_or_else(|e| panic!("{}: {e}", c.name));
    assert_eq!(b, 0, "{}: {b} words of today's output never written", c.name);
    assert_eq!(a, 0, "{}: {a} words of the quad output never written", c.name);
    assert_eq!(today.len(), c.want.len(), "{}: output length", c.name);
    if let Some(i) = first_diff(&today, &c.want) {
        panic!("{}: today's kernel leaves the stated order at word {i}: {:e} against {:e}", c.name, f32::from_bits(today[i]), f32::from_bits(c.want[i]));
    }
    if let Some(i) = first_diff(&quad, &today) {
        panic!("{}: the quad kernel differs from today's at word {i}: {:e} against {:e}", c.name, f32::from_bits(quad[i]), f32::from_bits(today[i]));
    }
}

fn killed(bin: &Path, c: &Case) -> bool {
    match run(bin, &c.cmd) {
        Err(_) => true,
        Ok((a, _, quad, _)) => a != 0 || quad != c.want,
    }
}

fn plain_product_cases() -> Vec<Case> {
    vec![
        // the model's width, 144 chunks: lanes 0-15 take a fifth; 37 rows (9 warps, the last with one row); the
        // boundaries at 13 and 22 inside warps (rows 12-15 and 20-23 straddle)
        products(H, 37, 13, 9, 0, 11),
        // the same off 16 bytes: the four-byte path
        products(H, 37, 13, 9, 1, 12),
        // 132 chunks: lanes 0-3 take the tail chunk; 19 rows; the boundaries at 5 and 12
        products(64 * 33, 19, 5, 7, 0, 13),
        // 4 chunks: lanes 4-31 hold nothing; 6 rows across all three inputs in two warps; off by 3 floats
        products(64, 6, 2, 1, 3, 14),
        // 64 rows, the boundaries on warp edges
        products(H, 64, 32, 16, 0, 15),
    ]
}

fn plain_out_cases() -> Vec<Case> {
    vec![
        // the model's wo: 192 chunks, six a lane; 24 rows
        out(DIN, 24, 21),
        // 68 chunks: lanes 0-3 take a tail chunk; 13 rows, the last warp with one
        out(1088, 13, 22),
        // the hidden width as input, 18 rows
        out(H, 18, 23),
        // 4 chunks, 5 rows
        out(64, 5, 24),
    ]
}

fn rows_product_cases() -> Vec<Case> {
    let mut v = vec![];
    for (t, seed) in [(1u32, 31u64), (2, 32), (3, 33), (4, 34), (5, 35), (8, 36)] {
        v.push(products_rows(H, 37, 13, 9, t, 3, seed));
    }
    v.push(products_rows(64 * 33, 19, 5, 7, 3, 1, 37));
    v.push(products_rows(64 * 33, 19, 5, 7, 7, 3, 38));
    v.push(products_rows(64, 6, 2, 1, 8, 3, 39));
    v
}

fn rows_out_cases() -> Vec<Case> {
    let mut v = vec![];
    for (t, seed) in [(1u32, 41u64), (2, 42), (4, 43), (6, 44), (8, 45)] {
        v.push(out_rows(DIN, 24, t, DIN + 64, DIN + 192, seed));
    }
    v.push(out_rows(1088, 13, 5, 1088, 1100, 46));
    v.push(out_rows(64, 5, 8, 64, 64, 47));
    v
}

#[test]
fn the_quad_products_are_todays_bit_for_bit() {
    for c in plain_product_cases() {
        check(&c);
    }
}

#[test]
fn the_quad_out_is_todays_bit_for_bit() {
    for c in plain_out_cases() {
        check(&c);
    }
}

#[test]
fn the_quad_rows_products_are_todays_bit_for_bit() {
    for c in rows_product_cases() {
        check(&c);
    }
}

#[test]
fn the_quad_rows_out_is_todays_bit_for_bit() {
    for c in rows_out_cases() {
        check(&c);
    }
}

/// The generator writes the corners the cases claim.
#[test]
fn the_generator_hits_the_corners() {
    let q = Q8::random(10, H, 1);
    assert!(q.pairs.iter().any(|&p| p as u16 == F16_ONE), "no group without a grade");
    assert!(q.pairs.iter().any(|&p| (p as u16) & 0x7c00 == 0 && p as u16 != 0), "no subnormal scale");
    assert!(q.codes.chunks(64).any(|g| g.iter().all(|&c| c == 255)), "no group at 255");
    assert!(q.codes.chunks(64).any(|g| g.iter().all(|&c| c == 0)), "no group at 0");
}

const Q: &str = "llvq-llm/kernels/ink_attn_quad.cu";

/// A mutant's tag, its edits (file, text, replacement) and the cases that must turn red.
type Mutant = (&'static str, Vec<(&'static str, &'static str, &'static str)>, Vec<Case>);

#[test]
#[cfg_attr(debug_assertions, ignore)]
fn every_quad_guarantee_has_a_killed_mutant() {
    let pp = || vec![products(H, 37, 13, 9, 0, 11), products(H, 37, 13, 9, 1, 12)];
    let po = || vec![out(DIN, 24, 21), out(1088, 13, 22)];
    let rp = || vec![products_rows(H, 37, 13, 9, 4, 3, 34), products_rows(64 * 33, 19, 5, 7, 7, 3, 38)];
    let ro = || vec![out_rows(DIN, 24, 4, DIN + 64, DIN + 192, 43), out_rows(1088, 13, 5, 1088, 1100, 46)];
    let mutants: Vec<Mutant> = vec![
        // the warps' rows overlap by half: the last rows of the grid never written (an overlap by one row still
        // covers 3n + 1 rows, every case here, so it is not this mutant)
        ("r0_stride", vec![(Q, "(threadIdx.x >> 5)) * QUAD_R;", "(threadIdx.x >> 5)) * (QUAD_R / 2u);")], pp()),
        ("r0_stride_rows", vec![(Q, "(threadIdx.x >> 5)) * QUAD_R;", "(threadIdx.x >> 5)) * (QUAD_R / 2u);")], ro()),
        // the pair of the next chunk's group
        ("group", vec![(Q, "p[a] = pr[a][i >> 2];", "p[a] = pr[a][(i + 1u) >> 2];")], po()),
        // the first row's codes for every row of the warp
        ("row_codes", vec![(Q, "w[a] = wr[a][i];", "w[a] = wr[0][i];")], rp()),
        // a warp that straddles an input boundary reads one input for its four rows
        ("straddle", vec![(Q, "const bool same = xr[0] == xr[nr - 1u];", "const bool same = true;")], pp()),
        ("straddle_rows", vec![(Q, "const bool same = xo[0] == xo[nr - 1u];", "const bool same = true;")], rp()),
        // the key rows read the value input
        ("select", vec![(Q, "(r < q_rows + k_rows ? xk : xv)", "(r <= q_rows + k_rows ? xk : xv)")], pp()),
        ("select_rows", vec![(Q, "(r < q_rows + k_rows ? xk_off : xv_off)", "(r <= q_rows + k_rows ? xk_off : xv_off)")], rp()),
        // the four-byte path reads the neighbour: only an input off 16 bytes takes it
        ("scalar_path", vec![(Q, "for (u32 u = 0; u < 16u; u++) { x[u] = p[u]; }", "for (u32 u = 0; u < 16u; u++) { x[u] = p[u ^ 1u]; }")], vec![products(H, 37, 13, 9, 1, 12)]),
        // lanes 0 and 1 of the plain products trade their chunks: the same values in another sum. The butterfly of
        // `wsum` undoes any translation of the lanes modulo 32 (an exclusive-or, a rotation): at each level it pairs
        // residues 2^k apart modulo 2^(k+1), which a translation keeps; this swap is not one
        ("lane", vec![(Q, "== 0ull); }\n    float acc[QUAD_R];\n#pragma unroll\n    for (u32 a = 0; a < QUAD_R; a++) { acc[a] = 0.0f; }\n    for (u32 i = lane;", "== 0ull); }\n    float acc[QUAD_R];\n#pragma unroll\n    for (u32 a = 0; a < QUAD_R; a++) { acc[a] = 0.0f; }\n    for (u32 i = (lane < 2u ? lane ^ 1u : lane);")], pp()),
        // the gate left out of the output projection
        ("gate", vec![(Q, "XQ[c] = __fmul_rn(av[c], gate[c]);", "XQ[c] = av[c];")], po()),
        // the staged input read before every thread wrote it
        ("barrier", vec![(Q, "    __syncthreads();\n", "")], po()),
        // row t reads row t / 2's activations
        ("rows_t", vec![(Q, "x + (unsigned long long)t * x_stride + 16u * i", "x + (unsigned long long)(t / 2u) * x_stride + 16u * i")], rp()),
        // the output projection of a pass: every row t added into row 0's chain
        ("chain_t", vec![(Q, "x16_load(xg + (unsigned long long)t * din + 16u * i, xs);\n#pragma unroll\n                for (u32 a = 0; a < QUAD_R; a++) { acc[a][t] = q8_dot16(w[a], p[a], xs, acc[a][t]); }", "x16_load(xg + (unsigned long long)t * din + 16u * i, xs);\n#pragma unroll\n                for (u32 a = 0; a < QUAD_R; a++) { acc[a][t] = q8_dot16(w[a], p[a], xs, acc[a][0]); }")], ro()),
    ];
    let mut survivors = vec![];
    for (tag, edits, cases) in &mutants {
        let tree = common::mutant_tree("inkattnquad", tag, edits);
        let bin = build(tree.path(), tag);
        if !cases.iter().any(|c| killed(&bin, c)) {
            survivors.push(*tag);
        }
    }
    assert!(survivors.is_empty(), "mutants survived: {survivors:?} of {}", mutants.len());
}
