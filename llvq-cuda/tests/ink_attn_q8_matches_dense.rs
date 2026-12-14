//! Lever L1 of `docs/mesures/inkling-150-etude-2026-12-11.txt` on the Mac:
//! the int8 attention kernels of Inkling 2 Mini (`llvq-llm/kernels/ink_attn_q8.cu`)
//! compute the dense reconstruction the Mac reading of 2026-12-11 scored.
//!
//! `tests/host_ink_attn_q8.cpp` runs the three kernels on the CPU through
//! `tests/host_grid.h` (32-lane warps, real shuffles, `-ffp-contract=off`).
//! The weights are decoded here by `llvq_artifact::RawTensor::to_f32`, the
//! decoder of `Inkling::round_attention_q8` and of `ops/inkling/attn_q8.py`'s
//! rule, so the reference is the Mac's matrix itself. Three claims:
//!
//!   1. `ad_widen_q8` writes the decoded values bit for bit: what a prompt of
//!      several rows reads is the Mac's matrix.
//!   2. `ad_products_q8` and `ad_out_q8` equal, bit for bit, the dot of the
//!      decoded values with the activation in the kernel's stated order (lane
//!      l takes chunks l, l + 32, ... of 16 weights, an fma chain, then the
//!      butterfly of `wsum`), replayed here in Rust. So every weight the
//!      kernel multiplies is the Mac's value, and the kernel's only freedom is
//!      the order of the sum.
//!   3. That order is within the textbook bound of the exact dot:
//!      |out - sum(w x)| <= gamma_n sum|w x|, gamma_n = n u / (1 - n u),
//!      u = 2^-24, n the row length. The Mac's path (candle's GEMM over the
//!      same decoded values) obeys the same bound whatever its order, so the
//!      kernel and the Mac's dense reconstruction differ by at most
//!      2 gamma_n sum|w x| a row: the tolerance this test states. It also
//!      prints the largest ratio |error| / sum|w x| it saw, far below.
//!
//! What it does not establish: what NVRTC contracts, the card's `cvt.f32.f16`
//! (the host widening is the exact software one), timing. Every kernel family
//! has mutants here, applied to a copy with an exactly-once count
//! (`common::mutant_tree`), each of which must turn a command red.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;

use llvq_artifact::{QuantData, RawData, RawTensor};

mod common;
use common::repo;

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
    common::compile_ok(root, &args, &root.join("llvq-cuda/tests/host_ink_attn_q8.cpp"), &format!("host_ink_attn_q8.cpp ({tag})"))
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

fn f16_bits(x: f32) -> u16 {
    // round to nearest even through f64 is exact for the values used here:
    // the scales and biases are built from f16 grids below.
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let a = x.abs();
    if a == 0.0 {
        return sign;
    }
    // smallest subnormal 2^-24
    let e = a.log2().floor() as i32;
    if e < -14 {
        let m = (a as f64 / 2f64.powi(-24)).round() as u16;
        return sign | m;
    }
    let m = ((a as f64 / 2f64.powi(e) - 1.0) * 1024.0).round() as u32;
    let (e, m) = if m == 1024 { (e + 1, 0) } else { (e, m) };
    sign | (((e + 15) as u16) << 10) | m as u16
}

/// A matrix in int8 g64 as the attention rows look after `pack`: codes over
/// the full range, scales of 1e-4 to 1e-2 with a few subnormal ones and a few
/// ungraded groups (scale 1, codes 0), biases of either sign.
struct Q8 {
    rows: usize,
    cols: usize,
    codes: Vec<u8>,
    pairs: Vec<u32>,
}

impl Q8 {
    fn random(rows: usize, cols: usize, seed: u64) -> Self {
        let mut r = Rng(seed);
        let gpr = cols / 64;
        let mut codes: Vec<u8> = (0..rows * cols).map(|_| (r.next() & 0xff) as u8).collect();
        let mut pairs = Vec::with_capacity(rows * gpr);
        for i in 0..rows * gpr {
            let kind = r.next() % 16;
            let s = match kind {
                0 => f16_bits(1.0),
                1 => 1 + (r.next() % 1000) as u16, // subnormal scale
                _ => f16_bits((1e-4 * (100f64).powf(r.unit())) as f32),
            };
            let b = f16_bits(((r.unit() - 0.5) * 2.0 * 128.0 * 1e-3) as f32);
            if kind == 0 {
                for c in &mut codes[i * 64..(i + 1) * 64] {
                    *c = 0;
                }
            }
            if kind == 2 {
                codes[i * 64] = 255;
                codes[i * 64 + 1] = 0;
            }
            pairs.push(s as u32 | (b as u32) << 16);
        }
        Q8 { rows, cols, codes, pairs }
    }

    /// The Mac reading's decoder.
    fn decode(&self) -> Vec<f32> {
        RawTensor {
            name: "q8".into(),
            dims: vec![self.rows, self.cols],
            data: RawData::Quant(QuantData {
                bits: 8,
                group: 64,
                packed: self.codes.clone(),
                scales: self.pairs.iter().map(|&w| w as u16).collect(),
                biases: self.pairs.iter().map(|&w| (w >> 16) as u16).collect(),
            }),
        }
        .to_f32()
    }

    fn bytes(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.codes);
        for p in &self.pairs {
            out.extend(p.to_le_bytes());
        }
    }
}

fn activation(n: usize, seed: u64) -> Vec<f32> {
    let mut r = Rng(seed);
    (0..n).map(|i| ((r.unit() - 0.5) * if i % 61 == 0 { 40.0 } else { 2.0 }) as f32).collect()
}

fn f32s(v: &[f32], out: &mut Vec<u8>) {
    for x in v {
        out.extend(x.to_le_bytes());
    }
}

/// The kernel's order: lane l takes chunks l, l + 32, ... of 16 weights, one
/// fma chain; then `wsum`'s butterfly over xor 16, 8, 4, 2, 1.
fn replay_row(w: &[f32], x: &[f32]) -> f32 {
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
    v[0]
}

/// (|out - exact| / sum|w x|, gamma_n): the error of one row against the
/// exact dot in f64, and the bound.
fn error_ratio(out: f32, w: &[f32], x: &[f32]) -> (f64, f64) {
    let exact: f64 = w.iter().zip(x).map(|(&a, &b)| a as f64 * b as f64).sum();
    let mag: f64 = w.iter().zip(x).map(|(&a, &b)| (a as f64 * b as f64).abs()).sum();
    let u = 2f64.powi(-24);
    let n = w.len() as f64;
    let gamma = n * u / (1.0 - n * u);
    let ratio = if mag == 0.0 { 0.0 } else { (out as f64 - exact).abs() / mag };
    (ratio, gamma)
}

struct Case {
    name: String,
    cmd: Vec<u8>,
    /// The expected output, f32 bits.
    want: Vec<u32>,
    /// Per output word, the weights and activation row for the bound (empty for widen).
    rows: Vec<(Vec<f32>, Vec<f32>)>,
}

fn products(h: u32, rows: u32, q_rows: u32, k_rows: u32, seed: u64) -> Case {
    let q = Q8::random(rows as usize, h as usize, seed);
    let xs = [activation(h as usize, seed + 1), activation(h as usize, seed + 2), activation(h as usize, seed + 3)];
    let w = q.decode();
    let mut cmd = vec![b'P'];
    for v in [h, rows, q_rows, k_rows] {
        cmd.extend(v.to_le_bytes());
    }
    for x in &xs {
        f32s(x, &mut cmd);
    }
    q.bytes(&mut cmd);
    let (mut want, mut rr) = (vec![], vec![]);
    for r in 0..rows as usize {
        let x = &xs[if r < q_rows as usize { 0 } else if r < (q_rows + k_rows) as usize { 1 } else { 2 }];
        let wr = &w[r * h as usize..(r + 1) * h as usize];
        want.push(replay_row(wr, x).to_bits());
        rr.push((wr.to_vec(), x.clone()));
    }
    Case { name: format!("products h {h} rows {rows} q {q_rows} k {k_rows}"), cmd, want, rows: rr }
}

fn out(din: u32, rows: u32, seed: u64) -> Case {
    let q = Q8::random(rows as usize, din as usize, seed);
    let av = activation(din as usize, seed + 1);
    let gate: Vec<f32> = activation(din as usize, seed + 2).iter().map(|g| 1.0 / (1.0 + (-g).exp())).collect();
    let w = q.decode();
    let mut cmd = vec![b'O'];
    for v in [din, rows] {
        cmd.extend(v.to_le_bytes());
    }
    f32s(&av, &mut cmd);
    f32s(&gate, &mut cmd);
    q.bytes(&mut cmd);
    // candle forms a * gate first, one rounding, then the matmul
    let x: Vec<f32> = av.iter().zip(&gate).map(|(a, g)| a * g).collect();
    let (mut want, mut rr) = (vec![], vec![]);
    for r in 0..rows as usize {
        let wr = &w[r * din as usize..(r + 1) * din as usize];
        want.push(replay_row(wr, &x).to_bits());
        rr.push((wr.to_vec(), x.clone()));
    }
    Case { name: format!("out din {din} rows {rows}"), cmd, want, rows: rr }
}

fn widen(cols: u32, rows: u32, first_row: u32, n_rows: u32, seed: u64) -> Case {
    let q = Q8::random(rows as usize, cols as usize, seed);
    let w = q.decode();
    let (off, n) = (first_row * cols, n_rows * cols);
    let mut cmd = vec![b'W'];
    for v in [cols, rows, off, n] {
        cmd.extend(v.to_le_bytes());
    }
    q.bytes(&mut cmd);
    let want = w[off as usize..(off + n) as usize].iter().map(|x| x.to_bits()).collect();
    Case { name: format!("widen cols {cols} rows {first_row}..{}", first_row + n_rows), cmd, want, rows: vec![] }
}

/// (words still poisoned, output bits)
fn run(bin: &Path, cmd: &[u8]) -> Result<(u64, Vec<u32>), String> {
    let mut child = Command::new(bin).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    let _ = child.stdin.take().unwrap().write_all(cmd);
    let o = child.wait_with_output().unwrap();
    if !o.status.success() {
        return Err(format!("{} failed ({}): {}", bin.display(), o.status, String::from_utf8_lossy(&o.stderr)));
    }
    let b = o.stdout;
    if b.len() < 8 || !(b.len() - 8).is_multiple_of(4) {
        return Err(format!("{} wrote {} bytes", bin.display(), b.len()));
    }
    let left = u64::from_le_bytes(b[0..8].try_into().unwrap());
    Ok((left, b[8..].chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()))
}

fn check(c: &Case) -> f64 {
    let (left, got) = run(served(), &c.cmd).unwrap_or_else(|e| panic!("{}: {e}", c.name));
    assert_eq!(left, 0, "{}: {left} output words never written", c.name);
    assert_eq!(got.len(), c.want.len(), "{}: output length", c.name);
    let diff: Vec<usize> = (0..got.len()).filter(|&i| got[i] != c.want[i]).collect();
    assert!(
        diff.is_empty(),
        "{}: {} words differ from the decoded values' replay, first at {}: {:e} against {:e}",
        c.name,
        diff.len(),
        diff[0],
        f32::from_bits(got[diff[0]]),
        f32::from_bits(c.want[diff[0]])
    );
    let mut worst = 0f64;
    for (i, (w, x)) in c.rows.iter().enumerate() {
        let (ratio, gamma) = error_ratio(f32::from_bits(got[i]), w, x);
        assert!(ratio <= gamma, "{} row {i}: |error| / sum|w x| = {ratio:e} above gamma_n = {gamma:e}", c.name);
        worst = worst.max(ratio / gamma);
    }
    worst
}

fn killed(bin: &Path, c: &Case) -> bool {
    match run(bin, &c.cmd) {
        Err(_) => true,
        Ok((left, got)) => left != 0 || got != c.want,
    }
}

fn product_cases() -> Vec<Case> {
    vec![
        // the model's width: 144 chunks, lanes 0-15 take a fifth one; rows not a multiple of 8
        products(H, 37, 12, 9, 11),
        // 132 chunks: lanes 0-3 take the tail chunk
        products(64 * 33, 19, 5, 7, 12),
        // 12 chunks: lanes 12-31 hold nothing
        products(192, 9, 3, 3, 13),
    ]
}

fn out_cases() -> Vec<Case> {
    vec![
        // the model's wo: 192 chunks, six a lane
        out(DIN, 24, 21),
        // 68 chunks: lanes 0-3 take a tail chunk; rows not a multiple of 8
        out(1088, 13, 22),
    ]
}

fn widen_cases() -> Vec<Case> {
    vec![widen(H, 12, 0, 12, 31), widen(H, 12, 3, 5, 32), widen(DIN, 4, 1, 2, 33)]
}

#[test]
fn products_are_the_decoded_matrix_in_the_stated_order() {
    let mut worst = 0f64;
    for c in product_cases() {
        worst = worst.max(check(&c));
    }
    eprintln!("ad_products_q8: largest |error| / sum|w x| over gamma_n: {worst:.2e}");
}

#[test]
fn out_is_the_decoded_matrix_against_the_gated_input() {
    let mut worst = 0f64;
    for c in out_cases() {
        worst = worst.max(check(&c));
    }
    eprintln!("ad_out_q8: largest |error| / sum|w x| over gamma_n: {worst:.2e}");
}

#[test]
fn widen_writes_the_decoded_values() {
    for c in widen_cases() {
        check(&c);
    }
}

/// The f16 grid of this file's generator, against the decoder's widening.
#[test]
fn the_generator_writes_binary16() {
    for x in [1.0f32, 0.5, 342.0 / 1024.0, 1.0 / 1048576.0, 3.0517578e-5, 6.1035156e-5, -0.0625, 0.0] {
        let w = llvq_artifact::f16_to_f32(f16_bits(x));
        assert_eq!(w, x, "{x}");
    }
}

const Q: &str = "llvq-llm/kernels/ink_attn_q8.cu";

/// A mutant's tag, its edits (file, text, replacement) and the cases that must turn red.
type Mutant = (&'static str, Vec<(&'static str, &'static str, &'static str)>, Vec<Case>);

#[test]
#[cfg_attr(debug_assertions, ignore)]
fn every_q8_kernel_has_a_killed_mutant() {
    let p = || vec![products(H, 37, 12, 9, 11), products(64 * 33, 19, 5, 7, 12)];
    let o = || vec![out(DIN, 24, 21), out(1088, 13, 22)];
    let mutants: Vec<Mutant> = vec![
        // the code of the next byte
        ("code_byte", vec![(Q, "0x7540u | k", "0x7540u | (k ^ 1u)")], p()),
        // the magic constant off by one: every code shifted
        ("code_magic", vec![(Q, "__byte_perm(w, 0x4B000000u, 0x7540u | k)), Q8_TWO23)", "__byte_perm(w, 0x4B000000u, 0x7540u | k)), Q8_TWO23 - 1.0f)")], p()),
        // the bias read as the scale
        ("scale_bias", vec![(Q, "const float s = q8_h2f(pair & 0xffffu);", "const float s = q8_h2f(pair >> 16);")], p()),
        // the pair of the group one chunk later
        ("group", vec![(Q, "const u32 p0 = pr[i >> 2];", "const u32 p0 = pr[(i + 1u) >> 2];")], p()),
        // the tail chunk dropped
        ("tail", vec![(Q, "if (i < n16) {", "if (i + 1u < n16) {")], p()),
        // the two chunks of a pass added in the other order: same values, another order
        ("order", vec![(Q, "        acc = q8_dot16(w0, p0, x + 16u * i, acc);\n        acc = q8_dot16(w1, p1, x + 16u * (i + 32u), acc);", "        acc = q8_dot16(w1, p1, x + 16u * (i + 32u), acc);\n        acc = q8_dot16(w0, p0, x + 16u * i, acc);")], o()),
        // two weights of a word in the other order
        ("order4", vec![(Q, "    acc = __fmaf_rn(__fmaf_rn(s, q8_code(w, 0u), b), x[0], acc);\n    acc = __fmaf_rn(__fmaf_rn(s, q8_code(w, 1u), b), x[1], acc);", "    acc = __fmaf_rn(__fmaf_rn(s, q8_code(w, 1u), b), x[1], acc);\n    acc = __fmaf_rn(__fmaf_rn(s, q8_code(w, 0u), b), x[0], acc);")], p()),
        // the reader's two roundings replaced by a product rounded to binary16 precision: not the Mac's values
        ("deq", vec![(Q, "    acc = __fmaf_rn(__fmaf_rn(s, q8_code(w, 2u), b), x[2], acc);", "    acc = __fmaf_rn(__fmaf_rn(s, q8_code(w, 2u), b) * 1.0000001f, x[2], acc);")], p()),
        // the key rows read the value input
        ("select", vec![(Q, "(r < q_rows + k_rows ? xk : xv)", "(r <= q_rows + k_rows ? xk : xv)")], p()),
        // the next row's codes
        ("stride", vec![(Q, "codes + (unsigned long long)r * (h / 4u)", "codes + (unsigned long long)(r + 1u < rows ? r + 1u : r) * (h / 4u)")], p()),
        // the gate left out of the output projection
        ("gate", vec![(Q, "XG[c] = __fmul_rn(av[c], gate[c]);", "XG[c] = av[c];")], o()),
        // the staged input read before every thread wrote it
        ("barrier", vec![(Q, "    __syncthreads();\n    const u32 lane = threadIdx.x & 31u;", "    const u32 lane = threadIdx.x & 31u;")], o()),
        // widen: the pair of the next group
        ("widen_group", vec![(Q, "pairs[row * (cols / 64u) + col / 64u]", "pairs[row * (cols / 64u) + (col + 1u) / 64u]")], widen_cases()),
        // widen: the offset ignored
        ("widen_off", vec![(Q, "const unsigned long long e = (unsigned long long)off + i;", "const unsigned long long e = (unsigned long long)i;")], widen_cases()),
    ];
    let mut survivors = vec![];
    for (tag, edits, cases) in &mutants {
        let tree = common::mutant_tree("inkattnq8", tag, edits);
        let bin = build(tree.path(), tag);
        if !cases.iter().any(|c| killed(&bin, c)) {
            survivors.push(*tag);
        }
    }
    assert!(survivors.is_empty(), "mutants survived: {survivors:?} of {}", mutants.len());
}
