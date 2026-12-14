//! The drafter kernels of lever `fused` (`inkrun --draft-levers`,
//! `llvq-llm/kernels/ink_draft.cu`) on the Mac: each kernel writes, byte for
//! byte, what the chain of candle ops it replaces in `inkling::draft` writes,
//! as `tests/host_ink_draft.cpp` transcribes candle 0.9.2's kernels (reduction
//! orders, bf16 roundings, the affine forms).
//!
//! `host_ink_draft.cpp` runs both sides on the CPU through `tests/host_grid.h`
//! (32-lane warps, real barriers and shuffles, `-ffp-contract=off`). What it
//! does not establish: the card's `tanhf`, `expf` and `sqrtf` against candle's
//! (the host's functions stand on both sides), what NVRTC contracts, timing;
//! the draft identity check of `inkrun --draft-levers` does, on the card.
//! Every edit of the mutant list is applied to a copy with an exactly-once
//! count (`common::mutant_tree`) and must turn a case red.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;

mod common;
use common::repo;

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
    common::compile_ok(root, &args, &root.join("llvq-cuda/tests/host_ink_draft.cpp"), &format!("host_ink_draft.cpp ({tag})"))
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

/// f32 to bf16, round to nearest even.
fn bf(f: f32) -> u16 {
    let u = f.to_bits();
    ((u + 0x7fff + ((u >> 16) & 1)) >> 16) as u16
}

/// `n` bf16 values of magnitude about `scale`, one in 37 ten times larger, one in 53 a signed zero.
fn bf16s(n: usize, seed: u64, scale: f64, out: &mut Vec<u8>) {
    let mut r = Rng(seed);
    for i in 0..n {
        let v = if i % 53 == 7 {
            if r.next() & 1 == 0 { 0.0 } else { -0.0 }
        } else {
            (r.unit() - 0.5) * 2.0 * scale * if i % 37 == 3 { 10.0 } else { 1.0 }
        };
        out.extend(bf(v as f32).to_le_bytes());
    }
}

fn f32s(n: usize, seed: u64, map: impl Fn(f64) -> f64, out: &mut Vec<u8>) {
    let mut r = Rng(seed);
    for _ in 0..n {
        out.extend((map(r.unit()) as f32).to_le_bytes());
    }
}

fn u32s(v: &[u32], out: &mut Vec<u8>) {
    for x in v {
        out.extend(x.to_le_bytes());
    }
}

fn f32w(v: &[f32], out: &mut Vec<u8>) {
    for x in v {
        out.extend(x.to_le_bytes());
    }
}

const EPS: f32 = 1e-6;

struct Case {
    name: String,
    cmd: Vec<u8>,
}

/// Rows of `n` about `scale`: small rows make the epsilon count.
fn add_rms(n: u32, rows: u32, has_d: bool, scale: f64, seed: u64) -> Case {
    let mut cmd = vec![b'R'];
    u32s(&[n, rows, has_d as u32], &mut cmd);
    f32w(&[(1.0f64 / n as f64) as f32, EPS], &mut cmd);
    bf16s((rows * n) as usize, seed, 2.0 * scale, &mut cmd);
    bf16s((rows * n) as usize, seed + 1, 0.5 * scale, &mut cmd);
    f32s(n as usize, seed + 2, |u| 0.5 + u, &mut cmd);
    Case { name: format!("add_rms n {n} rows {rows} has_d {has_d} scale {scale}"), cmd }
}

fn qkv(nh: u32, kvh: u32, hd: u32, t: u32, seed: u64) -> Case {
    let mut cmd = vec![b'Q'];
    u32s(&[nh, kvh, hd, t], &mut cmd);
    f32w(&[(1.0f64 / hd as f64) as f32, EPS], &mut cmd);
    bf16s((t * nh * hd) as usize, seed, 1.5, &mut cmd);
    bf16s((t * kvh * hd) as usize, seed + 1, 1.5, &mut cmd);
    bf16s((t * kvh * hd) as usize, seed + 2, 1.5, &mut cmd);
    f32s(hd as usize, seed + 3, |u| 0.3 + u, &mut cmd);
    f32s(hd as usize, seed + 4, |u| 0.3 + 2.0 * u, &mut cmd);
    // the rope tables: cos and sin of position x frequency, as bf16
    let half = hd / 2;
    for f in [f64::cos, f64::sin] {
        for r in 0..t {
            for i in 0..half {
                let inv = (-(1e6f64.ln()) * i as f64 / half as f64).exp();
                cmd.extend(bf(f((100 + r) as f64 * inv) as f32).to_le_bytes());
            }
        }
    }
    Case { name: format!("qkv nh {nh} kvh {kvh} hd {hd} t {t}"), cmd }
}

fn softmax(rows: u32, n: u32, seed: u64) -> Case {
    let mut cmd = vec![b'S'];
    u32s(&[rows, n], &mut cmd);
    // hd^-0.5 for hd = 128, as candle casts it to bf16
    f32w(&[f32::from_bits((bf((128f64).powf(-0.5) as f32) as u32) << 16)], &mut cmd);
    bf16s((rows * n) as usize, seed, 30.0, &mut cmd);
    Case { name: format!("softmax rows {rows} n {n}"), cmd }
}

fn rnn_in(r: u32, hh: u32, vocab: u32, prev: u32, seed: u64) -> Case {
    let mut cmd = vec![b'I'];
    u32s(&[r, hh, vocab, prev], &mut cmd);
    bf16s(r as usize, seed, 1.0, &mut cmd);
    bf16s((vocab * r) as usize, seed + 1, 1.0, &mut cmd);
    bf16s(hh as usize, seed + 2, 1.0, &mut cmd);
    bf16s(hh as usize, seed + 3, 1.0, &mut cmd);
    Case { name: format!("rnn_in r {r} hh {hh} prev {prev}"), cmd }
}

fn bias(n: u32, seed: u64) -> Case {
    let mut cmd = vec![b'B'];
    u32s(&[n], &mut cmd);
    bf16s(n as usize, seed, 3.0, &mut cmd);
    bf16s(n as usize, seed + 1, 0.2, &mut cmd);
    Case { name: format!("bias n {n}"), cmd }
}

fn gate(r: u32, seed: u64) -> Case {
    let mut cmd = vec![b'G'];
    u32s(&[r], &mut cmd);
    bf16s((3 * r) as usize, seed, 3.0, &mut cmd);
    // the sigmoid's outputs, in (0, 1)
    let mut rng = Rng(seed + 1);
    for _ in 0..r {
        cmd.extend(bf(rng.unit() as f32).to_le_bytes());
    }
    bf16s(r as usize, seed + 2, 1.0, &mut cmd);
    Case { name: format!("gate r {r}"), cmd }
}

fn out(n: u32, seed: u64) -> Case {
    let mut cmd = vec![b'O'];
    u32s(&[n], &mut cmd);
    bf16s(n as usize, seed, 0.5, &mut cmd);
    bf16s(n as usize, seed + 1, 0.1, &mut cmd);
    bf16s(n as usize, seed + 2, 3.0, &mut cmd);
    Case { name: format!("out n {n}"), cmd }
}

/// The pick on `n` logits of a padded row of `npad`. `ties` puts logits far past the softcap's knee, where
/// tanh is 1 and the softcapped values equal the maximum: `Spread` one logit in 97 (in many threads of the
/// block), `Thread` the logits of thread 5 only (several in one thread).
fn pick(n: u32, npad: u32, ties: Ties, seed: u64) -> Case {
    let mut cmd = vec![b'P'];
    u32s(&[n, npad], &mut cmd);
    f32w(&[(1.0f64 / 30.0) as f32, 30.0], &mut cmd);
    let mut r = Rng(seed);
    for i in 0..npad {
        let tied = match ties {
            Ties::None => false,
            Ties::Spread => i % 97 == 5,
            Ties::Thread => i % 1024 == 5,
        };
        let v = if tied { 1e4 + r.unit() } else { (r.unit() - 0.5) * 40.0 };
        cmd.extend((v as f32).to_le_bytes());
    }
    Case { name: format!("pick n {n} npad {npad} ties {ties:?}"), cmd }
}

#[derive(Debug, Clone, Copy)]
enum Ties {
    None,
    Spread,
    Thread,
}

/// (kernel words never written, kernel bytes, transcription bytes)
type Outs = (u64, Vec<u8>, Vec<u8>);

fn run(bin: &Path, cmd: &[u8]) -> Result<Outs, String> {
    let mut child = Command::new(bin).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    let _ = child.stdin.take().unwrap().write_all(cmd);
    let o = child.wait_with_output().unwrap();
    if !o.status.success() {
        return Err(format!("{} failed ({}): {}", bin.display(), o.status, String::from_utf8_lossy(&o.stderr)));
    }
    let b = o.stdout;
    if b.len() < 16 {
        return Err(format!("{} wrote {} bytes", bin.display(), b.len()));
    }
    let poisoned = u64::from_le_bytes(b[0..8].try_into().unwrap());
    let len = u64::from_le_bytes(b[8..16].try_into().unwrap()) as usize;
    if b.len() != 16 + 2 * len {
        return Err(format!("{} wrote {} bytes for an output of {len}", bin.display(), b.len()));
    }
    Ok((poisoned, b[16..16 + len].to_vec(), b[16 + len..].to_vec()))
}

fn check(c: &Case) {
    let (p, k, r) = run(served(), &c.cmd).unwrap_or_else(|e| panic!("{}: {e}", c.name));
    assert_eq!(p, 0, "{}: {p} output words never written", c.name);
    let first = (0..k.len()).find(|&i| k[i] != r[i]);
    assert!(first.is_none(), "{}: the kernel differs from the candle chain, first at byte {}", c.name, first.unwrap_or(0));
}

fn killed(bin: &Path, c: &Case) -> bool {
    match run(bin, &c.cmd) {
        Err(_) => true,
        Ok((p, k, r)) => p != 0 || k != r,
    }
}

fn rms_cases() -> Vec<Case> {
    vec![
        // the drafter's width and block, the residual added
        add_rms(2304, 8, true, 1.0, 11),
        // one row, no residual (the first layer's input norm)
        add_rms(2304, 1, false, 1.0, 12),
        // a block of 256 for 200 values: threads with no element
        add_rms(200, 3, true, 1.0, 13),
        // a mean of squares near the epsilon
        add_rms(2304, 2, true, 1e-3, 14),
    ]
}

fn qkv_cases() -> Vec<Case> {
    vec![qkv(24, 8, 128, 8, 21), qkv(4, 2, 32, 3, 22)]
}

fn softmax_cases() -> Vec<Case> {
    vec![
        // 3 heads of a group x 8 rows over a context of 1,030 keys and the block
        softmax(24, 1030 + 8, 31),
        // fewer keys than lanes
        softmax(5, 8, 32),
        softmax(3, 37, 33),
    ]
}

fn small_cases() -> Vec<Case> {
    vec![rnn_in(256, 2304, 50, 17, 41), rnn_in(4, 9, 3, 2, 42), bias(768, 43), gate(256, 44), gate(300, 45), out(2304, 46)]
}

fn pick_cases() -> Vec<Case> {
    vec![pick(200_058, 200_064, Ties::None, 51), pick(5000, 5000, Ties::Spread, 52), pick(1500, 1504, Ties::Spread, 53), pick(5000, 5000, Ties::Thread, 54)]
}

#[test]
fn add_rms_equals_the_candle_chain() {
    for c in rms_cases() {
        check(&c);
    }
}

#[test]
fn qkv_equals_the_candle_chain() {
    for c in qkv_cases() {
        check(&c);
    }
}

#[test]
fn softmax_equals_the_candle_chain() {
    for c in softmax_cases() {
        check(&c);
    }
}

#[test]
fn recurrent_head_kernels_equal_the_candle_chain() {
    for c in small_cases() {
        check(&c);
    }
}

#[test]
fn pick_equals_the_candle_chain() {
    for c in pick_cases() {
        check(&c);
    }
}

const K: &str = "llvq-llm/kernels/ink_draft.cu";

/// A mutant's tag, its edits (file, text, replacement) and the cases that must turn red.
type Mutant = (&'static str, Vec<(&'static str, &'static str, &'static str)>, Vec<Case>);

#[test]
#[cfg_attr(debug_assertions, ignore)]
fn every_draft_kernel_has_a_killed_mutant() {
    let rm = || vec![add_rms(2304, 8, true, 1.0, 11), add_rms(200, 3, true, 1.0, 13), add_rms(2304, 2, true, 1e-3, 14)];
    let qk = || vec![qkv(4, 2, 32, 3, 22)];
    let sm = || vec![softmax(5, 8, 32), softmax(3, 37, 33)];
    let pk = || vec![pick(5000, 5000, Ties::Spread, 52), pick(1500, 1504, Ties::Spread, 53), pick(5000, 5000, Ties::Thread, 54)];
    let mutants: Vec<Mutant> = vec![
        // the residual reads the state twice
        ("rms_d", vec![(K, "dr_f(d[base + i])", "dr_f(h[base + i])")], rm()),
        // the same partial sums added in another order: thread 0 sums them in a row
        ("rms_order", vec![(K, "shr[tid] = acc;\n    const float sum = dr_tree_sum(shr, tid, nt);", "shr[tid] = acc;\n    __syncthreads();\n    float sum = 0.0f;\n    for (u32 j = 0; j < nt; j++) sum = __fadd_rn(sum, shr[j]);")], rm()),
        // the epsilon left out of the mean
        ("rms_eps", vec![(K, "const float sd = sqrtf(__fmaf_rn(ms, 1.0f, eps));\n    for", "const float sd = sqrtf(ms);\n    for")], rm()),
        // every column scaled by the first weight
        ("rms_w", vec![(K, "__fdiv_rn(dr_f(ho[i]), sd), w[i])", "__fdiv_rn(dr_f(ho[i]), sd), w[0])")], rm()),
        // the tree halves from a quarter of the block
        ("tree", vec![(K, "for (u32 s = nthreads / 2u; s > 0u; s >>= 1)", "for (u32 s = nthreads / 4u; s > 0u; s >>= 1)")], rm()),
        // the rope's first half added instead of subtracted
        ("rope_sign", vec![(K, "dst[tid] = dr_bf(__fsub_rn(", "dst[tid] = dr_bf(__fadd_rn(")], qk()),
        // the rope's product not rounded to bf16 before the difference
        ("rope_round", vec![(K, "__fsub_rn(dr_f(dr_bf(__fmul_rn(y1, co)))", "__fsub_rn(__fmul_rn(y1, co)")], qk()),
        // the queries left in row-major order, not transposed
        ("q_layout", vec![(K, "u16* dst = out + (is_q ? ((unsigned long long)head * t + r) * hd", "u16* dst = out + (is_q ? ((unsigned long long)r * nh + head) * hd")], qk()),
        // the keys normed by the query weights
        ("k_weight", vec![(K, "const float* wn = is_q ? qw : kw;", "const float* wn = qw;")], qk()),
        // every value row read from row 0
        ("v_row", vec![(K, "v[(unsigned long long)r * kvh * hd + (unsigned long long)head * hd + tid]", "v[(unsigned long long)head * hd + tid]")], qk()),
        // the sum's butterfly stops one level early
        ("sm_sum", vec![(K, "for (int m = 16; m > 0; m >>= 1) tmp =", "for (int m = 16; m > 1; m >>= 1) tmp =")], sm()),
        // each lane keeps its own maximum
        ("sm_max", vec![(K, "for (int m = 16; m > 0; m >>= 1) mx = fmaxf(", "for (int m = 16; m > 16; m >>= 1) mx = fmaxf(")], sm()),
        // the next token's row of w1
        ("w1_row", vec![(K, "w1[(unsigned long long)prev * r + (i - r)]", "w1[(unsigned long long)(prev + 1u) * r + (i - r)]")], vec![rnn_in(4, 9, 3, 1, 42)]),
        // the bias read from the projection
        ("bias", vec![(K, "dr_f(p[i]), dr_f(b[i])", "dr_f(p[i]), dr_f(p[i])")], vec![bias(768, 43)]),
        // 1 + g in place of 1 - g
        ("gate_omg", vec![(K, "__fmul_rn(gi, -1.0f)", "__fmul_rn(gi, 1.0f)")], vec![gate(256, 44)]),
        // the output gate read from the cell's third
        ("gate_o", vec![(K, "tanhf(dr_f(pb[2u * r + i]))", "tanhf(dr_f(pb[r + i]))")], vec![gate(300, 45)]),
        // the biased delta not rounded before the residual
        ("out_round", vec![(K, "const float dl = dr_f(dr_bf(__fadd_rn(dr_f(delta[i]), dr_f(hob[i]))));", "const float dl = __fadd_rn(dr_f(delta[i]), dr_f(hob[i]));")], vec![out(2304, 46)]),
        // a thread keeps the last of its tied maxima
        ("pick_thread_tie", vec![(K, "if (unset || v > best)", "if (unset || v >= best)")], pk()),
        // the tree keeps the right one of two tied maxima
        ("pick_tree_tie", vec![(K, "if (sarg[tid + s] > sarg[tid])", "if (sarg[tid + s] >= sarg[tid])")], pk()),
        // the softcap without its scale
        ("pick_softcap", vec![(K, "tanhf(__fmaf_rn(l[i], inv_cap, 0.0f))", "tanhf(l[i])")], pk()),
        // exp of the softcapped logit, the maximum not subtracted
        ("pick_shift", vec![(K, "expf(__fsub_rn(c[i], m))", "expf(c[i])")], pk()),
    ];
    let mut survivors = vec![];
    for (tag, edits, cases) in &mutants {
        let tree = common::mutant_tree("inkdraft", tag, edits);
        let bin = build(tree.path(), tag);
        if !cases.iter().any(|c| killed(&bin, c)) {
            survivors.push(*tag);
        }
    }
    assert!(survivors.is_empty(), "mutants survived: {survivors:?} of {}", mutants.len());
}
