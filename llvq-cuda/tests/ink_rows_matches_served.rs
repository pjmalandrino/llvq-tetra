//! Stage fT of the draft route on CUDA, on the Mac: the several-row step of
//! the Inkling decode equals, byte for byte, T successive one-row steps of the
//! served kernels on the same inputs.
//!
//! `tests/host_ink_rows.cpp` runs both sides on the CPU through
//! `tests/host_grid.h`, compiled with `-ffp-contract=off`. The rows side
//! includes the rewritten copies of `ink_glue.cu`, `ink_scores.cu` and
//! `moe_tetra.cu` that the card compiles: this test writes them beside the
//! `.cpp`, in a copy of the sources, from `llvq_cuda::bodies::kernel_bodies`.
//! The commands:
//!
//!   - `P` the messages, the attention inputs and their three gates;
//!   - `C` the post-attention half: the convolution and the residual, the MLP
//!     gate, the router, the top k and the routing, the post-MLP convolution,
//!     then the two ring commits of the first n rows against the served rings
//!     after n rows;
//!   - `A` the attention: the products, the finish with its key and value
//!     convolutions, the cache append, the scores over the cache with each
//!     row's own extent and window, the output projection, then the key and
//!     value ring commits;
//!   - `M` the routed experts: the input rotation of each row's slots, gate
//!     and up on the flat routing, the down rotation, and each row's weighted
//!     sum of its own slots; then the union path (each expert read once for
//!     the slots naming it), gate and up and each row's output; then the
//!     wide kernels (two output rows a warp over every slot, 16-byte
//!     activation loads), gate and up and each row's output; then the wide
//!     kernels with each union expert read once (`moe_shared_wide`);
//!   - `H` the int4 head: one launch for T rows against a launch a row.
//!
//! `A` also runs the wide attention forms: each row's activation packed by
//! `ad_pack_rows` (the gate product formed there), then the products and the
//! output projection on 16-byte loads.
//!
//! What this establishes: the rows text computes, for each row, the one-row
//! values on a correct compiler, in the same order. What it does not: what
//! NVRTC contracts (`--fmad=true`), the card's `expf` and `tanhf`. The card
//! arm fT of `inkrun --rows-ab` compares the logits of the two paths.
//!
//! Mutants: each rows family has one, applied to a copy of the sources with
//! an exactly-once count, and each must turn a command red.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;

use llvq_search::rotation::Rotation;
use llvq_search::tetra::Tetra;

mod common;

const KMAX: usize = 32;

/// A copy of the sources with `edits` applied once each, the rewritten
/// copies written beside the `.cpp`, and the probe built from it.
fn build(tag: &str, edits: &[(&str, &str, &str)]) -> (common::Tree, PathBuf) {
    let tree = common::mutant_tree("inkrows", tag, edits);
    for (file, names) in llvq_cuda::bodies::ROWS_SOURCES {
        let src = std::fs::read_to_string(tree.join("llvq-llm/kernels").join(file)).unwrap();
        let text = llvq_cuda::bodies::kernel_bodies(&src, names).unwrap();
        std::fs::write(tree.join("llvq-cuda/tests").join(format!("gen_{file}")), text).unwrap();
    }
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
        "-Wno-unused-but-set-variable",
    ]);
    let bin = common::compile_ok(tree.path(), &args, &tree.join("llvq-cuda/tests/host_ink_rows.cpp"), &format!("host_ink_rows.cpp ({tag})"));
    (tree, bin)
}

fn served() -> &'static Path {
    static B: OnceLock<(common::Tree, PathBuf)> = OnceLock::new();
    &B.get_or_init(|| build("repository", &[])).1
}

/// The decoder tables and invnorm, as every input's header.
fn header() -> &'static Vec<u8> {
    static H: OnceLock<Vec<u8>> = OnceLock::new();
    H.get_or_init(|| {
        let t = Tetra::new();
        let mut h = Vec::new();
        for v in t.rows() {
            h.extend(v.to_le_bytes());
        }
        for s in 0..64usize {
            h.extend_from_slice(&t.prefixes()[s]);
        }
        for s in 0..64usize {
            for b in 0..16usize {
                let (byte, s16) = t.branches()[s][b];
                h.extend((byte as u16 | (s16 as u16) << 8).to_le_bytes());
            }
        }
        for s in 0..64usize {
            h.extend_from_slice(&t.suffixes()[s]);
        }
        for m in 0..32usize {
            let v = if m == 0 { 0.0f32 } else { (1.0f64 / ((16 * m) as f64).sqrt()) as f32 };
            h.extend(v.to_le_bytes());
        }
        h
    })
}

struct Cmd(Vec<u8>);
impl Cmd {
    fn new(tag: u8) -> Self {
        Cmd((tag as u32).to_le_bytes().to_vec())
    }
    fn u32s(mut self, v: &[u32]) -> Self {
        for x in v {
            self.0.extend(x.to_le_bytes());
        }
        self
    }
    fn u64(mut self, v: u64) -> Self {
        self.0.extend(v.to_le_bytes());
        self
    }
    fn bytes(mut self, v: &[u8]) -> Self {
        self.0.extend_from_slice(v);
        self
    }
}

/// The rotation of width `n` as the command reads it.
fn rot(n: usize, seed: u64) -> Vec<u8> {
    let r = Rotation::new(n, seed);
    let (m, k) = (r.pow2(), r.odd());
    let mut signs = vec![0u32; n.div_ceil(32)];
    for (i, &s) in r.signs().iter().enumerate() {
        if s < 0.0 {
            signs[i >> 5] |= 1 << (i & 31);
        }
    }
    let mut small = vec![0.0f32; KMAX * KMAX];
    for g in 0..k {
        for t in 0..k {
            small[g * KMAX + t] = r.small()[g * k + t] as f32;
        }
    }
    let mut v = vec![];
    for x in [n as u32, m as u32, k as u32] {
        v.extend(x.to_le_bytes());
    }
    v.extend(((1.0f64 / (m as f64).sqrt()) as f32).to_le_bytes());
    v.extend(256u32.to_le_bytes());
    for s in signs {
        v.extend(s.to_le_bytes());
    }
    for x in small {
        v.extend(x.to_le_bytes());
    }
    v
}

struct Run {
    unwritten: u64,
    served: Vec<u8>,
    rows: Vec<u8>,
}

fn run_raw(bin: &Path, cmd: &[u8]) -> Result<Run, String> {
    let mut child = Command::new(bin).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    let mut input = header().clone();
    input.extend_from_slice(cmd);
    let _ = child.stdin.take().unwrap().write_all(&input);
    let out = child.wait_with_output().unwrap();
    if !out.status.success() {
        return Err(format!("{} failed ({}): {}", bin.display(), out.status, String::from_utf8_lossy(&out.stderr)));
    }
    let b = out.stdout;
    if b.len() < 16 {
        return Err(format!("{} wrote {} bytes", bin.display(), b.len()));
    }
    let unwritten = u64::from_le_bytes(b[0..8].try_into().unwrap());
    let n = u64::from_le_bytes(b[8..16].try_into().unwrap()) as usize;
    if b.len() < 16 + n {
        return Err(format!("{} wrote {} bytes, the served side alone is {n}", bin.display(), b.len()));
    }
    Ok(Run { unwritten, served: b[16..16 + n].to_vec(), rows: b[16 + n..].to_vec() })
}

fn first_diff(a: &[u8], b: &[u8]) -> String {
    if a.len() != b.len() {
        return format!("{} bytes served, {} rows", a.len(), b.len());
    }
    let i = a.iter().zip(b).position(|(x, y)| x != y).unwrap();
    let w = i / 4;
    let word = |v: &[u8]| u32::from_le_bytes(v[4 * w..4 * w + 4].try_into().unwrap());
    let n = a.iter().zip(b).filter(|(x, y)| x != y).count();
    format!("{n} bytes differ, first at word {w}: served {:#010x}, rows {:#010x}", word(a), word(b))
}

fn check(name: &str, cmd: &[u8]) {
    let r = run_raw(served(), cmd).unwrap_or_else(|e| panic!("{name}: {e}"));
    assert_eq!(r.unwritten, 0, "{name}: {} words of the rows output left at the poison", r.unwritten);
    assert!(!r.served.is_empty(), "{name}: nothing compared");
    assert!(r.served == r.rows, "{name}: {}", first_diff(&r.served, &r.rows));
}

fn killed(bin: &Path, cmd: &[u8]) -> bool {
    match run_raw(bin, cmd) {
        Err(_) => true,
        Ok(r) => r.unwritten != 0 || r.served != r.rows,
    }
}

#[allow(clippy::too_many_arguments)]
fn pre(h: u32, n_states: u32, nq: u32, has_msg: u32, n_pstates: u32, rank: u32, t: u32, seed: u64) -> Vec<u8> {
    Cmd::new(b'P').u32s(&[h, n_states, nq, has_msg, n_pstates, rank, t]).u64(seed).0
}
#[allow(clippy::too_many_arguments)]
fn post(h: u32, n_states: u32, boundary: u32, has_msg: u32, e: u32, ksel: u32, k: u32, pos: u32, t: u32, n: u32, seed: u64) -> Vec<u8> {
    Cmd::new(b'C').u32s(&[h, n_states, boundary, has_msg, 24, e, ksel, k, pos, t, n]).u64(seed).0
}
#[allow(clippy::too_many_arguments)]
fn attn(taps: u32, dynamic: u32, has_tau: u32, nout: u32, held: u32, window: u32, t: u32, n: u32, seed: u64) -> Vec<u8> {
    // h 64, 4 query heads over 2 of 16, 8 relative dims over an extent of 20
    Cmd::new(b'A').u32s(&[64, 4, 2, 16, 8, 20, taps, dynamic, has_tau, nout, held, window, t, n]).u64(seed).0
}
fn moe(hidden: u32, inter: u32, nexp: u32, k: u32, t: u32, seed: u64) -> Vec<u8> {
    Cmd::new(b'M')
        .bytes(&rot(hidden as usize, seed))
        .bytes(&rot(inter as usize, seed + 1))
        .u32s(&[hidden, inter, nexp, k, t])
        .u64(seed)
        .0
}

#[test]
fn pre_rows_match_one_row_steps() {
    // a sliding visit, a full one, the first layer (no queries), and with messages
    check("P sliding", &pre(256, 2, 1, 0, 0, 24, 4, 11));
    check("P full", &pre(256, 3, 3, 0, 0, 24, 3, 12));
    check("P layer 0", &pre(256, 0, 0, 0, 0, 24, 2, 13));
    check("P messages", &pre(256, 2, 1, 2, 4, 24, 4, 14));
    check("P messages, 8 rows", &pre(128, 6, 3, 2, 6, 16, 8, 15));
}

#[test]
fn post_rows_match_one_row_steps_and_commits() {
    for (i, (bd, msg, k, pos, t, n)) in
        [(0u32, 0u32, 4u32, 0u32, 4u32, 2u32), (1, 0, 4, 2, 3, 3), (0, 2, 4, 1, 4, 1), (0, 0, 3, 1, 8, 5), (1, 2, 5, 3, 2, 0), (0, 0, 4, 2, 1, 1)]
            .into_iter()
            .enumerate()
    {
        check(&format!("C boundary {bd} msg {msg} taps {k} pos {pos} rows {t} commit {n}"), &post(256, 3, bd, msg, 40, 8, k, pos, t, n, 20 + i as u64));
    }
}

#[test]
fn attn_rows_match_one_row_steps_and_commits() {
    for (i, (taps, dy, tau, nout, held, window, t, n)) in [
        (4u32, 0u32, 0u32, 1u32, 5u32, 4u32, 4u32, 2u32), // sliding, the window cuts
        (4, 1, 1, 3, 7, 0, 3, 3),                         // full, dynamic, log scale
        (3, 0, 1, 3, 0, 0, 4, 1),                         // an empty cache
        (4, 1, 0, 1, 30, 6, 8, 5),                        // eight rows, the extent short of the window
        (2, 0, 0, 1, 2, 0, 2, 0),                         // two taps: one history row
    ]
    .into_iter()
    .enumerate()
    {
        check(
            &format!("A taps {taps} dyn {dy} tau {tau} inputs {nout} held {held} window {window} rows {t} commit {n}"),
            &attn(taps, dy, tau, nout, held, window, t, n, 40 + i as u64),
        );
    }
}

#[test]
fn moe_rows_match_one_row_steps() {
    check("M three rows", &moe(128 + 8, 64 + 16, 5, 3, 3, 61));
    check("M one row", &moe(48, 48, 4, 2, 1, 62));
    check("M eight rows share experts", &moe(48 + 8, 24, 3, 2, 8, 63));
}

fn head(d: u32, vocab: u32, t: u32, seed: u64) -> Vec<u8> {
    Cmd::new(b'H').u32s(&[d, vocab, t]).u64(seed).0
}

#[test]
fn head_rows_match_one_row_launches() {
    for (i, t) in [1u32, 2, 3, 4, 8].into_iter().enumerate() {
        check(&format!("H rows {t}"), &head(192, 64, t, 70 + i as u64));
    }
}

const GR: &str = "llvq-llm/kernels/ink_glue_rows.cu";
const AR: &str = "llvq-llm/kernels/ink_attn_rows.cu";
const SR: &str = "llvq-llm/kernels/ink_scores_rows.cu";
const MR: &str = "llvq-llm/kernels/moe_rows_step.cu";
const HD: &str = "llvq-llm/kernels/ink_head.cu";

type Mutant = (&'static str, Vec<(&'static str, &'static str, &'static str)>, Vec<Vec<u8>>);

#[test]
#[cfg_attr(debug_assertions, ignore)]
fn every_rows_family_has_a_killed_mutant() {
    let p = || vec![pre(256, 2, 1, 2, 4, 24, 4, 14), pre(256, 3, 3, 0, 0, 24, 3, 12)];
    let c = || vec![post(256, 3, 0, 2, 40, 8, 4, 1, 4, 1, 22), post(256, 3, 0, 0, 40, 8, 4, 0, 4, 2, 20)];
    let a = || vec![attn(4, 0, 0, 1, 5, 4, 4, 2, 40), attn(4, 1, 1, 3, 7, 0, 3, 3, 41)];
    let m = || vec![moe(128 + 8, 64 + 16, 5, 3, 3, 61)];
    let h = || vec![head(192, 64, 4, 72)];
    let mutants: Vec<Mutant> = vec![
        // the history reads the ring one row late
        ("conv_hist", vec![(GR, "return s < k1 ? ring[((pos + s) % k1) * h + c]", "return s < k1 ? ring[((pos + s + 1u) % k1) * h + c]")], c()),
        // the commit keeps the rows before n
        ("ring_commit", vec![(GR, "v[j] = hist_at(ring, xs, n + j, c, h, k1, pos);", "v[j] = hist_at(ring, xs, j, c, h, k1, pos);")], c()),
        // the messages of every row read row 0's
        ("pre_msg", vec![(GR, "const unsigned long long m = (unsigned long long)t * msg_stride;\n    glue_pre_body", "const unsigned long long m = 0ull;\n    glue_pre_body")], p()),
        // the router's sums of two rows swapped
        ("router", vec![(GR, "out[t * experts + e] = 1.0f / z;", "out[(rows - 1u - t) * experts + e] = 1.0f / z;")], c()),
        // the flat routing's weights from the ids
        ("sel", vec![(GR, "const u32 w = __float_as_uint(tp[e + j]);", "const u32 w = __float_as_uint(tp[e + k + 1u + j]);")], c()),
        // the products of every row read row 0's inputs
        ("products", vec![(AR, "acc[t] = dot8(wv, x + (unsigned long long)t * x_stride + xo + 8u * i, acc[t]);", "acc[t] = dot8(wv, x + xo + 8u * i, acc[t]);")], a()),
        // the dynamic convolution's history one lag off
        ("conv_dyn", vec![(AR, "kv_hist(ring, P, p_stride, off, t + k1 - lag, c, C, k1, pos)", "kv_hist(ring, P, p_stride, off, t + k - lag, c, C, k1, pos)")], a()),
        // every row takes row 0's log scale
        ("tau", vec![(AR, "const float tau = taus[t];", "const float tau = taus[0];")], a()),
        // the key commit from the value columns
        ("kv_commit", vec![(AR, "v[j] = kv_hist(ring, P, p_stride, off, n + j, ch, C, k1, pos);", "v[j] = kv_hist(ring, P, p_stride, off, n + j + 1u, ch, C, k1, pos);")], a()),
        // the scores of row t see one position past its own
        ("scores_extent", vec![(SR, "const u32 nvis = pos + 1u - lo;", "const u32 nvis = pos + 2u - lo;")], a()),
        // the output projection reads row 0's gate
        ("out_gate", vec![(AR, "const float* gt = gate + (unsigned long long)t * g_stride;", "const float* gt = gate;")], a()),
        // the input rotation of every slot reads row 0
        ("moe_rot", vec![(MR, "(r / per_row) * in_stride", "(r % per_row) * in_stride")], m()),
        // down sums another row's slots
        ("moe_down", vec![(MR, "sel_rows + (unsigned long long)t * 2u * kk", "sel_rows")], m()),
        // the union keeps only the last slot naming an expert
        ("union_build", vec![(MR, "ent[2u + ent[1]] = r;", "ent[2u] = r;")], m()),
        // every slot of an expert dots the first slot's activations
        ("union_rows", vec![(MR, "xp[p] = xall + (unsigned long long)ent[2u + (p < cnt ? p : 0u)] * din;", "xp[p] = xall + (unsigned long long)ent[2u] * din;")], m()),
        // each row's slots summed in descending order
        ("union_combine", vec![(MR, "yd[((unsigned long long)t * kk + j) * d_out + row], w)", "yd[((unsigned long long)t * kk + (kk - 1u - j)) * d_out + row], __uint_as_float(s[kk + kk - 1u - j]))")], m()),
        // the wide gate/up: a warp's second row reads its first row's words
        ("wide_row", vec![(MR, "const u32* w1 = w0 + row_stride_u32;", "const u32* w1 = w0;")], m()),
        // the wide kernels read every slot's activation from slot 0
        ("wide_slot", vec![(MR, "const float* x = xall + (unsigned long long)kk * (nblocks * LLVQ_DIM + tail_w);\n    F1rTables tab = { rows, prefixes, branches, suffixes };\n    float acc0", "const float* x = xall;\n    F1rTables tab = { rows, prefixes, branches, suffixes };\n    float acc0")], m()),
        // the wide router: every row reads row 0's input
        ("router_w", vec![(GR, "const float* x = xn + (unsigned long long)t * xn_stride;", "const float* x = xn;")], c()),
        // the shared wide kernel: a warp's second row reads its first row's words
        ("shared_row", vec![(MR, "const u32* w1 = o->words[mat] + (row + 1u) * row_stride_u32;", "const u32* w1 = w0;")], m()),
        // every slot of a union entry reads the first slot's activation
        ("shared_slot", vec![(MR, "slot[p] = ent[2u + (p < cnt ? p : 0u)];", "slot[p] = ent[2u];")], m()),
        // every slot of a union entry written at the first slot's row
        ("shared_out", vec![(MR, "((unsigned long long)mi * nsel + slot[p]) * d_out + row", "((unsigned long long)mi * nsel + slot[0]) * d_out + row")], m()),
        // the 16-byte block load swaps two activations
        ("x24", vec![(MR, "xr[4u * i + 1u] = v.y;", "xr[4u * i + 1u] = v.z;")], m()),
        // the pack forgets the gate
        ("pack_gate", vec![(AR, "out[i] = mul ? __fmul_rn(v, b[(unsigned long long)t * b_stride + c]) : v;", "out[i] = v;")], a()),
        // the wide products of every row read row 0's inputs
        ("products_w", vec![(AR, "x8_load(x + (unsigned long long)t * x_stride + xo + 8u * i, xv8);", "x8_load(x + xo + 8u * i, xv8);")], a()),
        // the wide output projection of every row reads row 0
        ("out_w", vec![(AR, "x8_load(xg + (unsigned long long)t * din + 8u * i, x);", "x8_load(xg + 8u * i, x);")], a()),
        // the head rows take a word's columns in reverse order
        ("head_rows", vec![(HD, "acc[t] = __fmaf_rn(wv[k], xs8[k], acc[t]);", "acc[t] = __fmaf_rn(wv[7u - k], xs8[7u - k], acc[t]);")], h()),
    ];
    let mut survivors = vec![];
    for (tag, edits, cmds) in &mutants {
        let (_tree, bin) = build(tag, edits);
        if !cmds.iter().any(|cmd| killed(&bin, cmd)) {
            survivors.push(*tag);
        }
    }
    assert!(survivors.is_empty(), "mutants that survived: {survivors:?}");
}
