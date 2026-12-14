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
//!   - `H` the int4 head: one launch for T rows against a launch a row;
//!   - `L` the lever `--experts-lead`: the plain step on the wide kernels and the
//!     lead kernels (each expert decoded once for the slots naming it) against
//!     the one-row step's served kernels, a row at a time;
//!   - `K` the commit of a pass in one launch (`ink_commit.cu`, lead C of
//!     2026-12-13): the table `inkling::commit_table::plan` builds over mock
//!     visits (this file compiles that module by path), against one served
//!     `ad_kv_commit` or `glue_ring_commit` a ring with the served arguments.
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

// The fused commit's plan, the same source the model compiles (`llvq-llm` is not a dependency of this crate).
#[path = "../../llvq-llm/src/inkling/commit_table.rs"]
#[allow(dead_code)]
mod commit_table;

// The 16-row texts (`--rows-max 16`): the edits the model applies to the 8-row files, by path.
#[path = "../../llvq-llm/src/inkling/rows16.rs"]
#[allow(dead_code)]
mod rows16;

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

/// The probe built from the 16-row texts: [`rows16::EDITS`] then `more`, each once.
fn build16(tag: &str, more: &[(&'static str, &'static str, &'static str)]) -> (common::Tree, PathBuf) {
    let edits: Vec<(&str, &str, &str)> = rows16::EDITS.iter().copied().chain(more.iter().copied()).collect();
    build(&format!("rows16_{tag}"), &edits)
}

fn sixteen() -> &'static Path {
    static B: OnceLock<(common::Tree, PathBuf)> = OnceLock::new();
    &B.get_or_init(|| build16("repository", &[])).1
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
    check_on(served(), name, cmd)
}

fn check_on(bin: &Path, name: &str, cmd: &[u8]) {
    let r = run_raw(bin, cmd).unwrap_or_else(|e| panic!("{name}: {e}"));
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

/// Command `L`, the lever `--experts-lead` (`docs/plan-noyau-experts-2026-12-14.md`): `mode` 0 rows at random, 1 every
/// row the same experts, 2 rows pairwise disjoint, 3 one expert in every row; `g` 1 the plain form (the wide kernels),
/// 2 or 4 the lead kernels.
#[allow(clippy::too_many_arguments)]
fn lead(hidden: u32, inter: u32, nexp: u32, k: u32, t: u32, mode: u32, g: u32, seed: u64) -> Vec<u8> {
    Cmd::new(b'L').u32s(&[hidden, inter, nexp, k, t, mode, g]).u64(seed).0
}

/// The lever `--experts-lead` keeps the one-row step's bits. Its plain form (the wide kernels and the combine on a
/// row's slots) and its rows form (the first slot naming an expert decodes it for the others, G slots at a time)
/// equal the served `moe_tetra_gu` and `moe_tetra_down` run a row at a time, byte for byte: widths with a tail (136,
/// 80), rows sharing every expert, none, or one, an expert named by more slots than G, more than 32 slots.
#[test]
fn experts_lead_matches_the_one_row_step() {
    let mut seed = 80u64;
    for g in [1u32, 2, 4] {
        for (t, mode) in [(1u32, 0u32), (2, 0), (2, 1), (3, 3), (4, 0), (4, 1), (4, 2), (8, 1), (8, 3)] {
            seed += 1;
            check(&format!("L g {g} rows {t} mode {mode}"), &lead(136, 80, 24, 3, t, mode, g, seed));
        }
        // 40 slots: the mask's second half
        seed += 1;
        check(&format!("L g {g} rows 8 mode 1, 40 slots"), &lead(48 + 8, 48, 6, 5, 8, 1, g, seed));
        seed += 1;
        check(&format!("L g {g} rows 8 mode 0, 40 slots"), &lead(48, 24, 9, 5, 8, 0, g, seed));
    }
}

/// The same on the shapes of Inkling 2 Mini (hidden 2,304, expert width 1,152, top 8), 16 experts: the plain form on
/// one row, the lead kernels as the host picks them at two and four rows.
#[test]
#[cfg_attr(debug_assertions, ignore)]
fn experts_lead_matches_on_the_model_shapes() {
    check("L model shapes, plain form", &lead(2304, 1152, 16, 8, 1, 0, 1, 91));
    check("L model shapes, 2 rows, G 2", &lead(2304, 1152, 16, 8, 2, 0, 2, 92));
    check("L model shapes, 4 rows, G 4, one shared expert", &lead(2304, 1152, 16, 8, 4, 3, 4, 93));
}

const LD: &str = "llvq-llm/kernels/moe_lead.cu";

/// Each one-site mutant of the lead kernels turns a command of `L` red.
#[test]
#[cfg_attr(debug_assertions, ignore)]
fn every_lead_mutant_is_killed() {
    let l = || vec![lead(136, 80, 24, 3, 4, 1, 2, 101), lead(136, 80, 24, 3, 4, 0, 4, 102), lead(48 + 8, 48, 6, 5, 8, 1, 4, 103), lead(136, 80, 24, 3, 3, 3, 2, 104)];
    let mutants: Vec<Mutant> = vec![
        // the slots that do not lead compute, the leaders return
        ("lead_test", vec![(LD, "if (lead_low(left) != kk) { return; }", "if (lead_low(left) == kk) { return; }")], l()),
        // the mask's second half compares the first half's ids
        ("lead_hi", vec![(LD, "sel[lane + 32u] == e", "sel[lane] == e")], l()),
        // a group counts one slot fewer than it takes (leaving the first slot on the mask is benign, it recomputes
        // that slot, so it is not listed)
        ("lead_count", vec![(LD, "u32 cnt = 1u;", "u32 cnt = 0u;")], l()),
        // every slot of a group dots the first slot's activation
        ("lead_slot", vec![(LD, "x24_load(xall + (unsigned long long)slot[p] * din", "x24_load(xall + (unsigned long long)slot[0] * din")], l()),
        // every slot of a group written at the first slot's row
        ("lead_out", vec![(LD, "((unsigned long long)mi * nsel + slot[p]) * d_out + row", "((unsigned long long)mi * nsel + slot[0]) * d_out + row")], l()),
        // the second weight row reads the first row's words
        ("lead_row", vec![(LD, "const u32* w1 = w0 + row_stride_u32;", "const u32* w1 = w0;")], l()),
        // the two scales folded before the product: another rounding
        ("lead_assoc", vec![(LD, "acc0[p] += a0 * gs0 * iv0;", "acc0[p] += a0 * (gs0 * iv0);")], l()),
        // the second row's tail at the first row's
        ("lead_tail", vec![(LD, "tail_dot_h(tail, x + nblocks * LLVQ_DIM, row + 1u, tail_w)", "tail_dot_h(tail, x + nblocks * LLVQ_DIM, row, tail_w)")], l()),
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

/// A pass of mock visits in one arena: each visit's four rings (taps `taps`, at varied positions) and its three
/// sources (products wider than the key and value columns, the attention outputs, the experts' outputs), filled
/// with distinct values. Addresses are byte offsets into the arena.
struct MockPass {
    arena: Vec<f32>,
    visits: Vec<commit_table::Visit>,
}

fn mock_pass(nv: usize, t: usize, h: usize, c: usize, taps: usize, seed: u64) -> MockPass {
    use commit_table::{RingAt, SrcAt, Visit};
    let mut arena: Vec<f32> = vec![];
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut alloc = |n: usize| -> u64 {
        let at = arena.len();
        for _ in 0..n {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            arena.push(((x >> 40) as f32) / 1024.0 - 8192.0);
        }
        // One float between buffers.
        arena.push(0.5);
        4 * at as u64
    };
    let p_stride = 3 * c + 24;
    let k1 = taps - 1;
    let mut visits = vec![];
    for i in 0..nv {
        let mut ring = |ch: usize, pos: usize| RingAt { addr: alloc(k1 * ch), taps, c: ch, pos };
        let key = ring(c, i % k1);
        let value = ring(c, (i + 1) % k1);
        let post_attn = ring(h, (i + 2) % k1);
        let post_mlp = ring(h, (i + 3) % k1);
        let products = SrcAt { addr: alloc(t * p_stride), floats: t * p_stride };
        let attn_out = SrcAt { addr: alloc(t * h), floats: t * h };
        let moe = SrcAt { addr: alloc(t * h), floats: t * h };
        visits.push(Visit { t, key, value, products, p_stride, off_k: c + 8, off_v: 2 * c + 16, post_attn, post_mlp, attn_out, moe, h });
    }
    MockPass { arena, visits }
}

/// The `K` command: the arena, the served launches of a commit of `n` rows derived from the visits alone (none when
/// `n` is 0, as the served commit launches nothing then), and `words` with `bpe` blocks a copy.
fn commit_cmd(m: &MockPass, n: usize, words: &[u32], bpe: usize) -> Vec<u8> {
    let mut floats = vec![];
    for f in &m.arena {
        floats.extend(f.to_le_bytes());
    }
    let w = |v: u64| (v / 4) as u32;
    let mut launches: Vec<[u32; 9]> = vec![];
    if n > 0 {
        for v in &m.visits {
            let (k, nn) = (v.key.taps as u32, n as u32);
            launches.push([0, w(v.key.addr), w(v.products.addr), v.key.c as u32, k, v.key.pos as u32, nn, v.p_stride as u32, v.off_k as u32]);
            launches.push([0, w(v.value.addr), w(v.products.addr), v.value.c as u32, k, v.value.pos as u32, nn, v.p_stride as u32, v.off_v as u32]);
            launches.push([1, w(v.post_attn.addr), w(v.attn_out.addr), v.h as u32, v.post_attn.taps as u32, v.post_attn.pos as u32, nn, v.h as u32, 0]);
            launches.push([1, w(v.post_mlp.addr), w(v.moe.addr), v.h as u32, v.post_mlp.taps as u32, v.post_mlp.pos as u32, nn, v.h as u32, 0]);
        }
    }
    let mut c = Cmd::new(b'K').u32s(&[m.arena.len() as u32]).bytes(&floats).u32s(&[launches.len() as u32]);
    for l in &launches {
        c = c.u32s(l);
    }
    c.u32s(&[words.len() as u32]).u32s(words).u32s(&[bpe as u32]).0
}

/// The commit of a pass as [`commit_table::plan`] builds it, one `K` command.
fn commit(nv: usize, t: usize, n: usize, h: usize, c: usize, taps: usize, seed: u64) -> Vec<u8> {
    let m = mock_pass(nv, t, h, c, taps, seed);
    let table = commit_table::plan(&m.visits, n).unwrap();
    commit_cmd(&m, n, &table.words().unwrap(), table.blocks_per_entry())
}

#[test]
fn commit_in_one_launch_matches_the_served_launches() {
    // (visits, rows, kept, hidden, key and value channels, taps): the model's taps 4, one history row, the widest
    // history the served kernels hold (8 rows), passes of 1 to 16 rows, a glue ring wider than a block.
    for (i, (nv, t, n, h, c, taps)) in [
        (5usize, 4usize, 2usize, 96usize, 40usize, 4usize),
        (3, 8, 8, 300, 64, 4),
        (4, 1, 1, 64, 16, 4),
        (2, 16, 5, 72, 24, 4),
        (2, 16, 16, 40, 16, 4),
        (3, 4, 1, 48, 16, 2),
        (2, 6, 3, 64, 32, 9),
        (3, 4, 0, 64, 32, 4),
    ]
    .into_iter()
    .enumerate()
    {
        check(&format!("K visits {nv} rows {t} kept {n} hidden {h} channels {c} taps {taps}"), &commit(nv, t, n, h, c, taps, 90 + i as u64));
    }
}

/// The comparison sees each mistake the orchestration could make in the table: a swapped visit, a family missing,
/// a count one off, the key read at the value offset.
#[test]
fn a_mistaken_commit_table_is_seen() {
    let (nv, t, n, h, c, taps) = (4, 8, 1, 96, 40, 4);
    let m = mock_pass(nv, t, h, c, taps, 7);
    let table = commit_table::plan(&m.visits, n).unwrap();
    let (words, bpe) = (table.words().unwrap(), table.blocks_per_entry());
    let wd = commit_table::COMMIT_WORDS;
    check("K unmutated", &commit_cmd(&m, n, &words, bpe));
    type Mutate = Box<dyn Fn(&mut Vec<u32>)>;
    let mutants: Vec<(&str, Mutate)> = vec![
        ("swapped visit", Box::new(move |w: &mut Vec<u32>| {
            for j in 2..4 {
                w.swap(4 * wd + j, 8 * wd + j);
            }
        })),
        ("missing family", Box::new(move |w: &mut Vec<u32>| w.truncate(w.len() - wd))),
        ("count one off", Box::new(move |w: &mut Vec<u32>| w[5 * wd + 7] += 1)),
        ("key at the value offset", Box::new(move |w: &mut Vec<u32>| w[9] = w[wd + 9])),
    ];
    for (name, mutate) in mutants {
        let mut w = words.clone();
        mutate(&mut w);
        assert!(killed(served(), &commit_cmd(&m, n, &w, bpe)), "{name}: not seen");
    }
}

#[test]
#[cfg_attr(debug_assertions, ignore)]
fn every_commit_kernel_mutant_is_killed() {
    const CM: &str = "llvq-llm/kernels/ink_commit.cu";
    let k = || vec![commit(3, 8, 2, 96, 40, 4, 91), commit(2, 4, 1, 300, 64, 4, 92)];
    let mutants: Vec<Mutant> = vec![
        // the history one row late: the off-by-one length
        ("commit_late", vec![(CM, "const unsigned int s = n + j;", "const unsigned int s = n + j + 1u;")], k()),
        // the last copy of the table skipped: a family missing
        ("commit_last", vec![(CM, "if (d >= entries) { return; }", "if (d + 1u >= entries) { return; }")], k()),
        // the ring read from row 0 instead of its oldest row
        ("commit_pos", vec![(CM, "ring[(unsigned long long)((pos + s) % k1) * c + ch]", "ring[(unsigned long long)(s % k1) * c + ch]")], k()),
        // the source read at the ring's stride
        ("commit_stride", vec![(CM, "src[(unsigned long long)(s - k1) * stride + off + ch]", "src[(unsigned long long)(s - k1) * c + off + ch]")], k()),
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

/// The commands of the 16-row texts: each row of a call of 1 to 16 rows against as many one-row steps of the served
/// kernels. The 8-row probe takes these calls up to 8 rows; past 8, only the 16-row texts hold them.
fn sixteen_cmds() -> Vec<(String, Vec<u8>)> {
    let mut v = vec![];
    for (i, t) in [1u32, 8, 9, 12, 16].into_iter().enumerate() {
        let seed = 200 + 10 * i as u64;
        v.push((format!("P rows {t}"), pre(128, 6, 3, 2, 6, 16, t, seed)));
        v.push((format!("C rows {t} commit {}", t / 2), post(256, 3, 0, 2, 40, 8, 4, 1, t, t / 2, seed + 1)));
        v.push((format!("C boundary rows {t} commit {t}"), post(256, 3, 1, 0, 40, 8, 5, 3, t, t, seed + 2)));
        v.push((format!("A full tau rows {t}"), attn(4, 1, 1, 3, 7, 0, t, t / 2, seed + 3)));
        v.push((format!("A sliding rows {t}"), attn(4, 0, 0, 1, 30, 6, t, t, seed + 4)));
        v.push((format!("H rows {t}"), head(192, 64, t, seed + 5)));
    }
    // The served slot count of a 16-row pass, 16 rows of 8 experts (128 slots), and 9 rows of 3.
    v.push(("M sixteen rows of eight experts".into(), moe(48 + 8, 24, 12, 8, 16, 260)));
    v.push(("M nine rows".into(), moe(128 + 8, 64 + 16, 5, 3, 9, 261)));
    v.push(("M eight rows".into(), moe(48 + 8, 24, 3, 2, 8, 262)));
    v
}

#[test]
fn sixteen_rows_match_one_row_steps() {
    for (name, cmd) in sixteen_cmds() {
        check_on(sixteen(), &format!("16-row texts, {name}"), &cmd);
    }
}

/// The wide experts hold the slots of any row count (their bound is the Rust side's, `fused::MOE_ROWS_MAX_SLOTS`):
/// the served probe takes 16 rows of 8 experts.
#[test]
fn wide_experts_take_sixteen_rows_on_the_served_texts() {
    check("M sixteen rows of eight experts, served texts", &moe(48 + 8, 24, 12, 8, 16, 260));
}

#[test]
#[cfg_attr(debug_assertions, ignore)]
fn every_sixteen_row_mutant_is_killed() {
    let wide = |name: &str| sixteen_cmds().into_iter().filter(|(n, _)| n.starts_with(name) && !n.ends_with(" 1") && !n.ends_with(" 8")).map(|c| c.1).collect::<Vec<_>>();
    let mutants: Vec<Mutant> = vec![
        // the log scale of rows 8 to 15 taken from rows 0 to 7: the tau index wrapped at 8
        ("tau_wrapped", vec![(AR, "const float tau = taus[t];", "const float tau = taus[t & 7u];")], wide("A full")),
        // the glue's bound one short: the last row of a 16-row call left out
        ("glue_bound_15", vec![(GR, "#define ROWS_MAX 16u", "#define ROWS_MAX 15u")], wide("C")),
        // the glue's arrays sized for 8 rows
        ("glue_sized_8", vec![(GR, "#define ROWS_MAX 16u", "#define ROWS_MAX 8u")], wide("C")),
        // the head's arrays sized for 8 rows
        ("head_sized_8", vec![(HD, "#define HEAD_ROWS_MAX 16u", "#define HEAD_ROWS_MAX 8u")], wide("H")),
        // the products of the last row read the row before it: a row index off by one past 8
        (
            "products_row_15",
            vec![(AR, "acc[t] = dot8(wv, x + (unsigned long long)t * x_stride + xo + 8u * i, acc[t]);", "acc[t] = dot8(wv, x + (unsigned long long)(t == 15u ? 14u : t) * x_stride + xo + 8u * i, acc[t]);")],
            wide("A"),
        ),
    ];
    // The 8-row texts themselves, every file sized for 8: a call of 9 to 16 rows of the attention, the glue's router
    // or the head is not theirs.
    for name in ["A full", "A sliding", "H"] {
        for cmd in wide(name) {
            assert!(killed(served(), &cmd), "the 8-row texts took a {name} call of more than 8 rows");
        }
    }
    let mut survivors = vec![];
    for (tag, edits, cmds) in &mutants {
        assert!(!cmds.is_empty(), "{tag}: no command");
        let (_tree, bin) = build16(tag, edits);
        if !cmds.iter().any(|cmd| killed(&bin, cmd)) {
            survivors.push(*tag);
        }
    }
    assert!(survivors.is_empty(), "mutants that survived: {survivors:?}");
}
