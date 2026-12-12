//! Stage A of `docs/mesures/inkling-visite-etude-2026-12-11.txt`, on the Mac:
//! each folded kernel of the Inkling CUDA decode step equals, byte for byte,
//! the served launches it replaces, on the same inputs.
//!
//! `tests/host_ink_visit.cpp` runs both sides on the CPU through
//! `tests/host_grid.h`, compiled once with `-ffp-contract=off`, and writes
//! both outputs. The folds and their commands:
//!
//!   - A6 `iv_msg_pre_a` against `glue_msg` then `glue_pre` (stage A): `P`.
//!   - A7 `iv_gates` against `glue_gate_down`, `glue_gate_apply`,
//!     `glue_gate_norm`: `G`, with a ticket a gate.
//!   - A8 and A1 `iv_router_top8` against `glue_router`, `glue_top8`,
//!     `glue_sel`: `T`, ties included, with a ticket.
//!   - A9 `iv_out_post_attn` against `ad_out` then `glue_post_attn`: `O`, with
//!     a ticket.
//!   - A3 `ad_finish_kv` against `ad_finish` then the two `slice_set` copies
//!     of `SlotCache::append_kv`: `F`.
//!   - A2, A5, A4 `moe_rot_in_f32`, `moe_tetra_gu_act`, `moe_tetra_down_post`
//!     against the cast and `moe_rot`, `moe_tetra_gu` and `moe_act`,
//!     `moe_tetra_down` and `glue_post_mlp`: `M`, stage by stage.
//!
//! A ticket kernel runs one CTA at a time in orders a seed permutes, at the
//! model's shapes (hidden 2,304, 128 experts, eight selected, three gates),
//! and with every CTA resident and the warps drifting apart at smaller
//! shapes. Every output word of a folded kernel must be written (the poison
//! count is zero), and every ticket counter must be back at zero.
//!
//! What this establishes: the folded text computes the served values on a
//! correct compiler, in the same order. What it does not: what NVRTC
//! contracts (`--fmad=true`), memory ordering between SMs, the card's `expf`
//! and `tanhf`. The card gate compares the logits files of the two paths
//! (`ops/jobs/inkling-visite-a.sh`).
//!
//! Each fold family has mutants here, applied to a copy of the sources with an
//! exactly-once count (`common::mutant_tree`), and each must turn a command
//! red.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;

use llvq_search::rotation::Rotation;
use llvq_search::tetra::Tetra;

mod common;
use common::repo;

const KMAX: usize = 32;
const H: u32 = 2304;
const INTER: u32 = 1152;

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
    common::compile_ok(root, &args, &root.join("llvq-cuda/tests/host_ink_visit.cpp"), &format!("host_ink_visit.cpp ({tag})"))
}

fn served() -> &'static Path {
    static B: OnceLock<PathBuf> = OnceLock::new();
    B.get_or_init(|| build(&repo(), "repository"))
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
    fn u32(mut self, v: u32) -> Self {
        self.0.extend(v.to_le_bytes());
        self
    }
    fn u64(mut self, v: u64) -> Self {
        self.0.extend(v.to_le_bytes());
        self
    }
    fn f32(mut self, v: f32) -> Self {
        self.0.extend(v.to_le_bytes());
        self
    }
    fn bytes(mut self, v: &[u8]) -> Self {
        self.0.extend_from_slice(v);
        self
    }
}

/// The rotation of width `n` as the command reads it: n, m, k, inv, threads,
/// the sign words, the padded odd block.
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
    let mut c = Cmd(vec![]).u32(n as u32).u32(m as u32).u32(k as u32).f32((1.0f64 / (m as f64).sqrt()) as f32).u32(256);
    for s in signs {
        c = c.u32(s);
    }
    for v in small {
        c = c.f32(v);
    }
    c.0
}

/// The outputs of one command: the folded side's unwritten words, the served
/// bytes, the folded bytes. `None` when the process failed.
struct Run {
    unwritten: u64,
    served: Vec<u8>,
    folded: Vec<u8>,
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
    Ok(Run { unwritten, served: b[16..16 + n].to_vec(), folded: b[16 + n..].to_vec() })
}

/// The first differing f32 word, for the message.
fn first_diff(a: &[u8], b: &[u8]) -> String {
    if a.len() != b.len() {
        return format!("{} bytes served, {} folded", a.len(), b.len());
    }
    let i = a.iter().zip(b).position(|(x, y)| x != y).unwrap();
    let w = i / 4;
    let word = |v: &[u8]| u32::from_le_bytes(v[4 * w..4 * w + 4].try_into().unwrap());
    let n = a.iter().zip(b).filter(|(x, y)| x != y).count();
    format!("{n} bytes differ, first at word {w}: served {:#010x}, folded {:#010x}", word(a), word(b))
}

/// Run on the repository's sources and require the two sides equal.
fn check(name: &str, cmd: &[u8]) {
    let r = run_raw(served(), cmd).unwrap_or_else(|e| panic!("{name}: {e}"));
    assert_eq!(r.unwritten, 0, "{name}: {} words of the folded output left at the poison", r.unwritten);
    assert!(!r.served.is_empty(), "{name}: nothing compared");
    assert!(r.served == r.folded, "{name}: {}", first_diff(&r.served, &r.folded));
}

/// Whether the mutant's run differs from the served side (or fails).
fn killed(bin: &Path, cmd: &[u8]) -> bool {
    match run_raw(bin, cmd) {
        Err(_) => true,
        Ok(r) => r.unwritten != 0 || r.served != r.folded,
    }
}

fn msg_pre(n_states: u32, nq: u32, n_pstates: u32, seed: u64, mode: u32, h: u32) -> Vec<u8> {
    Cmd::new(b'P').u32(h).u32(n_states).u32(nq).u32(n_pstates).u64(seed).u32(mode).0
}
fn gates(h: u32, rank: u32, n: u32, n_norms: u32, seed: u64, mode: u32) -> Vec<u8> {
    Cmd::new(b'G').u32(h).u32(rank).u32(n).u32(n_norms).u32(16).u64(seed).u32(mode).0
}
fn router(h: u32, e: u32, dup: u32, seed: u64, mode: u32) -> Vec<u8> {
    Cmd::new(b'T').u32(h).u32(e).u32(8).u32(dup).f32(2.5).u64(seed).u32(mode).0
}
#[allow(clippy::too_many_arguments)]
fn out_post(h: u32, din: u32, n_states: u32, boundary: u32, has_msg: u32, pos: u32, seed: u64, mode: u32) -> Vec<u8> {
    Cmd::new(b'O').u32(h).u32(din).u32(n_states).u32(boundary).u32(has_msg).u32(4).u32(pos).u64(seed).u32(mode).0
}
#[allow(clippy::too_many_arguments)]
fn finish_kv(nh: u32, nkv: u32, hd: u32, taps: u32, dynamic: u32, has_tau: u32, cap: u32, at: u32, seed: u64) -> Vec<u8> {
    Cmd::new(b'F')
        .u32(nh)
        .u32(nkv)
        .u32(hd)
        .u32(16)
        .u32(33)
        .u32(taps)
        .u32(dynamic)
        .u32(has_tau)
        .u32(1)
        .u32(taps - 2)
        .u32(cap)
        .u32(at)
        .u64(seed)
        .0
}
fn moe(hidden: u32, inter: u32, nexp: u32, nsel: u32, pos: u32, seed: u64) -> Vec<u8> {
    Cmd::new(b'M')
        .bytes(&rot(hidden as usize, seed))
        .bytes(&rot(inter as usize, seed + 1))
        .u32(hidden)
        .u32(inter)
        .u32(nexp)
        .u32(nsel)
        .u32(4)
        .u32(pos)
        .u64(seed)
        .0
}

#[test]
fn msg_pre_a_matches_glue_msg_then_pre() {
    for (seed, (ns, nq, nps)) in [(0u32, 1u32, 0u32), (2, 3, 3), (4, 1, 6), (6, 3, 2)].into_iter().enumerate() {
        check(&format!("A6 states {ns} nq {nq} prev {nps}"), &msg_pre(ns, nq, nps, 11 + seed as u64, 0, H));
    }
    check("A6 resident", &msg_pre(2, 3, 2, 19, 1, 256));
}

#[test]
fn gates_match_the_three_gate_launches() {
    for (i, (rank, n, nn)) in [(64u32, 3u32, 3u32), (40, 3, 1), (64, 1, 1), (256, 2, 3)].into_iter().enumerate() {
        check(&format!("A7 rank {rank} n {n} norms {nn}"), &gates(H, rank, n, nn, 21 + i as u64, 0));
    }
    check("A7 resident", &gates(768, 40, 2, 3, 29, 1));
}

#[test]
fn router_top8_matches_router_top8_sel() {
    for (i, dup) in [0u32, 6, 40, 128].into_iter().enumerate() {
        check(&format!("A8 dup {dup}"), &router(H, 128, dup, 31 + i as u64, 0));
        check(&format!("A8 dup {dup} resident"), &router(H, 128, dup, 35 + i as u64, 1));
    }
}

#[test]
fn out_post_attn_matches_ad_out_then_post_attn() {
    for (i, (ns, b, m)) in [(0u32, 0u32, 0u32), (2, 1, 0), (3, 0, 1), (6, 1, 1)].into_iter().enumerate() {
        check(&format!("A9 states {ns} boundary {b} msg {m}"), &out_post(H, 3072, ns, b, m, i as u32 % 3, 41 + i as u64, 0));
    }
    check("A9 resident", &out_post(128, 256, 2, 0, 1, 1, 49, 1));
}

#[test]
fn finish_kv_matches_finish_then_slice_set() {
    check("A3 sliding", &finish_kv(24, 8, 128, 4, 0, 0, 300, 17, 51));
    check("A3 full", &finish_kv(24, 8, 128, 4, 1, 1, 2048, 2047, 52));
    check("A3 first slot", &finish_kv(4, 2, 64, 3, 1, 1, 8, 0, 53));
}

#[test]
fn moe_folds_match_the_served_launches() {
    check("A2 A5 A4 model shapes", &moe(H, INTER, 12, 8, 1, 61));
    check("A2 A5 A4 with tails", &moe(128 + 8, 64 + 16, 5, 3, 2, 62));
}

/// One mutant: a copy of the sources with `edits` applied once each, and the
/// commands that must turn red.
fn mutant_killed(tag: &str, edits: &[(&str, &str, &str)], cmds: &[Vec<u8>]) -> bool {
    let tree = common::mutant_tree("inkvisit", tag, edits);
    let bin = build(tree.path(), tag);
    cmds.iter().any(|c| killed(&bin, c))
}

const V: &str = "llvq-llm/kernels/ink_visit.cu";
const AF: &str = "llvq-llm/kernels/ink_attn_fold.cu";
const MF: &str = "llvq-llm/kernels/moe_tetra_fold.cu";

/// A mutant's tag, its edits (file, text, replacement) and the commands that must turn red.
type Mutant = (&'static str, Vec<(&'static str, &'static str, &'static str)>, Vec<Vec<u8>>);

#[test]
#[cfg_attr(debug_assertions, ignore)]
fn every_fold_family_has_a_killed_mutant() {
    let mutants: Vec<Mutant> = vec![
        // A6: the message's factor from another tree
        ("a6_factor", vec![(V, "float im = inv_rms(X, h, inv_h, eps, scr, tid, lane, sg);", "float im = inv_rms(X, h, inv_h, bar_eps, scr, tid, lane, sg);")], vec![msg_pre(2, 3, 2, 13, 0, H)]),
        // A6: the pre blocks read the wrong query row
        ("a6_query", vec![(V, "u32 qi = nq == 3u ? j : 0u;\n        bar_one(queries + qi * h, src, n_states + 1u, h, inv_h, bar_eps, bar_scale, X, scr, tid, lane, sg);\n    }\n    float ix", "u32 qi = 0u;\n        bar_one(queries + qi * h, src, n_states + 1u, h, inv_h, bar_eps, bar_scale, X, scr, tid, lane, sg);\n    }\n    float ix")], vec![msg_pre(2, 3, 2, 13, 0, H)]),
        // A7: two sums of the projection in the other order
        ("a7_order", vec![(V, "for (u32 c = lane; c < h; c += 32u) { float v = X[c] * ix; acc = acc + row[c] * v; }\n        for (u32 c = lane; c < h; c += 32u) { float v = m[c] * im; acc = acc + row[h + c] * v; }", "for (u32 c = lane; c < h; c += 32u) { float v = m[c] * im; acc = acc + row[h + c] * v; }\n        for (u32 c = lane; c < h; c += 32u) { float v = X[c] * ix; acc = acc + row[c] * v; }")], vec![gates(H, 64, 3, 3, 23, 0)]),
        // A7: the first block of a gate runs the norm, before the others have gated their channels
        ("a7_ticket", vec![(V, "flag[0] = t == total - 1u ? 1u : 0u;", "flag[0] = t == 0u ? 1u : 0u;")], vec![gates(H, 64, 3, 3, 23, 0), gates(768, 40, 2, 3, 29, 1)]),
        // A7: every block runs the norm (no wait at all)
        ("a7_nowait", vec![(V, "if (flag[0] == 0u) { return false; }", "")], vec![gates(H, 64, 3, 3, 23, 0), gates(768, 40, 2, 3, 29, 1)]),
        // A7: the counter is not reset
        ("a7_reset", vec![(V, "if (threadIdx.x == 0u) { counter[0] = 0u; }", "")], vec![gates(H, 64, 3, 3, 23, 0)]),
        // A8: the ranks of a tie broken the other way
        ("a8_tie", vec![(V, "r += (kj > ki || (kj == ki && j < i)) ? 1u : 0u;", "r += (kj > ki || (kj == ki && j > i)) ? 1u : 0u;")], vec![router(H, 128, 128, 33, 0)]),
        // A1: the routing weights' bits taken before the scale
        ("a1_sel", vec![(V, "sel[k + n] = __float_as_uint(ws);", "sel[k + n] = __float_as_uint(w);")], vec![router(H, 128, 0, 31, 0)]),
        // A8: the tail reads the scores past the fence as zero, the last ticket taken first
        ("a8_ticket", vec![(V, "if (!iv_ticket(ticket, e, flag)) { return; }", "if (blockIdx.x != 0u) { return; }")], vec![router(H, 128, 0, 31, 0), router(H, 128, 0, 35, 1)]),
        // A9: the gate product in the other order inside a row
        ("a9_dot", vec![(V, "acc = acc + iv_bf_lo(w.y) * x[2];\n    acc = acc + iv_bf_hi(w.y) * x[3];", "acc = acc + iv_bf_hi(w.y) * x[3];\n    acc = acc + iv_bf_lo(w.y) * x[2];")], vec![out_post(H, 3072, 2, 1, 0, 1, 43, 0)]),
        // A9: the post-attention tail run by the first block to finish
        ("a9_ticket", vec![(V, "if (!iv_ticket(ticket, gridDim.x, flag)) { return; }", "if (!iv_ticket(ticket, gridDim.x + 1u, flag) && blockIdx.x != 0u) { return; }")], vec![out_post(H, 3072, 2, 1, 0, 1, 43, 0), out_post(128, 256, 2, 0, 1, 1, 49, 1)]),
        // A3: the key stored at the value's place
        ("a3_layout", vec![(AF, "kc[((unsigned long long)(hh * hd + c)) * cap + at] = y;", "kc[((unsigned long long)hh * cap + at) * hd + c] = y;")], vec![finish_kv(24, 8, 128, 4, 0, 0, 300, 17, 51)]),
        // A2: the input widened without the binary16 rounding
        ("a2_round", vec![(MF, "float v = rot_h2f(f2h(xin[x_off + i]));", "float v = xin[x_off + i];")], vec![moe(H, INTER, 12, 8, 1, 61)]),
        // A5: the up row's accumulator fed the gate's terms first
        ("a5_scale", vec![(MF, "acc_g += tetra48_dot(lo, hi16, tab, xs + (j - jlo) * LLVQ_DIM, gscale_g, invnorm);", "acc_g += tetra48_dot(lo, hi16, tab, xs + (j - jlo) * LLVQ_DIM, gscale_u, invnorm);")], vec![moe(H, INTER, 12, 8, 1, 61)]),
        // A5: the activation's sigmoid on the up value
        ("a5_act", vec![(MF, "float sv = 1.0f / (1.0f + expf(-gv));", "float sv = 1.0f / (1.0f + expf(-uv));")], vec![moe(H, INTER, 12, 8, 1, 61)]),
        // A4: the residual added before the convolution's scale
        ("a4_post", vec![(MF, "y[row] = __fadd_rn(residual[row], v);", "y[row] = __fadd_rn(v, __fmul_rn(residual[row], 1.0f + 1e-7f));")], vec![moe(H, INTER, 12, 8, 1, 61)]),
        // A4: the ring row not replaced
        ("a4_ring", vec![(MF, "    ring[pos * h + c] = x;\n    float o = __fadd_rn(acc, x);\n    return __fmul_rn(o, scale);\n}\n\n// `moe_rot`", "    float o = __fadd_rn(acc, x);\n    return __fmul_rn(o, scale);\n}\n\n// `moe_rot`")], vec![moe(H, INTER, 12, 8, 1, 61)]),
    ];
    let mut survivors = vec![];
    for (tag, edits, cmds) in &mutants {
        if !mutant_killed(tag, edits, cmds) {
            survivors.push(*tag);
        }
    }
    assert!(survivors.is_empty(), "mutants survived: {survivors:?} of {}", mutants.len());
}

// ---- phase 1 (`proofs/preregistration-inkling-phase1-2026-12-11.md`) -------------
//
// Each lever of phase 1 against the served launches it stands for, on the same
// inputs: `ink_p1.cu` and `moe_tetra_p1.cu`, plus the two levers that change
// only the host (`gate1`: the grain of `glue_gate_apply`; `msghoist`: one
// `glue_msg` launch for the twelve loop layers of a pass). A prefetch block
// writes nothing; the replay records every line it asks and requires each
// line of the declared ranges once, and nothing else.

#[allow(clippy::too_many_arguments)]
fn p1_glue(kind: u32, flags: u32, npf: u32, h: u32, n_states: u32, nq: u32, msg: u32, boundary: u32, seed: u64) -> Vec<u8> {
    Cmd::new(b'Q').u32(kind).u32(flags).u32(npf).u32(h).u32(n_states).u32(nq).u32(msg).u32(boundary).u64(seed).0
}
fn p1_hoist(h: u32, n_states: u32, nl: u32, seed: u64) -> Vec<u8> {
    Cmd::new(b'H').u32(h).u32(n_states).u32(nl).u64(seed).0
}
fn p1_top8(e: u32, k: u32, dup: u32, seed: u64) -> Vec<u8> {
    Cmd::new(b'R').u32(e).u32(k).u32(dup).f32(2.5).u64(seed).0
}
fn p1_bf(h: u32, rank: u32, n: u32, e: u32, per: u32, mode: u32, seed: u64) -> Vec<u8> {
    Cmd::new(b'B').u32(h).u32(rank).u32(n).u32(e).u32(per).u32(mode).u64(seed).0
}
fn p1_rot(n: usize, which: u32, nsel: u32, reg: u32, npf: u32, seed: u64) -> Vec<u8> {
    Cmd::new(b'W').bytes(&rot(n, seed)).u32(which).u32(nsel).u32(reg).u32(npf).u64(seed).0
}
fn p1_down(hidden: u32, inter: u32, nsel: u32, rpb: u32, seed: u64) -> Vec<u8> {
    Cmd::new(b'D').u32(hidden).u32(inter).u32(nsel).u32(rpb).u64(seed).0
}

/// The glue cases of `bar` and `prefetch`: pre without and with messages, with
/// 0 to 6 block states and 1 or 3 queries; post with and without a boundary and
/// a message; the messages.
fn p1_glue_cases(flags: u32, npf: u32) -> Vec<(String, Vec<u8>)> {
    let mut v = vec![];
    for (i, (ns, nq, msg)) in [(0u32, 0u32, 0u32), (0, 1, 0), (2, 3, 0), (4, 1, 0), (6, 3, 2), (3, 3, 2)].into_iter().enumerate() {
        v.push((format!("pre states {ns} nq {nq} msg {msg}"), p1_glue(0, flags, npf, H, ns, nq, msg, 0, 101 + i as u64)));
    }
    for (i, (ns, b, msg)) in [(0u32, 0u32, 0u32), (2, 1, 0), (3, 0, 2), (6, 1, 2), (5, 0, 0)].into_iter().enumerate() {
        v.push((format!("post states {ns} boundary {b} msg {msg}"), p1_glue(1, flags, npf, H, ns, 0, msg, b, 111 + i as u64)));
    }
    if npf == 0 {
        for (i, ns) in [0u32, 3, 6].into_iter().enumerate() {
            v.push((format!("msg states {ns}"), p1_glue(2, flags, 0, H, ns, 0, 0, 0, 121 + i as u64)));
        }
    }
    v
}

#[test]
fn p1_glue_flags_off_match_the_served_glue() {
    for (name, c) in p1_glue_cases(0, 0) {
        check(&format!("p1 off, {name}"), &c);
    }
}

#[test]
fn p1_bar_matches_the_served_glue() {
    for (name, c) in p1_glue_cases(1, 0) {
        check(&format!("bar, {name}"), &c);
    }
    check("bar, small width", &p1_glue(0, 1, 0, 96, 5, 3, 0, 0, 131));
}

#[test]
fn p1_prefetch_blocks_change_no_glue_bit_and_cover_their_ranges() {
    for (name, c) in p1_glue_cases(2, 3) {
        check(&format!("prefetch, {name}"), &c);
    }
    for (name, c) in p1_glue_cases(3, 1) {
        check(&format!("bar and prefetch, {name}"), &c);
    }
}

#[test]
fn p1_msghoist_matches_one_launch_a_layer() {
    check("msghoist, 12 layers, 3 states", &p1_hoist(H, 3, 12, 141));
    check("msghoist, 12 layers, 0 states", &p1_hoist(H, 0, 12, 142));
    check("msghoist, 3 layers, 6 states", &p1_hoist(512, 6, 3, 143));
}

#[test]
fn p1_top8_matches_glue_top8() {
    for (i, dup) in [0u32, 6, 40, 128].into_iter().enumerate() {
        check(&format!("top8 dup {dup}"), &p1_top8(128, 8, dup, 151 + i as u64));
    }
    check("top8, 70 experts, k 3", &p1_top8(70, 3, 9, 159));
}

#[test]
fn p1_bf16_weights_and_gate_grain_match_the_f32_kernels() {
    check("bf16w, three gates", &p1_bf(H, 64, 3, 128, 16, 0, 161));
    check("bf16w, one gate, grain 1", &p1_bf(H, 64, 1, 128, 1, 0, 162));
    check("bf16w, rank 40", &p1_bf(768, 40, 2, 70, 16, 0, 163));
    check("gate1, three gates", &p1_bf(H, 64, 3, 8, 1, 1, 164));
    check("gate1, rank 40, grain 3", &p1_bf(770, 40, 2, 8, 3, 1, 165));
}

#[test]
fn p1_rotations_match_moe_rot() {
    for (which, n) in [(0u32, H as usize), (1, INTER as usize)] {
        check(&format!("rotreg which {which}"), &p1_rot(n, which, 8, 1, 0, 171 + which as u64));
        check(&format!("rot off which {which}"), &p1_rot(n, which, 8, 0, 0, 173 + which as u64));
        check(&format!("rot prefetch which {which}"), &p1_rot(n, which, 8, 0, 5, 175 + which as u64));
        check(&format!("rotreg and prefetch which {which}"), &p1_rot(n, which, 3, 1, 2, 177 + which as u64));
    }
    // m = 64 and 32: two and one values a lane
    check("rotreg m 64", &p1_rot(64 * 3, 1, 2, 1, 0, 179));
    check("rotreg m 32", &p1_rot(32 * 5, 0, 2, 1, 0, 180));
    // the down rotation of a rows pass: 64 slots (8 rows of 8), the grid of
    // `moe_rows.rs` when `rotreg` is on (2026-12-12)
    check("rotreg down, 64 slots", &p1_rot(INTER as usize, 1, 64, 1, 0, 181));
}

#[test]
fn p1_down_slot_matches_moe_tetra_down() {
    check("downslot model shapes", &p1_down(H, INTER, 8, 8, 181));
    check("downslot tail and ragged rows", &p1_down(128 + 8, 64 + 16, 3, 5, 182));
}

const P1: &str = "llvq-llm/kernels/ink_p1.cu";
const MP1: &str = "llvq-llm/kernels/moe_tetra_p1.cu";
const HG: &str = "llvq-cuda/tests/host_ink_visit.cpp";
const GL: &str = "llvq-llm/kernels/ink_glue.cu";

#[test]
#[cfg_attr(debug_assertions, ignore)]
fn every_p1_lever_has_a_killed_mutant() {
    let pre_msg = p1_glue(0, 1, 0, H, 3, 3, 2, 0, 103);
    let post = p1_glue(1, 1, 0, H, 3, 1, 0, 0, 113);
    let mutants: Vec<Mutant> = vec![
        // bar: a dot fed the square sums' factors of the next source
        ("bar_inv", vec![(P1, "if (i < n) { float s = src[i][c] * inv[i]; a[i] = a[i] + qc * s; }", "if (i < n) { float s = src[i][c] * inv[i + 1u < n ? i + 1u : i]; a[i] = a[i] + qc * s; }")], vec![pre_msg.clone(), post.clone()]),
        // bar: the second source's weight moved after its tree
        ("bar_w", vec![(P1, "            t = wsum(t);\n            w[i] = t * scale;", "            t = wsum(t) + (i == 1u ? 1e-3f : 0.0f);\n            w[i] = t * scale;")], vec![pre_msg.clone(), post.clone()]),
        // bar: the epsilon of the norms, not the block residual's
        ("bar_eps", vec![(P1, "            ms = ms + eps;\n            inv[i]", "            ms = ms + 2.0f * eps;\n            inv[i]")], vec![pre_msg.clone(), post.clone()]),
        // prefetch: one working block too few (pre)
        ("pf_nwork", vec![(P1, "    if (blockIdx.x >= nwork) {", "    if (blockIdx.x + 1u >= nwork) {")], vec![p1_glue(0, 2, 3, H, 2, 3, 0, 0, 191)]),
        // prefetch: the last line of each range left out
        ("pf_lines", vec![(P1, "a < a1; a += step", "a + 128ull < a1; a += step")], vec![p1_glue(1, 2, 3, H, 2, 0, 0, 1, 192)]),
        // prefetch: the block stride ignores the other prefetch blocks
        ("pf_stride", vec![(P1, "const unsigned long long step = 128ull * (unsigned long long)nb * (unsigned long long)blockDim.x;", "const unsigned long long step = 128ull * (unsigned long long)blockDim.x;")], vec![p1_glue(1, 2, 3, H, 2, 0, 0, 1, 192)]),
        // prefetch, experts: the line count without its spare line
        ("pf_moe_lines", vec![(MP1, "        const unsigned long long lines = ((pf_bytes + 127ull) >> 7) + 1ull;", "        const unsigned long long lines = (pf_bytes + 127ull) >> 7;")], vec![p1_rot(H as usize, 0, 8, 0, 5, 175)]),
        // prefetch, experts: the matrix of the wrong slot
        ("pf_moe_slot", vec![(MP1, "const u32 kk = (u32)(rg / nmat);", "const u32 kk = (u32)(rg % nsel);")], vec![p1_rot(H as usize, 0, 8, 0, 5, 175)]),
        // top8: the ballot's prefix counts the lane itself
        ("top8_prefix", vec![(P1, "IDX[cnt + __popc(mask & ((1u << tid) - 1u))] = i;", "IDX[cnt + __popc(mask & (1u << tid))] = i;")], vec![p1_top8(128, 8, 0, 151), p1_top8(128, 8, 40, 153)]),
        // top8: the sum in descending id order
        ("top8_order", vec![(P1, "for (u32 n = 0; n < k; n++) { sum = __fadd_rn(sum, scores[IDX[n]]); }", "for (u32 n = k; n > 0u; n--) { sum = __fadd_rn(sum, scores[IDX[n - 1u]]); }")], vec![p1_top8(128, 8, 0, 151), p1_top8(128, 8, 6, 152)]),
        // top8: the margin's two values swapped
        ("top8_margin", vec![(P1, "out[e + k] = LN[0] - LN[1];", "out[e + k] = LN[1] - LN[0];")], vec![p1_top8(128, 8, 0, 151)]),
        // bf16w: the word widened from its high byte only
        ("bf_widen", vec![(P1, "return __uint_as_float((u32)v << 16);", "return __uint_as_float(((u32)v & 0xff80u) << 16);")], vec![p1_bf(H, 64, 3, 128, 16, 0, 161)]),
        // bf16w: the router row of the next expert
        ("bf_router", vec![(P1, "const unsigned short* row = router_w + e * h;", "const unsigned short* row = router_w + (e + 1u < experts ? e + 1u : e) * h;")], vec![p1_bf(H, 64, 3, 128, 16, 0, 161)]),
        // gate1: the grain read as 16 whatever the host passes
        ("gate1_grain", vec![(GL, "const u32 c0 = (s % groups) * per;", "const u32 c0 = (s % groups) * (per < 16u ? 16u : per);")], vec![p1_bf(H, 64, 3, 8, 1, 1, 164)]),
        // msghoist: the hoisted launch one block short (the lever is host code; this proves the replay sees a missing layer)
        ("hoist_grid", vec![(HG, "hostgrid::launch_seq(4 * nl, GLUE_TG, [&] {", "hostgrid::launch_seq(4 * nl - 1, GLUE_TG, [&] {")], vec![p1_hoist(H, 3, 12, 141)]),
        // rotreg: the upper lane keeps b - a
        ("rot_sign", vec![(MP1, "v[i] = (lane & d) == 0u ? v[i] + p : p - v[i];", "v[i] = (lane & d) == 0u ? v[i] + p : v[i] - p;")], vec![p1_rot(H as usize, 0, 8, 1, 0, 171)]),
        // rotreg: the in-lane stages stop one short
        ("rot_inlane", vec![(MP1, "for (u32 len = 1u; len < V; len <<= 1) {", "for (u32 len = 2u; len < V; len <<= 1) {")], vec![p1_rot(H as usize, 0, 8, 1, 0, 171)]),
        // rotreg: the sign bits of the next point
        ("rot_signbits", vec![(MP1, "v[i] = ((signbits[p >> 5] >> (p & 31u)) & 1u) ? -x : x;", "v[i] = ((signbits[(p + 1u) >> 5] >> ((p + 1u) & 31u)) & 1u) ? -x : x;")], vec![p1_rot(H as usize, 0, 8, 1, 0, 171)]),
        // downslot: the slots added from the last
        ("down_order", vec![(MP1, "for (u32 s = 0; s < nsel; s++) { out = __fadd_rn(out, P[threadIdx.x * nsel + s]); }", "for (u32 s = nsel; s > 0u; s--) { out = __fadd_rn(out, P[threadIdx.x * nsel + s - 1u]); }")], vec![p1_down(H, INTER, 8, 8, 181)]),
        // downslot: the weight of the next slot
        ("down_weight", vec![(MP1, "const float w = __uint_as_float(sel[nsel + kk]);", "const float w = __uint_as_float(sel[nsel + (kk + 1u) % nsel]);")], vec![p1_down(H, INTER, 8, 8, 181)]),
        // downslot: the staged activation of slot 0 for every slot
        ("down_stage", vec![(MP1, "const float* xk = xs + kk * nb;", "const float* xk = xs;")], vec![p1_down(H, INTER, 8, 8, 181)]),
    ];
    let mut survivors = vec![];
    for (tag, edits, cmds) in &mutants {
        if !mutant_killed(tag, edits, cmds) {
            survivors.push(*tag);
        }
    }
    assert!(survivors.is_empty(), "mutants survived: {survivors:?} of {}", mutants.len());
}

// ---- phase 2: the expert matrices with memory in flight (`down2`, `gu2`) ----

fn p2_expert(hidden: u32, inter: u32, nsel: u32, seed: u64) -> Vec<u8> {
    Cmd::new(b'E').u32(hidden).u32(inter).u32(nsel).u64(seed).0
}

#[test]
fn p2_gu2_and_down2_match_the_served_expert_kernels() {
    check("gu2 down2 model shapes", &p2_expert(H, INTER, 8, 201));
    check("gu2 down2 tails, 3 experts", &p2_expert(128 + 8, 64 + 16, 3, 202));
    check("gu2 down2 one expert", &p2_expert(H, INTER, 1, 203));
    check("gu2 down2 wide rows, 5 experts", &p2_expert(4096 + 16, 2048 + 8, 5, 204));
}

#[test]
#[cfg_attr(debug_assertions, ignore)]
fn every_p2_lever_has_a_killed_mutant() {
    let model = p2_expert(H, INTER, 8, 201);
    let tails = p2_expert(128 + 8, 64 + 16, 3, 202);
    let mutants: Vec<Mutant> = vec![
        // down2: the last expert's words never loaded
        ("down2_loads", vec![(MP1, "if (kk < nsel) { f1r_load(wrow[kk], j, lo[kk], hi16[kk]); }", "if (kk + 1u < nsel) { f1r_load(wrow[kk], j, lo[kk], hi16[kk]); }")], vec![model.clone()]),
        // down2: every expert reads the first expert's activations
        ("down2_x", vec![(MP1, "tab, xall + (unsigned long long)kk * d_in + j * LLVQ_DIM, gsc[kk], invnorm);", "tab, xall + j * LLVQ_DIM, gsc[kk], invnorm);")], vec![model.clone()]),
        // down2: the routing weight of the next expert
        ("down2_weight", vec![(MP1, "                float w = __uint_as_float(sel[nsel + kk]);", "                float w = __uint_as_float(sel[nsel + (kk + 1u) % nsel]);")], vec![model.clone()]),
        // down2: the experts added from the last
        ("down2_order", vec![(MP1, "    for (u32 kk = 0; kk < DOWN2_MAX; ++kk) {\n        if (kk < nsel) {\n            const float a = warp_sum(acc[kk]);", "    for (u32 q = 0; q < DOWN2_MAX; ++q) {\n        const u32 kk = DOWN2_MAX - 1u - q;\n        if (kk < nsel) {\n            const float a = warp_sum(acc[kk]);")], vec![model.clone()]),
        // gu2: the second row reads the first row's words
        ("gu2_stride", vec![(MP1, "const u32* w1 = w0 + row_stride_u32;", "const u32* w1 = w0;")], vec![model.clone()]),
        // gu2: the second row's tail of the first row
        ("gu2_tail", vec![(MP1, "float tv1 = tail_dot_h(tail, x + nblocks * LLVQ_DIM, row + 1u, tail_w);", "float tv1 = tail_dot_h(tail, x + nblocks * LLVQ_DIM, row, tail_w);")], vec![tails.clone()]),
        // gu2: each lane's blocks summed from the last
        ("gu2_order", vec![(MP1, "    for (u32 j = lane; j < nblocks; j += 32u) {\n        u32 lo0, hi0, lo1, hi1;", "    for (u32 jj = lane; jj < nblocks; jj += 32u) {\n        const u32 j = lane + (nblocks - 1u - lane) / 32u * 32u - (jj - lane);\n        u32 lo0, hi0, lo1, hi1;")], vec![model.clone()]),
    ];
    let mut survivors = vec![];
    for (tag, edits, cmds) in &mutants {
        if !mutant_killed(tag, edits, cmds) {
            survivors.push(*tag);
        }
    }
    assert!(survivors.is_empty(), "mutants survived: {survivors:?} of {}", mutants.len());
}
