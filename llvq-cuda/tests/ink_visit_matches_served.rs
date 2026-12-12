//! Phase 1 and phase 2 of the Inkling CUDA decode step, on the Mac: each
//! lever's kernel equals, byte for byte, the served launches it stands for,
//! on the same inputs.
//!
//! `tests/host_ink_visit.cpp` runs both sides on the CPU through
//! `tests/host_grid.h`, compiled once with `-ffp-contract=off`, and writes
//! both outputs. Every output word of a lever's kernel must be written (the
//! poison count is zero).
//!
//! What this establishes: the lever's text computes the served values on a
//! correct compiler, in the same order. What it does not: what NVRTC
//! contracts (`--fmad=true`), the card's `expf` and `tanhf`.
//!
//! Each lever has mutants here, applied to a copy of the sources with an
//! exactly-once count (`common::mutant_tree`), and each must turn a command
//! red. The folds of stage A of the visit study
//! (`docs/mesures/inkling-visite-etude-2026-12-11.txt`) were tested here too
//! until 2026-12-12, when they were removed with their kernels: closed at
//! x0.930 on L40S and x0.951 on L4. The file keeps its name, which the
//! preregs cite.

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

/// The outputs of one command: the lever's unwritten words, the served
/// bytes, the lever's bytes. `None` when the process failed.
struct Run {
    unwritten: u64,
    served: Vec<u8>,
    lever: Vec<u8>,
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
    Ok(Run { unwritten, served: b[16..16 + n].to_vec(), lever: b[16 + n..].to_vec() })
}

/// The first differing f32 word, for the message.
fn first_diff(a: &[u8], b: &[u8]) -> String {
    if a.len() != b.len() {
        return format!("{} bytes served, {} lever", a.len(), b.len());
    }
    let i = a.iter().zip(b).position(|(x, y)| x != y).unwrap();
    let w = i / 4;
    let word = |v: &[u8]| u32::from_le_bytes(v[4 * w..4 * w + 4].try_into().unwrap());
    let n = a.iter().zip(b).filter(|(x, y)| x != y).count();
    format!("{n} bytes differ, first at word {w}: served {:#010x}, lever {:#010x}", word(a), word(b))
}

/// Run on the repository's sources and require the two sides equal.
fn check(name: &str, cmd: &[u8]) {
    let r = run_raw(served(), cmd).unwrap_or_else(|e| panic!("{name}: {e}"));
    assert_eq!(r.unwritten, 0, "{name}: {} words of the lever's output left at the poison", r.unwritten);
    assert!(!r.served.is_empty(), "{name}: nothing compared");
    assert!(r.served == r.lever, "{name}: {}", first_diff(&r.served, &r.lever));
}

/// Whether the mutant's run differs from the served side (or fails).
fn killed(bin: &Path, cmd: &[u8]) -> bool {
    match run_raw(bin, cmd) {
        Err(_) => true,
        Ok(r) => r.unwritten != 0 || r.served != r.lever,
    }
}

/// One mutant: a copy of the sources with `edits` applied once each, and the
/// commands that must turn red.
fn mutant_killed(tag: &str, edits: &[(&str, &str, &str)], cmds: &[Vec<u8>]) -> bool {
    let tree = common::mutant_tree("inkvisit", tag, edits);
    let bin = build(tree.path(), tag);
    cmds.iter().any(|c| killed(&bin, c))
}

/// A mutant's tag, its edits (file, text, replacement) and the commands that must turn red.
type Mutant = (&'static str, Vec<(&'static str, &'static str, &'static str)>, Vec<Vec<u8>>);

// ---- phase 1 (`proofs/preregistration-inkling-phase1-2026-12-11.md`) -------------
//
// Each of the five levers against the served launches it stands for, on the
// same inputs: `ink_p1.cu` and `moe_tetra_p1.cu`, plus the two levers that
// change only the host (`gate1`: the grain of `glue_gate_apply`; `msghoist`:
// one `glue_msg` launch for the twelve loop layers of a pass). The replays of
// `bar`, `prefetch`, `downslot`, `down2` and `gu2` were removed on 2026-12-12
// with those levers.

fn p1_hoist(h: u32, n_states: u32, nl: u32, seed: u64) -> Vec<u8> {
    Cmd::new(b'H').u32(h).u32(n_states).u32(nl).u64(seed).0
}
fn p1_top8(e: u32, k: u32, dup: u32, seed: u64) -> Vec<u8> {
    Cmd::new(b'R').u32(e).u32(k).u32(dup).f32(2.5).u64(seed).0
}
fn p1_bf(h: u32, rank: u32, n: u32, e: u32, per: u32, mode: u32, seed: u64) -> Vec<u8> {
    Cmd::new(b'B').u32(h).u32(rank).u32(n).u32(e).u32(per).u32(mode).u64(seed).0
}
/// `moe_rot_p1` as the host launches it: `nsel` blocks, no prefetch block.
fn p1_rot(n: usize, which: u32, nsel: u32, reg: u32, seed: u64) -> Vec<u8> {
    Cmd::new(b'W').bytes(&rot(n, seed)).u32(which).u32(nsel).u32(reg).u32(0).u64(seed).0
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
        check(&format!("rotreg which {which}"), &p1_rot(n, which, 8, 1, 171 + which as u64));
        check(&format!("rot off which {which}"), &p1_rot(n, which, 8, 0, 173 + which as u64));
        check(&format!("rotreg which {which}, 3 slots"), &p1_rot(n, which, 3, 1, 177 + which as u64));
    }
    // m = 64 and 32: two and one values a lane
    check("rotreg m 64", &p1_rot(64 * 3, 1, 2, 1, 179));
    check("rotreg m 32", &p1_rot(32 * 5, 0, 2, 1, 180));
    // the down rotation of a rows pass: 64 slots (8 rows of 8), the grid of
    // `moe_rows.rs` when `rotreg` is on (2026-12-12)
    check("rotreg down, 64 slots", &p1_rot(INTER as usize, 1, 64, 1, 181));
}

const P1: &str = "llvq-llm/kernels/ink_p1.cu";
const MP1: &str = "llvq-llm/kernels/moe_tetra_p1.cu";
const HG: &str = "llvq-cuda/tests/host_ink_visit.cpp";
const GL: &str = "llvq-llm/kernels/ink_glue.cu";

#[test]
#[cfg_attr(debug_assertions, ignore)]
fn every_p1_lever_has_a_killed_mutant() {
    let mutants: Vec<Mutant> = vec![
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
        ("rot_sign", vec![(MP1, "v[i] = (lane & d) == 0u ? v[i] + p : p - v[i];", "v[i] = (lane & d) == 0u ? v[i] + p : v[i] - p;")], vec![p1_rot(H as usize, 0, 8, 1, 171)]),
        // rotreg: the in-lane stages stop one short
        ("rot_inlane", vec![(MP1, "for (u32 len = 1u; len < V; len <<= 1) {", "for (u32 len = 2u; len < V; len <<= 1) {")], vec![p1_rot(H as usize, 0, 8, 1, 171)]),
        // rotreg: the sign bits of the next point
        ("rot_signbits", vec![(MP1, "v[i] = ((signbits[p >> 5] >> (p & 31u)) & 1u) ? -x : x;", "v[i] = ((signbits[(p + 1u) >> 5] >> ((p + 1u) & 31u)) & 1u) ? -x : x;")], vec![p1_rot(H as usize, 0, 8, 1, 171)]),
        // rotreg: a prefetch block launched (the grid the host passes is `nsel` blocks; one more asks for lines)
        ("rot_grid", vec![(HG, "hostgrid::launch_seq(nsel + npf, threads, [&] {", "hostgrid::launch_seq(nsel + npf + 1u, threads, [&] {")], vec![p1_rot(H as usize, 0, 8, 1, 171)]),
    ];
    let mut survivors = vec![];
    for (tag, edits, cmds) in &mutants {
        if !mutant_killed(tag, edits, cmds) {
            survivors.push(*tag);
        }
    }
    assert!(survivors.is_empty(), "mutants survived: {survivors:?} of {}", mutants.len());
}
