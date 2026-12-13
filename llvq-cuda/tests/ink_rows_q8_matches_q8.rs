//! The int8 attention rows of the several-row step (`--spec` and `--rows-ab`
//! with `--attn-q8 on`) on the Mac: `ad_products_rows_q8` and `ad_out_rows_q8`
//! (`llvq-llm/kernels/ink_attn_rows_q8.cu`) write, for every row t, the bytes
//! T launches of the one-row `ad_products_q8` and `ad_out_q8`
//! (`ink_attn_q8.cu`, the kernels of `--attn-q8 on`) write on row t's input.
//! So the verification rows read the same int8 values, in the same order, as
//! the plain q8 decode they are gated against.
//!
//! `tests/host_ink_rows_q8.cpp` runs both sides on the CPU through
//! `tests/host_grid.h` (32-lane warps, real shuffles, `-ffp-contract=off`).
//! What it does not establish: what NVRTC contracts, the card's
//! `cvt.f32.f16`, timing; the card's token gate of `inkrun --spec` does.
//! Every edit of the mutant list is applied to a copy with an exactly-once
//! count (`common::mutant_tree`) and must turn a case red.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;

mod common;
use common::repo;

// The 16-row texts (`--rows-max 16`): the edits the model applies to the 8-row files, by path.
#[path = "../../llvq-llm/src/inkling/rows16.rs"]
#[allow(dead_code)]
mod rows16;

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
    common::compile_ok(root, &args, &root.join("llvq-cuda/tests/host_ink_rows_q8.cpp"), &format!("host_ink_rows_q8.cpp ({tag})"))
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

/// Codes over the full byte range and one binary16 (scale, bias) pair a group
/// of 64: scales of 2^-14 to 2^-5 with a few subnormal ones, biases of either sign.
fn q8(rows: u32, cols: u32, seed: u64, out: &mut Vec<u8>) {
    let mut r = Rng(seed);
    out.extend((0..rows as usize * cols as usize).map(|_| (r.next() & 0xff) as u8));
    for _ in 0..rows as usize * cols as usize / 64 {
        let s: u16 = if r.next().is_multiple_of(13) { 1 + (r.next() % 1000) as u16 } else { (((1 + r.next() % 10) << 10) | (r.next() % 1024)) as u16 };
        let b: u16 = (((r.next() & 1) << 15) | ((1 + r.next() % 9) << 10) | (r.next() % 1024)) as u16;
        out.extend((s as u32 | (b as u32) << 16).to_le_bytes());
    }
}

fn floats(n: usize, seed: u64, out: &mut Vec<u8>, map: impl Fn(f64) -> f64) {
    let mut r = Rng(seed);
    for i in 0..n {
        let v = (r.unit() - 0.5) * if i % 61 == 0 { 40.0 } else { 2.0 };
        out.extend((map(v) as f32).to_le_bytes());
    }
}

fn u32s(v: &[u32], out: &mut Vec<u8>) {
    for x in v {
        out.extend(x.to_le_bytes());
    }
}

struct Case {
    name: String,
    cmd: Vec<u8>,
}

/// `t` rows of products, three inputs a row (`nout` 3) or one (`nout` 1),
/// the rows' inputs `x_stride` apart.
fn products(h: u32, rows: u32, q_rows: u32, k_rows: u32, t: u32, nout: u32, seed: u64) -> Case {
    let (xk, xv) = if nout == 3 { (h, 2 * h) } else { (0, 0) };
    let stride = nout * h;
    let mut cmd = vec![b'P'];
    u32s(&[h, rows, q_rows, k_rows, t, stride, xk, xv], &mut cmd);
    floats((t * stride) as usize, seed + 1, &mut cmd, |v| v);
    q8(rows, h, seed, &mut cmd);
    Case { name: format!("products h {h} rows {rows} q {q_rows} k {k_rows} t {t} nout {nout}"), cmd }
}

/// `t` rows of the output projection; the attention outputs and the gates at
/// different strides, as `stage_out_rows` passes them.
fn out(din: u32, rows: u32, t: u32, av_stride: u32, g_stride: u32, seed: u64) -> Case {
    let mut cmd = vec![b'O'];
    u32s(&[din, rows, t, av_stride, g_stride], &mut cmd);
    floats((t * av_stride) as usize, seed + 1, &mut cmd, |v| v);
    floats((t * g_stride) as usize, seed + 2, &mut cmd, |v| 1.0 / (1.0 + (-v).exp()));
    q8(rows, din, seed, &mut cmd);
    Case { name: format!("out din {din} rows {rows} t {t} strides {av_stride} {g_stride}"), cmd }
}

/// (poisoned rows words, poisoned one-row words, rows output, one-row outputs)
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

/// The probe of the 16-row texts: [`rows16::EDITS`] then `more`, each once.
fn build16(tag: &str, more: &[(&'static str, &'static str, &'static str)]) -> (common::Tree, PathBuf) {
    let edits: Vec<(&str, &str, &str)> = rows16::EDITS.iter().copied().chain(more.iter().copied()).collect();
    let tree = common::mutant_tree("inkrowsq8", &format!("rows16_{tag}"), &edits);
    let bin = build(tree.path(), &format!("rows16 {tag}"));
    (tree, bin)
}

fn sixteen() -> &'static Path {
    static B: OnceLock<(common::Tree, PathBuf)> = OnceLock::new();
    &B.get_or_init(|| build16("repository", &[])).1
}

fn check(c: &Case) {
    check_on(served(), c)
}

fn check_on(bin: &Path, c: &Case) {
    let (a, b, rows, one) = run(bin, &c.cmd).unwrap_or_else(|e| panic!("{}: {e}", c.name));
    assert_eq!(b, 0, "{}: {b} one-row output words never written", c.name);
    assert_eq!(a, 0, "{}: {a} rows output words never written", c.name);
    let diff: Vec<usize> = (0..rows.len()).filter(|&i| rows[i] != one[i]).collect();
    assert!(
        diff.is_empty(),
        "{}: {} words of the rows kernel differ from the one-row kernel's, first at {}: {:e} against {:e}",
        c.name,
        diff.len(),
        diff[0],
        f32::from_bits(rows[diff[0]]),
        f32::from_bits(one[diff[0]])
    );
}

/// A mutant turns a case red when the rows output is incomplete or differs
/// from the one-row outputs of the same run.
fn killed(bin: &Path, c: &Case) -> bool {
    match run(bin, &c.cmd) {
        Err(_) => true,
        Ok((a, b, rows, one)) => a != 0 || b != 0 || rows != one,
    }
}

fn product_cases() -> Vec<Case> {
    vec![
        // the model's width, three inputs a row, the eight rows of K = 7; rows not a multiple of 8
        products(H, 37, 12, 9, 8, 3, 11),
        // four rows of K = 3, one input a row
        products(H, 21, 7, 7, 4, 1, 12),
        // 132 chunks: lanes 0-3 take a tail chunk; one row
        products(64 * 33, 19, 5, 7, 1, 3, 13),
        // 12 chunks: lanes 12-31 hold nothing; six rows
        products(192, 9, 3, 3, 6, 3, 14),
    ]
}

fn out_cases() -> Vec<Case> {
    vec![
        // the model's wo, eight rows, the gates at the finish's stride
        out(DIN, 24, 8, DIN + 64, DIN + 320, 21),
        // 68 chunks, tail lanes; three rows; rows not a multiple of 8
        out(1088, 13, 3, 1088, 1600, 22),
        // one row
        out(DIN, 9, 1, DIN, DIN + 8, 23),
    ]
}

#[test]
fn products_rows_equal_the_one_row_kernel() {
    for c in product_cases() {
        check(&c);
    }
}

#[test]
fn out_rows_equal_the_one_row_kernel() {
    for c in out_cases() {
        check(&c);
    }
}

/// The same case through the wide form (`p`, `o`): packed rows, 16-byte loads.
fn wide(mut c: Case) -> Case {
    c.cmd[0] = c.cmd[0].to_ascii_lowercase();
    c.name = format!("wide {}", c.name);
    c
}

#[test]
fn wide_rows_equal_the_one_row_kernel() {
    for c in product_cases().into_iter().chain(out_cases()) {
        check(&wide(c));
    }
}

/// The same case through the dequantize-once form (`d`, `e`): packed rows,
/// each chunk's weights formed once for the rows.
fn once(mut c: Case) -> Case {
    c.cmd[0] = if c.cmd[0] == b'P' { b'd' } else { b'e' };
    c.name = format!("once {}", c.name);
    c
}

#[test]
fn once_rows_equal_the_one_row_kernel() {
    for c in product_cases().into_iter().chain(out_cases()) {
        check(&once(c));
    }
}

/// The same output case with the gate pack folded (lead D): `f` (int8 wide),
/// `g` (int8 dequantize-once), against the pack then the served wide kernel.
fn folded(mut c: Case, tag: u8) -> Case {
    assert_eq!(c.cmd[0], b'O');
    c.cmd[0] = tag;
    c.name = format!("folded {} {}", tag as char, c.name);
    c
}

/// The BF16 twin of [`folded`] (`b`): `ad_out_rows_wg` against the pack then `ad_out_rows_w`, BF16 weights over
/// the range of the floats the cases draw.
fn folded_bf16(din: u32, rows: u32, t: u32, av_stride: u32, g_stride: u32, seed: u64) -> Case {
    let mut cmd = vec![b'b'];
    u32s(&[din, rows, t, av_stride, g_stride], &mut cmd);
    floats((t * av_stride) as usize, seed + 1, &mut cmd, |v| v);
    floats((t * g_stride) as usize, seed + 2, &mut cmd, |v| 1.0 / (1.0 + (-v).exp()));
    let mut w = vec![];
    floats((rows * din) as usize, seed + 3, &mut w, |v| v * 0.1);
    for f in w.chunks(4) {
        cmd.extend(&f[2..4]);
    }
    Case { name: format!("folded bf16 din {din} rows {rows} t {t} strides {av_stride} {g_stride}"), cmd }
}

/// The products case on the unpacked rows (`x`, lead D: the x pack skipped).
fn unpacked(mut c: Case) -> Case {
    assert_eq!(c.cmd[0], b'P');
    c.cmd[0] = b'x';
    c.name = format!("unpacked {}", c.name);
    c
}

fn fold_cases() -> Vec<Case> {
    let mut v = vec![];
    for tag in [b'f', b'g'] {
        v.extend(out_cases().into_iter().map(|c| folded(c, tag)));
    }
    v.push(folded_bf16(DIN, 24, 8, DIN + 64, DIN + 320, 31));
    v.push(folded_bf16(1088, 13, 3, 1088, 1600, 32));
    v.push(folded_bf16(DIN, 9, 1, DIN, DIN + 8, 33));
    v.extend(product_cases().into_iter().map(unpacked));
    v
}

#[test]
fn folded_packs_equal_the_packed_forms() {
    for c in fold_cases() {
        check(&c);
    }
}

#[test]
#[cfg_attr(debug_assertions, ignore)]
fn every_fold_kernel_has_a_killed_mutant() {
    const F: &str = "llvq-llm/kernels/ink_attn_rows_fold.cu";
    let f = || vec![folded(out(DIN, 24, 8, DIN + 64, DIN + 320, 21), b'f')];
    let g = || vec![folded(out(DIN, 24, 8, DIN + 64, DIN + 320, 21), b'g')];
    let b = || vec![folded_bf16(DIN, 24, 8, DIN + 64, DIN + 320, 31)];
    let mutants: Vec<Mutant> = vec![
        // the gate left out of the eight-wide load
        ("f_gate8", vec![(F, "x[k] = __fmul_rn(av[k], gv[k]); }\n}\n\n// Sixteen", "x[k] = av[k]; }\n}\n\n// Sixteen")], b()),
        // the sixteen-wide load pairs each value with another gate of its chunk
        ("f_gate16", vec![(F, "x[k] = __fmul_rn(av[k], gv[k]); }\n}\n\n// `ad_out_rows_w`", "x[k] = __fmul_rn(av[k], gv[15u - k]); }\n}\n\n// `ad_out_rows_w`")], f()),
        // the gates read at the attention outputs' stride
        ("f_g_stride_w", vec![(F, "gate + (unsigned long long)t * g_stride + 8u * i", "gate + (unsigned long long)t * a_stride + 8u * i")], b()),
        ("f_g_stride_q8w", vec![(F, "gate + (unsigned long long)t * g_stride + 16u * i, x);", "gate + (unsigned long long)t * a_stride + 16u * i, x);")], f()),
        ("f_g_stride_q8d", vec![(F, "gate + 16u * i + (unsigned long long)t * g_stride, xs);", "gate + 16u * i + (unsigned long long)t * a_stride, xs);")], g()),
        // every row reads row 0's attention output
        ("f_a_row_q8d", vec![(F, "xg16_load(a + 16u * i + (unsigned long long)t * a_stride,", "xg16_load(a + 16u * i,")], g()),
        // the last row never stored
        ("f_nrows_q8w", vec![(F, "if (lane == 0u) { out[(unsigned long long)t * rows + r] = s; }\n        }\n    }\n}\n\n// `ad_out_rows_q8d`", "if (lane == 0u && t + 1u < nrows) { out[(unsigned long long)t * rows + r] = s; }\n        }\n    }\n}\n\n// `ad_out_rows_q8d`")], f()),
        // the chain in another order
        ("f_order_q8d", vec![(F, "acc[t] = q8_fma16(wq, xs, acc[t]);", "acc[t] = acc[t] + q8_fma16(wq, xs, 0.0f);")], g()),
    ];
    let mut survivors = vec![];
    for (tag, edits, cases) in &mutants {
        let tree = common::mutant_tree("inkfold", tag, edits);
        let bin = build(tree.path(), tag);
        if !cases.iter().any(|c| killed(&bin, c)) {
            survivors.push(*tag);
        }
    }
    assert!(survivors.is_empty(), "mutants survived: {survivors:?} of {}", mutants.len());
}

const R: &str = "llvq-llm/kernels/ink_attn_rows_q8.cu";
const RB: &str = "llvq-llm/kernels/ink_attn_rows.cu";

/// A mutant's tag, its edits (file, text, replacement) and the cases that must turn red.
type Mutant = (&'static str, Vec<(&'static str, &'static str, &'static str)>, Vec<Case>);

#[test]
#[cfg_attr(debug_assertions, ignore)]
fn every_rows_q8_kernel_has_a_killed_mutant() {
    let p = || vec![products(H, 37, 12, 9, 8, 3, 11), products(H, 21, 7, 7, 4, 1, 12)];
    let o = || vec![out(DIN, 24, 8, DIN + 64, DIN + 320, 21), out(1088, 13, 3, 1088, 1600, 22)];
    let pw = || p().into_iter().map(wide).collect::<Vec<_>>();
    let ow = || o().into_iter().map(wide).collect::<Vec<_>>();
    let pd = || p().into_iter().map(once).collect::<Vec<_>>();
    let od = || o().into_iter().map(once).collect::<Vec<_>>();
    let mutants: Vec<Mutant> = vec![
        // the wide products: every row reads row 0's input
        ("w_row_stride", vec![(R, "x16_load(x + (unsigned long long)t * x_stride + xo + 16u * i, xv16);", "x16_load(x + xo + 16u * i, xv16);")], pw()),
        // the wide load swaps two activations of a chunk
        ("w_x16", vec![(R, "x[4u * i + 2u] = v.z;", "x[4u * i + 2u] = v.w;")], pw()),
        // the wide output projection: every row reads row 0's packed row
        ("w_out_row", vec![(R, "x16_load(xg + (unsigned long long)t * din + 16u * i, x);", "x16_load(xg + 16u * i, x);")], ow()),
        // the pack takes the gates at the attention outputs' stride
        ("w_pack_stride", vec![(RB, "b[(unsigned long long)t * b_stride + c]", "b[(unsigned long long)t * a_stride + c]")], ow()),
        // the key rows read the value input
        ("select", vec![(R, "(r < q_rows + k_rows ? xk_off : xv_off)", "(r <= q_rows + k_rows ? xk_off : xv_off)")], p()),
        // every row reads the query input
        ("input_off", vec![(R, "q8_dot16(w, p, x + (unsigned long long)t * x_stride + xo + 16u * i", "q8_dot16(w, p, x + (unsigned long long)t * x_stride + 16u * i")], p()),
        // every row reads row 0's input
        ("row_stride", vec![(R, "q8_dot16(w, p, x + (unsigned long long)t * x_stride + xo + 16u * i", "q8_dot16(w, p, x + xo + 16u * i")], p()),
        // the pair of the group one chunk later
        ("group", vec![(R, "const u32 p = pr[i >> 2];", "const u32 p = pr[(i + 1u) >> 2];")], p()),
        // the last row never computed
        ("nrows", vec![(R, "if (t < nrows) { acc[t] = q8_dot16(w, p,", "if (t + 1u < nrows) { acc[t] = q8_dot16(w, p,")], p()),
        // lane 0's partial sum stored, the butterfly skipped
        ("wsum", vec![(R, "if (lane == 0u) { out[(unsigned long long)t * rows + r] = a; }", "if (lane == 0u) { out[(unsigned long long)t * rows + r] = acc[t]; }")], p()),
        // the gate left out
        ("gate", vec![(R, "xg[u] = __fmul_rn(a[u], g[u]);", "xg[u] = a[u];")], o()),
        // the gates read at the attention outputs' stride
        ("g_stride", vec![(R, "gate + (unsigned long long)t * g_stride", "gate + (unsigned long long)t * av_stride")], o()),
        // the next row's codes in the output projection
        ("out_codes", vec![(R, "codes + (unsigned long long)r * (din / 4u)", "codes + (unsigned long long)(r + 1u < rows ? r + 1u : r) * (din / 4u)")], o()),
        // the same values summed in another order: each chunk's sum added to the chain
        ("order", vec![(R, "acc[t] = q8_dot16(wv, pv, xg, acc[t]);", "acc[t] = acc[t] + q8_dot16(wv, pv, xg, 0.0f);")], o()),
        // the once products: every row reads row 0's input
        ("d_row_stride", vec![(R, "x16_load(x + xo + (unsigned long long)t * x_stride + 16u * i, xs);", "x16_load(x + xo + 16u * i, xs);")], pd()),
        // the once products: the value rows read the key input
        ("d_select", vec![(R, "(r - q_rows < k_rows ? xk_off : xv_off)", "(r - q_rows <= k_rows ? xk_off : xv_off)")], pd()),
        // the once products: the pair of the group one chunk later
        ("d_group", vec![(R, "q8_deq16(wr[i], pr[i / 4u], wq);\n#pragma unroll\n        for (u32 t = 0; t < Q8_ROWS_MAX; t++) {\n            if (t < nrows) {\n                float xs[16];\n                x16_load(x + xo", "q8_deq16(wr[i], pr[(i + 1u) / 4u], wq);\n#pragma unroll\n        for (u32 t = 0; t < Q8_ROWS_MAX; t++) {\n            if (t < nrows) {\n                float xs[16];\n                x16_load(x + xo")], pd()),
        // the dequantization: the third word's bytes in reverse order
        ("d_byte", vec![(R, "wq[8u + k] = __fmaf_rn(s, q8_code(w.z, k), b);", "wq[8u + k] = __fmaf_rn(s, q8_code(w.z, 3u - k), b);")], pd()),
        // the dequantization: scale and bias exchanged
        ("d_scale", vec![(R, "const float s = q8_h2f(pair & 0xffffu);\n    const float b = q8_h2f(pair >> 16);\n#pragma unroll\n    for (u32 k = 0; k < 4u; k++) {", "const float b = q8_h2f(pair & 0xffffu);\n    const float s = q8_h2f(pair >> 16);\n#pragma unroll\n    for (u32 k = 0; k < 4u; k++) {")], pd()),
        // a row's chain in another order: the chunk summed apart, then added
        ("d_order", vec![(R, "acc = __fmaf_rn(wq[k], xs[k], acc);", "acc = acc + __fmul_rn(wq[k], xs[k]);")], pd()),
        // the once output projection: every row reads row 0's packed row
        ("d_out_row", vec![(R, "x16_load(xg + 16u * i + (unsigned long long)t * din, xs);", "x16_load(xg + 16u * i, xs);")], od()),
        // the once output projection: the last row never stored
        ("d_out_nrows", vec![(R, "if (lane == 0u) { out[(unsigned long long)t * rows + r] = so; }", "if (lane == 0u && t + 1u < nrows) { out[(unsigned long long)t * rows + r] = so; }")], od()),
        // the once output projection: the next row's codes
        ("d_out_codes", vec![(R, "codes + (unsigned long long)r * (din >> 2)", "codes + (unsigned long long)(r + 1u < rows ? r + 1u : r) * (din >> 2)")], od()),
    ];
    let mut survivors = vec![];
    for (tag, edits, cases) in &mutants {
        let tree = common::mutant_tree("inkrowsq8", tag, edits);
        let bin = build(tree.path(), tag);
        if !cases.iter().any(|c| killed(&bin, c)) {
            survivors.push(*tag);
        }
    }
    assert!(survivors.is_empty(), "mutants survived: {survivors:?} of {}", mutants.len());
}

/// Every form of the int8 rows, the folded ones and the BF16 fold, at 9 to 16 rows (and 1 and 8, which the 16-row
/// texts also take): each row against the one-row kernel, on the 16-row texts.
fn sixteen_cases() -> Vec<Case> {
    let mut v = vec![];
    for (i, t) in [1u32, 8, 9, 12, 16].into_iter().enumerate() {
        let seed = 100 + 10 * i as u64;
        let p = || products(H, 37, 12, 9, t, 3, seed);
        let o = || out(DIN, 24, t, DIN + 64, DIN + 320, seed + 1);
        v.push(p());
        v.push(o());
        v.push(wide(p()));
        v.push(wide(o()));
        v.push(once(p()));
        v.push(once(o()));
        v.push(folded(o(), b'f'));
        v.push(folded(o(), b'g'));
        v.push(folded_bf16(1088, 13, t, 1088, 1600, seed + 2));
        v.push(unpacked(p()));
    }
    v
}

#[test]
fn sixteen_rows_equal_the_one_row_kernel() {
    for c in sixteen_cases() {
        check_on(sixteen(), &Case { name: format!("16-row texts, {}", c.name), cmd: c.cmd });
    }
}

#[test]
#[cfg_attr(debug_assertions, ignore)]
fn every_sixteen_row_q8_mutant_is_killed() {
    let past8 = || sixteen_cases().into_iter().filter(|c| c.name.contains(" t 9") || c.name.contains(" t 12") || c.name.contains(" t 16")).collect::<Vec<_>>();
    // The 8-row texts themselves: no call of more than 8 rows is theirs.
    for c in past8() {
        assert!(killed(served(), &c), "the 8-row texts took {}", c.name);
    }
    let mutants: Vec<Mutant> = vec![
        // the int8 rows' arrays sized for 8 rows
        ("q8_sized_8", vec![(R, "#define Q8_ROWS_MAX 16u", "#define Q8_ROWS_MAX 8u")], past8()),
        // the int8 rows' bound one short: the last row of a 16-row call left out
        ("q8_bound_15", vec![(R, "#define Q8_ROWS_MAX 16u", "#define Q8_ROWS_MAX 15u")], past8()),
    ];
    let mut survivors = vec![];
    for (tag, edits, cases) in &mutants {
        assert!(!cases.is_empty(), "{tag}: no case");
        let (_tree, bin) = build16(tag, edits);
        if !cases.iter().any(|c| killed(&bin, c)) {
            survivors.push(*tag);
        }
    }
    assert!(survivors.is_empty(), "mutants survived: {survivors:?} of {}", mutants.len());
}
