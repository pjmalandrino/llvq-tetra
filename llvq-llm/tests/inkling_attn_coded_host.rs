//! The device functions of `kernels/ink_attn_coded.cu`, executed on the host
//! through `tests/host_ink_attn_coded.cpp` (clang++), against the loader's
//! own decode of the same records.
//!
//! Four claims, one test each:
//!
//! 1. An int4 g128 run gives the BF16 path's lane sums bit for bit: each
//!    record word decodes to the BF16 bits the loader holds for those eight
//!    weights (`Int4Matrix::to_f32`, then `half::bf16::from_f32`), and the
//!    lane partials of `adc_lane_q4` equal those of `adc_lane_bf16` over the
//!    loader's BF16 rows, in both launches. Since the warp sum is the same
//!    `wsum`, the rows are equal. Built twice, with contraction off and with
//!    contraction on, so the identity does not hang on the host not fusing
//!    what NVRTC fuses. The widening of a several-row call is the loader's
//!    BF16 widened, bit for bit.
//! 2. `adc_bf16_bits` is `half::bf16::from_f32` on every class of input:
//!    ties both ways, NaN, infinities, subnormals, the largest finite.
//! 3. A Tetra48 run computes the product of the record's reconstruction with
//!    the input: the f32 rotation against `Rotation::apply` in f64, and each
//!    row (lane partials, the warp butterfly, the row scale, as the kernel
//!    forms them) against `decode_matrix` times the input in f64. Widths
//!    2,304 (`k = 9`), 3,072 (`k = 3`) and 1,920 (`k = 15`). The scale-only
//!    branch (`k = 1`) cannot meet a Tetra run: a width that is a multiple of
//!    24 has an odd factor that is a multiple of 3.
//! 4. The difference the Tetra run makes against today's path, measured: the
//!    BF16 path multiplies the reconstruction rounded to BF16, the Tetra run
//!    the reconstruction in f32 through the rotated input. Both are read
//!    against the f64 product of `decode_matrix`, and the Tetra run must be
//!    the closer of the two on every row. The numbers are printed.
//!
//! Synthetic records of the real widths: always in the fast loop.

use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

use candle_core::{Device, Tensor};
use llvq_artifact::{decode_matrix, decode_raw, write_matrix_with, Codebooks, QuantizedMatrix, Record, TETRA_SHELL_CAP};
use llvq_core::{SplitMix64, DIM};
use llvq_llm::fused::{tetra48_tables, HostStream, RotationTables};
use llvq_llm::inkling::expert_codes::tetra48_transcoder;
use llvq_llm::inkseal::VERSION;
use llvq_quant::quantizer::BlockCode;
use llvq_search::rotation::Rotation;
use llvq_search::tetra::{Tetra, LABEL_MASK};

/// Compile the harness under `contract` (`off` or `fast`). Every call writes
/// its own binary: cargo runs the tests as threads of one process, and one
/// test must never execute a binary another is still writing.
fn build(tag: &str, contract: &str) -> PathBuf {
    static CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let call = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let out = std::env::temp_dir()
        .join(format!("llvq_host_ink_attn_coded_{tag}_{contract}_{}_{call}", std::process::id()));
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    let mut c = Command::new("clang++");
    c.args(["-std=c++17", "-O2", &format!("-ffp-contract={contract}"), "-Wall", "-Wextra", "-Werror"])
        // `ad_ring_state` names a parameter it does not read; the served text is not edited for the host.
        .arg("-Wno-unused-parameter");
    if contract == "fast" && cfg!(target_arch = "x86_64") {
        c.arg("-mfma");
    }
    let st = c
        .arg(dir.join("host_ink_attn_coded.cpp"))
        .arg("-o")
        .arg(&out)
        .status()
        .expect("clang++ must be on PATH: this test compiles kernels/ink_attn_coded.cu as host C++");
    assert!(st.success(), "kernels/ink_attn_coded.cu does not compile as host C++ (-ffp-contract={contract})");
    out
}

fn run(exe: &PathBuf, fixture: &[u8], want_bytes: usize) -> Vec<u8> {
    let mut ch = Command::new(exe).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().expect("the harness runs");
    ch.stdin.take().expect("piped").write_all(fixture).expect("fixture written");
    let out = ch.wait_with_output().expect("the harness exits");
    assert!(out.status.success(), "the harness failed");
    assert_eq!(out.stdout.len(), want_bytes, "the harness wrote {} bytes, expected {want_bytes}", out.stdout.len());
    out.stdout
}

#[derive(Default)]
struct Fx(Vec<u8>);

impl Fx {
    fn u32s(&mut self, v: &[u32]) -> &mut Self {
        v.iter().for_each(|x| self.0.extend_from_slice(&x.to_le_bytes()));
        self
    }
    fn u16s(&mut self, v: &[u16]) -> &mut Self {
        v.iter().for_each(|x| self.0.extend_from_slice(&x.to_le_bytes()));
        self
    }
    fn f32s(&mut self, v: &[f32]) -> &mut Self {
        v.iter().for_each(|x| self.0.extend_from_slice(&x.to_le_bytes()));
        self
    }
}

fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn u32s(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn gaussian(n: usize, scale: f64, rng: &mut SplitMix64) -> Vec<f32> {
    (0..n).map(|_| (rng.next_gaussian() * scale) as f32).collect()
}

/// The warp butterfly of `wsum` (`ink_attn.cu`), lane 0's value.
fn wsum(lanes: &[f32]) -> f32 {
    let mut v = lanes.to_vec();
    for o in [16usize, 8, 4, 2, 1] {
        let p = v.clone();
        for (i, x) in v.iter_mut().enumerate() {
            *x = p[i] + p[i ^ o];
        }
    }
    v[0]
}

/// An int4 g128 record as `inkwh` writes one, from Gaussian weights, with one
/// row held constant so a group whose range rounds to zero is in the fixture.
fn int4_matrix(d_out: usize, d_in: usize, seed: u64) -> llvq_artifact::Int4Matrix {
    let mut rng = SplitMix64::new(seed);
    let mut v = gaussian(d_out * d_in, 0.03, &mut rng);
    v[d_in..2 * d_in].fill(0.0125);
    let t = Tensor::from_vec(v, (d_out, d_in), &Device::Cpu).unwrap();
    llvq_llm::sealed::int4_record("model.layers.0.attn.wv_dv.weight", &t).unwrap()
}

#[test]
fn an_int4_run_reads_the_bf16_paths_weights_and_sums() {
    let (d_out, d_in) = (8usize, 2304usize);
    let q = int4_matrix(d_out, d_in, 0x1A7_0001);
    let bf: Vec<u16> = q.to_f32().into_iter().map(|v| half::bf16::from_f32(v).to_bits()).collect();
    // The claim is about a rounding: the decode must not already be BF16 values.
    assert!(q.to_f32().iter().any(|&v| half::bf16::from_f32(v).to_f32() != v));
    let mut rng = SplitMix64::new(0x1A7_0002);
    let x = gaussian(d_in, 1.0, &mut rng);
    let gate = gaussian(d_in, 0.5, &mut rng);
    let words: Vec<u32> = q.packed.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let mut fx = Fx::default();
    fx.u32s(&[1, d_out as u32, d_in as u32]).u32s(&words).u16s(&q.scales).u16s(&q.biases).u16s(&bf).f32s(&x).f32s(&gate);
    let lanes = d_out * 32;
    let n = d_out * d_in;
    for contract in ["off", "fast"] {
        let exe = build("int4", contract);
        let out = run(&exe, &fx.0, 4 * (4 * lanes + n + n / 2));
        let (l, rest) = out.split_at(16 * lanes);
        let l = f32s(l);
        let (q_in, b_in, q_out, b_out) = (&l[..lanes], &l[lanes..2 * lanes], &l[2 * lanes..3 * lanes], &l[3 * lanes..]);
        let (widen, bits) = rest.split_at(4 * n);
        let bits = u32s(bits);
        let want_bits: Vec<u32> = bf.chunks_exact(2).map(|p| p[0] as u32 | (p[1] as u32) << 16).collect();
        let bad = bits.iter().zip(&want_bits).filter(|(a, b)| a != b).count();
        assert_eq!(bad, 0, "{contract}: {bad} of {} words decode to other BF16 bits than the loader's", bits.len());
        for (name, a, b) in [("ad_products", q_in, b_in), ("ad_out", q_out, b_out)] {
            let bad = a.iter().zip(b).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            assert_eq!(bad, 0, "{contract}, {name}: {bad} of {lanes} lane sums differ between the int4 and the BF16 runs");
            assert!(a.iter().any(|&v| v != 0.0), "{contract}, {name}: every lane sum is zero, the fixture proves nothing");
        }
        let widen = f32s(widen);
        let bad = widen.iter().zip(&bf).filter(|(w, b)| w.to_bits() != half::bf16::from_bits(**b).to_f32().to_bits()).count();
        assert_eq!(bad, 0, "{contract}: {bad} of {n} widened weights are not the loader's BF16 widened");
    }
}

#[test]
fn the_bf16_rounding_is_halfs() {
    let mut v: Vec<u32> = vec![
        0x0000_0000, 0x8000_0000, // zeros
        0x3f80_8000, 0x3f81_8000, // ties: even stays, odd rounds up
        0x3f80_8001, 0x3f80_7fff, // just above and below a tie
        0x7f7f_ffff, 0xff7f_ffff, // the largest finite rounds to infinity
        0x7f80_0000, 0xff80_0000, // infinities
        0x7fc0_0000, 0x7f80_0001, 0xffa0_0001, // NaNs, quiet and signalling
        0x0000_0001, 0x0000_8000, 0x0001_8000, 0x8000_8001, // subnormals and their ties
    ];
    let mut rng = SplitMix64::new(0xBF16);
    v.extend((0..20_000).map(|_| rng.next() as u32));
    let mut fx = Fx::default();
    fx.u32s(&[2, v.len() as u32]).u32s(&v);
    let exe = build("round", "off");
    let got = u32s(&run(&exe, &fx.0, 4 * v.len()));
    for (x, g) in v.iter().zip(&got) {
        let want = half::bf16::from_f32(f32::from_bits(*x)).to_bits() as u32;
        assert_eq!(*g, want, "f32 bits {x:#010x}: adc_bf16_bits gives {g:#06x}, half gives {want:#06x}");
    }
}

/// A Tetra record of `d_out x d_in` as `inkwh` writes one (random points, two
/// gains, a rotation), read back as the loader reads it: its codes and its
/// natural-basis decode.
struct Lattice {
    indices: Vec<u64>,
    gains: Vec<u32>,
    row_scales: Vec<f64>,
    centroids: Vec<f64>,
    rotation_seed: Option<u64>,
}

fn lattice(d_out: usize, d_in: usize, seed: u64) -> (Lattice, Vec<f32>) {
    let tetra = Tetra::new();
    let mut rng = SplitMix64::new(seed);
    let m = QuantizedMatrix {
        name: "model.layers.0.attn.wq_du.weight".into(),
        d_out,
        d_in,
        codes: (0..d_out * (d_in / DIM))
            .map(|_| BlockCode { point: tetra.decode(rng.next() & LABEL_MASK), gain: (rng.next() & 1) as u32 })
            .collect(),
        row_scales: (0..d_out).map(|_| 0.002 + 0.01 * rng.next_f64()).collect(),
        centroids: vec![0.7, 1.1],
        rotation_seed: Some(0x7210 ^ seed),
        shell_cap: TETRA_SHELL_CAP,
        tail: vec![],
    };
    let cbs = Codebooks::new();
    let mut b = Vec::new();
    write_matrix_with(&mut b, VERSION, cbs.get(llvq_artifact::CodeKind::Tetra).unwrap(), &m).unwrap();
    let Record::Lattice(raw) = llvq_artifact::read_record(&mut std::io::Cursor::new(&b[..]), VERSION).unwrap() else {
        panic!("a lattice record reads back as one")
    };
    let codes = Lattice {
        indices: raw.indices.clone(),
        gains: raw.gains.clone(),
        row_scales: raw.row_scales.clone(),
        centroids: raw.centroids.clone(),
        rotation_seed: raw.rotation_seed,
    };
    let nat = decode_matrix(&decode_raw(raw, &cbs).unwrap());
    (codes, nat)
}

/// Per row: (Tetra run's row, BF16 path's row, f64 product of the
/// reconstruction, `Σ|w x|`), on the plain input and on `x * gate`.
type Rows = Vec<[f64; 4]>;

fn tetra_rows(d_out: usize, d_in: usize, seed: u64) -> (Rows, Rows) {
    let (raw, nat) = lattice(d_out, d_in, seed);
    let seed_rot = raw.rotation_seed.expect("a rotation");
    let tr = tetra48_transcoder().unwrap();
    let (stream, _) = tr.stream(&raw.indices, &raw.gains, d_out, d_in / DIM).unwrap();
    let HostStream::Tetra48 { words, stride_u32 } = stream else { panic!("not Tetra48") };
    let rot = RotationTables::build(d_in, seed_rot).unwrap();
    let tb = tetra48_tables(&Tetra::new());
    let gscale = [raw.centroids[0] as f32, raw.centroids[1] as f32];
    let rscale: Vec<f32> = raw.row_scales.iter().map(|&v| v as f32).collect();
    let mut rng = SplitMix64::new(seed ^ 0xC0DE);
    let x = gaussian(d_in, 1.0, &mut rng);
    let gate = gaussian(d_in, 0.5, &mut rng);
    let mut fx = Fx::default();
    fx.u32s(&[3, d_in as u32, d_out as u32, stride_u32, rot.m as u32, rot.k as u32, rot.inv.to_bits()])
        .u32s(&rot.signbits)
        .f32s(&rot.small)
        .u32s(&tb.rows)
        .u32s(&tb.prefixes)
        .u16s(&tb.branches)
        .u32s(&tb.suffixes)
        .f32s(&tb.invnorm)
        .u32s(&words)
        .f32s(&gscale)
        .f32s(&x)
        .f32s(&gate);
    assert_eq!(words.len(), d_out * stride_u32 as usize + 1, "the transcoder's guard word");
    let lanes = d_out * 32;
    let exe = build(&format!("tetra{d_in}"), "off");
    let out = f32s(&run(&exe, &fx.0, 4 * (2 * d_in + 2 * lanes)));
    let (xr, rest) = out.split_at(d_in);
    let (xg, rest) = rest.split_at(d_in);
    let (l_in, l_out) = rest.split_at(lanes);
    let r = Rotation::new(d_in, seed_rot);
    let xin: Vec<f32> = x.clone();
    let xgated: Vec<f32> = x.iter().zip(&gate).map(|(a, b)| a * b).collect();
    for (name, got, src) in [("x", xr, &xin), ("x * gate", xg, &xgated)] {
        let mut want: Vec<f64> = src.iter().map(|&v| v as f64).collect();
        r.apply(&mut want);
        let norm = want.iter().map(|v| v * v).sum::<f64>().sqrt();
        let err = got.iter().zip(&want).map(|(a, b)| (*a as f64 - b).abs()).fold(0.0, f64::max);
        assert!(err <= 1e-5 * norm, "width {d_in}, {name}: rotation off by {err:e} against a norm of {norm:e}");
    }
    let rows = |lanes: &[f32], src: &[f32]| -> Rows {
        (0..d_out)
            .map(|i| {
                let tetra = (wsum(&lanes[32 * i..32 * i + 32]) * rscale[i]) as f64;
                let w = &nat[i * d_in..(i + 1) * d_in];
                let exact: f64 = w.iter().zip(src).map(|(a, b)| *a as f64 * *b as f64).sum();
                let bf: f64 = w.iter().zip(src).map(|(a, b)| half::bf16::from_f32(*a).to_f64() * *b as f64).sum();
                let mag: f64 = w.iter().zip(src).map(|(a, b)| (*a as f64 * *b as f64).abs()).sum();
                [tetra, bf, exact, mag]
            })
            .collect()
    };
    (rows(l_in, &xin), rows(l_out, &xgated))
}

#[test]
fn a_tetra_run_is_the_product_of_the_reconstruction() {
    for (d_in, seed) in [(2304usize, 0x7E7A_0001u64), (3072, 0x7E7A_0002), (1920, 0x7E7A_0003)] {
        let (rin, rout) = tetra_rows(16, d_in, seed);
        for (name, rows) in [("ad_products", &rin), ("ad_out", &rout)] {
            for (i, [t, _, exact, mag]) in rows.iter().enumerate() {
                let rel = (t - exact).abs() / mag.max(f64::MIN_POSITIVE);
                assert!(rel <= 1e-5, "width {d_in}, {name}, row {i}: {t:e} against {exact:e}, {rel:e} of sum |w x|");
            }
        }
    }
}

#[test]
fn a_tetra_run_is_closer_to_the_reconstruction_than_the_bf16_path() {
    let mut worst_t: f64 = 0.0;
    let mut worst_b: f64 = 0.0;
    let mut sum_t = 0.0;
    let mut sum_b = 0.0;
    let mut sum_d = 0.0;
    let mut n = 0usize;
    for (d_in, seed) in [(2304usize, 0xD1FF_0001u64), (3072, 0xD1FF_0002)] {
        let (rin, rout) = tetra_rows(32, d_in, seed);
        for [t, b, exact, mag] in rin.iter().chain(&rout) {
            let (et, eb) = ((t - exact).abs() / mag, (b - exact).abs() / mag);
            assert!(et < eb, "width {d_in}: the Tetra run is off by {et:e} of sum |w x|, the BF16 path by {eb:e}");
            worst_t = worst_t.max(et);
            worst_b = worst_b.max(eb);
            sum_t += et;
            sum_b += eb;
            sum_d += (t - b).abs() / mag;
            n += 1;
        }
    }
    println!(
        "{n} rows (widths 2304 and 3072), error against the f64 product of decode_matrix, relative to sum |w x|: \
         Tetra run mean {:.3e} worst {worst_t:.3e}; BF16 path mean {:.3e} worst {worst_b:.3e}; \
         Tetra run against BF16 path mean {:.3e}",
        sum_t / n as f64,
        sum_b / n as f64,
        sum_d / n as f64
    );
}
