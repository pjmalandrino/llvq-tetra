//! `llvq_llm::matquant`: the arm map, the rate accounting, the file path, the
//! seeds and the refusals. The numerics are `extq::encode_matrix`, held to
//! the block loop by `tests/extq_equiv.rs`; what is tested here is that the
//! file path feeds it what it was given and reports what it did.

use candle_core::{Device, Tensor};
use llvq_llm::calib::Codebook;
use llvq_llm::extq::proxy_traces;
use llvq_llm::matquant::{quantize_one, read_input, run, sidecar_path, Arm, Input, Rate};
use llvq_quant::quantizer::TetraShapeGain;
use std::collections::HashMap;
use std::path::PathBuf;

struct Rng(u64);
impl Rng {
    fn u(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((x ^ (x >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
    fn g(&mut self) -> f64 {
        let (u, v) = (self.u().max(1e-300), self.u());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

/// Gaussian `W`, and `H = AᵀA/N` from activations with strongly correlated
/// columns and uneven scales, so error feedback has something to exploit.
fn pair(name: &str, d_out: usize, d_in: usize, seed: u64) -> Input {
    let mut r = Rng(seed);
    let w: Vec<f32> = (0..d_out * d_in).map(|_| r.g() as f32).collect();
    let n = 4 * d_in;
    let k = 16;
    let basis: Vec<f64> = (0..k * d_in).map(|_| r.g()).collect();
    let col_scale: Vec<f64> = (0..d_in).map(|j| 0.3 + 2.0 * ((j * 7919) % 97) as f64 / 97.0).collect();
    let mut a = vec![0.0f64; n * d_in];
    for row in a.chunks_mut(d_in) {
        let z: Vec<f64> = (0..k).map(|_| r.g()).collect();
        for (j, x) in row.iter_mut().enumerate() {
            let mut v = 0.3 * r.g();
            for (t, zt) in z.iter().enumerate() {
                v += zt * basis[t * d_in + j];
            }
            *x = v * col_scale[j];
        }
    }
    let mut h = vec![0.0f64; d_in * d_in];
    for row in a.chunks(d_in) {
        for i in 0..d_in {
            for j in 0..d_in {
                h[i * d_in + j] += row[i] * row[j];
            }
        }
    }
    for v in &mut h {
        *v /= n as f64;
    }
    // Exactly symmetric, as a capture by `AᵀA` is.
    for i in 0..d_in {
        for j in 0..i {
            h[i * d_in + j] = h[j * d_in + i];
        }
    }
    Input {
        name: name.to_string(),
        d_out,
        d_in,
        w,
        h,
        nsamples: Some(n as f64),
    }
}

fn eye(n: usize) -> Vec<f64> {
    let mut h = vec![0.0; n * n];
    for i in 0..n {
        h[i * n + i] = 1.0;
    }
    h
}

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("llvq-matquant-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn write_pairs(path: &PathBuf, pairs: &[&Input], hessian_f32: bool) {
    let dev = Device::Cpu;
    let mut m: HashMap<String, Tensor> = HashMap::new();
    for p in pairs {
        m.insert(
            format!("{}.weight", p.name),
            Tensor::from_vec(p.w.clone(), (p.d_out, p.d_in), &dev).unwrap(),
        );
        let h = if hessian_f32 {
            Tensor::from_vec(p.h.iter().map(|v| *v as f32).collect::<Vec<_>>(), (p.d_in, p.d_in), &dev).unwrap()
        } else {
            Tensor::from_vec(p.h.clone(), (p.d_in, p.d_in), &dev).unwrap()
        };
        m.insert(format!("{}.hessian", p.name), h);
        if let Some(n) = p.nsamples {
            m.insert(format!("{}.nsamples", p.name), Tensor::new(&[n], &dev).unwrap());
        }
    }
    candle_core::safetensors::save(&m, path).unwrap();
}

fn read_recon(path: &PathBuf, name: &str) -> Vec<f32> {
    let t = candle_core::safetensors::load(path, &Device::Cpu).unwrap();
    t[&format!("{name}.weight")].flatten_all().unwrap().to_vec1::<f32>().unwrap()
}

#[test]
fn arm_strings_map_to_the_codebooks_smoke_parses() {
    assert!(matches!(
        Arm::parse("tetra").unwrap().codebook(),
        Codebook::Tetra { gain_bits: 1, post_shape_gain: false }
    ));
    assert!(matches!(
        Arm::parse("leech1c12").unwrap().codebook(),
        Codebook::ShapeGain { gain_bits: 1, max_shell: 12, free_magnitude: false, level_cap: 5 }
    ));
    assert!(matches!(
        Arm::parse("scalar2g192").unwrap().codebook(),
        Codebook::ScalarGroup { bits: 2, group: 192 }
    ));
    assert!(matches!(
        Arm::parse("scalar2g64").unwrap().codebook(),
        Codebook::ScalarGroup { bits: 2, group: 64 }
    ));
    assert!(matches!(Arm::parse("identity").unwrap().codebook(), Codebook::Identity));
    for a in Arm::ALL {
        assert_eq!(Arm::parse(a.name()).unwrap(), a);
        let s = a.settings(2);
        assert_eq!(s.gptq.block, a.codebook().block_len(), "{a:?}");
        assert_eq!(s.damping, 1e-2);
        assert!(s.gptq.retract && !s.gptq.group_scales && !s.gptq.design_c && !s.gptq.spherical_feedback);
    }
    // The two 48-bit arms, from the codebooks themselves.
    assert_eq!(Arm::Tetra.codebook().block_bits(), 48.0);
    assert_eq!(Arm::Leech1c12.codebook().block_bits(), 48.0);
    for bad in ["", "Tetra", "leech1c12 ", "leech1", "int2g192", "scalar2g128", "f16"] {
        assert!(Arm::parse(bad).is_err(), "{bad:?} accepted");
    }
}

#[test]
fn rates_are_exact_per_arm() {
    // 96 × 192: no tail anywhere.
    let (o, i) = (96usize, 192usize);
    let lattice = 2.0 + 16.0 / 192.0 + 32.0 / (96.0 * 192.0);
    for a in [Arm::Tetra, Arm::Leech1c12] {
        let r = Rate::new(a.codebook(), o, i, 2);
        assert_eq!((r.coded_cols, r.tail_cols), (192, 0));
        assert_eq!(r.code_bits, 96 * 8 * 48);
        assert_eq!(r.row_scale_bits, 96 * 16);
        assert_eq!(r.centroid_bits, 2 * 16);
        assert_eq!(r.tail_bits, 0);
        assert!((r.bpw_coded() - lattice).abs() < 1e-12, "{a:?}: {}", r.bpw_coded());
        assert_eq!(r.archive_bits, Some(96 * 8 * 48 + 96 * 64 + 2 * 64));
    }
    for (a, g) in [(Arm::Scalar2g192, 192.0), (Arm::Scalar2g64, 64.0)] {
        let r = Rate::new(a.codebook(), o, i, 0);
        assert_eq!(r.row_scale_bits, 0, "{a:?} charged a row scale");
        assert_eq!(r.centroid_bits, 0);
        assert!((r.bpw_coded() - (2.0 + 18.0 / g)).abs() < 1e-12, "{a:?}: {}", r.bpw_coded());
        assert_eq!(r.archive_bits, None);
    }
    assert_eq!(Rate::new(Arm::Identity.codebook(), o, i, 0).bpw(), 16.0);
    // 96 × 200: tails of 8 (24, 64 and 192 all leave 8), each charged f16.
    for a in Arm::ALL {
        let r = Rate::new(a.codebook(), o, 200, if matches!(a, Arm::Tetra | Arm::Leech1c12) { 2 } else { 0 });
        assert_eq!(r.tail_cols, 8, "{a:?}");
        assert_eq!(r.tail_bits, 96 * 8 * 16);
        assert_eq!(r.coded_weights(), 96 * 192);
    }
    // 96 × 408: whole blocks of 24, a tail of 24 for both scalar groups.
    assert_eq!(Rate::new(Arm::Tetra.codebook(), o, 408, 2).tail_cols, 0);
    assert_eq!(Rate::new(Arm::Scalar2g192.codebook(), o, 408, 0).tail_cols, 24);
    assert_eq!(Rate::new(Arm::Scalar2g64.codebook(), o, 408, 0).tail_cols, 24);
}

#[test]
fn identity_round_trips() {
    let enc = TetraShapeGain::encoder();
    for d_in in [192, 200] {
        let p = pair("m", 96, d_in, 7);
        let o = quantize_one(&p, Arm::Identity, 0, 2, &enc).unwrap();
        assert!(o.rel_fro < 1e-6, "identity at d_in {d_in}: rel_fro {}", o.rel_fro);
    }
}

/// GPTQ against `H` and the same arm against `H = I` (no error feedback:
/// plain nearest neighbour in the rotated basis), both scored on the proxy
/// under the true `H`.
fn gptq_and_nearest(arm: Arm, d_in: usize) -> (f64, f64, llvq_llm::matquant::Outcome) {
    let enc = TetraShapeGain::encoder();
    let p = pair("m", 96, d_in, 11);
    let mut rtn_in = pair("m", 96, d_in, 11);
    rtn_in.h = eye(d_in);
    let g = quantize_one(&p, arm, 0, 2, &enc).unwrap();
    let r = quantize_one(&rtn_in, arm, 0, 2, &enc).unwrap();
    assert_eq!(g.seed, r.seed);
    let (n, d) = proxy_traces(&p.w, &r.recon, 96, d_in, &p.h, 2);
    eprintln!(
        "{:>12} 96x{d_in}: proxy_rel GPTQ {:.5}, nearest {:.5}, rel_fro {:.5}, bpw_coded {:.5}",
        arm.name(),
        g.proxy_rel,
        n / d,
        g.rel_fro,
        g.rate.bpw_coded()
    );
    (g.proxy_rel, n / d, g)
}

/// 96 × 192, a correlated `H`: GPTQ must beat nearest on every arm whose
/// block is narrower than the row. 96 × 384 for `scalar2g192`, whose one
/// group spans a 192-wide row.
#[test]
#[cfg_attr(debug_assertions, ignore)]
fn gptq_runs_and_beats_round_to_nearest_on_every_coded_arm() {
    let mut proxy = HashMap::new();
    for a in [Arm::Tetra, Arm::Leech1c12, Arm::Scalar2g192, Arm::Scalar2g64] {
        let (g, rtn, o) = gptq_and_nearest(a, 192);
        if a != Arm::Scalar2g192 {
            assert!(g < rtn, "{a:?}: GPTQ {g} not below nearest {rtn}");
        }
        proxy.insert(a, (g, o.rate));
    }
    let (g, rtn, _) = gptq_and_nearest(Arm::Scalar2g192, 384);
    assert!(g < rtn, "scalar2g192 at 384: GPTQ {g} not below nearest {rtn}");
    assert_eq!(proxy[&Arm::Tetra].1, proxy[&Arm::Leech1c12].1, "the 48-bit arms differ in rate");
    assert!((proxy[&Arm::Scalar2g192].1.bpw_coded() - (2.0 + 18.0 / 192.0)).abs() < 1e-12);
    assert!((proxy[&Arm::Scalar2g64].1.bpw_coded() - (2.0 + 18.0 / 64.0)).abs() < 1e-12);
    assert!(
        proxy[&Arm::Tetra].0 < proxy[&Arm::Scalar2g64].0 && proxy[&Arm::Tetra].0 < proxy[&Arm::Scalar2g192].0,
        "Tetra {} not below int2 g192 {}",
        proxy[&Arm::Tetra].0,
        proxy[&Arm::Scalar2g192].0
    );
}

/// The block loop feeds error back between GPTQ blocks only, and a scalar
/// arm's GPTQ block is its group (`Codebook::block_len`). A group as wide as
/// the row leaves nothing to feed back to: on a 192-wide matrix
/// `scalar2g192` is nearest rounding in the rotated basis, whatever `H` is.
/// Pinned so the finding cannot go stale silently.
#[test]
#[cfg_attr(debug_assertions, ignore)]
fn scalar2g192_on_a_192_wide_row_has_no_error_feedback() {
    let (g, rtn, _) = gptq_and_nearest(Arm::Scalar2g192, 192);
    assert_eq!(g.to_bits(), rtn.to_bits(), "GPTQ {g} against nearest {rtn}");
}

/// The file path hands `encode_matrix` the `H` it read, in both dtypes, and
/// writes back what it got: bit for bit against the in-memory chain.
#[test]
#[cfg_attr(debug_assertions, ignore)]
fn the_file_path_equals_the_in_memory_chain() {
    let enc = TetraShapeGain::encoder();
    let a = pair("enc.blocks.0.mlp.fc1", 48, 192, 3);
    let b = pair("pred.blocks.1.attn.qkv", 72, 200, 4);
    for (tag, f32h) in [("f64", false), ("f32", true)] {
        let dir = scratch(&format!("file-{tag}"));
        let (inp, out) = (dir.join("in.safetensors"), dir.join("out.safetensors"));
        write_pairs(&inp, &[&a, &b], f32h);
        let read = read_input(&inp).unwrap();
        for arm in [Arm::Tetra, Arm::Scalar2g64] {
            let doc = run(&inp, &out, arm, 5, 2, |_| {}).unwrap();
            assert!(doc["rate_convention"].as_str().unwrap().contains("NO row scale"));
            for (k, src) in read.iter().enumerate() {
                let want = quantize_one(src, arm, 5, 2, &enc).unwrap();
                let got = read_recon(&out, &src.name);
                assert!(
                    got.iter().zip(&want.recon).all(|(x, y)| x.to_bits() == y.to_bits()),
                    "{tag}, {arm:?}, {}: the file path differs from the chain",
                    src.name
                );
                let m = &doc["matrices"][k];
                assert_eq!(m["name"], src.name.as_str());
                assert_eq!(m["proxy_rel"].as_f64().unwrap(), want.proxy_rel);
                assert_eq!(m["rotation_seed"].as_u64().unwrap(), want.seed);
            }
        }
        // The H read is the H written: f64 exactly, f32 to its rounding.
        let orig = [&a, &b];
        let mut sorted: Vec<&&Input> = orig.iter().collect();
        sorted.sort_by(|x, y| x.name.cmp(&y.name));
        for (r, o) in read.iter().zip(sorted) {
            let ok = r.h.iter().zip(&o.h).all(|(x, y)| if f32h { *x == *y as f32 as f64 } else { x == y });
            assert!(ok, "{tag}: {} read a different H", r.name);
        }
        assert!(sidecar_path(&out).exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

/// The real `H` changes the result: run against `I` and the reconstruction
/// moves. Paired with the test above, a reader that dropped the `H` it read
/// for `I` would fail one of the two.
#[test]
#[cfg_attr(debug_assertions, ignore)]
fn the_hessian_read_moves_the_result() {
    let dir = scratch("hmoves");
    let p = pair("m", 48, 192, 9);
    let mut q = pair("m", 48, 192, 9);
    q.h = eye(192);
    let (ip, iq, op, oq) = (
        dir.join("p.safetensors"),
        dir.join("q.safetensors"),
        dir.join("op.safetensors"),
        dir.join("oq.safetensors"),
    );
    write_pairs(&ip, &[&p], false);
    write_pairs(&iq, &[&q], false);
    for arm in [Arm::Tetra, Arm::Leech1c12, Arm::Scalar2g64] {
        run(&ip, &op, arm, 0, 2, |_| {}).unwrap();
        run(&iq, &oq, arm, 0, 2, |_| {}).unwrap();
        assert_ne!(read_recon(&op, "m"), read_recon(&oq, "m"), "{arm:?}: H = I gave the same weights");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Same seed twice: byte-identical outputs. Seeds 0, 1, 2: three different
/// rotations, the same for every arm at a given seed.
#[test]
#[cfg_attr(debug_assertions, ignore)]
fn seeds_are_reproducible_and_distinct() {
    let dir = scratch("seeds");
    let p = pair("enc.blocks.0.attn.proj", 48, 192, 21);
    let inp = dir.join("in.safetensors");
    write_pairs(&inp, &[&p], false);
    for arm in [Arm::Tetra, Arm::Scalar2g192] {
        let mut by_seed = Vec::new();
        for seed in [0u64, 1, 2] {
            let (o1, o2) = (dir.join(format!("a{seed}.safetensors")), dir.join(format!("b{seed}.safetensors")));
            let d1 = run(&inp, &o1, arm, seed, 2, |_| {}).unwrap();
            let d2 = run(&inp, &o2, arm, seed, 2, |_| {}).unwrap();
            assert_eq!(std::fs::read(&o1).unwrap(), std::fs::read(&o2).unwrap(), "{arm:?} seed {seed}");
            assert_eq!(d1["matrices"], d2["matrices"], "{arm:?} seed {seed}: sidecars differ");
            // The weights do not read the thread count either; the proxy's
            // split sum may move in its last ulp, so only the weights are compared.
            let o3 = dir.join(format!("c{seed}.safetensors"));
            run(&inp, &o3, arm, seed, 3, |_| {}).unwrap();
            assert_eq!(std::fs::read(&o1).unwrap(), std::fs::read(&o3).unwrap(), "{arm:?} seed {seed}, 3 threads");
            by_seed.push((d1["matrices"][0]["rotation_seed"].as_u64().unwrap(), read_recon(&o1, &p.name)));
        }
        for i in 0..3 {
            for j in i + 1..3 {
                assert_ne!(by_seed[i].0, by_seed[j].0);
                assert_ne!(by_seed[i].1, by_seed[j].1, "{arm:?}: seeds {i} and {j} gave the same weights");
            }
        }
    }
    // The seed does not read the arm.
    let enc = TetraShapeGain::encoder();
    let seeds: Vec<u64> = Arm::ALL.iter().map(|a| quantize_one(&p, *a, 1, 2, &enc).unwrap().seed).collect();
    assert!(seeds.windows(2).all(|w| w[0] == w[1]), "{seeds:?}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn refusals() {
    let dir = scratch("refuse");
    let dev = Device::Cpu;
    let p = pair("m", 8, 24, 1);
    let w = || Tensor::from_vec(p.w.clone(), (8, 24), &dev).unwrap();
    let h = |v: Vec<f64>, n: usize| Tensor::from_vec(v, (n, n), &dev).unwrap();
    let cases: Vec<(&str, Vec<(&str, Tensor)>)> = vec![
        ("missing hessian", vec![("m.weight", w())]),
        ("hessian without weight", vec![("m.hessian", h(p.h.clone(), 24))]),
        ("is 23 × 23", vec![("m.weight", w()), ("m.hessian", h(eye(23), 23))]),
        ("non-finite", {
            let mut v = p.h.clone();
            v[5] = f64::NAN;
            vec![("m.weight", w()), ("m.hessian", h(v, 24))]
        }),
        ("not symmetric", {
            let mut v = p.h.clone();
            v[1] += 1e-3 * v[0].abs();
            vec![("m.weight", w()), ("m.hessian", h(v, 24))]
        }),
        ("weight holds a non-finite", {
            let mut v = p.w.clone();
            v[3] = f32::INFINITY;
            vec![("m.weight", Tensor::from_vec(v, (8, 24), &dev).unwrap()), ("m.hessian", h(p.h.clone(), 24))]
        }),
        ("expected f32", vec![
            ("m.weight", w().to_dtype(candle_core::DType::F64).unwrap()),
            ("m.hessian", h(p.h.clone(), 24)),
        ]),
        ("expected <name>.weight", vec![("m.weight", w()), ("m.hessian", h(p.h.clone(), 24)), ("m.bias", w())]),
    ];
    for (k, (want, ts)) in cases.into_iter().enumerate() {
        let path = dir.join(format!("c{k}.safetensors"));
        let m: HashMap<String, Tensor> = ts.into_iter().map(|(a, b)| (a.to_string(), b)).collect();
        candle_core::safetensors::save(&m, &path).unwrap();
        let err = format!("{:#}", read_input(&path).err().unwrap_or_else(|| panic!("case {want:?} accepted")));
        assert!(err.contains(want), "case {want:?}: error was {err:?}");
    }
    assert!(Arm::parse("scalar3g192").is_err());
    std::fs::remove_dir_all(&dir).unwrap();
}
