//! The coded attention of `inkling::attn_coded` against the BF16 path of
//! `inkling::attn_dense`, on an NVIDIA card, on one synthetic layer of the
//! real shapes whose matrices are given as records.
//!
//! The BF16 path is handed what the loader hands it for a coded file set:
//! each record decoded and rounded to BF16 (`NativeCheckpoint::open_with_attention`).
//! The coded path is handed the records and the same BF16 tensors (which it
//! keeps only for a several-row call). Three claims:
//!
//! 1. Records int4 only (`wr_du`, `gate_attn`, `wv_dv`, `wo_ud`, as
//!    `LLVQ_XXS` codes them): `stage_in` and `stage_out` give the BF16 path's
//!    outputs bit for bit, over three steps, rings included.
//! 2. Records int4 and lattice (`LLVQ_XXS`: `wq_du` and `wk_dv` Tetra): the
//!    outputs are class B against the BF16 path, the products of the lattice
//!    rows being those of the reconstruction without its BF16 rounding
//!    (`tests/inkling_attn_coded_host.rs` measures that gap on the host).
//!    The bound and the printed numbers are this test's.
//! 3. A several-row call widens the seven matrices to the BF16 path's values
//!    bit for bit, in both cases, and the coded layer reads fewer bytes.
//!
//! Needs a card: compiled only with `--features cuda` on Linux. NOT RUN in
//! this repository's CI, which has no GPU.
#![cfg(all(target_os = "linux", feature = "cuda"))]

use candle_core::{DType, Device, Result, Tensor};
use llvq_artifact::{decode_matrix, decode_raw, write_matrix_with, Codebooks, QuantizedMatrix, Record, TETRA_SHELL_CAP};
use llvq_core::{SplitMix64, DIM};
use llvq_llm::inkling::attn_dense::{AttnDense, AttnDenseWeights, CodedMats, FusedAttn, KvRings};
use llvq_llm::inkling::config::InklingConfig;
use llvq_llm::inkling::layers::{AttnWeights, KvConv};
use llvq_llm::inkseal::VERSION;
use llvq_quant::quantizer::BlockCode;
use llvq_search::tetra::{Tetra, LABEL_MASK};

const H: usize = 2304;
const NH: usize = 24;
const NKV: usize = 8;
const HD: usize = 128;
const DR: usize = 16;
const EXT: usize = 1024;
const TAPS: usize = 4;

fn cfg() -> InklingConfig {
    serde_json::from_value(serde_json::json!({
        "hidden_size": 2304, "num_hidden_layers": 24, "vocab_size": 201024, "unpadded_vocab_size": 200058,
        "num_attention_heads": 24, "num_key_value_heads": 8, "head_dim": 128,
        "swa_head_dim": 128, "swa_num_attention_heads": 24, "swa_num_key_value_heads": 8,
        "sliding_window_size": 1024, "d_rel": 16, "rel_extent": 1024,
        "log_scaling_n_floor": 8192, "log_scaling_alpha": 0.1, "rms_norm_eps": 1e-6,
        "qk_l2_clip_threshold": 22.627416997969522, "rel_l2_clip_threshold": 8.0, "sconv_kernel_size": 4,
        "final_logit_softcapping": 30.0, "n_layers_per_attn_res_block": 6,
        "n_routed_experts": 128, "num_experts_per_tok": 8, "intermediate_size": 1152,
        "mlp_gate_softcap": 4.0, "mlp_up_softcap": 25.0, "route_scale": 8.0,
        "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64}
    }))
    .expect("a config")
}

fn gaussian(n: usize, sigma: f64, rng: &mut SplitMix64) -> Vec<f32> {
    (0..n)
        .map(|_| {
            let (u, v) = (rng.next_f64().max(1e-300), rng.next_f64());
            (sigma * (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()) as f32
        })
        .collect()
}

/// BF16 values as a host BF16 tensor (what the loader hands `load_dense`).
fn bf16(v: &[f32], shape: (usize, usize)) -> Tensor {
    let b: Vec<half::bf16> = v.iter().map(|&x| half::bf16::from_f32(x)).collect();
    Tensor::from_vec(b, shape, &Device::Cpu).unwrap()
}

/// An int4 g128 record of random weights, and the loader's BF16 decode of it.
fn int4(name: &str, d_out: usize, d_in: usize, rng: &mut SplitMix64) -> (Record, Tensor) {
    let t = Tensor::from_vec(gaussian(d_out * d_in, 1.0 / (d_in as f64).sqrt(), rng), (d_out, d_in), &Device::Cpu)
        .unwrap();
    let q = llvq_llm::sealed::int4_record(&format!("model.layers.0.attn.{name}.weight"), &t).unwrap();
    let host = bf16(&q.to_f32(), (d_out, d_in));
    (Record::Int4(q), host)
}

/// A Tetra record of random codes with a rotation, and the loader's BF16 decode of it.
fn tetra(name: &str, d_out: usize, d_in: usize, seed: u64) -> (Record, Tensor) {
    let t = Tetra::new();
    let mut rng = SplitMix64::new(seed);
    let s = 1.0 / (d_in as f64).sqrt();
    let m = QuantizedMatrix {
        name: format!("model.layers.0.attn.{name}.weight"),
        d_out,
        d_in,
        codes: (0..d_out * (d_in / DIM))
            .map(|_| BlockCode { point: t.decode(rng.next() & LABEL_MASK), gain: (rng.next() & 1) as u32 })
            .collect(),
        row_scales: (0..d_out).map(|_| s * (0.5 + rng.next_f64())).collect(),
        centroids: vec![0.7, 1.1],
        rotation_seed: Some(0x7210 ^ seed),
        shell_cap: TETRA_SHELL_CAP,
        tail: vec![],
    };
    let cbs = Codebooks::new();
    let mut b = Vec::new();
    write_matrix_with(&mut b, VERSION, cbs.get(llvq_artifact::CodeKind::Tetra).unwrap(), &m).unwrap();
    let read = || llvq_artifact::read_record(&mut std::io::Cursor::new(&b[..]), VERSION).unwrap();
    let Record::Lattice(raw) = read() else { panic!("a lattice record reads back as one") };
    let host = bf16(&decode_matrix(&decode_raw(raw, &cbs).unwrap()), (d_out, d_in));
    (read(), host)
}

struct Layer {
    w: AttnWeights,
    recs: Vec<(&'static str, Record)>,
    xs: Vec<[Tensor; 3]>,
    a: Vec<Tensor>,
}

/// One layer, dynamic convolution; `lattice`: `wq_du` and `wk_dv` as Tetra records.
fn layer(lattice: bool, dev: &Device) -> Layer {
    let mut rng = SplitMix64::new(0xC0DE_A77E);
    let (din, c) = (NH * HD, NKV * HD);
    let s = 1.0 / (H as f64).sqrt();
    let mut plain = |n: usize, sigma: f64, shape: (usize, usize)| bf16(&gaussian(n, sigma, &mut rng), shape);
    let mut wq = plain(din * H, s, (din, H));
    let sink = plain(NH * H, s, (NH, H));
    let mut wk = plain(c * H, 2.0 * s, (c, H));
    let q_scale = plain(NH * HD, 0.5, (NH, HD)).affine(1.0, 2.0).unwrap();
    let rel_scale = plain(NH * DR, 0.5, (NH, DR)).affine(1.0, 2.5).unwrap();
    let rel_proj = plain(DR * EXT, 0.25, (DR, EXT));
    let k_static = plain(TAPS * c, 0.5, (TAPS, c));
    let k_proj = plain(NKV * TAPS * H, 0.3 * s, (NKV * TAPS, H));
    let v_static = plain(TAPS * c, 0.5, (TAPS, c));
    let v_proj = plain(NKV * TAPS * H, 0.3 * s, (NKV * TAPS, H));
    let mut rng = SplitMix64::new(0xC0DE_0002);
    let mut recs = Vec::new();
    let (r, wr) = int4("wr_du", NH * DR, H, &mut rng);
    recs.push(("wr", r));
    let (r, gate) = int4("gate_attn", din, H, &mut rng);
    recs.push(("gate", r));
    let (r, wv) = int4("wv_dv", c, H, &mut rng);
    recs.push(("wv", r));
    let (r, wo) = int4("wo_ud", H, din, &mut rng);
    recs.push(("wo", r));
    if lattice {
        let (r, t) = tetra("wq_du", din, H, 0x51);
        recs.push(("wq", r));
        wq = t;
        let (r, t) = tetra("wk_dv", c, H, 0x52);
        recs.push(("wk", r));
        wk = t;
    }
    let to_f32 = |t: Tensor| t.to_dtype(DType::F32).unwrap();
    let w = AttnWeights {
        heads: NH,
        kv_heads: NKV,
        head_dim: HD,
        sliding: false,
        rel_extent: EXT,
        wq,
        q_scale: to_f32(q_scale),
        wk,
        k_conv: KvConv::Dynamic { static_w: to_f32(k_static), weight_proj: k_proj },
        wv,
        v_conv: KvConv::Dynamic { static_w: to_f32(v_static), weight_proj: v_proj },
        gate,
        wo,
        sink,
        wr,
        rel_scale: to_f32(rel_scale),
        rel_proj: to_f32(rel_proj),
        dense: None,
        cpu: None,
    };
    let mut rng = SplitMix64::new(0xC0DE_0003);
    let mut x = |n: usize| Tensor::from_vec(gaussian(n, 1.0, &mut rng), (1, n), dev).unwrap();
    let xs = (0..3).map(|_| [x(H), x(H), x(H)]).collect();
    let a = (0..3).map(|_| x(din)).collect();
    Layer { w, recs, xs, a }
}

fn mats(l: &Layer) -> CodedMats<'_> {
    let get = |n: &str| l.recs.iter().find(|r| r.0 == n).map(|r| &r.1);
    CodedMats { wq: get("wq"), wr: get("wr"), gate: get("gate"), wk: get("wk"), wv: get("wv"), wo: get("wo") }
}

fn host(t: &Tensor) -> Vec<f32> {
    t.flatten_all().unwrap().to_dtype(DType::F32).unwrap().to_vec1().unwrap()
}

/// (differing elements, worst |a-b| / max|b|) of two tensors.
fn diff(a: &Tensor, b: &Tensor) -> (usize, f64) {
    let (a, b) = (host(a), host(b));
    assert_eq!(a.len(), b.len());
    let scale = b.iter().fold(0f64, |m, &v| m.max(v.abs() as f64)).max(1e-30);
    let n = a.iter().zip(&b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
    let worst = a.iter().zip(&b).fold(0f64, |m, (x, y)| m.max((*x as f64 - *y as f64).abs()));
    (n, worst / scale)
}

/// Every output of three steps, the BF16 path against the coded one:
/// (name, differing elements, worst relative difference).
fn run(lattice: bool) -> Result<Vec<(&'static str, usize, f64)>> {
    let dev = Device::new_cuda(0)?;
    let cfg = cfg();
    let l = layer(lattice, &dev);
    let k = std::sync::Arc::new(AttnDense::new(&dev)?);
    let plain = AttnDenseWeights::new(&l.w, &cfg, &dev)?;
    let coded = AttnDenseWeights::new_coded(&l.w, &cfg, &dev, &k, &mats(&l))?;
    assert!(
        coded.bytes_read() < plain.bytes_read(),
        "the coded layer reads {} bytes, the BF16 one {}",
        coded.bytes_read(),
        plain.bytes_read()
    );
    println!("bytes a visit reads: BF16 {}, coded {}", plain.bytes_read(), coded.bytes_read());
    let mut rp = KvRings::new(&dev, &plain, None, None)?;
    let mut rc = KvRings::new(&dev, &coded, None, None)?;
    let mut out = Vec::new();
    for step in 0..3 {
        let [xq, xk, xv] = &l.xs[step];
        let p = k.stage_in(&plain, xq, xk, xv, 8191 + step, &mut rp)?;
        let c = k.stage_in(&coded, xq, xk, xv, 8191 + step, &mut rc)?;
        for (name, a, b) in [
            ("q", &c.q, &p.q),
            ("k", &c.k, &p.k),
            ("v", &c.v, &p.v),
            ("rel_logits", &c.rel_logits, &p.rel_logits),
            ("sinks", &c.sinks, &p.sinks),
            ("gate", &c.gate, &p.gate),
        ] {
            let (n, w) = diff(a, b);
            out.push((name, n, w));
        }
        // Both on the BF16 path's gate, so stage_out is read alone.
        let (n, w) = diff(&k.stage_out(&coded, &l.a[step], &p.gate)?, &k.stage_out(&plain, &l.a[step], &p.gate)?);
        out.push(("stage_out", n, w));
        let like = xq;
        let (n, w) = diff(&rc.k.state(&k, like)?, &rp.k.state(&k, like)?);
        out.push(("ring_k", n, w));
        let (n, w) = diff(&rc.v.state(&k, like)?, &rp.v.state(&k, like)?);
        out.push(("ring_v", n, w));
    }
    // A several-row call: the seven matrices widened, bit for bit.
    let (fp, fc) = (FusedAttn::new(k.clone(), plain, &dev), FusedAttn::new(k.clone(), coded, &dev));
    let (wp, wc) = (fp.widen()?, fc.widen()?);
    for (name, a, b) in [
        ("widen wq", &wc.wq, &wp.wq),
        ("widen wr", &wc.wr, &wp.wr),
        ("widen sink", &wc.sink, &wp.sink),
        ("widen gate", &wc.gate, &wp.gate),
        ("widen wk", &wc.wk, &wp.wk),
        ("widen wv", &wc.wv, &wp.wv),
        ("widen wo", &wc.wo, &wp.wo),
    ] {
        let (n, w) = diff(a, b);
        out.push((name, n, w));
    }
    for (name, n, w) in &out {
        println!("{name:>12}: {n} differing, worst {w:.3e} of the largest");
    }
    Ok(out)
}

#[test]
fn int4_records_give_the_bf16_path_bit_for_bit() -> Result<()> {
    for (name, n, _) in run(false)? {
        assert_eq!(n, 0, "{name}: an int4 run must give the BF16 path's bits");
    }
    Ok(())
}

/// The class B bound on the outputs once `wq_du` and `wk_dv` are lattice runs.
const LATTICE_REL: f64 = 1e-3;

#[test]
fn lattice_records_are_class_b_and_widen_exactly() -> Result<()> {
    for (name, n, w) in run(true)? {
        if name.starts_with("widen") || name == "stage_out" || name == "ring_v" || name == "v" || name == "gate" {
            // No lattice row reaches these: wo, wv and gate are int4 records.
            assert_eq!(n, 0, "{name}: no lattice row reaches it, it must be bit for bit");
        } else {
            assert!(w <= LATTICE_REL, "{name}: {w:.3e} of the largest, over {LATTICE_REL:e}");
        }
    }
    Ok(())
}
