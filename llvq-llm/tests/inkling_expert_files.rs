//! Expert layers given as files beside the lattice codes
//! (`inkling::expert_files`): the larger sizes of a file set take some layers
//! as the native checkpoint's own tensors (`native/Lxx.safetensors`) and the
//! four FP8 layers as int4 g128 records (`int4/Lxx/codes/eNNN.llvqrec`).
//!
//! Four claims:
//!
//! 1. A layer is given in exactly one of `layers`, `native` and `int4`: one
//!    given twice, or nowhere while the checkpoint does not hold its experts,
//!    is refused by name; so is a file layer the checkpoint also holds.
//! 2. A file of `native` or `int4` that is not a layer of that form is
//!    refused by name, and so is a codes file that does not read as three
//!    int4 records of the right names and shapes.
//! 3. An int4 layer serves each expert as its records decode: values written
//!    by hand decode to the values they stand for, and the parallel decode is
//!    `Int4Matrix::to_f32` bit for bit.
//! 4. A native layer file holds the experts of its layer and nothing else,
//!    and serves them through the checkpoint's own evaluation.
//!
//! Fixtures of a few kilobytes, always in the fast loop. The real files are
//! held by `bin/inkint4 check` (G2 of the 2026-12-06 milestone).

use candle_core::{DType, Device, Tensor};
use llvq_artifact::{Int4Matrix, Record};
use llvq_core::SplitMix64;
use llvq_llm::inkling::config::InklingConfig;
use llvq_llm::inkling::expert_files::{decode_int4_into, expert_forms, ExpertForm, Int4Layer, NativeLayer};
use llvq_llm::inkling::layers::{experts_forward, ExpertSource, MoeSource, Routing};
use llvq_llm::inkling::loader::NativeCheckpoint;
use llvq_llm::inkseal::VERSION;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("llvq-expert-files-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// `layers/Lxx/VERIFIED` for each of `ls`.
fn lattice(d: &Path, ls: &[usize]) -> PathBuf {
    let dir = d.join("layers");
    for l in ls {
        std::fs::create_dir_all(dir.join(format!("L{l:02}/codes"))).unwrap();
        std::fs::write(dir.join(format!("L{l:02}/VERIFIED")), "t").unwrap();
    }
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// `native/Lxx.safetensors` for each of `ls` (contents not read by the rule).
fn native(d: &Path, ls: &[usize]) -> PathBuf {
    let dir = d.join("native");
    std::fs::create_dir_all(&dir).unwrap();
    for l in ls {
        std::fs::write(dir.join(format!("L{l:02}.safetensors")), "x").unwrap();
    }
    dir
}

/// `int4/Lxx/VERIFIED` for each of `ls`.
fn int4(d: &Path, ls: &[usize]) -> PathBuf {
    let dir = d.join("int4");
    std::fs::create_dir_all(&dir).unwrap();
    for l in ls {
        std::fs::create_dir_all(dir.join(format!("L{l:02}/codes"))).unwrap();
        std::fs::write(dir.join(format!("L{l:02}/VERIFIED")), "t").unwrap();
    }
    dir
}

fn none(_: usize) -> bool {
    false
}

fn refusal(r: anyhow::Result<impl std::fmt::Debug>) -> String {
    match r {
        Ok(v) => panic!("accepted: {v:?}"),
        Err(e) => format!("{e:#}"),
    }
}

#[test]
fn every_layer_takes_the_one_form_it_is_given() {
    let d = scratch("forms");
    let (la, na, i4) = (lattice(&d, &[0, 2]), native(&d, &[1]), int4(&d, &[3]));
    let f = expert_forms(5, Some(&la), Some(&na), Some(&i4), &|l| l == 4).unwrap();
    use ExpertForm::*;
    assert_eq!(f, [Lattice, Native, Lattice, Int4, Checkpoint]);
    // The markers a pull leaves beside an unpacked archive are not layers.
    std::fs::write(i4.join("L03.tar.unpacked"), "sha").unwrap();
    assert_eq!(expert_forms(5, Some(&la), Some(&na), Some(&i4), &|l| l == 4).unwrap()[3], Int4);
    // Neither file directory: the lattice layers and the checkpoint, as before these files.
    assert_eq!(expert_forms(3, Some(&la), None, None, &|l| l == 1).unwrap(), [Lattice, Checkpoint, Lattice]);
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn a_layer_given_twice_is_refused_by_name() {
    let d = scratch("twice");
    let (la, na, i4) = (lattice(&d, &[0, 1]), native(&d, &[1, 2]), int4(&d, &[2]));
    let e = refusal(expert_forms(3, Some(&la), Some(&na), None, &none));
    assert!(e.contains("layer 1 is given twice: in layers and in native"), "{e}");
    let d2 = scratch("twice2");
    let e = refusal(expert_forms(3, Some(&lattice(&d2, &[0])), Some(&native(&d2, &[1, 2])), Some(&i4), &none));
    assert!(e.contains("layer 2 is given twice: in native and in int4"), "{e}");
    std::fs::remove_dir_all(&d).unwrap();
    std::fs::remove_dir_all(&d2).unwrap();
}

#[test]
fn a_layer_given_nowhere_is_refused_by_name() {
    let d = scratch("nowhere");
    let (la, na) = (lattice(&d, &[0]), native(&d, &[1]));
    let e = refusal(expert_forms(3, Some(&la), Some(&na), None, &none));
    assert!(e.contains("layer 2: its experts are given nowhere"), "{e}");
    // No layers directory at all (LLVQ_XXL): the file layers must cover every layer.
    let e = refusal(expert_forms(3, None, Some(&na), Some(&int4(&d, &[2])), &none));
    assert!(e.contains("layer 0: its experts are given nowhere"), "{e}");
    // A file layer the checkpoint also holds has two values.
    let e = refusal(expert_forms(3, Some(&la), Some(&na), None, &|l| l == 1 || l == 2));
    assert!(e.contains("layer 1 is given in native and its experts are also in the checkpoint"), "{e}");
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn a_file_that_is_not_a_layer_of_its_form_is_refused_by_name() {
    let d = scratch("notlayer");
    let la = lattice(&d, &[0, 1, 2]);
    // native: anything but Lxx.safetensors of a layer of the model
    for bad in ["notes.txt", "L1.safetensors", "L07.safetensors", "L01.bin"] {
        let na = d.join(format!("native-{bad}"));
        std::fs::create_dir_all(&na).unwrap();
        std::fs::write(na.join(bad), "x").unwrap();
        let e = refusal(expert_forms(3, Some(&la), Some(&na), None, &none));
        assert!(e.contains(bad) && e.contains("not a layer file"), "{bad}: {e}");
    }
    let empty = d.join("native-empty");
    std::fs::create_dir_all(&empty).unwrap();
    assert!(refusal(expert_forms(3, Some(&la), Some(&empty), None, &none)).contains("no layer file"));
    // int4: a file where a layer directory belongs, a layer out of the model, a layer not VERIFIED
    let i4 = d.join("int4-file");
    std::fs::create_dir_all(&i4).unwrap();
    std::fs::write(i4.join("L01"), "x").unwrap();
    assert!(refusal(expert_forms(3, Some(&lattice(&d, &[0])), None, Some(&i4), &none)).contains("not a layer directory"));
    let i4 = d.join("int4-out");
    std::fs::create_dir_all(i4.join("L09")).unwrap();
    assert!(refusal(expert_forms(3, Some(&la), None, Some(&i4), &none)).contains("not a layer directory"));
    let i4 = d.join("int4-unverified");
    std::fs::create_dir_all(i4.join("L02/codes")).unwrap();
    assert!(refusal(expert_forms(3, Some(&lattice(&d, &[0])), None, Some(&i4), &none)).contains("no VERIFIED file"));
    std::fs::remove_dir_all(&d).unwrap();
}

// ---------------------------------------------------------------------------
// int4 layers
// ---------------------------------------------------------------------------

const H: usize = 128;
const I: usize = 128;

fn record_name(l: usize, e: usize, mat: &str) -> String {
    format!("model.layers.{l}.mlp.experts.{e}.{mat}_proj.weight")
}

fn random_int4(name: &str, d_out: usize, d_in: usize, seed: u64) -> Int4Matrix {
    let mut rng = SplitMix64::new(seed);
    let v: Vec<f32> = (0..d_out * d_in).map(|_| rng.next_gaussian() as f32 * 0.02).collect();
    llvq_llm::sealed::int4_record(name, &Tensor::from_vec(v, (d_out, d_in), &Device::Cpu).unwrap()).unwrap()
}

/// `int4/Lxx` of `experts` random experts; returns the layer directory and the records.
fn int4_layer(d: &Path, l: usize, experts: usize) -> (PathBuf, Vec<[Int4Matrix; 3]>) {
    let dir = d.join(format!("int4/L{l:02}"));
    std::fs::create_dir_all(dir.join("codes")).unwrap();
    std::fs::write(dir.join("VERIFIED"), "t").unwrap();
    let mut all = vec![];
    for e in 0..experts {
        let seed = 0x1274_0000 + (l * 1000 + e) as u64 * 3;
        let m = [
            random_int4(&record_name(l, e, "gate"), I, H, seed),
            random_int4(&record_name(l, e, "up"), I, H, seed + 1),
            random_int4(&record_name(l, e, "down"), H, I, seed + 2),
        ];
        let mut b = vec![];
        for r in &m {
            let rec = Record::Int4(Int4Matrix { name: r.name.clone(), packed: r.packed.clone(), scales: r.scales.clone(), biases: r.biases.clone(), ..*r });
            llvq_artifact::write_record(&mut b, VERSION, &rec).unwrap();
        }
        std::fs::write(dir.join(format!("codes/e{e:03}.llvqrec")), b).unwrap();
        all.push(m);
    }
    (dir, all)
}

#[test]
fn an_int4_record_decodes_to_the_values_it_stands_for() {
    // Written by hand: row 0 is q = 0..15 then 15..0 over one group of 128 (scale 0.5, bias -1),
    // row 1 a second group (scale 2^-10, bias 3); low nibble first.
    let q: Vec<u8> = (0..2 * 128).map(|i| if i % 32 < 16 { (i % 16) as u8 } else { 15 - (i % 16) as u8 }).collect();
    let packed: Vec<u8> = q.chunks(2).map(|p| p[0] | (p[1] << 4)).collect();
    let half = |v: f32| half::f16::from_f32(v).to_bits();
    let m = Int4Matrix {
        name: "m".into(),
        d_out: 2,
        d_in: 128,
        bits: 4,
        group: 128,
        packed,
        scales: vec![half(0.5), half(1.0 / 1024.0)],
        biases: vec![half(-1.0), half(3.0)],
    };
    let mut out = vec![0f32; 256];
    decode_int4_into(&m, &mut out);
    for (i, &v) in out.iter().enumerate() {
        let want = if i < 128 { 0.5 * q[i] as f32 - 1.0 } else { q[i] as f32 / 1024.0 + 3.0 };
        assert_eq!(v, want, "value {i}");
    }
    assert!(out.iter().zip(m.to_f32()).all(|(a, b)| a.to_bits() == b.to_bits()));
}

#[test]
fn an_int4_layer_serves_each_expert_as_its_records_decode() {
    let d = scratch("int4serve");
    let (dir, recs) = int4_layer(&d, 21, 3);
    let layer = Int4Layer::load(&dir, 21, 3, H, I).unwrap();
    assert_eq!(layer.count(), 3);
    for (e, [g, u, dn]) in recs.iter().enumerate() {
        let (gu, down) = layer.expert(e, &Device::Cpu).unwrap();
        assert_eq!((gu.dims2().unwrap(), down.dims2().unwrap()), ((2 * I, H), (H, I)));
        let gu = gu.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let down = down.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let want: Vec<f32> = g.to_f32().into_iter().chain(u.to_f32()).collect();
        assert!(gu.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "expert {e}: gate then up");
        assert!(down.iter().zip(dn.to_f32()).all(|(a, b)| a.to_bits() == b.to_bits()), "expert {e}: down");
    }
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn an_int4_codes_file_that_is_not_its_records_is_refused_by_name() {
    let d = scratch("int4bad");
    let (dir, _) = int4_layer(&d, 20, 2);
    let e1 = dir.join("codes/e001.llvqrec");
    let good = std::fs::read(&e1).unwrap();
    // not a record at all
    std::fs::write(&e1, b"these bytes are not a v5 record").unwrap();
    let e = refusal(Int4Layer::load(&dir, 20, 2, H, I).map(|_| ()));
    assert!(e.contains("e001.llvqrec") && !e.contains("records, an expert has three"), "{e}");
    // two records where three belong
    let two: Vec<u8> = {
        let mut r = std::io::Cursor::new(&good[..]);
        let mut b = vec![];
        for _ in 0..2 {
            let rec = llvq_artifact::read_record(&mut r, VERSION).unwrap();
            llvq_artifact::write_record(&mut b, VERSION, &rec).unwrap();
        }
        b
    };
    std::fs::write(&e1, &two).unwrap();
    assert!(refusal(Int4Layer::load(&dir, 20, 2, H, I).map(|_| ())).contains("e001.llvqrec: 2 records"));
    // the records of another layer
    std::fs::write(&e1, &good).unwrap();
    let e = refusal(Int4Layer::load(&dir, 22, 2, H, I).map(|_| ()));
    assert!(e.contains("where \"model.layers.22.mlp.experts.0.gate_proj.weight\" belongs"), "{e}");
    // a file of the codes directory that is no expert of the layer
    std::fs::write(dir.join("codes/e002.llvqrec"), &good).unwrap();
    let e = refusal(Int4Layer::load(&dir, 20, 2, H, I).map(|_| ()));
    assert!(e.contains("e002.llvqrec: not a record file of this layer"), "{e}");
    std::fs::remove_file(dir.join("codes/e002.llvqrec")).unwrap();
    assert!(Int4Layer::load(&dir, 20, 2, H, I).is_ok());
    std::fs::remove_dir_all(&d).unwrap();
}

// ---------------------------------------------------------------------------
// native layers
// ---------------------------------------------------------------------------

/// The config of a model of hidden 32, intermediate 16 and 2 experts.
fn tiny_config(d: &Path) -> InklingConfig {
    let p = d.join("config.json");
    let json = serde_json::json!({
        "hidden_size": 32, "num_hidden_layers": 12, "vocab_size": 64, "unpadded_vocab_size": 60,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
        "swa_head_dim": 8, "swa_num_attention_heads": 4, "swa_num_key_value_heads": 2,
        "sliding_window_size": 4, "d_rel": 4, "rel_extent": 6,
        "log_scaling_n_floor": 16, "log_scaling_alpha": 0.1, "rms_norm_eps": 1e-6,
        "qk_l2_clip_threshold": 22.6, "rel_l2_clip_threshold": 8.0, "sconv_kernel_size": 4,
        "final_logit_softcapping": 30.0, "n_layers_per_attn_res_block": 6,
        "n_routed_experts": 2, "num_experts_per_tok": 2, "intermediate_size": 16,
        "mlp_gate_softcap": 4.0, "mlp_up_softcap": 25.0, "route_scale": 2.5,
        "loop_config": {"core_start": 6, "core_end": 12, "num_passes": 3, "gate_rank": 4}
    });
    std::fs::write(&p, json.to_string()).unwrap();
    InklingConfig::from_file(&p).unwrap()
}

/// The NVFP4 tensors of layer `l`'s experts, as the native checkpoint names them.
fn nvfp4_tensors(l: usize, seed: u64) -> HashMap<String, Tensor> {
    let mut rng = SplitMix64::new(seed);
    let mut bytes = |n: usize, scale: bool| -> Vec<u8> {
        // scale bytes kept in E4M3's normal range (exponent 5..9): finite, non-zero
        (0..n).map(|_| if scale { (((rng.next() % 5 + 5) << 3) | (rng.next() & 7)) as u8 } else { rng.next() as u8 }).collect()
    };
    let (e, h, i) = (2usize, 32usize, 16usize);
    let mut m = HashMap::new();
    let p = |s: &str| format!("model.llm.layers.{l}.mlp.experts.{s}");
    let raw = |b: Vec<u8>, dt: DType, shape: &[usize]| Tensor::from_raw_buffer(&b, dt, shape, &Device::Cpu).unwrap();
    m.insert(p("w13_weight"), raw(bytes(e * 2 * i * h / 2, false), DType::U8, &[e, 2 * i, h / 2]));
    m.insert(p("w13_weight_scale"), raw(bytes(e * 2 * i * h / 16, true), DType::F8E4M3, &[e, 2 * i, h / 16]));
    m.insert(p("w2_weight"), raw(bytes(e * h * i / 2, false), DType::U8, &[e, h, i / 2]));
    m.insert(p("w2_weight_scale"), raw(bytes(e * h * i / 16, true), DType::F8E4M3, &[e, h, i / 16]));
    for w in ["w13", "w2"] {
        m.insert(p(&format!("{w}_weight_amax")), Tensor::new(&[3.0f32, 5.0], &Device::Cpu).unwrap());
        m.insert(p(&format!("{w}_weight_outer_scale_denominator")), Tensor::new(&[448.0f32 * 6.0], &Device::Cpu).unwrap());
    }
    m
}

#[test]
fn a_native_layer_holds_its_layers_experts_only_and_serves_them_as_the_checkpoint_does() {
    let d = scratch("native");
    let cfg = tiny_config(&d);
    let path = d.join("L01.safetensors");
    candle_core::safetensors::save(&nvfp4_tensors(1, 0x0A71), &path).unwrap();
    let layer = NativeLayer::open(&path, 1, &cfg).unwrap();
    assert_eq!(layer.codec(), "NVFP4");
    // The served MoE is the checkpoint's evaluation of the same mapping.
    let ck = NativeCheckpoint::open(&path).unwrap();
    let x = Tensor::from_vec((0..2 * 32).map(|i| ((i * 7 % 13) as f32 - 6.0) / 8.0).collect::<Vec<f32>>(), (2, 32), &Device::Cpu).unwrap();
    let routing = Routing { indices: vec![vec![0, 1], vec![1]], weights: vec![vec![0.25, 0.75], vec![1.0]], margin: vec![0.0; 2], scores: vec![] };
    let got = layer.moe(&x, &routing, &cfg).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
    let want = experts_forward(&x, &routing, &ck.experts(1).unwrap(), &cfg).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
    assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()));
    assert!(got.iter().any(|v| *v != 0.0) && got.iter().all(|v| v.is_finite()));
    // read as another layer's: its tensors are not that layer's
    let e = refusal(NativeLayer::open(&path, 2, &cfg).map(|_| ()));
    assert!(e.contains("is not an expert tensor of layer 2"), "{e}");
    // a tensor of another layer, or not of the experts, beside them
    for extra in ["model.llm.layers.2.mlp.experts.w2_weight_amax", "model.llm.norm.weight"] {
        let mut t = nvfp4_tensors(1, 0x0A71);
        t.insert(extra.into(), Tensor::new(&[1.0f32, 2.0], &Device::Cpu).unwrap());
        let p = d.join("extra.safetensors");
        candle_core::safetensors::save(&t, &p).unwrap();
        let e = refusal(NativeLayer::open(&p, 1, &cfg).map(|_| ()));
        assert!(e.contains(&format!("tensor {extra} is not an expert tensor of layer 1")), "{e}");
    }
    // a tensor under the layer's expert prefix that is not one of its experts' tensors
    for stray in ["model.llm.layers.1.mlp.experts.foo", "model.llm.layers.1.mlp.experts.w13_weight_extra"] {
        let mut t = nvfp4_tensors(1, 0x0A71);
        t.insert(stray.into(), Tensor::new(&[1.0f32, 2.0], &Device::Cpu).unwrap());
        let p = d.join("stray.safetensors");
        candle_core::safetensors::save(&t, &p).unwrap();
        let e = refusal(NativeLayer::open(&p, 1, &cfg).map(|_| ()));
        assert!(e.contains(&format!("tensor {stray} is not an expert tensor of layer 1")), "{e}");
    }
    // a layer of other shapes than the config's
    let mut wide = cfg.clone();
    wide.intermediate_size = 32;
    assert!(refusal(NativeLayer::open(&path, 1, &wide).map(|_| ())).contains("the config gives"));
    std::fs::remove_dir_all(&d).unwrap();
}
