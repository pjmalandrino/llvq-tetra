//! Attention matrices read from record files instead of the checkpoint
//! (`inkling::loader::NativeCheckpoint::open_with_attention`): what a file
//! set smaller than the served one stores for `wq_du`, `wk_dv` and the four
//! int4 matrices.
//!
//! Three claims:
//!
//! 1. A record is served under the name the mapping would have used, as the
//!    decode of the record rounded to BF16, and the f32 read is that rounding
//!    widened. A tensor with no record still comes from the mapping.
//! 2. Every file set that would give a matrix two values, or a record that is
//!    not one of the six attention matrices, is refused by name.
//! 3. The name rule accepts the six matrices and nothing else.
//!
//! In-memory records and a checkpoint of a few kilobytes: always in the fast
//! loop. The real records are held by `the_real_records_are_their_reconstructions`,
//! which needs the files of 2026-11-22 and fails naming them.

use candle_core::{DType, Device, Tensor};
use llvq_artifact::{decode_matrix, decode_raw, write_matrix_with, Codebooks, QuantizedMatrix, Record, TETRA_SHELL_CAP};
use llvq_core::{SplitMix64, DIM};
use llvq_llm::inkling::loader::{coded_attention_name, NativeCheckpoint, CODED_ATTENTION};
use llvq_llm::inkseal::VERSION;
use llvq_quant::quantizer::BlockCode;
use llvq_search::tetra::{Tetra, LABEL_MASK};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("llvq-coded-attn-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(d.join("attention")).unwrap();
    d
}

/// A checkpoint holding `names` as BF16 `[2, 3]` tensors, each filled with
/// its own value, under the native prefix.
fn checkpoint(dir: &Path, names: &[&str]) -> PathBuf {
    let map: HashMap<String, Tensor> = names
        .iter()
        .enumerate()
        .map(|(i, n)| {
            let t = Tensor::full(0.5f32 + i as f32, (2, 3), &Device::Cpu).unwrap().to_dtype(DType::BF16).unwrap();
            (format!("model.llm.{n}"), t)
        })
        .collect();
    let p = dir.join("model.safetensors");
    candle_core::safetensors::save(&map, &p).unwrap();
    p
}

/// A Tetra record of `d_out x d_in` under `name`, as bytes, and its decode.
fn lattice_record(name: &str, d_out: usize, d_in: usize, seed: u64) -> (Vec<u8>, Vec<f32>) {
    let tetra = Tetra::new();
    let mut rng = SplitMix64::new(seed);
    let m = QuantizedMatrix {
        name: name.to_string(),
        d_out,
        d_in,
        codes: (0..d_out * (d_in / DIM))
            .map(|_| BlockCode { point: tetra.decode(rng.next() & LABEL_MASK), gain: (rng.next() & 1) as u32 })
            .collect(),
        row_scales: (0..d_out).map(|_| 1e-3 + rng.next_f64()).collect(),
        centroids: vec![0.7, 1.1],
        rotation_seed: Some(0x7210),
        shell_cap: TETRA_SHELL_CAP,
        tail: vec![],
    };
    let cbs = Codebooks::new();
    let mut b = Vec::new();
    write_matrix_with(&mut b, VERSION, cbs.get(llvq_artifact::CodeKind::Tetra).unwrap(), &m).unwrap();
    // The decode the loader must serve is the one of the bytes, not of `m`.
    let Record::Lattice(raw) = llvq_artifact::read_record(&mut std::io::Cursor::new(&b[..]), VERSION).unwrap() else {
        panic!("a lattice record reads back as one")
    };
    let back = decode_raw(raw, &cbs).unwrap();
    (b, decode_matrix(&back))
}

/// An int4 g128 record of `d_out x 128` under `name`, as bytes, and its decode.
fn int4_record(name: &str, d_out: usize, seed: u64) -> (Vec<u8>, Vec<f32>) {
    let mut rng = SplitMix64::new(seed);
    let v: Vec<f32> = (0..d_out * 128).map(|_| rng.next_gaussian() as f32 * 0.02).collect();
    let q = llvq_llm::sealed::int4_record(name, &Tensor::from_vec(v, (d_out, 128), &Device::Cpu).unwrap()).unwrap();
    let d = q.to_f32();
    let mut b = Vec::new();
    llvq_artifact::write_record(&mut b, VERSION, &Record::Int4(q)).unwrap();
    (b, d)
}

fn bf16(v: &[f32]) -> Vec<half::bf16> {
    v.iter().map(|&x| half::bf16::from_f32(x)).collect()
}

const WQ: &str = "model.layers.0.attn.wq_du.weight";
const WV: &str = "model.layers.3.attn.wv_dv.weight";

#[test]
fn a_record_is_served_rounded_to_bf16_under_the_mappings_name() {
    let d = scratch("serve");
    let ck = checkpoint(&d, &["norm.weight", "layers.0.attn.wk_dv.weight"]);
    let (lb, lv) = lattice_record(WQ, 3, 2 * DIM, 0xA77E_0001);
    let (ib, iv) = int4_record(WV, 2, 0xA77E_0002);
    std::fs::write(d.join("attention").join(format!("{WQ}.llvqrec")), lb).unwrap();
    std::fs::write(d.join("attention").join(format!("{WV}.llvqrec")), ib).unwrap();
    // The claim is about a rounding: the decodes must not already be BF16 values.
    for v in [&lv, &iv] {
        assert!(v.iter().any(|&x| half::bf16::from_f32(x).to_f32() != x), "the fixture decodes to BF16 values only");
    }

    let c = NativeCheckpoint::open_with_attention(&ck, Some(&d.join("attention"))).unwrap();
    assert_eq!(c.coded_names(), ["layers.0.attn.wq_du.weight", "layers.3.attn.wv_dv.weight"]);
    for (name, want, shape) in [("layers.0.attn.wq_du.weight", &lv, (3, 2 * DIM)), ("layers.3.attn.wv_dv.weight", &iv, (2, 128))] {
        assert!(c.has(name), "{name}");
        let raw = c.raw(name, &Device::Cpu).unwrap();
        assert_eq!(raw.dtype(), DType::BF16, "{name}: the file dtype of an attention matrix");
        assert_eq!(raw.dims2().unwrap(), shape, "{name}");
        let got = raw.flatten_all().unwrap().to_vec1::<half::bf16>().unwrap();
        assert!(got.iter().zip(bf16(want)).all(|(a, b)| a.to_bits() == b.to_bits()), "{name}: not the decode rounded to BF16");
        let wide = c.f32(name, &Device::Cpu).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert!(wide.iter().zip(&got).all(|(a, b)| a.to_bits() == b.to_f32().to_bits()), "{name}: f32 is not the BF16 widened");
    }
    // A tensor without a record is the mapping's.
    assert!(c.coded_names().iter().all(|n| !n.contains("wk_dv")));
    let wk = c.f32("layers.0.attn.wk_dv.weight", &Device::Cpu).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
    assert_eq!(wk, vec![1.5f32; 6]);
    assert!(!c.has("layers.1.attn.wq_du.weight"));
    // No directory: the checkpoint alone, and the matrix is then absent.
    let plain = NativeCheckpoint::open_with_attention(&ck, None).unwrap();
    assert!(plain.coded_names().is_empty() && !plain.has("layers.0.attn.wq_du.weight"));
    std::fs::remove_dir_all(&d).unwrap();
}

fn refusal(d: &Path, ck: &Path) -> String {
    match NativeCheckpoint::open_with_attention(ck, Some(&d.join("attention"))) {
        Ok(c) => panic!("accepted, serving {:?}", c.coded_names()),
        Err(e) => format!("{e:#}"),
    }
}

#[test]
fn a_file_set_that_gives_a_matrix_two_values_is_refused_by_name() {
    // in the mapping and in a record
    let d = scratch("both");
    let ck = checkpoint(&d, &["layers.0.attn.wq_du.weight"]);
    std::fs::write(d.join("attention").join("a.llvqrec"), lattice_record(WQ, 2, DIM, 1).0).unwrap();
    let e = refusal(&d, &ck);
    assert!(e.contains(WQ) && e.contains("one value"), "{e}");
    std::fs::remove_dir_all(&d).unwrap();

    // in two record files
    let d = scratch("twice");
    let ck = checkpoint(&d, &["norm.weight"]);
    std::fs::write(d.join("attention").join("a.llvqrec"), lattice_record(WQ, 2, DIM, 1).0).unwrap();
    std::fs::write(d.join("attention").join("b.llvqrec"), lattice_record(WQ, 2, DIM, 2).0).unwrap();
    let e = refusal(&d, &ck);
    assert!(e.contains(WQ) && e.contains("twice") && e.contains("b.llvqrec"), "{e}");
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn what_is_not_an_attention_record_is_refused_by_name() {
    let ck_dir = scratch("ck");
    let ck = checkpoint(&ck_dir, &["norm.weight"]);
    for (tag, name, want) in [
        ("sink", "model.layers.0.attn.attn_sink_proj.weight", "attn_sink_proj"),
        ("expert", "model.layers.0.mlp.experts.3.gate_proj.weight", "mlp.experts"),
        ("native", "model.llm.layers.0.attn.wq_du.weight", "model.llm.layers"),
    ] {
        let d = scratch(tag);
        std::fs::write(d.join("attention").join("a.llvqrec"), lattice_record(name, 2, DIM, 3).0).unwrap();
        let e = refusal(&d, &ck);
        assert!(e.contains(want) && e.contains("not one of the attention matrices"), "{tag}: {e}");
        std::fs::remove_dir_all(&d).unwrap();
    }
    // a file that is not a record file
    let d = scratch("stray");
    std::fs::write(d.join("attention").join("a.llvqrec"), lattice_record(WQ, 2, DIM, 1).0).unwrap();
    std::fs::write(d.join("attention").join("notes.txt"), b"x").unwrap();
    let e = refusal(&d, &ck);
    assert!(e.contains("notes.txt") && e.contains("not a record file"), "{e}");
    std::fs::remove_dir_all(&d).unwrap();
    // an empty directory, and one that is not there
    let d = scratch("empty");
    assert!(refusal(&d, &ck).contains("no record file"));
    std::fs::remove_dir_all(d.join("attention")).unwrap();
    assert!(refusal(&d, &ck).contains("attention records"));
    std::fs::remove_dir_all(&d).unwrap();
    std::fs::remove_dir_all(&ck_dir).unwrap();
}

#[test]
fn the_name_rule_accepts_the_six_matrices_and_nothing_else() {
    for m in CODED_ATTENTION {
        assert_eq!(
            coded_attention_name(&format!("model.layers.17.attn.{m}.weight")).as_deref(),
            Some(format!("layers.17.attn.{m}.weight").as_str())
        );
    }
    for bad in [
        "layers.0.attn.wq_du.weight",
        "model.llm.layers.0.attn.wq_du.weight",
        "model.layers.00.attn.wq_du.weight",
        "model.layers.-1.attn.wq_du.weight",
        "model.layers.0.attn.wq_du.weight.x",
        "model.layers.0.attn.wq_du.bias",
        "model.layers.0.attn.attn_sink_proj.weight",
        "model.layers.0.mlp.wq_du.weight",
        "model.embed.weight",
    ] {
        assert_eq!(coded_attention_name(bad), None, "{bad}");
    }
}

/// The records of 2026-11-22 (`bin/inkwh`, 24 layers, six matrices each) and
/// the reconstructions the size ladder of 2026-12-05 was scored with: every
/// matrix the loader serves is its `.f32` reconstruction rounded to BF16.
/// Needs the record directory, named by `LLVQ_INKLING_ATTN` (default
/// `~/llvq-inkling-mini/lot1-b/attn`), and a checkpoint that holds none of
/// the six matrices, named by `LLVQ_INKLING_SLIM` (written by
/// `ops/inkling/slim_checkpoint.py`), and the text config, named by
/// `LLVQ_INKLING_CONFIG` (default `~/llvq-inkling-mini/textonly/config.json`).
#[test]
#[ignore = "needs the attention records of 2026-11-22 and a slim checkpoint"]
fn the_real_records_are_their_reconstructions() {
    let home = std::env::var("HOME").unwrap();
    let attn = PathBuf::from(std::env::var("LLVQ_INKLING_ATTN").unwrap_or(format!("{home}/llvq-inkling-mini/lot1-b/attn")));
    let slim = PathBuf::from(
        std::env::var("LLVQ_INKLING_SLIM").expect("LLVQ_INKLING_SLIM: a checkpoint without the six coded attention matrices"),
    );
    assert!(attn.is_dir(), "{}: the attention records of 2026-11-22 are missing", attn.display());
    assert!(slim.is_file(), "{}: the slim checkpoint is missing", slim.display());
    // One flat directory of links to the records, as a published set holds them.
    let d = scratch("real");
    let mut recon: HashMap<String, PathBuf> = HashMap::new();
    for dir in llvq_llm::inkseal::wh_dirs_under(&attn).unwrap() {
        for e in llvq_llm::inkseal::wh_entries(&dir).unwrap() {
            llvq_platform::fs::symlink_file(&e.record, d.join("attention").join(format!("{}.llvqrec", e.name))).unwrap();
            recon.insert(coded_attention_name(&e.name).unwrap_or_else(|| panic!("{}", e.name)), e.recon);
        }
    }
    assert_eq!(recon.len(), 24 * CODED_ATTENTION.len(), "records under {}", attn.display());
    let c = NativeCheckpoint::open_with_attention(&slim, Some(&d.join("attention"))).unwrap();
    assert_eq!(c.coded_names().len(), recon.len());
    // Every record is of a layer and a shape the model's config reads.
    let config = PathBuf::from(std::env::var("LLVQ_INKLING_CONFIG").unwrap_or(format!("{home}/llvq-inkling-mini/textonly/config.json")));
    let cfg = llvq_llm::inkling::config::InklingConfig::from_file(&config).unwrap();
    c.check_coded_attention(&cfg).unwrap();
    let mut values = 0usize;
    for name in c.coded_names() {
        let got = c.raw(name, &Device::Cpu).unwrap().flatten_all().unwrap().to_vec1::<half::bf16>().unwrap();
        let bytes = std::fs::read(&recon[name]).unwrap();
        assert_eq!(bytes.len(), 4 * got.len(), "{name}: the reconstruction's size");
        let differ = bytes
            .chunks_exact(4)
            .zip(&got)
            .filter(|(b, g)| half::bf16::from_f32(f32::from_le_bytes([b[0], b[1], b[2], b[3]])).to_bits() != g.to_bits())
            .count();
        assert_eq!(differ, 0, "{name}: {differ} of {} values are not the reconstruction rounded to BF16", got.len());
        values += got.len();
    }
    println!("{} matrices, {values} values: each the reconstruction rounded to BF16", recon.len());
    std::fs::remove_dir_all(&d).unwrap();
}

/// A config of 12 layers, hidden 48, 4 heads of 8, 2 key-value heads,
/// relative width 4: `wq_du` `[32, 48]`, `wv_dv` `[16, 48]`, `wr_du` `[16, 48]`.
fn tiny_config(dir: &Path) -> llvq_llm::inkling::config::InklingConfig {
    let json = serde_json::json!({
        "hidden_size": 48, "num_hidden_layers": 12, "vocab_size": 64, "unpadded_vocab_size": 60,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
        "swa_head_dim": 8, "swa_num_attention_heads": 4, "swa_num_key_value_heads": 2,
        "sliding_window_size": 16, "d_rel": 4, "rel_extent": 16,
        "log_scaling_n_floor": 8192, "log_scaling_alpha": 0.1, "rms_norm_eps": 1e-6,
        "qk_l2_clip_threshold": 22.6, "rel_l2_clip_threshold": 8.0, "sconv_kernel_size": 4,
        "final_logit_softcapping": 30.0, "n_layers_per_attn_res_block": 6,
        "n_routed_experts": 8, "num_experts_per_tok": 2, "intermediate_size": 24,
        "mlp_gate_softcap": 4.0, "mlp_up_softcap": 25.0, "route_scale": 8.0,
        "loop_config": {"core_start": 6, "core_end": 12, "num_passes": 3, "gate_rank": 4}
    });
    let p = dir.join("config.json");
    std::fs::write(&p, json.to_string()).unwrap();
    llvq_llm::inkling::config::InklingConfig::from_file(&p).unwrap()
}

/// The records `(name, d_out, d_in)` written to a fresh file set, opened, and
/// checked against the tiny config: `Err` carries the refusal.
fn check_against_config(tag: &str, records: &[(&str, usize, usize)]) -> Result<(), String> {
    let d = scratch(tag);
    let ck = checkpoint(&d, &["norm.weight"]);
    let cfg = tiny_config(&d);
    for (i, &(name, rows, cols)) in records.iter().enumerate() {
        std::fs::write(d.join("attention").join(format!("{name}.llvqrec")), lattice_record(name, rows, cols, 10 + i as u64).0)
            .unwrap();
    }
    let c = NativeCheckpoint::open_with_attention(&ck, Some(&d.join("attention"))).unwrap();
    let r = c.check_coded_attention(&cfg).map_err(|e| format!("{e:#}"));
    std::fs::remove_dir_all(&d).unwrap();
    r
}

#[test]
fn a_record_the_config_has_no_use_for_is_refused_by_name() {
    // the shapes the config wants pass
    check_against_config(
        "cfg-ok",
        &[
            ("model.layers.0.attn.wq_du.weight", 32, 48),
            ("model.layers.11.attn.wv_dv.weight", 16, 48),
            ("model.layers.5.attn.wr_du.weight", 16, 48),
        ],
    )
    .unwrap();
    // a layer past the last
    let e = check_against_config("cfg-layer", &[("model.layers.12.attn.wq_du.weight", 32, 48)]).unwrap_err();
    assert!(e.contains("layers.12.attn.wq_du.weight") && e.contains("layer 12") && e.contains("12 layers"), "{e}");
    // a shape other than the one the layer reads
    let e = check_against_config("cfg-shape", &[("model.layers.3.attn.wv_dv.weight", 32, 48)]).unwrap_err();
    assert!(e.contains("layers.3.attn.wv_dv.weight") && e.contains("(32, 48)") && e.contains("(16, 48)"), "{e}");
}
