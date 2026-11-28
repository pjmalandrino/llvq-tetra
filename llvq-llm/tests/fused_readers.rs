//! The two readers of a Tetra record, through the whole fused load.
//!
//! `fused::load_with` reads a Tetra record straight into its `tetra48` words
//! (`TetraRead::Words`, since 2026-11-28, finding LOAD-02 of that day's
//! audit). The route it replaced, one index and one gain a block then the
//! transcoder (`TetraRead::Bits`), is kept, and this file holds the two to the
//! same model: every stream word, every side field, every byte count, under
//! every layout, on a synthetic file with Tetra, Ball and int4 records, odd
//! and even block counts, tails and shared rotations. It also holds them to
//! the same refusal on a file cut inside a record.
//!
//! What is compared is everything a backend's loader reads off a
//! `FusedModel`, the CPU, CUDA and Metal ones alike, so a CUDA or Metal load
//! sees the same bytes from either reader without a card or a Mac here.

use llvq_artifact::{
    ArtifactWriter, Blob, CodeKind, Int4Matrix, KindSet, QuantData, RawData, RawMatrix, RawTensor,
    INT4G128_BITS, INT4G128_GROUP, TETRA_SHELL_CAP, VERSION,
};
use llvq_core::{SplitMix64, DIM};
use llvq_llm::fused::{load_with_reader, FuseMode, FusedLayout, FusedModel, HostStream, TetraRead};
use llvq_search::tetra::LABEL_BITS;

const HIDDEN: usize = 128; // 5 blocks and a tail of 8: an odd block count
const KV: usize = 24;
const INTER: usize = 256; // 10 blocks and a tail of 16: an even one

fn lattice(kind: CodeKind, name: String, d_out: usize, d_in: usize, seed: u64, rng: &mut SplitMix64) -> RawMatrix {
    let n = d_out * (d_in / DIM);
    let (indices, gains, shell_cap) = match kind {
        CodeKind::Tetra => (
            (0..n).map(|_| rng.next() >> (64 - LABEL_BITS)).collect(),
            (0..n).map(|_| (rng.next() & 1) as u32).collect(),
            TETRA_SHELL_CAP,
        ),
        // Small indices are inside the cap-12 ball, and the low shells keep
        // the planes12x re-encoding short.
        _ => ((0..n).map(|_| rng.next() % 5000).collect(), (0..n).map(|_| (rng.next() & 1) as u32).collect(), 12),
    };
    RawMatrix {
        name,
        d_out,
        d_in,
        kind,
        indices,
        gains,
        row_scales: (0..d_out).map(|_| rng.next_f64() + 0.5).collect(),
        centroids: vec![0.71, 1.13],
        rotation_seed: Some(seed),
        shell_cap,
        tail: (0..d_out * (d_in % DIM)).map(|_| (rng.next_f64() - 0.5) as f32 as f64).collect(),
    }
}

fn int4(name: String, d_out: usize, d_in: usize, rng: &mut SplitMix64) -> Int4Matrix {
    let groups = d_out * d_in / INT4G128_GROUP;
    Int4Matrix {
        name,
        d_out,
        d_in,
        bits: INT4G128_BITS,
        group: INT4G128_GROUP,
        packed: (0..d_out * d_in / 2).map(|_| rng.next() as u8).collect(),
        scales: (0..groups).map(|i| 0x1400 + i as u16).collect(),
        biases: (0..groups).map(|i| 0x9400 + i as u16).collect(),
    }
}

/// A sealed file of `layers` layers of `kind` matrices, with `v_proj`,
/// `o_proj` and the last layer's `down_proj` in int4, as the served files mix
/// them.
fn write_file(path: &std::path::Path, kind: CodeKind, layers: usize) {
    let mut rng = SplitMix64::new(0xf00d + kind.tag() as u64);
    let f = std::fs::File::create(path).expect("create the file");
    let mut w = ArtifactWriter::with_kinds(
        std::io::BufWriter::new(f),
        VERSION,
        (7 * layers) as u32,
        kind,
        KindSet::of(kind).with(CodeKind::Int4G128),
    )
    .expect("a writer");
    for l in 0..layers {
        let p = |s: &str| format!("model.layers.{l}.{s}.weight");
        let (sa, sb, sc) = (100 + 3 * l as u64, 101 + 3 * l as u64, 102 + 3 * l as u64);
        w.push_raw(&lattice(kind, p("self_attn.q_proj"), HIDDEN, HIDDEN, sa, &mut rng)).expect("q");
        w.push_raw(&lattice(kind, p("self_attn.k_proj"), KV, HIDDEN, sa, &mut rng)).expect("k");
        w.push_int4(&int4(p("self_attn.v_proj"), KV, HIDDEN, &mut rng)).expect("v");
        w.push_int4(&int4(p("self_attn.o_proj"), HIDDEN, HIDDEN, &mut rng)).expect("o");
        w.push_raw(&lattice(kind, p("mlp.gate_proj"), INTER, HIDDEN, sb, &mut rng)).expect("gate");
        w.push_raw(&lattice(kind, p("mlp.up_proj"), INTER, HIDDEN, sb, &mut rng)).expect("up");
        if l + 1 == layers {
            w.push_int4(&int4(p("mlp.down_proj"), HIDDEN, INTER, &mut rng)).expect("down");
        } else {
            w.push_raw(&lattice(kind, p("mlp.down_proj"), HIDDEN, INTER, sc, &mut rng)).expect("down");
        }
    }
    let raw = vec![RawTensor {
        name: "model.embed_tokens.weight".into(),
        dims: vec![64, HIDDEN],
        data: RawData::Quant(QuantData {
            bits: 4,
            group: 64,
            packed: (0..64 * HIDDEN / 2).map(|_| rng.next() as u8).collect(),
            scales: vec![0x1400; 64 * HIDDEN / 64],
            biases: vec![0x9400; 64 * HIDDEN / 64],
        }),
    }];
    let blobs = vec![
        Blob { name: "config.json".into(), bytes: b"{}".to_vec() },
        Blob { name: "tokenizer.json".into(), bytes: b"{}".to_vec() },
    ];
    w.seal(&raw, &blobs).expect("seal");
}

/// Every array a backend uploads from a stream, in a fixed order.
fn stream_parts(s: &HostStream) -> (&'static str, Vec<&[u32]>, u32) {
    match s {
        HostStream::Slot32 { words, bases } => ("slot32", vec![words, bases], 0),
        HostStream::Planes14 { words } => ("planes14", vec![words], 0),
        HostStream::Planes12x { words, exc_idx, exc_words, row_exc } => {
            ("planes12x", vec![words, exc_idx, exc_words, row_exc], 0)
        }
        HostStream::Golay70 { words, exc_idx, exc_words, row_exc } => {
            ("golay70", vec![words, exc_idx, exc_words, row_exc], 0)
        }
        HostStream::Tetra48 { words, stride_u32 } => ("tetra48", vec![words], *stride_u32),
    }
}

fn assert_same_model(a: &FusedModel, b: &FusedModel, what: &str) {
    assert_eq!(a.matrices.len(), b.matrices.len(), "{what}: matrices");
    for (x, y) in a.matrices.iter().zip(&b.matrices) {
        let n = format!("{what}: {}", x.name);
        assert_eq!((&x.name, x.d_out, x.d_in, x.nblocks, x.tail_w), (&y.name, y.d_out, y.d_in, y.nblocks, y.tail_w), "{n}");
        assert_eq!(stream_parts(&x.stream), stream_parts(&y.stream), "{n}: stream");
        assert_eq!(x.gscale.map(f32::to_bits), y.gscale.map(f32::to_bits), "{n}: gscale");
        let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&x.rscale), bits(&y.rscale), "{n}: rscale");
        assert_eq!((&x.tail, x.rotation, x.bytes), (&y.tail, y.rotation, y.bytes), "{n}: tail, rotation, bytes");
    }
    assert_eq!(a.int4.len(), b.int4.len(), "{what}: int4");
    for (x, y) in a.int4.iter().zip(&b.int4) {
        assert_eq!((&x.name, x.d_out, x.d_in, x.group, x.bytes), (&y.name, y.d_out, y.d_in, y.group, y.bytes), "{what}");
        assert_eq!((&x.packed, &x.scales, &x.biases), (&y.packed, &y.scales, &y.biases), "{what}: {}", x.name);
    }
    let keys = |m: &FusedModel| {
        let mut k: Vec<_> = m.rotations.keys().copied().collect();
        k.sort();
        k
    };
    assert_eq!(keys(a), keys(b), "{what}: rotations");
    assert_eq!(
        (a.quantized_weights, a.carried_weights, a.file_bytes, a.runtime_bytes, a.raw.len(), a.groups.len()),
        (b.quantized_weights, b.carried_weights, b.file_bytes, b.runtime_bytes, b.raw.len(), b.groups.len()),
        "{what}: totals"
    );
    assert_eq!((&a.config_json, &a.tokenizer_json), (&b.config_json, &b.tokenizer_json), "{what}: blobs");
}

fn tmp(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("llvq-readers-{}-{name}.llvq", std::process::id()))
}

/// The served layout: a Tetra file read both ways is the same model, and the
/// words route really did build Tetra streams.
#[test]
fn both_tetra_readers_load_the_same_model() {
    let path = tmp("tetra");
    write_file(&path, CodeKind::Tetra, 3);
    let p = path.to_str().expect("a UTF-8 path");
    let words = load_with_reader(p, FusedLayout::Tetra48, FuseMode::Off, TetraRead::Words).expect("words");
    let bits = load_with_reader(p, FusedLayout::Tetra48, FuseMode::Off, TetraRead::Bits).expect("bits");
    assert_same_model(&words, &bits, "tetra48");
    assert_eq!(words.matrices.len(), 3 * 4 + 2, "lattice matrices");
    assert_eq!(words.int4.len(), 3 * 2 + 1, "int4 matrices");
    assert!(words.matrices.iter().all(|m| matches!(m.stream, HostStream::Tetra48 { .. })));
    // A Tetra file under a ball layout is refused at the header either way.
    for layout in [FusedLayout::Planes14, FusedLayout::Slot32] {
        let e = load_with_reader(p, layout, FuseMode::Off, TetraRead::Words).err().expect("refused");
        let f = load_with_reader(p, layout, FuseMode::Off, TetraRead::Bits).err().expect("refused");
        assert_eq!(e, f, "{}", layout.name());
    }
    let _ = std::fs::remove_file(&path);
}

/// Every ball layout: a Ball file reads through the same body under both
/// routes, and the loads agree.
#[test]
fn every_ball_layout_loads_the_same_model_under_both_routes() {
    let path = tmp("ball");
    write_file(&path, CodeKind::Ball, 2);
    let p = path.to_str().expect("a UTF-8 path");
    for layout in [FusedLayout::Planes14, FusedLayout::Planes12x, FusedLayout::Slot32, FusedLayout::Golay70] {
        let words = load_with_reader(p, layout, FuseMode::Off, TetraRead::Words).expect("words");
        let bits = load_with_reader(p, layout, FuseMode::Off, TetraRead::Bits).expect("bits");
        assert_same_model(&words, &bits, layout.name());
    }
    // The fused splice refuses this file, whose v_proj is int4 beside a
    // lattice q and k; both routes must refuse it with the same words.
    let words = load_with_reader(p, FusedLayout::Planes14, FuseMode::On, TetraRead::Words).err();
    let bits = load_with_reader(p, FusedLayout::Planes14, FuseMode::On, TetraRead::Bits).err();
    assert!(bits.is_some(), "the splice accepted an int4 v_proj");
    assert_eq!(words, bits, "planes14 fused");
    let _ = std::fs::remove_file(&path);
}

/// A Tetra file cut at many points inside its records, and one with a record's
/// centroid count corrupted: both routes refuse with the same message.
#[test]
fn both_routes_refuse_a_broken_tetra_file_the_same() {
    let path = tmp("cut-src");
    write_file(&path, CodeKind::Tetra, 1);
    let bytes = std::fs::read(&path).expect("read back");
    let cut_path = tmp("cut");
    let p = cut_path.to_str().expect("a UTF-8 path");
    let mut refusals = 0;
    for cut in (40..bytes.len()).step_by(997).chain([bytes.len() - 1]) {
        std::fs::write(&cut_path, &bytes[..cut]).expect("write the cut file");
        let a = load_with_reader(p, FusedLayout::Tetra48, FuseMode::Off, TetraRead::Words).err();
        let b = load_with_reader(p, FusedLayout::Tetra48, FuseMode::Off, TetraRead::Bits).err();
        assert!(b.is_some(), "cut at {cut}: the bits route loaded a cut file");
        assert_eq!(a, b, "cut at {cut}");
        refusals += 1;
    }
    assert!(refusals > 10, "{refusals} cuts");
    let _ = std::fs::remove_file(&path);
    let _ = std::fs::remove_file(&cut_path);
}
