//! The synthetic Qwen3-shaped sealed file `perfbench write` produces.
//!
//! RANDOM WEIGHTS. The file has the record layout of the served Qwen3-4B
//! object (Tetra projections, int4 g128 `v_proj`, `o_proj` and the middle
//! twelve `down_proj`, an int4 g64 embedding, f16 norms, a config and a toy
//! WordLevel tokenizer), so a loader spends on it what it spends on the real
//! file. Its codes are xorshift noise: a forward pass on it produces nothing,
//! and no quality or token claim may ever be made from it.
//!
//! Ported from the 2026-11-28 scorecard's instrument (`cardbench write`), byte
//! for byte: the same arguments give the same sha256, which
//! `four_b_shape_matches_the_scorecard` pins for one layer. Changing a byte
//! here moves every load timing taken against an older file.

use std::io::{BufWriter, Write};

use llvq_artifact::{
    ArtifactWriter, Blob, CodeKind, Int4Matrix, KindSet, QuantData, RawData, RawMatrix, RawTensor,
    TETRA_SHELL_CAP, VERSION,
};
use llvq_core::DIM;

/// The dimensions the writer needs; the layout rules are the served 4B's.
#[derive(Clone, Copy)]
pub struct Shape {
    pub hidden: usize,
    pub inter: usize,
    pub qo: usize,
    pub kv: usize,
    pub head_dim: usize,
    pub vocab: usize,
}

/// Qwen3-4B, the shape the scorecard times loads on.
pub const QWEN3_4B: Shape = Shape {
    hidden: 2560,
    inter: 9728,
    qo: 4096,
    kv: 1024,
    head_dim: 128,
    vocab: 151936,
};

/// The xorshift64 of the scorecard's writer; its seed is part of the file.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

fn tetra(name: String, d_out: usize, d_in: usize, seed: u64, rng: &mut Rng) -> RawMatrix {
    let n = d_out * (d_in / DIM);
    let mut indices = Vec::with_capacity(n);
    let mut gains = Vec::with_capacity(n);
    for _ in 0..n {
        let x = rng.next();
        indices.push(x & ((1u64 << 47) - 1));
        gains.push((x >> 63) as u32);
    }
    RawMatrix {
        name,
        d_out,
        d_in,
        kind: CodeKind::Tetra,
        indices,
        gains,
        row_scales: (0..d_out).map(|i| 1e-3 + i as f64 * 1e-6).collect(),
        centroids: vec![0.7, 1.1],
        rotation_seed: Some(seed),
        shell_cap: TETRA_SHELL_CAP,
        tail: (0..d_out * (d_in % DIM)).map(|i| (i % 97) as f32 as f64 * 0.01).collect(),
    }
}

fn int4(name: String, d_out: usize, d_in: usize, rng: &mut Rng) -> Int4Matrix {
    let g = d_out * d_in / 128;
    Int4Matrix {
        name,
        d_out,
        d_in,
        bits: 4,
        group: 128,
        packed: (0..d_out * d_in / 2).map(|_| rng.next() as u8).collect(),
        scales: (0..g).map(|i| 0x1400 + (i % 512) as u16).collect(),
        biases: (0..g).map(|i| 0x9400 + (i % 512) as u16).collect(),
    }
}

fn f16t(name: String, n: usize) -> RawTensor {
    RawTensor { name, dims: vec![n], data: RawData::F16(vec![0x3c00; n]) }
}

fn tokenizer_json() -> String {
    let special = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>"];
    let words = ["the", "capital", "of", "France", "is", "a", "cat", "dog", "hello", "world"];
    let mut vocab = Vec::new();
    let mut added = Vec::new();
    for (i, s) in special.iter().enumerate() {
        vocab.push(format!("\"{s}\": {i}"));
        added.push(format!(
            "{{\"id\": {i}, \"content\": \"{s}\", \"single_word\": false, \"lstrip\": false, \"rstrip\": false, \"normalized\": false, \"special\": true}}"
        ));
    }
    vocab.push(format!("\"<unk>\": {}", special.len()));
    for (i, w) in words.iter().enumerate() {
        vocab.push(format!("\"{w}\": {}", special.len() + 1 + i));
    }
    format!(
        "{{\"version\": \"1.0\", \"truncation\": null, \"padding\": null, \"added_tokens\": [{}], \"normalizer\": null, \"pre_tokenizer\": {{\"type\": \"WhitespaceSplit\"}}, \"post_processor\": null, \"decoder\": null, \"model\": {{\"type\": \"WordLevel\", \"vocab\": {{{}}}, \"unk_token\": \"<unk>\"}}}}",
        added.join(", "),
        vocab.join(", ")
    )
}

/// Write `layers` layers of shape `s` to `out`, sealed.
pub fn write(out: impl Write, s: Shape, layers: usize) -> llvq_artifact::Result<()> {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut w = ArtifactWriter::with_kinds(
        BufWriter::with_capacity(1 << 20, out),
        VERSION,
        (7 * layers) as u32,
        CodeKind::Tetra,
        KindSet::of(CodeKind::Tetra).with(CodeKind::Int4G128),
    )?;
    for l in 0..layers {
        let p = |n: &str| format!("model.layers.{l}.{n}.weight");
        let (sa, sb, sc) = (1000 + 3 * l as u64, 1001 + 3 * l as u64, 1002 + 3 * l as u64);
        w.push_raw(&tetra(p("self_attn.q_proj"), s.qo, s.hidden, sa, &mut rng))?;
        w.push_raw(&tetra(p("self_attn.k_proj"), s.kv, s.hidden, sa, &mut rng))?;
        w.push_int4(&int4(p("self_attn.v_proj"), s.kv, s.hidden, &mut rng))?;
        w.push_int4(&int4(p("self_attn.o_proj"), s.hidden, s.qo, &mut rng))?;
        w.push_raw(&tetra(p("mlp.gate_proj"), s.inter, s.hidden, sb, &mut rng))?;
        w.push_raw(&tetra(p("mlp.up_proj"), s.inter, s.hidden, sb, &mut rng))?;
        // The served 4B keeps the middle twelve down_proj in int4.
        if (12..24).contains(&l) {
            w.push_int4(&int4(p("mlp.down_proj"), s.hidden, s.inter, &mut rng))?;
        } else {
            w.push_raw(&tetra(p("mlp.down_proj"), s.hidden, s.inter, sc, &mut rng))?;
        }
    }
    let gpr = s.hidden / 64;
    let mut raw = vec![RawTensor {
        name: "model.embed_tokens.weight".into(),
        dims: vec![s.vocab, s.hidden],
        data: RawData::Quant(QuantData {
            bits: 4,
            group: 64,
            packed: (0..s.vocab * s.hidden / 2).map(|_| rng.next() as u8).collect(),
            scales: (0..s.vocab * gpr).map(|i| 0x1400 + (i % 512) as u16).collect(),
            biases: (0..s.vocab * gpr).map(|i| 0x9400 + (i % 512) as u16).collect(),
        }),
    }];
    for l in 0..layers {
        raw.push(f16t(format!("model.layers.{l}.input_layernorm.weight"), s.hidden));
        raw.push(f16t(format!("model.layers.{l}.post_attention_layernorm.weight"), s.hidden));
        raw.push(f16t(format!("model.layers.{l}.self_attn.q_norm.weight"), s.head_dim));
        raw.push(f16t(format!("model.layers.{l}.self_attn.k_norm.weight"), s.head_dim));
    }
    raw.push(f16t("model.norm.weight".into(), s.hidden));
    let config = format!(
        "{{\"model_type\": \"qwen3\", \"vocab_size\": {}, \"hidden_size\": {}, \"intermediate_size\": {}, \"num_hidden_layers\": {layers}, \"num_attention_heads\": {}, \"head_dim\": {}, \"attention_bias\": false, \"num_key_value_heads\": {}, \"max_position_embeddings\": 40960, \"sliding_window\": null, \"max_window_layers\": 36, \"tie_word_embeddings\": true, \"rope_theta\": 1000000.0, \"rms_norm_eps\": 1e-06, \"use_sliding_window\": false, \"hidden_act\": \"silu\"}}",
        s.vocab,
        s.hidden,
        s.inter,
        s.qo / s.head_dim,
        s.head_dim,
        s.kv / s.head_dim,
    );
    let blobs = vec![
        Blob { name: "config.json".into(), bytes: config.into_bytes() },
        Blob { name: "tokenizer.json".into(), bytes: tokenizer_json().into_bytes() },
    ];
    w.seal(&raw, &blobs)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;

    /// Small enough for a debug test, with every divisibility the writer and
    /// the reader need (blocks of 24, int4 groups of 128 and 64).
    const TINY: Shape = Shape { hidden: 384, inter: 768, qo: 256, kv: 128, head_dim: 64, vocab: 16 };

    fn bytes(s: Shape, layers: usize) -> Vec<u8> {
        let mut v = Vec::new();
        write(&mut v, s, layers).unwrap();
        v
    }

    fn u32_at(r: &mut impl Read) -> u32 {
        let mut b = [0u8; 4];
        r.read_exact(&mut b).unwrap();
        u32::from_le_bytes(b)
    }

    #[test]
    fn the_writer_is_deterministic() {
        assert_eq!(bytes(TINY, 1), bytes(TINY, 1));
        assert_ne!(bytes(TINY, 1), bytes(TINY, 2));
    }

    /// The reader walks the whole file: header, every record with its kind,
    /// the raw tensors, the blobs, and nothing after them.
    #[test]
    fn the_reader_accepts_the_file() {
        let layers = 2;
        let file = bytes(TINY, layers);
        let mut r = &file[..];
        let h = llvq_artifact::read_header(&mut r).unwrap();
        assert_eq!(h.matrices as usize, 7 * layers);
        let mut int4 = 0;
        for _ in 0..h.matrices {
            let rec = llvq_artifact::read_record(&mut r, h.version).unwrap();
            if rec.kind() == CodeKind::Int4G128 {
                int4 += 1;
            }
        }
        assert_eq!(int4, 2 * layers, "v_proj and o_proj in int4 below layer 12");
        let n_raw = u32_at(&mut r);
        assert_eq!(n_raw as usize, 1 + 4 * layers + 1);
        let embed = llvq_artifact::read_raw(&mut r, h.version).unwrap();
        assert_eq!(embed.dims, vec![TINY.vocab, TINY.hidden]);
        for _ in 1..n_raw {
            llvq_artifact::read_raw(&mut r, h.version).unwrap();
        }
        assert_eq!(u32_at(&mut r), 2);
        assert_eq!(llvq_artifact::read_blob(&mut r).unwrap().name, "config.json");
        let tok = llvq_artifact::read_blob(&mut r).unwrap();
        assert_eq!(tok.name, "tokenizer.json");
        assert!(r.is_empty(), "{} bytes after the last blob", r.len());
    }

    /// One layer at the 4B shape, against the sha256 the scorecard's own
    /// `cardbench write <path> 1` gave on 2026-11-28 (249,492,621 bytes).
    /// 36 layers gave ca9f39930992c44cefa9bca6cad26433b5f964061c5c0976d9d16e9de5e5e620.
    #[test]
    #[cfg_attr(debug_assertions, ignore = "writes and hashes 250 MB: run it with --release")]
    fn four_b_shape_matches_the_scorecard() {
        let file = bytes(QWEN3_4B, 1);
        assert_eq!(file.len(), 249_492_621);
        assert_eq!(
            llvq_artifact::sha256::sha256_hex(&file),
            "cbf25c0169fa91af63338b2e47bbd552e7f2a11873ea9474dc9487831d3f10cb"
        );
    }
}
