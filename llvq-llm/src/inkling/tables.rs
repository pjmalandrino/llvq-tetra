//! The two vocabulary tables of the sealed file, read by the engine.
//!
//! The sealed Inkling 2 Mini holds its embedding and output tables in int4
//! with groups of 64 (`bin/inktable` writes them, `bin/inkseal` seals them
//! and `inkseal verify` checks the sealed copies equal these files). Without
//! this module the engine reads both tables from the checkpoint, in BF16:
//! the experts are the file's and the tables are not.
//!
//! [`load`] decodes the two files through `RawTensor::to_f32`, the reader's
//! one entry point, and gives the engine the file's own values:
//!
//!   - [`EmbedTable`]: the embedding rows, f32 on the host; a token's row is
//!     copied to the device at each call, as the checkpoint's row is today.
//!   - [`DenseHead`]: the output table, f32 on the device, behind the
//!     [`OutputProjection`] seam.
//!
//! Both are dense: this is the path of a quality measurement, where the
//! values must be the file's and the memory is not the object. The int4 head
//! that keeps the table packed on the device is [`super::head`].
//!
//! [`load_embed`] reads the embedding alone, for a stack whose head is the
//! int4 one: dense rows for the GPU stacks, or the int4 table itself for the
//! CPU, each row decoded when a token asks for it. A decoded row is the value
//! `to_f32` gives, bit for bit.

use std::path::Path;

use anyhow::{bail, ensure, Context};
use candle_core::{Device, Tensor};

use super::config::InklingConfig;
use super::head::OutputProjection;
use super::layers;

/// Name of the embedding table in its raw file.
pub const EMBED_NAME: &str = "model.embed.weight";
/// Name of the output table in its raw file.
pub const UNEMBED_NAME: &str = "model.unembed.weight";
/// File names `bin/inktable` writes, looked up in the directory given to [`load`].
pub const EMBED_FILE: &str = "embed.q4g64.llvqraw";
pub const UNEMBED_FILE: &str = "unembed.q4g64.llvqraw";

/// Output rows of one product: the size of the chunks `Inkling::head` uses.
const HEAD_CHUNK: usize = 16384;

/// Decode the first `rows` rows of the int4 g64 table in `path`, row-major.
///
/// Refuses a file that is not the table named `name`, not int4 in groups of
/// 64, not `hidden` wide, or shorter than `rows`.
pub fn decode_table(path: &Path, name: &str, rows: usize, hidden: usize) -> anyhow::Result<Vec<f32>> {
    let t = crate::inkseal::read_raw_file(path)?;
    ensure!(t.name == name, "{}: holds {:?}, expected {name:?}", path.display(), t.name);
    let llvq_artifact::RawData::Quant(q) = &t.data else {
        bail!("{}: an f16 table, the sealed tables are int4 g64", path.display());
    };
    ensure!(q.bits == 4 && q.group == 64, "{}: int{} in groups of {}, expected int4 g64", path.display(), q.bits, q.group);
    ensure!(
        t.dims.len() == 2 && t.dims[1] == hidden && t.dims[0] >= rows && rows > 0,
        "{}: dims {:?}, expected at least [{rows}, {hidden}]",
        path.display(),
        t.dims
    );
    let mut v = t.to_f32();
    v.truncate(rows * hidden);
    Ok(v)
}

/// How an [`EmbedTable`] holds its rows.
enum Rows {
    /// Decoded once at load: 4 bytes a value.
    Dense(Vec<f32>),
    /// The int4 table as the file stores it, a row decoded at each call.
    Q4(crate::tetra_cpu::Q4Matrix),
}

/// The embedding rows of the sealed file, on the host.
pub struct EmbedTable {
    rows: Rows,
    vocab: usize,
    hidden: usize,
}

impl EmbedTable {
    pub fn from_rows(rows: Vec<f32>, vocab: usize, hidden: usize) -> anyhow::Result<Self> {
        ensure!(rows.len() == vocab * hidden, "{} values for [{vocab}, {hidden}]", rows.len());
        Ok(Self { rows: Rows::Dense(rows), vocab, hidden })
    }

    /// The table kept in int4: `m` holds exactly `vocab` rows of `hidden`.
    pub fn from_q4(m: crate::tetra_cpu::Q4Matrix) -> anyhow::Result<Self> {
        m.check().map_err(anyhow::Error::msg)?;
        let (vocab, hidden) = (m.d_out, m.d_in);
        Ok(Self { rows: Rows::Q4(m), vocab, hidden })
    }

    /// Bytes the table holds on the host.
    pub fn bytes(&self) -> u64 {
        match &self.rows {
            Rows::Dense(v) => 4 * v.len() as u64,
            Rows::Q4(m) => m.bytes(),
        }
    }

    /// The rows of `ids`, `[T, hidden]` f32 on `dev`: the table-side twin of
    /// `NativeCheckpoint::embed_rows`.
    pub fn rows(&self, ids: &[u32], dev: &Device) -> candle_core::Result<Tensor> {
        let mut out = vec![0f32; ids.len() * self.hidden];
        for (&id, o) in ids.iter().zip(out.chunks_mut(self.hidden)) {
            let id = id as usize;
            if id >= self.vocab {
                candle_core::bail!("token {id} outside the vocabulary of {}", self.vocab);
            }
            match &self.rows {
                Rows::Dense(v) => o.copy_from_slice(&v[id * self.hidden..(id + 1) * self.hidden]),
                Rows::Q4(m) => m.decode_row(id, o),
            }
        }
        Tensor::from_vec(out, (ids.len(), self.hidden), dev)
    }
}

/// The output table of the sealed file, decoded, f32 on the device.
pub struct DenseHead {
    w: Tensor,
    vocab: usize,
    hidden: usize,
}

impl DenseHead {
    pub fn from_rows(rows: Vec<f32>, vocab: usize, hidden: usize, dev: &Device) -> anyhow::Result<Self> {
        ensure!(rows.len() == vocab * hidden, "{} values for [{vocab}, {hidden}]", rows.len());
        Ok(Self { w: Tensor::from_vec(rows, (vocab, hidden), dev)?, vocab, hidden })
    }
}

impl OutputProjection for DenseHead {
    fn name(&self) -> &str {
        "sealed int4 g64 table, decoded to f32"
    }

    fn vocab(&self) -> usize {
        self.vocab
    }

    /// The products `Inkling::head` makes, a chunk of rows at a time, on rows
    /// that are already f32.
    fn project(&self, h: &Tensor) -> candle_core::Result<Tensor> {
        let mut parts = vec![];
        let mut start = 0;
        while start < self.vocab {
            let n = HEAD_CHUNK.min(self.vocab - start);
            parts.push(layers::linear(h, &self.w.narrow(0, start, n)?)?);
            start += n;
        }
        Tensor::cat(&parts, 1)
    }

    fn device_bytes(&self) -> u64 {
        (self.vocab * self.hidden * 4) as u64
    }
}

/// What [`load`] returns: the two tables and the sha256 of their files.
pub struct SealedTables {
    pub embed: EmbedTable,
    pub head: DenseHead,
    pub embed_sha256: String,
    pub unembed_sha256: String,
}

/// The first `rows` rows of the int4 g64 table in `path`, kept in int4.
///
/// The same refusals as [`decode_table`].
pub fn q4_table(path: &Path, name: &str, rows: usize, hidden: usize) -> anyhow::Result<crate::tetra_cpu::Q4Matrix> {
    let t = crate::inkseal::read_raw_file(path)?;
    q4_rows(&t, name, rows, hidden).map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))
}

/// The first `rows` rows of the int4 g64 table `t`, sliced to exact sizes.
pub fn q4_rows(t: &llvq_artifact::RawTensor, name: &str, rows: usize, hidden: usize) -> anyhow::Result<crate::tetra_cpu::Q4Matrix> {
    ensure!(t.name == name, "holds {:?}, expected {name:?}", t.name);
    let llvq_artifact::RawData::Quant(q) = &t.data else {
        bail!("an f16 table, the sealed tables are int4 g64");
    };
    ensure!(q.bits == 4 && q.group == 64, "int{} in groups of {}, expected int4 g64", q.bits, q.group);
    ensure!(
        t.dims.len() == 2 && t.dims[1] == hidden && t.dims[0] >= rows && rows > 0 && hidden.is_multiple_of(64),
        "dims {:?}, expected at least [{rows}, {hidden}] with a row a multiple of 64",
        t.dims
    );
    let gpr = hidden / 64;
    let (nbytes, ngroups) = (rows * hidden / 2, rows * gpr);
    ensure!(
        q.packed.len() >= nbytes && q.scales.len() >= ngroups && q.biases.len() >= ngroups,
        "payload shorter than {rows} rows of {hidden}"
    );
    let m = crate::tetra_cpu::Q4Matrix {
        d_out: rows,
        d_in: hidden,
        group: 64,
        packed: q.packed[..nbytes].to_vec(),
        scales: q.scales[..ngroups].to_vec(),
        biases: q.biases[..ngroups].to_vec(),
    };
    m.check().map_err(anyhow::Error::msg)?;
    Ok(m)
}

/// What [`load_embed`] returns: the embedding and the sha256 of both files.
pub struct SealedEmbed {
    pub embed: EmbedTable,
    pub embed_sha256: String,
    pub unembed_sha256: String,
}

/// Read `dir/embed.q4g64.llvqraw` alone, for a stack whose head reads
/// `dir/unembed.q4g64.llvqraw` itself: no dense head is built. `packed`
/// keeps the table in int4 (the CPU stack, 0.56 bytes a value); otherwise
/// the rows are decoded once, as [`load`] decodes them. The unembedding
/// file is hashed for the load's report, not read into memory.
pub fn load_embed(dir: &Path, cfg: &InklingConfig, packed: bool) -> anyhow::Result<SealedEmbed> {
    let (e, u) = (dir.join(EMBED_FILE), dir.join(UNEMBED_FILE));
    let hidden = cfg.hidden_size;
    beside_digests(&e, &u, || {
        Ok(match packed {
            true => EmbedTable::from_q4(q4_table(&e, EMBED_NAME, cfg.vocab_size, hidden)?)?,
            false => EmbedTable::from_rows(decode_table(&e, EMBED_NAME, cfg.vocab_size, hidden)?, cfg.vocab_size, hidden)?,
        })
    })
    .map(|(embed, embed_sha256, unembed_sha256)| SealedEmbed { embed, embed_sha256, unembed_sha256 })
}

/// `read()` on the calling thread, with the sha256 of the files `e` and `u`
/// taken on two threads beside it, and the three results in the order the
/// load always gave them: an error of `read` first, then one of `e`'s digest,
/// then one of `u`'s.
///
/// The digests are only printed, but at every load, so nothing is deferred:
/// they are the values `sha256_file` gives and their failures carry the same
/// context. They are taken beside the read because the in-house hash runs at
/// about 0.27 GB/s, about 2.4 s a load for the two Inkling tables one after
/// the other (*computed*, finding LOAD-05 of the 2026-11-28 audit), on cores
/// the read and decode of one table leave idle.
fn beside_digests<T>(e: &Path, u: &Path, read: impl FnOnce() -> anyhow::Result<T>) -> anyhow::Result<(T, String, String)> {
    let sha = |p: &Path| crate::digest::sha256_file(p).with_context(|| format!("sha256 of {}", p.display()));
    let join = |h: std::thread::ScopedJoinHandle<'_, anyhow::Result<String>>| match h.join() {
        Ok(r) => r,
        Err(panic) => std::panic::resume_unwind(panic),
    };
    std::thread::scope(|s| {
        let he = s.spawn(|| sha(e));
        let hu = s.spawn(|| sha(u));
        let got = read();
        let (de, du) = (join(he), join(hu));
        Ok((got?, de?, du?))
    })
}

/// Read `dir/embed.q4g64.llvqraw` and `dir/unembed.q4g64.llvqraw`.
///
/// The embedding keeps the padded vocabulary (`vocab_size` rows), the head the
/// unpadded one, as the checkpoint's tables do in `Inkling::load`.
pub fn load(dir: &Path, cfg: &InklingConfig, dev: &Device) -> anyhow::Result<SealedTables> {
    let (e, u) = (dir.join(EMBED_FILE), dir.join(UNEMBED_FILE));
    let hidden = cfg.hidden_size;
    let ((embed, head), embed_sha256, unembed_sha256) = beside_digests(&e, &u, || {
        let embed = decode_table(&e, EMBED_NAME, cfg.vocab_size, hidden)?;
        let unembed = decode_table(&u, UNEMBED_NAME, cfg.unpadded_vocab_size, hidden)?;
        Ok((
            EmbedTable::from_rows(embed, cfg.vocab_size, hidden)?,
            DenseHead::from_rows(unembed, cfg.unpadded_vocab_size, hidden, dev)?,
        ))
    })?;
    Ok(SealedTables { embed, head, embed_sha256, unembed_sha256 })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The head's chunked products equal one plain product, and the rows of
    /// the embedding table are the rows asked for.
    #[test]
    fn dense_head_and_embed_rows() -> anyhow::Result<()> {
        let dev = Device::Cpu;
        let (vocab, hidden) = (HEAD_CHUNK + 37, 5);
        let rows: Vec<f32> = (0..vocab * hidden).map(|i| ((i * 2654435761usize) % 1000) as f32 / 500.0 - 1.0).collect();
        let head = DenseHead::from_rows(rows.clone(), vocab, hidden, &dev)?;
        let h = Tensor::from_vec(vec![0.5f32, -1.0, 0.25, 2.0, -0.125, 1.0, 0.0, -2.0, 0.75, 0.5], (2, hidden), &dev)?;
        let got = head.project(&h)?.to_vec2::<f32>()?;
        let hv = h.to_vec2::<f32>()?;
        for (t, hrow) in hv.iter().enumerate() {
            for v in [0, 1, HEAD_CHUNK - 1, HEAD_CHUNK, vocab - 1] {
                let want: f32 = (0..hidden).map(|j| hrow[j] * rows[v * hidden + j]).sum();
                assert!((got[t][v] - want).abs() <= 1e-5 * want.abs().max(1.0), "row {t} vocab {v}: {} vs {want}", got[t][v]);
            }
        }
        assert_eq!(got[0].len(), vocab);
        assert_eq!(head.device_bytes(), (vocab * hidden * 4) as u64);

        let table = EmbedTable::from_rows(rows.clone(), vocab, hidden)?;
        let r = table.rows(&[3, 0, (vocab - 1) as u32], &dev)?.to_vec2::<f32>()?;
        assert_eq!(r[0], rows[3 * hidden..4 * hidden]);
        assert_eq!(r[1], rows[..hidden]);
        assert_eq!(r[2], rows[(vocab - 1) * hidden..]);
        assert!(table.rows(&[vocab as u32], &dev).is_err());
        assert!(EmbedTable::from_rows(rows, vocab, hidden + 1).is_err());
        Ok(())
    }

    fn q4_table_tensor(name: &str, rows: usize, hidden: usize, seed: u64) -> llvq_artifact::RawTensor {
        let gpr = hidden / 64;
        let mut r = llvq_core::SplitMix64::new(seed);
        llvq_artifact::RawTensor {
            name: name.into(),
            dims: vec![rows, hidden],
            data: llvq_artifact::RawData::Quant(llvq_artifact::QuantData {
                bits: 4,
                group: 64,
                packed: (0..rows * hidden / 2).map(|_| r.next() as u8).collect(),
                scales: (0..rows * gpr).map(|i| 0x1400 + (i % 512) as u16).collect(),
                biases: (0..rows * gpr).map(|i| 0x9400 + (i % 512) as u16).collect(),
            }),
        }
    }

    /// The digests taken beside the read are the digests of the files, the
    /// tables are the files' tables, and a missing file fails as it failed
    /// when the digests came after the read: the read's error first, then the
    /// embedding's digest, then the unembedding's. Synthetic tables only: no
    /// load of a real Inkling is timed or run here.
    #[test]
    fn the_digests_beside_the_read_are_the_files_digests() -> anyhow::Result<()> {
        let (hidden, vocab, unpadded) = (128usize, 40usize, 37usize);
        let mut cfg = serde_json::json!({
            "hidden_size": hidden, "num_hidden_layers": 12, "vocab_size": vocab, "unpadded_vocab_size": unpadded,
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
        let cfg: InklingConfig = serde_json::from_value(cfg.take())?;
        let dir = std::env::temp_dir().join(format!("llvq-inktables-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let (e, u) = (dir.join(EMBED_FILE), dir.join(UNEMBED_FILE));
        let (te, tu) = (q4_table_tensor(EMBED_NAME, vocab, hidden, 1), q4_table_tensor(UNEMBED_NAME, vocab, hidden, 2));
        crate::inkseal::write_raw_file(&e, &te)?;
        crate::inkseal::write_raw_file(&u, &tu)?;
        let (de, du) = (crate::digest::sha256_file(&e)?, crate::digest::sha256_file(&u)?);
        assert_ne!(de, du);

        let dev = Device::Cpu;
        let ids: Vec<u32> = (0..unpadded as u32).collect();
        let want = te.to_f32();
        for packed in [true, false] {
            let t = load_embed(&dir, &cfg, packed)?;
            assert_eq!((&t.embed_sha256, &t.unembed_sha256), (&de, &du), "packed {packed}");
            let rows = t.embed.rows(&ids, &dev)?.flatten_all()?.to_vec1::<f32>()?;
            assert!(rows.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "packed {packed}: rows");
        }
        let t = load(&dir, &cfg, &dev)?;
        assert_eq!((&t.embed_sha256, &t.unembed_sha256), (&de, &du));
        assert_eq!(t.head.vocab(), unpadded);

        // Without the unembedding file: the embedding reads, its digest is
        // taken, and the unembedding's digest fails by name.
        std::fs::rename(&u, dir.join("aside"))?;
        let err = format!("{:#}", load_embed(&dir, &cfg, true).err().expect("refused"));
        assert!(err.starts_with(&format!("sha256 of {}", u.display())), "{err}");
        // `load` reads the unembedding itself, so its read fails first.
        let err = format!("{:#}", load(&dir, &cfg, &dev).err().expect("refused"));
        assert!(!err.starts_with("sha256 of"), "{err}");
        // Without either: the read's error, not a digest's.
        std::fs::rename(&e, dir.join("aside-e"))?;
        let err = format!("{:#}", load_embed(&dir, &cfg, false).err().expect("refused"));
        assert!(!err.starts_with("sha256 of") && err.contains(EMBED_FILE), "{err}");
        // With the embedding back and the unembedding gone: the embedding's
        // digest is taken first and succeeds; the error names the other file.
        std::fs::rename(dir.join("aside-e"), &e)?;
        let err = format!("{:#}", load_embed(&dir, &cfg, false).err().expect("refused"));
        assert!(err.contains(UNEMBED_FILE), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    /// The int4 table kept packed hands out the rows `to_f32` decodes, bit
    /// for bit, and refuses what `decode_table` refuses.
    #[test]
    fn packed_embedding_rows_are_the_decoded_rows() -> anyhow::Result<()> {
        let dev = Device::Cpu;
        let (rows, hidden, vocab) = (40usize, 128usize, 37usize);
        let gpr = hidden / 64;
        let mut x = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let packed = (0..rows * hidden / 2).map(|_| next() as u8).collect();
        let scales = (0..rows * gpr).map(|_| half::f16::from_f32(0.01 + (next() % 100) as f32 * 1e-4).to_bits()).collect();
        let biases = (0..rows * gpr).map(|_| half::f16::from_f32((next() % 200) as f32 * 1e-3 - 0.1).to_bits()).collect();
        let t = llvq_artifact::RawTensor {
            name: EMBED_NAME.into(),
            dims: vec![rows, hidden],
            data: llvq_artifact::RawData::Quant(llvq_artifact::QuantData { bits: 4, group: 64, packed, scales, biases }),
        };
        let dense = t.to_f32();
        let q4 = EmbedTable::from_q4(q4_rows(&t, EMBED_NAME, vocab, hidden)?)?;
        let ids = [0u32, 5, 36, 17];
        let got = q4.rows(&ids, &dev)?.to_vec2::<f32>()?;
        for (r, &id) in got.iter().zip(&ids) {
            let want = &dense[id as usize * hidden..(id as usize + 1) * hidden];
            assert!(r.iter().zip(want).all(|(a, b)| a.to_bits() == b.to_bits()), "row {id}");
        }
        assert!(q4.rows(&[vocab as u32], &dev).is_err(), "a token past the unpadded rows");
        assert_eq!(q4.bytes(), (vocab * hidden / 2 + 4 * vocab * gpr) as u64);
        assert!(q4_rows(&t, UNEMBED_NAME, vocab, hidden).is_err(), "another table's name");
        assert!(q4_rows(&t, EMBED_NAME, rows + 1, hidden).is_err(), "more rows than the table");
        assert!(q4_rows(&t, EMBED_NAME, vocab, 64).is_err(), "another width");
        Ok(())
    }
}
