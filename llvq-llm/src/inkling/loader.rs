//! The native Inkling 2 Mini checkpoint, read by mmap one tensor at a time.
//!
//! The file is 19.5 GB; nothing here reads it whole. A dense tensor is copied
//! out of the mapping when it is asked for, the embedding one row per token,
//! and the experts one expert at a time.
//!
//! candle 0.9.2 reads the `U8` and `F8_E4M3` safetensors dtypes of the native
//! experts (`candle-core/src/safetensors.rs`, lines 47 and 56). The expert
//! bytes are still decoded here, from the raw view, so that one expert costs
//! one expert's bytes and the arithmetic is the reference's to the bit.
//!
//! NVFP4 layout, per `Inkling2LoopDequantizeExperts` (transformers 046bdb8cc2,
//! `core_model_loading.py` lines 772-816): two E2M1 codes a byte, the even
//! element in the low nibble; one E4M3 scale per 16 values; one factor
//! `amax / outer_scale_denominator` per expert. The value is
//! `(e2m1 * scale) * factor` in f32, in that order (line 813-814). The first
//! product is exact in f32. In `w13` the checkpoint interleaves rows, row `2j`
//! gate `j` and row `2j + 1` up `j`; the reference deinterleaves them with
//! `Interleave(dim=1)` (`core_model_loading.py` lines 232-251,
//! `conversion_mapping.py` line 2666). `W/ops/inkling/nvfp4.py` documents and
//! cross-checks the same decode.
//!
//! MXFP8 layout (layers 20 to 23, no `amax` tensor), same op, lines 806-808:
//! one E4M3 value a byte and one E8M0 scale byte `s` per 32 values; the value
//! is `e4m3 * 2^(s - 127)` in f32, exact. `w13` is interleaved the same way.
//!
//! ## Coded attention
//!
//! A smaller file set stores some attention matrices as records instead of
//! BF16 tensors: the v5 records `bin/inkwh` writes, lattice codes or int4
//! g128. [`NativeCheckpoint::open_with_attention`] decodes them once at load
//! and serves them under the names the mapping would have used. A decoded
//! matrix is rounded to BF16, the precision the mapping stores and the
//! attention kernels hold, so the f32 and the BF16 reads of one matrix agree
//! as they do for a native one. Only the six names of [`CODED_ATTENTION`] are
//! accepted, and a matrix present both as a record and in the mapping is
//! refused: a file set gives each matrix one value. Once the config is read,
//! [`NativeCheckpoint::check_coded_attention`] refuses a record of a layer
//! past the last or of another shape than its layer reads.

use std::collections::HashMap;
use std::path::Path;

use candle_core::safetensors::MmapedSafetensors;
use candle_core::{DType, Device, Result, Tensor};

use crate::inkling::config::InklingConfig;

/// The 16 E2M1 values, indexed by the nibble (sign in bit 3).
pub const E2M1: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// OCP float8 E4M3 ("fn": bias 7, no infinities, `0x7f`/`0xff` NaN) to f32. Exact.
pub fn e4m3_to_f32(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0f32 } else { 1.0 };
    let e = ((b >> 3) & 0xF) as i32;
    let m = (b & 0x7) as f32;
    if b & 0x7F == 0x7F {
        return f32::NAN;
    }
    let mag = if e == 0 {
        m / 8.0 * 2f32.powi(-6)
    } else {
        (1.0 + m / 8.0) * 2f32.powi(e - 7)
    };
    sign * mag
}

fn e4m3_table() -> [f32; 256] {
    let mut t = [0f32; 256];
    for (i, v) in t.iter_mut().enumerate() {
        *v = e4m3_to_f32(i as u8);
    }
    t
}

/// The attention matrices a record may replace, by their native names:
/// `layers.{L}.attn.{name}.weight`. `attn_sink_proj` has no record form.
pub const CODED_ATTENTION: [&str; 6] = ["wq_du", "wk_dv", "wv_dv", "wo_ud", "gate_attn", "wr_du"];

/// `layers.{L}.attn.{name}.weight` for a record named `model.layers.{L}.attn.{name}.weight`
/// whose `name` is one of [`CODED_ATTENTION`]; `None` for any other name.
pub fn coded_attention_name(record: &str) -> Option<String> {
    let rest = record.strip_prefix(crate::inkseal::SEALED_PREFIX)?;
    let mut it = rest.split('.');
    let (layers, l, attn, name, weight) = (it.next()?, it.next()?, it.next()?, it.next()?, it.next()?);
    let ok = layers == "layers"
        && l.parse::<usize>().is_ok_and(|n| n.to_string() == l)
        && attn == "attn"
        && CODED_ATTENTION.contains(&name)
        && weight == "weight"
        && it.next().is_none();
    ok.then(|| rest.to_string())
}

/// The mapped native file. Names are given without the `model.llm.` prefix.
pub struct NativeCheckpoint {
    st: MmapedSafetensors,
    prefix: String,
    /// Matrices decoded from records, on the host in BF16, by the name the
    /// mapping would have used. Empty unless the file set codes its attention.
    coded: HashMap<String, Tensor>,
    /// The records themselves, by the same names, when the load asked to keep
    /// them ([`Self::open_with_attention_records`]): what the card holds when
    /// the attention kernels read the codes (`super::attn_coded`).
    records: HashMap<String, llvq_artifact::Record>,
}

/// A copy of a lattice record (`RawMatrix` is not `Clone`): field by field.
fn copy_raw(r: &llvq_artifact::RawMatrix) -> llvq_artifact::RawMatrix {
    llvq_artifact::RawMatrix {
        name: r.name.clone(),
        d_out: r.d_out,
        d_in: r.d_in,
        kind: r.kind,
        indices: r.indices.clone(),
        gains: r.gains.clone(),
        row_scales: r.row_scales.clone(),
        centroids: r.centroids.clone(),
        rotation_seed: r.rotation_seed,
        shell_cap: r.shell_cap,
        tail: r.tail.clone(),
    }
}

impl NativeCheckpoint {
    /// Map `path` (the native `model-*.safetensors`).
    ///
    /// The file must not be modified while the mapping is alive: candle maps
    /// it read-only, and a change underneath the mapping is undefined
    /// behaviour (the reason this crate allows `unsafe` at that boundary).
    pub fn open(path: &Path) -> Result<Self> {
        // SAFETY: assumes no process writes or truncates `path` while the map
        // lives: candle maps it read-only, and a change underneath is undefined
        // behaviour (a truncation faults with SIGBUS). Nothing in this process
        // writes it (the doc above); another process could, and nothing here can stop it:
        // the boundary every mmap reader in this crate accepts, not a guarantee.
        let st = unsafe { MmapedSafetensors::new(path)? };
        Ok(Self { st, prefix: "model.llm.".into(), coded: HashMap::new(), records: HashMap::new() })
    }

    /// [`Self::open`], then every record file (`*.llvqrec`) of the directory
    /// `attention` decoded and served in place of the mapping's tensor. `None`
    /// is [`Self::open`]. Refused by name: a file of the directory that is not
    /// a record file, a record that is not one of [`CODED_ATTENTION`], a
    /// matrix given twice, a matrix the mapping also holds, and an empty
    /// directory.
    pub fn open_with_attention(path: &Path, attention: Option<&Path>) -> anyhow::Result<Self> {
        Self::open_with_attention_records(path, attention, false)
    }

    /// [`Self::open_with_attention`], and with `keep` every record kept beside
    /// its decode ([`Self::attention_records`]). The decodes are the same
    /// either way.
    pub fn open_with_attention_records(path: &Path, attention: Option<&Path>, keep: bool) -> anyhow::Result<Self> {
        use anyhow::Context;
        let mut ck = Self::open(path)?;
        let Some(dir) = attention else { return Ok(ck) };
        let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(dir)
            .with_context(|| format!("attention records: {}", dir.display()))?
            .collect::<std::io::Result<Vec<_>>>()?
            .into_iter()
            .map(|e| e.path())
            .collect();
        files.sort();
        let cbs = llvq_artifact::Codebooks::new();
        for f in &files {
            anyhow::ensure!(
                f.extension().is_some_and(|x| x == "llvqrec"),
                "{}: not a record file; the attention directory holds record files only",
                f.display()
            );
            for rec in crate::inkseal::read_record_file(f)? {
                let record = rec.name().to_string();
                let name = coded_attention_name(&record).with_context(|| {
                    format!("{}: record {record:?} is not one of the attention matrices {CODED_ATTENTION:?}", f.display())
                })?;
                anyhow::ensure!(!ck.coded.contains_key(&name), "{}: {record} is given twice", f.display());
                anyhow::ensure!(
                    ck.st.get(&ck.full(&name)).is_err(),
                    "{record} is both a record ({}) and a tensor of {}: a file set gives each matrix one value",
                    f.display(),
                    path.display()
                );
                let (values, rows, cols) = match rec {
                    llvq_artifact::Record::Lattice(raw) => {
                        if keep {
                            ck.records.insert(name.clone(), llvq_artifact::Record::Lattice(copy_raw(&raw)));
                        }
                        let m = llvq_artifact::decode_raw(raw, &cbs).with_context(|| record.clone())?;
                        (llvq_artifact::decode_matrix(&m), m.d_out, m.d_in)
                    }
                    llvq_artifact::Record::Int4(q) => {
                        let v = (q.to_f32(), q.d_out, q.d_in);
                        if keep {
                            ck.records.insert(name.clone(), llvq_artifact::Record::Int4(q));
                        }
                        v
                    }
                };
                anyhow::ensure!(values.len() == rows * cols, "{record}: {} values for {rows}x{cols}", values.len());
                anyhow::ensure!(values.iter().all(|v| v.is_finite()), "{record}: a decoded value is not finite");
                let bf16: Vec<half::bf16> = values.into_iter().map(half::bf16::from_f32).collect();
                ck.coded.insert(name, Tensor::from_vec(bf16, (rows, cols), &Device::Cpu)?);
            }
        }
        anyhow::ensure!(!ck.coded.is_empty(), "{}: no record file", dir.display());
        Ok(ck)
    }

    /// Refuse by name a matrix decoded from a record that `cfg` has no use
    /// for: a layer past the model's last, or a shape other than the one the
    /// attention of that layer reads (`wq_du` and `gate_attn` `[heads * head_dim,
    /// hidden]`, `wk_dv` and `wv_dv` `[kv_heads * head_dim, hidden]`, `wo_ud`
    /// `[hidden, heads * head_dim]`, `wr_du` `[heads * d_rel, hidden]`). The
    /// loader runs it before any weight goes to a device.
    pub fn check_coded_attention(&self, cfg: &InklingConfig) -> anyhow::Result<()> {
        for name in self.coded_names() {
            // `layers.{L}.attn.{matrix}.weight`, as `coded_attention_name` built it.
            let parts: Vec<&str> = name.split('.').collect();
            let (layer, matrix) = match parts[..] {
                ["layers", l, "attn", m, "weight"] => (l.parse::<usize>()?, m),
                _ => anyhow::bail!("{name}: not a coded attention name"),
            };
            anyhow::ensure!(
                layer < cfg.num_hidden_layers,
                "{name}: a record for layer {layer}, the model has {} layers (0 to {})",
                cfg.num_hidden_layers,
                cfg.num_hidden_layers.saturating_sub(1)
            );
            let (nh, nkv, hd) = cfg.attn_shape(layer);
            let h = cfg.hidden_size;
            let want = match matrix {
                "wq_du" | "gate_attn" => (nh * hd, h),
                "wk_dv" | "wv_dv" => (nkv * hd, h),
                "wo_ud" => (h, nh * hd),
                "wr_du" => (nh * cfg.d_rel, h),
                other => anyhow::bail!("{name}: {other} is not one of {CODED_ATTENTION:?}"),
            };
            let got = self.coded[name].dims2()?;
            anyhow::ensure!(got == want, "{name}: the record is {got:?}, layer {layer} wants {want:?}");
        }
        Ok(())
    }

    /// The names served from records, sorted.
    pub fn coded_names(&self) -> Vec<&str> {
        let mut v: Vec<&str> = self.coded.keys().map(String::as_str).collect();
        v.sort_unstable();
        v
    }

    fn full(&self, name: &str) -> String {
        format!("{}{name}", self.prefix)
    }

    pub fn has(&self, name: &str) -> bool {
        self.coded.contains_key(name) || self.st.get(&self.full(name)).is_ok()
    }

    /// Every tensor name of the mapping, as the file stores it (with the
    /// `model.llm.` prefix), sorted. Records decoded at load are not in it.
    pub fn file_names(&self) -> Vec<String> {
        let mut v: Vec<String> = self.st.tensors().into_iter().map(|(n, _)| n).collect();
        v.sort_unstable();
        v
    }

    /// Whether the mapping holds the experts of `layer` (its `w13_weight`).
    pub fn has_experts(&self, layer: usize) -> bool {
        self.has(&format!("layers.{layer}.mlp.experts.w13_weight"))
    }

    /// The record kept for `name` (`layers.{L}.attn.{matrix}.weight`), when
    /// the load kept them; `None` for a matrix of the mapping.
    pub fn attention_record(&self, name: &str) -> Option<&llvq_artifact::Record> {
        self.records.get(name)
    }

    /// Whether the load kept the records ([`Self::open_with_attention_records`]).
    pub fn attention_records(&self) -> bool {
        !self.records.is_empty()
    }

    /// The tensor `name`, copied out of the mapping, in f32 on `dev`. BF16 and
    /// F32 widen exactly. A matrix decoded from a record is its BF16 rounding,
    /// widened.
    pub fn f32(&self, name: &str, dev: &Device) -> Result<Tensor> {
        self.raw(name, dev)?.to_dtype(DType::F32)
    }

    /// The tensor `name` in its file dtype on `dev`; BF16 for a matrix
    /// decoded from a record.
    pub fn raw(&self, name: &str, dev: &Device) -> Result<Tensor> {
        match self.coded.get(name) {
            Some(t) => t.to_device(dev),
            None => self.st.load(&self.full(name), dev),
        }
    }

    /// Rows `ids` of the BF16 embedding `embed.weight`, in f32, `[ids.len(), hidden]`.
    /// Reads `ids.len()` rows of the mapping, not the 926 MB table.
    pub fn embed_rows(&self, ids: &[u32], dev: &Device) -> Result<Tensor> {
        let view = self.st.get(&self.full("embed.weight"))?;
        let shape = view.shape().to_vec();
        if shape.len() != 2 || format!("{:?}", view.dtype()) != "BF16" {
            candle_core::bail!("embed.weight: {:?} {shape:?}, expected BF16 rank 2", view.dtype());
        }
        let (vocab, hidden) = (shape[0], shape[1]);
        let data = view.data();
        let mut out = Vec::with_capacity(ids.len() * hidden);
        for &id in ids {
            let id = id as usize;
            if id >= vocab {
                candle_core::bail!("token {id} outside the vocabulary of {vocab}");
            }
            let row = &data[id * hidden * 2..(id + 1) * hidden * 2];
            out.extend(row.chunks_exact(2).map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32()));
        }
        Tensor::from_vec(out, (ids.len(), hidden), dev)
    }

    /// The experts of `layer` (NVFP4 or MXFP8), still in the mapping.
    pub fn experts(&self, layer: usize) -> Result<NativeExperts<'_>> {
        let base = format!("layers.{layer}.mlp.experts.");
        let w13 = ExpertMatrix::new(self, &format!("{base}w13_weight"))?;
        let w2 = ExpertMatrix::new(self, &format!("{base}w2_weight"))?;
        if w13.experts != w2.experts || w13.cols != w2.rows || w13.rows != 2 * w2.cols {
            candle_core::bail!(
                "layer {layer}: w13 {}x{}x{} and w2 {}x{}x{} do not form gate/up/down",
                w13.experts, w13.rows, w13.cols, w2.experts, w2.rows, w2.cols
            );
        }
        Ok(NativeExperts { w13, w2, e4m3: e4m3_table() })
    }
}

/// How one expert stack is stored.
enum Codec {
    /// NVFP4: two E2M1 codes a byte, an E4M3 scale per 16 values, a factor per expert.
    NvFp4 { factor: Vec<f32> },
    /// MXFP8: one E4M3 value a byte, a power-of-two scale `2^(s - 127)` (E8M0 byte `s`) per 32 values.
    Mxfp8,
}

/// One expert stack `[experts, rows, cols]` in the mapping, NVFP4 (layers 0 to 19) or MXFP8 (layers 20 to 23).
pub struct ExpertMatrix<'a> {
    codes: &'a [u8],
    scales: &'a [u8],
    codec: Codec,
    pub experts: usize,
    pub rows: usize,
    pub cols: usize,
}

/// `2^(s - 127)` in f32, exactly: what `torch.exp2(scale.float() - 127)` gives for an integer exponent
/// (`core_model_loading.py` line 808). `s = 0` is the subnormal `2^-127`; `s = 255` is not a scale.
pub fn e8m0_to_f32(s: u8) -> f32 {
    match s {
        0 => f32::from_bits(0x0040_0000),
        255 => f32::NAN,
        _ => f32::from_bits((s as u32) << 23),
    }
}

impl<'a> ExpertMatrix<'a> {
    fn new(ck: &'a NativeCheckpoint, name: &str) -> Result<Self> {
        let w = ck.st.get(&ck.full(name))?;
        let s = ck.st.get(&ck.full(&format!("{name}_scale")))?;
        let ws = w.shape().to_vec();
        let ss = s.shape().to_vec();
        let (wd, sd) = (format!("{:?}", w.dtype()), format!("{:?}", s.dtype()));
        // `amax` present means NVFP4 (`Inkling2LoopDequantizeExperts`, lines 797-799)
        let nvfp4 = ck.has(&format!("{name}_amax"));
        if nvfp4 {
            if wd != "U8" || sd != "F8_E4M3" {
                candle_core::bail!("{name}: dtypes {wd}/{sd}, expected U8/F8_E4M3 (NVFP4)");
            }
            let (experts, rows, cols) = (ws[0], ws[1], ws[2] * 2);
            if ss != [experts, rows, cols / 16] {
                candle_core::bail!("{name}_scale: shape {ss:?}, expected [{experts}, {rows}, {}]", cols / 16);
            }
            let amax =
                ck.st.load(&ck.full(&format!("{name}_amax")), &Device::Cpu)?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
            let den = ck
                .st
                .load(&ck.full(&format!("{name}_outer_scale_denominator")), &Device::Cpu)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            if amax.len() != experts || den.len() != 1 {
                candle_core::bail!("{name}: {} amax and {} denominators for {experts} experts", amax.len(), den.len());
            }
            // `amax.float() / denominator.float()`, line 804
            let factor = amax.iter().map(|a| a / den[0]).collect();
            Ok(Self { codes: w.data(), scales: s.data(), codec: Codec::NvFp4 { factor }, experts, rows, cols })
        } else {
            if wd != "F8_E4M3" || sd != "U8" {
                candle_core::bail!("{name}: dtypes {wd}/{sd}, expected F8_E4M3/U8 (MXFP8)");
            }
            let (experts, rows, cols) = (ws[0], ws[1], ws[2]);
            if ss != [experts, rows, cols / 32] {
                candle_core::bail!("{name}_scale: shape {ss:?}, expected [{experts}, {rows}, {}]", cols / 32);
            }
            Ok(Self { codes: w.data(), scales: s.data(), codec: Codec::Mxfp8, experts, rows, cols })
        }
    }

    pub fn is_mxfp8(&self) -> bool {
        matches!(self.codec, Codec::Mxfp8)
    }

    /// Row `r` of expert `e`, decoded into `out` (`cols` values).
    fn row(&self, e: usize, r: usize, table: &[f32; 256], out: &mut [f32]) {
        match &self.codec {
            Codec::NvFp4 { factor } => {
                let nb = self.cols / 2;
                let codes = &self.codes[(e * self.rows + r) * nb..][..nb];
                let scales = &self.scales[(e * self.rows + r) * (self.cols / 16)..][..self.cols / 16];
                let f = factor[e];
                for (g, &sb) in scales.iter().enumerate() {
                    let s = table[sb as usize];
                    for (k, &byte) in codes[g * 8..g * 8 + 8].iter().enumerate() {
                        out[g * 16 + 2 * k] = (E2M1[(byte & 0xF) as usize] * s) * f;
                        out[g * 16 + 2 * k + 1] = (E2M1[(byte >> 4) as usize] * s) * f;
                    }
                }
            }
            Codec::Mxfp8 => {
                // `weight.float() * exp2(scale - 127)`, lines 807-808
                let codes = &self.codes[(e * self.rows + r) * self.cols..][..self.cols];
                let scales = &self.scales[(e * self.rows + r) * (self.cols / 32)..][..self.cols / 32];
                for (g, &sb) in scales.iter().enumerate() {
                    let s = e8m0_to_f32(sb);
                    for (k, &byte) in codes[g * 32..g * 32 + 32].iter().enumerate() {
                        out[g * 32 + k] = table[byte as usize] * s;
                    }
                }
            }
        }
    }
}

/// The experts of one layer: `w13` `[E, 2I, H]` interleaved, `w2` `[E, H, I]`.
pub struct NativeExperts<'a> {
    pub w13: ExpertMatrix<'a>,
    pub w2: ExpertMatrix<'a>,
    e4m3: [f32; 256],
}

impl NativeExperts<'_> {
    pub fn count(&self) -> usize {
        self.w13.experts
    }

    /// Expert `e` in f32: `gate_up` `[2I, H]` with the gate rows first then
    /// the up rows (the reference's `gate_up_proj[e]`), and `down` `[H, I]`.
    /// Rows are decoded in parallel; each value is computed by the same
    /// expression whatever the split, so the result does not depend on it.
    pub fn dequant(&self, e: usize) -> (Vec<f32>, Vec<f32>) {
        use rayon::prelude::*;
        let (r13, c13) = (self.w13.rows, self.w13.cols);
        let inter = r13 / 2;
        let mut gu = vec![0f32; r13 * c13];
        // checkpoint row 2j is gate j, row 2j+1 is up j (`Interleave(dim=1)`)
        let (gate, up) = gu.split_at_mut(inter * c13);
        gate.par_chunks_mut(c13).enumerate().for_each(|(j, out)| self.w13.row(e, 2 * j, &self.e4m3, out));
        up.par_chunks_mut(c13).enumerate().for_each(|(j, out)| self.w13.row(e, 2 * j + 1, &self.e4m3, out));
        let (r2, c2) = (self.w2.rows, self.w2.cols);
        let mut down = vec![0f32; r2 * c2];
        down.par_chunks_mut(c2).enumerate().for_each(|(r, out)| self.w2.row(e, r, &self.e4m3, out));
        (gu, down)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The E4M3 decode against candle's own float8 conversion, on all 256
    /// bytes (NaN on both sides for 0x7f and 0xff).
    #[test]
    fn e4m3_matches_candle_float8() -> Result<()> {
        let bytes: Vec<u8> = (0..=255u8).collect();
        let t = Tensor::from_raw_buffer(&bytes, DType::F8E4M3, &[256], &Device::Cpu)?;
        let c = t.to_dtype(DType::F32)?.to_vec1::<f32>()?;
        for (i, &v) in c.iter().enumerate() {
            let m = e4m3_to_f32(i as u8);
            assert!(
                (v.is_nan() && m.is_nan()) || v.to_bits() == m.to_bits(),
                "byte {i:#04x}: candle {v} ours {m}"
            );
        }
        assert_eq!(e4m3_to_f32(0x38), 1.0);
        assert_eq!(e4m3_to_f32(0x7E), 448.0);
        assert_eq!(e4m3_to_f32(0x01), 2f32.powi(-9));
        Ok(())
    }

    /// The E8M0 scale is `2^(s - 127)` exactly, the subnormal `s = 0` included.
    #[test]
    fn e8m0_is_an_exact_power_of_two() {
        for s in 0..=254u8 {
            assert_eq!(e8m0_to_f32(s), 2f64.powi(s as i32 - 127) as f32, "s = {s}");
        }
        assert_eq!(e8m0_to_f32(127), 1.0);
        assert!(e8m0_to_f32(255).is_nan());
    }
}
