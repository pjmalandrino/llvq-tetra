//! Expert layers given as files beside the lattice codes, for the larger
//! sizes of a file set (LLVQ_M to LLVQ_XXL): a layer's experts come from
//! exactly one of three directories of the local file.
//!
//! - `layers/Lxx/` the lattice codes, made resident by the backend's loader
//!   (`resident`, `resident_cuda`, `experts_cpu`); a layer counts as given
//!   there when its `VERIFIED` file exists, as those loaders read it.
//! - `native/Lxx.safetensors` the layer's expert tensors exactly as the native
//!   checkpoint stores them (NVFP4 for layers 0 to 19, MXFP8 for 20 to 23),
//!   with their scale, `amax` and denominator tensors, and nothing else.
//!   Served by [`NativeLayer`]: the evaluation of [`super::LayerExperts::Native`]
//!   ([`NativeCheckpoint::experts`] then `experts_forward`), fed from that file.
//! - `int4/Lxx/` the layer's experts written again as int4 g128 records,
//!   `VERIFIED` and `codes/eNNN.llvqrec` holding the gate, up and down records
//!   in that order, the conventions of a lattice layer. Served by [`Int4Layer`].
//!
//! Both file forms are reference paths: an expert is decoded on the host to
//! f32 when the routing asks for it and multiplied by candle on the model's
//! device. Right first; no kernel reads them.
//!
//! [`expert_forms`] is the rule of the three directories: a layer given in
//! two of them, or in none while the checkpoint does not hold its experts
//! either, is refused by name, as is a file of `native` or `int4` that is not
//! a layer of that form. A layer of `native` or `int4` that the checkpoint
//! also holds is refused: a file set gives each layer one value.

use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context, Result};
use candle_core::{Device, Tensor};
use rayon::prelude::*;

use super::config::InklingConfig;
use super::expert_codes::{check_layer, layer_dir, record_name, verified_layers, MATS};
use super::layers::{experts_forward, ExpertSource, MoeSource, Routing};
use super::loader::NativeCheckpoint;

/// Where the experts of one layer come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertForm {
    /// The checkpoint itself holds them: the native evaluation of the mapping.
    Checkpoint,
    /// `layers/Lxx`, the lattice codes.
    Lattice,
    /// `native/Lxx.safetensors`.
    Native,
    /// `int4/Lxx`.
    Int4,
}

impl ExpertForm {
    /// The directory of the local file that gives it, as a refusal names it.
    pub fn name(self) -> &'static str {
        match self {
            Self::Checkpoint => "checkpoint",
            Self::Lattice => "layers",
            Self::Native => "native",
            Self::Int4 => "int4",
        }
    }
}

/// `native/Lxx.safetensors`.
pub fn native_file(native_dir: &Path, layer: usize) -> PathBuf {
    native_dir.join(format!("L{layer:02}.safetensors"))
}

/// The layer number of `Lxx` followed by `suffix`, if `name` is that and
/// `xx < n_layers`.
fn layer_of(name: &str, suffix: &str, n_layers: usize) -> Option<usize> {
    let digits = name.strip_prefix('L')?.strip_suffix(suffix)?;
    (digits.len() == 2 && digits.bytes().all(|b| b.is_ascii_digit()))
        .then(|| digits.parse::<usize>().ok())
        .flatten()
        .filter(|&l| l < n_layers)
}

fn entries(dir: &Path, what: &str) -> Result<Vec<PathBuf>> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .with_context(|| format!("{what}: {}", dir.display()))?
        .map(|e| e.map(|e| e.path()))
        .collect::<std::io::Result<_>>()?;
    v.sort();
    Ok(v)
}

/// The layers `native_dir` gives. Every entry must be a file
/// `Lxx.safetensors` of a layer of the model.
pub fn native_layers(native_dir: &Path, n_layers: usize) -> Result<Vec<usize>> {
    let mut out = vec![];
    for p in entries(native_dir, "native layers")? {
        let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let l = layer_of(&name, ".safetensors", n_layers).filter(|_| p.is_file()).with_context(|| {
            format!("{}: not a layer file; the native directory holds L<NN>.safetensors files only", p.display())
        })?;
        out.push(l);
    }
    ensure!(!out.is_empty(), "{}: no layer file", native_dir.display());
    Ok(out)
}

/// The layers `int4_dir` gives. Every entry must be a directory `Lxx` of a
/// layer of the model, with its `VERIFIED` file; the markers a pull leaves
/// beside an unpacked archive (`Lxx.tar.unpacked`) are passed over.
pub fn int4_layers(int4_dir: &Path, n_layers: usize) -> Result<Vec<usize>> {
    let mut out = vec![];
    for p in entries(int4_dir, "int4 layers")? {
        let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        if p.is_file() && layer_of(&name, ".tar.unpacked", n_layers).is_some() {
            continue;
        }
        let l = layer_of(&name, "", n_layers).filter(|_| p.is_dir()).with_context(|| {
            format!("{}: not a layer directory; the int4 directory holds L<NN> directories only", p.display())
        })?;
        check_layer(&p)?;
        out.push(l);
    }
    ensure!(!out.is_empty(), "{}: no layer directory", int4_dir.display());
    Ok(out)
}

/// The form of every layer's experts, or the refusal that names the first
/// layer given twice, given nowhere, or given by a file and the checkpoint.
/// `in_checkpoint(l)`: whether the checkpoint holds the experts of `l`.
pub fn expert_forms(
    n_layers: usize,
    layers: Option<&Path>,
    native: Option<&Path>,
    int4: Option<&Path>,
    in_checkpoint: &dyn Fn(usize) -> bool,
) -> Result<Vec<ExpertForm>> {
    let mut given: Vec<Vec<ExpertForm>> = vec![vec![]; n_layers];
    if let Some(d) = layers {
        for l in verified_layers(d, n_layers) {
            given[l].push(ExpertForm::Lattice);
        }
    }
    if let Some(d) = native {
        for l in native_layers(d, n_layers)? {
            given[l].push(ExpertForm::Native);
        }
    }
    if let Some(d) = int4 {
        for l in int4_layers(d, n_layers)? {
            given[l].push(ExpertForm::Int4);
        }
    }
    let mut out = Vec::with_capacity(n_layers);
    for (l, g) in given.iter().enumerate() {
        let form = match g[..] {
            [] if in_checkpoint(l) => ExpertForm::Checkpoint,
            [] => bail!(
                "layer {l}: its experts are given nowhere: not in layers, native or int4, and the checkpoint does not hold them"
            ),
            [f] => f,
            [a, b, ..] => bail!("layer {l} is given twice: in {} and in {}", a.name(), b.name()),
        };
        ensure!(
            !(matches!(form, ExpertForm::Native | ExpertForm::Int4) && in_checkpoint(l)),
            "layer {l} is given in {} and its experts are also in the checkpoint: a file set gives each layer one value",
            form.name()
        );
        out.push(form);
    }
    Ok(out)
}

/// The tensors a native layer's experts are made of, after
/// `layers.{L}.mlp.experts.`: the codes and scales of `w13` and `w2`, and for
/// NVFP4 their `amax` and denominator (`ExpertMatrix::new` in `loader.rs`).
const EXPERT_TENSORS: [&str; 8] = [
    "w13_weight",
    "w13_weight_scale",
    "w13_weight_amax",
    "w13_weight_outer_scale_denominator",
    "w2_weight",
    "w2_weight_scale",
    "w2_weight_amax",
    "w2_weight_outer_scale_denominator",
];

/// The experts of one layer from `native/Lxx.safetensors`, evaluated as the
/// native layers of the checkpoint are: one expert decoded at a time.
pub struct NativeLayer {
    ck: NativeCheckpoint,
    layer: usize,
    mxfp8: bool,
}

impl NativeLayer {
    /// Map `path` and check that it holds the experts of `layer` and nothing
    /// else, in the shapes `cfg` gives.
    pub fn open(path: &Path, layer: usize, cfg: &InklingConfig) -> Result<Self> {
        let ck = NativeCheckpoint::open(path).with_context(|| format!("native layer {}", path.display()))?;
        let names = ck.file_names();
        ensure!(!names.is_empty(), "{}: no tensor", path.display());
        let prefix = format!("{}layers.{layer}.mlp.experts.", crate::inkseal::NATIVE_PREFIX);
        if let Some(n) = names.iter().find(|n| !n.strip_prefix(&prefix).is_some_and(|s| EXPERT_TENSORS.contains(&s))) {
            bail!(
                "{}: tensor {n} is not an expert tensor of layer {layer}, which are {prefix}{{{}}}",
                path.display(),
                EXPERT_TENSORS.join(",")
            );
        }
        let ex = ck.experts(layer).with_context(|| format!("{}", path.display()))?;
        let (h, i) = (cfg.hidden_size, cfg.intermediate_size);
        ensure!(
            ex.count() == cfg.n_routed_experts
                && (ex.w13.rows, ex.w13.cols) == (2 * i, h)
                && (ex.w2.rows, ex.w2.cols) == (h, i),
            "{}: {} experts of w13 {}x{} and w2 {}x{}, the config gives {} of {}x{h} and {h}x{i}",
            path.display(),
            ex.count(),
            ex.w13.rows,
            ex.w13.cols,
            ex.w2.rows,
            ex.w2.cols,
            cfg.n_routed_experts,
            2 * i
        );
        let mxfp8 = ex.w13.is_mxfp8();
        drop(ex);
        Ok(Self { ck, layer, mxfp8 })
    }

    /// `MXFP8` or `NVFP4`, as a load line names it.
    pub fn codec(&self) -> &'static str {
        if self.mxfp8 {
            "MXFP8"
        } else {
            "NVFP4"
        }
    }

    pub fn layer(&self) -> usize {
        self.layer
    }
}

impl MoeSource for NativeLayer {
    fn moe(&self, x: &Tensor, routing: &Routing, cfg: &InklingConfig) -> candle_core::Result<Tensor> {
        let ex = self.ck.experts(self.layer)?;
        experts_forward(x, routing, &ex, cfg)
    }
}

/// Decode an int4 g128 record into `out` (`d_out * d_in` values), rows in
/// parallel. Each value is `scale * q + bias` with the scale and the bias
/// widened from binary16, the expression of [`llvq_artifact::Int4Matrix::to_f32`],
/// so the result is that function's bit for bit whatever the split.
pub fn decode_int4_into(m: &llvq_artifact::Int4Matrix, out: &mut [f32]) {
    let (d_in, group) = (m.d_in, m.group);
    let gpr = m.groups_per_row();
    assert_eq!(out.len(), m.d_out * d_in, "{}: output of {} values for {}x{}", m.name, out.len(), m.d_out, d_in);
    out.par_chunks_mut(d_in).enumerate().for_each(|(r, row)| {
        for (col, v) in row.iter_mut().enumerate() {
            let i = r * d_in + col;
            let g = r * gpr + col / group;
            let q = ((m.packed[i / 2] >> (4 * (i % 2))) & 0xf) as u32;
            *v = llvq_artifact::f16_to_f32(m.scales[g]) * q as f32 + llvq_artifact::f16_to_f32(m.biases[g]);
        }
    });
}

/// The experts of one layer from `int4/Lxx`: the int4 g128 records held on
/// the host, an expert decoded to f32 when the routing asks for it.
pub struct Int4Layer {
    /// Per expert: gate `[I, H]`, up `[I, H]`, down `[H, I]`.
    experts: Vec<[llvq_artifact::Int4Matrix; 3]>,
    hidden: usize,
    inter: usize,
    bytes: u64,
}

impl Int4Layer {
    /// Read every record of `dir` (`int4/Lxx`): `VERIFIED`, then
    /// `codes/e000.llvqrec` to `codes/e{experts-1}.llvqrec`, each the gate,
    /// up and down records of that expert under the names `extq` gives the
    /// lattice ones. Refused by name: a file of `codes` that is not one of
    /// those, a file that does not read as three int4 records, a record of
    /// another name or shape.
    pub fn load(dir: &Path, layer: usize, experts: usize, hidden: usize, inter: usize) -> Result<Self> {
        check_layer(dir)?;
        let codes = dir.join("codes");
        let want: Vec<String> = (0..experts).map(|e| format!("e{e:03}.llvqrec")).collect();
        for p in entries(&codes, "int4 codes")? {
            let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            ensure!(
                p.is_file() && want.contains(&name),
                "{}: not a record file of this layer; the codes directory holds e000.llvqrec to e{:03}.llvqrec",
                p.display(),
                experts - 1
            );
        }
        let shapes = [(inter, hidden), (inter, hidden), (hidden, inter)];
        let read = |e: usize| -> Result<([llvq_artifact::Int4Matrix; 3], u64)> {
            let path = codes.join(&want[e]);
            let recs = crate::inkseal::read_record_file(&path)?;
            ensure!(recs.len() == 3, "{}: {} records, an expert has three (gate, up, down)", path.display(), recs.len());
            let mut mats = Vec::with_capacity(3);
            for (rec, (mat, (d_out, d_in))) in recs.into_iter().zip(MATS.iter().zip(shapes)) {
                let llvq_artifact::Record::Int4(m) = rec else {
                    bail!("{}: {mat} is not an int4 record", path.display());
                };
                let name = record_name(layer, e, mat);
                ensure!(m.name == name, "{}: record {:?} where {name:?} belongs", path.display(), m.name);
                ensure!((m.d_out, m.d_in) == (d_out, d_in), "{name}: {}x{}, expected {d_out}x{d_in}", m.d_out, m.d_in);
                ensure!(
                    (m.bits, m.group) == (llvq_artifact::INT4G128_BITS, llvq_artifact::INT4G128_GROUP),
                    "{name}: {} bits in groups of {}, the int4 layer reads 4 bits in groups of 128",
                    m.bits,
                    m.group
                );
                mats.push(m);
            }
            let bytes = std::fs::metadata(&path)?.len();
            let [g, u, d]: [llvq_artifact::Int4Matrix; 3] = mats.try_into().map_err(|_| anyhow::anyhow!("three records"))?;
            Ok(([g, u, d], bytes))
        };
        // Every expert is read, then the first refusal in expert order is the
        // one returned: a parallel collect into `Result` keeps whichever error
        // a thread reached first, and the refusal would name a different
        // expert from one run to the next.
        let read: Vec<Result<_>> = (0..experts).into_par_iter().map(read).collect();
        let read: Vec<_> = read.into_iter().collect::<Result<Vec<_>>>()?;
        let bytes = read.iter().map(|(_, b)| b).sum();
        Ok(Self { experts: read.into_iter().map(|(m, _)| m).collect(), hidden, inter, bytes })
    }

    /// [`Self::load`] for layer `layer` of `int4_dir`, the shapes from `cfg`.
    pub fn load_layer(int4_dir: &Path, layer: usize, cfg: &InklingConfig) -> Result<Self> {
        Self::load(&layer_dir(int4_dir, layer), layer, cfg.n_routed_experts, cfg.hidden_size, cfg.intermediate_size)
    }

    /// Bytes of the record files read.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Expert `e` in f32 on the host: `gate_up` `[2I, H]` (gate rows, then
    /// up rows) and `down` `[H, I]`, the layout of [`ExpertSource::expert`].
    pub fn dequant(&self, e: usize) -> (Vec<f32>, Vec<f32>) {
        let (h, i) = (self.hidden, self.inter);
        let [g, u, d] = &self.experts[e];
        let mut gu = vec![0f32; 2 * i * h];
        let (gate, up) = gu.split_at_mut(i * h);
        decode_int4_into(g, gate);
        decode_int4_into(u, up);
        let mut down = vec![0f32; h * i];
        decode_int4_into(d, &mut down);
        (gu, down)
    }
}

impl ExpertSource for Int4Layer {
    fn count(&self) -> usize {
        self.experts.len()
    }

    fn expert(&self, e: usize, dev: &Device) -> candle_core::Result<(Tensor, Tensor)> {
        let (gu, down) = self.dequant(e);
        let (h, i) = (self.hidden, self.inter);
        Ok((Tensor::from_vec(gu, (2 * i, h), dev)?, Tensor::from_vec(down, (h, i), dev)?))
    }
}
