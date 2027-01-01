//! `matquant`: externally supplied `(W, H)` pairs, one matrix at a time,
//! through the per-matrix chain of [`crate::extq`] under one of the arms of [`Arm`].
//!
//! The model logic stays with the caller (prereg LEWM-G, §3): it captures
//! `H = AᵀA/N` per linear, hands the pairs over in one safetensors file, and
//! reads the dense reconstructions back. Nothing here is numeric beyond
//! reading, checking, accounting and the two error ratios: the quantization
//! is [`crate::extq::encode_matrix`], held bit-equal to the block loop of
//! `calib.rs` by `tests/extq_equiv.rs` for every arm.
//!
//! ## Input
//!
//! Per matrix `<name>`: `<name>.weight`, f32 `[d_out, d_in]`;
//! `<name>.hessian`, f32 or f64 `[d_in, d_in]`, symmetric; optionally
//! `<name>.nsamples`, any numeric scalar or one-element tensor. Any other key
//! is refused.
//!
//! ## Rotation seed
//!
//! [`rotation_seed_for`]: the base seed xor the FNV-1a 64 hash of the matrix
//! name. It does not read the arm, so every arm quantizes a given matrix in
//! the same basis.

use crate::calib::Codebook;
use crate::extq::{encode_matrix, encode_matrix_field_scalar, encode_matrix_tetra_k, factor_hessian, proxy_traces, Settings};
use anyhow::{bail, ensure, Context, Result};
use candle_core::{DType, Device, Tensor};
use llvq_quant::quantizer::TetraShapeGain;
use llvq_search::tetra::narrow::{TetraK, PATH_BITS, SIGMA_SCALE};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::Path;

/// The arms of prereg LEWM-G, and two reference arms it does not use.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Arm {
    /// 3x8: the sealed Tetra recipe.
    Tetra,
    /// 1x24: the Leech ball `Λ₂₄(12)` shape–gain, 47 index bits and one gain
    /// bit, as `smoke` parses `leech1c12`.
    Leech1c12,
    /// 24x1 as the field runs it: affine INT2, group 192, through upstream's
    /// column-by-column GPTQ (`gptq::quantize_layer_field_scalar`), no
    /// retraction, no row scale.
    Gptq2g192,
    /// The same at group 64.
    Gptq2g64,
    /// The same at 3 bits, group 64: the dose control of prereg LEWM-C, a
    /// scalar arm whose one-step error falls below Tetra's.
    Gptq3g64,
    /// Reference only: `smoke`'s `int2g192` through the block loop, whose
    /// GPTQ block is the group (no feedback inside a group) and whose
    /// retraction rescales each group to its own norm. Not a prereg arm.
    Scalar2g192Loop,
    /// Reference only: `smoke`'s `int2g64` through the block loop.
    Scalar2g64Loop,
    /// The control: a lossless codebook through the block-loop chain.
    Identity,
    /// `tetrak<k>`, exploratory: Tetra with each rank field narrowed to `k`
    /// bits, `14 + 3k` bits a block, no gain bit, one constant a matrix
    /// (`llvq_search::tetra::narrow`). Not a prereg arm; no file holds it.
    TetraK(u8),
}

/// How an arm quantizes.
#[derive(Clone, Copy, Debug)]
pub enum Method {
    /// [`crate::extq::encode_matrix`] with this codebook, the block loop's
    /// per-matrix chain.
    Chain(Codebook),
    /// [`crate::extq::encode_matrix_field_scalar`].
    FieldScalar { bits: u32, group: usize },
    /// [`crate::extq::encode_matrix_tetra_k`]. Outside [`Codebook`] on
    /// purpose: the block loop and the artifact writer have no such member.
    TetraK { k: u32 },
}

impl Arm {
    pub const ALL: [Arm; 19] = [
        Arm::Tetra,
        Arm::Leech1c12,
        Arm::Gptq2g192,
        Arm::Gptq2g64,
        Arm::Gptq3g64,
        Arm::Scalar2g192Loop,
        Arm::Scalar2g64Loop,
        Arm::Identity,
        Arm::TetraK(0),
        Arm::TetraK(1),
        Arm::TetraK(2),
        Arm::TetraK(3),
        Arm::TetraK(4),
        Arm::TetraK(5),
        Arm::TetraK(6),
        Arm::TetraK(7),
        Arm::TetraK(8),
        Arm::TetraK(9),
        Arm::TetraK(10),
    ];

    pub fn parse(s: &str) -> Result<Self> {
        Arm::ALL.into_iter().find(|a| a.name() == s).with_context(|| {
            format!(
                "arm {s:?}: accepted {}",
                Arm::ALL.map(Arm::name).join(", ")
            )
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Arm::Tetra => "tetra",
            Arm::Leech1c12 => "leech1c12",
            Arm::Gptq2g192 => "gptq2g192",
            Arm::Gptq2g64 => "gptq2g64",
            Arm::Gptq3g64 => "gptq3g64",
            Arm::Scalar2g192Loop => "scalar2g192loop",
            Arm::Scalar2g64Loop => "scalar2g64loop",
            Arm::Identity => "identity",
            Arm::TetraK(k) => {
                const NAMES: [&str; 11] = [
                    "tetrak0", "tetrak1", "tetrak2", "tetrak3", "tetrak4", "tetrak5", "tetrak6", "tetrak7",
                    "tetrak8", "tetrak9", "tetrak10",
                ];
                NAMES[k as usize]
            }
        }
    }

    /// For the chain arms, the codebook `smoke` resolves the matching
    /// spelling to: `tetra`, `leech1c12`, `int2g192`, `int2g64`, `identity`.
    pub fn method(self) -> Method {
        Method::Chain(match self {
            Arm::Tetra => Codebook::Tetra {
                gain_bits: 1,
                post_shape_gain: false,
            },
            Arm::Leech1c12 => Codebook::ShapeGain {
                gain_bits: 1,
                max_shell: 12,
                free_magnitude: false,
                level_cap: llvq_search::generic::MAX_LEVELS_ANY,
            },
            Arm::Gptq2g192 => return Method::FieldScalar { bits: 2, group: 192 },
            Arm::Gptq2g64 => return Method::FieldScalar { bits: 2, group: 64 },
            Arm::Gptq3g64 => return Method::FieldScalar { bits: 3, group: 64 },
            Arm::Scalar2g192Loop => Codebook::ScalarGroup { bits: 2, group: 192 },
            Arm::Scalar2g64Loop => Codebook::ScalarGroup { bits: 2, group: 64 },
            Arm::Identity => Codebook::Identity,
            Arm::TetraK(k) => return Method::TetraK { k: k as u32 },
        })
    }

    /// The chain arm's codebook, `None` for a field-GPTQ or a Tetra-k arm.
    pub fn codebook(self) -> Option<Codebook> {
        match self.method() {
            Method::Chain(c) => Some(c),
            Method::FieldScalar { .. } | Method::TetraK { .. } => None,
        }
    }

    /// The sealed recipe with this arm's codebook in place of Tetra. For a
    /// field-GPTQ arm, the sealed recipe itself: only its damping is read. The
    /// same for a Tetra-k arm, which reads its damping and its GPTQ flags.
    ///
    /// `tail_f16` is set: matquant charges a tail weight 16 bits, so it
    /// stores it as an f16 (`extq::Settings::tail_f16`). The block loop
    /// does not, and the equivalence with it is tested with the flag off.
    pub fn settings(self, threads: usize) -> Settings {
        let mut s = match self.codebook() {
            Some(c) => Settings::sealed_recipe_with(c, threads),
            None => Settings::sealed_recipe(threads),
        };
        s.tail_f16 = true;
        s
    }
}

/// FNV-1a, 64 bits: stable across runs, platforms and Rust versions, which
/// `std`'s hasher does not promise.
fn fnv1a64(s: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// The rotation seed of one matrix: `base ^ fnv1a64(name)`. Independent of
/// the arm by construction.
pub fn rotation_seed_for(base: u64, name: &str) -> u64 {
    base ^ fnv1a64(name)
}

/// One `(W, H)` pair as read.
pub struct Input {
    pub name: String,
    pub d_out: usize,
    pub d_in: usize,
    /// Row-major `d_out × d_in`.
    pub w: Vec<f32>,
    /// Row-major `d_in × d_in`, natural basis.
    pub h: Vec<f64>,
    pub nsamples: Option<f64>,
}

/// Refuses a Hessian that is not finite or not symmetric to `1e-6` of its
/// largest entry.
pub fn check_hessian(name: &str, h: &[f64], n: usize) -> Result<()> {
    ensure!(h.len() == n * n, "{name}: hessian holds {} values, not {n} × {n}", h.len());
    ensure!(h.iter().all(|v| v.is_finite()), "{name}: hessian holds a non-finite value");
    let scale = h.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    ensure!(scale > 0.0, "{name}: hessian is zero");
    let mut worst = 0.0f64;
    for i in 0..n {
        for j in i + 1..n {
            worst = worst.max((h[i * n + j] - h[j * n + i]).abs());
        }
    }
    ensure!(
        worst <= 1e-6 * scale,
        "{name}: hessian not symmetric, max |H_ij - H_ji| = {worst:e} against max |H| = {scale:e}"
    );
    Ok(())
}

fn scalar_of(t: &Tensor) -> Result<f64> {
    ensure!(t.elem_count() == 1, "nsamples holds {} values, not one", t.elem_count());
    Ok(t.to_dtype(DType::F64)?.flatten_all()?.to_vec1::<f64>()?[0])
}

/// Read and check every pair of a safetensors file, in name order.
pub fn read_input(path: &Path) -> Result<Vec<Input>> {
    let tensors = candle_core::safetensors::load(path, &Device::Cpu)
        .with_context(|| format!("reading {}", path.display()))?;
    let mut by_name: BTreeMap<String, [Option<Tensor>; 3]> = BTreeMap::new();
    for (key, t) in tensors {
        let (stem, slot) = if let Some(s) = key.strip_suffix(".weight") {
            (s, 0)
        } else if let Some(s) = key.strip_suffix(".hessian") {
            (s, 1)
        } else if let Some(s) = key.strip_suffix(".nsamples") {
            (s, 2)
        } else {
            bail!("tensor {key:?}: expected <name>.weight, <name>.hessian or <name>.nsamples");
        };
        by_name.entry(stem.to_string()).or_default()[slot] = Some(t);
    }
    ensure!(!by_name.is_empty(), "{}: no tensor", path.display());
    let mut out = Vec::with_capacity(by_name.len());
    for (name, [w, h, ns]) in by_name {
        let w = w.with_context(|| format!("{name}: hessian without weight"))?;
        let h = h.with_context(|| format!("{name}: missing hessian ({name}.hessian)"))?;
        ensure!(w.dtype() == DType::F32, "{name}.weight is {:?}, expected f32", w.dtype());
        let (d_out, d_in) = w.dims2().with_context(|| format!("{name}.weight is not 2-D"))?;
        ensure!(
            matches!(h.dtype(), DType::F32 | DType::F64),
            "{name}.hessian is {:?}, expected f32 or f64",
            h.dtype()
        );
        let (a, b) = h.dims2().with_context(|| format!("{name}.hessian is not 2-D"))?;
        ensure!(
            a == d_in && b == d_in,
            "{name}: hessian is {a} × {b}, the weight's input width is {d_in}"
        );
        let w: Vec<f32> = w.flatten_all()?.to_vec1::<f32>()?;
        ensure!(w.iter().all(|v| v.is_finite()), "{name}.weight holds a non-finite value");
        let h: Vec<f64> = h.to_dtype(DType::F64)?.flatten_all()?.to_vec1::<f64>()?;
        check_hessian(&name, &h, d_in)?;
        let nsamples = ns.as_ref().map(scalar_of).transpose()?;
        out.push(Input {
            name,
            d_out,
            d_in,
            w,
            h,
            nsamples,
        });
    }
    Ok(out)
}

/// The rate of one matrix under one codebook.
///
/// Two accountings, both stated by what they charge:
///
/// * `report`: the convention of `calib::Report::bits_per_weight` and of the
///   prereg's table: block bits, one f16 per row scale, one f16 per gain
///   centroid, one f16 per tail weight. The scalar arm carries no row scale
///   and no centroid; its block bits are `group·bits + 16 + bits` (an f16
///   scale and a zero packed at `bits`), so its coded rate is
///   `bits + (16 + bits)/group`.
/// * `archive`: the shape–gain record as `llvq_artifact` writes it, f64 row
///   scales, f64 centroids, f32 tail. `None` for the arms no file can hold.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rate {
    pub weights: u64,
    pub coded_cols: usize,
    pub tail_cols: usize,
    pub code_bits: u64,
    pub row_scale_bits: u64,
    pub centroid_bits: u64,
    pub tail_bits: u64,
    pub archive_bits: Option<u64>,
}

impl Rate {
    pub fn new(codebook: Codebook, d_out: usize, d_in: usize, centroids: usize) -> Self {
        let block = codebook.block_len();
        let (coded_cols, tail_cols) = ((d_in / block) * block, d_in % block);
        let blocks = (d_out * (d_in / block)) as u64;
        let code_bits = (blocks as f64 * codebook.block_bits()) as u64;
        let rows = d_out as u64;
        let tail = (d_out * tail_cols) as u64;
        let shape = matches!(codebook, Codebook::Tetra { .. } | Codebook::ShapeGain { .. });
        let (row_scale_bits, centroid_bits) = if shape {
            (rows * 16, centroids as u64 * 16)
        } else {
            (0, 0)
        };
        let archive_bits = shape.then(|| code_bits + rows * 64 + centroids as u64 * 64 + tail * 32);
        Rate {
            weights: (d_out * d_in) as u64,
            coded_cols,
            tail_cols,
            code_bits,
            row_scale_bits,
            centroid_bits,
            tail_bits: tail * 16,
            archive_bits,
        }
    }

    /// The field's scalar GPTQ: every column coded, `bits` per weight plus
    /// an f16 scale and a `bits`-wide zero per group and row. A short last
    /// group is its own group and pays its own scale and zero.
    pub fn field_scalar(d_out: usize, d_in: usize, bits: u32, group: usize) -> Self {
        let groups = d_in.div_ceil(group) as u64;
        let rows = d_out as u64;
        Rate {
            weights: rows * d_in as u64,
            coded_cols: d_in,
            tail_cols: 0,
            code_bits: rows * (d_in as u64 * bits as u64 + groups * (16 + bits as u64)),
            row_scale_bits: 0,
            centroid_bits: 0,
            tail_bits: 0,
            archive_bits: None,
        }
    }

    /// Tetra-k: `14 + 3k` bits a block, one f16 per row scale, one f16 for the
    /// matrix's constant, one f16 per tail weight.
    pub fn tetra_k(d_out: usize, d_in: usize, k: u32) -> Self {
        let (blocks, tail_cols) = (d_in / llvq_core::DIM, d_in % llvq_core::DIM);
        Rate {
            weights: (d_out * d_in) as u64,
            coded_cols: blocks * llvq_core::DIM,
            tail_cols,
            code_bits: (d_out * blocks) as u64 * (PATH_BITS + 3 * k) as u64,
            row_scale_bits: d_out as u64 * 16,
            centroid_bits: 16,
            tail_bits: (d_out * tail_cols) as u64 * 16,
            archive_bits: None,
        }
    }

    pub fn total_bits(&self) -> u64 {
        self.code_bits + self.row_scale_bits + self.centroid_bits + self.tail_bits
    }

    pub fn coded_weights(&self) -> u64 {
        self.weights / (self.coded_cols + self.tail_cols) as u64 * self.coded_cols as u64
    }

    /// b/weight over the coded columns only: codes and their side
    /// information, no tail.
    pub fn bpw_coded(&self) -> f64 {
        (self.code_bits + self.row_scale_bits + self.centroid_bits) as f64 / self.coded_weights() as f64
    }

    /// b/weight over the whole matrix, tail in f16.
    pub fn bpw(&self) -> f64 {
        self.total_bits() as f64 / self.weights as f64
    }
}

/// The accounting of [`Rate`], written into every sidecar.
pub const RATE_CONVENTION: &str = "lattice arms: block bits (48 per 24 weights) + one f16 row scale per row + one f16 \
per gain centroid (2 per matrix) + one f16 per tail weight. gptq scalar arms: bits per weight + (16 + bits) per group \
and row (f16 scale, zero packed at `bits` width), every column coded, a short last group charged as its own group, NO \
row scale, no centroid, no tail. scalar loop arms: bits + (16 + bits)/group per coded weight, NO row scale, + one f16 per tail \
weight. identity: 16 per weight. tail stored f16, rounded: every tail weight is rounded to f16 in the basis it is \
quantized in (rotated), before the un-rotation, so the dense output holds f16 tails only in that basis. bpw_coded excludes the tail. archive_*: the shape-gain record as llvq_artifact writes it (f64 row scales, \
f64 centroids, f32 tail), null for arms no file holds";

/// The accounting and the reconstruction of a Tetra-k arm, which replaces
/// [`RATE_CONVENTION`] in its sidecar.
pub const TETRA_K_CONVENTION: &str = "tetrak arms: 14 + 3k code bits per block of 24 weights, no gain bit + one f16 row \
scale per row + one f16 reconstruction constant per matrix (charged to centroids_f16) + one f16 per tail weight, \
rounded to f16 in the rotated basis. Reconstruction: constant * row_scale * point. The point is the nearest codebook \
point to block / (search_scale_sigma * row rms). archive_*: null, no file holds these codes";

/// What one matrix gave.
pub struct Outcome {
    pub name: String,
    pub d_out: usize,
    pub d_in: usize,
    pub seed: u64,
    pub rate: Rate,
    /// `‖W − Ŵ‖_F / ‖W‖_F`.
    pub rel_fro: f64,
    /// `tr(ΔW H ΔWᵀ) / tr(W H Wᵀ)`, natural basis, the `H` as read.
    pub proxy_rel: f64,
    pub nsamples: Option<f64>,
    pub recon: Vec<f32>,
    /// Tetra-k only: the fitted constant, relative to the row scale.
    pub constant: Option<f64>,
}

impl Outcome {
    pub fn json(&self) -> Value {
        let mut doc = json!({
            "name": self.name,
            "d_out": self.d_out,
            "d_in": self.d_in,
            "coded_cols": self.rate.coded_cols,
            "tail_cols": self.rate.tail_cols,
            "rotation_seed": self.seed,
            "nsamples": self.nsamples,
            "bits": {
                "code": self.rate.code_bits,
                "row_scales_f16": self.rate.row_scale_bits,
                "centroids_f16": self.rate.centroid_bits,
                "tail_f16": self.rate.tail_bits,
                "total": self.rate.total_bits(),
                "bpw": self.rate.bpw(),
                "bpw_coded": self.rate.bpw_coded(),
                "archive_total": self.rate.archive_bits,
                "archive_bpw": self.rate.archive_bits.map(|b| b as f64 / self.rate.weights as f64),
            },
            "rel_fro": self.rel_fro,
            "proxy_rel": self.proxy_rel,
        });
        if let Some(c) = self.constant {
            doc["constant"] = json!(c);
        }
        doc
    }
}

/// One matrix through the chain of `extq`.
pub fn quantize_one(
    inp: &Input,
    arm: Arm,
    base_seed: u64,
    threads: usize,
    enc: &std::sync::Arc<llvq_search::tetra::Encoder>,
) -> Result<Outcome> {
    let s = arm.settings(threads);
    let seed = rotation_seed_for(base_seed, &inp.name);
    let f = factor_hessian(inp.h.clone(), inp.d_in, Some(seed), s.damping, threads)
        .map_err(|e| anyhow::anyhow!("{}: {e}", inp.name))?;
    let mut constant = None;
    let (e, rate) = match arm.method() {
        Method::Chain(c) => {
            let e = encode_matrix(&inp.w, inp.d_out, inp.d_in, &f, &s, enc).with_context(|| inp.name.clone())?;
            let rate = Rate::new(c, inp.d_out, inp.d_in, e.centroids.len());
            (e, rate)
        }
        Method::FieldScalar { bits, group } => (
            encode_matrix_field_scalar(&inp.w, inp.d_out, inp.d_in, &f, bits, group, threads)
                .with_context(|| inp.name.clone())?,
            Rate::field_scalar(inp.d_out, inp.d_in, bits, group),
        ),
        Method::TetraK { k } => {
            let member = std::sync::Arc::new(TetraK::new(k));
            let e = encode_matrix_tetra_k(&inp.w, inp.d_out, inp.d_in, &f, &s, &member)
                .with_context(|| inp.name.clone())?;
            constant = Some(e.centroids[0]);
            (e, Rate::tetra_k(inp.d_out, inp.d_in, k))
        }
    };
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for (a, b) in inp.w.iter().zip(&e.recon) {
        num += ((*b as f64) - (*a as f64)).powi(2);
        den += (*a as f64).powi(2);
    }
    let rel_fro = if den > 0.0 { (num / den).sqrt() } else { num.sqrt() };
    let (pn, pd) = proxy_traces(&inp.w, &e.recon, inp.d_out, inp.d_in, &inp.h, threads);
    let proxy_rel = if pd > 0.0 { pn / pd } else { pn };
    Ok(Outcome {
        name: inp.name.clone(),
        d_out: inp.d_out,
        d_in: inp.d_in,
        seed,
        rate,
        rel_fro,
        proxy_rel,
        nsamples: inp.nsamples,
        recon: e.recon,
        constant,
    })
}

/// The sidecar path: `<out>.json`, the full output path with `.json`
/// appended.
pub fn sidecar_path(out: &Path) -> std::path::PathBuf {
    let mut s = out.as_os_str().to_owned();
    s.push(".json");
    s.into()
}

/// Read `input`, quantize every pair under `arm`, write the reconstructions
/// to `output` and the sidecar beside it. `line` receives one summary line
/// per matrix. Returns the sidecar's JSON.
pub fn run(
    input: &Path,
    output: &Path,
    arm: Arm,
    base_seed: u64,
    threads: usize,
    mut line: impl FnMut(&str),
) -> Result<Value> {
    let inputs = read_input(input)?;
    let enc = TetraShapeGain::encoder();
    let mut outs = Vec::with_capacity(inputs.len());
    let mut tensors: std::collections::HashMap<String, Tensor> = std::collections::HashMap::new();
    for inp in &inputs {
        let o = quantize_one(inp, arm, base_seed, threads, &enc)?;
        line(&format!(
            "{} {} [{}x{}] seed {:#018x} coded {} tail {} bpw {:.4} (coded {:.4}) rel_fro {:.5} proxy_rel {:.5}",
            arm.name(),
            o.name,
            o.d_out,
            o.d_in,
            o.seed,
            o.rate.coded_cols,
            o.rate.tail_cols,
            o.rate.bpw(),
            o.rate.bpw_coded(),
            o.rel_fro,
            o.proxy_rel
        ));
        let t = Tensor::from_vec(o.recon.clone(), (o.d_out, o.d_in), &Device::Cpu)?;
        tensors.insert(format!("{}.weight", o.name), t);
        outs.push(o);
    }
    candle_core::safetensors::save(&tensors, output).with_context(|| format!("writing {}", output.display()))?;
    let (mut w, mut cw, mut tb, mut cb, mut ab) = (0u64, 0u64, 0u64, 0u64, Some(0u64));
    let (mut fro, mut prox) = (0.0f64, 0.0f64);
    for o in &outs {
        w += o.rate.weights;
        cw += o.rate.coded_weights();
        tb += o.rate.total_bits();
        cb += o.rate.code_bits + o.rate.row_scale_bits + o.rate.centroid_bits;
        ab = ab.zip(o.rate.archive_bits).map(|(a, b)| a + b);
        fro += o.rel_fro;
        prox += o.proxy_rel;
    }
    let n = outs.len() as f64;
    let mut doc = json!({
        "arm": arm.name(),
        "method": format!("{:?}", arm.method()),
        "base_seed": base_seed,
        "rotation_seed_rule": "base_seed ^ fnv1a64(name)",
        "rate_convention": RATE_CONVENTION,
        "input": input.display().to_string(),
        "output": output.display().to_string(),
        "threads": threads,
        "fast_linalg": cfg!(feature = "fast-linalg"),
        "matrices": outs.iter().map(Outcome::json).collect::<Vec<_>>(),
        "totals": {
            "matrices": outs.len(),
            "weights": w,
            "coded_weights": cw,
            "tail_weights": w - cw,
            "bits": tb,
            "bpw": tb as f64 / w as f64,
            "bpw_coded": cb as f64 / cw.max(1) as f64,
            "archive_bits": ab,
            "archive_bpw": ab.map(|b| b as f64 / w as f64),
            "mean_rel_fro": fro / n,
            "mean_proxy_rel": prox / n,
        },
    });
    if let Method::TetraK { k } = arm.method() {
        doc["rate_convention"] = json!(TETRA_K_CONVENTION);
        doc["search_scale_sigma"] = json!(SIGMA_SCALE[k as usize]);
    }
    let side = sidecar_path(output);
    std::fs::write(&side, serde_json::to_string_pretty(&doc)?).with_context(|| format!("writing {}", side.display()))?;
    Ok(doc)
}
