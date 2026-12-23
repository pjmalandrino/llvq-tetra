//! The per-matrix chain of [`crate::calib::quantize_model_guided`], for a
//! `(W, H)` pair that comes from outside the Qwen3 block loop.
//!
//! The block loop does four things per activation and per matrix that do not
//! depend on the model around them:
//!
//! 1. rotate the Hessian into the incoherence basis, `H' = Q H Qᵀ`, then damp
//!    and factor it (`calib.rs`, the `factor once per activation` section);
//! 2. rotate the weight rows, `W' = W Qᵀ`, fit the two gain centroids on `W'`,
//!    freeze the row scales;
//! 3. run the row-parallel lattice quantization with error feedback;
//! 4. round the `KeepExact` tail to f32, un-rotate, narrow to f32: the dense
//!    reconstruction `mmlu` and `ppl` score.
//!
//! This module repeats those steps in the same order with the same calls, and
//! nothing else. It is not a second implementation of the quantizer: every
//! numeric step is a call into `llvq_quant`. `tests/extq_equiv.rs` holds it
//! to bit equality with the block loop on a tiny model, so a drift between
//! the two is a red test, not a silent change of recipe.
//!
//! What it leaves out, because it belongs to the loop and not to a matrix:
//! the capture of `H` (the caller brings it), the sequential advance through
//! quantized blocks, the int4 records, the artifact sink.

use crate::calib::Codebook;
use llvq_quant::gptq::{GptqConfig, TailPolicy, Weights};
use llvq_quant::linalg::{GptqFactor, NotPositiveDefinite};
use llvq_quant::quantizer::{
    fit_gain_centroids, reconstruct_scaled_point, reconstruct_shape_gain, row_scale, BlockCode,
    BlockQuantizer, Identity, LeechShapeGain, ScalarGroupwise, TetraKPoint, TetraShapeGain,
};
use llvq_quant::rotation::Rotation;
use llvq_search::tetra::narrow::TetraK;
use llvq_search::tetra::Encoder;
use std::sync::Arc;

/// The encoder settings of one run.
#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub codebook: Codebook,
    pub gptq: GptqConfig,
    /// Hessian damping, relative to `mean(diag H)`.
    pub damping: f64,
    /// Multiplier of the fitted centroids; `1.0` skips the multiply.
    pub gain_scale: f64,
    pub threads: usize,
    /// Round every `KeepExact` tail weight to f16 (in the basis it is
    /// quantized in, before the un-rotation), so a reconstruction charged
    /// 16 bits per tail weight is one an f16 tail can hold. `false` is the
    /// block loop's behaviour (f32 tail when it writes a file, f64 when it
    /// does not), and the one `tests/extq_equiv.rs` holds bit-equal.
    pub tail_f16: bool,
}

impl Settings {
    /// The sealed Tetra recipe, as `bin/smoke` builds it for
    /// `smoke 64 2048 12 4096 <dev> nogs tetra1 999 rot` with no `LLVQ_DAMPING`,
    /// `LLVQ_H_SHRINK` or `LLVQ_GAIN_SCALE` set (`bin/smoke/`).
    pub fn sealed_recipe(threads: usize) -> Self {
        let codebook = Codebook::Tetra {
            gain_bits: 1,
            post_shape_gain: false,
        };
        Self {
            codebook,
            gptq: GptqConfig {
                block: codebook.block_len(),
                retract: true,
                group_scales: false,
                design_c: false,
                spherical_feedback: false,
                lambda: 1e-2,
                tail: TailPolicy::KeepExact,
            },
            damping: 1e-2,
            gain_scale: 1.0,
            threads,
            tail_f16: false,
        }
    }

    /// The sealed recipe with another codebook in place of Tetra: the same
    /// damping, gain scale and GPTQ flags, and the GPTQ block set from
    /// [`Codebook::block_len`], as `bin/smoke` sets it for every codebook.
    /// One variable against the sealed recipe, which is what an A/B between
    /// codebooks needs.
    pub fn sealed_recipe_with(codebook: Codebook, threads: usize) -> Self {
        let mut s = Self::sealed_recipe(threads);
        s.codebook = codebook;
        s.gptq.block = codebook.block_len();
        s
    }
}

/// A Hessian made ready for the block loop: its factor, in the basis the
/// weights will be quantized in.
pub struct Factored {
    pub n: usize,
    pub factor: GptqFactor,
    pub rotation: Option<Rotation>,
}

/// Step 1. `h` is dense row-major `n × n`, in the natural basis.
///
/// The same two calls as the loop, in the same order: the rotation of `H`,
/// then `GptqFactor::new(.., damping)`. `h_shrink = 1` is the published path
/// and is skipped there, so it is not offered here.
///
/// `threads` is the caller's own cap (`Settings::threads`, from
/// `LLVQ_THREADS`): the rotation would otherwise take every core, and capped
/// processes side by side would oversubscribe the machine. The rotation is
/// bit for bit the same at any count.
pub fn factor_hessian(
    mut h: Vec<f64>,
    n: usize,
    rotation_seed: Option<u64>,
    damping: f64,
    threads: usize,
) -> Result<Factored, NotPositiveDefinite> {
    assert_eq!(h.len(), n * n, "H must be n × n");
    let rotation = rotation_seed.map(|s| Rotation::new(n, s));
    if let Some(q) = &rotation {
        q.rotate_hessian_threads(&mut h, threads);
    }
    let factor = GptqFactor::new(&h, n, damping)?;
    Ok(Factored {
        n,
        factor,
        rotation,
    })
}

/// What one matrix encodes to.
pub struct Encoded {
    /// The dense reconstruction in the natural basis, f32, row-major: the
    /// weights the evaluated model holds after the loop.
    pub recon: Vec<f32>,
    /// One per output row, frozen on the rotated weights before the loop.
    /// Empty for a codebook with no row scale (scalar, identity).
    pub row_scales: Vec<f64>,
    /// The gain centroids, relative to the row scale. Empty for a codebook
    /// with no gain code (scalar, identity).
    pub centroids: Vec<f64>,
    /// `d_out × (d_in / 24)` block codes, row-major. Empty for a codebook
    /// whose reconstruction no [`BlockCode`] describes (scalar, identity).
    pub codes: Vec<BlockCode>,
    /// Tail columns in the rotated basis. Narrowed to f32 for a shape–gain
    /// codebook, as the loop narrows them when it writes a file; left in f64
    /// otherwise, as the loop leaves them when it writes none.
    pub tail: Vec<f64>,
}

/// Steps 2 to 4 for one matrix, `w` row-major `d_out × d_in` in the natural
/// basis, against a factor of the Hessian of its input.
///
/// Four codebooks are accepted, each built exactly as the block loop builds
/// it (`calib.rs`, the `make` closure of `quantize_model_guided`):
///
/// * Tetra, and the ball shape–gain with a coded gain (`leech1c12`): the two
///   a file can hold. They go through the loop's capturing path: row scales
///   frozen before the loop, codes captured, tail narrowed to f32, and every
///   block checked against the decode of its code before return.
/// * `ScalarGroup` and `Identity`: no `BlockCode` describes them, so the loop
///   refuses to write a file for them and runs its non-capturing path, which
///   neither captures codes nor narrows the tail. This function does the
///   same, so it stays bit-equal to that path (`tests/extq_equiv.rs`).
///
/// ⚠️ Under the sealed recipe's `retract: true`, `ScalarGroupwise` keeps the
/// default retraction target, the group's own pre-quantization norm: each
/// group of the scalar arm is rescaled by a free float after rounding. That
/// is what `smoke int<b>g<g>` has always run, and it is kept here unchanged;
/// it is not charged in any rate.
pub fn encode_matrix(
    w: &[f32],
    d_out: usize,
    d_in: usize,
    f: &Factored,
    s: &Settings,
    tetra_encoder: &Arc<Encoder>,
) -> anyhow::Result<Encoded> {
    anyhow::ensure!(w.len() == d_out * d_in, "W is not {d_out} × {d_in}");
    anyhow::ensure!(f.n == d_in, "factor of width {} for a matrix of width {d_in}", f.n);
    anyhow::ensure!(
        !s.gptq.group_scales && !s.gptq.design_c,
        "group scales and design C read a dense H; this path keeps only the factor"
    );
    // `Some(gain bits)` for the two shape–gain maps, `None` for the codebooks
    // that carry no gain code and no block code.
    let gain_bits = match s.codebook {
        Codebook::Tetra {
            gain_bits,
            post_shape_gain: false,
        } => Some(gain_bits),
        Codebook::ShapeGain {
            gain_bits,
            free_magnitude: false,
            ..
        } => Some(gain_bits),
        Codebook::ScalarGroup { .. } | Codebook::Identity => None,
        other => anyhow::bail!("extq encodes Tetra, leech shape-gain, scalar group and identity, not {other:?}"),
    };
    anyhow::ensure!(
        s.gptq.block == s.codebook.block_len(),
        "GPTQ block {} for a codebook of block {}",
        s.gptq.block,
        s.codebook.block_len()
    );
    let cfg = s.gptq;
    let flat: Vec<f64> = w.iter().map(|v| *v as f64).collect();
    let mut weights = Weights::new(d_out, d_in, flat);
    if let Some(q) = &f.rotation {
        q.rotate_weight_rows(&mut weights.w, d_out);
    }
    let Some(gain_bits) = gain_bits else {
        return encode_plain(weights, d_out, d_in, f, s);
    };
    let mut centroids = fit_gain_centroids(&weights.w, d_out, d_in, cfg.block, gain_bits, 40);
    if s.gain_scale != 1.0 {
        for c in &mut centroids {
            *c *= s.gain_scale;
        }
    }
    let enc = tetra_encoder.clone();
    let levels = centroids.clone();
    let codebook = s.codebook;
    let make = move || -> Box<dyn BlockQuantizer> {
        match codebook {
            Codebook::ShapeGain {
                max_shell, level_cap, ..
            } => Box::new(LeechShapeGain::with_caps(levels.clone(), max_shell, level_cap)),
            _ => Box::new(TetraShapeGain::with_encoder(enc.clone(), levels.clone())),
        }
    };
    let row_scales: Vec<f64> = (0..d_out)
        .map(|i| row_scale(&weights.w[i * d_in..(i + 1) * d_in]))
        .collect();
    let row_blocks = d_in / cfg.block;
    let mut codes: Vec<Option<BlockCode>> = vec![None; d_out * row_blocks];
    llvq_quant::gptq::quantize_layer_parallel_capturing(
        &mut weights,
        &f.factor,
        None,
        &make,
        &cfg,
        s.threads,
        Some(&mut codes),
    );
    let tail_w = d_in % cfg.block;
    let mut tail = Vec::with_capacity(d_out * tail_w);
    for i in 0..d_out {
        let at = i * d_in + row_blocks * cfg.block;
        for v in weights.w[at..at + tail_w].iter_mut() {
            *v = if s.tail_f16 { f16_round(*v) } else { *v as f32 as f64 };
            tail.push(*v);
        }
    }
    let codes = codes
        .into_iter()
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| anyhow::anyhow!("a quantized block emitted no code"))?;
    // The decoder's view, block by block, in the rotated basis: the same
    // check `smoke`'s `verify_artifact` makes on every file it writes.
    let mut out = [0.0f64; llvq_core::DIM];
    for i in 0..d_out {
        for p in 0..row_blocks {
            reconstruct_shape_gain(&codes[i * row_blocks + p], &centroids, row_scales[i], &mut out);
            let at = i * d_in + p * cfg.block;
            anyhow::ensure!(
                weights.w[at..at + cfg.block]
                    .iter()
                    .zip(&out)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "row {i}, block {p}: the loop's weights differ from the decode of their code"
            );
        }
    }
    if let Some(q) = &f.rotation {
        q.unrotate_weight_rows(&mut weights.w, d_out);
    }
    let recon: Vec<f32> = weights.w.iter().map(|v| *v as f32).collect();
    Ok(Encoded {
        recon,
        row_scales,
        centroids,
        codes,
        tail,
    })
}

/// Rows the reconstruction constant of a Tetra-k matrix is fitted on, at most.
const FIT_ROWS: usize = 256;

/// Rows of one fitting chunk. Fixed, so the fit does not depend on `threads`.
const FIT_CHUNK: usize = 32;

/// Passes of the fit over its rows.
const FIT_PASSES: usize = 2;

/// Tetra-k for one matrix ([`llvq_search::tetra::narrow`]): the chain of
/// [`encode_matrix`] with `14 + 3k` code bits a block, no gain bit, and one
/// reconstruction constant a matrix.
///
/// The constant is fitted before the coding pass, on up to [`FIT_ROWS`] rows
/// spread evenly over the matrix. Rows never interact in the block loop, so
/// the loop run on those rows alone gives their exact blocks, error feedback
/// included. Each of [`FIT_PASSES`] passes runs it with the current constant
/// (the search scale at first) and replaces the constant by the least-squares
/// value over the blocks as the quantizer received them. The full matrix is
/// then coded once with the last one.
///
/// Two stated choices. The least squares is Euclidean, like the block search
/// and like the gain fit of the other lattice arms, not weighted by `H`. And
/// nothing is refitted after the coding pass, whose feedback was computed
/// with the constant that is stored.
///
/// `centroids` of the result holds the one constant, relative to the row
/// scale. `s.gain_scale` multiplies it, as it multiplies the centroids there;
/// `s.codebook` is not read.
pub fn encode_matrix_tetra_k(
    w: &[f32],
    d_out: usize,
    d_in: usize,
    f: &Factored,
    s: &Settings,
    enc: &Arc<TetraK>,
) -> anyhow::Result<Encoded> {
    const B: usize = llvq_core::DIM;
    anyhow::ensure!(w.len() == d_out * d_in, "W is not {d_out} × {d_in}");
    anyhow::ensure!(f.n == d_in, "factor of width {} for a matrix of width {d_in}", f.n);
    anyhow::ensure!(s.gptq.block == B, "GPTQ block {} for a codebook of block {B}", s.gptq.block);
    anyhow::ensure!(
        !s.gptq.group_scales && !s.gptq.design_c && !s.gptq.spherical_feedback,
        "Tetra-k runs the plain block loop only"
    );
    let cfg = s.gptq;
    let flat: Vec<f64> = w.iter().map(|v| *v as f64).collect();
    let mut weights = Weights::new(d_out, d_in, flat);
    if let Some(q) = &f.rotation {
        q.rotate_weight_rows(&mut weights.w, d_out);
    }

    let n_fit = d_out.min(FIT_ROWS);
    let picked: Vec<usize> = (0..n_fit).map(|i| i * d_out / n_fit).collect();
    let chunks: Vec<&[usize]> = picked.chunks(FIT_CHUNK).collect();
    let threads = s.threads.max(1).min(chunks.len().max(1));
    let mut constant = None;
    for _ in 0..FIT_PASSES {
        let mut moments = vec![(0.0f64, 0.0f64); chunks.len()];
        let per = chunks.len().div_ceil(threads).max(1);
        std::thread::scope(|sc| {
            for (rows, out) in chunks.chunks(per).zip(moments.chunks_mut(per)) {
                let weights = &weights;
                sc.spawn(move || {
                    for (rows, m) in rows.iter().zip(out) {
                        let mut sub = Vec::with_capacity(rows.len() * d_in);
                        for &i in *rows {
                            sub.extend_from_slice(&weights.w[i * d_in..(i + 1) * d_in]);
                        }
                        let mut q = TetraKPoint::new(enc.clone(), d_in, constant);
                        let mut sub = Weights::new(rows.len(), d_in, sub);
                        llvq_quant::gptq::quantize_layer(&mut sub, &f.factor, None, &mut q, &cfg);
                        *m = q.moments();
                    }
                });
            }
        });
        let (xy, yy) = moments.iter().fold((0.0, 0.0), |a, m| (a.0 + m.0, a.1 + m.1));
        if yy > 0.0 {
            constant = Some(xy / yy);
        }
    }
    let constant = TetraKPoint::new(enc.clone(), d_in, constant).constant() * s.gain_scale;

    let make = || -> Box<dyn BlockQuantizer> { Box::new(TetraKPoint::new(enc.clone(), d_in, Some(constant))) };
    let row_scales: Vec<f64> = (0..d_out).map(|i| row_scale(&weights.w[i * d_in..(i + 1) * d_in])).collect();
    let row_blocks = d_in / B;
    let mut codes: Vec<Option<BlockCode>> = vec![None; d_out * row_blocks];
    llvq_quant::gptq::quantize_layer_parallel_capturing(
        &mut weights,
        &f.factor,
        None,
        &make,
        &cfg,
        s.threads,
        Some(&mut codes),
    );
    let mut tail = Vec::with_capacity(d_out * (d_in % B));
    for row in weights.w.chunks_exact_mut(d_in) {
        for v in row[row_blocks * B..].iter_mut() {
            *v = if s.tail_f16 { f16_round(*v) } else { *v as f32 as f64 };
            tail.push(*v);
        }
    }
    let codes = codes
        .into_iter()
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| anyhow::anyhow!("a quantized block emitted no code"))?;
    // The decoder's view: every point is a word of this member, and its word
    // alone gives back the weights the loop kept.
    let mut out = [0.0f64; B];
    for i in 0..d_out {
        for p in 0..row_blocks {
            let fields = enc
                .fields_of(&codes[i * row_blocks + p].point)
                .ok_or_else(|| anyhow::anyhow!("row {i}, block {p}: the point has no {}-bit word", enc.bits()))?;
            let word = enc.join(&fields);
            anyhow::ensure!(word >> enc.bits() == 0, "row {i}, block {p}: the word is too wide");
            reconstruct_scaled_point(&enc.decode(&enc.split(word)), constant, row_scales[i], &mut out);
            let at = i * d_in + p * B;
            // `==` and not the bits: a row of scale zero keeps the sign of its zeros.
            anyhow::ensure!(
                weights.w[at..at + B] == out,
                "row {i}, block {p}: the loop's weights differ from the decode of their word"
            );
        }
    }
    if let Some(q) = &f.rotation {
        q.unrotate_weight_rows(&mut weights.w, d_out);
    }
    Ok(Encoded {
        recon: weights.w.iter().map(|v| *v as f32).collect(),
        row_scales,
        centroids: vec![constant],
        codes,
        tail,
    })
}

/// The field's scalar GPTQ for one matrix
/// ([`llvq_quant::gptq::quantize_layer_field_scalar`]), in the basis of `f`:
/// the weight rows are rotated and un-rotated by the same calls as every
/// other codebook here, against the factor of the same rotated Hessian.
/// Every column is coded (a short last group is its own group), so there is
/// no tail; no row scale, no centroid, no code.
pub fn encode_matrix_field_scalar(
    w: &[f32],
    d_out: usize,
    d_in: usize,
    f: &Factored,
    bits: u32,
    group: usize,
    threads: usize,
) -> anyhow::Result<Encoded> {
    anyhow::ensure!(w.len() == d_out * d_in, "W is not {d_out} × {d_in}");
    anyhow::ensure!(f.n == d_in, "factor of width {} for a matrix of width {d_in}", f.n);
    anyhow::ensure!((1..=8).contains(&bits) && group > 0, "bits {bits}, group {group}");
    let flat: Vec<f64> = w.iter().map(|v| *v as f64).collect();
    let mut weights = Weights::new(d_out, d_in, flat);
    if let Some(q) = &f.rotation {
        q.rotate_weight_rows(&mut weights.w, d_out);
    }
    llvq_quant::gptq::quantize_layer_field_scalar(&mut weights, &f.factor, bits, group, threads);
    if let Some(q) = &f.rotation {
        q.unrotate_weight_rows(&mut weights.w, d_out);
    }
    let recon: Vec<f32> = weights.w.iter().map(|v| *v as f32).collect();
    Ok(Encoded {
        recon,
        row_scales: Vec::new(),
        centroids: Vec::new(),
        codes: Vec::new(),
        tail: Vec::new(),
    })
}

/// Steps 3 and 4 for a codebook no block code describes: the loop's
/// non-capturing path. `weights` is already rotated.
fn encode_plain(
    mut weights: Weights,
    d_out: usize,
    d_in: usize,
    f: &Factored,
    s: &Settings,
) -> anyhow::Result<Encoded> {
    let cfg = s.gptq;
    let codebook = s.codebook;
    let make = move || -> Box<dyn BlockQuantizer> {
        match codebook {
            Codebook::ScalarGroup { bits, .. } => Box::new(ScalarGroupwise { block: cfg.block, bits }),
            _ => Box::new(Identity { block: cfg.block }),
        }
    };
    llvq_quant::gptq::quantize_layer_parallel_capturing(&mut weights, &f.factor, None, &make, &cfg, s.threads, None);
    let (row_blocks, tail_w) = (d_in / cfg.block, d_in % cfg.block);
    let mut tail = Vec::with_capacity(d_out * tail_w);
    for i in 0..d_out {
        let at = i * d_in + row_blocks * cfg.block;
        if s.tail_f16 {
            for v in weights.w[at..at + tail_w].iter_mut() {
                *v = f16_round(*v);
            }
        }
        tail.extend_from_slice(&weights.w[at..at + tail_w]);
    }
    if let Some(q) = &f.rotation {
        q.unrotate_weight_rows(&mut weights.w, d_out);
    }
    let recon: Vec<f32> = weights.w.iter().map(|v| *v as f32).collect();
    Ok(Encoded {
        recon,
        row_scales: Vec::new(),
        centroids: Vec::new(),
        codes: Vec::new(),
        tail,
    })
}

/// The nearest f16, round to nearest even, back in f64.
pub fn f16_round(v: f64) -> f64 {
    half::f16::from_f64(v).to_f64()
}

/// `tr(ΔW H ΔWᵀ)` and `tr(W H Wᵀ)` in the natural basis, split by rows over
/// `threads`. `h` is `d_in × d_in`, row-major; any positive scale of `H`
/// cancels in their ratio.
pub fn proxy_traces(
    w: &[f32],
    w_hat: &[f32],
    d_out: usize,
    d_in: usize,
    h: &[f64],
    threads: usize,
) -> (f64, f64) {
    assert_eq!(h.len(), d_in * d_in);
    let threads = threads.max(1).min(d_out);
    let rows_per = d_out.div_ceil(threads);
    let parts: Vec<(f64, f64)> = std::thread::scope(|sc| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                sc.spawn(move || {
                    let (mut num, mut den) = (0.0f64, 0.0f64);
                    let mut d = vec![0.0f64; d_in];
                    let mut x = vec![0.0f64; d_in];
                    for i in t * rows_per..((t + 1) * rows_per).min(d_out) {
                        for k in 0..d_in {
                            x[k] = w[i * d_in + k] as f64;
                            d[k] = w_hat[i * d_in + k] as f64 - x[k];
                        }
                        for a in 0..d_in {
                            let hr = &h[a * d_in..(a + 1) * d_in];
                            let (mut sd, mut sx) = (0.0, 0.0);
                            for b in 0..d_in {
                                sd += hr[b] * d[b];
                                sx += hr[b] * x[b];
                            }
                            num += d[a] * sd;
                            den += x[a] * sx;
                        }
                    }
                    (num, den)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().expect("trace thread")).collect()
    });
    parts.into_iter().fold((0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1))
}
