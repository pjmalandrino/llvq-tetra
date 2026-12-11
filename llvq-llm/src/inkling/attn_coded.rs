//! The attention matrices of one layer held on an NVIDIA card as the file set
//! stores them, the host half of `kernels/ink_attn_coded.cu`.
//!
//! `super::attn_dense` holds the seven attention matrices in BF16 and reads
//! them in two launches (`ad_products`, `ad_out`). A file set that codes some
//! of them (`LLVQ_XS`, `LLVQ_XXS`) gives the loader records, which it decodes
//! to BF16 at load (`super::loader`); this module puts the records themselves
//! on the card instead, and the two launches become `adc_products` and
//! `adc_out`, which read every matrix in the form the card holds it:
//!
//!   - a matrix with no record stays in BF16, in the layer's BF16 buffer, read
//!     by the loop of `ad_products` / `ad_out`;
//!   - an int4 g128 record is uploaded as stored (nibble words, f16 scales and
//!     biases) and decoded word by word to the BF16 the loader would have
//!     held, then read by the same loop: the same output, bit for bit
//!     (`tests/inkling_attn_coded_host.rs` proves the lane sums on the host;
//!     `tests/inkling_attn_coded_cuda.rs` compares the launches on a card);
//!   - a Tetra lattice record is transcoded to the served `Tetra48` stream
//!     (`expert_codes::tetra48_transcoder`, the resident experts' transcoder)
//!     with its rotation tables, and read through `tetra48_dot` against the
//!     input rotated in the block. Class B against the BF16 path: the loader's
//!     values are the reconstruction un-rotated in f64 and rounded to BF16,
//!     these are the reconstruction in f32 times the rotated input. On
//!     synthetic records of the real widths the BF16 path is 4.5e-5 of
//!     `Σ|w x|` from the f64 product of the reconstruction on average, this
//!     run 4.9e-9 (*measured* on the host, the same test).
//!
//! A several-row call (a prompt) widens the matrices to f32 for candle as
//! before, to the same values: a BF16 run through `ad_widen`, an int4 run
//! through `adc_widen_q4` (the loader's BF16, widened), a Tetra run from the
//! loader's BF16 decode kept on the host and uploaded for the call. A prompt
//! therefore reads the same weights as today's path; only the one-row decode
//! step reads the codes.
//!
//! Nothing here runs unless the file set holds a record for the layer and the
//! load asked for it ([`super::AttnCodes::Card`]): the BF16 path, its unit and
//! its launches do not move.

#![cfg(ink_glue)]

use candle_core::cuda_backend::cudarc::driver::CudaFunction;
use candle_core::{DType, Device, Result, Shape, Tensor};
use llvq_artifact::{CodeKind, Record};
use llvq_core::DIM;

use super::attn_dense::{
    buf_addr, up_f32, up_u16, Arg, AttnDense, AttnDenseWeights, Buf, CodedMats, DenseParts, Launch, Offsets, Words,
    FIN_TG, MV_TG,
};
use super::layers::AttnMats;

const SRC_CODED: &str = include_str!("../../kernels/ink_attn_coded.cu");
const SRC_ATTN: &str = include_str!("../../kernels/ink_attn.cu");
/// The parts of `llvq-cuda/kernels` the coded unit reads, in composition order.
const BASE: [&str; 6] =
    ["llvq_slot.cuh", "matvec.cu", "llvq_rot.cuh", "llvq_f1rank.cuh", "llvq_f1rank_v3.cuh", "llvq_tetra48.cuh"];
const NAMES: [&str; 3] = ["adc_products", "adc_out", "adc_widen_q4"];
/// Rows a block of the two products: one warp a row.
const NSG: usize = MV_TG / 32;
/// Dynamic shared memory a block takes without the opt-in: a Tetra run
/// stages two vectors of its width in f32, so widths up to 6,144.
const SHARED_DEFAULT: usize = 48 * 1024;
const KIND_BF16: u64 = 0;
const KIND_INT4: u64 = 1;
const KIND_TETRA: u64 = 2;
/// `u64` words of one `AdcSeg` of `ink_attn_coded.cu`.
const SEG_WORDS: usize = 14;

fn msg(e: impl std::fmt::Display) -> candle_core::Error {
    candle_core::Error::msg(format!("attn_coded: {e}"))
}

fn up_u32(device: &Device, v: &[u32]) -> Result<Buf> {
    let Device::Cuda(dev) = device else { candle_core::bail!("attn_coded wants a CUDA device") };
    Ok(Buf::U32(dev.cuda_stream().clone_htod(v).map_err(msg)?))
}

fn up_u64(device: &Device, v: &[u64]) -> Result<Buf> {
    let Device::Cuda(dev) = device else { candle_core::bail!("attn_coded wants a CUDA device") };
    Ok(Buf::U64(dev.cuda_stream().clone_htod(v).map_err(msg)?))
}

/// The unit of `ink_attn_coded.cu` and the Tetra constant tables it reads.
pub struct CodedKernels {
    products: CudaFunction,
    out: CudaFunction,
    widen_q4: CudaFunction,
    /// `rows`, `prefixes`, `branches`, `suffixes`, `invnorm` of the served
    /// Tetra decode (`crate::fused::tetra48_tables`), uploaded once.
    tabs: [Buf; 5],
    _module: llvq_cuda::gpu::Cuda,
}

impl CodedKernels {
    /// Compile the unit on the device's stream (`TILE_BLOCKS` only sizes
    /// `matvec.cu`'s kernels, which this unit carries and never launches).
    pub fn new(device: &Device) -> Result<Self> {
        let Device::Cuda(dev) = device else { candle_core::bail!("the coded attention kernels want a CUDA device") };
        let base = llvq_cuda::load_sources_many(&BASE).map_err(msg)?;
        let (q4, _) = crate::fused::load_int4_sources().map_err(msg)?;
        let defines = format!("#define TILE_BLOCKS 128u\n#define MV_TG {MV_TG}u\n#define FIN_TG {FIN_TG}u\n");
        let parts: Vec<&str> = std::iter::once(defines.as_str())
            .chain(base.parts.iter().map(String::as_str))
            .chain([q4.as_str(), SRC_ATTN, SRC_CODED])
            .collect();
        let src = llvq_cuda::gpu::KernelSource::new(&parts);
        println!("NVRTC coded attn unit: {} bytes, sha256 {}", src.text.len(), src.sha256);
        let module = llvq_cuda::gpu::Cuda::on_stream(dev.cuda_stream(), &src).map_err(msg)?;
        let mut f = NAMES.iter().map(|n| module.func(n).map_err(msg)).collect::<Result<Vec<_>>>()?.into_iter();
        let mut next = || f.next().expect("three functions");
        let tb = crate::fused::tetra48_tables(&llvq_search::tetra::Tetra::new());
        let tabs = [
            up_u32(device, &tb.rows)?,
            up_u32(device, &tb.prefixes)?,
            up_u16(device, &tb.branches)?,
            up_u32(device, &tb.suffixes)?,
            up_f32(device, &tb.invnorm)?,
        ];
        Ok(Self { products: next(), out: next(), widen_q4: next(), tabs, _module: module })
    }

    fn tab_args(&self) -> impl Iterator<Item = Arg<'_>> {
        self.tabs.iter().map(|b| Arg::Owned(b, false))
    }
}

/// How the card holds one run of rows.
enum Form {
    /// In the layer's BF16 buffer (`rows`, or `wo`), from row `first`.
    Bf16 { first: usize },
    /// An int4 g128 record as stored.
    Int4 { w: Buf, scales: Buf, biases: Buf },
    /// A Tetra record as the `Tetra48` stream, its rotation, and the loader's
    /// BF16 decode on the host for a several-row call.
    Tetra {
        w: Buf,
        stride: u32,
        rscale: Buf,
        gscale: Buf,
        signbits: Buf,
        small: Buf,
        m: u32,
        k: u32,
        inv: f32,
        host: Tensor,
    },
}

/// One run of rows of a launch: a matrix, or a convolution's `weight_proj`.
struct Run {
    name: &'static str,
    /// First row in the launch's numbering (`Offsets`).
    row0: usize,
    rows: usize,
    cols: usize,
    /// 0 query, 1 key, 2 value input (`adc_products`).
    input: u64,
    /// One of the seven attention matrices (not a `weight_proj`).
    matrix: bool,
    form: Form,
    /// Device bytes a visit reads of this run.
    bytes: usize,
}

/// A layer's attention as the card holds it when some matrices are records:
/// the runs of the two launches and their tables of device addresses.
pub struct CodedAttn {
    prod: Vec<Run>,
    out: Run,
    /// The `AdcSeg` tables. They hold the device addresses of buffers owned
    /// by the runs above and by the layer's BF16 buffers, which live as long
    /// as this struct inside its `AttnDenseWeights` and are never replaced.
    prod_table: Buf,
    out_table: Buf,
    prod_shared: u32,
    out_shared: u32,
}

/// The form of a run that a record replaces, checked against the run's shape
/// and against what the kernel reads. `host` is the loader's BF16 decode of
/// the same record.
fn coded_form(device: &Device, name: &str, r: &Record, rows: usize, cols: usize, host: &Tensor) -> Result<(Form, usize)> {
    let (ro, co) = r.dims();
    if (ro, co) != (rows, cols) {
        candle_core::bail!("attn_coded: {name}: the record is {ro}x{co}, the layer reads {rows}x{cols}");
    }
    match r {
        Record::Int4(q) => {
            if q.bits != 4 || q.group != 128 || !cols.is_multiple_of(128) {
                candle_core::bail!(
                    "attn_coded: {name}: int4 of {} bits in groups of {} over {cols} columns; the kernel reads 4 bits in groups of 128",
                    q.bits,
                    q.group
                );
            }
            let groups = rows * cols / 128;
            if q.packed.len() != rows * cols / 2 || q.scales.len() != groups || q.biases.len() != groups {
                candle_core::bail!("attn_coded: {name}: {} packed bytes and {} scales for {rows}x{cols}", q.packed.len(), q.scales.len());
            }
            let words: Vec<u32> =
                q.packed.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let bytes = q.packed.len() + 2 * (q.scales.len() + q.biases.len());
            let form =
                Form::Int4 { w: up_u32(device, &words)?, scales: up_u16(device, &q.scales)?, biases: up_u16(device, &q.biases)? };
            Ok((form, bytes))
        }
        Record::Lattice(m) => {
            if m.kind != CodeKind::Tetra {
                candle_core::bail!("attn_coded: {name}: a {:?} record; the kernel reads Tetra", m.kind);
            }
            if !cols.is_multiple_of(DIM) || !m.tail.is_empty() {
                candle_core::bail!("attn_coded: {name}: {cols} columns leave a tail; the kernel reads whole blocks only");
            }
            if m.centroids.len() != 2 {
                candle_core::bail!("attn_coded: {name}: {} gain centroids, the kernel reads one gain bit", m.centroids.len());
            }
            if 2 * cols * 4 > SHARED_DEFAULT {
                candle_core::bail!("attn_coded: {name}: a width of {cols} does not stage in {SHARED_DEFAULT} bytes of shared memory");
            }
            let Some(seed) = m.rotation_seed else {
                candle_core::bail!("attn_coded: {name}: a lattice record without a rotation; the kernel rotates the input");
            };
            if host.dtype() != DType::BF16 || host.dims() != [rows, cols] {
                candle_core::bail!("attn_coded: {name}: the loader's decode is {:?} {:?}, want BF16 [{rows}, {cols}]", host.dtype(), host.dims());
            }
            let tr = super::expert_codes::tetra48_transcoder().map_err(msg)?;
            let (stream, payload) = tr.stream(&m.indices, &m.gains, rows, cols / DIM).map_err(|e| msg(format!("{name}: {e}")))?;
            let crate::fused::HostStream::Tetra48 { words, stride_u32 } = stream else {
                candle_core::bail!("attn_coded: {name}: the transcoder did not give a Tetra48 stream");
            };
            let rot = crate::fused::RotationTables::build(cols, seed).map_err(|e| msg(format!("{name}: {e}")))?;
            let rscale: Vec<f32> = m.row_scales.iter().map(|&v| v as f32).collect();
            let gscale = [m.centroids[0] as f32, m.centroids[1] as f32];
            let bytes = payload as usize + 4 * rscale.len() + 8 + 4 * (rot.signbits.len() + rot.small.len());
            let form = Form::Tetra {
                w: up_u32(device, &words)?,
                stride: stride_u32,
                rscale: up_f32(device, &rscale)?,
                gscale: up_f32(device, &gscale)?,
                signbits: up_u32(device, &rot.signbits)?,
                small: up_f32(device, &rot.small)?,
                m: rot.m as u32,
                k: rot.k as u32,
                inv: rot.inv,
                host: host.clone(),
            };
            Ok((form, bytes))
        }
    }
}

/// The `AdcSeg` table of `runs`; `bf16` is the buffer their BF16 runs live in.
fn table(device: &Device, runs: &[&Run], bf16: &Buf) -> Result<Buf> {
    let Device::Cuda(dev) = device else { candle_core::bail!("attn_coded wants a CUDA device") };
    let stream = dev.cuda_stream();
    let a = |b: &Buf| buf_addr(b, &stream);
    let mut t: Vec<u64> = Vec::with_capacity(SEG_WORDS * runs.len());
    for r in runs {
        if !r.row0.is_multiple_of(NSG) || !r.rows.is_multiple_of(NSG) {
            candle_core::bail!(
                "attn_coded: {}: rows {}..{}; a run must start and end on a block of {NSG} rows",
                r.name,
                r.row0,
                r.row0 + r.rows
            );
        }
        // row0, kind, input, stride, m, k, inv bits, then the seven pointers, in `AdcSeg` order.
        let words: [u64; SEG_WORDS] = match &r.form {
            Form::Bf16 { first } => {
                let w = a(bf16) + (2 * first * r.cols) as u64;
                [r.row0 as u64, KIND_BF16, r.input, 0, 0, 0, 0, w, 0, 0, 0, 0, 0, 0]
            }
            Form::Int4 { w, scales, biases } => {
                [r.row0 as u64, KIND_INT4, r.input, 0, 0, 0, 0, a(w), a(scales), a(biases), 0, 0, 0, 0]
            }
            Form::Tetra { w, stride, rscale, gscale, signbits, small, m, k, inv, .. } => [
                r.row0 as u64,
                KIND_TETRA,
                r.input,
                *stride as u64,
                *m as u64,
                *k as u64,
                inv.to_bits() as u64,
                a(w),
                0,
                0,
                a(rscale),
                a(gscale),
                a(signbits),
                a(small),
            ],
        };
        t.extend_from_slice(&words);
    }
    up_u64(device, &t)
}

/// Shared bytes a launch over `runs` of width `n` asks for.
fn shared(runs: &[&Run], n: usize) -> u32 {
    if runs.iter().any(|r| matches!(r.form, Form::Tetra { .. })) {
        (2 * n * 4) as u32
    } else {
        0
    }
}

impl CodedAttn {
    /// The runs of one layer. `rows` and `wo` are the layer's BF16 buffers as
    /// `AttnDenseWeights` uploaded them: the BF16 matrices in launch-1 order
    /// with the coded ones left out, and `wo` unless it is coded.
    pub(super) fn build(
        device: &Device,
        kernels: &AttnDense,
        w: &DenseParts,
        c: &CodedMats,
        lay: &Offsets,
        (rows, wo): (&Buf, &Buf),
    ) -> Result<Self> {
        let hidden = w.wq.dim(1)?;
        // Compiled now, so that a unit NVRTC refuses fails the load and not the first token.
        kernels.coded_kernels()?;
        let (nh, hd) = (w.heads, w.head_dim);
        let din = nh * hd;
        let ckv = w.kv_heads * hd;
        let np = lay.off_v - lay.off_pk;
        let dr = lay.off_s - lay.off_r;
        type Spec<'a> = (&'static str, usize, usize, u64, bool, Option<&'a Record>, Option<&'a Tensor>);
        let spec: [Spec; 8] = [
            ("wq_du", lay.off_r - din, din, 0, true, c.wq, Some(w.wq)),
            ("wr_du", lay.off_r, dr, 0, true, c.wr, Some(w.wr)),
            ("attn_sink_proj", lay.off_s, nh, 0, true, None, None),
            ("gate_attn", lay.off_g, din, 0, true, c.gate, Some(w.gate)),
            ("wk_dv", lay.off_k, ckv, 1, true, c.wk, Some(w.wk)),
            ("k weight_proj", lay.off_pk, np, 1, false, None, None),
            ("wv_dv", lay.off_v, ckv, 2, true, c.wv, Some(w.wv)),
            ("v weight_proj", lay.off_pv, np, 2, false, None, None),
        ];
        let mut first = 0;
        let mut prod = Vec::with_capacity(spec.len());
        for (name, row0, n, input, matrix, rec, host) in spec {
            if n == 0 {
                continue;
            }
            let (form, bytes) = match (rec, host) {
                (Some(r), Some(t)) => coded_form(device, name, r, n, hidden, t)?,
                (Some(_), None) => candle_core::bail!("attn_coded: {name} has no record form"),
                (None, _) => {
                    let f = Form::Bf16 { first };
                    first += n;
                    (f, 2 * n * hidden)
                }
            };
            prod.push(Run { name, row0, rows: n, cols: hidden, input, matrix, form, bytes });
        }
        if prod.last().map(|r| r.row0 + r.rows) != Some(lay.rows) {
            candle_core::bail!("attn_coded: the runs end at row {:?}, launch 1 has {}", prod.last().map(|r| r.row0 + r.rows), lay.rows);
        }
        let (form, bytes) = match c.wo {
            Some(r) => coded_form(device, "wo_ud", r, hidden, din, w.wo)?,
            None => (Form::Bf16 { first: 0 }, 2 * hidden * din),
        };
        let out = Run { name: "wo_ud", row0: 0, rows: hidden, cols: din, input: 0, matrix: true, form, bytes };
        let prod_refs: Vec<&Run> = prod.iter().collect();
        let prod_table = table(device, &prod_refs, rows)?;
        let out_table = table(device, &[&out], wo)?;
        let prod_shared = shared(&prod_refs, hidden);
        let out_shared = shared(&[&out], din);
        Ok(Self { prod, out, prod_table, out_table, prod_shared, out_shared })
    }

    fn runs(&self) -> impl Iterator<Item = &Run> {
        self.prod.iter().chain(std::iter::once(&self.out))
    }

    /// Weight bytes a visit reads of the runs (the BF16 ones included).
    pub(super) fn bytes_read(&self, _hidden: usize) -> usize {
        self.runs().map(|r| r.bytes).sum()
    }

    /// Bytes the card holds for the seven matrices.
    pub(super) fn matrix_bytes(&self, _hidden: usize) -> usize {
        self.runs().filter(|r| r.matrix).map(|r| r.bytes).sum()
    }

    /// Launch 1 over the runs: `[rows]` products, as `ad_products` lays them out.
    pub(super) fn products(
        &self,
        k: &CodedKernels,
        xq: &Tensor,
        xk: &Tensor,
        xv: &Tensor,
        h: usize,
        rows: usize,
    ) -> Result<Tensor> {
        let mut args = vec![Arg::Primary, Arg::Tensor(xk, h), Arg::Tensor(xv, h), Arg::Owned(&self.prod_table, false)];
        args.extend(k.tab_args());
        args.extend([Arg::Out, Arg::Bytes(Words::default().u(h).u(rows).u(self.prod.len()))]);
        let op = Launch {
            name: "attn-coded-products",
            pipe: &k.products,
            args,
            out_elems: rows,
            out_shape: Shape::from(rows),
            grid: (rows / NSG, MV_TG),
            shared: self.prod_shared,
        };
        xq.apply_op1_no_bwd(&op)
    }

    /// `(a * gate) @ wo.T` over the run of `wo`, `[1, hidden]`.
    pub(super) fn out(&self, k: &CodedKernels, a: &Tensor, gate: &Tensor, din: usize, hidden: usize) -> Result<Tensor> {
        let mut args = vec![Arg::Primary, Arg::Tensor(gate, din), Arg::Owned(&self.out_table, false)];
        args.extend(k.tab_args());
        args.extend([Arg::Out, Arg::Bytes(Words::default().u(din).u(hidden).u(1))]);
        let op = Launch {
            name: "attn-coded-out",
            pipe: &k.out,
            args,
            out_elems: hidden,
            out_shape: Shape::from((1, hidden)),
            grid: (hidden / NSG, MV_TG),
            shared: self.out_shared,
        };
        a.apply_op1_no_bwd(&op)
    }

    /// The seven matrices in f32 for a several-row call, each the value the
    /// BF16 path widens: see the module header.
    pub(super) fn widen(&self, kernels: &AttnDense, w: &AttnDenseWeights, dev: &Device) -> Result<AttnMats> {
        let like = Tensor::zeros(1, DType::F32, dev)?;
        let k = kernels.coded_kernels()?;
        let one = |name: &str| -> Result<Tensor> {
            let r = self.runs().find(|r| r.name == name).ok_or_else(|| msg(format!("no run {name}")))?;
            let n = r.rows * r.cols;
            let shape = Shape::from((r.rows, r.cols));
            match &r.form {
                Form::Bf16 { first } => {
                    let buf = if name == "wo_ud" { &w.wo } else { &w.rows };
                    let op = Launch {
                        name: "attn-dense-widen",
                        pipe: kernels.widen_pipe(),
                        args: vec![Arg::Owned(buf, false), Arg::Out, Arg::Bytes(Words::default().u(first * r.cols).u(n))],
                        out_elems: n,
                        out_shape: shape,
                        grid: (n.div_ceil(256), 256),
                        shared: 0,
                    };
                    like.apply_op1_no_bwd(&op)
                }
                Form::Int4 { w: q, scales, biases } => {
                    let op = Launch {
                        name: "attn-coded-widen-q4",
                        pipe: &k.widen_q4,
                        args: vec![
                            Arg::Owned(q, false),
                            Arg::Owned(scales, false),
                            Arg::Owned(biases, false),
                            Arg::Out,
                            Arg::Bytes(Words::default().u(r.cols).u(n)),
                        ],
                        out_elems: n,
                        out_shape: shape,
                        grid: (n.div_ceil(256), 256),
                        shared: 0,
                    };
                    like.apply_op1_no_bwd(&op)
                }
                Form::Tetra { host, .. } => host.to_device(dev)?.to_dtype(DType::F32),
            }
        };
        Ok(AttnMats {
            wq: one("wq_du")?,
            wr: one("wr_du")?,
            sink: one("attn_sink_proj")?,
            gate: one("gate_attn")?,
            wk: one("wk_dv")?,
            wv: one("wv_dv")?,
            wo: one("wo_ud")?,
        })
    }
}
