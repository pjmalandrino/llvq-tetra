//! The attention matrices of Inkling 2 Mini in int8 g64: lever L1 of
//! `docs/mesures/inkling-150-etude-2026-12-11.txt`, measured on the Mac by
//! `docs/mesures/inkling-attn-int8-mac-2026-12-11.txt`.
//!
//! One rule, one implementation. A BF16 weight is narrowed to binary16, then
//! [`crate::embedquant::quantize_affine`] at 8 bits in groups of 64 along the
//! input (the row): per group one f16 scale and one f16 bias, `w = s * q + b`,
//! `q` in `[0, 256)`. [`pack`] gives the codes and the pairs the CUDA kernels
//! read (`kernels/ink_attn_q8.cu`); [`decode`] gives the f32 values through
//! [`llvq_artifact::RawTensor::to_f32`], the decoder the Mac reading used.
//! `Inkling::round_attention_q8` (candle's attention, f32 on the device) and
//! `Inkling::set_attention_q8` (the dense kernels on CUDA) both call these
//! two functions, so the SHA-256 of the decoded values is the same number in
//! both, and the Mac's `d4cb2bf2...` on the native file.
//!
//! The switch. [`set_on`] selects the int8 kernels in every layer that holds
//! both forms (`Q8Mode::Both`, an A/B in one process); a layer that holds
//! only the int8 form (`Q8Mode::On`) always reads it. Process-wide, read at
//! each launch, as `inkling::p1`'s mask.

use std::sync::atomic::{AtomicBool, Ordering};

use llvq_artifact::{QuantData, RawData, RawTensor};

/// The group width along the input, fixed by the Mac reading.
pub const GROUP: usize = 64;

/// What the dense kernels of a layer hold after `Inkling::set_attention_q8`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Q8Mode {
    /// BF16 only, the served path.
    #[default]
    Off,
    /// int8 only: the BF16 buffers are dropped. The candidate served form.
    On,
    /// Both, the int8 read when [`on`] says so: the A/B of one process.
    Both,
}

impl Q8Mode {
    pub fn name(self) -> &'static str {
        match self {
            Q8Mode::Off => "off",
            Q8Mode::On => "on",
            Q8Mode::Both => "both",
        }
    }
}

static ON: AtomicBool = AtomicBool::new(false);

/// Whether a layer holding both forms reads the int8 one.
pub fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

/// Select the int8 form (`true`) or the BF16 one in every layer holding both.
pub fn set_on(v: bool) {
    ON.store(v, Ordering::Relaxed);
}

/// What `AttnDenseWeights::to_q8` reports for one layer, or summed.
#[derive(Debug, Default, Clone, Copy)]
pub struct Q8Stats {
    pub matrices: usize,
    pub weights: usize,
    pub inexact: usize,
    /// Device bytes of the int8 form: codes and pairs.
    pub bytes: usize,
}

/// A matrix `[rows, cols]` in int8 g64.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Q8Pack {
    pub rows: usize,
    pub cols: usize,
    /// One byte a weight, row-major.
    pub codes: Vec<u8>,
    /// One word a group, row-major: the f16 scale in the low half, the f16
    /// bias in the high half.
    pub pairs: Vec<u32>,
    /// BF16 values that binary16 does not hold exactly (rounded on the way).
    pub inexact: usize,
}

impl Q8Pack {
    /// Device bytes: the codes and the pairs.
    pub fn bytes(&self) -> usize {
        self.codes.len() + 4 * self.pairs.len()
    }
}

/// Bits a weight of the int8 g64 form, pairs included: 8 + 32 / 64.
pub const BITS_PER_WEIGHT: f64 = 8.5;

/// The int8 g64 form of `bits`, BF16 row-major `[rows, cols]`. `cols` must be
/// a multiple of [`GROUP`] (the kernels' pair index is `col / 64`, and a row
/// of codes starts on a 16-byte boundary). A value that overflows binary16
/// is refused.
pub fn pack(name: &str, bits: &[u16], rows: usize, cols: usize) -> anyhow::Result<Q8Pack> {
    anyhow::ensure!(bits.len() == rows * cols, "{name}: {} values for [{rows}, {cols}]", bits.len());
    anyhow::ensure!(cols > 0 && cols.is_multiple_of(GROUP), "{name}: {cols} columns, not a multiple of {GROUP}");
    let mut f16s = Vec::with_capacity(bits.len());
    let mut inexact = 0usize;
    for (i, &b) in bits.iter().enumerate() {
        let x = half::bf16::from_bits(b).to_f32();
        let y = half::f16::from_f32(x);
        anyhow::ensure!(y.is_finite(), "{name}: element {i} = {x:e} overflows binary16");
        if y.to_f32() != x {
            inexact += 1;
        }
        f16s.push(y.to_bits());
    }
    let raw = RawTensor { name: name.to_string(), dims: vec![rows, cols], data: RawData::F16(f16s) };
    let q = crate::embedquant::quantize_affine(&raw, 8, GROUP)?;
    let RawData::Quant(QuantData { bits: 8, group: GROUP, packed, scales, biases }) = q.data else {
        anyhow::bail!("{name}: quantize_affine did not return int8 g{GROUP}");
    };
    let pairs = scales.iter().zip(&biases).map(|(&s, &b)| s as u32 | (b as u32) << 16).collect();
    Ok(Q8Pack { rows, cols, codes: packed, pairs, inexact })
}

/// Rows `[r0, r0 + n)` of `p` decoded to f32 by [`RawTensor::to_f32`]:
/// `f16(s) * q + f16(b)`, one rounding each.
pub fn decode_rows(p: &Q8Pack, r0: usize, n: usize) -> Vec<f32> {
    let gpr = p.cols / GROUP;
    let raw = RawTensor {
        name: String::new(),
        dims: vec![n, p.cols],
        data: RawData::Quant(QuantData {
            bits: 8,
            group: GROUP,
            packed: p.codes[r0 * p.cols..(r0 + n) * p.cols].to_vec(),
            scales: p.pairs[r0 * gpr..(r0 + n) * gpr].iter().map(|&w| w as u16).collect(),
            biases: p.pairs[r0 * gpr..(r0 + n) * gpr].iter().map(|&w| (w >> 16) as u16).collect(),
        }),
    };
    raw.to_f32()
}

/// Every row of `p`, decoded.
pub fn decode(p: &Q8Pack) -> Vec<f32> {
    decode_rows(p, 0, p.rows)
}

/// `v` as little-endian bytes, for the digest.
pub fn le_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 * v.len());
    for x in v {
        out.extend_from_slice(&x.to_bits().to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::{bf16, f16};

    fn lcg(s: &mut u64) -> f64 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*s >> 11) as f64) / (1u64 << 53) as f64
    }

    /// BF16 weights with the spread of attention rows, and the corners: a
    /// constant group, zeros, values binary16 rounds, subnormal binary16.
    fn weights(rows: usize, cols: usize, seed: u64) -> Vec<u16> {
        let mut s = seed;
        (0..rows * cols)
            .map(|i| {
                let r = i / cols;
                let u = lcg(&mut s) - 0.5;
                let x = match r % 5 {
                    0 if i % cols < 64 => 0.03125, // a constant group
                    1 => u * 3e-3,                 // a scale subnormal in binary16
                    2 => u * 0.9 + if i % 97 == 0 { 7.0 } else { 0.0 },
                    3 => u * 2e-5,                 // values binary16 rounds
                    _ => u * 0.05,
                };
                bf16::from_f64(x).to_bits()
            })
            .collect()
    }

    /// The rule of `ops/inkling/attn_q8.py` `round_q8`, written again from the
    /// prereg's words, not through `embedquant`: what makes the comparison
    /// able to kill a mutant inside the shared function.
    fn spec(bits: &[u16], rows: usize, cols: usize) -> (Vec<f32>, usize) {
        let mut out = vec![0f32; rows * cols];
        let mut inexact = 0;
        for r in 0..rows {
            for g in 0..cols / 64 {
                let v: Vec<f32> = (0..64)
                    .map(|k| {
                        let w = bf16::from_bits(bits[r * cols + g * 64 + k]).to_f32();
                        let h = f16::from_f32(w).to_f32();
                        if h != w {
                            inexact += 1;
                        }
                        h
                    })
                    .collect();
                let mn = v.iter().copied().fold(f32::INFINITY, f32::min);
                let mx = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let s0 = f16::from_f32((mx - mn) / 255.0).to_f32();
                let graded = s0 > 0.0;
                let s = if graded { s0 } else { 1.0 };
                let b = f16::from_f32(mn).to_f32();
                for k in 0..64 {
                    let x = (v[k] - b) / s;
                    let q = if graded { (if x >= 0.0 { (x + 0.5).floor() } else { (x - 0.5).ceil() }).clamp(0.0, 255.0) } else { 0.0 };
                    out[r * cols + g * 64 + k] = s * q + b;
                }
            }
        }
        (out, inexact)
    }

    #[test]
    fn pack_then_decode_is_the_mac_rule_bit_for_bit() {
        for (rows, cols, seed) in [(10, 2304, 1u64), (7, 3072, 2), (3, 64, 3)] {
            let w = weights(rows, cols, seed);
            let p = pack("t", &w, rows, cols).unwrap();
            assert_eq!(p.codes.len(), rows * cols);
            assert_eq!(p.pairs.len(), rows * cols / 64);
            let (want, inexact) = spec(&w, rows, cols);
            let got = decode(&p);
            let diff = got.iter().zip(&want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            assert_eq!(diff, 0, "[{rows}, {cols}]: {diff} decoded values differ from the rule");
            assert_eq!(p.inexact, inexact);
            // rows decoded alone are the same rows
            let mid = decode_rows(&p, 1, rows - 2);
            assert_eq!(le_bytes(&mid), le_bytes(&got[cols..(rows - 1) * cols]));
        }
    }

    #[test]
    fn the_corners_are_hit() {
        let w = weights(10, 2304, 1);
        let p = pack("t", &w, 10, 2304).unwrap();
        assert!(p.inexact > 0, "no BF16 value rounded by binary16");
        assert!(p.pairs.iter().any(|&w| w as u16 == f16::ONE.to_bits()), "no ungraded group");
        assert!(p.pairs.iter().any(|&w| (w as u16) & 0x7c00 == 0 && w as u16 != 0), "no subnormal scale");
        assert!(p.codes.contains(&255) && p.codes.contains(&0));
    }

    #[test]
    fn refusals() {
        assert!(pack("t", &[0u16; 96], 1, 96).is_err(), "96 columns is not a multiple of 64");
        assert!(pack("t", &[0u16; 64], 2, 64).is_err(), "too few values");
        let big = bf16::from_f32(1e6).to_bits();
        assert!(pack("t", &[big; 64], 1, 64).is_err(), "overflows binary16");
    }

    /// The kernels form a weight as `fma(s, q, b)`, one rounding, where the
    /// reader rounds `s * q` then the sum. The same value when `s * q` is
    /// exact in f32, which holds for every finite binary16 `s` and `q < 256`
    /// (11 bits times 8 bits): checked here for every such pair.
    #[test]
    fn scale_times_code_is_exact_for_every_binary16_scale() {
        for sb in 0u16..0x7c00 {
            let s = f16::from_bits(sb).to_f32();
            for q in 0u32..256 {
                let p = s * q as f32;
                assert_eq!(p as f64, s as f64 * q as f64, "s {sb:#06x} q {q}");
            }
        }
    }

    #[test]
    fn the_switch() {
        set_on(true);
        assert!(on());
        set_on(false);
        assert!(!on());
        assert_eq!(Q8Mode::default(), Q8Mode::Off);
    }
}
