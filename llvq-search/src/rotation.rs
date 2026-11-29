//! Incoherence processing: an orthogonal rotation applied before quantizing.
//!
//! Lattice quantizers assume their input looks roughly isotropic. Real weight
//! rows do not — they carry outlier channels that a 24-dimensional codebook
//! spends most of its resolution on. Rotating the input basis by a random
//! orthogonal `Q` spreads those outliers across coordinates, which is what
//! QuIP#, QuaRot and the LLVQ paper all mean by *incoherence processing*.
//!
//! ## Why this costs nothing at measurement time
//!
//! For `y = W x`, inserting `QᵀQ = I` gives `y = (W Qᵀ)(Q x)`. Quantizing in
//! the rotated basis and rotating **back** yields a drop-in replacement:
//!
//! ```text
//! W' = W Qᵀ        H' = Q H Qᵀ        Ŵ = quantize(W', H') · Q
//! ```
//!
//! `Ŵ` plugs straight into the unmodified model, so the quality effect of the
//! rotation is measurable without touching the runtime. A real deployment is
//! different: it would store the rotated indices and apply `Q` to the
//! activations online, which is the latency the paper's Appendix I is trying
//! to avoid. What we measure here is the quality ceiling of that transform.
//!
//! ## Construction
//!
//! `Q = (Q_odd ⊗ H_m) D` with `n = k·m`, `m` the largest power of two dividing
//! `n`, `D` a random sign flip, and `H_m` the Walsh–Hadamard transform scaled
//! to be orthogonal. The paper's models are not all power-of-two wide
//! (Qwen3-0.6B: 1024 and 2048 are, 3072 = 3·1024 is not), and a Kronecker
//! factor handles the odd part for any width. `Q_odd` is a small dense
//! orthogonal matrix from Gram–Schmidt; the scaled Walsh–Hadamard transform
//! is symmetric and its own inverse, which keeps the transpose cheap.

use llvq_core::SplitMix64;

/// A fixed random orthogonal transform of `R^n`.
pub struct Rotation {
    n: usize,
    /// Power-of-two factor, handled by the fast transform.
    m: usize,
    /// Odd factor, handled by a dense `k × k` block.
    k: usize,
    signs: Vec<f64>,
    /// `k × k`, row-major, orthogonal.
    small: Vec<f64>,
}

impl Rotation {
    /// Build the rotation for dimension `n`, deterministically from `seed`.
    pub fn new(n: usize, seed: u64) -> Self {
        assert!(n > 0, "dimension must be positive");
        let m = 1usize << n.trailing_zeros();
        let k = n / m;
        let mut rng = SplitMix64::new(seed);
        let signs: Vec<f64> = (0..n)
            .map(|_| if rng.next_gaussian() < 0.0 { -1.0 } else { 1.0 })
            .collect();
        let small = orthonormal(k, &mut rng);
        Self {
            n,
            m,
            k,
            signs,
            small,
        }
    }

    pub fn dim(&self) -> usize {
        self.n
    }

    /// Power-of-two factor — the width of one Walsh–Hadamard group.
    pub fn pow2(&self) -> usize {
        self.m
    }

    /// Odd factor — the side of the dense block, and the number of groups.
    pub fn odd(&self) -> usize {
        self.k
    }

    /// The `±1` diagonal, in coordinate order.
    ///
    /// Exposed for the GPU port: a kernel cannot rebuild these from the seed,
    /// since that would mean porting `SplitMix64` and Gram–Schmidt as well.
    /// The host builds the rotation and hands the kernel its three tables.
    pub fn signs(&self) -> &[f64] {
        &self.signs
    }

    /// `Q_odd`, `k × k` row-major.
    pub fn small(&self) -> &[f64] {
        &self.small
    }

    /// `v ← Q v`.
    pub fn apply(&self, v: &mut [f64]) {
        assert_eq!(v.len(), self.n);
        for (x, s) in v.iter_mut().zip(self.signs.iter()) {
            *x *= s;
        }
        for g in 0..self.k {
            wht(&mut v[g * self.m..(g + 1) * self.m]);
        }
        self.mix(v, false);
    }

    /// `v ← Qᵀ v`.
    pub fn apply_transpose(&self, v: &mut [f64]) {
        assert_eq!(v.len(), self.n);
        self.mix(v, true);
        for g in 0..self.k {
            wht(&mut v[g * self.m..(g + 1) * self.m]);
        }
        for (x, s) in v.iter_mut().zip(self.signs.iter()) {
            *x *= s;
        }
    }

    /// Apply `Q_odd` (or its transpose) across the `k` groups, for each of the
    /// `m` positions within a group.
    fn mix(&self, v: &mut [f64], transpose: bool) {
        if self.k == 1 {
            return;
        }
        let mut col = vec![0.0f64; self.k];
        for j in 0..self.m {
            for (g, c) in col.iter_mut().enumerate() {
                *c = v[g * self.m + j];
            }
            for g in 0..self.k {
                let mut acc = 0.0;
                for (t, c) in col.iter().enumerate() {
                    // Row-major `small`: Q[g][t], or Qᵀ[g][t] = Q[t][g].
                    let q = if transpose {
                        self.small[t * self.k + g]
                    } else {
                        self.small[g * self.k + t]
                    };
                    acc += q * c;
                }
                v[g * self.m + j] = acc;
            }
        }
    }

    /// `W ← W Qᵀ` for a `d_out × n` row-major matrix — i.e. `Q` applied to
    /// every row read as a column vector.
    pub fn rotate_weight_rows(&self, w: &mut [f64], d_out: usize) {
        assert_eq!(w.len(), d_out * self.n);
        for i in 0..d_out {
            self.apply(&mut w[i * self.n..(i + 1) * self.n]);
        }
    }

    /// The inverse of [`Self::rotate_weight_rows`]: `W ← W Q`.
    pub fn unrotate_weight_rows(&self, w: &mut [f64], d_out: usize) {
        assert_eq!(w.len(), d_out * self.n);
        for i in 0..d_out {
            self.apply_transpose(&mut w[i * self.n..(i + 1) * self.n]);
        }
    }

    /// `H ← Q H Qᵀ` for a symmetric `n × n` row-major matrix, on every core
    /// the machine reports.
    ///
    /// A caller that sizes its own pool (the encoder honours `LLVQ_THREADS`)
    /// should call [`Self::rotate_hessian_threads`] with that count instead,
    /// so a run capped on a shared machine stays capped here too.
    pub fn rotate_hessian(&self, h: &mut [f64]) {
        let threads = std::thread::available_parallelism().map_or(1, |t| t.get());
        self.rotate_hessian_threads(h, threads);
    }

    /// `H ← Q H Qᵀ` on `threads` threads, bit for bit the serial result.
    ///
    /// Two passes of the fast transform (rows, then columns) rather than two
    /// dense products: `O(n² log n)` instead of `O(n³)`, which matters when
    /// `n = 9728` and this runs once per activation per block.
    ///
    /// Every row, then every column, goes through [`Self::apply`] exactly as
    /// in the serial loop, so each output entry sees the same floating-point
    /// operations in the same order; threads only share out rows and columns,
    /// which never interact within a pass. The thread count therefore cannot
    /// move a bit, which `parallel_rotate_hessian_is_bit_identical` holds.
    ///
    /// The column pass gathers a block of `COL_BLOCK` adjacent columns per
    /// thread into contiguous scratch (contiguous reads of each row, instead
    /// of one strided read per entry), transforms them, then scatters the
    /// batch back with the rows split over the threads. Scratch is
    /// `threads × COL_BLOCK × n` floats, 20 MB at four threads and `n = 9728`.
    pub fn rotate_hessian_threads(&self, h: &mut [f64], threads: usize) {
        let n = self.n;
        assert_eq!(h.len(), n * n);
        let threads = threads.clamp(1, n);
        let rows_per = n.div_ceil(threads);

        // Pass 1: H Qᵀ, one row at a time.
        std::thread::scope(|sc| {
            for chunk in h.chunks_mut(rows_per * n) {
                sc.spawn(move || {
                    for row in chunk.chunks_mut(n) {
                        self.apply(row);
                    }
                });
            }
        });

        // Pass 2: Q (H Qᵀ), one column at a time, `threads × COL_BLOCK`
        // columns per batch.
        let batch = threads * COL_BLOCK;
        let mut scratch = vec![0.0f64; batch.min(n) * n];
        let mut j0 = 0;
        while j0 < n {
            let width = batch.min(n - j0);
            // Column `j0 + c` lands at `scratch[c * n..(c + 1) * n]`.
            let cols = &mut scratch[..width * n];
            let src: &[f64] = h;
            std::thread::scope(|sc| {
                for (t, block) in cols.chunks_mut(COL_BLOCK * n).enumerate() {
                    let c0 = j0 + t * COL_BLOCK;
                    sc.spawn(move || {
                        let w = block.len() / n;
                        for i in 0..n {
                            let row = &src[i * n + c0..i * n + c0 + w];
                            for (c, &x) in row.iter().enumerate() {
                                block[c * n + i] = x;
                            }
                        }
                        for col in block.chunks_mut(n) {
                            self.apply(col);
                        }
                    });
                }
            });
            let cols: &[f64] = cols;
            std::thread::scope(|sc| {
                for (r, chunk) in h.chunks_mut(rows_per * n).enumerate() {
                    let i0 = r * rows_per;
                    sc.spawn(move || {
                        for (di, row) in chunk.chunks_mut(n).enumerate() {
                            let dst = &mut row[j0..j0 + width];
                            for (c, d) in dst.iter_mut().enumerate() {
                                *d = cols[c * n + i0 + di];
                            }
                        }
                    });
                }
            });
            j0 += width;
        }
    }

    /// The serial transform every thread count must reproduce bit for bit:
    /// the loop `rotate_hessian` ran before it was parallel, kept verbatim
    /// as the reference of `parallel_rotate_hessian_is_bit_identical`.
    #[cfg(test)]
    fn rotate_hessian_serial(&self, h: &mut [f64]) {
        assert_eq!(h.len(), self.n * self.n);
        for i in 0..self.n {
            self.apply(&mut h[i * self.n..(i + 1) * self.n]);
        }
        // Now apply Q to the columns, i.e. Q (H Qᵀ).
        let mut col = vec![0.0f64; self.n];
        for j in 0..self.n {
            for (i, c) in col.iter_mut().enumerate() {
                *c = h[i * self.n + j];
            }
            self.apply(&mut col);
            for (i, c) in col.iter().enumerate() {
                h[i * self.n + j] = *c;
            }
        }
    }
}

/// Adjacent columns one thread gathers per batch in the column pass of
/// [`Rotation::rotate_hessian_threads`]: 32 floats are four cache lines of
/// each row, read contiguously.
const COL_BLOCK: usize = 32;

/// In-place Walsh–Hadamard transform, scaled to be orthogonal.
///
/// The scaled transform is symmetric and involutive, so the same routine
/// serves for `H` and `Hᵀ = H⁻¹`.
fn wht(v: &mut [f64]) {
    let n = v.len();
    debug_assert!(n.is_power_of_two());
    let mut len = 1;
    while len < n {
        let mut i = 0;
        while i < n {
            for j in i..i + len {
                let (a, b) = (v[j], v[j + len]);
                v[j] = a + b;
                v[j + len] = a - b;
            }
            i += len << 1;
        }
        len <<= 1;
    }
    let s = 1.0 / (n as f64).sqrt();
    for x in v.iter_mut() {
        *x *= s;
    }
}

/// A `k × k` orthonormal matrix by Gram–Schmidt on Gaussian columns.
fn orthonormal(k: usize, rng: &mut SplitMix64) -> Vec<f64> {
    let mut q = vec![0.0f64; k * k];
    for i in 0..k {
        let mut row: Vec<f64> = (0..k).map(|_| rng.next_gaussian()).collect();
        for p in 0..i {
            let prev = &q[p * k..(p + 1) * k];
            let d: f64 = row.iter().zip(prev).map(|(a, b)| a * b).sum();
            for (r, b) in row.iter_mut().zip(prev) {
                *r -= d * b;
            }
        }
        let nrm = row.iter().map(|a| a * a).sum::<f64>().sqrt();
        assert!(nrm > 1e-9, "degenerate Gram–Schmidt; retry with another seed");
        for (slot, r) in q[i * k..(i + 1) * k].iter_mut().zip(row.iter()) {
            *slot = r / nrm;
        }
    }
    q
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Any thread count gives the serial transform's bits, entry for entry.
    ///
    /// The widths cover a pure power of two, odd factors with and without a
    /// power-of-two part, widths that are not a multiple of `COL_BLOCK` or of
    /// a batch, widths smaller than the thread count, and widths spanning
    /// several column batches at every thread count tried.
    #[test]
    fn parallel_rotate_hessian_is_bit_identical() {
        for &n in &[1usize, 2, 3, 5, 12, 24, 31, 33, 64, 97, 100, 224, 225, 300, 384] {
            let rot = Rotation::new(n, 0x0ff1_0000 ^ n as u64);
            let mut rng = SplitMix64::new(n as u64);
            let general: Vec<f64> = (0..n * n).map(|_| rng.next_gaussian()).collect();
            // A symmetric input, as every caller passes, and a general one,
            // so a pass that leaned on symmetry would show.
            let mut symmetric = general.clone();
            for i in 0..n {
                for j in 0..i {
                    symmetric[i * n + j] = symmetric[j * n + i];
                }
            }
            for input in [&symmetric, &general] {
                let mut want = input.clone();
                rot.rotate_hessian_serial(&mut want);
                for threads in [1usize, 2, 3, 4, 7] {
                    let mut got = input.clone();
                    rot.rotate_hessian_threads(&mut got, threads);
                    for (e, (a, b)) in got.iter().zip(&want).enumerate() {
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "n = {n}, {threads} threads: entry ({}, {}) differs",
                            e / n,
                            e % n
                        );
                    }
                }
                let mut got = input.clone();
                rot.rotate_hessian(&mut got);
                assert!(
                    got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()),
                    "n = {n}: the default thread count differs"
                );
            }
        }
    }
}
