//! The production shape-gain quantizer under a shell cap below 12, against the
//! bench, on Gaussian blocks.
//!
//! The campaign under 2 bits a weight runs `LeechShapeGain::with_shell_cap`
//! with caps 2, 3, 4 and 6, which no model encode has used before. This file
//! locks three things the campaign relies on, per cap:
//!
//! 1. every point the quantizer picks lies in the Leech lattice on a shell
//!    `2 <= m <= cap`, and its gain rank fits the gain width;
//! 2. `reconstruct(last_code)` rebuilds bit for bit what `quantize` returned,
//!    which is what an artifact decoder runs;
//! 3. the block error equals the bench's shipped-rule error for the same
//!    block (gain rounding the block norm, direction the angular optimum of
//!    the per-shell search `precompute13`, restricted to shells `<= cap`),
//!    and the mean squared error per weight agrees with the reference figure
//!    of `examples/lowrate.rs` within sampling noise.
//!
//! The two sides share no search code: production runs the pruned global
//! search `BallSearcher::nearest_angular` under `set_shell_cap`, the bench
//! the twelve independent per-shell searches of `shell_bests`.
//!
//! The tolerance on the mean. The reference figures were measured on 2,500
//! or more evaluation blocks of another seed; this test draws its own. The
//! two means are independent estimates of one expectation, so their gap has
//! standard deviation `sqrt(s^2/n_test + s^2/n_ref)`, with `s` the standard
//! deviation of the per-block error per weight measured here and `n_ref`
//! taken as 2,500 (the smaller count, so the larger interval). A gap above
//! four of those is a disagreement, not noise: under a normal law it happens
//! once in about 16,000 draws.

use llvq_bench::{gauss_block, nearest_centroid, precompute13, t_single};
use llvq_core::{Leech, SplitMix64, DIM};
use llvq_quant::quantizer::{fit_gain_centroids, row_scale, BlockQuantizer, LeechShapeGain};
use llvq_search::Searcher;

const N_TRAIN: usize = 1000;
const N_EVAL: usize = 3000;
const N_REF: f64 = 2500.0;

/// (shell cap, gain bits, MSE per weight of `examples/lowrate.rs`, shipped
/// gain rule, *measured* 2026-11-29)
const ARMS: [(u32, u32, f64); 5] = [
    (2, 0, 0.4563),
    (3, 0, 0.3093),
    (4, 0, 0.2346),
    (6, 0, 0.1634),
    (6, 1, 0.1527),
];

#[test]
#[cfg_attr(debug_assertions, ignore = "ball-13 search on 3,000 blocks, release only")]
fn the_capped_ball_quantizer_is_the_bench_and_stays_under_its_cap() {
    let mut rng = SplitMix64::new(0x10D2_2026_1129);
    let train: Vec<[f64; DIM]> = (0..N_TRAIN).map(|_| gauss_block(&mut rng)).collect();
    let eval: Vec<[f64; DIM]> = (0..N_EVAL).map(|_| gauss_block(&mut rng)).collect();
    let dots = precompute13(&Searcher::new(), &eval);
    let leech = Leech::new();

    // The production fit, on the training blocks laid out as one row: the
    // levels are relative to that row's scale, which then serves every
    // evaluation block (a Gaussian source has no rows of its own).
    let w: Vec<f64> = train.iter().flatten().copied().collect();
    let scale = row_scale(&w);

    for (cap, k, reference) in ARMS {
        let levels = fit_gain_centroids(&w, 1, w.len(), DIM, k, 40);
        assert_eq!(levels.len(), 1 << k);
        let mut q = LeechShapeGain::with_shell_cap(levels.clone(), cap);
        assert_eq!(q.gain_bits(), k);
        q.set_row_scale(scale);

        let mut out = [0.0f64; DIM];
        let mut back = [0.0f64; DIM];
        let mut errs = Vec::with_capacity(N_EVAL);
        let mut shells = [0usize; 14];
        for (i, x) in eval.iter().enumerate() {
            q.quantize(x, &mut out);
            let code = q.last_code().expect("a ball block always has a code");

            let n2: i64 = code.point.iter().map(|&p| i64::from(p) * i64::from(p)).sum();
            assert_eq!(n2 % 16, 0, "cap {cap}, block {i}: norm {n2} is not 16m");
            let m = (n2 / 16) as u32;
            assert!((2..=cap).contains(&m), "cap {cap}, block {i}: point on shell {m}");
            assert!(leech.contains(&code.point), "cap {cap}, block {i}: not a Leech point");
            assert!(code.gain < 1 << k, "cap {cap}, block {i}: gain rank {}", code.gain);
            shells[m as usize] += 1;

            q.reconstruct(&code, scale, &mut back);
            assert!(
                out.iter().zip(&back).all(|(a, b)| a.to_bits() == b.to_bits()),
                "cap {cap}, block {i}: decode(encode(x)) is not what quantize returned"
            );

            let e2: f64 = x.iter().zip(&out).map(|(a, b)| (a - b) * (a - b)).sum();
            let d = &dots[i];
            let t = (2..=cap).map(|m| t_single(d, m)).fold(f64::NEG_INFINITY, f64::max);
            let g = levels[nearest_centroid(&levels, d.norm() / scale)] * scale;
            let bench = d.xx - 2.0 * g * t + g * g;
            assert!(
                (e2 - bench).abs() <= 1e-9 * e2.max(1e-12),
                "cap {cap}, block {i}: production {e2:e}, bench {bench:e}"
            );
            errs.push(e2 / DIM as f64);
        }

        let n = errs.len() as f64;
        let mean = errs.iter().sum::<f64>() / n;
        let var = errs.iter().map(|e| (e - mean) * (e - mean)).sum::<f64>() / (n - 1.0);
        let sd_gap = (var / n + var / N_REF).sqrt();
        eprintln!(
            "cap {cap}, {k} gain bit(s): MSE {mean:.4} (reference {reference:.4}, gap {:+.2} sd), \
             shells {:?}",
            (mean - reference) / sd_gap,
            &shells[2..=cap as usize]
        );
        assert!(
            (mean - reference).abs() <= 4.0 * sd_gap,
            "cap {cap}, {k} gain bit(s): production MSE {mean:.5} against the bench's {reference} \
             (tolerance {:.5})",
            4.0 * sd_gap
        );
    }
}
