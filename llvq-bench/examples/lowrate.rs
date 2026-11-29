//! Gaussian rate-distortion of Leech codes under 2 bits a dimension.
//!
//! What it measures: on i.i.d. N(0, 1) blocks of 24 weights, the mean squared
//! error per weight of shape-gain over each Leech shell m = 2..=6 alone, over
//! the balls m <= 3..=6 and m <= 13, and over two binary codes (the 4,096
//! Golay sign patterns, and the 2^24 free signs of a plain binarization), at
//! 0 and 1 gain bit. The direction is the exact angular nearest neighbour of
//! the bench's own search (`precompute13`, every shell searched exhaustively by
//! class); the gain follows the shipped rule of `LeechShapeGain`: Lloyd-Max
//! centroids fitted on the block NORMS of the training blocks, the norm of
//! each evaluation block rounded to the nearest centroid
//! (`shape_gain_mse13_shipped` in `src/lib.rs`).
//!
//! Columns:
//! * `b/dim`: log2(points)/24 + gain bits/24, the ideal rate of the code;
//! * `idx b/dim`: the integer index the artifact writes (`index_bits` for a
//!   ball, the bit length of the point count otherwise) plus the gain bits,
//!   over 24: what a file of this code costs;
//! * `MSE`: shipped gain rule, per weight, on the evaluation blocks;
//! * `Shannon`: 2^(-2R) at the ideal rate;
//! * `ret %`: Shannon retention, -log2(MSE)/2 over the ideal rate;
//! * `free-g`: MSE with the optimal free gain g = t (a bound, not a code).
//!
//! Run: `cargo run --release -p llvq-bench --example lowrate -- [n_train] [n_eval]`
//! (defaults 1000 and 4000; the evaluation blocks follow the training blocks
//! in one SplitMix64 stream, seed 0x64A4_2026).

use llvq_bench::{gauss_block, lloyd_max, nearest_centroid, precompute13, t_single};
use llvq_core::golay::Golay;
use llvq_core::{SplitMix64, DIM};
use llvq_search::classes::{enumerate_classes, MAX_SHELL};
use llvq_search::shapegain::index_bits;
use llvq_search::Searcher;

const SEED: u64 = 0x64A4_2026;

/// Shipped rule: the gain rounds the block norm, the error is
/// `|x|^2 - 2 g t + g^2` with `t` the projection on the chosen direction.
fn mse_shipped(xx: &[f64], t: &[f64], c: &[f64]) -> f64 {
    let s: f64 = xx
        .iter()
        .zip(t)
        .map(|(&xx, &t)| {
            let g = c[nearest_centroid(c, xx.sqrt())];
            xx - 2.0 * g * t + g * g
        })
        .sum();
    s / (DIM * xx.len()) as f64
}

/// Optimal free gain: `|x|^2 - t^2`.
fn mse_free(xx: &[f64], t: &[f64]) -> f64 {
    xx.iter().zip(t).map(|(&xx, &t)| xx - t * t).sum::<f64>() / (DIM * xx.len()) as f64
}

/// Bit length of a point count: the width of an integer index over it.
fn bit_length(n: f64) -> u32 {
    let n = n as u128;
    128 - n.leading_zeros()
}

fn main() {
    let a: Vec<usize> = std::env::args()
        .skip(1)
        .map(|v| v.parse().expect("arguments are block counts"))
        .collect();
    let (ntr, nev) = (*a.first().unwrap_or(&1000), *a.get(1).unwrap_or(&4000));
    println!(
        "lowrate: seed {SEED:#x}, {ntr} training blocks, {nev} evaluation blocks (the next ones)"
    );

    let s = Searcher::new();
    let mut rng = SplitMix64::new(SEED);
    let train: Vec<_> = (0..ntr).map(|_| gauss_block(&mut rng)).collect();
    let eval: Vec<_> = (0..nev).map(|_| gauss_block(&mut rng)).collect();
    let (dtr, dev) = (precompute13(&s, &train), precompute13(&s, &eval));
    let ntrn: Vec<f64> = dtr.iter().map(|d| d.norm()).collect();
    let xx: Vec<f64> = dev.iter().map(|d| d.xx).collect();
    let classes = enumerate_classes(MAX_SHELL);
    let card = |m: u32| classes.shell_cardinality(m) as f64;

    println!(
        "{:<36} {:>7} {:>9} {:>8} {:>8} {:>7} {:>8}",
        "code (gain bits)", "b/dim", "idx b/dim", "MSE", "Shannon", "ret %", "free-g"
    );
    let row = |name: &str, n: f64, idx: u32, t: &[f64]| {
        for k in [0u32, 1] {
            let r = (n.log2() + k as f64) / DIM as f64;
            let ri = (idx + k) as f64 / DIM as f64;
            let m = mse_shipped(&xx, t, &lloyd_max(&ntrn, k, 60));
            println!(
                "{:<36} {:>7.4} {:>9.4} {:>8.4} {:>8.4} {:>7.2} {:>8.4}",
                format!("{name} ({k})"),
                r,
                ri,
                m,
                0.25f64.powf(r),
                100.0 * (-(m.log2()) / 2.0) / r,
                mse_free(&xx, t)
            );
        }
    };
    for m in 2..=6u32 {
        let t: Vec<f64> = dev.iter().map(|d| t_single(d, m)).collect();
        let name = if m == 2 {
            "Leech shell 2 alone = ball m <= 2".to_string()
        } else {
            format!("Leech shell {m} alone")
        };
        row(&name, card(m), bit_length(card(m)), &t);
    }
    for top in 3..=6u32 {
        let t: Vec<f64> = dev
            .iter()
            .map(|d| (2..=top).map(|m| t_single(d, m)).fold(f64::MIN, f64::max))
            .collect();
        row(
            &format!("Leech ball m <= {top}"),
            (2..=top).map(card).sum(),
            index_bits(top),
            &t,
        );
    }
    let t13: Vec<f64> = dev.iter().map(|d| d.t()).collect();
    row(
        "Leech ball m <= 13",
        (2..=13).map(card).sum(),
        index_bits(13),
        &t13,
    );

    // Binary codes: every coordinate is +-1/sqrt(24) of the unit direction.
    let g = Golay::new();
    let tg: Vec<f64> = eval
        .iter()
        .map(|x| {
            g.codewords()
                .iter()
                .map(|&c| {
                    (0..DIM)
                        .map(|i| if c >> i & 1 == 1 { -x[i] } else { x[i] })
                        .sum::<f64>()
                })
                .fold(f64::MIN, f64::max)
                / (DIM as f64).sqrt()
        })
        .collect();
    row("Golay sign patterns (4096)", 4096.0, 12, &tg);
    let tb: Vec<f64> = eval
        .iter()
        .map(|x| x.iter().map(|v| v.abs()).sum::<f64>() / (DIM as f64).sqrt())
        .collect();
    row("free signs (2^24), binarization", 2f64.powi(24), 24, &tb);
}
