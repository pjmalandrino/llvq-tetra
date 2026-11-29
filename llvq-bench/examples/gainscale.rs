//! The gain centroid multiplier of `LLVQ_GAIN_SCALE`, through the production
//! shape-gain quantizer, on synthetic Gaussian rows.
//!
//! What it measures: for each codebook (shell cap, gain bits), a Gaussian
//! matrix of `rows x 24*blocks` weights is quantized block by block with
//! `LeechShapeGain::with_shell_cap`, its levels fitted by `fit_gain_centroids`
//! on that same matrix (40 iterations, as `calib.rs` fits them) and then
//! multiplied by a factor f, exactly as smoke applies `LLVQ_GAIN_SCALE`: the
//! nearest-level choice and the reconstruction both see the multiplied
//! levels. Each row carries its own `row_scale`. The figure is the relative
//! squared error `|W - W_hat|^2 / |W|^2` over the matrix, for f = 0.70..=1.00
//! in steps of 0.02, plus the continuous shrink `beta = sum(g t)/sum(g^2)` the
//! chosen directions would want (g the level magnitude, t the projection of
//! the block on its direction).
//!
//! What it does not model: the GPTQ error feedback (the Hessian is the
//! identity, which reduces the block loop to this one pass), the row scale
//! spread of a real matrix, and any weight distribution but the Gaussian.
//!
//! Run: `cargo run --release -p llvq-bench --example gainscale -- [rows] [blocks] [specs...]`
//! (defaults 48 rows, 100 blocks a row, specs `c3g0 c2g0`; a spec is
//! `c<cap>g<gain bits>`, so `c6g1` is `leech1c6`).

use llvq_core::{SplitMix64, DIM};
use llvq_quant::quantizer::{fit_gain_centroids, row_scale, BlockQuantizer, LeechShapeGain};

const SEED: u64 = 0x6A15_2026_1129;

fn parse_spec(s: &str) -> (u32, u32) {
    let rest = s.strip_prefix('c').expect("a spec is c<cap>g<gain bits>");
    let (cap, gain) = rest.split_once('g').expect("a spec is c<cap>g<gain bits>");
    (cap.parse().expect("cap"), gain.parse().expect("gain bits"))
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let rows: usize = args.first().map(|v| v.parse().expect("rows")).unwrap_or(48);
    let blocks: usize = args.get(1).map(|v| v.parse().expect("blocks")).unwrap_or(100);
    let specs: Vec<(u32, u32)> = if args.len() > 2 {
        args[2..].iter().map(|s| parse_spec(s)).collect()
    } else {
        vec![(3, 0), (2, 0)]
    };
    let d_in = DIM * blocks;
    let mut rng = SplitMix64::new(SEED);
    let w: Vec<f64> = (0..rows * d_in).map(|_| rng.next_gaussian()).collect();
    let total: f64 = w.iter().map(|v| v * v).sum();
    let scales: Vec<f64> = w.chunks_exact(d_in).map(row_scale).collect();
    println!("gainscale: seed {SEED:#x}, {rows} rows x {blocks} blocks of 24 Gaussian weights");

    for (cap, k) in specs {
        let fitted = fit_gain_centroids(&w, rows, d_in, DIM, k, 40);
        println!("\nleech{k}c{cap}: fitted levels (relative to the row scale) {fitted:?}");
        println!("{:>6} {:>10} {:>9}", "f", "rel. err", "vs f=1");
        let mut base = f64::NAN;
        let mut best = (f64::INFINITY, 0.0);
        let mut beta_num = 0.0;
        let mut beta_den = 0.0;
        for step in (0..=15).rev() {
            let f = 0.70 + 0.02 * step as f64;
            let levels: Vec<f64> = if step == 15 { fitted.clone() } else { fitted.iter().map(|c| c * f).collect() };
            let mut q = LeechShapeGain::with_shell_cap(levels, cap);
            let mut out = [0.0f64; DIM];
            let mut err = 0.0;
            for (row, &s) in w.chunks_exact(d_in).zip(&scales) {
                q.set_row_scale(s);
                for x in row.chunks_exact(DIM) {
                    q.quantize(x, &mut out);
                    err += x.iter().zip(&out).map(|(a, b)| (a - b) * (a - b)).sum::<f64>();
                    if step == 15 {
                        // g = |out|, t = <x, out>/|out|.
                        let g2: f64 = out.iter().map(|v| v * v).sum();
                        let gt: f64 = x.iter().zip(&out).map(|(a, b)| a * b).sum();
                        beta_num += gt;
                        beta_den += g2;
                    }
                }
            }
            let rel = err / total;
            if step == 15 {
                base = rel;
            }
            if rel < best.0 {
                best = (rel, f);
            }
            println!("{f:>6.2} {rel:>10.5} {:>+8.2}%", 100.0 * (rel / base - 1.0));
        }
        println!(
            "leech{k}c{cap}: f = 1 gives {base:.5}; best f = {:.2} gives {:.5} ({:+.2}%); \
             continuous shrink at f = 1: beta = {:.4}",
            best.1,
            best.0,
            100.0 * (best.0 / base - 1.0),
            beta_num / beta_den
        );
    }
}
