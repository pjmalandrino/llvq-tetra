//! Tetra-k (`llvq_search::tetra::narrow`): the class split, the word, and the
//! exactness of its search, against enumerations and against Tetra itself.

use llvq_core::{SplitMix64, DIM};
use llvq_search::tetra::narrow::{KFields, KScratch, TetraK, MAX_K, SIGMA_SCALE};
use llvq_search::tetra::{Encoder, Scratch, Tetra};

fn block(rng: &mut SplitMix64) -> [f64; DIM] {
    core::array::from_fn(|_| rng.next_gaussian())
}

fn dist(x: &[f64; DIM], s: f64, y: &[i32; DIM]) -> f64 {
    x.iter().zip(y).map(|(&a, &b)| (a / s - b as f64).powi(2)).sum()
}

#[test]
fn the_middle_split_and_the_rate_of_every_member() {
    // The study's Python list, Tetra's own 1240, and k = 8 and 10 as counted here.
    let want = [1usize, 1, 1, 1, 8, 24, 29, 56, 155, 216, 499, 1240];
    for k in 0..=MAX_K {
        let t = TetraK::new(k);
        assert_eq!(t.bits(), 14 + 3 * k);
        assert_eq!(t.n0(), want[k as usize], "k = {k}");
    }
}

/// Every word at k = 0 and 1, a large sample above: the point is Λ₂₄'s, the
/// fields come back from it, and so does the packed word.
#[test]
fn words_and_points_are_in_bijection() {
    let leech = llvq_core::Leech::new();
    let mut rng = SplitMix64::new(7);
    for k in 0..=MAX_K {
        let t = TetraK::new(k);
        let total = 1u64 << t.bits();
        let n = total.min(if k <= 1 { u64::MAX } else { 20_000 });
        for i in 0..n {
            let w = if n == total { i } else { rng.next() & (total - 1) };
            let f = t.split(w);
            assert_eq!(t.join(&f), w, "k = {k}");
            let y = t.decode(&f);
            assert_eq!(t.fields_of(&y), Some(f), "k = {k}, word {w:#x}");
            if i % 64 == 0 {
                assert!(leech.contains(&y), "k = {k}, word {w:#x}");
            }
        }
    }
    // A point of a wider member that a narrower one does not hold is refused.
    let (narrow, wide) = (TetraK::new(2), TetraK::new(5));
    let f = KFields { i1: 4, ..KFields::default() };
    assert_eq!(narrow.fields_of(&wide.decode(&f)), None);
}

/// The whole codebook enumerated, k = 0 and 1.
#[test]
fn the_search_equals_the_enumeration() {
    let mut rng = SplitMix64::new(11);
    let mut sc = KScratch::new();
    for (k, blocks) in [(0u32, 12), (1, 6)] {
        let t = TetraK::new(k);
        let points: Vec<[i32; DIM]> = (0..1u64 << t.bits()).map(|w| t.decode(&t.split(w))).collect();
        for i in 0..blocks {
            let x = block(&mut rng);
            let s = SIGMA_SCALE[k as usize] * [0.6, 1.0, 1.7][i % 3];
            let c = t.encode_at_scale(&x, s, &mut sc);
            let best = points.iter().map(|y| dist(&x, s, y)).fold(f64::INFINITY, f64::min);
            assert!((c.dist - best).abs() < 1e-9 * best.max(1.0), "k = {k}: {} against {best}", c.dist);
            assert!((dist(&x, s, &c.point) - c.dist).abs() < 1e-9 * best.max(1.0), "the point is not at its distance");
            assert_eq!(t.fields_of(&c.point), Some(c.fields));
        }
    }
}

/// At every k: no random word is nearer, no wider member is farther, and at
/// k = 11 the production encoder never does better.
#[test]
fn the_search_is_never_beaten() {
    let mut rng = SplitMix64::new(13);
    let mut sc = KScratch::new();
    let members: Vec<TetraK> = (0..=MAX_K).map(TetraK::new).collect();
    let (enc, mut esc) = (Encoder::new(&Tetra::new()), Scratch::new());
    let (mut same, n) = (0, 40);
    for i in 0..n {
        let x = block(&mut rng);
        let s = [0.35, 0.5, 0.8][i % 3];
        let mut last = f64::INFINITY;
        for t in &members {
            let c = t.encode_at_scale(&x, s, &mut sc);
            assert!((dist(&x, s, &c.point) - c.dist).abs() < 1e-9 * c.dist.max(1.0));
            assert_eq!(t.fields_of(&c.point), Some(c.fields));
            assert!(c.dist <= last + 1e-9, "k = {} is farther than k - 1", t.k());
            last = c.dist;
            // Single-field changes are the likely misses of a wrong join.
            for bit in 0..t.bits() {
                let y = t.decode(&t.split(t.join(&c.fields) ^ 1 << bit));
                assert!(dist(&x, s, &y) >= c.dist - 1e-9, "k = {}: bit {bit} improves", t.k());
            }
        }
        let e = enc.encode_at_scale(&x, s, &mut esc);
        let d = dist(&x, s, &e.point);
        assert!(d >= last - 1e-9, "the heuristic encoder beat the exact one: {d} < {last}");
        same += (d <= last + 1e-9) as usize;
    }
    println!("k = 11: the production encoder is exact on {same} of {n} blocks");
    assert!(same * 2 > n);
}

/// Mean squared error a dimension of `c * y`, `c` fitted on other blocks.
fn gaussian_mse(k: u32, train: usize, test: usize) -> (f64, f64) {
    let t = TetraK::new(k);
    let s = SIGMA_SCALE[k as usize];
    let mut rng = SplitMix64::new(0x5eed + k as u64);
    let mut sc = KScratch::new();
    let mut next = || {
        let x = block(&mut rng);
        let y = t.encode_at_scale(&x, s, &mut sc).point;
        let xy: f64 = x.iter().zip(&y).map(|(&a, &b)| a * b as f64).sum();
        let yy: f64 = y.iter().map(|&b| (b as f64).powi(2)).sum();
        (x.iter().map(|a| a * a).sum::<f64>(), xy, yy)
    };
    let (mut xy, mut yy) = (0.0, 0.0);
    for _ in 0..train {
        let (_, a, b) = next();
        xy += a;
        yy += b;
    }
    let c = xy / yy;
    let (mut m, mut m2) = (0.0, 0.0);
    for _ in 0..test {
        let (xx, a, b) = next();
        let e = (xx - 2.0 * c * a + c * c * b) / DIM as f64;
        m += e;
        m2 += e * e;
    }
    let (m, n) = (m / test as f64, test as f64);
    (m, ((m2 / n - m * m) / n).sqrt())
}

/// The study's exact Python search, `ops/sub1bit/tetra_k_gauss.py`,
/// treatment `b_point`: `(k, MSE, its standard error)`.
#[test]
#[cfg_attr(debug_assertions, ignore)]
fn the_gaussian_error_is_the_python_reference() {
    for (k, want, se) in [
        (0u32, 0.55640, 0.00197),
        (1, 0.49245, 0.00179),
        (2, 0.41680, 0.00156),
        (3, 0.33061, 0.00120),
        (4, 0.28793, 0.00108),
        (5, 0.23714, 0.00088),
        (6, 0.20176, 0.00076),
        (7, 0.17090, 0.00065),
        (9, 0.12237, 0.00048),
        (11, 0.08872, 0.00027),
    ] {
        let t0 = std::time::Instant::now();
        let (mse, e) = gaussian_mse(k, 4_000, 20_000);
        let rate = 24_000.0 / t0.elapsed().as_secs_f64();
        let sigma = (mse - want) / (se * se + e * e).sqrt();
        println!("k {k:>2}: mse {mse:.5} (se {e:.5}) reference {want:.5} (se {se:.5}) ratio {:.4} {sigma:+.2} se, {rate:.0} blocks/s", mse / want);
        assert!((mse / want - 1.0).abs() < 0.03 && sigma.abs() < 3.5, "k = {k}");
    }
    // The served encoder on the same machine, for the speed alone.
    let (enc, mut sc, mut rng) = (Encoder::new(&Tetra::new()), Scratch::new(), SplitMix64::new(1));
    let xs: Vec<_> = (0..2_000).map(|_| block(&mut rng)).collect();
    let t0 = std::time::Instant::now();
    let sum: f64 = xs.iter().map(|x| enc.encode(x, &mut sc).t).sum();
    println!("served Tetra encoder: {:.0} blocks/s (mean t {:.4})", 2_000.0 / t0.elapsed().as_secs_f64(), sum / 2_000.0);
}
