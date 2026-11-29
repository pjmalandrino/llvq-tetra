//! The rates of the Leech balls under a shell cap, locked against the theta
//! series.
//!
//! The campaign under 2 bits a weight (codebooks `leech<gain>c<shell>` with a
//! cap of 2, 3, 4 or 6) prices each arm from the point count of the ball
//! `Λ₂₄(cap) = shells 2..=cap`. That count comes from the class enumeration
//! of `llvq_search::classes`; this file recomputes it with no code in common,
//! from the theta series of the Leech lattice,
//!
//! ```text
//! N(m) = 65520/691 · (σ₁₁(m) − τ(m)),
//! ```
//!
//! with `τ` Ramanujan's function read off `q·Π(1 − qⁿ)²⁴` and `σ₁₁` a divisor
//! sum. Two rates follow from a count: the ideal one, `log2 N / 24` per
//! weight, and the one a file pays, the integer index width `index_bits(cap)`
//! (`llvq_search::shapegain`, the width `llvq-artifact` writes) over 24.
//! They differ by up to one bit a block, which is 0.04 b/weight, and a rate
//! quoted under 2 bits has to say which one it is.

use llvq_search::classes::{enumerate_classes, MAX_SHELL};
use llvq_search::shapegain::index_bits;

/// Ramanujan's τ(1..=n), from the product `q·Π_{k≥1}(1 − q^k)^24`.
fn tau(n: usize) -> Vec<i128> {
    // Coefficients of Π (1 − q^k)^24 up to q^(n−1).
    let mut c = vec![0i128; n];
    c[0] = 1;
    for k in 1..n {
        for _ in 0..24 {
            for j in (k..n).rev() {
                c[j] -= c[j - k];
            }
        }
    }
    // τ(m) is the coefficient of q^m in q·Π, that is c[m − 1].
    let mut t = vec![0i128; n + 1];
    t[1..=n].copy_from_slice(&c[..n]);
    t
}

fn sigma11(m: usize) -> i128 {
    (1..=m).filter(|d| m.is_multiple_of(*d)).map(|d| (d as i128).pow(11)).sum()
}

/// Point count of shell m (norm 16m in the integer embedding, 2m in the
/// unimodular scaling), from the theta series alone.
fn theta_shell(m: usize) -> u64 {
    let t = tau(m.max(1));
    let num = 65520 * (sigma11(m) - t[m]);
    assert_eq!(num % 691, 0, "the theta coefficient of shell {m} must be an integer");
    u64::try_from(num / 691).expect("non-negative and below 2^64 up to shell 13")
}

fn theta_ball(cap: u32) -> u64 {
    (2..=cap as usize).map(theta_shell).sum()
}

/// The independent recomputation agrees with the published values it can be
/// checked against before it is trusted for the others.
#[test]
fn the_theta_recomputation_reproduces_the_known_shells() {
    let t = tau(12);
    assert_eq!(&t[1..=6], &[1, -24, 252, -1472, 4830, -6048]);
    assert_eq!(theta_shell(1), 0, "the Leech lattice has no vector of norm 2");
    assert_eq!(theta_shell(2), 196_560);
    assert_eq!(theta_shell(3), 16_773_120);
    assert_eq!(theta_shell(4), 398_034_000);
    assert_eq!(theta_shell(5), 4_629_381_120);
    assert_eq!(theta_shell(6), 34_417_656_000);
    // The cumulative count the paper's Table 1 pins.
    assert_eq!(theta_ball(13), 280_974_212_784_720);
}

/// Per cap: the class enumeration's ball, the theta series' ball, the index
/// width, and both rates per weight, against values written out here.
#[test]
fn the_ball_rates_under_a_shell_cap_match_the_theta_series() {
    // (cap, points of the ball, index bits, ideal b/weight to 4 decimals)
    let expected: [(u32, u64, u32, f64); 6] = [
        (2, 196_560, 18, 0.7327),
        (3, 16_969_680, 25, 1.0007),
        (4, 415_003_680, 29, 1.1929),
        (6, 39_462_040_800, 36, 1.4667),
        (12, 111_043_117_458_000, 47, 1.9441),
        (13, 280_974_212_784_720, 48, 1.9999),
    ];
    let classes = enumerate_classes(MAX_SHELL);
    for (cap, points, bits, ideal) in expected {
        let from_classes: u64 = (2..=cap).map(|m| classes.shell_cardinality(m)).sum();
        let from_theta = theta_ball(cap);
        assert_eq!(from_classes, from_theta, "ball m <= {cap}: classes against theta");
        assert_eq!(from_theta, points, "ball m <= {cap}: point count");
        // The index is the bit length of the count: the smallest width that
        // holds every index 0..N (the origin included where it is coded).
        let width = 64 - from_theta.leading_zeros();
        assert_eq!(index_bits(cap), width, "ball m <= {cap}: index width");
        assert_eq!(index_bits(cap), bits, "ball m <= {cap}: index width");
        let rate = (from_theta as f64).log2() / 24.0;
        assert!((rate - ideal).abs() < 5e-5, "ball m <= {cap}: ideal rate {rate:.6}");
        assert!(f64::from(bits) / 24.0 >= rate, "the file never pays less than the ideal rate");
        assert!(f64::from(bits) / 24.0 - rate < 1.0 / 24.0, "and at most one bit a block more");
    }
    // The campaign's arms, as a file pays them: index plus gain bits over 24.
    let paid = |cap: u32, gain: u32| f64::from(index_bits(cap) + gain) / 24.0;
    assert_eq!(paid(12, 1), 2.0, "leech1c12 is the 48-bit block of the sealed files");
    assert_eq!(paid(6, 1), 37.0 / 24.0, "leech1c6: 1.5417, the ideal rate is 1.508");
    assert_eq!(paid(4, 0), 29.0 / 24.0, "leech0c4: 1.2083, the ideal rate is 1.193");
    assert_eq!(paid(3, 0), 25.0 / 24.0, "leech0c3: 1.0417, the ideal rate is 1.001");
    assert_eq!(paid(2, 0), 18.0 / 24.0, "leech0c2: 0.7500, the ideal rate is 0.733");
}

/// Shell 3 alone fits a 24-bit index, the ball m <= 3 does not: 196,560 points
/// of shell 2 push it past 2^24 by 192,464, so its index is 25 bits.
#[test]
fn shell_three_fits_in_24_bits_and_the_ball_to_three_does_not() {
    let classes = enumerate_classes(3);
    let shell3 = classes.shell_cardinality(3);
    let ball3 = classes.shell_cardinality(2) + shell3;
    assert_eq!(shell3, theta_shell(3));
    assert!(shell3 < 1 << 24, "shell 3 alone: {shell3} points");
    assert!(ball3 > 1 << 24, "ball m <= 3: {ball3} points");
    assert_eq!(ball3 - (1 << 24), 192_464);
    assert_eq!(index_bits(3), 25);
}
