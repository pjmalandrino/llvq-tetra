//! The plain sampler's nucleus and draw over one row of logits, without sorting the row.
//!
//! [`crate::repl::Sampler::weights`] weighs every token `exp((l - max) / temp)` in f32, sorts the whole row by weight,
//! sums it in that order in f32 (the total), accumulates each weight's share of the total until it reaches `top_p`
//! (the cut), and [`crate::repl::Sampler::draw`] scans the kept prefix for the first running sum that reaches
//! `u * mass`. On Inkling's 200,058 tokens the sort is most of the cost. [`Row`] gives the same token for the same
//! value of the stream, bit for bit, from a sort of the head only:
//!
//! - **The head.** Every weight at or above `tau`, a power of two near `2^-27` of the row's total, sorted in
//!   descending order. The weights under `tau` come after all of them in the full sort. Once the f32 total
//!   `m` of the head satisfies `m + tau == m`, every one of them leaves the running total unchanged, because
//!   rounding is monotone; the same test on the running share with `tau / total` shows the cut cannot fall
//!   among them. When either test fails, `tau` is lowered and the head rebuilt; after three tries the row is
//!   sorted whole, as the reference does.
//! - **The values.** The full sort orders equal weights in an order of its own (an unstable sort). Every running
//!   sum depends only on the sequence of values, which equal weights in any order leave the same. So the total,
//!   the cut, the mass and the position of the draw are computed from the head's sorted values.
//! - **The token.** The token at the drawn position is the one token of that weight when the weight is unique in
//!   the row. When it is shared, only the reference's own sort knows which token sits there: the row is then
//!   sorted whole by [`crate::repl::nucleus`] and drawn by [`crate::repl::Sampler::draw_bits`], the reference
//!   itself. On the recorded rows of Inkling a draw lands on a shared weight rarely (the journal
//!   `docs/mesures/inkling-sampler-host-2026-12-13.txt` gives the rate).
//!
//! Membership of the nucleus follows the same rule: a token is kept when its weight is above the last kept
//! value, cut when below, and decided by the reference's sort only when equal weights straddle the cut.
//!
//! The weights themselves are the reference's: the same f32 expression, the same `f32::exp`, so the same bits.

use std::cell::OnceCell;

/// The plain sampler's view of one row at its settings: the weights, the nucleus, the draw.
pub struct Row {
    /// The logits, kept to weigh the tokens skipped at first.
    v: Vec<f32>,
    max: f32,
    temp: f32,
    top_p: f32,
    /// The weights of the tokens whose exponent argument `(l - max) / temp` is at least [`ARG_FLOOR`], bit for bit
    /// those of [`crate::repl::Sampler::weights`]; NaN for the others, each of which weighs under `2^-27`.
    w: Vec<f32>,
    /// Every token's weight, filled only when the whole row is needed (a whole-row nucleus's mass, the reference).
    full: OnceCell<Vec<f32>>,
    imp: Imp,
    /// The reference's own vector ([`crate::repl::nucleus`]), built only when a tie needs its order.
    reference: OnceCell<Vec<(u32, f32)>>,
    /// The reference's kept tokens, sorted by id, built only when a tie straddles the cut.
    reference_ids: OnceCell<Vec<u32>>,
}

enum Imp {
    /// The head's values in descending order (as bits) and its tokens (in token order), the f32 running sums of
    /// the full sort over the values up to the first one that leaves the total unchanged, the count of tokens the
    /// nucleus keeps (`None`: the whole row) and the mass the draw scales by.
    Head { head: Vec<u32>, ids: Vec<u32>, prefix: Vec<f32>, keep: Option<usize>, mass: f32 },
    /// The absorption tests failed on every head tried: the reference's vector is used for everything.
    Sorted,
}

/// The largest head sorted by comparison; a larger one goes through [`radix_desc`].
const SORT_SMALL: usize = 2048;

/// Tokens whose exponent argument is under this are not weighed at first: `exp(-19.72)` is `2.7e-9`, under the
/// smallest first `tau`, `2^-27` (`7.5e-9`), by a factor no `exp` can miss.
const ARG_FLOOR: f32 = -19.72;

impl Row {
    /// The row `v` at `temp > 0` and `top_p`, both finite, `max` its largest logit, finite, and no NaN or `+inf`
    /// in `v`: the checks of [`crate::repl::Sampler::weights`] are its caller's.
    pub(crate) fn build(v: &[f32], max: f32, temp: f32, top_p: f32) -> Row {
        Self::build_from(v, max, temp, top_p, None)
    }

    /// [`Self::build`], the first `tau` forced to `2^first` when given: how the tests reach the retries and the
    /// whole sort, which a total estimated from the row never needs.
    fn build_from(v: &[f32], max: f32, temp: f32, top_p: f32, first: Option<i32>) -> Row {
        let mut w = vec![f32::NAN; v.len()];
        let mut cand: Vec<u32> = Vec::new();
        for (i, &x) in v.iter().enumerate() {
            if (x - max) / temp >= ARG_FLOOR {
                cand.push(i as u32);
            }
        }
        // An estimate of the total, in any order: it only places `tau`; every test below is exact.
        let mut lanes = [0.0f32; 8];
        for (j, &i) in cand.iter().enumerate() {
            let e = ((v[i as usize] - max) / temp).exp();
            w[i as usize] = e;
            lanes[j & 7] += e;
        }
        let est: f32 = lanes.iter().sum();
        let mut row = Row {
            v: v.to_vec(),
            max,
            temp,
            top_p,
            w,
            full: OnceCell::new(),
            imp: Imp::Sorted,
            reference: OnceCell::new(),
            reference_ids: OnceCell::new(),
        };
        // `est >= 1` (the largest logit weighs exactly 1), so the first `tau` is at least 2^-27, above every token
        // skipped; a lower one needs the whole row.
        let mut tau_exp = first.unwrap_or(((est.to_bits() >> 23) as i32 - 127) - 27);
        for attempt in 0..3 {
            let tau = pow2_f32(tau_exp);
            let imp = if attempt == 0 && (-27..=0).contains(&tau_exp) {
                head_imp(cand.iter().copied(), &row.w, tau, top_p)
            } else {
                // Every token weighed from here on, so the head may hold any of them.
                if row.w.iter().any(|x| x.is_nan()) {
                    row.w = row.full().to_vec();
                }
                head_imp(0..v.len() as u32, &row.w, tau, top_p)
            };
            if let Some(imp) = imp {
                row.imp = imp;
                return row;
            }
            tau_exp -= 8;
        }
        row
    }

    /// Every token's weight, in token order.
    fn full(&self) -> &[f32] {
        self.full.get_or_init(|| {
            self.w
                .iter()
                .zip(&self.v)
                .map(|(&a, &x)| if a.is_nan() { ((x - self.max) / self.temp).exp() } else { a })
                .collect()
        })
    }

    /// Token `x`'s weight.
    pub fn weight(&self, x: u32) -> f32 {
        let a = self.w[x as usize];
        if a.is_nan() {
            ((self.v[x as usize] - self.max) / self.temp).exp()
        } else {
            a
        }
    }

    /// The reference's vector: [`crate::repl::Sampler::weights`]'s result on this row.
    pub fn reference(&self) -> &[(u32, f32)] {
        self.reference.get_or_init(|| {
            let p: Vec<(u32, f32)> = self.full().iter().enumerate().map(|(i, &x)| (i as u32, x)).collect();
            crate::repl::nucleus(p, self.top_p)
        })
    }

    fn reference_ids(&self) -> &[u32] {
        self.reference_ids.get_or_init(|| {
            let mut ids: Vec<u32> = self.reference().iter().map(|e| e.0).collect();
            ids.sort_unstable();
            ids
        })
    }

    /// The token [`crate::repl::Sampler::draw`] draws from the reference's vector with the stream value `bits`,
    /// and whether the reference had to be sorted to find it (a shared weight at the drawn position).
    pub fn draw_detail(&self, bits: u64) -> (u32, bool) {
        let Imp::Head { head, ids, prefix, keep, mass } = &self.imp else {
            return (crate::repl::Sampler::draw_bits(self.reference(), bits), true);
        };
        let r = crate::repl::unit_f32(bits) * mass;
        let lim = keep.map_or(prefix.len(), |k| k.min(prefix.len()));
        // The first running sum that reaches `r`: the reference's `acc >= r`.
        let j = prefix[..lim].partition_point(|&p| p < r);
        if j >= lim {
            return (crate::repl::Sampler::draw_bits(self.reference(), bits), true);
        }
        let key = head[j];
        let shared = (j > 0 && head[j - 1] == key) || head.get(j + 1) == Some(&key);
        if shared {
            return (crate::repl::Sampler::draw_bits(self.reference(), bits), true);
        }
        let id = ids.iter().copied().find(|&i| self.w[i as usize].to_bits() == key);
        (id.expect("a head value is the weight of a head token"), false)
    }

    /// [`Self::draw_detail`]'s token.
    pub fn draw(&self, bits: u64) -> u32 {
        self.draw_detail(bits).0
    }

    /// Whether the nucleus keeps token `x`: the reference's vector holds it.
    pub fn kept(&self, x: u32) -> bool {
        if x as usize >= self.w.len() {
            return false;
        }
        match &self.imp {
            Imp::Head { head, keep: Some(k), .. } => {
                let last = head[k - 1];
                // A token not weighed at first is under `tau`, so under every head value.
                let wx = self.w[x as usize];
                if wx.is_nan() {
                    return false;
                }
                let b = wx.to_bits();
                if b != last {
                    return b > last;
                }
                if head.get(*k) != Some(&last) {
                    return true;
                }
                self.reference_ids().binary_search(&x).is_ok()
            }
            Imp::Head { keep: None, .. } => true,
            Imp::Sorted => self.reference_ids().binary_search(&x).is_ok(),
        }
    }

    /// The kept tokens in token order with their weights.
    pub fn for_each_kept(&self, mut f: impl FnMut(u32, f32)) {
        match &self.imp {
            Imp::Head { keep: None, .. } => {
                for (i, &x) in self.full().iter().enumerate() {
                    f(i as u32, x);
                }
            }
            Imp::Head { head, keep: Some(k), .. } => {
                let last = head[k - 1];
                let straddle = head.get(*k) == Some(&last);
                for (i, &x) in self.w.iter().enumerate() {
                    if x.is_nan() {
                        continue;
                    }
                    let b = x.to_bits();
                    if b > last || (b == last && (!straddle || self.reference_ids().binary_search(&(i as u32)).is_ok()))
                    {
                        f(i as u32, x);
                    }
                }
            }
            Imp::Sorted => {
                let full = self.full();
                for &i in self.reference_ids() {
                    f(i, full[i as usize]);
                }
            }
        }
    }

    /// The exact sum of the kept weights, rounded once to f64 ([`ExactSum`]): it does not depend on the order of
    /// the tokens, so the head's values give it for a cut nucleus.
    pub fn kept_mass(&self) -> f64 {
        let mut s = ExactSum::default();
        match &self.imp {
            Imp::Head { head, keep: Some(k), .. } => head[..*k].iter().for_each(|&b| s.add_bits(b)),
            Imp::Head { keep: None, .. } => self.full().iter().for_each(|x| s.add_bits(x.to_bits())),
            Imp::Sorted => self.reference().iter().for_each(|e| s.add_bits(e.1.to_bits())),
        }
        s.value()
    }

    /// The size of the sorted head, `None` when the row was sorted whole: for the journal.
    pub fn head_len(&self) -> Option<usize> {
        match &self.imp {
            Imp::Head { head, .. } => Some(head.len()),
            Imp::Sorted => None,
        }
    }
}

/// The largest value of `v` other than NaN, and whether `v` holds a NaN or a `+inf`: one pass, in eight lanes so it
/// vectorises. The maximum is exact, so it is `fold(f32::NEG_INFINITY, f32::max)`'s in any order.
pub fn max_and_bad(v: &[f32]) -> (f32, bool) {
    let (mut lanes, mut bad) = ([f32::NEG_INFINITY; 8], [false; 8]);
    let chunks = v.chunks_exact(8);
    let tail = chunks.remainder();
    for c in chunks {
        for ((l, b), &x) in lanes.iter_mut().zip(bad.iter_mut()).zip(c) {
            *b |= x.is_nan() | (x == f32::INFINITY);
            *l = l.max(x);
        }
    }
    let mut max = lanes.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut any = bad.iter().any(|&b| b);
    for &x in tail {
        any |= x.is_nan() | (x == f32::INFINITY);
        max = max.max(x);
    }
    (max, any)
}

/// `2^e` as an f32, `e` clamped to the normal range.
fn pow2_f32(e: i32) -> f32 {
    f32::from_bits(((e.clamp(-126, 127) + 127) as u32) << 23)
}

/// The head at `tau` over the tokens `cands` (every token of weight at least `tau` among them; `w` exact on
/// them) and what the reference computes over it, or `None` when the absorption tests cannot show that the
/// weights under `tau` leave the total and the cut unchanged.
fn head_imp(cands: impl Iterator<Item = u32>, w: &[f32], tau: f32, top_p: f32) -> Option<Imp> {
    let tb = tau.to_bits();
    let ids: Vec<u32> = cands.filter(|&i| w[i as usize].to_bits() >= tb).collect();
    let mut head: Vec<u32> = ids.iter().map(|&i| w[i as usize].to_bits()).collect();
    if head.len() > SORT_SMALL {
        radix_desc(&mut head);
    } else {
        head.sort_unstable_by(|a, b| b.cmp(a));
    }
    // The total, in the full sort's order, up to the first weight it absorbs.
    let mut prefix = Vec::with_capacity(head.len());
    let mut acc = 0.0f32;
    let mut settled = false;
    for &b in &head {
        let s = acc + f32::from_bits(b);
        if s == acc {
            settled = true;
            break;
        }
        acc = s;
        prefix.push(acc);
    }
    if prefix.is_empty() || (!settled && acc + tau != acc) {
        return None;
    }
    let total = acc;
    // The cut: the running share, in the same order, until it reaches `top_p` or stops moving.
    let mut share = 0.0f32;
    let mut keep = None;
    let mut stopped = false;
    for (i, &b) in head.iter().enumerate() {
        let s = share + f32::from_bits(b) / total;
        if s == share {
            stopped = true;
            break;
        }
        share = s;
        if share >= top_p {
            keep = Some(i + 1);
            break;
        }
    }
    if keep.is_none() && !stopped && share + tau / total != share {
        return None;
    }
    let mass = keep.map_or(total, |k| prefix[k.min(prefix.len()) - 1]);
    Some(Imp::Head { head, ids, prefix, keep, mass })
}

/// Sorts f32 bits of non-negative weights at most 1.0 (below 2^30) in descending order: three stable passes of ten
/// bits, least significant first.
fn radix_desc(v: &mut Vec<u32>) {
    debug_assert!(v.iter().all(|&b| b < 1 << 30));
    let mut tmp = vec![0u32; v.len()];
    let mut hist = [[0usize; 1024]; 3];
    for &x in v.iter() {
        for (p, h) in hist.iter_mut().enumerate() {
            h[1023 - ((x >> (10 * p)) & 1023) as usize] += 1;
        }
    }
    for (p, h) in hist.iter_mut().enumerate() {
        let mut at = 0;
        for c in h.iter_mut() {
            let n = *c;
            *c = at;
            at += n;
        }
        for &x in v.iter() {
            let d = 1023 - ((x >> (10 * p)) & 1023) as usize;
            tmp[h[d]] = x;
            h[d] += 1;
        }
        std::mem::swap(v, &mut tmp);
    }
}

/// The exact sum of non-negative finite f32 values, rounded once to the nearest f64 (ties to even): every value
/// is an integer mantissa times a power of two, so the mantissas are added per exponent in integers, and the
/// total is assembled as one big integer before its single rounding. The result does not depend on the order of
/// the values.
#[derive(Clone)]
pub struct ExactSum {
    /// Four lanes of per-exponent mantissa sums, so consecutive values of one exponent do not wait on each other.
    acc: [[u64; 256]; 4],
    lane: usize,
}

impl Default for ExactSum {
    fn default() -> Self {
        ExactSum { acc: [[0; 256]; 4], lane: 0 }
    }
}

impl ExactSum {
    /// Adds the value of f32 bits `b`, non-negative and finite.
    pub fn add_bits(&mut self, b: u32) {
        debug_assert!(b < 0x7F80_0000, "exact sum: {b:#x} is not a non-negative finite f32");
        let e = (b >> 23) as usize;
        let m = u64::from(b & 0x7F_FFFF) | if e > 0 { 0x80_0000 } else { 0 };
        self.acc[self.lane & 3][e] += m;
        self.lane = self.lane.wrapping_add(1);
    }

    pub fn add(&mut self, x: f32) {
        self.add_bits(x.to_bits());
    }

    /// The sum, rounded once to f64.
    pub fn value(&self) -> f64 {
        // value = N * 2^-149 with N = sum over exponents e of A_e * 2^(max(e, 1) - 1).
        let mut limbs = [0u64; 6];
        for e in 0..256 {
            let a: u64 = self.acc.iter().map(|l| l[e]).sum();
            if a == 0 {
                continue;
            }
            let sh = e.max(1) - 1;
            let (i, o) = (sh / 64, sh % 64);
            let wide = u128::from(a) << o;
            let mut carry = 0u128;
            for (k, part) in [wide as u64, (wide >> 64) as u64].into_iter().enumerate() {
                let s = u128::from(limbs[i + k]) + u128::from(part) + carry;
                limbs[i + k] = s as u64;
                carry = s >> 64;
            }
            let mut k = i + 2;
            while carry > 0 {
                let s = u128::from(limbs[k]) + carry;
                limbs[k] = s as u64;
                carry = s >> 64;
                k += 1;
            }
        }
        let Some(top) = (0..6).rev().find(|&i| limbs[i] != 0) else {
            return 0.0;
        };
        let t = 64 * top + 63 - limbs[top].leading_zeros() as usize;
        if t <= 52 {
            return limbs[0] as f64 * pow2_f64(-149);
        }
        let shift = t - 52;
        let mut mant = bits_at(&limbs, shift, 53);
        let half = bits_at(&limbs, shift - 1, 1) == 1;
        let sticky = shift >= 2 && below(&limbs, shift - 1);
        if half && (sticky || mant & 1 == 1) {
            mant += 1;
        }
        mant as f64 * pow2_f64(shift as i32 - 149)
    }
}

/// `n <= 64` bits of `limbs` from bit `lo`.
fn bits_at(limbs: &[u64; 6], lo: usize, n: usize) -> u64 {
    let (i, o) = (lo / 64, lo % 64);
    let x = u128::from(limbs[i]) | (u128::from(*limbs.get(i + 1).unwrap_or(&0)) << 64);
    let v = (x >> o) as u64;
    if n == 64 {
        v
    } else {
        v & ((1u64 << n) - 1)
    }
}

/// Whether any bit of `limbs` under bit `p` is set.
fn below(limbs: &[u64; 6], p: usize) -> bool {
    let (i, o) = (p / 64, p % 64);
    limbs[..i].iter().any(|&l| l != 0) || (o > 0 && limbs[i] & ((1u64 << o) - 1) != 0)
}

/// `2^e` as an f64, `e` in the normal range.
fn pow2_f64(e: i32) -> f64 {
    debug_assert!((-1022..=1023).contains(&e));
    f64::from_bits(((e + 1023) as u64) << 52)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn mix(mut z: u64) -> u64 {
        z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Shewchuk's exactly rounded sum (Python's `math.fsum`), an independent reference for [`ExactSum`].
    fn fsum(xs: &[f64]) -> f64 {
        let mut partials: Vec<f64> = vec![];
        for &x0 in xs {
            let mut x = x0;
            let mut i = 0;
            for j in 0..partials.len() {
                let mut y = partials[j];
                if x.abs() < y.abs() {
                    std::mem::swap(&mut x, &mut y);
                }
                let hi = x + y;
                let lo = y - (hi - x);
                if lo != 0.0 {
                    partials[i] = lo;
                    i += 1;
                }
                x = hi;
            }
            partials.truncate(i);
            partials.push(x);
        }
        let mut n = partials.len();
        if n == 0 {
            return 0.0;
        }
        n -= 1;
        let mut hi = partials[n];
        let mut lo = 0.0;
        while n > 0 {
            let x = hi;
            n -= 1;
            let y = partials[n];
            hi = x + y;
            let yr = hi - x;
            lo = y - yr;
            if lo != 0.0 {
                break;
            }
        }
        if n > 0 && ((lo < 0.0 && partials[n - 1] < 0.0) || (lo > 0.0 && partials[n - 1] > 0.0)) {
            let y = lo * 2.0;
            let x = hi + y;
            let yr = x - hi;
            if y == yr {
                hi = x;
            }
        }
        hi
    }

    fn exact(xs: &[f32]) -> f64 {
        let mut s = ExactSum::default();
        xs.iter().for_each(|&x| s.add(x));
        s.value()
    }

    #[test]
    fn the_exact_sum_is_the_correctly_rounded_one() {
        // Ties to even at the 53rd bit, an odd neighbour, a sticky bit, subnormals.
        let half = f32::from_bits(0x2500_0000); // 2^-53
        assert_eq!(exact(&[1.0, half]), 1.0);
        assert_eq!(exact(&[1.0, half, f32::from_bits(0x2000_0000)]), 1.0 + f64::EPSILON);
        let odd = f32::from_bits(0x3F80_0001); // 1 + 2^-23
        assert_eq!(exact(&[odd, half]), f64::from(odd));
        assert_eq!(exact(&[f32::from_bits(1), f32::from_bits(1)]), 2.0 * f64::from(f32::from_bits(1)));
        assert_eq!(exact(&[]), 0.0);
        assert_eq!(exact(&[0.0, 0.0]), 0.0);
        let mut z = 7u64;
        for case in 0..400 {
            let n = 1 + (case * 37) % 3000;
            let spread = 1 + case % 40;
            let xs: Vec<f32> = (0..n)
                .map(|_| {
                    z = mix(z);
                    let e = (127 - (z % spread as u64) as i64 - if case % 7 == 0 { 120 } else { 0 }).max(0) as u32;
                    f32::from_bits((e << 23) | ((z >> 20) as u32 & 0x7F_FFFF))
                })
                .collect();
            let want = fsum(&xs.iter().map(|&x| f64::from(x)).collect::<Vec<_>>());
            assert_eq!(exact(&xs).to_bits(), want.to_bits(), "case {case}");
            let mut rev = xs.clone();
            rev.reverse();
            assert_eq!(exact(&rev).to_bits(), want.to_bits(), "case {case}, reversed");
        }
    }

    /// Uniform in `[0, 1)`.
    fn unif(z: &mut u64) -> f32 {
        *z = mix(*z);
        (*z >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Rows of width `n` shaped as a softcapped language model's: a Gaussian bulk, a few heads, `30 tanh(x / 30)`;
    /// the same with an f16 mantissa (many equal weights); and the edge cases.
    pub(crate) fn rows(seed: u64, n: usize) -> Vec<(String, Vec<f32>)> {
        let mut z = seed ^ 0xA5A5;
        let mut lm = |gap: f32, heads: usize| -> Vec<f32> {
            let mut v: Vec<f32> = (0..n)
                .map(|_| {
                    let (a, b) = (unif(&mut z).max(1e-7), unif(&mut z));
                    4.5 * (-2.0 * a.ln()).sqrt() * (std::f32::consts::TAU * b).cos()
                })
                .collect();
            for h in 0..heads.min(n) {
                let at = (unif(&mut z) * n as f32) as usize % n;
                v[at] = gap - 1.5 * h as f32 * unif(&mut z);
            }
            v.iter().map(|&x| 30.0 * (x / 30.0).tanh()).collect()
        };
        let peaked = lm(26.0, 3);
        let mid = lm(18.0, 12);
        let flat = lm(9.0, 40);
        let f16 = |v: &[f32]| v.iter().map(|&x| f32::from_bits(x.to_bits() & 0xFFFF_E000)).collect::<Vec<_>>();
        let mut out = vec![
            ("peaked".to_string(), peaked.clone()),
            ("mid".to_string(), mid.clone()),
            ("flat".to_string(), flat.clone()),
            ("mid, f16 mantissa".to_string(), f16(&mid)),
            ("flat, f16 mantissa".to_string(), f16(&flat)),
            ("all equal".to_string(), vec![0.25; n]),
        ];
        let mut one = vec![-3.0f32; n];
        one[n / 2] = 40.0;
        out.push(("one dominant".to_string(), one));
        let mut masked = mid;
        for (i, x) in masked.iter_mut().enumerate() {
            if i % 3 == 1 {
                *x = f32::NEG_INFINITY;
            }
        }
        out.push(("a third -inf".to_string(), masked));
        let mut two = peaked;
        two[0] = 31.0;
        two[n - 1] = 31.0;
        out.push(("two equal maxima".to_string(), two));
        out
    }

    /// A [`Row`] answers what the reference's vector answers: the draw for every stream value tried, the kept
    /// tokens, the kept mass, at widths 4, 1,000 and 200,058, over temperatures and nuclei.
    #[test]
    fn a_row_is_the_reference_vector() {
        let settings =
            [(1.0f32, 1.0f32), (1.0, 0.95), (0.7, 0.9), (1.0, 0.0), (0.4, 0.5), (2.0, 0.99), (1.0, 1.5), (0.7, -1.0)];
        let mut fell_back = 0usize;
        let mut draws = 0usize;
        // Rows built at the first `tau`, after a retry, by the whole sort.
        let mut paths = [0usize; 3];
        for n in [4usize, 1000, 200_058] {
            for (what, v) in rows(n as u64, n) {
                for &(temp, top_p) in &settings {
                    if n == 200_058 && !(temp == 1.0 || temp == 0.7) {
                        continue;
                    }
                    let s = crate::repl::Sampler { temp, top_p, state: 0 };
                    let reference = s.weights(&v).unwrap();
                    let max = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    // The estimated first `tau`, then one forced high enough to need a retry, then one that fails
                    // every try and sorts the whole row.
                    for first in [None, Some(-3), Some(20)] {
                        if first.is_some() && n > 10_000 && top_p != 1.0 {
                            continue;
                        }
                        let row = Row::build_from(&v, max, temp, top_p, first);
                        paths[match (first, row.head_len()) {
                            (_, None) => 2,
                            (Some(_), _) => 1,
                            _ => 0,
                        }] += 1;
                        let ctx = format!("{what}, n {n}, T {temp}, top_p {top_p}, first tau {first:?}");
                        let mut ids: Vec<u32> = reference.iter().map(|e| e.0).collect();
                        ids.sort_unstable();
                        let step = if n > 10_000 { 97 } else { 1 };
                        for x in (0..n as u32).step_by(step).chain(reference.iter().take(64).map(|e| e.0)) {
                            assert_eq!(row.kept(x), ids.binary_search(&x).is_ok(), "{ctx}: token {x}");
                        }
                        let mut kept = vec![];
                        row.for_each_kept(|y, w| kept.push((y, w.to_bits())));
                        let mut want: Vec<(u32, u32)> = reference.iter().map(|e| (e.0, e.1.to_bits())).collect();
                        want.sort_unstable();
                        assert_eq!(kept, want, "{ctx}: kept tokens");
                        let mut m = ExactSum::default();
                        reference.iter().for_each(|e| m.add(e.1));
                        assert_eq!(row.kept_mass().to_bits(), m.value().to_bits(), "{ctx}: kept mass");
                        let mut z = n as u64 ^ temp.to_bits() as u64;
                        let reps = if n > 10_000 { 64 } else { 256 };
                        for k in 0..reps + 3 {
                            let bits = match k {
                                0 => 0,
                                1 => u64::MAX,
                                2 => 1 << 11,
                                _ => {
                                    z = mix(z);
                                    z
                                }
                            };
                            let (x, fb) = row.draw_detail(bits);
                            assert_eq!(x, crate::repl::Sampler::draw_bits(&reference, bits), "{ctx}: bits {bits:#x}");
                            fell_back += usize::from(fb);
                            draws += 1;
                        }
                    }
                }
            }
        }
        eprintln!("{fell_back} of {draws} draws needed the reference's order; rows by path {paths:?}");
        assert!(paths.iter().all(|&c| c > 0), "a path of the build was never taken: {paths:?}");
    }

    /// A draw whose `r` equals a running sum exactly takes the token of that sum (the reference's `acc >= r`), not
    /// the next one: stream values built so that `unit * mass` lands on each of the first running sums.
    #[test]
    fn a_draw_on_a_running_sum_takes_that_token() {
        let mut hits = 0;
        for n in [1000usize, 200_058] {
            for (what, v) in rows(n as u64 + 9, n) {
                for (temp, top_p) in [(1.0f32, 1.0f32), (0.7, 0.9), (1.0, 0.95)] {
                    let s = crate::repl::Sampler { temp, top_p, state: 0 };
                    let row = s.row(&v).unwrap();
                    let reference = s.weights(&v).unwrap();
                    let Imp::Head { prefix, keep, mass, .. } = &row.imp else {
                        continue;
                    };
                    let lim = keep.map_or(prefix.len(), |k| k.min(prefix.len()));
                    for (j, &sum) in prefix.iter().enumerate().take(lim.saturating_sub(1).min(12)) {
                        let u0 = sum / mass;
                        for d in -4i32..=4 {
                            let u = f32::from_bits((u0.to_bits() as i32 + d) as u32);
                            if !(u > 0.0 && u < 1.0) || u * mass != sum {
                                continue;
                            }
                            let bits = ((f64::from(u) * (1u64 << 53) as f64) as u64) << 11;
                            assert_eq!(crate::repl::unit_f32(bits), u);
                            let want = crate::repl::Sampler::draw_bits(&reference, bits);
                            assert_eq!(row.draw(bits), want, "{what}, n {n}, T {temp}, top_p {top_p}, sum {j}");
                            hits += 1;
                        }
                    }
                }
            }
        }
        assert!(hits > 50, "only {hits} stream values landed on a running sum");
    }

    #[test]
    fn the_radix_sort_is_the_comparison_sort() {
        let mut z = 3u64;
        for n in [0usize, 1, 5, 3000, 40_000] {
            let v: Vec<u32> = (0..n)
                .map(|i| {
                    z = mix(z);
                    let x = if i % 5 == 0 { 0x3F80_0000 } else { (z as u32) & 0x3FFF_FFFF };
                    x.min(0x3F80_0000)
                })
                .collect();
            let mut a = v.clone();
            radix_desc(&mut a);
            let mut b = v;
            b.sort_unstable_by(|x, y| y.cmp(x));
            assert_eq!(a, b, "n {n}");
        }
    }
}
