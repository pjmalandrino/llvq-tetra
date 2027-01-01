//! Tetra-k: the Tetra word with each rank field narrowed from 11 bits to `k`.
//!
//! EXPLORATORY. No file format carries these words and no kernel reads them.
//!
//! The member `k` keeps the `2^k` cheapest rank vectors where Tetra keeps
//! 2,048: an end section keeps the first `2^k` rows of each class of the
//! served table ([`Tetra::rows`]), the middle section keeps the `2^k`
//! cheapest rows of both classes together, which are the first [`TetraK::n0`]
//! rows of class 0 and the first `2^k - n0` rows of class 1. The trellis is
//! Tetra's, untouched, so a point costs `14 + 3k` bits and every Tetra-k point
//! is a Tetra point: [`TetraK::widen`] names its 48-bit word. `k = 11` is
//! Tetra itself.
//!
//! ## The search is exact
//!
//! [`Encoder`](super::Encoder) tries a list of candidate roundings, a rule
//! tuned for 2,048 rows. Here every row is examined, through a factorization
//! that makes it cheap. Cut a rank vector into halves `(A, B)` of four ranks.
//! The rows of a class are a prefix of the `(cost, rho)` order, so for a fixed
//! `A` the admissible `B` are a prefix of the halves of one class in the same
//! order. The least error over the rows is then, for every Golay byte,
//!
//! ```text
//!   min over A of  errA[A][low nibble] + prefix-min over B of errB[B][high nibble]
//! ```
//!
//! and the `A` that share a prefix are reduced to their own minimum first.
//! [`Section::new`] derives the groups from the rows themselves and asserts
//! the prefix property; nothing about it is assumed. The sections are joined
//! over the 64 x 64-state trellis exactly, over both block parities. The point
//! returned is therefore a nearest Tetra-k point to `x / s`, up to a tie.

use super::rank::{cost, rank_class, unpack, val, MAX_RANK};
use super::trellis::{BRANCHES, GOLAY_STATES};
use super::{Fields, Tetra, CLASS_ROWS, N0_MIXED, SECTION};
use llvq_core::{Point, DIM};

/// Bits of a word outside its three rank fields: `p`, `r`, `s8`, `b1`, `b2`, `b3`.
pub const PATH_BITS: u32 = 14;

/// The widest rank field, Tetra's own.
pub const MAX_K: u32 = 11;

/// The best lattice scale of each member, in units of the source's standard
/// deviation: the codebook point is searched nearest to `x / (scale * sigma)`.
///
/// Read on i.i.d. Gaussian blocks: `ops/sub1bit/tetra_k_gauss.py` (its
/// absolute-scale search, treatment `b_point`) for `k` in 0..=7, 9 and 11,
/// geometric means of the neighbours for 8 and 10. The error is flat around
/// each: a step of 5 % moves it by less than 1 %.
pub const SIGMA_SCALE: [f64; MAX_K as usize + 1] =
    [0.5595, 0.5595, 0.5595, 0.5595, 0.5342, 0.5100, 0.4870, 0.4650, 0.4338, 0.4047, 0.3776, 0.3523];

/// The nibbles, the eight of even weight first: a Golay byte of the trio has
/// even weight, so its halves have equal parity and pair within one side.
const NIBBLES: [usize; 16] = [0, 3, 5, 6, 9, 10, 12, 15, 1, 2, 4, 7, 8, 11, 13, 14];

/// Bytes of even weight.
const EVEN: usize = 128;

/// Ranks a row can hold.
const NR: usize = MAX_RANK as usize + 1;

type Half = [u8; 4];

/// The fields of a Tetra-k word. `i1`, `i2` and `i3` are below `2^k`; `i2`
/// names class 1 from [`TetraK::n0`] on, as Tetra's does from `N0_MIXED`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KFields {
    pub p: u8,
    pub r: u8,
    pub s8: u8,
    pub b1: u8,
    pub i1: u16,
    pub b2: u8,
    pub i2: u16,
    pub b3: u8,
    pub i3: u16,
}

/// A block's code: its fields, its point in natural order, and the squared
/// distance of that point to `x / s`, in lattice units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KCode {
    pub fields: KFields,
    pub point: Point,
    pub dist: f64,
}

/// The first halves that admit one same prefix of second halves.
struct Group {
    /// Class of the whole row.
    q: usize,
    /// Members, as positions in [`Section::a`].
    a: Vec<u16>,
    /// Snapshot of the second halves' running minimum, in [`Section::cuts`].
    cut: usize,
}

/// One section's rows, `kept[q]` first rows of class `q`, factored in halves.
struct Section {
    kept: [usize; 2],
    a: Vec<Half>,
    groups: Vec<Group>,
    /// Second halves by class, each in `(cost, rho)` order.
    b: [Vec<Half>; 2],
    /// `(class, length)` of every prefix a group asks for, ascending.
    cuts: Vec<(usize, usize)>,
}

fn half_cost(h: &Half) -> u32 {
    h.iter().map(|&r| (2 * r as u32 + 1).pow(2)).sum()
}

fn half_class(h: &Half) -> usize {
    let mut rho = [0u32; SECTION];
    for (o, &r) in rho.iter_mut().zip(h) {
        *o = r as u32;
    }
    rank_class(&rho) as usize
}

fn halves(row: u32) -> (Half, Half) {
    let rho = unpack(row);
    (core::array::from_fn(|j| rho[j] as u8), core::array::from_fn(|j| rho[4 + j] as u8))
}

impl Section {
    fn new(rows: &[u32], kept: [usize; 2]) -> Self {
        let mut a: Vec<Half> = Vec::new();
        let mut b: [Vec<Half>; 2] = [Vec::new(), Vec::new()];
        let mut pairs: [Vec<(Half, Half)>; 2] = [Vec::new(), Vec::new()];
        for q in 0..2 {
            for &row in &rows[CLASS_ROWS * q..CLASS_ROWS * q + kept[q]] {
                let (ha, hb) = halves(row);
                a.push(ha);
                b[half_class(&hb)].push(hb);
                pairs[q].push((ha, hb));
            }
        }
        a.sort_unstable();
        a.dedup();
        for list in b.iter_mut() {
            list.sort_unstable_by_key(|h| (half_cost(h), *h));
            list.dedup();
        }
        let mut keyed: Vec<((usize, usize, usize), Vec<u16>)> = Vec::new();
        for (q, pairs) in pairs.iter().enumerate() {
            for (ia, ha) in a.iter().enumerate() {
                let mut mine: Vec<Half> = pairs.iter().filter(|p| p.0 == *ha).map(|p| p.1).collect();
                if mine.is_empty() {
                    continue;
                }
                mine.sort_unstable_by_key(|h| (half_cost(h), *h));
                let cb = q ^ half_class(ha);
                assert_eq!(mine[..], b[cb][..mine.len()], "the halves admitted by {ha:?} are not a prefix");
                let key = (q, cb, mine.len());
                match keyed.iter_mut().find(|(k, _)| *k == key) {
                    Some((_, v)) => v.push(ia as u16),
                    None => keyed.push((key, vec![ia as u16])),
                }
            }
        }
        let mut cuts: Vec<(usize, usize)> = keyed.iter().map(|((_, cb, n), _)| (*cb, *n)).collect();
        cuts.sort_unstable();
        cuts.dedup();
        let groups = keyed
            .into_iter()
            .map(|((q, cb, n), a)| Group { q, a, cut: cuts.iter().position(|c| *c == (cb, n)).expect("its own cut") })
            .collect();
        Self { kept, a, groups, b, cuts }
    }

    /// Least squared error for every even byte and class, `[class][lo * 8 + hi]`
    /// in the order of [`NIBBLES`]; infinity where the class holds no row.
    fn solve(&self, err: &Errors, work: &mut Work) {
        work.ea.clear();
        work.ea.extend(self.a.iter().map(|h| err.half(0, h)));
        work.snap.clear();
        let mut it = self.cuts.iter().peekable();
        for (cb, list) in self.b.iter().enumerate() {
            let mut run = [f64::INFINITY; 16];
            for (n, h) in list.iter().enumerate() {
                min_into(&mut run, &err.half(4, h));
                while it.next_if(|c| **c == (cb, n + 1)).is_some() {
                    work.snap.push(run);
                }
            }
        }
        debug_assert_eq!(work.snap.len(), self.cuts.len());
        work.best = [[f64::INFINITY; EVEN]; 2];
        for g in &self.groups {
            let mut lo = [f64::INFINITY; 16];
            for &i in &g.a {
                min_into(&mut lo, &work.ea[i as usize]);
            }
            let hi = &work.snap[g.cut];
            for (l, (&el, out)) in lo.iter().zip(work.best[g.q].chunks_exact_mut(8)).enumerate() {
                let side = &hi[l & 8..(l & 8) + 8];
                for (o, &eh) in out.iter_mut().zip(side) {
                    let e = el + eh;
                    *o = if e < *o { e } else { *o };
                }
            }
        }
    }

    /// Position within class `q` of the row nearest under one byte.
    fn row_of(&self, rows: &[u32], err: &Errors, byte: u8, q: usize) -> usize {
        let e: [&[f64; NR]; SECTION] = core::array::from_fn(|j| &err.t[j][(byte >> j & 1) as usize]);
        let mut best = (f64::INFINITY, 0usize);
        for (i, &row) in rows[CLASS_ROWS * q..CLASS_ROWS * q + self.kept[q]].iter().enumerate() {
            let d: f64 = e.iter().enumerate().map(|(j, t)| t[(row >> (4 * j) & 15) as usize]).sum();
            if d < best.0 {
                best = (d, i);
            }
        }
        best.1
    }
}

#[inline(always)]
fn min_into(a: &mut [f64; 16], b: &[f64; 16]) {
    for (x, &y) in a.iter_mut().zip(b) {
        *x = if y < *x { y } else { *x };
    }
}

/// `t[j][bit][rho]`: squared error of coordinate `j` at each value it can take.
struct Errors {
    t: [[[f64; NR]; 2]; SECTION],
}

impl Errors {
    fn new(target: &[f64], p: usize, vals: &[[f64; NR]; 4]) -> Self {
        Self { t: core::array::from_fn(|j| core::array::from_fn(|c| core::array::from_fn(|r| (target[j] - vals[p + 2 * c][r]).powi(2)))) }
    }

    /// Error of four ranks from coordinate `at`, per nibble of [`NIBBLES`].
    #[inline(always)]
    fn half(&self, at: usize, h: &Half) -> [f64; 16] {
        let e: [&[[f64; NR]; 2]; 4] = core::array::from_fn(|j| &self.t[at + j]);
        let r: [usize; 4] = core::array::from_fn(|j| h[j] as usize);
        let lo: [f64; 4] = core::array::from_fn(|b| e[0][b & 1][r[0]] + e[1][b >> 1][r[1]]);
        let hi: [f64; 4] = core::array::from_fn(|b| e[2][b & 1][r[2]] + e[3][b >> 1][r[3]]);
        core::array::from_fn(|i| lo[NIBBLES[i] & 3] + hi[NIBBLES[i] >> 2])
    }
}

struct Work {
    ea: Vec<[f64; 16]>,
    snap: Vec<[f64; 16]>,
    best: [[f64; EVEN]; 2],
}

/// Per-thread workspace. No allocation per block once warm.
pub struct KScratch {
    work: Work,
}

impl KScratch {
    pub fn new() -> Self {
        Self { work: Work { ea: Vec::new(), snap: Vec::new(), best: [[f64::INFINITY; EVEN]; 2] } }
    }
}

impl Default for KScratch {
    fn default() -> Self {
        Self::new()
    }
}

/// One member of the family. `Sync`: one instance serves every thread, each
/// with its own [`KScratch`].
pub struct TetraK {
    k: u32,
    n0: usize,
    tetra: Tetra,
    end: Section,
    mid: Section,
    vals: [[f64; NR]; 4],
    /// Position in `Work::best` of the two prefix and the two suffix bytes of a state.
    pre_ix: [[u8; 2]; GOLAY_STATES],
    suf_ix: [[u8; 2]; GOLAY_STATES],
    /// `into[s16]`: the sixteen `(s8, b2, position of the middle byte)` that reach it.
    into: Vec<[(u8, u8, u8); BRANCHES]>,
}

/// Position of an even byte in `Work::best`.
fn slot(byte: u8) -> u8 {
    let at = |n: u8| NIBBLES.iter().position(|&v| v == n as usize).expect("a nibble");
    let (l, h) = (at(byte & 15), at(byte >> 4));
    assert_eq!(l & 8, h & 8, "byte {byte:#04x} has odd weight");
    (l * 8 + (h & 7)) as u8
}

impl TetraK {
    /// # Panics
    /// If `k > 11`.
    pub fn new(k: u32) -> Self {
        assert!(k <= MAX_K, "k = {k}: the served table has 2^{MAX_K} rows a class");
        let tetra = Tetra::new();
        let rows = tetra.rows();
        let n = 1usize << k;
        // Merge the two classes, each already in `(cost, rho)` order.
        let key = |i: usize| (cost(&unpack(rows[i])), unpack(rows[i]));
        let mut n0 = 0usize;
        for taken in 0..n {
            let n1 = taken - n0;
            if n0 < CLASS_ROWS && (n1 == CLASS_ROWS || key(n0) < key(CLASS_ROWS + n1)) {
                n0 += 1;
            }
        }
        let end = Section::new(rows, [n, n]);
        let mid = Section::new(rows, [n0, n - n0]);
        let mut into: Vec<Vec<(u8, u8, u8)>> = vec![Vec::new(); GOLAY_STATES];
        for (s8, edges) in tetra.branches().iter().enumerate() {
            for (b2, &(byte, s16)) in edges.iter().enumerate() {
                into[s16 as usize].push((s8 as u8, b2 as u8, slot(byte)));
            }
        }
        Self {
            k,
            n0,
            end,
            mid,
            vals: core::array::from_fn(|o| core::array::from_fn(|r| val(o as u32, r as u32) as f64)),
            pre_ix: tetra.prefixes().map(|b| b.map(slot)),
            suf_ix: tetra.suffixes().map(|b| b.map(slot)),
            into: into.into_iter().map(|v| v.try_into().expect("sixteen branches reach a state")).collect(),
            tetra,
        }
    }

    pub fn k(&self) -> u32 {
        self.k
    }

    /// Bits of a word: `14 + 3k`. There is no gain bit.
    pub fn bits(&self) -> u32 {
        PATH_BITS + 3 * self.k
    }

    /// Class-0 rows among the `2^k` cheapest: the split of `i2`.
    pub fn n0(&self) -> usize {
        self.n0
    }

    /// The nearest codebook point to `x / s`, `x` in natural order.
    ///
    /// # Panics
    /// If `s` is not a positive finite number or `x` holds a non-finite one.
    pub fn encode_at_scale(&self, x: &[f64; DIM], s: f64, scratch: &mut KScratch) -> KCode {
        assert!(s > 0.0 && s.is_finite(), "scale {s} is not a positive finite number");
        assert!(x.iter().all(|v| v.is_finite()), "a non-finite coordinate has no nearest point");
        let order = self.tetra.order();
        let z: [f64; DIM] = core::array::from_fn(|j| x[order[j] as usize] / s);
        let work = &mut scratch.work;
        // (distance, fields with the rows still open, delta)
        let mut best = (f64::INFINITY, KFields::default(), 0usize);
        for p in 0..2usize {
            // e1[r][s8] and e3[class][s16]: the better byte of each state.
            let mut e1 = [[(0.0f64, 0u8); GOLAY_STATES]; 2];
            let mut e3 = e1;
            let states = |work: &Work, ix: &[[u8; 2]; GOLAY_STATES], e: &mut [[(f64, u8); GOLAY_STATES]; 2]| {
                for (row, best) in e.iter_mut().zip(&work.best) {
                    for (o, &[a, b]) in row.iter_mut().zip(ix) {
                        let (va, vb) = (best[a as usize], best[b as usize]);
                        *o = if vb < va { (vb, 1) } else { (va, 0) };
                    }
                }
            };
            self.end.solve(&Errors::new(&z[..SECTION], p, &self.vals), work);
            states(work, &self.pre_ix, &mut e1);
            self.end.solve(&Errors::new(&z[2 * SECTION..], p, &self.vals), work);
            states(work, &self.suf_ix, &mut e3);
            self.mid.solve(&Errors::new(&z[SECTION..2 * SECTION], p, &self.vals), work);
            for (s16, edges) in self.into.iter().enumerate() {
                for r in 0..2usize {
                    for delta in 0..2usize {
                        let (tail, b3) = e3[p ^ r ^ delta][s16];
                        for &(s8, b2, m) in edges {
                            let (head, b1) = e1[r][s8 as usize];
                            let d = head + work.best[delta][m as usize] + tail;
                            if d < best.0 {
                                let f = KFields { p: p as u8, r: r as u8, s8, b1, b2, b3, ..KFields::default() };
                                best = (d, f, delta);
                            }
                        }
                    }
                }
            }
        }
        let (_, mut f, delta) = best;
        assert!(best.0.is_finite(), "no path: every member holds the origin's row");
        let p = f.p as usize;
        let c1 = self.tetra.prefixes()[f.s8 as usize][f.b1 as usize];
        let (c2, s16) = self.tetra.branches()[f.s8 as usize][f.b2 as usize];
        let c3 = self.tetra.suffixes()[s16 as usize][f.b3 as usize];
        let rows = self.tetra.rows();
        let row = |set: &Section, at: usize, byte: u8, q: usize| set.row_of(rows, &Errors::new(&z[at..at + SECTION], p, &self.vals), byte, q);
        f.i1 = row(&self.end, 0, c1, f.r as usize) as u16;
        f.i2 = (row(&self.mid, SECTION, c2, delta) + delta * self.n0) as u16;
        f.i3 = row(&self.end, 2 * SECTION, c3, p ^ f.r as usize ^ delta) as u16;
        KCode { fields: f, point: self.decode(&f), dist: best.0 }
    }

    /// The Tetra fields of a Tetra-k word: the same point, in 47 bits.
    ///
    /// # Panics
    /// On a rank field of `2^k` or more.
    pub fn widen(&self, f: &KFields) -> Fields {
        assert!([f.i1, f.i2, f.i3].iter().all(|&i| (i as usize) < 1 << self.k), "a rank field is past {} bits", self.k);
        let i2 = if (f.i2 as usize) < self.n0 { f.i2 } else { (N0_MIXED - self.n0) as u16 + f.i2 };
        Fields { p: f.p, r: f.r, s8: f.s8, b1: f.b1, i1: f.i1, b2: f.b2, i2, b3: f.b3, i3: f.i3, gain: 0 }
    }

    /// The point of a word, in natural order.
    pub fn decode(&self, f: &KFields) -> Point {
        self.tetra.decode(self.widen(f).join())
    }

    /// The fields of a point in natural order; `None` unless it is a point of
    /// this member.
    pub fn fields_of(&self, point: &Point) -> Option<KFields> {
        let f = Fields::split(self.tetra.encode(point)?);
        let (n, i2) = (1usize << self.k, f.i2 as usize);
        let i2 = if i2 < N0_MIXED { (i2 < self.n0).then_some(i2) } else { Some(i2 - N0_MIXED + self.n0).filter(|&i| i < n) }?;
        ((f.i1 as usize) < n && (f.i3 as usize) < n).then_some(KFields {
            p: f.p,
            r: f.r,
            s8: f.s8,
            b1: f.b1,
            i1: f.i1,
            b2: f.b2,
            i2: i2 as u16,
            b3: f.b3,
            i3: f.i3,
        })
    }

    /// The slots of a word from bit 0, in Tetra's order: `(width, value)`.
    fn slots(&self, f: &KFields) -> [(u32, u16); 9] {
        let k = self.k;
        [(1, f.p as u16), (1, f.r as u16), (6, f.s8 as u16), (1, f.b1 as u16), (k, f.i1), (4, f.b2 as u16), (k, f.i2), (1, f.b3 as u16), (k, f.i3)]
    }

    /// The word on its [`Self::bits`] bits, the fields in Tetra's order.
    ///
    /// # Panics
    /// On a field wider than its slot.
    pub fn join(&self, f: &KFields) -> u64 {
        let (mut w, mut at) = (0u64, 0u32);
        for (width, v) in self.slots(f) {
            assert!((v as u64) >> width == 0, "{v} does not fit in {width} bits");
            w |= (v as u64) << at;
            at += width;
        }
        debug_assert_eq!(at, self.bits());
        w
    }

    /// Undo [`Self::join`]; bits past the word are ignored.
    pub fn split(&self, word: u64) -> KFields {
        let mut at = 0u32;
        let v: [u16; 9] = self.slots(&KFields::default()).map(|(width, _)| {
            let v = (word >> at) & ((1u64 << width) - 1);
            at += width;
            v as u16
        });
        KFields { p: v[0] as u8, r: v[1] as u8, s8: v[2] as u8, b1: v[3] as u8, i1: v[4], b2: v[5] as u8, i2: v[6], b3: v[7] as u8, i3: v[8] }
    }
}
