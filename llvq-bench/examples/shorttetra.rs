//! Short Tetra: the Tetra word with its rank table cut to the first 2^k rows
//! of each class, k in {11, 9, 7, 5, 3, 1, 0}, measured on a Gaussian source.
//! A word is 14 + 3k bits (k = 11 is the shipped 47-bit label), plus 0 or 1
//! gain bit. The code is an instrument only: no library crate carries it.
//!
//! What it prints, per k and gain bits: the MSE per weight under the shipped
//! gain rule (norm centroids, `shipped`), under a global shrink of those
//! centroids fitted on the training blocks (`beta`, `shrunk`), under the
//! optimal free gain (`free`), the Shannon bound at the word's rate, and the
//! mean shell m of the chosen points.
//!
//! Two sanity gates, printed before the table:
//! 1. at k = 11 the search is compared with the production `Encoder` on the
//!    same blocks: the blocks where its t falls below production's are
//!    counted (0 expected at 32 scales; the scale grid is the only
//!    approximation, and production is not an exact nearest neighbour, so
//!    the search may exceed it), and the
//!    truncated decoder must agree with `Tetra::decode` on every chosen word;
//! 2. at k = 0, 1 (and 3 when `brute_k3_blocks` > 0) every word is enumerated,
//!    decoded and checked to be a distinct Leech point, and an exhaustive
//!    max-t over the enumeration checks the search block by block.
//!
//! Run: `cargo run --release -p llvq-bench --example shorttetra -- [n_train] [n_eval] [n_scales] [brute_k3_blocks]`
//! (defaults 1000 4000 32 0; the journal of 2026-11-29 used `1000 4000 32 200`).
//!
//! Truncation rule. End sections address rows `0..2^k` of their class (the
//! class table is sorted by (cost, rho), so this is a prefix). The middle
//! section addresses the first 2^k vectors OVERALL in (cost, rho) order, the
//! same derivation as the shipped mixed set: class-0 rows `0..N0(k)` then
//! class-1 rows `0..2^k - N0(k)`; N0(11) = 1240 = N0_MIXED is asserted.
//!
//! Search. For each scale s on a log grid, the exact nearest short-Tetra point
//! to x/s: per section, per pattern byte, per class, the best row of the
//! prefix by exhaustive scan (decomposable squared distance, two 4-coordinate
//! half tables), then the exact minimum over the 2 x 2 x 64 x 16 x 2
//! (p, r, s8, b2, delta) paths. Over scales, the point of largest
//! t = <x, y>/|y| is kept. The only approximation is the scale grid.

// The search indexes several tables by one section, class or rank at a time.
#![allow(clippy::needless_range_loop)]

use llvq_bench::{gauss_block, lloyd_max, nearest_centroid};
use llvq_core::{Leech, SplitMix64, DIM};
use llvq_search::tetra::{
    cost, rank_class, unpack, val, Encoder, Fields, Scratch, Tetra, CLASS_ROWS, N0_MIXED, SECTION,
};

const SEED: u64 = 0x0f1b_2026_0904;
const KS: [u32; 7] = [11, 9, 7, 5, 3, 1, 0];
const NK: usize = KS.len();
const Q: usize = 625; // 5^4 half rank vectors (ranks <= 4)

struct Short {
    order: [u32; DIM],
    prefixes: [[u8; 2]; 64],
    suffixes: [[u8; 2]; 64],
    branches: [[(u8, u8); 16]; 64],
    /// Per class: (lo, hi) half index of each row, and the unpacked ranks.
    half: [Vec<(u16, u16)>; 2],
    ranks: [Vec<[u32; SECTION]>; 2],
    /// N0(k) per k index.
    n0: [usize; NK],
    /// Checkpoint lengths per class, sorted, and for each k the checkpoint
    /// slot of: end length 2^k (both classes), middle class-0 length, middle class-1 length.
    cps: [Vec<usize>; 2],
    end_slot: [[usize; 2]; NK],
    mid_slot: [[usize; 2]; NK],
    /// Distinct bytes per section and byte -> slot.
    bytes: [Vec<u8>; 3],
    slot: [[usize; 256]; 3],
}

fn half_index(r: &[u32]) -> u16 {
    (r[0] + 5 * r[1] + 25 * r[2] + 125 * r[3]) as u16
}

impl Short {
    fn new(t: &Tetra) -> Self {
        let rows = t.rows();
        let mut half: [Vec<(u16, u16)>; 2] = [Vec::new(), Vec::new()];
        let mut ranks: [Vec<[u32; SECTION]>; 2] = [Vec::new(), Vec::new()];
        for c in 0..2 {
            for i in 0..CLASS_ROWS {
                let r = unpack(rows[CLASS_ROWS * c + i]);
                assert!(r.iter().all(|&v| v <= 4));
                assert_eq!(rank_class(&r) as usize, c);
                half[c].push((half_index(&r[0..4]), half_index(&r[4..8])));
                ranks[c].push(r);
            }
        }
        // Merge the two classes by (cost, rho): N0(n) = class-0 rows among the first n.
        let mut merged: Vec<(u32, [u32; SECTION], usize)> = Vec::new();
        for c in 0..2 {
            for r in &ranks[c] {
                merged.push((cost(r), *r, c));
            }
        }
        merged.sort();
        let mut n0 = [0usize; NK];
        for (ki, &k) in KS.iter().enumerate() {
            n0[ki] = merged[..1 << k].iter().filter(|m| m.2 == 0).count();
        }
        assert_eq!(n0[0], N0_MIXED, "N0(11) must be the shipped split");
        let mut cps: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
        for (ki, &k) in KS.iter().enumerate() {
            cps[0].push(1 << k);
            cps[1].push(1 << k);
            cps[0].push(n0[ki]);
            cps[1].push((1 << k) - n0[ki]);
        }
        for c in &mut cps {
            c.sort();
            c.dedup();
        }
        let pos = |c: usize, n: usize| cps[c].iter().position(|&v| v == n).unwrap();
        let mut end_slot = [[0; 2]; NK];
        let mut mid_slot = [[0; 2]; NK];
        for (ki, &k) in KS.iter().enumerate() {
            end_slot[ki] = [pos(0, 1 << k), pos(1, 1 << k)];
            mid_slot[ki] = [pos(0, n0[ki]), pos(1, (1 << k) - n0[ki])];
        }
        let prefixes = *t.prefixes();
        let suffixes = *t.suffixes();
        let branches = *t.branches();
        let mut bytes: [Vec<u8>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for s in 0..64 {
            bytes[0].extend_from_slice(&prefixes[s]);
            bytes[2].extend_from_slice(&suffixes[s]);
            for b in 0..16 {
                bytes[1].push(branches[s][b].0);
            }
        }
        let mut slot = [[usize::MAX; 256]; 3];
        for (sec, bs) in bytes.iter_mut().enumerate() {
            bs.sort();
            bs.dedup();
            for (i, &b) in bs.iter().enumerate() {
                slot[sec][b as usize] = i;
            }
        }
        Self {
            order: *t.order(),
            prefixes,
            suffixes,
            branches,
            half,
            ranks,
            n0,
            cps,
            end_slot,
            mid_slot,
            bytes,
            slot,
        }
    }

    /// Middle row of mixed index i2 under N0 = n0: (class, row in class).
    fn mid_row(n0: usize, i2: usize) -> (usize, usize) {
        if i2 < n0 {
            (0, i2)
        } else {
            (1, i2 - n0)
        }
    }

    /// The truncated decoder, trio order then natural order.
    fn decode(&self, ki: usize, f: &Fields) -> [i32; DIM] {
        let n0 = self.n0[ki];
        let c1 = self.prefixes[f.s8 as usize][f.b1 as usize];
        let (c2, s16) = self.branches[f.s8 as usize][f.b2 as usize];
        let c3 = self.suffixes[s16 as usize][f.b3 as usize];
        let r1 = self.ranks[f.r as usize][f.i1 as usize];
        let (d, i2) = Self::mid_row(n0, f.i2 as usize);
        let r2 = self.ranks[d][i2];
        let q = (f.p as usize ^ f.r as usize ^ d) & 1;
        let r3 = self.ranks[q][f.i3 as usize];
        let mut y = [0i32; DIM];
        for (k, (c, r)) in [(c1, r1), (c2, r2), (c3, r3)].into_iter().enumerate() {
            for j in 0..SECTION {
                let v = val(f.p as u32 + 2 * ((c >> j) & 1) as u32, r[j]);
                y[self.order[SECTION * k + j] as usize] = v;
            }
        }
        y
    }

    /// Exact nearest point to x/s per k; returns for each k (cost, fields).
    fn nearest(
        &self,
        xt: &[f64; DIM],
        s: f64,
        best: &mut [(f64, Fields); NK],
        lt: &mut Vec<f64>,
        sb: &mut Vec<(f64, u16)>,
    ) {
        let ncp = [self.cps[0].len(), self.cps[1].len()];
        for e in best.iter_mut() {
            e.0 = f64::INFINITY;
        }
        for p in 0..2u32 {
            // d[sec][j][cbit][rho]
            let mut d = [[[[0f64; 5]; 2]; SECTION]; 3];
            for sec in 0..3 {
                for j in 0..SECTION {
                    let z = xt[SECTION * sec + j] / s;
                    for cb in 0..2 {
                        for rho in 0..5 {
                            let v = val(p + 2 * cb as u32, rho as u32) as f64;
                            d[sec][j][cb][rho] = (v - z) * (v - z);
                        }
                    }
                }
            }
            // L[sec][h][nib][q]
            lt.clear();
            lt.resize(3 * 2 * 16 * Q, 0.0);
            for sec in 0..3 {
                for h in 0..2 {
                    for nib in 0..16usize {
                        let base = ((sec * 2 + h) * 16 + nib) * Q;
                        for qi in 0..Q {
                            let mut q = qi;
                            let mut acc = 0.0;
                            for i in 0..4 {
                                let rho = q % 5;
                                q /= 5;
                                acc += d[sec][4 * h + i][(nib >> i) & 1][rho];
                            }
                            lt[base + qi] = acc;
                        }
                    }
                }
            }
            // sb[sec][byteslot][class][cp] = (min, argmin)
            let stride_c = |c: usize| ncp[c];
            let per_byte = ncp[0] + ncp[1];
            sb.clear();
            sb.resize(3 * 256 * per_byte, (f64::INFINITY, 0));
            for sec in 0..3 {
                for (bi, &b) in self.bytes[sec].iter().enumerate() {
                    let lo = &lt[((sec * 2) * 16 + (b & 15) as usize) * Q..][..Q];
                    let hi = &lt[((sec * 2 + 1) * 16 + (b >> 4) as usize) * Q..][..Q];
                    for c in 0..2 {
                        let out = (sec * 256 + bi) * per_byte + if c == 0 { 0 } else { ncp[0] };
                        let mut m = (f64::INFINITY, 0u16);
                        let mut ci = 0;
                        // length 0 checkpoint
                        while ci < stride_c(c) && self.cps[c][ci] == 0 {
                            sb[out + ci] = m;
                            ci += 1;
                        }
                        for (i, &(l, h)) in self.half[c].iter().enumerate() {
                            let v = lo[l as usize] + hi[h as usize];
                            if v < m.0 {
                                m = (v, i as u16);
                            }
                            while ci < stride_c(c) && self.cps[c][ci] == i + 1 {
                                sb[out + ci] = m;
                                ci += 1;
                            }
                        }
                    }
                }
            }
            let get = |sec: usize, byte: u8, c: usize, cp: usize| -> (f64, u16) {
                let bi = self.slot[sec][byte as usize];
                sb[(sec * 256 + bi) * per_byte + if c == 0 { 0 } else { ncp[0] } + cp]
            };
            for ki in 0..NK {
                // e1[r][s8] = (cost, b1, i1); e3[q][s16]
                let mut e1 = [[(f64::INFINITY, 0u8, 0u16); 64]; 2];
                let mut e3 = [[(f64::INFINITY, 0u8, 0u16); 64]; 2];
                for c in 0..2 {
                    let cp = self.end_slot[ki][c];
                    for st in 0..64 {
                        for b in 0..2 {
                            let (v, i) = get(0, self.prefixes[st][b], c, cp);
                            if v < e1[c][st].0 {
                                e1[c][st] = (v, b as u8, i);
                            }
                            let (v, i) = get(2, self.suffixes[st][b], c, cp);
                            if v < e3[c][st].0 {
                                e3[c][st] = (v, b as u8, i);
                            }
                        }
                    }
                }
                for r in 0..2usize {
                    for s8 in 0..64 {
                        let a = e1[r][s8];
                        if a.0 == f64::INFINITY {
                            continue;
                        }
                        for b2 in 0..16 {
                            let (c2, s16) = self.branches[s8][b2];
                            for dl in 0..2usize {
                                let (v2, i2) = get(1, c2, dl, self.mid_slot[ki][dl]);
                                let q = (p as usize ^ r ^ dl) & 1;
                                let e = e3[q][s16 as usize];
                                let tot = a.0 + v2 + e.0;
                                if tot < best[ki].0 {
                                    let i2m = if dl == 0 { i2 } else { i2 + self.n0[ki] as u16 };
                                    best[ki] = (
                                        tot,
                                        Fields {
                                            p: p as u8,
                                            r: r as u8,
                                            s8: s8 as u8,
                                            b1: a.1,
                                            i1: a.2,
                                            b2: b2 as u8,
                                            i2: i2m,
                                            b3: e.1,
                                            i3: e.2,
                                            gain: 0,
                                        },
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

fn t_of(x: &[f64; DIM], y: &[i32; DIM]) -> f64 {
    let dot: f64 = x.iter().zip(y).map(|(&a, &b)| a * b as f64).sum();
    let nn: f64 = y.iter().map(|&b| (b * b) as f64).sum();
    if nn > 0.0 {
        dot / nn.sqrt()
    } else {
        f64::NEG_INFINITY
    }
}

fn norm2(y: &[i32; DIM]) -> i32 {
    y.iter().map(|v| v * v).sum()
}

/// Per block and per k: best t over the scale grid, and the m of the point.
fn search(
    sh: &Short,
    xs: &[[f64; DIM]],
    n_scales: usize,
    leech: &Leech,
    t11: &Tetra,
) -> Vec<[(f64, i32); NK]> {
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let chunk = xs.len().div_ceil(threads);
    let mut out = Vec::with_capacity(xs.len());
    std::thread::scope(|sc| {
        let hs: Vec<_> = xs
            .chunks(chunk)
            .map(|ch| {
                sc.spawn(move || {
                    let mut lt = Vec::new();
                    let mut sb = Vec::new();
                    let mut best = [(0.0, Fields::default()); NK];
                    ch.iter()
                        .map(|x| {
                            let xt: [f64; DIM] = core::array::from_fn(|j| x[sh.order[j] as usize]);
                            let nx = x.iter().map(|v| v * v).sum::<f64>().sqrt();
                            let mut res = [(f64::NEG_INFINITY, 0i32); NK];
                            for si in 0..n_scales {
                                // |y| target from 3 to 24, log grid
                                let rr = 3.0 * (8.0f64).powf(si as f64 / (n_scales - 1) as f64);
                                let s = nx / rr;
                                sh.nearest(&xt, s, &mut best, &mut lt, &mut sb);
                                for ki in 0..NK {
                                    let y = sh.decode(ki, &best[ki].1);
                                    let t = t_of(x, &y);
                                    if t > res[ki].0 {
                                        res[ki] = (t, norm2(&y));
                                        debug_assert!(leech.contains(&y));
                                        if ki == 0 {
                                            assert_eq!(
                                                t11.decode(best[ki].1.join()),
                                                y,
                                                "k=11 decoder disagrees"
                                            );
                                        }
                                    }
                                }
                            }
                            res
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        for h in hs {
            out.extend(h.join().unwrap());
        }
    });
    out
}

/// Every word of short Tetra at k (14 + 3k bits), decoded.
fn enumerate(sh: &Short, ki: usize) -> Vec<[i32; DIM]> {
    let k = KS[ki];
    let n = 1usize << k;
    let mut pts = Vec::with_capacity(1 << (14 + 3 * k));
    for p in 0..2u8 {
        for r in 0..2u8 {
            for s8 in 0..64u8 {
                for b1 in 0..2u8 {
                    for b2 in 0..16u8 {
                        for b3 in 0..2u8 {
                            for i1 in 0..n {
                                for i2 in 0..n {
                                    for i3 in 0..n {
                                        let f = Fields {
                                            p,
                                            r,
                                            s8,
                                            b1,
                                            i1: i1 as u16,
                                            b2,
                                            i2: i2 as u16,
                                            b3,
                                            i3: i3 as u16,
                                            gain: 0,
                                        };
                                        pts.push(sh.decode(ki, &f));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    pts
}

fn key(y: &[i32; DIM]) -> u128 {
    y.iter().fold(0u128, |a, &v| {
        assert!((-16..16).contains(&v));
        (a << 5) | (v + 16) as u128
    })
}

fn main() {
    let a: Vec<usize> = std::env::args()
        .skip(1)
        .filter_map(|s| s.parse().ok())
        .collect();
    let n_train = *a.first().unwrap_or(&1000);
    let n_eval = *a.get(1).unwrap_or(&4000);
    let n_scales = *a.get(2).unwrap_or(&32);
    let brute_k3 = *a.get(3).unwrap_or(&0);

    let tetra = Tetra::new();
    let leech = Leech::new();
    let sh = Short::new(&tetra);
    println!("shorttetra: seed {SEED:#x}, {n_train} training blocks, {n_eval} evaluation blocks (the next ones), {n_scales} scales");
    println!("N0(k) for k = {KS:?}: {:?}", sh.n0);
    println!(
        "distinct pattern bytes per section: {} {} {}",
        sh.bytes[0].len(),
        sh.bytes[1].len(),
        sh.bytes[2].len()
    );

    let mut rng = SplitMix64::new(SEED);
    let blocks: Vec<[f64; DIM]> = (0..n_train + n_eval)
        .map(|_| gauss_block(&mut rng))
        .collect();
    let xx: Vec<f64> = blocks
        .iter()
        .map(|x| x.iter().map(|v| v * v).sum())
        .collect();

    // Gate 2 and the small-k enumerations.
    let mut exact: Vec<(usize, Vec<[i32; DIM]>)> = Vec::new();
    for ki in [6usize, 5, 4] {
        let k = KS[ki];
        let t0 = std::time::Instant::now();
        let pts = enumerate(&sh, ki);
        let mut keys: Vec<u128> = pts.iter().map(key).collect();
        keys.sort_unstable();
        keys.dedup();
        let in_lattice = pts.iter().all(|y| leech.contains(y));
        let mut shells = std::collections::BTreeMap::new();
        for y in &pts {
            let n = norm2(y);
            assert_eq!(n % 16, 0);
            *shells.entry(n / 16).or_insert(0u64) += 1;
        }
        println!(
            "k={k}: {} words, {} distinct points, all in Leech: {in_lattice}, shells m: {:?} ({:.1}s)",
            pts.len(),
            keys.len(),
            shells,
            t0.elapsed().as_secs_f64()
        );
        if k <= 1 || brute_k3 > 0 {
            exact.push((ki, pts));
        }
    }

    // The search.
    let t0 = std::time::Instant::now();
    let res = search(&sh, &blocks, n_scales, &leech, &tetra);
    println!("search: {:.1}s", t0.elapsed().as_secs_f64());

    // Production encoder at k = 11 on the same blocks.
    let enc = Encoder::new(&tetra);
    let mut scratch = Scratch::new();
    let prod_t: Vec<f64> = blocks
        .iter()
        .map(|x| enc.encode(x, &mut scratch).t)
        .collect();

    let norms_tr: Vec<f64> = (0..n_train).map(|i| xx[i].sqrt()).collect();
    let cents = [lloyd_max(&norms_tr, 0, 60), lloyd_max(&norms_tr, 1, 60)];
    println!(
        "norm centroids: 0 bits {:?}, 1 bit {:?}",
        cents[0], cents[1]
    );

    let ev = n_train..n_train + n_eval;
    let tr = 0..n_train;
    let d = DIM as f64;
    let metrics = |ts: &dyn Fn(usize) -> f64, g: usize| -> (f64, f64, f64, f64) {
        let c = &cents[g];
        let gain = |i: usize| c[nearest_centroid(c, xx[i].sqrt())];
        // shrink fitted on training: beta = sum g t / sum g^2
        let num: f64 = tr.clone().map(|i| gain(i) * ts(i)).sum();
        let den: f64 = tr.clone().map(|i| gain(i) * gain(i)).sum();
        let beta = num / den;
        let n = n_eval as f64 * d;
        let shipped: f64 = ev
            .clone()
            .map(|i| xx[i] - 2.0 * gain(i) * ts(i) + gain(i).powi(2))
            .sum::<f64>()
            / n;
        let shrunk: f64 = ev
            .clone()
            .map(|i| xx[i] - 2.0 * beta * gain(i) * ts(i) + (beta * gain(i)).powi(2))
            .sum::<f64>()
            / n;
        let free: f64 = ev.clone().map(|i| xx[i] - ts(i).powi(2)).sum::<f64>() / n;
        (shipped, beta, shrunk, free)
    };

    println!("\ngate 1, k=11, 1 gain bit, same blocks:");
    let (s_p, b_p, sh_p, f_p) = metrics(&|i| prod_t[i], 1);
    println!("  production encoder: shipped {s_p:.5}  shrink {b_p:.4} -> {sh_p:.5}  free {f_p:.5}");
    let (s_m, b_m, sh_m, f_m) = metrics(&|i| res[i][0].0, 1);
    println!("  this search:        shipped {s_m:.5}  shrink {b_m:.4} -> {sh_m:.5}  free {f_m:.5}");
    let worse = ev
        .clone()
        .filter(|&i| res[i][0].0 < prod_t[i] - 1e-12)
        .count();
    let better = ev
        .clone()
        .filter(|&i| res[i][0].0 > prod_t[i] + 1e-12)
        .count();
    println!(
        "  blocks where this search's t is below production: {worse}, above: {better}, of {n_eval}"
    );

    // Exact max-t by brute force for the enumerated k.
    for (ki, pts) in &exact {
        let nb = if KS[*ki] <= 1 {
            n_eval
        } else {
            brute_k3.min(n_eval)
        };
        let inv: Vec<f64> = pts.iter().map(|y| 1.0 / (norm2(y) as f64).sqrt()).collect();
        let pf: Vec<[f32; DIM]> = pts
            .iter()
            .map(|y| core::array::from_fn(|j| y[j] as f32))
            .collect();
        let idx: Vec<usize> = ev.clone().take(nb).collect();
        let chunk = idx.len().div_ceil(4);
        let mut tex: Vec<f64> = Vec::new();
        std::thread::scope(|sc| {
            let hs: Vec<_> = idx
                .chunks(chunk)
                .map(|ch| {
                    let (pf, inv, blocks) = (&pf, &inv, &blocks);
                    sc.spawn(move || {
                        ch.iter()
                            .map(|&i| {
                                let x: [f32; DIM] = core::array::from_fn(|j| blocks[i][j] as f32);
                                let mut best = (f32::NEG_INFINITY, 0usize);
                                for (n, y) in pf.iter().enumerate() {
                                    if inv[n].is_infinite() {
                                        continue;
                                    }
                                    let mut dot = 0f32;
                                    for j in 0..DIM {
                                        dot += x[j] * y[j];
                                    }
                                    let t = dot * inv[n] as f32;
                                    if t > best.0 {
                                        best = (t, n);
                                    }
                                }
                                // exact recompute in f64
                                let y: [i32; DIM] = core::array::from_fn(|j| pf[best.1][j] as i32);
                                t_of(&blocks[i], &y)
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            for h in hs {
                tex.extend(h.join().unwrap());
            }
        });
        let below = idx
            .iter()
            .zip(&tex)
            .filter(|(&i, &t)| res[i][*ki].0 < t - 1e-9)
            .count();
        let mf: f64 = idx
            .iter()
            .map(|&i| xx[i] - res[i][*ki].0.powi(2))
            .sum::<f64>()
            / (nb as f64 * d);
        let me: f64 = idx
            .iter()
            .zip(&tex)
            .map(|(&i, &t)| xx[i] - t * t)
            .sum::<f64>()
            / (nb as f64 * d);
        println!(
            "exact check k={}: {nb} eval blocks, search below exact max-t on {below}; free-gain MSE search {mf:.5} vs exact {me:.5} ({:+.3}%)",
            KS[*ki],
            100.0 * (mf / me - 1.0)
        );
    }

    println!("\n  k  g   bits  b/dim       points     shipped   beta  shrunk      free   Shannon   mean m");
    for (ki, &k) in KS.iter().enumerate() {
        let mean_m: f64 =
            ev.clone().map(|i| res[i][ki].1 as f64 / 16.0).sum::<f64>() / n_eval as f64;
        for g in 0..2usize {
            let bits = 14 + 3 * k + g as u32;
            let rate = bits as f64 / d;
            let (s, b, shr, f) = metrics(&|i| res[i][ki].0, g);
            println!(
                "{k:3} {g:2} {bits:6} {rate:6.3} {:>12} {s:10.5} {b:6.4} {shr:7.5} {f:9.5} {:9.5} {mean_m:8.2}",
                format!("2^{}", 14 + 3 * k),
                (2f64).powf(-2.0 * rate)
            );
        }
    }
}
