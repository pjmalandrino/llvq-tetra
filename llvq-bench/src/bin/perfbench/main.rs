//! The offline and load measurements of the 2026-11-28 performance scorecard,
//! as a repository command, so a regression can be measured without the
//! auditor's scratch instrument (`cardbench`). Same inputs, same seeds, same
//! digest function: a digest printed here is comparable with the card's.
//!
//! ```text
//! perfbench write <path> [layers]      synthetic Qwen3-4B-shaped sealed file, RANDOM WEIGHTS (default 36 layers)
//! perfbench sha <path>                 llvq_artifact::sha256::sha256_file throughput, GB/s
//! perfbench hrot [n] [--threads t]     Rotation::rotate_hessian_threads on n x n (default 9728), seconds
//! perfbench rows [d_out] [n]           rotate_weight_rows then unrotate_weight_rows (default 2560 x 9728), seconds
//! perfbench factdiff [n...]            GptqFactor::new against new_reference, bit by bit (default 512 1024);
//!                                      needs --features fast-linalg
//! ```
//!
//! Timed subcommands take `--rounds r` (default and minimum 5) and print the
//! 1-minute load before and after, one `ROUND` line per round and one
//! `RESULT` line: `RESULT <kind>` then `key value` pairs, with the median and
//! the range formed over the rounds (hard rule 7) and the label `measured`.
//! Which machine it was is the reader's to say.

mod fixture;

use std::io::Write;
use std::process::ExitCode;
use std::time::Instant;

use llvq_search::rotation::Rotation;

const USAGE: &str = "\
usage: perfbench <subcommand> [args] [--rounds r] [--threads t]

  write <path> [layers]    write a synthetic Qwen3-4B-shaped sealed file (default 36 layers).
                           RANDOM WEIGHTS: for timing loads only, never for a quality or a token claim.
  sha <path>               llvq_artifact::sha256::sha256_file throughput over <path>, GB/s
  hrot [n] [--threads t]   Rotation::rotate_hessian_threads on an n x n matrix (default n 9728,
                           t every core), seconds and output digest
  rows [d_out] [n]         rotate_weight_rows then unrotate_weight_rows (default 2560 x 9728),
                           seconds and output digest
  factdiff [n...]          GptqFactor::new (faer) against new_reference: bit equality, entries
                           differing, max |diff| (default 512 1024); needs --features fast-linalg

Timed subcommands run --rounds rounds (default and minimum 5) and print the median and the
range formed over the rounds. Every number printed is measured, on whatever machine ran it.";

const RANDOM_WARNING: &str = "WARNING: the weights in this file are RANDOM. It has the layout of the \
served Qwen3-4B object, for timing loads; it is never evidence for a quality or a token claim.";

/// Rounds below which a median and a range say nothing.
const MIN_ROUNDS: usize = 5;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let code = match Args::parse(&args) {
        Ok(a) => run(a),
        Err(e) if e == "help" => {
            println!("{USAGE}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("perfbench: {e}\n\n{USAGE}");
            ExitCode::from(2)
        }
    };
    std::io::stdout().flush().ok();
    code
}

struct Args {
    sub: String,
    pos: Vec<String>,
    rounds: usize,
    threads: Option<usize>,
}

impl Args {
    fn parse(raw: &[String]) -> Result<Self, String> {
        let mut pos = Vec::new();
        let (mut rounds, mut threads) = (MIN_ROUNDS, None);
        let mut it = raw.iter();
        while let Some(a) = it.next() {
            match a.as_str() {
                "--rounds" | "--threads" => {
                    let v = it.next().ok_or(format!("{a} needs a value"))?;
                    let n: usize = v.parse().map_err(|_| format!("{a} {v}: not a count"))?;
                    if a == "--rounds" {
                        if n < MIN_ROUNDS {
                            return Err(format!("--rounds {n}: at least {MIN_ROUNDS} (hard rule 7)"));
                        }
                        rounds = n;
                    } else {
                        if n == 0 {
                            return Err("--threads 0: at least 1".into());
                        }
                        threads = Some(n);
                    }
                }
                "-h" | "--help" => return Err("help".into()),
                s if s.starts_with('-') => return Err(format!("unknown option {s}")),
                _ => pos.push(a.clone()),
            }
        }
        if pos.is_empty() {
            return Err("no subcommand".into());
        }
        let sub = pos.remove(0);
        if threads.is_some() && sub != "hrot" {
            return Err(format!("--threads applies to hrot only, not {sub}"));
        }
        Ok(Self { sub, pos, rounds, threads })
    }

    /// Positional `i` as a count, or `default` when absent.
    fn count(&self, i: usize, default: usize) -> Result<usize, String> {
        match self.pos.get(i) {
            None => Ok(default),
            Some(s) => s.parse().map_err(|_| format!("{s}: not a count")),
        }
    }

    fn path(&self) -> Result<&str, String> {
        self.pos.first().map(String::as_str).ok_or(format!("{} needs a path", self.sub))
    }
}

fn run(a: Args) -> ExitCode {
    let r = match a.sub.as_str() {
        "write" => a.path().and_then(|p| Ok((p, a.count(1, 36)?))).and_then(|(p, l)| write(p, l)),
        "sha" => a.path().and_then(|p| sha(p, a.rounds)),
        "hrot" => a.count(0, 9728).and_then(|n| hrot(n, a.threads, a.rounds)),
        "rows" => a.count(0, 2560).and_then(|d| Ok((d, a.count(1, 9728)?))).and_then(|(d, n)| rows(d, n, a.rounds)),
        "factdiff" => {
            let ns: Result<Vec<usize>, String> =
                a.pos.iter().map(|s| s.parse().map_err(|_| format!("{s}: not a count"))).collect();
            ns.and_then(|ns| factdiff(if ns.is_empty() { vec![512, 1024] } else { ns }))
        }
        other => Err(format!("unknown subcommand {other}")),
    };
    match r {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) => {
            eprintln!("perfbench: {e}\n\n{USAGE}");
            ExitCode::from(2)
        }
    }
}

// ---------------------------------------------------------------------------
// shared helpers
// ---------------------------------------------------------------------------

/// The 1-, 5- and 15-minute load as `a,b,c`, or `unavailable` off Linux.
fn load() -> String {
    std::fs::read_to_string("/proc/loadavg")
        .ok()
        .map(|s| s.split_whitespace().take(3).collect::<Vec<_>>().join(","))
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unavailable".into())
}

/// Median (mean of the two middle values for an even count), min and max.
fn summary(v: &[f64]) -> (f64, f64, f64) {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    let m = s.len() / 2;
    let median = if s.len() % 2 == 1 { s[m] } else { (s[m - 1] + s[m]) / 2.0 };
    (median, s[0], s[s.len() - 1])
}

/// Runs `round` `rounds` times, each returning (value, digest), and prints the
/// load lines, one ROUND line per round and the RESULT line. False when the
/// digest moved between rounds: the timed path is then not deterministic and
/// its timing compares nothing.
fn timed(kind: &str, head: &str, unit: &str, rounds: usize, mut round: impl FnMut() -> (f64, String)) -> bool {
    let before = load();
    println!("load_before {before}");
    let mut vals = Vec::with_capacity(rounds);
    let mut digests: Vec<String> = Vec::new();
    for r in 0..rounds {
        let (v, d) = round();
        println!("ROUND {kind} round {r} {unit} {v:.6} digest {d}");
        std::io::stdout().flush().ok();
        vals.push(v);
        if !digests.contains(&d) {
            digests.push(d);
        }
    }
    let after = load();
    println!("load_after {after}");
    let (median, min, max) = summary(&vals);
    let stable = digests.len() == 1;
    println!(
        "RESULT {kind} {head} rounds {rounds} unit {unit} median {median:.6} min {min:.6} max {max:.6} range {:.6} \
         digest {} digest_stable {stable} label measured load_before {before} load_after {after}",
        max - min,
        digests.join(",")
    );
    if !stable {
        eprintln!("perfbench: the {kind} digest moved between rounds: {}", digests.join(" "));
    }
    stable
}

/// FNV-1a over the bit patterns: the scorecard's `digest_f64`, kept identical
/// so the two instruments can be compared.
fn fnv(h: &mut u64, x: u64) {
    *h = (*h ^ x).wrapping_mul(0x0000_0100_0000_01b3);
}

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;

fn digest_f64(v: &[f64]) -> u64 {
    let mut h = FNV_OFFSET;
    for x in v {
        fnv(&mut h, x.to_bits());
    }
    h
}

/// Uniform values in [-0.5, 0.5) from `SplitMix64(seed)`, the card's `fill`.
fn fill(v: &mut [f64], seed: u64) {
    let mut r = llvq_core::SplitMix64::new(seed);
    for x in v.iter_mut() {
        *x = r.next_f64() - 0.5;
    }
}

// ---------------------------------------------------------------------------
// subcommands
// ---------------------------------------------------------------------------

fn write(path: &str, layers: usize) -> Result<bool, String> {
    if layers == 0 {
        return Err("write: at least one layer".into());
    }
    println!("{RANDOM_WARNING}");
    eprintln!("{RANDOM_WARNING}");
    let t = Instant::now();
    let f = std::fs::File::create(path).map_err(|e| format!("{path}: {e}"))?;
    fixture::write(f, fixture::QWEN3_4B, layers).map_err(|e| format!("{path}: {e}"))?;
    let secs = t.elapsed().as_secs_f64();
    let bytes = std::fs::metadata(path).map_err(|e| format!("{path}: {e}"))?.len();
    let digest = llvq_artifact::sha256::sha256_file(std::path::Path::new(path)).map_err(|e| format!("{path}: {e}"))?;
    println!(
        "RESULT write path {path} layers {layers} bytes {bytes} seconds {secs:.3} sha256 {digest} \
         random_weights true label measured"
    );
    Ok(true)
}

fn sha(path: &str, rounds: usize) -> Result<bool, String> {
    let p = std::path::Path::new(path);
    let bytes = std::fs::metadata(p).map_err(|e| format!("{path}: {e}"))?.len();
    println!(
        "perfbench sha: llvq_artifact::sha256::sha256_file over {path} ({bytes} bytes), {rounds} rounds; \
         the first round may read from disk, the median is the page-cache figure"
    );
    let mut err = None;
    let ok = timed("sha", &format!("bytes {bytes}"), "gbps", rounds, || {
        let t = Instant::now();
        match llvq_artifact::sha256::sha256_file(p) {
            Ok(d) => (bytes as f64 / t.elapsed().as_secs_f64() / 1e9, d),
            Err(e) => {
                err = Some(e.to_string());
                (0.0, "error".into())
            }
        }
    });
    match err {
        Some(e) => Err(format!("{path}: {e}")),
        None => Ok(ok),
    }
}

/// The card's symmetric input: `fill(n * n, 7)` with the lower triangle
/// mirrored from the upper.
fn hrot_input(h: &mut [f64], n: usize) {
    fill(h, 7);
    for i in 0..n {
        for j in 0..i {
            h[i * n + j] = h[j * n + i];
        }
    }
}

fn hrot_once(rot: &Rotation, h: &mut [f64], n: usize, threads: usize) -> (f64, String) {
    hrot_input(h, n);
    let t = Instant::now();
    rot.rotate_hessian_threads(h, threads);
    (t.elapsed().as_secs_f64(), format!("{:016x}", digest_f64(h)))
}

fn hrot(n: usize, threads: Option<usize>, rounds: usize) -> Result<bool, String> {
    let all = std::thread::available_parallelism().map_or(1, |t| t.get());
    let threads = threads.unwrap_or(all);
    println!(
        "perfbench hrot: Rotation::rotate_hessian_threads, n {n}, {threads} threads ({all} available), \
         seed 0x5eed0001, {rounds} rounds"
    );
    let rot = Rotation::new(n, 0x5eed_0001);
    let mut h = vec![0.0f64; n * n];
    Ok(timed("hrot", &format!("n {n} threads {threads}"), "s", rounds, || hrot_once(&rot, &mut h, n, threads)))
}

/// Rotate then unrotate the card's `fill(d_out * n, 11)`; the digest is the
/// rotated matrix's then the restored one's, as the card prints it.
fn rows_once(rot: &Rotation, w: &mut [f64], d_out: usize) -> (f64, String) {
    fill(w, 11);
    let t = Instant::now();
    rot.rotate_weight_rows(w, d_out);
    let t1 = t.elapsed().as_secs_f64();
    let d1 = digest_f64(w);
    let t = Instant::now();
    rot.unrotate_weight_rows(w, d_out);
    let t2 = t.elapsed().as_secs_f64();
    (t1 + t2, format!("{d1:016x}{:016x}", digest_f64(w)))
}

fn rows(d_out: usize, n: usize, rounds: usize) -> Result<bool, String> {
    println!(
        "perfbench rows: rotate_weight_rows then unrotate_weight_rows, {d_out} x {n}, seed 0x5eed0002, {rounds} rounds"
    );
    let rot = Rotation::new(n, 0x5eed_0002);
    let mut w = vec![0.0f64; d_out * n];
    Ok(timed("rows", &format!("d_out {d_out} n {n}"), "s", rounds, || rows_once(&rot, &mut w, d_out)))
}

/// The card's SPD input: a Gram matrix of `n` Gaussian vectors of length `n`,
/// plus 0.05 on the diagonal.
#[cfg(feature = "fast-linalg")]
fn make_h(n: usize, seed: u64) -> Vec<f64> {
    let mut rng = llvq_core::SplitMix64::new(seed);
    let v: Vec<f64> = (0..n * n).map(|_| rng.next_gaussian()).collect();
    let mut h = vec![0.0f64; n * n];
    for i in 0..n {
        let vi = &v[i * n..(i + 1) * n];
        for j in i..n {
            let vj = &v[j * n..(j + 1) * n];
            let s: f64 = vi.iter().zip(vj).map(|(a, b)| a * b).sum::<f64>() / n as f64;
            h[i * n + j] = s;
            h[j * n + i] = s;
        }
        h[i * n + i] += 0.05;
    }
    h
}

#[cfg(feature = "fast-linalg")]
fn factdiff(ns: Vec<usize>) -> Result<bool, String> {
    use llvq_quant::linalg::GptqFactor;
    println!("perfbench factdiff: GptqFactor::new (faer) against new_reference, damping 1e-2, deterministic");
    let mut all = true;
    for n in ns {
        let h = make_h(n, 0xfac7 + n as u64);
        let fast = GptqFactor::new(&h, n, 1e-2).map_err(|e| format!("n {n}: {e}"))?;
        let slow = GptqFactor::new_reference(&h, n, 1e-2).map_err(|e| format!("n {n}: {e}"))?;
        let (mut worst, mut scale, mut differ) = (0.0f64, 0.0f64, 0usize);
        let (mut df, mut ds) = (FNV_OFFSET, FNV_OFFSET);
        for i in 0..n {
            for j in 0..n {
                let (a, b) = (fast.u(i, j), slow.u(i, j));
                fnv(&mut df, a.to_bits());
                fnv(&mut ds, b.to_bits());
                differ += usize::from(a.to_bits() != b.to_bits());
                worst = worst.max((a - b).abs());
                scale = scale.max(b.abs());
            }
        }
        all &= differ == 0;
        println!(
            "RESULT factdiff n {n} bit_identical {} entries_differing {differ} entries {} max_abs_diff {worst:.3e} \
             scale {scale:.3e} digest_new {df:016x} digest_reference {ds:016x} label measured",
            differ == 0,
            n * n
        );
    }
    println!("RESULT factdiff_all bit_identical_all {all} label measured");
    Ok(true)
}

/// Without the feature `GptqFactor::new` IS the reference: comparing it with
/// itself would print "bit identical" about nothing.
#[cfg(not(feature = "fast-linalg"))]
fn factdiff(_: Vec<usize>) -> Result<bool, String> {
    Err("factdiff compares faer with the in-house reference and this build has no faer; run \
         `cargo run --release -p llvq-bench --features fast-linalg --bin perfbench -- factdiff`"
        .into())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The digest function, the fill and the card's inputs at once. A drift in
    /// any of them makes every digest of this tool incomparable with the
    /// scorecard's.
    ///
    /// Two pins, one per system libm. `Rotation::new` draws its dense block
    /// from `SplitMix64::next_gaussian`, which calls `f64::ln` and `f64::cos`,
    /// that is the platform's libm, and libms are not bit-identical. The
    /// default arm is what `cardbench hrot 96`, `hrot 48` and `rows 4 96`
    /// printed on Linux x86_64 (glibc) on 2026-11-28; CI on Linux holds it.
    /// The macOS arm was read on 2026-12-06 on an Apple M3 Max (aarch64),
    /// in release and in debug alike. They differ where Apple's `cos` is one
    /// ulp below the correctly rounded value, which glibc returns: for `hrot
    /// 48` at x = 0.5736893364145131 (Apple 0x1.ae07f1ee6621ep-1, correct
    /// 0x1.ae07f1ee6621fp-1), for `rows 4 96` at x = 0.40642649134435593.
    /// No input of `hrot 96` hits such a case, so its pin is shared. An Intel
    /// Mac was never measured and takes the default pins until a run says otherwise.
    #[test]
    fn digests_match_the_scorecard() {
        let (hrot48, rows496) = if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            ("449dbec0a6d22d9a", "121a4db8a6051fed4b898f4b15c1051d")
        } else {
            ("4fc999dc9607859e", "1edf351fca787124494578dac5e05944")
        };
        for (n, want) in [(96, "b270ce983b4ad61c"), (48, hrot48)] {
            let rot = Rotation::new(n, 0x5eed_0001);
            let mut h = vec![0.0; n * n];
            for threads in [1, 3] {
                assert_eq!(hrot_once(&rot, &mut h, n, threads).1, want, "hrot n {n}, {threads} threads");
            }
        }
        let rot = Rotation::new(96, 0x5eed_0002);
        let mut w = vec![0.0; 4 * 96];
        assert_eq!(rows_once(&rot, &mut w, 4).1, rows496, "rows 4 96");
    }

    /// FNV-1a 64 over the f64 bit patterns, value computed independently.
    #[test]
    fn fnv_is_pinned() {
        assert_eq!(digest_f64(&[]), FNV_OFFSET);
        assert_eq!(digest_f64(&[1.0, -0.5]), 0x2d62_8807_b4eb_6fed);
    }

    #[test]
    fn summary_is_median_and_range() {
        assert_eq!(summary(&[5.0, 1.0, 3.0, 2.0, 4.0]), (3.0, 1.0, 5.0));
        assert_eq!(summary(&[4.0, 1.0, 3.0, 2.0]), (2.5, 1.0, 4.0));
    }

    #[test]
    fn arguments_refuse_what_they_cannot_honour() {
        let p = |s: &str| Args::parse(&s.split_whitespace().map(String::from).collect::<Vec<_>>());
        assert!(p("hrot --rounds 4").is_err());
        assert!(p("rows --threads 2").is_err());
        assert!(p("hrot --threads 0").is_err());
        assert!(p("hrot --bogus").is_err());
        let a = p("hrot 1024 --threads 2 --rounds 7").unwrap();
        assert_eq!((a.sub.as_str(), a.count(0, 0).unwrap(), a.threads, a.rounds), ("hrot", 1024, Some(2), 7));
    }
}
