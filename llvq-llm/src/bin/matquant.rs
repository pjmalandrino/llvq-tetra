//! `matquant`: quantize externally supplied `(W, H)` pairs under one arm and
//! write the dense reconstructions (prereg LEWM-G, §3).
//!
//! ```text
//! matquant --arm <tetra|leech1c12|gptq2g192|gptq2g64|gptq3g64|scalar2g192loop|scalar2g64loop|identity|tetrak0..tetrak10> \
//!          --in <pairs.safetensors> --out <recon.safetensors> [--seed <u64>]
//! ```
//!
//! The input, the rotation seed rule, the rate accounting and the sidecar
//! `<out>.json` are documented in [`llvq_llm::matquant`]. Threads from
//! `LLVQ_THREADS`, else ncpu − 4. `--seed` defaults to 0.

use anyhow::{bail, Context, Result};
use llvq_llm::matquant::{run, sidecar_path, Arm};
use std::path::PathBuf;

fn main() -> Result<()> {
    let mut arm = None;
    let mut input = None;
    let mut output = None;
    let mut seed = 0u64;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut val = || args.next().with_context(|| format!("{a} needs a value"));
        match a.as_str() {
            "--arm" => arm = Some(Arm::parse(&val()?)?),
            "--in" => input = Some(PathBuf::from(val()?)),
            "--out" => output = Some(PathBuf::from(val()?)),
            "--seed" => {
                let v = val()?;
                seed = v.parse().with_context(|| format!("--seed {v:?}: not a u64"))?;
            }
            other => bail!(
                "unknown argument {other:?}; usage: matquant --arm <tetra|leech1c12|gptq2g192|gptq2g64|gptq3g64|scalar2g192loop|scalar2g64loop|identity|tetrak0..tetrak10> \
                 --in <file.safetensors> --out <file.safetensors> [--seed <u64>]"
            ),
        }
    }
    let arm = arm.context("--arm is required")?;
    let input = input.context("--in is required")?;
    let output = output.context("--out is required")?;
    let threads = llvq_llm::eval::env_threads(
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8).saturating_sub(4).max(1),
    )?;
    eprintln!(
        "matquant: arm {} ({:?}), base seed {seed}, {threads} threads, fast-linalg {}",
        arm.name(),
        arm.method(),
        cfg!(feature = "fast-linalg")
    );
    let t0 = std::time::Instant::now();
    let doc = run(&input, &output, arm, seed, threads, |l| println!("{l}"))?;
    let t = &doc["totals"];
    println!(
        "total {} matrices, {} weights ({} tail), bpw {:.4} (coded {:.4}), mean rel_fro {:.5}, mean proxy_rel {:.5}, {:.1} s",
        t["matrices"],
        t["weights"],
        t["tail_weights"],
        t["bpw"].as_f64().unwrap_or(f64::NAN),
        t["bpw_coded"].as_f64().unwrap_or(f64::NAN),
        t["mean_rel_fro"].as_f64().unwrap_or(f64::NAN),
        t["mean_proxy_rel"].as_f64().unwrap_or(f64::NAN),
        t0.elapsed().as_secs_f64()
    );
    eprintln!("wrote {} and {}", output.display(), sidecar_path(&output).display());
    Ok(())
}
