//! `inkint4`: the int4 g128 experts of the four FP8 layers of Inkling 2 Mini,
//! the `int4/Lxx` directories of the larger sizes (LLVQ_M to LLVQ_XXL).
//!
//! ```text
//! inkint4 write <native.safetensors> <out_dir> <layer>...
//! inkint4 check <out_dir> <curve int4 dir> <layer>...
//! ```
//!
//! `write` decodes each expert of each layer from the native checkpoint (the
//! MXFP8 decode of `inkling::loader`, the values of the reference), splits
//! `w13` into gate and up, and writes each matrix as an int4 g128 record by
//! `sealed::int4_record`, the rule of `quantize_affine` that `curve.py int4`
//! applies in torch: the value rounded to f16, the group's minimum as bias and
//! its range over 15 as scale, both rounded to f16, groups of 128 along the
//! input. Out: `<out_dir>/Lxx/codes/eNNN.llvqrec` (gate, up, down) and
//! `<out_dir>/Lxx/VERIFIED`, the conventions of a lattice layer.
//!
//! `check` decodes every record of `<out_dir>` through the engine's own
//! source (`expert_files::Int4Layer`) and compares it value by value, bit for
//! bit, with the reconstructions `curve.py int4` writes
//! (`<curve int4 dir>/Lxx/w13_hat.f32` `[E, 2I, H]` and `w2_hat.f32`
//! `[E, H, I]`, raw little-endian f32). It prints the counts and fails on any
//! difference.

use anyhow::{bail, ensure, Context, Result};
use candle_core::{Device, Tensor};
use llvq_llm::inkling::expert_codes::record_name;
use llvq_llm::inkling::expert_files::Int4Layer;
use llvq_llm::inkling::loader::NativeCheckpoint;
use rayon::prelude::*;
use std::io::Read;
use std::path::{Path, PathBuf};

fn layers(a: &[String]) -> Result<Vec<usize>> {
    ensure!(!a.is_empty(), "no layer named");
    a.iter().map(|s| s.parse::<usize>().with_context(|| format!("layer {s:?}"))).collect()
}

fn write(native: &Path, out: &Path, ls: &[usize]) -> Result<()> {
    let ck = NativeCheckpoint::open(native)?;
    for &l in ls {
        let t = std::time::Instant::now();
        let ex = ck.experts(l)?;
        ensure!(ex.w13.is_mxfp8(), "layer {l}: NVFP4; the int4 form is written for the FP8 layers only");
        let (h, i2) = (ex.w13.cols, ex.w13.rows);
        let i = i2 / 2;
        let dir = out.join(format!("L{l:02}"));
        ensure!(!dir.exists(), "{}: exists", dir.display());
        let tmp = out.join(format!("L{l:02}.tmp"));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(tmp.join("codes"))?;
        let bytes: u64 = (0..ex.count())
            .into_par_iter()
            .map(|e| -> Result<u64> {
                let (gu, down) = ex.dequant(e);
                let gate = Tensor::from_slice(&gu[..i * h], (i, h), &Device::Cpu)?;
                let up = Tensor::from_slice(&gu[i * h..], (i, h), &Device::Cpu)?;
                let down = Tensor::from_vec(down, (h, i), &Device::Cpu)?;
                let mut b = Vec::new();
                for (mat, t) in [("gate", &gate), ("up", &up), ("down", &down)] {
                    let q = llvq_llm::sealed::int4_record(&record_name(l, e, mat), t)?;
                    llvq_artifact::write_record(&mut b, llvq_llm::inkseal::VERSION, &llvq_artifact::Record::Int4(q))?;
                }
                std::fs::write(tmp.join(format!("codes/e{e:03}.llvqrec")), &b)?;
                Ok(b.len() as u64)
            })
            .sum::<Result<u64>>()?;
        // No path in it: the file is published inside the layer's archive.
        std::fs::write(tmp.join("VERIFIED"), format!("int4 g128 of layer {l}, {} experts, from the native checkpoint\n", ex.count()))?;
        std::fs::rename(&tmp, &dir)?;
        println!("L{l:02}: {} experts, {bytes} bytes of records, {:.1} s", ex.count(), t.elapsed().as_secs_f64());
    }
    Ok(())
}

/// `n` f32 values of `f`, little-endian.
fn read_f32(f: &mut std::fs::File, n: usize) -> Result<Vec<f32>> {
    let mut b = vec![0u8; 4 * n];
    f.read_exact(&mut b)?;
    Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

fn check(out: &Path, curve: &Path, ls: &[usize]) -> Result<()> {
    let (mut values, mut diffs) = (0u64, 0u64);
    for &l in ls {
        let dir = out.join(format!("L{l:02}"));
        // The engine's source, with the shapes of the reconstructions on disk.
        let w2_path = curve.join(format!("L{l:02}/w2_hat.f32"));
        let w13_path = curve.join(format!("L{l:02}/w13_hat.f32"));
        let (h, i, experts) = (2304usize, 1152usize, 128usize);
        ensure!(
            std::fs::metadata(&w13_path).with_context(|| w13_path.display().to_string())?.len() == (4 * experts * 2 * i * h) as u64
                && std::fs::metadata(&w2_path).with_context(|| w2_path.display().to_string())?.len() == (4 * experts * h * i) as u64,
            "layer {l}: the reconstructions are not [128, 2304, 2304] and [128, 2304, 1152] f32"
        );
        let src = Int4Layer::load(&dir, l, experts, h, i)?;
        let (mut f13, mut f2) = (std::fs::File::open(&w13_path)?, std::fs::File::open(&w2_path)?);
        let (mut lv, mut ld) = (0u64, 0u64);
        for e in 0..experts {
            let (gu, down) = src.dequant(e);
            let (w13, w2) = (read_f32(&mut f13, 2 * i * h)?, read_f32(&mut f2, h * i)?);
            for (a, b) in gu.iter().zip(&w13).chain(down.iter().zip(&w2)) {
                lv += 1;
                if a.to_bits() != b.to_bits() {
                    if ld < 5 {
                        eprintln!("L{l:02} e{e:03}: {a} against {b}");
                    }
                    ld += 1;
                }
            }
        }
        println!("L{l:02}: {lv} values compared, {ld} differ ({} bytes of records)", src.bytes());
        values += lv;
        diffs += ld;
    }
    println!("total: {values} values compared, {diffs} differ");
    if diffs > 0 {
        bail!("{diffs} values differ");
    }
    Ok(())
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    match a.first().map(String::as_str) {
        Some("write") if a.len() >= 4 => write(&PathBuf::from(&a[1]), &PathBuf::from(&a[2]), &layers(&a[3..])?),
        Some("check") if a.len() >= 4 => check(&PathBuf::from(&a[1]), &PathBuf::from(&a[2]), &layers(&a[3..])?),
        _ => bail!("usage: inkint4 write <native.safetensors> <out_dir> <layer>... | inkint4 check <out_dir> <curve int4 dir> <layer>..."),
    }
}
