//! The target's pick on the host: the first maximum of each row of logits read back as f32. Every greedy loop of the
//! crate picks this way, so equal logits give equal tokens whatever the loop.

use candle_core::{DType, Device, Result, Tensor};

/// The first maximum of a row.
pub fn first_max(v: &[f32]) -> u32 {
    let (mut best, mut at) = (f32::NEG_INFINITY, 0usize);
    for (i, &x) in v.iter().enumerate() {
        if x > best {
            best = x;
            at = i;
        }
    }
    at as u32
}

/// The logits as rows on the host, f32.
fn host_rows(logits: &Tensor) -> Result<Vec<Vec<f32>>> {
    let l = logits.to_dtype(DType::F32)?.to_device(&Device::Cpu)?;
    let l = if l.rank() == 1 { l.unsqueeze(0)? } else { l };
    l.to_vec2::<f32>()
}

/// Every row's first maximum, the logits read to the host.
pub fn host_picks(logits: &Tensor) -> Result<Vec<u32>> {
    Ok(host_rows(logits)?.iter().map(|r| first_max(r)).collect())
}

/// Every row's first maximum and its margin over the second largest logit.
pub fn host_picks_margins(logits: &Tensor) -> Result<Vec<(u32, f32)>> {
    Ok(host_rows(logits)?
        .iter()
        .map(|r| {
            let t = first_max(r);
            let second = r.iter().enumerate().filter(|&(i, _)| i != t as usize).map(|(_, &x)| x).fold(f32::NEG_INFINITY, f32::max);
            (t, r[t as usize] - second)
        })
        .collect())
}

/// Row `i` of a logits tensor (`[rows, vocab]`, or `[vocab]` for row 0) on the host as f32: what sampled decoding
/// reads of a row ([`super::Target::rows_logits`]).
pub fn host_row(logits: &Tensor, i: usize) -> Result<Vec<f32>> {
    let l = if logits.rank() == 1 { logits.unsqueeze(0)? } else { logits.clone() };
    l.narrow(0, i, 1)?.to_dtype(DType::F32)?.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()
}
