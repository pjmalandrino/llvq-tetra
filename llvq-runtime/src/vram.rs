//! The guard against Windows' silent spill of VRAM to system memory
//! ([`llvq_platform::vram`] decides, this module reads the card).
//!
//! Off Windows both functions return at once: there an allocation the card
//! cannot hold fails by itself, and the variable `LLVQ_SYSMEM_CHECK` is not
//! even read. On Windows they run on the CUDA device only. UNVERIFIED: no
//! Windows machine has run them (docs/windows.md, the checklist).

use llvq_llm::candle::Device;
use llvq_platform::vram::{self as v, Policy, Reading};

fn policy() -> anyhow::Result<Policy> {
    v::policy_from(std::env::var(v::ENV).ok().as_deref()).map_err(anyhow::Error::msg)
}

/// The card's free and total memory, `None` off CUDA.
#[cfg(llvq_cuda)]
fn reading(dev: &Device) -> anyhow::Result<Option<Reading>> {
    let Device::Cuda(d) = dev else { return Ok(None) };
    d.cuda_stream().context().bind_to_thread().map_err(|e| anyhow::anyhow!("bind: {e}"))?;
    let (free, total) = llvq_llm::candle::cuda_backend::cudarc::driver::result::mem_get_info()
        .map_err(|e| anyhow::anyhow!("cuMemGetInfo: {e}"))?;
    Ok(Some(Reading { free: free as u64, total: total as u64 }))
}

#[cfg(not(llvq_cuda))]
fn reading(_: &Device) -> anyhow::Result<Option<Reading>> {
    Ok(None)
}

/// Before the weights in `file` are loaded on `dev`: refused when they
/// cannot fit (policy `refuse`), a line on stderr when they barely do. The
/// file's size stands for the weights' size on the card.
pub fn before_load(dev: &Device, what: &str, file: &std::path::Path) -> anyhow::Result<()> {
    if !v::SILENT_SYSMEM_FALLBACK {
        return Ok(());
    }
    let p = policy()?;
    if p == Policy::Off {
        return Ok(());
    }
    if let Some(r) = reading(dev)? {
        let bytes = std::fs::metadata(file).map_err(|e| anyhow::anyhow!("{}: {e}", file.display()))?.len();
        if let Some(line) = v::before_load(r, bytes, p, what).map_err(anyhow::Error::msg)? {
            eprintln!("llvq: {line}");
        }
    }
    Ok(())
}

/// After load: a line for the load's log when what serving still allocates
/// may not fit. Never refuses.
pub fn after_load(dev: &Device, what: &str, lines: &mut Vec<String>) -> anyhow::Result<()> {
    if !v::SILENT_SYSMEM_FALLBACK {
        return Ok(());
    }
    let p = policy()?;
    if p == Policy::Off {
        return Ok(());
    }
    if let Some(r) = reading(dev)? {
        if let Some(line) = v::after_load(r, v::HEADROOM_AFTER_LOAD, p, what) {
            eprintln!("llvq: {line}");
            lines.push(line);
        }
    }
    Ok(())
}
