//! The commit of a rows pass in one launch on CUDA (lever [`super::PassLevers::fused_commit`], served by `llvq serve`
//! since D19, off on every other door): the table [`super::commit_table::plan`] builds from the pass's visits,
//! uploaded, then `ink_ring_commit` (`kernels/ink_commit.cu`) once over it, in place of the 192 launches of
//! `ad_kv_commit` and `glue_ring_commit`.
//! Its own NVRTC unit ([`super::units::COMMIT_CU`]): nothing of the served units moves when it is compiled.
//!
//! What proves the bits: `llvq-cuda/tests/ink_commit_matches_served.rs` runs the kernel text once over a table that
//! [`super::commit_table::plan`] built, against the served launches, on the host, with mutants; the tests of
//! `commit_table.rs` replay the plan over 48 mock visits against what `n` one-row steps leave. What only the card
//! tests: the addresses this file reads from the live buffers ([`Inkling::commit_rows`], `inkrun --rows-ab`'s
//! commit check and the token gate of `--spec`).

use candle_core::cuda_backend::cudarc::driver::{CudaFunction, CudaStream, DevicePtr, LaunchConfig, PushKernelArg};
use candle_core::{DType, Result, Storage, Tensor};
use std::sync::{Arc, OnceLock};

use super::commit_table::{CommitTable, SrcAt, COMMIT_TG};

/// `t` as a source of the fused commit's table: the address of its first float on `stream` and its element count.
/// An f32 tensor on the CUDA device, contiguous; the caller holds it until the launch has run.
pub fn src_at(t: &Tensor, stream: &Arc<CudaStream>) -> Result<SrcAt> {
    if t.dtype() != DType::F32 || !t.is_contiguous() {
        candle_core::bail!("fused commit: a source of {:?}, contiguous {}", t.dtype(), t.is_contiguous());
    }
    let (g, layout) = t.storage_and_layout();
    let Storage::Cuda(c) = &*g else { candle_core::bail!("fused commit: a source not on the CUDA device") };
    let addr = c.as_cuda_slice::<f32>()?.device_ptr(stream).0 + 4 * layout.start_offset() as u64;
    Ok(SrcAt { addr, floats: t.elem_count() })
}

struct CommitKernel {
    f: CudaFunction,
    _module: llvq_cuda::gpu::Cuda,
}

// One device a process, as the pick unit (`pick_cuda.rs`): the module is bound to the stream of the first call, and
// a compile error stays for the process.
static COMMIT: OnceLock<std::result::Result<CommitKernel, String>> = OnceLock::new();

/// Run every copy of `table` in one launch on `stream`. Nothing for an empty table, as the served commit of 0 rows.
/// The rings and sources the table names must stay allocated until the launch has run: the caller holds them (the
/// slots and the pass's pending tensors), and any free is ordered after the launch on the stream.
pub fn launch(stream: &Arc<CudaStream>, table: &CommitTable) -> Result<()> {
    if table.is_empty() {
        return Ok(());
    }
    let k = COMMIT
        .get_or_init(|| {
            let src = llvq_cuda::gpu::KernelSource::new(&[super::units::COMMIT_CU]);
            println!("NVRTC commit unit: {} bytes, sha256 {}", src.text.len(), src.sha256);
            let module = llvq_cuda::gpu::Cuda::on_stream(stream.clone(), &src)?;
            Ok(CommitKernel { f: module.func("ink_ring_commit")?, _module: module })
        })
        .as_ref()
        .map_err(|e| candle_core::Error::msg(format!("fused commit: {e}")))?;
    let words = table.words().map_err(candle_core::Error::msg)?;
    let entries = table.len() as u32;
    let bpe = table.blocks_per_entry();
    let blocks = table.len() * bpe;
    if blocks > i32::MAX as usize {
        candle_core::bail!("fused commit: {blocks} blocks");
    }
    let bpe = bpe as u32;
    // One stream-ordered upload; the slice is freed after the launch, on the same stream.
    let t = stream.clone_htod(&words).map_err(|e| candle_core::Error::msg(format!("fused commit: upload: {e}")))?;
    let cfg = LaunchConfig { grid_dim: (blocks as u32, 1, 1), block_dim: (COMMIT_TG as u32, 1, 1), shared_mem_bytes: 0 };
    let mut b = stream.launch_builder(&k.f);
    b.arg(&t);
    b.arg(&entries);
    b.arg(&bpe);
    let probe = super::probe_begin(|| stream.synchronize().is_ok());
    super::count_launch();
    // SAFETY: the launch contract of `fused_cuda`: L1, the parameters are `ink_ring_commit`'s (table, entries, bpe);
    // L2, the table slice lives to the end of this function and its free is ordered after the launch on `stream`,
    // and the rings and sources are held by the caller (see above); L3, the table holds `entries` descriptors of
    // COMMIT_WORDS words, and `CommitTable::push` checked each descriptor's ring and source extents against the
    // buffers the caller described (`commit_table::Visit`), which this function does not re-derive.
    unsafe { b.launch(cfg) }.map_err(|e| candle_core::Error::msg(format!("ink_ring_commit: {e}")))?;
    super::probe_end(probe, "ink-ring-commit", || stream.synchronize().is_ok());
    drop(t);
    Ok(())
}
