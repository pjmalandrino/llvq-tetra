//! The greedy pick on the card (lever [`super::Levers::device_pick`], off by default): every row's first maximum of
//! the logits by `kernels/ink_pick.cu`, so a step reads one `u32` a row back to the host instead of a row of 200,058
//! f32 (0.8 MB). Its own NVRTC unit: nothing of the served units moves when it is compiled.
//!
//! The kernel reduces a key per element whose maximum is [`crate::decode::pick::first_max`]'s choice; [`key`] is its
//! host replay, and the tests check that the replay picks what `first_max` picks on rows built to break it (ties,
//! signed zeros, NaN, infinities). The kernel itself runs on a card only: the card job's identity gate is its test.

/// The key of value `v` at index `i`: its maximum over a row is the row's first maximum. Larger values first, equal
/// values by the smaller index; -0 is +0; a NaN is below every number.
pub fn key(v: f32, i: u32) -> u64 {
    if v.is_nan() {
        return 0;
    }
    let mut b = v.to_bits();
    if b == 0x8000_0000 {
        b = 0;
    }
    let o = if b & 0x8000_0000 != 0 { !b } else { b | 0x8000_0000 };
    ((o as u64) << 32) | (0xFFFF_FFFF - i) as u64
}

/// The row's pick by the keys, every thread starting from the key of -inf at index 0 as `pk_first_max` does.
pub fn key_first_max(row: &[f32]) -> u32 {
    let best = row.iter().enumerate().map(|(i, &v)| key(v, i as u32)).fold(key(f32::NEG_INFINITY, 0), u64::max);
    0xFFFF_FFFF - (best & 0xFFFF_FFFF) as u32
}

#[cfg(all(target_os = "linux", feature = "cuda"))]
mod device {
    use candle_core::cuda_backend::cudarc::driver::{CudaFunction, DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg};
    use candle_core::{DType, Result, Storage, Tensor};
    use std::sync::OnceLock;

    struct PickKernel {
        f: CudaFunction,
        _module: llvq_cuda::gpu::Cuda,
    }

    // SAFETY note for the reader: no `unsafe impl` here; `CudaFunction` and `Cuda` are `Send + Sync` in cudarc.
    // One device a process: the module is bound to the stream of the first call, and a compile error stays for the
    // process (audit 2026-12-13 A10). A second device would need the lock keyed by its ordinal.
    static PICK: OnceLock<std::result::Result<PickKernel, String>> = OnceLock::new();

    /// Every row's first maximum of `logits` (`[T, vocab]` or `[vocab]`, on a CUDA device), read back as `T` u32.
    pub fn device_picks(logits: &Tensor) -> Result<Vec<u32>> {
        let l = logits.to_dtype(DType::F32)?;
        let l = if l.rank() == 1 { l.unsqueeze(0)? } else { l };
        let l = l.contiguous()?;
        let (rows, cols) = l.dims2()?;
        if rows == 0 || cols == 0 || cols > u32::MAX as usize {
            candle_core::bail!("device pick: logits of {rows} rows of {cols}");
        }
        let stream = l.device().as_cuda_device()?.cuda_stream();
        let k = PICK
            .get_or_init(|| {
                let src = llvq_cuda::gpu::KernelSource::new(&[super::super::units::PICK_CU]);
                println!("NVRTC pick unit: {} bytes, sha256 {}", src.text.len(), src.sha256);
                let module = llvq_cuda::gpu::Cuda::on_stream(stream.clone(), &src)?;
                Ok(PickKernel { f: module.func("pk_first_max")?, _module: module })
            })
            .as_ref()
            .map_err(|e| candle_core::Error::msg(format!("device pick: {e}")))?;
        let (g, layout) = l.storage_and_layout();
        let Storage::Cuda(c) = &*g else { candle_core::bail!("device pick: logits not on the CUDA device") };
        let x = c.as_cuda_slice::<f32>()?.device_ptr(&stream).0 + 4 * layout.start_offset() as u64;
        // SAFETY: clause U of the `fused_cuda` launch contract: `pk_first_max` stores out[b] for every block b of the
        // grid below, one block a row.
        let mut out = unsafe { stream.alloc::<u32>(rows) }.map_err(|e| candle_core::Error::msg(format!("device pick: alloc: {e}")))?;
        let o = out.device_ptr_mut(&stream).0;
        let n = cols as u32;
        let cfg = LaunchConfig { grid_dim: (rows as u32, 1, 1), block_dim: (1024, 1, 1), shared_mem_bytes: 0 };
        let mut b = stream.launch_builder(&k.f);
        b.arg(&x);
        b.arg(&o);
        b.arg(&n);
        crate::kernel_profile::count_launch();
        // SAFETY: the launch contract of `fused_cuda`: L1, the parameters are `pk_first_max`'s (x, out, cols); L2,
        // the read guard `g` keeps the logits alive and unwritten until the launch is queued on their stream; L3, x
        // holds rows * cols f32 (contiguous, checked by `dims2`) and out rows u32.
        unsafe { b.launch(cfg) }.map_err(|e| candle_core::Error::msg(format!("pk_first_max: {e}")))?;
        drop(g);
        stream.clone_dtoh(&out).map_err(|e| candle_core::Error::msg(format!("device pick: D2H: {e}")))
    }
}

#[cfg(all(target_os = "linux", feature = "cuda"))]
pub use device::device_picks;

#[cfg(test)]
mod tests {
    use super::{key, key_first_max};
    use crate::decode::pick::first_max;

    /// The keys pick what `first_max` picks on rows built to break them: ties at the maximum, -0 and +0 in either
    /// order, NaN of either sign anywhere, infinities, rows of -inf and NaN alone, and random rows of a few values.
    #[test]
    fn the_keys_pick_the_first_maximum() {
        let nan = f32::NAN;
        let neg_nan = f32::from_bits(0xFFC0_0000);
        let fixed: Vec<Vec<f32>> = vec![
            vec![1.0, 3.0, 3.0, 2.0],
            vec![-0.0, 0.0, -1.0],
            vec![0.0, -0.0, -1.0],
            vec![-1.0, -0.0, 0.0],
            vec![nan, 1.0, 2.0],
            vec![2.0, neg_nan, 2.0, nan],
            vec![nan, nan],
            vec![f32::NEG_INFINITY, f32::NEG_INFINITY],
            vec![nan, f32::NEG_INFINITY, f32::NEG_INFINITY],
            vec![f32::NEG_INFINITY, nan, -3.0],
            vec![1.0, f32::INFINITY, f32::INFINITY, nan],
            vec![-5.0, -2.0, -2.0, -7.0],
            vec![f32::MIN_POSITIVE, -f32::MIN_POSITIVE, 1e-45, -1e-45],
        ];
        for r in &fixed {
            assert_eq!(key_first_max(r), first_max(r), "{r:?}");
        }
        let vals = [-0.0f32, 0.0, 1.0, -1.0, 2.5, -2.5, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 1e-45, -1e-45, 30.0];
        let mut x = 7u64;
        for _ in 0..20_000 {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let n = 1 + (x >> 59) as usize;
            let r: Vec<f32> = (0..n)
                .map(|j| {
                    let y = x.rotate_left(7 * j as u32 + 3) ^ (j as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                    vals[(y >> 33) as usize % vals.len()]
                })
                .collect();
            assert_eq!(key_first_max(&r), first_max(&r), "{r:?}");
        }
    }

    /// Keys of distinct indices never tie, so the reduction's order does not matter: the kernel's strided threads and
    /// its tree give the replay's maximum.
    #[test]
    fn keys_of_distinct_indices_differ() {
        for v in [0.0f32, -0.0, 1.0, f32::NEG_INFINITY] {
            assert_ne!(key(v, 0), key(v, 1));
            assert!(key(v, 0) > key(v, 1), "the earlier index wins a tie");
        }
        assert_eq!(key(-0.0, 4), key(0.0, 4));
        assert!(key(f32::NAN, 0) < key(f32::NEG_INFINITY, u32::MAX - 1));
    }

    /// The kernel computes the replay's key and starts where the replay starts: each clause of [`key`] and of
    /// [`key_first_max`] has its line in the unit, so the replay the test above checks is the kernel's arithmetic.
    /// With the pin below, the kernel cannot drift from it unseen.
    #[test]
    fn the_kernel_computes_the_replays_key() {
        let k = super::super::units::PICK_CU;
        for line in [
            "if (v != v) return 0ull;",
            "if (b == 0x80000000u) b = 0u;",
            "const u32 o = (b & 0x80000000u) ? ~b : (b | 0x80000000u);",
            "return ((u64)o << 32) | (u64)(0xFFFFFFFFu - i);",
            "u64 best = pk_key(__uint_as_float(0xFF800000u), 0u);",
            "best = k > best ? k : best;",
            "out[blockIdx.x] = 0xFFFFFFFFu - (u32)(best & 0xFFFFFFFFull);",
        ] {
            assert!(k.contains(line), "ink_pick.cu: no line {line:?}");
        }
        assert_eq!(f32::from_bits(0xFF80_0000), f32::NEG_INFINITY);
    }

    /// The unit's text, pinned as `units_are_pinned` pins the served ones: a change to the kernel fails here first.
    #[test]
    fn the_pick_unit_is_pinned() {
        let got = llvq_artifact::sha256::sha256_hex(super::super::units::PICK_CU.as_bytes());
        assert!(got.starts_with("eb09c1d8"), "pick unit: sha256 {got}");
    }
}
