//! The routed experts of T decoded rows in the four launches of one row
//! (stage fT of the draft route on CUDA): `kernels/moe_rows_step.cu` after a
//! copy of `moe_tetra.cu` whose kernels are device functions
//! (`llvq_cuda::bodies`), built on first use. Gate and up, the activation and
//! the down rotation are the served unit's own functions on the T * k slots
//! of a flat routing; the input rotation and down read the row of each slot.
//! The values are those of T one-row calls, bit for bit, on the host replay
//! (`llvq-cuda/tests/ink_rows_matches_served.rs`).

use candle_core::cuda_backend::cudarc::driver::{CudaFunction, LaunchConfig, PushKernelArg};
use candle_core::{CudaStorage, Layout, Shape, Tensor};
use half::f16;

use crate::fused::{load_planes_sources, FusedLayout};

use super::{MoeKernels, MoeLayer, FusedRuntime, MOE_TETRA_CU_EMBED, THREADS};

const MOE_ROWS_CU_EMBED: &str = include_str!("../../kernels/moe_rows_step.cu");

/// Slots a rows call can name: eight rows of eight experts.
pub const MOE_ROWS_MAX_SLOTS: usize = 64;

/// The two functions of `moe_rows_step.cu`, compiled for one runtime.
pub struct MoeRowsKernels {
    cuda: llvq_cuda::gpu::Cuda,
    f_rot: CudaFunction,
    f_down: CudaFunction,
}

impl FusedRuntime {
    /// Compile `moe_rows_step.cu` after the parts of the served MoE unit, the
    /// served file rewritten into device functions.
    pub fn moe_rows_kernels(&self) -> candle_core::Result<&MoeRowsKernels> {
        if let Some(k) = self.moe_rows.get() {
            return Ok(k);
        }
        if self.tetra_tabs.is_none() {
            candle_core::bail!("moe_rows_kernels needs a runtime built for tetra48");
        }
        let base = llvq_cuda::load_sources_many(&["llvq_slot.cuh", "matvec.cu", "llvq_rot.cuh", "rotate.cu"])
            .map_err(candle_core::Error::msg)?;
        let (planes, _) = load_planes_sources(FusedLayout::Tetra48).map_err(candle_core::Error::msg)?;
        let names = llvq_cuda::bodies::ROWS_SOURCES
            .iter()
            .find(|(f, _)| *f == "moe_tetra.cu")
            .map(|(_, n)| *n)
            .expect("moe_tetra.cu is a rows source");
        let bodies = llvq_cuda::bodies::kernel_bodies(MOE_TETRA_CU_EMBED, names).map_err(candle_core::Error::msg)?;
        let defines = format!("{}{}", self.tile.define(), self.prefill.defines());
        let parts: Vec<&str> = std::iter::once(defines.as_str())
            .chain(base.parts.iter().map(String::as_str))
            .chain(planes.iter().map(String::as_str))
            .chain([bodies.as_str(), MOE_ROWS_CU_EMBED])
            .collect();
        let src = llvq_cuda::gpu::KernelSource::new(&parts);
        println!("NVRTC moe rows unit: {} bytes, sha256 {} ({} parts)", src.text.len(), src.sha256, parts.len());
        let cuda = llvq_cuda::gpu::Cuda::on_stream(self.device.cuda_stream(), &src).map_err(candle_core::Error::msg)?;
        let rot_bytes = self.rotations.keys().map(|k| llvq_cuda::shared::rot_bytes(k.0)).max().unwrap_or(0);
        let f_rot = cuda.func_dynamic_shared("moe_rot_rows", rot_bytes as u32).map_err(candle_core::Error::msg)?;
        let f_down = cuda.func("moe_tetra_down_rows").map_err(candle_core::Error::msg)?;
        let k = MoeRowsKernels { cuda, f_rot, f_down };
        Ok(self.moe_rows.get_or_init(|| k))
    }

    /// The routed experts of `x` f32 `[T, hidden]`, `sel` the u32 routing of
    /// `glue_sel_rows` (`[ids T*k | weights T*k]`, then each row's
    /// `[ids k | weights k]`): f32 `[T, hidden]`. `act` takes gate and up
    /// `[2, T*k, inter]` to the f16 activations `[T*k, inter]` as the one-row
    /// path does. Six launches whatever T.
    pub fn moe_rows_forward(
        &self,
        layer: &MoeLayer,
        x: &Tensor,
        sel: &Tensor,
        t: usize,
        k: usize,
        act: &dyn Fn(&MoeKernels, &Tensor) -> candle_core::Result<Tensor>,
    ) -> candle_core::Result<Tensor> {
        let nsel = t * k;
        if t == 0 || k == 0 || nsel > MOE_ROWS_MAX_SLOTS || x.dims() != [t, layer.hidden] || sel.elem_count() != 4 * nsel {
            candle_core::bail!("moe rows: {t} rows of {k} experts, input {:?}, routing of {} words", x.dims(), sel.elem_count());
        }
        let served = self.moe_kernels()?;
        let rk = self.moe_rows_kernels()?;
        let flat = sel.narrow(0, 0, 2 * nsel)?;
        let per_row = sel.narrow(0, 2 * nsel, 2 * nsel)?;
        let xh = x.to_dtype(candle_core::DType::F16)?.contiguous()?;
        let op = |step: RowsStep| MoeRowsOp { rt: self, served, rk, layer, step };
        let xr = xh.apply_op2_no_bwd(&flat, &op(RowsStep::RotIn { per_row: k }))?;
        let gu = xr.apply_op2_no_bwd(&flat, &op(RowsStep::GateUp))?;
        let a = act(served, &gu)?;
        let ar = a.apply_op2_no_bwd(&flat, &op(RowsStep::RotDown))?;
        ar.apply_op2_no_bwd(&per_row, &op(RowsStep::Down { rows: t, k }))
    }
}

#[derive(Clone, Copy)]
enum RowsStep {
    RotIn { per_row: usize },
    GateUp,
    RotDown,
    Down { rows: usize, k: usize },
}

struct MoeRowsOp<'a> {
    rt: &'a FusedRuntime,
    served: &'a MoeKernels,
    rk: &'a MoeRowsKernels,
    layer: &'a MoeLayer,
    step: RowsStep,
}

impl candle_core::CustomOp2 for MoeRowsOp<'_> {
    fn name(&self) -> &'static str {
        "llvq-moe-rows-step"
    }

    fn cpu_fwd(
        &self,
        _: &candle_core::CpuStorage,
        _: &Layout,
        _: &candle_core::CpuStorage,
        _: &Layout,
    ) -> candle_core::Result<(candle_core::CpuStorage, Shape)> {
        candle_core::bail!("the routed-experts rows launches have no CPU path")
    }

    fn cuda_fwd(&self, xs: &CudaStorage, xl: &Layout, ss: &CudaStorage, sl: &Layout) -> candle_core::Result<(CudaStorage, Shape)> {
        let l = self.layer;
        let sel = ss.as_cuda_slice::<u32>()?;
        let (s0, s1) = sl.contiguous_offsets().ok_or_else(|| candle_core::Error::msg("moe rows: non-contiguous routing"))?;
        let (x0, x1) = xl.contiguous_offsets().ok_or_else(|| candle_core::Error::msg("moe rows: non-contiguous input"))?;
        let len = x1 - x0;
        let words = s1 - s0;
        let sel = sel.slice(s0..s1);
        let stream = self.rt.device.cuda_stream();
        let alloc = |n: usize| {
            // SAFETY: clause U of the launch contract (`fused_cuda` module
            // doc): `moe_rot_rows` and `moe_rot` write `[0, n)` of each of
            // their slots' rows, `moe_tetra_gu` and `moe_tetra_down_rows` one
            // value a warp over an exact grid (`inter` and `hidden` multiples
            // of the rows a block, `moe_layer`).
            unsafe { stream.alloc::<f32>(n) }.map_err(|e| candle_core::Error::msg(format!("moe rows: alloc of {n} floats: {e}")))
        };
        let tabs = self.rt.tetra_tabs.as_ref().ok_or_else(|| candle_core::Error::msg("moe rows: a runtime without the tetra tables"))?;
        let shared = self.rt.tile.shared_bytes();
        let per_block = THREADS / 32;
        let launch_err = |what: &'static str| move |e| candle_core::Error::msg(format!("{what}: {e}"));
        match self.step {
            RowsStep::RotIn { .. } | RowsStep::RotDown => {
                let down = matches!(self.step, RowsStep::RotDown);
                let nsel = words / 2;
                let (n, m, k, inv, threads) = if down { l.rot_down } else { l.rot_in };
                let want = if down { nsel * n as usize } else { nsel / self.per_row() * n as usize };
                if x0 != 0 || len != want || nsel == 0 || nsel > MOE_ROWS_MAX_SLOTS {
                    candle_core::bail!("moe rows rotation: {len} values at {x0} for {nsel} slots of {n}");
                }
                let x = xs.as_cuda_slice::<f16>()?;
                let mut out = alloc(nsel * n as usize)?;
                let cfg = LaunchConfig { grid_dim: (nsel as u32, 1, 1), block_dim: (threads, 1, 1), shared_mem_bytes: n * 4 };
                let probe = crate::inkling::probe_begin(|| stream.synchronize().is_ok());
                crate::inkling::count_launch();
                if down {
                    // The served `moe_rot` on the T * k slots, a row a slot.
                    let (x_off, stride, which) = (0u32, n, 1u32);
                    let mut b = self.served.cuda.stream().launch_builder(&self.served.f_rot);
                    b.arg(x).arg(&l.ptr).arg(&sel).arg(&mut out).arg(&n).arg(&m).arg(&k).arg(&inv).arg(&x_off).arg(&stride).arg(&which);
                    // SAFETY (open): as `MoeOp`'s rotation: the eleven
                    // arguments of `moe_rot`, `x` holds `nsel * n` halves at
                    // 0 (checked), `out` `nsel * n`, `sel` `2 * nsel` words;
                    // the expert ids index `l.ptr` unchecked, as there.
                    unsafe { b.launch(cfg) }.map_err(launch_err("moe_rot (rows)"))?;
                } else {
                    let (per_row, in_stride, which) = (self.per_row() as u32, n, 0u32);
                    let mut b = self.rk.cuda.stream().launch_builder(&self.rk.f_rot);
                    b.arg(x).arg(&l.ptr).arg(&sel).arg(&mut out).arg(&n).arg(&m).arg(&k).arg(&inv).arg(&per_row).arg(&in_stride).arg(&which);
                    // SAFETY (open): the eleven arguments of `moe_rot_rows`;
                    // slot r reads row r / per_row of `x`, which holds
                    // `nsel / per_row` rows of `n` halves at 0 (checked).
                    unsafe { b.launch(cfg) }.map_err(launch_err("moe_rot_rows"))?;
                }
                crate::inkling::probe_end(probe, if down { "moe_rot" } else { "moe_rot_rows" }, || stream.synchronize().is_ok());
                Ok((CudaStorage::wrap_cuda_slice(out, self.rt.device.clone()), Shape::from((nsel, n as usize))))
            }
            RowsStep::GateUp => {
                let nsel = words / 2;
                if x0 != 0 || len != nsel * l.hidden || nsel == 0 || nsel > MOE_ROWS_MAX_SLOTS {
                    candle_core::bail!("moe rows gate/up: {len} values at {x0} for {nsel} slots of {}", l.hidden);
                }
                let x = xs.as_cuda_slice::<f32>()?;
                let (stride, nblocks, tail_w) = l.gu;
                let nsel32 = nsel as u32;
                let rows = 2 * nsel32 * l.inter as u32;
                let mut out = alloc(rows as usize)?;
                let cfg = LaunchConfig { grid_dim: (rows / per_block, 1, 1), block_dim: (THREADS, 1, 1), shared_mem_bytes: shared };
                let d_out = l.inter as u32;
                let mut b = self.served.cuda.stream().launch_builder(&self.served.f_gu);
                b.arg(&l.ptr).arg(&sel).arg(&stride).arg(&tabs.rows).arg(&tabs.prefixes).arg(&tabs.branches).arg(&tabs.suffixes)
                    .arg(&tabs.invnorm).arg(x).arg(&mut out).arg(&nblocks).arg(&tail_w).arg(&d_out).arg(&nsel32);
                let probe = crate::inkling::probe_begin(|| stream.synchronize().is_ok());
                crate::inkling::count_launch();
                // SAFETY (open): as `MoeOp`'s gate and up, on `nsel` slots:
                // the fourteen arguments of `moe_tetra_gu`, `x` `nsel *
                // hidden` f32 at 0 (checked), `out` `2 * nsel * inter`.
                unsafe { b.launch(cfg) }.map_err(launch_err("moe_tetra_gu (rows)"))?;
                crate::inkling::probe_end(probe, "moe_tetra_gu", || stream.synchronize().is_ok());
                Ok((CudaStorage::wrap_cuda_slice(out, self.rt.device.clone()), Shape::from((2, nsel, l.inter))))
            }
            RowsStep::Down { rows: t, k } => {
                if x0 != 0 || len != t * k * l.inter || words != 2 * t * k {
                    candle_core::bail!("moe rows down: {len} values at {x0} for {t} rows of {k} slots of {}", l.inter);
                }
                let x = xs.as_cuda_slice::<f32>()?;
                let (stride, nblocks, tail_w) = l.down;
                let mut out = alloc(t * l.hidden)?;
                let gx = l.hidden as u32 / per_block;
                let cfg = LaunchConfig { grid_dim: (gx * t as u32, 1, 1), block_dim: (THREADS, 1, 1), shared_mem_bytes: shared };
                let (kk, d_out) = (k as u32, l.hidden as u32);
                let mut b = self.rk.cuda.stream().launch_builder(&self.rk.f_down);
                b.arg(&l.ptr).arg(&sel).arg(&stride).arg(&tabs.rows).arg(&tabs.prefixes).arg(&tabs.branches).arg(&tabs.suffixes)
                    .arg(&tabs.invnorm).arg(x).arg(&mut out).arg(&nblocks).arg(&tail_w).arg(&kk).arg(&d_out);
                let probe = crate::inkling::probe_begin(|| stream.synchronize().is_ok());
                crate::inkling::count_launch();
                // SAFETY (open): the fourteen arguments of
                // `moe_tetra_down_rows`; row t reads its `2k` routing words at
                // `2kt` (the table holds `2Tk`, checked), its `k` rows of
                // `x` (`T k inter`, checked) and writes `out` row t of `hidden`.
                unsafe { b.launch(cfg) }.map_err(launch_err("moe_tetra_down_rows"))?;
                crate::inkling::probe_end(probe, "moe_tetra_down_rows", || stream.synchronize().is_ok());
                Ok((CudaStorage::wrap_cuda_slice(out, self.rt.device.clone()), Shape::from((t, l.hidden))))
            }
        }
    }
}

impl MoeRowsOp<'_> {
    fn per_row(&self) -> usize {
        match self.step {
            RowsStep::RotIn { per_row } => per_row.max(1),
            _ => 1,
        }
    }
}
