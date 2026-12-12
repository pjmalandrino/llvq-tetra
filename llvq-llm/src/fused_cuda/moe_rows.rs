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
const _: () = assert!(MOE_ROWS_MAX_SLOTS == crate::inkling::ROWS_MAX * 8, "eight experts a row");

/// Words of a union table: the size, then an entry a slot (`UNION_W` of the kernels).
const UNION_W: usize = 2 + 8;

static UNION: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Read each expert of the rows' union once ([`FusedRuntime::moe_rows_forward`]),
/// or once a slot (the default). The same bits either way, on the host replay.
pub fn set_moe_rows_union(on: bool) {
    UNION.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether [`set_moe_rows_union`] is on.
pub fn moe_rows_union() -> bool {
    UNION.load(std::sync::atomic::Ordering::Relaxed)
}

/// The functions of `moe_rows_step.cu`, compiled for one runtime.
pub struct MoeRowsKernels {
    cuda: llvq_cuda::gpu::Cuda,
    f_rot: CudaFunction,
    f_down: CudaFunction,
    f_ubuild: CudaFunction,
    f_ugu: CudaFunction,
    f_udown: CudaFunction,
    f_ucombine: CudaFunction,
    f_wide: CudaFunction,
    f_shared: CudaFunction,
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
        let f = |n: &str| cuda.func(n).map_err(candle_core::Error::msg);
        let (f_ubuild, f_ugu, f_udown, f_ucombine) =
            (f("moe_union_build")?, f("moe_union_gu")?, f("moe_union_down")?, f("moe_union_combine")?);
        let (f_wide, f_shared) = (f("moe_slots_wide")?, f("moe_shared_wide")?);
        let k = MoeRowsKernels { cuda, f_rot, f_down, f_ubuild, f_ugu, f_udown, f_ucombine, f_wide, f_shared };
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
        if moe_rows_union() {
            // The union table, built on the device from the flat ids; then
            // each union expert read once for its slots.
            let ids = flat.narrow(0, 0, nsel)?;
            let tab = ids.apply_op2_no_bwd(&ids, &op(RowsStep::UnionBuild))?;
            let gu = xr.apply_op2_no_bwd(&tab, &op(RowsStep::UnionGu { nsel }))?;
            let a = act(served, &gu)?;
            let ar = a.apply_op2_no_bwd(&flat, &op(RowsStep::RotDown))?;
            let yd = ar.apply_op2_no_bwd(&tab, &op(RowsStep::UnionDown { nsel }))?;
            return yd.apply_op2_no_bwd(&per_row, &op(RowsStep::Combine { rows: t, k }));
        }
        if super::super::rows_wide() && super::super::rows_shared() {
            // The union table, then the wide kernels with each union expert
            // read and decoded once for every slot naming it.
            let ids = flat.narrow(0, 0, nsel)?;
            let tab = ids.apply_op2_no_bwd(&ids, &op(RowsStep::UnionBuild))?;
            let gu = xr.apply_op2_no_bwd(&tab, &op(RowsStep::Shared { down: false, nsel }))?;
            let a = act(served, &gu)?;
            let ar = a.apply_op2_no_bwd(&flat, &op(RowsStep::RotDown))?;
            let yd = ar.apply_op2_no_bwd(&tab, &op(RowsStep::Shared { down: true, nsel }))?;
            return yd.apply_op2_no_bwd(&per_row, &op(RowsStep::Combine { rows: t, k }));
        }
        if super::super::rows_wide() {
            // Every slot in one launch a matrix kind, two output rows a warp;
            // down a slot, then each row's slots added in ascending order.
            let gu = xr.apply_op2_no_bwd(&flat, &op(RowsStep::Wide { down: false }))?;
            let a = act(served, &gu)?;
            let ar = a.apply_op2_no_bwd(&flat, &op(RowsStep::RotDown))?;
            let yd = ar.apply_op2_no_bwd(&flat, &op(RowsStep::Wide { down: true }))?;
            return yd.apply_op2_no_bwd(&per_row, &op(RowsStep::Combine { rows: t, k }));
        }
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
    UnionBuild,
    UnionGu { nsel: usize },
    UnionDown { nsel: usize },
    /// `moe_shared_wide` on the union table: gate and up, or down.
    Shared { down: bool, nsel: usize },
    Combine { rows: usize, k: usize },
    Wide { down: bool },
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
        if let Some(r) = self.union_step(xs, x0, x1, ss, s0, s1)? {
            return Ok(r);
        }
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
                let reg = if down && crate::fused_cuda::rows_levers() && crate::inkling::p1::on(crate::inkling::p1::ROTREG) { super::reg_threads(n, m, k) } else { None };
                if let Some(rt) = reg {
                    // Phase 1 `rotreg` in the rows (2026-12-12, `set_rows_levers`): `moe_rot_p1`
                    // with its stages in registers on the T * k slots, no
                    // prefetch block. Each block's values are `moe_rot`'s
                    // (host replay `p1_rotations_match_moe_rot`, 64 slots).
                    let kp = self.rt.moe_p1_kernels()?;
                    let (x_off, stride, which, reg32, nsel32, lo, hi, bytes) = (0u32, n, 1u32, 1u32, nsel as u32, 2u32, 3u32, 0u64);
                    let cfg = LaunchConfig { grid_dim: (nsel32, 1, 1), block_dim: (rt, 1, 1), shared_mem_bytes: n * 4 };
                    let mut b = kp.cuda.stream().launch_builder(&kp.f_rot);
                    b.arg(x).arg(&l.ptr).arg(&sel).arg(&mut out).arg(&n).arg(&m).arg(&k).arg(&inv).arg(&x_off).arg(&stride).arg(&which);
                    b.arg(&reg32).arg(&nsel32).arg(&lo).arg(&hi).arg(&bytes);
                    // SAFETY (open): the sixteen arguments of `moe_rot_p1`
                    // (`kernels/moe_tetra_p1.cu`), as `MoeP1Op`'s rotation
                    // with `nsel` working blocks and none past them; `x`,
                    // `out`, `sel` as for `moe_rot` below; `32 * k` threads
                    // from `reg_threads`.
                    unsafe { b.launch(cfg) }.map_err(launch_err("moe_rot_p1 (rows)"))?;
                } else if down {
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
                crate::inkling::probe_end(probe, if reg.is_some() { "moe_rot_p1" } else if down { "moe_rot" } else { "moe_rot_rows" }, || stream.synchronize().is_ok());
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
            RowsStep::UnionBuild | RowsStep::UnionGu { .. } | RowsStep::UnionDown { .. } | RowsStep::Combine { .. } | RowsStep::Shared { .. } => {
                unreachable!("taken by union_step")
            }
            RowsStep::Wide { down } => {
                let nsel = words / 2;
                let (d_in, d_out, (stride, nblocks, tail_w)) =
                    if down { (l.inter, l.hidden, l.down) } else { (l.hidden, l.inter, l.gu) };
                // The kernel reads a slot's blocks as 16-byte loads: rows of a
                // multiple of 4 floats from the start of a fresh allocation.
                if x0 != 0 || len != nsel * d_in || nsel == 0 || nsel > MOE_ROWS_MAX_SLOTS || d_in % 4 != 0 || d_out % 2 != 0 {
                    candle_core::bail!("moe rows wide: {len} values at {x0} for {nsel} slots of {d_in} into {d_out}");
                }
                let x = xs.as_cuda_slice::<f32>()?;
                let (mat0, nmat) = if down { (2u32, 1u32) } else { (0u32, 2u32) };
                let n_out = nmat as usize * nsel * d_out;
                let mut out = alloc(n_out)?;
                let cfg = LaunchConfig { grid_dim: ((n_out as u32).div_ceil(16), 1, 1), block_dim: (THREADS, 1, 1), shared_mem_bytes: 0 };
                let (d_out32, nsel32) = (d_out as u32, nsel as u32);
                let mut b = self.rk.cuda.stream().launch_builder(&self.rk.f_wide);
                b.arg(&l.ptr).arg(&sel).arg(&stride).arg(&tabs.rows).arg(&tabs.prefixes).arg(&tabs.branches).arg(&tabs.suffixes)
                    .arg(&tabs.invnorm).arg(x).arg(&mut out).arg(&nblocks).arg(&tail_w).arg(&d_out32).arg(&nsel32).arg(&mat0).arg(&nmat);
                let name = if down { "moe_slots_wide_down" } else { "moe_slots_wide_gu" };
                let probe = crate::inkling::probe_begin(|| stream.synchronize().is_ok());
                crate::inkling::count_launch();
                // SAFETY (open): the sixteen arguments of `moe_slots_wide`;
                // `x` holds `nsel` rows of `d_in` f32 at 0 (checked), `sel`
                // `2 nsel` words, `out` `nmat nsel d_out`: warp w writes words
                // 2w and 2w + 1 below that count and the warps past it return
                // (`THREADS` = 256, 8 warps a block, so `n_out / 16` blocks
                // rounded up cover every pair).
                unsafe { b.launch(cfg) }.map_err(launch_err("moe_slots_wide"))?;
                crate::inkling::probe_end(probe, name, || stream.synchronize().is_ok());
                let shape = if down { Shape::from((nsel, d_out)) } else { Shape::from((2, nsel, d_out)) };
                Ok((CudaStorage::wrap_cuda_slice(out, self.rt.device.clone()), shape))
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
    /// The four launches of the union path, or `None` for the other steps.
    fn union_step(
        &self,
        xs: &CudaStorage,
        x0: usize,
        x1: usize,
        ss: &CudaStorage,
        s0: usize,
        s1: usize,
    ) -> candle_core::Result<Option<(CudaStorage, Shape)>> {
        let l = self.layer;
        let stream = self.rt.device.cuda_stream();
        let words = s1 - s0;
        let err = |what: &'static str| move |e| candle_core::Error::msg(format!("{what}: {e}"));
        let tabs = self.rt.tetra_tabs.as_ref().ok_or_else(|| candle_core::Error::msg("moe union: a runtime without the tetra tables"))?;
        let per_block = THREADS / 32;
        let dev = || self.rt.device.clone();
        let probe = || crate::inkling::probe_begin(|| stream.synchronize().is_ok());
        match self.step {
            RowsStep::UnionBuild => {
                let nsel = words;
                if nsel == 0 || nsel > MOE_ROWS_MAX_SLOTS {
                    candle_core::bail!("moe union build: {nsel} slots");
                }
                let ids = ss.as_cuda_slice::<u32>()?.slice(s0..s1);
                let n = 1 + nsel * UNION_W;
                // SAFETY: clause U; `moe_union_build` writes word 0 and every
                // word of the first `tab[0]` entries the others read.
                let mut out = unsafe { stream.alloc::<u32>(n) }.map_err(err("moe union build: alloc"))?;
                let n32 = nsel as u32;
                let mut b = self.rk.cuda.stream().launch_builder(&self.rk.f_ubuild);
                b.arg(&ids).arg(&n32).arg(&mut out);
                let p = probe();
                crate::inkling::count_launch();
                // SAFETY (open): the three arguments of `moe_union_build`;
                // `ids` holds `nsel` words, `out` `1 + nsel * UNION_W`.
                unsafe { b.launch(LaunchConfig { grid_dim: (1, 1, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 }) }
                    .map_err(err("moe_union_build"))?;
                crate::inkling::probe_end(p, "moe_union_build", || stream.synchronize().is_ok());
                Ok(Some((CudaStorage::wrap_cuda_slice(out, dev()), Shape::from(n))))
            }
            RowsStep::Shared { down, nsel } => {
                if words != 1 + nsel * UNION_W || nsel == 0 || nsel > MOE_ROWS_MAX_SLOTS {
                    candle_core::bail!("moe shared wide: a table of {words} words for {nsel} slots");
                }
                let (d_in, d_out, (stride, nblocks, tail_w)) =
                    if down { (l.inter, l.hidden, l.down) } else { (l.hidden, l.inter, l.gu) };
                // 16-byte activation loads: rows of a multiple of 4 floats from a fresh allocation's start.
                if x0 != 0 || x1 - x0 != nsel * d_in || d_in % 4 != 0 || d_out % 2 != 0 {
                    candle_core::bail!("moe shared wide: {} values at {x0} for {nsel} slots of {d_in} into {d_out}", x1 - x0);
                }
                let x = xs.as_cuda_slice::<f32>()?;
                let tab = ss.as_cuda_slice::<u32>()?.slice(s0..s1);
                let (mat0, nmat) = if down { (2u32, 1u32) } else { (0u32, 2u32) };
                let n_out = nmat as usize * nsel * d_out;
                // SAFETY: clause U; every slot belongs to exactly one union
                // entry, whose warps write that slot's rows (host replay).
                let mut out = unsafe { stream.alloc::<f32>(n_out) }.map_err(err("moe shared wide: alloc"))?;
                let (d_out32, nsel32) = (d_out as u32, nsel as u32);
                let cfg = LaunchConfig { grid_dim: ((n_out as u32).div_ceil(16), 1, 1), block_dim: (THREADS, 1, 1), shared_mem_bytes: 0 };
                let mut b = self.rk.cuda.stream().launch_builder(&self.rk.f_shared);
                b.arg(&l.ptr).arg(&tab).arg(&stride).arg(&tabs.rows).arg(&tabs.prefixes).arg(&tabs.branches).arg(&tabs.suffixes)
                    .arg(&tabs.invnorm).arg(x).arg(&mut out).arg(&nblocks).arg(&tail_w).arg(&d_out32).arg(&nsel32).arg(&mat0).arg(&nmat);
                let name = if down { "moe_shared_wide_down" } else { "moe_shared_wide_gu" };
                let p = probe();
                crate::inkling::count_launch();
                // SAFETY (open): the sixteen arguments of `moe_shared_wide`;
                // `x` holds `nsel` rows of `d_in` (checked), the table
                // `1 + nsel * UNION_W` words, `out` `nmat nsel d_out`: warp w
                // covers pair 2w of an entry below the union's size, the
                // others return (8 warps a block, `n_out / 16` blocks rounded up).
                unsafe { b.launch(cfg) }.map_err(err("moe_shared_wide"))?;
                crate::inkling::probe_end(p, name, || stream.synchronize().is_ok());
                let shape = if down { Shape::from((nsel, d_out)) } else { Shape::from((2, nsel, d_out)) };
                Ok(Some((CudaStorage::wrap_cuda_slice(out, dev()), shape)))
            }
            RowsStep::UnionGu { nsel } | RowsStep::UnionDown { nsel } => {
                let down = matches!(self.step, RowsStep::UnionDown { .. });
                if words != 1 + nsel * UNION_W || nsel == 0 || nsel > MOE_ROWS_MAX_SLOTS {
                    candle_core::bail!("moe union: a table of {words} words for {nsel} slots");
                }
                let (d_in, d_out, (stride, nblocks, tail_w)) =
                    if down { (l.inter, l.hidden, l.down) } else { (l.hidden, l.inter, l.gu) };
                if x0 != 0 || x1 - x0 != nsel * d_in {
                    candle_core::bail!("moe union: {} values at {x0} for {nsel} slots of {d_in}", x1 - x0);
                }
                let x = xs.as_cuda_slice::<f32>()?;
                let tab = ss.as_cuda_slice::<u32>()?.slice(s0..s1);
                let mats = if down { 1 } else { 2 };
                let n_out = mats * nsel * d_out;
                // SAFETY: clause U; every slot belongs to exactly one union
                // entry, whose warp writes that slot's row (host replay).
                let mut out = unsafe { stream.alloc::<f32>(n_out) }.map_err(err("moe union: alloc"))?;
                let (d_out32, nsel32) = (d_out as u32, nsel as u32);
                let cfg = LaunchConfig { grid_dim: (n_out as u32 / per_block, 1, 1), block_dim: (THREADS, 1, 1), shared_mem_bytes: 0 };
                let f = if down { &self.rk.f_udown } else { &self.rk.f_ugu };
                let mut b = self.rk.cuda.stream().launch_builder(f);
                b.arg(&l.ptr).arg(&tab).arg(&stride).arg(&tabs.rows).arg(&tabs.prefixes).arg(&tabs.branches).arg(&tabs.suffixes)
                    .arg(&tabs.invnorm).arg(x).arg(&mut out).arg(&nblocks).arg(&tail_w).arg(&d_out32).arg(&nsel32);
                let name = if down { "moe_union_down" } else { "moe_union_gu" };
                let p = probe();
                crate::inkling::count_launch();
                // SAFETY (open): the fourteen arguments of `moe_union_gu` /
                // `moe_union_down`; `x` holds `nsel` rows of `d_in` (checked),
                // the table `1 + nsel * UNION_W` words; `d_out` is a multiple
                // of the warps a block (`moe_layer`), so the grid is exact.
                unsafe { b.launch(cfg) }.map_err(err("moe union matvec"))?;
                crate::inkling::probe_end(p, name, || stream.synchronize().is_ok());
                let shape = if down { Shape::from((nsel, d_out)) } else { Shape::from((2, nsel, d_out)) };
                Ok(Some((CudaStorage::wrap_cuda_slice(out, dev()), shape)))
            }
            RowsStep::Combine { rows: t, k } => {
                if words != 2 * t * k || x0 != 0 || x1 - x0 != t * k * l.hidden {
                    candle_core::bail!("moe union combine: {} values, {words} routing words for {t} rows of {k}", x1 - x0);
                }
                let yd = xs.as_cuda_slice::<f32>()?;
                let sel = ss.as_cuda_slice::<u32>()?.slice(s0..s1);
                let n = t * l.hidden;
                // SAFETY: clause U; one thread a value of `[t, hidden]`, guarded.
                let mut out = unsafe { stream.alloc::<f32>(n) }.map_err(err("moe union combine: alloc"))?;
                let (k32, h32, t32) = (k as u32, l.hidden as u32, t as u32);
                let mut b = self.rk.cuda.stream().launch_builder(&self.rk.f_ucombine);
                b.arg(yd).arg(&sel).arg(&mut out).arg(&k32).arg(&h32).arg(&t32);
                let p = probe();
                crate::inkling::count_launch();
                // SAFETY (open): the six arguments of `moe_union_combine`;
                // `yd` `t k hidden` (checked), the routing `2 t k` words.
                unsafe { b.launch(LaunchConfig { grid_dim: ((n as u32).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }
                    .map_err(err("moe_union_combine"))?;
                crate::inkling::probe_end(p, "moe_union_combine", || stream.synchronize().is_ok());
                Ok(Some((CudaStorage::wrap_cuda_slice(out, dev()), Shape::from((t, l.hidden)))))
            }
            _ => Ok(None),
        }
    }

    fn per_row(&self) -> usize {
        match self.step {
            RowsStep::RotIn { per_row } => per_row.max(1),
            _ => 1,
        }
    }
}
