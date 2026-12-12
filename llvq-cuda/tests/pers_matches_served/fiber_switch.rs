//! The fiber switch of `tests/host_grid.h` moves no bit. On x86-64 the grid's
//! fibers switch by a register switch since audit DEV-05 (2026-11-28), and
//! `-DLLVQ_HOSTGRID_UCONTEXT` keeps the `swapcontext` they used before: both
//! builds of 4E v9 run the q/k/v phase and the token loop under a seeded
//! scheduler that lets warps drift, and must print the same bytes. arm64 has
//! switched by registers since the harness was written, so there is nothing to
//! compare there.

#[cfg(target_arch = "x86_64")]
use super::*;

#[test]
#[cfg(target_arch = "x86_64")]
fn the_register_switch_computes_what_swapcontext_computes() {
    let regs = persistent_v9();
    let uctx = build_side_with(&repo(), 1, "off", "pers_v9_ucontext", &["PERS_4E_ROWS=7u", "LLVQ_HOSTGRID_UCONTEXT"]);
    assert_ne!(regs, uctx.as_path(), "the define reaches the probe's key");
    let r = rot(2560, 41);
    let qkv = |grid: u32, threads: u32, seed: u64| {
        Cmd::new(b'V').u32(grid).u32(threads).u64(seed).u32(r.m).u32(r.k).f32(r.inv).u32s(&r.signs).f32s(&r.small).0
    };
    let cmds = [
        qkv(3, 96, 1),
        qkv(4, 64, 2),
        g_cmd_variant(1, 3, 128, &[(5, 3, 7)], 16, u32::MAX, 0x5a40, 2),
        g_cmd_variant(2, 4, 96, &[(270, 2, 7)], 288, u32::MAX, 0x5a41, 2),
        g_cmd_variant(1, 4, 96, &[(5, 3, 7), (8, 2, 9)], 16, u32::MAX, 0x5a42, 1),
    ];
    for (i, c) in cmds.iter().enumerate() {
        let (a, b) = (run(regs, c), run(&uctx, c));
        assert!(a == b, "command {i}: the register switch and swapcontext differ ({} and {} bytes)", a.len(), b.len());
    }
}
