//! The batched decode attention (`kernels/attn_dec_batch.cu`) returns, for
//! every sequence of the batch, the bits of the served one-row entry called on
//! that sequence alone, and writes the same cache. Executed on the CPU by
//! `host_attn_batch.cpp` through `host_cta.h`. Per hard rule 10 a missing
//! `clang++` fails, naming the tool.

use std::io::Write;
use std::process::{Command, Stdio};

/// The probe, compiled once for the two tests of this file. cargo runs them on
/// two threads: compiled by each, one test's `clang++` rewrites the file the
/// other is executing, and the launch fails with "Text file busy" (seen on the
/// CI runner, 2026-11-28).
fn probe() -> std::path::PathBuf {
    static PROBE: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();
    PROBE.get_or_init(compile_probe).clone()
}

mod common;

/// From the probe cache when the same text was built before (`common`).
fn compile_probe() -> std::path::PathBuf {
    let args = common::strings(&["-std=c++17", "-O2", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror", "-pthread"]);
    let src = common::repo().join("llvq-cuda/tests/host_attn_batch.cpp");
    common::compile_ok(&common::repo(), &args, &src, "attn_dec_batch.cu as host C++ through host_cta.h")
}

fn run(exe: &std::path::Path, g: u32, n_kv: u32, cap: u32, pos: &[i32], seed: u64) {
    run_slots(exe, g, n_kv, cap, pos, seed, 0, &[]);
}

/// `pool` 0 is the dense entry; otherwise the slot entry, row z in `slots[z]`.
#[allow(clippy::too_many_arguments)]
fn run_slots(exe: &std::path::Path, g: u32, n_kv: u32, cap: u32, pos: &[i32], seed: u64, pool: u32, slots: &[i32]) {
    let mut f = Vec::new();
    for v in [g, n_kv, cap, pos.len() as u32] {
        f.extend(v.to_le_bytes());
    }
    for p in pos {
        f.extend(p.to_le_bytes());
    }
    f.extend(seed.to_le_bytes());
    f.extend(pool.to_le_bytes());
    for s in slots {
        f.extend(s.to_le_bytes());
    }
    let mut ch = Command::new(exe).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().expect("probe runs");
    ch.stdin.take().expect("stdin").write_all(&f).expect("fixture");
    let out = ch.wait_with_output().expect("probe exits");
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success() && text.starts_with("MATCH"), "G {g}, positions {pos:?}: {text}");
}

#[test]
#[cfg_attr(debug_assertions, ignore = "compiles C++ and runs whole CTAs, run in release")]
fn every_sequence_of_a_batch_gets_the_one_row_bits() {
    let exe = probe();
    run(&exe, 4, 2, 768, &[0, 300, 700], 7);
    run(&exe, 5, 2, 512, &[255, 256, 1, 511], 9);
    run(&exe, 4, 8, 256, &[17], 3);
    run(&exe, 4, 3, 1024, &[1000, 0, 513, 64, 255], 11);
}

#[test]
#[cfg_attr(debug_assertions, ignore = "compiles C++ and runs whole CTAs, run in release")]
fn rows_in_any_slots_of_a_pool_get_the_one_row_bits() {
    let exe = probe();
    // Rows in reverse and scattered slots, slots left out of the step.
    run_slots(&exe, 4, 2, 768, &[0, 300, 700], 5, 6, &[5, 0, 3]);
    run_slots(&exe, 5, 2, 512, &[255, 256, 1, 511], 13, 4, &[3, 2, 1, 0]);
    run_slots(&exe, 4, 3, 512, &[17, 400], 21, 7, &[6, 2]);
}
