//! `inkrun --check-args on`: a card job's command lines through `inkrun`'s own parser, nothing read or loaded. The
//! paths name no file on this machine: a run that read one would fail. Each line below is one of
//! `ops/jobs/inkling-l4-base.sh`, its paths replaced; the refusals are the three wrong lines of 2026-12-13 that this
//! mode exists to catch before a card is paid.

use std::process::Command;

fn inkrun(args: &[String]) -> (bool, String) {
    let o = Command::new(env!("CARGO_BIN_EXE_inkrun")).args(args).output().expect("run inkrun");
    (o.status.success(), format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr)))
}

const INK: &[&str] = &[
    "--config", "/nowhere/config.json", "--checkpoint", "/nowhere/model.safetensors", "--layers", "/nowhere/layers",
    "--head-table", "/nowhere/unembed", "--device", "cuda", "--require-layers", "24", "--moe", "four", "--glue", "fused",
    "--attn", "fused+scores", "--attn-q8", "on", "--head", "int4", "--embed-tables", "/nowhere/tables", "--moe-rows",
    "batch", "--attn-bias", "device", "--kv-window", "bounded=1024", "--prefill-chunk", "512", "--attn-chunk", "128",
    "--out", "/nowhere/out.json",
];

fn line(extra: &[&str]) -> Vec<String> {
    ["--check-args", "on"].iter().chain(INK).chain(extra).map(|s| s.to_string()).collect()
}

#[test]
fn the_job_lines_parse_and_name_their_mode() {
    let plain = line(&["--tokens", "/nowhere/w0.json", "--prompt-key", "ids", "--prompt-len", "500", "--n", "65", "--kernel-times", "on"]);
    let (ok, out) = inkrun(&plain);
    assert!(ok, "{out}");
    assert!(out.contains("mode generate") && out.contains("kernel times on") && out.contains("(first 500 tokens)"), "{out}");
    assert!(out.contains("attention int8 g64"), "{out}");
    let rows = line(&["--tokens", "/nowhere/w0.json", "--prompt-key", "ids", "--rows-ab", "3", "--rows-kinds", "w", "--rows", "1,2,4,8",
        "--contexts", "500,2000", "--reps", "3", "--kernel-times", "on"]);
    let (ok, out) = inkrun(&rows);
    assert!(ok && out.contains("mode rows-ab"), "{out}");
    let spec = line(&["--tokens", "/nowhere/tokens.json", "--mtp", "/nowhere/mtp", "--mtp-config", "/nowhere/mc", "--spec-tokenizer",
        "/nowhere/tok", "--spec-prompts", "/nowhere/sp", "--spec", "1", "--spec-k", "auto", "--spec-moe", "wide", "--spec-draft",
        "copy-gate+head", "--draft-path", "fused", "--device-pick", "on", "--spec-per-kind", "1", "--spec-max-new", "200"]);
    let (ok, out) = inkrun(&spec);
    assert!(ok && out.contains("mode spec") && out.contains("greedy picks of the spec arms on the card"), "{out}");
}

#[test]
fn the_wrong_lines_of_2026_12_13_are_refused() {
    // `--spec-draft` with fixed counts and no `auto` in `--spec-k`: the pass job's diagnostic.
    let (ok, out) = inkrun(&line(&["--tokens", "/t", "--mtp", "/m", "--mtp-config", "/c", "--spec-prompts", "/p", "--spec", "1",
        "--spec-k", "1,3,5,7", "--spec-draft", "copy-gate+head"]));
    assert!(!ok && out.contains("--spec-draft"), "{out}");
    // The kernel census inside `--spec`.
    let (ok, out) = inkrun(&line(&["--tokens", "/t", "--mtp", "/m", "--mtp-config", "/c", "--spec-prompts", "/p", "--spec", "1",
        "--kernel-times", "on"]));
    assert!(!ok && out.contains("--spec is a mode of its own"), "{out}");
    // A flag inkrun does not know.
    let (ok, out) = inkrun(&line(&["--tokens", "/t", "--fused-kommit", "on"]));
    assert!(!ok && out.contains("unknown option --fused-kommit"), "{out}");
    let (ok, out) = inkrun(&line(&["--tokens", "/t", "--check-args", "yes"]));
    assert!(!ok, "{out}");
}
