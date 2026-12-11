//! The chained glue of `kernels/ink_glue_chain.cu` (stage 1 of
//! `docs/plan-inkling-4e.md`) gives the bits of the `kernels/ink_glue.cu`
//! launches it replaces, executed on the CPU.
//!
//! `host_ink_glue_chain.cpp` runs both kernel texts as host C++ through
//! `llvq-cuda/tests/host_grid.h`: every block of every launch, one fiber a
//! thread, real barriers and warp shuffles, the blocks of a launch in an order
//! a seed permutes. It compares the two arms word for word: messages, stage A,
//! the gate projection, the gated rows and their norms, the router's scores,
//! the top 8 output and the routing words; the ticket must read 0 after every
//! chained launch. Built twice: without contraction, and with
//! `-ffp-contract=fast`, which models a compiler fusing multiply-adds in both
//! texts alike.
//!
//! Then the mutants (rule 10): each edits one site of the chained text, each
//! site found exactly once, and each must turn the comparison red.
//!
//! What this does not prove: that NVRTC contracts the two texts alike, and the
//! fence and ticket on a card, where blocks run at the same time. The card run
//! of stage 1 owes both. Per hard rule 10 a missing `clang++` fails, naming
//! the tool.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).to_path_buf()
}

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("llvq_ink_glue_chain_{}_{tag}", std::process::id()));
    std::fs::create_dir_all(&d).expect("a scratch directory");
    d
}

/// Compile the probe with `contract`, the chained text read from `chain_dir`
/// first when given (a mutant), else from `kernels/`.
fn compile(contract: &str, chain_dir: Option<&Path>, tag: &str) -> Result<PathBuf, String> {
    let out = scratch(tag).join("probe");
    let mut c = Command::new("clang++");
    c.args(["-std=c++17", "-O2", "-Wall", "-Wextra", "-Wno-unused-parameter", "-Werror", "-pthread"]);
    c.arg(format!("-ffp-contract={contract}"));
    if let Some(d) = chain_dir {
        c.arg("-I").arg(d);
    }
    c.arg("-I").arg(root().join("kernels"));
    c.arg(root().join("tests/host_ink_glue_chain.cpp")).arg("-o").arg(&out);
    let res = c.output().expect("clang++ is on PATH: the chained glue's kernel text is checked by it (rule 10)");
    if res.status.success() {
        Ok(out)
    } else {
        Err(String::from_utf8_lossy(&res.stderr).into_owned())
    }
}

fn probe(contract: &'static str) -> &'static Path {
    static OFF: OnceLock<PathBuf> = OnceLock::new();
    static FAST: OnceLock<PathBuf> = OnceLock::new();
    let cell = if contract == "off" { &OFF } else { &FAST };
    cell.get_or_init(|| compile(contract, None, contract).unwrap_or_else(|e| panic!("clang++ refused the probe:\n{e}")))
}

/// One visit: h, rank, experts, top_k, n_states, n_prev, full, seed, order_seed, tie.
type Case = [u64; 10];

const TINY: [u64; 4] = [48, 4, 8, 2];
const REAL: [u64; 4] = [2304, 64, 128, 8];

fn case(d: [u64; 4], n_states: u64, n_prev: u64, full: bool, seed: u64, order: u64, tie: bool) -> Case {
    [d[0], d[1], d[2], d[3], n_states, n_prev, full as u64, seed, order, tie as u64]
}

/// The visits the comparison runs: both layer kinds, every count of block
/// states the model holds (0 to 4) and of the previous pass (0 to 2), CTA
/// orders permuted and not, a tie in the router.
fn cases() -> Vec<Case> {
    vec![
        case(TINY, 0, 0, false, 1, 0, false),
        case(TINY, 2, 1, true, 2, 5, false),
        case(TINY, 4, 2, false, 3, 6, false),
        case([48, 4, 16, 4], 4, 2, false, 4, 3, true),
        case(REAL, 1, 1, false, 11, 0, false),
        case(REAL, 3, 2, true, 12, 7, true),
        case(REAL, 4, 0, false, 13, 9, false),
        case(REAL, 2, 2, true, 14, 21, false),
    ]
}

fn run(exe: &Path, c: &Case) -> (bool, String) {
    let out = Command::new(exe).args(c.iter().map(|v| v.to_string())).output().expect("the probe runs");
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    (out.status.success() && text.starts_with("MATCH"), text)
}

#[test]
#[cfg_attr(debug_assertions, ignore = "compiles C++ and runs every block of 23 launches a visit, run in release")]
fn the_chained_glue_gives_the_split_launches_bits() {
    for contract in ["off", "fast"] {
        let exe = probe(contract);
        for c in cases() {
            let (ok, text) = run(exe, &c);
            assert!(ok, "contract {contract}, case {c:?}: {text}");
        }
    }
}

/// One edit of the chained text: what it breaks, the text found exactly
/// once, its replacement.
const MUTANTS: [(&str, &str, &str); 9] = [
    (
        "the tail runs in the block of the last id, not the last to finish",
        "*flag = t == gridDim.x - 1u ? 1u : 0u;",
        "*flag = blockIdx.x == gridDim.x - 1u ? 1u : 0u; (void)t;",
    ),
    ("the gate's tail leaves its ticket set", "if (tid == 0u) { *ticket = 0u; }", "if (tid == 0u) { }"),
    ("the route's tail leaves its ticket set", "        *ticket = 0u;\n    }\n}", "    }\n}"),
    ("a message's factor taken from the row", "float im = inv_rms(M, h,", "float im = inv_rms(X, h,"),
    ("the messages written over the factors", "float* msgs = out + 3u * h + 6u;", "float* msgs = out + 3u * h;"),
    ("the gate's warps not packed NSG to a block", "const u32 s = blockIdx.x * NSG + sg;", "const u32 s = blockIdx.x + sg;"),
    ("every norm of the tail reads the first row", "X[c] = __ldcg(xg + j * h + c);", "X[c] = __ldcg(xg + c);"),
    ("the weights summed over score plus bias", "if (r < k) { sum = __fadd_rn(sum, SC[i]); }", "if (r < k) { sum = __fadd_rn(sum, SEL[i]); }"),
    ("the routing words carry the weight before its scale", "out[k + n] = __float_as_uint(wv);", "out[k + n] = __float_as_uint(w);"),
];

#[test]
#[cfg_attr(debug_assertions, ignore = "compiles C++ once a mutant, run in release")]
fn each_mutant_of_the_chained_glue_is_caught() {
    let text = std::fs::read_to_string(root().join("kernels/ink_glue_chain.cu")).expect("ink_glue_chain.cu");
    // A case the unmutated text fails would count every mutant as caught.
    for c in cases() {
        let (ok, text) = run(probe("off"), &c);
        assert!(ok, "the unmutated text must pass case {c:?} first: {text}");
    }
    let mut survivors = vec![];
    for (i, (what, find, repl)) in MUTANTS.iter().enumerate() {
        assert_eq!(text.matches(find).count(), 1, "mutant {i} ({what}): its site must occur exactly once");
        let dir = scratch(&format!("m{i}"));
        std::fs::write(dir.join("ink_glue_chain.cu"), text.replacen(find, repl, 1)).expect("the mutant's text");
        let exe = compile("off", Some(&dir), &format!("m{i}")).unwrap_or_else(|e| panic!("mutant {i} ({what}) does not compile:\n{e}"));
        if cases().iter().all(|c| run(&exe, c).0) {
            survivors.push(*what);
        }
    }
    assert!(survivors.is_empty(), "mutants the comparison did not catch: {survivors:?}");
}
