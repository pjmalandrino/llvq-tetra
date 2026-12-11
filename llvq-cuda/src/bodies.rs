//! A served kernel's text as a device function another kernel calls.
//!
//! The several-row step of the Inkling decode (`llvq-llm/kernels/*_rows.cu`)
//! runs, for each of its rows, the very text of a served one-row kernel: a
//! wrapper kernel picks the row from its block index, offsets the row's
//! pointers, and calls the served body. The served `.cu` files stay as they
//! are; this module rewrites a copy of their text before NVRTC sees it:
//!
//! ```text
//! extern "C" __global__ void NAME(        ->  __device__ __forceinline__ void NAME_body(u32 bx_,
//! ... blockIdx.x ... (inside NAME only)   ->  ... bx_ ...
//! ```
//!
//! Nothing else changes: the same statements in the same order, so the same
//! operations on the same values. A kernel's other uses of the grid
//! (`blockDim`, `threadIdx`, `gridDim`) are refused by name rather than
//! rewritten, since a wrapper launch changes `gridDim.x`.
//!
//! Portable on purpose: the Mac host test (`tests/ink_rows_matches_served.rs`)
//! compiles the rewritten text that the card compiles, from this function.

/// The served files the several-row step of the Inkling decode reuses
/// (`llvq-llm/kernels/`), each with every kernel it defines: all of them
/// become bodies, so the rewritten copy defines no kernel the served file
/// also defines, and the card and the Mac host test compile the same text.
pub const ROWS_SOURCES: [(&str, &[&str]); 3] = [
    (
        "ink_glue.cu",
        &[
            "glue_pre",
            "glue_msg",
            "glue_post_attn",
            "glue_gate_down",
            "glue_gate_apply",
            "glue_gate_norm",
            "glue_router",
            "glue_top8",
            "glue_sel",
            "glue_post_mlp",
            "glue_ring_state",
        ],
    ),
    ("ink_scores.cu", &["attn_row"]),
    ("moe_tetra.cu", &["moe_rot", "moe_tetra_gu", "moe_tetra_down", "moe_act", "moe_tetra_rows", "moe_wsum"]),
];

/// The text of `src` with each kernel of `names` turned into a device
/// function `NAME_body` whose first parameter `bx_` stands for `blockIdx.x`.
/// `Err` when a name is not exactly one `extern "C" __global__ void NAME(`,
/// when its braces do not close, or when its body reads `gridDim` or
/// `blockIdx.y` / `blockIdx.z`.
pub fn kernel_bodies(src: &str, names: &[&str]) -> Result<String, String> {
    let mut text = src.to_string();
    for name in names {
        let head = format!("extern \"C\" __global__ void {name}(");
        let n = text.matches(&head).count();
        if n != 1 {
            return Err(format!("kernel_bodies: {n} definitions of `{name}`, expected exactly one"));
        }
        let at = text.find(&head).expect("counted above");
        let open = text[at..].find('{').map(|i| at + i).ok_or_else(|| format!("kernel_bodies: `{name}` has no body"))?;
        let close = matching_brace(&text, open).ok_or_else(|| format!("kernel_bodies: the body of `{name}` does not close"))?;
        let body = &text[open..=close];
        for bad in ["gridDim", "blockIdx.y", "blockIdx.z"] {
            if body.contains(bad) {
                return Err(format!("kernel_bodies: `{name}` reads `{bad}`, which a wrapper launch changes"));
            }
        }
        let body = body.replace("blockIdx.x", "bx_");
        let new_head = format!("__device__ __forceinline__ void {name}_body(u32 bx_, ");
        let params = &text[at + head.len()..open];
        text = format!("{}{new_head}{params}{body}{}", &text[..at], &text[close + 1..]);
    }
    Ok(text)
}

/// The index of the `}` that closes the `{` at `open`, skipping comments and
/// character or string literals.
fn matching_brace(text: &str, open: usize) -> Option<usize> {
    let b = text.as_bytes();
    let mut depth = 0usize;
    let mut i = open;
    while i < b.len() {
        match b[i] {
            b'/' if b.get(i + 1) == Some(&b'/') => {
                while i < b.len() && b[i] != b'\n' {
                    i += 1;
                }
                continue;
            }
            b'/' if b.get(i + 1) == Some(&b'*') => {
                i += 2;
                while i + 1 < b.len() && !(b[i] == b'*' && b[i + 1] == b'/') {
                    i += 1;
                }
                i += 2;
                continue;
            }
            q @ (b'"' | b'\'') => {
                i += 1;
                while i < b.len() && b[i] != q {
                    if b[i] == b'\\' {
                        i += 1;
                    }
                    i += 1;
                }
            }
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::kernel_bodies;

    const SRC: &str = "typedef unsigned int u32;\n\
        extern \"C\" __global__ void a(const float* x, float* y, u32 n)\n{\n    // } a brace in a comment\n    \
        const u32 i = blockIdx.x * blockDim.x + threadIdx.x;\n    if (i < n) { y[i] = x[i]; }\n}\n\
        extern \"C\" __global__ void b(float* y)\n{\n    y[blockIdx.x] = 1.0f;\n}\n";

    #[test]
    fn a_named_kernel_becomes_a_body_and_the_others_stay() {
        let t = kernel_bodies(SRC, &["a"]).unwrap();
        assert!(t.contains("__device__ __forceinline__ void a_body(u32 bx_, const float* x, float* y, u32 n)"));
        assert!(t.contains("const u32 i = bx_ * blockDim.x + threadIdx.x;"));
        assert!(t.contains("// } a brace in a comment"));
        // `b` is untouched, its blockIdx.x included
        assert!(t.contains("extern \"C\" __global__ void b(float* y)\n{\n    y[blockIdx.x] = 1.0f;\n}"));
        assert_eq!(t.matches("bx_").count(), 2);
    }

    #[test]
    fn both_kernels_and_nothing_else_changes() {
        let t = kernel_bodies(SRC, &["a", "b"]).unwrap();
        let back = t
            .replace("__device__ __forceinline__ void a_body(u32 bx_, ", "extern \"C\" __global__ void a(")
            .replace("__device__ __forceinline__ void b_body(u32 bx_, ", "extern \"C\" __global__ void b(")
            .replace("bx_", "blockIdx.x");
        assert_eq!(back, SRC);
    }

    #[test]
    fn refusals_name_the_kernel() {
        assert!(kernel_bodies(SRC, &["c"]).unwrap_err().contains("0 definitions of `c`"));
        let twice = format!("{SRC}{}", "extern \"C\" __global__ void b(float* y)\n{\n}\n");
        assert!(kernel_bodies(&twice, &["b"]).unwrap_err().contains("2 definitions"));
        let grid = SRC.replace("y[blockIdx.x] = 1.0f;", "y[gridDim.x] = 1.0f;");
        assert!(kernel_bodies(&grid, &["b"]).unwrap_err().contains("gridDim"));
        let open = "typedef unsigned int u32;\nextern \"C\" __global__ void a(float* y)\n{\n    {\n}\n";
        assert!(kernel_bodies(open, &["a"]).unwrap_err().contains("does not close"));
    }

    #[test]
    fn the_served_kernels_the_rows_step_reuses_transform() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../llvq-llm/kernels");
        for (file, names) in super::ROWS_SOURCES {
            let src = std::fs::read_to_string(root.join(file)).unwrap();
            let t = kernel_bodies(&src, names).unwrap();
            for n in names {
                assert!(t.contains(&format!("void {n}_body(u32 bx_, ")), "{file}: {n}");
            }
            // every kernel of the file is in the list
            assert!(!t.contains("extern \"C\""), "{file}: a kernel is left out of ROWS_SOURCES");
        }
    }
}
