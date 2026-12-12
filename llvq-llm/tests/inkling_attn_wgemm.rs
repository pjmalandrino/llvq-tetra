//! The attention products of a several-row call read in BF16 in place
//! (`inkling::attn_wgemm`, through `FusedAttn::product_in_place`) against the
//! path they replace: the matrices widened to f32 (`FusedAttn::widen`) and
//! candle's `x.matmul(&w.t())`.
//!
//! Class A: every f32 of every product equal. Random BF16 weights at the
//! model's shapes (hidden 2,304, 24 heads of 128, 8 key-value heads, relative
//! width 16), a sliding block with a static convolution and a full block with
//! a dynamic one (whose `weight_proj` rows sit between the key and the value
//! rows of the kernels' buffer), all seven matrices, and row counts that
//! reach every tile and alignment branch candle picks on this device: 2 to 8
//! (a verify step), 15 to 17 (the vector tile's edge), 37, 128 and 512 (a
//! prompt piece). An input laid out transposed is refused, and the caller
//! keeps the widened product.
//!
//! Synthetic, a few seconds of GPU: not a heavy job, but one at a time.
#![cfg(all(target_os = "macos", feature = "metal"))]

use std::sync::{Arc, Mutex};

use candle_core::{Device, Tensor};
use llvq_llm::inkling::attn_dense::{AttnDense, AttnDenseWeights, AttnMat, DenseParts, FusedAttn};
use llvq_llm::inkling::config::InklingConfig;
use llvq_llm::inkling::layers::{linear, KvConv};

static GPU: Mutex<()> = Mutex::new(());

fn cfg() -> InklingConfig {
    serde_json::from_value(serde_json::json!({
        "hidden_size": 2304, "num_hidden_layers": 24, "vocab_size": 201024, "unpadded_vocab_size": 200058,
        "num_attention_heads": 24, "num_key_value_heads": 8, "head_dim": 128,
        "swa_head_dim": 128, "swa_num_attention_heads": 24, "swa_num_key_value_heads": 8,
        "sliding_window_size": 1024, "d_rel": 16, "rel_extent": 1024,
        "log_scaling_n_floor": 8192, "log_scaling_alpha": 0.1, "rms_norm_eps": 1e-6,
        "qk_l2_clip_threshold": 22.627416997969522, "rel_l2_clip_threshold": 8.0, "sconv_kernel_size": 4,
        "final_logit_softcapping": 30.0, "n_layers_per_attn_res_block": 6,
        "n_routed_experts": 128, "num_experts_per_tok": 8, "intermediate_size": 1152,
        "mlp_gate_softcap": 4.0, "mlp_up_softcap": 25.0, "route_scale": 8.0,
        "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64}
    }))
    .expect("a config")
}

/// xorshift64*, Box-Muller: the same inputs on every run.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn normal(&mut self) -> f32 {
        let u = ((self.next() >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
        let v = ((self.next() >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
        ((-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()) as f32
    }
    /// Normal values rounded to BF16, held in f32.
    fn bf(&mut self, n: usize, sigma: f32) -> Vec<f32> {
        (0..n).map(|_| half::bf16::from_f32(sigma * self.normal()).to_f32()).collect()
    }
    fn f32s(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.normal()).collect()
    }
}

const H: usize = 2304;
const NH: usize = 24;
const NKV: usize = 8;
const HD: usize = 128;
const DR: usize = 16;
const EXT: usize = 1024;
const TAPS: usize = 4;

/// One attention block's kernel buffers from random BF16 weights.
fn block(dev: &Device, kernels: &Arc<AttnDense>, seed: u64, dynamic: bool) -> FusedAttn {
    let mut r = Rng(seed | 1);
    let (din, c) = (NH * HD, NKV * HD);
    let t = |v: Vec<f32>, s: &[usize]| Tensor::from_vec(v, s, &Device::Cpu).unwrap();
    let s = 1.0 / (H as f32).sqrt();
    let wq = t(r.bf(din * H, s), &[din, H]);
    let wr = t(r.bf(NH * DR * H, s), &[NH * DR, H]);
    let sink = t(r.bf(NH * H, s), &[NH, H]);
    let gate = t(r.bf(din * H, s), &[din, H]);
    let wk = t(r.bf(c * H, 2.0 * s), &[c, H]);
    let wv = t(r.bf(c * H, s), &[c, H]);
    let wo = t(r.bf(H * din, 1.0 / (din as f32).sqrt()), &[H, din]);
    let q_scale = t(r.bf(NH * HD, 1.0), &[NH, HD]);
    let rel_scale = t(r.bf(NH * DR, 1.0), &[NH, DR]);
    let rel_proj = t(r.bf(DR * EXT, 0.25), &[DR, EXT]);
    let conv = |r: &mut Rng| {
        if dynamic {
            KvConv::Dynamic { static_w: t(r.bf(TAPS * c, 0.5), &[TAPS, c]), weight_proj: t(r.bf(NKV * TAPS * H, s), &[NKV * TAPS, H]) }
        } else {
            KvConv::Static(t(r.bf(c * TAPS, 0.5), &[c, TAPS]))
        }
    };
    let (k_conv, v_conv) = (conv(&mut r), conv(&mut r));
    let parts = DenseParts {
        heads: NH,
        kv_heads: NKV,
        head_dim: HD,
        sliding: !dynamic,
        rel_extent: EXT,
        wq: &wq,
        wr: &wr,
        sink: &sink,
        gate: &gate,
        wk: &wk,
        wv: &wv,
        wo: &wo,
        q_scale: &q_scale,
        rel_scale: &rel_scale,
        rel_proj: &rel_proj,
        k_conv: &k_conv,
        v_conv: &v_conv,
    };
    let w = AttnDenseWeights::from_parts(&parts, &cfg(), dev).expect("the kernels' buffers");
    FusedAttn::new(kernels.clone(), w, dev)
}

fn bits(t: &Tensor) -> Vec<u32> {
    t.flatten_all().unwrap().to_device(&Device::Cpu).unwrap().to_vec1::<f32>().unwrap().iter().map(|x| x.to_bits()).collect()
}

/// Every product of `a` at `rows` rows, in place against widened: the count of differing f32.
fn compare(a: &FusedAttn, dev: &Device, seed: u64, rows: usize) -> Vec<(AttnMat, usize, usize)> {
    let wide = a.widen().expect("widened");
    let mut r = Rng(seed | 1);
    let mats = [
        (AttnMat::Q, &wide.wq, H),
        (AttnMat::R, &wide.wr, H),
        (AttnMat::Sink, &wide.sink, H),
        (AttnMat::Gate, &wide.gate, H),
        (AttnMat::K, &wide.wk, H),
        (AttnMat::V, &wide.wv, H),
        (AttnMat::O, &wide.wo, NH * HD),
    ];
    let mut out = vec![];
    for (m, w, k) in mats {
        let x = Tensor::from_vec(r.f32s(rows * k), (rows, k), dev).unwrap();
        let want = bits(&linear(&x, w).unwrap());
        let got = bits(&a.product_in_place(m, &x).unwrap().expect("a contiguous input is taken"));
        assert_eq!(got.len(), want.len(), "{m:?} at {rows} rows");
        out.push((m, got.iter().zip(&want).filter(|(g, w)| g != w).count(), want.len()));
    }
    out
}

#[test]
fn in_place_products_are_the_widened_products_at_model_shapes() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::new_metal(0).expect("Metal");
    let kernels = Arc::new(AttnDense::new(&dev).expect("kernels"));
    let mut differ = vec![];
    for (b, dynamic) in [(0xA1u64, false), (0xA2, true)] {
        let a = block(&dev, &kernels, b, dynamic);
        for (i, rows) in [2usize, 3, 4, 5, 8, 15, 16, 17, 37, 128, 512].into_iter().enumerate() {
            for (m, n, total) in compare(&a, &dev, b * 1000 + i as u64, rows) {
                if n > 0 {
                    differ.push(format!("{} {m:?} {rows} rows: {n} of {total}", if dynamic { "full" } else { "sliding" }));
                }
            }
        }
    }
    assert!(differ.is_empty(), "f32 that differ:\n{}", differ.join("\n"));
}

#[test]
fn a_transposed_input_is_refused() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::new_metal(0).expect("Metal");
    let kernels = Arc::new(AttnDense::new(&dev).expect("kernels"));
    let a = block(&dev, &kernels, 0xA3, false);
    let mut r = Rng(7);
    let xt = Tensor::from_vec(r.f32s(H * 4), (H, 4), &dev).unwrap().t().unwrap();
    assert!(a.product_in_place(AttnMat::Q, &xt).unwrap().is_none(), "a transposed [4, H] view goes to the widened path");
    let x = xt.contiguous().unwrap();
    assert!(a.product_in_place(AttnMat::Q, &x).unwrap().is_some());
    assert!(a.product_in_place(AttnMat::O, &x).is_err(), "wo reads heads * head_dim columns, not hidden");
}
