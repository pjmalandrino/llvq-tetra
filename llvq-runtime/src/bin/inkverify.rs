//! `inkverify`: measurement only, never served. Two readings on Inkling 2 Mini loaded as `llvq serve` loads it
//! (`llvq_runtime::inkling::load_for_measurement`), for the draft route of
//! `proofs/preregistration-inkling-verify-mac-2026-12-11.md`.
//!
//! ```text
//! inkverify verify --model <inkling.json> --context <ids.json> --out <report.json>
//!                  [--ctx 500,4000] [--kmax 8] [--rounds 7] [--reps 3]
//! inkverify gen    --model <inkling.json> --out <gen.json> --taps <taps.f32> --kind <name>=<prompts.jsonl>[:<cat>,<cat>..] ...
//!                  [--max-new 400] [--target 2000]
//! inkverify head   --model <inkling.json> --out <unembed.f32>
//! inkverify union  --gen <gen.json> --out <union.json> [--kmax 8] [--boot 2000]
//! inkverify ident  --model <inkling.json> --context <ids.json> --out <report.json> [--ctxs 0:500,2000:2500,0:4000] [--rows 2,3,4,8]
//! inkverify diag   --model <inkling.json> --context <ids.json> --out <report.json> [--ctx 500] [--rows 2,4,8] [--cfgs ...]
//! inkverify ttft   --model <inkling.json> --context <ids.json> --out <report.json> [--n 2000] [--rounds 7]
//! ```
//!
//! `verify --lean on` adds the arms `l2`.. : the same several-row calls through the lean path ([`set_path`]),
//! for `proofs/preregistration-inkling-verif-lignes-2026-12-11.md`. `ident` is that prereg's identity gate,
//! `diag` its attribution by switch, `ttft` its prompt read.
//!
//! `verify` reads the first N ids of `--context` (a JSON object with `ids`) through the prompt path, decodes the
//! model's next `kmax` greedy tokens g0.. by one-row steps, and rolls the cache back to the end of the context. Each
//! arm is then one call on that held context, ended by reading its logits to the host and taking each row's first
//! maximum, then a rollback: `d1` the served one-row step (fused glue), `vK` the prompt path fed g0..g(K-1) with the
//! logits of every row, `c1` the prompt path fed g0 with the fused glue off for the call. One warm-up round is
//! dropped; in each timed round each arm runs `--reps` times and keeps its median, the arm order rotated by one a
//! round. After the rounds, one pass of `d1`, `c1`, `v3` and `vkmax` under the phase clock.
//!
//! `gen` renders each prompt with the checkpoint's template (one user message, the template's default effort),
//! decodes greedily by one-row steps with the visits recorded, and writes per generation the ids, the part of each
//! id (thinking or text), and the 8 experts of every visit of every step; `--taps` gets, for every position read
//! (prompt and generated), the four hidden states the checkpoint's block drafter reads (`TAP_INPUTS`, then the
//! final normed state) and the normed embedding of the token read, f32.
//!
//! `head` writes the served int4 g64 output table decoded to f32, `[unpadded vocab, hidden]`, for an offline
//! replay of the drafter against the served head. A kind stops at `--target` generated
//! positions or at the end of its prompts.
//!
//! `union` counts, per generation, visit and window of k consecutive steps, the distinct experts the window routes
//! to, and gives by kind and k the pooled mean with a bootstrap interval over generations, percentiles, the mean by
//! visit, and the thinking and text parts apart (a window that spans both is in neither).

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{bail, ensure, Context, Result};
use llvq_llm::candle::{DType, Device, Tensor};
use llvq_llm::inkchat::{mark, InkChat, Json};
use llvq_llm::inkling::layers::phases;
use llvq_llm::inkling::{GlueKind, Inkling, InklingCache};
use serde_json::{json, Value};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mode = args.next().unwrap_or_default();
    let rest: Vec<String> = args.collect();
    match mode.as_str() {
        "verify" => verify(&Opts::parse(&rest)?),
        "gen" => gen(&Opts::parse(&rest)?),
        "union" => union(&Opts::parse(&rest)?),
        "head" => head(&Opts::parse(&rest)?),
        "diag" => diag(&Opts::parse(&rest)?),
        "ident" => ident(&Opts::parse(&rest)?),
        "ttft" => ttft(&Opts::parse(&rest)?),
        "xident" => xident(&Opts::parse(&rest)?),
        "steady" => steady(&Opts::parse(&rest)?),
        _ => bail!("usage: inkverify verify|gen|union|head|ident|diag|ttft ... (see the file's head)"),
    }
}

/// `--key value` pairs; `--kind` may repeat.
struct Opts {
    one: BTreeMap<String, String>,
    kinds: Vec<String>,
}

impl Opts {
    fn parse(a: &[String]) -> Result<Self> {
        let (mut one, mut kinds) = (BTreeMap::new(), vec![]);
        let mut it = a.iter();
        while let Some(k) = it.next() {
            let Some(name) = k.strip_prefix("--") else { bail!("{k}: expected --key value") };
            let v = it.next().with_context(|| format!("--{name} needs a value"))?.clone();
            if name == "kind" {
                kinds.push(v);
            } else if one.insert(name.to_string(), v).is_some() {
                bail!("--{name} given twice");
            }
        }
        Ok(Opts { one, kinds })
    }
    fn path(&self, k: &str) -> Result<PathBuf> {
        Ok(self.one.get(k).with_context(|| format!("--{k} is required"))?.into())
    }
    fn num(&self, k: &str, default: usize) -> Result<usize> {
        self.one.get(k).map(|v| v.parse().with_context(|| format!("--{k} {v}"))).unwrap_or(Ok(default))
    }
}

/// The first maximum of a row, as the served `pick` takes it at temperature zero.
fn first_max(v: &[f32]) -> usize {
    let (mut best, mut at) = (f32::NEG_INFINITY, 0usize);
    for (i, &x) in v.iter().enumerate() {
        if x > best {
            best = x;
            at = i;
        }
    }
    at
}

/// Every row's first maximum, the logits read to the host as the server reads them.
fn host_argmax(logits: &Tensor) -> Result<Vec<u32>> {
    let l = logits.to_dtype(DType::F32)?.to_device(&Device::Cpu)?;
    let l = if l.rank() == 1 { l.unsqueeze(0)? } else { l };
    Ok(l.to_vec2::<f32>()?.iter().map(|r| first_max(r) as u32).collect())
}

fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    let n = s.len();
    if n % 2 == 1 {
        s[n / 2]
    } else {
        (s[n / 2 - 1] + s[n / 2]) / 2.0
    }
}

/// The arms in round `r`'s order: the list rotated left by `r`.
fn round_order<T: Clone>(arms: &[T], r: usize) -> Vec<T> {
    let n = arms.len();
    (0..n).map(|i| arms[(i + r) % n].clone()).collect()
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Arm {
    D1,
    C1,
    V(usize),
    /// `V` through the lean several-row path ([`set_path`]).
    L(usize),
    /// `V` through `Inkling::forward_rows_exact`: every row bit for bit the one-row step.
    X(usize),
}

impl Arm {
    fn name(self) -> String {
        match self {
            Arm::D1 => "d1".into(),
            Arm::C1 => "c1".into(),
            Arm::V(k) => format!("v{k}"),
            Arm::L(k) => format!("l{k}"),
            Arm::X(k) => format!("x{k}"),
        }
    }
}

/// The several-row path: `lean` reads the attention matrices in BF16 in place, sends the rows' experts through
/// one launch a step for the layer, and builds the score bias on the device; otherwise each is the reference it
/// replaces. Every switch is meant to keep every bit (class A); `ident` is the gate.
///
/// The lean level (`--level`, default 1) is set once for the process: 1 the three switches above; 2 also scores
/// the query heads of a key-value head as one matrix (no `repeat_kv` copy, in pieces under 16 rows); 3 also routes
/// the rows' experts on the device row by row (no read back to the host).
fn set_path(model: &mut Inkling, dev: &Device, lean: bool) -> Result<()> {
    let level = if lean { LEVEL.load(std::sync::atomic::Ordering::Relaxed) } else { 0 };
    model.set_moe_batch_rows(lean);
    llvq_llm::inkling::attn_bias::set_on_device(lean.then_some(dev))?;
    llvq_llm::inkling::layers::set_bf16_products(lean);
    llvq_llm::inkling::layers::set_rows_device_routing(level >= 3);
    llvq_llm::inkling::layers::set_grouped_rows(level >= 2);
    Ok(())
}

/// The lean level of [`set_path`].
static LEVEL: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(1);

/// `--level 1|2|3`, for the process.
fn read_level(o: &Opts) -> Result<u8> {
    let l = match o.one.get("level").map(String::as_str) {
        None | Some("1") => 1,
        Some("2") => 2,
        Some("3") => 3,
        Some(v) => bail!("--level {v}: 1, 2 or 3"),
    };
    LEVEL.store(l, std::sync::atomic::Ordering::Relaxed);
    let rk = match o.one.get("rows-kernels").map(String::as_str) {
        None | Some("off") => false,
        Some("on") => true,
        Some(v) => bail!("--rows-kernels {v}: on or off"),
    };
    llvq_llm::inkling::layers::set_rows_kernels(rk);
    match o.one.get("moe-shared").map(String::as_str) {
        None | Some("off") => {}
        Some("on") => llvq_llm::fused_metal::set_moe_rows_shared(true),
        Some(v) => bail!("--moe-shared {v}: on or off"),
    }
    match o.one.get("wide-rows").map(String::as_str) {
        None | Some("off") => {}
        Some("on") => llvq_llm::inkling::attn_dense::set_wide_rows(true),
        Some(v) => bail!("--wide-rows {v}: on or off"),
    }
    match o.one.get("moe-r2").map(String::as_str) {
        None | Some("off") => {}
        Some("on") => llvq_llm::fused_metal::set_moe_rows_r2(true),
        Some(v) => bail!("--moe-r2 {v}: on or off"),
    }
    Ok(l)
}

/// One call of `arm` on the held context, ended on the host, then the rollback; its seconds.
fn call(model: &mut Inkling, cache: &mut InklingCache, dev: &Device, g: &[u32], arm: Arm, phased: bool) -> Result<(f64, [f64; 11])> {
    let m = cache.mark();
    if arm == Arm::C1 {
        model.set_glue(GlueKind::Candle)?;
    }
    if let Arm::L(_) = arm {
        set_path(model, dev, true)?;
    }
    dev.synchronize()?;
    if phased {
        phases::start(dev)?;
    }
    let t0 = Instant::now();
    let ids: &[u32] = match arm {
        Arm::D1 | Arm::C1 => &g[..1],
        Arm::V(k) | Arm::L(k) | Arm::X(k) => &g[..k],
    };
    let logits = match arm {
        Arm::X(_) => model.forward_rows_exact(ids, cache)?.logits,
        _ => model.forward_pieces(ids, cache, ids.len() > 1)?,
    };
    let picks = host_argmax(&logits)?;
    let s = t0.elapsed().as_secs_f64();
    let acc = if phased {
        phases::mark(dev, phases::Phase::Readback)?;
        phases::stop()
    } else {
        [0.0; 11]
    };
    ensure!(picks.len() == ids.len(), "{}: {} rows read, {} fed", arm.name(), picks.len(), ids.len());
    cache.rollback(&m)?;
    if arm == Arm::C1 {
        model.set_glue(GlueKind::Fused)?;
    }
    if let Arm::L(_) = arm {
        set_path(model, dev, false)?;
    }
    Ok((s, acc))
}

fn verify(o: &Opts) -> Result<()> {
    let ctxs: Vec<usize> = o.one.get("ctx").map(String::as_str).unwrap_or("500,4000").split(',').map(str::parse).collect::<Result<_, _>>()?;
    let (kmax, rounds, reps) = (o.num("kmax", 8)?, o.num("rounds", 7)?, o.num("reps", 3)?);
    ensure!(kmax >= 3, "--kmax {kmax}: at least 3");
    let ctx_ids: Vec<u32> = {
        let v: Value = serde_json::from_str(&std::fs::read_to_string(o.path("context")?)?)?;
        serde_json::from_value(v["ids"].clone()).context("--context: an object with ids")?
    };
    let t = Instant::now();
    let (mut model, dev, _chat, lines) = llvq_runtime::inkling::load_for_measurement(&o.path("model")?)?;
    let load_s = t.elapsed().as_secs_f64();
    let level = read_level(o)?;
    let lean = match o.one.get("lean").map(String::as_str) {
        None | Some("off") => false,
        Some("on") => true,
        Some(v) => bail!("--lean {v}: on or off"),
    };
    let mut arms = vec![Arm::D1, Arm::C1];
    arms.extend((2..=kmax).map(Arm::V));
    if lean {
        arms.extend((2..=kmax).map(Arm::L));
    }
    let exact = o.one.get("exact").map(String::as_str) == Some("on");
    if exact {
        arms.extend((2..=kmax).map(Arm::X));
    }
    let mut out = vec![];
    for &n in &ctxs {
        ensure!(n <= ctx_ids.len(), "--ctx {n}: the context file holds {} ids", ctx_ids.len());
        let mut cache = model.new_cache();
        let t = Instant::now();
        let mut logits = model.forward_pieces(&ctx_ids[..n], &mut cache, false)?;
        let mut g = vec![];
        let m0 = cache.mark();
        for _ in 0..kmax {
            let tok = host_argmax(&logits)?[0];
            g.push(tok);
            logits = model.forward_pieces(&[tok], &mut cache, false)?;
        }
        cache.rollback(&m0)?;
        let prefill_s = t.elapsed().as_secs_f64();
        eprintln!("ctx {n}: read and {kmax} steps in {prefill_s:.1} s, g {g:?}");
        // Round 0 warms every shape and is dropped.
        let mut rows: Vec<BTreeMap<String, f64>> = vec![];
        for r in 0..=rounds {
            let mut med = BTreeMap::new();
            for arm in round_order(&arms, r) {
                let mut ts = vec![];
                for _ in 0..reps {
                    ts.push(call(&mut model, &mut cache, &dev, &g, arm, false)?.0);
                }
                med.insert(arm.name(), median(&ts));
            }
            eprintln!("ctx {n} round {r}: {:?}", med.iter().map(|(k, v)| format!("{k} {:.2}", v * 1e3)).collect::<Vec<_>>());
            if r > 0 {
                rows.push(med);
            }
        }
        let mut summary = serde_json::Map::new();
        for arm in &arms {
            let name = arm.name();
            let abs: Vec<f64> = rows.iter().map(|m| m[&name] * 1e3).collect();
            let ratio: Vec<f64> = rows.iter().map(|m| m[&name] / m["d1"]).collect();
            summary.insert(
                name,
                json!({"ms_median": median(&abs), "ms_min": abs.iter().cloned().fold(f64::INFINITY, f64::min),
                       "ms_max": abs.iter().cloned().fold(0.0, f64::max), "ratio_median": median(&ratio),
                       "ratio_min": ratio.iter().cloned().fold(f64::INFINITY, f64::min),
                       "ratio_max": ratio.iter().cloned().fold(0.0, f64::max), "ratio_rounds": ratio}),
            );
        }
        let mut phased = serde_json::Map::new();
        let mut phase_arms = vec![Arm::D1, Arm::C1, Arm::V(3), Arm::V(4), Arm::V(kmax)];
        if lean {
            phase_arms.extend([Arm::L(3), Arm::L(4), Arm::L(kmax)]);
        }
        if exact {
            phase_arms.extend([Arm::X(4), Arm::X(kmax)]);
        }
        for arm in phase_arms {
            let (s, acc) = call(&mut model, &mut cache, &dev, &g, arm, true)?;
            let parts: serde_json::Map<String, Value> =
                phases::ALL.iter().zip(acc).map(|(p, s)| (p.name().to_string(), json!(s * 1e3))).collect();
            phased.insert(arm.name(), json!({"ms_total_drained": s * 1e3, "ms_by_phase": parts}));
        }
        out.push(json!({"ctx": n, "held": cache.len(), "greedy": g, "read_s": prefill_s,
                        "rounds_ms": rows.iter().map(|m| m.iter().map(|(k, v)| (k.clone(), json!(v * 1e3))).collect::<serde_json::Map<_, _>>()).collect::<Vec<_>>(),
                        "arms": summary, "phases": phased}));
    }
    let report = json!({"mode": "verify", "lean": lean, "level": level, "bf16_product_calls": llvq_llm::inkling::layers::bf16_product_calls(),
                        "load_s": load_s, "load": lines, "rounds": rounds, "reps": reps,
                        "kmax": kmax, "contexts": out});
    std::fs::write(o.path("out")?, serde_json::to_string_pretty(&report)?)?;
    Ok(())
}

/// The engine switches a diagnostic configuration sets before its calls.
#[derive(Clone, Copy, Debug)]
struct DiagCfg {
    name: &'static str,
    rows: bool,
    bias: bool,
    keep: bool,
    inplace: bool,
    route: bool,
    grouped: bool,
}

fn apply_cfg(model: &mut Inkling, dev: &Device, c: DiagCfg) -> Result<()> {
    model.set_moe_batch_rows(c.rows);
    llvq_llm::inkling::attn_bias::set_on_device(c.bias.then_some(dev))?;
    llvq_llm::inkling::attn_dense::set_keep_wide(c.keep);
    llvq_llm::inkling::layers::set_bf16_products(c.inplace);
    llvq_llm::inkling::layers::set_rows_device_routing(c.route);
    llvq_llm::inkling::layers::set_grouped_rows(c.grouped);
    Ok(())
}

/// One several-row call on the held context, ended on the host; its seconds and its logits as f32 bits.
fn call_rows(model: &mut Inkling, cache: &mut InklingCache, dev: &Device, ids: &[u32], phased: bool) -> Result<(f64, Vec<u32>, [f64; 11])> {
    let m = cache.mark();
    dev.synchronize()?;
    if phased {
        phases::start(dev)?;
    }
    let t0 = Instant::now();
    let logits = model.forward_pieces(ids, cache, ids.len() > 1)?;
    let l = logits.to_dtype(DType::F32)?.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
    let s = t0.elapsed().as_secs_f64();
    let acc = if phased {
        phases::mark(dev, phases::Phase::Readback)?;
        phases::stop()
    } else {
        [0.0; 11]
    };
    cache.rollback(&m)?;
    Ok((s, l.iter().map(|x| x.to_bits()).collect(), acc))
}

/// `inkverify diag --model <inkling.json> --context <ids.json> --out <report.json> [--ctx 500] [--rows 2,4,8]
/// [--rounds 3] [--reps 3] [--cfgs base,rows,bias,inplace,lean]` (also `keep`, `rows+bias`): the time of a several-row call under
/// engine switches that keep every bit, against the one-row step, round by round; and whether each switch kept
/// the logits of the base configuration.
fn diag(o: &Opts) -> Result<()> {
    let n = o.num("ctx", 500)?;
    let (rounds, reps) = (o.num("rounds", 3)?, o.num("reps", 3)?);
    let ts: Vec<usize> = o.one.get("rows").map(String::as_str).unwrap_or("2,4,8").split(',').map(str::parse).collect::<Result<_, _>>()?;
    let c = |name, rows, bias, keep, inplace, route, grouped| DiagCfg { name, rows, bias, keep, inplace, route, grouped };
    let all = [
        c("base", false, false, false, false, false, false),
        c("rows", true, false, false, false, false, false),
        c("bias", false, true, false, false, false, false),
        c("inplace", false, false, false, true, false, false),
        c("keep", false, false, true, false, false, false),
        c("lean", true, true, false, true, false, false),
        c("rows+bias", true, true, false, false, false, false),
        c("lean+route", true, true, false, true, true, false),
        c("lean+grouped", true, true, false, true, false, true),
        c("lean2", true, true, false, true, true, true),
    ];
    let want: Vec<String> = o.one.get("cfgs").map(String::as_str).unwrap_or("base,rows,bias,inplace,lean").split(',').map(str::to_string).collect();
    let cfgs: Vec<DiagCfg> = want.iter().map(|w| all.iter().find(|c| c.name == w).copied().with_context(|| format!("--cfgs {w}"))).collect::<Result<_>>()?;
    let ctx_ids: Vec<u32> = {
        let v: Value = serde_json::from_str(&std::fs::read_to_string(o.path("context")?)?)?;
        serde_json::from_value(v["ids"].clone()).context("--context: an object with ids")?
    };
    let (mut model, dev, _chat, lines) = llvq_runtime::inkling::load_for_measurement(&o.path("model")?)?;
    let mut cache = model.new_cache();
    let mut logits = model.forward_pieces(&ctx_ids[..n], &mut cache, false)?;
    let kmax = *ts.iter().max().context("--rows")?;
    let mut g = vec![];
    let m0 = cache.mark();
    for _ in 0..kmax {
        let tok = host_argmax(&logits)?[0];
        g.push(tok);
        logits = model.forward_pieces(&[tok], &mut cache, false)?;
    }
    cache.rollback(&m0)?;
    let mut base_bits: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
    let mut same: BTreeMap<String, bool> = BTreeMap::new();
    let mut rows_out: Vec<BTreeMap<String, f64>> = vec![];
    for r in 0..=rounds {
        let mut med = BTreeMap::new();
        let mut d1 = vec![];
        for _ in 0..reps {
            d1.push(call(&mut model, &mut cache, &dev, &g, Arm::D1, false)?.0);
        }
        med.insert("d1".to_string(), median(&d1));
        for c in round_order(&cfgs, r) {
            apply_cfg(&mut model, &dev, c)?;
            for &t in &ts {
                let mut v = vec![];
                for _ in 0..reps {
                    let (s, bits, _) = call_rows(&mut model, &mut cache, &dev, &g[..t], false)?;
                    v.push(s);
                    match base_bits.get(&t) {
                        None if c.name == "base" => {
                            base_bits.insert(t, bits);
                        }
                        Some(b) => {
                            let k = format!("{} v{t}", c.name);
                            let ok = *b == bits;
                            same.entry(k).and_modify(|x| *x &= ok).or_insert(ok);
                        }
                        None => {}
                    }
                }
                med.insert(format!("{} v{t}", c.name), median(&v));
            }
        }
        apply_cfg(&mut model, &dev, all[0])?;
        eprintln!("round {r}: {}", med.iter().map(|(k, v)| format!("{k} {:.1}", v * 1e3)).collect::<Vec<_>>().join(", "));
        if r > 0 {
            rows_out.push(med);
        }
    }
    let mut summary = serde_json::Map::new();
    for k in rows_out[0].keys() {
        let ratio: Vec<f64> = rows_out.iter().map(|m| m[k] / m["d1"]).collect();
        let ms: Vec<f64> = rows_out.iter().map(|m| m[k] * 1e3).collect();
        summary.insert(k.clone(), json!({"ms_median": median(&ms), "ratio_median": median(&ratio),
            "ratio_min": ratio.iter().cloned().fold(f64::INFINITY, f64::min), "ratio_max": ratio.iter().cloned().fold(0.0, f64::max)}));
    }
    let mut phased = serde_json::Map::new();
    for c in &cfgs {
        apply_cfg(&mut model, &dev, *c)?;
        let t = 4.min(kmax);
        let (s, _, acc) = call_rows(&mut model, &mut cache, &dev, &g[..t], true)?;
        let parts: serde_json::Map<String, Value> =
            phases::ALL.iter().zip(acc).map(|(p, s)| (p.name().to_string(), json!(s * 1e3))).collect();
        phased.insert(format!("{} v{t}", c.name), json!({"ms_total_drained": s * 1e3, "ms_by_phase": parts}));
    }
    apply_cfg(&mut model, &dev, all[0])?;
    let (s, acc) = call(&mut model, &mut cache, &dev, &g, Arm::D1, true)?;
    let parts: serde_json::Map<String, Value> = phases::ALL.iter().zip(acc).map(|(p, s)| (p.name().to_string(), json!(s * 1e3))).collect();
    phased.insert("d1".into(), json!({"ms_total_drained": s * 1e3, "ms_by_phase": parts}));
    for (k, v) in &summary {
        eprintln!("{k}: ratio {:.3} [{:.3}, {:.3}], {:.1} ms", v["ratio_median"].as_f64().unwrap_or(0.0), v["ratio_min"].as_f64().unwrap_or(0.0), v["ratio_max"].as_f64().unwrap_or(0.0), v["ms_median"].as_f64().unwrap_or(0.0));
    }
    eprintln!("same bits as base: {same:?}");
    let report = json!({"mode": "diag", "load": lines, "ctx": n, "greedy": g, "rounds": rounds, "reps": reps,
                        "summary": summary, "same_bits_as_base": same, "phases": phased,
                        "rounds_ms": rows_out.iter().map(|m| m.iter().map(|(k, v)| (k.clone(), json!(v * 1e3))).collect::<serde_json::Map<_, _>>()).collect::<Vec<_>>()});
    std::fs::write(o.path("out")?, serde_json::to_string_pretty(&report)?)?;
    Ok(())
}

/// The logits of `ids` read on the held context as f32 bits, then the rollback.
fn logits_bits(model: &mut Inkling, cache: &mut InklingCache, ids: &[u32]) -> Result<Vec<u32>> {
    let m = cache.mark();
    let l = model.forward_pieces(ids, cache, ids.len() > 1)?;
    let v = l.to_dtype(DType::F32)?.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
    cache.rollback(&m)?;
    Ok(v.iter().map(|x| x.to_bits()).collect())
}

/// How two logits vectors of `rows` rows differ: words that differ, the largest absolute difference, whether each
/// row's first maximum agrees.
fn differ(a: &[u32], b: &[u32], rows: usize) -> Value {
    let vocab = (a.len() / rows.max(1)).max(1);
    let n = a.iter().zip(b).filter(|(x, y)| x != y).count();
    let max = a.iter().zip(b).map(|(x, y)| (f32::from_bits(*x) - f32::from_bits(*y)).abs()).fold(0f32, f32::max);
    let fa: Vec<f32> = a.iter().map(|x| f32::from_bits(*x)).collect();
    let fb: Vec<f32> = b.iter().map(|x| f32::from_bits(*x)).collect();
    let same_argmax = fa.chunks(vocab).zip(fb.chunks(vocab)).all(|(x, y)| first_max(x) == first_max(y));
    json!({"equal": a == b && a.len() == b.len(), "words": a.len(), "differ": n, "max_abs": max, "same_argmax": same_argmax})
}

/// `inkverify ident --model <inkling.json> --context <ids.json> --out <report.json> [--ctxs 0:500,2000:2500,0:4000]
/// [--rows 2,3,4,8]`: the identity gate of the lean several-row path (G1). For each context window `a:b` of the
/// ids: the window read through the prompt path by each path (logits of its last position), then the model's next
/// greedy tokens by one-row steps, then for each row count the several-row call on the held context by each path,
/// every logit compared as f32 bits. Fails, naming the first difference, unless every pair is equal and the lean
/// path reached the in-place products.
fn ident(o: &Opts) -> Result<()> {
    let windows: Vec<(usize, usize)> = o
        .one
        .get("ctxs")
        .map(String::as_str)
        .unwrap_or("0:500,2000:2500,0:4000")
        .split(',')
        .map(|w| {
            let (a, b) = w.split_once(':').with_context(|| format!("--ctxs {w}: a:b"))?;
            Ok((a.parse()?, b.parse()?))
        })
        .collect::<Result<_>>()?;
    let ts: Vec<usize> = o.one.get("rows").map(String::as_str).unwrap_or("2,3,4,8").split(',').map(str::parse).collect::<Result<_, _>>()?;
    let kmax = *ts.iter().max().context("--rows")?;
    let level = read_level(o)?;
    let ctx_ids: Vec<u32> = {
        let v: Value = serde_json::from_str(&std::fs::read_to_string(o.path("context")?)?)?;
        serde_json::from_value(v["ids"].clone()).context("--context: an object with ids")?
    };
    let (mut model, dev, _chat, lines) = llvq_runtime::inkling::load_for_measurement(&o.path("model")?)?;
    let mut out = vec![];
    let mut bad = vec![];
    let calls0 = llvq_llm::inkling::layers::bf16_product_calls();
    for &(a, b) in &windows {
        ensure!(a < b && b <= ctx_ids.len(), "--ctxs {a}:{b}: the context file holds {} ids", ctx_ids.len());
        let ids = &ctx_ids[a..b];
        let mut read = |lean: bool| -> Result<(Vec<u32>, InklingCache)> {
            set_path(&mut model, &dev, lean)?;
            let mut cache = model.new_cache();
            let l = model.forward_pieces(ids, &mut cache, false)?;
            let v = l.to_dtype(DType::F32)?.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
            set_path(&mut model, &dev, false)?;
            Ok((v.iter().map(|x| x.to_bits()).collect(), cache))
        };
        let (ref_read, mut cache) = read(false)?;
        let (lean_read, _) = read(true)?;
        let d = differ(&ref_read, &lean_read, 1);
        if d["equal"] != json!(true) {
            bad.push(format!("window {a}:{b}, prompt read: {d}"));
        }
        let mut rows = serde_json::Map::new();
        rows.insert("read".into(), d);
        // The next greedy tokens by the served one-row step, then back to the end of the window.
        let m0 = cache.mark();
        let mut g = vec![first_max(&ref_read.iter().map(|x| f32::from_bits(*x)).collect::<Vec<_>>()) as u32];
        while g.len() < kmax {
            let l = model.forward_pieces(&g[g.len() - 1..], &mut cache, false)?;
            g.push(host_argmax(&l)?[0]);
        }
        cache.rollback(&m0)?;
        for &t in &ts {
            let r = logits_bits(&mut model, &mut cache, &g[..t])?;
            set_path(&mut model, &dev, true)?;
            let l = logits_bits(&mut model, &mut cache, &g[..t]);
            set_path(&mut model, &dev, false)?;
            let d = differ(&r, &l?, t);
            if d["equal"] != json!(true) {
                bad.push(format!("window {a}:{b}, {t} rows: {d}"));
            }
            rows.insert(format!("v{t}"), d);
        }
        eprintln!("window {a}:{b}: {}", serde_json::to_string(&rows)?);
        out.push(json!({"window": [a, b], "greedy": g, "compare": rows}));
    }
    let calls = llvq_llm::inkling::layers::bf16_product_calls() - calls0;
    let report = json!({"mode": "ident", "level": level, "load": lines, "bf16_product_calls": calls, "windows": out, "differences": bad});
    std::fs::write(o.path("out")?, serde_json::to_string_pretty(&report)?)?;
    ensure!(calls > 0, "the lean path never reached the in-place products");
    ensure!(bad.is_empty(), "{} pairs differ; first: {}", bad.len(), bad[0]);
    eprintln!("ident: every pair equal, {calls} products read in place");
    Ok(())
}

/// `inkverify xident --model <inkling.json> --context <ids.json> --out <report.json> [--ctxs 0:500,2000:2500,0:4000]
/// [--rows 2,4,8]`: the identity gate of `Inkling::forward_rows_exact`. For each window, read through the prompt
/// path at the lean level, then the next greedy tokens; for each row count, the tokens read by that many one-row
/// steps (every row's logits kept, f32 bits) against one exact rows call on the same held context, and then the
/// cache each leaves: one more one-row step after each, compared too. Fails on the first difference.
/// Back-to-back cost of the decode loop's own calls after a held context, nothing drained between calls:
/// `--calls` one-row steps (`forward`, its pick on the host) against `--calls` passes of `t` rows through the
/// several-row kernels (rings committed for one row after each, its picks on the host), arms rotated a round, one
/// warm-up round dropped. `--phases on` adds one pass an arm under the drained phase clock. Measurement only.
fn steady(o: &Opts) -> Result<()> {
    let n: usize = o.one.get("ctx").map(String::as_str).unwrap_or("500").parse()?;
    let ts: Vec<usize> = o.one.get("rows").map(String::as_str).unwrap_or("2,4,8").split(',').map(str::parse).collect::<Result<_, _>>()?;
    let calls: usize = o.one.get("calls").map(String::as_str).unwrap_or("24").parse()?;
    let rounds: usize = o.one.get("rounds").map(String::as_str).unwrap_or("5").parse::<usize>()? + 1;
    let level = read_level(o)?;
    ensure!(llvq_llm::inkling::layers::rows_kernels(), "steady needs --rows-kernels on");
    let ctx_ids: Vec<u32> = {
        let v: Value = serde_json::from_str(&std::fs::read_to_string(o.path("context")?)?)?;
        serde_json::from_value(v["ids"].clone()).context("--context: an object with ids")?
    };
    let (mut model, dev, _chat, lines) = llvq_runtime::inkling::load_for_measurement(&o.path("model")?)?;
    set_path(&mut model, &dev, true)?;
    let mut cache = model.new_cache();
    let l = model.forward_pieces(&ctx_ids[..n], &mut cache, false)?;
    let m0 = cache.mark();
    let tmax = *ts.iter().max().context("--rows")?;
    let mut g = vec![host_argmax(&l)?[0]];
    while g.len() < calls + tmax + 1 {
        let l = model.forward(&g[g.len() - 1..], &mut cache, false, false)?.logits;
        g.push(host_argmax(&l)?[0]);
    }
    cache.rollback(&m0)?;
    // (rows, experts shared): with `--shared-ab on`, each several-row arm also runs with the experts shared.
    // `--ab shared|wide`: the switch each several-row arm also runs flipped.
    let which = o.one.get("ab").cloned();
    let ab = which.is_some();
    let set_ab = |on: bool| match which.as_deref() {
        Some("shared") => llvq_llm::fused_metal::set_moe_rows_shared(on),
        Some("wide") => llvq_llm::inkling::attn_dense::set_wide_rows(on),
        Some("r2") => llvq_llm::fused_metal::set_moe_rows_r2(on),
        _ => {}
    };
    let base = match which.as_deref() {
        None => false,
        Some("shared") => llvq_llm::fused_metal::moe_rows_shared(),
        Some("wide") => llvq_llm::inkling::attn_dense::wide_rows(),
        Some("r2") => false,
        Some(v) => bail!("--ab {v}: shared, wide or r2"),
    };
    let mut arms: Vec<(usize, bool)> = vec![(1, base)];
    for &t in &ts {
        arms.push((t, base));
        if ab {
            arms.push((t, !base));
        }
    }
    let name = |t: usize, sh: bool| if sh != base { format!("h{t}") } else { format!("s{t}") };
    let mut rows_ms: Vec<BTreeMap<String, f64>> = vec![];
    for r in 0..rounds {
        let mut m = BTreeMap::new();
        for i in 0..arms.len() {
            let (t, sh) = arms[(i + r) % arms.len()];
            set_ab(sh);
            dev.synchronize()?;
            let t0 = Instant::now();
            // Host seconds: the call's return (encoding), the picks on the host (the wait), the commit.
            let mut host = [0.0f64; 3];
            for c in 0..calls {
                let ta = Instant::now();
                if t == 1 {
                    let l = model.forward(&g[c..c + 1], &mut cache, false, false)?.logits;
                    host[0] += ta.elapsed().as_secs_f64();
                    let tb = Instant::now();
                    host_argmax(&l)?;
                    host[1] += tb.elapsed().as_secs_f64();
                } else {
                    llvq_llm::inkling::set_defer_rows(true);
                    let f = model.forward_rows_exact(&g[c..c + t], &mut cache);
                    llvq_llm::inkling::set_defer_rows(false);
                    host[0] += ta.elapsed().as_secs_f64();
                    let tb = Instant::now();
                    host_argmax(&f?.logits)?;
                    host[1] += tb.elapsed().as_secs_f64();
                    let tc = Instant::now();
                    cache.commit_rows(1)?;
                    host[2] += tc.elapsed().as_secs_f64();
                }
            }
            dev.synchronize()?;
            m.insert(format!("{}_enc", name(t, sh)), host[0] * 1e3 / calls as f64);
            m.insert(format!("{}_wait", name(t, sh)), host[1] * 1e3 / calls as f64);
            m.insert(format!("{}_commit", name(t, sh)), host[2] * 1e3 / calls as f64);
            m.insert(name(t, sh), t0.elapsed().as_secs_f64() * 1e3 / calls as f64);
            set_ab(base);
            cache.rollback(&m0)?;
        }
        eprintln!("steady round {r}: {m:.2?}");
        if r > 0 {
            rows_ms.push(m);
        }
    }
    // `--phases on`: after the timed rounds, one pass of `calls` calls an arm under the drained phase clock, ms a call
    // by part. Each mark drains the device, so the parts attribute a call's time and their sum overstates it.
    let mut phased = serde_json::Map::new();
    if o.one.get("phases").map(String::as_str) == Some("on") {
        for &(t, sh) in &arms {
            set_ab(sh);
            phases::start(&dev)?;
            for c in 0..calls {
                if t == 1 {
                    let l = model.forward(&g[c..c + 1], &mut cache, false, false)?.logits;
                    host_argmax(&l)?;
                    phases::mark(&dev, phases::Phase::Readback)?;
                } else {
                    llvq_llm::inkling::set_defer_rows(true);
                    let f = model.forward_rows_exact(&g[c..c + t], &mut cache);
                    llvq_llm::inkling::set_defer_rows(false);
                    host_argmax(&f?.logits)?;
                    phases::mark(&dev, phases::Phase::Readback)?;
                    cache.commit_rows(1)?;
                    phases::mark(&dev, phases::Phase::CacheCopies)?;
                }
            }
            let acc = phases::stop();
            set_ab(base);
            cache.rollback(&m0)?;
            let parts: serde_json::Map<String, Value> =
                phases::ALL.iter().zip(acc.iter()).map(|(p, s)| (p.name().to_string(), json!(s * 1e3 / calls as f64))).collect();
            eprintln!("phases {}: {}", name(t, sh), serde_json::to_string(&parts)?);
            phased.insert(name(t, sh), Value::Object(parts));
        }
    }
    let mut arms_out = serde_json::Map::new();
    for &(t, sh) in &arms {
        let k = name(t, sh);
        let ms: Vec<f64> = rows_ms.iter().map(|m| m[&k]).collect();
        let ratio: Vec<f64> = rows_ms.iter().map(|m| m[&k] / m["s1"]).collect();
        let (lo, hi) = ratio.iter().fold((f64::MAX, f64::MIN), |(a, b), &x| (a.min(x), b.max(x)));
        let part = |suf: &str| median(&rows_ms.iter().map(|m| m[&format!("{k}_{suf}")]).collect::<Vec<_>>());
        eprintln!("{k}: {:.2} ms a call, {:.3} one-row steps [{lo:.3}, {hi:.3}]; host: encode {:.2}, wait {:.2}, commit {:.2} ms",
            median(&ms), median(&ratio), part("enc"), part("wait"), part("commit"));
        arms_out.insert(k, json!({"ms_median": median(&ms), "ratio_median": median(&ratio), "ratio_min": lo, "ratio_max": hi, "ratio_rounds": ratio}));
    }
    let report = json!({"mode": "steady", "level": level, "load": lines, "ctx": n, "calls": calls, "rounds_timed": rows_ms.len(), "arms": arms_out, "phases": phased});
    std::fs::write(o.path("out")?, serde_json::to_string_pretty(&report)?)?;
    Ok(())
}

fn xident(o: &Opts) -> Result<()> {
    let windows: Vec<(usize, usize)> = o
        .one
        .get("ctxs")
        .map(String::as_str)
        .unwrap_or("0:500,2000:2500,0:4000")
        .split(',')
        .map(|w| {
            let (a, b) = w.split_once(':').with_context(|| format!("--ctxs {w}: a:b"))?;
            Ok((a.parse()?, b.parse()?))
        })
        .collect::<Result<_>>()?;
    let ts: Vec<usize> = o.one.get("rows").map(String::as_str).unwrap_or("2,4,8").split(',').map(str::parse).collect::<Result<_, _>>()?;
    let kmax = *ts.iter().max().context("--rows")? + 1;
    let level = read_level(o)?;
    let ctx_ids: Vec<u32> = {
        let v: Value = serde_json::from_str(&std::fs::read_to_string(o.path("context")?)?)?;
        serde_json::from_value(v["ids"].clone()).context("--context: an object with ids")?
    };
    let (mut model, dev, _chat, lines) = llvq_runtime::inkling::load_for_measurement(&o.path("model")?)?;
    set_path(&mut model, &dev, true)?;
    let bits = |l: &Tensor| -> Result<Vec<u32>> {
        Ok(l.to_dtype(DType::F32)?.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?.iter().map(|x| x.to_bits()).collect())
    };
    let mut out = vec![];
    let mut bad = vec![];
    for &(a, b) in &windows {
        ensure!(a < b && b <= ctx_ids.len(), "--ctxs {a}:{b}: the context file holds {} ids", ctx_ids.len());
        let mut cache = model.new_cache();
        let l = model.forward_pieces(&ctx_ids[a..b], &mut cache, false)?;
        let m0 = cache.mark();
        let mut g = vec![host_argmax(&l)?[0]];
        while g.len() < kmax {
            let l = model.forward_pieces(&g[g.len() - 1..], &mut cache, false)?;
            g.push(host_argmax(&l)?[0]);
        }
        cache.rollback(&m0)?;
        let mut rows = serde_json::Map::new();
        for &t in &ts {
            // t one-row steps, then one more
            let mut one = vec![];
            for &id in &g[..t] {
                one.extend(bits(&model.forward_pieces(&[id], &mut cache, false)?)?);
            }
            let after_one = bits(&model.forward_pieces(&[g[t]], &mut cache, false)?)?;
            cache.rollback(&m0)?;
            let x = bits(&model.forward_rows_exact(&g[..t], &mut cache)?.logits)?;
            let after_x = bits(&model.forward_pieces(&[g[t]], &mut cache, false)?)?;
            cache.rollback(&m0)?;
            let d = differ(&one, &x, t);
            let d2 = differ(&after_one, &after_x, 1);
            if d["equal"] != json!(true) {
                bad.push(format!("window {a}:{b}, {t} rows: {d}"));
            }
            if d2["equal"] != json!(true) {
                bad.push(format!("window {a}:{b}, step after {t} rows: {d2}"));
            }
            rows.insert(format!("x{t}"), d);
            rows.insert(format!("after{t}"), d2);
            // The stacked call cut back to `keep` rows, then the next step: the one-row step at `keep`.
            if t >= 2 && llvq_llm::inkling::layers::rows_kernels() {
                let v = one.len() / t;
                let mut keeps = vec![1, t - 1];
                keeps.dedup();
                for keep in keeps {
                    llvq_llm::inkling::set_defer_rows(true);
                    model.forward_rows_exact(&g[..t], &mut cache)?;
                    llvq_llm::inkling::set_defer_rows(false);
                    cache.commit_rows(keep)?;
                    let c = bits(&model.forward_pieces(&[g[keep]], &mut cache, false)?)?;
                    cache.rollback(&m0)?;
                    let d3 = differ(&one[keep * v..(keep + 1) * v], &c, 1);
                    if d3["equal"] != json!(true) {
                        bad.push(format!("window {a}:{b}, {t} rows cut to {keep}: {d3}"));
                    }
                    rows.insert(format!("cut{t}to{keep}"), d3);
                }
            }
        }
        eprintln!("window {a}:{b}: {}", serde_json::to_string(&rows)?);
        out.push(json!({"window": [a, b], "greedy": g, "compare": rows}));
    }
    let report = json!({"mode": "xident", "level": level, "load": lines, "windows": out, "differences": bad});
    std::fs::write(o.path("out")?, serde_json::to_string_pretty(&report)?)?;
    ensure!(bad.is_empty(), "{} pairs differ; first: {}", bad.len(), bad[0]);
    eprintln!("xident: every pair equal");
    Ok(())
}

/// `inkverify ttft --model <inkling.json> --context <ids.json> --out <report.json> [--n 2000] [--rounds 7]`: the
/// time to read a prompt of `n` ids through the served prompt path (pieces of 512) and take its first token on the
/// host, reference against lean, alternated (the first arm of a round alternates), one warm-up round dropped.
fn ttft(o: &Opts) -> Result<()> {
    let (n, rounds) = (o.num("n", 2000)?, o.num("rounds", 7)?);
    let level = read_level(o)?;
    let ctx_ids: Vec<u32> = {
        let v: Value = serde_json::from_str(&std::fs::read_to_string(o.path("context")?)?)?;
        serde_json::from_value(v["ids"].clone()).context("--context: an object with ids")?
    };
    ensure!(n <= ctx_ids.len(), "--n {n}: the context file holds {} ids", ctx_ids.len());
    let (mut model, dev, _chat, lines) = llvq_runtime::inkling::load_for_measurement(&o.path("model")?)?;
    let mut rows = vec![];
    let mut bits: BTreeMap<bool, Vec<u32>> = BTreeMap::new();
    for r in 0..=rounds {
        let order = if r % 2 == 0 { [false, true] } else { [true, false] };
        let mut row = BTreeMap::new();
        for lean in order {
            set_path(&mut model, &dev, lean)?;
            let mut cache = model.new_cache();
            dev.synchronize()?;
            let t0 = Instant::now();
            let l = model.forward_pieces(&ctx_ids[..n], &mut cache, false)?;
            let v = l.to_dtype(DType::F32)?.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
            let s = t0.elapsed().as_secs_f64();
            set_path(&mut model, &dev, false)?;
            let b: Vec<u32> = v.iter().map(|x| x.to_bits()).collect();
            match bits.get(&lean) {
                Some(prev) => ensure!(*prev == b, "round {r}: the {} read changed its logits", if lean { "lean" } else { "reference" }),
                None => {
                    bits.insert(lean, b);
                }
            }
            row.insert(if lean { "lean" } else { "reference" }, s);
        }
        eprintln!("ttft round {r}: reference {:.2} s, lean {:.2} s", row["reference"], row["lean"]);
        if r > 0 {
            rows.push(row);
        }
    }
    let ratio: Vec<f64> = rows.iter().map(|m| m["lean"] / m["reference"]).collect();
    let refs: Vec<f64> = rows.iter().map(|m| m["reference"]).collect();
    let leans: Vec<f64> = rows.iter().map(|m| m["lean"]).collect();
    let same = bits.get(&false) == bits.get(&true);
    let report = json!({"mode": "ttft", "level": level, "load": lines, "n": n, "rounds": rounds,
        "reference_s_median": median(&refs), "lean_s_median": median(&leans),
        "ratio_median": median(&ratio), "ratio_min": ratio.iter().cloned().fold(f64::INFINITY, f64::min),
        "ratio_max": ratio.iter().cloned().fold(0.0, f64::max), "ratio_rounds": ratio, "same_logits": same,
        "rounds_s": rows.iter().map(|m| json!(m)).collect::<Vec<_>>()});
    std::fs::write(o.path("out")?, serde_json::to_string_pretty(&report)?)?;
    eprintln!("ttft: lean / reference {:.3} [{:.3}, {:.3}], same logits {same}", median(&ratio), report["ratio_min"], report["ratio_max"]);
    Ok(())
}

fn head(o: &Opts) -> Result<()> {
    let local = llvq_runtime::inkling::LocalModel::read(&o.path("model")?)?;
    let dir = local.tables.as_ref().context("the model file names no int4 tables")?;
    let cfg: Value = serde_json::from_str(&std::fs::read_to_string(&local.config)?)?;
    let tc = if cfg.get("text_config").is_some() { &cfg["text_config"] } else { &cfg };
    let rows = tc["unpadded_vocab_size"].as_u64().context("unpadded_vocab_size")? as usize;
    let hidden = tc["hidden_size"].as_u64().context("hidden_size")? as usize;
    let v = llvq_llm::inkling::tables::decode_table(
        &dir.join(llvq_llm::inkling::tables::UNEMBED_FILE),
        llvq_llm::inkling::tables::UNEMBED_NAME,
        rows,
        hidden,
    )?;
    let mut w = std::io::BufWriter::new(std::fs::File::create(o.path("out")?)?);
    use std::io::Write;
    for x in v {
        w.write_all(&x.to_le_bytes())?;
    }
    w.flush()?;
    println!("{rows} rows of {hidden}");
    Ok(())
}

/// Per step, per visit, the experts chosen.
type Routing = Vec<Vec<Vec<u32>>>;

/// One prompt of a kind: its id and its text.
fn read_prompts(spec: &str) -> Result<(String, Vec<(String, String)>)> {
    let (kind, rest) = spec.split_once('=').with_context(|| format!("--kind {spec}: name=path[:cat,..]"))?;
    let (path, cats) = match rest.split_once(':') {
        Some((p, c)) => (p, c.split(',').map(str::to_string).collect::<Vec<_>>()),
        None => (rest, vec![]),
    };
    let mut v = vec![];
    for line in std::fs::read_to_string(path).with_context(|| path.to_string())?.lines() {
        let j: Value = serde_json::from_str(line)?;
        if j.get("_comment").is_some() {
            continue;
        }
        let cat = j["category"].as_str().unwrap_or("");
        if !cats.is_empty() && !cats.iter().any(|c| c == cat) {
            continue;
        }
        let id = j["id"].as_str().context("a prompt without id")?.to_string();
        v.push((id, j["prompt"].as_str().context("a prompt without text")?.to_string()));
    }
    ensure!(!v.is_empty(), "--kind {spec}: no prompt");
    Ok((kind.to_string(), v))
}

/// The part each generated id belongs to: 1 thinking, 2 text, 0 before either marker or a marker itself.
fn parts_of(ids: &[u32], thinking: u32, text: u32) -> Vec<u8> {
    let mut cur = 0u8;
    ids.iter()
        .map(|&t| {
            if t == thinking {
                cur = 1;
                0
            } else if t == text {
                cur = 2;
                0
            } else {
                cur
            }
        })
        .collect()
}

fn gen(o: &Opts) -> Result<()> {
    let (max_new, target) = (o.num("max-new", 400)?, o.num("target", 2000)?);
    let kinds = o.kinds.iter().map(|s| read_prompts(s)).collect::<Result<Vec<_>>>()?;
    let (model, _dev, chat, lines): (Inkling, Device, InkChat, Vec<String>) =
        llvq_runtime::inkling::load_for_measurement(&o.path("model")?)?;
    let tok = chat.tokenizer();
    let thinking = tok.token_to_id(mark::THINKING).context("thinking marker")?;
    let text = tok.token_to_id(mark::TEXT).context("text marker")?;
    let stop = chat.stop_ids();
    let sched = model.schedule();
    for &v in &TAP_INPUTS {
        ensure!(sched[v - 1].1 == sched[v].1, "visit {v} starts a pass: its input is not the visit before's output");
    }
    let taps_path = o.path("taps")?;
    let mut taps_out = std::io::BufWriter::new(std::fs::File::create(&taps_path).with_context(|| taps_path.display().to_string())?);
    let mut tap_rows = 0usize;
    let mut gens = vec![];
    for (kind, prompts) in &kinds {
        let mut done = 0usize;
        for (id, prompt) in prompts {
            if done >= target {
                break;
            }
            let msg = Json::parse(&json!({"role": "user", "content": prompt}).to_string())?;
            let ids = chat.render(&[msg], &[], None)?.ids;
            let mut cache = model.new_cache();
            let t = Instant::now();
            // The prompt in one recorded call, for the taps of its positions (the prompts are under one piece).
            ensure!(model.prefill_piece() == 0 || ids.len() <= model.prefill_piece(), "{id}: prompt of {} ids", ids.len());
            let f = model.forward(&ids, &mut cache, true, false)?;
            let first_tap_row = tap_rows;
            tap_rows += write_taps(&f, &mut taps_out)?;
            let mut logits = f.logits;
            let (mut out, mut routing): (Vec<u32>, Vec<Vec<Vec<u32>>>) = (vec![], vec![]);
            let mut stop_kind = "cap";
            while out.len() < max_new {
                let tk = host_argmax(&logits)?[0];
                if stop.contains(&tk) {
                    stop_kind = "stop";
                    break;
                }
                out.push(tk);
                let f = model.forward(&[tk], &mut cache, true, false)?;
                routing.push(f.visits.iter().map(|v| v.routing.indices[0].clone()).collect());
                tap_rows += write_taps(&f, &mut taps_out)?;
                logits = f.logits;
            }
            let s = t.elapsed().as_secs_f64();
            done += routing.len();
            eprintln!("{kind} {id}: prompt {} ids, {} generated ({stop_kind}) in {s:.1} s, kind total {done}", ids.len(), out.len());
            let visits: Vec<Value> = model.schedule().iter().map(|(l, p)| json!([l, p])).collect();
            gens.push(json!({"kind": kind, "id": id, "prompt_ids": ids, "ids": out, "parts": parts_of(&out, thinking, text),
                             "stop": stop_kind, "seconds": s, "visits": visits, "routing": routing,
                             "tap_rows": [first_tap_row, tap_rows]}));
        }
    }
    use std::io::Write;
    taps_out.flush()?;
    let report = json!({"mode": "gen", "load": lines, "max_new": max_new, "target": target, "effort": "template default",
                        "taps": {"file": taps_path, "rows": tap_rows, "layout": "f32 little-endian [row, 5, hidden]",
                                 "taps": ["input of visit 5", "input of visit 23", "input of visit 41", "final normed state", "normed embedding of the token read"]},
                        "generations": gens});
    std::fs::write(o.path("out")?, serde_json::to_string(&report)?)?;
    Ok(())
}

/// The visits whose input the drafter reads (`mtp_config.target_layer_ids` 5, 23, 41); the fourth tap (48) is the
/// final normed state.
const TAP_INPUTS: [usize; 3] = [5, 23, 41];

/// The four taps of every position of a recorded forward, then the normed embedding of the token read there (the
/// drafter's anchor row), appended to `w` as f32 `[T, 5, H]`; the rows written.
fn write_taps(f: &llvq_llm::inkling::ForwardOut, w: &mut impl std::io::Write) -> Result<usize> {
    ensure!(f.visits.len() == 48, "{} visits recorded", f.visits.len());
    let fin = f.final_normed.as_ref().context("no final state: the visits were not recorded")?;
    let mut parts: Vec<Tensor> = TAP_INPUTS.iter().map(|&v| f.visits[v - 1].hidden.clone()).collect();
    parts.push(fin.clone());
    parts.push(f.embed.clone());
    let t = Tensor::stack(&parts, 1)?.to_dtype(DType::F32)?.to_device(&Device::Cpu)?;
    let rows = t.dim(0)?;
    for x in t.flatten_all()?.to_vec1::<f32>()? {
        w.write_all(&x.to_le_bytes())?;
    }
    Ok(rows)
}

/// Distinct experts of each window of `k` consecutive steps at one visit: `steps[s]` is that visit's experts at
/// step `s`. One value a window start, `steps.len() - k + 1` of them.
fn window_union(steps: &[&[u32]], k: usize) -> Vec<usize> {
    if k == 0 || steps.len() < k {
        return vec![];
    }
    (0..=steps.len() - k)
        .map(|s| {
            let mut seen = [false; 256];
            let mut n = 0;
            for e in steps[s..s + k].iter().flat_map(|r| r.iter()) {
                if !std::mem::replace(&mut seen[*e as usize], true) {
                    n += 1;
                }
            }
            n
        })
        .collect()
}

/// splitmix64, for a bootstrap that reads the same on every run.
fn next(z: &mut u64) -> u64 {
    *z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut x = *z;
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// The pooled mean of `(sum, count)` per generation, and its percentile bootstrap 95 % interval over generations.
fn pooled_with_interval(per_gen: &[(f64, f64)], boot: usize, seed: u64) -> (f64, f64, f64) {
    let pooled = |idx: &mut dyn Iterator<Item = usize>| {
        let (mut s, mut c) = (0.0, 0.0);
        for i in idx {
            s += per_gen[i].0;
            c += per_gen[i].1;
        }
        if c > 0.0 {
            s / c
        } else {
            f64::NAN
        }
    };
    let n = per_gen.len();
    let point = pooled(&mut (0..n));
    if n == 0 || boot == 0 {
        return (point, f64::NAN, f64::NAN);
    }
    let mut z = seed;
    let mut b: Vec<f64> = (0..boot).map(|_| pooled(&mut (0..n).map(|_| (next(&mut z) % n as u64) as usize).collect::<Vec<_>>().into_iter())).collect();
    b.retain(|x| x.is_finite());
    if b.is_empty() {
        return (point, f64::NAN, f64::NAN);
    }
    b.sort_by(f64::total_cmp);
    let q = |p: f64| b[((p * (b.len() - 1) as f64).round() as usize).min(b.len() - 1)];
    (point, q(0.025), q(0.975))
}

fn percentile(sorted: &[usize], p: f64) -> usize {
    sorted[((p * (sorted.len() - 1) as f64).round() as usize).min(sorted.len() - 1)]
}

fn union(o: &Opts) -> Result<()> {
    let (kmax, boot) = (o.num("kmax", 8)?, o.num("boot", 2000)?);
    let g: Value = serde_json::from_str(&std::fs::read_to_string(o.path("gen")?)?)?;
    let gens = g["generations"].as_array().context("generations")?;
    let mut kinds: Vec<String> = vec![];
    for x in gens {
        let k = x["kind"].as_str().context("kind")?.to_string();
        if !kinds.contains(&k) {
            kinds.push(k);
        }
    }
    let mut res = serde_json::Map::new();
    for kind in &kinds {
        let mine: Vec<&Value> = gens.iter().filter(|x| x["kind"].as_str() == Some(kind)).collect();
        let decoded: Vec<(Routing, Vec<u8>)> = mine
            .iter()
            .map(|x| Ok((serde_json::from_value(x["routing"].clone())?, serde_json::from_value(x["parts"].clone())?)))
            .collect::<Result<_>>()?;
        let positions: usize = decoded.iter().map(|d| d.0.len()).sum();
        let mut by_k = serde_json::Map::new();
        for k in 1..=kmax {
            // per generation: (sum, windows) over all visits; and per part
            let (mut all, mut think, mut text) = (vec![], vec![], vec![]);
            let mut values = vec![];
            let n_visits = decoded.iter().find(|d| !d.0.is_empty()).map(|d| d.0[0].len()).unwrap_or(0);
            let mut by_visit = vec![(0.0f64, 0.0f64); n_visits];
            for (routing, parts) in &decoded {
                let (mut s, mut c, mut st, mut ct, mut sx, mut cx) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
                for (v, bv) in by_visit.iter_mut().enumerate() {
                    let steps: Vec<&[u32]> = routing.iter().map(|r| r[v].as_slice()).collect();
                    for (start, u) in window_union(&steps, k).into_iter().enumerate() {
                        s += u as f64;
                        c += 1.0;
                        bv.0 += u as f64;
                        bv.1 += 1.0;
                        values.push(u);
                        let p = &parts[start..start + k];
                        if p.iter().all(|&x| x == 1) {
                            st += u as f64;
                            ct += 1.0;
                        } else if p.iter().all(|&x| x == 2) {
                            sx += u as f64;
                            cx += 1.0;
                        }
                    }
                }
                all.push((s, c));
                think.push((st, ct));
                text.push((sx, cx));
            }
            values.sort_unstable();
            ensure!(!values.is_empty(), "{kind}: no window of {k}");
            let (m, lo, hi) = pooled_with_interval(&all, boot, 0x1234_5678 ^ k as u64);
            let (mt, lot, hit) = pooled_with_interval(&think, boot, 0x2345_6789 ^ k as u64);
            let (mx, lox, hix) = pooled_with_interval(&text, boot, 0x3456_789A ^ k as u64);
            let windows_think: f64 = think.iter().map(|x| x.1).sum();
            let windows_text: f64 = text.iter().map(|x| x.1).sum();
            by_k.insert(
                k.to_string(),
                json!({"mean": m, "ci95": [lo, hi], "p10": percentile(&values, 0.1), "p50": percentile(&values, 0.5),
                       "p90": percentile(&values, 0.9), "windows_x_visits": values.len(),
                       "thinking": {"mean": mt, "ci95": [lot, hit], "windows_x_visits": windows_think},
                       "text": {"mean": mx, "ci95": [lox, hix], "windows_x_visits": windows_text},
                       "by_visit": by_visit.iter().map(|(s, c)| s / c).collect::<Vec<_>>()}),
            );
        }
        res.insert(kind.clone(), json!({"generations": mine.len(), "positions": positions, "by_k": by_k}));
    }
    std::fs::write(o.path("out")?, serde_json::to_string_pretty(&json!({"mode": "union", "boot": boot, "kinds": res}))?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_max_takes_the_first_of_ties() {
        assert_eq!(first_max(&[0.0, 3.0, 1.0, 3.0]), 1);
        assert_eq!(first_max(&[-1.0, -2.0]), 0);
        assert_eq!(first_max(&[1.0, 2.0, 5.0]), 2);
    }

    #[test]
    fn rounds_rotate_every_arm_through_every_slot() {
        let a = [1, 2, 3];
        assert_eq!(round_order(&a, 0), vec![1, 2, 3]);
        assert_eq!(round_order(&a, 1), vec![2, 3, 1]);
        assert_eq!(round_order(&a, 4), vec![2, 3, 1]);
    }

    #[test]
    fn median_of_odd_and_even() {
        assert_eq!(median(&[3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(&[4.0, 1.0, 2.0, 3.0]), 2.5);
    }

    #[test]
    fn window_union_counts_distinct_experts_over_consecutive_steps() {
        let s: Vec<Vec<u32>> = vec![vec![0, 1, 2], vec![1, 2, 3], vec![7, 8, 9], vec![7, 8, 9]];
        let r: Vec<&[u32]> = s.iter().map(Vec::as_slice).collect();
        assert_eq!(window_union(&r, 1), vec![3, 3, 3, 3]);
        assert_eq!(window_union(&r, 2), vec![4, 6, 3]);
        assert_eq!(window_union(&r, 3), vec![7, 6]);
        assert_eq!(window_union(&r, 4), vec![7]);
        assert!(window_union(&r, 5).is_empty());
    }

    #[test]
    fn parts_follow_the_markers() {
        assert_eq!(parts_of(&[5, 10, 6, 6, 11, 6], 10, 11), vec![0, 0, 1, 1, 0, 2]);
    }

    #[test]
    fn pooled_mean_weights_by_windows_and_the_interval_holds_it() {
        let g = [(10.0, 1.0), (30.0, 3.0), (100.0, 10.0)];
        let (m, lo, hi) = pooled_with_interval(&g, 500, 7);
        assert!((m - 10.0).abs() < 1e-12);
        assert!((lo - 10.0).abs() < 1e-12 && (hi - 10.0).abs() < 1e-12);
        let g = [(10.0, 10.0), (30.0, 10.0)];
        let (m, lo, hi) = pooled_with_interval(&g, 500, 7);
        assert!((m - 2.0).abs() < 1e-12 && lo < m && hi > m && lo >= 1.0 && hi <= 3.0);
        // no window anywhere: no point and no interval, and no panic
        let (m, lo, hi) = pooled_with_interval(&[(0.0, 0.0), (0.0, 0.0)], 50, 7);
        assert!(m.is_nan() && lo.is_nan() && hi.is_nan());
    }
}
