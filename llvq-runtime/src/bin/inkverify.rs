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
//! ```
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
        _ => bail!("usage: inkverify verify|gen|union ... (see the file's head)"),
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
}

impl Arm {
    fn name(self) -> String {
        match self {
            Arm::D1 => "d1".into(),
            Arm::C1 => "c1".into(),
            Arm::V(k) => format!("v{k}"),
        }
    }
}

/// One call of `arm` on the held context, ended on the host, then the rollback; its seconds.
fn call(model: &mut Inkling, cache: &mut InklingCache, dev: &Device, g: &[u32], arm: Arm, phased: bool) -> Result<(f64, [f64; 11])> {
    let m = cache.mark();
    if arm == Arm::C1 {
        model.set_glue(GlueKind::Candle)?;
    }
    dev.synchronize()?;
    if phased {
        phases::start(dev)?;
    }
    let t0 = Instant::now();
    let ids: &[u32] = match arm {
        Arm::D1 | Arm::C1 => &g[..1],
        Arm::V(k) => &g[..k],
    };
    let logits = model.forward_pieces(ids, cache, ids.len() > 1)?;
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
    let mut arms = vec![Arm::D1, Arm::C1];
    arms.extend((2..=kmax).map(Arm::V));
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
        for arm in [Arm::D1, Arm::C1, Arm::V(3), Arm::V(kmax)] {
            let (s, acc) = call(&mut model, &mut cache, &dev, &g, arm, true)?;
            let parts: serde_json::Map<String, Value> =
                phases::ALL.iter().zip(acc).map(|(p, s)| (p.name().to_string(), json!(s * 1e3))).collect();
            phased.insert(arm.name(), json!({"ms_total_drained": s * 1e3, "ms_by_phase": parts}));
        }
        out.push(json!({"ctx": n, "held": cache.len(), "greedy": g, "read_s": prefill_s,
                        "rounds_ms": rows.iter().map(|m| m.iter().map(|(k, v)| (k.clone(), json!(v * 1e3))).collect::<serde_json::Map<_, _>>()).collect::<Vec<_>>(),
                        "arms": summary, "phases": phased}));
    }
    let report = json!({"mode": "verify", "load_s": load_s, "load": lines, "rounds": rounds, "reps": reps,
                        "kmax": kmax, "contexts": out});
    std::fs::write(o.path("out")?, serde_json::to_string_pretty(&report)?)?;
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
    let fin = f.final_hidden.as_ref().context("no final state: the visits were not recorded")?;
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
