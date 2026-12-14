//! `inkspec`: measurement only, never served. Greedy decoding of Inkling 2 Mini with its block drafter, in the
//! engine (`llvq_llm::inkling::spec`), against plain greedy decoding, the model loaded by the loader of `llvq serve`
//! (`load_for_measurement`); `--level` then turns on several-row levers the server does not set (bf16 products, the
//! experts of all rows in one launch, the score bias on the device, at level 2 the grouped scores), and the drafter
//! is in `--dtype` (f32 by default, BF16 in the server). Every option a mode does not read is refused by name.
//!
//! ```text
//! inkspec ident --model <inkling.json> --mtp <mtp.safetensors> --mtp-config <config.json> --prompts <jsonl>
//!               --out <report.json> [--kinds math,code,chat] [--per-kind 1] [--max-new 200] [--k 3,5,7]
//!               [--level 1|2] [--dtype f32|f16|bf16]
//! inkspec bench --model ... --mtp ... --mtp-config ... --prompts ... --out <report.json> [--kinds math,code,chat]
//!               [--per-kind 2] [--skip 1] [--max-new 200] [--k 3,5,7] [--rounds 5] [--level 1|2] [--dtype f32]
//!               [--spec-draft head,copy,copy+head,copy-follow,copy-follow+head] [--copy-n 2..4]
//!               [--drafter head|dflash2 --dflash2 <dir>]
//! inkspec sample --model ... --prompts <held-out .json, token ids> --out <report.json> --drafter head|dflash2
//!               [--mtp ... --mtp-config ... | --dflash2 <dir>] [--k 7] [--temp 1.0] [--top-p 1.0] [--seeds 0,1,2]
//!               [--max-new 200] [--plain on|off] [--level 1|2] [--dtype f32]
//! ```
//!
//! `sample` decodes each prompt of a held-out file (`ops/inkling/spec-prompts-heldout-*.json`, its `ids` already
//! the template's) by speculative sampling (`llvq_llm::decode::sample`, `spec::sampled`) at `--k` drafts a pass, one
//! generation a seed, and plainly sampled beside it unless `--plain off`. Per kind: the tokens a pass
//! (`1 + accepted / passes`, the replay's figure), the drafts accepted, the mean `ln p` of the tokens after the first
//! and the decode speed. The tokens of the two paths differ for one seed; their distribution does not.
//!
//! `--drafter dflash2` drafts with DFlash2 (`llvq_llm::inkling::dflash2`, `model.safetensors` and `config.json` of
//! `--dflash2 <dir>`) instead of the head; `--mtp` and `--mtp-config` are then not read. Default `head`.
//!
//! `--k auto` gives one arm for each draft source of `--spec-draft` (default `head`, the block drafter only):
//! `copy` drafts the tokens that followed the last occurrence of the text's last 2 to 4 tokens (`--copy-n`) in the
//! prompt and the text emitted so far, and takes a plain step when nothing matches; `copy+head` copies when it can
//! and asks the block drafter otherwise. The `-follow` forms keep a copy under way on its source
//! (`decode::copy::propose_from`). The drafter is not loaded when no arm reads it.
//!
//! `ident` decodes each prompt plainly, then drafted at every K, and compares the token lists: the gate is that
//! every list is the plain one. `bench` runs the arms plain, k3, k5, k7 for each prompt in alternated rounds (one
//! warm-up round dropped, arm order rotated a round), keeps every run's tokens against the round's plain run, and
//! gives per kind the decode speed of each arm over the plain arm of the same round, median of the rounds [min, max].
//! `--level` sets the several-row path of the verify calls: 1 the bf16 products in place, the experts of all rows in
//! one launch and the score bias on the device; 2 also the grouped scores. All are bit-identical to the reference
//! several-row path (`inkverify ident`).

use std::collections::BTreeMap;
use std::path::PathBuf;

use anyhow::{bail, ensure, Context, Result};
use llvq_llm::candle::{DType, Device};
use llvq_llm::inkchat::{InkChat, Json};
use llvq_llm::inkling::dflash2::{DFlash2, DFlash2Config};
use llvq_llm::inkling::draft::{DraftConfig, Drafter};
use llvq_llm::inkling::drafters::InkDrafter;
use llvq_llm::decode::copy::CopyConfig;
use llvq_llm::inkling::spec::{greedy_auto, greedy_drafted, greedy_plain, AutoK, AutoRule, GenOut, Sources, Verify};

/// The arm number of `--k auto` in the reports, `AUTO` plus the index in [`SOURCES`] of its `--spec-draft` name:
/// `k1000` drafts from the block drafter, `k1001` copies from the context, `k1002` copies when it can and drafts
/// otherwise, `k1003` and `k1004` are the last two with a copy under way kept on its source.
const AUTO: usize = 1000;
/// Each name: whether it copies, whether it reads the block drafter, whether its copies follow their source.
const SOURCES: [(&str, bool, bool, bool); 5] = [
    ("head", false, true, false),
    ("copy", true, false, false),
    ("copy+head", true, true, false),
    ("copy-follow", true, false, true),
    ("copy-follow+head", true, true, true),
];

/// The draft source of an arm number of `--k auto`, its copies read with `copy` (`follow` set by the arm).
fn source_of(k: usize, copy: CopyConfig) -> Option<Sources> {
    k.checked_sub(AUTO).and_then(|i| SOURCES.get(i)).map(|&(_, c, head, follow)| Sources {
        copy: c.then_some(CopyConfig { follow, ..copy }),
        head,
        gate: None,
    })
}
use llvq_llm::inkling::Inkling;
use serde_json::{json, Value};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mode = args.next().unwrap_or_default();
    let o = Opts::parse(&args.collect::<Vec<_>>())?;
    match mode.as_str() {
        "ident" | "bench" => o.only(&mode, RUN_KEYS)?,
        "sample" => o.only(&mode, SAMPLE_KEYS)?,
        _ => {}
    }
    match mode.as_str() {
        "ident" => run(&o, false),
        "bench" => run(&o, true),
        "sample" => sample(&o),
        _ => bail!("usage: inkspec ident|bench|sample ... (see the file's head)"),
    }
}

/// Every option `ident` and `bench` read ([`run`]).
const RUN_KEYS: &[&str] = &[
    "copy-n", "drafter", "dflash2", "dtype", "k", "kinds", "kmax", "level", "max-new", "model", "moe-r2", "moe-shared",
    "mtp", "mtp-config", "out", "per-kind", "prompts", "rounds", "rows-kernels", "skip", "spec-draft", "tau", "verify",
    "wide-rows",
];
/// Every option `sample` reads ([`sample`]).
const SAMPLE_KEYS: &[&str] = &[
    "dflash2", "drafter", "dtype", "k", "level", "max-new", "model", "mtp", "mtp-config", "out", "plain", "prompts",
    "seeds", "temp", "top-p",
];

struct Opts(BTreeMap<String, String>);

impl Opts {
    /// Refuse, by name, an option `mode` does not read: a typo or an option of another mode is never dropped in
    /// silence (audit 2026-12-13 B3).
    fn only(&self, mode: &str, keys: &[&str]) -> Result<()> {
        let unknown: Vec<String> = self.0.keys().filter(|k| !keys.contains(&k.as_str())).map(|k| format!("--{k}")).collect();
        ensure!(unknown.is_empty(), "inkspec {mode}: {} not read by this mode (see the file's head)", unknown.join(", "));
        Ok(())
    }
    fn parse(a: &[String]) -> Result<Self> {
        let mut one = BTreeMap::new();
        let mut it = a.iter();
        while let Some(k) = it.next() {
            let Some(name) = k.strip_prefix("--") else { bail!("{k}: expected --key value") };
            let v = it.next().with_context(|| format!("--{name} needs a value"))?.clone();
            ensure!(one.insert(name.to_string(), v).is_none(), "--{name} given twice");
        }
        Ok(Opts(one))
    }
    fn path(&self, k: &str) -> Result<PathBuf> {
        Ok(self.0.get(k).with_context(|| format!("--{k} is required"))?.into())
    }
    fn num(&self, k: &str, d: usize) -> Result<usize> {
        self.0.get(k).map(|v| v.parse().with_context(|| format!("--{k} {v}"))).unwrap_or(Ok(d))
    }
    fn list(&self, k: &str, d: &str) -> Vec<String> {
        self.0.get(k).map(String::as_str).unwrap_or(d).split(',').map(str::to_string).collect()
    }
}

/// The several-row path of the verify calls, for the process.
fn set_level(model: &mut Inkling, dev: &Device, level: u8) -> Result<()> {
    ensure!(level == 1 || level == 2, "--level {level}: 1 or 2");
    model.set_moe_batch_rows(true);
    llvq_llm::inkling::attn_bias::set_on_device(Some(dev))?;
    llvq_llm::inkling::layers::set_bf16_products(true);
    llvq_llm::inkling::layers::set_grouped_rows(level == 2);
    Ok(())
}

/// The prompts of the chosen kinds, `per` of each after skipping `skip`, in file order: (kind, id, text).
fn prompts(path: &PathBuf, kinds: &[String], skip: usize, per: usize) -> Result<Vec<(String, String, String)>> {
    let mut out = vec![];
    let text = std::fs::read_to_string(path).with_context(|| path.display().to_string())?;
    for kind in kinds {
        let mut n = 0;
        for line in text.lines() {
            let j: Value = serde_json::from_str(line)?;
            if j.get("_comment").is_some() || j["kind"].as_str() != Some(kind) {
                continue;
            }
            n += 1;
            if n <= skip {
                continue;
            }
            if n > skip + per {
                break;
            }
            out.push((kind.clone(), j["id"].as_str().context("id")?.into(), j["prompt"].as_str().context("prompt")?.into()));
        }
    }
    ensure!(!out.is_empty(), "no prompt of kinds {kinds:?}");
    Ok(out)
}

fn gen_json(g: &GenOut) -> Value {
    json!({"tokens": g.tokens.len(), "first_s": g.first_s, "decode_s": g.decode_s, "passes": g.passes,
           "drafted": g.drafted, "accepted": g.accepted, "draft_s": g.draft_s, "hist": g.hist, "replays": g.replays, "parts": g.parts,
           "copy_passes": g.copy_passes, "copy_drafted": g.copy_drafted, "copy_accepted": g.copy_accepted,
           "tok_per_s": if g.decode_s > 0.0 { g.tokens.len() as f64 / g.decode_s } else { 0.0 }})
}

/// The index of the first differing token, or `None` when the lists are equal.
fn first_diff(a: &[u32], b: &[u32]) -> Option<usize> {
    let n = a.len().min(b.len());
    (0..n).find(|&i| a[i] != b[i]).or(if a.len() != b.len() { Some(n) } else { None })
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

/// `inkspec sample`: speculative sampling at `--k` drafts a pass against plain sampling, per kind.
fn sample(o: &Opts) -> Result<()> {
    use llvq_llm::decode::Policy;
    use llvq_llm::repl::Sampler;
    let k = o.num("k", 7)?;
    let max_new = o.num("max-new", 200)?;
    let temp: f32 = o.0.get("temp").map(|t| t.parse()).transpose()?.unwrap_or(1.0);
    let top_p: f32 = o.0.get("top-p").map(|t| t.parse()).transpose()?.unwrap_or(1.0);
    let seeds: Vec<u64> = o.list("seeds", "0,1,2").iter().map(|x| x.parse().with_context(|| format!("--seeds {x}"))).collect::<Result<_>>()?;
    let with_plain = match o.0.get("plain").map(String::as_str) {
        None | Some("on") => true,
        Some("off") => false,
        Some(v) => bail!("--plain {v}: on or off"),
    };
    let dtype = match o.0.get("dtype").map(String::as_str).unwrap_or("f32") {
        "f32" => DType::F32,
        "f16" => DType::F16,
        "bf16" => DType::BF16,
        v => bail!("--dtype {v}"),
    };
    let file: Value = serde_json::from_str(&std::fs::read_to_string(o.path("prompts")?)?)?;
    let ps: Vec<(String, String, Vec<u32>)> = file["prompts"]
        .as_array()
        .context("prompts")?
        .iter()
        .map(|p| -> Result<_> {
            let ids = p["ids"].as_array().context("ids")?.iter().map(|x| x.as_u64().map(|v| v as u32).context("an id")).collect::<Result<_>>()?;
            Ok((p["kind"].as_str().context("kind")?.into(), p["id"].as_str().context("id")?.into(), ids))
        })
        .collect::<Result<_>>()?;
    let (mut model, dev, chat, lines): (Inkling, Device, InkChat, Vec<String>) =
        llvq_runtime::inkling::load_for_measurement(&o.path("model")?)?;
    set_level(&mut model, &dev, o.num("level", 1)? as u8)?;
    let kind = o.0.get("drafter").map(String::as_str).unwrap_or("head");
    let mut drafter: Box<dyn InkDrafter> = match kind {
        "head" => Box::new(Drafter::load(&o.path("mtp")?, DraftConfig::from_config(&o.path("mtp-config")?)?, &dev, dtype)?),
        "dflash2" => {
            let dir = o.path("dflash2")?;
            let d = DFlash2::load(&dir.join("model.safetensors"), DFlash2Config::from_config(&dir.join("config.json"))?, &dev, dtype)?;
            d.check_target(model.cfg.hidden_size, model.cfg.unpadded_vocab_size)?;
            Box::new(d)
        }
        k => bail!("--drafter {k}: head or dflash2"),
    };
    let stop = chat.stop_ids();
    let mut runs = vec![];
    // per kind and arm: (tokens a pass sum, passes, accepted, drafted, ln p sum, ln p count, tokens, decode seconds)
    let mut acc: BTreeMap<(String, &str), [f64; 8]> = BTreeMap::new();
    for (kind_p, id, ids) in &ps {
        for &seed in &seeds {
            let arms: &[&str] = if with_plain { &["plain", "spec"] } else { &["spec"] };
            for &arm in arms {
                let mut s = Sampler { temp, top_p, state: seed };
                let mut cache = model.new_cache();
                let g = if arm == "plain" {
                    llvq_llm::inkling::spec::sampled(&model, &mut cache, None, ids, max_new, &stop, Policy::Plain, &mut s)?
                } else {
                    llvq_llm::inkling::spec::sampled(&model, &mut cache, Some(drafter.as_mut()), ids, max_new, &stop, Policy::Fixed(k), &mut s)?
                };
                let lp: f64 = g.logp.iter().map(|&x| f64::from(x)).sum();
                let per_pass = 1.0 + g.accepted as f64 / g.passes.max(1) as f64;
                let e = acc.entry((kind_p.clone(), arm)).or_default();
                for (i, v) in [per_pass, g.passes as f64, g.accepted as f64, g.drafted as f64, lp, g.logp.len() as f64, g.tokens.len() as f64, g.decode_s].into_iter().enumerate() {
                    e[i] += v;
                }
                eprintln!(
                    "{kind_p} {id} seed {seed} {arm}: {} tokens, {:.1} tok/s, {} passes, {:.3} tokens a pass, accepted {}/{}, mean ln p {:.4}",
                    g.tokens.len(),
                    g.tokens.len() as f64 / g.decode_s.max(1e-9),
                    g.passes,
                    per_pass,
                    g.accepted,
                    g.drafted,
                    lp / g.logp.len().max(1) as f64
                );
                runs.push(json!({"kind": kind_p, "id": id, "seed": seed, "arm": arm, "tokens_per_pass": per_pass,
                                 "mean_logp": lp / g.logp.len().max(1) as f64, "gen": gen_json(&g), "token_ids": g.tokens}));
            }
        }
    }
    let mut summary = BTreeMap::new();
    for ((kind_p, arm), e) in &acc {
        let n = (seeds.len() * ps.iter().filter(|p| &p.0 == kind_p).count()) as f64;
        let x = json!({"tokens_per_pass_mean": e[0] / n, "accepted_per_pass": e[2] / e[1].max(1.0), "acceptance": e[2] / e[3].max(1.0),
                       "mean_logp": e[4] / e[5].max(1.0), "tok_per_s": e[6] / e[7].max(1e-9), "generations": n});
        eprintln!("{kind_p} {arm}: {x}");
        summary.insert(format!("{kind_p} {arm}"), x);
    }
    let report = json!({"mode": "sample", "load": lines, "drafter": kind, "k": k, "temp": temp, "top_p": top_p, "seeds": seeds,
                        "max_new": max_new, "dtype": format!("{dtype:?}"), "summary": summary, "runs": runs});
    std::fs::write(o.path("out")?, serde_json::to_string(&report)?)?;
    Ok(())
}

fn run(o: &Opts, bench: bool) -> Result<()> {
    let kinds = o.list("kinds", "math,code,chat");
    // `--k none`: plain decoding only, the drafter not loaded (the footprint of plain decoding).
    let ks: Vec<usize> = if o.0.get("k").map(String::as_str) == Some("none") {
        vec![]
    } else {
        let mut ks = vec![];
        for s in o.list("k", "3,5,7") {
            if s == "auto" {
                for src in o.list("spec-draft", "head") {
                    let i = SOURCES.iter().position(|x| x.0 == src).with_context(|| {
                        format!("--spec-draft {src}: head, copy, copy+head, copy-follow or copy-follow+head")
                    })?;
                    ks.push(AUTO + i);
                }
            } else {
                ks.push(s.parse::<usize>().with_context(|| format!("--k {s}"))?);
            }
        }
        ks
    };
    ensure!(!o.0.contains_key("spec-draft") || ks.iter().any(|&k| k >= AUTO), "--spec-draft needs --k auto");
    let copy = match o.0.get("copy-n").map(String::as_str).unwrap_or("2..4").split_once("..") {
        Some((a, b)) => CopyConfig {
            n_min: a.parse()?,
            n_max: b.parse()?,
            follow: false,
        },
        None => bail!("--copy-n: <min>..<max>"),
    };
    ensure!(copy.n_min >= 1 && copy.n_min <= copy.n_max, "--copy-n {}..{}", copy.n_min, copy.n_max);
    // The Mac's rule (`AutoK::METAL` is kmax 7, tau 0.3, what the journals ran); this binary's defaults when a flag
    // is absent are kmax 7 and tau 0.5, as before the rule had a name.
    let tau: f32 = o.0.get("tau").map(|t| t.parse()).transpose()?.unwrap_or(0.5);
    let auto = AutoK { kmax: o.num("kmax", 7)?, rule: AutoRule::Buckets { tau } };
    let max_new = o.num("max-new", 200)?;
    let level = o.num("level", 1)? as u8;
    let verify = match o.0.get("verify").map(String::as_str).unwrap_or("exact") {
        "exact" => Verify::Exact,
        "prompt" => Verify::Prompt,
        v => bail!("--verify {v}: exact or prompt"),
    };
    let dtype = match o.0.get("dtype").map(String::as_str).unwrap_or("f32") {
        "f32" => DType::F32,
        "f16" => DType::F16,
        "bf16" => DType::BF16,
        v => bail!("--dtype {v}"),
    };
    let ps = prompts(&o.path("prompts")?, &kinds, o.num("skip", 0)?, o.num("per-kind", if bench { 2 } else { 1 })?)?;
    let (mut model, dev, chat, lines): (Inkling, Device, InkChat, Vec<String>) =
        llvq_runtime::inkling::load_for_measurement(&o.path("model")?)?;
    set_level(&mut model, &dev, level)?;
    let rk = match o.0.get("rows-kernels").map(String::as_str) {
        None | Some("off") => false,
        Some("on") => true,
        Some(v) => bail!("--rows-kernels {v}: on or off"),
    };
    llvq_llm::inkling::layers::set_rows_kernels(rk);
    match o.0.get("moe-shared").map(String::as_str) {
        None | Some("off") => {}
        Some("on") => llvq_llm::fused_metal::set_moe_rows_shared(true),
        Some(v) => bail!("--moe-shared {v}: on or off"),
    }
    match o.0.get("wide-rows").map(String::as_str) {
        None | Some("off") => {}
        Some("on") => llvq_llm::inkling::attn_dense::set_wide_rows(true),
        Some(v) => bail!("--wide-rows {v}: on or off"),
    }
    match o.0.get("moe-r2").map(String::as_str) {
        None | Some("off") => {}
        Some("on") => llvq_llm::fused_metal::set_moe_rows_r2(true),
        Some(v) => bail!("--moe-r2 {v}: on or off"),
    }
    let needs_head = ks.iter().any(|&k| source_of(k, copy).is_none_or(|s| s.uses_head()));
    let kind = o.0.get("drafter").map(String::as_str).unwrap_or("head");
    let mut drafter: Option<Box<dyn InkDrafter>> = match (needs_head, kind) {
        (false, "head" | "dflash2") => None,
        (true, "head") => {
            let dcfg = DraftConfig::from_config(&o.path("mtp-config")?)?;
            Some(Box::new(Drafter::load(&o.path("mtp")?, dcfg, &dev, dtype)?))
        }
        (true, "dflash2") => {
            let dir = o.path("dflash2")?;
            let cfg = DFlash2Config::from_config(&dir.join("config.json"))?;
            let d = DFlash2::load(&dir.join("model.safetensors"), cfg, &dev, dtype)?;
            d.check_target(model.cfg.hidden_size, model.cfg.unpadded_vocab_size)?;
            Some(Box::new(d))
        }
        (_, k) => bail!("--drafter {k}: head or dflash2"),
    };
    let stop = chat.stop_ids();
    let ids: Vec<Vec<u32>> = ps
        .iter()
        .map(|(_, _, p)| -> Result<Vec<u32>> {
            let msg = Json::parse(&json!({"role": "user", "content": p}).to_string())?;
            Ok(chat.render(&[msg], &[], None)?.ids)
        })
        .collect::<Result<_>>()?;
    let arms: Vec<usize> = std::iter::once(0).chain(ks.iter().copied()).collect();
    // LLVQ_SPEC_PHASES (a measurement mode, docs/ENV.md): the fixed-K passes timed in three parts.
    let phases = std::env::var_os("LLVQ_SPEC_PHASES").is_some();
    let rounds = if bench { o.num("rounds", 5)? + 1 } else { 1 };
    let mut runs: Vec<Value> = vec![];
    let mut mismatches: Vec<Value> = vec![];
    // per kind, arm, round: (tokens, decode seconds)
    let mut acc: BTreeMap<(String, usize, usize), (usize, f64)> = BTreeMap::new();
    for r in 0..rounds {
        for (pi, (kind, id, _)) in ps.iter().enumerate() {
            let mut order = arms.clone();
            if bench {
                order.rotate_left((r + pi) % arms.len());
            }
            let mut got: BTreeMap<usize, GenOut> = BTreeMap::new();
            for &k in &order {
                let mut cache = model.new_cache();
                let g = if k == 0 {
                    greedy_plain(&model, &mut cache, &ids[pi], max_new, &stop)?
                } else if let Some(src) = source_of(k, copy) {
                    greedy_auto(&model, &mut cache, drafter.as_mut().map(|d| &mut **d as &mut dyn InkDrafter), &ids[pi], max_new, &stop, auto, src)?
                } else {
                    greedy_drafted(&model, &mut cache, drafter.as_deref_mut().expect("loaded when K is given"), &ids[pi], max_new, &stop, k, verify, phases)?
                };
                got.insert(k, g);
            }
            let plain = got[&0].tokens.clone();
            for (&k, g) in &got {
                let d = first_diff(&plain, &g.tokens);
                if let Some(i) = d {
                    let m = json!({"round": r, "kind": kind, "id": id, "k": k, "first_diff": i,
                                   "plain": plain.get(i), "drafted": g.tokens.get(i),
                                   "plain_margin": got[&0].margins.get(i), "drafted_margin": g.margins.get(i),
                                   "plain_min_margin_before": got[&0].margins[..i.min(got[&0].margins.len())].iter().cloned().fold(f32::MAX, f32::min),
                                   "plain_len": plain.len(), "drafted_len": g.tokens.len()});
                    eprintln!("MISMATCH {m}");
                    mismatches.push(m);
                }
                if !bench || r > 0 {
                    let e = acc.entry((kind.clone(), k, r)).or_default();
                    e.0 += g.tokens.len();
                    e.1 += g.decode_s;
                }
                eprintln!(
                    "round {r} {kind} {id} k{k}: {} tokens, {:.1} tok/s, {} passes, accepted {}/{}, copy passes {} accepted {}/{}, draft {:.2} s, parts {:.2?}, same {}",
                    g.tokens.len(),
                    g.tokens.len() as f64 / g.decode_s.max(1e-9),
                    g.passes,
                    g.accepted,
                    g.drafted,
                    g.copy_passes,
                    g.copy_accepted,
                    g.copy_drafted,
                    g.draft_s,
                    g.parts,
                    d.is_none()
                );
                runs.push(json!({"round": r, "kind": kind, "id": id, "k": k, "same_as_plain": d.is_none(), "gen": gen_json(g)}));
            }
            if !bench {
                runs.push(json!({"round": r, "kind": kind, "id": id, "plain_tokens": plain}));
            }
        }
    }
    let mut summary = BTreeMap::new();
    let timed: Vec<usize> = if bench { (1..rounds).collect() } else { vec![0] };
    for kind in &kinds {
        let mut per = BTreeMap::new();
        for &k in &arms {
            let ratios: Vec<f64> = timed
                .iter()
                .filter_map(|&r| {
                    let (t, s) = acc.get(&(kind.clone(), k, r))?;
                    let (t0, s0) = acc.get(&(kind.clone(), 0, r))?;
                    Some((*t as f64 / s) / (*t0 as f64 / s0))
                })
                .collect();
            let tps: Vec<f64> =
                timed.iter().filter_map(|&r| acc.get(&(kind.clone(), k, r)).map(|(t, s)| *t as f64 / s)).collect();
            if ratios.is_empty() {
                continue;
            }
            let (lo, hi) = ratios.iter().fold((f64::MAX, f64::MIN), |(a, b), &x| (a.min(x), b.max(x)));
            eprintln!("{kind} k{k}: x{:.3} [{lo:.3}, {hi:.3}] over plain, {:.1} tok/s", median(&ratios), median(&tps));
            per.insert(format!("k{k}"), json!({"ratio_median": median(&ratios), "ratio_min": lo, "ratio_max": hi,
                                                "ratio_rounds": ratios, "tok_per_s_median": median(&tps)}));
        }
        summary.insert(kind.clone(), per);
    }
    let report = json!({"mode": if bench { "bench" } else { "ident" }, "load": lines, "level": level, "auto_kmax": auto.kmax, "auto_tau": tau,
                        "copy_n": [copy.n_min, copy.n_max],
                        "arms": arms.iter().map(|&k| json!([k, k.checked_sub(AUTO).and_then(|i| SOURCES.get(i)).map_or("fixed", |s| s.0)])).collect::<Vec<_>>(),
                        "verify": format!("{verify:?}"),
                        "dtype": format!("{dtype:?}"), "drafter": kind, "max_new": max_new, "ks": ks, "rounds_timed": timed.len(),
                        "prompts": ps.iter().map(|(k, i, _)| json!([k, i])).collect::<Vec<_>>(),
                        "drafter_weight_bytes": drafter.as_ref().map(|d| d.weight_bytes()), "drafter_cache_bytes_last": drafter.as_ref().map(|d| d.cache_bytes()),
                        "mismatches": mismatches, "summary": summary, "runs": runs});
    std::fs::write(o.path("out")?, serde_json::to_string(&report)?)?;
    if let Some(d) = &drafter {
        eprintln!("drafter weights {:.3} GB", d.weight_bytes() as f64 / 1e9);
    }
    if mismatches.is_empty() {
        eprintln!("inkspec: every drafted generation equals the plain one");
        Ok(())
    } else {
        bail!("inkspec: {} drafted generations differ from the plain one", mismatches.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn opts(a: &[&str]) -> Opts {
        Opts::parse(&a.iter().map(|x| x.to_string()).collect::<Vec<_>>()).unwrap()
    }

    /// An option a mode does not read is refused by name; the options it reads pass. Its mutant: `only` that accepts
    /// every key.
    #[test]
    fn an_option_a_mode_does_not_read_is_refused() {
        assert!(opts(&["--temp", "0.7", "--top-p", "0.9", "--seeds", "0,1"]).only("sample", SAMPLE_KEYS).is_ok());
        let e = opts(&["--temp", "0.7", "--top_p", "0.9"]).only("sample", SAMPLE_KEYS).unwrap_err().to_string();
        assert!(e.contains("--top_p") && !e.contains("--temp"), "{e}");
        assert!(opts(&["--spec-draft", "copy"]).only("sample", SAMPLE_KEYS).is_err(), "a bench option given to sample");
        assert!(opts(&["--rounds", "5", "--k", "auto"]).only("bench", RUN_KEYS).is_ok());
        assert!(opts(&["--seeds", "0"]).only("ident", RUN_KEYS).is_err(), "a sample option given to ident");
    }

    /// The key lists name every option the modes read: each `o.path`, `o.num`, `o.list` and `o.0.get` key of this
    /// file is in the list of the mode that reads it.
    #[test]
    fn the_key_lists_cover_what_the_modes_read() {
        let src = include_str!("inkspec.rs");
        let body = |from: &str, to: &str| -> &str {
            let a = src.find(from).expect(from);
            &src[a..a + src[a..].find(to).expect(to)]
        };
        for (name, text, keys) in [
            ("sample", body("fn sample(o: &Opts)", "\nfn run("), SAMPLE_KEYS),
            ("run", body("fn run(o: &Opts", "\n#[cfg(test)]"), RUN_KEYS),
        ] {
            for pat in ["o.path(\"", "o.num(\"", "o.list(\"", "o.0.get(\"", "o.0.contains_key(\""] {
                for (i, _) in text.match_indices(pat) {
                    let rest = &text[i + pat.len()..];
                    let key = &rest[..rest.find('"').unwrap()];
                    assert!(keys.contains(&key), "{name} reads --{key}, not in its key list");
                }
            }
        }
    }
}
